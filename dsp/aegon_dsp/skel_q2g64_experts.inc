// Q2_G64 MoE experts, one token.
// Part of aegon_dsp_skel.c, included there in order.

// 4-HVX Pure-HVX `.aegon` Q2_G64 (2.25 bpw) MoE Experts (sequential gate->up->down,
// 2-row interleaved, cross-handoff l2fetch, pure-HVX SiLU + FWHT + Q2_G64 quantize).
__attribute__((noinline))
static void run_q2g64_experts_slice(uint32_t tid) {
    const q2k_experts_job_t *ej = &g_ctx.q2k_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t top_k = ej->top_k;
    uint32_t hs = ej->hs;
    uint32_t inter = ej->inter;

    uint32_t g_q_stride = hs >> 2;
    uint32_t g_n_groups = hs >> 6;
    uint32_t g_sc_row_bytes = g_n_groups << 1;
    uint32_t g_n_hvx = hs >> 9;
    uint32_t g_rem = g_n_hvx & 3u;
    uint32_t g_sc_off = ((inter * g_q_stride) + 127u) & ~127u;

    uint32_t d_q_stride = inter >> 2;
    uint32_t d_n_groups = inter >> 6;
    uint32_t d_sc_row_bytes = d_n_groups << 1;
    uint32_t d_n_hvx = inter >> 9;
    uint32_t d_rem = d_n_hvx & 3u;
    uint32_t d_sc_off = ((hs * d_q_stride) + 127u) & ~127u;

    HVX_Vector v_03 = Q6_Vb_vsplat_R(0x03);
    HVX_Vector v_zero = Q6_V_vzero();
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_g_mask = hvx_make_tail_mask_q2g64(g_rem);
    HVX_Vector v_d_mask = hvx_make_tail_mask_q2g64(d_rem);

    uint32_t g_tail_safe = (256u + g_sc_row_bytes - 1u) / g_sc_row_bytes;
    uint32_t g_r1_fast = (inter > g_tail_safe) ? (inter - g_tail_safe) : 0u;
    uint32_t d_tail_safe = (256u + d_sc_row_bytes - 1u) / d_sc_row_bytes;
    uint32_t d_r1_fast = (hs > d_tail_safe) ? (hs - d_tail_safe) : 0u;

    const HVX_Vector *gx0 = (const HVX_Vector *)g_ctx.x_q2g64[0];
    const HVX_Vector *gx1 = (const HVX_Vector *)g_ctx.x_q2g64[1];
    const HVX_Vector *gx2 = (const HVX_Vector *)g_ctx.x_q2g64[2];
    const HVX_Vector *gx3 = (const HVX_Vector *)g_ctx.x_q2g64[3];
    const HVX_Vector *g_xsc = (const HVX_Vector *)g_ctx.x_q2g64_sc_hf;
    const HVX_Vector *g_xse = (const HVX_Vector *)g_ctx.x_q2g64_sum_even_x3;
    const HVX_Vector *g_xso = (const HVX_Vector *)g_ctx.x_q2g64_sum_odd_x3;

    float *gate_buf = g_q4_thr_gate[tid];
    float *up_buf   = g_q4_thr_up[tid];
    int8_t in_q0[256] __attribute__((aligned(128)));
    int8_t in_q1[256] __attribute__((aligned(128)));
    int8_t in_q2[256] __attribute__((aligned(128)));
    int8_t in_q3[256] __attribute__((aligned(128)));
    uint16_t in_sc[64] __attribute__((aligned(128)));
    int32_t in_sum_e[32] __attribute__((aligned(128)));
    int32_t in_sum_o[32] __attribute__((aligned(128)));

    for (uint32_t k = tid; k < top_k; k += nt) {
        const uint8_t *base = (const uint8_t *)(uintptr_t)ej->exp_dsp_va[k];
        uint32_t slot = (uint32_t)ej->exp_slot[k];
        float *exp_dst = ej->exp_out_base + (size_t)slot * hs;
        ej->exp_w_base[slot] = ej->top_w[k];
        const uint8_t *gate_qs = base;
        const uint8_t *gate_sc_b = base + g_sc_off;
        const uint16_t *gate_sc = (const uint16_t *)gate_sc_b;
        const uint8_t *up_qs = base + ej->gate_bytes;
        const uint8_t *up_sc_b = up_qs + g_sc_off;
        const uint16_t *up_sc = (const uint16_t *)up_sc_b;
        const uint8_t *down_qs = up_qs + ej->up_bytes;
        const uint8_t *down_sc_b = down_qs + d_sc_off;
        const uint16_t *down_sc = (const uint16_t *)down_sc_b;

        // Phase 1: Sequential gate[0..inter]
        uint32_t g_warm = inter < 16u ? inter : 16u;
        l2fetch_1d(gate_qs, g_warm * g_q_stride);
        l2fetch_1d(gate_sc_b, g_warm * g_sc_row_bytes);
        uint32_t r = 0u;
        for (; r + 1u < g_r1_fast; r += 2u) {
            if ((r & 15u) == 0u) {
                if (r + 16u < inter) {
                    uint32_t pf = (inter - (r + 16u)) < 16u ? (inter - (r + 16u)) : 16u;
                    l2fetch_1d(gate_qs + (size_t)(r + 16u) * g_q_stride, pf * g_q_stride);
                    l2fetch_1d(gate_sc_b + (size_t)(r + 16u) * g_sc_row_bytes, pf * g_sc_row_bytes);
                } else {
                    l2fetch_1d(up_qs, g_warm * g_q_stride);
                    l2fetch_1d(up_sc_b, g_warm * g_sc_row_bytes);
                }
            }
            HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(gate_qs + (size_t)(r + 0u) * g_q_stride),
                gate_sc_b, (size_t)(r + 0u) * g_sc_row_bytes,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, v_03, v_zero, v_g_mask
            );
            HVX_Vector a1 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(gate_qs + (size_t)(r + 1u) * g_q_stride),
                gate_sc_b, (size_t)(r + 1u) * g_sc_row_bytes,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, v_03, v_zero, v_g_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &gate_buf[r + 0u], &gate_buf[r + 1u]);
        }
        for (; r < inter; r++) {
            gate_buf[r] = hvx_q2g64_dot_row_safe_raw(
                (const HVX_Vector *)(gate_qs + (size_t)r * g_q_stride),
                gate_sc + (size_t)r * g_n_groups,
                hs, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, sc_pad64
            );
        }

        // Phase 2: Sequential up[0..inter]
        uint32_t d_warm = hs < 32u ? hs : 32u;
        r = 0u;
        for (; r + 1u < g_r1_fast; r += 2u) {
            if ((r & 15u) == 0u) {
                if (r + 16u < inter) {
                    uint32_t pf = (inter - (r + 16u)) < 16u ? (inter - (r + 16u)) : 16u;
                    l2fetch_1d(up_qs + (size_t)(r + 16u) * g_q_stride, pf * g_q_stride);
                    l2fetch_1d(up_sc_b + (size_t)(r + 16u) * g_sc_row_bytes, pf * g_sc_row_bytes);
                } else {
                    l2fetch_1d(down_qs, d_warm * d_q_stride);
                    l2fetch_1d(down_sc_b, d_warm * d_sc_row_bytes);
                }
            }
            HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(up_qs + (size_t)(r + 0u) * g_q_stride),
                up_sc_b, (size_t)(r + 0u) * g_sc_row_bytes,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, v_03, v_zero, v_g_mask
            );
            HVX_Vector a1 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(up_qs + (size_t)(r + 1u) * g_q_stride),
                up_sc_b, (size_t)(r + 1u) * g_sc_row_bytes,
                g_n_hvx, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, v_03, v_zero, v_g_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &up_buf[r + 0u], &up_buf[r + 1u]);
        }
        for (; r < inter; r++) {
            up_buf[r] = hvx_q2g64_dot_row_safe_raw(
                (const HVX_Vector *)(up_qs + (size_t)r * g_q_stride),
                up_sc + (size_t)r * g_n_groups,
                hs, gx0, gx1, gx2, gx3, g_xsc, g_xse, g_xso, sc_pad64
            );
        }

        // Phase 3: Fused SwiGLU + optional FWHT + Q2_G64 quantize
        hvx_quantize_act_q2g64_range(
            gate_buf, up_buf, 1u, ej->exps_had_log2, 0u, d_n_hvx,
            (HVX_Vector *)in_q0, (HVX_Vector *)in_q1, (HVX_Vector *)in_q2, (HVX_Vector *)in_q3,
            in_sc, in_sum_e, in_sum_o
        );
        hvx_quantize_act_q2g64_pad_tail(inter, in_sc, in_sum_e, in_sum_o);
        const HVX_Vector *dx0 = (const HVX_Vector *)in_q0;
        const HVX_Vector *dx1 = (const HVX_Vector *)in_q1;
        const HVX_Vector *dx2 = (const HVX_Vector *)in_q2;
        const HVX_Vector *dx3 = (const HVX_Vector *)in_q3;
        const HVX_Vector *d_xsc = (const HVX_Vector *)in_sc;
        const HVX_Vector *d_xse = (const HVX_Vector *)in_sum_e;
        const HVX_Vector *d_xso = (const HVX_Vector *)in_sum_o;

        // Phase 4: 2-row interleaved down[0..hs]
        r = 0u;
        for (; r + 1u < d_r1_fast; r += 2u) {
            if ((r & 31u) == 0u && r + 32u < hs) {
                uint32_t pf = (hs - (r + 32u)) < 32u ? (hs - (r + 32u)) : 32u;
                l2fetch_1d(down_qs + (size_t)(r + 32u) * d_q_stride, pf * d_q_stride);
                l2fetch_1d(down_sc_b + (size_t)(r + 32u) * d_sc_row_bytes, pf * d_sc_row_bytes);
            }
            HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(down_qs + (size_t)(r + 0u) * d_q_stride),
                down_sc_b, (size_t)(r + 0u) * d_sc_row_bytes,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xse, d_xso, v_03, v_zero, v_d_mask
            );
            HVX_Vector a1 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(down_qs + (size_t)(r + 1u) * d_q_stride),
                down_sc_b, (size_t)(r + 1u) * d_sc_row_bytes,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xse, d_xso, v_03, v_zero, v_d_mask
            );
            hvx_reduce2_qf32_store(a0, a1, &exp_dst[r + 0u], &exp_dst[r + 1u]);
        }
        if (r < d_r1_fast) {
            HVX_Vector a0 = hvx_q2g64_dot_row_mod16(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc_b, (size_t)r * d_sc_row_bytes,
                d_n_hvx, dx0, dx1, dx2, dx3, d_xsc, d_xse, d_xso, v_03, v_zero, v_d_mask
            );
            exp_dst[r] = hvx_reduce_qf32_scalar(a0);
            r++;
        }
        for (; r < hs; r++) {
            exp_dst[r] = hvx_q2g64_dot_row_safe_raw(
                (const HVX_Vector *)(down_qs + (size_t)r * d_q_stride),
                down_sc + (size_t)r * d_n_groups,
                inter, dx0, dx1, dx2, dx3, d_xsc, d_xse, d_xso, sc_pad64
            );
        }
    }
}
