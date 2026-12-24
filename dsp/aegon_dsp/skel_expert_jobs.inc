// Batched MoE expert jobs, routing reduction and gathers.
// Part of aegon_dsp_skel.c, included there in order.

// Canonical cache-invariant & batch-invariant MoE reduction + HC stream injection.
// Used identically by Method 9, Method 15, and Method 16!
static __attribute__((always_inline)) inline void hvx_qwen4_moe_reduce_and_inject(
    const float * __restrict shexp_out,
    const float * __restrict exp_out_base,
    const float * __restrict exp_w,
    uint32_t total_top_k,
    const float * __restrict ffn_inj,
    float * __restrict h_streams,
    uint32_t hs, uint32_t hc
) {
    uint32_t hs_v = hs >> 5;
    const HVX_Vector *sh_v = (const HVX_Vector *)shexp_out;
    HVX_Vector vw[16];
    for (uint32_t k = 0; k < total_top_k; k++) vw[k] = hvx_splat_f32(exp_w[k]);
    HVX_Vector vinj[4];
    for (uint32_t s = 0; s < hc; s++) vinj[s] = hvx_splat_f32(ffn_inj[s]);
    for (uint32_t v = 0; v < hs_v; v++) {
        HVX_Vector acc = sh_v[v];
        for (uint32_t k = 0; k < total_top_k; k++) {
            const HVX_Vector *ev = (const HVX_Vector *)(exp_out_base + (size_t)k * hs);
            acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ev[v], vw[k]), acc));
        }
        for (uint32_t s = 0; s < hc; s++) {
            HVX_Vector *hv = (HVX_Vector *)(h_streams + (size_t)s * hs);
            hv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(acc, vinj[s]), hv[v]));
        }
    }
}

// 1-dispatch 4-HVX work-stealing batched MoE expert runner (Q2_G32 & Q2_G64)!
// Shares weight loads & unpacks across up to 4 tokens per expert, runs SwiGLU+quant in parallel
// across all 4 HVX threads, and writes directly to canonical [tok][tok_k] output slots.
// Scratch layout inside g_l2_scratch (768 KB, unused during op_code == 1):
//   [  0 KB ..  64 KB): thr_gate[4][4][1024] f32
//   [ 64 KB .. 128 KB): thr_up[4][4][1024]   f32
//   [128 KB .. 192 KB): thr_dn_q[4][4][2048] bytes (down quantized views: 4*256B q + 128B sc + 256B sum)
#define Q4P_MOE_Q2G_TOK_STRIDE 2432u
#define Q4P_MOE_Q3G_TOK_STRIDE 2688u
#define Q4P_MOE_DN_SLOT_STRIDE 2048u
_Static_assert((size_t)MAX_WORKERS * 4u * 1024u * sizeof(float) <= 64u * 1024u, "MoE thr_gate partition exceeds 64 KB");
_Static_assert(128u * 1024u + (size_t)MAX_WORKERS * 4u * Q4P_MOE_DN_SLOT_STRIDE <= sizeof(g_l2_scratch), "MoE batched expert scratch exceeds g_l2_scratch");
_Static_assert((Q4P_MOE_DN_SLOT_STRIDE & 127u) == 0u, "Q4P_MOE_DN_SLOT_STRIDE must be 128B aligned");

__attribute__((noinline))
static void run_q2g_experts_batch_slice(uint32_t tid) {
    q2g_experts_batch_job_t *jb = &g_ctx.q2g_batch_job;
    uint32_t n_groups = jb->n_groups;
    uint32_t batch = jb->batch;
    uint32_t top_k = jb->top_k;
    uint32_t hs = jb->hs;
    uint32_t inter = jb->inter;
    uint32_t is_g64 = jb->is_g64;
    uint32_t g_q_stride = hs >> 2;
    uint32_t g_sc_off = ((inter * g_q_stride) + 127u) & ~127u;
    uint32_t d_q_stride = inter >> 2;
    uint32_t d_sc_off = ((hs * d_q_stride) + 127u) & ~127u;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    float *thr_gate = (float *)(g_l2_scratch + (size_t)tid * (4u * 1024u * 4u));
    float *thr_up   = (float *)(g_l2_scratch + 64u * 1024u + (size_t)tid * (4u * 1024u * 4u));
    uint8_t *thr_dn = g_l2_scratch + 128u * 1024u + (size_t)tid * (4u * Q4P_MOE_DN_SLOT_STRIDE);

    for (;;) {
        uint32_t g = __atomic_fetch_add(&jb->next_group, 1u, __ATOMIC_RELAXED);
        if (g >= n_groups) break;
        const qwen4_exp_group_t *grp = &jb->groups[g];
        uint32_t m_tot = grp->n_toks;
        if (m_tot == 0u || m_tot > batch) continue;

        const uint8_t *base = (const uint8_t *)(uintptr_t)grp->exp_dsp_va;
        const uint8_t *gate_qs = base;
        const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
        const uint8_t *up_qs = base + jb->gate_bytes;
        const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
        const uint8_t *down_qs = up_qs + jb->up_bytes;
        const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);

        for (uint32_t j0 = 0u; j0 < m_tot; j0 += 4u) {
            uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;
            float *g_out[4], *u_out[4], *d_out[4];
            for (uint32_t c = 0; c < mc; c++) {
                g_out[c] = thr_gate + (size_t)c * 1024u;
                u_out[c] = thr_up + (size_t)c * 1024u;
                uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                uint32_t tk  = (uint32_t)grp->tok_k[j0 + c];
                d_out[c] = jb->exp_out_b + ((size_t)tok * top_k + tk) * hs;
                jb->exp_w_b[(size_t)tok * 16u + tk] = grp->tok_w[j0 + c];
            }

            if (!is_g64) {
                q2g32_act_view_t g_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    const uint8_t *slot = jb->q2g_table + (size_t)grp->tok_idx[j0 + c] * Q4P_MOE_Q2G_TOK_STRIDE;
                    g_views[c].x0   = (const HVX_Vector *)(slot +    0u);
                    g_views[c].x1   = (const HVX_Vector *)(slot +  512u);
                    g_views[c].x2   = (const HVX_Vector *)(slot + 1024u);
                    g_views[c].x3   = (const HVX_Vector *)(slot + 1536u);
                    g_views[c].xsc  = (const HVX_Vector *)(slot + 2048u);
                    g_views[c].xsum = (const HVX_Vector *)(slot + 2176u);
                }
                hvx_q2g32_moe_rows_m(gate_qs, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
                hvx_q2g32_moe_rows_m(up_qs, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

                q2g32_act_view_t d_views[4];
                uint32_t inter_v = inter >> 5;
                for (uint32_t c = 0; c < mc; c++) {
                    HVX_Vector *gv = (HVX_Vector *)g_out[c];
                    const HVX_Vector *uv = (const HVX_Vector *)u_out[c];
                    for (uint32_t v = 0; v < inter_v; v++) {
                        gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[v]), uv[v]));
                    }
                    uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                    quantize_act_q2g32_had(
                        g_out[c], inter, jb->exps_had_log2,
                        (int8_t *)(ds +    0u), (int8_t *)(ds +  256u),
                        (int8_t *)(ds +  512u), (int8_t *)(ds +  768u),
                        (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u)
                    );
                    d_views[c].x0   = (const HVX_Vector *)(ds +    0u);
                    d_views[c].x1   = (const HVX_Vector *)(ds +  256u);
                    d_views[c].x2   = (const HVX_Vector *)(ds +  512u);
                    d_views[c].x3   = (const HVX_Vector *)(ds +  768u);
                    d_views[c].xsc  = (const HVX_Vector *)(ds + 1024u);
                    d_views[c].xsum = (const HVX_Vector *)(ds + 1152u);
                }
                hvx_q2g32_moe_rows_m(down_qs, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
            } else {
                q2g64_act_view_t g_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    const uint8_t *slot = jb->q2g_table + (size_t)grp->tok_idx[j0 + c] * Q4P_MOE_Q2G_TOK_STRIDE;
                    g_views[c].x0  = (const HVX_Vector *)(slot +    0u);
                    g_views[c].x1  = (const HVX_Vector *)(slot +  512u);
                    g_views[c].x2  = (const HVX_Vector *)(slot + 1024u);
                    g_views[c].x3  = (const HVX_Vector *)(slot + 1536u);
                    g_views[c].xsc = (const HVX_Vector *)(slot + 2048u);
                    g_views[c].xse = (const HVX_Vector *)(slot + 2176u);
                    g_views[c].xso = (const HVX_Vector *)(slot + 2304u);
                }
                hvx_q2g64_moe_rows_m(gate_qs, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
                hvx_q2g64_moe_rows_m(up_qs, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

                q2g64_act_view_t d_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                    hvx_quantize_act_q2g64_range(
                        g_out[c], u_out[c], 1u, jb->exps_had_log2, 0u, inter >> 9,
                        (HVX_Vector *)(ds +   0u), (HVX_Vector *)(ds + 256u),
                        (HVX_Vector *)(ds + 512u), (HVX_Vector *)(ds + 768u),
                        (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u)
                    );
                    hvx_quantize_act_q2g64_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u));
                    d_views[c].x0  = (const HVX_Vector *)(ds +    0u);
                    d_views[c].x1  = (const HVX_Vector *)(ds +  256u);
                    d_views[c].x2  = (const HVX_Vector *)(ds +  512u);
                    d_views[c].x3  = (const HVX_Vector *)(ds +  768u);
                    d_views[c].xsc = (const HVX_Vector *)(ds + 1024u);
                    d_views[c].xse = (const HVX_Vector *)(ds + 1152u);
                    d_views[c].xso = (const HVX_Vector *)(ds + 1280u);
                }
                hvx_q2g64_moe_rows_m(down_qs, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
            }
        }
    }
}

// 1-dispatch 4-HVX work-stealing batched MoE expert runner (homogeneous Q3_G32).
__attribute__((noinline))
static void run_q3g32_experts_batch_slice(uint32_t tid) {
    q2g_experts_batch_job_t *jb = &g_ctx.q2g_batch_job;
    uint32_t n_groups = jb->n_groups;
    uint32_t batch = jb->batch;
    uint32_t top_k = jb->top_k;
    uint32_t hs = jb->hs;
    uint32_t inter = jb->inter;
    uint32_t g_hi1_off, g_sc_off, g_bytes, d_hi1_off, d_sc_off, d_bytes;
    aegon_q3g32_mat_layout(inter, hs, &g_hi1_off, &g_sc_off, &g_bytes);
    aegon_q3g32_mat_layout(hs, inter, &d_hi1_off, &d_sc_off, &d_bytes);
    (void)d_bytes;
    uint32_t gate_bytes = jb->gate_bytes ? jb->gate_bytes : g_bytes;
    uint32_t up_bytes   = jb->up_bytes   ? jb->up_bytes   : g_bytes;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    float *thr_gate = (float *)(g_l2_scratch + (size_t)tid * (4u * 1024u * 4u));
    float *thr_up   = (float *)(g_l2_scratch + 64u * 1024u + (size_t)tid * (4u * 1024u * 4u));
    uint8_t *thr_dn = g_l2_scratch + 128u * 1024u + (size_t)tid * (4u * Q4P_MOE_DN_SLOT_STRIDE);

    for (;;) {
        uint32_t g = __atomic_fetch_add(&jb->next_group, 1u, __ATOMIC_RELAXED);
        if (g >= n_groups) break;
        const qwen4_exp_group_t *grp = &jb->groups[g];
        uint32_t m_tot = AEGON_GRP_NTOKS(grp->n_toks);
        if (m_tot == 0u || m_tot > batch) continue;

        const uint8_t *base = (const uint8_t *)(uintptr_t)grp->exp_dsp_va;
        const uint8_t *gate_lo2 = base;
        const uint8_t *gate_hi1 = base + g_hi1_off;
        const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
        const uint8_t *up_lo2   = base + gate_bytes;
        const uint8_t *up_hi1   = up_lo2 + g_hi1_off;
        const uint16_t *up_sc   = (const uint16_t *)(up_lo2 + g_sc_off);
        const uint8_t *down_lo2 = up_lo2 + up_bytes;
        const uint8_t *down_hi1 = down_lo2 + d_hi1_off;
        const uint16_t *down_sc = (const uint16_t *)(down_lo2 + d_sc_off);

        for (uint32_t j0 = 0u; j0 < m_tot; j0 += 4u) {
            uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;
            float *g_out[4], *u_out[4], *d_out[4];
            q2g32_act_view_t g_views[4];
            for (uint32_t c = 0; c < mc; c++) {
                g_out[c] = thr_gate + (size_t)c * 1024u;
                u_out[c] = thr_up + (size_t)c * 1024u;
                uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                uint32_t tk  = (uint32_t)grp->tok_k[j0 + c];
                d_out[c] = jb->exp_out_b + ((size_t)tok * top_k + tk) * hs;
                jb->exp_w_b[(size_t)tok * 16u + tk] = grp->tok_w[j0 + c];
                const uint8_t *slot = jb->q2g_table + (size_t)tok * Q4P_MOE_Q2G_TOK_STRIDE;
                g_views[c].x0   = (const HVX_Vector *)(slot +    0u);
                g_views[c].x1   = (const HVX_Vector *)(slot +  512u);
                g_views[c].x2   = (const HVX_Vector *)(slot + 1024u);
                g_views[c].x3   = (const HVX_Vector *)(slot + 1536u);
                g_views[c].xsc  = (const HVX_Vector *)(slot + 2048u);
                g_views[c].xsum = (const HVX_Vector *)(slot + 2176u);
            }
            hvx_q3g32_moe_rows_m(gate_lo2, gate_hi1, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
            hvx_q3g32_moe_rows_m(up_lo2, up_hi1, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

            q2g32_act_view_t d_views[4];
            for (uint32_t c = 0; c < mc; c++) {
                uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                hvx_quantize_act_q3g32_range(
                    g_out[c], u_out[c], 1u, jb->exps_had_log2, 0u, inter >> 9,
                    (HVX_Vector *)(ds +    0u), (HVX_Vector *)(ds +  256u),
                    (HVX_Vector *)(ds +  512u), (HVX_Vector *)(ds +  768u),
                    (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u)
                );
                hvx_quantize_act_q3g32_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                d_views[c].x0   = (const HVX_Vector *)(ds +    0u);
                d_views[c].x1   = (const HVX_Vector *)(ds +  256u);
                d_views[c].x2   = (const HVX_Vector *)(ds +  512u);
                d_views[c].x3   = (const HVX_Vector *)(ds +  768u);
                d_views[c].xsc  = (const HVX_Vector *)(ds + 1024u);
                d_views[c].xsum = (const HVX_Vector *)(ds + 1152u);
            }
            hvx_q3g32_moe_rows_m(down_lo2, down_hi1, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
        }
    }
}

// 1-dispatch 4-HVX work-stealing batched MoE expert runner for mixed-dtype groups
// (each group carries 2-bit dtype in `grp->n_toks[31:30]`: 0=Q2_G64, 1=Q2_G32, 2=Q3_G32).
__attribute__((noinline))
static void run_mixed_aegon_experts_batch_slice(uint32_t tid) {
    q2g_experts_batch_job_t *jb = &g_ctx.q2g_batch_job;
    uint32_t n_groups = jb->n_groups;
    uint32_t batch = jb->batch;
    uint32_t top_k = jb->top_k;
    uint32_t hs = jb->hs;
    uint32_t inter = jb->inter;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];

    float *thr_gate = (float *)(g_l2_scratch + (size_t)tid * (4u * 1024u * 4u));
    float *thr_up   = (float *)(g_l2_scratch + 64u * 1024u + (size_t)tid * (4u * 1024u * 4u));
    uint8_t *thr_dn = g_l2_scratch + 128u * 1024u + (size_t)tid * (4u * Q4P_MOE_DN_SLOT_STRIDE);

    for (;;) {
        uint32_t g = __atomic_fetch_add(&jb->next_group, 1u, __ATOMIC_RELAXED);
        if (g >= n_groups) break;
        const qwen4_exp_group_t *grp = &jb->groups[g];
        uint32_t m_tot = AEGON_GRP_NTOKS(grp->n_toks);
        uint32_t dt = AEGON_GRP_DTYPE(grp->n_toks);
        if (m_tot == 0u || m_tot > batch) continue;

        const uint8_t *base = (const uint8_t *)(uintptr_t)grp->exp_dsp_va;

        for (uint32_t j0 = 0u; j0 < m_tot; j0 += 4u) {
            uint32_t mc = (m_tot - j0) < 4u ? (m_tot - j0) : 4u;
            float *g_out[4], *u_out[4], *d_out[4];
            for (uint32_t c = 0; c < mc; c++) {
                g_out[c] = thr_gate + (size_t)c * 1024u;
                u_out[c] = thr_up + (size_t)c * 1024u;
                uint32_t tok = (uint32_t)grp->tok_idx[j0 + c];
                uint32_t tk  = (uint32_t)grp->tok_k[j0 + c];
                d_out[c] = jb->exp_out_b + ((size_t)tok * top_k + tk) * hs;
                jb->exp_w_b[(size_t)tok * 16u + tk] = grp->tok_w[j0 + c];
            }

            if (dt == AEGON_EXP_DTYPE_Q2_G64) {
                uint32_t g_sc_off, g_bytes, d_sc_off, d_bytes;
                aegon_q2g64_mat_layout(inter, hs, &g_sc_off, &g_bytes);
                aegon_q2g64_mat_layout(hs, inter, &d_sc_off, &d_bytes);
                (void)d_bytes;
                const uint8_t *gate_qs = base;
                const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
                const uint8_t *up_qs = base + g_bytes;
                const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
                const uint8_t *down_qs = up_qs + g_bytes;
                const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);

                q2g64_act_view_t g_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    const uint8_t *slot = jb->q2g_table + (size_t)grp->tok_idx[j0 + c] * Q4P_MOE_Q2G_TOK_STRIDE;
                    g_views[c].x0  = (const HVX_Vector *)(slot +    0u);
                    g_views[c].x1  = (const HVX_Vector *)(slot +  512u);
                    g_views[c].x2  = (const HVX_Vector *)(slot + 1024u);
                    g_views[c].x3  = (const HVX_Vector *)(slot + 1536u);
                    g_views[c].xsc = (const HVX_Vector *)(slot + 2048u);
                    g_views[c].xse = (const HVX_Vector *)(slot + 2176u);
                    g_views[c].xso = (const HVX_Vector *)(slot + 2304u);
                }
                hvx_q2g64_moe_rows_m(gate_qs, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
                hvx_q2g64_moe_rows_m(up_qs, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

                q2g64_act_view_t d_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                    hvx_quantize_act_q2g64_range(
                        g_out[c], u_out[c], 1u, jb->exps_had_log2, 0u, inter >> 9,
                        (HVX_Vector *)(ds +   0u), (HVX_Vector *)(ds + 256u),
                        (HVX_Vector *)(ds + 512u), (HVX_Vector *)(ds + 768u),
                        (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u)
                    );
                    hvx_quantize_act_q2g64_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u), (int32_t *)(ds + 1280u));
                    d_views[c].x0  = (const HVX_Vector *)(ds +    0u);
                    d_views[c].x1  = (const HVX_Vector *)(ds +  256u);
                    d_views[c].x2  = (const HVX_Vector *)(ds +  512u);
                    d_views[c].x3  = (const HVX_Vector *)(ds +  768u);
                    d_views[c].xsc = (const HVX_Vector *)(ds + 1024u);
                    d_views[c].xse = (const HVX_Vector *)(ds + 1152u);
                    d_views[c].xso = (const HVX_Vector *)(ds + 1280u);
                }
                hvx_q2g64_moe_rows_m(down_qs, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
            } else if (dt == AEGON_EXP_DTYPE_Q2_G32) {
                uint32_t g_sc_off, g_bytes, d_sc_off, d_bytes;
                aegon_q2g32_mat_layout(inter, hs, &g_sc_off, &g_bytes);
                aegon_q2g32_mat_layout(hs, inter, &d_sc_off, &d_bytes);
                (void)d_bytes;
                const uint8_t *gate_qs = base;
                const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
                const uint8_t *up_qs = base + g_bytes;
                const uint16_t *up_sc = (const uint16_t *)(up_qs + g_sc_off);
                const uint8_t *down_qs = up_qs + g_bytes;
                const uint16_t *down_sc = (const uint16_t *)(down_qs + d_sc_off);

                q2g32_act_view_t g_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    const uint8_t *slot = jb->q3g_table + (size_t)grp->tok_idx[j0 + c] * Q4P_MOE_Q3G_TOK_STRIDE;
                    g_views[c].x0   = (const HVX_Vector *)(slot +    0u);
                    g_views[c].x1   = (const HVX_Vector *)(slot +  512u);
                    g_views[c].x2   = (const HVX_Vector *)(slot + 1024u);
                    g_views[c].x3   = (const HVX_Vector *)(slot + 1536u);
                    g_views[c].xsc  = (const HVX_Vector *)(slot + 2048u);
                    g_views[c].xsum = (const HVX_Vector *)(slot + 2176u);
                }
                hvx_q2g32_moe_rows_m(gate_qs, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
                hvx_q2g32_moe_rows_m(up_qs, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

                q2g32_act_view_t d_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                    hvx_quantize_act_q2g32_range(
                        g_out[c], u_out[c], 1u, jb->exps_had_log2, 0u, inter >> 9,
                        (HVX_Vector *)(ds +    0u), (HVX_Vector *)(ds +  256u),
                        (HVX_Vector *)(ds +  512u), (HVX_Vector *)(ds +  768u),
                        (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u)
                    );
                    hvx_quantize_act_q3g32_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                    d_views[c].x0   = (const HVX_Vector *)(ds +    0u);
                    d_views[c].x1   = (const HVX_Vector *)(ds +  256u);
                    d_views[c].x2   = (const HVX_Vector *)(ds +  512u);
                    d_views[c].x3   = (const HVX_Vector *)(ds +  768u);
                    d_views[c].xsc  = (const HVX_Vector *)(ds + 1024u);
                    d_views[c].xsum = (const HVX_Vector *)(ds + 1152u);
                }
                hvx_q2g32_moe_rows_m(down_qs, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
            } else {
                uint32_t g_hi1_off, g_sc_off, g_bytes, d_hi1_off, d_sc_off, d_bytes;
                aegon_q3g32_mat_layout(inter, hs, &g_hi1_off, &g_sc_off, &g_bytes);
                aegon_q3g32_mat_layout(hs, inter, &d_hi1_off, &d_sc_off, &d_bytes);
                (void)d_bytes;
                const uint8_t *gate_lo2 = base;
                const uint8_t *gate_hi1 = base + g_hi1_off;
                const uint16_t *gate_sc = (const uint16_t *)(base + g_sc_off);
                const uint8_t *up_lo2   = base + g_bytes;
                const uint8_t *up_hi1   = up_lo2 + g_hi1_off;
                const uint16_t *up_sc   = (const uint16_t *)(up_lo2 + g_sc_off);
                const uint8_t *down_lo2 = up_lo2 + g_bytes;
                const uint8_t *down_hi1 = down_lo2 + d_hi1_off;
                const uint16_t *down_sc = (const uint16_t *)(down_lo2 + d_sc_off);

                q2g32_act_view_t g_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    const uint8_t *slot = jb->q3g_table + (size_t)grp->tok_idx[j0 + c] * Q4P_MOE_Q3G_TOK_STRIDE;
                    g_views[c].x0   = (const HVX_Vector *)(slot +    0u);
                    g_views[c].x1   = (const HVX_Vector *)(slot +  512u);
                    g_views[c].x2   = (const HVX_Vector *)(slot + 1024u);
                    g_views[c].x3   = (const HVX_Vector *)(slot + 1536u);
                    g_views[c].xsc  = (const HVX_Vector *)(slot + 2048u);
                    g_views[c].xsum = (const HVX_Vector *)(slot + 2432u);
                }
                hvx_q3g32_moe_rows_m(gate_lo2, gate_hi1, gate_sc, inter, hs, 0u, inter, g_views, mc, g_out, sc_pad64, 1u);
                hvx_q3g32_moe_rows_m(up_lo2, up_hi1, up_sc, inter, hs, 0u, inter, g_views, mc, u_out, sc_pad64, 1u);

                q2g32_act_view_t d_views[4];
                for (uint32_t c = 0; c < mc; c++) {
                    uint8_t *ds = thr_dn + (size_t)c * Q4P_MOE_DN_SLOT_STRIDE;
                    hvx_quantize_act_q3g32_range(
                        g_out[c], u_out[c], 1u, jb->exps_had_log2, 0u, inter >> 9,
                        (HVX_Vector *)(ds +    0u), (HVX_Vector *)(ds +  256u),
                        (HVX_Vector *)(ds +  512u), (HVX_Vector *)(ds +  768u),
                        (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u)
                    );
                    hvx_quantize_act_q3g32_pad_tail(inter, (uint16_t *)(ds + 1024u), (int32_t *)(ds + 1152u));
                    d_views[c].x0   = (const HVX_Vector *)(ds +    0u);
                    d_views[c].x1   = (const HVX_Vector *)(ds +  256u);
                    d_views[c].x2   = (const HVX_Vector *)(ds +  512u);
                    d_views[c].x3   = (const HVX_Vector *)(ds +  768u);
                    d_views[c].xsc  = (const HVX_Vector *)(ds + 1024u);
                    d_views[c].xsum = (const HVX_Vector *)(ds + 1152u);
                }
                hvx_q3g32_moe_rows_m(down_lo2, down_hi1, down_sc, hs, inter, 0u, hs, d_views, mc, d_out, sc_pad64, 1u);
            }
        }
    }
}

// 4-thread row-sliced multi-token Q2_G32/Q2_G64 GEMM for small chunks (n_groups < nt)
// so even a 1..3 expert chunk utilizes all 4 HVX threads while sharing weights across m tokens!
__attribute__((noinline))
static void run_q2g_moe_rows_batch_slice(uint32_t tid) {
    const q2g_moe_rows_batch_job_t *jb = &g_ctx.q2g_rows_b_job;
    uint32_t nt = g_ctx.n_threads;
    uint32_t rows = jb->rows;
    uint32_t pairs = rows >> 1;
    uint32_t chunk_p = (nt == 4u) ? ((pairs + 3u) >> 2) : ((pairs + nt - 1u) / nt);
    uint32_t r0 = (tid * chunk_p) << 1;
    uint32_t r1 = ((tid + 1u) * chunk_p) << 1;
    if (tid + 1u == nt || r1 > rows) r1 = rows;
    if (r0 >= rows) return;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    if (jb->is_g64 == 0u) {
        hvx_q2g32_moe_rows_m(
            jb->qs_all, jb->sc_all, rows, jb->cols, r0, r1,
            (const q2g32_act_view_t *)jb->views, jb->m, jb->out_ptrs, sc_pad64, 1u
        );
    } else if (jb->is_g64 == 1u) {
        hvx_q2g64_moe_rows_m(
            jb->qs_all, jb->sc_all, rows, jb->cols, r0, r1,
            (const q2g64_act_view_t *)jb->views, jb->m, jb->out_ptrs, sc_pad64, 1u
        );
    } else {
        hvx_q3g32_moe_rows_m(
            jb->qs_all, jb->hi1_all, jb->sc_all, rows, jb->cols, r0, r1,
            (const q2g32_act_view_t *)jb->views, jb->m, jb->out_ptrs, sc_pad64, 1u
        );
    }
}

static void run_step_link_sync_slice(uint32_t tid); // step_link.inc

// 4-thread canonical MoE reduction + HC inject across `batch` tokens in ONE dispatch!
__attribute__((noinline))
static void run_q4_moe_reduce_batch_slice(uint32_t tid) {
    const q4_moe_reduce_batch_job_t *rj = &g_ctx.q4_red_b_job;
    uint32_t batch = rj->batch;
    uint32_t nt = g_ctx.n_threads;
    uint32_t hs = rj->hs;
    uint32_t hc = rj->hc;
    uint32_t top_k = rj->top_k;
    for (uint32_t t = tid; t < batch; t += nt) {
        hvx_qwen4_moe_reduce_and_inject(
            rj->shexp_out_b + (size_t)t * hs,
            rj->exp_out_b + (size_t)t * top_k * hs,
            rj->exp_w_b + (size_t)t * 16u,
            top_k,
            rj->ffn_inj_b + (size_t)t * hc,
            rj->h_streams_b + (size_t)t * hc * hs,
            hs, hc
        );
    }
}

static void run_q4_gather_rows_slice(uint32_t tid) {
    const uint8_t  *qs_all     = g_ctx.q4_gather_job.qs_all;
    const uint16_t *sc_all     = g_ctx.q4_gather_job.sc_all;
    const uint32_t *row_ids    = g_ctx.q4_gather_job.row_ids;
    uint32_t n_ids             = g_ctx.q4_gather_job.n_ids;
    uint32_t vocab_rows        = g_ctx.q4_gather_job.vocab_rows;
    uint32_t cols              = g_ctx.q4_gather_job.cols;
    uint32_t layout            = g_ctx.q4_gather_job.layout;
    float *out                 = g_ctx.q4_gather_job.out;

    uint32_t nt = g_ctx.n_threads;
    uint32_t chunk = (n_ids + nt - 1u) / nt;
    uint32_t i0 = tid * chunk;
    uint32_t i1 = i0 + chunk;
    if (i0 >= n_ids) return;
    if (i1 > n_ids) i1 = n_ids;

    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    if (layout == MTP_Q4_LAYOUT_STRIPED) {
        const uint8_t *xb_st = (const uint8_t *)g_ctx.xb_lohi_st_vtcm;
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t r = row_ids[i];
            if (r >= vocab_rows) {
                uint32_t ninf = 0xff800000u;
                __builtin_memcpy(&out[i], &ninf, sizeof(ninf));
                continue;
            }
            q4st_generic_range(
                qs_all + (size_t)r * q_stride,
                sc_all + (size_t)r * n_groups,
                xb_st, XB_LOHI_STRIDE_BYTES,
                (const uint16_t (*)[512])g_xb_sc,
                (const int32_t (*)[512])g_xb_sum,
                &out[i], 1u, 0u, 1u, cols, 1u
            );
        }
        return;
    }

    uint32_t rem_hvx = (cols >> 8) & 7u;
    uint32_t rem_u64 = rem_hvx << 1;
    uint64_t *sc_pad64 = (uint64_t *)g_ctx.thr_out_v[tid];
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_tail_mask = v_zero;
    uint32_t tail_safe = 0u;
    if (rem_hvx > 0u) {
        *(HVX_Vector *)sc_pad64 = v_zero;
        for (uint32_t k = 0u; k < rem_u64; k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
        uint32_t row_sc_bytes = n_groups << 1;
        tail_safe = (256u + row_sc_bytes - 1u) / row_sc_bytes;
    }

    for (uint32_t i = i0; i < i1; i++) {
        uint32_t r = row_ids[i];
        if (r >= vocab_rows) {
            uint32_t ninf = 0xff800000u;
            __builtin_memcpy(&out[i], &ninf, sizeof(ninf));
            continue;
        }
        uint32_t fast_safe = (rem_hvx == 0u || (r + tail_safe <= vocab_rows)) ? 1u : 0u;
        run_q4_gemv_subblock(
            qs_all + (size_t)r * q_stride,
            sc_all + (size_t)r * n_groups,
            &out[i], 1u, cols, fast_safe, v_tail_mask, sc_pad64
        );
    }
}
