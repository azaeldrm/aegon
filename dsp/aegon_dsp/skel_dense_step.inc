// Method 29: a whole dense model step in one call.
// Part of aegon_dsp_skel.c, included there in order.

// ============================================================================
// Method 29: Single-call whole-model dense decode/verify step (B=1..4)
// Executes optional Gemma4 PLE projection + norm, all slabs, final RMSNorm,
// and Q4_G32 lm_head top-2 under a single qurt_hvx_lock(1) by invoking the
// existing slab/GEMV/GEMM op bodies directly.
// ============================================================================
#define DENSE_ARCH_GEMMA4 0u
#define DENSE_ARCH_QWEN35 1u
#define DENSE_PLE_MAX_FLOATS 65536u
#define DENSE_NORM_MAX_HS    4096u
#define DENSE_STEP_FLAG_LM_HEAD_STRIPED 1u
#define DENSE_STEP_FLAG_PLE_MP_STRIPED  2u

typedef struct {
    uint32_t arch;              // 0 = Gemma4, 1 = Qwen35
    uint32_t batch;             // 1..4
    uint32_t pos0;              // starting token position
    uint32_t num_slabs;         // number of slabs in slab_descs_dsp_va
    uint32_t hidden_size;       // hs
    uint32_t vocab_size;        // lm_head rows
    uint32_t num_layers;        // total model layers (for Gemma4 PLE)
    uint32_t ple_dim;           // Gemma4 ple_dim (0 if none)
    float    rms_norm_eps;      // eps
    float    mp_scale;          // Gemma4 hs^-0.5
    float    inv_sqrt2;         // Gemma4 1/sqrt(2)
    uint32_t slab_descs_dsp_va; // static rpcmem VA of slab_desc_t[num_slabs] or qwen35_slab_desc_t[num_slabs]
    uint32_t kv_state_dsp_va;   // kv_dsp_va (Gemma4) or state_dsp_va (Qwen35)
    uint32_t snap_dsp_va;       // Qwen35 snap_dsp_va (0 for Gemma4 or B==1)
    uint32_t snap_step_stride;  // Qwen35 snap_step_stride
    uint32_t final_norm_dsp_va; // static rpcmem VA of float[hs]
    uint32_t ple_norm_dsp_va;   // static rpcmem VA of float[ple_dim] (0 if none)
    uint32_t ple_mp_dsp_va;     // static rpcmem VA of ple_model_proj weights (0 if none)
    uint32_t ple_mp_is_q3;      // 0=Q4, 1=Q3
    uint32_t ple_mp_hi_off;
    uint32_t ple_mp_sc_off;
    uint32_t lm_head_dsp_va;    // static rpcmem VA of lm_head weights (Q4_G32)
    uint32_t lm_head_sc_off;
    uint32_t flags;             // bit 0 = lm_head striped, bit 1 = ple_model_proj striped
} dense_step_desc_t;
_Static_assert(sizeof(dense_step_desc_t) == 96u, "dense_step_desc_t ABI size mismatch");

static float g_dense_ple_all[DENSE_PLE_MAX_FLOATS] __attribute__((aligned(128)));
static float g_dense_norm_tmp[AEGON_TOP2_MAX_B * DENSE_NORM_MAX_HS] __attribute__((aligned(128)));

// Sequential IEEE-754 f32 RMSNorm (no FMA contraction) matching host rmsnorm_exact bit-for-bit.
static void dsp_rmsnorm_exact(const float *x, const float *w, float eps, uint32_t n, float *out) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    float ss = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float v = x[i];
        ss = ss + (v * v);
    }
    float inv = 1.0f / dsp_sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0u; i < n; i++) {
        out[i] = (x[i] * inv) * w[i];
    }
}

static void dsp_ple_combine_exact(
    const float *ple_raw, const float *ple_tok, const float *ple_norm_w,
    float mp_scale, float inv_sqrt2, float eps,
    uint32_t batch, uint32_t num_layers, uint32_t ple_dim,
    float *ple_out_lbt
) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    uint32_t ple_total = num_layers * ple_dim;
    float tmp_scaled[512];
    float tmp_norm[512];
    for (uint32_t t = 0u; t < batch; t++) {
        uint32_t base = t * ple_total;
        for (uint32_t l = 0u; l < num_layers; l++) {
            const float *src = ple_raw + base + l * ple_dim;
            const float *tok = ple_tok + base + l * ple_dim;
            for (uint32_t i = 0u; i < ple_dim; i++) {
                tmp_scaled[i] = src[i] * mp_scale;
            }
            dsp_rmsnorm_exact(tmp_scaled, ple_norm_w, eps, ple_dim, tmp_norm);
            float *dst = ple_out_lbt + ((size_t)l * batch + t) * ple_dim;
            for (uint32_t i = 0u; i < ple_dim; i++) {
                dst[i] = (tmp_norm[i] + tok[i]) * inv_sqrt2;
            }
        }
    }
}

// in[0]: dense_step_desc_t (96B)
// in[1]: aux (Gemma4: cos/sin + ple_tok[B*num_layers*ple_dim]; Qwen3.5: cos/sin[B*128])
// in[2]: h_in[B * hs]
// out[0]: norm_out[B * hs] (post-final-RMSNorm hidden states for MTP & softcap fallback)
// out[1]: top2_out[B] (aegon_top2_t[B])
// out[2]: stats[16] { cycles, total_ticks, ple_ticks, lm_ticks, sub_ticks[7], slabs_ticks, ... }
static int op_run_dense_step(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3 || n_out < 3) return -1;
    if (pra[0].buf.nLen < sizeof(dense_step_desc_t)) return -2;
    const dense_step_desc_t *D = (const dense_step_desc_t *)pra[0].buf.pv;
    uint32_t batch = D->batch;
    uint32_t hs = D->hidden_size;
    uint32_t vocab = D->vocab_size;
    if (batch == 0u || batch > AEGON_TOP2_MAX_B || hs == 0u || hs > DENSE_NORM_MAX_HS || (hs & 255u) != 0u) return -2;
    if (vocab == 0u || D->num_slabs == 0u || D->slab_descs_dsp_va == 0u || D->kv_state_dsp_va == 0u
        || D->final_norm_dsp_va == 0u || D->lm_head_dsp_va == 0u) return -2;
    if ((D->flags & ~(DENSE_STEP_FLAG_LM_HEAD_STRIPED | DENSE_STEP_FLAG_PLE_MP_STRIPED)) != 0u) return -2;
    uint32_t lm_st = (D->flags & DENSE_STEP_FLAG_LM_HEAD_STRIPED) ? 1u : 0u;
    uint32_t pm_st = (D->flags & DENSE_STEP_FLAG_PLE_MP_STRIPED) ? 1u : 0u;
    if ((lm_st || pm_st) && !striped_vtcm_ready()) return -2;
    if (pra[2].buf.nLen < (size_t)batch * hs * sizeof(float)) return -2;
    if (pra[n_in].buf.nLen < (size_t)batch * hs * sizeof(float)) return -2;
    if (pra[n_in + 1].buf.nLen < (size_t)batch * sizeof(aegon_top2_t)) return -2;
    if (pra[n_in + 2].buf.nLen < 12u * sizeof(uint64_t)) return -2;

    if (D->arch == DENSE_ARCH_GEMMA4) {
        const slab_desc_t *slabs_chk = (const slab_desc_t *)(uintptr_t)D->slab_descs_dsp_va;
        for (uint32_t si = 0u; si < D->num_slabs; si++) {
            if (gemma4_slab_check_striped(&slabs_chk[si]) != 0) return -2;
        }
    } else if (D->arch == DENSE_ARCH_QWEN35) {
        const qwen35_slab_desc_t *slabs_chk = (const qwen35_slab_desc_t *)(uintptr_t)D->slab_descs_dsp_va;
        uint32_t any_dn = 0u;
        for (uint32_t si = 0u; si < D->num_slabs; si++) {
            if (qwen35_slab_check_striped(&slabs_chk[si]) != 0) return -2;
            for (uint32_t li = 0u; li < slabs_chk[si].num_layers; li++) {
                if (slabs_chk[si].layers[li].is_full_attn == QWEN35_LAYER_DELTANET) any_dn = 1u;
            }
        }
        if (D->snap_dsp_va != 0u && batch >= 2u && any_dn && batch > 4u) return -2;
    } else {
        return -2;
    }

    const float *aux = (const float *)pra[1].buf.pv;
    const float *h_in = (const float *)pra[2].buf.pv;
    float *norm_out = (float *)pra[n_in].buf.pv;
    aegon_top2_t *top2_out = (aegon_top2_t *)pra[n_in + 1].buf.pv;
    uint64_t *stats = (uint64_t *)pra[n_in + 2].buf.pv;
    uint8_t *kv_state_buf = (uint8_t *)(uintptr_t)D->kv_state_dsp_va;
    const float *final_norm_w = (const float *)(uintptr_t)D->final_norm_dsp_va;
    const uint8_t *lm_base = (const uint8_t *)(uintptr_t)D->lm_head_dsp_va;

    uint64_t sub_ticks[7] = {0};
    uint64_t ple_ticks = 0u;
    uint64_t slabs_ticks = 0u;
    uint64_t lm_ticks = 0u;
    int rc = 0;

    int locked = 0;
    locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();

    if (D->arch == DENSE_ARCH_GEMMA4) {
        const slab_desc_t *slabs = (const slab_desc_t *)(uintptr_t)D->slab_descs_dsp_va;
        uint32_t ple_dim = D->ple_dim;
        uint32_t ple_total = D->num_layers * ple_dim;
        const float *cos_s = aux;
        const float *sin_s = cos_s + (size_t)batch * 128u;
        const float *cos_f = sin_s + (size_t)batch * 128u;
        const float *sin_f = cos_f + (size_t)batch * 256u;
        const float *ple_tok = sin_f + (size_t)batch * 256u;

        // 1. Optional PLE model projection + norm + combine (into [layer][batch][ple_dim])
        if (ple_dim > 0u) {
            if (ple_dim > 512u || (size_t)batch * ple_total > DENSE_PLE_MAX_FLOATS
                || D->ple_mp_dsp_va == 0u || D->ple_norm_dsp_va == 0u) {
                rc = -2;
                goto done;
            }
            uint64_t tp0 = read_utimer();
            __builtin_memcpy(g_dense_norm_tmp, h_in, (size_t)batch * hs * sizeof(float));
            const uint8_t *pm_base = (const uint8_t *)(uintptr_t)D->ple_mp_dsp_va;
            float *ple_raw = (float *)(g_prefill_l2 + 0u);
            if (pm_st) {
                if (D->ple_mp_is_q3) {
                    dispatch_q3_stripe_quant_xb(g_dense_norm_tmp, batch, hs, 0u);
                    dispatch_q3_stripe_gemm_b(pm_base, pm_base + D->ple_mp_hi_off, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, batch, ple_raw);
                } else {
                    dispatch_q4_stripe_quant_xb(g_dense_norm_tmp, batch, hs);
                    dispatch_q4_stripe_gemm_b(pm_base, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, batch, ple_raw);
                }
            } else if (batch == 1u) {
                if (D->ple_mp_is_q3) {
                    dispatch_quant_q3_act(g_dense_norm_tmp, hs);
                    dispatch_q3_gemv_maybe_udma(pm_base, pm_base + D->ple_mp_hi_off, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, ple_raw);
                } else {
                    dispatch_quant_act(g_dense_norm_tmp, hs);
                    dispatch_q4_gemv_maybe_udma(pm_base, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, 0u, ple_raw);
                }
            } else {
                if (D->ple_mp_is_q3) {
                    dispatch_quant_q3_xb(g_dense_norm_tmp, batch, hs);
                    dispatch_q3_gemm_b(pm_base, pm_base + D->ple_mp_hi_off, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, batch, ple_raw);
                } else {
                    dispatch_quant_xb(g_dense_norm_tmp, batch, hs);
                    dispatch_q4_gemm_b(pm_base, (const uint16_t *)(pm_base + D->ple_mp_sc_off), ple_total, hs, batch, ple_raw);
                }
            }
            dsp_ple_combine_exact(
                ple_raw, ple_tok, (const float *)(uintptr_t)D->ple_norm_dsp_va,
                D->mp_scale, D->inv_sqrt2, D->rms_norm_eps,
                batch, D->num_layers, ple_dim, g_dense_ple_all
            );
            ple_ticks = read_utimer() - tp0;
        }

        // 2. All slabs in place (zero inter-slab h copies!)
        uint64_t ts0 = read_utimer();
        uint32_t layer_cursor = 0u;
        if (batch == 1u) {
            float *h = (float *)(g_l2_scratch + 0u);
            __builtin_memcpy(h, h_in, (size_t)hs * sizeof(float));
            for (uint32_t si = 0u; si < D->num_slabs; si++) {
                const slab_desc_t *sd = &slabs[si];
                const uint8_t *slab = (const uint8_t *)(uintptr_t)sd->slab_dsp_va;
                const float *ple_slab = g_dense_ple_all + (size_t)layer_cursor * ple_dim;
                run_gemma4_slab_b1_body(
                    slab, sd, D->pos0, cos_s, sin_s, cos_f, sin_f, ple_slab, kv_state_buf, sub_ticks
                );
                layer_cursor += sd->num_layers;
            }
            slabs_ticks = read_utimer() - ts0;
            // 3. Final RMSNorm + Q4 lm_head top-2
            uint64_t tl0 = read_utimer();
            dsp_rmsnorm_exact(h, final_norm_w, D->rms_norm_eps, hs, g_dense_norm_tmp);
            __builtin_memcpy(norm_out, g_dense_norm_tmp, (size_t)hs * sizeof(float));
            if (lm_st) {
                dispatch_q4_stripe_quant_xb(g_dense_norm_tmp, 1u, hs);
                dispatch_q4_stripe_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, 1u, &top2_out[0]);
            } else {
                dispatch_quant_act(g_dense_norm_tmp, hs);
                dispatch_q4_gemv_top2_maybe_udma(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, &top2_out[0]);
            }
            lm_ticks = read_utimer() - tl0;
        } else {
            float *h_b = (float *)(g_prefill_l2 + 0u);
            __builtin_memcpy(h_b, h_in, (size_t)batch * hs * sizeof(float));
            for (uint32_t si = 0u; si < D->num_slabs; si++) {
                const slab_desc_t *sd = &slabs[si];
                const uint8_t *slab = (const uint8_t *)(uintptr_t)sd->slab_dsp_va;
                const float *ple_slab = g_dense_ple_all + (size_t)layer_cursor * batch * ple_dim;
                rc = run_gemma4_slab_batch_body(
                    slab, sd, D->pos0, batch, cos_s, sin_s, cos_f, sin_f, ple_slab, kv_state_buf, sub_ticks
                );
                if (rc != 0) goto done;
                layer_cursor += sd->num_layers;
            }
            slabs_ticks = read_utimer() - ts0;
            uint64_t tl0 = read_utimer();
            for (uint32_t t = 0u; t < batch; t++) {
                dsp_rmsnorm_exact(h_b + (size_t)t * hs, final_norm_w, D->rms_norm_eps, hs, g_dense_norm_tmp + (size_t)t * hs);
            }
            __builtin_memcpy(norm_out, g_dense_norm_tmp, (size_t)batch * hs * sizeof(float));
            if (lm_st) {
                dispatch_q4_stripe_quant_xb(g_dense_norm_tmp, batch, hs);
                dispatch_q4_stripe_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, batch, top2_out);
            } else {
                dispatch_quant_xb(g_dense_norm_tmp, batch, hs);
                dispatch_q4_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, batch, top2_out);
            }
            lm_ticks = read_utimer() - tl0;
        }
    } else if (D->arch == DENSE_ARCH_QWEN35) {
        const qwen35_slab_desc_t *slabs = (const qwen35_slab_desc_t *)(uintptr_t)D->slab_descs_dsp_va;
        uint64_t ts0 = read_utimer();
        if (batch == 1u) {
            float *h = (float *)(g_l2_scratch + 0u);
            __builtin_memcpy(h, h_in, (size_t)hs * sizeof(float));
            for (uint32_t si = 0u; si < D->num_slabs; si++) {
                const qwen35_slab_desc_t *sd = &slabs[si];
                const uint8_t *slab = (const uint8_t *)(uintptr_t)sd->slab_dsp_va;
                run_qwen35_slab_b1_body(slab, sd, D->pos0, aux, kv_state_buf, sub_ticks);
            }
            slabs_ticks = read_utimer() - ts0;
            uint64_t tl0 = read_utimer();
            dsp_rmsnorm_exact(h, final_norm_w, D->rms_norm_eps, hs, g_dense_norm_tmp);
            __builtin_memcpy(norm_out, g_dense_norm_tmp, (size_t)hs * sizeof(float));
            if (lm_st) {
                dispatch_q4_stripe_quant_xb(g_dense_norm_tmp, 1u, hs);
                dispatch_q4_stripe_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, 1u, &top2_out[0]);
            } else {
                dispatch_quant_act(g_dense_norm_tmp, hs);
                dispatch_q4_gemv_top2_maybe_udma(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, &top2_out[0]);
            }
            lm_ticks = read_utimer() - tl0;
        } else {
            uint8_t *snap_buf = (D->snap_dsp_va != 0u && batch >= 2u) ? (uint8_t *)(uintptr_t)D->snap_dsp_va : NULL;
            uint32_t snap_stride_f32 = D->snap_step_stride >> 2;
            float *h_b = (float *)(g_prefill_l2 + 0u);
            __builtin_memcpy(h_b, h_in, (size_t)batch * hs * sizeof(float));
            for (uint32_t si = 0u; si < D->num_slabs; si++) {
                const qwen35_slab_desc_t *sd = &slabs[si];
                const uint8_t *slab = (const uint8_t *)(uintptr_t)sd->slab_dsp_va;
                rc = run_qwen35_slab_batch_body(
                    slab, sd, D->pos0, batch, aux, kv_state_buf, snap_buf, snap_stride_f32, sub_ticks
                );
                if (rc != 0) goto done;
            }
            slabs_ticks = read_utimer() - ts0;
            uint64_t tl0 = read_utimer();
            for (uint32_t t = 0u; t < batch; t++) {
                dsp_rmsnorm_exact(h_b + (size_t)t * hs, final_norm_w, D->rms_norm_eps, hs, g_dense_norm_tmp + (size_t)t * hs);
            }
            __builtin_memcpy(norm_out, g_dense_norm_tmp, (size_t)batch * hs * sizeof(float));
            if (lm_st) {
                dispatch_q4_stripe_quant_xb(g_dense_norm_tmp, batch, hs);
                dispatch_q4_stripe_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, batch, top2_out);
            } else {
                dispatch_quant_xb(g_dense_norm_tmp, batch, hs);
                dispatch_q4_gemm_b_top2(lm_base, (const uint16_t *)(lm_base + D->lm_head_sc_off), vocab, hs, batch, top2_out);
            }
            lm_ticks = read_utimer() - tl0;
        }
    } else {
        rc = -2;
    }

done:
    {
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();
        hvx_leave(locked);
        if (rc != 0) return rc;
        stats[0] = c1 - c0;
        stats[1] = t1 - t0;
        stats[2] = ple_ticks;
        stats[3] = lm_ticks;
        for (uint32_t k = 0u; k < 7u; k++) stats[4u + k] = sub_ticks[k];
        stats[11] = slabs_ticks;
    }
    return 0;
}
