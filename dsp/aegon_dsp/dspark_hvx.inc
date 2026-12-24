// Pure-HVX + UDMA DSpark parallel block speculative drafter (FastRPC Method 31, subops 5/6).
//
// Included by `aegon_dsp_skel.c` right before `op_mtp_dispatch`.
// Reuses existing 4-HVX striped Q4_G32 + ping-pong UDMA GEMM (`dispatch_q4_stripe_gemm_b`),
// Zero-Shuffle FP16 `Vhf` GQA attention (`hvx_attn_gqa_fp16`), `dsp_rmsnorm`, `hvx_rope_head`,
// `hvx_silu_fast`, `mtp_dequant_q4_row_ex`, `aegon_f32_bits_order_key`, and existing L2 scratchpads
// (`g_l2_scratch`, `g_prefill_l2`) with zero static BSS growth and < 4 KB stack frames.

#ifndef AEGON_DSPARK_HVX_INC
#define AEGON_DSPARK_HVX_INC

#define DSPARK_SUBOP_INGEST  5u
#define DSPARK_SUBOP_DRAFT   6u

#define DSPARK_MAX_LAYERS    8u
#define DSPARK_MAX_BLOCK     16u

#define DSPARK_LM_HEAD_PLAIN   0u
#define DSPARK_LM_HEAD_STRIPED 1u

typedef struct {
    uint32_t input_ln_off;
    uint32_t post_attn_ln_off;
    uint32_t q_norm_off;
    uint32_t k_norm_off;
    uint32_t q_qs_off;
    uint32_t q_sc_off;
    uint32_t k_qs_off;
    uint32_t k_sc_off;
    uint32_t v_qs_off;
    uint32_t v_sc_off;
    uint32_t o_qs_off;
    uint32_t o_sc_off;
    uint32_t gate_qs_off;
    uint32_t gate_sc_off;
    uint32_t up_qs_off;
    uint32_t up_sc_off;
    uint32_t down_qs_off;
    uint32_t down_sc_off;
} dspark_layer_off_t;

_Static_assert(sizeof(dspark_layer_off_t) == 72u, "dspark_layer_off_t ABI size mismatch");

typedef struct {
    uint32_t subop;              // 5 = INGEST, 6 = DRAFT
    uint32_t lm_head_layout;     // 0 = plain Q4_G32, 1 = striped Q4_G32
    uint32_t num_layers;         // 1..=8 (5 for all DSpark models)
    uint32_t num_tap_layers;     // 1..=8 (5 for all DSpark models)

    uint32_t hidden_size;        // 2048 (multiple of 256, <= 2048)
    uint32_t intermediate_size;  // 6144 or 8192 (multiple of 256, <= 8192)
    uint32_t num_heads;          // 16 or 32
    uint32_t num_kv_heads;       // 2 or 8
    uint32_t head_dim;           // 64 or 128
    uint32_t vocab_size;         // 128000 or 130560
    uint32_t markov_rank;        // 256 (multiple of 256)
    uint32_t block_size;         // 7 or 9 (<= 16)

    uint32_t kv_window;          // live sliding-window size (e.g. 512, <= 2048)
    uint32_t kv_slot_cap;        // ring capacity >= kv_window + 2 * block_size (aligned to 16, >= 16)
    uint32_t kv_layer_stride;    // bytes per layer in kv_buf (K + V)
    uint32_t kv_v_off;           // bytes from layer K start to layer V start

    uint32_t ctx_len;            // INGEST: start_pos; DRAFT: total committed context positions P
    uint32_t n_tokens;           // INGEST: count of aux rows; DRAFT: 0
    uint32_t k_max;              // DRAFT: number of draft tokens requested (1..=block_size)
    uint32_t anchor_token;       // DRAFT: anchor token id

    float    rms_norm_eps;
    float    conf_bias;

    uint32_t weight_slab_va;     // 32-bit DSP VA of DSpark weight slab
    uint32_t kv_buf_va;          // 32-bit DSP VA of DSpark KV + base_logits slab
    uint32_t base_logits_off;    // byte offset inside kv_buf for fallback base_logits (when k*vocab*4 > 4MB)
    uint32_t lm_head_va;         // 32-bit DSP VA of target's mapped Q4_G32 lm_head (zero-copy)
    uint32_t lm_head_sc_off;     // byte offset to f16 scales inside target lm_head
    uint32_t aux_dsp_va;         // INGEST: non-zero => read aux directly from DSP VA; 0 => read pra[1]

    uint32_t mask_embed_off;     // f32[hidden_size] inside weight_slab
    uint32_t hidden_norm_off;    // f32[hidden_size]
    uint32_t final_norm_off;     // f32[hidden_size]
    uint32_t conf_w_off;         // f32[hidden_size + markov_rank]

    uint32_t fc_qs_off;
    uint32_t fc_sc_off;
    uint32_t markov_w1_qs_off;
    uint32_t markov_w1_sc_off;
    uint32_t markov_w2_qs_off;
    uint32_t markov_w2_sc_off;
    uint32_t reserved0;
    uint32_t reserved1;

    dspark_layer_off_t layers[DSPARK_MAX_LAYERS];
} dspark_desc_t;

_Static_assert(sizeof(dspark_desc_t) == 160u + DSPARK_MAX_LAYERS * 72u, "dspark_desc_t ABI size mismatch");
_Static_assert(__builtin_offsetof(dspark_desc_t, layers) == 160u, "dspark_desc_t layers offset mismatch");

typedef struct {
    uint32_t produced;
    uint32_t ctx_len_after;
    uint32_t tokens[DSPARK_MAX_BLOCK];
    float    conf_logits[DSPARK_MAX_BLOCK];
    float    conf_probs[DSPARK_MAX_BLOCK];
} dspark_out_t;

_Static_assert(sizeof(dspark_out_t) == 8u + DSPARK_MAX_BLOCK * 12u, "dspark_out_t ABI size mismatch");
_Static_assert(__builtin_offsetof(dspark_out_t, tokens) == 8u, "dspark_out_t tokens offset mismatch");
_Static_assert(__builtin_offsetof(dspark_out_t, conf_logits) == 8u + DSPARK_MAX_BLOCK * 4u, "dspark_out_t conf_logits offset mismatch");
_Static_assert(__builtin_offsetof(dspark_out_t, conf_probs) == 8u + DSPARK_MAX_BLOCK * 8u, "dspark_out_t conf_probs offset mismatch");

static inline void dspark_hvx_add_inplace(float *dst, const float *src, uint32_t n) {
    uint32_t i = 0u;
    if ((((uintptr_t)dst | (uintptr_t)src) & 127u) == 0u) {
        HVX_Vector *dv = (HVX_Vector *)dst;
        const HVX_Vector *sv = (const HVX_Vector *)src;
        uint32_t nv = n >> 5;
        for (uint32_t v = 0u; v < nv; v++) {
            dv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(dv[v], sv[v]));
        }
        i = nv << 5;
    }
    for (; i < n; i++) dst[i] += src[i];
}

static inline void dspark_hvx_silu_mul_inplace(float *gate, const float *up, uint32_t n) {
    uint32_t i = 0u;
    if ((((uintptr_t)gate | (uintptr_t)up) & 127u) == 0u) {
        HVX_Vector *gv = (HVX_Vector *)gate;
        const HVX_Vector *uv = (const HVX_Vector *)up;
        uint32_t nv = n >> 5;
        for (uint32_t v = 0u; v < nv; v++) {
            gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[v]), uv[v]));
        }
        i = nv << 5;
    }
    for (; i < n; i++) {
        float x = gate[i];
        gate[i] = (x / (1.0f + dsp_expf(-x))) * up[i];
    }
}

static inline float dspark_hvx_dot_f32(const float *a, const float *b, uint32_t n) {
    float acc = 0.0f;
    uint32_t i = 0u;
    if (n >= 32u) {
        HVX_Vector vacc = Q6_V_vzero();
        uint32_t aligned = ((((uintptr_t)a | (uintptr_t)b) & 127u) == 0u);
        uint32_t nv = n >> 5;
        if (aligned) {
            const HVX_Vector *av = (const HVX_Vector *)a;
            const HVX_Vector *bv = (const HVX_Vector *)b;
            for (uint32_t v = 0u; v < nv; v++) {
                vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_Vqf32_vmpy_VsfVsf(av[v], bv[v]));
            }
        } else {
            for (uint32_t v = 0u; v < nv; v++) {
                HVX_Vector va = hvx_load_unaligned(a + (v << 5));
                HVX_Vector vb = hvx_load_unaligned(b + (v << 5));
                vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_Vqf32_vmpy_VsfVsf(va, vb));
            }
        }
        acc = hvx_reduce_qf32_scalar(vacc);
        i = nv << 5;
    }
    for (; i < n; i++) acc += a[i] * b[i];
    return acc;
}

static inline uint32_t dspark_add_argmax_f32(const float *base, const float *delta, uint32_t n) {
    uint32_t best_id = 0u;
    uint32_t best_bits = 0xff800000u; // -inf
    uint32_t best_key = aegon_f32_bits_order_key(best_bits);
    int32_t  thresh = aegon_top2_hvx_thresh(best_bits);
    uint32_t i = 0u;

    if (n >= 32u && ((((uintptr_t)base | (uintptr_t)delta) & 127u) == 0u)) {
        const HVX_Vector *bv = (const HVX_Vector *)base;
        const HVX_Vector *dv = (const HVX_Vector *)delta;
        const HVX_Vector v_zero     = Q6_V_vzero();
        const HVX_Vector v_7fffffff = Q6_V_vsplat_R(0x7fffffff);
        const HVX_Vector v_7f800000 = Q6_V_vsplat_R(0x7f800000);
        const HVX_Vector v_7f7fffff = Q6_V_vsplat_R(0x7f7fffff);
        const HVX_Vector v_sign_bit = Q6_V_vsplat_R((int32_t)0x80000000u);
        uint32_t nv = n >> 5;
        float tmp[32] __attribute__((aligned(128)));
        for (uint32_t v = 0u; v < nv; v++) {
            HVX_Vector sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(bv[v], dv[v]));
            HVX_Vector v_pos     = Q6_Vw_vmax_VwVw(sum, v_zero);
            HVX_Vector v_neg     = Q6_Vw_vmin_VwVw(sum, v_zero);
            HVX_Vector v_neg_ord = Q6_Vw_vmin_VwVw(Q6_V_vxor_VV(v_neg, v_7fffffff), v_zero);
            HVX_Vector v_ord     = Q6_V_vor_VV(v_pos, v_neg_ord);
            HVX_Vector v_exp     = Q6_V_vand_VV(sum, v_7f800000);
            HVX_Vector v_nf_mask = Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(v_7f7fffff, v_exp), v_zero);
            HVX_Vector v_key     = Q6_Vw_vmax_VwVw(v_ord, Q6_V_vxor_VV(v_nf_mask, v_sign_bit));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 64));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 32));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 16));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 8));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 4));
            int32_t vmax_key = Q6_R_vextract_VR(v_key, 0);
            if (__builtin_expect(vmax_key == 0x7fffffff || vmax_key > thresh, 0)) {
                *(HVX_Vector *)tmp = sum;
                uint32_t rbase = v << 5;
                for (uint32_t lane = 0u; lane < 32u; lane++) {
                    uint32_t u;
                    __builtin_memcpy(&u, &tmp[lane], 4);
                    if (aegon_f32_bits_is_nan(u)) continue;
                    uint32_t k = aegon_f32_bits_order_key(u);
                    if (k > best_key || (k == best_key && (rbase + lane) < best_id)) {
                        best_key = k;
                        best_bits = u;
                        best_id = rbase + lane;
                        thresh = aegon_top2_hvx_thresh(best_bits);
                    }
                }
            }
        }
        i = nv << 5;
    }
    for (; i < n; i++) {
        float s = base[i] + delta[i];
        uint32_t u;
        __builtin_memcpy(&u, &s, 4);
        if (aegon_f32_bits_is_nan(u)) continue;
        uint32_t k = aegon_f32_bits_order_key(u);
        if (k > best_key || (k == best_key && i < best_id)) {
            best_key = k;
            best_bits = u;
            best_id = i;
        }
    }
    return best_id;
}

static inline uint32_t dspark_ring_slot(uint32_t pos, uint32_t cap) {
    if ((cap & (cap - 1u)) == 0u) return pos & (cap - 1u);
    while (pos >= cap) pos -= cap;
    return pos;
}

// Ingest n_tokens aux rows starting at D->ctx_len into all layers' FP16 Vhf context ring buffers.
// Context is projected by `RMSNorm(fc * aux)` with `hidden_norm`, then K (with k_norm + RoPE)
// and V are written to `slot = pos % kv_slot_cap` for each draft layer so unverified tokens
// within the guard slack never overwrite live slots in `[ctx_len - kv_window, ctx_len)`.
__attribute__((noinline))
static int dspark_ingest_aux(
    const dspark_desc_t *D,
    const float *aux_src,
    const float *rope_cs
) {
    uint32_t n_tok   = D->n_tokens;
    if (n_tok == 0u) return 0;

    uint32_t hs      = D->hidden_size;
    uint32_t aux_dim = D->num_tap_layers * hs;
    uint32_t n_kv    = D->num_kv_heads;
    uint32_t hd      = D->head_dim;
    uint32_t kv_dim  = n_kv * hd;
    uint32_t kv_cap  = D->kv_slot_cap;
    float    eps     = D->rms_norm_eps;

    const uint8_t *slab    = (const uint8_t *)(uintptr_t)D->weight_slab_va;
    uint8_t *kv_base       = (uint8_t *)(uintptr_t)D->kv_buf_va;
    const uint8_t *fc_qs   = slab + D->fc_qs_off;
    const uint16_t *fc_sc  = (const uint16_t *)(slab + D->fc_sc_off);
    const float *hid_norm  = (const float *)(slab + D->hidden_norm_off);

    // Scratch inside g_l2_scratch (768 KB):
    //   ctx_buf: 32 * 2048 * 4 = 256 KB @   0 KB
    //   k_buf:   32 *  512 * 4 =  64 KB @ 256 KB
    //   v_buf:   32 *  512 * 4 =  64 KB @ 320 KB
    float *ctx_buf = (float *)(g_l2_scratch +   0u * 1024u);
    float *k_buf   = (float *)(g_l2_scratch + 256u * 1024u);
    float *v_buf   = (float *)(g_l2_scratch + 320u * 1024u);
    _Static_assert(320u * 1024u + (size_t)MAX_PREFILL_B * 512u * sizeof(float) <= sizeof(g_l2_scratch), "dspark ingest scratch exceeds g_l2_scratch");

    uint32_t off = 0u;
    while (off < n_tok) {
        uint32_t chunk = n_tok - off;
        if (chunk > MAX_PREFILL_B) chunk = MAX_PREFILL_B;

        const float *aux_chunk = aux_src + (size_t)off * aux_dim;

        // 1. proj = aux @ fc.T, then ctx = RMSNorm(proj, hidden_norm)
        dispatch_q4_stripe_quant_xb(aux_chunk, chunk, aux_dim);
        dispatch_q4_stripe_gemm_b(fc_qs, fc_sc, hs, aux_dim, chunk, ctx_buf);
        for (uint32_t t = 0u; t < chunk; t++) {
            float *row = ctx_buf + (size_t)t * hs;
            dsp_rmsnorm(row, hid_norm, hs, eps, row);
        }

        // 2. Quantize ctx once, then project K/V for each draft layer
        dispatch_q4_stripe_quant_xb(ctx_buf, chunk, hs);

        for (uint32_t l = 0u; l < D->num_layers; l++) {
            const dspark_layer_off_t *L = &D->layers[l];
            dispatch_q4_stripe_gemm_b(
                slab + L->k_qs_off, (const uint16_t *)(slab + L->k_sc_off),
                kv_dim, hs, chunk, k_buf
            );
            dispatch_q4_stripe_gemm_b(
                slab + L->v_qs_off, (const uint16_t *)(slab + L->v_sc_off),
                kv_dim, hs, chunk, v_buf
            );

            const float *k_nw = (const float *)(slab + L->k_norm_off);
            uint16_t *kv_k_hf = (uint16_t *)(kv_base + (size_t)l * D->kv_layer_stride);
            uint16_t *kv_v_hf = (uint16_t *)(kv_base + (size_t)l * D->kv_layer_stride + D->kv_v_off);

            uint32_t slot = dspark_ring_slot(D->ctx_len + off, kv_cap);
            for (uint32_t t = 0u; t < chunk; t++) {
                const float *cos_t = rope_cs + (size_t)(off + t) * 128u;
                const float *sin_t = cos_t + 64u;
                for (uint32_t h = 0u; h < n_kv; h++) {
                    float *kh = k_buf + (size_t)t * kv_dim + (size_t)h * hd;
                    float *vh = v_buf + (size_t)t * kv_dim + (size_t)h * hd;
                    dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                    hvx_rope_head(kh, hd, cos_t, sin_t);
                    hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)h * kv_cap + slot) * hd, hd);
                    hvx_store_f32_as_vhf(vh, kv_v_hf + ((size_t)h * kv_cap + slot) * hd, hd);
                }
                if (++slot == kv_cap) slot = 0u;
            }
        }
        off += chunk;
    }
    return 0;
}

// Run one complete DSpark parallel block draft pass:
//   - 5 bidirectional Qwen3-style layers over [anchor, mask * (g - 1)]
//   - Target lm_head GEMM for ONLY the k_max requested rows (reusing target's mapped VA)
//   - Sequential Markov head + confidence head for s = 0..k_max
__attribute__((noinline))
static int dspark_run_draft(
    const dspark_desc_t *D,
    const float *anchor_embed,
    const float *rope_cs,
    dspark_out_t *out,
    uint64_t *out_attn_ticks,
    uint64_t *out_layers_ticks,
    uint64_t *out_head_ticks,
    uint64_t *out_markov_ticks
) {
    uint32_t hs      = D->hidden_size;
    uint32_t inter   = D->intermediate_size;
    uint32_t nh      = D->num_heads;
    uint32_t n_kv    = D->num_kv_heads;
    uint32_t hd      = D->head_dim;
    uint32_t q_dim   = nh * hd;
    uint32_t kv_dim  = n_kv * hd;
    uint32_t vocab   = D->vocab_size;
    uint32_t rank    = D->markov_rank;
    uint32_t g       = D->block_size;
    uint32_t k_keep  = D->k_max < g ? D->k_max : g;
    uint32_t kv_win     = D->kv_window;
    uint32_t kv_cap     = D->kv_slot_cap;
    uint32_t n_ctx      = D->ctx_len < kv_win ? D->ctx_len : kv_win;
    uint32_t start_pos  = D->ctx_len - n_ctx;
    uint32_t start_slot = dspark_ring_slot(start_pos, kv_cap);
    uint32_t blk_slot0  = dspark_ring_slot(D->ctx_len, kv_cap);
    uint32_t total_k    = n_ctx + g;
    float    eps     = D->rms_norm_eps;
    float    attn_scale = 1.0f / dsp_sqrtf((float)hd);

    const uint8_t *slab   = (const uint8_t *)(uintptr_t)D->weight_slab_va;
    uint8_t *kv_base      = (uint8_t *)(uintptr_t)D->kv_buf_va;
    const float *mask_emb = (const float *)(slab + D->mask_embed_off);
    const float *fin_norm = (const float *)(slab + D->final_norm_off);
    const float *conf_w   = (const float *)(slab + D->conf_w_off);

    // Scratchpad layout inside g_l2_scratch (768 KB, 128B aligned):
    //   h_buf:    g * hs    <=  9*2048*4 =  72 KB @   0 KB
    //   n_buf:    g * hs    <=  9*2048*4 =  72 KB @  72 KB
    //   q_buf:    g * q_dim <=  9*4096*4 = 144 KB @ 144 KB
    //   k_buf:    g * kvdim <=  9* 512*4 =  18 KB @ 288 KB
    //   v_buf:    g * kvdim <=  9* 512*4 =  18 KB @ 320 KB
    //   attn_out: g * q_dim <=  9*4096*4 = 144 KB @ 352 KB
    //   o_buf:    g * hs    <=  9*2048*4 =  72 KB @ 496 KB
    //   scores:   4 * stride <= 4*2080*4 =  33 KB @ 568 KB (total ~601 KB <= 768 KB)
    float *h_buf    = (float *)(g_l2_scratch +   0u * 1024u);
    float *n_buf    = (float *)(g_l2_scratch +  72u * 1024u);
    float *q_buf    = (float *)(g_l2_scratch + 144u * 1024u);
    float *k_buf    = (float *)(g_l2_scratch + 288u * 1024u);
    float *v_buf    = (float *)(g_l2_scratch + 320u * 1024u);
    float *attn_out = (float *)(g_l2_scratch + 352u * 1024u);
    float *o_buf    = (float *)(g_l2_scratch + 496u * 1024u);
    float *scores   = (float *)(g_l2_scratch + 568u * 1024u);
    _Static_assert(568u * 1024u + (size_t)MAX_WORKERS * 2080u * sizeof(float) <= sizeof(g_l2_scratch), "dspark draft scratch exceeds g_l2_scratch");

    // MLP scratch inside g_prefill_l2 (4 MB, free during transformer layers):
    //   mlp_gate: g * inter <= 9*8192*4 = 288 KB @   0 KB
    //   mlp_up:   g * inter <= 9*8192*4 = 288 KB @ 320 KB
    float *mlp_gate = (float *)(g_prefill_l2 +   0u * 1024u);
    float *mlp_up   = (float *)(g_prefill_l2 + 320u * 1024u);
    _Static_assert(320u * 1024u + 9u * 8192u * sizeof(float) <= sizeof(g_prefill_l2), "dspark MLP scratch exceeds g_prefill_l2");

    // 1. Embed [anchor, mask * (g - 1)]
    __builtin_memcpy(h_buf, anchor_embed, (size_t)hs * sizeof(float));
    for (uint32_t t = 1u; t < g; t++) {
        __builtin_memcpy(h_buf + (size_t)t * hs, mask_emb, (size_t)hs * sizeof(float));
    }

    uint32_t G = 0u;
    {
        uint32_t tmp = nh;
        while (tmp >= n_kv) { tmp -= n_kv; G++; }
    }
    uint32_t g_sz = ((G & 3u) == 0u) ? 4u : (((G & 1u) == 0u) ? 2u : 1u);
    uint32_t scores_stride = (total_k + 31u) & ~31u;
    if (scores_stride == 0u) scores_stride = 32u;
    if ((size_t)g_sz * scores_stride * sizeof(float) > 192u * 1024u) {
        return -3;
    }

    uint64_t t_layers0 = read_utimer();
    uint64_t attn_ticks = 0u;

    // 2. Five bidirectional Qwen3-style draft layers
    for (uint32_t l = 0u; l < D->num_layers; l++) {
        const dspark_layer_off_t *L = &D->layers[l];
        const float *in_ln   = (const float *)(slab + L->input_ln_off);
        const float *post_ln = (const float *)(slab + L->post_attn_ln_off);
        const float *q_nw    = (const float *)(slab + L->q_norm_off);
        const float *k_nw    = (const float *)(slab + L->k_norm_off);

        for (uint32_t t = 0u; t < g; t++) {
            dsp_rmsnorm(h_buf + (size_t)t * hs, in_ln, hs, eps, n_buf + (size_t)t * hs);
        }
        dispatch_q4_stripe_quant_xb(n_buf, g, hs);

        dispatch_q4_stripe_gemm_b(
            slab + L->q_qs_off, (const uint16_t *)(slab + L->q_sc_off),
            q_dim, hs, g, q_buf
        );
        dispatch_q4_stripe_gemm_b(
            slab + L->k_qs_off, (const uint16_t *)(slab + L->k_sc_off),
            kv_dim, hs, g, k_buf
        );
        dispatch_q4_stripe_gemm_b(
            slab + L->v_qs_off, (const uint16_t *)(slab + L->v_sc_off),
            kv_dim, hs, g, v_buf
        );

        uint64_t ta0 = read_utimer();

        // Q/K RMSNorm + RoPE; append ephemeral block K/V in ring slots [(ctx_len + t) % kv_cap]
        uint16_t *kv_k_hf = (uint16_t *)(kv_base + (size_t)l * D->kv_layer_stride);
        uint16_t *kv_v_hf = (uint16_t *)(kv_base + (size_t)l * D->kv_layer_stride + D->kv_v_off);
        uint32_t blk_slot = blk_slot0;
        for (uint32_t t = 0u; t < g; t++) {
            const float *cos_t = rope_cs + (size_t)t * 128u;
            const float *sin_t = cos_t + 64u;
            for (uint32_t qh = 0u; qh < nh; qh++) {
                float *qh_ptr = q_buf + (size_t)t * q_dim + (size_t)qh * hd;
                dsp_rmsnorm(qh_ptr, q_nw, hd, eps, qh_ptr);
                hvx_rope_head(qh_ptr, hd, cos_t, sin_t);
            }
            for (uint32_t kvh = 0u; kvh < n_kv; kvh++) {
                float *kh = k_buf + (size_t)t * kv_dim + (size_t)kvh * hd;
                float *vh = v_buf + (size_t)t * kv_dim + (size_t)kvh * hd;
                dsp_rmsnorm(kh, k_nw, hd, eps, kh);
                hvx_rope_head(kh, hd, cos_t, sin_t);
                hvx_store_f32_as_vhf(kh, kv_k_hf + ((size_t)kvh * kv_cap + blk_slot) * hd, hd);
                hvx_store_f32_as_vhf(vh, kv_v_hf + ((size_t)kvh * kv_cap + blk_slot) * hd, hd);
            }
            if (++blk_slot == kv_cap) blk_slot = 0u;
        }

        // Bidirectional FP16 Vhf GQA attention over live window [start_pos..ctx_len) + ephemeral block [ctx_len..ctx_len+g)
        for (uint32_t t = 0u; t < g; t++) {
            for (uint32_t kvh = 0u; kvh < n_kv; kvh++) {
                const uint16_t *k_hb = kv_k_hf + (size_t)kvh * kv_cap * hd;
                const uint16_t *v_hb = kv_v_hf + (size_t)kvh * kv_cap * hd;
                uint32_t h_base = kvh * G;
                for (uint32_t gh = 0u; gh < G; gh += g_sz) {
                    uint32_t h0 = h_base + gh;
                    hvx_attn_gqa_fp16(
                        q_buf + (size_t)t * q_dim + (size_t)h0 * hd,
                        k_hb,
                        v_hb,
                        NULL,
                        attn_out + (size_t)t * q_dim + (size_t)h0 * hd,
                        scores,
                        scores_stride,
                        attn_scale,
                        g_sz,
                        hd,
                        kv_cap,
                        1u,
                        start_slot,
                        total_k
                    );
                }
            }
        }
        attn_ticks += read_utimer() - ta0;

        // O projection + residual
        dispatch_q4_stripe_quant_xb(attn_out, g, q_dim);
        dispatch_q4_stripe_gemm_b(
            slab + L->o_qs_off, (const uint16_t *)(slab + L->o_sc_off),
            hs, q_dim, g, o_buf
        );
        dspark_hvx_add_inplace(h_buf, o_buf, g * hs);

        // Post-attention norm + SwiGLU MLP + residual
        for (uint32_t t = 0u; t < g; t++) {
            dsp_rmsnorm(h_buf + (size_t)t * hs, post_ln, hs, eps, n_buf + (size_t)t * hs);
        }
        dispatch_q4_stripe_quant_xb(n_buf, g, hs);
        dispatch_q4_stripe_gemm_b(
            slab + L->gate_qs_off, (const uint16_t *)(slab + L->gate_sc_off),
            inter, hs, g, mlp_gate
        );
        dispatch_q4_stripe_gemm_b(
            slab + L->up_qs_off, (const uint16_t *)(slab + L->up_sc_off),
            inter, hs, g, mlp_up
        );
        dspark_hvx_silu_mul_inplace(mlp_gate, mlp_up, g * inter);
        dispatch_q4_stripe_quant_xb(mlp_gate, g, inter);
        dispatch_q4_stripe_gemm_b(
            slab + L->down_qs_off, (const uint16_t *)(slab + L->down_sc_off),
            hs, inter, g, o_buf
        );
        dspark_hvx_add_inplace(h_buf, o_buf, g * hs);
    }

    // 3. Final RMSNorm (only k_keep rows needed for lm_head + confidence head)
    for (uint32_t t = 0u; t < k_keep; t++) {
        dsp_rmsnorm(h_buf + (size_t)t * hs, fin_norm, hs, eps, n_buf + (size_t)t * hs);
    }
    uint64_t t_layers1 = read_utimer();

    // 4. Target lm_head GEMM for ONLY k_keep rows (reusing target's mapped VA)
    //    Use L2-resident g_prefill_l2 (4 MB) when k_keep * vocab * 4 fits; otherwise kv_buf fallback.
    size_t base_bytes = (size_t)k_keep * vocab * sizeof(float);
    float *base_logits = (base_bytes <= sizeof(g_prefill_l2))
        ? (float *)g_prefill_l2
        : (float *)(kv_base + D->base_logits_off);

    const uint8_t  *lm_qs = (const uint8_t *)(uintptr_t)D->lm_head_va;
    const uint16_t *lm_sc = (const uint16_t *)(lm_qs + D->lm_head_sc_off);
    if (D->lm_head_layout == DSPARK_LM_HEAD_STRIPED) {
        dispatch_q4_stripe_quant_xb(n_buf, k_keep, hs);
        dispatch_q4_stripe_gemm_b(lm_qs, lm_sc, vocab, hs, k_keep, base_logits);
    } else {
        dispatch_quant_xb(n_buf, k_keep, hs);
        dispatch_q4_gemm_b(lm_qs, lm_sc, vocab, hs, k_keep, base_logits);
    }
    uint64_t t_head1 = read_utimer();

    // 5. Sequential Markov head + confidence head for s = 0..k_keep
    //    n_buf is at g_l2_scratch + 72 KB (size <= 72 KB); place e_buf @ 144 KB, markov_out @ 160 KB (<= 524 KB).
    float *e_buf      = (float *)(g_l2_scratch + 144u * 1024u);
    float *markov_out = (float *)(g_l2_scratch + 160u * 1024u);
    if ((size_t)vocab * sizeof(float) > (768u - 160u) * 1024u) {
        return -3;
    }

    const uint8_t  *mw1_qs = slab + D->markov_w1_qs_off;
    const uint16_t *mw1_sc = (const uint16_t *)(slab + D->markov_w1_sc_off);
    const uint8_t  *mw2_qs = slab + D->markov_w2_qs_off;
    const uint16_t *mw2_sc = (const uint16_t *)(slab + D->markov_w2_sc_off);

    uint32_t prev = D->anchor_token;
    for (uint32_t s = 0u; s < k_keep; s++) {
        if (prev >= vocab) return -2;
        mtp_dequant_q4_row_ex(mw1_qs, mw1_sc, prev, rank, MTP_Q4_LAYOUT_STRIPED, e_buf);
        const float *h_s = n_buf + (size_t)s * hs;
        float conf_logit = dspark_hvx_dot_f32(h_s, conf_w, hs)
            + dspark_hvx_dot_f32(e_buf, conf_w + hs, rank)
            + D->conf_bias;
        float conf_prob = 1.0f / (1.0f + dsp_expf(-conf_logit));

        dispatch_q4_stripe_quant_xb(e_buf, 1u, rank);
        dispatch_q4_stripe_gemm_b(mw2_qs, mw2_sc, vocab, rank, 1u, markov_out);

        uint32_t next_tok = dspark_add_argmax_f32(
            base_logits + (size_t)s * vocab,
            markov_out,
            vocab
        );
        out->tokens[s] = next_tok;
        out->conf_logits[s] = conf_logit;
        out->conf_probs[s] = conf_prob;
        prev = next_tok;
    }
    uint64_t t_markov1 = read_utimer();

    out->produced = k_keep;
    out->ctx_len_after = D->ctx_len;
    *out_attn_ticks   = attn_ticks;
    *out_layers_ticks = t_layers1 - t_layers0;
    *out_head_ticks   = t_head1 - t_layers1;
    *out_markov_ticks = t_markov1 - t_head1;
    return 0;
}

// FastRPC Method 31 (sub-ops 5/6): DSpark parallel block speculative drafter.
//   in[0]: dspark_desc_t
//   in[1]: INGEST (aux_dsp_va == 0): aux_f32[n_tokens * aux_dim], or 4 B dummy when aux_dsp_va != 0;
//          DRAFT: anchor_embed[hidden_size] (f32)
//   in[2]: rope_cs (INGEST: n_tokens * 128 f32; DRAFT: block_size * 128 f32)
//   out[0]: dspark_out_t
//   out[1]: uint64_t[8] stats { cycles, total_ticks, sub_ticks0, layers_ticks, head_ticks, markov_ticks, produced, 0 }
__attribute__((noinline))
static int op_dspark(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    if (!g_ctx.initialized || n_in < 3u || n_out < 2u) return -1;
    if (pra[0].buf.nLen < sizeof(dspark_desc_t)) return -2;
    if (pra[n_in].buf.nLen < sizeof(dspark_out_t)) return -2;
    if (pra[n_in + 1u].buf.nLen < 8u * sizeof(uint64_t)) return -2;
    if (g_ctx.xb_lohi_st_vtcm == NULL) return -2;

    const dspark_desc_t *D = (const dspark_desc_t *)pra[0].buf.pv;
    uint32_t hs      = D->hidden_size;
    uint32_t inter   = D->intermediate_size;
    uint32_t nh      = D->num_heads;
    uint32_t n_kv    = D->num_kv_heads;
    uint32_t hd      = D->head_dim;
    uint32_t q_dim   = nh * hd;
    uint32_t kv_dim  = n_kv * hd;
    uint32_t vocab   = D->vocab_size;
    uint32_t rank    = D->markov_rank;
    uint32_t g       = D->block_size;

    if (D->subop != DSPARK_SUBOP_INGEST && D->subop != DSPARK_SUBOP_DRAFT) return -2;
    if (D->lm_head_layout > DSPARK_LM_HEAD_STRIPED) return -2;
    if (D->num_layers == 0u || D->num_layers > DSPARK_MAX_LAYERS) return -2;
    if (D->num_tap_layers == 0u || D->num_tap_layers > 8u) return -2;
    if (hs == 0u || hs > 2048u || (hs & 255u) != 0u) return -2;
    if (D->num_tap_layers * hs > 16384u) return -2;
    if (inter == 0u || inter > 8192u || (inter & 255u) != 0u) return -2;
    if (nh == 0u || n_kv == 0u || q_dim > 4096u || kv_dim > 512u) return -2;
    if (hd != 64u && hd != 128u) return -2;
    {
        uint32_t rem = nh;
        while (rem >= n_kv) rem -= n_kv;
        if (rem != 0u) return -2;
    }
    if (vocab == 0u || vocab > 155648u) return -2;
    if (rank == 0u || (rank & 255u) != 0u || rank > 1024u) return -2;
    if (g < 2u || g > 9u) return -2;
    if (D->kv_window == 0u || D->kv_window > 2048u) return -2;
    if (D->kv_slot_cap < 16u || D->kv_slot_cap < D->kv_window + 2u * g) return -2;
    if (D->weight_slab_va == 0u || D->kv_buf_va == 0u || D->lm_head_va == 0u) return -2;

    dspark_out_t *out = (dspark_out_t *)pra[n_in].buf.pv;
    uint64_t *stats   = (uint64_t *)pra[n_in + 1u].buf.pv;
    __builtin_memset(out, 0, sizeof(*out));

    int locked = hvx_enter();
    uint64_t c0 = read_upcycle();
    uint64_t t0 = read_utimer();
    uint64_t sub0_ticks = 0u, layers_ticks = 0u, head_ticks = 0u, markov_ticks = 0u;
    int rc = 0;

    if (D->subop == DSPARK_SUBOP_INGEST) {
        uint32_t n_tok = D->n_tokens;
        uint32_t aux_dim = D->num_tap_layers * hs;
        if (n_tok > 0u) {
            if (pra[2].buf.nLen < (size_t)n_tok * 128u * sizeof(float)) {
                rc = -2;
                goto done;
            }
            const float *aux_src;
            if (D->aux_dsp_va != 0u) {
                aux_src = (const float *)(uintptr_t)D->aux_dsp_va;
            } else {
                if (pra[1].buf.nLen < (size_t)n_tok * aux_dim * sizeof(float)) {
                    rc = -2;
                    goto done;
                }
                aux_src = (const float *)pra[1].buf.pv;
            }
            const float *rope_cs = (const float *)pra[2].buf.pv;
            uint64_t ti0 = read_utimer();
            rc = dspark_ingest_aux(D, aux_src, rope_cs);
            sub0_ticks = read_utimer() - ti0;
        }
        out->produced = 0u;
        out->ctx_len_after = D->ctx_len + n_tok;
    } else {
        if (D->k_max == 0u || D->k_max > g) {
            rc = -2;
            goto done;
        }
        if (pra[1].buf.nLen < (size_t)hs * sizeof(float)
            || pra[2].buf.nLen < (size_t)g * 128u * sizeof(float)) {
            rc = -2;
            goto done;
        }
        const float *anchor_embed = (const float *)pra[1].buf.pv;
        const float *rope_cs      = (const float *)pra[2].buf.pv;
        rc = dspark_run_draft(
            D, anchor_embed, rope_cs, out,
            &sub0_ticks, &layers_ticks, &head_ticks, &markov_ticks
        );
    }

done:
    {
        uint64_t t1 = read_utimer();
        uint64_t c1 = read_upcycle();
        hvx_leave(locked);
        if (rc != 0) return rc;
        stats[0] = c1 - c0;
        stats[1] = t1 - t0;
        stats[2] = sub0_ticks;
        stats[3] = layers_ticks;
        stats[4] = head_ticks;
        stats[5] = markov_ticks;
        stats[6] = out->produced;
        stats[7] = 0u;
    }
    return 0;
}

#endif // AEGON_DSPARK_HVX_INC
