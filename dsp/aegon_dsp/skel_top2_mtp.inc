// Top-2 tracking and MTP drafter helpers. Host tests extract the blocks between the AEGON_*_BEGIN/END marks.
// Part of aegon_dsp_skel.c, included there in order.

#pragma region AEGON_TOP2
#define AEGON_TOP2_MAX_B       8u
#define AEGON_TOP2_TILE_ROWS   256u
#define AEGON_GEMV_FLAG_TOP2      1u
#define AEGON_GEMV_FLAG_STRIPE    2u
#define AEGON_GEMV_FLAG_HMX       4u
#define AEGON_GEMV_FLAG_HMX_BENCH 8u

typedef struct {
    uint32_t best_id;      // lowest index achieving best_bits (0 if all entries are -Inf/NaN)
    uint32_t best_bits;    // IEEE-754 f32 bits of max value (0xff800000 = -Inf if none > -Inf)
    uint32_t second_id;    // lowest index achieving second_bits (0xffffffff if none strictly < best)
    uint32_t second_bits;  // IEEE-754 f32 bits of max value strictly < best (0xff800000 = -Inf if none)
    uint32_t flags;        // bit 0: has_non_finite (any NaN or +/-Inf encountered)
    uint32_t reserved;
} aegon_top2_t;
_Static_assert(sizeof(aegon_top2_t) == 24u, "aegon_top2_t ABI size mismatch");
_Static_assert(__builtin_offsetof(aegon_top2_t, second_id) == 8u, "aegon_top2_t second_id offset mismatch");
_Static_assert(__builtin_offsetof(aegon_top2_t, flags) == 16u, "aegon_top2_t flags offset mismatch");

static inline int aegon_f32_bits_is_non_finite(uint32_t u) {
    return (u & 0x7f800000u) == 0x7f800000u;
}

static inline int aegon_f32_bits_is_nan(uint32_t u) {
    return (u & 0x7fffffffu) > 0x7f800000u;
}

// Total order key for non-NaN IEEE-754 binary32 values, normalizing -0.0 to +0.0.
// Safe under -ffinite-math-only because all comparisons happen on uint32_t bits.
static inline uint32_t aegon_f32_bits_order_key(uint32_t u) {
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static inline void aegon_top2_init(aegon_top2_t *st) {
    st->best_id     = 0u;
    st->best_bits   = 0xff800000u;
    st->second_id   = 0xffffffffu;
    st->second_bits = 0xff800000u;
    st->flags       = 0u;
    st->reserved    = 0u;
}

static inline int32_t aegon_top2_hvx_thresh(uint32_t sec_bits) {
    if (sec_bits == 0xff800000u) return (int32_t)0x80000000u; // -Inf: every finite lane passes
    if (sec_bits == 0x00000000u || sec_bits == 0x80000000u) return -2; // conservative for -0.0 / +0.0
    return (sec_bits & 0x80000000u) ? (int32_t)(sec_bits ^ 0x7fffffffu) : (int32_t)sec_bits;
}

static inline void aegon_top2_update_slice(
    aegon_top2_t *st, const float *vals, uint32_t base_idx, uint32_t count
) {
    uint32_t best_id   = st->best_id;
    uint32_t best_bits = st->best_bits;
    uint32_t kb        = aegon_f32_bits_order_key(best_bits);
    uint32_t sec_id    = st->second_id;
    uint32_t sec_bits  = st->second_bits;
    uint32_t ks        = aegon_f32_bits_order_key(sec_bits);
    uint32_t flags     = st->flags;
    int32_t  thresh    = aegon_top2_hvx_thresh(sec_bits);

    uint32_t i = 0u;
    if (count >= 32u) {
        const uint32_t aligned = (((uintptr_t)vals) & 127u) == 0u;
        const HVX_Vector v_zero     = Q6_V_vzero();
        const HVX_Vector v_7fffffff = Q6_V_vsplat_R(0x7fffffff);
        const HVX_Vector v_7f800000 = Q6_V_vsplat_R(0x7f800000);
        const HVX_Vector v_7f7fffff = Q6_V_vsplat_R(0x7f7fffff);
        const HVX_Vector v_sign_bit = Q6_V_vsplat_R((int32_t)0x80000000u);

        for (; i + 32u <= count; i += 32u) {
            HVX_Vector v = aligned
                ? *(const HVX_Vector *)(vals + i)
                : hvx_load_unaligned(vals + i);

            // Signed-ordered int32 map for all finite lanes; any NaN/Inf maps to INT32_MAX (0x7fffffff).
            HVX_Vector v_pos     = Q6_Vw_vmax_VwVw(v, v_zero);
            HVX_Vector v_neg     = Q6_Vw_vmin_VwVw(v, v_zero);
            HVX_Vector v_neg_ord = Q6_Vw_vmin_VwVw(Q6_V_vxor_VV(v_neg, v_7fffffff), v_zero);
            HVX_Vector v_ord     = Q6_V_vor_VV(v_pos, v_neg_ord);
            HVX_Vector v_exp     = Q6_V_vand_VV(v, v_7f800000);
            HVX_Vector v_nf_mask = Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(v_7f7fffff, v_exp), v_zero);
            HVX_Vector v_key     = Q6_Vw_vmax_VwVw(v_ord, Q6_V_vxor_VV(v_nf_mask, v_sign_bit));

            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 64));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 32));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 16));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 8));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 4));
            int32_t vmax_key = Q6_R_vextract_VR(v_key, 0);

            if (__builtin_expect(vmax_key == 0x7fffffff || vmax_key > thresh, 0)) {
                for (uint32_t j = 0u; j < 32u; j++) {
                    uint32_t u;
                    __builtin_memcpy(&u, vals + i + j, sizeof(u));
                    if (__builtin_expect(aegon_f32_bits_is_non_finite(u), 0)) {
                        flags |= 1u;
                        if (aegon_f32_bits_is_nan(u)) continue;
                    }
                    uint32_t k = aegon_f32_bits_order_key(u);
                    if (k > ks) {
                        if (k > kb) {
                            if (best_bits != 0xff800000u) {
                                sec_id   = best_id;
                                sec_bits = best_bits;
                                ks       = kb;
                                thresh   = aegon_top2_hvx_thresh(sec_bits);
                            }
                            best_id   = base_idx + i + j;
                            best_bits = u;
                            kb        = k;
                        } else if (k < kb) {
                            sec_id   = base_idx + i + j;
                            sec_bits = u;
                            ks       = k;
                            thresh   = aegon_top2_hvx_thresh(sec_bits);
                        }
                    }
                }
            }
        }
    }

    for (; i < count; i++) {
        uint32_t u;
        __builtin_memcpy(&u, vals + i, sizeof(u));
        if (__builtin_expect(aegon_f32_bits_is_non_finite(u), 0)) {
            flags |= 1u;
            if (aegon_f32_bits_is_nan(u)) continue;
        }
        uint32_t k = aegon_f32_bits_order_key(u);
        if (__builtin_expect(k > ks, 0)) {
            if (k > kb) {
                if (best_bits != 0xff800000u) {
                    sec_id   = best_id;
                    sec_bits = best_bits;
                    ks       = kb;
                }
                best_id   = base_idx + i;
                best_bits = u;
                kb        = k;
            } else if (k < kb) {
                sec_id   = base_idx + i;
                sec_bits = u;
                ks       = k;
            }
        }
    }

    st->best_id     = best_id;
    st->best_bits   = best_bits;
    st->second_id   = sec_id;
    st->second_bits = sec_bits;
    st->flags       = flags;
}

static inline void aegon_top2_update_second(
    aegon_top2_t *st, uint32_t cand_id, uint32_t cand_bits
) {
    if (cand_bits == 0xff800000u) return;
    uint32_t kc = aegon_f32_bits_order_key(cand_bits);
    uint32_t ks = aegon_f32_bits_order_key(st->second_bits);
    if (kc > ks || (kc == ks && st->second_bits != 0xff800000u && cand_id < st->second_id)) {
        st->second_id   = cand_id;
        st->second_bits = cand_bits;
    }
}

// Merge rhs into acc, where all row indices in rhs are strictly greater than all in acc.
static inline void aegon_top2_merge(aegon_top2_t *acc, const aegon_top2_t *rhs) {
    acc->flags |= rhs->flags;
    uint32_t ka = aegon_f32_bits_order_key(acc->best_bits);
    uint32_t kr = aegon_f32_bits_order_key(rhs->best_bits);
    if (kr > ka) {
        uint32_t prev_id   = acc->best_id;
        uint32_t prev_bits = acc->best_bits;
        acc->best_id     = rhs->best_id;
        acc->best_bits   = rhs->best_bits;
        acc->second_id   = rhs->second_id;
        acc->second_bits = rhs->second_bits;
        aegon_top2_update_second(acc, prev_id, prev_bits);
    } else if (kr < ka) {
        aegon_top2_update_second(acc, rhs->best_id, rhs->best_bits);
    } else {
        aegon_top2_update_second(acc, rhs->second_id, rhs->second_bits);
    }
}
#pragma endregion AEGON_TOP2

#pragma region AEGON_MTP_QWEN35
#define MTP_SUBOP_QWEN35_COMMIT 1u
#define MTP_SUBOP_QWEN35_DRAFT  2u
#define MTP_SUBOP_Q8_BENCH      3u
#define MTP_SUBOP_GEMMA4_DRAFT  4u
#define MTP_LM_HEAD_LAYOUT_PLAIN   0u
#define MTP_LM_HEAD_LAYOUT_STRIPED 1u
#define MTP_MAX_DRAFT_K         16u
#define MTP_MAX_EXTRA_SHORTLIST 2048u
#define MTP_GEMMA4_MAX_LAYERS   8u

typedef struct {
    uint32_t subop;              // MTP_SUBOP_QWEN35_COMMIT or MTP_SUBOP_QWEN35_DRAFT
    uint32_t mat_dtype;          // MAT_DTYPE_Q4_G32 (0) or MAT_DTYPE_Q8_G32 (4)
    uint32_t lm_head_dtype;      // MAT_DTYPE_Q4_G32 (0)
    uint32_t lm_head_layout;     // 0 = legacy Q4_G32 SoA, 1 = word-striped Q4_G32 SoA

    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t vocab_size;
    uint32_t shortlist_n;

    uint32_t kv_capacity;
    uint32_t kv_len0;
    uint32_t n_commit;
    uint32_t k_max;

    uint32_t n_extra;
    uint32_t last_token;
    float    rms_norm_eps;
    float    conf_threshold;

    uint32_t weight_slab_va;
    uint32_t kv_buf_va;
    uint32_t kv_v_off;
    uint32_t lm_head_va;
    uint32_t lm_head_sc_off;
    uint32_t kv_format;          // KV_FMT_F16 (1) or KV_FMT_Q8 (2) for MTP's own KV cache

    uint32_t pre_fc_norm_e_off;
    uint32_t pre_fc_norm_h_off;
    uint32_t input_ln_off;
    uint32_t q_norm_off;
    uint32_t k_norm_off;
    uint32_t post_attn_ln_off;
    uint32_t final_norm_off;
    uint32_t reserved1;

    uint32_t fc_qs_off,   fc_sc_off;
    uint32_t q_qs_off,    q_sc_off;
    uint32_t k_qs_off,    k_sc_off;
    uint32_t v_qs_off,    v_sc_off;
    uint32_t o_qs_off,    o_sc_off;
    uint32_t gate_qs_off, gate_sc_off;
    uint32_t up_qs_off,   up_sc_off;
    uint32_t down_qs_off, down_sc_off;
} mtp_qwen35_desc_t;
_Static_assert(sizeof(mtp_qwen35_desc_t) == 200u, "mtp_qwen35_desc_t ABI size mismatch");
_Static_assert(__builtin_offsetof(mtp_qwen35_desc_t, weight_slab_va) == 80u, "mtp_qwen35_desc_t weight_slab_va offset mismatch");
_Static_assert(__builtin_offsetof(mtp_qwen35_desc_t, fc_qs_off) == 136u, "mtp_qwen35_desc_t fc_qs_off offset mismatch");

typedef struct {
    uint32_t is_sliding;
    uint32_t head_dim;
    float    layer_scalar;
    uint32_t in_ln_off;
    uint32_t q_qs_off;
    uint32_t q_sc_off;
    uint32_t q_norm_off;
    uint32_t o_qs_off;
    uint32_t o_sc_off;
    uint32_t post_attn_ln_off;
    uint32_t pre_ffn_ln_off;
    uint32_t gate_qs_off;
    uint32_t gate_sc_off;
    uint32_t up_qs_off;
    uint32_t up_sc_off;
    uint32_t down_qs_off;
    uint32_t down_sc_off;
    uint32_t post_ffn_ln_off;
} mtp_gemma4_layer_desc_t;
_Static_assert(sizeof(mtp_gemma4_layer_desc_t) == 72u, "mtp_gemma4_layer_desc_t ABI size mismatch");

typedef struct {
    uint32_t subop;                  // MTP_SUBOP_GEMMA4_DRAFT (4)
    uint32_t lm_head_dtype;          // MAT_DTYPE_Q4_G32 (0)
    uint32_t lm_head_layout;         // 0 = legacy Q4_G32 SoA, 1 = striped Q4_G32 SoA
    uint32_t use_ordered_embeddings; // 0 = dense head, 1 = clustered top-k head

    uint32_t backbone_hidden_size;   // 1536 (E2B) or 2560 (E4B)
    uint32_t hidden_size;            // 256
    uint32_t intermediate_size;      // 2048
    uint32_t num_layers;             // 4 (<= MTP_GEMMA4_MAX_LAYERS)

    uint32_t num_heads;              // 4
    uint32_t num_kv_heads;           // 1 (E2B) or 2 (E4B)
    uint32_t head_dim;               // 256
    uint32_t global_head_dim;        // 512

    uint32_t sliding_window;         // 512
    uint32_t vocab_size;             // 262144
    uint32_t num_centroids;          // 2048
    uint32_t top_k;                  // 32

    uint32_t per_centroid;           // 128
    uint32_t k_max;                  // 1..=MTP_MAX_DRAFT_K
    uint32_t last_token;
    uint32_t kv_len;                 // committed target session pos

    uint32_t sw_kv_cap;
    uint32_t fl_kv_cap;
    uint32_t sw_k_off;
    uint32_t sw_v_off;

    uint32_t fl_k_off;
    uint32_t fl_v_off;
    float    rms_norm_eps;
    float    embed_scale;

    float    conf_threshold;
    uint32_t weight_slab_va;
    uint32_t head_qs_va;
    uint32_t head_sc_off;

    uint32_t token_ordering_off;
    uint32_t target_kv_va;
    uint32_t target_lm_head_va;
    uint32_t target_lm_head_sc_off;

    uint32_t pre_qs_off;
    uint32_t pre_sc_off;
    uint32_t post_qs_off;
    uint32_t post_sc_off;

    uint32_t final_norm_off;
    uint32_t centroids_qs_off;
    uint32_t centroids_sc_off;
    uint32_t kv_format;              // KV_FMT_F16 (1) or KV_FMT_Q8 (2) of TARGET KV cache

    mtp_gemma4_layer_desc_t layers[MTP_GEMMA4_MAX_LAYERS];
} mtp_gemma4_desc_t;
_Static_assert(sizeof(mtp_gemma4_desc_t) == 752u, "mtp_gemma4_desc_t ABI size mismatch");
_Static_assert(__builtin_offsetof(mtp_gemma4_desc_t, layers) == 176u, "mtp_gemma4_desc_t layers offset mismatch");

typedef struct {
    uint32_t produced;
    uint32_t kv_len_after_commit;
    uint32_t tokens[MTP_MAX_DRAFT_K];
    float    probs[MTP_MAX_DRAFT_K];
} mtp_draft_out_t;
_Static_assert(sizeof(mtp_draft_out_t) == 136u, "mtp_draft_out_t ABI size mismatch");
_Static_assert(__builtin_offsetof(mtp_draft_out_t, tokens) == 8u, "mtp_draft_out_t tokens offset mismatch");
_Static_assert(__builtin_offsetof(mtp_draft_out_t, probs) == 72u, "mtp_draft_out_t probs offset mismatch");

#include "mtp_target_q4.inc"

static inline void mtp_dequant_q4_row(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t row, uint32_t cols, float *out
) {
    mtp_dequant_q4_target_row(qs_all, sc_all, row, cols, MTP_Q4_LAYOUT_LEGACY, 1.0f, out);
}

static inline void mtp_dequant_q4_row_ex(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t row, uint32_t cols, uint32_t layout, float *out
) {
    mtp_dequant_q4_target_row(qs_all, sc_all, row, cols, layout, 1.0f, out);
}

// Sum exp(v - best_val) for all finite lanes with (v - best_val) > -20.0f, matching FastQwen35MtpDrafter.
// Uses an HVX 32-lane integer prefilter (safe under -ffinite-math-only) to skip inactive vectors,
// and vectorized 32-lane hvx_expf_fast accumulation on active finite vectors (~30x faster than scalar expf).
static inline float mtp_shortlist_sum_exp_slice(
    const float *vals, uint32_t count, float best_val
) {
    uint32_t best_bits;
    __builtin_memcpy(&best_bits, &best_val, sizeof(best_bits));
    uint32_t best_finite = !aegon_f32_bits_is_non_finite(best_bits);

    float cut_f = best_val - 20.0f;
    uint32_t cut_bits;
    __builtin_memcpy(&cut_bits, &cut_f, sizeof(cut_bits));
    int32_t thresh = aegon_top2_hvx_thresh(cut_bits);

    float sum = 0.0f;
    uint32_t i = 0u;
    if (count >= 32u && best_finite) {
        const uint32_t aligned = (((uintptr_t)vals) & 127u) == 0u;
        const HVX_Vector v_zero     = Q6_V_vzero();
        const HVX_Vector v_7fffffff = Q6_V_vsplat_R(0x7fffffff);
        const HVX_Vector v_7f800000 = Q6_V_vsplat_R(0x7f800000);
        const HVX_Vector v_7f7fffff = Q6_V_vsplat_R(0x7f7fffff);
        const HVX_Vector v_sign_bit = Q6_V_vsplat_R((int32_t)0x80000000u);
        const HVX_Vector v_best     = hvx_splat_f32(best_val);
        HVX_Vector v_acc            = v_zero;

        for (; i + 32u <= count; i += 32u) {
            HVX_Vector v = aligned
                ? *(const HVX_Vector *)(vals + i)
                : hvx_load_unaligned(vals + i);

            HVX_Vector v_pos     = Q6_Vw_vmax_VwVw(v, v_zero);
            HVX_Vector v_neg     = Q6_Vw_vmin_VwVw(v, v_zero);
            HVX_Vector v_neg_ord = Q6_Vw_vmin_VwVw(Q6_V_vxor_VV(v_neg, v_7fffffff), v_zero);
            HVX_Vector v_ord     = Q6_V_vor_VV(v_pos, v_neg_ord);
            HVX_Vector v_exp     = Q6_V_vand_VV(v, v_7f800000);
            HVX_Vector v_nf_mask = Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(v_7f7fffff, v_exp), v_zero);
            HVX_Vector v_key     = Q6_Vw_vmax_VwVw(v_ord, Q6_V_vxor_VV(v_nf_mask, v_sign_bit));

            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 64));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 32));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 16));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 8));
            v_key = Q6_Vw_vmax_VwVw(v_key, Q6_V_vror_VR(v_key, 4));
            int32_t vmax_key = Q6_R_vextract_VR(v_key, 0);

            if (__builtin_expect(vmax_key == 0x7fffffff, 0)) {
                for (uint32_t j = 0u; j < 32u; j++) {
                    uint32_t u;
                    __builtin_memcpy(&u, vals + i + j, sizeof(u));
                    if (__builtin_expect(aegon_f32_bits_is_non_finite(u), 0)) continue;
                    float d = vals[i + j] - best_val;
                    if (d > -20.0f) sum += dsp_expf(d);
                }
            } else if (vmax_key >= thresh) {
                HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v, v_best));
                v_acc = Q6_Vqf32_vadd_Vqf32Vsf(v_acc, hvx_expf_fast(d));
            }
        }
        sum += hvx_reduce_qf32_scalar(v_acc);
    }

    for (; i < count; i++) {
        uint32_t u;
        __builtin_memcpy(&u, vals + i, sizeof(u));
        if (__builtin_expect(aegon_f32_bits_is_non_finite(u), 0)) continue;
        float d = vals[i] - best_val;
        if (d > -20.0f) sum += dsp_expf(d);
    }
    return sum;
}
#pragma endregion AEGON_MTP_QWEN35
