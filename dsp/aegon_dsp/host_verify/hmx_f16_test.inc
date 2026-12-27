static void host_rmsnorm_f32(const float *x, const float *w, uint32_t n, float eps, float *out) {
    float ss = 0.0f;
    for (uint32_t i = 0u; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0u; i < n; i++) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

static void host_rope_head_f32(float *q, uint32_t rot, const float *cos_t, const float *sin_t) {
    uint32_t half = rot >> 1;
    for (uint32_t i = 0u; i < half; i++) {
        float x0 = q[i];
        float x1 = q[i + half];
        q[i]        = x0 * cos_t[i] - x1 * sin_t[i];
        q[i + half] = x1 * cos_t[i] + x0 * sin_t[i];
    }
}

static void host_unpack_vhf_row(const uint8_t *vhf, uint32_t hd, float *dst) {
    for (uint32_t b = 0u; b < (hd >> 6); b++) {
        const uint8_t *s128 = vhf + (size_t)b * 128u;
        float *d64 = dst + (size_t)b * 64u;
        for (uint32_t k = 0u; k < 32u; k++) {
            uint32_t w;
            memcpy(&w, s128 + (k << 2), 4u);
            d64[k]       = emu_f16_to_f32((uint16_t)(w & 0xffffu));
            d64[32u + k] = emu_f16_to_f32((uint16_t)(w >> 16));
        }
    }
}

static void host_pack_vhf_row(const float *src, uint32_t hd, uint8_t *vhf) {
    for (uint32_t b = 0u; b < (hd >> 6); b++) {
        const float *s64 = src + (size_t)b * 64u;
        uint8_t *d128 = vhf + (size_t)b * 128u;
        for (uint32_t k = 0u; k < 32u; k++) {
            uint16_t lo = f32_to_f16_bits(s64[k]);
            uint16_t hi = f32_to_f16_bits(s64[32u + k]);
            uint32_t w = (uint32_t)lo | ((uint32_t)hi << 16);
            memcpy(d128 + (k << 2), &w, 4u);
        }
    }
}

static void host_run_q8_gemv_hvx(
    const uint8_t *qs, const uint16_t *sc, uint32_t rows, uint32_t cols, float *out, uint64_t *sc_pad64
) {
    uint32_t rem_g8 = (cols >> 8) & 7u;
    HVX_Vector v_tail_mask = Q6_V_vzero();
    if (rem_g8 > 0u) {
        *(HVX_Vector *)sc_pad64 = Q6_V_vzero();
        for (uint32_t k = 0u; k < (rem_g8 << 1); k++) sc_pad64[k] = ~0ULL;
        v_tail_mask = *(const HVX_Vector *)sc_pad64;
    }
    run_q8_gemv_range_core(qs, sc, out, rows, 0u, rows, cols, 1u, v_tail_mask, sc_pad64);
}

static void host_run_q4_target_rows(
    const uint8_t *qs_all, const uint16_t *sc_all, uint32_t rows, uint32_t cols,
    uint32_t layout, const uint32_t *row_ids, uint32_t n_ids, float *out, uint64_t *sc_pad64
) {
    uint32_t q_stride = cols >> 1;
    uint32_t n_groups = cols >> 5;
    if (layout == MTP_Q4_LAYOUT_STRIPED) {
        uint32_t pad_g = (n_groups + 63u) & ~63u;
        memcpy(g_xb_sc[0], g_ctx.x_sc_hf, (size_t)pad_g * sizeof(uint16_t));
        memcpy(g_xb_sum[0], g_ctx.x_sum_x8, (size_t)pad_g * sizeof(int32_t));
        q4st_transpose_token_from_lohi(
            (HVX_Vector *)g_ctx.xb_lohi_vtcm,
            (const HVX_Vector *)g_ctx.x_lo,
            (const HVX_Vector *)g_ctx.x_hi,
            cols
        );
        if (!row_ids) {
            run_q4_stripe_gemm_batch_range_core(
                qs_all, sc_all,
                (const uint8_t *)g_ctx.xb_lohi_vtcm, XB_LOHI_STRIDE_BYTES,
                (const uint16_t (*)[512])g_xb_sc, (const int32_t (*)[512])g_xb_sum,
                out, rows, 0u, rows, cols, 1u, &g_host_q4st_scratch
            );
        } else {
            for (uint32_t i = 0u; i < n_ids; i++) {
                uint32_t r = row_ids[i];
                if (r >= rows) { out[i] = -INFINITY; continue; }
                q4st_generic_range(
                    qs_all + (size_t)r * q_stride, sc_all + (size_t)r * n_groups,
                    (const uint8_t *)g_ctx.xb_lohi_vtcm, XB_LOHI_STRIDE_BYTES,
                    (const uint16_t (*)[512])g_xb_sc, (const int32_t (*)[512])g_xb_sum,
                    &out[i], 1u, 0u, 1u, cols, 1u
                );
            }
        }
        return;
    }
    uint32_t count = row_ids ? n_ids : rows;
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t r = row_ids ? row_ids[i] : i;
        if (r >= rows) { out[i] = -INFINITY; continue; }
        run_q4_gemv_range_core(
            qs_all + (size_t)r * q_stride,
            sc_all + (size_t)r * n_groups,
            &out[i], 1u, 0u, 1u, cols, sc_pad64
        );
    }
}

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
} host_g4_layer_t;

typedef struct {
    uint32_t lm_head_layout;
    uint32_t use_ordered_embeddings;
    uint32_t bh;
    uint32_t h;
    uint32_t inter;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t global_head_dim;
    uint32_t sliding_window;
    uint32_t vocab_size;
    uint32_t num_centroids;
    uint32_t top_k;
    uint32_t per_centroid;
    uint32_t k_max;
    uint32_t last_token;
    uint32_t kv_len;
    uint32_t sw_kv_cap;
    uint32_t fl_kv_cap;
    uint32_t sw_k_off;
    uint32_t sw_v_off;
    uint32_t fl_k_off;
    uint32_t fl_v_off;
    float    rms_norm_eps;
    float    embed_scale;
    uint32_t slab_bytes;
    uint32_t head_bytes;
    uint32_t head_sc_off;
    uint32_t token_ordering_off;
    uint32_t lm_bytes;
    uint32_t lm_sc_off;
    uint32_t kv_bytes;
    uint32_t pre_qs_off;
    uint32_t pre_sc_off;
    uint32_t post_qs_off;
    uint32_t post_sc_off;
    uint32_t final_norm_off;
    uint32_t centroids_qs_off;
    uint32_t centroids_sc_off;
    host_g4_layer_t layers[8];
} host_g4_op7_hdr_t;

typedef struct {
    uint32_t lm_head_layout;
    uint32_t hs;
    uint32_t inter;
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
    uint32_t slab_bytes;
    uint32_t lm_bytes;
    uint32_t lm_sc_off;
    uint32_t kv_bytes;
    uint32_t kv_v_off;
    uint32_t pre_fc_norm_e_off;
    uint32_t pre_fc_norm_h_off;
    uint32_t input_ln_off;
    uint32_t q_norm_off;
    uint32_t k_norm_off;
    uint32_t post_attn_ln_off;
    uint32_t final_norm_off;
    uint32_t fc_qs_off;
    uint32_t fc_sc_off;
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
} host_q35_op8_hdr_t;

static int run_hmx_f16_self_test(void) {
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    #define HMX_NEXT_U32() (rng ^= rng >> 12, rng ^= rng << 25, rng ^= rng >> 27, (uint32_t)((rng * 2685821657736338717ULL) >> 32))

    const uint32_t test_cols[] = { 256u, 512u, 768u, 1024u, 1536u, 1792u, 2048u };
    const uint32_t rows = 64u;
    for (size_t ci = 0; ci < sizeof(test_cols) / sizeof(test_cols[0]); ci++) {
        uint32_t cols = test_cols[ci];
        uint32_t n_groups = cols >> 5;
        size_t q_stride = (size_t)(cols >> 1);
        uint8_t *qs_plain = (uint8_t *)xaligned_alloc(128, (size_t)rows * q_stride);
        uint8_t *qs_stripe = (uint8_t *)xaligned_alloc(128, (size_t)rows * q_stride);
        uint16_t *sc_all = (uint16_t *)xaligned_alloc(128, (size_t)rows * n_groups * sizeof(uint16_t));

        for (uint32_t r = 0u; r < rows; r++) {
            for (size_t i = 0; i < q_stride; i++) {
                if (r < 32u && i < 16u) {
                    uint8_t lo = (uint8_t)((r + i) & 15u);
                    uint8_t hi = (uint8_t)((r * 3u + i + 7u) & 15u);
                    qs_plain[(size_t)r * q_stride + i] = (uint8_t)((hi << 4) | lo);
                } else {
                    qs_plain[(size_t)r * q_stride + i] = (uint8_t)(HMX_NEXT_U32() & 0xffu);
                }
            }
            for (uint32_t g = 0u; g < n_groups; g++) {
                uint32_t u = HMX_NEXT_U32();
                if ((u & 31u) == 0u) {
                    sc_all[(size_t)r * n_groups + g] = 0x0000u;
                } else {
                    uint16_t sign = (uint16_t)((u & 1u) << 15);
                    uint16_t exp = (uint16_t)(6u + ((u >> 1) % 13u));
                    uint16_t mant = (uint16_t)((u >> 8) & 0x3ffu);
                    sc_all[(size_t)r * n_groups + g] = (uint16_t)(sign | (exp << 10) | mant);
                }
            }
        }
        q4_stripe_rearrange_weights(qs_stripe, qs_plain, rows, cols);

        uint32_t k_chunk = (cols > 1024u) ? 1024u : cols;
        for (uint32_t chunked = 0u; chunked < (cols > 1024u ? 2u : 1u); chunked++) {
            uint32_t step_k = chunked ? k_chunk : cols;
            for (uint32_t r0 = 0u; r0 < rows; r0 += 32u) {
                for (uint32_t k0 = 0u; k0 < cols; k0 += step_k) {
                    uint32_t k_len = (cols - k0 > step_k) ? step_k : (cols - k0);
                    uint32_t kt = k_len >> 5;
                    size_t tile_halfs = (size_t)kt * 1024u;
                    uint16_t *ref_tiles = (uint16_t *)xaligned_alloc(128, tile_halfs * 2u);
                    uint16_t *got_plain = (uint16_t *)xaligned_alloc(128, tile_halfs * 2u);
                    uint16_t *got_stripe = (uint16_t *)xaligned_alloc(128, tile_halfs * 2u);

                    for (uint32_t g_rel = 0u; g_rel < kt; g_rel++) {
                        uint32_t g = (k0 >> 5) + g_rel;
                        for (uint32_t o = 0u; o < 32u; o++) {
                            uint32_t r = r0 + o;
                            float sc = emu_f16_to_f32(sc_all[(size_t)r * n_groups + g]);
                            const uint8_t *qb = qs_plain + (size_t)r * q_stride + (size_t)g * 16u;
                            for (uint32_t kk = 0u; kk < 32u; kk++) {
                                uint8_t nib = (kk < 16u) ? (qb[kk] & 0x0fu) : (qb[kk - 16u] >> 4);
                                int q = (int)nib - 8;
                                uint16_t h = emu_f32_to_f16_bits((float)q * sc);
                                size_t idx = (size_t)g_rel * 1024u + (size_t)(kk >> 1) * 64u + 2u * o + (kk & 1u);
                                ref_tiles[idx] = h;
                            }
                        }
                    }

                    hmx_expand_q4_32rows_kchunk(got_plain, qs_plain, sc_all, r0, cols, k0, k_len, 0u, &g_host_hmx_scratch);
                    hmx_expand_q4_32rows_kchunk(got_stripe, qs_stripe, sc_all, r0, cols, k0, k_len, 1u, &g_host_hmx_scratch);

                    for (size_t i = 0; i < tile_halfs; i++) {
                        if (got_plain[i] != ref_tiles[i]) {
                            fprintf(stderr, "FAIL hmx_f16 plain weight mismatch cols=%u r0=%u k0=%u idx=%zu got=0x%04x ref=0x%04x\n",
                                cols, r0, k0, i, got_plain[i], ref_tiles[i]);
                            return 1;
                        }
                        if (got_stripe[i] != ref_tiles[i]) {
                            fprintf(stderr, "FAIL hmx_f16 stripe weight mismatch cols=%u r0=%u k0=%u idx=%zu got=0x%04x ref=0x%04x\n",
                                cols, r0, k0, i, got_stripe[i], ref_tiles[i]);
                            return 1;
                        }
                    }

                    free(ref_tiles);
                    free(got_plain);
                    free(got_stripe);
                }
            }
        }
        free(qs_plain);
        free(qs_stripe);
        free(sc_all);
    }

    const uint32_t test_batches[] = { 1u, 7u, 31u, 32u, 33u, 64u, 97u, 128u };
    for (size_t bi = 0; bi < sizeof(test_batches) / sizeof(test_batches[0]); bi++) {
        uint32_t batch = test_batches[bi];
        uint32_t cols = 512u;
        uint32_t k0 = (bi & 1u) ? 256u : 0u;
        uint32_t k_len = 256u;
        uint32_t kt = k_len >> 5;
        uint32_t na = (batch + 31u) >> 5;

        float *x_all = (float *)xaligned_alloc(128, (size_t)batch * cols * sizeof(float));
        for (uint32_t t = 0u; t < batch; t++) {
            float mag = 1.0f;
            if (t % 6u == 0u)      mag = 0.0f;
            else if (t % 6u == 1u) mag = 1e-6f;
            else if (t % 6u == 2u) mag = 1.5e5f;
            else if (t % 6u == 3u) mag = 4.0f;
            else if (t % 6u == 4u) mag = 0.0137f;
            else                   mag = 123.45f;
            for (uint32_t k = 0u; k < cols; k++) {
                float s = ((float)(int32_t)(HMX_NEXT_U32() & 0xffffu) / 32768.0f) - 1.0f;
                x_all[(size_t)t * cols + k] = s * mag;
            }
        }

        size_t act_halfs = (size_t)na * kt * 1024u;
        uint16_t *got_act = (uint16_t *)xaligned_alloc(128, act_halfs * 2u);
        uint16_t *ref_act = (uint16_t *)xaligned_alloc(128, act_halfs * 2u);
        float got_sc[HMX_MAX_BATCH];
        float ref_sc[HMX_MAX_BATCH];
        memset(got_act, 0xaa, act_halfs * 2u);
        memset(ref_act, 0x00, act_halfs * 2u);

        for (uint32_t ta = 0u; ta < na; ta++) {
            for (uint32_t p = 0u; p < 16u; p++) {
                hmx_pack_act_pair_kchunk(
                    got_act + (size_t)ta * kt * 1024u,
                    x_all, batch, cols, k0, k_len, ta * 32u + p * 2u, p, got_sc
                );
            }
        }

        for (uint32_t ta = 0u; ta < na; ta++) {
            for (uint32_t s = 0u; s < 32u; s++) {
                uint32_t t = ta * 32u + s;
                if (t >= batch) {
                    ref_sc[t] = 1.0f;
                    continue;
                }
                float max_a = 0.0f;
                for (uint32_t kk = 0u; kk < k_len; kk++) {
                    float a = fabsf(x_all[(size_t)t * cols + k0 + kk]);
                    if (a > max_a) max_a = a;
                }
                float inv_s = 1.0f, fwd_s = 1.0f;
                uint32_t mu;
                memcpy(&mu, &max_a, 4);
                mu &= 0x7fffffffu;
                if (mu != 0u && ((mu >> 23) & 0xffu) != 0xffu) {
                    int32_t exp;
                    uint32_t be = (mu >> 23) & 0xffu;
                    if (be == 0u) {
                        uint32_t m = mu & 0x7fffffu;
                        exp = -126;
                        while ((m & 0x400000u) == 0u) { m <<= 1; exp--; }
                    } else {
                        exp = (int32_t)be - 127;
                    }
                    int32_t es = exp + 1;
                    if (es > 126) es = 126;
                    if (es < -125) es = -125;
                    uint32_t fu = (uint32_t)(es + 127) << 23;
                    uint32_t iu = (uint32_t)(-es + 127) << 23;
                    memcpy(&fwd_s, &fu, 4);
                    memcpy(&inv_s, &iu, 4);
                }
                ref_sc[t] = fwd_s;
                for (uint32_t kk = 0u; kk < k_len; kk++) {
                    float v = x_all[(size_t)t * cols + k0 + kk] * inv_s;
                    if (fabsf(v) > 1.0f) {
                        fprintf(stderr, "FAIL hmx_f16 act norm exceeded 1.0: t=%u v=%g\n", t, v);
                        return 1;
                    }
                    uint16_t h = emu_f32_to_f16_bits(v);
                    size_t idx = (size_t)ta * kt * 1024u + (size_t)(kk >> 5) * 1024u + (size_t)(s >> 1) * 64u + 2u * (kk & 31u) + (s & 1u);
                    ref_act[idx] = h;
                }
            }
        }

        for (uint32_t t = 0u; t < na * 32u; t++) {
            uint32_t gb, rb;
            memcpy(&gb, &got_sc[t], 4);
            memcpy(&rb, &ref_sc[t], 4);
            if (gb != rb) {
                fprintf(stderr, "FAIL hmx_f16 act scale mismatch B=%u t=%u got=0x%08x ref=0x%08x\n", batch, t, gb, rb);
                return 1;
            }
        }
        for (size_t i = 0; i < act_halfs; i++) {
            if (got_act[i] != ref_act[i]) {
                fprintf(stderr, "FAIL hmx_f16 act tile mismatch B=%u idx=%zu got=0x%04x ref=0x%04x\n", batch, i, got_act[i], ref_act[i]);
                return 1;
            }
        }
        free(x_all);
        free(got_act);
        free(ref_act);
    }

    for (size_t bi = 0; bi < sizeof(test_batches) / sizeof(test_batches[0]); bi++) {
        uint32_t batch = test_batches[bi];
        uint32_t na = (batch + 31u) >> 5;
        uint32_t out_rows = 96u;
        uint16_t *tiles = (uint16_t *)xaligned_alloc(128, (size_t)na * 1024u * 2u);
        float *got_raw = (float *)xaligned_alloc(128, ((size_t)batch * out_rows + 16u) * sizeof(float));
        float *ref_raw = (float *)xaligned_alloc(128, ((size_t)batch * out_rows + 16u) * sizeof(float));
        float tok_sc[HMX_MAX_BATCH];

        for (uint32_t t = 0u; t < na * 32u; t++) {
            int32_t e = (int32_t)(HMX_NEXT_U32() % 41u) - 20;
            uint32_t u = (uint32_t)(e + 127) << 23;
            memcpy(&tok_sc[t], &u, 4);
        }

        for (uint32_t unaligned = 0u; unaligned < 2u; unaligned++) {
            float *got_out = got_raw + (unaligned ? 3u : 0u);
            float *ref_out = ref_raw + (unaligned ? 3u : 0u);
            for (size_t i = 0; i < (size_t)batch * out_rows; i++) {
                got_out[i] = ref_out[i] = ((float)(int32_t)(HMX_NEXT_U32() & 0xfffu) - 2048.0f) * 0.01f;
            }

            for (uint32_t acc = 0u; acc < 2u; acc++) {
                for (uint32_t r0 = 0u; r0 < out_rows; r0 += 32u) {
                    for (size_t i = 0; i < (size_t)na * 1024u; i++) {
                        uint32_t u = HMX_NEXT_U32();
                        uint16_t sign = (uint16_t)((u & 1u) << 15);
                        uint16_t exp = (uint16_t)(1u + ((u >> 1) % 24u));
                        uint16_t mant = (uint16_t)((u >> 8) & 0x3ffu);
                        tiles[i] = (uint16_t)(sign | (exp << 10) | mant);
                    }
                    hmx_unpack_out_32rows(tiles, got_out, tok_sc, r0, out_rows, batch, na, acc);
                    for (uint32_t ta = 0u; ta < na; ta++) {
                        for (uint32_t s = 0u; s < 32u; s++) {
                            uint32_t t = ta * 32u + s;
                            if (t >= batch) continue;
                            for (uint32_t c = 0u; c < 32u; c++) {
                                size_t tidx = (size_t)ta * 1024u + (size_t)(s >> 1) * 64u + 2u * c + (s & 1u);
                                float val = emu_f16_to_f32(tiles[tidx]) * tok_sc[t];
                                if (acc) ref_out[(size_t)t * out_rows + r0 + c] += val;
                                else     ref_out[(size_t)t * out_rows + r0 + c]  = val;
                            }
                        }
                    }
                }
                for (size_t i = 0; i < (size_t)batch * out_rows; i++) {
                    uint32_t gb, rb;
                    memcpy(&gb, &got_out[i], 4);
                    memcpy(&rb, &ref_out[i], 4);
                    if (gb != rb) {
                        fprintf(stderr, "FAIL hmx_f16 out unpack mismatch B=%u acc=%u unal=%u idx=%zu got=0x%08x ref=0x%08x\n",
                            batch, acc, unaligned, i, gb, rb);
                        return 1;
                    }
                }
            }
        }
        free(tiles);
        free(got_raw);
        free(ref_raw);
    }

    {
        const uint32_t e2e_rows = 64u, e2e_cols = 512u, e2e_batch = 37u;
        const uint32_t na = (e2e_batch + 31u) >> 5;
        const uint32_t kt = e2e_cols >> 5;
        const size_t q_stride = (size_t)(e2e_cols >> 1);
        const uint32_t n_groups = e2e_cols >> 5;

        uint8_t *qs_plain = (uint8_t *)xaligned_alloc(128, (size_t)e2e_rows * q_stride);
        uint8_t *qs_stripe = (uint8_t *)xaligned_alloc(128, (size_t)e2e_rows * q_stride);
        uint16_t *sc_all = (uint16_t *)xaligned_alloc(128, (size_t)e2e_rows * n_groups * 2u);
        float *x_all = (float *)xaligned_alloc(128, (size_t)e2e_batch * e2e_cols * 4u);
        uint16_t *act_tiles = (uint16_t *)xaligned_alloc(128, (size_t)na * kt * 2048u);
        uint16_t *wgt_tiles = (uint16_t *)xaligned_alloc(128, (size_t)kt * 2048u);
        uint16_t *out_tiles = (uint16_t *)xaligned_alloc(128, (size_t)na * 2048u);
        float *y_got = (float *)xaligned_alloc(128, (size_t)e2e_batch * e2e_rows * 4u);
        float tok_sc[HMX_MAX_BATCH];

        for (size_t i = 0; i < (size_t)e2e_rows * q_stride; i++) qs_plain[i] = (uint8_t)(HMX_NEXT_U32() & 0xffu);
        for (size_t i = 0; i < (size_t)e2e_rows * n_groups; i++) {
            float sc = 0.01f + (float)(HMX_NEXT_U32() & 0xffu) * 0.0005f;
            sc_all[i] = emu_f32_to_f16_bits(sc);
        }
        q4_stripe_rearrange_weights(qs_stripe, qs_plain, e2e_rows, e2e_cols);
        for (uint32_t t = 0u; t < e2e_batch; t++) {
            float rs = (t == 5u) ? 50000.0f : (0.5f + 0.1f * (float)(t & 7u));
            for (uint32_t k = 0u; k < e2e_cols; k++) {
                x_all[(size_t)t * e2e_cols + k] = rs * (((float)(int32_t)(HMX_NEXT_U32() & 0xffffu) / 32768.0f) - 1.0f);
            }
        }

        for (uint32_t ta = 0u; ta < na; ta++) {
            for (uint32_t p = 0u; p < 16u; p++) {
                hmx_pack_act_pair_kchunk(act_tiles + (size_t)ta * kt * 1024u, x_all, e2e_batch, e2e_cols, 0u, e2e_cols, ta * 32u + p * 2u, p, tok_sc);
            }
        }
        for (uint32_t r0 = 0u; r0 < e2e_rows; r0 += 32u) {
            hmx_expand_q4_32rows_kchunk(wgt_tiles, qs_stripe, sc_all, r0, e2e_cols, 0u, e2e_cols, 1u, &g_host_hmx_scratch);
            for (uint32_t ta = 0u; ta < na; ta++) {
                for (uint32_t s = 0u; s < 32u; s++) {
                    for (uint32_t o = 0u; o < 32u; o++) {
                        double acc = 0.0;
                        for (uint32_t g = 0u; g < kt; g++) {
                            for (uint32_t kk = 0u; kk < 32u; kk++) {
                                size_t aidx = (size_t)ta * kt * 1024u + (size_t)g * 1024u + (size_t)(s >> 1) * 64u + 2u * kk + (s & 1u);
                                size_t widx = (size_t)g * 1024u + (size_t)(kk >> 1) * 64u + 2u * o + (kk & 1u);
                                acc += (double)emu_f16_to_f32(act_tiles[aidx]) * (double)emu_f16_to_f32(wgt_tiles[widx]);
                            }
                        }
                        size_t oidx = (size_t)ta * 1024u + (size_t)(s >> 1) * 64u + 2u * o + (s & 1u);
                        out_tiles[oidx] = emu_f32_to_f16_bits((float)acc);
                    }
                }
            }
            hmx_unpack_out_32rows(out_tiles, y_got, tok_sc, r0, e2e_rows, e2e_batch, na, 0u);
        }

        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (uint32_t t = 0u; t < e2e_batch; t++) {
            for (uint32_t r = 0u; r < e2e_rows; r++) {
                double ref = 0.0;
                for (uint32_t g = 0u; g < n_groups; g++) {
                    double sc = (double)emu_f16_to_f32(sc_all[(size_t)r * n_groups + g]);
                    const uint8_t *qb = qs_plain + (size_t)r * q_stride + (size_t)g * 16u;
                    for (uint32_t j = 0u; j < 16u; j++) {
                        int ql = (int)(qb[j] & 0x0fu) - 8;
                        int qh = (int)(qb[j] >> 4) - 8;
                        ref += ((double)ql * sc) * (double)x_all[(size_t)t * e2e_cols + g * 32u + j];
                        ref += ((double)qh * sc) * (double)x_all[(size_t)t * e2e_cols + g * 32u + 16u + j];
                    }
                }
                double d = (double)y_got[(size_t)t * e2e_rows + r] - ref;
                sum_sq_err += d * d;
                sum_sq_ref += ref * ref;
            }
        }
        double rel_rms = sqrt(sum_sq_err / sum_sq_ref);
        if (!(rel_rms < 2e-3)) {
            fprintf(stderr, "FAIL hmx_f16 e2e rel_rms=%g >= 2e-3\n", rel_rms);
            return 1;
        }
        free(qs_plain); free(qs_stripe); free(sc_all); free(x_all);
        free(act_tiles); free(wgt_tiles); free(out_tiles); free(y_got);
    }

    #undef HMX_NEXT_U32
    printf("PASS: hmx_f16 self-test (plain+striped weights, act pow2 norm, out unpack, e2e)\n");
    return 0;
}

