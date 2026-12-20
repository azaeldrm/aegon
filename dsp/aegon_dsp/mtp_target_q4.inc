// ============================================================================
// Layout-Flagged Target Q4_G32 Row Readers for Hexagon MTP Drafters
//
// Shared verbatim between `aegon_dsp_skel.c` and `hvx_host_verify.c`.
//
// Target lm_head layout flag (`lm_head_layout`):
//   0 = Legacy Q4_G32 SoA (`[rows, cols/2]` linear 16B groups + `[rows, cols/32]` f16 scales)
//   1 = Striped Q4_G32 SoA (Stage 1C `q4_stripe_rearrange_row`: 32-group blocks transposed as
//       `u32[w * 32 + g]`, optional 16-group tail as `u32[w * 16 + g]`, optional 8-group tail
//       unchanged; scales 100% unchanged).
// ============================================================================

#ifndef AEGON_MTP_TARGET_Q4_INC
#define AEGON_MTP_TARGET_Q4_INC

#define MTP_Q4_LAYOUT_LEGACY  0u
#define MTP_Q4_LAYOUT_STRIPED 1u

// Un-stripe one Q4_G32 row (exact inverse of Stage 1C `q4_stripe_rearrange_row`).
// `dst_row` and `src_row` may not alias. `cols` must be a multiple of 256.
static inline void mtp_q4_unstripe_row(
    uint8_t * __restrict dst_row,
    const uint8_t * __restrict src_row,
    uint32_t cols
) {
    uint32_t n_hvx   = cols >> 8;
    uint32_t n_blk32 = n_hvx >> 2;
    size_t off = 0u;

    for (uint32_t b = 0u; b < n_blk32; b++) {
        const uint32_t *s = (const uint32_t *)(src_row + off);
        uint32_t *d       = (uint32_t *)(dst_row + off);
        for (uint32_t g = 0u; g < 32u; g++) {
            d[g * 4u + 0u] = s[0u * 32u + g];
            d[g * 4u + 1u] = s[1u * 32u + g];
            d[g * 4u + 2u] = s[2u * 32u + g];
            d[g * 4u + 3u] = s[3u * 32u + g];
        }
        off += 512u;
    }

    if ((n_hvx & 2u) != 0u) {
        const uint32_t *s = (const uint32_t *)(src_row + off);
        uint32_t *d       = (uint32_t *)(dst_row + off);
        for (uint32_t g = 0u; g < 16u; g++) {
            d[g * 4u + 0u] = s[0u * 16u + g];
            d[g * 4u + 1u] = s[1u * 16u + g];
            d[g * 4u + 2u] = s[2u * 16u + g];
            d[g * 4u + 3u] = s[3u * 16u + g];
        }
        off += 256u;
    }

    if ((n_hvx & 1u) != 0u) {
        __builtin_memcpy(dst_row + off, src_row + off, 128u);
    }
}

// Helper: decode one 32-element group from 4 packed nibble words into `out[0..32]` with `scale`.
static __attribute__((always_inline)) inline void mtp_dequant_q4_group_words(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    float scale, float scale_mult, float *out
) {
    uint32_t words[4] = { w0, w1, w2, w3 };
    for (uint32_t w = 0u; w < 4u; w++) {
        uint32_t v = words[w];
        for (uint32_t b = 0u; b < 4u; b++) {
            uint32_t byte = (v >> (b << 3)) & 0xffu;
            int32_t q0 = (int32_t)(byte & 0x0fu) - 8;
            int32_t q1 = (int32_t)(byte >> 4u) - 8;
            uint32_t j = (w << 2) + b;
            float f0 = (float)q0 * scale;
            float f1 = (float)q1 * scale;
            out[j]       = (scale_mult != 1.0f) ? (f0 * scale_mult) : f0;
            out[j + 16u] = (scale_mult != 1.0f) ? (f1 * scale_mult) : f1;
        }
    }
}

// Dequantize one target Q4_G32 embedding row (legacy or striped) into f32 `out[cols]`.
// Produces bit-identical floats for `layout == 0` and `layout == 1`.
static inline void mtp_dequant_q4_target_row(
    const uint8_t *qs_all,
    const uint16_t *sc_all,
    uint32_t row,
    uint32_t cols,
    uint32_t layout,
    float scale_mult,
    float *out
) {
    uint32_t n_groups = cols >> 5;
    const uint8_t  *qs_row = qs_all + (size_t)row * (cols >> 1);
    const uint16_t *sc_row = sc_all + (size_t)row * n_groups;

    if (layout == MTP_Q4_LAYOUT_LEGACY) {
        for (uint32_t g = 0u; g < n_groups; g++) {
            float scale = f16_bits_to_f32(sc_row[g]);
            const uint32_t *w = (const uint32_t *)(qs_row + (g << 4));
            mtp_dequant_q4_group_words(w[0], w[1], w[2], w[3], scale, scale_mult, out + (g << 5));
        }
        return;
    }

    // Striped layout (MTP_Q4_LAYOUT_STRIPED): 32-group blocks, optional 16-group tail, optional 8-group tail
    uint32_t n_hvx   = cols >> 8;
    uint32_t n_blk32 = n_hvx >> 2;
    uint32_t g_base  = 0u;
    size_t off = 0u;

    for (uint32_t b = 0u; b < n_blk32; b++) {
        const uint32_t *s = (const uint32_t *)(qs_row + off);
        for (uint32_t g = 0u; g < 32u; g++) {
            uint32_t gi = g_base + g;
            float scale = f16_bits_to_f32(sc_row[gi]);
            mtp_dequant_q4_group_words(
                s[0u * 32u + g], s[1u * 32u + g], s[2u * 32u + g], s[3u * 32u + g],
                scale, scale_mult, out + (gi << 5)
            );
        }
        g_base += 32u;
        off += 512u;
    }

    if ((n_hvx & 2u) != 0u) {
        const uint32_t *s = (const uint32_t *)(qs_row + off);
        for (uint32_t g = 0u; g < 16u; g++) {
            uint32_t gi = g_base + g;
            float scale = f16_bits_to_f32(sc_row[gi]);
            mtp_dequant_q4_group_words(
                s[0u * 16u + g], s[1u * 16u + g], s[2u * 16u + g], s[3u * 16u + g],
                scale, scale_mult, out + (gi << 5)
            );
        }
        g_base += 16u;
        off += 256u;
    }

    if ((n_hvx & 1u) != 0u) {
        for (uint32_t g = 0u; g < 8u; g++) {
            uint32_t gi = g_base + g;
            float scale = f16_bits_to_f32(sc_row[gi]);
            const uint32_t *w = (const uint32_t *)(qs_row + off + (g << 4));
            mtp_dequant_q4_group_words(w[0], w[1], w[2], w[3], scale, scale_mult, out + (gi << 5));
        }
    }
}

#endif // AEGON_MTP_TARGET_Q4_INC
