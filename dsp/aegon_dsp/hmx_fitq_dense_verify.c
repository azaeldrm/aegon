#define _GNU_SOURCE
#define AEGON_HMX_HOST_SIM 1

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>

#include "aegon_dsp_skel.c"

#define MAKE_SCALAR(method, n_in, n_out) \
    ((((uint32_t)(method) & 0x1fu) << 24) | (((uint32_t)(n_in) & 0xffu) << 16) | (((uint32_t)(n_out) & 0xffu) << 8))

static void *xalloc_aligned(size_t align, size_t bytes) {
    void *p = NULL;
    size_t sz = (bytes + align - 1u) & ~(align - 1u);
    if (sz == 0u) sz = align;
    if (posix_memalign(&p, align, sz) != 0 || !p) {
        fprintf(stderr, "OOM allocating %zu bytes\n", sz);
        exit(99);
    }
    memset(p, 0, sz);
    return p;
}

static inline size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float rng_f32(uint64_t *s, float amp) {
    double u = (double)(rng_next(s) >> 11) * (1.0 / (double)(1ULL << 53));
    return (float)((u * 2.0 - 1.0) * (double)amp);
}

static uint32_t f32_to_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

typedef struct {
    uint8_t family;
    uint8_t vec_len;
    uint8_t window_l;
    uint8_t ks_c;
    uint8_t f_bits;
    uint8_t sc;
    uint8_t delta;
    uint8_t words_per_tile;
    int16_t centre_x2;
} ref_fitq_code_t;

static const ref_fitq_code_t k_ref_codes[16] = {
    { 0u, 16u, 32u,  8u, 0u, 1u, 0u,  4u,   3 },
    { 1u, 16u, 32u, 12u, 0u, 1u, 0u,  6u,   2 },
    { 2u,  8u, 32u,  8u, 0u, 1u, 0u,  8u,  15 },
    { 3u,  8u, 32u, 10u, 0u, 1u, 0u, 10u,  30 },
    { 3u,  8u, 32u, 12u, 0u, 1u, 0u, 12u,  30 },
    { 3u,  4u, 32u,  7u, 0u, 1u, 0u, 14u,  30 },
    { 4u,  4u, 32u,  8u, 0u, 1u, 0u, 16u,  45 },
    { 4u,  4u, 32u, 10u, 0u, 1u, 0u, 20u,  45 },
    { 3u,  4u, 32u,  8u, 1u, 1u, 8u, 24u,  38 },
    { 3u,  4u, 24u,  6u, 2u, 1u, 4u, 28u,  42 },
    { 4u,  4u, 32u,  8u, 2u, 1u, 4u, 32u,  57 },
    { 4u,  4u, 32u, 10u, 2u, 1u, 4u, 36u,  57 },
    { 4u,  4u, 32u,  8u, 3u, 4u, 7u, 40u, 229 },
    { 4u,  4u, 24u,  6u, 4u, 3u, 4u, 44u, 195 },
    { 5u,  4u, 32u,  8u, 4u, 3u, 4u, 48u, 240 },
    { 0u,  0u,  0u,  0u, 0u, 0u, 0u,  0u, 256 },
};

static const uint32_t k_ref_k0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};

static const uint32_t k_ref_k1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

static uint32_t ref_get_bit_msb(const uint32_t *words, uint32_t pos) {
    uint32_t w = words[pos >> 5];
    uint32_t sh = 31u - (pos & 31u);
    return (w >> sh) & 1u;
}

static void ref_decode_tile_q(uint32_t code_id, const uint32_t *words, uint8_t *out_q) {
    const ref_fitq_code_t *cm = &k_ref_codes[code_id];
    uint32_t vec_len = cm->vec_len;
    uint32_t n_steps = 256u / vec_len;
    uint32_t ks_c = cm->ks_c;
    uint32_t win_l = cm->window_l;
    uint32_t f_bits = cm->f_bits;
    uint32_t total_bits = n_steps * ks_c;
    uint32_t wc = (total_bits + 31u) >> 5;
    uint32_t fw[64];
    memset(fw, 0, sizeof(fw));

    if (f_bits > 0u) {
        const uint32_t *pw = words + wc;
        if (f_bits == 1u) {
            for (uint32_t g = 0u; g < n_steps / 8u; g++) {
                uint32_t u = pw[g];
                for (uint32_t s = 0u; s < 8u; s++) fw[8u * g + s] = (u >> s) & 0x01010101u;
            }
        } else if (f_bits == 2u) {
            for (uint32_t g = 0u; g < n_steps / 4u; g++) {
                uint32_t u = pw[g];
                for (uint32_t s = 0u; s < 4u; s++) fw[4u * g + s] = (u >> (2u * s)) & 0x03030303u;
            }
        } else if (f_bits == 3u) {
            for (uint32_t g = 0u; g < n_steps / 8u; g++) {
                uint32_t u0 = pw[3u * g + 0u];
                uint32_t u1 = pw[3u * g + 1u];
                uint32_t u2 = pw[3u * g + 2u];
                fw[8u * g + 0u] = u0 & 0x07070707u;
                fw[8u * g + 1u] = (u0 >> 3) & 0x07070707u;
                fw[8u * g + 2u] = u1 & 0x07070707u;
                fw[8u * g + 3u] = (u1 >> 3) & 0x07070707u;
                fw[8u * g + 4u] = u2 & 0x07070707u;
                fw[8u * g + 5u] = (u2 >> 3) & 0x07070707u;
                fw[8u * g + 6u] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                fw[8u * g + 7u] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
        } else {
            for (uint32_t g = 0u; g < n_steps / 2u; g++) {
                uint32_t u = pw[g];
                fw[2u * g + 0u] = u & 0x0F0F0F0Fu;
                fw[2u * g + 1u] = (u >> 4) & 0x0F0F0F0Fu;
            }
        }
    }

    uint32_t nq = vec_len >> 2;
    for (uint32_t t = 0u; t < n_steps; t++) {
        int32_t end_bit = (int32_t)((t + 1u) * ks_c);
        uint32_t st = 0u;
        for (int32_t i = 0; i < (int32_t)win_l; i++) {
            int32_t pos = end_bit - (int32_t)win_l + i;
            while (pos < 0) pos += (int32_t)total_bits;
            pos %= (int32_t)total_bits;
            st = (st << 1) | ref_get_bit_msb(words, (uint32_t)pos);
        }
        uint32_t ph = t & 3u;
        uint32_t a = st * k_ref_k0[ph];
        uint32_t b = st * k_ref_k1[ph];
        for (uint32_t q = 0u; q < nq; q++) {
            uint32_t cw = 0u;
            if (cm->family == 0u) {
                cw = (a >> (2u * q)) & 0x03030303u;
            } else if (cm->family == 1u) {
                uint32_t s = a - ((a >> 1) & 0x55555555u);
                cw = (s >> (2u * q)) & 0x03030303u;
            } else if (cm->family == 2u) {
                cw = (q == 0u ? a : (a >> 4)) & 0x0F0F0F0Fu;
            } else if (cm->family == 3u) {
                uint32_t x = (q == 0u) ? a : b;
                cw = x - 15u * ((x >> 4) & 0x0F0F0F0Fu);
            } else if (cm->family == 4u) {
                cw = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b & 0x0F0F0F0Fu);
            } else {
                cw = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
            }
            for (uint32_t e = 0u; e < 4u; e++) {
                uint32_t cv = (cw >> (8u * e)) & 0xFFu;
                uint32_t fv = f_bits ? ((fw[t] >> (8u * e)) & 0xFFu) : 0u;
                out_q[t * vec_len + 4u * q + e] = (uint8_t)(cm->sc * cv + cm->delta * fv);
            }
        }
    }
}

static uint8_t *build_fitq_matrix(
    uint32_t code_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t rot_in,
    uint32_t rot_out,
    float unit,
    float srow_amp,
    uint64_t *rng,
    size_t *out_bytes
) {
    size_t streams_bytes = 0u;
    if (code_id == FITQ_PLAIN8_CODE_ID) {
        streams_bytes = (size_t)rows * cols;
    } else {
        uint32_t nt_n = rows >> 4;
        uint32_t nt_k = cols >> 4;
        uint32_t w_words = g_fitq_codes[code_id].words_per_tile;
        streams_bytes = (size_t)nt_n * nt_k * w_words * 4u;
    }
    size_t srow_bytes = (size_t)rows * 4u;
    size_t in_sign_words = (rot_in > 1u) ? ((cols + 31u) >> 5) : 0u;
    size_t out_sign_words = (rot_out > 1u) ? ((rows + 31u) >> 5) : 0u;

    size_t off = FITQ_MATRIX_HEADER_BYTES;
    size_t streams_off = align_up_sz(off, 128u);
    off = streams_off + streams_bytes;
    size_t srow_off = align_up_sz(off, 128u);
    off = srow_off + srow_bytes;
    size_t in_signs_off = 0u;
    if (in_sign_words > 0u) {
        in_signs_off = align_up_sz(off, 128u);
        off = in_signs_off + in_sign_words * 4u;
    }
    size_t out_signs_off = 0u;
    if (out_sign_words > 0u) {
        out_signs_off = align_up_sz(off, 128u);
        off = out_signs_off + out_sign_words * 4u;
    }
    size_t total = align_up_sz(off, 128u);

    uint8_t *buf = (uint8_t *)xalloc_aligned(128u, total);
    fitq_matrix_hdr_t *hdr = (fitq_matrix_hdr_t *)buf;
    hdr->magic = FITQ_MATRIX_MAGIC;
    hdr->code_id = code_id;
    hdr->rows = rows;
    hdr->cols = cols;
    hdr->rot_in = rot_in;
    hdr->rot_out = rot_out;
    hdr->unit_bits = (code_id == FITQ_PLAIN8_CODE_ID) ? f32_to_bits(1.0f) : f32_to_bits(unit);
    hdr->flags = FITQ_EXPERT_FLAG_HVX_INTERLEAVED;
    hdr->streams_off_w = (uint32_t)(streams_off >> 2);
    hdr->srow_off_w = (uint32_t)(srow_off >> 2);
    hdr->in_signs_off_w = (uint32_t)(in_signs_off >> 2);
    hdr->out_signs_off_w = (uint32_t)(out_signs_off >> 2);

    if (code_id == FITQ_PLAIN8_CODE_ID) {
        uint8_t *u8 = buf + streams_off;
        for (size_t i = 0u; i < streams_bytes; i++) {
            u8[i] = (uint8_t)(rng_next(rng) & 255u);
        }
    } else {
        uint32_t *st = (uint32_t *)(buf + streams_off);
        size_t n_words = streams_bytes >> 2;
        for (size_t i = 0u; i < n_words; i++) {
            st[i] = (uint32_t)rng_next(rng);
        }
    }

    float *sr = (float *)(buf + srow_off);
    for (uint32_t r = 0u; r < rows; r++) {
        float mag = 0.5f + 0.5f * (float)((rng_next(rng) & 255u) / 255.0f);
        sr[r] = srow_amp * mag;
    }

    if (in_sign_words > 0u) {
        uint32_t *si = (uint32_t *)(buf + in_signs_off);
        for (size_t i = 0u; i < in_sign_words; i++) si[i] = (uint32_t)rng_next(rng);
    }
    if (out_sign_words > 0u) {
        uint32_t *so = (uint32_t *)(buf + out_signs_off);
        for (size_t i = 0u; i < out_sign_words; i++) so[i] = (uint32_t)rng_next(rng);
    }

    if (out_bytes) *out_bytes = total;
    return buf;
}

static void ref_expand_fitq_32rows_kchunk(
    uint16_t *dst,
    const uint8_t *rec,
    uint32_t r0,
    uint32_t cols,
    uint32_t k0,
    uint32_t k_len
) {
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    const uint32_t *streams = words + hdr->streams_off_w;
    uint32_t code_id = hdr->code_id;
    uint32_t kt = k_len >> 5;
    int16_t cx2 = k_ref_codes[code_id].centre_x2;
    uint16_t half_ws = (code_id == FITQ_PLAIN8_CODE_ID)
        ? 0x2000u
        : f32_to_f16_bits(0.5f * fitq_f32_from_bits(hdr->unit_bits));
    float f_ws = emu_f16_to_f32(half_ws);

    uint8_t tile_q[256];
    uint32_t tw[64];
    uint8_t blk[32][32];

    for (uint32_t g = 0u; g < kt; g++) {
        uint32_t kk0 = k0 + (g << 5);
        if (code_id == FITQ_PLAIN8_CODE_ID) {
            const uint8_t *u8 = (const uint8_t *)streams;
            for (uint32_t o = 0u; o < 32u; o++) {
                memcpy(blk[o], u8 + (size_t)(r0 + o) * cols + kk0, 32u);
            }
        } else {
            uint32_t nt_n = hdr->rows >> 4;
            uint32_t nt_k = cols >> 4;
            uint32_t w_words = k_ref_codes[code_id].words_per_tile;
            uint32_t t_lo = r0 >> 4;
            uint32_t t0 = t_lo & ~31u;
            uint32_t g_tiles = (nt_n - t0 < 32u) ? (nt_n - t0) : 32u;
            size_t grp_off = (size_t)t0 * nt_k * w_words;
            for (uint32_t rh = 0u; rh < 2u; rh++) {
                uint32_t lane = (t_lo & 31u) + rh;
                for (uint32_t ch = 0u; ch < 2u; ch++) {
                    uint32_t kti = (kk0 >> 4) + ch;
                    for (uint32_t w = 0u; w < w_words; w++) {
                        tw[w] = streams[grp_off + ((size_t)kti * w_words + w) * g_tiles + lane];
                    }
                    ref_decode_tile_q(code_id, tw, tile_q);
                    for (uint32_t tr = 0u; tr < 16u; tr++) {
                        memcpy(&blk[rh * 16u + tr][ch * 16u], tile_q + tr * 16u, 16u);
                    }
                }
            }
        }
        uint16_t *tile = dst + (size_t)g * 1024u;
        for (uint32_t p = 0u; p < 16u; p++) {
            for (uint32_t o = 0u; o < 32u; o++) {
                float v0 = (float)((int32_t)blk[o][2u * p + 0u] * 2 - (int32_t)cx2) * f_ws;
                float v1 = (float)((int32_t)blk[o][2u * p + 1u] * 2 - (int32_t)cx2) * f_ws;
                tile[p * 64u + 2u * o + 0u] = f32_to_f16_bits(v0);
                tile[p * 64u + 2u * o + 1u] = f32_to_f16_bits(v1);
            }
        }
    }
}

static void ref_fitq_gemm_f32(
    const uint8_t *rec,
    const float *x_in_b,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    float *out_b
) {
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    const uint32_t *streams = words + hdr->streams_off_w;
    const float *s_row = (const float *)(words + hdr->srow_off_w);
    const uint32_t *in_signs = (hdr->rot_in > 1u) ? (words + hdr->in_signs_off_w) : NULL;
    const uint32_t *out_signs = (hdr->rot_out > 1u) ? (words + hdr->out_signs_off_w) : NULL;
    uint32_t code_id = hdr->code_id;
    float unit = (code_id == FITQ_PLAIN8_CODE_ID) ? 1.0f : fitq_f32_from_bits(hdr->unit_bits);
    float centre = 0.5f * (float)k_ref_codes[code_id].centre_x2;

    float *x_rot_b = (float *)xalloc_aligned(128u, (size_t)batch * cols * 4u);
    for (uint32_t t = 0u; t < batch; t++) {
        fitq_fwht_transform_f32(
            x_in_b + (size_t)t * cols,
            x_rot_b + (size_t)t * cols,
            cols, hdr->rot_in, in_signs, 0u, 1u
        );
    }

    memset(out_b, 0, (size_t)batch * rows * 4u);
    if (code_id == FITQ_PLAIN8_CODE_ID) {
        const uint8_t *u8 = (const uint8_t *)streams;
        for (uint32_t r = 0u; r < rows; r++) {
            const uint8_t *rb = u8 + (size_t)r * cols;
            float sr = s_row[r];
            for (uint32_t t = 0u; t < batch; t++) {
                const float *xr = x_rot_b + (size_t)t * cols;
                float sum = 0.0f;
                for (uint32_t c = 0u; c < cols; c++) {
                    sum += ((float)rb[c] - centre) * xr[c];
                }
                out_b[(size_t)t * rows + r] = sr * sum;
            }
        }
    } else {
        uint32_t nt_n = rows >> 4;
        uint32_t nt_k = cols >> 4;
        uint32_t w_words = k_ref_codes[code_id].words_per_tile;
        uint32_t tw[64];
        uint8_t tile_q[256];
        for (uint32_t tg = 0u; tg < nt_n; tg++) {
            uint32_t t0 = tg & ~31u;
            uint32_t lane = tg & 31u;
            uint32_t g_tiles = (nt_n - t0 < 32u) ? (nt_n - t0) : 32u;
            size_t grp_off = (size_t)t0 * nt_k * w_words;
            uint32_t rbase = tg << 4;
            for (uint32_t kt = 0u; kt < nt_k; kt++) {
                uint32_t c0 = kt << 4;
                for (uint32_t w = 0u; w < w_words; w++) {
                    tw[w] = streams[grp_off + ((size_t)kt * w_words + w) * g_tiles + lane];
                }
                ref_decode_tile_q(code_id, tw, tile_q);
                for (uint32_t tr = 0u; tr < 16u; tr++) {
                    uint32_t r = rbase + tr;
                    const uint8_t *qr = tile_q + tr * 16u;
                    for (uint32_t t = 0u; t < batch; t++) {
                        const float *xr = x_rot_b + (size_t)t * cols + c0;
                        float s = 0.0f;
                        for (uint32_t tc = 0u; tc < 16u; tc++) {
                            s += ((float)qr[tc] - centre) * xr[tc];
                        }
                        out_b[(size_t)t * rows + r] += s;
                    }
                }
            }
            for (uint32_t tr = 0u; tr < 16u; tr++) {
                uint32_t r = rbase + tr;
                float sru = s_row[r] * unit;
                for (uint32_t t = 0u; t < batch; t++) {
                    out_b[(size_t)t * rows + r] *= sru;
                }
            }
        }
    }

    if (hdr->rot_out > 1u) {
        for (uint32_t t = 0u; t < batch; t++) {
            float *dst = out_b + (size_t)t * rows;
            fitq_fwht_transform_f32(dst, dst, rows, hdr->rot_out, out_signs, 0u, 0u);
        }
    }
    free(x_rot_b);
}

typedef struct {
    double max_abs;
    double rel_l2;
    double cos_sim;
} err_stats_t;

static err_stats_t cmp_f32(const float *got, const float *ref, size_t n) {
    err_stats_t st = { 0.0, 0.0, 0.0 };
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double a = (double)got[i];
        double b = (double)ref[i];
        double d = fabs(a - b);
        if (d > st.max_abs) st.max_abs = d;
        dot += a * b;
        na += a * a;
        nb += b * b;
        diff2 += (a - b) * (a - b);
    }
    st.rel_l2 = (nb > 0.0) ? sqrt(diff2 / nb) : sqrt(diff2);
    st.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
    return st;
}

static void init_sim_dsp(uint32_t n_threads) {
    memset(&g_ctx, 0, sizeof(g_ctx));
    memset(&g_hmx, 0, sizeof(g_hmx));
    memset(&g_hmx_act, 0, sizeof(g_hmx_act));
    g_ctx.vtcm_bytes = 8u * 1024u * 1024u;
    g_ctx.vtcm_base = (uint8_t *)xalloc_aligned(4096u, g_ctx.vtcm_bytes);
    g_ctx.n_threads = n_threads;
    g_ctx.initialized = 1;
    g_ctx.xb_lohi_vtcm = (int8_t *)(g_ctx.vtcm_base + VTCM_XB_LOHI_OFF);
    g_ctx.xb_q3_vtcm = (int8_t *)(g_ctx.vtcm_base + VTCM_XB_Q3_OFF);
    g_ctx.xb_q2g64_vtcm = (int8_t *)(g_ctx.vtcm_base + VTCM_XB_Q2G64_OFF);
    g_ctx.xb_lohi_st_vtcm = (int8_t *)(g_ctx.vtcm_base + VTCM_XB_LOHI_ST_OFF);
    g_ctx.xb_q3_st_vtcm = (int8_t *)(g_ctx.vtcm_base + VTCM_XB_Q3_ST_OFF);
    g_ctx.x_lo = g_x_lo_l2[0];
    g_ctx.x_hi = g_x_hi_l2[0];
    g_ctx.x_q8 = g_x_q8_l2;
    g_ctx.x_sc_hf = g_x_sc_hf_l2[0];
    g_ctx.x_sc_f32 = g_x_sc_f32_l2[0];
    g_ctx.x_sum_x8 = g_x_sum_l2[0];
    for (uint32_t q = 0u; q < 4u; q++) g_ctx.x_q3[q] = g_x_q3_q[0][q];
    g_ctx.x_q3_sc_hf = g_x_q3_sc_hf[0];
    g_ctx.x_q3_sum_x7 = g_x_q3_sum_x7[0];
    g_ctx.x_q2_sum_x3 = g_x_q2_sum_x3[0];
    for (uint32_t q = 0u; q < 4u; q++) g_ctx.x_q2g64[q] = g_x_q2g64_q[0][q];
    g_ctx.x_q2g64_sc_hf = g_x_q2g64_sc_hf[0];
    g_ctx.x_q2g64_sum_even_x3 = g_x_q2g64_sum_even_x3[0];
    g_ctx.x_q2g64_sum_odd_x3 = g_x_q2g64_sum_odd_x3[0];
    for (uint32_t t = 0u; t < MAX_WORKERS; t++) {
        g_ctx.thr_out_v[t] = (float *)(g_ctx.vtcm_base + VTCM_THR_OUT_OFF + t * 128u);
    }
    g_ctx.f16_lut = (float *)(g_ctx.vtcm_base + VTCM_F16_LUT_OFF);
    for (uint32_t h = 0u; h < 65536u; h++) {
        g_ctx.f16_lut[h] = f16_bits_to_f32((uint16_t)h);
    }
    g_hmx.vtcm_base = g_ctx.vtcm_base + VTCM_HMX_OFF;
    g_hmx.vtcm_bytes = VTCM_HMX_SIZE;
    g_hmx.ok = 1u;
    g_hmx.step = HMX_STEP_OK;
    g_hmx_sim_fail_after = -1;
}

static void free_sim_dsp(void) {
    free(g_ctx.vtcm_base);
    g_ctx.vtcm_base = NULL;
    g_hmx.vtcm_base = NULL;
    g_hmx.ok = 0u;
    g_ctx.initialized = 0;
}

static int test_tile_expand_exact(void) {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    static const uint32_t codes[] = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u
    };
    uint32_t rows = 512u, cols = 256u;
    uint16_t *got = (uint16_t *)xalloc_aligned(128u, (size_t)(cols / 32u) * 2048u);
    uint16_t *ref = (uint16_t *)xalloc_aligned(128u, (size_t)(cols / 32u) * 2048u);
    int fails = 0;

    for (uint32_t i = 0u; i < 32u; i++) {
        if (g_hmx_fitq_k0_vec.u[i] != g_fitq_k0_u32[i & 3u]
            || g_hmx_fitq_k1_vec.u[i] != g_fitq_k1_u32[i & 3u]
            || g_fitq_k0_u32[i & 3u] != k_ref_k0[i & 3u]
            || g_fitq_k1_u32[i & 3u] != k_ref_k1[i & 3u]) {
            fprintf(stderr, "FAIL fitq hash constant table mismatch at lane %u\n", i);
            fails++;
            break;
        }
    }
    for (uint32_t cid = 0u; cid < 15u; cid++) {
        const fitq_code_meta_t *pm = &g_fitq_codes[cid];
        const ref_fitq_code_t *rm = &k_ref_codes[cid];
        int16_t prod_cx2 = (int16_t)(2.0f * pm->centre);
        if (pm->family != rm->family || pm->vec_len != rm->vec_len
            || pm->window_l != rm->window_l || pm->ks_c != rm->ks_c
            || pm->f_bits != rm->f_bits || pm->sc != rm->sc
            || pm->delta != rm->delta || pm->words_per_tile != rm->words_per_tile
            || prod_cx2 != rm->centre_x2 || g_fitq_centre_x2[cid] != prod_cx2) {
            fprintf(stderr, "FAIL fitq metadata table mismatch cid=%u\n", cid);
            fails++;
        }
        uint32_t tw[64];
        uint32_t fw_tmp[64];
        uint8_t q_prod[256];
        uint8_t q_ref[256];
        for (uint32_t w = 0u; w < pm->words_per_tile; w++) {
            tw[w] = (uint32_t)(rng_next(&rng) & 0xFFFFFFFFULL);
        }
        fitq_decode_tile_q_scalar(cid, tw, q_prod, fw_tmp);
        ref_decode_tile_q(cid, tw, q_ref);
        if (memcmp(q_prod, q_ref, 256u) != 0) {
            fprintf(stderr, "FAIL scalar_vs_ref decode mismatch cid=%u\n", cid);
            fails++;
        }
    }

    for (size_t ci = 0u; ci < sizeof(codes) / sizeof(codes[0]); ci++) {
        uint32_t cid = codes[ci];
        float unit = (cid == FITQ_PLAIN8_CODE_ID) ? 1.0f : 0.25f;
        uint8_t *rec = build_fitq_matrix(cid, rows, cols, 256u, 1u, unit, 0.02f, &rng, NULL);
        for (uint32_t r0 = 0u; r0 < rows; r0 += 96u) {
            if (r0 + 32u > rows) break;
            hmx_expand_fitq_32rows_kchunk(got, rec, r0, cols, 0u, cols, &g_hmx_thr_scratch[0]);
            ref_expand_fitq_32rows_kchunk(ref, rec, r0, cols, 0u, cols);
            if (memcmp(got, ref, (size_t)(cols / 32u) * 2048u) != 0) {
                fprintf(stderr, "FAIL tile_expand code_id=%u r0=%u mismatch\n", cid, r0);
                for (size_t i = 0u; i < (size_t)(cols / 32u) * 1024u; i++) {
                    if (got[i] != ref[i]) {
                        fprintf(stderr, "  first diff idx=%zu got=0x%04x ref=0x%04x\n", i, got[i], ref[i]);
                        break;
                    }
                }
                fails++;
            }
        }
        free(rec);
    }
    static const uint32_t edge_codes[] = { 6u, 7u, 8u, 9u, 10u, 14u, 15u };
    for (size_t ci = 0u; ci < sizeof(edge_codes) / sizeof(edge_codes[0]); ci++) {
        uint32_t cid = edge_codes[ci];
        float unit = (cid == FITQ_PLAIN8_CODE_ID) ? 1.0f : 0.25f;
        uint8_t *rec = build_fitq_matrix(cid, 544u, 384u, 128u, 1u, unit, 0.02f, &rng, NULL);
        hmx_expand_fitq_32rows_kchunk(got, rec, 512u, 384u, 128u, 256u, &g_hmx_thr_scratch[0]);
        ref_expand_fitq_32rows_kchunk(ref, rec, 512u, 384u, 128u, 256u);
        if (memcmp(got, ref, (size_t)(256u / 32u) * 2048u) != 0) {
            fprintf(stderr, "FAIL tile_expand partial_grp_kchunk cid=%u\n", cid);
            fails++;
        }
        free(rec);
        if (cid < 15u) {
            uint8_t *rec_odd = build_fitq_matrix(cid, 528u, 256u, 256u, 1u, unit, 0.02f, &rng, NULL);
            hmx_expand_fitq_32rows_kchunk(got, rec_odd, 512u, 256u, 0u, 256u, &g_hmx_thr_scratch[0]);
            free(rec_odd);
        }
    }
    free(got);
    free(ref);
    if (fails == 0) {
        printf("PASS tile_expand bit-exact (%zu codes + partial/kchunk/odd-g_tiles + table/scalar parity)\n",
               sizeof(codes) / sizeof(codes[0]));
    }
    return fails;
}

static void ref_fitq_gemv_a8(
    const uint8_t *rec,
    const int8_t *a8_q,
    const float *a8_sc,
    float sc_sum_a,
    uint32_t rows,
    uint32_t cols,
    float *out
) {
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    const uint32_t *streams = words + hdr->streams_off_w;
    const float *s_row = (const float *)(words + hdr->srow_off_w);
    uint32_t code_id = hdr->code_id;
    uint32_t nt_n = rows >> 4;
    uint32_t nt_k = cols >> 4;
    uint32_t w_words = k_ref_codes[code_id].words_per_tile;
    float unit = fitq_f32_from_bits(hdr->unit_bits);
    float cdot = (0.5f * (float)k_ref_codes[code_id].centre_x2) * sc_sum_a;
    uint32_t n_a8 = cols >> 7;
    uint32_t tw[64];
    uint8_t tile_q[256];

    for (uint32_t tg = 0u; tg < nt_n; tg++) {
        uint32_t t0 = tg & ~31u;
        uint32_t lane = tg & 31u;
        uint32_t g_tiles = (nt_n - t0 < 32u) ? (nt_n - t0) : 32u;
        size_t grp_off = (size_t)t0 * nt_k * w_words;
        float row_acc[16];
        for (uint32_t tr = 0u; tr < 16u; tr++) row_acc[tr] = 0.0f;
        for (uint32_t b = 0u; b < n_a8; b++) {
            int32_t blk_i32[16];
            for (uint32_t tr = 0u; tr < 16u; tr++) blk_i32[tr] = 0;
            for (uint32_t kb = 0u; kb < 8u; kb++) {
                uint32_t kt = b * 8u + kb;
                uint32_t c0 = kt << 4;
                for (uint32_t w = 0u; w < w_words; w++) {
                    tw[w] = streams[grp_off + ((size_t)kt * w_words + w) * g_tiles + lane];
                }
                ref_decode_tile_q(code_id, tw, tile_q);
                for (uint32_t tr = 0u; tr < 16u; tr++) {
                    int32_t d = 0;
                    for (uint32_t tc = 0u; tc < 16u; tc++) {
                        d += (int32_t)tile_q[tr * 16u + tc] * (int32_t)a8_q[c0 + tc];
                    }
                    blk_i32[tr] += d;
                }
            }
            for (uint32_t tr = 0u; tr < 16u; tr++) {
                row_acc[tr] += (float)blk_i32[tr] * a8_sc[b];
            }
        }
        uint32_t rg_base = tg << 4;
        for (uint32_t tr = 0u; tr < 16u; tr++) {
            uint32_t rg = rg_base + tr;
            out[rg] = (row_acc[tr] - cdot) * (s_row[rg] * unit);
        }
    }
}

static int test_hvx_dense_gemv_all_codes(void) {
    uint64_t rng = 0x778899AABBCCDDEEULL;
    const uint32_t rows = 512u, cols = 512u;
    int fails = 0;
    float *x_rot = (float *)xalloc_aligned(128u, (size_t)cols * 4u);
    int8_t *a8_q = (int8_t *)xalloc_aligned(128u, (size_t)cols);
    float *a8_sc = (float *)xalloc_aligned(128u, 64u * 4u);
    int32_t *a8_sum = (int32_t *)xalloc_aligned(128u, 64u * 4u);
    float *y_dense = (float *)xalloc_aligned(128u, (size_t)rows * 4u);
    float *y_ws = (float *)xalloc_aligned(128u, (size_t)rows * 4u);
    float *y_ref = (float *)xalloc_aligned(128u, (size_t)rows * 4u);
    for (uint32_t i = 0u; i < cols; i++) x_rot[i] = rng_f32(&rng, 1.0f);
    fitq_a8_quant_generic(x_rot, cols, a8_q, a8_sc, a8_sum);
    float sc_sum_a = 0.0f;
    for (uint32_t b = 0u; b < (cols >> 7); b++) sc_sum_a += a8_sc[b] * (float)a8_sum[b];

    fitq_thr_ws_t ws;
    fitq_bind_thr_ws(0u, &ws);

    for (uint32_t cid = 0u; cid < 15u; cid++) {
        uint8_t *rec = build_fitq_matrix(cid, rows, cols, 256u, 1u, 0.0625f, 0.05f, &rng, NULL);
        const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
        const uint32_t *words = (const uint32_t *)rec;
        const uint32_t *streams = words + hdr->streams_off_w;
        const float *s_row = (const float *)(words + hdr->srow_off_w);

        g_ctx.fitq_dense_job.code_id = cid;
        g_ctx.fitq_dense_job.rows = rows;
        g_ctx.fitq_dense_job.cols = cols;
        g_ctx.fitq_dense_job.use_a8 = 1u;
        g_ctx.fitq_dense_job.streams = streams;
        g_ctx.fitq_dense_job.s_row = s_row;
        g_ctx.fitq_dense_job.x_rot = x_rot;
        g_ctx.fitq_dense_job.a8_q = a8_q;
        g_ctx.fitq_dense_job.a8_sc = a8_sc;
        g_ctx.fitq_dense_job.unit = 0.0625f;
        g_ctx.fitq_dense_job.sc_sum_a = sc_sum_a;
        g_ctx.fitq_dense_job.out = y_dense;
        g_ctx.n_threads = 1u;
        run_fitq_dense_gemv_slice(0u);

        fitq_matvec_hvx_a8_ws(
            cid, rows, cols, streams, s_row, 0.0625f, x_rot, 1u,
            a8_q, a8_sc, a8_sum, y_ws, &ws
        );

        ref_fitq_gemv_a8(rec, a8_q, a8_sc, sc_sum_a, rows, cols, y_ref);
        err_stats_t e_d = cmp_f32(y_dense, y_ref, rows);
        err_stats_t e_w = cmp_f32(y_ws, y_ref, rows);
        int bad = (e_d.max_abs > 1e-6 || e_w.max_abs > 1e-6);
        if (bad) {
            fprintf(stderr, "FAIL hvx_gemv cid=%u dense_max=%.3e ws_max=%.3e\n",
                    cid, e_d.max_abs, e_w.max_abs);
            fails++;
        }
        free(rec);
    }

    static const uint32_t mg_codes[] = { 7u, 8u, 9u, 10u, 14u };
    const uint32_t mg_rows = 640u, mg_cols = 384u;
    float *mg_x = (float *)xalloc_aligned(128u, (size_t)mg_cols * 4u);
    int8_t *mg_q = (int8_t *)xalloc_aligned(128u, (size_t)mg_cols);
    float *mg_sc = (float *)xalloc_aligned(128u, 64u * 4u);
    int32_t *mg_sum = (int32_t *)xalloc_aligned(128u, 64u * 4u);
    float *mg_dense = (float *)xalloc_aligned(128u, (size_t)mg_rows * 4u);
    float *mg_ws = (float *)xalloc_aligned(128u, (size_t)mg_rows * 4u);
    float *mg_ref = (float *)xalloc_aligned(128u, (size_t)mg_rows * 4u);
    for (uint32_t i = 0u; i < mg_cols; i++) mg_x[i] = rng_f32(&rng, 1.0f);
    fitq_a8_quant_generic(mg_x, mg_cols, mg_q, mg_sc, mg_sum);
    float mg_sc_sum_a = 0.0f;
    for (uint32_t b = 0u; b < (mg_cols >> 7); b++) mg_sc_sum_a += mg_sc[b] * (float)mg_sum[b];
    for (size_t ci = 0u; ci < sizeof(mg_codes) / sizeof(mg_codes[0]); ci++) {
        uint32_t cid = mg_codes[ci];
        uint8_t *rec = build_fitq_matrix(cid, mg_rows, mg_cols, 128u, 1u, 0.0625f, 0.05f, &rng, NULL);
        const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
        const uint32_t *words = (const uint32_t *)rec;
        const uint32_t *streams = words + hdr->streams_off_w;
        const float *s_row = (const float *)(words + hdr->srow_off_w);

        g_ctx.fitq_dense_job.code_id = cid;
        g_ctx.fitq_dense_job.rows = mg_rows;
        g_ctx.fitq_dense_job.cols = mg_cols;
        g_ctx.fitq_dense_job.use_a8 = 1u;
        g_ctx.fitq_dense_job.streams = streams;
        g_ctx.fitq_dense_job.s_row = s_row;
        g_ctx.fitq_dense_job.x_rot = mg_x;
        g_ctx.fitq_dense_job.a8_q = mg_q;
        g_ctx.fitq_dense_job.a8_sc = mg_sc;
        g_ctx.fitq_dense_job.unit = 0.0625f;
        g_ctx.fitq_dense_job.sc_sum_a = mg_sc_sum_a;
        g_ctx.fitq_dense_job.out = mg_dense;
        g_ctx.n_threads = 1u;
        run_fitq_dense_gemv_slice(0u);

        fitq_matvec_hvx_a8_ws(
            cid, mg_rows, mg_cols, streams, s_row, 0.0625f, mg_x, 1u,
            mg_q, mg_sc, mg_sum, mg_ws, &ws
        );

        ref_fitq_gemv_a8(rec, mg_q, mg_sc, mg_sc_sum_a, mg_rows, mg_cols, mg_ref);
        err_stats_t e_d = cmp_f32(mg_dense, mg_ref, mg_rows);
        err_stats_t e_w = cmp_f32(mg_ws, mg_ref, mg_rows);
        if (e_d.max_abs > 1e-6 || e_w.max_abs > 1e-6) {
            fprintf(stderr, "FAIL hvx_gemv_multigrp cid=%u dense_max=%.3e ws_max=%.3e\n",
                    cid, e_d.max_abs, e_w.max_abs);
            fails++;
        }
        free(rec);
    }
    free(mg_x);
    free(mg_q);
    free(mg_sc);
    free(mg_sum);
    free(mg_dense);
    free(mg_ws);
    free(mg_ref);

    g_ctx.n_threads = 4u;
    free(x_rot);
    free(a8_q);
    free(a8_sc);
    free(a8_sum);
    free(y_dense);
    free(y_ws);
    free(y_ref);
    if (fails == 0) {
        printf("PASS hvx_dense_gemv_all_codes (15 codes)\n");
    }
    return fails;
}

typedef struct {
    uint32_t code_id;
    uint32_t rows;
    uint32_t cols;
    uint32_t batch;
    uint32_t rot_in;
    uint32_t rot_out;
    uint32_t check_exact_ref;
    const char *label;
} gemm_case_t;

static int test_v68_int32_to_f32(void) {
    static const int32_t edge_vals[] = {
        0, 1, -1, 2, -2, 4, -4, 100, -100,
        34464, -34464,
        65535, -65535, 65536, -65536,
        131072, -131072, 100000, -100000,
        2097152, -2097152,
        16777215, -16777215, 16777216, -16777216,
        16777217, 16777218, 16777219, -16777217, -16777219,
        33554431, -33554431,
        2147483520, INT32_MAX, INT32_MIN
    };
    const size_t n_edge = sizeof(edge_vals) / sizeof(edge_vals[0]);
    int fails = 0;

    for (size_t base = 0u; base < n_edge; base += 32u) {
        HVX_Vector vw = Q6_V_vzero();
        for (size_t lane = 0u; lane < 32u && base + lane < n_edge; lane++) {
            int32_t val = edge_vals[base + lane];
            memcpy(vw.b + lane * 4u, &val, 4u);
        }
        HVX_Vector got_full = aegon_vsf_from_vw_v68_emu(vw);
        HVX_Vector got_s22 = aegon_vsf_from_vw_s22_v68_emu(vw);
        for (size_t lane = 0u; lane < 32u && base + lane < n_edge; lane++) {
            int32_t w = edge_vals[base + lane];
            uint32_t want = f32_to_bits((float)w);
            uint32_t g_full = 0u, g_s22 = 0u;
            memcpy(&g_full, got_full.b + lane * 4u, 4u);
            memcpy(&g_s22, got_s22.b + lane * 4u, 4u);
            if (g_full != want) {
                fprintf(stderr, "FAIL v68_vsf_from_vw(%d): got=0x%08x want=0x%08x\n", w, g_full, want);
                fails++;
            }
            if (w >= -16777216 && w <= 16777216 && g_s22 != want) {
                fprintf(stderr, "FAIL v68_vsf_from_vw_s22(%d): got=0x%08x want=0x%08x\n", w, g_s22, want);
                fails++;
            }
        }
    }

    uint64_t rng = 0x517CC1B727220A95ULL;
    for (int iter = 0; iter < 128; iter++) {
        HVX_Vector vw;
        int32_t ws[32];
        for (int lane = 0; lane < 32; lane++) {
            ws[lane] = (int32_t)(rng_next(&rng) >> 32);
            memcpy(vw.b + lane * 4, &ws[lane], 4);
        }
        HVX_Vector got_full = aegon_vsf_from_vw_v68_emu(vw);
        for (int lane = 0; lane < 32; lane++) {
            uint32_t want = f32_to_bits((float)ws[lane]);
            uint32_t g_full = 0u;
            memcpy(&g_full, got_full.b + lane * 4, 4);
            if (g_full != want) {
                fprintf(stderr, "FAIL v68_vsf_from_vw rng(%d): got=0x%08x want=0x%08x\n", ws[lane], g_full, want);
                fails++;
                break;
            }
        }
        if (fails) break;
    }

    float *x_al = (float *)xalloc_aligned(128u, 132u * sizeof(float));
    int8_t *q_hvx = (int8_t *)xalloc_aligned(128u, 128u);
    int8_t *q_sca = (int8_t *)xalloc_aligned(128u, 128u);
    float sc_hvx = 0.0f, sc_sca = 0.0f;
    int32_t sum_hvx = 0, sum_sca = 0;
    for (int i = 0; i < 128; i++) x_al[i] = (float)(i - 64);
    x_al[0] = 127.0f;
    x_al[1] = 0.5f;
    x_al[2] = -0.5f;
    x_al[3] = 2.5f;
    x_al[4] = -2.5f;
    x_al[5] = 4.5f;
    x_al[6] = -4.5f;
    x_al[7] = 1.5f;
    x_al[8] = -1.5f;
    float *x_mis = (float *)xalloc_aligned(128u, 132u * sizeof(float));
    memcpy(x_mis + 1u, x_al, 128u * sizeof(float));
    fitq_a8_quant_generic(x_al, 128u, q_hvx, &sc_hvx, &sum_hvx);
    fitq_a8_quant_generic(x_mis + 1u, 128u, q_sca, &sc_sca, &sum_sca);
    if (memcmp(q_hvx, q_sca, 128u) != 0 || sum_hvx != sum_sca || f32_to_bits(sc_hvx) != f32_to_bits(sc_sca)) {
        fprintf(stderr, "FAIL fitq_a8_quant hvx vs scalar mismatch sum=(%d,%d) sc=(%.6e,%.6e)\n",
                sum_hvx, sum_sca, sc_hvx, sc_sca);
        for (int i = 0; i < 128; i++) {
            if (q_hvx[i] != q_sca[i]) {
                fprintf(stderr, "  idx=%d x=%f hvx=%d sca=%d\n", i, x_al[i], q_hvx[i], q_sca[i]);
                break;
            }
        }
        fails++;
    }
    if (q_hvx[1] != 1 || q_hvx[2] != -1 || q_hvx[3] != 3 || q_hvx[4] != -3
        || q_hvx[5] != 5 || q_hvx[6] != -5 || q_hvx[7] != 2 || q_hvx[8] != -2) {
        fprintf(stderr, "FAIL fitq_a8_quant half-away rounding mismatch\n");
        fails++;
    }
    free(x_al);
    free(x_mis);
    free(q_hvx);
    free(q_sca);

    if (fails == 0) {
        printf("PASS v68_int32_to_f32_and_a8_quant\n");
    }
    return fails;
}

static int test_hvx_dense_gemv_non512_rows(void) {
    static const uint32_t codes[] = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u };
    static const uint32_t shapes[][2] = {
        { 16u, 128u },
        { 256u, 256u },
        { 256u, 3072u },
        { 768u, 128u },
        { 896u, 256u },
    };
    uint64_t rng = 0xD0A4202651203840ULL;
    int fails = 0;
    fitq_thr_ws_t ws;
    fitq_bind_thr_ws(0u, &ws);

    for (size_t si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        uint32_t rows = shapes[si][0];
        uint32_t cols = shapes[si][1];
        float *x_rot = (float *)xalloc_aligned(128u, (size_t)cols * 4u);
        int8_t *a8_q = (int8_t *)xalloc_aligned(128u, (size_t)cols);
        float *a8_sc = (float *)xalloc_aligned(128u, 64u * 4u);
        int32_t *a8_sum = (int32_t *)xalloc_aligned(128u, 64u * 4u);
        float *y_dense = (float *)xalloc_aligned(128u, (size_t)rows * 4u);
        float *y_ws = (float *)xalloc_aligned(128u, (size_t)rows * 4u);
        float *y_ref = (float *)xalloc_aligned(128u, (size_t)rows * 4u);
        for (uint32_t i = 0u; i < cols; i++) x_rot[i] = rng_f32(&rng, 1.0f);
        fitq_a8_quant_generic(x_rot, cols, a8_q, a8_sc, a8_sum);
        float sc_sum_a = 0.0f;
        for (uint32_t b = 0u; b < (cols >> 7); b++) sc_sum_a += a8_sc[b] * (float)a8_sum[b];

        for (size_t ci = 0u; ci < sizeof(codes) / sizeof(codes[0]); ci++) {
            uint32_t cid = codes[ci];
            uint8_t *rec = build_fitq_matrix(cid, rows, cols, 128u, 1u, 0.0625f, 0.05f, &rng, NULL);
            const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
            const uint32_t *words = (const uint32_t *)rec;
            const uint32_t *streams = words + hdr->streams_off_w;
            const float *s_row = (const float *)(words + hdr->srow_off_w);

            g_ctx.fitq_dense_job.code_id = cid;
            g_ctx.fitq_dense_job.rows = rows;
            g_ctx.fitq_dense_job.cols = cols;
            g_ctx.fitq_dense_job.use_a8 = 1u;
            g_ctx.fitq_dense_job.streams = streams;
            g_ctx.fitq_dense_job.s_row = s_row;
            g_ctx.fitq_dense_job.x_rot = x_rot;
            g_ctx.fitq_dense_job.a8_q = a8_q;
            g_ctx.fitq_dense_job.a8_sc = a8_sc;
            g_ctx.fitq_dense_job.unit = 0.0625f;
            g_ctx.fitq_dense_job.sc_sum_a = sc_sum_a;
            g_ctx.fitq_dense_job.out = y_dense;
            g_ctx.n_threads = 4u;
            memset(y_dense, 0xA5, (size_t)rows * 4u);
            for (uint32_t tid = 0u; tid < 4u; tid++) run_fitq_dense_gemv_slice(tid);

            memset(y_ws, 0x5A, (size_t)rows * 4u);
            fitq_matvec_hvx_a8_ws(
                cid, rows, cols, streams, s_row, 0.0625f, x_rot, 1u,
                a8_q, a8_sc, a8_sum, y_ws, &ws
            );

            ref_fitq_gemv_a8(rec, a8_q, a8_sc, sc_sum_a, rows, cols, y_ref);
            err_stats_t e_d = cmp_f32(y_dense, y_ref, rows);
            err_stats_t e_w = cmp_f32(y_ws, y_ref, rows);
            if (e_d.max_abs > 1e-5 || e_w.max_abs > 1e-5) {
                fprintf(stderr, "FAIL hvx_non512 cid=%u (%u,%u) dense_max=%.3e ws_max=%.3e\n",
                        cid, rows, cols, e_d.max_abs, e_w.max_abs);
                fails++;
            }
            free(rec);
        }
        free(x_rot);
        free(a8_q);
        free(a8_sc);
        free(a8_sum);
        free(y_dense);
        free(y_ws);
        free(y_ref);
    }

    static const uint32_t extra_shapes[][2] = {
        { 896u, 3072u },
        { 14720u, 128u },
    };
    for (size_t si = 0u; si < sizeof(extra_shapes) / sizeof(extra_shapes[0]); si++) {
        uint32_t rows = extra_shapes[si][0];
        uint32_t cols = extra_shapes[si][1];
        float *x_rot = (float *)xalloc_aligned(128u, (size_t)cols * 4u);
        int8_t *a8_q = (int8_t *)xalloc_aligned(128u, (size_t)cols);
        float *a8_sc = (float *)xalloc_aligned(128u, 64u * 4u);
        int32_t *a8_sum = (int32_t *)xalloc_aligned(128u, 64u * 4u);
        float *y_dense = (float *)xalloc_aligned(128u, (size_t)rows * 4u);
        float *y_ws = (float *)xalloc_aligned(128u, (size_t)rows * 4u);
        float *y_ref = (float *)xalloc_aligned(128u, (size_t)rows * 4u);
        for (uint32_t i = 0u; i < cols; i++) x_rot[i] = rng_f32(&rng, 1.0f);
        fitq_a8_quant_generic(x_rot, cols, a8_q, a8_sc, a8_sum);
        float sc_sum_a = 0.0f;
        for (uint32_t b = 0u; b < (cols >> 7); b++) sc_sum_a += a8_sc[b] * (float)a8_sum[b];
        uint32_t cid = 6u;
        uint8_t *rec = build_fitq_matrix(cid, rows, cols, 128u, 1u, 0.0625f, 0.05f, &rng, NULL);
        const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
        const uint32_t *words = (const uint32_t *)rec;
        const uint32_t *streams = words + hdr->streams_off_w;
        const float *s_row = (const float *)(words + hdr->srow_off_w);

        g_ctx.fitq_dense_job.code_id = cid;
        g_ctx.fitq_dense_job.rows = rows;
        g_ctx.fitq_dense_job.cols = cols;
        g_ctx.fitq_dense_job.use_a8 = 1u;
        g_ctx.fitq_dense_job.streams = streams;
        g_ctx.fitq_dense_job.s_row = s_row;
        g_ctx.fitq_dense_job.x_rot = x_rot;
        g_ctx.fitq_dense_job.a8_q = a8_q;
        g_ctx.fitq_dense_job.a8_sc = a8_sc;
        g_ctx.fitq_dense_job.unit = 0.0625f;
        g_ctx.fitq_dense_job.sc_sum_a = sc_sum_a;
        g_ctx.fitq_dense_job.out = y_dense;
        g_ctx.n_threads = 4u;
        memset(y_dense, 0xA5, (size_t)rows * 4u);
        for (uint32_t tid = 0u; tid < 4u; tid++) run_fitq_dense_gemv_slice(tid);

        memset(y_ws, 0x5A, (size_t)rows * 4u);
        fitq_matvec_hvx_a8_ws(
            cid, rows, cols, streams, s_row, 0.0625f, x_rot, 1u,
            a8_q, a8_sc, a8_sum, y_ws, &ws
        );

        ref_fitq_gemv_a8(rec, a8_q, a8_sc, sc_sum_a, rows, cols, y_ref);
        err_stats_t e_d = cmp_f32(y_dense, y_ref, rows);
        err_stats_t e_w = cmp_f32(y_ws, y_ref, rows);
        if (e_d.max_abs > 1e-5 || e_w.max_abs > 1e-5) {
            fprintf(stderr, "FAIL hvx_non512_extra cid=%u (%u,%u) dense_max=%.3e ws_max=%.3e\n",
                    cid, rows, cols, e_d.max_abs, e_w.max_abs);
            fails++;
        }
        free(rec);
        free(x_rot);
        free(a8_q);
        free(a8_sc);
        free(a8_sum);
        free(y_dense);
        free(y_ws);
        free(y_ref);
    }

    if (fails == 0) {
        printf("PASS hvx_dense_gemv_non512_rows\n");
    }
    return fails;
}

static int test_tile_gemm(void) {
    int fails = test_tile_expand_exact();
    fails += test_hvx_dense_gemv_all_codes();
    fails += test_v68_int32_to_f32();
    fails += test_hvx_dense_gemv_non512_rows();
    uint64_t rng = 0xCAFEBABE55AA1122ULL;

    static const gemm_case_t cases[] = {
        { 4u,   512u,  1024u, 32u,  512u,    1u, 1u, "fq1p5_512x1024_b32_rin512" },
        { 6u,   512u,  1024u, 32u,  512u,  512u, 1u, "fq2_512x1024_b32_rin512_rout512" },
        { 7u,   512u,  1024u, 32u,  512u,  512u, 1u, "fq2p5_512x1024_b32_rin512_rout512" },
        { 8u,   512u,  1024u, 32u,  512u,    1u, 1u, "fq3_512x1024_b32_rin512" },
        { 9u,   512u,  1024u, 32u,  512u,  512u, 1u, "fq3p5_512x1024_b32_rin512_rout512" },
        { 10u,  512u,  1024u, 32u,  512u,  512u, 1u, "fq4_512x1024_b32_rin512_rout512" },
        { 11u,  512u,  1024u, 32u,  512u,    1u, 1u, "fq4p5_512x1024_b32_rin512" },
        { 12u,  512u,  1024u, 32u,  512u,    1u, 1u, "fq5_512x1024_b32_rin512" },
        { 13u,  512u,  1024u, 32u,  512u,    1u, 1u, "fq5p5_512x1024_b32_rin512" },
        { 14u,  512u,  1024u, 32u,  512u,  512u, 1u, "fq6_512x1024_b32_rin512_rout512" },
        { 15u,  512u,  1024u, 32u,  512u,    1u, 1u, "plain8_512x1024_b32_rin512" },
        { 15u,  512u,  1024u, 32u,  512u,  512u, 1u, "plain8_512x1024_b32_rin512_rout512" },
        { 6u,   512u,  1024u, 32u,    1u,    1u, 1u, "fq2_512x1024_b32_norot" },
        { 6u,  4096u,  4096u, 32u, 2048u,    1u, 0u, "granite_fq2_4096x4096_b32_rin2048" },
        { 6u,  4096u,  4096u, 64u, 2048u, 2048u, 0u, "granite_fq2_4096x4096_b64_rin2048_rout2048" },
        { 6u, 12800u,  4096u, 32u, 2048u,    1u, 0u, "granite_fq2_12800x4096_b32_rin2048" },
        { 6u,  4096u, 12800u, 32u,  512u,    1u, 0u, "granite_fq2_4096x12800_b32_rin512" },
        { 6u,  4096u, 12800u, 64u,  512u, 2048u, 0u, "granite_fq2_4096x12800_b64_rin512_rout2048" },
        { 6u,   512u, 16384u, 64u, 2048u,  512u, 1u, "multichunk_fq2_512x16384_b64_rin2048_rout512" },
        { 15u, 4096u,  4096u, 32u, 1024u,    1u, 0u, "granite_plain8_4096x4096_b32_rin1024" },
    };

    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const gemm_case_t *c = &cases[i];
        float unit = (c->code_id == FITQ_PLAIN8_CODE_ID) ? 1.0f : 0.0625f;
        float srow_amp = (c->code_id == FITQ_PLAIN8_CODE_ID) ? 0.002f : 0.05f;
        uint8_t *rec = build_fitq_matrix(c->code_id, c->rows, c->cols, c->rot_in, c->rot_out, unit, srow_amp, &rng, NULL);
        float *x_b = (float *)xalloc_aligned(128u, (size_t)c->batch * c->cols * 4u);
        float *y_hmx = (float *)xalloc_aligned(128u, (size_t)c->batch * c->rows * 4u);
        float *y_hvx = (float *)xalloc_aligned(128u, (size_t)c->batch * c->rows * 4u);
        for (size_t j = 0u; j < (size_t)c->batch * c->cols; j++) x_b[j] = rng_f32(&rng, 0.5f);

        g_hmx.ok = 1u;
        g_hmx_act.packed_valid = 0u;
        int ok = dispatch_hmx_fitq_gemm_b(rec, x_b, c->rows, c->cols, c->batch, y_hmx);
        if (ok <= 0) {
            fprintf(stderr, "FAIL %s: dispatch_hmx_fitq_gemm_b returned %d\n", c->label, ok);
            fails++;
        } else if (c->check_exact_ref) {
            float *y_ref = (float *)xalloc_aligned(128u, (size_t)c->batch * c->rows * 4u);
            dispatch_fitq_dense_gemm_hvx_b(rec, x_b, c->rows, c->cols, c->batch, y_hvx);
            ref_fitq_gemm_f32(rec, x_b, c->rows, c->cols, c->batch, y_ref);
            err_stats_t e_hmx = cmp_f32(y_hmx, y_ref, (size_t)c->batch * c->rows);
            err_stats_t e_hvx = cmp_f32(y_hvx, y_ref, (size_t)c->batch * c->rows);
            double hmx_tol = (c->code_id >= 12u && c->code_id <= 14u) ? 5e-3 : 3e-3;
            double hvx_tol = (c->rot_in > 1u) ? 2.5e-2 : 1e-4;
            int bad = (e_hmx.rel_l2 > hmx_tol || e_hmx.cos_sim < 0.9999
                       || e_hvx.rel_l2 > hvx_tol || e_hvx.cos_sim < 0.9995);
            printf("%s %s: hmx(rel=%.2e cos=%.6f max=%.2e) hvx(rel=%.2e cos=%.6f max=%.2e)\n",
                   bad ? "FAIL" : "PASS", c->label,
                   e_hmx.rel_l2, e_hmx.cos_sim, e_hmx.max_abs,
                   e_hvx.rel_l2, e_hvx.cos_sim, e_hvx.max_abs);
            if (bad) fails++;
            free(y_ref);
        } else {
            uint32_t probe_b = (c->batch > 4u) ? 4u : c->batch;
            float *y_hvx_p = (float *)xalloc_aligned(128u, (size_t)probe_b * c->rows * 4u);
            dispatch_fitq_dense_gemm_hvx_b(rec, x_b, c->rows, c->cols, probe_b, y_hvx_p);
            err_stats_t e = cmp_f32(y_hmx, y_hvx_p, (size_t)probe_b * c->rows);
            int bad = (e.rel_l2 > 2.5e-2 || e.cos_sim < 0.9995);
            printf("%s %s: hmx_vs_hvx(probe_b=%u rel=%.2e cos=%.6f max=%.2e)\n",
                   bad ? "FAIL" : "PASS", c->label, probe_b, e.rel_l2, e.cos_sim, e.max_abs);
            if (bad) fails++;
            free(y_hvx_p);
        }

        free(rec);
        free(x_b);
        free(y_hmx);
        free(y_hvx);
    }

    {
        uint32_t rows = 512u, cols = 1024u, batch = 32u;
        uint8_t *rec = build_fitq_matrix(6u, rows, cols, 512u, 512u, 0.0625f, 0.05f, &rng, NULL);
        float *x_b = (float *)xalloc_aligned(128u, (size_t)batch * cols * 4u);
        float *y_fb = (float *)xalloc_aligned(128u, (size_t)batch * rows * 4u);
        float *y_hvx = (float *)xalloc_aligned(128u, (size_t)batch * rows * 4u);
        for (size_t j = 0u; j < (size_t)batch * cols; j++) x_b[j] = rng_f32(&rng, 0.5f);
        dispatch_fitq_dense_gemm_hvx_b(rec, x_b, rows, cols, batch, y_hvx);

        uint64_t hmx_counts[2] = { 0u, 0u };
        g_hmx.ok = 1u;
        g_hmx.step = HMX_STEP_OK;
        g_hmx_act.packed_valid = 0u;
        g_hmx_sim_fail_after = 0;
        qwen35_prefill_mat(MAT_DTYPE_FITQ, 0u, 0u, rec, NULL, NULL, x_b, rows, cols, batch, y_fb, hmx_counts);
        err_stats_t e = cmp_f32(y_fb, y_hvx, (size_t)batch * rows);
        int bad = (hmx_counts[0] != 0u || hmx_counts[1] != 1u || g_hmx.ok != 0u || e.max_abs > 1e-6);
        printf("%s runtime_fail_fallback: ok=%u hmx_ok=%llu hmx_fb=%llu max=%.2e\n",
               bad ? "FAIL" : "PASS", g_hmx.ok,
               (unsigned long long)hmx_counts[0], (unsigned long long)hmx_counts[1], e.max_abs);
        if (bad) fails++;
        g_hmx.ok = 1u;
        g_hmx.step = HMX_STEP_OK;
        g_hmx_sim_fail_after = -1;
        free(rec);
        free(x_b);
        free(y_fb);
        free(y_hvx);
    }

    return fails;
}

static size_t append_blob(uint8_t *slab, size_t *off, const void *src, size_t bytes) {
    size_t pos = align_up_sz(*off, 128u);
    memcpy(slab + pos, src, bytes);
    *off = pos + bytes;
    return pos;
}

static int test_gqa_e2e(void) {
    uint64_t rng = 0x20261229ULL;
    const uint32_t num_layers = 2u;
    const uint32_t hs = 512u;
    const uint32_t inter = 1024u;
    const uint32_t n_heads = 8u;
    const uint32_t n_kv = 4u;
    const uint32_t hd = 64u;
    const uint32_t q_dim = n_heads * hd;
    const uint32_t kv_dim = n_kv * hd;
    const uint32_t kv_cap = 64u;
    const uint32_t batch = 32u;

    size_t slab_cap = 32u * 1024u * 1024u;
    uint8_t *slab = (uint8_t *)xalloc_aligned(128u, slab_cap);
    size_t slab_off = 0u;

    qwen35_slab_desc_t sd;
    memset(&sd, 0, sizeof(sd));
    sd.num_layers = num_layers;
    sd.pos = 0u;
    sd.hidden_size = hs;
    sd.intermediate_size = inter;
    sd.num_heads = n_heads;
    sd.num_kv_heads = n_kv;
    sd.head_dim = hd;
    sd.rotary_dim = hd;
    sd.kv_capacity = kv_cap;
    sd.rms_norm_eps = 1e-5f;
    sd.attention_scale = 1.0f / sqrtf((float)hd);
    sd.flags = QWEN35_SLAB_FLAG_QK_NORM;

    size_t state_off = 0u;
    static const uint32_t mat_codes[2][7] = {
        { 6u, 7u, 8u, 6u, 6u, 8u, 15u },
        { 15u, 6u, 7u, 8u, 7u, 6u, 6u },
    };
    static const uint32_t mat_rout[2][7] = {
        { 512u, 256u, 256u, 512u, 512u, 1u, 512u },
        { 1u, 256u, 1u, 512u, 1u, 512u, 1u },
    };

    float *norm_tmp = (float *)xalloc_aligned(128u, hs * 4u);
    for (uint32_t li = 0u; li < num_layers; li++) {
        qwen35_layer_desc_t *L = &sd.layers[li];
        L->layer_idx = li;
        L->is_full_attn = QWEN35_LAYER_FULL_ATTN;
        L->fitq_mask = 0x7Fu;

        for (uint32_t i = 0u; i < hs; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->attn_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hs * 4u);
        for (uint32_t i = 0u; i < hs; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->post_attn_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hs * 4u);
        for (uint32_t i = 0u; i < hd; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->q_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hd * 4u);
        for (uint32_t i = 0u; i < hd; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->k_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hd * 4u);

        uint32_t mr[7] = { q_dim, kv_dim, kv_dim, hs, inter, inter, hs };
        uint32_t mc[7] = { hs, hs, hs, q_dim, hs, hs, inter };
        uint32_t *offs[7] = {
            &L->q_qs_off, &L->k_qs_off, &L->v_qs_off, &L->o_qs_off,
            &L->ffn_gate_qs_off, &L->ffn_up_qs_off, &L->ffn_down_qs_off
        };
        for (uint32_t s = 0u; s < 7u; s++) {
            uint32_t cid = mat_codes[li][s];
            float unit = (cid == FITQ_PLAIN8_CODE_ID) ? 1.0f : 0.0625f;
            float srow_amp = (cid == FITQ_PLAIN8_CODE_ID) ? 0.0005f : 0.008f;
            size_t mb = 0u;
            uint8_t *m = build_fitq_matrix(cid, mr[s], mc[s], 256u, mat_rout[li][s], unit, srow_amp, &rng, &mb);
            *offs[s] = (uint32_t)append_blob(slab, &slab_off, m, mb);
            free(m);
        }

        size_t kv_bytes = (size_t)n_kv * kv_cap * hd * 2u;
        L->kv_k_off = (uint32_t)state_off;
        state_off += align_up_sz(kv_bytes, 128u);
        L->kv_v_off = (uint32_t)state_off;
        state_off += align_up_sz(kv_bytes, 128u);
    }
    free(norm_tmp);
    if (slab_off > slab_cap) {
        fprintf(stderr, "FAIL: slab overflow %zu > %zu\n", slab_off, slab_cap);
        free(slab);
        return 1;
    }

    float *aux_all = (float *)xalloc_aligned(128u, (size_t)batch * 128u * 4u);
    for (uint32_t t = 0u; t < batch; t++) {
        float *c = aux_all + (size_t)t * 128u;
        float *s = c + 64u;
        for (uint32_t j = 0u; j < hd / 2u; j++) {
            float ang = (float)t * powf(10000.0f, -2.0f * (float)j / (float)hd);
            c[j] = cosf(ang);
            s[j] = sinf(ang);
        }
    }

    float *h_in = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    for (size_t i = 0u; i < (size_t)batch * hs; i++) h_in[i] = rng_f32(&rng, 0.5f);

    uint8_t *st_hmx = (uint8_t *)xalloc_aligned(128u, state_off);
    uint8_t *st_hvx = (uint8_t *)xalloc_aligned(128u, state_off);
    uint8_t *st_b1  = (uint8_t *)xalloc_aligned(128u, state_off);
    float *out_hmx = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    float *out_hvx = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    float *out_b1  = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);

    uint64_t sub_ticks[3] = { 0u, 0u, 0u };
    uint64_t hmx_counts[2] = { 0u, 0u };
    uint64_t attn_sub[4] = { 0u, 0u, 0u, 0u };
    uint64_t dn_sub[4] = { 0u, 0u, 0u, 0u };

    g_hmx.ok = 1u;
    g_hmx.step = HMX_STEP_OK;
    g_hmx_act.packed_valid = 0u;
    memcpy(g_prefill_l2, h_in, (size_t)batch * hs * 4u);
    int rc_hmx = run_qwen35_slab_batch_hmx_body(
        slab, &sd, 0u, batch, aux_all, st_hmx, sub_ticks, hmx_counts, attn_sub, dn_sub
    );
    memcpy(out_hmx, g_prefill_l2, (size_t)batch * hs * 4u);

    g_hmx.ok = 0u;
    g_hmx.step = HMX_STEP_DISABLED;
    memcpy(g_prefill_l2, h_in, (size_t)batch * hs * 4u);
    int rc_hvx = run_qwen35_slab_batch_body(
        slab, &sd, 0u, batch, aux_all, st_hvx, NULL, 0u, sub_ticks
    );
    memcpy(out_hvx, g_prefill_l2, (size_t)batch * hs * 4u);

    for (uint32_t t = 0u; t < batch; t++) {
        memcpy(g_l2_scratch, h_in + (size_t)t * hs, (size_t)hs * 4u);
        run_qwen35_slab_b1_body(slab, &sd, t, aux_all + (size_t)t * 128u, st_b1, sub_ticks);
        memcpy(out_b1 + (size_t)t * hs, g_l2_scratch, (size_t)hs * 4u);
    }

    err_stats_t e_hmx_hvx = cmp_f32(out_hmx, out_hvx, (size_t)batch * hs);
    err_stats_t e_hmx_b1  = cmp_f32(out_hmx, out_b1, (size_t)batch * hs);
    err_stats_t e_hvx_b1  = cmp_f32(out_hvx, out_b1, (size_t)batch * hs);

    int bad = (rc_hmx != 0 || rc_hvx != 0
               || hmx_counts[0] != 14u || hmx_counts[1] != 0u
               || e_hmx_hvx.cos_sim < 0.9999 || e_hmx_hvx.rel_l2 > 2e-2
               || e_hmx_b1.cos_sim < 0.9999 || e_hmx_b1.rel_l2 > 2e-2
               || e_hvx_b1.max_abs > 1e-4);
    printf("%s gqa_e2e: rc=(%d,%d) hmx_counts=(%llu,%llu) hmx_vs_hvx(rel=%.2e cos=%.6f max=%.2e) hmx_vs_b1(rel=%.2e cos=%.6f max=%.2e) hvx_vs_b1(max=%.2e)\n",
           bad ? "FAIL" : "PASS", rc_hmx, rc_hvx,
           (unsigned long long)hmx_counts[0], (unsigned long long)hmx_counts[1],
           e_hmx_hvx.rel_l2, e_hmx_hvx.cos_sim, e_hmx_hvx.max_abs,
           e_hmx_b1.rel_l2, e_hmx_b1.cos_sim, e_hmx_b1.max_abs,
           e_hvx_b1.max_abs);

    free(slab);
    free(aux_all);
    free(h_in);
    free(st_hmx);
    free(st_hvx);
    free(st_b1);
    free(out_hmx);
    free(out_hvx);
    free(out_b1);
    return bad ? 1 : 0;
}

static uint8_t *read_file_aligned(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "FAIL: cannot open %s for reading\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    size_t len = (size_t)sz;
    uint8_t *buf = (uint8_t *)xalloc_aligned(128u, len > 0u ? len : 128u);
    if (len > 0u && fread(buf, 1u, len, f) != len) {
        fprintf(stderr, "FAIL: short read from %s\n", path);
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = len;
    return buf;
}

static int write_file_exact(const char *path, const void *buf, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "FAIL: cannot open %s for writing\n", path);
        return 1;
    }
    if (len > 0u && fwrite(buf, 1u, len, f) != len) {
        fprintf(stderr, "FAIL: short write to %s\n", path);
        fclose(f);
        return 1;
    }
    fclose(f);
    return 0;
}

static int verify_slab_from_files(
    const char *desc_path,
    const char *slab_path,
    const char *aux_path,
    const char *h_in_path,
    const char *h_out_hmx_path,
    const char *h_out_hvx_path,
    const char *h_out_b1_path
) {
    size_t desc_len = 0u, slab_len = 0u, aux_len = 0u, h_in_len = 0u;
    uint8_t *desc_raw = read_file_aligned(desc_path, &desc_len);
    uint8_t *slab = read_file_aligned(slab_path, &slab_len);
    uint8_t *aux_raw = read_file_aligned(aux_path, &aux_len);
    uint8_t *h_in_raw = read_file_aligned(h_in_path, &h_in_len);
    if (!desc_raw || !slab || !aux_raw || !h_in_raw) {
        free(desc_raw); free(slab); free(aux_raw); free(h_in_raw);
        return 1;
    }
    if (desc_len != sizeof(qwen35_slab_desc_t)) {
        fprintf(stderr, "FAIL: desc size %zu != sizeof(qwen35_slab_desc_t)=%zu\n",
                desc_len, sizeof(qwen35_slab_desc_t));
        free(desc_raw); free(slab); free(aux_raw); free(h_in_raw);
        return 1;
    }

    qwen35_slab_desc_t sd;
    memcpy(&sd, desc_raw, sizeof(sd));
    free(desc_raw);

    if (sd.hidden_size == 0u || (aux_len % (128u * 4u)) != 0u) {
        fprintf(stderr, "FAIL: invalid hidden_size=%u or aux_len=%zu\n", sd.hidden_size, aux_len);
        free(slab); free(aux_raw); free(h_in_raw);
        return 1;
    }
    uint32_t batch = (uint32_t)(aux_len / (128u * 4u));
    if (sd.flags & QWEN35_SLAB_FLAG_DUAL_ROPE) {
        if ((batch & 1u) != 0u) {
            free(slab); free(aux_raw); free(h_in_raw);
            return 1;
        }
        batch >>= 1;
    }
    size_t h_bytes = (size_t)batch * sd.hidden_size * 4u;
    if (batch == 0u || batch > HMX_MAX_BATCH || h_in_len != h_bytes) {
        fprintf(stderr, "FAIL: batch=%u h_in_len=%zu != expected=%zu\n", batch, h_in_len, h_bytes);
        free(slab); free(aux_raw); free(h_in_raw);
        return 1;
    }

    size_t kv_fmt_bytes = (sd.flags & QWEN35_SLAB_FLAG_KV_Q8)
        ? ((size_t)sd.num_kv_heads * sd.kv_capacity * (sd.head_dim + (sd.head_dim >> 5) * 2u))
        : ((size_t)sd.num_kv_heads * sd.kv_capacity * sd.head_dim * 2u);
    size_t state_bytes = 0u;
    for (uint32_t li = 0u; li < sd.num_layers; li++) {
        const qwen35_layer_desc_t *L = &sd.layers[li];
        size_t end_k = (size_t)L->kv_k_off + align_up_sz(kv_fmt_bytes, 128u);
        size_t end_v = (size_t)L->kv_v_off + align_up_sz(kv_fmt_bytes, 128u);
        if (end_k > state_bytes) state_bytes = end_k;
        if (end_v > state_bytes) state_bytes = end_v;
    }
    if (state_bytes == 0u) state_bytes = 128u;

    const float *aux_all = (const float *)aux_raw;
    const float *h_in = (const float *)h_in_raw;
    uint8_t *st_hmx = (uint8_t *)xalloc_aligned(128u, state_bytes);
    uint8_t *st_hvx = (uint8_t *)xalloc_aligned(128u, state_bytes);
    uint8_t *st_b1  = (uint8_t *)xalloc_aligned(128u, state_bytes);
    float *out_hmx = (float *)xalloc_aligned(128u, h_bytes);
    float *out_hvx = (float *)xalloc_aligned(128u, h_bytes);
    float *out_b1  = (float *)xalloc_aligned(128u, h_bytes);

    uint64_t sub_ticks[3] = { 0u, 0u, 0u };
    uint64_t hmx_counts[2] = { 0u, 0u };
    uint64_t attn_sub[4] = { 0u, 0u, 0u, 0u };
    uint64_t dn_sub[4] = { 0u, 0u, 0u, 0u };

    g_hmx.ok = 1u;
    g_hmx.step = HMX_STEP_OK;
    g_hmx_act.packed_valid = 0u;
    memcpy(g_prefill_l2, h_in, h_bytes);
    int rc_hmx = run_qwen35_slab_batch_hmx_body(
        slab, &sd, sd.pos, batch, aux_all, st_hmx, sub_ticks, hmx_counts, attn_sub, dn_sub
    );
    memcpy(out_hmx, g_prefill_l2, h_bytes);

    g_hmx.ok = 0u;
    g_hmx.step = HMX_STEP_DISABLED;
    memcpy(g_prefill_l2, h_in, h_bytes);
    int rc_hvx = run_qwen35_slab_batch_body(
        slab, &sd, sd.pos, batch, aux_all, st_hvx, NULL, 0u, sub_ticks
    );
    memcpy(out_hvx, g_prefill_l2, h_bytes);

    for (uint32_t t = 0u; t < batch; t++) {
        memcpy(g_l2_scratch, h_in + (size_t)t * sd.hidden_size, (size_t)sd.hidden_size * 4u);
        run_qwen35_slab_b1_body(slab, &sd, sd.pos + t, aux_all + (size_t)t * 128u, st_b1, sub_ticks);
        memcpy(out_b1 + (size_t)t * sd.hidden_size, g_l2_scratch, (size_t)sd.hidden_size * 4u);
    }

    int werr = 0;
    werr |= write_file_exact(h_out_hmx_path, out_hmx, h_bytes);
    werr |= write_file_exact(h_out_hvx_path, out_hvx, h_bytes);
    werr |= write_file_exact(h_out_b1_path, out_b1, h_bytes);

    printf("VERIFY_SLAB rc=(%d,%d) hmx_counts=(%llu,%llu) batch=%u hs=%u layers=%u\n",
           rc_hmx, rc_hvx,
           (unsigned long long)hmx_counts[0], (unsigned long long)hmx_counts[1],
           batch, sd.hidden_size, sd.num_layers);

    free(slab); free(aux_raw); free(h_in_raw);
    free(st_hmx); free(st_hvx); free(st_b1);
    free(out_hmx); free(out_hvx); free(out_b1);
    return (rc_hmx != 0 || rc_hvx != 0 || werr != 0) ? 1 : 0;
}

static void fill_random_q4_soa(uint8_t *slab, size_t *off, uint32_t rows, uint32_t cols, uint32_t *qs_off, uint32_t *sc_off, float sc_val, uint64_t *rng) {
    size_t q_bytes = (size_t)rows * (cols >> 1);
    size_t s_bytes = (size_t)rows * (cols >> 5) * 2u;
    size_t q_pos = align_up_sz(*off, 128u);
    for (size_t i = 0u; i < q_bytes; i++) slab[q_pos + i] = (uint8_t)(rng_next(rng) & 255u);
    size_t s_pos = align_up_sz(q_pos + q_bytes, 128u);
    uint16_t *sc = (uint16_t *)(slab + s_pos);
    for (size_t i = 0u; i < s_bytes / 2u; i++) {
        float mag = 0.5f + 0.5f * (float)((rng_next(rng) & 255u) / 255.0f);
        sc[i] = f32_to_f16_bits(sc_val * mag);
    }
    *off = s_pos + s_bytes;
    *qs_off = (uint32_t)q_pos;
    *sc_off = (uint32_t)s_pos;
}

static int test_reg_h1(void) {
    uint64_t rng = 0x1111222233334444ULL;
    const uint32_t num_layers = 2u;
    const uint32_t hs = 512u, inter = 1024u;
    const uint32_t n_heads = 8u, n_kv = 4u, hd = 64u;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
    const uint32_t kv_cap = 64u, batch = 32u;

    uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 32u * 1024u * 1024u);
    size_t slab_off = 0u, state_off = 0u;
    qwen35_slab_desc_t sd;
    memset(&sd, 0, sizeof(sd));
    sd.num_layers = num_layers;
    sd.hidden_size = hs;
    sd.intermediate_size = inter;
    sd.num_heads = n_heads;
    sd.num_kv_heads = n_kv;
    sd.head_dim = hd;
    sd.rotary_dim = hd;
    sd.kv_capacity = kv_cap;
    sd.rms_norm_eps = 1e-5f;
    sd.attention_scale = 1.0f / sqrtf((float)hd);
    sd.flags = QWEN35_SLAB_FLAG_QK_NORM;

    float *norm_tmp = (float *)xalloc_aligned(128u, hs * 4u);
    for (uint32_t li = 0u; li < num_layers; li++) {
        qwen35_layer_desc_t *L = &sd.layers[li];
        L->layer_idx = li;
        L->is_full_attn = QWEN35_LAYER_FULL_ATTN;
        L->fitq_mask = 0x7Fu;
        for (uint32_t i = 0u; i < hs; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->attn_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hs * 4u);
        for (uint32_t i = 0u; i < hs; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->post_attn_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hs * 4u);
        for (uint32_t i = 0u; i < hd; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->q_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hd * 4u);
        for (uint32_t i = 0u; i < hd; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->k_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hd * 4u);

        uint32_t mr[7] = { q_dim, kv_dim, kv_dim, hs, inter, inter, hs };
        uint32_t mc[7] = { hs, hs, hs, q_dim, hs, hs, inter };
        uint32_t *offs[7] = {
            &L->q_qs_off, &L->k_qs_off, &L->v_qs_off, &L->o_qs_off,
            &L->ffn_gate_qs_off, &L->ffn_up_qs_off, &L->ffn_down_qs_off
        };
        for (uint32_t s = 0u; s < 7u; s++) {
            uint32_t force_hvx = (s == 3u || s == 6u) ? 1u : 0u;
            float unit = force_hvx ? 1e-9f : 0.0625f;
            float srow_amp = force_hvx ? 1e6f : 0.008f;
            size_t mb = 0u;
            uint8_t *m = build_fitq_matrix(6u, mr[s], mc[s], 256u, 1u, unit, srow_amp, &rng, &mb);
            *offs[s] = (uint32_t)append_blob(slab, &slab_off, m, mb);
            free(m);
        }
        size_t kv_bytes = (size_t)n_kv * kv_cap * hd * 2u;
        L->kv_k_off = (uint32_t)state_off;
        state_off += align_up_sz(kv_bytes, 128u);
        L->kv_v_off = (uint32_t)state_off;
        state_off += align_up_sz(kv_bytes, 128u);
    }
    free(norm_tmp);

    float *aux_all = (float *)xalloc_aligned(128u, (size_t)batch * 128u * 4u);
    for (uint32_t t = 0u; t < batch; t++) {
        float *c = aux_all + (size_t)t * 128u;
        float *s = c + 64u;
        for (uint32_t j = 0u; j < hd / 2u; j++) {
            float ang = (float)t * powf(10000.0f, -2.0f * (float)j / (float)hd);
            c[j] = cosf(ang);
            s[j] = sinf(ang);
        }
    }

    int fails = 0;
    uint8_t *st_hmx = (uint8_t *)xalloc_aligned(128u, state_off);
    uint8_t *st_hvx = (uint8_t *)xalloc_aligned(128u, state_off);
    float *h_in = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    float *out_hmx = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    float *out_hvx = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    g_hmx.ok = 1u;
    g_hmx.step = HMX_STEP_OK;
    g_hmx_act.packed_valid = 0u;

    for (uint32_t call = 0u; call < 2u; call++) {
        for (size_t i = 0u; i < (size_t)batch * hs; i++) h_in[i] = rng_f32(&rng, 0.5f);
        memset(st_hmx, 0, state_off);
        memset(st_hvx, 0, state_off);
        uint64_t sub_ticks[3] = { 0u, 0u, 0u };
        uint64_t hmx_counts[2] = { 0u, 0u };
        uint64_t attn_sub[4] = { 0u, 0u, 0u, 0u };
        uint64_t dn_sub[4] = { 0u, 0u, 0u, 0u };

        memcpy(g_prefill_l2, h_in, (size_t)batch * hs * 4u);
        int rc_hmx = run_qwen35_slab_batch_hmx_body(
            slab, &sd, 0u, batch, aux_all, st_hmx, sub_ticks, hmx_counts, attn_sub, dn_sub
        );
        memcpy(out_hmx, g_prefill_l2, (size_t)batch * hs * 4u);

        memcpy(g_prefill_l2, h_in, (size_t)batch * hs * 4u);
        int rc_hvx = run_qwen35_slab_batch_body(
            slab, &sd, 0u, batch, aux_all, st_hvx, NULL, 0u, sub_ticks
        );
        memcpy(out_hvx, g_prefill_l2, (size_t)batch * hs * 4u);

        err_stats_t e = cmp_f32(out_hmx, out_hvx, (size_t)batch * hs);
        int bad = (rc_hmx != 0 || rc_hvx != 0 || g_hmx.ok != 1u
                   || hmx_counts[0] != 10u || hmx_counts[1] != 0u
                   || e.cos_sim < 0.9999 || e.rel_l2 > 2.5e-2);
        printf("%s reg_h1_call%u: ok=%u hmx=(%llu,%llu) rel=%.2e cos=%.6f max=%.2e\n",
               bad ? "FAIL" : "PASS", call, g_hmx.ok,
               (unsigned long long)hmx_counts[0], (unsigned long long)hmx_counts[1],
               e.rel_l2, e.cos_sim, e.max_abs);
        if (bad) fails++;
    }

    free(slab);
    free(aux_all);
    free(st_hmx);
    free(st_hvx);
    free(h_in);
    free(out_hmx);
    free(out_hvx);
    return fails;
}

static int test_reg_h2(void) {
    uint64_t rng = 0x5555666677778888ULL;
    const uint32_t num_layers = 2u;
    const uint32_t hs = 512u, inter = 1024u;
    const uint32_t n_heads = 8u, n_kv = 4u, hd = 64u;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
    const uint32_t kv_cap = 64u, batch = 32u;

    uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 32u * 1024u * 1024u);
    size_t slab_off = 0u, state_off = 0u;
    qwen35_slab_desc_t sd;
    memset(&sd, 0, sizeof(sd));
    sd.num_layers = num_layers;
    sd.hidden_size = hs;
    sd.intermediate_size = inter;
    sd.num_heads = n_heads;
    sd.num_kv_heads = n_kv;
    sd.head_dim = hd;
    sd.rotary_dim = hd;
    sd.kv_capacity = kv_cap;
    sd.rms_norm_eps = 1e-5f;
    sd.attention_scale = 1.0f / sqrtf((float)hd);
    sd.flags = QWEN35_SLAB_FLAG_QK_NORM;

    static const uint32_t is_fitq[2][7] = {
        { 1u, 0u, 0u, 1u, 1u, 0u, 0u },
        { 0u, 1u, 0u, 0u, 0u, 1u, 1u },
    };

    float *norm_tmp = (float *)xalloc_aligned(128u, hs * 4u);
    for (uint32_t li = 0u; li < num_layers; li++) {
        qwen35_layer_desc_t *L = &sd.layers[li];
        L->layer_idx = li;
        L->is_full_attn = QWEN35_LAYER_FULL_ATTN;
        for (uint32_t i = 0u; i < hs; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->attn_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hs * 4u);
        for (uint32_t i = 0u; i < hs; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->post_attn_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hs * 4u);
        for (uint32_t i = 0u; i < hd; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->q_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hd * 4u);
        for (uint32_t i = 0u; i < hd; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
        L->k_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hd * 4u);

        uint32_t mr[7] = { q_dim, kv_dim, kv_dim, hs, inter, inter, hs };
        uint32_t mc[7] = { hs, hs, hs, q_dim, hs, hs, inter };
        uint32_t *qoffs[7] = {
            &L->q_qs_off, &L->k_qs_off, &L->v_qs_off, &L->o_qs_off,
            &L->ffn_gate_qs_off, &L->ffn_up_qs_off, &L->ffn_down_qs_off
        };
        uint32_t *soffs[7] = {
            &L->q_sc_off, &L->k_sc_off, &L->v_sc_off, &L->o_sc_off,
            &L->ffn_gate_sc_off, &L->ffn_up_sc_off, &L->ffn_down_sc_off
        };
        for (uint32_t s = 0u; s < 7u; s++) {
            if (is_fitq[li][s]) {
                L->fitq_mask |= 1u << s;
                size_t mb = 0u;
                uint8_t *m = build_fitq_matrix(6u, mr[s], mc[s], 256u, 1u, 0.0625f, 0.008f, &rng, &mb);
                *qoffs[s] = (uint32_t)append_blob(slab, &slab_off, m, mb);
                free(m);
            } else {
                fill_random_q4_soa(slab, &slab_off, mr[s], mc[s], qoffs[s], soffs[s], 0.005f, &rng);
            }
        }
        size_t kv_bytes = (size_t)n_kv * kv_cap * hd * 2u;
        L->kv_k_off = (uint32_t)state_off;
        state_off += align_up_sz(kv_bytes, 128u);
        L->kv_v_off = (uint32_t)state_off;
        state_off += align_up_sz(kv_bytes, 128u);
    }
    free(norm_tmp);

    float *aux_all = (float *)xalloc_aligned(128u, (size_t)batch * 128u * 4u);
    for (uint32_t t = 0u; t < batch; t++) {
        float *c = aux_all + (size_t)t * 128u;
        float *s = c + 64u;
        for (uint32_t j = 0u; j < hd / 2u; j++) {
            float ang = (float)t * powf(10000.0f, -2.0f * (float)j / (float)hd);
            c[j] = cosf(ang);
            s[j] = sinf(ang);
        }
    }
    float *h_in = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    for (size_t i = 0u; i < (size_t)batch * hs; i++) h_in[i] = rng_f32(&rng, 0.5f);
    uint8_t *st_hmx = (uint8_t *)xalloc_aligned(128u, state_off);
    uint8_t *st_hvx = (uint8_t *)xalloc_aligned(128u, state_off);
    float *out_hmx = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    float *out_hvx = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);

    uint64_t sub_ticks[3] = { 0u, 0u, 0u };
    uint64_t hmx_counts[2] = { 0u, 0u };
    uint64_t attn_sub[4] = { 0u, 0u, 0u, 0u };
    uint64_t dn_sub[4] = { 0u, 0u, 0u, 0u };

    g_hmx.ok = 1u;
    g_hmx.step = HMX_STEP_OK;
    g_hmx_act.packed_valid = 0u;
    memcpy(g_prefill_l2, h_in, (size_t)batch * hs * 4u);
    int rc_hmx = run_qwen35_slab_batch_hmx_body(
        slab, &sd, 0u, batch, aux_all, st_hmx, sub_ticks, hmx_counts, attn_sub, dn_sub
    );
    memcpy(out_hmx, g_prefill_l2, (size_t)batch * hs * 4u);

    g_hmx.ok = 0u;
    g_hmx.step = HMX_STEP_DISABLED;
    memcpy(g_prefill_l2, h_in, (size_t)batch * hs * 4u);
    int rc_hvx = run_qwen35_slab_batch_body(
        slab, &sd, 0u, batch, aux_all, st_hvx, NULL, 0u, sub_ticks
    );
    memcpy(out_hvx, g_prefill_l2, (size_t)batch * hs * 4u);

    err_stats_t e = cmp_f32(out_hmx, out_hvx, (size_t)batch * hs);
    int bad = (rc_hmx != 0 || rc_hvx != 0
               || hmx_counts[0] != 14u || hmx_counts[1] != 0u
               || e.cos_sim < 0.9999 || e.rel_l2 > 2.5e-2);
    printf("%s reg_h2_mixed_fitq_q4: rc=(%d,%d) hmx=(%llu,%llu) rel=%.2e cos=%.6f max=%.2e\n",
           bad ? "FAIL" : "PASS", rc_hmx, rc_hvx,
           (unsigned long long)hmx_counts[0], (unsigned long long)hmx_counts[1],
           e.rel_l2, e.cos_sim, e.max_abs);

    free(slab);
    free(aux_all);
    free(h_in);
    free(st_hmx);
    free(st_hvx);
    free(out_hmx);
    free(out_hvx);
    return bad ? 1 : 0;
}

static int test_reg_m2_m5_m6(void) {
    int fails = 0;
    uint64_t rng = 0x9999AAAABBBBCCCCULL;

    {
        uint32_t rows = 512u, cols = 4096u, batch = 32u;
        uint8_t *rec = build_fitq_matrix(6u, rows, cols, 2048u, 1u, 0.0625f, 0.02f, &rng, NULL);
        float *x_b = (float *)xalloc_aligned(128u, (size_t)batch * cols * 4u);
        float *y_got = (float *)xalloc_aligned(128u, (size_t)batch * rows * 4u);
        float *y_hvx = (float *)xalloc_aligned(128u, (size_t)batch * rows * 4u);
        for (size_t i = 0u; i < (size_t)batch * cols; i++) x_b[i] = rng_f32(&rng, 0.5f);
        dispatch_fitq_dense_gemm_hvx_b(rec, x_b, rows, cols, batch, y_hvx);

        uint32_t orig_vtcm = g_hmx.vtcm_bytes;
        uint64_t hmx_counts[2] = { 0u, 0u };
        g_hmx.vtcm_bytes = 400u * 1024u;
        g_hmx.ok = 1u;
        g_hmx.step = HMX_STEP_OK;
        g_hmx_act.packed_valid = 0u;
        qwen35_prefill_mat(MAT_DTYPE_FITQ, 0u, 0u, rec, NULL, NULL, x_b, rows, cols, batch, y_got, hmx_counts);
        err_stats_t e1 = cmp_f32(y_got, y_hvx, (size_t)batch * rows);
        int bad1 = (g_hmx.ok != 1u || hmx_counts[0] != 1u || hmx_counts[1] != 0u || e1.rel_l2 > 2.5e-2);
        printf("%s reg_m2_rot2048_tight_vtcm: ok=%u hmx=(%llu,%llu) rel=%.2e\n",
               bad1 ? "FAIL" : "PASS", g_hmx.ok,
               (unsigned long long)hmx_counts[0], (unsigned long long)hmx_counts[1], e1.rel_l2);
        if (bad1) fails++;

        hmx_counts[0] = 0u;
        hmx_counts[1] = 0u;
        g_hmx.vtcm_bytes = 200u * 1024u;
        g_hmx.ok = 1u;
        g_hmx.step = HMX_STEP_OK;
        g_hmx_act.packed_valid = 0u;
        qwen35_prefill_mat(MAT_DTYPE_FITQ, 0u, 0u, rec, NULL, NULL, x_b, rows, cols, batch, y_got, hmx_counts);
        err_stats_t e2 = cmp_f32(y_got, y_hvx, (size_t)batch * rows);
        int bad2 = (g_hmx.ok != 1u || hmx_counts[0] != 0u || hmx_counts[1] != 1u || e2.max_abs > 1e-6);
        printf("%s reg_m2_rot2048_soft_fallback: ok=%u hmx=(%llu,%llu) max=%.2e\n",
               bad2 ? "FAIL" : "PASS", g_hmx.ok,
               (unsigned long long)hmx_counts[0], (unsigned long long)hmx_counts[1], e2.max_abs);
        if (bad2) fails++;

        g_hmx.vtcm_bytes = orig_vtcm;
        free(rec); free(x_b); free(y_got); free(y_hvx);
    }

    {
        uint32_t rows = 512u, cols = 1024u, batch = 32u;
        static const float units[2] = { 1e-9f, 1e5f };
        static const float srows[2] = { 1e6f, 1e-7f };
        float *x_b = (float *)xalloc_aligned(128u, (size_t)batch * cols * 4u);
        float *y_got = (float *)xalloc_aligned(128u, (size_t)batch * rows * 4u);
        float *y_hvx = (float *)xalloc_aligned(128u, (size_t)batch * rows * 4u);
        for (size_t i = 0u; i < (size_t)batch * cols; i++) x_b[i] = rng_f32(&rng, 0.5f);
        for (int u = 0; u < 2; u++) {
            uint8_t *rec = build_fitq_matrix(6u, rows, cols, 256u, 1u, units[u], srows[u], &rng, NULL);
            dispatch_fitq_dense_gemm_hvx_b(rec, x_b, rows, cols, batch, y_hvx);
            uint64_t hmx_counts[2] = { 0u, 0u };
            g_hmx.ok = 1u;
            g_hmx.step = HMX_STEP_OK;
            g_hmx_act.packed_valid = 0u;
            qwen35_prefill_mat(MAT_DTYPE_FITQ, 0u, 0u, rec, NULL, NULL, x_b, rows, cols, batch, y_got, hmx_counts);
            err_stats_t e = cmp_f32(y_got, y_hvx, (size_t)batch * rows);
            int bad = (g_hmx.ok != 1u || hmx_counts[0] != 0u || hmx_counts[1] != 0u || e.max_abs > 1e-6);
            printf("%s reg_m6_unit_%d: ok=%u hmx=(%llu,%llu) max=%.2e\n",
                   bad ? "FAIL" : "PASS", u, g_hmx.ok,
                   (unsigned long long)hmx_counts[0], (unsigned long long)hmx_counts[1], e.max_abs);
            if (bad) fails++;
            free(rec);
        }
        free(x_b); free(y_got); free(y_hvx);
    }

    {
        uint32_t rows = 512u, cols = 1024u;
        uint8_t *rec = build_fitq_matrix(6u, rows, cols, 256u, 1u, 0.0625f, 0.05f, &rng, NULL);
        fitq_matrix_hdr_t *hdr = (fitq_matrix_hdr_t *)rec;
        hdr->flags = 0u;
        float *x = (float *)xalloc_aligned(128u, (size_t)cols * 4u);
        float *out = (float *)xalloc_aligned(128u, (size_t)rows * 4u);
        for (uint32_t i = 0u; i < rows; i++) out[i] = 123.0f;
        dispatch_fitq_dense_gemv_hvx(rec, x, rows, cols, out);
        int nz = 0;
        for (uint32_t i = 0u; i < rows; i++) if (out[i] != 0.0f) nz = 1;
        for (uint32_t i = 0u; i < rows; i++) out[i] = 456.0f;
        dispatch_fitq_dense_gemm_hvx_b(rec, x, rows, cols, 1u, out);
        for (uint32_t i = 0u; i < rows; i++) if (out[i] != 0.0f) nz = 1;

        float fw_buf[128];
        for (int i = 0; i < 128; i++) fw_buf[i] = (float)(i + 1);
        fitq_fwht_transform_f32(fw_buf, fw_buf, 100u, 64u, NULL, 0u, 0u);
        int sentinel_bad = 0;
        for (int i = 0; i < 128; i++) if (fw_buf[i] != (float)(i + 1)) sentinel_bad = 1;
        int bad = (nz || sentinel_bad);
        printf("%s reg_m5_invalid_hdr_and_fwht_guard: zero_fail=%d sentinel_bad=%d\n",
               bad ? "FAIL" : "PASS", nz, sentinel_bad);
        if (bad) fails++;
        free(rec); free(x); free(out);
    }

    return fails;
}

static int test_reg_h3_hs768(void) {
    uint64_t rng = 0x3333444455556666ULL;
    const uint32_t hs = 768u, inter = 1536u;
    const uint32_t n_heads = 12u, n_kv = 4u, hd = 64u;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
    const uint32_t kv_cap = 32u, batch = 4u;

    uint8_t *slab = (uint8_t *)xalloc_aligned(128u, 32u * 1024u * 1024u);
    size_t slab_off = 0u, state_off = 0u;
    qwen35_slab_desc_t sd;
    memset(&sd, 0, sizeof(sd));
    sd.num_layers = 1u;
    sd.hidden_size = hs;
    sd.intermediate_size = inter;
    sd.num_heads = n_heads;
    sd.num_kv_heads = n_kv;
    sd.head_dim = hd;
    sd.rotary_dim = hd;
    sd.kv_capacity = kv_cap;
    sd.rms_norm_eps = 1e-5f;
    sd.attention_scale = 1.0f / sqrtf((float)hd);
    sd.flags = QWEN35_SLAB_FLAG_QK_NORM;

    qwen35_layer_desc_t *L = &sd.layers[0];
    L->layer_idx = 0u;
    L->is_full_attn = QWEN35_LAYER_FULL_ATTN;
    L->fitq_mask = (1u << 0) | (1u << 3) | (1u << 4) | (1u << 6);

    float *norm_tmp = (float *)xalloc_aligned(128u, hs * 4u);
    for (uint32_t i = 0u; i < hs; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
    L->attn_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hs * 4u);
    for (uint32_t i = 0u; i < hs; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
    L->post_attn_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hs * 4u);
    for (uint32_t i = 0u; i < hd; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
    L->q_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hd * 4u);
    for (uint32_t i = 0u; i < hd; i++) norm_tmp[i] = 0.8f + 0.4f * ((float)(rng_next(&rng) & 255u) / 255.0f);
    L->k_norm_off = (uint32_t)append_blob(slab, &slab_off, norm_tmp, hd * 4u);
    free(norm_tmp);

    uint32_t mr[7] = { q_dim, kv_dim, kv_dim, hs, inter, inter, hs };
    uint32_t mc[7] = { hs, hs, hs, q_dim, hs, hs, inter };
    uint32_t *qoffs[7] = {
        &L->q_qs_off, &L->k_qs_off, &L->v_qs_off, &L->o_qs_off,
        &L->ffn_gate_qs_off, &L->ffn_up_qs_off, &L->ffn_down_qs_off
    };
    uint32_t *soffs[7] = {
        &L->q_sc_off, &L->k_sc_off, &L->v_sc_off, &L->o_sc_off,
        &L->ffn_gate_sc_off, &L->ffn_up_sc_off, &L->ffn_down_sc_off
    };
    for (uint32_t s = 0u; s < 7u; s++) {
        if ((L->fitq_mask & (1u << s)) != 0u) {
            size_t mb = 0u;
            uint8_t *m = build_fitq_matrix(6u, mr[s], mc[s], 256u, 1u, 0.0625f, 0.008f, &rng, &mb);
            *qoffs[s] = (uint32_t)append_blob(slab, &slab_off, m, mb);
            free(m);
        } else {
            fill_random_q4_soa(slab, &slab_off, mr[s], mc[s], qoffs[s], soffs[s], 0.005f, &rng);
        }
    }
    size_t kv_bytes = (size_t)n_kv * kv_cap * hd * 2u;
    L->kv_k_off = (uint32_t)state_off;
    state_off += align_up_sz(kv_bytes, 128u);
    L->kv_v_off = (uint32_t)state_off;
    state_off += align_up_sz(kv_bytes, 128u);

    float *aux_all = (float *)xalloc_aligned(128u, (size_t)batch * 128u * 4u);
    for (uint32_t t = 0u; t < batch; t++) {
        float *c = aux_all + (size_t)t * 128u;
        float *s = c + 64u;
        for (uint32_t j = 0u; j < hd / 2u; j++) {
            float ang = (float)t * powf(10000.0f, -2.0f * (float)j / (float)hd);
            c[j] = cosf(ang);
            s[j] = sinf(ang);
        }
    }
    float *h_in = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    for (size_t i = 0u; i < (size_t)batch * hs; i++) h_in[i] = rng_f32(&rng, 0.5f);
    uint8_t *st_b = (uint8_t *)xalloc_aligned(128u, state_off);
    uint8_t *st_1 = (uint8_t *)xalloc_aligned(128u, state_off);
    float *out_b = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    float *out_1 = (float *)xalloc_aligned(128u, (size_t)batch * hs * 4u);
    uint64_t sub_ticks[3] = { 0u, 0u, 0u };

    g_hmx.ok = 0u;
    g_hmx.step = HMX_STEP_DISABLED;
    memcpy(g_prefill_l2, h_in, (size_t)batch * hs * 4u);
    int rc_b = run_qwen35_slab_batch_body(slab, &sd, 0u, batch, aux_all, st_b, NULL, 0u, sub_ticks);
    memcpy(out_b, g_prefill_l2, (size_t)batch * hs * 4u);

    for (uint32_t t = 0u; t < batch; t++) {
        memcpy(g_l2_scratch, h_in + (size_t)t * hs, (size_t)hs * 4u);
        run_qwen35_slab_b1_body(slab, &sd, t, aux_all + (size_t)t * 128u, st_1, sub_ticks);
        memcpy(out_1 + (size_t)t * hs, g_l2_scratch, (size_t)hs * 4u);
    }

    err_stats_t e = cmp_f32(out_b, out_1, (size_t)batch * hs);
    err_stats_t e_tail = cmp_f32(out_b + 512u, out_1 + 512u, 256u);
    int bad = (rc_b != 0 || e.max_abs > 1e-4 || e_tail.max_abs > 1e-4);
    printf("%s reg_h3_hs768_mixed: rc=%d max=%.2e tail_max=%.2e\n",
           bad ? "FAIL" : "PASS", rc_b, e.max_abs, e_tail.max_abs);

    free(slab);
    free(aux_all);
    free(h_in);
    free(st_b);
    free(st_1);
    free(out_b);
    free(out_1);
    return bad ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--verify-slab") == 0) {
        if (argc != 9) {
            fprintf(stderr, "usage: %s --verify-slab <desc> <slab> <aux> <h_in> <out_hmx> <out_hvx> <out_b1>\n", argv[0]);
            return 2;
        }
        init_sim_dsp(4u);
        int rc = verify_slab_from_files(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7], argv[8]);
        free_sim_dsp();
        return rc;
    }
    int do_tile = 0, do_gqa = 0, do_reg = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--tile-gemm") == 0) do_tile = 1;
        else if (strcmp(argv[i], "--gqa-e2e") == 0) do_gqa = 1;
        else if (strcmp(argv[i], "--regressions") == 0) do_reg = 1;
    }
    if (!do_tile && !do_gqa && !do_reg) {
        do_tile = 1;
        do_gqa = 1;
        do_reg = 1;
    }

    init_sim_dsp(4u);
    int fails = 0;
    if (do_tile) fails += test_tile_gemm();
    if (do_gqa) fails += test_gqa_e2e();
    if (do_reg) {
        fails += test_reg_h1();
        fails += test_reg_h2();
        fails += test_reg_m2_m5_m6();
        fails += test_reg_h3_hs768();
    }
    free_sim_dsp();

    if (fails != 0) {
        fprintf(stderr, "TOTAL FAILS: %d\n", fails);
        return 1;
    }
    printf("ALL PASSED\n");
    return 0;
}
