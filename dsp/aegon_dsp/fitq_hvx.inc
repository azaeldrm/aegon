#define FITQ_EXPERT_MAGIC 0x46495451u
#define FITQ_MATRIX_MAGIC 0x4649544Du
#define FITQ_MATRIX_HEADER_WORDS 16u
#define FITQ_MATRIX_HEADER_BYTES 64u
#define FITQ_DENSE_MAX_DIM 16384u
#define FITQ_EXPERT_FLAG_HVX_INTERLEAVED 1u
#define FITQ_PLAIN8_CODE_ID 15u
#define FITQ_MAX_ROT 2048u
#define FITQ_HVX_TILE_GROUP 32u

#define FITQ_K0_0 ((int32_t)0xA4B0A0D3u)
#define FITQ_K0_1 ((int32_t)0x56A38BFBu)
#define FITQ_K0_2 ((int32_t)0x67BC822Du)
#define FITQ_K0_3 ((int32_t)0xED744423u)

#define FITQ_K1_0 ((int32_t)0xCA260199u)
#define FITQ_K1_1 ((int32_t)0xE0A3BAE7u)
#define FITQ_K1_2 ((int32_t)0x30541CA5u)
#define FITQ_K1_3 ((int32_t)0x6764AA37u)

typedef struct {
    uint32_t magic;
    uint32_t gu_code_id;
    uint32_t dn_code_id;
    uint32_t gu_rot_in;
    uint32_t gu_rot_out;
    uint32_t dn_rot_in;
    uint32_t dn_rot_out;
    uint32_t gu_unit_bits;
    uint32_t dn_unit_bits;
    uint32_t gu_streams_off_w;
    uint32_t gu_srow_off_w;
    uint32_t gu_out_signs_off_w;
    uint32_t dn_streams_off_w;
    uint32_t dn_srow_off_w;
    uint32_t dn_out_signs_off_w;
    uint32_t dn_in_signs_off_w;
    uint32_t gu_in_signs_off_w;
    uint32_t hs;
    uint32_t inter;
    uint32_t flags;
} fitq_expert_hdr_t;
_Static_assert(sizeof(fitq_expert_hdr_t) == 80u, "fitq_expert_hdr_t ABI size mismatch");

typedef struct {
    uint32_t magic;
    uint32_t code_id;
    uint32_t rows;
    uint32_t cols;
    uint32_t rot_in;
    uint32_t rot_out;
    uint32_t unit_bits;
    uint32_t flags;
    uint32_t streams_off_w;
    uint32_t srow_off_w;
    uint32_t in_signs_off_w;
    uint32_t out_signs_off_w;
    uint32_t reserved[4];
} fitq_matrix_hdr_t;
_Static_assert(sizeof(fitq_matrix_hdr_t) == 64u, "fitq_matrix_hdr_t ABI size mismatch");

static inline int fitq_dense_hdr_valid(
    const fitq_matrix_hdr_t *hdr, uint32_t rows, uint32_t cols
) {
    if (!hdr || hdr->magic != FITQ_MATRIX_MAGIC) return 0;
    if (hdr->rows != rows || hdr->cols != cols) return 0;
    if (rows == 0u || cols == 0u || rows > FITQ_DENSE_MAX_DIM || cols > FITQ_DENSE_MAX_DIM) return 0;
    if (hdr->code_id > FITQ_PLAIN8_CODE_ID) return 0;
    if (hdr->flags != FITQ_EXPERT_FLAG_HVX_INTERLEAVED) return 0;
    uint32_t rot_in = hdr->rot_in;
    uint32_t rot_out = hdr->rot_out;
    if (rot_in == 0u || rot_in > FITQ_MAX_ROT || (rot_in & (rot_in - 1u)) != 0u || (cols % rot_in) != 0u) return 0;
    if (rot_out == 0u || rot_out > FITQ_MAX_ROT || (rot_out & (rot_out - 1u)) != 0u || (rows % rot_out) != 0u) return 0;
    uint32_t exp_bits = hdr->unit_bits & 0x7f800000u;
    if ((hdr->unit_bits & 0x80000000u) != 0u || exp_bits == 0u || exp_bits == 0x7f800000u) return 0;
    if (hdr->streams_off_w < FITQ_MATRIX_HEADER_WORDS || hdr->srow_off_w < FITQ_MATRIX_HEADER_WORDS) return 0;
    if ((hdr->streams_off_w & 31u) != 0u || (hdr->srow_off_w & 31u) != 0u) return 0;
    if (rot_in > 1u && (hdr->in_signs_off_w < FITQ_MATRIX_HEADER_WORDS || (hdr->in_signs_off_w & 3u) != 0u)) return 0;
    if (rot_in <= 1u && hdr->in_signs_off_w != 0u) return 0;
    if (rot_out > 1u && (hdr->out_signs_off_w < FITQ_MATRIX_HEADER_WORDS || (hdr->out_signs_off_w & 3u) != 0u)) return 0;
    if (rot_out <= 1u && hdr->out_signs_off_w != 0u) return 0;
    if (hdr->code_id == FITQ_PLAIN8_CODE_ID) {
        if (hdr->unit_bits != 0x3f800000u) return 0;
    } else {
        if ((rows & 15u) != 0u || (cols & 15u) != 0u) return 0;
    }
    return 1;
}

typedef struct {
    uint8_t  family;
    uint8_t  vec_len;
    uint8_t  window_l;
    uint8_t  ks_c;
    uint8_t  f_bits;
    uint8_t  sc;
    uint8_t  delta;
    uint8_t  words_per_tile;
    float    centre;
} fitq_code_meta_t;

static const fitq_code_meta_t g_fitq_codes[15] = {
    { 0u, 16u, 32u,  8u, 0u, 1u, 0u,  4u,   1.5f },
    { 1u, 16u, 32u, 12u, 0u, 1u, 0u,  6u,   1.0f },
    { 2u,  8u, 32u,  8u, 0u, 1u, 0u,  8u,   7.5f },
    { 3u,  8u, 32u, 10u, 0u, 1u, 0u, 10u,  15.0f },
    { 3u,  8u, 32u, 12u, 0u, 1u, 0u, 12u,  15.0f },
    { 3u,  4u, 32u,  7u, 0u, 1u, 0u, 14u,  15.0f },
    { 4u,  4u, 32u,  8u, 0u, 1u, 0u, 16u,  22.5f },
    { 4u,  4u, 32u, 10u, 0u, 1u, 0u, 20u,  22.5f },
    { 3u,  4u, 32u,  8u, 1u, 1u, 8u, 24u,  19.0f },
    { 3u,  4u, 24u,  6u, 2u, 1u, 4u, 28u,  21.0f },
    { 4u,  4u, 32u,  8u, 2u, 1u, 4u, 32u,  28.5f },
    { 4u,  4u, 32u, 10u, 2u, 1u, 4u, 36u,  28.5f },
    { 4u,  4u, 32u,  8u, 3u, 4u, 7u, 40u, 114.5f },
    { 4u,  4u, 24u,  6u, 4u, 3u, 4u, 44u,  97.5f },
    { 5u,  4u, 32u,  8u, 4u, 3u, 4u, 48u, 120.0f },
};

static const uint32_t g_fitq_k0_u32[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};

static const uint32_t g_fitq_k1_u32[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

static __attribute__((always_inline)) inline float fitq_f32_from_bits(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static __attribute__((always_inline)) inline void fitq_load_k0(HVX_Vector k0[4]) {
    k0[0] = Q6_V_vsplat_R(FITQ_K0_0);
    k0[1] = Q6_V_vsplat_R(FITQ_K0_1);
    k0[2] = Q6_V_vsplat_R(FITQ_K0_2);
    k0[3] = Q6_V_vsplat_R(FITQ_K0_3);
}

static __attribute__((always_inline)) inline void fitq_load_k1(HVX_Vector k1[4]) {
    k1[0] = Q6_V_vsplat_R(FITQ_K1_0);
    k1[1] = Q6_V_vsplat_R(FITQ_K1_1);
    k1[2] = Q6_V_vsplat_R(FITQ_K1_2);
    k1[3] = Q6_V_vsplat_R(FITQ_K1_3);
}

static __attribute__((always_inline)) inline HVX_Vector fitq_win(
    HVX_Vector prev, HVX_Vector curr, int32_t sh
) {
    if (sh == 0) return curr;
    return Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 32 - sh), Q6_Vuw_vlsr_VuwR(curr, sh));
}

static __attribute__((always_inline)) inline HVX_Vector fitq_fold_q2(
    HVX_Vector x, HVX_Vector m0f
) {
    HVX_Vector lo = Q6_V_vand_VV(x, m0f);
    HVX_Vector hi = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(x, 4), m0f);
    return Q6_Vb_vadd_VbVb(lo, hi);
}

static __attribute__((always_inline)) inline HVX_Vector fitq_fold_q3(
    HVX_Vector a, HVX_Vector b, HVX_Vector m0f
) {
    HVX_Vector al = Q6_V_vand_VV(a, m0f);
    HVX_Vector ah = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 4), m0f);
    HVX_Vector bl = Q6_V_vand_VV(b, m0f);
    return Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(al, ah), bl);
}

static __attribute__((always_inline)) inline HVX_Vector fitq_fold_q4(
    HVX_Vector a, HVX_Vector b, HVX_Vector m0f
) {
    return Q6_Vb_vadd_VbVb(fitq_fold_q2(a, m0f), fitq_fold_q2(b, m0f));
}

static inline void fitq_l2fetch_bytes(const void *addr, uint32_t bytes) {
    const uint8_t *p = (const uint8_t *)addr;
    while (bytes > 0u) {
        uint32_t chunk = (bytes > 32640u) ? 32640u : bytes;
        l2fetch_1d(p, chunk);
        p += chunk;
        bytes -= chunk;
    }
}

#ifdef __hexagon__
#define FITQ_NO_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define FITQ_NO_UNROLL
#endif

static __attribute__((noinline)) void fitq_fq0p5_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m03 = Q6_V_vsplat_R(0x03030303);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 4u;
        const uint32_t *x = xw + (size_t)kb * 4u;
        int32_t xv0 = (int32_t)x[0], xv1 = (int32_t)x[1], xv2 = (int32_t)x[2], xv3 = (int32_t)x[3];
        HVX_Vector prev = w[3];
        FITQ_NO_UNROLL
        for (int g = 0; g < 4; g++) {
            HVX_Vector curr = w[g];
            HVX_Vector s0 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 8), Q6_Vuw_vlsr_VuwR(curr, 24));
            HVX_Vector s1 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 16), Q6_Vuw_vlsr_VuwR(curr, 16));
            HVX_Vector s2 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 24), Q6_Vuw_vlsr_VuwR(curr, 8));
            HVX_Vector s3 = curr;
            HVX_Vector p0 = Q6_Vw_vmpyieo_VhVh(s0, k0[0]);
            HVX_Vector p1 = Q6_Vw_vmpyieo_VhVh(s1, k0[1]);
            HVX_Vector p2 = Q6_Vw_vmpyieo_VhVh(s2, k0[2]);
            HVX_Vector p3 = Q6_Vw_vmpyieo_VhVh(s3, k0[3]);
            p0 = Q6_Vw_vmpyieacc_VwVwVuh(p0, s0, k0[0]);
            p1 = Q6_Vw_vmpyieacc_VwVwVuh(p1, s1, k0[1]);
            p2 = Q6_Vw_vmpyieacc_VwVwVuh(p2, s2, k0[2]);
            p3 = Q6_Vw_vmpyieacc_VwVwVuh(p3, s3, k0[3]);
            int r0 = 4 * g;
            HVX_Vector a0 = acc[r0 + 0];
            HVX_Vector a1 = acc[r0 + 1];
            HVX_Vector a2 = acc[r0 + 2];
            HVX_Vector a3 = acc[r0 + 3];
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(p0, m03), xv0);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 2), m03), xv1);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 4), m03), xv2);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 6), m03), xv3);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(p1, m03), xv0);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 2), m03), xv1);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 4), m03), xv2);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 6), m03), xv3);
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, Q6_V_vand_VV(p2, m03), xv0);
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 2), m03), xv1);
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 4), m03), xv2);
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 6), m03), xv3);
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, Q6_V_vand_VV(p3, m03), xv0);
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 2), m03), xv1);
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 4), m03), xv2);
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 6), m03), xv3);
            acc[r0 + 0] = a0;
            acc[r0 + 1] = a1;
            acc[r0 + 2] = a2;
            acc[r0 + 3] = a3;
            prev = curr;
        }
    }
}

static __attribute__((always_inline)) inline void fitq_fq0p75_step4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    const uint32_t * __restrict x,
    const HVX_Vector k0[4],
    HVX_Vector m55,
    HVX_Vector m03,
    HVX_Vector * __restrict acc,
    int r0
) {
    HVX_Vector p0 = Q6_Vw_vmpyieo_VhVh(s0, k0[0]);
    HVX_Vector p1 = Q6_Vw_vmpyieo_VhVh(s1, k0[1]);
    HVX_Vector p2 = Q6_Vw_vmpyieo_VhVh(s2, k0[2]);
    HVX_Vector p3 = Q6_Vw_vmpyieo_VhVh(s3, k0[3]);
    p0 = Q6_Vw_vmpyieacc_VwVwVuh(p0, s0, k0[0]);
    p1 = Q6_Vw_vmpyieacc_VwVwVuh(p1, s1, k0[1]);
    p2 = Q6_Vw_vmpyieacc_VwVwVuh(p2, s2, k0[2]);
    p3 = Q6_Vw_vmpyieacc_VwVwVuh(p3, s3, k0[3]);
    p0 = Q6_Vw_vsub_VwVw(p0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 1), m55));
    p1 = Q6_Vw_vsub_VwVw(p1, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 1), m55));
    p2 = Q6_Vw_vsub_VwVw(p2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 1), m55));
    p3 = Q6_Vw_vsub_VwVw(p3, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 1), m55));
    HVX_Vector a0 = acc[r0 + 0];
    HVX_Vector a1 = acc[r0 + 1];
    HVX_Vector a2 = acc[r0 + 2];
    HVX_Vector a3 = acc[r0 + 3];
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(p0, m03), (int32_t)x[0]);
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 2), m03), (int32_t)x[1]);
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 4), m03), (int32_t)x[2]);
    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 6), m03), (int32_t)x[3]);
    a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(p1, m03), (int32_t)x[0]);
    a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 2), m03), (int32_t)x[1]);
    a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 4), m03), (int32_t)x[2]);
    a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 6), m03), (int32_t)x[3]);
    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, Q6_V_vand_VV(p2, m03), (int32_t)x[0]);
    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 2), m03), (int32_t)x[1]);
    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 4), m03), (int32_t)x[2]);
    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 6), m03), (int32_t)x[3]);
    a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, Q6_V_vand_VV(p3, m03), (int32_t)x[0]);
    a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 2), m03), (int32_t)x[1]);
    a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 4), m03), (int32_t)x[2]);
    a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 6), m03), (int32_t)x[3]);
    acc[r0 + 0] = a0;
    acc[r0 + 1] = a1;
    acc[r0 + 2] = a2;
    acc[r0 + 3] = a3;
}

static __attribute__((noinline)) void fitq_fq0p75_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m55 = Q6_V_vsplat_R(0x55555555);
    HVX_Vector m03 = Q6_V_vsplat_R(0x03030303);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 6u;
        const uint32_t *x = xw + (size_t)kb * 4u;
        for (int h = 0; h < 2; h++) {
            const HVX_Vector *wh = w + h * 3;
            HVX_Vector wm1 = w[h == 0 ? 5 : 2];
            HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2];
            fitq_fq0p75_step4(
                fitq_win(wm1, w0, 20), fitq_win(wm1, w0, 8),
                fitq_win(w0, w1, 28), fitq_win(w0, w1, 16),
                x, k0, m55, m03, acc, h * 8
            );
            fitq_fq0p75_step4(
                fitq_win(w0, w1, 4), fitq_win(w1, w2, 24),
                fitq_win(w1, w2, 12), w2,
                x, k0, m55, m03, acc, h * 8 + 4
            );
        }
    }
}

static __attribute__((noinline)) void fitq_fq1_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 8u;
        const uint32_t *x = xw + (size_t)kb * 4u;
        int32_t xv0 = (int32_t)x[0], xv1 = (int32_t)x[1], xv2 = (int32_t)x[2], xv3 = (int32_t)x[3];
        HVX_Vector prev = w[7];
        FITQ_NO_UNROLL
        for (int g = 0; g < 8; g++) {
            HVX_Vector curr = w[g];
            HVX_Vector s0 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 8), Q6_Vuw_vlsr_VuwR(curr, 24));
            HVX_Vector s1 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 16), Q6_Vuw_vlsr_VuwR(curr, 16));
            HVX_Vector s2 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 24), Q6_Vuw_vlsr_VuwR(curr, 8));
            HVX_Vector s3 = curr;
            HVX_Vector p0 = Q6_Vw_vmpyieo_VhVh(s0, k0[0]);
            HVX_Vector p1 = Q6_Vw_vmpyieo_VhVh(s1, k0[1]);
            HVX_Vector p2 = Q6_Vw_vmpyieo_VhVh(s2, k0[2]);
            HVX_Vector p3 = Q6_Vw_vmpyieo_VhVh(s3, k0[3]);
            p0 = Q6_Vw_vmpyieacc_VwVwVuh(p0, s0, k0[0]);
            p1 = Q6_Vw_vmpyieacc_VwVwVuh(p1, s1, k0[1]);
            p2 = Q6_Vw_vmpyieacc_VwVwVuh(p2, s2, k0[2]);
            p3 = Q6_Vw_vmpyieacc_VwVwVuh(p3, s3, k0[3]);
            int r0 = 2 * g;
            int r1 = 2 * g + 1;
            HVX_Vector a0 = acc[r0];
            HVX_Vector a1 = acc[r1];
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(p0, m0f), xv0);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 4), m0f), xv1);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(p1, m0f), xv2);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 4), m0f), xv3);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(p2, m0f), xv0);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 4), m0f), xv1);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(p3, m0f), xv2);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 4), m0f), xv3);
            acc[r0] = a0;
            acc[r1] = a1;
            prev = curr;
        }
    }
}

static __attribute__((always_inline)) inline void fitq_fq1p25_step4(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    const uint32_t * __restrict x,
    const HVX_Vector k0[4],
    const HVX_Vector k1[4],
    HVX_Vector m0f,
    HVX_Vector * __restrict acc,
    int t0
) {
    HVX_Vector a0 = Q6_Vw_vmpyieo_VhVh(x0, k0[0]);
    HVX_Vector b0 = Q6_Vw_vmpyieo_VhVh(x0, k1[0]);
    HVX_Vector a1 = Q6_Vw_vmpyieo_VhVh(x1, k0[1]);
    HVX_Vector b1 = Q6_Vw_vmpyieo_VhVh(x1, k1[1]);
    a0 = Q6_Vw_vmpyieacc_VwVwVuh(a0, x0, k0[0]);
    b0 = Q6_Vw_vmpyieacc_VwVwVuh(b0, x0, k1[0]);
    a1 = Q6_Vw_vmpyieacc_VwVwVuh(a1, x1, k0[1]);
    b1 = Q6_Vw_vmpyieacc_VwVwVuh(b1, x1, k1[1]);
    int r0 = t0 >> 1;
    HVX_Vector ac0 = acc[r0];
    ac0 = Q6_Vw_vrmpyacc_VwVubRb(ac0, fitq_fold_q2(a0, m0f), (int32_t)x[0]);
    ac0 = Q6_Vw_vrmpyacc_VwVubRb(ac0, fitq_fold_q2(b0, m0f), (int32_t)x[1]);
    ac0 = Q6_Vw_vrmpyacc_VwVubRb(ac0, fitq_fold_q2(a1, m0f), (int32_t)x[2]);
    ac0 = Q6_Vw_vrmpyacc_VwVubRb(ac0, fitq_fold_q2(b1, m0f), (int32_t)x[3]);
    acc[r0] = ac0;
    HVX_Vector a2 = Q6_Vw_vmpyieo_VhVh(x2, k0[2]);
    HVX_Vector b2 = Q6_Vw_vmpyieo_VhVh(x2, k1[2]);
    HVX_Vector a3 = Q6_Vw_vmpyieo_VhVh(x3, k0[3]);
    HVX_Vector b3 = Q6_Vw_vmpyieo_VhVh(x3, k1[3]);
    a2 = Q6_Vw_vmpyieacc_VwVwVuh(a2, x2, k0[2]);
    b2 = Q6_Vw_vmpyieacc_VwVwVuh(b2, x2, k1[2]);
    a3 = Q6_Vw_vmpyieacc_VwVwVuh(a3, x3, k0[3]);
    b3 = Q6_Vw_vmpyieacc_VwVwVuh(b3, x3, k1[3]);
    HVX_Vector ac1 = acc[r0 + 1];
    ac1 = Q6_Vw_vrmpyacc_VwVubRb(ac1, fitq_fold_q2(a2, m0f), (int32_t)x[0]);
    ac1 = Q6_Vw_vrmpyacc_VwVubRb(ac1, fitq_fold_q2(b2, m0f), (int32_t)x[1]);
    ac1 = Q6_Vw_vrmpyacc_VwVubRb(ac1, fitq_fold_q2(a3, m0f), (int32_t)x[2]);
    ac1 = Q6_Vw_vrmpyacc_VwVubRb(ac1, fitq_fold_q2(b3, m0f), (int32_t)x[3]);
    acc[r0 + 1] = ac1;
}

static __attribute__((noinline)) void fitq_fq1p25_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 10u;
        const uint32_t *x = xw + (size_t)kb * 4u;
        for (int h = 0; h < 2; h++) {
            const HVX_Vector *wh = w + h * 5;
            const uint32_t *xh = x;
            HVX_Vector *ah = acc + h * 8;
            HVX_Vector wm1 = w[h == 0 ? 9 : 4];
            HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2], w3 = wh[3], w4 = wh[4];
            fitq_fq1p25_step4(
                fitq_win(wm1, w0, 22), fitq_win(wm1, w0, 12),
                fitq_win(wm1, w0, 2),  fitq_win(w0, w1, 24),
                xh, k0, k1, m0f, ah, 0
            );
            fitq_fq1p25_step4(
                fitq_win(w0, w1, 14), fitq_win(w0, w1, 4),
                fitq_win(w1, w2, 26), fitq_win(w1, w2, 16),
                xh, k0, k1, m0f, ah, 4
            );
            fitq_fq1p25_step4(
                fitq_win(w1, w2, 6),  fitq_win(w2, w3, 28),
                fitq_win(w2, w3, 18), fitq_win(w2, w3, 8),
                xh, k0, k1, m0f, ah, 8
            );
            fitq_fq1p25_step4(
                fitq_win(w3, w4, 30), fitq_win(w3, w4, 20),
                fitq_win(w3, w4, 10), w4,
                xh, k0, k1, m0f, ah, 12
            );
        }
    }
}

static __attribute__((noinline)) void fitq_fq1p5_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 12u;
        const uint32_t *x = xw + (size_t)kb * 4u;
        for (int h = 0; h < 4; h++) {
            const HVX_Vector *wh = w + h * 3;
            const uint32_t *xh = x;
            HVX_Vector *ah = acc + h * 4;
            HVX_Vector wm1 = w[h == 0 ? 11 : (h * 3 - 1)];
            HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2];
            fitq_fq1p25_step4(
                fitq_win(wm1, w0, 20), fitq_win(wm1, w0, 8),
                fitq_win(w0, w1, 28),  fitq_win(w0, w1, 16),
                xh, k0, k1, m0f, ah, 0
            );
            fitq_fq1p25_step4(
                fitq_win(w0, w1, 4),  fitq_win(w1, w2, 24),
                fitq_win(w1, w2, 12), w2,
                xh, k0, k1, m0f, ah, 4
            );
        }
    }
}

static __attribute__((always_inline)) inline void fitq_fq1p75_step4_defer(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    const uint32_t * __restrict x,
    const HVX_Vector k0[4],
    HVX_Vector m0f,
    HVX_Vector mf0,
    HVX_Vector * __restrict acc,
    int r
) {
    HVX_Vector a0 = Q6_Vw_vmpyieo_VhVh(x0, k0[0]);
    HVX_Vector a1 = Q6_Vw_vmpyieo_VhVh(x1, k0[1]);
    HVX_Vector a2 = Q6_Vw_vmpyieo_VhVh(x2, k0[2]);
    HVX_Vector a3 = Q6_Vw_vmpyieo_VhVh(x3, k0[3]);
    a0 = Q6_Vw_vmpyieacc_VwVwVuh(a0, x0, k0[0]);
    a1 = Q6_Vw_vmpyieacc_VwVwVuh(a1, x1, k0[1]);
    a2 = Q6_Vw_vmpyieacc_VwVwVuh(a2, x2, k0[2]);
    a3 = Q6_Vw_vmpyieacc_VwVwVuh(a3, x3, k0[3]);
    HVX_Vector alo = acc[r];
    HVX_Vector ahi = Q6_Vw_vrmpy_VubRb(Q6_V_vand_VV(a0, mf0), (int32_t)x[0]);
    alo = Q6_Vw_vrmpyacc_VwVubRb(alo, Q6_V_vand_VV(a0, m0f), (int32_t)x[0]);
    ahi = Q6_Vw_vrmpyacc_VwVubRb(ahi, Q6_V_vand_VV(a1, mf0), (int32_t)x[1]);
    alo = Q6_Vw_vrmpyacc_VwVubRb(alo, Q6_V_vand_VV(a1, m0f), (int32_t)x[1]);
    ahi = Q6_Vw_vrmpyacc_VwVubRb(ahi, Q6_V_vand_VV(a2, mf0), (int32_t)x[2]);
    alo = Q6_Vw_vrmpyacc_VwVubRb(alo, Q6_V_vand_VV(a2, m0f), (int32_t)x[2]);
    ahi = Q6_Vw_vrmpyacc_VwVubRb(ahi, Q6_V_vand_VV(a3, mf0), (int32_t)x[3]);
    alo = Q6_Vw_vrmpyacc_VwVubRb(alo, Q6_V_vand_VV(a3, m0f), (int32_t)x[3]);
    acc[r] = Q6_Vw_vadd_VwVw(alo, Q6_Vw_vasr_VwR(ahi, 4));
}

static __attribute__((noinline)) void fitq_fq1p75_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector mf0 = Q6_V_vsplat_R((int32_t)0xF0F0F0F0u);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 14u;
        const uint32_t *x = xw + (size_t)kb * 4u;
        for (int h = 0; h < 2; h++) {
            const HVX_Vector *wh = w + h * 7;
            const uint32_t *xh = x;
            HVX_Vector *ah = acc + h * 8;
            HVX_Vector p = w[h == 0 ? 13 : 6];
            HVX_Vector c = wh[0];
            fitq_fq1p75_step4_defer(fitq_win(p, c, 25), fitq_win(p, c, 18), fitq_win(p, c, 11), fitq_win(p, c, 4), xh, k0, m0f, mf0, ah, 0);
            p = c; c = wh[1];
            fitq_fq1p75_step4_defer(fitq_win(p, c, 29), fitq_win(p, c, 22), fitq_win(p, c, 15), fitq_win(p, c, 8), xh, k0, m0f, mf0, ah, 1);
            HVX_Vector n = wh[2];
            fitq_fq1p75_step4_defer(fitq_win(p, c, 1), fitq_win(c, n, 26), fitq_win(c, n, 19), fitq_win(c, n, 12), xh, k0, m0f, mf0, ah, 2);
            p = c; c = n; n = wh[3];
            fitq_fq1p75_step4_defer(fitq_win(p, c, 5), fitq_win(c, n, 30), fitq_win(c, n, 23), fitq_win(c, n, 16), xh, k0, m0f, mf0, ah, 3);
            p = c; c = n; n = wh[4];
            fitq_fq1p75_step4_defer(fitq_win(p, c, 9), fitq_win(p, c, 2), fitq_win(c, n, 27), fitq_win(c, n, 20), xh, k0, m0f, mf0, ah, 4);
            p = c; c = n; n = wh[5];
            fitq_fq1p75_step4_defer(fitq_win(p, c, 13), fitq_win(p, c, 6), fitq_win(c, n, 31), fitq_win(c, n, 24), xh, k0, m0f, mf0, ah, 5);
            p = c; c = n; n = wh[6];
            fitq_fq1p75_step4_defer(fitq_win(p, c, 17), fitq_win(p, c, 10), fitq_win(p, c, 3), fitq_win(c, n, 28), xh, k0, m0f, mf0, ah, 6);
            p = c; c = n;
            fitq_fq1p75_step4_defer(fitq_win(p, c, 21), fitq_win(p, c, 14), fitq_win(p, c, 7), c, xh, k0, m0f, mf0, ah, 7);
        }
    }
}

static __attribute__((noinline)) void fitq_fq2_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 16u;
        const uint32_t *x = xw + (size_t)kb * 4u;
        int32_t xv0 = (int32_t)x[0], xv1 = (int32_t)x[1], xv2 = (int32_t)x[2], xv3 = (int32_t)x[3];
        HVX_Vector prev = w[15];
        for (int r = 0; r < 16; r++) {
            HVX_Vector curr = w[r];
            HVX_Vector s0 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 8), Q6_Vuw_vlsr_VuwR(curr, 24));
            HVX_Vector s1 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 16), Q6_Vuw_vlsr_VuwR(curr, 16));
            HVX_Vector s2 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 24), Q6_Vuw_vlsr_VuwR(curr, 8));
            HVX_Vector s3 = curr;
            HVX_Vector pa0 = Q6_Vw_vmpyieo_VhVh(s0, k0[0]);
            HVX_Vector pb0 = Q6_Vw_vmpyieo_VhVh(s0, k1[0]);
            HVX_Vector pa1 = Q6_Vw_vmpyieo_VhVh(s1, k0[1]);
            HVX_Vector pb1 = Q6_Vw_vmpyieo_VhVh(s1, k1[1]);
            pa0 = Q6_Vw_vmpyieacc_VwVwVuh(pa0, s0, k0[0]);
            pb0 = Q6_Vw_vmpyieacc_VwVwVuh(pb0, s0, k1[0]);
            pa1 = Q6_Vw_vmpyieacc_VwVwVuh(pa1, s1, k0[1]);
            pb1 = Q6_Vw_vmpyieacc_VwVwVuh(pb1, s1, k1[1]);
            HVX_Vector a = acc[r];
            a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_fold_q3(pa0, pb0, m0f), xv0);
            a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_fold_q3(pa1, pb1, m0f), xv1);
            HVX_Vector pa2 = Q6_Vw_vmpyieo_VhVh(s2, k0[2]);
            HVX_Vector pb2 = Q6_Vw_vmpyieo_VhVh(s2, k1[2]);
            HVX_Vector pa3 = Q6_Vw_vmpyieo_VhVh(s3, k0[3]);
            HVX_Vector pb3 = Q6_Vw_vmpyieo_VhVh(s3, k1[3]);
            pa2 = Q6_Vw_vmpyieacc_VwVwVuh(pa2, s2, k0[2]);
            pb2 = Q6_Vw_vmpyieacc_VwVwVuh(pb2, s2, k1[2]);
            pa3 = Q6_Vw_vmpyieacc_VwVwVuh(pa3, s3, k0[3]);
            pb3 = Q6_Vw_vmpyieacc_VwVwVuh(pb3, s3, k1[3]);
            a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_fold_q3(pa2, pb2, m0f), xv2);
            a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_fold_q3(pa3, pb3, m0f), xv3);
            acc[r] = a;
            prev = curr;
        }
    }
}

static __attribute__((always_inline)) inline HVX_Vector fitq_hash_u32(
    HVX_Vector s, HVX_Vector k
) {
    return Q6_Vw_vmpyieacc_VwVwVuh(Q6_Vw_vmpyieo_VhVh(s, k), s, k);
}

static __attribute__((always_inline)) inline void fitq_q3_row4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    const uint32_t * __restrict x,
    const HVX_Vector k0[4],
    const HVX_Vector k1[4],
    HVX_Vector m0f,
    HVX_Vector * __restrict acc,
    int r
) {
    HVX_Vector a = acc[r];
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_fold_q3(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, k1[0]), m0f), (int32_t)x[0]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_fold_q3(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, k1[1]), m0f), (int32_t)x[1]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_fold_q3(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, k1[2]), m0f), (int32_t)x[2]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_fold_q3(fitq_hash_u32(s3, k0[3]), fitq_hash_u32(s3, k1[3]), m0f), (int32_t)x[3]);
    acc[r] = a;
}

static __attribute__((always_inline)) inline void fitq_q2_fine_row4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    HVX_Vector f0, HVX_Vector f1, HVX_Vector f2, HVX_Vector f3,
    const uint32_t * __restrict x,
    const HVX_Vector k0[4],
    HVX_Vector m0f,
    HVX_Vector * __restrict acc,
    int r
) {
    HVX_Vector a = acc[r];
    a = Q6_Vw_vrmpyacc_VwVubRb(a, Q6_Vb_vadd_VbVb(fitq_fold_q2(fitq_hash_u32(s0, k0[0]), m0f), f0), (int32_t)x[0]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, Q6_Vb_vadd_VbVb(fitq_fold_q2(fitq_hash_u32(s1, k0[1]), m0f), f1), (int32_t)x[1]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, Q6_Vb_vadd_VbVb(fitq_fold_q2(fitq_hash_u32(s2, k0[2]), m0f), f2), (int32_t)x[2]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, Q6_Vb_vadd_VbVb(fitq_fold_q2(fitq_hash_u32(s3, k0[3]), m0f), f3), (int32_t)x[3]);
    acc[r] = a;
}

static __attribute__((always_inline)) inline void fitq_q3_f2_row4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    HVX_Vector u,
    const uint32_t * __restrict x,
    const HVX_Vector k0[4],
    const HVX_Vector k1[4],
    HVX_Vector m0f,
    HVX_Vector m0c,
    HVX_Vector * __restrict acc,
    int r
) {
    HVX_Vector f0 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(u, 2), m0c);
    HVX_Vector f1 = Q6_V_vand_VV(u, m0c);
    HVX_Vector f2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 2), m0c);
    HVX_Vector f3 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 4), m0c);
    HVX_Vector a = acc[r];
    a = Q6_Vw_vrmpyacc_VwVubRb(a, Q6_Vb_vadd_VbVb(fitq_fold_q3(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, k1[0]), m0f), f0), (int32_t)x[0]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, Q6_Vb_vadd_VbVb(fitq_fold_q3(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, k1[1]), m0f), f1), (int32_t)x[1]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, Q6_Vb_vadd_VbVb(fitq_fold_q3(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, k1[2]), m0f), f2), (int32_t)x[2]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, Q6_Vb_vadd_VbVb(fitq_fold_q3(fitq_hash_u32(s3, k0[3]), fitq_hash_u32(s3, k1[3]), m0f), f3), (int32_t)x[3]);
    acc[r] = a;
}

static __attribute__((always_inline)) inline HVX_Vector fitq_combine_sc4_d7(
    HVX_Vector cw, HVX_Vector fw
) {
    HVX_Vector cw4 = Q6_Vw_vasl_VwR(cw, 2);
    HVX_Vector fw7 = Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(fw, 3), fw);
    return Q6_Vb_vadd_VbVb(cw4, fw7);
}

static __attribute__((always_inline)) inline HVX_Vector fitq_combine_sc3_d4(
    HVX_Vector cw, HVX_Vector fw
) {
    HVX_Vector cw3 = Q6_Vb_vadd_VbVb(Q6_Vb_vadd_VbVb(cw, cw), cw);
    HVX_Vector fw4 = Q6_Vw_vasl_VwR(fw, 2);
    return Q6_Vb_vadd_VbVb(cw3, fw4);
}

static __attribute__((noinline)) void fitq_fq2p5_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 20u;
        const uint32_t *x = xw + (size_t)kb * 4u;
        FITQ_NO_UNROLL
        for (int h = 0; h < 4; h++) {
            const HVX_Vector *wh = w + h * 5;
            HVX_Vector wm1 = w[h == 0 ? 19 : (h * 5 - 1)];
            HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2], w3 = wh[3], w4 = wh[4];
            int r0 = h * 4;
            fitq_q3_row4(fitq_win(wm1, w0, 22), fitq_win(wm1, w0, 12), fitq_win(wm1, w0, 2), fitq_win(w0, w1, 24), x, k0, k1, m0f, acc, r0 + 0);
            fitq_q3_row4(fitq_win(w0, w1, 14), fitq_win(w0, w1, 4), fitq_win(w1, w2, 26), fitq_win(w1, w2, 16), x, k0, k1, m0f, acc, r0 + 1);
            fitq_q3_row4(fitq_win(w1, w2, 6), fitq_win(w2, w3, 28), fitq_win(w2, w3, 18), fitq_win(w2, w3, 8), x, k0, k1, m0f, acc, r0 + 2);
            fitq_q3_row4(fitq_win(w3, w4, 30), fitq_win(w3, w4, 20), fitq_win(w3, w4, 10), w4, x, k0, k1, m0f, acc, r0 + 3);
        }
    }
}

static __attribute__((noinline)) void fitq_fq3_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m08 = Q6_V_vsplat_R(0x08080808);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 24u;
        const HVX_Vector *pw = w + 16;
        const uint32_t *x = xw + (size_t)kb * 4u;
        HVX_Vector prev = w[15];
        FITQ_NO_UNROLL
        for (int g = 0; g < 8; g++) {
            HVX_Vector u = pw[g];
            HVX_Vector c0 = w[2 * g + 0];
            fitq_q2_fine_row4(
                fitq_win(prev, c0, 24), fitq_win(prev, c0, 16), fitq_win(prev, c0, 8), c0,
                Q6_V_vand_VV(Q6_Vw_vasl_VwR(u, 3), m08),
                Q6_V_vand_VV(Q6_Vw_vasl_VwR(u, 2), m08),
                Q6_V_vand_VV(Q6_Vw_vasl_VwR(u, 1), m08),
                Q6_V_vand_VV(u, m08),
                x, k0, m0f, acc, 2 * g + 0
            );
            HVX_Vector c1 = w[2 * g + 1];
            fitq_q2_fine_row4(
                fitq_win(c0, c1, 24), fitq_win(c0, c1, 16), fitq_win(c0, c1, 8), c1,
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 1), m08),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 2), m08),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 3), m08),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 4), m08),
                x, k0, m0f, acc, 2 * g + 1
            );
            prev = c1;
        }
    }
}

static __attribute__((noinline)) void fitq_fq3p5_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m0c = Q6_V_vsplat_R(0x0C0C0C0C);
    HVX_Vector m24 = Q6_V_vsplat_R(0x00FFFFFF);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 28u;
        const HVX_Vector *pw = w + 12;
        const uint32_t *x = xw + (size_t)kb * 4u;
        FITQ_NO_UNROLL
        for (int h = 0; h < 4; h++) {
            const HVX_Vector *wh = w + h * 3;
            HVX_Vector wm1 = w[h == 0 ? 11 : (h * 3 - 1)];
            HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2];
            int r0 = h * 4;
            HVX_Vector u0 = pw[r0 + 0];
            fitq_q2_fine_row4(
                Q6_V_vand_VV(fitq_win(wm1, w0, 26), m24),
                Q6_V_vand_VV(fitq_win(wm1, w0, 20), m24),
                Q6_V_vand_VV(fitq_win(wm1, w0, 14), m24),
                Q6_V_vand_VV(fitq_win(wm1, w0, 8), m24),
                Q6_V_vand_VV(Q6_Vw_vasl_VwR(u0, 2), m0c),
                Q6_V_vand_VV(u0, m0c),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u0, 2), m0c),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u0, 4), m0c),
                x, k0, m0f, acc, r0 + 0
            );
            HVX_Vector u1 = pw[r0 + 1];
            fitq_q2_fine_row4(
                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 2), m24),
                Q6_V_vand_VV(fitq_win(w0, w1, 28), m24),
                Q6_V_vand_VV(fitq_win(w0, w1, 22), m24),
                Q6_V_vand_VV(fitq_win(w0, w1, 16), m24),
                Q6_V_vand_VV(Q6_Vw_vasl_VwR(u1, 2), m0c),
                Q6_V_vand_VV(u1, m0c),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u1, 2), m0c),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u1, 4), m0c),
                x, k0, m0f, acc, r0 + 1
            );
            HVX_Vector u2 = pw[r0 + 2];
            fitq_q2_fine_row4(
                Q6_V_vand_VV(fitq_win(w0, w1, 10), m24),
                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 4), m24),
                Q6_V_vand_VV(fitq_win(w1, w2, 30), m24),
                Q6_V_vand_VV(fitq_win(w1, w2, 24), m24),
                Q6_V_vand_VV(Q6_Vw_vasl_VwR(u2, 2), m0c),
                Q6_V_vand_VV(u2, m0c),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u2, 2), m0c),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u2, 4), m0c),
                x, k0, m0f, acc, r0 + 2
            );
            HVX_Vector u3 = pw[r0 + 3];
            fitq_q2_fine_row4(
                Q6_V_vand_VV(fitq_win(w1, w2, 18), m24),
                Q6_V_vand_VV(fitq_win(w1, w2, 12), m24),
                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 6), m24),
                Q6_V_vand_VV(w2, m24),
                Q6_V_vand_VV(Q6_Vw_vasl_VwR(u3, 2), m0c),
                Q6_V_vand_VV(u3, m0c),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u3, 2), m0c),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u3, 4), m0c),
                x, k0, m0f, acc, r0 + 3
            );
        }
    }
}

static __attribute__((noinline)) void fitq_fq4_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m0c = Q6_V_vsplat_R(0x0C0C0C0C);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 32u;
        const HVX_Vector *pw = w + 16;
        const uint32_t *x = xw + (size_t)kb * 4u;
        HVX_Vector prev = w[15];
        FITQ_NO_UNROLL
        for (int r = 0; r < 16; r++) {
            HVX_Vector curr = w[r];
            fitq_q3_f2_row4(
                fitq_win(prev, curr, 24), fitq_win(prev, curr, 16), fitq_win(prev, curr, 8), curr,
                pw[r], x, k0, k1, m0f, m0c, acc, r
            );
            prev = curr;
        }
    }
}

static __attribute__((noinline)) void fitq_fq4p5_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m0c = Q6_V_vsplat_R(0x0C0C0C0C);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 36u;
        const HVX_Vector *pw = w + 20;
        const uint32_t *x = xw + (size_t)kb * 4u;
        FITQ_NO_UNROLL
        for (int h = 0; h < 4; h++) {
            const HVX_Vector *wh = w + h * 5;
            HVX_Vector wm1 = w[h == 0 ? 19 : (h * 5 - 1)];
            HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2], w3 = wh[3], w4 = wh[4];
            int r0 = h * 4;
            fitq_q3_f2_row4(fitq_win(wm1, w0, 22), fitq_win(wm1, w0, 12), fitq_win(wm1, w0, 2), fitq_win(w0, w1, 24), pw[r0 + 0], x, k0, k1, m0f, m0c, acc, r0 + 0);
            fitq_q3_f2_row4(fitq_win(w0, w1, 14), fitq_win(w0, w1, 4), fitq_win(w1, w2, 26), fitq_win(w1, w2, 16), pw[r0 + 1], x, k0, k1, m0f, m0c, acc, r0 + 1);
            fitq_q3_f2_row4(fitq_win(w1, w2, 6), fitq_win(w2, w3, 28), fitq_win(w2, w3, 18), fitq_win(w2, w3, 8), pw[r0 + 2], x, k0, k1, m0f, m0c, acc, r0 + 2);
            fitq_q3_f2_row4(fitq_win(w3, w4, 30), fitq_win(w3, w4, 20), fitq_win(w3, w4, 10), w4, pw[r0 + 3], x, k0, k1, m0f, m0c, acc, r0 + 3);
        }
    }
}

static __attribute__((always_inline)) inline void fitq_q3_sc4_d7_row4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    HVX_Vector f0, HVX_Vector f1, HVX_Vector f2, HVX_Vector f3,
    const uint32_t * __restrict x,
    const HVX_Vector k0[4],
    const HVX_Vector k1[4],
    HVX_Vector m0f,
    HVX_Vector * __restrict acc,
    int r
) {
    HVX_Vector a = acc[r];
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, k1[0]), m0f), f0), (int32_t)x[0]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, k1[1]), m0f), f1), (int32_t)x[1]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, k1[2]), m0f), f2), (int32_t)x[2]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s3, k0[3]), fitq_hash_u32(s3, k1[3]), m0f), f3), (int32_t)x[3]);
    acc[r] = a;
}

static __attribute__((noinline)) void fitq_fq5_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m07 = Q6_V_vsplat_R(0x07070707);
    HVX_Vector m06 = Q6_V_vsplat_R(0x06060606);
    HVX_Vector m04 = Q6_V_vsplat_R(0x04040404);
    HVX_Vector m03 = Q6_V_vsplat_R(0x03030303);
    HVX_Vector m01 = Q6_V_vsplat_R(0x01010101);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 40u;
        const HVX_Vector *pw = w + 16;
        const uint32_t *x = xw + (size_t)kb * 4u;
        HVX_Vector prev = w[15];
        FITQ_NO_UNROLL
        for (int g = 0; g < 8; g++) {
            HVX_Vector u0 = pw[3 * g + 0];
            HVX_Vector u1 = pw[3 * g + 1];
            HVX_Vector u2 = pw[3 * g + 2];
            HVX_Vector c0 = w[2 * g + 0];
            fitq_q3_sc4_d7_row4(
                fitq_win(prev, c0, 24), fitq_win(prev, c0, 16), fitq_win(prev, c0, 8), c0,
                Q6_V_vand_VV(u0, m07),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u0, 3), m07),
                Q6_V_vand_VV(u1, m07),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u1, 3), m07),
                x, k0, k1, m0f, acc, 2 * g + 0
            );
            HVX_Vector c1 = w[2 * g + 1];
            HVX_Vector f6 = Q6_V_vor_VV(
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u0, 6), m03),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u1, 4), m04)
            );
            HVX_Vector f7 = Q6_V_vor_VV(
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u1, 7), m01),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u2, 5), m06)
            );
            fitq_q3_sc4_d7_row4(
                fitq_win(c0, c1, 24), fitq_win(c0, c1, 16), fitq_win(c0, c1, 8), c1,
                Q6_V_vand_VV(u2, m07),
                Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u2, 3), m07),
                f6, f7,
                x, k0, k1, m0f, acc, 2 * g + 1
            );
            prev = c1;
        }
    }
}

static __attribute__((always_inline)) inline void fitq_q3_sc3_d4_row4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    HVX_Vector u0, HVX_Vector u1,
    const uint32_t * __restrict x,
    const HVX_Vector k0[4],
    const HVX_Vector k1[4],
    HVX_Vector m0f,
    HVX_Vector * __restrict acc,
    int r
) {
    HVX_Vector a = acc[r];
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc3_d4(fitq_fold_q3(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, k1[0]), m0f), Q6_V_vand_VV(u0, m0f)), (int32_t)x[0]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc3_d4(fitq_fold_q3(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, k1[1]), m0f), Q6_Vub_vlsr_VubR(u0, 4)), (int32_t)x[1]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc3_d4(fitq_fold_q3(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, k1[2]), m0f), Q6_V_vand_VV(u1, m0f)), (int32_t)x[2]);
    a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc3_d4(fitq_fold_q3(fitq_hash_u32(s3, k0[3]), fitq_hash_u32(s3, k1[3]), m0f), Q6_Vub_vlsr_VubR(u1, 4)), (int32_t)x[3]);
    acc[r] = a;
}

static __attribute__((noinline)) void fitq_fq5p5_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m24 = Q6_V_vsplat_R(0x00FFFFFF);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 44u;
        const HVX_Vector *pw = w + 12;
        const uint32_t *x = xw + (size_t)kb * 4u;
        FITQ_NO_UNROLL
        for (int h = 0; h < 4; h++) {
            const HVX_Vector *wh = w + h * 3;
            HVX_Vector wm1 = w[h == 0 ? 11 : (h * 3 - 1)];
            HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2];
            int r0 = h * 4;
            fitq_q3_sc3_d4_row4(
                Q6_V_vand_VV(fitq_win(wm1, w0, 26), m24),
                Q6_V_vand_VV(fitq_win(wm1, w0, 20), m24),
                Q6_V_vand_VV(fitq_win(wm1, w0, 14), m24),
                Q6_V_vand_VV(fitq_win(wm1, w0, 8), m24),
                pw[2 * (r0 + 0) + 0], pw[2 * (r0 + 0) + 1],
                x, k0, k1, m0f, acc, r0 + 0
            );
            fitq_q3_sc3_d4_row4(
                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 2), m24),
                Q6_V_vand_VV(fitq_win(w0, w1, 28), m24),
                Q6_V_vand_VV(fitq_win(w0, w1, 22), m24),
                Q6_V_vand_VV(fitq_win(w0, w1, 16), m24),
                pw[2 * (r0 + 1) + 0], pw[2 * (r0 + 1) + 1],
                x, k0, k1, m0f, acc, r0 + 1
            );
            fitq_q3_sc3_d4_row4(
                Q6_V_vand_VV(fitq_win(w0, w1, 10), m24),
                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 4), m24),
                Q6_V_vand_VV(fitq_win(w1, w2, 30), m24),
                Q6_V_vand_VV(fitq_win(w1, w2, 24), m24),
                pw[2 * (r0 + 2) + 0], pw[2 * (r0 + 2) + 1],
                x, k0, k1, m0f, acc, r0 + 2
            );
            fitq_q3_sc3_d4_row4(
                Q6_V_vand_VV(fitq_win(w1, w2, 18), m24),
                Q6_V_vand_VV(fitq_win(w1, w2, 12), m24),
                Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 6), m24),
                Q6_V_vand_VV(w2, m24),
                pw[2 * (r0 + 3) + 0], pw[2 * (r0 + 3) + 1],
                x, k0, k1, m0f, acc, r0 + 3
            );
        }
    }
}

static __attribute__((noinline)) void fitq_fq6_dot_blk(
    const HVX_Vector * __restrict st,
    const uint32_t * __restrict xw,
    uint32_t n_kblk,
    HVX_Vector * __restrict acc
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    for (uint32_t kb = 0u; kb < n_kblk; kb++) {
        const HVX_Vector *w = st + (size_t)kb * 48u;
        const HVX_Vector *pw = w + 16;
        const uint32_t *x = xw + (size_t)kb * 4u;
        HVX_Vector prev = w[15];
        FITQ_NO_UNROLL
        for (int r = 0; r < 16; r++) {
            HVX_Vector curr = w[r];
            HVX_Vector u0 = pw[2 * r + 0];
            HVX_Vector u1 = pw[2 * r + 1];
            HVX_Vector s0 = fitq_win(prev, curr, 24);
            HVX_Vector s1 = fitq_win(prev, curr, 16);
            HVX_Vector s2 = fitq_win(prev, curr, 8);
            HVX_Vector s3 = curr;
            HVX_Vector a = acc[r];
            a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc3_d4(fitq_fold_q4(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, k1[0]), m0f), Q6_V_vand_VV(u0, m0f)), (int32_t)x[0]);
            a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc3_d4(fitq_fold_q4(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, k1[1]), m0f), Q6_Vub_vlsr_VubR(u0, 4)), (int32_t)x[1]);
            a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc3_d4(fitq_fold_q4(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, k1[2]), m0f), Q6_V_vand_VV(u1, m0f)), (int32_t)x[2]);
            a = Q6_Vw_vrmpyacc_VwVubRb(a, fitq_combine_sc3_d4(fitq_fold_q4(fitq_hash_u32(s3, k0[3]), fitq_hash_u32(s3, k1[3]), m0f), Q6_Vub_vlsr_VubR(u1, 4)), (int32_t)x[3]);
            acc[r] = a;
            prev = curr;
        }
    }
}

static __attribute__((always_inline)) inline void fitq_dispatch_dot_kt(
    uint32_t code_id,
    const HVX_Vector * __restrict bst,
    const uint32_t * __restrict bx,
    uint32_t n_kt,
    HVX_Vector * __restrict acc
) {
    switch (code_id) {
        case 0u:  fitq_fq0p5_dot_blk(bst, bx, n_kt, acc); break;
        case 1u:  fitq_fq0p75_dot_blk(bst, bx, n_kt, acc); break;
        case 2u:  fitq_fq1_dot_blk(bst, bx, n_kt, acc); break;
        case 3u:  fitq_fq1p25_dot_blk(bst, bx, n_kt, acc); break;
        case 4u:  fitq_fq1p5_dot_blk(bst, bx, n_kt, acc); break;
        case 5u:  fitq_fq1p75_dot_blk(bst, bx, n_kt, acc); break;
        case 6u:  fitq_fq2_dot_blk(bst, bx, n_kt, acc); break;
        case 7u:  fitq_fq2p5_dot_blk(bst, bx, n_kt, acc); break;
        case 8u:  fitq_fq3_dot_blk(bst, bx, n_kt, acc); break;
        case 9u:  fitq_fq3p5_dot_blk(bst, bx, n_kt, acc); break;
        case 10u: fitq_fq4_dot_blk(bst, bx, n_kt, acc); break;
        case 11u: fitq_fq4p5_dot_blk(bst, bx, n_kt, acc); break;
        case 12u: fitq_fq5_dot_blk(bst, bx, n_kt, acc); break;
        case 13u: fitq_fq5p5_dot_blk(bst, bx, n_kt, acc); break;
        default:  fitq_fq6_dot_blk(bst, bx, n_kt, acc); break;
    }
}

static __attribute__((always_inline)) inline void fitq_dispatch_dot_blk(
    uint32_t code_id,
    const HVX_Vector * __restrict bst,
    const uint32_t * __restrict bx,
    HVX_Vector * __restrict acc
) {
    fitq_dispatch_dot_kt(code_id, bst, bx, 8u, acc);
}

static __attribute__((noinline)) void fitq_dec_fq0p5_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m03 = Q6_V_vsplat_R(0x03030303);
    HVX_Vector prev = w[3];
    FITQ_NO_UNROLL
    for (int g = 0; g < 4; g++) {
        HVX_Vector curr = w[g];
        HVX_Vector s0 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 8), Q6_Vuw_vlsr_VuwR(curr, 24));
        HVX_Vector s1 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 16), Q6_Vuw_vlsr_VuwR(curr, 16));
        HVX_Vector s2 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 24), Q6_Vuw_vlsr_VuwR(curr, 8));
        HVX_Vector s3 = curr;
        HVX_Vector p0 = fitq_hash_u32(s0, k0[0]);
        HVX_Vector p1 = fitq_hash_u32(s1, k0[1]);
        HVX_Vector p2 = fitq_hash_u32(s2, k0[2]);
        HVX_Vector p3 = fitq_hash_u32(s3, k0[3]);
        HVX_Vector *qo = q_kt + (size_t)g * 16u;
        qo[0]  = Q6_V_vand_VV(p0, m03);
        qo[1]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 2), m03);
        qo[2]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 4), m03);
        qo[3]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 6), m03);
        qo[4]  = Q6_V_vand_VV(p1, m03);
        qo[5]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 2), m03);
        qo[6]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 4), m03);
        qo[7]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 6), m03);
        qo[8]  = Q6_V_vand_VV(p2, m03);
        qo[9]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 2), m03);
        qo[10] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 4), m03);
        qo[11] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 6), m03);
        qo[12] = Q6_V_vand_VV(p3, m03);
        qo[13] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 2), m03);
        qo[14] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 4), m03);
        qo[15] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 6), m03);
        prev = curr;
    }
}

static __attribute__((always_inline)) inline void fitq_dec_fq0p75_step4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    const HVX_Vector k0[4],
    HVX_Vector m55,
    HVX_Vector m03,
    HVX_Vector * __restrict q_kt,
    int r0
) {
    HVX_Vector p0 = fitq_hash_u32(s0, k0[0]);
    HVX_Vector p1 = fitq_hash_u32(s1, k0[1]);
    HVX_Vector p2 = fitq_hash_u32(s2, k0[2]);
    HVX_Vector p3 = fitq_hash_u32(s3, k0[3]);
    p0 = Q6_Vw_vsub_VwVw(p0, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 1), m55));
    p1 = Q6_Vw_vsub_VwVw(p1, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 1), m55));
    p2 = Q6_Vw_vsub_VwVw(p2, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 1), m55));
    p3 = Q6_Vw_vsub_VwVw(p3, Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 1), m55));
    HVX_Vector *qo = q_kt + (size_t)r0 * 4u;
    qo[0]  = Q6_V_vand_VV(p0, m03);
    qo[1]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 2), m03);
    qo[2]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 4), m03);
    qo[3]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 6), m03);
    qo[4]  = Q6_V_vand_VV(p1, m03);
    qo[5]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 2), m03);
    qo[6]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 4), m03);
    qo[7]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 6), m03);
    qo[8]  = Q6_V_vand_VV(p2, m03);
    qo[9]  = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 2), m03);
    qo[10] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 4), m03);
    qo[11] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 6), m03);
    qo[12] = Q6_V_vand_VV(p3, m03);
    qo[13] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 2), m03);
    qo[14] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 4), m03);
    qo[15] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 6), m03);
}

static __attribute__((noinline)) void fitq_dec_fq0p75_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m55 = Q6_V_vsplat_R(0x55555555);
    HVX_Vector m03 = Q6_V_vsplat_R(0x03030303);
    for (int h = 0; h < 2; h++) {
        const HVX_Vector *wh = w + h * 3;
        HVX_Vector wm1 = w[h == 0 ? 5 : 2];
        HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2];
        fitq_dec_fq0p75_step4(
            fitq_win(wm1, w0, 20), fitq_win(wm1, w0, 8),
            fitq_win(w0, w1, 28), fitq_win(w0, w1, 16),
            k0, m55, m03, q_kt, h * 8
        );
        fitq_dec_fq0p75_step4(
            fitq_win(w0, w1, 4), fitq_win(w1, w2, 24),
            fitq_win(w1, w2, 12), w2,
            k0, m55, m03, q_kt, h * 8 + 4
        );
    }
}

static __attribute__((noinline)) void fitq_dec_fq1_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector prev = w[7];
    FITQ_NO_UNROLL
    for (int g = 0; g < 8; g++) {
        HVX_Vector curr = w[g];
        HVX_Vector s0 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 8), Q6_Vuw_vlsr_VuwR(curr, 24));
        HVX_Vector s1 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 16), Q6_Vuw_vlsr_VuwR(curr, 16));
        HVX_Vector s2 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 24), Q6_Vuw_vlsr_VuwR(curr, 8));
        HVX_Vector s3 = curr;
        HVX_Vector p0 = fitq_hash_u32(s0, k0[0]);
        HVX_Vector p1 = fitq_hash_u32(s1, k0[1]);
        HVX_Vector p2 = fitq_hash_u32(s2, k0[2]);
        HVX_Vector p3 = fitq_hash_u32(s3, k0[3]);
        HVX_Vector *qo = q_kt + (size_t)g * 8u;
        qo[0] = Q6_V_vand_VV(p0, m0f);
        qo[1] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p0, 4), m0f);
        qo[2] = Q6_V_vand_VV(p1, m0f);
        qo[3] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p1, 4), m0f);
        qo[4] = Q6_V_vand_VV(p2, m0f);
        qo[5] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p2, 4), m0f);
        qo[6] = Q6_V_vand_VV(p3, m0f);
        qo[7] = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(p3, 4), m0f);
        prev = curr;
    }
}

static __attribute__((always_inline)) inline void fitq_dec_fq1p25_step4(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    const HVX_Vector k0[4],
    const HVX_Vector k1[4],
    HVX_Vector m0f,
    HVX_Vector * __restrict q_kt,
    int t0
) {
    HVX_Vector *qo = q_kt + (size_t)(t0 >> 1) * 4u;
    qo[0] = fitq_fold_q2(fitq_hash_u32(x0, k0[0]), m0f);
    qo[1] = fitq_fold_q2(fitq_hash_u32(x0, k1[0]), m0f);
    qo[2] = fitq_fold_q2(fitq_hash_u32(x1, k0[1]), m0f);
    qo[3] = fitq_fold_q2(fitq_hash_u32(x1, k1[1]), m0f);
    qo[4] = fitq_fold_q2(fitq_hash_u32(x2, k0[2]), m0f);
    qo[5] = fitq_fold_q2(fitq_hash_u32(x2, k1[2]), m0f);
    qo[6] = fitq_fold_q2(fitq_hash_u32(x3, k0[3]), m0f);
    qo[7] = fitq_fold_q2(fitq_hash_u32(x3, k1[3]), m0f);
}

static __attribute__((noinline)) void fitq_dec_fq1p25_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    FITQ_NO_UNROLL
    for (int h = 0; h < 2; h++) {
        const HVX_Vector *wh = w + h * 5;
        HVX_Vector *qh = q_kt + h * 32;
        HVX_Vector wm1 = w[h == 0 ? 9 : 4];
        HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2], w3 = wh[3], w4 = wh[4];
        fitq_dec_fq1p25_step4(
            fitq_win(wm1, w0, 22), fitq_win(wm1, w0, 12),
            fitq_win(wm1, w0, 2),  fitq_win(w0, w1, 24),
            k0, k1, m0f, qh, 0
        );
        fitq_dec_fq1p25_step4(
            fitq_win(w0, w1, 14), fitq_win(w0, w1, 4),
            fitq_win(w1, w2, 26), fitq_win(w1, w2, 16),
            k0, k1, m0f, qh, 4
        );
        fitq_dec_fq1p25_step4(
            fitq_win(w1, w2, 6),  fitq_win(w2, w3, 28),
            fitq_win(w2, w3, 18), fitq_win(w2, w3, 8),
            k0, k1, m0f, qh, 8
        );
        fitq_dec_fq1p25_step4(
            fitq_win(w3, w4, 30), fitq_win(w3, w4, 20),
            fitq_win(w3, w4, 10), w4,
            k0, k1, m0f, qh, 12
        );
    }
}

static __attribute__((noinline)) void fitq_dec_fq1p5_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    FITQ_NO_UNROLL
    for (int h = 0; h < 4; h++) {
        const HVX_Vector *wh = w + h * 3;
        HVX_Vector *qh = q_kt + h * 16;
        HVX_Vector wm1 = w[h == 0 ? 11 : (h * 3 - 1)];
        HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2];
        fitq_dec_fq1p25_step4(
            fitq_win(wm1, w0, 20), fitq_win(wm1, w0, 8),
            fitq_win(w0, w1, 28),  fitq_win(w0, w1, 16),
            k0, k1, m0f, qh, 0
        );
        fitq_dec_fq1p25_step4(
            fitq_win(w0, w1, 4),  fitq_win(w1, w2, 24),
            fitq_win(w1, w2, 12), w2,
            k0, k1, m0f, qh, 4
        );
    }
}

static __attribute__((always_inline)) inline void fitq_dec_fq1p75_step4(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    const HVX_Vector k0[4],
    HVX_Vector m0f,
    HVX_Vector * __restrict q_kt,
    int r
) {
    HVX_Vector *qo = q_kt + (size_t)r * 4u;
    qo[0] = fitq_fold_q2(fitq_hash_u32(x0, k0[0]), m0f);
    qo[1] = fitq_fold_q2(fitq_hash_u32(x1, k0[1]), m0f);
    qo[2] = fitq_fold_q2(fitq_hash_u32(x2, k0[2]), m0f);
    qo[3] = fitq_fold_q2(fitq_hash_u32(x3, k0[3]), m0f);
}

static __attribute__((noinline)) void fitq_dec_fq1p75_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    FITQ_NO_UNROLL
    for (int h = 0; h < 2; h++) {
        const HVX_Vector *wh = w + h * 7;
        HVX_Vector *qh = q_kt + h * 32;
        HVX_Vector p = w[h == 0 ? 13 : 6];
        HVX_Vector c = wh[0];
        fitq_dec_fq1p75_step4(fitq_win(p, c, 25), fitq_win(p, c, 18), fitq_win(p, c, 11), fitq_win(p, c, 4), k0, m0f, qh, 0);
        p = c; c = wh[1];
        fitq_dec_fq1p75_step4(fitq_win(p, c, 29), fitq_win(p, c, 22), fitq_win(p, c, 15), fitq_win(p, c, 8), k0, m0f, qh, 1);
        HVX_Vector n = wh[2];
        fitq_dec_fq1p75_step4(fitq_win(p, c, 1), fitq_win(c, n, 26), fitq_win(c, n, 19), fitq_win(c, n, 12), k0, m0f, qh, 2);
        p = c; c = n; n = wh[3];
        fitq_dec_fq1p75_step4(fitq_win(p, c, 5), fitq_win(c, n, 30), fitq_win(c, n, 23), fitq_win(c, n, 16), k0, m0f, qh, 3);
        p = c; c = n; n = wh[4];
        fitq_dec_fq1p75_step4(fitq_win(p, c, 9), fitq_win(p, c, 2), fitq_win(c, n, 27), fitq_win(c, n, 20), k0, m0f, qh, 4);
        p = c; c = n; n = wh[5];
        fitq_dec_fq1p75_step4(fitq_win(p, c, 13), fitq_win(p, c, 6), fitq_win(c, n, 31), fitq_win(c, n, 24), k0, m0f, qh, 5);
        p = c; c = n; n = wh[6];
        fitq_dec_fq1p75_step4(fitq_win(p, c, 17), fitq_win(p, c, 10), fitq_win(p, c, 3), fitq_win(c, n, 28), k0, m0f, qh, 6);
        p = c; c = n;
        fitq_dec_fq1p75_step4(fitq_win(p, c, 21), fitq_win(p, c, 14), fitq_win(p, c, 7), c, k0, m0f, qh, 7);
    }
}

static __attribute__((always_inline)) inline void fitq_dec_q3_row4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    const HVX_Vector k0[4],
    const HVX_Vector k1[4],
    HVX_Vector m0f,
    HVX_Vector * __restrict q_kt,
    int r
) {
    HVX_Vector *qo = q_kt + (size_t)r * 4u;
    qo[0] = fitq_fold_q3(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, k1[0]), m0f);
    qo[1] = fitq_fold_q3(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, k1[1]), m0f);
    qo[2] = fitq_fold_q3(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, k1[2]), m0f);
    qo[3] = fitq_fold_q3(fitq_hash_u32(s3, k0[3]), fitq_hash_u32(s3, k1[3]), m0f);
}

static __attribute__((noinline)) void fitq_dec_fq2_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector prev = w[15];
    FITQ_NO_UNROLL
    for (int r = 0; r < 16; r++) {
        HVX_Vector curr = w[r];
        fitq_dec_q3_row4(
            Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 8), Q6_Vuw_vlsr_VuwR(curr, 24)),
            Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 16), Q6_Vuw_vlsr_VuwR(curr, 16)),
            Q6_V_vor_VV(Q6_Vw_vasl_VwR(prev, 24), Q6_Vuw_vlsr_VuwR(curr, 8)),
            curr, k0, k1, m0f, q_kt, r
        );
        prev = curr;
    }
}

static __attribute__((noinline)) void fitq_dec_fq2p5_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const int32_t k1s[4] = { FITQ_K1_0, FITQ_K1_1, FITQ_K1_2, FITQ_K1_3 };
    FITQ_NO_UNROLL
    for (int h = 0; h < 4; h++) {
        const HVX_Vector *wh = w + h * 5;
        HVX_Vector wm1 = w[h == 0 ? 19 : (h * 5 - 1)];
        HVX_Vector w0 = wh[0];
        HVX_Vector w1 = wh[1];
        int r0 = h * 4;
        HVX_Vector *qo = q_kt + (size_t)r0 * 4u;
        qo[0] = fitq_fold_q3(fitq_hash_u32(fitq_win(wm1, w0, 22), k0[0]), fitq_hash_u32(fitq_win(wm1, w0, 22), Q6_V_vsplat_R(k1s[0])), m0f);
        qo[1] = fitq_fold_q3(fitq_hash_u32(fitq_win(wm1, w0, 12), k0[1]), fitq_hash_u32(fitq_win(wm1, w0, 12), Q6_V_vsplat_R(k1s[1])), m0f);
        qo[2] = fitq_fold_q3(fitq_hash_u32(fitq_win(wm1, w0, 2), k0[2]),  fitq_hash_u32(fitq_win(wm1, w0, 2),  Q6_V_vsplat_R(k1s[2])), m0f);
        qo[3] = fitq_fold_q3(fitq_hash_u32(fitq_win(w0, w1, 24), k0[3]),  fitq_hash_u32(fitq_win(w0, w1, 24), Q6_V_vsplat_R(k1s[3])), m0f);
        HVX_Vector w2 = wh[2];
        qo = q_kt + (size_t)(r0 + 1) * 4u;
        qo[0] = fitq_fold_q3(fitq_hash_u32(fitq_win(w0, w1, 14), k0[0]),  fitq_hash_u32(fitq_win(w0, w1, 14), Q6_V_vsplat_R(k1s[0])), m0f);
        qo[1] = fitq_fold_q3(fitq_hash_u32(fitq_win(w0, w1, 4), k0[1]),   fitq_hash_u32(fitq_win(w0, w1, 4),  Q6_V_vsplat_R(k1s[1])), m0f);
        qo[2] = fitq_fold_q3(fitq_hash_u32(fitq_win(w1, w2, 26), k0[2]),  fitq_hash_u32(fitq_win(w1, w2, 26), Q6_V_vsplat_R(k1s[2])), m0f);
        qo[3] = fitq_fold_q3(fitq_hash_u32(fitq_win(w1, w2, 16), k0[3]),  fitq_hash_u32(fitq_win(w1, w2, 16), Q6_V_vsplat_R(k1s[3])), m0f);
        HVX_Vector w3 = wh[3];
        qo = q_kt + (size_t)(r0 + 2) * 4u;
        qo[0] = fitq_fold_q3(fitq_hash_u32(fitq_win(w1, w2, 6), k0[0]),   fitq_hash_u32(fitq_win(w1, w2, 6),  Q6_V_vsplat_R(k1s[0])), m0f);
        qo[1] = fitq_fold_q3(fitq_hash_u32(fitq_win(w2, w3, 28), k0[1]),  fitq_hash_u32(fitq_win(w2, w3, 28), Q6_V_vsplat_R(k1s[1])), m0f);
        qo[2] = fitq_fold_q3(fitq_hash_u32(fitq_win(w2, w3, 18), k0[2]),  fitq_hash_u32(fitq_win(w2, w3, 18), Q6_V_vsplat_R(k1s[2])), m0f);
        qo[3] = fitq_fold_q3(fitq_hash_u32(fitq_win(w2, w3, 8), k0[3]),   fitq_hash_u32(fitq_win(w2, w3, 8),  Q6_V_vsplat_R(k1s[3])), m0f);
        HVX_Vector w4 = wh[4];
        qo = q_kt + (size_t)(r0 + 3) * 4u;
        qo[0] = fitq_fold_q3(fitq_hash_u32(fitq_win(w3, w4, 30), k0[0]),  fitq_hash_u32(fitq_win(w3, w4, 30), Q6_V_vsplat_R(k1s[0])), m0f);
        qo[1] = fitq_fold_q3(fitq_hash_u32(fitq_win(w3, w4, 20), k0[1]),  fitq_hash_u32(fitq_win(w3, w4, 20), Q6_V_vsplat_R(k1s[1])), m0f);
        qo[2] = fitq_fold_q3(fitq_hash_u32(fitq_win(w3, w4, 10), k0[2]),  fitq_hash_u32(fitq_win(w3, w4, 10), Q6_V_vsplat_R(k1s[2])), m0f);
        qo[3] = fitq_fold_q3(fitq_hash_u32(w4, k0[3]),                    fitq_hash_u32(w4,                   Q6_V_vsplat_R(k1s[3])), m0f);
    }
}

static __attribute__((always_inline)) inline void fitq_dec_q2_fine_row4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    HVX_Vector f0, HVX_Vector f1, HVX_Vector f2, HVX_Vector f3,
    const HVX_Vector k0[4],
    HVX_Vector m0f,
    HVX_Vector * __restrict q_kt,
    int r
) {
    HVX_Vector *qo = q_kt + (size_t)r * 4u;
    qo[0] = Q6_Vb_vadd_VbVb(fitq_fold_q2(fitq_hash_u32(s0, k0[0]), m0f), f0);
    qo[1] = Q6_Vb_vadd_VbVb(fitq_fold_q2(fitq_hash_u32(s1, k0[1]), m0f), f1);
    qo[2] = Q6_Vb_vadd_VbVb(fitq_fold_q2(fitq_hash_u32(s2, k0[2]), m0f), f2);
    qo[3] = Q6_Vb_vadd_VbVb(fitq_fold_q2(fitq_hash_u32(s3, k0[3]), m0f), f3);
}

static __attribute__((noinline)) void fitq_dec_fq3_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m08 = Q6_V_vsplat_R(0x08080808);
    const HVX_Vector *pw = w + 16;
    HVX_Vector prev = w[15];
    FITQ_NO_UNROLL
    for (int g = 0; g < 8; g++) {
        HVX_Vector u = pw[g];
        HVX_Vector c0 = w[2 * g + 0];
        fitq_dec_q2_fine_row4(
            fitq_win(prev, c0, 24), fitq_win(prev, c0, 16), fitq_win(prev, c0, 8), c0,
            Q6_V_vand_VV(Q6_Vw_vasl_VwR(u, 3), m08),
            Q6_V_vand_VV(Q6_Vw_vasl_VwR(u, 2), m08),
            Q6_V_vand_VV(Q6_Vw_vasl_VwR(u, 1), m08),
            Q6_V_vand_VV(u, m08),
            k0, m0f, q_kt, 2 * g + 0
        );
        HVX_Vector c1 = w[2 * g + 1];
        fitq_dec_q2_fine_row4(
            fitq_win(c0, c1, 24), fitq_win(c0, c1, 16), fitq_win(c0, c1, 8), c1,
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 1), m08),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 2), m08),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 3), m08),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 4), m08),
            k0, m0f, q_kt, 2 * g + 1
        );
        prev = c1;
    }
}

static __attribute__((noinline)) void fitq_dec_fq3p5_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m0c = Q6_V_vsplat_R(0x0C0C0C0C);
    HVX_Vector m24 = Q6_V_vsplat_R(0x00FFFFFF);
    const HVX_Vector *pw = w + 12;
    FITQ_NO_UNROLL
    for (int h = 0; h < 4; h++) {
        const HVX_Vector *wh = w + h * 3;
        HVX_Vector wm1 = w[h == 0 ? 11 : (h * 3 - 1)];
        HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2];
        int r0 = h * 4;
        HVX_Vector u0 = pw[r0 + 0];
        fitq_dec_q2_fine_row4(
            Q6_V_vand_VV(fitq_win(wm1, w0, 26), m24),
            Q6_V_vand_VV(fitq_win(wm1, w0, 20), m24),
            Q6_V_vand_VV(fitq_win(wm1, w0, 14), m24),
            Q6_V_vand_VV(fitq_win(wm1, w0, 8), m24),
            Q6_V_vand_VV(Q6_Vw_vasl_VwR(u0, 2), m0c),
            Q6_V_vand_VV(u0, m0c),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u0, 2), m0c),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u0, 4), m0c),
            k0, m0f, q_kt, r0 + 0
        );
        HVX_Vector u1 = pw[r0 + 1];
        fitq_dec_q2_fine_row4(
            Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 2), m24),
            Q6_V_vand_VV(fitq_win(w0, w1, 28), m24),
            Q6_V_vand_VV(fitq_win(w0, w1, 22), m24),
            Q6_V_vand_VV(fitq_win(w0, w1, 16), m24),
            Q6_V_vand_VV(Q6_Vw_vasl_VwR(u1, 2), m0c),
            Q6_V_vand_VV(u1, m0c),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u1, 2), m0c),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u1, 4), m0c),
            k0, m0f, q_kt, r0 + 1
        );
        HVX_Vector u2 = pw[r0 + 2];
        fitq_dec_q2_fine_row4(
            Q6_V_vand_VV(fitq_win(w0, w1, 10), m24),
            Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 4), m24),
            Q6_V_vand_VV(fitq_win(w1, w2, 30), m24),
            Q6_V_vand_VV(fitq_win(w1, w2, 24), m24),
            Q6_V_vand_VV(Q6_Vw_vasl_VwR(u2, 2), m0c),
            Q6_V_vand_VV(u2, m0c),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u2, 2), m0c),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u2, 4), m0c),
            k0, m0f, q_kt, r0 + 2
        );
        HVX_Vector u3 = pw[r0 + 3];
        fitq_dec_q2_fine_row4(
            Q6_V_vand_VV(fitq_win(w1, w2, 18), m24),
            Q6_V_vand_VV(fitq_win(w1, w2, 12), m24),
            Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 6), m24),
            Q6_V_vand_VV(w2, m24),
            Q6_V_vand_VV(Q6_Vw_vasl_VwR(u3, 2), m0c),
            Q6_V_vand_VV(u3, m0c),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u3, 2), m0c),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u3, 4), m0c),
            k0, m0f, q_kt, r0 + 3
        );
    }
}

static __attribute__((always_inline)) inline void fitq_dec_q3_f2_row4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    HVX_Vector u,
    const HVX_Vector k0[4],
    const HVX_Vector k1[4],
    HVX_Vector m0f,
    HVX_Vector m0c,
    HVX_Vector * __restrict q_kt,
    int r
) {
    HVX_Vector *qo = q_kt + (size_t)r * 4u;
    qo[0] = Q6_Vb_vadd_VbVb(fitq_fold_q3(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, k1[0]), m0f), Q6_V_vand_VV(Q6_Vw_vasl_VwR(u, 2), m0c));
    qo[1] = Q6_Vb_vadd_VbVb(fitq_fold_q3(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, k1[1]), m0f), Q6_V_vand_VV(u, m0c));
    qo[2] = Q6_Vb_vadd_VbVb(fitq_fold_q3(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, k1[2]), m0f), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 2), m0c));
    qo[3] = Q6_Vb_vadd_VbVb(fitq_fold_q3(fitq_hash_u32(s3, k0[3]), fitq_hash_u32(s3, k1[3]), m0f), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u, 4), m0c));
}

static __attribute__((noinline)) void fitq_dec_fq4_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m0c = Q6_V_vsplat_R(0x0C0C0C0C);
    const HVX_Vector *pw = w + 16;
    HVX_Vector prev = w[15];
    FITQ_NO_UNROLL
    for (int r = 0; r < 16; r++) {
        HVX_Vector curr = w[r];
        fitq_dec_q3_f2_row4(
            fitq_win(prev, curr, 24), fitq_win(prev, curr, 16), fitq_win(prev, curr, 8), curr,
            pw[r], k0, k1, m0f, m0c, q_kt, r
        );
        prev = curr;
    }
}

static __attribute__((noinline)) void fitq_dec_fq4p5_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m0c = Q6_V_vsplat_R(0x0C0C0C0C);
    const HVX_Vector *pw = w + 20;
    FITQ_NO_UNROLL
    for (int h = 0; h < 4; h++) {
        const HVX_Vector *wh = w + h * 5;
        HVX_Vector wm1 = w[h == 0 ? 19 : (h * 5 - 1)];
        HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2], w3 = wh[3], w4 = wh[4];
        int r0 = h * 4;
        fitq_dec_q3_f2_row4(fitq_win(wm1, w0, 22), fitq_win(wm1, w0, 12), fitq_win(wm1, w0, 2), fitq_win(w0, w1, 24), pw[r0 + 0], k0, k1, m0f, m0c, q_kt, r0 + 0);
        fitq_dec_q3_f2_row4(fitq_win(w0, w1, 14), fitq_win(w0, w1, 4), fitq_win(w1, w2, 26), fitq_win(w1, w2, 16), pw[r0 + 1], k0, k1, m0f, m0c, q_kt, r0 + 1);
        fitq_dec_q3_f2_row4(fitq_win(w1, w2, 6), fitq_win(w2, w3, 28), fitq_win(w2, w3, 18), fitq_win(w2, w3, 8), pw[r0 + 2], k0, k1, m0f, m0c, q_kt, r0 + 2);
        fitq_dec_q3_f2_row4(fitq_win(w3, w4, 30), fitq_win(w3, w4, 20), fitq_win(w3, w4, 10), w4, pw[r0 + 3], k0, k1, m0f, m0c, q_kt, r0 + 3);
    }
}

static __attribute__((always_inline)) inline void fitq_dec_q3_sc4_d7_row4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    HVX_Vector f0, HVX_Vector f1, HVX_Vector f2, HVX_Vector f3,
    const HVX_Vector k0[4],
    const HVX_Vector k1[4],
    HVX_Vector m0f,
    HVX_Vector * __restrict q_kt,
    int r
) {
    HVX_Vector *qo = q_kt + (size_t)r * 4u;
    qo[0] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, k1[0]), m0f), f0);
    qo[1] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, k1[1]), m0f), f1);
    qo[2] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, k1[2]), m0f), f2);
    qo[3] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s3, k0[3]), fitq_hash_u32(s3, k1[3]), m0f), f3);
}

static __attribute__((noinline)) void fitq_dec_fq5_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4];
    fitq_load_k0(k0);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m07 = Q6_V_vsplat_R(0x07070707);
    const HVX_Vector *pw = w + 16;
    HVX_Vector prev = w[15];
    FITQ_NO_UNROLL
    for (int g = 0; g < 8; g++) {
        HVX_Vector u0 = pw[3 * g + 0];
        HVX_Vector u1 = pw[3 * g + 1];
        HVX_Vector c0 = w[2 * g + 0];
        HVX_Vector *qo = q_kt + (size_t)(2 * g + 0) * 4u;
        HVX_Vector s0 = fitq_win(prev, c0, 24);
        qo[0] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, Q6_V_vsplat_R(FITQ_K1_0)), m0f), Q6_V_vand_VV(u0, m07));
        HVX_Vector s1 = fitq_win(prev, c0, 16);
        qo[1] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, Q6_V_vsplat_R(FITQ_K1_1)), m0f), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u0, 3), m07));
        HVX_Vector s2 = fitq_win(prev, c0, 8);
        qo[2] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, Q6_V_vsplat_R(FITQ_K1_2)), m0f), Q6_V_vand_VV(u1, m07));
        qo[3] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(c0, k0[3]), fitq_hash_u32(c0, Q6_V_vsplat_R(FITQ_K1_3)), m0f), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u1, 3), m07));
        HVX_Vector f6 = Q6_V_vor_VV(
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u0, 6), Q6_V_vsplat_R(0x03030303)),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u1, 4), Q6_V_vsplat_R(0x04040404))
        );
        HVX_Vector u2 = pw[3 * g + 2];
        HVX_Vector f7 = Q6_V_vor_VV(
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u1, 7), Q6_V_vsplat_R(0x01010101)),
            Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u2, 5), Q6_V_vsplat_R(0x06060606))
        );
        HVX_Vector c1 = w[2 * g + 1];
        qo = q_kt + (size_t)(2 * g + 1) * 4u;
        s0 = fitq_win(c0, c1, 24);
        qo[0] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, Q6_V_vsplat_R(FITQ_K1_0)), m0f), Q6_V_vand_VV(u2, m07));
        s1 = fitq_win(c0, c1, 16);
        qo[1] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, Q6_V_vsplat_R(FITQ_K1_1)), m0f), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(u2, 3), m07));
        s2 = fitq_win(c0, c1, 8);
        qo[2] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, Q6_V_vsplat_R(FITQ_K1_2)), m0f), f6);
        qo[3] = fitq_combine_sc4_d7(fitq_fold_q3(fitq_hash_u32(c1, k0[3]), fitq_hash_u32(c1, Q6_V_vsplat_R(FITQ_K1_3)), m0f), f7);
        prev = c1;
    }
}

static __attribute__((always_inline)) inline void fitq_dec_q3_sc3_d4_row4(
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    HVX_Vector u0, HVX_Vector u1,
    const HVX_Vector k0[4],
    const HVX_Vector k1[4],
    HVX_Vector m0f,
    HVX_Vector * __restrict q_kt,
    int r
) {
    HVX_Vector *qo = q_kt + (size_t)r * 4u;
    qo[0] = fitq_combine_sc3_d4(fitq_fold_q3(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, k1[0]), m0f), Q6_V_vand_VV(u0, m0f));
    qo[1] = fitq_combine_sc3_d4(fitq_fold_q3(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, k1[1]), m0f), Q6_Vub_vlsr_VubR(u0, 4));
    qo[2] = fitq_combine_sc3_d4(fitq_fold_q3(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, k1[2]), m0f), Q6_V_vand_VV(u1, m0f));
    qo[3] = fitq_combine_sc3_d4(fitq_fold_q3(fitq_hash_u32(s3, k0[3]), fitq_hash_u32(s3, k1[3]), m0f), Q6_Vub_vlsr_VubR(u1, 4));
}

static __attribute__((noinline)) void fitq_dec_fq5p5_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector m24 = Q6_V_vsplat_R(0x00FFFFFF);
    const HVX_Vector *pw = w + 12;
    FITQ_NO_UNROLL
    for (int h = 0; h < 4; h++) {
        const HVX_Vector *wh = w + h * 3;
        HVX_Vector wm1 = w[h == 0 ? 11 : (h * 3 - 1)];
        HVX_Vector w0 = wh[0], w1 = wh[1], w2 = wh[2];
        int r0 = h * 4;
        fitq_dec_q3_sc3_d4_row4(
            Q6_V_vand_VV(fitq_win(wm1, w0, 26), m24),
            Q6_V_vand_VV(fitq_win(wm1, w0, 20), m24),
            Q6_V_vand_VV(fitq_win(wm1, w0, 14), m24),
            Q6_V_vand_VV(fitq_win(wm1, w0, 8), m24),
            pw[2 * (r0 + 0) + 0], pw[2 * (r0 + 0) + 1],
            k0, k1, m0f, q_kt, r0 + 0
        );
        fitq_dec_q3_sc3_d4_row4(
            Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 2), m24),
            Q6_V_vand_VV(fitq_win(w0, w1, 28), m24),
            Q6_V_vand_VV(fitq_win(w0, w1, 22), m24),
            Q6_V_vand_VV(fitq_win(w0, w1, 16), m24),
            pw[2 * (r0 + 1) + 0], pw[2 * (r0 + 1) + 1],
            k0, k1, m0f, q_kt, r0 + 1
        );
        fitq_dec_q3_sc3_d4_row4(
            Q6_V_vand_VV(fitq_win(w0, w1, 10), m24),
            Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 4), m24),
            Q6_V_vand_VV(fitq_win(w1, w2, 30), m24),
            Q6_V_vand_VV(fitq_win(w1, w2, 24), m24),
            pw[2 * (r0 + 2) + 0], pw[2 * (r0 + 2) + 1],
            k0, k1, m0f, q_kt, r0 + 2
        );
        fitq_dec_q3_sc3_d4_row4(
            Q6_V_vand_VV(fitq_win(w1, w2, 18), m24),
            Q6_V_vand_VV(fitq_win(w1, w2, 12), m24),
            Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 6), m24),
            Q6_V_vand_VV(w2, m24),
            pw[2 * (r0 + 3) + 0], pw[2 * (r0 + 3) + 1],
            k0, k1, m0f, q_kt, r0 + 3
        );
    }
}

static __attribute__((noinline)) void fitq_dec_fq6_kt(
    const HVX_Vector * __restrict w,
    HVX_Vector * __restrict q_kt
) {
    HVX_Vector k0[4], k1[4];
    fitq_load_k0(k0);
    fitq_load_k1(k1);
    HVX_Vector m0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector *pw = w + 16;
    HVX_Vector prev = w[15];
    FITQ_NO_UNROLL
    for (int r = 0; r < 16; r++) {
        HVX_Vector curr = w[r];
        HVX_Vector u0 = pw[2 * r + 0];
        HVX_Vector u1 = pw[2 * r + 1];
        HVX_Vector s0 = fitq_win(prev, curr, 24);
        HVX_Vector s1 = fitq_win(prev, curr, 16);
        HVX_Vector s2 = fitq_win(prev, curr, 8);
        HVX_Vector s3 = curr;
        HVX_Vector *qo = q_kt + (size_t)r * 4u;
        qo[0] = fitq_combine_sc3_d4(fitq_fold_q4(fitq_hash_u32(s0, k0[0]), fitq_hash_u32(s0, k1[0]), m0f), Q6_V_vand_VV(u0, m0f));
        qo[1] = fitq_combine_sc3_d4(fitq_fold_q4(fitq_hash_u32(s1, k0[1]), fitq_hash_u32(s1, k1[1]), m0f), Q6_Vub_vlsr_VubR(u0, 4));
        qo[2] = fitq_combine_sc3_d4(fitq_fold_q4(fitq_hash_u32(s2, k0[2]), fitq_hash_u32(s2, k1[2]), m0f), Q6_V_vand_VV(u1, m0f));
        qo[3] = fitq_combine_sc3_d4(fitq_fold_q4(fitq_hash_u32(s3, k0[3]), fitq_hash_u32(s3, k1[3]), m0f), Q6_Vub_vlsr_VubR(u1, 4));
        prev = curr;
    }
}

static __attribute__((noinline)) void fitq_decode_kt_u8(
    uint32_t code_id,
    const HVX_Vector * __restrict st_kt,
    HVX_Vector * __restrict q_kt
) {
    switch (code_id) {
        case 0u:  fitq_dec_fq0p5_kt(st_kt, q_kt); break;
        case 1u:  fitq_dec_fq0p75_kt(st_kt, q_kt); break;
        case 2u:  fitq_dec_fq1_kt(st_kt, q_kt); break;
        case 3u:  fitq_dec_fq1p25_kt(st_kt, q_kt); break;
        case 4u:  fitq_dec_fq1p5_kt(st_kt, q_kt); break;
        case 5u:  fitq_dec_fq1p75_kt(st_kt, q_kt); break;
        case 6u:  fitq_dec_fq2_kt(st_kt, q_kt); break;
        case 7u:  fitq_dec_fq2p5_kt(st_kt, q_kt); break;
        case 8u:  fitq_dec_fq3_kt(st_kt, q_kt); break;
        case 9u:  fitq_dec_fq3p5_kt(st_kt, q_kt); break;
        case 10u: fitq_dec_fq4_kt(st_kt, q_kt); break;
        case 11u: fitq_dec_fq4p5_kt(st_kt, q_kt); break;
        case 12u: fitq_dec_fq5_kt(st_kt, q_kt); break;
        case 13u: fitq_dec_fq5p5_kt(st_kt, q_kt); break;
        default:  fitq_dec_fq6_kt(st_kt, q_kt); break;
    }
}

static __attribute__((noinline)) void fitq_vrmpy_kt_batch(
    const HVX_Vector * __restrict q_kt_in,
    const uint32_t * __restrict x_kt_in,
    uint32_t m,
    uint32_t first_k,
    HVX_Vector * __restrict acc_in
) {
    const HVX_Vector * __restrict q_kt = (const HVX_Vector *)__builtin_assume_aligned(q_kt_in, 128);
    const uint64_t * __restrict x64 = (const uint64_t *)__builtin_assume_aligned(x_kt_in, 128);
    HVX_Vector * __restrict acc = (HVX_Vector *)__builtin_assume_aligned(acc_in, 128);
    if (first_k) {
        FITQ_NO_UNROLL
        for (uint32_t r = 0u; r < 16u; r++) {
            HVX_Vector q0 = q_kt[(r << 2) + 0u];
            HVX_Vector q1 = q_kt[(r << 2) + 1u];
            HVX_Vector q2 = q_kt[(r << 2) + 2u];
            HVX_Vector q3 = q_kt[(r << 2) + 3u];
            HVX_Vector * __restrict acc_r = acc + (size_t)r * m;
            uint32_t j = 0u;
            for (; j + 8u <= m; j += 8u) {
                const uint64_t *xj = x64 + (size_t)j * 2u;
                uint64_t p0 = xj[0], p1 = xj[2], p2 = xj[4], p3 = xj[6];
                HVX_Vector a0 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p0);
                HVX_Vector a1 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p1);
                HVX_Vector a2 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p2);
                HVX_Vector a3 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p3);
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q1, (int32_t)(p0 >> 32));
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q1, (int32_t)(p1 >> 32));
                a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q1, (int32_t)(p2 >> 32));
                a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q1, (int32_t)(p3 >> 32));
                uint64_t p4 = xj[8], p5 = xj[10], p6 = xj[12], p7 = xj[14];
                HVX_Vector a4 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p4);
                HVX_Vector a5 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p5);
                HVX_Vector a6 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p6);
                HVX_Vector a7 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p7);
                a4 = Q6_Vw_vrmpyacc_VwVubRb(a4, q1, (int32_t)(p4 >> 32));
                a5 = Q6_Vw_vrmpyacc_VwVubRb(a5, q1, (int32_t)(p5 >> 32));
                a6 = Q6_Vw_vrmpyacc_VwVubRb(a6, q1, (int32_t)(p6 >> 32));
                a7 = Q6_Vw_vrmpyacc_VwVubRb(a7, q1, (int32_t)(p7 >> 32));
                uint64_t s0 = xj[1], s1 = xj[3], s2 = xj[5], s3 = xj[7];
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q2, (int32_t)s0);
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q2, (int32_t)s1);
                a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q2, (int32_t)s2);
                a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q2, (int32_t)s3);
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q3, (int32_t)(s0 >> 32));
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q3, (int32_t)(s1 >> 32));
                a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q3, (int32_t)(s2 >> 32));
                a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q3, (int32_t)(s3 >> 32));
                acc_r[j + 0u] = a0;
                acc_r[j + 1u] = a1;
                acc_r[j + 2u] = a2;
                acc_r[j + 3u] = a3;
                uint64_t s4 = xj[9], s5 = xj[11], s6 = xj[13], s7 = xj[15];
                a4 = Q6_Vw_vrmpyacc_VwVubRb(a4, q2, (int32_t)s4);
                a5 = Q6_Vw_vrmpyacc_VwVubRb(a5, q2, (int32_t)s5);
                a6 = Q6_Vw_vrmpyacc_VwVubRb(a6, q2, (int32_t)s6);
                a7 = Q6_Vw_vrmpyacc_VwVubRb(a7, q2, (int32_t)s7);
                a4 = Q6_Vw_vrmpyacc_VwVubRb(a4, q3, (int32_t)(s4 >> 32));
                a5 = Q6_Vw_vrmpyacc_VwVubRb(a5, q3, (int32_t)(s5 >> 32));
                a6 = Q6_Vw_vrmpyacc_VwVubRb(a6, q3, (int32_t)(s6 >> 32));
                a7 = Q6_Vw_vrmpyacc_VwVubRb(a7, q3, (int32_t)(s7 >> 32));
                acc_r[j + 4u] = a4;
                acc_r[j + 5u] = a5;
                acc_r[j + 6u] = a6;
                acc_r[j + 7u] = a7;
            }
            if (j + 4u <= m) {
                const uint64_t *xj = x64 + (size_t)j * 2u;
                uint64_t p0 = xj[0], p1 = xj[2], p2 = xj[4], p3 = xj[6];
                HVX_Vector a0 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p0);
                HVX_Vector a1 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p1);
                HVX_Vector a2 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p2);
                HVX_Vector a3 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p3);
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q1, (int32_t)(p0 >> 32));
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q1, (int32_t)(p1 >> 32));
                a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q1, (int32_t)(p2 >> 32));
                a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q1, (int32_t)(p3 >> 32));
                uint64_t s0 = xj[1], s1 = xj[3], s2 = xj[5], s3 = xj[7];
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q2, (int32_t)s0);
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q2, (int32_t)s1);
                a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q2, (int32_t)s2);
                a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q2, (int32_t)s3);
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q3, (int32_t)(s0 >> 32));
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q3, (int32_t)(s1 >> 32));
                a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q3, (int32_t)(s2 >> 32));
                a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q3, (int32_t)(s3 >> 32));
                acc_r[j + 0u] = a0;
                acc_r[j + 1u] = a1;
                acc_r[j + 2u] = a2;
                acc_r[j + 3u] = a3;
                j += 4u;
            }
            if (j + 2u <= m) {
                const uint64_t *xj = x64 + (size_t)j * 2u;
                uint64_t p0 = xj[0], p1 = xj[2], s0 = xj[1], s1 = xj[3];
                HVX_Vector a0 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p0);
                HVX_Vector a1 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p1);
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q1, (int32_t)(p0 >> 32));
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q1, (int32_t)(p1 >> 32));
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q2, (int32_t)s0);
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q2, (int32_t)s1);
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q3, (int32_t)(s0 >> 32));
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q3, (int32_t)(s1 >> 32));
                acc_r[j + 0u] = a0;
                acc_r[j + 1u] = a1;
                j += 2u;
            }
            if (j < m) {
                const uint64_t *xj = x64 + (size_t)j * 2u;
                uint64_t p0 = xj[0], s0 = xj[1];
                HVX_Vector a0 = Q6_Vw_vrmpy_VubRb(q0, (int32_t)p0);
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q1, (int32_t)(p0 >> 32));
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q2, (int32_t)s0);
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q3, (int32_t)(s0 >> 32));
                acc_r[j] = a0;
            }
        }
        return;
    }
    FITQ_NO_UNROLL
    for (uint32_t r = 0u; r < 16u; r++) {
        HVX_Vector q0 = q_kt[(r << 2) + 0u];
        HVX_Vector q1 = q_kt[(r << 2) + 1u];
        HVX_Vector q2 = q_kt[(r << 2) + 2u];
        HVX_Vector q3 = q_kt[(r << 2) + 3u];
        HVX_Vector * __restrict acc_r = acc + (size_t)r * m;
        uint32_t j = 0u;
        for (; j + 8u <= m; j += 8u) {
            const uint64_t *xj = x64 + (size_t)j * 2u;
            HVX_Vector a0 = acc_r[j + 0u];
            HVX_Vector a1 = acc_r[j + 1u];
            HVX_Vector a2 = acc_r[j + 2u];
            HVX_Vector a3 = acc_r[j + 3u];
            uint64_t p0 = xj[0], p1 = xj[2], p2 = xj[4], p3 = xj[6];
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q0, (int32_t)p0);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q0, (int32_t)p1);
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q0, (int32_t)p2);
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q0, (int32_t)p3);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q1, (int32_t)(p0 >> 32));
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q1, (int32_t)(p1 >> 32));
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q1, (int32_t)(p2 >> 32));
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q1, (int32_t)(p3 >> 32));
            HVX_Vector a4 = acc_r[j + 4u];
            HVX_Vector a5 = acc_r[j + 5u];
            HVX_Vector a6 = acc_r[j + 6u];
            HVX_Vector a7 = acc_r[j + 7u];
            uint64_t p4 = xj[8], p5 = xj[10], p6 = xj[12], p7 = xj[14];
            a4 = Q6_Vw_vrmpyacc_VwVubRb(a4, q0, (int32_t)p4);
            a5 = Q6_Vw_vrmpyacc_VwVubRb(a5, q0, (int32_t)p5);
            a6 = Q6_Vw_vrmpyacc_VwVubRb(a6, q0, (int32_t)p6);
            a7 = Q6_Vw_vrmpyacc_VwVubRb(a7, q0, (int32_t)p7);
            a4 = Q6_Vw_vrmpyacc_VwVubRb(a4, q1, (int32_t)(p4 >> 32));
            a5 = Q6_Vw_vrmpyacc_VwVubRb(a5, q1, (int32_t)(p5 >> 32));
            a6 = Q6_Vw_vrmpyacc_VwVubRb(a6, q1, (int32_t)(p6 >> 32));
            a7 = Q6_Vw_vrmpyacc_VwVubRb(a7, q1, (int32_t)(p7 >> 32));
            uint64_t s0 = xj[1], s1 = xj[3], s2 = xj[5], s3 = xj[7];
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q2, (int32_t)s0);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q2, (int32_t)s1);
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q2, (int32_t)s2);
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q2, (int32_t)s3);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q3, (int32_t)(s0 >> 32));
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q3, (int32_t)(s1 >> 32));
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q3, (int32_t)(s2 >> 32));
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q3, (int32_t)(s3 >> 32));
            acc_r[j + 0u] = a0;
            acc_r[j + 1u] = a1;
            acc_r[j + 2u] = a2;
            acc_r[j + 3u] = a3;
            uint64_t s4 = xj[9], s5 = xj[11], s6 = xj[13], s7 = xj[15];
            a4 = Q6_Vw_vrmpyacc_VwVubRb(a4, q2, (int32_t)s4);
            a5 = Q6_Vw_vrmpyacc_VwVubRb(a5, q2, (int32_t)s5);
            a6 = Q6_Vw_vrmpyacc_VwVubRb(a6, q2, (int32_t)s6);
            a7 = Q6_Vw_vrmpyacc_VwVubRb(a7, q2, (int32_t)s7);
            a4 = Q6_Vw_vrmpyacc_VwVubRb(a4, q3, (int32_t)(s4 >> 32));
            a5 = Q6_Vw_vrmpyacc_VwVubRb(a5, q3, (int32_t)(s5 >> 32));
            a6 = Q6_Vw_vrmpyacc_VwVubRb(a6, q3, (int32_t)(s6 >> 32));
            a7 = Q6_Vw_vrmpyacc_VwVubRb(a7, q3, (int32_t)(s7 >> 32));
            acc_r[j + 4u] = a4;
            acc_r[j + 5u] = a5;
            acc_r[j + 6u] = a6;
            acc_r[j + 7u] = a7;
        }
        if (j + 4u <= m) {
            const uint64_t *xj = x64 + (size_t)j * 2u;
            HVX_Vector a0 = acc_r[j + 0u];
            HVX_Vector a1 = acc_r[j + 1u];
            HVX_Vector a2 = acc_r[j + 2u];
            HVX_Vector a3 = acc_r[j + 3u];
            uint64_t p0 = xj[0], p1 = xj[2], p2 = xj[4], p3 = xj[6];
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q0, (int32_t)p0);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q0, (int32_t)p1);
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q0, (int32_t)p2);
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q0, (int32_t)p3);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q1, (int32_t)(p0 >> 32));
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q1, (int32_t)(p1 >> 32));
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q1, (int32_t)(p2 >> 32));
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q1, (int32_t)(p3 >> 32));
            uint64_t s0 = xj[1], s1 = xj[3], s2 = xj[5], s3 = xj[7];
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q2, (int32_t)s0);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q2, (int32_t)s1);
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q2, (int32_t)s2);
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q2, (int32_t)s3);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q3, (int32_t)(s0 >> 32));
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q3, (int32_t)(s1 >> 32));
            a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, q3, (int32_t)(s2 >> 32));
            a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, q3, (int32_t)(s3 >> 32));
            acc_r[j + 0u] = a0;
            acc_r[j + 1u] = a1;
            acc_r[j + 2u] = a2;
            acc_r[j + 3u] = a3;
            j += 4u;
        }
        if (j + 2u <= m) {
            const uint64_t *xj = x64 + (size_t)j * 2u;
            HVX_Vector a0 = acc_r[j + 0u];
            HVX_Vector a1 = acc_r[j + 1u];
            uint64_t p0 = xj[0], p1 = xj[2], s0 = xj[1], s1 = xj[3];
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q0, (int32_t)p0);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q0, (int32_t)p1);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q1, (int32_t)(p0 >> 32));
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q1, (int32_t)(p1 >> 32));
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q2, (int32_t)s0);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q2, (int32_t)s1);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q3, (int32_t)(s0 >> 32));
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, q3, (int32_t)(s1 >> 32));
            acc_r[j + 0u] = a0;
            acc_r[j + 1u] = a1;
            j += 2u;
        }
        if (j < m) {
            const uint64_t *xj = x64 + (size_t)j * 2u;
            uint64_t p0 = xj[0], s0 = xj[1];
            HVX_Vector a0 = acc_r[j];
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q0, (int32_t)p0);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q1, (int32_t)(p0 >> 32));
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q2, (int32_t)s0);
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, q3, (int32_t)(s0 >> 32));
            acc_r[j] = a0;
        }
    }
}

static __attribute__((noinline)) void fitq_block_epilogue_strided(
    const HVX_Vector * __restrict acc_col,
    uint32_t stride,
    float scale,
    uint32_t first_b,
    HVX_Vector * __restrict y_acc
) {
    HVX_Vector vs = hvx_splat_f32(scale);
    if (first_b) {
        for (uint32_t r = 0u; r < 16u; r++) {
            HVX_Vector f = aegon_vsf_from_vw(acc_col[(size_t)r * stride]);
            y_acc[r] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f, vs));
        }
    } else {
        for (uint32_t r = 0u; r < 16u; r++) {
            HVX_Vector f = aegon_vsf_from_vw(acc_col[(size_t)r * stride]);
            HVX_Vector p = Q6_Vqf32_vmpy_VsfVsf(f, vs);
            y_acc[r] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p, y_acc[r]));
        }
    }
}

static __attribute__((noinline)) void fitq_block_epilogue(
    const HVX_Vector * __restrict acc,
    float scale,
    uint32_t n_vec,
    HVX_Vector * __restrict y_acc
) {
    HVX_Vector vs = hvx_splat_f32(scale);
    for (uint32_t i = 0u; i < n_vec; i++) {
        HVX_Vector f = aegon_vsf_from_vw(acc[i]);
        HVX_Vector p = Q6_Vqf32_vmpy_VsfVsf(f, vs);
        y_acc[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p, y_acc[i]));
    }
}

static __attribute__((noinline)) void fitq_row_epilogue(
    const HVX_Vector * __restrict y_acc,
    const HVX_Vector * __restrict s_row,
    float unit,
    float centre_dot,
    uint32_t n_vec,
    HVX_Vector * __restrict y_out
) {
    HVX_Vector vu = hvx_splat_f32(unit);
    HVX_Vector vc = hvx_splat_f32(centre_dot);
    for (uint32_t i = 0u; i < n_vec; i++) {
        HVX_Vector d = Q6_Vqf32_vsub_VsfVsf(y_acc[i], vc);
        HVX_Vector su = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s_row[i], vu));
        y_out[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(d), su));
    }
}

static __attribute__((always_inline)) inline void fitq_fwht_stage_pair(HVX_Vector *a, HVX_Vector *b) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(*b, *a, -4);
    HVX_Vector e = Q6_V_lo_W(p);
    HVX_Vector o = Q6_V_hi_W(p);
    *a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(e, o));
    *b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(e, o));
}

static __attribute__((always_inline)) inline void fitq_fwht128_unscaled(HVX_Vector v[4]) {
    for (int i = 0; i < 2; i++) {
        HVX_Vector a = v[2 * i + 0];
        HVX_Vector b = v[2 * i + 1];
        fitq_fwht_stage_pair(&a, &b);
        fitq_fwht_stage_pair(&a, &b);
        fitq_fwht_stage_pair(&a, &b);
        fitq_fwht_stage_pair(&a, &b);
        fitq_fwht_stage_pair(&a, &b);
        fitq_fwht_stage_pair(&a, &b);
        v[2 * i + 0] = a;
        v[2 * i + 1] = b;
    }
    HVX_Vector a0 = v[0], a1 = v[1], b0 = v[2], b1 = v[3];
    v[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a0, b0));
    v[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a1, b1));
    v[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a0, b0));
    v[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a1, b1));
}

static __attribute__((noinline)) void fitq_fwht_outer_blocks(
    HVX_Vector * __restrict buf,
    uint32_t n_blocks,
    uint32_t vecs_per_block,
    float inv_sqrt
) {
    HVX_Vector vsc = hvx_splat_f32(inv_sqrt);
    for (uint32_t b = 0u; b < n_blocks; b++) {
        HVX_Vector *v = buf + (size_t)b * vecs_per_block;
        for (uint32_t s = 4u; s < vecs_per_block; s <<= 1) {
            for (uint32_t base = 0u; base < vecs_per_block; base += 2u * s) {
                for (uint32_t i = 0u; i < s; i++) {
                    HVX_Vector a = v[base + i];
                    HVX_Vector c = v[base + i + s];
                    v[base + i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, c));
                    v[base + i + s] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, c));
                }
            }
        }
        for (uint32_t i = 0u; i < vecs_per_block; i++) {
            v[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v[i], vsc));
        }
    }
}

static const uint32_t g_fitq_bitmask_lanes[32] __attribute__((aligned(128))) = {
    1u << 0,  1u << 1,  1u << 2,  1u << 3,  1u << 4,  1u << 5,  1u << 6,  1u << 7,
    1u << 8,  1u << 9,  1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 14, 1u << 15,
    1u << 16, 1u << 17, 1u << 18, 1u << 19, 1u << 20, 1u << 21, 1u << 22, 1u << 23,
    1u << 24, 1u << 25, 1u << 26, 1u << 27, 1u << 28, 1u << 29, 1u << 30, 1u << 31,
};

static __attribute__((always_inline)) inline void fitq_apply_sign_bits(
    const float *src,
    float *dst,
    const uint32_t * __restrict sign_words,
    uint32_t bit_off,
    uint32_t n
) {
    if ((bit_off & 31u) == 0u && (n & 31u) == 0u) {
        HVX_Vector v_bitmask = *(const HVX_Vector *)g_fitq_bitmask_lanes;
        HVX_Vector v_sign_bit = Q6_V_vsplat_R((int32_t)0x80000000u);
        HVX_Vector v_zero = Q6_V_vzero();
        const uint32_t *sw = sign_words + (bit_off >> 5);
        uint32_t nv = n >> 5;
        uint32_t src_aligned = ((((uintptr_t)src) & 127u) == 0u) ? 1u : 0u;
        uint32_t dst_aligned = ((((uintptr_t)dst) & 127u) == 0u) ? 1u : 0u;
        for (uint32_t v = 0u; v < nv; v++) {
            HVX_Vector v_sw = Q6_V_vsplat_R((int32_t)sw[v]);
            HVX_Vector v_nz = Q6_V_vand_VV(v_sw, v_bitmask);
            HVX_VectorPred q_neg = Q6_Q_vcmp_eq_VwVw(v_nz, v_bitmask);
            HVX_Vector v_flip = Q6_V_vmux_QVV(q_neg, v_sign_bit, v_zero);
            const float *sp = src + ((size_t)v << 5);
            float *dp = dst + ((size_t)v << 5);
            HVX_Vector vs = src_aligned ? *(const HVX_Vector *)sp : hvx_load_unaligned(sp);
            HVX_Vector vo = Q6_V_vxor_VV(vs, v_flip);
            if (dst_aligned) {
                *(HVX_Vector *)dp = vo;
            } else {
                hvx_store_unaligned(dp, vo);
            }
        }
        return;
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t bi = bit_off + i;
        uint32_t neg = (sign_words[bi >> 5] >> (bi & 31u)) & 1u;
        uint32_t bits;
        __builtin_memcpy(&bits, &src[i], 4);
        bits ^= (neg << 31);
        __builtin_memcpy(&dst[i], &bits, 4);
    }
}

static inline float fitq_inv_sqrt_pow2(uint32_t block) {
    switch (block) {
        case 1u: return 1.0f;
        case 2u: return 0.7071067811865476f;
        case 4u: return 0.5f;
        case 8u: return 0.3535533905932738f;
        case 16u: return 0.25f;
        case 32u: return 0.1767766952966369f;
        case 64u: return 0.125f;
        case 128u: return 0.08838834764831845f;
        case 256u: return 0.0625f;
        case 512u: return 0.04419417382415922f;
        case 1024u: return 0.03125f;
        case 2048u: return 0.02209708691207961f;
        default: return 1.0f;
    }
}

static __attribute__((noinline)) void fitq_fwht_transform_f32(
    const float *src,
    float *dst,
    uint32_t n,
    uint32_t block,
    const uint32_t * __restrict sign_words,
    uint32_t sign_bit_off,
    uint32_t sign_before
) {
    if (block <= 1u) {
        if (src != dst) __builtin_memcpy(dst, src, (size_t)n * sizeof(float));
        return;
    }
    if ((n % block) != 0u) return;
    if (sign_before) {
        fitq_apply_sign_bits(src, dst, sign_words, sign_bit_off, n);
    } else if (src != dst) {
        __builtin_memcpy(dst, src, (size_t)n * sizeof(float));
    }

    float inv_sqrt = fitq_inv_sqrt_pow2(block);
    if (block >= 128u && (n & 127u) == 0u && (((uintptr_t)dst) & 127u) == 0u) {
        HVX_Vector *dv = (HVX_Vector *)dst;
        uint32_t n128 = n >> 7;
        for (uint32_t b = 0u; b < n128; b++) {
            HVX_Vector v[4] = { dv[4u * b + 0u], dv[4u * b + 1u], dv[4u * b + 2u], dv[4u * b + 3u] };
            fitq_fwht128_unscaled(v);
            dv[4u * b + 0u] = v[0];
            dv[4u * b + 1u] = v[1];
            dv[4u * b + 2u] = v[2];
            dv[4u * b + 3u] = v[3];
        }
        fitq_fwht_outer_blocks(dv, n / block, block >> 5, inv_sqrt);
    } else {
        for (uint32_t c0 = 0u; c0 < n; c0 += block) {
            float *ch = dst + c0;
            for (uint32_t h = 1u; h < block; h <<= 1) {
                for (uint32_t base = 0u; base < block; base += 2u * h) {
                    for (uint32_t j = 0u; j < h; j++) {
                        float a = ch[base + j];
                        float b = ch[base + j + h];
                        ch[base + j] = a + b;
                        ch[base + j + h] = a - b;
                    }
                }
            }
            for (uint32_t j = 0u; j < block; j++) {
                ch[j] *= inv_sqrt;
            }
        }
    }

    if (!sign_before) {
        fitq_apply_sign_bits(dst, dst, sign_words, sign_bit_off, n);
    }
}

static __attribute__((noinline)) void fitq_a8_quant_blk128(
    const HVX_Vector * __restrict src,
    uint32_t n_blocks,
    HVX_Vector * __restrict dst_q,
    float * __restrict dst_scale,
    int32_t * __restrict dst_sum
) {
    HVX_Vector vabs = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector v127 = Q6_V_vsplat_R(127);
    HVX_Vector vm127 = Q6_V_vsplat_R(-127);
    for (uint32_t b = 0u; b < n_blocks; b++) {
        HVX_Vector v0 = src[4u * b + 0u];
        HVX_Vector v1 = src[4u * b + 1u];
        HVX_Vector v2 = src[4u * b + 2u];
        HVX_Vector v3 = src[4u * b + 3u];
        HVX_Vector m = Q6_Vw_vmax_VwVw(
            Q6_Vw_vmax_VwVw(Q6_V_vand_VV(v0, vabs), Q6_V_vand_VV(v1, vabs)),
            Q6_Vw_vmax_VwVw(Q6_V_vand_VV(v2, vabs), Q6_V_vand_VV(v3, vabs))
        );
        m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 64));
        m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
        m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
        m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
        m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
        int32_t amax_i = Q6_R_vextract_VR(m, 0);
        float amax;
        __builtin_memcpy(&amax, &amax_i, 4);
        if (amax < 1e-8f) amax = 1e-8f;
        float s_inv = 127.0f / amax;
        float sc = amax / 127.0f;
        dst_scale[b] = sc;
        HVX_Vector vs = hvx_splat_f32(s_inv);
        HVX_Vector v_sign_mask = Q6_V_vsplat_R((int32_t)0x80000000u);
        HVX_Vector v_half = Q6_V_vsplat_R(0x3f000000);
        HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, vs));
        HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, vs));
        HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, vs));
        HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, vs));
        HVX_Vector r0 = Q6_V_vor_VV(Q6_V_vand_VV(s0, v_sign_mask), v_half);
        HVX_Vector r1 = Q6_V_vor_VV(Q6_V_vand_VV(s1, v_sign_mask), v_half);
        HVX_Vector r2 = Q6_V_vor_VV(Q6_V_vand_VV(s2, v_sign_mask), v_half);
        HVX_Vector r3 = Q6_V_vor_VV(Q6_V_vand_VV(s3, v_sign_mask), v_half);
        HVX_Vector q0 = aegon_vw_from_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s0, r0)));
        HVX_Vector q1 = aegon_vw_from_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s1, r1)));
        HVX_Vector q2 = aegon_vw_from_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s2, r2)));
        HVX_Vector q3 = aegon_vw_from_vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s3, r3)));
        q0 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(q0, v127), vm127);
        q1 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(q1, v127), vm127);
        q2 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(q2, v127), vm127);
        q3 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(q3, v127), vm127);
        HVX_Vector sm = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(q0, q1), Q6_Vw_vadd_VwVw(q2, q3));
        sm = Q6_Vw_vadd_VwVw(sm, Q6_V_vror_VR(sm, 64));
        sm = Q6_Vw_vadd_VwVw(sm, Q6_V_vror_VR(sm, 32));
        sm = Q6_Vw_vadd_VwVw(sm, Q6_V_vror_VR(sm, 16));
        sm = Q6_Vw_vadd_VwVw(sm, Q6_V_vror_VR(sm, 8));
        sm = Q6_Vw_vadd_VwVw(sm, Q6_V_vror_VR(sm, 4));
        dst_sum[b] = Q6_R_vextract_VR(sm, 0);
        HVX_Vector h01 = Q6_Vh_vpacke_VwVw(q1, q0);
        HVX_Vector h23 = Q6_Vh_vpacke_VwVw(q3, q2);
        dst_q[b] = Q6_Vb_vpacke_VhVh(h23, h01);
    }
}

static inline uint32_t fitq_a8_block_size(uint32_t k) {
    if (k == 0u) return 1u;
    uint32_t low = k & (~k + 1u);
    return (low < 128u) ? low : 128u;
}

static inline uint32_t fitq_a8_block_count(uint32_t k) {
    if (k == 0u) return 1u;
    return k / fitq_a8_block_size(k);
}

static __attribute__((noinline)) void fitq_a8_quant_generic(
    const float * __restrict src,
    uint32_t k,
    int8_t * __restrict dst_q,
    float * __restrict dst_scale,
    int32_t * __restrict dst_sum
) {
    if (k == 0u) return;
    uint32_t b_sz = fitq_a8_block_size(k);
    if (b_sz == 128u && (k & 127u) == 0u && ((((uintptr_t)src | (uintptr_t)dst_q)) & 127u) == 0u) {
        fitq_a8_quant_blk128((const HVX_Vector *)src, k >> 7, (HVX_Vector *)dst_q, dst_scale, dst_sum);
        return;
    }
    uint32_t n_blocks = k / b_sz;
    for (uint32_t b = 0u; b < n_blocks; b++) {
        const float *sl = src + (size_t)b * b_sz;
        float amax = 1e-8f;
        for (uint32_t i = 0u; i < b_sz; i++) {
            float av = sl[i] < 0.0f ? -sl[i] : sl[i];
            if (av > amax) amax = av;
        }
        float s_inv = 127.0f / amax;
        dst_scale[b] = amax / 127.0f;
        int32_t acc = 0;
        for (uint32_t i = 0u; i < b_sz; i++) {
            float x = sl[i] * s_inv;
            float rounded = x >= 0.0f ? (x + 0.5f) : (x - 0.5f);
            int32_t qi = (int32_t)rounded;
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            dst_q[(size_t)b * b_sz + i] = (int8_t)qi;
            acc += qi;
        }
        dst_sum[b] = acc;
    }
}

static __attribute__((noinline)) void fitq_decode_tile_q_scalar(
    uint32_t code_id,
    const uint32_t * __restrict words,
    uint8_t * __restrict out_q,
    uint32_t * __restrict fw_tmp
) {
    const fitq_code_meta_t *cm = &g_fitq_codes[code_id];
    uint32_t vec_len = cm->vec_len;
    uint32_t n_steps = 256u / vec_len;
    uint32_t ks_c = cm->ks_c;
    uint32_t win_l = cm->window_l;
    uint32_t f_bits = cm->f_bits;
    uint32_t wc = (n_steps * ks_c + 31u) >> 5;
    uint32_t total_bits = n_steps * ks_c;

    if (f_bits == 0u) {
        for (uint32_t s = 0u; s < n_steps; s++) fw_tmp[s] = 0u;
    } else {
        const uint32_t *pw = words + wc;
        if (f_bits == 1u) {
            uint32_t ng = n_steps >> 3;
            for (uint32_t g = 0u; g < ng; g++) {
                uint32_t u = pw[g];
                for (uint32_t s = 0u; s < 8u; s++) fw_tmp[8u * g + s] = (u >> s) & 0x01010101u;
            }
            if ((n_steps & 7u) == 4u) {
                uint32_t u = pw[ng];
                for (uint32_t s = 0u; s < 4u; s++) fw_tmp[8u * ng + s] = (u >> s) & 0x01010101u;
            }
        } else if (f_bits == 2u) {
            uint32_t ng = n_steps >> 2;
            for (uint32_t g = 0u; g < ng; g++) {
                uint32_t u = pw[g];
                for (uint32_t s = 0u; s < 4u; s++) fw_tmp[4u * g + s] = (u >> (2u * s)) & 0x03030303u;
            }
        } else if (f_bits == 3u) {
            uint32_t ng = n_steps >> 3;
            for (uint32_t g = 0u; g < ng; g++) {
                uint32_t u0 = pw[3u * g + 0u];
                uint32_t u1 = pw[3u * g + 1u];
                uint32_t u2 = pw[3u * g + 2u];
                fw_tmp[8u * g + 0u] = u0 & 0x07070707u;
                fw_tmp[8u * g + 1u] = (u0 >> 3) & 0x07070707u;
                fw_tmp[8u * g + 2u] = u1 & 0x07070707u;
                fw_tmp[8u * g + 3u] = (u1 >> 3) & 0x07070707u;
                fw_tmp[8u * g + 4u] = u2 & 0x07070707u;
                fw_tmp[8u * g + 5u] = (u2 >> 3) & 0x07070707u;
                fw_tmp[8u * g + 6u] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                fw_tmp[8u * g + 7u] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            if ((n_steps & 7u) == 4u) {
                uint32_t u0 = pw[3u * ng + 0u];
                uint32_t u1 = pw[3u * ng + 1u];
                fw_tmp[8u * ng + 0u] = u0 & 0x07070707u;
                fw_tmp[8u * ng + 1u] = (u0 >> 3) & 0x07070707u;
                fw_tmp[8u * ng + 2u] = u1 & 0x07070707u;
                fw_tmp[8u * ng + 3u] = (u1 >> 3) & 0x07070707u;
            }
        } else {
            uint32_t ng = n_steps >> 1;
            for (uint32_t g = 0u; g < ng; g++) {
                uint32_t u = pw[g];
                fw_tmp[2u * g + 0u] = u & 0x0F0F0F0Fu;
                fw_tmp[2u * g + 1u] = (u >> 4) & 0x0F0F0F0Fu;
            }
        }
    }

    uint32_t nq = vec_len >> 2;
    uint32_t fam = cm->family;
    uint32_t sc = cm->sc;
    uint32_t delta = cm->delta;
    uint32_t mask_l = (win_l == 32u) ? 0xFFFFFFFFu : ((1u << win_l) - 1u);
    for (uint32_t t = 0u; t < n_steps; t++) {
        uint32_t end_bit = (t + 1u) * ks_c;
        uint32_t w_idx = (end_bit - 1u) >> 5;
        uint32_t prev_idx = (w_idx == 0u) ? (wc - 1u) : (w_idx - 1u);
        uint32_t sh = (32u - (end_bit & 31u)) & 31u;
        uint32_t st;
        if (sh == 0u) {
            st = words[w_idx];
        } else if (total_bits >= 32u) {
            st = (words[prev_idx] << (32u - sh)) | (words[w_idx] >> sh);
        } else {
            st = 0u;
        }
        st &= mask_l;
        uint32_t ph = t & 3u;
        uint32_t a = st * g_fitq_k0_u32[ph];
        uint32_t b = st * g_fitq_k1_u32[ph];
        uint32_t fw = fw_tmp[t];
        for (uint32_t q = 0u; q < nq; q++) {
            uint32_t cw;
            if (fam == 0u) {
                cw = (a >> (2u * q)) & 0x03030303u;
            } else if (fam == 1u) {
                uint32_t s = a - ((a >> 1) & 0x55555555u);
                cw = (s >> (2u * q)) & 0x03030303u;
            } else if (fam == 2u) {
                cw = (q == 0u ? a : (a >> 4)) & 0x0F0F0F0Fu;
            } else if (fam == 3u) {
                uint32_t x = (q == 0u) ? a : b;
                cw = x - 15u * ((x >> 4) & 0x0F0F0F0Fu);
            } else if (fam == 4u) {
                cw = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b & 0x0F0F0F0Fu);
            } else {
                cw = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
            }
            for (uint32_t e = 0u; e < 4u; e++) {
                uint32_t cv = (cw >> (8u * e)) & 0xFFu;
                uint32_t fv = f_bits ? ((fw >> (8u * e)) & 0xFFu) : 0u;
                out_q[t * vec_len + 4u * q + e] = (uint8_t)(sc * cv + delta * fv);
            }
        }
    }
}

typedef struct {
    float    *gu_out;
    float    *x_rot;
    float    *dn_rot;
    int8_t   *a8_q;
    float    *a8_sc;
    int32_t  *a8_sum;
    HVX_Vector *acc;
    HVX_Vector *y_acc;
    HVX_Vector *y_lin;
    HVX_Vector *tail_st;
    uint32_t *fw_tmp;
    uint32_t *tile_words;
    uint8_t  *tile_q;
    float    *tmp_rot;
} fitq_thr_ws_t;

#define FITQ_THR_WS_BYTES (64u * 1024u)
_Static_assert((size_t)MAX_WORKERS * FITQ_THR_WS_BYTES <= 256u * 1024u, "FITQ thread workspace exceeds 256 KB");
_Static_assert(256u * 1024u + 4096u <= sizeof(g_l2_scratch), "FITQ scratch exceeds g_l2_scratch");

static inline void fitq_bind_thr_ws(uint32_t tid, fitq_thr_ws_t *ws) {
    uint8_t *base = g_l2_scratch + (size_t)tid * FITQ_THR_WS_BYTES;
    ws->gu_out     = (float *)(base + 0u);
    ws->x_rot      = (float *)(base + 16384u);
    ws->dn_rot     = (float *)(base + 24576u);
    ws->a8_q       = (int8_t *)(base + 32768u);
    ws->a8_sc      = (float *)(base + 34816u);
    ws->a8_sum     = (int32_t *)(base + 35328u);
    ws->acc        = (HVX_Vector *)(base + 36864u);
    ws->y_acc      = (HVX_Vector *)(base + 38912u);
    ws->y_lin      = (HVX_Vector *)(base + 40960u);
    ws->fw_tmp     = (uint32_t *)(base + 43008u);
    ws->tile_words = (uint32_t *)(base + 43264u);
    ws->tile_q     = base + 43520u;
    ws->tmp_rot    = (float *)(base + 44032u);
    ws->tail_st    = (HVX_Vector *)(base + 57344u);
}
_Static_assert(57344u + 48u * sizeof(HVX_Vector) <= FITQ_THR_WS_BYTES, "fitq tail_st exceeds FITQ_THR_WS_BYTES");

static __attribute__((noinline)) void fitq_matvec_group_general(
    uint32_t code_id,
    uint32_t rows,
    uint32_t cols,
    const uint32_t * __restrict streams_hvx,
    const float * __restrict s_row,
    float unit,
    const float * __restrict x_rot,
    uint32_t use_a8,
    const int8_t * __restrict a8_q,
    const float * __restrict a8_sc,
    float sc_sum_a,
    float * __restrict out,
    fitq_thr_ws_t *ws
) {
    uint32_t b_a8 = fitq_a8_block_size(cols);
    uint32_t n_blocks = cols / b_a8;
    if (code_id == FITQ_PLAIN8_CODE_ID) {
        const uint8_t *u8 = (const uint8_t *)streams_hvx;
        float centre = 128.0f;
        if (use_a8) {
            for (uint32_t r = 0u; r < rows; r++) {
                const uint8_t *rb = u8 + (size_t)r * cols;
                float acc_f = 0.0f;
                for (uint32_t blk = 0u; blk < n_blocks; blk++) {
                    uint32_t c0 = blk * b_a8;
                    int32_t d = 0;
                    for (uint32_t c = 0u; c < b_a8; c++) {
                        d += (int32_t)rb[c0 + c] * (int32_t)a8_q[c0 + c];
                    }
                    acc_f += a8_sc[blk] * (float)d;
                }
                out[r] = s_row[r] * (acc_f - centre * sc_sum_a);
            }
        } else {
            for (uint32_t r = 0u; r < rows; r++) {
                const uint8_t *rb = u8 + (size_t)r * cols;
                float sum = 0.0f;
                for (uint32_t c = 0u; c < cols; c++) {
                    sum += ((float)rb[c] - centre) * x_rot[c];
                }
                out[r] = s_row[r] * sum;
            }
        }
        return;
    }

    const fitq_code_meta_t *cm = &g_fitq_codes[code_id];
    uint32_t nt_n = rows >> 4;
    uint32_t nt_k = cols >> 4;
    uint32_t w_words = cm->words_per_tile;
    uint32_t n_grp = (nt_n + 31u) >> 5;
    float centre = cm->centre;

    for (uint32_t grp = 0u; grp < n_grp; grp++) {
        uint32_t t0 = grp << 5;
        uint32_t g_tiles = (nt_n - t0 < 32u) ? (nt_n - t0) : 32u;
        size_t grp_word_off = (size_t)t0 * nt_k * w_words;
        uint32_t grp_bytes = g_tiles * nt_k * w_words * 4u;
        l2fetch_1d(streams_hvx + grp_word_off, (grp_bytes < 16384u) ? grp_bytes : 16384u);
        for (uint32_t lane = 0u; lane < g_tiles; lane++) {
            float row_acc[16];
            for (uint32_t tr = 0u; tr < 16u; tr++) row_acc[tr] = 0.0f;
            uint32_t prev_blk = 0xFFFFFFFFu;
            int32_t row_blk_i32[16];
            for (uint32_t tr = 0u; tr < 16u; tr++) row_blk_i32[tr] = 0;

            for (uint32_t kt = 0u; kt < nt_k; kt++) {
                uint32_t c0 = kt << 4;
                uint32_t blk = c0 / b_a8;
                if (use_a8 && blk != prev_blk) {
                    if (prev_blk != 0xFFFFFFFFu) {
                        float sc = a8_sc[prev_blk];
                        for (uint32_t tr = 0u; tr < 16u; tr++) {
                            row_acc[tr] += sc * (float)row_blk_i32[tr];
                            row_blk_i32[tr] = 0;
                        }
                    }
                    prev_blk = blk;
                }
                for (uint32_t w = 0u; w < w_words; w++) {
                    ws->tile_words[w] = streams_hvx[grp_word_off + ((size_t)kt * w_words + w) * g_tiles + lane];
                }
                fitq_decode_tile_q_scalar(code_id, ws->tile_words, ws->tile_q, ws->fw_tmp);
                if (use_a8) {
                    for (uint32_t tr = 0u; tr < 16u; tr++) {
                        const uint8_t *qr = ws->tile_q + tr * 16u;
                        const int8_t *xr = a8_q + c0;
                        int32_t d = 0;
                        for (uint32_t tc = 0u; tc < 16u; tc++) {
                            d += (int32_t)qr[tc] * (int32_t)xr[tc];
                        }
                        row_blk_i32[tr] += d;
                    }
                } else {
                    for (uint32_t tr = 0u; tr < 16u; tr++) {
                        const uint8_t *qr = ws->tile_q + tr * 16u;
                        const float *xr = x_rot + c0;
                        float s = 0.0f;
                        for (uint32_t tc = 0u; tc < 16u; tc++) {
                            s += ((float)qr[tc] - centre) * xr[tc];
                        }
                        row_acc[tr] += s;
                    }
                }
            }
            if (use_a8 && prev_blk != 0xFFFFFFFFu) {
                float sc = a8_sc[prev_blk];
                for (uint32_t tr = 0u; tr < 16u; tr++) {
                    row_acc[tr] += sc * (float)row_blk_i32[tr];
                }
            }
            uint32_t rg_base = (t0 + lane) << 4;
            if (use_a8) {
                float cdot = centre * sc_sum_a;
                for (uint32_t tr = 0u; tr < 16u; tr++) {
                    uint32_t rg = rg_base + tr;
                    out[rg] = s_row[rg] * unit * (row_acc[tr] - cdot);
                }
            } else {
                for (uint32_t tr = 0u; tr < 16u; tr++) {
                    uint32_t rg = rg_base + tr;
                    out[rg] = s_row[rg] * unit * row_acc[tr];
                }
            }
        }
    }
}

static inline uint32_t fitq_stream_prefetch_bytes(
    uint32_t code_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t cap
) {
    uint32_t total = 0u;
    if (code_id == FITQ_PLAIN8_CODE_ID) {
        total = rows * cols;
    } else if (code_id < 15u) {
        uint32_t nt_n = (rows + 15u) >> 4;
        uint32_t nt_k = (cols + 15u) >> 4;
        total = nt_n * nt_k * (uint32_t)g_fitq_codes[code_id].words_per_tile * 4u;
    }
    return (total < cap) ? total : cap;
}

static __attribute__((noinline)) void fitq_transpose_16x32_pingpong(
    HVX_Vector * __restrict a,
    HVX_Vector * __restrict b
) {
    for (uint32_t i = 0u; i < 8u; i++) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(a[2u * i + 1u], a[2u * i], -4);
        b[i] = Q6_V_lo_W(p);
        b[8u + i] = Q6_V_hi_W(p);
    }
    for (uint32_t h = 0u; h < 2u; h++) {
        uint32_t base = h * 8u;
        for (uint32_t j = 0u; j < 4u; j++) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(b[base + 2u * j + 1u], b[base + 2u * j], -8);
            a[base + j] = Q6_V_lo_W(p);
            a[base + 4u + j] = Q6_V_hi_W(p);
        }
    }
    for (uint32_t q = 0u; q < 4u; q++) {
        uint32_t base = q * 4u;
        for (uint32_t j = 0u; j < 2u; j++) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(a[base + 2u * j + 1u], a[base + 2u * j], -16);
            b[base + j] = Q6_V_lo_W(p);
            b[base + 2u + j] = Q6_V_hi_W(p);
        }
    }
    for (uint32_t o = 0u; o < 8u; o++) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(b[2u * o + 1u], b[2u * o], -32);
        a[2u * o] = Q6_V_lo_W(p);
        a[2u * o + 1u] = Q6_V_hi_W(p);
    }
}

static __attribute__((noinline)) void fitq_hvx_tail_group(
    uint32_t code_id,
    uint32_t rem_tiles,
    uint32_t n_a8,
    uint32_t w_words,
    const uint32_t * __restrict tail_st,
    const float * __restrict s_row_tail,
    const uint32_t * __restrict xw,
    const float * __restrict a8_sc,
    float unit,
    float cdot,
    float * __restrict out_tail,
    HVX_Vector * __restrict acc,
    HVX_Vector * __restrict y_acc,
    HVX_Vector * __restrict y_lin,
    HVX_Vector * __restrict tail_buf
) {
    HVX_Vector v_zero = Q6_V_vzero();
    uint32_t rem_rows = rem_tiles << 4;
    for (uint32_t i = 0u; i < 16u; i++) y_acc[i] = v_zero;
    for (uint32_t b = 0u; b < n_a8; b++) {
        for (uint32_t i = 0u; i < 16u; i++) acc[i] = v_zero;
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t kt = (b << 3) + k;
            const uint32_t *src_kt = tail_st + (size_t)kt * w_words * rem_tiles;
            for (uint32_t w = 0u; w < w_words; w++) {
                uint32_t *dst_w = (uint32_t *)&tail_buf[w];
                __builtin_memcpy(dst_w, src_kt + (size_t)w * rem_tiles, (size_t)rem_tiles * sizeof(uint32_t));
                __builtin_memset(dst_w + rem_tiles, 0, (size_t)(32u - rem_tiles) * sizeof(uint32_t));
            }
            fitq_dispatch_dot_kt(code_id, tail_buf, xw + (size_t)b * 32u + (k << 2), 1u, acc);
        }
        fitq_block_epilogue(acc, a8_sc[b], 16u, y_acc);
    }
    fitq_transpose_16x32_pingpong(y_acc, y_lin);
    __builtin_memset(acc, 0, 16u * sizeof(HVX_Vector));
    __builtin_memcpy(acc, s_row_tail, (size_t)rem_rows * sizeof(float));
    fitq_row_epilogue(y_acc, acc, unit, cdot, 16u, y_lin);
    __builtin_memcpy(out_tail, y_lin, (size_t)rem_rows * sizeof(float));
}

static __attribute__((noinline)) void fitq_matvec_hvx_a8_ws(
    uint32_t code_id,
    uint32_t rows,
    uint32_t cols,
    const uint32_t * __restrict streams_hvx,
    const float * __restrict s_row,
    float unit,
    const float * __restrict x_rot,
    uint32_t use_a8,
    const int8_t * __restrict pre_a8_q,
    const float * __restrict pre_a8_sc,
    const int32_t * __restrict pre_a8_sum,
    float * __restrict out,
    fitq_thr_ws_t *ws
) {
    uint32_t b_a8 = fitq_a8_block_size(cols);
    uint32_t n_blocks = cols / b_a8;
    const int8_t *a8_q = pre_a8_q;
    const float *a8_sc = pre_a8_sc;
    const int32_t *a8_sum = pre_a8_sum;
    float sc_sum_a = 0.0f;

    if (use_a8) {
        if (!a8_q) {
            fitq_a8_quant_generic(x_rot, cols, ws->a8_q, ws->a8_sc, ws->a8_sum);
            a8_q = ws->a8_q;
            a8_sc = ws->a8_sc;
            a8_sum = ws->a8_sum;
        }
        for (uint32_t b = 0u; b < n_blocks; b++) {
            sc_sum_a += a8_sc[b] * (float)a8_sum[b];
        }
    }

    uint32_t nt_n = rows >> 4;
    uint32_t aligned_ok = (((uintptr_t)streams_hvx | (uintptr_t)s_row) & 127u) == 0u;
    if (code_id <= 14u && use_a8 && (cols & 127u) == 0u && (rows & 15u) == 0u && aligned_ok) {
        const fitq_code_meta_t *cm = &g_fitq_codes[code_id];
        uint32_t w_words = cm->words_per_tile;
        uint32_t nt_k = cols >> 4;
        uint32_t n_grp = nt_n >> 5;
        uint32_t rem_tiles = nt_n & 31u;
        uint32_t n_a8 = cols >> 7;
        uint32_t blk_vecs = 8u * w_words;
        uint32_t blk_bytes = blk_vecs * 128u;
        uint32_t grp_vecs = nt_k * w_words;
        uint32_t warm_b = (n_a8 < 2u) ? n_a8 : 2u;
        const uint32_t *xw = (const uint32_t *)a8_q;
        HVX_Vector v_zero = Q6_V_vzero();
        float cdot = cm->centre * sc_sum_a;

        if (n_grp > 0u && warm_b > 0u) {
            fitq_l2fetch_bytes(streams_hvx, warm_b * blk_bytes);
            l2fetch_1d(s_row, 2048u);
        }

        for (uint32_t grp = 0u; grp < n_grp; grp++) {
            const HVX_Vector *grp_st = (const HVX_Vector *)(streams_hvx + (size_t)grp * 32u * nt_k * w_words);
            for (uint32_t i = 0u; i < 16u; i++) ws->y_acc[i] = v_zero;

            for (uint32_t b = 0u; b < n_a8; b++) {
                if (b + 2u < n_a8) {
                    fitq_l2fetch_bytes(grp_st + (size_t)(b + 2u) * blk_vecs, blk_bytes);
                } else if ((b + 2u == n_a8 || (n_a8 == 1u && b == 0u)) && grp + 1u < n_grp) {
                    fitq_l2fetch_bytes(grp_st + (size_t)grp_vecs, warm_b * blk_bytes);
                    l2fetch_1d(s_row + (size_t)(grp + 1u) * 512u, 2048u);
                }
                for (uint32_t i = 0u; i < 16u; i++) ws->acc[i] = v_zero;
                fitq_dispatch_dot_blk(code_id, grp_st + (size_t)b * blk_vecs, xw + (size_t)b * 32u, ws->acc);
                fitq_block_epilogue(ws->acc, a8_sc[b], 16u, ws->y_acc);
            }

            fitq_transpose_16x32_pingpong(ws->y_acc, ws->y_lin);
            const HVX_Vector *sr_v = (const HVX_Vector *)(s_row + (size_t)grp * 512u);
            if ((((uintptr_t)(out + (size_t)grp * 512u)) & 127u) == 0u) {
                fitq_row_epilogue(ws->y_acc, sr_v, unit, cdot, 16u, (HVX_Vector *)(out + (size_t)grp * 512u));
            } else {
                fitq_row_epilogue(ws->y_acc, sr_v, unit, cdot, 16u, ws->y_lin);
                __builtin_memcpy(out + (size_t)grp * 512u, ws->y_lin, 512u * sizeof(float));
            }
        }
        if (rem_tiles != 0u) {
            const uint32_t *tail_st = streams_hvx + (size_t)(n_grp << 5) * nt_k * w_words;
            fitq_hvx_tail_group(
                code_id, rem_tiles, n_a8, w_words,
                tail_st, s_row + (size_t)n_grp * 512u, xw, a8_sc, unit, cdot,
                out + (size_t)n_grp * 512u,
                ws->acc, ws->y_acc, ws->y_lin, ws->tail_st
            );
        }
        return;
    }

    fitq_matvec_group_general(
        code_id, rows, cols, streams_hvx, s_row, unit, x_rot, use_a8, a8_q, a8_sc, sc_sum_a, out, ws
    );
}

static __attribute__((noinline)) void fitq_run_expert_blob(
    const uint8_t * __restrict rec,
    const float * __restrict x_in,
    const int8_t * __restrict shared_gu_q,
    const float * __restrict shared_gu_sc,
    const int32_t * __restrict shared_gu_sum,
    float * __restrict out,
    fitq_thr_ws_t *ws
) {
    const fitq_expert_hdr_t *hdr = (const fitq_expert_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    uint32_t hs = hdr->hs;
    uint32_t inter = hdr->inter;
    uint32_t gu_n = 2u * inter;

    const uint32_t *gu_streams = words + hdr->gu_streams_off_w;
    const float *gu_srow = (const float *)(words + hdr->gu_srow_off_w);
    const uint32_t *gu_in_signs = (hdr->gu_rot_in > 1u) ? (words + hdr->gu_in_signs_off_w) : NULL;
    const uint32_t *gu_out_signs = (hdr->gu_rot_out > 1u) ? (words + hdr->gu_out_signs_off_w) : NULL;

    const uint32_t *dn_streams = words + hdr->dn_streams_off_w;
    const float *dn_srow = (const float *)(words + hdr->dn_srow_off_w);
    const uint32_t *dn_in_signs = (hdr->dn_rot_in > 1u) ? (words + hdr->dn_in_signs_off_w) : NULL;
    const uint32_t *dn_out_signs = (hdr->dn_rot_out > 1u) ? (words + hdr->dn_out_signs_off_w) : NULL;

    uint32_t gu_use_a8 = hdr->gu_rot_in > 1u ? 1u : 0u;
    if (shared_gu_q && gu_use_a8) {
        fitq_matvec_hvx_a8_ws(
            hdr->gu_code_id, gu_n, hs, gu_streams, gu_srow,
            fitq_f32_from_bits(hdr->gu_unit_bits),
            NULL, 1u, shared_gu_q, shared_gu_sc, shared_gu_sum,
            ws->gu_out, ws
        );
    } else {
        uint32_t gu_pf = fitq_stream_prefetch_bytes(hdr->gu_code_id, gu_n, hs, 16384u);
        if (gu_pf > 0u) {
            uint32_t gu_sr_pf = (gu_n < 512u) ? (gu_n * 4u) : 2048u;
            l2fetch_1d(gu_streams, gu_pf);
            l2fetch_1d(gu_srow, gu_sr_pf);
        }
        fitq_fwht_transform_f32(x_in, ws->x_rot, hs, hdr->gu_rot_in, gu_in_signs, 0u, 1u);
        fitq_matvec_hvx_a8_ws(
            hdr->gu_code_id, gu_n, hs, gu_streams, gu_srow,
            fitq_f32_from_bits(hdr->gu_unit_bits),
            ws->x_rot, gu_use_a8, NULL, NULL, NULL,
            ws->gu_out, ws
        );
    }

    if (hdr->gu_rot_out > 1u) {
        fitq_fwht_transform_f32(ws->gu_out, ws->gu_out, inter, hdr->gu_rot_out, gu_out_signs, 0u, 0u);
        fitq_fwht_transform_f32(ws->gu_out + inter, ws->gu_out + inter, inter, hdr->gu_rot_out, gu_out_signs, inter, 0u);
    }

    uint32_t dn_pf = fitq_stream_prefetch_bytes(hdr->dn_code_id, hs, inter, 16384u);
    if (dn_pf > 0u) {
        uint32_t dn_sr_pf = (hs < 512u) ? (hs * 4u) : 2048u;
        l2fetch_1d(dn_streams, dn_pf);
        l2fetch_1d(dn_srow, dn_sr_pf);
    }

    uint32_t inter_v = inter >> 5;
    if ((inter & 31u) == 0u && (((uintptr_t)ws->gu_out) & 127u) == 0u) {
        HVX_Vector *gv = (HVX_Vector *)ws->gu_out;
        const HVX_Vector *uv = (const HVX_Vector *)(ws->gu_out + inter);
        for (uint32_t v = 0u; v < inter_v; v++) {
            gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[v]), uv[v]));
        }
    } else {
        for (uint32_t i = 0u; i < inter; i++) {
            float g = ws->gu_out[i];
            ws->gu_out[i] = dsp_silu_fast(g) * ws->gu_out[inter + i];
        }
    }

    uint32_t dn_use_a8 = hdr->dn_rot_in > 1u ? 1u : 0u;
    fitq_fwht_transform_f32(ws->gu_out, ws->dn_rot, inter, hdr->dn_rot_in, dn_in_signs, 0u, 1u);
    fitq_matvec_hvx_a8_ws(
        hdr->dn_code_id, hs, inter, dn_streams, dn_srow,
        fitq_f32_from_bits(hdr->dn_unit_bits),
        ws->dn_rot, dn_use_a8, NULL, NULL, NULL,
        out, ws
    );
    if (hdr->dn_rot_out > 1u) {
        fitq_fwht_transform_f32(out, out, hs, hdr->dn_rot_out, dn_out_signs, 0u, 0u);
    }
}

static inline size_t fitq_a8_tok_stride(uint32_t hs) {
    size_t q_b = (hs + 127u) & ~((size_t)127u);
    size_t n_blk = (size_t)fitq_a8_block_count(hs);
    size_t meta_b = (n_blk * 8u + 127u) & ~((size_t)127u);
    return q_b + meta_b;
}

static inline uint32_t fitq_shared_gu_check_single(const q2k_experts_job_t *jb) {
    if (jb->top_k == 0u) return 0u;
    const uint8_t *r0 = (const uint8_t *)(uintptr_t)jb->exp_dsp_va[0];
    if (!r0) return 0u;
    const fitq_expert_hdr_t *h0 = (const fitq_expert_hdr_t *)r0;
    if (h0->gu_rot_in <= 1u || (h0->hs & 127u) != 0u) return 0u;
    uint32_t sw = (h0->hs + 31u) >> 5;
    const uint32_t *s0 = ((const uint32_t *)r0) + h0->gu_in_signs_off_w;
    for (uint32_t k = 1u; k < jb->top_k; k++) {
        const uint8_t *rk = (const uint8_t *)(uintptr_t)jb->exp_dsp_va[k];
        if (!rk) return 0u;
        const fitq_expert_hdr_t *hk = (const fitq_expert_hdr_t *)rk;
        if (hk->gu_rot_in != h0->gu_rot_in || hk->hs != h0->hs) return 0u;
        const uint32_t *sk = ((const uint32_t *)rk) + hk->gu_in_signs_off_w;
        if (__builtin_memcmp(s0, sk, (size_t)sw * 4u) != 0) return 0u;
    }
    return 1u;
}

#define FITQ_SHARED_GU_OFF (256u * 1024u)

static __attribute__((noinline)) void run_fitq_experts_slice(uint32_t tid) {
    q2k_experts_job_t *jb = &g_ctx.q2k_job;
    uint32_t top_k = jb->top_k;
    if (top_k == 0u) return;
    fitq_thr_ws_t ws;
    fitq_bind_thr_ws(tid, &ws);

    const int8_t *sh_q = NULL;
    const float *sh_sc = NULL;
    const int32_t *sh_sum = NULL;
    if (jb->up_is_q4k != 0u) {
        uint8_t *sh_base = g_l2_scratch + FITQ_SHARED_GU_OFF;
        sh_q   = (const int8_t *)(sh_base + 0u);
        sh_sc  = (const float *)(sh_base + 2048u);
        sh_sum = (const int32_t *)(sh_base + 2176u);
    }

    for (;;) {
        uint32_t k = __atomic_fetch_add(&g_ctx.q2g_batch_job.next_group, 1u, __ATOMIC_RELAXED);
        if (k >= top_k) break;
        const uint8_t *rec = (const uint8_t *)(uintptr_t)jb->exp_dsp_va[k];
        uint32_t slot = jb->exp_slot[k];
        jb->exp_w_base[slot] = jb->top_w[k];
        fitq_run_expert_blob(
            rec, g_q4_mixed_in, sh_q, sh_sc, sh_sum,
            jb->exp_out_base + (size_t)slot * jb->hs, &ws
        );
    }
}

#define FITQ_BATCH_L2_OFF       (256u * 1024u)
#define FITQ_BATCH_L2_THR_BYTES (128u * 1024u)
#define FITQ_BATCH_META_END     6144u
#define FITQ_BATCH_DATA_BYTES   (FITQ_BATCH_L2_THR_BYTES - FITQ_BATCH_META_END)
#define FITQ_BATCH_MAX_M_VTCM   32u
#define FITQ_BATCH_MAX_M_L2     8u
_Static_assert(FITQ_BATCH_L2_OFF + (size_t)MAX_WORKERS * FITQ_BATCH_L2_THR_BYTES <= sizeof(g_l2_scratch), "FITQ batch L2 workspace exceeds g_l2_scratch");
_Static_assert(sizeof(void *) <= 8u, "pointer size exceeds FITQ batch metadata slot");
_Static_assert(64u * 128u + FITQ_BATCH_MAX_M_VTCM * 32u * 128u <= UDMA_THR_BUF_BYTES, "FITQ batch VTCM buffers exceed UDMA_THR_BUF_BYTES");

typedef struct {
    uint32_t        *x_kt;
    const uint32_t **xw_ptrs;
    const float    **sc_ptrs;
    float          **out_ptrs;
    float           *cdot;
    uint32_t        *tok_idx_b;
    uint32_t        *tok_k_b;
    float           *tok_w_b;
    float           *a8_sc_buf;
    int32_t         *a8_sum_buf;
    uint8_t         *data_l2;
    uint32_t         data_l2_bytes;
    uint8_t         *vtcm_thr;
    uint32_t         use_vtcm;
} fitq_batch_ws_t;

static inline void fitq_bind_batch_ws(uint32_t tid, fitq_batch_ws_t *bws) {
    uint8_t *base = g_l2_scratch + FITQ_BATCH_L2_OFF + (size_t)tid * FITQ_BATCH_L2_THR_BYTES;
    bws->x_kt       = (uint32_t *)(base + 0u);
    bws->xw_ptrs    = (const uint32_t **)(base + 512u);
    bws->sc_ptrs    = (const float **)(base + 768u);
    bws->out_ptrs   = (float **)(base + 1024u);
    bws->cdot       = (float *)(base + 1280u);
    bws->tok_idx_b  = (uint32_t *)(base + 1408u);
    bws->tok_k_b    = (uint32_t *)(base + 1536u);
    bws->tok_w_b    = (float *)(base + 1664u);
    bws->a8_sc_buf  = (float *)(base + 1792u);
    bws->a8_sum_buf = (int32_t *)(base + 3840u);
    bws->data_l2    = base + FITQ_BATCH_META_END;
    bws->data_l2_bytes = FITQ_BATCH_DATA_BYTES;
    if (g_ctx.vtcm_base != NULL && g_ctx.vtcm_bytes >= VTCM_UDMA_BUF_OFF + VTCM_UDMA_BUF_SIZE) {
        bws->vtcm_thr = (uint8_t *)g_ctx.vtcm_base + VTCM_UDMA_BUF_OFF + (size_t)tid * UDMA_THR_BUF_BYTES;
        bws->use_vtcm = 1u;
    } else {
        bws->vtcm_thr = NULL;
        bws->use_vtcm = 0u;
    }
}

static __attribute__((noinline)) void fitq_matvec_hvx_a8_batch(
    uint32_t code_id,
    uint32_t rows,
    uint32_t cols,
    const uint32_t * __restrict streams_hvx,
    const float * __restrict s_row,
    float unit,
    uint32_t m,
    HVX_Vector * __restrict q_kt,
    HVX_Vector * __restrict acc,
    HVX_Vector * __restrict y_acc,
    fitq_thr_ws_t *ws,
    fitq_batch_ws_t *bws
) {
    const fitq_code_meta_t *cm = &g_fitq_codes[code_id];
    uint32_t w_words = cm->words_per_tile;
    uint32_t nt_n = rows >> 4;
    uint32_t nt_k = cols >> 4;
    uint32_t n_grp = nt_n >> 5;
    uint32_t rem_tiles = nt_n & 31u;
    uint32_t n_a8 = cols >> 7;
    if (n_a8 == 0u) return;
    uint32_t blk_vecs = 8u * w_words;
    uint32_t blk_bytes = blk_vecs * 128u;
    uint32_t grp_vecs = nt_k * w_words;
    uint32_t warm_b = (n_a8 < 2u) ? n_a8 : 2u;
    uint32_t *x_kt = bws->x_kt;
    const uint32_t **xw_ptrs = bws->xw_ptrs;
    const float **sc_ptrs = bws->sc_ptrs;
    float **out_ptrs = bws->out_ptrs;
    const float *cdot = bws->cdot;

    if (n_grp > 0u) {
        fitq_l2fetch_bytes(streams_hvx, warm_b * blk_bytes);
        l2fetch_1d(s_row, 2048u);
    }

    for (uint32_t grp = 0u; grp < n_grp; grp++) {
        const HVX_Vector *grp_st = (const HVX_Vector *)(streams_hvx + (size_t)grp * 32u * nt_k * w_words);

        for (uint32_t b = 0u; b < n_a8; b++) {
            if (b + 2u < n_a8) {
                fitq_l2fetch_bytes(grp_st + (size_t)(b + 2u) * blk_vecs, blk_bytes);
            } else if ((b + 2u == n_a8 || (n_a8 == 1u && b == 0u)) && grp + 1u < n_grp) {
                fitq_l2fetch_bytes(grp_st + (size_t)grp_vecs, warm_b * blk_bytes);
                l2fetch_1d(s_row + (size_t)(grp + 1u) * 512u, 2048u);
            }
            const HVX_Vector *blk_st = grp_st + (size_t)b * blk_vecs;
            uint32_t x_off_b = b << 5;
            uint64_t *xd64 = (uint64_t *)__builtin_assume_aligned(x_kt, 128);
            FITQ_NO_UNROLL
            for (uint32_t k = 0u; k < 8u; k++) {
                uint32_t x_off = x_off_b + (k << 2);
                for (uint32_t j = 0u; j < m; j++) {
                    const uint64_t *xp64 = (const uint64_t *)(xw_ptrs[j] + x_off);
                    xd64[(size_t)j * 2u + 0u] = xp64[0];
                    xd64[(size_t)j * 2u + 1u] = xp64[1];
                }
                fitq_decode_kt_u8(code_id, blk_st + (size_t)k * w_words, q_kt);
                fitq_vrmpy_kt_batch(q_kt, x_kt, m, (k == 0u) ? 1u : 0u, acc);
            }
            uint32_t first_b = (b == 0u) ? 1u : 0u;
            for (uint32_t j = 0u; j < m; j++) {
                fitq_block_epilogue_strided(acc + j, m, sc_ptrs[j][b], first_b, y_acc + (size_t)j * 16u);
            }
        }

        const HVX_Vector *sr_v = (const HVX_Vector *)(s_row + (size_t)grp * 512u);
        for (uint32_t j = 0u; j < m; j++) {
            HVX_Vector *yj = y_acc + (size_t)j * 16u;
            fitq_transpose_16x32_pingpong(yj, ws->y_lin);
            float *out_j = out_ptrs[j] + (size_t)grp * 512u;
            if ((((uintptr_t)out_j) & 127u) == 0u) {
                fitq_row_epilogue(yj, sr_v, unit, cdot[j], 16u, (HVX_Vector *)out_j);
            } else {
                fitq_row_epilogue(yj, sr_v, unit, cdot[j], 16u, ws->y_lin);
                __builtin_memcpy(out_j, ws->y_lin, 512u * sizeof(float));
            }
        }
    }

    if (rem_tiles != 0u) {
        const uint32_t *tail_st = streams_hvx + (size_t)(n_grp << 5) * nt_k * w_words;
        uint32_t rem_rows = rem_tiles << 4;
        uint64_t *xd64 = (uint64_t *)__builtin_assume_aligned(x_kt, 128);
        for (uint32_t b = 0u; b < n_a8; b++) {
            uint32_t x_off_b = b << 5;
            FITQ_NO_UNROLL
            for (uint32_t k = 0u; k < 8u; k++) {
                uint32_t kt = (b << 3) + k;
                const uint32_t *src_kt = tail_st + (size_t)kt * w_words * rem_tiles;
                for (uint32_t w = 0u; w < w_words; w++) {
                    uint32_t *dst_w = (uint32_t *)&ws->tail_st[w];
                    __builtin_memcpy(dst_w, src_kt + (size_t)w * rem_tiles, (size_t)rem_tiles * sizeof(uint32_t));
                    __builtin_memset(dst_w + rem_tiles, 0, (size_t)(32u - rem_tiles) * sizeof(uint32_t));
                }
                uint32_t x_off = x_off_b + (k << 2);
                for (uint32_t j = 0u; j < m; j++) {
                    const uint64_t *xp64 = (const uint64_t *)(xw_ptrs[j] + x_off);
                    xd64[(size_t)j * 2u + 0u] = xp64[0];
                    xd64[(size_t)j * 2u + 1u] = xp64[1];
                }
                fitq_decode_kt_u8(code_id, ws->tail_st, q_kt);
                fitq_vrmpy_kt_batch(q_kt, x_kt, m, (k == 0u) ? 1u : 0u, acc);
            }
            uint32_t first_b = (b == 0u) ? 1u : 0u;
            for (uint32_t j = 0u; j < m; j++) {
                fitq_block_epilogue_strided(acc + j, m, sc_ptrs[j][b], first_b, y_acc + (size_t)j * 16u);
            }
        }
        __builtin_memset(ws->acc, 0, 16u * sizeof(HVX_Vector));
        __builtin_memcpy(ws->acc, s_row + (size_t)n_grp * 512u, (size_t)rem_rows * sizeof(float));
        for (uint32_t j = 0u; j < m; j++) {
            HVX_Vector *yj = y_acc + (size_t)j * 16u;
            fitq_transpose_16x32_pingpong(yj, ws->y_lin);
            fitq_row_epilogue(yj, ws->acc, unit, cdot[j], 16u, ws->y_lin);
            __builtin_memcpy(out_ptrs[j] + (size_t)n_grp * 512u, ws->y_lin, (size_t)rem_rows * sizeof(float));
        }
    }
}

static __attribute__((noinline)) void fitq_silu_mul_f32_hvx(
    HVX_Vector * __restrict gv,
    const HVX_Vector * __restrict uv,
    uint32_t inter_v
) {
    for (uint32_t v = 0u; v < inter_v; v++) {
        gv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_silu_fast(gv[v]), uv[v]));
    }
}

static __attribute__((noinline)) void fitq_direct_accum_add(
    uint32_t tok,
    float * __restrict shexp_out_b,
    const float * __restrict dn,
    float w,
    uint32_t hs
) {
    float *dst = shexp_out_b + (size_t)tok * hs;
    uint32_t *lk = &g_q4p_tok_lock[tok][0];
    for (;;) {
        while (__atomic_load_n(lk, __ATOMIC_RELAXED) != 0u) {
#ifdef __hexagon__
            __asm__ volatile("pause(#16)");
#endif
        }
        uint32_t expected = 0u;
        if (__atomic_compare_exchange_n(lk, &expected, 1u, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
            break;
        }
#ifdef __hexagon__
        __asm__ volatile("pause(#8)");
#endif
    }
    uint32_t hs_v = hs >> 5;
    if ((((uintptr_t)dst | (uintptr_t)dn) & 127u) == 0u) {
        HVX_Vector vw = hvx_splat_f32(w);
        const HVX_Vector *sv = (const HVX_Vector *)dn;
        HVX_Vector *dv = (HVX_Vector *)dst;
        for (uint32_t v = 0u; v < hs_v; v++) {
            dv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sv[v], vw), dv[v]));
        }
        for (uint32_t i = hs_v << 5; i < hs; i++) dst[i] += dn[i] * w;
    } else {
        for (uint32_t i = 0u; i < hs; i++) dst[i] += dn[i] * w;
    }
    (void)__atomic_exchange_n(lk, 0u, __ATOMIC_SEQ_CST);
}

static __attribute__((noinline)) uint32_t fitq_run_expert_blob_batch(
    const uint8_t * __restrict rec,
    uint32_t m_tot,
    uint32_t top_k,
    const uint8_t * __restrict a8_table,
    const float * __restrict x_in_base,
    float * __restrict exp_out_b,
    float * __restrict shexp_out_b,
    fitq_thr_ws_t *ws,
    fitq_batch_ws_t *bws
) {
    const fitq_expert_hdr_t *hdr = (const fitq_expert_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    uint32_t hs = hdr->hs;
    uint32_t inter = hdr->inter;
    uint32_t gu_n = 2u * inter;
    uint32_t direct_accum = (exp_out_b == NULL) ? 1u : 0u;
    const uint32_t *gu_streams = words + hdr->gu_streams_off_w;
    const float *gu_srow = (const float *)(words + hdr->gu_srow_off_w);
    const uint32_t *gu_in_signs = (hdr->gu_rot_in > 1u) ? (words + hdr->gu_in_signs_off_w) : NULL;
    const uint32_t *gu_out_signs = (hdr->gu_rot_out > 1u) ? (words + hdr->gu_out_signs_off_w) : NULL;
    const uint32_t *dn_streams = words + hdr->dn_streams_off_w;
    const float *dn_srow = (const float *)(words + hdr->dn_srow_off_w);
    const uint32_t *dn_in_signs = (hdr->dn_rot_in > 1u) ? (words + hdr->dn_in_signs_off_w) : NULL;
    const uint32_t *dn_out_signs = (hdr->dn_rot_out > 1u) ? (words + hdr->dn_out_signs_off_w) : NULL;

    uint32_t aligned_ok = (((uintptr_t)gu_streams | (uintptr_t)gu_srow | (uintptr_t)dn_streams | (uintptr_t)dn_srow) & 127u) == 0u;
    uint32_t eligible = (m_tot >= 2u)
        && (hdr->gu_code_id <= 14u)
        && (hdr->dn_code_id <= 14u)
        && (hdr->gu_rot_in > 1u)
        && (hdr->dn_rot_in > 1u)
        && ((hs & 127u) == 0u)
        && ((inter & 127u) == 0u)
        && ((gu_n & 15u) == 0u)
        && (hs <= 2048u)
        && (inter <= 2048u)
        && aligned_ok;

    size_t a8_stride = fitq_a8_tok_stride(hs);
    size_t q_b = (hs + 127u) & ~((size_t)127u);
    uint32_t n_blk_hs = hs >> 7;
    uint32_t n_blk_inter = inter >> 7;
    uint32_t use_shared_gu = (a8_table != NULL) ? 1u : 0u;

    uint32_t gu_n_bytes = (gu_n * 4u + 127u) & ~127u;
    uint32_t hs_bytes = (hs * 4u + 127u) & ~127u;
    uint32_t out_n_bytes = (direct_accum && hs_bytes > gu_n_bytes) ? hs_bytes : gu_n_bytes;
    uint32_t max_k = use_shared_gu ? inter : ((hs > inter) ? hs : inter);
    uint32_t a8_q_bytes = (max_k + 127u) & ~127u;
    uint32_t m_strip = 0u;
    if (eligible) {
        if (bws->use_vtcm) {
            uint32_t per_tok = out_n_bytes + a8_q_bytes;
            m_strip = (per_tok > 0u) ? (bws->data_l2_bytes / per_tok) : 0u;
            if (m_strip > FITQ_BATCH_MAX_M_VTCM) m_strip = FITQ_BATCH_MAX_M_VTCM;
        } else {
            uint32_t vec_fixed = 64u * 128u;
            uint32_t avail = (bws->data_l2_bytes > vec_fixed) ? (bws->data_l2_bytes - vec_fixed) : 0u;
            uint32_t per_tok = 32u * 128u + out_n_bytes + a8_q_bytes;
            m_strip = (per_tok > 0u) ? (avail / per_tok) : 0u;
            if (m_strip > FITQ_BATCH_MAX_M_L2) m_strip = FITQ_BATCH_MAX_M_L2;
        }
    }

    if (!eligible || m_strip < 2u) {
        return 0u;
    }

    float gu_unit = fitq_f32_from_bits(hdr->gu_unit_bits);
    float dn_unit = fitq_f32_from_bits(hdr->dn_unit_bits);
    float gu_centre = g_fitq_codes[hdr->gu_code_id].centre;
    float dn_centre = g_fitq_codes[hdr->dn_code_id].centre;
    uint32_t inter_v = inter >> 5;
    uint32_t j0 = 0u;

    while (j0 < m_tot) {
        uint32_t rem = m_tot - j0;
        if (rem < 2u) break;
        uint32_t mc = (rem > m_strip) ? m_strip : rem;
        if (m_strip >= 3u && rem > m_strip && rem - m_strip == 1u) {
            mc = m_strip - 1u;
        }

        HVX_Vector *q_kt;
        HVX_Vector *acc;
        HVX_Vector *y_acc;
        uint8_t *gu_out_batch;
        uint8_t *a8_q_batch;
        if (bws->use_vtcm) {
            q_kt  = (HVX_Vector *)(bws->vtcm_thr);
            acc   = q_kt + 64u;
            y_acc = acc + (size_t)mc * 16u;
            gu_out_batch = bws->data_l2;
            a8_q_batch   = gu_out_batch + (size_t)mc * out_n_bytes;
        } else {
            q_kt  = (HVX_Vector *)(bws->data_l2);
            acc   = q_kt + 64u;
            y_acc = acc + (size_t)mc * 16u;
            gu_out_batch = (uint8_t *)(y_acc + (size_t)mc * 16u);
            a8_q_batch   = gu_out_batch + (size_t)mc * out_n_bytes;
        }

        if (use_shared_gu) {
            for (uint32_t j = 0u; j < mc; j++) {
                uint32_t tok = bws->tok_idx_b[j0 + j];
                const uint8_t *aslot = a8_table + (size_t)tok * a8_stride;
                const float *sc = (const float *)(aslot + q_b);
                const int32_t *sm = (const int32_t *)(aslot + q_b + (size_t)n_blk_hs * 4u);
                float sc_sum = 0.0f;
                for (uint32_t b = 0u; b < n_blk_hs; b++) sc_sum += sc[b] * (float)sm[b];
                bws->xw_ptrs[j] = (const uint32_t *)aslot;
                bws->sc_ptrs[j] = sc;
                bws->out_ptrs[j] = (float *)(gu_out_batch + (size_t)j * out_n_bytes);
                bws->cdot[j] = gu_centre * sc_sum;
            }
        } else {
            for (uint32_t j = 0u; j < mc; j++) {
                uint32_t tok = bws->tok_idx_b[j0 + j];
                const float *xin = x_in_base + (size_t)tok * hs;
                fitq_fwht_transform_f32(xin, ws->x_rot, hs, hdr->gu_rot_in, gu_in_signs, 0u, 1u);
                int8_t *qj = (int8_t *)(a8_q_batch + (size_t)j * a8_q_bytes);
                float *sc = bws->a8_sc_buf + (size_t)j * 16u;
                int32_t *sm = bws->a8_sum_buf + (size_t)j * 16u;
                fitq_a8_quant_generic(ws->x_rot, hs, qj, sc, sm);
                float sc_sum = 0.0f;
                for (uint32_t b = 0u; b < n_blk_hs; b++) sc_sum += sc[b] * (float)sm[b];
                bws->xw_ptrs[j] = (const uint32_t *)qj;
                bws->sc_ptrs[j] = sc;
                bws->out_ptrs[j] = (float *)(gu_out_batch + (size_t)j * out_n_bytes);
                bws->cdot[j] = gu_centre * sc_sum;
            }
        }

        fitq_matvec_hvx_a8_batch(
            hdr->gu_code_id, gu_n, hs, gu_streams, gu_srow, gu_unit,
            mc, q_kt, acc, y_acc, ws, bws
        );

        for (uint32_t j = 0u; j < mc; j++) {
            float *gu_j = (float *)(gu_out_batch + (size_t)j * out_n_bytes);
            if (hdr->gu_rot_out > 1u) {
                fitq_fwht_transform_f32(gu_j, gu_j, inter, hdr->gu_rot_out, gu_out_signs, 0u, 0u);
                fitq_fwht_transform_f32(gu_j + inter, gu_j + inter, inter, hdr->gu_rot_out, gu_out_signs, inter, 0u);
            }
            fitq_silu_mul_f32_hvx((HVX_Vector *)gu_j, (const HVX_Vector *)(gu_j + inter), inter_v);
            fitq_fwht_transform_f32(gu_j, ws->dn_rot, inter, hdr->dn_rot_in, dn_in_signs, 0u, 1u);
            int8_t *qj = (int8_t *)(a8_q_batch + (size_t)j * a8_q_bytes);
            float *sc = bws->a8_sc_buf + (size_t)j * 16u;
            int32_t *sm = bws->a8_sum_buf + (size_t)j * 16u;
            fitq_a8_quant_generic(ws->dn_rot, inter, qj, sc, sm);
            float sc_sum = 0.0f;
            for (uint32_t b = 0u; b < n_blk_inter; b++) sc_sum += sc[b] * (float)sm[b];
            uint32_t tok = bws->tok_idx_b[j0 + j];
            uint32_t tk = bws->tok_k_b[j0 + j];
            bws->xw_ptrs[j] = (const uint32_t *)qj;
            bws->sc_ptrs[j] = sc;
            bws->out_ptrs[j] = direct_accum
                ? (float *)(gu_out_batch + (size_t)j * out_n_bytes)
                : (exp_out_b + ((size_t)tok * top_k + tk) * hs);
            bws->cdot[j] = dn_centre * sc_sum;
        }

        fitq_matvec_hvx_a8_batch(
            hdr->dn_code_id, hs, inter, dn_streams, dn_srow, dn_unit,
            mc, q_kt, acc, y_acc, ws, bws
        );

        if (hdr->dn_rot_out > 1u) {
            for (uint32_t j = 0u; j < mc; j++) {
                fitq_fwht_transform_f32(bws->out_ptrs[j], bws->out_ptrs[j], hs, hdr->dn_rot_out, dn_out_signs, 0u, 0u);
            }
        }
        if (direct_accum) {
            for (uint32_t j = 0u; j < mc; j++) {
                fitq_direct_accum_add(
                    bws->tok_idx_b[j0 + j], shexp_out_b, bws->out_ptrs[j], bws->tok_w_b[j0 + j], hs
                );
            }
        }
        j0 += mc;
    }
    return j0;
}

static __attribute__((noinline)) void run_fitq_prequant_b_slice(uint32_t tid) {
    const float *mixed_in_b = g_ctx.fitq_prequant_job.mixed_in_b;
    uint8_t *a8_dst = g_ctx.fitq_prequant_job.a8_dst;
    const uint32_t *in_signs = g_ctx.fitq_prequant_job.in_signs;
    uint32_t batch = g_ctx.fitq_prequant_job.batch;
    uint32_t hs = g_ctx.fitq_prequant_job.hs;
    uint32_t rot_in = g_ctx.fitq_prequant_job.rot_in;
    size_t a8_stride = (size_t)g_ctx.fitq_prequant_job.a8_stride;
    size_t q_b = (hs + 127u) & ~((size_t)127u);
    uint32_t n_blk = fitq_a8_block_count(hs);
    uint32_t nt = g_ctx.n_threads;

    fitq_thr_ws_t ws;
    fitq_bind_thr_ws(tid, &ws);
    for (uint32_t t = tid; t < batch; t += nt) {
        fitq_fwht_transform_f32(mixed_in_b + (size_t)t * hs, ws.x_rot, hs, rot_in, in_signs, 0u, 1u);
        uint8_t *aslot = a8_dst + (size_t)t * a8_stride;
        fitq_a8_quant_generic(
            ws.x_rot, hs,
            (int8_t *)aslot,
            (float *)(aslot + q_b),
            (int32_t *)(aslot + q_b + (size_t)n_blk * 4u)
        );
    }
}

static const uint8_t *g_fitq_batch_skip_mask = NULL;

static __attribute__((noinline)) void run_fitq_experts_batch_slice(uint32_t tid) {
    q2g_experts_batch_job_t *jb = &g_ctx.q2g_batch_job;
    uint32_t n_groups = jb->n_groups;
    uint32_t batch = jb->batch;
    uint32_t top_k = jb->top_k;
    uint32_t hs = jb->hs;
    uint32_t shared_gu = jb->is_g64;
    size_t a8_stride = fitq_a8_tok_stride(hs);
    size_t q_b = (hs + 127u) & ~((size_t)127u);
    uint32_t n_blk = fitq_a8_block_count(hs);
    const uint8_t *skip_mask = g_fitq_batch_skip_mask;

    fitq_thr_ws_t ws;
    fitq_bind_thr_ws(tid, &ws);
    fitq_batch_ws_t bws;
    fitq_bind_batch_ws(tid, &bws);

    for (;;) {
        uint32_t g = __atomic_fetch_add(&jb->next_group, 1u, __ATOMIC_RELAXED);
        if (g >= n_groups) break;
        if (skip_mask && skip_mask[g]) continue;
        const qwen4_exp_group_t *grp = &jb->groups[g];
        uint32_t m_tot = grp->n_toks;
        if (m_tot == 0u || m_tot > Q4_PREFILL_MAX_B || m_tot > batch || grp->exp_dsp_va == 0u) continue;
        const uint8_t *rec = (const uint8_t *)(uintptr_t)grp->exp_dsp_va;

        uint32_t valid = 0u;
        uint32_t direct_accum = (jb->exp_out_b == NULL) ? 1u : 0u;
        for (uint32_t j = 0u; j < m_tot; j++) {
            uint32_t tok = (uint32_t)grp->tok_idx[j] | (((uint32_t)grp->tok_k[j] & 0xF0u) << 4);
            uint32_t tk  = (uint32_t)grp->tok_k[j] & 0x0Fu;
            if (tok >= batch || tk >= top_k) continue;
            if (!direct_accum) {
                jb->exp_w_b[(size_t)tok * 16u + tk] = grp->tok_w[j];
            }
            bws.tok_idx_b[valid] = tok;
            bws.tok_k_b[valid] = tk;
            bws.tok_w_b[valid] = grp->tok_w[j];
            valid++;
        }
        if (valid == 0u) continue;
        uint32_t done = 0u;
        if (valid >= 2u) {
            done = fitq_run_expert_blob_batch(
                rec, valid, top_k, shared_gu ? jb->q2g_table : NULL,
                (const float *)jb->q3g_table, jb->exp_out_b, jb->shexp_out_b, &ws, &bws
            );
        }
        for (uint32_t j = done; j < valid; j++) {
            uint32_t tok = bws.tok_idx_b[j];
            uint32_t tk = bws.tok_k_b[j];
            float *d_out = direct_accum
                ? ws.x_rot
                : (jb->exp_out_b + ((size_t)tok * top_k + tk) * hs);
            if (shared_gu && jb->q2g_table) {
                const uint8_t *aslot = jb->q2g_table + (size_t)tok * a8_stride;
                fitq_run_expert_blob(
                    rec, NULL,
                    (const int8_t *)aslot,
                    (const float *)(aslot + q_b),
                    (const int32_t *)(aslot + q_b + n_blk * 4u),
                    d_out, &ws
                );
            } else {
                const float *xin = ((const float *)jb->q3g_table) + (size_t)tok * hs;
                fitq_run_expert_blob(rec, xin, NULL, NULL, NULL, d_out, &ws);
            }
            if (direct_accum) {
                fitq_direct_accum_add(tok, jb->shexp_out_b, d_out, bws.tok_w_b[j], hs);
            }
        }
    }
}

typedef struct __attribute__((aligned(128))) {
    HVX_Vector acc[16];
    HVX_Vector y_acc[16];
    HVX_Vector y_lin[16];
    HVX_Vector tail_st[48];
    uint32_t   fw_tmp[64];
    uint32_t   tile_words[64];
    uint8_t    tile_q[256];
} fitq_dense_thr_ws_t;

static float               g_fitq_dense_x_rot[FITQ_DENSE_MAX_DIM]      __attribute__((aligned(128)));
static int8_t              g_fitq_dense_a8_q[FITQ_DENSE_MAX_DIM]       __attribute__((aligned(128)));
static float               g_fitq_dense_a8_sc[1024]                    __attribute__((aligned(128)));
static int32_t             g_fitq_dense_a8_sum[1024]                   __attribute__((aligned(128)));
static fitq_dense_thr_ws_t g_fitq_dense_thr_ws[MAX_WORKERS]            __attribute__((aligned(128)));

static __attribute__((noinline)) void run_fitq_dense_gemv_slice(uint32_t tid) {
    const uint32_t code_id = g_ctx.fitq_dense_job.code_id;
    const uint32_t rows = g_ctx.fitq_dense_job.rows;
    const uint32_t cols = g_ctx.fitq_dense_job.cols;
    const uint32_t use_a8 = g_ctx.fitq_dense_job.use_a8;
    const uint32_t * __restrict streams = g_ctx.fitq_dense_job.streams;
    const float * __restrict s_row = g_ctx.fitq_dense_job.s_row;
    const float * __restrict x_rot = g_ctx.fitq_dense_job.x_rot;
    const int8_t * __restrict a8_q = g_ctx.fitq_dense_job.a8_q;
    const float * __restrict a8_sc = g_ctx.fitq_dense_job.a8_sc;
    const float unit = g_ctx.fitq_dense_job.unit;
    const float sc_sum_a = g_ctx.fitq_dense_job.sc_sum_a;
    float * __restrict out = g_ctx.fitq_dense_job.out;
    fitq_dense_thr_ws_t *ws = &g_fitq_dense_thr_ws[tid];
    uint32_t nt = g_ctx.n_threads;

    if (code_id <= 14u && use_a8 && (cols & 127u) == 0u && (rows & 15u) == 0u
        && (((uintptr_t)streams | (uintptr_t)s_row) & 127u) == 0u) {
        const fitq_code_meta_t *cm = &g_fitq_codes[code_id];
        uint32_t w_words = cm->words_per_tile;
        uint32_t nt_n = rows >> 4;
        uint32_t nt_k = cols >> 4;
        uint32_t n_grp = nt_n >> 5;
        uint32_t rem_tiles = nt_n & 31u;
        uint32_t total_grp = n_grp + (rem_tiles ? 1u : 0u);
        uint32_t n_a8 = cols >> 7;
        uint32_t blk_vecs = 8u * w_words;
        uint32_t blk_bytes = blk_vecs * 128u;
        uint32_t warm_b = (n_a8 < 2u) ? n_a8 : 2u;
        const uint32_t *xw = (const uint32_t *)a8_q;
        HVX_Vector v_zero = Q6_V_vzero();
        float cdot = cm->centre * sc_sum_a;

        for (uint32_t grp = tid; grp < total_grp; grp += nt) {
            if (grp < n_grp) {
                const HVX_Vector *grp_st = (const HVX_Vector *)(streams + (size_t)grp * 32u * nt_k * w_words);
                if (warm_b > 0u) {
                    fitq_l2fetch_bytes(grp_st, warm_b * blk_bytes);
                    l2fetch_1d(s_row + (size_t)grp * 512u, 2048u);
                }
                for (uint32_t i = 0u; i < 16u; i++) ws->y_acc[i] = v_zero;
                for (uint32_t b = 0u; b < n_a8; b++) {
                    if (b + 2u < n_a8) {
                        fitq_l2fetch_bytes(grp_st + (size_t)(b + 2u) * blk_vecs, blk_bytes);
                    }
                    for (uint32_t i = 0u; i < 16u; i++) ws->acc[i] = v_zero;
                    fitq_dispatch_dot_blk(code_id, grp_st + (size_t)b * blk_vecs, xw + (size_t)b * 32u, ws->acc);
                    fitq_block_epilogue(ws->acc, a8_sc[b], 16u, ws->y_acc);
                }
                fitq_transpose_16x32_pingpong(ws->y_acc, ws->y_lin);
                const HVX_Vector *sr_v = (const HVX_Vector *)(s_row + (size_t)grp * 512u);
                if ((((uintptr_t)(out + (size_t)grp * 512u)) & 127u) == 0u) {
                    fitq_row_epilogue(ws->y_acc, sr_v, unit, cdot, 16u, (HVX_Vector *)(out + (size_t)grp * 512u));
                } else {
                    fitq_row_epilogue(ws->y_acc, sr_v, unit, cdot, 16u, ws->y_lin);
                    __builtin_memcpy(out + (size_t)grp * 512u, ws->y_lin, 512u * sizeof(float));
                }
            } else {
                const uint32_t *tail_st = streams + (size_t)(n_grp << 5) * nt_k * w_words;
                fitq_hvx_tail_group(
                    code_id, rem_tiles, n_a8, w_words,
                    tail_st, s_row + (size_t)n_grp * 512u, xw, a8_sc, unit, cdot,
                    out + (size_t)n_grp * 512u,
                    ws->acc, ws->y_acc, ws->y_lin, ws->tail_st
                );
            }
        }
        return;
    }

    uint32_t b_a8 = fitq_a8_block_size(cols);
    uint32_t n_blocks = cols / b_a8;

    if (code_id == FITQ_PLAIN8_CODE_ID) {
        const uint8_t *u8 = (const uint8_t *)streams;
        float centre = 128.0f;
        float cdot = centre * sc_sum_a;
        if (use_a8) {
            for (uint32_t r = tid; r < rows; r += nt) {
                const uint8_t *rb = u8 + (size_t)r * cols;
                float acc_f = 0.0f;
                for (uint32_t blk = 0u; blk < n_blocks; blk++) {
                    uint32_t c0 = blk * b_a8;
                    int32_t d = 0;
                    for (uint32_t c = 0u; c < b_a8; c++) {
                        d += (int32_t)rb[c0 + c] * (int32_t)a8_q[c0 + c];
                    }
                    acc_f += a8_sc[blk] * (float)d;
                }
                out[r] = s_row[r] * (acc_f - cdot);
            }
        } else {
            for (uint32_t r = tid; r < rows; r += nt) {
                const uint8_t *rb = u8 + (size_t)r * cols;
                float sum = 0.0f;
                for (uint32_t c = 0u; c < cols; c++) {
                    sum += ((float)rb[c] - centre) * x_rot[c];
                }
                out[r] = s_row[r] * sum;
            }
        }
        return;
    }

    if (code_id >= 15u) return;

    const fitq_code_meta_t *cm = &g_fitq_codes[code_id];
    uint32_t nt_n = rows >> 4;
    uint32_t nt_k = cols >> 4;
    uint32_t w_words = cm->words_per_tile;
    float centre = cm->centre;
    float cdot = centre * sc_sum_a;

    for (uint32_t tg = tid; tg < nt_n; tg += nt) {
        uint32_t t0 = tg & ~31u;
        uint32_t lane = tg & 31u;
        uint32_t g_tiles = (nt_n - t0 < 32u) ? (nt_n - t0) : 32u;
        size_t grp_word_off = (size_t)t0 * nt_k * w_words;

        float row_acc[16];
        int32_t row_blk_i32[16];
        for (uint32_t tr = 0u; tr < 16u; tr++) {
            row_acc[tr] = 0.0f;
            row_blk_i32[tr] = 0;
        }
        uint32_t prev_blk = 0xFFFFFFFFu;

        for (uint32_t kt = 0u; kt < nt_k; kt++) {
            uint32_t c0 = kt << 4;
            uint32_t blk = c0 / b_a8;
            if (use_a8 && blk != prev_blk) {
                if (prev_blk != 0xFFFFFFFFu) {
                    float sc = a8_sc[prev_blk];
                    for (uint32_t tr = 0u; tr < 16u; tr++) {
                        row_acc[tr] += sc * (float)row_blk_i32[tr];
                        row_blk_i32[tr] = 0;
                    }
                }
                prev_blk = blk;
            }
            for (uint32_t w = 0u; w < w_words; w++) {
                ws->tile_words[w] = streams[grp_word_off + ((size_t)kt * w_words + w) * g_tiles + lane];
            }
            fitq_decode_tile_q_scalar(code_id, ws->tile_words, ws->tile_q, ws->fw_tmp);
            if (use_a8) {
                for (uint32_t tr = 0u; tr < 16u; tr++) {
                    const uint8_t *qr = ws->tile_q + tr * 16u;
                    const int8_t *xr = a8_q + c0;
                    int32_t d = 0;
                    for (uint32_t tc = 0u; tc < 16u; tc++) {
                        d += (int32_t)qr[tc] * (int32_t)xr[tc];
                    }
                    row_blk_i32[tr] += d;
                }
            } else {
                for (uint32_t tr = 0u; tr < 16u; tr++) {
                    const uint8_t *qr = ws->tile_q + tr * 16u;
                    const float *xr = x_rot + c0;
                    float s = 0.0f;
                    for (uint32_t tc = 0u; tc < 16u; tc++) {
                        s += ((float)qr[tc] - centre) * xr[tc];
                    }
                    row_acc[tr] += s;
                }
            }
        }
        if (use_a8 && prev_blk != 0xFFFFFFFFu) {
            float sc = a8_sc[prev_blk];
            for (uint32_t tr = 0u; tr < 16u; tr++) {
                row_acc[tr] += sc * (float)row_blk_i32[tr];
            }
        }
        uint32_t rg_base = tg << 4;
        if (use_a8) {
            for (uint32_t tr = 0u; tr < 16u; tr++) {
                uint32_t rg = rg_base + tr;
                out[rg] = s_row[rg] * unit * (row_acc[tr] - cdot);
            }
        } else {
            for (uint32_t tr = 0u; tr < 16u; tr++) {
                uint32_t rg = rg_base + tr;
                out[rg] = s_row[rg] * unit * row_acc[tr];
            }
        }
    }
}

static __attribute__((noinline)) void run_fitq_dense_fwht_out_slice(uint32_t tid) {
    float *out_b = g_ctx.fitq_fwht_out_job.out_b;
    const uint32_t *out_signs = g_ctx.fitq_fwht_out_job.out_signs;
    uint32_t rows = g_ctx.fitq_fwht_out_job.rows;
    uint32_t batch = g_ctx.fitq_fwht_out_job.batch;
    uint32_t rot_out = g_ctx.fitq_fwht_out_job.rot_out;
    uint32_t nt = g_ctx.n_threads;

    if (rot_out <= 1u || batch == 0u || rows == 0u) return;
    if ((rows % rot_out) == 0u) {
        uint32_t n_blk = rows / rot_out;
        uint32_t total = batch * n_blk;
        for (uint32_t idx = tid; idx < total; idx += nt) {
            uint32_t t = idx / n_blk;
            uint32_t b = idx - t * n_blk;
            uint32_t r0 = b * rot_out;
            float *dst = out_b + (size_t)t * rows + r0;
            fitq_fwht_transform_f32(dst, dst, rot_out, rot_out, out_signs, r0, 0u);
        }
    } else {
        for (uint32_t t = tid; t < batch; t += nt) {
            float *dst = out_b + (size_t)t * rows;
            fitq_fwht_transform_f32(dst, dst, rows, rot_out, out_signs, 0u, 0u);
        }
    }
}
