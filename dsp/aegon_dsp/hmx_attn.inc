// Clean-Room Hexagon v75 FP16 HMX Prefill GQA Attention for Q8_G32 KV Cache

// HMX provenance:
//   All HMX tile layouts and instruction sequences come exclusively from public
//   clean-room sources (no proprietary vendor SDK headers were read or used):
//   - FP16 HMX 32x32 tile layouts, activation/weight/output tile formats, and
//     bias tile scale 0x3c00: Qualcomm public Hexagon HMX Programmer's
//     Reference Manual 80-N2040-62 Rev AA.
//   - HMX execution primitives (`hmx_f16_mul_tiles`, `hmx_wait_tile`, op lock)
//     reused from `dsp/aegon_dsp/hmx_f16.inc` (upstream LLVM a3d24e4a,
//     Apache-2.0).

// Scope:
//   Gemma 4 prefill Method 13 HMX body (`run_gemma4_slab_batch_hmx_body`) with
//   Q8_G32 KV cache (`kv_fmt == KV_FMT_Q8`), `batch >= 16`, HMX ready, and
//   `AEGON_HEXAGON_HMX_ATTN != 0`.
//
// Numeric bounds & FP16 precision notes:
//   1. Q normalization (per query row r): exact power-of-2 q_scale[r] = 2^(e_q + 1)
//      so max_d |Q_norm[r, d]| < 1.0 (in [0.5, 1.0) when non-zero).
//   2. K normalization (per KV chunk): scan valid Q8 scales sc[s, g] = f16(amax)
//      to find k_max_abs, pick exact power-of-2 k_chunk_scale = 2^(e_k + 2) so
//      sc_eff = f16(sc * 2^-(e_k + 2)) <= 0.5. Since |q| <= 127, every expanded
//      FP16 weight satisfies |K_norm[s, d]| <= 127 * 0.5 = 63.5.
//      Keeping `/ 127.0f` folded into the f32 score multiplier (rather than
//      multiplying sc_eff by 1/127 in FP16) avoids FP16 subnormal underflow on
//      quiet slots while still guaranteeing:
//        |S_norm[r, s]| = |sum_{d=0..hd-1} Q_norm[r, d] * K_norm[s, d]|
//                       <= hd * 1.0 * 63.5 <= 512 * 63.5 = 32512 < 65504 (FP16 max).
//      True f32 score: s = S_norm * (q_scale[r] * attn_scale * k_chunk_scale / 127.0f).
//   3. Effect of FP16 rounding of S on P = exp(s - m):
//      FP16 has 10 mantissa bits (eps_f16 = 2^-11 ~= 4.88e-4 relative rounding
//      error on S_norm). Since exp(s + ds) ~= exp(s) * (1 + ds), an absolute
//      score error |ds| <= 4.88e-4 * |s| induces a relative error of up to
//      ~4.88e-4 * |s| in P (e.g. <= 0.5% for |s| <= 10, ~2% for |s| = 40 on
//      sub-dominant entries; the maximum entry always has s - m = 0 -> P = 1).
//   4. V normalization (per KV chunk): pick exact power-of-2 v_chunk_scale =
//      2^(e_v + 3) so sc_eff = f16(sc * 2^-(e_v + 3)) <= 0.25 and
//      |V_norm[s, d]| <= 127 * 0.25 = 31.75. Since P[r, s] in [0, 1] and
//      chunk_len <= 1024:
//        |O_norm[r, d]| = |sum_{s=0..chunk_len-1} P[r, s] * V_norm[s, d]|
//                       <= 1024 * 1.0 * 31.75 = 32512 < 65504 (FP16 max).
//      Output accumulation multiplies O_norm by (v_chunk_scale / 127.0f) in f32
//      and writes directly into attn_b (0 extra output accumulation RAM).

#ifndef AEGON_HMX_ATTN_INC
#define AEGON_HMX_ATTN_INC

#define HMX_ATTN_MAX_Q_ROWS  1024u  // max queries per block (E2B full B=128 * G=8 = 1024)
#define HMX_ATTN_MAX_CHUNK   1024u  // max physical KV slots per chunk (32 tiles x 32 slots)

#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
// Test-only fault-injection counter for mid-attention HMX failure tests:
//   -1 = disabled; >= 0 = decrement per HMX attention chunk, abort when reaching 0.
static volatile int32_t g_hmx_attn_sim_fail_after = -1;
#endif

// Compact static BSS state for one query block (total ~28 KB, well under 1 MB;
// O_acc lives directly in attn_b inside g_prefill_l2, and K/V scratch reuses g_hmx_thr_scratch).
static float    g_hmx_attn_m[HMX_ATTN_MAX_Q_ROWS]        __attribute__((aligned(128)));
static float    g_hmx_attn_l[HMX_ATTN_MAX_Q_ROWS]        __attribute__((aligned(128)));
static float    g_hmx_attn_q_scale[HMX_ATTN_MAX_Q_ROWS]  __attribute__((aligned(128)));
static float    g_hmx_attn_alpha[HMX_ATTN_MAX_Q_ROWS]    __attribute__((aligned(128)));
static int32_t  g_hmx_attn_q_pos[HMX_ATTN_MAX_Q_ROWS]    __attribute__((aligned(128)));
static int32_t  g_hmx_attn_q_start[HMX_ATTN_MAX_Q_ROWS]  __attribute__((aligned(128)));
static int32_t  g_hmx_attn_slot_pos[HMX_ATTN_MAX_CHUNK]  __attribute__((aligned(128)));
static uint8_t  g_hmx_attn_active[HMX_ATTN_MAX_Q_ROWS]   __attribute__((aligned(128)));
static int32_t  g_hmx_attn_tile_min[HMX_ATTN_MAX_CHUNK / 32u]  __attribute__((aligned(128)));
static int32_t  g_hmx_attn_tile_max[HMX_ATTN_MAX_CHUNK / 32u]  __attribute__((aligned(128)));
static uint8_t  g_hmx_attn_tile_full[HMX_ATTN_MAX_CHUNK / 32u] __attribute__((aligned(128)));
static uint32_t g_hmx_attn_thr_max[MAX_WORKERS][16] __attribute__((aligned(128))); // [tid][0]=k_max_h, [tid][1]=v_max_h
_Static_assert((HMX_ATTN_MAX_Q_ROWS & 31u) == 0u && (HMX_ATTN_MAX_CHUNK & 31u) == 0u, "HMX attention block/chunk limits must be multiples of 32");
_Static_assert(HMX_ATTN_MAX_CHUNK / 32u <= sizeof(((hmx_thr_scratch_t *)0)->trans_a) / sizeof(HVX_Vector), "HMX_ATTN_MAX_CHUNK tiles exceed hmx_thr_scratch_t.trans_a");
_Static_assert(HMX_ATTN_MAX_CHUNK / 32u <= sizeof(((hmx_thr_scratch_t *)0)->trans_b) / sizeof(HVX_Vector), "HMX_ATTN_MAX_CHUNK tiles exceed hmx_thr_scratch_t.trans_b");
_Static_assert(sizeof(g_hmx_attn_thr_max[0]) == 64u, "g_hmx_attn_thr_max row stride must be 64B cache line to avoid false sharing");

typedef struct {
    const float    *q_buf;       // [batch, n_heads, hd]
    float          *attn_out;    // [batch, n_heads, hd]
    const int8_t   *kv_k_q;      // [cap, hd] for active kvh
    const uint16_t *kv_k_sc;     // [cap, kd] for active kvh
    const int8_t   *kv_v_q;      // [cap, hd] for active kvh
    const uint16_t *kv_v_sc;     // [cap, kd] for active kvh
    uint32_t        batch;
    uint32_t        n_heads;
    uint32_t        G;           // n_heads / n_kv
    uint32_t        kvh;
    uint32_t        hd;
    uint32_t        kd;          // hd / 32
    uint32_t        q_dim;       // n_heads * hd
    uint32_t        m_off;       // starting query index in [0..batch*G)
    uint32_t        m_blk;       // query rows in this block (<= HMX_ATTN_MAX_Q_ROWS)
    uint32_t        na;          // ceil(m_blk / 32)
    uint32_t        chunk_s0;    // starting physical slot of current chunk
    uint32_t        chunk_len;   // valid physical slots in [chunk_s0, chunk_s0 + chunk_len)
    uint32_t        nt;          // ceil(chunk_len / 32)
    uint32_t        is_last_chunk;
    int32_t         chunk_min_pos;
    int32_t         chunk_max_pos;
    uint32_t        chunk_all_full; // 1 iff chunk_len == nt * 32 and all slots in chunk have pos >= 0
    float           attn_scale;
    int32_t         k_exp_shift; // exact power-of-2 exponent shift for K scales (inv_k = 2^k_exp_shift)
    float           k_score_mul; // k_chunk_scale / 127.0f
    int32_t         v_exp_shift; // exact power-of-2 exponent shift for V scales (inv_v = 2^v_exp_shift)
    float           v_out_scale; // v_chunk_scale / 127.0f

    // VTCM pointers (2 KB aligned inside g_hmx.vtcm_base)
    uint8_t        *bias_vtcm;
    uint8_t        *q_vtcm;      // [na][kd] tiles
    uint8_t        *kv_vtcm;     // [nt][kd] K tiles, overlaid with [kd][nt] V tiles
    uint8_t        *sp_vtcm;     // [na][nt] S tiles -> P tiles in place
    uint8_t        *o_vtcm;      // [na][kd] O_chunk tiles
} hmx_attn_job_t;

static hmx_attn_job_t g_hmx_attn_job __attribute__((aligned(128)));

// Exact power-of-2 scale from positive max_abs:
//   returns fwd = 2^(exp + extra_exp), *out_exp_shift = -(exp + extra_exp)
//   so max_abs * 2^(*out_exp_shift) in [2^(-extra_exp), 2^(1 - extra_exp)).
static inline float hmx_attn_pow2_scale(float max_abs, int32_t extra_exp, int32_t *out_exp_shift) {
    union { float f; uint32_t u; } v = { max_abs };
    uint32_t max_u = v.u & 0x7fffffffu;
    uint32_t biased_exp = (max_u >> 23) & 0xffu;
    if (max_u == 0u || biased_exp == 0xffu) {
        *out_exp_shift = 0;
        return 1.0f;
    }
    int32_t exp;
    if (biased_exp == 0u) {
        uint32_t m = max_u & 0x7fffffu;
        exp = -126;
        while ((m & 0x400000u) == 0u) { m <<= 1; exp--; }
    } else {
        exp = (int32_t)biased_exp - 127;
    }
    int32_t e_scale = exp + extra_exp;
    if (e_scale > 126)  e_scale = 126;
    if (e_scale < -125) e_scale = -125;

    union { uint32_t u; float f; } fwd;
    fwd.u = (uint32_t)(e_scale + 127) << 23;
    *out_exp_shift = -e_scale;
    return fwd.f;
}

static inline float hmx_attn_reduce_max_f32(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    union { int32_t i; float f; } r;
    r.i = Q6_R_vextract_VR(v, 0);
    return r.f;
}

static inline uint32_t hmx_attn_reduce_or_u32(HVX_Vector v) {
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 4));
    return (uint32_t)Q6_R_vextract_VR(v, 0);
}

static inline float hmx_attn_f16_to_f32(uint16_t h) {
#ifdef __hexagon__
    // Exact IEEE-754 binary16 -> binary32 conversion (scalar, cold path for chunk max).
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int32_t shift = 0;
            while ((m & 0x400u) == 0u) { m <<= 1; shift++; }
            m &= 0x3ffu;
            u = s | ((uint32_t)(127 - 14 - shift) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        u = s | (0xffu << 23) | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    union { uint32_t u; float f; } r = { u };
    return r.f;
#else
    return emu_f16_to_f32(h);
#endif
}

// 64-lane pure-integer HVX exact IEEE-754 binary16 power-of-2 scaling with RNE rounding:
// Computes kv_f32_to_f16_rne(hmx_attn_f16_to_f32(raw) * 2^shift_p) bit-identically for every
// finite FP16 input (normals, subnormals, +0/-0) and Inf/NaN, completely immune to HVX FTZ.
static __attribute__((noinline)) HVX_Vector hmx_attn_scale_f16_pow2_v(
    HVX_Vector v_raw, int32_t shift_p
) {
    const HVX_Vector v_sign_mask = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const HVX_Vector v_mag_mask  = Q6_Vh_vsplat_R(0x7fff);
    const HVX_Vector v_m_mask    = Q6_Vh_vsplat_R(0x03ff);
    const HVX_Vector v_imp1      = Q6_Vh_vsplat_R(0x0400);
    const HVX_Vector v_zero      = Q6_V_vzero();
    const HVX_Vector v_one       = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_five      = Q6_Vh_vsplat_R(5);
    const HVX_Vector v_ten       = Q6_Vh_vsplat_R(10);
    const HVX_Vector v_eleven    = Q6_Vh_vsplat_R(11);
    const HVX_Vector v_neg10     = Q6_Vh_vsplat_R(-10);
    const HVX_Vector v_30        = Q6_Vh_vsplat_R(30);
    const HVX_Vector v_31        = Q6_Vh_vsplat_R(31);
    const HVX_Vector v_inf       = Q6_Vh_vsplat_R(0x7c00);
    const HVX_Vector v_qnan      = Q6_Vh_vsplat_R(0x7e00);
    const HVX_Vector v_p         = Q6_Vh_vsplat_R(shift_p);

    HVX_Vector v_sign = Q6_V_vand_VV(v_raw, v_sign_mask);
    HVX_Vector v_mag  = Q6_V_vand_VV(v_raw, v_mag_mask);
    HVX_Vector v_e    = Q6_Vuh_vlsr_VuhR(v_mag, 10);
    HVX_Vector v_m    = Q6_V_vand_VV(v_mag, v_m_mask);

    HVX_VectorPred q_zero = Q6_Q_vcmp_eq_VhVh(v_mag, v_zero);
    HVX_VectorPred q_sub  = Q6_Q_vcmp_eq_VhVh(v_e, v_zero);
    HVX_VectorPred q_spec = Q6_Q_vcmp_eq_VhVh(v_e, v_31);

    // Normalize subnormals (e == 0, m in 1..1023 -> clz in 6..15 -> lsh = clz - 5 in 1..10).
    // Clamping lsh to [0, 10] keeps shift counts in [0, 15] on all lanes.
    HVX_Vector lsh_raw = Q6_Vh_vsub_VhVh(Q6_Vuh_vcl0_Vuh(v_mag), v_five);
    HVX_Vector lsh     = Q6_Vh_vmax_VhVh(v_zero, Q6_Vh_vmin_VhVh(v_ten, lsh_raw));
    HVX_Vector norm_m  = Q6_V_vmux_QVV(q_sub, Q6_Vh_vasl_VhVh(v_mag, lsh), Q6_V_vor_VV(v_m, v_imp1));
    HVX_Vector eff_e   = Q6_V_vmux_QVV(q_sub, Q6_Vh_vsub_VhVh(v_one, lsh), v_e);

    HVX_Vector new_e = Q6_Vh_vadd_VhVh(eff_e, v_p);

    // Normal regime (1 <= new_e <= 30)
    HVX_Vector mag_norm = Q6_V_vor_VV(Q6_Vh_vasl_VhR(new_e, 10), Q6_V_vand_VV(norm_m, v_m_mask));

    // Subnormal regime (-10 <= new_e <= 0 -> rsh = 1 - new_e in 1..11) with exact RNE.
    // Rounding up from 0x03ff produces 0x0400 (exact normal 2^-14) seamlessly.
    HVX_Vector rsh_raw = Q6_Vh_vsub_VhVh(v_one, new_e);
    HVX_Vector rsh     = Q6_Vh_vmax_VhVh(v_one, Q6_Vh_vmin_VhVh(v_eleven, rsh_raw));
    HVX_Vector q       = Q6_Vh_vasr_VhVh(norm_m, rsh);
    HVX_Vector half    = Q6_Vh_vasl_VhVh(v_one, Q6_Vh_vsub_VhVh(rsh, v_one));
    HVX_Vector sum     = Q6_Vh_vadd_VhVh(Q6_Vh_vadd_VhVh(norm_m, Q6_Vh_vsub_VhVh(half, v_one)), Q6_V_vand_VV(q, v_one));
    HVX_Vector mag_sub = Q6_Vh_vasr_VhVh(sum, rsh);

    HVX_VectorPred q_ge1   = Q6_Q_vcmp_gt_VhVh(new_e, v_zero);
    HVX_VectorPred q_ovf   = Q6_Q_vcmp_gt_VhVh(new_e, v_30);
    HVX_VectorPred q_under = Q6_Q_vcmp_gt_VhVh(v_neg10, new_e); // new_e <= -11

    HVX_Vector mag = Q6_V_vmux_QVV(
        q_ge1,
        Q6_V_vmux_QVV(q_ovf, v_inf, mag_norm),
        Q6_V_vmux_QVV(q_under, v_zero, mag_sub)
    );
    mag = Q6_V_vmux_QVV(q_zero, v_zero, mag);
    HVX_Vector mag_spec = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(v_m, v_zero), v_inf, v_qnan);
    mag = Q6_V_vmux_QVV(q_spec, mag_spec, mag);

    return Q6_V_vor_VV(v_sign, mag);
}

// Vectorized HVX max of finite FP16 magnitudes (< 0x7c00) over `count` contiguous uint16_t scales.
static __attribute__((noinline)) uint16_t hmx_attn_max_finite_f16_slice(
    const uint16_t * __restrict p, uint32_t count
) {
    const HVX_Vector v_abs_mask = Q6_Vh_vsplat_R(0x7fff);
    const HVX_Vector v_inf      = Q6_Vh_vsplat_R(0x7c00);
    const HVX_Vector v_zero     = Q6_V_vzero();
    HVX_Vector vmax = v_zero;

    uint32_t n_vec = count >> 6;
    if (count >= 256u) {
        l2fetch_1d(p, count * 2u);
    }
    if ((((uintptr_t)p) & 127u) == 0u) {
        const HVX_Vector *vp = (const HVX_Vector *)p;
        for (uint32_t i = 0u; i < n_vec; i++) {
            HVX_Vector mag = Q6_V_vand_VV(vp[i], v_abs_mask);
            HVX_VectorPred fin = Q6_Q_vcmp_gt_VhVh(v_inf, mag);
            vmax = Q6_Vuh_vmax_VuhVuh(vmax, Q6_V_vmux_QVV(fin, mag, v_zero));
        }
    } else {
        for (uint32_t i = 0u; i < n_vec; i++) {
            HVX_Vector mag = Q6_V_vand_VV(hvx_load_unaligned(p + (size_t)i * 64u), v_abs_mask);
            HVX_VectorPred fin = Q6_Q_vcmp_gt_VhVh(v_inf, mag);
            vmax = Q6_Vuh_vmax_VuhVuh(vmax, Q6_V_vmux_QVV(fin, mag, v_zero));
        }
    }

    vmax = Q6_Vuh_vmax_VuhVuh(vmax, Q6_V_vror_VR(vmax, 64));
    vmax = Q6_Vuh_vmax_VuhVuh(vmax, Q6_V_vror_VR(vmax, 32));
    vmax = Q6_Vuh_vmax_VuhVuh(vmax, Q6_V_vror_VR(vmax, 16));
    vmax = Q6_Vuh_vmax_VuhVuh(vmax, Q6_V_vror_VR(vmax, 8));
    vmax = Q6_Vuh_vmax_VuhVuh(vmax, Q6_V_vror_VR(vmax, 4));
    vmax = Q6_Vuh_vmax_VuhVuh(vmax, Q6_V_vror_VR(vmax, 2));
    uint16_t max_h = (uint16_t)(Q6_R_vextract_VR(vmax, 0) & 0xffffu);

    for (uint32_t i = n_vec << 6; i < count; i++) {
        uint16_t h = p[i] & 0x7fffu;
        if (h < 0x7c00u && h > max_h) max_h = h;
    }
    return max_h;
}

// 4-thread HVX scan of BOTH K and V chunk scales in a single dispatch.
static __attribute__((noinline)) void run_hmx_attn_scan_sc_slice(uint32_t tid) {
    const hmx_attn_job_t *j = &g_hmx_attn_job;
    uint32_t total = j->chunk_len * j->kd;
    uint32_t nt_thr = g_ctx.n_threads;
    uint32_t vecs_total = (total + 63u) >> 6;
    uint32_t vecs_per = (vecs_total + nt_thr - 1u) / nt_thr;
    uint32_t start = (tid * vecs_per) << 6;
    uint32_t end = start + (vecs_per << 6);
    if (start >= total) {
        g_hmx_attn_thr_max[tid][0] = 0u;
        g_hmx_attn_thr_max[tid][1] = 0u;
        return;
    }
    if (end > total) end = total;
    uint32_t cnt = end - start;
    size_t base_off = (size_t)j->chunk_s0 * j->kd + start;
    g_hmx_attn_thr_max[tid][0] = (uint32_t)hmx_attn_max_finite_f16_slice(j->kv_k_sc + base_off, cnt);
    g_hmx_attn_thr_max[tid][1] = (uint32_t)hmx_attn_max_finite_f16_slice(j->kv_v_sc + base_off, cnt);
}

// Find max finite positive FP16 scale across valid slots in [s0, s0 + chunk_len) using HVX.
static float hmx_attn_scan_chunk_max_sc(
    const uint16_t *sc_base, uint32_t s0, uint32_t chunk_len, uint32_t kd
) {
    uint16_t max_h = hmx_attn_max_finite_f16_slice(sc_base + (size_t)s0 * kd, chunk_len * kd);
    return hmx_attn_f16_to_f32(max_h);
}

// ============================================================================
// Stage 0: Pack Q [m_blk, hd] f32 -> FP16 HMX Activation Tiles [na][kd]
// ============================================================================
static __attribute__((noinline)) void run_hmx_attn_pack_q_slice(uint32_t tid) {
    const hmx_attn_job_t *j = &g_hmx_attn_job;
    const uint32_t total_pairs = j->na * 16u;
    const uint32_t kd = j->kd;
    const uint32_t hd = j->hd;
    const uint32_t G  = j->G;
    const uint32_t h0 = j->kvh * G;
    const uint32_t q_dim = j->q_dim;
    const HVX_Vector vz = Q6_V_vzero();

    for (uint32_t idx = tid; idx < total_pairs; idx += g_ctx.n_threads) {
        uint32_t ta = idx >> 4;
        uint32_t p  = idx & 15u;
        uint32_t r0 = ta * 32u + p * 2u;
        uint32_t r1 = r0 + 1u;
        HVX_Vector *dst_ta = (HVX_Vector *)(j->q_vtcm + (size_t)ta * kd * HMX_TILE_BYTES);

        if (r0 >= j->m_blk) {
            for (uint32_t d = 0u; d < kd; d++) dst_ta[(size_t)d * 16u + p] = vz;
            continue;
        }
        uint32_t gr0 = j->m_off + r0;
        uint32_t t0  = gr0 / G;
        uint32_t g0  = gr0 - t0 * G;
        const float *q0 = j->q_buf + (size_t)t0 * q_dim + (size_t)(h0 + g0) * hd;
        float inv0 = 1.0f;
        g_hmx_attn_q_scale[r0] = hmx_compute_row_pow2_scale(q0, hd, &inv0) * j->attn_scale;
        HVX_Vector v_inv0 = hvx_splat_f32(inv0);

        if (r1 >= j->m_blk) {
            const HVX_Vector *v0 = (const HVX_Vector *)q0;
            for (uint32_t d = 0u; d < kd; d++) {
                HVX_Vector s0 = Q6_Vqf32_vmpy_VsfVsf(v0[d], v_inv0);
                dst_ta[(size_t)d * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vz, s0));
            }
            continue;
        }

        uint32_t gr1 = j->m_off + r1;
        uint32_t t1  = gr1 / G;
        uint32_t g1  = gr1 - t1 * G;
        const float *q1 = j->q_buf + (size_t)t1 * q_dim + (size_t)(h0 + g1) * hd;
        float inv1 = 1.0f;
        g_hmx_attn_q_scale[r1] = hmx_compute_row_pow2_scale(q1, hd, &inv1) * j->attn_scale;
        HVX_Vector v_inv1 = hvx_splat_f32(inv1);

        const HVX_Vector *v0 = (const HVX_Vector *)q0;
        const HVX_Vector *v1 = (const HVX_Vector *)q1;
        for (uint32_t d = 0u; d < kd; d++) {
            HVX_Vector s0 = Q6_Vqf32_vmpy_VsfVsf(v0[d], v_inv0);
            HVX_Vector s1 = Q6_Vqf32_vmpy_VsfVsf(v1[d], v_inv1);
            dst_ta[(size_t)d * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(s1, s0));
        }
    }
}

// ============================================================================
// Stage 1a: Expand Q8_G32 K chunk -> FP16 HMX Weight Tiles [nt][kd]
// ============================================================================
// Transpose stages 1 & 2 for 32 slots x 128 bytes (4 groups of 32 i8 elements),
// zero-padding rows >= valid_o so no OOB reads occur on partial tail tiles.
static __attribute__((noinline)) void hmx_attn_k_stage12_128b(
    const int8_t * __restrict base,
    size_t row_stride,
    uint32_t valid_o,
    HVX_Vector * __restrict trans_a,
    HVX_Vector * __restrict trans_b
) {
    const HVX_Vector vz = Q6_V_vzero();
    const uint32_t aligned = ((((uintptr_t)base) | row_stride) & 127u) == 0u;
#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t i = 0u; i < 16u; i++) {
        uint32_t o0 = i * 2u;
        uint32_t o1 = o0 + 1u;
        HVX_Vector v0 = (o0 < valid_o)
            ? (aligned ? *(const HVX_Vector *)(base + (size_t)o0 * row_stride) : hvx_load_unaligned(base + (size_t)o0 * row_stride))
            : vz;
        HVX_Vector v1 = (o1 < valid_o)
            ? (aligned ? *(const HVX_Vector *)(base + (size_t)o1 * row_stride) : hvx_load_unaligned(base + (size_t)o1 * row_stride))
            : vz;
        HVX_VectorPair pr = Q6_W_vshuff_VVR(v1, v0, -2);
        trans_a[i]       = Q6_V_lo_W(pr);
        trans_a[16u + i] = Q6_V_hi_W(pr);
    }
    for (uint32_t half = 0u; half < 2u; half++) {
        const HVX_Vector *a_h = trans_a + half * 16u;
        HVX_Vector *b_h = trans_b + half * 16u;
#ifdef __hexagon__
        _Pragma("clang loop unroll(disable)")
#endif
        for (uint32_t i = 0u; i < 8u; i++) {
            HVX_VectorPair pr = Q6_W_vshuff_VVR(a_h[2u * i + 1u], a_h[2u * i], -4);
            b_h[i]      = Q6_V_lo_W(pr);
            b_h[8u + i] = Q6_V_hi_W(pr);
        }
    }
}

// Safe 64-byte-row Stage 1 & 2 transpose for hd == 64 (2 groups of 32 i8 elements -> trans_b[0..15]).
static __attribute__((noinline)) void hmx_attn_k_stage12_64b(
    const int8_t * __restrict base,
    uint32_t valid_o,
    HVX_Vector * __restrict tmp2,
    HVX_Vector * __restrict trans_a,
    HVX_Vector * __restrict trans_b
) {
    const HVX_Vector vz = Q6_V_vzero();
    uint64_t *t0 = (uint64_t *)&tmp2[0];
    uint64_t *t1 = (uint64_t *)&tmp2[1];
#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t i = 0u; i < 16u; i++) {
        uint32_t o0 = i * 2u;
        uint32_t o1 = o0 + 1u;
        HVX_Vector v0 = vz, v1 = vz;
        if (o0 < valid_o) {
            __builtin_memcpy(t0, base + (size_t)o0 * 64u, 64u);
            v0 = tmp2[0];
        }
        if (o1 < valid_o) {
            __builtin_memcpy(t1, base + (size_t)o1 * 64u, 64u);
            v1 = tmp2[1];
        }
        HVX_VectorPair pr = Q6_W_vshuff_VVR(v1, v0, -2);
        trans_a[i] = Q6_V_lo_W(pr);
    }
#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t i = 0u; i < 8u; i++) {
        HVX_VectorPair pr = Q6_W_vshuff_VVR(trans_a[2u * i + 1u], trans_a[2u * i], -4);
        trans_b[i]      = Q6_V_lo_W(pr);
        trans_b[8u + i] = Q6_V_hi_W(pr);
    }
}

// Convert one transposed 128B int8 vector `t` (32 rows x 2 pairs of kk) into 2 FP16 HMX vectors.
static __attribute__((always_inline)) inline void hmx_attn_expand_k_tvec2(
    HVX_Vector t,
    HVX_Vector v_sc,
    HVX_Vector * __restrict tile_v,
    uint32_t v0
) {
    HVX_VectorPair u = Q6_Wh_vunpack_Vb(t);
    tile_v[v0 + 0u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(u)), v_sc));
    tile_v[v0 + 1u] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(u)), v_sc));
}

// Finish Stages 3..5 of the 32x32 transpose on 8-vector quarter `b_q` and emit 16 FP16 HMX vectors.
static __attribute__((noinline)) void hmx_attn_expand_k_qtr(
    const HVX_Vector * __restrict b_q,
    HVX_Vector v_sc,
    HVX_Vector * __restrict tile_v
) {
    HVX_VectorPair p0 = Q6_W_vshuff_VVR(b_q[1], b_q[0], -8);
    HVX_VectorPair p1 = Q6_W_vshuff_VVR(b_q[3], b_q[2], -8);
    HVX_VectorPair p2 = Q6_W_vshuff_VVR(b_q[5], b_q[4], -8);
    HVX_VectorPair p3 = Q6_W_vshuff_VVR(b_q[7], b_q[6], -8);

    // sub = 0: kk = 0..15 -> tile_v[0..7]
    {
        HVX_VectorPair e0  = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -16);
        HVX_VectorPair e1  = Q6_W_vshuff_VVR(Q6_V_lo_W(p3), Q6_V_lo_W(p2), -16);
        HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -32);
        HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -32);
        hmx_attn_expand_k_tvec2(Q6_V_lo_W(t01), v_sc, tile_v, 0u);
        hmx_attn_expand_k_tvec2(Q6_V_hi_W(t01), v_sc, tile_v, 2u);
        hmx_attn_expand_k_tvec2(Q6_V_lo_W(t23), v_sc, tile_v, 4u);
        hmx_attn_expand_k_tvec2(Q6_V_hi_W(t23), v_sc, tile_v, 6u);
    }
    // sub = 1: kk = 16..31 -> tile_v[8..15]
    {
        HVX_VectorPair e0  = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -16);
        HVX_VectorPair e1  = Q6_W_vshuff_VVR(Q6_V_hi_W(p3), Q6_V_hi_W(p2), -16);
        HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -32);
        HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -32);
        hmx_attn_expand_k_tvec2(Q6_V_lo_W(t01), v_sc, tile_v, 8u);
        hmx_attn_expand_k_tvec2(Q6_V_hi_W(t01), v_sc, tile_v, 10u);
        hmx_attn_expand_k_tvec2(Q6_V_lo_W(t23), v_sc, tile_v, 12u);
        hmx_attn_expand_k_tvec2(Q6_V_hi_W(t23), v_sc, tile_v, 14u);
    }
}

// Build duplicated & transposed FP16 K scale vectors scr->v_sc[0..kd-1] for one 32-slot tile
// using 64-lane vectorized HVX bit-exact power-of-2 scaling (zero scalar FP16 conversions).
static __attribute__((noinline)) void hmx_attn_build_k_scales_tile(
    const uint16_t * __restrict sc_tile,
    uint32_t valid_o,
    uint32_t kd,
    int32_t k_exp_shift,
    hmx_thr_scratch_t * __restrict scr
) {
    if (kd == 2u) {
        // 32 rows x 2 halfwords = 64 halfwords = 1 HVX vector
        scr->sc_raw[0] = Q6_V_vzero();
        if (valid_o > 0u) {
            __builtin_memcpy(&scr->sc_raw[0], sc_tile, (size_t)valid_o * 4u);
        }
        HVX_Vector vs = hmx_attn_scale_f16_pow2_v(scr->sc_raw[0], k_exp_shift);
        HVX_VectorPair d01 = Q6_W_vdeal_VVR(vs, vs, -2);
        scr->v_sc[0] = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(d01), Q6_V_lo_W(d01), -2));
        scr->v_sc[1] = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(d01), Q6_V_hi_W(d01), -2));
        return;
    }
    if (kd == 4u) {
        // 32 rows x 4 halfwords = 128 halfwords = 2 HVX vectors
        scr->sc_raw[0] = Q6_V_vzero();
        scr->sc_raw[1] = Q6_V_vzero();
        if (valid_o > 0u) {
            __builtin_memcpy(&scr->sc_raw[0], sc_tile, (size_t)valid_o * 8u);
        }
        HVX_Vector v0 = hmx_attn_scale_f16_pow2_v(scr->sc_raw[0], k_exp_shift);
        HVX_Vector v1 = hmx_attn_scale_f16_pow2_v(scr->sc_raw[1], k_exp_shift);
        HVX_VectorPair p0  = Q6_W_vdeal_VVR(v1, v0, -2);
        HVX_VectorPair p02 = Q6_W_vdeal_VVR(Q6_V_lo_W(p0), Q6_V_lo_W(p0), -2);
        HVX_VectorPair p13 = Q6_W_vdeal_VVR(Q6_V_hi_W(p0), Q6_V_hi_W(p0), -2);
        scr->v_sc[0] = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(p02), Q6_V_lo_W(p02), -2));
        scr->v_sc[1] = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(p13), Q6_V_lo_W(p13), -2));
        scr->v_sc[2] = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(p02), Q6_V_hi_W(p02), -2));
        scr->v_sc[3] = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(p13), Q6_V_hi_W(p13), -2));
        return;
    }

    // kd == 8 (hd=256) or kd == 16 (hd=512): transpose & scale in 32x8 blocks (4 HVX vectors each).
    static const uint8_t k_row_perm[8] = { 0u, 8u, 16u, 24u, 4u, 12u, 20u, 28u };
    uint32_t n_c8 = kd >> 3;
    for (uint32_t c = 0u; c < n_c8; c++) {
        const uint16_t *base = sc_tile + c * 8u;
        if ((((uintptr_t)base) & 7u) == 0u) {
            uint64_t *dst64 = (uint64_t *)scr->sc_raw;
            const size_t stride64 = (size_t)kd >> 2;
            const uint64_t *base64 = (const uint64_t *)base;
            for (uint32_t q = 0u; q < 4u; q++) {
                uint64_t *dq = dst64 + (size_t)q * 16u;
                for (uint32_t jj = 0u; jj < 8u; jj++) {
                    uint32_t o = (uint32_t)k_row_perm[jj] + q;
                    if (o < valid_o) {
                        const uint64_t *src = base64 + (size_t)o * stride64;
                        dq[2u * jj + 0u] = src[0];
                        dq[2u * jj + 1u] = src[1];
                    } else {
                        dq[2u * jj + 0u] = 0ULL;
                        dq[2u * jj + 1u] = 0ULL;
                    }
                }
            }
        } else {
            uint16_t *dst16 = (uint16_t *)scr->sc_raw;
            for (uint32_t q = 0u; q < 4u; q++) {
                uint16_t *dq = dst16 + (size_t)q * 64u;
                for (uint32_t jj = 0u; jj < 8u; jj++) {
                    uint32_t o = (uint32_t)k_row_perm[jj] + q;
                    if (o < valid_o) {
                        const uint16_t *src = base + (size_t)o * kd;
                        for (uint32_t k = 0u; k < 8u; k++) dq[8u * jj + k] = src[k];
                    } else {
                        for (uint32_t k = 0u; k < 8u; k++) dq[8u * jj + k] = 0u;
                    }
                }
            }
        }

        HVX_Vector s0 = hmx_attn_scale_f16_pow2_v(scr->sc_raw[0], k_exp_shift);
        HVX_Vector s1 = hmx_attn_scale_f16_pow2_v(scr->sc_raw[1], k_exp_shift);
        HVX_Vector s2 = hmx_attn_scale_f16_pow2_v(scr->sc_raw[2], k_exp_shift);
        HVX_Vector s3 = hmx_attn_scale_f16_pow2_v(scr->sc_raw[3], k_exp_shift);

        HVX_VectorPair a  = Q6_W_vshuff_VVR(s1, s0, -2);
        HVX_VectorPair b  = Q6_W_vshuff_VVR(s3, s2, -2);
        HVX_VectorPair c0 = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -4);
        HVX_VectorPair c1 = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -4);
        HVX_VectorPair d0 = Q6_W_vshuff_VVR(Q6_V_lo_W(c1), Q6_V_lo_W(c0), -8);
        HVX_VectorPair d1 = Q6_W_vshuff_VVR(Q6_V_hi_W(c1), Q6_V_hi_W(c0), -8);
        HVX_VectorPair e0 = Q6_W_vshuff_VVR(Q6_V_hi_W(d0), Q6_V_lo_W(d0), -16);
        HVX_VectorPair e1 = Q6_W_vshuff_VVR(Q6_V_hi_W(d1), Q6_V_lo_W(d1), -16);
        HVX_VectorPair f0 = Q6_W_vshuff_VVR(Q6_V_lo_W(e1), Q6_V_lo_W(e0), -32);
        HVX_VectorPair f1 = Q6_W_vshuff_VVR(Q6_V_hi_W(e1), Q6_V_hi_W(e0), -32);

        HVX_VectorPair g01 = Q6_W_vshuff_VVR(Q6_V_lo_W(f0), Q6_V_lo_W(f0), -2);
        HVX_VectorPair g23 = Q6_W_vshuff_VVR(Q6_V_hi_W(f0), Q6_V_hi_W(f0), -2);
        HVX_VectorPair g45 = Q6_W_vshuff_VVR(Q6_V_lo_W(f1), Q6_V_lo_W(f1), -2);
        HVX_VectorPair g67 = Q6_W_vshuff_VVR(Q6_V_hi_W(f1), Q6_V_hi_W(f1), -2);

        HVX_Vector *out_sc = scr->v_sc + c * 8u;
        out_sc[0] = Q6_V_lo_W(g01);
        out_sc[1] = Q6_V_hi_W(g01);
        out_sc[2] = Q6_V_lo_W(g23);
        out_sc[3] = Q6_V_hi_W(g23);
        out_sc[4] = Q6_V_lo_W(g45);
        out_sc[5] = Q6_V_hi_W(g45);
        out_sc[6] = Q6_V_lo_W(g67);
        out_sc[7] = Q6_V_hi_W(g67);
    }
}

static inline void hmx_attn_l2fetch_kv_tile(
    const int8_t *q_all, const uint16_t *sc_all,
    uint32_t s_base, uint32_t valid_o, uint32_t hd, uint32_t kd
) {
    if (valid_o == 0u) return;
    l2fetch_2d(q_all + (size_t)s_base * hd, hd, hd, valid_o);
    l2fetch_2d((const uint8_t *)(sc_all + (size_t)s_base * kd), kd * 2u, kd * 2u, valid_o);
}

static __attribute__((noinline)) void run_hmx_attn_exp_k_slice(uint32_t tid) {
    const hmx_attn_job_t *j = &g_hmx_attn_job;
    hmx_thr_scratch_t *scr = &g_hmx_thr_scratch[tid];
    const uint32_t nt = j->nt;
    const uint32_t kd = j->kd;
    const uint32_t hd = j->hd;
    const uint32_t n_thr = g_ctx.n_threads;
    const int32_t  k_shift = j->k_exp_shift;

    if (tid < nt) {
        uint32_t jb0 = tid * 32u;
        uint32_t vo0 = (j->chunk_len > jb0) ? (j->chunk_len - jb0) : 0u;
        if (vo0 > 32u) vo0 = 32u;
        hmx_attn_l2fetch_kv_tile(j->kv_k_q, j->kv_k_sc, j->chunk_s0 + jb0, vo0, hd, kd);
    }

    for (uint32_t tn = tid; tn < nt; tn += n_thr) {
        uint32_t tn_next = tn + n_thr;
        if (tn_next < nt) {
            uint32_t jbn = tn_next * 32u;
            uint32_t von = (j->chunk_len > jbn) ? (j->chunk_len - jbn) : 0u;
            if (von > 32u) von = 32u;
            hmx_attn_l2fetch_kv_tile(j->kv_k_q, j->kv_k_sc, j->chunk_s0 + jbn, von, hd, kd);
        }

        uint32_t j_base = tn * 32u;
        uint32_t valid_o = (j->chunk_len > j_base) ? (j->chunk_len - j_base) : 0u;
        if (valid_o > 32u) valid_o = 32u;
        uint32_t s_base = j->chunk_s0 + j_base;

        hmx_attn_build_k_scales_tile(j->kv_k_sc + (size_t)s_base * kd, valid_o, kd, k_shift, scr);

        HVX_Vector *dst_tn = (HVX_Vector *)(j->kv_vtcm + (size_t)tn * kd * HMX_TILE_BYTES);
        const int8_t *q_base = j->kv_k_q + (size_t)s_base * hd;

        if (hd == 64u) {
            hmx_attn_k_stage12_64b(q_base, valid_o, scr->sc_raw, scr->trans_a, scr->trans_b);
            hmx_attn_expand_k_qtr(scr->trans_b + 0u, scr->v_sc[0], dst_tn + 0u);
            hmx_attn_expand_k_qtr(scr->trans_b + 8u, scr->v_sc[1], dst_tn + 16u);
        } else {
            uint32_t n_blk4 = kd >> 2;
            for (uint32_t blk = 0u; blk < n_blk4; blk++) {
                hmx_attn_k_stage12_128b(
                    q_base + (size_t)blk * 128u, hd, valid_o, scr->trans_a, scr->trans_b
                );
                for (uint32_t qtr = 0u; qtr < 4u; qtr++) {
                    uint32_t d = blk * 4u + qtr;
                    hmx_attn_expand_k_qtr(scr->trans_b + qtr * 8u, scr->v_sc[d], dst_tn + (size_t)d * 16u);
                }
            }
        }
    }
}

// ============================================================================
// Stage 1b: Expand Q8_G32 V chunk -> FP16 HMX Weight Tiles [kd][nt]
//           (overlaid on kv_vtcm after S = Q * K^T finishes!)
// ============================================================================
static __attribute__((noinline)) void run_hmx_attn_exp_v_slice(uint32_t tid) {
    const hmx_attn_job_t *j = &g_hmx_attn_job;
    hmx_thr_scratch_t *scr = &g_hmx_thr_scratch[tid];
    const uint32_t nt = j->nt;
    const uint32_t kd = j->kd;
    const uint32_t hd = j->hd;
    const uint32_t n_thr = g_ctx.n_threads;
    const int32_t  v_shift = j->v_exp_shift;
    const uint32_t n_sc_vecs = kd >> 1; // 32 * kd / 64 halfwords: 1, 2, 4, or 8 HVX vectors
    const HVX_Vector vz = Q6_V_vzero();
    HVX_Vector *v_vtcm = (HVX_Vector *)j->kv_vtcm;

    if (tid < nt) {
        uint32_t jb0 = tid * 32u;
        uint32_t vo0 = (j->chunk_len > jb0) ? (j->chunk_len - jb0) : 0u;
        if (vo0 > 32u) vo0 = 32u;
        hmx_attn_l2fetch_kv_tile(j->kv_v_q, j->kv_v_sc, j->chunk_s0 + jb0, vo0, hd, kd);
    }

    for (uint32_t tn = tid; tn < nt; tn += n_thr) {
        uint32_t tn_next = tn + n_thr;
        if (tn_next < nt) {
            uint32_t jbn = tn_next * 32u;
            uint32_t von = (j->chunk_len > jbn) ? (j->chunk_len - jbn) : 0u;
            if (von > 32u) von = 32u;
            hmx_attn_l2fetch_kv_tile(j->kv_v_q, j->kv_v_sc, j->chunk_s0 + jbn, von, hd, kd);
        }

        uint32_t j_base = tn * 32u;
        uint32_t valid_o = (j->chunk_len > j_base) ? (j->chunk_len - j_base) : 0u;
        if (valid_o > 32u) valid_o = 32u;
        uint32_t s_base = j->chunk_s0 + j_base;

        // Vectorized scale conversion for all 32 slots x kd groups in 1..8 HVX vectors.
        const uint16_t *sc_tile = j->kv_v_sc + (size_t)s_base * kd;
        if (valid_o == 32u) {
            for (uint32_t sv = 0u; sv < n_sc_vecs; sv++) {
                HVX_Vector raw_v = hvx_load_unaligned(sc_tile + (size_t)sv * 64u);
                scr->v_sc[sv] = hmx_attn_scale_f16_pow2_v(raw_v, v_shift);
            }
        } else {
            for (uint32_t sv = 0u; sv < n_sc_vecs; sv++) scr->v_sc[sv] = vz;
            if (valid_o > 0u) {
                __builtin_memcpy(scr->v_sc, sc_tile, (size_t)valid_o * kd * 2u);
            }
            for (uint32_t sv = 0u; sv < n_sc_vecs; sv++) {
                scr->v_sc[sv] = hmx_attn_scale_f16_pow2_v(scr->v_sc[sv], v_shift);
            }
        }
        const uint16_t *sc_scaled = (const uint16_t *)scr->v_sc;

        for (uint32_t v = 0u; v < 16u; v++) {
            uint32_t o0 = v * 2u;
            uint32_t o1 = o0 + 1u;
            uint32_t ok0 = (o0 < valid_o) ? 1u : 0u;
            uint32_t ok1 = (o1 < valid_o) ? 1u : 0u;
            const uint16_t *sc0_p = sc_scaled + (size_t)o0 * kd;
            const uint16_t *sc1_p = sc_scaled + (size_t)o1 * kd;

            if (hd == 64u) {
                HVX_Vector q0 = vz, q1 = vz;
                if (ok0) {
                    __builtin_memcpy(&scr->sc_raw[0], j->kv_v_q + (size_t)(s_base + o0) * 64u, 64u);
                    q0 = scr->sc_raw[0];
                }
                if (ok1) {
                    __builtin_memcpy(&scr->sc_raw[1], j->kv_v_q + (size_t)(s_base + o1) * 64u, 64u);
                    q1 = scr->sc_raw[1];
                }
                HVX_VectorPair sh  = Q6_W_vshuff_VVR(q1, q0, -1);
                HVX_VectorPair u01 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh));

                HVX_Vector vs0 = Q6_V_vsplat_R((int32_t)(((uint32_t)sc1_p[0] << 16) | (uint32_t)sc0_p[0]));
                HVX_Vector vs1 = Q6_V_vsplat_R((int32_t)(((uint32_t)sc1_p[1] << 16) | (uint32_t)sc0_p[1]));

                v_vtcm[((size_t)0u * nt + tn) * 16u + v] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(u01)), vs0));
                v_vtcm[((size_t)1u * nt + tn) * 16u + v] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(u01)), vs1));
            } else {
                const int8_t *r0 = ok0 ? (j->kv_v_q + (size_t)(s_base + o0) * hd) : NULL;
                const int8_t *r1 = ok1 ? (j->kv_v_q + (size_t)(s_base + o1) * hd) : NULL;
                uint32_t n_blk4 = kd >> 2;
                for (uint32_t blk = 0u; blk < n_blk4; blk++) {
                    HVX_Vector q0 = r0 ? hvx_load_unaligned(r0 + (size_t)blk * 128u) : vz;
                    HVX_Vector q1 = r1 ? hvx_load_unaligned(r1 + (size_t)blk * 128u) : vz;
                    HVX_VectorPair sh  = Q6_W_vshuff_VVR(q1, q0, -1);
                    HVX_VectorPair u01 = Q6_Wh_vunpack_Vb(Q6_V_lo_W(sh));
                    HVX_VectorPair u23 = Q6_Wh_vunpack_Vb(Q6_V_hi_W(sh));
                    uint32_t gd0 = blk * 4u;
                    HVX_Vector vecs[4] = {
                        Q6_V_lo_W(u01), Q6_V_hi_W(u01), Q6_V_lo_W(u23), Q6_V_hi_W(u23)
                    };
                    for (uint32_t qtr = 0u; qtr < 4u; qtr++) {
                        uint32_t gd = gd0 + qtr;
                        HVX_Vector vsp = Q6_V_vsplat_R((int32_t)(((uint32_t)sc1_p[gd] << 16) | (uint32_t)sc0_p[gd]));
                        v_vtcm[((size_t)gd * nt + tn) * 16u + v] =
                            Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(vecs[qtr]), vsp));
                    }
                }
            }
        }
    }
}

// ============================================================================
// Stage 3: HVX Online Softmax S -> P In-Place in sp_vtcm (All 4 Threads)
//
// Avoids duplicate work across Passes 1 and 2:
//   - Caches scaled f32 scores s0/s1 in g_hmx_thr_scratch[tid].trans_a/b[0..nt-1]
//     so Pass 2 never reloads sp_vtcm, unpacks FP16, or multiplies by v_sc again.
//   - Fast all-valid path (chunks fully inside [q_start, q_pos]): skips all
//     slot_pos loads, predicate comparisons, and vmux masking in both passes.
//   - Per-tile bounds in masked chunks: skips sp_vtcm loads and hvx_expf_fast
//     completely on future/out-of-window tiles, and reuses ok0 when r0/r1 share
//     the same window (always true when G is even).
//   - Uses hvx_expf_fast_qf32 directly into v_sum and Q6_Vhf_equals_Wqf32.
// ============================================================================
static __attribute__((noinline)) void hmx_attn_softmax_pair_full(
    HVX_Vector * __restrict sp_ta,
    uint32_t p,
    uint32_t nt,
    uint32_t r0,
    uint32_t r1,
    uint32_t has_r1,
    float sc0,
    float sc1,
    hmx_thr_scratch_t * __restrict scr
) {
    const HVX_Vector v_one_hf  = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_neg_inf = hvx_splat_f32(-1e30f);
    const HVX_Vector v_sc0     = hvx_splat_f32(sc0);
    const HVX_Vector v_sc1     = has_r1 ? hvx_splat_f32(sc1) : v_zero;

    HVX_Vector v_max0 = v_neg_inf, v_max1 = v_neg_inf;
#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t tn = 0u; tn < nt; tn++) {
        HVX_VectorPair qf = Q6_Wqf32_vmpy_VhfVhf(sp_ta[(size_t)tn * 16u + p], v_one_hf);
        HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qf)), v_sc0));
        scr->trans_a[tn] = s0;
        v_max0 = Q6_Vsf_vmax_VsfVsf(v_max0, s0);
        if (has_r1) {
            HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qf)), v_sc1));
            scr->trans_b[tn] = s1;
            v_max1 = Q6_Vsf_vmax_VsfVsf(v_max1, s1);
        }
    }

    g_hmx_attn_active[r0] = 1u;
    float m_blk0 = hmx_attn_reduce_max_f32(v_max0);
    float m_old0 = g_hmx_attn_m[r0];
    float m_new0, alpha0;
    if (g_hmx_attn_l[r0] <= 0.0f) {
        m_new0 = m_blk0; alpha0 = 0.0f;
    } else {
        m_new0 = (m_blk0 > m_old0) ? m_blk0 : m_old0;
        alpha0 = dsp_expf(m_old0 - m_new0);
    }
    g_hmx_attn_m[r0] = m_new0;
    g_hmx_attn_alpha[r0] = alpha0;

    float m_new1 = 0.0f, alpha1 = 1.0f;
    if (has_r1) {
        g_hmx_attn_active[r1] = 1u;
        float m_blk1 = hmx_attn_reduce_max_f32(v_max1);
        float m_old1 = g_hmx_attn_m[r1];
        if (g_hmx_attn_l[r1] <= 0.0f) {
            m_new1 = m_blk1; alpha1 = 0.0f;
        } else {
            m_new1 = (m_blk1 > m_old1) ? m_blk1 : m_old1;
            alpha1 = dsp_expf(m_old1 - m_new1);
        }
        g_hmx_attn_m[r1] = m_new1;
        g_hmx_attn_alpha[r1] = alpha1;
    }

    HVX_Vector v_neg_m0 = hvx_splat_f32(-m_new0);
    HVX_Vector v_neg_m1 = hvx_splat_f32(-m_new1);
    HVX_Vector v_sum0 = v_zero, v_sum1 = v_zero;

#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t tn = 0u; tn < nt; tn++) {
        HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(scr->trans_a[tn], v_neg_m0));
        HVX_Vector p0_qf = hvx_expf_fast_qf32(d0);
        v_sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum0, p0_qf);

        HVX_Vector p1_qf = v_zero;
        if (has_r1) {
            HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(scr->trans_b[tn], v_neg_m1));
            p1_qf = hvx_expf_fast_qf32(d1);
            v_sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum1, p1_qf);
        }
        sp_ta[(size_t)tn * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(p1_qf, p0_qf));
    }
    g_hmx_attn_l[r0] = g_hmx_attn_l[r0] * alpha0 + hvx_reduce_qf32_scalar(v_sum0);
    if (has_r1) {
        g_hmx_attn_l[r1] = g_hmx_attn_l[r1] * alpha1 + hvx_reduce_qf32_scalar(v_sum1);
    }
}

static __attribute__((noinline)) void hmx_attn_softmax_pair_masked(
    HVX_Vector * __restrict sp_ta,
    uint32_t p,
    uint32_t nt,
    uint32_t r0,
    uint32_t r1,
    uint32_t has_r1,
    uint32_t r0_none,
    uint32_t r1_none,
    int32_t qs0,
    int32_t qp0,
    int32_t qs1,
    int32_t qp1,
    float sc0,
    float sc1,
    hmx_thr_scratch_t * __restrict scr
) {
    const HVX_Vector v_one_hf  = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_one_i   = Q6_V_vsplat_R(1);
    const HVX_Vector v_neg_inf = hvx_splat_f32(-1e30f);
    const HVX_Vector *slot_p_v = (const HVX_Vector *)g_hmx_attn_slot_pos;
    const HVX_Vector v_sc0 = hvx_splat_f32(sc0);
    const HVX_Vector v_sc1 = has_r1 ? hvx_splat_f32(sc1) : v_zero;
    const HVX_Vector v_qs0 = Q6_V_vsplat_R(qs0);
    const HVX_Vector v_qp0 = Q6_V_vsplat_R(qp0);
    const HVX_Vector v_qs1 = Q6_V_vsplat_R(qs1);
    const HVX_Vector v_qp1 = Q6_V_vsplat_R(qp1);
    const uint32_t same_win = (has_r1 && qs0 == qs1 && qp0 == qp1) ? 1u : 0u;

    HVX_Vector v_max0 = v_neg_inf, v_max1 = v_neg_inf;
    HVX_Vector v_any0 = v_zero,    v_any1 = v_zero;
    uint32_t any0_fast = 0u, any1_fast = 0u;

#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t tn = 0u; tn < nt; tn++) {
        int32_t tmin = g_hmx_attn_tile_min[tn];
        int32_t tmax = g_hmx_attn_tile_max[tn];
        uint32_t t0_none = (r0_none || tmax < qs0 || tmin > qp0) ? 1u : 0u;
        uint32_t t1_none = (r1_none || tmax < qs1 || tmin > qp1) ? 1u : 0u;
        if (t0_none && t1_none) continue;

        uint32_t tfull = g_hmx_attn_tile_full[tn];
        HVX_VectorPair qf = Q6_Wqf32_vmpy_VhfVhf(sp_ta[(size_t)tn * 16u + p], v_one_hf);
        HVX_VectorPred ok0;
        uint32_t have_ok0 = 0u;

        if (!t0_none) {
            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qf)), v_sc0));
            scr->trans_a[tn] = s0;
            if (tfull && tmin >= qs0 && tmax <= qp0) {
                v_max0 = Q6_Vsf_vmax_VsfVsf(v_max0, s0);
                any0_fast = 1u;
            } else {
                HVX_Vector vp = slot_p_v[tn];
                ok0 = Q6_Q_and_QQ(
                    Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(v_qs0, vp)),
                    Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(vp, v_qp0))
                );
                have_ok0 = 1u;
                v_max0 = Q6_Vsf_vmax_VsfVsf(v_max0, Q6_V_vmux_QVV(ok0, s0, v_neg_inf));
                v_any0 = Q6_V_vor_VV(v_any0, Q6_V_vmux_QVV(ok0, v_one_i, v_zero));
            }
        }
        if (!t1_none) {
            HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qf)), v_sc1));
            scr->trans_b[tn] = s1;
            if (tfull && tmin >= qs1 && tmax <= qp1) {
                v_max1 = Q6_Vsf_vmax_VsfVsf(v_max1, s1);
                any1_fast = 1u;
            } else {
                HVX_VectorPred ok1;
                if (same_win && have_ok0) {
                    ok1 = ok0;
                } else {
                    HVX_Vector vp = slot_p_v[tn];
                    ok1 = Q6_Q_and_QQ(
                        Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(v_qs1, vp)),
                        Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(vp, v_qp1))
                    );
                }
                v_max1 = Q6_Vsf_vmax_VsfVsf(v_max1, Q6_V_vmux_QVV(ok1, s1, v_neg_inf));
                v_any1 = Q6_V_vor_VV(v_any1, Q6_V_vmux_QVV(ok1, v_one_i, v_zero));
            }
        }
    }

    uint32_t act0 = (any0_fast || hmx_attn_reduce_or_u32(v_any0) != 0u) ? 1u : 0u;
    uint32_t act1 = (has_r1 && (any1_fast || hmx_attn_reduce_or_u32(v_any1) != 0u)) ? 1u : 0u;
    g_hmx_attn_active[r0] = (uint8_t)act0;
    if (has_r1) g_hmx_attn_active[r1] = (uint8_t)act1;

    float m_new0 = g_hmx_attn_m[r0];
    float alpha0 = 1.0f;
    if (act0) {
        float m_blk0 = hmx_attn_reduce_max_f32(v_max0);
        float m_old0 = g_hmx_attn_m[r0];
        if (g_hmx_attn_l[r0] <= 0.0f) {
            m_new0 = m_blk0; alpha0 = 0.0f;
        } else {
            m_new0 = (m_blk0 > m_old0) ? m_blk0 : m_old0;
            alpha0 = dsp_expf(m_old0 - m_new0);
        }
        g_hmx_attn_m[r0] = m_new0;
    }
    g_hmx_attn_alpha[r0] = alpha0;

    float m_new1 = has_r1 ? g_hmx_attn_m[r1] : 0.0f;
    float alpha1 = 1.0f;
    if (act1) {
        float m_blk1 = hmx_attn_reduce_max_f32(v_max1);
        float m_old1 = g_hmx_attn_m[r1];
        if (g_hmx_attn_l[r1] <= 0.0f) {
            m_new1 = m_blk1; alpha1 = 0.0f;
        } else {
            m_new1 = (m_blk1 > m_old1) ? m_blk1 : m_old1;
            alpha1 = dsp_expf(m_old1 - m_new1);
        }
        g_hmx_attn_m[r1] = m_new1;
    }
    if (has_r1) g_hmx_attn_alpha[r1] = alpha1;

    if (!act0 && !act1) {
        for (uint32_t tn = 0u; tn < nt; tn++) sp_ta[(size_t)tn * 16u + p] = v_zero;
        return;
    }

    HVX_Vector v_neg_m0 = hvx_splat_f32(-m_new0);
    HVX_Vector v_neg_m1 = hvx_splat_f32(-m_new1);
    HVX_Vector v_sum0 = v_zero, v_sum1 = v_zero;

#ifdef __hexagon__
    _Pragma("clang loop unroll(disable)")
#endif
    for (uint32_t tn = 0u; tn < nt; tn++) {
        int32_t tmin = g_hmx_attn_tile_min[tn];
        int32_t tmax = g_hmx_attn_tile_max[tn];
        uint32_t t0_none = (!act0 || tmax < qs0 || tmin > qp0) ? 1u : 0u;
        uint32_t t1_none = (!act1 || tmax < qs1 || tmin > qp1) ? 1u : 0u;
        if (t0_none && t1_none) {
            sp_ta[(size_t)tn * 16u + p] = v_zero;
            continue;
        }

        uint32_t tfull = g_hmx_attn_tile_full[tn];
        HVX_VectorPred ok0;
        uint32_t have_ok0 = 0u;

        HVX_Vector p0_qf = v_zero;
        if (!t0_none) {
            HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(scr->trans_a[tn], v_neg_m0));
            p0_qf = hvx_expf_fast_qf32(d0);
            if (!(tfull && tmin >= qs0 && tmax <= qp0)) {
                HVX_Vector vp = slot_p_v[tn];
                ok0 = Q6_Q_and_QQ(
                    Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(v_qs0, vp)),
                    Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(vp, v_qp0))
                );
                have_ok0 = 1u;
                p0_qf = Q6_V_vmux_QVV(ok0, p0_qf, v_zero);
            }
            v_sum0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum0, p0_qf);
        }

        HVX_Vector p1_qf = v_zero;
        if (!t1_none) {
            HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(scr->trans_b[tn], v_neg_m1));
            p1_qf = hvx_expf_fast_qf32(d1);
            if (!(tfull && tmin >= qs1 && tmax <= qp1)) {
                HVX_VectorPred ok1;
                if (same_win && have_ok0) {
                    ok1 = ok0;
                } else {
                    HVX_Vector vp = slot_p_v[tn];
                    ok1 = Q6_Q_and_QQ(
                        Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(v_qs1, vp)),
                        Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(vp, v_qp1))
                    );
                }
                p1_qf = Q6_V_vmux_QVV(ok1, p1_qf, v_zero);
            }
            v_sum1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum1, p1_qf);
        }

        sp_ta[(size_t)tn * 16u + p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(p1_qf, p0_qf));
    }

    if (act0) {
        g_hmx_attn_l[r0] = g_hmx_attn_l[r0] * alpha0 + hvx_reduce_qf32_scalar(v_sum0);
    }
    if (act1) {
        g_hmx_attn_l[r1] = g_hmx_attn_l[r1] * alpha1 + hvx_reduce_qf32_scalar(v_sum1);
    }
}

static __attribute__((noinline)) void run_hmx_attn_softmax_slice(uint32_t tid) {
    const hmx_attn_job_t *j = &g_hmx_attn_job;
    hmx_thr_scratch_t *scr = &g_hmx_thr_scratch[tid];
    const uint32_t total_pairs = j->na * 16u;
    const uint32_t nt = j->nt;
    const HVX_Vector v_zero = Q6_V_vzero();
    const int32_t c_min = j->chunk_min_pos;
    const int32_t c_max = j->chunk_max_pos;
    const uint32_t c_full = j->chunk_all_full;

    for (uint32_t idx = tid; idx < total_pairs; idx += g_ctx.n_threads) {
        uint32_t ta = idx >> 4;
        uint32_t p  = idx & 15u;
        uint32_t r0 = ta * 32u + p * 2u;
        uint32_t r1 = r0 + 1u;
        HVX_Vector *sp_ta = (HVX_Vector *)(j->sp_vtcm + (size_t)ta * nt * HMX_TILE_BYTES);

        if (r0 >= j->m_blk) {
            for (uint32_t tn = 0u; tn < nt; tn++) sp_ta[(size_t)tn * 16u + p] = v_zero;
            continue;
        }
        uint32_t has_r1 = (r1 < j->m_blk) ? 1u : 0u;

        int32_t qs0 = g_hmx_attn_q_start[r0];
        int32_t qp0 = g_hmx_attn_q_pos[r0];
        int32_t qs1 = has_r1 ? g_hmx_attn_q_start[r1] : 0x7fffffff;
        int32_t qp1 = has_r1 ? g_hmx_attn_q_pos[r1]   : -2;

        uint32_t r0_none = (c_max < qs0 || c_min > qp0) ? 1u : 0u;
        uint32_t r1_none = (!has_r1 || c_max < qs1 || c_min > qp1) ? 1u : 0u;
        if (r0_none && r1_none) {
            g_hmx_attn_active[r0] = 0u;
            g_hmx_attn_alpha[r0]  = 1.0f;
            if (has_r1) {
                g_hmx_attn_active[r1] = 0u;
                g_hmx_attn_alpha[r1]  = 1.0f;
            }
            for (uint32_t tn = 0u; tn < nt; tn++) sp_ta[(size_t)tn * 16u + p] = v_zero;
            continue;
        }

        float sc0 = g_hmx_attn_q_scale[r0] * j->k_score_mul;
        float sc1 = has_r1 ? (g_hmx_attn_q_scale[r1] * j->k_score_mul) : 0.0f;
        uint32_t r0_full = (c_full && c_min >= qs0 && c_max <= qp0) ? 1u : 0u;
        uint32_t r1_full = (has_r1 && c_full && c_min >= qs1 && c_max <= qp1) ? 1u : 0u;

        if (r0_full && (r1_full || !has_r1)) {
            hmx_attn_softmax_pair_full(sp_ta, p, nt, r0, r1, has_r1, sc0, sc1, scr);
        } else {
            hmx_attn_softmax_pair_masked(
                sp_ta, p, nt, r0, r1, has_r1, r0_none, r1_none,
                qs0, qp0, qs1, qp1, sc0, sc1, scr
            );
        }
    }
}

// ============================================================================
// Stage 5: HVX f32 Output Accumulation into attn_b + Fused Final /sum
// ============================================================================
static __attribute__((noinline)) void run_hmx_attn_acc_o_slice(uint32_t tid) {
    const hmx_attn_job_t *j = &g_hmx_attn_job;
    const uint32_t total_pairs = j->na * 16u;
    const uint32_t kd = j->kd;
    const uint32_t hd = j->hd;
    const uint32_t G  = j->G;
    const uint32_t h0 = j->kvh * G;
    const uint32_t q_dim = j->q_dim;
    const uint32_t is_last = j->is_last_chunk;
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_vsc    = hvx_splat_f32(j->v_out_scale);

    for (uint32_t idx = tid; idx < total_pairs; idx += g_ctx.n_threads) {
        uint32_t ta = idx >> 4;
        uint32_t p  = idx & 15u;
        uint32_t r0 = ta * 32u + p * 2u;
        if (r0 >= j->m_blk) continue;
        uint32_t r1 = r0 + 1u;
        uint32_t has_r1 = (r1 < j->m_blk) ? 1u : 0u;

        uint32_t act0 = g_hmx_attn_active[r0];
        uint32_t act1 = has_r1 ? g_hmx_attn_active[r1] : 0u;
        if (!act0 && !act1 && !is_last) continue;

        const HVX_Vector *o_ta = (const HVX_Vector *)(j->o_vtcm + (size_t)ta * kd * HMX_TILE_BYTES);

        uint32_t gr0 = j->m_off + r0;
        uint32_t t0  = gr0 / G;
        uint32_t g0  = gr0 - t0 * G;
        HVX_Vector *dst0 = (HVX_Vector *)(j->attn_out + (size_t)t0 * q_dim + (size_t)(h0 + g0) * hd);
        float alpha0 = g_hmx_attn_alpha[r0];
        HVX_Vector v_a0 = hvx_splat_f32(alpha0);
        float inv_l0 = (is_last && g_hmx_attn_l[r0] > 0.0f) ? (1.0f / g_hmx_attn_l[r0]) : 0.0f;
        HVX_Vector v_il0 = hvx_splat_f32(inv_l0);

        HVX_Vector *dst1 = NULL;
        float alpha1 = 1.0f;
        HVX_Vector v_a1 = v_zero;
        HVX_Vector v_il1 = v_zero;
        if (has_r1) {
            uint32_t gr1 = j->m_off + r1;
            uint32_t t1  = gr1 / G;
            uint32_t g1  = gr1 - t1 * G;
            dst1 = (HVX_Vector *)(j->attn_out + (size_t)t1 * q_dim + (size_t)(h0 + g1) * hd);
            alpha1 = g_hmx_attn_alpha[r1];
            v_a1 = hvx_splat_f32(alpha1);
            float inv_l1 = (is_last && g_hmx_attn_l[r1] > 0.0f) ? (1.0f / g_hmx_attn_l[r1]) : 0.0f;
            v_il1 = hvx_splat_f32(inv_l1);
        }

        for (uint32_t d = 0u; d < kd; d++) {
            HVX_VectorPair qf;
            if (act0 || act1) {
                qf = Q6_Wqf32_vmpy_VhfVhf(o_ta[(size_t)d * 16u + p], v_one_hf);
            } else {
                qf = Q6_W_vcombine_VV(v_zero, v_zero);
            }

            if (act0) {
                HVX_Vector o0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(qf)), v_vsc);
                HVX_Vector acc0 = (alpha0 == 0.0f)
                    ? Q6_Vsf_equals_Vqf32(o0)
                    : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(dst0[d], v_a0), o0));
                if (is_last) acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc0, v_il0));
                dst0[d] = acc0;
            } else if (is_last) {
                dst0[d] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dst0[d], v_il0));
            }

            if (has_r1) {
                if (act1) {
                    HVX_Vector o1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(qf)), v_vsc);
                    HVX_Vector acc1 = (alpha1 == 0.0f)
                        ? Q6_Vsf_equals_Vqf32(o1)
                        : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(dst1[d], v_a1), o1));
                    if (is_last) acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc1, v_il1));
                    dst1[d] = acc1;
                } else if (is_last) {
                    dst1[d] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dst1[d], v_il1));
                }
            }
        }
    }
}

// ============================================================================
// Public Driver: FP16 HMX Prefill GQA Attention on Q8_G32 KV Cache
// Returns 1 on success, 0 if unavailable or failed (caller redoes on HVX in
// sub-batches of 32 and leaves HMX disabled for the session).
// attn_sub[4] accumulates ticks for { expand, hmx, softmax, rest }.
// ============================================================================
static inline int hmx_attn_can_handle(uint32_t kv_fmt, uint32_t batch, uint32_t hd) {
    if (!hmx_is_ready() || !g_hmx.attn_enabled) return 0;
    if (kv_fmt != KV_FMT_Q8) return 0;
    if (batch < HMX_PREFILL_MIN_B || batch > HMX_MAX_BATCH) return 0;
    if (!kv_q8_valid_hd(hd)) return 0;
    if (!g_hmx.vtcm_base || g_hmx.vtcm_bytes < HMX_TILE_BYTES * 64u) return 0;
    return 1;
}

static __attribute__((noinline)) int hmx_attn_q8_gqa(
    const float *q_buf,
    const void *kv_k_base,
    const void *kv_v_base,
    float *attn_out,
    float attn_scale,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t kv_capacity,
    uint32_t is_sliding,
    uint32_t batch,
    uint32_t pos0,
    uint32_t sliding_window,
    uint64_t attn_sub[4]
) {
#if !AEGON_HMX_ACTIVE
    (void)q_buf; (void)kv_k_base; (void)kv_v_base; (void)attn_out; (void)attn_scale;
    (void)n_heads; (void)n_kv; (void)hd; (void)kv_capacity; (void)is_sliding;
    (void)batch; (void)pos0; (void)sliding_window; (void)attn_sub;
    return 0;
#else
    if (!hmx_attn_can_handle(KV_FMT_Q8, batch, hd)) return 0;
    if (n_kv == 0u || (n_heads % n_kv) != 0u || kv_capacity == 0u) return 0;
    if (!hmx_ensure_locked()) return 0;

    // Invalidate matmul activation cache because we reuse g_hmx.vtcm_base beyond the bias tile.
    g_hmx_act.packed_valid = 0u;
    g_hmx_act.x_all = NULL;

    const uint32_t G  = n_heads / n_kv;
    const uint32_t kd = hd >> 5;
    const uint32_t total_m = batch * G;
    const uint32_t avail_tiles = g_hmx.vtcm_bytes / HMX_TILE_BYTES; // 1916 for 3832 KB

    // Pick query block size na_max (<= HMX_ATTN_MAX_Q_ROWS / 32 = 32) and KV chunk tiles nt_max (<= 32)
    // fitting: 1 (bias) + 2 * na * kd (Q + O_chunk) + nt * (kd + na) (K/V overlay + S/P) <= avail_tiles.
    uint32_t na_cap = HMX_ATTN_MAX_Q_ROWS >> 5;
    uint32_t na_need = (total_m + 31u) >> 5;
    uint32_t na_blk = (na_need < na_cap) ? na_need : na_cap;
    while (na_blk > 1u && (1u + 2u * na_blk * kd + 4u * (kd + na_blk) > avail_tiles)) {
        na_blk--;
    }
    uint32_t fixed_tiles = 1u + 2u * na_blk * kd;
    if (fixed_tiles + (kd + na_blk) > avail_tiles) return 0;
    uint32_t nt_max = (avail_tiles - fixed_tiles) / (kd + na_blk);
    if (nt_max > (HMX_ATTN_MAX_CHUNK >> 5)) nt_max = (HMX_ATTN_MAX_CHUNK >> 5);
    if (nt_max == 0u) return 0;
    const uint32_t chunk_slots = nt_max * 32u;
    const uint32_t m_blk_max   = na_blk * 32u;

    const uint32_t p_end = pos0 + batch - 1u;
    const uint32_t sw = (is_sliding && sliding_window > 0u) ? sliding_window : 0u;
    uint32_t n_phys = p_end + 1u;
    if (is_sliding && n_phys > kv_capacity) n_phys = kv_capacity;
    if (!is_sliding && n_phys > kv_capacity) n_phys = kv_capacity;
    const uint32_t last_ring_slot = (is_sliding && kv_capacity > 0u) ? (p_end % kv_capacity) : 0u;

    const size_t sc_off = kv_q8_scale_offset(n_kv, kv_capacity, hd);
    const int8_t   *all_k_q  = (const int8_t *)kv_k_base;
    const uint16_t *all_k_sc = (const uint16_t *)((const uint8_t *)kv_k_base + sc_off);
    const int8_t   *all_v_q  = (const int8_t *)kv_v_base;
    const uint16_t *all_v_sc = (const uint16_t *)((const uint8_t *)kv_v_base + sc_off);

    hmx_attn_job_t *j = &g_hmx_attn_job;
    j->q_buf      = q_buf;
    j->attn_out   = attn_out;
    j->batch      = batch;
    j->n_heads    = n_heads;
    j->G          = G;
    j->hd         = hd;
    j->kd         = kd;
    j->q_dim      = n_heads * hd;
    j->attn_scale = attn_scale;
    j->bias_vtcm  = g_hmx.vtcm_base;

    for (uint32_t kvh = 0u; kvh < n_kv; kvh++) {
        size_t head_slot_off = (size_t)kvh * kv_capacity;
        j->kvh     = kvh;
        j->kv_k_q  = all_k_q  + head_slot_off * hd;
        j->kv_k_sc = all_k_sc + head_slot_off * kd;
        j->kv_v_q  = all_v_q  + head_slot_off * hd;
        j->kv_v_sc = all_v_sc + head_slot_off * kd;

        for (uint32_t m0 = 0u; m0 < total_m; m0 += m_blk_max) {
            uint32_t m_blk = total_m - m0;
            if (m_blk > m_blk_max) m_blk = m_blk_max;
            uint32_t na = (m_blk + 31u) >> 5;

            uint64_t tr0 = read_utimer();
            j->m_off = m0;
            j->m_blk = m_blk;
            j->na    = na;

            // Initialize per-query running max/sum and position window bounds
            for (uint32_t r = 0u; r < m_blk; r++) {
                uint32_t gr = m0 + r;
                uint32_t bt = gr / G;
                uint32_t pq = pos0 + bt;
                uint32_t win = (sw > 0u) ? sw : (pq + 1u);
                uint32_t st  = (pq + 1u > win) ? (pq + 1u - win) : 0u;
                g_hmx_attn_q_pos[r]   = (int32_t)pq;
                g_hmx_attn_q_start[r] = (int32_t)st;
                g_hmx_attn_m[r]       = -1e30f;
                g_hmx_attn_l[r]       = 0.0f;
                g_hmx_attn_alpha[r]   = 0.0f;
                g_hmx_attn_active[r]  = 0u;
            }

            // VTCM layout for this query block: bias | Q[na][kd] | KV[nt][kd] | SP[na][nt] | O[na][kd]
            j->q_vtcm  = j->bias_vtcm + HMX_TILE_BYTES;
            j->kv_vtcm = j->q_vtcm + (size_t)na * kd * HMX_TILE_BYTES;

            // Stage 0: Pack Q once per query block (reused across all KV chunks!)
            g_ctx.job_kind = JOB_KIND_HMX_ATTN_PACK_Q;
            dispatch_current_job();
            attn_sub[3] += read_utimer() - tr0;

            for (uint32_t s0 = 0u; s0 < n_phys; s0 += chunk_slots) {
                uint32_t chunk_len = n_phys - s0;
                if (chunk_len > chunk_slots) chunk_len = chunk_slots;
                uint32_t nt = (chunk_len + 31u) >> 5;
                uint32_t is_last = (s0 + chunk_len >= n_phys) ? 1u : 0u;

                j->chunk_s0      = s0;
                j->chunk_len     = chunk_len;
                j->nt            = nt;
                j->is_last_chunk = is_last;
                j->sp_vtcm       = j->kv_vtcm + (size_t)nt * kd * HMX_TILE_BYTES;
                j->o_vtcm        = j->sp_vtcm + (size_t)na * nt * HMX_TILE_BYTES;

                // Map physical slots [s0, s0 + chunk_len) -> logical sequence positions (or -1 if pad/unwritten)
                // and compute per-tile & chunk-level min/max bounds for softmax fast paths.
                uint64_t te0 = read_utimer();
                int32_t c_min = 0x7fffffff, c_max = -2;
                uint32_t c_all_full = (chunk_len == nt * 32u) ? 1u : 0u;
                for (uint32_t tn = 0u; tn < nt; tn++) {
                    int32_t tmin = 0x7fffffff, tmax = -2;
                    uint32_t tfull = 1u;
                    for (uint32_t o = 0u; o < 32u; o++) {
                        uint32_t jj = tn * 32u + o;
                        int32_t lp = -1;
                        if (jj < chunk_len) {
                            uint32_t phys = s0 + jj;
                            if (!is_sliding) {
                                lp = (int32_t)phys;
                            } else if (p_end < kv_capacity) {
                                lp = (phys <= p_end) ? (int32_t)phys : -1;
                            } else {
                                uint32_t dist = (last_ring_slot >= phys)
                                    ? (last_ring_slot - phys)
                                    : (last_ring_slot + kv_capacity - phys);
                                lp = (int32_t)(p_end - dist);
                            }
                        }
                        g_hmx_attn_slot_pos[jj] = lp;
                        if (lp >= 0) {
                            if (lp < tmin) tmin = lp;
                            if (lp > tmax) tmax = lp;
                        } else {
                            tfull = 0u;
                            c_all_full = 0u;
                        }
                    }
                    g_hmx_attn_tile_min[tn]  = tmin;
                    g_hmx_attn_tile_max[tn]  = tmax;
                    g_hmx_attn_tile_full[tn] = (uint8_t)tfull;
                    if (tmin < c_min) c_min = tmin;
                    if (tmax > c_max) c_max = tmax;
                }
                j->chunk_min_pos  = c_min;
                j->chunk_max_pos  = c_max;
                j->chunk_all_full = c_all_full;

                // Stage 1a: 4-thread vectorized scan of BOTH K and V chunk scales + K expansion
                uint16_t k_max_h = 0u, v_max_h = 0u;
                if (chunk_len * kd >= 256u && g_ctx.n_threads > 1u) {
                    g_ctx.job_kind = JOB_KIND_HMX_ATTN_SCAN_SC;
                    dispatch_current_job();
                    for (uint32_t t = 0u; t < g_ctx.n_threads; t++) {
                        if ((uint16_t)g_hmx_attn_thr_max[t][0] > k_max_h) k_max_h = (uint16_t)g_hmx_attn_thr_max[t][0];
                        if ((uint16_t)g_hmx_attn_thr_max[t][1] > v_max_h) v_max_h = (uint16_t)g_hmx_attn_thr_max[t][1];
                    }
                } else {
                    k_max_h = hmx_attn_max_finite_f16_slice(j->kv_k_sc + (size_t)s0 * kd, chunk_len * kd);
                    v_max_h = hmx_attn_max_finite_f16_slice(j->kv_v_sc + (size_t)s0 * kd, chunk_len * kd);
                }

                int32_t k_shift = 0, v_shift = 0;
                float k_scale = hmx_attn_pow2_scale(hmx_attn_f16_to_f32(k_max_h), 2, &k_shift);
                float v_scale = hmx_attn_pow2_scale(hmx_attn_f16_to_f32(v_max_h), 3, &v_shift);
                j->k_exp_shift = k_shift;
                j->k_score_mul = k_scale * (1.0f / 127.0f);
                j->v_exp_shift = v_shift;
                j->v_out_scale = v_scale * (1.0f / 127.0f);

                g_ctx.job_kind = JOB_KIND_HMX_ATTN_EXP_K;
                dispatch_current_job();
                thread_handoff_sync();
                uint64_t te1 = read_utimer();
                attn_sub[0] += te1 - te0;

#if defined(AEGON_HMX_HOST_SIM) && !defined(__hexagon__)
                if (g_hmx_attn_sim_fail_after >= 0) {
                    if (g_hmx_attn_sim_fail_after == 0) {
                        g_hmx_attn_sim_fail_after = -1;
                        __atomic_store_n(&g_hmx.ok, 0u, __ATOMIC_RELEASE);
                        g_hmx.step = HMX_STEP_RUNTIME_OFF;
                        hmx_release_op_lock();
                        return 0;
                    }
                    g_hmx_attn_sim_fail_after--;
                }
#endif

                // Stage 2: HMX S = Q * K^T (output tiles already have activation layout for P!)
                const uint8_t *bias_p = j->bias_vtcm;
                for (uint32_t ta = 0u; ta < na; ta++) {
                    const uint8_t *q_ta = j->q_vtcm + (size_t)ta * kd * HMX_TILE_BYTES;
                    uint8_t *s_ta       = j->sp_vtcm + (size_t)ta * nt * HMX_TILE_BYTES;
                    for (uint32_t tn = 0u; tn < nt; tn++) {
                        hmx_f16_mul_tiles(
                            q_ta,
                            j->kv_vtcm + (size_t)tn * kd * HMX_TILE_BYTES,
                            kd,
                            bias_p,
                            s_ta + (size_t)tn * HMX_TILE_BYTES
                        );
                    }
                }
                hmx_wait_tile(j->sp_vtcm + ((size_t)na * nt - 1u) * HMX_TILE_BYTES);
                uint64_t ts0 = read_utimer();
                attn_sub[1] += ts0 - te1;

                // Stage 3: 4-thread HVX online softmax S -> P in place in sp_vtcm
                g_ctx.job_kind = JOB_KIND_HMX_ATTN_SOFTMAX;
                dispatch_current_job();
                uint64_t tv0 = read_utimer();
                attn_sub[2] += tv0 - ts0;

                // Stage 1b: 4-thread HVX V expansion (overlays kv_vtcm; v_exp_shift already computed!)
                g_ctx.job_kind = JOB_KIND_HMX_ATTN_EXP_V;
                dispatch_current_job();
                thread_handoff_sync();
                uint64_t th0 = read_utimer();
                attn_sub[0] += th0 - tv0;

                // Stage 4: HMX O_chunk = P * V
                for (uint32_t ta = 0u; ta < na; ta++) {
                    const uint8_t *p_ta = j->sp_vtcm + (size_t)ta * nt * HMX_TILE_BYTES;
                    uint8_t *o_ta       = j->o_vtcm  + (size_t)ta * kd * HMX_TILE_BYTES;
                    for (uint32_t gd = 0u; gd < kd; gd++) {
                        hmx_f16_mul_tiles(
                            p_ta,
                            j->kv_vtcm + (size_t)gd * nt * HMX_TILE_BYTES,
                            nt,
                            bias_p,
                            o_ta + (size_t)gd * HMX_TILE_BYTES
                        );
                    }
                }
                hmx_wait_tile(j->o_vtcm + ((size_t)na * kd - 1u) * HMX_TILE_BYTES);
                uint64_t to0 = read_utimer();
                attn_sub[1] += to0 - th0;

                // Stage 5: 4-thread HVX f32 accumulate into attn_b (+ fused /sum on last chunk)
                g_ctx.job_kind = JOB_KIND_HMX_ATTN_ACC_O;
                dispatch_current_job();
                attn_sub[3] += read_utimer() - to0;
            }
        }
    }
    return 1;
#endif
}

#endif // AEGON_HMX_ATTN_INC
