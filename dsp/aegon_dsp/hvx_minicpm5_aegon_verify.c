// Host HVX-emulated end-to-end verification harness for GqaDense-MoE (MiniCPM5-15B)
// in the new 4 KiB-aligned .aegon 2D expert layout (all Q2_G64, all Q3_G32, and mixed
// Q2_G64/Q3_G32 with per-layer Hadamard rotation had_log2=6, layer 0 dense, top-16 of 160).
//
// Exercises the production Hexagon v75 DSP skeleton (`dsp/aegon_dsp/aegon_dsp_skel.c`) across:
//   1. Single-token decode (Method 7 dense L0 + Method 8 + fused Method 9 + Method 3 lm_head)
//   2. Split hit/miss StepLink decode (Method 27 serving Method 14 + Method 15 with per-slot
//      sync_len_128 across small Q2_G64 and large Q3_G32 slots, verified by AEGON_TEST_DCACHE_HOOK)
//   3. StepLink pause + speculative verify B=4 (Method 12 + Method 16 + Method 10) + rollback
//   4. Batched prefill B=6 (Method 12 + Method 16, hit/miss chunks)
//   5. Large-batch prefill B=20 (Method 12 + Method 16, 20 x top-16 across 160 experts)
//
// Outputs decode logits to a file for cross-checking against the Rust CPU oracle (aegon-cpu).

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>

#define AEGON_TEST_DCACHE_HOOK 1
static void aegon_test_dcache_clean_hook(const void *addr, uint32_t len);

#include "aegon_dsp_skel.c"

#define MAKE_SCALAR(method, n_in, n_out) \
    ((((uint32_t)(method) & 0x1fu) << 24) | (((uint32_t)(n_in) & 0xffu) << 16) | (((uint32_t)(n_out) & 0xffu) << 8))

typedef struct {
    int       active;
    uint32_t  n_slots;
    uintptr_t base[STEP_LINK_MAX_SYNC];
    uint32_t  limit[STEP_LINK_MAX_SYNC];
    uint32_t  stride[STEP_LINK_MAX_SYNC];
    uint8_t  *cov[STEP_LINK_MAX_SYNC];
    int       oob_error;
} dcache_probe_t;

static dcache_probe_t g_dcache_probe;
static pthread_mutex_t g_dcache_probe_mu = PTHREAD_MUTEX_INITIALIZER;

static void aegon_test_dcache_clean_hook(const void *addr, uint32_t len) {
    if (!__atomic_load_n(&g_dcache_probe.active, __ATOMIC_ACQUIRE)) return;
    if (len == 0u) return;
    uintptr_t a0 = (uintptr_t)addr;
    uintptr_t a1 = a0 + (uintptr_t)len;
    pthread_mutex_lock(&g_dcache_probe_mu);
    int matched = 0;
    for (uint32_t i = 0u; i < g_dcache_probe.n_slots; i++) {
        uintptr_t b = g_dcache_probe.base[i];
        uintptr_t e_str = b + (uintptr_t)g_dcache_probe.stride[i];
        uintptr_t e_lim = b + (uintptr_t)g_dcache_probe.limit[i];
        if (a0 >= b && a0 < e_str) {
            matched = 1;
            if (a1 > e_lim || a1 > e_str) {
                g_dcache_probe.oob_error = 1;
            } else {
                uintptr_t p = a0 & ~(uintptr_t)31u;
                while (p < a1) {
                    size_t line = (size_t)((p - b) >> 5);
                    g_dcache_probe.cov[i][line] = 1u;
                    p += 32u;
                }
            }
            break;
        }
    }
    if (!matched) {
        // StepLink also cleans its own mailbox (cmd/stats/done_seq); ignore mailbox addresses.
    }
    pthread_mutex_unlock(&g_dcache_probe_mu);
}

static void *xalloc_low32(size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "mmap(MAP_32BIT, %zu) failed\n", sz);
        exit(98);
    }
    uintptr_t u = (uintptr_t)p;
    if (u == 0u || u + sz > (uintptr_t)0xFFFFFFFFu) {
        fprintf(stderr, "MAP_32BIT pointer out of 32-bit range: %p\n", p);
        exit(98);
    }
    memset(p, 0, sz);
    return p;
}

static void xfree_low32(void *p, size_t bytes) {
    if (!p) return;
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    munmap(p, sz);
}

static void fread_exact(FILE *f, void *dst, size_t n) {
    if (n == 0u) return;
    if (fread(dst, 1u, n, f) != n) {
        fprintf(stderr, "short read (%zu bytes)\n", n);
        exit(97);
    }
}

typedef struct {
    uint32_t magic;
    uint32_t hs;
    uint32_t inter_dense;
    uint32_t exp_inter;
    uint32_t shexp_inter;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t n_moe_layers;
    uint32_t vocab_size;
    uint32_t kv_cap;
    uint32_t n_tokens;
    uint32_t n_long_tokens;
    uint32_t exps_had_log2;
    uint32_t moe_mode; // 3=Q2_G64, 4=Q3_G32, 5=MIXED
    uint32_t dense_slab_bytes;
    uint32_t moe_slab_bytes;
    uint32_t state_bytes;
    uint32_t lm_head_bytes;
    uint32_t lm_head_sc_off;
    float    rms_norm_eps;
    float    rope_theta;
    float    attention_scale;
    float    routed_scaling;
    float    router_norm_eps;
} minicpm5_fixture_hdr_t;

typedef struct {
    uint32_t dtype_id;
    uint32_t payload_bytes;
    uint32_t slot_stride;
    uint8_t *buf;
    uint32_t dsp_va;
} exp_slot_t;

typedef struct {
    minicpm5_fixture_hdr_t hdr;
    qwen35_slab_desc_t     dense_desc;
    uint8_t               *dense_slab;
    qwen4_layer_desc_t    *moe_descs;
    uint8_t               *moe_slab;
    exp_slot_t            *experts; // [n_moe_layers * num_experts]
    float                 *final_norm;
    uint8_t               *lm_head;
    float                 *embds;   // [n_long_tokens * hs]
    uint8_t               *state_buf;
    float                 *inv_freq;
} fixture_t;

static void fill_rope_aux(const fixture_t *F, uint32_t pos, float *aux_128) {
    memset(aux_128, 0, 128u * sizeof(float));
    uint32_t half = F->hdr.rotary_dim >> 1;
    for (uint32_t i = 0u; i < half; i++) {
        float ang = (float)pos * F->inv_freq[i];
        aux_128[i] = cosf(ang);
        aux_128[64u + i] = sinf(ang);
    }
}

static void host_rmsnorm(const float *x, const float *w, uint32_t n, float eps, float *out) {
    double ss = 0.0;
    for (uint32_t i = 0u; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (uint32_t i = 0u; i < n; i++) out[i] = x[i] * inv * w[i];
}

static uint32_t exp_gate_bytes(const fixture_t *F, uint32_t dt) {
    uint32_t sc_off = 0u, hi_off = 0u, tot = 0u;
    if (dt == AEGON_EXP_DTYPE_Q2_G64) {
        aegon_q2g64_mat_layout(F->hdr.exp_inter, F->hdr.hs, &sc_off, &tot);
    } else if (dt == AEGON_EXP_DTYPE_Q2_G32) {
        aegon_q2g32_mat_layout(F->hdr.exp_inter, F->hdr.hs, &sc_off, &tot);
    } else {
        aegon_q3g32_mat_layout(F->hdr.exp_inter, F->hdr.hs, &hi_off, &sc_off, &tot);
    }
    return tot;
}

static qwen4_moe_step_desc_t make_step_desc(
    const fixture_t *F,
    uint32_t rel,
    uint32_t pos,
    const uint32_t *eids,
    const float *weights,
    const uint8_t *slots,
    uint32_t count,
    int fuse_next
) {
    qwen4_moe_step_desc_t s;
    memset(&s, 0, sizeof(s));
    s.top_k = count;
    s.hs = F->hdr.hs;
    s.hc = 1u;
    s.inter = F->hdr.exp_inter;
    s.exps_had_log2 = F->hdr.exps_had_log2;
    s.total_top_k = F->hdr.top_k;
    if (F->hdr.moe_mode == 5u) {
        s.gate_is_q4k = 5u;
        uint32_t packed = 0u;
        for (uint32_t i = 0u; i < count; i++) {
            const exp_slot_t *es = &F->experts[rel * F->hdr.num_experts + eids[i]];
            packed |= (es->dtype_id & 3u) << (2u * i);
            s.exp_dsp_va[i] = es->dsp_va;
            s.top_w[i] = weights[i];
            s.exp_slot[i] = slots[i];
        }
        s.up_is_q4k = packed;
    } else {
        uint32_t dt = (F->hdr.moe_mode == 3u) ? AEGON_EXP_DTYPE_Q2_G64 : AEGON_EXP_DTYPE_Q3_G32;
        uint32_t gb = exp_gate_bytes(F, dt);
        s.gate_bytes = gb;
        s.up_bytes = gb;
        s.gate_is_q4k = F->hdr.moe_mode;
        for (uint32_t i = 0u; i < count; i++) {
            const exp_slot_t *es = &F->experts[rel * F->hdr.num_experts + eids[i]];
            s.exp_dsp_va[i] = es->dsp_va;
            s.top_w[i] = weights[i];
            s.exp_slot[i] = slots[i];
        }
    }
    if (fuse_next) {
        if (rel + 1u < F->hdr.n_moe_layers) {
            s.has_next_layer = 1u;
            s.next_layer = F->moe_descs[rel + 1u];
            s.next_layer.pos = pos;
            s.next_layer.state_dsp_va = (uint32_t)(uintptr_t)F->state_buf;
        } else {
            s.return_h_streams = 1u;
        }
    }
    return s;
}

static qwen4_prefill_desc_t make_prefill_moe_desc(
    const fixture_t *F,
    uint32_t rel,
    uint32_t pos0,
    uint32_t batch,
    uint32_t n_groups,
    uint32_t extra_flags,
    int fuse_next
) {
    qwen4_prefill_desc_t d;
    memset(&d, 0, sizeof(d));
    d.op_code = 1u;
    d.batch = batch;
    d.hs = F->hdr.hs;
    d.hc = 1u;
    d.inter = F->hdr.exp_inter;
    d.n_groups = n_groups;
    d.exps_had_log2 = F->hdr.exps_had_log2;
    d.top_k = F->hdr.top_k;
    uint32_t dt_flag = 0u;
    if (F->hdr.moe_mode == 5u) {
        dt_flag = Q4P_FLAG_MIXED_DTYPE;
    } else if (F->hdr.moe_mode == 3u) {
        dt_flag = 8u;
        uint32_t gb = exp_gate_bytes(F, AEGON_EXP_DTYPE_Q2_G64);
        d.gate_bytes = gb;
        d.up_bytes = gb;
    } else {
        dt_flag = Q4P_FLAG_IS_Q3G32;
        uint32_t gb = exp_gate_bytes(F, AEGON_EXP_DTYPE_Q3_G32);
        d.gate_bytes = gb;
        d.up_bytes = gb;
    }
    d.flags = extra_flags | dt_flag;
    if (fuse_next && rel + 1u < F->hdr.n_moe_layers) {
        d.flags |= 16u;
        d.layer = F->moe_descs[rel + 1u];
        d.layer.pos = pos0;
        d.layer.state_dsp_va = (uint32_t)(uintptr_t)F->state_buf;
    }
    return d;
}

static int run_lm_head_dsp(const fixture_t *F, uint32_t batch, const float *h_b, float *logits_b) {
    uint32_t hs = F->hdr.hs;
    uint32_t vocab = F->hdr.vocab_size;
    float *norm_b = (float *)calloc((size_t)batch * hs, sizeof(float));
    for (uint32_t t = 0u; t < batch; t++) {
        host_rmsnorm(h_b + (size_t)t * hs, F->final_norm, hs, F->hdr.rms_norm_eps, norm_b + (size_t)t * hs);
    }
    uint32_t dummy = 0u;
    uint64_t stats[4] = {0};
    int rc = 0;
    if (batch == 1u) {
        uint32_t params[8] = {
            vocab, hs, F->hdr.lm_head_sc_off, 1u,
            (uint32_t)(uintptr_t)F->lm_head, 0xFFFFFFFFu, 0u, 0u
        };
        remote_arg pra[5];
        pra[0].buf.pv = &dummy;  pra[0].buf.nLen = 4u;
        pra[1].buf.pv = norm_b;  pra[1].buf.nLen = hs * 4u;
        pra[2].buf.pv = params;  pra[2].buf.nLen = sizeof(params);
        pra[3].buf.pv = logits_b; pra[3].buf.nLen = vocab * 4u;
        pra[4].buf.pv = stats;   pra[4].buf.nLen = sizeof(stats);
        rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(3, 3, 2), pra);
    } else {
        uint32_t params[8] = {
            vocab, hs, F->hdr.lm_head_sc_off, batch,
            (uint32_t)(uintptr_t)F->lm_head, 0u, 0u, 0u
        };
        remote_arg pra[5];
        pra[0].buf.pv = &dummy;  pra[0].buf.nLen = 4u;
        pra[1].buf.pv = norm_b;  pra[1].buf.nLen = (size_t)batch * hs * 4u;
        pra[2].buf.pv = params;  pra[2].buf.nLen = sizeof(params);
        pra[3].buf.pv = logits_b; pra[3].buf.nLen = (size_t)batch * vocab * 4u;
        pra[4].buf.pv = stats;   pra[4].buf.nLen = sizeof(stats);
        rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(10, 3, 2), pra);
    }
    free(norm_b);
    return rc;
}

// ============================================================================
// Live StepLink (Method 27) thread helper matching production StepLink
// ============================================================================
typedef struct {
    step_link_t *mem;
    uint32_t     dsp_va;
    uint32_t     last_done;
    int          rc;
    int          done;
} link_thr_arg_t;

static void *link_worker_fn(void *arg) {
    link_thr_arg_t *A = (link_thr_arg_t *)arg;
    uint32_t params[3] = { A->dsp_va, A->last_done, 0x7FFFFFFFu };
    remote_arg pra[1];
    pra[0].buf.pv = params;
    pra[0].buf.nLen = sizeof(params);
    A->rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(27, 1, 0), pra);
    __atomic_store_n(&A->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

typedef struct {
    step_link_t   *sl;
    link_thr_arg_t warg;
    pthread_t      th;
    int            active;
    uint32_t       seq;
} live_link_t;

static void live_link_init(live_link_t *L) {
    memset(L, 0, sizeof(*L));
    L->sl = (step_link_t *)xalloc_low32(sizeof(step_link_t));
}

static int live_link_pause(live_link_t *L) {
    if (!L->active) return 0;
    L->seq++;
    L->sl->method = STEP_LINK_STOP;
    L->sl->n_sync = 0u;
    __atomic_store_n(&L->sl->cmd_seq, L->seq, __ATOMIC_RELEASE);
    pthread_join(L->th, NULL);
    L->active = 0;
    return L->warg.rc;
}

static void live_link_destroy(live_link_t *L) {
    (void)live_link_pause(L);
    xfree_low32(L->sl, sizeof(step_link_t));
    L->sl = NULL;
}

static int live_link_post_wait(
    live_link_t *L,
    uint32_t method,
    const qwen4_moe_step_desc_t *step,
    const float *aux,
    const uint32_t *sync_va,
    const uint32_t *sync_lens,
    uint32_t n_sync,
    qwen4_route_out_t *route_out,
    float *h_out,
    uint32_t hs
) {
    uint32_t prev_seq = L->seq;
    L->seq++;
    L->sl->method = method;
    L->sl->n_sync = n_sync;
    uint32_t max_len = 0u;
    memset(L->sl->sync_len_128, 0, sizeof(L->sl->sync_len_128));
    for (uint32_t i = 0u; i < n_sync; i++) {
        uint32_t rounded = (sync_lens[i] + 127u) & ~127u;
        L->sl->sync_va[i] = sync_va[i];
        L->sl->sync_len_128[i] = (uint16_t)(rounded >> 7);
        if (rounded > max_len) max_len = rounded;
    }
    L->sl->sync_bytes = max_len;
    memcpy(L->sl->aux, aux, 128u * sizeof(float));
    L->sl->step = *step;
    __atomic_store_n(&L->sl->cmd_seq, L->seq, __ATOMIC_RELEASE);
    if (!L->active) {
        L->warg.mem = L->sl;
        L->warg.dsp_va = (uint32_t)(uintptr_t)L->sl;
        L->warg.last_done = prev_seq;
        L->warg.rc = 0;
        L->warg.done = 0;
        if (pthread_create(&L->th, NULL, link_worker_fn, &L->warg) != 0) return -1;
        L->active = 1;
    }
    for (uint32_t it = 0u; it < 5000000u; it++) {
        if (__atomic_load_n(&L->sl->done_seq, __ATOMIC_ACQUIRE) == L->seq) {
            if (L->sl->rc != 0) return L->sl->rc;
            if (route_out) *route_out = L->sl->route;
            if (h_out && step->return_h_streams == 1u) {
                memcpy(h_out, L->sl->h_out, (size_t)hs * sizeof(float));
            }
            return 0;
        }
        if (__atomic_load_n(&L->warg.done, __ATOMIC_ACQUIRE) != 0) return -2;
        usleep(10);
    }
    return -3;
}

// Run 1 token: Method 7 (layer 0 dense) + Method 8/9 (or split StepLink Method 14/15) + Method 3 (lm_head).
static int run_single_token(
    const fixture_t *F,
    uint32_t pos,
    uint32_t tok_idx,
    int use_step_link_split,
    live_link_t *link,
    float *logits_out
) {
    uint32_t hs = F->hdr.hs;
    uint32_t top_k = F->hdr.top_k;
    float aux[128];
    fill_rope_aux(F, pos, aux);

    float *h = (float *)calloc(hs, sizeof(float));
    float *h_out = (float *)calloc(hs, sizeof(float));
    memcpy(h, F->embds + (size_t)tok_idx * hs, (size_t)hs * sizeof(float));

    // Layer 0 dense via Method 7
    if (link) {
        int prc = live_link_pause(link);
        if (prc != 0) { free(h); free(h_out); return prc; }
    }
    qwen35_slab_desc_t sd = F->dense_desc;
    sd.pos = pos;
    sd.state_dsp_va = (uint32_t)(uintptr_t)F->state_buf;
    uint32_t dummy_in = 0u, dummy_out = 0u;
    uint64_t dstats[8] = {0};
    remote_arg m7[7];
    m7[0].buf.pv = &dummy_in;  m7[0].buf.nLen = 4u;
    m7[1].buf.pv = &sd;        m7[1].buf.nLen = sizeof(sd);
    m7[2].buf.pv = aux;        m7[2].buf.nLen = sizeof(aux);
    m7[3].buf.pv = h;          m7[3].buf.nLen = hs * 4u;
    m7[4].buf.pv = h_out;      m7[4].buf.nLen = hs * 4u;
    m7[5].buf.pv = &dummy_out; m7[5].buf.nLen = 4u;
    m7[6].buf.pv = dstats;     m7[6].buf.nLen = sizeof(dstats);
    int rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(7, 4, 3), m7);
    if (rc != 0) { free(h); free(h_out); return rc; }
    memcpy(h, h_out, (size_t)hs * sizeof(float));

    // MoE layers 1..n_moe_layers
    qwen4_route_out_t route, next_route;
    memset(&route, 0, sizeof(route));
    memset(&next_route, 0, sizeof(next_route));
    uint64_t stats[4] = {0};

    // Method 8 for first MoE layer
    qwen4_layer_desc_t ld0 = F->moe_descs[0];
    ld0.pos = pos;
    ld0.state_dsp_va = (uint32_t)(uintptr_t)F->state_buf;
    remote_arg m8[5];
    m8[0].buf.pv = &ld0;   m8[0].buf.nLen = sizeof(ld0);
    m8[1].buf.pv = aux;    m8[1].buf.nLen = sizeof(aux);
    m8[2].buf.pv = h;      m8[2].buf.nLen = hs * 4u;
    m8[3].buf.pv = &route; m8[3].buf.nLen = sizeof(route);
    m8[4].buf.pv = stats;  m8[4].buf.nLen = sizeof(stats);
    rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(8, 3, 2), m8);
    if (rc != 0) { free(h); free(h_out); return rc; }

    for (uint32_t rel = 0u; rel < F->hdr.n_moe_layers; rel++) {
        if (!use_step_link_split) {
            uint8_t slots[16];
            for (uint32_t k = 0u; k < top_k; k++) slots[k] = (uint8_t)k;
            qwen4_moe_step_desc_t step = make_step_desc(
                F, rel, pos, route.top_idx, route.top_w, slots, top_k, 1
            );
            float dummy_h = 0.0f;
            remote_arg m9[5];
            m9[0].buf.pv = &step;       m9[0].buf.nLen = sizeof(step);
            m9[1].buf.pv = aux;         m9[1].buf.nLen = sizeof(aux);
            m9[2].buf.pv = &next_route; m9[2].buf.nLen = sizeof(next_route);
            m9[3].buf.pv = (step.return_h_streams == 1u) ? h : &dummy_h;
            m9[3].buf.nLen = (step.return_h_streams == 1u) ? (hs * 4u) : 4u;
            m9[4].buf.pv = stats;       m9[4].buf.nLen = sizeof(stats);
            rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(9, 2, 3), m9);
            if (rc != 0) { free(h); free(h_out); return rc; }
        } else {
            // Split top-16 into alternating hits (even k -> Method 14) and misses (odd k -> Method 15)
            // over StepLink with per-slot sync_len_128 + dcache bounds check!
            uint32_t hit_eids[16], miss_eids[16];
            float hit_w[16], miss_w[16];
            uint8_t hit_slots[16], miss_slots[16];
            uint32_t n_hit = 0u, n_miss = 0u;
            uint32_t sync_va[16], sync_lens[16];

            memset(&g_dcache_probe, 0, sizeof(g_dcache_probe));
            for (uint32_t k = 0u; k < top_k; k++) {
                if ((k & 1u) == 0u) {
                    hit_eids[n_hit] = route.top_idx[k];
                    hit_w[n_hit] = route.top_w[k];
                    hit_slots[n_hit] = (uint8_t)k;
                    n_hit++;
                } else {
                    uint32_t eid = route.top_idx[k];
                    const exp_slot_t *es = &F->experts[rel * F->hdr.num_experts + eid];
                    miss_eids[n_miss] = eid;
                    miss_w[n_miss] = route.top_w[k];
                    miss_slots[n_miss] = (uint8_t)k;
                    uint32_t slen = es->payload_bytes + 128u;
                    if (slen > es->slot_stride) slen = es->slot_stride;
                    slen = (slen + 127u) & ~127u;
                    sync_va[n_miss] = es->dsp_va;
                    sync_lens[n_miss] = slen;
                    g_dcache_probe.base[n_miss] = (uintptr_t)es->buf;
                    g_dcache_probe.limit[n_miss] = slen;
                    g_dcache_probe.stride[n_miss] = es->slot_stride;
                    g_dcache_probe.cov[n_miss] = (uint8_t *)calloc((size_t)(slen >> 5), 1u);
                    n_miss++;
                }
            }
            g_dcache_probe.n_slots = n_miss;

            qwen4_moe_step_desc_t hit_step = make_step_desc(
                F, rel, pos, hit_eids, hit_w, hit_slots, n_hit, 0
            );
            rc = live_link_post_wait(link, 14u, &hit_step, aux, NULL, NULL, 0u, NULL, NULL, hs);
            if (rc != 0) {
                for (uint32_t i = 0u; i < n_miss; i++) free(g_dcache_probe.cov[i]);
                free(h); free(h_out); return rc;
            }

            qwen4_moe_step_desc_t miss_step = make_step_desc(
                F, rel, pos, miss_eids, miss_w, miss_slots, n_miss, 1
            );
            __atomic_store_n(&g_dcache_probe.active, 1, __ATOMIC_RELEASE);
            rc = live_link_post_wait(
                link, 15u, &miss_step, aux, sync_va, sync_lens, n_miss, &next_route, h, hs
            );
            __atomic_store_n(&g_dcache_probe.active, 0, __ATOMIC_RELEASE);

            int probe_err = g_dcache_probe.oob_error;
            for (uint32_t i = 0u; i < n_miss; i++) {
                uint32_t n_lines = sync_lens[i] >> 5;
                for (uint32_t l = 0u; l < n_lines; l++) {
                    if (g_dcache_probe.cov[i][l] == 0u) {
                        probe_err = 3;
                        break;
                    }
                }
                free(g_dcache_probe.cov[i]);
            }
            if (rc != 0 || probe_err != 0) {
                fprintf(stderr, "StepLink split sync/exec failed rc=%d probe_err=%d\n", rc, probe_err);
                free(h); free(h_out); return rc ? rc : -70;
            }
        }
        route = next_route;
    }

    if (link) {
        int prc = live_link_pause(link);
        if (prc != 0) { free(h); free(h_out); return prc; }
    }
    if (logits_out) {
        rc = run_lm_head_dsp(F, 1u, h, logits_out);
    }
    free(h);
    free(h_out);
    return rc;
}

// Run a batched chunk of `batch` tokens at `pos0` (Method 12 dense L0 + Method 16 MoE + optional Method 10 lm_head).
static int run_batch_tokens(
    const fixture_t *F,
    uint32_t pos0,
    uint32_t tok0,
    uint32_t batch,
    int split_hit_miss_chunks,
    float *logits_b_out // if non-NULL: [batch * vocab]
) {
    uint32_t hs = F->hdr.hs;
    uint32_t top_k = F->hdr.top_k;
    float *h_in = (float *)calloc((size_t)batch * hs, sizeof(float));
    float *h_out = (float *)calloc((size_t)batch * hs, sizeof(float));
    float *aux_b = (float *)calloc((size_t)batch * 128u, sizeof(float));
    for (uint32_t t = 0u; t < batch; t++) {
        memcpy(h_in + (size_t)t * hs, F->embds + (size_t)(tok0 + t) * hs, (size_t)hs * sizeof(float));
        fill_rope_aux(F, pos0 + t, aux_b + (size_t)t * 128u);
    }

    // Layer 0 dense via Method 12
    qwen35_slab_desc_t sd = F->dense_desc;
    sd.pos = pos0;
    sd.state_dsp_va = (uint32_t)(uintptr_t)F->state_buf;
    uint32_t dummy_in = 0u, dummy_out = 0u;
    uint64_t dstats[8] = {0};
    remote_arg m12[7];
    m12[0].buf.pv = &dummy_in;  m12[0].buf.nLen = 4u;
    m12[1].buf.pv = &sd;        m12[1].buf.nLen = sizeof(sd);
    m12[2].buf.pv = aux_b;      m12[2].buf.nLen = (size_t)batch * 128u * 4u;
    m12[3].buf.pv = h_in;       m12[3].buf.nLen = (size_t)batch * hs * 4u;
    m12[4].buf.pv = h_out;      m12[4].buf.nLen = (size_t)batch * hs * 4u;
    m12[5].buf.pv = &dummy_out; m12[5].buf.nLen = 4u;
    m12[6].buf.pv = dstats;     m12[6].buf.nLen = sizeof(dstats);
    int rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(12, 4, 3), m12);
    if (rc != 0) { free(h_in); free(h_out); free(aux_b); return rc; }
    memcpy(h_in, h_out, (size_t)batch * hs * sizeof(float));

    qwen4_route_out_t routes[Q4_PREFILL_MAX_B];
    memset(routes, 0, sizeof(routes));
    uint64_t stats[4] = {0};

    // Method 16 op_code=0 for first MoE layer
    qwen4_prefill_desc_t tdesc;
    memset(&tdesc, 0, sizeof(tdesc));
    tdesc.op_code = 0u;
    tdesc.batch = batch;
    tdesc.flags = 1u;
    tdesc.hs = hs;
    tdesc.hc = 1u;
    tdesc.inter = F->hdr.exp_inter;
    tdesc.top_k = top_k;
    tdesc.layer = F->moe_descs[0];
    tdesc.layer.pos = pos0;
    tdesc.layer.state_dsp_va = (uint32_t)(uintptr_t)F->state_buf;
    remote_arg m16t[5];
    m16t[0].buf.pv = &tdesc;  m16t[0].buf.nLen = sizeof(tdesc);
    m16t[1].buf.pv = aux_b;   m16t[1].buf.nLen = (size_t)batch * 128u * 4u;
    m16t[2].buf.pv = h_in;    m16t[2].buf.nLen = (size_t)batch * hs * 4u;
    m16t[3].buf.pv = routes;  m16t[3].buf.nLen = (size_t)batch * sizeof(qwen4_route_out_t);
    m16t[4].buf.pv = stats;   m16t[4].buf.nLen = sizeof(stats);
    rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(16, 3, 2), m16t);
    if (rc != 0) { free(h_in); free(h_out); free(aux_b); return rc; }

    qwen4_exp_group_t *groups = (qwen4_exp_group_t *)calloc(F->hdr.num_experts, sizeof(qwen4_exp_group_t));
    int *eid_to_g = (int *)malloc(F->hdr.num_experts * sizeof(int));

    for (uint32_t rel = 0u; rel < F->hdr.n_moe_layers; rel++) {
        for (uint32_t e = 0u; e < F->hdr.num_experts; e++) eid_to_g[e] = -1;
        uint32_t n_groups = 0u;
        for (uint32_t t = 0u; t < batch; t++) {
            for (uint32_t k = 0u; k < top_k; k++) {
                uint32_t eid = routes[t].top_idx[k];
                int gi = eid_to_g[eid];
                if (gi < 0) {
                    gi = (int)n_groups++;
                    eid_to_g[eid] = gi;
                    memset(&groups[gi], 0, sizeof(qwen4_exp_group_t));
                    const exp_slot_t *es = &F->experts[rel * F->hdr.num_experts + eid];
                    groups[gi].exp_dsp_va = es->dsp_va;
                }
                uint32_t pos_in_g = groups[gi].n_toks++;
                groups[gi].tok_idx[pos_in_g] = (uint8_t)t;
                groups[gi].tok_k[pos_in_g] = (uint8_t)k;
                groups[gi].tok_w[pos_in_g] = routes[t].top_w[k];
            }
        }
        if (F->hdr.moe_mode == 5u) {
            for (uint32_t e = 0u; e < F->hdr.num_experts; e++) {
                int gi = eid_to_g[e];
                if (gi >= 0) {
                    const exp_slot_t *es = &F->experts[rel * F->hdr.num_experts + e];
                    groups[gi].n_toks = AEGON_GRP_PACK_NTOKS(groups[gi].n_toks, es->dtype_id);
                }
            }
        }

        int can_fuse_next = (rel + 1u < F->hdr.n_moe_layers);
        uint32_t split_at = (split_hit_miss_chunks && n_groups >= 4u) ? (n_groups / 2u) : n_groups;
        float dummy_h = 0.0f;

        if (split_at < n_groups) {
            // Chunk 1: prequant + first half of groups
            qwen4_prefill_desc_t d1 = make_prefill_moe_desc(F, rel, pos0, batch, split_at, 1u, 0);
            remote_arg a1[4];
            a1[0].buf.pv = &d1;      a1[0].buf.nLen = sizeof(d1);
            a1[1].buf.pv = groups;   a1[1].buf.nLen = (size_t)split_at * sizeof(qwen4_exp_group_t);
            a1[2].buf.pv = &dummy_h; a1[2].buf.nLen = 4u;
            a1[3].buf.pv = stats;    a1[3].buf.nLen = sizeof(stats);
            rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(16, 2, 2), a1);
            if (rc != 0) break;

            // Chunk 2: remaining groups + inject + optional fuse next / return h_out
            uint32_t rem = n_groups - split_at;
            uint32_t f2 = 2u | (!can_fuse_next ? 4u : 0u);
            qwen4_prefill_desc_t d2 = make_prefill_moe_desc(F, rel, pos0, batch, rem, f2, can_fuse_next);
            remote_arg a2[4];
            a2[0].buf.pv = &d2;                a2[0].buf.nLen = sizeof(d2);
            a2[1].buf.pv = groups + split_at;  a2[1].buf.nLen = (size_t)rem * sizeof(qwen4_exp_group_t);
            if (can_fuse_next) {
                a2[2].buf.pv = routes; a2[2].buf.nLen = (size_t)batch * sizeof(qwen4_route_out_t);
            } else {
                a2[2].buf.pv = h_in;   a2[2].buf.nLen = (size_t)batch * hs * 4u;
            }
            a2[3].buf.pv = stats; a2[3].buf.nLen = sizeof(stats);
            rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(16, 2, 2), a2);
            if (rc != 0) break;
        } else {
            uint32_t f1 = 1u | 2u | (!can_fuse_next ? 4u : 0u);
            qwen4_prefill_desc_t d1 = make_prefill_moe_desc(F, rel, pos0, batch, n_groups, f1, can_fuse_next);
            remote_arg a1[4];
            a1[0].buf.pv = &d1;    a1[0].buf.nLen = sizeof(d1);
            a1[1].buf.pv = groups; a1[1].buf.nLen = (size_t)n_groups * sizeof(qwen4_exp_group_t);
            if (can_fuse_next) {
                a1[2].buf.pv = routes; a1[2].buf.nLen = (size_t)batch * sizeof(qwen4_route_out_t);
            } else {
                a1[2].buf.pv = h_in;   a1[2].buf.nLen = (size_t)batch * hs * 4u;
            }
            a1[3].buf.pv = stats; a1[3].buf.nLen = sizeof(stats);
            rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(16, 2, 2), a1);
            if (rc != 0) break;
        }
    }

    free(groups);
    free(eid_to_g);
    if (rc == 0 && logits_b_out) {
        rc = run_lm_head_dsp(F, batch, h_in, logits_b_out);
    }
    free(h_in);
    free(h_out);
    free(aux_b);
    return rc;
}

static size_t count_bit_diffs(const float *a, const float *b, size_t n, float *max_abs_out) {
    size_t diffs = 0u;
    float ma = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4u);
        memcpy(&ub, &b[i], 4u);
        if (ua != ub) diffs++;
        float d = fabsf(a[i] - b[i]);
        if (d > ma) ma = d;
    }
    if (max_abs_out) *max_abs_out = ma;
    return diffs;
}

static uint32_t argmax_f32(const float *x, uint32_t n) {
    uint32_t best = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        if (x[i] > x[best]) best = i;
    }
    return best;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <fixture.bin> <out_logits.bin>\n", argv[0]);
        return 1;
    }
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    FILE *fp = fopen(in_path, "rb");
    if (!fp) {
        fprintf(stderr, "failed to open %s\n", in_path);
        return 2;
    }

    fixture_t F;
    memset(&F, 0, sizeof(F));
    fread_exact(fp, &F.hdr, sizeof(F.hdr));
    if (F.hdr.magic != 0x41454735u) {
        fprintf(stderr, "bad fixture magic 0x%08x\n", F.hdr.magic);
        fclose(fp);
        return 3;
    }

    fread_exact(fp, &F.dense_desc, sizeof(F.dense_desc));
    F.dense_slab = (uint8_t *)xalloc_low32(F.hdr.dense_slab_bytes);
    fread_exact(fp, F.dense_slab, F.hdr.dense_slab_bytes);
    F.dense_desc.slab_dsp_va = (uint32_t)(uintptr_t)F.dense_slab;

    F.moe_descs = (qwen4_layer_desc_t *)calloc(F.hdr.n_moe_layers, sizeof(qwen4_layer_desc_t));
    fread_exact(fp, F.moe_descs, (size_t)F.hdr.n_moe_layers * sizeof(qwen4_layer_desc_t));
    F.moe_slab = (uint8_t *)xalloc_low32(F.hdr.moe_slab_bytes);
    fread_exact(fp, F.moe_slab, F.hdr.moe_slab_bytes);
    for (uint32_t r = 0u; r < F.hdr.n_moe_layers; r++) {
        F.moe_descs[r].slab_dsp_va = (uint32_t)(uintptr_t)F.moe_slab;
    }

    uint32_t total_exps = F.hdr.n_moe_layers * F.hdr.num_experts;
    F.experts = (exp_slot_t *)calloc(total_exps, sizeof(exp_slot_t));
    for (uint32_t i = 0u; i < total_exps; i++) {
        uint32_t meta[3];
        fread_exact(fp, meta, sizeof(meta));
        F.experts[i].dtype_id = meta[0];
        F.experts[i].payload_bytes = meta[1];
        F.experts[i].slot_stride = meta[2];
        F.experts[i].buf = (uint8_t *)xalloc_low32(meta[2]);
        fread_exact(fp, F.experts[i].buf, meta[1]);
        F.experts[i].dsp_va = (uint32_t)(uintptr_t)F.experts[i].buf;
    }

    F.final_norm = (float *)calloc(F.hdr.hs, sizeof(float));
    fread_exact(fp, F.final_norm, (size_t)F.hdr.hs * sizeof(float));

    F.lm_head = (uint8_t *)xalloc_low32(F.hdr.lm_head_bytes);
    fread_exact(fp, F.lm_head, F.hdr.lm_head_bytes);

    F.embds = (float *)calloc((size_t)F.hdr.n_long_tokens * F.hdr.hs, sizeof(float));
    fread_exact(fp, F.embds, (size_t)F.hdr.n_long_tokens * F.hdr.hs * sizeof(float));
    fclose(fp);

    F.state_buf = (uint8_t *)xalloc_low32(F.hdr.state_bytes);
    F.inv_freq = (float *)calloc(F.hdr.rotary_dim >> 1, sizeof(float));
    for (uint32_t i = 0u; i < (F.hdr.rotary_dim >> 1); i++) {
        F.inv_freq[i] = 1.0f / powf(F.hdr.rope_theta, (float)(2u * i) / (float)F.hdr.rotary_dim);
    }

    // Init persistent 4-HVX pool + 8 MB VTCM (Method 2)
    uint32_t init_in[3] = { 4u, 8u * 1024u * 1024u, 0u };
    uint64_t init_out[4] = {0};
    remote_arg ipra[2];
    ipra[0].buf.pv = init_in;  ipra[0].buf.nLen = sizeof(init_in);
    ipra[1].buf.pv = init_out; ipra[1].buf.nLen = sizeof(init_out);
    int rc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(2, 1, 1), ipra);
    if (rc != 0) {
        fprintf(stderr, "op_init failed rc=%d\n", rc);
        return 10;
    }

    uint32_t n_tok = F.hdr.n_tokens;
    uint32_t vocab = F.hdr.vocab_size;
    float *decode_logits = (float *)calloc((size_t)n_tok * vocab, sizeof(float));
    float *split_logits  = (float *)calloc((size_t)n_tok * vocab, sizeof(float));
    float *verify_logits = (float *)calloc(4u * vocab, sizeof(float));
    float *prefill_logits = (float *)calloc((size_t)n_tok * vocab, sizeof(float));

    // 1. Single-token decode (Method 7 + Method 8 + fused Method 9 + Method 3)
    memset(F.state_buf, 0, F.hdr.state_bytes);
    for (uint32_t t = 0u; t < n_tok; t++) {
        rc = run_single_token(&F, t, t, 0, NULL, decode_logits + (size_t)t * vocab);
        if (rc != 0) {
            fprintf(stderr, "single-token decode failed at t=%u rc=%d\n", t, rc);
            return 20;
        }
    }

    // 2. Split hit/miss + StepLink (Method 27 serving Method 14 + Method 15 with per-slot sync_len_128)
    live_link_t link;
    live_link_init(&link);
    memset(F.state_buf, 0, F.hdr.state_bytes);
    for (uint32_t t = 0u; t < n_tok; t++) {
        rc = run_single_token(&F, t, t, 1, &link, split_logits + (size_t)t * vocab);
        if (rc != 0) {
            fprintf(stderr, "StepLink split decode failed at t=%u rc=%d\n", t, rc);
            live_link_destroy(&link);
            return 30;
        }
    }
    float max_abs = 0.0f;
    size_t diffs = count_bit_diffs(decode_logits, split_logits, (size_t)n_tok * vocab, &max_abs);
    if (diffs != 0u) {
        fprintf(stderr, "StepLink split decode mismatch: %zu bit diffs (max_abs=%.6e)\n", diffs, max_abs);
        live_link_destroy(&link);
        return 31;
    }

    // 3. StepLink pause + Speculative Verify B=4 (Method 12 + Method 16 + Method 10) + Rollback (keep=2)
    memset(F.state_buf, 0, F.hdr.state_bytes);
    for (uint32_t t = 0u; t < 2u; t++) {
        rc = run_single_token(&F, t, t, 1, &link, NULL);
        if (rc != 0) {
            fprintf(stderr, "pre-verify decode failed at t=%u rc=%d\n", t, rc);
            live_link_destroy(&link);
            return 40;
        }
    }
    rc = live_link_pause(&link);
    if (rc != 0) {
        fprintf(stderr, "StepLink pause before verify failed rc=%d\n", rc);
        live_link_destroy(&link);
        return 41;
    }
    rc = run_batch_tokens(&F, 2u, 2u, 4u, 1, verify_logits);
    if (rc != 0) {
        fprintf(stderr, "verify B=4 failed rc=%d\n", rc);
        live_link_destroy(&link);
        return 42;
    }
    diffs = count_bit_diffs(decode_logits + 2u * vocab, verify_logits, 4u * vocab, &max_abs);
    if (diffs != 0u) {
        fprintf(stderr, "verify B=4 mismatch vs decode: %zu bit diffs (max_abs=%.6e)\n", diffs, max_abs);
        live_link_destroy(&link);
        return 43;
    }
    // Roll back pos from 6 -> 4 (keep=2 of 4), then decode tokens 4 & 5 via StepLink!
    float *rb_logits = (float *)calloc(2u * vocab, sizeof(float));
    for (uint32_t t = 4u; t < 6u; t++) {
        rc = run_single_token(&F, t, t, 1, &link, rb_logits + (size_t)(t - 4u) * vocab);
        if (rc != 0) {
            fprintf(stderr, "post-rollback decode failed at t=%u rc=%d\n", t, rc);
            live_link_destroy(&link);
            return 44;
        }
    }
    diffs = count_bit_diffs(decode_logits + 4u * vocab, rb_logits, 2u * vocab, &max_abs);
    free(rb_logits);
    if (diffs != 0u) {
        fprintf(stderr, "post-rollback decode mismatch: %zu bit diffs (max_abs=%.6e)\n", diffs, max_abs);
        live_link_destroy(&link);
        return 45;
    }
    live_link_destroy(&link);

    // 4. Batched prefill B=n_tokens (6) with hit/miss chunk split -> 0-bit exact match!
    memset(F.state_buf, 0, F.hdr.state_bytes);
    rc = run_batch_tokens(&F, 0u, 0u, n_tok, 1, prefill_logits);
    if (rc != 0) {
        fprintf(stderr, "prefill B=%u failed rc=%d\n", n_tok, rc);
        return 50;
    }
    diffs = count_bit_diffs(decode_logits, prefill_logits, (size_t)n_tok * vocab, &max_abs);
    if (diffs != 0u) {
        fprintf(stderr, "prefill B=%u mismatch vs decode: %zu bit diffs (max_abs=%.6e)\n", n_tok, diffs, max_abs);
        return 51;
    }

    // 5. Large-batch prefill B=n_long_tokens (20, 20 x top-16 across 160 experts)
    if (F.hdr.n_long_tokens > n_tok && F.hdr.n_long_tokens <= Q4_PREFILL_MAX_B) {
        uint32_t nl = F.hdr.n_long_tokens;
        float *long_dec_last = (float *)calloc(vocab, sizeof(float));
        float *long_pre_all  = (float *)calloc((size_t)nl * vocab, sizeof(float));
        memset(F.state_buf, 0, F.hdr.state_bytes);
        for (uint32_t t = 0u; t < nl; t++) {
            rc = run_single_token(&F, t, t, 0, NULL, (t + 1u == nl) ? long_dec_last : NULL);
            if (rc != 0) {
                fprintf(stderr, "long decode failed at t=%u rc=%d\n", t, rc);
                return 60;
            }
        }
        memset(F.state_buf, 0, F.hdr.state_bytes);
        rc = run_batch_tokens(&F, 0u, 0u, nl, 1, long_pre_all);
        if (rc != 0) {
            fprintf(stderr, "long prefill B=%u failed rc=%d\n", nl, rc);
            return 61;
        }
        const float *long_pre_last = long_pre_all + (size_t)(nl - 1u) * vocab;
        (void)count_bit_diffs(long_dec_last, long_pre_last, vocab, &max_abs);
        uint32_t a0 = argmax_f32(long_dec_last, vocab);
        uint32_t a1 = argmax_f32(long_pre_last, vocab);
        if (max_abs > 1e-3f || a0 != a1) {
            fprintf(stderr, "long prefill B=%u mismatch: max_abs=%.6e argmax %u vs %u\n", nl, max_abs, a0, a1);
            return 62;
        }
        free(long_dec_last);
        free(long_pre_all);
    }

    // Write decode logits to output file for Rust CPU-oracle comparison.
    FILE *of = fopen(out_path, "wb");
    if (!of) {
        fprintf(stderr, "failed to open output %s\n", out_path);
        return 70;
    }
    if (fwrite(decode_logits, sizeof(float), (size_t)n_tok * vocab, of) != (size_t)n_tok * vocab) {
        fprintf(stderr, "short write to %s\n", out_path);
        fclose(of);
        return 71;
    }
    fclose(of);

    printf("MINICPM5_AEGON_VERIFY PASS mode=%u had=%u top_k=%u/%u B=%u/%u (decode==StepLink_split==verify_B4==rollback==prefill_B%u 0-bit exact)\n",
           F.hdr.moe_mode, F.hdr.exps_had_log2, F.hdr.top_k, F.hdr.num_experts, n_tok, F.hdr.n_long_tokens, n_tok);

    (void)aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(5, 0, 0), NULL);
    free(decode_logits);
    free(split_logits);
    free(verify_logits);
    free(prefill_logits);
    free(F.inv_freq);
    free(F.final_norm);
    free(F.embds);
    free(F.moe_descs);
    for (uint32_t i = 0u; i < total_exps; i++) xfree_low32(F.experts[i].buf, F.experts[i].slot_stride);
    free(F.experts);
    xfree_low32(F.dense_slab, F.hdr.dense_slab_bytes);
    xfree_low32(F.moe_slab, F.hdr.moe_slab_bytes);
    xfree_low32(F.lm_head, F.hdr.lm_head_bytes);
    xfree_low32(F.state_buf, F.hdr.state_bytes);
    return 0;
}
