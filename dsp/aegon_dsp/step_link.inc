#define STEP_LINK_STOP 0xFFFFFFFFu
#define STEP_LINK_MAX_SYNC 16u

typedef struct {
    uint32_t cmd_seq;
    uint32_t method;
    uint32_t n_sync;
    uint32_t sync_bytes;
    uint32_t sync_va[STEP_LINK_MAX_SYNC];
    uint16_t sync_len_128[STEP_LINK_MAX_SYNC];
    uint32_t _pad0[4];
    float    aux[128];
    qwen4_moe_step_desc_t step;
    uint32_t _pad1[1];
    uint32_t done_seq;
    int32_t  rc;
    uint32_t _pad2[30];
    uint64_t stats[4];
    uint32_t _pad3[24];
    qwen4_route_out_t route;
    float    h_out[4 * 2048];
} step_link_t;
_Static_assert(__builtin_offsetof(step_link_t, sync_len_128) == 80u, "step_link_t sync_len_128 ABI mismatch with Rust StepLinkMem");
_Static_assert(__builtin_offsetof(step_link_t, aux) == 128u, "step_link_t ABI mismatch with Rust StepLinkMem");
_Static_assert(__builtin_offsetof(step_link_t, step) == 640u, "step_link_t step ABI mismatch with Rust StepLinkMem");
_Static_assert(__builtin_offsetof(step_link_t, done_seq) == 1152u, "step_link_t ABI mismatch with Rust StepLinkMem");
_Static_assert(__builtin_offsetof(step_link_t, done_seq) % 128u == 0u, "step_link_t host and DSP sections must not share a 128B cache line");
_Static_assert(__builtin_offsetof(step_link_t, stats) == 1280u, "step_link_t ABI mismatch with Rust StepLinkMem");
_Static_assert(__builtin_offsetof(step_link_t, route) == 1408u, "step_link_t route ABI mismatch with Rust StepLinkMem");
_Static_assert(__builtin_offsetof(step_link_t, h_out) == 1536u, "step_link_t ABI mismatch with Rust StepLinkMem");
_Static_assert(sizeof(step_link_t) == 1536u + 4u * 2048u * sizeof(float), "step_link_t ABI size mismatch with Rust StepLinkMem");

static void run_step_link_sync_slice(uint32_t tid) {
    const step_link_t *m = (const step_link_t *)g_ctx.step_link_mem;
    uint32_t nt = g_ctx.n_threads;
    for (uint32_t i = 0; i < m->n_sync; i++) {
        uint32_t sb = m->sync_len_128[i] ? ((uint32_t)m->sync_len_128[i] << 7) : m->sync_bytes;
        uint32_t chunk = ((sb + nt - 1u) / nt + 127u) & ~127u;
        uint32_t b0 = tid * chunk;
        if (b0 >= sb) continue;
        uint32_t len = sb - b0;
        if (len > chunk) len = chunk;
        udma_dcache_clean_range((const uint8_t *)(uintptr_t)m->sync_va[i] + b0, len);
    }
}

static int32_t step_link_run(step_link_t *m) {
    if (m->method == 8u) {
        if (!g_ctx.initialized) return -1;
        const qwen4_layer_desc_t *L = (const qwen4_layer_desc_t *)&m->step;
        if (!qwen4_layer_desc_ok(L)) return -2;
        uint32_t h_bytes = L->hc_count * L->hidden_size * (uint32_t)sizeof(float);
        udma_dcache_clean_range(m->h_out, h_bytes);
        remote_arg pra[6];
        pra[0].buf.pv = (void *)L;
        pra[0].buf.nLen = sizeof(*L);
        pra[1].buf.pv = m->aux;
        pra[1].buf.nLen = sizeof(m->aux);
        pra[2].buf.pv = m->h_out;
        pra[2].buf.nLen = h_bytes;
        pra[3].buf.pv = &m->route;
        pra[3].buf.nLen = sizeof(m->route);
        pra[4].buf.pv = m->stats;
        pra[4].buf.nLen = sizeof(m->stats);
        uint32_t want_la = (m->sync_bytes != 0u) ? 1u : 0u;
        if (want_la) {
            pra[5].buf.pv = m->h_out;
            pra[5].buf.nLen = L->hidden_size * (uint32_t)sizeof(float);
        }
        return op_run_qwen4_layer_start(pra, 3u, want_la ? 3u : 2u);
    }
    if (m->method != 9u && m->method != 14u && m->method != 15u) return -99;
    if (!g_ctx.initialized) return -1;
    if (m->n_sync > STEP_LINK_MAX_SYNC) return -2;
    uint64_t sync_ticks = 0u;
    if (m->n_sync > 0u) {
        uint64_t ts0 = read_utimer();
        g_ctx.step_link_mem = m;
        g_ctx.job_kind = JOB_KIND_STEP_LINK_SYNC;
        dispatch_current_job();
        sync_ticks = read_utimer() - ts0;
    }
    remote_arg pra[5];
    pra[0].buf.pv = &m->step;
    pra[0].buf.nLen = sizeof(m->step);
    if (m->method == 14u) {
        pra[1].buf.pv = m->stats;
        pra[1].buf.nLen = sizeof(m->stats);
        int32_t rc = op_run_qwen4_moe_hits(pra, 1u, 1u);
        m->stats[0] = sync_ticks;
        return rc;
    }
    pra[1].buf.pv = m->aux;
    pra[1].buf.nLen = sizeof(m->aux);
    pra[2].buf.pv = &m->route;
    pra[2].buf.nLen = sizeof(m->route);
    pra[3].buf.pv = m->h_out;
    pra[3].buf.nLen = sizeof(m->h_out);
    pra[4].buf.pv = m->stats;
    pra[4].buf.nLen = sizeof(m->stats);
    int32_t rc = (m->method == 9u) ? op_run_qwen4_moe_and_next(pra, 2u, 3u) : op_run_qwen4_moe_finish(pra, 2u, 3u);
    m->stats[0] = sync_ticks;
    return rc;
}

static int op_step_link_serve(remote_arg *pra, uint32_t n_in, uint32_t n_out) {
    (void)n_out;
    if (n_in < 1u || pra[0].buf.nLen < 12u) return -1;
    const uint32_t *p = (const uint32_t *)pra[0].buf.pv;
    step_link_t *m = (step_link_t *)(uintptr_t)p[0];
    uint32_t last = p[1];
    uint32_t idle_limit = p[2];
    if (m == NULL || (((uintptr_t)m) & 127u) != 0u) return -2;

    uint64_t t_idle = read_utimer();
    for (;;) {
        udma_dcache_clean_range(m, 128u);
        uint32_t seq = __atomic_load_n(&m->cmd_seq, __ATOMIC_ACQUIRE);
        if (seq == last) {
            if (read_utimer() - t_idle > idle_limit) return 0;
#ifdef __hexagon__
            __asm__ volatile("pause(#64)");
#endif
            continue;
        }
        udma_dcache_clean_range(m, 1152u);
        uint32_t stop = (m->method == STEP_LINK_STOP);
        m->rc = stop ? 0 : step_link_run(m);
        if (!stop) {
            uint32_t out_bytes = 256u;
            if (m->method == 8u) {
                if (m->sync_bytes != 0u && m->rc == 0) {
                    const qwen4_layer_desc_t *L = (const qwen4_layer_desc_t *)&m->step;
                    out_bytes += L->hidden_size * 4u;
                }
            } else {
                if (m->method != 14u && m->step.return_h_streams == 1u) out_bytes += m->step.hc * m->step.hs * 4u;
                if (m->method != 14u && m->step.return_h_streams == 2u) out_bytes += m->step.hs * 4u;
            }
            udma_dcache_clean_range(m->stats, out_bytes);
        }
        last = seq;
        __atomic_store_n(&m->done_seq, seq, __ATOMIC_RELEASE);
        udma_dcache_clean_range(&m->done_seq, 128u);
        if (stop) return 0;
        t_idle = read_utimer();
    }
}
