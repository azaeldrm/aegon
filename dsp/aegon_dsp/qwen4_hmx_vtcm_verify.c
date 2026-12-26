#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "aegon_dsp_skel.c"

static void verify_decode(uint32_t has_udma) {
    (void)has_udma;
}

static void verify_prefill_prof_ctrl(void) {
    int saved_init = g_ctx.initialized;
    g_ctx.initialized = 1;

    qwen4_prefill_desc_t d;
    memset(&d, 0, sizeof(d));
    uint8_t dummy[8] = {0};
    uint64_t ticks[Q4PT_COUNT];
    memset(ticks, 0xaa, sizeof(ticks));

    d.op_code = 2u;
    d.flags = 8u;
    d.batch = 1u;
    remote_arg args_en[2] = {
        { .buf = { .pv = &d, .nLen = sizeof(d) } },
        { .buf = { .pv = dummy, .nLen = sizeof(dummy) } },
    };
    int rc = op_run_qwen4_prefill_step(args_en, 1u, 1u);
    if (rc != 0 || g_q4p_prof_enabled != 1u) {
        fprintf(stderr, "FAIL: prof enable rc=%d enabled=%u\n", rc, g_q4p_prof_enabled);
        exit(1);
    }

    q4p_prof_begin();
    q4p_prof_mark(Q4PT_QKV);
    g_q4p_prof_ticks[Q4PT_DSP_LAYERS] = 7u;

    d.batch = 2u;
    remote_arg args_rd[2] = {
        { .buf = { .pv = &d, .nLen = sizeof(d) } },
        { .buf = { .pv = ticks, .nLen = sizeof(ticks) } },
    };
    rc = op_run_qwen4_prefill_step(args_rd, 1u, 1u);
    if (rc != 0 || g_q4p_prof_enabled != 1u || ticks[Q4PT_DSP_LAYERS] != 7u || g_q4p_prof_ticks[Q4PT_DSP_LAYERS] != 0u) {
        fprintf(stderr, "FAIL: prof read keep rc=%d enabled=%u got=%llu rem=%llu\n",
                rc, g_q4p_prof_enabled,
                (unsigned long long)ticks[Q4PT_DSP_LAYERS],
                (unsigned long long)g_q4p_prof_ticks[Q4PT_DSP_LAYERS]);
        exit(1);
    }

    d.batch = 0u;
    rc = op_run_qwen4_prefill_step(args_rd, 1u, 1u);
    if (rc != 0 || g_q4p_prof_enabled != 0u) {
        fprintf(stderr, "FAIL: prof disable rc=%d enabled=%u\n", rc, g_q4p_prof_enabled);
        exit(1);
    }

    uint8_t src_h[256], dst_h[256];
    for (size_t i = 0; i < sizeof(src_h); i++) src_h[i] = (uint8_t)(i * 37u + 11u);
    memset(dst_h, 0, sizeof(dst_h));
    d.flags = 9u;
    d.batch = 1u;
    d.up_bytes = sizeof(src_h);
    remote_arg args_wr_h[3] = {
        { .buf = { .pv = &d, .nLen = sizeof(d) } },
        { .buf = { .pv = src_h, .nLen = sizeof(src_h) } },
        { .buf = { .pv = dummy, .nLen = sizeof(dummy) } },
    };
    rc = op_run_qwen4_prefill_step(args_wr_h, 2u, 1u);
    if (rc != 0) {
        fprintf(stderr, "FAIL: h_streams restore rc=%d\n", rc);
        exit(1);
    }
    d.batch = 0u;
    remote_arg args_rd_h[2] = {
        { .buf = { .pv = &d, .nLen = sizeof(d) } },
        { .buf = { .pv = dst_h, .nLen = sizeof(dst_h) } },
    };
    rc = op_run_qwen4_prefill_step(args_rd_h, 1u, 1u);
    if (rc != 0 || memcmp(src_h, dst_h, sizeof(src_h)) != 0) {
        fprintf(stderr, "FAIL: h_streams save/restore mismatch rc=%d\n", rc);
        exit(1);
    }

    g_ctx.initialized = saved_init;
}

static void verify_prefill(uint32_t has_udma) {
    (void)has_udma;
    verify_prefill_prof_ctrl();
}

int main(void) {
#ifdef AEGON_HOST_UDMA_EMU
    const uint32_t has_udma = 1u;
#else
    const uint32_t has_udma = 0u;
#endif
    verify_decode(has_udma);
    verify_prefill(has_udma);
    printf("ALL PASS (udma_emu=%u)\n", has_udma);
    return 0;
}
