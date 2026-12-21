//! Host HVX emulator & CPU-oracle verification tests for Wave 2 LFM models:
//! - LFM3-1.7B: ShortConv (k=7), FullAttn (rot=64, theta=1000), SlidingAttn (rot=128, theta=10000,
//!   window=256), sandwich norms, per-head sigmoid gate, dual RoPE, Method 29 one-call + DSP argmax,
//!   sliding ring wrap (> 256 tokens) & lossless Method 18 rollback.
//! - LFM2.5-8B-A1B: Dense ShortConv (k=3) + MoE FullAttn & MoE ShortConv (k=3) trunks, 32 experts
//!   (top_k=4, inter=1792, no shared expert, sigmoid+bias router), step_link (Method 27) vs Method 16
//!   0-bit identity, Method 18 rollback, exact free-VA expert cache slot budget.
//! - Target-side aux-hidden tap (DSpark contract) across dense (Methods 7/12/29) and MoE
//!   (Methods 9/15/16/step_link).
//! - Canonical `HandoffState` and zero-shuffle `VhfTransferView` roundtrips against `Qwen35CpuSession`.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::OnceLock;

use aegon_core::config::{DenseLayerKind, Qwen35Config};
use aegon_core::format::{DATA_ALIGN, DType, align_up};
use aegon_core::handoff::{HandoffState, KvLayerF16, KvStateHandoff, LayerState, VhfTransferView};
use aegon_core::quant::{
    f32_to_f16, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
    quantize_act_q8_g32,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::kernels::gemv_view_pool;
use aegon_cpu::pool::CpuPool;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_cpu::test_ref::{RefKeyBuilder, get_or_compute};
use aegon_hexagon::qwen35_dsp::{
    HEXAGON_MAX_MAPPED_RPCMEM_BYTES, QWEN35_LAYER_FULL_ATTN, QWEN35_LAYER_SHORTCONV,
    QWEN35_LAYER_SLIDING_ATTN, QWEN35_SLAB_FLAG_DUAL_ROPE, QWEN35_SLAB_FLAG_HEAD_GATE,
    QWEN35_SLAB_FLAG_QK_NORM, QWEN35_SLAB_FLAG_SANDWICH_NORM, Qwen35HexLayerOff,
    Qwen35HexStateLayout, build_qwen35_hexagon_vhf_layers, check_qwen35_hexagon_memory_budget,
    export_qwen35_state_from_bytes, fill_qwen35_mrope_aux, import_qwen35_state_into_bytes,
    import_qwen35_vhf_into_bytes, validate_qwen35_hexagon_config,
};
use aegon_hexagon::qwen4_moe_dsp::plan_expert_cache_slabs_for_va;
use aegon_hexagon::{DspTop2, q4_stripe_rearrange_in_place};

const LFM3_Q4_PATH: &str = "/srv/code/aegon/.local/models/lfm3-1.7b-q4.aegon";
const LFM3_Q3M_PATH: &str = "/srv/code/aegon/.local/models/lfm3-1.7b-q3m.aegon";
const LFM25_Q4_PATH: &str = "/srv/code/aegon/.local/models/lfm2.5-8b-q4.aegon";
const LFM25_Q3M_PATH: &str = "/srv/code/aegon/.local/models/lfm2.5-8b-q3m.aegon";

const MAX_SLAB_LAYERS: usize = 16;
const MAX_RESTORE_ENTRIES: usize = 64;
const Q4_LAYER_FLAG_STD_RESIDUAL: u32 = 1 << 0;
const Q4_LAYER_FLAG_KV_FP16: u32 = 1 << 1;
const Q4_LAYER_FLAG_UNGATED_ATTN: u32 = 1 << 3;
const Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS: u32 = 1 << 4;
const Q4_LAYER_FLAG_NO_SHEXP_GATE: u32 = 1 << 5;
const Q4_LAYER_FLAG_SHORTCONV: u32 = 1 << 6;
const EXP_FMT_Q4_STRIPE: u32 = 6;
const Q4P_FLAG_EXP_Q4_STRIPE: u32 = 1 << 6;
const MAT_STRIPE_BIT_BASE: u32 = 20;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestQwen35LayerDesc {
    layer_idx: u32,
    is_full_attn: u32,
    attn_norm_off: u32,
    post_attn_norm_off: u32,
    qkv_qs_off: u32,
    qkv_sc_off: u32,
    gate_dn_qs_off: u32,
    gate_dn_sc_off: u32,
    ssm_out_qs_off: u32,
    ssm_out_sc_off: u32,
    ssm_alpha_f32_off: u32,
    ssm_beta_f32_off: u32,
    ssm_conv1d_off: u32,
    ssm_a_off: u32,
    ssm_dt_bias_off: u32,
    ssm_norm_off: u32,
    state_conv_off: u32,
    state_s_off: u32,
    snap_conv_off: u32,
    snap_s_off: u32,
    q_qs_off: u32,
    q_sc_off: u32,
    k_qs_off: u32,
    k_sc_off: u32,
    v_qs_off: u32,
    v_sc_off: u32,
    o_qs_off: u32,
    o_sc_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    kv_k_off: u32,
    kv_v_off: u32,
    ffn_gate_qs_off: u32,
    ffn_gate_sc_off: u32,
    ffn_up_qs_off: u32,
    ffn_up_sc_off: u32,
    ffn_down_qs_off: u32,
    ffn_down_sc_off: u32,
    q3_mask: u32,
    qkv_hi_off: u32,
    gate_dn_hi_off: u32,
    ssm_out_hi_off: u32,
    q_hi_off: u32,
    k_hi_off: u32,
    v_hi_off: u32,
    o_hi_off: u32,
    ffn_gate_hi_off: u32,
    ffn_up_hi_off: u32,
    ffn_down_hi_off: u32,
    mat_dtypes: u32,
    had_log2_pack: u32,
    post_op_norm_off: u32,
    post_ffn_norm_off: u32,
    head_gate_f32_off: u32,
}
const _: () = assert!(std::mem::size_of::<TestQwen35LayerDesc>() == 216);

#[repr(C)]
#[derive(Clone, Copy)]
struct TestQwen35SlabDesc {
    num_layers: u32,
    pos: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    ssm_num_k_heads: u32,
    ssm_num_v_heads: u32,
    ssm_state_size: u32,
    ssm_inner_size: u32,
    kv_capacity: u32,
    rms_norm_eps: f32,
    slab_dsp_va: u32,
    state_dsp_va: u32,
    snap_dsp_va: u32,
    snap_step_stride: u32,
    attention_scale: f32,
    flags: u32,
    conv_kernel: u32,
    sliding_window: u32,
    layers: [TestQwen35LayerDesc; MAX_SLAB_LAYERS],
}
const _: () = assert!(std::mem::size_of::<TestQwen35SlabDesc>() == 88 + MAX_SLAB_LAYERS * 216);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestQwen4LayerDesc {
    is_full_attn: u32,
    pos: u32,
    hidden_size: u32,
    hc_count: u32,
    hc_lowrank: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    ssm_num_k_heads: u32,
    ssm_num_v_heads: u32,
    ssm_state_size: u32,
    ssm_inner_size: u32,
    num_experts: u32,
    top_k: u32,
    shexp_inter: u32,
    kv_capacity: u32,
    rms_norm_eps: f32,
    slab_dsp_va: u32,
    state_dsp_va: u32,
    hc_attn_norm_off: u32,
    hc_attn_down_qs_off: u32,
    hc_attn_down_sc_off: u32,
    hc_attn_up_qs_off: u32,
    hc_attn_up_sc_off: u32,
    qkv_gate_qs_off: u32,
    qkv_gate_sc_off: u32,
    beta_alpha_f32_off: u32,
    ssm_out_qs_off: u32,
    ssm_out_sc_off: u32,
    ssm_conv1d_off: u32,
    ssm_a_off: u32,
    ssm_dt_bias_off: u32,
    ssm_norm_off: u32,
    state_conv_off: u32,
    state_s_off: u32,
    q_qs_off: u32,
    q_sc_off: u32,
    k_qs_off: u32,
    k_sc_off: u32,
    v_qs_off: u32,
    v_sc_off: u32,
    o_qs_off: u32,
    o_sc_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    kv_k_off: u32,
    kv_v_off: u32,
    hc_ffn_norm_off: u32,
    hc_ffn_down_qs_off: u32,
    hc_ffn_down_sc_off: u32,
    hc_ffn_up_qs_off: u32,
    hc_ffn_up_sc_off: u32,
    router_f32_off: u32,
    shexp_gate_inp_off: u32,
    shexp_gate_qs_off: u32,
    shexp_gate_sc_off: u32,
    shexp_up_qs_off: u32,
    shexp_up_sc_off: u32,
    shexp_down_qs_off: u32,
    shexp_down_sc_off: u32,
    mat_dtypes: u32,
    had_log2_pack: u32,
    qkv_gate_hi_off: u32,
    ssm_out_hi_off: u32,
    q_hi_off: u32,
    k_hi_off: u32,
    v_hi_off: u32,
    o_hi_off: u32,
    shexp_gate_hi_off: u32,
    shexp_up_hi_off: u32,
    shexp_down_hi_off: u32,
    layer_flags: u32,
    attention_scale: f32,
    router_bias_f32_off: u32,
    routed_scaling: f32,
    router_norm_eps: f32,
    layer_idx: u32,
}
const _: () = assert!(std::mem::size_of::<TestQwen4LayerDesc>() == 312);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestQwen4RouteOut {
    top_idx: [u32; 16],
    top_w: [f32; 16],
}
const _: () = assert!(std::mem::size_of::<TestQwen4RouteOut>() == 128);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestQwen4MoeStepDesc {
    top_k: u32,
    hs: u32,
    hc: u32,
    inter: u32,
    gate_bytes: u32,
    up_bytes: u32,
    gate_is_q4k: u32,
    up_is_q4k: u32,
    down_is_q4k: u32,
    has_next_layer: u32,
    return_h_streams: u32,
    exps_had_log2: u32,
    total_top_k: u32,
    exp_dsp_va: [u32; 16],
    top_w: [f32; 16],
    exp_slot: [u8; 16],
    next_layer: TestQwen4LayerDesc,
}
const _: () = assert!(std::mem::size_of::<TestQwen4MoeStepDesc>() == 508);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestQwen4PrefillDesc {
    op_code: u32,
    batch: u32,
    flags: u32,
    hs: u32,
    hc: u32,
    inter: u32,
    gate_bytes: u32,
    up_bytes: u32,
    n_groups: u32,
    snap_dsp_va: u32,
    snap_step_stride: u32,
    snap_conv_off: u32,
    snap_s_off: u32,
    exps_had_log2: u32,
    top_k: u32,
    layer: TestQwen4LayerDesc,
}
const _: () = assert!(std::mem::size_of::<TestQwen4PrefillDesc>() == 372);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestQwen4ExpGroup {
    exp_dsp_va: u32,
    count: u32,
    tok_idx: [u8; 32],
    tok_rank: [u8; 32],
    tok_w: [f32; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestRestoreEntry {
    dst_off: u32,
    src_off: u32,
    n_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TestRestoreDesc {
    state_dsp_va: u32,
    snap_slot_dsp_va: u32,
    num_entries: u32,
    _pad: u32,
    entries: [TestRestoreEntry; MAX_RESTORE_ENTRIES],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestAuxTapCfg {
    tap_buf_dsp_va: u32,
    row_stride_f32: u32,
    hs: u32,
    num_taps: u32,
    tap_layers: [u32; 8],
}
const _: () = assert!(std::mem::size_of::<TestAuxTapCfg>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestDenseStepDesc {
    arch: u32,
    batch: u32,
    pos0: u32,
    num_slabs: u32,
    hidden_size: u32,
    vocab_size: u32,
    num_layers: u32,
    ple_dim: u32,
    rms_norm_eps: f32,
    mp_scale: f32,
    inv_sqrt2: f32,
    slab_descs_dsp_va: u32,
    kv_state_dsp_va: u32,
    snap_dsp_va: u32,
    snap_step_stride: u32,
    final_norm_dsp_va: u32,
    ple_norm_dsp_va: u32,
    ple_mp_dsp_va: u32,
    ple_mp_is_q3: u32,
    ple_mp_hi_off: u32,
    ple_mp_sc_off: u32,
    lm_head_dsp_va: u32,
    lm_head_sc_off: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TestStepLinkMem {
    cmd_seq: u32,
    method: u32,
    n_sync: u32,
    sync_bytes: u32,
    sync_va: [u32; 16],
    _pad0: [u32; 12],
    aux: [f32; 128],
    step: TestQwen4MoeStepDesc,
    _pad1: [u32; 1],
    done_seq: u32,
    rc: i32,
    _pad2: [u32; 30],
    stats: [u64; 4],
    _pad3: [u32; 24],
    route: TestQwen4RouteOut,
    h_out: [f32; 4 * 2048],
}

fn as_bytes<T>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((v as *const T) as *const u8, std::mem::size_of::<T>()) }
}

fn slice_as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    assert_eq!(b.len() % 4, 0);
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn build_lfm_host_driver() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
        let tmp = std::env::temp_dir();
        let pid = std::process::id();
        let src_path = tmp.join(format!("aegon_lfm_hvx_driver_{pid}.c"));
        let bin_path = tmp.join(format!("aegon_lfm_hvx_driver_{pid}"));

        let driver = r#"
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>

#include "aegon_dsp_skel.c"

#define MAKE_SCALAR(method, n_in, n_out) \
    ((((uint32_t)(method) & 0x1fu) << 24) | (((uint32_t)(n_in) & 0xffu) << 16) | (((uint32_t)(n_out) & 0xffu) << 8))

static void read_exact(void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(STDIN_FILENO, p + got, n - got);
        if (r <= 0) exit(0);
        got += (size_t)r;
    }
}

static void write_exact(const void *src, size_t n) {
    const uint8_t *p = (const uint8_t *)src;
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = write(STDOUT_FILENO, p + sent, n - sent);
        if (w <= 0) exit(99);
        sent += (size_t)w;
    }
}

static uint32_t read_u32(void) { uint32_t v; read_exact(&v, 4); return v; }
static void write_u32(uint32_t v) { write_exact(&v, 4); }
static void write_i32(int32_t v) { write_exact(&v, 4); }

static void *xalloc_low32(size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "mmap MAP_32BIT(%zu) failed\n", sz); exit(98); }
    uintptr_t u = (uintptr_t)p;
    if (u == 0u || u + sz > (uintptr_t)0xFFFFFFFFu) { fprintf(stderr, "MAP_32BIT overflow\n"); exit(98); }
    memset(p, 0, sz);
    return p;
}

typedef struct { uint32_t mbox_va; uint32_t last_seq; uint32_t idle_limit; } sl_arg_t;
static void *sl_thread_fn(void *arg) {
    sl_arg_t a = *(sl_arg_t *)arg;
    free(arg);
    uint32_t p[3] = { a.mbox_va, a.last_seq, a.idle_limit };
    remote_arg pra[1];
    pra[0].buf.pv = p;
    pra[0].buf.nLen = sizeof(p);
    aegon_dsp_skel_handle_invoke(0u, MAKE_SCALAR(27u, 1u, 0u), pra);
    return NULL;
}

int main(void) {
    // Init 4-HVX pool + 8 MB VTCM (Method 1)
    uint32_t init_in[2] = { 4u, 8u * 1024u * 1024u };
    uint64_t init_out[4] = { 0 };
    remote_arg ipra[2];
    ipra[0].buf.pv = init_in; ipra[0].buf.nLen = sizeof(init_in);
    ipra[1].buf.pv = init_out; ipra[1].buf.nLen = sizeof(init_out);
    int irc = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(2u, 1u, 1u), ipra);
    if (irc != 0) { fprintf(stderr, "dsp init failed rc=%d\n", irc); return 1; }

    pthread_t sl_thr;
    int sl_running = 0;

    for (;;) {
        uint32_t cmd = read_u32();
        if (cmd == 0u) { // QUIT
            break;
        } else if (cmd == 1u) { // ALLOC(bytes) -> va
            uint32_t bytes = read_u32();
            void *p = xalloc_low32(bytes);
            write_u32((uint32_t)(uintptr_t)p);
        } else if (cmd == 2u) { // WRITE(va, len, data)
            uint32_t va = read_u32();
            uint32_t len = read_u32();
            read_exact((void *)(uintptr_t)va, len);
            write_u32(0u);
        } else if (cmd == 3u) { // READ(va, len) -> data
            uint32_t va = read_u32();
            uint32_t len = read_u32();
            write_exact((const void *)(uintptr_t)va, len);
        } else if (cmd == 4u) { // INVOKE(method, n_in, n_out, in_lens+in_data, out_lens) -> rc + out_data
            uint32_t method = read_u32();
            uint32_t n_in = read_u32();
            uint32_t n_out = read_u32();
            remote_arg pra[32];
            void *in_bufs[16] = {0};
            void *out_bufs[16] = {0};
            uint32_t out_lens[16] = {0};
            for (uint32_t i = 0; i < n_in; i++) {
                uint32_t len = read_u32();
                void *b = malloc(len ? len : 4u);
                if (len) read_exact(b, len);
                in_bufs[i] = b;
                pra[i].buf.pv = b;
                pra[i].buf.nLen = len;
            }
            for (uint32_t i = 0; i < n_out; i++) {
                uint32_t len = read_u32();
                void *b = calloc(1, len ? len : 4u);
                out_bufs[i] = b;
                out_lens[i] = len;
                pra[n_in + i].buf.pv = b;
                pra[n_in + i].buf.nLen = len;
            }
            int rc = aegon_dsp_skel_handle_invoke(0u, MAKE_SCALAR(method, n_in, n_out), pra);
            write_i32(rc);
            for (uint32_t i = 0; i < n_out; i++) {
                if (out_lens[i]) write_exact(out_bufs[i], out_lens[i]);
                free(out_bufs[i]);
            }
            for (uint32_t i = 0; i < n_in; i++) free(in_bufs[i]);
        } else if (cmd == 5u) { // STEP_LINK_START(mbox_va)
            uint32_t mbox_va = read_u32();
            sl_arg_t *a = (sl_arg_t *)malloc(sizeof(sl_arg_t));
            a->mbox_va = mbox_va;
            a->last_seq = 0u;
            a->idle_limit = 1000000000u;
            pthread_create(&sl_thr, NULL, sl_thread_fn, a);
            sl_running = 1;
            write_u32(0u);
        } else if (cmd == 6u) { // STEP_LINK_CALL(mbox_va, method, next_seq) -> rc
            uint32_t mbox_va = read_u32();
            uint32_t method = read_u32();
            uint32_t seq = read_u32();
            step_link_t *m = (step_link_t *)(uintptr_t)mbox_va;
            m->method = method;
            __atomic_store_n(&m->cmd_seq, seq, __ATOMIC_RELEASE);
            uint64_t t0 = read_utimer();
            while (__atomic_load_n(&m->done_seq, __ATOMIC_ACQUIRE) != seq) {
                if (read_utimer() - t0 > 300000000u) {
                    fprintf(stderr, "step_link timeout waiting for seq=%u\n", seq);
                    exit(95);
                }
                usleep(50);
            }
            write_i32(m->rc);
        } else if (cmd == 7u) { // STEP_LINK_STOP(mbox_va, next_seq)
            uint32_t mbox_va = read_u32();
            uint32_t seq = read_u32();
            if (sl_running) {
                step_link_t *m = (step_link_t *)(uintptr_t)mbox_va;
                m->method = STEP_LINK_STOP;
                __atomic_store_n(&m->cmd_seq, seq, __ATOMIC_RELEASE);
                pthread_join(sl_thr, NULL);
                sl_running = 0;
            }
            write_u32(0u);
        } else {
            fprintf(stderr, "unknown cmd %u\n", cmd);
            exit(96);
        }
    }
    return 0;
}
"#;
        std::fs::write(&src_path, driver).expect("write lfm hvx driver");
        let status = Command::new("gcc")
            .args([
                "-O0",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-function",
                "-Wno-psabi",
                "-pthread",
                "-I",
                dsp_dir.to_str().unwrap(),
                src_path.to_str().unwrap(),
                "-o",
                bin_path.to_str().unwrap(),
                "-lm",
            ])
            .status()
            .expect("compile lfm hvx driver");
        assert!(status.success(), "failed to compile lfm hvx driver");
        let _ = std::fs::remove_file(&src_path);
        bin_path
    })
}

struct HvxEmuClient {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl HvxEmuClient {
    fn spawn() -> Self {
        let bin = build_lfm_host_driver();
        let mut child = Command::new(bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn hvx driver");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        Self { child, stdin, stdout }
    }

    fn write_u32(&mut self, v: u32) {
        self.stdin.write_all(&v.to_le_bytes()).unwrap();
    }

    fn read_u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.stdout.read_exact(&mut b).unwrap();
        u32::from_le_bytes(b)
    }

    fn read_i32(&mut self) -> i32 {
        let mut b = [0u8; 4];
        self.stdout.read_exact(&mut b).unwrap();
        i32::from_le_bytes(b)
    }

    fn alloc(&mut self, bytes: usize) -> u32 {
        self.write_u32(1);
        self.write_u32(bytes as u32);
        self.stdin.flush().unwrap();
        self.read_u32()
    }

    fn write_mem(&mut self, va: u32, data: &[u8]) {
        self.write_u32(2);
        self.write_u32(va);
        self.write_u32(data.len() as u32);
        self.stdin.write_all(data).unwrap();
        self.stdin.flush().unwrap();
        assert_eq!(self.read_u32(), 0);
    }

    fn read_mem(&mut self, va: u32, len: usize) -> Vec<u8> {
        self.write_u32(3);
        self.write_u32(va);
        self.write_u32(len as u32);
        self.stdin.flush().unwrap();
        let mut buf = vec![0u8; len];
        self.stdout.read_exact(&mut buf).unwrap();
        buf
    }

    fn invoke(&mut self, method: u32, ins: &[&[u8]], out_lens: &[usize]) -> (i32, Vec<Vec<u8>>) {
        self.write_u32(4);
        self.write_u32(method);
        self.write_u32(ins.len() as u32);
        self.write_u32(out_lens.len() as u32);
        for inp in ins {
            self.write_u32(inp.len() as u32);
            self.stdin.write_all(inp).unwrap();
        }
        for &ol in out_lens {
            self.write_u32(ol as u32);
        }
        self.stdin.flush().unwrap();
        let rc = self.read_i32();
        let mut outs = Vec::with_capacity(out_lens.len());
        for &ol in out_lens {
            let mut b = vec![0u8; ol];
            if ol > 0 {
                self.stdout.read_exact(&mut b).unwrap();
            }
            outs.push(b);
        }
        (rc, outs)
    }

    fn set_aux_tap(&mut self, cfg: &TestAuxTapCfg) {
        let mut pdesc = TestQwen4PrefillDesc::default();
        pdesc.op_code = 2;
        pdesc.flags = 6;
        let (rc, _) = self.invoke(16, &[as_bytes(&pdesc), as_bytes(cfg)], &[4]);
        assert_eq!(rc, 0, "set_aux_tap failed rc={rc}");
    }

    fn step_link_start(&mut self, mbox_va: u32) {
        self.write_u32(5);
        self.write_u32(mbox_va);
        self.stdin.flush().unwrap();
        assert_eq!(self.read_u32(), 0);
    }

    fn step_link_call(&mut self, mbox_va: u32, method: u32, seq: u32) -> i32 {
        self.write_u32(6);
        self.write_u32(mbox_va);
        self.write_u32(method);
        self.write_u32(seq);
        self.stdin.flush().unwrap();
        self.read_i32()
    }

    fn step_link_stop(&mut self, mbox_va: u32, seq: u32) {
        self.write_u32(7);
        self.write_u32(mbox_va);
        self.write_u32(seq);
        self.stdin.flush().unwrap();
        assert_eq!(self.read_u32(), 0);
    }
}

impl Drop for HvxEmuClient {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(&0u32.to_le_bytes());
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

fn assert_exact_f32_bits(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}[{i}]: bit mismatch {x} ({:#010x}) != {y} ({:#010x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

fn rmsnorm_cpu(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
}

fn apply_rope_cpu(vec: &mut [f32], rot_dim: usize, pos: usize, theta: f32) {
    let half = rot_dim / 2;
    for k in 0..half {
        let inv_f = 1.0f32 / theta.powf((2 * k) as f32 / rot_dim as f32);
        let ang = (pos as f32) * inv_f;
        let (s, c) = ang.sin_cos();
        let x0 = vec[k];
        let x1 = vec[half + k];
        vec[k] = x0 * c - x1 * s;
        vec[half + k] = x0 * s + x1 * c;
    }
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

fn gemv_cpu_weight(pool: &CpuPool, weights: &WeightSource, name: &str, x: &[f32], rows: usize) -> Vec<f32> {
    let cols = x.len();
    let mut act_q = vec![0i8; cols];
    let mut act_sc = vec![0.0f32; cols / 32];
    let mut act_sum = vec![0i32; cols / 32];
    quantize_act_q8_g32(x, &mut act_q, &mut act_sc, &mut act_sum);
    let view = weights.matrix(name).unwrap();
    let mut out = vec![0.0f32; rows];
    gemv_view_pool(pool, view, x, &act_q, &act_sc, &act_sum, &mut out);
    out
}

fn pack_q4_striped_into(
    weights: &WeightSource,
    slab: &mut Vec<u8>,
    name: &str,
    rows: usize,
    cols: usize,
) -> (u32, u32) {
    let off = align_up(slab.len() as u64, DATA_ALIGN) as usize;
    let total = q4_g32_total_bytes(rows, cols);
    slab.resize(off + total, 0);
    weights.write_matrix_as_q4_soa(name, &mut slab[off..off + total]).unwrap();
    q4_stripe_rearrange_in_place(&mut slab[off..off + total], rows, cols);
    let sc_off = off + q4_g32_scales_offset(rows, cols);
    (off as u32, sc_off as u32)
}

fn pack_f32_into(slab: &mut Vec<u8>, v: &[f32]) -> u32 {
    let off = align_up(slab.len() as u64, DATA_ALIGN) as usize;
    slab.resize(off + v.len() * 4, 0);
    for (i, &x) in v.iter().enumerate() {
        slab[off + i * 4..off + i * 4 + 4].copy_from_slice(&x.to_le_bytes());
    }
    off as u32
}

fn transpose_shortconv_w(w: &[f32], hs: usize, k: usize) -> Vec<f32> {
    assert_eq!(w.len(), hs * k);
    let mut wt = vec![0.0f32; hs * k];
    for j in 0..k {
        for d in 0..hs {
            wt[j * hs + d] = w[d * k + j];
        }
    }
    wt
}

fn build_dual_rope_aux(cfg: &Qwen35Config, pos0: usize, b: usize) -> Vec<f32> {
    let half_f = cfg.rotary_dim / 2;
    let inv_f: Vec<f32> = (0..half_f)
        .map(|k| 1.0f32 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
        .collect();
    let s_theta = cfg.conv_mix.as_ref().map_or(0.0, |m| m.sliding_rope_theta);
    let has_sliding = s_theta > 0.0;
    let half_s = cfg.head_dim / 2;
    let inv_s: Vec<f32> = if has_sliding {
        (0..half_s)
            .map(|k| 1.0f32 / s_theta.powf((2 * k) as f32 / cfg.head_dim as f32))
            .collect()
    } else {
        Vec::new()
    };
    let mut aux = vec![0.0f32; b * if has_sliding { 256 } else { 128 }];
    for t in 0..b {
        let p = (pos0 + t) as u32;
        fill_qwen35_mrope_aux(&inv_f, cfg.mrope_sections, [p; 3], &mut aux[t * 128..(t + 1) * 128]);
        if has_sliding {
            let base = b * 128 + t * 128;
            for (k, &f) in inv_s.iter().enumerate() {
                let (s, c) = ((p as f32) * f).sin_cos();
                aux[base + k] = c;
                aux[base + 64 + k] = s;
            }
        }
    }
    aux
}

// ============================================================================
// Test 1: Config validation & exact LFM2.5-8B expert cache VA budget
// ============================================================================
#[test]
fn test_lfm3_and_lfm25_config_and_cache_budget() {
    for path in [LFM3_Q4_PATH, LFM3_Q3M_PATH, LFM25_Q4_PATH, LFM25_Q3M_PATH] {
        assert!(Path::new(path).exists(), "missing model archive: {path}");
        let ws = WeightSource::open(Path::new(path)).unwrap();
        let cfg = ws.load_qwen35_config().unwrap();
        validate_qwen35_hexagon_config(&cfg).unwrap_or_else(|e| panic!("{path} rejected: {e}"));

        let max_ctx = 2048usize;
        let state_layout = Qwen35HexStateLayout::from_config(&cfg, max_ctx);
        if path.contains("lfm3") {
            let n_sc = state_layout.layers.iter().filter(|l| matches!(l, Qwen35HexLayerOff::ShortConv { .. })).count();
            let n_sw = state_layout.layers.iter().filter(|l| matches!(l, Qwen35HexLayerOff::SlidingAttn { cap: 256, .. })).count();
            let n_fl = state_layout.layers.iter().filter(|l| matches!(l, Qwen35HexLayerOff::FullAttn { .. })).count();
            assert_eq!((n_sc, n_sw, n_fl), (13, 5, 6), "{path} layer count mismatch");
        } else {
            let moe = cfg.moe.as_ref().unwrap();
            let n_sc = state_layout.layers.iter().filter(|l| matches!(l, Qwen35HexLayerOff::ShortConv { .. })).count();
            let n_fl = state_layout.layers.iter().filter(|l| matches!(l, Qwen35HexLayerOff::FullAttn { .. })).count();
            assert_eq!((n_sc, n_fl), (18, 6), "{path} layer count mismatch");

            // Compute exact static VA footprint + expert cache slot count out of 22 * 32 = 704 experts!
            let hs = cfg.hidden_size;
            let exp_inter = moe.expert_intermediate;
            let mut max_exp_bytes = 0usize;
            for l in moe.first_moe_layer..cfg.num_hidden_layers {
                let g = ws.aegon_expert_tensor(&format!("blk.{l}.ffn_gate_exps.weight")).unwrap();
                let u = ws.aegon_expert_tensor(&format!("blk.{l}.ffn_up_exps.weight")).unwrap();
                let d = ws.aegon_expert_tensor(&format!("blk.{l}.ffn_down_exps.weight")).unwrap();
                let sz = |dt: DType, r: usize, c: usize| match dt {
                    DType::Q4G32 => q4_g32_total_bytes(r, c),
                    DType::Q3G32 => q3_g32_total_bytes(r, c),
                    other => panic!("unexpected dtype {other:?}"),
                };
                max_exp_bytes = max_exp_bytes.max(
                    sz(g.dtype, exp_inter, hs) + sz(u.dtype, exp_inter, hs) + sz(d.dtype, hs, exp_inter),
                );
            }
            let slot_stride = align_up((max_exp_bytes + 128) as u64, 4096) as usize;
            let lm_bytes = align_up(q4_g32_total_bytes(cfg.vocab_size, hs) as u64, 4096);
            // Approximate exact static slabs (2 dense layers + 22 MoE trunks)
            let dense_slab_bytes = 2u64 * (
                q4_g32_total_bytes(3 * hs, hs)
                + q4_g32_total_bytes(hs, hs)
                + 2 * q4_g32_total_bytes(cfg.intermediate_size, hs)
                + q4_g32_total_bytes(hs, cfg.intermediate_size)
            ) as u64;
            let moe_trunk_bytes = 16u64 * (q4_g32_total_bytes(3 * hs, hs) + q4_g32_total_bytes(hs, hs)) as u64
                + 6u64 * (2 * q4_g32_total_bytes(hs, hs) + 2 * q4_g32_total_bytes(512, hs)) as u64
                + 22u64 * (moe.num_experts * hs * 4) as u64;
            let snap_bytes = align_up(7u64 * 18u64 * (2 * hs * 4) as u64, 4096);
            let static_bytes = dense_slab_bytes + moe_trunk_bytes + lm_bytes + state_layout.total_bytes as u64 + snap_bytes + 65536;
            check_qwen35_hexagon_memory_budget(
                dense_slab_bytes + moe_trunk_bytes + 32 * slot_stride as u64,
                state_layout.total_bytes as u64,
                snap_bytes,
            )
            .unwrap();
            let free_va = HEXAGON_MAX_MAPPED_RPCMEM_BYTES.saturating_sub(static_bytes + 16 * 1024 * 1024) as usize;
            let total_exps = (cfg.num_hidden_layers - moe.first_moe_layer) * moe.num_experts;
            let (full_slabs, per_slab, rem_slots) =
                plan_expert_cache_slabs_for_va(free_va, slot_stride, total_exps);
            let total_slots = full_slabs * per_slab + rem_slots;
            eprintln!(
                "[cache-budget] {path}: static={:.1} MiB free_va={:.1} MiB slot_stride={} B -> {full_slabs}x{per_slab} + {rem_slots} = {total_slots}/{total_exps} ({:.1}%)",
                static_bytes as f64 / (1024.0 * 1024.0),
                free_va as f64 / (1024.0 * 1024.0),
                slot_stride,
                100.0 * total_slots as f64 / total_exps as f64,
            );
            assert!(total_slots >= 300, "{path}: expected >= 300 expert slots, got {total_slots}");
            assert!(rem_slots > 0 || total_slots == total_exps, "remainder slab should use trailing VA");
        }
    }

    // Negative validation checks
    let mut bad = WeightSource::open(Path::new(LFM3_Q4_PATH)).unwrap().load_qwen35_config().unwrap();
    bad.conv_mix.as_mut().unwrap().conv_kernel = 9;
    assert!(validate_qwen35_hexagon_config(&bad).is_err());
    bad.conv_mix.as_mut().unwrap().conv_kernel = 7;
    bad.conv_mix.as_mut().unwrap().sliding_window = 0;
    assert!(validate_qwen35_hexagon_config(&bad).is_err());
}

// ============================================================================
// Test 2: Canonical HandoffState & Zero-Shuffle Vhf roundtrip vs Qwen35CpuSession
// ============================================================================
#[test]
fn test_lfm3_and_lfm25_handoff_roundtrip_with_cpu_oracle() {
    // Part A: Real LFM3-1.7B past pos = 256 (tests SlidingAttn ring wrap + ShortConv k=7 + FullAttn)
    let ws = WeightSource::open(Path::new(LFM3_Q4_PATH)).unwrap();
    let cfg = ws.load_qwen35_config().unwrap();
    let model = std::sync::Arc::new(Qwen35CpuModel::load(ws).unwrap());
    // Prefill 265 tokens (> sliding window 256!) + 1 follow-up token on CPU (cached by inputs + CPU oracle hash)
    let prompt: Vec<u32> = (0..265u32).map(|i| 100 + (i * 37) % 1000).collect();
    let mut kb = RefKeyBuilder::new("lfm_dsp::lfm3_handoff_cpu_prefill");
    kb.field_path("model", Path::new(LFM3_Q4_PATH))
        .field_u64("max_ctx", 320)
        .field_u32_slice("prompt", &prompt)
        .field_u64("followup_tok", 42);
    let key = kb.finish();
    let (exported, sess_a_logits_42) = get_or_compute(
        "lfm_dsp",
        &key,
        |(st, logits): &(HandoffState, Vec<f32>), w| {
            w.write_handoff_state(st);
            w.write_f32_slice(logits);
        },
        |r| Some((r.read_handoff_state()?, r.read_f32_vec()?)),
        || {
            let mut sess_a = Qwen35CpuSession::new(std::sync::Arc::clone(&model), 320, 4);
            sess_a.prefill_tokens(&prompt).unwrap();
            let mut st = HandoffState::default();
            sess_a.export_state(&mut st).unwrap();
            sess_a.forward_token(42, true).unwrap();
            (st, sess_a.logits.clone())
        },
    );
    assert_eq!(exported.pos, 265);
    assert_eq!(exported.layers.len(), 24);
    // Check layer kinds in exported HandoffState
    match &exported.layers[0] {
        LayerState::Recurrent(r) => {
            assert_eq!(r.conv.len(), 6 * 2048);
            assert!(r.s.is_empty());
        }
        _ => panic!("LFM3 layer 0 must be ShortConv Recurrent"),
    }
    match &exported.layers[4] {
        LayerState::Kv(kv) => {
            assert!(kv.sliding);
            assert_eq!(kv.cap, 256);
        }
        _ => panic!("LFM3 layer 4 must be SlidingAttn Kv"),
    }

    // Roundtrip: CPU -> Hexagon state_bytes -> VhfTransferView -> Hexagon state_bytes 2 -> HandoffState -> CPU B
    let layout = Qwen35HexStateLayout::from_config(&cfg, 320);
    let mut hex_bytes_1 = vec![0xA5u8; layout.total_bytes];
    import_qwen35_state_into_bytes(&layout, &mut hex_bytes_1, 320, &exported).unwrap();

    let vhf_layers = build_qwen35_hexagon_vhf_layers(&layout, &hex_bytes_1, exported.pos).unwrap();
    let view = VhfTransferView {
        arch: "qwen35",
        pos: exported.pos,
        rope_delta: exported.rope_delta,
        layers: &vhf_layers,
        logits: &exported.logits,
    };
    let mut hex_bytes_2 = vec![0x5Au8; layout.total_bytes];
    import_qwen35_vhf_into_bytes(&layout, &mut hex_bytes_2, 320, &view).unwrap();

    let mut re_exported = HandoffState::default();
    export_qwen35_state_from_bytes(&layout, &hex_bytes_2, exported.pos, &exported.logits, &mut re_exported).unwrap();

    // Verify every live entry matches bit-identically between exported and re_exported!
    assert_eq!(re_exported.pos, exported.pos);
    for (l, (a, b)) in exported.layers.iter().zip(re_exported.layers.iter()).enumerate() {
        match (a, b) {
            (LayerState::Recurrent(ra), LayerState::Recurrent(rb)) => {
                assert_exact_f32_bits(&ra.conv, &rb.conv, &format!("lfm3 handoff layer {l} conv"));
                assert_exact_f32_bits(&ra.s, &rb.s, &format!("lfm3 handoff layer {l} s"));
            }
            (LayerState::Kv(ka), LayerState::Kv(kb)) => {
                assert_eq!(ka.sliding, kb.sliding);
                assert_eq!(ka.cap, kb.cap);
                let live = if ka.sliding { exported.pos.min(ka.cap) } else { exported.pos };
                for h in 0..ka.n_kv {
                    for s in 0..live {
                        let oa = ka.offset(h, s);
                        let ob = kb.offset(h, s);
                        assert_eq!(&ka.k[oa..oa + ka.head_dim], &kb.k[ob..ob + kb.head_dim], "layer {l} h={h} s={s} K");
                        assert_eq!(&ka.v[oa..oa + ka.head_dim], &kb.v[ob..ob + kb.head_dim], "layer {l} h={h} s={s} V");
                    }
                }
            }
            _ => panic!("layer {l} variant mismatch"),
        }
    }

    // Import into two fresh CPU sessions (one direct from CPU export, one after full Hexagon + Vhf roundtrip):
    // 1) Direct CPU->CPU vs CPU->Hexagon->Vhf->CPU must be 0-bit identical!
    // 2) Both must match the original FP32-KV CPU session to > 0.9995 cosine (FP32->FP16 KV precision).
    let mut sess_direct = Qwen35CpuSession::new(std::sync::Arc::clone(&model), 320, 4);
    sess_direct.import_state(&exported).unwrap();
    let mut sess_b = Qwen35CpuSession::new(std::sync::Arc::clone(&model), 320, 4);
    sess_b.import_state(&re_exported).unwrap();
    sess_direct.forward_token(42, true).unwrap();
    sess_b.forward_token(42, true).unwrap();
    assert_exact_f32_bits(&sess_direct.logits, &sess_b.logits, "LFM3 pos=265 CPU->Hex->Vhf->CPU vs CPU->CPU");
    let c = cos_sim(&sess_a_logits_42, &sess_b.logits);
    eprintln!("[lfm3-handoff pos=265] FP32-KV vs FP16-Vhf-roundtrip cos={c:.6}");
    assert!(c > 0.9995, "LFM3 post-handoff (pos=265) logits cosine too low: {c}");

    // Part B: LFM2.5-8B layout & canonical/Vhf roundtrip (ShortConv k=3 + FullAttn)
    let ws25 = WeightSource::open(Path::new(LFM25_Q4_PATH)).unwrap();
    let cfg25 = ws25.load_qwen35_config().unwrap();
    let layout25 = Qwen35HexStateLayout::from_config(&cfg25, 128);
    let mut st25 = HandoffState {
        arch: "qwen35".into(),
        pos: 19,
        rope_delta: 0,
        layers: Vec::new(),
        logits: Vec::new(),
    };
    for l in 0..cfg25.num_hidden_layers {
        match cfg25.layer_kind(l) {
            DenseLayerKind::ShortConv => {
                let conv: Vec<f32> = (0..2 * cfg25.hidden_size)
                    .map(|i| ((l * 13 + i) as f32 * 0.001).sin())
                    .collect();
                st25.layers.push(LayerState::Recurrent(aegon_core::handoff::RecurrentLayerState {
                    conv,
                    s: Vec::new(),
                }));
            }
            DenseLayerKind::FullAttn => {
                let mut kv = KvLayerF16::new(cfg25.num_key_value_heads, cfg25.head_dim, 128, false);
                for h in 0..kv.n_kv {
                    for p in 0..19 {
                        let o = kv.offset(h, p);
                        for d in 0..kv.head_dim {
                            kv.k[o + d] = f32_to_f16(((l + h + p + d) as f32 * 0.01).cos());
                            kv.v[o + d] = f32_to_f16(((l + h + p + d) as f32 * 0.01).sin());
                        }
                    }
                }
                st25.layers.push(LayerState::Kv(kv));
            }
            other => panic!("unexpected LFM2.5 layer kind {other:?}"),
        }
    }
    let mut b25_1 = vec![0u8; layout25.total_bytes];
    import_qwen35_state_into_bytes(&layout25, &mut b25_1, 128, &st25).unwrap();
    let vhf25 = build_qwen35_hexagon_vhf_layers(&layout25, &b25_1, st25.pos).unwrap();
    let view25 = VhfTransferView {
        arch: "qwen35",
        pos: st25.pos,
        rope_delta: 0,
        layers: &vhf25,
        logits: &[],
    };
    let mut b25_2 = vec![0u8; layout25.total_bytes];
    import_qwen35_vhf_into_bytes(&layout25, &mut b25_2, 128, &view25).unwrap();
    let mut out25 = HandoffState::default();
    export_qwen35_state_from_bytes(&layout25, &b25_2, st25.pos, &[], &mut out25).unwrap();
    for (l, (a, b)) in st25.layers.iter().zip(out25.layers.iter()).enumerate() {
        match (a, b) {
            (LayerState::Recurrent(ra), LayerState::Recurrent(rb)) => {
                assert_exact_f32_bits(&ra.conv, &rb.conv, &format!("lfm25 l={l}"));
                assert!(rb.s.is_empty());
            }
            (LayerState::Kv(ka), LayerState::Kv(kb)) => {
                assert_eq!(ka.k, kb.k, "lfm25 l={l} K");
                assert_eq!(ka.v, kb.v, "lfm25 l={l} V");
            }
            _ => panic!("lfm25 l={l} mismatch"),
        }
    }
}

/// Helper: pack 3 real LFM3 layers (0=ShortConv k=7, 2=FullAttn, 4=SlidingAttn w=256) into a DSP slab.
struct Lfm3RealSlab {
    cfg: Qwen35Config,
    slab_bytes: Vec<u8>,
    slab_desc: TestQwen35SlabDesc,
    state_bytes: usize,
    snap_step_stride: usize,
    sc_state_off: u32,
    sc_snap_off: u32,
    sw_k_off: u32,
    sw_v_off: u32,
    sw_snap_k_off: u32,
    sw_snap_v_off: u32,
}

fn build_lfm3_real_3layer_slab(ws: &WeightSource, max_ctx: usize) -> Lfm3RealSlab {
    let cfg = ws.load_qwen35_config().unwrap();
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let cm = cfg.conv_mix.as_ref().unwrap();
    let k = cm.conv_kernel;
    let sw = cm.sliding_window;
    let layers = [0usize, 2usize, 4usize]; // ShortConv, FullAttn, SlidingAttn

    let mut slab_bytes = Vec::new();
    let mut st_cur = 0u64;
    let mut sn_cur = 0u64;
    let mut ldescs = [TestQwen35LayerDesc::default(); MAX_SLAB_LAYERS];

    let mut sc_state_off = 0u32;
    let mut sc_snap_off = 0u32;
    let mut sw_k_off = 0u32;
    let mut sw_v_off = 0u32;
    let mut sw_snap_k_off = 0u32;
    let mut sw_snap_v_off = 0u32;

    for (li, &l) in layers.iter().enumerate() {
        let p = format!("blk.{l}");
        let kind = cfg.layer_kind(l);
        let kind_u32 = match kind {
            DenseLayerKind::ShortConv => QWEN35_LAYER_SHORTCONV,
            DenseLayerKind::FullAttn => QWEN35_LAYER_FULL_ATTN,
            DenseLayerKind::SlidingAttn => QWEN35_LAYER_SLIDING_ATTN,
            _ => unreachable!(),
        };
        let mut d = TestQwen35LayerDesc {
            layer_idx: l as u32,
            is_full_attn: kind_u32,
            attn_norm_off: pack_f32_into(&mut slab_bytes, &ws.read_f32_vec(&format!("{p}.attn_norm.weight")).unwrap()),
            post_attn_norm_off: pack_f32_into(&mut slab_bytes, &ws.read_f32_vec(&format!("{p}.post_attention_norm.weight")).unwrap()),
            post_op_norm_off: pack_f32_into(&mut slab_bytes, &ws.read_f32_vec(&format!("{p}.post_op_norm.weight")).unwrap()),
            post_ffn_norm_off: pack_f32_into(&mut slab_bytes, &ws.read_f32_vec(&format!("{p}.post_ffn_norm.weight")).unwrap()),
            ..Default::default()
        };

        if kind == DenseLayerKind::ShortConv {
            st_cur = align_up(st_cur, DATA_ALIGN);
            d.state_conv_off = st_cur as u32;
            sc_state_off = d.state_conv_off;
            st_cur += ((k - 1) * hs * 4) as u64;

            sn_cur = align_up(sn_cur, DATA_ALIGN);
            d.snap_conv_off = sn_cur as u32;
            sc_snap_off = d.snap_conv_off;
            sn_cur += ((k - 1) * hs * 4) as u64;

            let (o, s) = pack_q4_striped_into(ws, &mut slab_bytes, &format!("{p}.shortconv.in_proj.weight"), 3 * hs, hs);
            d.qkv_qs_off = o;
            d.qkv_sc_off = s;
            d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 0);

            let (o, s) = pack_q4_striped_into(ws, &mut slab_bytes, &format!("{p}.shortconv.out_proj.weight"), hs, hs);
            d.ssm_out_qs_off = o;
            d.ssm_out_sc_off = s;
            d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 3);

            let cw = ws.read_f32_vec(&format!("{p}.shortconv.conv.weight")).unwrap();
            let cw_t = transpose_shortconv_w(&cw, hs, k);
            d.ssm_conv1d_off = pack_f32_into(&mut slab_bytes, &cw_t);
        } else {
            let cap = if kind == DenseLayerKind::SlidingAttn { sw } else { max_ctx };
            let kv_bytes = (cap * kv_dim * 2) as u64;
            st_cur = align_up(st_cur, DATA_ALIGN);
            d.kv_k_off = st_cur as u32;
            st_cur += kv_bytes;
            st_cur = align_up(st_cur, DATA_ALIGN);
            d.kv_v_off = st_cur as u32;
            st_cur += kv_bytes;

            if kind == DenseLayerKind::SlidingAttn {
                sw_k_off = d.kv_k_off;
                sw_v_off = d.kv_v_off;
                sn_cur = align_up(sn_cur, DATA_ALIGN);
                d.snap_conv_off = sn_cur as u32;
                sw_snap_k_off = d.snap_conv_off;
                sn_cur += (kv_dim * 2) as u64;
                sn_cur = align_up(sn_cur, DATA_ALIGN);
                d.snap_s_off = sn_cur as u32;
                sw_snap_v_off = d.snap_s_off;
                sn_cur += (kv_dim * 2) as u64;
            }

            d.q_norm_off = pack_f32_into(&mut slab_bytes, &ws.read_f32_vec(&format!("{p}.attn_q_norm.weight")).unwrap());
            d.k_norm_off = pack_f32_into(&mut slab_bytes, &ws.read_f32_vec(&format!("{p}.attn_k_norm.weight")).unwrap());
            d.head_gate_f32_off = pack_f32_into(&mut slab_bytes, &ws.read_f32_vec(&format!("{p}.attn_head_gate.weight")).unwrap());

            let (o, s) = pack_q4_striped_into(ws, &mut slab_bytes, &format!("{p}.attn_q.weight"), q_dim, hs);
            d.q_qs_off = o; d.q_sc_off = s;
            d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 0);
            let (o, s) = pack_q4_striped_into(ws, &mut slab_bytes, &format!("{p}.attn_k.weight"), kv_dim, hs);
            d.k_qs_off = o; d.k_sc_off = s;
            d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 1);
            let (o, s) = pack_q4_striped_into(ws, &mut slab_bytes, &format!("{p}.attn_v.weight"), kv_dim, hs);
            d.v_qs_off = o; d.v_sc_off = s;
            d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 2);
            let (o, s) = pack_q4_striped_into(ws, &mut slab_bytes, &format!("{p}.attn_output.weight"), hs, q_dim);
            d.o_qs_off = o; d.o_sc_off = s;
            d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 3);
        }

        let (o, s) = pack_q4_striped_into(ws, &mut slab_bytes, &format!("{p}.ffn_gate.weight"), inter, hs);
        d.ffn_gate_qs_off = o; d.ffn_gate_sc_off = s;
        d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 4);
        let (o, s) = pack_q4_striped_into(ws, &mut slab_bytes, &format!("{p}.ffn_up.weight"), inter, hs);
        d.ffn_up_qs_off = o; d.ffn_up_sc_off = s;
        d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 5);
        let (o, s) = pack_q4_striped_into(ws, &mut slab_bytes, &format!("{p}.ffn_down.weight"), hs, inter);
        d.ffn_down_qs_off = o; d.ffn_down_sc_off = s;
        d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 6);

        ldescs[li] = d;
    }

    let slab_desc = TestQwen35SlabDesc {
        num_layers: 3,
        pos: 0,
        hidden_size: hs as u32,
        intermediate_size: inter as u32,
        num_heads: cfg.num_attention_heads as u32,
        num_kv_heads: cfg.num_key_value_heads as u32,
        head_dim: cfg.head_dim as u32,
        rotary_dim: cfg.rotary_dim as u32,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_state_size: 0,
        ssm_inner_size: 0,
        kv_capacity: max_ctx as u32,
        rms_norm_eps: cfg.rms_norm_eps,
        slab_dsp_va: 0,
        state_dsp_va: 0,
        snap_dsp_va: 0,
        snap_step_stride: 0,
        attention_scale: cfg.attention_scale,
        flags: QWEN35_SLAB_FLAG_QK_NORM
            | QWEN35_SLAB_FLAG_SANDWICH_NORM
            | QWEN35_SLAB_FLAG_HEAD_GATE
            | QWEN35_SLAB_FLAG_DUAL_ROPE,
        conv_kernel: k as u32,
        sliding_window: sw as u32,
        layers: ldescs,
    };
    Lfm3RealSlab {
        cfg,
        slab_bytes,
        slab_desc,
        state_bytes: align_up(st_cur, 4096) as usize,
        snap_step_stride: align_up(sn_cur, DATA_ALIGN) as usize,
        sc_state_off,
        sc_snap_off,
        sw_k_off,
        sw_v_off,
        sw_snap_k_off,
        sw_snap_v_off,
    }
}

/// Independent Rust CPU oracle running the exact same 3 real LFM3 layers (0, 2, 4).
fn run_lfm3_3layer_cpu_oracle(
    ws: &WeightSource,
    cfg: &Qwen35Config,
    tokens: &[u32],
) -> Vec<Vec<f32>> {
    let pool = CpuPool::new(4);
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let cm = cfg.conv_mix.as_ref().unwrap();
    let k_len = cm.conv_kernel;
    let sw = cm.sliding_window;
    let eps = cfg.rms_norm_eps;
    let scale = cfg.attention_scale;

    let mut sc_hist = vec![0.0f32; (k_len - 1) * hs];
    let mut fl_k: Vec<Vec<f32>> = Vec::new();
    let mut fl_v: Vec<Vec<f32>> = Vec::new();
    let mut sw_k: Vec<Vec<f32>> = Vec::new();
    let mut sw_v: Vec<Vec<f32>> = Vec::new();

    let mut outs = Vec::with_capacity(tokens.len());
    for (pos, &tok) in tokens.iter().enumerate() {
        let mut h = vec![0.0f32; hs];
        ws.lookup_row_f32("token_embd.weight", tok as usize, &mut h).unwrap();

        for &l in &[0usize, 2usize, 4usize] {
            let p = format!("blk.{l}");
            let an = ws.read_f32_vec(&format!("{p}.attn_norm.weight")).unwrap();
            let pan = ws.read_f32_vec(&format!("{p}.post_attention_norm.weight")).unwrap();
            let pon = ws.read_f32_vec(&format!("{p}.post_op_norm.weight")).unwrap();
            let pfn = ws.read_f32_vec(&format!("{p}.post_ffn_norm.weight")).unwrap();
            let n = rmsnorm_cpu(&h, &an, eps);

            let op_out = if l == 0 {
                // ShortConv k=7
                let bcx = gemv_cpu_weight(&pool, ws, &format!("{p}.shortconv.in_proj.weight"), &n, 3 * hs);
                let cw = ws.read_f32_vec(&format!("{p}.shortconv.conv.weight")).unwrap();
                let mut y = vec![0.0f32; hs];
                for d in 0..hs {
                    let u = bcx[d] * bcx[2 * hs + d];
                    let mut acc = 0.0f32;
                    for j in 0..(k_len - 1) {
                        acc += sc_hist[j * hs + d] * cw[d * k_len + j];
                    }
                    acc += u * cw[d * k_len + (k_len - 1)];
                    y[d] = bcx[hs + d] * acc;
                    for j in 0..(k_len - 2) {
                        sc_hist[j * hs + d] = sc_hist[(j + 1) * hs + d];
                    }
                    sc_hist[(k_len - 2) * hs + d] = u;
                }
                gemv_cpu_weight(&pool, ws, &format!("{p}.shortconv.out_proj.weight"), &y, hs)
            } else {
                let is_sw = l == 4;
                let (rot, theta) = cfg.rope_for_layer(l);
                let qn = ws.read_f32_vec(&format!("{p}.attn_q_norm.weight")).unwrap();
                let kn = ws.read_f32_vec(&format!("{p}.attn_k_norm.weight")).unwrap();
                let hg = ws.read_f32_vec(&format!("{p}.attn_head_gate.weight")).unwrap();
                let mut q = gemv_cpu_weight(&pool, ws, &format!("{p}.attn_q.weight"), &n, q_dim);
                let mut k = gemv_cpu_weight(&pool, ws, &format!("{p}.attn_k.weight"), &n, kv_dim);
                let v = gemv_cpu_weight(&pool, ws, &format!("{p}.attn_v.weight"), &n, kv_dim);
                let mut hg_vals = vec![0.0f32; n_heads];
                for head in 0..n_heads {
                    let mut dot = 0.0f32;
                    for d in 0..hs {
                        dot += hg[head * hs + d] * n[d];
                    }
                    hg_vals[head] = sigmoid_f32(dot);
                }
                for head in 0..n_heads {
                    let sl = &mut q[head * hd..(head + 1) * hd];
                    let normed = rmsnorm_cpu(sl, &qn, eps);
                    sl.copy_from_slice(&normed);
                    apply_rope_cpu(sl, rot, pos, theta);
                }
                for head in 0..n_kv {
                    let sl = &mut k[head * hd..(head + 1) * hd];
                    let normed = rmsnorm_cpu(sl, &kn, eps);
                    sl.copy_from_slice(&normed);
                    apply_rope_cpu(sl, rot, pos, theta);
                }
                let (k_hist, v_hist) = if is_sw { (&mut sw_k, &mut sw_v) } else { (&mut fl_k, &mut fl_v) };
                k_hist.push(k);
                v_hist.push(v);

                let seq_len = pos + 1;
                let t_start = if is_sw { seq_len.saturating_sub(sw) } else { 0 };
                let gqa = n_heads / n_kv;
                let mut attn_out = vec![0.0f32; q_dim];
                for head in 0..n_heads {
                    let kvh = head / gqa;
                    let qh = &q[head * hd..(head + 1) * hd];
                    let mut scs = Vec::with_capacity(seq_len - t_start);
                    let mut max_s = f32::NEG_INFINITY;
                    for t in t_start..seq_len {
                        let kh = &k_hist[t][kvh * hd..(kvh + 1) * hd];
                        let s = qh.iter().zip(kh.iter()).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                        if s > max_s { max_s = s; }
                        scs.push(s);
                    }
                    let mut sum_e = 0.0f32;
                    for s in &mut scs {
                        *s = (*s - max_s).exp();
                        sum_e += *s;
                    }
                    let oh = &mut attn_out[head * hd..(head + 1) * hd];
                    for (idx, t) in (t_start..seq_len).enumerate() {
                        let w = scs[idx] / sum_e;
                        let vh = &v_hist[t][kvh * hd..(kvh + 1) * hd];
                        for d in 0..hd {
                            oh[d] += w * vh[d];
                        }
                    }
                    let g = hg_vals[head];
                    for d in 0..hd {
                        oh[d] *= g;
                    }
                }
                gemv_cpu_weight(&pool, ws, &format!("{p}.attn_output.weight"), &attn_out, hs)
            };

            let po = rmsnorm_cpu(&op_out, &pon, eps);
            for i in 0..hs { h[i] += po[i]; }
            let mn = rmsnorm_cpu(&h, &pan, eps);
            let fg = gemv_cpu_weight(&pool, ws, &format!("{p}.ffn_gate.weight"), &mn, inter);
            let fu = gemv_cpu_weight(&pool, ws, &format!("{p}.ffn_up.weight"), &mn, inter);
            let act: Vec<f32> = fg.iter().zip(fu.iter()).map(|(&g, &u)| silu_f32(g) * u).collect();
            let fd = gemv_cpu_weight(&pool, ws, &format!("{p}.ffn_down.weight"), &act, hs);
            let pf = rmsnorm_cpu(&fd, &pfn, eps);
            for i in 0..hs { h[i] += pf[i]; }
        }
        outs.push(h);
    }
    outs
}

// ============================================================================
// Test 3: Real LFM3-1.7B layers on HVX emulator vs CPU oracle, >256 sliding wrap,
//         B=1 vs B=4 & B=8 0-bit exact, and lossless Method 18 rollback past pos=256!
// ============================================================================
#[test]
fn test_lfm3_real_layers_dsp_vs_cpu_and_sliding_wrap_rollback() {
    let ws = WeightSource::open(Path::new(LFM3_Q4_PATH)).unwrap();
    let max_ctx = 320usize;
    let built = build_lfm3_real_3layer_slab(&ws, max_ctx);
    let hs = built.cfg.hidden_size;
    let n_kv = built.cfg.num_key_value_heads;
    let hd = built.cfg.head_dim;
    let sw = built.cfg.conv_mix.as_ref().unwrap().sliding_window;

    // 265 prompt tokens (> 256 sliding window!) + 8 verify tokens
    let prompt: Vec<u32> = (0..265u32).map(|i| 200 + (i * 53) % 2000).collect();
    let verify_toks: [u32; 8] = [301, 412, 523, 634, 745, 856, 967, 1078];
    let followup_tok: u32 = 1555;

    let mut emu = HvxEmuClient::spawn();
    let slab_va = emu.alloc(built.slab_bytes.len());
    emu.write_mem(slab_va, &built.slab_bytes);
    let state_va = emu.alloc(built.state_bytes);
    let snap_va = emu.alloc(7 * built.snap_step_stride);

    let mut sd = built.slab_desc;
    sd.slab_dsp_va = slab_va;
    sd.state_dsp_va = state_va;

    // 1. Batched prefill of 265 tokens (Method 12 in chunks of 32)
    let mut off = 0usize;
    let mut last_prefill_h = Vec::new();
    while off < prompt.len() {
        let b = (prompt.len() - off).min(32);
        let mut h_in = vec![0.0f32; b * hs];
        for t in 0..b {
            ws.lookup_row_f32("token_embd.weight", prompt[off + t] as usize, &mut h_in[t * hs..(t + 1) * hs]).unwrap();
        }
        let aux = build_dual_rope_aux(&built.cfg, off, b);
        sd.pos = off as u32;
        sd.snap_dsp_va = 0;
        sd.snap_step_stride = 0;
        let dummy = [0u8; 4];
        let (rc, outs) = emu.invoke(
            12,
            &[&dummy, as_bytes(&sd), slice_as_bytes(&aux), slice_as_bytes(&h_in)],
            &[b * hs * 4, 4, 64],
        );
        assert_eq!(rc, 0, "Method 12 prefill failed at off={off}");
        if off + b == prompt.len() {
            let h_b = bytes_to_f32_vec(&outs[0]);
            last_prefill_h = h_b[(b - 1) * hs..b * hs].to_vec();
        }
        off += b;
    }

    // Save post-prompt (pos=265) state bytes for sequential vs batched vs rollback comparisons
    let state_at_265 = emu.read_mem(state_va, built.state_bytes);

    // 2. Compare pos=265 output against independent Rust CPU oracle (real weights, wrapped sliding window!)
    let mut all_cpu_toks = prompt.clone();
    all_cpu_toks.extend_from_slice(&verify_toks[..4]);
    let mut kb = RefKeyBuilder::new("lfm_dsp::lfm3_3layer_cpu_oracle");
    kb.field_path("model", Path::new(LFM3_Q4_PATH))
        .field_u32_slice("layers", &[0, 2, 4])
        .field_u32_slice("tokens", &all_cpu_toks);
    let key = kb.finish();
    let cpu_tail: Vec<Vec<f32>> = get_or_compute(
        "lfm_dsp",
        &key,
        |vecs: &Vec<Vec<f32>>, w| {
            w.write_usize(vecs.len());
            for v in vecs {
                w.write_f32_slice(v);
            }
        },
        |r| {
            let n = r.read_usize()?;
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(r.read_f32_vec()?);
            }
            Some(out)
        },
        || {
            let full = run_lfm3_3layer_cpu_oracle(&ws, &built.cfg, &all_cpu_toks);
            full[264..269].to_vec()
        },
    );
    let c264 = cos_sim(&last_prefill_h, &cpu_tail[0]);
    eprintln!("[lfm3-dsp vs cpu] pos=264 (wrapped sliding window 256) cos={c264:.6}");
    assert!(c264 > 0.999, "LFM3 pos=264 DSP vs CPU cosine too low: {c264}");

    // 3. Sequential Method 7 (B=1) for 8 tokens from pos=265..273, recording intermediate states!
    let mut seq_h = Vec::new();
    let mut seq_states = Vec::new();
    for t in 0..8 {
        let mut h_in = vec![0.0f32; hs];
        ws.lookup_row_f32("token_embd.weight", verify_toks[t] as usize, &mut h_in).unwrap();
        let aux = build_dual_rope_aux(&built.cfg, 265 + t, 1);
        sd.pos = (265 + t) as u32;
        sd.snap_dsp_va = 0;
        let dummy = [0u8; 4];
        let (rc, outs) = emu.invoke(
            7,
            &[&dummy, as_bytes(&sd), slice_as_bytes(&aux), slice_as_bytes(&h_in)],
            &[hs * 4, 4, 64],
        );
        assert_eq!(rc, 0);
        let h_out = bytes_to_f32_vec(&outs[0]);
        if t < 4 {
            let ct = cos_sim(&h_out, &cpu_tail[1 + t]);
            assert!(ct > 0.999, "LFM3 pos={} DSP vs CPU cos={ct}", 265 + t);
        }
        seq_h.push(h_out);
        seq_states.push(emu.read_mem(state_va, built.state_bytes));
    }

    // 4. Batched Method 12 (B=4 AND B=8) from pos=265 with snapshots -> assert 0-bit exact with Method 7!
    for &b_test in &[4usize, 8usize] {
        emu.write_mem(state_va, &state_at_265);
        let mut h_in = vec![0.0f32; b_test * hs];
        for t in 0..b_test {
            ws.lookup_row_f32("token_embd.weight", verify_toks[t] as usize, &mut h_in[t * hs..(t + 1) * hs]).unwrap();
        }
        let aux = build_dual_rope_aux(&built.cfg, 265, b_test);
        sd.pos = 265;
        sd.snap_dsp_va = snap_va;
        sd.snap_step_stride = built.snap_step_stride as u32;
        let dummy = [0u8; 4];
        let (rc, outs) = emu.invoke(
            12,
            &[&dummy, as_bytes(&sd), slice_as_bytes(&aux), slice_as_bytes(&h_in)],
            &[b_test * hs * 4, 4, 64],
        );
        assert_eq!(rc, 0, "Method 12 B={b_test} failed");
        let batch_h = bytes_to_f32_vec(&outs[0]);
        for t in 0..b_test {
            assert_exact_f32_bits(
                &batch_h[t * hs..(t + 1) * hs],
                &seq_h[t],
                &format!("LFM3 B={b_test} tok {t} (pos={})", 265 + t),
            );
        }

        // 5. Verify lossless Method 18 rollback (ShortConv + wrapped SlidingAttn ring!) for keep in 1..b_test!
        let state_after_batch = emu.read_mem(state_va, built.state_bytes);
        let keeps: Vec<usize> = if b_test == 4 { vec![1, 2, 3] } else { vec![1, 5] };
        for keep in keeps {
            emu.write_mem(state_va, &state_after_batch);

            // Restore ShortConv state from snap slot (keep - 1)
            let mut rdesc = TestRestoreDesc {
                state_dsp_va: state_va,
                snap_slot_dsp_va: snap_va + ((keep - 1) * built.snap_step_stride) as u32,
                num_entries: 1,
                _pad: 0,
                entries: [TestRestoreEntry::default(); MAX_RESTORE_ENTRIES],
            };
            rdesc.entries[0] = TestRestoreEntry {
                dst_off: built.sc_state_off,
                src_off: built.sc_snap_off,
                n_bytes: (6 * hs * 4) as u32,
            };
            let (rc, _) = emu.invoke(18, &[as_bytes(&rdesc)], &[16]);
            assert_eq!(rc, 0);

            // Restore overwritten sliding-window ring slots for rejected t in keep..b_test
            let row_bytes = (hd * 2) as u32;
            for t in keep..b_test {
                let ring_slot = (265 + t) % sw;
                let mut sw_rdesc = TestRestoreDesc {
                    state_dsp_va: state_va,
                    snap_slot_dsp_va: snap_va + ((t - 1) * built.snap_step_stride) as u32,
                    num_entries: (n_kv * 2) as u32,
                    _pad: 0,
                    entries: [TestRestoreEntry::default(); MAX_RESTORE_ENTRIES],
                };
                for head in 0..n_kv {
                    let kv_off = ((head * sw + ring_slot) * hd * 2) as u32;
                    let sn_off = (head * hd * 2) as u32;
                    sw_rdesc.entries[head * 2] = TestRestoreEntry {
                        dst_off: built.sw_k_off + kv_off,
                        src_off: built.sw_snap_k_off + sn_off,
                        n_bytes: row_bytes,
                    };
                    sw_rdesc.entries[head * 2 + 1] = TestRestoreEntry {
                        dst_off: built.sw_v_off + kv_off,
                        src_off: built.sw_snap_v_off + sn_off,
                        n_bytes: row_bytes,
                    };
                }
                let (rc, _) = emu.invoke(18, &[as_bytes(&sw_rdesc)], &[16]);
                assert_eq!(rc, 0);
            }

            // Run followup token at pos = 265 + keep and compare 0-bit exact against clean sequential state!
            let mut f_in = vec![0.0f32; hs];
            ws.lookup_row_f32("token_embd.weight", followup_tok as usize, &mut f_in).unwrap();
            let f_aux = build_dual_rope_aux(&built.cfg, 265 + keep, 1);
            sd.pos = (265 + keep) as u32;
            sd.snap_dsp_va = 0;
            let (rc, rb_outs) = emu.invoke(
                7,
                &[&dummy, as_bytes(&sd), slice_as_bytes(&f_aux), slice_as_bytes(&f_in)],
                &[hs * 4, 4, 64],
            );
            assert_eq!(rc, 0);
            let h_after_rb = bytes_to_f32_vec(&rb_outs[0]);

            // Compare against running followup_tok from clean sequential state seq_states[keep - 1]
            emu.write_mem(state_va, &seq_states[keep - 1]);
            let (rc, clean_outs) = emu.invoke(
                7,
                &[&dummy, as_bytes(&sd), slice_as_bytes(&f_aux), slice_as_bytes(&f_in)],
                &[hs * 4, 4, 64],
            );
            assert_eq!(rc, 0);
            let h_clean = bytes_to_f32_vec(&clean_outs[0]);
            assert_exact_f32_bits(
                &h_after_rb,
                &h_clean,
                &format!("LFM3 rollback B={b_test} keep={keep} (wrapped sliding ring)"),
            );
        }
    }
}

// ============================================================================
// Test 4: LFM3 Method 29 (one-call decode & verify + DSP argmax) + Target Aux Tap
// ============================================================================
#[test]
fn test_lfm3_method29_onecall_and_aux_tap() {
    let ws = WeightSource::open(Path::new(LFM3_Q4_PATH)).unwrap();
    let built = build_lfm3_real_3layer_slab(&ws, 64);
    let hs = built.cfg.hidden_size;
    let final_norm = ws.read_f32_vec("output_norm.weight").unwrap();

    // Real tied token_embd.weight sliced to first 2048 rows (striped Q4_G32) for fast emulator lm_head
    let vocab_sub = 2048usize;
    let full_emb_sz = ws.q4_soa_size_bytes("token_embd.weight").unwrap();
    let mut full_emb = vec![0u8; full_emb_sz];
    ws.write_matrix_as_q4_soa("token_embd.weight", &mut full_emb).unwrap();
    let full_sc_off = q4_g32_scales_offset(built.cfg.vocab_size, hs);
    let sub_total = q4_g32_total_bytes(vocab_sub, hs);
    let sub_sc_off = q4_g32_scales_offset(vocab_sub, hs);
    let mut lm_sub = vec![0u8; sub_total];
    lm_sub[..vocab_sub * (hs / 2)].copy_from_slice(&full_emb[..vocab_sub * (hs / 2)]);
    lm_sub[sub_sc_off..sub_total].copy_from_slice(&full_emb[full_sc_off..full_sc_off + vocab_sub * (hs / 32) * 2]);
    q4_stripe_rearrange_in_place(&mut lm_sub, vocab_sub, hs);

    let mut emu = HvxEmuClient::spawn();
    let slab_va = emu.alloc(built.slab_bytes.len());
    emu.write_mem(slab_va, &built.slab_bytes);
    let state_va = emu.alloc(built.state_bytes);
    let snap_va = emu.alloc(7 * built.snap_step_stride);
    let lm_va = emu.alloc(lm_sub.len());
    emu.write_mem(lm_va, &lm_sub);

    // Static meta buffer: [TestQwen35SlabDesc | final_norm]
    let mut sd = built.slab_desc;
    sd.slab_dsp_va = slab_va;
    let fn_off = align_up(std::mem::size_of::<TestQwen35SlabDesc>() as u64, 128) as usize;
    let meta_size = align_up((fn_off + hs * 4) as u64, 4096) as usize;
    let mut meta = vec![0u8; meta_size];
    meta[..std::mem::size_of::<TestQwen35SlabDesc>()].copy_from_slice(as_bytes(&sd));
    meta[fn_off..fn_off + hs * 4].copy_from_slice(slice_as_bytes(&final_norm));
    let meta_va = emu.alloc(meta_size);
    emu.write_mem(meta_va, &meta);

    // Configure aux tap for layers [0, 4] (ShortConv + SlidingAttn)
    let aux_dim = 2 * hs;
    let tap_bytes = align_up((8 * aux_dim * 4) as u64, 4096) as usize;
    let tap_va = emu.alloc(tap_bytes);
    let mut tap_cfg = TestAuxTapCfg {
        tap_buf_dsp_va: tap_va,
        row_stride_f32: aux_dim as u32,
        hs: hs as u32,
        num_taps: 2,
        tap_layers: [0; 8],
    };
    tap_cfg.tap_layers[0] = 0;
    tap_cfg.tap_layers[1] = 4;
    emu.set_aux_tap(&tap_cfg);

    let toks: [u32; 4] = [11, 22, 33, 44];
    let mut seq_norms = Vec::new();
    let mut seq_top2 = Vec::new();
    let mut seq_taps = Vec::new();
    for (t, &tok) in toks.iter().enumerate() {
        let mut h_in = vec![0.0f32; hs];
        ws.lookup_row_f32("token_embd.weight", tok as usize, &mut h_in).unwrap();
        let aux = build_dual_rope_aux(&built.cfg, t, 1);
        let ddesc = TestDenseStepDesc {
            arch: 1, // DENSE_ARCH_QWEN35
            batch: 1,
            pos0: t as u32,
            num_slabs: 1,
            hidden_size: hs as u32,
            vocab_size: vocab_sub as u32,
            num_layers: 3,
            rms_norm_eps: built.cfg.rms_norm_eps,
            slab_descs_dsp_va: meta_va,
            kv_state_dsp_va: state_va,
            final_norm_dsp_va: meta_va + fn_off as u32,
            lm_head_dsp_va: lm_va,
            lm_head_sc_off: sub_sc_off as u32,
            flags: 1, // DENSE_STEP_FLAG_LM_HEAD_STRIPED
            ..Default::default()
        };
        let (rc, outs) = emu.invoke(
            29,
            &[as_bytes(&ddesc), slice_as_bytes(&aux), slice_as_bytes(&h_in)],
            &[hs * 4, std::mem::size_of::<DspTop2>(), 16 * 8],
        );
        assert_eq!(rc, 0, "Method 29 B=1 failed at t={t}");
        let norm_out = bytes_to_f32_vec(&outs[0]);
        let t2: DspTop2 = unsafe { std::ptr::read_unaligned(outs[1].as_ptr() as *const DspTop2) };
        let tap_row = bytes_to_f32_vec(&emu.read_mem(tap_va, aux_dim * 4));
        // Verify tapped layer 4 residual matches rmsnorm -> norm_out!
        let check_norm = rmsnorm_cpu(&tap_row[hs..2 * hs], &final_norm, built.cfg.rms_norm_eps);
        assert!(cos_sim(&check_norm, &norm_out) > 0.999999);
        seq_norms.push(norm_out);
        seq_top2.push(t2);
        seq_taps.push(tap_row);
    }

    // Reset state, run Method 29 B=4 -> assert 0-bit exact norm_out, top2_out, AND aux_tap!
    let zeros = vec![0u8; built.state_bytes];
    emu.write_mem(state_va, &zeros);
    let mut h_in_b = vec![0.0f32; 4 * hs];
    for t in 0..4 {
        ws.lookup_row_f32("token_embd.weight", toks[t] as usize, &mut h_in_b[t * hs..(t + 1) * hs]).unwrap();
    }
    let aux_b = build_dual_rope_aux(&built.cfg, 0, 4);
    let ddesc_b = TestDenseStepDesc {
        arch: 1,
        batch: 4,
        pos0: 0,
        num_slabs: 1,
        hidden_size: hs as u32,
        vocab_size: vocab_sub as u32,
        num_layers: 3,
        rms_norm_eps: built.cfg.rms_norm_eps,
        slab_descs_dsp_va: meta_va,
        kv_state_dsp_va: state_va,
        snap_dsp_va: snap_va,
        snap_step_stride: built.snap_step_stride as u32,
        final_norm_dsp_va: meta_va + fn_off as u32,
        lm_head_dsp_va: lm_va,
        lm_head_sc_off: sub_sc_off as u32,
        flags: 1,
        ..Default::default()
    };
    let (rc, outs_b) = emu.invoke(
        29,
        &[as_bytes(&ddesc_b), slice_as_bytes(&aux_b), slice_as_bytes(&h_in_b)],
        &[4 * hs * 4, 4 * std::mem::size_of::<DspTop2>(), 16 * 8],
    );
    assert_eq!(rc, 0, "Method 29 B=4 failed");
    let norm_b = bytes_to_f32_vec(&outs_b[0]);
    let tap_b = bytes_to_f32_vec(&emu.read_mem(tap_va, 4 * aux_dim * 4));
    for t in 0..4 {
        assert_exact_f32_bits(&norm_b[t * hs..(t + 1) * hs], &seq_norms[t], &format!("M29 norm tok {t}"));
        let t2: DspTop2 = unsafe {
            std::ptr::read_unaligned(
                outs_b[1].as_ptr().add(t * std::mem::size_of::<DspTop2>()) as *const DspTop2,
            )
        };
        assert_eq!(t2.best_id, seq_top2[t].best_id, "M29 best_id tok {t}");
        assert_eq!(t2.best_bits, seq_top2[t].best_bits, "M29 best_bits tok {t}");
        assert_eq!(t2.second_id, seq_top2[t].second_id, "M29 second_id tok {t}");
        assert_eq!(t2.second_bits, seq_top2[t].second_bits, "M29 second_bits tok {t}");
        assert_exact_f32_bits(&tap_b[t * aux_dim..(t + 1) * aux_dim], &seq_taps[t], &format!("M29 aux_tap tok {t}"));
    }

    // Disable aux tap -> zero tap buffer -> run Method 29 -> verify ZERO bytes written!
    emu.set_aux_tap(&TestAuxTapCfg::default());
    let zero_tap = vec![0u8; 4 * aux_dim * 4];
    emu.write_mem(tap_va, &zero_tap);
    emu.write_mem(state_va, &zeros);
    let (rc, _) = emu.invoke(
        29,
        &[as_bytes(&ddesc_b), slice_as_bytes(&aux_b), slice_as_bytes(&h_in_b)],
        &[4 * hs * 4, 4 * std::mem::size_of::<DspTop2>(), 16 * 8],
    );
    assert_eq!(rc, 0);
    let tap_after = emu.read_mem(tap_va, 4 * aux_dim * 4);
    assert!(tap_after.iter().all(|&b| b == 0), "disabled aux tap must not write");
}

// ============================================================================
// Test 5: Real LFM2.5-8B-A1B layers (0=Dense ShortConv k=3, 2=MoE FullAttn,
//         3=MoE ShortConv k=3) vs CPU oracle, step_link (Method 27) vs Method 16
//         0-bit exact, Method 18 rollback, and dense+MoE aux-hidden tap!
// ============================================================================
#[test]
fn test_lfm25_real_layers_moe_shortconv_fullattn_vs_cpu_and_rollback() {
    let ws = WeightSource::open(Path::new(LFM25_Q4_PATH)).unwrap();
    let cfg = ws.load_qwen35_config().unwrap();
    let moe = cfg.moe.as_ref().unwrap();
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let exp_inter = moe.expert_intermediate;
    let n_exp = moe.num_experts;
    let top_k = moe.top_k;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let k_len = cfg.conv_mix.as_ref().unwrap().conv_kernel; // 3
    let max_ctx = 64usize;

    // 1. Build Layer 0 (Dense ShortConv k=3) slab + Layer 2 (MoE FullAttn) + Layer 3 (MoE ShortConv k=3) trunk slab
    let mut dense_slab = Vec::new();
    let mut moe_slab = Vec::new();
    let mut st_cur = 0u64;
    let mut sn_cur = 0u64;

    // State offsets: L0 ShortConv, L2 FullAttn KV, L3 ShortConv
    let l0_sc_off = align_up(st_cur, DATA_ALIGN) as u32;
    st_cur = l0_sc_off as u64 + ((k_len - 1) * hs * 4) as u64;
    let l0_sn_off = align_up(sn_cur, DATA_ALIGN) as u32;
    sn_cur = l0_sn_off as u64 + ((k_len - 1) * hs * 4) as u64;

    let l2_k_off = align_up(st_cur, DATA_ALIGN) as u32;
    st_cur = l2_k_off as u64 + (max_ctx * kv_dim * 2) as u64;
    let l2_v_off = align_up(st_cur, DATA_ALIGN) as u32;
    st_cur = l2_v_off as u64 + (max_ctx * kv_dim * 2) as u64;

    let l3_sc_off = align_up(st_cur, DATA_ALIGN) as u32;
    st_cur = l3_sc_off as u64 + ((k_len - 1) * hs * 4) as u64;
    let l3_sn_off = align_up(sn_cur, DATA_ALIGN) as u32;
    sn_cur = l3_sn_off as u64 + ((k_len - 1) * hs * 4) as u64;

    let state_bytes = align_up(st_cur, 4096) as usize;
    let snap_step_stride = align_up(sn_cur, DATA_ALIGN) as usize;

    // Pack Layer 0 (Dense ShortConv)
    let mut l0d = TestQwen35LayerDesc {
        layer_idx: 0,
        is_full_attn: QWEN35_LAYER_SHORTCONV,
        attn_norm_off: pack_f32_into(&mut dense_slab, &ws.read_f32_vec("blk.0.attn_norm.weight").unwrap()),
        post_attn_norm_off: pack_f32_into(&mut dense_slab, &ws.read_f32_vec("blk.0.post_attention_norm.weight").unwrap()),
        state_conv_off: l0_sc_off,
        snap_conv_off: l0_sn_off,
        ..Default::default()
    };
    let (o, s) = pack_q4_striped_into(&ws, &mut dense_slab, "blk.0.shortconv.in_proj.weight", 3 * hs, hs);
    l0d.qkv_qs_off = o; l0d.qkv_sc_off = s; l0d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 0);
    let (o, s) = pack_q4_striped_into(&ws, &mut dense_slab, "blk.0.shortconv.out_proj.weight", hs, hs);
    l0d.ssm_out_qs_off = o; l0d.ssm_out_sc_off = s; l0d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 3);
    l0d.ssm_conv1d_off = pack_f32_into(
        &mut dense_slab,
        &transpose_shortconv_w(&ws.read_f32_vec("blk.0.shortconv.conv.weight").unwrap(), hs, k_len),
    );
    let (o, s) = pack_q4_striped_into(&ws, &mut dense_slab, "blk.0.ffn_gate.weight", inter, hs);
    l0d.ffn_gate_qs_off = o; l0d.ffn_gate_sc_off = s; l0d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 4);
    let (o, s) = pack_q4_striped_into(&ws, &mut dense_slab, "blk.0.ffn_up.weight", inter, hs);
    l0d.ffn_up_qs_off = o; l0d.ffn_up_sc_off = s; l0d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 5);
    let (o, s) = pack_q4_striped_into(&ws, &mut dense_slab, "blk.0.ffn_down.weight", hs, inter);
    l0d.ffn_down_qs_off = o; l0d.ffn_down_sc_off = s; l0d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 6);

    let mut dense_sd = TestQwen35SlabDesc {
        num_layers: 1,
        pos: 0,
        hidden_size: hs as u32,
        intermediate_size: inter as u32,
        num_heads: cfg.num_attention_heads as u32,
        num_kv_heads: cfg.num_key_value_heads as u32,
        head_dim: cfg.head_dim as u32,
        rotary_dim: cfg.rotary_dim as u32,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_state_size: 0,
        ssm_inner_size: 0,
        kv_capacity: max_ctx as u32,
        rms_norm_eps: cfg.rms_norm_eps,
        slab_dsp_va: 0,
        state_dsp_va: 0,
        snap_dsp_va: 0,
        snap_step_stride: 0,
        attention_scale: cfg.attention_scale,
        flags: QWEN35_SLAB_FLAG_QK_NORM,
        conv_kernel: k_len as u32,
        sliding_window: 0,
        layers: [TestQwen35LayerDesc::default(); MAX_SLAB_LAYERS],
    };
    dense_sd.layers[0] = l0d;

    // Pack Layer 2 (MoE FullAttn) + Layer 3 (MoE ShortConv) trunks
    let pack_moe_trunk = |l: usize, slab: &mut Vec<u8>| -> TestQwen4LayerDesc {
        let p = format!("blk.{l}");
        let is_sc = l == 3;
        let flags = Q4_LAYER_FLAG_STD_RESIDUAL
            | Q4_LAYER_FLAG_KV_FP16
            | Q4_LAYER_FLAG_UNGATED_ATTN
            | Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS
            | Q4_LAYER_FLAG_NO_SHEXP_GATE
            | if is_sc { Q4_LAYER_FLAG_SHORTCONV } else { 0 };
        let mut d = TestQwen4LayerDesc {
            is_full_attn: if is_sc { 0 } else { 1 },
            hidden_size: hs as u32,
            hc_count: 1,
            num_heads: cfg.num_attention_heads as u32,
            num_kv_heads: cfg.num_key_value_heads as u32,
            head_dim: cfg.head_dim as u32,
            rotary_dim: cfg.rotary_dim as u32,
            ssm_state_size: if is_sc { k_len as u32 } else { 0 },
            num_experts: n_exp as u32,
            top_k: top_k as u32,
            shexp_inter: 0,
            kv_capacity: max_ctx as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            state_conv_off: if is_sc { l3_sc_off } else { 0 },
            kv_k_off: if is_sc { 0 } else { l2_k_off },
            kv_v_off: if is_sc { 0 } else { l2_v_off },
            layer_flags: flags,
            attention_scale: cfg.attention_scale,
            routed_scaling: moe.routed_scaling,
            router_norm_eps: moe.norm_eps,
            layer_idx: l as u32,
            ..Default::default()
        };
        d.hc_attn_norm_off = pack_f32_into(slab, &ws.read_f32_vec(&format!("{p}.attn_norm.weight")).unwrap());
        d.hc_ffn_norm_off = pack_f32_into(slab, &ws.read_f32_vec(&format!("{p}.post_attention_norm.weight")).unwrap());
        if is_sc {
            let (o, s) = pack_q4_striped_into(&ws, slab, &format!("{p}.shortconv.in_proj.weight"), 3 * hs, hs);
            d.qkv_gate_qs_off = o; d.qkv_gate_sc_off = s; d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 0);
            let (o, s) = pack_q4_striped_into(&ws, slab, &format!("{p}.shortconv.out_proj.weight"), hs, hs);
            d.ssm_out_qs_off = o; d.ssm_out_sc_off = s; d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 3);
            d.ssm_conv1d_off = pack_f32_into(
                slab,
                &transpose_shortconv_w(&ws.read_f32_vec(&format!("{p}.shortconv.conv.weight")).unwrap(), hs, k_len),
            );
        } else {
            d.q_norm_off = pack_f32_into(slab, &ws.read_f32_vec(&format!("{p}.attn_q_norm.weight")).unwrap());
            d.k_norm_off = pack_f32_into(slab, &ws.read_f32_vec(&format!("{p}.attn_k_norm.weight")).unwrap());
            let (o, s) = pack_q4_striped_into(&ws, slab, &format!("{p}.attn_q.weight"), q_dim, hs);
            d.q_qs_off = o; d.q_sc_off = s; d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 0);
            let (o, s) = pack_q4_striped_into(&ws, slab, &format!("{p}.attn_k.weight"), kv_dim, hs);
            d.k_qs_off = o; d.k_sc_off = s; d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 1);
            let (o, s) = pack_q4_striped_into(&ws, slab, &format!("{p}.attn_v.weight"), kv_dim, hs);
            d.v_qs_off = o; d.v_sc_off = s; d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 2);
            let (o, s) = pack_q4_striped_into(&ws, slab, &format!("{p}.attn_output.weight"), hs, q_dim);
            d.o_qs_off = o; d.o_sc_off = s; d.mat_dtypes |= 1u32 << (MAT_STRIPE_BIT_BASE + 3);
        }
        d.router_f32_off = pack_f32_into(slab, &ws.read_f32_vec(&format!("{p}.ffn_gate_inp.weight")).unwrap());
        d.router_bias_f32_off = pack_f32_into(slab, &ws.read_f32_vec(&format!("{p}.exp_probs_b.bias")).unwrap());
        d
    };
    let mut l2d = pack_moe_trunk(2, &mut moe_slab);
    let mut l3d = pack_moe_trunk(3, &mut moe_slab);

    // Pack all 32 Q4_G32 striped experts for layers 2 and 3 (~380 MB in low-32 host RAM -> fits easily in 2 GB MAP_32BIT!)
    let gate_bytes = q4_g32_total_bytes(exp_inter, hs);
    let up_bytes = gate_bytes;
    let down_bytes = q4_g32_total_bytes(hs, exp_inter);
    let exp_bytes = gate_bytes + up_bytes + down_bytes;
    let exp_stride = align_up((exp_bytes + 128) as u64, 4096) as usize;

    let mut emu = HvxEmuClient::spawn();
    let dense_va = emu.alloc(dense_slab.len());
    emu.write_mem(dense_va, &dense_slab);
    let moe_va = emu.alloc(moe_slab.len());
    emu.write_mem(moe_va, &moe_slab);
    let state_va = emu.alloc(state_bytes);
    let snap_va = emu.alloc(7 * snap_step_stride);
    let mbox_va = emu.alloc(std::mem::size_of::<TestStepLinkMem>());

    dense_sd.slab_dsp_va = dense_va;
    dense_sd.state_dsp_va = state_va;
    l2d.slab_dsp_va = moe_va;
    l2d.state_dsp_va = state_va;
    l3d.slab_dsp_va = moe_va;
    l3d.state_dsp_va = state_va;

    // Load only the experts actually routed on our 4 test tokens + followup (keeps emulator RAM tiny & fast!)
    // Pre-compute CPU oracle for layers 0, 2, 3 (cached by inputs + CPU oracle hash) to get both
    // reference hidden states AND exact active expert set!
    let toks: [u32; 4] = [101, 202, 303, 404];
    let followup_tok: u32 = 505;
    let mut kb = RefKeyBuilder::new("lfm_dsp::lfm25_3layer_cpu_oracle");
    kb.field_path("model", Path::new(LFM25_Q4_PATH))
        .field_u32_slice("layers", &[0, 2, 3])
        .field_u32_slice("toks", &toks)
        .field_u64("followup_tok", followup_tok as u64);
    let key = kb.finish();

    let (cpu_final, active_exps): (Vec<Vec<f32>>, [std::collections::BTreeSet<usize>; 2]) =
        get_or_compute(
            "lfm_dsp",
            &key,
            |(finals, exps): &(Vec<Vec<f32>>, [std::collections::BTreeSet<usize>; 2]), w| {
                w.write_usize(finals.len());
                for v in finals {
                    w.write_f32_slice(v);
                }
                for set in exps {
                    let ids: Vec<u32> = set.iter().map(|&e| e as u32).collect();
                    w.write_u32_slice(&ids);
                }
            },
            |r| {
                let nf = r.read_usize()?;
                let mut finals = Vec::with_capacity(nf);
                for _ in 0..nf {
                    finals.push(r.read_f32_vec()?);
                }
                let e0: std::collections::BTreeSet<usize> =
                    r.read_u32_vec()?.into_iter().map(|x| x as usize).collect();
                let e1: std::collections::BTreeSet<usize> =
                    r.read_u32_vec()?.into_iter().map(|x| x as usize).collect();
                Some((finals, [e0, e1]))
            },
            || {
                let pool = CpuPool::new(4);
                let mut cpu_l0_sc = vec![0.0f32; (k_len - 1) * hs];
                let mut cpu_l2_k: Vec<Vec<f32>> = Vec::new();
                let mut cpu_l2_v: Vec<Vec<f32>> = Vec::new();
                let mut cpu_l3_sc = vec![0.0f32; (k_len - 1) * hs];
                let mut cpu_final = Vec::new();
                let mut active_exps: [std::collections::BTreeSet<usize>; 2] = Default::default();

                for (pos, &tok) in toks.iter().chain(std::iter::once(&followup_tok)).enumerate() {
                    let mut h = vec![0.0f32; hs];
                    ws.lookup_row_f32("token_embd.weight", tok as usize, &mut h).unwrap();

                    // Layer 0: Dense ShortConv
                    {
                        let an = ws.read_f32_vec("blk.0.attn_norm.weight").unwrap();
                        let pan = ws.read_f32_vec("blk.0.post_attention_norm.weight").unwrap();
                        let n = rmsnorm_cpu(&h, &an, cfg.rms_norm_eps);
                        let bcx = gemv_cpu_weight(&pool, &ws, "blk.0.shortconv.in_proj.weight", &n, 3 * hs);
                        let cw = ws.read_f32_vec("blk.0.shortconv.conv.weight").unwrap();
                        let mut y = vec![0.0f32; hs];
                        for d in 0..hs {
                            let u = bcx[d] * bcx[2 * hs + d];
                            let mut acc = 0.0f32;
                            for j in 0..(k_len - 1) { acc += cpu_l0_sc[j * hs + d] * cw[d * k_len + j]; }
                            acc += u * cw[d * k_len + (k_len - 1)];
                            y[d] = bcx[hs + d] * acc;
                            for j in 0..(k_len - 2) { cpu_l0_sc[j * hs + d] = cpu_l0_sc[(j + 1) * hs + d]; }
                            cpu_l0_sc[(k_len - 2) * hs + d] = u;
                        }
                        let op = gemv_cpu_weight(&pool, &ws, "blk.0.shortconv.out_proj.weight", &y, hs);
                        for i in 0..hs { h[i] += op[i]; }
                        let mn = rmsnorm_cpu(&h, &pan, cfg.rms_norm_eps);
                        let fg = gemv_cpu_weight(&pool, &ws, "blk.0.ffn_gate.weight", &mn, inter);
                        let fu = gemv_cpu_weight(&pool, &ws, "blk.0.ffn_up.weight", &mn, inter);
                        let act: Vec<f32> = fg.iter().zip(fu.iter()).map(|(&g, &u)| silu_f32(g) * u).collect();
                        let fd = gemv_cpu_weight(&pool, &ws, "blk.0.ffn_down.weight", &act, hs);
                        for i in 0..hs { h[i] += fd[i]; }
                    }

                    // Layers 2 (MoE FullAttn) and 3 (MoE ShortConv)
                    for (mi, &l) in [2usize, 3usize].iter().enumerate() {
                        let p = format!("blk.{l}");
                        let an = ws.read_f32_vec(&format!("{p}.attn_norm.weight")).unwrap();
                        let pan = ws.read_f32_vec(&format!("{p}.post_attention_norm.weight")).unwrap();
                        let n = rmsnorm_cpu(&h, &an, cfg.rms_norm_eps);
                        let op = if l == 2 {
                            let qn = ws.read_f32_vec(&format!("{p}.attn_q_norm.weight")).unwrap();
                            let kn = ws.read_f32_vec(&format!("{p}.attn_k_norm.weight")).unwrap();
                            let mut q = gemv_cpu_weight(&pool, &ws, &format!("{p}.attn_q.weight"), &n, q_dim);
                            let mut k = gemv_cpu_weight(&pool, &ws, &format!("{p}.attn_k.weight"), &n, kv_dim);
                            let v = gemv_cpu_weight(&pool, &ws, &format!("{p}.attn_v.weight"), &n, kv_dim);
                            for head in 0..cfg.num_attention_heads {
                                let sl = &mut q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                                let nm = rmsnorm_cpu(sl, &qn, cfg.rms_norm_eps);
                                sl.copy_from_slice(&nm);
                                apply_rope_cpu(sl, cfg.rotary_dim, pos, cfg.rope_theta);
                            }
                            for head in 0..cfg.num_key_value_heads {
                                let sl = &mut k[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                                let nm = rmsnorm_cpu(sl, &kn, cfg.rms_norm_eps);
                                sl.copy_from_slice(&nm);
                                apply_rope_cpu(sl, cfg.rotary_dim, pos, cfg.rope_theta);
                            }
                            cpu_l2_k.push(k);
                            cpu_l2_v.push(v);
                            let gqa = cfg.num_attention_heads / cfg.num_key_value_heads;
                            let mut attn_out = vec![0.0f32; q_dim];
                            for head in 0..cfg.num_attention_heads {
                                let kvh = head / gqa;
                                let qh = &q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                                let mut scs = Vec::with_capacity(pos + 1);
                                let mut mx = f32::NEG_INFINITY;
                                for t in 0..=pos {
                                    let kh = &cpu_l2_k[t][kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim];
                                    let s = qh.iter().zip(kh.iter()).map(|(&a, &b)| a * b).sum::<f32>() * cfg.attention_scale;
                                    if s > mx { mx = s; }
                                    scs.push(s);
                                }
                                let mut se = 0.0f32;
                                for s in &mut scs { *s = (*s - mx).exp(); se += *s; }
                                let oh = &mut attn_out[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                                for t in 0..=pos {
                                    let w = scs[t] / se;
                                    let vh = &cpu_l2_v[t][kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim];
                                    for d in 0..cfg.head_dim { oh[d] += w * vh[d]; }
                                }
                            }
                            gemv_cpu_weight(&pool, &ws, &format!("{p}.attn_output.weight"), &attn_out, hs)
                        } else {
                            let bcx = gemv_cpu_weight(&pool, &ws, &format!("{p}.shortconv.in_proj.weight"), &n, 3 * hs);
                            let cw = ws.read_f32_vec(&format!("{p}.shortconv.conv.weight")).unwrap();
                            let mut y = vec![0.0f32; hs];
                            for d in 0..hs {
                                let u = bcx[d] * bcx[2 * hs + d];
                                let mut acc = 0.0f32;
                                for j in 0..(k_len - 1) { acc += cpu_l3_sc[j * hs + d] * cw[d * k_len + j]; }
                                acc += u * cw[d * k_len + (k_len - 1)];
                                y[d] = bcx[hs + d] * acc;
                                for j in 0..(k_len - 2) { cpu_l3_sc[j * hs + d] = cpu_l3_sc[(j + 1) * hs + d]; }
                                cpu_l3_sc[(k_len - 2) * hs + d] = u;
                            }
                            gemv_cpu_weight(&pool, &ws, &format!("{p}.shortconv.out_proj.weight"), &y, hs)
                        };
                        for i in 0..hs { h[i] += op[i]; }

                        let mn = rmsnorm_cpu(&h, &pan, cfg.rms_norm_eps);
                        let rw = ws.read_f32_vec(&format!("{p}.ffn_gate_inp.weight")).unwrap();
                        let rb = ws.read_f32_vec(&format!("{p}.exp_probs_b.bias")).unwrap();
                        let mut scored: Vec<(usize, f32, f32)> = (0..n_exp)
                            .map(|e| {
                                let dot: f32 = (0..hs).map(|d| rw[e * hs + d] * mn[d]).sum();
                                let s = sigmoid_f32(dot);
                                (e, s + rb[e], s)
                            })
                            .collect();
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        let wsum: f32 = scored[..top_k].iter().map(|x| x.2).sum::<f32>() + moe.norm_eps;
                        let mut moe_acc = vec![0.0f32; hs];
                        let mut act_q = vec![0i8; hs];
                        let mut act_sc = vec![0.0f32; hs / 32];
                        let mut act_sum = vec![0i32; hs / 32];
                        quantize_act_q8_g32(&mn, &mut act_q, &mut act_sc, &mut act_sum);
                        for &(eid, _, raw_w) in &scored[..top_k] {
                            active_exps[mi].insert(eid);
                            let w = (raw_w / wsum) * moe.routed_scaling;
                            let gv = ws.expert_matrix(&format!("{p}.ffn_gate_exps.weight"), eid).unwrap();
                            let uv = ws.expert_matrix(&format!("{p}.ffn_up_exps.weight"), eid).unwrap();
                            let dv = ws.expert_matrix(&format!("{p}.ffn_down_exps.weight"), eid).unwrap();
                            let mut g = vec![0.0f32; exp_inter];
                            let mut u = vec![0.0f32; exp_inter];
                            gemv_view_pool(&pool, gv, &mn, &act_q, &act_sc, &act_sum, &mut g);
                            gemv_view_pool(&pool, uv, &mn, &act_q, &act_sc, &act_sum, &mut u);
                            let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| silu_f32(a) * b).collect();
                            let mut dq = vec![0i8; exp_inter];
                            let mut dsc = vec![0.0f32; exp_inter / 32];
                            let mut dsum = vec![0i32; exp_inter / 32];
                            quantize_act_q8_g32(&act, &mut dq, &mut dsc, &mut dsum);
                            let mut d = vec![0.0f32; hs];
                            gemv_view_pool(&pool, dv, &act, &dq, &dsc, &dsum, &mut d);
                            for i in 0..hs { moe_acc[i] += w * d[i]; }
                        }
                        for i in 0..hs { h[i] += moe_acc[i]; }
                    }
                    if pos < 4 {
                        cpu_final.push(h);
                    }
                }
                (cpu_final, active_exps)
            },
        );

    // Allocate & pack ALL 32 experts for layers 2 and 3 (just in case DSP picks a slightly different tie-break,
    // 64 experts * 6 MB = 384 MB fits comfortably in MAP_32BIT!)
    let mut exp_va_map: [Vec<u32>; 2] = [vec![0u32; n_exp], vec![0u32; n_exp]];
    let mut load_expert = |emu: &mut HvxEmuClient, mi: usize, l: usize, eid: usize| -> u32 {
        if exp_va_map[mi][eid] != 0 {
            return exp_va_map[mi][eid];
        }
        let p = format!("blk.{l}");
        let mut buf = vec![0u8; exp_stride];
        let gt = ws.aegon_expert_tensor(&format!("{p}.ffn_gate_exps.weight")).unwrap();
        let ut = ws.aegon_expert_tensor(&format!("{p}.ffn_up_exps.weight")).unwrap();
        let dt = ws.aegon_expert_tensor(&format!("{p}.ffn_down_exps.weight")).unwrap();
        buf[0..gate_bytes].copy_from_slice(&gt.bytes[eid * gt.expert_stride..eid * gt.expert_stride + gate_bytes]);
        q4_stripe_rearrange_in_place(&mut buf[0..gate_bytes], exp_inter, hs);
        buf[gate_bytes..gate_bytes + up_bytes].copy_from_slice(&ut.bytes[eid * ut.expert_stride..eid * ut.expert_stride + up_bytes]);
        q4_stripe_rearrange_in_place(&mut buf[gate_bytes..gate_bytes + up_bytes], exp_inter, hs);
        buf[gate_bytes + up_bytes..exp_bytes].copy_from_slice(&dt.bytes[eid * dt.expert_stride..eid * dt.expert_stride + down_bytes]);
        q4_stripe_rearrange_in_place(&mut buf[gate_bytes + up_bytes..exp_bytes], hs, exp_inter);
        let va = emu.alloc(exp_stride);
        emu.write_mem(va, &buf);
        exp_va_map[mi][eid] = va;
        va
    };
    for (mi, &l) in [2usize, 3usize].iter().enumerate() {
        for &eid in &active_exps[mi] {
            load_expert(&mut emu, mi, l, eid);
        }
    }

    // Configure aux tap for layers [0, 2, 3] (crosses Dense -> MoE FullAttn -> MoE ShortConv!)
    let aux_dim = 3 * hs;
    let tap_bytes = align_up((8 * aux_dim * 4) as u64, 4096) as usize;
    let tap_va = emu.alloc(tap_bytes);
    let mut tap_cfg = TestAuxTapCfg {
        tap_buf_dsp_va: tap_va,
        row_stride_f32: aux_dim as u32,
        hs: hs as u32,
        num_taps: 3,
        tap_layers: [0; 8],
    };
    tap_cfg.tap_layers[0] = 0;
    tap_cfg.tap_layers[1] = 2;
    tap_cfg.tap_layers[2] = 3;
    emu.set_aux_tap(&tap_cfg);

    // 2. Run B=1 sequential via Method 7 (L0) + Method 8 (L2 start) + step_link Method 27 (L2->L3->out)!
    emu.step_link_start(mbox_va);
    let mut sl_seq = 0u32;
    let mut seq_h = Vec::new();
    let mut seq_taps = Vec::new();
    let mut seq_states = Vec::new();

    for (t, &tok) in toks.iter().enumerate() {
        let mut h_in = vec![0.0f32; hs];
        ws.lookup_row_f32("token_embd.weight", tok as usize, &mut h_in).unwrap();
        let aux = build_dual_rope_aux(&cfg, t, 1);
        let dummy = [0u8; 4];

        // Layer 0 (Method 7)
        dense_sd.pos = t as u32;
        dense_sd.snap_dsp_va = 0;
        let (rc, outs0) = emu.invoke(
            7,
            &[&dummy, as_bytes(&dense_sd), slice_as_bytes(&aux), slice_as_bytes(&h_in)],
            &[hs * 4, 4, 64],
        );
        assert_eq!(rc, 0);
        let h_after_l0 = bytes_to_f32_vec(&outs0[0]);

        // Layer 2 start (Method 8)
        let mut l2 = l2d;
        l2.pos = t as u32;
        let (rc, outs8) = emu.invoke(
            8,
            &[as_bytes(&l2), slice_as_bytes(&aux), slice_as_bytes(&h_after_l0)],
            &[std::mem::size_of::<TestQwen4RouteOut>(), 32],
        );
        assert_eq!(rc, 0);
        let r2: TestQwen4RouteOut = unsafe { std::ptr::read_unaligned(outs8[0].as_ptr() as *const TestQwen4RouteOut) };

        // Layer 2 MoE + fused Layer 3 ShortConv trunk via step_link Method 9
        let mut step2 = TestQwen4MoeStepDesc {
            top_k: top_k as u32,
            hs: hs as u32,
            hc: 1,
            inter: exp_inter as u32,
            gate_bytes: gate_bytes as u32,
            up_bytes: up_bytes as u32,
            gate_is_q4k: EXP_FMT_Q4_STRIPE,
            up_is_q4k: EXP_FMT_Q4_STRIPE,
            down_is_q4k: EXP_FMT_Q4_STRIPE,
            has_next_layer: 1,
            return_h_streams: 0,
            total_top_k: top_k as u32,
            next_layer: { let mut x = l3d; x.pos = t as u32; x },
            ..Default::default()
        };
        for k in 0..top_k {
            step2.exp_dsp_va[k] = load_expert(&mut emu, 0, 2, r2.top_idx[k] as usize);
            step2.top_w[k] = r2.top_w[k];
            step2.exp_slot[k] = k as u8;
        }
        let mut mbox = TestStepLinkMem {
            cmd_seq: 0,
            method: 0,
            n_sync: 0,
            sync_bytes: 0,
            sync_va: [0; 16],
            _pad0: [0; 12],
            aux: aux[..128].try_into().unwrap(),
            step: step2,
            _pad1: [0; 1],
            done_seq: 0,
            rc: 0,
            _pad2: [0; 30],
            stats: [0; 4],
            _pad3: [0; 24],
            route: TestQwen4RouteOut::default(),
            h_out: [0.0; 4 * 2048],
        };
        emu.write_mem(mbox_va + 128, &as_bytes(&mbox)[128..1152]);
        sl_seq += 1;
        assert_eq!(emu.step_link_call(mbox_va, 9, sl_seq), 0);
        let r3_bytes = emu.read_mem(mbox_va + 1408, 128);
        let r3: TestQwen4RouteOut = unsafe { std::ptr::read_unaligned(r3_bytes.as_ptr() as *const TestQwen4RouteOut) };

        // Layer 3 MoE finish (return_h_streams = 1) via step_link Method 9
        let mut step3 = TestQwen4MoeStepDesc {
            top_k: top_k as u32,
            hs: hs as u32,
            hc: 1,
            inter: exp_inter as u32,
            gate_bytes: gate_bytes as u32,
            up_bytes: up_bytes as u32,
            gate_is_q4k: EXP_FMT_Q4_STRIPE,
            up_is_q4k: EXP_FMT_Q4_STRIPE,
            down_is_q4k: EXP_FMT_Q4_STRIPE,
            has_next_layer: 0,
            return_h_streams: 1,
            total_top_k: top_k as u32,
            ..Default::default()
        };
        for k in 0..top_k {
            step3.exp_dsp_va[k] = load_expert(&mut emu, 1, 3, r3.top_idx[k] as usize);
            step3.top_w[k] = r3.top_w[k];
            step3.exp_slot[k] = k as u8;
        }
        mbox.step = step3;
        emu.write_mem(mbox_va + 128, &as_bytes(&mbox)[128..1152]);
        sl_seq += 1;
        assert_eq!(emu.step_link_call(mbox_va, 9, sl_seq), 0);
        let h_final = bytes_to_f32_vec(&emu.read_mem(mbox_va + 1536, hs * 4));
        let tap_row = bytes_to_f32_vec(&emu.read_mem(tap_va, aux_dim * 4));

        // Verify CPU oracle cosine similarity!
        let c = cos_sim(&h_final, &cpu_final[t]);
        eprintln!("[lfm2.5-dsp vs cpu] tok={t} (L0 SC + L2 MoE FullAttn + L3 MoE SC) cos={c:.6}");
        assert!(c > 0.999, "LFM2.5 tok {t} DSP vs CPU cos too low: {c}");
        // Verify aux tap slot 0 == h_after_l0 and slot 2 == h_final (0-bit exact!)
        assert_exact_f32_bits(&tap_row[0..hs], &h_after_l0, &format!("LFM2.5 tap L0 tok {t}"));
        assert_exact_f32_bits(&tap_row[2 * hs..3 * hs], &h_final, &format!("LFM2.5 tap L3 tok {t}"));

        seq_h.push(h_final);
        seq_taps.push(tap_row);
        seq_states.push(emu.read_mem(state_va, state_bytes));
    }

    // 3. Reset state -> run B=4 batched verify via Method 12 (L0) + Method 16 (L2 + L3) with snapshots!
    let zeros = vec![0u8; state_bytes];
    emu.write_mem(state_va, &zeros);
    let mut h_in_b = vec![0.0f32; 4 * hs];
    for t in 0..4 {
        ws.lookup_row_f32("token_embd.weight", toks[t] as usize, &mut h_in_b[t * hs..(t + 1) * hs]).unwrap();
    }
    let aux_b = build_dual_rope_aux(&cfg, 0, 4);
    let dummy = [0u8; 4];

    // Layer 0 (Method 12 with snapshot!)
    dense_sd.pos = 0;
    dense_sd.snap_dsp_va = snap_va;
    dense_sd.snap_step_stride = snap_step_stride as u32;
    let (rc, outs12) = emu.invoke(
        12,
        &[&dummy, as_bytes(&dense_sd), slice_as_bytes(&aux_b), slice_as_bytes(&h_in_b)],
        &[4 * hs * 4, 4, 64],
    );
    assert_eq!(rc, 0);
    let h_after_l0_b = bytes_to_f32_vec(&outs12[0]);

    // Layer 2 trunk (Method 16 op_code=0)
    let pdesc_t2 = TestQwen4PrefillDesc {
        op_code: 0,
        batch: 4,
        flags: 1, // load_h_in
        hs: hs as u32,
        hc: 1,
        inter: exp_inter as u32,
        snap_dsp_va: snap_va,
        snap_step_stride: snap_step_stride as u32,
        top_k: top_k as u32,
        layer: { let mut x = l2d; x.pos = 0; x },
        ..Default::default()
    };
    let (rc, outs_t2) = emu.invoke(
        16,
        &[as_bytes(&pdesc_t2), slice_as_bytes(&aux_b), slice_as_bytes(&h_after_l0_b)],
        &[4 * std::mem::size_of::<TestQwen4RouteOut>(), 32],
    );
    assert_eq!(rc, 0);
    let mut build_groups = |emu: &mut HvxEmuClient, mi: usize, l: usize, rbytes: &[u8]| -> Vec<TestQwen4ExpGroup> {
        let mut by_exp: std::collections::BTreeMap<u32, TestQwen4ExpGroup> = Default::default();
        for t in 0..4usize {
            let r: TestQwen4RouteOut = unsafe {
                std::ptr::read_unaligned(rbytes.as_ptr().add(t * 128) as *const TestQwen4RouteOut)
            };
            for k in 0..top_k {
                let eid = r.top_idx[k];
                let va = load_expert(emu, mi, l, eid as usize);
                let g = by_exp.entry(eid).or_insert_with(|| TestQwen4ExpGroup {
                    exp_dsp_va: va,
                    ..Default::default()
                });
                let idx = g.count as usize;
                g.tok_idx[idx] = t as u8;
                g.tok_rank[idx] = k as u8;
                g.tok_w[idx] = r.top_w[k];
                g.count += 1;
            }
        }
        by_exp.into_values().collect()
    };

    // Layer 2 MoE + fused Layer 3 ShortConv trunk (with snapshot!)
    let g2 = build_groups(&mut emu, 0, 2, &outs_t2[0]);
    let pdesc_m2 = TestQwen4PrefillDesc {
        op_code: 1,
        batch: 4,
        flags: Q4P_FLAG_EXP_Q4_STRIPE | 1 | 2 | 16, // prequant + inject + fuse_next
        hs: hs as u32,
        hc: 1,
        inter: exp_inter as u32,
        gate_bytes: gate_bytes as u32,
        up_bytes: up_bytes as u32,
        n_groups: g2.len() as u32,
        snap_dsp_va: snap_va,
        snap_step_stride: snap_step_stride as u32,
        snap_conv_off: l3_sn_off,
        top_k: top_k as u32,
        layer: { let mut x = l3d; x.pos = 0; x },
        ..Default::default()
    };
    let (rc, outs_m2) = emu.invoke(
        16,
        &[as_bytes(&pdesc_m2), slice_as_bytes(&g2)],
        &[4 * std::mem::size_of::<TestQwen4RouteOut>(), 32],
    );
    assert_eq!(rc, 0);

    // Layer 3 MoE finish (return_h_out)
    let g3 = build_groups(&mut emu, 1, 3, &outs_m2[0]);
    let pdesc_m3 = TestQwen4PrefillDesc {
        op_code: 1,
        batch: 4,
        flags: Q4P_FLAG_EXP_Q4_STRIPE | 1 | 2 | 4, // prequant + inject + return_h_out
        hs: hs as u32,
        hc: 1,
        inter: exp_inter as u32,
        gate_bytes: gate_bytes as u32,
        up_bytes: up_bytes as u32,
        n_groups: g3.len() as u32,
        top_k: top_k as u32,
        ..Default::default()
    };
    let (rc, outs_m3) = emu.invoke(
        16,
        &[as_bytes(&pdesc_m3), slice_as_bytes(&g3)],
        &[4 * hs * 4, 32],
    );
    assert_eq!(rc, 0);
    let batch_h = bytes_to_f32_vec(&outs_m3[0]);
    let batch_taps = bytes_to_f32_vec(&emu.read_mem(tap_va, 4 * aux_dim * 4));

    // Assert 0-bit exact identity between B=1 (Method 7 + step_link) and B=4 (Method 12 + Method 16)!
    for t in 0..4 {
        assert_exact_f32_bits(&batch_h[t * hs..(t + 1) * hs], &seq_h[t], &format!("LFM2.5 B=4 vs B=1 tok {t}"));
        assert_exact_f32_bits(&batch_taps[t * aux_dim..(t + 1) * aux_dim], &seq_taps[t], &format!("LFM2.5 aux_tap B=4 vs B=1 tok {t}"));
    }

    // 4. Verify Method 18 rollback for keep = 1, 2, 3 on BOTH L0 dense ShortConv AND L3 MoE ShortConv!
    let state_after_batch = emu.read_mem(state_va, state_bytes);
    let mut f_in = vec![0.0f32; hs];
    ws.lookup_row_f32("token_embd.weight", followup_tok as usize, &mut f_in).unwrap();

    for keep in [1usize, 2, 3] {
        emu.write_mem(state_va, &state_after_batch);
        let mut rdesc = TestRestoreDesc {
            state_dsp_va: state_va,
            snap_slot_dsp_va: snap_va + ((keep - 1) * snap_step_stride) as u32,
            num_entries: 2,
            _pad: 0,
            entries: [TestRestoreEntry::default(); MAX_RESTORE_ENTRIES],
        };
        rdesc.entries[0] = TestRestoreEntry { dst_off: l0_sc_off, src_off: l0_sn_off, n_bytes: ((k_len - 1) * hs * 4) as u32 };
        rdesc.entries[1] = TestRestoreEntry { dst_off: l3_sc_off, src_off: l3_sn_off, n_bytes: ((k_len - 1) * hs * 4) as u32 };
        let (rc, _) = emu.invoke(18, &[as_bytes(&rdesc)], &[16]);
        assert_eq!(rc, 0);

        let mut run_one = |emu: &mut HvxEmuClient, sl_seq: &mut u32| -> Vec<f32> {
            let f_aux = build_dual_rope_aux(&cfg, keep, 1);
            dense_sd.pos = keep as u32;
            dense_sd.snap_dsp_va = 0;
            let (rc, o0) = emu.invoke(7, &[&dummy, as_bytes(&dense_sd), slice_as_bytes(&f_aux), slice_as_bytes(&f_in)], &[hs * 4, 4, 64]);
            assert_eq!(rc, 0);
            let h0 = bytes_to_f32_vec(&o0[0]);
            let mut l2 = l2d; l2.pos = keep as u32;
            let (rc, o8) = emu.invoke(8, &[as_bytes(&l2), slice_as_bytes(&f_aux), slice_as_bytes(&h0)], &[128, 32]);
            assert_eq!(rc, 0);
            let r2: TestQwen4RouteOut = unsafe { std::ptr::read_unaligned(o8[0].as_ptr() as *const TestQwen4RouteOut) };
            let mut step2 = TestQwen4MoeStepDesc {
                top_k: top_k as u32, hs: hs as u32, hc: 1, inter: exp_inter as u32,
                gate_bytes: gate_bytes as u32, up_bytes: up_bytes as u32,
                gate_is_q4k: EXP_FMT_Q4_STRIPE, up_is_q4k: EXP_FMT_Q4_STRIPE, down_is_q4k: EXP_FMT_Q4_STRIPE,
                has_next_layer: 1, return_h_streams: 0, total_top_k: top_k as u32,
                next_layer: { let mut x = l3d; x.pos = keep as u32; x },
                ..Default::default()
            };
            for k in 0..top_k {
                step2.exp_dsp_va[k] = load_expert(emu, 0, 2, r2.top_idx[k] as usize);
                step2.top_w[k] = r2.top_w[k];
                step2.exp_slot[k] = k as u8;
            }
            let mut mbox = TestStepLinkMem {
                cmd_seq: 0, method: 0, n_sync: 0, sync_bytes: 0, sync_va: [0; 16], _pad0: [0; 12],
                aux: f_aux[..128].try_into().unwrap(), step: step2, _pad1: [0; 1],
                done_seq: 0, rc: 0, _pad2: [0; 30], stats: [0; 4], _pad3: [0; 24],
                route: TestQwen4RouteOut::default(), h_out: [0.0; 4 * 2048],
            };
            emu.write_mem(mbox_va + 128, &as_bytes(&mbox)[128..1152]);
            *sl_seq += 1;
            assert_eq!(emu.step_link_call(mbox_va, 9, *sl_seq), 0);
            let r3b = emu.read_mem(mbox_va + 1408, 128);
            let r3: TestQwen4RouteOut = unsafe { std::ptr::read_unaligned(r3b.as_ptr() as *const TestQwen4RouteOut) };
            let mut step3 = TestQwen4MoeStepDesc {
                top_k: top_k as u32, hs: hs as u32, hc: 1, inter: exp_inter as u32,
                gate_bytes: gate_bytes as u32, up_bytes: up_bytes as u32,
                gate_is_q4k: EXP_FMT_Q4_STRIPE, up_is_q4k: EXP_FMT_Q4_STRIPE, down_is_q4k: EXP_FMT_Q4_STRIPE,
                has_next_layer: 0, return_h_streams: 1, total_top_k: top_k as u32,
                ..Default::default()
            };
            for k in 0..top_k {
                step3.exp_dsp_va[k] = load_expert(emu, 1, 3, r3.top_idx[k] as usize);
                step3.top_w[k] = r3.top_w[k];
                step3.exp_slot[k] = k as u8;
            }
            mbox.step = step3;
            emu.write_mem(mbox_va + 128, &as_bytes(&mbox)[128..1152]);
            *sl_seq += 1;
            assert_eq!(emu.step_link_call(mbox_va, 9, *sl_seq), 0);
            bytes_to_f32_vec(&emu.read_mem(mbox_va + 1536, hs * 4))
        };

        let h_rb = run_one(&mut emu, &mut sl_seq);
        emu.write_mem(state_va, &seq_states[keep - 1]);
        let h_clean = run_one(&mut emu, &mut sl_seq);
        assert_exact_f32_bits(&h_rb, &h_clean, &format!("LFM2.5 rollback keep={keep}"));
    }

    sl_seq += 1;
    emu.step_link_stop(mbox_va, sl_seq);
}

// ============================================================================
// Test 6: DSP-side snapshot overflow guards (Fix 1.1)
// Rejects any verify batch above the model's snapshot slot limit without
// touching memory past the snapshot buffer:
//   - DeltaNet (Method 12, Method 29, Method 16): B <= 4 (3 slots); B = 5 -> -2
//   - ShortConv (Method 12, Method 16): B <= 8 (7 slots); B = 9 -> -2
// ============================================================================
#[test]
fn test_dsp_snapshot_batch_bounds_guards() {
    let mut emu = HvxEmuClient::spawn();
    let hs = 256usize;
    let dummy = [0u8; 4];

    // Allocate dummy buffers + canary snapshot buffer (all 0xA5 bytes)
    let slab_va = emu.alloc(4096);
    let state_va = emu.alloc(4096);
    let snap_va = emu.alloc(4096);
    let canary = vec![0xA5u8; 4096];
    emu.write_mem(snap_va, &canary);

    // 1. Method 12 (op_run_qwen35_slab_prefill): DeltaNet layer + snap_dsp_va != 0 + batch = 5 -> -2
    let mut sd_dn = TestQwen35SlabDesc {
        num_layers: 1,
        hidden_size: hs as u32,
        intermediate_size: hs as u32,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        ssm_num_k_heads: 2,
        ssm_num_v_heads: 2,
        ssm_state_size: 64,
        ssm_inner_size: 128,
        kv_capacity: 64,
        pos: 0,
        rms_norm_eps: 1e-6,
        slab_dsp_va: slab_va,
        state_dsp_va: state_va,
        snap_dsp_va: snap_va,
        snap_step_stride: 1024,
        attention_scale: 0.125,
        flags: 0,
        conv_kernel: 0,
        sliding_window: 0,
        layers: [TestQwen35LayerDesc::default(); MAX_SLAB_LAYERS],
    };
    sd_dn.layers[0].is_full_attn = 0; // QWEN35_LAYER_DELTANET = 0

    let aux_5 = vec![0.0f32; 5 * 128];
    let h_5 = vec![0.0f32; 5 * hs];
    let (rc, _) = emu.invoke(
        12,
        &[&dummy, as_bytes(&sd_dn), slice_as_bytes(&aux_5), slice_as_bytes(&h_5)],
        &[5 * hs * 4, 4, 64],
    );
    assert_eq!(rc, -2, "Method 12 must reject DeltaNet batch=5 when snap_dsp_va != 0");
    assert_eq!(emu.read_mem(snap_va, 4096), canary, "Method 12 must not touch snap buffer on rejection");

    // 2. Method 12: ShortConv layer + snap_dsp_va != 0 + batch = 9 -> -2
    let mut sd_sc = sd_dn;
    sd_sc.layers[0].is_full_attn = 3; // QWEN35_LAYER_SHORTCONV = 3
    let aux_9 = vec![0.0f32; 9 * 128];
    let h_9 = vec![0.0f32; 9 * hs];
    let (rc, _) = emu.invoke(
        12,
        &[&dummy, as_bytes(&sd_sc), slice_as_bytes(&aux_9), slice_as_bytes(&h_9)],
        &[9 * hs * 4, 4, 64],
    );
    assert_eq!(rc, -2, "Method 12 must reject ShortConv batch=9 when snap_dsp_va != 0");
    assert_eq!(emu.read_mem(snap_va, 4096), canary, "Method 12 ShortConv must not touch snap buffer on rejection");

    // 3. Method 29 (op_run_dense_step, DENSE_ARCH_QWEN35): DeltaNet slab + snap_dsp_va != 0 + batch = 5 -> -2
    let meta_va = emu.alloc(4096);
    emu.write_mem(meta_va, as_bytes(&sd_dn));
    let lm_va = emu.alloc(4096);
    let ddesc = TestDenseStepDesc {
        arch: 1, // DENSE_ARCH_QWEN35
        batch: 5,
        pos0: 0,
        num_slabs: 1,
        hidden_size: hs as u32,
        vocab_size: 256,
        num_layers: 1,
        rms_norm_eps: 1e-6,
        slab_descs_dsp_va: meta_va,
        kv_state_dsp_va: state_va,
        final_norm_dsp_va: meta_va + 2048,
        lm_head_dsp_va: lm_va,
        lm_head_sc_off: 1024,
        snap_dsp_va: snap_va,
        snap_step_stride: 1024,
        ..Default::default()
    };
    let (rc, _) = emu.invoke(
        29,
        &[as_bytes(&ddesc), slice_as_bytes(&h_5), slice_as_bytes(&aux_5)],
        &[5 * hs * 4, 5 * 16, 64],
    );
    assert_eq!(rc, -2, "Method 29 must reject DeltaNet batch=5 when snap_dsp_va != 0");
    assert_eq!(emu.read_mem(snap_va, 4096), canary, "Method 29 must not touch snap buffer on rejection");

    // 4. Method 16 (q4p_run_trunk_batch, op_code=0): DeltaNet layer + snap_dsp_va != 0 + batch = 5 -> -2
    let mut pdesc_dn = TestQwen4PrefillDesc {
        op_code: 0,
        batch: 5,
        flags: 1,
        hs: hs as u32,
        hc: 1,
        inter: hs as u32,
        snap_dsp_va: snap_va,
        snap_step_stride: 1024,
        top_k: 4,
        ..Default::default()
    };
    pdesc_dn.layer.slab_dsp_va = slab_va;
    pdesc_dn.layer.state_dsp_va = state_va;
    pdesc_dn.layer.hidden_size = hs as u32;
    pdesc_dn.layer.hc_count = 1;
    pdesc_dn.layer.is_full_attn = 0;
    pdesc_dn.layer.layer_flags = Q4_LAYER_FLAG_STD_RESIDUAL; // DeltaNet (not ShortConv)
    let (rc, _) = emu.invoke(
        16,
        &[as_bytes(&pdesc_dn), slice_as_bytes(&aux_5), slice_as_bytes(&h_5)],
        &[5 * 128, 64],
    );
    assert_eq!(rc, -2, "Method 16 must reject Qwen4 DeltaNet batch=5 when snap_dsp_va != 0");
    assert_eq!(emu.read_mem(snap_va, 4096), canary, "Method 16 DeltaNet must not touch snap buffer on rejection");

    // 5. Method 16: ShortConv layer + snap_dsp_va != 0 + batch = 9 -> -2
    let mut pdesc_sc = pdesc_dn;
    pdesc_sc.batch = 9;
    pdesc_sc.layer.layer_flags = Q4_LAYER_FLAG_STD_RESIDUAL | Q4_LAYER_FLAG_SHORTCONV;
    let (rc, _) = emu.invoke(
        16,
        &[as_bytes(&pdesc_sc), slice_as_bytes(&aux_9), slice_as_bytes(&h_9)],
        &[9 * 128, 64],
    );
    assert_eq!(rc, -2, "Method 16 must reject ShortConv batch=9 when snap_dsp_va != 0");
    assert_eq!(emu.read_mem(snap_va, 4096), canary, "Method 16 ShortConv must not touch snap buffer on rejection");
}

// ============================================================================
// Test 7: Multi-session g_aux_tap ownership isolation on real DSP (Fix 1.2)
// Drives the production AuxTapOwnerTracker against one shared DSP instance
// with 3 sessions (tapped A, tapped B, untapped C):
//   - single-session hot path: 0 extra Method 30 RPCs
//   - untapped C never overwrites A's tap buffer
//   - dropping non-owner A does not disable B's active tap
//   - dropping owner A2 disables global tap; B re-installs cleanly on next step
// ============================================================================
#[test]
fn test_aux_tap_multi_session_isolation_dsp() {
    use aegon_hexagon::qwen35_dsp::{AegonAuxTapCfg, AuxTapOwnerTracker};

    let ws = WeightSource::open(Path::new(LFM3_Q4_PATH)).unwrap();
    let built = build_lfm3_real_3layer_slab(&ws, 32);
    let hs = built.cfg.hidden_size;
    let aux_dim = 2 * hs;
    let tap_bytes = align_up((4 * aux_dim * 4) as u64, 4096) as usize;
    let dummy = [0u8; 4];

    let mut emu = HvxEmuClient::spawn();
    let slab_va = emu.alloc(built.slab_bytes.len());
    emu.write_mem(slab_va, &built.slab_bytes);

    let state_a = emu.alloc(built.state_bytes);
    let state_b = emu.alloc(built.state_bytes);
    let state_c = emu.alloc(built.state_bytes);
    let state_ref = emu.alloc(built.state_bytes);

    let tap_a_va = emu.alloc(tap_bytes);
    let tap_b_va = emu.alloc(tap_bytes);
    let tap_a2_va = emu.alloc(tap_bytes);
    let tap_ref_va = emu.alloc(tap_bytes);

    let make_cfg = |va: u32| -> AegonAuxTapCfg {
        let mut c = AegonAuxTapCfg {
            tap_buf_dsp_va: va,
            row_stride_f32: aux_dim as u32,
            hs: hs as u32,
            num_taps: 2,
            tap_layers: [0; 8],
        };
        c.tap_layers[0] = 0;
        c.tap_layers[1] = 4;
        c
    };

    let send_cfg = |emu: &mut HvxEmuClient, count: &mut usize, cfg: &AegonAuxTapCfg| -> Result<(), String> {
        *count += 1;
        let mut pdesc = TestQwen4PrefillDesc::default();
        pdesc.op_code = 2;
        pdesc.flags = 6;
        let (rc, _) = emu.invoke(16, &[as_bytes(&pdesc), as_bytes(cfg)], &[4]);
        if rc != 0 {
            Err(format!("set_aux_tap failed rc={rc}"))
        } else {
            Ok(())
        }
    };

    let run_tok = |emu: &mut HvxEmuClient, state_va: u32, pos: usize, tok: u32| {
        let mut h_in = vec![0.0f32; hs];
        ws.lookup_row_f32("token_embd.weight", tok as usize, &mut h_in).unwrap();
        let aux = build_dual_rope_aux(&built.cfg, pos, 1);
        let mut sd = built.slab_desc;
        sd.slab_dsp_va = slab_va;
        sd.state_dsp_va = state_va;
        sd.pos = pos as u32;
        let (rc, _) = emu.invoke(
            7,
            &[&dummy, as_bytes(&sd), slice_as_bytes(&aux), slice_as_bytes(&h_in)],
            &[hs * 4, 4, 64],
        );
        assert_eq!(rc, 0);
    };

    // First collect ground-truth reference taps for session B's 3-token trajectory [55, 66, 88].
    let ref_cfg = make_cfg(tap_ref_va);
    let mut ref_b_taps = Vec::new();
    let mut dummy_cnt = 0usize;
    send_cfg(&mut emu, &mut dummy_cnt, &ref_cfg).unwrap();
    for (p, &tok) in [55u32, 66, 88].iter().enumerate() {
        run_tok(&mut emu, state_ref, p, tok);
        ref_b_taps.push(bytes_to_f32_vec(&emu.read_mem(tap_ref_va, aux_dim * 4)));
    }
    // Reset DSP global tap before starting tracker test.
    let zero_cfg = AegonAuxTapCfg::default();
    send_cfg(&mut emu, &mut dummy_cnt, &zero_cfg).unwrap();

    let tracker = AuxTapOwnerTracker::new();
    let mut cfg_rpcs = 0usize;

    let s_a = tracker.alloc_session_id();
    let s_b = tracker.alloc_session_id();
    let s_c = tracker.alloc_session_id();
    let cfg_a = make_cfg(tap_a_va);
    let cfg_b = make_cfg(tap_b_va);

    // 1. Session A installs tap & runs 2 steps -> 1 RPC total (0 extra RPCs on step 2).
    tracker.install(s_a, &cfg_a, |c| send_cfg(&mut emu, &mut cfg_rpcs, c)).unwrap();
    tracker.ensure_active(s_a, Some(&cfg_a), |c| send_cfg(&mut emu, &mut cfg_rpcs, c)).unwrap();
    run_tok(&mut emu, state_a, 0, 11);
    tracker.ensure_active(s_a, Some(&cfg_a), |c| send_cfg(&mut emu, &mut cfg_rpcs, c)).unwrap();
    run_tok(&mut emu, state_a, 1, 22);
    assert_eq!(cfg_rpcs, 1, "single-session hot path must incur 0 extra Method 30 RPCs");
    let tap_a_after_22 = emu.read_mem(tap_a_va, aux_dim * 4);
    assert!(bytes_to_f32_vec(&tap_a_after_22).iter().any(|&v| v != 0.0));

    // 2. Untapped session C runs -> clears global tap (cfg_rpcs=2) so A's buffer is UNTOUCHED!
    tracker.ensure_active(s_c, None, |c| send_cfg(&mut emu, &mut cfg_rpcs, c)).unwrap();
    assert_eq!(cfg_rpcs, 2);
    run_tok(&mut emu, state_c, 0, 99);
    assert_eq!(
        emu.read_mem(tap_a_va, aux_dim * 4),
        tap_a_after_22,
        "untapped session C must never write into session A's tap buffer"
    );

    // 3. Session B installs tap & runs token 55 -> matches ref_b_taps[0], A's buffer still untouched.
    tracker.install(s_b, &cfg_b, |c| send_cfg(&mut emu, &mut cfg_rpcs, c)).unwrap();
    assert_eq!(cfg_rpcs, 3);
    tracker.ensure_active(s_b, Some(&cfg_b), |c| send_cfg(&mut emu, &mut cfg_rpcs, c)).unwrap();
    run_tok(&mut emu, state_b, 0, 55);
    assert_eq!(cfg_rpcs, 3);
    let tap_b_0 = bytes_to_f32_vec(&emu.read_mem(tap_b_va, aux_dim * 4));
    assert_exact_f32_bits(&tap_b_0, &ref_b_taps[0], "session B step 0 aux tap");
    assert_eq!(emu.read_mem(tap_a_va, aux_dim * 4), tap_a_after_22);

    // 4. Drop non-owner session A while B owns -> 0 RPCs! B runs token 66 with 0 RPCs & fresh rows!
    tracker.release_if_owner(s_a, |c| send_cfg(&mut emu, &mut cfg_rpcs, c)).unwrap();
    assert_eq!(cfg_rpcs, 3, "dropping non-owner session A must not clear B's active tap");
    tracker.ensure_active(s_b, Some(&cfg_b), |c| send_cfg(&mut emu, &mut cfg_rpcs, c)).unwrap();
    run_tok(&mut emu, state_b, 1, 66);
    assert_eq!(cfg_rpcs, 3);
    let tap_b_1 = bytes_to_f32_vec(&emu.read_mem(tap_b_va, aux_dim * 4));
    assert_exact_f32_bits(&tap_b_1, &ref_b_taps[1], "session B step 1 aux tap after non-owner A drop");

    // 5. New session A2 takes ownership, runs, then drops (owner -> sends zero-cfg).
    //    B's next step re-installs cfg_b and captures fresh step 2 rows (NOT stale step 1 rows!).
    let s_a2 = tracker.alloc_session_id();
    let cfg_a2 = make_cfg(tap_a2_va);
    tracker.install(s_a2, &cfg_a2, |c| send_cfg(&mut emu, &mut cfg_rpcs, c)).unwrap();
    assert_eq!(cfg_rpcs, 4);
    run_tok(&mut emu, state_c, 1, 77);
    tracker.release_if_owner(s_a2, |c| send_cfg(&mut emu, &mut cfg_rpcs, c)).unwrap();
    assert_eq!(cfg_rpcs, 5, "dropping owner A2 must clear global tap before freeing its buffer");

    tracker.ensure_active(s_b, Some(&cfg_b), |c| send_cfg(&mut emu, &mut cfg_rpcs, c)).unwrap();
    assert_eq!(cfg_rpcs, 6, "session B must re-install its tap after owner A2 dropped");
    run_tok(&mut emu, state_b, 2, 88);
    let tap_b_2 = bytes_to_f32_vec(&emu.read_mem(tap_b_va, aux_dim * 4));
    assert_exact_f32_bits(&tap_b_2, &ref_b_taps[2], "session B step 2 aux tap after owner A2 drop");
}
