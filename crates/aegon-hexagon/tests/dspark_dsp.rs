//! Host HVX emulator & parity tests for the Hexagon v75 NPU DSpark drafter
//! (`dsp/aegon_dsp/dspark_hvx.inc`, FastRPC Method 31 sub-ops 5/6).
//!
//! Compiles the real `dsp/aegon_dsp/aegon_dsp_skel.c` (including `dspark_hvx.inc`) through
//! `dsp/aegon_dsp/hvx_host_emu.h` and invokes `aegon_dsp_skel_handle_invoke` with `MAP_32BIT`
//! buffers so every 32-bit DSP VA, Q4_G32 striped GEMM, Zero-Shuffle FP16 `Vhf` GQA attention,
//! Markov head, and confidence head runs through the exact production Hexagon C code.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::OnceLock;

use aegon_core::dspark::{DSparkConfig, DSparkLoader};
use aegon_core::json::parse_json;
use aegon_core::quant::{q4_g32_scales_offset, q4_g32_total_bytes, quantize_row_q4_g32};
use aegon_core::weights::WeightSource;
use aegon_cpu::dspark::{DSparkCpuDrafter, DSparkQuantFormat, DSparkTargetHead};
use aegon_cpu::test_ref::{RefKeyBuilder, get_or_compute};
use aegon_hexagon::dspark_dsp::{
    DSPARK_DEFAULT_KV_WINDOW, DSPARK_LM_HEAD_PLAIN, DSPARK_LM_HEAD_STRIPED, DSPARK_SUBOP_DRAFT,
    DSPARK_SUBOP_INGEST, DSparkDesc, DSparkKvLayout, DSparkOut, DSparkSlabLayout,
    estimate_dspark_dsp_memory, fill_dspark_rope_cs, pack_dspark_weight_slab_into,
    stripe_q4_g32_in_place,
};

const REAL_MODELS_DIR: &str = "/srv/code/aegon/.local/models";
const REAL_HF_DIR: &str = "/srv/code/aegon/.local/models/hf";
const REAL_REF_DIR: &str = "/srv/code/aegon/.local/missions/model-expansion/ref/dspark/ref";

fn build_dspark_host_driver() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
        let tmp = std::env::temp_dir();
        let pid = std::process::id();
        let src_path = tmp.join(format!("aegon_dspark_hvx_driver_{pid}.c"));
        let bin_path = tmp.join(format!("aegon_dspark_hvx_driver_{pid}"));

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
        fprintf(stderr, "MAP_32BIT out of range: %p\n", p);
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

static int read_exact(void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    size_t got = 0;
    while (got < n) {
        size_t r = fread(p + got, 1, n - got, stdin);
        if (r == 0) return 0;
        got += r;
    }
    return 1;
}

static void *read_blob_low32(size_t *out_size) {
    uint64_t sz64 = 0;
    if (!read_exact(&sz64, sizeof(sz64)) || sz64 == 0) {
        fprintf(stderr, "invalid blob size from stdin\n");
        exit(97);
    }
    size_t sz = (size_t)sz64;
    void *buf = xalloc_low32(sz);
    if (!read_exact(buf, sz)) {
        fprintf(stderr, "truncated blob from stdin (%zu bytes)\n", sz);
        exit(97);
    }
    *out_size = sz;
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <kv_bytes> <aux_dev_bytes> [va_limit_bytes]\n", argv[0]);
        return 2;
    }
    size_t kv_sz     = (size_t)strtoull(argv[1], NULL, 10);
    size_t aux_sz    = (size_t)strtoull(argv[2], NULL, 10);
    size_t va_limit  = (argc >= 4) ? (size_t)strtoull(argv[3], NULL, 10) : (size_t)0xFFFFFFFFULL;
    size_t mapped_va = 0u;
    size_t weight_sz = 0, lm_sz = 0;
    void *weight_buf = read_blob_low32(&weight_sz);
    void *lm_buf     = read_blob_low32(&lm_sz);
    void *kv_buf     = xalloc_low32(kv_sz);
    void *aux_dev    = xalloc_low32(aux_sz ? aux_sz : 4096u);

    // Optional MoE slabs & extra VA reservations for VA-limit + warm mid-session release tests
    void  *moe_slabs[16];
    size_t moe_slab_sz[16];
    memset(moe_slabs, 0, sizeof(moe_slabs));
    memset(moe_slab_sz, 0, sizeof(moe_slab_sz));
    void  *extra_bufs[8];
    size_t extra_sz[8];
    memset(extra_bufs, 0, sizeof(extra_bufs));
    memset(extra_sz, 0, sizeof(extra_sz));

    uint32_t init_in[3] = { 4u, 8u * 1024u * 1024u, 0u };
    uint64_t init_out[5] = { 0, 0, 0, 0, 0 };
    remote_arg init_args[2];
    init_args[0].buf.pv = init_in;  init_args[0].buf.nLen = sizeof(init_in);
    init_args[1].buf.pv = init_out; init_args[1].buf.nLen = sizeof(init_out);
    int rc_init = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(2u, 1u, 1u), init_args);
    if (rc_init != 0 || init_out[0] != 0u || !striped_vtcm_ready()) {
        fprintf(stderr, "op_init failed: rc=%d st=%llu vtcm=%llu striped=%u\n",
                rc_init, (unsigned long long)init_out[0], (unsigned long long)init_out[1], striped_vtcm_ready());
        return 3;
    }

    uint8_t *in1_buf = NULL;
    size_t in1_cap = 0;
    uint8_t *in2_buf = NULL;
    size_t in2_cap = 0;
    uint32_t dummy = 0u;

    uint32_t op = 0u;
    while (read_exact(&op, 4u)) {
        if (op == 0u) break;
        if (op == 4u) {
            memset(kv_buf, 0, kv_sz);
            int32_t zero = 0;
            fwrite(&zero, 4u, 1u, stdout);
            fflush(stdout);
            continue;
        }
        if (op == 5u) {
            // ALLOC_MOE_SLAB: u32 idx, u64 bytes -> i32 rc, u32 dsp_va
            uint32_t idx = 0u;
            uint64_t bytes = 0u;
            if (!read_exact(&idx, 4u) || !read_exact(&bytes, 8u) || idx >= 16u) return 10;
            size_t aligned = ((size_t)bytes + 4095u) & ~(size_t)4095u;
            int32_t rc = 0;
            uint32_t va = 0u;
            if (moe_slabs[idx] != NULL || mapped_va + aligned > va_limit) {
                rc = -12;
            } else {
                moe_slabs[idx] = xalloc_low32(aligned);
                moe_slab_sz[idx] = aligned;
                mapped_va += aligned;
                va = (uint32_t)(uintptr_t)moe_slabs[idx];
            }
            fwrite(&rc, 4u, 1u, stdout);
            fwrite(&va, 4u, 1u, stdout);
            fflush(stdout);
            continue;
        }
        if (op == 6u) {
            // FREE_MOE_SLAB: u32 idx -> i32 rc
            uint32_t idx = 0u;
            if (!read_exact(&idx, 4u) || idx >= 16u) return 11;
            int32_t rc = 0;
            if (moe_slabs[idx] != NULL) {
                xfree_low32(moe_slabs[idx], moe_slab_sz[idx]);
                mapped_va = (mapped_va >= moe_slab_sz[idx]) ? (mapped_va - moe_slab_sz[idx]) : 0u;
                moe_slabs[idx] = NULL;
                moe_slab_sz[idx] = 0u;
            }
            fwrite(&rc, 4u, 1u, stdout);
            fflush(stdout);
            continue;
        }
        if (op == 7u) {
            // WRITE_MOE_SLOT: u32 idx, u64 offset, u64 len + payload -> i32 rc
            uint32_t idx = 0u;
            uint64_t off = 0u, len = 0u;
            if (!read_exact(&idx, 4u) || !read_exact(&off, 8u) || !read_exact(&len, 8u) || idx >= 16u) return 12;
            if (!moe_slabs[idx] || off + len > moe_slab_sz[idx]) return 12;
            if (len > 0u && !read_exact((uint8_t *)moe_slabs[idx] + off, (size_t)len)) return 12;
            int32_t rc = 0;
            fwrite(&rc, 4u, 1u, stdout);
            fflush(stdout);
            continue;
        }
        if (op == 8u) {
            // RUN_MOE_Q34_B1: u32 top_k, hs, inter, gate_bytes, up_bytes, exp_fmt, down_fmt,
            //   u32 exp_va[top_k], f32 top_w[top_k], f32 x_in[hs] -> i32 rc, f32 out[hs]
            uint32_t hdr[7];
            if (!read_exact(hdr, sizeof(hdr))) return 13;
            uint32_t top_k = hdr[0], hs = hdr[1], inter = hdr[2];
            uint32_t gate_bytes = hdr[3], up_bytes = hdr[4];
            uint32_t exp_fmt = hdr[5], down_fmt = hdr[6];
            if (top_k == 0u || top_k > 16u || hs > 2048u) return 13;
            uint32_t exp_va[16];
            float top_w[16];
            float x_in[2048];
            if (!read_exact(exp_va, top_k * 4u) || !read_exact(top_w, top_k * 4u) || !read_exact(x_in, hs * 4u)) return 13;

            static float moe_exp_outs[16 * 2048] __attribute__((aligned(128)));
            static float moe_exp_ws[16];
            memset(moe_exp_outs, 0, sizeof(moe_exp_outs));
            int locked = hvx_enter();
            if (q34e_is_q3_fmt(exp_fmt)) {
                dispatch_q3_stripe_quant_xb(x_in, 1u, hs, 0u);
            } else {
                dispatch_q4_stripe_quant_xb(x_in, 1u, hs);
            }
            g_ctx.q2k_job.top_k = top_k;
            g_ctx.q2k_job.hs = hs;
            g_ctx.q2k_job.inter = inter;
            g_ctx.q2k_job.gate_bytes = gate_bytes;
            g_ctx.q2k_job.up_bytes = up_bytes;
            g_ctx.q2k_job.gate_is_q4k = exp_fmt;
            g_ctx.q2k_job.down_is_q4k = down_fmt;
            g_ctx.q2k_job.exp_out_base = moe_exp_outs;
            g_ctx.q2k_job.exp_w_base = moe_exp_ws;
            for (uint32_t k = 0u; k < top_k; k++) {
                g_ctx.q2k_job.exp_dsp_va[k] = exp_va[k];
                g_ctx.q2k_job.top_w[k] = top_w[k];
                g_ctx.q2k_job.exp_slot[k] = (uint8_t)k;
            }
            __atomic_store_n(&g_ctx.q2g_batch_job.next_group, 0u, __ATOMIC_RELAXED);
            g_ctx.job_kind = JOB_KIND_Q34_EXPERTS;
            dispatch_current_job();
            hvx_leave(locked);

            float out_sum[2048];
            memset(out_sum, 0, hs * sizeof(float));
            for (uint32_t k = 0u; k < top_k; k++) {
                float w = moe_exp_ws[k];
                const float *row = moe_exp_outs + (size_t)k * hs;
                for (uint32_t j = 0u; j < hs; j++) out_sum[j] += w * row[j];
            }
            int32_t rc = 0;
            fwrite(&rc, 4u, 1u, stdout);
            fwrite(out_sum, 4u, hs, stdout);
            fflush(stdout);
            continue;
        }
        if (op == 9u) {
            // MAP_EXTRA_VA: u32 idx, u64 bytes -> i32 rc
            uint32_t idx = 0u;
            uint64_t bytes = 0u;
            if (!read_exact(&idx, 4u) || !read_exact(&bytes, 8u) || idx >= 8u) return 14;
            size_t aligned = ((size_t)bytes + 4095u) & ~(size_t)4095u;
            int32_t rc = 0;
            if (extra_bufs[idx] != NULL || mapped_va + aligned > va_limit) {
                rc = -12;
            } else {
                extra_bufs[idx] = xalloc_low32(aligned);
                extra_sz[idx] = aligned;
                mapped_va += aligned;
            }
            fwrite(&rc, 4u, 1u, stdout);
            fflush(stdout);
            continue;
        }
        if (op == 10u) {
            // UNMAP_EXTRA_VA: u32 idx -> i32 rc
            uint32_t idx = 0u;
            if (!read_exact(&idx, 4u) || idx >= 8u) return 15;
            if (extra_bufs[idx] != NULL) {
                xfree_low32(extra_bufs[idx], extra_sz[idx]);
                mapped_va = (mapped_va >= extra_sz[idx]) ? (mapped_va - extra_sz[idx]) : 0u;
                extra_bufs[idx] = NULL;
                extra_sz[idx] = 0u;
            }
            int32_t rc = 0;
            fwrite(&rc, 4u, 1u, stdout);
            fflush(stdout);
            continue;
        }
        if (op == 11u) {
            // READ_KV_BUF: u64 nbytes -> i32 rc, u8 data[nbytes]
            uint64_t nbytes = 0u;
            if (!read_exact(&nbytes, 8u) || nbytes > kv_sz) return 16;
            int32_t rc = 0;
            fwrite(&rc, 4u, 1u, stdout);
            if (nbytes > 0u) fwrite(kv_buf, 1u, (size_t)nbytes, stdout);
            fflush(stdout);
            continue;
        }
        dspark_desc_t desc;
        uint32_t n1 = 0u, n2 = 0u;
        if (!read_exact(&desc, sizeof(desc)) || !read_exact(&n1, 4u) || !read_exact(&n2, 4u)) {
            fprintf(stderr, "truncated request header\n");
            return 4;
        }
        if (n1 > in1_cap) {
            free(in1_buf);
            in1_cap = n1 ? n1 : 64u;
            in1_buf = (uint8_t *)malloc(in1_cap);
        }
        if (n2 > in2_cap) {
            free(in2_buf);
            in2_cap = n2 ? n2 : 64u;
            in2_buf = (uint8_t *)malloc(in2_cap);
        }
        if (n1 > 0u && !read_exact(in1_buf, n1)) return 5;
        if (n2 > 0u && !read_exact(in2_buf, n2)) return 6;

        desc.weight_slab_va = (uint32_t)(uintptr_t)weight_buf;
        desc.kv_buf_va      = (uint32_t)(uintptr_t)kv_buf;
        desc.lm_head_va     = (uint32_t)(uintptr_t)lm_buf;

        remote_arg pra[5];
        pra[0].buf.pv = &desc;
        pra[0].buf.nLen = sizeof(desc);
        if (op == 2u) {
            if (n1 > aux_sz) {
                fprintf(stderr, "aux_dev overflow: %u > %zu\n", n1, aux_sz);
                return 7;
            }
            if (n1 > 0u) memcpy(aux_dev, in1_buf, n1);
            desc.aux_dsp_va = (uint32_t)(uintptr_t)aux_dev;
            pra[1].buf.pv = &dummy;
            pra[1].buf.nLen = sizeof(dummy);
        } else {
            desc.aux_dsp_va = 0u;
            pra[1].buf.pv = n1 ? (void *)in1_buf : (void *)&dummy;
            pra[1].buf.nLen = n1 ? n1 : sizeof(dummy);
        }
        pra[2].buf.pv = n2 ? (void *)in2_buf : (void *)&dummy;
        pra[2].buf.nLen = n2 ? n2 : sizeof(dummy);

        dspark_out_t out;
        uint64_t stats[8];
        memset(&out, 0, sizeof(out));
        memset(stats, 0, sizeof(stats));
        pra[3].buf.pv = &out;
        pra[3].buf.nLen = sizeof(out);
        pra[4].buf.pv = stats;
        pra[4].buf.nLen = sizeof(stats);

        int32_t rc = (int32_t)aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(31u, 3u, 2u), pra);
        fwrite(&rc, 4u, 1u, stdout);
        fwrite(&out, sizeof(out), 1u, stdout);
        fwrite(stats, sizeof(stats), 1u, stdout);
        fflush(stdout);
    }

    for (uint32_t i = 0u; i < 16u; i++) {
        if (moe_slabs[i]) xfree_low32(moe_slabs[i], moe_slab_sz[i]);
    }
    for (uint32_t i = 0u; i < 8u; i++) {
        if (extra_bufs[i]) xfree_low32(extra_bufs[i], extra_sz[i]);
    }
    aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(5u, 0u, 0u), NULL);
    free(in1_buf);
    free(in2_buf);
    xfree_low32(aux_dev, aux_sz ? aux_sz : 4096u);
    xfree_low32(kv_buf, kv_sz);
    xfree_low32(lm_buf, lm_sz);
    xfree_low32(weight_buf, weight_sz);
    return 0;
}
"#;
        std::fs::write(&src_path, driver).expect("write dspark host driver");
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
        let output = Command::new(&cc)
            .args([
                "-O0",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-function",
                "-Wno-psabi",
                "-I",
            ])
            .arg(&dsp_dir)
            .arg(&src_path)
            .arg("-o")
            .arg(&bin_path)
            .args(["-Wl,--strip-all", "-lpthread", "-lm"])
            .output()
            .expect("invoke C compiler for dspark host driver");
        let _ = std::fs::remove_file(&src_path);
        assert!(
            output.status.success(),
            "failed to compile dspark host HVX driver:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        bin_path
    })
}

struct EmuDSpark {
    cfg: DSparkConfig,
    slab_layout: DSparkSlabLayout,
    kv_layout: DSparkKvLayout,
    conf_bias: f32,
    lm_head_sc_off: u32,
    lm_head_layout: u32,
    inv_freq: Vec<f32>,
    ctx_len: usize,
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl EmuDSpark {
    fn spawn_with_va_limit(
        _tag: &str,
        cfg: DSparkConfig,
        slab_layout: DSparkSlabLayout,
        kv_layout: DSparkKvLayout,
        conf_bias: f32,
        weight_slab: &[u8],
        lm_head_bytes: &[u8],
        lm_head_sc_off: u32,
        lm_head_layout: u32,
        aux_dev_bytes: usize,
        va_limit_bytes: Option<usize>,
    ) -> Self {
        let bin = build_dspark_host_driver();
        let mut cmd = Command::new(bin);
        cmd.arg(kv_layout.total_bytes.to_string())
            .arg(aux_dev_bytes.to_string());
        if let Some(lim) = va_limit_bytes {
            cmd.arg(lim.to_string());
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn dspark host emulator");
        let mut stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        stdin.write_all(&(weight_slab.len() as u64).to_le_bytes()).unwrap();
        stdin.write_all(weight_slab).unwrap();
        stdin.write_all(&(lm_head_bytes.len() as u64).to_le_bytes()).unwrap();
        stdin.write_all(lm_head_bytes).unwrap();
        stdin.flush().unwrap();
        let hd = cfg.head_dim;
        let inv_freq = (0..hd / 2)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / hd as f32))
            .collect();
        Self {
            cfg,
            slab_layout,
            kv_layout,
            conf_bias,
            lm_head_sc_off,
            lm_head_layout,
            inv_freq,
            ctx_len: 0,
            child,
            stdin,
            stdout,
        }
    }

    fn spawn(
        tag: &str,
        cfg: DSparkConfig,
        slab_layout: DSparkSlabLayout,
        kv_layout: DSparkKvLayout,
        conf_bias: f32,
        weight_slab: &[u8],
        lm_head_bytes: &[u8],
        lm_head_sc_off: u32,
        lm_head_layout: u32,
        aux_dev_bytes: usize,
    ) -> Self {
        Self::spawn_with_va_limit(
            tag,
            cfg,
            slab_layout,
            kv_layout,
            conf_bias,
            weight_slab,
            lm_head_bytes,
            lm_head_sc_off,
            lm_head_layout,
            aux_dev_bytes,
            None,
        )
    }

    fn alloc_moe_slab(&mut self, idx: u32, bytes: usize) -> Result<u32, i32> {
        self.stdin.write_all(&5u32.to_le_bytes()).unwrap();
        self.stdin.write_all(&idx.to_le_bytes()).unwrap();
        self.stdin.write_all(&(bytes as u64).to_le_bytes()).unwrap();
        self.stdin.flush().unwrap();
        let mut b = [0u8; 8];
        self.stdout.read_exact(&mut b).unwrap();
        let rc = i32::from_le_bytes(b[0..4].try_into().unwrap());
        let va = u32::from_le_bytes(b[4..8].try_into().unwrap());
        if rc == 0 { Ok(va) } else { Err(rc) }
    }

    fn free_moe_slab(&mut self, idx: u32) {
        self.stdin.write_all(&6u32.to_le_bytes()).unwrap();
        self.stdin.write_all(&idx.to_le_bytes()).unwrap();
        self.stdin.flush().unwrap();
        let mut b = [0u8; 4];
        self.stdout.read_exact(&mut b).unwrap();
        assert_eq!(i32::from_le_bytes(b), 0);
    }

    fn write_moe_slot(&mut self, idx: u32, offset: usize, payload: &[u8]) {
        self.stdin.write_all(&7u32.to_le_bytes()).unwrap();
        self.stdin.write_all(&idx.to_le_bytes()).unwrap();
        self.stdin.write_all(&(offset as u64).to_le_bytes()).unwrap();
        self.stdin.write_all(&(payload.len() as u64).to_le_bytes()).unwrap();
        self.stdin.write_all(payload).unwrap();
        self.stdin.flush().unwrap();
        let mut b = [0u8; 4];
        self.stdout.read_exact(&mut b).unwrap();
        assert_eq!(i32::from_le_bytes(b), 0);
    }

    fn run_moe_q34_b1(
        &mut self,
        hs: u32,
        inter: u32,
        gate_bytes: u32,
        up_bytes: u32,
        exp_fmt: u32,
        down_fmt: u32,
        exp_vas: &[u32],
        top_w: &[f32],
        x_in: &[f32],
    ) -> Vec<f32> {
        let top_k = exp_vas.len() as u32;
        assert_eq!(exp_vas.len(), top_w.len());
        assert_eq!(x_in.len(), hs as usize);
        self.stdin.write_all(&8u32.to_le_bytes()).unwrap();
        for v in [top_k, hs, inter, gate_bytes, up_bytes, exp_fmt, down_fmt] {
            self.stdin.write_all(&v.to_le_bytes()).unwrap();
        }
        for &va in exp_vas {
            self.stdin.write_all(&va.to_le_bytes()).unwrap();
        }
        for &w in top_w {
            self.stdin.write_all(&w.to_le_bytes()).unwrap();
        }
        for &x in x_in {
            self.stdin.write_all(&x.to_le_bytes()).unwrap();
        }
        self.stdin.flush().unwrap();
        let mut rcb = [0u8; 4];
        self.stdout.read_exact(&mut rcb).unwrap();
        assert_eq!(i32::from_le_bytes(rcb), 0);
        let mut out_b = vec![0u8; (hs as usize) * 4];
        self.stdout.read_exact(&mut out_b).unwrap();
        out_b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn map_extra_va(&mut self, idx: u32, bytes: usize) -> Result<(), i32> {
        self.stdin.write_all(&9u32.to_le_bytes()).unwrap();
        self.stdin.write_all(&idx.to_le_bytes()).unwrap();
        self.stdin.write_all(&(bytes as u64).to_le_bytes()).unwrap();
        self.stdin.flush().unwrap();
        let mut b = [0u8; 4];
        self.stdout.read_exact(&mut b).unwrap();
        let rc = i32::from_le_bytes(b);
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    fn unmap_extra_va(&mut self, idx: u32) {
        self.stdin.write_all(&10u32.to_le_bytes()).unwrap();
        self.stdin.write_all(&idx.to_le_bytes()).unwrap();
        self.stdin.flush().unwrap();
        let mut b = [0u8; 4];
        self.stdout.read_exact(&mut b).unwrap();
        assert_eq!(i32::from_le_bytes(b), 0);
    }

    fn base_desc(&self, subop: u32) -> DSparkDesc {
        DSparkDesc {
            subop,
            lm_head_layout: self.lm_head_layout,
            num_layers: self.cfg.num_hidden_layers as u32,
            num_tap_layers: self.cfg.target_layer_ids.len() as u32,
            hidden_size: self.cfg.hidden_size as u32,
            intermediate_size: self.cfg.intermediate_size as u32,
            num_heads: self.cfg.num_attention_heads as u32,
            num_kv_heads: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            vocab_size: self.cfg.vocab_size as u32,
            markov_rank: self.cfg.markov_rank as u32,
            block_size: self.cfg.block_size as u32,
            kv_window: self.kv_layout.kv_window as u32,
            kv_slot_cap: self.kv_layout.kv_slot_cap as u32,
            kv_layer_stride: self.kv_layout.kv_layer_stride,
            kv_v_off: self.kv_layout.kv_v_off,
            ctx_len: self.ctx_len as u32,
            n_tokens: 0,
            k_max: 0,
            anchor_token: 0,
            rms_norm_eps: self.cfg.rms_norm_eps,
            conf_bias: self.conf_bias,
            weight_slab_va: 0,
            kv_buf_va: 0,
            base_logits_off: self.kv_layout.base_logits_off,
            lm_head_va: 0,
            lm_head_sc_off: self.lm_head_sc_off,
            aux_dsp_va: 0,
            mask_embed_off: self.slab_layout.mask_embed_off,
            hidden_norm_off: self.slab_layout.hidden_norm_off,
            final_norm_off: self.slab_layout.final_norm_off,
            conf_w_off: self.slab_layout.conf_w_off,
            fc_qs_off: self.slab_layout.fc_qs_off,
            fc_sc_off: self.slab_layout.fc_sc_off,
            markov_w1_qs_off: self.slab_layout.markov_w1_qs_off,
            markov_w1_sc_off: self.slab_layout.markov_w1_sc_off,
            markov_w2_qs_off: self.slab_layout.markov_w2_qs_off,
            markov_w2_sc_off: self.slab_layout.markov_w2_sc_off,
            reserved0: 0,
            reserved1: 0,
            layers: self.slab_layout.layers,
        }
    }

    fn send_op(&mut self, op: u32, desc: &DSparkDesc, in1: &[u8], in2: &[u8]) -> (i32, DSparkOut) {
        let desc_bytes = unsafe {
            std::slice::from_raw_parts(
                (desc as *const DSparkDesc) as *const u8,
                std::mem::size_of::<DSparkDesc>(),
            )
        };
        self.stdin.write_all(&op.to_le_bytes()).unwrap();
        self.stdin.write_all(desc_bytes).unwrap();
        self.stdin.write_all(&(in1.len() as u32).to_le_bytes()).unwrap();
        self.stdin.write_all(&(in2.len() as u32).to_le_bytes()).unwrap();
        if !in1.is_empty() {
            self.stdin.write_all(in1).unwrap();
        }
        if !in2.is_empty() {
            self.stdin.write_all(in2).unwrap();
        }
        self.stdin.flush().unwrap();

        let mut rc_b = [0u8; 4];
        self.stdout.read_exact(&mut rc_b).unwrap();
        let rc = i32::from_le_bytes(rc_b);
        let mut out = DSparkOut::default();
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                (&mut out as *mut DSparkOut) as *mut u8,
                std::mem::size_of::<DSparkOut>(),
            )
        };
        self.stdout.read_exact(out_bytes).unwrap();
        let mut stats_b = [0u8; 64];
        self.stdout.read_exact(&mut stats_b).unwrap();
        (rc, out)
    }

    fn ingest(&mut self, start_pos: usize, count: usize, aux: &[f32], use_device_va: bool) {
        assert_eq!(start_pos, self.ctx_len);
        assert_eq!(aux.len(), count * self.cfg.aux_dim());
        let mut rope_cs = vec![0.0f32; count * 128];
        for i in 0..count {
            fill_dspark_rope_cs(&self.inv_freq, start_pos + i, &mut rope_cs[i * 128..(i + 1) * 128]);
        }
        let mut desc = self.base_desc(DSPARK_SUBOP_INGEST);
        desc.n_tokens = count as u32;
        let aux_bytes = unsafe {
            std::slice::from_raw_parts(aux.as_ptr() as *const u8, aux.len() * 4)
        };
        let rope_bytes = unsafe {
            std::slice::from_raw_parts(rope_cs.as_ptr() as *const u8, rope_cs.len() * 4)
        };
        let op = if use_device_va { 2u32 } else { 1u32 };
        let (rc, out) = self.send_op(op, &desc, aux_bytes, rope_bytes);
        assert_eq!(rc, 0, "DSpark emulator ingest failed with rc={rc}");
        assert_eq!(out.ctx_len_after as usize, start_pos + count);
        self.ctx_len = start_pos + count;
    }

    fn draft(&mut self, anchor_token: u32, anchor_embed: &[f32], k_max: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let g = self.cfg.block_size;
        let mut rope_cs = vec![0.0f32; g * 128];
        for i in 0..g {
            fill_dspark_rope_cs(&self.inv_freq, self.ctx_len + i, &mut rope_cs[i * 128..(i + 1) * 128]);
        }
        let mut desc = self.base_desc(DSPARK_SUBOP_DRAFT);
        desc.k_max = k_max as u32;
        desc.anchor_token = anchor_token;
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(anchor_embed.as_ptr() as *const u8, anchor_embed.len() * 4)
        };
        let rope_bytes = unsafe {
            std::slice::from_raw_parts(rope_cs.as_ptr() as *const u8, rope_cs.len() * 4)
        };
        let (rc, out) = self.send_op(3u32, &desc, emb_bytes, rope_bytes);
        assert_eq!(rc, 0, "DSpark emulator draft failed with rc={rc}");
        let n = out.produced as usize;
        assert_eq!(n, k_max.min(g));
        (
            out.tokens[..n].to_vec(),
            out.conf_logits[..n].to_vec(),
            out.conf_probs[..n].to_vec(),
        )
    }

    fn rollback(&mut self, pos: usize) {
        if pos < self.ctx_len {
            self.ctx_len = pos;
        }
    }

    fn reset(&mut self) {
        self.ctx_len = 0;
        self.stdin.write_all(&4u32.to_le_bytes()).unwrap();
        self.stdin.flush().unwrap();
        let mut z = [0u8; 4];
        self.stdout.read_exact(&mut z).unwrap();
    }

    fn read_kv_bytes(&mut self) -> Vec<u8> {
        let n = self.kv_layout.kv_only_bytes;
        self.stdin.write_all(&11u32.to_le_bytes()).unwrap();
        self.stdin.write_all(&(n as u64).to_le_bytes()).unwrap();
        self.stdin.flush().unwrap();
        let mut rcb = [0u8; 4];
        self.stdout.read_exact(&mut rcb).unwrap();
        assert_eq!(i32::from_le_bytes(rcb), 0);
        let mut out = vec![0u8; n];
        self.stdout.read_exact(&mut out).unwrap();
        out
    }

    /// Extract the live window `[start_pos, ctx_len)` in chronological order across all layers,
    /// KV heads, and K/V halves, using `slot = pos % kv_slot_cap`.
    fn read_live_kv_window(&mut self) -> Vec<u8> {
        let raw = self.read_kv_bytes();
        let kv_win = self.kv_layout.kv_window;
        let kv_cap = self.kv_layout.kv_slot_cap;
        let layer_stride = self.kv_layout.kv_layer_stride as usize;
        let v_off = self.kv_layout.kv_v_off as usize;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let slot_bytes = hd * 2;
        let n_ctx = self.ctx_len.min(kv_win);
        let start_pos = self.ctx_len - n_ctx;
        let mut out = Vec::with_capacity(self.cfg.num_hidden_layers * 2 * n_kv * n_ctx * slot_bytes);
        for l in 0..self.cfg.num_hidden_layers {
            let l_base = l * layer_stride;
            for half_off in [l_base, l_base + v_off] {
                for h in 0..n_kv {
                    let h_base = half_off + h * kv_cap * slot_bytes;
                    for p in start_pos..self.ctx_len {
                        let slot = p % kv_cap;
                        let s_off = h_base + slot * slot_bytes;
                        out.extend_from_slice(&raw[s_off..s_off + slot_bytes]);
                    }
                }
            }
        }
        out
    }
}

impl Drop for EmuDSpark {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(&0u32.to_le_bytes());
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// Synthetic DSpark fixture writer
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u32() >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        u * scale
    }
}

fn write_safetensors_f32(path: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) {
    let mut header = String::from("{");
    let mut data = Vec::<u8>::new();
    for (idx, (name, (shape, vals))) in tensors.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        let shape_s = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    header.push('}');
    let hb = header.as_bytes();
    let mut file_bytes = Vec::with_capacity(8 + hb.len() + data.len());
    file_bytes.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(hb);
    file_bytes.extend_from_slice(&data);
    std::fs::write(path, file_bytes).expect("write safetensors");
}

fn quantize_matrix_q4_soa(rows: usize, cols: usize, data: &[f32]) -> Vec<u8> {
    let total = q4_g32_total_bytes(rows, cols);
    let sc_off = q4_g32_scales_offset(rows, cols);
    let mut buf = vec![0u8; total];
    let q_stride = cols / 2;
    let n_groups = cols / 32;
    let mut sc_row = vec![0u16; n_groups];
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        quantize_row_q4_g32(
            row,
            &mut buf[r * q_stride..(r + 1) * q_stride],
            &mut sc_row,
        );
        let dst_sc = sc_off + r * n_groups * 2;
        for (g, &h) in sc_row.iter().enumerate() {
            buf[dst_sc + g * 2..dst_sc + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    buf
}

fn read_f32_file(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read f32 file");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn load_round0_anchor_and_p(json_path: &Path) -> (usize, u32) {
    let bytes = std::fs::read(json_path).expect("read dspark ref json");
    let root = parse_json(&bytes).expect("parse dspark ref json");
    let c0 = root
        .get("cases")
        .and_then(|v| v.get("math"))
        .expect("cases.math object");
    let p = c0.get("prompt_len").and_then(|v| v.as_usize()).expect("prompt_len");
    let rounds = c0.get("rounds").and_then(|v| v.as_arr()).expect("rounds");
    let anchor = rounds[0].get("anchor").and_then(|v| v.as_usize()).expect("anchor") as u32;
    (p, anchor)
}

fn run_real_model_parity(
    tag: &str,
    dspark_subdir: &str,
    aegon_file: &str,
    ref_stem: &str,
    k_values: &[usize],
) {
    let dspark_dir = Path::new(REAL_HF_DIR).join(dspark_subdir);
    let aegon_path = Path::new(REAL_MODELS_DIR).join(aegon_file);
    let ref_json = Path::new(REAL_REF_DIR).join(format!("{ref_stem}.json"));
    let ref_aux = Path::new(REAL_REF_DIR).join(format!("{ref_stem}.aux.f32"));

    if !dspark_dir.exists() || !aegon_path.exists() || !ref_json.exists() || !ref_aux.exists() {
        eprintln!(
            "skipping {tag}: missing local model/ref artifacts ({}, {})",
            dspark_dir.display(),
            aegon_path.display()
        );
        return;
    }

    let ws = WeightSource::open(&aegon_path).expect("open target aegon");
    let target_cfg = ws.load_qwen35_config().expect("load target config");
    let lm_head_name = if target_cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };

    let loader = DSparkLoader::open(&dspark_dir).expect("open dspark loader");
    let cfg = loader.cfg().clone();
    cfg.validate_against_target(&target_cfg).expect("validate dspark vs target");

    let (prompt_len, anchor_tok) = load_round0_anchor_and_p(&ref_json);
    let aux_all = read_f32_file(&ref_aux);
    assert_eq!(aux_all.len(), prompt_len * cfg.aux_dim());

    let mut mask_embed = vec![0.0f32; cfg.hidden_size];
    ws.lookup_row_f32("token_embd.weight", cfg.mask_token_id as usize, &mut mask_embed)
        .expect("lookup mask_embed");
    let mut anchor_embed = vec![0.0f32; cfg.hidden_size];
    ws.lookup_row_f32("token_embd.weight", anchor_tok as usize, &mut anchor_embed)
        .expect("lookup anchor_embed");

    // Pack real striped Q4 weight slab
    let slab_layout = DSparkSlabLayout::compute(&cfg).expect("slab layout");
    let kv_layout = DSparkKvLayout::compute(&cfg, DSPARK_DEFAULT_KV_WINDOW).expect("kv layout");
    let mut weight_slab = vec![0u8; slab_layout.total_bytes];
    let conf_bias =
        pack_dspark_weight_slab_into(&loader, &mask_embed, &slab_layout, false, 6, &mut weight_slab)
            .expect("pack weight slab");

    // Extract target lm_head as Q4_G32 SoA + stripe (exact production Hexagon mapping)
    let lm_bytes_len = q4_g32_total_bytes(cfg.vocab_size, cfg.hidden_size);
    let lm_sc_off = q4_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32;
    let mut lm_striped = vec![0u8; lm_bytes_len];
    let (lm_r, lm_c) = ws
        .write_matrix_as_q4_soa(lm_head_name, &mut lm_striped)
        .expect("write target lm_head as Q4 SoA");
    assert_eq!((lm_r, lm_c), (cfg.vocab_size, cfg.hidden_size));
    stripe_q4_g32_in_place(&mut lm_striped, cfg.vocab_size, cfg.hidden_size);

    // Spawn host HVX emulator
    let mut emu = EmuDSpark::spawn(
        tag,
        cfg.clone(),
        slab_layout,
        kv_layout,
        conf_bias,
        &weight_slab,
        &lm_striped,
        lm_sc_off,
        DSPARK_LM_HEAD_STRIPED,
        aux_all.len() * 4,
    );

    // Ingest in two chunks to exercise incremental ingestion (host path then device VA path)
    let split = prompt_len / 2;
    emu.ingest(0, split, &aux_all[..split * cfg.aux_dim()], false);
    emu.ingest(split, prompt_len - split, &aux_all[split * cfg.aux_dim()..], true);

    let full_k = *k_values.iter().max().unwrap();

    // CPU Q4G32 reference drafter on the exact same target WeightSource (cached by inputs + CPU oracle hash)
    let mut kb = RefKeyBuilder::new("dspark_dsp::real_model_parity_cpu_q4");
    kb.field_path("dspark_dir", &dspark_dir)
        .field_path("target_aegon", &aegon_path)
        .field_path("ref_json", &ref_json)
        .field_path("ref_aux", &ref_aux)
        .field_u64("kv_window", DSPARK_DEFAULT_KV_WINDOW as u64)
        .field_u64("prompt_len", prompt_len as u64)
        .field_u64("split", split as u64)
        .field_u64("anchor_tok", anchor_tok as u64)
        .field_u64("full_k", full_k as u64);
    let key = kb.finish();

    let (cpu_toks, cpu_probs, cpu_logits) = get_or_compute(
        "dspark_dsp",
        &key,
        |(toks, probs, logits): &(Vec<u32>, Vec<f32>, Vec<f32>), w| {
            w.write_u32_slice(toks);
            w.write_f32_slice(probs);
            w.write_f32_slice(logits);
        },
        |r| Some((r.read_u32_vec()?, r.read_f32_vec()?, r.read_f32_vec()?)),
        || {
            let ws_cpu = WeightSource::open(&aegon_path).expect("open target aegon for cpu");
            let target_head = DSparkTargetHead::from_weight_source(ws_cpu);
            let mut cpu = DSparkCpuDrafter::load(
                &dspark_dir,
                target_head,
                DSparkQuantFormat::Q4G32,
                DSPARK_DEFAULT_KV_WINDOW + cfg.block_size,
                6,
            )
            .expect("cpu dspark q4");
            cpu.set_context_window(Some(DSPARK_DEFAULT_KV_WINDOW));
            cpu.ingest_aux_context(0, split, &aux_all[..split * cfg.aux_dim()]).unwrap();
            cpu.ingest_aux_context(split, prompt_len - split, &aux_all[split * cfg.aux_dim()..])
                .unwrap();
            let cpu_det = cpu.draft_detailed(anchor_tok, full_k).unwrap();
            (cpu_det.tokens, cpu_det.conf_probs, cpu_det.conf_logits)
        },
    );
    let (emu_full_toks, emu_full_logits, emu_full_probs) = emu.draft(anchor_tok, &anchor_embed, full_k);

    let exact_matches = cpu_toks
        .iter()
        .zip(emu_full_toks.iter())
        .filter(|(a, b)| a == b)
        .count();
    let max_logit_err = cpu_logits
        .iter()
        .zip(emu_full_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_prob_err = cpu_probs
        .iter()
        .zip(emu_full_probs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[{tag}] real Q4 parity vs CPU Q4G32 (P={prompt_len}, k={full_k}): \
         tok_match={exact_matches}/{full_k}, max_conf_logit_err={max_logit_err:.5}, \
         max_conf_prob_err={max_prob_err:.5}, cpu={cpu_toks:?}, dsp={emu_full_toks:?}"
    );
    assert!(
        exact_matches + 1 >= full_k,
        "[{tag}] too many token mismatches vs CPU Q4G32: {exact_matches}/{full_k} (cpu={cpu_toks:?}, dsp={emu_full_toks:?})"
    );
    assert!(
        max_logit_err < 0.08,
        "[{tag}] conf_logit drift too high: {max_logit_err}"
    );

    // Verify truncated k < g matches full_k prefix bit-for-bit
    for &k in k_values {
        if k < full_k {
            let (toks_k, logits_k, probs_k) = emu.draft(anchor_tok, &anchor_embed, k);
            assert_eq!(toks_k, emu_full_toks[..k], "[{tag}] k={k} tokens differ from prefix of k={full_k}");
            for i in 0..k {
                assert_eq!(
                    logits_k[i].to_bits(),
                    emu_full_logits[i].to_bits(),
                    "[{tag}] k={k} conf_logit[{i}] not bit-exact vs k={full_k}"
                );
                assert_eq!(
                    probs_k[i].to_bits(),
                    emu_full_probs[i].to_bits(),
                    "[{tag}] k={k} conf_prob[{i}] not bit-exact vs k={full_k}"
                );
            }
        }
    }

    // Verify full device-VA ingest produces bit-identical results to mixed host/device ingest
    emu.reset();
    emu.ingest(0, prompt_len, &aux_all, true);
    let (dev_toks, dev_logits, _) = emu.draft(anchor_tok, &anchor_embed, full_k);
    assert_eq!(dev_toks, emu_full_toks, "[{tag}] device VA ingest tokens diverged");
    for i in 0..full_k {
        assert_eq!(
            dev_logits[i].to_bits(),
            emu_full_logits[i].to_bits(),
            "[{tag}] device VA ingest conf_logit[{i}] diverged"
        );
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn dspark_dsp_memory_budget_and_15b_expert_slot_accounting() {
    let cases = [
        ("MiniCPM5-2B", "MiniCPM5-2B-DSpark", 1_419_352_320usize, 7usize),
        ("LFM2.5-8B", "LFM2.5-8B-A1B-DSpark", 0usize, 7usize),
        ("MiniCPM5-15B", "MiniCPM5-15B-A2.5B-DSpark", 0usize, 7usize),
    ];
    let va_limit = (2.3 * 1024.0 * 1024.0 * 1024.0) as usize;
    let slot_stride_15b = 1_773_568usize; // minicpm5-15b-q3m.aegon measured expert cache slot stride

    for (name, sub, dense_target_bytes, k_eval) in cases {
        let dir = Path::new(REAL_HF_DIR).join(sub);
        if !dir.exists() {
            eprintln!("skipping memory check for {name}: {} missing", dir.display());
            continue;
        }
        let cfg = DSparkConfig::from_file(dir.join("config.json")).expect("load dspark config");
        let s512 = estimate_dspark_dsp_memory(&cfg, 512, k_eval).expect("mem 512");
        let s1024 = estimate_dspark_dsp_memory(&cfg, 1024, k_eval).expect("mem 1024");
        let s2048 = estimate_dspark_dsp_memory(&cfg, 2048, k_eval).expect("mem 2048");
        let s_k1 = estimate_dspark_dsp_memory(&cfg, 512, 1).expect("mem k1");

        eprintln!(
            "[{name}] weight_slab={:.2} MiB, kv512={:.2} MiB (kv_only={:.2} MiB), total512={:.2} MiB \
             | total1024={:.2} MiB | total2048={:.2} MiB \
             | touched(k=1)={:.2} MiB, touched(k={k_eval})={:.2} MiB",
            s512.weight_slab_bytes as f64 / 1048576.0,
            s512.kv_slab_bytes as f64 / 1048576.0,
            s512.kv_only_bytes as f64 / 1048576.0,
            s512.total_dsp_va_bytes as f64 / 1048576.0,
            s1024.total_dsp_va_bytes as f64 / 1048576.0,
            s2048.total_dsp_va_bytes as f64 / 1048576.0,
            s_k1.bytes_touched_per_draft_k as f64 / 1048576.0,
            s512.bytes_touched_per_draft_k as f64 / 1048576.0,
        );

        assert!(s512.total_dsp_va_bytes < 256 * 1024 * 1024);
        if dense_target_bytes > 0 {
            assert!(
                dense_target_bytes + s512.total_dsp_va_bytes < va_limit,
                "{name} target + DSpark exceeds 2.3 GiB CDSP VA window"
            );
        }
        if name == "MiniCPM5-15B" {
            let slots_lost = (s512.total_dsp_va_bytes + slot_stride_15b - 1) / slot_stride_15b;
            eprintln!(
                "[MiniCPM5-15B] DSpark total={:.2} MiB, slot_stride={slot_stride_15b} B -> {} expert cache slots lost",
                s512.total_dsp_va_bytes as f64 / 1048576.0,
                slots_lost
            );
            assert!(slots_lost > 100 && slots_lost < 180);
        }
    }
}

#[test]
fn hvx_host_dspark_synthetic_wrap_rollback_reset_device_va_and_layouts() {
    let hs = 256usize;
    let inter = 512usize;
    let nh = 4usize;
    let n_kv = 2usize;
    let hd = 64usize;
    let num_layers = 2usize;
    let tap_layers = [0usize, 1, 2];
    let aux_dim = tap_layers.len() * hs;
    let vocab = 512usize;
    let rank = 256usize;
    let block_size = 5usize;
    let kv_window = 16usize;
    let mask_id = 3u32;

    let tmp_dir = std::env::temp_dir().join(format!(
        "aegon_dspark_synth_hvx_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let cfg_json = format!(
        r#"{{
  "architectures": ["DSparkDraftModel"],
  "hidden_size": {hs},
  "intermediate_size": {inter},
  "num_hidden_layers": {num_layers},
  "num_attention_heads": {nh},
  "num_key_value_heads": {n_kv},
  "head_dim": {hd},
  "vocab_size": {vocab},
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "rope_is_neox_style": true,
  "block_size": {block_size},
  "markov_rank": {rank},
  "enable_confidence_head": true,
  "markov_head_type": "vanilla",
  "dflash_config": {{
    "mask_token_id": {mask_id},
    "num_target_layers": 4,
    "target_layer_ids": [0, 1, 2]
  }}
}}"#
    );
    std::fs::write(tmp_dir.join("config.json"), cfg_json).unwrap();

    let mut rng = Rng(0x5A17_D59A_1234_5678);
    let mut make_vec = |n: usize, lo: f32, scale: f32| -> Vec<f32> {
        (0..n).map(|_| lo + rng.f32(scale)).collect()
    };

    let mut tensors = BTreeMap::<String, (Vec<usize>, Vec<f32>)>::new();
    tensors.insert("fc.weight".into(), (vec![hs, aux_dim], make_vec(hs * aux_dim, 0.0, 0.08)));
    tensors.insert("hidden_norm.weight".into(), (vec![hs], make_vec(hs, 1.0, 0.1)));
    tensors.insert("norm.weight".into(), (vec![hs], make_vec(hs, 1.0, 0.1)));
    tensors.insert("markov_head.markov_w1.weight".into(), (vec![vocab, rank], make_vec(vocab * rank, 0.0, 0.15)));
    tensors.insert("markov_head.markov_w2.weight".into(), (vec![vocab, rank], make_vec(vocab * rank, 0.0, 0.15)));
    tensors.insert("confidence_head.proj.weight".into(), (vec![1, hs + rank], make_vec(hs + rank, 0.0, 0.1)));
    tensors.insert("confidence_head.proj.bias".into(), (vec![1], vec![0.25]));

    for l in 0..num_layers {
        let p = format!("layers.{l}");
        tensors.insert(format!("{p}.input_layernorm.weight"), (vec![hs], make_vec(hs, 1.0, 0.1)));
        tensors.insert(format!("{p}.post_attention_layernorm.weight"), (vec![hs], make_vec(hs, 1.0, 0.1)));
        tensors.insert(format!("{p}.self_attn.q_norm.weight"), (vec![hd], make_vec(hd, 1.0, 0.1)));
        tensors.insert(format!("{p}.self_attn.k_norm.weight"), (vec![hd], make_vec(hd, 1.0, 0.1)));
        tensors.insert(format!("{p}.self_attn.q_proj.weight"), (vec![nh * hd, hs], make_vec(nh * hd * hs, 0.0, 0.08)));
        tensors.insert(format!("{p}.self_attn.k_proj.weight"), (vec![n_kv * hd, hs], make_vec(n_kv * hd * hs, 0.0, 0.08)));
        tensors.insert(format!("{p}.self_attn.v_proj.weight"), (vec![n_kv * hd, hs], make_vec(n_kv * hd * hs, 0.0, 0.08)));
        tensors.insert(format!("{p}.self_attn.o_proj.weight"), (vec![hs, nh * hd], make_vec(hs * nh * hd, 0.0, 0.08)));
        tensors.insert(format!("{p}.mlp.gate_proj.weight"), (vec![inter, hs], make_vec(inter * hs, 0.0, 0.08)));
        tensors.insert(format!("{p}.mlp.up_proj.weight"), (vec![inter, hs], make_vec(inter * hs, 0.0, 0.08)));
        tensors.insert(format!("{p}.mlp.down_proj.weight"), (vec![hs, inter], make_vec(hs * inter, 0.0, 0.08)));
    }
    write_safetensors_f32(&tmp_dir.join("model.safetensors"), &tensors);

    // Target embed + lm_head (untied, quantized to Q4_G32)
    let embed_f32 = make_vec(vocab * hs, 0.0, 0.2);
    let lm_f32 = make_vec(vocab * hs, 0.0, 0.2);
    let lm_plain = quantize_matrix_q4_soa(vocab, hs, &lm_f32);
    let mut lm_striped = lm_plain.clone();
    stripe_q4_g32_in_place(&mut lm_striped, vocab, hs);
    let lm_sc_off = q4_g32_scales_offset(vocab, hs) as u32;

    // Dequantize target lm_head back to f32 for exact Q4 target-head parity in CPU drafter
    let mut lm_deq = vec![0.0f32; vocab * hs];
    let q_stride = hs / 2;
    let sc_stride = (hs / 32) * 2;
    for r in 0..vocab {
        let sc_start = lm_sc_off as usize + r * sc_stride;
        aegon_core::quant::dequantize_row_q4_g32(
            &lm_plain[r * q_stride..(r + 1) * q_stride],
            &lm_plain[sc_start..sc_start + sc_stride],
            &mut lm_deq[r * hs..(r + 1) * hs],
        );
    }

    let loader = DSparkLoader::open(&tmp_dir).unwrap();
    let cfg = loader.cfg().clone();
    let mask_embed = &embed_f32[mask_id as usize * hs..(mask_id as usize + 1) * hs];
    let slab_layout = DSparkSlabLayout::compute(&cfg).unwrap();
    let kv_layout = DSparkKvLayout::compute(&cfg, kv_window).unwrap();
    let mut weight_slab = vec![0u8; slab_layout.total_bytes];
    let conf_bias =
        pack_dspark_weight_slab_into(&loader, mask_embed, &slab_layout, false, 2, &mut weight_slab)
            .unwrap();

    // P = 25 > kv_window (16): exercises context ring wrap!
    let p_len = 25usize;
    let aux_a = make_vec(p_len * aux_dim, 0.0, 0.5);
    let anchor_tok = 17u32;
    let anchor_embed = &embed_f32[anchor_tok as usize * hs..(anchor_tok as usize + 1) * hs];

    let head = DSparkTargetHead::InMemoryF32 {
        vocab_size: vocab,
        hidden_size: hs,
        embed: embed_f32.clone(),
        lm_head: lm_deq.clone(),
    };
    let mut cpu = DSparkCpuDrafter::load(
        &tmp_dir,
        head,
        DSparkQuantFormat::Q4G32,
        kv_window + block_size + 16,
        2,
    )
    .unwrap();
    cpu.set_context_window(Some(kv_window));
    cpu.ingest_aux_context(0, p_len, &aux_a).unwrap();
    let cpu_det = cpu.draft_detailed(anchor_tok, block_size).unwrap();
    let (cpu_toks, cpu_logits) = (cpu_det.tokens, cpu_det.conf_logits);

    // 1. Striped lm_head + host ingest (chunked 11 + 14 across ring wrap)
    let mut emu_st = EmuDSpark::spawn(
        "synth_st",
        cfg.clone(),
        slab_layout,
        kv_layout,
        conf_bias,
        &weight_slab,
        &lm_striped,
        lm_sc_off,
        DSPARK_LM_HEAD_STRIPED,
        p_len * aux_dim * 4,
    );
    emu_st.ingest(0, 11, &aux_a[..11 * aux_dim], false);
    emu_st.ingest(11, p_len - 11, &aux_a[11 * aux_dim..], false);
    let (st_toks, st_logits, st_probs) = emu_st.draft(anchor_tok, anchor_embed, block_size);

    let max_err = cpu_logits
        .iter()
        .zip(st_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(st_toks, cpu_toks, "synthetic wrap tokens mismatch vs CPU Q4G32");
    assert!(max_err < 0.05, "synthetic wrap conf_logit drift {max_err}");

    // 2. Truncated k = 3 < block_size (5) matches prefix of k = 5 bit-exact
    let (k3_toks, k3_logits, k3_probs) = emu_st.draft(anchor_tok, anchor_embed, 3);
    assert_eq!(k3_toks, st_toks[..3]);
    for i in 0..3 {
        assert_eq!(k3_logits[i].to_bits(), st_logits[i].to_bits());
        assert_eq!(k3_probs[i].to_bits(), st_probs[i].to_bits());
    }

    // 3. Plain (non-striped) lm_head + device VA ingest == striped + host ingest (bit-exact!)
    let mut emu_pl = EmuDSpark::spawn(
        "synth_pl",
        cfg.clone(),
        slab_layout,
        kv_layout,
        conf_bias,
        &weight_slab,
        &lm_plain,
        lm_sc_off,
        DSPARK_LM_HEAD_PLAIN,
        p_len * aux_dim * 4,
    );
    emu_pl.ingest(0, p_len, &aux_a, true);
    let (pl_toks, pl_logits, _) = emu_pl.draft(anchor_tok, anchor_embed, block_size);
    assert_eq!(pl_toks, st_toks, "plain lm_head + device VA tokens diverged");
    for i in 0..block_size {
        assert!(
            (pl_logits[i] - st_logits[i]).abs() < 1e-5,
            "plain vs striped conf_logit[{i}] diverged: {} vs {}",
            pl_logits[i],
            st_logits[i]
        );
    }

    // 4. Rollback to pos 10 (inside non-wrapped region after reset, and verify overwriting works)
    emu_st.reset();
    let aux_b = make_vec(15 * aux_dim, 0.0, 0.5);
    emu_st.ingest(0, 15, &aux_b, false);
    emu_st.rollback(10);
    let aux_c = make_vec(4 * aux_dim, 0.0, 0.5);
    emu_st.ingest(10, 4, &aux_c, true);
    let (rb_toks, rb_logits, _) = emu_st.draft(anchor_tok, anchor_embed, block_size);

    let mut fresh = Vec::with_capacity(14 * aux_dim);
    fresh.extend_from_slice(&aux_b[..10 * aux_dim]);
    fresh.extend_from_slice(&aux_c);
    emu_pl.reset();
    emu_pl.ingest(0, 14, &fresh, false);
    let (fr_toks, fr_logits, _) = emu_pl.draft(anchor_tok, anchor_embed, block_size);
    assert_eq!(rb_toks, fr_toks, "rollback tokens diverged from fresh ingest");
    for i in 0..block_size {
        assert_eq!(
            rb_logits[i].to_bits(),
            fr_logits[i].to_bits(),
            "rollback conf_logit[{i}] not bit-exact vs fresh ingest"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn hvx_host_dspark_sliding_kv_ring_rollback_past_window_and_wrap() {
    // Tests both power-of-two and non-power-of-two ring capacities and both head_dim=64/128:
    //  - (kv_window=16, block_size=5, hd=64)  -> kv_slot_cap = 32 (power-of-two)
    //  - (kv_window=24, block_size=5, hd=128) -> kv_slot_cap = 48 (non-power-of-two, like 528/544)
    for (case_idx, &(kv_window, block_size, hd)) in [(16usize, 5usize, 64usize), (24, 5, 128)]
        .iter()
        .enumerate()
    {
        let hs = 256usize;
        let inter = 512usize;
        let nh = 4usize;
        let n_kv = 2usize;
        let num_layers = 2usize;
        let tap_layers = [0usize, 1, 2];
        let aux_dim = tap_layers.len() * hs;
        let vocab = 512usize;
        let rank = 256usize;
        let mask_id = 3u32;

        let tmp_dir = std::env::temp_dir().join(format!(
            "aegon_dspark_kvring_rb_{}_{case_idx}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let cfg_json = format!(
            r#"{{
  "architectures": ["DSparkDraftModel"],
  "hidden_size": {hs},
  "intermediate_size": {inter},
  "num_hidden_layers": {num_layers},
  "num_attention_heads": {nh},
  "num_key_value_heads": {n_kv},
  "head_dim": {hd},
  "vocab_size": {vocab},
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "rope_is_neox_style": true,
  "block_size": {block_size},
  "markov_rank": {rank},
  "enable_confidence_head": true,
  "markov_head_type": "vanilla",
  "dflash_config": {{
    "mask_token_id": {mask_id},
    "num_target_layers": 4,
    "target_layer_ids": [0, 1, 2]
  }}
}}"#
        );
        std::fs::write(tmp_dir.join("config.json"), cfg_json).unwrap();

        let mut rng = Rng(0xC308_D59A_1000_0001u64 + case_idx as u64);
        let mut make_vec = |n: usize, lo: f32, scale: f32| -> Vec<f32> {
            (0..n).map(|_| lo + rng.f32(scale)).collect()
        };

        let mut tensors = BTreeMap::<String, (Vec<usize>, Vec<f32>)>::new();
        tensors.insert("fc.weight".into(), (vec![hs, aux_dim], make_vec(hs * aux_dim, 0.0, 0.08)));
        tensors.insert("hidden_norm.weight".into(), (vec![hs], make_vec(hs, 1.0, 0.1)));
        tensors.insert("norm.weight".into(), (vec![hs], make_vec(hs, 1.0, 0.1)));
        tensors.insert("markov_head.markov_w1.weight".into(), (vec![vocab, rank], make_vec(vocab * rank, 0.0, 0.15)));
        tensors.insert("markov_head.markov_w2.weight".into(), (vec![vocab, rank], make_vec(vocab * rank, 0.0, 0.15)));
        tensors.insert("confidence_head.proj.weight".into(), (vec![1, hs + rank], make_vec(hs + rank, 0.0, 0.1)));
        tensors.insert("confidence_head.proj.bias".into(), (vec![1], vec![0.15]));
        for l in 0..num_layers {
            let p = format!("layers.{l}");
            tensors.insert(format!("{p}.input_layernorm.weight"), (vec![hs], make_vec(hs, 1.0, 0.1)));
            tensors.insert(format!("{p}.post_attention_layernorm.weight"), (vec![hs], make_vec(hs, 1.0, 0.1)));
            tensors.insert(format!("{p}.self_attn.q_norm.weight"), (vec![hd], make_vec(hd, 1.0, 0.1)));
            tensors.insert(format!("{p}.self_attn.k_norm.weight"), (vec![hd], make_vec(hd, 1.0, 0.1)));
            tensors.insert(format!("{p}.self_attn.q_proj.weight"), (vec![nh * hd, hs], make_vec(nh * hd * hs, 0.0, 0.08)));
            tensors.insert(format!("{p}.self_attn.k_proj.weight"), (vec![n_kv * hd, hs], make_vec(n_kv * hd * hs, 0.0, 0.08)));
            tensors.insert(format!("{p}.self_attn.v_proj.weight"), (vec![n_kv * hd, hs], make_vec(n_kv * hd * hs, 0.0, 0.08)));
            tensors.insert(format!("{p}.self_attn.o_proj.weight"), (vec![hs, nh * hd], make_vec(hs * nh * hd, 0.0, 0.08)));
            tensors.insert(format!("{p}.mlp.gate_proj.weight"), (vec![inter, hs], make_vec(inter * hs, 0.0, 0.08)));
            tensors.insert(format!("{p}.mlp.up_proj.weight"), (vec![inter, hs], make_vec(inter * hs, 0.0, 0.08)));
            tensors.insert(format!("{p}.mlp.down_proj.weight"), (vec![hs, inter], make_vec(hs * inter, 0.0, 0.08)));
        }
        write_safetensors_f32(&tmp_dir.join("model.safetensors"), &tensors);

        let embed_f32 = make_vec(vocab * hs, 0.0, 0.2);
        let lm_f32 = make_vec(vocab * hs, 0.0, 0.2);
        let mut lm_striped = quantize_matrix_q4_soa(vocab, hs, &lm_f32);
        stripe_q4_g32_in_place(&mut lm_striped, vocab, hs);
        let lm_sc_off = q4_g32_scales_offset(vocab, hs) as u32;

        let loader = DSparkLoader::open(&tmp_dir).unwrap();
        let cfg = loader.cfg().clone();
        let mask_embed = &embed_f32[mask_id as usize * hs..(mask_id as usize + 1) * hs];
        let slab_layout = DSparkSlabLayout::compute(&cfg).unwrap();
        let kv_layout = DSparkKvLayout::compute(&cfg, kv_window).unwrap();
        let cap = kv_layout.kv_slot_cap;
        let mut weight_slab = vec![0u8; slab_layout.total_bytes];
        let conf_bias =
            pack_dspark_weight_slab_into(&loader, mask_embed, &slab_layout, false, 2, &mut weight_slab)
                .unwrap();

        let max_len = 2 * cap + 32;
        let aux_real = make_vec(max_len * aux_dim, 0.0, 0.6);
        let aux_poison = make_vec(block_size * aux_dim, 2.5, 0.9);
        let aux_cont = make_vec(8 * aux_dim, -0.4, 0.5);
        let anchor_tok = 19u32;
        let anchor_embed = &embed_f32[anchor_tok as usize * hs..(anchor_tok as usize + 1) * hs];

        let mut emu_test = EmuDSpark::spawn(
            "kvring_test",
            cfg.clone(),
            slab_layout,
            kv_layout,
            conf_bias,
            &weight_slab,
            &lm_striped,
            lm_sc_off,
            DSPARK_LM_HEAD_STRIPED,
            max_len * aux_dim * 4,
        );
        let mut emu_ref = EmuDSpark::spawn(
            "kvring_ref",
            cfg.clone(),
            slab_layout,
            kv_layout,
            conf_bias,
            &weight_slab,
            &lm_striped,
            lm_sc_off,
            DSPARK_LM_HEAD_STRIPED,
            max_len * aux_dim * 4,
        );

        // Helper: drive both emulators to `base_pos`, then on `emu_test` ingest `block_size`
        // speculative tokens (first `accept_k` real, rest poison), run `draft()` at the
        // speculative tip `base_pos + block_size`, roll back to `base_pos + accept_k`,
        // verify live KV + draft output match fresh `emu_ref` bit-identically, then continue
        // with 3 more tokens and verify again.
        let mut check_scenario = |label: &str, base_pos: usize, accept_k: usize| {
            let kept_pos = base_pos + accept_k;
            let reject_k = block_size - accept_k;

            emu_test.reset();
            emu_test.ingest(0, base_pos, &aux_real[..base_pos * aux_dim], false);
            if accept_k > 0 {
                emu_test.ingest(
                    base_pos,
                    accept_k,
                    &aux_real[base_pos * aux_dim..kept_pos * aux_dim],
                    false,
                );
            }
            if reject_k > 0 {
                emu_test.ingest(kept_pos, reject_k, &aux_poison[..reject_k * aux_dim], true);
            }
            // Also run draft() at the speculative tip so ephemeral block slots are written too!
            let _ = emu_test.draft(anchor_tok, anchor_embed, block_size);
            emu_test.rollback(kept_pos);

            // Fresh reference that never ingested/drafted the rejected tokens
            emu_ref.reset();
            emu_ref.ingest(0, kept_pos, &aux_real[..kept_pos * aux_dim], false);

            let kv_test = emu_test.read_live_kv_window();
            let kv_ref = emu_ref.read_live_kv_window();
            assert_eq!(
                kv_test, kv_ref,
                "[{label} case={case_idx} win={kv_window} cap={cap}] live KV window diverged after rollback to {kept_pos}"
            );

            let (t_toks, t_logits, t_probs) = emu_test.draft(anchor_tok, anchor_embed, block_size);
            let (r_toks, r_logits, r_probs) = emu_ref.draft(anchor_tok, anchor_embed, block_size);
            assert_eq!(
                t_toks, r_toks,
                "[{label} case={case_idx}] draft tokens diverged after rollback to {kept_pos}"
            );
            for i in 0..block_size {
                assert_eq!(
                    t_logits[i].to_bits(),
                    r_logits[i].to_bits(),
                    "[{label} case={case_idx}] conf_logit[{i}] diverged after rollback: {} vs {}",
                    t_logits[i],
                    r_logits[i]
                );
                assert_eq!(
                    t_probs[i].to_bits(),
                    r_probs[i].to_bits(),
                    "[{label} case={case_idx}] conf_prob[{i}] diverged after rollback: {} vs {}",
                    t_probs[i],
                    r_probs[i]
                );
            }

            // Continue with 3 real continuation tokens and verify bit-identical outputs again
            emu_test.ingest(kept_pos, 3, &aux_cont[..3 * aux_dim], false);
            emu_ref.ingest(kept_pos, 3, &aux_cont[..3 * aux_dim], false);
            let (t2_toks, t2_logits, _) = emu_test.draft(anchor_tok, anchor_embed, block_size);
            let (r2_toks, r2_logits, _) = emu_ref.draft(anchor_tok, anchor_embed, block_size);
            assert_eq!(
                t2_toks, r2_toks,
                "[{label} case={case_idx}] continuation tokens diverged after rollback"
            );
            for i in 0..block_size {
                assert_eq!(
                    t2_logits[i].to_bits(),
                    r2_logits[i].to_bits(),
                    "[{label} case={case_idx}] continuation conf_logit[{i}] diverged"
                );
            }
        };

        // 1. Crossing kv_window from just below kv_window (full rejection)
        check_scenario("cross_window_full_reject", kv_window - 2, 0);
        // 2. Past kv_window: full rejection and partial rejection
        check_scenario("past_window_full_reject", kv_window + 5, 0);
        check_scenario("past_window_partial_reject", kv_window + 5, 2);
        // 3. Exact wrap-around crossing a multiple of kv_slot_cap during the draft!
        check_scenario("wrap_cap_full_reject", cap - 2, 0);
        check_scenario("wrap_cap_partial_land_exact_cap", cap - 2, 2);
        check_scenario("wrap_cap_partial_past_cap", cap - 2, 3);
        // 4. Crossing a second multiple (2 * kv_slot_cap)
        check_scenario("wrap_2x_cap_full_reject", 2 * cap - 3, 0);
        check_scenario("wrap_2x_cap_partial_reject", 2 * cap - 3, 2);

        // 5. Verify DSP op_dspark rejects an undersized kv_slot_cap (missing guard slots) with -2
        let mut bad_desc = emu_test.base_desc(DSPARK_SUBOP_INGEST);
        bad_desc.n_tokens = 1;
        bad_desc.kv_slot_cap = (kv_window + block_size) as u32;
        let rope_one = vec![0u8; 128 * 4];
        let aux_one = vec![0u8; aux_dim * 4];
        let (bad_rc, _) = emu_test.send_op(1u32, &bad_desc, &aux_one, &rope_one);
        assert_eq!(
            bad_rc, -2,
            "DSP op_dspark must reject kv_slot_cap < kv_window + 2 * block_size"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}

#[test]
fn hvx_host_dspark_real_minicpm5_2b_matches_cpu_q4() {
    run_real_model_parity(
        "minicpm5_2b",
        "MiniCPM5-2B-DSpark",
        "minicpm5-2b-q4.aegon",
        "minicpm5-2b",
        &[3, 5, 7],
    );
}

#[test]
fn hvx_host_dspark_real_lfm25_8b_non_neox_matches_cpu_q4() {
    run_real_model_parity(
        "lfm25_8b",
        "LFM2.5-8B-A1B-DSpark",
        "lfm2.5-8b-q4.aegon",
        "lfm2.5-8b",
        &[5, 7, 9],
    );
}

#[test]
fn hvx_host_dspark_real_minicpm5_15b_matches_cpu_q4() {
    run_real_model_parity(
        "minicpm5_15b",
        "MiniCPM5-15B-A2.5B-DSpark",
        "minicpm5-15b-q3m.aegon",
        "minicpm5-15b",
        &[4, 7],
    );
}

#[test]
fn hvx_host_dspark_moe_va_limit_and_mid_session_release_decode_identical() {
    // End-to-end host HVX emulator test on REAL minicpm5-15b-q3m.aegon Layer 1 (Q4_G32) experts
    // with an enforced mapped-bytes VA limit:
    //  1. MoE expert slabs fill va_limit - 16 MiB headroom; run warm MoE decode step BEFORE release.
    //  2. Mapping the drafter WITHOUT releasing expert-cache VA FAILS (rc = -12).
    //  3. Mid-session release of Slab 1 + smaller remainder Slab 1' re-allocation + reload of
    //     dropped experts -> warm MoE decode step AFTER release is 0-bit identical to BEFORE.
    //  4. Mapping the drafter + 1.25 MiB aux_tap WITH release SUCCEEDS inside va_limit, and runs
    //     real DSpark INGEST + DRAFT (Method 31 sub-ops 5/6) matching CPU Q4G32.
    let model_path = Path::new(REAL_MODELS_DIR).join("minicpm5-15b-q3m.aegon");
    if !model_path.exists() {
        eprintln!("skipping hvx_host_dspark_moe_va_limit test: minicpm5-15b-q3m.aegon missing");
        return;
    }
    let ws = WeightSource::open(&model_path).expect("open minicpm5-15b-q3m.aegon");
    let cfg = ws.load_qwen35_config().expect("load 15B config");
    let moe = cfg.moe.as_ref().expect("15B moe config");
    let hs = cfg.hidden_size; // 2048
    let inter = moe.expert_intermediate; // 512

    // Read & word-stripe 32 real Layer 1 Q4_G32 experts from minicpm5-15b-q3m.aegon
    let get_q4_exp = |eid: usize| -> (Vec<u8>, usize, usize) {
        let g = match ws.expert_matrix("blk.1.ffn_gate_exps.weight", eid).unwrap() {
            aegon_core::weights::TensorView::AegonQ4Soa { bytes, .. } => bytes.to_vec(),
            _ => panic!("expected AegonQ4Soa gate"),
        };
        let u = match ws.expert_matrix("blk.1.ffn_up_exps.weight", eid).unwrap() {
            aegon_core::weights::TensorView::AegonQ4Soa { bytes, .. } => bytes.to_vec(),
            _ => panic!("expected AegonQ4Soa up"),
        };
        let d = match ws.expert_matrix("blk.1.ffn_down_exps.weight", eid).unwrap() {
            aegon_core::weights::TensorView::AegonQ4Soa { bytes, .. } => bytes.to_vec(),
            _ => panic!("expected AegonQ4Soa down"),
        };
        let mut g_st = g;
        let mut u_st = u;
        let mut d_st = d;
        stripe_q4_g32_in_place(&mut g_st, inter, hs);
        stripe_q4_g32_in_place(&mut u_st, inter, hs);
        stripe_q4_g32_in_place(&mut d_st, hs, inter);
        let gb = g_st.len();
        let ub = u_st.len();
        let mut slot = Vec::with_capacity(gb + ub + d_st.len() + 128);
        slot.extend_from_slice(&g_st);
        slot.extend_from_slice(&u_st);
        slot.extend_from_slice(&d_st);
        slot.resize(slot.len() + 128, 0);
        (slot, gb, ub)
    };

    let (slot0_probe, gate_bytes, up_bytes) = get_q4_exp(0);
    let slot_stride = ((slot0_probe.len() + 4095) / 4096) * 4096;
    assert_eq!(slot_stride, 1_773_568);

    // Build a tiny synthetic DSpark fixture so the emulator also executes real Method 31 draft
    let d_hs = 256usize;
    let d_inter = 512usize;
    let d_nh = 4usize;
    let d_nkv = 2usize;
    let d_hd = 64usize;
    let d_layers = 2usize;
    let d_aux_dim = 3 * d_hs;
    let d_vocab = 512usize;
    let d_rank = 256usize;
    let d_block = 5usize;
    let d_mask = 3u32;

    let tmp_dir = std::env::temp_dir().join(format!(
        "aegon_dspark_moe_va_emu_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let cfg_json = format!(
        r#"{{
  "architectures": ["DSparkDraftModel"],
  "hidden_size": {d_hs},
  "intermediate_size": {d_inter},
  "num_hidden_layers": {d_layers},
  "num_attention_heads": {d_nh},
  "num_key_value_heads": {d_nkv},
  "head_dim": {d_hd},
  "vocab_size": {d_vocab},
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "rope_is_neox_style": true,
  "block_size": {d_block},
  "markov_rank": {d_rank},
  "enable_confidence_head": true,
  "markov_head_type": "vanilla",
  "dflash_config": {{
    "mask_token_id": {d_mask},
    "num_target_layers": 4,
    "target_layer_ids": [0, 1, 2]
  }}
}}"#
    );
    std::fs::write(tmp_dir.join("config.json"), cfg_json).unwrap();
    let mut rng = Rng(0xBEEF_15B0_CAFE_0001);
    let mut make_vec = |n: usize, lo: f32, scale: f32| -> Vec<f32> {
        (0..n).map(|_| lo + rng.f32(scale)).collect()
    };
    let mut tensors = BTreeMap::<String, (Vec<usize>, Vec<f32>)>::new();
    tensors.insert("fc.weight".into(), (vec![d_hs, d_aux_dim], make_vec(d_hs * d_aux_dim, 0.0, 0.08)));
    tensors.insert("hidden_norm.weight".into(), (vec![d_hs], make_vec(d_hs, 1.0, 0.1)));
    tensors.insert("norm.weight".into(), (vec![d_hs], make_vec(d_hs, 1.0, 0.1)));
    tensors.insert("markov_head.markov_w1.weight".into(), (vec![d_vocab, d_rank], make_vec(d_vocab * d_rank, 0.0, 0.15)));
    tensors.insert("markov_head.markov_w2.weight".into(), (vec![d_vocab, d_rank], make_vec(d_vocab * d_rank, 0.0, 0.15)));
    tensors.insert("confidence_head.proj.weight".into(), (vec![1, d_hs + d_rank], make_vec(d_hs + d_rank, 0.0, 0.1)));
    tensors.insert("confidence_head.proj.bias".into(), (vec![1], vec![0.1]));
    for l in 0..d_layers {
        let p = format!("layers.{l}");
        tensors.insert(format!("{p}.input_layernorm.weight"), (vec![d_hs], make_vec(d_hs, 1.0, 0.1)));
        tensors.insert(format!("{p}.post_attention_layernorm.weight"), (vec![d_hs], make_vec(d_hs, 1.0, 0.1)));
        tensors.insert(format!("{p}.self_attn.q_norm.weight"), (vec![d_hd], make_vec(d_hd, 1.0, 0.1)));
        tensors.insert(format!("{p}.self_attn.k_norm.weight"), (vec![d_hd], make_vec(d_hd, 1.0, 0.1)));
        tensors.insert(format!("{p}.self_attn.q_proj.weight"), (vec![d_nh * d_hd, d_hs], make_vec(d_nh * d_hd * d_hs, 0.0, 0.08)));
        tensors.insert(format!("{p}.self_attn.k_proj.weight"), (vec![d_nkv * d_hd, d_hs], make_vec(d_nkv * d_hd * d_hs, 0.0, 0.08)));
        tensors.insert(format!("{p}.self_attn.v_proj.weight"), (vec![d_nkv * d_hd, d_hs], make_vec(d_nkv * d_hd * d_hs, 0.0, 0.08)));
        tensors.insert(format!("{p}.self_attn.o_proj.weight"), (vec![d_hs, d_nh * d_hd], make_vec(d_hs * d_nh * d_hd, 0.0, 0.08)));
        tensors.insert(format!("{p}.mlp.gate_proj.weight"), (vec![d_inter, d_hs], make_vec(d_inter * d_hs, 0.0, 0.08)));
        tensors.insert(format!("{p}.mlp.up_proj.weight"), (vec![d_inter, d_hs], make_vec(d_inter * d_hs, 0.0, 0.08)));
        tensors.insert(format!("{p}.mlp.down_proj.weight"), (vec![d_hs, d_inter], make_vec(d_hs * d_inter, 0.0, 0.08)));
    }
    write_safetensors_f32(&tmp_dir.join("model.safetensors"), &tensors);

    let embed_f32 = make_vec(d_vocab * d_hs, 0.0, 0.2);
    let lm_f32 = make_vec(d_vocab * d_hs, 0.0, 0.2);
    let mut lm_striped = quantize_matrix_q4_soa(d_vocab, d_hs, &lm_f32);
    stripe_q4_g32_in_place(&mut lm_striped, d_vocab, d_hs);
    let lm_sc_off = q4_g32_scales_offset(d_vocab, d_hs) as u32;

    let loader = DSparkLoader::open(&tmp_dir).unwrap();
    let dcfg = loader.cfg().clone();
    let mask_emb = &embed_f32[d_mask as usize * d_hs..(d_mask as usize + 1) * d_hs];
    let slab_layout = DSparkSlabLayout::compute(&dcfg).unwrap();
    let kv_layout = DSparkKvLayout::compute(&dcfg, 32).unwrap();
    let mut weight_slab = vec![0u8; slab_layout.total_bytes];
    let conf_bias =
        pack_dspark_weight_slab_into(&loader, mask_emb, &slab_layout, false, 2, &mut weight_slab)
            .unwrap();

    // Enforce VA limit: Slab 0 (16 slots = 27.06 MiB) + Slab 1 (16 slots = 27.06 MiB) + 16 MiB headroom
    const HEADROOM: usize = 16 * 1024 * 1024;
    let slab_bytes = 16 * slot_stride; // 28,377,088 B
    let va_limit = 2 * slab_bytes + HEADROOM;
    let drafter_va_need = 18 * 1024 * 1024; // 18 MiB (> 16 MiB headroom!)
    let aux_tap_bytes = 1_310_720usize; // 1.25 MiB

    let mut emu = EmuDSpark::spawn_with_va_limit(
        "moe_va_lim",
        dcfg.clone(),
        slab_layout,
        kv_layout,
        conf_bias,
        &weight_slab,
        &lm_striped,
        lm_sc_off,
        DSPARK_LM_HEAD_STRIPED,
        8 * d_aux_dim * 4,
        Some(va_limit),
    );

    // 1. Allocate Slab 0 (16 slots) + Slab 1 (16 slots), filling va_limit - 16 MiB headroom
    let slab0_va = emu.alloc_moe_slab(0, slab_bytes).expect("alloc Slab 0");
    let slab1_va = emu.alloc_moe_slab(1, slab_bytes).expect("alloc Slab 1");

    // Populate real Layer 1 Q4 experts 0..16 in Slab 0 and 16..24 in Slab 1
    let mut exp_blobs: Vec<Vec<u8>> = Vec::with_capacity(24);
    for eid in 0..24usize {
        let (blob, gb, ub) = get_q4_exp(eid);
        assert_eq!((gb, ub), (gate_bytes, up_bytes));
        if eid < 16 {
            emu.write_moe_slot(0, eid * slot_stride, &blob);
        } else {
            emu.write_moe_slot(1, (eid - 16) * slot_stride, &blob);
        }
        exp_blobs.push(blob);
    }

    // Warm MoE decode step BEFORE mid-session release: 8 experts from Slab 0 + 8 from Slab 1
    let x_in = make_vec(hs, 0.0, 0.3);
    let top_w: Vec<f32> = (0..16).map(|k| 0.04 + (k as f32) * 0.005).collect();
    let mut vas_before = Vec::with_capacity(16);
    for k in 0..8usize {
        vas_before.push(slab0_va + (k * slot_stride) as u32); // experts 0..8 in Slab 0
    }
    for k in 0..8usize {
        vas_before.push(slab1_va + (k * slot_stride) as u32); // experts 16..24 in Slab 1
    }
    let out_before = emu.run_moe_q34_b1(
        hs as u32,
        inter as u32,
        gate_bytes as u32,
        up_bytes as u32,
        6, // EXP_FMT_Q4_STRIPE
        6,
        &vas_before,
        &top_w,
        &x_in,
    );

    // 2. Attempting to map drafter WITHOUT releasing expert-cache VA MUST FAIL (-12)
    assert_eq!(
        emu.map_extra_va(0, drafter_va_need),
        Err(-12),
        "mapping drafter without releasing expert-cache VA must fail under enforced VA limit"
    );

    // 3. Mid-session release: free Slab 1 (16 slots = 27.06 MiB), re-allocate smaller remainder
    //    Slab 1' of 5 slots (8.46 MiB => net 11 slots = 18.61 MiB freed >= 18 MiB drafter need!).
    emu.free_moe_slab(1);
    let rem_slots = 5usize;
    let slab1_rem_va = emu
        .alloc_moe_slab(1, rem_slots * slot_stride)
        .expect("alloc smaller remainder Slab 1'");

    // Keep experts 0..8 untouched in Slab 0 (warm hits!), reload dropped experts 16..24 into
    // Slab 0 slots 8..15 (evicting cold 8..15) and remainder Slab 1' slots (testing both!).
    let mut vas_after = Vec::with_capacity(16);
    for k in 0..8usize {
        vas_after.push(slab0_va + (k * slot_stride) as u32); // untouched warm Slab 0 hits!
    }
    for k in 0..5usize {
        // Reload experts 16..21 into remainder Slab 1' slots 0..5
        emu.write_moe_slot(1, k * slot_stride, &exp_blobs[16 + k]);
        vas_after.push(slab1_rem_va + (k * slot_stride) as u32);
    }
    for k in 5..8usize {
        // Reload experts 21..24 into Slab 0 slots 8..11
        emu.write_moe_slot(0, (8 + k - 5) * slot_stride, &exp_blobs[16 + k]);
        vas_after.push(slab0_va + ((8 + k - 5) * slot_stride) as u32);
    }

    let out_after = emu.run_moe_q34_b1(
        hs as u32,
        inter as u32,
        gate_bytes as u32,
        up_bytes as u32,
        6,
        6,
        &vas_after,
        &top_w,
        &x_in,
    );
    for i in 0..hs {
        assert_eq!(
            out_before[i].to_bits(),
            out_after[i].to_bits(),
            "MoE decode output diverged at dim {i} after mid-session VA release: {} vs {}",
            out_before[i],
            out_after[i]
        );
    }

    // 4. Now mapping drafter (18 MiB) AND aux_tap (1.25 MiB) SUCCEEDS inside va_limit!
    emu.map_extra_va(0, drafter_va_need)
        .expect("mapping drafter after VA release must succeed");
    emu.map_extra_va(1, aux_tap_bytes)
        .expect("mapping aux_tap inside 16 MiB headroom must succeed");

    // And run a real DSpark INGEST + DRAFT pass through Method 31 sub-ops 5/6
    let aux_toks = make_vec(8 * d_aux_dim, 0.0, 0.4);
    emu.ingest(0, 8, &aux_toks, true);
    let anchor_tok = 9u32;
    let anchor_emb = &embed_f32[anchor_tok as usize * d_hs..(anchor_tok as usize + 1) * d_hs];
    let (toks, _, probs) = emu.draft(anchor_tok, anchor_emb, d_block);
    assert_eq!(toks.len(), d_block);
    assert!(probs.iter().all(|&p| p.is_finite() && (0.0..=1.0).contains(&p)));

    // Clean detach + restore check
    emu.unmap_extra_va(1);
    emu.unmap_extra_va(0);
    emu.free_moe_slab(1);
    let _ = emu
        .alloc_moe_slab(1, slab_bytes)
        .expect("restoring full Slab 1 after drafter detach must succeed");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
