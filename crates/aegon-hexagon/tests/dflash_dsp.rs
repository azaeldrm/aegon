use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::OnceLock;

use aegon_core::dflash::{DFlashConfig, DFlashConvConfig, DFlashLoader, DFlashSelectorConfig, DFlashVariant};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenSink};
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::mtp_weights::{SafetensorDtype, SafetensorsFile};
use aegon_core::quant::{q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes, quantize_row_q4_g32};
use aegon_core::config::Qwen4MoeConfig;
use aegon_core::weights::WeightSource;
use aegon_cpu::dflash::{DFlashCpuDrafter, DFlashQuantFormat};
use aegon_cpu::dspark::DSparkTargetHead;
use aegon_hexagon::dflash_dsp::{
    DFLASH_FLAG_ALLOW_HMX, DFLASH_FLAG_BLOCK_CAUSAL, DFLASH_FLAG_HAS_CONV,
    DFLASH_FLAG_HAS_SELECTOR, DFLASH_FLAG_KV_Q8, DFLASH_FLAG_OPT1, DFLASH_FLAG_OPT2,
    DFLASH_FLAG_OPT3, DFLASH_FLAG_PROFILE, DFLASH_FLAG_RETURN_HIDDEN, DFLASH_FLAG_USE_DRAFT_HEAD,
    DFLASH_HMX_MIN_B, DFLASH_LM_HEAD_PLAIN, DFLASH_LM_HEAD_STRIPED, DFLASH_MAX_INGEST,
    DFLASH_PATH_HMX_UDMA, DFLASH_PATH_UDMA_TRIPPED, DFLASH_STATS_LEN, DFLASH_SUBOP_DRAFT,
    DFLASH_SUBOP_INGEST, DFlashDesc, DFlashHexagonConfig, DFlashHostSelector, DFlashKvLayout,
    DFlashOut, DFlashRingGuard, DFlashSlabLayout, decode_v1_chain, estimate_dflash_dsp_memory,
    fill_dflash_rope_cs, format_dflash_path_mask, pack_dflash_weight_slab_into,
    parse_dflash_hmx_env, parse_dflash_opt_env, validate_qwen4_lm_head,
};
use aegon_hexagon::dspark_dsp::stripe_q4_g32_in_place;

fn build_dflash_host_driver_ex(hmx_sim: bool, opt_g: bool) -> &'static PathBuf {
    static BIN_HVX: OnceLock<PathBuf> = OnceLock::new();
    static BIN_HMX: OnceLock<PathBuf> = OnceLock::new();
    static BIN_HVX_OG: OnceLock<PathBuf> = OnceLock::new();
    static BIN_HMX_OG: OnceLock<PathBuf> = OnceLock::new();
    let slot = match (hmx_sim, opt_g) {
        (false, false) => &BIN_HVX,
        (true, false) => &BIN_HMX,
        (false, true) => &BIN_HVX_OG,
        (true, true) => &BIN_HMX_OG,
    };
    slot.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
        let tmp = std::env::temp_dir();
        let pid = std::process::id();
        let tag = match (hmx_sim, opt_g) {
            (false, false) => "hvx",
            (true, false) => "hmx",
            (false, true) => "hvx_og",
            (true, true) => "hmx_og",
        };
        let src_path = tmp.join(format!("aegon_dflash_{tag}_driver_{pid}.c"));
        let bin_path = tmp.join(format!("aegon_dflash_{tag}_driver_{pid}"));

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
    if (!read_exact(&sz64, sizeof(sz64))) {
        fprintf(stderr, "invalid blob size from stdin\n");
        exit(97);
    }
    size_t sz = (size_t)sz64;
    if (sz == 0u) {
        *out_size = 0u;
        return NULL;
    }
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
        fprintf(stderr, "usage: %s <kv_bytes> <aux_dev_bytes>\n", argv[0]);
        return 2;
    }
    size_t kv_sz  = (size_t)strtoull(argv[1], NULL, 10);
    size_t aux_sz = (size_t)strtoull(argv[2], NULL, 10);
    size_t weight_sz = 0, lm_sz = 0;
    void *weight_buf = read_blob_low32(&weight_sz);
    void *lm_buf     = read_blob_low32(&lm_sz);
    void *kv_buf     = xalloc_low32(kv_sz);
    void *aux_dev    = xalloc_low32(aux_sz ? aux_sz : 4096u);

#ifdef AEGON_HMX_HOST_SIM
    uint32_t enable_hmx = 1u;
#else
    uint32_t enable_hmx = 0u;
#endif
    uint32_t init_in[4] = { 4u, 8u * 1024u * 1024u, 0u, enable_hmx };
    uint64_t init_out[6] = { 0, 0, 0, 0, 0, 0 };
    remote_arg init_args[2];
    init_args[0].buf.pv = init_in;  init_args[0].buf.nLen = sizeof(init_in);
    init_args[1].buf.pv = init_out; init_args[1].buf.nLen = sizeof(init_out);
    int rc_init = aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(2u, 1u, 1u), init_args);
    if (rc_init != 0 || init_out[0] != 0u || !striped_vtcm_ready()) {
        fprintf(stderr, "op_init failed: rc=%d st=%llu vtcm=%llu striped=%u\n",
                rc_init, (unsigned long long)init_out[0], (unsigned long long)init_out[1], striped_vtcm_ready());
        return 3;
    }
#ifdef AEGON_HMX_HOST_SIM
    if (!hmx_is_ready()) {
        fprintf(stderr, "HMX host sim failed to initialize (step=%u)\n", g_hmx.step);
        return 4;
    }
#endif

    uint8_t *in1_buf = NULL;
    size_t in1_cap = 0;
    uint8_t *in2_buf = NULL;
    size_t in2_cap = 0;
    uint8_t *hid_buf = NULL;
    size_t hid_cap = 0;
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
        if (op == 6u) {
            int32_t fail_after = -1;
            if (!read_exact(&fail_after, sizeof(fail_after))) return 5;
#ifdef AEGON_HMX_HOST_SIM
            __atomic_store_n(&g_hmx_udma_sim_fail_after, fail_after, __ATOMIC_RELEASE);
            __atomic_store_n(&g_udma_disabled, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_hmx_udma_tripped, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_hmx_udma_sim_used, 0u, __ATOMIC_RELEASE);
#else
            (void)fail_after;
#endif
            int32_t zero = 0;
            fwrite(&zero, 4u, 1u, stdout);
            fflush(stdout);
            continue;
        }
        if (op == 7u) {
            uint32_t info[3] = { 0u, 0u, 0u };
#ifdef AEGON_HMX_HOST_SIM
            info[0] = __atomic_load_n(&g_hmx_udma_sim_used, __ATOMIC_ACQUIRE);
            info[1] = __atomic_load_n(&g_hmx_udma_tripped, __ATOMIC_ACQUIRE);
            info[2] = __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE);
#endif
            fwrite(info, sizeof(info), 1u, stdout);
            fflush(stdout);
            continue;
        }
        if (op == 5u) {
            int32_t fail_pair[2] = { -1, -1 };
            if (!read_exact(fail_pair, sizeof(fail_pair))) return 5;
#ifdef AEGON_HMX_HOST_SIM
            g_hmx_sim_fail_after = fail_pair[0];
            g_hmx_attn_sim_fail_after = fail_pair[1];
            g_hmx.step = HMX_STEP_OK;
            __atomic_store_n(&g_hmx.ok, 1u, __ATOMIC_RELEASE);
#else
            (void)fail_pair;
#endif
            int32_t zero = 0;
            fwrite(&zero, 4u, 1u, stdout);
            fflush(stdout);
            continue;
        }
        if (op == 6u) {
            int32_t fail_after = -1;
            if (!read_exact(&fail_after, sizeof(fail_after))) return 5;
#ifdef AEGON_HMX_HOST_SIM
            __atomic_store_n(&g_hmx_udma_sim_fail_after, fail_after, __ATOMIC_RELEASE);
            __atomic_store_n(&g_udma_disabled, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_hmx_udma_tripped, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&g_hmx_udma_sim_used, 0u, __ATOMIC_RELEASE);
#else
            (void)fail_after;
#endif
            int32_t zero = 0;
            fwrite(&zero, 4u, 1u, stdout);
            fflush(stdout);
            continue;
        }
        if (op == 7u) {
            uint32_t info[3] = { 0u, 0u, 0u };
#ifdef AEGON_HMX_HOST_SIM
            info[0] = __atomic_load_n(&g_hmx_udma_sim_used, __ATOMIC_ACQUIRE);
            info[1] = __atomic_load_n(&g_hmx_udma_tripped, __ATOMIC_ACQUIRE);
            info[2] = __atomic_load_n(&g_udma_disabled, __ATOMIC_ACQUIRE);
#endif
            fwrite(info, sizeof(info), 1u, stdout);
            fflush(stdout);
            continue;
        }

        dflash_desc_t desc;
        uint32_t n1 = 0u, n2 = 0u, hid_bytes = 0u;
        if (!read_exact(&desc, sizeof(desc))
            || !read_exact(&n1, 4u)
            || !read_exact(&n2, 4u)
            || !read_exact(&hid_bytes, 4u)) {
            fprintf(stderr, "truncated request header\n");
            return 6;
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
        if (hid_bytes > hid_cap) {
            free(hid_buf);
            hid_cap = hid_bytes ? hid_bytes : 64u;
            hid_buf = (uint8_t *)malloc(hid_cap);
        }
        if (n1 > 0u && !read_exact(in1_buf, n1)) return 7;
        if (n2 > 0u && !read_exact(in2_buf, n2)) return 8;

        desc.weight_slab_va = (uint32_t)(uintptr_t)weight_buf;
        desc.kv_buf_va      = (uint32_t)(uintptr_t)kv_buf;
        desc.lm_head_va     = lm_buf ? (uint32_t)(uintptr_t)lm_buf : 0u;

        remote_arg pra[6];
        pra[0].buf.pv = &desc;
        pra[0].buf.nLen = sizeof(desc);
        if (op == 2u) {
            if (n1 > aux_sz) {
                fprintf(stderr, "aux_dev overflow: %u > %zu\n", n1, aux_sz);
                return 9;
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

        dflash_out_t out;
        uint64_t stats[DFLASH_STATS_LEN];
        memset(&out, 0, sizeof(out));
        memset(stats, 0, sizeof(stats));
        pra[3].buf.pv = &out;
        pra[3].buf.nLen = sizeof(out);
        pra[4].buf.pv = stats;
        pra[4].buf.nLen = sizeof(stats);

        uint32_t n_out = 2u;
        if (hid_bytes > 0u) {
            memset(hid_buf, 0, hid_bytes);
            pra[5].buf.pv = hid_buf;
            pra[5].buf.nLen = hid_bytes;
            n_out = 3u;
        }

        int32_t rc = (int32_t)aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(31u, 3u, n_out), pra);
        fwrite(&rc, 4u, 1u, stdout);
        fwrite(&out, sizeof(out), 1u, stdout);
        fwrite(stats, sizeof(stats), 1u, stdout);
        if (hid_bytes > 0u) {
            fwrite(hid_buf, 1u, hid_bytes, stdout);
        }
        fflush(stdout);
    }

    aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(5u, 0u, 0u), NULL);
    free(in1_buf);
    free(in2_buf);
    free(hid_buf);
    xfree_low32(aux_dev, aux_sz ? aux_sz : 4096u);
    xfree_low32(kv_buf, kv_sz);
    if (lm_buf) xfree_low32(lm_buf, lm_sz);
    if (weight_buf) xfree_low32(weight_buf, weight_sz);
    return 0;
}
"#;
        std::fs::write(&src_path, driver).expect("write dflash host driver");
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
        let mut cmd = Command::new(&cc);
        cmd.args([
            if opt_g { "-Og" } else { "-O0" },
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-function",
            "-Wno-psabi",
        ]);
        if hmx_sim {
            cmd.arg("-DAEGON_HMX_HOST_SIM=1");
        }
        let output = cmd
            .arg("-I")
            .arg(&dsp_dir)
            .arg(&src_path)
            .arg("-o")
            .arg(&bin_path)
            .args(["-Wl,--strip-all", "-lpthread", "-lm"])
            .output()
            .expect("invoke C compiler for dflash host driver");
        let _ = std::fs::remove_file(&src_path);
        assert!(
            output.status.success(),
            "failed to compile dflash {tag} host driver:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        bin_path
    })
}

struct EmuDFlash {
    cfg: DFlashConfig,
    has_own_lm_head: bool,
    slab_layout: DFlashSlabLayout,
    kv_layout: DFlashKvLayout,
    lm_head_sc_off: u32,
    lm_head_layout: u32,
    allow_hmx: bool,
    hmx_min_b: u32,
    opt1: bool,
    opt2: bool,
    opt3: bool,
    profile: bool,
    last_stats: [u64; DFLASH_STATS_LEN],
    selector: Option<DFlashHostSelector>,
    draft_to_target: Option<Vec<u32>>,
    inv_freq: Vec<f32>,
    ctx_len: usize,
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl EmuDFlash {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        hmx_sim: bool,
        cfg: DFlashConfig,
        has_own_lm_head: bool,
        slab_layout: DFlashSlabLayout,
        kv_layout: DFlashKvLayout,
        weight_slab: &[u8],
        lm_head_bytes: &[u8],
        lm_head_sc_off: u32,
        lm_head_layout: u32,
        aux_dev_bytes: usize,
        hmx_min_b: u32,
        selector: Option<DFlashHostSelector>,
        draft_to_target: Option<Vec<u32>>,
    ) -> Self {
        Self::spawn_with_opt(
            hmx_sim,
            false,
            cfg,
            has_own_lm_head,
            slab_layout,
            kv_layout,
            weight_slab,
            lm_head_bytes,
            lm_head_sc_off,
            lm_head_layout,
            aux_dev_bytes,
            hmx_min_b,
            selector,
            draft_to_target,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_fast(
        hmx_sim: bool,
        cfg: DFlashConfig,
        has_own_lm_head: bool,
        slab_layout: DFlashSlabLayout,
        kv_layout: DFlashKvLayout,
        weight_slab: &[u8],
        lm_head_bytes: &[u8],
        lm_head_sc_off: u32,
        lm_head_layout: u32,
        aux_dev_bytes: usize,
        hmx_min_b: u32,
        selector: Option<DFlashHostSelector>,
        draft_to_target: Option<Vec<u32>>,
    ) -> Self {
        Self::spawn_with_opt(
            hmx_sim,
            true,
            cfg,
            has_own_lm_head,
            slab_layout,
            kv_layout,
            weight_slab,
            lm_head_bytes,
            lm_head_sc_off,
            lm_head_layout,
            aux_dev_bytes,
            hmx_min_b,
            selector,
            draft_to_target,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_with_opt(
        hmx_sim: bool,
        opt_g: bool,
        cfg: DFlashConfig,
        has_own_lm_head: bool,
        slab_layout: DFlashSlabLayout,
        kv_layout: DFlashKvLayout,
        weight_slab: &[u8],
        lm_head_bytes: &[u8],
        lm_head_sc_off: u32,
        lm_head_layout: u32,
        aux_dev_bytes: usize,
        hmx_min_b: u32,
        selector: Option<DFlashHostSelector>,
        draft_to_target: Option<Vec<u32>>,
    ) -> Self {
        let bin = build_dflash_host_driver_ex(hmx_sim, opt_g);
        let mut child = Command::new(bin)
            .arg(kv_layout.total_bytes.to_string())
            .arg(aux_dev_bytes.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn dflash host emulator");
        let mut stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        stdin
            .write_all(&(weight_slab.len() as u64).to_le_bytes())
            .unwrap();
        stdin.write_all(weight_slab).unwrap();
        stdin
            .write_all(&(lm_head_bytes.len() as u64).to_le_bytes())
            .unwrap();
        if !lm_head_bytes.is_empty() {
            stdin.write_all(lm_head_bytes).unwrap();
        }
        stdin.flush().unwrap();

        let hd = cfg.head_dim;
        let inv_freq = (0..hd / 2)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / hd as f32))
            .collect();
        Self {
            cfg,
            has_own_lm_head,
            slab_layout,
            kv_layout,
            lm_head_sc_off,
            lm_head_layout,
            allow_hmx: hmx_sim,
            hmx_min_b,
            opt1: true,
            opt2: true,
            opt3: false,
            profile: false,
            last_stats: [0u64; DFLASH_STATS_LEN],
            selector,
            draft_to_target,
            inv_freq,
            ctx_len: 0,
            child,
            stdin,
            stdout,
        }
    }

    fn arm_hmx_fail(&mut self, gemm_after: i32, attn_after: i32) {
        self.stdin.write_all(&5u32.to_le_bytes()).unwrap();
        self.stdin.write_all(&gemm_after.to_le_bytes()).unwrap();
        self.stdin.write_all(&attn_after.to_le_bytes()).unwrap();
        self.stdin.flush().unwrap();
        let mut b = [0u8; 4];
        self.stdout.read_exact(&mut b).unwrap();
        assert_eq!(i32::from_le_bytes(b), 0);
    }

    fn arm_udma_fail(&mut self, fail_after: i32) {
        self.stdin.write_all(&6u32.to_le_bytes()).unwrap();
        self.stdin.write_all(&fail_after.to_le_bytes()).unwrap();
        self.stdin.flush().unwrap();
        let mut b = [0u8; 4];
        self.stdout.read_exact(&mut b).unwrap();
        assert_eq!(i32::from_le_bytes(b), 0);
    }

    fn query_udma_sim(&mut self) -> (u32, u32, u32) {
        self.stdin.write_all(&7u32.to_le_bytes()).unwrap();
        self.stdin.flush().unwrap();
        let mut b = [0u8; 12];
        self.stdout.read_exact(&mut b).unwrap();
        (
            u32::from_le_bytes(b[0..4].try_into().unwrap()),
            u32::from_le_bytes(b[4..8].try_into().unwrap()),
            u32::from_le_bytes(b[8..12].try_into().unwrap()),
        )
    }

    fn base_desc(&self, subop: u32, return_hidden: bool) -> DFlashDesc {
        let mut flags = 0u32;
        if self.cfg.block_causal {
            flags |= DFLASH_FLAG_BLOCK_CAUSAL;
        }
        if self.cfg.conv.is_some() {
            flags |= DFLASH_FLAG_HAS_CONV;
        }
        if self.cfg.selector.is_some() {
            flags |= DFLASH_FLAG_HAS_SELECTOR;
        }
        if self.has_own_lm_head {
            flags |= DFLASH_FLAG_USE_DRAFT_HEAD;
        }
        if return_hidden {
            flags |= DFLASH_FLAG_RETURN_HIDDEN;
        }
        if self.kv_layout.kv_q8 {
            flags |= DFLASH_FLAG_KV_Q8;
        }
        if self.allow_hmx {
            flags |= DFLASH_FLAG_ALLOW_HMX;
        }
        if self.profile {
            flags |= DFLASH_FLAG_PROFILE;
        }
        if self.opt1 {
            flags |= DFLASH_FLAG_OPT1;
        }
        if self.opt2 {
            flags |= DFLASH_FLAG_OPT2;
        }
        if self.opt3 {
            flags |= DFLASH_FLAG_OPT3;
        }
        let (cg, ck) = self
            .cfg
            .conv
            .map(|c| (c.group_size as u32, c.kernel_size as u32))
            .unwrap_or((0, 0));
        let (sr, sk) = self
            .cfg
            .selector
            .map(|s| (s.rank as u32, s.top_k as u32))
            .unwrap_or((0, 0));
        let vocab = if self.has_own_lm_head {
            self.cfg.draft_vocab_size as u32
        } else {
            self.cfg.vocab_size as u32
        };
        DFlashDesc {
            subop,
            flags,
            lm_head_layout: self.lm_head_layout,
            num_layers: self.cfg.num_hidden_layers as u32,
            num_tap_layers: self.cfg.target_layer_ids.len() as u32,
            hidden_size: self.cfg.hidden_size as u32,
            intermediate_size: self.cfg.intermediate_size as u32,
            num_heads: self.cfg.num_attention_heads as u32,
            num_kv_heads: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            vocab_size: vocab,
            block_size: self.cfg.block_size as u32,
            conv_group_size: cg,
            conv_kernel_size: ck,
            sel_rank: sr,
            sel_top_k: sk,
            kv_window: self.kv_layout.kv_window as u32,
            kv_slot_cap: self.kv_layout.kv_slot_cap as u32,
            kv_layer_stride: self.kv_layout.kv_layer_stride,
            kv_v_off: self.kv_layout.kv_v_off,
            ctx_len: self.ctx_len as u32,
            n_tokens: 0,
            k_max: 0,
            rms_norm_eps: self.cfg.rms_norm_eps,
            weight_slab_va: 0,
            kv_buf_va: 0,
            lm_head_va: 0,
            lm_head_sc_off: self.lm_head_sc_off,
            aux_dsp_va: 0,
            mask_embed_off: self.slab_layout.mask_embed_off,
            hidden_norm_off: self.slab_layout.hidden_norm_off,
            final_norm_off: self.slab_layout.final_norm_off,
            fc_qs_off: self.slab_layout.fc_qs_off,
            fc_sc_off: self.slab_layout.fc_sc_off,
            sel_hp_qs_off: self.slab_layout.sel_hp_qs_off,
            sel_hp_sc_off: self.slab_layout.sel_hp_sc_off,
            draft_head_qs_off: self.slab_layout.draft_head_qs_off,
            draft_head_sc_off: self.slab_layout.draft_head_sc_off,
            hmx_min_b: self.hmx_min_b,
            d2t_mask_off: self.slab_layout.d2t_mask_off,
            layers: self.slab_layout.layers,
        }
    }

    fn send_op(
        &mut self,
        op: u32,
        desc: &DFlashDesc,
        in1: &[u8],
        in2: &[u8],
        hid_floats: usize,
    ) -> (i32, DFlashOut, Vec<f32>) {
        // SAFETY: DFlashDesc is #[repr(C)] POD.
        let desc_bytes = unsafe {
            std::slice::from_raw_parts(
                (desc as *const DFlashDesc) as *const u8,
                std::mem::size_of::<DFlashDesc>(),
            )
        };
        let hid_bytes = (hid_floats * 4) as u32;
        self.stdin.write_all(&op.to_le_bytes()).unwrap();
        self.stdin.write_all(desc_bytes).unwrap();
        self.stdin.write_all(&(in1.len() as u32).to_le_bytes()).unwrap();
        self.stdin.write_all(&(in2.len() as u32).to_le_bytes()).unwrap();
        self.stdin.write_all(&hid_bytes.to_le_bytes()).unwrap();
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
        let mut out = DFlashOut::default();
        // SAFETY: DFlashOut is #[repr(C)] POD.
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                (&mut out as *mut DFlashOut) as *mut u8,
                std::mem::size_of::<DFlashOut>(),
            )
        };
        self.stdout.read_exact(out_bytes).unwrap();
        let mut stats = [0u64; DFLASH_STATS_LEN];
        // SAFETY: stats is contiguous [u64; DFLASH_STATS_LEN].
        let stats_b = unsafe {
            std::slice::from_raw_parts_mut(
                stats.as_mut_ptr() as *mut u8,
                DFLASH_STATS_LEN * std::mem::size_of::<u64>(),
            )
        };
        self.stdout.read_exact(stats_b).unwrap();
        self.last_stats = stats;
        let mut hid = vec![0.0f32; hid_floats];
        if hid_floats > 0 {
            // SAFETY: hid is contiguous Vec<f32> of hid_floats elements.
            let hb = unsafe {
                std::slice::from_raw_parts_mut(hid.as_mut_ptr() as *mut u8, hid_floats * 4)
            };
            self.stdout.read_exact(hb).unwrap();
        }
        (rc, out, hid)
    }

    fn ingest(&mut self, start_pos: usize, count: usize, aux: &[f32], use_device_va: bool) {
        assert_eq!(start_pos, self.ctx_len);
        let aux_dim = self.cfg.aux_dim();
        assert_eq!(aux.len(), count * aux_dim);
        let hd = self.cfg.head_dim;
        let mut done = 0usize;
        while done < count {
            let chunk = (count - done).min(32);
            let mut rope_cs = vec![0.0f32; chunk * hd];
            for i in 0..chunk {
                fill_dflash_rope_cs(
                    &self.inv_freq,
                    start_pos + done + i,
                    &mut rope_cs[i * hd..(i + 1) * hd],
                );
            }
            let mut desc = self.base_desc(DFLASH_SUBOP_INGEST, false);
            desc.n_tokens = chunk as u32;
            let sub = &aux[done * aux_dim..(done + chunk) * aux_dim];
            // SAFETY: contiguous f32 slices.
            let aux_bytes = unsafe {
                std::slice::from_raw_parts(sub.as_ptr() as *const u8, std::mem::size_of_val(sub))
            };
            // SAFETY: contiguous f32 slice.
            let rope_bytes = unsafe {
                std::slice::from_raw_parts(
                    rope_cs.as_ptr() as *const u8,
                    std::mem::size_of_val(rope_cs.as_slice()),
                )
            };
            let op = if use_device_va { 2u32 } else { 1u32 };
            let (rc, out, _) = self.send_op(op, &desc, aux_bytes, rope_bytes, 0);
            assert_eq!(rc, 0, "DFlash emulator ingest failed with rc={rc}");
            assert_eq!(out.ctx_len_after as usize, start_pos + done + chunk);
            self.ctx_len = start_pos + done + chunk;
            done += chunk;
        }
    }

    fn draft(
        &mut self,
        anchor_token: u32,
        anchor_embed: &[f32],
        k_max: usize,
        return_hidden: bool,
    ) -> (Vec<u32>, Vec<f32>, Vec<f32>, DFlashOut) {
        let n_pred = self.cfg.max_draft_tokens();
        let k_keep = k_max.min(n_pred);
        let run_b = if self.cfg.block_causal {
            1 + k_keep
        } else {
            self.cfg.block_size
        };
        let hd = self.cfg.head_dim;
        let mut rope_cs = vec![0.0f32; run_b * hd];
        for i in 0..run_b {
            fill_dflash_rope_cs(
                &self.inv_freq,
                self.ctx_len + i,
                &mut rope_cs[i * hd..(i + 1) * hd],
            );
        }
        let mut desc = self.base_desc(DFLASH_SUBOP_DRAFT, return_hidden);
        desc.k_max = k_keep as u32;
        // SAFETY: contiguous f32 slice.
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(
                anchor_embed.as_ptr() as *const u8,
                std::mem::size_of_val(anchor_embed),
            )
        };
        // SAFETY: contiguous f32 slice.
        let rope_bytes = unsafe {
            std::slice::from_raw_parts(
                rope_cs.as_ptr() as *const u8,
                std::mem::size_of_val(rope_cs.as_slice()),
            )
        };
        let hid_floats = if return_hidden {
            run_b * self.cfg.hidden_size
        } else {
            0
        };
        let (rc, out, hid) = self.send_op(3u32, &desc, emb_bytes, rope_bytes, hid_floats);
        assert_eq!(rc, 0, "DFlash emulator draft failed with rc={rc}");
        assert_eq!(out.produced as usize, k_keep);

        let mut toks = Vec::new();
        let mut conf = Vec::new();
        if let Some(ref sel) = self.selector {
            sel.select_chain(anchor_token, &out, k_keep, &mut toks, &mut conf)
                .expect("host selector");
        } else {
            decode_v1_chain(
                &out,
                k_keep,
                self.has_own_lm_head,
                self.draft_to_target.as_deref(),
                &mut toks,
                &mut conf,
            );
        }
        (toks, conf, hid, out)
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
}

impl Drop for EmuDFlash {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(&0u32.to_le_bytes());
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u32() >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        u * scale
    }
}

fn write_safetensors_mixed(
    path: &Path,
    f32_tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    i32_tensors: &BTreeMap<String, (Vec<usize>, Vec<i32>)>,
) {
    let mut header = String::from("{");
    let mut data = Vec::<u8>::new();
    let mut first = true;
    for (name, (shape, vals)) in f32_tensors {
        if !first {
            header.push(',');
        }
        first = false;
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_s.join(",")
        ));
    }
    for (name, (shape, vals)) in i32_tensors {
        if !first {
            header.push(',');
        }
        first = false;
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"I32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_s.join(",")
        ));
    }
    header.push('}');
    let hb = header.as_bytes();
    let mut file_bytes = Vec::with_capacity(8 + hb.len() + data.len());
    file_bytes.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(hb);
    file_bytes.extend_from_slice(&data);
    std::fs::write(path, &file_bytes).unwrap();
}

struct SyntheticFixture {
    dir: PathBuf,
    target_dir: PathBuf,
    embed_f32: Vec<f32>,
    lm_head_q4_bytes: Vec<u8>,
    lm_head_sc_off: u32,
    lm_head_layout: u32,
}

impl SyntheticFixture {
    fn open_target_head(&self) -> DSparkTargetHead {
        DSparkTargetHead::from_hf_dir(&self.target_dir).unwrap()
    }
}

impl Drop for SyntheticFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
        let _ = std::fs::remove_dir_all(&self.target_dir);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_dflash(
    tag: &str,
    variant: DFlashVariant,
    n_layers: usize,
    hs: usize,
    inter: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    block_size: usize,
    sliding_window: Option<usize>,
    block_causal: bool,
    rope_is_neox_style: bool,
    vocab: usize,
    draft_vocab: usize,
    has_own_lm_head: bool,
    lm_head_striped: bool,
    seed: u64,
) -> SyntheticFixture {
    build_synthetic_dflash_conv_g(
        tag,
        variant,
        n_layers,
        hs,
        inter,
        nh,
        nkv,
        hd,
        block_size,
        sliding_window,
        block_causal,
        rope_is_neox_style,
        vocab,
        draft_vocab,
        has_own_lm_head,
        lm_head_striped,
        32,
        seed,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_dflash_conv_g(
    tag: &str,
    variant: DFlashVariant,
    n_layers: usize,
    hs: usize,
    inter: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    block_size: usize,
    sliding_window: Option<usize>,
    block_causal: bool,
    rope_is_neox_style: bool,
    vocab: usize,
    draft_vocab: usize,
    has_own_lm_head: bool,
    lm_head_striped: bool,
    conv_g: usize,
    seed: u64,
) -> SyntheticFixture {
    let dir = std::env::temp_dir().join(format!("aegon_dflash_synth_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let taps = [0usize, 2usize];
    let aux_dim = taps.len() * hs;
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let mask_id = vocab - 1;
    let conv_rows = 4 * (hs / conv_g);
    let sel_rank = 64usize;
    let sel_top_k = 16usize;

    let cfg_json = match variant {
        DFlashVariant::Lfm3DFlash2 => format!(
            r#"{{
              "architectures": ["DFlash2DraftLfm3"],
              "model_type": "lfm3_dflash2_draft",
              "vocab_size": {vocab},
              "hidden_size": {hs},
              "intermediate_size": {inter},
              "num_hidden_layers": {n_layers},
              "num_attention_heads": {nh},
              "num_key_value_heads": {nkv},
              "head_dim": {hd},
              "rms_norm_eps": 1e-5,
              "rope_theta": 10000.0,
              "rope_is_neox_style": {rope_is_neox_style},
              "block_size": {block_size},
              "mask_token_id": {mask_id},
              "target_layer_ids": [0, 2],
              "num_target_layers": 4,
              "conv_kernel_size": 2,
              "conv_group_size": {conv_g},
              "selector_rank": {sel_rank},
              "selector_top_k": {sel_top_k}
            }}"#
        ),
        DFlashVariant::RadixArkDFlash2 => format!(
            r#"{{
              "architectures": ["DFlash2DraftModel"],
              "vocab_size": {vocab},
              "hidden_size": {hs},
              "intermediate_size": {inter},
              "num_hidden_layers": {n_layers},
              "num_attention_heads": {nh},
              "num_key_value_heads": {nkv},
              "head_dim": {hd},
              "rms_norm_eps": 1e-6,
              "rope_theta": 1000000.0,
              "rope_is_neox_style": {rope_is_neox_style},
              "use_sliding_window": true,
              "sliding_window": {},
              "is_causal": {block_causal},
              "block_size": {block_size},
              "conv_kernel_size": 2,
              "conv_group_size": {conv_g},
              "selector_rank": {sel_rank},
              "selector_top_k": {sel_top_k},
              "dflash_config": {{
                "mask_token_id": {mask_id},
                "target_layer_ids": [0, 2]
              }}
            }}"#,
            sliding_window.unwrap_or(2048)
        ),
        DFlashVariant::SpeculatorsDFlash2 => format!(
            r#"{{
              "architectures": ["DFlash2DraftModel"],
              "speculators_model_type": "dflash2",
              "draft_vocab_size": {draft_vocab},
              "block_size": {block_size},
              "mask_token_id": {mask_id},
              "target_layer_ids": [0, 2],
              "is_causal": {block_causal},
              "conv_kernel_size": 2,
              "conv_group_size": {conv_g},
              "selector_rank": {sel_rank},
              "selector_top_k": {sel_top_k},
              "transformer_layer_config": {{
                "vocab_size": {vocab},
                "hidden_size": {hs},
                "intermediate_size": {inter},
                "num_hidden_layers": {n_layers},
                "num_attention_heads": {nh},
                "num_key_value_heads": {nkv},
                "head_dim": {hd},
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "use_sliding_window": true,
                "sliding_window": {}
              }}
            }}"#,
            sliding_window.unwrap_or(2048)
        ),
        DFlashVariant::SpeculatorsDFlashV1 => format!(
            r#"{{
              "architectures": ["DFlashDraftModel"],
              "speculators_model_type": "dflash",
              "draft_vocab_size": {draft_vocab},
              "block_size": {block_size},
              "mask_token_id": {mask_id},
              "target_layer_ids": [0, 2],
              "transformer_layer_config": {{
                "vocab_size": {vocab},
                "hidden_size": {hs},
                "intermediate_size": {inter},
                "num_hidden_layers": {n_layers},
                "num_attention_heads": {nh},
                "num_key_value_heads": {nkv},
                "head_dim": {hd},
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0
              }}
            }}"#
        ),
    };
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();

    let mut rng = Rng(seed);
    let gen_mat = |rng: &mut Rng, r: usize, c: usize, sc: f32| -> Vec<f32> {
        (0..r * c).map(|_| rng.f32(sc)).collect()
    };
    let gen_vec = |rng: &mut Rng, n: usize, base: f32, sc: f32| -> Vec<f32> {
        (0..n).map(|_| base + rng.f32(sc)).collect()
    };

    let mut f32_t = BTreeMap::new();
    let mut i32_t = BTreeMap::new();

    f32_t.insert("fc.weight".into(), (vec![hs, aux_dim], gen_mat(&mut rng, hs, aux_dim, 0.08)));
    f32_t.insert("hidden_norm.weight".into(), (vec![hs], gen_vec(&mut rng, hs, 1.0, 0.05)));
    f32_t.insert("norm.weight".into(), (vec![hs], gen_vec(&mut rng, hs, 1.0, 0.05)));

    let is_lfm3 = variant == DFlashVariant::Lfm3DFlash2;
    for l in 0..n_layers {
        let p = format!("layers.{l}");
        f32_t.insert(format!("{p}.input_layernorm.weight"), (vec![hs], gen_vec(&mut rng, hs, 1.0, 0.05)));
        f32_t.insert(format!("{p}.post_attention_layernorm.weight"), (vec![hs], gen_vec(&mut rng, hs, 1.0, 0.05)));
        f32_t.insert(format!("{p}.self_attn.q_proj.weight"), (vec![q_dim, hs], gen_mat(&mut rng, q_dim, hs, 0.08)));
        f32_t.insert(format!("{p}.self_attn.k_proj.weight"), (vec![kv_dim, hs], gen_mat(&mut rng, kv_dim, hs, 0.08)));
        f32_t.insert(format!("{p}.self_attn.v_proj.weight"), (vec![kv_dim, hs], gen_mat(&mut rng, kv_dim, hs, 0.08)));
        let o_name = if is_lfm3 { "out_proj" } else { "o_proj" };
        let qn_name = if is_lfm3 { "q_layernorm" } else { "q_norm" };
        let kn_name = if is_lfm3 { "k_layernorm" } else { "k_norm" };
        f32_t.insert(format!("{p}.self_attn.{o_name}.weight"), (vec![hs, q_dim], gen_mat(&mut rng, hs, q_dim, 0.08)));
        f32_t.insert(format!("{p}.self_attn.{qn_name}.weight"), (vec![hd], gen_vec(&mut rng, hd, 1.0, 0.05)));
        f32_t.insert(format!("{p}.self_attn.{kn_name}.weight"), (vec![hd], gen_vec(&mut rng, hd, 1.0, 0.05)));

        let (g_n, u_n, d_n) = if is_lfm3 {
            ("w1", "w3", "w2")
        } else {
            ("gate_proj", "up_proj", "down_proj")
        };
        f32_t.insert(format!("{p}.mlp.{g_n}.weight"), (vec![inter, hs], gen_mat(&mut rng, inter, hs, 0.08)));
        f32_t.insert(format!("{p}.mlp.{u_n}.weight"), (vec![inter, hs], gen_mat(&mut rng, inter, hs, 0.08)));
        f32_t.insert(format!("{p}.mlp.{d_n}.weight"), (vec![hs, inter], gen_mat(&mut rng, hs, inter, 0.08)));

        if variant.is_v2() {
            f32_t.insert(
                format!("{p}.attention_conv.base_kernel"),
                (vec![2, 2, hs], gen_vec(&mut rng, 4 * hs, 0.5, 0.1)),
            );
            f32_t.insert(
                format!("{p}.attention_conv.kernel_projection.weight"),
                (vec![conv_rows, hs], gen_mat(&mut rng, conv_rows, hs, 0.04)),
            );
            f32_t.insert(
                format!("{p}.mlp_conv.base_kernel"),
                (vec![2, 2, hs], gen_vec(&mut rng, 4 * hs, 0.5, 0.1)),
            );
            f32_t.insert(
                format!("{p}.mlp_conv.kernel_projection.weight"),
                (vec![conv_rows, hs], gen_mat(&mut rng, conv_rows, hs, 0.04)),
            );
        }
    }

    if variant.is_v2() {
        f32_t.insert(
            "candidate_selector.hidden_projection.weight".into(),
            (vec![sel_rank, hs], gen_mat(&mut rng, sel_rank, hs, 0.1)),
        );
        f32_t.insert(
            "candidate_selector.predecessor_codebook".into(),
            (vec![vocab, sel_rank], gen_mat(&mut rng, vocab, sel_rank, 0.4)),
        );
        f32_t.insert(
            "candidate_selector.successor_codebook".into(),
            (vec![draft_vocab, sel_rank], gen_mat(&mut rng, draft_vocab, sel_rank, 0.4)),
        );
    }

    if has_own_lm_head {
        f32_t.insert("lm_head.weight".into(), (vec![draft_vocab, hs], gen_mat(&mut rng, draft_vocab, hs, 0.5)));
    }
    if draft_vocab < vocab {
        let d2t: Vec<i32> = (0..draft_vocab).map(|i| ((i * 3) % vocab) as i32 - i as i32).collect();
        i32_t.insert("d2t".into(), (vec![draft_vocab], d2t));
    }

    write_safetensors_mixed(&dir.join("model.safetensors"), &f32_t, &i32_t);

    let embed_f32 = gen_mat(&mut rng, vocab, hs, 1.5);
    let mut lm_f32 = gen_mat(&mut rng, vocab, hs, 0.4);
    for r in 0..vocab {
        if r % 11 == 0 {
            for v in &mut lm_f32[r * hs..(r + 1) * hs] {
                *v *= 3.0;
            }
        }
    }

    let q_stride = hs / 2;
    let n_groups = hs / 32;
    let sc_off = q4_g32_scales_offset(vocab, hs);
    let mut lm_q4_plain = vec![0u8; q4_g32_total_bytes(vocab, hs)];
    for r in 0..vocab {
        let mut qs = vec![0u8; q_stride];
        let mut sc = vec![0u16; n_groups];
        quantize_row_q4_g32(&lm_f32[r * hs..(r + 1) * hs], &mut qs, &mut sc);
        lm_q4_plain[r * q_stride..(r + 1) * q_stride].copy_from_slice(&qs);
        let sb = sc_off + r * n_groups * 2;
        for g in 0..n_groups {
            lm_q4_plain[sb + g * 2..sb + g * 2 + 2].copy_from_slice(&sc[g].to_le_bytes());
        }
    }

    let mut lm_deq = vec![0.0f32; vocab * hs];
    for r in 0..vocab {
        let qr = &lm_q4_plain[r * q_stride..(r + 1) * q_stride];
        let sr = &lm_q4_plain[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2];
        for g in 0..n_groups {
            let s = aegon_core::quant::f16_to_f32(u16::from_le_bytes([sr[g * 2], sr[g * 2 + 1]]));
            for j in 0..16 {
                let b = qr[g * 16 + j];
                lm_deq[r * hs + g * 32 + j] = ((b & 0x0f) as i32 - 8) as f32 * s;
                lm_deq[r * hs + g * 32 + j + 16] = ((b >> 4) as i32 - 8) as f32 * s;
            }
        }
    }

    let mut lm_head_q4_bytes = lm_q4_plain;
    let lm_head_layout = if lm_head_striped {
        stripe_q4_g32_in_place(&mut lm_head_q4_bytes[..vocab * q_stride], vocab, hs);
        DFLASH_LM_HEAD_STRIPED
    } else {
        DFLASH_LM_HEAD_PLAIN
    };

    let target_dir = std::env::temp_dir().join(format!(
        "aegon_dflash_synth_tgt_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&target_dir);
    std::fs::create_dir_all(&target_dir).unwrap();
    let mut tgt_f32 = BTreeMap::new();
    tgt_f32.insert("model.embed_tokens.weight".into(), (vec![vocab, hs], embed_f32.clone()));
    tgt_f32.insert("lm_head.weight".into(), (vec![vocab, hs], lm_deq));
    write_safetensors_mixed(&target_dir.join("model.safetensors"), &tgt_f32, &BTreeMap::new());
    std::fs::write(
        target_dir.join("config.json"),
        format!(r#"{{"vocab_size":{vocab},"hidden_size":{hs},"tie_word_embeddings":false}}"#),
    )
    .unwrap();

    SyntheticFixture {
        dir,
        target_dir,
        embed_f32,
        lm_head_q4_bytes,
        lm_head_sc_off: sc_off as u32,
        lm_head_layout,
    }
}

fn cosine_and_rel_rms(a: &[f32], b: &[f32]) -> (f64, f64, f32) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut err2 = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
        let e = xd - yd;
        err2 += e * e;
        max_abs = max_abs.max((x - y).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    let rel_rms = if nb > 0.0 {
        (err2 / nb).sqrt()
    } else {
        err2.sqrt()
    };
    (cos, rel_rms, max_abs)
}

#[test]
fn dflash_memory_report_real_geometries() {
    let lfm3 = DFlashConfig {
        variant: DFlashVariant::Lfm3DFlash2,
        architecture: "DFlash2DraftLfm3".into(),
        verifier_architecture: None,
        vocab_size: 128_000,
        draft_vocab_size: 128_000,
        hidden_size: 2048,
        intermediate_size: 6144,
        num_hidden_layers: 5,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        head_dim: 128,
        rms_norm_eps: 1e-5,
        rope_theta: 1_000_000.0,
        rope_is_neox_style: false,
        sliding_window: None,
        block_causal: false,
        block_size: 16,
        mask_token_id: 124_893,
        target_layer_ids: vec![2, 6, 10, 18, 22],
        num_target_layers: Some(24),
        conv: Some(DFlashConvConfig { kernel_size: 2, group_size: 32 }),
        selector: Some(DFlashSelectorConfig { rank: 256, top_k: 16 }),
        eos_token_ids: vec![],
    };
    let r_q8 = estimate_dflash_dsp_memory(&lfm3, false, false, Some(512), true).unwrap();
    let r_fp = estimate_dflash_dsp_memory(&lfm3, false, false, Some(512), false).unwrap();
    assert!(r_q8.kv_buf_bytes < r_fp.kv_buf_bytes);
    assert!(r_q8.total_dsp_va_bytes < 160 * 1024 * 1024);
    assert!(r_q8.host_selector_bytes > 60 * 1024 * 1024);
    assert!(r_q8.reused_target_lm_head_bytes > 130 * 1024 * 1024);

    let radix = DFlashConfig {
        variant: DFlashVariant::RadixArkDFlash2,
        architecture: "DFlash2DraftModel".into(),
        verifier_architecture: None,
        vocab_size: 248_320,
        draft_vocab_size: 248_320,
        hidden_size: 2048,
        intermediate_size: 6144,
        num_hidden_layers: 5,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000_000.0,
        rope_is_neox_style: true,
        sliding_window: Some(2048),
        block_causal: true,
        block_size: 8,
        mask_token_id: 248_077,
        target_layer_ids: vec![19, 23, 27, 31, 35],
        num_target_layers: Some(40),
        conv: Some(DFlashConvConfig { kernel_size: 2, group_size: 32 }),
        selector: Some(DFlashSelectorConfig { rank: 256, top_k: 16 }),
        eos_token_ids: vec![],
    };
    let rr_q8 = estimate_dflash_dsp_memory(&radix, false, false, None, true).unwrap();
    let rr_fp = estimate_dflash_dsp_memory(&radix, false, false, None, false).unwrap();
    assert_eq!(rr_q8.kv_window, 2048);
    assert!(rr_q8.kv_buf_bytes * 2 <= rr_fp.kv_buf_bytes + 4 * 1024 * 1024);
    assert!(rr_q8.total_dsp_va_bytes < 160 * 1024 * 1024);

    let redhat = DFlashConfig {
        head_dim: 256,
        block_causal: false,
        variant: DFlashVariant::SpeculatorsDFlash2,
        ..radix
    };
    let rh_q8 = estimate_dflash_dsp_memory(&redhat, false, false, None, true).unwrap();
    assert!(rh_q8.total_dsp_va_bytes < 185 * 1024 * 1024);
}

#[test]
fn dflash_emulator_lfm3_bidir_hvx_and_hmx() {
    let fx = build_synthetic_dflash(
        "lfm3",
        DFlashVariant::Lfm3DFlash2,
        2,
        256,
        512,
        4,
        2,
        128,
        16,
        None,
        false,
        false,
        320,
        320,
        false,
        true,
        0x1234_5678_9ABC_DEF0,
    );
    let loader = DFlashLoader::open(&fx.dir).unwrap();
    let cfg = loader.cfg().clone();
    let hs = cfg.hidden_size;
    let aux_dim = cfg.aux_dim();
    let mask_e = &fx.embed_f32[cfg.mask_token_id as usize * hs..(cfg.mask_token_id as usize + 1) * hs];

    let slab_layout = DFlashSlabLayout::compute(&cfg, false, false).unwrap();
    let mut weight_slab = vec![0u8; slab_layout.total_bytes];
    pack_dflash_weight_slab_into(&loader, mask_e, &slab_layout, true, 2, &mut weight_slab).unwrap();

    let mut cpu = DFlashCpuDrafter::from_loader(
        &loader,
        fx.open_target_head(),
        DFlashQuantFormat::Q4G32Mse,
        256,
        2,
    )
    .unwrap();

    let mut rng = Rng(0xABCD_1234);
    let aux_all: Vec<f32> = (0..26 * aux_dim).map(|_| rng.f32(1.0)).collect();
    cpu.on_aux_chunk(0, 20, AuxHiddenChunk::HostF32(&aux_all[..20 * aux_dim]))
        .unwrap();
    let anchor = 7u32;
    let anchor_e = &fx.embed_f32[anchor as usize * hs..(anchor as usize + 1) * hs];
    let cpu_det = cpu.draft_detailed(anchor, 15).unwrap();

    for (hmx_sim, kv_q8, use_dev) in [
        (false, true, false),
        (false, true, true),
        (false, false, false),
        (true, true, true),
    ] {
        let kv_layout = DFlashKvLayout::compute(&cfg, 64, kv_q8).unwrap();
        let sel = DFlashHostSelector::from_loader(&loader, 2).unwrap();
        let mut emu = EmuDFlash::spawn(
            hmx_sim,
            cfg.clone(),
            false,
            slab_layout.clone(),
            kv_layout,
            &weight_slab,
            &fx.lm_head_q4_bytes,
            fx.lm_head_sc_off,
            fx.lm_head_layout,
            32 * aux_dim * 4,
            DFLASH_HMX_MIN_B,
            sel,
            None,
        );
        emu.ingest(0, 20, &aux_all[..20 * aux_dim], use_dev);
        let (toks_full, conf_full, hid_full, out_full) = emu.draft(anchor, anchor_e, 15, true);
        if hmx_sim {
            assert!(out_full.hmx_ran > 0, "expected HMX to run for LFM3 B=16");
            assert_eq!(out_full.hmx_fallback, 0, "unexpected HMX fallback");
        }
        let (cos, rel_rms, max_abs) = cosine_and_rel_rms(&hid_full, &cpu_det.hidden);
        assert!(
            cos > 0.999 && rel_rms < 0.03,
            "LFM3 (hmx={hmx_sim}, q8={kv_q8}, dev={use_dev}) hidden mismatch: cos={cos:.6} rel_rms={rel_rms:.5} max_abs={max_abs:.5}"
        );
        assert_eq!(
            toks_full, cpu_det.tokens,
            "LFM3 (hmx={hmx_sim}, q8={kv_q8}) chain mismatch vs CPU oracle"
        );
        for (&c_got, &c_ref) in conf_full.iter().zip(cpu_det.conf_probs.iter()) {
            assert!(
                (c_got - c_ref).abs() < 0.05,
                "confidence mismatch: got={c_got} ref={c_ref}"
            );
        }

        for k in [3usize, 5, 7] {
            let (toks_k, _, _, _) = emu.draft(anchor, anchor_e, k, false);
            assert_eq!(
                toks_k,
                &toks_full[..k],
                "LFM3 partial k={k} must match full chain prefix"
            );
        }

        emu.ingest(20, 6, &aux_all[20 * aux_dim..26 * aux_dim], use_dev);
        emu.rollback(20);
        let (toks_rb, _, hid_rb, _) = emu.draft(anchor, anchor_e, 15, true);
        assert_eq!(toks_rb, toks_full, "rollback changed drafted chain");
        let (rb_cos, _, rb_max) = cosine_and_rel_rms(&hid_rb, &hid_full);
        assert!(
            rb_cos > 0.999999 && rb_max < 1e-5,
            "rollback changed hidden rows: cos={rb_cos} max={rb_max}"
        );

        emu.reset();
        emu.ingest(0, 20, &aux_all[..20 * aux_dim], use_dev);
        let (toks_rs, _, _, _) = emu.draft(anchor, anchor_e, 15, false);
        assert_eq!(toks_rs, toks_full, "reset + re-ingest changed drafted chain");
    }
}

#[test]
fn dflash_emulator_qwen4_radixark_causal_and_ring_wrap() {
    let fx = build_synthetic_dflash(
        "radixark",
        DFlashVariant::RadixArkDFlash2,
        2,
        256,
        512,
        16,
        2,
        128,
        8,
        Some(24),
        true,
        true,
        320,
        320,
        false,
        false,
        0x2233_4455_6677_8899,
    );
    let loader = DFlashLoader::open(&fx.dir).unwrap();
    let cfg = loader.cfg().clone();
    let hs = cfg.hidden_size;
    let aux_dim = cfg.aux_dim();
    let mask_e = &fx.embed_f32[cfg.mask_token_id as usize * hs..(cfg.mask_token_id as usize + 1) * hs];

    let slab_layout = DFlashSlabLayout::compute(&cfg, false, false).unwrap();
    let mut weight_slab = vec![0u8; slab_layout.total_bytes];
    pack_dflash_weight_slab_into(&loader, mask_e, &slab_layout, true, 2, &mut weight_slab).unwrap();

    let kv_layout = DFlashKvLayout::compute(&cfg, 24, true).unwrap();
    assert_eq!(kv_layout.kv_slot_cap, 64);
    let n_ctx = kv_layout.kv_slot_cap + 20;

    let mut cpu = DFlashCpuDrafter::from_loader(
        &loader,
        fx.open_target_head(),
        DFlashQuantFormat::Q4G32Mse,
        256,
        2,
    )
    .unwrap();
    let mut rng = Rng(0xCAFE_BEEF);
    let aux_all: Vec<f32> = (0..n_ctx * aux_dim).map(|_| rng.f32(1.0)).collect();
    cpu.on_aux_chunk(0, n_ctx, AuxHiddenChunk::HostF32(&aux_all))
        .unwrap();
    let anchor = 13u32;
    let anchor_e = &fx.embed_f32[anchor as usize * hs..(anchor as usize + 1) * hs];
    let cpu_det = cpu.draft_detailed(anchor, 7).unwrap();

    for hmx_sim in [false, true] {
        let sel = DFlashHostSelector::from_loader(&loader, 2).unwrap();
        let mut emu = EmuDFlash::spawn(
            hmx_sim,
            cfg.clone(),
            false,
            slab_layout.clone(),
            kv_layout,
            &weight_slab,
            &fx.lm_head_q4_bytes,
            fx.lm_head_sc_off,
            fx.lm_head_layout,
            32 * aux_dim * 4,
            DFLASH_HMX_MIN_B,
            sel,
            None,
        );
        emu.ingest(0, n_ctx, &aux_all, true);

        let (toks_7, _, hid_7, out_7) = emu.draft(anchor, anchor_e, 7, true);
        if hmx_sim {
            assert!(out_7.hmx_ran > 0, "expected HMX for RadixArk run_b=8");
            assert_eq!(out_7.hmx_fallback, 0);
        }
        let (cos, rel_rms, _) = cosine_and_rel_rms(&hid_7, &cpu_det.hidden);
        assert!(
            cos > 0.998 && rel_rms < 0.04,
            "RadixArk ring-wrap (hmx={hmx_sim}) hidden mismatch: cos={cos:.6} rel_rms={rel_rms:.5}"
        );
        assert_eq!(
            toks_7, cpu_det.tokens,
            "RadixArk ring-wrap (hmx={hmx_sim}) chain mismatch"
        );

        let (toks_2, _, hid_2, out_2) = emu.draft(anchor, anchor_e, 2, true);
        assert_eq!(hid_2.len(), 3 * hs, "causal k=2 must run only 1+2=3 rows");
        assert_eq!(toks_2, &toks_7[..2], "causal k=2 must equal full k=7 prefix");
        if hmx_sim {
            assert_eq!(out_2.hmx_fallback, 0);
        }
    }
}

#[test]
fn dflash_emulator_qwen4_redhatai_hd256_bidir() {
    let fx = build_synthetic_dflash(
        "redhatai",
        DFlashVariant::SpeculatorsDFlash2,
        2,
        256,
        512,
        8,
        2,
        256,
        8,
        Some(24),
        false,
        true,
        320,
        320,
        false,
        false,
        0x3344_5566_7788_99AA,
    );
    let loader = DFlashLoader::open(&fx.dir).unwrap();
    let cfg = loader.cfg().clone();
    let hs = cfg.hidden_size;
    let aux_dim = cfg.aux_dim();
    let mask_e = &fx.embed_f32[cfg.mask_token_id as usize * hs..(cfg.mask_token_id as usize + 1) * hs];

    let slab_layout = DFlashSlabLayout::compute(&cfg, false, false).unwrap();
    let mut weight_slab = vec![0u8; slab_layout.total_bytes];
    pack_dflash_weight_slab_into(&loader, mask_e, &slab_layout, true, 2, &mut weight_slab).unwrap();

    let kv_layout = DFlashKvLayout::compute(&cfg, 24, true).unwrap();
    let n_ctx = kv_layout.kv_slot_cap + 12;

    let mut cpu = DFlashCpuDrafter::from_loader(
        &loader,
        fx.open_target_head(),
        DFlashQuantFormat::Q4G32Mse,
        256,
        2,
    )
    .unwrap();
    let mut rng = Rng(0xDEAD_C0DE);
    let aux_all: Vec<f32> = (0..n_ctx * aux_dim).map(|_| rng.f32(1.0)).collect();
    cpu.on_aux_chunk(0, n_ctx, AuxHiddenChunk::HostF32(&aux_all))
        .unwrap();
    let anchor = 5u32;
    let anchor_e = &fx.embed_f32[anchor as usize * hs..(anchor as usize + 1) * hs];
    let cpu_det = cpu.draft_detailed(anchor, 7).unwrap();

    for hmx_sim in [false, true] {
        let sel = DFlashHostSelector::from_loader(&loader, 2).unwrap();
        let mut emu = EmuDFlash::spawn(
            hmx_sim,
            cfg.clone(),
            false,
            slab_layout.clone(),
            kv_layout,
            &weight_slab,
            &fx.lm_head_q4_bytes,
            fx.lm_head_sc_off,
            fx.lm_head_layout,
            32 * aux_dim * 4,
            DFLASH_HMX_MIN_B,
            sel,
            None,
        );
        emu.ingest(0, n_ctx, &aux_all, false);
        let (toks, _, hid, out) = emu.draft(anchor, anchor_e, 7, true);
        if hmx_sim {
            assert!(out.hmx_ran > 0, "expected HMX for RedHatAI hd=256 B=8");
            assert_eq!(out.hmx_fallback, 0);
        }
        let (cos, rel_rms, _) = cosine_and_rel_rms(&hid, &cpu_det.hidden);
        assert!(
            cos > 0.998 && rel_rms < 0.04,
            "RedHatAI hd=256 (hmx={hmx_sim}) hidden mismatch: cos={cos:.6} rel_rms={rel_rms:.5}"
        );
        assert_eq!(
            toks, cpu_det.tokens,
            "RedHatAI hd=256 (hmx={hmx_sim}) chain mismatch"
        );
    }
}

#[test]
fn dflash_emulator_granite_v1_own_head_and_d2t_mask() {
    for has_own_head in [true, false] {
        let tag = if has_own_head { "granite_own" } else { "granite_mask" };
        let fx = build_synthetic_dflash(
            tag,
            DFlashVariant::SpeculatorsDFlashV1,
            2,
            256,
            512,
            4,
            2,
            128,
            8,
            None,
            false,
            true,
            320,
            96,
            has_own_head,
            true,
            if has_own_head { 0x4455_6677 } else { 0x8899_AABB },
        );
        let loader = DFlashLoader::open(&fx.dir).unwrap();
        let cfg = loader.cfg().clone();
        let hs = cfg.hidden_size;
        let aux_dim = cfg.aux_dim();
        let mask_e =
            &fx.embed_f32[cfg.mask_token_id as usize * hs..(cfg.mask_token_id as usize + 1) * hs];

        let has_d2t_mask = loader.draft_to_target().is_some() && !has_own_head;
        let slab_layout = DFlashSlabLayout::compute(&cfg, has_own_head, has_d2t_mask).unwrap();
        let mut weight_slab = vec![0u8; slab_layout.total_bytes];
        pack_dflash_weight_slab_into(&loader, mask_e, &slab_layout, true, 2, &mut weight_slab)
            .unwrap();
        let kv_layout = DFlashKvLayout::compute(&cfg, 64, true).unwrap();

        let mut cpu = DFlashCpuDrafter::from_loader(
            &loader,
            fx.open_target_head(),
            DFlashQuantFormat::Q4G32Mse,
            256,
            2,
        )
        .unwrap();
        let mut rng = Rng(0x7777_8888);
        let aux_all: Vec<f32> = (0..12 * aux_dim).map(|_| rng.f32(1.0)).collect();
        cpu.on_aux_chunk(0, 12, AuxHiddenChunk::HostF32(&aux_all))
            .unwrap();
        let anchor = 11u32;
        let anchor_e = &fx.embed_f32[anchor as usize * hs..(anchor as usize + 1) * hs];
        let cpu_det = cpu.draft_detailed(anchor, 7).unwrap();

        let lm_bytes: &[u8] = if has_own_head {
            &[]
        } else {
            &fx.lm_head_q4_bytes
        };
        for hmx_sim in [false, true] {
            let mut emu = EmuDFlash::spawn(
                hmx_sim,
                cfg.clone(),
                has_own_head,
                slab_layout.clone(),
                kv_layout,
                &weight_slab,
                lm_bytes,
                fx.lm_head_sc_off,
                fx.lm_head_layout,
                32 * aux_dim * 4,
                DFLASH_HMX_MIN_B,
                None,
                loader.draft_to_target().map(|s| s.to_vec()),
            );
            emu.ingest(0, 12, &aux_all, false);
            let (toks, conf, hid, out) = emu.draft(anchor, anchor_e, 7, true);
            if hmx_sim {
                assert!(out.hmx_ran > 0);
                assert_eq!(out.hmx_fallback, 0);
            }
            let (cos, rel_rms, _) = cosine_and_rel_rms(&hid, &cpu_det.hidden);
            assert!(
                cos > 0.998 && rel_rms < 0.04,
                "Granite v1 (own={has_own_head}, hmx={hmx_sim}) hidden mismatch: cos={cos:.6} rel_rms={rel_rms:.5}"
            );
            assert_eq!(
                toks, cpu_det.tokens,
                "Granite v1 (own={has_own_head}, hmx={hmx_sim}) chain mismatch"
            );
            for (&c_got, &c_ref) in conf.iter().zip(cpu_det.conf_probs.iter()) {
                assert!(
                    (c_got - c_ref).abs() < 0.05,
                    "Granite v1 conf mismatch: got={c_got} ref={c_ref}"
                );
            }
        }
    }
}

#[test]
fn dflash_emulator_hmx_mid_op_fallback_recovers_on_hvx() {
    let fx = build_synthetic_dflash(
        "hmx_fb",
        DFlashVariant::Lfm3DFlash2,
        2,
        256,
        512,
        4,
        2,
        128,
        16,
        None,
        false,
        false,
        320,
        320,
        false,
        true,
        0x55AA_33CC_11EE_7722,
    );
    let loader = DFlashLoader::open(&fx.dir).unwrap();
    let cfg = loader.cfg().clone();
    let hs = cfg.hidden_size;
    let aux_dim = cfg.aux_dim();
    let mask_e = &fx.embed_f32[cfg.mask_token_id as usize * hs..(cfg.mask_token_id as usize + 1) * hs];

    let slab_layout = DFlashSlabLayout::compute(&cfg, false, false).unwrap();
    let mut weight_slab = vec![0u8; slab_layout.total_bytes];
    pack_dflash_weight_slab_into(&loader, mask_e, &slab_layout, true, 2, &mut weight_slab).unwrap();
    let kv_layout = DFlashKvLayout::compute(&cfg, 64, true).unwrap();

    let mut rng = Rng(0x9999_1111);
    let aux_all: Vec<f32> = (0..16 * aux_dim).map(|_| rng.f32(1.0)).collect();
    let anchor = 3u32;
    let anchor_e = &fx.embed_f32[anchor as usize * hs..(anchor as usize + 1) * hs];

    let mut hvx = EmuDFlash::spawn(
        false,
        cfg.clone(),
        false,
        slab_layout.clone(),
        kv_layout,
        &weight_slab,
        &fx.lm_head_q4_bytes,
        fx.lm_head_sc_off,
        fx.lm_head_layout,
        32 * aux_dim * 4,
        DFLASH_HMX_MIN_B,
        DFlashHostSelector::from_loader(&loader, 2).unwrap(),
        None,
    );
    hvx.ingest(0, 16, &aux_all, false);
    let (toks_hvx, _, hid_hvx, _) = hvx.draft(anchor, anchor_e, 15, true);

    for (gemm_fail, attn_fail, label) in [(2, -1, "gemm/mlp"), (-1, 0, "attn")] {
        let mut hmx = EmuDFlash::spawn(
            true,
            cfg.clone(),
            false,
            slab_layout.clone(),
            kv_layout,
            &weight_slab,
            &fx.lm_head_q4_bytes,
            fx.lm_head_sc_off,
            fx.lm_head_layout,
            32 * aux_dim * 4,
            DFLASH_HMX_MIN_B,
            DFlashHostSelector::from_loader(&loader, 2).unwrap(),
            None,
        );
        hmx.ingest(0, 16, &aux_all, false);
        hmx.arm_hmx_fail(gemm_fail, attn_fail);
        let (toks_fb, _, hid_fb, out_fb) = hmx.draft(anchor, anchor_e, 15, true);
        assert!(
            out_fb.hmx_fallback > 0,
            "expected HMX fallback to trigger for {label}"
        );
        let (cos, rel_rms, _) = cosine_and_rel_rms(&hid_fb, &hid_hvx);
        assert!(
            cos > 0.999 && rel_rms < 0.02,
            "HMX fallback ({label}) hidden mismatch vs HVX: cos={cos:.6} rel_rms={rel_rms:.5}"
        );
        assert_eq!(
            toks_fb, toks_hvx,
            "HMX fallback ({label}) chain mismatch vs HVX"
        );
    }
}

#[test]
fn dflash_ring_guard_rollback_slack_and_deep_rollback() {
    let cfg = DFlashConfig {
        variant: DFlashVariant::RadixArkDFlash2,
        architecture: "DFlash2DraftModel".into(),
        verifier_architecture: None,
        vocab_size: 320,
        draft_vocab_size: 320,
        hidden_size: 256,
        intermediate_size: 512,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        rope_is_neox_style: true,
        sliding_window: Some(64),
        block_causal: true,
        block_size: 8,
        mask_token_id: 319,
        target_layer_ids: vec![0, 2],
        num_target_layers: Some(4),
        conv: Some(DFlashConvConfig { kernel_size: 2, group_size: 32 }),
        selector: Some(DFlashSelectorConfig { rank: 64, top_k: 16 }),
        eos_token_ids: vec![],
    };
    let kv = DFlashKvLayout::compute(&cfg, 64, true).unwrap();
    assert!(
        kv.max_rollback_guard >= DFLASH_MAX_INGEST,
        "ring slack {} must cover a full ingest chunk ({DFLASH_MAX_INGEST}) plus one block",
        kv.max_rollback_guard
    );

    let mut guard = DFlashRingGuard::new(kv.kv_window, kv.kv_slot_cap);
    guard.record_ingest(120);
    guard.record_draft(cfg.block_size);
    assert_eq!(guard.high_water_written(), 128);

    assert!(
        guard.rollback(120 - DFLASH_MAX_INGEST),
        "rolling back one full ingest chunk after draft must fit in ring slack"
    );
    assert!(!guard.needs_reingest());
    assert_eq!(guard.ctx_len(), 88);
    assert!(guard.check_ready().is_ok());

    let too_deep = 120 - kv.max_rollback_guard - 1;
    assert!(
        !guard.rollback(too_deep),
        "rolling back past ring slack must trip needs_reingest even in release builds"
    );
    assert!(guard.needs_reingest());
    assert_eq!(guard.ctx_len(), 0);
    assert_eq!(guard.high_water_written(), 0);
    let err = guard.check_ready().unwrap_err();
    assert!(
        err.contains("reset()") && err.contains("re-ingest"),
        "expected re-ingest guidance, got: {err}"
    );

    guard.reset();
    assert!(!guard.needs_reingest());
    assert!(guard.check_ready().is_ok());
}

#[test]
fn dflash_validate_qwen4_lm_head_rejects_bad_heads() {
    let cfg = Qwen4MoeConfig {
        vocab_size: 64,
        hidden_size: 256,
        num_hidden_layers: 2,
        recurrent_layers: vec![true, false],
        hc_count: 4,
        hc_lowrank: 64,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        indexer_n_heads: 0,
        indexer_head_dim: 0,
        indexer_budget: 0,
        indexer_compress_ratio: 0,
        ssm_num_k_heads: 2,
        ssm_num_v_heads: 4,
        ssm_state_size: 32,
        ssm_inner_size: 128,
        ssm_conv_kernel: 4,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: 256,
        shared_expert_intermediate_size: 256,
        tie_word_embeddings: false,
        ple_layers: vec![],
        ple_ngram_size: 0,
        ple_heads_per_ngram: 0,
        ple_head_dim: 0,
        ple_conv_kernel: 0,
        ple_eos_token_id: 0,
        ple_layer_multipliers: vec![],
        ple_head_offsets: vec![],
        ple_head_vocab_sizes: vec![],
        eos_token_ids: vec![],
    };
    let expected_sc_off = q4_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32;
    let pid = std::process::id();
    let write_pack = |tag: &str, dtype: DType, flags: u32, bytes_len: usize| -> PathBuf {
        let p = std::env::temp_dir().join(format!("aegon_dflash_q4head_{tag}_{pid}.aegon"));
        let mut wr = AegonWriter::create(&p, ArchId::QwenMoE, &cfg.to_json_bytes(), b"").unwrap();
        let data = vec![0u8; bytes_len];
        wr.add_tensor_with_flags(
            "output.weight",
            dtype,
            &[cfg.vocab_size as u64, cfg.hidden_size as u64],
            flags,
            &data,
        )
        .unwrap();
        wr.finish().unwrap();
        p
    };

    let q4_len = q4_g32_total_bytes(cfg.vocab_size, cfg.hidden_size);
    let q3_len = q3_g32_total_bytes(cfg.vocab_size, cfg.hidden_size);

    let p_ok = write_pack("ok", DType::Q4G32, 0, q4_len);
    let ws_ok = WeightSource::open(&p_ok).unwrap();
    validate_qwen4_lm_head(&ws_ok, &cfg, 0x1000_0000, expected_sc_off).unwrap();
    assert!(validate_qwen4_lm_head(&ws_ok, &cfg, 0, expected_sc_off).is_err());
    assert!(validate_qwen4_lm_head(&ws_ok, &cfg, 0x1000_0040, expected_sc_off).is_err());
    assert!(validate_qwen4_lm_head(&ws_ok, &cfg, 0x1000_0000, expected_sc_off + 128).is_err());

    let p_rot = write_pack("rot", DType::Q4G32, 6, q4_len);
    let ws_rot = WeightSource::open(&p_rot).unwrap();
    let err_rot = validate_qwen4_lm_head(&ws_rot, &cfg, 0x1000_0000, expected_sc_off).unwrap_err();
    assert!(err_rot.contains("rotated"), "unexpected err: {err_rot}");

    let p_q3 = write_pack("q3", DType::Q3G32, 0, q3_len);
    let ws_q3 = WeightSource::open(&p_q3).unwrap();
    let err_q3 = validate_qwen4_lm_head(&ws_q3, &cfg, 0x1000_0000, expected_sc_off).unwrap_err();
    assert!(err_q3.contains("Q4_G32"), "unexpected err: {err_q3}");

    let _ = std::fs::remove_file(&p_ok);
    let _ = std::fs::remove_file(&p_rot);
    let _ = std::fs::remove_file(&p_q3);
}

#[test]
fn dflash_emulator_topk_parallel_ties_and_nan_masking() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let tmp = std::env::temp_dir();
    let pid = std::process::id();
    let src_path = tmp.join(format!("aegon_dflash_topk_check_{pid}.c"));
    let bin_path = tmp.join(format!("aegon_dflash_topk_check_{pid}"));

    let driver = r#"
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "aegon_dsp_skel.c"

static void run_case(uint32_t k_keep, uint32_t vn, uint32_t use_mask) {
    size_t lbytes = (((size_t)k_keep * vn * sizeof(float)) + 127u) & ~(size_t)127u;
    float *logits = (float *)aligned_alloc(128u, lbytes);
    uint8_t *mask = NULL;
    if (use_mask) {
        mask = (uint8_t *)calloc((vn + 7u) / 8u, 1u);
        for (uint32_t j = 0u; j < vn; j++) {
            if ((j % 3u) != 1u) mask[j >> 3] |= (uint8_t)(1u << (j & 7u));
        }
    }
    uint32_t seed = 0x12345678u ^ (k_keep * 97u) ^ (use_mask * 13u);
    for (uint32_t d = 0u; d < k_keep; d++) {
        for (uint32_t j = 0u; j < vn; j++) {
            seed = seed * 1664525u + 1013904223u;
            int32_t q = (int32_t)((seed >> 24) & 31u) - 16;
            logits[(size_t)d * vn + j] = (float)q * 0.25f;
        }
        logits[(size_t)d * vn + 5u]   = 4.0f;
        logits[(size_t)d * vn + 37u]  = 4.0f;
        logits[(size_t)d * vn + 299u] = 4.0f;
        logits[(size_t)d * vn + 511u] = 4.0f;
        logits[(size_t)d * vn + 17u]  = NAN;
        logits[(size_t)d * vn + 64u]  = -NAN;
        logits[(size_t)d * vn + vn - 1u] = NAN;
    }

    dflash_topk_state_t st1, st4;
    memset(&st1, 0, sizeof(st1));
    memset(&st4, 0, sizeof(st4));
    for (uint32_t d = 0u; d < k_keep; d++) {
        st1.rows[d].run_max = -1e30f;
        st4.rows[d].run_max = -1e30f;
    }

    g_ctx.n_threads = 1u;
    dflash_head_topk_fold(&st1, logits, k_keep, 0u, vn, 16u, mask);
    g_ctx.n_threads = 4u;
    dflash_head_topk_fold(&st4, logits, k_keep, 0u, vn, 16u, mask);

    for (uint32_t d = 0u; d < k_keep; d++) {
        if (st1.rows[d].top_len != st4.rows[d].top_len || st4.rows[d].top_len != 16u) {
            fprintf(stderr, "top_len mismatch k=%u d=%u: %u vs %u\n", k_keep, d, st1.rows[d].top_len, st4.rows[d].top_len);
            exit(1);
        }
        for (uint32_t c = 0u; c < 16u; c++) {
            if (st1.rows[d].top_ids[c] != st4.rows[d].top_ids[c] || st1.rows[d].top_keys[c] != st4.rows[d].top_keys[c]) {
                fprintf(stderr, "top_id mismatch k=%u mask=%u d=%u c=%u: (%u,%u) vs (%u,%u)\n",
                        k_keep, use_mask, d, c, st1.rows[d].top_ids[c], st1.rows[d].top_keys[c],
                        st4.rows[d].top_ids[c], st4.rows[d].top_keys[c]);
                exit(2);
            }
        }
        if (!use_mask && (st4.rows[d].top_ids[0] != 5u || st4.rows[d].top_ids[1] != 37u || st4.rows[d].top_ids[2] != 299u || st4.rows[d].top_ids[3] != 511u)) {
            fprintf(stderr, "tie-break failed: got %u, %u, %u, %u\n",
                    st4.rows[d].top_ids[0], st4.rows[d].top_ids[1], st4.rows[d].top_ids[2], st4.rows[d].top_ids[3]);
            exit(3);
        }
        if (!isfinite(st4.rows[d].run_sum) || st4.rows[d].run_sum <= 0.0) {
            fprintf(stderr, "NaN leaked into run_sum k=%u mask=%u d=%u: %g\n", k_keep, use_mask, d, st4.rows[d].run_sum);
            exit(4);
        }
        double rel = fabs(st1.rows[d].run_sum - st4.rows[d].run_sum) / st1.rows[d].run_sum;
        if (rel > 1e-5) {
            fprintf(stderr, "run_sum drift k=%u mask=%u d=%u: %.8f vs %.8f (rel=%g)\n",
                    k_keep, use_mask, d, st1.rows[d].run_sum, st4.rows[d].run_sum, rel);
            exit(5);
        }
    }
    free(mask);
    free(logits);
}

int main(void) {
    run_case(7u, 613u, 0u);
    run_case(3u, 613u, 0u);
    run_case(1u, 613u, 0u);
    run_case(7u, 613u, 1u);
    run_case(3u, 613u, 1u);
    return 0;
}
"#;
    std::fs::write(&src_path, driver).expect("write topk check driver");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let out = Command::new(&cc)
        .args(["-O0", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-Wno-psabi", "-I"])
        .arg(&dsp_dir)
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .args(["-lpthread", "-lm"])
        .output()
        .expect("compile topk check");
    let _ = std::fs::remove_file(&src_path);
    assert!(
        out.status.success(),
        "compile topk check failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let run = Command::new(&bin_path).output().expect("run topk check");
    let _ = std::fs::remove_file(&bin_path);
    assert!(
        run.status.success(),
        "topk parallel ties/NaN check failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn dflash_hmx_min_b_env_and_profile_counters() {
    assert_eq!(parse_dflash_hmx_env(None, None, None), (true, DFLASH_HMX_MIN_B));
    assert_eq!(parse_dflash_hmx_env(None, None, Some("17")), (true, 17));
    assert_eq!(parse_dflash_hmx_env(None, None, Some("32")), (true, 32));
    assert_eq!(parse_dflash_hmx_env(None, None, Some("off")), (true, u32::MAX));
    assert_eq!(parse_dflash_hmx_env(None, None, Some("0")), (true, u32::MAX));
    assert_eq!(parse_dflash_hmx_env(None, Some("0"), None), (false, DFLASH_HMX_MIN_B));
    assert_eq!(parse_dflash_hmx_env(Some("0"), None, Some("8")), (false, 8));

    let fx = build_synthetic_dflash(
        "prof_minb",
        DFlashVariant::Lfm3DFlash2,
        2,
        256,
        512,
        4,
        2,
        128,
        16,
        None,
        false,
        false,
        320,
        320,
        false,
        true,
        0x1122_3344_5566_7788,
    );
    let loader = DFlashLoader::open(&fx.dir).unwrap();
    let cfg = loader.cfg().clone();
    let hs = cfg.hidden_size;
    let aux_dim = cfg.aux_dim();
    let mask_e = &fx.embed_f32[cfg.mask_token_id as usize * hs..(cfg.mask_token_id as usize + 1) * hs];

    let slab_layout = DFlashSlabLayout::compute(&cfg, false, false).unwrap();
    let mut weight_slab = vec![0u8; slab_layout.total_bytes];
    pack_dflash_weight_slab_into(&loader, mask_e, &slab_layout, false, 2, &mut weight_slab).unwrap();
    let kv_layout = DFlashKvLayout::compute(&cfg, 64, true).unwrap();

    let mut rng = Rng(0x5566_7788);
    let aux_all: Vec<f32> = (0..16 * aux_dim).map(|_| rng.f32(1.0)).collect();
    let anchor = 5u32;
    let anchor_e = &fx.embed_f32[anchor as usize * hs..(anchor as usize + 1) * hs];

    let mut emu = EmuDFlash::spawn(
        true,
        cfg.clone(),
        false,
        slab_layout,
        kv_layout,
        &weight_slab,
        &fx.lm_head_q4_bytes,
        fx.lm_head_sc_off,
        fx.lm_head_layout,
        32 * aux_dim * 4,
        DFLASH_HMX_MIN_B,
        DFlashHostSelector::from_loader(&loader, 2).unwrap(),
        None,
    );
    emu.ingest(0, 16, &aux_all, false);

    emu.profile = false;
    emu.opt1 = false;
    emu.opt2 = false;
    let (toks_hmx, _, _, out_hmx) = emu.draft(anchor, anchor_e, 7, false);
    assert!(out_hmx.hmx_ran > 0);
    assert_eq!(format_dflash_path_mask(emu.last_stats[15] as u32), "p=hmx,a=hmx,m=hmx,h=hmx,udma=0");
    assert_eq!(&emu.last_stats[8..15], &[0u64; 7]);

    emu.profile = true;
    let (toks_hmx_p, _, _, _) = emu.draft(anchor, anchor_e, 7, false);
    assert_eq!(toks_hmx_p, toks_hmx);
    assert_eq!(format_dflash_path_mask(emu.last_stats[15] as u32), "p=hmx,a=hmx,m=hmx,h=hmx,udma=0");

    emu.opt1 = true;
    emu.opt2 = true;
    let (toks_opt, _, _, _) = emu.draft(anchor, anchor_e, 7, false);
    assert_eq!(toks_opt, toks_hmx);
    assert_eq!(format_dflash_path_mask(emu.last_stats[15] as u32), "p=hmx,a=hmx,m=hmx,h=hvx,udma=0");

    let (_, _, _, out_k15) = emu.draft(anchor, anchor_e, 15, false);
    assert!(out_k15.hmx_ran > 0);
    assert_eq!(format_dflash_path_mask(emu.last_stats[15] as u32), "p=hmx,a=hmx,m=hmx,h=hmx,udma=0");

    emu.hmx_min_b = 17;
    let (toks_hvx, _, _, out_hvx) = emu.draft(anchor, anchor_e, 7, false);
    assert_eq!(out_hvx.hmx_ran, 0, "hmx_min_b=17 must disable HMX for 16-row draft blocks");
    assert_eq!(format_dflash_path_mask(emu.last_stats[15] as u32), "p=hvx,a=hvx,m=hvx,h=hvx,udma=0");
    assert_eq!(toks_hvx, toks_hmx);

    emu.hmx_min_b = 5;
    let (_, _, _, out_mix) = emu.draft(anchor, anchor_e, 3, false);
    assert!(out_mix.hmx_ran > 0);
    assert_eq!(format_dflash_path_mask(emu.last_stats[15] as u32), "p=hmx,a=hmx,m=hmx,h=hvx,udma=0");
}

#[test]
fn dflash_opt1_opt2_env_bit_identity_and_group16_conv() {
    assert!(parse_dflash_opt_env(None, true));
    assert!(!parse_dflash_opt_env(None, false));
    assert!(parse_dflash_opt_env(Some("1"), false));
    assert!(parse_dflash_opt_env(Some("true"), false));
    assert!(parse_dflash_opt_env(Some("ON"), false));
    assert!(!parse_dflash_opt_env(Some("0"), true));
    assert!(!parse_dflash_opt_env(Some("false"), true));
    assert!(!parse_dflash_opt_env(Some("off"), true));
    assert!(parse_dflash_opt_env(Some("invalid"), true));

    let assert_f32_bits_eq = |label: &str, a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}: bit diff at [{i}]: {x} ({:#010x}) vs {y} ({:#010x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    };

    let cases: &[(&str, DFlashVariant, usize, usize, usize, usize, bool, bool, usize)] = &[
        ("opt_lfm3_g16", DFlashVariant::Lfm3DFlash2, 16, 4, 4, 128, false, false, 16),
        ("opt_radix_g32", DFlashVariant::RadixArkDFlash2, 8, 4, 2, 128, true, false, 32),
        ("opt_redhat_g32", DFlashVariant::SpeculatorsDFlash2, 8, 4, 2, 256, false, false, 32),
        ("opt_granite_v1", DFlashVariant::SpeculatorsDFlashV1, 8, 4, 4, 128, true, true, 32),
    ];

    for &(tag, variant, block, nh, nkv, hd, causal, own_head, conv_g) in cases {
        let fx = build_synthetic_dflash_conv_g(
            tag,
            variant,
            2,
            256,
            512,
            nh,
            nkv,
            hd,
            block,
            Some(64),
            causal,
            variant != DFlashVariant::Lfm3DFlash2,
            320,
            if own_head { 192 } else { 320 },
            own_head,
            true,
            conv_g,
            0xA5A5_1234_5678_0000 ^ (conv_g as u64),
        );
        let loader = DFlashLoader::open(&fx.dir).unwrap();
        let cfg = loader.cfg().clone();
        let hs = cfg.hidden_size;
        let aux_dim = cfg.aux_dim();
        let mask_e =
            &fx.embed_f32[cfg.mask_token_id as usize * hs..(cfg.mask_token_id as usize + 1) * hs];

        let slab_layout = DFlashSlabLayout::compute(&cfg, own_head, false).unwrap();
        let mut weight_slab = vec![0u8; slab_layout.total_bytes];
        pack_dflash_weight_slab_into(&loader, mask_e, &slab_layout, false, 2, &mut weight_slab)
            .unwrap();
        let kv_layout = DFlashKvLayout::compute(&cfg, 64, true).unwrap();

        let mut rng = Rng(0x7777_8888);
        let aux_all: Vec<f32> = (0..18 * aux_dim).map(|_| rng.f32(1.0)).collect();
        let anchor = 7u32;
        let anchor_e = &fx.embed_f32[anchor as usize * hs..(anchor as usize + 1) * hs];
        let k_test = (block - 1).min(7);

        for hmx_sim in [false, true] {
            let mut base = EmuDFlash::spawn(
                hmx_sim,
                cfg.clone(),
                own_head,
                slab_layout.clone(),
                kv_layout,
                &weight_slab,
                &fx.lm_head_q4_bytes,
                fx.lm_head_sc_off,
                fx.lm_head_layout,
                32 * aux_dim * 4,
                DFLASH_HMX_MIN_B,
                DFlashHostSelector::from_loader(&loader, 2).unwrap(),
                loader.draft_to_target().map(|s| s.to_vec()),
            );
            base.opt1 = false;
            base.opt2 = false;
            base.ingest(0, 18, &aux_all, false);
            let (b_toks, _, b_hid, b_out) = base.draft(anchor, anchor_e, k_test, true);
            let (b_toks3, _, b_hid3, b_out3) = base.draft(anchor, anchor_e, 3, true);

            let mut opt2 = EmuDFlash::spawn(
                hmx_sim,
                cfg.clone(),
                own_head,
                slab_layout.clone(),
                kv_layout,
                &weight_slab,
                &fx.lm_head_q4_bytes,
                fx.lm_head_sc_off,
                fx.lm_head_layout,
                32 * aux_dim * 4,
                DFLASH_HMX_MIN_B,
                DFlashHostSelector::from_loader(&loader, 2).unwrap(),
                loader.draft_to_target().map(|s| s.to_vec()),
            );
            opt2.opt1 = false;
            opt2.opt2 = true;
            opt2.ingest(0, 18, &aux_all, false);
            let (o2_toks, _, o2_hid, o2_out) = opt2.draft(anchor, anchor_e, k_test, true);
            let (o2_toks3, _, o2_hid3, o2_out3) = opt2.draft(anchor, anchor_e, 3, true);

            assert_eq!(o2_toks, b_toks, "{tag} hmx={hmx_sim} opt2 tokens");
            assert_eq!(o2_toks3, b_toks3, "{tag} hmx={hmx_sim} opt2 k=3 tokens");
            assert_f32_bits_eq(&format!("{tag} hmx={hmx_sim} opt2 hid"), &o2_hid, &b_hid);
            assert_f32_bits_eq(&format!("{tag} hmx={hmx_sim} opt2 hid3"), &o2_hid3, &b_hid3);
            assert_eq!(o2_out.top_ids, b_out.top_ids, "{tag} hmx={hmx_sim} opt2 top_ids");
            assert_f32_bits_eq(
                &format!("{tag} hmx={hmx_sim} opt2 top_logits"),
                &o2_out.top_logits,
                &b_out.top_logits,
            );
            assert_f32_bits_eq(
                &format!("{tag} hmx={hmx_sim} opt2 top_mass"),
                &o2_out.top_mass,
                &b_out.top_mass,
            );
            assert_f32_bits_eq(&format!("{tag} hmx={hmx_sim} opt2 hp"), &o2_out.hp, &b_out.hp);
            assert_eq!(o2_out3.top_ids, b_out3.top_ids);

            let mut opt12 = EmuDFlash::spawn(
                hmx_sim,
                cfg.clone(),
                own_head,
                slab_layout.clone(),
                kv_layout,
                &weight_slab,
                &fx.lm_head_q4_bytes,
                fx.lm_head_sc_off,
                fx.lm_head_layout,
                32 * aux_dim * 4,
                DFLASH_HMX_MIN_B,
                DFlashHostSelector::from_loader(&loader, 2).unwrap(),
                loader.draft_to_target().map(|s| s.to_vec()),
            );
            opt12.opt1 = true;
            opt12.opt2 = true;
            opt12.ingest(0, 18, &aux_all, false);
            let (o12_toks, _, o12_hid, o12_out) = opt12.draft(anchor, anchor_e, k_test, true);
            let (o12_toks3, _, o12_hid3, o12_out3) = opt12.draft(anchor, anchor_e, 3, true);

            let (_, _, max_abs) = cosine_and_rel_rms(&o12_hid, &b_hid);
            let (_, _, max_abs3) = cosine_and_rel_rms(&o12_hid3, &b_hid3);
            assert!(
                max_abs < 1e-5 && max_abs3 < 1e-5,
                "{tag} hmx={hmx_sim} opt1+2 hidden drift: k={k_test} max_abs={max_abs} k=3 max_abs={max_abs3}"
            );
            if conv_g == 32 || !variant.is_v2() {
                assert_f32_bits_eq(&format!("{tag} hmx={hmx_sim} opt1+2 hid"), &o12_hid, &b_hid);
                assert_f32_bits_eq(&format!("{tag} hmx={hmx_sim} opt1+2 hid3"), &o12_hid3, &b_hid3);
                assert_eq!(o12_toks3, b_toks3, "{tag} hmx={hmx_sim} opt1+2 k=3 tokens");
                assert_eq!(o12_out3.top_ids, b_out3.top_ids);
                assert_f32_bits_eq(
                    &format!("{tag} hmx={hmx_sim} opt1+2 k=3 top_logits"),
                    &o12_out3.top_logits,
                    &b_out3.top_logits,
                );
            } else {
                println!(
                    "{tag} hmx={hmx_sim} group16 HVX conv vs scalar: hid max_abs={max_abs:.3e} k3_max_abs={max_abs3:.3e} toks_eq={} toks3_eq={}",
                    o12_toks == b_toks,
                    o12_toks3 == b_toks3
                );
                assert_eq!(o12_toks3, b_toks3, "{tag} hmx={hmx_sim} g16 k=3 tokens");
            }
            if !hmx_sim {
                assert_eq!(o12_toks, b_toks, "{tag} HVX opt1+2 tokens");
                assert_eq!(o12_out.top_ids, b_out.top_ids, "{tag} HVX opt1+2 top_ids");
            } else {
                assert_eq!(
                    format_dflash_path_mask(opt12.last_stats[15] as u32)
                        .split(',')
                        .find(|s| s.starts_with("h=")),
                    Some("h=hvx"),
                    "{tag} opt1 must keep k<=8 lm_head on HVX"
                );
            }
        }
    }
}

#[test]
fn dflash_opt3_udma_workers_fault_injection_and_no_leak() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let tmp = std::env::temp_dir();
    let pid = std::process::id();
    let src_path = tmp.join(format!("aegon_dflash_opt3_fault_{pid}.c"));
    let bin_path = tmp.join(format!("aegon_dflash_opt3_fault_{pid}"));

    let driver = r#"
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

#include "aegon_dsp_skel.c"

#define MAKE_SCALAR(method, n_in, n_out) \
    ((((uint32_t)(method) & 0x1fu) << 24) | (((uint32_t)(n_in) & 0xffu) << 16) | (((uint32_t)(n_out) & 0xffu) << 8))

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static uint32_t rng_u32(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(g_rng >> 32);
}

static void *xalloc128(size_t n) {
    void *p = NULL;
    size_t sz = (n + 127u) & ~(size_t)127u;
    if (posix_memalign(&p, 128u, sz) != 0 || !p) exit(90);
    memset(p, 0, sz);
    return p;
}

static void fill_f32(float *dst, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) {
        float u = ((float)(rng_u32() >> 8) / (float)(1u << 24)) * 2.0f - 1.0f;
        dst[i] = u * scale;
    }
}

static void fill_q4(uint8_t *qs, uint16_t *sc, uint32_t rows, uint32_t cols) {
    size_t qn = (size_t)rows * (cols >> 1);
    size_t sn = (size_t)rows * (cols >> 5);
    for (size_t i = 0; i < qn; i++) qs[i] = (uint8_t)(rng_u32() & 0xffu);
    static const uint16_t k_scales[4] = { 0x3400u, 0x3800u, 0x3000u, 0x2c00u };
    for (size_t i = 0; i < sn; i++) sc[i] = k_scales[rng_u32() & 3u];
}

static void reset_udma_sim(int32_t fail_after, int32_t fail_block) {
    __atomic_store_n(&g_hmx_udma_sim_fail_after, fail_after, __ATOMIC_RELEASE);
    __atomic_store_n(&g_hmx_udma_sim_fail_block, fail_block, __ATOMIC_RELEASE);
    __atomic_store_n(&g_udma_disabled, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_hmx_udma_tripped, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_hmx_udma_sim_used, 0u, __ATOMIC_RELEASE);
}

static void require_eq(const char *tag, const float *a, const float *b, size_t n) {
    if (memcmp(a, b, n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; i++) {
            uint32_t ua, ub;
            memcpy(&ua, &a[i], 4u);
            memcpy(&ub, &b[i], 4u);
            if (ua != ub) {
                fprintf(stderr, "%s: mismatch at %zu: %g (0x%08x) vs %g (0x%08x)\n",
                        tag, i, a[i], ua, b[i], ub);
                exit(10);
            }
        }
    }
}

int main(void) {
    uint32_t init_in[4] = { 4u, 8u * 1024u * 1024u, 0u, 1u };
    uint64_t init_out[6] = { 0, 0, 0, 0, 0, 0 };
    remote_arg init_args[2];
    init_args[0].buf.pv = init_in;  init_args[0].buf.nLen = sizeof(init_in);
    init_args[1].buf.pv = init_out; init_args[1].buf.nLen = sizeof(init_out);
    if (aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(2u, 1u, 1u), init_args) != 0 || !hmx_is_ready()) {
        fprintf(stderr, "init failed\n");
        return 1;
    }

    const uint32_t batch = 8u;
    const uint32_t hs = 512u;
    const uint32_t inter = 512u;

    float    *x       = (float *)xalloc128((size_t)batch * hs * 4u);
    uint8_t  *g_qs    = (uint8_t *)xalloc128((size_t)inter * (hs >> 1));
    uint16_t *g_sc    = (uint16_t *)xalloc128((size_t)inter * (hs >> 5) * 2u);
    uint8_t  *u_qs    = (uint8_t *)xalloc128((size_t)inter * (hs >> 1));
    uint16_t *u_sc    = (uint16_t *)xalloc128((size_t)inter * (hs >> 5) * 2u);
    uint8_t  *d_qs    = (uint8_t *)xalloc128((size_t)hs * (inter >> 1));
    uint16_t *d_sc    = (uint16_t *)xalloc128((size_t)hs * (inter >> 5) * 2u);
    float    *ref_g   = (float *)xalloc128((size_t)batch * inter * 4u);
    float    *got_g   = (float *)xalloc128((size_t)batch * inter * 4u);
    float    *ref_m   = (float *)xalloc128((size_t)batch * hs * 4u);
    float    *got_m   = (float *)xalloc128((size_t)batch * hs * 4u);
    float    *ref_ge  = (float *)xalloc128((size_t)batch * hs * 4u);
    float    *got_ge  = (float *)xalloc128((size_t)batch * hs * 4u);

    fill_f32(x, (size_t)batch * hs, 1.0f);
    fill_q4(g_qs, g_sc, inter, hs);
    fill_q4(u_qs, u_sc, inter, hs);
    fill_q4(d_qs, d_sc, hs, inter);

    uint32_t n_blocks = inter >> 5;
    for (uint32_t striped = 0u; striped <= 1u; striped++) {
        reset_udma_sim(-1, -1);
        hmx_prepare_act_f32(x, batch, hs);
        if (!dispatch_q4_hmx_gemm_b(g_qs, g_sc, inter, hs, batch, ref_g, striped)) return 2;
        if (g_hmx_udma_sim_used != 0u) return 3;

        reset_udma_sim(-1, -1);
        if (!dispatch_q4_hmx_gemm_b_udma(g_qs, g_sc, inter, hs, batch, got_g, striped)) return 4;
        uint32_t gemm_ops = g_hmx_udma_sim_used;
        if (gemm_ops < 3u || g_udma_disabled != 0u || g_hmx_udma_tripped != 0u) return 5;
        require_eq("gemm_udma_clean", got_g, ref_g, (size_t)batch * inter);

        int32_t fa_list[3] = { 0, -1, -1 };
        int32_t fb_list[3] = { -1, (int32_t)(n_blocks / 2u), (int32_t)(n_blocks - 1u) };
        for (int fi = 0; fi < 3; fi++) {
            reset_udma_sim(fa_list[fi], fb_list[fi]);
            memset(got_g, 0, (size_t)batch * inter * 4u);
            if (!dispatch_q4_hmx_gemm_b_udma(g_qs, g_sc, inter, hs, batch, got_g, striped)) return 6;
            if (!hmx_is_ready() || g_udma_disabled != 1u || g_hmx_udma_tripped != 1u) return 7;
            require_eq("gemm_udma_fault", got_g, ref_g, (size_t)batch * inter);
            uint32_t used_before = g_hmx_udma_sim_used;
            memset(got_g, 0, (size_t)batch * inter * 4u);
            if (!dispatch_q4_hmx_gemm_b_udma(g_qs, g_sc, inter, hs, batch, got_g, striped)) return 8;
            if (g_hmx_udma_sim_used != used_before) return 9;
            require_eq("gemm_udma_post_fault", got_g, ref_g, (size_t)batch * inter);
        }
    }

    reset_udma_sim(-1, -1);
    if (!dispatch_q4_hmx_fused_swiglu_mlp_b(
            x, g_qs, g_sc, 1u, u_qs, u_sc, 1u, d_qs, d_sc, 1u,
            hs, inter, batch, ref_m, NULL, NULL, NULL)) return 11;
    if (g_hmx_udma_sim_used != 0u) return 12;

    if (!dispatch_q4_hmx_fused_mlp_b(
            x, g_qs, g_sc, 1u, u_qs, u_sc, 1u, d_qs, d_sc, 1u,
            hs, inter, batch, ref_ge, NULL, NULL, NULL)) return 13;
    if (g_hmx_udma_sim_used != 0u) return 14;

    reset_udma_sim(-1, -1);
    if (!dispatch_q4_hmx_fused_swiglu_mlp_b_udma(
            x, g_qs, g_sc, 1u, u_qs, u_sc, 1u, d_qs, d_sc, 1u,
            hs, inter, batch, got_m, NULL, NULL, NULL)) return 15;
    uint32_t mlp_ops = g_hmx_udma_sim_used;
    uint32_t gu_blocks = inter >> 5;
    if (mlp_ops < gu_blocks || g_udma_disabled != 0u || g_hmx_udma_tripped != 0u) return 16;
    require_eq("mlp_udma_clean", got_m, ref_m, (size_t)batch * hs);

    int32_t mlp_fa[4] = { 0, -1, -1, (int32_t)(gu_blocks + 2u) };
    int32_t mlp_fb[4] = { -1, (int32_t)(gu_blocks / 2u), (int32_t)(gu_blocks - 1u), -1 };
    for (int fi = 0; fi < 4; fi++) {
        reset_udma_sim(mlp_fa[fi], mlp_fb[fi]);
        memset(got_m, 0, (size_t)batch * hs * 4u);
        if (!dispatch_q4_hmx_fused_swiglu_mlp_b_udma(
                x, g_qs, g_sc, 1u, u_qs, u_sc, 1u, d_qs, d_sc, 1u,
                hs, inter, batch, got_m, NULL, NULL, NULL)) return 17;
        if (!hmx_is_ready() || g_udma_disabled != 1u || g_hmx_udma_tripped != 1u) return 18;
        require_eq("mlp_udma_fault", got_m, ref_m, (size_t)batch * hs);
        uint32_t used_before = g_hmx_udma_sim_used;
        memset(got_m, 0, (size_t)batch * hs * 4u);
        if (!dispatch_q4_hmx_fused_swiglu_mlp_b_udma(
                x, g_qs, g_sc, 1u, u_qs, u_sc, 1u, d_qs, d_sc, 1u,
                hs, inter, batch, got_m, NULL, NULL, NULL)) return 19;
        if (g_hmx_udma_sim_used != used_before) return 20;
        require_eq("mlp_udma_post_fault", got_m, ref_m, (size_t)batch * hs);
    }

    reset_udma_sim(-1, -1);
    if (dispatch_q4_hmx_gemm_b_udma(g_qs, g_sc, 31u, hs, batch, got_g, 1u) != 0) return 21;
    if (g_hmx_next_use_udma != 0u) return 22;
    if (dispatch_q4_hmx_fused_swiglu_mlp_b_udma(
            x, g_qs, g_sc, 1u, u_qs, u_sc, 1u, d_qs, d_sc, 1u,
            128u, inter, batch, got_m, NULL, NULL, NULL) != 0) return 23;
    if (g_hmx_next_use_udma != 0u) return 24;
    hmx_prepare_act_f32(x, batch, hs);
    if (dispatch_q4_hmx_gemm_b_udma(g_qs, g_sc, inter, hs, batch + 1u, got_g, 1u) != 0) return 25;
    if (g_hmx_next_use_udma != 0u) return 26;

    memset(got_g, 0, (size_t)batch * inter * 4u);
    if (!dispatch_q4_hmx_gemm_b(g_qs, g_sc, inter, hs, batch, got_g, 1u)) return 27;
    if (g_hmx_udma_sim_used != 0u) return 28;
    require_eq("target_gemm_no_leak", got_g, ref_g, (size_t)batch * inter);

    memset(got_ge, 0, (size_t)batch * hs * 4u);
    if (!dispatch_q4_hmx_fused_mlp_b(
            x, g_qs, g_sc, 1u, u_qs, u_sc, 1u, d_qs, d_sc, 1u,
            hs, inter, batch, got_ge, NULL, NULL, NULL)) return 29;
    if (g_hmx_udma_sim_used != 0u) return 30;
    require_eq("target_geglu_no_leak", got_ge, ref_ge, (size_t)batch * hs);

    memset(got_m, 0, (size_t)batch * hs * 4u);
    if (!dispatch_q4_hmx_fused_swiglu_mlp_b(
            x, g_qs, g_sc, 1u, u_qs, u_sc, 1u, d_qs, d_sc, 1u,
            hs, inter, batch, got_m, NULL, NULL, NULL)) return 31;
    if (g_hmx_udma_sim_used != 0u) return 32;
    require_eq("target_swiglu_no_leak", got_m, ref_m, (size_t)batch * hs);

    aegon_dsp_skel_handle_invoke(1u, MAKE_SCALAR(5u, 0u, 0u), NULL);
    free(x); free(g_qs); free(g_sc); free(u_qs); free(u_sc); free(d_qs); free(d_sc);
    free(ref_g); free(got_g); free(ref_m); free(got_m); free(ref_ge); free(got_ge);
    return 0;
}
"#;
    std::fs::write(&src_path, driver).expect("write opt3 fault check driver");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let out = Command::new(&cc)
        .args([
            "-O0",
            "-DAEGON_HMX_HOST_SIM=1",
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
        .args(["-lpthread", "-lm"])
        .output()
        .expect("compile opt3 fault check");
    let _ = std::fs::remove_file(&src_path);
    assert!(
        out.status.success(),
        "compile opt3 fault check failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let run = Command::new(&bin_path).output().expect("run opt3 fault check");
    let _ = std::fs::remove_file(&bin_path);
    assert!(
        run.status.success(),
        "opt3 fault/no-leak check failed (code {:?}):\n{}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn dflash_opt3_all_fixtures_bit_identical_and_e2e_fault_fallback() {
    if std::env::var("AEGON_DFLASH_OPT3").is_err() {
        assert!(!DFlashHexagonConfig::default().opt3);
    }

    let assert_f32_bits_eq = |label: &str, a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}: bit diff at [{i}]: {x} ({:#010x}) vs {y} ({:#010x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    };

    let cases: &[(&str, DFlashVariant, usize, usize, usize, usize, bool, bool, usize)] = &[
        ("opt3_lfm3_g16", DFlashVariant::Lfm3DFlash2, 16, 4, 4, 128, false, false, 16),
        ("opt3_radix_g32", DFlashVariant::RadixArkDFlash2, 8, 4, 2, 128, true, false, 32),
        ("opt3_redhat_g32", DFlashVariant::SpeculatorsDFlash2, 8, 4, 2, 256, false, false, 32),
        ("opt3_granite_v1", DFlashVariant::SpeculatorsDFlashV1, 8, 4, 4, 128, true, true, 32),
    ];

    for &(tag, variant, block, nh, nkv, hd, causal, own_head, conv_g) in cases {
        let fx = build_synthetic_dflash_conv_g(
            tag,
            variant,
            2,
            256,
            512,
            nh,
            nkv,
            hd,
            block,
            Some(64),
            causal,
            variant != DFlashVariant::Lfm3DFlash2,
            320,
            if own_head { 192 } else { 320 },
            own_head,
            true,
            conv_g,
            0x3333_4444_5555_0000 ^ (conv_g as u64),
        );
        let loader = DFlashLoader::open(&fx.dir).unwrap();
        let cfg = loader.cfg().clone();
        let hs = cfg.hidden_size;
        let aux_dim = cfg.aux_dim();
        let mask_e =
            &fx.embed_f32[cfg.mask_token_id as usize * hs..(cfg.mask_token_id as usize + 1) * hs];

        let slab_layout = DFlashSlabLayout::compute(&cfg, own_head, false).unwrap();
        let mut weight_slab = vec![0u8; slab_layout.total_bytes];
        pack_dflash_weight_slab_into(&loader, mask_e, &slab_layout, false, 2, &mut weight_slab)
            .unwrap();
        let kv_layout = DFlashKvLayout::compute(&cfg, 64, true).unwrap();

        let mut rng = Rng(0xCAFE_BABE);
        let aux_all: Vec<f32> = (0..18 * aux_dim).map(|_| rng.f32(1.0)).collect();
        let anchor = 7u32;
        let anchor_e = &fx.embed_f32[anchor as usize * hs..(anchor as usize + 1) * hs];
        let k_test = block - 1;

        let mut emu = EmuDFlash::spawn(
            true,
            cfg.clone(),
            own_head,
            slab_layout,
            kv_layout,
            &weight_slab,
            &fx.lm_head_q4_bytes,
            fx.lm_head_sc_off,
            fx.lm_head_layout,
            32 * aux_dim * 4,
            DFLASH_HMX_MIN_B,
            DFlashHostSelector::from_loader(&loader, 2).unwrap(),
            loader.draft_to_target().map(|s| s.to_vec()),
        );
        emu.opt3 = true;
        emu.arm_udma_fail(-1);
        emu.ingest(0, 18, &aux_all, false);
        let (used_ingest, _, _) = emu.query_udma_sim();
        assert_eq!(used_ingest, 0, "{tag}: OPT3 must not run during ingest");

        emu.opt3 = false;
        let (t0, _, h0, o0) = emu.draft(anchor, anchor_e, k_test, true);
        let m0 = emu.last_stats[15] as u32;
        let (used0, _, _) = emu.query_udma_sim();
        assert_eq!(used0, 0, "{tag}: OPT3=0 must not touch UDMA staging");
        assert_eq!(m0 & DFLASH_PATH_HMX_UDMA, 0);

        emu.opt3 = true;
        let (t1, _, h1, o1) = emu.draft(anchor, anchor_e, k_test, true);
        let m1 = emu.last_stats[15] as u32;
        let (used1, tripped1, disabled1) = emu.query_udma_sim();
        assert!(used1 > 0, "{tag}: OPT3=1 must run UDMA staged workers");
        assert_eq!(tripped1, 0);
        assert_eq!(disabled1, 0);
        assert_ne!(m1 & DFLASH_PATH_HMX_UDMA, 0);
        assert_eq!(m1 & DFLASH_PATH_UDMA_TRIPPED, 0);
        assert!(format_dflash_path_mask(m1).contains("hmx_udma=1"));
        assert_eq!(t1, t0, "{tag}: OPT3 tokens differ");
        assert_f32_bits_eq(&format!("{tag} OPT3 hid"), &h1, &h0);
        assert_eq!(o1.top_ids, o0.top_ids);
        assert_f32_bits_eq(&format!("{tag} OPT3 top_logits"), &o1.top_logits, &o0.top_logits);
        assert_f32_bits_eq(&format!("{tag} OPT3 top_mass"), &o1.top_mass, &o0.top_mass);
        assert_f32_bits_eq(&format!("{tag} OPT3 hp"), &o1.hp, &o0.hp);

        if tag == "opt3_lfm3_g16" {
            emu.arm_udma_fail(3);
            let (tf, _, hf, of) = emu.draft(anchor, anchor_e, k_test, true);
            let mf = emu.last_stats[15] as u32;
            let (usedf, trippedf, disabledf) = emu.query_udma_sim();
            assert!(usedf > 0 && trippedf == 1 && disabledf == 1);
            assert_eq!(of.hmx_fallback, 0);
            assert_ne!(mf & DFLASH_PATH_UDMA_TRIPPED, 0);
            assert!(format_dflash_path_mask(mf).contains("udma_trip=1"));
            assert_eq!(tf, t0);
            assert_f32_bits_eq("lfm3 OPT3 fault hid", &hf, &h0);
            assert_eq!(of.top_ids, o0.top_ids);
        }
    }
}

fn read_st_i32(st: &SafetensorsFile, name: &str) -> Vec<u32> {
    let (info, raw) = st.tensor_bytes(name).unwrap();
    match info.dtype {
        SafetensorDtype::I32 => raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32)
            .collect(),
        SafetensorDtype::I64 => raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32)
            .collect(),
        other => panic!("unexpected dtype {other:?} for {name}"),
    }
}

fn read_st_f32(st: &SafetensorsFile, name: &str) -> Vec<f32> {
    let (info, raw) = st.tensor_bytes(name).unwrap();
    assert_eq!(info.dtype, SafetensorDtype::F32);
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn eval_rollout_horizons<F>(
    prompt_len: usize,
    seq: &[u32],
    horizons: &[usize],
    mut draft_at: F,
) -> Vec<(usize, usize, f64)>
where
    F: FnMut(usize, u32) -> Vec<u32>,
{
    let mut cache: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut out = Vec::with_capacity(horizons.len());
    for &k in horizons {
        let mut p = prompt_len;
        let mut full_toks = 0usize;
        let mut full_rounds = 0usize;
        while p + 1 < seq.len() {
            let chain = match cache.entry(p) {
                Entry::Occupied(e) => e.into_mut(),
                Entry::Vacant(e) => {
                    let c = draft_at(p, seq[p]);
                    e.insert(c)
                }
            };
            let take = k.min(chain.len()).min(seq.len() - 1 - p);
            let mut acc = 0usize;
            for i in 0..take {
                if chain[i] == seq[p + 1 + i] {
                    acc += 1;
                } else {
                    break;
                }
            }
            if p + 1 + k < seq.len() {
                full_toks += acc + 1;
                full_rounds += 1;
            }
            p += acc + 1;
        }
        let tpr = full_toks as f64 / full_rounds.max(1) as f64;
        out.push((full_toks, full_rounds, tpr));
    }
    out
}

fn eval_frozen_rounds_horizons(
    seq: &[u32],
    round_p: &[u32],
    chains: &[Vec<u32>],
    horizons: &[usize],
) -> Vec<(usize, usize)> {
    let mut out = vec![(0usize, 0usize); horizons.len()];
    for (idx, &p_u32) in round_p.iter().enumerate() {
        let p = p_u32 as usize;
        let chain = &chains[idx];
        for (hi, &k) in horizons.iter().enumerate() {
            if p + 1 + k >= seq.len() {
                continue;
            }
            let take = k.min(chain.len()).min(seq.len() - 1 - p);
            let mut acc = 0usize;
            for i in 0..take {
                if chain[i] == seq[p + 1 + i] {
                    acc += 1;
                } else {
                    break;
                }
            }
            out[hi].0 += acc + 1;
            out[hi].1 += 1;
        }
    }
    out
}

#[test]
#[ignore]
fn real_lfm3_q4_vs_q4mse_and_memory_report() {
    let lfm3_draft = Path::new("/srv/code/aegon/.local/models/hf/LFM3-1.7B-DFlash2");
    let radix_draft = Path::new("/srv/data/models/aegon/hf/Qwen4-35B-A3B-Dflash2");
    let redhat_draft = Path::new("/srv/data/models/aegon/hf/Qwen4-35B-A3B-speculator.dflash2");
    let granite_draft = Path::new("/srv/code/aegon/.local/models/hf/granite-4.2-3b-speculator.dflash");
    let lfm3_pack = Path::new("/srv/code/aegon/.local/models/lfm3-1.7b-q4.aegon");
    let lfm3_hf = Path::new("/srv/code/aegon/.local/models/hf/LFM3-1.7B");
    let ref_dir = Path::new("/srv/code/aegon/.local/missions/dflash2/ref");

    for (label, dir, win) in [
        ("LFM3-1.7B-DFlash2 (win=512)", lfm3_draft, Some(512usize)),
        ("LFM3-1.7B-DFlash2 (win=2048)", lfm3_draft, Some(2048usize)),
        ("Qwen4-RadixArk (win=2048)", radix_draft, None),
        ("Qwen4-RedHatAI (win=2048)", redhat_draft, None),
        ("Granite-4.2-3B-v1 (win=2048)", granite_draft, None),
    ] {
        if dir.is_dir() {
            let l = DFlashLoader::open(dir).unwrap();
            let rq8 = estimate_dflash_dsp_memory(l.cfg(), l.has_draft_lm_head(), false, win, true)
                .unwrap();
            let rfp = estimate_dflash_dsp_memory(l.cfg(), l.has_draft_lm_head(), false, win, false)
                .unwrap();
            let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
            println!(
                "MEM {:28}: slab={:6.2} MiB  kv_q8={:5.2} MiB (fp16={:5.2} MiB)  total_dsp_va={:6.2} MiB  host_sel_q8={:6.2} MiB  reused_head={:6.2} MiB",
                label,
                mib(rq8.weight_slab_bytes),
                mib(rq8.kv_buf_bytes),
                mib(rfp.kv_buf_bytes),
                mib(rq8.total_dsp_va_bytes),
                mib(rq8.host_selector_bytes),
                mib(rq8.reused_target_lm_head_bytes),
            );
        }
    }

    let fixtures = [
        ("prose", ref_dir.join("lfm3_prose.safetensors")),
        ("code", ref_dir.join("lfm3_code.safetensors")),
        ("maths", ref_dir.join("lfm3_maths.safetensors")),
        ("quote", ref_dir.join("lfm3_quote.safetensors")),
    ];
    let loaded_fix: Vec<(&str, usize, Vec<u32>, Vec<f32>)> = fixtures
        .iter()
        .map(|(lbl, p)| {
            let st = SafetensorsFile::open(p).unwrap();
            let prompt_ids = read_st_i32(&st, "prompt_ids");
            let seq_ids = read_st_i32(&st, "seq_ids");
            let taps = read_st_f32(&st, "taps");
            (*lbl, prompt_ids.len(), seq_ids, taps)
        })
        .collect();

    let loader = DFlashLoader::open(lfm3_draft).unwrap();
    let aux_dim = loader.cfg().aux_dim();
    let horizons = [3usize, 5, 7, 15];

    for (head_label, head_path) in [("bf16-head", lfm3_hf), ("q4-pack-head", lfm3_pack)] {
        for fmt in [DFlashQuantFormat::Q4G32, DFlashQuantFormat::Q4G32Mse] {
            let head = if head_path.is_dir() {
                DSparkTargetHead::from_hf_dir(head_path).unwrap()
            } else {
                DSparkTargetHead::from_weight_source(WeightSource::open(head_path).unwrap())
            };
            let mut cpu = DFlashCpuDrafter::from_loader(&loader, head, fmt, 4096, 16).unwrap();
            let mut agg = vec![(0usize, 0usize); horizons.len()];
            for (_lbl, p_len, seq, taps) in &loaded_fix {
                cpu.reset();
                let res = eval_rollout_horizons(*p_len, seq, &horizons, |pos, anchor| {
                    if cpu.ctx_len() > pos {
                        cpu.rollback(pos);
                    }
                    while cpu.ctx_len() < pos {
                        let cur = cpu.ctx_len();
                        let chunk = (pos - cur).min(64);
                        cpu.on_aux_chunk(
                            cur,
                            chunk,
                            AuxHiddenChunk::HostF32(&taps[cur * aux_dim..(cur + chunk) * aux_dim]),
                        )
                        .unwrap();
                    }
                    let mut toks = Vec::new();
                    let mut conf = Vec::new();
                    cpu.draft(anchor, 15, &mut toks, &mut conf).unwrap();
                    toks
                });
                for (i, &(t, r, _)) in res.iter().enumerate() {
                    agg[i].0 += t;
                    agg[i].1 += r;
                }
            }
            let summary: Vec<String> = agg
                .iter()
                .enumerate()
                .map(|(i, &(t, r))| format!("k={}={:.3}({}/{})", horizons[i], t as f64 / r as f64, t, r))
                .collect();
            println!(
                "CPU {:12} {:7}: {}",
                head_label,
                fmt.as_str(),
                summary.join("  ")
            );
        }
    }
}

#[test]
#[ignore]
fn real_lfm3_dflash2_emulator() {
    let lfm3_draft = Path::new("/srv/code/aegon/.local/models/hf/LFM3-1.7B-DFlash2");
    let lfm3_pack = Path::new("/srv/code/aegon/.local/models/lfm3-1.7b-q4.aegon");
    let ref_dir = Path::new("/srv/code/aegon/.local/missions/dflash2/ref");
    let mse_q4 = std::env::var("AEGON_DFLASH_MSE_Q4")
        .map(|v| v != "0")
        .unwrap_or(false);
    let qtag = if mse_q4 { "q4mse" } else { "q4" };
    let full_rollout = std::env::var("AEGON_DFLASH_FULL_ROLLOUT")
        .map(|v| v == "1")
        .unwrap_or(false);

    let fixtures = [
        ("prose", ref_dir.join("lfm3_prose.safetensors")),
        ("code", ref_dir.join("lfm3_code.safetensors")),
        ("maths", ref_dir.join("lfm3_maths.safetensors")),
        ("quote", ref_dir.join("lfm3_quote.safetensors")),
    ];
    let loaded_fix: Vec<(&str, usize, Vec<u32>, Vec<f32>, Vec<u32>, Vec<u32>)> = fixtures
        .iter()
        .map(|(lbl, p)| {
            let st = SafetensorsFile::open(p).unwrap();
            let prompt_ids = read_st_i32(&st, "prompt_ids");
            let seq_ids = read_st_i32(&st, "seq_ids");
            let taps = read_st_f32(&st, "taps");
            let round_p = read_st_i32(&st, "round_positions");
            let round_chains = read_st_i32(&st, "round_chain_greedy");
            (*lbl, prompt_ids.len(), seq_ids, taps, round_p, round_chains)
        })
        .collect();

    let loader = DFlashLoader::open(lfm3_draft).unwrap();
    let cfg = loader.cfg().clone();
    let hs = cfg.hidden_size;
    let aux_dim = cfg.aux_dim();
    let horizons = [3usize, 5, 7, 15];

    let ws = WeightSource::open(lfm3_pack).unwrap();
    let mut mask_e = vec![0.0f32; hs];
    ws.lookup_row_f32("token_embd.weight", cfg.mask_token_id as usize, &mut mask_e)
        .unwrap();
    let lm_sz = ws.q4_soa_size_bytes("token_embd.weight").unwrap();
    let mut lm_bytes = vec![0u8; lm_sz];
    ws.write_matrix_as_q4_soa("token_embd.weight", &mut lm_bytes)
        .unwrap();
    let lm_sc_off = q4_g32_scales_offset(cfg.vocab_size, hs) as u32;
    let q_stride = hs / 2;
    stripe_q4_g32_in_place(&mut lm_bytes[..cfg.vocab_size * q_stride], cfg.vocab_size, hs);

    let slab_layout = DFlashSlabLayout::compute(&cfg, false, false).unwrap();
    let kv_layout = DFlashKvLayout::compute(&cfg, 512, true).unwrap();
    let mut weight_slab = vec![0u8; slab_layout.total_bytes];
    pack_dflash_weight_slab_into(&loader, &mask_e, &slab_layout, mse_q4, 16, &mut weight_slab)
        .unwrap();

    let cpu_head = DSparkTargetHead::from_weight_source(WeightSource::open(lfm3_pack).unwrap());
    let cpu_fmt = if mse_q4 {
        DFlashQuantFormat::Q4G32Mse
    } else {
        DFlashQuantFormat::Q4G32
    };
    let mut cpu = DFlashCpuDrafter::from_loader(&loader, cpu_head, cpu_fmt, 4096, 16).unwrap();

    for hmx_sim in [false, true] {
        let etag = if hmx_sim { "HMX" } else { "HVX" };
        let sel = DFlashHostSelector::from_loader(&loader, 16).unwrap();
        let mut emu = EmuDFlash::spawn_fast(
            hmx_sim,
            cfg.clone(),
            false,
            slab_layout.clone(),
            kv_layout,
            &weight_slab,
            &lm_bytes,
            lm_sc_off,
            DFLASH_LM_HEAD_STRIPED,
            32 * aux_dim * 4,
            DFLASH_HMX_MIN_B,
            sel,
            None,
        );

        let mut exact_vs_cpu = 0usize;
        let mut tok_match_vs_cpu = 0usize;
        let mut exact_vs_f32 = 0usize;
        let mut tok_match_vs_f32 = 0usize;
        let mut total_rounds = 0usize;
        let mut min_cos = 1.0f64;
        let mut max_rel_rms = 0.0f64;
        let mut hmx_ran_total = 0u64;
        let mut hmx_fb_total = 0u64;
        let mut emu_frozen = vec![(0usize, 0usize); horizons.len()];
        let mut cpu_frozen = vec![(0usize, 0usize); horizons.len()];
        let mut f32_frozen = vec![(0usize, 0usize); horizons.len()];

        for (_lbl, _p_len, seq, taps, round_p, ref_chains) in &loaded_fix {
            emu.reset();
            cpu.reset();
            let mut emu_chains = Vec::with_capacity(round_p.len());
            let mut cpu_chains = Vec::with_capacity(round_p.len());
            let mut ref_chain_vecs = Vec::with_capacity(round_p.len());
            for (ri, &p_u32) in round_p.iter().enumerate() {
                let p = p_u32 as usize;
                let t0 = std::time::Instant::now();
                if emu.ctx_len < p {
                    let cur = emu.ctx_len;
                    emu.ingest(cur, p - cur, &taps[cur * aux_dim..p * aux_dim], true);
                }
                if cpu.ctx_len() < p {
                    let cur = cpu.ctx_len();
                    let mut c = cur;
                    while c < p {
                        let ch = (p - c).min(64);
                        cpu.on_aux_chunk(
                            c,
                            ch,
                            AuxHiddenChunk::HostF32(&taps[c * aux_dim..(c + ch) * aux_dim]),
                        )
                        .unwrap();
                        c += ch;
                    }
                }
                let anchor = seq[p];
                let mut anc_e = vec![0.0f32; hs];
                ws.lookup_row_f32("token_embd.weight", anchor as usize, &mut anc_e)
                    .unwrap();
                let (e_toks, _, e_hid, e_out) = emu.draft(anchor, &anc_e, 15, true);
                if total_rounds == 0 {
                    eprintln!("EMU {etag} LFM3 round 0 took {:.2}s", t0.elapsed().as_secs_f64());
                }
                if hmx_sim && ri == 0 {
                    emu.opt3 = true;
                    emu.arm_udma_fail(-1);
                    let (o3_toks, _, o3_hid, o3_out) = emu.draft(anchor, &anc_e, 15, true);
                    let (used, tripped, disabled) = emu.query_udma_sim();
                    emu.opt3 = false;
                    assert!(used > 0 && tripped == 0 && disabled == 0);
                    assert_eq!(o3_toks, e_toks);
                    assert_eq!(o3_out.top_ids, e_out.top_ids);
                    assert!(o3_hid.iter().zip(&e_hid).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
                let c_det = cpu.draft_detailed(anchor, 15).unwrap();
                let ref_ch = &ref_chains[ri * 15..(ri + 1) * 15];
                let (cos, rel_rms, _) = cosine_and_rel_rms(&e_hid, &c_det.hidden);
                min_cos = min_cos.min(cos);
                max_rel_rms = max_rel_rms.max(rel_rms);
                if e_toks == c_det.tokens {
                    exact_vs_cpu += 1;
                }
                if e_toks.as_slice() == ref_ch {
                    exact_vs_f32 += 1;
                }
                for (&a, &b) in e_toks.iter().zip(c_det.tokens.iter()) {
                    if a == b {
                        tok_match_vs_cpu += 1;
                    }
                }
                for (&a, &b) in e_toks.iter().zip(ref_ch.iter()) {
                    if a == b {
                        tok_match_vs_f32 += 1;
                    }
                }
                emu_chains.push(e_toks);
                cpu_chains.push(c_det.tokens);
                ref_chain_vecs.push(ref_ch.to_vec());
                total_rounds += 1;
                hmx_ran_total += e_out.hmx_ran as u64;
                hmx_fb_total += e_out.hmx_fallback as u64;
            }
            for (i, &(t, r)) in eval_frozen_rounds_horizons(seq, round_p, &emu_chains, &horizons)
                .iter()
                .enumerate()
            {
                emu_frozen[i].0 += t;
                emu_frozen[i].1 += r;
            }
            for (i, &(t, r)) in eval_frozen_rounds_horizons(seq, round_p, &cpu_chains, &horizons)
                .iter()
                .enumerate()
            {
                cpu_frozen[i].0 += t;
                cpu_frozen[i].1 += r;
            }
            for (i, &(t, r)) in eval_frozen_rounds_horizons(seq, round_p, &ref_chain_vecs, &horizons)
                .iter()
                .enumerate()
            {
                f32_frozen[i].0 += t;
                f32_frozen[i].1 += r;
            }
        }
        let fmt_agg = |a: &[(usize, usize)]| -> String {
            a.iter()
                .enumerate()
                .map(|(i, &(t, r))| format!("k={}={:.3}({}/{})", horizons[i], t as f64 / r.max(1) as f64, t, r))
                .collect::<Vec<_>>()
                .join("  ")
        };
        println!(
            "EMU LFM3 {etag} {qtag:5} 24-rounds: vs_cpu chain={exact_vs_cpu}/{total_rounds} tok={tok_match_vs_cpu}/{} | vs_f32 chain={exact_vs_f32}/{total_rounds} tok={tok_match_vs_f32}/{} | min_cos={min_cos:.5} max_rel_rms={max_rel_rms:.4} hmx={hmx_ran_total}/fb={hmx_fb_total}",
            total_rounds * 15,
            total_rounds * 15,
        );
        println!("  24-round TPR EMU({etag}): {}", fmt_agg(&emu_frozen));
        println!("  24-round TPR CPU({qtag}): {}", fmt_agg(&cpu_frozen));
        println!("  24-round TPR F32(ref): {}", fmt_agg(&f32_frozen));
        assert!(min_cos > 0.99, "unexpected hidden divergence on real LFM3");
        if hmx_sim {
            assert!(hmx_ran_total > 0 && hmx_fb_total == 0);
        }

        if full_rollout {
            let mut agg = vec![(0usize, 0usize); horizons.len()];
            for (_lbl, p_len, seq, taps, _, _) in &loaded_fix {
                emu.reset();
                let res = eval_rollout_horizons(*p_len, seq, &horizons, |pos, anchor| {
                    if emu.ctx_len > pos {
                        emu.rollback(pos);
                    }
                    if emu.ctx_len < pos {
                        let cur = emu.ctx_len;
                        emu.ingest(cur, pos - cur, &taps[cur * aux_dim..pos * aux_dim], true);
                    }
                    let mut anc_e = vec![0.0f32; hs];
                    ws.lookup_row_f32("token_embd.weight", anchor as usize, &mut anc_e)
                        .unwrap();
                    let (toks, _, _, _) = emu.draft(anchor, &anc_e, 15, false);
                    toks
                });
                for (i, &(t, r, _)) in res.iter().enumerate() {
                    agg[i].0 += t;
                    agg[i].1 += r;
                }
            }
            println!("  FULL rollout EMU({etag}): {}", fmt_agg(&agg));
        }
    }
}

#[test]
#[ignore]
fn real_qwen4_radixark_and_granite_emulator() {
    let ref_dir = Path::new("/srv/code/aegon/.local/missions/dflash2/ref");
    let mse_q4 = std::env::var("AEGON_DFLASH_MSE_Q4")
        .map(|v| v != "0")
        .unwrap_or(false);
    let qtag = if mse_q4 { "q4mse" } else { "q4" };
    let cpu_fmt = if mse_q4 {
        DFlashQuantFormat::Q4G32Mse
    } else {
        DFlashQuantFormat::Q4G32
    };

    let radix_draft = Path::new("/srv/data/models/aegon/hf/Qwen4-35B-A3B-Dflash2");
    let qwen4_pack = Path::new("/srv/code/aegon/.local/models/qwen4-35b-a3b-q2g64-a4k.aegon");
    if radix_draft.is_dir() && qwen4_pack.is_file() {
        let loader = DFlashLoader::open(radix_draft).unwrap();
        let cfg = loader.cfg().clone();
        let hs = cfg.hidden_size;
        let aux_dim = cfg.aux_dim();
        let ws = WeightSource::open(qwen4_pack).unwrap();
        let mut mask_e = vec![0.0f32; hs];
        ws.lookup_row_f32("token_embd.weight", cfg.mask_token_id as usize, &mut mask_e)
            .unwrap();
        let lm_sz = ws.q4_soa_size_bytes("output.weight").unwrap();
        let mut lm_bytes = vec![0u8; lm_sz];
        ws.write_matrix_as_q4_soa("output.weight", &mut lm_bytes)
            .unwrap();
        let lm_sc_off = q4_g32_scales_offset(cfg.vocab_size, hs) as u32;

        let slab_layout = DFlashSlabLayout::compute(&cfg, false, false).unwrap();
        let kv_layout = DFlashKvLayout::compute(&cfg, 2048, true).unwrap();
        let mut weight_slab = vec![0u8; slab_layout.total_bytes];
        pack_dflash_weight_slab_into(&loader, &mask_e, &slab_layout, mse_q4, 16, &mut weight_slab)
            .unwrap();

        let cpu_head = DSparkTargetHead::from_weight_source(WeightSource::open(qwen4_pack).unwrap());
        let mut cpu = DFlashCpuDrafter::from_loader(&loader, cpu_head, cpu_fmt, 4096, 16).unwrap();

        let fix_paths = [
            ref_dir.join("qwen4_radixark_prose_1.safetensors"),
            ref_dir.join("qwen4_radixark_code_1.safetensors"),
        ];
        for hmx_sim in [false, true] {
            let etag = if hmx_sim { "HMX" } else { "HVX" };
            let sel = DFlashHostSelector::from_loader(&loader, 16).unwrap();
            let mut emu = EmuDFlash::spawn_fast(
                hmx_sim,
                cfg.clone(),
                false,
                slab_layout.clone(),
                kv_layout,
                &weight_slab,
                &lm_bytes,
                lm_sc_off,
                DFLASH_LM_HEAD_PLAIN,
                32 * aux_dim * 4,
                DFLASH_HMX_MIN_B,
                sel,
                None,
            );
            let mut exact_cpu = 0usize;
            let mut tok_cpu = 0usize;
            let mut exact_f32 = 0usize;
            let mut tok_f32 = 0usize;
            let mut rounds = 0usize;
            let mut min_cos = 1.0f64;
            let mut max_rel_rms = 0.0f64;
            let mut hmx_ran = 0u64;
            let mut hmx_fb = 0u64;

            for fp in &fix_paths {
                let st = SafetensorsFile::open(fp).unwrap();
                let seq = read_st_i32(&st, "seq_ids");
                let taps = read_st_f32(&st, "taps");
                let round_p = read_st_i32(&st, "round_positions");
                let ref_chains = read_st_i32(&st, "round_chain_greedy");
                emu.reset();
                cpu.reset();
                for (ri, &p_u32) in round_p.iter().enumerate() {
                    let p = p_u32 as usize;
                    let t0 = std::time::Instant::now();
                    if emu.ctx_len < p {
                        let cur = emu.ctx_len;
                        emu.ingest(cur, p - cur, &taps[cur * aux_dim..p * aux_dim], true);
                    }
                    if cpu.ctx_len() < p {
                        let cur = cpu.ctx_len();
                        let mut c = cur;
                        while c < p {
                            let ch = (p - c).min(64);
                            cpu.on_aux_chunk(
                                c,
                                ch,
                                AuxHiddenChunk::HostF32(&taps[c * aux_dim..(c + ch) * aux_dim]),
                            )
                            .unwrap();
                            c += ch;
                        }
                    }
                    let anchor = seq[p];
                    let mut anc_e = vec![0.0f32; hs];
                    ws.lookup_row_f32("token_embd.weight", anchor as usize, &mut anc_e)
                        .unwrap();
                    let (e_toks, _, e_hid, e_out) = emu.draft(anchor, &anc_e, 7, true);
                    if rounds == 0 {
                        eprintln!("EMU {etag} RadixArk round 0 took {:.2}s", t0.elapsed().as_secs_f64());
                        let (e_k3, _, _, _) = emu.draft(anchor, &anc_e, 3, false);
                        assert_eq!(e_k3, &e_toks[..3], "RadixArk causal k=3 must match k=7 prefix");
                    }
                    if hmx_sim && ri == 0 {
                        emu.opt3 = true;
                        emu.arm_udma_fail(-1);
                        let (o3_toks, _, o3_hid, o3_out) = emu.draft(anchor, &anc_e, 7, true);
                        let (used, tripped, disabled) = emu.query_udma_sim();
                        emu.opt3 = false;
                        assert!(used > 0 && tripped == 0 && disabled == 0);
                        assert_eq!(o3_toks, e_toks);
                        assert_eq!(o3_out.top_ids, e_out.top_ids);
                        assert!(o3_hid.iter().zip(&e_hid).all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                    let c_det = cpu.draft_detailed(anchor, 7).unwrap();
                    let ref_ch = &ref_chains[ri * 7..(ri + 1) * 7];
                    let (cos, rel_rms, _) = cosine_and_rel_rms(&e_hid, &c_det.hidden);
                    min_cos = min_cos.min(cos);
                    max_rel_rms = max_rel_rms.max(rel_rms);
                    if e_toks == c_det.tokens {
                        exact_cpu += 1;
                    }
                    if e_toks.as_slice() == ref_ch {
                        exact_f32 += 1;
                    }
                    for (&a, &b) in e_toks.iter().zip(c_det.tokens.iter()) {
                        if a == b {
                            tok_cpu += 1;
                        }
                    }
                    for (&a, &b) in e_toks.iter().zip(ref_ch.iter()) {
                        if a == b {
                            tok_f32 += 1;
                        }
                    }
                    rounds += 1;
                    hmx_ran += e_out.hmx_ran as u64;
                    hmx_fb += e_out.hmx_fallback as u64;
                }
            }
            println!(
                "EMU RadixArk {etag} {qtag:5} 12-rounds: vs_cpu chain={exact_cpu}/{rounds} tok={tok_cpu}/{} | vs_f32 chain={exact_f32}/{rounds} tok={tok_f32}/{} | min_cos={min_cos:.5} max_rel_rms={max_rel_rms:.4} hmx={hmx_ran}/fb={hmx_fb}",
                rounds * 7,
                rounds * 7,
            );
            assert!(min_cos > 0.99, "unexpected hidden divergence on real RadixArk");
            if hmx_sim {
                assert!(hmx_ran > 0 && hmx_fb == 0);
            }
        }
    }

    let granite_draft = Path::new("/srv/code/aegon/.local/models/hf/granite-4.2-3b-speculator.dflash");
    let granite_pack = Path::new("/srv/code/aegon/.local/models/granite-4.2-3b-q4.aegon");
    if granite_draft.is_dir() && granite_pack.is_file() {
        let loader = DFlashLoader::open(granite_draft).unwrap();
        let cfg = loader.cfg().clone();
        let hs = cfg.hidden_size;
        let aux_dim = cfg.aux_dim();
        let ws = WeightSource::open(granite_pack).unwrap();
        let mut mask_e = vec![0.0f32; hs];
        ws.lookup_row_f32("token_embd.weight", cfg.mask_token_id as usize, &mut mask_e)
            .unwrap();

        let has_own_head = loader.has_draft_lm_head();
        let slab_layout = DFlashSlabLayout::compute(&cfg, has_own_head, false).unwrap();
        let kv_layout = DFlashKvLayout::compute(&cfg, 2048, true).unwrap();
        let mut weight_slab = vec![0u8; slab_layout.total_bytes];
        pack_dflash_weight_slab_into(&loader, &mask_e, &slab_layout, mse_q4, 16, &mut weight_slab)
            .unwrap();

        let cpu_head = DSparkTargetHead::from_weight_source(WeightSource::open(granite_pack).unwrap());
        let mut cpu = DFlashCpuDrafter::from_loader(&loader, cpu_head, cpu_fmt, 4096, 16).unwrap();

        let fix_paths = [
            ref_dir.join("granite_prose_1.safetensors"),
            ref_dir.join("granite_code_1.safetensors"),
        ];
        for hmx_sim in [false, true] {
            let etag = if hmx_sim { "HMX" } else { "HVX" };
            let mut emu = EmuDFlash::spawn_fast(
                hmx_sim,
                cfg.clone(),
                has_own_head,
                slab_layout.clone(),
                kv_layout,
                &weight_slab,
                &[],
                0,
                DFLASH_LM_HEAD_STRIPED,
                32 * aux_dim * 4,
                DFLASH_HMX_MIN_B,
                None,
                loader.draft_to_target().map(|s| s.to_vec()),
            );
            let mut exact_cpu = 0usize;
            let mut tok_cpu = 0usize;
            let mut exact_f32 = 0usize;
            let mut tok_f32 = 0usize;
            let mut rounds = 0usize;
            let mut min_cos = 1.0f64;
            let mut max_rel_rms = 0.0f64;
            let mut hmx_ran = 0u64;
            let mut hmx_fb = 0u64;

            for fp in &fix_paths {
                let st = SafetensorsFile::open(fp).unwrap();
                let seq = read_st_i32(&st, "seq_ids");
                let taps = read_st_f32(&st, "taps");
                let round_p = read_st_i32(&st, "round_positions");
                let ref_chains = read_st_i32(&st, "round_chain_target_ids");
                emu.reset();
                cpu.reset();
                for (ri, &p_u32) in round_p.iter().enumerate() {
                    let p = p_u32 as usize;
                    let t0 = std::time::Instant::now();
                    if emu.ctx_len < p {
                        let cur = emu.ctx_len;
                        emu.ingest(cur, p - cur, &taps[cur * aux_dim..p * aux_dim], true);
                    }
                    if cpu.ctx_len() < p {
                        let cur = cpu.ctx_len();
                        let mut c = cur;
                        while c < p {
                            let ch = (p - c).min(64);
                            cpu.on_aux_chunk(
                                c,
                                ch,
                                AuxHiddenChunk::HostF32(&taps[c * aux_dim..(c + ch) * aux_dim]),
                            )
                            .unwrap();
                            c += ch;
                        }
                    }
                    let anchor = seq[p];
                    let mut anc_e = vec![0.0f32; hs];
                    ws.lookup_row_f32("token_embd.weight", anchor as usize, &mut anc_e)
                        .unwrap();
                    let (e_toks, _, e_hid, e_out) = emu.draft(anchor, &anc_e, 15, true);
                    if rounds == 0 {
                        eprintln!("EMU {etag} Granite round 0 took {:.2}s", t0.elapsed().as_secs_f64());
                        let (e_k3, _, _, _) = emu.draft(anchor, &anc_e, 3, false);
                        assert_eq!(e_k3, &e_toks[..3], "Granite causal k=3 must match k=15 prefix");
                    }
                    if hmx_sim && ri == 0 {
                        emu.opt3 = true;
                        emu.arm_udma_fail(-1);
                        let (o3_toks, _, o3_hid, o3_out) = emu.draft(anchor, &anc_e, 15, true);
                        let (used, tripped, disabled) = emu.query_udma_sim();
                        emu.opt3 = false;
                        assert!(used > 0 && tripped == 0 && disabled == 0);
                        assert_eq!(o3_toks, e_toks);
                        assert_eq!(o3_out.top_ids, e_out.top_ids);
                        assert!(o3_hid.iter().zip(&e_hid).all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                    let c_det = cpu.draft_detailed(anchor, 15).unwrap();
                    let ref_ch = &ref_chains[ri * 15..(ri + 1) * 15];
                    let (cos, rel_rms, _) = cosine_and_rel_rms(&e_hid, &c_det.hidden);
                    min_cos = min_cos.min(cos);
                    max_rel_rms = max_rel_rms.max(rel_rms);
                    if e_toks == c_det.tokens {
                        exact_cpu += 1;
                    }
                    if e_toks.as_slice() == ref_ch {
                        exact_f32 += 1;
                    }
                    for (&a, &b) in e_toks.iter().zip(c_det.tokens.iter()) {
                        if a == b {
                            tok_cpu += 1;
                        }
                    }
                    for (&a, &b) in e_toks.iter().zip(ref_ch.iter()) {
                        if a == b {
                            tok_f32 += 1;
                        }
                    }
                    rounds += 1;
                    hmx_ran += e_out.hmx_ran as u64;
                    hmx_fb += e_out.hmx_fallback as u64;
                }
            }
            println!(
                "EMU Granite {etag} {qtag:5} 12-rounds: vs_cpu chain={exact_cpu}/{rounds} tok={tok_cpu}/{} | vs_f32 chain={exact_f32}/{rounds} tok={tok_f32}/{} | min_cos={min_cos:.5} max_rel_rms={max_rel_rms:.4} hmx={hmx_ran}/fb={hmx_fb}",
                rounds * 15,
                rounds * 15,
            );
            assert!(min_cos > 0.99, "unexpected hidden divergence on real Granite");
            if hmx_sim {
                assert!(hmx_ran > 0 && hmx_fb == 0);
            }
        }
    }
}

#[test]
#[ignore]
fn real_lfm3_option4_block_truncation_cpu() {
    let lfm3_draft = Path::new("/srv/code/aegon/.local/models/hf/LFM3-1.7B-DFlash2");
    let lfm3_pack = Path::new("/srv/code/aegon/.local/models/lfm3-1.7b-q4.aegon");
    let ref_dir = Path::new("/srv/code/aegon/.local/missions/dflash2/ref");
    let orig_cfg_txt = std::fs::read_to_string(lfm3_draft.join("config.json")).unwrap();
    let fixtures = [
        ("prose", ref_dir.join("lfm3_prose.safetensors")),
        ("code", ref_dir.join("lfm3_code.safetensors")),
        ("maths", ref_dir.join("lfm3_maths.safetensors")),
        ("quote", ref_dir.join("lfm3_quote.safetensors")),
    ];
    let loaded_fix: Vec<(&str, usize, Vec<u32>, Vec<f32>)> = fixtures
        .iter()
        .map(|(lbl, p)| {
            let st = SafetensorsFile::open(p).unwrap();
            let prompt_ids = read_st_i32(&st, "prompt_ids");
            let seq_ids = read_st_i32(&st, "seq_ids");
            let taps = read_st_f32(&st, "taps");
            (*lbl, prompt_ids.len(), seq_ids, taps)
        })
        .collect();

    let run_rollout_for = |draft_dir: &Path, horizons: &[usize]| -> Vec<(usize, usize)> {
        let loader = DFlashLoader::open(draft_dir).unwrap();
        let aux_dim = loader.cfg().aux_dim();
        let max_k = *horizons.iter().max().unwrap();
        let head = DSparkTargetHead::from_weight_source(WeightSource::open(lfm3_pack).unwrap());
        let mut cpu =
            DFlashCpuDrafter::from_loader(&loader, head, DFlashQuantFormat::Q4G32, 4096, 16)
                .unwrap();
        let mut agg = vec![(0usize, 0usize); horizons.len()];
        for (_lbl, p_len, seq, taps) in &loaded_fix {
            cpu.reset();
            let res = eval_rollout_horizons(*p_len, seq, horizons, |pos, anchor| {
                if cpu.ctx_len() > pos {
                    cpu.rollback(pos);
                }
                while cpu.ctx_len() < pos {
                    let cur = cpu.ctx_len();
                    let chunk = (pos - cur).min(64);
                    cpu.on_aux_chunk(
                        cur,
                        chunk,
                        AuxHiddenChunk::HostF32(&taps[cur * aux_dim..(cur + chunk) * aux_dim]),
                    )
                    .unwrap();
                }
                let mut toks = Vec::new();
                let mut conf = Vec::new();
                cpu.draft(anchor, max_k, &mut toks, &mut conf).unwrap();
                toks
            });
            for (i, &(t, r, _)) in res.iter().enumerate() {
                agg[i].0 += t;
                agg[i].1 += r;
            }
        }
        agg
    };

    let ks = [3usize, 5, 7];
    let base_res = run_rollout_for(lfm3_draft, &ks);
    for (idx, &k) in ks.iter().enumerate() {
        let (base_t, base_r) = base_res[idx];
        let base_tpr = base_t as f64 / base_r as f64;
        let trunc_b = 1 + k;
        let tmp_dir = std::env::temp_dir().join(format!(
            "aegon_lfm3_opt4_b{trunc_b}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let patched = orig_cfg_txt
            .replace("\"block_size\": 16", &format!("\"block_size\": {trunc_b}"))
            .replace("\"prediction_tokens\": 15", &format!("\"prediction_tokens\": {k}"));
        assert_ne!(patched, orig_cfg_txt, "failed to patch block_size in LFM3 config.json");
        std::fs::write(tmp_dir.join("config.json"), patched).unwrap();
        for entry in std::fs::read_dir(lfm3_draft).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name();
            if name != "config.json" {
                std::os::unix::fs::symlink(entry.path(), tmp_dir.join(&name)).unwrap();
            }
        }
        let (tr_t, tr_r) = run_rollout_for(&tmp_dir, &[k])[0];
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let tr_tpr = tr_t as f64 / tr_r as f64;
        let rel_pct = ((tr_tpr - base_tpr) / base_tpr) * 100.0;
        println!(
            "OPT4 LFM3 CPU Q4 k={k}: full(B=16)={base_tpr:.3} ({base_t}/{base_r}) vs trunc(B={trunc_b})={tr_tpr:.3} ({tr_t}/{tr_r})  delta={rel_pct:+.2}%"
        );
    }
}
