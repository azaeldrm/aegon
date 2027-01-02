use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use aegon_core::fitq::{
    FitqMatrixPackInput, fitq_code_by_id, pack_fitq_expert_record_from_parts,
    pack_fitq_matrix_record, run_fitq_expert_record_a8,
};
use aegon_core::format::align_up;
use aegon_hexagon::fastrpc::{RemoteArg, RemoteBuf, remote_scalars_make};

const RTLD_NOW: c_int = 2;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 0x02;
const MAP_ANONYMOUS: c_int = 0x20;
const MAP_32BIT: c_int = 0x40;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

const Q4_PREFILL_MAX_B: usize = 32;
const Q4P_FLAG_FITQ: u32 = 1 << 13;
const Q4P_FLAG_FITQ_SHARED_GU: u32 = 1 << 14;
const Q4P_FLAG_DIRECT_ACCUM: u32 = 1 << 15;
const Q4P_FLAG_DSP_SYNC_GROUPS: u32 = 1 << 16;
const HMX_TILE_BYTES: usize = 2048;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

type FnSkelInvoke = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> c_int;
type FnHmxOpen = unsafe extern "C" fn(u32);
type FnHmxClose = unsafe extern "C" fn();
type FnExpandCompare = unsafe extern "C" fn(*const u8, u32, u32, u32, *mut u8, *mut u8) -> u32;
type FnRunGemmAb =
    unsafe extern "C" fn(*const f32, *const f32, *const f32, *mut f32, *mut f32, u32, u32, u32, u32);
type FnRunConvSiluB =
    unsafe extern "C" fn(*const f32, *mut f32, *mut f32, *mut f32, u32, u32, u32, u32);
type FnRunMoeBatch =
    unsafe extern "C" fn(*const Cq4PrefillDesc, *const Cq4ExpGroup, *const f32, *mut f32, *mut f32) -> i32;
type FnRunMoeDirectBatch = unsafe extern "C" fn(
    *const Cq4PrefillDesc,
    *const Cq4ExpGroup,
    u32,
    *const f32,
    *mut f32,
) -> i32;
type FnRunFitqHmxDirect = unsafe extern "C" fn(
    *const u8,
    u32,
    *const u16,
    *const u8,
    u32,
    u32,
    u32,
    u32,
    *const f32,
    *mut f32,
) -> i32;
type FnRunHmxF32Gemm =
    unsafe extern "C" fn(*const f32, *const f32, u32, u32, u32, *mut f32) -> i32;

struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    cap: usize,
}

impl AlignedBuf {
    fn alloc_low32(len: usize) -> Self {
        let cap = align_up(len.max(4096) as u64, 4096) as usize;
        // SAFETY: anonymous private MAP_32BIT mapping returns zeroed page-aligned low-4GB memory.
        let p = unsafe {
            mmap(
                std::ptr::null_mut(),
                cap,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
                -1,
                0,
            )
        };
        assert_ne!(p, MAP_FAILED, "mmap(MAP_32BIT, {cap}) failed");
        let addr = p as usize;
        assert!(addr != 0 && addr + cap <= u32::MAX as usize);
        Self {
            ptr: p.cast(),
            len,
            cap,
        }
    }
    fn from_bytes(src: &[u8]) -> Self {
        let mut b = Self::alloc_low32(src.len());
        b.as_mut_slice().copy_from_slice(src);
        b
    }
    fn zeroed(len: usize) -> Self {
        Self::alloc_low32(len)
    }
    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr owns `cap >= len` uniquely borrowed bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: ptr and cap came from mmap in alloc_low32.
            unsafe {
                let _ = munmap(self.ptr.cast(), self.cap);
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Cq4LayerDesc {
    words: [u32; 78],
}
impl Default for Cq4LayerDesc {
    fn default() -> Self {
        Self { words: [0; 78] }
    }
}
const _: () = assert!(std::mem::size_of::<Cq4LayerDesc>() == 312);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Cq4PrefillDesc {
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
    layer: Cq4LayerDesc,
}
const _: () = assert!(std::mem::size_of::<Cq4PrefillDesc>() == 372);

#[repr(C)]
#[derive(Clone, Copy)]
struct Cq4ExpGroup {
    exp_dsp_va: u32,
    n_toks: u32,
    tok_idx: [u8; Q4_PREFILL_MAX_B],
    tok_k: [u8; Q4_PREFILL_MAX_B],
    tok_w: [f32; Q4_PREFILL_MAX_B],
}
impl Default for Cq4ExpGroup {
    fn default() -> Self {
        Self {
            exp_dsp_va: 0,
            n_toks: 0,
            tok_idx: [0; Q4_PREFILL_MAX_B],
            tok_k: [0; Q4_PREFILL_MAX_B],
            tok_w: [0.0; Q4_PREFILL_MAX_B],
        }
    }
}
const _: () = assert!(std::mem::size_of::<Cq4ExpGroup>() == 200);

struct HostSim {
    handle: *mut c_void,
    so_path: PathBuf,
    wrapper_path: PathBuf,
    _invoke: FnSkelInvoke,
    hmx_open: FnHmxOpen,
    hmx_close: FnHmxClose,
    expand_cmp: FnExpandCompare,
    run_gemm_ab: FnRunGemmAb,
    run_conv_silu_b: FnRunConvSiluB,
    run_moe_batch: FnRunMoeBatch,
    run_moe_direct_batch: FnRunMoeDirectBatch,
    run_fitq_hmx_direct: FnRunFitqHmxDirect,
    run_hmx_f32_gemm: FnRunHmxF32Gemm,
    lock: Mutex<()>,
}

unsafe impl Send for HostSim {}
unsafe impl Sync for HostSim {}

impl Drop for HostSim {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle is owned exclusively by this HostSim.
            unsafe {
                let _ = dlclose(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
        let _ = std::fs::remove_file(&self.so_path);
        let _ = std::fs::remove_file(&self.wrapper_path);
    }
}

fn build_host_sim() -> HostSim {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let pid = std::process::id();
    let wrapper_path = std::env::temp_dir().join(format!("aegon_fitq_hmx_wrap_{pid}.c"));
    let so_path = std::env::temp_dir().join(format!("libaegon_fitq_hmx_{pid}.so"));
    let wrapper_src = r#"#include "aegon_dsp_skel.c"
__attribute__((visibility("default")))
void test_hmx_open(uint32_t flags) {
    hmx_open(flags);
}
__attribute__((visibility("default")))
void test_hmx_close(void) {
    hmx_close();
}
__attribute__((visibility("default")))
uint32_t test_expand_fitq_grp512_vs_ref(
    const uint8_t *rec,
    uint32_t rows,
    uint32_t cols,
    uint32_t g_k,
    uint8_t *out_ref,
    uint8_t *out_new
) {
    const fitq_matrix_hdr_t *hdr = (const fitq_matrix_hdr_t *)rec;
    const uint32_t *words = (const uint32_t *)rec;
    const uint32_t *streams = words + hdr->streams_off_w;
    uint32_t code_id = hdr->code_id;
    uint32_t w_words = g_fitq_codes[code_id].words_per_tile;
    uint32_t kt0 = g_k * 2u;
    int16_t cx2 = g_fitq_centre_x2[code_id];
    uint16_t hws = f32_to_f16_bits(0.5f * fitq_f32_from_bits(hdr->unit_bits));
    static hmx_thr_scratch_t scr __attribute__((aligned(128)));
    static HVX_Vector q_kt_scr[64] __attribute__((aligned(128)));
    HVX_Vector *ref_v = (HVX_Vector *)out_ref;
    for (uint32_t rb = 0u; rb < 16u; rb++) {
        hmx_expand_fitq_32rows_kchunk(
            ref_v + (size_t)rb * 16u, rec, rb * 32u, cols, g_k * 32u, 32u, &scr
        );
    }
    const HVX_Vector *grp_st = (const HVX_Vector *)streams;
    hmx_expand_fitq_grp512_k32(
        code_id,
        grp_st + (size_t)kt0 * w_words,
        grp_st + (size_t)(kt0 + 1u) * w_words,
        w_words, cx2, hws, 16u, 16u, q_kt_scr, (HVX_Vector *)out_new
    );
    uint32_t diffs = 0u;
    size_t n_bytes = 16u * HMX_TILE_BYTES;
    for (size_t i = 0u; i < n_bytes; i++) {
        if (out_ref[i] != out_new[i]) diffs++;
    }
    return diffs;
}
__attribute__((visibility("default")))
void test_run_gemm_ab(
    const float *w_alpha,
    const float *w_beta,
    const float *x_b,
    float *alpha_out,
    float *beta_out,
    uint32_t n_vh,
    uint32_t hs,
    uint32_t batch,
    uint32_t out_stride
) {
    g_ctx.job_kind = JOB_KIND_F32_GEMM_AB_B;
    g_ctx.f32_ab_job.w_alpha = w_alpha;
    g_ctx.f32_ab_job.w_beta = w_beta;
    g_ctx.f32_ab_job.x_b = x_b;
    g_ctx.f32_ab_job.alpha_out = alpha_out;
    g_ctx.f32_ab_job.beta_out = beta_out;
    g_ctx.f32_ab_job.n_vh = n_vh;
    g_ctx.f32_ab_job.hs = hs;
    g_ctx.f32_ab_job.batch = batch;
    g_ctx.f32_ab_job.out_stride = out_stride;
    dispatch_current_job();
}
__attribute__((visibility("default")))
void test_run_conv_silu_b(
    const float *w,
    float *hist,
    float *qkv_b,
    float *snap_base,
    uint32_t dim,
    uint32_t stride,
    uint32_t batch,
    uint32_t snap_stride
) {
    g_ctx.job_kind = JOB_KIND_CONV_SILU_B;
    g_ctx.conv_job.qkv_in = NULL;
    g_ctx.conv_job.conv_w = w;
    g_ctx.conv_job.conv_hist = hist;
    g_ctx.conv_job.conv_out = qkv_b;
    g_ctx.conv_job.qkv_dim = dim;
    g_ctx.conv_job.qkv_stride = stride;
    g_ctx.conv_job.batch = batch;
    g_ctx.conv_job.snap_conv_base = snap_base;
    g_ctx.conv_job.snap_conv_stride_f32 = snap_stride;
    dispatch_current_job();
}
__attribute__((visibility("default")))
int test_run_fitq_moe_batch(
    const qwen4_prefill_desc_t *D,
    const qwen4_exp_group_t *groups,
    const float *mixed_in,
    float *out_exp,
    float *out_w
) {
    uint32_t batch = D->batch;
    uint32_t hs = D->hs;
    uint32_t top_k = D->top_k;
    size_t mixed_bytes = q4p_align128((size_t)batch * hs * 4u);
    size_t a8_stride = fitq_a8_tok_stride(hs);
    size_t a8_bytes = q4p_align128((size_t)batch * a8_stride);
    float *mixed_p = (float *)(g_prefill_l2 + 0u);
    uint8_t *a8_p = g_prefill_l2 + mixed_bytes;
    __builtin_memcpy(mixed_p, mixed_in, (size_t)batch * hs * 4u);
    __builtin_memset(g_q4p_exp_w, 0, sizeof(g_q4p_exp_w));
    g_q4p_fitq_a8_ready = 0u;
    q4p_layout_t lay;
    __builtin_memset(&lay, 0, sizeof(lay));
    lay.mixed_in_b = mixed_p;
    lay.q2g_table = a8_p;
    lay.scratch_off = mixed_bytes + a8_bytes;
    uint64_t total_pairs = 0u;
    int rc = q4p_run_moe_group_batch_into(D, groups, &total_pairs, &lay);
    if (rc != 0) return rc;
    size_t exp_out_off = lay.scratch_off;
    if (D->op_code == 4u) {
        uint32_t shared_gu = (D->flags & Q4P_FLAG_FITQ_SHARED_GU) != 0u;
        exp_out_off += shared_gu ? q4p_align128((size_t)batch * a8_stride) : q4p_align128((size_t)batch * hs * 4u);
    }
    const float *exp_out = (const float *)(g_prefill_l2 + exp_out_off);
    __builtin_memcpy(out_exp, exp_out, (size_t)batch * top_k * hs * 4u);
    if (out_w) {
        for (uint32_t t = 0u; t < batch; t++) {
            for (uint32_t k = 0u; k < top_k; k++) {
                out_w[(size_t)t * top_k + k] = g_q4p_exp_w[t][k];
            }
        }
    }
    return 0;
}
__attribute__((visibility("default")))
int test_run_fitq_direct_batch(
    const qwen4_prefill_desc_t *D,
    const qwen4_exp_group_t *groups,
    uint32_t n_groups,
    const float *mixed_in,
    float *shexp_io
) {
    uint32_t batch = D->batch;
    uint32_t hs = D->hs;
    size_t shexp_bytes = q4p_align128((size_t)batch * hs * 4u);
    size_t mixed_bytes = q4p_align128((size_t)batch * hs * 4u);
    size_t a8_stride = fitq_a8_tok_stride(hs);
    size_t a8_bytes = q4p_align128((size_t)batch * a8_stride);
    float *shexp_p = (float *)(g_prefill_l2 + 0u);
    float *mixed_p = (float *)(g_prefill_l2 + shexp_bytes);
    uint8_t *a8_p = g_prefill_l2 + shexp_bytes + mixed_bytes;
    __builtin_memcpy(shexp_p, shexp_io, (size_t)batch * hs * 4u);
    __builtin_memcpy(mixed_p, mixed_in, (size_t)batch * hs * 4u);
    g_q4p_fitq_a8_ready = 0u;
    q4p_layout_t lay;
    __builtin_memset(&lay, 0, sizeof(lay));
    lay.shexp_out_b = shexp_p;
    lay.mixed_in_b = mixed_p;
    lay.q2g_table = a8_p;
    lay.scratch_off = shexp_bytes + mixed_bytes + a8_bytes;
    qwen4_prefill_desc_t dd = *D;
    dd.n_groups = n_groups;
    uint64_t total_pairs = 0u;
    int rc = q4p_run_moe_group_batch_into(&dd, groups, &total_pairs, &lay);
    if (rc != 0) return rc;
    __builtin_memcpy(shexp_io, shexp_p, (size_t)batch * hs * 4u);
    return 0;
}
__attribute__((visibility("default")))
int test_run_fitq_hmx_direct(
    const uint8_t *rec,
    uint32_t valid,
    const uint16_t *tok_idx,
    const uint8_t *tok_k,
    uint32_t top_k,
    uint32_t hs,
    uint32_t inter,
    uint32_t shared_gu,
    const float *mixed_in_b,
    float *exp_out_b
) {
    if (!hmx_fitq_moe_ready() || !hmx_fitq_moe_eligible(rec, hs, inter)) return -1;
    if (!hmx_ensure_locked()) return -2;
    fitq_run_expert_blob_hmx(
        rec, valid, tok_idx, tok_k, NULL, top_k, hs, inter, shared_gu, NULL, mixed_in_b, exp_out_b, NULL
    );
    hmx_release_op_lock();
    return 0;
}
__attribute__((visibility("default")))
int test_run_hmx_f32_gemm(
    const float *w_f32,
    const float *x_f32,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    float *out
) {
    hmx_invalidate_act_cache();
    if (!hmx_f32_eligible(rows, cols, batch)) return 0;
    return dispatch_hmx_f32_gemm_b(w_f32, x_f32, rows, cols, batch, out);
}
"#;
    std::fs::write(&wrapper_path, wrapper_src).unwrap();
    let status = Command::new("cc")
        .args([
            "-O0",
            "-g",
            "-shared",
            "-fPIC",
            "-pthread",
            "-DAEGON_HMX_HOST_SIM=1",
            "-I",
            dsp_dir.to_str().unwrap(),
            wrapper_path.to_str().unwrap(),
            "-o",
            so_path.to_str().unwrap(),
            "-lm",
        ])
        .status()
        .expect("cc failed");
    assert!(status.success(), "failed to build host-sim .so");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    // SAFETY: newly compiled host-sim shared library path is valid and exists.
    let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
    assert!(!handle.is_null(), "dlopen failed");

    let load_sym = |name: &str| -> *mut c_void {
        let cs = CString::new(name).unwrap();
        // SAFETY: handle is valid and loaded.
        let p = unsafe { dlsym(handle, cs.as_ptr()) };
        assert!(!p.is_null(), "missing symbol {name}");
        p
    };

    let (
        invoke,
        hmx_open,
        hmx_close,
        expand_cmp,
        run_gemm_ab,
        run_conv_silu_b,
        run_moe_batch,
        run_moe_direct_batch,
        run_fitq_hmx_direct,
        run_hmx_f32_gemm,
    ) =
        // SAFETY: symbol signatures match wrapper definitions above.
        unsafe {
            (
            std::mem::transmute::<*mut c_void, FnSkelInvoke>(load_sym(
                "aegon_dsp_skel_handle_invoke",
            )),
            std::mem::transmute::<*mut c_void, FnHmxOpen>(load_sym("test_hmx_open")),
            std::mem::transmute::<*mut c_void, FnHmxClose>(load_sym("test_hmx_close")),
            std::mem::transmute::<*mut c_void, FnExpandCompare>(load_sym(
                "test_expand_fitq_grp512_vs_ref",
            )),
            std::mem::transmute::<*mut c_void, FnRunGemmAb>(load_sym("test_run_gemm_ab")),
            std::mem::transmute::<*mut c_void, FnRunConvSiluB>(load_sym("test_run_conv_silu_b")),
            std::mem::transmute::<*mut c_void, FnRunMoeBatch>(load_sym("test_run_fitq_moe_batch")),
            std::mem::transmute::<*mut c_void, FnRunMoeDirectBatch>(load_sym(
                "test_run_fitq_direct_batch",
            )),
            std::mem::transmute::<*mut c_void, FnRunFitqHmxDirect>(load_sym(
                "test_run_fitq_hmx_direct",
            )),
            std::mem::transmute::<*mut c_void, FnRunHmxF32Gemm>(load_sym(
                "test_run_hmx_f32_gemm",
            )),
        )
    };

    let mut init_in = [4u32, 8u32 * 1024 * 1024, 0u32, 1u32];
    let mut init_out = [0u64; 6];
    let mut pra = [
        RemoteArg {
            buf: RemoteBuf {
                pv: init_in.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(&init_in),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: init_out.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(&init_out),
            },
        },
    ];
    // SAFETY: remote method 2 initializes context with 4 threads and 8 MiB VTCM.
    let rc_init = unsafe { invoke(1, remote_scalars_make(2, 1, 1), pra.as_mut_ptr()) };
    assert_eq!(rc_init, 0, "op_init failed: {rc_init}");

    HostSim {
        handle,
        so_path,
        wrapper_path,
        _invoke: invoke,
        hmx_open,
        hmx_close,
        expand_cmp,
        run_gemm_ab,
        run_conv_silu_b,
        run_moe_batch,
        run_moe_direct_batch,
        run_fitq_hmx_direct,
        run_hmx_f32_gemm,
        lock: Mutex::new(()),
    }
}

fn host_sim() -> &'static HostSim {
    static SIM: OnceLock<HostSim> = OnceLock::new();
    SIM.get_or_init(build_host_sim)
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn sign_words(&mut self, n: usize) -> Vec<u32> {
        let nw = n.div_ceil(32);
        (0..nw).map(|_| self.next_u64() as u32).collect()
    }
}

fn make_vec(rng: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| rng.f32(scale)).collect()
}

fn rel_l2(got: &[f32], refv: &[f32]) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &b) in got.iter().zip(refv.iter()) {
        let d = (a - b) as f64;
        num += d * d;
        den += (b as f64) * (b as f64);
    }
    if den == 0.0 {
        num.sqrt() as f32
    } else {
        (num / den).sqrt() as f32
    }
}

fn max_abs(got: &[f32], refv: &[f32]) -> f32 {
    got.iter()
        .zip(refv.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn as_bytes_slice<T>(slice: &[T]) -> &[u8] {
    // SAFETY: T is plain repr(C) data with no drop glue.
    unsafe {
        std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
    }
}

fn make_streams(rng: &mut Rng, rows: usize, cols: usize, code_id: u8) -> (Vec<u8>, f32, Vec<f32>) {
    let spec = fitq_code_by_id(code_id).unwrap();
    let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
    let mut b = Vec::with_capacity(nw * 4);
    for _ in 0..nw {
        b.extend_from_slice(&(rng.next_u64() as u32).to_le_bytes());
    }
    let c_eff = spec.centre.max(1.0);
    let sr_scale = 1.0f32 / c_eff;
    let s_row: Vec<f32> = (0..rows)
        .map(|_| sr_scale * (0.5 + 0.5 * ((rng.next_u64() & 255) as f32 / 255.0)))
        .collect();
    (b, 0.0625f32, s_row)
}

fn make_expert_with_gu_signs(
    rng: &mut Rng,
    hs: usize,
    inter: usize,
    code_id: u8,
    rot_in: usize,
    rot_out: usize,
    shared_gu_in_signs: Option<&[u32]>,
) -> Vec<u8> {
    let (gu_raw, gu_unit, gu_sr) = make_streams(rng, 2 * inter, hs, code_id);
    let (dn_raw, dn_unit, dn_sr) = make_streams(rng, hs, inter, code_id);
    let own_gu_is = (rot_in > 1 && shared_gu_in_signs.is_none()).then(|| rng.sign_words(hs));
    let gu_is = shared_gu_in_signs.or(own_gu_is.as_deref());
    let gu_os = (rot_out > 1).then(|| rng.sign_words(2 * inter));
    let dn_is = (rot_in > 1).then(|| rng.sign_words(inter));
    let dn_os = (rot_out > 1).then(|| rng.sign_words(hs));
    pack_fitq_expert_record_from_parts(
        hs,
        inter,
        &FitqMatrixPackInput {
            code_id,
            rot_in,
            rot_out,
            unit: gu_unit,
            streams_or_u8: &gu_raw,
            s_row: &gu_sr,
            out_signs_words: gu_os.as_deref(),
            in_signs_words: gu_is,
        },
        &FitqMatrixPackInput {
            code_id,
            rot_in,
            rot_out,
            unit: dn_unit,
            streams_or_u8: &dn_raw,
            s_row: &dn_sr,
            out_signs_words: dn_os.as_deref(),
            in_signs_words: dn_is.as_deref(),
        },
    )
    .unwrap()
    .0
}

fn make_expert(
    rng: &mut Rng,
    hs: usize,
    inter: usize,
    code_id: u8,
    rot_in: usize,
    rot_out: usize,
) -> Vec<u8> {
    make_expert_with_gu_signs(rng, hs, inter, code_id, rot_in, rot_out, None)
}

#[test]
fn fitq_hmx_expander_grp512_bit_exact_all_codes() {
    let sim = host_sim();
    let _guard = sim.lock.lock().unwrap();
    let rows = 512usize;
    let cols = 128usize;
    let mut rng = Rng(0x1234_5678_9abc_def0);

    for code_id in 0..15u8 {
        let code = fitq_code_by_id(code_id).unwrap();
        let (raw, unit, s_row) = make_streams(&mut rng, rows, cols, code_id);
        let in_signs = rng.sign_words(cols);
        let (rec, _) = pack_fitq_matrix_record(
            rows,
            cols,
            &FitqMatrixPackInput {
                code_id,
                rot_in: 128,
                rot_out: 1,
                unit,
                streams_or_u8: &raw,
                s_row: &s_row,
                out_signs_words: None,
                in_signs_words: Some(&in_signs),
            },
        )
        .unwrap();
        let rec_buf = AlignedBuf::from_bytes(&rec);
        let mut out_ref = AlignedBuf::zeroed(16 * HMX_TILE_BYTES);
        let mut out_new = AlignedBuf::zeroed(16 * HMX_TILE_BYTES);
        for g_k in 0..(cols / 32) {
            // SAFETY: buffers are aligned and sized to 16 HMX tiles.
            let diffs = unsafe {
                (sim.expand_cmp)(
                    rec_buf.as_ptr(),
                    rows as u32,
                    cols as u32,
                    g_k as u32,
                    out_ref.as_mut_ptr(),
                    out_new.as_mut_ptr(),
                )
            };
            assert_eq!(
                diffs, 0,
                "code_id={code_id} ({}) g_k={g_k}: {diffs} mismatched bytes",
                code.name
            );
        }
    }
}

#[test]
fn fitq_hmx_routed_experts_match_hvx_and_cpu() {
    let sim = host_sim();
    let _guard = sim.lock.lock().unwrap();
    let hs = 256usize;
    let inter = 128usize;
    let top_k = 1usize;
    let mut rng = Rng(0xCAFE_BABE_1234_5678);

    let cases: &[(u8, usize, usize, u32)] = &[
        (0, 1, 1, 0),
        (1, 1, 2, 0),
        (2, 1, 7, 0),
        (3, 1, 8, 1),
        (4, 16, 16, 1),
        (5, 1, 32, 0),
        (6, 16, 32, 1),
        (7, 1, 16, 0),
        (8, 1, 16, 1),
        (9, 16, 16, 0),
        (10, 1, 16, 1),
        (11, 1, 16, 0),
        (12, 1, 16, 1),
        (13, 16, 16, 0),
        (14, 1, 32, 1),
    ];

    for &(code_id, rot_out, m, shared_gu) in cases {
        let code = fitq_code_by_id(code_id).unwrap();
        let rec = make_expert(&mut rng, hs, inter, code_id, 128, rot_out);
        let rec_buf = AlignedBuf::from_bytes(&rec);
        let x_in = make_vec(&mut rng, m * hs, 0.4);
        let mut grp = Cq4ExpGroup {
            exp_dsp_va: rec_buf.as_ptr() as u32,
            n_toks: m as u32,
            ..Default::default()
        };
        for j in 0..m {
            grp.tok_idx[j] = j as u8;
            grp.tok_k[j] = 0;
            grp.tok_w[j] = 0.25 + (j as f32) * 0.03;
        }
        let base_flags = Q4P_FLAG_FITQ
            | if shared_gu != 0 {
                Q4P_FLAG_FITQ_SHARED_GU
            } else {
                0
            };
        let make_desc = |min_m: u32| Cq4PrefillDesc {
            op_code: 4,
            batch: m as u32,
            flags: base_flags,
            hs: hs as u32,
            hc: 1,
            inter: inter as u32,
            n_groups: 1,
            exps_had_log2: min_m,
            top_k: top_k as u32,
            ..Default::default()
        };
        let run_case = |min_m: u32| -> (Vec<f32>, Vec<f32>) {
            let mut out_exp = vec![0.0f32; m * top_k * hs];
            let mut out_w = vec![0.0f32; m * top_k];
            let desc = make_desc(min_m);
            // SAFETY: desc, grp, x_in, out_exp, and out_w remain live for the call.
            let rc = unsafe {
                (sim.run_moe_batch)(
                    &desc,
                    &grp,
                    x_in.as_ptr(),
                    out_exp.as_mut_ptr(),
                    out_w.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0, "moe batch failed rc={rc}");
            (out_exp, out_w)
        };

        // SAFETY: toggle HMX off/on under host_sim mutex.
        unsafe { (sim.hmx_close)() };
        let (out_hmx0, w_hmx0) = run_case(1);

        // SAFETY: enable HMX host sim.
        unsafe { (sim.hmx_open)(1) };
        let (out_hvx_default, w_hvx_default) = run_case(0);
        let (out_hvx_forced, w_hvx_forced) = run_case(255);
        assert_eq!(
            out_hmx0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out_hvx_default
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "code_id={code_id} m={m}: default hmx_min_m=0 must be 0-ULP bit-exact with HMX=0"
        );
        assert_eq!(w_hmx0, w_hvx_default);
        assert_eq!(
            out_hmx0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out_hvx_forced
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "code_id={code_id} m={m}: hmx_min_m=255 must be 0-ULP bit-exact with HMX=0"
        );
        assert_eq!(w_hmx0, w_hvx_forced);

        let (out_hmx, w_hmx) = run_case(1);
        assert_eq!(w_hmx, w_hmx0, "code_id={code_id} m={m}: routing weights mismatch");
        let rl2 = rel_l2(&out_hmx, &out_hmx0);
        assert!(
            rl2 < 0.03,
            "code_id={code_id} ({}) m={m} rot_out={rot_out} shared={shared_gu}: rel_l2(HMX vs HVX)={rl2}",
            code.name
        );

        let mut cpu_out = vec![0.0f32; m * hs];
        for j in 0..m {
            run_fitq_expert_record_a8(
                &rec,
                &x_in[j * hs..(j + 1) * hs],
                &mut cpu_out[j * hs..(j + 1) * hs],
            )
            .unwrap();
        }
        let rl2_cpu = rel_l2(&out_hmx, &cpu_out);
        assert!(
            rl2_cpu < 0.03,
            "code_id={code_id} ({}) m={m} rot_out={rot_out} shared={shared_gu}: rel_l2(HMX vs CPU)={rl2_cpu}",
            code.name
        );
    }

    // SAFETY: exercise direct strip loop with m=48 (>32) on HMX.
    unsafe { (sim.hmx_open)(1) };
    let rec = make_expert(&mut rng, hs, inter, 6, 128, 16);
    let rec_buf = AlignedBuf::from_bytes(&rec);
    let m = 48usize;
    let x_in = make_vec(&mut rng, m * hs, 0.4);
    let x_buf = AlignedBuf::from_bytes(as_bytes_slice(&x_in));
    let mut out_buf = AlignedBuf::zeroed(m * hs * 4);
    let tok_idx: Vec<u16> = (0..m as u16).collect();
    let tok_k = vec![0u8; m];
    // SAFETY: direct call runs two HMX strips (32 + 16).
    let rc = unsafe {
        (sim.run_fitq_hmx_direct)(
            rec_buf.as_ptr(),
            m as u32,
            tok_idx.as_ptr(),
            tok_k.as_ptr(),
            1,
            hs as u32,
            inter as u32,
            0,
            x_buf.as_ptr().cast(),
            out_buf.as_mut_ptr().cast(),
        )
    };
    assert_eq!(rc, 0);
    let mut hmx48 = vec![0.0f32; m * hs];
    // SAFETY: out_buf contains m*hs initialized floats.
    unsafe {
        std::ptr::copy_nonoverlapping(out_buf.as_ptr(), hmx48.as_mut_ptr().cast(), m * hs * 4);
    }
    let mut cpu48 = vec![0.0f32; m * hs];
    for j in 0..m {
        run_fitq_expert_record_a8(
            &rec,
            &x_in[j * hs..(j + 1) * hs],
            &mut cpu48[j * hs..(j + 1) * hs],
        )
        .unwrap();
    }
    let rl2_48 = rel_l2(&hmx48, &cpu48);
    assert!(rl2_48 < 0.03, "m=48 strip rel_l2(HMX vs CPU)={rl2_48}");
}

#[test]
fn fitq_direct_accum_and_dsp_sync_b256_b512_match_b1() {
    let sim = host_sim();
    let _guard = sim.lock.lock().unwrap();
    let hs = 256usize;
    let inter = 128usize;
    let top_k = 4usize;
    let n_experts = 6usize;
    let mut rng = Rng(0x2026_0512_0256_0001);

    let shared_gu_is = rng.sign_words(hs);
    let recs: Vec<Vec<u8>> = (0..n_experts)
        .map(|e| {
            make_expert_with_gu_signs(
                &mut rng,
                hs,
                inter,
                6,
                128,
                if e % 2 == 0 { 1 } else { 16 },
                Some(&shared_gu_is),
            )
        })
        .collect();
    let rec_bufs: Vec<AlignedBuf> = recs.iter().map(|r| AlignedBuf::from_bytes(r)).collect();

    for &batch in &[256usize, 512usize] {
        let x_in = make_vec(&mut rng, batch * hs, 0.35);
        let shexp_init = make_vec(&mut rng, batch * hs, 0.25);

        let mut per_exp: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); n_experts];
        let mut ref_out = shexp_init.clone();
        for t in 0..batch {
            for k in 0..top_k {
                let eid = (t * 3 + k * 2 + (t / 7)) % n_experts;
                let w = 0.1 + 0.05 * (k as f32) + 0.0005 * (t as f32);
                per_exp[eid].push((t, k, w));
            }
        }

        let mut groups: Vec<Cq4ExpGroup> = Vec::new();
        for (eid, items) in per_exp.iter().enumerate() {
            for chunk in items.chunks(Q4_PREFILL_MAX_B) {
                let mut g = Cq4ExpGroup {
                    exp_dsp_va: rec_bufs[eid].as_ptr() as u32,
                    n_toks: chunk.len() as u32,
                    ..Default::default()
                };
                for (i, &(t, k, w)) in chunk.iter().enumerate() {
                    g.tok_idx[i] = (t & 0xFF) as u8;
                    g.tok_k[i] = ((k as u8) & 0x0F) | (((t >> 8) as u8) << 4);
                    g.tok_w[i] = w;
                }
                groups.push(g);
            }
        }

        let mut max_rec_len = 0usize;
        for r in &recs {
            max_rec_len = max_rec_len.max(r.len());
        }
        let sync_bytes = (max_rec_len + 127) & !127;

        let mut got_hvx = shexp_init.clone();
        let desc_hvx = Cq4PrefillDesc {
            op_code: 4,
            batch: batch as u32,
            flags: Q4P_FLAG_FITQ
                | Q4P_FLAG_FITQ_SHARED_GU
                | Q4P_FLAG_DIRECT_ACCUM
                | Q4P_FLAG_DSP_SYNC_GROUPS,
            hs: hs as u32,
            hc: 4,
            inter: inter as u32,
            up_bytes: sync_bytes as u32,
            n_groups: groups.len() as u32,
            exps_had_log2: 255,
            top_k: top_k as u32,
            ..Default::default()
        };
        // SAFETY: toggle HMX off under mutex so HVX path is exercised.
        unsafe { (sim.hmx_close)() };
        // SAFETY: buffers remain live and sized for batch * hs floats.
        let rc = unsafe {
            (sim.run_moe_direct_batch)(
                &desc_hvx,
                groups.as_ptr(),
                groups.len() as u32,
                x_in.as_ptr(),
                got_hvx.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "direct_accum HVX batch={batch} failed rc={rc}");

        for t in 0..batch {
            let mut single_out = shexp_init[t * hs..(t + 1) * hs].to_vec();
            let mut single_groups = Vec::new();
            for eid in 0..n_experts {
                for &(tt, kk, ww) in &per_exp[eid] {
                    if tt == t {
                        let mut g = Cq4ExpGroup {
                            exp_dsp_va: rec_bufs[eid].as_ptr() as u32,
                            n_toks: 1,
                            ..Default::default()
                        };
                        g.tok_idx[0] = 0;
                        g.tok_k[0] = kk as u8;
                        g.tok_w[0] = ww;
                        single_groups.push(g);
                    }
                }
            }
            if t < 4 || t + 4 >= batch || (254..260).contains(&t) {
                let d1 = Cq4PrefillDesc {
                    op_code: 4,
                    batch: 1,
                    flags: Q4P_FLAG_FITQ | Q4P_FLAG_FITQ_SHARED_GU | Q4P_FLAG_DIRECT_ACCUM,
                    hs: hs as u32,
                    hc: 4,
                    inter: inter as u32,
                    n_groups: single_groups.len() as u32,
                    exps_had_log2: 255,
                    top_k: top_k as u32,
                    ..Default::default()
                };
                // SAFETY: single-token reference run with valid live buffers.
                let rc1 = unsafe {
                    (sim.run_moe_direct_batch)(
                        &d1,
                        single_groups.as_ptr(),
                        single_groups.len() as u32,
                        x_in[t * hs..(t + 1) * hs].as_ptr(),
                        single_out.as_mut_ptr(),
                    )
                };
                assert_eq!(rc1, 0, "direct_accum B=1 tok={t} failed rc={rc1}");
                ref_out[t * hs..(t + 1) * hs].copy_from_slice(&single_out);
                let err = max_abs(
                    &got_hvx[t * hs..(t + 1) * hs],
                    &ref_out[t * hs..(t + 1) * hs],
                );
                assert!(
                    err < 1e-5,
                    "direct_accum batch={batch} tok={t} HVX vs B=1 max_abs={err}"
                );
            }
        }
    }

    // SAFETY: leave host sim HMX state open for any subsequent test.
    unsafe { (sim.hmx_open)(1) };
}

#[test]
fn f32_gemm_ab_and_conv_silu_match_reference() {
    let sim = host_sim();
    let _guard = sim.lock.lock().unwrap();
    let mut rng = Rng(0xDEAD_BEEF_0001_0002);

    for &batch in &[1usize, 3, 32, 64, 128] {
        let n_vh = 37usize;
        let hs = 256usize;
        let out_stride = 40usize;
        let wa = make_vec(&mut rng, n_vh * hs, 0.2);
        let wb = make_vec(&mut rng, n_vh * hs, 0.2);
        let xb = make_vec(&mut rng, batch * hs, 0.3);
        let wa_buf = AlignedBuf::from_bytes(as_bytes_slice(&wa));
        let wb_buf = AlignedBuf::from_bytes(as_bytes_slice(&wb));
        let xb_buf = AlignedBuf::from_bytes(as_bytes_slice(&xb));
        let mut oa_buf = AlignedBuf::zeroed(batch * out_stride * 4);
        let mut ob_buf = AlignedBuf::zeroed(batch * out_stride * 4);
        // SAFETY: aligned buffers match f32_gemm_ab_job_t shapes.
        unsafe {
            (sim.run_gemm_ab)(
                wa_buf.as_ptr().cast(),
                wb_buf.as_ptr().cast(),
                xb_buf.as_ptr().cast(),
                oa_buf.as_mut_ptr().cast(),
                ob_buf.as_mut_ptr().cast(),
                n_vh as u32,
                hs as u32,
                batch as u32,
                out_stride as u32,
            );
        }
        let mut oa = vec![0.0f32; batch * out_stride];
        let mut ob = vec![0.0f32; batch * out_stride];
        // SAFETY: buffers hold batch * out_stride initialized f32 values.
        unsafe {
            std::ptr::copy_nonoverlapping(oa_buf.as_ptr(), oa.as_mut_ptr().cast(), oa.len() * 4);
            std::ptr::copy_nonoverlapping(ob_buf.as_ptr(), ob.as_mut_ptr().cast(), ob.len() * 4);
        }
        let mut ref_a = vec![0.0f32; batch * out_stride];
        let mut ref_b = vec![0.0f32; batch * out_stride];
        for t in 0..batch {
            for r in 0..n_vh {
                let mut sa = 0.0f64;
                let mut sb = 0.0f64;
                for k in 0..hs {
                    let xv = xb[t * hs + k] as f64;
                    sa += (wa[r * hs + k] as f64) * xv;
                    sb += (wb[r * hs + k] as f64) * xv;
                }
                ref_a[t * out_stride + r] = sa as f32;
                ref_b[t * out_stride + r] = sb as f32;
            }
        }
        assert!(max_abs(&oa, &ref_a) < 1e-4, "gemm_ab alpha batch={batch}");
        assert!(max_abs(&ob, &ref_b) < 1e-4, "gemm_ab beta batch={batch}");
    }

    for &batch in &[1usize, 4, 32, 128] {
        for &(dim, stride, with_snap) in &[(256usize, 256usize, false), (256usize, 384usize, true)] {
            let w = make_vec(&mut rng, dim * 4, 0.3);
            let hist_init = make_vec(&mut rng, 3 * dim, 0.25);
            let qkv_init = make_vec(&mut rng, batch * stride, 0.4);
            let snap_stride = 3 * dim;
            let w_buf = AlignedBuf::from_bytes(as_bytes_slice(&w));
            let mut h_buf = AlignedBuf::from_bytes(as_bytes_slice(&hist_init));
            let mut q_buf = AlignedBuf::from_bytes(as_bytes_slice(&qkv_init));
            let mut s_buf = AlignedBuf::zeroed(batch * snap_stride * 4);
            let snap_ptr = if with_snap {
                s_buf.as_mut_ptr().cast()
            } else {
                std::ptr::null_mut()
            };
            // SAFETY: aligned buffers match conv_job_t shapes.
            unsafe {
                (sim.run_conv_silu_b)(
                    w_buf.as_ptr().cast(),
                    h_buf.as_mut_ptr().cast(),
                    q_buf.as_mut_ptr().cast(),
                    snap_ptr,
                    dim as u32,
                    stride as u32,
                    batch as u32,
                    snap_stride as u32,
                );
            }
            let mut h_got = vec![0.0f32; 3 * dim];
            let mut q_got = vec![0.0f32; batch * stride];
            let mut s_got = vec![0.0f32; batch * snap_stride];
            // SAFETY: buffers hold initialized f32 values.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    h_buf.as_ptr(),
                    h_got.as_mut_ptr().cast(),
                    h_got.len() * 4,
                );
                std::ptr::copy_nonoverlapping(
                    q_buf.as_ptr(),
                    q_got.as_mut_ptr().cast(),
                    q_got.len() * 4,
                );
                std::ptr::copy_nonoverlapping(
                    s_buf.as_ptr(),
                    s_got.as_mut_ptr().cast(),
                    s_got.len() * 4,
                );
            }
            let mut h_ref = hist_init.clone();
            let mut q_ref = qkv_init.clone();
            let mut s_ref = vec![0.0f32; batch * snap_stride];
            for t in 0..batch {
                for c in 0..dim {
                    let a0 = h_ref[c];
                    let a1 = h_ref[dim + c];
                    let a2 = h_ref[2 * dim + c];
                    let a3 = q_ref[t * stride + c];
                    let s = w[c * 4] * a0
                        + w[c * 4 + 1] * a1
                        + w[c * 4 + 2] * a2
                        + w[c * 4 + 3] * a3;
                    q_ref[t * stride + c] = s / (1.0 + (-s).exp());
                    h_ref[c] = a1;
                    h_ref[dim + c] = a2;
                    h_ref[2 * dim + c] = a3;
                    if with_snap && t + 1 < batch {
                        s_ref[t * snap_stride + c] = a1;
                        s_ref[t * snap_stride + dim + c] = a2;
                        s_ref[t * snap_stride + 2 * dim + c] = a3;
                    }
                }
            }
            assert!(
                max_abs(&q_got, &q_ref) < 2e-3,
                "conv_silu out batch={batch} stride={stride} snap={with_snap}"
            );
            assert!(
                max_abs(&h_got, &h_ref) < 1e-6,
                "conv_silu hist batch={batch} stride={stride} snap={with_snap}"
            );
            if with_snap {
                assert!(
                    max_abs(
                        &s_got[..(batch - 1) * snap_stride],
                        &s_ref[..(batch - 1) * snap_stride]
                    ) < 1e-6,
                    "conv_silu snap batch={batch} stride={stride}"
                );
            }
        }
    }
}

#[test]
fn hmx_f32_router_gemm_matches_cpu_and_top8() {
    let sim = host_sim();
    let _guard = sim.lock.lock().unwrap();
    // SAFETY: ensure HMX host sim is active for router GEMM tests.
    unsafe { (sim.hmx_open)(1) };

    let mut rng = Rng(0x2027_0102_0256_2048);
    let rows = 256usize;
    let cols = 2048usize;
    let w_f32 = make_vec(&mut rng, rows * cols, 0.12);
    let w_buf = AlignedBuf::from_bytes(as_bytes_slice(&w_f32));

    for &batch in &[32usize, 128usize] {
        let x_f32 = make_vec(&mut rng, batch * cols, 0.35);
        let x_buf = AlignedBuf::from_bytes(as_bytes_slice(&x_f32));
        let mut out_buf = AlignedBuf::zeroed(batch * rows * 4);

        // SAFETY: aligned low32 buffers match router GEMM shape.
        let rc = unsafe {
            (sim.run_hmx_f32_gemm)(
                w_buf.as_ptr().cast(),
                x_buf.as_ptr().cast(),
                rows as u32,
                cols as u32,
                batch as u32,
                out_buf.as_mut_ptr().cast(),
            )
        };
        assert_eq!(rc, 1, "dispatch_hmx_f32_gemm_b batch={batch} returned {rc}");

        let mut got = vec![0.0f32; batch * rows];
        // SAFETY: out_buf holds batch * rows initialized f32 values.
        unsafe {
            std::ptr::copy_nonoverlapping(out_buf.as_ptr(), got.as_mut_ptr().cast(), got.len() * 4);
        }

        let mut ref_out = vec![0.0f32; batch * rows];
        for t in 0..batch {
            let xr = &x_f32[t * cols..(t + 1) * cols];
            for r in 0..rows {
                let wr = &w_f32[r * cols..(r + 1) * cols];
                let mut acc = 0.0f64;
                for k in 0..cols {
                    acc += (wr[k] as f64) * (xr[k] as f64);
                }
                ref_out[t * rows + r] = acc as f32;
            }
        }

        let rl2 = rel_l2(&got, &ref_out);
        let ma = max_abs(&got, &ref_out);
        let mut ref_max = 0.0f32;
        for &v in &ref_out {
            ref_max = ref_max.max(v.abs());
        }
        let max_rel = ma / ref_max.max(1e-6);
        let mut top8_match = 0usize;
        let mut worst_flip_margin = 0.0f32;
        for t in 0..batch {
            let mut ref_idx: Vec<usize> = (0..rows).collect();
            let mut got_idx: Vec<usize> = (0..rows).collect();
            ref_idx.sort_by(|&a, &b| {
                ref_out[t * rows + b]
                    .partial_cmp(&ref_out[t * rows + a])
                    .unwrap()
            });
            got_idx.sort_by(|&a, &b| got[t * rows + b].partial_cmp(&got[t * rows + a]).unwrap());
            let cutoff = ref_out[t * rows + ref_idx[7]];
            for &id in &got_idx[..8] {
                if ref_idx[..8].contains(&id) {
                    top8_match += 1;
                } else {
                    worst_flip_margin = worst_flip_margin.max(cutoff - ref_out[t * rows + id]);
                }
            }
        }
        let top8_acc = (top8_match as f64) / ((batch * 8) as f64);
        println!("hmx_f32 router {rows}x{cols}x{batch}: rel_l2={rl2:.6} max_abs={ma:.6} max_rel={max_rel:.6} top8_acc={top8_acc:.6} worst_flip_margin={worst_flip_margin:.6}");
        assert!(rl2 < 1e-3, "batch={batch} rel_l2={rl2}");
        assert!(max_rel < 2e-3, "batch={batch} max_rel={max_rel}");
        assert!(top8_acc >= 0.985, "batch={batch} top8_acc={top8_acc}");
        assert!(
            worst_flip_margin < 2e-3,
            "batch={batch} worst_flip_margin={worst_flip_margin}"
        );
    }
}
