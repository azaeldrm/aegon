use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

use aegon_core::fitq::{
    FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, fitq_code_by_id,
    pack_fitq_expert_record_from_parts, run_fitq_expert_record_a8,
};
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::quant::{q4_g32_scales_offset, quantize_matrix_q4_g32};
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
const Q4_LAYER_FLAG_STD_RESIDUAL: u32 = 1 << 0;
const Q4_LAYER_FLAG_KV_FP16: u32 = 1 << 1;
const Q4_LAYER_FLAG_NO_QK_NORM: u32 = 1 << 2;
const Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS: u32 = 1 << 4;
const Q4_LAYER_FLAG_NO_SHEXP_GATE: u32 = 1 << 5;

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
type FnSetVtcm = unsafe extern "C" fn(u32);
type FnTestApplySigns = unsafe extern "C" fn(*const f32, *mut f32, *const u32, u32, u32);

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
    fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr owns `cap >= len` initialized bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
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
#[derive(Clone, Copy, Default)]
struct Cq4LayerDesc {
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
const _: () = assert!(std::mem::size_of::<Cq4LayerDesc>() == 312);

#[repr(C)]
#[derive(Clone, Copy)]
struct Cq4RouteOut {
    top_idx: [u32; 16],
    top_w: [f32; 16],
}
impl Default for Cq4RouteOut {
    fn default() -> Self {
        Self {
            top_idx: [0; 16],
            top_w: [0.0; 16],
        }
    }
}
const _: () = assert!(std::mem::size_of::<Cq4RouteOut>() == 128);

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
    invoke: FnSkelInvoke,
    set_vtcm: FnSetVtcm,
    apply_signs: FnTestApplySigns,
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

fn build_host_sim(arch: u32, vtcm_bytes: u32) -> HostSim {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let pid = std::process::id();
    let wrapper_path = std::env::temp_dir().join(format!("aegon_fitq_batch_wrap_v{arch}_{pid}.c"));
    let so_path = std::env::temp_dir().join(format!("libaegon_fitq_batch_v{arch}_{pid}.so"));
    let wrapper_src = r#"#include "aegon_dsp_skel.c"
__attribute__((visibility("default")))
void test_set_vtcm_enabled(uint32_t enabled) {
    if (!enabled) {
        g_ctx.vtcm_bytes = 0u;
    } else if (g_ctx.vtcm_base != NULL) {
        g_ctx.vtcm_bytes = 8u * 1024u * 1024u;
    }
}
__attribute__((visibility("default")))
void test_apply_sign_bits(
    const float *src, float *dst, const uint32_t *sign_words, uint32_t bit_off, uint32_t n
) {
    fitq_apply_sign_bits(src, dst, sign_words, bit_off, n);
}
"#;
    std::fs::write(&wrapper_path, wrapper_src).unwrap();
    let status = Command::new("cc")
        .args([
            "-O0",
            "-shared",
            "-fPIC",
            "-Wno-psabi",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            "-DAEGON_HMX_HOST_SIM=1",
            "-pthread",
        ])
        .arg(format!("-D__HVX_ARCH__={arch}"))
        .arg(format!("-I{}", dsp_dir.display()))
        .arg(&wrapper_path)
        .arg("-o")
        .arg(&so_path)
        .arg("-lm")
        .status()
        .expect("compile host sim wrapper");
    assert!(status.success(), "host sim v{arch} compile failed");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    // SAFETY: so_path was just compiled as a valid shared library.
    let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
    assert!(!handle.is_null(), "dlopen failed");
    let sym = |name: &str| -> *mut c_void {
        let cs = CString::new(name).unwrap();
        // SAFETY: handle is valid.
        let p = unsafe { dlsym(handle, cs.as_ptr()) };
        assert!(!p.is_null(), "missing symbol {name}");
        p
    };
    // SAFETY: exported signatures match function pointer types in wrapper_src.
    let invoke: FnSkelInvoke = unsafe { std::mem::transmute(sym("aegon_dsp_skel_handle_invoke")) };
    // SAFETY: exported signature matches FnSetVtcm.
    let set_vtcm: FnSetVtcm = unsafe { std::mem::transmute(sym("test_set_vtcm_enabled")) };
    // SAFETY: exported signature matches FnTestApplySigns.
    let apply_signs: FnTestApplySigns = unsafe { std::mem::transmute(sym("test_apply_sign_bits")) };

    let mut init_in = [4u32, vtcm_bytes, 0u32, 1u32];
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
    // SAFETY: pra references live init buffers.
    let rc = unsafe { invoke(1, remote_scalars_make(2, 1, 1), pra.as_mut_ptr()) };
    assert_eq!(rc, 0, "op_init failed rc={rc}");

    HostSim {
        handle,
        so_path,
        wrapper_path,
        invoke,
        set_vtcm,
        apply_signs,
        lock: Mutex::new(()),
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32(&mut self, amp: f32) -> f32 {
        let u = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        ((u * 2.0 - 1.0) * amp as f64) as f32
    }
    fn sign_words(&mut self, len: usize) -> Vec<u32> {
        (0..len.div_ceil(32))
            .map(|_| self.next_u64() as u32)
            .collect()
    }
}

fn make_fitq_record_by_id(
    hs: usize,
    inter: usize,
    gu_code_id: u8,
    dn_code_id: u8,
    rot_in: usize,
    rot_out: usize,
    shared_gu_signs: Option<&[u32]>,
    rng: &mut Rng,
) -> Vec<u8> {
    let gen_mat = |rows: usize, cols: usize, cid: u8, in_s: Option<&[u32]>, rng: &mut Rng| {
        let (raw, unit, sr_scale) = if cid == FITQ_PLAIN8_CODE_ID {
            let mut b = Vec::with_capacity(rows * cols);
            for _ in 0..(rows * cols) {
                b.push((rng.next_u64() & 0xFF) as u8);
            }
            (b, 1.0f32, 0.001f32)
        } else {
            let spec = fitq_code_by_id(cid).unwrap();
            let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
            let mut b = Vec::with_capacity(nw * 4);
            for _ in 0..nw {
                b.extend_from_slice(&(rng.next_u64() as u32).to_le_bytes());
            }
            let c_eff = (spec.centre as f32).max(1.0);
            (b, 0.0625f32, 1.0f32 / c_eff)
        };
        let s_row: Vec<f32> = (0..rows)
            .map(|_| sr_scale * (0.5 + 0.5 * ((rng.next_u64() & 255) as f32 / 255.0)))
            .collect();
        let os = if rot_out > 1 {
            Some(rng.sign_words(rows))
        } else {
            None
        };
        let is = if rot_in > 1 {
            in_s.map(|s| s.to_vec())
                .or_else(|| Some(rng.sign_words(cols)))
        } else {
            None
        };
        (raw, unit, s_row, os, is)
    };

    let (gu_raw, gu_unit, gu_sr, gu_os, gu_is) =
        gen_mat(2 * inter, hs, gu_code_id, shared_gu_signs, rng);
    let (dn_raw, dn_unit, dn_sr, dn_os, dn_is) = gen_mat(hs, inter, dn_code_id, None, rng);
    pack_fitq_expert_record_from_parts(
        hs,
        inter,
        &FitqMatrixPackInput {
            code_id: gu_code_id,
            rot_in,
            rot_out,
            unit: gu_unit,
            streams_or_u8: &gu_raw,
            s_row: &gu_sr,
            out_signs_words: gu_os.as_deref(),
            in_signs_words: gu_is.as_deref(),
        },
        &FitqMatrixPackInput {
            code_id: dn_code_id,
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

struct ZeroLayerFixture {
    _slab: AlignedBuf,
    _state: AlignedBuf,
    ldesc: Cq4LayerDesc,
}

fn make_zero_layer(hs: usize, inter: usize) -> ZeroLayerFixture {
    let kv_cap = 64usize;
    let q_dim = 4 * 128;
    let q_rows = q_dim * 2;
    let kv_dim = 2 * 128;
    let mut slab_vec = Vec::new();
    let push_bytes = |buf: &mut Vec<u8>, bytes: &[u8]| -> u32 {
        let off = align_up(buf.len() as u64, DATA_ALIGN) as usize;
        buf.resize(off, 0);
        buf.extend_from_slice(bytes);
        off as u32
    };
    let ones_hs: Vec<u8> = vec![1.0f32; hs]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let zero_q = |rows: usize, cols: usize| -> Vec<u8> {
        quantize_matrix_q4_g32(&vec![0.0f32; rows * cols], rows, cols)
    };
    let attn_norm_off = push_bytes(&mut slab_vec, &ones_hs);
    let ffn_norm_off = push_bytes(&mut slab_vec, &ones_hs);
    let q_b = zero_q(q_rows, hs);
    let q_qs_off = push_bytes(&mut slab_vec, &q_b);
    let q_sc_off = q_qs_off + q4_g32_scales_offset(q_rows, hs) as u32;
    let k_b = zero_q(kv_dim, hs);
    let k_qs_off = push_bytes(&mut slab_vec, &k_b);
    let k_sc_off = k_qs_off + q4_g32_scales_offset(kv_dim, hs) as u32;
    let v_b = zero_q(kv_dim, hs);
    let v_qs_off = push_bytes(&mut slab_vec, &v_b);
    let v_sc_off = v_qs_off + q4_g32_scales_offset(kv_dim, hs) as u32;
    let o_b = zero_q(hs, q_dim);
    let o_qs_off = push_bytes(&mut slab_vec, &o_b);
    let o_sc_off = o_qs_off + q4_g32_scales_offset(hs, q_dim) as u32;
    let router_zero = vec![0u8; hs * 4];
    let router_f32_off = push_bytes(&mut slab_vec, &router_zero);
    let bias_f32: Vec<u8> = 1.0f32.to_le_bytes().to_vec();
    let router_bias_f32_off = push_bytes(&mut slab_vec, &bias_f32);
    let sh_inter = 128usize;
    let sg_b = zero_q(sh_inter, hs);
    let shexp_gate_qs_off = push_bytes(&mut slab_vec, &sg_b);
    let shexp_gate_sc_off = shexp_gate_qs_off + q4_g32_scales_offset(sh_inter, hs) as u32;
    let su_b = zero_q(sh_inter, hs);
    let shexp_up_qs_off = push_bytes(&mut slab_vec, &su_b);
    let shexp_up_sc_off = shexp_up_qs_off + q4_g32_scales_offset(sh_inter, hs) as u32;
    let sd_b = zero_q(hs, sh_inter);
    let shexp_down_qs_off = push_bytes(&mut slab_vec, &sd_b);
    let shexp_down_sc_off = shexp_down_qs_off + q4_g32_scales_offset(hs, sh_inter) as u32;

    let slab = AlignedBuf::from_bytes(&slab_vec);
    let kv_bytes = align_up((kv_cap * kv_dim * 2) as u64, DATA_ALIGN) as usize;
    let mut state = AlignedBuf::zeroed(kv_bytes * 2);
    let ldesc = Cq4LayerDesc {
        is_full_attn: 1,
        pos: 0,
        hidden_size: hs as u32,
        hc_count: 1,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 128,
        rotary_dim: 64,
        num_experts: 1,
        top_k: 1,
        shexp_inter: sh_inter as u32,
        kv_capacity: kv_cap as u32,
        rms_norm_eps: 1e-6,
        slab_dsp_va: slab.as_ptr() as usize as u32,
        state_dsp_va: state.as_mut_ptr() as usize as u32,
        hc_attn_norm_off: attn_norm_off,
        q_qs_off,
        q_sc_off,
        k_qs_off,
        k_sc_off,
        v_qs_off,
        v_sc_off,
        o_qs_off,
        o_sc_off,
        kv_k_off: 0,
        kv_v_off: kv_bytes as u32,
        hc_ffn_norm_off: ffn_norm_off,
        router_f32_off,
        router_bias_f32_off,
        shexp_gate_qs_off,
        shexp_gate_sc_off,
        shexp_up_qs_off,
        shexp_up_sc_off,
        shexp_down_qs_off,
        shexp_down_sc_off,
        layer_flags: Q4_LAYER_FLAG_STD_RESIDUAL
            | Q4_LAYER_FLAG_KV_FP16
            | Q4_LAYER_FLAG_NO_QK_NORM
            | Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS
            | Q4_LAYER_FLAG_NO_SHEXP_GATE,
        attention_scale: 1.0 / 128.0f32.sqrt(),
        routed_scaling: 1.0,
        router_norm_eps: 1e-20,
        layer_idx: 1,
        ..Default::default()
    };
    let _ = inter;
    ZeroLayerFixture {
        _slab: slab,
        _state: state,
        ldesc,
    }
}

fn run_moe_via_opcode(
    sim: &HostSim,
    fx: &ZeroLayerFixture,
    rec: &AlignedBuf,
    h_in_b: &[f32],
    batch: usize,
    hs: usize,
    inter: usize,
    shared_gu: bool,
    op_code: u32,
) -> (Vec<f32>, Vec<f32>) {
    let mut aux_b = vec![0.0f32; batch * 128];
    for t in 0..batch {
        for k in 0..32 {
            aux_b[t * 128 + k] = 1.0;
        }
    }
    let mut routes_b = vec![Cq4RouteOut::default(); batch];
    let mut stats = [0u64; 4];
    let fitq_flags = Q4P_FLAG_FITQ | if shared_gu { Q4P_FLAG_FITQ_SHARED_GU } else { 0 };
    let mut mixed_out_b = vec![0.0f32; batch * hs];

    let trunk_op = if op_code == 4 { 3 } else { 0 };
    let trunk_desc = Cq4PrefillDesc {
        op_code: trunk_op,
        batch: batch as u32,
        flags: 1 | 2 | fitq_flags,
        hs: hs as u32,
        hc: 1,
        inter: inter as u32,
        gate_bytes: if op_code == 4 { batch as u32 } else { 0 },
        up_bytes: 0,
        top_k: 1,
        layer: fx.ldesc,
        ..Default::default()
    };
    let mut t_args = [
        RemoteArg {
            buf: RemoteBuf {
                pv: (&trunk_desc as *const Cq4PrefillDesc).cast_mut().cast(),
                n_len: std::mem::size_of::<Cq4PrefillDesc>(),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: aux_b.as_ptr().cast_mut().cast(),
                n_len: aux_b.len() * 4,
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: h_in_b.as_ptr().cast_mut().cast(),
                n_len: h_in_b.len() * 4,
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: routes_b.as_mut_ptr().cast(),
                n_len: routes_b.len() * std::mem::size_of::<Cq4RouteOut>(),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: stats.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(&stats),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: mixed_out_b.as_mut_ptr().cast(),
                n_len: mixed_out_b.len() * 4,
            },
        },
    ];
    // SAFETY: all args point to live buffers matching method 16 trunk ABI.
    let rc = unsafe { (sim.invoke)(1, remote_scalars_make(16, 3, 3), t_args.as_mut_ptr()) };
    assert_eq!(rc, 0, "trunk op={trunk_op} b={batch} failed rc={rc}");

    let mut grp = Cq4ExpGroup {
        exp_dsp_va: rec.as_ptr() as usize as u32,
        n_toks: batch as u32,
        ..Default::default()
    };
    for t in 0..batch {
        grp.tok_idx[t] = t as u8;
        grp.tok_k[t] = 0;
        grp.tok_w[t] = 1.0;
    }
    let mdesc = Cq4PrefillDesc {
        op_code,
        batch: batch as u32,
        flags: 1 | 2 | 4 | fitq_flags,
        hs: hs as u32,
        hc: 1,
        inter: inter as u32,
        n_groups: 1,
        top_k: 1,
        ..Default::default()
    };
    let mut h_out_b = vec![0.0f32; batch * hs];
    let mut m_args = [
        RemoteArg {
            buf: RemoteBuf {
                pv: (&mdesc as *const Cq4PrefillDesc).cast_mut().cast(),
                n_len: std::mem::size_of::<Cq4PrefillDesc>(),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: (&grp as *const Cq4ExpGroup).cast_mut().cast(),
                n_len: std::mem::size_of::<Cq4ExpGroup>(),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: h_out_b.as_mut_ptr().cast(),
                n_len: h_out_b.len() * 4,
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: stats.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(&stats),
            },
        },
    ];
    // SAFETY: all args point to live buffers matching method 16 moe ABI.
    let rc = unsafe { (sim.invoke)(1, remote_scalars_make(16, 2, 2), m_args.as_mut_ptr()) };
    assert_eq!(rc, 0, "moe op={op_code} b={batch} failed rc={rc}");

    let delta: Vec<f32> = h_out_b
        .iter()
        .zip(h_in_b.iter())
        .map(|(o, i)| o - i)
        .collect();
    (delta, mixed_out_b)
}

fn max_abs_rel(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut ma = 0.0f32;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
        let d = (x - y).abs();
        if d > ma {
            ma = d;
        }
        num += (x as f64 - y as f64).powi(2);
        den += (y as f64).powi(2);
    }
    let rel = if den > 1e-18 {
        (num / den).sqrt() as f32
    } else {
        num.sqrt() as f32
    };
    (ma, rel)
}

fn assert_bit_exact(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}: bit mismatch at {i}: got {a} (0x{:08x}) vs expected {e} (0x{:08x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

fn check_apply_sign_bits_vectors(sim: &HostSim) {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let n_max = 512usize;
    let mut src_buf = AlignedBuf::zeroed((n_max + 8) * 4);
    let mut dst_buf = AlignedBuf::zeroed((n_max + 8) * 4);
    let signs = rng.sign_words(n_max + 64);
    let src_data: Vec<f32> = (0..n_max + 8).map(|_| rng.f32(3.5)).collect();
    for (i, &v) in src_data.iter().enumerate() {
        let off = i * 4;
        src_buf.as_mut_slice()[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    for &(src_off, dst_off, bit_off, n) in &[
        (0usize, 0usize, 0u32, 128u32),
        (0, 0, 128, 256),
        (1, 0, 0, 128),
        (0, 3, 64, 160),
        (2, 5, 32, 96),
        (0, 0, 13, 128),
        (0, 0, 0, 117),
        (1, 2, 7, 73),
    ] {
        let n_u = n as usize;
        // SAFETY: src_buf and dst_buf hold enough floats for offsets + n.
        unsafe {
            let sp = (src_buf.as_ptr() as *const f32).add(src_off);
            let dp = (dst_buf.as_mut_ptr() as *mut f32).add(dst_off);
            (sim.apply_signs)(sp, dp, signs.as_ptr(), bit_off, n);
        }
        for i in 0..n_u {
            let bi = bit_off as usize + i;
            let neg = (signs[bi >> 5] >> (bi & 31)) & 1;
            let exp_bits = src_data[src_off + i].to_bits() ^ (neg << 31);
            let off = (dst_off + i) * 4;
            let got_bits = u32::from_le_bytes(
                dst_buf.as_slice()[off..off + 4].try_into().unwrap(),
            );
            assert_eq!(
                got_bits, exp_bits,
                "sign_bits mismatch src={src_off} dst={dst_off} bo={bit_off} n={n} i={i}"
            );
        }
    }
}

fn run_batch_suite(sim: &HostSim, arch_tag: &str) {
    let _g = sim.lock.lock().unwrap();
    eprintln!("[{arch_tag}] check_apply_sign_bits_vectors");
    check_apply_sign_bits_vectors(sim);
    eprintln!("[{arch_tag}] sign_bits ok");

    let mut rng = Rng(0xC0DE_BABE_1234_5678 ^ arch_tag.len() as u64);

    {
        let hs = 512usize;
        let inter = 512usize;
        let fx = make_zero_layer(hs, inter);
        let h_all: Vec<f32> = (0..32 * hs).map(|_| rng.f32(0.75)).collect();
        let sh_signs = rng.sign_words(hs);

        for code_id in 0u8..=FITQ_PLAIN8_CODE_ID {
            let t_code = std::time::Instant::now();
            let rec_bytes = make_fitq_record_by_id(
                hs,
                inter,
                code_id,
                code_id,
                128,
                128,
                Some(&sh_signs),
                &mut rng,
            );
            let rec = AlignedBuf::from_bytes(&rec_bytes);

            let batches = if code_id == 6 || code_id == 14 {
                &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 24, 32][..]
            } else {
                &[3usize, 9, 16][..]
            };
            let max_b = *batches.last().unwrap();
            let mut ref_b1 = vec![0.0f32; max_b * hs];
            let mut ref_cpu = vec![0.0f32; hs];
            for t in 0..max_b {
                let (d1, mixed) = run_moe_via_opcode(
                    sim,
                    &fx,
                    &rec,
                    &h_all[t * hs..(t + 1) * hs],
                    1,
                    hs,
                    inter,
                    true,
                    1,
                );
                ref_b1[t * hs..(t + 1) * hs].copy_from_slice(&d1);
                if t == 0 {
                    run_fitq_expert_record_a8(rec.as_slice(), &mixed, &mut ref_cpu).unwrap();
                }
            }
            for &b in batches {
                let (d_op1, _) = run_moe_via_opcode(
                    sim,
                    &fx,
                    &rec,
                    &h_all[..b * hs],
                    b,
                    hs,
                    inter,
                    true,
                    1,
                );
                assert_bit_exact(
                    &d_op1,
                    &ref_b1[..b * hs],
                    &format!("{arch_tag} code={code_id} op=1 sg=1 b={b}"),
                );
                let (d_op4, _) = run_moe_via_opcode(
                    sim,
                    &fx,
                    &rec,
                    &h_all[..b * hs],
                    b,
                    hs,
                    inter,
                    true,
                    4,
                );
                assert_bit_exact(
                    &d_op4,
                    &ref_b1[..b * hs],
                    &format!("{arch_tag} code={code_id} op=4 sg=1 b={b}"),
                );
            }

            let (ma, mr) = max_abs_rel(&ref_b1[..hs], &ref_cpu[..hs]);
            assert!(
                ma < 5e-3 && mr < 5e-3,
                "{arch_tag} code={code_id} vs CPU max_abs={ma:.6} rel={mr:.6}"
            );
            eprintln!(
                "[{arch_tag}] code={code_id} ok in {:.2}s (ma={ma:.2e} mr={mr:.2e})",
                t_code.elapsed().as_secs_f32()
            );
        }
    }

    for &(hs, inter, shared_gu, rot_out, op_code, vtcm_on, batch, label) in &[
        (512usize, 384usize, true, 128usize, 1u32, true, 11usize, "tail_384_sg1"),
        (512, 256, false, 128, 1, true, 9, "tail_256_sg0"),
        (256, 384, true, 1, 4, true, 13, "tail_256x384_rotout1_op4"),
        (512, 512, false, 1, 4, true, 17, "sg0_rotout1_op4"),
        (512, 512, true, 128, 1, false, 16, "l2_fallback_sg1_op1"),
        (512, 512, true, 128, 4, false, 11, "l2_fallback_sg1_op4"),
        (512, 384, false, 128, 1, false, 7, "l2_fallback_tail_sg0"),
        (2048, 512, true, 128, 1, true, 32, "qwen4_2048x512_op1_vtcm"),
        (2048, 512, true, 128, 4, true, 32, "qwen4_2048x512_op4_vtcm"),
        (2048, 512, true, 128, 4, false, 12, "qwen4_2048x512_op4_l2"),
        (2048, 512, false, 1, 1, true, 9, "qwen4_2048x512_sg0_rotout1"),
    ] {
        // SAFETY: test_set_vtcm_enabled mutates g_ctx.vtcm_bytes under sim.lock.
        unsafe {
            (sim.set_vtcm)(u32::from(vtcm_on));
        }
        let fx = make_zero_layer(hs, inter);
        let sh_signs = shared_gu.then(|| rng.sign_words(hs));
        let rec_bytes = make_fitq_record_by_id(
            hs,
            inter,
            5,
            12,
            128,
            rot_out,
            sh_signs.as_deref(),
            &mut rng,
        );
        let rec = AlignedBuf::from_bytes(&rec_bytes);
        let h_all: Vec<f32> = (0..batch * hs).map(|_| rng.f32(0.5)).collect();

        let mut ref_b1 = vec![0.0f32; batch * hs];
        for t in 0..batch {
            let (d1, _) = run_moe_via_opcode(
                sim,
                &fx,
                &rec,
                &h_all[t * hs..(t + 1) * hs],
                1,
                hs,
                inter,
                shared_gu,
                1,
            );
            ref_b1[t * hs..(t + 1) * hs].copy_from_slice(&d1);
        }
        let (db, _) = run_moe_via_opcode(
            sim,
            &fx,
            &rec,
            &h_all,
            batch,
            hs,
            inter,
            shared_gu,
            op_code,
        );
        let t_case = std::time::Instant::now();
        assert_bit_exact(&db, &ref_b1, &format!("{arch_tag} {label}"));
        eprintln!(
            "[{arch_tag}] {label} ok in {:.2}s",
            t_case.elapsed().as_secs_f32()
        );
    }

    // SAFETY: restore VTCM bytes after suite.
    unsafe {
        (sim.set_vtcm)(1);
    }
}

#[test]
fn qwen4_fitq_batch_dsp_v75() {
    let sim = build_host_sim(75, 8 * 1024 * 1024);
    run_batch_suite(&sim, "v75");
}

#[test]
fn qwen4_fitq_batch_dsp_v68() {
    let sim = build_host_sim(68, 4 * 1024 * 1024);
    run_batch_suite(&sim, "v68");
}
