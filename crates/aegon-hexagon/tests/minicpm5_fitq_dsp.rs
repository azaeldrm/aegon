use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};

use aegon_core::config::{MoeFfnConfig, Qwen35Config};
use aegon_core::fitq::{
    FitqMatrixPackInput, fitq_code_by_name, pack_fitq_expert_record_from_parts,
    run_fitq_expert_record_a8,
};
use aegon_core::format::{
    AegonWriter, ArchId, DATA_ALIGN, DType, TENSOR_FLAG_EXPERT_ALIGN_4K, align_up,
    encode_fitq_layer_dir,
};
use aegon_core::handoff::KvFormat;
use aegon_core::quant::{q4_g32_scales_offset, quantize_matrix_q4_g32};
use aegon_core::weights::WeightSource;
use aegon_hexagon::fastrpc::{RemoteArg, RemoteBuf, remote_scalars_make};
use aegon_hexagon::qwen35_dsp::{
    HEXAGON_LEGACY_MAPPED_RPCMEM_BYTES, HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
    QWEN35_LAYER_FULL_ATTN, QWEN35_SLAB_FLAG_GATED_ATTN, Qwen35HexLayerOff, Qwen35HexStateLayout,
    dsp_lm_head_max_ctx_for_arch, max_hexagon_ctx_for_arch,
    planned_qwen35_hexagon_budget_report_for_arch, planned_qwen35_hexagon_bytes_for_arch,
};

const RTLD_NOW: c_int = 2;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 0x02;
const MAP_ANONYMOUS: c_int = 0x20;
const MAP_32BIT: c_int = 0x40;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
const Q4_EXP_MODE_FITQ: u32 = 8;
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
        assert!(addr != 0 && addr + cap <= u32::MAX as usize, "MAP_32BIT out of u32 range");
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
struct Cq35LayerDesc {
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
    fitq_mask: u32,
}
const _: () = assert!(std::mem::size_of::<Cq35LayerDesc>() == 220);

#[repr(C)]
#[derive(Clone, Copy)]
struct Cq35SlabDesc {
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
    sw_kv_capacity: u32,
    layers: [Cq35LayerDesc; 16],
}
const _: () = assert!(std::mem::size_of::<Cq35SlabDesc>() == 92 + 16 * 220);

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
#[derive(Clone, Copy, Default)]
struct Cq4RouteOut {
    top_idx: [u32; 16],
    top_w: [f32; 16],
}
const _: () = assert!(std::mem::size_of::<Cq4RouteOut>() == 128);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Cq4MoeStepDesc {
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
    next_layer: Cq4LayerDesc,
}
const _: () = assert!(std::mem::size_of::<Cq4MoeStepDesc>() == 508);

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

struct HostSimLib {
    handle: *mut c_void,
    so_path: PathBuf,
    invoke: FnSkelInvoke,
    lock: Mutex<()>,
}

unsafe impl Send for HostSimLib {}
unsafe impl Sync for HostSimLib {}

impl Drop for HostSimLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle is a valid dlopen handle owned exclusively by this HostSimLib.
            unsafe {
                let _ = dlclose(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
        let _ = std::fs::remove_file(&self.so_path);
    }
}

fn build_host_sim_so(arch: u32, vtcm_bytes: u32) -> Arc<HostSimLib> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let src = dsp_dir.join("aegon_dsp_skel.c");
    let so_path = std::env::temp_dir().join(format!(
        "libaegon_mcpm5_fitq_emu_v{arch}_{}.so",
        std::process::id()
    ));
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
        .arg(&src)
        .arg("-o")
        .arg(&so_path)
        .arg("-lm")
        .status()
        .expect("compile host emulator aegon_dsp_skel.c");
    assert!(status.success(), "compiling host emulator v{arch} failed");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    // SAFETY: `so_path` was just compiled as a valid shared library.
    let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
    assert!(!handle.is_null(), "dlopen({}) failed", so_path.display());
    let sym_name = CString::new("aegon_dsp_skel_handle_invoke").unwrap();
    // SAFETY: `handle` is a valid dlopen handle.
    let sym = unsafe { dlsym(handle, sym_name.as_ptr()) };
    assert!(!sym.is_null(), "dlsym failed");
    // SAFETY: `aegon_dsp_skel_handle_invoke` matches `FnSkelInvoke`.
    let invoke: FnSkelInvoke = unsafe { std::mem::transmute(sym) };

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
    // SAFETY: `pra` references valid input/output buffers for `op_init`.
    let rc = unsafe { invoke(1, remote_scalars_make(2, 1, 1), pra.as_mut_ptr()) };
    assert_eq!(rc, 0, "op_init(v{arch}, vtcm={vtcm_bytes}) failed rc={rc}");
    Arc::new(HostSimLib {
        handle,
        so_path,
        invoke,
        lock: Mutex::new(()),
    })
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

fn make_fitq_record(
    rows_hs: usize,
    inter: usize,
    gu_code: &str,
    dn_code: &str,
    shared_gu_signs: Option<&[u32]>,
    rng: &mut Rng,
) -> Vec<u8> {
    let gen_mat = |rows: usize, cols: usize, cname: &str, in_s: Option<&[u32]>, rng: &mut Rng| {
        let spec = fitq_code_by_name(cname).unwrap();
        let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
        let mut raw = Vec::with_capacity(nw * 4);
        for _ in 0..nw {
            raw.extend_from_slice(&(rng.next_u64() as u32).to_le_bytes());
        }
        let s_row: Vec<f32> = (0..rows)
            .map(|_| 0.008 * (0.5 + 0.5 * ((rng.next_u64() & 255) as f32 / 255.0)))
            .collect();
        let os = rng.sign_words(rows);
        let is = in_s
            .map(|s| s.to_vec())
            .or_else(|| Some(rng.sign_words(cols)));
        (spec.id, raw, s_row, os, is)
    };
    let (gu_id, gu_raw, gu_sr, gu_os, gu_is) =
        gen_mat(2 * inter, rows_hs, gu_code, shared_gu_signs, rng);
    let (dn_id, dn_raw, dn_sr, dn_os, dn_is) =
        gen_mat(rows_hs, inter, dn_code, None, rng);
    pack_fitq_expert_record_from_parts(
        rows_hs,
        inter,
        &FitqMatrixPackInput {
            code_id: gu_id,
            rot_in: 128,
            rot_out: 128,
            unit: 0.0625,
            streams_or_u8: &gu_raw,
            s_row: &gu_sr,
            out_signs_words: Some(&gu_os),
            in_signs_words: gu_is.as_deref(),
        },
        &FitqMatrixPackInput {
            code_id: dn_id,
            rot_in: 128,
            rot_out: 128,
            unit: 0.0625,
            streams_or_u8: &dn_raw,
            s_row: &dn_sr,
            out_signs_words: Some(&dn_os),
            in_signs_words: dn_is.as_deref(),
        },
    )
    .unwrap()
    .0
}

fn minimal_tok_bytes(vocab: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"AEGTOK1\0");
    out.extend_from_slice(&(vocab as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    for b in 0..256u32 {
        out.extend_from_slice(&b.min((vocab - 1) as u32).to_le_bytes());
    }
    for id in 0..vocab {
        let s = format!("t{id}");
        out.extend_from_slice(&(s.len() as u16).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    out.push(0);
    out
}

fn add_f32(wr: &mut AegonWriter, name: &str, v: &[f32]) {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    wr.add_tensor(name, DType::F32, &[v.len() as u64], &bytes)
        .unwrap();
}

fn add_q4(wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, rng: &mut Rng) {
    let data: Vec<f32> = (0..rows * cols).map(|_| rng.f32(0.05)).collect();
    let bytes = quantize_matrix_q4_g32(&data, rows, cols);
    wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &bytes)
        .unwrap();
}

fn build_synth_pack(
    tag: &str,
    top_k: usize,
    shared_gu: bool,
) -> (PathBuf, Qwen35Config, Vec<Vec<Vec<u8>>>) {
    let hs = 512usize;
    let inter = 512usize;
    let num_experts = 20usize;
    let vocab = 64usize;
    let cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: 512,
        num_hidden_layers: 3,
        full_attention_interval: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 128,
        rotary_dim: 64,
        mrope_sections: [0, 0, 0],
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![2],
        qk_norm: false,
        gated_attention: true,
        attention_scale: 1.0 / 128.0f32.sqrt(),
        conv_mix: None,
        moe: Some(MoeFfnConfig {
            num_experts,
            top_k,
            expert_intermediate: inter,
            shared_intermediate: 512,
            first_moe_layer: 1,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        }),
    };
    let path = std::env::temp_dir().join(format!(
        "aegon_mcpm5_fitq_dsp_{tag}_{}.aegon",
        std::process::id()
    ));
    let mut rng = Rng(0x1234_5678_9ABC_DEF0 ^ ((top_k as u64) << 16) ^ (shared_gu as u64));
    let mut wr = AegonWriter::create(
        &path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &minimal_tok_bytes(vocab),
    )
    .unwrap();
    let emb: Vec<f32> = (0..vocab * hs).map(|_| rng.f32(0.3)).collect();
    let emb_bytes: Vec<u8> = emb.iter().flat_map(|x| x.to_le_bytes()).collect();
    wr.add_tensor(
        "token_embd.weight",
        DType::F32,
        &[vocab as u64, hs as u64],
        &emb_bytes,
    )
    .unwrap();
    add_q4(&mut wr, "output.weight", vocab, hs, &mut rng);
    add_f32(&mut wr, "output_norm.weight", &vec![1.0f32; hs]);

    let q_rows = cfg.attn_q_rows();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    add_f32(&mut wr, "blk.0.attn_norm.weight", &vec![1.0f32; hs]);
    add_f32(&mut wr, "blk.0.post_attention_norm.weight", &vec![1.0f32; hs]);
    add_q4(&mut wr, "blk.0.attn_q.weight", q_rows, hs, &mut rng);
    add_q4(&mut wr, "blk.0.attn_k.weight", kv_dim, hs, &mut rng);
    add_q4(&mut wr, "blk.0.attn_v.weight", kv_dim, hs, &mut rng);
    add_q4(&mut wr, "blk.0.attn_output.weight", hs, q_dim, &mut rng);
    add_q4(&mut wr, "blk.0.ffn_gate.weight", 512, hs, &mut rng);
    add_q4(&mut wr, "blk.0.ffn_up.weight", 512, hs, &mut rng);
    add_q4(&mut wr, "blk.0.ffn_down.weight", hs, 512, &mut rng);

    let codes = ["fq1p5", "fq2", "fq2p5", "fq3", "fq3p5", "fq4"];
    let mut all_recs = vec![Vec::new(); cfg.num_hidden_layers];
    for l in 1..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        add_f32(&mut wr, &format!("{p}.attn_norm.weight"), &vec![1.0f32; hs]);
        add_f32(&mut wr, &format!("{p}.post_attention_norm.weight"), &vec![1.0f32; hs]);
        add_q4(&mut wr, &format!("{p}.attn_q.weight"), q_rows, hs, &mut rng);
        add_q4(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, &mut rng);
        add_q4(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, &mut rng);
        add_q4(&mut wr, &format!("{p}.attn_output.weight"), hs, q_dim, &mut rng);
        let router: Vec<f32> = (0..num_experts * hs).map(|_| rng.f32(0.08)).collect();
        let bias: Vec<f32> = (0..num_experts).map(|_| rng.f32(0.1)).collect();
        add_f32(&mut wr, &format!("{p}.ffn_gate_inp.weight"), &router);
        add_f32(&mut wr, &format!("{p}.exp_probs_b.bias"), &bias);
        add_q4(&mut wr, &format!("{p}.ffn_gate_shexp.weight"), 512, hs, &mut rng);
        add_q4(&mut wr, &format!("{p}.ffn_up_shexp.weight"), 512, hs, &mut rng);
        add_q4(&mut wr, &format!("{p}.ffn_down_shexp.weight"), hs, 512, &mut rng);

        let sh_signs = shared_gu.then(|| rng.sign_words(hs));
        let mut blobs = Vec::with_capacity(num_experts);
        let mut dir_entries = Vec::with_capacity(num_experts);
        let dir_raw = aegon_core::format::FITQ_LAYER_DIR_HEADER_BYTES
            + num_experts * aegon_core::format::FITQ_LAYER_DIR_ENTRY_BYTES;
        let mut cur_off = align_up(dir_raw as u64, 4096);
        for e in 0..num_experts {
            let gu_c = codes[(e + l) % codes.len()];
            let dn_c = codes[(e * 2 + l + 1) % codes.len()];
            let rec = make_fitq_record(hs, inter, gu_c, dn_c, sh_signs.as_deref(), &mut rng);
            let plen = rec.len();
            let padded = align_up(plen as u64, 4096) as usize;
            dir_entries.push((cur_off, plen as u32, padded as u32));
            cur_off += padded as u64;
            all_recs[l].push(rec.clone());
            blobs.push((rec, padded));
        }
        let dir_buf = encode_fitq_layer_dir(&dir_entries);
        let mut tdata = Vec::with_capacity(cur_off as usize);
        tdata.extend_from_slice(&dir_buf);
        for (rec, padded) in blobs {
            let plen = rec.len();
            tdata.extend_from_slice(&rec);
            tdata.resize(tdata.len() + (padded - plen), 0);
        }
        wr.add_tensor_with_flags(
            &format!("{p}.exps_fitq"),
            DType::Fitq,
            &[tdata.len() as u64],
            TENSOR_FLAG_EXPERT_ALIGN_4K,
            &tdata,
        )
        .unwrap();
    }
    wr.finish().unwrap();
    (path, cfg, all_recs)
}

fn fill_aux(cfg: &Qwen35Config, pos: usize, out: &mut [f32]) {
    let half = cfg.rotary_dim / 2;
    out[..128].fill(0.0);
    for k in 0..half {
        let freq = 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32);
        let ang = pos as f32 * freq;
        out[k] = ang.cos();
        out[64 + k] = ang.sin();
    }
}

fn max_abs_rel(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut ma = 0.0f32;
    let mut mr = 0.0f32;
    let mut ref_rms = 0.0f64;
    for &x in b {
        ref_rms += (x as f64) * (x as f64);
    }
    ref_rms = (ref_rms / b.len().max(1) as f64).sqrt().max(1e-6);
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value: {x} vs {y}");
        let d = (x - y).abs();
        ma = ma.max(d);
        mr = mr.max(d / ref_rms as f32);
    }
    (ma, mr)
}

fn run_full_sim_suite(sim: &Arc<HostSimLib>, label: &str, top_k: usize, shared_gu: bool) {
    let _g = sim.lock.lock().unwrap();
    let tag = format!("{label}_k{top_k}_sg{}", shared_gu as u8);
    let (path, cfg, all_recs) = build_synth_pack(&tag, top_k, shared_gu);
    let ws = WeightSource::open(&path).unwrap();
    let moe = cfg.moe.as_ref().unwrap();
    let hs = cfg.hidden_size;
    let inter = moe.expert_intermediate;
    let kv_cap = 64usize;
    let q_rows = cfg.attn_q_rows();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    let rep_v75 =
        planned_qwen35_hexagon_budget_report_for_arch(&ws, kv_cap, KvFormat::F16, Some(0x75))
            .unwrap();
    let rep_v68 =
        planned_qwen35_hexagon_budget_report_for_arch(&ws, kv_cap, KvFormat::F16, Some(0x68))
            .unwrap();
    assert!(rep_v75.all_aegon && rep_v68.all_aegon);
    assert_eq!(
        planned_qwen35_hexagon_bytes_for_arch(&ws, kv_cap, KvFormat::F16, Some(0x75)).unwrap(),
        rep_v75.total_planned_bytes
    );
    assert_eq!(
        planned_qwen35_hexagon_bytes_for_arch(&ws, kv_cap, KvFormat::F16, Some(0x68)).unwrap(),
        rep_v68.total_planned_bytes
    );
    assert!(rep_v75.total_planned_bytes <= HEXAGON_MAX_MAPPED_RPCMEM_BYTES);
    assert!(rep_v68.total_planned_bytes <= HEXAGON_LEGACY_MAPPED_RPCMEM_BYTES);
    let max_ctx_75 = max_hexagon_ctx_for_arch(&ws, KvFormat::F16, 0, Some(0x75)).unwrap();
    let max_ctx_68 = max_hexagon_ctx_for_arch(&ws, KvFormat::F16, 0, Some(0x68)).unwrap();
    assert!(max_ctx_68 >= kv_cap);
    assert!(max_ctx_68 <= max_ctx_75);
    assert!(dsp_lm_head_max_ctx_for_arch(&ws, KvFormat::F16, Some(0x68)).unwrap() <= max_ctx_68);
    assert!(dsp_lm_head_max_ctx_for_arch(&ws, KvFormat::F16, Some(0x75)).unwrap() <= max_ctx_75);

    let state_layout = Qwen35HexStateLayout::from_config_with_format(&cfg, kv_cap, KvFormat::F16);
    let push_f32 = |buf: &mut Vec<u8>, name: &str| -> u32 {
        let v = ws.read_f32_vec(name).unwrap();
        let off = align_up(buf.len() as u64, DATA_ALIGN) as usize;
        buf.resize(off + v.len() * 4, 0);
        for (i, &x) in v.iter().enumerate() {
            buf[off + i * 4..off + i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        off as u32
    };
    let push_q4 = |buf: &mut Vec<u8>, name: &str, rows: usize, cols: usize| -> (u32, u32) {
        let sz = ws.q4_soa_size_bytes(name).unwrap();
        let off = align_up(buf.len() as u64, DATA_ALIGN) as usize;
        buf.resize(off + sz, 0);
        ws.write_matrix_as_q4_soa(name, &mut buf[off..off + sz]).unwrap();
        (off as u32, (off + q4_g32_scales_offset(rows, cols)) as u32)
    };

    let mut dense_vec = Vec::new();
    let (k0, v0) = match state_layout.layers[0] {
        Qwen35HexLayerOff::FullAttn { k_off, v_off } => (k_off as u32, v_off as u32),
        _ => panic!("expected FullAttn"),
    };
    let mut ld0 = Cq35LayerDesc {
        layer_idx: 0,
        is_full_attn: QWEN35_LAYER_FULL_ATTN,
        kv_k_off: k0,
        kv_v_off: v0,
        ..Default::default()
    };
    ld0.attn_norm_off = push_f32(&mut dense_vec, "blk.0.attn_norm.weight");
    ld0.post_attn_norm_off = push_f32(&mut dense_vec, "blk.0.post_attention_norm.weight");
    (ld0.q_qs_off, ld0.q_sc_off) = push_q4(&mut dense_vec, "blk.0.attn_q.weight", q_rows, hs);
    (ld0.k_qs_off, ld0.k_sc_off) = push_q4(&mut dense_vec, "blk.0.attn_k.weight", kv_dim, hs);
    (ld0.v_qs_off, ld0.v_sc_off) = push_q4(&mut dense_vec, "blk.0.attn_v.weight", kv_dim, hs);
    (ld0.o_qs_off, ld0.o_sc_off) = push_q4(&mut dense_vec, "blk.0.attn_output.weight", hs, q_dim);
    (ld0.ffn_gate_qs_off, ld0.ffn_gate_sc_off) = push_q4(&mut dense_vec, "blk.0.ffn_gate.weight", 512, hs);
    (ld0.ffn_up_qs_off, ld0.ffn_up_sc_off) = push_q4(&mut dense_vec, "blk.0.ffn_up.weight", 512, hs);
    (ld0.ffn_down_qs_off, ld0.ffn_down_sc_off) = push_q4(&mut dense_vec, "blk.0.ffn_down.weight", hs, 512);
    let dense_slab = AlignedBuf::from_bytes(&dense_vec);

    let mut moe_vec = Vec::new();
    let mut moe_descs = Vec::new();
    let lflags = Q4_LAYER_FLAG_STD_RESIDUAL
        | Q4_LAYER_FLAG_KV_FP16
        | Q4_LAYER_FLAG_NO_QK_NORM
        | Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS
        | Q4_LAYER_FLAG_NO_SHEXP_GATE;
    for l in 1..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        let (kl, vl) = match state_layout.layers[l] {
            Qwen35HexLayerOff::FullAttn { k_off, v_off } => (k_off as u32, v_off as u32),
            _ => panic!("expected FullAttn"),
        };
        let mut d = Cq4LayerDesc {
            is_full_attn: 1,
            hidden_size: hs as u32,
            hc_count: 1,
            num_heads: cfg.num_attention_heads as u32,
            num_kv_heads: cfg.num_key_value_heads as u32,
            head_dim: cfg.head_dim as u32,
            rotary_dim: cfg.rotary_dim as u32,
            num_experts: moe.num_experts as u32,
            top_k: top_k as u32,
            shexp_inter: 512,
            kv_capacity: kv_cap as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            kv_k_off: kl,
            kv_v_off: vl,
            layer_flags: lflags,
            attention_scale: cfg.attention_scale,
            routed_scaling: moe.routed_scaling,
            router_norm_eps: moe.norm_eps,
            layer_idx: l as u32,
            ..Default::default()
        };
        d.hc_attn_norm_off = push_f32(&mut moe_vec, &format!("{p}.attn_norm.weight"));
        d.hc_ffn_norm_off = push_f32(&mut moe_vec, &format!("{p}.post_attention_norm.weight"));
        (d.q_qs_off, d.q_sc_off) = push_q4(&mut moe_vec, &format!("{p}.attn_q.weight"), q_rows, hs);
        (d.k_qs_off, d.k_sc_off) = push_q4(&mut moe_vec, &format!("{p}.attn_k.weight"), kv_dim, hs);
        (d.v_qs_off, d.v_sc_off) = push_q4(&mut moe_vec, &format!("{p}.attn_v.weight"), kv_dim, hs);
        (d.o_qs_off, d.o_sc_off) = push_q4(&mut moe_vec, &format!("{p}.attn_output.weight"), hs, q_dim);
        d.router_f32_off = push_f32(&mut moe_vec, &format!("{p}.ffn_gate_inp.weight"));
        d.router_bias_f32_off = push_f32(&mut moe_vec, &format!("{p}.exp_probs_b.bias"));
        (d.shexp_gate_qs_off, d.shexp_gate_sc_off) = push_q4(&mut moe_vec, &format!("{p}.ffn_gate_shexp.weight"), 512, hs);
        (d.shexp_up_qs_off, d.shexp_up_sc_off) = push_q4(&mut moe_vec, &format!("{p}.ffn_up_shexp.weight"), 512, hs);
        (d.shexp_down_qs_off, d.shexp_down_sc_off) = push_q4(&mut moe_vec, &format!("{p}.ffn_down_shexp.weight"), hs, 512);
        moe_descs.push(d);
    }
    let moe_slab = AlignedBuf::from_bytes(&moe_vec);
    for d in &mut moe_descs {
        d.slab_dsp_va = moe_slab.as_ptr() as usize as u32;
    }

    let exp_bufs: Vec<Vec<AlignedBuf>> = all_recs
        .iter()
        .map(|layer_recs| layer_recs.iter().map(|r| AlignedBuf::from_bytes(r)).collect())
        .collect();

    let mut dense_desc = Cq35SlabDesc {
        num_layers: 1,
        pos: 0,
        hidden_size: hs as u32,
        intermediate_size: 512,
        num_heads: cfg.num_attention_heads as u32,
        num_kv_heads: cfg.num_key_value_heads as u32,
        head_dim: cfg.head_dim as u32,
        rotary_dim: cfg.rotary_dim as u32,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_state_size: 0,
        ssm_inner_size: 0,
        kv_capacity: kv_cap as u32,
        rms_norm_eps: cfg.rms_norm_eps,
        slab_dsp_va: dense_slab.as_ptr() as usize as u32,
        state_dsp_va: 0,
        snap_dsp_va: 0,
        snap_step_stride: 0,
        attention_scale: cfg.attention_scale,
        flags: QWEN35_SLAB_FLAG_GATED_ATTN,
        conv_kernel: 0,
        sliding_window: 0,
        sw_kv_capacity: 0,
        layers: [Cq35LayerDesc::default(); 16],
    };
    dense_desc.layers[0] = ld0;

    let mut run_single_decode = |tokens: &[u32]| -> (Vec<Vec<f32>>, Vec<Vec<Cq4RouteOut>>, Vec<Vec<f32>>) {
        let mut state = AlignedBuf::zeroed(state_layout.total_bytes);
        let mut aux = [0.0f32; 128];
        let mut h_seq = Vec::new();
        let mut routes_seq = Vec::new();
        let mut la_seq = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            fill_aux(&cfg, pos, &mut aux);
            let mut h_in = vec![0.0f32; hs];
            let mut h_out = vec![0.0f32; hs];
            ws.lookup_row_f32("token_embd.weight", tok as usize, &mut h_in).unwrap();
            dense_desc.pos = pos as u32;
            dense_desc.state_dsp_va = state.as_mut_ptr() as usize as u32;
            let mut d_dummy = 0u32;
            let mut d_stats = [0u64; 17];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut d_dummy as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: (&dense_desc as *const Cq35SlabDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq35SlabDesc>() } },
                RemoteArg { buf: RemoteBuf { pv: aux.as_ptr().cast_mut().cast(), n_len: 128 * 4 } },
                RemoteArg { buf: RemoteBuf { pv: h_in.as_ptr().cast_mut().cast(), n_len: hs * 4 } },
                RemoteArg { buf: RemoteBuf { pv: h_out.as_mut_ptr().cast(), n_len: hs * 4 } },
                RemoteArg { buf: RemoteBuf { pv: (&mut d_dummy as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: d_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&d_stats) } },
            ];
            // SAFETY: all args point to live buffers matching method 12 ABI.
            let rc = unsafe { (sim.invoke)(1, remote_scalars_make(12, 4, 3), args.as_mut_ptr()) };
            assert_eq!(rc, 0, "{tag} dense layer 0 decode failed rc={rc}");
            h_in.copy_from_slice(&h_out);

            let mut routes_tok = Vec::new();
            let mut la_tok = vec![0.0f32; hs];
            for (rel, ldesc_tpl) in moe_descs.iter().enumerate() {
                let l = 1 + rel;
                let mut ld = *ldesc_tpl;
                ld.pos = pos as u32;
                ld.state_dsp_va = state.as_ptr() as usize as u32;
                let mut ro = Cq4RouteOut::default();
                let mut stats = [0u64; 4];
                let mut start_args = [
                    RemoteArg { buf: RemoteBuf { pv: (&ld as *const Cq4LayerDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq4LayerDesc>() } },
                    RemoteArg { buf: RemoteBuf { pv: aux.as_ptr().cast_mut().cast(), n_len: 128 * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: h_in.as_ptr().cast_mut().cast(), n_len: hs * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: (&mut ro as *mut Cq4RouteOut).cast(), n_len: std::mem::size_of::<Cq4RouteOut>() } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                    RemoteArg { buf: RemoteBuf { pv: la_tok.as_mut_ptr().cast(), n_len: hs * 4 } },
                ];
                // SAFETY: all args point to live buffers matching method 8 ABI.
                let rc = unsafe { (sim.invoke)(1, remote_scalars_make(8, 3, 3), start_args.as_mut_ptr()) };
                assert_eq!(rc, 0, "{tag} method 8 layer {l} failed rc={rc}");
                routes_tok.push(ro);

                let split = pos % 2 == 1 && top_k >= 8;
                if split {
                    let hit_n = top_k / 2;
                    let mut hit_step = Cq4MoeStepDesc {
                        top_k: hit_n as u32,
                        hs: hs as u32,
                        hc: 1,
                        inter: inter as u32,
                        gate_is_q4k: Q4_EXP_MODE_FITQ,
                        total_top_k: top_k as u32,
                        ..Default::default()
                    };
                    for k in 0..hit_n {
                        let eid = ro.top_idx[k] as usize;
                        hit_step.exp_dsp_va[k] = exp_bufs[l][eid].as_ptr() as usize as u32;
                        hit_step.top_w[k] = ro.top_w[k];
                        hit_step.exp_slot[k] = k as u8;
                    }
                    let mut hit_stats = [0u64; 4];
                    let mut hit_args = [
                        RemoteArg { buf: RemoteBuf { pv: (&hit_step as *const Cq4MoeStepDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq4MoeStepDesc>() } },
                        RemoteArg { buf: RemoteBuf { pv: hit_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&hit_stats) } },
                    ];
                    // SAFETY: all args point to live buffers matching method 14 ABI.
                    let rc = unsafe { (sim.invoke)(1, remote_scalars_make(14, 1, 1), hit_args.as_mut_ptr()) };
                    assert_eq!(rc, 0, "{tag} method 14 layer {l} failed rc={rc}");

                    let miss_n = top_k - hit_n;
                    let mut miss_step = Cq4MoeStepDesc {
                        top_k: miss_n as u32,
                        hs: hs as u32,
                        hc: 1,
                        inter: inter as u32,
                        gate_is_q4k: Q4_EXP_MODE_FITQ,
                        return_h_streams: 1,
                        total_top_k: top_k as u32,
                        ..Default::default()
                    };
                    for i in 0..miss_n {
                        let k = hit_n + i;
                        let eid = ro.top_idx[k] as usize;
                        miss_step.exp_dsp_va[i] = exp_bufs[l][eid].as_ptr() as usize as u32;
                        miss_step.top_w[i] = ro.top_w[k];
                        miss_step.exp_slot[i] = k as u8;
                    }
                    let mut nro = Cq4RouteOut::default();
                    let mut miss_args = [
                        RemoteArg { buf: RemoteBuf { pv: (&miss_step as *const Cq4MoeStepDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq4MoeStepDesc>() } },
                        RemoteArg { buf: RemoteBuf { pv: aux.as_ptr().cast_mut().cast(), n_len: 128 * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: (&mut nro as *mut Cq4RouteOut).cast(), n_len: std::mem::size_of::<Cq4RouteOut>() } },
                        RemoteArg { buf: RemoteBuf { pv: h_out.as_mut_ptr().cast(), n_len: hs * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                    ];
                    // SAFETY: all args point to live buffers matching method 15 ABI.
                    let rc = unsafe { (sim.invoke)(1, remote_scalars_make(15, 2, 3), miss_args.as_mut_ptr()) };
                    assert_eq!(rc, 0, "{tag} method 15 layer {l} failed rc={rc}");
                } else {
                    let mut step = Cq4MoeStepDesc {
                        top_k: top_k as u32,
                        hs: hs as u32,
                        hc: 1,
                        inter: inter as u32,
                        gate_is_q4k: Q4_EXP_MODE_FITQ,
                        return_h_streams: 1,
                        total_top_k: top_k as u32,
                        ..Default::default()
                    };
                    for k in 0..top_k {
                        let eid = ro.top_idx[k] as usize;
                        step.exp_dsp_va[k] = exp_bufs[l][eid].as_ptr() as usize as u32;
                        step.top_w[k] = ro.top_w[k];
                        step.exp_slot[k] = k as u8;
                    }
                    let mut nro = Cq4RouteOut::default();
                    let mut fin_args = [
                        RemoteArg { buf: RemoteBuf { pv: (&step as *const Cq4MoeStepDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq4MoeStepDesc>() } },
                        RemoteArg { buf: RemoteBuf { pv: aux.as_ptr().cast_mut().cast(), n_len: 128 * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: (&mut nro as *mut Cq4RouteOut).cast(), n_len: std::mem::size_of::<Cq4RouteOut>() } },
                        RemoteArg { buf: RemoteBuf { pv: h_out.as_mut_ptr().cast(), n_len: hs * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                    ];
                    // SAFETY: all args point to live buffers matching method 9 ABI.
                    let rc = unsafe { (sim.invoke)(1, remote_scalars_make(9, 2, 3), fin_args.as_mut_ptr()) };
                    assert_eq!(rc, 0, "{tag} method 9 layer {l} failed rc={rc}");
                }
                if rel == 0 && pos == 0 {
                    la_seq.push(la_tok.clone());
                }
                h_in.copy_from_slice(&h_out);
            }
            h_seq.push(h_in);
            routes_seq.push(routes_tok);
        }
        (h_seq, routes_seq, la_seq)
    };

    let tokens = [3u32, 7, 11, 19];
    let (h_single, routes_single, la_single) = run_single_decode(&tokens);

    let mut x_ref = vec![0.0f32; hs];
    x_ref.copy_from_slice(&la_single[0]);
    let ro0 = routes_single[0][0];
    let mut ref_routed = vec![0.0f32; hs];
    let mut one_out = vec![0.0f32; hs];
    for k in 0..top_k {
        let eid = ro0.top_idx[k] as usize;
        run_fitq_expert_record_a8(&all_recs[1][eid], &x_ref, &mut one_out).unwrap();
        let w = ro0.top_w[k];
        for i in 0..hs {
            ref_routed[i] += w * one_out[i];
        }
    }
    let mut ref_zero_shexp = AlignedBuf::zeroed(hs * 4);
    let mut aux0 = [0.0f32; 128];
    fill_aux(&cfg, 0, &mut aux0);
    let mut ref_state = AlignedBuf::zeroed(state_layout.total_bytes);
    let mut ref_dense_out = vec![0.0f32; hs];
    let mut h_emb = vec![0.0f32; hs];
    ws.lookup_row_f32("token_embd.weight", tokens[0] as usize, &mut h_emb).unwrap();
    dense_desc.pos = 0;
    dense_desc.state_dsp_va = ref_state.as_mut_ptr() as usize as u32;
    let mut d_dummy = 0u32;
    let mut d_stats = [0u64; 17];
    let mut d_args = [
        RemoteArg { buf: RemoteBuf { pv: (&mut d_dummy as *mut u32).cast(), n_len: 4 } },
        RemoteArg { buf: RemoteBuf { pv: (&dense_desc as *const Cq35SlabDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq35SlabDesc>() } },
        RemoteArg { buf: RemoteBuf { pv: aux0.as_ptr().cast_mut().cast(), n_len: 128 * 4 } },
        RemoteArg { buf: RemoteBuf { pv: h_emb.as_ptr().cast_mut().cast(), n_len: hs * 4 } },
        RemoteArg { buf: RemoteBuf { pv: ref_dense_out.as_mut_ptr().cast(), n_len: hs * 4 } },
        RemoteArg { buf: RemoteBuf { pv: (&mut d_dummy as *mut u32).cast(), n_len: 4 } },
        RemoteArg { buf: RemoteBuf { pv: d_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&d_stats) } },
    ];
    // SAFETY: valid method 12 args.
    assert_eq!(unsafe { (sim.invoke)(1, remote_scalars_make(12, 4, 3), d_args.as_mut_ptr()) }, 0);
    let _ = ref_zero_shexp.as_mut_ptr();
    assert!(ref_routed.iter().all(|v| v.is_finite()));

    let b = tokens.len();
    let mut state_b = AlignedBuf::zeroed(state_layout.total_bytes);
    let mut aux_b = vec![0.0f32; b * 128];
    let mut h_in_b = vec![0.0f32; b * hs];
    let mut h_out_b = vec![0.0f32; b * hs];
    for t in 0..b {
        fill_aux(&cfg, t, &mut aux_b[t * 128..(t + 1) * 128]);
        ws.lookup_row_f32("token_embd.weight", tokens[t] as usize, &mut h_in_b[t * hs..(t + 1) * hs]).unwrap();
    }
    dense_desc.pos = 0;
    dense_desc.state_dsp_va = state_b.as_mut_ptr() as usize as u32;
    let mut bd_args = [
        RemoteArg { buf: RemoteBuf { pv: (&mut d_dummy as *mut u32).cast(), n_len: 4 } },
        RemoteArg { buf: RemoteBuf { pv: (&dense_desc as *const Cq35SlabDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq35SlabDesc>() } },
        RemoteArg { buf: RemoteBuf { pv: aux_b.as_ptr().cast_mut().cast(), n_len: b * 128 * 4 } },
        RemoteArg { buf: RemoteBuf { pv: h_in_b.as_ptr().cast_mut().cast(), n_len: b * hs * 4 } },
        RemoteArg { buf: RemoteBuf { pv: h_out_b.as_mut_ptr().cast(), n_len: b * hs * 4 } },
        RemoteArg { buf: RemoteBuf { pv: (&mut d_dummy as *mut u32).cast(), n_len: 4 } },
        RemoteArg { buf: RemoteBuf { pv: d_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&d_stats) } },
    ];
    // SAFETY: valid method 12 args for batch=4.
    let rc = unsafe { (sim.invoke)(1, remote_scalars_make(12, 4, 3), bd_args.as_mut_ptr()) };
    assert_eq!(rc, 0, "{tag} dense layer 0 batch failed rc={rc}");
    h_in_b.copy_from_slice(&h_out_b);

    let fitq_flags = Q4P_FLAG_FITQ | if shared_gu { Q4P_FLAG_FITQ_SHARED_GU } else { 0 };
    for (rel, ldesc_tpl) in moe_descs.iter().enumerate() {
        let l = 1 + rel;
        let mut ld = *ldesc_tpl;
        ld.pos = 0;
        ld.state_dsp_va = state_b.as_ptr() as usize as u32;
        let trunk_desc = Cq4PrefillDesc {
            op_code: 0,
            batch: b as u32,
            flags: 1,
            hs: hs as u32,
            hc: 1,
            inter: inter as u32,
            top_k: top_k as u32,
            layer: ld,
            ..Default::default()
        };
        let mut routes_b = vec![Cq4RouteOut::default(); b];
        let mut stats = [0u64; 4];
        let mut t_args = [
            RemoteArg { buf: RemoteBuf { pv: (&trunk_desc as *const Cq4PrefillDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq4PrefillDesc>() } },
            RemoteArg { buf: RemoteBuf { pv: aux_b.as_ptr().cast_mut().cast(), n_len: b * 128 * 4 } },
            RemoteArg { buf: RemoteBuf { pv: h_in_b.as_ptr().cast_mut().cast(), n_len: b * hs * 4 } },
            RemoteArg { buf: RemoteBuf { pv: routes_b.as_mut_ptr().cast(), n_len: b * std::mem::size_of::<Cq4RouteOut>() } },
            RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
        ];
        // SAFETY: valid method 16 op_code=0 args.
        let rc = unsafe { (sim.invoke)(1, remote_scalars_make(16, 3, 2), t_args.as_mut_ptr()) };
        assert_eq!(rc, 0, "{tag} method 16 trunk layer {l} failed rc={rc}");

        let mut groups_map: std::collections::BTreeMap<u32, Cq4ExpGroup> =
            std::collections::BTreeMap::new();
        for (t, ro) in routes_b.iter().enumerate() {
            for k in 0..top_k {
                let eid = ro.top_idx[k];
                let g = groups_map.entry(eid).or_insert_with(|| Cq4ExpGroup {
                    exp_dsp_va: exp_bufs[l][eid as usize].as_ptr() as usize as u32,
                    ..Default::default()
                });
                let idx = g.n_toks as usize;
                g.tok_idx[idx] = t as u8;
                g.tok_k[idx] = k as u8;
                g.tok_w[idx] = ro.top_w[k];
                g.n_toks += 1;
            }
        }
        let groups: Vec<Cq4ExpGroup> = groups_map.into_values().collect();
        let mid = groups.len() / 2;
        let chunks: Vec<(&[Cq4ExpGroup], u32)> = if mid > 0 {
            vec![(&groups[..mid], 1), (&groups[mid..], 2 | 4)]
        } else {
            vec![(&groups[..], 1 | 2 | 4)]
        };
        for (cg, fl) in chunks {
            let mdesc = Cq4PrefillDesc {
                op_code: 1,
                batch: b as u32,
                flags: fl | fitq_flags,
                hs: hs as u32,
                hc: 1,
                inter: inter as u32,
                n_groups: cg.len() as u32,
                top_k: top_k as u32,
                ..Default::default()
            };
            let mut m_args = [
                RemoteArg { buf: RemoteBuf { pv: (&mdesc as *const Cq4PrefillDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq4PrefillDesc>() } },
                RemoteArg { buf: RemoteBuf { pv: cg.as_ptr().cast_mut().cast(), n_len: std::mem::size_of_val(cg) } },
                RemoteArg { buf: RemoteBuf { pv: h_out_b.as_mut_ptr().cast(), n_len: b * hs * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            // SAFETY: valid method 16 op_code=1 args.
            let rc = unsafe { (sim.invoke)(1, remote_scalars_make(16, 2, 2), m_args.as_mut_ptr()) };
            assert_eq!(rc, 0, "{tag} method 16 moe layer {l} failed rc={rc}");
        }
        h_in_b.copy_from_slice(&h_out_b);
    }

    for t in 0..b {
        let (ma, mr) = max_abs_rel(&h_in_b[t * hs..(t + 1) * hs], &h_single[t]);
        assert!(
            ma < 1e-2 && mr < 5e-3,
            "{tag} batch vs single decode mismatch at t={t}: max_abs={ma:.6} rel={mr:.6}"
        );
    }

    let mut snap_buf = AlignedBuf::zeroed((b - 1) * 4096);
    let mut state_v = AlignedBuf::zeroed(state_layout.total_bytes);
    let mut h_ver_in = vec![0.0f32; b * hs];
    let mut h_ver_out = vec![0.0f32; b * hs];
    for t in 0..b {
        ws.lookup_row_f32("token_embd.weight", tokens[t] as usize, &mut h_ver_in[t * hs..(t + 1) * hs]).unwrap();
    }
    dense_desc.pos = 0;
    dense_desc.state_dsp_va = state_v.as_mut_ptr() as usize as u32;
    dense_desc.snap_dsp_va = snap_buf.as_mut_ptr() as usize as u32;
    dense_desc.snap_step_stride = 4096;
    let mut vd_args = [
        RemoteArg { buf: RemoteBuf { pv: (&mut d_dummy as *mut u32).cast(), n_len: 4 } },
        RemoteArg { buf: RemoteBuf { pv: (&dense_desc as *const Cq35SlabDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq35SlabDesc>() } },
        RemoteArg { buf: RemoteBuf { pv: aux_b.as_ptr().cast_mut().cast(), n_len: b * 128 * 4 } },
        RemoteArg { buf: RemoteBuf { pv: h_ver_in.as_ptr().cast_mut().cast(), n_len: b * hs * 4 } },
        RemoteArg { buf: RemoteBuf { pv: h_ver_out.as_mut_ptr().cast(), n_len: b * hs * 4 } },
        RemoteArg { buf: RemoteBuf { pv: (&mut d_dummy as *mut u32).cast(), n_len: 4 } },
        RemoteArg { buf: RemoteBuf { pv: d_stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&d_stats) } },
    ];
    // SAFETY: valid verify batch args for dense layer 0.
    assert_eq!(unsafe { (sim.invoke)(1, remote_scalars_make(12, 4, 3), vd_args.as_mut_ptr()) }, 0);
    h_ver_in.copy_from_slice(&h_ver_out);
    for (rel, ldesc_tpl) in moe_descs.iter().enumerate() {
        let l = 1 + rel;
        let mut ld = *ldesc_tpl;
        ld.pos = 0;
        ld.state_dsp_va = state_v.as_ptr() as usize as u32;
        let trunk_desc = Cq4PrefillDesc {
            op_code: 0,
            batch: b as u32,
            flags: 1,
            hs: hs as u32,
            hc: 1,
            inter: inter as u32,
            snap_dsp_va: snap_buf.as_ptr() as usize as u32,
            snap_step_stride: 4096,
            top_k: top_k as u32,
            layer: ld,
            ..Default::default()
        };
        let mut routes_b = vec![Cq4RouteOut::default(); b];
        let mut stats = [0u64; 4];
        let mut t_args = [
            RemoteArg { buf: RemoteBuf { pv: (&trunk_desc as *const Cq4PrefillDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq4PrefillDesc>() } },
            RemoteArg { buf: RemoteBuf { pv: aux_b.as_ptr().cast_mut().cast(), n_len: b * 128 * 4 } },
            RemoteArg { buf: RemoteBuf { pv: h_ver_in.as_ptr().cast_mut().cast(), n_len: b * hs * 4 } },
            RemoteArg { buf: RemoteBuf { pv: routes_b.as_mut_ptr().cast(), n_len: b * std::mem::size_of::<Cq4RouteOut>() } },
            RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
        ];
        // SAFETY: valid verify trunk args.
        assert_eq!(unsafe { (sim.invoke)(1, remote_scalars_make(16, 3, 2), t_args.as_mut_ptr()) }, 0);
        let mut groups_map: std::collections::BTreeMap<u32, Cq4ExpGroup> =
            std::collections::BTreeMap::new();
        for (t, ro) in routes_b.iter().enumerate() {
            for k in 0..top_k {
                let eid = ro.top_idx[k];
                let g = groups_map.entry(eid).or_insert_with(|| Cq4ExpGroup {
                    exp_dsp_va: exp_bufs[l][eid as usize].as_ptr() as usize as u32,
                    ..Default::default()
                });
                let idx = g.n_toks as usize;
                g.tok_idx[idx] = t as u8;
                g.tok_k[idx] = k as u8;
                g.tok_w[idx] = ro.top_w[k];
                g.n_toks += 1;
            }
        }
        let groups: Vec<Cq4ExpGroup> = groups_map.into_values().collect();
        let mdesc = Cq4PrefillDesc {
            op_code: 1,
            batch: b as u32,
            flags: 1 | 2 | 4 | fitq_flags,
            hs: hs as u32,
            hc: 1,
            inter: inter as u32,
            n_groups: groups.len() as u32,
            top_k: top_k as u32,
            ..Default::default()
        };
        let mut m_args = [
            RemoteArg { buf: RemoteBuf { pv: (&mdesc as *const Cq4PrefillDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq4PrefillDesc>() } },
            RemoteArg { buf: RemoteBuf { pv: groups.as_ptr().cast_mut().cast(), n_len: std::mem::size_of_val(&groups) } },
            RemoteArg { buf: RemoteBuf { pv: h_ver_out.as_mut_ptr().cast(), n_len: b * hs * 4 } },
            RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
        ];
        // SAFETY: valid verify moe args.
        assert_eq!(unsafe { (sim.invoke)(1, remote_scalars_make(16, 2, 2), m_args.as_mut_ptr()) }, 0);
        h_ver_in.copy_from_slice(&h_ver_out);
    }
    for t in 0..b {
        let (ma, mr) = max_abs_rel(&h_ver_in[t * hs..(t + 1) * hs], &h_single[t]);
        assert!(
            ma < 1e-2 && mr < 5e-3,
            "{tag} verify vs single decode mismatch at t={t}: max_abs={ma:.6} rel={mr:.6}"
        );
    }

    let _ = std::fs::remove_file(&path);
}

fn run_expert_parity_check(sim: &Arc<HostSimLib>, label: &str, top_k: usize, shared_gu: bool) {
    let _g = sim.lock.lock().unwrap();
    let hs = 512usize;
    let inter = 512usize;
    let num_experts = top_k;
    let codes = ["fq1p5", "fq2", "fq2p5", "fq3", "fq3p5", "fq4"];
    let mut rng = Rng(0xA5A5_F0F0_1122_3344 ^ ((top_k as u64) << 8) ^ (shared_gu as u64));
    let sh_signs = shared_gu.then(|| rng.sign_words(hs));
    let recs: Vec<AlignedBuf> = (0..num_experts)
        .map(|k| {
            let r = make_fitq_record(
                hs,
                inter,
                codes[k % codes.len()],
                codes[(k * 2 + 1) % codes.len()],
                sh_signs.as_deref(),
                &mut rng,
            );
            AlignedBuf::from_bytes(&r)
        })
        .collect();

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
    let ones_hs: Vec<u8> = vec![1.0f32; hs].iter().flat_map(|v| v.to_le_bytes()).collect();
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
    let router_zero = vec![0u8; num_experts * hs * 4];
    let router_f32_off = push_bytes(&mut slab_vec, &router_zero);
    let bias_f32: Vec<u8> = (0..num_experts)
        .flat_map(|k| (0.1 * (k + 1) as f32).to_le_bytes())
        .collect();
    let router_bias_f32_off = push_bytes(&mut slab_vec, &bias_f32);
    let sg_b = zero_q(512, hs);
    let shexp_gate_qs_off = push_bytes(&mut slab_vec, &sg_b);
    let shexp_gate_sc_off = shexp_gate_qs_off + q4_g32_scales_offset(512, hs) as u32;
    let su_b = zero_q(512, hs);
    let shexp_up_qs_off = push_bytes(&mut slab_vec, &su_b);
    let shexp_up_sc_off = shexp_up_qs_off + q4_g32_scales_offset(512, hs) as u32;
    let sd_b = zero_q(hs, 512);
    let shexp_down_qs_off = push_bytes(&mut slab_vec, &sd_b);
    let shexp_down_sc_off = shexp_down_qs_off + q4_g32_scales_offset(hs, 512) as u32;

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
        num_experts: num_experts as u32,
        top_k: top_k as u32,
        shexp_inter: 512,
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
        routed_scaling: 3.66,
        router_norm_eps: 1e-20,
        layer_idx: 1,
        ..Default::default()
    };

    let h_in: Vec<f32> = (0..hs).map(|_| rng.f32(0.5)).collect();
    let mut aux = [0.0f32; 128];
    for k in 0..32 {
        aux[k] = 1.0;
    }
    let mut ro = Cq4RouteOut::default();
    let mut la_x = vec![0.0f32; hs];
    let mut stats = [0u64; 4];
    let mut start_args = [
        RemoteArg { buf: RemoteBuf { pv: (&ldesc as *const Cq4LayerDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq4LayerDesc>() } },
        RemoteArg { buf: RemoteBuf { pv: aux.as_ptr().cast_mut().cast(), n_len: 128 * 4 } },
        RemoteArg { buf: RemoteBuf { pv: h_in.as_ptr().cast_mut().cast(), n_len: hs * 4 } },
        RemoteArg { buf: RemoteBuf { pv: (&mut ro as *mut Cq4RouteOut).cast(), n_len: std::mem::size_of::<Cq4RouteOut>() } },
        RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
        RemoteArg { buf: RemoteBuf { pv: la_x.as_mut_ptr().cast(), n_len: hs * 4 } },
    ];
    // SAFETY: valid method 8 args for zero-attn/zero-shexp parity harness.
    let rc = unsafe { (sim.invoke)(1, remote_scalars_make(8, 3, 3), start_args.as_mut_ptr()) };
    assert_eq!(rc, 0, "{label} parity method 8 failed rc={rc}");

    let mut step = Cq4MoeStepDesc {
        top_k: top_k as u32,
        hs: hs as u32,
        hc: 1,
        inter: inter as u32,
        gate_is_q4k: Q4_EXP_MODE_FITQ,
        return_h_streams: 1,
        total_top_k: top_k as u32,
        ..Default::default()
    };
    let mut ref_out = vec![0.0f32; hs];
    let mut one_out = vec![0.0f32; hs];
    for k in 0..top_k {
        let eid = ro.top_idx[k] as usize;
        let w = ro.top_w[k];
        step.exp_dsp_va[k] = recs[eid].as_ptr() as usize as u32;
        step.top_w[k] = w;
        step.exp_slot[k] = k as u8;
        run_fitq_expert_record_a8(recs[eid].as_slice(), &la_x, &mut one_out).unwrap();
        for i in 0..hs {
            ref_out[i] += w * one_out[i];
        }
    }

    let mut h_out = vec![0.0f32; hs];
    let mut nro = Cq4RouteOut::default();
    let mut fin_args = [
        RemoteArg { buf: RemoteBuf { pv: (&step as *const Cq4MoeStepDesc).cast_mut().cast(), n_len: std::mem::size_of::<Cq4MoeStepDesc>() } },
        RemoteArg { buf: RemoteBuf { pv: aux.as_ptr().cast_mut().cast(), n_len: 128 * 4 } },
        RemoteArg { buf: RemoteBuf { pv: (&mut nro as *mut Cq4RouteOut).cast(), n_len: std::mem::size_of::<Cq4RouteOut>() } },
        RemoteArg { buf: RemoteBuf { pv: h_out.as_mut_ptr().cast(), n_len: hs * 4 } },
        RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
    ];
    // SAFETY: valid method 9 args.
    let rc = unsafe { (sim.invoke)(1, remote_scalars_make(9, 2, 3), fin_args.as_mut_ptr()) };
    assert_eq!(rc, 0, "{label} parity method 9 failed rc={rc}");

    let dsp_delta: Vec<f32> = (0..hs).map(|i| h_out[i] - h_in[i]).collect();
    let (ma, mr) = max_abs_rel(&dsp_delta, &ref_out);
    assert!(
        ma < 5e-3 && mr < 5e-3,
        "{label} k={top_k} sg={shared_gu} DSP vs run_fitq_expert_record_a8 mismatch: max_abs={ma:.6} rel={mr:.6}"
    );
}

#[test]
fn minicpm5_fitq_dsp_v75_top12_and_top16() {
    let sim = build_host_sim_so(75, 8 * 1024 * 1024);
    run_full_sim_suite(&sim, "v75", 12, true);
    run_full_sim_suite(&sim, "v75", 16, true);
    run_full_sim_suite(&sim, "v75", 16, false);
    run_expert_parity_check(&sim, "v75", 12, true);
    run_expert_parity_check(&sim, "v75", 16, true);
    run_expert_parity_check(&sim, "v75", 16, false);
}

#[test]
fn minicpm5_fitq_dsp_v68_top12_and_top16() {
    let sim = build_host_sim_so(68, 4 * 1024 * 1024);
    run_full_sim_suite(&sim, "v68", 12, true);
    run_full_sim_suite(&sim, "v68", 16, true);
    run_full_sim_suite(&sim, "v68", 16, false);
    run_expert_parity_check(&sim, "v68", 12, true);
    run_expert_parity_check(&sim, "v68", 16, true);
    run_expert_parity_check(&sim, "v68", 16, false);
}
