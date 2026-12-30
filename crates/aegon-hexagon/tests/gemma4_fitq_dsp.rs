use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::fitq::{
    FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record,
};
use aegon_core::format::{AegonWriter, ArchId, DATA_ALIGN, DType, align_up};
use aegon_core::handoff::KvFormat;
use aegon_core::quant::{
    q4_g32_scales_offset, q4_g32_total_bytes, q4_row_stride_bytes, quantize_act_q8_g32,
    quantize_row_packed_q4_g32, quantize_row_q4_g32,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_cpu::kernels::gemv_view_pool;
use aegon_cpu::pool::CpuPool;
use aegon_hexagon::fastrpc::{RemoteArg, RemoteBuf, remote_scalars_make};
use aegon_hexagon::gemma4_dsp::{
    check_gemma4_hexagon_memory_budget_with_window, compute_gemma4_hexagon_kv_layout_with_format,
    max_hexagon_ctx, planned_gemma4_hexagon_bytes_with_format,
};
use aegon_hexagon::qwen35_dsp::{
    HEXAGON_DENSE_MAPPED_RPCMEM_BYTES, HEXAGON_LEGACY_MAPPED_RPCMEM_BYTES,
    hexagon_window_bytes_for_arch,
};

const MAX_SLAB_LAYERS: usize = 16;
const KV_FMT_Q8: u32 = 2;
const RTLD_NOW: c_int = 2;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type FnSkelInvoke = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> c_int;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestGemma4LayerDesc {
    layer_idx: u32,
    is_sliding: u32,
    is_kv_shared: u32,
    kv_cache_idx: u32,
    head_dim: u32,
    q_dim: u32,
    kv_dim: u32,
    kv_capacity: u32,
    kv_k_off: u32,
    kv_v_off: u32,
    layer_scalar: f32,
    in_norm_off: u32,
    post_attn_norm_off: u32,
    pre_ffn_norm_off: u32,
    post_ffn_norm_off: u32,
    post_ple_norm_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    q_qs_off: u32,
    q_sc_off: u32,
    k_qs_off: u32,
    k_sc_off: u32,
    v_qs_off: u32,
    v_sc_off: u32,
    o_qs_off: u32,
    o_sc_off: u32,
    gate_qs_off: u32,
    gate_sc_off: u32,
    up_qs_off: u32,
    up_sc_off: u32,
    down_qs_off: u32,
    down_sc_off: u32,
    ple_gate_qs_off: u32,
    ple_gate_sc_off: u32,
    ple_proj_qs_off: u32,
    ple_proj_sc_off: u32,
    q3_mask: u32,
    q_hi_off: u32,
    k_hi_off: u32,
    v_hi_off: u32,
    o_hi_off: u32,
    gate_hi_off: u32,
    up_hi_off: u32,
    down_hi_off: u32,
    ple_gate_hi_off: u32,
    ple_proj_hi_off: u32,
    mat_dtypes: u32,
    had_log2_pack: u32,
    fitq_mask: u32,
}
const _: () = assert!(std::mem::size_of::<TestGemma4LayerDesc>() == 196);

#[repr(C)]
#[derive(Clone, Copy)]
struct TestGemma4SlabDesc {
    num_layers: u32,
    pos: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ple_dim: u32,
    rms_norm_eps: f32,
    slab_dsp_va: u32,
    kv_dsp_va: u32,
    sliding_window: u32,
    kv_format: u32,
    layers: [TestGemma4LayerDesc; MAX_SLAB_LAYERS],
}
const _: () = assert!(std::mem::size_of::<TestGemma4SlabDesc>() == 48 + MAX_SLAB_LAYERS * 196);

struct HostSimLib {
    invoke: FnSkelInvoke,
    lock: Mutex<()>,
}

// SAFETY: Access to the emulated DSP global context is serialized by `self.lock`.
unsafe impl Send for HostSimLib {}
// SAFETY: Access to the emulated DSP global context is serialized by `self.lock`.
unsafe impl Sync for HostSimLib {}

fn build_host_sim_so() -> &'static PathBuf {
    static SO: OnceLock<PathBuf> = OnceLock::new();
    SO.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
        let src = dsp_dir.join("aegon_dsp_skel.c");
        let so_path = std::env::temp_dir().join(format!(
            "libaegon_gemma4_fitq_emu_{}.so",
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
            .arg(format!("-I{}", dsp_dir.display()))
            .arg(&src)
            .arg("-o")
            .arg(&so_path)
            .arg("-lm")
            .status()
            .expect("compile host emulator aegon_dsp_skel.c");
        assert!(status.success(), "compiling host emulator failed");
        so_path
    })
}

fn open_host_sim(tag: &str, vtcm_bytes: u32) -> Arc<HostSimLib> {
    let base_so = build_host_sim_so();
    let so_path = std::env::temp_dir().join(format!(
        "libaegon_gemma4_fitq_emu_{tag}_{}.so",
        std::process::id()
    ));
    std::fs::copy(base_so, &so_path).expect("copy host sim so");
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
    assert_eq!(rc, 0, "op_init({tag}, vtcm={vtcm_bytes}) failed rc={rc}");
    assert_eq!(
        (init_out[5] >> 40) & 1,
        1,
        "expected HMX enabled for {tag} vtcm={vtcm_bytes}"
    );
    Arc::new(HostSimLib {
        invoke,
        lock: Mutex::new(()),
    })
}

fn sim_8m() -> &'static Arc<HostSimLib> {
    static LIB: OnceLock<Arc<HostSimLib>> = OnceLock::new();
    LIB.get_or_init(|| open_host_sim("8m", 8 * 1024 * 1024))
}

fn sim_4m() -> &'static Arc<HostSimLib> {
    static LIB: OnceLock<Arc<HostSimLib>> = OnceLock::new();
    LIB.get_or_init(|| open_host_sim("4m", 4 * 1024 * 1024))
}

fn rng_u64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

fn rng_f32(s: &mut u64, amp: f32) -> f32 {
    let u = ((rng_u64(s) >> 11) as f64) / ((1u64 << 53) as f64);
    ((u * 2.0 - 1.0) * amp as f64) as f32
}

fn make_sign_words(len: usize, rng: &mut u64) -> Vec<u32> {
    let nw = len.div_ceil(32);
    (0..nw).map(|_| rng_u64(rng) as u32).collect()
}

fn make_fitq_record(
    rows: usize,
    cols: usize,
    code_name: &str,
    rot_in: usize,
    rot_out: usize,
    rng: &mut u64,
) -> Vec<u8> {
    let s_row: Vec<f32> = if code_name == "plain8" {
        (0..rows)
            .map(|_| 0.0005 * (0.5 + 0.5 * ((rng_u64(rng) & 255) as f32 / 255.0)))
            .collect()
    } else {
        (0..rows)
            .map(|_| 0.008 * (0.5 + 0.5 * ((rng_u64(rng) & 255) as f32 / 255.0)))
            .collect()
    };
    let in_sw = (rot_in > 1).then(|| make_sign_words(cols, rng));
    let out_sw = (rot_out > 1).then(|| make_sign_words(rows, rng));
    let (code_id, unit, raw) = if code_name == "plain8" {
        let b: Vec<u8> = (0..rows * cols).map(|_| (rng_u64(rng) & 255) as u8).collect();
        (FITQ_PLAIN8_CODE_ID, 1.0f32, b)
    } else {
        let spec = fitq_code_by_name(code_name).unwrap();
        let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
        let b: Vec<u8> = (0..nw)
            .flat_map(|_| (rng_u64(rng) as u32).to_le_bytes())
            .collect();
        (spec.id, 0.0625f32, b)
    };
    pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id,
            rot_in,
            rot_out,
            unit,
            streams_or_u8: &raw,
            s_row: &s_row,
            out_signs_words: out_sw.as_deref(),
            in_signs_words: in_sw.as_deref(),
        },
    )
    .unwrap()
    .0
}

fn make_q4_rowpacked(rows: usize, cols: usize, rng: &mut u64) -> Vec<u8> {
    let stride = q4_row_stride_bytes(cols);
    let mut out = vec![0u8; rows * stride];
    let mut f32_row = vec![0.0f32; cols];
    for r in 0..rows {
        for v in &mut f32_row {
            *v = rng_f32(rng, 0.05);
        }
        quantize_row_packed_q4_g32(&f32_row, &mut out[r * stride..(r + 1) * stride]);
    }
    out
}

fn make_q4_soa(rows: usize, cols: usize, rng: &mut u64) -> Vec<u8> {
    let sc_off = q4_g32_scales_offset(rows, cols);
    let total = q4_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total];
    let q_stride = cols / 2;
    let ng = cols / 32;
    let s_stride = ng * 2;
    let mut f32_row = vec![0.0f32; cols];
    let mut sc = vec![0u16; ng];
    for r in 0..rows {
        for v in &mut f32_row {
            *v = rng_f32(rng, 0.05);
        }
        quantize_row_q4_g32(
            &f32_row,
            &mut out[r * q_stride..(r + 1) * q_stride],
            &mut sc,
        );
        for g in 0..ng {
            out[sc_off + r * s_stride + g * 2..sc_off + r * s_stride + g * 2 + 2]
                .copy_from_slice(&sc[g].to_le_bytes());
        }
    }
    out
}

fn make_f32_norm(len: usize, rng: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        let v = 1.0f32 + rng_f32(rng, 0.05);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn minimal_tok_bytes(vocab_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"AEGTOK1\0");
    out.extend_from_slice(&(vocab_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    for i in 0..256u32 {
        out.extend_from_slice(&i.to_le_bytes());
    }
    for i in 0..vocab_size {
        let s = format!("t{i}");
        let b = s.as_bytes();
        out.extend_from_slice(&(b.len() as u16).to_le_bytes());
        out.extend_from_slice(b);
    }
    out.push(0u8);
    out
}

struct TempPack {
    path: PathBuf,
}

impl Drop for TempPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gemma4PackMode {
    AllFitq,
    AllQ4,
    MixedFitqQ4,
}

fn build_gemma4_e2b_fitq_pack(seed: u64, mode: Gemma4PackMode) -> (Gemma4Config, TempPack) {
    let vocab = 128usize;
    let hs = 256usize;
    let inter = 512usize;
    let n_layers = 4usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 64usize;
    let ple_dim = 256usize;
    let cfg = Gemma4Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: inter,
        use_double_wide_mlp: true,
        num_hidden_layers: n_layers,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd,
        global_head_dim: hd,
        sliding_window: 16,
        num_kv_shared_layers: 2,
        hidden_size_per_layer_input: ple_dim,
        vocab_size_per_layer_input: vocab,
        rms_norm_eps: 1e-6,
        final_logit_softcapping: 30.0,
        rope_theta_sliding: 10000.0,
        rope_theta_full: 1_000_000.0,
        partial_rotary_factor_full: 0.25,
        tie_word_embeddings: true,
        bos_token_id: 2,
        eos_token_ids: vec![1],
        layer_types: vec![
            LayerType::Sliding,
            LayerType::Full,
            LayerType::Sliding,
            LayerType::Full,
        ],
    };
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "aegon_g4_fitq_dsp_{}_{seq}.aegon",
        std::process::id()
    ));
    let mut wr = AegonWriter::create(
        &path,
        ArchId::Gemma4Text,
        &cfg.to_json_bytes(),
        &minimal_tok_bytes(vocab),
    )
    .unwrap();
    let mut rng = seed;
    let emb = make_q4_rowpacked(vocab, hs, &mut rng);
    let fn_b = make_f32_norm(hs, &mut rng);
    wr.add_tensor("embed", DType::Q4G32, &[vocab as u64, hs as u64], &emb)
        .unwrap();
    wr.add_tensor("final_norm", DType::F32, &[hs as u64], &fn_b)
        .unwrap();

    let ple = make_q4_rowpacked(vocab, n_layers * ple_dim, &mut rng);
    let ple_mp = make_q4_soa(n_layers * ple_dim, hs, &mut rng);
    let ple_pn = make_f32_norm(ple_dim, &mut rng);
    wr.add_tensor(
        "ple",
        DType::Q4G32,
        &[vocab as u64, (n_layers * ple_dim) as u64],
        &ple,
    )
    .unwrap();
    wr.add_tensor(
        "ple_model_proj",
        DType::Q4G32,
        &[(n_layers * ple_dim) as u64, hs as u64],
        &ple_mp,
    )
    .unwrap();
    wr.add_tensor("ple_proj_norm", DType::F32, &[ple_dim as u64], &ple_pn)
        .unwrap();

    let code_specs: [(&str, usize, usize); 7] = [
        ("fq2p5", 64, 1),
        ("fq2p5", 64, 32),
        ("fq2p5", 256, 64),
        ("fq4", 64, 1),
        ("fq4", 64, 32),
        ("plain8", 1, 1),
        ("plain8", 64, 32),
    ];

    for l in 0..n_layers {
        let p = format!("l{l}");
        let shared = cfg.is_kv_shared(l);
        let li = cfg.layer_intermediate_size(l);
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        for nm in ["in_norm", "post_attn_norm", "pre_ffn_norm", "post_ffn_norm", "post_ple_norm"] {
            let b = make_f32_norm(hs, &mut rng);
            wr.add_tensor(&format!("{p}.{nm}"), DType::F32, &[hs as u64], &b)
                .unwrap();
        }
        let qn = make_f32_norm(hd, &mut rng);
        wr.add_tensor(&format!("{p}.q_norm"), DType::F32, &[hd as u64], &qn)
            .unwrap();
        if !shared {
            let kn = make_f32_norm(hd, &mut rng);
            wr.add_tensor(&format!("{p}.k_norm"), DType::F32, &[hd as u64], &kn)
                .unwrap();
        }
        let sc = 1.0f32.to_le_bytes();
        wr.add_tensor(&format!("{p}.scalar"), DType::F32, &[1], &sc)
            .unwrap();
        let pg = make_q4_soa(ple_dim, hs, &mut rng);
        let pp = make_q4_soa(hs, ple_dim, &mut rng);
        wr.add_tensor(&format!("{p}.ple_gate"), DType::Q4G32, &[ple_dim as u64, hs as u64], &pg)
            .unwrap();
        wr.add_tensor(&format!("{p}.ple_proj"), DType::Q4G32, &[hs as u64, ple_dim as u64], &pp)
            .unwrap();

        let mut add_mat = |suf: &str, r: usize, c: usize, idx: usize| {
            let name = format!("{p}.{suf}");
            let use_fitq = match mode {
                Gemma4PackMode::AllFitq => true,
                Gemma4PackMode::AllQ4 => false,
                Gemma4PackMode::MixedFitqQ4 => matches!(suf, "q" | "gate"),
            };
            if use_fitq {
                let (cn, ri, ro) = code_specs[(l * 5 + idx) % code_specs.len()];
                let rec = make_fitq_record(r, c, cn, ri, ro, &mut rng);
                wr.add_tensor_with_flags(&name, DType::Fitq, &[r as u64, c as u64], 0, &rec)
                    .unwrap();
            } else {
                let q4 = make_q4_soa(r, c, &mut rng);
                wr.add_tensor(&name, DType::Q4G32, &[r as u64, c as u64], &q4)
                    .unwrap();
            }
        };
        add_mat("q", q_dim, hs, 0);
        if !shared {
            add_mat("k", kv_dim, hs, 1);
            add_mat("v", kv_dim, hs, 2);
        }
        add_mat("o", hs, q_dim, 3);
        add_mat("gate", li, hs, 4);
        add_mat("up", li, hs, 5);
        add_mat("down", hs, li, 6);
    }

    wr.finish().unwrap();
    (cfg, TempPack { path })
}

struct PackedSlab {
    bytes: Vec<u8>,
    desc: TestGemma4SlabDesc,
}

fn pack_slab(
    weights: &WeightSource,
    cfg: &Gemma4Config,
    start: usize,
    end: usize,
    kv_offsets: &[(u32, u32, u32)],
) -> PackedSlab {
    let hs = cfg.hidden_size;
    let ple_dim = cfg.hidden_size_per_layer_input;
    let mut bytes = Vec::<u8>::new();
    let push_aligned = |buf: &mut Vec<u8>, src: &[u8]| -> u32 {
        let off = align_up(buf.len() as u64, DATA_ALIGN) as usize;
        buf.resize(off, 0);
        buf.extend_from_slice(src);
        off as u32
    };
    let push_norm = |buf: &mut Vec<u8>, name: &str| -> u32 {
        let v = weights.read_f32_vec(name).unwrap();
        let mut raw = Vec::with_capacity(v.len() * 4);
        for &x in &v {
            raw.extend_from_slice(&x.to_le_bytes());
        }
        push_aligned(buf, &raw)
    };
    let push_mat = |buf: &mut Vec<u8>, name: &str, rows: usize, cols: usize| -> (u32, u32, u32) {
        if weights.is_fitq(name) {
            let (rec, _) = weights.fitq_matrix_bytes(name).unwrap();
            let off = push_aligned(buf, rec);
            (off, off, 5)
        } else {
            let sz = weights.q4_soa_size_bytes(name).unwrap();
            let mut tmp = vec![0u8; sz];
            weights.write_matrix_as_q4_soa(name, &mut tmp).unwrap();
            let off = push_aligned(buf, &tmp);
            (off, off + q4_g32_scales_offset(rows, cols) as u32, 0)
        }
    };

    let mut layers = [TestGemma4LayerDesc::default(); MAX_SLAB_LAYERS];
    for (li, l) in (start..end).enumerate() {
        let p = format!("l{l}");
        let shared = cfg.is_kv_shared(l);
        let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
        let kv_idx = cfg.kv_cache_layer(l);
        let hd = cfg.layer_head_dim(l);
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;
        let inter = cfg.layer_intermediate_size(l);
        let (kv_k_off, kv_v_off, kv_cap) = kv_offsets[kv_idx];

        let in_norm_off = push_norm(&mut bytes, &format!("{p}.in_norm"));
        let post_attn_norm_off = push_norm(&mut bytes, &format!("{p}.post_attn_norm"));
        let pre_ffn_norm_off = push_norm(&mut bytes, &format!("{p}.pre_ffn_norm"));
        let post_ffn_norm_off = push_norm(&mut bytes, &format!("{p}.post_ffn_norm"));
        let post_ple_norm_off = if ple_dim > 0 {
            push_norm(&mut bytes, &format!("{p}.post_ple_norm"))
        } else {
            0
        };
        let q_norm_off = push_norm(&mut bytes, &format!("{p}.q_norm"));
        let k_norm_off = if !shared {
            push_norm(&mut bytes, &format!("{p}.k_norm"))
        } else {
            0
        };
        let scalar = weights.read_f32_vec(&format!("{p}.scalar")).unwrap()[0];

        let mut fitq_mask = 0u32;
        let (q_qs_off, q_sc_off, q_dt) = push_mat(&mut bytes, &format!("{p}.q"), q_dim, hs);
        if q_dt == 5 { fitq_mask |= 1 << 0; }
        let (k_qs_off, k_sc_off, v_qs_off, v_sc_off) = if !shared {
            let (ko, ks, kd) = push_mat(&mut bytes, &format!("{p}.k"), kv_dim, hs);
            if kd == 5 { fitq_mask |= 1 << 1; }
            let (vo, vs, vd) = push_mat(&mut bytes, &format!("{p}.v"), kv_dim, hs);
            if vd == 5 { fitq_mask |= 1 << 2; }
            (ko, ks, vo, vs)
        } else {
            (0, 0, 0, 0)
        };
        let (o_qs_off, o_sc_off, o_dt) = push_mat(&mut bytes, &format!("{p}.o"), hs, q_dim);
        if o_dt == 5 { fitq_mask |= 1 << 3; }
        let (gate_qs_off, gate_sc_off, g_dt) = push_mat(&mut bytes, &format!("{p}.gate"), inter, hs);
        if g_dt == 5 { fitq_mask |= 1 << 4; }
        let (up_qs_off, up_sc_off, u_dt) = push_mat(&mut bytes, &format!("{p}.up"), inter, hs);
        if u_dt == 5 { fitq_mask |= 1 << 5; }
        let (down_qs_off, down_sc_off, d_dt) = push_mat(&mut bytes, &format!("{p}.down"), hs, inter);
        if d_dt == 5 { fitq_mask |= 1 << 6; }
        let (ple_gate_qs_off, ple_gate_sc_off, ple_proj_qs_off, ple_proj_sc_off) = if ple_dim > 0 {
            let (pgo, pgs, _) = push_mat(&mut bytes, &format!("{p}.ple_gate"), ple_dim, hs);
            let (ppo, pps, _) = push_mat(&mut bytes, &format!("{p}.ple_proj"), hs, ple_dim);
            (pgo, pgs, ppo, pps)
        } else {
            (0, 0, 0, 0)
        };

        layers[li] = TestGemma4LayerDesc {
            layer_idx: l as u32,
            is_sliding: is_sliding as u32,
            is_kv_shared: shared as u32,
            kv_cache_idx: kv_idx as u32,
            head_dim: hd as u32,
            q_dim: q_dim as u32,
            kv_dim: kv_dim as u32,
            kv_capacity: kv_cap,
            kv_k_off,
            kv_v_off,
            layer_scalar: scalar,
            in_norm_off,
            post_attn_norm_off,
            pre_ffn_norm_off,
            post_ffn_norm_off,
            post_ple_norm_off,
            q_norm_off,
            k_norm_off,
            q_qs_off,
            q_sc_off,
            k_qs_off,
            k_sc_off,
            v_qs_off,
            v_sc_off,
            o_qs_off,
            o_sc_off,
            gate_qs_off,
            gate_sc_off,
            up_qs_off,
            up_sc_off,
            down_qs_off,
            down_sc_off,
            ple_gate_qs_off,
            ple_gate_sc_off,
            ple_proj_qs_off,
            ple_proj_sc_off,
            q3_mask: 0,
            q_hi_off: 0,
            k_hi_off: 0,
            v_hi_off: 0,
            o_hi_off: 0,
            gate_hi_off: 0,
            up_hi_off: 0,
            down_hi_off: 0,
            ple_gate_hi_off: 0,
            ple_proj_hi_off: 0,
            mat_dtypes: 0,
            had_log2_pack: 0,
            fitq_mask,
        };
    }

    let desc = TestGemma4SlabDesc {
        num_layers: (end - start) as u32,
        pos: 0,
        hidden_size: hs as u32,
        intermediate_size: cfg.layer_intermediate_size(start) as u32,
        num_heads: cfg.num_attention_heads as u32,
        num_kv_heads: cfg.num_key_value_heads as u32,
        ple_dim: ple_dim as u32,
        rms_norm_eps: cfg.rms_norm_eps,
        slab_dsp_va: 0,
        kv_dsp_va: 0,
        sliding_window: cfg.sliding_window as u32,
        kv_format: KV_FMT_Q8,
        layers,
    };
    let padded = align_up(bytes.len() as u64, 4096) as usize;
    bytes.resize(padded, 0);
    PackedSlab { bytes, desc }
}

fn rmsnorm_exact(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn compute_embed_and_ple(
    model: &Gemma4CpuModel,
    pool: &CpuPool,
    tok: u32,
    h_out: &mut [f32],
    ple_out: &mut [f32],
) {
    let cfg = &model.cfg;
    let hs = cfg.hidden_size;
    let ple_dim = cfg.hidden_size_per_layer_input;
    model.weights.lookup_row_f32("embed", tok as usize, h_out).unwrap();
    let e_sc = (hs as f32).sqrt();
    for v in h_out.iter_mut() {
        *v *= e_sc;
    }
    if ple_dim == 0 {
        return;
    }
    let mut ple_tok = vec![0.0f32; cfg.num_hidden_layers * ple_dim];
    model.weights.lookup_row_f32("ple", tok as usize, &mut ple_tok).unwrap();
    let t_sc = (ple_dim as f32).sqrt();
    for v in &mut ple_tok {
        *v *= t_sc;
    }
    let mut act_q = vec![0i8; hs];
    let mut act_sc = vec![0.0f32; hs / 32];
    let mut act_sum = vec![0i32; hs / 32];
    quantize_act_q8_g32(h_out, &mut act_q, &mut act_sc, &mut act_sum);
    let ple_mp = model.weights.matrix("ple_model_proj").unwrap();
    gemv_view_pool(pool, ple_mp, h_out, &act_q, &act_sc, &act_sum, ple_out);
    let pn = model.weights.read_f32_vec("ple_proj_norm").unwrap();
    let mp_sc = (hs as f32).powf(-0.5);
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    let mut tmp = vec![0.0f32; ple_dim];
    for l in 0..cfg.num_hidden_layers {
        let s = &mut ple_out[l * ple_dim..(l + 1) * ple_dim];
        for v in s.iter_mut() {
            *v *= mp_sc;
        }
        rmsnorm_exact(s, &pn, cfg.rms_norm_eps, &mut tmp);
        let ts = &ple_tok[l * ple_dim..(l + 1) * ple_dim];
        for i in 0..ple_dim {
            s[i] = (tmp[i] + ts[i]) * inv_sqrt2;
        }
    }
}

fn compute_logits(model: &Gemma4CpuModel, pool: &CpuPool, h_last: &[f32]) -> Vec<f32> {
    let cfg = &model.cfg;
    let hs = cfg.hidden_size;
    let fn_w = model.weights.read_f32_vec("final_norm").unwrap();
    let mut norm = vec![0.0f32; hs];
    rmsnorm_exact(h_last, &fn_w, cfg.rms_norm_eps, &mut norm);
    let mut act_q = vec![0i8; hs];
    let mut act_sc = vec![0.0f32; hs / 32];
    let mut act_sum = vec![0i32; hs / 32];
    quantize_act_q8_g32(&norm, &mut act_q, &mut act_sc, &mut act_sum);
    let mut logits = vec![0.0f32; cfg.vocab_size];
    let emb = model.weights.matrix("embed").unwrap();
    gemv_view_pool(pool, emb, &norm, &act_q, &act_sc, &act_sum, &mut logits);
    if cfg.final_logit_softcapping > 0.0 {
        let cap = cfg.final_logit_softcapping;
        for v in &mut logits {
            *v = cap * (*v / cap).tanh();
        }
    }
    logits
}

fn cosine_and_max_err(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_err = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        max_err = max_err.max((x - y).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na * nb).sqrt()
    } else {
        1.0
    };
    (cos, max_err)
}

fn argmax(v: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i
}

fn run_gemma4_dsp_sequence(
    lib: &HostSimLib,
    model: &Gemma4CpuModel,
    slabs: &[PackedSlab],
    kv_total_bytes: usize,
    tokens: &[u32],
    prefill_b: usize,
) -> (Vec<f32>, u64, u64) {
    let cfg = &model.cfg;
    let hs = cfg.hidden_size;
    let ple_dim = cfg.hidden_size_per_layer_input;
    let ple_total = cfg.num_hidden_layers * ple_dim;
    let half_s = cfg.head_dim / 2;
    let half_f = cfg.global_head_dim / 2;
    let rope_angles = ((cfg.partial_rotary_factor_full * cfg.global_head_dim as f32) / 2.0) as usize;
    let inv_s: Vec<f32> = (0..half_s)
        .map(|k| 1.0 / cfg.rope_theta_sliding.powf((2 * k) as f32 / cfg.head_dim as f32))
        .collect();
    let inv_f: Vec<f32> = (0..half_f)
        .map(|k| {
            if k < rope_angles {
                1.0 / cfg.rope_theta_full.powf((2 * k) as f32 / cfg.global_head_dim as f32)
            } else {
                0.0
            }
        })
        .collect();

    let pool = CpuPool::new(2);
    let kv_alloc = kv_total_bytes.max(4096).next_multiple_of(4096);
    let mut kv_backing = vec![0u8; kv_alloc + 4096];
    let kv_align_off = (4096 - (kv_backing.as_ptr() as usize & 4095)) & 4095;
    let kv_buf = &mut kv_backing[kv_align_off..kv_align_off + kv_alloc];
    let mut h_last = vec![0.0f32; hs];
    let mut hmx_ran = 0u64;
    let mut hmx_fb = 0u64;

    let mut aligned_slabs: Vec<(Vec<u8>, usize, usize)> = Vec::with_capacity(slabs.len());
    for slab in slabs {
        let sz = slab.bytes.len().max(4096).next_multiple_of(4096);
        let mut backing = vec![0u8; sz + 4096];
        let off = (4096 - (backing.as_ptr() as usize & 4095)) & 4095;
        backing[off..off + slab.bytes.len()].copy_from_slice(&slab.bytes);
        aligned_slabs.push((backing, off, sz));
    }

    let mut pos = 0usize;
    let _g = lib.lock.lock().unwrap();
    while pos < tokens.len() {
        let b = (tokens.len() - pos).min(prefill_b);
        let mut h_b = vec![0.0f32; b * hs];
        let mut ple_b = vec![0.0f32; b * ple_total];
        for t in 0..b {
            compute_embed_and_ple(
                model,
                &pool,
                tokens[pos + t],
                &mut h_b[t * hs..(t + 1) * hs],
                &mut ple_b[t * ple_total..(t + 1) * ple_total],
            );
        }

        if b == 1 {
            let mut aux = vec![0.0f32; 768 + MAX_SLAB_LAYERS * ple_dim];
            let pos_f = pos as f32;
            for (i, &inf) in inv_s.iter().enumerate() {
                let a = pos_f * inf;
                aux[i] = a.cos();
                aux[128 + i] = a.sin();
            }
            for (i, &inf) in inv_f.iter().enumerate() {
                let a = pos_f * inf;
                aux[256 + i] = a.cos();
                aux[512 + i] = a.sin();
            }
            let mut h_in = h_b;
            let mut h_out = vec![0.0f32; hs];
            let mut stats = [0u64; 11];
            for (si, slab) in slabs.iter().enumerate() {
                let mut sd = slab.desc;
                sd.pos = pos as u32;
                let n_l = sd.num_layers as usize;
                let start_l = sd.layers[0].layer_idx as usize;
                aux[768..768 + n_l * ple_dim]
                    .copy_from_slice(&ple_b[start_l * ple_dim..(start_l + n_l) * ple_dim]);
                let (ref backing, off, sz) = aligned_slabs[si];
                let mut pra = [
                    RemoteArg { buf: RemoteBuf { pv: backing[off..off + sz].as_ptr() as *mut c_void, n_len: sz } },
                    RemoteArg { buf: RemoteBuf { pv: (&sd as *const TestGemma4SlabDesc as *mut TestGemma4SlabDesc).cast(), n_len: std::mem::size_of::<TestGemma4SlabDesc>() } },
                    RemoteArg { buf: RemoteBuf { pv: aux.as_ptr() as *mut c_void, n_len: aux.len() * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: h_in.as_ptr() as *mut c_void, n_len: hs * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: h_out.as_mut_ptr().cast(), n_len: hs * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: kv_buf.as_mut_ptr().cast(), n_len: kv_buf.len() } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                // SAFETY: All buffers in `pra` are valid for `op_run_layer_slab`.
                let rc = unsafe { (lib.invoke)(1, remote_scalars_make(4, 4, 3), pra.as_mut_ptr()) };
                assert_eq!(rc, 0, "op_run_layer_slab failed rc={rc}");
                h_in.copy_from_slice(&h_out);
            }
            h_last.copy_from_slice(&h_in);
        } else {
            let off_sin_s = b * 128;
            let off_cos_f = off_sin_s + b * 128;
            let off_sin_f = off_cos_f + b * 256;
            let off_ple = off_sin_f + b * 256;
            let mut aux = vec![0.0f32; off_ple + MAX_SLAB_LAYERS * b * ple_dim];
            for t in 0..b {
                let pf = (pos + t) as f32;
                for (i, &inf) in inv_s.iter().enumerate() {
                    let a = pf * inf;
                    aux[t * 128 + i] = a.cos();
                    aux[off_sin_s + t * 128 + i] = a.sin();
                }
                for (i, &inf) in inv_f.iter().enumerate() {
                    let a = pf * inf;
                    aux[off_cos_f + t * 256 + i] = a.cos();
                    aux[off_sin_f + t * 256 + i] = a.sin();
                }
            }
            let mut h_in = h_b;
            let mut h_out = vec![0.0f32; b * hs];
            let mut stats = [0u64; 17];
            for (si, slab) in slabs.iter().enumerate() {
                let mut sd = slab.desc;
                sd.pos = pos as u32;
                let n_l = sd.num_layers as usize;
                let start_l = sd.layers[0].layer_idx as usize;
                for li in 0..n_l {
                    let l = start_l + li;
                    for t in 0..b {
                        let src = &ple_b[t * ple_total + l * ple_dim..t * ple_total + (l + 1) * ple_dim];
                        let dst_off = off_ple + (li * b + t) * ple_dim;
                        aux[dst_off..dst_off + ple_dim].copy_from_slice(src);
                    }
                }
                let aux_len = off_ple + n_l * b * ple_dim;
                let (ref backing, off, sz) = aligned_slabs[si];
                let mut pra = [
                    RemoteArg { buf: RemoteBuf { pv: backing[off..off + sz].as_ptr() as *mut c_void, n_len: sz } },
                    RemoteArg { buf: RemoteBuf { pv: (&sd as *const TestGemma4SlabDesc as *mut TestGemma4SlabDesc).cast(), n_len: std::mem::size_of::<TestGemma4SlabDesc>() } },
                    RemoteArg { buf: RemoteBuf { pv: aux.as_ptr() as *mut c_void, n_len: aux_len * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: h_in.as_ptr() as *mut c_void, n_len: b * hs * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: h_out.as_mut_ptr().cast(), n_len: b * hs * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: kv_buf.as_mut_ptr().cast(), n_len: kv_buf.len() } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                // SAFETY: All buffers in `pra` are valid for `op_run_gemma4_slab_prefill`.
                let rc = unsafe { (lib.invoke)(1, remote_scalars_make(13, 4, 3), pra.as_mut_ptr()) };
                assert_eq!(rc, 0, "op_run_gemma4_slab_prefill(b={b}) failed rc={rc}");
                hmx_ran += stats[11];
                hmx_fb += stats[12];
                h_in.copy_from_slice(&h_out);
            }
            h_last.copy_from_slice(&h_in[(b - 1) * hs..b * hs]);
        }
        pos += b;
    }

    (compute_logits(model, &pool, &h_last), hmx_ran, hmx_fb)
}

#[test]
fn gemma4_e2b_dense_fitq_hvx_and_hmx_parity() {
    run_gemma4_e2b_parity(0x6E44_F170u64, Gemma4PackMode::AllFitq, true);
    run_gemma4_e2b_parity(0x6E44_F171u64, Gemma4PackMode::MixedFitqQ4, false);
}

fn run_gemma4_e2b_parity(seed: u64, mode: Gemma4PackMode, check_4m: bool) {
    let (cfg, pack) = build_gemma4_e2b_fitq_pack(seed, mode);
    let cpu_ws = WeightSource::open(&pack.path).unwrap();
    let cpu_model = Arc::new(Gemma4CpuModel::load(cpu_ws).unwrap());
    let dsp_ws = WeightSource::open(&pack.path).unwrap();
    let max_ctx = 64usize;
    let (kv_layout, kv_total) =
        compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, KvFormat::Q8G32);
    let kv_offs: Vec<(u32, u32, u32)> = kv_layout
        .iter()
        .map(|d| (d.k_off as u32, d.v_off as u32, d.cap as u32))
        .collect();
    let first_shared = cfg.first_kv_shared_layer();
    let slabs = vec![
        pack_slab(&dsp_ws, &cfg, 0, first_shared, &kv_offs),
        pack_slab(&dsp_ws, &cfg, first_shared, cfg.num_hidden_layers, &kv_offs),
    ];

    let prompt32: Vec<u32> = (0..32u32).map(|i| (i * 7 + 3) % cfg.vocab_size as u32).collect();
    let mut cpu_sess = Gemma4CpuSession::new(Arc::clone(&cpu_model), max_ctx, 2);
    cpu_sess.prefill_tokens(&prompt32[..31]).unwrap();
    cpu_sess.forward_token(prompt32[31], true).unwrap();
    let cpu_logits = cpu_sess.logits.clone();
    let cpu_top = argmax(&cpu_logits);

    let mut cases = vec![
        ("b1_hvx_8m", sim_8m(), 1usize, false),
        ("b4_hvx_8m", sim_8m(), 4usize, false),
        ("b32_hmx_8m", sim_8m(), 32usize, true),
    ];
    if check_4m {
        cases.push(("b32_hmx_4m", sim_4m(), 32usize, true));
    }
    let min_cos = if mode == Gemma4PackMode::AllFitq { 0.999 } else { 0.99 };
    let mut failures = Vec::new();
    let mut b1_logits = Vec::new();
    let mut b4_logits = Vec::new();
    for (label, lib, bsz, expect_hmx) in cases {
        let (got, hmx_ran, hmx_fb) =
            run_gemma4_dsp_sequence(lib, &cpu_model, &slabs, kv_total, &prompt32, bsz);
        let (cos, max_err) = cosine_and_max_err(&cpu_logits, &got);
        let got_top = argmax(&got);
        eprintln!(
            "GEMMA4 FITQ {label}: cos={cos:.6} max_err={max_err:.4e} top={got_top} cpu_top={cpu_top} hmx_ran={hmx_ran} hmx_fb={hmx_fb}"
        );
        if bsz == 1 {
            b1_logits = got.clone();
        } else if bsz == 4 {
            b4_logits = got.clone();
        }
        if (expect_hmx && (hmx_ran == 0 || hmx_fb != 0)) || cos <= min_cos || got_top != cpu_top {
            failures.push(format!(
                "{label}: cos={cos:.6} max_err={max_err:.4e} top={got_top}/{cpu_top} hmx={hmx_ran}/{hmx_fb}"
            ));
        }
    }
    let (b14_cos, b14_err) = cosine_and_max_err(&b1_logits, &b4_logits);
    assert!(
        b14_cos > 0.999999 && b14_err < 1e-5,
        "b1 vs b4 mismatch: cos={b14_cos:.6} max_err={b14_err:.4e}"
    );
    assert!(failures.is_empty(), "failures: {failures:?}");
}

#[test]
fn gemma4_dense_fitq_va_budget_v75_and_legacy() {
    let (_cfg, fitq_pack) = build_gemma4_e2b_fitq_pack(0x6E44_B001u64, Gemma4PackMode::AllFitq);
    let (_cfg2, q4_pack) = build_gemma4_e2b_fitq_pack(0x6E44_B001u64, Gemma4PackMode::AllQ4);
    let ws_fitq = WeightSource::open(&fitq_pack.path).unwrap();
    let ws_q4 = WeightSource::open(&q4_pack.path).unwrap();

    let planned_fitq =
        planned_gemma4_hexagon_bytes_with_format(&ws_fitq, 512, KvFormat::Q8G32).unwrap();
    let planned_q4 =
        planned_gemma4_hexagon_bytes_with_format(&ws_q4, 512, KvFormat::Q8G32).unwrap();
    assert!(planned_fitq > 0 && planned_q4 > 0);
    assert_ne!(
        planned_fitq, planned_q4,
        "FITQ weight budget must reflect FITQ record sizes rather than Q4 sizes"
    );

    let max_ctx_fitq = max_hexagon_ctx(&ws_fitq, KvFormat::Q8G32, 0).unwrap();
    assert!(max_ctx_fitq >= 512, "unexpected max_ctx_fitq={max_ctx_fitq}");

    let v75_win = hexagon_window_bytes_for_arch(false, Some(0x75));
    let legacy_win = hexagon_window_bytes_for_arch(false, Some(0x68));
    assert_eq!(v75_win, HEXAGON_DENSE_MAPPED_RPCMEM_BYTES);
    assert_eq!(legacy_win, HEXAGON_LEGACY_MAPPED_RPCMEM_BYTES);

    assert!(check_gemma4_hexagon_memory_budget_with_window(planned_fitq, 0, 64 * 1024 * 1024, v75_win).is_ok());
    assert!(check_gemma4_hexagon_memory_budget_with_window(planned_fitq, 0, 64 * 1024 * 1024, legacy_win).is_ok());
    assert!(check_gemma4_hexagon_memory_budget_with_window(legacy_win, 1024, 0, legacy_win).is_err());
    assert!(check_gemma4_hexagon_memory_budget_with_window(legacy_win, 0, 0, v75_win).is_ok());
    assert!(check_gemma4_hexagon_memory_budget_with_window(v75_win, 1024, 0, v75_win).is_err());
}
