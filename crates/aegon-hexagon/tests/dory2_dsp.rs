use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use aegon_core::dory2::{Dory2Config, Dory2KvMode, Dory2LayerKind, Dory2Region};
use aegon_core::fitq::{
    FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record,
};
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::handoff::KvFormat;
use aegon_core::quant::{
    q4_row_stride_bytes, quantize_matrix_q4_g32, quantize_row_packed_q4_g32_mse,
};
use aegon_core::weights::WeightSource;
use aegon_cpu::dory2::{Dory2CpuModel, Dory2CpuSession};
use aegon_hexagon::dory2_dsp::{
    DSP_METHOD_DORY2, Dory2DspBackend, Dory2HexStateLayout, Dory2HexagonModel,
    Dory2HexagonSession, Dory2LayerDesc, dory2_max_hexagon_ctx,
    dory2_max_hexagon_ctx_from_config, dory2_max_prefill_b, dory2_scratch_peak_bytes,
    planned_dory2_hexagon_bytes_from_config, planned_dory2_hexagon_bytes_with_format,
    validate_dory2_hexagon_config, validate_dory2_hexagon_weights,
};
use aegon_hexagon::fastrpc::{RemoteArg, RemoteBuf, remote_scalars_make};
use aegon_hexagon::qwen35_dsp::{
    HEXAGON_DENSE_MAPPED_RPCMEM_BYTES, HEXAGON_LEGACY_MAPPED_RPCMEM_BYTES,
    hexagon_window_bytes_for_arch,
};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

const RTLD_NOW: c_int = 2;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 0x02;
const MAP_ANONYMOUS: c_int = 0x20;
const MAP_32BIT: c_int = 0x40;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

type FnSkelInvoke = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> c_int;

struct HostEmuLib {
    invoke: FnSkelInvoke,
    lock: Mutex<()>,
    vtcm_bytes: u64,
    hmx_on: bool,
}

// SAFETY: Access to the global emulated DSP context is serialized by `self.lock`.
unsafe impl Send for HostEmuLib {}
// SAFETY: Access to the global emulated DSP context is serialized by `self.lock`.
unsafe impl Sync for HostEmuLib {}

fn compile_host_emu_lib(tag: &str, enable_hmx: bool, vtcm_bytes: u32) -> Arc<HostEmuLib> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let src = dsp_dir.join("aegon_dsp_skel.c");
    let so_path = std::env::temp_dir().join(format!(
        "libaegon_dory2_emu_{tag}_{}.so",
        std::process::id()
    ));
    let mut cmd = Command::new("cc");
    cmd.args([
        "-O0",
        "-shared",
        "-fPIC",
        "-Wno-psabi",
        "-Wno-unused-function",
        "-Wno-unused-parameter",
    ]);
    if enable_hmx {
        cmd.args(["-DAEGON_HMX_HOST_SIM=1", "-pthread"]);
    }
    let status = cmd
        .arg(format!("-I{}", dsp_dir.display()))
        .arg(&src)
        .arg("-o")
        .arg(&so_path)
        .arg("-lm")
        .status()
        .expect("failed to invoke cc for host emulator shared library");
    assert!(status.success(), "compiling host emulator aegon_dsp_skel.c failed");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    // SAFETY: `so_path` was just built as a valid shared object exposing `aegon_dsp_skel_handle_invoke`.
    let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
    assert!(!handle.is_null(), "dlopen({}) failed", so_path.display());
    let sym_name = CString::new("aegon_dsp_skel_handle_invoke").unwrap();
    // SAFETY: `handle` is a valid dlopen handle.
    let sym = unsafe { dlsym(handle, sym_name.as_ptr()) };
    assert!(!sym.is_null(), "dlsym(aegon_dsp_skel_handle_invoke) failed");
    // SAFETY: `aegon_dsp_skel_handle_invoke` has signature `int(uint64_t, uint32_t, remote_arg*)`.
    let invoke: FnSkelInvoke = unsafe { std::mem::transmute(sym) };

    let mut init_in = [4u32, vtcm_bytes, 0u32, u32::from(enable_hmx)];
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
    // SAFETY: `pra` holds valid buffers for `op_init`.
    let rc = unsafe { invoke(1, remote_scalars_make(2, 1, 1), pra.as_mut_ptr()) };
    assert_eq!(rc, 0, "emulated op_init failed with rc={rc}");
    let vtcm_bytes = init_out[1];
    let hmx_on = ((init_out[5] >> 40) & 1) != 0;
    assert_eq!(hmx_on, enable_hmx, "unexpected HMX state in host emu {tag}");
    Arc::new(HostEmuLib {
        invoke,
        lock: Mutex::new(()),
        vtcm_bytes,
        hmx_on,
    })
}

fn host_emu_lib() -> &'static Arc<HostEmuLib> {
    static EMU: OnceLock<Arc<HostEmuLib>> = OnceLock::new();
    EMU.get_or_init(|| compile_host_emu_lib("hvx", false, 8 * 1024 * 1024))
}

fn host_emu_hmx_lib() -> &'static Arc<HostEmuLib> {
    static EMU_HMX: OnceLock<Arc<HostEmuLib>> = OnceLock::new();
    EMU_HMX.get_or_init(|| compile_host_emu_lib("hmx", true, 8 * 1024 * 1024))
}

fn host_emu_hmx_4m_lib() -> &'static Arc<HostEmuLib> {
    static EMU_HMX_4M: OnceLock<Arc<HostEmuLib>> = OnceLock::new();
    EMU_HMX_4M.get_or_init(|| compile_host_emu_lib("hmx4m", true, 4 * 1024 * 1024))
}

struct HostEmuBackend {
    lib: Arc<HostEmuLib>,
}

impl Dory2DspBackend for HostEmuBackend {
    fn alloc_mapped(&self, size: usize) -> Result<(*mut u8, u64), String> {
        let sz = size.max(4096).next_multiple_of(4096);
        // SAFETY: Anonymous MAP_32BIT mmap allocates private zeroed low-4GB memory.
        let p = unsafe {
            mmap(
                std::ptr::null_mut(),
                sz,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
                -1,
                0,
            )
        };
        if p.is_null() || (p as isize) == -1 {
            return Err(format!("HostEmu mmap(MAP_32BIT, {sz}) failed"));
        }
        let va = p as u64;
        if va == 0 || va.saturating_add(sz as u64) > u32::MAX as u64 {
            // SAFETY: `p` was just mapped with length `sz`.
            unsafe { munmap(p, sz) };
            return Err(format!("HostEmu pointer 0x{va:x} out of 32-bit range"));
        }
        Ok((p.cast(), va))
    }

    fn free_mapped(&self, ptr: *mut u8, _dsp_va: u64, size: usize) {
        if !ptr.is_null() {
            let sz = size.max(4096).next_multiple_of(4096);
            // SAFETY: `ptr` was allocated by `alloc_mapped` with length `sz`.
            unsafe {
                munmap(ptr.cast(), sz);
            }
        }
    }

    fn sync_to_device(&self, _ptr: *mut u8, _size: usize) -> Result<(), String> {
        Ok(())
    }

    fn sync_from_device(&self, _ptr: *mut u8, _size: usize) -> Result<(), String> {
        Ok(())
    }

    fn invoke_dory2_step(&self, args: &mut [RemoteArg]) -> Result<(), String> {
        let _guard = self.lib.lock.lock().unwrap();
        let sc = remote_scalars_make(DSP_METHOD_DORY2, 2, 3);
        // SAFETY: `args` has 5 valid `RemoteArg` buffers for `op_run_dory2_step`.
        let rc = unsafe { (self.lib.invoke)(1, sc, args.as_mut_ptr()) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("emulated op_run_dory2_step failed: rc={rc}"))
        }
    }

    fn ensure_active(&self) -> Result<(), String> {
        Ok(())
    }

    fn yield_resources(&self) {}

    fn vtcm_bytes(&self) -> u64 {
        self.lib.vtcm_bytes
    }

    fn hmx_enabled(&self) -> bool {
        self.lib.hmx_on
    }
}

fn fnv1a64(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn gen_vec(name: &str, count: usize, scale: f32, bias: f32) -> Vec<f32> {
    let mut state = fnv1a64(name);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let z = splitmix64_next(&mut state);
        let u = ((z >> 40) as f32) * (1.0 / 8_388_608.0) - 1.0;
        out.push(u * scale + bias);
    }
    out
}

fn lin_scale(cols: usize, mult: f32) -> f32 {
    mult / (cols as f32).sqrt()
}

fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn linear_f64(w: &[f32], b: &[f32], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; rows];
    for r in 0..rows {
        let mut acc = b[r] as f64;
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            acc += (row[c] as f64) * x[c];
        }
        out[r] = acc;
    }
    out
}

fn f32_slice_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn add_q4_matrix(
    writer: &mut AegonWriter,
    name: &str,
    data: &[f32],
    rows: usize,
    cols: usize,
    row_packed: bool,
) {
    let bytes = if row_packed {
        let stride = q4_row_stride_bytes(cols);
        let mut buf = vec![0u8; rows * stride];
        for r in 0..rows {
            quantize_row_packed_q4_g32_mse(
                &data[r * cols..(r + 1) * cols],
                &mut buf[r * stride..(r + 1) * stride],
            );
        }
        buf
    } else {
        quantize_matrix_q4_g32(data, rows, cols)
    };
    writer
        .add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &bytes)
        .unwrap();
}

fn minimal_tokenizer_bytes(vocab_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"AEGTOK1\0");
    out.extend_from_slice(&(vocab_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&11u32.to_le_bytes());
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

fn tiny_hvx_config() -> Dory2Config {
    Dory2Config {
        vocab_size: 320,
        hidden_size: 256,
        intermediate_size: 512,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        gdp_value_heads: 8,
        gdp_value_dim: 32,
        gdp_key_heads: 2,
        gdp_key_dim: 64,
        gdp_writes: 3,
        conv_kernel: 4,
        n_input_layers: 3,
        n_recurrent_layers: 5,
        n_output_layers: 3,
        adapter_rank: 256,
        rms_norm_eps: 1e-5,
        max_position_embeddings: 1024,
        layer_kinds: vec![
            Dory2LayerKind::Gdp,
            Dory2LayerKind::Attention,
            Dory2LayerKind::Mlp,
            Dory2LayerKind::Gdp,
            Dory2LayerKind::Mlp,
            Dory2LayerKind::Attention,
            Dory2LayerKind::Gdp,
            Dory2LayerKind::Mlp,
            Dory2LayerKind::Gdp,
            Dory2LayerKind::Attention,
            Dory2LayerKind::Mlp,
        ],
        max_loops: 4,
        default_loops: 2,
        eos_token_ids: vec![2, 11],
    }
}

fn real_4b_config() -> Dory2Config {
    let layer_kinds = vec![
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Attention,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Attention,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Attention,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Attention,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Attention,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Attention,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
    ];
    Dory2Config {
        vocab_size: 131072,
        hidden_size: 3072,
        intermediate_size: 12288,
        num_attention_heads: 24,
        num_key_value_heads: 8,
        head_dim: 128,
        gdp_value_heads: 96,
        gdp_value_dim: 32,
        gdp_key_heads: 8,
        gdp_key_dim: 64,
        gdp_writes: 3,
        conv_kernel: 4,
        n_input_layers: 14,
        n_recurrent_layers: 24,
        n_output_layers: 14,
        adapter_rank: 256,
        rms_norm_eps: 1e-5,
        max_position_embeddings: 262144,
        layer_kinds,
        max_loops: 4,
        default_loops: 2,
        eos_token_ids: vec![2, 11],
    }
}

struct TempPack {
    path: PathBuf,
}

impl Drop for TempPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn build_tiny_hvx_pack() -> TempPack {
    let cfg = tiny_hvx_config();
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let nh = cfg.num_attention_heads;
    let nk = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let hv = cfg.gdp_value_heads;
    let m = cfg.gdp_writes;
    let kern = cfg.conv_kernel;
    let vd = cfg.gdp_value_total();
    let kd = cfg.gdp_key_total();
    let conv_ch = cfg.conv_channels();
    let rank = cfg.adapter_rank;
    let cd = 64usize;
    let cond_rows = cfg.cond_rows();

    let mlp0_w = gen_vec("model.loop_conditioner.mlp.0.weight", cd * 2 * cd, lin_scale(2 * cd, 0.5), 0.0);
    let mlp0_b = gen_vec("model.loop_conditioner.mlp.0.bias", cd, 0.05, 0.0);
    let mlp2_w = gen_vec("model.loop_conditioner.mlp.2.weight", cd * cd, lin_scale(cd, 0.5), 0.0);
    let mlp2_b = gen_vec("model.loop_conditioner.mlp.2.bias", cd, 0.05, 0.0);

    let eval_cond = |progress: f64, budget: f64| -> Vec<f64> {
        let half = cd / 2;
        let mut x = Vec::with_capacity(2 * cd);
        for val in [progress, budget] {
            let mut cos_v = Vec::with_capacity(half);
            let mut sin_v = Vec::with_capacity(half);
            for i in 0..half {
                let fr = (-(100.0f64.ln()) * (i as f64) / (half as f64)).exp();
                let a = val * fr * 100.0;
                cos_v.push(a.cos());
                sin_v.push(a.sin());
            }
            x.extend_from_slice(&cos_v);
            x.extend_from_slice(&sin_v);
        }
        let mut h = linear_f64(&mlp0_w, &mlp0_b, cd, 2 * cd, &x);
        for v in &mut h {
            *v = silu_f64(*v);
        }
        linear_f64(&mlp2_w, &mlp2_b, cd, cd, &h)
    };

    let mut rec_cvs = Vec::with_capacity(cond_rows);
    for loops in 1..=cfg.max_loops {
        let budget = (loops as f64) / (cfg.max_loops as f64);
        for k in 0..loops {
            let progress = ((k + 1) as f64) / (loops as f64);
            rec_cvs.push((k, eval_cond(progress, budget)));
        }
    }
    let mut out_cvs = Vec::with_capacity(cfg.max_loops);
    for loops in 1..=cfg.max_loops {
        let budget = (loops as f64) / (cfg.max_loops as f64);
        out_cvs.push(eval_cond(1.0, budget));
    }

    let make_table_rec = |prefix: &str, out_dim: usize, zero_k0: bool| -> Vec<f32> {
        let w = gen_vec(&format!("{prefix}.weight"), out_dim * cd, lin_scale(cd, 0.25), 0.0);
        let b = gen_vec(&format!("{prefix}.bias"), out_dim, 0.05, 0.0);
        let mut tbl = vec![0.0f32; cond_rows * out_dim];
        for (row_idx, (k, cv)) in rec_cvs.iter().enumerate() {
            if zero_k0 && *k == 0 {
                continue;
            }
            let vals = linear_f64(&w, &b, out_dim, cd, cv);
            for j in 0..out_dim {
                tbl[row_idx * out_dim + j] = vals[j] as f32;
            }
        }
        tbl
    };

    let make_table_out = |prefix: &str, out_dim: usize| -> Vec<f32> {
        let w = gen_vec(&format!("{prefix}.weight"), out_dim * cd, lin_scale(cd, 0.25), 0.0);
        let b = gen_vec(&format!("{prefix}.bias"), out_dim, 0.05, 0.0);
        let mut tbl = vec![0.0f32; cfg.max_loops * out_dim];
        for (row_idx, cv) in out_cvs.iter().enumerate() {
            let vals = linear_f64(&w, &b, out_dim, cd, cv);
            for j in 0..out_dim {
                tbl[row_idx * out_dim + j] = vals[j] as f32;
            }
        }
        tbl
    };

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "aegon_dory2_hex_tiny_{}_{seq}.aegon",
        std::process::id()
    ));
    let mut writer = AegonWriter::create(
        &path,
        ArchId::Dory2,
        &cfg.to_json_bytes(),
        &minimal_tokenizer_bytes(cfg.vocab_size),
    )
    .unwrap();

    let emb = gen_vec("model.embed_tokens.weight", cfg.vocab_size * hs, 0.5, 0.0);
    add_q4_matrix(&mut writer, "token_embd.weight", &emb, cfg.vocab_size, hs, true);
    let lm = gen_vec("lm_head.weight", cfg.vocab_size * hs, lin_scale(hs, 0.6), 0.0);
    add_q4_matrix(&mut writer, "output.weight", &lm, cfg.vocab_size, hs, false);
    let norm_f = gen_vec("model.norm_f.weight", hs, 0.1, 1.0);
    writer.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&norm_f)).unwrap();

    let entry_norm = gen_vec("model.loop_seam.entry_norm.weight", hs, 0.1, 1.0);
    writer.add_tensor("loop.entry_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&entry_norm)).unwrap();
    let base_alpha_raw = gen_vec("model.state_update.base_alpha_raw", hs, 0.4, -0.3);
    let base_alpha: Vec<f32> = base_alpha_raw.into_iter().map(softplus_f32).collect();
    writer.add_tensor("loop.base_alpha", DType::F32, &[hs as u64], &f32_slice_bytes(&base_alpha)).unwrap();

    for (dst, src, zero_k0) in [
        ("loop.entry_gamma", "model.loop_seam.entry_gamma", true),
        ("loop.entry_beta", "model.loop_seam.entry_beta", true),
        ("loop.input_mix", "model.loop_seam.input_mix", true),
        ("loop.exit_gate", "model.loop_seam.exit_gate", false),
    ] {
        let tbl = make_table_rec(src, hs, zero_k0);
        writer
            .add_tensor(dst, DType::F32, &[cond_rows as u64, hs as u64], &f32_slice_bytes(&tbl))
            .unwrap();
    }

    let sp_w = gen_vec("model.state_update.proj.weight", hs * hs, lin_scale(hs, 0.6), 0.0);
    add_q4_matrix(&mut writer, "loop.state_proj.weight", &sp_w, hs, hs, false);
    let sp_b = gen_vec("model.state_update.proj.bias", hs, 0.05, 0.0);
    writer.add_tensor("loop.state_proj.bias", DType::F32, &[hs as u64], &f32_slice_bytes(&sp_b)).unwrap();

    for l in 0..cfg.num_layers() {
        let hp = format!("model.layers.{l}");
        let ap = format!("blk.{l}");
        let norm = gen_vec(&format!("{hp}.norm.weight"), hs, 0.1, 1.0);
        writer
            .add_tensor(&format!("{ap}.norm.weight"), DType::F32, &[hs as u64], &f32_slice_bytes(&norm))
            .unwrap();

        match cfg.region(l) {
            Dory2Region::Input => {}
            Dory2Region::Recurrent => {
                let down = gen_vec(&format!("{hp}.loop_conditioning.down_proj.weight"), rank * hs, lin_scale(hs, 0.4), 0.0);
                let up = gen_vec(&format!("{hp}.loop_conditioning.up_proj.weight"), hs * rank, lin_scale(rank, 0.4), 0.0);
                add_q4_matrix(&mut writer, &format!("{ap}.loop_down.weight"), &down, rank, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.loop_up.weight"), &up, hs, rank, false);
                for (dst, head) in [
                    ("loop_gamma", "gamma_head"),
                    ("loop_beta", "beta_head"),
                    ("loop_gate", "gate_head"),
                ] {
                    let tbl = make_table_rec(&format!("{hp}.loop_conditioning.{head}"), hs, false);
                    writer
                        .add_tensor(&format!("{ap}.{dst}"), DType::F32, &[cond_rows as u64, hs as u64], &f32_slice_bytes(&tbl))
                        .unwrap();
                }
                let ag = make_table_rec(&format!("{hp}.loop_conditioning.adapter_gate"), rank, false);
                writer
                    .add_tensor(&format!("{ap}.loop_adapter_gate"), DType::F32, &[cond_rows as u64, rank as u64], &f32_slice_bytes(&ag))
                    .unwrap();
            }
            Dory2Region::Output => {
                let down = gen_vec(&format!("{hp}.loop_conditioning.down_proj.weight"), rank * hs, lin_scale(hs, 0.4), 0.0);
                let up = gen_vec(&format!("{hp}.loop_conditioning.up_proj.weight"), hs * rank, lin_scale(rank, 0.4), 0.0);
                add_q4_matrix(&mut writer, &format!("{ap}.loop_down.weight"), &down, rank, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.loop_up.weight"), &up, hs, rank, false);
                for (dst, head) in [
                    ("loop_gamma", "gamma_head"),
                    ("loop_beta", "beta_head"),
                    ("loop_gate", "gate_head"),
                ] {
                    let tbl = make_table_out(&format!("{hp}.loop_conditioning.{head}"), hs);
                    writer
                        .add_tensor(&format!("{ap}.{dst}"), DType::F32, &[cfg.max_loops as u64, hs as u64], &f32_slice_bytes(&tbl))
                        .unwrap();
                }
                let ag = make_table_out(&format!("{hp}.loop_conditioning.adapter_gate"), rank);
                writer
                    .add_tensor(&format!("{ap}.loop_adapter_gate"), DType::F32, &[cfg.max_loops as u64, rank as u64], &f32_slice_bytes(&ag))
                    .unwrap();
            }
        }

        match cfg.layer_kinds[l] {
            Dory2LayerKind::Gdp => {
                let mp = format!("{hp}.mixer");
                let v_w = gen_vec(&format!("{mp}.v_proj.weight"), m * vd * hs, lin_scale(hs, 0.5), 0.0);
                let k_w = gen_vec(&format!("{mp}.k_proj.weight"), m * kd * hs, lin_scale(hs, 0.5), 0.0);
                let q_w = gen_vec(&format!("{mp}.q_proj.weight"), kd * hs, lin_scale(hs, 0.5), 0.0);
                let z_w = gen_vec(&format!("{mp}.z_proj.weight"), vd * hs, lin_scale(hs, 0.5), 0.0);
                let b_w = gen_vec(&format!("{mp}.b_proj.weight"), m * hv * hs, lin_scale(hs, 0.5), 0.0);
                let a_w = gen_vec(&format!("{mp}.a_proj.weight"), hv * hs, lin_scale(hs, 0.5), 0.0);
                let mut gdp_in = Vec::with_capacity(cfg.gdp_in_rows() * hs);
                gdp_in.extend_from_slice(&v_w);
                gdp_in.extend_from_slice(&k_w);
                gdp_in.extend_from_slice(&q_w);
                gdp_in.extend_from_slice(&z_w);
                gdp_in.extend_from_slice(&b_w);
                gdp_in.extend_from_slice(&a_w);
                add_q4_matrix(&mut writer, &format!("{ap}.gdp_in.weight"), &gdp_in, cfg.gdp_in_rows(), hs, false);
                let out_w = gen_vec(&format!("{mp}.out_proj.weight"), hs * vd, lin_scale(vd, 0.5), 0.0);
                add_q4_matrix(&mut writer, &format!("{ap}.gdp_out.weight"), &out_w, hs, vd, false);
                let conv = gen_vec(&format!("{mp}.conv1d.weight"), conv_ch * kern, 0.3, 0.0);
                writer.add_tensor(&format!("{ap}.gdp_conv.weight"), DType::F32, &[conv_ch as u64, kern as u64], &f32_slice_bytes(&conv)).unwrap();
                let a_log = gen_vec(&format!("{mp}.A_log"), hv, 0.5, -1.5);
                writer.add_tensor(&format!("{ap}.gdp_a_log"), DType::F32, &[hv as u64], &f32_slice_bytes(&a_log)).unwrap();
                let dt_bias = gen_vec(&format!("{mp}.dt_bias"), hv, 0.5, -0.5);
                writer.add_tensor(&format!("{ap}.gdp_dt_bias"), DType::F32, &[hv as u64], &f32_slice_bytes(&dt_bias)).unwrap();
                let gnorm = gen_vec(&format!("{mp}.norm.weight"), vd, 0.1, 1.0);
                writer.add_tensor(&format!("{ap}.gdp_norm.weight"), DType::F32, &[vd as u64], &f32_slice_bytes(&gnorm)).unwrap();
            }
            Dory2LayerKind::Attention => {
                let mp = format!("{hp}.mixer");
                let q_w = gen_vec(&format!("{mp}.q_proj.weight"), nh * hd * hs, lin_scale(hs, 0.5), 0.0);
                let k_w = gen_vec(&format!("{mp}.k_proj.weight"), nk * hd * hs, lin_scale(hs, 0.5), 0.0);
                let v_w = gen_vec(&format!("{mp}.v_proj.weight"), nk * hd * hs, lin_scale(hs, 0.5), 0.0);
                let o_w = gen_vec(&format!("{mp}.o_proj.weight"), hs * nh * hd, lin_scale(nh * hd, 0.5), 0.0);
                add_q4_matrix(&mut writer, &format!("{ap}.attn_q.weight"), &q_w, nh * hd, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.attn_k.weight"), &k_w, nk * hd, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.attn_v.weight"), &v_w, nk * hd, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.attn_output.weight"), &o_w, hs, nh * hd, false);
            }
            Dory2LayerKind::Mlp => {
                let mp = format!("{hp}.mixer");
                let up_w = gen_vec(&format!("{mp}.up_proj.weight"), inter * hs, lin_scale(hs, 0.5), 0.0);
                let dn_w = gen_vec(&format!("{mp}.down_proj.weight"), hs * inter, lin_scale(inter, 0.5), 0.0);
                add_q4_matrix(&mut writer, &format!("{ap}.ffn_up.weight"), &up_w, inter, hs, false);
                add_q4_matrix(&mut writer, &format!("{ap}.ffn_down.weight"), &dn_w, hs, inter, false);
            }
        }
    }

    writer.finish().unwrap();
    TempPack { path }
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

fn argmax_slice(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i as u32
}

fn open_pair(
    pack: &TempPack,
    max_ctx: usize,
) -> (Arc<Dory2CpuModel>, Arc<Dory2HexagonModel>) {
    let cpu_ws = WeightSource::open(&pack.path).unwrap();
    let cpu_model = Arc::new(Dory2CpuModel::load(cpu_ws).unwrap());
    let hex_ws = WeightSource::open(&pack.path).unwrap();
    let backend: Arc<dyn Dory2DspBackend> = Arc::new(HostEmuBackend {
        lib: Arc::clone(host_emu_lib()),
    });
    let hex_model = Arc::new(
        Dory2HexagonModel::load_with_backend(hex_ws, max_ctx, KvFormat::Q8G32, backend).unwrap(),
    );
    (cpu_model, hex_model)
}

#[test]
fn dory2_c_kernel_verifier_passes() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
    let src = dsp_dir.join("dory2_verify.c");
    let bin = std::env::temp_dir().join(format!(
        "aegon_dory2_verify_test_{}",
        std::process::id()
    ));
    let status = Command::new("cc")
        .args([
            "-O0",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Wno-psabi",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            "-Werror",
        ])
        .arg(format!("-I{}", dsp_dir.display()))
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .arg("-lm")
        .status()
        .expect("failed to invoke cc");
    assert!(status.success(), "compiling dory2_verify.c failed");

    let out = Command::new(&bin).output().expect("failed to run dory2_verify");
    let _ = std::fs::remove_file(&bin);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "dory2_verify failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("ALL DORY2 KERNEL VERIFIER CHECKS PASSED"),
        "missing pass banner:\n{stdout}"
    );
}

#[test]
fn dory2_tiny_matches_cpu_oracle_all_loops_and_kv_modes() {
    let pack = build_tiny_hvx_pack();
    let (cpu_model, hex_model) = open_pair(&pack, 64);
    let prompt: [u32; 8] = [5, 17, 42, 99, 13, 201, 77, 8];

    for kv_mode in [Dory2KvMode::PerLoop, Dory2KvMode::LastLoop] {
        for loops in 1..=4 {
            let mut cpu = Dory2CpuSession::with_options(
                Arc::clone(&cpu_model),
                64,
                2,
                loops,
                kv_mode,
            )
            .unwrap();
            let mut hex = Dory2HexagonSession::with_options(
                Arc::clone(&hex_model),
                64,
                2,
                loops,
                kv_mode,
            )
            .unwrap();

            assert_eq!(hex.virtual_layer_count(), cpu.virtual_layer_count());
            cpu.prefill_tokens(&prompt[..4]).unwrap();
            cpu.prefill_tokens(&prompt[4..8]).unwrap();
            hex.prefill_tokens(&prompt[..4]).unwrap();
            hex.prefill_tokens(&prompt[4..8]).unwrap();

            let hex_logits = hex.read_logits().unwrap().to_vec();
            let (cos, max_err) = cosine_and_max_err(&cpu.logits, &hex_logits);
            let cpu_arg = argmax_slice(&cpu.logits);
            let hex_arg = argmax_slice(&hex_logits);
            let dsp_top2_arg = hex.last_top2().best_id;
            assert!(
                cos > 0.998 && max_err < 0.05,
                "K={loops} {kv_mode:?} prefill mismatch: cos={cos:.6} max_err={max_err:.4e}"
            );
            assert_eq!(
                cpu_arg, hex_arg,
                "K={loops} {kv_mode:?} prefill argmax mismatch"
            );
            assert_eq!(
                dsp_top2_arg, hex_arg,
                "K={loops} {kv_mode:?} DSP top2 argmax mismatch"
            );

            for (l, &kind) in cpu_model.cfg.layer_kinds.iter().enumerate() {
                if kind != Dory2LayerKind::Gdp {
                    continue;
                }
                let k_end = if cpu_model.cfg.region(l) == Dory2Region::Recurrent {
                    loops
                } else {
                    1
                };
                for k in 0..k_end {
                    let (cc, cs) = cpu.gdp_state(l, k).unwrap();
                    let (hc, hs) = hex.gdp_state(l, k).unwrap();
                    let (c_cos, c_err) = cosine_and_max_err(cc, &hc);
                    let (s_cos, s_err) = cosine_and_max_err(cs, &hs);
                    assert!(
                        c_cos > 0.998 && c_err < 0.05 && s_cos > 0.998 && s_err < 0.05,
                        "K={loops} {kv_mode:?} layer={l} k={k} GDP state mismatch: conv=({c_cos:.6},{c_err:.3e}) s=({s_cos:.6},{s_err:.3e})"
                    );
                }
            }

            let mut next_tok = hex_arg;
            for step in 0..3 {
                cpu.forward_token(next_tok, true).unwrap();
                let got_arg = hex.forward_token_argmax(next_tok).unwrap();
                let got_logits = hex.read_logits().unwrap().to_vec();
                let (d_cos, d_err) = cosine_and_max_err(&cpu.logits, &got_logits);
                let exp_arg = argmax_slice(&cpu.logits);
                let hex_cpu_arg = argmax_slice(&got_logits);
                eprintln!(
                    "K={loops} {kv_mode:?} step={step}: cos={d_cos:.6} max_err={d_err:.4e} cpu_arg={exp_arg}({:.5}) hex_arg={got_arg}({:.5}) hex_cpu_arg={hex_cpu_arg} cpu[hex]={:.5} hex[cpu]={:.5}",
                    cpu.logits[exp_arg as usize],
                    got_logits[got_arg as usize],
                    cpu.logits[got_arg as usize],
                    got_logits[exp_arg as usize],
                );
                assert!(
                    d_cos > 0.998 && d_err < 0.05,
                    "K={loops} {kv_mode:?} decode step {step} mismatch: cos={d_cos:.6} max_err={d_err:.4e}"
                );
                assert_eq!(got_arg, hex_cpu_arg, "K={loops} {kv_mode:?} decode step {step} DSP top2 vs read_logits argmax");
                let gap = (cpu.logits[exp_arg as usize] - cpu.logits[got_arg as usize]).abs();
                assert!(
                    got_arg == exp_arg || gap < 2.0 * d_err,
                    "K={loops} {kv_mode:?} decode step {step} argmax mismatch beyond tolerance: got={got_arg} exp={exp_arg} gap={gap:.4e} max_err={d_err:.4e}"
                );
                next_tok = exp_arg;
            }
        }
    }
}

#[test]
fn dory2_tiny_prefill_splits_and_multi_turn() {
    let pack = build_tiny_hvx_pack();
    let (cpu_model, hex_model) = open_pair(&pack, 64);
    let tokens: [u32; 9] = [10, 22, 35, 64, 128, 7, 91, 144, 3];

    let mut hex_single = Dory2HexagonSession::with_options(
        Arc::clone(&hex_model),
        64,
        2,
        3,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    for &tok in &tokens {
        hex_single.forward_token(tok, true).unwrap();
    }
    let single_logits = hex_single.read_logits().unwrap().to_vec();

    for splits in [&[9usize][..], &[4, 5], &[2, 3, 4], &[1, 6, 2]] {
        let mut hex_batched = Dory2HexagonSession::with_options(
            Arc::clone(&hex_model),
            64,
            2,
            3,
            Dory2KvMode::PerLoop,
        )
        .unwrap();
        let mut off = 0usize;
        for &sz in splits {
            hex_batched.prefill_tokens(&tokens[off..off + sz]).unwrap();
            off += sz;
        }
        let batched_logits = hex_batched.read_logits().unwrap().to_vec();
        let (cos, max_err) = cosine_and_max_err(&single_logits, &batched_logits);
        assert!(
            cos > 0.9999 && max_err < 1e-2,
            "PerLoop split {splits:?} diverged from single-token: cos={cos:.6} max_err={max_err:.4e}"
        );
        assert_eq!(argmax_slice(&single_logits), argmax_slice(&batched_logits));
        for l in [0usize, 3, 6, 8] {
            let k_end = if hex_model.cfg.region(l) == Dory2Region::Recurrent {
                3
            } else {
                1
            };
            for k in 0..k_end {
                let (c1, s1) = hex_single.gdp_state(l, k).unwrap();
                let (c2, s2) = hex_batched.gdp_state(l, k).unwrap();
                let (_, ce) = cosine_and_max_err(&c1, &c2);
                let (_, se) = cosine_and_max_err(&s1, &s2);
                assert!(
                    ce < 5e-3 && se < 5e-3,
                    "PerLoop split {splits:?} GDP state layer={l} k={k} err=({ce:.3e},{se:.3e})"
                );
            }
        }
    }

    let mut cpu_mt = Dory2CpuSession::with_options(
        Arc::clone(&cpu_model),
        64,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    let mut hex_mt = Dory2HexagonSession::with_options(
        Arc::clone(&hex_model),
        64,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    let turn1 = [12u32, 34, 56, 78];
    let turn2 = [90u32, 111, 222];
    cpu_mt.prefill_tokens(&turn1).unwrap();
    hex_mt.prefill_tokens(&turn1).unwrap();
    let mut tok = argmax_slice(hex_mt.read_logits().unwrap());
    for _ in 0..3 {
        cpu_mt.forward_token(tok, true).unwrap();
        tok = hex_mt.forward_token_argmax(tok).unwrap();
        assert_eq!(tok, argmax_slice(&cpu_mt.logits));
    }
    let all_cpu = cpu_mt.prefill_tokens_all_logits(&turn2).unwrap();
    let all_hex = hex_mt.prefill_tokens_all_logits(&turn2).unwrap();
    let (mt_cos, mt_err) = cosine_and_max_err(&all_cpu, &all_hex);
    assert!(
        mt_cos > 0.998 && mt_err < 0.05,
        "multi-turn all_logits mismatch: cos={mt_cos:.6} max_err={mt_err:.4e}"
    );
    for _ in 0..3 {
        cpu_mt.forward_token(tok, true).unwrap();
        tok = hex_mt.forward_token_argmax(tok).unwrap();
        assert_eq!(tok, argmax_slice(&cpu_mt.logits));
    }
}

#[test]
fn dory2_tiny_snapshot_restore_reset_and_error_rules() {
    let pack = build_tiny_hvx_pack();
    let (_, hex_model) = open_pair(&pack, 64);

    let mut sess = Dory2HexagonSession::with_options(
        Arc::clone(&hex_model),
        64,
        2,
        3,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    sess.prefill_tokens(&[4, 15, 29, 88]).unwrap();
    let snap = sess.snapshot().unwrap();
    assert_eq!(snap.pos(), 4);
    assert_eq!(snap.loops(), 3);
    assert_eq!(snap.kv_mode(), Dory2KvMode::PerLoop);

    assert!(sess.set_loops(2).is_err());
    assert!(sess.set_kv_mode(Dory2KvMode::LastLoop).is_err());
    assert!(sess.set_loops(0).is_err());
    assert!(sess.set_loops(5).is_err());
    assert!(sess.truncate(2).is_err());
    assert!(sess.truncate(5).is_err());
    assert!(sess.truncate(4).is_ok());

    let mut run1_toks = Vec::new();
    let mut cur = 71u32;
    for _ in 0..3 {
        cur = sess.forward_token_argmax(cur).unwrap();
        run1_toks.push(cur);
    }
    let run1_logits = sess.read_logits().unwrap().to_vec();

    sess.restore(&snap).unwrap();
    assert_eq!(sess.pos, 4);
    let mut run2_toks = Vec::new();
    let mut cur2 = 71u32;
    for _ in 0..3 {
        cur2 = sess.forward_token_argmax(cur2).unwrap();
        run2_toks.push(cur2);
    }
    let run2_logits = sess.read_logits().unwrap().to_vec();
    assert_eq!(run1_toks, run2_toks);
    assert_eq!(run1_logits, run2_logits);

    sess.reset();
    assert_eq!(sess.pos, 0);
    assert!(sess.set_loops(2).is_ok());
    assert!(sess.set_kv_mode(Dory2KvMode::LastLoop).is_ok());
    assert!(sess.restore(&snap).is_err());
    assert!(sess.set_kv_mode(Dory2KvMode::PerLoop).is_ok());
    assert!(sess.restore(&snap).is_err());
    assert!(sess.set_loops(3).is_ok());

    sess.prefill_tokens(&[4, 15, 29, 88]).unwrap();
    let mut cur3 = 71u32;
    for _ in 0..3 {
        cur3 = sess.forward_token_argmax(cur3).unwrap();
    }
    let run3_logits = sess.read_logits().unwrap().to_vec();
    assert_eq!(run1_logits, run3_logits);
}

#[test]
fn dory2_4b_memory_budget_table_and_validation() {
    let cfg = real_4b_config();
    validate_dory2_hexagon_config(&cfg).unwrap();
    let max_b = dory2_max_prefill_b(&cfg);
    let peak_128 = dory2_scratch_peak_bytes(&cfg, 128);
    let peak_32 = dory2_scratch_peak_bytes(&cfg, 32);
    let peak_1 = dory2_scratch_peak_bytes(&cfg, 1);
    eprintln!(
        "DORY2-4B SCRATCH: B=1 {:.1} KiB | B=32 {:.2} MiB | B=128 {:.2} MiB (max_prefill_b={max_b})",
        peak_1 as f64 / 1024.0,
        peak_32 as f64 / 1_048_576.0,
        peak_128 as f64 / 1_048_576.0,
    );
    assert_eq!(max_b, 128, "real 4B must fit full B=128 in g_prefill_l2");
    assert!(peak_128 <= 13824 * 1024);

    for fmt in [KvFormat::Q8G32, KvFormat::F16] {
        for kv_mode in [Dory2KvMode::PerLoop, Dory2KvMode::LastLoop] {
            for loops in 1..=4 {
                let max_ctx = dory2_max_hexagon_ctx_from_config(&cfg, loops, kv_mode, fmt).unwrap();
                assert!(
                    max_ctx >= 4096,
                    "real 4B K={loops} {kv_mode:?} {fmt:?}: max_ctx={max_ctx} unexpectedly small"
                );
                let planned_4k =
                    planned_dory2_hexagon_bytes_from_config(&cfg, 4096, loops, kv_mode, fmt)
                        .unwrap();
                let planned_max =
                    planned_dory2_hexagon_bytes_from_config(&cfg, max_ctx, loops, kv_mode, fmt)
                        .unwrap();
                assert!(
                    planned_max <= HEXAGON_DENSE_MAPPED_RPCMEM_BYTES,
                    "K={loops} {kv_mode:?} {fmt:?}: planned_max {planned_max} > 3084 MiB"
                );
                eprintln!(
                    "DORY2-4B MEM fmt={fmt:?} mode={kv_mode:?} K={loops}: planned@4k={:.1} MiB planned@max={:.1} MiB max_ctx={max_ctx}",
                    planned_4k as f64 / 1_048_576.0,
                    planned_max as f64 / 1_048_576.0,
                );
            }
        }
    }

    let mut bad = cfg.clone();
    bad.adapter_rank = 32;
    assert!(validate_dory2_hexagon_config(&bad).is_err());

    let mut bad2 = cfg.clone();
    bad2.conv_kernel = 3;
    assert!(validate_dory2_hexagon_config(&bad2).is_err());

    let mut bad3 = cfg.clone();
    bad3.gdp_key_dim = 256;
    assert!(validate_dory2_hexagon_config(&bad3).is_err());

    let pack = build_tiny_hvx_pack();
    let (_, hex_model) = open_pair(&pack, 64);
    let mut sess = Dory2HexagonSession::new(Arc::clone(&hex_model), 64, 2).unwrap();
    let too_many = vec![1u32; 65];
    assert!(sess.prefill_tokens(&too_many).is_err());
}

struct TrackingState {
    current_mapped: usize,
    peak_mapped: usize,
    active_allocs: HashMap<usize, usize>,
    dirty_fill: Option<u8>,
    fail_allocs_remaining: usize,
    fail_all_allocs: bool,
    fail_sync_target_size: Option<usize>,
    fail_sync_remaining: usize,
    fail_all_target_syncs: bool,
    sync_to_device_sizes: Vec<usize>,
}

struct TrackingEmuBackend {
    inner: HostEmuBackend,
    state: Mutex<TrackingState>,
}

impl TrackingEmuBackend {
    fn new(dirty_fill: Option<u8>) -> Arc<Self> {
        Arc::new(Self {
            inner: HostEmuBackend {
                lib: Arc::clone(host_emu_lib()),
            },
            state: Mutex::new(TrackingState {
                current_mapped: 0,
                peak_mapped: 0,
                active_allocs: HashMap::new(),
                dirty_fill,
                fail_allocs_remaining: 0,
                fail_all_allocs: false,
                fail_sync_target_size: None,
                fail_sync_remaining: 0,
                fail_all_target_syncs: false,
                sync_to_device_sizes: Vec::new(),
            }),
        })
    }

    fn current_mapped(&self) -> usize {
        self.state.lock().unwrap().current_mapped
    }

    fn peak_mapped(&self) -> usize {
        self.state.lock().unwrap().peak_mapped
    }

    fn reset_peak(&self) {
        let mut st = self.state.lock().unwrap();
        st.peak_mapped = st.current_mapped;
    }

    fn take_sync_sizes(&self) -> Vec<usize> {
        std::mem::take(&mut self.state.lock().unwrap().sync_to_device_sizes)
    }

    fn fail_next_allocs(&self, count: usize) {
        let mut st = self.state.lock().unwrap();
        st.fail_allocs_remaining = count;
        st.fail_all_allocs = false;
    }

    fn set_fail_all_allocs(&self, fail: bool) {
        let mut st = self.state.lock().unwrap();
        st.fail_all_allocs = fail;
        st.fail_allocs_remaining = 0;
    }

    fn fail_sync_for_size(&self, size: usize, count: usize, persistent: bool) {
        let mut st = self.state.lock().unwrap();
        st.fail_sync_target_size = Some(size);
        st.fail_sync_remaining = count;
        st.fail_all_target_syncs = persistent;
    }
}

impl Dory2DspBackend for TrackingEmuBackend {
    fn alloc_mapped(&self, size: usize) -> Result<(*mut u8, u64), String> {
        let dirty_fill = {
            let mut st = self.state.lock().unwrap();
            if st.fail_all_allocs {
                return Err(format!("injected persistent alloc_mapped failure (size={size})"));
            }
            if st.fail_allocs_remaining > 0 {
                st.fail_allocs_remaining -= 1;
                return Err(format!("injected transient alloc_mapped failure (size={size})"));
            }
            st.dirty_fill
        };
        let (ptr, va) = self.inner.alloc_mapped(size)?;
        if let Some(byte) = dirty_fill {
            // SAFETY: `ptr` was just allocated by `inner.alloc_mapped` for `size` bytes.
            unsafe { std::ptr::write_bytes(ptr, byte, size) };
        }
        let mut st = self.state.lock().unwrap();
        let prev = st.active_allocs.insert(ptr as usize, size);
        assert!(prev.is_none(), "duplicate active mapping pointer");
        st.current_mapped = st.current_mapped.saturating_add(size);
        if st.current_mapped > st.peak_mapped {
            st.peak_mapped = st.current_mapped;
        }
        Ok((ptr, va))
    }

    fn free_mapped(&self, ptr: *mut u8, dsp_va: u64, size: usize) {
        if !ptr.is_null() {
            let mut st = self.state.lock().unwrap();
            let tracked = st
                .active_allocs
                .remove(&(ptr as usize))
                .expect("free_mapped called on unknown or already-freed pointer");
            assert_eq!(tracked, size, "free_mapped size mismatch");
            st.current_mapped = st.current_mapped.saturating_sub(size);
        }
        self.inner.free_mapped(ptr, dsp_va, size);
    }

    fn sync_to_device(&self, ptr: *mut u8, size: usize) -> Result<(), String> {
        {
            let mut st = self.state.lock().unwrap();
            st.sync_to_device_sizes.push(size);
            if st.fail_sync_target_size == Some(size) {
                if st.fail_all_target_syncs {
                    return Err(format!("injected persistent sync_to_device failure (size={size})"));
                }
                if st.fail_sync_remaining > 0 {
                    st.fail_sync_remaining -= 1;
                    return Err(format!("injected transient sync_to_device failure (size={size})"));
                }
            }
        }
        self.inner.sync_to_device(ptr, size)
    }

    fn sync_from_device(&self, ptr: *mut u8, size: usize) -> Result<(), String> {
        self.inner.sync_from_device(ptr, size)
    }

    fn invoke_dory2_step(&self, args: &mut [RemoteArg]) -> Result<(), String> {
        self.inner.invoke_dory2_step(args)
    }

    fn ensure_active(&self) -> Result<(), String> {
        self.inner.ensure_active()
    }

    fn yield_resources(&self) {
        self.inner.yield_resources()
    }

    fn vtcm_bytes(&self) -> u64 {
        self.inner.vtcm_bytes()
    }
}

fn open_pair_with_tracking(
    pack: &TempPack,
    max_ctx: usize,
    dirty_fill: Option<u8>,
) -> (Arc<Dory2CpuModel>, Arc<Dory2HexagonModel>, Arc<TrackingEmuBackend>) {
    let cpu_ws = WeightSource::open(&pack.path).unwrap();
    let cpu_model = Arc::new(Dory2CpuModel::load(cpu_ws).unwrap());
    let hex_ws = WeightSource::open(&pack.path).unwrap();
    let tracker = TrackingEmuBackend::new(dirty_fill);
    let backend: Arc<dyn Dory2DspBackend> = tracker.clone();
    let hex_model = Arc::new(
        Dory2HexagonModel::load_with_backend(hex_ws, max_ctx, KvFormat::Q8G32, backend).unwrap(),
    );
    (cpu_model, hex_model, tracker)
}

#[test]
fn dory2_reconfigure_peak_mapped_bytes_and_dirty_state_zeroing() {
    let pack = build_tiny_hvx_pack();
    let (cpu_model, hex_model, tracker) = open_pair_with_tracking(&pack, 64, Some(0xA5));
    let cfg = &hex_model.cfg;
    let model_mapped = tracker.current_mapped();
    let vlayers_bytes = (cfg.virtual_layers(cfg.max_loops) * std::mem::size_of::<Dory2LayerDesc>())
        .next_multiple_of(4096);
    let base_mapped = model_mapped + vlayers_bytes;
    let st_k2_per = Dory2HexStateLayout::from_config(cfg, 64, 2, Dory2KvMode::PerLoop, KvFormat::Q8G32)
        .total_bytes;
    let st_k4_per = Dory2HexStateLayout::from_config(cfg, 64, 4, Dory2KvMode::PerLoop, KvFormat::Q8G32)
        .total_bytes;
    let st_k4_last = Dory2HexStateLayout::from_config(cfg, 64, 4, Dory2KvMode::LastLoop, KvFormat::Q8G32)
        .total_bytes;
    let st_k3_per = Dory2HexStateLayout::from_config(cfg, 64, 3, Dory2KvMode::PerLoop, KvFormat::Q8G32)
        .total_bytes;
    assert!(st_k4_per > st_k2_per && st_k4_per > st_k4_last);

    let _ = tracker.take_sync_sizes();
    let mut sess = Dory2HexagonSession::with_options(
        Arc::clone(&hex_model),
        64,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    let init_syncs = tracker.take_sync_sizes();
    assert!(
        init_syncs.contains(&st_k2_per),
        "initial state buffer was not flushed via sync_to_device"
    );
    assert!(
        init_syncs.contains(&vlayers_bytes),
        "initial vlayers buffer was not flushed via sync_to_device"
    );
    assert_eq!(tracker.current_mapped(), base_mapped + st_k2_per);
    let (c0, s0) = sess.gdp_state(0, 0).unwrap();
    assert!(c0.iter().all(|&v| v == 0.0) && s0.iter().all(|&v| v == 0.0));

    tracker.reset_peak();
    sess.set_loops(4).unwrap();
    assert_eq!(tracker.current_mapped(), base_mapped + st_k4_per);
    assert!(
        tracker.peak_mapped() <= base_mapped + st_k4_per,
        "peak {} exceeded single-state bound {} (old+new would be {})",
        tracker.peak_mapped(),
        base_mapped + st_k4_per,
        base_mapped + st_k2_per + st_k4_per
    );
    assert!(tracker.peak_mapped() < base_mapped + st_k2_per + st_k4_per);
    let reconf_syncs = tracker.take_sync_sizes();
    assert!(reconf_syncs.contains(&st_k4_per));
    let (c1, s1) = sess.gdp_state(3, 3).unwrap();
    assert!(c1.iter().all(|&v| v == 0.0) && s1.iter().all(|&v| v == 0.0));

    tracker.reset_peak();
    sess.set_kv_mode(Dory2KvMode::LastLoop).unwrap();
    assert_eq!(tracker.current_mapped(), base_mapped + st_k4_last);
    assert!(tracker.peak_mapped() <= base_mapped + st_k4_per.max(st_k4_last));
    assert!(tracker.peak_mapped() < base_mapped + st_k4_per + st_k4_last);

    tracker.reset_peak();
    sess.set_loops(3).unwrap();
    sess.set_kv_mode(Dory2KvMode::PerLoop).unwrap();
    assert_eq!(tracker.current_mapped(), base_mapped + st_k3_per);
    assert!(tracker.peak_mapped() <= base_mapped + st_k4_last.max(st_k3_per));

    let prompt = [5u32, 17, 42, 99];
    let mut cpu = Dory2CpuSession::with_options(
        Arc::clone(&cpu_model),
        64,
        2,
        3,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    cpu.prefill_tokens(&prompt).unwrap();
    sess.prefill_tokens(&prompt).unwrap();
    let hex_logits = sess.read_logits().unwrap().to_vec();
    let (cos, max_err) = cosine_and_max_err(&cpu.logits, &hex_logits);
    assert!(cos > 0.998 && max_err < 0.05, "cos={cos:.6} max_err={max_err:.4e}");
    assert_eq!(argmax_slice(&cpu.logits), argmax_slice(&hex_logits));

    drop(sess);
    drop(hex_model);
    assert_eq!(tracker.current_mapped(), 0);
}

#[test]
fn dory2_reconfigure_alloc_failure_recovers_or_marks_unusable() {
    let pack = build_tiny_hvx_pack();
    let (cpu_model, hex_model, tracker) = open_pair_with_tracking(&pack, 64, Some(0xA5));
    let model_mapped = tracker.current_mapped();
    let vlayers_bytes = (hex_model.cfg.virtual_layers(hex_model.cfg.max_loops)
        * std::mem::size_of::<Dory2LayerDesc>())
    .next_multiple_of(4096);
    let base_mapped = model_mapped + vlayers_bytes;
    let st_k2 = Dory2HexStateLayout::from_config(
        &hex_model.cfg,
        64,
        2,
        Dory2KvMode::PerLoop,
        KvFormat::Q8G32,
    )
    .total_bytes;

    let mut sess = Dory2HexagonSession::with_options(
        Arc::clone(&hex_model),
        64,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    tracker.fail_next_allocs(1);
    let err = sess.set_loops(4).unwrap_err();
    assert!(err.contains("restored previous state"), "unexpected err: {err}");
    assert_eq!(sess.loops(), 2);
    assert_eq!(sess.kv_mode(), Dory2KvMode::PerLoop);
    assert_eq!(tracker.current_mapped(), base_mapped + st_k2);

    let prompt = [7u32, 19, 31, 55];
    let mut cpu = Dory2CpuSession::with_options(
        Arc::clone(&cpu_model),
        64,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    cpu.prefill_tokens(&prompt).unwrap();
    sess.prefill_tokens(&prompt).unwrap();
    let hex_logits = sess.read_logits().unwrap().to_vec();
    let (cos, max_err) = cosine_and_max_err(&cpu.logits, &hex_logits);
    assert!(cos > 0.998 && max_err < 0.05, "cos={cos:.6} max_err={max_err:.4e}");
    assert_eq!(argmax_slice(&cpu.logits), argmax_slice(&hex_logits));
    let snap = sess.snapshot().unwrap();

    sess.reset();
    tracker.set_fail_all_allocs(true);
    let fatal_err = sess.set_loops(4).unwrap_err();
    assert!(fatal_err.contains("unusable"), "unexpected err: {fatal_err}");
    assert_eq!(tracker.current_mapped(), base_mapped);

    assert!(sess.forward_token(5, true).is_err());
    assert!(sess.forward_token_argmax(5).is_err());
    assert!(sess.prefill_tokens(&[5, 6]).is_err());
    assert!(sess.prefill_tokens(&[]).is_err());
    assert!(sess.prefill_tokens_all_logits(&[5]).is_err());
    assert!(sess.prefill_tokens_all_logits(&[]).is_err());
    assert!(sess.read_logits().is_err());
    assert!(sess.snapshot().is_err());
    assert!(sess.restore(&snap).is_err());
    assert!(sess.gdp_state(0, 0).is_err());
    assert!(sess.truncate(0).is_err());
    assert!(sess.set_loops(2).is_err());
    assert!(sess.set_loops(3).is_err());
    assert!(sess.set_kv_mode(Dory2KvMode::PerLoop).is_err());
    assert!(sess.set_kv_mode(Dory2KvMode::LastLoop).is_err());
    sess.reset();
    assert!(sess.forward_token(5, true).is_err());

    drop(sess);
    assert_eq!(tracker.current_mapped(), model_mapped);
    drop(hex_model);
    assert_eq!(tracker.current_mapped(), 0);
}

#[test]
fn dory2_reconfigure_vlayers_write_failure_never_mismatches() {
    let pack = build_tiny_hvx_pack();
    let (cpu_model, hex_model, tracker) = open_pair_with_tracking(&pack, 64, Some(0xA5));
    let model_mapped = tracker.current_mapped();
    let vlayers_bytes = (hex_model.cfg.virtual_layers(hex_model.cfg.max_loops)
        * std::mem::size_of::<Dory2LayerDesc>())
    .next_multiple_of(4096);
    let base_mapped = model_mapped + vlayers_bytes;
    let st_k2 = Dory2HexStateLayout::from_config(
        &hex_model.cfg,
        64,
        2,
        Dory2KvMode::PerLoop,
        KvFormat::Q8G32,
    )
    .total_bytes;

    let mut sess = Dory2HexagonSession::with_options(
        Arc::clone(&hex_model),
        64,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();

    tracker.fail_sync_for_size(vlayers_bytes, 1, false);
    let err = sess.set_loops(4).unwrap_err();
    assert!(err.contains("restored previous state"), "unexpected err: {err}");
    assert_eq!(sess.loops(), 2);
    assert_eq!(sess.kv_mode(), Dory2KvMode::PerLoop);
    assert_eq!(tracker.current_mapped(), base_mapped + st_k2);

    let prompt = [9u32, 23, 45, 67];
    let mut cpu_k2 = Dory2CpuSession::with_options(
        Arc::clone(&cpu_model),
        64,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    let mut cpu_k4 = Dory2CpuSession::with_options(
        Arc::clone(&cpu_model),
        64,
        2,
        4,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    cpu_k2.prefill_tokens(&prompt).unwrap();
    cpu_k4.prefill_tokens(&prompt).unwrap();
    sess.prefill_tokens(&prompt).unwrap();
    let hex_logits = sess.read_logits().unwrap().to_vec();
    let (cos_k2, err_k2) = cosine_and_max_err(&cpu_k2.logits, &hex_logits);
    let (cos_k4, _) = cosine_and_max_err(&cpu_k4.logits, &hex_logits);
    assert!(
        cos_k2 > 0.998 && err_k2 < 0.05 && cos_k2 > cos_k4,
        "after vlayers rollback, output must match K=2 (cos_k2={cos_k2:.6}, err_k2={err_k2:.4e}, cos_k4={cos_k4:.6})"
    );
    assert_eq!(argmax_slice(&cpu_k2.logits), argmax_slice(&hex_logits));

    sess.reset();
    tracker.fail_sync_for_size(vlayers_bytes, 0, true);
    let fatal_err = sess.set_loops(4).unwrap_err();
    assert!(fatal_err.contains("unusable"), "unexpected err: {fatal_err}");
    assert_eq!(tracker.current_mapped(), base_mapped);
    assert!(sess.forward_token(5, true).is_err());
    assert!(sess.prefill_tokens(&[5]).is_err());
    assert!(sess.set_loops(2).is_err());
    assert!(sess.snapshot().is_err());

    drop(sess);
    assert_eq!(tracker.current_mapped(), model_mapped);
    drop(hex_model);
    assert_eq!(tracker.current_mapped(), 0);
}

#[test]
fn dory2_tiny_hmx_b128_prefill_matches_cpu_and_hvx() {
    let pack = build_tiny_hvx_pack();
    let (cpu_model, hvx_model) = open_pair(&pack, 256);
    let hmx_ws = WeightSource::open(&pack.path).unwrap();
    let hmx_backend: Arc<dyn Dory2DspBackend> = Arc::new(HostEmuBackend {
        lib: Arc::clone(host_emu_hmx_lib()),
    });
    let hmx_model = Arc::new(
        Dory2HexagonModel::load_with_backend(hmx_ws, 256, KvFormat::Q8G32, hmx_backend).unwrap(),
    );
    assert!(hmx_model.hmx_on);

    let prompt: Vec<u32> = (0..128u32).map(|i| (i * 13 + 7) % 319).collect();
    let mut cpu = Dory2CpuSession::with_options(
        Arc::clone(&cpu_model),
        256,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    let mut hvx = Dory2HexagonSession::with_options(
        Arc::clone(&hvx_model),
        256,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    let mut hmx = Dory2HexagonSession::with_options(
        Arc::clone(&hmx_model),
        256,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    assert_eq!(hvx.prefill_chunk_size(), 32);
    assert_eq!(hmx.prefill_chunk_size(), 128);

    cpu.prefill_tokens(&prompt).unwrap();
    hvx.prefill_tokens(&prompt).unwrap();
    hmx.prefill_tokens(&prompt).unwrap();

    let st = hmx.last_step_stats();
    assert!(st[7] > 0, "expected HMX matmuls > 0, got stats={st:?}");
    assert_eq!(st[8], 0, "unexpected HMX fallback: stats={st:?}");

    let hmx_logits = hmx.read_logits().unwrap().to_vec();
    let hvx_logits = hvx.read_logits().unwrap().to_vec();
    let (cos_cpu, err_cpu) = cosine_and_max_err(&cpu.logits, &hmx_logits);
    let (cos_hvx, err_hvx) = cosine_and_max_err(&hvx_logits, &hmx_logits);
    eprintln!(
        "DORY2 HMX B=128 K=2: vs_cpu=(cos={cos_cpu:.6}, max={err_cpu:.4e}) vs_hvx=(cos={cos_hvx:.6}, max={err_hvx:.4e}) hmx_ran={} fb={}",
        st[7], st[8]
    );
    assert!(
        cos_cpu > 0.998 && err_cpu < 0.05 && cos_hvx > 0.998 && err_hvx < 0.05,
        "HMX B=128 prefill diverged: vs_cpu=({cos_cpu:.6},{err_cpu:.4e}) vs_hvx=({cos_hvx:.6},{err_hvx:.4e})"
    );
    assert_eq!(argmax_slice(&cpu.logits), argmax_slice(&hmx_logits));
    assert_eq!(hmx.last_top2().best_id, argmax_slice(&hmx_logits));

    let mut tok = argmax_slice(&cpu.logits);
    for step in 0..3 {
        cpu.forward_token(tok, true).unwrap();
        let got = hmx.forward_token_argmax(tok).unwrap();
        let dec_st = hmx.last_step_stats();
        assert_eq!(dec_st[7], 0, "decode step {step} must not use HMX");
        let got_logits = hmx.read_logits().unwrap().to_vec();
        let (d_cos, d_err) = cosine_and_max_err(&cpu.logits, &got_logits);
        assert!(
            d_cos > 0.998 && d_err < 0.05,
            "post-HMX decode step {step} diverged: cos={d_cos:.6} err={d_err:.4e}"
        );
        let exp = argmax_slice(&cpu.logits);
        let gap = (cpu.logits[exp as usize] - cpu.logits[got as usize]).abs();
        assert!(got == exp || gap < 2.0 * d_err);
        tok = exp;
    }
}

fn make_dory2_fitq_record(
    rows: usize,
    cols: usize,
    code_name: &str,
    rot_in: usize,
    rot_out: usize,
    rng: &mut u64,
) -> Vec<u8> {
    let s_row: Vec<f32> = if code_name == "plain8" {
        (0..rows)
            .map(|_| 0.0005 * (0.5 + 0.5 * ((splitmix64_next(rng) & 255) as f32 / 255.0)))
            .collect()
    } else {
        (0..rows)
            .map(|_| 0.008 * (0.5 + 0.5 * ((splitmix64_next(rng) & 255) as f32 / 255.0)))
            .collect()
    };
    let in_sw = (rot_in > 1).then(|| {
        (0..cols.div_ceil(32))
            .map(|_| splitmix64_next(rng) as u32)
            .collect::<Vec<u32>>()
    });
    let out_sw = (rot_out > 1).then(|| {
        (0..rows.div_ceil(32))
            .map(|_| splitmix64_next(rng) as u32)
            .collect::<Vec<u32>>()
    });
    let (code_id, unit, raw) = if code_name == "plain8" {
        let b: Vec<u8> = (0..rows * cols)
            .map(|_| (splitmix64_next(rng) & 255) as u8)
            .collect();
        (FITQ_PLAIN8_CODE_ID, 1.0f32, b)
    } else {
        let spec = fitq_code_by_name(code_name).unwrap();
        let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
        let b: Vec<u8> = (0..nw)
            .flat_map(|_| (splitmix64_next(rng) as u32).to_le_bytes())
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

fn build_tiny_fitq_pack() -> TempPack {
    build_tiny_fitq_pack_ex(false)
}

fn build_tiny_fitq_pack_ex(mixed: bool) -> TempPack {
    let cfg = tiny_hvx_config();
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let nh = cfg.num_attention_heads;
    let nk = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let hv = cfg.gdp_value_heads;
    let m = cfg.gdp_writes;
    let kern = cfg.conv_kernel;
    let vd = cfg.gdp_value_total();
    let conv_ch = cfg.conv_channels();
    let rank = cfg.adapter_rank;
    let cond_rows = cfg.cond_rows();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "aegon_dory2_fitq_tiny_{}_{seq}.aegon",
        std::process::id()
    ));
    let mut writer = AegonWriter::create(
        &path,
        ArchId::Dory2,
        &cfg.to_json_bytes(),
        &minimal_tokenizer_bytes(cfg.vocab_size),
    )
    .unwrap();
    let mut rng = 0xD027_F170_1234_5678u64;
    let code_specs: [(&str, usize, usize); 7] = [
        ("fq2p5", 64, 1),
        ("fq2p5", 64, 32),
        ("fq2p5", 256, 64),
        ("fq4", 64, 1),
        ("fq4", 64, 32),
        ("plain8", 1, 1),
        ("plain8", 64, 32),
    ];
    let mut add_fitq = |w: &mut AegonWriter, name: &str, r: usize, c: usize, idx: usize| {
        let (cn, ri, ro) = code_specs[idx % code_specs.len()];
        let rec = make_dory2_fitq_record(r, c, cn, ri, ro, &mut rng);
        w.add_tensor_with_flags(name, DType::Fitq, &[r as u64, c as u64], 0, &rec)
            .unwrap();
    };

    let emb = gen_vec("fitq.emb", cfg.vocab_size * hs, 0.5, 0.0);
    add_q4_matrix(&mut writer, "token_embd.weight", &emb, cfg.vocab_size, hs, true);
    let lm = gen_vec("fitq.lm", cfg.vocab_size * hs, lin_scale(hs, 0.6), 0.0);
    add_q4_matrix(&mut writer, "output.weight", &lm, cfg.vocab_size, hs, false);
    let norm_f = gen_vec("fitq.norm_f", hs, 0.05, 1.0);
    writer.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&norm_f)).unwrap();
    let entry_norm = gen_vec("fitq.entry_norm", hs, 0.05, 1.0);
    writer.add_tensor("loop.entry_norm.weight", DType::F32, &[hs as u64], &f32_slice_bytes(&entry_norm)).unwrap();
    let base_alpha: Vec<f32> = gen_vec("fitq.base_alpha", hs, 0.4, -0.3)
        .into_iter()
        .map(softplus_f32)
        .collect();
    writer.add_tensor("loop.base_alpha", DType::F32, &[hs as u64], &f32_slice_bytes(&base_alpha)).unwrap();
    for name in ["loop.entry_gamma", "loop.entry_beta", "loop.input_mix", "loop.exit_gate"] {
        let tbl = gen_vec(name, cond_rows * hs, 0.05, 0.0);
        writer.add_tensor(name, DType::F32, &[cond_rows as u64, hs as u64], &f32_slice_bytes(&tbl)).unwrap();
    }
    add_fitq(&mut writer, "loop.state_proj.weight", hs, hs, 0);
    let sp_b = gen_vec("fitq.sp_b", hs, 0.05, 0.0);
    writer.add_tensor("loop.state_proj.bias", DType::F32, &[hs as u64], &f32_slice_bytes(&sp_b)).unwrap();

    for l in 0..cfg.num_layers() {
        let ap = format!("blk.{l}");
        let norm = gen_vec(&format!("{ap}.norm"), hs, 0.05, 1.0);
        writer.add_tensor(&format!("{ap}.norm.weight"), DType::F32, &[hs as u64], &f32_slice_bytes(&norm)).unwrap();
        match cfg.region(l) {
            Dory2Region::Input => {}
            Dory2Region::Recurrent | Dory2Region::Output => {
                let rows = if cfg.region(l) == Dory2Region::Recurrent { cond_rows } else { cfg.max_loops };
                add_fitq(&mut writer, &format!("{ap}.loop_down.weight"), rank, hs, l * 6 + 4);
                add_fitq(&mut writer, &format!("{ap}.loop_up.weight"), hs, rank, l * 6 + 5);
                for head in ["loop_gamma", "loop_beta", "loop_gate"] {
                    let tbl = gen_vec(&format!("{ap}.{head}"), rows * hs, 0.05, 0.0);
                    writer.add_tensor(&format!("{ap}.{head}"), DType::F32, &[rows as u64, hs as u64], &f32_slice_bytes(&tbl)).unwrap();
                }
                let ag = gen_vec(&format!("{ap}.loop_ag"), rows * rank, 0.05, 0.1);
                writer.add_tensor(&format!("{ap}.loop_adapter_gate"), DType::F32, &[rows as u64, rank as u64], &f32_slice_bytes(&ag)).unwrap();
            }
        }
        match cfg.layer_kinds[l] {
            Dory2LayerKind::Gdp => {
                add_fitq(&mut writer, &format!("{ap}.gdp_in.weight"), cfg.gdp_in_rows(), hs, l * 6);
                add_fitq(&mut writer, &format!("{ap}.gdp_out.weight"), hs, vd, l * 6 + 1);
                let conv = gen_vec(&format!("{ap}.conv"), conv_ch * kern, 0.3, 0.0);
                writer.add_tensor(&format!("{ap}.gdp_conv.weight"), DType::F32, &[conv_ch as u64, kern as u64], &f32_slice_bytes(&conv)).unwrap();
                let a_log = gen_vec(&format!("{ap}.a_log"), hv, 0.5, -1.5);
                writer.add_tensor(&format!("{ap}.gdp_a_log"), DType::F32, &[hv as u64], &f32_slice_bytes(&a_log)).unwrap();
                let dt_bias = gen_vec(&format!("{ap}.dt_bias"), hv, 0.5, -0.5);
                writer.add_tensor(&format!("{ap}.gdp_dt_bias"), DType::F32, &[hv as u64], &f32_slice_bytes(&dt_bias)).unwrap();
                let gnorm = gen_vec(&format!("{ap}.gnorm"), vd, 0.05, 1.0);
                writer.add_tensor(&format!("{ap}.gdp_norm.weight"), DType::F32, &[vd as u64], &f32_slice_bytes(&gnorm)).unwrap();
            }
            Dory2LayerKind::Attention => {
                add_fitq(&mut writer, &format!("{ap}.attn_q.weight"), nh * hd, hs, l * 6);
                if mixed {
                    let kw = gen_vec(&format!("{ap}.k"), nk * hd * hs, 0.05, 0.0);
                    let vw = gen_vec(&format!("{ap}.v"), nk * hd * hs, 0.05, 0.0);
                    add_q4_matrix(&mut writer, &format!("{ap}.attn_k.weight"), &kw, nk * hd, hs, false);
                    add_q4_matrix(&mut writer, &format!("{ap}.attn_v.weight"), &vw, nk * hd, hs, false);
                } else {
                    add_fitq(&mut writer, &format!("{ap}.attn_k.weight"), nk * hd, hs, l * 6 + 1);
                    add_fitq(&mut writer, &format!("{ap}.attn_v.weight"), nk * hd, hs, l * 6 + 2);
                }
                add_fitq(&mut writer, &format!("{ap}.attn_output.weight"), hs, nh * hd, l * 6 + 3);
            }
            Dory2LayerKind::Mlp => {
                add_fitq(&mut writer, &format!("{ap}.ffn_up.weight"), inter, hs, l * 6);
                if mixed {
                    let dw = gen_vec(&format!("{ap}.down"), hs * inter, 0.05, 0.0);
                    add_q4_matrix(&mut writer, &format!("{ap}.ffn_down.weight"), &dw, hs, inter, false);
                } else {
                    add_fitq(&mut writer, &format!("{ap}.ffn_down.weight"), hs, inter, l * 6 + 1);
                }
            }
        }
        let _ = m;
    }

    writer.finish().unwrap();
    TempPack { path }
}

#[test]
fn dory2_dense_fitq_hvx_and_hmx_parity() {
    let pack = build_tiny_fitq_pack();
    let cpu_ws = WeightSource::open(&pack.path).unwrap();
    let cpu_model = Arc::new(Dory2CpuModel::load(cpu_ws).unwrap());
    let prompt: Vec<u32> = (0..32u32).map(|i| (i * 11 + 5) % 319).collect();

    let mut cpu = Dory2CpuSession::with_options(
        Arc::clone(&cpu_model),
        128,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    cpu.prefill_tokens(&prompt).unwrap();
    let cpu_top = argmax_slice(&cpu.logits);

    for (label, lib, bsz, expect_hmx) in [
        ("b1_hvx", host_emu_lib(), 1usize, false),
        ("b4_hvx", host_emu_lib(), 4usize, false),
        ("b32_hmx_8m", host_emu_hmx_lib(), 32usize, true),
        ("b32_hmx_4m", host_emu_hmx_4m_lib(), 32usize, true),
    ] {
        let hex_ws = WeightSource::open(&pack.path).unwrap();
        let backend: Arc<dyn Dory2DspBackend> = Arc::new(HostEmuBackend {
            lib: Arc::clone(lib),
        });
        let hex_model = Arc::new(
            Dory2HexagonModel::load_with_backend(hex_ws, 128, KvFormat::Q8G32, backend).unwrap(),
        );
        let mut sess = Dory2HexagonSession::with_options(
            Arc::clone(&hex_model),
            128,
            2,
            2,
            Dory2KvMode::PerLoop,
        )
        .unwrap();
        if bsz == 1 {
            for &t in &prompt {
                sess.forward_token(t, true).unwrap();
            }
        } else {
            for chunk in prompt.chunks(bsz) {
                sess.prefill_tokens(chunk).unwrap();
            }
        }
        let st = sess.last_step_stats();
        if expect_hmx {
            assert!(st[7] > 0, "{label}: expected HMX FITQ dispatches > 0, stats={st:?}");
            assert_eq!(st[8], 0, "{label}: unexpected HMX fallback, stats={st:?}");
        }
        let got = sess.read_logits().unwrap().to_vec();
        let (cos, max_err) = cosine_and_max_err(&cpu.logits, &got);
        let got_top = argmax_slice(&got);
        eprintln!(
            "DORY2 FITQ {label}: cos={cos:.6} max_err={max_err:.4e} top={got_top} cpu_top={cpu_top} hmx_ran={} fb={}",
            st[7], st[8]
        );
        assert!(
            cos > 0.9999,
            "{label}: cos={cos:.6} max_err={max_err:.4e} below 0.9999"
        );
        assert_eq!(got_top, cpu_top, "{label}: argmax mismatch");
    }

    let mixed_pack = build_tiny_fitq_pack_ex(true);
    let m_cpu_ws = WeightSource::open(&mixed_pack.path).unwrap();
    let m_cpu_model = Arc::new(Dory2CpuModel::load(m_cpu_ws).unwrap());
    let mut m_cpu = Dory2CpuSession::with_options(
        Arc::clone(&m_cpu_model),
        128,
        2,
        2,
        Dory2KvMode::PerLoop,
    )
    .unwrap();
    m_cpu.prefill_tokens(&prompt).unwrap();
    let m_cpu_top = argmax_slice(&m_cpu.logits);
    for (label, lib, bsz, expect_hmx) in [
        ("mixed_b1_hvx", host_emu_lib(), 1usize, false),
        ("mixed_b4_hvx", host_emu_lib(), 4usize, false),
        ("mixed_b32_hmx_8m", host_emu_hmx_lib(), 32usize, true),
    ] {
        let hex_ws = WeightSource::open(&mixed_pack.path).unwrap();
        let backend: Arc<dyn Dory2DspBackend> = Arc::new(HostEmuBackend {
            lib: Arc::clone(lib),
        });
        let hex_model = Arc::new(
            Dory2HexagonModel::load_with_backend(hex_ws, 128, KvFormat::Q8G32, backend).unwrap(),
        );
        let mut sess = Dory2HexagonSession::with_options(
            Arc::clone(&hex_model),
            128,
            2,
            2,
            Dory2KvMode::PerLoop,
        )
        .unwrap();
        if bsz == 1 {
            for &t in &prompt {
                sess.forward_token(t, true).unwrap();
            }
        } else {
            for chunk in prompt.chunks(bsz) {
                sess.prefill_tokens(chunk).unwrap();
            }
        }
        let st = sess.last_step_stats();
        if expect_hmx {
            assert!(st[7] > 0, "{label}: expected HMX dispatches > 0, stats={st:?}");
            assert_eq!(st[8], 0, "{label}: unexpected HMX fallback, stats={st:?}");
        }
        let got = sess.read_logits().unwrap().to_vec();
        let (cos, max_err) = cosine_and_max_err(&m_cpu.logits, &got);
        let got_top = argmax_slice(&got);
        assert!(
            cos > 0.9995,
            "{label}: cos={cos:.6} max_err={max_err:.4e} below 0.9995"
        );
        assert_eq!(got_top, m_cpu_top, "{label}: argmax mismatch");
    }
}

#[test]
fn dory2_dense_fitq_va_budget_and_cols_256_validation() {
    let fitq_pack = build_tiny_fitq_pack();
    let q4_pack = build_tiny_hvx_pack();
    let ws_fitq = WeightSource::open(&fitq_pack.path).unwrap();
    let ws_q4 = WeightSource::open(&q4_pack.path).unwrap();
    let cfg = ws_fitq.load_dory2_config().unwrap();

    validate_dory2_hexagon_weights(&cfg, &ws_fitq).unwrap();

    let mut bad_lm_seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let bad_lm_path = std::env::temp_dir().join(format!(
        "aegon_dory2_bad_fitq_lm_{}_{}.aegon",
        std::process::id(),
        bad_lm_seq
    ));
    {
        let mut wr = AegonWriter::create(
            &bad_lm_path,
            ArchId::Dory2,
            &cfg.to_json_bytes(),
            &minimal_tokenizer_bytes(cfg.vocab_size),
        )
        .unwrap();
        let spec = aegon_core::fitq::fitq_code_by_name("fq2").unwrap();
        let raw = vec![0x5Au8; (cfg.vocab_size / 16) * (cfg.hidden_size / 16) * spec.words_per_tile * 4];
        let s_row = vec![0.01f32; cfg.vocab_size];
        let (rec, _) = aegon_core::fitq::pack_fitq_matrix_record(
            cfg.vocab_size,
            cfg.hidden_size,
            &aegon_core::fitq::FitqMatrixPackInput {
                code_id: spec.id,
                rot_in: 1,
                rot_out: 1,
                unit: spec.default_unit,
                streams_or_u8: &raw,
                s_row: &s_row,
                out_signs_words: None,
                in_signs_words: None,
            },
        )
        .unwrap();
        wr.add_tensor(
            "output.weight",
            DType::Fitq,
            &[cfg.vocab_size as u64, cfg.hidden_size as u64],
            &rec,
        )
        .unwrap();
        wr.finish().unwrap();
    }
    let bad_lm_pack = TempPack { path: bad_lm_path };
    let bad_lm_ws = WeightSource::open(&bad_lm_pack.path).unwrap();
    let bad_lm_err = validate_dory2_hexagon_weights(&cfg, &bad_lm_ws)
        .expect_err("Dory2 Hexagon validator must reject FITQ output.weight");
    assert!(bad_lm_err.contains("output.weight"), "unexpected err: {bad_lm_err}");

    bad_lm_seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let bad_had_path = std::env::temp_dir().join(format!(
        "aegon_dory2_bad_fitq_had_{}_{}.aegon",
        std::process::id(),
        bad_lm_seq
    ));
    {
        let mut wr = AegonWriter::create(
            &bad_had_path,
            ArchId::Dory2,
            &cfg.to_json_bytes(),
            &minimal_tokenizer_bytes(cfg.vocab_size),
        )
        .unwrap();
        let spec = aegon_core::fitq::fitq_code_by_name("fq2").unwrap();
        let raw = vec![0x5Au8; (cfg.hidden_size / 16) * (cfg.adapter_rank / 16) * spec.words_per_tile * 4];
        let s_row = vec![0.01f32; cfg.hidden_size];
        let (rec, _) = aegon_core::fitq::pack_fitq_matrix_record(
            cfg.hidden_size,
            cfg.adapter_rank,
            &aegon_core::fitq::FitqMatrixPackInput {
                code_id: spec.id,
                rot_in: 1,
                rot_out: 1,
                unit: spec.default_unit,
                streams_or_u8: &raw,
                s_row: &s_row,
                out_signs_words: None,
                in_signs_words: None,
            },
        )
        .unwrap();
        wr.add_tensor_with_flags(
            "blk.1.loop_up.weight",
            DType::Fitq,
            &[cfg.hidden_size as u64, cfg.adapter_rank as u64],
            6,
            &rec,
        )
        .unwrap();
        wr.finish().unwrap();
    }
    let bad_had_pack = TempPack { path: bad_had_path };
    let bad_had_ws = WeightSource::open(&bad_had_pack.path).unwrap();
    let bad_had_err = validate_dory2_hexagon_weights(&cfg, &bad_had_ws)
        .expect_err("Dory2 Hexagon validator must reject FITQ with non-zero had_log2 at cols=256");
    assert!(bad_had_err.contains("had_log2"), "unexpected err: {bad_had_err}");

    let _mu = DORY2_MEM_OVERRIDE_MU.lock().unwrap_or_else(|e| e.into_inner());
    let planned_fitq = planned_dory2_hexagon_bytes_with_format(
        &ws_fitq,
        256,
        2,
        Dory2KvMode::PerLoop,
        KvFormat::Q8G32,
    )
    .unwrap();
    let planned_q4 = planned_dory2_hexagon_bytes_with_format(
        &ws_q4,
        256,
        2,
        Dory2KvMode::PerLoop,
        KvFormat::Q8G32,
    )
    .unwrap();
    assert_ne!(
        planned_fitq, planned_q4,
        "Dory2 FITQ budget must reflect FITQ sizes rather than Q4 sizes"
    );

    let max_ctx_fitq =
        dory2_max_hexagon_ctx(&ws_fitq, 2, Dory2KvMode::PerLoop, KvFormat::Q8G32).unwrap();
    assert!(max_ctx_fitq >= 256, "unexpected max_ctx_fitq={max_ctx_fitq}");

    let v75_win = hexagon_window_bytes_for_arch(false, Some(0x75));
    let legacy_win = hexagon_window_bytes_for_arch(false, Some(0x68));
    assert_eq!(v75_win, HEXAGON_DENSE_MAPPED_RPCMEM_BYTES);
    assert_eq!(legacy_win, HEXAGON_LEGACY_MAPPED_RPCMEM_BYTES);
    assert!(planned_fitq <= legacy_win);
    assert!(planned_fitq <= v75_win);
}

static DORY2_MEM_OVERRIDE_MU: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn dory2_planned_budget_drops_optional_lm_head_under_tight_ram() {
    let _mu = DORY2_MEM_OVERRIDE_MU.lock().unwrap_or_else(|e| e.into_inner());
    use aegon_core::mem_guard::{
        ScopedMemAvailableOverride, ScopedMemTotalOverride, mem_margin_bytes,
    };
    let pack = build_tiny_hvx_pack();
    let ws = WeightSource::open(&pack.path).unwrap();
    let lm_bytes = aegon_core::format::align_up(
        ws.q4_soa_size_bytes("output.weight").unwrap() as u64,
        4096,
    );
    assert!(lm_bytes > 0);

    let full_planned = {
        let _tot = ScopedMemTotalOverride::new(Some(12 * 1024 * 1024 * 1024));
        let _avail = ScopedMemAvailableOverride::new(Some(8 * 1024 * 1024 * 1024));
        planned_dory2_hexagon_bytes_with_format(
            &ws,
            64,
            2,
            Dory2KvMode::PerLoop,
            KvFormat::Q8G32,
        )
        .unwrap()
    };
    let mandatory = full_planned - lm_bytes;

    let tight_planned = {
        let _tot = ScopedMemTotalOverride::new(Some(5_493_860 * 1024));
        let margin = mem_margin_bytes();
        let tight_avail = margin + mandatory + (lm_bytes / 2);
        let _avail = ScopedMemAvailableOverride::new(Some(tight_avail));
        planned_dory2_hexagon_bytes_with_format(
            &ws,
            64,
            2,
            Dory2KvMode::PerLoop,
            KvFormat::Q8G32,
        )
        .unwrap()
    };
    assert_eq!(
        tight_planned, mandatory,
        "tight RAM must drop optional DSP lm_head from Dory2 planned bytes"
    );
    assert!(tight_planned < full_planned);
}
