//! Host-emulator determinism & cache-coherence stress tests for MiniCPM5-15B
//! GqaDense+MoE (mixed Q2_G64/Q3_G32 + Hadamard 64, two-pool T1, two-class T2
//! `MoeRamTier`, `DirectExpertFile` bounce I/O, L+1 async `PrefetchPool`, and
//! Method 16 multi-batch prefill at `B = 32` for `top_k = 16, 12, 10`).

use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use aegon_core::config::{MoeFfnConfig, Qwen35Config};
use aegon_core::format::{
    AegonWriter, ArchId, DATA_ALIGN, DType, ExpertDType, TENSOR_FLAG_EXPERT_ALIGN_4K, align_up,
    encode_expert_map_entry,
};
use aegon_core::moe_prefetch::{
    DirectIoMode, open_direct_expert_file_for_weights_with_mode,
};
use aegon_core::moe_ram_tier::{MoeRamTier, RamTierConfig};
use aegon_core::quant::{
    fwht_inplace, q4_g32_scales_offset, quantize_matrix_q2_g64, quantize_matrix_q3_g32,
    quantize_matrix_q4_g32,
};
use aegon_core::weights::WeightSource;

use crate::fastrpc::{RemoteArg, RemoteBuf};
use crate::qwen35_dsp::{Qwen35HexLayerOff, Qwen35HexStateLayout};
use crate::qwen35_moe_aegon::{
    analyze_qwen35_expert_size_classes, build_qwen35_moe_step_desc,
    build_qwen35_prefill_moe_desc, inspect_qwen35_moe_layer_experts,
};
use crate::qwen4_moe_dsp::{
    ExpertNames, ExpertSlotStorage, HexagonCacheEngine, PREFETCH_POOL_WORKERS,
    Q4_PREFILL_MISS_CHUNK, Qwen4ExpGroup, Qwen4LayerDesc, Qwen4MoeStepDesc, Qwen4PrefillDesc,
    Qwen4RouteOut, run_miss_jobs_dio, run_miss_jobs_opt_dio, run_miss_jobs_opt_in_scope_dio,
};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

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
        let u = ((self.next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

struct TempFile(PathBuf);
impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct Low32Buf {
    ptr: *mut u8,
    size: usize,
}

unsafe impl Send for Low32Buf {}
unsafe impl Sync for Low32Buf {}

impl Low32Buf {
    fn alloc_zeroed(bytes: usize) -> Self {
        const PROT_READ: c_int = 1;
        const PROT_WRITE: c_int = 2;
        const MAP_PRIVATE: c_int = 0x02;
        const MAP_ANONYMOUS: c_int = 0x20;
        const MAP_32BIT: c_int = 0x40;
        const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
        unsafe extern "C" {
            fn mmap(
                addr: *mut c_void,
                length: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: isize,
            ) -> *mut c_void;
        }
        let sz = align_up(bytes.max(4096) as u64, 4096) as usize;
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
        assert!(p != MAP_FAILED && !p.is_null(), "mmap(MAP_32BIT, {sz}) failed");
        let addr = p as usize;
        assert!(
            addr != 0 && addr + sz <= u32::MAX as usize,
            "MAP_32BIT pointer out of 32-bit range: 0x{addr:x}"
        );
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, sz) };
        Self {
            ptr: p as *mut u8,
            size: sz,
        }
    }

    #[inline]
    fn dsp_va(&self) -> u32 {
        self.ptr as usize as u32
    }

    #[inline]
    fn as_slice_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }
}

impl Drop for Low32Buf {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn munmap(addr: *mut c_void, length: usize) -> c_int;
        }
        unsafe {
            let _ = munmap(self.ptr.cast(), self.size);
        }
    }
}

type DspInvokeFn = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> c_int;

struct HostDspEmu {
    invoke_fn: DspInvokeFn,
    _lib: *mut c_void,
    _so_path: PathBuf,
    mu: std::sync::Mutex<()>,
}

unsafe impl Send for HostDspEmu {}
unsafe impl Sync for HostDspEmu {}

impl HostDspEmu {
    fn global() -> &'static Self {
        static EMU: OnceLock<HostDspEmu> = OnceLock::new();
        EMU.get_or_init(|| {
            const RTLD_NOW: c_int = 2;
            const RTLD_LOCAL: c_int = 0;
            unsafe extern "C" {
                fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
                fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
                fn dlerror() -> *const c_char;
            }
            let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let dsp_dir = manifest_dir
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("dsp/aegon_dsp");
            let src = dsp_dir.join("aegon_dsp_skel.c");
            let so_path = std::env::temp_dir().join(format!(
                "aegon_dsp_emu_det_{}_{}.so",
                std::process::id(),
                NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed)
            ));
            let status = Command::new("cc")
                .args([
                    "-O0",
                    "-shared",
                    "-fPIC",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wno-unused-function",
                    "-Wno-psabi",
                    "-I",
                ])
                .arg(&dsp_dir)
                .arg(&src)
                .arg("-o")
                .arg(&so_path)
                .args(["-lpthread", "-lm"])
                .status()
                .expect("failed to invoke host C compiler for aegon_dsp_skel.c");
            assert!(status.success(), "compiling aegon_dsp_skel.c shared lib failed");

            let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
            let lib = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            assert!(!lib.is_null(), "dlopen failed: {:?}", unsafe {
                std::ffi::CStr::from_ptr(dlerror())
            });
            let c_sym = CString::new("aegon_dsp_skel_handle_invoke").unwrap();
            let sym = unsafe { dlsym(lib, c_sym.as_ptr()) };
            assert!(!sym.is_null(), "dlsym(aegon_dsp_skel_handle_invoke) failed");
            let invoke_fn: DspInvokeFn = unsafe { std::mem::transmute(sym) };

            let emu = HostDspEmu {
                invoke_fn,
                _lib: lib,
                _so_path: so_path,
                mu: std::sync::Mutex::new(()),
            };
            // Initialize persistent 4-HVX pool + 8 MB VTCM (Method 2)
            let init_in: [u32; 3] = [4, 8 * 1024 * 1024, 0];
            let mut init_out: [u64; 4] = [0; 4];
            let mut args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: init_in.as_ptr() as *mut c_void,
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
            emu.invoke(2, 1, 1, &mut args).expect("DSP op_init failed");
            emu
        })
    }

    fn invoke(
        &self,
        method: u32,
        n_in: u32,
        n_out: u32,
        args: &mut [RemoteArg],
    ) -> Result<(), String> {
        let scalar = ((method & 0x1f) << 24) | ((n_in & 0xff) << 16) | ((n_out & 0xff) << 8);
        let rc = unsafe { (self.invoke_fn)(1, scalar, args.as_mut_ptr()) };
        if rc != 0 {
            Err(format!("aegon_dsp_skel_handle_invoke(method={method}) failed rc={rc}"))
        } else {
            Ok(())
        }
    }
}

fn minimal_tokenizer_bytes(vocab_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"AEGTOK1\0");
    out.extend_from_slice(&(vocab_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    for b in 0..256u32 {
        out.extend_from_slice(&b.min((vocab_size.saturating_sub(1)) as u32).to_le_bytes());
    }
    for id in 0..vocab_size {
        let s = format!("t{id}");
        let sb = s.as_bytes();
        out.extend_from_slice(&(sb.len() as u16).to_le_bytes());
        out.extend_from_slice(sb);
    }
    out.push(0u8);
    out
}

fn add_f32_vec(wr: &mut AegonWriter, name: &str, data: &[f32]) {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    wr.add_tensor(name, DType::F32, &[data.len() as u64], &bytes)
        .unwrap();
}

fn add_q4_matrix(wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, rng: &mut Rng) {
    let mut w = vec![0.0f32; rows * cols];
    let scale = 0.25 / (cols as f32).sqrt();
    for v in &mut w {
        *v = rng.f32(scale);
    }
    let q = quantize_matrix_q4_g32(&w, rows, cols);
    wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &q)
        .unwrap();
}

/// Build a compact 4 KiB-aligned synthetic MiniCPM5 mixed Q2_G64/Q3_G32 `.aegon` pack
/// with real `hs = 2048, exp_inter = 512, had_log2 = 6`, `n_moe_layers` MoE layers (`1..=n_moe_layers`),
/// and `num_experts` routed experts per layer (alternating Q2_G64 and Q3_G32).
fn build_synthetic_mixed_pack(
    n_moe_layers: usize,
    num_experts: usize,
    top_k: usize,
) -> (TempFile, Qwen35Config) {
    let hs = 2048usize;
    let exp_inter = 512usize;
    let shexp_inter = 512usize;
    let num_heads = 8usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let rotary_dim = 64usize;
    let vocab_size = 256usize;
    let num_layers = 1 + n_moe_layers;

    let cfg = Qwen35Config {
        vocab_size,
        hidden_size: hs,
        intermediate_size: 1024,
        num_hidden_layers: num_layers,
        full_attention_interval: 1,
        num_attention_heads: num_heads,
        num_key_value_heads: num_kv_heads,
        head_dim,
        rotary_dim,
        mrope_sections: [0, 0, 0],
        rope_theta: 5_000_000.0,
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
        attention_scale: 1.0 / (head_dim as f32).sqrt(),
        conv_mix: None,
        moe: Some(MoeFfnConfig {
            num_experts,
            top_k,
            expert_intermediate: exp_inter,
            shared_intermediate: shexp_inter,
            first_moe_layer: 1,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        }),
    };

    let cfg_json = format!(
        r#"{{
            "vocab_size": {vocab_size},
            "hidden_size": {hs},
            "intermediate_size": {},
            "num_hidden_layers": {num_layers},
            "full_attention_interval": 1,
            "num_attention_heads": {num_heads},
            "num_key_value_heads": {num_kv_heads},
            "head_dim": {head_dim},
            "rotary_dim": {rotary_dim},
            "rope_theta": 5000000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "eos_token_ids": [2],
            "qk_norm": false,
            "gated_attention": true,
            "moe": {{
                "num_experts": {num_experts},
                "top_k": {top_k},
                "expert_intermediate": {exp_inter},
                "shared_intermediate": {shexp_inter},
                "first_moe_layer": 1,
                "routed_scaling": 3.66,
                "norm_eps": 1e-20
            }}
        }}"#,
        cfg.intermediate_size,
    );

    let path = std::env::temp_dir().join(format!(
        "aegon_minicpm5_det_L{n_moe_layers}_E{num_experts}_K{top_k}_{}_{}.aegon",
        std::process::id(),
        NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let mut wr = AegonWriter::create(
        &path,
        ArchId::GqaDense,
        cfg_json.as_bytes(),
        &minimal_tokenizer_bytes(vocab_size),
    )
    .unwrap();
    let mut rng = Rng(0xDEADBEEF_1337_55AA);

    // Minimal embeddings / final norm / lm_head
    add_q4_matrix(&mut wr, "token_embd.weight", vocab_size, hs, &mut rng);
    add_f32_vec(&mut wr, "output_norm.weight", &vec![1.0f32; hs]);
    add_q4_matrix(&mut wr, "output.weight", vocab_size, hs, &mut rng);

    let q_rows = num_heads * head_dim * 2;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

    // Layer 0 dense
    add_f32_vec(&mut wr, "blk.0.attn_norm.weight", &vec![1.0f32; hs]);
    add_f32_vec(&mut wr, "blk.0.post_attention_norm.weight", &vec![1.0f32; hs]);
    add_q4_matrix(&mut wr, "blk.0.attn_q.weight", q_rows, hs, &mut rng);
    add_q4_matrix(&mut wr, "blk.0.attn_k.weight", kv_dim, hs, &mut rng);
    add_q4_matrix(&mut wr, "blk.0.attn_v.weight", kv_dim, hs, &mut rng);
    add_q4_matrix(&mut wr, "blk.0.attn_output.weight", hs, q_dim, &mut rng);
    add_q4_matrix(&mut wr, "blk.0.ffn_gate.weight", cfg.intermediate_size, hs, &mut rng);
    add_q4_matrix(&mut wr, "blk.0.ffn_up.weight", cfg.intermediate_size, hs, &mut rng);
    add_q4_matrix(&mut wr, "blk.0.ffn_down.weight", hs, cfg.intermediate_size, &mut rng);

    let had_log2 = 6u32;
    let q2_rec_bytes = ExpertDType::Q2G64.record_bytes(hs, exp_inter);
    let q3_rec_bytes = ExpertDType::Q3G32.record_bytes(hs, exp_inter);
    let q2_stride = align_up(q2_rec_bytes as u64, 4096) as usize;
    let q3_stride = align_up(q3_rec_bytes as u64, 4096) as usize;

    let mut tmp_gu = vec![0.0f32; exp_inter * hs];
    let mut tmp_dn = vec![0.0f32; hs * exp_inter];

    // Pre-quantize 8 distinct Q2_G64 and 8 distinct Q3_G32 base records (fast!), then stamp each
    // (layer, eid) with unique low-bit tweaks so every expert has globally unique bytes on disk.
    let mut make_base_rec = |is_q3: bool, r: &mut Rng| -> Vec<u8> {
        let dt = if is_q3 {
            ExpertDType::Q3G32
        } else {
            ExpertDType::Q2G64
        };
        let gu_scale = 0.25 / (hs as f32).sqrt();
        let dn_scale = 0.25 / (exp_inter as f32).sqrt();
        let mut rec = Vec::with_capacity(dt.record_bytes(hs, exp_inter));
        for _mat in 0..2 {
            for v in &mut tmp_gu {
                *v = r.f32(gu_scale);
            }
            for row in 0..exp_inter {
                fwht_inplace(&mut tmp_gu[row * hs..(row + 1) * hs], had_log2);
            }
            let q = if is_q3 {
                quantize_matrix_q3_g32(&tmp_gu, exp_inter, hs)
            } else {
                quantize_matrix_q2_g64(&tmp_gu, exp_inter, hs)
            };
            rec.extend_from_slice(&q);
        }
        for v in &mut tmp_dn {
            *v = r.f32(dn_scale);
        }
        for row in 0..hs {
            fwht_inplace(&mut tmp_dn[row * exp_inter..(row + 1) * exp_inter], had_log2);
        }
        let qd = if is_q3 {
            quantize_matrix_q3_g32(&tmp_dn, hs, exp_inter)
        } else {
            quantize_matrix_q2_g64(&tmp_dn, hs, exp_inter)
        };
        rec.extend_from_slice(&qd);
        assert_eq!(rec.len(), dt.record_bytes(hs, exp_inter));
        rec
    };
    let q2_pool: Vec<Vec<u8>> = (0..8).map(|_| make_base_rec(false, &mut rng)).collect();
    let q3_pool: Vec<Vec<u8>> = (0..8).map(|_| make_base_rec(true, &mut rng)).collect();

    for l in 1..num_layers {
        let p = format!("blk.{l}");
        add_f32_vec(&mut wr, &format!("{p}.attn_norm.weight"), &vec![1.0f32; hs]);
        add_f32_vec(
            &mut wr,
            &format!("{p}.post_attention_norm.weight"),
            &vec![1.0f32; hs],
        );
        add_q4_matrix(&mut wr, &format!("{p}.attn_q.weight"), q_rows, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.attn_output.weight"), hs, q_dim, &mut rng);

        let mut router = vec![0.0f32; num_experts * hs];
        for v in &mut router {
            *v = rng.f32(0.08);
        }
        add_f32_vec(&mut wr, &format!("{p}.ffn_gate_inp.weight"), &router);
        let mut bias = vec![0.0f32; num_experts];
        for v in &mut bias {
            *v = rng.f32(0.05);
        }
        add_f32_vec(&mut wr, &format!("{p}.exp_probs_b.bias"), &bias);
        add_q4_matrix(&mut wr, &format!("{p}.ffn_gate_shexp.weight"), shexp_inter, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.ffn_up_shexp.weight"), shexp_inter, hs, &mut rng);
        add_q4_matrix(&mut wr, &format!("{p}.ffn_down_shexp.weight"), hs, shexp_inter, &mut rng);

        let mut q2_buf = Vec::new();
        let mut q3_buf = Vec::new();
        let mut map_entries = Vec::with_capacity(num_experts * 2);
        let mut q2_cnt = 0usize;
        let mut q3_cnt = 0usize;

        for eid in 0..num_experts {
            let is_q3 = (eid + l) % 2 == 1;
            let dt = if is_q3 {
                ExpertDType::Q3G32
            } else {
                ExpertDType::Q2G64
            };
            let mut rec = if is_q3 {
                q3_pool[(eid + l) % q3_pool.len()].clone()
            } else {
                q2_pool[(eid + l) % q2_pool.len()].clone()
            };
            // Stamp unique (layer, eid) fingerprint into first 4 packed quant bytes (always valid 2-bit codes)
            let tag = (((l as u32) << 16) ^ (eid as u32) ^ 0xA55A_3C3C).to_le_bytes();
            for i in 0..4 {
                rec[i] ^= tag[i];
            }

            if is_q3 {
                let start = q3_buf.len();
                q3_buf.resize(start + q3_stride, 0);
                q3_buf[start..start + rec.len()].copy_from_slice(&rec);
                map_entries.extend_from_slice(
                    &encode_expert_map_entry(dt, q3_cnt).unwrap().to_le_bytes(),
                );
                q3_cnt += 1;
            } else {
                let start = q2_buf.len();
                q2_buf.resize(start + q2_stride, 0);
                q2_buf[start..start + rec.len()].copy_from_slice(&rec);
                map_entries.extend_from_slice(
                    &encode_expert_map_entry(dt, q2_cnt).unwrap().to_le_bytes(),
                );
                q2_cnt += 1;
            }
        }

        let exp_flags = TENSOR_FLAG_EXPERT_ALIGN_4K | had_log2;
        wr.add_tensor_with_flags(
            &ExpertDType::Q2G64.tensor_name(l),
            DType::Q2G64,
            &[q2_cnt as u64, q2_stride as u64],
            exp_flags,
            &q2_buf,
        )
        .unwrap();
        wr.add_tensor_with_flags(
            &ExpertDType::Q3G32.tensor_name(l),
            DType::Q3G32,
            &[q3_cnt as u64, q3_stride as u64],
            exp_flags,
            &q3_buf,
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.exps_map"),
            DType::U16,
            &[num_experts as u64],
            &map_entries,
        )
        .unwrap();
    }

    wr.finish().unwrap();
    (TempFile(path), cfg)
}

struct TwoPoolHarness {
    _bufs: Vec<Low32Buf>,
    storage: Vec<ExpertSlotStorage>,
    engine: HexagonCacheEngine,
    slot_by_ptr: HashMap<usize, usize>,
    slot_by_va: HashMap<u32, usize>,
    ram_tier: Arc<MoeRamTier>,
    direct_file: aegon_core::moe_prefetch::DirectExpertFile,
}

impl TwoPoolHarness {
    fn new(
        weights: &WeightSource,
        cfg: &Qwen35Config,
        expert_names: &[ExpertNames],
        caps: [usize; 2],
        t2_max_bytes: u64,
        t2_chunk_bytes: usize,
    ) -> Self {
        let moe = cfg.moe.as_ref().unwrap();
        let (info, dtypes, key_classes) =
            analyze_qwen35_expert_size_classes(cfg, moe, expert_names).expect("two-pool expected");
        let df = open_direct_expert_file_for_weights_with_mode(weights, DirectIoMode::Auto)
            .unwrap()
            .expect("direct file expected");
        // Exercise exact S24 Ultra EFAULT -> permanent aligned bounce buffer path!
        df.set_simulate_direct_errno(14);

        let mut bufs = Vec::new();
        let mut storage = Vec::with_capacity(caps[0] + caps[1]);
        let mut slot_by_ptr = HashMap::new();
        let mut slot_by_va = HashMap::new();
        for c in 0..2 {
            let stride = info.slot_strides[c];
            let slab = Low32Buf::alloc_zeroed(caps[c] * stride);
            let base_ptr = slab.ptr;
            let base_va = slab.dsp_va();
            for i in 0..caps[c] {
                let off = i * stride;
                let ptr = unsafe { base_ptr.add(off) };
                let va = base_va + off as u32;
                let global_slot = storage.len();
                slot_by_ptr.insert(ptr as usize, global_slot);
                slot_by_va.insert(va, global_slot);
                storage.push(ExpertSlotStorage {
                    slab_idx: c,
                    offset: off,
                    stride,
                    ptr,
                    dsp_va: va,
                });
            }
            bufs.push(slab);
        }

        let t2_s0 = dtypes[0]
            .record_bytes(cfg.hidden_size, moe.expert_intermediate)
            .next_multiple_of(4096)
            .min(info.slot_strides[0]);
        let t2_s1 = dtypes[1]
            .record_bytes(cfg.hidden_size, moe.expert_intermediate)
            .next_multiple_of(4096)
            .min(info.slot_strides[1]);
        let mut t2_cfg = RamTierConfig::new_two_class(
            cfg.num_hidden_layers,
            moe.num_experts,
            t2_s0,
            t2_s1,
            t2_max_bytes,
        );
        t2_cfg.chunk_bytes = t2_chunk_bytes;
        t2_cfg.reserve_bytes = 0;
        t2_cfg.register_global = false;
        let ram_tier = MoeRamTier::with_mem_reader(t2_cfg, Arc::new(|| None));

        let mut layer_payload_bytes = vec![0usize; cfg.num_hidden_layers];
        for (rel, en) in expert_names.iter().enumerate() {
            layer_payload_bytes[moe.first_moe_layer + rel] = en.max_payload_bytes();
        }

        let mut engine = HexagonCacheEngine::new_two_pool(
            cfg.num_hidden_layers,
            moe.num_experts,
            moe.top_k,
            caps,
            key_classes,
            info.slot_strides[1],
            PREFETCH_POOL_WORKERS,
            Some(df.clone()),
            Some(Arc::clone(&ram_tier)),
            layer_payload_bytes,
        );
        engine.set_mixed_expert_payloads_offset(
            cfg.hidden_size,
            moe.expert_intermediate,
            moe.first_moe_layer,
            cfg.num_hidden_layers,
            expert_names,
        );

        Self {
            _bufs: bufs,
            storage,
            engine,
            slot_by_ptr,
            slot_by_va,
            ram_tier,
            direct_file: df,
        }
    }
}

/// Shadow-DSP-cache stress test covering Suspects 1, 2, 3, and 4:
/// - `hint_next_layer_experts` runs BEFORE the current layer's chunks finish
/// - Tiny two-pool T1 (`[48, 48]`) + tiny two-class T2 `MoeRamTier` (demotes, promotes, swaps, evicts)
/// - Real 4 KiB-aligned `.aegon` file + `DirectExpertFile` with `EFAULT` bounce buffer
/// - Randomized prefetch timing delays + overlapped `run_miss_jobs_opt_in_scope_dio`
/// - Tracks a shadow DSP view of every T1 slot (updated ONLY when `miss_ptrs` syncs that slot)
///   and asserts 100% byte-exact expert weights + zeroed 128B HVX tails + exact `(tok, tok_k)`
///   mapping BEFORE and AFTER every chunk across multi-batch prefill, verify, and decode.
#[test]
fn two_pool_ram_tier_prefetch_shadow_coherence_stress() {
    let n_moe = 3usize;
    let num_experts = 64usize;
    let top_k = 16usize;
    let (tmp_pack, cfg) = build_synthetic_mixed_pack(n_moe, num_experts, top_k);
    let weights = WeightSource::open(&tmp_pack.0).unwrap();
    let moe = cfg.moe.as_ref().unwrap();
    let expert_names: Vec<ExpertNames> = (moe.first_moe_layer..cfg.num_hidden_layers)
        .map(|l| inspect_qwen35_moe_layer_experts(&weights, &cfg, moe, l).unwrap())
        .collect();

    // Tiny two-pool T1: 48 Q2 slots + 48 Q3 slots across 3 layers * 32 experts/class = 96/class
    // -> guarantees heavy T1 evictions every single batch!
    // Tiny T2: 32 MiB max / 16 MiB chunks -> holds ~11-18 experts/chunk -> guarantees T2 demotes,
    // promotes, swaps, AND T2 evictions!
    let mut h = TwoPoolHarness::new(
        &weights,
        &cfg,
        &expert_names,
        [48, 48],
        32 * 1024 * 1024,
        16 * 1024 * 1024,
    );
    let mut shadow_dsp: Vec<Vec<u8>> = h
        .storage
        .iter()
        .map(|st| vec![0xA5u8; st.stride])
        .collect();

    let mut rng = Rng(0xC0FFEE_1234_9876);
    let max_slot_stride = h.storage.iter().map(|s| s.stride).max().unwrap();

    for step in 0..18usize {
        let batch = match step % 6 {
            0..=2 => 32usize, // multi-batch prefill B=32
            3 => 4usize,      // verify B=4
            _ => 1usize,      // decode B=1 after prefill
        };
        for rel in 0..n_moe {
            let l = moe.first_moe_layer + rel;
            let en = &expert_names[rel];
            let mut routes = vec![Qwen4RouteOut::default(); batch];
            for t in 0..batch {
                // Pick `top_k` distinct experts (with occasional duplicate on decode step to test dedup)
                let mut picked = Vec::with_capacity(top_k);
                while picked.len() < top_k {
                    let e = rng.next_u32() % (num_experts as u32);
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                for k in 0..top_k {
                    routes[t].top_idx[k] = picked[k];
                    routes[t].top_w[k] = 0.05 + (k as f32) * 0.01;
                }
            }

            if batch == 1 {
                let plan = h
                    .engine
                    .plan_decode_layer(
                        &h.storage,
                        &weights,
                        l,
                        en,
                        &routes[0].top_idx[..top_k],
                        &routes[0].top_w[..top_k],
                    )
                    .unwrap();

                // Hint L+1 BEFORE executing current layer (exact production order!)
                if rel + 1 < n_moe {
                    let hints: Vec<u32> = (0..12).map(|_| rng.next_u32() % (num_experts as u32)).collect();
                    let _ = h.engine.hint_next_layer_experts(
                        &h.storage,
                        &weights,
                        l + 1,
                        &expert_names[rel + 1],
                        &hints,
                    );
                }

                // Execute demand misses
                run_miss_jobs_dio(&plan.miss_jobs, en, max_slot_stride, h.engine.direct_pool())
                    .unwrap();

                // Simulate FastRPC/StepLink cache sync for miss_ptrs ONLY
                for (&ptr, &sync_len) in plan.miss_ptrs.iter().zip(&plan.miss_sync_lens) {
                    let slot = *h.slot_by_ptr.get(&ptr).expect("unknown miss ptr");
                    let cpu = unsafe {
                        std::slice::from_raw_parts(h.storage[slot].ptr, h.storage[slot].stride)
                    };
                    shadow_dsp[slot][..sync_len].copy_from_slice(&cpu[..sync_len]);
                }

                // Random delay to let L+1 prefetches race against decode execution
                let delay_us = (rng.next_u32() % 250) as u64;
                std::thread::sleep(Duration::from_micros(delay_us));

                // Verify EVERY hit and miss_exec slot against ground truth AND shadow DSP cache!
                let mut seen_k = [false; 16];
                for &(va, w, sk) in plan.hits.iter().chain(plan.miss_exec.iter()) {
                    let k = sk as usize;
                    assert!(!seen_k[k], "duplicate slot_k {k} in decode");
                    seen_k[k] = true;
                    let eid = routes[0].top_idx[k];
                    assert_eq!(w.to_bits(), routes[0].top_w[k].to_bits());
                    let slot = *h.slot_by_va.get(&va).expect("unknown decode dsp_va");
                    let truth = weights.expert_bytes(l, eid as usize).unwrap();
                    let tail_end = (truth.len() + 128).min(h.storage[slot].stride);
                    let cpu = unsafe {
                        std::slice::from_raw_parts(h.storage[slot].ptr, h.storage[slot].stride)
                    };
                    assert_eq!(
                        &cpu[..truth.len()],
                        truth,
                        "CPU slot corrupted for decode step={step} l={l} eid={eid} slot={slot}"
                    );
                    assert!(
                        cpu[truth.len()..tail_end].iter().all(|&b| b == 0),
                        "HVX tail not zeroed for decode step={step} l={l} eid={eid}"
                    );
                    assert_eq!(
                        &shadow_dsp[slot][..tail_end],
                        &cpu[..tail_end],
                        "DSP cache stale (missing needs_dsp_sync!) for decode step={step} l={l} eid={eid} slot={slot}"
                    );
                }
                assert!(seen_k[..top_k].iter().all(|&x| x));
            } else {
                let plan = h
                    .engine
                    .plan_grouped_batch(&h.storage, &weights, l, en, &routes, top_k)
                    .unwrap();

                // Hint L+1 BEFORE executing current layer's chunks (exact qwen35_dsp.rs order!)
                if rel + 1 < n_moe {
                    let hints: Vec<u32> = (0..24).map(|_| rng.next_u32() % (num_experts as u32)).collect();
                    let _ = h.engine.hint_next_layer_experts(
                        &h.storage,
                        &weights,
                        l + 1,
                        &expert_names[rel + 1],
                        &hints,
                    );
                }

                let mut seen_pairs = vec![vec![false; top_k]; batch];
                let verify_groups = |groups: &[Qwen4ExpGroup],
                                     shadow: &[Vec<u8>],
                                     seen: &mut [Vec<bool>],
                                     phase: &str| {
                    for grp in groups {
                        let n = (grp.n_toks & 0x3FFF_FFFF) as usize;
                        let dt_id = (grp.n_toks >> 30) as u8;
                        assert!(n > 0 && n <= batch);
                        let slot = *h.slot_by_va.get(&grp.exp_dsp_va).expect("unknown group va");
                        let tok0 = grp.tok_idx[0] as usize;
                        let k0 = grp.tok_k[0] as usize;
                        let eid = routes[tok0].top_idx[k0];
                        let exp_dt = weights.expert_dtype(l, eid as usize).unwrap();
                        assert_eq!(dt_id, exp_dt.fmt_id(), "wrong dtype tag in {phase}");

                        let truth = weights.expert_bytes(l, eid as usize).unwrap();
                        let tail_end = (truth.len() + 128).min(h.storage[slot].stride);
                        let cpu = unsafe {
                            std::slice::from_raw_parts(h.storage[slot].ptr, h.storage[slot].stride)
                        };
                        assert_eq!(
                            &cpu[..truth.len()],
                            truth,
                            "CPU slot clobbered ({phase}) step={step} l={l} eid={eid} slot={slot}"
                        );
                        assert!(
                            cpu[truth.len()..tail_end].iter().all(|&b| b == 0),
                            "HVX tail not zeroed ({phase}) step={step} l={l} eid={eid}"
                        );
                        assert_eq!(
                            &shadow[slot][..tail_end],
                            &cpu[..tail_end],
                            "DSP cache stale ({phase}: missing needs_dsp_sync!) step={step} l={l} eid={eid} slot={slot}"
                        );

                        for i in 0..n {
                            let tok = grp.tok_idx[i] as usize;
                            let tk = grp.tok_k[i] as usize;
                            assert_eq!(routes[tok].top_idx[tk], eid);
                            assert_eq!(grp.tok_w[i].to_bits(), routes[tok].top_w[tk].to_bits());
                            assert!(!seen[tok][tk], "duplicate (tok={tok}, k={tk}) in {phase}");
                            seen[tok][tk] = true;
                        }
                    }
                };

                let n_miss = plan.miss_groups.len();
                let mut miss_ranges = Vec::new();
                let mut ms = 0usize;
                while ms < n_miss {
                    let me = (ms + Q4_PREFILL_MISS_CHUNK).min(n_miss);
                    miss_ranges.push(ms..me);
                    ms = me;
                }

                let dio_pool = h.engine.direct_pool();
                if miss_ranges.is_empty() {
                    verify_groups(&plan.hit_groups, &shadow_dsp, &mut seen_pairs, "all-hit");
                } else {
                    if !plan.hit_groups.is_empty() {
                        let d_us = (rng.next_u32() % 200) as u64;
                        std::thread::scope(|s| {
                            let hit_chk = s.spawn(|| {
                                std::thread::sleep(Duration::from_micros(d_us));
                            });
                            run_miss_jobs_opt_in_scope_dio(
                                s,
                                &plan.miss_jobs[miss_ranges[0].clone()],
                                en,
                                max_slot_stride,
                                dio_pool,
                            )
                            .unwrap();
                            hit_chk.join().unwrap();
                        });
                        verify_groups(&plan.hit_groups, &shadow_dsp, &mut seen_pairs, "hit-chunk");
                    } else {
                        run_miss_jobs_opt_dio(
                            &plan.miss_jobs[miss_ranges[0].clone()],
                            en,
                            max_slot_stride,
                            dio_pool,
                        )
                        .unwrap();
                    }

                    for ci in 0..miss_ranges.len() {
                        let r_cur = miss_ranges[ci].clone();
                        // Sync current chunk's miss_ptrs into Shadow DSP Cache
                        for (&ptr, &sync_len) in plan.miss_ptrs[r_cur.clone()]
                            .iter()
                            .zip(&plan.miss_sync_lens[r_cur.clone()])
                        {
                            let slot = *h.slot_by_ptr.get(&ptr).expect("unknown miss ptr");
                            let cpu = unsafe {
                                std::slice::from_raw_parts(
                                    h.storage[slot].ptr,
                                    h.storage[slot].stride,
                                )
                            };
                            shadow_dsp[slot][..sync_len].copy_from_slice(&cpu[..sync_len]);
                        }
                        if ci + 1 < miss_ranges.len() {
                            let r_next = miss_ranges[ci + 1].clone();
                            let d_us = (rng.next_u32() % 200) as u64;
                            std::thread::scope(|s| {
                                let dsp_sim = s.spawn(|| {
                                    std::thread::sleep(Duration::from_micros(d_us));
                                });
                                run_miss_jobs_opt_in_scope_dio(
                                    s,
                                    &plan.miss_jobs[r_next],
                                    en,
                                    max_slot_stride,
                                    dio_pool,
                                )
                                .unwrap();
                                dsp_sim.join().unwrap();
                            });
                        }
                        verify_groups(
                            &plan.miss_groups[r_cur],
                            &shadow_dsp,
                            &mut seen_pairs,
                            "miss-chunk",
                        );
                    }
                }
                for t in 0..batch {
                    for k in 0..top_k {
                        assert!(
                            seen_pairs[t][k],
                            "missing (tok={t}, k={k}) at step={step} l={l}"
                        );
                    }
                }
            }
        }
    }

    h.engine.cancel_all_inflight();
    let t2s = h.ram_tier.stats();
    let dios = h.direct_file.stats();
    eprintln!(
        "[shadow-coherence] PASS: bounce_reads={} t2_hits={} t2_demotions={} t2_evictions={}",
        dios.bounce_reads, t2s.hits, t2s.demotions, t2s.evictions
    );
    assert!(dios.bounce_reads > 0, "expected O_DIRECT bounce reads");
    assert!(t2s.hits > 0 && t2s.demotions > 0 && t2s.evictions > 0, "expected active T2 churn");
}

fn build_moe_slab_and_descs(
    weights: &WeightSource,
    cfg: &Qwen35Config,
    kv_cap: usize,
) -> (Low32Buf, Vec<Qwen4LayerDesc>, Qwen35HexStateLayout) {
    let moe = cfg.moe.as_ref().unwrap();
    let hs = cfg.hidden_size;
    let q_rows = cfg.attn_q_rows();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let state_layout = Qwen35HexStateLayout::from_config(cfg, kv_cap);

    let push_f32 = |buf: &mut Vec<u8>, name: &str| -> u32 {
        let v = weights.read_f32_vec(name).unwrap();
        let off = align_up(buf.len() as u64, DATA_ALIGN) as usize;
        buf.resize(off + v.len() * 4, 0);
        for (i, &x) in v.iter().enumerate() {
            buf[off + i * 4..off + i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        off as u32
    };
    let push_q4 = |buf: &mut Vec<u8>, name: &str, rows: usize, cols: usize| -> (u32, u32) {
        let sz = weights.q4_soa_size_bytes(name).unwrap();
        let off = align_up(buf.len() as u64, DATA_ALIGN) as usize;
        buf.resize(off + sz, 0);
        weights
            .write_matrix_as_q4_soa(name, &mut buf[off..off + sz])
            .unwrap();
        let sc_off = off + q4_g32_scales_offset(rows, cols);
        (off as u32, sc_off as u32)
    };

    let layer_flags = (1u32 << 0) | (1u32 << 1) | (1u32 << 2) | (1u32 << 4) | (1u32 << 5);
    let mut slab_vec = Vec::new();
    let mut descs = Vec::new();
    for l in moe.first_moe_layer..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        let (kl, vl) = match state_layout.layers[l] {
            Qwen35HexLayerOff::FullAttn { k_off, v_off } => (k_off as u32, v_off as u32),
            _ => panic!("expected FullAttn"),
        };
        let mut d = Qwen4LayerDesc {
            is_full_attn: 1,
            hidden_size: hs as u32,
            hc_count: 1,
            num_heads: cfg.num_attention_heads as u32,
            num_kv_heads: cfg.num_key_value_heads as u32,
            head_dim: cfg.head_dim as u32,
            rotary_dim: cfg.rotary_dim as u32,
            num_experts: moe.num_experts as u32,
            top_k: moe.top_k as u32,
            shexp_inter: moe.shared_intermediate as u32,
            kv_capacity: kv_cap as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            kv_k_off: kl,
            kv_v_off: vl,
            layer_flags,
            attention_scale: cfg.attention_scale,
            routed_scaling: moe.routed_scaling,
            router_norm_eps: moe.norm_eps,
            layer_idx: l as u32,
            ..Default::default()
        };
        d.hc_attn_norm_off = push_f32(&mut slab_vec, &format!("{p}.attn_norm.weight"));
        d.hc_ffn_norm_off = push_f32(&mut slab_vec, &format!("{p}.post_attention_norm.weight"));
        (d.q_qs_off, d.q_sc_off) = push_q4(&mut slab_vec, &format!("{p}.attn_q.weight"), q_rows, hs);
        (d.k_qs_off, d.k_sc_off) = push_q4(&mut slab_vec, &format!("{p}.attn_k.weight"), kv_dim, hs);
        (d.v_qs_off, d.v_sc_off) = push_q4(&mut slab_vec, &format!("{p}.attn_v.weight"), kv_dim, hs);
        (d.o_qs_off, d.o_sc_off) =
            push_q4(&mut slab_vec, &format!("{p}.attn_output.weight"), hs, q_dim);
        d.router_f32_off = push_f32(&mut slab_vec, &format!("{p}.ffn_gate_inp.weight"));
        d.router_bias_f32_off = push_f32(&mut slab_vec, &format!("{p}.exp_probs_b.bias"));
        (d.shexp_gate_qs_off, d.shexp_gate_sc_off) = push_q4(
            &mut slab_vec,
            &format!("{p}.ffn_gate_shexp.weight"),
            moe.shared_intermediate,
            hs,
        );
        (d.shexp_up_qs_off, d.shexp_up_sc_off) = push_q4(
            &mut slab_vec,
            &format!("{p}.ffn_up_shexp.weight"),
            moe.shared_intermediate,
            hs,
        );
        (d.shexp_down_qs_off, d.shexp_down_sc_off) = push_q4(
            &mut slab_vec,
            &format!("{p}.ffn_down_shexp.weight"),
            hs,
            moe.shared_intermediate,
        );
        descs.push(d);
    }

    let mut slab = Low32Buf::alloc_zeroed(slab_vec.len());
    slab.as_slice_mut()[..slab_vec.len()].copy_from_slice(&slab_vec);
    let slab_va = slab.dsp_va();
    for d in &mut descs {
        d.slab_dsp_va = slab_va;
    }
    (slab, descs, state_layout)
}

fn fill_rope_aux(cfg: &Qwen35Config, pos: usize, out_128: &mut [f32]) {
    out_128[..128].fill(0.0);
    let half = cfg.rotary_dim / 2;
    for i in 0..half {
        let inv_f = 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / cfg.rotary_dim as f32);
        let ang = (pos as f32) * inv_f;
        out_128[i] = ang.cos();
        out_128[64 + i] = ang.sin();
    }
}

fn invoke_m16_moe_emu(
    emu: &HostDspEmu,
    desc: &Qwen4PrefillDesc,
    groups: &[Qwen4ExpGroup],
    h_out: Option<&mut [f32]>,
    next_routes: Option<&mut [Qwen4RouteOut]>,
) -> Result<(), String> {
    let mut dummy_grp = Qwen4ExpGroup::default();
    let mut dummy_h = [0.0f32; 1];
    let mut stats = [0u64; 4];
    let mut args = vec![
        RemoteArg {
            buf: RemoteBuf {
                pv: (desc as *const Qwen4PrefillDesc) as *mut c_void,
                n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
            },
        },
        if groups.is_empty() {
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut dummy_grp as *mut Qwen4ExpGroup).cast(),
                    n_len: std::mem::size_of::<Qwen4ExpGroup>(),
                },
            }
        } else {
            RemoteArg {
                buf: RemoteBuf {
                    pv: groups.as_ptr() as *mut c_void,
                    n_len: std::mem::size_of_val(groups),
                },
            }
        },
    ];
    if let Some(ro) = next_routes {
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: ro.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(ro),
            },
        });
    } else if let Some(ho) = h_out {
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: ho.as_mut_ptr().cast(),
                n_len: ho.len() * 4,
            },
        });
    } else {
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: dummy_h.as_mut_ptr().cast(),
                n_len: 4,
            },
        });
    }
    args.push(RemoteArg {
        buf: RemoteBuf {
            pv: stats.as_mut_ptr().cast(),
            n_len: std::mem::size_of_val(&stats),
        },
    });
    emu.invoke(16, 2, 2, &mut args)
}

#[allow(clippy::too_many_arguments)]
fn run_prefill_emu_pass(
    emu: &HostDspEmu,
    weights: &WeightSource,
    cfg: &Qwen35Config,
    expert_names: &[ExpertNames],
    layer_descs: &[Qwen4LayerDesc],
    state_layout: &Qwen35HexStateLayout,
    embds: &[f32],
    batch_size: usize,
    n_batches: usize,
    t1_caps: [usize; 2],
    hint_seed: u64,
) -> Vec<f32> {
    let moe = cfg.moe.as_ref().unwrap();
    let hs = cfg.hidden_size;
    let top_k = moe.top_k;
    let n_moe = layer_descs.len();

    let state = Low32Buf::alloc_zeroed(state_layout.total_bytes);
    let mut h = TwoPoolHarness::new(
        weights,
        cfg,
        expert_names,
        t1_caps,
        32 * 1024 * 1024,
        16 * 1024 * 1024,
    );
    let slot_stride = h.storage.iter().map(|s| s.stride).max().unwrap();
    let mut rng = Rng(hint_seed);

    let total_tokens = batch_size * n_batches;
    let mut out_all = vec![0.0f32; total_tokens * hs];
    let mut aux_batch = vec![0.0f32; batch_size * 128];
    let mut h_buf = vec![0.0f32; batch_size * hs];
    let mut routes = vec![Qwen4RouteOut::default(); batch_size];
    let mut trunk_stats = [0u64; 4];

    for bi in 0..n_batches {
        let pos0 = bi * batch_size;
        h_buf.copy_from_slice(&embds[pos0 * hs..(pos0 + batch_size) * hs]);
        for t in 0..batch_size {
            fill_rope_aux(cfg, pos0 + t, &mut aux_batch[t * 128..(t + 1) * 128]);
        }

        let mut trunk_already_run = false;
        for rel in 0..n_moe {
            let l = moe.first_moe_layer + rel;
            if !trunk_already_run {
                let mut ldesc = layer_descs[rel];
                ldesc.pos = pos0 as u32;
                ldesc.state_dsp_va = state.dsp_va();
                let trunk_desc = Qwen4PrefillDesc {
                    op_code: 0,
                    batch: batch_size as u32,
                    flags: 1,
                    hs: hs as u32,
                    hc: 1,
                    inter: moe.expert_intermediate as u32,
                    gate_bytes: 0,
                    up_bytes: 0,
                    n_groups: 0,
                    snap_dsp_va: 0,
                    snap_step_stride: 0,
                    snap_conv_off: 0,
                    snap_s_off: 0,
                    exps_had_log2: 0,
                    top_k: top_k as u32,
                    layer: ldesc,
                };
                let mut args = [
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: (&trunk_desc as *const Qwen4PrefillDesc) as *mut c_void,
                            n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: aux_batch.as_ptr() as *mut c_void,
                            n_len: batch_size * 128 * 4,
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: h_buf.as_ptr() as *mut c_void,
                            n_len: batch_size * hs * 4,
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: routes.as_mut_ptr().cast(),
                            n_len: batch_size * std::mem::size_of::<Qwen4RouteOut>(),
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: trunk_stats.as_mut_ptr().cast(),
                            n_len: std::mem::size_of_val(&trunk_stats),
                        },
                    },
                ];
                emu.invoke(16, 3, 2, &mut args).unwrap();
            }

            let en = &expert_names[rel];
            let plan = h
                .engine
                .plan_grouped_batch(&h.storage, weights, l, en, &routes, top_k)
                .unwrap();

            // Submit L+1 prefetch hints BEFORE executing current layer (production order!)
            if rel + 1 < n_moe {
                let hints: Vec<u32> = (0..24)
                    .map(|_| rng.next_u32() % (moe.num_experts as u32))
                    .collect();
                let _ = h.engine.hint_next_layer_experts(
                    &h.storage,
                    weights,
                    l + 1,
                    &expert_names[rel + 1],
                    &hints,
                );
            }

            let can_fuse_next = rel + 1 < n_moe;
            let make_desc = |n_groups: usize, extra_flags: u32, fuse_next: bool| {
                let mut desc = build_qwen35_prefill_moe_desc(
                    en,
                    batch_size,
                    hs,
                    moe.expert_intermediate,
                    top_k,
                    n_groups,
                    extra_flags,
                );
                if fuse_next {
                    desc.flags |= 16;
                    let mut nldesc = layer_descs[rel + 1];
                    nldesc.pos = pos0 as u32;
                    nldesc.state_dsp_va = state.dsp_va();
                    desc.layer = nldesc;
                }
                desc
            };

            let n_miss = plan.miss_groups.len();
            let mut miss_ranges = Vec::new();
            let mut ms = 0usize;
            while ms < n_miss {
                let me = (ms + Q4_PREFILL_MISS_CHUNK).min(n_miss);
                miss_ranges.push(ms..me);
                ms = me;
            }
            let dio_pool = h.engine.direct_pool();

            if miss_ranges.is_empty() {
                let flags = 1 | 2 | if !can_fuse_next { 4 } else { 0 };
                let desc = make_desc(plan.hit_groups.len(), flags, can_fuse_next);
                invoke_m16_moe_emu(
                    emu,
                    &desc,
                    &plan.hit_groups,
                    (!can_fuse_next).then_some(&mut h_buf[..]),
                    can_fuse_next.then_some(&mut routes[..]),
                )
                .unwrap();
            } else {
                let did_prequant = if !plan.hit_groups.is_empty() {
                    let hit_desc = make_desc(plan.hit_groups.len(), 1, false);
                    std::thread::scope(|s| {
                        let rpc_h = s.spawn(|| {
                            invoke_m16_moe_emu(emu, &hit_desc, &plan.hit_groups, None, None)
                        });
                        run_miss_jobs_opt_in_scope_dio(
                            s,
                            &plan.miss_jobs[miss_ranges[0].clone()],
                            en,
                            slot_stride,
                            dio_pool,
                        )
                        .unwrap();
                        rpc_h.join().unwrap().unwrap();
                    });
                    true
                } else {
                    run_miss_jobs_opt_dio(
                        &plan.miss_jobs[miss_ranges[0].clone()],
                        en,
                        slot_stride,
                        dio_pool,
                    )
                    .unwrap();
                    false
                };

                for ci in 0..miss_ranges.len() {
                    let r_cur = miss_ranges[ci].clone();
                    let is_last = ci + 1 == miss_ranges.len();
                    let fuse_this = is_last && can_fuse_next;
                    let flags = (if ci == 0 && !did_prequant { 1 } else { 0 })
                        | if is_last {
                            2 | if !fuse_this { 4 } else { 0 }
                        } else {
                            0
                        };
                    let desc = make_desc(r_cur.len(), flags, fuse_this);
                    if !is_last {
                        let r_next = miss_ranges[ci + 1].clone();
                        std::thread::scope(|s| {
                            let rpc_h = s.spawn(|| {
                                invoke_m16_moe_emu(
                                    emu,
                                    &desc,
                                    &plan.miss_groups[r_cur.clone()],
                                    None,
                                    None,
                                )
                            });
                            run_miss_jobs_opt_in_scope_dio(
                                s,
                                &plan.miss_jobs[r_next],
                                en,
                                slot_stride,
                                dio_pool,
                            )
                            .unwrap();
                            rpc_h.join().unwrap().unwrap();
                        });
                    } else {
                        invoke_m16_moe_emu(
                            emu,
                            &desc,
                            &plan.miss_groups[r_cur],
                            (!fuse_this).then_some(&mut h_buf[..]),
                            fuse_this.then_some(&mut routes[..]),
                        )
                        .unwrap();
                    }
                }
            }
            trunk_already_run = can_fuse_next;
        }
        out_all[pos0 * hs..(pos0 + batch_size) * hs].copy_from_slice(&h_buf);
    }

    h.engine.cancel_all_inflight();
    out_all
}

fn run_decode_emu_pass(
    emu: &HostDspEmu,
    weights: &WeightSource,
    cfg: &Qwen35Config,
    expert_names: &[ExpertNames],
    layer_descs: &[Qwen4LayerDesc],
    state_layout: &Qwen35HexStateLayout,
    embds: &[f32],
    total_tokens: usize,
) -> Vec<f32> {
    let moe = cfg.moe.as_ref().unwrap();
    let hs = cfg.hidden_size;
    let top_k = moe.top_k;
    let n_moe = layer_descs.len();

    let state = Low32Buf::alloc_zeroed(state_layout.total_bytes);
    let mut h = TwoPoolHarness::new(
        weights,
        cfg,
        expert_names,
        [48, 48],
        32 * 1024 * 1024,
        16 * 1024 * 1024,
    );
    let slot_stride = h.storage.iter().map(|s| s.stride).max().unwrap();

    let mut out_all = vec![0.0f32; total_tokens * hs];
    let mut aux = [0.0f32; 128];
    let mut h_tok = vec![0.0f32; hs];
    let mut route = Qwen4RouteOut::default();
    let mut next_route = Qwen4RouteOut::default();
    let mut stats = [0u64; 4];

    for pos in 0..total_tokens {
        h_tok.copy_from_slice(&embds[pos * hs..(pos + 1) * hs]);
        fill_rope_aux(cfg, pos, &mut aux);

        for rel in 0..n_moe {
            let l = moe.first_moe_layer + rel;
            if rel == 0 {
                let mut ldesc = layer_descs[0];
                ldesc.pos = pos as u32;
                ldesc.state_dsp_va = state.dsp_va();
                let mut args = [
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: (&ldesc as *const Qwen4LayerDesc) as *mut c_void,
                            n_len: std::mem::size_of::<Qwen4LayerDesc>(),
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: aux.as_ptr() as *mut c_void,
                            n_len: 128 * 4,
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: h_tok.as_ptr() as *mut c_void,
                            n_len: hs * 4,
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: (&mut route as *mut Qwen4RouteOut).cast(),
                            n_len: std::mem::size_of::<Qwen4RouteOut>(),
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: stats.as_mut_ptr().cast(),
                            n_len: std::mem::size_of_val(&stats),
                        },
                    },
                ];
                emu.invoke(8, 3, 2, &mut args).unwrap();
            }

            let en = &expert_names[rel];
            let plan = h
                .engine
                .plan_decode_layer(
                    &h.storage,
                    weights,
                    l,
                    en,
                    &route.top_idx[..top_k],
                    &route.top_w[..top_k],
                )
                .unwrap();
            run_miss_jobs_dio(&plan.miss_jobs, en, slot_stride, h.engine.direct_pool()).unwrap();

            let items = plan.all_items();
            let mut step =
                build_qwen35_moe_step_desc(en, hs, moe.expert_intermediate, top_k, &items);
            if rel + 1 < n_moe {
                step.has_next_layer = 1;
                step.next_layer = layer_descs[rel + 1];
                step.next_layer.pos = pos as u32;
                step.next_layer.state_dsp_va = state.dsp_va();
            } else {
                step.return_h_streams = 1;
            }
            let mut dummy_h = [0.0f32; 1];
            let mut args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&step as *const Qwen4MoeStepDesc) as *mut c_void,
                        n_len: std::mem::size_of::<Qwen4MoeStepDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: aux.as_ptr() as *mut c_void,
                        n_len: 128 * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&mut next_route as *mut Qwen4RouteOut).cast(),
                        n_len: std::mem::size_of::<Qwen4RouteOut>(),
                    },
                },
                if step.return_h_streams == 1 {
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: h_tok.as_mut_ptr().cast(),
                            n_len: hs * 4,
                        },
                    }
                } else {
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: dummy_h.as_mut_ptr().cast(),
                            n_len: 4,
                        },
                    }
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
            ];
            emu.invoke(9, 2, 3, &mut args).unwrap();
            if rel + 1 < n_moe {
                route = next_route;
            }
        }
        out_all[pos * hs..(pos + 1) * hs].copy_from_slice(&h_tok);
    }

    h.engine.cancel_all_inflight();
    out_all
}

fn count_bit_diffs(a: &[f32], b: &[f32]) -> (usize, f32) {
    assert_eq!(a.len(), b.len());
    let mut diffs = 0usize;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.to_bits() != y.to_bits() {
            diffs += 1;
            max_abs = max_abs.max((x - y).abs());
        }
    }
    (diffs, max_abs)
}

/// End-to-end host-emulator determinism test reproducing the exact S24 Ultra failure:
/// multi-batch `B = 32` prefill (2 batches = 64 tokens) on MiniCPM5 shape (`hs = 2048`,
/// `exp_inter = 512`, mixed Q2_G64/Q3_G32 + Hadamard 64) with tiny two-pool T1 + two-class
/// T2 `MoeRamTier` + `DirectExpertFile` + L+1 async `PrefetchPool` across `top_k = 16, 12, 10`.
///
/// Before fixing `g_prefill_l2` canonical headroom, `32 * top_k * 2048 * 4 > 2396 KiB` for
/// `top_k = 10, 12, 16`, so `q4p_run_moe_group_batch` silently drops to `use_canonical = 0`
/// and accumulates experts into `shexp_out_b` in hit-vs-miss execution order — causing Run A
/// and Run B (different cache residency / prefetch timing) to diverge on batch 2 and vs decode!
#[test]
fn minicpm5_dsp_prefill_b32_mixed_is_bit_exact_across_repeats_and_decode() {
    let emu = HostDspEmu::global();
    let _guard = emu.mu.lock().unwrap();

    // 2 MoE layers x 48 experts (24 Q2_G64 + 24 Q3_G32 per layer = 48/class total):
    // RunA uses [32, 32] T1 slots and RunB uses [40, 40] T1 slots, so batch 1 evicts
    // different subsets of layer 1's experts during layer 2, producing different hit/miss
    // partitions on batch 2 across all three top_k = 16, 12, 10 at B = 32!
    let n_moe = 2usize;
    let num_experts = 48usize;
    let batch = 32usize;
    let n_batches = 2usize;
    let total_tokens = batch * n_batches;

    for top_k in [16usize, 12, 10] {
        let caps_a = [32, 32];
        let caps_b = [40, 40];
        let (tmp_pack, cfg) = build_synthetic_mixed_pack(n_moe, num_experts, top_k);
        let weights = WeightSource::open(&tmp_pack.0).unwrap();
        let moe = cfg.moe.as_ref().unwrap();
        let expert_names: Vec<ExpertNames> = (moe.first_moe_layer..cfg.num_hidden_layers)
            .map(|l| inspect_qwen35_moe_layer_experts(&weights, &cfg, moe, l).unwrap())
            .collect();
        let (_slab, layer_descs, state_layout) = build_moe_slab_and_descs(&weights, &cfg, 96);

        let hs = cfg.hidden_size;
        let mut rng = Rng(0x7777_0000 + top_k as u64);
        let mut embds = vec![0.0f32; total_tokens * hs];
        for v in &mut embds {
            *v = rng.f32(0.5);
        }

        // Run A: tighter T1 cache + hint seed 1
        let out_a = run_prefill_emu_pass(
            emu,
            &weights,
            &cfg,
            &expert_names,
            &layer_descs,
            &state_layout,
            &embds,
            batch,
            n_batches,
            caps_a,
            0x1111_AAAA,
        );
        // Run B: slightly larger T1 cache + hint seed 2 -> different hit/miss split on batch 2!
        let out_b = run_prefill_emu_pass(
            emu,
            &weights,
            &cfg,
            &expert_names,
            &layer_descs,
            &state_layout,
            &embds,
            batch,
            n_batches,
            caps_b,
            0x2222_BBBB,
        );
        // Run C: sequential B=1 decode for the first 4 tokens on top_k=16 to verify bit-exact
        // parity with B=1 decode alongside RunA == RunB across all 64 tokens for k=16, 12, 10.
        let (ab_diffs, ab_max) = count_bit_diffs(&out_a, &out_b);
        if top_k == 16 {
            let dec_toks = 4usize;
            let out_dec = run_decode_emu_pass(
                emu,
                &weights,
                &cfg,
                &expert_names,
                &layer_descs,
                &state_layout,
                &embds,
                dec_toks,
            );
            let (ad_diffs, ad_max) = count_bit_diffs(&out_a[..dec_toks * hs], &out_dec);
            eprintln!(
                "[minicpm5-det top_k={top_k} B={batch}x{n_batches}] RunA vs RunB: {ab_diffs} bit diffs (max_abs={ab_max:.3e}) | RunA vs B=1 decode ({dec_toks} toks): {ad_diffs} bit diffs (max_abs={ad_max:.3e})"
            );
            assert_eq!(
                ad_diffs, 0,
                "top_k={top_k}: multi-batch B={batch} prefill drifted from B=1 decode ({ad_diffs} bit diffs, max_abs={ad_max:.3e})"
            );
        } else {
            eprintln!(
                "[minicpm5-det top_k={top_k} B={batch}x{n_batches}] RunA vs RunB: {ab_diffs} bit diffs (max_abs={ab_max:.3e})"
            );
        }
        assert_eq!(
            ab_diffs, 0,
            "top_k={top_k}: multi-batch B={batch} prefill changed between runs ({ab_diffs} bit diffs, max_abs={ab_max:.3e})"
        );
    }
}

#[test]
fn canonical_l2_batch_sizing_keeps_minicpm5_b32_and_clamps_oversized_top_k() {
    use crate::qwen35_dsp::q35_moe_batch_fits_l2;
    let base_cfg = Qwen35Config {
        vocab_size: 130_560,
        hidden_size: 2048,
        intermediate_size: 8192,
        num_hidden_layers: 28,
        full_attention_interval: 1,
        num_attention_heads: 32,
        num_key_value_heads: 2,
        head_dim: 128,
        rotary_dim: 128,
        mrope_sections: [0, 0, 0],
        rope_theta: 5_000_000.0,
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
        moe: None,
    };
    for top_k in [10usize, 12, 16] {
        let moe = MoeFfnConfig {
            num_experts: 160,
            top_k,
            expert_intermediate: 512,
            shared_intermediate: 512,
            first_moe_layer: 1,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        };
        assert!(
            q35_moe_batch_fits_l2(&base_cfg, &moe, 32),
            "MiniCPM5 top_k={top_k} must stay at B=32 with canonical 5888 KiB g_prefill_l2"
        );
    }
    // Future oversized config (top_k=32 @ hs=2048 -> 32*32*8 KiB = 8192 KiB > 4188 KiB) must clamp
    // instead of silently falling back to non-canonical group-order accumulation.
    let huge_moe = MoeFfnConfig {
        num_experts: 160,
        top_k: 32,
        expert_intermediate: 512,
        shared_intermediate: 512,
        first_moe_layer: 1,
        routed_scaling: 3.66,
        norm_eps: 1e-20,
    };
    assert!(!q35_moe_batch_fits_l2(&base_cfg, &huge_moe, 32));
    assert!(q35_moe_batch_fits_l2(&base_cfg, &huge_moe, 16));
}
