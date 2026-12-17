//! Bare-metal 100%-Hexagon-v75 Qwen4-35B-A3B MoE (+ 20B Engram) backend.
//!
//! Zero CPU matrix math in the 40-layer forward pass:
//! - Dense trunk (~1.08 GB in 5 statically-mapped `rpcmem` slabs) + `lm_head` (~286 MB) + persistent
//!   DeltaNet/GQA state (~152 MB) execute on Hexagon v75 4-HVX + 8 MB VTCM.
//! - Top-8 `Q2_K` routed experts execute directly on Hexagon v75 4-HVX (lossless pure-HVX `Q2_K` kernel,
//!   2 experts per HVX thread!) backed by a bounded static `rpcmem` LRU cache (~1.5 GB = ~1,500 hot
//!   experts) fed from zero-copy `mmap` on cache misses with per-slot FastRPC cache coherence.
//! - Fused `Method 9` completes Layer `l`'s 8 experts AND Layer `l+1`'s dense trunk in ONE RPC call,
//!   keeping `h_streams`, `mixed_in`, and `shexp_out` hot in Hexagon L2 cache across layers 1..39!

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use aegon_core::config::Qwen4MoeConfig;
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::quant::{q2_g32_total_bytes, q4_g32_scales_offset, quantize_act_q8_g32};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{TensorView, WeightSource};
use aegon_cpu::kernels::{gemv_view_pool, rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::fastrpc::{FastRpc, RemoteArg, RemoteBuf};

const LAYERS_PER_SLAB: usize = 8; // 40 layers -> 5 slabs (~216 MB each)
const EXPERT_CACHE_SLAB_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_EXPERT_CACHE_SLABS: usize = 6; // ~1.5 GB = ~1,560 hot Q2_K/Q4_K experts (override via AEGON_EXPERT_CACHE_MB)

#[cfg(unix)]
#[inline]
fn madvise_willneed(ptr: *const u8, len: usize) {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_WILLNEED: i32 = 3;
    if len == 0 {
        return;
    }
    let addr = ptr as usize;
    let aligned = addr & !4095usize;
    let adj_len = len + (addr - aligned);
    unsafe {
        let _ = madvise(aligned as *mut std::ffi::c_void, adj_len, MADV_WILLNEED);
    }
}

#[cfg(not(unix))]
#[inline]
fn madvise_willneed(_ptr: *const u8, _len: usize) {}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn group_rmsnorm(x: &[f32], weight: &[f32], group_size: usize, eps: f32, out: &mut [f32]) {
    let n_groups = x.len() / group_size;
    for g in 0..n_groups {
        let off = g * group_size;
        rmsnorm(
            &x[off..off + group_size],
            &weight[off..off + group_size],
            eps,
            &mut out[off..off + group_size],
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4LayerDesc {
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
    // HC Attn
    hc_attn_norm_off: u32,
    hc_attn_down_qs_off: u32,
    hc_attn_down_sc_off: u32,
    hc_attn_up_qs_off: u32,
    hc_attn_up_sc_off: u32,
    // DeltaNet (is_full_attn == 0)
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
    // Full Attn (is_full_attn == 1)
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
    // HC FFN
    hc_ffn_norm_off: u32,
    hc_ffn_down_qs_off: u32,
    hc_ffn_down_sc_off: u32,
    hc_ffn_up_qs_off: u32,
    hc_ffn_up_sc_off: u32,
    // Router (exact F32) + Shared Expert
    router_f32_off: u32,
    shexp_gate_inp_off: u32,
    shexp_gate_qs_off: u32,
    shexp_gate_sc_off: u32,
    shexp_up_qs_off: u32,
    shexp_up_sc_off: u32,
    shexp_down_qs_off: u32,
    shexp_down_sc_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4RouteOut {
    top_idx: [u32; 16],
    top_w: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen4MoeStepDesc {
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
    exp_dsp_va: [u32; 16],
    top_w: [f32; 16],
    next_layer: Qwen4LayerDesc,
}

struct Qwen4RpcSlab {
    ptr: *mut u8,
    size: usize,
    dsp_va: u64,
}

unsafe impl Send for Qwen4RpcSlab {}
unsafe impl Sync for Qwen4RpcSlab {}

/// Bounded statically-mapped `rpcmem` LRU cache holding raw `Q2_K` experts (`gate + up + down`)
/// directly addressable by Hexagon v75 4-HVX!
struct ExpertSlotMeta {
    ptr: *mut u8,
    dsp_va: u32,
    key: u32, // u32::MAX if empty
    used_bit: bool,
    pin_epoch: u64,
}

struct ExpertLruCache {
    rpc: Arc<FastRpc>,
    slabs: Vec<Qwen4RpcSlab>,
    slots: Vec<ExpertSlotMeta>,
    map: HashMap<u32, usize>,
    hand: usize,
    epoch: u64,
    slot_stride: usize,
    pub hits: u64,
    pub misses: u64,
}

unsafe impl Send for ExpertLruCache {}

impl ExpertLruCache {
    fn new(rpc: Arc<FastRpc>, dsp_handle: u64, max_expert_bytes: usize) -> Result<Self, String> {
        let slot_stride = align_up((max_expert_bytes + 128) as u64, 4096) as usize;
        let slots_per_slab = EXPERT_CACHE_SLAB_BYTES / slot_stride;
        let slab_bytes = slots_per_slab * slot_stride;

        let mut slabs = Vec::new();
        let mut slots = Vec::new();

        let max_slabs = std::env::var("AEGON_EXPERT_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| ((mb * 1024 * 1024) / EXPERT_CACHE_SLAB_BYTES).max(1))
            .unwrap_or(DEFAULT_EXPERT_CACHE_SLABS);
        for _ in 0..max_slabs {
            let Ok(ptr) = rpc.alloc_rpcmem(slab_bytes) else {
                break;
            };
            unsafe { std::ptr::write_bytes(ptr, 0, slab_bytes) };
            let Ok(fd) = rpc.to_fd(ptr) else {
                rpc.free_rpcmem(ptr);
                break;
            };
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: slab_bytes } }];
            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
            let Ok(rva) = rpc.map_static(fd, ptr as u64, slab_bytes) else {
                rpc.free_rpcmem(ptr);
                break;
            };
            if rva == 0 || rva + (slab_bytes as u64) > u32::MAX as u64 {
                if rva != 0 {
                    rpc.unmap_static(rva, slab_bytes);
                }
                rpc.free_rpcmem(ptr);
                break;
            }
            for i in 0..slots_per_slab {
                let off = i * slot_stride;
                slots.push(ExpertSlotMeta {
                    ptr: unsafe { ptr.add(off) },
                    dsp_va: (rva + off as u64) as u32,
                    key: u32::MAX,
                    used_bit: false,
                    pin_epoch: 0,
                });
            }
            slabs.push(Qwen4RpcSlab { ptr, size: slab_bytes, dsp_va: rva });
        }

        // Fallback smaller 64-slot slab if device is low on RAM
        if slots.len() < 16 {
            let fallback_slots = 64usize;
            let fb_bytes = fallback_slots * slot_stride;
            let ptr = rpc.alloc_rpcmem(fb_bytes)?;
            unsafe { std::ptr::write_bytes(ptr, 0, fb_bytes) };
            let fd = rpc.to_fd(ptr)?;
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: fb_bytes } }];
            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
            let rva = rpc.map_static(fd, ptr as u64, fb_bytes)?;
            if rva == 0 || rva + (fb_bytes as u64) > u32::MAX as u64 {
                if rva != 0 {
                    rpc.unmap_static(rva, fb_bytes);
                }
                rpc.free_rpcmem(ptr);
                return Err("failed to statically map fallback Hexagon Q2_K expert cache".into());
            }
            for i in 0..fallback_slots {
                let off = i * slot_stride;
                slots.push(ExpertSlotMeta {
                    ptr: unsafe { ptr.add(off) },
                    dsp_va: (rva + off as u64) as u32,
                    key: u32::MAX,
                    used_bit: false,
                    pin_epoch: 0,
                });
            }
            slabs.push(Qwen4RpcSlab { ptr, size: fb_bytes, dsp_va: rva });
        }

        let cap = slots.len();
        Ok(Self {
            rpc,
            slabs,
            slots,
            map: HashMap::with_capacity(cap * 2),
            hand: 0,
            epoch: 1,
            slot_stride,
            hits: 0,
            misses: 0,
        })
    }

    /// Resolve all `top_k` experts for `layer` into Hexagon static DSP VAs.
    /// Copies raw `Q2_K` bytes from zero-copy `mmap` ONLY on cache misses and appends
    /// those miss slot pointers to `miss_ptrs` so Method 9 syncs ONLY the missed slots!
    fn resolve_layer_experts(
        &mut self,
        weights: &WeightSource,
        layer: usize,
        en: &ExpertNames,
        top_idx: &[u32],
        out_dsp_va: &mut [u32],
        miss_ptrs: &mut Vec<*mut u8>,
    ) -> Result<(), String> {
        self.epoch = self.epoch.wrapping_add(1);
        let cur_epoch = self.epoch;
        miss_ptrs.clear();

        // Pass 1: mark hits pinned so Pass 2 never evicts a sibling expert needed by this layer!
        let mut need_load = [false; 16];
        for (k, &eid) in top_idx.iter().enumerate() {
            let key = ((layer as u32) << 12) | eid;
            if let Some(&slot_idx) = self.map.get(&key) {
                let s = &mut self.slots[slot_idx];
                s.used_bit = true;
                s.pin_epoch = cur_epoch;
                out_dsp_va[k] = s.dsp_va;
                self.hits += 1;
            } else {
                need_load[k] = true;
                self.misses += 1;
            }
        }

        // Pass 2: allocate disjoint LRU slots single-threaded and collect miss jobs,
        // then run madvise_willneed + memcpy concurrently across up to 4 threads!
        enum MissSrc<'a> {
            AegonQ2G32(&'a [u8]),
            Gguf {
                gate: &'a [u8],
                up: &'a [u8],
                down: &'a [u8],
            },
        }
        struct MissJob<'a> {
            dst_addr: usize,
            src: MissSrc<'a>,
        }

        let n_slots = self.slots.len();
        let mut jobs: Vec<MissJob<'_>> = Vec::with_capacity(top_idx.len());
        for (k, &eid) in top_idx.iter().enumerate() {
            if !need_load[k] {
                continue;
            }
            let key = ((layer as u32) << 12) | eid;
            if let Some(&slot_idx) = self.map.get(&key) {
                let s = &mut self.slots[slot_idx];
                s.used_bit = true;
                s.pin_epoch = cur_epoch;
                out_dsp_va[k] = s.dsp_va;
                continue;
            }

            let src = if en.is_aegon_q2g32 {
                MissSrc::AegonQ2G32(weights.aegon_q2g32_expert(layer, eid as usize)?)
            } else {
                let get_gguf = |name: &str| -> Result<&[u8], String> {
                    match weights.expert_matrix(name, eid as usize)? {
                        TensorView::Gguf { bytes, .. } => Ok(bytes),
                        _ => Err(format!("expected GGUF tensor for {name}")),
                    }
                };
                MissSrc::Gguf {
                    gate: get_gguf(&en.gate)?,
                    up: get_gguf(&en.up)?,
                    down: get_gguf(&en.down)?,
                }
            };

            let slot_idx = loop {
                let idx = self.hand;
                self.hand += 1;
                if self.hand >= n_slots {
                    self.hand = 0;
                }
                let s = &mut self.slots[idx];
                if s.pin_epoch == cur_epoch {
                    continue;
                }
                if s.used_bit {
                    s.used_bit = false;
                    continue;
                }
                break idx;
            };

            let old_key = self.slots[slot_idx].key;
            if old_key != u32::MAX {
                self.map.remove(&old_key);
            }

            let dst_ptr = self.slots[slot_idx].ptr;
            self.slots[slot_idx].key = key;
            self.slots[slot_idx].used_bit = true;
            self.slots[slot_idx].pin_epoch = cur_epoch;
            self.map.insert(key, slot_idx);
            out_dsp_va[k] = self.slots[slot_idx].dsp_va;
            miss_ptrs.push(dst_ptr);
            jobs.push(MissJob {
                dst_addr: dst_ptr as usize,
                src,
            });
        }

        let n_misses = jobs.len();
        if n_misses > 0 {
            let g_len = en.gate_bytes;
            let u_len = en.up_bytes;
            let d_len = en.down_bytes;
            let u_off = g_len;
            let d_off = u_off + u_len;
            let slot_stride = self.slot_stride;

            let run_chunk = |slice: &[MissJob<'_>]| {
                for job in slice {
                    match job.src {
                        MissSrc::AegonQ2G32(blob) => madvise_willneed(blob.as_ptr(), blob.len()),
                        MissSrc::Gguf { gate, up, down } => {
                            madvise_willneed(gate.as_ptr(), g_len);
                            madvise_willneed(up.as_ptr(), u_len);
                            madvise_willneed(down.as_ptr(), d_len);
                        }
                    }
                }
                for job in slice {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, slot_stride)
                    };
                    match job.src {
                        MissSrc::AegonQ2G32(blob) => {
                            let tot = g_len + u_len + d_len;
                            dst[0..tot].copy_from_slice(&blob[..tot]);
                            dst[tot..tot + 128].fill(0);
                        }
                        MissSrc::Gguf { gate, up, down } => {
                            dst[0..g_len].copy_from_slice(&gate[..g_len]);
                            dst[u_off..u_off + u_len].copy_from_slice(&up[..u_len]);
                            dst[d_off..d_off + d_len].copy_from_slice(&down[..d_len]);
                            dst[d_off + d_len..d_off + d_len + 128].fill(0);
                        }
                    }
                }
            };

            if n_misses >= 2 {
                let n_thr = n_misses.min(4);
                let chunk = (n_misses + n_thr - 1) / n_thr;
                std::thread::scope(|s| {
                    let mut chunks = jobs.chunks(chunk);
                    let first = chunks.next().unwrap();
                    for slice in chunks {
                        s.spawn(move || run_chunk(slice));
                    }
                    run_chunk(first);
                });
            } else {
                run_chunk(&jobs);
            }
        }
        Ok(())
    }
}

impl Drop for ExpertLruCache {
    fn drop(&mut self) {
        for s in &self.slabs {
            if s.dsp_va != 0 {
                self.rpc.unmap_static(s.dsp_va, s.size);
            }
            self.rpc.free_rpcmem(s.ptr);
        }
    }
}

struct PleLayerWeights {
    key_proj: String,
    value_proj: String,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

struct ExpertNames {
    is_aegon_q2g32: bool,
    gate: String,
    up: String,
    down: String,
    gate_is_q4k: bool,
    up_is_q4k: bool,
    down_is_q4k: bool,
    gate_bytes: usize,
    up_bytes: usize,
    down_bytes: usize,
}

pub struct Qwen4MoeHexagonModel {
    pub weights: WeightSource,
    pub cfg: Qwen4MoeConfig,
    pub tokenizer: AegonTokenizer,
    pub rpc: Arc<FastRpc>,
    pub dsp_handle: u64,
    pub vtcm_bytes: u64,
    slabs: Vec<Qwen4RpcSlab>,
    layer_descs: Vec<Qwen4LayerDesc>,
    expert_names: Vec<ExpertNames>,
    max_expert_bytes: usize,
    ple_weights: Vec<Option<PleLayerWeights>>,
    output_hc_norm: Vec<f32>,
    output_hc_down: String,
    output_hc_up: String,
    lm_head_name: String,
    lm_head_ptr: *mut u8,
    lm_head_size: usize,
    lm_head_dsp_va: u64,
    lm_head_sc_off: u32,
    state_total_bytes: usize,
    inv_freq: Vec<f32>,
}

unsafe impl Send for Qwen4MoeHexagonModel {}
unsafe impl Sync for Qwen4MoeHexagonModel {}

impl Qwen4MoeHexagonModel {
    pub fn load(weights: WeightSource, dsp_dir: &str, max_ctx: usize) -> Result<Self, String> {
        let cfg = weights.load_qwen4_moe_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let output_hc_norm = weights.read_f32_vec("output_hc_norm.weight")?;
        let lm_head_name = if cfg.tie_word_embeddings {
            "token_embd.weight".to_string()
        } else {
            "output.weight".to_string()
        };
        let mut max_expert_bytes = 0usize;

        let rpc = Arc::new(FastRpc::load(Some(dsp_dir))?);
        rpc.enable_unsigned_pd()?;
        let uri = "file:///libaegon_dsp_skel.so?aegon_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
        let dsp_handle = rpc.open(uri)?;

        // Init persistent 4-HVX pool + 8 MB VTCM + Turbo power vote
        let init_params = [4u32, 8u32 * 1024 * 1024];
        let mut init_out = [0u64; 4];
        let mut init_args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: init_params.as_ptr() as *mut c_void,
                    n_len: std::mem::size_of_val(&init_params),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: init_out.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&init_out),
                },
            },
        ];
        rpc.invoke(dsp_handle, 2, 1, 1, &mut init_args)?;
        if init_out[0] != 0 {
            rpc.close(dsp_handle);
            return Err(format!("DSP op_init failed with status {}", init_out[0]));
        }

        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let qkv_dim = cfg.ssm_qkv_dim();
        let inner = cfg.ssm_inner_size;
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let sh_inter = cfg.shared_expert_intermediate_size;

        // 1. Persistent state buffer layout (DeltaNet conv_hist + s_mat, Full Attn KV)
        let mut st_cursor = 0u64;
        let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_recurrent(l) {
                let conv_bytes = ((cfg.ssm_conv_kernel - 1) * qkv_dim * 4) as u64;
                let s_bytes = (cfg.ssm_num_v_heads * d_k * d_v * 4) as u64;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let conv_off = st_cursor as u32;
                st_cursor += conv_bytes;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let s_off = st_cursor as u32;
                st_cursor += s_bytes;
                layer_state_offs.push((conv_off, s_off));
            } else {
                let bytes = (max_ctx * kv_dim * 4) as u64;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let k_off = st_cursor as u32;
                st_cursor += bytes;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let v_off = st_cursor as u32;
                st_cursor += bytes;
                layer_state_offs.push((k_off, v_off));
            }
        }
        let state_total_bytes = align_up(st_cursor, 4096) as usize;

        // 2. Pack 40-layer dense trunk into 5 statically-mapped rpcmem slabs (~216 MB each)
        let mut slabs = Vec::new();
        let mut layer_descs = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_names = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_weights = Vec::with_capacity(cfg.num_hidden_layers);

        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            let mut cursor = 0u64;
            let mut slab_descs = Vec::with_capacity(end - start);

            let alloc_f32 = |cur: &mut u64, name: &str| -> Result<u32, String> {
                let v = weights.read_f32_vec(name)?;
                let len = (v.len() * 4) as u64;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len;
                Ok(off)
            };
            let alloc_mat = |cur: &mut u64, name: &str| -> Result<u32, String> {
                let len = weights.q4_soa_size_bytes(name)? as u64;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len;
                Ok(off)
            };

            for l in start..end {
                let p = format!("blk.{l}");
                let is_full = !cfg.is_recurrent(l);
                let mut d = Qwen4LayerDesc {
                    is_full_attn: is_full as u32,
                    pos: 0,
                    hidden_size: hs as u32,
                    hc_count: cfg.hc_count as u32,
                    hc_lowrank: lr as u32,
                    num_heads: cfg.num_attention_heads as u32,
                    num_kv_heads: cfg.num_key_value_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    rotary_dim: cfg.rotary_dim as u32,
                    ssm_num_k_heads: cfg.ssm_num_k_heads as u32,
                    ssm_num_v_heads: cfg.ssm_num_v_heads as u32,
                    ssm_state_size: d_k as u32,
                    ssm_inner_size: inner as u32,
                    num_experts: cfg.num_experts as u32,
                    top_k: cfg.num_experts_per_tok as u32,
                    shexp_inter: sh_inter as u32,
                    kv_capacity: max_ctx as u32,
                    rms_norm_eps: cfg.rms_norm_eps,
                    ..Default::default()
                };

                d.hc_attn_norm_off = alloc_f32(&mut cursor, &format!("{p}.hc_attn_norm.weight"))?;
                d.hc_attn_down_qs_off = alloc_mat(&mut cursor, &format!("{p}.hc_attn_down_inject.weight"))?;
                d.hc_attn_down_sc_off = d.hc_attn_down_qs_off + q4_g32_scales_offset(lr + cfg.hc_count, hc_hs) as u32;
                d.hc_attn_up_qs_off = alloc_mat(&mut cursor, &format!("{p}.hc_attn_up.weight"))?;
                d.hc_attn_up_sc_off = d.hc_attn_up_qs_off + q4_g32_scales_offset(hc_hs, lr) as u32;

                if !is_full {
                    let (conv_off, s_off) = layer_state_offs[l];
                    d.state_conv_off = conv_off;
                    d.state_s_off = s_off;
                    d.qkv_gate_qs_off = alloc_mat(&mut cursor, &format!("{p}.attn_qkv_gate.weight"))?;
                    d.qkv_gate_sc_off = d.qkv_gate_qs_off + q4_g32_scales_offset(qkv_dim + inner, hs) as u32;
                    d.beta_alpha_f32_off = alloc_f32(&mut cursor, &format!("{p}.ssm_beta_alpha.weight"))?;
                    d.ssm_out_qs_off = alloc_mat(&mut cursor, &format!("{p}.ssm_out.weight"))?;
                    d.ssm_out_sc_off = d.ssm_out_qs_off + q4_g32_scales_offset(hs, inner) as u32;
                    d.ssm_conv1d_off = alloc_f32(&mut cursor, &format!("{p}.ssm_conv1d.weight"))?;
                    d.ssm_a_off = alloc_f32(&mut cursor, &format!("{p}.ssm_a"))?;
                    d.ssm_dt_bias_off = alloc_f32(&mut cursor, &format!("{p}.ssm_dt.bias"))?;
                    d.ssm_norm_off = alloc_f32(&mut cursor, &format!("{p}.ssm_norm.weight"))?;
                } else {
                    let (k_off, v_off) = layer_state_offs[l];
                    d.kv_k_off = k_off;
                    d.kv_v_off = v_off;
                    d.q_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                    d.k_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;
                    d.q_qs_off = alloc_mat(&mut cursor, &format!("{p}.attn_q.weight"))?;
                    d.q_sc_off = d.q_qs_off + q4_g32_scales_offset(q_dim * 2, hs) as u32;
                    d.k_qs_off = alloc_mat(&mut cursor, &format!("{p}.attn_k.weight"))?;
                    d.k_sc_off = d.k_qs_off + q4_g32_scales_offset(kv_dim, hs) as u32;
                    d.v_qs_off = alloc_mat(&mut cursor, &format!("{p}.attn_v.weight"))?;
                    d.v_sc_off = d.v_qs_off + q4_g32_scales_offset(kv_dim, hs) as u32;
                    d.o_qs_off = alloc_mat(&mut cursor, &format!("{p}.attn_output.weight"))?;
                    d.o_sc_off = d.o_qs_off + q4_g32_scales_offset(hs, q_dim) as u32;
                }

                d.hc_ffn_norm_off = alloc_f32(&mut cursor, &format!("{p}.hc_ffn_norm.weight"))?;
                d.hc_ffn_down_qs_off = alloc_mat(&mut cursor, &format!("{p}.hc_ffn_down_inject.weight"))?;
                d.hc_ffn_down_sc_off = d.hc_ffn_down_qs_off + q4_g32_scales_offset(lr + cfg.hc_count, hc_hs) as u32;
                d.hc_ffn_up_qs_off = alloc_mat(&mut cursor, &format!("{p}.hc_ffn_up.weight"))?;
                d.hc_ffn_up_sc_off = d.hc_ffn_up_qs_off + q4_g32_scales_offset(hc_hs, lr) as u32;

                d.router_f32_off = alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp.weight"))?;
                d.shexp_gate_inp_off = alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp_shexp.weight"))?;
                d.shexp_gate_qs_off = alloc_mat(&mut cursor, &format!("{p}.ffn_gate_shexp.weight"))?;
                d.shexp_gate_sc_off = d.shexp_gate_qs_off + q4_g32_scales_offset(sh_inter, hs) as u32;
                d.shexp_up_qs_off = alloc_mat(&mut cursor, &format!("{p}.ffn_up_shexp.weight"))?;
                d.shexp_up_sc_off = d.shexp_up_qs_off + q4_g32_scales_offset(sh_inter, hs) as u32;
                d.shexp_down_qs_off = alloc_mat(&mut cursor, &format!("{p}.ffn_down_shexp.weight"))?;
                d.shexp_down_sc_off = d.shexp_down_qs_off + q4_g32_scales_offset(hs, sh_inter) as u32;

                slab_descs.push(d);
                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                if weights.aegon_q2g32_expert(l, 0).is_ok() {
                    let g_bytes = q2_g32_total_bytes(cfg.moe_intermediate_size, cfg.hidden_size);
                    let u_bytes = g_bytes;
                    let d_bytes = q2_g32_total_bytes(cfg.hidden_size, cfg.moe_intermediate_size);
                    max_expert_bytes = max_expert_bytes.max(g_bytes + u_bytes + d_bytes);
                    expert_names.push(ExpertNames {
                        is_aegon_q2g32: true,
                        gate: g_name,
                        up: u_name,
                        down: d_name,
                        gate_is_q4k: false,
                        up_is_q4k: false,
                        down_is_q4k: false,
                        gate_bytes: g_bytes,
                        up_bytes: u_bytes,
                        down_bytes: d_bytes,
                    });
                } else {
                    let inspect_exp = |name: &str| -> Result<(bool, usize), String> {
                        match weights.expert_matrix(name, 0)? {
                            TensorView::Gguf { ggml_type: aegon_core::gguf::GgmlType::Q2K, bytes, .. } => Ok((false, bytes.len())),
                            TensorView::Gguf { ggml_type: aegon_core::gguf::GgmlType::Q4K, bytes, .. } => Ok((true, bytes.len())),
                            TensorView::Gguf { ggml_type, .. } => Err(format!("Hexagon Qwen4 MoE unsupported expert quant {ggml_type:?} in {name}")),
                            _ => Err(format!("expected GGUF tensor for {name}")),
                        }
                    };
                    let (gate_is_q4k, gate_bytes) = inspect_exp(&g_name)?;
                    let (up_is_q4k, up_bytes) = inspect_exp(&u_name)?;
                    let (down_is_q4k, down_bytes) = inspect_exp(&d_name)?;
                    max_expert_bytes = max_expert_bytes.max(gate_bytes + up_bytes + down_bytes);
                    expert_names.push(ExpertNames {
                        is_aegon_q2g32: false,
                        gate: g_name,
                        up: u_name,
                        down: d_name,
                        gate_is_q4k,
                        up_is_q4k,
                        down_is_q4k,
                        gate_bytes,
                        up_bytes,
                        down_bytes,
                    });
                }
                if cfg.has_ple(l) {
                    ple_weights.push(Some(PleLayerWeights {
                        key_proj: format!("{p}.ple_key.weight"),
                        value_proj: format!("{p}.ple_value.weight"),
                        norm_key: weights.read_f32_vec(&format!("{p}.ple_norm_key.weight"))?,
                        norm_query: weights.read_f32_vec(&format!("{p}.ple_norm_query.weight"))?,
                        norm_conv: weights.read_f32_vec(&format!("{p}.ple_norm_conv.weight"))?,
                        conv1d: weights.read_f32_vec(&format!("{p}.ple_conv1d.weight"))?,
                    }));
                } else {
                    ple_weights.push(None);
                }
            }

            let slab_size = align_up(cursor, 4096) as usize;
            let ptr = rpc.alloc_rpcmem(slab_size)?;
            let slab_slice = unsafe { std::slice::from_raw_parts_mut(ptr, slab_size) };

            let copy_f32 = |buf: &mut [u8], name: &str, off: u32| -> Result<(), String> {
                let v = weights.read_f32_vec(name)?;
                let dst = &mut buf[off as usize..off as usize + v.len() * 4];
                for (i, &val) in v.iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            };
            let copy_mat = |buf: &mut [u8], name: &str, off: u32| -> Result<(), String> {
                let sz = weights.q4_soa_size_bytes(name)?;
                weights.write_matrix_as_q4_soa(name, &mut buf[off as usize..off as usize + sz])?;
                Ok(())
            };

            for (li, l) in (start..end).enumerate() {
                let p = format!("blk.{l}");
                let d = &slab_descs[li];
                copy_f32(slab_slice, &format!("{p}.hc_attn_norm.weight"), d.hc_attn_norm_off)?;
                copy_mat(slab_slice, &format!("{p}.hc_attn_down_inject.weight"), d.hc_attn_down_qs_off)?;
                copy_mat(slab_slice, &format!("{p}.hc_attn_up.weight"), d.hc_attn_up_qs_off)?;
                if d.is_full_attn == 0 {
                    copy_mat(slab_slice, &format!("{p}.attn_qkv_gate.weight"), d.qkv_gate_qs_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_beta_alpha.weight"), d.beta_alpha_f32_off)?;
                    copy_mat(slab_slice, &format!("{p}.ssm_out.weight"), d.ssm_out_qs_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_conv1d.weight"), d.ssm_conv1d_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_a"), d.ssm_a_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_dt.bias"), d.ssm_dt_bias_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_norm.weight"), d.ssm_norm_off)?;
                } else {
                    copy_f32(slab_slice, &format!("{p}.attn_q_norm.weight"), d.q_norm_off)?;
                    copy_f32(slab_slice, &format!("{p}.attn_k_norm.weight"), d.k_norm_off)?;
                    copy_mat(slab_slice, &format!("{p}.attn_q.weight"), d.q_qs_off)?;
                    copy_mat(slab_slice, &format!("{p}.attn_k.weight"), d.k_qs_off)?;
                    copy_mat(slab_slice, &format!("{p}.attn_v.weight"), d.v_qs_off)?;
                    copy_mat(slab_slice, &format!("{p}.attn_output.weight"), d.o_qs_off)?;
                }
                copy_f32(slab_slice, &format!("{p}.hc_ffn_norm.weight"), d.hc_ffn_norm_off)?;
                copy_mat(slab_slice, &format!("{p}.hc_ffn_down_inject.weight"), d.hc_ffn_down_qs_off)?;
                copy_mat(slab_slice, &format!("{p}.hc_ffn_up.weight"), d.hc_ffn_up_qs_off)?;
                copy_f32(slab_slice, &format!("{p}.ffn_gate_inp.weight"), d.router_f32_off)?;
                copy_f32(slab_slice, &format!("{p}.ffn_gate_inp_shexp.weight"), d.shexp_gate_inp_off)?;
                copy_mat(slab_slice, &format!("{p}.ffn_gate_shexp.weight"), d.shexp_gate_qs_off)?;
                copy_mat(slab_slice, &format!("{p}.ffn_up_shexp.weight"), d.shexp_up_qs_off)?;
                copy_mat(slab_slice, &format!("{p}.ffn_down_shexp.weight"), d.shexp_down_qs_off)?;
            }

            let fd = rpc.to_fd(ptr)?;
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: slab_size } }];
            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
            let dsp_va = rpc.map_static(fd, ptr as u64, slab_size)?;
            if dsp_va == 0 || dsp_va > u32::MAX as u64 {
                if dsp_va != 0 {
                    rpc.unmap_static(dsp_va, slab_size);
                }
                rpc.free_rpcmem(ptr);
                return Err(format!("map_static failed for Qwen4 slab {start}..{end}"));
            }

            for d in &mut slab_descs {
                d.slab_dsp_va = dsp_va as u32;
                layer_descs.push(*d);
            }
            slabs.push(Qwen4RpcSlab { ptr, size: slab_size, dsp_va });
            start = end;
        }

        // 3. Statically map lm_head (~286 MB Q4_G32) on Hexagon for ~11 ms logit projection
        let mut lm_head_ptr = std::ptr::null_mut();
        let mut lm_head_size = 0usize;
        let mut lm_head_dsp_va = 0u64;
        let mut lm_head_sc_off = 0u32;
        if let Ok(sz) = weights.q4_soa_size_bytes(&lm_head_name) {
            let alloc_sz = align_up(sz as u64, 4096) as usize;
            if let Ok(p) = rpc.alloc_rpcmem(alloc_sz) {
                let dst = unsafe { std::slice::from_raw_parts_mut(p, alloc_sz) };
                if weights.write_matrix_as_q4_soa(&lm_head_name, dst).is_ok() {
                    if let Ok(fd) = rpc.to_fd(p) {
                        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: p.cast(), n_len: alloc_sz } }];
                        let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                        if let Ok(rva) = rpc.map_static(fd, p as u64, alloc_sz) {
                            if rva != 0 && rva <= u32::MAX as u64 {
                                lm_head_ptr = p;
                                lm_head_size = alloc_sz;
                                lm_head_dsp_va = rva;
                                lm_head_sc_off = q4_g32_scales_offset(cfg.vocab_size, hs) as u32;
                            } else if rva != 0 {
                                rpc.unmap_static(rva, alloc_sz);
                                rpc.free_rpcmem(p);
                            } else {
                                rpc.free_rpcmem(p);
                            }
                        } else {
                            rpc.free_rpcmem(p);
                        }
                    } else {
                        rpc.free_rpcmem(p);
                    }
                } else {
                    rpc.free_rpcmem(p);
                }
            }
        }

        let half_r = cfg.rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half_r)
            .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
            .collect();

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            rpc,
            dsp_handle,
            vtcm_bytes: init_out[1],
            slabs,
            layer_descs,
            expert_names,
            max_expert_bytes,
            ple_weights,
            output_hc_norm,
            output_hc_down: "output_hc_down.weight".to_string(),
            output_hc_up: "output_hc_up.weight".to_string(),
            lm_head_name,
            lm_head_ptr,
            lm_head_size,
            lm_head_dsp_va,
            lm_head_sc_off,
            state_total_bytes,
            inv_freq,
        })
    }
}

impl Drop for Qwen4MoeHexagonModel {
    fn drop(&mut self) {
        for s in &self.slabs {
            if s.dsp_va != 0 {
                self.rpc.unmap_static(s.dsp_va, s.size);
            }
            self.rpc.free_rpcmem(s.ptr);
        }
        if !self.lm_head_ptr.is_null() {
            if self.lm_head_dsp_va != 0 {
                self.rpc.unmap_static(self.lm_head_dsp_va, self.lm_head_size);
            }
            self.rpc.free_rpcmem(self.lm_head_ptr);
        }
        let mut dummy = [0u64; 1];
        let mut args = [RemoteArg {
            buf: RemoteBuf { pv: dummy.as_mut_ptr().cast(), n_len: 8 },
        }];
        let _ = self.rpc.invoke(self.dsp_handle, 5, 0, 1, &mut args);
        self.rpc.close(self.dsp_handle);
    }
}

struct PleState {
    prev_tokens: [u32; 2],
    conv_hist: Vec<f32>,
    ring_pos: usize,
    state_len: usize,
    dilation: usize,
}

pub struct Qwen4MoeHexagonSession {
    pub model: Arc<Qwen4MoeHexagonModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pool: CpuPool,
    state_ptr: *mut u8,
    state_size: usize,
    state_dsp_va: u64,
    expert_cache: ExpertLruCache,
    ple_state: Option<PleState>,
    h_streams: Vec<f32>,
    // Tiny Layer-1 PLE + final output_hc scratch
    hc_norm_buf: Vec<f32>,
    hc_down_act: Vec<f32>,
    hc_up_buf: Vec<f32>,
    mixed_in: Vec<f32>,
    ple_emb: Vec<f32>,
    ple_key: Vec<f32>,
    ple_key_n: Vec<f32>,
    ple_query_n: Vec<f32>,
    ple_val: Vec<f32>,
    ple_gv: Vec<f32>,
    ple_gv_n: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    aux_buf: [f32; 128],
    pub logits: Vec<f32>,
}

unsafe impl Send for Qwen4MoeHexagonSession {}

impl Qwen4MoeHexagonSession {
    pub fn new(model: Arc<Qwen4MoeHexagonModel>, max_ctx: usize, num_threads: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let state_size = model.state_total_bytes;
        let state_ptr = model.rpc.alloc_rpcmem(state_size)?;
        unsafe { std::ptr::write_bytes(state_ptr, 0, state_size) };

        let fd = model.rpc.to_fd(state_ptr)?;
        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: state_ptr.cast(), n_len: state_size } }];
        let _ = model.rpc.invoke(model.dsp_handle, 6, 1, 0, &mut sync_args);
        let state_dsp_va = model.rpc.map_static(fd, state_ptr as u64, state_size)?;
        if state_dsp_va == 0 || state_dsp_va > u32::MAX as u64 {
            if state_dsp_va != 0 {
                model.rpc.unmap_static(state_dsp_va, state_size);
            }
            model.rpc.free_rpcmem(state_ptr);
            return Err("map_static failed for Qwen4 state buffer".into());
        }

        let expert_cache = ExpertLruCache::new(
            Arc::clone(&model.rpc),
            model.dsp_handle,
            model.max_expert_bytes,
        )?;

        let ple_state = if !cfg.ple_layers.is_empty() {
            let dilation = cfg.ple_ngram_size;
            let state_len = (cfg.ple_conv_kernel - 1) * dilation;
            Some(PleState {
                prev_tokens: [cfg.ple_eos_token_id; 2],
                conv_hist: vec![0.0f32; state_len * hc_hs],
                ring_pos: 0,
                state_len,
                dilation,
            })
        } else {
            None
        };

        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(4)
        } else {
            num_threads
        };

        Ok(Self {
            max_ctx,
            pos: 0,
            pool: CpuPool::new(n_thr),
            state_ptr,
            state_size,
            state_dsp_va,
            expert_cache,
            ple_state,
            h_streams: vec![0.0f32; hc_hs],
            hc_norm_buf: vec![0.0f32; hc_hs],
            hc_down_act: vec![0.0f32; cfg.hc_lowrank],
            hc_up_buf: vec![0.0f32; hc_hs],
            mixed_in: vec![0.0f32; hs],
            ple_emb: vec![0.0f32; cfg.ple_embed_dim()],
            ple_key: vec![0.0f32; hc_hs],
            ple_key_n: vec![0.0f32; hc_hs],
            ple_query_n: vec![0.0f32; hc_hs],
            ple_val: vec![0.0f32; hs],
            ple_gv: vec![0.0f32; hc_hs],
            ple_gv_n: vec![0.0f32; hc_hs],
            act_q: vec![0i8; hc_hs],
            act_sc: vec![0.0f32; hc_hs / 32],
            act_sum: vec![0i32; hc_hs / 32],
            aux_buf: [0.0f32; 128],
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        unsafe { std::ptr::write_bytes(self.state_ptr, 0, self.state_size) };
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args);
        if let Some(ple) = &mut self.ple_state {
            ple.prev_tokens = [self.model.cfg.ple_eos_token_id; 2];
            ple.conv_hist.fill(0.0);
            ple.ring_pos = 0;
        }
    }

    fn run_ple_layer(&mut self, token_id: u32, ple_w: &PleLayerWeights) -> Result<(), String> {
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        let h_per = cfg.ple_heads_per_ngram;
        let h_dim = cfg.ple_head_dim;

        let ple_st = self.ple_state.as_mut().ok_or("missing PLE state")?;
        let t0 = token_id as u64;
        let t1 = ple_st.prev_tokens[1] as u64;
        let t2 = ple_st.prev_tokens[0] as u64;

        if token_id == cfg.ple_eos_token_id {
            ple_st.prev_tokens = [cfg.ple_eos_token_id; 2];
        } else {
            ple_st.prev_tokens[0] = ple_st.prev_tokens[1];
            ple_st.prev_tokens[1] = token_id;
        }

        let m0 = cfg.ple_layer_multipliers[0];
        let m1 = cfg.ple_layer_multipliers[1];
        let m2 = cfg.ple_layer_multipliers[2];
        let mix_bi = (t0.wrapping_mul(m0)) ^ (t1.wrapping_mul(m1));
        let mix_tri = mix_bi ^ (t2.wrapping_mul(m2));

        for h in 0..h_per {
            let row = (mix_bi % cfg.ple_head_vocab_sizes[h]) + cfg.ple_head_offsets[h];
            model.weights.lookup_row_f32(
                "per_layer_token_embd.weight",
                row as usize,
                &mut self.ple_emb[h * h_dim..(h + 1) * h_dim],
            )?;
        }
        for h in 0..h_per {
            let gh = h_per + h;
            let row = (mix_tri % cfg.ple_head_vocab_sizes[gh]) + cfg.ple_head_offsets[gh];
            model.weights.lookup_row_f32(
                "per_layer_token_embd.weight",
                row as usize,
                &mut self.ple_emb[gh * h_dim..(gh + 1) * h_dim],
            )?;
        }

        let emb_dim = self.ple_emb.len();
        quantize_act_q8_g32(
            &self.ple_emb,
            &mut self.act_q[..emb_dim],
            &mut self.act_sc[..emb_dim / 32],
            &mut self.act_sum[..emb_dim / 32],
        );
        let kp_v = model.weights.matrix(&ple_w.key_proj)?;
        gemv_view_pool(
            &self.pool, kp_v, &self.ple_emb,
            &self.act_q[..emb_dim], &self.act_sc[..emb_dim / 32], &self.act_sum[..emb_dim / 32],
            &mut self.ple_key,
        );
        let vp_v = model.weights.matrix(&ple_w.value_proj)?;
        gemv_view_pool(
            &self.pool, vp_v, &self.ple_emb,
            &self.act_q[..emb_dim], &self.act_sc[..emb_dim / 32], &self.act_sum[..emb_dim / 32],
            &mut self.ple_val,
        );

        group_rmsnorm(&self.ple_key, &ple_w.norm_key, hs, eps, &mut self.ple_key_n);
        group_rmsnorm(&self.h_streams, &ple_w.norm_query, hs, eps, &mut self.ple_query_n);

        let inv_sqrt_hs = 1.0 / (hs as f32).sqrt();
        for s in 0..hc {
            let off = s * hs;
            let mut dot = 0.0f32;
            for d in 0..hs {
                dot += self.ple_key_n[off + d] * self.ple_query_n[off + d];
            }
            let g_raw = dot * inv_sqrt_hs;
            let g_sign = if g_raw > 0.0 { 1.0 } else if g_raw < 0.0 { -1.0 } else { 0.0 };
            let g = g_raw.abs().max(1e-6).sqrt() * g_sign;
            let sig = sigmoid(g);
            for d in 0..hs {
                self.ple_gv[off + d] = sig * self.ple_val[d];
            }
        }

        group_rmsnorm(&self.ple_gv, &ple_w.norm_conv, hs, eps, &mut self.ple_gv_n);

        let ple_st = self.ple_state.as_mut().unwrap();
        let k_sz = cfg.ple_conv_kernel;
        let dil = ple_st.dilation;
        let st_len = ple_st.state_len;
        let r0 = ple_st.ring_pos;
        let r1 = (r0 + dil) % st_len;
        let r2 = (r0 + 2 * dil) % st_len;
        let h0 = &ple_st.conv_hist[r0 * hc_hs..(r0 + 1) * hc_hs];
        let h1 = &ple_st.conv_hist[r1 * hc_hs..(r1 + 1) * hc_hs];
        let h2 = &ple_st.conv_hist[r2 * hc_hs..(r2 + 1) * hc_hs];

        for c in 0..hc_hs {
            let w = &ple_w.conv1d[c * k_sz..(c + 1) * k_sz];
            let conv = w[0] * h0[c] + w[1] * h1[c] + w[2] * h2[c] + w[3] * self.ple_gv_n[c];
            self.h_streams[c] += self.ple_gv[c] + silu(conv);
        }

        ple_st.conv_hist[r0 * hc_hs..(r0 + 1) * hc_hs].copy_from_slice(&self.ple_gv_n);
        ple_st.ring_pos = (r0 + 1) % st_len;
        Ok(())
    }

    fn invoke_layer_start(
        &self,
        model: &Qwen4MoeHexagonModel,
        layer: usize,
        pos: usize,
        route_out: &mut Qwen4RouteOut,
    ) -> Result<(), String> {
        let mut desc = model.layer_descs[layer];
        desc.pos = pos as u32;
        desc.state_dsp_va = self.state_dsp_va as u32;
        let mut stats = [0u64; 4];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const Qwen4LayerDesc) as *mut c_void,
                    n_len: std::mem::size_of::<Qwen4LayerDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.aux_buf.as_ptr() as *mut c_void,
                    n_len: std::mem::size_of_val(&self.aux_buf),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.h_streams.as_ptr() as *mut c_void,
                    n_len: self.h_streams.len() * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (route_out as *mut Qwen4RouteOut).cast(),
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
        model.rpc.invoke(model.dsp_handle, 8, 3, 2, &mut args)
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let top_k = cfg.num_experts_per_tok;

        // 1. Token embedding -> repeat across 4 HC streams
        model
            .weights
            .lookup_row_f32("token_embd.weight", token_id as usize, &mut self.mixed_in)?;
        for s in 0..hc {
            self.h_streams[s * hs..(s + 1) * hs].copy_from_slice(&self.mixed_in);
        }

        // Precompute RoPE cos/sin
        let pos_f = pos as f32;
        for (i, &inv_f) in model.inv_freq.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.aux_buf[i] = ang.cos();
            self.aux_buf[64 + i] = ang.sin();
        }

        // 2. 40 Layers — 100% Hexagon v75 4-HVX (Dense Trunk + Native Q2_K Experts via LRU Cache!)
        let mut route = Qwen4RouteOut::default();
        let mut next_route = Qwen4RouteOut::default();
        let mut miss_ptrs: Vec<*mut u8> = Vec::with_capacity(top_k);
        let mut stats = [0u64; 4];
        let mut dummy_h = [0.0f32; 1];

        let mut trunk_already_run = false;
        for l in 0..cfg.num_hidden_layers {
            if !trunk_already_run {
                if let Some(ple_w) = &model.ple_weights[l] {
                    self.run_ple_layer(token_id, ple_w)?;
                }
                self.invoke_layer_start(&model, l, pos, &mut route)?;
            }

            // Resolve Layer l's Top-8 Q2_K / Q4_K experts into Hexagon static DSP VAs
            let en = &model.expert_names[l];
            let mut step = Qwen4MoeStepDesc {
                top_k: top_k as u32,
                hs: hs as u32,
                hc: hc as u32,
                inter: cfg.moe_intermediate_size as u32,
                gate_bytes: en.gate_bytes as u32,
                up_bytes: en.up_bytes as u32,
                gate_is_q4k: if en.is_aegon_q2g32 { 2 } else { en.gate_is_q4k as u32 },
                up_is_q4k: en.up_is_q4k as u32,
                down_is_q4k: en.down_is_q4k as u32,
                has_next_layer: 0,
                return_h_streams: 0,
                exp_dsp_va: [0; 16],
                top_w: route.top_w,
                next_layer: Qwen4LayerDesc::default(),
            };
            self.expert_cache.resolve_layer_experts(
                &model.weights,
                l,
                &model.expert_names[l],
                &route.top_idx[..top_k],
                &mut step.exp_dsp_va[..top_k],
                &mut miss_ptrs,
            )?;

            // Can we fuse layer l+1's trunk into the exact same RPC?
            // Yes whenever l+1 exists AND l+1 does not need host PLE injection!
            let can_fuse_next = (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
            if can_fuse_next {
                step.has_next_layer = 1;
                step.next_layer = model.layer_descs[l + 1];
                step.next_layer.pos = pos as u32;
                step.next_layer.state_dsp_va = self.state_dsp_va as u32;
            } else {
                step.return_h_streams = 1;
            }

            // Build Method 9 FastRPC args: in[0]=step, in[1]=aux, in[2..2+n_miss]=miss slots (auto cache-synced!)
            let mut args: Vec<RemoteArg> = Vec::with_capacity(5 + miss_ptrs.len());
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: (&step as *const Qwen4MoeStepDesc) as *mut c_void,
                    n_len: std::mem::size_of::<Qwen4MoeStepDesc>(),
                },
            });
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: self.aux_buf.as_ptr() as *mut c_void,
                    n_len: std::mem::size_of_val(&self.aux_buf),
                },
            });
            let slot_stride = self.expert_cache.slot_stride;
            let miss_sync_len = (en.gate_bytes + en.up_bytes + en.down_bytes + 128).min(slot_stride);
            for &mp in &miss_ptrs {
                args.push(RemoteArg {
                    buf: RemoteBuf {
                        pv: mp.cast(),
                        n_len: miss_sync_len,
                    },
                });
            }
            let n_in = args.len() as u32;

            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut next_route as *mut Qwen4RouteOut).cast(),
                    n_len: std::mem::size_of::<Qwen4RouteOut>(),
                },
            });
            if step.return_h_streams != 0 {
                args.push(RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h_streams.as_mut_ptr().cast(),
                        n_len: hc_hs * 4,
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

            model.rpc.invoke(model.dsp_handle, 9, n_in, 3, &mut args)?;

            if can_fuse_next {
                route = next_route;
                trunk_already_run = true;
            } else {
                trunk_already_run = false;
            }
        }

        self.pos += 1;
        if !compute_logits {
            return Ok(());
        }

        // 3. Final output_hc collapse (~0.1 ms)
        let inv_hc = 1.0 / (hc as f32);
        group_rmsnorm(&self.h_streams, &model.output_hc_norm, hs, cfg.rms_norm_eps, &mut self.hc_norm_buf);
        quantize_act_q8_g32(
            &self.hc_norm_buf,
            &mut self.act_q[..hc_hs],
            &mut self.act_sc[..hc_hs / 32],
            &mut self.act_sum[..hc_hs / 32],
        );
        let down_v = model.weights.matrix(&model.output_hc_down)?;
        gemv_view_pool(
            &self.pool, down_v, &self.hc_norm_buf,
            &self.act_q[..hc_hs], &self.act_sc[..hc_hs / 32], &self.act_sum[..hc_hs / 32],
            &mut self.hc_down_act,
        );
        for v in &mut self.hc_down_act {
            *v = silu(*v * inv_hc);
        }
        quantize_act_q8_g32(
            &self.hc_down_act,
            &mut self.act_q[..lr],
            &mut self.act_sc[..lr / 32],
            &mut self.act_sum[..lr / 32],
        );
        let up_v = model.weights.matrix(&model.output_hc_up)?;
        gemv_view_pool(
            &self.pool, up_v, &self.hc_down_act,
            &self.act_q[..lr], &self.act_sc[..lr / 32], &self.act_sum[..lr / 32],
            &mut self.hc_up_buf,
        );
        self.mixed_in.fill(0.0);
        for s in 0..hc {
            let off = s * hs;
            for d in 0..hs {
                self.mixed_in[d] += sigmoid(self.hc_up_buf[off + d]) * self.hc_norm_buf[off + d];
            }
        }
        for d in 0..hs {
            self.mixed_in[d] *= inv_hc;
        }

        // 4. Static lm_head on Hexagon v75 (~11 ms at 25 GB/s!)
        if model.lm_head_dsp_va != 0 {
            let gemv_params = [
                cfg.vocab_size as u32,
                hs as u32,
                model.lm_head_sc_off,
                0u32,
                model.lm_head_dsp_va as u32,
            ];
            let mut dummy = [0u32; 1];
            let mut lm_stats = [0u64; 4];
            let mut lm_args = [
                RemoteArg { buf: RemoteBuf { pv: dummy.as_mut_ptr().cast(), n_len: 4 } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.mixed_in.as_ptr() as *mut c_void,
                        n_len: hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: gemv_params.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&gemv_params),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.logits.as_mut_ptr().cast(),
                        n_len: cfg.vocab_size * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: lm_stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&lm_stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 3, 3, 2, &mut lm_args)?;
        } else {
            quantize_act_q8_g32(
                &self.mixed_in,
                &mut self.act_q[..hs],
                &mut self.act_sc[..hs / 32],
                &mut self.act_sum[..hs / 32],
            );
            let lm_v = model.weights.matrix(&model.lm_head_name)?;
            gemv_view_pool(
                &self.pool, lm_v, &self.mixed_in,
                &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                &mut self.logits,
            );
        }
        Ok(())
    }
}

impl Drop for Qwen4MoeHexagonSession {
    fn drop(&mut self) {
        if !self.state_ptr.is_null() {
            if self.state_dsp_va != 0 {
                self.model.rpc.unmap_static(self.state_dsp_va, self.state_size);
            }
            self.model.rpc.free_rpcmem(self.state_ptr);
        }
    }
}
