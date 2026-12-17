//! 100%-GPU Vulkan Compute Qwen4-35B-A3B MoE (+ 20B Engram) inference engine.
//!
//! - Dense trunk (~1.08 GB in 5 `DEVICE_LOCAL` Vulkan slabs) + `lm_head` (~286 MB) + persistent
//!   DeltaNet/GQA state (~152 MB) execute on Vulkan GPU.
//! - Top-8 `Q2_K` routed experts execute directly on Vulkan GPU via lossless `vk_q2k_gemv.comp`,
//!   backed by a GPU-resident bounded LRU cache (~1.5 GB = ~1,500 hot experts; zero upload on hits!).

use std::collections::HashMap;
use std::ptr;
use std::sync::Arc;

use aegon_core::config::Qwen4MoeConfig;
use aegon_core::format::align_up;
use aegon_core::gguf::GgmlType;
use aegon_core::quant::{q2_g32_scales_offset, q2_g32_total_bytes, quantize_act_q8_g32};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{TensorView, WeightSource};
use aegon_cpu::kernels::{gemv_view_pool, rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::ops::{
    ActMulPush, AttnQ8Push, ConvSiluPush, DeltaNetPush, F32GemvPush, HcOpsPush, Q2g32GemvGluPush,
    Q2g32GemvPush, Q2kGemvPush, QkNormRopeQ8Push, RmsNormPush, SlabBuilder,
};
use crate::vk::{
    MatSlice, MixedLmHeadChunk, VkBuf, VkContext, build_lm_head_chunks_auto, push_matrix_auto,
};

const LAYERS_PER_SLAB: usize = 3; // Keep every slab <= 85 MiB (strictly below Adreno/Mali 128 MiB maxStorageBufferRange)
const VK_EXPERT_SLAB_BYTES: usize = 112 * 1024 * 1024; // Strictly <= 112 MiB per SSBO for Adreno 750 / Mali!
const VK_DEFAULT_EXPERT_SLABS: usize = 14; // ~1.57 GB = ~1,600 hot Q2_K/Q4_K experts (override via AEGON_EXPERT_CACHE_MB)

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

enum VkQwen4Spec {
    DeltaNet {
        qkv_gate: MatSlice,
        beta_alpha_vec4: u32,
        ssm_out: MatSlice,
        ssm_conv1d_f32: u32,
        ssm_a_f32: u32,
        ssm_dt_bias_f32: u32,
        ssm_norm_f32: u32,
        state_conv_f32: u32,
        state_s_f32: u32,
    },
    FullAttn {
        q: MatSlice,
        k: MatSlice,
        v: MatSlice,
        o: MatSlice,
        q_norm_f32: u32,
        k_norm_f32: u32,
        kv_buf_idx: usize,
        kv_k_q8: u32,
        kv_k_sc: u32,
        kv_v_q8: u32,
        kv_v_sc: u32,
    },
}

struct VkQwen4Layer {
    slab_idx: usize,
    hc_attn_norm_f32: u32,
    hc_attn_down: MatSlice,
    hc_attn_up: MatSlice,
    spec: VkQwen4Spec,
    hc_ffn_norm_f32: u32,
    hc_ffn_down: MatSlice,
    hc_ffn_up: MatSlice,
    router_vec4: u32,
    shexp_gate_inp_vec4: u32,
    shexp_gate: MatSlice,
    shexp_up: MatSlice,
    shexp_down: MatSlice,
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
    exps_had: u32,
    gate: String,
    up: String,
    down: String,
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    gate_bytes: usize,
    up_bytes: usize,
    down_bytes: usize,
    gate_sc_off: usize,
    down_sc_off: usize,
}

struct VkExpertSlot {
    slab_idx: usize,
    byte_off: usize,
    key: u32,
    used_bit: bool,
    pin_epoch: u64,
}

#[derive(Clone, Copy)]
struct MissJob {
    dst: usize,
    g_src: usize,
    u_src: usize,
    d_src: usize,
}

struct VkExpertLruCache {
    vk: Arc<VkContext>,
    slabs: Vec<VkBuf>,
    staging: VkBuf, // 8-slot host-visible staging buffer for dGPU uploads (unused on UMA)
    slots: Vec<VkExpertSlot>,
    map: HashMap<u32, usize>,
    hand: usize,
    epoch: u64,
    slot_stride: usize,
    pub hits: u64,
    pub misses: u64,
}

impl VkExpertLruCache {
    fn new(vk: Arc<VkContext>, max_expert_bytes: usize) -> Result<Self, String> {
        let slot_stride = align_up(max_expert_bytes as u64, 256) as usize;
        let slots_per_slab = VK_EXPERT_SLAB_BYTES / slot_stride;
        let slab_bytes = slots_per_slab * slot_stride;

        let max_slabs = std::env::var("AEGON_EXPERT_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| ((mb * 1024 * 1024) / VK_EXPERT_SLAB_BYTES).max(1))
            .unwrap_or(VK_DEFAULT_EXPERT_SLABS);
        let mut slabs = Vec::new();
        let mut slots = Vec::new();
        for _ in 0..max_slabs {
            let Ok(buf) = vk.alloc_buffer(slab_bytes, vk.is_uma) else {
                break;
            };
            let slab_idx = slabs.len();
            for i in 0..slots_per_slab {
                slots.push(VkExpertSlot {
                    slab_idx,
                    byte_off: i * slot_stride,
                    key: u32::MAX,
                    used_bit: false,
                    pin_epoch: 0,
                });
            }
            slabs.push(buf);
        }
        if slots.len() < 16 {
            let fb = 64 * slot_stride;
            let buf = vk.alloc_buffer(fb, vk.is_uma)?;
            for i in 0..64 {
                slots.push(VkExpertSlot {
                    slab_idx: 0,
                    byte_off: i * slot_stride,
                    key: u32::MAX,
                    used_bit: false,
                    pin_epoch: 0,
                });
            }
            slabs.push(buf);
        }

        // Staging buffer holds up to 8 missed experts for a single layer on discrete GPUs
        let staging = vk.alloc_buffer(8 * slot_stride, true)?;
        let cap = slots.len();
        Ok(Self {
            vk,
            slabs,
            staging,
            slots,
            map: HashMap::with_capacity(cap * 2),
            hand: 0,
            epoch: 1,
            slot_stride,
            hits: 0,
            misses: 0,
        })
    }

    /// Phase 1 (< 2 us, zero blocking I/O): resolve hits in LRU cache, evict disjoint slots for
    /// misses, and issue high-QD async `MADV_WILLNEED` readahead immediately.
    /// Returns `(hit_mask, miss_jobs, n_jobs)` so GPU Batch A (shared expert + hits) can launch
    /// asynchronously while CPU executes `execute_miss_jobs` in parallel!
    fn plan_resolve(
        &mut self,
        weights: &WeightSource,
        layer: usize,
        en: &ExpertNames,
        selected: &[(usize, f32)],
        out_locs: &mut [(usize, usize)],
        out_copies: &mut Vec<(usize, usize, usize)>,
    ) -> Result<(u16, [MissJob; 16], usize), String> {
        self.epoch = self.epoch.wrapping_add(1);
        let cur_epoch = self.epoch;
        out_copies.clear();

        let mut hit_mask = 0u16;
        let mut need = [false; 16];
        for (k, &(eid, _)) in selected.iter().enumerate() {
            let key = ((layer as u32) << 12) | (eid as u32);
            if let Some(&idx) = self.map.get(&key) {
                let s = &mut self.slots[idx];
                s.used_bit = true;
                s.pin_epoch = cur_epoch;
                out_locs[k] = (s.slab_idx, s.byte_off);
                hit_mask |= 1u16 << k;
                self.hits += 1;
            } else {
                need[k] = true;
                self.misses += 1;
            }
        }

        let mut jobs = [MissJob { dst: 0, g_src: 0, u_src: 0, d_src: 0 }; 16];
        let mut n_jobs = 0usize;
        let g_len = en.gate_bytes;
        let u_len = en.up_bytes;

        let n_slots = self.slots.len();
        let mut stg_slot = 0usize;
        for (k, &(eid, _)) in selected.iter().enumerate() {
            if !need[k] {
                continue;
            }
            let key = ((layer as u32) << 12) | (eid as u32);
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
            let dst_slab = self.slots[slot_idx].slab_idx;
            let dst_off = self.slots[slot_idx].byte_off;

            let write_ptr = if self.vk.is_uma {
                unsafe { self.slabs[dst_slab].mapped.add(dst_off) }
            } else {
                let soff = stg_slot * self.slot_stride;
                stg_slot += 1;
                out_copies.push((soff, dst_slab, dst_off));
                unsafe { self.staging.mapped.add(soff) }
            };
            let (g_src, u_src, d_src) = if en.is_aegon_q2g32 {
                let blob = weights.aegon_q2g32_expert(layer, eid)?;
                (
                    blob.as_ptr(),
                    unsafe { blob.as_ptr().add(g_len) },
                    unsafe { blob.as_ptr().add(g_len + u_len) },
                )
            } else {
                let gs = match weights.expert_matrix(&en.gate, eid)? {
                    TensorView::Gguf { bytes, .. } => bytes.as_ptr(),
                    _ => return Err(format!("expected GGUF tensor for {}", en.gate)),
                };
                let us = match weights.expert_matrix(&en.up, eid)? {
                    TensorView::Gguf { bytes, .. } => bytes.as_ptr(),
                    _ => return Err(format!("expected GGUF tensor for {}", en.up)),
                };
                let ds = match weights.expert_matrix(&en.down, eid)? {
                    TensorView::Gguf { bytes, .. } => bytes.as_ptr(),
                    _ => return Err(format!("expected GGUF tensor for {}", en.down)),
                };
                (gs, us, ds)
            };
            jobs[n_jobs] = MissJob {
                dst: write_ptr as usize,
                g_src: g_src as usize,
                u_src: u_src as usize,
                d_src: d_src as usize,
            };
            n_jobs += 1;

            self.slots[slot_idx].key = key;
            self.slots[slot_idx].used_bit = true;
            self.slots[slot_idx].pin_epoch = cur_epoch;
            self.map.insert(key, slot_idx);
            out_locs[k] = (dst_slab, dst_off);
        }
        Ok((hit_mask, jobs, n_jobs))
    }

    /// Phase 2 (runs in parallel with GPU Batch A!): issue per-expert `MADV_WILLNEED` and copy
    /// missed experts concurrently across CPU worker threads while Adreno 750 crunches Batch A!
    fn execute_miss_jobs(
        pool: &CpuPool,
        jobs: &[MissJob],
        g_len: usize,
        u_len: usize,
        d_len: usize,
        is_contiguous: bool,
    ) {
        if jobs.is_empty() {
            return;
        }
        struct CopyCtx<'a> {
            jobs: &'a [MissJob],
            g_len: usize,
            u_len: usize,
            d_len: usize,
            is_contiguous: bool,
        }
        fn copy_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
            let c = unsafe { &*(ctx_ptr as *const CopyCtx<'_>) };
            let u_off = c.g_len;
            let d_off = u_off + c.u_len;
            let total = d_off + c.d_len;
            let mut i = tid;
            while i < c.jobs.len() {
                let j = c.jobs[i];
                let dst = j.dst as *mut u8;
                if c.is_contiguous {
                    madvise_willneed(j.g_src as *const u8, total);
                    unsafe {
                        ptr::copy_nonoverlapping(j.g_src as *const u8, dst, total);
                    }
                } else {
                    madvise_willneed(j.g_src as *const u8, c.g_len);
                    madvise_willneed(j.u_src as *const u8, c.u_len);
                    madvise_willneed(j.d_src as *const u8, c.d_len);
                    unsafe {
                        ptr::copy_nonoverlapping(j.g_src as *const u8, dst, c.g_len);
                        ptr::copy_nonoverlapping(j.u_src as *const u8, dst.add(u_off), c.u_len);
                        ptr::copy_nonoverlapping(j.d_src as *const u8, dst.add(d_off), c.d_len);
                    }
                }
                i += n_thr;
            }
        }
        let ctx = CopyCtx { jobs, g_len, u_len, d_len, is_contiguous };
        if jobs.len() == 1 || pool.num_threads() <= 1 {
            copy_worker(0, 1, (&ctx as *const CopyCtx<'_>) as usize);
        } else {
            pool.dispatch(&ctx, copy_worker);
        }
    }
}

impl Drop for VkExpertLruCache {
    fn drop(&mut self) {
        for s in self.slabs.drain(..) {
            self.vk.free_buffer(s);
        }
        let st = std::mem::replace(
            &mut self.staging,
            VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() },
        );
        if st.buffer != 0 {
            self.vk.free_buffer(st);
        }
    }
}

pub struct Qwen4MoeVulkanModel {
    pub weights: WeightSource,
    pub cfg: Qwen4MoeConfig,
    pub tokenizer: AegonTokenizer,
    pub vk: Arc<VkContext>,
    slabs: Vec<VkBuf>,
    layers: Vec<VkQwen4Layer>,
    expert_names: Vec<ExpertNames>,
    max_expert_bytes: usize,
    ple_weights: Vec<Option<PleLayerWeights>>,
    lm_slab: VkBuf,
    output_hc_norm_f32: u32,
    output_hc_down: MatSlice,
    output_hc_up: MatSlice,
    lm_chunks: Vec<MixedLmHeadChunk>,
    state_total_f32: usize,
    num_full_attn: usize,
    max_ctx: usize,
}

unsafe impl Send for Qwen4MoeVulkanModel {}
unsafe impl Sync for Qwen4MoeVulkanModel {}

impl Qwen4MoeVulkanModel {
    pub fn load(weights: WeightSource, max_ctx: usize) -> Result<Self, String> {
        let cfg = weights.load_qwen4_moe_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let vk = Arc::new(VkContext::new()?);
        let mut max_expert_bytes = 0usize;

        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        // Keep DeltaNet state in state_buf (~63 MiB) and each FullAttn Q8_G32 KV cache in its own
        // per-layer VkBuf (~2.1 MiB each at 2K, ~34 MiB at 32K) strictly below Adreno 128 MiB limit!
        let mut st_f32 = 0usize;
        let mut num_full_attn = 0usize;
        let kv_q8_words = max_ctx * (kv_dim / 4);
        let kv_sc_words = max_ctx * (kv_dim / 64);
        let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_recurrent(l) {
                let conv_off = st_f32 as u32;
                st_f32 += (cfg.ssm_conv_kernel - 1) * qkv_dim;
                let s_off = st_f32 as u32;
                st_f32 += cfg.ssm_num_v_heads * d_k * d_v;
                layer_state_offs.push((0usize, conv_off, s_off));
            } else {
                let kv_idx = num_full_attn;
                num_full_attn += 1;
                layer_state_offs.push((kv_idx, 0u32, 0u32));
            }
        }

        let mut slabs = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_names = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_weights = Vec::with_capacity(cfg.num_hidden_layers);

        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            let slab_idx = slabs.len();
            let mut sb = SlabBuilder::new();
            for l in start..end {
                let p = format!("blk.{l}");
                let hc_attn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.hc_attn_norm.weight"))?;
                let hc_attn_down = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_attn_down_inject.weight"))?;
                let hc_attn_up = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_attn_up.weight"))?;

                let spec = if cfg.is_recurrent(l) {
                    let (_, state_conv_f32, state_s_f32) = layer_state_offs[l];
                    let ba_f32 = sb.push_f32_vec(&weights, &format!("{p}.ssm_beta_alpha.weight"))?;
                    VkQwen4Spec::DeltaNet {
                        qkv_gate: push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_qkv_gate.weight"))?,
                        beta_alpha_vec4: ba_f32 / 4,
                        ssm_out: push_matrix_auto(&mut sb, &weights, &format!("{p}.ssm_out.weight"))?,
                        ssm_conv1d_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_conv1d.weight"))?,
                        ssm_a_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_a"))?,
                        ssm_dt_bias_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_dt.bias"))?,
                        ssm_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_norm.weight"))?,
                        state_conv_f32,
                        state_s_f32,
                    }
                } else {
                    let (kv_buf_idx, _, _) = layer_state_offs[l];
                    let kv_k_q8 = 0u32;
                    let kv_k_sc = kv_q8_words as u32;
                    let kv_v_q8 = kv_k_sc + kv_sc_words as u32;
                    let kv_v_sc = kv_v_q8 + kv_q8_words as u32;
                    let q = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_q.weight"))?;
                    let k = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_k.weight"))?;
                    let v = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_v.weight"))?;
                    if k.had_log2 != q.had_log2 || v.had_log2 != q.had_log2 {
                        return Err(format!("mismatched had_log2 among {p}.attn_q/k/v.weight"));
                    }
                    let o = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_output.weight"))?;
                    VkQwen4Spec::FullAttn {
                        q,
                        k,
                        v,
                        o,
                        q_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.attn_q_norm.weight"))?,
                        k_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.attn_k_norm.weight"))?,
                        kv_buf_idx,
                        kv_k_q8,
                        kv_k_sc,
                        kv_v_q8,
                        kv_v_sc,
                    }
                };

                let hc_ffn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.hc_ffn_norm.weight"))?;
                let hc_ffn_down = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_ffn_down_inject.weight"))?;
                let hc_ffn_up = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_ffn_up.weight"))?;
                let router_f32 = sb.push_f32_vec(&weights, &format!("{p}.ffn_gate_inp.weight"))?;
                let sh_inp_f32 = sb.push_f32_vec(&weights, &format!("{p}.ffn_gate_inp_shexp.weight"))?;
                let shexp_gate = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_gate_shexp.weight"))?;
                let shexp_up = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_up_shexp.weight"))?;
                if shexp_up.had_log2 != shexp_gate.had_log2 {
                    return Err(format!("mismatched had_log2 between {p}.ffn_gate_shexp.weight and {p}.ffn_up_shexp.weight"));
                }
                let shexp_down = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_down_shexp.weight"))?;

                layers.push(VkQwen4Layer {
                    slab_idx,
                    hc_attn_norm_f32,
                    hc_attn_down,
                    hc_attn_up,
                    spec,
                    hc_ffn_norm_f32,
                    hc_ffn_down,
                    hc_ffn_up,
                    router_vec4: router_f32 / 4,
                    shexp_gate_inp_vec4: sh_inp_f32 / 4,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                });
                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                let exps_blob = format!("{p}.exps_q2g32");
                if weights.has_tensor(&exps_blob) {
                    let exps_had = weights.hadamard_log2(&exps_blob);
                    if exps_had != 0 && exps_had != 6 && exps_had != 7 {
                        return Err(format!("unsupported had_log2={exps_had} on '{exps_blob}'"));
                    }
                    if exps_had > 0 {
                        let blk = 1usize << exps_had;
                        if cfg.hidden_size % blk != 0 || cfg.moe_intermediate_size % blk != 0 {
                            return Err(format!(
                                "'{exps_blob}' had_log2={exps_had} incompatible with hs={} moe_inter={}",
                                cfg.hidden_size, cfg.moe_intermediate_size
                            ));
                        }
                    }
                    let g_bytes = q2_g32_total_bytes(cfg.moe_intermediate_size, cfg.hidden_size);
                    let u_bytes = g_bytes;
                    let d_bytes = q2_g32_total_bytes(cfg.hidden_size, cfg.moe_intermediate_size);
                    let g_sc_off = q2_g32_scales_offset(cfg.moe_intermediate_size, cfg.hidden_size);
                    let d_sc_off = q2_g32_scales_offset(cfg.hidden_size, cfg.moe_intermediate_size);
                    max_expert_bytes = max_expert_bytes.max(g_bytes + u_bytes + d_bytes);
                    expert_names.push(ExpertNames {
                        is_aegon_q2g32: true,
                        exps_had,
                        gate: g_name,
                        up: u_name,
                        down: d_name,
                        gate_ty: GgmlType::Q2K,
                        up_ty: GgmlType::Q2K,
                        down_ty: GgmlType::Q2K,
                        gate_bytes: g_bytes,
                        up_bytes: u_bytes,
                        down_bytes: d_bytes,
                        gate_sc_off: g_sc_off,
                        down_sc_off: d_sc_off,
                    });
                } else {
                    let inspect_exp = |name: &str| -> Result<(GgmlType, usize), String> {
                        match weights.expert_matrix(name, 0)? {
                            TensorView::Gguf { ggml_type, bytes, .. }
                                if ggml_type == GgmlType::Q2K || ggml_type == GgmlType::Q4K =>
                            {
                                Ok((ggml_type, bytes.len()))
                            }
                            TensorView::Gguf { ggml_type, .. } => {
                                Err(format!("Vulkan Qwen4 MoE unsupported expert quant {ggml_type:?} in {name}"))
                            }
                            _ => Err(format!("expected GGUF tensor for {name}")),
                        }
                    };
                    let (gate_ty, gate_bytes) = inspect_exp(&g_name)?;
                    let (up_ty, up_bytes) = inspect_exp(&u_name)?;
                    let (down_ty, down_bytes) = inspect_exp(&d_name)?;
                    max_expert_bytes = max_expert_bytes.max(gate_bytes + up_bytes + down_bytes);
                    expert_names.push(ExpertNames {
                        is_aegon_q2g32: false,
                        exps_had: 0,
                        gate: g_name,
                        up: u_name,
                        down: d_name,
                        gate_ty,
                        up_ty,
                        down_ty,
                        gate_bytes,
                        up_bytes,
                        down_bytes,
                        gate_sc_off: 0,
                        down_sc_off: 0,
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
            slabs.push(sb.upload(&vk)?);
            start = end;
        }

        let mut lm_sb = SlabBuilder::new();
        let output_hc_norm_f32 = lm_sb.push_f32_vec(&weights, "output_hc_norm.weight")?;
        let output_hc_down = push_matrix_auto(&mut lm_sb, &weights, "output_hc_down.weight")?;
        let output_hc_up = push_matrix_auto(&mut lm_sb, &weights, "output_hc_up.weight")?;
        let lm_slab = lm_sb.upload(&vk)?;
        let lm_name = if cfg.tie_word_embeddings { "token_embd.weight" } else { "output.weight" };
        let lm_chunks = build_lm_head_chunks_auto(&vk, &weights, lm_name)?;

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            vk,
            slabs,
            layers,
            expert_names,
            max_expert_bytes,
            ple_weights,
            lm_slab,
            output_hc_norm_f32,
            output_hc_down,
            output_hc_up,
            lm_chunks,
            state_total_f32: st_f32,
            num_full_attn,
            max_ctx,
        })
    }
}

impl Drop for Qwen4MoeVulkanModel {
    fn drop(&mut self) {
        for s in self.slabs.drain(..) {
            self.vk.free_buffer(s);
        }
        for c in self.lm_chunks.drain(..) {
            self.vk.free_buffer(c.slab);
        }
        let lm = std::mem::replace(
            &mut self.lm_slab,
            VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() },
        );
        if lm.buffer != 0 {
            self.vk.free_buffer(lm);
        }
    }
}

struct PleState {
    prev_tokens: [u32; 2],
    conv_hist: Vec<f32>,
    ring_pos: usize,
    state_len: usize,
    dilation: usize,
}

pub struct Qwen4MoeVulkanSession {
    pub model: Arc<Qwen4MoeVulkanModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pool: CpuPool,
    state_buf: VkBuf,
    kv_bufs: Vec<VkBuf>,
    act_buf: VkBuf,
    io_buf: VkBuf, // [h_streams(8192), router_logits(256), sh_dot(16), logits(vocab)]
    expert_cache: VkExpertLruCache,
    ple_state: Option<PleState>,
    // f32 offsets inside act_buf
    off_h_streams: u32,
    off_hc_norm: u32,
    off_hc_down_inj: u32,
    off_hc_down_act: u32,
    off_hc_inj: u32,
    off_hc_up: u32,
    off_mixed: u32,
    off_sublayer: u32,
    off_qkv_gate: u32,
    off_beta_alpha: u32,
    off_conv: u32,
    off_k: u32,
    off_v: u32,
    off_attn_out: u32,
    off_shexp_act: u32,
    off_shexp_up: u32,
    off_moe_acc: u32,
    off_exp_gate: u32,
    off_exp_up: u32,
    off_exp_act: u32,
    off_exp_down: u32,
    off_exp_w: u32,
    off_rot: u32,
    off_shexp_in_rot: u32,
    off_exp_in_rot: u32,
    io_router_f32: u32,
    io_shdot_f32: u32,
    io_exp_w_f32: u32,
    io_logits_f32: u32,
    profile: bool,
    prof_tokens: u64,
    prof_gpu_us: u64,
    prof_miss_us: u64,
    prof_ple_us: u64,
    // PLE CPU scratch
    h_streams_host: Vec<f32>,
    emb_tmp: Vec<f32>,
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
    pub logits: Vec<f32>,
}

unsafe impl Send for Qwen4MoeVulkanSession {}

impl Qwen4MoeVulkanSession {
    pub fn new(model: Arc<Qwen4MoeVulkanModel>, max_ctx: usize, num_threads: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let qkv_dim = cfg.ssm_qkv_dim();
        let inner = cfg.ssm_inner_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let sh_inter = cfg.shared_expert_intermediate_size;
        let moe_inter = cfg.moe_intermediate_size;

        let effective_ctx = max_ctx.min(model.max_ctx);
        let state_bytes = model.state_total_f32 * 4;
        let state_buf = model.vk.alloc_buffer(state_bytes.max(256), true)?;
        unsafe { ptr::write_bytes(state_buf.mapped, 0, state_bytes) };

        let kv_layer_bytes = 2 * (model.max_ctx * (kv_dim / 4) + model.max_ctx * (kv_dim / 64)) * 4;
        let mut kv_bufs = Vec::with_capacity(model.num_full_attn);
        for _ in 0..model.num_full_attn {
            let kb = model.vk.alloc_buffer(kv_layer_bytes.max(256), false)?;
            kv_bufs.push(kb);
        }

        let expert_cache = VkExpertLruCache::new(Arc::clone(&model.vk), model.max_expert_bytes)?;

        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_h_streams = cur; cur = align16(cur + hc_hs as u32);
        let off_hc_norm = cur; cur = align16(cur + hc_hs as u32);
        let off_hc_down_inj = cur; cur = align16(cur + (lr + cfg.hc_count) as u32);
        let off_hc_down_act = cur; cur = align16(cur + lr as u32);
        let off_exp_w = cur; cur = align16(cur + 16);
        let off_hc_inj = cur; cur = align16(cur + 16); // Guaranteed at off_exp_w + 16 for fused mode=5!
        let off_hc_up = cur; cur = align16(cur + hc_hs as u32);
        let off_mixed = cur; cur = align16(cur + hs as u32);
        let off_sublayer = cur; cur = align16(cur + hs as u32);
        let off_qkv_gate = cur; cur = align16(cur + (qkv_dim + inner).max(q_dim * 2) as u32);
        let off_beta_alpha = cur; cur = align16(cur + (2 * cfg.ssm_num_v_heads) as u32);
        let off_conv = cur; cur = align16(cur + qkv_dim.max(q_dim * 2) as u32);
        let off_k = cur; cur = align16(cur + kv_dim as u32);
        let off_v = cur; cur = align16(cur + kv_dim as u32);
        let off_attn_out = cur; cur = align16(cur + q_dim.max(inner) as u32);
        let off_shexp_act = cur; cur = align16(cur + sh_inter as u32);
        let off_shexp_up = cur; cur = align16(cur + sh_inter as u32);
        let off_moe_acc = cur; cur = align16(cur + hs as u32);
        let top_k = cfg.num_experts_per_tok;
        let off_exp_gate = cur; cur = align16(cur + (top_k * moe_inter) as u32);
        let off_exp_up = cur; cur = align16(cur + (top_k * moe_inter) as u32);
        let off_exp_act = cur; cur = align16(cur + (top_k * moe_inter) as u32);
        let off_exp_down = cur; cur = align16(cur + (top_k * hs) as u32);
        let max_rot = hc_hs.max(q_dim).max(inner).max(sh_inter).max(16);
        let off_rot = cur; cur = align16(cur + max_rot as u32);
        let off_shexp_in_rot = cur; cur = align16(cur + hs as u32);
        let off_exp_in_rot = cur; cur = align16(cur + hs as u32);

        let act_buf = model.vk.alloc_buffer(cur as usize * 4, false)?;

        let io_router_f32 = align16(hc_hs as u32);
        let io_shdot_f32 = align16(io_router_f32 + cfg.num_experts as u32);
        let io_exp_w_f32 = align16(io_shdot_f32 + 16);
        let io_logits_f32 = align16(io_exp_w_f32 + 16);
        let io_buf = model.vk.alloc_buffer((io_logits_f32 as usize + cfg.vocab_size) * 4, true)?;
        let profile = std::env::var("AEGON_PROFILE").map(|v| v == "1").unwrap_or(false);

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
            max_ctx: effective_ctx,
            pos: 0,
            pool: CpuPool::new(n_thr),
            state_buf,
            kv_bufs,
            act_buf,
            io_buf,
            expert_cache,
            ple_state,
            off_h_streams,
            off_hc_norm,
            off_hc_down_inj,
            off_hc_down_act,
            off_hc_inj,
            off_hc_up,
            off_mixed,
            off_sublayer,
            off_qkv_gate,
            off_beta_alpha,
            off_conv,
            off_k,
            off_v,
            off_attn_out,
            off_shexp_act,
            off_shexp_up,
            off_moe_acc,
            off_exp_gate,
            off_exp_up,
            off_exp_act,
            off_exp_down,
            off_exp_w,
            off_rot,
            off_shexp_in_rot,
            off_exp_in_rot,
            io_router_f32,
            io_shdot_f32,
            io_exp_w_f32,
            io_logits_f32,
            profile,
            prof_tokens: 0,
            prof_gpu_us: 0,
            prof_miss_us: 0,
            prof_ple_us: 0,
            h_streams_host: vec![0.0f32; hc_hs],
            emb_tmp: vec![0.0f32; hs],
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
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        unsafe { ptr::write_bytes(self.state_buf.mapped, 0, self.model.state_total_f32 * 4) };
        if let Some(ple) = &mut self.ple_state {
            ple.prev_tokens = [self.model.cfg.ple_eos_token_id; 2];
            ple.conv_hist.fill(0.0);
            ple.ring_pos = 0;
        }
    }

    fn record_hc_mix(
        &self,
        vk: &VkContext,
        slab: &VkBuf,
        norm_f32: u32,
        down: MatSlice,
        up: MatSlice,
        has_inject: bool,
    ) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let lr = cfg.hc_lowrank as u32;
        let eps = cfg.rms_norm_eps;

        vk.dispatch(
            &vk.p_rmsnorm,
            &[&self.act_buf, slab, &self.act_buf],
            &RmsNormPush { group_size: hs, x_off: self.off_h_streams, w_off: norm_f32, y_off: self.off_hc_norm, eps },
            hc, 1, 1,
        )?;
        vk.barrier();
        let down_x = if down.had_log2 > 0 {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_hc_norm, self.off_rot, down.cols, down.had_log2)?;
            vk.barrier();
            self.off_rot
        } else {
            self.off_hc_norm
        };
        vk.dispatch_mat_gemv(
            slab,
            &down,
            None,
            &self.act_buf,
            &self.act_buf,
            down_x / 4,
            self.off_hc_down_inj,
            1.0,
            0,
        )?;
        vk.barrier();
        let cnt0 = if has_inject { lr + hc } else { lr };
        vk.dispatch(
            &vk.p_hc_ops,
            &[&self.act_buf],
            &HcOpsPush {
                mode: 0, hs, hc, lr,
                a_off: self.off_hc_down_inj, b_off: self.off_hc_down_act,
                c_off: self.off_hc_inj, d_off: 0, alpha: 1.0,
            },
            (cnt0 + 63) / 64, 1, 1,
        )?;
        vk.barrier();
        let up_x = if up.had_log2 > 0 {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_hc_down_act, self.off_rot, up.cols, up.had_log2)?;
            vk.barrier();
            self.off_rot
        } else {
            self.off_hc_down_act
        };
        vk.dispatch_mat_gemv(
            slab,
            &up,
            None,
            &self.act_buf,
            &self.act_buf,
            up_x / 4,
            self.off_hc_up,
            1.0,
            0,
        )?;
        vk.barrier();
        vk.dispatch(
            &vk.p_hc_ops,
            &[&self.act_buf],
            &HcOpsPush {
                mode: 1, hs, hc, lr,
                a_off: self.off_hc_up, b_off: self.off_hc_norm,
                c_off: self.off_mixed, d_off: 0, alpha: 1.0,
            },
            (hs + 63) / 64, 1, 1,
        )?;
        vk.barrier();
        Ok(())
    }

    fn record_layer_trunk(&self, l: usize, pos: usize) -> Result<(), String> {
        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let layer = &m.layers[l];
        let slab = &m.slabs[layer.slab_idx];
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let hc_hs = cfg.hc_hidden_size() as u32;
        let qkv_dim = cfg.ssm_qkv_dim() as u32;
        let qk_dim = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = (cfg.num_attention_heads * cfg.head_dim) as u32;
        let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u32;
        let eps = cfg.rms_norm_eps;

        // 1. HC Attn mix
        self.record_hc_mix(vk, slab, layer.hc_attn_norm_f32, layer.hc_attn_down, layer.hc_attn_up, true)?;

        // 2. DeltaNet or Full GQA
        match &layer.spec {
            VkQwen4Spec::DeltaNet {
                qkv_gate, beta_alpha_vec4, ssm_out,
                ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                state_conv_f32, state_s_f32,
            } => {
                let in_x = if qkv_gate.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_rot, hs, qkv_gate.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_mixed
                };
                vk.dispatch_mat_gemv(
                    slab,
                    qkv_gate,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_qkv_gate,
                    1.0,
                    0,
                )?;
                vk.dispatch(
                    &vk.p_f32_gemv,
                    &[slab, &self.act_buf, &self.act_buf],
                    &F32GemvPush {
                        rows: 2 * n_vh, cols: hs,
                        w_vec4_off: *beta_alpha_vec4,
                        x_vec4_off: self.off_mixed / 4, y_f32_off: self.off_beta_alpha,
                    },
                    2 * n_vh, 1, 1,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_conv_silu,
                    &[&self.act_buf, slab, &self.state_buf, &self.act_buf],
                    &ConvSiluPush {
                        qkv_dim,
                        in_off: self.off_qkv_gate,
                        w_off: *ssm_conv1d_f32,
                        hist_off: *state_conv_f32,
                        out_off: self.off_conv,
                        batch: 1,
                    },
                    (qkv_dim + 63) / 64, 1, 1,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_deltanet,
                    &[&self.act_buf, slab, &self.state_buf, &self.act_buf],
                    &DeltaNetPush {
                        n_kh: cfg.ssm_num_k_heads as u32,
                        n_vh,
                        d_k: cfg.ssm_state_size as u32,
                        d_v: cfg.ssm_v_head_dim() as u32,
                        q_off: self.off_conv,
                        k_off: self.off_conv + qk_dim,
                        v_off: self.off_conv + 2 * qk_dim,
                        z_off: self.off_qkv_gate + qkv_dim,
                        alpha_off: self.off_beta_alpha + n_vh,
                        beta_off: self.off_beta_alpha,
                        ssm_a_off: *ssm_a_f32,
                        dt_bias_off: *ssm_dt_bias_f32,
                        ssm_norm_off: *ssm_norm_f32,
                        state_s_off: *state_s_f32,
                        y_off: self.off_attn_out,
                        use_sigmoid_gate: 1,
                        eps,
                        batch: 1,
                        qkv_stride: 0,
                        z_stride: 0,
                        ab_stride: 0,
                    },
                    n_vh, 1, 1,
                )?;
                vk.barrier();

                let out_x = if ssm_out.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, ssm_out.cols, ssm_out.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_attn_out
                };
                vk.dispatch_mat_gemv(
                    slab,
                    ssm_out,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    out_x / 4,
                    self.off_sublayer,
                    1.0,
                    0,
                )?;
                vk.barrier();
            }
            VkQwen4Spec::FullAttn { q, k, v, o, q_norm_f32, k_norm_f32, kv_buf_idx, kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc } => {
                let kvb = &self.kv_bufs[*kv_buf_idx];
                let in_x = if q.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_rot, hs, q.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_mixed
                };
                vk.dispatch_mat_gemv(
                    slab,
                    q,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_qkv_gate,
                    1.0,
                    0,
                )?;
                vk.dispatch_mat_gemv(
                    slab,
                    k,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_k,
                    1.0,
                    0,
                )?;
                vk.dispatch_mat_gemv(
                    slab,
                    v,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_v,
                    1.0,
                    0,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_qknorm_rope_q8,
                    &[&self.act_buf, slab, &self.act_buf, kvb],
                    &QkNormRopeQ8Push {
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv: cfg.num_key_value_heads as u32,
                        hd: cfg.head_dim as u32,
                        rope_angles: (cfg.rotary_dim / 2) as u32,
                        rope_pair_stride: (cfg.rotary_dim / 2) as u32,
                        rope_denom: cfg.rotary_dim as u32,
                        q_in_off: self.off_qkv_gate,
                        k_in_off: self.off_k,
                        v_in_off: self.off_v,
                        q_out_off: self.off_conv,
                        gate_out_off: self.off_conv + q_dim,
                        q_norm_off: *q_norm_f32,
                        k_norm_off: *k_norm_f32,
                        kv_k_q8_off: *kv_k_q8,
                        kv_k_sc_off: *kv_k_sc,
                        kv_v_q8_off: *kv_v_q8,
                        kv_v_sc_off: *kv_v_sc,
                        kv_slot: pos as u32,
                        kv_stride: kv_dim,
                        pos: pos as u32,
                        rope_theta: cfg.rope_theta,
                        eps,
                        norm_v: 0,
                    },
                    (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, 1, 1,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_attn_q8,
                    &[&self.act_buf, kvb, &self.act_buf, &self.act_buf],
                    &AttnQ8Push {
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv: cfg.num_key_value_heads as u32,
                        hd: cfg.head_dim as u32,
                        kv_stride: kv_dim,
                        kv_cap: self.max_ctx as u32,
                        is_sliding: 0,
                        start_pos: 0,
                        seq_len: (pos + 1) as u32,
                        q_off: self.off_conv,
                        k_q8_off: *kv_k_q8,
                        k_sc_off: *kv_k_sc,
                        v_q8_off: *kv_v_q8,
                        v_sc_off: *kv_v_sc,
                        gate_off: self.off_conv + q_dim,
                        out_off: self.off_attn_out,
                        scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                    },
                    cfg.num_attention_heads as u32, 1, 1,
                )?;
                vk.barrier();

                let o_x = if o.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, o.cols, o.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_attn_out
                };
                vk.dispatch_mat_gemv(
                    slab,
                    o,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    o_x / 4,
                    self.off_sublayer,
                    1.0,
                    0,
                )?;
                vk.barrier();
            }
        }

        // 3. Inject attn output into 4 HC streams
        vk.dispatch(
            &vk.p_hc_ops,
            &[&self.act_buf],
            &HcOpsPush {
                mode: 2, hs, hc, lr: 0,
                a_off: self.off_h_streams, b_off: self.off_sublayer,
                c_off: self.off_hc_inj, d_off: 0, alpha: 1.0,
            },
            (hc_hs + 63) / 64, 1, 1,
        )?;
        vk.barrier();

        // 4. HC FFN mix
        self.record_hc_mix(vk, slab, layer.hc_ffn_norm_f32, layer.hc_ffn_down, layer.hc_ffn_up, true)?;

        // 5. Router (exact F32 -> io_buf) + Shared Expert gate scalar (exact F32 -> io_buf),
        //    overlapped with ONE-TIME FWHT rotation of off_mixed for shared & routed experts!
        vk.dispatch(
            &vk.p_f32_gemv,
            &[slab, &self.act_buf, &self.io_buf],
            &F32GemvPush {
                rows: cfg.num_experts as u32, cols: hs,
                w_vec4_off: layer.router_vec4,
                x_vec4_off: self.off_mixed / 4, y_f32_off: self.io_router_f32,
            },
            cfg.num_experts as u32, 1, 1,
        )?;
        vk.dispatch(
            &vk.p_f32_gemv,
            &[slab, &self.act_buf, &self.io_buf],
            &F32GemvPush {
                rows: 1, cols: hs,
                w_vec4_off: layer.shexp_gate_inp_vec4,
                x_vec4_off: self.off_mixed / 4, y_f32_off: self.io_shdot_f32,
            },
            1, 1, 1,
        )?;
        let shexp_in_had = layer.shexp_gate.had_log2;
        let exps_had = m.expert_names[l].exps_had;
        if shexp_in_had > 0 {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_shexp_in_rot, hs, shexp_in_had)?;
        }
        if exps_had > 0 && exps_had != shexp_in_had {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_exp_in_rot, hs, exps_had)?;
        }
        Ok(())
    }

    /// Record Shared Expert MLP (if `run_shared`) + subset of routed experts selected by `mask`
    /// (`bit k == 1` runs expert `k`). Uses fused `vk_q2g32_gemv_glu` for `.aegon` Q2_G32 experts
    /// (cutting 1 full GPU barrier + SwiGLU dispatch + 8 `up` dispatches per layer!).
    fn record_experts_subset(
        &self,
        l: usize,
        run_shared: bool,
        mask: u16,
        exp_locs: &[(usize, usize)],
    ) -> Result<(), String> {
        let model = &self.model;
        let cfg = &model.cfg;
        let vk = &model.vk;
        let layer = &model.layers[l];
        let slab = &model.slabs[layer.slab_idx];
        let hs = cfg.hidden_size as u32;
        let top_k = cfg.num_experts_per_tok;
        let moe_inter = cfg.moe_intermediate_size as u32;
        let en = &model.expert_names[l];
        let gate_words = (en.gate_bytes / 4) as u32;
        let up_words = (en.up_bytes / 4) as u32;
        let p_gate = if en.gate_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };
        let p_up = if en.up_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };
        let p_down = if en.down_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };

        let shexp_in_had = layer.shexp_gate.had_log2;
        let shexp_in_off = if shexp_in_had > 0 { self.off_shexp_in_rot } else { self.off_mixed };
        let exp_in_off = if en.exps_had == 0 {
            self.off_mixed
        } else if en.exps_had == shexp_in_had {
            self.off_shexp_in_rot
        } else {
            self.off_exp_in_rot
        };

        // Wave 1: Shared Expert fused gate+up+SiLU + selected routed experts (fused Q2_G32 GLU or Q2K/Q4K gate+up)
        if run_shared {
            vk.dispatch_mat_gemv_glu(
                slab,
                &layer.shexp_gate,
                &layer.shexp_up,
                &self.act_buf,
                &self.act_buf,
                shexp_in_off / 4,
                self.off_shexp_act,
                self.off_shexp_up,
                0,
            )?;
        }
        for k in 0..top_k {
            if (mask & (1u16 << k)) == 0 {
                continue;
            }
            let (slab_idx, byte_off) = exp_locs[k];
            let eslab = &self.expert_cache.slabs[slab_idx];
            let base_w = (byte_off / 4) as u32;
            let k_off = (k as u32) * moe_inter;
            if en.is_aegon_q2g32 {
                let g_sc_w = (en.gate_sc_off / 4) as u32;
                vk.cmd_q2g32_gemv_glu(
                    eslab,
                    &self.act_buf,
                    &self.act_buf,
                    &Q2g32GemvGluPush {
                        rows: moe_inter, cols: hs,
                        g_qs_word_off: base_w, g_sc_word_off: base_w + g_sc_w,
                        u_qs_word_off: base_w + gate_words, u_sc_word_off: base_w + gate_words + g_sc_w,
                        x_vec4_off: exp_in_off / 4, y_f32_off: self.off_exp_act + k_off,
                        mode: 0,
                    },
                )?;
            } else {
                vk.dispatch(
                    p_gate,
                    &[eslab, &self.act_buf, &self.act_buf],
                    &Q2kGemvPush {
                        rows: moe_inter, cols: hs,
                        w_word_off: base_w, x_f32_off: self.off_mixed, y_f32_off: self.off_exp_gate + k_off, alpha: 1.0,
                    },
                    (moe_inter + 3) / 4, 1, 1,
                )?;
                vk.dispatch(
                    p_up,
                    &[eslab, &self.act_buf, &self.act_buf],
                    &Q2kGemvPush {
                        rows: moe_inter, cols: hs,
                        w_word_off: base_w + gate_words, x_f32_off: self.off_mixed, y_f32_off: self.off_exp_up + k_off, alpha: 1.0,
                    },
                    (moe_inter + 3) / 4, 1, 1,
                )?;
            }
        }
        vk.barrier();

        // Wave 2a: SwiGLU needed ONLY for non-.aegon GGUF Q2_K/Q4_K experts (already fused for Q2_G32!)
        if !en.is_aegon_q2g32 && mask != 0 {
            for k in 0..top_k {
                if (mask & (1u16 << k)) == 0 {
                    continue;
                }
                let k_off = (k as u32) * moe_inter;
                vk.dispatch(
                    &vk.p_act_mul,
                    &[&self.act_buf, &self.act_buf, &self.act_buf],
                    &ActMulPush { count: moe_inter, a_off: self.off_exp_gate + k_off, b_off: self.off_exp_up + k_off, d_off: self.off_exp_act + k_off, mode: 0, alpha: 1.0, b_stride: 0 },
                    (moe_inter + 63) / 64, 1, 1,
                )?;
            }
            vk.barrier();
        }

        // Wave 2b: In-place FWHT rotation for down-projection inputs (concurrently across shared + active experts!)
        let rot_shexp_down = run_shared && layer.shexp_down.had_log2 > 0;
        let rot_exps_down = en.is_aegon_q2g32 && en.exps_had > 0 && mask != 0;
        if rot_shexp_down || rot_exps_down {
            if rot_shexp_down {
                vk.cmd_fwht(
                    &self.act_buf,
                    &self.act_buf,
                    self.off_shexp_act,
                    self.off_shexp_act,
                    layer.shexp_down.cols,
                    layer.shexp_down.had_log2,
                )?;
            }
            if rot_exps_down {
                for k in 0..top_k {
                    if (mask & (1u16 << k)) == 0 {
                        continue;
                    }
                    let k_off = self.off_exp_act + (k as u32) * moe_inter;
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, k_off, k_off, moe_inter, en.exps_had)?;
                }
            }
            vk.barrier();
        }

        // Wave 3: Shared Expert down + selected routed experts down concurrently!
        if run_shared {
            vk.dispatch_mat_gemv(
                slab,
                &layer.shexp_down,
                None,
                &self.act_buf,
                &self.act_buf,
                self.off_shexp_act / 4,
                self.off_moe_acc,
                1.0,
                0,
            )?;
        }
        for k in 0..top_k {
            if (mask & (1u16 << k)) == 0 {
                continue;
            }
            let (slab_idx, byte_off) = exp_locs[k];
            let eslab = &self.expert_cache.slabs[slab_idx];
            let base_w = (byte_off / 4) as u32;
            if en.is_aegon_q2g32 {
                let d_sc_w = (en.down_sc_off / 4) as u32;
                let d_base = base_w + gate_words + up_words;
                vk.cmd_q2g32_gemv(
                    eslab,
                    &self.act_buf,
                    &self.act_buf,
                    &Q2g32GemvPush {
                        rows: hs, cols: moe_inter,
                        qs_word_off: d_base, sc_word_off: d_base + d_sc_w,
                        x_vec4_off: (self.off_exp_act + (k as u32) * moe_inter) / 4,
                        y_f32_off: self.off_exp_down + (k as u32) * hs,
                        alpha: 1.0,
                        add_to_y: 0,
                    },
                )?;
            } else {
                vk.dispatch(
                    p_down,
                    &[eslab, &self.act_buf, &self.act_buf],
                    &Q2kGemvPush {
                        rows: hs, cols: moe_inter,
                        w_word_off: base_w + gate_words + up_words,
                        x_f32_off: self.off_exp_act + (k as u32) * moe_inter,
                        y_f32_off: self.off_exp_down + (k as u32) * hs,
                        alpha: 1.0,
                    },
                    (hs + 3) / 4, 1, 1,
                )?;
            }
        }
        Ok(())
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
        let mut rows = [0usize; 32];
        for h in 0..h_per {
            rows[h] = ((mix_bi % cfg.ple_head_vocab_sizes[h]) + cfg.ple_head_offsets[h]) as usize;
        }
        for h in 0..h_per {
            let gh = h_per + h;
            rows[gh] = ((mix_tri % cfg.ple_head_vocab_sizes[gh]) + cfg.ple_head_offsets[gh]) as usize;
        }
        match model.weights.matrix("per_layer_token_embd.weight") {
            Ok(TensorView::Gguf { ggml_type, bytes, rows: n_rows, cols }) => {
                if let Ok(stride) = ggml_type.row_bytes(cols) {
                    for gh in 0..(2 * h_per) {
                        let r = rows[gh].min(n_rows - 1);
                        madvise_willneed(unsafe { bytes.as_ptr().add(r * stride) }, stride);
                    }
                }
            }
            Ok(TensorView::AegonQ4RowPacked { bytes, rows: n_rows, cols }) => {
                let stride = aegon_core::quant::q4_row_stride_bytes(cols);
                for gh in 0..(2 * h_per) {
                    let r = rows[gh].min(n_rows - 1);
                    madvise_willneed(unsafe { bytes.as_ptr().add(r * stride) }, stride);
                }
            }
            _ => {}
        }
        for gh in 0..(2 * h_per) {
            model.weights.lookup_row_f32(
                "per_layer_token_embd.weight",
                rows[gh],
                &mut self.ple_emb[gh * h_dim..(gh + 1) * h_dim],
            )?;
        }
        let emb_dim = self.ple_emb.len();
        quantize_act_q8_g32(&self.ple_emb, &mut self.act_q[..emb_dim], &mut self.act_sc[..emb_dim / 32], &mut self.act_sum[..emb_dim / 32]);
        let kp_v = model.weights.matrix(&ple_w.key_proj)?;
        gemv_view_pool(&self.pool, kp_v, &self.ple_emb, &self.act_q[..emb_dim], &self.act_sc[..emb_dim / 32], &self.act_sum[..emb_dim / 32], &mut self.ple_key);
        let vp_v = model.weights.matrix(&ple_w.value_proj)?;
        gemv_view_pool(&self.pool, vp_v, &self.ple_emb, &self.act_q[..emb_dim], &self.act_sc[..emb_dim / 32], &self.act_sum[..emb_dim / 32], &mut self.ple_val);
        group_rmsnorm(&self.ple_key, &ple_w.norm_key, hs, eps, &mut self.ple_key_n);
        group_rmsnorm(&self.h_streams_host, &ple_w.norm_query, hs, eps, &mut self.ple_query_n);
        let inv_sqrt_hs = 1.0 / (hs as f32).sqrt();
        for s in 0..hc {
            let off = s * hs;
            let mut dot = 0.0f32;
            for d in 0..hs { dot += self.ple_key_n[off + d] * self.ple_query_n[off + d]; }
            let g_raw = dot * inv_sqrt_hs;
            let g_sign = if g_raw > 0.0 { 1.0 } else if g_raw < 0.0 { -1.0 } else { 0.0 };
            let sig = sigmoid(g_raw.abs().max(1e-6).sqrt() * g_sign);
            for d in 0..hs { self.ple_gv[off + d] = sig * self.ple_val[d]; }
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
            self.h_streams_host[c] += self.ple_gv[c] + silu(conv);
        }
        ple_st.conv_hist[r0 * hc_hs..(r0 + 1) * hc_hs].copy_from_slice(&self.ple_gv_n);
        ple_st.ring_pos = (r0 + 1) % st_len;
        Ok(())
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let vk = &model.vk;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let top_k = cfg.num_experts_per_tok;
        let moe_inter = cfg.moe_intermediate_size as u32;

        // 1. Token embedding -> repeat across 4 HC streams -> io_buf[0..hc_hs]
        model.weights.lookup_row_f32("token_embd.weight", token_id as usize, &mut self.emb_tmp)?;
        for s in 0..hc {
            self.h_streams_host[s * hs..(s + 1) * hs].copy_from_slice(&self.emb_tmp);
        }
        unsafe {
            ptr::copy_nonoverlapping(self.h_streams_host.as_ptr() as *const u8, self.io_buf.mapped, hc_hs * 4);
        }

        let mut selected = [(0usize, 0.0f32); 16];
        let mut exp_locs = [(0usize, 0usize); 16];
        let mut stg_copies: Vec<(usize, usize, usize)> = Vec::with_capacity(top_k);
        let mut trunk_already_run = false;

        let overlap_enabled = std::env::var("AEGON_VK_MOE_OVERLAP")
            .map(|v| v != "0")
            .unwrap_or(true);
        let all_mask = ((1u32 << top_k) - 1) as u16;
        let _ = moe_inter;

        for l in 0..cfg.num_hidden_layers {
            if !trunk_already_run {
                if let Some(ple_w) = &model.ple_weights[l] {
                    let t_ple = std::time::Instant::now();
                    unsafe {
                        ptr::copy_nonoverlapping(self.io_buf.mapped as *const f32, self.h_streams_host.as_mut_ptr(), hc_hs);
                    }
                    self.run_ple_layer(token_id, ple_w)?;
                    unsafe {
                        ptr::copy_nonoverlapping(self.h_streams_host.as_ptr() as *const u8, self.io_buf.mapped, hc_hs * 4);
                    }
                    if self.profile { self.prof_ple_us += t_ple.elapsed().as_micros() as u64; }
                }
                let t_gpu = std::time::Instant::now();
                vk.begin_batch()?;
                vk.cmd_copy(&self.io_buf, 0, &self.act_buf, self.off_h_streams as usize * 4, hc_hs * 4);
                vk.barrier_transfer();
                self.record_layer_trunk(l, pos)?;
                vk.submit_and_wait()?;
                if self.profile { self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64; }
            }

            // Read back 256 router logits + 1 shared-expert gate scalar from io_buf
            let (sh_scale, top_slice) = {
                let r_slice = unsafe {
                    std::slice::from_raw_parts(
                        (self.io_buf.mapped as *const f32).add(self.io_router_f32 as usize),
                        cfg.num_experts,
                    )
                };
                let sh_dot = unsafe {
                    *(self.io_buf.mapped as *const f32).add(self.io_shdot_f32 as usize)
                };
                let max_r = r_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut probs = [0.0f32; 256];
                let mut sum_r = 0.0f32;
                for (i, &v) in r_slice.iter().enumerate() {
                    let e = (v - max_r).exp();
                    probs[i] = e;
                    sum_r += e;
                }
                let inv_r = 1.0 / sum_r;
                for k in 0..top_k {
                    selected[k] = (0, f32::NEG_INFINITY);
                }
                for (eid, &p_raw) in probs[..cfg.num_experts].iter().enumerate() {
                    let p = p_raw * inv_r;
                    if p > selected[top_k - 1].1 {
                        let mut ins = top_k - 1;
                        while ins > 0 && p > selected[ins - 1].1 {
                            selected[ins] = selected[ins - 1];
                            ins -= 1;
                        }
                        selected[ins] = (eid, p);
                    }
                }
                let top_sum: f32 = selected[..top_k].iter().map(|&(_, w)| w).sum();
                let inv_t = if top_sum > 0.0 { 1.0 / top_sum } else { 1.0 };
                for pair in &mut selected[..top_k] {
                    pair.1 *= inv_t;
                }
                (sigmoid(sh_dot), &selected[..top_k])
            };

            // Copy top_k router weights into io_buf for 1-dispatch GPU MoE reduction
            unsafe {
                let w_dst = (self.io_buf.mapped as *mut f32).add(self.io_exp_w_f32 as usize);
                for k in 0..top_k {
                    *w_dst.add(k) = top_slice[k].1;
                }
            }

            // Phase 1 (< 2 us): partition hits vs misses & trigger async UFS MADV_WILLNEED readahead!
            let en = &model.expert_names[l];
            let (hit_mask, miss_jobs, n_misses) = self.expert_cache.plan_resolve(
                &model.weights,
                l,
                en,
                top_slice,
                &mut exp_locs[..top_k],
                &mut stg_copies,
            )?;
            let miss_mask = all_mask & !hit_mask;

            if n_misses > 0 && overlap_enabled {
                // ASYNC OVERLAP: launch GPU Batch A (Shared Expert + all HIT experts) WHILE CPU
                // reads the 1-3 MISSED experts from UFS 4.0 into disjoint LRU slots in parallel!
                let t_gpu = std::time::Instant::now();
                vk.begin_batch()?;
                vk.cmd_copy(&self.io_buf, self.io_exp_w_f32 as usize * 4, &self.act_buf, self.off_exp_w as usize * 4, top_k * 4);
                vk.barrier_transfer();
                self.record_experts_subset(l, true, hit_mask, &exp_locs[..top_k])?;
                vk.submit_async()?;

                let t_miss = std::time::Instant::now();
                VkExpertLruCache::execute_miss_jobs(
                    &self.pool,
                    &miss_jobs[..n_misses],
                    en.gate_bytes,
                    en.up_bytes,
                    en.down_bytes,
                    en.is_aegon_q2g32,
                );
                if self.profile { self.prof_miss_us += t_miss.elapsed().as_micros() as u64; }

                vk.wait_fence()?;

                // GPU Batch B: upload staging (dGPU only) + run ONLY MISSED experts + reduce + inject + next trunk!
                vk.begin_batch()?;
                if !stg_copies.is_empty() {
                    let stride = self.expert_cache.slot_stride;
                    for &(soff, dst_slab, dst_off) in &stg_copies {
                        vk.cmd_copy(&self.expert_cache.staging, soff, &self.expert_cache.slabs[dst_slab], dst_off, stride);
                    }
                    vk.barrier_transfer();
                }
                self.record_experts_subset(l, false, miss_mask, &exp_locs[..top_k])?;
                vk.barrier();

                // Wave 4: ONE fused shared-expert scale + top_k MoE reduction + 4-stream HC injection!
                vk.dispatch(
                    &vk.p_hc_ops,
                    &[&self.act_buf],
                    &HcOpsPush {
                        mode: 5, hs: hs as u32, hc: hc as u32, lr: top_k as u32,
                        a_off: self.off_moe_acc, b_off: self.off_exp_down, c_off: self.off_exp_w, d_off: self.off_h_streams, alpha: sh_scale,
                    },
                    (hs as u32 + 63) / 64, 1, 1,
                )?;
                vk.barrier();

                let can_fuse_next = (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
                if can_fuse_next {
                    self.record_layer_trunk(l + 1, pos)?;
                    trunk_already_run = true;
                } else if l + 1 < cfg.num_hidden_layers {
                    vk.cmd_copy(&self.act_buf, self.off_h_streams as usize * 4, &self.io_buf, 0, hc_hs * 4);
                    trunk_already_run = false;
                } else if compute_logits {
                    self.record_hc_mix(vk, &model.lm_slab, model.output_hc_norm_f32, model.output_hc_down, model.output_hc_up, false)?;
                    for chunk in &model.lm_chunks {
                        vk.dispatch_mat_gemv(
                            &chunk.slab,
                            &chunk.mat,
                            None,
                            &self.act_buf,
                            &self.io_buf,
                            self.off_mixed / 4,
                            self.io_logits_f32 + chunk.row_start,
                            1.0,
                            0,
                        )?;
                    }
                    trunk_already_run = false;
                }
                vk.submit_and_wait()?;
                if self.profile { self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64; }
            } else {
                // Zero-miss fast path (or overlap disabled): ONE single GPU submission!
                if n_misses > 0 {
                    let t_miss = std::time::Instant::now();
                    VkExpertLruCache::execute_miss_jobs(
                        &self.pool,
                        &miss_jobs[..n_misses],
                        en.gate_bytes,
                        en.up_bytes,
                        en.down_bytes,
                        en.is_aegon_q2g32,
                    );
                    if self.profile { self.prof_miss_us += t_miss.elapsed().as_micros() as u64; }
                }

                let t_gpu = std::time::Instant::now();
                vk.begin_batch()?;
                vk.cmd_copy(&self.io_buf, self.io_exp_w_f32 as usize * 4, &self.act_buf, self.off_exp_w as usize * 4, top_k * 4);
                if !stg_copies.is_empty() {
                    let stride = self.expert_cache.slot_stride;
                    for &(soff, dst_slab, dst_off) in &stg_copies {
                        vk.cmd_copy(&self.expert_cache.staging, soff, &self.expert_cache.slabs[dst_slab], dst_off, stride);
                    }
                }
                vk.barrier_transfer();

                self.record_experts_subset(l, true, all_mask, &exp_locs[..top_k])?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_hc_ops,
                    &[&self.act_buf],
                    &HcOpsPush {
                        mode: 5, hs: hs as u32, hc: hc as u32, lr: top_k as u32,
                        a_off: self.off_moe_acc, b_off: self.off_exp_down, c_off: self.off_exp_w, d_off: self.off_h_streams, alpha: sh_scale,
                    },
                    (hs as u32 + 63) / 64, 1, 1,
                )?;
                vk.barrier();

                let can_fuse_next = (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
                if can_fuse_next {
                    self.record_layer_trunk(l + 1, pos)?;
                    trunk_already_run = true;
                } else if l + 1 < cfg.num_hidden_layers {
                    vk.cmd_copy(&self.act_buf, self.off_h_streams as usize * 4, &self.io_buf, 0, hc_hs * 4);
                    trunk_already_run = false;
                } else if compute_logits {
                    self.record_hc_mix(vk, &model.lm_slab, model.output_hc_norm_f32, model.output_hc_down, model.output_hc_up, false)?;
                    for chunk in &model.lm_chunks {
                        vk.dispatch_mat_gemv(
                            &chunk.slab,
                            &chunk.mat,
                            None,
                            &self.act_buf,
                            &self.io_buf,
                            self.off_mixed / 4,
                            self.io_logits_f32 + chunk.row_start,
                            1.0,
                            0,
                        )?;
                    }
                    trunk_already_run = false;
                }
                vk.submit_and_wait()?;
                if self.profile { self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64; }
            }
        }

        self.pos += 1;
        if self.profile {
            self.prof_tokens += 1;
        }
        if compute_logits {
            unsafe {
                let src = (self.io_buf.mapped as *const f32).add(self.io_logits_f32 as usize);
                ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
            }
        }
        Ok(())
    }
}

impl Drop for Qwen4MoeVulkanSession {
    fn drop(&mut self) {
        if self.profile && self.prof_tokens > 0 {
            let n = self.prof_tokens as f64;
            let tot_lru = (self.expert_cache.hits + self.expert_cache.misses).max(1) as f64;
            let hit_pct = 100.0 * (self.expert_cache.hits as f64) / tot_lru;
            eprintln!(
                "[Qwen4-VK Profile] tokens={} slots={} ({} MiB) | avg/tok: gpu={:.1}ms miss_io={:.1}ms ple={:.1}ms | LRU hit={:.1}% ({}/{})",
                self.prof_tokens,
                self.expert_cache.slots.len(),
                self.expert_cache.slabs.iter().map(|s| s.size).sum::<usize>() / (1024 * 1024),
                (self.prof_gpu_us as f64 / 1000.0) / n,
                (self.prof_miss_us as f64 / 1000.0) / n,
                (self.prof_ple_us as f64 / 1000.0) / n,
                hit_pct,
                self.expert_cache.hits,
                self.expert_cache.hits + self.expert_cache.misses,
            );
        }
        let vk = &self.model.vk;
        let z = || VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() };
        let b1 = std::mem::replace(&mut self.state_buf, z());
        let b2 = std::mem::replace(&mut self.act_buf, z());
        let b3 = std::mem::replace(&mut self.io_buf, z());
        if b1.buffer != 0 { vk.free_buffer(b1); }
        if b2.buffer != 0 { vk.free_buffer(b2); }
        if b3.buffer != 0 { vk.free_buffer(b3); }
        for kb in self.kv_bufs.drain(..) {
            if kb.buffer != 0 { vk.free_buffer(kb); }
        }
    }
}
