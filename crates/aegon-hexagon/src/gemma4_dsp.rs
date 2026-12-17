//! Persistent 4-HVX + 8 MB VTCM Hexagon v75 Gemma 4 E4B backend.
//!
//! Architecture:
//! - Active 42-layer trunk (~2.17 GB) is partitioned into 6 contiguous `rpcmem` slabs (7 layers / ~360 MB each),
//!   guaranteeing we stay safely inside Hexagon's 32-bit VA space AND matching the exact slab pattern for 35B MoE.
//! - Persistent `rpcmem` KV cache (~52 MB for 24 producer layers up to `max_ctx=2048`).
//! - Runs 7 complete Gemma 4 layers per FastRPC invocation (`6 * 62 us = 0.37 ms` total RPC overhead per token).
//! - Token embeddings (`embed`, `ple`) remain zero-copy mmap'd (6 KB/token random lookup); tied `lm_head` runs on
//!   persistent ARM64 `dotprod` CPU pool (or DSP).

use std::ffi::c_void;
use std::sync::Arc;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::quant::{
    q3_g32_hi1_offset, q3_g32_scales_offset, q4_g32_scales_offset, quantize_act_q8_g32,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::WeightSource;
use aegon_cpu::kernels::{gemv_view_pool, rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::fastrpc::{FastRpc, RemoteArg, RemoteBuf};
use crate::{
    MAT_DTYPE_Q3_G32, alloc_dsp_mat, copy_dsp_mat, mat_dtype_at, merge_group_had, pack_had_log2,
    pack_mat_dtype,
};

const MAX_SLAB_LAYERS: usize = 16;
const LAYERS_PER_SLAB: usize = 7; // 42 / 7 = 6 slabs (~360 MB each)

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LayerDesc {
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
}
const _: () = assert!(std::mem::size_of::<LayerDesc>() == 192);

#[repr(C)]
#[derive(Clone, Copy)]
struct SlabDesc {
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
    layers: [LayerDesc; MAX_SLAB_LAYERS],
}

struct RpcSlab {
    ptr: *mut u8,
    size: usize,
    dsp_va: u64,
    start_layer: usize,
    end_layer: usize,
    desc_template: SlabDesc,
}

unsafe impl Send for RpcSlab {}
unsafe impl Sync for RpcSlab {}

pub struct Gemma4HexagonModel {
    pub weights: WeightSource,
    pub cfg: Gemma4Config,
    pub tokenizer: AegonTokenizer,
    pub rpc: Arc<FastRpc>,
    pub dsp_handle: u64,
    pub vtcm_bytes: u64,
    pub dsp_threads: u32,
    pub power_vote_mask: u32,
    slabs: Vec<RpcSlab>,
    lm_head_ptr: *mut u8,
    lm_head_size: usize,
    lm_head_dsp_va: u64,
    lm_head_sc_off: u32,
    lm_head_hi_off: u32,
    lm_head_is_q3: bool,
    ple_mp_ptr: *mut u8,
    ple_mp_size: usize,
    ple_mp_dsp_va: u64,
    ple_mp_sc_off: u32,
    ple_mp_hi_off: u32,
    ple_mp_is_q3: bool,
    kv_total_bytes: usize,
    final_norm: Vec<f32>,
    ple_proj_norm: Vec<f32>,
    inv_freq_sliding: Vec<f32>,
    inv_freq_full: Vec<f32>,
}

unsafe impl Send for Gemma4HexagonModel {}
unsafe impl Sync for Gemma4HexagonModel {}

impl Gemma4HexagonModel {
    pub fn load(weights: WeightSource, dsp_dir: &str, max_ctx: usize) -> Result<Self, String> {
        let cfg = weights.load_gemma4_config()?;
        let tokenizer = weights.load_tokenizer()?;

        let rpc = Arc::new(FastRpc::load(Some(dsp_dir))?);
        rpc.enable_unsigned_pd()?;
        let uri = "file:///libaegon_dsp_skel.so?aegon_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
        let dsp_handle = rpc.open(uri)?;

        // Initialize 4-HVX persistent pool + 8 MB VTCM + Turbo power vote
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

        // Compute KV cache byte layout for all non-shared producer layers (0..first_kv_shared_layer)
        let first_shared = cfg.first_kv_shared_layer();
        let mut kv_offsets = Vec::with_capacity(first_shared);
        let mut kv_cursor = 0u64;
        for l in 0..first_shared {
            let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
            let cap = if is_sliding {
                (cfg.sliding_window + 32).min(max_ctx)
            } else {
                max_ctx
            };
            let hd = cfg.layer_head_dim(l);
            // Zero-shuffle native FP16 (uint16_t) head-major [n_kv][cap][hd] KV cache (2x smaller, 128B-aligned slots)
            let bytes = (cap * cfg.num_key_value_heads * hd * 2) as u64;
            kv_cursor = align_up(kv_cursor, DATA_ALIGN);
            let k_off = kv_cursor as u32;
            kv_cursor += bytes;
            kv_cursor = align_up(kv_cursor, DATA_ALIGN);
            let v_off = kv_cursor as u32;
            kv_cursor += bytes;
            kv_offsets.push((k_off, v_off, cap as u32));
        }
        let kv_total_bytes = align_up(kv_cursor, 4096) as usize;

        // Pack layers into contiguous rpcmem slabs of LAYERS_PER_SLAB layers each
        let mut slabs = Vec::new();
        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let mut end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            if start < first_shared && end > first_shared {
                end = first_shared;
            }
            // Pass 1: measure slab size
            let mut cursor = 0u64;
            let mut descs = [LayerDesc::default(); MAX_SLAB_LAYERS];

            let alloc_norm = |cur: &mut u64, name: &str| -> Result<(u32, usize), String> {
                let v = weights.read_f32_vec(name)?;
                let len = v.len() * 4;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len as u64;
                Ok((off, len))
            };
            for (li, l) in (start..end).enumerate() {
                let p = format!("l{l}");
                let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
                let shared = cfg.is_kv_shared(l);
                let kv_idx = cfg.kv_cache_layer(l);
                let hd = cfg.layer_head_dim(l);
                let q_dim = cfg.num_attention_heads * hd;
                let kv_dim = cfg.num_key_value_heads * hd;
                let (kv_k_off, kv_v_off, kv_cap) = kv_offsets[kv_idx];
                let scalar = weights.read_f32_vec(&format!("{p}.scalar"))?[0];

                let (in_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.in_norm"))?;
                let (post_attn_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.post_attn_norm"))?;
                let (pre_ffn_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.pre_ffn_norm"))?;
                let (post_ffn_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.post_ffn_norm"))?;
                let (post_ple_norm_off, _) = if cfg.hidden_size_per_layer_input > 0 {
                    alloc_norm(&mut cursor, &format!("{p}.post_ple_norm"))?
                } else {
                    (0, 0)
                };
                let (q_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.q_norm"))?;
                let (k_norm_off, _) = if !shared {
                    alloc_norm(&mut cursor, &format!("{p}.k_norm"))?
                } else {
                    (0, 0)
                };

                let mut q3_mask = 0u32;
                let mut mat_dtypes = 0u32;
                let mut had_log2_pack = 0u32;

                let q_name = format!("{p}.q");
                let (q_qs_off, q_hi_off, q_sc_off, q_dt, q_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &q_name, q_dim, cfg.hidden_size)?;
                if q_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 0; }
                pack_mat_dtype(&mut mat_dtypes, 0, q_dt);
                let mut qkv_had = q_had;

                let (k_qs_off, k_hi_off, k_sc_off, v_qs_off, v_hi_off, v_sc_off) = if !shared {
                    let k_name = format!("{p}.k");
                    let (ko, kh, ks, k_dt, k_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &k_name, kv_dim, cfg.hidden_size)?;
                    if k_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 1; }
                    pack_mat_dtype(&mut mat_dtypes, 1, k_dt);
                    qkv_had = merge_group_had(&format!("{p}.qkv"), &q_name, qkv_had, &k_name, k_had)?;

                    let v_name = format!("{p}.v");
                    let (vo, vh, vs, v_dt, v_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &v_name, kv_dim, cfg.hidden_size)?;
                    if v_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 2; }
                    pack_mat_dtype(&mut mat_dtypes, 2, v_dt);
                    qkv_had = merge_group_had(&format!("{p}.qkv"), &q_name, qkv_had, &v_name, v_had)?;
                    (ko, kh, ks, vo, vh, vs)
                } else {
                    (0, 0, 0, 0, 0, 0)
                };
                pack_had_log2(&mut had_log2_pack, 0, qkv_had);

                let (o_qs_off, o_hi_off, o_sc_off, o_dt, o_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &format!("{p}.o"), cfg.hidden_size, q_dim)?;
                if o_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 3; }
                pack_mat_dtype(&mut mat_dtypes, 3, o_dt);
                pack_had_log2(&mut had_log2_pack, 1, o_had);

                let layer_inter = cfg.layer_intermediate_size(l);
                let gate_name = format!("{p}.gate");
                let (gate_qs_off, gate_hi_off, gate_sc_off, gate_dt, gate_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &gate_name, layer_inter, cfg.hidden_size)?;
                if gate_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 4; }
                pack_mat_dtype(&mut mat_dtypes, 4, gate_dt);

                let up_name = format!("{p}.up");
                let (up_qs_off, up_hi_off, up_sc_off, up_dt, up_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &up_name, layer_inter, cfg.hidden_size)?;
                if up_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 5; }
                pack_mat_dtype(&mut mat_dtypes, 5, up_dt);
                let gu_had = merge_group_had(&format!("{p}.gu"), &gate_name, gate_had, &up_name, up_had)?;
                pack_had_log2(&mut had_log2_pack, 2, gu_had);

                let (down_qs_off, down_hi_off, down_sc_off, down_dt, down_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &format!("{p}.down"), cfg.hidden_size, layer_inter)?;
                if down_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 6; }
                pack_mat_dtype(&mut mat_dtypes, 6, down_dt);
                pack_had_log2(&mut had_log2_pack, 3, down_had);

                let (ple_gate_qs_off, ple_gate_hi_off, ple_gate_sc_off, ple_proj_qs_off, ple_proj_hi_off, ple_proj_sc_off) =
                    if cfg.hidden_size_per_layer_input > 0 {
                        let (pgo, pgh, pgs, pg_dt, pg_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.ple_gate"),
                            cfg.hidden_size_per_layer_input,
                            cfg.hidden_size,
                        )?;
                        if pg_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 7; }
                        pack_mat_dtype(&mut mat_dtypes, 7, pg_dt);
                        pack_had_log2(&mut had_log2_pack, 4, pg_had);

                        let (ppo, pph, pps, pp_dt, pp_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.ple_proj"),
                            cfg.hidden_size,
                            cfg.hidden_size_per_layer_input,
                        )?;
                        if pp_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 8; }
                        pack_mat_dtype(&mut mat_dtypes, 8, pp_dt);
                        pack_had_log2(&mut had_log2_pack, 5, pp_had);
                        (pgo, pgh, pgs, ppo, pph, pps)
                    } else {
                        (0, 0, 0, 0, 0, 0)
                    };

                descs[li] = LayerDesc {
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
                    q3_mask,
                    q_hi_off,
                    k_hi_off,
                    v_hi_off,
                    o_hi_off,
                    gate_hi_off,
                    up_hi_off,
                    down_hi_off,
                    ple_gate_hi_off,
                    ple_proj_hi_off,
                    mat_dtypes,
                    had_log2_pack,
                };
            }

            let slab_size = align_up(cursor, 4096) as usize;
            let ptr = rpc.alloc_rpcmem(slab_size)?;

            // Pass 2: copy / repack tensors into rpcmem slab
            let slab_slice = unsafe { std::slice::from_raw_parts_mut(ptr, slab_size) };
            let copy_norm = |buf: &mut [u8], name: &str, off: u32| -> Result<(), String> {
                let v = weights.read_f32_vec(name)?;
                let dst = &mut buf[off as usize..off as usize + v.len() * 4];
                for (i, &val) in v.iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            };
            for (li, l) in (start..end).enumerate() {
                let p = format!("l{l}");
                let d = &descs[li];
                let md = d.mat_dtypes;
                copy_norm(slab_slice, &format!("{p}.in_norm"), d.in_norm_off)?;
                copy_norm(slab_slice, &format!("{p}.post_attn_norm"), d.post_attn_norm_off)?;
                copy_norm(slab_slice, &format!("{p}.pre_ffn_norm"), d.pre_ffn_norm_off)?;
                copy_norm(slab_slice, &format!("{p}.post_ffn_norm"), d.post_ffn_norm_off)?;
                if cfg.hidden_size_per_layer_input > 0 {
                    copy_norm(slab_slice, &format!("{p}.post_ple_norm"), d.post_ple_norm_off)?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.ple_gate"), d.ple_gate_qs_off, mat_dtype_at(md, 7))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.ple_proj"), d.ple_proj_qs_off, mat_dtype_at(md, 8))?;
                }
                copy_norm(slab_slice, &format!("{p}.q_norm"), d.q_norm_off)?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.q"), d.q_qs_off, mat_dtype_at(md, 0))?;
                if d.is_kv_shared == 0 {
                    copy_norm(slab_slice, &format!("{p}.k_norm"), d.k_norm_off)?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.k"), d.k_qs_off, mat_dtype_at(md, 1))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.v"), d.v_qs_off, mat_dtype_at(md, 2))?;
                }
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.o"), d.o_qs_off, mat_dtype_at(md, 3))?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.gate"), d.gate_qs_off, mat_dtype_at(md, 4))?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.up"), d.up_qs_off, mat_dtype_at(md, 5))?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.down"), d.down_qs_off, mat_dtype_at(md, 6))?;
            }

            // Flush CPU writes once into DDR and statically map slab into DSP VA space (0 per-token cache flush!)
            let mut dsp_va = 0u64;
            if let Ok(fd) = rpc.to_fd(ptr) {
                let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: slab_size } }];
                let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                if let Ok(rva) = rpc.map_static(fd, ptr as u64, slab_size) {
                    if rva != 0 && rva <= u32::MAX as u64 {
                        dsp_va = rva;
                    } else if rva != 0 {
                        rpc.unmap_static(rva, slab_size);
                    }
                }
            }

            let desc_template = SlabDesc {
                num_layers: (end - start) as u32,
                pos: 0,
                hidden_size: cfg.hidden_size as u32,
                intermediate_size: cfg.layer_intermediate_size(start) as u32,
                num_heads: cfg.num_attention_heads as u32,
                num_kv_heads: cfg.num_key_value_heads as u32,
                ple_dim: cfg.hidden_size_per_layer_input as u32,
                rms_norm_eps: cfg.rms_norm_eps,
                slab_dsp_va: dsp_va as u32,
                kv_dsp_va: 0,
                sliding_window: cfg.sliding_window as u32,
                layers: descs,
            };
            slabs.push(RpcSlab {
                ptr,
                size: slab_size,
                dsp_va,
                start_layer: start,
                end_layer: end,
                desc_template,
            });
            start = end;
        }

        // Optionally offload tied `lm_head` (`embed`) into a static Hexagon slab (~377 MB for Gemma 4 E4B)
        // for 25 GB/s HVX logit projection instead of CPU! Falls back gracefully to CPU if DSP VA space is full.
        let mut lm_head_ptr = std::ptr::null_mut();
        let mut lm_head_size = 0usize;
        let mut lm_head_dsp_va = 0u64;
        let lm_head_is_q3 =
            cfg.hidden_size >= 512 && cfg.hidden_size % 512 == 0 && weights.is_q3_g32("embed");
        let (lm_head_hi_off, lm_head_sc_off) = if lm_head_is_q3 {
            (
                q3_g32_hi1_offset(cfg.vocab_size, cfg.hidden_size) as u32,
                q3_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32,
            )
        } else {
            (0u32, q4_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32)
        };
        if std::env::var_os("AEGON_CPU_LM_HEAD").is_none()
            && weights.hadamard_log2("embed") == 0
            && !weights.is_q2_g32("embed")
            && !weights.is_q2_g64("embed")
        {
            let sz_res = if lm_head_is_q3 {
                weights.q3_soa_size_bytes("embed")
            } else {
                weights.q4_soa_size_bytes("embed")
            };
            if let Ok(sz) = sz_res {
                let alloc_sz = align_up(sz as u64, 4096) as usize;
                if let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz) {
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr, sz) };
                    let ok = if lm_head_is_q3 {
                        weights.write_matrix_as_q3_soa("embed", slice).is_ok()
                    } else {
                        weights.write_matrix_as_q4_soa("embed", slice).is_ok()
                    };
                    if ok {
                        if let Ok(fd) = rpc.to_fd(ptr) {
                            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: alloc_sz } }];
                            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                            if let Ok(rva) = rpc.map_static(fd, ptr as u64, alloc_sz) {
                                if rva != 0 && rva <= u32::MAX as u64 {
                                    lm_head_ptr = ptr;
                                    lm_head_size = alloc_sz;
                                    lm_head_dsp_va = rva;
                                } else if rva != 0 {
                                    rpc.unmap_static(rva, alloc_sz);
                                    rpc.free_rpcmem(ptr);
                                } else {
                                    rpc.free_rpcmem(ptr);
                                }
                            } else {
                                rpc.free_rpcmem(ptr);
                            }
                        } else {
                            rpc.free_rpcmem(ptr);
                        }
                    } else {
                        rpc.free_rpcmem(ptr);
                    }
                }
            }
        }

        // Optionally offload `ple_model_proj` (~7-15 MB) into a static Hexagon slab for 32-token batched prefill!
        let mut ple_mp_ptr = std::ptr::null_mut();
        let mut ple_mp_size = 0usize;
        let mut ple_mp_dsp_va = 0u64;
        let ple_total_rows = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
        let ple_mp_is_q3 = ple_total_rows > 0
            && cfg.hidden_size >= 512
            && cfg.hidden_size % 512 == 0
            && weights.is_q3_g32("ple_model_proj");
        let (ple_mp_hi_off, ple_mp_sc_off) = if ple_total_rows > 0 {
            if ple_mp_is_q3 {
                (
                    q3_g32_hi1_offset(ple_total_rows, cfg.hidden_size) as u32,
                    q3_g32_scales_offset(ple_total_rows, cfg.hidden_size) as u32,
                )
            } else {
                (0u32, q4_g32_scales_offset(ple_total_rows, cfg.hidden_size) as u32)
            }
        } else {
            (0u32, 0u32)
        };
        if ple_total_rows > 0
            && weights.hadamard_log2("ple_model_proj") == 0
            && !weights.is_q2_g32("ple_model_proj")
            && !weights.is_q2_g64("ple_model_proj")
        {
            let sz_res = if ple_mp_is_q3 {
                weights.q3_soa_size_bytes("ple_model_proj")
            } else {
                weights.q4_soa_size_bytes("ple_model_proj")
            };
            if let Ok(sz) = sz_res {
                let alloc_sz = align_up(sz as u64, 4096) as usize;
                if let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz) {
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr, sz) };
                    let ok = if ple_mp_is_q3 {
                        weights.write_matrix_as_q3_soa("ple_model_proj", slice).is_ok()
                    } else {
                        weights.write_matrix_as_q4_soa("ple_model_proj", slice).is_ok()
                    };
                    if ok {
                        if let Ok(fd) = rpc.to_fd(ptr) {
                            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: alloc_sz } }];
                            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                            if let Ok(rva) = rpc.map_static(fd, ptr as u64, alloc_sz) {
                                if rva != 0 && rva <= u32::MAX as u64 {
                                    ple_mp_ptr = ptr;
                                    ple_mp_size = alloc_sz;
                                    ple_mp_dsp_va = rva;
                                } else {
                                    if rva != 0 {
                                        rpc.unmap_static(rva, alloc_sz);
                                    }
                                    rpc.free_rpcmem(ptr);
                                }
                            } else {
                                rpc.free_rpcmem(ptr);
                            }
                        } else {
                            rpc.free_rpcmem(ptr);
                        }
                    } else {
                        rpc.free_rpcmem(ptr);
                    }
                }
            }
        }

        let final_norm = weights.read_f32_vec("final_norm")?;
        let ple_proj_norm = if cfg.hidden_size_per_layer_input > 0 {
            weights.read_f32_vec("ple_proj_norm")?
        } else {
            Vec::new()
        };

        let half_s = cfg.head_dim / 2;
        let inv_freq_sliding: Vec<f32> = (0..half_s)
            .map(|k| 1.0 / cfg.rope_theta_sliding.powf((2 * k) as f32 / cfg.head_dim as f32))
            .collect();
        let half_f = cfg.global_head_dim / 2;
        let rope_angles = ((cfg.partial_rotary_factor_full * cfg.global_head_dim as f32) / 2.0) as usize;
        let inv_freq_full: Vec<f32> = (0..half_f)
            .map(|k| {
                if k < rope_angles {
                    1.0 / cfg.rope_theta_full.powf((2 * k) as f32 / cfg.global_head_dim as f32)
                } else {
                    0.0
                }
            })
            .collect();

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            rpc,
            dsp_handle,
            vtcm_bytes: init_out[1],
            dsp_threads: init_out[2] as u32,
            power_vote_mask: init_out[3] as u32,
            slabs,
            lm_head_ptr,
            lm_head_size,
            lm_head_dsp_va,
            lm_head_sc_off,
            lm_head_hi_off,
            lm_head_is_q3,
            ple_mp_ptr,
            ple_mp_size,
            ple_mp_dsp_va,
            ple_mp_sc_off,
            ple_mp_hi_off,
            ple_mp_is_q3,
            kv_total_bytes,
            final_norm,
            ple_proj_norm,
            inv_freq_sliding,
            inv_freq_full,
        })
    }

    fn invoke_dsp_mat(
        &self,
        dsp_va: u64,
        is_q3: bool,
        hi_off: u32,
        sc_off: u32,
        rows: usize,
        cols: usize,
        batch: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), String> {
        let mut dummy_mat = 0u32;
        let mut stats = [0u64; 4];
        if is_q3 {
            let params = [
                rows as u32,
                cols as u32,
                hi_off,
                sc_off,
                batch as u32,
                1u32,
                dsp_va as u32,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: batch * cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: batch * rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 19, 3, 2, &mut args)
        } else if batch == 1 {
            let params = [rows as u32, cols as u32, sc_off, 1u32, dsp_va as u32];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 3, 3, 2, &mut args)
        } else {
            let params = [rows as u32, cols as u32, sc_off, batch as u32, dsp_va as u32, 0u32];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: batch * cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: batch * rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 10, 3, 2, &mut args)
        }
    }
}

impl Drop for Gemma4HexagonModel {
    fn drop(&mut self) {
        if self.ple_mp_dsp_va != 0 {
            self.rpc.unmap_static(self.ple_mp_dsp_va, self.ple_mp_size);
        }
        if !self.ple_mp_ptr.is_null() {
            self.rpc.free_rpcmem(self.ple_mp_ptr);
        }
        if self.lm_head_dsp_va != 0 {
            self.rpc.unmap_static(self.lm_head_dsp_va, self.lm_head_size);
        }
        if !self.lm_head_ptr.is_null() {
            self.rpc.free_rpcmem(self.lm_head_ptr);
        }
        for slab in &self.slabs {
            if slab.dsp_va != 0 {
                self.rpc.unmap_static(slab.dsp_va, slab.size);
            }
            self.rpc.free_rpcmem(slab.ptr);
        }
        self.rpc.close(self.dsp_handle);
    }
}

pub struct Gemma4HexagonSession {
    pub model: Arc<Gemma4HexagonModel>,
    pub max_ctx: usize,
    pub pos: usize,
    kv_ptr: *mut u8,
    kv_size: usize,
    kv_dsp_va: u64,
    cpu_pool: CpuPool,
    h: Vec<f32>,
    h_out: Vec<f32>,
    norm_buf: Vec<f32>,
    ple_tok: Vec<f32>,
    ple_all: Vec<f32>,
    ple_tmp_norm: Vec<f32>,
    aux_buf: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    verify_h_in: Vec<f32>,
    verify_h_out: Vec<f32>,
    verify_norm: Vec<f32>,
    verify_ple_tok: Vec<f32>,
    verify_ple_all: Vec<f32>,
    verify_aux: Vec<f32>,
    logits_batch: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Gemma4HexagonSession {
    pub fn new(model: Arc<Gemma4HexagonModel>, max_ctx: usize, cpu_threads: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let kv_size = model.kv_total_bytes;
        let kv_ptr = model.rpc.alloc_rpcmem(kv_size)?;
        unsafe { std::ptr::write_bytes(kv_ptr, 0, kv_size) };

        let mut kv_dsp_va = 0u64;
        if let Ok(fd) = model.rpc.to_fd(kv_ptr) {
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: kv_ptr.cast(), n_len: kv_size } }];
            let _ = model.rpc.invoke(model.dsp_handle, 6, 1, 0, &mut sync_args);
            if let Ok(rva) = model.rpc.map_static(fd, kv_ptr as u64, kv_size) {
                if rva != 0 && rva <= u32::MAX as u64 {
                    kv_dsp_va = rva;
                } else if rva != 0 {
                    model.rpc.unmap_static(rva, kv_size);
                }
            }
        }

        let n_thr = if cpu_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
        } else {
            cpu_threads
        };
        let hs = cfg.hidden_size;
        let ple_total = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;

        Ok(Self {
            max_ctx,
            pos: 0,
            kv_ptr,
            kv_size,
            kv_dsp_va,
            cpu_pool: CpuPool::new(n_thr),
            h: vec![0.0f32; hs],
            h_out: vec![0.0f32; hs],
            norm_buf: vec![0.0f32; hs],
            ple_tok: vec![0.0f32; ple_total],
            ple_all: vec![0.0f32; ple_total],
            ple_tmp_norm: vec![0.0f32; cfg.hidden_size_per_layer_input],
            aux_buf: vec![0.0f32; 768 + MAX_SLAB_LAYERS * cfg.hidden_size_per_layer_input],
            act_q: vec![0i8; hs],
            act_sc: vec![0.0f32; hs / 32],
            act_sum: vec![0i32; hs / 32],
            verify_h_in: Vec::new(),
            verify_h_out: Vec::new(),
            verify_norm: Vec::new(),
            verify_ple_tok: Vec::new(),
            verify_ple_all: Vec::new(),
            verify_aux: Vec::new(),
            logits_batch: Vec::new(),
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Returns whether speculative verification of `batch_len` (1..=4) tokens can roll back cleanly in O(1)
    /// without overwriting live sliding-window KV slots.
    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        if batch_len < 1 || batch_len > 4 || self.pos + batch_len > self.max_ctx {
            return false;
        }
        let sw = self.model.cfg.sliding_window;
        if sw == 0 {
            return true;
        }
        let cap = (sw + 32).min(self.max_ctx);
        self.pos + batch_len <= cap || cap >= sw + batch_len
    }

    /// Batched speculative verification for Gemma 4 (`1..=4` tokens) on Hexagon v75 4-HVX + 8 MB VTCM!
    /// Evaluates ALL slabs (including KV-shared layers) via Method 13 + batched `ple_model_proj` & `lm_head`
    /// via Method 10, reading every Q4 weight row from LPDDR5X EXACTLY ONCE across all `B` tokens.
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        let b = tokens.len();
        if b < 1 || b > 4 {
            return Err("Gemma4 forward_verify_batch expects 1..=4 tokens".into());
        }
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }

        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_total = cfg.num_hidden_layers * ple_dim;

        // Lazily allocate reusable verify buffers once (0 extra RAM when AEGON_SPECULATIVE=0, 0 per-step allocs!)
        if self.verify_h_in.len() < 4 * hs {
            self.verify_h_in.resize(4 * hs, 0.0f32);
            self.verify_h_out.resize(4 * hs, 0.0f32);
            self.verify_norm.resize(4 * hs, 0.0f32);
            self.verify_aux.resize(4 * (768 + MAX_SLAB_LAYERS * ple_dim), 0.0f32);
            self.logits_batch.resize(4 * vocab, 0.0f32);
            if ple_dim > 0 {
                self.verify_ple_tok.resize(4 * ple_total, 0.0f32);
                self.verify_ple_all.resize(4 * ple_total, 0.0f32);
            }
        }

        let embed_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt();
        let mp_scale = (hs as f32).powf(-0.5);
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

        // 1. Token embeddings + PLE token lookups for all `b` tokens
        for t in 0..b {
            let tok = tokens[t] as usize;
            let ht = &mut self.verify_h_in[t * hs..(t + 1) * hs];
            model.weights.lookup_row_f32("embed", tok, ht)?;
            for v in ht.iter_mut() {
                *v *= embed_scale;
            }
            if ple_dim > 0 {
                let pt = &mut self.verify_ple_tok[t * ple_total..(t + 1) * ple_total];
                model.weights.lookup_row_f32("ple", tok, pt)?;
                for v in pt.iter_mut() {
                    *v *= tok_scale;
                }
            }
        }

        // 2. Batched `ple_model_proj` across all `b` tokens (1 DSP Method 10 call when mapped!)
        if ple_dim > 0 {
            if model.ple_mp_dsp_va != 0 {
                model.invoke_dsp_mat(
                    model.ple_mp_dsp_va,
                    model.ple_mp_is_q3,
                    model.ple_mp_hi_off,
                    model.ple_mp_sc_off,
                    ple_total,
                    hs,
                    b,
                    &self.verify_h_in,
                    &mut self.verify_ple_all,
                )?;
            } else {
                let ple_mp_view = model.weights.matrix("ple_model_proj")?;
                for t in 0..b {
                    let ht = &self.verify_h_in[t * hs..(t + 1) * hs];
                    quantize_act_q8_g32(ht, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                    gemv_view_pool(
                        &self.cpu_pool,
                        ple_mp_view,
                        ht,
                        &self.act_q,
                        &self.act_sc,
                        &self.act_sum,
                        &mut self.verify_ple_all[t * ple_total..(t + 1) * ple_total],
                    );
                }
            }
            for t in 0..b {
                let base = t * ple_total;
                for l in 0..cfg.num_hidden_layers {
                    let sl = &mut self.verify_ple_all[base + l * ple_dim..base + (l + 1) * ple_dim];
                    for v in sl.iter_mut() {
                        *v *= mp_scale;
                    }
                    rmsnorm(sl, &model.ple_proj_norm, cfg.rms_norm_eps, &mut self.ple_tmp_norm);
                    let tok_s = &self.verify_ple_tok[base + l * ple_dim..base + (l + 1) * ple_dim];
                    for i in 0..ple_dim {
                        sl[i] = (self.ple_tmp_norm[i] + tok_s[i]) * inv_sqrt2;
                    }
                }
            }
        }

        // 3. Pack RoPE cos/sin for all `b` tokens: [cos_s(b*128), sin_s(b*128), cos_f(b*256), sin_f(b*256)]
        let off_cos_s = 0usize;
        let off_sin_s = b * 128;
        let off_cos_f = b * 256;
        let off_sin_f = b * 512;
        let off_ple_slab = b * 768;
        for t in 0..b {
            let pos_f = (pos0 + t) as f32;
            for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                let ang = pos_f * inv_f;
                self.verify_aux[off_cos_s + t * 128 + i] = ang.cos();
                self.verify_aux[off_sin_s + t * 128 + i] = ang.sin();
            }
            for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                let ang = pos_f * inv_f;
                self.verify_aux[off_cos_f + t * 256 + i] = ang.cos();
                self.verify_aux[off_sin_f + t * 256 + i] = ang.sin();
            }
        }

        // 4. Execute ALL slabs (producer + KV-shared!) via Method 13 so EVERY token 0..b has exact final hidden state!
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 11];
        for slab in &model.slabs {
            let mut sd = slab.desc_template;
            sd.pos = pos0 as u32;
            sd.kv_dsp_va = self.kv_dsp_va as u32;
            let n_l = slab.end_layer - slab.start_layer;
            sd.num_layers = n_l as u32;

            let mut aux_f32_len = off_ple_slab;
            if ple_dim > 0 {
                for li in 0..n_l {
                    let l = slab.start_layer + li;
                    for t in 0..b {
                        let src = &self.verify_ple_all[t * ple_total + l * ple_dim..t * ple_total + (l + 1) * ple_dim];
                        let dst_off = off_ple_slab + (li * b + t) * ple_dim;
                        self.verify_aux[dst_off..dst_off + ple_dim].copy_from_slice(src);
                    }
                }
                aux_f32_len += n_l * b * ple_dim;
            }

            let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                ((&mut dummy_in as *mut u32).cast(), 4usize)
            } else {
                (slab.ptr.cast(), slab.size)
            };
            let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                ((&mut dummy_out as *mut u32).cast(), 4usize)
            } else {
                (self.kv_ptr.cast(), self.kv_size)
            };

            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                RemoteArg { buf: RemoteBuf { pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(), n_len: std::mem::size_of::<SlabDesc>() } },
                RemoteArg { buf: RemoteBuf { pv: self.verify_aux.as_ptr() as *mut c_void, n_len: aux_f32_len * 4 } },
                RemoteArg { buf: RemoteBuf { pv: self.verify_h_in.as_ptr() as *mut c_void, n_len: b * hs * 4 } },
                RemoteArg { buf: RemoteBuf { pv: self.verify_h_out.as_mut_ptr().cast(), n_len: b * hs * 4 } },
                RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            model.rpc.invoke(model.dsp_handle, 13, 4, 3, &mut args)?;
            self.verify_h_in[..b * hs].copy_from_slice(&self.verify_h_out[..b * hs]);
        }

        // 5. Final RMSNorm on all `b` tokens + ONE batched `lm_head` Method 10 call + logit softcapping
        for t in 0..b {
            rmsnorm(
                &self.verify_h_in[t * hs..(t + 1) * hs],
                &model.final_norm,
                cfg.rms_norm_eps,
                &mut self.verify_norm[t * hs..(t + 1) * hs],
            );
        }

        if model.lm_head_dsp_va != 0 {
            model.invoke_dsp_mat(
                model.lm_head_dsp_va,
                model.lm_head_is_q3,
                model.lm_head_hi_off,
                model.lm_head_sc_off,
                vocab,
                hs,
                b,
                &self.verify_norm,
                &mut self.logits_batch,
            )?;
        } else {
            let embed_view = model.weights.matrix("embed")?;
            for t in 0..b {
                let nt = &self.verify_norm[t * hs..(t + 1) * hs];
                quantize_act_q8_g32(nt, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                gemv_view_pool(
                    &self.cpu_pool,
                    embed_view,
                    nt,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.logits_batch[t * vocab..(t + 1) * vocab],
                );
            }
        }

        if out_logits.len() < b {
            out_logits.resize_with(b, || vec![0.0f32; vocab]);
        }
        for t in 0..b {
            if out_logits[t].len() != vocab {
                out_logits[t].resize(vocab, 0.0f32);
            }
            out_logits[t].copy_from_slice(&self.logits_batch[t * vocab..(t + 1) * vocab]);
            if cfg.final_logit_softcapping > 0.0 {
                let cap = cfg.final_logit_softcapping;
                let inv_cap = 1.0 / cap;
                for v in &mut out_logits[t] {
                    let x = *v * inv_cap;
                    let th = if x >= 4.97 {
                        1.0
                    } else if x <= -4.97 {
                        -1.0
                    } else {
                        let x2 = x * x;
                        x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))
                            / (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)))
                    };
                    *v = cap * th;
                }
            }
        }

        self.pos += b;
        Ok(())
    }

    /// O(1) zero-copy rollback for Gemma 4 Hexagon speculative verification!
    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        debug_assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
        self.pos = self.pos - batch_len + keep_tokens;
        Ok(())
    }

    /// Batched 4-HVX + 8 MB VTCM prefill (`B = 32` tokens per slab pass via DSP Method 13!).
    /// Streams every Q4 weight matrix from LPDDR5X ONCE per B prompt tokens and skips KV-shared
    /// layers for all non-final prompt tokens (100% mathematically exact!).
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.len() <= 1 {
            for (i, &tok) in tokens.iter().enumerate() {
                self.forward_token(tok, i + 1 == tokens.len())?;
            }
            return Ok(());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_total = cfg.num_hidden_layers * ple_dim;
        let first_shared = cfg.first_kv_shared_layer();
        let prefill_b: usize = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32usize)
            .clamp(1, 32);

        let mut h_in_b = vec![0.0f32; prefill_b * hs];
        let mut h_out_b = vec![0.0f32; prefill_b * hs];
        let mut ple_tok_b = vec![0.0f32; if ple_dim > 0 { prefill_b * ple_total } else { 0 }];
        let mut ple_all_b = vec![0.0f32; if ple_dim > 0 { prefill_b * ple_total } else { 0 }];
        let mut aux_b = vec![0.0f32; prefill_b * (768 + MAX_SLAB_LAYERS * ple_dim)];
        let mut tmp_norm = vec![0.0f32; ple_dim];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 11];

        let embed_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt();
        let mp_scale = (hs as f32).powf(-0.5);
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

        let mut offset = 0usize;
        while offset < tokens.len() {
            let b = (tokens.len() - offset).min(prefill_b);
            let pos0 = self.pos;
            if pos0 + b > self.max_ctx {
                return Err("context length exceeded".into());
            }
            let is_final = offset + b == tokens.len();

            // 1. Lookup embeddings (+ PLE token rows) for all `b` tokens
            for t in 0..b {
                let tok = tokens[offset + t] as usize;
                let ht = &mut h_in_b[t * hs..(t + 1) * hs];
                model.weights.lookup_row_f32("embed", tok, ht)?;
                for v in ht.iter_mut() {
                    *v *= embed_scale;
                }
                if ple_dim > 0 {
                    let pt = &mut ple_tok_b[t * ple_total..(t + 1) * ple_total];
                    model.weights.lookup_row_f32("ple", tok, pt)?;
                    for v in pt.iter_mut() {
                        *v *= tok_scale;
                    }
                }
            }

            // 2. Batched `ple_model_proj` across all `b` tokens (1 DSP Method 10 call when mapped!)
            if ple_dim > 0 {
                if model.ple_mp_dsp_va != 0 {
                    model.invoke_dsp_mat(
                        model.ple_mp_dsp_va,
                        model.ple_mp_is_q3,
                        model.ple_mp_hi_off,
                        model.ple_mp_sc_off,
                        ple_total,
                        hs,
                        b,
                        &h_in_b,
                        &mut ple_all_b,
                    )?;
                } else {
                    let ple_mp_view = model.weights.matrix("ple_model_proj")?;
                    for t in 0..b {
                        let ht = &h_in_b[t * hs..(t + 1) * hs];
                        quantize_act_q8_g32(ht, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                        gemv_view_pool(
                            &self.cpu_pool,
                            ple_mp_view,
                            ht,
                            &self.act_q,
                            &self.act_sc,
                            &self.act_sum,
                            &mut ple_all_b[t * ple_total..(t + 1) * ple_total],
                        );
                    }
                }
                for t in 0..b {
                    let base = t * ple_total;
                    for l in 0..cfg.num_hidden_layers {
                        let sl = &mut ple_all_b[base + l * ple_dim..base + (l + 1) * ple_dim];
                        for v in sl.iter_mut() {
                            *v *= mp_scale;
                        }
                        rmsnorm(sl, &model.ple_proj_norm, cfg.rms_norm_eps, &mut tmp_norm);
                        let tok_s = &ple_tok_b[base + l * ple_dim..base + (l + 1) * ple_dim];
                        for i in 0..ple_dim {
                            sl[i] = (tmp_norm[i] + tok_s[i]) * inv_sqrt2;
                        }
                    }
                }
            }

            // 3. Pack RoPE cos/sin for all `b` tokens: [cos_s(b*128), sin_s(b*128), cos_f(b*256), sin_f(b*256)]
            let off_cos_s = 0usize;
            let off_sin_s = b * 128;
            let off_cos_f = b * 256;
            let off_sin_f = b * 512;
            let off_ple_slab = b * 768;
            for t in 0..b {
                let pos_f = (pos0 + t) as f32;
                for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    aux_b[off_cos_s + t * 128 + i] = ang.cos();
                    aux_b[off_sin_s + t * 128 + i] = ang.sin();
                }
                for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    aux_b[off_cos_f + t * 256 + i] = ang.cos();
                    aux_b[off_sin_f + t * 256 + i] = ang.sin();
                }
            }

            // 4. Execute all KV-producer slabs (0..first_shared) in batched Method 13!
            for slab in &model.slabs {
                if slab.start_layer >= first_shared {
                    break;
                }
                let mut sd = slab.desc_template;
                sd.pos = pos0 as u32;
                sd.kv_dsp_va = self.kv_dsp_va as u32;
                let active_end = slab.end_layer.min(first_shared);
                let n_l = active_end - slab.start_layer;
                sd.num_layers = n_l as u32;

                let mut aux_f32_len = off_ple_slab;
                if ple_dim > 0 {
                    // Layout [li][t][ple_dim] so each layer's PLE is contiguous across all `b` tokens!
                    for li in 0..n_l {
                        let l = slab.start_layer + li;
                        for t in 0..b {
                            let src = &ple_all_b[t * ple_total + l * ple_dim..t * ple_total + (l + 1) * ple_dim];
                            let dst_off = off_ple_slab + (li * b + t) * ple_dim;
                            aux_b[dst_off..dst_off + ple_dim].copy_from_slice(src);
                        }
                    }
                    aux_f32_len += n_l * b * ple_dim;
                }

                let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                    ((&mut dummy_in as *mut u32).cast(), 4usize)
                } else {
                    (slab.ptr.cast(), slab.size)
                };
                let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                    ((&mut dummy_out as *mut u32).cast(), 4usize)
                } else {
                    (self.kv_ptr.cast(), self.kv_size)
                };

                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                    RemoteArg { buf: RemoteBuf { pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(), n_len: std::mem::size_of::<SlabDesc>() } },
                    RemoteArg { buf: RemoteBuf { pv: aux_b.as_ptr() as *mut c_void, n_len: aux_f32_len * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: h_in_b.as_ptr() as *mut c_void, n_len: b * hs * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: h_out_b.as_mut_ptr().cast(), n_len: b * hs * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                model.rpc.invoke(model.dsp_handle, 13, 4, 3, &mut args)?;
                h_in_b[..b * hs].copy_from_slice(&h_out_b[..b * hs]);
            }

            // 5. On the final chunk, run KV-shared layers ONLY for the final token (b - 1), then lm_head!
            if is_final {
                let last_t = b - 1;
                let last_pos = pos0 + last_t;
                self.h.copy_from_slice(&h_in_b[last_t * hs..b * hs]);

                // Single-token RoPE for last_pos into self.aux_buf[0..768]
                let pos_f = last_pos as f32;
                for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    self.aux_buf[i] = ang.cos();
                    self.aux_buf[128 + i] = ang.sin();
                }
                for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    self.aux_buf[256 + i] = ang.cos();
                    self.aux_buf[512 + i] = ang.sin();
                }

                for slab in &model.slabs {
                    if slab.start_layer < first_shared {
                        continue;
                    }
                    let mut sd = slab.desc_template;
                    sd.pos = last_pos as u32;
                    sd.kv_dsp_va = self.kv_dsp_va as u32;
                    let n_l = slab.end_layer - slab.start_layer;
                    sd.num_layers = n_l as u32;

                    if ple_dim > 0 {
                        let base = last_t * ple_total;
                        let src = &ple_all_b[base + slab.start_layer * ple_dim..base + (slab.start_layer + n_l) * ple_dim];
                        self.aux_buf[768..768 + n_l * ple_dim].copy_from_slice(src);
                    }

                    let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                        ((&mut dummy_in as *mut u32).cast(), 4usize)
                    } else {
                        (slab.ptr.cast(), slab.size)
                    };
                    let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                        ((&mut dummy_out as *mut u32).cast(), 4usize)
                    } else {
                        (self.kv_ptr.cast(), self.kv_size)
                    };

                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                        RemoteArg { buf: RemoteBuf { pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(), n_len: std::mem::size_of::<SlabDesc>() } },
                        RemoteArg { buf: RemoteBuf { pv: self.aux_buf.as_ptr() as *mut c_void, n_len: self.aux_buf.len() * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: self.h.as_ptr() as *mut c_void, n_len: hs * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: self.h_out.as_mut_ptr().cast(), n_len: hs * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                        RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                    ];
                    model.rpc.invoke(model.dsp_handle, 4, 4, 3, &mut args)?;
                    self.h.copy_from_slice(&self.h_out);
                }

                // Final RMSNorm + tied LM head + logit softcapping
                rmsnorm(&self.h, &model.final_norm, cfg.rms_norm_eps, &mut self.norm_buf);
                if model.lm_head_dsp_va != 0 {
                    model.invoke_dsp_mat(
                        model.lm_head_dsp_va,
                        model.lm_head_is_q3,
                        model.lm_head_hi_off,
                        model.lm_head_sc_off,
                        cfg.vocab_size,
                        hs,
                        1,
                        &self.norm_buf,
                        &mut self.logits,
                    )?;
                } else {
                    quantize_act_q8_g32(&self.norm_buf, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                    let embed_view = model.weights.matrix("embed")?;
                    gemv_view_pool(
                        &self.cpu_pool,
                        embed_view,
                        &self.norm_buf,
                        &self.act_q,
                        &self.act_sc,
                        &self.act_sum,
                        &mut self.logits,
                    );
                }
                if cfg.final_logit_softcapping > 0.0 {
                    let cap = cfg.final_logit_softcapping;
                    let inv_cap = 1.0 / cap;
                    for v in &mut self.logits {
                        let x = *v * inv_cap;
                        let t = if x >= 4.97 {
                            1.0
                        } else if x <= -4.97 {
                            -1.0
                        } else {
                            let x2 = x * x;
                            x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))
                                / (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)))
                        };
                        *v = cap * t;
                    }
                }
            }

            self.pos += b;
            offset += b;
        }
        Ok(())
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;

        let t_tok0 = std::time::Instant::now();
        // 1. Token embedding lookup (zero-copy mmap)
        model.weights.lookup_row_f32("embed", token_id as usize, &mut self.h)?;
        let embed_scale = (hs as f32).sqrt();
        for v in &mut self.h {
            *v *= embed_scale;
        }

        // 2. Per-Layer Embeddings (PLE: mmap lookup + ple_model_proj on Hexagon DSP when mapped, else CPU fallback)
        let ple_dim = cfg.hidden_size_per_layer_input;
        if ple_dim > 0 {
            let ple_total = cfg.num_hidden_layers * ple_dim;
            model.weights.lookup_row_f32("ple", token_id as usize, &mut self.ple_tok)?;
            let tok_scale = (ple_dim as f32).sqrt();
            for v in &mut self.ple_tok {
                *v *= tok_scale;
            }

            if model.ple_mp_dsp_va != 0 {
                model.invoke_dsp_mat(
                    model.ple_mp_dsp_va,
                    model.ple_mp_is_q3,
                    model.ple_mp_hi_off,
                    model.ple_mp_sc_off,
                    ple_total,
                    hs,
                    1,
                    &self.h,
                    &mut self.ple_all,
                )?;
            } else {
                quantize_act_q8_g32(&self.h, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                let ple_mp_view = model.weights.matrix("ple_model_proj")?;
                gemv_view_pool(
                    &self.cpu_pool,
                    ple_mp_view,
                    &self.h,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.ple_all,
                );
            }
            let mp_scale = (hs as f32).powf(-0.5);
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            for l in 0..cfg.num_hidden_layers {
                let sl = &mut self.ple_all[l * ple_dim..(l + 1) * ple_dim];
                for v in sl.iter_mut() {
                    *v *= mp_scale;
                }
                rmsnorm(sl, &model.ple_proj_norm, cfg.rms_norm_eps, &mut self.ple_tmp_norm);
                let tok_s = &self.ple_tok[l * ple_dim..(l + 1) * ple_dim];
                for i in 0..ple_dim {
                    sl[i] = (self.ple_tmp_norm[i] + tok_s[i]) * inv_sqrt2;
                }
            }
        }
        let ple_ms = t_tok0.elapsed().as_secs_f64() * 1e3;

        // 3. RoPE cos/sin into aux_buf[0..768]
        let pos_f = pos as f32;
        for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.aux_buf[i] = ang.cos();
            self.aux_buf[128 + i] = ang.sin();
        }
        for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.aux_buf[256 + i] = ang.cos();
            self.aux_buf[512 + i] = ang.sin();
        }

        // 4. Execute layer slabs on Hexagon v75 (4 HVX threads + 8 MB VTCM!)
        let t_dsp0 = std::time::Instant::now();
        let mut dsp_ticks = 0u64;
        let mut dsp_cycles = 0u64;
        let mut sub_ticks = [0u64; 7];
        let max_layer = if compute_logits {
            cfg.num_hidden_layers
        } else {
            cfg.first_kv_shared_layer()
        };

        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 11];
        for slab in &model.slabs {
            if slab.start_layer >= max_layer {
                break;
            }
            let mut sd = slab.desc_template;
            sd.pos = pos as u32;
            sd.kv_dsp_va = self.kv_dsp_va as u32;
            let active_end = slab.end_layer.min(max_layer);
            sd.num_layers = (active_end - slab.start_layer) as u32;

            if ple_dim > 0 {
                let n_l = sd.num_layers as usize;
                let src = &self.ple_all[slab.start_layer * ple_dim..(slab.start_layer + n_l) * ple_dim];
                self.aux_buf[768..768 + n_l * ple_dim].copy_from_slice(src);
            }

            let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                ((&mut dummy_in as *mut u32).cast(), 4usize)
            } else {
                (slab.ptr.cast(), slab.size)
            };
            let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                ((&mut dummy_out as *mut u32).cast(), 4usize)
            } else {
                (self.kv_ptr.cast(), self.kv_size)
            };

            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(),
                        n_len: std::mem::size_of::<SlabDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.aux_buf.as_ptr() as *mut c_void,
                        n_len: self.aux_buf.len() * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h.as_ptr() as *mut c_void,
                        n_len: hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h_out.as_mut_ptr().cast(),
                        n_len: hs * 4,
                    },
                },
                RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 4, 4, 3, &mut args)?;
            dsp_cycles += stats[0];
            dsp_ticks += stats[1];
            for k in 0..7 {
                sub_ticks[k] += stats[4 + k];
            }
            self.h.copy_from_slice(&self.h_out);
        }
        let dsp_wall_ms = t_dsp0.elapsed().as_secs_f64() * 1e3;
        let dsp_kern_ms = (dsp_ticks as f64 / 19_200_000.0) * 1e3;
        let dsp_mhz = if dsp_ticks > 0 {
            (dsp_cycles as f64 / (dsp_ticks as f64 / 19_200_000.0)) / 1e6
        } else {
            0.0
        };

        // 5. Final RMSNorm + tied LM head (Hexagon HVX slab when mapped, else ARM64 sdot pool) + logit softcapping
        let t_lm0 = std::time::Instant::now();
        if compute_logits {
            rmsnorm(&self.h, &model.final_norm, cfg.rms_norm_eps, &mut self.norm_buf);
            if model.lm_head_dsp_va != 0 {
                model.invoke_dsp_mat(
                    model.lm_head_dsp_va,
                    model.lm_head_is_q3,
                    model.lm_head_hi_off,
                    model.lm_head_sc_off,
                    cfg.vocab_size,
                    hs,
                    1,
                    &self.norm_buf,
                    &mut self.logits,
                )?;
            } else {
                quantize_act_q8_g32(&self.norm_buf, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                let embed_view = model.weights.matrix("embed")?;
                gemv_view_pool(
                    &self.cpu_pool,
                    embed_view,
                    &self.norm_buf,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.logits,
                );
            }
            if cfg.final_logit_softcapping > 0.0 {
                let cap = cfg.final_logit_softcapping;
                let inv_cap = 1.0 / cap;
                for v in &mut self.logits {
                    let x = *v * inv_cap;
                    let t = if x >= 4.97 {
                        1.0
                    } else if x <= -4.97 {
                        -1.0
                    } else {
                        let x2 = x * x;
                        x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))
                            / (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)))
                    };
                    *v = cap * t;
                }
            }
        }
        let lm_ms = t_lm0.elapsed().as_secs_f64() * 1e3;
        if compute_logits && std::env::var_os("AEGON_PROFILE").is_some() {
            let ms = |t: u64| (t as f64 / 19_200_000.0) * 1e3;
            eprintln!(
                "[prof pos={pos}] ple={ple_ms:.1} dsp={dsp_kern_ms:.1}({dsp_mhz:.0}MHz) [qkv={:.1} attn={:.1} o={:.1} gu={:.1} geglu={:.1} dn={:.1} ple_d={:.1}] rpc={:.1} lm={lm_ms:.1}",
                ms(sub_ticks[0]), ms(sub_ticks[1]), ms(sub_ticks[2]),
                ms(sub_ticks[3]), ms(sub_ticks[4]), ms(sub_ticks[5]), ms(sub_ticks[6]),
                dsp_wall_ms - dsp_kern_ms
            );
        }

        self.pos += 1;
        Ok(())
    }
}

impl Drop for Gemma4HexagonSession {
    fn drop(&mut self) {
        if self.kv_dsp_va != 0 {
            self.model.rpc.unmap_static(self.kv_dsp_va, self.kv_size);
        }
        self.model.rpc.free_rpcmem(self.kv_ptr);
    }
}
