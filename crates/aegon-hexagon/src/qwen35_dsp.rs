//! Persistent 4-HVX + 8 MB VTCM Hexagon v75 Qwen3.5 (2B / 4B) backend.
//!
//! Executes the 3:1 hybrid Gated DeltaNet + Full GQA architecture natively on Hexagon v75:
//! - Contiguous `rpcmem` weight slabs (6 layers / ~240–330 MB each) statically mapped via `remote_mem_map`.
//! - Persistent statically-mapped `rpcmem` state buffer holding DeltaNet Conv1D histories, `[128x128]`
//!   per-head recurrent matrices, and Full-Attention KV caches.
//! - Statically-mapped `lm_head` slab for 25 GB/s HVX logit projection.

use std::ffi::c_void;
use std::sync::Arc;

use aegon_core::config::Qwen35Config;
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
const LAYERS_PER_SLAB: usize = 6; // 24 -> 4 slabs (~240 MB), 32 -> 6 slabs (~330 MB)

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen35LayerDesc {
    layer_idx: u32,
    is_full_attn: u32,
    attn_norm_off: u32,
    post_attn_norm_off: u32,
    // DeltaNet offsets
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
    // Full Attention offsets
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
    // SwiGLU MLP offsets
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
}
const _: () = assert!(std::mem::size_of::<Qwen35LayerDesc>() == 204);

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen35SlabDesc {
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
    layers: [Qwen35LayerDesc; MAX_SLAB_LAYERS],
}

const MAX_RESTORE_ENTRIES: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Qwen35RestoreEntry {
    dst_off: u32,
    src_off: u32,
    n_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen35RestoreDesc {
    state_dsp_va: u32,
    snap_slot_dsp_va: u32,
    num_entries: u32,
    _pad: u32,
    entries: [Qwen35RestoreEntry; MAX_RESTORE_ENTRIES],
}

struct Qwen35RpcSlab {
    ptr: *mut u8,
    size: usize,
    dsp_va: u64,
    desc_template: Qwen35SlabDesc,
}

unsafe impl Send for Qwen35RpcSlab {}
unsafe impl Sync for Qwen35RpcSlab {}

pub struct Qwen35HexagonModel {
    pub weights: WeightSource,
    pub cfg: Qwen35Config,
    pub tokenizer: AegonTokenizer,
    pub rpc: Arc<FastRpc>,
    pub dsp_handle: u64,
    pub vtcm_bytes: u64,
    pub dsp_threads: u32,
    pub power_vote_mask: u32,
    slabs: Vec<Qwen35RpcSlab>,
    lm_head_name: String,
    lm_head_ptr: *mut u8,
    lm_head_size: usize,
    lm_head_dsp_va: u64,
    lm_head_sc_off: u32,
    lm_head_hi_off: u32,
    lm_head_is_q3: bool,
    state_total_bytes: usize,
    snap_step_stride: usize,
    restore_entries: Vec<Qwen35RestoreEntry>,
    final_norm: Vec<f32>,
    inv_freq: Vec<f32>,
}

unsafe impl Send for Qwen35HexagonModel {}
unsafe impl Sync for Qwen35HexagonModel {}

impl Qwen35HexagonModel {
    pub fn load(weights: WeightSource, dsp_dir: &str, max_ctx: usize) -> Result<Self, String> {
        let cfg = weights.load_qwen35_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let lm_head_name = if cfg.tie_word_embeddings {
            "token_embd.weight".to_string()
        } else {
            "output.weight".to_string()
        };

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

        // Compute persistent state buffer layout (DeltaNet conv_hist + s_mat, Full Attn K/V)
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;

        let mut st_cursor = 0u64;
        let mut snap_cursor = 0u64;
        let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_snap_offs = Vec::with_capacity(cfg.num_hidden_layers);
        let mut restore_entries = Vec::new();
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention(l) {
                // Zero-shuffle native FP16 (uint16_t) head-major [n_kv][max_ctx][hd] KV cache (2x smaller, 128B-aligned slots)
                let bytes = (max_ctx * kv_dim * 2) as u64;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let k_off = st_cursor as u32;
                st_cursor += bytes;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let v_off = st_cursor as u32;
                st_cursor += bytes;
                layer_state_offs.push((k_off, v_off));
                layer_snap_offs.push((0u32, 0u32));
            } else {
                let conv_bytes = ((cfg.ssm_conv_kernel - 1) * qkv_dim * 4) as u64;
                let s_bytes = (cfg.ssm_num_v_heads * d_k * d_v * 4) as u64;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let conv_off = st_cursor as u32;
                st_cursor += conv_bytes;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let s_off = st_cursor as u32;
                st_cursor += s_bytes;
                layer_state_offs.push((conv_off, s_off));

                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                let snap_conv_off = snap_cursor as u32;
                snap_cursor += conv_bytes;
                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                let snap_s_off = snap_cursor as u32;
                snap_cursor += s_bytes;
                layer_snap_offs.push((snap_conv_off, snap_s_off));

                restore_entries.push(Qwen35RestoreEntry {
                    dst_off: conv_off,
                    src_off: snap_conv_off,
                    n_bytes: conv_bytes as u32,
                });
                restore_entries.push(Qwen35RestoreEntry {
                    dst_off: s_off,
                    src_off: snap_s_off,
                    n_bytes: s_bytes as u32,
                });
            }
        }
        let state_total_bytes = align_up(st_cursor, 4096) as usize;
        let snap_step_stride = align_up(snap_cursor, DATA_ALIGN) as usize;

        // Pack layers into contiguous statically-mapped rpcmem slabs
        let mut slabs = Vec::new();
        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            let mut cursor = 0u64;
            let mut descs = [Qwen35LayerDesc::default(); MAX_SLAB_LAYERS];

            let alloc_f32 = |cur: &mut u64, name: &str| -> Result<u32, String> {
                let v = weights.read_f32_vec(name)?;
                let len = (v.len() * 4) as u64;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len;
                Ok(off)
            };
            for (li, l) in (start..end).enumerate() {
                let p = format!("blk.{l}");
                let is_full = cfg.is_full_attention(l);
                let mut d = Qwen35LayerDesc {
                    layer_idx: l as u32,
                    is_full_attn: is_full as u32,
                    attn_norm_off: alloc_f32(&mut cursor, &format!("{p}.attn_norm.weight"))?,
                    post_attn_norm_off: alloc_f32(&mut cursor, &format!("{p}.post_attention_norm.weight"))?,
                    ..Default::default()
                };

                if !is_full {
                    let (conv_off, s_off) = layer_state_offs[l];
                    let (snap_conv_off, snap_s_off) = layer_snap_offs[l];
                    d.state_conv_off = conv_off;
                    d.state_s_off = s_off;
                    d.snap_conv_off = snap_conv_off;
                    d.snap_s_off = snap_s_off;
                    let qkv_name = format!("{p}.attn_qkv.weight");
                    let (o, h, s, dt, qkv_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &qkv_name, qkv_dim, cfg.hidden_size)?;
                    d.qkv_qs_off = o; d.qkv_hi_off = h; d.qkv_sc_off = s;
                    if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 0; }
                    pack_mat_dtype(&mut d.mat_dtypes, 0, dt);

                    let gdn_name = format!("{p}.attn_gate.weight");
                    let (o, h, s, dt, gdn_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &gdn_name, cfg.ssm_inner_size, cfg.hidden_size)?;
                    d.gate_dn_qs_off = o; d.gate_dn_hi_off = h; d.gate_dn_sc_off = s;
                    if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 1; }
                    pack_mat_dtype(&mut d.mat_dtypes, 1, dt);
                    let in_had = merge_group_had(&format!("{p}.dn_in"), &qkv_name, qkv_had, &gdn_name, gdn_had)?;
                    pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                    let (o, h, s, dt, out_had) = alloc_dsp_mat(
                        &weights,
                        &mut cursor,
                        &format!("{p}.ssm_out.weight"),
                        cfg.hidden_size,
                        cfg.ssm_inner_size,
                    )?;
                    d.ssm_out_qs_off = o; d.ssm_out_hi_off = h; d.ssm_out_sc_off = s;
                    if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 3; }
                    pack_mat_dtype(&mut d.mat_dtypes, 3, dt);
                    pack_had_log2(&mut d.had_log2_pack, 1, out_had);

                    d.ssm_alpha_f32_off = alloc_f32(&mut cursor, &format!("{p}.ssm_alpha.weight"))?;
                    d.ssm_beta_f32_off = alloc_f32(&mut cursor, &format!("{p}.ssm_beta.weight"))?;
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

                    let q_name = format!("{p}.attn_q.weight");
                    let (o, h, s, dt, q_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &q_name, q_dim * 2, cfg.hidden_size)?;
                    d.q_qs_off = o; d.q_hi_off = h; d.q_sc_off = s;
                    if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 0; }
                    pack_mat_dtype(&mut d.mat_dtypes, 0, dt);

                    let k_name = format!("{p}.attn_k.weight");
                    let (o, h, s, dt, k_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &k_name, kv_dim, cfg.hidden_size)?;
                    d.k_qs_off = o; d.k_hi_off = h; d.k_sc_off = s;
                    if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 1; }
                    pack_mat_dtype(&mut d.mat_dtypes, 1, dt);
                    let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, q_had, &k_name, k_had)?;

                    let v_name = format!("{p}.attn_v.weight");
                    let (o, h, s, dt, v_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &v_name, kv_dim, cfg.hidden_size)?;
                    d.v_qs_off = o; d.v_hi_off = h; d.v_sc_off = s;
                    if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 2; }
                    pack_mat_dtype(&mut d.mat_dtypes, 2, dt);
                    let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, in_had, &v_name, v_had)?;
                    pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                    let (o, h, s, dt, out_had) = alloc_dsp_mat(
                        &weights,
                        &mut cursor,
                        &format!("{p}.attn_output.weight"),
                        cfg.hidden_size,
                        q_dim,
                    )?;
                    d.o_qs_off = o; d.o_hi_off = h; d.o_sc_off = s;
                    if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 3; }
                    pack_mat_dtype(&mut d.mat_dtypes, 3, dt);
                    pack_had_log2(&mut d.had_log2_pack, 1, out_had);
                }

                let fg_name = format!("{p}.ffn_gate.weight");
                let (o, h, s, dt, fg_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &fg_name, cfg.intermediate_size, cfg.hidden_size)?;
                d.ffn_gate_qs_off = o; d.ffn_gate_hi_off = h; d.ffn_gate_sc_off = s;
                if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 4; }
                pack_mat_dtype(&mut d.mat_dtypes, 4, dt);

                let fu_name = format!("{p}.ffn_up.weight");
                let (o, h, s, dt, fu_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &fu_name, cfg.intermediate_size, cfg.hidden_size)?;
                d.ffn_up_qs_off = o; d.ffn_up_hi_off = h; d.ffn_up_sc_off = s;
                if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 5; }
                pack_mat_dtype(&mut d.mat_dtypes, 5, dt);
                let gu_had = merge_group_had(&format!("{p}.ffn_gu"), &fg_name, fg_had, &fu_name, fu_had)?;
                pack_had_log2(&mut d.had_log2_pack, 2, gu_had);

                let (o, h, s, dt, fd_had) = alloc_dsp_mat(
                    &weights,
                    &mut cursor,
                    &format!("{p}.ffn_down.weight"),
                    cfg.hidden_size,
                    cfg.intermediate_size,
                )?;
                d.ffn_down_qs_off = o; d.ffn_down_hi_off = h; d.ffn_down_sc_off = s;
                if dt == MAT_DTYPE_Q3_G32 { d.q3_mask |= 1u32 << 6; }
                pack_mat_dtype(&mut d.mat_dtypes, 6, dt);
                pack_had_log2(&mut d.had_log2_pack, 3, fd_had);

                descs[li] = d;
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

            for (li, l) in (start..end).enumerate() {
                let p = format!("blk.{l}");
                let d = &descs[li];
                let md = d.mat_dtypes;
                copy_f32(slab_slice, &format!("{p}.attn_norm.weight"), d.attn_norm_off)?;
                copy_f32(slab_slice, &format!("{p}.post_attention_norm.weight"), d.post_attn_norm_off)?;
                if d.is_full_attn == 0 {
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_qkv.weight"), d.qkv_qs_off, mat_dtype_at(md, 0))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_gate.weight"), d.gate_dn_qs_off, mat_dtype_at(md, 1))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.ssm_out.weight"), d.ssm_out_qs_off, mat_dtype_at(md, 3))?;
                    copy_f32(slab_slice, &format!("{p}.ssm_alpha.weight"), d.ssm_alpha_f32_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_beta.weight"), d.ssm_beta_f32_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_conv1d.weight"), d.ssm_conv1d_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_a"), d.ssm_a_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_dt.bias"), d.ssm_dt_bias_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_norm.weight"), d.ssm_norm_off)?;
                } else {
                    copy_f32(slab_slice, &format!("{p}.attn_q_norm.weight"), d.q_norm_off)?;
                    copy_f32(slab_slice, &format!("{p}.attn_k_norm.weight"), d.k_norm_off)?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_q.weight"), d.q_qs_off, mat_dtype_at(md, 0))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_k.weight"), d.k_qs_off, mat_dtype_at(md, 1))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_v.weight"), d.v_qs_off, mat_dtype_at(md, 2))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_output.weight"), d.o_qs_off, mat_dtype_at(md, 3))?;
                }
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.ffn_gate.weight"), d.ffn_gate_qs_off, mat_dtype_at(md, 4))?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.ffn_up.weight"), d.ffn_up_qs_off, mat_dtype_at(md, 5))?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.ffn_down.weight"), d.ffn_down_qs_off, mat_dtype_at(md, 6))?;
            }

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

            let desc_template = Qwen35SlabDesc {
                num_layers: (end - start) as u32,
                pos: 0,
                hidden_size: cfg.hidden_size as u32,
                intermediate_size: cfg.intermediate_size as u32,
                num_heads: cfg.num_attention_heads as u32,
                num_kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                rotary_dim: cfg.rotary_dim as u32,
                ssm_num_k_heads: cfg.ssm_num_k_heads as u32,
                ssm_num_v_heads: cfg.ssm_num_v_heads as u32,
                ssm_state_size: cfg.ssm_state_size as u32,
                ssm_inner_size: cfg.ssm_inner_size as u32,
                kv_capacity: max_ctx as u32,
                rms_norm_eps: cfg.rms_norm_eps,
                slab_dsp_va: dsp_va as u32,
                state_dsp_va: 0,
                snap_dsp_va: 0,
                snap_step_stride: 0,
                layers: descs,
            };
            slabs.push(Qwen35RpcSlab {
                ptr,
                size: slab_size,
                dsp_va,
                desc_template,
            });
            start = end;
        }

        // Statically map lm_head on Hexagon (~285 MB for 2B, ~357 MB for 4B) for 25 GB/s logit projection
        let mut lm_head_ptr = std::ptr::null_mut();
        let mut lm_head_size = 0usize;
        let mut lm_head_dsp_va = 0u64;
        let lm_head_is_q3 =
            cfg.hidden_size >= 512 && cfg.hidden_size % 512 == 0 && weights.is_q3_g32(&lm_head_name);
        let (lm_head_hi_off, lm_head_sc_off) = if lm_head_is_q3 {
            (
                q3_g32_hi1_offset(cfg.vocab_size, cfg.hidden_size) as u32,
                q3_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32,
            )
        } else {
            (0u32, q4_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32)
        };
        if std::env::var_os("AEGON_CPU_LM_HEAD").is_none()
            && weights.hadamard_log2(&lm_head_name) == 0
            && !weights.is_q2_g32(&lm_head_name)
            && !weights.is_q2_g64(&lm_head_name)
        {
            let sz_res = if lm_head_is_q3 {
                weights.q3_soa_size_bytes(&lm_head_name)
            } else {
                weights.q4_soa_size_bytes(&lm_head_name)
            };
            if let Ok(sz) = sz_res {
                let alloc_sz = align_up(sz as u64, 4096) as usize;
                if let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz) {
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr, sz) };
                    let ok = if lm_head_is_q3 {
                        weights.write_matrix_as_q3_soa(&lm_head_name, slice).is_ok()
                    } else {
                        weights.write_matrix_as_q4_soa(&lm_head_name, slice).is_ok()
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

        let final_norm = weights.read_f32_vec("output_norm.weight")?;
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
            dsp_threads: init_out[2] as u32,
            power_vote_mask: init_out[3] as u32,
            slabs,
            lm_head_name,
            lm_head_ptr,
            lm_head_size,
            lm_head_dsp_va,
            lm_head_sc_off,
            lm_head_hi_off,
            lm_head_is_q3,
            state_total_bytes,
            snap_step_stride,
            restore_entries,
            final_norm,
            inv_freq,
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

impl Drop for Qwen35HexagonModel {
    fn drop(&mut self) {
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

pub struct Qwen35HexagonSession {
    pub model: Arc<Qwen35HexagonModel>,
    pub max_ctx: usize,
    pub pos: usize,
    state_ptr: *mut u8,
    state_size: usize,
    state_dsp_va: u64,
    snap_ptr: *mut u8,
    snap_size: usize,
    snap_dsp_va: u64,
    cpu_pool: CpuPool,
    h: Vec<f32>,
    h_out: Vec<f32>,
    norm_buf: Vec<f32>,
    aux_buf: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    verify_h_in: Vec<f32>,
    verify_h_out: Vec<f32>,
    verify_norm: Vec<f32>,
    verify_aux: Vec<f32>,
    logits_batch: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Qwen35HexagonSession {
    pub fn new(model: Arc<Qwen35HexagonModel>, max_ctx: usize, cpu_threads: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let state_size = model.state_total_bytes;
        let state_ptr = model.rpc.alloc_rpcmem(state_size)?;
        unsafe { std::ptr::write_bytes(state_ptr, 0, state_size) };

        let mut state_dsp_va = 0u64;
        if let Ok(fd) = model.rpc.to_fd(state_ptr) {
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: state_ptr.cast(), n_len: state_size } }];
            let _ = model.rpc.invoke(model.dsp_handle, 6, 1, 0, &mut sync_args);
            if let Ok(rva) = model.rpc.map_static(fd, state_ptr as u64, state_size) {
                if rva != 0 && rva <= u32::MAX as u64 {
                    state_dsp_va = rva;
                } else if rva != 0 {
                    model.rpc.unmap_static(rva, state_size);
                }
            }
        }

        let n_thr = if cpu_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
        } else {
            cpu_threads
        };
        let hs = cfg.hidden_size;

        Ok(Self {
            max_ctx,
            pos: 0,
            state_ptr,
            state_size,
            state_dsp_va,
            snap_ptr: std::ptr::null_mut(),
            snap_size: 0,
            snap_dsp_va: 0,
            cpu_pool: CpuPool::new(n_thr),
            h: vec![0.0f32; hs],
            h_out: vec![0.0f32; hs],
            norm_buf: vec![0.0f32; hs],
            aux_buf: vec![0.0f32; 128],
            act_q: vec![0i8; hs],
            act_sc: vec![0.0f32; hs / 32],
            act_sum: vec![0i32; hs / 32],
            verify_h_in: Vec::new(),
            verify_h_out: Vec::new(),
            verify_norm: Vec::new(),
            verify_aux: Vec::new(),
            logits_batch: Vec::new(),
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
    }

    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        batch_len >= 1
            && batch_len <= 4
            && self.pos + batch_len <= self.max_ctx
            && self.state_dsp_va != 0
            && self.model.restore_entries.len() <= MAX_RESTORE_ENTRIES
    }

    fn ensure_verify_bufs(&mut self) -> Result<(), String> {
        let hs = self.model.cfg.hidden_size;
        let vocab = self.model.cfg.vocab_size;
        if self.verify_h_in.len() < 4 * hs {
            self.verify_h_in.resize(4 * hs, 0.0f32);
            self.verify_h_out.resize(4 * hs, 0.0f32);
            self.verify_norm.resize(4 * hs, 0.0f32);
            self.verify_aux.resize(4 * 128, 0.0f32);
            self.logits_batch.resize(4 * vocab, 0.0f32);
        }
        if self.snap_ptr.is_null() && self.model.snap_step_stride > 0 {
            let snap_size = align_up((3 * self.model.snap_step_stride) as u64, 4096) as usize;
            let ptr = self.model.rpc.alloc_rpcmem(snap_size)?;
            let fd = match self.model.rpc.to_fd(ptr) {
                Ok(fd) => fd,
                Err(e) => {
                    self.model.rpc.free_rpcmem(ptr);
                    return Err(e);
                }
            };
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: snap_size } }];
            let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args);
            match self.model.rpc.map_static(fd, ptr as u64, snap_size) {
                Ok(rva) if rva != 0 && rva.saturating_add(snap_size as u64) <= u32::MAX as u64 => {
                    self.snap_ptr = ptr;
                    self.snap_size = snap_size;
                    self.snap_dsp_va = rva;
                }
                Ok(rva) => {
                    if rva != 0 {
                        self.model.rpc.unmap_static(rva, snap_size);
                    }
                    self.model.rpc.free_rpcmem(ptr);
                    return Err("failed to map Qwen3.5 DeltaNet snapshot buffer into 32-bit DSP VA".into());
                }
                Err(e) => {
                    self.model.rpc.free_rpcmem(ptr);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// Batched speculative verification for Qwen3.5 (`1..=4` tokens) on Hexagon v75 4-HVX + 8 MB VTCM!
    /// Captures per-step DeltaNet snapshots (`t = 0..B-2`) inside Method 12 while L2-hot so `commit_verify`
    /// restores state in `< 0.8 ms` on 4 HVX threads (Method 18) with ZERO layer replay!
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        let b = tokens.len();
        if b < 1 || b > 4 {
            return Err("Qwen35 forward_verify_batch expects 1..=4 tokens".into());
        }
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        self.ensure_verify_bufs()?;

        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;

        for t in 0..b {
            model.weights.lookup_row_f32(
                "token_embd.weight",
                tokens[t] as usize,
                &mut self.verify_h_in[t * hs..(t + 1) * hs],
            )?;
            let pos_f = (pos0 + t) as f32;
            let a = &mut self.verify_aux[t * 128..(t + 1) * 128];
            for (i, &inv_f) in model.inv_freq.iter().enumerate() {
                let ang = pos_f * inv_f;
                a[i] = ang.cos();
                a[64 + i] = ang.sin();
            }
        }

        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 8];
        for slab in &model.slabs {
            let mut sd = slab.desc_template;
            sd.pos = pos0 as u32;
            sd.state_dsp_va = self.state_dsp_va as u32;
            if b >= 2 && self.snap_dsp_va != 0 {
                sd.snap_dsp_va = self.snap_dsp_va as u32;
                sd.snap_step_stride = model.snap_step_stride as u32;
            }

            let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                ((&mut dummy_in as *mut u32).cast(), 4usize)
            } else {
                (slab.ptr.cast(), slab.size)
            };
            let (st_arg_ptr, st_arg_len) = if sd.state_dsp_va != 0 {
                ((&mut dummy_out as *mut u32).cast(), 4usize)
            } else {
                (self.state_ptr.cast(), self.state_size)
            };

            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&sd as *const Qwen35SlabDesc as *mut Qwen35SlabDesc).cast(),
                        n_len: std::mem::size_of::<Qwen35SlabDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_aux.as_ptr() as *mut c_void,
                        n_len: b * 128 * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_h_in.as_ptr() as *mut c_void,
                        n_len: b * hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_h_out.as_mut_ptr().cast(),
                        n_len: b * hs * 4,
                    },
                },
                RemoteArg { buf: RemoteBuf { pv: st_arg_ptr, n_len: st_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 12, 4, 3, &mut args)?;
            self.verify_h_in[..b * hs].copy_from_slice(&self.verify_h_out[..b * hs]);
        }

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
            let lm_view = model.weights.matrix(&model.lm_head_name)?;
            for t in 0..b {
                let nt = &self.verify_norm[t * hs..(t + 1) * hs];
                quantize_act_q8_g32(nt, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                gemv_view_pool(
                    &self.cpu_pool,
                    lm_view,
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
        }

        self.pos += b;
        Ok(())
    }

    /// Commit `keep_tokens` (`1..=batch_len`) from the just-completed `forward_verify_batch`.
    /// - When `keep_tokens == batch_len`: 0 ms NO-OP!
    /// - When `keep_tokens < batch_len`: invokes DSP Method 18 (4-HVX parallel restore of snapshot
    ///   `keep_tokens - 1` into `state_dsp_va` in `< 0.8 ms`, zero host cache flush!).
    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        debug_assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
        let pos0 = self.pos - batch_len;
        self.pos = pos0 + keep_tokens;
        if keep_tokens == batch_len || self.model.restore_entries.is_empty() {
            return Ok(());
        }
        if self.state_dsp_va == 0 || self.snap_dsp_va == 0 {
            return Err("Qwen3.5 DeltaNet restore requires statically mapped DSP VA".into());
        }
        let slot_off = (keep_tokens - 1) * self.model.snap_step_stride;
        let mut desc = Qwen35RestoreDesc {
            state_dsp_va: self.state_dsp_va as u32,
            snap_slot_dsp_va: (self.snap_dsp_va as u32) + slot_off as u32,
            num_entries: self.model.restore_entries.len() as u32,
            _pad: 0,
            entries: [Qwen35RestoreEntry::default(); MAX_RESTORE_ENTRIES],
        };
        for (i, &e) in self.model.restore_entries.iter().enumerate() {
            desc.entries[i] = e;
        }
        let mut stats = [0u64; 2];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const Qwen35RestoreDesc as *mut Qwen35RestoreDesc).cast(),
                    n_len: std::mem::size_of::<Qwen35RestoreDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&stats),
                },
            },
        ];
        self.model.rpc.invoke(self.model.dsp_handle, 18, 1, 1, &mut args)?;
        Ok(())
    }

    /// Batched 4-HVX INT8 `vrmpybusv` prefill (`B = 8` tokens per slab pass via DSP Method 12).
    /// Streams every Q4 weight matrix from LPDDR5X ONCE per 8 prompt tokens!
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
        let prefill_b: usize = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32usize)
            .clamp(1, 32);

        let mut h_in_b = vec![0.0f32; prefill_b * hs];
        let mut h_out_b = vec![0.0f32; prefill_b * hs];
        let mut aux_b = vec![0.0f32; prefill_b * 128];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 8];

        let mut offset = 0usize;
        while offset < tokens.len() {
            let b = (tokens.len() - offset).min(prefill_b);
            let pos0 = self.pos;
            if pos0 + b > self.max_ctx {
                return Err("context length exceeded".into());
            }
            let is_final = offset + b == tokens.len();

            for t in 0..b {
                model.weights.lookup_row_f32(
                    "token_embd.weight",
                    tokens[offset + t] as usize,
                    &mut h_in_b[t * hs..(t + 1) * hs],
                )?;
                let pos_f = (pos0 + t) as f32;
                let a = &mut aux_b[t * 128..(t + 1) * 128];
                for (i, &inv_f) in model.inv_freq.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    a[i] = ang.cos();
                    a[64 + i] = ang.sin();
                }
            }

            for slab in &model.slabs {
                let mut sd = slab.desc_template;
                sd.pos = pos0 as u32;
                sd.state_dsp_va = self.state_dsp_va as u32;

                let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                    ((&mut dummy_in as *mut u32).cast(), 4usize)
                } else {
                    (slab.ptr.cast(), slab.size)
                };
                let (st_arg_ptr, st_arg_len) = if sd.state_dsp_va != 0 {
                    ((&mut dummy_out as *mut u32).cast(), 4usize)
                } else {
                    (self.state_ptr.cast(), self.state_size)
                };

                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: (&sd as *const Qwen35SlabDesc as *mut Qwen35SlabDesc).cast(),
                            n_len: std::mem::size_of::<Qwen35SlabDesc>(),
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: aux_b.as_ptr() as *mut c_void,
                            n_len: b * 128 * 4,
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: h_in_b.as_ptr() as *mut c_void,
                            n_len: b * hs * 4,
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: h_out_b.as_mut_ptr().cast(),
                            n_len: b * hs * 4,
                        },
                    },
                    RemoteArg { buf: RemoteBuf { pv: st_arg_ptr, n_len: st_arg_len } },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: stats.as_mut_ptr().cast(),
                            n_len: std::mem::size_of_val(&stats),
                        },
                    },
                ];
                model.rpc.invoke(model.dsp_handle, 12, 4, 3, &mut args)?;
                h_in_b[..b * hs].copy_from_slice(&h_out_b[..b * hs]);
            }

            self.pos += b;
            offset += b;

            if is_final {
                self.h.copy_from_slice(&h_in_b[(b - 1) * hs..b * hs]);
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
                    let lm_view = model.weights.matrix(&model.lm_head_name)?;
                    gemv_view_pool(
                        &self.cpu_pool,
                        lm_view,
                        &self.norm_buf,
                        &self.act_q,
                        &self.act_sc,
                        &self.act_sum,
                        &mut self.logits,
                    );
                }
            }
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

        model
            .weights
            .lookup_row_f32("token_embd.weight", token_id as usize, &mut self.h)?;

        let pos_f = pos as f32;
        for (i, &inv_f) in model.inv_freq.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.aux_buf[i] = ang.cos();
            self.aux_buf[64 + i] = ang.sin();
        }

        let t_dsp0 = std::time::Instant::now();
        let mut dsp_ticks = 0u64;
        let mut dsp_cycles = 0u64;
        let mut sub_ticks = [0u64; 3];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 8];

        for slab in &model.slabs {
            let mut sd = slab.desc_template;
            sd.pos = pos as u32;
            sd.state_dsp_va = self.state_dsp_va as u32;

            let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                ((&mut dummy_in as *mut u32).cast(), 4usize)
            } else {
                (slab.ptr.cast(), slab.size)
            };
            let (st_arg_ptr, st_arg_len) = if sd.state_dsp_va != 0 {
                ((&mut dummy_out as *mut u32).cast(), 4usize)
            } else {
                (self.state_ptr.cast(), self.state_size)
            };

            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&sd as *const Qwen35SlabDesc as *mut Qwen35SlabDesc).cast(),
                        n_len: std::mem::size_of::<Qwen35SlabDesc>(),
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
                RemoteArg { buf: RemoteBuf { pv: st_arg_ptr, n_len: st_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 7, 4, 3, &mut args)?;
            dsp_cycles += stats[0];
            dsp_ticks += stats[1];
            sub_ticks[0] += stats[4];
            sub_ticks[1] += stats[5];
            sub_ticks[2] += stats[6];
            self.h.copy_from_slice(&self.h_out);
        }
        let dsp_wall_ms = t_dsp0.elapsed().as_secs_f64() * 1e3;
        let dsp_kern_ms = (dsp_ticks as f64 / 19_200_000.0) * 1e3;
        let dsp_mhz = if dsp_ticks > 0 {
            (dsp_cycles as f64 / (dsp_ticks as f64 / 19_200_000.0)) / 1e6
        } else {
            0.0
        };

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
                let lm_view = model.weights.matrix(&model.lm_head_name)?;
                gemv_view_pool(
                    &self.cpu_pool,
                    lm_view,
                    &self.norm_buf,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.logits,
                );
            }
        }
        let lm_ms = t_lm0.elapsed().as_secs_f64() * 1e3;
        if compute_logits && std::env::var_os("AEGON_PROFILE").is_some() {
            let ms = |t: u64| (t as f64 / 19_200_000.0) * 1e3;
            eprintln!(
                "[qwen35 pos={pos}] dsp={dsp_kern_ms:.1}({dsp_mhz:.0}MHz) [dn={:.1} attn={:.1} mlp={:.1}] rpc={:.1} lm={lm_ms:.1}",
                ms(sub_ticks[0]), ms(sub_ticks[1]), ms(sub_ticks[2]),
                dsp_wall_ms - dsp_kern_ms
            );
        }

        self.pos += 1;
        Ok(())
    }
}

impl Drop for Qwen35HexagonSession {
    fn drop(&mut self) {
        if self.snap_dsp_va != 0 {
            self.model.rpc.unmap_static(self.snap_dsp_va, self.snap_size);
        }
        if !self.snap_ptr.is_null() {
            self.model.rpc.free_rpcmem(self.snap_ptr);
        }
        if self.state_dsp_va != 0 {
            self.model.rpc.unmap_static(self.state_dsp_va, self.state_size);
        }
        self.model.rpc.free_rpcmem(self.state_ptr);
    }
}
