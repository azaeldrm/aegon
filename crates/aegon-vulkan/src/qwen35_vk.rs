//! 100%-GPU Vulkan Compute Qwen3.5 (2B / 4B) inference engine.
//! Executes all 24/32 hybrid layers (3:1 Gated DeltaNet + Full GQA) + `final_norm` + `lm_head`
//! in ONE single Vulkan command buffer submission per token (zero per-op CPU-GPU sync stalls!).

use std::ptr;
use std::sync::{Arc, Mutex};

use aegon_core::config::{DenseLayerKind, Qwen35Config};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenDeviceView, AuxHiddenDtype, AuxHiddenSink};
use aegon_core::format::{DATA_ALIGN, DType, ExpertDType, align_up};
use aegon_core::moe_cache::read_system_memory_effective;
use aegon_core::handoff::{
    HandoffPhaseTimings, HandoffState, KvFormat, KvLayerF16, KvLayerQ8, KvStateHandoff, LayerState,
    RecurrentLayerState, VhfLayerRef, VhfLayerSpec, VhfTransferView, f16_head_major_to_q8g32,
    kv_q8_scale_offset, kv_q8_tensor_bytes, q8g32_head_to_slot_major, q8g32_slot_to_head_major,
    q8g32_to_f16_head_major,
};
use aegon_core::quant::{
    q2_g32_scales_offset, q2_g32_total_bytes, q3_g32_hi1_offset, q3_g32_scales_offset,
    q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillRow, PrefillSpan, RopePos, flatten_spans, spans_len};
use aegon_core::weights::{TensorView, WeightSource};

use crate::ops::{
    ActMulPush, AttnQ8Push, AuxTapPush, ConvSiluPush, ConvSiluVerifyPush, DeltaNetPush,
    DeltaNetVerifyPush, F32GemvPush, HeadGatePush, MoeDownPush, MoeGluPush, MoeGroupPush,
    MoeReducePush, MoeTopkPush, QkNormRopeQ8Push, RmsNormFusePush, RmsNormPush, ShortConvPush,
    SlabBuilder,
};
use crate::qwen35_moe_vk::{
    BoundedPrefillGroup, MoeSlotPipelines, Qwen35BoundedModelData, Qwen35BoundedSessionState,
    Qwen35MoeMode, Qwen35VkMoeBudgetPlan, VkAegonResidentLayer, dispatch_aegon_resident_decode,
    dispatch_aegon_resident_prefill, pack_decode_buckets, plan_qwen35_vk_moe_budget_live,
    record_bounded_decode_buckets, record_bounded_prefill_groups, resolve_bounded_wave_and_run,
    upload_aegon_resident_layer, upload_lut_words, validate_aegon_dtype_dims,
    validate_aegon_layer_had, weights_has_aegon_moe,
};
use crate::vk::{
    KvExportQ8Push, KvExportVhfPush, KvImportQ8Push, KvImportVhfPush, MatKind, MatSlice,
    MixedLmHeadChunk, PendingHostBuf, VK_CONTEXT_SCRATCH_BYTES, VkBuf, VkContext, VkHostBuf,
    VkPipelineObj, build_lm_head_chunks_auto, join_host_staging, push_matrix_auto,
    spawn_host_staging, vk_device_shares_system_ram,
};
use crate::vk_expert_cache::{ExpertFormatLayout, ExpertNames};

const PREFILL_BATCH: usize = 128;
const SPV_AUX_TAP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_aux_tap.spv"));

enum VkLayerSpec {
    DeltaNet {
        qkv: MatSlice,
        gate: MatSlice,
        ssm_out: MatSlice,
        ssm_alpha_vec4: u32,
        ssm_beta_vec4: u32,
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
        q_norm_f32: u32, // u32::MAX when !cfg.qk_norm
        k_norm_f32: u32, // u32::MAX when !cfg.qk_norm
        head_gate_vec4: u32, // u32::MAX when !head_gate
        sliding_window: u32, // 0 for FullAttn, >0 for SlidingAttn
        rotary_dim: u32,
        rope_theta: f32,
        kv_buf_idx: usize,
    },
    ShortConv {
        in_proj: MatSlice,
        out_proj: MatSlice,
        conv_w_f32: u32,
        kernel: u32,
        state_conv_f32: u32,
    },
}

struct VkExpertSlabRange {
    moe_slab_idx: usize,
    e_start: u32,
    e_end: u32,
}

struct VkSharedExpert {
    gu_slab_idx: usize,
    down_slab_idx: usize,
    gate: MatSlice,
    up: MatSlice,
    down: MatSlice,
}

enum VkFfnSpec {
    Dense {
        gu_slab_idx: usize,
        down_slab_idx: usize,
        gate: MatSlice,
        up: MatSlice,
        down: MatSlice,
    },
    Moe {
        router_slab_idx: usize,
        router_vec4: u32,
        bias_f32: u32, // u32::MAX when absent
        gu_kind: MatKind,
        down_kind: MatKind,
        gu_had_log2: u32,
        down_had_log2: u32,
        expert_stride_words: u32,
        g_qs_rel: u32,
        g_hi1_rel: u32,
        g_sc_rel: u32,
        u_qs_rel: u32,
        u_hi1_rel: u32,
        u_sc_rel: u32,
        d_qs_rel: u32,
        d_hi1_rel: u32,
        d_sc_rel: u32,
        expert_slabs: Vec<VkExpertSlabRange>,
        shared: Option<VkSharedExpert>,
    },
    AegonMoeResident {
        router_slab_idx: usize,
        router_vec4: u32,
        bias_f32: u32, // u32::MAX when absent
        res: VkAegonResidentLayer,
        shared: Option<VkSharedExpert>,
    },
    AegonMoeBounded {
        router_slab_idx: usize,
        router_vec4: u32,
        bias_f32: u32, // u32::MAX when absent
        had_log2: u32,
        shared: Option<VkSharedExpert>,
    },
}

struct VkQwen35Layer {
    attn_slab_idx: usize,
    post_op_norm_slab_idx: usize,
    post_attn_norm_slab_idx: usize,
    post_ffn_norm_slab_idx: usize,
    attn_norm_f32: u32,
    post_op_norm_f32: u32, // u32::MAX when !sandwich_norm
    post_attn_norm_f32: u32,
    post_ffn_norm_f32: u32, // u32::MAX when !sandwich_norm
    spec: VkLayerSpec,
    ffn: VkFfnSpec,
}

#[cfg(unix)]
fn madvise_dontneed_slice(bytes: &[u8]) {
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_DONTNEED: i32 = 4;
    if bytes.is_empty() {
        return;
    }
    let ps = unsafe { getpagesize() };
    let page_size = if ps > 0 && (ps as usize).is_power_of_two() {
        ps as usize
    } else {
        4096
    };
    if let Some((start, end)) =
        aegon_core::weights::interior_page_range(bytes.as_ptr() as usize, bytes.len(), page_size)
    {
        unsafe {
            madvise(start as *mut std::ffi::c_void, end - start, MADV_DONTNEED);
        }
    }
}

#[cfg(not(unix))]
fn madvise_dontneed_slice(_bytes: &[u8]) {}

fn release_matrix_pages(weights: &WeightSource, name: &str) {
    if name == "token_embd.weight" {
        return;
    }
    if let Ok(view) = weights.matrix(name) {
        let bytes = match view {
            TensorView::AegonQ4Soa { bytes, .. }
            | TensorView::AegonQ4RowPacked { bytes, .. }
            | TensorView::AegonQ3Soa { bytes, .. }
            | TensorView::AegonQ2G32Soa { bytes, .. }
            | TensorView::AegonQ2G64Soa { bytes, .. }
            | TensorView::Gguf { bytes, .. } => bytes,
        };
        madvise_dontneed_slice(bytes);
    }
}

fn expert_mat_layout(dtype: DType, rows: usize, cols: usize) -> Result<(MatKind, usize, usize, usize), String> {
    match dtype {
        DType::Q4G32 => Ok((
            MatKind::Q4G32,
            q4_g32_total_bytes(rows, cols),
            0,
            q4_g32_scales_offset(rows, cols),
        )),
        DType::Q3G32 => Ok((
            MatKind::Q3G32,
            q3_g32_total_bytes(rows, cols),
            q3_g32_hi1_offset(rows, cols),
            q3_g32_scales_offset(rows, cols),
        )),
        DType::Q2G32 => Ok((
            MatKind::Q2G32,
            q2_g32_total_bytes(rows, cols),
            0,
            q2_g32_scales_offset(rows, cols),
        )),
        other => Err(format!("unsupported Vulkan resident MoE expert dtype {other:?} (expected Q4G32/Q3G32/Q2G32)")),
    }
}

fn validate_moe_had(name: &str, had_log2: u32, cols: usize) -> Result<(), String> {
    if had_log2 == 0 {
        return Ok(());
    }
    if had_log2 != 6 && had_log2 != 7 {
        return Err(format!("unsupported had_log2={had_log2} on {name} (expected 0, 6, or 7)"));
    }
    let blk = 1usize << had_log2;
    if cols % blk != 0 {
        return Err(format!("had_log2={had_log2} on {name} requires cols ({cols}) % {blk} == 0"));
    }
    Ok(())
}

fn packed_matrix_bytes(weights: &WeightSource, name: &str) -> Result<usize, String> {
    let sz = if weights.is_q2_g64(name) {
        weights.q2_g64_soa_size_bytes(name)?
    } else if weights.is_q2_g32(name) {
        weights.q2_g32_soa_size_bytes(name)?
    } else if weights.is_q3_g32(name) {
        weights.q3_soa_size_bytes(name)?
    } else {
        weights.q4_soa_size_bytes(name)?
    };
    Ok(align_up(sz as u64, DATA_ALIGN) as usize)
}

#[inline]
fn packed_f32_bytes(elems: usize) -> usize {
    align_up((elems * 4) as u64, DATA_ALIGN) as usize
}

/// Deterministic MAC estimate for one Qwen3.5/GqaDense/LFM/Granite layer at batch `b`
/// and starting KV position `pos0`, used to split long GPU submissions at layer boundaries.
fn qwen35_layer_macs(cfg: &Qwen35Config, layer: &VkQwen35Layer, b: usize, pos0: usize) -> u64 {
    let b64 = b as u64;
    let hs = cfg.hidden_size as u64;
    let mat = |m: &MatSlice| (m.rows as u64).saturating_mul(m.cols as u64).saturating_mul(b64);
    let op_macs = match &layer.spec {
        VkLayerSpec::DeltaNet { qkv, gate, ssm_out, .. } => {
            let n_vh = cfg.ssm_num_v_heads as u64;
            let d_k = cfg.ssm_state_size as u64;
            let d_v = cfg.ssm_v_head_dim() as u64;
            mat(qkv)
                .saturating_add(mat(gate))
                .saturating_add(mat(ssm_out))
                .saturating_add(2u64.saturating_mul(b64).saturating_mul(n_vh).saturating_mul(hs))
                .saturating_add(2u64.saturating_mul(b64).saturating_mul(n_vh).saturating_mul(d_k).saturating_mul(d_v))
        }
        VkLayerSpec::FullAttn { q, k, v, o, head_gate_vec4, sliding_window, .. } => {
            let n_heads = cfg.num_attention_heads as u64;
            let hd = cfg.head_dim as u64;
            let eff_seq = if *sliding_window > 0 {
                ((pos0 + b) as u64).min(*sliding_window as u64)
            } else {
                (pos0 + b) as u64
            };
            let gate_macs = if *head_gate_vec4 != u32::MAX {
                b64.saturating_mul(n_heads).saturating_mul(hs)
            } else {
                0
            };
            mat(q)
                .saturating_add(mat(k))
                .saturating_add(mat(v))
                .saturating_add(mat(o))
                .saturating_add(gate_macs)
                .saturating_add(2u64.saturating_mul(b64).saturating_mul(n_heads).saturating_mul(eff_seq).saturating_mul(hd))
        }
        VkLayerSpec::ShortConv { in_proj, out_proj, kernel, .. } => {
            mat(in_proj)
                .saturating_add(mat(out_proj))
                .saturating_add(b64.saturating_mul(hs).saturating_mul(*kernel as u64))
        }
    };
    let ffn_macs = match &layer.ffn {
        VkFfnSpec::Dense { gate, up, down, .. } => {
            mat(gate).saturating_add(mat(up)).saturating_add(mat(down))
        }
        VkFfnSpec::Moe { shared, .. }
        | VkFfnSpec::AegonMoeResident { shared, .. }
        | VkFfnSpec::AegonMoeBounded { shared, .. } => {
            let mut acc = 0u64;
            if let Some(moe_cfg) = &cfg.moe {
                let ne = moe_cfg.num_experts as u64;
                let tk = moe_cfg.top_k as u64;
                let ei = moe_cfg.expert_intermediate as u64;
                acc = acc
                    .saturating_add(b64.saturating_mul(ne).saturating_mul(hs))
                    .saturating_add(3u64.saturating_mul(b64).saturating_mul(tk).saturating_mul(hs).saturating_mul(ei));
            }
            if let Some(sh) = shared {
                acc = acc
                    .saturating_add(mat(&sh.gate))
                    .saturating_add(mat(&sh.up))
                    .saturating_add(mat(&sh.down));
            }
            acc
        }
    };
    op_macs.saturating_add(ffn_macs)
}

pub struct Qwen35VulkanModel {
    pub weights: WeightSource,
    pub cfg: Qwen35Config,
    pub tokenizer: AegonTokenizer,
    pub vk: Arc<VkContext>,
    slabs: Vec<VkBuf>,
    moe_slabs: Vec<VkBuf>,
    layers: Vec<VkQwen35Layer>,
    final_norm_slab: VkBuf,
    final_norm_f32: u32,
    lm_chunks: Vec<MixedLmHeadChunk>,
    state_total_f32: usize, // DeltaNet state only (0 for pure full-attention GqaDense)
    num_kv_bufs: usize,     // One Q8_G32 KV buffer per FullAttn layer
    any_moe_down_had: bool,
    max_ctx: usize,
    moe_mode: Qwen35MoeMode,
    moe_slot_pipes: Option<MoeSlotPipelines>,
    moe_expert_layouts: [ExpertFormatLayout; 4],
    moe_lut_buf: Option<VkBuf>,
    bounded_moe: Option<Qwen35BoundedModelData>,
}

unsafe impl Send for Qwen35VulkanModel {}
unsafe impl Sync for Qwen35VulkanModel {}

impl Qwen35VulkanModel {
    /// Bytes required per full-attention layer for a Q8_G32 KV buffer at `ctx` tokens.
    pub fn kv_bytes_per_layer(cfg: &Qwen35Config, ctx: usize) -> usize {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q8_words = ctx * (kv_dim / 4);
        let sc_words = ctx * (kv_dim / 64);
        2 * (q8_words + sc_words) * 4
    }

    /// Total Q8_G32 KV cache bytes across all full-attention layers at `ctx` tokens.
    pub fn kv_total_bytes(&self, ctx: usize) -> usize {
        self.num_kv_bufs * Self::kv_bytes_per_layer(&self.cfg, ctx)
    }

    /// Execution mode selected for MoE layers (`LegacyResident`, `AegonResident`, or `AegonBounded`).
    #[inline]
    pub fn moe_mode(&self) -> Qwen35MoeMode {
        self.moe_mode
    }
}

/// Detailed metadata-only Vulkan memory & MoE mode plan for [`Qwen35VulkanModel`].
/// Allocates zero GPU buffers.
pub fn plan_qwen35_vulkan_budget(
    weights: &WeightSource,
    max_ctx: usize,
) -> Result<Qwen35VkMoeBudgetPlan, String> {
    let cfg = weights.load_qwen35_runtime_config()?;
    if cfg.full_attention_interval == 0 && cfg.conv_mix.is_none() {
        return Err("invalid full_attention_interval=0".into());
    }
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let qkv_dim = cfg.ssm_qkv_dim();
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let inner = cfg.ssm_inner_size;
    let sandwich_norm = cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm);
    let head_gate_enabled = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);
    let sc_kernel = cfg.conv_mix.as_ref().map_or(0, |m| m.conv_kernel);
    let is_aegon_moe = weights_has_aegon_moe(weights, &cfg);

    let mut trunk = VK_CONTEXT_SCRATCH_BYTES;
    let mut legacy_exp_bytes = 0u64;
    let mut st_f32 = 0u64;
    let mut num_kv_bufs = 0u64;
    let mut dn_layers = 0u64;
    let mut sc_layers = 0u64;
    let mut any_moe_down_had = false;

    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        let kind = cfg.layer_kind(l);
        match kind {
            DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                num_kv_bufs += 1;
                trunk = trunk
                    .saturating_add(packed_f32_bytes(hs) as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_q.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_k.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_v.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_output.weight"))? as u64);
                if cfg.qk_norm {
                    trunk = trunk.saturating_add(2 * packed_f32_bytes(cfg.head_dim) as u64);
                }
                if head_gate_enabled {
                    trunk = trunk.saturating_add(packed_f32_bytes(cfg.num_attention_heads * hs) as u64);
                }
            }
            DenseLayerKind::DeltaNet => {
                dn_layers += 1;
                st_f32 = st_f32
                    .saturating_add((cfg.ssm_conv_kernel.saturating_sub(1) * qkv_dim) as u64)
                    .saturating_add((cfg.ssm_num_v_heads * d_k * d_v) as u64);
                trunk = trunk
                    .saturating_add(packed_f32_bytes(hs) as u64)
                    .saturating_add(2 * packed_f32_bytes(cfg.ssm_num_v_heads * hs) as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_qkv.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.attn_gate.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ssm_out.weight"))? as u64)
                    .saturating_add(packed_f32_bytes(cfg.ssm_conv_kernel * qkv_dim) as u64)
                    .saturating_add(2 * packed_f32_bytes(cfg.ssm_num_v_heads) as u64)
                    .saturating_add(packed_f32_bytes(d_v) as u64);
            }
            DenseLayerKind::ShortConv => {
                sc_layers += 1;
                st_f32 = st_f32.saturating_add((sc_kernel.saturating_sub(1) * hs) as u64);
                trunk = trunk
                    .saturating_add(packed_f32_bytes(hs) as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.shortconv.in_proj.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.shortconv.out_proj.weight"))? as u64)
                    .saturating_add(packed_f32_bytes(hs * sc_kernel) as u64);
            }
        }
        if sandwich_norm {
            trunk = trunk.saturating_add(2 * packed_f32_bytes(hs) as u64);
        }

        if cfg.is_moe_layer(l) {
            let moe = cfg.moe.as_ref().unwrap();
            let bias_name = format!("{p}.exp_probs_b.bias");
            trunk = trunk
                .saturating_add(packed_f32_bytes(hs) as u64)
                .saturating_add(packed_f32_bytes(moe.num_experts * hs) as u64);
            if weights.has_tensor(&bias_name) {
                trunk = trunk.saturating_add(packed_f32_bytes(moe.num_experts) as u64);
            }
            if moe.shared_intermediate > 0 {
                trunk = trunk
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_gate_shexp.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_up_shexp.weight"))? as u64)
                    .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_down_shexp.weight"))? as u64);
            }
            if is_aegon_moe {
                if weights.layer_expert_had_log2(l) > 0 {
                    any_moe_down_had = true;
                }
            } else {
                let gt = weights.aegon_expert_tensor(&format!("{p}.ffn_gate_exps.weight"))?;
                let ut = weights.aegon_expert_tensor(&format!("{p}.ffn_up_exps.weight"))?;
                let dt = weights.aegon_expert_tensor(&format!("{p}.ffn_down_exps.weight"))?;
                if dt.had_log2 > 0 {
                    any_moe_down_had = true;
                }
                let (_, g_bytes, _, _) = expert_mat_layout(gt.dtype, gt.rows, gt.cols)?;
                let (_, u_bytes, _, _) = expert_mat_layout(ut.dtype, ut.rows, ut.cols)?;
                let (_, d_bytes, _, _) = expert_mat_layout(dt.dtype, dt.rows, dt.cols)?;
                let u_base = align_up(g_bytes as u64, DATA_ALIGN);
                let d_base = align_up(u_base.saturating_add(u_bytes as u64), DATA_ALIGN);
                let exp_stride = align_up(d_base.saturating_add(d_bytes as u64), DATA_ALIGN);
                legacy_exp_bytes =
                    legacy_exp_bytes.saturating_add(exp_stride.saturating_mul(moe.num_experts as u64));
            }
        } else {
            trunk = trunk
                .saturating_add(packed_f32_bytes(hs) as u64)
                .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_gate.weight"))? as u64)
                .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_up.weight"))? as u64)
                .saturating_add(packed_matrix_bytes(weights, &format!("{p}.ffn_down.weight"))? as u64);
        }
    }

    // Final norm + lm_head chunks.
    let lm_name = if cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };
    trunk = trunk
        .saturating_add(packed_f32_bytes(hs) as u64)
        .saturating_add(packed_matrix_bytes(weights, lm_name)? as u64);

    // Session state + Q8_G32 KV buffers.
    let kv_q8_words = (max_ctx as u64).saturating_mul((kv_dim / 4) as u64);
    let kv_sc_words = (max_ctx as u64).saturating_mul((kv_dim / 64) as u64);
    let kv_bytes = 2u64
        .saturating_mul(kv_q8_words.saturating_add(kv_sc_words))
        .saturating_mul(4);
    let kv_and_state_bytes = st_f32
        .saturating_mul(4)
        .saturating_add(num_kv_bufs.saturating_mul(kv_bytes));

    // Session decode/verify scratch + logits_dev + io_buf + prefill batch workspace.
    let moe_shared_inter = cfg.moe.as_ref().map(|m| m.shared_intermediate).unwrap_or(0);
    let mlp_inter = inter.max(moe_shared_inter);
    let qkv_span = qkv_dim
        .max(cfg.attn_q_rows())
        .max(if sc_layers > 0 { 3 * hs } else { 0 });
    let z_span = inner
        .max(if cfg.gated_attention { q_dim } else { 0 })
        .max(if head_gate_enabled { cfg.num_attention_heads } else { 0 });
    let attn_out_span = q_dim.max(inner).max(if sc_layers > 0 { hs } else { 0 });
    let max_rot = hs.max(mlp_inter).max(q_dim).max(inner).max(32);
    let moe_per_tok = cfg.moe.as_ref().map_or(0usize, |m| {
        let mid_mult = if any_moe_down_had { 2 } else { 1 };
        m.num_experts + mid_mult * m.top_k * m.expert_intermediate + m.top_k * hs
    });
    let vmax = session_vmax(&cfg);
    let decode_act_f32 = (vmax as u64)
        .saturating_mul(
            (3 * hs
                + qkv_span
                + qkv_dim.max(q_dim)
                + z_span
                + 2 * kv_dim
                + attn_out_span
                + 2 * mlp_inter
                + max_rot
                + moe_per_tok) as u64,
        )
        .saturating_add(dn_layers.saturating_mul((vmax * (qkv_dim + 2 * cfg.ssm_num_v_heads)) as u64))
        .saturating_add(sc_layers.saturating_mul((vmax * hs) as u64));
    let io_and_logits_f32 = ((vmax + 1) as u64)
        .saturating_mul(cfg.vocab_size as u64)
        .saturating_add(((2 * vmax + 1) * hs) as u64);
    // Prefill batch workspace (default batch_cap is 32 when MoE, else PREFILL_BATCH=128).
    let prefill_b = if cfg.moe.is_some() { 32u64 } else { PREFILL_BATCH as u64 };
    let prefill_f32 = prefill_b.saturating_mul(
        (4 * hs
            + qkv_span
            + qkv_dim.max(q_dim)
            + z_span
            + 2 * cfg.ssm_num_v_heads
            + 2 * kv_dim
            + attn_out_span
            + 3 * mlp_inter
            + max_rot
            + moe_per_tok) as u64,
    );
    let prefill_qm_bytes = prefill_b.saturating_mul((max_rot * 5 / 4) as u64);
    let trunk_and_scratch_bytes = trunk
        .saturating_add(decode_act_f32.saturating_mul(4))
        .saturating_add(io_and_logits_f32.saturating_mul(4))
        .saturating_add(prefill_f32.saturating_mul(4))
        .saturating_add(prefill_qm_bytes);

    if is_aegon_moe {
        plan_qwen35_vk_moe_budget_live(
            weights,
            &cfg,
            vk_device_shares_system_ram(),
            trunk_and_scratch_bytes,
            kv_and_state_bytes,
        )
    } else {
        Ok(Qwen35VkMoeBudgetPlan {
            mode: Qwen35MoeMode::LegacyResident,
            trunk_and_scratch_bytes,
            kv_and_state_bytes,
            all_resident_expert_bytes: legacy_exp_bytes,
            planned_expert_bytes: legacy_exp_bytes,
            total_planned_bytes: trunk_and_scratch_bytes
                .saturating_add(kv_and_state_bytes)
                .saturating_add(legacy_exp_bytes),
            ceiling_bytes: None,
            max_slot_stride: 0,
            min_cache_slots: 0,
            refusal: None,
        })
    }
}

/// Metadata-only upper estimate of Vulkan device-local bytes required by a [`Qwen35VulkanModel`]
/// (covering Qwen3.5, GqaDense, LFM, Granite, and GqaDense-MoE such as MiniCPM5-15B) plus its
/// active [`Qwen35VulkanSession`]. Allocates zero GPU buffers.
pub fn planned_qwen35_vulkan_bytes(weights: &WeightSource, max_ctx: usize) -> Result<u64, String> {
    Ok(plan_qwen35_vulkan_budget(weights, max_ctx)?.total_planned_bytes)
}

impl Qwen35VulkanModel {
    /// Total device memory bytes allocated for resident model weights (trunk + MoE experts + lm_head).
    pub fn device_bytes(&self) -> usize {
        self.slabs.iter().map(|s| s.size).sum::<usize>()
            + self.moe_slabs.iter().map(|s| s.size).sum::<usize>()
            + self.lm_chunks.iter().map(|c| c.slab.size).sum::<usize>()
            + self.final_norm_slab.size
            + self.moe_lut_buf.as_ref().map_or(0, |b| b.size)
    }

    /// Maximum storage buffer size across all weight slabs and lm_head chunks.
    pub fn max_slab_bytes(&self) -> usize {
        self.slabs
            .iter()
            .map(|s| s.size)
            .chain(self.moe_slabs.iter().map(|s| s.size))
            .chain(self.lm_chunks.iter().map(|c| c.slab.size))
            .chain(std::iter::once(self.final_norm_slab.size))
            .max()
            .unwrap_or(0)
    }

    pub fn load(weights: WeightSource, max_ctx: usize) -> Result<Self, String> {
        let cfg = weights.load_qwen35_runtime_config()?;
        if cfg.full_attention_interval == 0 && cfg.conv_mix.is_none() {
            return Err("invalid full_attention_interval=0".into());
        }
        if cfg.head_dim < 64 || cfg.head_dim % 64 != 0 || cfg.head_dim > 512 {
            return Err(format!("unsupported head_dim={} (expected multiple of 64 in 64..=512)", cfg.head_dim));
        }
        if let Some(moe) = &cfg.moe {
            if moe.num_experts == 0 || moe.num_experts > 512 {
                return Err(format!("unsupported moe.num_experts={} (expected 1..=512)", moe.num_experts));
            }
            if moe.top_k == 0 || moe.top_k > moe.num_experts || moe.top_k > 64 {
                return Err(format!("unsupported moe.top_k={} for num_experts={}", moe.top_k, moe.num_experts));
            }
            if moe.expert_intermediate == 0 || moe.expert_intermediate % 32 != 0 {
                return Err(format!("unsupported moe.expert_intermediate={} (expected positive multiple of 32)", moe.expert_intermediate));
            }
            if moe.shared_intermediate % 32 != 0 {
                return Err(format!("unsupported moe.shared_intermediate={} (expected multiple of 32)", moe.shared_intermediate));
            }
        }
        if let Some(cm) = &cfg.conv_mix {
            if cm.layer_kinds.len() != cfg.num_hidden_layers {
                return Err(format!(
                    "conv_mix.layer_kinds len {} != num_hidden_layers {}",
                    cm.layer_kinds.len(),
                    cfg.num_hidden_layers
                ));
            }
            if cm.layer_kinds.contains(&DenseLayerKind::ShortConv) && !(2..=8).contains(&cm.conv_kernel) {
                return Err(format!(
                    "unsupported conv_mix.conv_kernel={} (expected 2..=8)",
                    cm.conv_kernel
                ));
            }
            if cm.layer_kinds.contains(&DenseLayerKind::SlidingAttn) && cm.sliding_window < 2 {
                return Err(format!(
                    "unsupported conv_mix.sliding_window={} (expected >= 2)",
                    cm.sliding_window
                ));
            }
            if cm.head_gate && cfg.gated_attention {
                return Err("conv_mix.head_gate and gated_attention cannot both be true".into());
            }
        }
        let budget_plan = plan_qwen35_vulkan_budget(&weights, max_ctx)?;
        if vk_device_shares_system_ram() {
            aegon_core::mem_guard::check_pinned_memory(
                budget_plan.total_planned_bytes,
                Some("try --backend hexagon"),
            )?;
            if let Some(refusal) = &budget_plan.refusal {
                return Err(refusal.clone());
            }
        }
        let mem_at_load = read_system_memory_effective();
        let moe_mode = budget_plan.mode;
        let sandwich_norm = cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm);
        let head_gate_enabled = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);
        let sc_kernel = cfg.conv_mix.as_ref().map_or(0, |m| m.conv_kernel);
        let sw_window = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let tokenizer = weights.load_tokenizer()?;
        let vk = Arc::new(VkContext::new()?);

        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let mut st_f32 = 0usize;
        let mut num_kv_bufs = 0usize;
        let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            match cfg.layer_kind(l) {
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    let idx = num_kv_bufs;
                    num_kv_bufs += 1;
                    layer_state_offs.push((idx, 0u32, 0u32));
                }
                DenseLayerKind::DeltaNet => {
                    let conv_off = st_f32 as u32;
                    st_f32 += cfg.ssm_conv_kernel.saturating_sub(1) * qkv_dim;
                    let s_off = st_f32 as u32;
                    st_f32 += cfg.ssm_num_v_heads * d_k * d_v;
                    layer_state_offs.push((0, conv_off, s_off));
                }
                DenseLayerKind::ShortConv => {
                    let conv_off = st_f32 as u32;
                    st_f32 += sc_kernel.saturating_sub(1) * cfg.hidden_size;
                    layer_state_offs.push((0, conv_off, 0u32));
                }
            }
        }

        // Pack layers into DEVICE_LOCAL Vulkan slabs strictly <= 112 MiB (< 128 MiB Adreno/Mali SSBO limit),
        // computing exact tensor sizes and releasing source mmap pages after each slab upload.
        let max_slab_bytes = (vk.max_storage_buffer_range as usize).min(112 * 1024 * 1024);
        let align_slack = DATA_ALIGN as usize;
        let mut slabs: Vec<VkBuf> = Vec::new();
        let mut moe_slabs: Vec<VkBuf> = Vec::new();
        let mut moe_lut_words: Vec<u32> = Vec::new();
        let mut bounded_expert_names: Vec<ExpertNames> = if moe_mode == Qwen35MoeMode::AegonBounded {
            Vec::with_capacity(cfg.num_hidden_layers)
        } else {
            Vec::new()
        };
        let mut bounded_routers: Vec<Vec<f32>> = if moe_mode == Qwen35MoeMode::AegonBounded {
            Vec::with_capacity(cfg.num_hidden_layers)
        } else {
            Vec::new()
        };
        let mut bounded_biases: Vec<Vec<f32>> = if moe_mode == Qwen35MoeMode::AegonBounded {
            Vec::with_capacity(cfg.num_hidden_layers)
        } else {
            Vec::new()
        };
        let mut bounded_post_norms: Vec<Vec<f32>> = if moe_mode == Qwen35MoeMode::AegonBounded {
            Vec::with_capacity(cfg.num_hidden_layers)
        } else {
            Vec::new()
        };
        let mut bounded_max_expert_bytes = 0usize;
        let mut exp_stage: Vec<u8> = Vec::new();
        let mut sb = SlabBuilder::new();
        let mut pending_release: Vec<String> = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut any_moe_down_had = false;

        let flush_if_needed = |slabs: &mut Vec<VkBuf>,
                               sb: &mut SlabBuilder,
                               pending_release: &mut Vec<String>,
                               needed: usize|
         -> Result<usize, String> {
            let projected = align_up((sb.data.len() + needed + align_slack) as u64, 256) as usize;
            if !sb.data.is_empty() && projected > max_slab_bytes {
                let finished = std::mem::replace(sb, SlabBuilder::new());
                slabs.push(finished.upload(&vk)?);
                for name in pending_release.drain(..) {
                    release_matrix_pages(&weights, &name);
                }
            }
            Ok(slabs.len())
        };

        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            let kind = cfg.layer_kind(l);
            let attn_group_bytes = match kind {
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    let mut sz = packed_f32_bytes(cfg.hidden_size)
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_q.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_k.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_v.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_output.weight"))?;
                    if cfg.qk_norm {
                        sz += 2 * packed_f32_bytes(cfg.head_dim);
                    }
                    if head_gate_enabled {
                        sz += packed_f32_bytes(cfg.num_attention_heads * cfg.hidden_size);
                    }
                    if sandwich_norm {
                        sz += packed_f32_bytes(cfg.hidden_size);
                    }
                    sz
                }
                DenseLayerKind::DeltaNet => {
                    let mut sz = packed_f32_bytes(cfg.hidden_size)
                        + 2 * packed_f32_bytes(cfg.ssm_num_v_heads * cfg.hidden_size)
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_qkv.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_gate.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.ssm_out.weight"))?
                        + packed_f32_bytes(cfg.ssm_conv_kernel * qkv_dim)
                        + 2 * packed_f32_bytes(cfg.ssm_num_v_heads)
                        + packed_f32_bytes(d_v);
                    if sandwich_norm {
                        sz += packed_f32_bytes(cfg.hidden_size);
                    }
                    sz
                }
                DenseLayerKind::ShortConv => {
                    let mut sz = packed_f32_bytes(cfg.hidden_size)
                        + packed_matrix_bytes(&weights, &format!("{p}.shortconv.in_proj.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.shortconv.out_proj.weight"))?
                        + packed_f32_bytes(cfg.hidden_size * sc_kernel);
                    if sandwich_norm {
                        sz += packed_f32_bytes(cfg.hidden_size);
                    }
                    sz
                }
            };
            let attn_slab_idx = flush_if_needed(&mut slabs, &mut sb, &mut pending_release, attn_group_bytes)?;
            let attn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.attn_norm.weight"))?;
            let spec = match kind {
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    let (kv_buf_idx, _, _) = layer_state_offs[l];
                    let q_name = format!("{p}.attn_q.weight");
                    let k_name = format!("{p}.attn_k.weight");
                    let v_name = format!("{p}.attn_v.weight");
                    let o_name = format!("{p}.attn_output.weight");
                    let q = push_matrix_auto(&mut sb, &weights, &q_name)?;
                    if q.rows as usize != cfg.attn_q_rows() {
                        return Err(format!(
                            "{q_name} rows={} != expected attn_q_rows={}",
                            q.rows,
                            cfg.attn_q_rows()
                        ));
                    }
                    let k = push_matrix_auto(&mut sb, &weights, &k_name)?;
                    let v = push_matrix_auto(&mut sb, &weights, &v_name)?;
                    if k.had_log2 != q.had_log2 || v.had_log2 != q.had_log2 {
                        return Err(format!("mismatched had_log2 among {p}.attn_q/k/v.weight"));
                    }
                    let o = push_matrix_auto(&mut sb, &weights, &o_name)?;
                    pending_release.extend([q_name, k_name, v_name, o_name]);
                    let (q_norm_f32, k_norm_f32) = if cfg.qk_norm {
                        (
                            sb.push_f32_vec(&weights, &format!("{p}.attn_q_norm.weight"))?,
                            sb.push_f32_vec(&weights, &format!("{p}.attn_k_norm.weight"))?,
                        )
                    } else {
                        (u32::MAX, u32::MAX)
                    };
                    let head_gate_vec4 = if head_gate_enabled {
                        let hg_name = format!("{p}.attn_head_gate.weight");
                        let hg_f32 = sb.push_f32_vec(&weights, &hg_name)?;
                        pending_release.push(hg_name);
                        hg_f32 / 4
                    } else {
                        u32::MAX
                    };
                    let (rotary_dim, rope_theta) = cfg.rope_for_layer(l);
                    let sliding_window = if kind == DenseLayerKind::SlidingAttn {
                        sw_window as u32
                    } else {
                        0
                    };
                    VkLayerSpec::FullAttn {
                        q,
                        k,
                        v,
                        o,
                        q_norm_f32,
                        k_norm_f32,
                        head_gate_vec4,
                        sliding_window,
                        rotary_dim: rotary_dim as u32,
                        rope_theta,
                        kv_buf_idx,
                    }
                }
                DenseLayerKind::DeltaNet => {
                    let (_, state_conv_f32, state_s_f32) = layer_state_offs[l];
                    let alpha_f32 = sb.push_f32_vec(&weights, &format!("{p}.ssm_alpha.weight"))?;
                    let beta_f32 = sb.push_f32_vec(&weights, &format!("{p}.ssm_beta.weight"))?;
                    let qkv_name = format!("{p}.attn_qkv.weight");
                    let gate_name = format!("{p}.attn_gate.weight");
                    let out_name = format!("{p}.ssm_out.weight");
                    let qkv = push_matrix_auto(&mut sb, &weights, &qkv_name)?;
                    let gate = push_matrix_auto(&mut sb, &weights, &gate_name)?;
                    if gate.had_log2 != qkv.had_log2 {
                        return Err(format!("mismatched had_log2 between {qkv_name} and {gate_name}"));
                    }
                    let ssm_out = push_matrix_auto(&mut sb, &weights, &out_name)?;
                    pending_release.extend([qkv_name, gate_name, out_name]);
                    VkLayerSpec::DeltaNet {
                        qkv,
                        gate,
                        ssm_out,
                        ssm_alpha_vec4: alpha_f32 / 4,
                        ssm_beta_vec4: beta_f32 / 4,
                        ssm_conv1d_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_conv1d.weight"))?,
                        ssm_a_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_a"))?,
                        ssm_dt_bias_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_dt.bias"))?,
                        ssm_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_norm.weight"))?,
                        state_conv_f32,
                        state_s_f32,
                    }
                }
                DenseLayerKind::ShortConv => {
                    let (_, state_conv_f32, _) = layer_state_offs[l];
                    let in_name = format!("{p}.shortconv.in_proj.weight");
                    let out_name = format!("{p}.shortconv.out_proj.weight");
                    let conv_name = format!("{p}.shortconv.conv.weight");
                    let in_proj = push_matrix_auto(&mut sb, &weights, &in_name)?;
                    if in_proj.rows as usize != 3 * cfg.hidden_size || in_proj.cols as usize != cfg.hidden_size {
                        return Err(format!(
                            "{in_name} shape {}x{} != expected {}x{}",
                            in_proj.rows, in_proj.cols, 3 * cfg.hidden_size, cfg.hidden_size
                        ));
                    }
                    let out_proj = push_matrix_auto(&mut sb, &weights, &out_name)?;
                    if out_proj.rows as usize != cfg.hidden_size || out_proj.cols as usize != cfg.hidden_size {
                        return Err(format!(
                            "{out_name} shape {}x{} != expected {}x{}",
                            out_proj.rows, out_proj.cols, cfg.hidden_size, cfg.hidden_size
                        ));
                    }
                    let conv_w_f32 = sb.push_f32_vec(&weights, &conv_name)?;
                    pending_release.extend([in_name, out_name, conv_name]);
                    VkLayerSpec::ShortConv {
                        in_proj,
                        out_proj,
                        conv_w_f32,
                        kernel: sc_kernel as u32,
                        state_conv_f32,
                    }
                }
            };
            let post_op_norm_slab_idx = attn_slab_idx;
            let post_op_norm_f32 = if sandwich_norm {
                sb.push_f32_vec(&weights, &format!("{p}.post_op_norm.weight"))?
            } else {
                u32::MAX
            };

            let (post_attn_norm_slab_idx, post_attn_norm_f32, post_ffn_norm_slab_idx, post_ffn_norm_f32, ffn) = if cfg.is_moe_layer(l) {
                let moe = cfg.moe.as_ref().unwrap();
                let bias_name = format!("{p}.exp_probs_b.bias");
                let has_bias = weights.has_tensor(&bias_name);
                let router_group_bytes = packed_f32_bytes(cfg.hidden_size)
                    + packed_f32_bytes(moe.num_experts * cfg.hidden_size)
                    + if has_bias { packed_f32_bytes(moe.num_experts) } else { 0 }
                    + if sandwich_norm { packed_f32_bytes(cfg.hidden_size) } else { 0 };
                let router_slab_idx =
                    flush_if_needed(&mut slabs, &mut sb, &mut pending_release, router_group_bytes)?;
                let post_attn_norm_name = format!("{p}.post_attention_norm.weight");
                let post_attn_norm_f32 = if moe_mode == Qwen35MoeMode::AegonBounded {
                    let v = weights.read_f32_vec(&post_attn_norm_name)?;
                    let off = sb.push_f32_slice(&v);
                    bounded_post_norms.push(v);
                    off
                } else {
                    sb.push_f32_vec(&weights, &post_attn_norm_name)?
                };
                let post_ffn_norm_f32 = if sandwich_norm {
                    sb.push_f32_vec(&weights, &format!("{p}.post_ffn_norm.weight"))?
                } else {
                    u32::MAX
                };
                let router_name = format!("{p}.ffn_gate_inp.weight");
                let router_f32 = if moe_mode == Qwen35MoeMode::AegonBounded {
                    let v = weights.read_f32_vec(&router_name)?;
                    let off = sb.push_f32_slice(&v);
                    bounded_routers.push(v);
                    off
                } else {
                    sb.push_f32_vec(&weights, &router_name)?
                };
                pending_release.push(router_name);
                let bias_f32 = if has_bias {
                    let b = if moe_mode == Qwen35MoeMode::AegonBounded {
                        let v = weights.read_f32_vec(&bias_name)?;
                        let off = sb.push_f32_slice(&v);
                        bounded_biases.push(v);
                        off
                    } else {
                        sb.push_f32_vec(&weights, &bias_name)?
                    };
                    pending_release.push(bias_name);
                    b
                } else {
                    if moe_mode == Qwen35MoeMode::AegonBounded {
                        bounded_biases.push(Vec::new());
                    }
                    u32::MAX
                };

                let shared = if moe.shared_intermediate > 0 {
                    let sg_name = format!("{p}.ffn_gate_shexp.weight");
                    let su_name = format!("{p}.ffn_up_shexp.weight");
                    let sd_name = format!("{p}.ffn_down_shexp.weight");
                    let sh_gu_bytes = packed_matrix_bytes(&weights, &sg_name)?
                        + packed_matrix_bytes(&weights, &su_name)?;
                    let gu_slab_idx =
                        flush_if_needed(&mut slabs, &mut sb, &mut pending_release, sh_gu_bytes)?;
                    let gate = push_matrix_auto(&mut sb, &weights, &sg_name)?;
                    let up = push_matrix_auto(&mut sb, &weights, &su_name)?;
                    if up.had_log2 != gate.had_log2 {
                        return Err(format!("mismatched had_log2 between {sg_name} and {su_name}"));
                    }
                    let sh_down_bytes = packed_matrix_bytes(&weights, &sd_name)?;
                    let down_slab_idx =
                        flush_if_needed(&mut slabs, &mut sb, &mut pending_release, sh_down_bytes)?;
                    let down = push_matrix_auto(&mut sb, &weights, &sd_name)?;
                    pending_release.extend([sg_name, su_name, sd_name]);
                    Some(VkSharedExpert {
                        gu_slab_idx,
                        down_slab_idx,
                        gate,
                        up,
                        down,
                    })
                } else {
                    None
                };

                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                match moe_mode {
                    Qwen35MoeMode::AegonResident => {
                        let (res, had_log2) = upload_aegon_resident_layer(
                            &vk,
                            &weights,
                            l,
                            cfg.hidden_size,
                            moe.expert_intermediate,
                            moe.num_experts,
                            max_slab_bytes,
                            &mut moe_slabs,
                            &mut moe_lut_words,
                            &mut exp_stage,
                        )?;
                        if had_log2 > 0 {
                            any_moe_down_had = true;
                        }
                        (
                            router_slab_idx,
                            post_attn_norm_f32,
                            router_slab_idx,
                            post_ffn_norm_f32,
                            VkFfnSpec::AegonMoeResident {
                                router_slab_idx,
                                router_vec4: router_f32 / 4,
                                bias_f32,
                                res,
                                shared,
                            },
                        )
                    }
                    Qwen35MoeMode::AegonBounded => {
                        let had_log2 = weights.layer_expert_had_log2(l);
                        validate_aegon_layer_had(
                            l,
                            had_log2,
                            cfg.hidden_size,
                            moe.expert_intermediate,
                        )?;
                        if had_log2 > 0 {
                            any_moe_down_had = true;
                        }
                        let expert_dtypes = weights.layer_expert_dtypes(l)?;
                        if expert_dtypes.len() != moe.num_experts {
                            return Err(format!(
                                "{p} .aegon expert_dtypes len {} != moe.num_experts {}",
                                expert_dtypes.len(),
                                moe.num_experts
                            ));
                        }
                        let mut dtype_mask = 0u8;
                        for &dt in &expert_dtypes {
                            validate_aegon_dtype_dims(
                                l,
                                dt,
                                cfg.hidden_size,
                                moe.expert_intermediate,
                            )?;
                            dtype_mask |= 1u8 << dt.fmt_id();
                            bounded_max_expert_bytes = bounded_max_expert_bytes
                                .max(dt.record_bytes(cfg.hidden_size, moe.expert_intermediate));
                        }
                        bounded_max_expert_bytes = bounded_max_expert_bytes
                            .max(weights.max_expert_bytes())
                            .max(weights.max_expert_padded_bytes());
                        bounded_expert_names.push(ExpertNames::aegon(
                            had_log2,
                            expert_dtypes,
                            dtype_mask,
                            g_name,
                            u_name,
                            d_name,
                        ));
                        (
                            router_slab_idx,
                            post_attn_norm_f32,
                            router_slab_idx,
                            post_ffn_norm_f32,
                            VkFfnSpec::AegonMoeBounded {
                                router_slab_idx,
                                router_vec4: router_f32 / 4,
                                bias_f32,
                                had_log2,
                                shared,
                            },
                        )
                    }
                    Qwen35MoeMode::LegacyResident => {
                        // Pack all routed experts for this layer into <= 112 MiB resident device slabs,
                        // releasing source mmap pages immediately after each slab upload.
                        let gt = weights.aegon_expert_tensor(&g_name)?;
                        let ut = weights.aegon_expert_tensor(&u_name)?;
                        let dt = weights.aegon_expert_tensor(&d_name)?;
                        if gt.num_experts != moe.num_experts
                            || ut.num_experts != moe.num_experts
                            || dt.num_experts != moe.num_experts
                        {
                            return Err(format!(
                                "{p} expert count mismatch (gate={}, up={}, down={}, cfg={})",
                                gt.num_experts, ut.num_experts, dt.num_experts, moe.num_experts
                            ));
                        }
                        if gt.rows != moe.expert_intermediate
                            || gt.cols != cfg.hidden_size
                            || ut.rows != moe.expert_intermediate
                            || ut.cols != cfg.hidden_size
                            || dt.rows != cfg.hidden_size
                            || dt.cols != moe.expert_intermediate
                        {
                            return Err(format!(
                                "{p} expert shape mismatch: gate={}x{} up={}x{} down={}x{} expected inter={} hs={}",
                                gt.rows, gt.cols, ut.rows, ut.cols, dt.rows, dt.cols, moe.expert_intermediate, cfg.hidden_size
                            ));
                        }
                        if gt.dtype != ut.dtype {
                            return Err(format!("{p} gate/up expert dtype mismatch: {:?} vs {:?}", gt.dtype, ut.dtype));
                        }
                        if gt.had_log2 != ut.had_log2 {
                            return Err(format!("{p} gate/up expert had_log2 mismatch: {} vs {}", gt.had_log2, ut.had_log2));
                        }
                        validate_moe_had(&g_name, gt.had_log2, cfg.hidden_size)?;
                        validate_moe_had(&d_name, dt.had_log2, moe.expert_intermediate)?;
                        if dt.had_log2 > 0 {
                            any_moe_down_had = true;
                        }

                        let (gu_kind, g_bytes, g_hi1_off, g_sc_off) =
                            expert_mat_layout(gt.dtype, gt.rows, gt.cols)?;
                        let (_, u_bytes, u_hi1_off, u_sc_off) =
                            expert_mat_layout(ut.dtype, ut.rows, ut.cols)?;
                        let (down_kind, d_bytes, d_hi1_off, d_sc_off) =
                            expert_mat_layout(dt.dtype, dt.rows, dt.cols)?;

                        let g_base = 0usize;
                        let u_base = align_up(g_bytes as u64, DATA_ALIGN) as usize;
                        let d_base = align_up((u_base + u_bytes) as u64, DATA_ALIGN) as usize;
                        let expert_stride_bytes = align_up((d_base + d_bytes) as u64, DATA_ALIGN) as usize;
                        let max_per_slab = max_slab_bytes / expert_stride_bytes;
                        if max_per_slab == 0 {
                            return Err(format!(
                                "{p} single expert size {expert_stride_bytes}B exceeds max slab {max_slab_bytes}B"
                            ));
                        }
                        let n_slabs = (moe.num_experts + max_per_slab - 1) / max_per_slab;
                        let per_slab = (moe.num_experts + n_slabs - 1) / n_slabs;

                        let mut expert_slabs = Vec::with_capacity(n_slabs);
                        let mut e_start = 0usize;
                        while e_start < moe.num_experts {
                            let e_end = (e_start + per_slab).min(moe.num_experts);
                            let cnt = e_end - e_start;
                            let raw_bytes = cnt * expert_stride_bytes;
                            let upload_bytes = align_up(raw_bytes as u64, 256).max(256) as usize;
                            exp_stage.resize(upload_bytes, 0);
                            if upload_bytes > raw_bytes {
                                exp_stage[raw_bytes..upload_bytes].fill(0);
                            }
                            for local_e in 0..cnt {
                                let eid = e_start + local_e;
                                let dst = &mut exp_stage[local_e * expert_stride_bytes..(local_e + 1) * expert_stride_bytes];
                                let g_src = &gt.bytes[eid * gt.expert_stride..eid * gt.expert_stride + g_bytes];
                                let u_src = &ut.bytes[eid * ut.expert_stride..eid * ut.expert_stride + u_bytes];
                                let d_src = &dt.bytes[eid * dt.expert_stride..eid * dt.expert_stride + d_bytes];
                                dst[g_base..g_base + g_bytes].copy_from_slice(g_src);
                                dst[u_base..u_base + u_bytes].copy_from_slice(u_src);
                                dst[d_base..d_base + d_bytes].copy_from_slice(d_src);
                            }
                            let buf = vk.upload_device_buffer(&exp_stage[..upload_bytes])?;
                            let moe_slab_idx = moe_slabs.len();
                            moe_slabs.push(buf);
                            expert_slabs.push(VkExpertSlabRange {
                                moe_slab_idx,
                                e_start: e_start as u32,
                                e_end: e_end as u32,
                            });
                            // Release source mmap pages immediately so peak RSS stays near archive size.
                            madvise_dontneed_slice(&gt.bytes[e_start * gt.expert_stride..e_end * gt.expert_stride]);
                            madvise_dontneed_slice(&ut.bytes[e_start * ut.expert_stride..e_end * ut.expert_stride]);
                            madvise_dontneed_slice(&dt.bytes[e_start * dt.expert_stride..e_end * dt.expert_stride]);
                            e_start = e_end;
                        }

                        (
                            router_slab_idx,
                            post_attn_norm_f32,
                            router_slab_idx,
                            post_ffn_norm_f32,
                            VkFfnSpec::Moe {
                                router_slab_idx,
                                router_vec4: router_f32 / 4,
                                bias_f32,
                                gu_kind,
                                down_kind,
                                gu_had_log2: gt.had_log2,
                                down_had_log2: dt.had_log2,
                                expert_stride_words: (expert_stride_bytes / 4) as u32,
                                g_qs_rel: (g_base / 4) as u32,
                                g_hi1_rel: ((g_base + g_hi1_off) / 4) as u32,
                                g_sc_rel: ((g_base + g_sc_off) / 4) as u32,
                                u_qs_rel: (u_base / 4) as u32,
                                u_hi1_rel: ((u_base + u_hi1_off) / 4) as u32,
                                u_sc_rel: ((u_base + u_sc_off) / 4) as u32,
                                d_qs_rel: (d_base / 4) as u32,
                                d_hi1_rel: ((d_base + d_hi1_off) / 4) as u32,
                                d_sc_rel: ((d_base + d_sc_off) / 4) as u32,
                                expert_slabs,
                                shared,
                            },
                        )
                    }
                }
            } else {
                if moe_mode == Qwen35MoeMode::AegonBounded {
                    bounded_expert_names.push(ExpertNames::dense_placeholder());
                    bounded_routers.push(Vec::new());
                    bounded_biases.push(Vec::new());
                    bounded_post_norms.push(Vec::new());
                }
                let g_name = format!("{p}.ffn_gate.weight");
                let u_name = format!("{p}.ffn_up.weight");
                let d_name = format!("{p}.ffn_down.weight");
                let ffn_gu_bytes = packed_f32_bytes(cfg.hidden_size)
                    + packed_matrix_bytes(&weights, &g_name)?
                    + packed_matrix_bytes(&weights, &u_name)?;
                let gu_slab_idx =
                    flush_if_needed(&mut slabs, &mut sb, &mut pending_release, ffn_gu_bytes)?;
                let post_attn_norm_f32 =
                    sb.push_f32_vec(&weights, &format!("{p}.post_attention_norm.weight"))?;
                let gate = push_matrix_auto(&mut sb, &weights, &g_name)?;
                let up = push_matrix_auto(&mut sb, &weights, &u_name)?;
                if up.had_log2 != gate.had_log2 {
                    return Err(format!("mismatched had_log2 between {g_name} and {u_name}"));
                }

                let ffn_down_bytes = packed_matrix_bytes(&weights, &d_name)?
                    + if sandwich_norm { packed_f32_bytes(cfg.hidden_size) } else { 0 };
                let down_slab_idx =
                    flush_if_needed(&mut slabs, &mut sb, &mut pending_release, ffn_down_bytes)?;
                let down = push_matrix_auto(&mut sb, &weights, &d_name)?;
                let post_ffn_norm_f32 = if sandwich_norm {
                    sb.push_f32_vec(&weights, &format!("{p}.post_ffn_norm.weight"))?
                } else {
                    u32::MAX
                };
                pending_release.extend([g_name, u_name, d_name]);
                (
                    gu_slab_idx,
                    post_attn_norm_f32,
                    down_slab_idx,
                    post_ffn_norm_f32,
                    VkFfnSpec::Dense {
                        gu_slab_idx,
                        down_slab_idx,
                        gate,
                        up,
                        down,
                    },
                )
            };

            layers.push(VkQwen35Layer {
                attn_slab_idx,
                post_op_norm_slab_idx,
                post_attn_norm_slab_idx,
                post_ffn_norm_slab_idx,
                attn_norm_f32,
                post_op_norm_f32,
                post_attn_norm_f32,
                post_ffn_norm_f32,
                spec,
                ffn,
            });
        }
        drop(exp_stage);
        if !sb.data.is_empty() {
            slabs.push(sb.upload(&vk)?);
            for name in pending_release.drain(..) {
                release_matrix_pages(&weights, &name);
            }
        }
        for (i, s) in slabs.iter().chain(moe_slabs.iter()).enumerate() {
            if s.size > vk.max_storage_buffer_range as usize {
                return Err(format!(
                    "weight slab {i} size {} exceeds maxStorageBufferRange {}",
                    s.size, vk.max_storage_buffer_range
                ));
            }
        }

        // Pack final_norm + row-chunked lm_head (each chunk <= 112 MiB < 128 MiB Adreno/Mali SSBO limit)
        let mut norm_sb = SlabBuilder::new();
        let final_norm_f32 = norm_sb.push_f32_vec(&weights, "output_norm.weight")?;
        let final_norm_slab = norm_sb.upload(&vk)?;
        let lm_name = if cfg.tie_word_embeddings {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        let lm_chunks = build_lm_head_chunks_auto(&vk, &weights, lm_name)?;
        release_matrix_pages(&weights, lm_name);

        let (moe_slot_pipes, moe_expert_layouts, moe_lut_buf, bounded_moe) =
            if moe_mode != Qwen35MoeMode::LegacyResident {
                let moe = cfg.moe.as_ref().unwrap();
                let pipes = MoeSlotPipelines::new(&vk)?;
                let layouts = [
                    ExpertFormatLayout::for_dtype(
                        ExpertDType::Q2G64,
                        cfg.hidden_size,
                        moe.expert_intermediate,
                    ),
                    ExpertFormatLayout::for_dtype(
                        ExpertDType::Q2G32,
                        cfg.hidden_size,
                        moe.expert_intermediate,
                    ),
                    ExpertFormatLayout::for_dtype(
                        ExpertDType::Q3G32,
                        cfg.hidden_size,
                        moe.expert_intermediate,
                    ),
                    ExpertFormatLayout::for_dtype(
                        ExpertDType::Q4G32,
                        cfg.hidden_size,
                        moe.expert_intermediate,
                    ),
                ];
                let lut_buf = if moe_mode == Qwen35MoeMode::AegonResident {
                    Some(upload_lut_words(&vk, &moe_lut_words)?)
                } else {
                    None
                };
                let bdata = if moe_mode == Qwen35MoeMode::AegonBounded {
                    Some(Qwen35BoundedModelData {
                        expert_names: bounded_expert_names,
                        routers_f32: bounded_routers,
                        biases_f32: bounded_biases,
                        post_attn_norms_f32: bounded_post_norms,
                        max_expert_bytes: bounded_max_expert_bytes,
                        min_cache_slots: budget_plan.min_cache_slots,
                        mem_at_load,
                    })
                } else {
                    None
                };
                (Some(pipes), layouts, lut_buf, bdata)
            } else {
                let zero = ExpertFormatLayout {
                    gate_words: 0,
                    up_words: 0,
                    gate_hi1_words: 0,
                    gate_sc_words: 0,
                    down_hi1_words: 0,
                    down_sc_words: 0,
                };
                (None, [zero; 4], None, None)
            };

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            vk,
            slabs,
            moe_slabs,
            layers,
            final_norm_slab,
            final_norm_f32,
            lm_chunks,
            state_total_f32: st_f32,
            num_kv_bufs,
            any_moe_down_had,
            max_ctx,
            moe_mode,
            moe_slot_pipes,
            moe_expert_layouts,
            moe_lut_buf,
            bounded_moe,
        })
    }
}

impl Qwen35VulkanModel {
    /// Borrow the target's `lm_head` GPU chunks (`[vocab_size, hidden_size]`).
    pub fn lm_chunks(&self) -> &[MixedLmHeadChunk] {
        &self.lm_chunks
    }
}

impl Drop for Qwen35VulkanModel {
    fn drop(&mut self) {
        if let Some(pipes) = self.moe_slot_pipes.take() {
            pipes.destroy(&self.vk);
        }
        if let Some(lut) = self.moe_lut_buf.take() {
            self.vk.free_buffer(lut);
        }
        for s in self.slabs.drain(..) {
            self.vk.free_buffer(s);
        }
        for s in self.moe_slabs.drain(..) {
            self.vk.free_buffer(s);
        }
        for c in self.lm_chunks.drain(..) {
            self.vk.free_buffer(c.slab);
        }
        let fn_slab = std::mem::replace(
            &mut self.final_norm_slab,
            VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() },
        );
        if fn_slab.buffer != 0 {
            self.vk.free_buffer(fn_slab);
        }
    }
}

const VMAX_BASE: usize = 8;
const VMAX_DENSE: usize = 16;

/// Maximum verify batch size for a `Qwen35Config`. Dense non-MoE, non-DeltaNet models
/// (e.g. LFM3-1.7B, LFM2.5, MiniCPM5-2B, Granite) support up to 16 rows for tree/block verify;
/// MoE and DeltaNet models keep 8 so their replay/routing buffers do not grow unnecessarily.
#[inline]
fn session_vmax(cfg: &Qwen35Config) -> usize {
    if cfg.moe.is_some() {
        return VMAX_BASE;
    }
    let has_deltanet = (0..cfg.num_hidden_layers).any(|l| cfg.layer_kind(l) == DenseLayerKind::DeltaNet);
    if has_deltanet { VMAX_BASE } else { VMAX_DENSE }
}

enum Qwen35OutMode<'a> {
    NoLogits,
    FullLogitsSingle,
    FullLogitsBatch(&'a mut Vec<Vec<f32>>),
    Argmax(&'a mut Vec<u32>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateElemKind {
    F32,
    F16,
    I8,
}

#[derive(Clone, Debug)]
pub struct LayerBufferSlice {
    pub layer: usize,
    pub kind: &'static str,
    pub byte_offset: usize,
    pub byte_len: usize,
    pub elem_kind: StateElemKind,
}

pub struct Qwen35VulkanSession {
    pub model: Arc<Qwen35VulkanModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pub rope_delta: i64,
    vmax: usize,
    state_buf: Option<VkBuf>,
    kv_bufs: Vec<VkBuf>,
    kv_q8_words: usize,
    kv_sc_words: usize,
    kv_buf_u32: usize,
    kv_k_q8: u32,
    kv_k_sc: u32,
    kv_v_q8: u32,
    kv_v_sc: u32,
    act_buf: VkBuf,
    io_buf: VkBuf, // host-visible: [h_in(align16(hs)), logits(vocab), ids(16), h_batch(VMAX*hs), hidden(VMAX*hs), rope_meta(16)]
    logits_dev_buf: VkBuf, // device-local: VMAX * vocab_size f32
    argmax_val_buf: VkBuf, // device-local: VMAX * 256 f32
    argmax_idx_buf: VkBuf, // device-local: VMAX * 256 u32
    // f32 offsets inside act_buf (all 16-float aligned for vec4 access, sized for VMAX = 8!)
    off_h: u32,
    off_norm: u32,
    off_qkv: u32,
    off_conv: u32,
    off_z: u32,
    off_k: u32,
    off_v: u32,
    off_attn_out: u32,
    off_o: u32,
    off_mlp_act: u32,
    off_mlp_up: u32,
    off_rot: u32,
    // MoE decode/verify scratch regions inside act_buf and metadata buffer
    moe_meta_buf: Option<VkBuf>,
    off_router_logits: u32,
    off_moe_mid: u32,
    off_moe_mid_rot: u32,
    off_moe_out: u32,
    moe_ids_u32: u32,
    moe_w_f32: u32,
    // Per-DeltaNet-layer replay region inside act_buf: [qkv(VMAX*qkv_dim), alpha(VMAX*n_vh), beta(VMAX*n_vh)]
    off_dn_replay: u32,
    dn_replay_qkv_stride: u32,
    dn_replay_ab_stride: u32,
    dn_replay_layer_stride: u32,
    // Per-ShortConv-layer replay region inside act_buf: [u(VMAX*hs)]
    off_sc_replay: u32,
    sc_replay_layer_stride: u32,
    off_rope: u32,
    io_rope_f32: u32,
    io_logits_f32: u32,
    io_ids_u32: u32,
    io_h_batch_f32: u32,
    io_hidden_f32: u32,
    // Lazily allocated only when b > 1 speculative verification is used
    verify_io_buf: Option<VkBuf>,   // host-visible: VMAX * vocab_size f32 (only for full-logits B>1)
    verify_snap_buf: Option<VkBuf>, // exact same size/layout as state_buf (t=0 post-step snapshot)
    verify_pending_batch: usize,
    verify_h_tmp: Vec<f32>,
    verify_hidden_buf: Vec<f32>,
    verify_hidden_rows: usize,
    prefill_hidden_window: usize,
    prefill_hidden_first_pos: usize,
    prefill_hidden_buf: Vec<f32>,
    // Optional DSpark aux-hidden tap (zero allocations & zero cost when aux_layers is empty)
    aux_layers: Vec<usize>,
    aux_layer_slot: Vec<Option<u32>>,
    aux_host_readback: bool,
    p_aux_tap: Option<VkPipelineObj>,
    aux_verify_dev: Option<VkBuf>,
    aux_verify_host_buf: Option<VkBuf>,
    aux_verify_host: Vec<f32>,
    aux_verify_rows: usize,
    handoff_staging: Option<VkHostBuf>,
    pending_staging: Option<PendingHostBuf>,
    last_handoff_phases: HandoffPhaseTimings,
    bounded_moe: Option<Qwen35BoundedSessionState>,
    logits_valid: bool,
    pub logits: Vec<f32>,
}

unsafe impl Send for Qwen35VulkanSession {}

impl Qwen35VulkanSession {
    pub fn new(model: Arc<Qwen35VulkanModel>, max_ctx: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qkv_dim = cfg.ssm_qkv_dim();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inner = cfg.ssm_inner_size;

        let effective_ctx = max_ctx.min(model.max_ctx);
        let state_bytes = model.state_total_f32 * 4;
        let kv_q8_words = effective_ctx * (kv_dim / 4);
        let kv_sc_words = effective_ctx * (kv_dim / 64);
        let kv_buf_u32 = 2 * (kv_q8_words + kv_sc_words);
        let kv_k_q8 = 0u32;
        let kv_k_sc = kv_q8_words as u32;
        let kv_v_q8 = kv_k_sc + kv_sc_words as u32;
        let kv_v_sc = kv_v_q8 + kv_q8_words as u32;
        let kv_bytes = kv_buf_u32 * 4;
        if model.num_kv_bufs > 0 && kv_bytes > model.vk.max_storage_buffer_range as usize {
            return Err(format!(
                "KV buffer size {} bytes at max_ctx={effective_ctx} exceeds maxStorageBufferRange {}",
                kv_bytes, model.vk.max_storage_buffer_range
            ));
        }

        // On UMA (Adreno), host_visible=true is DEVICE_LOCAL|HOST_VISIBLE; on discrete GPUs,
        // host_visible=false puts state_buf & kv_bufs in fast GDDR VRAM instead of PCIe RAM!
        let host_vis_state = model.vk.is_uma;
        let state_buf = if state_bytes > 0 {
            Some(model.vk.alloc_buffer(state_bytes, host_vis_state)?)
        } else {
            None
        };
        let mut kv_bufs = Vec::with_capacity(model.num_kv_bufs);
        for _ in 0..model.num_kv_bufs {
            let kb = model.vk.alloc_buffer(kv_bytes.max(256), host_vis_state)?;
            kv_bufs.push(kb);
        }
        if host_vis_state {
            if let Some(sb) = &state_buf {
                unsafe { ptr::write_bytes(sb.mapped, 0, state_bytes) };
            }
            for kb in &kv_bufs {
                unsafe { ptr::write_bytes(kb.mapped, 0, kv_bytes) };
            }
        } else {
            let mut to_zero: Vec<(&VkBuf, usize)> = Vec::with_capacity(1 + kv_bufs.len());
            if let Some(sb) = &state_buf {
                to_zero.push((sb, state_bytes));
            }
            for kb in &kv_bufs {
                if kv_bytes > 0 {
                    to_zero.push((kb, kv_bytes));
                }
            }
            if !to_zero.is_empty() {
                model.vk.fill_zero_sync(&to_zero)?;
            }
        }

        let vmax = session_vmax(cfg);
        let has_shortconv = model.layers.iter().any(|l| matches!(l.spec, VkLayerSpec::ShortConv { .. }));
        let has_head_gate = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);
        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let off_h = cur; cur = align16(cur + (vmax * hs) as u32);
        let off_norm = cur; cur = align16(cur + (vmax * hs) as u32);
        let off_qkv = cur; cur = align16(cur + (vmax * qkv_dim.max(cfg.attn_q_rows()).max(if has_shortconv { 3 * hs } else { 0 })) as u32);
        let off_conv = cur; cur = align16(cur + (vmax * qkv_dim.max(q_dim)) as u32);
        let off_z = cur; cur = align16(cur + (vmax * inner.max(if cfg.gated_attention { q_dim } else { 0 }).max(if has_head_gate { cfg.num_attention_heads } else { 0 })) as u32);
        let off_k = cur; cur = align16(cur + (vmax * kv_dim) as u32);
        let off_v = cur; cur = align16(cur + (vmax * kv_dim) as u32);
        let off_attn_out = cur; cur = align16(cur + (vmax * q_dim.max(inner).max(if has_shortconv { hs } else { 0 })) as u32);
        let off_o = cur; cur = align16(cur + (vmax * hs) as u32);
        let moe_shared_inter = cfg.moe.as_ref().map(|m| m.shared_intermediate).unwrap_or(0);
        let mlp_inter = inter.max(moe_shared_inter);
        let off_mlp_act = cur; cur = align16(cur + (vmax * mlp_inter) as u32);
        let off_mlp_up = cur; cur = align16(cur + (vmax * mlp_inter) as u32);
        let max_rot = hs.max(mlp_inter).max(q_dim).max(inner).max(16);
        let off_rot = cur; cur = align16(cur + (vmax * max_rot) as u32);

        let (moe_meta_buf, off_router_logits, off_moe_mid, off_moe_mid_rot, off_moe_out, moe_ids_u32, moe_w_f32) =
            if let Some(moe) = &cfg.moe {
                let r_off = cur;
                cur = align16(cur + (vmax * moe.num_experts) as u32);
                let mid_off = cur;
                cur = align16(cur + (vmax * moe.top_k * moe.expert_intermediate) as u32);
                let mid_rot_off = if model.any_moe_down_had {
                    let o = cur;
                    cur = align16(cur + (vmax * moe.top_k * moe.expert_intermediate) as u32);
                    o
                } else {
                    mid_off
                };
                let out_off = cur;
                cur = align16(cur + (vmax * moe.top_k * hs) as u32);
                let ids_off = 0u32;
                let w_off = align16((vmax * moe.top_k) as u32);
                let meta_words = align16(w_off + (vmax * moe.top_k) as u32).max(64);
                let buf = model.vk.alloc_buffer(meta_words as usize * 4, false)?;
                (Some(buf), r_off, mid_off, mid_rot_off, out_off, ids_off, w_off)
            } else {
                (None, 0, 0, 0, 0, 0, 0)
            };

        let dn_layers = model.layers.iter().filter(|l| matches!(l.spec, VkLayerSpec::DeltaNet { .. })).count();
        let dn_replay_qkv_stride = align16((vmax * qkv_dim) as u32);
        let dn_replay_ab_stride = align16((vmax * cfg.ssm_num_v_heads) as u32);
        let dn_replay_layer_stride = dn_replay_qkv_stride + 2 * dn_replay_ab_stride;
        let off_dn_replay = cur;
        cur = align16(cur + (dn_layers as u32) * dn_replay_layer_stride);
        let sc_layers = model.layers.iter().filter(|l| matches!(l.spec, VkLayerSpec::ShortConv { .. })).count();
        let sc_replay_layer_stride = align16((vmax * hs) as u32);
        let off_sc_replay = cur;
        cur = align16(cur + (sc_layers as u32) * sc_replay_layer_stride);
        let off_rope = cur; cur = align16(cur + 16);

        let act_buf = model.vk.alloc_buffer(cur as usize * 4, false)?;
        let io_logits_f32 = align16(hs as u32);
        let io_ids_u32 = align16(io_logits_f32 + cfg.vocab_size as u32);
        let io_h_batch_f32 = align16(io_ids_u32 + vmax.max(16) as u32);
        let io_hidden_f32 = align16(io_h_batch_f32 + (vmax * hs) as u32);
        let io_rope_f32 = align16(io_hidden_f32 + (vmax * hs) as u32);
        let io_total_f32 = align16(io_rope_f32 + 16) as usize;
        let io_buf = model.vk.alloc_buffer(io_total_f32 * 4, true)?;
        let logits_dev_buf = model.vk.alloc_buffer(vmax * cfg.vocab_size * 4, false)?;
        let argmax_val_buf = model.vk.alloc_buffer(vmax * 256 * 4, false)?;
        let argmax_idx_buf = model.vk.alloc_buffer(vmax * 256 * 4, false)?;

        let bounded_moe = if let Some(bdata) = model.bounded_moe.as_ref() {
            let moe_meta_bytes = moe_meta_buf.as_ref().map_or(0, |b| b.size) as u64;
            let trunk_pinned = model.device_bytes() as u64
                + act_buf.size as u64
                + io_buf.size as u64
                + logits_dev_buf.size as u64
                + argmax_val_buf.size as u64
                + argmax_idx_buf.size as u64
                + moe_meta_bytes
                + VK_CONTEXT_SCRATCH_BYTES;
            let kv_pinned = state_bytes as u64
                + (model.num_kv_bufs as u64).saturating_mul(kv_bytes.max(256) as u64);
            match Qwen35BoundedSessionState::new(
                Arc::clone(&model.vk),
                &model.weights,
                cfg,
                bdata,
                trunk_pinned,
                kv_pinned,
                vmax,
            ) {
                Ok(bs) => Some(bs),
                Err(e) => {
                    if let Some(sb) = state_buf {
                        model.vk.free_buffer(sb);
                    }
                    for kb in kv_bufs {
                        model.vk.free_buffer(kb);
                    }
                    if let Some(mm) = moe_meta_buf {
                        model.vk.free_buffer(mm);
                    }
                    model.vk.free_buffer(act_buf);
                    model.vk.free_buffer(io_buf);
                    model.vk.free_buffer(logits_dev_buf);
                    model.vk.free_buffer(argmax_val_buf);
                    model.vk.free_buffer(argmax_idx_buf);
                    return Err(e);
                }
            }
        } else {
            None
        };

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            rope_delta: 0,
            vmax,
            state_buf,
            kv_bufs,
            kv_q8_words,
            kv_sc_words,
            kv_buf_u32,
            kv_k_q8,
            kv_k_sc,
            kv_v_q8,
            kv_v_sc,
            act_buf,
            io_buf,
            logits_dev_buf,
            argmax_val_buf,
            argmax_idx_buf,
            off_h,
            off_norm,
            off_qkv,
            off_conv,
            off_z,
            off_k,
            off_v,
            off_attn_out,
            off_o,
            off_mlp_act,
            off_mlp_up,
            off_rot,
            moe_meta_buf,
            off_router_logits,
            off_moe_mid,
            off_moe_mid_rot,
            off_moe_out,
            moe_ids_u32,
            moe_w_f32,
            off_dn_replay,
            dn_replay_qkv_stride,
            dn_replay_ab_stride,
            dn_replay_layer_stride,
            off_sc_replay,
            sc_replay_layer_stride,
            off_rope,
            io_rope_f32,
            io_logits_f32,
            io_ids_u32,
            io_h_batch_f32,
            io_hidden_f32,
            verify_io_buf: None,
            verify_snap_buf: None,
            verify_pending_batch: 0,
            verify_h_tmp: vec![0.0f32; vmax * hs],
            verify_hidden_buf: vec![0.0f32; vmax * hs],
            verify_hidden_rows: 0,
            prefill_hidden_window: 0,
            prefill_hidden_first_pos: 0,
            prefill_hidden_buf: Vec::new(),
            aux_layers: Vec::new(),
            aux_layer_slot: Vec::new(),
            aux_host_readback: true,
            p_aux_tap: None,
            aux_verify_dev: None,
            aux_verify_host_buf: None,
            aux_verify_host: Vec::new(),
            aux_verify_rows: 0,
            handoff_staging: None,
            pending_staging: None,
            last_handoff_phases: HandoffPhaseTimings::default(),
            bounded_moe,
            logits_valid: false,
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    pub fn reset(&mut self) {
        if let Some(bs) = &mut self.bounded_moe {
            bs.expert_cache.cancel_all_prefetches();
        }
        self.pos = 0;
        self.rope_delta = 0;
        self.verify_pending_batch = 0;
        self.verify_hidden_rows = 0;
        self.aux_verify_rows = 0;
        self.prefill_hidden_first_pos = 0;
        self.prefill_hidden_buf.clear();
        self.logits_valid = false;
        self.logits.fill(0.0);
        let state_bytes = self.model.state_total_f32 * 4;
        let kv_bytes = self.kv_buf_u32 * 4;
        if self.model.vk.is_uma {
            if let Some(sb) = &self.state_buf {
                unsafe { ptr::write_bytes(sb.mapped, 0, state_bytes) };
            }
            for kb in &self.kv_bufs {
                unsafe { ptr::write_bytes(kb.mapped, 0, kv_bytes) };
            }
        } else {
            let mut to_zero: Vec<(&VkBuf, usize)> = Vec::with_capacity(1 + self.kv_bufs.len());
            if let Some(sb) = &self.state_buf {
                to_zero.push((sb, state_bytes));
            }
            for kb in &self.kv_bufs {
                if kv_bytes > 0 {
                    to_zero.push((kb, kv_bytes));
                }
            }
            if !to_zero.is_empty() {
                let _ = self.model.vk.fill_zero_sync(&to_zero);
            }
        }
    }

    #[inline]
    fn next_rope_pos(&self) -> Result<u32, String> {
        let p = self.pos as i64 + self.rope_delta;
        if p < 0 {
            return Err(format!("invalid negative rotary position {p}"));
        }
        Ok(p as u32)
    }

    /// Unified bit-exact forward pass for `tokens.len() in 1..=self.vmax`.
    /// Every single shader, arithmetic order, and reduction matches bit-for-bit across B = 1..=vmax!
    fn run_forward_batch(
        &mut self,
        tokens: &[u32],
        out_mode: Qwen35OutMode<'_>,
        set_pending_verify: bool,
    ) -> Result<(), String> {
        let b = tokens.len();
        if b == 0 || b > self.vmax {
            return Err(format!("Qwen35 forward batch expects 1..={} tokens", self.vmax));
        }
        let mut rows = [PrefillRow::Token(0); VMAX_DENSE];
        for (row, &tok) in rows.iter_mut().zip(tokens) {
            *row = PrefillRow::Token(tok);
        }
        let rope0 = self.next_rope_pos()?;
        self.run_forward_rows(&rows[..b], [rope0; 3], out_mode, set_pending_verify)
    }

    /// Forward pass of `run_forward_batch` for tokens or ready image rows. `rope` is the rotary
    /// position of the first row. Only a single row may have three different values.
    fn run_forward_rows(
        &mut self,
        rows: &[PrefillRow<'_>],
        rope: RopePos,
        out_mode: Qwen35OutMode<'_>,
        set_pending_verify: bool,
    ) -> Result<(), String> {
        self.run_forward_rows_impl(rows, rope, out_mode, set_pending_verify, false)
    }

    fn run_forward_rows_impl(
        &mut self,
        rows: &[PrefillRow<'_>],
        rope: RopePos,
        out_mode: Qwen35OutMode<'_>,
        set_pending_verify: bool,
        force_aux_host_readback: bool,
    ) -> Result<(), String> {
        let b = rows.len();
        debug_assert!((1..=self.vmax).contains(&b));
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let is_uniform_rope = rope == [rope[0]; 3];
        debug_assert!(is_uniform_rope || b == 1);
        let rope_pc_pos = if is_uniform_rope { rope[0] } else { self.off_rope | 0x8000_0000 };
        let m = Arc::clone(&self.model);
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs = cfg.hidden_size;
        let hs_u = hs as u32;
        let qkv_dim = cfg.ssm_qkv_dim();
        let qkv_u = qkv_dim as u32;
        let inner = cfg.ssm_inner_size;
        let inner_u = inner as u32;
        let qk_u = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let q_u = q_dim as u32;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let kv_u = kv_dim as u32;
        let eps = cfg.rms_norm_eps;
        let b_u = b as u32;
        let compute_logits = !matches!(out_mode, Qwen35OutMode::NoLogits);

        if b > 1 && self.verify_snap_buf.is_none() && m.state_total_f32 > 0 {
            self.verify_snap_buf = Some(vk.alloc_buffer(m.state_total_f32 * 4, vk.is_uma)?);
        }
        if b > 1 && matches!(out_mode, Qwen35OutMode::FullLogitsBatch(_)) && self.verify_io_buf.is_none() {
            self.verify_io_buf = Some(vk.alloc_buffer(self.vmax * cfg.vocab_size * 4, true)?);
        }

        let prof = vk.is_profiling();
        let t_cpu0 = if prof { Some(std::time::Instant::now()) } else { None };
        for (t, row) in rows.iter().enumerate() {
            let dst = &mut self.verify_h_tmp[t * hs..(t + 1) * hs];
            match *row {
                PrefillRow::Token(tid) => m.weights.lookup_row_f32("token_embd.weight", tid as usize, dst)?,
                PrefillRow::Embed(embed) => dst.copy_from_slice(embed),
            }
        }
        let h_in_byte_off = self.io_h_batch_f32 as usize * 4;
        unsafe {
            ptr::copy_nonoverlapping(
                self.verify_h_tmp.as_ptr() as *const u8,
                self.io_buf.mapped.add(h_in_byte_off),
                b * hs * 4,
            );
            if !is_uniform_rope {
                let meta: [f32; 5] = [
                    (3 * cfg.mrope_sections[1]) as f32,
                    (3 * cfg.mrope_sections[2]) as f32,
                    rope[0] as f32,
                    rope[1] as f32,
                    rope[2] as f32,
                ];
                let dst = self.io_buf.mapped.add(self.io_rope_f32 as usize * 4);
                ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, dst, meta.len() * 4);
            }
        }
        let t_cpu1 = if prof { Some(std::time::Instant::now()) } else { None };

        vk.begin_batch()?;
        if prof { vk.prof_begin(); }
        vk.cmd_copy(&self.io_buf, h_in_byte_off, &self.act_buf, self.off_h as usize * 4, b * hs * 4);
        if !is_uniform_rope {
            vk.cmd_copy(
                &self.io_buf,
                self.io_rope_f32 as usize * 4,
                &self.act_buf,
                self.off_rope as usize * 4,
                5 * 4,
            );
        }
        vk.barrier_transfer();
        if prof { vk.prof_mark("upload"); }

        // Pre-compute layer 0's pre-attention RMSNorm; subsequent layers fuse it into prior layer's FFN epilogue!
        if !m.layers.is_empty() {
            let l0 = &m.layers[0];
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, &m.slabs[l0.attn_slab_idx], &self.act_buf],
                &RmsNormPush {
                    group_size: hs_u,
                    x_off: self.off_h,
                    w_off: l0.attn_norm_f32 | 0x8000_0000,
                    y_off: self.off_norm,
                    eps,
                },
                b_u, 1, 1,
            )?;
            vk.barrier();
            if prof { vk.prof_mark("norm"); }
        }

        let save_snap_flag = u32::from(b > 1 && self.verify_snap_buf.is_some());

        let mut dn_idx = 0u32;
        let mut sc_idx = 0u32;
        let max_submit_macs = vk.max_submit_macs();
        let mut accum_macs = 0u64;
        let is_bounded_moe = m.moe_mode == Qwen35MoeMode::AegonBounded;
        let mut pending_lookahead_from_layer: Option<usize> = None;
        for (l_idx, layer) in m.layers.iter().enumerate() {
            let l_macs = qwen35_layer_macs(cfg, layer, b, pos0);
            if !is_bounded_moe && accum_macs > 0 && accum_macs.saturating_add(l_macs) > max_submit_macs {
                vk.split_submit()?;
                accum_macs = 0;
            }
            accum_macs = accum_macs.saturating_add(l_macs);
            let attn_slab = &m.slabs[layer.attn_slab_idx];
            let post_op_norm_slab = &m.slabs[layer.post_op_norm_slab_idx];
            let post_attn_norm_slab = &m.slabs[layer.post_attn_norm_slab_idx];
            let post_ffn_norm_slab = &m.slabs[layer.post_ffn_norm_slab_idx];

            match &layer.spec {
                VkLayerSpec::DeltaNet {
                    qkv, gate, ssm_out,
                    ssm_alpha_vec4, ssm_beta_vec4, ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                    state_conv_f32, state_s_f32,
                } => {
                    let state_buf = self.state_buf.as_ref().expect("DeltaNet layer requires state_buf");
                    let snap_ref: &VkBuf = self.verify_snap_buf.as_ref().unwrap_or(state_buf);
                    let qkv_off = self.off_dn_replay + dn_idx * self.dn_replay_layer_stride;
                    let alpha_off = qkv_off + self.dn_replay_qkv_stride;
                    let beta_off = alpha_off + self.dn_replay_ab_stride;
                    dn_idx += 1;

                    let in_x = if qkv.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, qkv.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    vk.dispatch_mat_verify(attn_slab, qkv, None, &self.act_buf, &self.act_buf, in_x / 4, qkv_off, b_u, qkv.rows, 1.0, 0, 0)?;
                    vk.dispatch_mat_verify(attn_slab, gate, None, &self.act_buf, &self.act_buf, in_x / 4, self.off_z, b_u, gate.rows, 1.0, 0, 0)?;
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[attn_slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush { rows: n_vh, cols: hs_u, w_vec4_off: *ssm_alpha_vec4, x_vec4_off: self.off_norm / 4, y_f32_off: alpha_off },
                        n_vh, b_u, 1,
                    )?;
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[attn_slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush { rows: n_vh, cols: hs_u, w_vec4_off: *ssm_beta_vec4, x_vec4_off: self.off_norm / 4, y_f32_off: beta_off },
                        n_vh, b_u, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("dn_proj"); }

                    vk.dispatch(
                        &vk.p_conv_silu_verify,
                        &[&self.act_buf, attn_slab, state_buf, &self.act_buf, snap_ref],
                        &ConvSiluVerifyPush {
                            qkv_dim: qkv_u,
                            in_off: qkv_off,
                            w_off: *ssm_conv1d_f32,
                            hist_off: *state_conv_f32,
                            out_off: self.off_conv,
                            batch: b_u,
                            save_snap: save_snap_flag,
                        },
                        (qkv_u + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("conv"); }

                    // vk_deltanet_verify has fixed 4-token shared arrays, so chunk >4 tokens in groups of 4.
                    let mut t_off = 0u32;
                    while t_off < b_u {
                        let chunk = (b_u - t_off).min(4);
                        let flags = if t_off == 0 { save_snap_flag } else { 0 };
                        vk.dispatch(
                            &vk.p_deltanet_verify,
                            &[&self.act_buf, attn_slab, state_buf, &self.act_buf, snap_ref],
                            &DeltaNetVerifyPush {
                                n_kh: cfg.ssm_num_k_heads as u32,
                                n_vh,
                                d_k: cfg.ssm_state_size as u32,
                                d_v: cfg.ssm_v_head_dim() as u32,
                                q_off: self.off_conv + t_off * qkv_u,
                                k_off: self.off_conv + qk_u + t_off * qkv_u,
                                v_off: self.off_conv + 2 * qk_u + t_off * qkv_u,
                                z_off: self.off_z + t_off * inner_u,
                                alpha_off: alpha_off + t_off * n_vh,
                                beta_off: beta_off + t_off * n_vh,
                                ssm_a_off: *ssm_a_f32,
                                dt_bias_off: *ssm_dt_bias_f32,
                                ssm_norm_off: *ssm_norm_f32,
                                state_s_off: *state_s_f32,
                                y_off: self.off_attn_out + t_off * inner_u,
                                use_sigmoid_gate: 0,
                                eps,
                                batch: chunk,
                                qkv_stride: qkv_u,
                                z_stride: inner_u,
                                ab_stride: n_vh,
                                flags,
                            },
                            n_vh, 1, 1,
                        )?;
                        vk.barrier();
                        t_off += chunk;
                    }
                    if prof { vk.prof_mark("deltanet"); }

                    let out_x = if ssm_out.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, b_u * ssm_out.cols, ssm_out.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_attn_out
                    };
                    vk.dispatch_mat_verify(attn_slab, ssm_out, None, &self.act_buf, &self.act_buf, out_x / 4, self.off_o, b_u, ssm_out.rows, 1.0, 0, 0)?;
                    vk.barrier();
                    if prof { vk.prof_mark("dn_out"); }
                }
                VkLayerSpec::FullAttn {
                    q, k, v, o, q_norm_f32, k_norm_f32,
                    head_gate_vec4, sliding_window, rotary_dim, rope_theta, kv_buf_idx,
                } => {
                    let kvb = &self.kv_bufs[*kv_buf_idx];
                    let gate_off = if cfg.gated_attention { self.off_z } else { u32::MAX };
                    let n_heads_u = cfg.num_attention_heads as u32;
                    let in_x = if q.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, q.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    vk.dispatch_mat_verify(attn_slab, q, None, &self.act_buf, &self.act_buf, in_x / 4, self.off_qkv, b_u, q.rows, 1.0, 0, 0)?;
                    vk.dispatch_mat_verify(attn_slab, k, None, &self.act_buf, &self.act_buf, in_x / 4, self.off_k, b_u, k.rows, 1.0, 0, 0)?;
                    vk.dispatch_mat_verify(attn_slab, v, None, &self.act_buf, &self.act_buf, in_x / 4, self.off_v, b_u, v.rows, 1.0, 0, 0)?;
                    if *head_gate_vec4 != u32::MAX {
                        vk.dispatch(
                            &vk.p_f32_gemv,
                            &[attn_slab, &self.act_buf, &self.act_buf],
                            &F32GemvPush {
                                rows: n_heads_u,
                                cols: hs_u,
                                w_vec4_off: *head_gate_vec4,
                                x_vec4_off: self.off_norm / 4,
                                y_f32_off: self.off_z,
                            },
                            n_heads_u, b_u, 1,
                        )?;
                    }
                    vk.barrier();
                    if prof { vk.prof_mark("attn_qkv"); }

                    vk.dispatch(
                        &vk.p_qknorm_rope_q8,
                        &[&self.act_buf, attn_slab, &self.act_buf, kvb],
                        &QkNormRopeQ8Push {
                            n_heads: n_heads_u,
                            n_kv: cfg.num_key_value_heads as u32,
                            hd: cfg.head_dim as u32,
                            rope_angles: *rotary_dim / 2,
                            rope_pair_stride: *rotary_dim / 2,
                            rope_denom: *rotary_dim,
                            q_in_off: self.off_qkv,
                            k_in_off: self.off_k,
                            v_in_off: self.off_v,
                            q_out_off: self.off_conv,
                            gate_out_off: gate_off,
                            q_norm_off: *q_norm_f32,
                            k_norm_off: *k_norm_f32,
                            kv_k_q8_off: self.kv_k_q8,
                            kv_k_sc_off: self.kv_k_sc,
                            kv_v_q8_off: self.kv_v_q8,
                            kv_v_sc_off: self.kv_v_sc,
                            kv_slot: pos0 as u32,
                            kv_stride: kv_u,
                            pos: rope_pc_pos,
                            rope_theta: *rope_theta,
                            eps,
                            norm_v: 0,
                        },
                        (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, b_u, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("rope"); }

                    vk.dispatch_attn_q8(
                        &self.act_buf,
                        kvb,
                        &self.act_buf,
                        &self.act_buf,
                        &AttnQ8Push {
                            n_heads: n_heads_u,
                            n_kv: cfg.num_key_value_heads as u32,
                            hd: cfg.head_dim as u32,
                            kv_stride: kv_u,
                            kv_cap: self.max_ctx as u32,
                            is_sliding: *sliding_window,
                            start_pos: 0,
                            seq_len: (pos0 + 1) as u32,
                            q_off: self.off_conv,
                            k_q8_off: self.kv_k_q8,
                            k_sc_off: self.kv_k_sc,
                            v_q8_off: self.kv_v_q8,
                            v_sc_off: self.kv_v_sc,
                            gate_off,
                            out_off: self.off_attn_out,
                            scale: cfg.attention_scale,
                        },
                        b_u,
                        None,
                    )?;
                    vk.barrier();
                    if *head_gate_vec4 != u32::MAX {
                        vk.dispatch(
                            &vk.p_head_gate,
                            &[&self.act_buf, &self.act_buf],
                            &HeadGatePush {
                                n_heads: n_heads_u,
                                hd: cfg.head_dim as u32,
                                gate_off: self.off_z,
                                out_off: self.off_attn_out,
                            },
                            n_heads_u, b_u, 1,
                        )?;
                        vk.barrier();
                    }
                    if prof { vk.prof_mark("attn"); }

                    let o_x = if o.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, b_u * o.cols, o.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_attn_out
                    };
                    vk.dispatch_mat_verify(attn_slab, o, None, &self.act_buf, &self.act_buf, o_x / 4, self.off_o, b_u, o.rows, 1.0, 0, 0)?;
                    vk.barrier();
                    if prof { vk.prof_mark("attn_o"); }
                }
                VkLayerSpec::ShortConv { in_proj, out_proj, conv_w_f32, kernel, state_conv_f32 } => {
                    let state_buf = self.state_buf.as_ref().expect("ShortConv layer requires state_buf");
                    let snap_ref: &VkBuf = self.verify_snap_buf.as_ref().unwrap_or(state_buf);
                    let u_save_off = if b > 1 {
                        self.off_sc_replay + sc_idx * self.sc_replay_layer_stride
                    } else {
                        u32::MAX
                    };
                    sc_idx += 1;

                    let in_x = if in_proj.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, in_proj.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    vk.dispatch_mat_verify(attn_slab, in_proj, None, &self.act_buf, &self.act_buf, in_x / 4, self.off_qkv, b_u, in_proj.rows, 1.0, 0, 0)?;
                    vk.barrier();
                    if prof { vk.prof_mark("sc_in"); }

                    vk.dispatch(
                        &vk.p_shortconv,
                        &[&self.act_buf, attn_slab, state_buf, &self.act_buf, snap_ref],
                        &ShortConvPush {
                            hs: hs_u,
                            kernel: *kernel,
                            in_off: self.off_qkv,
                            w_off: *conv_w_f32,
                            hist_off: *state_conv_f32,
                            out_off: self.off_attn_out,
                            u_save_off,
                            batch: b_u,
                            flags: save_snap_flag,
                        },
                        (hs_u + 63) / 64, 1, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("sc_conv"); }

                    let out_x = if out_proj.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, b_u * out_proj.cols, out_proj.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_attn_out
                    };
                    vk.dispatch_mat_verify(attn_slab, out_proj, None, &self.act_buf, &self.act_buf, out_x / 4, self.off_o, b_u, out_proj.rows, 1.0, 0, 0)?;
                    vk.barrier();
                    if prof { vk.prof_mark("sc_out"); }
                }
            }

            // Fused optional post_op RMSNorm + residual add (h += o) + post-attention RMSNorm
            vk.dispatch(
                &vk.p_rmsnorm_fuse,
                &[&self.act_buf, post_op_norm_slab, post_attn_norm_slab],
                &RmsNormFusePush {
                    group_size: hs_u,
                    x_off: self.off_o,
                    h_off: self.off_h,
                    y_off: self.off_norm,
                    w1_off: layer.post_op_norm_f32,
                    w2_off: layer.post_attn_norm_f32,
                    eps,
                    x_scale: 1.0,
                    h_scale: 1.0,
                },
                b_u, 1, 1,
            )?;
            vk.barrier();
            if prof { vk.prof_mark("norm"); }

            match &layer.ffn {
                VkFfnSpec::Dense { gu_slab_idx, down_slab_idx, gate, up, down } => {
                    let ffn_gu_slab = &m.slabs[*gu_slab_idx];
                    let ffn_down_slab = &m.slabs[*down_slab_idx];
                    let mlp_x = if gate.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, gate.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    vk.dispatch_mat_verify_glu(
                        ffn_gu_slab,
                        gate,
                        up,
                        &self.act_buf,
                        &self.act_buf,
                        mlp_x / 4,
                        self.off_mlp_act,
                        self.off_mlp_up,
                        b_u,
                        gate.rows,
                        0,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("ffn_gu"); }

                    let down_x = if down.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mlp_act, self.off_rot, b_u * down.cols, down.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_mlp_act
                    };
                    vk.dispatch_mat_verify(ffn_down_slab, down, None, &self.act_buf, &self.act_buf, down_x / 4, self.off_o, b_u, down.rows, 1.0, 0, 0)?;
                    vk.barrier();
                    if prof { vk.prof_mark("ffn_down"); }
                }
                VkFfnSpec::Moe {
                    router_slab_idx,
                    router_vec4,
                    bias_f32,
                    gu_kind,
                    down_kind,
                    gu_had_log2,
                    down_had_log2,
                    expert_stride_words,
                    g_qs_rel,
                    g_hi1_rel,
                    g_sc_rel,
                    u_qs_rel,
                    u_hi1_rel,
                    u_sc_rel,
                    d_qs_rel,
                    d_hi1_rel,
                    d_sc_rel,
                    expert_slabs,
                    shared,
                } => {
                    let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                    let moe_meta = self.moe_meta_buf.as_ref().expect("MoE layer requires moe_meta_buf");
                    let router_slab = &m.slabs[*router_slab_idx];
                    let num_exp_u = moe_cfg.num_experts as u32;
                    let top_k_u = moe_cfg.top_k as u32;
                    let exp_inter_u = moe_cfg.expert_intermediate as u32;

                    if let Some(sh) = shared {
                        let sh_in = if sh.gate.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, sh.gate.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_norm
                        };
                        vk.dispatch_mat_verify_glu(
                            &m.slabs[sh.gu_slab_idx],
                            &sh.gate,
                            &sh.up,
                            &self.act_buf,
                            &self.act_buf,
                            sh_in / 4,
                            self.off_mlp_act,
                            self.off_mlp_up,
                            b_u,
                            sh.gate.rows,
                            0,
                        )?;
                    }
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[router_slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush {
                            rows: num_exp_u,
                            cols: hs_u,
                            w_vec4_off: *router_vec4,
                            x_vec4_off: self.off_norm / 4,
                            y_f32_off: self.off_router_logits,
                        },
                        num_exp_u, b_u, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("moe_route"); }

                    vk.dispatch(
                        &vk.p_moe_topk,
                        &[&self.act_buf, router_slab, moe_meta, moe_meta],
                        &MoeTopkPush {
                            num_experts: num_exp_u,
                            top_k: top_k_u,
                            logits_off: self.off_router_logits,
                            bias_off: *bias_f32,
                            ids_off: self.moe_ids_u32,
                            weights_off: self.moe_w_f32,
                            routed_scaling: moe_cfg.routed_scaling,
                            norm_eps: moe_cfg.norm_eps,
                        },
                        b_u, 1, 1,
                    )?;
                    if let Some(sh) = shared {
                        let sh_down_x = if sh.down.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mlp_act, self.off_rot, b_u * sh.down.cols, sh.down.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_mlp_act
                        };
                        vk.dispatch_mat_verify(
                            &m.slabs[sh.down_slab_idx],
                            &sh.down,
                            None,
                            &self.act_buf,
                            &self.act_buf,
                            sh_down_x / 4,
                            self.off_o,
                            b_u,
                            sh.down.rows,
                            1.0,
                            0,
                            0,
                        )?;
                    }
                    vk.barrier();

                    let routed_in = if *gu_had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, *gu_had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    let glu_pipe = match gu_kind {
                        MatKind::Q4G32 => &vk.p_moe_q4_glu[0],
                        MatKind::Q3G32 => &vk.p_moe_q3_glu[0],
                        MatKind::Q2G32 => &vk.p_moe_q2g32_glu[0],
                        other => return Err(format!("unsupported MoE gate/up expert kind {other:?}")),
                    };
                    let glu_gx = (exp_inter_u + 3) / 4;
                    for es in expert_slabs {
                        vk.dispatch(
                            glu_pipe,
                            &[&m.moe_slabs[es.moe_slab_idx], &self.act_buf, &self.act_buf, moe_meta],
                            &MoeGluPush {
                                rows: exp_inter_u,
                                cols: hs_u,
                                e_start: es.e_start,
                                e_end: es.e_end,
                                expert_stride_words: *expert_stride_words,
                                g_qs_rel: *g_qs_rel,
                                g_hi1_rel: *g_hi1_rel,
                                g_sc_rel: *g_sc_rel,
                                u_qs_rel: *u_qs_rel,
                                u_hi1_rel: *u_hi1_rel,
                                u_sc_rel: *u_sc_rel,
                                x_vec4_off: routed_in / 4,
                                y_f32_off: self.off_moe_mid,
                                route_ids_off: self.moe_ids_u32,
                                counts_off: 0,
                                slots_off: 0,
                                batch: b_u,
                                top_k: top_k_u,
                            },
                            glu_gx, top_k_u, b_u,
                        )?;
                    }
                    vk.barrier();
                    if prof { vk.prof_mark("moe_glu"); }

                    let routed_mid = if *down_had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_moe_mid, self.off_moe_mid_rot, b_u * top_k_u * exp_inter_u, *down_had_log2)?;
                        vk.barrier();
                        self.off_moe_mid_rot
                    } else {
                        self.off_moe_mid
                    };
                    let down_pipe = match down_kind {
                        MatKind::Q4G32 => &vk.p_moe_q4_down[0],
                        MatKind::Q3G32 => &vk.p_moe_q3_down[0],
                        MatKind::Q2G32 => &vk.p_moe_q2g32_down[0],
                        other => return Err(format!("unsupported MoE down expert kind {other:?}")),
                    };
                    let down_gx = (hs_u + 3) / 4;
                    for es in expert_slabs {
                        vk.dispatch(
                            down_pipe,
                            &[&m.moe_slabs[es.moe_slab_idx], &self.act_buf, &self.act_buf, moe_meta, moe_meta],
                            &MoeDownPush {
                                rows: hs_u,
                                cols: exp_inter_u,
                                e_start: es.e_start,
                                e_end: es.e_end,
                                expert_stride_words: *expert_stride_words,
                                d_qs_rel: *d_qs_rel,
                                d_hi1_rel: *d_hi1_rel,
                                d_sc_rel: *d_sc_rel,
                                x_vec4_off: routed_mid / 4,
                                y_f32_off: self.off_moe_out,
                                route_ids_off: self.moe_ids_u32,
                                route_w_off: self.moe_w_f32,
                                counts_off: 0,
                                slots_off: 0,
                                batch: b_u,
                                top_k: top_k_u,
                            },
                            down_gx, top_k_u, b_u,
                        )?;
                    }
                    vk.barrier();
                    if prof { vk.prof_mark("moe_down"); }

                    vk.dispatch(
                        &vk.p_moe_reduce,
                        &[&self.act_buf, &self.act_buf],
                        &MoeReducePush {
                            hs: hs_u,
                            top_k: top_k_u,
                            moe_out_off: self.off_moe_out,
                            shared_off: if shared.is_some() { self.off_o } else { u32::MAX },
                            dst_off: self.off_o,
                            batch: b_u,
                        },
                        (hs_u + 63) / 64, b_u, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("moe_red"); }
                }
                VkFfnSpec::AegonMoeResident {
                    router_slab_idx,
                    router_vec4,
                    bias_f32,
                    res: res_layer,
                    shared,
                } => {
                    let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                    let moe_meta = self.moe_meta_buf.as_ref().expect("MoE layer requires moe_meta_buf");
                    let pipes = m.moe_slot_pipes.as_ref().expect("AegonMoeResident requires moe_slot_pipes");
                    let lut_buf = m.moe_lut_buf.as_ref().expect("AegonMoeResident requires moe_lut_buf");
                    let router_slab = &m.slabs[*router_slab_idx];
                    let num_exp_u = moe_cfg.num_experts as u32;
                    let top_k_u = moe_cfg.top_k as u32;
                    let exp_inter_u = moe_cfg.expert_intermediate as u32;

                    if let Some(sh) = shared {
                        let sh_in = if sh.gate.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, sh.gate.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_norm
                        };
                        vk.dispatch_mat_verify_glu(
                            &m.slabs[sh.gu_slab_idx],
                            &sh.gate,
                            &sh.up,
                            &self.act_buf,
                            &self.act_buf,
                            sh_in / 4,
                            self.off_mlp_act,
                            self.off_mlp_up,
                            b_u,
                            sh.gate.rows,
                            0,
                        )?;
                    }
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[router_slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush {
                            rows: num_exp_u,
                            cols: hs_u,
                            w_vec4_off: *router_vec4,
                            x_vec4_off: self.off_norm / 4,
                            y_f32_off: self.off_router_logits,
                        },
                        num_exp_u, b_u, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("moe_route"); }

                    vk.dispatch(
                        &vk.p_moe_topk,
                        &[&self.act_buf, router_slab, moe_meta, moe_meta],
                        &MoeTopkPush {
                            num_experts: num_exp_u,
                            top_k: top_k_u,
                            logits_off: self.off_router_logits,
                            bias_off: *bias_f32,
                            ids_off: self.moe_ids_u32,
                            weights_off: self.moe_w_f32,
                            routed_scaling: moe_cfg.routed_scaling,
                            norm_eps: moe_cfg.norm_eps,
                        },
                        b_u, 1, 1,
                    )?;
                    if let Some(sh) = shared {
                        let sh_down_x = if sh.down.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mlp_act, self.off_rot, b_u * sh.down.cols, sh.down.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_mlp_act
                        };
                        vk.dispatch_mat_verify(
                            &m.slabs[sh.down_slab_idx],
                            &sh.down,
                            None,
                            &self.act_buf,
                            &self.act_buf,
                            sh_down_x / 4,
                            self.off_o,
                            b_u,
                            sh.down.rows,
                            1.0,
                            0,
                            0,
                        )?;
                    }
                    vk.barrier();

                    dispatch_aegon_resident_decode(
                        vk,
                        pipes,
                        &m.moe_expert_layouts,
                        &m.moe_slabs,
                        lut_buf,
                        &self.act_buf,
                        moe_meta,
                        res_layer,
                        hs_u,
                        exp_inter_u,
                        top_k_u,
                        b_u,
                        self.off_norm,
                        self.off_rot,
                        self.off_moe_mid,
                        self.off_moe_mid_rot,
                        self.off_moe_out,
                        self.moe_ids_u32,
                        self.moe_w_f32,
                        shared.is_some(),
                        self.off_o,
                        prof,
                    )?;
                }
                VkFfnSpec::AegonMoeBounded {
                    router_slab_idx,
                    router_vec4,
                    bias_f32,
                    had_log2,
                    shared,
                } => {
                    let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                    let moe_meta = self.moe_meta_buf.as_ref().expect("MoE layer requires moe_meta_buf");
                    let pipes = m.moe_slot_pipes.as_ref().expect("AegonMoeBounded requires moe_slot_pipes");
                    let bdata = m.bounded_moe.as_ref().expect("AegonMoeBounded requires bounded_moe");
                    let bs = self.bounded_moe.as_mut().expect("AegonMoeBounded session state");
                    let router_slab = &m.slabs[*router_slab_idx];
                    let num_exp_u = moe_cfg.num_experts as u32;
                    let top_k = moe_cfg.top_k;
                    let top_k_u = top_k as u32;
                    let exp_inter_u = moe_cfg.expert_intermediate as u32;
                    let en = &bdata.expert_names[l_idx];
                    let t_rec0 = if bs.profile { Some(std::time::Instant::now()) } else { None };

                    if let Some(sh) = shared {
                        let sh_in = if sh.gate.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, sh.gate.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_norm
                        };
                        vk.dispatch_mat_verify_glu(
                            &m.slabs[sh.gu_slab_idx],
                            &sh.gate,
                            &sh.up,
                            &self.act_buf,
                            &self.act_buf,
                            sh_in / 4,
                            self.off_mlp_act,
                            self.off_mlp_up,
                            b_u,
                            sh.gate.rows,
                            0,
                        )?;
                    }
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[router_slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush {
                            rows: num_exp_u,
                            cols: hs_u,
                            w_vec4_off: *router_vec4,
                            x_vec4_off: self.off_norm / 4,
                            y_f32_off: self.off_router_logits,
                        },
                        num_exp_u, b_u, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_moe_topk,
                        &[&self.act_buf, router_slab, moe_meta, moe_meta],
                        &MoeTopkPush {
                            num_experts: num_exp_u,
                            top_k: top_k_u,
                            logits_off: self.off_router_logits,
                            bias_off: *bias_f32,
                            ids_off: self.moe_ids_u32,
                            weights_off: self.moe_w_f32,
                            routed_scaling: moe_cfg.routed_scaling,
                            norm_eps: moe_cfg.norm_eps,
                        },
                        b_u, 1, 1,
                    )?;
                    if let Some(sh) = shared {
                        let sh_down_x = if sh.down.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mlp_act, self.off_rot, b_u * sh.down.cols, sh.down.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_mlp_act
                        };
                        vk.dispatch_mat_verify(
                            &m.slabs[sh.down_slab_idx],
                            &sh.down,
                            None,
                            &self.act_buf,
                            &self.act_buf,
                            sh_down_x / 4,
                            self.off_o,
                            b_u,
                            sh.down.rows,
                            1.0,
                            0,
                            0,
                        )?;
                    }
                    vk.barrier();

                    let routed_in = if *had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, *had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };

                    // Read back selected expert IDs (and post-attn residual h for L+1 lookahead when B=1).
                    vk.barrier_transfer();
                    vk.cmd_copy(
                        moe_meta,
                        self.moe_ids_u32 as usize * 4,
                        &bs.decode_io,
                        bs.io_ids_u32 as usize * 4,
                        b * top_k * 4,
                    );
                    let next_has_experts = b == 1
                        && bs.lookahead
                        && (l_idx + 1) < bdata.expert_names.len()
                        && bdata.expert_names[l_idx + 1].has_experts;
                    if next_has_experts {
                        vk.cmd_copy(
                            &self.act_buf,
                            self.off_h as usize * 4,
                            &bs.decode_io,
                            bs.io_pred_h_f32 as usize * 4,
                            hs * 4,
                        );
                    }
                    if let Some(t) = t_rec0 {
                        bs.prof_rec_ns += t.elapsed().as_nanos() as u64;
                    }

                    // Submit fused (prev experts + this trunk + router) and wait; overlap L-1->L lookahead.
                    let t_w = if bs.profile { Some(std::time::Instant::now()) } else { None };
                    if let Some(prev_l) = pending_lookahead_from_layer.take() {
                        vk.submit_async()?;
                        bs.expert_cache.retire_stale_prefetches(prev_l);
                        bs.submit_next_layer_lookahead(
                            &m.weights,
                            bdata,
                            prev_l,
                            eps,
                            moe_cfg.num_experts,
                            top_k,
                        );
                        vk.wait_fence()?;
                    } else {
                        vk.submit_and_wait()?;
                    }
                    if let Some(t) = t_w {
                        bs.prof_wait_ns += t.elapsed().as_nanos() as u64;
                    }
                    bs.expert_cache.finish_dgpu_demotes();
                    bs.expert_cache.release_pf_staging();

                    let t_r = if bs.profile { Some(std::time::Instant::now()) } else { None };
                    let n_ids = b * top_k;
                    unsafe {
                        let src = (bs.decode_io.mapped as *const u32).add(bs.io_ids_u32 as usize);
                        ptr::copy_nonoverlapping(src, bs.route_ids_host.as_mut_ptr(), n_ids);
                        if next_has_experts {
                            let psrc = (bs.decode_io.mapped as *const f32).add(bs.io_pred_h_f32 as usize);
                            ptr::copy_nonoverlapping(psrc, bs.pred_hidden.as_mut_ptr(), hs);
                        }
                    }
                    if let Some(t) = t_r {
                        bs.prof_read_ids_ns += t.elapsed().as_nanos() as u64;
                    }
                    if next_has_experts {
                        pending_lookahead_from_layer = Some(l_idx);
                    }

                    let can_single_fit = if b == 1
                        && (vk.is_uma || top_k <= bs.expert_cache.miss_chunk_cap)
                    {
                        if let Some([c0, c1]) = bs.expert_cache.cache.class_capacities() {
                            let mut n0 = 0usize;
                            let mut n1 = 0usize;
                            for &eid in &bs.route_ids_host[..top_k] {
                                if bs.expert_cache.cache.class_of(l_idx, eid) == 0 {
                                    n0 += 1;
                                } else {
                                    n1 += 1;
                                }
                            }
                            n0 <= c0 && n1 <= c1
                        } else {
                            top_k <= bs.expert_cache.cache.capacity()
                        }
                    } else {
                        false
                    };

                    if can_single_fit {
                        let t_p = if bs.profile { Some(std::time::Instant::now()) } else { None };
                        let hit_mask = bs.expert_cache.plan_resolve(
                            &m.weights,
                            l_idx,
                            en,
                            &bs.route_ids_host[..top_k],
                            &mut bs.exp_locs[..top_k],
                            &mut bs.stg_copies,
                            &mut bs.pending_slots,
                            &mut bs.miss_jobs,
                        )?;
                        if let Some(t) = t_p {
                            bs.prof_plan_ns += t.elapsed().as_nanos() as u64;
                        }
                        bs.pf_stg_copies.clear();

                        let do_overlap = bs.overlap_decode
                            && hit_mask != 0
                            && (!bs.miss_jobs.is_empty() || !bs.pending_slots.is_empty());

                        if do_overlap {
                            // Batch A: dispatch T1 hits asynchronously while CPU loads pending + misses.
                            let t_rec_a = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            let mut raw_hits: Vec<(u32, usize, usize, ExpertDType)> = Vec::with_capacity(top_k);
                            for k in 0..top_k {
                                if ((hit_mask >> k) & 1) != 0 {
                                    let eid = bs.route_ids_host[k] as usize;
                                    let (sl, off) = bs.exp_locs[k];
                                    raw_hits.push((k as u32, sl, off, en.dtype_of(eid)));
                                }
                            }
                            let hit_buckets = pack_decode_buckets(&raw_hits, &mut bs.entries_host);
                            let ent_bytes = bs.entries_host.len() * 4;
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    bs.entries_host.as_ptr() as *const u8,
                                    bs.decode_io.mapped.add(bs.io_entries_u32 as usize * 4),
                                    ent_bytes,
                                );
                            }
                            vk.begin_batch()?;
                            let (ent_buf, ent_base_u32) = if vk.is_uma {
                                (&bs.decode_io, bs.io_entries_u32)
                            } else {
                                vk.cmd_copy(
                                    &bs.decode_io,
                                    bs.io_entries_u32 as usize * 4,
                                    &bs.decode_dev_entries,
                                    0,
                                    ent_bytes,
                                );
                                vk.barrier_transfer();
                                (&bs.decode_dev_entries, 0u32)
                            };
                            record_bounded_decode_buckets(
                                vk,
                                pipes,
                                &m.moe_expert_layouts,
                                &bs.expert_cache.slabs,
                                &self.act_buf,
                                moe_meta,
                                ent_buf,
                                ent_base_u32,
                                &hit_buckets,
                                *had_log2,
                                hs_u,
                                exp_inter_u,
                                top_k_u,
                                b_u,
                                routed_in,
                                self.off_moe_mid,
                                self.off_moe_mid_rot,
                                self.off_moe_out,
                                self.moe_w_f32,
                            )?;
                            if let Some(t) = t_rec_a {
                                bs.prof_rec_ns += t.elapsed().as_nanos() as u64;
                            }
                            vk.submit_async()?;

                            // Overlap CPU miss/prefetch I/O with Batch A GPU execution.
                            let t_io = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            for info in bs.pending_slots.drain(..) {
                                bs.expert_cache.finish_pending_slot(
                                    &m.weights,
                                    l_idx,
                                    en,
                                    info,
                                    &mut bs.pf_stg_copies,
                                )?;
                            }
                            if !bs.miss_jobs.is_empty() {
                                bs.expert_cache.execute_miss_jobs(&bs.pool, &bs.miss_jobs)?;
                            }
                            if let Some(t) = t_io {
                                bs.prof_miss_io_ns += t.elapsed().as_nanos() as u64;
                            }
                            let t_wa = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            vk.wait_fence()?;
                            if let Some(t) = t_wa {
                                bs.prof_wait_ns += t.elapsed().as_nanos() as u64;
                            }

                            // Batch B: upload miss staging (dGPU) + dispatch miss slots (stays open!).
                            let t_rec_b = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            vk.begin_batch()?;
                            if !vk.is_uma && (!bs.stg_copies.is_empty() || !bs.pf_stg_copies.is_empty()) {
                                bs.expert_cache
                                    .record_dgpu_demote_copies(&bs.stg_copies, &bs.pf_stg_copies);
                                for c in &bs.stg_copies {
                                    vk.cmd_copy(
                                        &bs.expert_cache.staging,
                                        c.src_off,
                                        &bs.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                for c in &bs.pf_stg_copies {
                                    vk.cmd_copy(
                                        &bs.expert_cache.prefetch_staging,
                                        c.src_off,
                                        &bs.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                vk.barrier_transfer();
                            }
                            let mut raw_misses: Vec<(u32, usize, usize, ExpertDType)> = Vec::with_capacity(top_k);
                            for k in 0..top_k {
                                if ((hit_mask >> k) & 1) == 0 {
                                    let eid = bs.route_ids_host[k] as usize;
                                    let (sl, off) = bs.exp_locs[k];
                                    raw_misses.push((k as u32, sl, off, en.dtype_of(eid)));
                                }
                            }
                            let miss_buckets = pack_decode_buckets(&raw_misses, &mut bs.entries_host);
                            let ent_bytes = bs.entries_host.len() * 4;
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    bs.entries_host.as_ptr() as *const u8,
                                    bs.decode_io.mapped.add(bs.io_entries_u32 as usize * 4),
                                    ent_bytes,
                                );
                            }
                            let (ent_buf, ent_base_u32) = if vk.is_uma {
                                (&bs.decode_io, bs.io_entries_u32)
                            } else {
                                vk.cmd_copy(
                                    &bs.decode_io,
                                    bs.io_entries_u32 as usize * 4,
                                    &bs.decode_dev_entries,
                                    0,
                                    ent_bytes,
                                );
                                vk.barrier_transfer();
                                (&bs.decode_dev_entries, 0u32)
                            };
                            record_bounded_decode_buckets(
                                vk,
                                pipes,
                                &m.moe_expert_layouts,
                                &bs.expert_cache.slabs,
                                &self.act_buf,
                                moe_meta,
                                ent_buf,
                                ent_base_u32,
                                &miss_buckets,
                                *had_log2,
                                hs_u,
                                exp_inter_u,
                                top_k_u,
                                b_u,
                                routed_in,
                                self.off_moe_mid,
                                self.off_moe_mid_rot,
                                self.off_moe_out,
                                self.moe_w_f32,
                            )?;
                            if let Some(t) = t_rec_b {
                                bs.prof_rec_ns += t.elapsed().as_nanos() as u64;
                            }
                        } else {
                            // Single-batch path: finish any misses/prefetches, then dispatch all top_k
                            // slots into one batch that stays open into reduce + next layer's trunk!
                            let t_io = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            for info in bs.pending_slots.drain(..) {
                                bs.expert_cache.finish_pending_slot(
                                    &m.weights,
                                    l_idx,
                                    en,
                                    info,
                                    &mut bs.pf_stg_copies,
                                )?;
                            }
                            if !bs.miss_jobs.is_empty() {
                                bs.expert_cache.execute_miss_jobs(&bs.pool, &bs.miss_jobs)?;
                            }
                            if let Some(t) = t_io {
                                bs.prof_miss_io_ns += t.elapsed().as_nanos() as u64;
                            }
                            let t_rec_s = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            vk.begin_batch()?;
                            if !vk.is_uma && (!bs.stg_copies.is_empty() || !bs.pf_stg_copies.is_empty()) {
                                bs.expert_cache
                                    .record_dgpu_demote_copies(&bs.stg_copies, &bs.pf_stg_copies);
                                for c in &bs.stg_copies {
                                    vk.cmd_copy(
                                        &bs.expert_cache.staging,
                                        c.src_off,
                                        &bs.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                for c in &bs.pf_stg_copies {
                                    vk.cmd_copy(
                                        &bs.expert_cache.prefetch_staging,
                                        c.src_off,
                                        &bs.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                vk.barrier_transfer();
                            }
                            let mut raw_all: Vec<(u32, usize, usize, ExpertDType)> = Vec::with_capacity(top_k);
                            for k in 0..top_k {
                                let eid = bs.route_ids_host[k] as usize;
                                let (sl, off) = bs.exp_locs[k];
                                raw_all.push((k as u32, sl, off, en.dtype_of(eid)));
                            }
                            let all_buckets = pack_decode_buckets(&raw_all, &mut bs.entries_host);
                            let ent_bytes = bs.entries_host.len() * 4;
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    bs.entries_host.as_ptr() as *const u8,
                                    bs.decode_io.mapped.add(bs.io_entries_u32 as usize * 4),
                                    ent_bytes,
                                );
                            }
                            let (ent_buf, ent_base_u32) = if vk.is_uma {
                                (&bs.decode_io, bs.io_entries_u32)
                            } else {
                                vk.cmd_copy(
                                    &bs.decode_io,
                                    bs.io_entries_u32 as usize * 4,
                                    &bs.decode_dev_entries,
                                    0,
                                    ent_bytes,
                                );
                                vk.barrier_transfer();
                                (&bs.decode_dev_entries, 0u32)
                            };
                            record_bounded_decode_buckets(
                                vk,
                                pipes,
                                &m.moe_expert_layouts,
                                &bs.expert_cache.slabs,
                                &self.act_buf,
                                moe_meta,
                                ent_buf,
                                ent_base_u32,
                                &all_buckets,
                                *had_log2,
                                hs_u,
                                exp_inter_u,
                                top_k_u,
                                b_u,
                                routed_in,
                                self.off_moe_mid,
                                self.off_moe_mid_rot,
                                self.off_moe_out,
                                self.moe_w_f32,
                            )?;
                            if let Some(t) = t_rec_s {
                                bs.prof_rec_ns += t.elapsed().as_nanos() as u64;
                            }
                        }
                    } else {
                        // Speculative verify (B=2..8) or tiny-cache multi-wave fallback for B=1.
                        let mut eid_to_slots: Vec<Vec<u32>> = vec![Vec::new(); moe_cfg.num_experts];
                        for slot_idx in 0..n_ids {
                            let eid = bs.route_ids_host[slot_idx] as usize;
                            eid_to_slots[eid].push(slot_idx as u32);
                        }
                        let mut unique_eids: Vec<usize> = Vec::new();
                        let mut unique_u32: Vec<u32> = Vec::new();
                        for (eid, slots) in eid_to_slots.iter().enumerate() {
                            if !slots.is_empty() {
                                unique_eids.push(eid);
                                unique_u32.push(eid as u32);
                            }
                        }
                        bs.expert_cache.prepare_layer_prefetches(l_idx, &unique_u32);
                        let waves = bs.expert_cache.partition_waves(l_idx, &unique_eids);
                        let io_entries_u32 = bs.io_entries_u32;
                        let mut wave_entries_host: Vec<u32> = Vec::with_capacity(n_ids * 2);
                        vk.begin_batch()?;
                        for (wi, wave) in waves.iter().enumerate() {
                            resolve_bounded_wave_and_run(
                                vk,
                                &m.weights,
                                l_idx,
                                en,
                                wave,
                                bs,
                                true,
                                |vk, ec, decode_io, decode_dev_entries, ready, _is_last_chunk| {
                                    let mut raw: Vec<(u32, usize, usize, ExpertDType)> = Vec::new();
                                    for &(sl, off, eid, dt) in ready {
                                        for &slot_idx in &eid_to_slots[eid] {
                                            raw.push((slot_idx, sl, off, dt));
                                        }
                                    }
                                    let buckets = pack_decode_buckets(&raw, &mut wave_entries_host);
                                    let ent_bytes = wave_entries_host.len() * 4;
                                    unsafe {
                                        ptr::copy_nonoverlapping(
                                            wave_entries_host.as_ptr() as *const u8,
                                            decode_io.mapped.add(io_entries_u32 as usize * 4),
                                            ent_bytes,
                                        );
                                    }
                                    let (ent_buf, ent_base_u32) = if vk.is_uma {
                                        (decode_io, io_entries_u32)
                                    } else {
                                        vk.cmd_copy(
                                            decode_io,
                                            io_entries_u32 as usize * 4,
                                            decode_dev_entries,
                                            0,
                                            ent_bytes,
                                        );
                                        vk.barrier_transfer();
                                        (decode_dev_entries, 0u32)
                                    };
                                    record_bounded_decode_buckets(
                                        vk,
                                        pipes,
                                        &m.moe_expert_layouts,
                                        &ec.slabs,
                                        &self.act_buf,
                                        moe_meta,
                                        ent_buf,
                                        ent_base_u32,
                                        &buckets,
                                        *had_log2,
                                        hs_u,
                                        exp_inter_u,
                                        top_k_u,
                                        b_u,
                                        routed_in,
                                        self.off_moe_mid,
                                        self.off_moe_mid_rot,
                                        self.off_moe_out,
                                        self.moe_w_f32,
                                    )
                                },
                            )?;
                            if wi + 1 < waves.len() {
                                let t_w = if bs.profile { Some(std::time::Instant::now()) } else { None };
                                vk.submit_and_wait()?;
                                if let Some(t) = t_w {
                                    bs.prof_wait_ns += t.elapsed().as_nanos() as u64;
                                }
                                bs.expert_cache.finish_dgpu_demotes();
                                bs.expert_cache.release_pf_staging();
                                vk.begin_batch()?;
                            }
                        }
                        bs.expert_cache.retire_layer_predictions(l_idx);
                    }

                    vk.barrier();
                    vk.dispatch(
                        &vk.p_moe_reduce,
                        &[&self.act_buf, &self.act_buf],
                        &MoeReducePush {
                            hs: hs_u,
                            top_k: top_k_u,
                            moe_out_off: self.off_moe_out,
                            shared_off: if shared.is_some() { self.off_o } else { u32::MAX },
                            dst_off: self.off_o,
                            batch: b_u,
                        },
                        (hs_u + 63) / 64, b_u, 1,
                    )?;
                    vk.barrier();
                    accum_macs = 0;
                    bs.prof_layers += 1;
                }
            }

            // Fused optional post_ffn RMSNorm + residual add (h += o) + next layer's attn_norm (or final_norm on last layer)!
            let (next_w2_slab, next_w2_off) = if l_idx + 1 < m.layers.len() {
                let nl = &m.layers[l_idx + 1];
                (&m.slabs[nl.attn_slab_idx], nl.attn_norm_f32)
            } else if compute_logits {
                (&m.final_norm_slab, m.final_norm_f32)
            } else {
                (post_ffn_norm_slab, u32::MAX)
            };
            vk.dispatch(
                &vk.p_rmsnorm_fuse,
                &[&self.act_buf, post_ffn_norm_slab, next_w2_slab],
                &RmsNormFusePush {
                    group_size: hs_u,
                    x_off: self.off_o,
                    h_off: self.off_h,
                    y_off: self.off_norm,
                    w1_off: layer.post_ffn_norm_f32,
                    w2_off: next_w2_off,
                    eps,
                    x_scale: 1.0,
                    h_scale: 1.0,
                },
                b_u, 1, 1,
            )?;
            vk.barrier();
            if prof { vk.prof_mark("norm"); }

            // Optional DSpark aux-hidden tap: runs right after post-FFN residual add (in parallel
            // with next layer's projections, zero extra barriers!).
            if let Some(slot) = self.aux_layer_slot.get(l_idx).copied().flatten() {
                let p_tap = self.p_aux_tap.as_ref().expect("aux tap pipeline");
                let aux_dev = self.aux_verify_dev.as_ref().expect("aux verify dev buffer");
                let hs_v4 = hs_u / 4;
                vk.dispatch(
                    p_tap,
                    &[&self.act_buf, aux_dev],
                    &AuxTapPush {
                        hs_vec4: hs_v4,
                        n_aux: self.aux_layers.len() as u32,
                        slot,
                        src_vec4_off: self.off_h / 4,
                        dst_vec4_off: 0,
                    },
                    (hs_v4 + 63) / 64,
                    b_u,
                    1,
                )?;
            }
        }

        if compute_logits {
            let lm_macs = (cfg.vocab_size as u64)
                .saturating_mul(hs as u64)
                .saturating_mul(b as u64);
            if !is_bounded_moe && accum_macs > 0 && accum_macs.saturating_add(lm_macs) > max_submit_macs {
                vk.split_submit()?;
            }
            if m.layers.is_empty() {
                vk.dispatch(
                    &vk.p_rmsnorm,
                    &[&self.act_buf, &m.final_norm_slab, &self.act_buf],
                    &RmsNormPush {
                        group_size: hs_u,
                        x_off: self.off_h,
                        w_off: m.final_norm_f32 | 0x8000_0000,
                        y_off: self.off_norm,
                        eps,
                    },
                    b_u, 1, 1,
                )?;
                vk.barrier();
            }
            let lm_had = m.lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
            let lm_x = if lm_had > 0 {
                vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, lm_had)?;
                vk.barrier();
                self.off_rot
            } else {
                self.off_norm
            };
            let vocab_u = cfg.vocab_size as u32;
            match &out_mode {
                Qwen35OutMode::Argmax(_) => {
                    for chunk in &m.lm_chunks {
                        vk.dispatch_mat_verify(&chunk.slab, &chunk.mat, None, &self.act_buf, &self.logits_dev_buf, lm_x / 4, chunk.row_start, b_u, vocab_u, 1.0, 0, 0)?;
                    }
                    vk.barrier();
                    if prof { vk.prof_mark("lm_head"); }
                    vk.cmd_argmax(
                        &self.logits_dev_buf,
                        &self.argmax_val_buf,
                        &self.argmax_idx_buf,
                        &self.io_buf,
                        0,
                        vocab_u,
                        vocab_u,
                        b_u,
                        self.io_ids_u32,
                        0.0,
                    )?;
                    if prof { vk.prof_mark("argmax"); }
                }
                Qwen35OutMode::FullLogitsSingle => {
                    if vk.is_uma {
                        for chunk in &m.lm_chunks {
                            vk.dispatch_mat_verify(&chunk.slab, &chunk.mat, None, &self.act_buf, &self.io_buf, lm_x / 4, self.io_logits_f32 + chunk.row_start, b_u, vocab_u, 1.0, 0, 0)?;
                        }
                    } else {
                        for chunk in &m.lm_chunks {
                            vk.dispatch_mat_verify(&chunk.slab, &chunk.mat, None, &self.act_buf, &self.logits_dev_buf, lm_x / 4, chunk.row_start, b_u, vocab_u, 1.0, 0, 0)?;
                        }
                        vk.barrier_transfer();
                        vk.cmd_copy(&self.logits_dev_buf, 0, &self.io_buf, self.io_logits_f32 as usize * 4, cfg.vocab_size * 4);
                    }
                    if prof { vk.prof_mark("lm_head"); }
                }
                Qwen35OutMode::FullLogitsBatch(_) => {
                    let (dst_buf, dst_off_f32) = if b == 1 {
                        (&self.io_buf, self.io_logits_f32)
                    } else {
                        (self.verify_io_buf.as_ref().unwrap(), 0u32)
                    };
                    if vk.is_uma {
                        for chunk in &m.lm_chunks {
                            vk.dispatch_mat_verify(&chunk.slab, &chunk.mat, None, &self.act_buf, dst_buf, lm_x / 4, dst_off_f32 + chunk.row_start, b_u, vocab_u, 1.0, 0, 0)?;
                        }
                    } else {
                        for chunk in &m.lm_chunks {
                            vk.dispatch_mat_verify(&chunk.slab, &chunk.mat, None, &self.act_buf, &self.logits_dev_buf, lm_x / 4, chunk.row_start, b_u, vocab_u, 1.0, 0, 0)?;
                        }
                        vk.barrier_transfer();
                        vk.cmd_copy(&self.logits_dev_buf, 0, dst_buf, dst_off_f32 as usize * 4, b * cfg.vocab_size * 4);
                    }
                    if prof { vk.prof_mark("lm_head"); }
                }
                Qwen35OutMode::NoLogits => {}
            }
            // Piggyback post-final-norm hidden states (only b * hs * 4 bytes, <= 40 KB) onto existing readback.
            vk.barrier_transfer();
            vk.cmd_copy(
                &self.act_buf,
                self.off_norm as usize * 4,
                &self.io_buf,
                self.io_hidden_f32 as usize * 4,
                b * hs * 4,
            );
        }
        let do_aux_host = !self.aux_layers.is_empty() && (self.aux_host_readback || force_aux_host_readback);
        if do_aux_host {
            let aux_elems = self.vmax * self.aux_layers.len() * hs;
            if self.aux_verify_host_buf.is_none() {
                self.aux_verify_host_buf = Some(vk.alloc_buffer(aux_elems * 4, true)?);
            }
            if self.aux_verify_host.len() < aux_elems {
                self.aux_verify_host.resize(aux_elems, 0.0);
            }
            let aux_dev = self.aux_verify_dev.as_ref().unwrap();
            let aux_host = self.aux_verify_host_buf.as_ref().unwrap();
            vk.barrier_transfer();
            vk.cmd_copy(aux_dev, 0, aux_host, 0, b * self.aux_layers.len() * hs * 4);
        }
        let _ = q_u;
        let _ = pending_lookahead_from_layer.take();
        let t_cpu2 = if prof { Some(std::time::Instant::now()) } else { None };
        let t_final_w = if self.bounded_moe.as_ref().is_some_and(|bs| bs.profile) {
            Some(std::time::Instant::now())
        } else {
            None
        };

        vk.submit_and_wait()?;
        if let Some(bs) = &mut self.bounded_moe {
            if let Some(t) = t_final_w {
                bs.prof_wait_ns += t.elapsed().as_nanos() as u64;
            }
            bs.expert_cache.finish_dgpu_demotes();
            bs.expert_cache.release_pf_staging();
            bs.prof_tokens += b as u64;
            let pinned = m.device_bytes() as u64
                + bs.expert_cache.slabs.iter().map(|s| s.size as u64).sum::<u64>();
            bs.expert_cache.maybe_check_t2_pressure(pinned);
        }
        let t_cpu3 = if prof { Some(std::time::Instant::now()) } else { None };
        self.pos += b;
        self.verify_pending_batch = if set_pending_verify { b } else { 0 };
        if !self.aux_layers.is_empty() {
            self.aux_verify_rows = b;
            if do_aux_host {
                let n_f32 = b * self.aux_layers.len() * hs;
                let aux_host = self.aux_verify_host_buf.as_ref().unwrap();
                unsafe {
                    ptr::copy_nonoverlapping(
                        aux_host.mapped as *const f32,
                        self.aux_verify_host.as_mut_ptr(),
                        n_f32,
                    );
                }
            }
        } else {
            self.aux_verify_rows = 0;
        }
        if compute_logits {
            unsafe {
                let src = (self.io_buf.mapped as *const f32).add(self.io_hidden_f32 as usize);
                ptr::copy_nonoverlapping(src, self.verify_hidden_buf.as_mut_ptr(), b * hs);
            }
            self.verify_hidden_rows = b;
        } else {
            self.verify_hidden_rows = 0;
        }

        match out_mode {
            Qwen35OutMode::NoLogits => {
                self.logits_valid = false;
            }
            Qwen35OutMode::FullLogitsSingle => {
                unsafe {
                    let src = (self.io_buf.mapped as *const f32).add(self.io_logits_f32 as usize);
                    ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
                }
                self.logits_valid = true;
            }
            Qwen35OutMode::FullLogitsBatch(out_logits) => {
                self.logits_valid = false;
                let (src_ptr, base_f32) = if b == 1 {
                    (self.io_buf.mapped as *const f32, self.io_logits_f32 as usize)
                } else {
                    (self.verify_io_buf.as_ref().unwrap().mapped as *const f32, 0usize)
                };
                out_logits.resize_with(b, || vec![0.0f32; cfg.vocab_size]);
                for t in 0..b {
                    out_logits[t].resize(cfg.vocab_size, 0.0);
                    unsafe {
                        let src = src_ptr.add(base_f32 + t * cfg.vocab_size);
                        ptr::copy_nonoverlapping(src, out_logits[t].as_mut_ptr(), cfg.vocab_size);
                    }
                }
            }
            Qwen35OutMode::Argmax(out_ids) => {
                self.logits_valid = false;
                out_ids.resize(b, 0);
                unsafe {
                    let src = (self.io_buf.mapped as *const u32).add(self.io_ids_u32 as usize);
                    ptr::copy_nonoverlapping(src, out_ids.as_mut_ptr(), b);
                }
            }
        }

        if prof && compute_logits {
            let t_cpu4 = std::time::Instant::now();
            static CNT_P: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            static CNT_V: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let show = if b == 1 {
                CNT_P.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 5
            } else if b == 4 {
                CNT_V.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3
            } else {
                false
            };
            if show {
                let emb_ms = (t_cpu1.unwrap() - t_cpu0.unwrap()).as_secs_f64() * 1e3;
                let rec_ms = (t_cpu2.unwrap() - t_cpu1.unwrap()).as_secs_f64() * 1e3;
                let wait_ms = (t_cpu3.unwrap() - t_cpu2.unwrap()).as_secs_f64() * 1e3;
                let read_ms = (t_cpu4 - t_cpu3.unwrap()).as_secs_f64() * 1e3;
                eprint!("[PROF Qwen35 B={b}] CPU emb={emb_ms:.2} rec={rec_ms:.2} wait={wait_ms:.2} read={read_ms:.2}ms");
                if let Some((gtot, phases)) = vk.prof_collect_ms() {
                    eprint!(" | GPU total={gtot:.2}ms:");
                    for (k, v) in phases { eprint!(" {k}={v:.2}"); }
                }
                eprintln!();
            }
        }
        Ok(())
    }

    /// Returns whether speculative verification of `batch_len` tokens (`1..=self.vmax`) fits within `max_ctx`.
    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        batch_len >= 1 && batch_len <= self.vmax && self.pos + batch_len <= self.max_ctx
    }

    /// Batched multi-token speculative verification (`tokens.len() = M in 1..=8`), returning full
    /// FP32 logits bit-identical to `forward_token` (required for sampled `temp > 0` decoding).
    pub fn forward_verify_batch(&mut self, tokens: &[u32], out_logits: &mut Vec<Vec<f32>>) -> Result<(), String> {
        self.run_forward_batch(tokens, Qwen35OutMode::FullLogitsBatch(out_logits), true)
    }

    /// Batched greedy speculative verification (`tokens.len() = M in 1..=8`): runs the exact same
    /// forward pass + 2-stage GPU argmax (first-index-wins), reading back only `M` u32 token IDs!
    pub fn forward_verify_argmax(&mut self, tokens: &[u32], out_ids: &mut Vec<u32>) -> Result<(), String> {
        self.run_forward_batch(tokens, Qwen35OutMode::Argmax(out_ids), true)
    }

    /// Single-token greedy decode using the exact same unified forward pass + GPU argmax.
    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        let mut ids = Vec::with_capacity(1);
        self.run_forward_batch(&[token_id], Qwen35OutMode::Argmax(&mut ids), false)?;
        Ok(ids[0])
    }

    /// Commit `keep_tokens` (`1..=batch_len`) from the just-completed `forward_verify_batch` or `forward_verify_argmax`.
    /// - `keep_tokens == batch_len`: ZERO-cost no-op!
    /// - `keep_tokens == 1`: ZERO-copy `state_buf <-> verify_snap_buf` pointer swap!
    /// - `1 < keep_tokens < batch_len`: swap to post-(t=0) snapshot + lightweight `keep_tokens - 1`
    ///   Conv+DeltaNet-only state replay (no GEMMs, no norms, no attention, bit-exact to `forward_token`).
    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        debug_assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
        if keep_tokens < 1 || keep_tokens > batch_len {
            return Err(format!(
                "commit_verify invalid keep_tokens={keep_tokens} for batch_len={batch_len}"
            ));
        }
        if self.verify_pending_batch != batch_len {
            return Err(format!(
                "commit_verify called without matching pending verify batch (pending={}, got={batch_len})",
                self.verify_pending_batch
            ));
        }
        self.verify_pending_batch = 0;
        if keep_tokens == batch_len {
            return Ok(());
        }
        let pos0 = self.pos - batch_len;
        // Text verification advances KV slots and rotary positions 1:1, so `rope_delta` stays valid after rollback.
        self.pos = pos0 + keep_tokens;
        if let (Some(state_buf), Some(sb)) = (self.state_buf.as_mut(), self.verify_snap_buf.as_mut()) {
            // Instantly restore exact post-(t=0) conv_hist & DeltaNet S with ZERO bytes copied!
            std::mem::swap(state_buf, sb);
            if keep_tokens > 1 {
                let m = &self.model;
                let cfg = &m.cfg;
                let vk = &m.vk;
                let hs_u = cfg.hidden_size as u32;
                let qkv_u = cfg.ssm_qkv_dim() as u32;
                let inner_u = cfg.ssm_inner_size as u32;
                let qk_u = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
                let n_vh = cfg.ssm_num_v_heads as u32;
                let replay_n = (keep_tokens - 1) as u32;
                vk.begin_batch()?;
                let mut dn_idx = 0u32;
                let mut sc_idx = 0u32;
                for layer in &m.layers {
                    match &layer.spec {
                        VkLayerSpec::DeltaNet {
                            ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                            state_conv_f32, state_s_f32, ..
                        } => {
                            let slab = &m.slabs[layer.attn_slab_idx];
                            let qkv_off = self.off_dn_replay + dn_idx * self.dn_replay_layer_stride;
                            let alpha_off = qkv_off + self.dn_replay_qkv_stride;
                            let beta_off = alpha_off + self.dn_replay_ab_stride;
                            dn_idx += 1;

                            vk.dispatch(
                                &vk.p_conv_silu_verify,
                                &[&self.act_buf, slab, state_buf, &self.act_buf, state_buf],
                                &ConvSiluVerifyPush {
                                    qkv_dim: qkv_u,
                                    in_off: qkv_off + qkv_u, // start at t = 1
                                    w_off: *ssm_conv1d_f32,
                                    hist_off: *state_conv_f32,
                                    out_off: self.off_conv,
                                    batch: replay_n,
                                    save_snap: 0,
                                },
                                (qkv_u + 63) / 64, 1, 1,
                            )?;
                            vk.barrier();
                            let mut t_off = 0u32;
                            while t_off < replay_n {
                                let chunk = (replay_n - t_off).min(4);
                                vk.dispatch(
                                    &vk.p_deltanet_verify,
                                    &[&self.act_buf, slab, state_buf, &self.act_buf, state_buf],
                                    &DeltaNetVerifyPush {
                                        n_kh: cfg.ssm_num_k_heads as u32,
                                        n_vh,
                                        d_k: cfg.ssm_state_size as u32,
                                        d_v: cfg.ssm_v_head_dim() as u32,
                                        q_off: self.off_conv + t_off * qkv_u,
                                        k_off: self.off_conv + qk_u + t_off * qkv_u,
                                        v_off: self.off_conv + 2 * qk_u + t_off * qkv_u,
                                        z_off: self.off_z,
                                        alpha_off: alpha_off + (1 + t_off) * n_vh, // start at t = 1 + t_off
                                        beta_off: beta_off + (1 + t_off) * n_vh,   // start at t = 1 + t_off
                                        ssm_a_off: *ssm_a_f32,
                                        dt_bias_off: *ssm_dt_bias_f32,
                                        ssm_norm_off: *ssm_norm_f32,
                                        state_s_off: *state_s_f32,
                                        y_off: self.off_attn_out,
                                        use_sigmoid_gate: 0,
                                        eps: cfg.rms_norm_eps,
                                        batch: chunk,
                                        qkv_stride: qkv_u,
                                        z_stride: inner_u,
                                        ab_stride: n_vh,
                                        flags: 2, // skip_y = 1, save_snap = 0
                                    },
                                    n_vh, 1, 1,
                                )?;
                                vk.barrier();
                                t_off += chunk;
                            }
                        }
                        VkLayerSpec::ShortConv { conv_w_f32, kernel, state_conv_f32, .. } => {
                            let slab = &m.slabs[layer.attn_slab_idx];
                            let u_off = self.off_sc_replay + sc_idx * self.sc_replay_layer_stride;
                            sc_idx += 1;
                            vk.dispatch(
                                &vk.p_shortconv,
                                &[&self.act_buf, slab, state_buf, &self.act_buf, state_buf],
                                &ShortConvPush {
                                    hs: hs_u,
                                    kernel: *kernel,
                                    in_off: u_off + hs_u, // start at t = 1
                                    w_off: *conv_w_f32,
                                    hist_off: *state_conv_f32,
                                    out_off: self.off_attn_out,
                                    u_save_off: u32::MAX,
                                    batch: replay_n,
                                    flags: 2, // replay_only = 1
                                },
                                (hs_u + 63) / 64, 1, 1,
                            )?;
                        }
                        VkLayerSpec::FullAttn { .. } => {}
                    }
                }
                vk.submit_and_wait()?;
            }
        }
        Ok(())
    }

    /// Batched multi-token GPU prefill supporting mixed token and image spans (interleaved M-RoPE).
    /// Uses `vk_q4_gemm.comp`, which reads each Q4_G32 weight matrix only once per 4-token register tile.
    pub fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        self.prefill_spans_with_aux(spans, None)
    }

    pub fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        self.prefill_spans_with_aux(&[PrefillSpan::Tokens(tokens)], aux_sink)
    }

    pub fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        mut aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        let hs = self.model.cfg.hidden_size;
        for span in spans {
            if let PrefillSpan::Image(embeds) = *span {
                embeds.validate(hs)?;
            }
        }
        let total = spans_len(spans);
        if total == 0 {
            return Ok(());
        }
        if self.pos.saturating_add(total) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let n_aux = self.aux_layers.len();
        if aux_sink.is_some() && n_aux == 0 {
            return Err("prefill_spans_with_aux called without set_aux_hidden_layers".into());
        }
        let sink_prefers_dev = aux_sink.as_ref().is_some_and(|s| s.prefers_device_buffer());
        let rope0 = self.next_rope_pos()?;
        let (rows, next_rope) = flatten_spans(spans, rope0, true);
        let keep_n = self.prefill_hidden_window.min(rows.len());
        let win_start_idx = rows.len() - keep_n;
        if keep_n > 0 {
            self.prefill_hidden_buf.resize(keep_n * hs, 0.0);
            self.prefill_hidden_first_pos = self.pos + win_start_idx;
        } else {
            self.prefill_hidden_buf.clear();
            self.prefill_hidden_first_pos = 0;
        }
        if rows.len() <= 2 {
            for (i, inp) in rows.iter().enumerate() {
                let pos_before = self.pos;
                let in_win = i >= win_start_idx;
                let mode = if i + 1 == rows.len() || in_win {
                    Qwen35OutMode::FullLogitsSingle
                } else {
                    Qwen35OutMode::NoLogits
                };
                self.run_forward_rows_impl(
                    &[inp.row],
                    inp.rope,
                    mode,
                    false,
                    aux_sink.is_some() && !sink_prefers_dev,
                )?;
                if let Some(sink) = aux_sink.as_deref_mut() {
                    if sink_prefers_dev {
                        let dev = self.aux_verify_dev.as_ref().expect("aux verify dev buffer");
                        sink.on_aux_chunk(
                            pos_before,
                            1,
                            AuxHiddenChunk::DeviceBuffer {
                                handle: dev.buffer,
                                byte_offset: 0,
                                dtype: AuxHiddenDtype::F32,
                            },
                        )?;
                    } else {
                        let aux_slice = &self.aux_verify_host[..n_aux * hs];
                        sink.on_aux_chunk(pos_before, 1, AuxHiddenChunk::HostF32(aux_slice))?;
                    }
                }
                if in_win {
                    let dst_idx = i - win_start_idx;
                    self.prefill_hidden_buf[dst_idx * hs..(dst_idx + 1) * hs]
                        .copy_from_slice(&self.verify_hidden_buf[..hs]);
                }
            }
            self.rope_delta = next_rope as i64 - self.pos as i64;
            return Ok(());
        }
        let m = Arc::clone(&self.model);
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs_u = hs as u32;
        let inter = cfg.intermediate_size;
        let inter_u = inter as u32;
        let qkv_dim = cfg.ssm_qkv_dim();
        let qkv_u = qkv_dim as u32;
        let inner = cfg.ssm_inner_size;
        let qk_u = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let kv_u = kv_dim as u32;
        let eps = cfg.rms_norm_eps;

        // Allocate temporary batched activation buffer (cap 4B, MoE, and aux-tapped prefill to 64 tok/submit
        // so thermally clamped mobile GPUs never trip Android's watchdog and aux scratch stays <= 2.5 MiB)
        let is_bounded_moe = m.moe_mode == Qwen35MoeMode::AegonBounded;
        let default_batch = if is_bounded_moe {
            32
        } else if cfg.hidden_size >= 2560 || cfg.moe.is_some() || aux_sink.is_some() {
            64
        } else {
            PREFILL_BATCH
        };
        let mut batch_cap = std::env::var("AEGON_VK_PREFILL_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(16, PREFILL_BATCH))
            .unwrap_or(default_batch);
        if aux_sink.is_some() {
            batch_cap = batch_cap.min(64);
        }
        let bmax = rows.len().min(batch_cap);
        let moe_shared_inter = cfg.moe.as_ref().map(|x| x.shared_intermediate).unwrap_or(0);
        let mlp_inter = inter.max(moe_shared_inter);
        let has_shortconv = m.layers.iter().any(|l| matches!(l.spec, VkLayerSpec::ShortConv { .. }));
        let has_head_gate = cfg.conv_mix.as_ref().is_some_and(|cm| cm.head_gate);
        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let b_h = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_norm = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_qkv = cur; cur = align16(cur + (bmax * qkv_dim.max(cfg.attn_q_rows()).max(if has_shortconv { 3 * hs } else { 0 })) as u32);
        let b_conv = cur; cur = align16(cur + (bmax * qkv_dim.max(q_dim)) as u32);
        let b_z = cur; cur = align16(cur + (bmax * inner.max(if cfg.gated_attention { q_dim } else { 0 }).max(if has_head_gate { cfg.num_attention_heads } else { 0 })) as u32);
        let b_alpha = cur; cur = align16(cur + (bmax * cfg.ssm_num_v_heads) as u32);
        let b_beta = cur; cur = align16(cur + (bmax * cfg.ssm_num_v_heads) as u32);
        let b_k = cur; cur = align16(cur + (bmax * kv_dim) as u32);
        let b_v = cur; cur = align16(cur + (bmax * kv_dim) as u32);
        let b_attn = cur; cur = align16(cur + (bmax * q_dim.max(inner).max(if has_shortconv { hs } else { 0 })) as u32);
        let b_o = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_gate = cur; cur = align16(cur + (bmax * mlp_inter) as u32);
        let b_up = cur; cur = align16(cur + (bmax * mlp_inter) as u32);
        let b_act = cur; cur = align16(cur + (bmax * mlp_inter) as u32);
        let max_q_cols = hs.max(mlp_inter).max(inner).max(q_dim);
        let b_rot = cur; cur = align16(cur + (bmax * max_q_cols) as u32);
        let (b_router_logits, b_moe_mid, b_moe_mid_rot, b_moe_out, bm_ids_u32, bm_w_f32, bm_counts_u32, bm_slots_u32, bm_total) =
            if let Some(moe) = &cfg.moe {
                let rl = cur; cur = align16(cur + (bmax * moe.num_experts) as u32);
                let mid = cur; cur = align16(cur + (bmax * moe.top_k * moe.expert_intermediate) as u32);
                let mid_rot = if m.any_moe_down_had {
                    let o = cur; cur = align16(cur + (bmax * moe.top_k * moe.expert_intermediate) as u32);
                    o
                } else {
                    mid
                };
                let mout = cur; cur = align16(cur + (bmax * moe.top_k * hs) as u32);
                let ids = 0u32;
                let w = align16((bmax * moe.top_k) as u32);
                let cnts = align16(w + (bmax * moe.top_k) as u32);
                let sls = align16(cnts + moe.num_experts as u32);
                let tot = align16(sls + (moe.num_experts * bmax) as u32).max(64);
                (rl, mid, mid_rot, mout, ids, w, cnts, sls, tot)
            } else {
                (0, 0, 0, 0, 0, 0, 0, 0, 0)
            };
        let rope_words = align16((2 + 3 * bmax) as u32);
        let b_rope = cur; cur = align16(cur + rope_words);

        let batch_act = vk.alloc_buffer(cur as usize * 4, false)?;
        let in_rope_f32 = align16((bmax * hs) as u32);
        let batch_in = vk.alloc_buffer((in_rope_f32 + rope_words) as usize * 4, true)?;
        let batch_q = vk.alloc_buffer(bmax * max_q_cols, false)?;
        let batch_m = vk.alloc_buffer(bmax * (max_q_cols / 32) * 8, false)?;
        let batch_moe_meta = if bm_total > 0 {
            Some(vk.alloc_buffer(bm_total as usize * 4, false)?)
        } else {
            None
        };
        let (batch_meta_io, batch_meta_dev, bm_desc_u32, bm_read_ids_u32) =
            if is_bounded_moe {
                let moe = cfg.moe.as_ref().expect("bounded prefill requires moe config");
                let desc_u32 = align16((bmax * moe.top_k) as u32);
                let read_ids_u32 = align16(desc_u32 + (moe.num_experts * 3) as u32);
                let io_words = align16(read_ids_u32 + (bmax * moe.top_k) as u32).max(64);
                let io_b = vk.alloc_buffer(io_words as usize * 4, true)?;
                let dev_b = if !vk.is_uma {
                    Some(vk.alloc_buffer(read_ids_u32.max(64) as usize * 4, false)?)
                } else {
                    None
                };
                (Some(io_b), dev_b, desc_u32, read_ids_u32)
            } else {
                (None, None, 0u32, 0u32)
            };
        let batch_aux_dev = if aux_sink.is_some() {
            Some(vk.alloc_buffer(bmax * n_aux * hs * 4, false)?)
        } else {
            None
        };
        let batch_aux_host = if aux_sink.is_some() && !sink_prefers_dev {
            Some(vk.alloc_buffer(bmax * n_aux * hs * 4, true)?)
        } else {
            None
        };
        let mut h_batch = vec![0.0f32; bmax * hs];
        let mut rope_batch = vec![0.0f32; 2 + 3 * bmax];

        let mut offset = 0usize;
        let res = (|| -> Result<(), String> {
            while offset < rows.len() {
                let b = (rows.len() - offset).min(bmax);
                let b_u = b as u32;
                let is_final_chunk = offset + b == rows.len();
                let pos0 = self.pos;
                if pos0 + b > self.max_ctx {
                    return Err("context length exceeded".into());
                }

                for t in 0..b {
                    let dst = &mut h_batch[t * hs..(t + 1) * hs];
                    match rows[offset + t].row {
                        PrefillRow::Token(tid) => {
                            m.weights.lookup_row_f32("token_embd.weight", tid as usize, dst)?;
                        }
                        PrefillRow::Embed(embed) => {
                            dst.copy_from_slice(embed);
                        }
                    }
                }
                let r0 = rows[offset].rope[0];
                let is_uniform_seq = (0..b).all(|t| rows[offset + t].rope == [r0 + t as u32; 3]);
                let rope_pc_pos = if is_uniform_seq {
                    r0
                } else {
                    rope_batch[0] = (3 * cfg.mrope_sections[1]) as f32;
                    rope_batch[1] = (3 * cfg.mrope_sections[2]) as f32;
                    for t in 0..b {
                        let rp = rows[offset + t].rope;
                        rope_batch[2 + t * 3] = rp[0] as f32;
                        rope_batch[2 + t * 3 + 1] = rp[1] as f32;
                        rope_batch[2 + t * 3 + 2] = rp[2] as f32;
                    }
                    b_rope | 0x8000_0000
                };
                let rope_copy_len = 2 + 3 * b;
                unsafe {
                    ptr::copy_nonoverlapping(h_batch.as_ptr() as *const u8, batch_in.mapped, b * hs * 4);
                    if !is_uniform_seq {
                        let dst = batch_in.mapped.add(in_rope_f32 as usize * 4);
                        ptr::copy_nonoverlapping(rope_batch.as_ptr() as *const u8, dst, rope_copy_len * 4);
                    }
                }

                vk.begin_batch()?;
                vk.cmd_copy(&batch_in, 0, &batch_act, b_h as usize * 4, b * hs * 4);
                if !is_uniform_seq {
                    vk.cmd_copy(
                        &batch_in,
                        in_rope_f32 as usize * 4,
                        &batch_act,
                        b_rope as usize * 4,
                        rope_copy_len * 4,
                    );
                }
                vk.barrier_transfer();

                if !m.layers.is_empty() {
                    let l0 = &m.layers[0];
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, &m.slabs[l0.attn_slab_idx], &batch_act],
                        &RmsNormPush {
                            group_size: hs_u,
                            x_off: b_h,
                            w_off: l0.attn_norm_f32 | 0x8000_0000,
                            y_off: b_norm,
                            eps,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();
                }

                let max_submit_macs = vk.max_submit_macs();
                let mut accum_macs = 0u64;
                for (l_idx, layer) in m.layers.iter().enumerate() {
                    let l_macs = qwen35_layer_macs(cfg, layer, b, pos0);
                    if !is_bounded_moe && accum_macs > 0 && accum_macs.saturating_add(l_macs) > max_submit_macs {
                        vk.split_submit()?;
                        accum_macs = 0;
                    }
                    accum_macs = accum_macs.saturating_add(l_macs);
                    let attn_slab = &m.slabs[layer.attn_slab_idx];
                    let post_op_norm_slab = &m.slabs[layer.post_op_norm_slab_idx];
                    let post_attn_norm_slab = &m.slabs[layer.post_attn_norm_slab_idx];
                    let post_ffn_norm_slab = &m.slabs[layer.post_ffn_norm_slab_idx];

                    // b_norm already holds rmsnorm(b_h, layer.attn_norm)!
                    match &layer.spec {
                        VkLayerSpec::DeltaNet {
                            qkv, gate, ssm_out,
                            ssm_alpha_vec4, ssm_beta_vec4, ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                            state_conv_f32, state_s_f32,
                        } => {
                            let state_buf = self.state_buf.as_ref().expect("DeltaNet layer requires state_buf");
                            // Fused FWHT + Q8 quant -> 32x32 tiled DP4A GEMM for qkv & gate + unrotated F32 GEMM for alpha & beta!
                            let in_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, qkv.had_log2, &[qkv, gate])?;
                            vk.dispatch_mat_gemm(attn_slab, qkv, None, &batch_act, &batch_q, &batch_m, &batch_act, in_x, b_qkv, b_u, qkv.rows)?;
                            vk.dispatch_mat_gemm(attn_slab, gate, None, &batch_act, &batch_q, &batch_m, &batch_act, in_x, b_z, b_u, gate.rows)?;
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[attn_slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: n_vh, cols: hs_u,
                                    w_vec4_off: *ssm_alpha_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_alpha,
                                },
                                n_vh, b_u, 1,
                            )?;
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[attn_slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: n_vh, cols: hs_u,
                                    w_vec4_off: *ssm_beta_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_beta,
                                },
                                n_vh, b_u, 1,
                            )?;
                            vk.barrier();

                            // ONE batched Conv1D dispatch + ONE L1/L2-resident batched DeltaNet dispatch for ALL b_u tokens!
                            vk.dispatch(
                                &vk.p_conv_silu,
                                &[&batch_act, attn_slab, state_buf, &batch_act],
                                &ConvSiluPush {
                                    qkv_dim: qkv_u,
                                    in_off: b_qkv,
                                    w_off: *ssm_conv1d_f32,
                                    hist_off: *state_conv_f32,
                                    out_off: b_conv,
                                    batch: b_u,
                                },
                                (qkv_u + 63) / 64, 1, 1,
                            )?;
                            vk.barrier();
                            vk.dispatch(
                                &vk.p_deltanet,
                                &[&batch_act, attn_slab, state_buf, &batch_act],
                                &DeltaNetPush {
                                    n_kh: cfg.ssm_num_k_heads as u32,
                                    n_vh,
                                    d_k: cfg.ssm_state_size as u32,
                                    d_v: cfg.ssm_v_head_dim() as u32,
                                    q_off: b_conv,
                                    k_off: b_conv + qk_u,
                                    v_off: b_conv + 2 * qk_u,
                                    z_off: b_z,
                                    alpha_off: b_alpha,
                                    beta_off: b_beta,
                                    ssm_a_off: *ssm_a_f32,
                                    dt_bias_off: *ssm_dt_bias_f32,
                                    ssm_norm_off: *ssm_norm_f32,
                                    state_s_off: *state_s_f32,
                                    y_off: b_attn,
                                    use_sigmoid_gate: 0,
                                    eps,
                                    batch: b_u,
                                    qkv_stride: qkv_u,
                                    z_stride: inner as u32,
                                    ab_stride: n_vh,
                                },
                                n_vh, 1, 1,
                            )?;
                            vk.barrier();

                            // Batched ssm_out GEMM
                            let out_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_attn, b_rot, ssm_out.cols, b_u, ssm_out.had_log2, &[ssm_out])?;
                            vk.dispatch_mat_gemm(attn_slab, ssm_out, None, &batch_act, &batch_q, &batch_m, &batch_act, out_x, b_o, b_u, ssm_out.rows)?;
                            vk.barrier();
                        }
                        VkLayerSpec::FullAttn {
                            q, k, v, o, q_norm_f32, k_norm_f32,
                            head_gate_vec4, sliding_window, rotary_dim, rope_theta, kv_buf_idx,
                        } => {
                            let kvb = &self.kv_bufs[*kv_buf_idx];
                            let gate_off = if cfg.gated_attention { b_z } else { u32::MAX };
                            let n_heads_u = cfg.num_attention_heads as u32;
                            let in_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, q.had_log2, &[q, k, v])?;
                            vk.dispatch_mat_gemm(attn_slab, q, None, &batch_act, &batch_q, &batch_m, &batch_act, in_x, b_qkv, b_u, q.rows)?;
                            vk.dispatch_mat_gemm(attn_slab, k, None, &batch_act, &batch_q, &batch_m, &batch_act, in_x, b_k, b_u, k.rows)?;
                            vk.dispatch_mat_gemm(attn_slab, v, None, &batch_act, &batch_q, &batch_m, &batch_act, in_x, b_v, b_u, v.rows)?;
                            if *head_gate_vec4 != u32::MAX {
                                vk.dispatch(
                                    &vk.p_f32_gemv,
                                    &[attn_slab, &batch_act, &batch_act],
                                    &F32GemvPush {
                                        rows: n_heads_u,
                                        cols: hs_u,
                                        w_vec4_off: *head_gate_vec4,
                                        x_vec4_off: b_norm / 4,
                                        y_f32_off: b_z,
                                    },
                                    n_heads_u, b_u, 1,
                                )?;
                            }
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_qknorm_rope_q8,
                                &[&batch_act, attn_slab, &batch_act, kvb],
                                &QkNormRopeQ8Push {
                                    n_heads: n_heads_u,
                                    n_kv: cfg.num_key_value_heads as u32,
                                    hd: cfg.head_dim as u32,
                                    rope_angles: *rotary_dim / 2,
                                    rope_pair_stride: *rotary_dim / 2,
                                    rope_denom: *rotary_dim,
                                    q_in_off: b_qkv,
                                    k_in_off: b_k,
                                    v_in_off: b_v,
                                    q_out_off: b_conv,
                                    gate_out_off: gate_off,
                                    q_norm_off: *q_norm_f32,
                                    k_norm_off: *k_norm_f32,
                                    kv_k_q8_off: self.kv_k_q8,
                                    kv_k_sc_off: self.kv_k_sc,
                                    kv_v_q8_off: self.kv_v_q8,
                                    kv_v_sc_off: self.kv_v_sc,
                                    kv_slot: pos0 as u32,
                                    kv_stride: kv_u,
                                    pos: rope_pc_pos,
                                    rope_theta: *rope_theta,
                                    eps,
                                    norm_v: 0,
                                },
                                (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, b_u, 1,
                            )?;
                            vk.barrier();

                            vk.dispatch_attn_q8(
                                &batch_act,
                                kvb,
                                &batch_act,
                                &batch_act,
                                &AttnQ8Push {
                                    n_heads: n_heads_u,
                                    n_kv: cfg.num_key_value_heads as u32,
                                    hd: cfg.head_dim as u32,
                                    kv_stride: kv_u,
                                    kv_cap: self.max_ctx as u32,
                                    is_sliding: *sliding_window,
                                    start_pos: 0,
                                    seq_len: pos0 as u32 + 1,
                                    q_off: b_conv,
                                    k_q8_off: self.kv_k_q8,
                                    k_sc_off: self.kv_k_sc,
                                    v_q8_off: self.kv_v_q8,
                                    v_sc_off: self.kv_v_sc,
                                    gate_off,
                                    out_off: b_attn,
                                    scale: cfg.attention_scale,
                                },
                                b_u,
                                Some(1),
                            )?;
                            vk.barrier();
                            if *head_gate_vec4 != u32::MAX {
                                vk.dispatch(
                                    &vk.p_head_gate,
                                    &[&batch_act, &batch_act],
                                    &HeadGatePush {
                                        n_heads: n_heads_u,
                                        hd: cfg.head_dim as u32,
                                        gate_off: b_z,
                                        out_off: b_attn,
                                    },
                                    n_heads_u, b_u, 1,
                                )?;
                                vk.barrier();
                            }

                            let o_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_attn, b_rot, o.cols, b_u, o.had_log2, &[o])?;
                            vk.dispatch_mat_gemm(attn_slab, o, None, &batch_act, &batch_q, &batch_m, &batch_act, o_x, b_o, b_u, o.rows)?;
                            vk.barrier();
                        }
                        VkLayerSpec::ShortConv { in_proj, out_proj, conv_w_f32, kernel, state_conv_f32 } => {
                            let state_buf = self.state_buf.as_ref().expect("ShortConv layer requires state_buf");
                            let in_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, in_proj.had_log2, &[in_proj])?;
                            vk.dispatch_mat_gemm(attn_slab, in_proj, None, &batch_act, &batch_q, &batch_m, &batch_act, in_x, b_qkv, b_u, in_proj.rows)?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_shortconv,
                                &[&batch_act, attn_slab, state_buf, &batch_act, state_buf],
                                &ShortConvPush {
                                    hs: hs_u,
                                    kernel: *kernel,
                                    in_off: b_qkv,
                                    w_off: *conv_w_f32,
                                    hist_off: *state_conv_f32,
                                    out_off: b_attn,
                                    u_save_off: u32::MAX,
                                    batch: b_u,
                                    flags: 0,
                                },
                                (hs_u + 63) / 64, 1, 1,
                            )?;
                            vk.barrier();

                            let out_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_attn, b_rot, out_proj.cols, b_u, out_proj.had_log2, &[out_proj])?;
                            vk.dispatch_mat_gemm(attn_slab, out_proj, None, &batch_act, &batch_q, &batch_m, &batch_act, out_x, b_o, b_u, out_proj.rows)?;
                            vk.barrier();
                        }
                    }

                    // Fused optional post_op RMSNorm + residual add + post-attention RMSNorm
                    vk.dispatch(
                        &vk.p_rmsnorm_fuse,
                        &[&batch_act, post_op_norm_slab, post_attn_norm_slab],
                        &RmsNormFusePush {
                            group_size: hs_u,
                            x_off: b_o,
                            h_off: b_h,
                            y_off: b_norm,
                            w1_off: layer.post_op_norm_f32,
                            w2_off: layer.post_attn_norm_f32,
                            eps,
                            x_scale: 1.0,
                            h_scale: 1.0,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();

                    match &layer.ffn {
                        VkFfnSpec::Dense { gu_slab_idx, down_slab_idx, gate, up, down } => {
                            let ffn_gu_slab = &m.slabs[*gu_slab_idx];
                            let ffn_down_slab = &m.slabs[*down_slab_idx];
                            let mlp_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, gate.had_log2, &[gate, up])?;

                            vk.dispatch_mat_gemm(ffn_gu_slab, gate, None, &batch_act, &batch_q, &batch_m, &batch_act, mlp_x, b_gate, b_u, gate.rows)?;
                            vk.dispatch_mat_gemm(ffn_gu_slab, up, None, &batch_act, &batch_q, &batch_m, &batch_act, mlp_x, b_up, b_u, up.rows)?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_act_mul,
                                &[&batch_act, &batch_act, &batch_act],
                                &ActMulPush { count: b_u * inter_u, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0, b_stride: 0 },
                                (b_u * inter_u + 63) / 64, 1, 1,
                            )?;
                            vk.barrier();
                            let down_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_act, b_rot, inter_u, b_u, down.had_log2, &[down])?;

                            vk.dispatch_mat_gemm(ffn_down_slab, down, None, &batch_act, &batch_q, &batch_m, &batch_act, down_x, b_o, b_u, down.rows)?;
                            vk.barrier();
                        }
                        VkFfnSpec::Moe {
                            router_slab_idx,
                            router_vec4,
                            bias_f32,
                            gu_kind,
                            down_kind,
                            gu_had_log2,
                            down_had_log2,
                            expert_stride_words,
                            g_qs_rel,
                            g_hi1_rel,
                            g_sc_rel,
                            u_qs_rel,
                            u_hi1_rel,
                            u_sc_rel,
                            d_qs_rel,
                            d_hi1_rel,
                            d_sc_rel,
                            expert_slabs,
                            shared,
                        } => {
                            let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                            let moe_meta = batch_moe_meta.as_ref().expect("MoE layer requires batch_moe_meta");
                            let router_slab = &m.slabs[*router_slab_idx];
                            let num_exp_u = moe_cfg.num_experts as u32;
                            let top_k_u = moe_cfg.top_k as u32;
                            let exp_inter_u = moe_cfg.expert_intermediate as u32;

                            if let Some(sh) = shared {
                                let sh_in = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, sh.gate.had_log2, &[&sh.gate, &sh.up],
                                )?;
                                vk.dispatch_mat_gemm(&m.slabs[sh.gu_slab_idx], &sh.gate, None, &batch_act, &batch_q, &batch_m, &batch_act, sh_in, b_gate, b_u, sh.gate.rows)?;
                                vk.dispatch_mat_gemm(&m.slabs[sh.gu_slab_idx], &sh.up, None, &batch_act, &batch_q, &batch_m, &batch_act, sh_in, b_up, b_u, sh.up.rows)?;
                            }
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[router_slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: num_exp_u,
                                    cols: hs_u,
                                    w_vec4_off: *router_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_router_logits,
                                },
                                num_exp_u, b_u, 1,
                            )?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_topk,
                                &[&batch_act, router_slab, moe_meta, moe_meta],
                                &MoeTopkPush {
                                    num_experts: num_exp_u,
                                    top_k: top_k_u,
                                    logits_off: b_router_logits,
                                    bias_off: *bias_f32,
                                    ids_off: bm_ids_u32,
                                    weights_off: bm_w_f32,
                                    routed_scaling: moe_cfg.routed_scaling,
                                    norm_eps: moe_cfg.norm_eps,
                                },
                                b_u, 1, 1,
                            )?;
                            if let Some(sh) = shared {
                                let sh_cnt = b_u * sh.gate.rows;
                                vk.dispatch(
                                    &vk.p_act_mul,
                                    &[&batch_act, &batch_act, &batch_act],
                                    &ActMulPush { count: sh_cnt, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0, b_stride: 0 },
                                    (sh_cnt + 63) / 64, 1, 1,
                                )?;
                            }
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_group,
                                &[moe_meta, moe_meta],
                                &MoeGroupPush {
                                    num_experts: num_exp_u,
                                    batch: b_u,
                                    top_k: top_k_u,
                                    ids_off: bm_ids_u32,
                                    counts_off: bm_counts_u32,
                                    slots_off: bm_slots_u32,
                                },
                                num_exp_u, 1, 1,
                            )?;
                            if let Some(sh) = shared {
                                let sh_down_x = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_act, b_rot, sh.down.cols, b_u, sh.down.had_log2, &[&sh.down],
                                )?;
                                vk.dispatch_mat_gemm(&m.slabs[sh.down_slab_idx], &sh.down, None, &batch_act, &batch_q, &batch_m, &batch_act, sh_down_x, b_o, b_u, sh.down.rows)?;
                            }
                            vk.barrier();

                            let routed_in = if *gu_had_log2 > 0 {
                                vk.cmd_fwht(&batch_act, &batch_act, b_norm, b_rot, b_u * hs_u, *gu_had_log2)?;
                                vk.barrier();
                                b_rot
                            } else {
                                b_norm
                            };
                            let glu_pipe = match gu_kind {
                                MatKind::Q4G32 => &vk.p_moe_q4_glu[1],
                                MatKind::Q3G32 => &vk.p_moe_q3_glu[1],
                                MatKind::Q2G32 => &vk.p_moe_q2g32_glu[1],
                                other => return Err(format!("unsupported MoE gate/up expert kind {other:?}")),
                            };
                            let glu_gx = (exp_inter_u + 3) / 4;
                            let gz = (b_u + 7) / 8;
                            for es in expert_slabs {
                                vk.dispatch(
                                    glu_pipe,
                                    &[&m.moe_slabs[es.moe_slab_idx], &batch_act, &batch_act, moe_meta],
                                    &MoeGluPush {
                                        rows: exp_inter_u,
                                        cols: hs_u,
                                        e_start: es.e_start,
                                        e_end: es.e_end,
                                        expert_stride_words: *expert_stride_words,
                                        g_qs_rel: *g_qs_rel,
                                        g_hi1_rel: *g_hi1_rel,
                                        g_sc_rel: *g_sc_rel,
                                        u_qs_rel: *u_qs_rel,
                                        u_hi1_rel: *u_hi1_rel,
                                        u_sc_rel: *u_sc_rel,
                                        x_vec4_off: routed_in / 4,
                                        y_f32_off: b_moe_mid,
                                        route_ids_off: bm_ids_u32,
                                        counts_off: bm_counts_u32,
                                        slots_off: bm_slots_u32,
                                        batch: b_u,
                                        top_k: top_k_u,
                                    },
                                    glu_gx, es.e_end - es.e_start, gz,
                                )?;
                            }
                            vk.barrier();

                            let routed_mid = if *down_had_log2 > 0 {
                                vk.cmd_fwht(&batch_act, &batch_act, b_moe_mid, b_moe_mid_rot, b_u * top_k_u * exp_inter_u, *down_had_log2)?;
                                vk.barrier();
                                b_moe_mid_rot
                            } else {
                                b_moe_mid
                            };
                            let down_pipe = match down_kind {
                                MatKind::Q4G32 => &vk.p_moe_q4_down[1],
                                MatKind::Q3G32 => &vk.p_moe_q3_down[1],
                                MatKind::Q2G32 => &vk.p_moe_q2g32_down[1],
                                other => return Err(format!("unsupported MoE down expert kind {other:?}")),
                            };
                            let down_gx = (hs_u + 3) / 4;
                            for es in expert_slabs {
                                vk.dispatch(
                                    down_pipe,
                                    &[&m.moe_slabs[es.moe_slab_idx], &batch_act, &batch_act, moe_meta, moe_meta],
                                    &MoeDownPush {
                                        rows: hs_u,
                                        cols: exp_inter_u,
                                        e_start: es.e_start,
                                        e_end: es.e_end,
                                        expert_stride_words: *expert_stride_words,
                                        d_qs_rel: *d_qs_rel,
                                        d_hi1_rel: *d_hi1_rel,
                                        d_sc_rel: *d_sc_rel,
                                        x_vec4_off: routed_mid / 4,
                                        y_f32_off: b_moe_out,
                                        route_ids_off: bm_ids_u32,
                                        route_w_off: bm_w_f32,
                                        counts_off: bm_counts_u32,
                                        slots_off: bm_slots_u32,
                                        batch: b_u,
                                        top_k: top_k_u,
                                    },
                                    down_gx, es.e_end - es.e_start, gz,
                                )?;
                            }
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_reduce,
                                &[&batch_act, &batch_act],
                                &MoeReducePush {
                                    hs: hs_u,
                                    top_k: top_k_u,
                                    moe_out_off: b_moe_out,
                                    shared_off: if shared.is_some() { b_o } else { u32::MAX },
                                    dst_off: b_o,
                                    batch: b_u,
                                },
                                (hs_u + 63) / 64, b_u, 1,
                            )?;
                            vk.barrier();
                        }
                        VkFfnSpec::AegonMoeResident {
                            router_slab_idx,
                            router_vec4,
                            bias_f32,
                            res: res_layer,
                            shared,
                        } => {
                            let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                            let moe_meta = batch_moe_meta.as_ref().expect("MoE layer requires batch_moe_meta");
                            let pipes = m.moe_slot_pipes.as_ref().expect("AegonMoeResident requires moe_slot_pipes");
                            let lut_buf = m.moe_lut_buf.as_ref().expect("AegonMoeResident requires moe_lut_buf");
                            let router_slab = &m.slabs[*router_slab_idx];
                            let num_exp_u = moe_cfg.num_experts as u32;
                            let top_k_u = moe_cfg.top_k as u32;
                            let exp_inter_u = moe_cfg.expert_intermediate as u32;

                            if let Some(sh) = shared {
                                let sh_in = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, sh.gate.had_log2, &[&sh.gate, &sh.up],
                                )?;
                                vk.dispatch_mat_gemm(&m.slabs[sh.gu_slab_idx], &sh.gate, None, &batch_act, &batch_q, &batch_m, &batch_act, sh_in, b_gate, b_u, sh.gate.rows)?;
                                vk.dispatch_mat_gemm(&m.slabs[sh.gu_slab_idx], &sh.up, None, &batch_act, &batch_q, &batch_m, &batch_act, sh_in, b_up, b_u, sh.up.rows)?;
                            }
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[router_slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: num_exp_u,
                                    cols: hs_u,
                                    w_vec4_off: *router_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_router_logits,
                                },
                                num_exp_u, b_u, 1,
                            )?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_topk,
                                &[&batch_act, router_slab, moe_meta, moe_meta],
                                &MoeTopkPush {
                                    num_experts: num_exp_u,
                                    top_k: top_k_u,
                                    logits_off: b_router_logits,
                                    bias_off: *bias_f32,
                                    ids_off: bm_ids_u32,
                                    weights_off: bm_w_f32,
                                    routed_scaling: moe_cfg.routed_scaling,
                                    norm_eps: moe_cfg.norm_eps,
                                },
                                b_u, 1, 1,
                            )?;
                            if let Some(sh) = shared {
                                let sh_cnt = b_u * sh.gate.rows;
                                vk.dispatch(
                                    &vk.p_act_mul,
                                    &[&batch_act, &batch_act, &batch_act],
                                    &ActMulPush { count: sh_cnt, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0, b_stride: 0 },
                                    (sh_cnt + 63) / 64, 1, 1,
                                )?;
                            }
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_group,
                                &[moe_meta, moe_meta],
                                &MoeGroupPush {
                                    num_experts: num_exp_u,
                                    batch: b_u,
                                    top_k: top_k_u,
                                    ids_off: bm_ids_u32,
                                    counts_off: bm_counts_u32,
                                    slots_off: bm_slots_u32,
                                },
                                num_exp_u, 1, 1,
                            )?;
                            if let Some(sh) = shared {
                                let sh_down_x = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_act, b_rot, sh.down.cols, b_u, sh.down.had_log2, &[&sh.down],
                                )?;
                                vk.dispatch_mat_gemm(&m.slabs[sh.down_slab_idx], &sh.down, None, &batch_act, &batch_q, &batch_m, &batch_act, sh_down_x, b_o, b_u, sh.down.rows)?;
                            }
                            vk.barrier();

                            dispatch_aegon_resident_prefill(
                                vk,
                                pipes,
                                &m.moe_expert_layouts,
                                &m.moe_slabs,
                                lut_buf,
                                &batch_act,
                                moe_meta,
                                res_layer,
                                hs_u,
                                exp_inter_u,
                                top_k_u,
                                b_u,
                                b_norm,
                                b_rot,
                                b_moe_mid,
                                b_moe_mid_rot,
                                b_moe_out,
                                bm_ids_u32,
                                bm_w_f32,
                                bm_counts_u32,
                                bm_slots_u32,
                                shared.is_some(),
                                b_o,
                            )?;
                        }
                        VkFfnSpec::AegonMoeBounded {
                            router_slab_idx,
                            router_vec4,
                            bias_f32,
                            had_log2,
                            shared,
                        } => {
                            let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                            let moe_meta = batch_moe_meta.as_ref().expect("MoE layer requires batch_moe_meta");
                            let io_meta = batch_meta_io.as_ref().expect("AegonMoeBounded prefill requires batch_meta_io");
                            let pipes = m.moe_slot_pipes.as_ref().expect("AegonMoeBounded requires moe_slot_pipes");
                            let bdata = m.bounded_moe.as_ref().expect("AegonMoeBounded requires bounded_moe");
                            let bs = self.bounded_moe.as_mut().expect("AegonMoeBounded session state");
                            let router_slab = &m.slabs[*router_slab_idx];
                            let num_exp_u = moe_cfg.num_experts as u32;
                            let top_k = moe_cfg.top_k;
                            let top_k_u = top_k as u32;
                            let exp_inter_u = moe_cfg.expert_intermediate as u32;
                            let en = &bdata.expert_names[l_idx];

                            if let Some(sh) = shared {
                                let sh_in = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, sh.gate.had_log2, &[&sh.gate, &sh.up],
                                )?;
                                vk.dispatch_mat_gemm(&m.slabs[sh.gu_slab_idx], &sh.gate, None, &batch_act, &batch_q, &batch_m, &batch_act, sh_in, b_gate, b_u, sh.gate.rows)?;
                                vk.dispatch_mat_gemm(&m.slabs[sh.gu_slab_idx], &sh.up, None, &batch_act, &batch_q, &batch_m, &batch_act, sh_in, b_up, b_u, sh.up.rows)?;
                            }
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[router_slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: num_exp_u,
                                    cols: hs_u,
                                    w_vec4_off: *router_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_router_logits,
                                },
                                num_exp_u, b_u, 1,
                            )?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_topk,
                                &[&batch_act, router_slab, moe_meta, moe_meta],
                                &MoeTopkPush {
                                    num_experts: num_exp_u,
                                    top_k: top_k_u,
                                    logits_off: b_router_logits,
                                    bias_off: *bias_f32,
                                    ids_off: bm_ids_u32,
                                    weights_off: bm_w_f32,
                                    routed_scaling: moe_cfg.routed_scaling,
                                    norm_eps: moe_cfg.norm_eps,
                                },
                                b_u, 1, 1,
                            )?;
                            if let Some(sh) = shared {
                                let sh_cnt = b_u * sh.gate.rows;
                                vk.dispatch(
                                    &vk.p_act_mul,
                                    &[&batch_act, &batch_act, &batch_act],
                                    &ActMulPush { count: sh_cnt, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0, b_stride: 0 },
                                    (sh_cnt + 63) / 64, 1, 1,
                                )?;
                            }
                            vk.barrier();

                            if let Some(sh) = shared {
                                let sh_down_x = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_act, b_rot, sh.down.cols, b_u, sh.down.had_log2, &[&sh.down],
                                )?;
                                vk.dispatch_mat_gemm(&m.slabs[sh.down_slab_idx], &sh.down, None, &batch_act, &batch_q, &batch_m, &batch_act, sh_down_x, b_o, b_u, sh.down.rows)?;
                                vk.barrier();
                            }

                            let routed_in = if *had_log2 > 0 {
                                vk.cmd_fwht(&batch_act, &batch_act, b_norm, b_rot, b_u * hs_u, *had_log2)?;
                                vk.barrier();
                                b_rot
                            } else {
                                b_norm
                            };

                            vk.barrier_transfer();
                            vk.cmd_copy(
                                moe_meta,
                                bm_ids_u32 as usize * 4,
                                io_meta,
                                bm_read_ids_u32 as usize * 4,
                                b * top_k * 4,
                            );
                            vk.submit_and_wait()?;
                            bs.expert_cache.finish_dgpu_demotes();
                            bs.expert_cache.release_pf_staging();

                            let n_ids = b * top_k;
                            let mut route_ids = vec![0u32; n_ids];
                            unsafe {
                                let src = (io_meta.mapped as *const u32).add(bm_read_ids_u32 as usize);
                                ptr::copy_nonoverlapping(src, route_ids.as_mut_ptr(), n_ids);
                            }

                            let mut per_eid: Vec<Vec<u32>> = vec![Vec::new(); moe_cfg.num_experts];
                            for tok in 0..b {
                                for k in 0..top_k {
                                    let eid = route_ids[tok * top_k + k] as usize;
                                    per_eid[eid].push(((tok as u32) << 8) | (k as u32));
                                }
                            }
                            let mut flat_slots: Vec<u32> = Vec::with_capacity(n_ids);
                            let mut eid_sbase_cnt: Vec<(u32, u32)> = vec![(0, 0); moe_cfg.num_experts];
                            let mut unique_eids: Vec<usize> = Vec::new();
                            let mut unique_u32: Vec<u32> = Vec::new();
                            for (eid, sls) in per_eid.iter().enumerate() {
                                if !sls.is_empty() {
                                    let sbase = flat_slots.len() as u32;
                                    flat_slots.extend_from_slice(sls);
                                    eid_sbase_cnt[eid] = (sbase, sls.len() as u32);
                                    unique_eids.push(eid);
                                    unique_u32.push(eid as u32);
                                }
                            }
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    flat_slots.as_ptr() as *const u8,
                                    io_meta.mapped,
                                    flat_slots.len() * 4,
                                );
                            }

                            bs.expert_cache.prepare_layer_prefetches(l_idx, &unique_u32);
                            let waves = bs.expert_cache.partition_waves(l_idx, &unique_eids);
                            let meta_words_buf = batch_meta_dev.as_ref().unwrap_or(io_meta);
                            let mut desc_host: Vec<u32> = Vec::with_capacity(moe_cfg.num_experts * 3);

                            vk.begin_batch()?;
                            if let Some(dev_meta) = batch_meta_dev.as_ref() {
                                vk.cmd_copy(io_meta, 0, dev_meta, 0, flat_slots.len() * 4);
                                vk.barrier_transfer();
                            }
                            for (wi, wave) in waves.iter().enumerate() {
                                resolve_bounded_wave_and_run(
                                    vk,
                                    &m.weights,
                                    l_idx,
                                    en,
                                    wave,
                                    bs,
                                    false,
                                    |vk, ec, _, _, ready, _is_last_chunk| {
                                        let mut groups: Vec<BoundedPrefillGroup> =
                                            Vec::with_capacity(ready.len());
                                        for &(sl, off, eid, dt) in ready {
                                            let (sbase, cnt) = eid_sbase_cnt[eid];
                                            if cnt > 0 {
                                                groups.push(BoundedPrefillGroup {
                                                    slab_idx: sl,
                                                    dtype: dt,
                                                    byte_off: off,
                                                    sbase,
                                                    cnt,
                                                });
                                            }
                                        }
                                        record_bounded_prefill_groups(
                                            vk,
                                            pipes,
                                            &m.moe_expert_layouts,
                                            &ec.slabs,
                                            &batch_act,
                                            moe_meta,
                                            meta_words_buf,
                                            &groups,
                                            &mut desc_host,
                                            bm_desc_u32,
                                            *had_log2,
                                            hs_u,
                                            exp_inter_u,
                                            top_k_u,
                                            b_u,
                                            routed_in,
                                            b_moe_mid,
                                            b_moe_mid_rot,
                                            b_moe_out,
                                            bm_w_f32,
                                            Some((io_meta, bm_desc_u32 as usize * 4)),
                                        )
                                    },
                                )?;
                                if wi + 1 < waves.len() {
                                    vk.submit_and_wait()?;
                                    bs.expert_cache.finish_dgpu_demotes();
                                    bs.expert_cache.release_pf_staging();
                                    vk.begin_batch()?;
                                }
                            }
                            bs.expert_cache.retire_layer_predictions(l_idx);

                            vk.barrier();
                            vk.dispatch(
                                &vk.p_moe_reduce,
                                &[&batch_act, &batch_act],
                                &MoeReducePush {
                                    hs: hs_u,
                                    top_k: top_k_u,
                                    moe_out_off: b_moe_out,
                                    shared_off: if shared.is_some() { b_o } else { u32::MAX },
                                    dst_off: b_o,
                                    batch: b_u,
                                },
                                (hs_u + 63) / 64, b_u, 1,
                            )?;
                            vk.barrier();
                            accum_macs = 0;
                        }
                    }

                    let (next_w2_slab, next_w2_off) = if l_idx + 1 < m.layers.len() {
                        let nl = &m.layers[l_idx + 1];
                        (&m.slabs[nl.attn_slab_idx], nl.attn_norm_f32)
                    } else {
                        (post_ffn_norm_slab, u32::MAX)
                    };
                    vk.dispatch(
                        &vk.p_rmsnorm_fuse,
                        &[&batch_act, post_ffn_norm_slab, next_w2_slab],
                        &RmsNormFusePush {
                            group_size: hs_u,
                            x_off: b_o,
                            h_off: b_h,
                            y_off: b_norm,
                            w1_off: layer.post_ffn_norm_f32,
                            w2_off: next_w2_off,
                            eps,
                            x_scale: 1.0,
                            h_scale: 1.0,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();

                    if let (Some(aux_dev), Some(slot)) = (
                        batch_aux_dev.as_ref(),
                        self.aux_layer_slot.get(l_idx).copied().flatten(),
                    ) {
                        let p_tap = self.p_aux_tap.as_ref().expect("aux tap pipeline");
                        let hs_v4 = hs_u / 4;
                        vk.dispatch(
                            p_tap,
                            &[&batch_act, aux_dev],
                            &AuxTapPush {
                                hs_vec4: hs_v4,
                                n_aux: n_aux as u32,
                                slot,
                                src_vec4_off: b_h / 4,
                                dst_vec4_off: 0,
                            },
                            (hs_v4 + 63) / 64,
                            b_u,
                            1,
                        )?;
                    }
                }

                if is_final_chunk {
                    let lm_macs = (cfg.vocab_size as u64).saturating_mul(hs as u64);
                    if !is_bounded_moe && accum_macs > 0 && accum_macs.saturating_add(lm_macs) > max_submit_macs {
                        vk.split_submit()?;
                    }
                }

                let logits_io_f32 = self.io_logits_f32;
                let ov_start = offset.max(win_start_idx);
                let ov_end = (offset + b).min(rows.len());
                let ov_cnt = if keep_n > 0 && ov_end > ov_start { ov_end - ov_start } else { 0 };
                let loc_start = ov_start.saturating_sub(offset);

                let lm_had = m.lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
                if ov_cnt > 0 {
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, &m.final_norm_slab, &batch_act],
                        &RmsNormPush {
                            group_size: hs_u,
                            x_off: b_h + (loc_start as u32) * hs_u,
                            w_off: m.final_norm_f32 | 0x8000_0000,
                            y_off: b_norm,
                            eps,
                        },
                        ov_cnt as u32, 1, 1,
                    )?;
                    vk.barrier();
                    if is_final_chunk {
                        let last_norm_off = b_norm + ((ov_cnt - 1) as u32) * hs_u;
                        let lm_x = if lm_had > 0 {
                            vk.cmd_fwht(&batch_act, &batch_act, last_norm_off, b_rot, hs_u, lm_had)?;
                            vk.barrier();
                            b_rot
                        } else {
                            last_norm_off
                        };
                        for chunk in &m.lm_chunks {
                            vk.dispatch_mat_gemv(
                                &chunk.slab,
                                &chunk.mat,
                                None,
                                &batch_act,
                                &self.io_buf,
                                lm_x / 4,
                                logits_io_f32 + chunk.row_start,
                                1.0,
                                0,
                            )?;
                        }
                    }
                    vk.barrier_transfer();
                    vk.cmd_copy(&batch_act, b_norm as usize * 4, &batch_in, 0, ov_cnt * hs * 4);
                } else if is_final_chunk {
                    let last_h_off = b_h + (b_u - 1) * hs_u;
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, &m.final_norm_slab, &batch_act],
                        &RmsNormPush {
                            group_size: hs_u,
                            x_off: last_h_off,
                            w_off: m.final_norm_f32 | 0x8000_0000,
                            y_off: b_norm,
                            eps,
                        },
                        1, 1, 1,
                    )?;
                    vk.barrier();
                    let lm_x = if lm_had > 0 {
                        vk.cmd_fwht(&batch_act, &batch_act, b_norm, b_rot, hs_u, lm_had)?;
                        vk.barrier();
                        b_rot
                    } else {
                        b_norm
                    };
                    for chunk in &m.lm_chunks {
                        vk.dispatch_mat_gemv(
                            &chunk.slab,
                            &chunk.mat,
                            None,
                            &batch_act,
                            &self.io_buf,
                            lm_x / 4,
                            logits_io_f32 + chunk.row_start,
                            1.0,
                            0,
                        )?;
                    }
                    vk.barrier_transfer();
                    vk.cmd_copy(
                        &batch_act,
                        b_norm as usize * 4,
                        &self.io_buf,
                        self.io_hidden_f32 as usize * 4,
                        hs * 4,
                    );
                }

                if let (Some(aux_dev), Some(aux_host)) = (batch_aux_dev.as_ref(), batch_aux_host.as_ref()) {
                    vk.barrier_transfer();
                    vk.cmd_copy(aux_dev, 0, aux_host, 0, b * n_aux * hs * 4);
                }

                vk.submit_and_wait()?;
                if let Some(bs) = &mut self.bounded_moe {
                    bs.expert_cache.finish_dgpu_demotes();
                    bs.expert_cache.release_pf_staging();
                    if is_final_chunk {
                        bs.expert_cache.retire_stale_prefetches(usize::MAX);
                        let pinned = m.device_bytes() as u64
                            + bs.expert_cache.slabs.iter().map(|s| s.size as u64).sum::<u64>();
                        bs.expert_cache.check_t2_pressure_now(pinned);
                    }
                }
                self.pos += b;
                self.verify_pending_batch = 0;
                self.aux_verify_rows = 0;
                offset += b;

                if let Some(sink) = aux_sink.as_deref_mut() {
                    if sink_prefers_dev {
                        let aux_dev = batch_aux_dev.as_ref().unwrap();
                        sink.on_aux_chunk(
                            pos0,
                            b,
                            AuxHiddenChunk::DeviceBuffer {
                                handle: aux_dev.buffer,
                                byte_offset: 0,
                                dtype: AuxHiddenDtype::F32,
                            },
                        )?;
                    } else {
                        let aux_host = batch_aux_host.as_ref().unwrap();
                        let slice = unsafe {
                            std::slice::from_raw_parts(aux_host.mapped as *const f32, b * n_aux * hs)
                        };
                        sink.on_aux_chunk(pos0, b, AuxHiddenChunk::HostF32(slice))?;
                    }
                }

                if ov_cnt > 0 {
                    let dst_base = (ov_start - win_start_idx) * hs;
                    unsafe {
                        let src = batch_in.mapped as *const f32;
                        ptr::copy_nonoverlapping(
                            src,
                            self.prefill_hidden_buf.as_mut_ptr().add(dst_base),
                            ov_cnt * hs,
                        );
                    }
                    if is_final_chunk {
                        let last_base = (keep_n - 1) * hs;
                        self.verify_hidden_buf[..hs]
                            .copy_from_slice(&self.prefill_hidden_buf[last_base..last_base + hs]);
                        self.verify_hidden_rows = 1;
                    }
                } else if is_final_chunk {
                    unsafe {
                        let src = (self.io_buf.mapped as *const f32).add(self.io_hidden_f32 as usize);
                        ptr::copy_nonoverlapping(src, self.verify_hidden_buf.as_mut_ptr(), hs);
                    }
                    self.verify_hidden_rows = 1;
                }

                if is_final_chunk {
                    unsafe {
                        let src = (self.io_buf.mapped as *const f32).add(logits_io_f32 as usize);
                        ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
                    }
                    self.logits_valid = true;
                } else {
                    self.logits_valid = false;
                }
            }
            self.rope_delta = next_rope as i64 - self.pos as i64;
            Ok(())
        })();

        vk.free_buffer(batch_act);
        vk.free_buffer(batch_in);
        vk.free_buffer(batch_q);
        vk.free_buffer(batch_m);
        if let Some(b) = batch_moe_meta {
            vk.free_buffer(b);
        }
        if let Some(b) = batch_meta_io {
            vk.free_buffer(b);
        }
        if let Some(b) = batch_meta_dev {
            vk.free_buffer(b);
        }
        if let Some(b) = batch_aux_dev {
            vk.free_buffer(b);
        }
        if let Some(b) = batch_aux_host {
            vk.free_buffer(b);
        }
        res
    }

    /// True: this Vulkan session implements the DSpark aux-hidden tap.
    #[inline]
    pub fn supports_aux_hidden(&self) -> bool {
        true
    }

    /// Control whether `verify_aux_hidden` host readback is performed on each decode/verify step.
    /// Defaults to `true` (so CPU drafters work out of the box); set to `false` when using a
    /// same-device GPU drafter (`DSparkVulkanDrafter`) for zero-readback operation.
    pub fn set_aux_host_readback(&mut self, enable: bool) {
        self.aux_host_readback = enable;
        if !enable {
            if let Some(b) = self.aux_verify_host_buf.take() {
                self.model.vk.free_buffer(b);
            }
            self.aux_verify_host.clear();
        }
    }

    /// Configure target layer indices tapped for DSpark (`&[]` disables capture with zero cost).
    pub fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        let vk = &self.model.vk;
        let cfg = &self.model.cfg;
        if layers.is_empty() {
            self.aux_layers.clear();
            self.aux_layer_slot.clear();
            self.aux_verify_rows = 0;
            self.aux_verify_host.clear();
            if let Some(b) = self.aux_verify_dev.take() {
                vk.free_buffer(b);
            }
            if let Some(b) = self.aux_verify_host_buf.take() {
                vk.free_buffer(b);
            }
            if let Some(p) = self.p_aux_tap.take() {
                vk.destroy_compute_pipeline(p);
            }
            return Ok(());
        }
        let mut slots = vec![None; cfg.num_hidden_layers];
        for (slot, &l) in layers.iter().enumerate() {
            if l >= cfg.num_hidden_layers {
                return Err(format!(
                    "aux hidden layer {l} out of range (num_hidden_layers={})",
                    cfg.num_hidden_layers
                ));
            }
            if slots[l].is_some() {
                return Err(format!("duplicate aux hidden layer index {l}"));
            }
            slots[l] = Some(slot as u32);
        }
        let need_bytes = self.vmax * layers.len() * cfg.hidden_size * 4;
        if self.p_aux_tap.is_none() {
            self.p_aux_tap = Some(vk.create_compute_pipeline(
                SPV_AUX_TAP,
                2,
                std::mem::size_of::<AuxTapPush>() as u32,
            )?);
        }
        if self.aux_verify_dev.as_ref().map_or(true, |b| b.size < need_bytes) {
            if let Some(old) = self.aux_verify_dev.take() {
                vk.free_buffer(old);
            }
            self.aux_verify_dev = Some(vk.alloc_buffer(need_bytes, false)?);
        }
        if self.aux_verify_host_buf.as_ref().is_some_and(|b| b.size < need_bytes) {
            if let Some(old) = self.aux_verify_host_buf.take() {
                vk.free_buffer(old);
            }
        }
        self.aux_layers = layers.to_vec();
        self.aux_layer_slot = slots;
        self.aux_verify_rows = 0;
        Ok(())
    }

    /// Tapped aux-hidden vector (`len == aux_layers.len() * hidden_size`) for `row in 0..B` of the
    /// last `forward_token` / `forward_verify_batch` / `forward_verify_argmax` (requires host readback enabled).
    pub fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        let stride = self.aux_layers.len() * self.model.cfg.hidden_size;
        if self.aux_layers.is_empty()
            || row >= self.aux_verify_rows
            || self.aux_verify_host.len() < (row + 1) * stride
        {
            return &[];
        }
        &self.aux_verify_host[row * stride..(row + 1) * stride]
    }

    /// Zero-readback on-device view of the last decode/verify step's `B` aux-hidden rows.
    pub fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        if self.aux_layers.is_empty() || self.aux_verify_rows == 0 {
            return None;
        }
        let dev = self.aux_verify_dev.as_ref()?;
        Some(AuxHiddenDeviceView {
            handle: dev.buffer,
            byte_offset: 0,
            row_stride_bytes: self.aux_layers.len() * self.model.cfg.hidden_size * 4,
            rows: self.aux_verify_rows,
            dtype: AuxHiddenDtype::F32,
        })
    }

    /// Post-final-norm hidden state (`len == hidden_size`) for `row` of the last
    /// `forward_verify_batch` / `forward_verify_argmax`, or `row == 0` after `forward_token` /
    /// `forward_token_argmax` / `prefill_tokens`.
    pub fn verify_hidden(&self, row: usize) -> &[f32] {
        let hs = self.model.cfg.hidden_size;
        assert!(
            row < self.verify_hidden_rows,
            "verify_hidden row {row} out of range (last step had {} rows)",
            self.verify_hidden_rows
        );
        &self.verify_hidden_buf[row * hs..(row + 1) * hs]
    }

    /// Configure how many trailing tokens of the next `prefill_tokens` call have their
    /// post-final-norm hidden states captured (default `0` = off with zero cost).
    pub fn set_prefill_hidden_window(&mut self, n: usize) {
        self.prefill_hidden_window = n;
        if n == 0 {
            self.prefill_hidden_buf.clear();
            self.prefill_hidden_first_pos = 0;
        }
    }

    /// Returns `(first_pos, flat_slice)` of post-final-norm hidden states (`count * hidden_size`)
    /// captured for up to the last `n` tokens of the last `prefill_tokens` call.
    pub fn prefill_hidden(&self) -> (usize, &[f32]) {
        (self.prefill_hidden_first_pos, &self.prefill_hidden_buf)
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans(&[PrefillSpan::Tokens(tokens)])
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let rp = self.next_rope_pos()?;
        self.forward_row(PrefillRow::Token(token_id), [rp; 3], compute_logits)
    }

    fn forward_row(&mut self, row: PrefillRow<'_>, rope: RopePos, compute_logits: bool) -> Result<(), String> {
        let mode = if compute_logits {
            Qwen35OutMode::FullLogitsSingle
        } else {
            Qwen35OutMode::NoLogits
        };
        self.run_forward_rows(&[row], rope, mode, false)
    }

    /// Read back the exact live GPU `state_buf` and per-layer live KV cache ranges (`0..self.pos`)
    /// into `out_bytes` via a single batched GPU copy to a cached host staging buffer, returning
    /// the per-layer slice descriptors inside `out_bytes` ordered by layer index.
    pub fn read_live_state_and_kv(
        &mut self,
        out_bytes: &mut Vec<u8>,
    ) -> Result<Vec<LayerBufferSlice>, String> {
        let cfg = &self.model.cfg;
        let pos = self.pos;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q8_live_bytes = pos * kv_dim;
        let sc_live_bytes = pos * (kv_dim / 32) * 2;
        let conv_bytes = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim() * 4;
        let s_bytes = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
        let sc_conv_bytes = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size * 4);
        let state_bytes = self.model.state_total_f32 * 4;

        let mut slices = Vec::with_capacity(cfg.num_hidden_layers * 4);
        let mut cursor = 0usize;
        let state_dst_base = 0usize;
        if state_bytes > 0 {
            cursor += state_bytes;
        }
        let mut kv_copies: Vec<(usize, usize, usize, usize)> = Vec::new(); // (kv_buf_idx, src_off, dst_off, len)
        for (l, layer) in self.model.layers.iter().enumerate() {
            match &layer.spec {
                VkLayerSpec::FullAttn { kv_buf_idx, .. } => {
                    if pos > 0 {
                        let pairs = [
                            ("kv_k_q8", self.kv_k_q8 as usize * 4, q8_live_bytes, StateElemKind::I8),
                            ("kv_k_sc", self.kv_k_sc as usize * 4, sc_live_bytes, StateElemKind::F16),
                            ("kv_v_q8", self.kv_v_q8 as usize * 4, q8_live_bytes, StateElemKind::I8),
                            ("kv_v_sc", self.kv_v_sc as usize * 4, sc_live_bytes, StateElemKind::F16),
                        ];
                        for (kind, src_off, len, elem_kind) in pairs {
                            if len > 0 {
                                let dst_off = cursor;
                                cursor += len;
                                kv_copies.push((*kv_buf_idx, src_off, dst_off, len));
                                slices.push(LayerBufferSlice {
                                    layer: l,
                                    kind,
                                    byte_offset: dst_off,
                                    byte_len: len,
                                    elem_kind,
                                });
                            }
                        }
                    }
                }
                VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. } => {
                    if conv_bytes > 0 {
                        slices.push(LayerBufferSlice {
                            layer: l,
                            kind: "dn_conv",
                            byte_offset: state_dst_base + (*state_conv_f32 as usize) * 4,
                            byte_len: conv_bytes,
                            elem_kind: StateElemKind::F32,
                        });
                    }
                    if s_bytes > 0 {
                        slices.push(LayerBufferSlice {
                            layer: l,
                            kind: "dn_s",
                            byte_offset: state_dst_base + (*state_s_f32 as usize) * 4,
                            byte_len: s_bytes,
                            elem_kind: StateElemKind::F32,
                        });
                    }
                }
                VkLayerSpec::ShortConv { state_conv_f32, .. } => {
                    if sc_conv_bytes > 0 {
                        slices.push(LayerBufferSlice {
                            layer: l,
                            kind: "sc_conv",
                            byte_offset: state_dst_base + (*state_conv_f32 as usize) * 4,
                            byte_len: sc_conv_bytes,
                            elem_kind: StateElemKind::F32,
                        });
                    }
                }
            }
        }

        out_bytes.resize(cursor, 0);
        if cursor == 0 {
            return Ok(slices);
        }

        self.ensure_handoff_staging(cursor.max(256))?;
        let staging = self.handoff_staging.as_ref().unwrap();
        let vk = &self.model.vk;
        vk.begin_batch()?;
        if state_bytes > 0 {
            if let Some(sb) = &self.state_buf {
                vk.cmd_copy(sb, 0, &staging.buf, state_dst_base, state_bytes);
            }
        }
        for &(kv_buf_idx, src_off, dst_off, len) in &kv_copies {
            vk.cmd_copy(&self.kv_bufs[kv_buf_idx], src_off, &staging.buf, dst_off, len);
        }
        vk.submit_and_wait()?;
        vk.invalidate_host_buf(staging, 0, cursor)?;
        unsafe {
            ptr::copy_nonoverlapping(staging.buf.mapped, out_bytes.as_mut_ptr(), cursor);
        }
        Ok(slices)
    }

    fn ensure_handoff_staging(&mut self, bytes: usize) -> Result<(), String> {
        if let Some(b) = join_host_staging(&mut self.pending_staging) {
            if let Some(old) = self.handoff_staging.replace(b) {
                self.model.vk.free_host_buffer(old);
            }
        }
        if self.handoff_staging.as_ref().is_some_and(|b| b.buf.size >= bytes) {
            return Ok(());
        }
        let alloc_bytes = if let Some(old) = self.handoff_staging.take() {
            let grown = bytes.max(old.buf.size.saturating_mul(2));
            self.model.vk.free_host_buffer(old);
            grown
        } else {
            bytes.saturating_add(bytes / 2).max(bytes)
        };
        let buf = self.model.vk.alloc_host_cached_buffer(alloc_bytes)?;
        self.handoff_staging = Some(buf);
        Ok(())
    }
}

const MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES: usize = 16 * 1024 * 1024;
/// Upper bound on the padding before each staged tensor (`minStorageBufferOffsetAlignment` <= 256).
const STAGING_ALIGN_SLACK: usize = 256;

#[inline]
fn qwen35_align_up(v: usize, align: usize) -> usize {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

#[inline]
fn qwen35_aligned_kv_subrange(
    q8_word_off: u32,
    sc_word_off: u32,
    sc_words: usize,
    align: u64,
    buf_bytes: usize,
) -> (u64, u64, u32, u32) {
    let byte_start = (q8_word_off as u64) * 4;
    let byte_end = ((sc_word_off as u64) + (sc_words as u64)) * 4;
    let base = byte_start & !(align - 1);
    let range = byte_end.min(buf_bytes as u64).saturating_sub(base).max(4);
    let q8_rel = ((byte_start - base) / 4) as u32;
    let sc_rel = (((sc_word_off as u64) * 4 - base) / 4) as u32;
    (base, range, q8_rel, sc_rel)
}

fn validate_qwen35_handoff(
    cfg: &Qwen35Config,
    max_ctx: usize,
    st: &HandoffState,
) -> Result<(), String> {
    if st.arch != "qwen35" {
        return Err(format!("handoff arch mismatch: expected \"qwen35\", got {:?}", st.arch));
    }
    if st.pos > max_ctx {
        return Err(format!("handoff pos {} exceeds session max_ctx {}", st.pos, max_ctx));
    }
    if (st.pos as i64) + st.rope_delta < 0 {
        return Err(format!("handoff pos {} + rope_delta {} is negative", st.pos, st.rope_delta));
    }
    if cfg.head_dim % 64 != 0 {
        return Err(format!("Qwen3.5 KV handoff requires head_dim % 64 == 0, got {}", cfg.head_dim));
    }
    if st.layers.len() != cfg.num_hidden_layers {
        return Err(format!(
            "handoff layer count mismatch: expected {}, got {}",
            cfg.num_hidden_layers,
            st.layers.len()
        ));
    }
    if !st.logits.is_empty() && st.logits.len() != cfg.vocab_size {
        return Err(format!(
            "handoff logits len mismatch: expected 0 or {}, got {}",
            cfg.vocab_size,
            st.logits.len()
        ));
    }
    let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim();
    let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
    let sc_conv_len = cfg
        .conv_mix
        .as_ref()
        .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
    let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
    let mut seen_fmt: Option<KvFormat> = None;
    for (l, ls) in st.layers.iter().enumerate() {
        match cfg.layer_kind(l) {
            DenseLayerKind::FullAttn => {
                let (fmt, kv_n_kv, kv_hd, kv_cap, kv_sliding) = match ls {
                    LayerState::Kv(kv) => {
                        let expected = kv.n_kv * kv.cap * kv.head_dim;
                        if kv.k.len() != expected || kv.v.len() != expected {
                            return Err(format!(
                                "handoff layer {l}: kv buffer len mismatch (k={}, v={}, expected={expected})",
                                kv.k.len(),
                                kv.v.len()
                            ));
                        }
                        (KvFormat::F16, kv.n_kv, kv.head_dim, kv.cap, kv.sliding)
                    }
                    LayerState::KvQ8(kv) => {
                        let expected = kv.n_kv * kv.cap * kv.head_dim;
                        let expected_sc = expected / 32;
                        if kv.k.len() != expected
                            || kv.v.len() != expected
                            || kv.k_sc.len() != expected_sc
                            || kv.v_sc.len() != expected_sc
                        {
                            return Err(format!(
                                "handoff layer {l}: q8 kv buffer len mismatch (k={}, v={}, k_sc={}, v_sc={}, expected=({expected},{expected_sc}))",
                                kv.k.len(),
                                kv.v.len(),
                                kv.k_sc.len(),
                                kv.v_sc.len()
                            ));
                        }
                        (KvFormat::Q8G32, kv.n_kv, kv.head_dim, kv.cap, kv.sliding)
                    }
                    _ => {
                        return Err(format!(
                            "handoff layer {l}: expected LayerState::Kv or LayerState::KvQ8 for full attention"
                        ));
                    }
                };
                if let Some(prev) = seen_fmt {
                    if prev != fmt {
                        return Err(format!(
                            "handoff layer {l}: mixed KV formats ({prev:?} vs {fmt:?})"
                        ));
                    }
                } else {
                    seen_fmt = Some(fmt);
                }
                if kv_n_kv != cfg.num_key_value_heads || kv_hd != cfg.head_dim {
                    return Err(format!(
                        "handoff layer {l}: kv shape mismatch (got n_kv={kv_n_kv} hd={kv_hd}, expected n_kv={} hd={})",
                        cfg.num_key_value_heads, cfg.head_dim
                    ));
                }
                if kv_sliding {
                    return Err(format!("handoff layer {l}: Qwen3.5 full-attention layer must be linear (sliding == false)"));
                }
                if st.pos > kv_cap {
                    return Err(format!("handoff layer {l}: pos {} exceeds kv.cap {kv_cap}", st.pos));
                }
            }
            DenseLayerKind::SlidingAttn => {
                let (fmt, kv_n_kv, kv_hd, kv_cap, kv_sliding) = match ls {
                    LayerState::Kv(kv) => {
                        let expected = kv.n_kv * kv.cap * kv.head_dim;
                        if kv.k.len() != expected || kv.v.len() != expected {
                            return Err(format!(
                                "handoff layer {l}: sliding kv buffer len mismatch (k={}, v={}, expected={expected})",
                                kv.k.len(),
                                kv.v.len()
                            ));
                        }
                        (KvFormat::F16, kv.n_kv, kv.head_dim, kv.cap, kv.sliding)
                    }
                    LayerState::KvQ8(kv) => {
                        let expected = kv.n_kv * kv.cap * kv.head_dim;
                        let expected_sc = expected / 32;
                        if kv.k.len() != expected
                            || kv.v.len() != expected
                            || kv.k_sc.len() != expected_sc
                            || kv.v_sc.len() != expected_sc
                        {
                            return Err(format!(
                                "handoff layer {l}: sliding q8 kv buffer len mismatch (k={}, v={}, k_sc={}, v_sc={}, expected=({expected},{expected_sc}))",
                                kv.k.len(),
                                kv.v.len(),
                                kv.k_sc.len(),
                                kv.v_sc.len()
                            ));
                        }
                        (KvFormat::Q8G32, kv.n_kv, kv.head_dim, kv.cap, kv.sliding)
                    }
                    _ => {
                        return Err(format!(
                            "handoff layer {l}: expected LayerState::Kv or LayerState::KvQ8 for sliding attention"
                        ));
                    }
                };
                if let Some(prev) = seen_fmt {
                    if prev != fmt {
                        return Err(format!(
                            "handoff layer {l}: mixed KV formats ({prev:?} vs {fmt:?})"
                        ));
                    }
                } else {
                    seen_fmt = Some(fmt);
                }
                let cap_ok = if kv_sliding { kv_cap >= sw } else { st.pos <= kv_cap };
                if kv_n_kv != cfg.num_key_value_heads || kv_hd != cfg.head_dim || !cap_ok {
                    return Err(format!(
                        "handoff layer {l}: incompatible sliding KV metadata (n_kv={kv_n_kv} hd={kv_hd} cap={kv_cap} sliding={kv_sliding} sw={sw})"
                    ));
                }
            }
            DenseLayerKind::DeltaNet => {
                let LayerState::Recurrent(r) = ls else {
                    return Err(format!("handoff layer {l}: expected LayerState::Recurrent for DeltaNet"));
                };
                if r.conv.len() != conv_len || r.s.len() != s_len {
                    return Err(format!(
                        "handoff layer {l}: DeltaNet state len mismatch (conv={}, s={}, expected conv={conv_len}, s={s_len})",
                        r.conv.len(),
                        r.s.len()
                    ));
                }
            }
            DenseLayerKind::ShortConv => {
                let LayerState::Recurrent(r) = ls else {
                    return Err(format!("handoff layer {l}: expected LayerState::Recurrent for ShortConv"));
                };
                if r.conv.len() != sc_conv_len || !r.s.is_empty() {
                    return Err(format!(
                        "handoff layer {l}: ShortConv state len mismatch (conv={} expected {sc_conv_len}, s={})",
                        r.conv.len(),
                        r.s.len()
                    ));
                }
            }
        }
    }
    Ok(())
}

impl Qwen35VulkanSession {
    fn export_state_inner(&mut self, out: &mut HandoffState, as_q8: bool) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if hd % 64 != 0 {
            return Err(format!("Qwen3.5 KV handoff requires head_dim % 64 == 0, got {hd}"));
        }
        let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let sc_conv_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let src_cap = self.max_ctx;
        let full_dst_cap = if as_q8 { self.pos } else { src_cap };
        let kv_q8_words = self.kv_q8_words;
        let kv_sc_words = self.kv_sc_words;
        let pos = self.pos;

        out.arch.clear();
        out.arch.push_str("qwen35");
        out.pos = pos;
        out.rope_delta = self.rope_delta;

        if out.layers.len() != cfg.num_hidden_layers {
            out.layers.clear();
            out.layers.reserve(cfg.num_hidden_layers);
            for l in 0..cfg.num_hidden_layers {
                match cfg.layer_kind(l) {
                    DenseLayerKind::FullAttn => {
                        if as_q8 {
                            out.layers.push(LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, full_dst_cap, false)));
                        } else {
                            out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, full_dst_cap, false)));
                        }
                    }
                    DenseLayerKind::SlidingAttn => {
                        if as_q8 {
                            out.layers.push(LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, sw, true)));
                        } else {
                            out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, sw, true)));
                        }
                    }
                    DenseLayerKind::DeltaNet => {
                        out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; conv_len],
                            s: vec![0.0; s_len],
                        }));
                    }
                    DenseLayerKind::ShortConv => {
                        out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; sc_conv_len],
                            s: Vec::new(),
                        }));
                    }
                }
            }
        } else {
            for (l, slot) in out.layers.iter_mut().enumerate() {
                match cfg.layer_kind(l) {
                    DenseLayerKind::FullAttn => {
                        if as_q8 {
                            match slot {
                                LayerState::KvQ8(kv) => kv.reshape(n_kv, hd, full_dst_cap, false),
                                _ => *slot = LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, full_dst_cap, false)),
                            }
                        } else {
                            match slot {
                                LayerState::Kv(kv) => kv.reshape(n_kv, hd, full_dst_cap, false),
                                _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, full_dst_cap, false)),
                            }
                        }
                    }
                    DenseLayerKind::SlidingAttn => {
                        if as_q8 {
                            match slot {
                                LayerState::KvQ8(kv) => kv.reshape(n_kv, hd, sw, true),
                                _ => *slot = LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, sw, true)),
                            }
                        } else {
                            match slot {
                                LayerState::Kv(kv) => kv.reshape(n_kv, hd, sw, true),
                                _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, sw, true)),
                            }
                        }
                    }
                    DenseLayerKind::DeltaNet => match slot {
                        LayerState::Recurrent(r) => {
                            r.conv.resize(conv_len, 0.0);
                            r.s.resize(s_len, 0.0);
                        }
                        _ => {
                            *slot = LayerState::Recurrent(RecurrentLayerState {
                                conv: vec![0.0; conv_len],
                                s: vec![0.0; s_len],
                            });
                        }
                    },
                    DenseLayerKind::ShortConv => match slot {
                        LayerState::Recurrent(r) => {
                            r.conv.resize(sc_conv_len, 0.0);
                            r.s.clear();
                        }
                        _ => {
                            *slot = LayerState::Recurrent(RecurrentLayerState {
                                conv: vec![0.0; sc_conv_len],
                                s: Vec::new(),
                            });
                        }
                    },
                }
            }
        }

        enum ExportJob<'a> {
            KvHalf {
                q8: &'a [u32],
                sc: &'a [u32],
                dst: &'a mut [u16],
                dst_cap: usize,
                dst_sliding: bool,
                live: std::ops::Range<usize>,
            },
            KvQ8Half {
                q8: &'a [u32],
                sc: &'a [u32],
                dst_q: &'a mut [u8],
                dst_sc: &'a mut [u16],
                dst_cap: usize,
                dst_sliding: bool,
                live: std::ops::Range<usize>,
            },
            Recurrent {
                conv_src: &'a [f32],
                s_src: &'a [f32],
                conv_dst: &'a mut [f32],
                s_dst: &'a mut [f32],
            },
        }

        let num_hidden_layers = cfg.num_hidden_layers;
        let t_cp = std::time::Instant::now();
        let need_stage = !self.model.vk.is_uma;
        let state_bytes = self.model.state_total_f32 * 4;
        let kv_bytes = self.kv_buf_u32 * 4;
        let kv_stage_count = if pos > 0 { self.kv_bufs.len() } else { 0 };
        let total_stage = state_bytes + kv_stage_count * kv_bytes;
        if need_stage && total_stage > 0 {
            self.ensure_handoff_staging(total_stage.max(256))?;
            let staging = self.handoff_staging.as_ref().unwrap();
            let vk = &self.model.vk;
            vk.begin_batch()?;
            if let Some(sb) = &self.state_buf {
                vk.cmd_copy(sb, 0, &staging.buf, 0, state_bytes);
            }
            for i in 0..kv_stage_count {
                vk.cmd_copy(&self.kv_bufs[i], 0, &staging.buf, state_bytes + i * kv_bytes, kv_bytes);
            }
            vk.submit_and_wait()?;
            vk.invalidate_host_buf(staging, 0, total_stage)?;
        }
        let st_f32: &[f32] = if state_bytes > 0 {
            unsafe {
                let ptr = if need_stage {
                    self.handoff_staging.as_ref().unwrap().buf.mapped as *const f32
                } else {
                    self.state_buf.as_ref().unwrap().mapped as *const f32
                };
                std::slice::from_raw_parts(ptr, self.model.state_total_f32)
            }
        } else {
            &[]
        };
        let mut jobs: Vec<ExportJob<'_>> = Vec::with_capacity(num_hidden_layers + self.model.num_kv_bufs);

        for (layer, out_slot) in self.model.layers.iter().zip(out.layers.iter_mut()) {
            match (&layer.spec, out_slot) {
                (
                    VkLayerSpec::FullAttn { kv_buf_idx, .. },
                    LayerState::Kv(kv),
                ) => {
                    if pos > 0 {
                        let raw = unsafe {
                            let ptr = if need_stage {
                                self.handoff_staging
                                    .as_ref()
                                    .unwrap()
                                    .buf
                                    .mapped
                                    .add(state_bytes + (*kv_buf_idx) * kv_bytes) as *const u32
                            } else {
                                self.kv_bufs[*kv_buf_idx].mapped as *const u32
                            };
                            std::slice::from_raw_parts(ptr, self.kv_buf_u32)
                        };
                        let (kq, ks) = (self.kv_k_q8 as usize, self.kv_k_sc as usize);
                        let (vq, vs) = (self.kv_v_q8 as usize, self.kv_v_sc as usize);
                        let live = kv.live_range(pos);
                        let kv_cap = kv.cap;
                        let kv_sliding = kv.sliding;
                        jobs.push(ExportJob::KvHalf {
                            q8: &raw[kq..kq + kv_q8_words],
                            sc: &raw[ks..ks + kv_sc_words],
                            dst: &mut kv.k,
                            dst_cap: kv_cap,
                            dst_sliding: kv_sliding,
                            live: live.clone(),
                        });
                        jobs.push(ExportJob::KvHalf {
                            q8: &raw[vq..vq + kv_q8_words],
                            sc: &raw[vs..vs + kv_sc_words],
                            dst: &mut kv.v,
                            dst_cap: kv_cap,
                            dst_sliding: kv_sliding,
                            live,
                        });
                    }
                }
                (
                    VkLayerSpec::FullAttn { kv_buf_idx, .. },
                    LayerState::KvQ8(kv),
                ) => {
                    if pos > 0 {
                        let raw = unsafe {
                            let ptr = if need_stage {
                                self.handoff_staging
                                    .as_ref()
                                    .unwrap()
                                    .buf
                                    .mapped
                                    .add(state_bytes + (*kv_buf_idx) * kv_bytes) as *const u32
                            } else {
                                self.kv_bufs[*kv_buf_idx].mapped as *const u32
                            };
                            std::slice::from_raw_parts(ptr, self.kv_buf_u32)
                        };
                        let (kq, ks) = (self.kv_k_q8 as usize, self.kv_k_sc as usize);
                        let (vq, vs) = (self.kv_v_q8 as usize, self.kv_v_sc as usize);
                        let kv_cap = kv.cap;
                        let kv_sliding = kv.sliding;
                        let live = if kv_sliding { pos.saturating_sub(kv_cap)..pos } else { 0..pos };
                        jobs.push(ExportJob::KvQ8Half {
                            q8: &raw[kq..kq + kv_q8_words],
                            sc: &raw[ks..ks + kv_sc_words],
                            dst_q: &mut kv.k,
                            dst_sc: &mut kv.k_sc,
                            dst_cap: kv_cap,
                            dst_sliding: kv_sliding,
                            live: live.clone(),
                        });
                        jobs.push(ExportJob::KvQ8Half {
                            q8: &raw[vq..vq + kv_q8_words],
                            sc: &raw[vs..vs + kv_sc_words],
                            dst_q: &mut kv.v,
                            dst_sc: &mut kv.v_sc,
                            dst_cap: kv_cap,
                            dst_sliding: kv_sliding,
                            live,
                        });
                    }
                }
                (
                    VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    let s0 = *state_s_f32 as usize;
                    jobs.push(ExportJob::Recurrent {
                        conv_src: &st_f32[c0..c0 + conv_len],
                        s_src: &st_f32[s0..s0 + s_len],
                        conv_dst: &mut r.conv,
                        s_dst: &mut r.s,
                    });
                }
                (
                    VkLayerSpec::ShortConv { state_conv_f32, .. },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    jobs.push(ExportJob::Recurrent {
                        conv_src: &st_f32[c0..c0 + sc_conv_len],
                        s_src: &[],
                        conv_dst: &mut r.conv,
                        s_dst: &mut r.s,
                    });
                }
                _ => unreachable!(),
            }
        }

        let run_job = |job: ExportJob<'_>| match job {
            ExportJob::KvHalf { q8, sc, dst, dst_cap, dst_sliding, live } => {
                q8g32_to_f16_head_major(q8, sc, n_kv, hd, src_cap, false, dst_cap, dst_sliding, live, dst);
            }
            ExportJob::KvQ8Half { q8, sc, dst_q, dst_sc, dst_cap, dst_sliding, live } => {
                q8g32_slot_to_head_major(q8, sc, n_kv, hd, src_cap, false, dst_cap, dst_sliding, live, dst_q, dst_sc);
            }
            ExportJob::Recurrent { conv_src, s_src, conv_dst, s_dst } => {
                conv_dst.copy_from_slice(conv_src);
                if !s_src.is_empty() {
                    s_dst.copy_from_slice(s_src);
                }
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(jobs.len().max(1));
        if n_threads <= 1 {
            for job in jobs {
                run_job(job);
            }
        } else {
            let queue = Mutex::new(jobs);
            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| {
                        while let Some(job) = queue.lock().unwrap().pop() {
                            run_job(job);
                        }
                    });
                }
            });
        }

        if self.logits_valid {
            out.logits.resize(self.logits.len(), 0.0);
            out.logits.copy_from_slice(&self.logits);
        } else {
            out.logits.clear();
        }
        self.last_handoff_phases = HandoffPhaseTimings {
            gpu_ms: 0.0,
            memcpy_ms: t_cp.elapsed().as_secs_f64() * 1e3,
            sync_ms: 0.0,
            used_gpu: false,
        };
        Ok(())
    }
}

impl KvStateHandoff for Qwen35VulkanSession {
    fn handoff_arch(&self) -> &'static str {
        "qwen35"
    }

    fn accepts_q8_state(&self) -> bool {
        true
    }

    /// Export Qwen3.5 Vulkan state to canonical [`HandoffState`]:
    /// - Full-attention layers: Q8_G32 slot-major (`kv_bufs[i]`: `K_q8 | K_sc | V_q8 | V_sc`)
    ///   dequantized to canonical FP16 head-major `[n_kv][self.max_ctx][head_dim]` (linear).
    /// - Gated DeltaNet layers: bit-exact f32 `memcpy` — Vulkan `vk_conv_silu.comp` stores
    ///   `[(conv_kernel - 1)][qkv_dim]` oldest-row-first and `vk_deltanet.comp` stores
    ///   `[n_v_heads][d_k][d_v]` row-major, both identical to canonical layout.
    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        self.export_state_inner(out, false)
    }

    fn export_state_q8(&mut self, out: &mut HandoffState) -> Result<bool, String> {
        self.export_state_inner(out, true)?;
        Ok(true)
    }

    /// Import canonical [`HandoffState`] into this Vulkan session (requantizing FP16 KV to Q8_G32
    /// and copying DeltaNet f32 state in parallel across layers/K/V). On error `self` is unchanged.
    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        validate_qwen35_handoff(cfg, self.max_ctx, st)?;

        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let sc_conv_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
        let dst_cap = self.max_ctx;
        let kv_q8_words = self.kv_q8_words;
        let kv_sc_words = self.kv_sc_words;
        let pos = st.pos;

        enum ImportJob<'a> {
            KvHalf {
                src: &'a [u16],
                src_cap: usize,
                src_sliding: bool,
                live: std::ops::Range<usize>,
                q8: &'a mut [u32],
                sc: &'a mut [u32],
            },
            KvQ8Half {
                src_q: &'a [u8],
                src_sc: &'a [u16],
                src_cap: usize,
                src_sliding: bool,
                live: std::ops::Range<usize>,
                q8: &'a mut [u32],
                sc: &'a mut [u32],
            },
            Recurrent {
                conv_src: &'a [f32],
                s_src: &'a [f32],
                conv_dst: &'a mut [f32],
                s_dst: &'a mut [f32],
            },
        }

        let num_hidden_layers = cfg.num_hidden_layers;
        let t_cp = std::time::Instant::now();
        let need_stage = !self.model.vk.is_uma;
        let state_bytes = self.model.state_total_f32 * 4;
        let kv_bytes = self.kv_buf_u32 * 4;
        let kv_stage_count = if pos > 0 { self.kv_bufs.len() } else { 0 };
        let total_stage = state_bytes + kv_stage_count * kv_bytes;
        if need_stage && total_stage > 0 {
            self.ensure_handoff_staging(total_stage.max(256))?;
        }
        let stage_base: *mut u8 = if need_stage && total_stage > 0 {
            self.handoff_staging.as_ref().unwrap().buf.mapped
        } else {
            ptr::null_mut()
        };
        let mut st_rest: &mut [f32] = if state_bytes > 0 {
            unsafe {
                let ptr = if need_stage {
                    stage_base as *mut f32
                } else {
                    self.state_buf.as_ref().unwrap().mapped as *mut f32
                };
                std::slice::from_raw_parts_mut(ptr, self.model.state_total_f32)
            }
        } else {
            &mut []
        };
        let mut st_cursor = 0usize;
        let mut kv_idx_cur = 0usize;
        let mut kv_iter = self.kv_bufs.iter_mut();
        let mut jobs: Vec<ImportJob<'_>> = Vec::with_capacity(num_hidden_layers + self.model.num_kv_bufs);

        for (layer, in_slot) in self.model.layers.iter().zip(st.layers.iter()) {
            match (&layer.spec, in_slot) {
                (
                    VkLayerSpec::FullAttn { .. },
                    LayerState::Kv(kv),
                ) => {
                    let kb = kv_iter.next().expect("kv_bufs length matches FullAttn layer count");
                    let this_kv_idx = kv_idx_cur;
                    kv_idx_cur += 1;
                    debug_assert_eq!(self.kv_k_q8 as usize, 0);
                    debug_assert_eq!(self.kv_k_sc as usize, kv_q8_words);
                    debug_assert_eq!(self.kv_v_q8 as usize, kv_q8_words + kv_sc_words);
                    debug_assert_eq!(self.kv_v_sc as usize, 2 * kv_q8_words + kv_sc_words);
                    if pos > 0 {
                        let raw = unsafe {
                            let ptr = if need_stage {
                                stage_base.add(state_bytes + this_kv_idx * kv_bytes) as *mut u32
                            } else {
                                kb.mapped as *mut u32
                            };
                            std::slice::from_raw_parts_mut(ptr, self.kv_buf_u32)
                        };
                        let (k_q8, r1) = raw.split_at_mut(kv_q8_words);
                        let (k_sc, r2) = r1.split_at_mut(kv_sc_words);
                        let (v_q8, v_sc) = r2.split_at_mut(kv_q8_words);
                        let live = kv.live_range(pos);
                        jobs.push(ImportJob::KvHalf {
                            src: &kv.k,
                            src_cap: kv.cap,
                            src_sliding: kv.sliding,
                            live: live.clone(),
                            q8: k_q8,
                            sc: k_sc,
                        });
                        jobs.push(ImportJob::KvHalf {
                            src: &kv.v,
                            src_cap: kv.cap,
                            src_sliding: kv.sliding,
                            live,
                            q8: v_q8,
                            sc: &mut v_sc[..kv_sc_words],
                        });
                    }
                }
                (
                    VkLayerSpec::FullAttn { .. },
                    LayerState::KvQ8(kv),
                ) => {
                    let kb = kv_iter.next().expect("kv_bufs length matches FullAttn layer count");
                    let this_kv_idx = kv_idx_cur;
                    kv_idx_cur += 1;
                    debug_assert_eq!(self.kv_k_q8 as usize, 0);
                    debug_assert_eq!(self.kv_k_sc as usize, kv_q8_words);
                    debug_assert_eq!(self.kv_v_q8 as usize, kv_q8_words + kv_sc_words);
                    debug_assert_eq!(self.kv_v_sc as usize, 2 * kv_q8_words + kv_sc_words);
                    if pos > 0 {
                        let raw = unsafe {
                            let ptr = if need_stage {
                                stage_base.add(state_bytes + this_kv_idx * kv_bytes) as *mut u32
                            } else {
                                kb.mapped as *mut u32
                            };
                            std::slice::from_raw_parts_mut(ptr, self.kv_buf_u32)
                        };
                        let (k_q8, r1) = raw.split_at_mut(kv_q8_words);
                        let (k_sc, r2) = r1.split_at_mut(kv_sc_words);
                        let (v_q8, v_sc) = r2.split_at_mut(kv_q8_words);
                        let live = if kv.sliding { pos.saturating_sub(kv.cap)..pos } else { 0..pos };
                        jobs.push(ImportJob::KvQ8Half {
                            src_q: &kv.k,
                            src_sc: &kv.k_sc,
                            src_cap: kv.cap,
                            src_sliding: kv.sliding,
                            live: live.clone(),
                            q8: k_q8,
                            sc: k_sc,
                        });
                        jobs.push(ImportJob::KvQ8Half {
                            src_q: &kv.v,
                            src_sc: &kv.v_sc,
                            src_cap: kv.cap,
                            src_sliding: kv.sliding,
                            live,
                            q8: v_q8,
                            sc: &mut v_sc[..kv_sc_words],
                        });
                    }
                }
                (
                    VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    let s0 = *state_s_f32 as usize;
                    debug_assert!(c0 >= st_cursor && s0 >= c0 + conv_len);
                    let (_, after_pad1) = st_rest.split_at_mut(c0 - st_cursor);
                    let (conv_dst, after_conv) = after_pad1.split_at_mut(conv_len);
                    let (_, after_pad2) = after_conv.split_at_mut(s0 - (c0 + conv_len));
                    let (s_dst, tail) = after_pad2.split_at_mut(s_len);
                    st_rest = tail;
                    st_cursor = s0 + s_len;
                    jobs.push(ImportJob::Recurrent {
                        conv_src: &r.conv,
                        s_src: &r.s,
                        conv_dst,
                        s_dst,
                    });
                }
                (
                    VkLayerSpec::ShortConv { state_conv_f32, .. },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    debug_assert!(c0 >= st_cursor);
                    let (_, after_pad1) = st_rest.split_at_mut(c0 - st_cursor);
                    let (conv_dst, tail) = after_pad1.split_at_mut(sc_conv_len);
                    st_rest = tail;
                    st_cursor = c0 + sc_conv_len;
                    jobs.push(ImportJob::Recurrent {
                        conv_src: &r.conv,
                        s_src: &[],
                        conv_dst,
                        s_dst: &mut [],
                    });
                }
                _ => unreachable!(),
            }
        }

        let run_job = |job: ImportJob<'_>| match job {
            ImportJob::KvHalf { src, src_cap, src_sliding, live, q8, sc } => {
                f16_head_major_to_q8g32(src, n_kv, hd, src_cap, src_sliding, dst_cap, false, live, q8, sc);
            }
            ImportJob::KvQ8Half { src_q, src_sc, src_cap, src_sliding, live, q8, sc } => {
                q8g32_head_to_slot_major(src_q, src_sc, n_kv, hd, src_cap, src_sliding, dst_cap, false, live, q8, sc);
            }
            ImportJob::Recurrent { conv_src, s_src, conv_dst, s_dst } => {
                conv_dst.copy_from_slice(conv_src);
                if !s_src.is_empty() {
                    s_dst.copy_from_slice(s_src);
                }
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(jobs.len().max(1));
        if n_threads <= 1 {
            for job in jobs {
                run_job(job);
            }
        } else {
            let queue = Mutex::new(jobs);
            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| {
                        while let Some(job) = queue.lock().unwrap().pop() {
                            run_job(job);
                        }
                    });
                }
            });
        }

        if need_stage && total_stage > 0 {
            let staging = self.handoff_staging.as_ref().unwrap();
            let vk = &self.model.vk;
            vk.flush_host_buf(staging, 0, total_stage)?;
            vk.begin_batch()?;
            if let Some(sb) = &self.state_buf {
                vk.cmd_copy(&staging.buf, 0, sb, 0, state_bytes);
            }
            for i in 0..kv_stage_count {
                vk.cmd_copy(&staging.buf, state_bytes + i * kv_bytes, &self.kv_bufs[i], 0, kv_bytes);
            }
            vk.submit_and_wait()?;
        }

        self.pos = pos;
        self.rope_delta = st.rope_delta;
        self.verify_pending_batch = 0;
        if st.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        }
        self.last_handoff_phases = HandoffPhaseTimings {
            gpu_ms: 0.0,
            memcpy_ms: t_cp.elapsed().as_secs_f64() * 1e3,
            sync_ms: 0.0,
            used_gpu: false,
        };
        Ok(())
    }

    fn supports_vhf_handoff(&self) -> bool {
        self.model.vk.has_kv_vhf_pipelines() || self.model.vk.has_kv_q8_pipelines()
    }

    fn vhf_layer_specs(&self) -> Option<Vec<Option<VhfLayerSpec>>> {
        let cfg = &self.model.cfg;
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        Some(
            (0..cfg.num_hidden_layers)
                .map(|l| match cfg.layer_kind(l) {
                    DenseLayerKind::FullAttn => Some(VhfLayerSpec {
                        n_kv: cfg.num_key_value_heads,
                        head_dim: cfg.head_dim,
                        cap: self.max_ctx,
                        sliding: false,
                        format: KvFormat::Q8G32,
                    }),
                    DenseLayerKind::SlidingAttn => Some(VhfLayerSpec {
                        n_kv: cfg.num_key_value_heads,
                        head_dim: cfg.head_dim,
                        cap: sw,
                        sliding: true,
                        format: KvFormat::Q8G32,
                    }),
                    DenseLayerKind::DeltaNet | DenseLayerKind::ShortConv => None,
                })
                .collect(),
        )
    }

    fn prepare_vhf_export(&mut self, end_pos: usize, dst_specs: Option<&[Option<VhfLayerSpec>]>) {
        // Only the first handoff needs this; later turns reuse or grow the buffer.
        if self.handoff_staging.is_some()
            || self.pending_staging.is_some()
            || !(self.model.vk.has_kv_vhf_pipelines() || self.model.vk.has_kv_q8_pipelines())
        {
            return;
        }
        let cfg = &self.model.cfg;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let mut bytes = 0usize;
        for (l, layer) in self.model.layers.iter().enumerate() {
            if let VkLayerSpec::FullAttn { sliding_window, .. } = &layer.spec {
                let is_sw = *sliding_window > 0;
                let (cap, sliding, fmt) = match dst_specs.and_then(|s| s.get(l).copied().flatten()) {
                    Some(spec) => (spec.cap, spec.sliding, spec.format),
                    None => (if is_sw { sw } else { self.max_ctx }, is_sw, KvFormat::F16),
                };
                let slots = if sliding { end_pos.min(cap) } else { end_pos };
                let tensor = match fmt {
                    KvFormat::F16 => n_kv * slots * hd * 2,
                    KvFormat::Q8G32 => kv_q8_tensor_bytes(n_kv, slots, hd),
                };
                bytes += 2 * (tensor + STAGING_ALIGN_SLACK);
            }
        }
        let copy_dn = self
            .state_buf
            .as_ref()
            .is_some_and(|sb| self.model.vk.is_uma || sb.mapped.is_null());
        if copy_dn && self.model.state_total_f32 > 0 {
            bytes += self.model.state_total_f32 * 4 + STAGING_ALIGN_SLACK;
        }
        self.pending_staging = spawn_host_staging(&self.model.vk, bytes);
    }

    fn export_vhf_with(
        &mut self,
        dst_specs: Option<&[Option<VhfLayerSpec>]>,
        consumer: &mut dyn FnMut(&VhfTransferView<'_>) -> Result<Option<HandoffPhaseTimings>, String>,
    ) -> Result<Option<(HandoffPhaseTimings, u64)>, String> {
        let vk = &self.model.vk;
        let cfg = &self.model.cfg;
        let num_hidden_layers = cfg.num_hidden_layers;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if hd == 0 || hd % 64 != 0 {
            return Ok(None);
        }
        let kv_fmt = if let Some(specs) = dst_specs {
            if specs.len() != num_hidden_layers {
                return Ok(None);
            }
            let mut fmt: Option<KvFormat> = None;
            for (l, layer) in self.model.layers.iter().enumerate() {
                if matches!(layer.spec, VkLayerSpec::FullAttn { .. }) {
                    let f = specs[l].map_or(KvFormat::F16, |s| s.format);
                    if let Some(prev) = fmt {
                        if prev != f {
                            return Err(format!(
                                "qwen35 vulkan vhf export: mixed KV formats in dst_specs at layer {l} ({prev:?} vs {f:?})"
                            ));
                        }
                    } else {
                        fmt = Some(f);
                    }
                }
            }
            fmt.unwrap_or(KvFormat::F16)
        } else {
            KvFormat::F16
        };
        let has_pipes = match kv_fmt {
            KvFormat::F16 => vk.has_kv_vhf_pipelines(),
            KvFormat::Q8G32 => vk.has_kv_q8_pipelines(),
        };
        if !has_pipes {
            return Ok(None);
        }
        let pos = self.pos;
        let src_cap = self.max_ctx;
        let conv_bytes = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim() * 4;
        let s_bytes = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
        let sc_conv_bytes = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size * 4);
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let state_bytes = self.model.state_total_f32 * 4;

        let align_u64 = vk.min_storage_buffer_offset_alignment.max(4);
        let stage_align = (align_u64 as usize).max(128);
        let max_range = vk.max_storage_buffer_range as u64;
        let sc_words = self.kv_sc_words;

        struct KvExportPlan {
            kv_buf_idx: usize,
            dst_cap: usize,
            dst_sliding: bool,
            live_start: usize,
            live_slots: usize,
            head_stride: usize,
            q8_bytes: usize,
            sc_off_bytes: usize,
            sc_bytes: usize,
            tensor_bytes: usize,
            k_byte_off: usize,
            v_byte_off: usize,
            kv_k_sub: (u64, u64, u32, u32),
            kv_v_sub: (u64, u64, u32, u32),
        }

        let mut kv_plans = Vec::with_capacity(self.model.num_kv_bufs);
        let mut cursor = 0usize;
        for (l, layer) in self.model.layers.iter().enumerate() {
            if let VkLayerSpec::FullAttn { kv_buf_idx, sliding_window, .. } = &layer.spec {
                let is_sw_layer = *sliding_window > 0;
                let (dst_cap, dst_sliding) = match dst_specs.and_then(|s| s[l]) {
                    Some(spec) => {
                        if spec.n_kv != n_kv || spec.head_dim != hd {
                            return Ok(None);
                        }
                        if is_sw_layer {
                            let ok = if spec.sliding { spec.cap >= sw } else { pos <= spec.cap };
                            if !ok {
                                return Ok(None);
                            }
                        } else if spec.sliding || pos > spec.cap {
                            return Ok(None);
                        }
                        (spec.cap, spec.sliding)
                    }
                    None => {
                        if is_sw_layer {
                            (sw, true)
                        } else {
                            (self.max_ctx, false)
                        }
                    }
                };
                let live_start = if dst_sliding { pos.saturating_sub(dst_cap) } else { 0 };
                let live_slots = pos - live_start;
                let head_stride = if dst_sliding { pos.min(dst_cap) } else { pos };
                let (q8_bytes, sc_off_bytes, sc_bytes, tensor_bytes) = match kv_fmt {
                    KvFormat::F16 => (0, 0, 0, n_kv * head_stride * hd * 2),
                    KvFormat::Q8G32 => (
                        n_kv * head_stride * hd,
                        kv_q8_scale_offset(n_kv, head_stride, hd),
                        n_kv * head_stride * (hd / 16),
                        kv_q8_tensor_bytes(n_kv, head_stride, hd),
                    ),
                };
                if (tensor_bytes as u64) > max_range {
                    return Ok(None);
                }
                let kb_sz = self.kv_bufs[*kv_buf_idx].size;
                let kv_k_sub = qwen35_aligned_kv_subrange(self.kv_k_q8, self.kv_k_sc, sc_words, align_u64, kb_sz);
                let kv_v_sub = qwen35_aligned_kv_subrange(self.kv_v_q8, self.kv_v_sc, sc_words, align_u64, kb_sz);
                if kv_k_sub.1 > max_range || kv_v_sub.1 > max_range {
                    return Ok(None);
                }
                cursor = qwen35_align_up(cursor, stage_align);
                let k_byte_off = cursor;
                cursor += tensor_bytes;
                cursor = qwen35_align_up(cursor, stage_align);
                let v_byte_off = cursor;
                cursor += tensor_bytes;
                kv_plans.push(KvExportPlan {
                    kv_buf_idx: *kv_buf_idx,
                    dst_cap,
                    dst_sliding,
                    live_start,
                    live_slots,
                    head_stride,
                    q8_bytes,
                    sc_off_bytes,
                    sc_bytes,
                    tensor_bytes,
                    k_byte_off,
                    v_byte_off,
                    kv_k_sub,
                    kv_v_sub,
                });
            }
        }

        // Copy recurrent state via staging on UMA (uncached WC) OR discrete GPU DEVICE_LOCAL!
        let copy_dn_via_staging = self.state_buf.as_ref().is_some_and(|sb| vk.is_uma || sb.mapped.is_null()) && state_bytes > 0;
        let dn_stage_off = if copy_dn_via_staging {
            cursor = qwen35_align_up(cursor, stage_align);
            let off = cursor;
            cursor += state_bytes;
            off
        } else {
            0
        };
        let total_staging_bytes = cursor;

        let mut gpu_ms = 0.0;
        let mut sync_ms = 0.0;

        if total_staging_bytes > 0 {
            self.ensure_handoff_staging(total_staging_bytes)?;
            let staging = self.handoff_staging.as_ref().unwrap();
            let vk = &self.model.vk;
            let t_gpu = std::time::Instant::now();
            let mut batch_open = false;
            let mut batch_bytes = 0usize;

            if pos > 0 {
                let bytes_per_pos = match kv_fmt {
                    KvFormat::F16 => 2 * n_kv * hd * 2,
                    KvFormat::Q8G32 => 2 * n_kv * (hd + hd / 16),
                };
                let max_pos_per_batch = (MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES / bytes_per_pos.max(1)).max(1);
                for pl in &kv_plans {
                    if pl.live_slots == 0 || pl.tensor_bytes == 0 {
                        continue;
                    }
                    let kb = &self.kv_bufs[pl.kv_buf_idx];
                    let mut done = 0usize;
                    while done < pl.live_slots {
                        let rem_pos = pl.live_slots - done;
                        if batch_open && batch_bytes >= MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES {
                            vk.submit_and_wait()?;
                            batch_open = false;
                            batch_bytes = 0;
                        }
                        let chunk = rem_pos.min(max_pos_per_batch).min(
                            ((MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES.saturating_sub(batch_bytes)) / bytes_per_pos.max(1)).max(1),
                        );
                        if !batch_open {
                            vk.begin_batch()?;
                            batch_open = true;
                        }
                        let (k_base, k_rng, k_q8_rel, k_sc_rel) = pl.kv_k_sub;
                        let (v_base, v_rng, v_q8_rel, v_sc_rel) = pl.kv_v_sub;
                        match kv_fmt {
                            KvFormat::F16 => {
                                vk.cmd_kv_export_vhf(
                                    kb,
                                    k_base,
                                    k_rng,
                                    &staging.buf,
                                    pl.k_byte_off as u64,
                                    pl.tensor_bytes as u64,
                                    &KvExportVhfPush {
                                        q8_off: k_q8_rel,
                                        sc_off: k_sc_rel,
                                        out_off: 0,
                                        n_kv: n_kv as u32,
                                        hd: hd as u32,
                                        src_cap: src_cap as u32,
                                        src_sliding: 0,
                                        dst_cap: pl.dst_cap as u32,
                                        dst_sliding: u32::from(pl.dst_sliding),
                                        dst_head_stride: pl.head_stride as u32,
                                        pos_start: (pl.live_start + done) as u32,
                                        pos_count: chunk as u32,
                                    },
                                )?;
                                vk.cmd_kv_export_vhf(
                                    kb,
                                    v_base,
                                    v_rng,
                                    &staging.buf,
                                    pl.v_byte_off as u64,
                                    pl.tensor_bytes as u64,
                                    &KvExportVhfPush {
                                        q8_off: v_q8_rel,
                                        sc_off: v_sc_rel,
                                        out_off: 0,
                                        n_kv: n_kv as u32,
                                        hd: hd as u32,
                                        src_cap: src_cap as u32,
                                        src_sliding: 0,
                                        dst_cap: pl.dst_cap as u32,
                                        dst_sliding: u32::from(pl.dst_sliding),
                                        dst_head_stride: pl.head_stride as u32,
                                        pos_start: (pl.live_start + done) as u32,
                                        pos_count: chunk as u32,
                                    },
                                )?;
                            }
                            KvFormat::Q8G32 => {
                                let sc_off_w = (pl.sc_off_bytes / 4) as u32;
                                vk.cmd_kv_export_q8(
                                    kb,
                                    k_base,
                                    k_rng,
                                    &staging.buf,
                                    pl.k_byte_off as u64,
                                    pl.tensor_bytes as u64,
                                    &KvExportQ8Push {
                                        q8_off: k_q8_rel,
                                        sc_off: k_sc_rel,
                                        out_q8_off: 0,
                                        out_sc_off: sc_off_w,
                                        n_kv: n_kv as u32,
                                        hd: hd as u32,
                                        src_cap: src_cap as u32,
                                        src_sliding: 0,
                                        dst_cap: pl.dst_cap as u32,
                                        dst_sliding: u32::from(pl.dst_sliding),
                                        dst_head_stride: pl.head_stride as u32,
                                        pos_start: (pl.live_start + done) as u32,
                                        pos_count: chunk as u32,
                                    },
                                )?;
                                vk.cmd_kv_export_q8(
                                    kb,
                                    v_base,
                                    v_rng,
                                    &staging.buf,
                                    pl.v_byte_off as u64,
                                    pl.tensor_bytes as u64,
                                    &KvExportQ8Push {
                                        q8_off: v_q8_rel,
                                        sc_off: v_sc_rel,
                                        out_q8_off: 0,
                                        out_sc_off: sc_off_w,
                                        n_kv: n_kv as u32,
                                        hd: hd as u32,
                                        src_cap: src_cap as u32,
                                        src_sliding: 0,
                                        dst_cap: pl.dst_cap as u32,
                                        dst_sliding: u32::from(pl.dst_sliding),
                                        dst_head_stride: pl.head_stride as u32,
                                        pos_start: (pl.live_start + done) as u32,
                                        pos_count: chunk as u32,
                                    },
                                )?;
                            }
                        }
                        batch_bytes += chunk * bytes_per_pos;
                        done += chunk;
                    }
                }
            }

            if copy_dn_via_staging {
                if !batch_open {
                    vk.begin_batch()?;
                    batch_open = true;
                }
                vk.cmd_copy(self.state_buf.as_ref().unwrap(), 0, &staging.buf, dn_stage_off, state_bytes);
            }

            if batch_open {
                vk.submit_and_wait()?;
            }
            gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

            let t_sync = std::time::Instant::now();
            vk.invalidate_host_buf(staging, 0, total_staging_bytes)?;
            sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
        }

        let staging_bytes: &[u8] = if total_staging_bytes > 0 {
            let staging = self.handoff_staging.as_ref().unwrap();
            unsafe { std::slice::from_raw_parts(staging.buf.mapped, total_staging_bytes) }
        } else {
            &[]
        };
        let dn_bytes_all: &[u8] = if state_bytes == 0 {
            &[]
        } else if copy_dn_via_staging {
            &staging_bytes[dn_stage_off..dn_stage_off + state_bytes]
        } else {
            unsafe { std::slice::from_raw_parts(self.state_buf.as_ref().unwrap().mapped, state_bytes) }
        };

        let mut layers = Vec::with_capacity(num_hidden_layers);
        let mut kv_plan_iter = kv_plans.iter();
        for layer in &self.model.layers {
            match &layer.spec {
                VkLayerSpec::FullAttn { .. } => {
                    let pl = kv_plan_iter.next().unwrap();
                    match kv_fmt {
                        KvFormat::F16 => layers.push(VhfLayerRef::Kv {
                            n_kv,
                            head_dim: hd,
                            cap: pl.dst_cap,
                            head_stride_slots: pl.head_stride,
                            live_slots: pl.live_slots,
                            sliding: pl.dst_sliding,
                            k: &staging_bytes[pl.k_byte_off..pl.k_byte_off + pl.tensor_bytes],
                            v: &staging_bytes[pl.v_byte_off..pl.v_byte_off + pl.tensor_bytes],
                        }),
                        KvFormat::Q8G32 => layers.push(VhfLayerRef::KvQ8 {
                            n_kv,
                            head_dim: hd,
                            cap: pl.dst_cap,
                            head_stride_slots: pl.head_stride,
                            live_slots: pl.live_slots,
                            sliding: pl.dst_sliding,
                            k: &staging_bytes[pl.k_byte_off..pl.k_byte_off + pl.q8_bytes],
                            v: &staging_bytes[pl.v_byte_off..pl.v_byte_off + pl.q8_bytes],
                            k_sc: &staging_bytes[pl.k_byte_off + pl.sc_off_bytes..pl.k_byte_off + pl.sc_off_bytes + pl.sc_bytes],
                            v_sc: &staging_bytes[pl.v_byte_off + pl.sc_off_bytes..pl.v_byte_off + pl.sc_off_bytes + pl.sc_bytes],
                        }),
                    }
                }
                VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. } => {
                    let c0 = (*state_conv_f32 as usize) * 4;
                    let s0 = (*state_s_f32 as usize) * 4;
                    layers.push(VhfLayerRef::Recurrent {
                        conv_bytes: &dn_bytes_all[c0..c0 + conv_bytes],
                        s_bytes: &dn_bytes_all[s0..s0 + s_bytes],
                    });
                }
                VkLayerSpec::ShortConv { state_conv_f32, .. } => {
                    let c0 = (*state_conv_f32 as usize) * 4;
                    layers.push(VhfLayerRef::Recurrent {
                        conv_bytes: &dn_bytes_all[c0..c0 + sc_conv_bytes],
                        s_bytes: &[],
                    });
                }
            }
        }

        let logits = if self.logits_valid { &self.logits[..] } else { &[] };
        let view = VhfTransferView {
            arch: "qwen35",
            pos,
            rope_delta: self.rope_delta,
            layers: &layers,
            logits,
        };
        let payload_bytes = view.live_payload_bytes();
        let Some(mut imp_phases) = consumer(&view)? else {
            return Ok(None);
        };
        imp_phases.gpu_ms += gpu_ms;
        imp_phases.sync_ms += sync_ms;
        imp_phases.used_gpu = true;
        self.last_handoff_phases = imp_phases;
        Ok(Some((imp_phases, payload_bytes)))
    }

    fn import_vhf(
        &mut self,
        view: &VhfTransferView<'_>,
    ) -> Result<Option<HandoffPhaseTimings>, String> {
        let vk = &self.model.vk;
        if !(vk.has_kv_vhf_pipelines() || vk.has_kv_q8_pipelines()) {
            return Ok(None);
        }
        let cfg = &self.model.cfg;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if hd == 0 || hd % 64 != 0 {
            return Ok(None);
        }

        // Validate completely before mutating session state or GPU buffers.
        if view.arch != "qwen35" {
            return Err(format!("qwen35 vulkan vhf import: arch mismatch {:?} != \"qwen35\"", view.arch));
        }
        if view.pos > self.max_ctx {
            return Err(format!("qwen35 vulkan vhf import: pos {} exceeds max_ctx {}", view.pos, self.max_ctx));
        }
        if (view.pos as i64) + view.rope_delta < 0 {
            return Err(format!(
                "qwen35 vulkan vhf import: pos {} + rope_delta {} is negative",
                view.pos, view.rope_delta
            ));
        }
        if view.layers.len() != cfg.num_hidden_layers {
            return Err(format!(
                "qwen35 vulkan vhf import: layers len {} != expected {}",
                view.layers.len(),
                cfg.num_hidden_layers
            ));
        }
        if !view.logits.is_empty() && view.logits.len() != cfg.vocab_size {
            return Err(format!(
                "qwen35 vulkan vhf import: logits len {} != vocab_size {}",
                view.logits.len(),
                cfg.vocab_size
            ));
        }

        let pos = view.pos;
        let dst_cap = self.max_ctx;
        let conv_bytes = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim() * 4;
        let s_bytes = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
        let sc_conv_bytes = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size * 4);
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let align_u64 = vk.min_storage_buffer_offset_alignment.max(4);
        let stage_align = (align_u64 as usize).max(128);
        let max_range = vk.max_storage_buffer_range as u64;
        let sc_words = self.kv_sc_words;

        struct KvImportPlan<'a> {
            kv_buf_idx: usize,
            src_cap: usize,
            src_sliding: bool,
            src_stride: usize,
            live_start: usize,
            live_len: usize,
            copy_slots: usize,
            q8_bytes: usize,
            sc_off_bytes: usize,
            sc_bytes: usize,
            tensor_bytes: usize,
            k_src: &'a [u8],
            v_src: &'a [u8],
            k_sc_src: &'a [u8],
            v_sc_src: &'a [u8],
            k_byte_off: usize,
            v_byte_off: usize,
            kv_k_sub: (u64, u64, u32, u32),
            kv_v_sub: (u64, u64, u32, u32),
        }
        struct DnImportPlan<'a> {
            conv_off_bytes: usize,
            s_off_bytes: usize,
            conv_src: &'a [u8],
            s_src: &'a [u8],
        }

        let mut seen_fmt: Option<KvFormat> = None;
        let mut kv_plans = Vec::with_capacity(self.model.num_kv_bufs);
        let mut dn_plans = Vec::with_capacity(cfg.num_hidden_layers);
        let mut cursor = 0usize;

        for (l, (layer, ls)) in self.model.layers.iter().zip(view.layers.iter()).enumerate() {
            match (&layer.spec, ls) {
                (
                    VkLayerSpec::FullAttn { kv_buf_idx, sliding_window, .. },
                    VhfLayerRef::Kv {
                        n_kv: sn,
                        head_dim: shd,
                        cap,
                        head_stride_slots,
                        live_slots,
                        sliding,
                        k,
                        v,
                    },
                ) => {
                    if let Some(prev) = seen_fmt {
                        if prev != KvFormat::F16 {
                            return Err(format!(
                                "qwen35 vulkan vhf import: mixed KV formats at layer {l} ({prev:?} vs F16)"
                            ));
                        }
                    } else {
                        seen_fmt = Some(KvFormat::F16);
                    }
                    if *sn != n_kv || *shd != hd {
                        return Err(format!(
                            "qwen35 vulkan vhf import: layer {l} kv shape ({sn},{shd}) != ({n_kv},{hd})"
                        ));
                    }
                    let is_sw_layer = *sliding_window > 0;
                    let (live_start, live_len, copy_slots) = if !is_sw_layer {
                        if *sliding {
                            return Err(format!(
                                "qwen35 vulkan vhf import: layer {l} full-attention must be linear"
                            ));
                        }
                        if pos > *cap || *live_slots < pos || *head_stride_slots < pos {
                            return Err(format!(
                                "qwen35 vulkan vhf import: layer {l} pos={pos} exceeds cap={cap}/live={live_slots}/stride={head_stride_slots}"
                            ));
                        }
                        (0usize, pos, pos)
                    } else if *sliding {
                        if *cap < sw {
                            return Err(format!(
                                "qwen35 vulkan vhf import: layer {l} sliding cap {cap} < sw {sw}"
                            ));
                        }
                        let ls0 = pos.saturating_sub(*cap);
                        let ll = pos - ls0;
                        let cs = pos.min(*cap);
                        if *live_slots < ll || *head_stride_slots < cs {
                            return Err(format!(
                                "qwen35 vulkan vhf import: layer {l} sliding live={live_slots}/stride={head_stride_slots} < {ll}/{cs}"
                            ));
                        }
                        (ls0, ll, cs)
                    } else {
                        if pos > *cap || *live_slots < pos || *head_stride_slots < pos {
                            return Err(format!(
                                "qwen35 vulkan vhf import: layer {l} pos={pos} exceeds linear cap={cap}/live={live_slots}/stride={head_stride_slots}"
                            ));
                        }
                        (0usize, pos, pos)
                    };
                    let min_bytes = n_kv * (*head_stride_slots) * hd * 2;
                    if k.len() < min_bytes || v.len() < min_bytes {
                        return Err(format!(
                            "qwen35 vulkan vhf import: layer {l} kv bytes ({},{}) < {min_bytes}",
                            k.len(),
                            v.len()
                        ));
                    }
                    let tensor_bytes = n_kv * copy_slots * hd * 2;
                    if (tensor_bytes as u64) > max_range {
                        return Ok(None);
                    }
                    let kb_sz = self.kv_bufs[*kv_buf_idx].size;
                    let kv_k_sub = qwen35_aligned_kv_subrange(self.kv_k_q8, self.kv_k_sc, sc_words, align_u64, kb_sz);
                    let kv_v_sub = qwen35_aligned_kv_subrange(self.kv_v_q8, self.kv_v_sc, sc_words, align_u64, kb_sz);
                    if kv_k_sub.1 > max_range || kv_v_sub.1 > max_range {
                        return Ok(None);
                    }
                    cursor = qwen35_align_up(cursor, stage_align);
                    let k_byte_off = cursor;
                    cursor += tensor_bytes;
                    cursor = qwen35_align_up(cursor, stage_align);
                    let v_byte_off = cursor;
                    cursor += tensor_bytes;
                    kv_plans.push(KvImportPlan {
                        kv_buf_idx: *kv_buf_idx,
                        src_cap: *cap,
                        src_sliding: *sliding,
                        src_stride: *head_stride_slots,
                        live_start,
                        live_len,
                        copy_slots,
                        q8_bytes: 0,
                        sc_off_bytes: 0,
                        sc_bytes: 0,
                        tensor_bytes,
                        k_src: k,
                        v_src: v,
                        k_sc_src: &[],
                        v_sc_src: &[],
                        k_byte_off,
                        v_byte_off,
                        kv_k_sub,
                        kv_v_sub,
                    });
                }
                (
                    VkLayerSpec::FullAttn { kv_buf_idx, sliding_window, .. },
                    VhfLayerRef::KvQ8 {
                        n_kv: sn,
                        head_dim: shd,
                        cap,
                        head_stride_slots,
                        live_slots,
                        sliding,
                        k,
                        v,
                        k_sc,
                        v_sc,
                    },
                ) => {
                    if let Some(prev) = seen_fmt {
                        if prev != KvFormat::Q8G32 {
                            return Err(format!(
                                "qwen35 vulkan vhf import: mixed KV formats at layer {l} ({prev:?} vs Q8G32)"
                            ));
                        }
                    } else {
                        seen_fmt = Some(KvFormat::Q8G32);
                    }
                    if *sn != n_kv || *shd != hd {
                        return Err(format!(
                            "qwen35 vulkan vhf import: layer {l} kv shape ({sn},{shd}) != ({n_kv},{hd})"
                        ));
                    }
                    let is_sw_layer = *sliding_window > 0;
                    let (live_start, live_len, copy_slots) = if !is_sw_layer {
                        if *sliding {
                            return Err(format!(
                                "qwen35 vulkan vhf import: layer {l} full-attention must be linear"
                            ));
                        }
                        if pos > *cap || *live_slots < pos || *head_stride_slots < pos {
                            return Err(format!(
                                "qwen35 vulkan vhf import: layer {l} pos={pos} exceeds cap={cap}/live={live_slots}/stride={head_stride_slots}"
                            ));
                        }
                        (0usize, pos, pos)
                    } else if *sliding {
                        if *cap < sw {
                            return Err(format!(
                                "qwen35 vulkan vhf import: layer {l} sliding cap {cap} < sw {sw}"
                            ));
                        }
                        let ls0 = pos.saturating_sub(*cap);
                        let ll = pos - ls0;
                        let cs = pos.min(*cap);
                        if *live_slots < ll || *head_stride_slots < cs {
                            return Err(format!(
                                "qwen35 vulkan vhf import: layer {l} sliding live={live_slots}/stride={head_stride_slots} < {ll}/{cs}"
                            ));
                        }
                        (ls0, ll, cs)
                    } else {
                        if pos > *cap || *live_slots < pos || *head_stride_slots < pos {
                            return Err(format!(
                                "qwen35 vulkan vhf import: layer {l} pos={pos} exceeds linear cap={cap}/live={live_slots}/stride={head_stride_slots}"
                            ));
                        }
                        (0usize, pos, pos)
                    };
                    let min_q = n_kv * (*head_stride_slots) * hd;
                    let min_sc = n_kv * (*head_stride_slots) * (hd / 16);
                    if k.len() < min_q || v.len() < min_q || k_sc.len() < min_sc || v_sc.len() < min_sc {
                        return Err(format!(
                            "qwen35 vulkan vhf import: layer {l} q8 kv bytes ({},{},{},{}) < ({min_q},{min_sc})",
                            k.len(),
                            v.len(),
                            k_sc.len(),
                            v_sc.len()
                        ));
                    }
                    let q8_bytes = n_kv * copy_slots * hd;
                    let sc_off_bytes = kv_q8_scale_offset(n_kv, copy_slots, hd);
                    let sc_bytes = n_kv * copy_slots * (hd / 16);
                    let tensor_bytes = kv_q8_tensor_bytes(n_kv, copy_slots, hd);
                    if (tensor_bytes as u64) > max_range {
                        return Ok(None);
                    }
                    let kb_sz = self.kv_bufs[*kv_buf_idx].size;
                    let kv_k_sub = qwen35_aligned_kv_subrange(self.kv_k_q8, self.kv_k_sc, sc_words, align_u64, kb_sz);
                    let kv_v_sub = qwen35_aligned_kv_subrange(self.kv_v_q8, self.kv_v_sc, sc_words, align_u64, kb_sz);
                    if kv_k_sub.1 > max_range || kv_v_sub.1 > max_range {
                        return Ok(None);
                    }
                    cursor = qwen35_align_up(cursor, stage_align);
                    let k_byte_off = cursor;
                    cursor += tensor_bytes;
                    cursor = qwen35_align_up(cursor, stage_align);
                    let v_byte_off = cursor;
                    cursor += tensor_bytes;
                    kv_plans.push(KvImportPlan {
                        kv_buf_idx: *kv_buf_idx,
                        src_cap: *cap,
                        src_sliding: *sliding,
                        src_stride: *head_stride_slots,
                        live_start,
                        live_len,
                        copy_slots,
                        q8_bytes,
                        sc_off_bytes,
                        sc_bytes,
                        tensor_bytes,
                        k_src: k,
                        v_src: v,
                        k_sc_src: k_sc,
                        v_sc_src: v_sc,
                        k_byte_off,
                        v_byte_off,
                        kv_k_sub,
                        kv_v_sub,
                    });
                }
                (
                    VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. },
                    VhfLayerRef::Recurrent { conv_bytes: cb, s_bytes: sb },
                ) => {
                    if cb.len() != conv_bytes || sb.len() != s_bytes {
                        return Err(format!(
                            "qwen35 vulkan vhf import: layer {l} DeltaNet bytes ({},{}) != ({conv_bytes},{s_bytes})",
                            cb.len(),
                            sb.len()
                        ));
                    }
                    dn_plans.push(DnImportPlan {
                        conv_off_bytes: (*state_conv_f32 as usize) * 4,
                        s_off_bytes: (*state_s_f32 as usize) * 4,
                        conv_src: cb,
                        s_src: sb,
                    });
                }
                (
                    VkLayerSpec::ShortConv { state_conv_f32, .. },
                    VhfLayerRef::Recurrent { conv_bytes: cb, s_bytes: sb },
                ) => {
                    if cb.len() != sc_conv_bytes || !sb.is_empty() {
                        return Err(format!(
                            "qwen35 vulkan vhf import: layer {l} ShortConv bytes ({},{}) != ({sc_conv_bytes},0)",
                            cb.len(),
                            sb.len()
                        ));
                    }
                    dn_plans.push(DnImportPlan {
                        conv_off_bytes: (*state_conv_f32 as usize) * 4,
                        s_off_bytes: 0,
                        conv_src: cb,
                        s_src: &[],
                    });
                }
                (VkLayerSpec::FullAttn { .. }, _) => {
                    return Err(format!("qwen35 vulkan vhf import: layer {l} expected VhfLayerRef::Kv or VhfLayerRef::KvQ8"));
                }
                (VkLayerSpec::DeltaNet { .. } | VkLayerSpec::ShortConv { .. }, _) => {
                    return Err(format!("qwen35 vulkan vhf import: layer {l} expected VhfLayerRef::Recurrent"));
                }
            }
        }

        let kv_fmt = seen_fmt.unwrap_or(KvFormat::F16);
        let has_pipes = match kv_fmt {
            KvFormat::F16 => vk.has_kv_vhf_pipelines(),
            KvFormat::Q8G32 => vk.has_kv_q8_pipelines(),
        };
        if !has_pipes {
            return Ok(None);
        }

        let total_staging_bytes = cursor;
        let mut phases = HandoffPhaseTimings { used_gpu: true, ..Default::default() };

        // 1. Stage live KV bytes + run GPU import shader (if GPU fails, recurrent/pos/logits untouched).
        if pos > 0 && total_staging_bytes > 0 {
            self.ensure_handoff_staging(total_staging_bytes)?;
            let staging = self.handoff_staging.as_ref().unwrap();
            let dst_all = unsafe { std::slice::from_raw_parts_mut(staging.buf.mapped, total_staging_bytes) };

            let t_cp = std::time::Instant::now();
            struct CopyJob<'a> {
                src: &'a [u8],
                row_b: usize,
                src_stride: usize,
                copy_slots: usize,
                dst: &'a mut [u8],
            }
            let mut copies = Vec::with_capacity(kv_plans.len() * if kv_fmt == KvFormat::Q8G32 { 4 } else { 2 });
            let mut rem = dst_all;
            let mut cur = 0usize;
            for pl in &kv_plans {
                let (_, r0) = rem.split_at_mut(pl.k_byte_off - cur);
                let (k_dst, r1) = r0.split_at_mut(pl.tensor_bytes);
                let (_, r2) = r1.split_at_mut(pl.v_byte_off - (pl.k_byte_off + pl.tensor_bytes));
                let (v_dst, r3) = r2.split_at_mut(pl.tensor_bytes);
                rem = r3;
                cur = pl.v_byte_off + pl.tensor_bytes;
                match kv_fmt {
                    KvFormat::F16 => {
                        copies.push(CopyJob {
                            src: pl.k_src,
                            row_b: hd * 2,
                            src_stride: pl.src_stride,
                            copy_slots: pl.copy_slots,
                            dst: k_dst,
                        });
                        copies.push(CopyJob {
                            src: pl.v_src,
                            row_b: hd * 2,
                            src_stride: pl.src_stride,
                            copy_slots: pl.copy_slots,
                            dst: v_dst,
                        });
                    }
                    KvFormat::Q8G32 => {
                        let (kq_dst, k_tail) = k_dst.split_at_mut(pl.sc_off_bytes);
                        let (vq_dst, v_tail) = v_dst.split_at_mut(pl.sc_off_bytes);
                        copies.push(CopyJob {
                            src: pl.k_src,
                            row_b: hd,
                            src_stride: pl.src_stride,
                            copy_slots: pl.copy_slots,
                            dst: &mut kq_dst[..pl.q8_bytes],
                        });
                        copies.push(CopyJob {
                            src: pl.k_sc_src,
                            row_b: hd / 16,
                            src_stride: pl.src_stride,
                            copy_slots: pl.copy_slots,
                            dst: &mut k_tail[..pl.sc_bytes],
                        });
                        copies.push(CopyJob {
                            src: pl.v_src,
                            row_b: hd,
                            src_stride: pl.src_stride,
                            copy_slots: pl.copy_slots,
                            dst: &mut vq_dst[..pl.q8_bytes],
                        });
                        copies.push(CopyJob {
                            src: pl.v_sc_src,
                            row_b: hd / 16,
                            src_stride: pl.src_stride,
                            copy_slots: pl.copy_slots,
                            dst: &mut v_tail[..pl.sc_bytes],
                        });
                    }
                }
            }
            let run_copy = |c: CopyJob<'_>| {
                if c.dst.is_empty() {
                    return;
                }
                let copy_head_bytes = c.copy_slots * c.row_b;
                if n_kv == 1 || c.src_stride == c.copy_slots {
                    c.dst.copy_from_slice(&c.src[..c.dst.len()]);
                } else {
                    for h in 0..n_kv {
                        let so = h * c.src_stride * c.row_b;
                        let d_o = h * copy_head_bytes;
                        c.dst[d_o..d_o + copy_head_bytes].copy_from_slice(&c.src[so..so + copy_head_bytes]);
                    }
                }
            };
            let n_threads = if total_staging_bytes >= 2 * 1024 * 1024 {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(4)
                    .min(copies.len().max(1))
            } else {
                1
            };
            if n_threads <= 1 {
                for c in copies {
                    run_copy(c);
                }
            } else {
                let queue = Mutex::new(copies);
                std::thread::scope(|s| {
                    for _ in 0..n_threads {
                        s.spawn(|| {
                            while let Some(c) = queue.lock().unwrap().pop() {
                                run_copy(c);
                            }
                        });
                    }
                });
            }
            phases.memcpy_ms += t_cp.elapsed().as_secs_f64() * 1e3;

            let vk = &self.model.vk;
            let t_sync = std::time::Instant::now();
            vk.flush_host_buf(staging, 0, total_staging_bytes)?;
            phases.sync_ms += t_sync.elapsed().as_secs_f64() * 1e3;

            let t_gpu = std::time::Instant::now();
            let bytes_per_pos = match kv_fmt {
                KvFormat::F16 => 2 * n_kv * hd * 2,
                KvFormat::Q8G32 => 2 * n_kv * (hd + hd / 16),
            };
            let max_pos_per_batch = (MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES / bytes_per_pos.max(1)).max(1);
            let mut batch_open = false;
            let mut batch_bytes = 0usize;
            for pl in &kv_plans {
                if pl.live_len == 0 || pl.tensor_bytes == 0 {
                    continue;
                }
                let kb = &self.kv_bufs[pl.kv_buf_idx];
                let mut done = 0usize;
                while done < pl.live_len {
                    let rem_pos = pl.live_len - done;
                    if batch_open && batch_bytes >= MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES {
                        vk.submit_and_wait()?;
                        batch_open = false;
                        batch_bytes = 0;
                    }
                    let chunk = rem_pos.min(max_pos_per_batch).min(
                        ((MAX_QWEN35_HANDOFF_BATCH_VHF_BYTES.saturating_sub(batch_bytes)) / bytes_per_pos.max(1)).max(1),
                    );
                    if !batch_open {
                        vk.begin_batch()?;
                        batch_open = true;
                    }
                    let (k_base, k_rng, k_q8_rel, k_sc_rel) = pl.kv_k_sub;
                    let (v_base, v_rng, v_q8_rel, v_sc_rel) = pl.kv_v_sub;
                    match kv_fmt {
                        KvFormat::F16 => {
                            vk.cmd_kv_import_vhf(
                                &staging.buf,
                                pl.k_byte_off as u64,
                                pl.tensor_bytes as u64,
                                kb,
                                k_base,
                                k_rng,
                                &KvImportVhfPush {
                                    in_off: 0,
                                    q8_off: k_q8_rel,
                                    sc_off: k_sc_rel,
                                    n_kv: n_kv as u32,
                                    hd: hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    src_head_stride: pl.copy_slots as u32,
                                    dst_cap: dst_cap as u32,
                                    dst_sliding: 0,
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                            vk.cmd_kv_import_vhf(
                                &staging.buf,
                                pl.v_byte_off as u64,
                                pl.tensor_bytes as u64,
                                kb,
                                v_base,
                                v_rng,
                                &KvImportVhfPush {
                                    in_off: 0,
                                    q8_off: v_q8_rel,
                                    sc_off: v_sc_rel,
                                    n_kv: n_kv as u32,
                                    hd: hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    src_head_stride: pl.copy_slots as u32,
                                    dst_cap: dst_cap as u32,
                                    dst_sliding: 0,
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                        }
                        KvFormat::Q8G32 => {
                            let sc_off_w = (pl.sc_off_bytes / 4) as u32;
                            vk.cmd_kv_import_q8(
                                &staging.buf,
                                pl.k_byte_off as u64,
                                pl.tensor_bytes as u64,
                                kb,
                                k_base,
                                k_rng,
                                &KvImportQ8Push {
                                    in_q8_off: 0,
                                    in_sc_off: sc_off_w,
                                    q8_off: k_q8_rel,
                                    sc_off: k_sc_rel,
                                    n_kv: n_kv as u32,
                                    hd: hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    src_head_stride: pl.copy_slots as u32,
                                    dst_cap: dst_cap as u32,
                                    dst_sliding: 0,
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                            vk.cmd_kv_import_q8(
                                &staging.buf,
                                pl.v_byte_off as u64,
                                pl.tensor_bytes as u64,
                                kb,
                                v_base,
                                v_rng,
                                &KvImportQ8Push {
                                    in_q8_off: 0,
                                    in_sc_off: sc_off_w,
                                    q8_off: v_q8_rel,
                                    sc_off: v_sc_rel,
                                    n_kv: n_kv as u32,
                                    hd: hd as u32,
                                    src_cap: pl.src_cap as u32,
                                    src_sliding: u32::from(pl.src_sliding),
                                    src_head_stride: pl.copy_slots as u32,
                                    dst_cap: dst_cap as u32,
                                    dst_sliding: 0,
                                    pos_start: (pl.live_start + done) as u32,
                                    pos_count: chunk as u32,
                                },
                            )?;
                        }
                    }
                    batch_bytes += chunk * bytes_per_pos;
                    done += chunk;
                }
            }
            if batch_open {
                vk.submit_and_wait()?;
            }
            phases.gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
        }

        // 2. Upload DeltaNet/ShortConv recurrent state into state_buf (direct memcpy on UMA, staged GPU copy on discrete DEVICE_LOCAL).
        if !dn_plans.is_empty() {
            let state_bytes = self.model.state_total_f32 * 4;
            let state_mapped_null = self.state_buf.as_ref().unwrap().mapped.is_null();
            if state_mapped_null {
                self.ensure_handoff_staging(state_bytes.max(256))?;
                let staging = self.handoff_staging.as_ref().unwrap();
                let t_dn = std::time::Instant::now();
                let dst_state = unsafe { std::slice::from_raw_parts_mut(staging.buf.mapped, state_bytes) };
                for p in &dn_plans {
                    dst_state[p.conv_off_bytes..p.conv_off_bytes + p.conv_src.len()].copy_from_slice(p.conv_src);
                    if !p.s_src.is_empty() {
                        dst_state[p.s_off_bytes..p.s_off_bytes + p.s_src.len()].copy_from_slice(p.s_src);
                    }
                }
                phases.memcpy_ms += t_dn.elapsed().as_secs_f64() * 1e3;
                let vk = &self.model.vk;
                let t_sync = std::time::Instant::now();
                vk.flush_host_buf(staging, 0, state_bytes)?;
                phases.sync_ms += t_sync.elapsed().as_secs_f64() * 1e3;
                let t_gpu = std::time::Instant::now();
                vk.begin_batch()?;
                vk.cmd_copy(&staging.buf, 0, self.state_buf.as_ref().unwrap(), 0, state_bytes);
                vk.submit_and_wait()?;
                phases.gpu_ms += t_gpu.elapsed().as_secs_f64() * 1e3;
            } else {
                let t_dn = std::time::Instant::now();
                let dst_state = unsafe {
                    std::slice::from_raw_parts_mut(self.state_buf.as_ref().unwrap().mapped, state_bytes)
                };
                for p in &dn_plans {
                    dst_state[p.conv_off_bytes..p.conv_off_bytes + p.conv_src.len()].copy_from_slice(p.conv_src);
                    if !p.s_src.is_empty() {
                        dst_state[p.s_off_bytes..p.s_off_bytes + p.s_src.len()].copy_from_slice(p.s_src);
                    }
                }
                phases.memcpy_ms += t_dn.elapsed().as_secs_f64() * 1e3;
            }
        }

        self.pos = pos;
        self.rope_delta = view.rope_delta;
        self.verify_pending_batch = 0;
        if view.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(view.logits);
            self.logits_valid = true;
        }
        self.last_handoff_phases = phases;
        Ok(Some(phases))
    }

    fn last_handoff_phases(&self) -> HandoffPhaseTimings {
        self.last_handoff_phases
    }
}

impl Drop for Qwen35VulkanSession {
    fn drop(&mut self) {
        let vk = &self.model.vk;
        if let Some(mut bs) = self.bounded_moe.take() {
            bs.destroy_buffers(vk);
        }
        let z = || VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() };
        if let Some(b1) = self.state_buf.take() {
            if b1.buffer != 0 { vk.free_buffer(b1); }
        }
        let b2 = std::mem::replace(&mut self.act_buf, z());
        let b3 = std::mem::replace(&mut self.io_buf, z());
        let b4 = std::mem::replace(&mut self.logits_dev_buf, z());
        let b5 = std::mem::replace(&mut self.argmax_val_buf, z());
        let b6 = std::mem::replace(&mut self.argmax_idx_buf, z());
        for kb in self.kv_bufs.drain(..) { vk.free_buffer(kb); }
        if b2.buffer != 0 { vk.free_buffer(b2); }
        if b3.buffer != 0 { vk.free_buffer(b3); }
        if b4.buffer != 0 { vk.free_buffer(b4); }
        if b5.buffer != 0 { vk.free_buffer(b5); }
        if b6.buffer != 0 { vk.free_buffer(b6); }
        if let Some(b) = self.moe_meta_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.verify_io_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.verify_snap_buf.take() { vk.free_buffer(b); }
        if let Some(b) = self.aux_verify_dev.take() { vk.free_buffer(b); }
        if let Some(b) = self.aux_verify_host_buf.take() { vk.free_buffer(b); }
        if let Some(p) = self.p_aux_tap.take() { vk.destroy_compute_pipeline(p); }
        if let Some(b) = join_host_staging(&mut self.pending_staging) { vk.free_host_buffer(b); }
        if let Some(b) = self.handoff_staging.take() { vk.free_host_buffer(b); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::config::{ConvMixConfig, DenseLayerKind};
    use aegon_core::format::{AegonWriter, ArchId};

    #[test]
    fn load_allows_zero_full_attention_interval_when_conv_mix_present() {
        let base_cfg = Qwen35Config {
            vocab_size: 16,
            hidden_size: 64,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 64,
            rotary_dim: 64,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            full_attention_interval: 0,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_v_heads: 0,
            ssm_num_k_heads: 0,
            ssm_inner_size: 0,
            eos_token_ids: vec![0],
            mrope_sections: [0, 0, 0],
            tie_word_embeddings: true,
            gated_attention: false,
            qk_norm: true,
            attention_scale: 1.0 / 8.0,
            moe: None,
            conv_mix: None,
        };
        let tok = AegonTokenizer {
            vocab: (0..16).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..16).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: vec![],
            byte_tokens: [0u32; 256],
            bos_id: 1,
            eos_id: 0,
            is_gpt2_byte_bpe: false,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
        };
        let tok_bytes = tok.to_bytes();

        // 1. full_attention_interval == 0 with conv_mix == None MUST be rejected by both planner and load.
        let p_none = std::env::temp_dir().join(format!("aegon_vk_q35_fai0_none_{}.aegon", std::process::id()));
        {
            let wr = AegonWriter::create(&p_none, ArchId::GqaDense, &base_cfg.to_json_bytes(), &tok_bytes).unwrap();
            wr.finish().unwrap();
        }
        let err_plan = planned_qwen35_vulkan_bytes(&WeightSource::open(&p_none).unwrap(), 64).unwrap_err();
        assert!(err_plan.contains("invalid full_attention_interval=0"), "unexpected planner err: {err_plan}");
        let err_load = Qwen35VulkanModel::load(WeightSource::open(&p_none).unwrap(), 64).err().unwrap();
        assert!(err_load.contains("invalid full_attention_interval=0"), "unexpected load err: {err_load}");
        let _ = std::fs::remove_file(&p_none);

        // 2. full_attention_interval == 0 with conv_mix == Some(...) MUST pass the interval check
        //    (and fail later only on missing layer weights, matching planned_qwen35_vulkan_bytes).
        let mut cfg_cm = base_cfg;
        cfg_cm.conv_mix = Some(ConvMixConfig {
            layer_kinds: vec![DenseLayerKind::ShortConv, DenseLayerKind::FullAttn],
            conv_kernel: 3,
            sandwich_norm: false,
            head_gate: false,
            sliding_window: 0,
            sliding_rope_theta: 0.0,
        });
        let p_cm = std::env::temp_dir().join(format!("aegon_vk_q35_fai0_cm_{}.aegon", std::process::id()));
        {
            let wr = AegonWriter::create(&p_cm, ArchId::GqaDense, &cfg_cm.to_json_bytes(), &tok_bytes).unwrap();
            wr.finish().unwrap();
        }
        let err_plan_cm = planned_qwen35_vulkan_bytes(&WeightSource::open(&p_cm).unwrap(), 64).err();
        if let Some(e) = &err_plan_cm {
            assert!(!e.contains("invalid full_attention_interval=0"), "planner rejected conv_mix fai=0: {e}");
        }
        let err_load_cm = Qwen35VulkanModel::load(WeightSource::open(&p_cm).unwrap(), 64).err().unwrap();
        assert!(
            !err_load_cm.contains("invalid full_attention_interval=0"),
            "load must allow full_attention_interval=0 when conv_mix is Some, got: {err_load_cm}"
        );
        let _ = std::fs::remove_file(&p_cm);
    }
}
