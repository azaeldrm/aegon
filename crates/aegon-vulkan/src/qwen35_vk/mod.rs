use std::ptr;
use std::sync::{Arc, Mutex};

use aegon_core::config::{DenseLayerKind, Qwen35Config};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenDeviceView, AuxHiddenDtype, AuxHiddenSink};
use aegon_core::format::{DATA_ALIGN, DType, ExpertDType, align_up};
use aegon_core::moe_cache::read_system_memory_effective;
use aegon_core::handoff::{
    HandoffState, KvLayerF16, KvStateHandoff, LayerState, RecurrentLayerState,
    f16_head_major_to_q8g32, q8g32_to_f16_head_major,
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
    Qwen35MoeMode, Qwen35VkMoeBudgetPlan, VkAegonResidentLayer, VkFitqResidentLayer,
    dispatch_aegon_resident_decode, dispatch_aegon_resident_prefill, dispatch_fitq_decode_entries,
    dispatch_fitq_prefill_groups, dispatch_fitq_weighted_reduce, pack_decode_buckets,
    plan_qwen35_vk_moe_budget_live, record_bounded_decode_buckets, record_bounded_prefill_groups,
    resolve_bounded_wave_and_run, upload_aegon_resident_layer, upload_fitq_resident_layer,
    upload_lut_words, validate_aegon_dtype_dims, validate_aegon_layer_had,
    validate_fitq_expert_header, weights_has_aegon_moe, weights_has_fitq_moe,
};
use crate::vk::{
    MatKind, MatSlice, MixedLmHeadChunk, VK_CONTEXT_SCRATCH_BYTES, VkBuf, VkContext, VkHostBuf,
    VkPipelineObj, build_lm_head_chunks_auto, push_matrix_auto_allow_fitq,
    vk_device_shares_system_ram,
};
use crate::vk_expert_cache::{ExpertFormatLayout, ExpertNames};

pub(super) const PREFILL_BATCH: usize = 128;
pub(super) const SPV_AUX_TAP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_aux_tap.spv"));

mod budget;
mod forward;
mod handoff;
mod model;
mod prefill;
mod session;

use budget::*;
use model::*;
pub use budget::{plan_qwen35_vulkan_budget, planned_qwen35_vulkan_bytes};
pub use model::Qwen35VulkanModel;
pub use session::{LayerBufferSlice, Qwen35VulkanSession, StateElemKind};
use session::{Qwen35OutMode, VMAX_DENSE, session_vmax};

#[cfg(test)]
mod tests;
