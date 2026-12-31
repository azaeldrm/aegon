use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use aegon_core::config::{DenseLayerKind, MoeFfnConfig, Qwen35Config};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenDeviceView, AuxHiddenDtype, AuxHiddenSink};
use aegon_core::format::{DATA_ALIGN, DType, align_up};
use aegon_core::handoff::{
    HandoffState, KvFormat, KvLayerF16, KvStateHandoff, LayerState, RecurrentLayerState,
    kv_q8_scale_offset,
};
use aegon_core::quant::{
    q3_g32_hi1_offset, q3_g32_scales_offset, q4_g32_scales_offset, quantize_act_q8_g32,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillRow, PrefillSpan, RopePos, flatten_spans, mrope_axis, spans_len};
use aegon_core::weights::WeightSource;
use aegon_cpu::kernels::gemv_view_pool;
use crate::{grow_zeroed, rmsnorm_exact as rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::fastrpc::{DspResourceLease, FastRpc, RemoteArg, RemoteBuf, hmx_init_ok};
use crate::qwen35_moe_aegon::{
    Qwen35BudgetEnv, Qwen35HexagonBudgetReport, budget_report_from_plan,
    build_qwen35_aegon_expert_cache, build_qwen35_moe_step_desc, build_qwen35_prefill_moe_desc,
    compute_q35_moe_max_prefill_batch_for_cache, inspect_qwen35_moe_layer_experts,
    plan_qwen35_moe_cache_with, plan_qwen35_moe_cache_with_window,
};
use crate::qwen4_moe_dsp::{
    ExpertNames, HexagonExpertCache, MAX_BATCH_LOOKAHEAD_EXPERTS, MoeExpertStore,
    Q4_LAYER_FLAG_KV_FP16, Q4_LAYER_FLAG_KV_Q8, Q4_LAYER_FLAG_NO_QK_NORM,
    Q4_LAYER_FLAG_NO_SHEXP_GATE, Q4_LAYER_FLAG_ROUTER_SIGMOID_BIAS, Q4_LAYER_FLAG_SHORTCONV,
    Q4_LAYER_FLAG_STD_RESIDUAL, Q4_LAYER_FLAG_UNGATED_ATTN, Q4_PREFILL_MAX_B,
    Q4_PREFILL_MISS_CHUNK, Qwen4ExpGroup, Qwen4LayerDesc, Qwen4MoeStepDesc, Qwen4PrefillDesc,
    Qwen4RouteOut, StepExpertItem, expert_dtype_label, open_step_link_raw, run_miss_jobs_dio,
    run_miss_jobs_in_scope_dio, run_miss_jobs_opt_dio, run_miss_jobs_opt_in_scope_dio,
    sync_miss_ptrs_fastrpc_per_slot,
};
use crate::step_link::{METHOD_STEP_LINK_SERVE, StepLink, StepLinkMem, cache_write_back};
use crate::{
    MAT_DTYPE_FITQ, MAT_DTYPE_Q3_G32, MAT_DTYPE_Q4_G32, MOE_MIN_EXPERT_CACHE_BYTES, alloc_dsp_mat,
    binary_search_max_ctx, compute_dsp_dynamic_va_reserve_generic, copy_dsp_mat_striped,
    dequantize_hex_q8_buf_to_f16, dequantize_q8g32_row_to_f16, dsp_va_reserve_env_override_mb,
    hex_kv_format_from_env, hex_kv_snapshot_slot_bytes, hex_kv_tensor_bytes,
    hex_speculative_enabled, hvx_stripe_enabled, mat_dtype_at, mat_is_striped, max_ctx_ceiling,
    merge_group_had, pack_had_log2, pack_mat_dtype, pack_mat_striped, quantize_f16_to_hex_q8_buf,
    should_stripe_mat,
};


mod config;
mod state;
mod model;
mod budget;
mod moe_session;
mod session;
mod verify;
mod prefill;
mod step;

pub use config::*;
pub use state::*;
pub use model::*;
pub use budget::*;
pub use session::*;
use config::{AEGON_AUX_TAP_MAX_LAYERS, LAYERS_PER_SLAB, MAX_SLAB_LAYERS, MAX_VERIFY_BATCH};
use model::{MAX_RESTORE_ENTRIES, Qwen35MoeModelData, Qwen35RestoreDesc, Qwen35SlabDesc, fill_qwen35_aux_batch};
use moe_session::{Qwen35MoeSessionState};
use session::Qwen35VerifyProf;

#[cfg(test)]
mod tests;
