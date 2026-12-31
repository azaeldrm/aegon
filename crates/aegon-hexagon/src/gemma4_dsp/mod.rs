use std::ffi::c_void;
use std::sync::Arc;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::handoff::{
    HandoffState, KvFormat, KvLayerF16, KvStateHandoff, LayerState, kv_q8_scale_offset,
};
use aegon_core::quant::{
    f16_to_f32, q3_g32_hi1_offset, q3_g32_scales_offset, q4_g32_scales_offset, quantize_act_q8_g32,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillInput, PrefillRow, PrefillSpan, flatten_spans, spans_len};
use aegon_core::weights::WeightSource;
use aegon_cpu::kernels::gemv_view_pool;
use crate::{grow_zeroed, rmsnorm_exact as rmsnorm};
use aegon_cpu::pool::CpuPool;

use crate::fastrpc::{DspResourceLease, FastRpc, RemoteArg, RemoteBuf, hmx_init_ok};
use crate::{
    HEXAGON_DENSE_MAPPED_RPCMEM_BYTES, MAT_DTYPE_Q3_G32, MAT_DTYPE_Q4_G32, alloc_dsp_mat,
    binary_search_max_ctx, compute_dsp_dynamic_va_reserve_generic, copy_dsp_mat_striped,
    dequantize_hex_q8_buf_to_f16, dequantize_q8g32_row_to_f32, dsp_va_reserve_env_override_mb,
    hex_kv_format_from_env, hex_kv_format_to_dsp_u32, hex_kv_tensor_bytes, hex_speculative_enabled,
    hvx_stripe_enabled, mat_dtype_at, mat_is_striped, max_ctx_ceiling, merge_group_had,
    pack_had_log2, pack_mat_dtype, pack_mat_striped, quantize_f16_to_hex_q8_buf, should_stripe_mat,
};

const MAX_SLAB_LAYERS: usize = 16;
const LAYERS_PER_SLAB: usize = 7;


mod state;
mod model;
mod session;

pub use state::*;
use state::{gemma4_mtp_kv_raw_row_bytes, validate_mtp_kv_range};
pub use model::*;
use model::SlabDesc;
pub use session::*;

#[inline]
pub(crate) fn softcap_logit(v: f32, cap: f32, inv_cap: f32) -> f32 {
    let x = v * inv_cap;
    let th = if x >= 4.97 {
        1.0
    } else if x <= -4.97 {
        -1.0
    } else {
        let x2 = x * x;
        x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))
            / (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)))
    };
    cap * th
}

#[inline]
pub(crate) fn argmax_raw(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

pub(crate) fn argmax_softcap_exact(logits: &[f32], cap: f32) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if cap <= 0.0 {
        return argmax_raw(logits);
    }
    let inv_cap = 1.0 / cap;
    let mut best_i = 0usize;
    let mut best_raw = f32::NEG_INFINITY;
    let mut second_strict = f32::NEG_INFINITY;
    let mut has_non_finite = false;

    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            has_non_finite = true;
            continue;
        }
        if v > best_raw {
            second_strict = best_raw;
            best_raw = v;
            best_i = i;
        } else if v < best_raw && v > second_strict {
            second_strict = v;
        }
    }

    if !has_non_finite && best_raw > f32::NEG_INFINITY {
        if second_strict == f32::NEG_INFINITY {
            return best_i as u32;
        }
        let sc_best = softcap_logit(best_raw, cap, inv_cap);
        let sc_second = softcap_logit(second_strict, cap, inv_cap);
        if sc_second + 1e-5 * cap < sc_best {
            return best_i as u32;
        }
    }

    let mut exact_i = 0usize;
    let mut exact_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        let sv = softcap_logit(v, cap, inv_cap);
        if sv > exact_v {
            exact_v = sv;
            exact_i = i;
        }
    }
    exact_i as u32
}


#[cfg(test)]
mod tests;
