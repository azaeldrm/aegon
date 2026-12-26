use std::sync::Arc;

use aegon_core::config::{DenseLayerKind, MoeFfnConfig, Qwen35Config};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenSink};
use aegon_core::gguf::GgmlType;
use aegon_core::handoff::{
    HandoffState, KvLayerF16, KvStateHandoff, LayerState as HandoffLayerState, RecurrentLayerState,
    f32_to_f16_fast,
};
use aegon_core::mtp::KvCacheView;
use aegon_core::quant::{f16_to_f32, fwht_inplace, quantize_act_q8_g32};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillRow, PrefillSpan, RopePos, flatten_spans, mrope_axis, spans_len};
use aegon_core::weights::{TensorView, WeightSource};

use crate::kernels::{dot_view_row, f32_gemv, gemm_view_pool, gemv_view_pool, rmsnorm};
use crate::pool::CpuPool;

#[inline]
pub(super) fn prep_act_rot(
    src: &[f32],
    had_log2: u32,
    rot_buf: &mut [f32],
    act_q: &mut [i8],
    act_sc: &mut [f32],
    act_sum: &mut [i32],
) {
    let n = src.len();
    if had_log2 > 0 {
        let r = &mut rot_buf[..n];
        r.copy_from_slice(src);
        fwht_inplace(r, had_log2);
        quantize_act_q8_g32(r, &mut act_q[..n], &mut act_sc[..n / 32], &mut act_sum[..n / 32]);
    } else {
        quantize_act_q8_g32(src, &mut act_q[..n], &mut act_sc[..n / 32], &mut act_sum[..n / 32]);
    }
}

#[inline]
pub(super) fn prep_act_rot_batch(
    src: &[f32],
    b: usize,
    n: usize,
    had_log2: u32,
    rot_buf: &mut [f32],
    act_q: &mut [i8],
    act_sc: &mut [f32],
    act_sum: &mut [i32],
) {
    let ng = n / 32;
    for t in 0..b {
        let s = &src[t * n..(t + 1) * n];
        if had_log2 > 0 {
            let r = &mut rot_buf[t * n..(t + 1) * n];
            r.copy_from_slice(s);
            fwht_inplace(r, had_log2);
            quantize_act_q8_g32(
                r,
                &mut act_q[t * n..(t + 1) * n],
                &mut act_sc[t * ng..(t + 1) * ng],
                &mut act_sum[t * ng..(t + 1) * ng],
            );
        } else {
            quantize_act_q8_g32(
                s,
                &mut act_q[t * n..(t + 1) * n],
                &mut act_sc[t * ng..(t + 1) * ng],
                &mut act_sum[t * ng..(t + 1) * ng],
            );
        }
    }
}

#[inline]
pub(super) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
pub(super) fn apply_partial_rope(vec: &mut [f32], rotary_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = rotary_dim / 2;
    for i in 0..half {
        let x0 = vec[i];
        let x1 = vec[i + half];
        let c = cos[i];
        let s = sin[i];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

mod handoff;
mod model;
mod session;
mod single;
mod state;
mod verify;

pub use model::{Qwen35CpuModel, route_moe_sigmoid_topk};
pub use session::Qwen35CpuSession;
use model::*;
use state::*;

#[cfg(test)]
mod tests;
