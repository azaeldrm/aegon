//! Qwen3.5 (2B / 4B) exact CPU inference engine (3:1 Gated DeltaNet + Full GQA).
//! Serves as both the bit-exact verification oracle for Hexagon/Vulkan and a fast ARM64 `dotprod` backend.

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
fn prep_act_rot(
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
fn prep_act_rot_batch(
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
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Apply standard half-split RoPE to the first `rotary_dim` dimensions of `vec` (rest are NoPE).
#[inline]
fn apply_partial_rope(vec: &mut [f32], rotary_dim: usize, cos: &[f32], sin: &[f32]) {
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

enum LayerSpec {
    DeltaNet {
        attn_qkv: String,
        attn_gate: String,
        in_had: u32,
        ssm_alpha: Vec<f32>, // [n_v_heads * hidden_size], always F32, never rotated
        ssm_beta: Vec<f32>,  // [n_v_heads * hidden_size], always F32, never rotated
        ssm_out: String,
        out_had: u32,
        ssm_conv1d: Vec<f32>, // [qkv_dim * kernel]
        ssm_a: Vec<f32>,      // [n_v_heads], already negative (-exp(A_log)) in GGUF
        ssm_dt_bias: Vec<f32>, // [n_v_heads]
        ssm_norm: Vec<f32>,   // [v_head_dim]
    },
    FullAttn {
        attn_q: String, // outputs [cfg.attn_q_rows()]: per-head [q, gate] if gated_attention, else [q]
        attn_k: String,
        attn_v: String,
        in_had: u32,
        attn_o: String,
        out_had: u32,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        /// 0 for full causal attention; > 0 for sliding-window attention (current token included).
        sliding_window: usize,
        /// Per-head scalar output gate `[num_attention_heads * hidden_size]` F32 (LFM3).
        head_gate: Option<Vec<f32>>,
    },
    ShortConv {
        in_proj: String,
        in_had: u32,
        out_proj: String,
        out_had: u32,
        /// Depthwise causal conv weights `[hidden_size * kernel]`, row-major `[d * k + j]`, `j = 0` oldest.
        conv_w: Vec<f32>,
        kernel: usize,
    },
}

/// Route a single token's normalized hidden state `x` (`[hs]`) via sigmoid logits + additive
/// choice bias (`bias` affects ONLY expert selection; exact ties go to the lower expert index)
/// and return the `top_k` `(expert_idx, weight)` pairs in deterministic choice order.
pub fn route_moe_sigmoid_topk(
    router_w: &[f32],
    router_bias: &[f32],
    moe: &MoeFfnConfig,
    x: &[f32],
    router_logits: &mut [f32],
    selected_out: &mut Vec<(usize, f32)>,
) {
    let n_exp = moe.num_experts;
    let hs = x.len();
    f32_gemv(router_w, n_exp, hs, x, &mut router_logits[..n_exp]);

    let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        let s = sigmoid(router_logits[e]);
        let choice = s + router_bias[e];
        scored.push((e, choice, s));
    }
    scored.sort_by(|a, b| {
        if a.1 == b.1 {
            a.0.cmp(&b.0)
        } else if a.1 > b.1 {
            std::cmp::Ordering::Less
        } else if a.1 < b.1 {
            std::cmp::Ordering::Greater
        } else {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        }
    });

    let top_k = moe.top_k;
    let mut sum_s = 0.0f32;
    for &(_, _, s) in &scored[..top_k] {
        sum_s += s;
    }
    let denom = sum_s + moe.norm_eps;
    selected_out.clear();
    for &(e, _, s) in &scored[..top_k] {
        selected_out.push((e, (s / denom) * moe.routed_scaling));
    }
}

/// Execute `selected` routed SwiGLU experts in parallel over `pool` for any `.aegon` / BF16 3D
/// expert tensor format, then accumulate weighted outputs into `out_sum[..hs]` in deterministic
/// `selected` order.
#[allow(clippy::too_many_arguments)]
fn run_moe_experts_view_parallel(
    pool: &CpuPool,
    weights: &WeightSource,
    gate_name: &str,
    up_name: &str,
    down_name: &str,
    down_had: u32,
    selected: &[(usize, f32)],
    x_f32: &[f32],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    inter: usize,
    hs: usize,
    expert_outs: &mut [f32],
    out_sum: &mut [f32],
) -> Result<(), String> {
    let top_k = selected.len();
    let mut gate_views = Vec::with_capacity(top_k);
    let mut up_views = Vec::with_capacity(top_k);
    let mut down_views = Vec::with_capacity(top_k);
    for &(eid, _) in selected {
        gate_views.push(weights.expert_matrix(gate_name, eid)?);
        up_views.push(weights.expert_matrix(up_name, eid)?);
        down_views.push(weights.expert_matrix(down_name, eid)?);
    }

    struct MoeViewJob<'a> {
        gate_views: &'a [TensorView<'a>],
        up_views: &'a [TensorView<'a>],
        down_views: &'a [TensorView<'a>],
        down_had: u32,
        x_f32: &'a [f32],
        xq: &'a [i8],
        xsc: &'a [f32],
        xsum: &'a [i32],
        inter: usize,
        hs: usize,
        outs_ptr: usize,
        top_k: usize,
    }

    fn moe_view_worker(tid: usize, n_threads: usize, ctx_ptr: usize) {
        let c = unsafe { &*(ctx_ptr as *const MoeViewJob) };
        let inter = c.inter;
        let hs = c.hs;
        let mut gate_buf = vec![0.0f32; inter];
        let mut act_q = vec![0i8; inter];
        let mut act_sc = vec![0.0f32; inter / 32];
        let mut act_sum = vec![0i32; inter / 32];

        let mut k = tid;
        while k < c.top_k {
            let gv = c.gate_views[k];
            let uv = c.up_views[k];
            let dv = c.down_views[k];
            for r in 0..inter {
                let g = dot_view_row(gv, r, c.x_f32, c.xq, c.xsc, c.xsum);
                let u = dot_view_row(uv, r, c.x_f32, c.xq, c.xsc, c.xsum);
                gate_buf[r] = silu(g) * u;
            }
            if c.down_had > 0 {
                fwht_inplace(&mut gate_buf, c.down_had);
            }
            let needs_q8 = !matches!(
                dv,
                TensorView::Gguf {
                    ggml_type: GgmlType::BF16 | GgmlType::F32 | GgmlType::F16,
                    ..
                }
            );
            if needs_q8 {
                quantize_act_q8_g32(&gate_buf, &mut act_q, &mut act_sc, &mut act_sum);
            }
            let out_slice = unsafe {
                core::slice::from_raw_parts_mut((c.outs_ptr as *mut f32).add(k * hs), hs)
            };
            for r in 0..hs {
                out_slice[r] = dot_view_row(dv, r, &gate_buf, &act_q, &act_sc, &act_sum);
            }
            k += n_threads;
        }
    }

    let job = MoeViewJob {
        gate_views: &gate_views,
        up_views: &up_views,
        down_views: &down_views,
        down_had,
        x_f32,
        xq,
        xsc,
        xsum,
        inter,
        hs,
        outs_ptr: expert_outs.as_mut_ptr() as usize,
        top_k,
    };
    if pool.num_threads() <= 1 || top_k <= 1 {
        moe_view_worker(0, 1, (&job as *const MoeViewJob) as usize);
    } else {
        pool.dispatch(&job, moe_view_worker);
    }

    for (k, &(_, weight)) in selected.iter().enumerate() {
        let eo = &expert_outs[k * hs..(k + 1) * hs];
        for i in 0..hs {
            out_sum[i] += weight * eo[i];
        }
    }
    Ok(())
}

struct SharedExpertSpec {
    gate: String,
    up: String,
    gate_up_had: u32,
    down: String,
    down_had: u32,
}

enum MoeExpertsSpec {
    ThreeD {
        gate_exps: String,
        up_exps: String,
        down_exps: String,
        down_had: u32,
    },
    AegonPacked,
}

enum FfnSpec {
    Dense {
        ffn_gate: String,
        ffn_up: String,
        gate_up_had: u32,
        ffn_down: String,
        down_had: u32,
    },
    Moe {
        router_w: Vec<f32>,
        router_bias: Vec<f32>,
        exps_gate_up_had: u32,
        experts: MoeExpertsSpec,
        shared: Option<SharedExpertSpec>,
    },
}

struct Qwen35Layer {
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    post_op_norm: Option<Vec<f32>>,
    post_ffn_norm: Option<Vec<f32>>,
    spec: LayerSpec,
    ffn: FfnSpec,
}

pub struct Qwen35CpuModel {
    pub weights: WeightSource,
    pub cfg: Qwen35Config,
    pub tokenizer: AegonTokenizer,
    final_norm: Vec<f32>,
    lm_head_name: String,
    layers: Vec<Qwen35Layer>,
    inv_freq: Vec<f32>,
    sliding_inv_freq: Vec<f32>,
}

impl Qwen35CpuModel {
    pub fn load(weights: WeightSource) -> Result<Self, String> {
        let cfg = weights.load_qwen35_runtime_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let final_norm = weights.read_f32_vec("output_norm.weight")?;
        let lm_head_name = if cfg.tie_word_embeddings {
            "token_embd.weight".to_string()
        } else {
            "output.weight".to_string()
        };

        let sandwich_norm = cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm);
        let head_gate_enabled = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            let attn_norm = weights.read_f32_vec(&format!("{p}.attn_norm.weight"))?;
            let post_attn_norm = weights.read_f32_vec(&format!("{p}.post_attention_norm.weight"))?;
            let post_op_norm = if sandwich_norm {
                Some(weights.read_f32_vec(&format!("{p}.post_op_norm.weight"))?)
            } else {
                None
            };
            let post_ffn_norm = if sandwich_norm {
                Some(weights.read_f32_vec(&format!("{p}.post_ffn_norm.weight"))?)
            } else {
                None
            };
            let spec = match cfg.layer_kind(l) {
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    let attn_q = format!("{p}.attn_q.weight");
                    let attn_k = format!("{p}.attn_k.weight");
                    let attn_v = format!("{p}.attn_v.weight");
                    let attn_o = format!("{p}.attn_output.weight");
                    let in_had = weights.hadamard_log2(&attn_q);
                    if weights.hadamard_log2(&attn_k) != in_had || weights.hadamard_log2(&attn_v) != in_had {
                        return Err(format!("mismatched had_log2 among {attn_q}/{attn_k}/{attn_v}"));
                    }
                    let out_had = weights.hadamard_log2(&attn_o);
                    let q_norm = if cfg.qk_norm {
                        Some(weights.read_f32_vec(&format!("{p}.attn_q_norm.weight"))?)
                    } else {
                        None
                    };
                    let k_norm = if cfg.qk_norm {
                        Some(weights.read_f32_vec(&format!("{p}.attn_k_norm.weight"))?)
                    } else {
                        None
                    };
                    let sliding_window = if cfg.layer_kind(l) == DenseLayerKind::SlidingAttn {
                        cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window)
                    } else {
                        0
                    };
                    let head_gate = if head_gate_enabled {
                        let gname = format!("{p}.attn_head_gate.weight");
                        let g = weights.read_f32_vec(&gname)?;
                        if g.len() != cfg.num_attention_heads * cfg.hidden_size {
                            return Err(format!(
                                "{gname}: len {} != num_heads({}) * hidden_size({})",
                                g.len(),
                                cfg.num_attention_heads,
                                cfg.hidden_size
                            ));
                        }
                        Some(g)
                    } else {
                        None
                    };
                    LayerSpec::FullAttn {
                        attn_q,
                        attn_k,
                        attn_v,
                        in_had,
                        attn_o,
                        out_had,
                        q_norm,
                        k_norm,
                        sliding_window,
                        head_gate,
                    }
                }
                DenseLayerKind::ShortConv => {
                    let kernel = cfg
                        .conv_mix
                        .as_ref()
                        .map(|m| m.conv_kernel)
                        .ok_or_else(|| format!("layer {l} ShortConv missing conv_mix"))?;
                    let in_proj = format!("{p}.shortconv.in_proj.weight");
                    let out_proj = format!("{p}.shortconv.out_proj.weight");
                    let in_had = weights.hadamard_log2(&in_proj);
                    let out_had = weights.hadamard_log2(&out_proj);
                    let conv_name = format!("{p}.shortconv.conv.weight");
                    let conv_w = weights.read_f32_vec(&conv_name)?;
                    if conv_w.len() != cfg.hidden_size * kernel {
                        return Err(format!(
                            "{conv_name}: len {} != hidden_size({}) * kernel({kernel})",
                            conv_w.len(),
                            cfg.hidden_size
                        ));
                    }
                    LayerSpec::ShortConv {
                        in_proj,
                        in_had,
                        out_proj,
                        out_had,
                        conv_w,
                        kernel,
                    }
                }
                DenseLayerKind::DeltaNet => {
                    let attn_qkv = format!("{p}.attn_qkv.weight");
                    let attn_gate = format!("{p}.attn_gate.weight");
                    let ssm_out = format!("{p}.ssm_out.weight");
                    let in_had = weights.hadamard_log2(&attn_qkv);
                    if weights.hadamard_log2(&attn_gate) != in_had {
                        return Err(format!("mismatched had_log2 between {attn_qkv} and {attn_gate}"));
                    }
                    let out_had = weights.hadamard_log2(&ssm_out);
                    LayerSpec::DeltaNet {
                        attn_qkv,
                        attn_gate,
                        in_had,
                        ssm_alpha: weights.read_f32_vec(&format!("{p}.ssm_alpha.weight"))?,
                        ssm_beta: weights.read_f32_vec(&format!("{p}.ssm_beta.weight"))?,
                        ssm_out,
                        out_had,
                        ssm_conv1d: weights.read_f32_vec(&format!("{p}.ssm_conv1d.weight"))?,
                        ssm_a: weights.read_f32_vec(&format!("{p}.ssm_a"))?,
                        ssm_dt_bias: weights.read_f32_vec(&format!("{p}.ssm_dt.bias"))?,
                        ssm_norm: weights.read_f32_vec(&format!("{p}.ssm_norm.weight"))?,
                    }
                }
            };
            let ffn = if let Some(moe) = cfg.moe.as_ref().filter(|_| cfg.is_moe_layer(l)) {
                let router_name = format!("{p}.ffn_gate_inp.weight");
                let router_w = weights.read_f32_vec(&router_name)?;
                if router_w.len() != moe.num_experts * cfg.hidden_size {
                    return Err(format!(
                        "{router_name}: len {} != num_experts({}) * hidden_size({})",
                        router_w.len(),
                        moe.num_experts,
                        cfg.hidden_size
                    ));
                }
                let bias_name = format!("{p}.exp_probs_b.bias");
                let router_bias = if weights.has_tensor(&bias_name) {
                    let b = weights.read_f32_vec(&bias_name)?;
                    if b.len() != moe.num_experts {
                        return Err(format!(
                            "{bias_name}: len {} != num_experts({})",
                            b.len(),
                            moe.num_experts
                        ));
                    }
                    b
                } else {
                    vec![0.0f32; moe.num_experts]
                };
                let (exps_gate_up_had, experts) = if weights.has_aegon_experts(l) {
                    let dtypes = weights.layer_expert_dtypes(l)?;
                    if dtypes.len() != moe.num_experts {
                        return Err(format!(
                            "layer {l}: .aegon expert count {} != config num_experts {}",
                            dtypes.len(),
                            moe.num_experts
                        ));
                    }
                    for (eid, &dt) in dtypes.iter().enumerate() {
                        let (_, _, payload_len, _) = weights.expert_location(l, eid)?;
                        let expected = dt.record_bytes(cfg.hidden_size, moe.expert_intermediate);
                        if payload_len != expected {
                            return Err(format!(
                                "layer {l} expert {eid} ({dt:?}): payload_len {payload_len} != expected {expected}"
                            ));
                        }
                    }
                    (weights.layer_expert_had_log2(l), MoeExpertsSpec::AegonPacked)
                } else {
                    let gate_exps = format!("{p}.ffn_gate_exps.weight");
                    let up_exps = format!("{p}.ffn_up_exps.weight");
                    let down_exps = format!("{p}.ffn_down_exps.weight");
                    let check_exp =
                        |name: &str, exp_rows: usize, exp_cols: usize| -> Result<(), String> {
                            let v = weights.expert_matrix(name, 0)?;
                            let (r, c) = match v {
                                TensorView::AegonQ4Soa { rows, cols, .. }
                                | TensorView::AegonQ4RowPacked { rows, cols, .. }
                                | TensorView::AegonQ3Soa { rows, cols, .. }
                                | TensorView::AegonQ2G32Soa { rows, cols, .. }
                                | TensorView::AegonQ2G64Soa { rows, cols, .. }
                                | TensorView::Gguf { rows, cols, .. } => (rows, cols),
                            };
                            if r != exp_rows || c != exp_cols {
                                return Err(format!(
                                    "{name}: expert shape [{r}, {c}] != [{exp_rows}, {exp_cols}]"
                                ));
                            }
                            Ok(())
                        };
                    check_exp(&gate_exps, moe.expert_intermediate, cfg.hidden_size)?;
                    check_exp(&up_exps, moe.expert_intermediate, cfg.hidden_size)?;
                    check_exp(&down_exps, cfg.hidden_size, moe.expert_intermediate)?;
                    let exps_gate_up_had = weights.hadamard_log2(&gate_exps);
                    if weights.hadamard_log2(&up_exps) != exps_gate_up_had {
                        return Err(format!(
                            "mismatched had_log2 between {gate_exps} and {up_exps}"
                        ));
                    }
                    let exps_down_had = weights.hadamard_log2(&down_exps);
                    (
                        exps_gate_up_had,
                        MoeExpertsSpec::ThreeD {
                            gate_exps,
                            up_exps,
                            down_exps,
                            down_had: exps_down_had,
                        },
                    )
                };
                let shared = if moe.shared_intermediate > 0 {
                    let gate = format!("{p}.ffn_gate_shexp.weight");
                    let up = format!("{p}.ffn_up_shexp.weight");
                    let down = format!("{p}.ffn_down_shexp.weight");
                    let gate_up_had = weights.hadamard_log2(&gate);
                    if weights.hadamard_log2(&up) != gate_up_had {
                        return Err(format!("mismatched had_log2 between {gate} and {up}"));
                    }
                    let down_had = weights.hadamard_log2(&down);
                    Some(SharedExpertSpec {
                        gate,
                        up,
                        gate_up_had,
                        down,
                        down_had,
                    })
                } else {
                    None
                };
                FfnSpec::Moe {
                    router_w,
                    router_bias,
                    exps_gate_up_had,
                    experts,
                    shared,
                }
            } else {
                let ffn_gate = format!("{p}.ffn_gate.weight");
                let ffn_up = format!("{p}.ffn_up.weight");
                let ffn_down = format!("{p}.ffn_down.weight");
                let gate_up_had = weights.hadamard_log2(&ffn_gate);
                if weights.hadamard_log2(&ffn_up) != gate_up_had {
                    return Err(format!("mismatched had_log2 between {ffn_gate} and {ffn_up}"));
                }
                let down_had = weights.hadamard_log2(&ffn_down);
                FfnSpec::Dense {
                    ffn_gate,
                    ffn_up,
                    gate_up_had,
                    ffn_down,
                    down_had,
                }
            };
            layers.push(Qwen35Layer {
                attn_norm,
                post_attn_norm,
                post_op_norm,
                post_ffn_norm,
                spec,
                ffn,
            });
        }

        let half_r = cfg.rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half_r)
            .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
            .collect();
        let sliding_inv_freq: Vec<f32> = match &cfg.conv_mix {
            Some(m) if m.layer_kinds.contains(&DenseLayerKind::SlidingAttn) => {
                let half_s = cfg.head_dim / 2;
                (0..half_s)
                    .map(|k| 1.0 / m.sliding_rope_theta.powf((2 * k) as f32 / cfg.head_dim as f32))
                    .collect()
            }
            _ => Vec::new(),
        };

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            final_norm,
            lm_head_name,
            layers,
            inv_freq,
            sliding_inv_freq,
        })
    }

    /// Look up an unscaled target token embedding from `token_embd.weight`.
    pub fn embed_token(&self, token_id: u32, out: &mut [f32]) -> Result<(), String> {
        let hs = self.cfg.hidden_size;
        if out.len() != hs {
            return Err(format!(
                "embed_token: out len {} != hidden_size {hs}",
                out.len()
            ));
        }
        self.weights
            .lookup_row_f32("token_embd.weight", token_id as usize, out)
    }

    /// Project a normalized hidden state `[hidden_size]` through the target's (tied) LM head.
    pub fn lm_head_logits(
        &self,
        pool: &CpuPool,
        hidden: &[f32],
        out_logits: &mut [f32],
    ) -> Result<(), String> {
        let hs = self.cfg.hidden_size;
        if hidden.len() != hs {
            return Err(format!(
                "lm_head_logits: hidden len {} != hidden_size {hs}",
                hidden.len()
            ));
        }
        if out_logits.len() != self.cfg.vocab_size {
            return Err(format!(
                "lm_head_logits: out len {} != vocab_size {}",
                out_logits.len(),
                self.cfg.vocab_size
            ));
        }
        let mut act_q = vec![0i8; hs];
        let mut act_sc = vec![0.0f32; hs / 32];
        let mut act_sum = vec![0i32; hs / 32];
        quantize_act_q8_g32(hidden, &mut act_q, &mut act_sc, &mut act_sum);
        let lm_v = self.weights.matrix(&self.lm_head_name)?;
        gemv_view_pool(pool, lm_v, hidden, &act_q, &act_sc, &act_sum, out_logits);
        Ok(())
    }
}

struct DeltaNetState {
    conv_hist: Vec<f32>, // [(kernel - 1) * qkv_dim], oldest first
    s_mat: Vec<f32>,     // [n_v_heads * d_k * d_v]
}

struct FullKvCache {
    kv_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

struct ShortConvState {
    /// Causal depthwise conv history `[(kernel - 1) * hidden_size]`, time-major oldest-row-first.
    hist: Vec<f32>,
}

enum LayerState {
    DeltaNet(DeltaNetState),
    FullAttn(FullKvCache),
    ShortConv(ShortConvState),
}

const QWEN35_CPU_VERIFY_MAX_B: usize = 8;
const QWEN35_AUX_PREFILL_CHUNK: usize = 64;

const _: () = assert!(
    QWEN35_CPU_VERIFY_MAX_B == aegon_core::spec_policy::MAX_DRAFT_K + 1,
    "QWEN35_CPU_VERIFY_MAX_B must cover MAX_DRAFT_K + 1 verify rows"
);

struct ShortConvVerifySnap {
    /// History snapshot right before token 0 of the batch.
    hist_pre: Vec<f32>,
    /// `u = B * x` for tokens `0..B` (`B_MAX * hidden_size`), replayed on partial commit rollback.
    u_batch: Vec<f32>,
}

struct DeltaNetVerifySnap {
    /// Post-`t=0` snapshots of `conv_hist` and `s_mat` for O(1) swap rollback.
    conv_t0: Vec<f32>,
    s_t0: Vec<f32>,
    /// Saved inputs for `t = 1..B` (`(B_MAX - 1)` entries) for exact `commit_verify` replay.
    qkv_tail: Vec<f32>,
    alpha_tail: Vec<f32>,
    beta_tail: Vec<f32>,
}

struct Qwen35VerifyScratch {
    h: Vec<f32>,
    norm: Vec<f32>,
    qkv: Vec<f32>,
    z: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    ssm_y: Vec<f32>,
    q_gate: Vec<f32>,
    q: Vec<f32>,
    gate_attn: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    o: Vec<f32>,
    post_norm: Vec<f32>,
    head_gate: Vec<f32>,
    sc_bcx: Vec<f32>,
    sc_y: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_down: Vec<f32>,
    router_logits: Vec<f32>,
    expert_outs: Vec<f32>,
    moe_out: Vec<f32>,
    selected: Vec<(usize, f32)>,
    rot: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    logits: Vec<f32>,
    /// Indexed by layer `l` (Some for DeltaNet layers, None otherwise).
    dn_snaps: Vec<Option<DeltaNetVerifySnap>>,
    /// Indexed by layer `l` (Some for ShortConv layers, None otherwise).
    sc_snaps: Vec<Option<ShortConvVerifySnap>>,
}

impl Qwen35VerifyScratch {
    fn new(cfg: &Qwen35Config) -> Self {
        let bmax = QWEN35_CPU_VERIFY_MAX_B;
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let moe_sh_inter = cfg.moe.as_ref().map_or(0, |m| m.shared_intermediate);
        let moe_exp_inter = cfg.moe.as_ref().map_or(0, |m| m.expert_intermediate);
        let moe_num_exp = cfg.moe.as_ref().map_or(0, |m| m.num_experts);
        let moe_top_k = cfg.moe.as_ref().map_or(0, |m| m.top_k);
        let max_inter = inter.max(moe_sh_inter);
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let q_rows = cfg.attn_q_rows();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let max_act = hs.max(max_inter).max(moe_exp_inter).max(q_dim).max(cfg.ssm_inner_size);
        let hist_len = cfg.ssm_conv_kernel.saturating_sub(1);
        let s_len = cfg.ssm_num_v_heads * d_k * d_v;
        let sc_hist_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1));
        let has_sc = cfg
            .conv_mix
            .as_ref()
            .is_some_and(|m| m.layer_kinds.contains(&DenseLayerKind::ShortConv));
        let has_head_gate = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);

        let mut dn_snaps = Vec::with_capacity(cfg.num_hidden_layers);
        let mut sc_snaps = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            match cfg.layer_kind(l) {
                DenseLayerKind::DeltaNet => {
                    dn_snaps.push(Some(DeltaNetVerifySnap {
                        conv_t0: vec![0.0f32; hist_len * qkv_dim],
                        s_t0: vec![0.0f32; s_len],
                        qkv_tail: vec![0.0f32; (bmax - 1) * qkv_dim],
                        alpha_tail: vec![0.0f32; (bmax - 1) * cfg.ssm_num_v_heads],
                        beta_tail: vec![0.0f32; (bmax - 1) * cfg.ssm_num_v_heads],
                    }));
                    sc_snaps.push(None);
                }
                DenseLayerKind::ShortConv => {
                    dn_snaps.push(None);
                    sc_snaps.push(Some(ShortConvVerifySnap {
                        hist_pre: vec![0.0f32; sc_hist_len * hs],
                        u_batch: vec![0.0f32; bmax * hs],
                    }));
                }
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    dn_snaps.push(None);
                    sc_snaps.push(None);
                }
            }
        }

        Self {
            h: vec![0.0f32; bmax * hs],
            norm: vec![0.0f32; bmax * hs],
            qkv: vec![0.0f32; bmax * qkv_dim],
            z: vec![0.0f32; bmax * cfg.ssm_inner_size],
            alpha: vec![0.0f32; bmax * cfg.ssm_num_v_heads],
            beta: vec![0.0f32; bmax * cfg.ssm_num_v_heads],
            ssm_y: vec![0.0f32; bmax * cfg.ssm_inner_size],
            q_gate: vec![0.0f32; bmax * q_rows],
            q: vec![0.0f32; bmax * q_dim],
            gate_attn: vec![0.0f32; if cfg.gated_attention { bmax * q_dim } else { 0 }],
            k: vec![0.0f32; bmax * kv_dim],
            v: vec![0.0f32; bmax * kv_dim],
            attn_out: vec![0.0f32; bmax * q_dim],
            o: vec![0.0f32; bmax * hs],
            post_norm: vec![0.0f32; hs],
            head_gate: vec![0.0f32; if has_head_gate { cfg.num_attention_heads } else { 0 }],
            sc_bcx: vec![0.0f32; if has_sc { bmax * 3 * hs } else { 0 }],
            sc_y: vec![0.0f32; if has_sc { bmax * hs } else { 0 }],
            mlp_gate: vec![0.0f32; bmax * max_inter],
            mlp_up: vec![0.0f32; bmax * max_inter],
            mlp_down: vec![0.0f32; bmax * hs],
            router_logits: vec![0.0f32; moe_num_exp],
            expert_outs: vec![0.0f32; moe_top_k * hs],
            moe_out: vec![0.0f32; bmax * hs],
            selected: Vec::with_capacity(moe_top_k),
            rot: vec![0.0f32; bmax * max_act],
            act_q: vec![0i8; bmax * max_act],
            act_sc: vec![0.0f32; bmax * (max_act / 32)],
            act_sum: vec![0i32; bmax * (max_act / 32)],
            logits: vec![0.0f32; bmax * cfg.vocab_size],
            dn_snaps,
            sc_snaps,
        }
    }
}

/// Exact single-token causal depthwise ShortConv step (shared by decode, prefill, and verify batch).
fn shortconv_step_cpu(
    hs: usize,
    kernel: usize,
    conv_w: &[f32],
    hist: &mut [f32],
    bcx: &[f32],
    y_out: &mut [f32],
    mut u_save: Option<&mut [f32]>,
) {
    let hist_len = kernel - 1;
    let b_sl = &bcx[0..hs];
    let c_sl = &bcx[hs..2 * hs];
    let x_sl = &bcx[2 * hs..3 * hs];

    for d in 0..hs {
        let u = b_sl[d] * x_sl[d];
        let w_row = &conv_w[d * kernel..(d + 1) * kernel];
        let mut acc = 0.0f32;
        for j in 0..hist_len {
            acc += w_row[j] * hist[j * hs + d];
        }
        acc += w_row[hist_len] * u;
        y_out[d] = c_sl[d] * acc;
        if let Some(us) = u_save.as_deref_mut() {
            us[d] = u;
        }
    }
    if hist_len > 1 {
        hist.copy_within(hs..hist_len * hs, 0);
    }
    if hist_len >= 1 {
        let last = &mut hist[(hist_len - 1) * hs..hist_len * hs];
        for d in 0..hs {
            last[d] = b_sl[d] * x_sl[d];
        }
    }
}

/// Exact single-token Conv1D + Gated DeltaNet state update (shared by batched verify and rollback replay).
#[allow(clippy::too_many_arguments)]
fn deltanet_step_cpu(
    cfg: &Qwen35Config,
    dn: &mut DeltaNetState,
    ssm_conv1d: &[f32],
    ssm_a: &[f32],
    ssm_dt_bias: &[f32],
    ssm_norm: &[f32],
    qkv_in: &[f32],
    alpha_in: &[f32],
    beta_in: &[f32],
    z_in: Option<&[f32]>,
    conv_out: &mut [f32],
    out_ssm_y: Option<&mut [f32]>,
) {
    let qkv_dim = cfg.ssm_qkv_dim();
    let inner = cfg.ssm_inner_size;
    let k_sz = cfg.ssm_conv_kernel;
    let n_kh = cfg.ssm_num_k_heads;
    let n_vh = cfg.ssm_num_v_heads;
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    let eps = cfg.rms_norm_eps;
    let hist_len = k_sz - 1;

    for c in 0..qkv_dim {
        let w = &ssm_conv1d[c * k_sz..(c + 1) * k_sz];
        let mut sum = w[k_sz - 1] * qkv_in[c];
        for t in 0..hist_len {
            sum += w[t] * dn.conv_hist[t * qkv_dim + c];
        }
        conv_out[c] = silu(sum);
    }
    for t in 0..hist_len - 1 {
        let (dst_part, src_part) = dn.conv_hist.split_at_mut((t + 1) * qkv_dim);
        dst_part[t * qkv_dim..(t + 1) * qkv_dim].copy_from_slice(&src_part[..qkv_dim]);
    }
    dn.conv_hist[(hist_len - 1) * qkv_dim..hist_len * qkv_dim].copy_from_slice(qkv_in);

    let qk_dim = n_kh * d_k;
    let q_all = &conv_out[0..qk_dim];
    let k_all = &conv_out[qk_dim..2 * qk_dim];
    let v_all = &conv_out[2 * qk_dim..2 * qk_dim + inner];

    let q_scale = 1.0 / (d_k as f32).sqrt();
    let mut qn = vec![0.0f32; d_k];
    let mut kn = vec![0.0f32; d_k];
    let mut ret = vec![0.0f32; d_v];
    let mut out_h = vec![0.0f32; d_v];
    let mut norm_h = vec![0.0f32; d_v];

    let mut out_y = out_ssm_y;
    for h in 0..n_vh {
        let kh = h % n_kh;
        let q_src = &q_all[kh * d_k..(kh + 1) * d_k];
        let k_src = &k_all[kh * d_k..(kh + 1) * d_k];
        let v_src = &v_all[h * d_v..(h + 1) * d_v];

        let q_sq: f32 = q_src.iter().map(|&x| x * x).sum();
        let q_inv = q_scale / (q_sq + 1e-6).sqrt();
        for i in 0..d_k {
            qn[i] = q_src[i] * q_inv;
        }
        let k_sq: f32 = k_src.iter().map(|&x| x * x).sum();
        let k_inv = 1.0 / (k_sq + 1e-6).sqrt();
        for i in 0..d_k {
            kn[i] = k_src[i] * k_inv;
        }

        let g = ssm_a[h] * softplus(alpha_in[h] + ssm_dt_bias[h]);
        let decay = g.exp();
        let beta = sigmoid(beta_in[h]);

        let s_mat = &mut dn.s_mat[h * d_k * d_v..(h + 1) * d_k * d_v];
        ret.fill(0.0);
        for i in 0..d_k {
            let row = &mut s_mat[i * d_v..(i + 1) * d_v];
            let ki = kn[i];
            for j in 0..d_v {
                let sv = row[j] * decay;
                row[j] = sv;
                ret[j] += sv * ki;
            }
        }
        for j in 0..d_v {
            ret[j] = beta * (v_src[j] - ret[j]);
        }
        if let (Some(y_buf), Some(z_all)) = (out_y.as_deref_mut(), z_in) {
            out_h.fill(0.0);
            for i in 0..d_k {
                let row = &mut s_mat[i * d_v..(i + 1) * d_v];
                let ki = kn[i];
                let qi = qn[i];
                for j in 0..d_v {
                    let sv = row[j] + ki * ret[j];
                    row[j] = sv;
                    out_h[j] += sv * qi;
                }
            }
            rmsnorm(&out_h, ssm_norm, eps, &mut norm_h);
            let z_h = &z_all[h * d_v..(h + 1) * d_v];
            let y_dst = &mut y_buf[h * d_v..(h + 1) * d_v];
            for j in 0..d_v {
                y_dst[j] = norm_h[j] * silu(z_h[j]);
            }
        } else {
            for i in 0..d_k {
                let row = &mut s_mat[i * d_v..(i + 1) * d_v];
                let ki = kn[i];
                for j in 0..d_v {
                    row[j] += ki * ret[j];
                }
            }
        }
    }
}

pub struct Qwen35CpuSession {
    pub model: Arc<Qwen35CpuModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pub rope_delta: i64,
    pool: CpuPool,
    states: Vec<LayerState>,
    h: Vec<f32>,
    norm_buf: Vec<f32>,
    qkv_buf: Vec<f32>,
    conv_out: Vec<f32>,
    z_buf: Vec<f32>,
    alpha_buf: Vec<f32>,
    beta_buf: Vec<f32>,
    ssm_y: Vec<f32>,
    q_gate_buf: Vec<f32>,
    q_buf: Vec<f32>,
    gate_attn_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_out: Vec<f32>,
    o_buf: Vec<f32>,
    post_norm_buf: Vec<f32>,
    head_gate_buf: Vec<f32>,
    sc_bcx_buf: Vec<f32>,
    sc_y_buf: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_down: Vec<f32>,
    router_logits: Vec<f32>,
    expert_outs: Vec<f32>,
    moe_out: Vec<f32>,
    selected: Vec<(usize, f32)>,
    scores: Vec<f32>,
    rot_buf: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    cos_buf: Vec<f32>,
    sin_buf: Vec<f32>,
    sliding_cos_buf: Vec<f32>,
    sliding_sin_buf: Vec<f32>,
    verify_hidden_buf: Vec<f32>,
    verify_hidden_rows: usize,
    prefill_hidden_window: usize,
    prefill_hidden_first_pos: usize,
    prefill_hidden_buf: Vec<f32>,
    aux_hidden_layers: Vec<usize>,
    aux_layer_slot: Vec<Option<usize>>,
    verify_aux_hidden_buf: Vec<f32>,
    verify_aux_hidden_rows: usize,
    prefill_aux_buf: Vec<f32>,
    verify_start_pos: usize,
    verify_last_batch_len: usize,
    verify_scratch: Option<Box<Qwen35VerifyScratch>>,
    logits_valid: bool,
    pub logits: Vec<f32>,
}

impl Qwen35CpuSession {
    pub fn new(model: Arc<Qwen35CpuModel>, max_ctx: usize, num_threads: usize) -> Self {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let moe_sh_inter = cfg.moe.as_ref().map_or(0, |m| m.shared_intermediate);
        let moe_exp_inter = cfg.moe.as_ref().map_or(0, |m| m.expert_intermediate);
        let moe_num_exp = cfg.moe.as_ref().map_or(0, |m| m.num_experts);
        let moe_top_k = cfg.moe.as_ref().map_or(0, |m| m.top_k);
        let max_inter = inter.max(moe_sh_inter);
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let sc_hist_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1));
        let has_sc = cfg
            .conv_mix
            .as_ref()
            .is_some_and(|m| m.layer_kinds.contains(&DenseLayerKind::ShortConv));
        let has_head_gate = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);
        let sliding_half = model.sliding_inv_freq.len();

        let mut states = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            match cfg.layer_kind(l) {
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    states.push(LayerState::FullAttn(FullKvCache {
                        kv_dim,
                        k: vec![0.0f32; max_ctx * kv_dim],
                        v: vec![0.0f32; max_ctx * kv_dim],
                    }));
                }
                DenseLayerKind::ShortConv => {
                    states.push(LayerState::ShortConv(ShortConvState {
                        hist: vec![0.0f32; sc_hist_len * hs],
                    }));
                }
                DenseLayerKind::DeltaNet => {
                    states.push(LayerState::DeltaNet(DeltaNetState {
                        conv_hist: vec![0.0f32; cfg.ssm_conv_kernel.saturating_sub(1) * qkv_dim],
                        s_mat: vec![0.0f32; cfg.ssm_num_v_heads * d_k * d_v],
                    }));
                }
            }
        }

        let max_act = hs.max(max_inter).max(moe_exp_inter).max(q_dim).max(cfg.ssm_inner_size);
        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
        } else {
            num_threads
        };

        Self {
            max_ctx,
            pos: 0,
            rope_delta: 0,
            pool: CpuPool::new(n_thr),
            states,
            h: vec![0.0f32; hs],
            norm_buf: vec![0.0f32; hs],
            qkv_buf: vec![0.0f32; qkv_dim],
            conv_out: vec![0.0f32; qkv_dim],
            z_buf: vec![0.0f32; cfg.ssm_inner_size],
            alpha_buf: vec![0.0f32; cfg.ssm_num_v_heads],
            beta_buf: vec![0.0f32; cfg.ssm_num_v_heads],
            ssm_y: vec![0.0f32; cfg.ssm_inner_size],
            q_gate_buf: vec![0.0f32; cfg.attn_q_rows()],
            q_buf: vec![0.0f32; q_dim],
            gate_attn_buf: vec![0.0f32; if cfg.gated_attention { q_dim } else { 0 }],
            k_buf: vec![0.0f32; kv_dim],
            v_buf: vec![0.0f32; kv_dim],
            attn_out: vec![0.0f32; q_dim],
            o_buf: vec![0.0f32; hs],
            post_norm_buf: vec![0.0f32; hs],
            head_gate_buf: vec![0.0f32; if has_head_gate { cfg.num_attention_heads } else { 0 }],
            sc_bcx_buf: vec![0.0f32; if has_sc { 3 * hs } else { 0 }],
            sc_y_buf: vec![0.0f32; if has_sc { hs } else { 0 }],
            mlp_gate: vec![0.0f32; max_inter],
            mlp_up: vec![0.0f32; max_inter],
            mlp_down: vec![0.0f32; hs],
            router_logits: vec![0.0f32; moe_num_exp],
            expert_outs: vec![0.0f32; moe_top_k * hs],
            moe_out: vec![0.0f32; hs],
            selected: Vec::with_capacity(moe_top_k),
            scores: vec![0.0f32; max_ctx],
            rot_buf: vec![0.0f32; max_act],
            act_q: vec![0i8; max_act],
            act_sc: vec![0.0f32; max_act / 32],
            act_sum: vec![0i32; max_act / 32],
            cos_buf: vec![0.0f32; cfg.rotary_dim / 2],
            sin_buf: vec![0.0f32; cfg.rotary_dim / 2],
            sliding_cos_buf: vec![0.0f32; sliding_half],
            sliding_sin_buf: vec![0.0f32; sliding_half],
            verify_hidden_buf: vec![0.0f32; QWEN35_CPU_VERIFY_MAX_B * hs],
            verify_hidden_rows: 0,
            prefill_hidden_window: 0,
            prefill_hidden_first_pos: 0,
            prefill_hidden_buf: Vec::new(),
            aux_hidden_layers: Vec::new(),
            aux_layer_slot: vec![None; cfg.num_hidden_layers],
            verify_aux_hidden_buf: Vec::new(),
            verify_aux_hidden_rows: 0,
            prefill_aux_buf: Vec::new(),
            verify_start_pos: 0,
            verify_last_batch_len: 0,
            verify_scratch: None,
            logits_valid: false,
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.rope_delta = 0;
        self.logits_valid = false;
        self.logits.fill(0.0);
        self.verify_hidden_rows = 0;
        self.prefill_hidden_first_pos = 0;
        self.prefill_hidden_buf.clear();
        self.verify_aux_hidden_rows = 0;
        self.verify_last_batch_len = 0;
        for st in &mut self.states {
            match st {
                LayerState::DeltaNet(dn) => {
                    dn.conv_hist.fill(0.0);
                    dn.s_mat.fill(0.0);
                }
                LayerState::ShortConv(sc) => {
                    sc.hist.fill(0.0);
                }
                LayerState::FullAttn(_) => {}
            }
        }
    }

    /// Post-`output_norm` hidden state for row `row` of the last `forward_verify_batch`, or
    /// `row == 0` after `forward_token(_, true)` / `prefill_tokens`.
    pub fn verify_hidden(&self, row: usize) -> &[f32] {
        let hs = self.model.cfg.hidden_size;
        assert!(
            row < self.verify_hidden_rows,
            "Qwen35CpuSession::verify_hidden row {row} out of range (last step had {} rows)",
            self.verify_hidden_rows
        );
        &self.verify_hidden_buf[row * hs..(row + 1) * hs]
    }

    /// Configure how many trailing post-`output_norm` hidden states `prefill_tokens` retains
    /// (`0` = disabled, zero overhead).
    pub fn set_prefill_hidden_window(&mut self, n: usize) {
        self.prefill_hidden_window = n;
        if n == 0 {
            self.prefill_hidden_first_pos = 0;
            self.prefill_hidden_buf.clear();
        }
    }

    /// Post-`output_norm` hidden states captured during the last `prefill_tokens` call:
    /// `(first_pos, flat_slice)` with length `count * hidden_size`.
    pub fn prefill_hidden(&self) -> (usize, &[f32]) {
        (self.prefill_hidden_first_pos, &self.prefill_hidden_buf)
    }

    /// True: `Qwen35CpuSession` supports tapping intermediate layer residual streams for DSpark.
    pub fn supports_aux_hidden(&self) -> bool {
        true
    }

    /// Configure target layers whose post-block residual stream (`h` after FFN residual add) is
    /// tapped during prefill (`prefill_*_with_aux`) and decode/verify (`verify_aux_hidden`).
    /// Passing `&[]` disables capture and frees scratch memory (zero overhead).
    pub fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        let n_layers = self.model.cfg.num_hidden_layers;
        let hs = self.model.cfg.hidden_size;
        self.aux_hidden_layers.clear();
        self.aux_layer_slot.fill(None);
        self.verify_aux_hidden_rows = 0;
        if layers.is_empty() {
            self.verify_aux_hidden_buf.clear();
            self.verify_aux_hidden_buf.shrink_to_fit();
            self.prefill_aux_buf.clear();
            self.prefill_aux_buf.shrink_to_fit();
            return Ok(());
        }
        for (slot, &l) in layers.iter().enumerate() {
            if l >= n_layers {
                self.aux_hidden_layers.clear();
                self.aux_layer_slot.fill(None);
                return Err(format!(
                    "set_aux_hidden_layers: layer {l} >= num_hidden_layers {n_layers}"
                ));
            }
            if self.aux_layer_slot[l].is_some() {
                self.aux_hidden_layers.clear();
                self.aux_layer_slot.fill(None);
                return Err(format!("set_aux_hidden_layers: duplicate layer {l}"));
            }
            self.aux_layer_slot[l] = Some(slot);
            self.aux_hidden_layers.push(l);
        }
        let aux_dim = self.aux_hidden_layers.len() * hs;
        self.verify_aux_hidden_buf
            .resize(QWEN35_CPU_VERIFY_MAX_B * aux_dim, 0.0);
        Ok(())
    }

    /// Currently configured aux-hidden tap layers (empty when disabled).
    pub fn aux_hidden_layers(&self) -> &[usize] {
        &self.aux_hidden_layers
    }

    /// Concatenated post-layer residual stream `[num_tap_layers * hidden_size]` for `row` of the
    /// last `forward_token` (`row == 0`) or `forward_verify_batch` (`row < B`).
    /// Returns `&[]` when aux capture is disabled or `row` is out of range.
    pub fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        if self.aux_hidden_layers.is_empty() || row >= self.verify_aux_hidden_rows {
            return &[];
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        &self.verify_aux_hidden_buf[row * aux_dim..(row + 1) * aux_dim]
    }

    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        batch_len >= 1
            && batch_len <= QWEN35_CPU_VERIFY_MAX_B
            && self.pos + batch_len <= self.max_ctx
    }

    /// Roll back `self.pos` to `new_pos` (must be `<= self.pos`).
    /// Note: Full-attention KV entries past `new_pos` are logically discarded; DeltaNet recurrent
    /// states are not snapshot-restored by this helper.
    pub fn rollback_pos(&mut self, new_pos: usize) {
        assert!(
            new_pos <= self.pos,
            "rollback_pos({new_pos}) > current pos ({})",
            self.pos
        );
        self.pos = new_pos;
        self.logits_valid = false;
    }

    /// Post-`output_norm` hidden state from the most recent `forward_token(_, true)`.
    pub fn last_hidden(&self) -> &[f32] {
        &self.norm_buf
    }

    /// Pre-`output_norm` hidden state from the most recent `forward_token`.
    pub fn last_hidden_pre_norm(&self) -> &[f32] {
        &self.h
    }

    /// Compute and copy the post-`output_norm` hidden state of the most recent `forward_token`
    /// into `out` (works even when `compute_logits == false`, e.g. during prompt prefill).
    pub fn copy_last_hidden(&self, out: &mut [f32]) {
        rmsnorm(
            &self.h,
            &self.model.final_norm,
            self.model.cfg.rms_norm_eps,
            out,
        );
    }

    /// Read-only view of a full-attention layer's KV cache (`None` for DeltaNet layers).
    pub fn kv_layer_view(&self, layer_idx: usize) -> Option<KvCacheView<'_>> {
        match self.states.get(layer_idx)? {
            LayerState::FullAttn(kv) => Some(KvCacheView {
                is_sliding: false,
                capacity: self.max_ctx,
                kv_len: self.pos,
                n_kv_heads: self.model.cfg.num_key_value_heads,
                head_dim: self.model.cfg.head_dim,
                k: &kv.k,
                v: &kv.v,
            }),
            LayerState::DeltaNet(_) | LayerState::ShortConv(_) => None,
        }
    }

    /// Project a normalized hidden state through the target's tied LM head using this session's thread pool.
    pub fn compute_lm_head(
        &mut self,
        hidden: &[f32],
        out_logits: &mut [f32],
    ) -> Result<(), String> {
        let hs = self.model.cfg.hidden_size;
        if hidden.len() != hs {
            return Err(format!(
                "compute_lm_head: hidden len {} != hidden_size {hs}",
                hidden.len()
            ));
        }
        if out_logits.len() != self.model.cfg.vocab_size {
            return Err(format!(
                "compute_lm_head: out len {} != vocab_size {}",
                out_logits.len(),
                self.model.cfg.vocab_size
            ));
        }
        quantize_act_q8_g32(
            hidden,
            &mut self.act_q[..hs],
            &mut self.act_sc[..hs / 32],
            &mut self.act_sum[..hs / 32],
        );
        let lm_v = self.model.weights.matrix(&self.model.lm_head_name)?;
        gemv_view_pool(
            &self.pool,
            lm_v,
            hidden,
            &self.act_q[..hs],
            &self.act_sc[..hs / 32],
            &self.act_sum[..hs / 32],
            out_logits,
        );
        Ok(())
    }

    fn quantize_act(&mut self, x: &[f32]) {
        let n = x.len();
        quantize_act_q8_g32(
            x,
            &mut self.act_q[..n],
            &mut self.act_sc[..n / 32],
            &mut self.act_sum[..n / 32],
        );
    }

    #[inline]
    fn next_rope_pos(&self) -> Result<u32, String> {
        let p = self.pos as i64 + self.rope_delta;
        if p < 0 {
            return Err(format!("invalid negative rotary position {p}"));
        }
        Ok(p as u32)
    }

    pub fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        self.prefill_spans_with_aux(spans, None)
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
            self.prefill_hidden_first_pos = self.pos;
            self.prefill_hidden_buf.clear();
            return Ok(());
        }
        if self.pos.saturating_add(total) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let rope0 = self.next_rope_pos()?;
        let (rows, next_rope) = flatten_spans(spans, rope0, true);
        let eps = self.model.cfg.rms_norm_eps;
        let keep = self.prefill_hidden_window.min(rows.len());
        let capture_from = rows.len() - keep;
        if keep > 0 {
            self.prefill_hidden_first_pos = self.pos + capture_from;
            self.prefill_hidden_buf.resize(keep * hs, 0.0);
        } else {
            self.prefill_hidden_first_pos = 0;
            self.prefill_hidden_buf.clear();
        }

        let stream_aux = aux_sink.is_some() && !self.aux_hidden_layers.is_empty();
        let aux_dim = self.aux_hidden_layers.len() * hs;
        let chunk_cap = if stream_aux {
            QWEN35_AUX_PREFILL_CHUNK.min(rows.len())
        } else {
            0
        };
        let mut chunk_buf = if stream_aux {
            let mut b = std::mem::take(&mut self.prefill_aux_buf);
            b.resize(chunk_cap * aux_dim, 0.0);
            b
        } else {
            Vec::new()
        };
        let mut chunk_start_pos = self.pos;
        let mut in_chunk = 0usize;

        let loop_res: Result<(), String> = (|| {
            for (i, inp) in rows.iter().enumerate() {
                let is_last = i + 1 == rows.len();
                self.forward_row(inp.row, inp.rope, is_last)?;
                if i >= capture_from {
                    let slot = i - capture_from;
                    let dst = &mut self.prefill_hidden_buf[slot * hs..(slot + 1) * hs];
                    if is_last {
                        dst.copy_from_slice(&self.norm_buf);
                    } else {
                        rmsnorm(&self.h, &self.model.final_norm, eps, dst);
                    }
                }
                if stream_aux {
                    chunk_buf[in_chunk * aux_dim..(in_chunk + 1) * aux_dim]
                        .copy_from_slice(&self.verify_aux_hidden_buf[..aux_dim]);
                    in_chunk += 1;
                    if in_chunk == chunk_cap || is_last {
                        if let Some(sink) = aux_sink.as_deref_mut() {
                            sink.on_aux_chunk(
                                chunk_start_pos,
                                in_chunk,
                                AuxHiddenChunk::HostF32(&chunk_buf[..in_chunk * aux_dim]),
                            )?;
                        }
                        chunk_start_pos += in_chunk;
                        in_chunk = 0;
                    }
                }
            }
            Ok(())
        })();
        if stream_aux {
            self.prefill_aux_buf = chunk_buf;
        }
        loop_res?;
        self.rope_delta = next_rope as i64 - self.pos as i64;
        Ok(())
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans_with_aux(&[PrefillSpan::Tokens(tokens)], None)
    }

    pub fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        self.prefill_spans_with_aux(&[PrefillSpan::Tokens(tokens)], aux_sink)
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let rp = self.next_rope_pos()?;
        self.forward_row(PrefillRow::Token(token_id), [rp; 3], compute_logits)
    }

    fn forward_row(&mut self, row: PrefillRow<'_>, rope: RopePos, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;

        // 1. Token embedding lookup (no sqrt(hs) scaling in Qwen3.5) or ready image row
        match row {
            PrefillRow::Token(token_id) => {
                model
                    .weights
                    .lookup_row_f32("token_embd.weight", token_id as usize, &mut self.h)?;
            }
            PrefillRow::Embed(embed) => {
                self.h.copy_from_slice(embed);
            }
        }

        // Precompute interleaved M-RoPE cos/sin for Full Attention (and optional Sliding Attention) layers
        let sections = cfg.mrope_sections;
        for (i, &inv_f) in model.inv_freq.iter().enumerate() {
            let ang = rope[mrope_axis(i, sections)] as f32 * inv_f;
            self.cos_buf[i] = ang.cos();
            self.sin_buf[i] = ang.sin();
        }
        if !model.sliding_inv_freq.is_empty() {
            let sl_sections = Qwen35Config::default_mrope_sections(cfg.head_dim);
            for (i, &inv_f) in model.sliding_inv_freq.iter().enumerate() {
                let ang = rope[mrope_axis(i, sl_sections)] as f32 * inv_f;
                self.sliding_cos_buf[i] = ang.cos();
                self.sliding_sin_buf[i] = ang.sin();
            }
        }

        // 2. Hybrid Transformer Layers (3:1 Gated DeltaNet + Full GQA)
        for l in 0..cfg.num_hidden_layers {
            let layer = &model.layers[l];
            rmsnorm(&self.h, &layer.attn_norm, eps, &mut self.norm_buf);

            match (&layer.spec, &mut self.states[l]) {
                (
                    LayerSpec::DeltaNet {
                        attn_qkv,
                        attn_gate,
                        in_had,
                        ssm_alpha,
                        ssm_beta,
                        ssm_out,
                        out_had,
                        ssm_conv1d,
                        ssm_a,
                        ssm_dt_bias,
                        ssm_norm,
                    },
                    LayerState::DeltaNet(dn),
                ) => {
                    let qkv_dim = cfg.ssm_qkv_dim();
                    let inner = cfg.ssm_inner_size;
                    let k_sz = cfg.ssm_conv_kernel;
                    let n_kh = cfg.ssm_num_k_heads;
                    let n_vh = cfg.ssm_num_v_heads;
                    let d_k = cfg.ssm_state_size;
                    let d_v = cfg.ssm_v_head_dim();

                    // Unrotated F32 alpha / beta projections (always read from unrotated norm_buf)
                    f32_gemv(ssm_alpha, n_vh, hs, &self.norm_buf, &mut self.alpha_buf);
                    f32_gemv(ssm_beta, n_vh, hs, &self.norm_buf, &mut self.beta_buf);

                    // Shared input rotation (once) + Q8 quant for attn_qkv and attn_gate
                    prep_act_rot(
                        &self.norm_buf,
                        *in_had,
                        &mut self.rot_buf,
                        &mut self.act_q,
                        &mut self.act_sc,
                        &mut self.act_sum,
                    );
                    let in_x = if *in_had > 0 { &self.rot_buf[..hs] } else { &self.norm_buf[..hs] };

                    let qkv_v = model.weights.matrix(attn_qkv)?;
                    gemv_view_pool(
                        &self.pool, qkv_v, in_x,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.qkv_buf,
                    );
                    let gate_v = model.weights.matrix(attn_gate)?;
                    gemv_view_pool(
                        &self.pool, gate_v, in_x,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.z_buf,
                    );

                    // Causal depthwise Conv1D (kernel=4) + SiLU
                    let hist_len = k_sz - 1; // 3
                    for c in 0..qkv_dim {
                        let w = &ssm_conv1d[c * k_sz..(c + 1) * k_sz];
                        let mut sum = w[k_sz - 1] * self.qkv_buf[c];
                        for t in 0..hist_len {
                            sum += w[t] * dn.conv_hist[t * qkv_dim + c];
                        }
                        self.conv_out[c] = silu(sum);
                    }
                    // Shift conv history: [0] <- [1] <- [2] <- qkv_buf
                    for t in 0..hist_len - 1 {
                        let (dst_part, src_part) = dn.conv_hist.split_at_mut((t + 1) * qkv_dim);
                        dst_part[t * qkv_dim..(t + 1) * qkv_dim]
                            .copy_from_slice(&src_part[..qkv_dim]);
                    }
                    dn.conv_hist[(hist_len - 1) * qkv_dim..hist_len * qkv_dim]
                        .copy_from_slice(&self.qkv_buf);

                    // Split Q, K, V
                    let qk_dim = n_kh * d_k;
                    let q_all = &self.conv_out[0..qk_dim];
                    let k_all = &self.conv_out[qk_dim..2 * qk_dim];
                    let v_all = &self.conv_out[2 * qk_dim..2 * qk_dim + inner];

                    let q_scale = 1.0 / (d_k as f32).sqrt();
                    let mut qn = vec![0.0f32; d_k];
                    let mut kn = vec![0.0f32; d_k];
                    let mut ret = vec![0.0f32; d_v];
                    let mut out_h = vec![0.0f32; d_v];
                    let mut norm_h = vec![0.0f32; d_v];

                    for h in 0..n_vh {
                        let kh = h % n_kh;
                        let q_src = &q_all[kh * d_k..(kh + 1) * d_k];
                        let k_src = &k_all[kh * d_k..(kh + 1) * d_k];
                        let v_src = &v_all[h * d_v..(h + 1) * d_v];

                        // L2-normalize q and k (with q_scale = 1/sqrt(d_k))
                        let q_sq: f32 = q_src.iter().map(|&x| x * x).sum();
                        let q_inv = q_scale / (q_sq + 1e-6).sqrt();
                        for i in 0..d_k {
                            qn[i] = q_src[i] * q_inv;
                        }
                        let k_sq: f32 = k_src.iter().map(|&x| x * x).sum();
                        let k_inv = 1.0 / (k_sq + 1e-6).sqrt();
                        for i in 0..d_k {
                            kn[i] = k_src[i] * k_inv;
                        }

                        // Decay g = ssm_a[h] * softplus(alpha[h] + dt_bias[h])  (ssm_a < 0)
                        let g = ssm_a[h] * softplus(self.alpha_buf[h] + ssm_dt_bias[h]);
                        let decay = g.exp();
                        let beta = sigmoid(self.beta_buf[h]);

                        let s_mat = &mut dn.s_mat[h * d_k * d_v..(h + 1) * d_k * d_v];

                        // 1. Decay S and retrieve r = S^T k
                        ret.fill(0.0);
                        for i in 0..d_k {
                            let row = &mut s_mat[i * d_v..(i + 1) * d_v];
                            let ki = kn[i];
                            for j in 0..d_v {
                                let sv = row[j] * decay;
                                row[j] = sv;
                                ret[j] += sv * ki;
                            }
                        }

                        // 2. Delta update u = beta * (v - r); S += k * u^T; o = S^T q
                        out_h.fill(0.0);
                        for j in 0..d_v {
                            ret[j] = beta * (v_src[j] - ret[j]);
                        }
                        for i in 0..d_k {
                            let row = &mut s_mat[i * d_v..(i + 1) * d_v];
                            let ki = kn[i];
                            let qi = qn[i];
                            for j in 0..d_v {
                                let sv = row[j] + ki * ret[j];
                                row[j] = sv;
                                out_h[j] += sv * qi;
                            }
                        }

                        // 3. Gated RMSNorm: rmsnorm(o, ssm_norm) * silu(z_h)
                        rmsnorm(&out_h, ssm_norm, eps, &mut norm_h);
                        let z_h = &self.z_buf[h * d_v..(h + 1) * d_v];
                        let y_dst = &mut self.ssm_y[h * d_v..(h + 1) * d_v];
                        for j in 0..d_v {
                            y_dst[j] = norm_h[j] * silu(z_h[j]);
                        }
                    }

                    // Output projection ssm_out + residual
                    prep_act_rot(
                        &self.ssm_y[..inner],
                        *out_had,
                        &mut self.rot_buf,
                        &mut self.act_q,
                        &mut self.act_sc,
                        &mut self.act_sum,
                    );
                    let out_x = if *out_had > 0 { &self.rot_buf[..inner] } else { &self.ssm_y[..inner] };
                    let out_v = model.weights.matrix(ssm_out)?;
                    gemv_view_pool(
                        &self.pool, out_v, out_x,
                        &self.act_q[..inner], &self.act_sc[..inner / 32], &self.act_sum[..inner / 32],
                        &mut self.o_buf,
                    );
                    for i in 0..hs {
                        self.h[i] += self.o_buf[i];
                    }
                }
                (
                    LayerSpec::FullAttn {
                        attn_q,
                        attn_k,
                        attn_v,
                        in_had,
                        attn_o,
                        out_had,
                        q_norm,
                        k_norm,
                        sliding_window,
                        head_gate,
                    },
                    LayerState::FullAttn(kv),
                ) => {
                    let hd = cfg.head_dim;
                    let n_heads = cfg.num_attention_heads;
                    let n_kv = cfg.num_key_value_heads;
                    let q_dim = n_heads * hd;
                    let (rot_dim, cos_sl, sin_sl) = if *sliding_window > 0 {
                        (hd, self.sliding_cos_buf.as_slice(), self.sliding_sin_buf.as_slice())
                    } else {
                        (cfg.rotary_dim, self.cos_buf.as_slice(), self.sin_buf.as_slice())
                    };

                    prep_act_rot(
                        &self.norm_buf[..hs],
                        *in_had,
                        &mut self.rot_buf,
                        &mut self.act_q,
                        &mut self.act_sc,
                        &mut self.act_sum,
                    );
                    let in_x = if *in_had > 0 { &self.rot_buf[..hs] } else { &self.norm_buf[..hs] };

                    let q_v = model.weights.matrix(attn_q)?;
                    gemv_view_pool(
                        &self.pool, q_v, in_x,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.q_gate_buf,
                    );
                    let k_v = model.weights.matrix(attn_k)?;
                    gemv_view_pool(
                        &self.pool, k_v, in_x,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.k_buf,
                    );
                    let v_v = model.weights.matrix(attn_v)?;
                    gemv_view_pool(
                        &self.pool, v_v, in_x,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.v_buf,
                    );
                    if let Some(hg_w) = head_gate.as_deref() {
                        f32_gemv(hg_w, n_heads, hs, &self.norm_buf[..hs], &mut self.head_gate_buf[..n_heads]);
                    }

                    // Extract Q (and optional sigmoid output gate), apply optional q_norm + RoPE
                    let mut tmp = vec![0.0f32; hd];
                    for head in 0..n_heads {
                        let q_src = if cfg.gated_attention {
                            let base = head * hd * 2;
                            let g_src = &self.q_gate_buf[base + hd..base + 2 * hd];
                            self.gate_attn_buf[head * hd..(head + 1) * hd].copy_from_slice(g_src);
                            &self.q_gate_buf[base..base + hd]
                        } else {
                            &self.q_gate_buf[head * hd..(head + 1) * hd]
                        };
                        if let Some(qn) = q_norm.as_deref() {
                            rmsnorm(q_src, qn, eps, &mut tmp);
                        } else {
                            tmp.copy_from_slice(q_src);
                        }
                        apply_partial_rope(&mut tmp, rot_dim, cos_sl, sin_sl);
                        self.q_buf[head * hd..(head + 1) * hd].copy_from_slice(&tmp);
                    }

                    // Optional K norm + RoPE + write KV cache
                    for head in 0..n_kv {
                        let kh = &mut self.k_buf[head * hd..(head + 1) * hd];
                        if let Some(kn) = k_norm.as_deref() {
                            rmsnorm(kh, kn, eps, &mut tmp);
                            apply_partial_rope(&mut tmp, rot_dim, cos_sl, sin_sl);
                            kh.copy_from_slice(&tmp);
                        } else {
                            apply_partial_rope(kh, rot_dim, cos_sl, sin_sl);
                        }
                    }
                    let kv_off = pos * kv.kv_dim;
                    kv.k[kv_off..kv_off + kv.kv_dim].copy_from_slice(&self.k_buf);
                    kv.v[kv_off..kv_off + kv.kv_dim].copy_from_slice(&self.v_buf);

                    // GQA attention with configured attention_scale and optional sliding window
                    let scale = cfg.attention_scale;
                    let seq_len = pos + 1;
                    let t_start = if *sliding_window > 0 {
                        seq_len.saturating_sub(*sliding_window)
                    } else {
                        0
                    };
                    let gqa = n_heads / n_kv;
                    for head in 0..n_heads {
                        let kvh = head / gqa;
                        let qh = &self.q_buf[head * hd..(head + 1) * hd];
                        let mut max_s = f32::NEG_INFINITY;
                        for t in t_start..seq_len {
                            let kh = &kv.k[t * kv.kv_dim + kvh * hd..t * kv.kv_dim + (kvh + 1) * hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qh[d] * kh[d];
                            }
                            let s = dot * scale;
                            self.scores[t] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for t in t_start..seq_len {
                            let e = (self.scores[t] - max_s).exp();
                            self.scores[t] = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        let oh = &mut self.attn_out[head * hd..(head + 1) * hd];
                        oh.fill(0.0);
                        for t in t_start..seq_len {
                            let w = self.scores[t] * inv_sum;
                            let vh = &kv.v[t * kv.kv_dim + kvh * hd..t * kv.kv_dim + (kvh + 1) * hd];
                            for d in 0..hd {
                                oh[d] += w * vh[d];
                            }
                        }
                        if cfg.gated_attention {
                            let gh = &self.gate_attn_buf[head * hd..(head + 1) * hd];
                            for d in 0..hd {
                                oh[d] *= sigmoid(gh[d]);
                            }
                        } else if head_gate.is_some() {
                            let g = sigmoid(self.head_gate_buf[head]);
                            for d in 0..hd {
                                oh[d] *= g;
                            }
                        }
                    }

                    // O projection + optional post_op_norm + residual
                    prep_act_rot(
                        &self.attn_out[..q_dim],
                        *out_had,
                        &mut self.rot_buf,
                        &mut self.act_q,
                        &mut self.act_sc,
                        &mut self.act_sum,
                    );
                    let o_x = if *out_had > 0 { &self.rot_buf[..q_dim] } else { &self.attn_out[..q_dim] };
                    let o_v = model.weights.matrix(attn_o)?;
                    gemv_view_pool(
                        &self.pool, o_v, o_x,
                        &self.act_q[..q_dim], &self.act_sc[..q_dim / 32], &self.act_sum[..q_dim / 32],
                        &mut self.o_buf,
                    );
                    if let Some(pn) = layer.post_op_norm.as_deref() {
                        rmsnorm(&self.o_buf[..hs], pn, eps, &mut self.post_norm_buf[..hs]);
                        for i in 0..hs {
                            self.h[i] += self.post_norm_buf[i];
                        }
                    } else {
                        for i in 0..hs {
                            self.h[i] += self.o_buf[i];
                        }
                    }
                }
                (
                    LayerSpec::ShortConv {
                        in_proj,
                        in_had,
                        out_proj,
                        out_had,
                        conv_w,
                        kernel,
                    },
                    LayerState::ShortConv(sc),
                ) => {
                    prep_act_rot(
                        &self.norm_buf[..hs],
                        *in_had,
                        &mut self.rot_buf,
                        &mut self.act_q,
                        &mut self.act_sc,
                        &mut self.act_sum,
                    );
                    let in_x = if *in_had > 0 { &self.rot_buf[..hs] } else { &self.norm_buf[..hs] };
                    let in_v = model.weights.matrix(in_proj)?;
                    gemv_view_pool(
                        &self.pool, in_v, in_x,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.sc_bcx_buf[..3 * hs],
                    );
                    shortconv_step_cpu(
                        hs,
                        *kernel,
                        conv_w,
                        &mut sc.hist,
                        &self.sc_bcx_buf[..3 * hs],
                        &mut self.sc_y_buf[..hs],
                        None,
                    );
                    prep_act_rot(
                        &self.sc_y_buf[..hs],
                        *out_had,
                        &mut self.rot_buf,
                        &mut self.act_q,
                        &mut self.act_sc,
                        &mut self.act_sum,
                    );
                    let out_x = if *out_had > 0 { &self.rot_buf[..hs] } else { &self.sc_y_buf[..hs] };
                    let out_v = model.weights.matrix(out_proj)?;
                    gemv_view_pool(
                        &self.pool, out_v, out_x,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.o_buf[..hs],
                    );
                    if let Some(pn) = layer.post_op_norm.as_deref() {
                        rmsnorm(&self.o_buf[..hs], pn, eps, &mut self.post_norm_buf[..hs]);
                        for i in 0..hs {
                            self.h[i] += self.post_norm_buf[i];
                        }
                    } else {
                        for i in 0..hs {
                            self.h[i] += self.o_buf[i];
                        }
                    }
                }
                _ => unreachable!(),
            }

            // 3. FFN (Dense SwiGLU or MoE) + residual
            rmsnorm(&self.h, &layer.post_attn_norm, eps, &mut self.norm_buf);
            match &layer.ffn {
                FfnSpec::Dense {
                    ffn_gate,
                    ffn_up,
                    gate_up_had,
                    ffn_down,
                    down_had,
                } => {
                    let inter = cfg.intermediate_size;
                    prep_act_rot(
                        &self.norm_buf[..hs],
                        *gate_up_had,
                        &mut self.rot_buf,
                        &mut self.act_q,
                        &mut self.act_sc,
                        &mut self.act_sum,
                    );
                    let mlp_in_x = if *gate_up_had > 0 { &self.rot_buf[..hs] } else { &self.norm_buf[..hs] };
                    let gate_v = model.weights.matrix(ffn_gate)?;
                    gemv_view_pool(
                        &self.pool, gate_v, mlp_in_x,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.mlp_gate[..inter],
                    );
                    let up_v = model.weights.matrix(ffn_up)?;
                    gemv_view_pool(
                        &self.pool, up_v, mlp_in_x,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.mlp_up[..inter],
                    );
                    for i in 0..inter {
                        self.mlp_gate[i] = silu(self.mlp_gate[i]) * self.mlp_up[i];
                    }
                    prep_act_rot(
                        &self.mlp_gate[..inter],
                        *down_had,
                        &mut self.rot_buf,
                        &mut self.act_q,
                        &mut self.act_sc,
                        &mut self.act_sum,
                    );
                    let down_x = if *down_had > 0 { &self.rot_buf[..inter] } else { &self.mlp_gate[..inter] };
                    let down_v = model.weights.matrix(ffn_down)?;
                    gemv_view_pool(
                        &self.pool, down_v, down_x,
                        &self.act_q[..inter], &self.act_sc[..inter / 32], &self.act_sum[..inter / 32],
                        &mut self.mlp_down[..hs],
                    );
                    if let Some(pn) = layer.post_ffn_norm.as_deref() {
                        rmsnorm(&self.mlp_down[..hs], pn, eps, &mut self.post_norm_buf[..hs]);
                        for i in 0..hs {
                            self.h[i] += self.post_norm_buf[i];
                        }
                    } else {
                        for i in 0..hs {
                            self.h[i] += self.mlp_down[i];
                        }
                    }
                }
                FfnSpec::Moe {
                    router_w,
                    router_bias,
                    exps_gate_up_had,
                    experts,
                    shared,
                } => {
                    let moe = cfg.moe.as_ref().expect("MoE layer requires cfg.moe");
                    route_moe_sigmoid_topk(
                        router_w,
                        router_bias,
                        moe,
                        &self.norm_buf[..hs],
                        &mut self.router_logits,
                        &mut self.selected,
                    );
                    prep_act_rot(
                        &self.norm_buf[..hs],
                        *exps_gate_up_had,
                        &mut self.rot_buf,
                        &mut self.act_q,
                        &mut self.act_sc,
                        &mut self.act_sum,
                    );
                    let exp_in_x = if *exps_gate_up_had > 0 {
                        &self.rot_buf[..hs]
                    } else {
                        &self.norm_buf[..hs]
                    };
                    self.moe_out[..hs].fill(0.0);
                    match experts {
                        MoeExpertsSpec::ThreeD {
                            gate_exps,
                            up_exps,
                            down_exps,
                            down_had,
                        } => {
                            run_moe_experts_view_parallel(
                                &self.pool,
                                &model.weights,
                                gate_exps,
                                up_exps,
                                down_exps,
                                *down_had,
                                &self.selected,
                                exp_in_x,
                                &self.act_q[..hs],
                                &self.act_sc[..hs / 32],
                                &self.act_sum[..hs / 32],
                                moe.expert_intermediate,
                                hs,
                                &mut self.expert_outs,
                                &mut self.moe_out[..hs],
                            )?;
                        }
                        MoeExpertsSpec::AegonPacked => {
                            crate::qwen4_moe::run_aegon_moe_experts_parallel(
                                &self.pool,
                                &model.weights,
                                l,
                                *exps_gate_up_had,
                                &self.selected,
                                &self.act_q[..hs],
                                &self.act_sc[..hs / 32],
                                &self.act_sum[..hs / 32],
                                moe.expert_intermediate,
                                hs,
                                &mut self.expert_outs,
                                &mut self.moe_out[..hs],
                            )?;
                        }
                    }
                    if let Some(sh) = shared {
                        let sh_inter = moe.shared_intermediate;
                        if sh.gate_up_had != *exps_gate_up_had {
                            prep_act_rot(
                                &self.norm_buf[..hs],
                                sh.gate_up_had,
                                &mut self.rot_buf,
                                &mut self.act_q,
                                &mut self.act_sc,
                                &mut self.act_sum,
                            );
                        }
                        let sh_in_x = if sh.gate_up_had > 0 {
                            &self.rot_buf[..hs]
                        } else {
                            &self.norm_buf[..hs]
                        };
                        let sg_v = model.weights.matrix(&sh.gate)?;
                        gemv_view_pool(
                            &self.pool, sg_v, sh_in_x,
                            &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                            &mut self.mlp_gate[..sh_inter],
                        );
                        let su_v = model.weights.matrix(&sh.up)?;
                        gemv_view_pool(
                            &self.pool, su_v, sh_in_x,
                            &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                            &mut self.mlp_up[..sh_inter],
                        );
                        for i in 0..sh_inter {
                            self.mlp_gate[i] = silu(self.mlp_gate[i]) * self.mlp_up[i];
                        }
                        prep_act_rot(
                            &self.mlp_gate[..sh_inter],
                            sh.down_had,
                            &mut self.rot_buf,
                            &mut self.act_q,
                            &mut self.act_sc,
                            &mut self.act_sum,
                        );
                        let sh_down_x = if sh.down_had > 0 {
                            &self.rot_buf[..sh_inter]
                        } else {
                            &self.mlp_gate[..sh_inter]
                        };
                        let sd_v = model.weights.matrix(&sh.down)?;
                        gemv_view_pool(
                            &self.pool, sd_v, sh_down_x,
                            &self.act_q[..sh_inter], &self.act_sc[..sh_inter / 32], &self.act_sum[..sh_inter / 32],
                            &mut self.mlp_down[..hs],
                        );
                        for i in 0..hs {
                            self.moe_out[i] += self.mlp_down[i];
                        }
                    }
                    if let Some(pn) = layer.post_ffn_norm.as_deref() {
                        rmsnorm(&self.moe_out[..hs], pn, eps, &mut self.post_norm_buf[..hs]);
                        for i in 0..hs {
                            self.h[i] += self.post_norm_buf[i];
                        }
                    } else {
                        for i in 0..hs {
                            self.h[i] += self.moe_out[i];
                        }
                    }
                }
            }

            if let Some(slot) = self.aux_layer_slot[l] {
                self.verify_aux_hidden_buf[slot * hs..(slot + 1) * hs].copy_from_slice(&self.h);
            }
        }
        self.verify_aux_hidden_rows = if self.aux_hidden_layers.is_empty() { 0 } else { 1 };

        // 4. Final RMSNorm + LM Head
        if compute_logits {
            rmsnorm(&self.h, &model.final_norm, eps, &mut self.norm_buf);
            self.verify_hidden_buf[..hs].copy_from_slice(&self.norm_buf);
            self.verify_hidden_rows = 1;
            self.quantize_act(&self.norm_buf.clone());
            let lm_v = model.weights.matrix(&model.lm_head_name)?;
            gemv_view_pool(
                &self.pool, lm_v, &self.norm_buf,
                &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                &mut self.logits,
            );
        } else {
            self.verify_hidden_rows = 0;
        }

        self.pos += 1;
        self.logits_valid = compute_logits;
        Ok(())
    }

    /// Batched speculative verification for `B = 1..=4` tokens, reading each weight matrix once
    /// across all `B` tokens and producing bit-for-bit identical logits, hidden states, KV cache,
    /// and DeltaNet recurrent state to sequential `forward_token` calls.
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        let b = tokens.len();
        if b == 0 || b > QWEN35_CPU_VERIFY_MAX_B {
            return Err(format!(
                "Qwen35CpuSession::forward_verify_batch: invalid batch len {b}"
            ));
        }
        let start_pos = self.pos;
        if start_pos + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let vocab = self.model.cfg.vocab_size;
        if out_logits.len() < b {
            out_logits.resize_with(b, || vec![0.0f32; vocab]);
        }
        for row in &mut out_logits[..b] {
            if row.len() != vocab {
                row.resize(vocab, 0.0);
            }
        }
        if b == 1 {
            self.forward_token(tokens[0], true)?;
            out_logits[0].copy_from_slice(&self.logits);
            self.verify_start_pos = start_pos;
            self.verify_last_batch_len = 1;
            return Ok(());
        }

        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let qkv_dim = cfg.ssm_qkv_dim();
        let inner = cfg.ssm_inner_size;
        let n_vh = cfg.ssm_num_v_heads;
        let hd = cfg.head_dim;
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let inter = cfg.intermediate_size;
        let half_r = cfg.rotary_dim / 2;

        let rope0 = self.next_rope_pos()?;
        let mut scratch = self
            .verify_scratch
            .take()
            .unwrap_or_else(|| Box::new(Qwen35VerifyScratch::new(cfg)));

        let res = (|| -> Result<(), String> {
            // 1. Token embeddings
            for (t, &tok) in tokens.iter().enumerate() {
                model.weights.lookup_row_f32(
                    "token_embd.weight",
                    tok as usize,
                    &mut scratch.h[t * hs..(t + 1) * hs],
                )?;
            }

            // Precompute RoPE cos/sin (text only: equal positions on all three axes)
            let mut cos_b = vec![0.0f32; b * half_r];
            let mut sin_b = vec![0.0f32; b * half_r];
            for t in 0..b {
                let pos_f = (rope0 + t as u32) as f32;
                for (i, &inv_f) in model.inv_freq.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    cos_b[t * half_r + i] = ang.cos();
                    sin_b[t * half_r + i] = ang.sin();
                }
            }
            let half_s = model.sliding_inv_freq.len();
            let mut sl_cos_b = vec![0.0f32; b * half_s];
            let mut sl_sin_b = vec![0.0f32; b * half_s];
            if half_s > 0 {
                for t in 0..b {
                    let pos_f = (rope0 + t as u32) as f32;
                    for (i, &inv_f) in model.sliding_inv_freq.iter().enumerate() {
                        let ang = pos_f * inv_f;
                        sl_cos_b[t * half_s + i] = ang.cos();
                        sl_sin_b[t * half_s + i] = ang.sin();
                    }
                }
            }

            let mut head_tmp = vec![0.0f32; hd];

            // 2. Hybrid Transformer Layers
            for l in 0..cfg.num_hidden_layers {
                let layer = &model.layers[l];
                for t in 0..b {
                    rmsnorm(
                        &scratch.h[t * hs..(t + 1) * hs],
                        &layer.attn_norm,
                        eps,
                        &mut scratch.norm[t * hs..(t + 1) * hs],
                    );
                }

                match (&layer.spec, &mut self.states[l]) {
                    (
                        LayerSpec::DeltaNet {
                            attn_qkv,
                            attn_gate,
                            in_had,
                            ssm_alpha,
                            ssm_beta,
                            ssm_out,
                            out_had,
                            ssm_conv1d,
                            ssm_a,
                            ssm_dt_bias,
                            ssm_norm,
                        },
                        LayerState::DeltaNet(dn),
                    ) => {
                        for t in 0..b {
                            f32_gemv(
                                ssm_alpha,
                                n_vh,
                                hs,
                                &scratch.norm[t * hs..(t + 1) * hs],
                                &mut scratch.alpha[t * n_vh..(t + 1) * n_vh],
                            );
                            f32_gemv(
                                ssm_beta,
                                n_vh,
                                hs,
                                &scratch.norm[t * hs..(t + 1) * hs],
                                &mut scratch.beta[t * n_vh..(t + 1) * n_vh],
                            );
                        }

                        prep_act_rot_batch(
                            &scratch.norm[..b * hs],
                            b,
                            hs,
                            *in_had,
                            &mut scratch.rot,
                            &mut scratch.act_q,
                            &mut scratch.act_sc,
                            &mut scratch.act_sum,
                        );
                        let in_x = if *in_had > 0 {
                            &scratch.rot[..b * hs]
                        } else {
                            &scratch.norm[..b * hs]
                        };
                        let qkv_v = model.weights.matrix(attn_qkv)?;
                        gemm_view_pool(
                            &self.pool,
                            qkv_v,
                            b,
                            in_x,
                            &scratch.act_q[..b * hs],
                            &scratch.act_sc[..b * (hs / 32)],
                            &scratch.act_sum[..b * (hs / 32)],
                            &mut scratch.qkv[..b * qkv_dim],
                        );
                        let gate_v = model.weights.matrix(attn_gate)?;
                        gemm_view_pool(
                            &self.pool,
                            gate_v,
                            b,
                            in_x,
                            &scratch.act_q[..b * hs],
                            &scratch.act_sc[..b * (hs / 32)],
                            &scratch.act_sum[..b * (hs / 32)],
                            &mut scratch.z[..b * inner],
                        );

                        let snap = scratch.dn_snaps[l].as_mut().unwrap();
                        snap.qkv_tail[..(b - 1) * qkv_dim]
                            .copy_from_slice(&scratch.qkv[qkv_dim..b * qkv_dim]);
                        snap.alpha_tail[..(b - 1) * n_vh]
                            .copy_from_slice(&scratch.alpha[n_vh..b * n_vh]);
                        snap.beta_tail[..(b - 1) * n_vh]
                            .copy_from_slice(&scratch.beta[n_vh..b * n_vh]);

                        for t in 0..b {
                            deltanet_step_cpu(
                                cfg,
                                dn,
                                ssm_conv1d,
                                ssm_a,
                                ssm_dt_bias,
                                ssm_norm,
                                &scratch.qkv[t * qkv_dim..(t + 1) * qkv_dim],
                                &scratch.alpha[t * n_vh..(t + 1) * n_vh],
                                &scratch.beta[t * n_vh..(t + 1) * n_vh],
                                Some(&scratch.z[t * inner..(t + 1) * inner]),
                                &mut self.conv_out,
                                Some(&mut scratch.ssm_y[t * inner..(t + 1) * inner]),
                            );
                            if t == 0 {
                                snap.conv_t0.copy_from_slice(&dn.conv_hist);
                                snap.s_t0.copy_from_slice(&dn.s_mat);
                            }
                        }

                        prep_act_rot_batch(
                            &scratch.ssm_y[..b * inner],
                            b,
                            inner,
                            *out_had,
                            &mut scratch.rot,
                            &mut scratch.act_q,
                            &mut scratch.act_sc,
                            &mut scratch.act_sum,
                        );
                        let out_x = if *out_had > 0 {
                            &scratch.rot[..b * inner]
                        } else {
                            &scratch.ssm_y[..b * inner]
                        };
                        let out_v = model.weights.matrix(ssm_out)?;
                        gemm_view_pool(
                            &self.pool,
                            out_v,
                            b,
                            out_x,
                            &scratch.act_q[..b * inner],
                            &scratch.act_sc[..b * (inner / 32)],
                            &scratch.act_sum[..b * (inner / 32)],
                            &mut scratch.o[..b * hs],
                        );
                        for i in 0..b * hs {
                            scratch.h[i] += scratch.o[i];
                        }
                    }
                    (
                        LayerSpec::FullAttn {
                            attn_q,
                            attn_k,
                            attn_v,
                            in_had,
                            attn_o,
                            out_had,
                            q_norm,
                            k_norm,
                            sliding_window,
                            head_gate,
                        },
                        LayerState::FullAttn(kv),
                    ) => {
                        let (rot_dim, cur_half, cur_cos_b, cur_sin_b) = if *sliding_window > 0 {
                            (hd, half_s, sl_cos_b.as_slice(), sl_sin_b.as_slice())
                        } else {
                            (cfg.rotary_dim, half_r, cos_b.as_slice(), sin_b.as_slice())
                        };
                        prep_act_rot_batch(
                            &scratch.norm[..b * hs],
                            b,
                            hs,
                            *in_had,
                            &mut scratch.rot,
                            &mut scratch.act_q,
                            &mut scratch.act_sc,
                            &mut scratch.act_sum,
                        );
                        let in_x = if *in_had > 0 {
                            &scratch.rot[..b * hs]
                        } else {
                            &scratch.norm[..b * hs]
                        };
                        let q_rows = cfg.attn_q_rows();
                        let q_v = model.weights.matrix(attn_q)?;
                        gemm_view_pool(
                            &self.pool,
                            q_v,
                            b,
                            in_x,
                            &scratch.act_q[..b * hs],
                            &scratch.act_sc[..b * (hs / 32)],
                            &scratch.act_sum[..b * (hs / 32)],
                            &mut scratch.q_gate[..b * q_rows],
                        );
                        let k_v = model.weights.matrix(attn_k)?;
                        gemm_view_pool(
                            &self.pool,
                            k_v,
                            b,
                            in_x,
                            &scratch.act_q[..b * hs],
                            &scratch.act_sc[..b * (hs / 32)],
                            &scratch.act_sum[..b * (hs / 32)],
                            &mut scratch.k[..b * kv_dim],
                        );
                        let v_v = model.weights.matrix(attn_v)?;
                        gemm_view_pool(
                            &self.pool,
                            v_v,
                            b,
                            in_x,
                            &scratch.act_q[..b * hs],
                            &scratch.act_sc[..b * (hs / 32)],
                            &scratch.act_sum[..b * (hs / 32)],
                            &mut scratch.v[..b * kv_dim],
                        );

                        let scale = cfg.attention_scale;
                        let gqa = n_heads / n_kv;
                        for t in 0..b {
                            let pos = start_pos + t;
                            let cos = &cur_cos_b[t * cur_half..(t + 1) * cur_half];
                            let sin = &cur_sin_b[t * cur_half..(t + 1) * cur_half];
                            if let Some(hg_w) = head_gate.as_deref() {
                                f32_gemv(
                                    hg_w,
                                    n_heads,
                                    hs,
                                    &scratch.norm[t * hs..(t + 1) * hs],
                                    &mut scratch.head_gate[..n_heads],
                                );
                            }
                            for head in 0..n_heads {
                                let q_src = if cfg.gated_attention {
                                    let base = t * q_rows + head * hd * 2;
                                    let g_src = &scratch.q_gate[base + hd..base + 2 * hd];
                                    scratch.gate_attn[t * q_dim + head * hd..t * q_dim + (head + 1) * hd]
                                        .copy_from_slice(g_src);
                                    &scratch.q_gate[base..base + hd]
                                } else {
                                    &scratch.q_gate[t * q_rows + head * hd..t * q_rows + (head + 1) * hd]
                                };
                                if let Some(qn) = q_norm.as_deref() {
                                    rmsnorm(q_src, qn, eps, &mut head_tmp);
                                } else {
                                    head_tmp.copy_from_slice(q_src);
                                }
                                apply_partial_rope(&mut head_tmp, rot_dim, cos, sin);
                                scratch.q[t * q_dim + head * hd..t * q_dim + (head + 1) * hd]
                                    .copy_from_slice(&head_tmp);
                            }
                            for head in 0..n_kv {
                                let kh = &mut scratch.k[t * kv_dim + head * hd..t * kv_dim + (head + 1) * hd];
                                if let Some(kn) = k_norm.as_deref() {
                                    rmsnorm(kh, kn, eps, &mut head_tmp);
                                    apply_partial_rope(&mut head_tmp, rot_dim, cos, sin);
                                    kh.copy_from_slice(&head_tmp);
                                } else {
                                    apply_partial_rope(kh, rot_dim, cos, sin);
                                }
                            }
                            let kv_off = pos * kv.kv_dim;
                            kv.k[kv_off..kv_off + kv.kv_dim]
                                .copy_from_slice(&scratch.k[t * kv_dim..(t + 1) * kv_dim]);
                            kv.v[kv_off..kv_off + kv.kv_dim]
                                .copy_from_slice(&scratch.v[t * kv_dim..(t + 1) * kv_dim]);

                            let seq_len = pos + 1;
                            let t_start = if *sliding_window > 0 {
                                seq_len.saturating_sub(*sliding_window)
                            } else {
                                0
                            };
                            for head in 0..n_heads {
                                let kvh = head / gqa;
                                let qh = &scratch.q[t * q_dim + head * hd..t * q_dim + (head + 1) * hd];
                                let mut max_s = f32::NEG_INFINITY;
                                for s_i in t_start..seq_len {
                                    let kh = &kv.k[s_i * kv.kv_dim + kvh * hd..s_i * kv.kv_dim + (kvh + 1) * hd];
                                    let mut dot = 0.0f32;
                                    for d in 0..hd {
                                        dot += qh[d] * kh[d];
                                    }
                                    let sc = dot * scale;
                                    self.scores[s_i] = sc;
                                    if sc > max_s {
                                        max_s = sc;
                                    }
                                }
                                let mut sum_exp = 0.0f32;
                                for s_i in t_start..seq_len {
                                    let e = (self.scores[s_i] - max_s).exp();
                                    self.scores[s_i] = e;
                                    sum_exp += e;
                                }
                                let inv_sum = 1.0 / sum_exp;
                                let oh = &mut scratch.attn_out[t * q_dim + head * hd..t * q_dim + (head + 1) * hd];
                                oh.fill(0.0);
                                for s_i in t_start..seq_len {
                                    let w = self.scores[s_i] * inv_sum;
                                    let vh = &kv.v[s_i * kv.kv_dim + kvh * hd..s_i * kv.kv_dim + (kvh + 1) * hd];
                                    for d in 0..hd {
                                        oh[d] += w * vh[d];
                                    }
                                }
                                if cfg.gated_attention {
                                    let gh = &scratch.gate_attn[t * q_dim + head * hd..t * q_dim + (head + 1) * hd];
                                    for d in 0..hd {
                                        oh[d] *= sigmoid(gh[d]);
                                    }
                                } else if head_gate.is_some() {
                                    let g = sigmoid(scratch.head_gate[head]);
                                    for d in 0..hd {
                                        oh[d] *= g;
                                    }
                                }
                            }
                        }

                        prep_act_rot_batch(
                            &scratch.attn_out[..b * q_dim],
                            b,
                            q_dim,
                            *out_had,
                            &mut scratch.rot,
                            &mut scratch.act_q,
                            &mut scratch.act_sc,
                            &mut scratch.act_sum,
                        );
                        let o_x = if *out_had > 0 {
                            &scratch.rot[..b * q_dim]
                        } else {
                            &scratch.attn_out[..b * q_dim]
                        };
                        let o_v = model.weights.matrix(attn_o)?;
                        gemm_view_pool(
                            &self.pool,
                            o_v,
                            b,
                            o_x,
                            &scratch.act_q[..b * q_dim],
                            &scratch.act_sc[..b * (q_dim / 32)],
                            &scratch.act_sum[..b * (q_dim / 32)],
                            &mut scratch.o[..b * hs],
                        );
                        if let Some(pn) = layer.post_op_norm.as_deref() {
                            for t in 0..b {
                                rmsnorm(&scratch.o[t * hs..(t + 1) * hs], pn, eps, &mut scratch.post_norm[..hs]);
                                for i in 0..hs {
                                    scratch.h[t * hs + i] += scratch.post_norm[i];
                                }
                            }
                        } else {
                            for i in 0..b * hs {
                                scratch.h[i] += scratch.o[i];
                            }
                        }
                    }
                    (
                        LayerSpec::ShortConv {
                            in_proj,
                            in_had,
                            out_proj,
                            out_had,
                            conv_w,
                            kernel,
                        },
                        LayerState::ShortConv(sc),
                    ) => {
                        prep_act_rot_batch(
                            &scratch.norm[..b * hs],
                            b,
                            hs,
                            *in_had,
                            &mut scratch.rot,
                            &mut scratch.act_q,
                            &mut scratch.act_sc,
                            &mut scratch.act_sum,
                        );
                        let in_x = if *in_had > 0 {
                            &scratch.rot[..b * hs]
                        } else {
                            &scratch.norm[..b * hs]
                        };
                        let in_v = model.weights.matrix(in_proj)?;
                        gemm_view_pool(
                            &self.pool,
                            in_v,
                            b,
                            in_x,
                            &scratch.act_q[..b * hs],
                            &scratch.act_sc[..b * (hs / 32)],
                            &scratch.act_sum[..b * (hs / 32)],
                            &mut scratch.sc_bcx[..b * 3 * hs],
                        );
                        let snap = scratch.sc_snaps[l].as_mut().expect("ShortConv snap");
                        snap.hist_pre.copy_from_slice(&sc.hist);
                        for t in 0..b {
                            shortconv_step_cpu(
                                hs,
                                *kernel,
                                conv_w,
                                &mut sc.hist,
                                &scratch.sc_bcx[t * 3 * hs..(t + 1) * 3 * hs],
                                &mut scratch.sc_y[t * hs..(t + 1) * hs],
                                Some(&mut snap.u_batch[t * hs..(t + 1) * hs]),
                            );
                        }
                        prep_act_rot_batch(
                            &scratch.sc_y[..b * hs],
                            b,
                            hs,
                            *out_had,
                            &mut scratch.rot,
                            &mut scratch.act_q,
                            &mut scratch.act_sc,
                            &mut scratch.act_sum,
                        );
                        let out_x = if *out_had > 0 {
                            &scratch.rot[..b * hs]
                        } else {
                            &scratch.sc_y[..b * hs]
                        };
                        let out_v = model.weights.matrix(out_proj)?;
                        gemm_view_pool(
                            &self.pool,
                            out_v,
                            b,
                            out_x,
                            &scratch.act_q[..b * hs],
                            &scratch.act_sc[..b * (hs / 32)],
                            &scratch.act_sum[..b * (hs / 32)],
                            &mut scratch.o[..b * hs],
                        );
                        if let Some(pn) = layer.post_op_norm.as_deref() {
                            for t in 0..b {
                                rmsnorm(&scratch.o[t * hs..(t + 1) * hs], pn, eps, &mut scratch.post_norm[..hs]);
                                for i in 0..hs {
                                    scratch.h[t * hs + i] += scratch.post_norm[i];
                                }
                            }
                        } else {
                            for i in 0..b * hs {
                                scratch.h[i] += scratch.o[i];
                            }
                        }
                    }
                    _ => unreachable!(),
                }

                // 3. FFN (Dense SwiGLU or MoE) + residual
                for t in 0..b {
                    rmsnorm(
                        &scratch.h[t * hs..(t + 1) * hs],
                        &layer.post_attn_norm,
                        eps,
                        &mut scratch.norm[t * hs..(t + 1) * hs],
                    );
                }
                match &layer.ffn {
                    FfnSpec::Dense {
                        ffn_gate,
                        ffn_up,
                        gate_up_had,
                        ffn_down,
                        down_had,
                    } => {
                        prep_act_rot_batch(
                            &scratch.norm[..b * hs],
                            b,
                            hs,
                            *gate_up_had,
                            &mut scratch.rot,
                            &mut scratch.act_q,
                            &mut scratch.act_sc,
                            &mut scratch.act_sum,
                        );
                        let mlp_in_x = if *gate_up_had > 0 {
                            &scratch.rot[..b * hs]
                        } else {
                            &scratch.norm[..b * hs]
                        };
                        let gate_v = model.weights.matrix(ffn_gate)?;
                        gemm_view_pool(
                            &self.pool,
                            gate_v,
                            b,
                            mlp_in_x,
                            &scratch.act_q[..b * hs],
                            &scratch.act_sc[..b * (hs / 32)],
                            &scratch.act_sum[..b * (hs / 32)],
                            &mut scratch.mlp_gate[..b * inter],
                        );
                        let up_v = model.weights.matrix(ffn_up)?;
                        gemm_view_pool(
                            &self.pool,
                            up_v,
                            b,
                            mlp_in_x,
                            &scratch.act_q[..b * hs],
                            &scratch.act_sc[..b * (hs / 32)],
                            &scratch.act_sum[..b * (hs / 32)],
                            &mut scratch.mlp_up[..b * inter],
                        );
                        for i in 0..b * inter {
                            scratch.mlp_gate[i] = silu(scratch.mlp_gate[i]) * scratch.mlp_up[i];
                        }
                        prep_act_rot_batch(
                            &scratch.mlp_gate[..b * inter],
                            b,
                            inter,
                            *down_had,
                            &mut scratch.rot,
                            &mut scratch.act_q,
                            &mut scratch.act_sc,
                            &mut scratch.act_sum,
                        );
                        let down_x = if *down_had > 0 {
                            &scratch.rot[..b * inter]
                        } else {
                            &scratch.mlp_gate[..b * inter]
                        };
                        let down_v = model.weights.matrix(ffn_down)?;
                        gemm_view_pool(
                            &self.pool,
                            down_v,
                            b,
                            down_x,
                            &scratch.act_q[..b * inter],
                            &scratch.act_sc[..b * (inter / 32)],
                            &scratch.act_sum[..b * (inter / 32)],
                            &mut scratch.mlp_down[..b * hs],
                        );
                        if let Some(pn) = layer.post_ffn_norm.as_deref() {
                            for t in 0..b {
                                rmsnorm(&scratch.mlp_down[t * hs..(t + 1) * hs], pn, eps, &mut scratch.post_norm[..hs]);
                                for i in 0..hs {
                                    scratch.h[t * hs + i] += scratch.post_norm[i];
                                }
                            }
                        } else {
                            for i in 0..b * hs {
                                scratch.h[i] += scratch.mlp_down[i];
                            }
                        }
                    }
                    FfnSpec::Moe {
                        router_w,
                        router_bias,
                        exps_gate_up_had,
                        experts,
                        shared,
                    } => {
                        let moe = cfg.moe.as_ref().expect("MoE layer requires cfg.moe");
                        prep_act_rot_batch(
                            &scratch.norm[..b * hs],
                            b,
                            hs,
                            *exps_gate_up_had,
                            &mut scratch.rot,
                            &mut scratch.act_q,
                            &mut scratch.act_sc,
                            &mut scratch.act_sum,
                        );
                        let ng_hs = hs / 32;
                        for t in 0..b {
                            let x_norm = &scratch.norm[t * hs..(t + 1) * hs];
                            route_moe_sigmoid_topk(
                                router_w,
                                router_bias,
                                moe,
                                x_norm,
                                &mut scratch.router_logits,
                                &mut scratch.selected,
                            );
                            let exp_in_x = if *exps_gate_up_had > 0 {
                                &scratch.rot[t * hs..(t + 1) * hs]
                            } else {
                                x_norm
                            };
                            let out_t = &mut scratch.moe_out[t * hs..(t + 1) * hs];
                            out_t.fill(0.0);
                            match experts {
                                MoeExpertsSpec::ThreeD {
                                    gate_exps,
                                    up_exps,
                                    down_exps,
                                    down_had,
                                } => {
                                    run_moe_experts_view_parallel(
                                        &self.pool,
                                        &model.weights,
                                        gate_exps,
                                        up_exps,
                                        down_exps,
                                        *down_had,
                                        &scratch.selected,
                                        exp_in_x,
                                        &scratch.act_q[t * hs..(t + 1) * hs],
                                        &scratch.act_sc[t * ng_hs..(t + 1) * ng_hs],
                                        &scratch.act_sum[t * ng_hs..(t + 1) * ng_hs],
                                        moe.expert_intermediate,
                                        hs,
                                        &mut scratch.expert_outs,
                                        out_t,
                                    )?;
                                }
                                MoeExpertsSpec::AegonPacked => {
                                    crate::qwen4_moe::run_aegon_moe_experts_parallel(
                                        &self.pool,
                                        &model.weights,
                                        l,
                                        *exps_gate_up_had,
                                        &scratch.selected,
                                        &scratch.act_q[t * hs..(t + 1) * hs],
                                        &scratch.act_sc[t * ng_hs..(t + 1) * ng_hs],
                                        &scratch.act_sum[t * ng_hs..(t + 1) * ng_hs],
                                        moe.expert_intermediate,
                                        hs,
                                        &mut scratch.expert_outs,
                                        out_t,
                                    )?;
                                }
                            }
                        }
                        if let Some(sh) = shared {
                            let sh_inter = moe.shared_intermediate;
                            if sh.gate_up_had != *exps_gate_up_had {
                                prep_act_rot_batch(
                                    &scratch.norm[..b * hs],
                                    b,
                                    hs,
                                    sh.gate_up_had,
                                    &mut scratch.rot,
                                    &mut scratch.act_q,
                                    &mut scratch.act_sc,
                                    &mut scratch.act_sum,
                                );
                            }
                            let sh_in_x = if sh.gate_up_had > 0 {
                                &scratch.rot[..b * hs]
                            } else {
                                &scratch.norm[..b * hs]
                            };
                            let sg_v = model.weights.matrix(&sh.gate)?;
                            gemm_view_pool(
                                &self.pool,
                                sg_v,
                                b,
                                sh_in_x,
                                &scratch.act_q[..b * hs],
                                &scratch.act_sc[..b * ng_hs],
                                &scratch.act_sum[..b * ng_hs],
                                &mut scratch.mlp_gate[..b * sh_inter],
                            );
                            let su_v = model.weights.matrix(&sh.up)?;
                            gemm_view_pool(
                                &self.pool,
                                su_v,
                                b,
                                sh_in_x,
                                &scratch.act_q[..b * hs],
                                &scratch.act_sc[..b * ng_hs],
                                &scratch.act_sum[..b * ng_hs],
                                &mut scratch.mlp_up[..b * sh_inter],
                            );
                            for i in 0..b * sh_inter {
                                scratch.mlp_gate[i] = silu(scratch.mlp_gate[i]) * scratch.mlp_up[i];
                            }
                            prep_act_rot_batch(
                                &scratch.mlp_gate[..b * sh_inter],
                                b,
                                sh_inter,
                                sh.down_had,
                                &mut scratch.rot,
                                &mut scratch.act_q,
                                &mut scratch.act_sc,
                                &mut scratch.act_sum,
                            );
                            let sh_down_x = if sh.down_had > 0 {
                                &scratch.rot[..b * sh_inter]
                            } else {
                                &scratch.mlp_gate[..b * sh_inter]
                            };
                            let sd_v = model.weights.matrix(&sh.down)?;
                            gemm_view_pool(
                                &self.pool,
                                sd_v,
                                b,
                                sh_down_x,
                                &scratch.act_q[..b * sh_inter],
                                &scratch.act_sc[..b * (sh_inter / 32)],
                                &scratch.act_sum[..b * (sh_inter / 32)],
                                &mut scratch.mlp_down[..b * hs],
                            );
                            for i in 0..b * hs {
                                scratch.moe_out[i] += scratch.mlp_down[i];
                            }
                        }
                        if let Some(pn) = layer.post_ffn_norm.as_deref() {
                            for t in 0..b {
                                rmsnorm(&scratch.moe_out[t * hs..(t + 1) * hs], pn, eps, &mut scratch.post_norm[..hs]);
                                for i in 0..hs {
                                    scratch.h[t * hs + i] += scratch.post_norm[i];
                                }
                            }
                        } else {
                            for i in 0..b * hs {
                                scratch.h[i] += scratch.moe_out[i];
                            }
                        }
                    }
                }

                if let Some(slot) = self.aux_layer_slot[l] {
                    let aux_dim = self.aux_hidden_layers.len() * hs;
                    for t in 0..b {
                        self.verify_aux_hidden_buf
                            [t * aux_dim + slot * hs..t * aux_dim + (slot + 1) * hs]
                            .copy_from_slice(&scratch.h[t * hs..(t + 1) * hs]);
                    }
                }
            }
            self.verify_aux_hidden_rows = if self.aux_hidden_layers.is_empty() { 0 } else { b };

            // 4. Final RMSNorm + LM Head
            for t in 0..b {
                rmsnorm(
                    &scratch.h[t * hs..(t + 1) * hs],
                    &model.final_norm,
                    eps,
                    &mut scratch.norm[t * hs..(t + 1) * hs],
                );
            }
            self.verify_hidden_buf[..b * hs].copy_from_slice(&scratch.norm[..b * hs]);
            self.verify_hidden_rows = b;
            self.norm_buf.copy_from_slice(&scratch.norm[(b - 1) * hs..b * hs]);
            self.h.copy_from_slice(&scratch.h[(b - 1) * hs..b * hs]);

            prep_act_rot_batch(
                &scratch.norm[..b * hs],
                b,
                hs,
                0,
                &mut scratch.rot,
                &mut scratch.act_q,
                &mut scratch.act_sc,
                &mut scratch.act_sum,
            );
            let lm_v = model.weights.matrix(&model.lm_head_name)?;
            gemm_view_pool(
                &self.pool,
                lm_v,
                b,
                &scratch.norm[..b * hs],
                &scratch.act_q[..b * hs],
                &scratch.act_sc[..b * (hs / 32)],
                &scratch.act_sum[..b * (hs / 32)],
                &mut scratch.logits[..b * vocab],
            );
            for t in 0..b {
                out_logits[t].copy_from_slice(&scratch.logits[t * vocab..(t + 1) * vocab]);
            }
            self.logits.copy_from_slice(&out_logits[b - 1]);
            self.logits_valid = true;
            self.pos = start_pos + b;
            self.verify_start_pos = start_pos;
            self.verify_last_batch_len = b;
            Ok(())
        })();

        self.verify_scratch = Some(scratch);
        res
    }

    /// Commit `keep_tokens` (`1..=batch_len`) from the last `forward_verify_batch`, restoring
    /// DeltaNet recurrent states (via O(1) swap with post-`t=0` snapshot + replay of `keep_tokens-1`
    /// steps) when `keep_tokens < batch_len`.
    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        if batch_len == 0 || batch_len != self.verify_last_batch_len {
            return Err(format!(
                "Qwen35CpuSession::commit_verify: batch_len {batch_len} != last {}",
                self.verify_last_batch_len
            ));
        }
        if keep_tokens == 0 || keep_tokens > batch_len {
            return Err(format!(
                "Qwen35CpuSession::commit_verify: keep_tokens {keep_tokens} out of 1..={batch_len}"
            ));
        }
        if keep_tokens < batch_len {
            let model = Arc::clone(&self.model);
            let cfg = &model.cfg;
            let qkv_dim = cfg.ssm_qkv_dim();
            let n_vh = cfg.ssm_num_v_heads;
            if let Some(scratch) = &mut self.verify_scratch {
                let hs = cfg.hidden_size;
                for l in 0..cfg.num_hidden_layers {
                    if let (
                        LayerSpec::DeltaNet {
                            ssm_conv1d,
                            ssm_a,
                            ssm_dt_bias,
                            ssm_norm,
                            ..
                        },
                        LayerState::DeltaNet(dn),
                        Some(snap),
                    ) = (&model.layers[l].spec, &mut self.states[l], &mut scratch.dn_snaps[l])
                    {
                        std::mem::swap(&mut dn.conv_hist, &mut snap.conv_t0);
                        std::mem::swap(&mut dn.s_mat, &mut snap.s_t0);
                        for t_tail in 0..(keep_tokens - 1) {
                            deltanet_step_cpu(
                                cfg,
                                dn,
                                ssm_conv1d,
                                ssm_a,
                                ssm_dt_bias,
                                ssm_norm,
                                &snap.qkv_tail[t_tail * qkv_dim..(t_tail + 1) * qkv_dim],
                                &snap.alpha_tail[t_tail * n_vh..(t_tail + 1) * n_vh],
                                &snap.beta_tail[t_tail * n_vh..(t_tail + 1) * n_vh],
                                None,
                                &mut self.conv_out,
                                None,
                            );
                        }
                    } else if let (
                        LayerSpec::ShortConv { kernel, .. },
                        LayerState::ShortConv(sc),
                        Some(snap),
                    ) = (&model.layers[l].spec, &mut self.states[l], &scratch.sc_snaps[l])
                    {
                        let hist_len = kernel - 1;
                        sc.hist.copy_from_slice(&snap.hist_pre);
                        for t in 0..keep_tokens {
                            if hist_len > 1 {
                                sc.hist.copy_within(hs..hist_len * hs, 0);
                            }
                            if hist_len >= 1 {
                                sc.hist[(hist_len - 1) * hs..hist_len * hs]
                                    .copy_from_slice(&snap.u_batch[t * hs..(t + 1) * hs]);
                            }
                        }
                    }
                }
            }
        }
        self.pos = self.verify_start_pos + keep_tokens;
        self.verify_last_batch_len = 0;
        Ok(())
    }
}

impl KvStateHandoff for Qwen35CpuSession {
    fn handoff_arch(&self) -> &'static str {
        "qwen35"
    }

    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let kv_dim = n_kv * hd;
        let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let sc_conv_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let pos = self.pos;

        out.arch.clear();
        out.arch.push_str("qwen35");
        out.pos = pos;
        out.rope_delta = self.rope_delta;
        out.layers.clear();
        out.layers.reserve(cfg.num_hidden_layers);

        for (l, st) in self.states.iter().enumerate() {
            match st {
                LayerState::FullAttn(kv) => {
                    let is_sliding = cfg.layer_kind(l) == DenseLayerKind::SlidingAttn;
                    let cap = if is_sliding { sw } else { self.max_ctx };
                    let mut layer = KvLayerF16::new(n_kv, hd, cap, is_sliding);
                    for p in layer.live_range(pos) {
                        let sbase = p * kv_dim;
                        let slot = layer.slot(p);
                        for h in 0..n_kv {
                            let dbase = layer.offset(h, slot);
                            let ks = &kv.k[sbase + h * hd..sbase + (h + 1) * hd];
                            let vs = &kv.v[sbase + h * hd..sbase + (h + 1) * hd];
                            for d in 0..hd {
                                layer.k[dbase + d] = f32_to_f16_fast(ks[d]);
                                layer.v[dbase + d] = f32_to_f16_fast(vs[d]);
                            }
                        }
                    }
                    out.layers.push(HandoffLayerState::Kv(layer));
                }
                LayerState::DeltaNet(dn) => {
                    debug_assert_eq!(dn.conv_hist.len(), conv_len);
                    debug_assert_eq!(dn.s_mat.len(), s_len);
                    out.layers.push(HandoffLayerState::Recurrent(RecurrentLayerState {
                        conv: dn.conv_hist.clone(),
                        s: dn.s_mat.clone(),
                    }));
                }
                LayerState::ShortConv(sc) => {
                    debug_assert_eq!(sc.hist.len(), sc_conv_len);
                    out.layers.push(HandoffLayerState::Recurrent(RecurrentLayerState {
                        conv: sc.hist.clone(),
                        s: Vec::new(),
                    }));
                }
            }
        }

        if self.logits_valid {
            out.logits.resize(self.logits.len(), 0.0);
            out.logits.copy_from_slice(&self.logits);
        } else {
            out.logits.clear();
        }
        Ok(())
    }

    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        if st.arch != "qwen35" {
            return Err(format!("handoff arch mismatch: expected \"qwen35\", got {:?}", st.arch));
        }
        if st.pos > self.max_ctx {
            return Err(format!("handoff pos {} exceeds CPU session max_ctx {}", st.pos, self.max_ctx));
        }
        if (st.pos as i64) + st.rope_delta < 0 {
            return Err(format!(
                "handoff pos {} + rope_delta {} is negative",
                st.pos, st.rope_delta
            ));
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
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let kv_dim = n_kv * hd;
        let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let sc_conv_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);

        for (l, ls) in st.layers.iter().enumerate() {
            match cfg.layer_kind(l) {
                DenseLayerKind::FullAttn => {
                    let HandoffLayerState::Kv(kv) = ls else {
                        return Err(format!("handoff layer {l}: expected LayerState::Kv"));
                    };
                    if kv.n_kv != n_kv || kv.head_dim != hd || kv.sliding || st.pos > kv.cap {
                        return Err(format!(
                            "handoff layer {l}: incompatible KV metadata (n_kv={} hd={} cap={} sliding={})",
                            kv.n_kv, kv.head_dim, kv.cap, kv.sliding
                        ));
                    }
                    let expected = kv.n_kv * kv.cap * kv.head_dim;
                    if kv.k.len() != expected || kv.v.len() != expected {
                        return Err(format!("handoff layer {l}: kv buffer len mismatch"));
                    }
                }
                DenseLayerKind::SlidingAttn => {
                    let HandoffLayerState::Kv(kv) = ls else {
                        return Err(format!("handoff layer {l}: expected LayerState::Kv (sliding)"));
                    };
                    let cap_ok = if kv.sliding {
                        kv.cap >= sw
                    } else {
                        st.pos <= kv.cap
                    };
                    if kv.n_kv != n_kv || kv.head_dim != hd || !cap_ok {
                        return Err(format!(
                            "handoff layer {l}: incompatible sliding KV metadata (n_kv={} hd={} cap={} sliding={} sw={sw})",
                            kv.n_kv, kv.head_dim, kv.cap, kv.sliding
                        ));
                    }
                    let expected = kv.n_kv * kv.cap * kv.head_dim;
                    if kv.k.len() != expected || kv.v.len() != expected {
                        return Err(format!("handoff layer {l}: sliding kv buffer len mismatch"));
                    }
                }
                DenseLayerKind::ShortConv => {
                    let HandoffLayerState::Recurrent(r) = ls else {
                        return Err(format!("handoff layer {l}: expected LayerState::Recurrent (ShortConv)"));
                    };
                    if r.conv.len() != sc_conv_len || !r.s.is_empty() {
                        return Err(format!(
                            "handoff layer {l}: ShortConv state mismatch (conv={} expected {sc_conv_len}, s={})",
                            r.conv.len(),
                            r.s.len()
                        ));
                    }
                }
                DenseLayerKind::DeltaNet => {
                    let HandoffLayerState::Recurrent(r) = ls else {
                        return Err(format!("handoff layer {l}: expected LayerState::Recurrent"));
                    };
                    if r.conv.len() != conv_len || r.s.len() != s_len {
                        return Err(format!("handoff layer {l}: DeltaNet len mismatch"));
                    }
                }
            }
        }

        for (dst_slot, src_slot) in self.states.iter_mut().zip(st.layers.iter()) {
            match (dst_slot, src_slot) {
                (LayerState::FullAttn(dst), HandoffLayerState::Kv(src)) => {
                    for p in src.live_range(st.pos) {
                        let dbase = p * kv_dim;
                        let slot = src.slot(p);
                        for h in 0..n_kv {
                            let sbase = src.offset(h, slot);
                            let kd = &mut dst.k[dbase + h * hd..dbase + (h + 1) * hd];
                            let vd = &mut dst.v[dbase + h * hd..dbase + (h + 1) * hd];
                            for d in 0..hd {
                                kd[d] = f16_to_f32(src.k[sbase + d]);
                                vd[d] = f16_to_f32(src.v[sbase + d]);
                            }
                        }
                    }
                }
                (LayerState::DeltaNet(dst), HandoffLayerState::Recurrent(src)) => {
                    dst.conv_hist.copy_from_slice(&src.conv);
                    dst.s_mat.copy_from_slice(&src.s);
                }
                (LayerState::ShortConv(dst), HandoffLayerState::Recurrent(src)) => {
                    dst.hist.copy_from_slice(&src.conv);
                }
                _ => unreachable!(),
            }
        }

        self.pos = st.pos;
        self.rope_delta = st.rope_delta;
        if st.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::{q4_g32_scales_offset, q4_g32_total_bytes, q4_row_stride_bytes, quantize_row_packed_q4_g32, quantize_row_q4_g32};

    fn make_q4_soa(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let sc_off = q4_g32_scales_offset(rows, cols);
        let total = q4_g32_total_bytes(rows, cols);
        let mut out = vec![0u8; total];
        let q_stride = cols / 2;
        let ng = cols / 32;
        let s_stride = ng * 2;
        let mut f32_row = vec![0.0f32; cols];
        let mut sc = vec![0u16; ng];
        for r in 0..rows {
            for c in 0..cols {
                f32_row[c] = ((((r * 31 + c * 17 + seed) % 29) as f32) - 14.0) * 0.03;
            }
            quantize_row_q4_g32(
                &f32_row,
                &mut out[r * q_stride..(r + 1) * q_stride],
                &mut sc,
            );
            let dst_sc = &mut out[sc_off + r * s_stride..sc_off + (r + 1) * s_stride];
            for (g, &h) in sc.iter().enumerate() {
                dst_sc[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        out
    }

    fn make_q4_rowpacked(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let stride = q4_row_stride_bytes(cols);
        let mut out = vec![0u8; rows * stride];
        let mut f32_row = vec![0.0f32; cols];
        for r in 0..rows {
            for c in 0..cols {
                f32_row[c] = ((((r * 13 + c * 7 + seed) % 23) as f32) - 11.0) * 0.04;
            }
            quantize_row_packed_q4_g32(&f32_row, &mut out[r * stride..(r + 1) * stride]);
        }
        out
    }

    fn make_f32_vec(n: usize, val: f32) -> Vec<u8> {
        (0..n).flat_map(|_| val.to_le_bytes()).collect()
    }

    fn write_tiny_gqa_aegon(
        path: &std::path::Path,
        qk_norm: bool,
        gated_attention: bool,
        attention_scale: f32,
        tie_word_embeddings: bool,
    ) {
        let vocab = 32usize;
        let hs = 64usize;
        let inter = 128usize;
        let n_layers = 2usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let hd = 16usize;
        let cfg = Qwen35Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: inter,
            num_hidden_layers: n_layers,
            full_attention_interval: 1,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim: hd,
            rotary_dim: hd,
            mrope_sections: Qwen35Config::default_mrope_sections(hd),
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings,
            eos_token_ids: vec![1],
            qk_norm,
            gated_attention,
            attention_scale,
            moe: None,
            conv_mix: None,
        };
        let dummy_tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: std::collections::HashMap::new(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelGpt2,
        };
        let mut wr = AegonWriter::create(
            path,
            ArchId::GqaDense,
            &cfg.to_json_bytes(),
            &dummy_tok.to_bytes(),
        )
        .unwrap();
        wr.add_tensor(
            "token_embd.weight",
            DType::Q4G32,
            &[vocab as u64, hs as u64],
            &make_q4_rowpacked(vocab, hs, 1),
        )
        .unwrap();
        if !tie_word_embeddings {
            wr.add_tensor(
                "output.weight",
                DType::Q4G32,
                &[vocab as u64, hs as u64],
                &make_q4_soa(vocab, hs, 2),
            )
            .unwrap();
        }
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
            .unwrap();

        let q_rows = cfg.attn_q_rows();
        let kv_dim = n_kv * hd;
        let q_dim = n_heads * hd;
        for l in 0..n_layers {
            let p = format!("blk.{l}");
            wr.add_tensor(&format!("{p}.attn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
                .unwrap();
            wr.add_tensor(&format!("{p}.post_attention_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
                .unwrap();
            wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[q_rows as u64, hs as u64], &make_q4_soa(q_rows, hs, 10 + l))
                .unwrap();
            wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &make_q4_soa(kv_dim, hs, 20 + l))
                .unwrap();
            wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &make_q4_soa(kv_dim, hs, 30 + l))
                .unwrap();
            wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], &make_q4_soa(hs, q_dim, 40 + l))
                .unwrap();
            if qk_norm {
                wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[hd as u64], &make_f32_vec(hd, 1.0))
                    .unwrap();
                wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[hd as u64], &make_f32_vec(hd, 1.0))
                    .unwrap();
            }
            wr.add_tensor(&format!("{p}.ffn_gate.weight"), DType::Q4G32, &[inter as u64, hs as u64], &make_q4_soa(inter, hs, 50 + l))
                .unwrap();
            wr.add_tensor(&format!("{p}.ffn_up.weight"), DType::Q4G32, &[inter as u64, hs as u64], &make_q4_soa(inter, hs, 60 + l))
                .unwrap();
            wr.add_tensor(&format!("{p}.ffn_down.weight"), DType::Q4G32, &[hs as u64, inter as u64], &make_q4_soa(hs, inter, 70 + l))
                .unwrap();
        }
        wr.finish().unwrap();
    }

    #[test]
    fn gqa_dense_all_flag_combos_verify_batch_and_handoff() {
        let combos = [
            (false, false, 1.0 / 16.0, false),
            (false, true, 0.25, false),
            (true, false, 1.0 / 16.0, true),
            (true, true, 0.25, false),
        ];
        for (idx, &(qk_norm, gated, scale, tie)) in combos.iter().enumerate() {
            let path = std::env::temp_dir().join(format!(
                "aegon_cpu_gqa_combo_{idx}_{}.aegon",
                std::process::id()
            ));
            write_tiny_gqa_aegon(&path, qk_norm, gated, scale, tie);
            let ws = WeightSource::open(&path).unwrap();
            let model = Arc::new(Qwen35CpuModel::load(ws).unwrap());
            let _ = std::fs::remove_file(&path);

            let prefix = [3u32, 7, 11];
            let batch = [5u32, 9, 13, 17];

            for b in 1..=4 {
                let mut seq = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
                let mut bat = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
                seq.prefill_tokens(&prefix).unwrap();
                bat.prefill_tokens(&prefix).unwrap();

                let mut seq_logits = Vec::new();
                for &tok in &batch[..b] {
                    seq.forward_token(tok, true).unwrap();
                    seq_logits.push(seq.logits.clone());
                }

                let mut bat_logits = Vec::new();
                bat.forward_verify_batch(&batch[..b], &mut bat_logits).unwrap();
                for t in 0..b {
                    let a: Vec<u32> = seq_logits[t].iter().map(|v| v.to_bits()).collect();
                    let c: Vec<u32> = bat_logits[t].iter().map(|v| v.to_bits()).collect();
                    assert_eq!(a, c, "combo={idx} B={b} row={t} logits mismatch");
                }

                // KV layer views exist for every layer
                for l in 0..model.cfg.num_hidden_layers {
                    let kv = bat.kv_layer_view(l).expect("full attn layer must expose KV view");
                    assert_eq!(kv.kv_len, prefix.len() + b);
                }

                // Handoff export -> import works with ssm_* == 0
                let mut hs = HandoffState::default();
                bat.export_state(&mut hs).unwrap();
                let mut dst = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
                dst.import_state(&hs).unwrap();
                assert_eq!(dst.pos, bat.pos);
                dst.forward_token(2, true).unwrap();
                bat.forward_token(2, true).unwrap();
                // f16 KV handoff preserves logit direction and argmax
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&x, &y) in dst.logits.iter().zip(bat.logits.iter()) {
                    dot += (x as f64) * (y as f64);
                    na += (x as f64) * (x as f64);
                    nb += (y as f64) * (y as f64);
                }
                let cos = dot / (na * nb).sqrt();
                assert!(cos > 0.999, "combo={idx} handoff cos={cos}");
                let argmax = |v: &[f32]| {
                    v.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0
                };
                assert_eq!(argmax(&dst.logits), argmax(&bat.logits), "combo={idx} handoff argmax");
            }
        }
    }

    #[test]
    fn moe_router_bias_only_for_choice_and_lower_index_ties() {
        let moe = MoeFfnConfig {
            num_experts: 5,
            top_k: 2,
            expert_intermediate: 32,
            shared_intermediate: 0,
            first_moe_layer: 0,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        };
        let hs = 4usize;
        let x = [1.0f32, 0.0, 0.0, 0.0];
        // Logits = first column of router_w: [-1.0, 1.0, 0.5, 0.0, -2.0]
        // Sigmoids: s0=0.2689, s1=0.7311, s2=0.6225, s3=0.5, s4=0.1192
        // Without bias, top-2 would be (1, 2). Give expert 4 a huge bias (+2.0) so choice picks (4, 1),
        // while weights MUST still use raw sigmoids s4 and s1 (NOT s4 + bias!).
        let mut router_w = vec![0.0f32; 5 * hs];
        let logits_col = [-1.0f32, 1.0, 0.5, 0.0, -2.0];
        for (e, &v) in logits_col.iter().enumerate() {
            router_w[e * hs] = v;
        }
        let bias = [0.0f32, 0.0, 0.0, 0.0, 2.0];
        let mut logits_buf = vec![0.0f32; 5];
        let mut sel = Vec::new();
        route_moe_sigmoid_topk(&router_w, &bias, &moe, &x, &mut logits_buf, &mut sel);
        assert_eq!(sel.len(), 2);
        assert_eq!(sel[0].0, 4);
        assert_eq!(sel[1].0, 1);
        let s4 = sigmoid(-2.0);
        let s1 = sigmoid(1.0);
        let denom = s4 + s1 + 1e-20;
        let exp_w4 = (s4 / denom) * 3.66;
        let exp_w1 = (s1 / denom) * 3.66;
        assert!((sel[0].1 - exp_w4).abs() < 1e-6, "got {} expected {}", sel[0].1, exp_w4);
        assert!((sel[1].1 - exp_w1).abs() < 1e-6, "got {} expected {}", sel[1].1, exp_w1);
        // Crucial: even though expert 4 had higher choice score, its weight is strictly smaller than expert 1!
        assert!(sel[0].1 < sel[1].1);

        // Exact ties: all logits identical (0.0) and biases identical (including -0.0 vs +0.0)
        // Lower indices (0, 1, 2) must win in ascending index order.
        let moe_tie = MoeFfnConfig {
            num_experts: 6,
            top_k: 3,
            expert_intermediate: 32,
            shared_intermediate: 0,
            first_moe_layer: 0,
            routed_scaling: 2.0,
            norm_eps: 1e-20,
        };
        let zero_w = vec![0.0f32; 6 * hs];
        let tie_bias = [-0.0f32, 0.0, -0.0, 0.0, 0.0, 0.0];
        let mut tie_logits = vec![0.0f32; 6];
        route_moe_sigmoid_topk(&zero_w, &tie_bias, &moe_tie, &x, &mut tie_logits, &mut sel);
        assert_eq!(sel.iter().map(|&(e, _)| e).collect::<Vec<_>>(), vec![0, 1, 2]);
        for &(_, w) in &sel {
            assert!((w - 2.0 / 3.0).abs() < 1e-6);
        }
    }

    #[derive(Clone, Copy)]
    enum SynthExpFmt {
        MixedQ4Q3,
        RotatedQ2,
        Bf16,
    }

    fn write_tiny_moe_aegon(
        path: &std::path::Path,
        fmt: SynthExpFmt,
        num_experts: usize,
        top_k: usize,
        exp_inter: usize,
        shared_inter: usize,
        first_moe_layer: usize,
        num_layers: usize,
    ) {
        use aegon_core::quant::{
            fwht_inplace, q2_g32_scales_offset, q2_g32_total_bytes, q3_g32_hi1_offset,
            q3_g32_scales_offset, q3_g32_total_bytes, quantize_row_q2_g32_mse, quantize_row_q3_g32,
        };
        use aegon_core::weights::aegon_expert_matrix_stride;

        let hs = 64usize;
        let dense_inter = 128usize;
        let vocab = 32usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let hd = 16usize;
        let moe = MoeFfnConfig {
            num_experts,
            top_k,
            expert_intermediate: exp_inter,
            shared_intermediate: shared_inter,
            first_moe_layer,
            routed_scaling: 3.66,
            norm_eps: 1e-20,
        };
        let cfg = Qwen35Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: dense_inter,
            num_hidden_layers: num_layers,
            full_attention_interval: 1,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim: hd,
            rotary_dim: hd,
            mrope_sections: Qwen35Config::default_mrope_sections(hd),
            rope_theta: 5_000_000.0,
            rms_norm_eps: 1e-6,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
            qk_norm: false,
            gated_attention: true,
            attention_scale: Qwen35Config::default_attention_scale(hd),
            moe: Some(moe),
            conv_mix: None,
        };
        let dummy_tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: std::collections::HashMap::new(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelGpt2,
        };
        let mut wr = AegonWriter::create(
            path,
            ArchId::GqaDense,
            &cfg.to_json_bytes(),
            &dummy_tok.to_bytes(),
        )
        .unwrap();

        let make_bf16_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for r in 0..rows {
                for c in 0..cols {
                    let v = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
                    let bf = (v.to_bits() >> 16) as u16;
                    out.extend_from_slice(&bf.to_le_bytes());
                }
            }
            out
        };
        let make_q3_soa = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let total = q3_g32_total_bytes(rows, cols);
            let mut out = vec![0u8; total];
            let mut row = vec![0.0f32; cols];
            let mut sc = vec![0u16; cols / 32];
            for r in 0..rows {
                for c in 0..cols {
                    row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
                }
                let lo2_s = cols / 4;
                let hi1_s = cols / 8;
                let sc_s = (cols / 32) * 2;
                let (lo2_p, rest) = out.split_at_mut(hi1_off);
                let (hi1_p, sc_p) = rest.split_at_mut(sc_off - hi1_off);
                quantize_row_q3_g32(
                    &row,
                    &mut lo2_p[r * lo2_s..(r + 1) * lo2_s],
                    &mut hi1_p[r * hi1_s..(r + 1) * hi1_s],
                    &mut sc,
                );
                for (g, &h) in sc.iter().enumerate() {
                    sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            out
        };
        let make_q2_rot = |rows: usize, cols: usize, seed: usize, had: u32| -> Vec<u8> {
            let sc_off = q2_g32_scales_offset(rows, cols);
            let total = q2_g32_total_bytes(rows, cols);
            let mut out = vec![0u8; total];
            let mut row = vec![0.0f32; cols];
            let mut sc = vec![0u16; cols / 32];
            let q_s = cols / 4;
            let sc_s = (cols / 32) * 2;
            for r in 0..rows {
                for c in 0..cols {
                    row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
                }
                if had > 0 {
                    fwht_inplace(&mut row, had);
                }
                let (q_p, sc_p) = out.split_at_mut(sc_off);
                quantize_row_q2_g32_mse(&row, &mut q_p[r * q_s..(r + 1) * q_s], &mut sc);
                for (g, &h) in sc.iter().enumerate() {
                    sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            out
        };

        let is_bf16 = matches!(fmt, SynthExpFmt::Bf16);
        let add_2d = |wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, seed: usize| {
            if is_bf16 {
                wr.add_tensor(name, DType::BF16, &[rows as u64, cols as u64], &make_bf16_mat(rows, cols, seed))
                    .unwrap();
            } else {
                wr.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &make_q4_soa(rows, cols, seed))
                    .unwrap();
            }
        };

        if is_bf16 {
            wr.add_tensor("token_embd.weight", DType::BF16, &[vocab as u64, hs as u64], &make_bf16_mat(vocab, hs, 1))
                .unwrap();
        } else {
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &make_q4_rowpacked(vocab, hs, 1))
                .unwrap();
        }
        add_2d(&mut wr, "output.weight", vocab, hs, 2);
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
            .unwrap();

        let q_rows = cfg.attn_q_rows();
        let kv_dim = n_kv * hd;
        let q_dim = n_heads * hd;
        for l in 0..num_layers {
            let p = format!("blk.{l}");
            wr.add_tensor(&format!("{p}.attn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
                .unwrap();
            wr.add_tensor(&format!("{p}.post_attention_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0))
                .unwrap();
            add_2d(&mut wr, &format!("{p}.attn_q.weight"), q_rows, hs, 10 + l);
            add_2d(&mut wr, &format!("{p}.attn_k.weight"), kv_dim, hs, 20 + l);
            add_2d(&mut wr, &format!("{p}.attn_v.weight"), kv_dim, hs, 30 + l);
            add_2d(&mut wr, &format!("{p}.attn_output.weight"), hs, q_dim, 40 + l);

            if !cfg.is_moe_layer(l) {
                add_2d(&mut wr, &format!("{p}.ffn_gate.weight"), dense_inter, hs, 50 + l);
                add_2d(&mut wr, &format!("{p}.ffn_up.weight"), dense_inter, hs, 60 + l);
                add_2d(&mut wr, &format!("{p}.ffn_down.weight"), hs, dense_inter, 70 + l);
            } else {
                let mut rw = Vec::with_capacity(num_experts * hs * 4);
                for i in 0..num_experts * hs {
                    let v = (((i * 11 + l * 29) % 23) as f32 - 11.0) * 0.02;
                    rw.extend_from_slice(&v.to_le_bytes());
                }
                wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[num_experts as u64, hs as u64], &rw)
                    .unwrap();
                let mut rb = Vec::with_capacity(num_experts * 4);
                for e in 0..num_experts {
                    let v = ((e as f32) - (num_experts as f32) * 0.5) * 0.03;
                    rb.extend_from_slice(&v.to_le_bytes());
                }
                wr.add_tensor(&format!("{p}.exp_probs_b.bias"), DType::F32, &[num_experts as u64], &rb)
                    .unwrap();
                if shared_inter > 0 {
                    add_2d(&mut wr, &format!("{p}.ffn_gate_shexp.weight"), shared_inter, hs, 80 + l);
                    add_2d(&mut wr, &format!("{p}.ffn_up_shexp.weight"), shared_inter, hs, 90 + l);
                    add_2d(&mut wr, &format!("{p}.ffn_down_shexp.weight"), hs, shared_inter, 100 + l);
                }

                let (edt, had) = match fmt {
                    SynthExpFmt::Bf16 => (DType::BF16, 0u32),
                    SynthExpFmt::RotatedQ2 => (DType::Q2G32, 6u32),
                    SynthExpFmt::MixedQ4Q3 => {
                        if l == first_moe_layer {
                            (DType::Q4G32, 0u32)
                        } else {
                            (DType::Q3G32, 0u32)
                        }
                    }
                };
                for (suffix, rows, cols, base_seed) in [
                    ("ffn_gate_exps.weight", exp_inter, hs, 200usize),
                    ("ffn_up_exps.weight", exp_inter, hs, 400usize),
                    ("ffn_down_exps.weight", hs, exp_inter, 600usize),
                ] {
                    let stride = aegon_expert_matrix_stride(edt, rows, cols).unwrap();
                    let mut blob = vec![0u8; num_experts * stride];
                    for e in 0..num_experts {
                        let mat = match edt {
                            DType::BF16 => make_bf16_mat(rows, cols, base_seed + l * 32 + e),
                            DType::Q4G32 => make_q4_soa(rows, cols, base_seed + l * 32 + e),
                            DType::Q3G32 => make_q3_soa(rows, cols, base_seed + l * 32 + e),
                            DType::Q2G32 => make_q2_rot(rows, cols, base_seed + l * 32 + e, had),
                            _ => unreachable!(),
                        };
                        blob[e * stride..e * stride + mat.len()].copy_from_slice(&mat);
                    }
                    wr.add_tensor_with_flags(
                        &format!("{p}.{suffix}"),
                        edt,
                        &[num_experts as u64, rows as u64, cols as u64],
                        had,
                        &blob,
                    )
                    .unwrap();
                }
            }
        }
        wr.finish().unwrap();
    }

    #[test]
    fn moe_ffn_verify_batch_bit_exact_across_formats_and_shapes() {
        // 1) Mixed Q4+Q3 experts with shared expert (MiniCPM5-like: layer 0 dense, layer 1 Q4 MoE, layer 2 Q3 MoE)
        // 2) Rotated Q2_G32 experts with NO shared expert (LFM2.5-like: 8 experts, top-4, shared=0)
        // 3) BF16 MoE with shared expert
        let cases = [
            ("mixed_q4q3", SynthExpFmt::MixedQ4Q3, 6usize, 2usize, 64usize, 64usize, 1usize, 3usize),
            ("rot_q2_noshared", SynthExpFmt::RotatedQ2, 8usize, 4usize, 64usize, 0usize, 0usize, 2usize),
            ("bf16_moe", SynthExpFmt::Bf16, 6usize, 2usize, 64usize, 64usize, 1usize, 3usize),
        ];

        let prefix = [3u32, 7, 11];
        let batch = [5u32, 9, 13, 17];
        for (tag, fmt, n_exp, top_k, exp_inter, sh_inter, first_moe, n_layers) in cases {
            let path = std::env::temp_dir().join(format!(
                "aegon_cpu_moe_{tag}_{}.aegon",
                std::process::id()
            ));
            write_tiny_moe_aegon(&path, fmt, n_exp, top_k, exp_inter, sh_inter, first_moe, n_layers);
            let ws = WeightSource::open(&path).unwrap();
            let model = Arc::new(Qwen35CpuModel::load(ws).unwrap());
            let _ = std::fs::remove_file(&path);

            // Thread-count invariance (1 vs 4 threads)
            let mut s1 = Qwen35CpuSession::new(Arc::clone(&model), 32, 1);
            let mut s4 = Qwen35CpuSession::new(Arc::clone(&model), 32, 4);
            s1.prefill_tokens(&prefix).unwrap();
            s4.prefill_tokens(&prefix).unwrap();
            let b1: Vec<u32> = s1.logits.iter().map(|v| v.to_bits()).collect();
            let b4: Vec<u32> = s4.logits.iter().map(|v| v.to_bits()).collect();
            assert_eq!(b1, b4, "{tag}: 1-thread vs 4-thread logits must be bit-identical");

            // Verify B=1..=4 bit-exact against sequential forward_token + commit_verify rollback
            for b in 1..=4 {
                let mut seq = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
                let mut bat = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
                seq.prefill_tokens(&prefix).unwrap();
                bat.prefill_tokens(&prefix).unwrap();

                let mut seq_logits = Vec::new();
                for &tok in &batch[..b] {
                    seq.forward_token(tok, true).unwrap();
                    seq_logits.push(seq.logits.clone());
                }

                let mut bat_logits = Vec::new();
                bat.forward_verify_batch(&batch[..b], &mut bat_logits).unwrap();
                for t in 0..b {
                    let a: Vec<u32> = seq_logits[t].iter().map(|v| v.to_bits()).collect();
                    let c: Vec<u32> = bat_logits[t].iter().map(|v| v.to_bits()).collect();
                    assert_eq!(a, c, "{tag}: B={b} row={t} verify logits mismatch");
                }
                if b >= 2 {
                    bat.commit_verify(b, 1).unwrap();
                    assert_eq!(bat.pos, prefix.len() + 1);
                    let mut seq_after = Qwen35CpuSession::new(Arc::clone(&model), 32, 2);
                    seq_after.prefill_tokens(&prefix).unwrap();
                    seq_after.forward_token(batch[0], false).unwrap();
                    seq_after.forward_token(2, true).unwrap();
                    bat.forward_token(2, true).unwrap();
                    let a: Vec<u32> = seq_after.logits.iter().map(|v| v.to_bits()).collect();
                    let c: Vec<u32> = bat.logits.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(a, c, "{tag}: B={b} post-commit_verify(keep=1) mismatch");
                }
            }
        }
    }

    #[test]
    fn shortconv_step_matches_causal_depthwise_reference() {
        let hs = 4usize;
        let k = 7usize;
        let conv_w: Vec<f32> = (0..hs * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let seq_len = 10usize;
        let mut hist = vec![0.0f32; (k - 1) * hs];
        let mut u_hist_all: Vec<Vec<f32>> = Vec::new();
        let mut y_out = vec![0.0f32; hs];
        for t in 0..seq_len {
            let bcx: Vec<f32> = (0..3 * hs)
                .map(|i| (((t * 7 + i * 3) % 13) as f32 - 6.0) * 0.15)
                .collect();
            let u_cur: Vec<f32> = (0..hs).map(|d| bcx[d] * bcx[2 * hs + d]).collect();
            u_hist_all.push(u_cur);

            shortconv_step_cpu(hs, k, &conv_w, &mut hist, &bcx, &mut y_out, None);

            // Direct causal depthwise reference: c_t[d] = sum_{j=0..k-1} w[d][j] * u_{t-(k-1)+j}[d]
            for d in 0..hs {
                let mut acc = 0.0f32;
                for j in 0..k {
                    let src_t = (t as isize) - ((k - 1) as isize) + (j as isize);
                    let u_val = if src_t >= 0 { u_hist_all[src_t as usize][d] } else { 0.0 };
                    acc += conv_w[d * k + j] * u_val;
                }
                let want = bcx[hs + d] * acc;
                assert!(
                    (y_out[d] - want).abs() < 1e-6,
                    "t={t} d={d} got={} want={want}",
                    y_out[d]
                );
            }
        }
    }

    #[test]
    fn lfm3_partial_rope_reorder_dot_product_equivalence() {
        // Verify official LFM3 zero-tail partial RoPE (pairs (d, d+64) for d<32, base 1e6, dim 128)
        // produces identical q.k dot products to Aegon's prefix partial RoPE (rotary_dim=64, theta=1000)
        // on head-reordered [0..32, 64..96, 32..64, 96..128] q and k.
        let hd = 128usize;
        let rdim = 64usize;
        let half = hd / 2;
        let r_half = rdim / 2;
        let mut perm = Vec::with_capacity(hd);
        perm.extend(0..r_half);
        perm.extend(half..half + r_half);
        perm.extend(r_half..half);
        perm.extend(half + r_half..hd);

        let q_orig: Vec<f32> = (0..hd).map(|i| ((i * 13 + 5) % 29) as f32 * 0.07 - 1.0).collect();
        let k_orig: Vec<f32> = (0..hd).map(|i| ((i * 17 + 11) % 31) as f32 * 0.06 - 0.9).collect();

        let lfm3_inv: Vec<f32> = (0..half)
            .map(|d| if d < r_half { 1.0 / (1_000_000.0f32).powf((2 * d) as f32 / hd as f32) } else { 0.0 })
            .collect();
        let aegon_inv: Vec<f32> = (0..r_half)
            .map(|d| 1.0 / (1000.0f32).powf((2 * d) as f32 / rdim as f32))
            .collect();

        for (pq, pk) in [(0usize, 0usize), (7, 3), (255, 19), (512, 300)] {
            // Official LFM3 zero-tail RoPE
            let mut q1 = q_orig.clone();
            let mut k1 = k_orig.clone();
            let cos_q1: Vec<f32> = lfm3_inv.iter().map(|&f| (pq as f32 * f).cos()).collect();
            let sin_q1: Vec<f32> = lfm3_inv.iter().map(|&f| (pq as f32 * f).sin()).collect();
            let cos_k1: Vec<f32> = lfm3_inv.iter().map(|&f| (pk as f32 * f).cos()).collect();
            let sin_k1: Vec<f32> = lfm3_inv.iter().map(|&f| (pk as f32 * f).sin()).collect();
            apply_partial_rope(&mut q1, hd, &cos_q1, &sin_q1);
            apply_partial_rope(&mut k1, hd, &cos_k1, &sin_k1);
            let dot_ref: f32 = q1.iter().zip(k1.iter()).map(|(a, b)| a * b).sum();

            // Aegon prefix RoPE on permuted q, k
            let mut q2: Vec<f32> = perm.iter().map(|&i| q_orig[i]).collect();
            let mut k2: Vec<f32> = perm.iter().map(|&i| k_orig[i]).collect();
            let cos_q2: Vec<f32> = aegon_inv.iter().map(|&f| (pq as f32 * f).cos()).collect();
            let sin_q2: Vec<f32> = aegon_inv.iter().map(|&f| (pq as f32 * f).sin()).collect();
            let cos_k2: Vec<f32> = aegon_inv.iter().map(|&f| (pk as f32 * f).cos()).collect();
            let sin_k2: Vec<f32> = aegon_inv.iter().map(|&f| (pk as f32 * f).sin()).collect();
            apply_partial_rope(&mut q2, rdim, &cos_q2, &sin_q2);
            apply_partial_rope(&mut k2, rdim, &cos_k2, &sin_k2);
            let dot_aegon: f32 = q2.iter().zip(k2.iter()).map(|(a, b)| a * b).sum();

            assert!(
                (dot_ref - dot_aegon).abs() < 1e-4,
                "pq={pq} pk={pk} dot_ref={dot_ref} dot_aegon={dot_aegon}"
            );
        }
    }

    #[test]
    fn conv_mix_lfm3_long_window_256_verify_rollback_and_handoff() {
        use aegon_core::config::ConvMixConfig;

        let hs = 64usize;
        let inter = 128usize;
        let vocab = 32usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let hd = 16usize;
        let conv_k = 7usize;
        let sw = 256usize;
        let kinds = vec![
            DenseLayerKind::ShortConv,
            DenseLayerKind::FullAttn,
            DenseLayerKind::SlidingAttn,
        ];
        let cfg = Qwen35Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: inter,
            num_hidden_layers: kinds.len(),
            full_attention_interval: 1,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim: hd,
            rotary_dim: 8,
            mrope_sections: Qwen35Config::default_mrope_sections(8),
            rope_theta: 1000.0,
            rms_norm_eps: 1e-5,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: true,
            eos_token_ids: vec![1],
            qk_norm: true,
            gated_attention: false,
            attention_scale: Qwen35Config::default_attention_scale(hd),
            moe: None,
            conv_mix: Some(ConvMixConfig {
                layer_kinds: kinds.clone(),
                conv_kernel: conv_k,
                sandwich_norm: true,
                head_gate: true,
                sliding_window: sw,
                sliding_rope_theta: 10000.0,
            }),
        };
        let dummy_tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: std::collections::HashMap::new(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
        };
        let path = std::env::temp_dir().join(format!(
            "aegon_cpu_lfm3_sw256_{}.aegon",
            std::process::id()
        ));
        let mut wr = AegonWriter::create(&path, ArchId::GqaDense, &cfg.to_json_bytes(), &dummy_tok.to_bytes()).unwrap();
        wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &make_q4_rowpacked(vocab, hs, 1)).unwrap();
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();

        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        for (l, &k) in kinds.iter().enumerate() {
            let p = format!("blk.{l}");
            wr.add_tensor(&format!("{p}.attn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
            wr.add_tensor(&format!("{p}.post_attention_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
            wr.add_tensor(&format!("{p}.post_op_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
            wr.add_tensor(&format!("{p}.post_ffn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
            if k == DenseLayerKind::ShortConv {
                wr.add_tensor(&format!("{p}.shortconv.in_proj.weight"), DType::Q4G32, &[(3 * hs) as u64, hs as u64], &make_q4_soa(3 * hs, hs, 10 + l)).unwrap();
                wr.add_tensor(&format!("{p}.shortconv.out_proj.weight"), DType::Q4G32, &[hs as u64, hs as u64], &make_q4_soa(hs, hs, 20 + l)).unwrap();
                let cw: Vec<u8> = (0..hs * conv_k).flat_map(|i| (((i % 7) as f32 - 3.0) * 0.1).to_le_bytes()).collect();
                wr.add_tensor(&format!("{p}.shortconv.conv.weight"), DType::F32, &[hs as u64, conv_k as u64], &cw).unwrap();
            } else {
                wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[q_dim as u64, hs as u64], &make_q4_soa(q_dim, hs, 30 + l)).unwrap();
                wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &make_q4_soa(kv_dim, hs, 40 + l)).unwrap();
                wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &make_q4_soa(kv_dim, hs, 50 + l)).unwrap();
                wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], &make_q4_soa(hs, q_dim, 60 + l)).unwrap();
                wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[hd as u64], &make_f32_vec(hd, 1.0)).unwrap();
                wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[hd as u64], &make_f32_vec(hd, 1.0)).unwrap();
                let hg: Vec<u8> = (0..n_heads * hs).flat_map(|i| (((i % 9) as f32 - 4.0) * 0.05).to_le_bytes()).collect();
                wr.add_tensor(&format!("{p}.attn_head_gate.weight"), DType::F32, &[n_heads as u64, hs as u64], &hg).unwrap();
            }
            wr.add_tensor(&format!("{p}.ffn_gate.weight"), DType::Q4G32, &[inter as u64, hs as u64], &make_q4_soa(inter, hs, 70 + l)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_up.weight"), DType::Q4G32, &[inter as u64, hs as u64], &make_q4_soa(inter, hs, 80 + l)).unwrap();
            wr.add_tensor(&format!("{p}.ffn_down.weight"), DType::Q4G32, &[hs as u64, inter as u64], &make_q4_soa(hs, inter, 90 + l)).unwrap();
        }
        wr.finish().unwrap();

        let ws = WeightSource::open(&path).unwrap();
        let model = Arc::new(Qwen35CpuModel::load(ws).unwrap());
        let _ = std::fs::remove_file(&path);

        // Prompt LONGER than the 256-token sliding window (265 tokens)
        let prefix: Vec<u32> = (0..265).map(|i| (i % vocab) as u32).collect();
        let batch = [5u32, 9, 13, 17];

        for b in 1..=4 {
            let mut seq = Qwen35CpuSession::new(Arc::clone(&model), 300, 2);
            let mut bat = Qwen35CpuSession::new(Arc::clone(&model), 300, 2);
            seq.prefill_tokens(&prefix).unwrap();
            bat.prefill_tokens(&prefix).unwrap();

            let mut seq_logits = Vec::new();
            for &tok in &batch[..b] {
                seq.forward_token(tok, true).unwrap();
                seq_logits.push(seq.logits.clone());
            }
            let mut bat_logits = Vec::new();
            bat.forward_verify_batch(&batch[..b], &mut bat_logits).unwrap();
            for t in 0..b {
                let a: Vec<u32> = seq_logits[t].iter().map(|v| v.to_bits()).collect();
                let c: Vec<u32> = bat_logits[t].iter().map(|v| v.to_bits()).collect();
                assert_eq!(a, c, "LFM3 sw=256 B={b} row={t} verify logits mismatch");
            }
            if b >= 2 {
                // Rollback to keep=2 (or 1 when b==2) and verify ShortConv + SlidingAttn stay bit-exact!
                let keep = if b >= 3 { 2 } else { 1 };
                bat.commit_verify(b, keep).unwrap();
                assert_eq!(bat.pos, prefix.len() + keep);
                let mut seq_after = Qwen35CpuSession::new(Arc::clone(&model), 300, 2);
                seq_after.prefill_tokens(&prefix).unwrap();
                for &tok in &batch[..keep] {
                    seq_after.forward_token(tok, false).unwrap();
                }
                seq_after.forward_token(3, true).unwrap();
                bat.forward_token(3, true).unwrap();
                let a: Vec<u32> = seq_after.logits.iter().map(|v| v.to_bits()).collect();
                let c: Vec<u32> = bat.logits.iter().map(|v| v.to_bits()).collect();
                assert_eq!(a, c, "LFM3 B={b} keep={keep} post-rollback mismatch");
            }
        }

        // State handoff after > 256 tokens: verify ShortConv (Recurrent with empty s) + SlidingAttn (ring cap 256)
        let mut src = Qwen35CpuSession::new(Arc::clone(&model), 300, 2);
        src.prefill_tokens(&prefix).unwrap();
        let mut hs_state = HandoffState::default();
        src.export_state(&mut hs_state).unwrap();
        match &hs_state.layers[0] {
            HandoffLayerState::Recurrent(r) => {
                assert_eq!(r.conv.len(), (conv_k - 1) * hs);
                assert!(r.s.is_empty());
            }
            other => panic!("expected ShortConv Recurrent state, got {other:?}"),
        }
        match &hs_state.layers[2] {
            HandoffLayerState::Kv(kv) => {
                assert!(kv.sliding && kv.cap == sw);
            }
            other => panic!("expected SlidingAttn Kv state, got {other:?}"),
        }
        let mut dst = Qwen35CpuSession::new(Arc::clone(&model), 300, 2);
        dst.import_state(&hs_state).unwrap();
        src.forward_token(4, true).unwrap();
        dst.forward_token(4, true).unwrap();
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in dst.logits.iter().zip(src.logits.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        let cos = dot / (na * nb).sqrt();
        assert!(cos > 0.999, "LFM3 handoff cos={cos}");
    }

    #[test]
    fn aux_hidden_tap_chunked_prefill_and_verify_b8_match_sequential() {
        use aegon_core::config::ConvMixConfig;
        use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenSink};

        struct RecordingSink {
            chunks: Vec<(usize, usize)>,
            aux: Vec<f32>,
        }
        impl AuxHiddenSink for RecordingSink {
            fn on_aux_chunk(
                &mut self,
                start_pos: usize,
                count: usize,
                chunk: AuxHiddenChunk<'_>,
            ) -> Result<(), String> {
                self.chunks.push((start_pos, count));
                match chunk {
                    AuxHiddenChunk::HostF32(sl) => {
                        self.aux.extend_from_slice(sl);
                        Ok(())
                    }
                    AuxHiddenChunk::DeviceBuffer { .. } => {
                        Err("CPU test expected HostF32".into())
                    }
                }
            }
        }

        let (hs, inter, nh, nkv, hd, vocab, conv_k) = (32, 64, 2, 1, 16, 16, 3);
        let layer_kinds = vec![
            DenseLayerKind::ShortConv,
            DenseLayerKind::FullAttn,
            DenseLayerKind::ShortConv,
            DenseLayerKind::FullAttn,
        ];
        let cfg = Qwen35Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: inter,
            num_hidden_layers: layer_kinds.len(),
            num_attention_heads: nh,
            num_key_value_heads: nkv,
            head_dim: hd,
            rotary_dim: hd,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            full_attention_interval: 1,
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
            attention_scale: 1.0 / (hd as f32).sqrt(),
            moe: None,
            conv_mix: Some(ConvMixConfig {
                layer_kinds: layer_kinds.clone(),
                conv_kernel: conv_k,
                sandwich_norm: false,
                head_gate: false,
                sliding_window: 0,
                sliding_rope_theta: 0.0,
            }),
        };

        let mut seed = 0x5151_7777u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.25
        };
        let mut mk = |n: usize| -> Vec<f32> { (0..n).map(|_| next_f()).collect() };
        let ones = |n: usize| -> Vec<f32> { vec![1.0f32; n] };
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        tensors.push(("token_embd.weight".into(), vec![vocab, hs], mk(vocab * hs)));
        tensors.push(("output_norm.weight".into(), vec![hs], ones(hs)));
        for (l, &k) in layer_kinds.iter().enumerate() {
            tensors.push((format!("blk.{l}.attn_norm.weight"), vec![hs], ones(hs)));
            tensors.push((format!("blk.{l}.post_attention_norm.weight"), vec![hs], ones(hs)));
            if k == DenseLayerKind::ShortConv {
                tensors.push((format!("blk.{l}.shortconv.in_proj.weight"), vec![3 * hs, hs], mk(3 * hs * hs)));
                tensors.push((format!("blk.{l}.shortconv.out_proj.weight"), vec![hs, hs], mk(hs * hs)));
                tensors.push((format!("blk.{l}.shortconv.conv.weight"), vec![hs, conv_k], mk(hs * conv_k)));
            } else {
                tensors.push((format!("blk.{l}.attn_q.weight"), vec![q_dim, hs], mk(q_dim * hs)));
                tensors.push((format!("blk.{l}.attn_k.weight"), vec![kv_dim, hs], mk(kv_dim * hs)));
                tensors.push((format!("blk.{l}.attn_v.weight"), vec![kv_dim, hs], mk(kv_dim * hs)));
                tensors.push((format!("blk.{l}.attn_output.weight"), vec![hs, q_dim], mk(hs * q_dim)));
                tensors.push((format!("blk.{l}.attn_q_norm.weight"), vec![hd], ones(hd)));
                tensors.push((format!("blk.{l}.attn_k_norm.weight"), vec![hd], ones(hd)));
            }
            tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![inter, hs], mk(inter * hs)));
            tensors.push((format!("blk.{l}.ffn_up.weight"), vec![inter, hs], mk(inter * hs)));
            tensors.push((format!("blk.{l}.ffn_down.weight"), vec![hs, inter], mk(hs * inter)));
        }

        let dummy_tok = aegon_core::tokenizer::AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 0,
            eos_id: 0,
            is_gpt2_byte_bpe: false,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
        };
        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_test_aux_tap_b8_{}.aegon",
            std::process::id()
        ));
        let mut w = aegon_core::format::AegonWriter::create(
            &tmp_path,
            aegon_core::format::ArchId::GqaDense,
            &cfg.to_json_bytes(),
            &dummy_tok.to_bytes(),
        )
        .unwrap();
        for (name, shape, data) in &tensors {
            let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let shape_u64: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
            w.add_tensor(name, aegon_core::format::DType::F32, &shape_u64, &raw)
                .unwrap();
        }
        w.finish().unwrap();
        let ws = WeightSource::open(&tmp_path).unwrap();
        let _ = std::fs::remove_file(&tmp_path);
        let model = Arc::new(Qwen35CpuModel::load(ws).unwrap());

        let tap_layers = [0usize, 2, 3];
        let aux_dim = tap_layers.len() * hs;
        let prompt: Vec<u32> = (0..140).map(|i| ((i * 7 + 3) % vocab) as u32).collect();

        // 1. Chunked prefill across 140 tokens (64 + 64 + 12) matches token-by-token aux tap bit-for-bit
        let mut pre = Qwen35CpuSession::new(Arc::clone(&model), 200, 2);
        pre.set_aux_hidden_layers(&tap_layers).unwrap();
        let mut sink = RecordingSink { chunks: Vec::new(), aux: Vec::new() };
        pre.prefill_tokens_with_aux(&prompt, Some(&mut sink)).unwrap();
        assert_eq!(sink.chunks, vec![(0, 64), (64, 64), (128, 12)]);
        assert_eq!(sink.aux.len(), prompt.len() * aux_dim);

        let mut seq = Qwen35CpuSession::new(Arc::clone(&model), 200, 2);
        seq.set_aux_hidden_layers(&tap_layers).unwrap();
        let mut seq_aux = Vec::with_capacity(prompt.len() * aux_dim);
        for (i, &t) in prompt.iter().enumerate() {
            seq.forward_token(t, i + 1 == prompt.len()).unwrap();
            seq_aux.extend_from_slice(seq.verify_aux_hidden(0));
        }
        assert_eq!(
            sink.aux.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            seq_aux.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "chunked prefill aux tap must match sequential bit-for-bit"
        );

        // 2. Verify B=1..=8 logits and verify_aux_hidden match sequential bit-for-bit
        let batch_toks: [u32; 8] = [1, 5, 2, 9, 3, 11, 4, 7];
        assert!(pre.can_speculative_verify(8));
        let mut bat_logits = Vec::new();
        pre.forward_verify_batch(&batch_toks, &mut bat_logits).unwrap();
        for (r, &t) in batch_toks.iter().enumerate() {
            seq.forward_token(t, true).unwrap();
            assert_eq!(
                bat_logits[r].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                seq.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "B=8 verify logits row {r} mismatch"
            );
            assert_eq!(
                pre.verify_aux_hidden(r).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                seq.verify_aux_hidden(0).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "B=8 verify aux hidden row {r} mismatch"
            );
        }

        // 3. Disabling aux tap clears buffers and returns empty slice
        pre.set_aux_hidden_layers(&[]).unwrap();
        assert!(pre.verify_aux_hidden(0).is_empty());
        assert!(pre.set_aux_hidden_layers(&[99]).is_err());
        assert!(pre.set_aux_hidden_layers(&[1, 1]).is_err());
    }

    #[test]
    fn gqa_dense_moe_packed_records_cpu_parity_with_3d_layout() {
        use aegon_core::config::{MoeFfnConfig, Qwen35Config};
        use aegon_core::format::{
            AegonWriter, ArchId, DType, EXPERT_ALIGN, ExpertDType, TENSOR_FLAG_EXPERT_ALIGN_4K,
            align_up, encode_expert_map_entry,
        };
        use aegon_core::quant::{
            fwht_inplace, q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset,
            q3_g32_scales_offset, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
            q4_row_stride_bytes, quantize_row_packed_q4_g32, quantize_row_q2_g64,
            quantize_row_q3_g32, quantize_row_q4_g32_mse,
        };
        use aegon_core::weights::aegon_expert_matrix_stride;

        let hs = 64usize;
        let dense_inter = 128usize;
        let exp_inter = 64usize;
        let shared_inter = 64usize;
        let num_experts = 6usize;
        let top_k = 2usize;
        let num_layers = 3usize;
        let first_moe_layer = 1usize;
        let vocab = 32usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let hd = 16usize;

        let cfg = Qwen35Config {
            num_hidden_layers: num_layers,
            hidden_size: hs,
            intermediate_size: dense_inter,
            vocab_size: vocab,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim: hd,
            rotary_dim: hd,
            mrope_sections: [0, 0, 0],
            rope_theta: 5_000_000.0,
            rms_norm_eps: 1e-6,
            full_attention_interval: 1,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
            qk_norm: false,
            gated_attention: true,
            attention_scale: (hd as f32).recip().sqrt(),
            conv_mix: None,
            moe: Some(MoeFfnConfig {
                num_experts,
                top_k,
                expert_intermediate: exp_inter,
                shared_intermediate: shared_inter,
                first_moe_layer,
                routed_scaling: 3.66,
                norm_eps: 1e-20,
            }),
        };

        let dummy_tok = aegon_core::tokenizer::AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: false,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
        };
        let tok_bytes = dummy_tok.to_bytes();
        let cfg_bytes = cfg.to_json_bytes();

        let make_f32_vec = |n: usize, val: f32| -> Vec<u8> {
            (0..n).flat_map(|_| val.to_le_bytes()).collect()
        };
        let make_q4_rp = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let rs = q4_row_stride_bytes(cols);
            let mut out = vec![0u8; rows * rs];
            let mut row = vec![0.0f32; cols];
            for r in 0..rows {
                for c in 0..cols {
                    row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
                }
                quantize_row_packed_q4_g32(&row, &mut out[r * rs..(r + 1) * rs]);
            }
            out
        };
        let quantize_mat = |dt: ExpertDType, rows: usize, cols: usize, seed: usize, had: u32| -> Vec<u8> {
            let mut row = vec![0.0f32; cols];
            match dt {
                ExpertDType::Q2G64 => {
                    let sc_off = q2_g64_scales_offset(rows, cols);
                    let mut out = vec![0u8; q2_g64_total_bytes(rows, cols)];
                    let mut sc = vec![0u16; cols / 64];
                    let q_s = cols / 4;
                    let sc_s = (cols / 64) * 2;
                    for r in 0..rows {
                        for c in 0..cols {
                            row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
                        }
                        if had > 0 { fwht_inplace(&mut row, had); }
                        let (q_p, sc_p) = out.split_at_mut(sc_off);
                        quantize_row_q2_g64(&row, &mut q_p[r * q_s..(r + 1) * q_s], &mut sc);
                        for (g, &h) in sc.iter().enumerate() {
                            sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                    out
                }
                ExpertDType::Q3G32 => {
                    let hi1_off = q3_g32_hi1_offset(rows, cols);
                    let sc_off = q3_g32_scales_offset(rows, cols);
                    let mut out = vec![0u8; q3_g32_total_bytes(rows, cols)];
                    let mut sc = vec![0u16; cols / 32];
                    let lo2_s = cols / 4;
                    let hi1_s = cols / 8;
                    let sc_s = (cols / 32) * 2;
                    for r in 0..rows {
                        for c in 0..cols {
                            row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
                        }
                        if had > 0 { fwht_inplace(&mut row, had); }
                        let (lo2_p, rest) = out.split_at_mut(hi1_off);
                        let (hi1_p, sc_p) = rest.split_at_mut(sc_off - hi1_off);
                        quantize_row_q3_g32(
                            &row,
                            &mut lo2_p[r * lo2_s..(r + 1) * lo2_s],
                            &mut hi1_p[r * hi1_s..(r + 1) * hi1_s],
                            &mut sc,
                        );
                        for (g, &h) in sc.iter().enumerate() {
                            sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                    out
                }
                ExpertDType::Q4G32 => {
                    let sc_off = q4_g32_scales_offset(rows, cols);
                    let mut out = vec![0u8; q4_g32_total_bytes(rows, cols)];
                    let mut sc = vec![0u16; cols / 32];
                    let q_s = cols / 2;
                    let sc_s = (cols / 32) * 2;
                    for r in 0..rows {
                        for c in 0..cols {
                            row[c] = (((r * 13 + c * 7 + seed * 19) % 31) as f32 - 15.0) * 0.015;
                        }
                        if had > 0 { fwht_inplace(&mut row, had); }
                        let (q_p, sc_p) = out.split_at_mut(sc_off);
                        quantize_row_q4_g32_mse(&row, &mut q_p[r * q_s..(r + 1) * q_s], &mut sc);
                        for (g, &h) in sc.iter().enumerate() {
                            sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                    out
                }
                ExpertDType::Q2G32 => unreachable!(),
            }
        };

        let write_trunk = |wr: &mut AegonWriter| {
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &make_q4_rp(vocab, hs, 1)).unwrap();
            wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, vocab, hs, 2, 0)).unwrap();
            wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
            let q_rows = cfg.attn_q_rows();
            let kv_dim = n_kv * hd;
            let q_dim = n_heads * hd;
            for l in 0..num_layers {
                let p = format!("blk.{l}");
                wr.add_tensor(&format!("{p}.attn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
                wr.add_tensor(&format!("{p}.post_attention_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
                wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[q_rows as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, q_rows, hs, 10 + l, 0)).unwrap();
                wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, kv_dim, hs, 20 + l, 0)).unwrap();
                wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, kv_dim, hs, 30 + l, 0)).unwrap();
                wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], &quantize_mat(ExpertDType::Q4G32, hs, q_dim, 40 + l, 0)).unwrap();
                if !cfg.is_moe_layer(l) {
                    wr.add_tensor(&format!("{p}.ffn_gate.weight"), DType::Q4G32, &[dense_inter as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, dense_inter, hs, 50 + l, 0)).unwrap();
                    wr.add_tensor(&format!("{p}.ffn_up.weight"), DType::Q4G32, &[dense_inter as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, dense_inter, hs, 60 + l, 0)).unwrap();
                    wr.add_tensor(&format!("{p}.ffn_down.weight"), DType::Q4G32, &[hs as u64, dense_inter as u64], &quantize_mat(ExpertDType::Q4G32, hs, dense_inter, 70 + l, 0)).unwrap();
                } else {
                    let rw: Vec<u8> = (0..num_experts * hs)
                        .flat_map(|i| ((((i * 11 + l * 29) % 23) as f32 - 11.0) * 0.02).to_le_bytes())
                        .collect();
                    let rb: Vec<u8> = (0..num_experts)
                        .flat_map(|e| (((e as f32) - (num_experts as f32) * 0.5) * 0.03).to_le_bytes())
                        .collect();
                    wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[num_experts as u64, hs as u64], &rw).unwrap();
                    wr.add_tensor(&format!("{p}.exp_probs_b.bias"), DType::F32, &[num_experts as u64], &rb).unwrap();
                    wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[shared_inter as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, shared_inter, hs, 80 + l, 0)).unwrap();
                    wr.add_tensor(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[shared_inter as u64, hs as u64], &quantize_mat(ExpertDType::Q4G32, shared_inter, hs, 90 + l, 0)).unwrap();
                    wr.add_tensor(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, shared_inter as u64], &quantize_mat(ExpertDType::Q4G32, hs, shared_inter, 100 + l, 0)).unwrap();
                }
            }
        };

        // 1. Homogeneous parity against 3D layout across Q2_G64, Q3_G32, Q4_G32 (both rotated had=6 and unrotated had=0)
        let prompt = [2u32, 7, 13, 5, 19];
        for (tag, edt, had) in [
            ("q2g64_rot", ExpertDType::Q2G64, 6u32),
            ("q2g64_unrot", ExpertDType::Q2G64, 0u32),
            ("q3g32_rot", ExpertDType::Q3G32, 6u32),
            ("q3g32_unrot", ExpertDType::Q3G32, 0u32),
            ("q4g32_unrot", ExpertDType::Q4G32, 0u32),
        ] {
            let p3d = std::env::temp_dir().join(format!("aegon_cpu_gqa_3d_{tag}_{}.aegon", std::process::id()));
            let ppk = std::env::temp_dir().join(format!("aegon_cpu_gqa_pk_{tag}_{}.aegon", std::process::id()));

            {
                let mut w3 = AegonWriter::create(&p3d, ArchId::GqaDense, &cfg_bytes, &tok_bytes).unwrap();
                let mut wp = AegonWriter::create(&ppk, ArchId::GqaDense, &cfg_bytes, &tok_bytes).unwrap();
                write_trunk(&mut w3);
                write_trunk(&mut wp);

                let g_stride = aegon_expert_matrix_stride(edt.dtype(), exp_inter, hs).unwrap();
                let d_stride = aegon_expert_matrix_stride(edt.dtype(), hs, exp_inter).unwrap();
                let rec_payload = edt.record_bytes(hs, exp_inter);
                let rec_stride = align_up(rec_payload as u64, EXPERT_ALIGN) as usize;

                for l in first_moe_layer..num_layers {
                    let p = format!("blk.{l}");
                    let mut g3 = vec![0u8; num_experts * g_stride];
                    let mut u3 = vec![0u8; num_experts * g_stride];
                    let mut d3 = vec![0u8; num_experts * d_stride];
                    let mut pk = vec![0u8; num_experts * rec_stride];
                    for e in 0..num_experts {
                        let gm = quantize_mat(edt, exp_inter, hs, 200 + l * 32 + e, had);
                        let um = quantize_mat(edt, exp_inter, hs, 400 + l * 32 + e, had);
                        let dm = quantize_mat(edt, hs, exp_inter, 600 + l * 32 + e, had);
                        g3[e * g_stride..e * g_stride + gm.len()].copy_from_slice(&gm);
                        u3[e * g_stride..e * g_stride + um.len()].copy_from_slice(&um);
                        d3[e * d_stride..e * d_stride + dm.len()].copy_from_slice(&dm);

                        let base = e * rec_stride;
                        pk[base..base + gm.len()].copy_from_slice(&gm);
                        pk[base + gm.len()..base + gm.len() + um.len()].copy_from_slice(&um);
                        pk[base + gm.len() + um.len()..base + rec_payload].copy_from_slice(&dm);
                    }
                    w3.add_tensor_with_flags(&format!("{p}.ffn_gate_exps.weight"), edt.dtype(), &[num_experts as u64, exp_inter as u64, hs as u64], had, &g3).unwrap();
                    w3.add_tensor_with_flags(&format!("{p}.ffn_up_exps.weight"), edt.dtype(), &[num_experts as u64, exp_inter as u64, hs as u64], had, &u3).unwrap();
                    w3.add_tensor_with_flags(&format!("{p}.ffn_down_exps.weight"), edt.dtype(), &[num_experts as u64, hs as u64, exp_inter as u64], had, &d3).unwrap();
                    wp.add_tensor_with_flags(&edt.tensor_name(l), edt.dtype(), &[num_experts as u64, rec_stride as u64], had | TENSOR_FLAG_EXPERT_ALIGN_4K, &pk).unwrap();
                }
                w3.finish().unwrap();
                wp.finish().unwrap();
            }

            let m3 = Arc::new(Qwen35CpuModel::load(WeightSource::open(&p3d).unwrap()).unwrap());
            let mp = Arc::new(Qwen35CpuModel::load(WeightSource::open(&ppk).unwrap()).unwrap());
            let _ = std::fs::remove_file(&p3d);
            let _ = std::fs::remove_file(&ppk);

            // Sequential decode parity
            let mut s3 = Qwen35CpuSession::new(Arc::clone(&m3), 64, 2);
            let mut sp = Qwen35CpuSession::new(Arc::clone(&mp), 64, 2);
            for (i, &t) in prompt.iter().enumerate() {
                let want = i + 1 == prompt.len();
                s3.forward_token(t, want).unwrap();
                sp.forward_token(t, want).unwrap();
            }
            assert!(sp.logits.iter().all(|v| v.is_finite()), "{tag}: non-finite decode logits");
            assert_eq!(
                sp.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                s3.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{tag}: packed-record decode logits diverged from 3D layout"
            );

            // Batched prefill parity
            let mut b3 = Qwen35CpuSession::new(Arc::clone(&m3), 64, 2);
            let mut bp = Qwen35CpuSession::new(Arc::clone(&mp), 64, 2);
            b3.prefill_tokens(&prompt).unwrap();
            bp.prefill_tokens(&prompt).unwrap();
            assert!(bp.logits.iter().all(|v| v.is_finite()), "{tag}: non-finite prefill logits");
            assert_eq!(
                bp.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b3.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{tag}: packed-record prefill logits diverged from 3D layout"
            );
        }

        // 2. Mixed layer (Q2_G64 + Q3_G32 + Q4_G32 with exps_map, layer 1 had=6, layer 2 had=0):
        //    decode and prefill must be finite and bit-identical to each other.
        let pmix = std::env::temp_dir().join(format!("aegon_cpu_gqa_mixed_{}.aegon", std::process::id()));
        {
            let mut wm = AegonWriter::create(&pmix, ArchId::GqaDense, &cfg_bytes, &tok_bytes).unwrap();
            write_trunk(&mut wm);
            let layer_fmts: [(usize, u32, [ExpertDType; 6]); 2] = [
                (1, 6, [ExpertDType::Q2G64, ExpertDType::Q3G32, ExpertDType::Q2G64, ExpertDType::Q4G32, ExpertDType::Q3G32, ExpertDType::Q2G64]),
                (2, 0, [ExpertDType::Q3G32, ExpertDType::Q2G64, ExpertDType::Q3G32, ExpertDType::Q2G64, ExpertDType::Q4G32, ExpertDType::Q3G32]),
            ];
            for (l, had, dts) in layer_fmts {
                let mut map_u16 = vec![0u16; num_experts];
                for fmt in [ExpertDType::Q2G64, ExpertDType::Q3G32, ExpertDType::Q4G32] {
                    let eids: Vec<usize> = dts.iter().enumerate().filter_map(|(e, &d)| (d == fmt).then_some(e)).collect();
                    if eids.is_empty() { continue; }
                    let rec_payload = fmt.record_bytes(hs, exp_inter);
                    let rec_stride = align_up(rec_payload as u64, EXPERT_ALIGN) as usize;
                    let mut blob = vec![0u8; eids.len() * rec_stride];
                    for (li, &e) in eids.iter().enumerate() {
                        map_u16[e] = encode_expert_map_entry(fmt, li).unwrap();
                        let gm = quantize_mat(fmt, exp_inter, hs, 200 + l * 32 + e, had);
                        let um = quantize_mat(fmt, exp_inter, hs, 400 + l * 32 + e, had);
                        let dm = quantize_mat(fmt, hs, exp_inter, 600 + l * 32 + e, had);
                        let base = li * rec_stride;
                        blob[base..base + gm.len()].copy_from_slice(&gm);
                        blob[base + gm.len()..base + gm.len() + um.len()].copy_from_slice(&um);
                        blob[base + gm.len() + um.len()..base + rec_payload].copy_from_slice(&dm);
                    }
                    wm.add_tensor_with_flags(&fmt.tensor_name(l), fmt.dtype(), &[eids.len() as u64, rec_stride as u64], had | TENSOR_FLAG_EXPERT_ALIGN_4K, &blob).unwrap();
                }
                let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
                wm.add_tensor(&format!("blk.{l}.exps_map"), DType::U16, &[num_experts as u64], &map_bytes).unwrap();
            }
            wm.finish().unwrap();
        }
        let mm = Arc::new(Qwen35CpuModel::load(WeightSource::open(&pmix).unwrap()).unwrap());
        let _ = std::fs::remove_file(&pmix);
        let mut s_seq = Qwen35CpuSession::new(Arc::clone(&mm), 64, 2);
        for (i, &t) in prompt.iter().enumerate() {
            s_seq.forward_token(t, i + 1 == prompt.len()).unwrap();
        }
        let mut s_pre = Qwen35CpuSession::new(Arc::clone(&mm), 64, 2);
        s_pre.prefill_tokens(&prompt).unwrap();
        assert!(s_seq.logits.iter().all(|v| v.is_finite()));
        assert_eq!(
            s_pre.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s_seq.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "mixed packed-record prefill vs decode logits mismatch"
        );
    }

    #[test]
    fn gqa_dense_moe_rotated_trunk_had64_and_packed_experts_cpu_parity() {
        use aegon_core::config::MoeFfnConfig;
        use aegon_core::format::{
            AegonWriter, ArchId, DType, EXPERT_ALIGN, ExpertDType, TENSOR_FLAG_EXPERT_ALIGN_4K,
            align_up, encode_expert_map_entry,
        };
        use aegon_core::quant::{
            fwht_inplace, q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset,
            q3_g32_scales_offset, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
            q4_row_stride_bytes, quantize_row_packed_q4_g32, quantize_row_q2_g64,
            quantize_row_q3_g32, quantize_row_q4_g32_mse,
        };

        let vocab = 64usize;
        let hs = 128usize;
        let dense_inter = 128usize;
        let exp_inter = 128usize;
        let shared_inter = 128usize;
        let num_experts = 6usize;
        let top_k = 2usize;
        let num_layers = 3usize; // L0 dense, L1..L2 MoE
        let first_moe_layer = 1usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let hd = 32usize;

        let cfg = Qwen35Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: dense_inter,
            num_hidden_layers: num_layers,
            full_attention_interval: 1,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim: hd,
            rotary_dim: hd,
            mrope_sections: Qwen35Config::default_mrope_sections(hd),
            rope_theta: 5_000_000.0,
            rms_norm_eps: 1e-6,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
            qk_norm: false,
            gated_attention: true,
            attention_scale: 1.0 / (hd as f32).sqrt(),
            moe: Some(MoeFfnConfig {
                num_experts,
                top_k,
                expert_intermediate: exp_inter,
                shared_intermediate: shared_inter,
                first_moe_layer,
                routed_scaling: 3.66,
                norm_eps: 1e-20,
            }),
            conv_mix: None,
        };
        let cfg_bytes = cfg.to_json_bytes();
        let mut tok_bytes = Vec::new();
        tok_bytes.extend_from_slice(b"AEGTOK1\0");
        tok_bytes.extend_from_slice(&(vocab as u32).to_le_bytes());
        tok_bytes.extend_from_slice(&0u32.to_le_bytes());
        tok_bytes.extend_from_slice(&0u32.to_le_bytes());
        tok_bytes.extend_from_slice(&1u32.to_le_bytes());
        tok_bytes.extend_from_slice(&1u32.to_le_bytes());
        for b in 0..256u32 {
            tok_bytes.extend_from_slice(&(b % vocab as u32).to_le_bytes());
        }
        for id in 0..vocab {
            let s = format!("t{id}");
            tok_bytes.extend_from_slice(&(s.len() as u16).to_le_bytes());
            tok_bytes.extend_from_slice(s.as_bytes());
        }
        tok_bytes.push(0);

        let make_f32_vec = |n: usize, val: f32| -> Vec<u8> {
            (0..n).flat_map(|_| val.to_le_bytes()).collect()
        };
        let hash_f32 = |seed: usize, r: usize, c: usize, scale: f32| -> f32 {
            let mut x = (seed as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (r as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            let u = ((x >> 40) as f32) / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };
        let make_q4_rp = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let rs = q4_row_stride_bytes(cols);
            let mut out = vec![0u8; rows * rs];
            let mut row = vec![0.0f32; cols];
            for r in 0..rows {
                for c in 0..cols {
                    row[c] = hash_f32(seed, r, c, 0.35);
                }
                quantize_row_packed_q4_g32(&row, &mut out[r * rs..(r + 1) * rs]);
            }
            out
        };
        let quantize_mat = |edt: ExpertDType, rows: usize, cols: usize, seed: usize, had: u32| -> Vec<u8> {
            let mut row = vec![0.0f32; cols];
            match edt {
                ExpertDType::Q2G64 => {
                    let sc_off = q2_g64_scales_offset(rows, cols);
                    let mut out = vec![0u8; q2_g64_total_bytes(rows, cols)];
                    let mut sc = vec![0u16; cols / 64];
                    let q_s = cols / 4;
                    let sc_s = (cols / 64) * 2;
                    for r in 0..rows {
                        for c in 0..cols {
                            row[c] = hash_f32(seed, r, c, 0.12);
                        }
                        if had > 0 { fwht_inplace(&mut row, had); }
                        let (q_p, sc_p) = out.split_at_mut(sc_off);
                        quantize_row_q2_g64(&row, &mut q_p[r * q_s..(r + 1) * q_s], &mut sc);
                        for (g, &h) in sc.iter().enumerate() {
                            sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                    out
                }
                ExpertDType::Q3G32 => {
                    let hi1_off = q3_g32_hi1_offset(rows, cols);
                    let sc_off = q3_g32_scales_offset(rows, cols);
                    let mut out = vec![0u8; q3_g32_total_bytes(rows, cols)];
                    let mut sc = vec![0u16; cols / 32];
                    let lo2_s = cols / 4;
                    let hi1_s = cols / 8;
                    let sc_s = (cols / 32) * 2;
                    for r in 0..rows {
                        for c in 0..cols {
                            row[c] = hash_f32(seed, r, c, 0.12);
                        }
                        if had > 0 { fwht_inplace(&mut row, had); }
                        let (lo2_p, rest) = out.split_at_mut(hi1_off);
                        let (hi1_p, sc_p) = rest.split_at_mut(sc_off - hi1_off);
                        quantize_row_q3_g32(
                            &row,
                            &mut lo2_p[r * lo2_s..(r + 1) * lo2_s],
                            &mut hi1_p[r * hi1_s..(r + 1) * hi1_s],
                            &mut sc,
                        );
                        for (g, &h) in sc.iter().enumerate() {
                            sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                    out
                }
                ExpertDType::Q4G32 => {
                    let sc_off = q4_g32_scales_offset(rows, cols);
                    let mut out = vec![0u8; q4_g32_total_bytes(rows, cols)];
                    let mut sc = vec![0u16; cols / 32];
                    let q_s = cols / 2;
                    let sc_s = (cols / 32) * 2;
                    for r in 0..rows {
                        for c in 0..cols {
                            row[c] = hash_f32(seed, r, c, 0.12);
                        }
                        if had > 0 { fwht_inplace(&mut row, had); }
                        let (q_p, sc_p) = out.split_at_mut(sc_off);
                        quantize_row_q4_g32_mse(&row, &mut q_p[r * q_s..(r + 1) * q_s], &mut sc);
                        for (g, &h) in sc.iter().enumerate() {
                            sc_p[r * sc_s + g * 2..r * sc_s + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                    out
                }
                ExpertDType::Q2G32 => unreachable!(),
            }
        };

        let make_bf16_mat = |rows: usize, cols: usize, seed: usize, had: u32| -> Vec<u8> {
            let mut row = vec![0.0f32; cols];
            let mut out = Vec::with_capacity(rows * cols * 2);
            for r in 0..rows {
                for c in 0..cols {
                    row[c] = hash_f32(seed, r, c, 0.12);
                }
                if had > 0 {
                    fwht_inplace(&mut row, had);
                }
                for &v in &row {
                    let b = ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
                    out.extend_from_slice(&b.to_le_bytes());
                }
            }
            out
        };

        let build_file = |tag: &str, trunk_had: u32, trunk_bf16: bool, mismatch_qkv: bool| -> std::path::PathBuf {
            let p = std::env::temp_dir().join(format!(
                "aegon_cpu_rot_trunk_{tag}_{}.aegon",
                std::process::id()
            ));
            let mut wr = AegonWriter::create(&p, ArchId::GqaDense, &cfg_bytes, &tok_bytes).unwrap();
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &make_q4_rp(vocab, hs, 1)).unwrap();
            // lm_head stays unrotated (had_log2 = 0)
            let lm_dt = if trunk_bf16 { DType::BF16 } else { DType::Q4G32 };
            let lm_bytes = if trunk_bf16 {
                make_bf16_mat(vocab, hs, 2, 0)
            } else {
                quantize_mat(ExpertDType::Q4G32, vocab, hs, 2, 0)
            };
            wr.add_tensor("output.weight", lm_dt, &[vocab as u64, hs as u64], &lm_bytes).unwrap();
            wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();

            let add_trunk = |wr: &mut AegonWriter, name: &str, rows: usize, cols: usize, seed: usize, had: u32| {
                if trunk_bf16 {
                    wr.add_tensor_with_flags(name, DType::BF16, &[rows as u64, cols as u64], had, &make_bf16_mat(rows, cols, seed, had)).unwrap();
                } else {
                    wr.add_tensor_with_flags(name, DType::Q4G32, &[rows as u64, cols as u64], had, &quantize_mat(ExpertDType::Q4G32, rows, cols, seed, had)).unwrap();
                }
            };

            let q_rows = cfg.attn_q_rows();
            let kv_dim = n_kv * hd;
            let q_dim = n_heads * hd;
            for l in 0..num_layers {
                let pfx = format!("blk.{l}");
                wr.add_tensor(&format!("{pfx}.attn_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
                wr.add_tensor(&format!("{pfx}.post_attention_norm.weight"), DType::F32, &[hs as u64], &make_f32_vec(hs, 1.0)).unwrap();
                let k_had = if mismatch_qkv && l == 0 { 0 } else { trunk_had };
                add_trunk(&mut wr, &format!("{pfx}.attn_q.weight"), q_rows, hs, 10 + l, trunk_had);
                add_trunk(&mut wr, &format!("{pfx}.attn_k.weight"), kv_dim, hs, 20 + l, k_had);
                add_trunk(&mut wr, &format!("{pfx}.attn_v.weight"), kv_dim, hs, 30 + l, trunk_had);
                add_trunk(&mut wr, &format!("{pfx}.attn_output.weight"), hs, q_dim, 40 + l, trunk_had);
                if !cfg.is_moe_layer(l) {
                    add_trunk(&mut wr, &format!("{pfx}.ffn_gate.weight"), dense_inter, hs, 50 + l, trunk_had);
                    add_trunk(&mut wr, &format!("{pfx}.ffn_up.weight"), dense_inter, hs, 60 + l, trunk_had);
                    add_trunk(&mut wr, &format!("{pfx}.ffn_down.weight"), hs, dense_inter, 70 + l, trunk_had);
                } else {
                    let rw: Vec<u8> = (0..num_experts * hs)
                        .flat_map(|i| ((((i * 11 + l * 29) % 23) as f32 - 11.0) * 0.02).to_le_bytes())
                        .collect();
                    let rb: Vec<u8> = (0..num_experts)
                        .flat_map(|e| ((e as f32) * 0.5).to_le_bytes())
                        .collect();
                    wr.add_tensor(&format!("{pfx}.ffn_gate_inp.weight"), DType::F32, &[num_experts as u64, hs as u64], &rw).unwrap();
                    wr.add_tensor(&format!("{pfx}.exp_probs_b.bias"), DType::F32, &[num_experts as u64], &rb).unwrap();
                    add_trunk(&mut wr, &format!("{pfx}.ffn_gate_shexp.weight"), shared_inter, hs, 80 + l, trunk_had);
                    add_trunk(&mut wr, &format!("{pfx}.ffn_up_shexp.weight"), shared_inter, hs, 90 + l, trunk_had);
                    add_trunk(&mut wr, &format!("{pfx}.ffn_down_shexp.weight"), hs, shared_inter, 100 + l, trunk_had);

                    // Mixed Q2_G64 + Q3_G32 rotated (had_log2=6) 4K-aligned 2D expert records + exps_map
                    let dts = [ExpertDType::Q2G64, ExpertDType::Q3G32, ExpertDType::Q2G64, ExpertDType::Q3G32, ExpertDType::Q2G64, ExpertDType::Q3G32];
                    let exp_had = 6u32;
                    let mut map_u16 = vec![0u16; num_experts];
                    for fmt in [ExpertDType::Q2G64, ExpertDType::Q3G32] {
                        let eids: Vec<usize> = dts.iter().enumerate().filter_map(|(e, &d)| (d == fmt).then_some(e)).collect();
                        let rec_payload = fmt.record_bytes(hs, exp_inter);
                        let rec_stride = align_up(rec_payload as u64, EXPERT_ALIGN) as usize;
                        let mut blob = vec![0u8; eids.len() * rec_stride];
                        for (li, &e) in eids.iter().enumerate() {
                            map_u16[e] = encode_expert_map_entry(fmt, li).unwrap();
                            let gm = quantize_mat(fmt, exp_inter, hs, 200 + l * 32 + e, exp_had);
                            let um = quantize_mat(fmt, exp_inter, hs, 400 + l * 32 + e, exp_had);
                            let dm = quantize_mat(fmt, hs, exp_inter, 600 + l * 32 + e, exp_had);
                            let base = li * rec_stride;
                            blob[base..base + gm.len()].copy_from_slice(&gm);
                            blob[base + gm.len()..base + gm.len() + um.len()].copy_from_slice(&um);
                            blob[base + gm.len() + um.len()..base + rec_payload].copy_from_slice(&dm);
                        }
                        wr.add_tensor_with_flags(&fmt.tensor_name(l), fmt.dtype(), &[eids.len() as u64, rec_stride as u64], exp_had | TENSOR_FLAG_EXPERT_ALIGN_4K, &blob).unwrap();
                    }
                    let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
                    wr.add_tensor(&format!("{pfx}.exps_map"), DType::U16, &[num_experts as u64], &map_bytes).unwrap();
                }
            }
            wr.finish().unwrap();
            p
        };

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-30)
        };

        let p_bf_u = build_file("bf_unrot", 0, true, false);
        let p_bf_r = build_file("bf_rot64", 6, true, false);
        let p_q4_u = build_file("q4_unrot", 0, false, false);
        let p_q4_r = build_file("q4_rot64", 6, false, false);
        let p_bad = build_file("bad_qkv", 6, false, true);

        // Mismatched q/k/v had_log2 must be rejected cleanly
        assert!(Qwen35CpuModel::load(WeightSource::open(&p_bad).unwrap()).is_err());

        let m_bf_u = Arc::new(Qwen35CpuModel::load(WeightSource::open(&p_bf_u).unwrap()).unwrap());
        let m_bf_r = Arc::new(Qwen35CpuModel::load(WeightSource::open(&p_bf_r).unwrap()).unwrap());
        let m_q4_u = Arc::new(Qwen35CpuModel::load(WeightSource::open(&p_q4_u).unwrap()).unwrap());
        let m_q4_r = Arc::new(Qwen35CpuModel::load(WeightSource::open(&p_q4_r).unwrap()).unwrap());
        for p in [&p_bf_u, &p_bf_r, &p_q4_u, &p_q4_r, &p_bad] {
            let _ = std::fs::remove_file(p);
        }

        let prompt = [3u32, 11, 19, 7, 25];
        // 1. Exact BF16 rotation invariance proof (W R @ R x == W x across all trunk & shared layers)
        let mut s_bf_u = Qwen35CpuSession::new(Arc::clone(&m_bf_u), 64, 2);
        let mut s_bf_r = Qwen35CpuSession::new(Arc::clone(&m_bf_r), 64, 2);
        for (i, &t) in prompt.iter().enumerate() {
            let want = i + 1 == prompt.len();
            s_bf_u.forward_token(t, want).unwrap();
            s_bf_r.forward_token(t, want).unwrap();
        }
        let cos_bf = cosine(&s_bf_u.logits, &s_bf_r.logits);
        assert!(
            cos_bf > 0.9999,
            "BF16 rotated trunk had64 must match unrotated BF16 trunk: cos={cos_bf:.6}"
        );

        // 2. Q4_G32 rotated trunk + shared + mixed packed experts: decode == prefill bit-for-bit
        //    and close to BF16 reference (only 4-bit quantization noise).
        let mut s_q4_u = Qwen35CpuSession::new(Arc::clone(&m_q4_u), 64, 2);
        let mut s_q4_r = Qwen35CpuSession::new(Arc::clone(&m_q4_r), 64, 2);
        for (i, &t) in prompt.iter().enumerate() {
            let want = i + 1 == prompt.len();
            s_q4_u.forward_token(t, want).unwrap();
            s_q4_r.forward_token(t, want).unwrap();
        }
        let mut s_q4_r_pre = Qwen35CpuSession::new(Arc::clone(&m_q4_r), 64, 2);
        s_q4_r_pre.prefill_tokens(&prompt).unwrap();
        assert!(s_q4_r.logits.iter().all(|v| v.is_finite()));
        assert_eq!(
            s_q4_r_pre.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s_q4_r.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "rotated trunk+shared+packed-experts prefill vs decode logits mismatch"
        );
        let cos_q4_vs_bf = cosine(&s_bf_u.logits, &s_q4_r.logits);
        assert!(
            cos_q4_vs_bf > 0.95,
            "Q4 rotated trunk vs BF16 reference cosine too low: {cos_q4_vs_bf:.6}"
        );
    }
}
