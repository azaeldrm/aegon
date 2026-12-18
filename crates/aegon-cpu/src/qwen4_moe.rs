//! Qwen4-35B-A3B MoE (+ 20B Engram PLE + 4-stream Hyper-Connections) exact CPU inference engine.
//! Supports 30 Gated DeltaNet (`sigmoid` gate) + 10 Full GQA layers, 256-expert Top-8 MoE + gated
//! shared expert, and zero-copy `mmap` multi-shard GGUF (`Q2_K` / `Q8_0` / `BF16` / `IQ4_NL`).

use std::sync::Arc;

use aegon_core::config::Qwen4MoeConfig;
use aegon_core::gguf_quant::dot_gguf_row;
use aegon_core::kv_cache::{PagedQ8KvCache, QsaIndexerState};
use aegon_core::quant::{
    fwht_inplace, q2_g32_scales_offset, q2_g32_total_bytes, q2_g64_scales_offset,
    q2_g64_total_bytes, quantize_act_q8_g32,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{TensorView, WeightSource};

use crate::kernels::{dot_q2_g32_row, dot_q2_g64_row, f32_gemv, gemv_view_pool, rmsnorm};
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

/// Grouped RMSNorm: applies `hc_count` independent RMSNorms of width `group_size` (2048).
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

struct PleLayerWeights {
    key_proj: String,   // [2048 -> 8192]
    value_proj: String, // [2048 -> 2048]
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,   // [8192 * 4] (dequantized from BF16 once at load)
}

enum LayerSpec {
    DeltaNet {
        attn_qkv_gate: String,  // [2048 -> 12288] = [Q(2048), K(2048), V(4096), Z(4096)]
        in_had: u32,
        ssm_beta_alpha: Vec<f32>, // [64 * 2048], always F32, never rotated
        ssm_out: String,          // [4096 -> 2048]
        out_had: u32,
        ssm_conv1d: Vec<f32>,   // [qkv_dim * 4]
        ssm_a: Vec<f32>,        // [32], already negative (-exp(A_log)) in GGUF
        ssm_dt_bias: Vec<f32>,  // [32]
        ssm_norm: Vec<f32>,     // [128]
    },
    FullAttn {
        attn_q: String, // [2048 -> 8192] = per-head [q(256), gate(256)]
        attn_k: String, // [2048 -> 512]
        attn_v: String, // [2048 -> 512]
        in_had: u32,
        attn_o: String, // [4096 -> 2048]
        out_had: u32,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        idx_q_proj: String,
        idx_k_proj: String,
        idx_q_norm: Vec<f32>,
        idx_k_norm: Vec<f32>,
    },
}

struct Qwen4MoeLayer {
    ple: Option<PleLayerWeights>,
    hc_attn_norm: Vec<f32>,
    hc_attn_down_inject: String, // [8192 -> 260]
    hc_attn_up: String,          // [256 -> 8192]
    spec: LayerSpec,
    hc_ffn_norm: Vec<f32>,
    hc_ffn_down_inject: String, // [8192 -> 260]
    hc_ffn_up: String,          // [256 -> 8192]
    // MoE router + 256 routed experts + gated shared expert
    router: Vec<f32>,         // [256 * 2048], always F32, never rotated
    ffn_gate_exps: String,    // 3D [2048, 512, 256] (GGUF)
    ffn_up_exps: String,      // 3D [2048, 512, 256] (GGUF)
    ffn_down_exps: String,    // 3D [512, 2048, 256] (GGUF)
    has_aegon_exps: bool,     // blk.{l}.exps_q2g32 or blk.{l}.exps_q2g64 in .aegon
    is_aegon_q2g64: bool,     // true when blk.{l}.exps_q2g64 (2.25 bpw)
    exps_had: u32,            // had_log2 on blk.{l}.exps_q2g{32,64} (0 for GGUF / unrotated)
    shexp_gate_inp: Vec<f32>, // [2048]
    shexp_gate: String,       // [2048 -> 512]
    shexp_up: String,         // [2048 -> 512]
    shexp_in_had: u32,
    shexp_down: String,       // [512 -> 2048]
    shexp_down_had: u32,
}

pub struct Qwen4MoeCpuModel {
    pub weights: WeightSource,
    pub cfg: Qwen4MoeConfig,
    pub tokenizer: AegonTokenizer,
    output_hc_norm: Vec<f32>,
    output_hc_down: String,
    output_hc_up: String,
    lm_head_name: String,
    layers: Vec<Qwen4MoeLayer>,
    inv_freq: Vec<f32>,
}

impl Qwen4MoeCpuModel {
    pub fn load(weights: WeightSource) -> Result<Self, String> {
        let cfg = weights.load_qwen4_moe_config()?;
        let tokenizer = weights.load_tokenizer()?;
        let output_hc_norm = weights.read_f32_vec("output_hc_norm.weight")?;
        let lm_head_name = if cfg.tie_word_embeddings {
            "token_embd.weight".to_string()
        } else {
            "output.weight".to_string()
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            let ple = if cfg.has_ple(l) {
                Some(PleLayerWeights {
                    key_proj: format!("{p}.ple_key.weight"),
                    value_proj: format!("{p}.ple_value.weight"),
                    norm_key: weights.read_f32_vec(&format!("{p}.ple_norm_key.weight"))?,
                    norm_query: weights.read_f32_vec(&format!("{p}.ple_norm_query.weight"))?,
                    norm_conv: weights.read_f32_vec(&format!("{p}.ple_norm_conv.weight"))?,
                    conv1d: weights.read_f32_vec(&format!("{p}.ple_conv1d.weight"))?,
                })
            } else {
                None
            };

            let hc_attn_norm = weights.read_f32_vec(&format!("{p}.hc_attn_norm.weight"))?;
            let hc_ffn_norm = weights.read_f32_vec(&format!("{p}.hc_ffn_norm.weight"))?;

            let spec = if cfg.is_recurrent(l) {
                let attn_qkv_gate = format!("{p}.attn_qkv_gate.weight");
                let ssm_out = format!("{p}.ssm_out.weight");
                let in_had = weights.hadamard_log2(&attn_qkv_gate);
                let out_had = weights.hadamard_log2(&ssm_out);
                LayerSpec::DeltaNet {
                    attn_qkv_gate,
                    in_had,
                    ssm_beta_alpha: weights.read_f32_vec(&format!("{p}.ssm_beta_alpha.weight"))?,
                    ssm_out,
                    out_had,
                    ssm_conv1d: weights.read_f32_vec(&format!("{p}.ssm_conv1d.weight"))?,
                    ssm_a: weights.read_f32_vec(&format!("{p}.ssm_a"))?,
                    ssm_dt_bias: weights.read_f32_vec(&format!("{p}.ssm_dt.bias"))?,
                    ssm_norm: weights.read_f32_vec(&format!("{p}.ssm_norm.weight"))?,
                }
            } else {
                let attn_q = format!("{p}.attn_q.weight");
                let attn_k = format!("{p}.attn_k.weight");
                let attn_v = format!("{p}.attn_v.weight");
                let attn_o = format!("{p}.attn_output.weight");
                let in_had = weights.hadamard_log2(&attn_q);
                if weights.hadamard_log2(&attn_k) != in_had || weights.hadamard_log2(&attn_v) != in_had {
                    return Err(format!("mismatched had_log2 among {attn_q}/{attn_k}/{attn_v}"));
                }
                let out_had = weights.hadamard_log2(&attn_o);
                let idx_q_norm = weights
                    .read_f32_vec(&format!("{p}.indexer.q_norm.weight"))
                    .unwrap_or_default();
                let idx_k_norm = weights
                    .read_f32_vec(&format!("{p}.indexer.k_norm.weight"))
                    .unwrap_or_default();
                LayerSpec::FullAttn {
                    attn_q,
                    attn_k,
                    attn_v,
                    in_had,
                    attn_o,
                    out_had,
                    q_norm: weights.read_f32_vec(&format!("{p}.attn_q_norm.weight"))?,
                    k_norm: weights.read_f32_vec(&format!("{p}.attn_k_norm.weight"))?,
                    idx_q_proj: format!("{p}.indexer.q_proj.weight"),
                    idx_k_proj: format!("{p}.indexer.k_proj.weight"),
                    idx_q_norm,
                    idx_k_norm,
                }
            };

            let exps_g64_name = format!("{p}.exps_q2g64");
            let exps_g32_name = format!("{p}.exps_q2g32");
            let is_aegon_q2g64 = weights.has_tensor(&exps_g64_name);
            let has_aegon_exps = is_aegon_q2g64 || weights.has_tensor(&exps_g32_name);
            let exps_had = if is_aegon_q2g64 {
                weights.hadamard_log2(&exps_g64_name)
            } else if has_aegon_exps {
                weights.hadamard_log2(&exps_g32_name)
            } else {
                0
            };
            let shexp_gate = format!("{p}.ffn_gate_shexp.weight");
            let shexp_up = format!("{p}.ffn_up_shexp.weight");
            let shexp_down = format!("{p}.ffn_down_shexp.weight");
            let shexp_in_had = weights.hadamard_log2(&shexp_gate);
            if weights.hadamard_log2(&shexp_up) != shexp_in_had {
                return Err(format!("mismatched had_log2 between {shexp_gate} and {shexp_up}"));
            }
            let shexp_down_had = weights.hadamard_log2(&shexp_down);

            layers.push(Qwen4MoeLayer {
                ple,
                hc_attn_norm,
                hc_attn_down_inject: format!("{p}.hc_attn_down_inject.weight"),
                hc_attn_up: format!("{p}.hc_attn_up.weight"),
                spec,
                hc_ffn_norm,
                hc_ffn_down_inject: format!("{p}.hc_ffn_down_inject.weight"),
                hc_ffn_up: format!("{p}.hc_ffn_up.weight"),
                router: weights.read_f32_vec(&format!("{p}.ffn_gate_inp.weight"))?,
                ffn_gate_exps: format!("{p}.ffn_gate_exps.weight"),
                ffn_up_exps: format!("{p}.ffn_up_exps.weight"),
                ffn_down_exps: format!("{p}.ffn_down_exps.weight"),
                has_aegon_exps,
                is_aegon_q2g64,
                exps_had,
                shexp_gate_inp: weights.read_f32_vec(&format!("{p}.ffn_gate_inp_shexp.weight"))?,
                shexp_gate,
                shexp_up,
                shexp_in_had,
                shexp_down,
                shexp_down_had,
            });
        }

        let half_r = cfg.rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half_r)
            .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
            .collect();

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            output_hc_norm,
            output_hc_down: "output_hc_down.weight".to_string(),
            output_hc_up: "output_hc_up.weight".to_string(),
            lm_head_name,
            layers,
            inv_freq,
        })
    }
}

struct DeltaNetState {
    conv_hist: Vec<f32>, // [(kernel - 1) * qkv_dim]
    s_mat: Vec<f32>,     // [n_v_heads * d_k * d_v]
}

struct FullAttnState {
    kv: PagedQ8KvCache,
    indexer: QsaIndexerState,
}

enum LayerState {
    DeltaNet(DeltaNetState),
    FullAttn(FullAttnState),
}

struct PleState {
    prev_tokens: [u32; 2], // [t-2, t-1], initialized to ple_eos_token_id
    conv_hist: Vec<f32>,   // [short_conv_state_len * hc_hs] ring buffer
    ring_pos: usize,
    state_len: usize,
    dilation: usize,
}

/// Run Top-K `.aegon` Q2_G32 or Q2_G64 MoE experts (`blk.{layer}.exps_q2g{32,64}`) in parallel across `CpuPool`.
/// `xq/xsc/xsum` must already be rotated with `had_log2` (once per layer); down input is rotated per expert.
pub fn run_aegon_q2g32_moe_experts_parallel(
    pool: &CpuPool,
    weights: &WeightSource,
    layer: usize,
    is_g64: bool,
    had_log2: u32,
    selected: &[(usize, f32)],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    inter: usize,
    hs: usize,
    expert_outs: &mut [f32],
    out_sum: &mut [f32],
) -> Result<(), String> {
    let top_k = selected.len();
    let mut blobs = Vec::with_capacity(top_k);
    for &(eid, _) in selected {
        let blob = if is_g64 {
            weights.aegon_q2g64_expert(layer, eid)?
        } else {
            weights.aegon_q2g32_expert(layer, eid)?
        };
        blobs.push(blob);
    }
    let (g_bytes, g_sc_off, d_sc_off) = if is_g64 {
        (
            q2_g64_total_bytes(inter, hs),
            q2_g64_scales_offset(inter, hs),
            q2_g64_scales_offset(hs, inter),
        )
    } else {
        (
            q2_g32_total_bytes(inter, hs),
            q2_g32_scales_offset(inter, hs),
            q2_g32_scales_offset(hs, inter),
        )
    };
    let u_bytes = g_bytes;

    struct AegonMoeJob<'a> {
        blobs: &'a [&'a [u8]],
        xq: &'a [i8],
        xsc: &'a [f32],
        xsum: &'a [i32],
        inter: usize,
        hs: usize,
        g_bytes: usize,
        u_bytes: usize,
        g_sc_off: usize,
        d_sc_off: usize,
        is_g64: bool,
        had_log2: u32,
        outs_ptr: usize,
        top_k: usize,
    }

    fn aegon_moe_worker(tid: usize, n_threads: usize, ctx_ptr: usize) {
        let c = unsafe { &*(ctx_ptr as *const AegonMoeJob) };
        let inter = c.inter;
        let hs = c.hs;
        let g_q_stride = hs / 4;
        let g_s_stride = if c.is_g64 { (hs / 64) * 2 } else { (hs / 32) * 2 };
        let d_q_stride = inter / 4;
        let d_s_stride = if c.is_g64 { (inter / 64) * 2 } else { (inter / 32) * 2 };
        let mut gate_buf = vec![0.0f32; inter];
        let mut act_q = vec![0i8; inter];
        let mut act_sc = vec![0.0f32; inter / 32];
        let mut act_sum = vec![0i32; inter / 32];

        let mut k = tid;
        while k < c.top_k {
            let blob = c.blobs[k];
            let g_blob = &blob[..c.g_bytes];
            let u_blob = &blob[c.g_bytes..c.g_bytes + c.u_bytes];
            let d_blob = &blob[c.g_bytes + c.u_bytes..];

            for r in 0..inter {
                let (gv, uv) = if c.is_g64 {
                    (
                        dot_q2_g64_row(
                            &g_blob[r * g_q_stride..(r + 1) * g_q_stride],
                            &g_blob[c.g_sc_off + r * g_s_stride..c.g_sc_off + (r + 1) * g_s_stride],
                            c.xq,
                            c.xsc,
                            c.xsum,
                        ),
                        dot_q2_g64_row(
                            &u_blob[r * g_q_stride..(r + 1) * g_q_stride],
                            &u_blob[c.g_sc_off + r * g_s_stride..c.g_sc_off + (r + 1) * g_s_stride],
                            c.xq,
                            c.xsc,
                            c.xsum,
                        ),
                    )
                } else {
                    (
                        dot_q2_g32_row(
                            &g_blob[r * g_q_stride..(r + 1) * g_q_stride],
                            &g_blob[c.g_sc_off + r * g_s_stride..c.g_sc_off + (r + 1) * g_s_stride],
                            c.xq,
                            c.xsc,
                            c.xsum,
                        ),
                        dot_q2_g32_row(
                            &u_blob[r * g_q_stride..(r + 1) * g_q_stride],
                            &u_blob[c.g_sc_off + r * g_s_stride..c.g_sc_off + (r + 1) * g_s_stride],
                            c.xq,
                            c.xsc,
                            c.xsum,
                        ),
                    )
                };
                gate_buf[r] = silu(gv) * uv;
            }
            if c.had_log2 > 0 {
                fwht_inplace(&mut gate_buf, c.had_log2);
            }
            quantize_act_q8_g32(&gate_buf, &mut act_q, &mut act_sc, &mut act_sum);
            let out_slice = unsafe {
                core::slice::from_raw_parts_mut((c.outs_ptr as *mut f32).add(k * hs), hs)
            };
            for r in 0..hs {
                out_slice[r] = if c.is_g64 {
                    dot_q2_g64_row(
                        &d_blob[r * d_q_stride..(r + 1) * d_q_stride],
                        &d_blob[c.d_sc_off + r * d_s_stride..c.d_sc_off + (r + 1) * d_s_stride],
                        &act_q,
                        &act_sc,
                        &act_sum,
                    )
                } else {
                    dot_q2_g32_row(
                        &d_blob[r * d_q_stride..(r + 1) * d_q_stride],
                        &d_blob[c.d_sc_off + r * d_s_stride..c.d_sc_off + (r + 1) * d_s_stride],
                        &act_q,
                        &act_sc,
                        &act_sum,
                    )
                };
            }
            k += n_threads;
        }
    }

    let job = AegonMoeJob {
        blobs: &blobs,
        xq,
        xsc,
        xsum,
        inter,
        hs,
        g_bytes,
        u_bytes,
        g_sc_off,
        d_sc_off,
        is_g64,
        had_log2,
        outs_ptr: expert_outs.as_mut_ptr() as usize,
        top_k,
    };
    pool.dispatch(&job, aegon_moe_worker);

    for (k, &(_, weight)) in selected.iter().enumerate() {
        let eo = &expert_outs[k * hs..(k + 1) * hs];
        for i in 0..hs {
            out_sum[i] += weight * eo[i];
        }
    }
    Ok(())
}

/// Shared helper to run Top-K routed experts in parallel across `CpuPool` threads
/// (1 expert per thread when `top_k == 8`, zero barriers between gate/up/down!).
pub fn run_moe_experts_parallel(
    pool: &CpuPool,
    weights: &WeightSource,
    gate_name: &str,
    up_name: &str,
    down_name: &str,
    selected: &[(usize, f32)],
    x_f32: &[f32],
    xq: &[i8],
    xsc: &[f32],
    xsum: &[i32],
    inter: usize,
    hs: usize,
    expert_outs: &mut [f32], // [top_k * hs]
    out_sum: &mut [f32],     // [hs], accumulated into!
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

    struct MoeJob<'a> {
        gate_views: &'a [TensorView<'a>],
        up_views: &'a [TensorView<'a>],
        down_views: &'a [TensorView<'a>],
        x_f32: &'a [f32],
        xq: &'a [i8],
        xsc: &'a [f32],
        xsum: &'a [i32],
        inter: usize,
        hs: usize,
        outs_ptr: usize,
        top_k: usize,
    }

    fn moe_worker(tid: usize, n_threads: usize, ctx_ptr: usize) {
        let c = unsafe { &*(ctx_ptr as *const MoeJob) };
        let inter = c.inter;
        let hs = c.hs;
        let mut gate_buf = vec![0.0f32; inter];
        let mut act_q = vec![0i8; inter];
        let mut act_sc = vec![0.0f32; inter / 32];
        let mut act_sum = vec![0i32; inter / 32];

        let mut k = tid;
        while k < c.top_k {
            // 1. gate + up + silu(gate) * up
            if let (
                TensorView::Gguf { ggml_type: gt, bytes: gb, cols: gc, .. },
                TensorView::Gguf { ggml_type: ut, bytes: ub, cols: uc, .. },
                TensorView::Gguf { ggml_type: dt, bytes: db, cols: dc, .. },
            ) = (c.gate_views[k], c.up_views[k], c.down_views[k])
            {
                let g_stride = gt.row_bytes(gc).unwrap();
                let u_stride = ut.row_bytes(uc).unwrap();
                let d_stride = dt.row_bytes(dc).unwrap();
                for r in 0..inter {
                    let gv = dot_gguf_row(gt, &gb[r * g_stride..(r + 1) * g_stride], c.x_f32, c.xq, c.xsc, c.xsum);
                    let uv = dot_gguf_row(ut, &ub[r * u_stride..(r + 1) * u_stride], c.x_f32, c.xq, c.xsc, c.xsum);
                    gate_buf[r] = silu(gv) * uv;
                }
                quantize_act_q8_g32(&gate_buf, &mut act_q, &mut act_sc, &mut act_sum);
                let out_slice = unsafe {
                    core::slice::from_raw_parts_mut((c.outs_ptr as *mut f32).add(k * hs), hs)
                };
                for r in 0..hs {
                    out_slice[r] = dot_gguf_row(
                        dt,
                        &db[r * d_stride..(r + 1) * d_stride],
                        &gate_buf,
                        &act_q,
                        &act_sc,
                        &act_sum,
                    );
                }
            }
            k += n_threads;
        }
    }

    let job = MoeJob {
        gate_views: &gate_views,
        up_views: &up_views,
        down_views: &down_views,
        x_f32,
        xq,
        xsc,
        xsum,
        inter,
        hs,
        outs_ptr: expert_outs.as_mut_ptr() as usize,
        top_k,
    };
    pool.dispatch(&job, moe_worker);

    for (k, &(_, weight)) in selected.iter().enumerate() {
        let eo = &expert_outs[k * hs..(k + 1) * hs];
        for i in 0..hs {
            out_sum[i] += weight * eo[i];
        }
    }
    Ok(())
}

pub struct Qwen4MoeCpuSession {
    pub model: Arc<Qwen4MoeCpuModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pool: CpuPool,
    states: Vec<LayerState>,
    ple_state: Option<PleState>,
    // 4-stream Hyper-Connection state [hc_count * hidden_size = 8192]
    h_streams: Vec<f32>,
    hc_norm_buf: Vec<f32>,
    hc_down_inj: Vec<f32>, // [hc_lowrank + hc_count = 260]
    hc_down_act: Vec<f32>, // [hc_lowrank = 256]
    hc_up_buf: Vec<f32>,   // [8192]
    mixed_in: Vec<f32>,    // [2048]
    // PLE scratch
    ple_emb: Vec<f32>,     // [2048]
    ple_key: Vec<f32>,     // [8192]
    ple_key_n: Vec<f32>,   // [8192]
    ple_query_n: Vec<f32>, // [8192]
    ple_val: Vec<f32>,     // [2048]
    ple_gv: Vec<f32>,      // [8192]
    ple_gv_n: Vec<f32>,    // [8192]
    // DeltaNet scratch
    qkv_gate_buf: Vec<f32>, // [12288]
    beta_alpha: Vec<f32>,   // [64]
    conv_out: Vec<f32>,     // [8192]
    ssm_y: Vec<f32>,        // [4096]
    // Full GQA scratch
    q_gate_buf: Vec<f32>, // [8192]
    q_buf: Vec<f32>,      // [4096]
    gate_attn: Vec<f32>,  // [4096]
    k_buf: Vec<f32>,      // [512]
    v_buf: Vec<f32>,      // [512]
    attn_out: Vec<f32>,   // [4096]
    sublayer_out: Vec<f32>, // [2048]
    // MoE scratch
    router_logits: Vec<f32>, // [256]
    shexp_gate: Vec<f32>,    // [512]
    shexp_up: Vec<f32>,      // [512]
    shexp_down: Vec<f32>,    // [2048]
    expert_outs: Vec<f32>,   // [8 * 2048]
    scores: Vec<f32>,
    qsa_q_buf: Vec<f32>,
    qsa_k_buf: Vec<f32>,
    qsa_indices: Vec<usize>,
    // Quantized activation scratch (covers up to 8192)
    rot_buf: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    cos_buf: Vec<f32>,
    sin_buf: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Qwen4MoeCpuSession {
    pub fn new(model: Arc<Qwen4MoeCpuModel>, max_ctx: usize, num_threads: usize) -> Self {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let mut states = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_recurrent(l) {
                states.push(LayerState::DeltaNet(DeltaNetState {
                    conv_hist: vec![0.0f32; (cfg.ssm_conv_kernel - 1) * qkv_dim],
                    s_mat: vec![0.0f32; cfg.ssm_num_v_heads * d_k * d_v],
                }));
            } else {
                states.push(LayerState::FullAttn(FullAttnState {
                    kv: PagedQ8KvCache::new(kv_dim, max_ctx),
                    indexer: QsaIndexerState::new(
                        cfg.indexer_n_heads,
                        cfg.indexer_head_dim,
                        cfg.indexer_compress_ratio,
                        cfg.indexer_budget,
                    ),
                }));
            }
        }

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

        let max_act = hc_hs.max(q_dim).max(cfg.ssm_inner_size).max(hs);
        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
        } else {
            num_threads
        };

        Self {
            max_ctx,
            pos: 0,
            pool: CpuPool::new(n_thr),
            states,
            ple_state,
            h_streams: vec![0.0f32; hc_hs],
            hc_norm_buf: vec![0.0f32; hc_hs],
            hc_down_inj: vec![0.0f32; cfg.hc_lowrank + cfg.hc_count],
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
            qkv_gate_buf: vec![0.0f32; qkv_dim + cfg.ssm_inner_size],
            beta_alpha: vec![0.0f32; 2 * cfg.ssm_num_v_heads],
            conv_out: vec![0.0f32; qkv_dim],
            ssm_y: vec![0.0f32; cfg.ssm_inner_size],
            q_gate_buf: vec![0.0f32; q_dim * 2],
            q_buf: vec![0.0f32; q_dim],
            gate_attn: vec![0.0f32; q_dim],
            k_buf: vec![0.0f32; kv_dim],
            v_buf: vec![0.0f32; kv_dim],
            attn_out: vec![0.0f32; q_dim],
            sublayer_out: vec![0.0f32; hs],
            router_logits: vec![0.0f32; cfg.num_experts],
            shexp_gate: vec![0.0f32; cfg.shared_expert_intermediate_size],
            shexp_up: vec![0.0f32; cfg.shared_expert_intermediate_size],
            shexp_down: vec![0.0f32; hs],
            expert_outs: vec![0.0f32; cfg.num_experts_per_tok * hs],
            scores: vec![0.0f32; cfg.indexer_budget + cfg.indexer_compress_ratio + 8],
            qsa_q_buf: vec![0.0f32; cfg.indexer_n_heads * cfg.indexer_head_dim],
            qsa_k_buf: vec![0.0f32; cfg.indexer_head_dim],
            qsa_indices: Vec::with_capacity(cfg.indexer_budget + cfg.indexer_compress_ratio + 8),
            rot_buf: vec![0.0f32; max_act],
            act_q: vec![0i8; max_act],
            act_sc: vec![0.0f32; max_act / 32],
            act_sum: vec![0i32; max_act / 32],
            cos_buf: vec![0.0f32; cfg.rotary_dim / 2],
            sin_buf: vec![0.0f32; cfg.rotary_dim / 2],
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for st in &mut self.states {
            match st {
                LayerState::DeltaNet(dn) => {
                    dn.conv_hist.fill(0.0);
                    dn.s_mat.fill(0.0);
                }
                LayerState::FullAttn(fa) => {
                    fa.kv.reset();
                    fa.indexer.reset();
                }
            }
        }
        if let Some(ple) = &mut self.ple_state {
            ple.prev_tokens = [self.model.cfg.ple_eos_token_id; 2];
            ple.conv_hist.fill(0.0);
            ple.ring_pos = 0;
        }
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

    /// Hyper-Connection pre-mix: computes `self.mixed_in` (`[hs]`) and returns `inj_weights` (`[hc_count]`).
    fn run_hc_mix(
        &mut self,
        weights: &WeightSource,
        norm_w: &[f32],
        down_inj_name: &str,
        up_name: &str,
        has_inject: bool,
    ) -> Result<[f32; 4], String> {
        let cfg = &self.model.cfg;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let inv_hc = 1.0 / (hc as f32);

        group_rmsnorm(&self.h_streams, norm_w, hs, cfg.rms_norm_eps, &mut self.hc_norm_buf);
        quantize_act_q8_g32(
            &self.hc_norm_buf,
            &mut self.act_q[..hc_hs],
            &mut self.act_sc[..hc_hs / 32],
            &mut self.act_sum[..hc_hs / 32],
        );

        let down_v = weights.matrix(down_inj_name)?;
        let down_out_len = if has_inject { lr + hc } else { lr };
        gemv_view_pool(
            &self.pool,
            down_v,
            &self.hc_norm_buf,
            &self.act_q[..hc_hs],
            &self.act_sc[..hc_hs / 32],
            &self.act_sum[..hc_hs / 32],
            &mut self.hc_down_inj[..down_out_len],
        );

        for i in 0..lr {
            self.hc_down_act[i] = silu(self.hc_down_inj[i] * inv_hc);
        }
        let mut inj = [0.0f32; 4];
        if has_inject {
            for s in 0..hc {
                inj[s] = 2.0 * sigmoid(self.hc_down_inj[lr + s] * inv_hc);
            }
        }

        quantize_act_q8_g32(
            &self.hc_down_act,
            &mut self.act_q[..lr],
            &mut self.act_sc[..lr / 32],
            &mut self.act_sum[..lr / 32],
        );
        let up_v = weights.matrix(up_name)?;
        gemv_view_pool(
            &self.pool,
            up_v,
            &self.hc_down_act,
            &self.act_q[..lr],
            &self.act_sc[..lr / 32],
            &self.act_sum[..lr / 32],
            &mut self.hc_up_buf,
        );

        // mixed_in[d] = mean_{s=0..hc}(sigmoid(up[s*hs + d]) * hc_norm[s*hs + d])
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
        Ok(inj)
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

        // Update 2-token history (reset after EOS per _shift_right_ignore_eos)
        if token_id == cfg.ple_eos_token_id {
            ple_st.prev_tokens = [cfg.ple_eos_token_id; 2];
        } else {
            ple_st.prev_tokens[0] = ple_st.prev_tokens[1];
            ple_st.prev_tokens[1] = token_id;
        }

        // Hash 8 bigrams + 8 trigrams -> gather 16 rows x 128 dims from 20B Engram table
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

        // key = group_rmsnorm(ple_key(emb), norm_key), val = ple_value(emb), query = group_rmsnorm(H, norm_query)
        let emb_dim = self.ple_emb.len();
        quantize_act_q8_g32(
            &self.ple_emb,
            &mut self.act_q[..emb_dim],
            &mut self.act_sc[..emb_dim / 32],
            &mut self.act_sum[..emb_dim / 32],
        );
        let kp_v = model.weights.matrix(&ple_w.key_proj)?;
        gemv_view_pool(
            &self.pool,
            kp_v,
            &self.ple_emb,
            &self.act_q[..emb_dim],
            &self.act_sc[..emb_dim / 32],
            &self.act_sum[..emb_dim / 32],
            &mut self.ple_key,
        );
        let vp_v = model.weights.matrix(&ple_w.value_proj)?;
        gemv_view_pool(
            &self.pool,
            vp_v,
            &self.ple_emb,
            &self.act_q[..emb_dim],
            &self.act_sc[..emb_dim / 32],
            &self.act_sum[..emb_dim / 32],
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

        // Dilated causal depthwise Conv1D (kernel=4, dilation=3) + SiLU -> H += gv + conv
        let ple_st = self.ple_state.as_mut().unwrap();
        let k_sz = cfg.ple_conv_kernel; // 4
        let dil = ple_st.dilation;      // 3
        let st_len = ple_st.state_len;  // 9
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

        // Write current gv_n into ring buffer slot r0 and advance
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
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let eps = cfg.rms_norm_eps;

        // 1. Token embedding -> repeat across 4 Hyper-Connection streams
        model
            .weights
            .lookup_row_f32("token_embd.weight", token_id as usize, &mut self.mixed_in)?;
        for s in 0..hc {
            self.h_streams[s * hs..(s + 1) * hs].copy_from_slice(&self.mixed_in);
        }

        // Precompute RoPE cos/sin for Full Attention layers
        let pos_f = pos as f32;
        for (i, &inv_f) in model.inv_freq.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.cos_buf[i] = ang.cos();
            self.sin_buf[i] = ang.sin();
        }

        // 2. 40 Hybrid MoE Layers
        for l in 0..cfg.num_hidden_layers {
            let layer = &model.layers[l];

            // 2a. Optional 20B Engram PLE injection (before attn HC at layer 1)
            if let Some(ple_w) = &layer.ple {
                self.run_ple_layer(token_id, ple_w)?;
            }

            // 2b. Attention Hyper-Connection mix
            let attn_inj = self.run_hc_mix(
                &model.weights,
                &layer.hc_attn_norm,
                &layer.hc_attn_down_inject,
                &layer.hc_attn_up,
                true,
            )?;

            // 2c. Gated DeltaNet or Full GQA
            match (&layer.spec, &mut self.states[l]) {
                (
                    LayerSpec::DeltaNet {
                        attn_qkv_gate,
                        in_had,
                        ssm_beta_alpha,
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

                    // Unrotated F32 beta/alpha projection
                    f32_gemv(ssm_beta_alpha, 2 * n_vh, hs, &self.mixed_in, &mut self.beta_alpha);

                    prep_act_rot(
                        &self.mixed_in[..hs],
                        *in_had,
                        &mut self.rot_buf,
                        &mut self.act_q,
                        &mut self.act_sc,
                        &mut self.act_sum,
                    );
                    let in_x = if *in_had > 0 { &self.rot_buf[..hs] } else { &self.mixed_in[..hs] };

                    let qkvg_v = model.weights.matrix(attn_qkv_gate)?;
                    gemv_view_pool(
                        &self.pool, qkvg_v, in_x,
                        &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                        &mut self.qkv_gate_buf,
                    );

                    let qkv_raw = &self.qkv_gate_buf[0..qkv_dim];
                    let z_buf = &self.qkv_gate_buf[qkv_dim..qkv_dim + inner];
                    let beta_raw = &self.beta_alpha[0..n_vh];
                    let alpha_raw = &self.beta_alpha[n_vh..2 * n_vh];

                    // Causal depthwise Conv1D (kernel=4) + SiLU
                    let hist_len = k_sz - 1;
                    for c in 0..qkv_dim {
                        let w = &ssm_conv1d[c * k_sz..(c + 1) * k_sz];
                        let mut sum = w[k_sz - 1] * qkv_raw[c];
                        for t in 0..hist_len {
                            sum += w[t] * dn.conv_hist[t * qkv_dim + c];
                        }
                        self.conv_out[c] = silu(sum);
                    }
                    for t in 0..hist_len - 1 {
                        let (dst_p, src_p) = dn.conv_hist.split_at_mut((t + 1) * qkv_dim);
                        dst_p[t * qkv_dim..(t + 1) * qkv_dim].copy_from_slice(&src_p[..qkv_dim]);
                    }
                    dn.conv_hist[(hist_len - 1) * qkv_dim..hist_len * qkv_dim]
                        .copy_from_slice(qkv_raw);

                    // Split Q, K, V
                    let qk_dim = n_kh * d_k;
                    let q_all = &self.conv_out[0..qk_dim];
                    let k_all = &self.conv_out[qk_dim..2 * qk_dim];
                    let v_all = &self.conv_out[2 * qk_dim..2 * qk_dim + inner];

                    let q_scale = 1.0 / (d_k as f32).sqrt();
                    let mut qn = [0.0f32; 128];
                    let mut kn = [0.0f32; 128];
                    let mut ret = [0.0f32; 128];
                    let mut out_h = [0.0f32; 128];
                    let mut norm_h = [0.0f32; 128];

                    for h in 0..n_vh {
                        let kh = h % n_kh; // GGUF tiled V-head mapping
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

                        let g = ssm_a[h] * softplus(alpha_raw[h] + ssm_dt_bias[h]);
                        let decay = g.exp();
                        let beta = sigmoid(beta_raw[h]);
                        let s_mat = &mut dn.s_mat[h * d_k * d_v..(h + 1) * d_k * d_v];

                        for j in 0..d_v {
                            ret[j] = 0.0;
                        }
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
                            out_h[j] = 0.0;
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

                        // CRITICAL QWEN4 DIFFERENCE: output_gate_type = "sigmoid" (NOT silu!)
                        rmsnorm(&out_h[..d_v], ssm_norm, eps, &mut norm_h[..d_v]);
                        let z_h = &z_buf[h * d_v..(h + 1) * d_v];
                        let y_dst = &mut self.ssm_y[h * d_v..(h + 1) * d_v];
                        for j in 0..d_v {
                            y_dst[j] = norm_h[j] * sigmoid(z_h[j]);
                        }
                    }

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
                        &mut self.sublayer_out,
                    );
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
                        idx_q_proj,
                        idx_k_proj,
                        idx_q_norm,
                        idx_k_norm,
                    },
                    LayerState::FullAttn(fa),
                ) => {
                    let hd = cfg.head_dim;
                    let n_heads = cfg.num_attention_heads;
                    let n_kv = cfg.num_key_value_heads;
                    let q_dim = n_heads * hd;

                    // Update QSA Indexer compressed key groups with unrotated mixed_in (if present)
                    if !idx_k_norm.is_empty() && model.weights.has_tensor(idx_k_proj) {
                        prep_act_rot(
                            &self.mixed_in[..hs],
                            0,
                            &mut self.rot_buf,
                            &mut self.act_q,
                            &mut self.act_sc,
                            &mut self.act_sum,
                        );
                        let ik_v = model.weights.matrix(idx_k_proj)?;
                        gemv_view_pool(
                            &self.pool, ik_v, &self.mixed_in,
                            &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                            &mut self.qsa_k_buf,
                        );
                        fa.indexer.push_key(pos, &self.qsa_k_buf, idx_k_norm, cfg.rotary_dim, &model.inv_freq, eps);
                    }

                    // Shared input rotation (once) + Q8 quant for Q, K, V
                    prep_act_rot(
                        &self.mixed_in[..hs],
                        *in_had,
                        &mut self.rot_buf,
                        &mut self.act_q,
                        &mut self.act_sc,
                        &mut self.act_sum,
                    );
                    let in_x = if *in_had > 0 { &self.rot_buf[..hs] } else { &self.mixed_in[..hs] };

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

                    let mut tmp = [0.0f32; 256];
                    for head in 0..n_heads {
                        let base = head * hd * 2;
                        let q_src = &self.q_gate_buf[base..base + hd];
                        let g_src = &self.q_gate_buf[base + hd..base + 2 * hd];
                        self.gate_attn[head * hd..(head + 1) * hd].copy_from_slice(g_src);
                        rmsnorm(q_src, q_norm, eps, &mut tmp[..hd]);
                        apply_partial_rope(&mut tmp[..hd], cfg.rotary_dim, &self.cos_buf, &self.sin_buf);
                        self.q_buf[head * hd..(head + 1) * hd].copy_from_slice(&tmp[..hd]);
                    }
                    for kh in 0..n_kv {
                        let k_src = &self.k_buf[kh * hd..(kh + 1) * hd];
                        rmsnorm(k_src, k_norm, eps, &mut tmp[..hd]);
                        apply_partial_rope(&mut tmp[..hd], cfg.rotary_dim, &self.cos_buf, &self.sin_buf);
                        self.k_buf[kh * hd..(kh + 1) * hd].copy_from_slice(&tmp[..hd]);
                    }

                    // Store K/V into lazily paged Q8_G32 KV cache (3.8x smaller than F32!)
                    fa.kv.write(pos, &self.k_buf, &self.v_buf);

                    let seq_len = pos + 1;
                    if seq_len > cfg.indexer_budget && !idx_q_norm.is_empty() && model.weights.has_tensor(idx_q_proj) {
                        if *in_had > 0 {
                            prep_act_rot(
                                &self.mixed_in[..hs],
                                0,
                                &mut self.rot_buf,
                                &mut self.act_q,
                                &mut self.act_sc,
                                &mut self.act_sum,
                            );
                        }
                        let iq_v = model.weights.matrix(idx_q_proj)?;
                        gemv_view_pool(
                            &self.pool, iq_v, &self.mixed_in,
                            &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                            &mut self.qsa_q_buf,
                        );
                        let id = cfg.indexer_head_dim;
                        for ih in 0..cfg.indexer_n_heads {
                            let s = &mut self.qsa_q_buf[ih * id..(ih + 1) * id];
                            rmsnorm(s, idx_q_norm, eps, &mut tmp[..id]);
                            apply_partial_rope(&mut tmp[..id], cfg.rotary_dim, &self.cos_buf, &self.sin_buf);
                            s.copy_from_slice(&tmp[..id]);
                        }
                    }
                    fa.indexer.select_indices(seq_len, &self.qsa_q_buf, &mut self.qsa_indices);

                    let gqa_rep = n_heads / n_kv;
                    let scale = 1.0 / (hd as f32).sqrt();
                    let n_sel = self.qsa_indices.len();
                    if self.scores.len() < n_sel {
                        self.scores.resize(n_sel, 0.0);
                    }
                    self.attn_out.fill(0.0);

                    for head in 0..n_heads {
                        let kh = head / gqa_rep;
                        let qh = &self.q_buf[head * hd..(head + 1) * hd];
                        let mut max_s = f32::NEG_INFINITY;
                        for (idx_i, &t) in self.qsa_indices.iter().enumerate() {
                            let s = fa.kv.dot_k(t, kh, hd, qh) * scale;
                            self.scores[idx_i] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for idx_i in 0..n_sel {
                            let e = (self.scores[idx_i] - max_s).exp();
                            self.scores[idx_i] = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        let oh = &mut self.attn_out[head * hd..(head + 1) * hd];
                        for (idx_i, &t) in self.qsa_indices.iter().enumerate() {
                            fa.kv.accum_v(t, kh, hd, self.scores[idx_i] * inv_sum, oh);
                        }
                        let gh = &self.gate_attn[head * hd..(head + 1) * hd];
                        for i in 0..hd {
                            oh[i] *= sigmoid(gh[i]);
                        }
                    }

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
                        &mut self.sublayer_out,
                    );
                }
                _ => unreachable!(),
            }

            // 2d. Inject attention output into 4 Hyper-Connection streams
            for s in 0..hc {
                let w = attn_inj[s];
                let off = s * hs;
                for d in 0..hs {
                    self.h_streams[off + d] += self.sublayer_out[d] * w;
                }
            }

            // 2e. FFN Hyper-Connection mix
            let ffn_inj = self.run_hc_mix(
                &model.weights,
                &layer.hc_ffn_norm,
                &layer.hc_ffn_down_inject,
                &layer.hc_ffn_up,
                true,
            )?;

            // 2f. Sparse MoE Router (always unrotated F32 -> softmax -> Top-8 -> normalize)
            f32_gemv(&layer.router, cfg.num_experts, hs, &self.mixed_in, &mut self.router_logits);
            let max_r = self.router_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_r = 0.0f32;
            for r in &mut self.router_logits {
                *r = (*r - max_r).exp();
                sum_r += *r;
            }
            let inv_r = 1.0 / sum_r;
            for r in &mut self.router_logits {
                *r *= inv_r;
            }

            // Select top-K experts (K = 8)
            let top_k = cfg.num_experts_per_tok;
            let mut top: [(usize, f32); 16] = [(0, f32::NEG_INFINITY); 16];
            for (eid, &prob) in self.router_logits.iter().enumerate() {
                if prob > top[top_k - 1].1 {
                    let mut pos_ins = top_k - 1;
                    while pos_ins > 0 && prob > top[pos_ins - 1].1 {
                        top[pos_ins] = top[pos_ins - 1];
                        pos_ins -= 1;
                    }
                    top[pos_ins] = (eid, prob);
                }
            }
            let top_sum: f32 = top[..top_k].iter().map(|&(_, w)| w).sum();
            let inv_top = if top_sum > 0.0 { 1.0 / top_sum } else { 1.0 };
            for pair in &mut top[..top_k] {
                pair.1 *= inv_top;
            }

            // 2g. Shared Expert (gated by sigmoid(dot(unrotated mixed_in, shexp_gate_inp)))
            let sh_inter = cfg.shared_expert_intermediate_size;
            let mut sh_dot = 0.0f32;
            for d in 0..hs {
                sh_dot += self.mixed_in[d] * layer.shexp_gate_inp[d];
            }
            let sh_scale = sigmoid(sh_dot);

            // Rotate mixed_in once for shared expert gate/up (and reuse for routed experts if had matches!)
            prep_act_rot(
                &self.mixed_in[..hs],
                layer.shexp_in_had,
                &mut self.rot_buf,
                &mut self.act_q,
                &mut self.act_sc,
                &mut self.act_sum,
            );
            let shexp_in_x = if layer.shexp_in_had > 0 { &self.rot_buf[..hs] } else { &self.mixed_in[..hs] };

            let sg_v = model.weights.matrix(&layer.shexp_gate)?;
            gemv_view_pool(
                &self.pool, sg_v, shexp_in_x,
                &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                &mut self.shexp_gate,
            );
            let su_v = model.weights.matrix(&layer.shexp_up)?;
            gemv_view_pool(
                &self.pool, su_v, shexp_in_x,
                &self.act_q[..hs], &self.act_sc[..hs / 32], &self.act_sum[..hs / 32],
                &mut self.shexp_up,
            );
            for i in 0..sh_inter {
                self.shexp_gate[i] = silu(self.shexp_gate[i]) * self.shexp_up[i];
            }
            // Save quantized mixed_in for routed experts BEFORE overwriting act_q!
            let mut mixed_q = [0i8; 2048];
            let mut mixed_sc = [0.0f32; 64];
            let mut mixed_sum = [0i32; 64];
            if layer.exps_had == layer.shexp_in_had {
                mixed_q[..hs].copy_from_slice(&self.act_q[..hs]);
                mixed_sc[..hs / 32].copy_from_slice(&self.act_sc[..hs / 32]);
                mixed_sum[..hs / 32].copy_from_slice(&self.act_sum[..hs / 32]);
            } else {
                prep_act_rot(
                    &self.mixed_in[..hs],
                    layer.exps_had,
                    &mut self.rot_buf,
                    &mut mixed_q,
                    &mut mixed_sc,
                    &mut mixed_sum,
                );
            }

            prep_act_rot(
                &self.shexp_gate[..sh_inter],
                layer.shexp_down_had,
                &mut self.rot_buf,
                &mut self.act_q,
                &mut self.act_sc,
                &mut self.act_sum,
            );
            let sd_x = if layer.shexp_down_had > 0 { &self.rot_buf[..sh_inter] } else { &self.shexp_gate[..sh_inter] };
            let sd_v = model.weights.matrix(&layer.shexp_down)?;
            gemv_view_pool(
                &self.pool, sd_v, sd_x,
                &self.act_q[..sh_inter], &self.act_sc[..sh_inter / 32], &self.act_sum[..sh_inter / 32],
                &mut self.shexp_down,
            );
            for d in 0..hs {
                self.sublayer_out[d] = sh_scale * self.shexp_down[d];
            }

            // 2h. Top-8 Routed Experts in parallel (`.aegon` Q2_G32 with optional Hadamard, or zero-copy GGUF)
            if layer.has_aegon_exps {
                run_aegon_q2g32_moe_experts_parallel(
                    &self.pool,
                    &model.weights,
                    l,
                    layer.is_aegon_q2g64,
                    layer.exps_had,
                    &top[..top_k],
                    &mixed_q[..hs],
                    &mixed_sc[..hs / 32],
                    &mixed_sum[..hs / 32],
                    cfg.moe_intermediate_size,
                    hs,
                    &mut self.expert_outs,
                    &mut self.sublayer_out,
                )?;
            } else {
                run_moe_experts_parallel(
                    &self.pool,
                    &model.weights,
                    &layer.ffn_gate_exps,
                    &layer.ffn_up_exps,
                    &layer.ffn_down_exps,
                    &top[..top_k],
                    &self.mixed_in,
                    &mixed_q[..hs],
                    &mixed_sc[..hs / 32],
                    &mixed_sum[..hs / 32],
                    cfg.moe_intermediate_size,
                    hs,
                    &mut self.expert_outs,
                    &mut self.sublayer_out,
                )?;
            }

            // 2i. Inject MoE output into 4 Hyper-Connection streams
            for s in 0..hc {
                let w = ffn_inj[s];
                let off = s * hs;
                for d in 0..hs {
                    self.h_streams[off + d] += self.sublayer_out[d] * w;
                }
            }
        }

        self.pos += 1;
        if !compute_logits {
            return Ok(());
        }

        // 3. Final Hyper-Connection collapse (output_hc_norm/down/up -> [2048]) + lm_head
        self.run_hc_mix(
            &model.weights,
            &model.output_hc_norm,
            &model.output_hc_down,
            &model.output_hc_up,
            false,
        )?;
        self.quantize_act(&self.mixed_in.clone());
        let lm_v = model.weights.matrix(&model.lm_head_name)?;
        gemv_view_pool(
            &self.pool,
            lm_v,
            &self.mixed_in,
            &self.act_q[..hs],
            &self.act_sc[..hs / 32],
            &self.act_sum[..hs / 32],
            &mut self.logits,
        );
        Ok(())
    }
}
