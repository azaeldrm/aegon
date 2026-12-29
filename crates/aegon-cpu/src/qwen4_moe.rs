use std::sync::Arc;

use aegon_core::config::Qwen4MoeConfig;
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenDeviceView, AuxHiddenSink};
use aegon_core::gguf_quant::dot_gguf_row;
use aegon_core::kv_cache::{PagedQ8KvCache, QsaIndexerState};
use aegon_core::quant::{
    fwht_inplace, q2_g32_scales_offset, q2_g64_scales_offset, q3_g32_hi1_offset,
    q3_g32_scales_offset, q4_g32_scales_offset, quantize_act_q8_g32,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{ExpertDType, TensorView, WeightSource};

use crate::kernels::{
    dot_q2_g32_row, dot_q2_g64_row, dot_q3_g32_row, dot_q4_g32_row, f32_gemv, gemv_view_pool,
    rmsnorm,
};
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
    key_proj: String,
    value_proj: String,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

enum LayerSpec {
    DeltaNet {
        attn_qkv_gate: String,
        in_had: u32,
        ssm_beta_alpha: Vec<f32>,
        ssm_out: String,
        out_had: u32,
        ssm_conv1d: Vec<f32>,
        ssm_a: Vec<f32>,
        ssm_dt_bias: Vec<f32>,
        ssm_norm: Vec<f32>,
    },
    FullAttn {
        attn_q: String,
        attn_k: String,
        attn_v: String,
        in_had: u32,
        attn_o: String,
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
    hc_attn_down_inject: String,
    hc_attn_up: String,
    spec: LayerSpec,
    hc_ffn_norm: Vec<f32>,
    hc_ffn_down_inject: String,
    hc_ffn_up: String,
    router: Vec<f32>,
    ffn_gate_exps: String,
    ffn_up_exps: String,
    ffn_down_exps: String,
    has_aegon_exps: bool,
    has_fitq_exps: bool,
    exps_had: u32,
    shexp_gate_inp: Vec<f32>,
    shexp_gate: String,
    shexp_up: String,
    shexp_in_had: u32,
    shexp_down: String,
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
        if cfg.ple_layers.len() > 1 {
            return Err(format!(
                "Qwen4MoeCpuModel supports at most 1 PLE layer, got {} ({:?})",
                cfg.ple_layers.len(),
                cfg.ple_layers
            ));
        }
        if !cfg.ple_layers.is_empty() && aegon_core::mem_guard::ple_random_enabled() {
            let _ = weights.advise_tensor_random("per_layer_token_embd.weight");
        }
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

            let has_aegon_exps = weights.has_aegon_experts(l);
            let has_fitq_exps = weights.has_fitq_experts(l);
            let exps_had = if has_aegon_exps {
                weights.layer_expert_had_log2(l)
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
                has_fitq_exps,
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
    conv_hist: Vec<f32>,
    s_mat: Vec<f32>,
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
    prev_tokens: [u32; 2],
    conv_hist: Vec<f32>,
    ring_pos: usize,
    state_len: usize,
    dilation: usize,
}

pub fn run_fitq_moe_experts_parallel(
    pool: &CpuPool,
    weights: &WeightSource,
    layer: usize,
    selected: &[(usize, f32)],
    mixed_in: &[f32],
    inter: usize,
    hs: usize,
    expert_outs: &mut [f32],
    out_sum: &mut [f32],
) -> Result<(), String> {
    if mixed_in.len() != hs {
        return Err(format!("FITQ MoE mixed_in len {} != hs {hs}", mixed_in.len()));
    }
    let top_k = selected.len();
    let mut blobs: Vec<&[u8]> = Vec::with_capacity(top_k);
    for &(eid, _) in selected {
        let hdr = weights.fitq_expert_header(layer, eid)?;
        hdr.validate_against_dims(hs, inter)?;
        blobs.push(weights.fitq_expert_bytes(layer, eid)?);
    }

    struct FitqMoeJob<'a> {
        blobs: &'a [&'a [u8]],
        mixed_in: &'a [f32],
        hs: usize,
        outs_ptr: usize,
        top_k: usize,
        first_err: std::sync::Mutex<Option<String>>,
    }

    fn fitq_moe_worker(tid: usize, n_threads: usize, ctx_ptr: usize) {
        let c = unsafe { &*(ctx_ptr as *const FitqMoeJob) };
        let hs = c.hs;
        let mut k = tid;
        while k < c.top_k {
            let out_slice = unsafe {
                core::slice::from_raw_parts_mut((c.outs_ptr as *mut f32).add(k * hs), hs)
            };
            if let Err(e) = aegon_core::fitq::run_fitq_expert_record_a8(c.blobs[k], c.mixed_in, out_slice) {
                let mut g = c.first_err.lock().unwrap();
                if g.is_none() {
                    *g = Some(e);
                }
                return;
            }
            k += n_threads;
        }
    }

    let job = FitqMoeJob {
        blobs: &blobs,
        mixed_in,
        hs,
        outs_ptr: expert_outs.as_mut_ptr() as usize,
        top_k,
        first_err: std::sync::Mutex::new(None),
    };
    pool.dispatch(&job, fitq_moe_worker);
    if let Some(e) = job.first_err.into_inner().unwrap() {
        return Err(e);
    }

    for (k, &(_, weight)) in selected.iter().enumerate() {
        let eo = &expert_outs[k * hs..(k + 1) * hs];
        for i in 0..hs {
            out_sum[i] += weight * eo[i];
        }
    }
    Ok(())
}

pub fn run_aegon_moe_experts_parallel(
    pool: &CpuPool,
    weights: &WeightSource,
    layer: usize,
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
    let mut entries: Vec<(ExpertDType, &[u8])> = Vec::with_capacity(top_k);
    for &(eid, _) in selected {
        let dtype = weights.expert_dtype(layer, eid)?;
        let blob = weights.expert_bytes(layer, eid)?;
        entries.push((dtype, blob));
    }

    struct AegonMoeJob<'a> {
        entries: &'a [(ExpertDType, &'a [u8])],
        xq: &'a [i8],
        xsc: &'a [f32],
        xsum: &'a [i32],
        inter: usize,
        hs: usize,
        had_log2: u32,
        outs_ptr: usize,
        top_k: usize,
    }

    #[inline]
    fn dot_expert_mat_row(
        dtype: ExpertDType,
        mat: &[u8],
        rows: usize,
        cols: usize,
        r: usize,
        xq: &[i8],
        xsc: &[f32],
        xsum: &[i32],
    ) -> f32 {
        match dtype {
            ExpertDType::Q2G64 => {
                let q_stride = cols / 4;
                let s_stride = (cols / 64) * 2;
                let sc_off = q2_g64_scales_offset(rows, cols);
                dot_q2_g64_row(
                    &mat[r * q_stride..(r + 1) * q_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    xq,
                    xsc,
                    xsum,
                )
            }
            ExpertDType::Q2G32 => {
                let q_stride = cols / 4;
                let s_stride = (cols / 32) * 2;
                let sc_off = q2_g32_scales_offset(rows, cols);
                dot_q2_g32_row(
                    &mat[r * q_stride..(r + 1) * q_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    xq,
                    xsc,
                    xsum,
                )
            }
            ExpertDType::Q3G32 => {
                let lo2_stride = cols / 4;
                let hi1_stride = cols / 8;
                let s_stride = (cols / 32) * 2;
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                dot_q3_g32_row(
                    &mat[r * lo2_stride..(r + 1) * lo2_stride],
                    &mat[hi1_off + r * hi1_stride..hi1_off + (r + 1) * hi1_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    xq,
                    xsc,
                    xsum,
                )
            }
            ExpertDType::Q4G32 => {
                let q_stride = cols / 2;
                let s_stride = (cols / 32) * 2;
                let sc_off = q4_g32_scales_offset(rows, cols);
                dot_q4_g32_row(
                    &mat[r * q_stride..(r + 1) * q_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    xq,
                    xsc,
                    xsum,
                )
            }
        }
    }

    fn aegon_moe_worker(tid: usize, n_threads: usize, ctx_ptr: usize) {
        let c = unsafe { &*(ctx_ptr as *const AegonMoeJob) };
        let inter = c.inter;
        let hs = c.hs;
        let mut gate_buf = vec![0.0f32; inter];
        let mut act_q = vec![0i8; inter];
        let mut act_sc = vec![0.0f32; inter / 32];
        let mut act_sum = vec![0i32; inter / 32];

        let mut k = tid;
        while k < c.top_k {
            let (dtype, blob) = c.entries[k];
            let g_bytes = dtype.gate_bytes(hs, inter);
            let u_bytes = g_bytes;
            let d_bytes = dtype.down_bytes(hs, inter);
            let g_blob = &blob[..g_bytes];
            let u_blob = &blob[g_bytes..g_bytes + u_bytes];
            let d_blob = &blob[g_bytes + u_bytes..g_bytes + u_bytes + d_bytes];

            for r in 0..inter {
                let gv = dot_expert_mat_row(dtype, g_blob, inter, hs, r, c.xq, c.xsc, c.xsum);
                let uv = dot_expert_mat_row(dtype, u_blob, inter, hs, r, c.xq, c.xsc, c.xsum);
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
                out_slice[r] =
                    dot_expert_mat_row(dtype, d_blob, hs, inter, r, &act_q, &act_sc, &act_sum);
            }
            k += n_threads;
        }
    }

    let job = AegonMoeJob {
        entries: &entries,
        xq,
        xsc,
        xsum,
        inter,
        hs,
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
    h_streams: Vec<f32>,
    hc_norm_buf: Vec<f32>,
    hc_down_inj: Vec<f32>,
    hc_down_act: Vec<f32>,
    hc_up_buf: Vec<f32>,
    mixed_in: Vec<f32>,
    ple_emb: Vec<f32>,
    ple_key: Vec<f32>,
    ple_key_n: Vec<f32>,
    ple_query_n: Vec<f32>,
    ple_val: Vec<f32>,
    ple_gv: Vec<f32>,
    ple_gv_n: Vec<f32>,
    qkv_gate_buf: Vec<f32>,
    beta_alpha: Vec<f32>,
    conv_out: Vec<f32>,
    ssm_y: Vec<f32>,
    q_gate_buf: Vec<f32>,
    q_buf: Vec<f32>,
    gate_attn: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_out: Vec<f32>,
    sublayer_out: Vec<f32>,
    router_logits: Vec<f32>,
    shexp_gate: Vec<f32>,
    shexp_up: Vec<f32>,
    shexp_down: Vec<f32>,
    expert_outs: Vec<f32>,
    scores: Vec<f32>,
    qsa_q_buf: Vec<f32>,
    qsa_k_buf: Vec<f32>,
    qsa_indices: Vec<usize>,
    rot_buf: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    cos_buf: Vec<f32>,
    sin_buf: Vec<f32>,
    last_routed_experts: Vec<[u16; 16]>,
    aux_hidden_layers: Vec<usize>,
    aux_layer_slot: Vec<Option<usize>>,
    verify_aux_hidden_buf: Vec<f32>,
    verify_aux_hidden_rows: usize,
    prefill_aux_buf: Vec<f32>,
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
            last_routed_experts: vec![[0u16; 16]; cfg.num_hidden_layers],
            aux_hidden_layers: Vec::new(),
            aux_layer_slot: vec![None; cfg.num_hidden_layers + 1],
            verify_aux_hidden_buf: Vec::new(),
            verify_aux_hidden_rows: 0,
            prefill_aux_buf: Vec::new(),
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        }
    }

    pub fn supports_aux_hidden(&self) -> bool {
        true
    }

    pub fn aux_hidden_layers(&self) -> &[usize] {
        &self.aux_hidden_layers
    }

    pub fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        let n_layers = self.model.cfg.num_hidden_layers;
        let hs = self.model.cfg.hidden_size;
        let mut slots = vec![None; n_layers + 1];
        for (slot, &l) in layers.iter().enumerate() {
            if l > n_layers {
                return Err(format!(
                    "set_aux_hidden_layers: layer {l} > num_hidden_layers {n_layers}"
                ));
            }
            if slots[l].is_some() {
                return Err(format!("set_aux_hidden_layers: duplicate layer {l}"));
            }
            slots[l] = Some(slot);
        }
        self.aux_hidden_layers = layers.to_vec();
        self.aux_layer_slot = slots;
        self.verify_aux_hidden_rows = 0;
        if layers.is_empty() {
            self.verify_aux_hidden_buf.clear();
            self.verify_aux_hidden_buf.shrink_to_fit();
            self.prefill_aux_buf.clear();
            self.prefill_aux_buf.shrink_to_fit();
        } else {
            self.verify_aux_hidden_buf.resize(layers.len() * hs, 0.0);
        }
        Ok(())
    }

    pub fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        if self.aux_hidden_layers.is_empty() || row >= self.verify_aux_hidden_rows {
            return &[];
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        &self.verify_aux_hidden_buf[row * aux_dim..(row + 1) * aux_dim]
    }

    pub fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        None
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_tokens_with_aux(tokens, None)
    }

    pub fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        mut aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err("context length exceeded".into());
        }
        if aux_sink.is_some() && self.aux_hidden_layers.is_empty() {
            return Err("prefill_tokens_with_aux called without set_aux_hidden_layers".into());
        }
        let initial_pos = self.pos;
        let stream_aux = aux_sink.is_some() && !self.aux_hidden_layers.is_empty();
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        let chunk_cap = 32usize;
        if stream_aux {
            self.prefill_aux_buf
                .resize(tokens.len().min(chunk_cap) * aux_dim, 0.0);
        }
        let mut chunk_start = initial_pos;
        let mut chunk_len = 0usize;
        for (i, &tok) in tokens.iter().enumerate() {
            let is_last = i + 1 == tokens.len();
            if let Err(e) = self.forward_token(tok, is_last) {
                if let Some(sink) = aux_sink.as_deref_mut() {
                    sink.rollback(initial_pos);
                }
                return Err(e);
            }
            if stream_aux {
                let dst = &mut self.prefill_aux_buf[chunk_len * aux_dim..(chunk_len + 1) * aux_dim];
                dst.copy_from_slice(&self.verify_aux_hidden_buf[..aux_dim]);
                chunk_len += 1;
                if chunk_len == chunk_cap || is_last {
                    let res = aux_sink.as_deref_mut().unwrap().on_aux_chunk(
                        chunk_start,
                        chunk_len,
                        AuxHiddenChunk::HostF32(&self.prefill_aux_buf[..chunk_len * aux_dim]),
                    );
                    if let Err(e) = res {
                        aux_sink.as_deref_mut().unwrap().rollback(initial_pos);
                        return Err(e);
                    }
                    chunk_start += chunk_len;
                    chunk_len = 0;
                }
            }
        }
        Ok(())
    }

    pub fn last_routed_experts(&self) -> &[[u16; 16]] {
        &self.last_routed_experts
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.verify_aux_hidden_rows = 0;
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
            self.h_streams[c] += self.ple_gv[c] + silu(conv);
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
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let eps = cfg.rms_norm_eps;

        model
            .weights
            .lookup_row_f32("token_embd.weight", token_id as usize, &mut self.mixed_in)?;
        for s in 0..hc {
            self.h_streams[s * hs..(s + 1) * hs].copy_from_slice(&self.mixed_in);
        }

        let pos_f = pos as f32;
        for (i, &inv_f) in model.inv_freq.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.cos_buf[i] = ang.cos();
            self.sin_buf[i] = ang.sin();
        }

        for l in 0..cfg.num_hidden_layers {
            let layer = &model.layers[l];

            if let Some(ple_w) = &layer.ple {
                self.run_ple_layer(token_id, ple_w)?;
            }

            let attn_inj = self.run_hc_mix(
                &model.weights,
                &layer.hc_attn_norm,
                &layer.hc_attn_down_inject,
                &layer.hc_attn_up,
                true,
            )?;

            if let Some(slot) = self.aux_layer_slot[l] {
                self.verify_aux_hidden_buf[slot * hs..(slot + 1) * hs]
                    .copy_from_slice(&self.mixed_in);
            }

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

            for s in 0..hc {
                let w = attn_inj[s];
                let off = s * hs;
                for d in 0..hs {
                    self.h_streams[off + d] += self.sublayer_out[d] * w;
                }
            }

            let ffn_inj = self.run_hc_mix(
                &model.weights,
                &layer.hc_ffn_norm,
                &layer.hc_ffn_down_inject,
                &layer.hc_ffn_up,
                true,
            )?;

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
            for (k, pair) in top[..top_k].iter_mut().enumerate() {
                pair.1 *= inv_top;
                self.last_routed_experts[l][k] = pair.0 as u16;
            }

            let sh_inter = cfg.shared_expert_intermediate_size;
            let mut sh_dot = 0.0f32;
            for d in 0..hs {
                sh_dot += self.mixed_in[d] * layer.shexp_gate_inp[d];
            }
            let sh_scale = sigmoid(sh_dot);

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

            if layer.has_fitq_exps {
                run_fitq_moe_experts_parallel(
                    &self.pool,
                    &model.weights,
                    l,
                    &top[..top_k],
                    &self.mixed_in[..hs],
                    cfg.moe_intermediate_size,
                    hs,
                    &mut self.expert_outs,
                    &mut self.sublayer_out,
                )?;
            } else if layer.has_aegon_exps {
                run_aegon_moe_experts_parallel(
                    &self.pool,
                    &model.weights,
                    l,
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

            for s in 0..hc {
                let w = ffn_inj[s];
                let off = s * hs;
                for d in 0..hs {
                    self.h_streams[off + d] += self.sublayer_out[d] * w;
                }
            }
        }

        self.pos += 1;
        let final_slot = self.aux_layer_slot[cfg.num_hidden_layers];
        if compute_logits || final_slot.is_some() {
            self.run_hc_mix(
                &model.weights,
                &model.output_hc_norm,
                &model.output_hc_down,
                &model.output_hc_up,
                false,
            )?;
            if let Some(slot) = final_slot {
                self.verify_aux_hidden_buf[slot * hs..(slot + 1) * hs]
                    .copy_from_slice(&self.mixed_in);
            }
        }
        self.verify_aux_hidden_rows = if self.aux_hidden_layers.is_empty() { 0 } else { 1 };
        if !compute_logits {
            return Ok(());
        }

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

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::format::{AegonWriter, ArchId, DType, encode_expert_map_entry};
    use aegon_core::quant::{
        dequantize_row_q2_g32, dequantize_row_q2_g64, dequantize_row_q3_g32_bytes,
        dequantize_row_q4_g32, quantize_matrix_q2_g32, quantize_matrix_q2_g64,
        quantize_matrix_q3_g32, quantize_matrix_q4_g32,
    };

    fn gen_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut st = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            let u = ((st >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            out.push(u * scale);
        }
        out
    }

    fn pack_expert_record(
        dtype: ExpertDType,
        wg: &[f32],
        wu: &[f32],
        wd: &[f32],
        hs: usize,
        inter: usize,
    ) -> Vec<u8> {
        let pack_mat = |w: &[f32], r: usize, c: usize| -> Vec<u8> {
            match dtype {
                ExpertDType::Q2G64 => quantize_matrix_q2_g64(w, r, c),
                ExpertDType::Q2G32 => quantize_matrix_q2_g32(w, r, c),
                ExpertDType::Q3G32 => quantize_matrix_q3_g32(w, r, c),
                ExpertDType::Q4G32 => quantize_matrix_q4_g32(w, r, c),
            }
        };
        let mut rec = pack_mat(wg, inter, hs);
        rec.extend_from_slice(&pack_mat(wu, inter, hs));
        rec.extend_from_slice(&pack_mat(wd, hs, inter));
        assert_eq!(rec.len(), dtype.record_bytes(hs, inter));
        rec
    }

    fn dequant_mat(dtype: ExpertDType, bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * cols];
        match dtype {
            ExpertDType::Q2G64 => {
                let sc_off = q2_g64_scales_offset(rows, cols);
                let qs = cols / 4;
                let ss = (cols / 64) * 2;
                for r in 0..rows {
                    dequantize_row_q2_g64(
                        &bytes[r * qs..(r + 1) * qs],
                        &bytes[sc_off + r * ss..sc_off + (r + 1) * ss],
                        &mut out[r * cols..(r + 1) * cols],
                    );
                }
            }
            ExpertDType::Q2G32 => {
                let sc_off = q2_g32_scales_offset(rows, cols);
                let qs = cols / 4;
                let ss = (cols / 32) * 2;
                for r in 0..rows {
                    dequantize_row_q2_g32(
                        &bytes[r * qs..(r + 1) * qs],
                        &bytes[sc_off + r * ss..sc_off + (r + 1) * ss],
                        &mut out[r * cols..(r + 1) * cols],
                    );
                }
            }
            ExpertDType::Q3G32 => {
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let lo2_s = cols / 4;
                let hi1_s = cols / 8;
                let ss = (cols / 32) * 2;
                for r in 0..rows {
                    dequantize_row_q3_g32_bytes(
                        &bytes[r * lo2_s..(r + 1) * lo2_s],
                        &bytes[hi1_off + r * hi1_s..hi1_off + (r + 1) * hi1_s],
                        &bytes[sc_off + r * ss..sc_off + (r + 1) * ss],
                        &mut out[r * cols..(r + 1) * cols],
                    );
                }
            }
            ExpertDType::Q4G32 => {
                let sc_off = q4_g32_scales_offset(rows, cols);
                let qs = cols / 2;
                let ss = (cols / 32) * 2;
                for r in 0..rows {
                    dequantize_row_q4_g32(
                        &bytes[r * qs..(r + 1) * qs],
                        &bytes[sc_off + r * ss..sc_off + (r + 1) * ss],
                        &mut out[r * cols..(r + 1) * cols],
                    );
                }
            }
        }
        out
    }

    #[test]
    fn mixed_experts_cpu_parity_against_dequant_reference() {
        let hs = 128usize;
        let inter = 64usize;
        let dtypes = [
            ExpertDType::Q2G64,
            ExpertDType::Q3G32,
            ExpertDType::Q2G32,
            ExpertDType::Q4G32,
        ];

        for had_log2 in [0u32, 6u32] {
            let mut recs = Vec::new();
            for (eid, &dt) in dtypes.iter().enumerate() {
                let mut wg = gen_vec(inter * hs, 100 + eid as u64 * 10, 0.3);
                let mut wu = gen_vec(inter * hs, 200 + eid as u64 * 10, 0.3);
                let mut wd = gen_vec(hs * inter, 300 + eid as u64 * 10, 0.3);
                if had_log2 > 0 {
                    for r in 0..inter {
                        fwht_inplace(&mut wg[r * hs..(r + 1) * hs], had_log2);
                        fwht_inplace(&mut wu[r * hs..(r + 1) * hs], had_log2);
                    }
                    for r in 0..hs {
                        fwht_inplace(&mut wd[r * inter..(r + 1) * inter], had_log2);
                    }
                }
                recs.push(pack_expert_record(dt, &wg, &wu, &wd, hs, inter));
            }

            let path = std::env::temp_dir().join(format!(
                "aegon_cpu_mixed_exp_parity_h{had_log2}_{}.aegon",
                std::process::id()
            ));
            {
                let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, b"{}", b"").unwrap();
                let mut map_bytes = Vec::new();
                for (eid, &dt) in dtypes.iter().enumerate() {
                    wr.add_tensor_with_flags(
                        &dt.tensor_name(0),
                        dt.dtype(),
                        &[1, recs[eid].len() as u64],
                        had_log2,
                        &recs[eid],
                    )
                    .unwrap();
                    let entry = encode_expert_map_entry(dt, 0).unwrap();
                    map_bytes.extend_from_slice(&entry.to_le_bytes());
                }
                wr.add_tensor("blk.0.exps_map", DType::U16, &[dtypes.len() as u64], &map_bytes)
                    .unwrap();
                wr.finish().unwrap();
            }

            let ws = WeightSource::open(&path).unwrap();
            let _ = std::fs::remove_file(&path);

            let x = gen_vec(hs, 999, 1.0);
            let mut rot_buf = vec![0.0f32; hs];
            let mut xq = vec![0i8; hs];
            let mut xsc = vec![0.0f32; hs / 32];
            let mut xsum = vec![0i32; hs / 32];
            prep_act_rot(&x, had_log2, &mut rot_buf, &mut xq, &mut xsc, &mut xsum);

            let selected = [(0, 0.35f32), (1, 0.30), (2, 0.20), (3, 0.15)];
            let pool = CpuPool::new(2);
            let mut expert_outs = vec![0.0f32; selected.len() * hs];
            let mut out_cpu = vec![0.0f32; hs];
            run_aegon_moe_experts_parallel(
                &pool,
                &ws,
                0,
                had_log2,
                &selected,
                &xq,
                &xsc,
                &xsum,
                inter,
                hs,
                &mut expert_outs,
                &mut out_cpu,
            )
            .unwrap();

            let mut x_qdeq = vec![0.0f32; hs];
            for g in 0..(hs / 32) {
                for j in 0..32 {
                    x_qdeq[g * 32 + j] = (xq[g * 32 + j] as f32) * xsc[g];
                }
            }
            let mut out_ref = vec![0.0f32; hs];
            for &(eid, rw) in &selected {
                let dt = dtypes[eid];
                let blob = &recs[eid];
                let gb = dt.gate_bytes(hs, inter);
                let db = dt.down_bytes(hs, inter);
                let wg_d = dequant_mat(dt, &blob[..gb], inter, hs);
                let wu_d = dequant_mat(dt, &blob[gb..2 * gb], inter, hs);
                let wd_d = dequant_mat(dt, &blob[2 * gb..2 * gb + db], hs, inter);

                let mut gate_buf = vec![0.0f32; inter];
                for r in 0..inter {
                    let gv: f32 = (0..hs).map(|c| wg_d[r * hs + c] * x_qdeq[c]).sum();
                    let uv: f32 = (0..hs).map(|c| wu_d[r * hs + c] * x_qdeq[c]).sum();
                    gate_buf[r] = silu(gv) * uv;
                }
                if had_log2 > 0 {
                    fwht_inplace(&mut gate_buf, had_log2);
                }
                let mut aq = vec![0i8; inter];
                let mut asc = vec![0.0f32; inter / 32];
                let mut asum = vec![0i32; inter / 32];
                quantize_act_q8_g32(&gate_buf, &mut aq, &mut asc, &mut asum);
                let mut a_qdeq = vec![0.0f32; inter];
                for g in 0..(inter / 32) {
                    for j in 0..32 {
                        a_qdeq[g * 32 + j] = (aq[g * 32 + j] as f32) * asc[g];
                    }
                }
                for r in 0..hs {
                    let dv: f32 = (0..inter).map(|c| wd_d[r * inter + c] * a_qdeq[c]).sum();
                    out_ref[r] += rw * dv;
                }
            }

            let mut max_diff = 0.0f32;
            for i in 0..hs {
                max_diff = max_diff.max((out_cpu[i] - out_ref[i]).abs());
            }
            assert!(
                max_diff < 1e-4,
                "mixed CPU expert parity mismatch (had_log2={had_log2}): max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn synthetic_qwen4_moe_full_forward_mixed_vs_homogeneous_parity() {
        use aegon_core::quant::{q4_row_stride_bytes, quantize_row_packed_q4_g32};

        let hs = 64usize;
        let hc = 2usize;
        let hc_hs = hs * hc;
        let hc_lr = 32usize;
        let inter = 64usize;
        let n_experts = 4usize;
        let topk = 2usize;
        let vocab = 8usize;

        let cfg = Qwen4MoeConfig {
            vocab_size: vocab,
            hidden_size: hs,
            num_hidden_layers: 1,
            hc_count: hc,
            hc_lowrank: hc_lr,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            rotary_dim: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers: vec![false],
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: n_experts,
            num_experts_per_tok: topk,
            moe_intermediate_size: inter,
            shared_expert_intermediate_size: inter,
            ple_layers: vec![],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_head_dim: 32,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![],
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
        };
        let cfg_bytes = cfg.to_json_bytes();
        let tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: vec![],
            byte_tokens: [0u32; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
        };
        let tok_bytes = tok.to_bytes();

        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let q4_mat = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            quantize_matrix_q4_g32(&gen_vec(r * c, seed, 0.15), r, c)
        };
        let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            let vals = gen_vec(r * c, seed, 0.25);
            let rs = q4_row_stride_bytes(c);
            let mut out = vec![0u8; r * rs];
            for row in 0..r {
                quantize_row_packed_q4_g32(&vals[row * c..(row + 1) * c], &mut out[row * rs..(row + 1) * rs]);
            }
            out
        };

        let exp_w: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_experts)
            .map(|e| {
                let mut wg = gen_vec(inter * hs, 1000 + e as u64 * 3, 0.2);
                let mut wu = gen_vec(inter * hs, 1001 + e as u64 * 3, 0.2);
                let mut wd = gen_vec(hs * inter, 1002 + e as u64 * 3, 0.2);
                for r in 0..inter {
                    fwht_inplace(&mut wg[r * hs..(r + 1) * hs], 6);
                    fwht_inplace(&mut wu[r * hs..(r + 1) * hs], 6);
                }
                for r in 0..hs {
                    fwht_inplace(&mut wd[r * inter..(r + 1) * inter], 6);
                }
                (wg, wu, wd)
            })
            .collect();

        let write_model = |path: &std::path::Path, expert_mode: u8| {
            let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg_bytes, &tok_bytes).unwrap();
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
            wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &q4_mat(vocab, hs, 2)).unwrap();
            wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &q4_mat(hc_lr, hc_hs, 3)).unwrap();
            wr.add_tensor("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 4)).unwrap();

            wr.add_tensor("blk.0.hc_attn_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("blk.0.hc_attn_down_inject.weight", DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, 5)).unwrap();
            wr.add_tensor("blk.0.hc_attn_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 6)).unwrap();
            wr.add_tensor("blk.0.attn_q.weight", DType::Q4G32, &[(2 * 32 * 2) as u64, hs as u64], &q4_mat(2 * 32 * 2, hs, 7)).unwrap();
            wr.add_tensor("blk.0.attn_k.weight", DType::Q4G32, &[32, hs as u64], &q4_mat(32, hs, 8)).unwrap();
            wr.add_tensor("blk.0.attn_v.weight", DType::Q4G32, &[32, hs as u64], &q4_mat(32, hs, 9)).unwrap();
            wr.add_tensor("blk.0.attn_output.weight", DType::Q4G32, &[hs as u64, 64], &q4_mat(hs, 64, 10)).unwrap();
            wr.add_tensor("blk.0.attn_q_norm.weight", DType::F32, &[32], &f32_bytes(&[1.0; 32])).unwrap();
            wr.add_tensor("blk.0.attn_k_norm.weight", DType::F32, &[32], &f32_bytes(&[1.0; 32])).unwrap();

            wr.add_tensor("blk.0.hc_ffn_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("blk.0.hc_ffn_down_inject.weight", DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, 11)).unwrap();
            wr.add_tensor("blk.0.hc_ffn_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 12)).unwrap();
            wr.add_tensor("blk.0.ffn_gate_inp.weight", DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, 13, 0.3))).unwrap();
            wr.add_tensor("blk.0.ffn_gate_inp_shexp.weight", DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, 14, 0.2))).unwrap();
            wr.add_tensor("blk.0.ffn_gate_shexp.weight", DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, 15)).unwrap();
            wr.add_tensor("blk.0.ffn_up_shexp.weight", DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, 16)).unwrap();
            wr.add_tensor("blk.0.ffn_down_shexp.weight", DType::Q4G32, &[hs as u64, inter as u64], &q4_mat(hs, inter, 17)).unwrap();

            match expert_mode {
                0 => {
                    let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
                    let mut blob = Vec::new();
                    for (wg, wu, wd) in &exp_w {
                        blob.extend_from_slice(&pack_expert_record(ExpertDType::Q3G32, wg, wu, wd, hs, inter));
                    }
                    wr.add_tensor_with_flags("blk.0.exps_q3g32", DType::Q3G32, &[n_experts as u64, stride as u64], 6, &blob).unwrap();
                }
                1 => {
                    let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
                    let perm = [3usize, 1, 0, 2];
                    let mut blob = Vec::new();
                    let mut map_u16 = [0u16; 4];
                    for (local_idx, &eid) in perm.iter().enumerate() {
                        let (wg, wu, wd) = &exp_w[eid];
                        blob.extend_from_slice(&pack_expert_record(ExpertDType::Q3G32, wg, wu, wd, hs, inter));
                        map_u16[eid] = encode_expert_map_entry(ExpertDType::Q3G32, local_idx).unwrap();
                    }
                    let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
                    wr.add_tensor_with_flags("blk.0.exps_q3g32", DType::Q3G32, &[n_experts as u64, stride as u64], 6, &blob).unwrap();
                    wr.add_tensor("blk.0.exps_map", DType::U16, &[n_experts as u64], &map_bytes).unwrap();
                }
                _ => {
                    let s2 = ExpertDType::Q2G64.record_bytes(hs, inter);
                    let s3 = ExpertDType::Q3G32.record_bytes(hs, inter);
                    let mut b2 = Vec::new();
                    let mut b3 = Vec::new();
                    for &eid in &[0usize, 2] {
                        let (wg, wu, wd) = &exp_w[eid];
                        b2.extend_from_slice(&pack_expert_record(ExpertDType::Q2G64, wg, wu, wd, hs, inter));
                    }
                    for &eid in &[1usize, 3] {
                        let (wg, wu, wd) = &exp_w[eid];
                        b3.extend_from_slice(&pack_expert_record(ExpertDType::Q3G32, wg, wu, wd, hs, inter));
                    }
                    let map_u16 = [
                        encode_expert_map_entry(ExpertDType::Q2G64, 0).unwrap(),
                        encode_expert_map_entry(ExpertDType::Q3G32, 0).unwrap(),
                        encode_expert_map_entry(ExpertDType::Q2G64, 1).unwrap(),
                        encode_expert_map_entry(ExpertDType::Q3G32, 1).unwrap(),
                    ];
                    let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
                    wr.add_tensor_with_flags("blk.0.exps_q2g64", DType::Q2G64, &[2, s2 as u64], 6, &b2).unwrap();
                    wr.add_tensor_with_flags("blk.0.exps_q3g32", DType::Q3G32, &[2, s3 as u64], 6, &b3).unwrap();
                    wr.add_tensor("blk.0.exps_map", DType::U16, &[n_experts as u64], &map_bytes).unwrap();
                }
            }
            wr.finish().unwrap();
        };

        let p_hom = std::env::temp_dir().join(format!("aegon_cpu_q4m_hom_{}.aegon", std::process::id()));
        let p_map = std::env::temp_dir().join(format!("aegon_cpu_q4m_map_{}.aegon", std::process::id()));
        let p_mix = std::env::temp_dir().join(format!("aegon_cpu_q4m_mix_{}.aegon", std::process::id()));
        write_model(&p_hom, 0);
        write_model(&p_map, 1);
        write_model(&p_mix, 2);

        let run_logits = |p: &std::path::Path| -> Vec<f32> {
            let ws = WeightSource::open(p).unwrap();
            let model = Arc::new(Qwen4MoeCpuModel::load(ws).unwrap());
            let mut sess = Qwen4MoeCpuSession::new(model, 16, 2);
            sess.forward_token(2, false).unwrap();
            sess.forward_token(5, true).unwrap();
            sess.logits.clone()
        };

        let logits_hom = run_logits(&p_hom);
        let logits_map = run_logits(&p_map);
        let logits_mix = run_logits(&p_mix);

        for p in [p_hom, p_map, p_mix] {
            let _ = std::fs::remove_file(&p);
        }

        assert_eq!(logits_hom, logits_map, "permuted map with same dtype must match homogeneous logits bit-for-bit");
        assert!(logits_mix.iter().all(|v| v.is_finite()));
        let max_l = logits_hom
            .iter()
            .zip(logits_mix.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_l < 0.5, "mixed logits diverged too far from Q3_G32 reference: max_diff={max_l}");
    }

    #[test]
    fn qwen4_moe_cpu_load_rejects_multiple_ple_layers() {
        use aegon_core::config::Qwen4MoeConfig;
        use aegon_core::format::{AegonWriter, ArchId};
        use aegon_core::tokenizer::AegonTokenizer;

        let cfg = Qwen4MoeConfig {
            vocab_size: 16,
            hidden_size: 64,
            num_hidden_layers: 2,
            hc_count: 2,
            hc_lowrank: 32,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            rotary_dim: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers: vec![false, false],
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: 2,
            num_experts_per_tok: 1,
            moe_intermediate_size: 64,
            shared_expert_intermediate_size: 64,
            ple_layers: vec![0, 1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_head_dim: 32,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![],
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
        };
        let tok = AegonTokenizer {
            vocab: (0..16).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..16).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: vec![],
            byte_tokens: [0u32; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
        };
        let tmp = std::env::temp_dir().join(format!(
            "aegon_cpu_q4m_multi_ple_{}.aegon",
            std::process::id()
        ));
        {
            let wr = AegonWriter::create(&tmp, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes())
                .unwrap();
            wr.finish().unwrap();
        }
        let ws = WeightSource::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let err = Qwen4MoeCpuModel::load(ws)
            .err()
            .expect("multi-PLE config must be rejected");
        assert!(err.contains("at most 1 PLE layer"), "unexpected error: {err}");
    }

    #[test]
    fn qwen4_moe_cpu_aux_hidden_taps_all_ids_ple_and_prefill_sink() {
        use aegon_core::quant::{q4_row_stride_bytes, quantize_row_packed_q4_g32};

        struct RecordingSink {
            chunks: Vec<(usize, usize, Vec<f32>)>,
        }
        impl AuxHiddenSink for RecordingSink {
            fn on_aux_chunk(
                &mut self,
                start_pos: usize,
                count: usize,
                chunk: AuxHiddenChunk<'_>,
            ) -> Result<(), String> {
                match chunk {
                    AuxHiddenChunk::HostF32(s) => {
                        self.chunks.push((start_pos, count, s.to_vec()));
                        Ok(())
                    }
                    AuxHiddenChunk::DeviceBuffer { .. } => Err("unexpected device buffer".into()),
                }
            }
        }

        let hs = 64usize;
        let hc = 2usize;
        let hc_hs = hs * hc;
        let hc_lr = 32usize;
        let inter = 64usize;
        let n_experts = 4usize;
        let topk = 2usize;
        let vocab = 12usize;
        let ple_h = 2usize;
        let ple_hd = 32usize;
        let ple_emb_dim = 2 * ple_h * ple_hd;

        let cfg = Qwen4MoeConfig {
            vocab_size: vocab,
            hidden_size: hs,
            num_hidden_layers: 2,
            hc_count: hc,
            hc_lowrank: hc_lr,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            rotary_dim: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers: vec![true, false],
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: n_experts,
            num_experts_per_tok: topk,
            moe_intermediate_size: inter,
            shared_expert_intermediate_size: inter,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: ple_h,
            ple_head_dim: ple_hd,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![131, 257, 521],
            ple_head_offsets: vec![0, 4, 8, 12],
            ple_head_vocab_sizes: vec![4, 4, 4, 4],
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
        };
        let tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: vec![],
            byte_tokens: [0u32; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let q4_mat = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            quantize_matrix_q4_g32(&gen_vec(r * c, seed, 0.15), r, c)
        };
        let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            let vals = gen_vec(r * c, seed, 0.25);
            let rs = q4_row_stride_bytes(c);
            let mut out = vec![0u8; r * rs];
            for row in 0..r {
                quantize_row_packed_q4_g32(
                    &vals[row * c..(row + 1) * c],
                    &mut out[row * rs..(row + 1) * rs],
                );
            }
            out
        };

        let path = std::env::temp_dir().join(format!(
            "aegon_cpu_q4m_aux_taps_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes()).unwrap();
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
            wr.add_tensor("per_layer_token_embd.weight", DType::Q4G32, &[16, ple_hd as u64], &rowpacked(16, ple_hd, 101)).unwrap();
            wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &q4_mat(vocab, hs, 2)).unwrap();
            wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &q4_mat(hc_lr, hc_hs, 3)).unwrap();
            wr.add_tensor("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 4)).unwrap();

            for l in 0..2usize {
                let p = format!("blk.{l}");
                let s = (l as u64 + 1) * 100;
                if l == 1 {
                    wr.add_tensor(&format!("{p}.ple_key.weight"), DType::Q4G32, &[hc_hs as u64, ple_emb_dim as u64], &q4_mat(hc_hs, ple_emb_dim, s + 1)).unwrap();
                    wr.add_tensor(&format!("{p}.ple_value.weight"), DType::Q4G32, &[hs as u64, ple_emb_dim as u64], &q4_mat(hs, ple_emb_dim, s + 2)).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_key.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_query.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_conv.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_conv1d.weight"), DType::F32, &[hc_hs as u64, 4], &f32_bytes(&gen_vec(hc_hs * 4, s + 3, 0.2))).unwrap();
                }
                wr.add_tensor(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s + 5)).unwrap();
                wr.add_tensor(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s + 6)).unwrap();
                if l == 0 {
                    let qkv_dim = cfg.ssm_qkv_dim();
                    let inner = cfg.ssm_inner_size;
                    wr.add_tensor(&format!("{p}.attn_qkv_gate.weight"), DType::Q4G32, &[(qkv_dim + inner) as u64, hs as u64], &q4_mat(qkv_dim + inner, hs, s + 7)).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_beta_alpha.weight"), DType::F32, &[(2 * cfg.ssm_num_v_heads) as u64, hs as u64], &f32_bytes(&gen_vec(2 * cfg.ssm_num_v_heads * hs, s + 8, 0.1))).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_out.weight"), DType::Q4G32, &[hs as u64, inner as u64], &q4_mat(hs, inner, s + 9)).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_conv1d.weight"), DType::F32, &[qkv_dim as u64, 4], &f32_bytes(&gen_vec(qkv_dim * 4, s + 10, 0.2))).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_a"), DType::F32, &[cfg.ssm_num_v_heads as u64], &f32_bytes(&[-0.5; 2])).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_dt.bias"), DType::F32, &[cfg.ssm_num_v_heads as u64], &f32_bytes(&[0.1; 2])).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_norm.weight"), DType::F32, &[cfg.ssm_v_head_dim() as u64], &f32_bytes(&[1.0; 32])).unwrap();
                } else {
                    wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[128, hs as u64], &q4_mat(128, hs, s + 7)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[32, hs as u64], &q4_mat(32, hs, s + 8)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[32, hs as u64], &q4_mat(32, hs, s + 9)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, 64], &q4_mat(hs, 64, s + 10)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[32], &f32_bytes(&[1.0; 32])).unwrap();
                    wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[32], &f32_bytes(&[1.0; 32])).unwrap();
                }
                wr.add_tensor(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s + 11)).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s + 12)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, s + 13, 0.3))).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, s + 14, 0.2))).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s + 15)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s + 16)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, inter as u64], &q4_mat(hs, inter, s + 17)).unwrap();
                let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
                let mut blob = Vec::new();
                for e in 0..n_experts {
                    let wg = gen_vec(inter * hs, s + 20 + e as u64 * 3, 0.2);
                    let wu = gen_vec(inter * hs, s + 21 + e as u64 * 3, 0.2);
                    let wd = gen_vec(hs * inter, s + 22 + e as u64 * 3, 0.2);
                    blob.extend_from_slice(&pack_expert_record(ExpertDType::Q3G32, &wg, &wu, &wd, hs, inter));
                }
                wr.add_tensor_with_flags(&format!("{p}.exps_q3g32"), DType::Q3G32, &[n_experts as u64, stride as u64], 0, &blob).unwrap();
            }
            wr.finish().unwrap();
        }

        let ws = WeightSource::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let model = Arc::new(Qwen4MoeCpuModel::load(ws).unwrap());

        let toks = [2u32, 5, 7, 3, 9];
        let mut s_plain = Qwen4MoeCpuSession::new(Arc::clone(&model), 16, 2);
        assert!(s_plain.supports_aux_hidden());
        assert!(s_plain.verify_aux_hidden_device().is_none());
        assert!(s_plain.verify_aux_hidden(0).is_empty());
        assert!(s_plain.set_aux_hidden_layers(&[3]).is_err());
        assert!(s_plain.set_aux_hidden_layers(&[1, 1]).is_err());
        for (i, &t) in toks.iter().enumerate() {
            s_plain.forward_token(t, i + 1 == toks.len()).unwrap();
        }

        let mut s_seq = Qwen4MoeCpuSession::new(Arc::clone(&model), 16, 2);
        s_seq.set_aux_hidden_layers(&[0, 1, 2]).unwrap();
        assert_eq!(s_seq.aux_hidden_layers(), &[0, 1, 2]);
        let mut seq_taps = Vec::new();
        for &t in &toks {
            s_seq.forward_token(t, true).unwrap();
            let row = s_seq.verify_aux_hidden(0);
            assert_eq!(row.len(), 3 * hs);
            assert!(row.iter().any(|&v| v != 0.0));
            seq_taps.extend_from_slice(row);
        }
        assert_eq!(s_seq.logits, s_plain.logits);

        let mut s_pre = Qwen4MoeCpuSession::new(Arc::clone(&model), 16, 2);
        let mut sink = RecordingSink { chunks: Vec::new() };
        assert!(s_pre.prefill_tokens_with_aux(&toks, Some(&mut sink)).is_err());
        s_pre.set_aux_hidden_layers(&[0, 1, 2]).unwrap();
        s_pre.prefill_tokens_with_aux(&toks, Some(&mut sink)).unwrap();
        assert_eq!(s_pre.logits, s_plain.logits);
        let pre_taps: Vec<f32> = sink.chunks.iter().flat_map(|(_, _, v)| v.iter().copied()).collect();
        assert_eq!(pre_taps.len(), seq_taps.len());
        assert_eq!(
            pre_taps.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            seq_taps.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        s_pre.set_aux_hidden_layers(&[]).unwrap();
        assert!(s_pre.aux_hidden_layers().is_empty());
        assert!(s_pre.verify_aux_hidden(0).is_empty());
    }

    #[test]
    fn synthetic_qwen4_moe_fitq_mixed_codes_1d_4k_forward_and_reference_parity() {
        use aegon_core::fitq::{
            FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, apply_signs_and_fwht_in_f32,
            decode_packed_rotated_f32, decode_plain8_rotated_f32, decode_signs,
            fitq_code_by_name, pack_fitq_expert_record_from_parts, quantize_a8_blk128,
            unrotate_weight_f64_to_f32,
        };
        use aegon_core::format::{
            EXPERT_ALIGN, TENSOR_FLAG_EXPERT_ALIGN_4K, align_up, encode_fitq_layer_dir,
        };
        use aegon_core::quant::{q4_row_stride_bytes, quantize_row_packed_q4_g32};

        let hs = 64usize;
        let hc = 2usize;
        let hc_hs = hs * hc;
        let hc_lr = 32usize;
        let inter = 64usize;
        let n_experts = 9usize;
        let topk = 4usize;
        let vocab = 32usize;
        let ple_hd = 32usize;
        let ple_ng = 3usize;
        let ple_emb_dim = (ple_ng - 1) * ple_hd;

        let cfg = Qwen4MoeConfig {
            vocab_size: vocab,
            hidden_size: hs,
            num_hidden_layers: 2,
            hc_count: hc,
            hc_lowrank: hc_lr,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers: vec![true, false],
            indexer_n_heads: 0,
            indexer_head_dim: 0,
            indexer_budget: 0,
            indexer_compress_ratio: 0,
            ssm_conv_kernel: 4,
            ssm_state_size: 16,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: n_experts,
            num_experts_per_tok: topk,
            moe_intermediate_size: inter,
            shared_expert_intermediate_size: inter,
            ple_layers: vec![1],
            ple_ngram_size: ple_ng,
            ple_heads_per_ngram: 1,
            ple_head_dim: ple_hd,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![1, 3, 5],
            ple_head_offsets: vec![0, 8],
            ple_head_vocab_sizes: vec![8, 8],
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
        };
        let tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: vec![],
            byte_tokens: [0u32; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let q4_mat = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            quantize_matrix_q4_g32(&gen_vec(r * c, seed, 0.15), r, c)
        };
        let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            let vals = gen_vec(r * c, seed, 0.25);
            let rs = q4_row_stride_bytes(c);
            let mut out = vec![0u8; r * rs];
            for row in 0..r {
                quantize_row_packed_q4_g32(
                    &vals[row * c..(row + 1) * c],
                    &mut out[row * rs..(row + 1) * rs],
                );
            }
            out
        };

        let specs: [(&str, usize, usize, usize, usize); 9] = [
            ("fq0p5", 64, 64, 64, 64),
            ("fq0p75", 64, 32, 32, 64),
            ("fq1", 32, 64, 64, 32),
            ("fq1p25", 1, 1, 1, 1),
            ("fq1p5", 64, 1, 64, 64),
            ("fq1p75", 1, 64, 1, 64),
            ("fq2", 32, 32, 64, 64),
            ("fq3", 64, 64, 32, 64),
            ("plain8", 64, 64, 64, 64),
        ];

        struct ExpMeta {
            code_id: u8,
            unit: f32,
            gu_raw: Vec<u8>,
            dn_raw: Vec<u8>,
            gu_sr: Vec<f32>,
            dn_sr: Vec<f32>,
            gu_ri: usize,
            gu_ro: usize,
            dn_ri: usize,
            dn_ro: usize,
            gu_in_sw: Option<Vec<u32>>,
            gu_out_sw: Option<Vec<u32>>,
            dn_in_sw: Option<Vec<u32>>,
            dn_out_sw: Option<Vec<u32>>,
            rec: Vec<u8>,
        }

        let make_exp = |seed: u64, spec: (&str, usize, usize, usize, usize)| -> ExpMeta {
            let (cname, gu_ri, gu_ro, dn_ri, dn_ro) = spec;
            let (code_id, unit, gu_raw, dn_raw) = if cname == "plain8" {
                let g: Vec<u8> = (0..(2 * inter * hs))
                    .map(|i| ((seed as usize * 17 + i * 31) % 256) as u8)
                    .collect();
                let d: Vec<u8> = (0..(hs * inter))
                    .map(|i| ((seed as usize * 23 + i * 19) % 256) as u8)
                    .collect();
                (FITQ_PLAIN8_CODE_ID, 1.0f32, g, d)
            } else {
                let cs = fitq_code_by_name(cname).unwrap();
                let gu_w = (2 * inter / 16) * (hs / 16) * cs.words_per_tile;
                let dn_w = (hs / 16) * (inter / 16) * cs.words_per_tile;
                let mut g = Vec::with_capacity(gu_w * 4);
                let mut d = Vec::with_capacity(dn_w * 4);
                for w in 0..gu_w {
                    let v = (seed as u32).wrapping_mul(0x9E37_79B9) ^ (w as u32).wrapping_mul(0x85EB_CA6B);
                    g.extend_from_slice(&v.to_le_bytes());
                }
                for w in 0..dn_w {
                    let v = (seed as u32).wrapping_mul(0xC2B2_AE35) ^ (w as u32).wrapping_mul(0x27D4_EB2F);
                    d.extend_from_slice(&v.to_le_bytes());
                }
                (cs.id, cs.default_unit, g, d)
            };
            let gu_sr: Vec<f32> = (0..2 * inter)
                .map(|r| 0.015 + 0.0005 * ((r + seed as usize) % 13) as f32)
                .collect();
            let dn_sr: Vec<f32> = (0..hs)
                .map(|r| 0.012 + 0.0004 * ((r + seed as usize) % 11) as f32)
                .collect();
            let gu_in_sw = (gu_ri > 1).then(|| vec![0x5A3C_96F0u32; hs.div_ceil(32)]);
            let gu_out_sw = (gu_ro > 1).then(|| vec![0x33CC_0F55u32 ^ (seed as u32); (2 * inter).div_ceil(32)]);
            let dn_in_sw = (dn_ri > 1).then(|| vec![0xA55A_3C69u32 ^ (seed as u32); inter.div_ceil(32)]);
            let dn_out_sw = (dn_ro > 1).then(|| vec![0xF00F_1234u32 ^ (seed as u32); hs.div_ceil(32)]);
            let gu_in = FitqMatrixPackInput {
                code_id,
                rot_in: gu_ri,
                rot_out: gu_ro,
                unit,
                streams_or_u8: &gu_raw,
                s_row: &gu_sr,
                out_signs_words: gu_out_sw.as_deref(),
                in_signs_words: gu_in_sw.as_deref(),
            };
            let dn_in = FitqMatrixPackInput {
                code_id,
                rot_in: dn_ri,
                rot_out: dn_ro,
                unit,
                streams_or_u8: &dn_raw,
                s_row: &dn_sr,
                out_signs_words: dn_out_sw.as_deref(),
                in_signs_words: dn_in_sw.as_deref(),
            };
            let (rec, _hdr) = pack_fitq_expert_record_from_parts(hs, inter, &gu_in, &dn_in).unwrap();
            ExpMeta {
                code_id,
                unit,
                gu_raw,
                dn_raw,
                gu_sr,
                dn_sr,
                gu_ri,
                gu_ro,
                dn_ri,
                dn_ro,
                gu_in_sw,
                gu_out_sw,
                dn_in_sw,
                dn_out_sw,
                rec,
            }
        };

        let mut layer0_exps = Vec::new();
        for (e, &sp) in specs.iter().enumerate() {
            layer0_exps.push(make_exp(e as u64 + 1, sp));
        }
        let mut layer1_exps = Vec::new();
        for (e, &sp) in specs.iter().enumerate() {
            layer1_exps.push(make_exp(e as u64 + 101, sp));
        }

        let path = std::env::temp_dir().join(format!(
            "aegon_cpu_q4m_fitq_1d4k_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes()).unwrap();
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
            wr.add_tensor("per_layer_token_embd.weight", DType::Q4G32, &[16, ple_hd as u64], &rowpacked(16, ple_hd, 101)).unwrap();
            wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &q4_mat(vocab, hs, 2)).unwrap();
            wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &q4_mat(hc_lr, hc_hs, 3)).unwrap();
            wr.add_tensor("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 4)).unwrap();

            for (l, lexps) in [(0usize, &layer0_exps), (1usize, &layer1_exps)] {
                let p = format!("blk.{l}");
                let s = (l as u64 + 1) * 100;
                if l == 1 {
                    wr.add_tensor(&format!("{p}.ple_key.weight"), DType::Q4G32, &[hc_hs as u64, ple_emb_dim as u64], &q4_mat(hc_hs, ple_emb_dim, s + 1)).unwrap();
                    wr.add_tensor(&format!("{p}.ple_value.weight"), DType::Q4G32, &[hs as u64, ple_emb_dim as u64], &q4_mat(hs, ple_emb_dim, s + 2)).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_key.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_query.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_conv.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_conv1d.weight"), DType::F32, &[hc_hs as u64, 4], &f32_bytes(&gen_vec(hc_hs * 4, s + 3, 0.2))).unwrap();
                }
                wr.add_tensor(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s + 5)).unwrap();
                wr.add_tensor(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s + 6)).unwrap();
                if l == 0 {
                    let qkv_dim = cfg.ssm_qkv_dim();
                    let inner = cfg.ssm_inner_size;
                    wr.add_tensor(&format!("{p}.attn_qkv_gate.weight"), DType::Q4G32, &[(qkv_dim + inner) as u64, hs as u64], &q4_mat(qkv_dim + inner, hs, s + 7)).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_beta_alpha.weight"), DType::F32, &[(2 * cfg.ssm_num_v_heads) as u64, hs as u64], &f32_bytes(&gen_vec(2 * cfg.ssm_num_v_heads * hs, s + 8, 0.1))).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_out.weight"), DType::Q4G32, &[hs as u64, inner as u64], &q4_mat(hs, inner, s + 9)).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_conv1d.weight"), DType::F32, &[qkv_dim as u64, 4], &f32_bytes(&gen_vec(qkv_dim * 4, s + 10, 0.2))).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_a"), DType::F32, &[cfg.ssm_num_v_heads as u64], &f32_bytes(&[-0.5; 2])).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_dt.bias"), DType::F32, &[cfg.ssm_num_v_heads as u64], &f32_bytes(&[0.1; 2])).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_norm.weight"), DType::F32, &[cfg.ssm_v_head_dim() as u64], &f32_bytes(&[1.0; 32])).unwrap();
                } else {
                    wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[128, hs as u64], &q4_mat(128, hs, s + 7)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[32, hs as u64], &q4_mat(32, hs, s + 8)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[32, hs as u64], &q4_mat(32, hs, s + 9)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, 64], &q4_mat(hs, 64, s + 10)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[32], &f32_bytes(&[1.0; 32])).unwrap();
                    wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[32], &f32_bytes(&[1.0; 32])).unwrap();
                }
                wr.add_tensor(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s + 11)).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s + 12)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, s + 13, 0.3))).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, s + 14, 0.2))).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s + 15)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s + 16)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, inter as u64], &q4_mat(hs, inter, s + 17)).unwrap();

                let dir_bytes = align_up((16 + n_experts * 16) as u64, EXPERT_ALIGN);
                let mut cur_rel = dir_bytes;
                let mut entries = Vec::with_capacity(n_experts);
                for ex in lexps {
                    let plen = ex.rec.len() as u32;
                    let pad_len = align_up(ex.rec.len() as u64, EXPERT_ALIGN) as u32;
                    entries.push((cur_rel, plen, pad_len));
                    cur_rel += pad_len as u64;
                }
                let dir = encode_fitq_layer_dir(&entries);
                let tidx = wr
                    .begin_streaming_tensor_with_flags(
                        &format!("{p}.exps_fitq"),
                        DType::Fitq,
                        &[cur_rel],
                        TENSOR_FLAG_EXPERT_ALIGN_4K,
                    )
                    .unwrap();
                wr.write_tensor_chunk(tidx, &dir).unwrap();
                for (ex, &(_, _, pad_len)) in lexps.iter().zip(entries.iter()) {
                    wr.write_tensor_chunk(tidx, &ex.rec).unwrap();
                    let pad = pad_len as usize - ex.rec.len();
                    if pad > 0 {
                        wr.write_tensor_chunk(tidx, &vec![0u8; pad]).unwrap();
                    }
                }
            }
            wr.finish().unwrap();
        }

        let ws = WeightSource::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(ws.has_fitq_experts(0));
        assert!(ws.has_fitq_experts(1));
        assert_eq!(ws.fitq_expert_count(0).unwrap(), n_experts);
        assert!(!ws.fitq_layer_shared_gu_in(0));

        let x_in = gen_vec(hs, 777, 1.0);
        let pool = CpuPool::new(2);
        let selected: Vec<(usize, f32)> = (0..n_experts).map(|e| (e, 1.0 / n_experts as f32)).collect();
        let mut eouts = vec![0.0f32; n_experts * hs];
        let mut got_sum = vec![0.0f32; hs];
        run_fitq_moe_experts_parallel(&pool, &ws, 0, &selected, &x_in, inter, hs, &mut eouts, &mut got_sum).unwrap();

        let dense_matvec = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            let mut y = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += (w[r * cols + c] as f64) * (x[c] as f64);
                }
                y[r] = acc as f32;
            }
            y
        };
        let to_u32_vec = |raw: &[u8]| -> Vec<u32> {
            raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };

        let mut ref_sum = vec![0.0f32; hs];
        for (e, ex) in layer0_exps.iter().enumerate() {
            let gu_w_rot = if ex.code_id == FITQ_PLAIN8_CODE_ID {
                decode_plain8_rotated_f32(2 * inter, hs, &ex.gu_raw, &ex.gu_sr).unwrap()
            } else {
                let cs = aegon_core::fitq::fitq_code_by_id(ex.code_id).unwrap();
                decode_packed_rotated_f32(cs, 2 * inter, hs, &to_u32_vec(&ex.gu_raw), ex.unit, &ex.gu_sr).unwrap()
            };
            let dn_w_rot = if ex.code_id == FITQ_PLAIN8_CODE_ID {
                decode_plain8_rotated_f32(hs, inter, &ex.dn_raw, &ex.dn_sr).unwrap()
            } else {
                let cs = aegon_core::fitq::fitq_code_by_id(ex.code_id).unwrap();
                decode_packed_rotated_f32(cs, hs, inter, &to_u32_vec(&ex.dn_raw), ex.unit, &ex.dn_sr).unwrap()
            };

            let gu_in_neg = ex.gu_in_sw.as_deref().map(|w| decode_signs(w, hs, ex.gu_ri).unwrap());
            let gu_out_neg = ex.gu_out_sw.as_deref().map(|w| decode_signs(w, 2 * inter, ex.gu_ro).unwrap());
            let dn_in_neg = ex.dn_in_sw.as_deref().map(|w| decode_signs(w, inter, ex.dn_ri).unwrap());
            let dn_out_neg = ex.dn_out_sw.as_deref().map(|w| decode_signs(w, hs, ex.dn_ro).unwrap());

            let gu_w_g = unrotate_weight_f64_to_f32(
                &gu_w_rot[..inter * hs],
                inter,
                hs,
                ex.gu_ri,
                gu_in_neg.as_deref(),
                ex.gu_ro,
                gu_out_neg.as_deref().map(|s| &s[..inter]),
            )
            .unwrap();
            let gu_w_u = unrotate_weight_f64_to_f32(
                &gu_w_rot[inter * hs..],
                inter,
                hs,
                ex.gu_ri,
                gu_in_neg.as_deref(),
                ex.gu_ro,
                gu_out_neg.as_deref().map(|s| &s[inter..]),
            )
            .unwrap();
            let dn_w_orig = unrotate_weight_f64_to_f32(
                &dn_w_rot,
                hs,
                inter,
                ex.dn_ri,
                dn_in_neg.as_deref(),
                ex.dn_ro,
                dn_out_neg.as_deref(),
            )
            .unwrap();

            let x_orig_eff = if ex.gu_ri > 1 {
                let mut x_rot = vec![0.0f32; hs];
                apply_signs_and_fwht_in_f32(&x_in, ex.gu_ri, ex.gu_in_sw.as_deref(), &mut x_rot);
                let mut q = vec![0i8; hs];
                let mut sc = vec![0.0f32; 1];
                let mut sm = vec![0i32; 1];
                quantize_a8_blk128(&x_rot, &mut q, &mut sc, &mut sm);
                let mut xq_deq = vec![0.0f64; hs];
                for i in 0..hs {
                    xq_deq[i] = (q[i] as f64) * (sc[0] as f64);
                }
                aegon_core::fitq::fwht_inplace_f64(&mut xq_deq, ex.gu_ri).unwrap();
                let mut out_x = vec![0.0f32; hs];
                let neg = gu_in_neg.as_deref().unwrap();
                for i in 0..hs {
                    out_x[i] = (if neg[i] != 0 { -xq_deq[i] } else { xq_deq[i] }) as f32;
                }
                out_x
            } else {
                x_in.clone()
            };

            let gv = dense_matvec(&gu_w_g, inter, hs, &x_orig_eff);
            let uv = dense_matvec(&gu_w_u, inter, hs, &x_orig_eff);
            let mid: Vec<f32> = gv.iter().zip(uv.iter()).map(|(&g, &u)| silu(g) * u).collect();

            let mid_eff = if ex.dn_ri > 1 {
                let mut m_rot = vec![0.0f32; inter];
                apply_signs_and_fwht_in_f32(&mid, ex.dn_ri, ex.dn_in_sw.as_deref(), &mut m_rot);
                let mut q = vec![0i8; inter];
                let mut sc = vec![0.0f32; 1];
                let mut sm = vec![0i32; 1];
                quantize_a8_blk128(&m_rot, &mut q, &mut sc, &mut sm);
                let mut mq_deq = vec![0.0f64; inter];
                for i in 0..inter {
                    mq_deq[i] = (q[i] as f64) * (sc[0] as f64);
                }
                aegon_core::fitq::fwht_inplace_f64(&mut mq_deq, ex.dn_ri).unwrap();
                let mut out_m = vec![0.0f32; inter];
                let neg = dn_in_neg.as_deref().unwrap();
                for i in 0..inter {
                    out_m[i] = (if neg[i] != 0 { -mq_deq[i] } else { mq_deq[i] }) as f32;
                }
                out_m
            } else {
                mid
            };

            let y_ref = dense_matvec(&dn_w_orig, hs, inter, &mid_eff);
            let y_got = &eouts[e * hs..(e + 1) * hs];
            let err = y_got
                .iter()
                .zip(y_ref.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err < 1e-3,
                "expert {e} ({}) mismatch vs dense-unrotated ref: err={err}",
                specs[e].0
            );
            for i in 0..hs {
                ref_sum[i] += y_ref[i] / n_experts as f32;
            }
        }
        let sum_err = got_sum
            .iter()
            .zip(ref_sum.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(sum_err < 1e-3, "weighted sum mismatch: {sum_err}");

        let model = Arc::new(Qwen4MoeCpuModel::load(ws).unwrap());
        let mut sess = Qwen4MoeCpuSession::new(model, 16, 2);
        sess.forward_token(2, false).unwrap();
        sess.forward_token(5, true).unwrap();
        assert_eq!(sess.logits.len(), vocab);
        assert!(sess.logits.iter().all(|v| v.is_finite()));
        assert!(sess.logits.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn qwen4_moe_cpu_loads_and_runs_bf16_ple() {
        let hs = 64usize;
        let hc = 2usize;
        let hc_hs = hs * hc;
        let hc_lr = 32usize;
        let vocab = 8usize;
        let n_experts = 2usize;
        let topk = 1usize;
        let inter = 64usize;
        let ple_h = 2usize;
        let ple_hd = 32usize;
        let ple_emb_dim = 2 * ple_h * ple_hd;

        let cfg = Qwen4MoeConfig {
            hidden_size: hs,
            num_hidden_layers: 2,
            recurrent_layers: vec![true, false],
            hc_count: hc,
            hc_lowrank: hc_lr,
            rms_norm_eps: 1e-6,
            vocab_size: vocab,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10000.0,
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: n_experts,
            num_experts_per_tok: topk,
            moe_intermediate_size: inter,
            shared_expert_intermediate_size: inter,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: ple_h,
            ple_head_dim: ple_hd,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![131, 257, 521],
            ple_head_offsets: vec![0, 4, 8, 12],
            ple_head_vocab_sizes: vec![4, 4, 4, 4],
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
        };
        let tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: vec![],
            byte_tokens: [0u32; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let bf16_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|&x| {
                    let bits = x.to_bits();
                    let round = ((bits >> 16) & 1).wrapping_add(0x7FFF);
                    ((bits.wrapping_add(round) >> 16) as u16).to_le_bytes()
                })
                .collect()
        };
        let q4_mat = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            quantize_matrix_q4_g32(&gen_vec(r * c, seed, 0.15), r, c)
        };
        let rowpacked = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            let vals = gen_vec(r * c, seed, 0.25);
            let rs = aegon_core::quant::q4_row_stride_bytes(c);
            let mut out = vec![0u8; r * rs];
            for row in 0..r {
                aegon_core::quant::quantize_row_packed_q4_g32(
                    &vals[row * c..(row + 1) * c],
                    &mut out[row * rs..(row + 1) * rs],
                );
            }
            out
        };
        let q2g64_exps = |seed: u64| -> Vec<u8> {
            let rec = aegon_core::format::ExpertDType::Q2G64.record_bytes(hs, inter);
            let mut out = Vec::with_capacity(n_experts * rec);
            for e in 0..n_experts {
                let s = seed + e as u64 * 17;
                out.extend_from_slice(&aegon_core::quant::quantize_matrix_q2_g64(&gen_vec(inter * hs, s, 0.1), inter, hs));
                out.extend_from_slice(&aegon_core::quant::quantize_matrix_q2_g64(&gen_vec(inter * hs, s + 1, 0.1), inter, hs));
                out.extend_from_slice(&aegon_core::quant::quantize_matrix_q2_g64(&gen_vec(hs * inter, s + 2, 0.1), hs, inter));
            }
            out
        };

        let path = std::env::temp_dir().join(format!(
            "aegon_cpu_q4m_bf16_ple_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes()).unwrap();
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(vocab, hs, 1)).unwrap();
            let ple_vals = gen_vec(16 * ple_hd, 101, 0.25);
            wr.add_tensor("per_layer_token_embd.weight", DType::BF16, &[16, ple_hd as u64], &bf16_bytes(&ple_vals)).unwrap();
            wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &q4_mat(vocab, hs, 2)).unwrap();
            wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &q4_mat(hc_lr, hc_hs, 3)).unwrap();
            wr.add_tensor("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 4)).unwrap();

            for l in 0..2usize {
                let p = format!("blk.{l}");
                let s = (l as u64 + 1) * 100;
                if l == 1 {
                    wr.add_tensor(&format!("{p}.ple_key.weight"), DType::Q4G32, &[hc_hs as u64, ple_emb_dim as u64], &q4_mat(hc_hs, ple_emb_dim, s + 1)).unwrap();
                    wr.add_tensor(&format!("{p}.ple_value.weight"), DType::Q4G32, &[hs as u64, ple_emb_dim as u64], &q4_mat(hs, ple_emb_dim, s + 2)).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_key.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_query.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_conv.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_conv1d.weight"), DType::F32, &[hc_hs as u64, 4], &f32_bytes(&gen_vec(hc_hs * 4, s + 3, 0.2))).unwrap();
                }
                wr.add_tensor(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s + 5)).unwrap();
                wr.add_tensor(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s + 6)).unwrap();
                if l == 0 {
                    let qkv_dim = cfg.ssm_qkv_dim();
                    let inner = cfg.ssm_inner_size;
                    wr.add_tensor(&format!("{p}.attn_qkv_gate.weight"), DType::Q4G32, &[(qkv_dim + inner) as u64, hs as u64], &q4_mat(qkv_dim + inner, hs, s + 7)).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_beta_alpha.weight"), DType::F32, &[(2 * cfg.ssm_num_v_heads) as u64, hs as u64], &f32_bytes(&gen_vec(2 * cfg.ssm_num_v_heads * hs, s + 8, 0.1))).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_out.weight"), DType::Q4G32, &[hs as u64, inner as u64], &q4_mat(hs, inner, s + 9)).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_conv1d.weight"), DType::F32, &[qkv_dim as u64, 4], &f32_bytes(&gen_vec(qkv_dim * 4, s + 10, 0.2))).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_a"), DType::F32, &[cfg.ssm_num_v_heads as u64], &f32_bytes(&[-0.5; 2])).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_dt.bias"), DType::F32, &[cfg.ssm_num_v_heads as u64], &f32_bytes(&[0.1; 2])).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_norm.weight"), DType::F32, &[cfg.ssm_v_head_dim() as u64], &f32_bytes(&[1.0; 32])).unwrap();
                } else {
                    wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[128, hs as u64], &q4_mat(128, hs, s + 7)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[32, hs as u64], &q4_mat(32, hs, s + 8)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[32, hs as u64], &q4_mat(32, hs, s + 9)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, 64], &q4_mat(hs, 64, s + 10)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[32], &f32_bytes(&[1.0; 32])).unwrap();
                    wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[32], &f32_bytes(&[1.0; 32])).unwrap();
                }
                wr.add_tensor(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s + 11)).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s + 12)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, s + 13, 0.3))).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, s + 14, 0.2))).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s + 15)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s + 16)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, inter as u64], &q4_mat(hs, inter, s + 17)).unwrap();
                wr.add_tensor(&format!("{p}.exps_q2g64"), DType::Q2G64, &[n_experts as u64, (aegon_core::format::ExpertDType::Q2G64.record_bytes(hs, inter)) as u64], &q2g64_exps(s + 20)).unwrap();
            }
            wr.finish().unwrap();
        }

        let ws = WeightSource::open(&path).unwrap();
        let model = Arc::new(Qwen4MoeCpuModel::load(ws).unwrap());
        let mut sess = Qwen4MoeCpuSession::new(model, 16, 2);
        sess.forward_token(2, false).unwrap();
        sess.forward_token(5, true).unwrap();
        assert_eq!(sess.logits.len(), vocab);
        assert!(sess.logits.iter().all(|v| v.is_finite()));
        assert!(sess.logits.iter().any(|&v| v != 0.0));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn qwen4_moe_cpu_accepts_q8_rowpacked_ple_table() {
        let hs = 64usize;
        let hc = 2usize;
        let hc_hs = hs * hc;
        let hc_lr = 32usize;
        let inter = 64usize;
        let vocab = 32usize;
        let n_experts = 4usize;
        let ple_hd = 32usize;
        let ple_emb_dim = 4 * ple_hd;

        let cfg = Qwen4MoeConfig {
            hidden_size: hs,
            num_hidden_layers: 2,
            recurrent_layers: vec![true, false],
            hc_count: hc,
            hc_lowrank: hc_lr,
            rms_norm_eps: 1e-6,
            vocab_size: vocab,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10000.0,
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: n_experts,
            num_experts_per_tok: 2,
            moe_intermediate_size: inter,
            shared_expert_intermediate_size: inter,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_head_dim: ple_hd,
            ple_conv_kernel: 4,
            ple_eos_token_id: 1,
            ple_layer_multipliers: vec![131, 257, 521],
            ple_head_offsets: vec![0, 4, 8, 12],
            ple_head_vocab_sizes: vec![4, 4, 4, 4],
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
        };
        let tok = AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
            merges: std::collections::HashMap::new(),
            special_tokens: vec![],
            byte_tokens: [0u32; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
        };
        let gen_vec = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
            let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let f32_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let q4_mat = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            aegon_core::quant::quantize_matrix_q4_g32(&gen_vec(r * c, seed, 0.2), r, c)
        };
        let rowpacked_q4 = |r: usize, c: usize, seed: u64| -> Vec<u8> {
            let vals = gen_vec(r * c, seed, 0.25);
            let rs = aegon_core::quant::q4_row_stride_bytes(c);
            let mut out = vec![0u8; r * rs];
            for row in 0..r {
                aegon_core::quant::quantize_row_packed_q4_g32(
                    &vals[row * c..(row + 1) * c],
                    &mut out[row * rs..(row + 1) * rs],
                );
            }
            out
        };
        let ple_vals = gen_vec(16 * ple_hd, 101, 0.25);
        let q8_rs = aegon_core::quant::q8_row_stride_bytes(ple_hd);
        let mut ple_q8 = vec![0u8; 16 * q8_rs];
        for row in 0..16 {
            aegon_core::quant::quantize_row_packed_q8_g32(
                &ple_vals[row * ple_hd..(row + 1) * ple_hd],
                &mut ple_q8[row * q8_rs..(row + 1) * q8_rs],
            );
        }
        let ple_bf16: Vec<u8> = ple_vals
            .iter()
            .flat_map(|&x| {
                let bits = x.to_bits();
                let round = ((bits >> 16) & 1).wrapping_add(0x7FFF);
                ((bits.wrapping_add(round) >> 16) as u16).to_le_bytes()
            })
            .collect();
        let q2g64_exps = |seed: u64| -> Vec<u8> {
            let rec = aegon_core::format::ExpertDType::Q2G64.record_bytes(hs, inter);
            let mut out = Vec::with_capacity(n_experts * rec);
            for e in 0..n_experts {
                let s = seed + e as u64 * 17;
                out.extend_from_slice(&aegon_core::quant::quantize_matrix_q2_g64(&gen_vec(inter * hs, s, 0.1), inter, hs));
                out.extend_from_slice(&aegon_core::quant::quantize_matrix_q2_g64(&gen_vec(inter * hs, s + 1, 0.1), inter, hs));
                out.extend_from_slice(&aegon_core::quant::quantize_matrix_q2_g64(&gen_vec(hs * inter, s + 2, 0.1), hs, inter));
            }
            out
        };

        let write_model = |path: &std::path::Path, ple_dtype: DType, ple_bytes: &[u8]| {
            let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg.to_json_bytes(), &tok.to_bytes()).unwrap();
            wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked_q4(vocab, hs, 1)).unwrap();
            wr.add_tensor("per_layer_token_embd.weight", ple_dtype, &[16, ple_hd as u64], ple_bytes).unwrap();
            wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &q4_mat(vocab, hs, 2)).unwrap();
            wr.add_tensor("output_hc_norm.weight", DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
            wr.add_tensor("output_hc_down.weight", DType::Q4G32, &[hc_lr as u64, hc_hs as u64], &q4_mat(hc_lr, hc_hs, 3)).unwrap();
            wr.add_tensor("output_hc_up.weight", DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, 4)).unwrap();

            for l in 0..2usize {
                let p = format!("blk.{l}");
                let s = (l as u64 + 1) * 100;
                if l == 1 {
                    wr.add_tensor(&format!("{p}.ple_key.weight"), DType::Q4G32, &[hc_hs as u64, ple_emb_dim as u64], &q4_mat(hc_hs, ple_emb_dim, s + 1)).unwrap();
                    wr.add_tensor(&format!("{p}.ple_value.weight"), DType::Q4G32, &[hs as u64, ple_emb_dim as u64], &q4_mat(hs, ple_emb_dim, s + 2)).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_key.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_query.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_norm_conv.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                    wr.add_tensor(&format!("{p}.ple_conv1d.weight"), DType::F32, &[hc_hs as u64, 4], &f32_bytes(&gen_vec(hc_hs * 4, s + 3, 0.2))).unwrap();
                }
                wr.add_tensor(&format!("{p}.hc_attn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.hc_attn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s + 5)).unwrap();
                wr.add_tensor(&format!("{p}.hc_attn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s + 6)).unwrap();
                if l == 0 {
                    let qkv_dim = cfg.ssm_qkv_dim();
                    let inner = cfg.ssm_inner_size;
                    wr.add_tensor(&format!("{p}.attn_qkv_gate.weight"), DType::Q4G32, &[(qkv_dim + inner) as u64, hs as u64], &q4_mat(qkv_dim + inner, hs, s + 7)).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_beta_alpha.weight"), DType::F32, &[(2 * cfg.ssm_num_v_heads) as u64, hs as u64], &f32_bytes(&gen_vec(2 * cfg.ssm_num_v_heads * hs, s + 8, 0.1))).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_out.weight"), DType::Q4G32, &[hs as u64, inner as u64], &q4_mat(hs, inner, s + 9)).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_conv1d.weight"), DType::F32, &[qkv_dim as u64, 4], &f32_bytes(&gen_vec(qkv_dim * 4, s + 10, 0.2))).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_a"), DType::F32, &[cfg.ssm_num_v_heads as u64], &f32_bytes(&[-0.5; 2])).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_dt.bias"), DType::F32, &[cfg.ssm_num_v_heads as u64], &f32_bytes(&[0.1; 2])).unwrap();
                    wr.add_tensor(&format!("{p}.ssm_norm.weight"), DType::F32, &[cfg.ssm_v_head_dim() as u64], &f32_bytes(&[1.0; 32])).unwrap();
                } else {
                    wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[128, hs as u64], &q4_mat(128, hs, s + 7)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[32, hs as u64], &q4_mat(32, hs, s + 8)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[32, hs as u64], &q4_mat(32, hs, s + 9)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_output.weight"), DType::Q4G32, &[hs as u64, 64], &q4_mat(hs, 64, s + 10)).unwrap();
                    wr.add_tensor(&format!("{p}.attn_q_norm.weight"), DType::F32, &[32], &f32_bytes(&[1.0; 32])).unwrap();
                    wr.add_tensor(&format!("{p}.attn_k_norm.weight"), DType::F32, &[32], &f32_bytes(&[1.0; 32])).unwrap();
                }
                wr.add_tensor(&format!("{p}.hc_ffn_norm.weight"), DType::F32, &[hc_hs as u64], &f32_bytes(&vec![1.0; hc_hs])).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_down_inject.weight"), DType::Q4G32, &[(hc_lr + hc) as u64, hc_hs as u64], &q4_mat(hc_lr + hc, hc_hs, s + 11)).unwrap();
                wr.add_tensor(&format!("{p}.hc_ffn_up.weight"), DType::Q4G32, &[hc_hs as u64, hc_lr as u64], &q4_mat(hc_hs, hc_lr, s + 12)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp.weight"), DType::F32, &[n_experts as u64, hs as u64], &f32_bytes(&gen_vec(n_experts * hs, s + 13, 0.3))).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_inp_shexp.weight"), DType::F32, &[hs as u64], &f32_bytes(&gen_vec(hs, s + 14, 0.2))).unwrap();
                wr.add_tensor(&format!("{p}.ffn_gate_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s + 15)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_up_shexp.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(inter, hs, s + 16)).unwrap();
                wr.add_tensor(&format!("{p}.ffn_down_shexp.weight"), DType::Q4G32, &[hs as u64, inter as u64], &q4_mat(hs, inter, s + 17)).unwrap();
                wr.add_tensor(&format!("{p}.exps_q2g64"), DType::Q2G64, &[n_experts as u64, (aegon_core::format::ExpertDType::Q2G64.record_bytes(hs, inter)) as u64], &q2g64_exps(s + 20)).unwrap();
            }
            wr.finish().unwrap();
        };

        let path_q8 = std::env::temp_dir().join(format!("aegon_cpu_q4m_q8_ple_{}.aegon", std::process::id()));
        let path_bf16 = std::env::temp_dir().join(format!("aegon_cpu_q4m_bf16ref_ple_{}.aegon", std::process::id()));
        write_model(&path_q8, DType::Q8G32, &ple_q8);
        write_model(&path_bf16, DType::BF16, &ple_bf16);

        let mut sess_q8 = Qwen4MoeCpuSession::new(Arc::new(Qwen4MoeCpuModel::load(WeightSource::open(&path_q8).unwrap()).unwrap()), 16, 2);
        let mut sess_bf = Qwen4MoeCpuSession::new(Arc::new(Qwen4MoeCpuModel::load(WeightSource::open(&path_bf16).unwrap()).unwrap()), 16, 2);
        sess_q8.forward_token(2, false).unwrap();
        sess_q8.forward_token(5, true).unwrap();
        sess_bf.forward_token(2, false).unwrap();
        sess_bf.forward_token(5, true).unwrap();

        assert_eq!(sess_q8.logits.len(), vocab);
        assert!(sess_q8.logits.iter().all(|v| v.is_finite()));
        let max_diff = sess_q8.logits.iter().zip(&sess_bf.logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-2, "Q8 vs BF16 PLE logit max_diff={max_diff}");
        let _ = std::fs::remove_file(&path_q8);
        let _ = std::fs::remove_file(&path_bf16);
    }
}
