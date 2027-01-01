use super::*;

pub(super) enum LayerSpec {
    DeltaNet {
        attn_qkv: String,
        attn_gate: String,
        in_had: u32,
        ssm_alpha: Vec<f32>,
        ssm_beta: Vec<f32>,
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
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        sliding_window: usize,
        head_gate: Option<Vec<f32>>,
    },
    ShortConv {
        in_proj: String,
        in_had: u32,
        out_proj: String,
        out_had: u32,
        conv_w: Vec<f32>,
        kernel: usize,
    },
}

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

pub(super) fn run_moe_experts_view_parallel(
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

pub(super) struct SharedExpertSpec {
    pub(super) gate: String,
    pub(super) up: String,
    pub(super) gate_up_had: u32,
    pub(super) down: String,
    pub(super) down_had: u32,
}

pub(super) enum MoeExpertsSpec {
    ThreeD {
        gate_exps: String,
        up_exps: String,
        down_exps: String,
        down_had: u32,
    },
    AegonPacked,
    FitqPacked,
}

pub(super) enum FfnSpec {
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

pub(super) struct Qwen35Layer {
    pub(super) attn_norm: Vec<f32>,
    pub(super) post_attn_norm: Vec<f32>,
    pub(super) post_op_norm: Option<Vec<f32>>,
    pub(super) post_ffn_norm: Option<Vec<f32>>,
    pub(super) spec: LayerSpec,
    pub(super) ffn: FfnSpec,
}

pub struct Qwen35CpuModel {
    pub weights: WeightSource,
    pub cfg: Qwen35Config,
    pub tokenizer: AegonTokenizer,
    pub(super) final_norm: Vec<f32>,
    pub(super) lm_head_name: String,
    pub(super) layers: Vec<Qwen35Layer>,
    pub(super) inv_freq: Vec<f32>,
    pub(super) sliding_inv_freq: Vec<f32>,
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
                let (exps_gate_up_had, experts) = if weights.has_fitq_experts(l) {
                    let n_exp = weights.fitq_expert_count(l)?;
                    if n_exp != moe.num_experts {
                        return Err(format!(
                            "layer {l}: FITQ expert count {n_exp} != config num_experts {}",
                            moe.num_experts
                        ));
                    }
                    for eid in 0..moe.num_experts {
                        let hdr = weights.fitq_expert_header(l, eid)?;
                        hdr.validate_against_dims(cfg.hidden_size, moe.expert_intermediate)?;
                    }
                    (0, MoeExpertsSpec::FitqPacked)
                } else if weights.has_aegon_experts(l) {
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
                                | TensorView::AegonQ8RowPacked { rows, cols, .. }
                                | TensorView::AegonQ3Soa { rows, cols, .. }
                                | TensorView::AegonQ2G32Soa { rows, cols, .. }
                                | TensorView::AegonQ2G64Soa { rows, cols, .. }
                                | TensorView::AegonFitq { rows, cols, .. }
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
                if weights.has_fitq_experts(l) {
                    return Err(format!(
                        "layer {l}: dense layer must not contain FITQ routed experts"
                    ));
                }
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
