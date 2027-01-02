use super::*;

impl Qwen35CpuSession {
    pub(super) fn forward_row(&mut self, row: PrefillRow<'_>, rope: RopePos, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;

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

                    f32_gemv(ssm_alpha, n_vh, hs, &self.norm_buf, &mut self.alpha_buf);
                    f32_gemv(ssm_beta, n_vh, hs, &self.norm_buf, &mut self.beta_buf);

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

                    let hist_len = k_sz - 1;
                    for c in 0..qkv_dim {
                        let w = &ssm_conv1d[c * k_sz..(c + 1) * k_sz];
                        let mut sum = w[k_sz - 1] * self.qkv_buf[c];
                        for t in 0..hist_len {
                            sum += w[t] * dn.conv_hist[t * qkv_dim + c];
                        }
                        self.conv_out[c] = silu(sum);
                    }
                    for t in 0..hist_len - 1 {
                        let (dst_part, src_part) = dn.conv_hist.split_at_mut((t + 1) * qkv_dim);
                        dst_part[t * qkv_dim..(t + 1) * qkv_dim]
                            .copy_from_slice(&src_part[..qkv_dim]);
                    }
                    dn.conv_hist[(hist_len - 1) * qkv_dim..hist_len * qkv_dim]
                        .copy_from_slice(&self.qkv_buf);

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

                        let g = ssm_a[h] * softplus(self.alpha_buf[h] + ssm_dt_bias[h]);
                        let decay = g.exp();
                        let beta = sigmoid(self.beta_buf[h]);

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

                        rmsnorm(&out_h, ssm_norm, eps, &mut norm_h);
                        let z_h = &self.z_buf[h * d_v..(h + 1) * d_v];
                        let y_dst = &mut self.ssm_y[h * d_v..(h + 1) * d_v];
                        for j in 0..d_v {
                            y_dst[j] = norm_h[j] * silu(z_h[j]);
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
                    let norm_in = &self.norm_buf[..hs];
                    let prep_had = !matches!(experts, MoeExpertsSpec::FitqPacked);
                    if prep_had {
                        prep_act_rot(
                            norm_in,
                            *exps_gate_up_had,
                            &mut self.rot_buf,
                            &mut self.act_q,
                            &mut self.act_sc,
                            &mut self.act_sum,
                        );
                    }
                    let exp_in_x = if *exps_gate_up_had > 0 {
                        &self.rot_buf[..hs]
                    } else {
                        norm_in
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
                        MoeExpertsSpec::FitqPacked => {
                            crate::qwen4_moe::run_fitq_moe_experts_parallel(
                                &self.pool,
                                &model.weights,
                                l,
                                &self.selected,
                                norm_in,
                                moe.expert_intermediate,
                                hs,
                                &mut self.expert_outs,
                                &mut self.moe_out[..hs],
                            )?;
                        }
                    }
                    if let Some(sh) = shared {
                        let sh_inter = moe.shared_intermediate;
                        if !prep_had || sh.gate_up_had != *exps_gate_up_had {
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
}
