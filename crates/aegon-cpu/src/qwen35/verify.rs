use super::*;

impl Qwen35CpuSession {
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
            for (t, &tok) in tokens.iter().enumerate() {
                model.weights.lookup_row_f32(
                    "token_embd.weight",
                    tok as usize,
                    &mut scratch.h[t * hs..(t + 1) * hs],
                )?;
            }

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
                        let prep_had = !matches!(experts, MoeExpertsSpec::FitqPacked);
                        if prep_had {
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
                        }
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
                                MoeExpertsSpec::FitqPacked => {
                                    crate::qwen4_moe::run_fitq_moe_experts_parallel(
                                        &self.pool,
                                        &model.weights,
                                        l,
                                        &scratch.selected,
                                        x_norm,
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
                            if !prep_had || sh.gate_up_had != *exps_gate_up_had {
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
