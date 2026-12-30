use super::*;

impl Qwen4MoeVulkanSession {
    fn record_hc_mix(
        &self,
        vk: &VkContext,
        slab: &VkBuf,
        norm_f32: u32,
        down: MatSlice,
        up: MatSlice,
        has_inject: bool,
    ) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let lr = cfg.hc_lowrank as u32;
        let eps = cfg.rms_norm_eps;

        vk.dispatch(
            &vk.p_rmsnorm,
            &[&self.act_buf, slab, &self.act_buf],
            &RmsNormPush {
                group_size: hs,
                x_off: self.off_h_streams,
                w_off: norm_f32,
                y_off: self.off_hc_norm,
                eps,
                w_broadcast: 0,
            },
            hc, 1, 1,
        )?;
        vk.barrier();
        let down_x = if down.had_log2 > 0 {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_hc_norm, self.off_rot, down.cols, down.had_log2)?;
            vk.barrier();
            self.off_rot
        } else {
            self.off_hc_norm
        };
        vk.dispatch_mat_gemv(
            slab,
            &down,
            None,
            &self.act_buf,
            &self.act_buf,
            down_x / 4,
            self.off_hc_down_inj,
            1.0,
            0,
        )?;
        vk.barrier();
        let cnt0 = if has_inject { lr + hc } else { lr };
        vk.dispatch(
            &vk.p_hc_ops,
            &[&self.act_buf],
            &HcOpsPush {
                mode: 0, hs, hc, lr,
                a_off: self.off_hc_down_inj, b_off: self.off_hc_down_act,
                c_off: self.off_hc_inj, d_off: 0, alpha: 1.0,
            },
            cnt0.div_ceil(64), 1, 1,
        )?;
        vk.barrier();
        let up_x = if up.had_log2 > 0 {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_hc_down_act, self.off_rot, up.cols, up.had_log2)?;
            vk.barrier();
            self.off_rot
        } else {
            self.off_hc_down_act
        };
        vk.dispatch_mat_gemv(
            slab,
            &up,
            None,
            &self.act_buf,
            &self.act_buf,
            up_x / 4,
            self.off_hc_up,
            1.0,
            0,
        )?;
        vk.barrier();
        vk.dispatch(
            &vk.p_hc_ops,
            &[&self.act_buf],
            &HcOpsPush {
                mode: 1, hs, hc, lr,
                a_off: self.off_hc_up, b_off: self.off_hc_norm,
                c_off: self.off_mixed, d_off: 0, alpha: 1.0,
            },
            hs.div_ceil(64), 1, 1,
        )?;
        vk.barrier();
        Ok(())
    }

    pub(super) fn record_layer_trunk(&self, l: usize, pos: usize) -> Result<(), String> {
        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let layer = &m.layers[l];
        let slab = &m.slabs[layer.slab_idx];
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let hc_hs = cfg.hc_hidden_size() as u32;
        let qkv_dim = cfg.ssm_qkv_dim() as u32;
        let qk_dim = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = (cfg.num_attention_heads * cfg.head_dim) as u32;
        let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u32;
        let eps = cfg.rms_norm_eps;

        self.record_hc_mix(vk, slab, layer.hc_attn_norm_f32, layer.hc_attn_down, layer.hc_attn_up, true)?;
        if let Some(slot) = self.aux_layer_slot.get(l).copied().flatten() {
            let p_tap = self.p_aux_tap.as_ref().expect("aux tap pipeline");
            let aux_dev = self.aux_verify_dev.as_ref().expect("aux verify dev buffer");
            let hs_v4 = hs / 4;
            vk.dispatch(
                p_tap,
                &[&self.act_buf, aux_dev],
                &AuxTapPush {
                    hs_vec4: hs_v4,
                    n_aux: self.aux_layers.len() as u32,
                    slot,
                    src_vec4_off: self.off_mixed / 4,
                    dst_vec4_off: 0,
                },
                hs_v4.div_ceil(64),
                1,
                1,
            )?;
        }

        match &layer.spec {
            VkQwen4Spec::DeltaNet {
                qkv_gate, beta_alpha_vec4, ssm_out,
                ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                state_conv_f32, state_s_f32,
            } => {
                let in_x = if qkv_gate.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_rot, hs, qkv_gate.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_mixed
                };
                vk.dispatch_mat_gemv(
                    slab,
                    qkv_gate,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_qkv_gate,
                    1.0,
                    0,
                )?;
                vk.dispatch(
                    &vk.p_f32_gemv,
                    &[slab, &self.act_buf, &self.act_buf],
                    &F32GemvPush {
                        rows: 2 * n_vh, cols: hs,
                        w_vec4_off: *beta_alpha_vec4,
                        x_vec4_off: self.off_mixed / 4, y_f32_off: self.off_beta_alpha,
                    },
                    2 * n_vh, 1, 1,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_conv_silu,
                    &[&self.act_buf, slab, &self.state_buf, &self.act_buf],
                    &ConvSiluPush {
                        qkv_dim,
                        in_off: self.off_qkv_gate,
                        w_off: *ssm_conv1d_f32,
                        hist_off: *state_conv_f32,
                        out_off: self.off_conv,
                        batch: 1,
                    },
                    qkv_dim.div_ceil(64), 1, 1,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_deltanet,
                    &[&self.act_buf, slab, &self.state_buf, &self.act_buf],
                    &DeltaNetPush {
                        n_kh: cfg.ssm_num_k_heads as u32,
                        n_vh,
                        d_k: cfg.ssm_state_size as u32,
                        d_v: cfg.ssm_v_head_dim() as u32,
                        q_off: self.off_conv,
                        k_off: self.off_conv + qk_dim,
                        v_off: self.off_conv + 2 * qk_dim,
                        z_off: self.off_qkv_gate + qkv_dim,
                        alpha_off: self.off_beta_alpha + n_vh,
                        beta_off: self.off_beta_alpha,
                        ssm_a_off: *ssm_a_f32,
                        dt_bias_off: *ssm_dt_bias_f32,
                        ssm_norm_off: *ssm_norm_f32,
                        state_s_off: *state_s_f32,
                        y_off: self.off_attn_out,
                        use_sigmoid_gate: 1,
                        eps,
                        batch: 1,
                        qkv_stride: 0,
                        z_stride: 0,
                        ab_stride: 0,
                    },
                    n_vh, 1, 1,
                )?;
                vk.barrier();

                let out_x = if ssm_out.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, ssm_out.cols, ssm_out.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_attn_out
                };
                vk.dispatch_mat_gemv(
                    slab,
                    ssm_out,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    out_x / 4,
                    self.off_sublayer,
                    1.0,
                    0,
                )?;
                vk.barrier();
            }
            VkQwen4Spec::FullAttn { q, k, v, o, q_norm_f32, k_norm_f32, kv_buf_idx, kv_k_q8, kv_k_sc, kv_v_q8, kv_v_sc } => {
                let kvb = &self.kv_bufs[*kv_buf_idx];
                let in_x = if q.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_rot, hs, q.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_mixed
                };
                vk.dispatch_mat_gemv(
                    slab,
                    q,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_qkv_gate,
                    1.0,
                    0,
                )?;
                vk.dispatch_mat_gemv(
                    slab,
                    k,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_k,
                    1.0,
                    0,
                )?;
                vk.dispatch_mat_gemv(
                    slab,
                    v,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    in_x / 4,
                    self.off_v,
                    1.0,
                    0,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_qknorm_rope_q8,
                    &[&self.act_buf, slab, &self.act_buf, kvb],
                    &QkNormRopeQ8Push {
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv: cfg.num_key_value_heads as u32,
                        hd: cfg.head_dim as u32,
                        rope_angles: (cfg.rotary_dim / 2) as u32,
                        rope_pair_stride: (cfg.rotary_dim / 2) as u32,
                        rope_denom: cfg.rotary_dim as u32,
                        q_in_off: self.off_qkv_gate,
                        k_in_off: self.off_k,
                        v_in_off: self.off_v,
                        q_out_off: self.off_conv,
                        gate_out_off: self.off_conv + q_dim,
                        q_norm_off: *q_norm_f32,
                        k_norm_off: *k_norm_f32,
                        kv_k_q8_off: *kv_k_q8,
                        kv_k_sc_off: *kv_k_sc,
                        kv_v_q8_off: *kv_v_q8,
                        kv_v_sc_off: *kv_v_sc,
                        kv_slot: pos as u32,
                        kv_stride: kv_dim,
                        pos: pos as u32,
                        rope_theta: cfg.rope_theta,
                        eps,
                        norm_v: 0,
                        mrope_off: u32::MAX,
                    },
                    (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, 1, 1,
                )?;
                vk.barrier();

                vk.dispatch_attn_q8(
                    &self.act_buf,
                    kvb,
                    &self.act_buf,
                    &self.act_buf,
                    &AttnQ8Push {
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv: cfg.num_key_value_heads as u32,
                        hd: cfg.head_dim as u32,
                        kv_stride: kv_dim,
                        kv_cap: self.max_ctx as u32,
                        is_sliding: 0,
                        start_pos: 0,
                        seq_len: (pos + 1) as u32,
                        q_off: self.off_conv,
                        k_q8_off: *kv_k_q8,
                        k_sc_off: *kv_k_sc,
                        v_q8_off: *kv_v_q8,
                        v_sc_off: *kv_v_sc,
                        gate_off: self.off_conv + q_dim,
                        out_off: self.off_attn_out,
                        scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                    },
                    1,
                    None,
                )?;
                vk.barrier();

                let o_x = if o.had_log2 > 0 {
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, o.cols, o.had_log2)?;
                    vk.barrier();
                    self.off_rot
                } else {
                    self.off_attn_out
                };
                vk.dispatch_mat_gemv(
                    slab,
                    o,
                    None,
                    &self.act_buf,
                    &self.act_buf,
                    o_x / 4,
                    self.off_sublayer,
                    1.0,
                    0,
                )?;
                vk.barrier();
            }
        }

        vk.dispatch(
            &vk.p_hc_ops,
            &[&self.act_buf],
            &HcOpsPush {
                mode: 2, hs, hc, lr: 0,
                a_off: self.off_h_streams, b_off: self.off_sublayer,
                c_off: self.off_hc_inj, d_off: 0, alpha: 1.0,
            },
            hc_hs.div_ceil(64), 1, 1,
        )?;
        vk.barrier();

        self.record_hc_mix(vk, slab, layer.hc_ffn_norm_f32, layer.hc_ffn_down, layer.hc_ffn_up, true)?;

        vk.dispatch(
            &vk.p_f32_gemv,
            &[slab, &self.act_buf, &self.io_buf],
            &F32GemvPush {
                rows: cfg.num_experts as u32, cols: hs,
                w_vec4_off: layer.router_vec4,
                x_vec4_off: self.off_mixed / 4, y_f32_off: self.io_router_f32,
            },
            cfg.num_experts as u32, 1, 1,
        )?;
        vk.dispatch(
            &vk.p_f32_gemv,
            &[slab, &self.act_buf, &self.io_buf],
            &F32GemvPush {
                rows: 1, cols: hs,
                w_vec4_off: layer.shexp_gate_inp_vec4,
                x_vec4_off: self.off_mixed / 4, y_f32_off: self.io_shdot_f32,
            },
            1, 1, 1,
        )?;
        let shexp_in_had = layer.shexp_gate.had_log2;
        let exps_had = m.expert_names[l].exps_had;
        if shexp_in_had > 0 {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_shexp_in_rot, hs, shexp_in_had)?;
        }
        if exps_had > 0 && exps_had != shexp_in_had {
            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mixed, self.off_exp_in_rot, hs, exps_had)?;
        }
        if self.cal_dump.is_some() || (self.lookahead && l + 1 < cfg.num_hidden_layers) {
            vk.barrier_transfer();
            vk.cmd_copy(
                &self.act_buf,
                self.off_mixed as usize * 4,
                &self.io_buf,
                self.io_hidden_f32 as usize * 4,
                hs as usize * 4,
            );
        }
        Ok(())
    }

    pub(super) fn submit_next_layer_lookahead(&mut self, model: &Qwen4MoeVulkanModel, l: usize) {
        if !self.lookahead || l + 1 >= model.cfg.num_hidden_layers {
            return;
        }
        let next_l = l + 1;
        let n_pred = predict_router_topk_with_probs(
            &self.pred_hidden,
            None,
            model.cfg.rms_norm_eps,
            &model.routers_f32[next_l],
            model.cfg.num_experts,
            &mut self.pred_eids,
            &mut self.pred_probs,
            None,
            &mut self.pred_scratch,
        );
        self.expert_cache.submit_lookahead_prefetches(
            &model.weights,
            next_l,
            &model.expert_names[next_l],
            &self.pred_eids[..n_pred],
            &self.pred_probs[..n_pred],
        );
    }

    fn record_experts_subset(
        &self,
        l: usize,
        run_shared: bool,
        mask: u16,
        selected: &[(usize, f32)],
        exp_locs: &[(usize, usize)],
    ) -> Result<(), String> {
        let model = &self.model;
        let cfg = &model.cfg;
        let vk = &model.vk;
        let layer = &model.layers[l];
        let slab = &model.slabs[layer.slab_idx];
        let hs = cfg.hidden_size as u32;
        let top_k = cfg.num_experts_per_tok;
        let moe_inter = cfg.moe_intermediate_size as u32;
        let en = &model.expert_names[l];
        let gguf_gate_words = (en.gate_bytes / 4) as u32;
        let gguf_up_words = (en.up_bytes / 4) as u32;
        let p_gate = if en.gate_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };
        let p_up = if en.up_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };
        let p_down = if en.down_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };

        let shexp_in_had = layer.shexp_gate.had_log2;
        let shexp_in_off = if shexp_in_had > 0 { self.off_shexp_in_rot } else { self.off_mixed };
        let exp_in_off = if en.exps_had == 0 {
            self.off_mixed
        } else if en.exps_had == shexp_in_had {
            self.off_shexp_in_rot
        } else {
            self.off_exp_in_rot
        };

        if run_shared {
            vk.dispatch_mat_gemv_glu(
                slab,
                &layer.shexp_gate,
                &layer.shexp_up,
                &self.act_buf,
                &self.act_buf,
                shexp_in_off / 4,
                self.off_shexp_act,
                self.off_shexp_up,
                0,
            )?;
        }
        if en.is_fitq() {
            let mut active_ks = Vec::with_capacity(top_k);
            let mut hdrs = Vec::with_capacity(top_k);
            for k in 0..top_k {
                if (mask & (1u16 << k)) == 0 {
                    continue;
                }
                let eid = selected[k].0;
                let hdr = model.weights.fitq_expert_header(l, eid)?;
                active_ks.push(k);
                hdrs.push(hdr);
            }
            let mut shared_gu_rot = false;
            if !active_ks.is_empty() && hdrs[0].gu_rot_in > 1 {
                if model.weights.fitq_layer_shared_gu_in(l) {
                    shared_gu_rot = true;
                } else {
                    let b0 = model.weights.fitq_expert_bytes(l, selected[active_ks[0]].0)?;
                    let sign_len = (hs as usize).div_ceil(32) * 4;
                    let s0_off = hdrs[0].gu_in_signs_off_w as usize * 4;
                    let s0 = &b0[s0_off..s0_off + sign_len];
                    shared_gu_rot = true;
                    for i in 1..active_ks.len() {
                        if hdrs[i].gu_rot_in != hdrs[0].gu_rot_in {
                            shared_gu_rot = false;
                            break;
                        }
                        let bi = model.weights.fitq_expert_bytes(l, selected[active_ks[i]].0)?;
                        let si_off = hdrs[i].gu_in_signs_off_w as usize * 4;
                        if &bi[si_off..si_off + sign_len] != s0 {
                            shared_gu_rot = false;
                            break;
                        }
                    }
                }
            }
            if shared_gu_rot {
                let k0 = active_ks[0];
                let hdr0 = hdrs[0];
                let (slab_idx, byte_off) = exp_locs[k0];
                let eslab = &self.expert_cache.slabs[slab_idx];
                let base_w = (byte_off / 4) as u32;
                vk.dispatch(
                    &vk.p_fitq_fwht,
                    &[&self.act_buf, &self.act_buf, eslab, &self.act_buf],
                    &FitqFwhtPush {
                        total_blocks: hs / hdr0.gu_rot_in,
                        block_size: hdr0.gu_rot_in,
                        vec_len: hs,
                        x_f32_off: self.off_mixed,
                        y_f32_off: self.off_exp_in_rot,
                        signs_word_off: base_w + hdr0.gu_in_signs_off_w,
                        idx_off: 0xFFFF_FFFF,
                        mode: 1,
                        batch: 1,
                    },
                    hs / hdr0.gu_rot_in,
                    1,
                    1,
                )?;
                vk.barrier();
                for (&k, &hdr) in active_ks.iter().zip(hdrs.iter()) {
                    let (slab_idx, byte_off) = exp_locs[k];
                    let eslab = &self.expert_cache.slabs[slab_idx];
                    let base_w = (byte_off / 4) as u32;
                    let gu_off = self.off_exp_gu + (k as u32) * (2 * moe_inter);
                    vk.dispatch(
                        &vk.p_fitq_gemm,
                        &[eslab, &self.act_buf, &self.act_buf],
                        &FitqGemmPush {
                            rows: 2 * moe_inter,
                            cols: hs,
                            streams_word_off: base_w + hdr.gu_streams_off_w,
                            srow_word_off: base_w + hdr.gu_srow_off_w,
                            code_id: hdr.gu_code_id,
                            unit_bits: hdr.gu_unit_bits,
                            x_f32_off: self.off_exp_in_rot,
                            y_f32_off: gu_off,
                            batch: 1,
                            y_row_stride: 2 * moe_inter,
                            x_row_stride: hs,
                        },
                        (2 * moe_inter).div_ceil(16),
                        1,
                        1,
                    )?;
                }
                vk.barrier();
            } else {
                for (&k, &hdr) in active_ks.iter().zip(hdrs.iter()) {
                    let (slab_idx, byte_off) = exp_locs[k];
                    let eslab = &self.expert_cache.slabs[slab_idx];
                    let base_w = (byte_off / 4) as u32;
                    let gu_off = self.off_exp_gu + (k as u32) * (2 * moe_inter);
                    let x_gu_off = if hdr.gu_rot_in > 1 {
                        vk.dispatch(
                            &vk.p_fitq_fwht,
                            &[&self.act_buf, &self.act_buf, eslab, &self.act_buf],
                            &FitqFwhtPush {
                                total_blocks: hs / hdr.gu_rot_in,
                                block_size: hdr.gu_rot_in,
                                vec_len: hs,
                                x_f32_off: self.off_mixed,
                                y_f32_off: self.off_exp_in_rot,
                                signs_word_off: base_w + hdr.gu_in_signs_off_w,
                                idx_off: 0xFFFF_FFFF,
                                mode: 1,
                                batch: 1,
                            },
                            hs / hdr.gu_rot_in,
                            1,
                            1,
                        )?;
                        vk.barrier();
                        self.off_exp_in_rot
                    } else {
                        self.off_mixed
                    };
                    vk.dispatch(
                        &vk.p_fitq_gemm,
                        &[eslab, &self.act_buf, &self.act_buf],
                        &FitqGemmPush {
                            rows: 2 * moe_inter,
                            cols: hs,
                            streams_word_off: base_w + hdr.gu_streams_off_w,
                            srow_word_off: base_w + hdr.gu_srow_off_w,
                            code_id: hdr.gu_code_id,
                            unit_bits: hdr.gu_unit_bits,
                            x_f32_off: x_gu_off,
                            y_f32_off: gu_off,
                            batch: 1,
                            y_row_stride: 2 * moe_inter,
                            x_row_stride: hs,
                        },
                        (2 * moe_inter).div_ceil(16),
                        1,
                        1,
                    )?;
                    vk.barrier();
                }
            }
            let mut any_gu_rot_out = false;
            for (&k, &hdr) in active_ks.iter().zip(hdrs.iter()) {
                if hdr.gu_rot_out > 1 {
                    any_gu_rot_out = true;
                    let (slab_idx, byte_off) = exp_locs[k];
                    let eslab = &self.expert_cache.slabs[slab_idx];
                    let base_w = (byte_off / 4) as u32;
                    let gu_off = self.off_exp_gu + (k as u32) * (2 * moe_inter);
                    vk.dispatch(
                        &vk.p_fitq_fwht,
                        &[&self.act_buf, &self.act_buf, eslab, &self.act_buf],
                        &FitqFwhtPush {
                            total_blocks: (2 * moe_inter) / hdr.gu_rot_out,
                            block_size: hdr.gu_rot_out,
                            vec_len: 2 * moe_inter,
                            x_f32_off: gu_off,
                            y_f32_off: gu_off,
                            signs_word_off: base_w + hdr.gu_out_signs_off_w,
                            idx_off: 0xFFFF_FFFF,
                            mode: 2,
                            batch: 1,
                        },
                        (2 * moe_inter) / hdr.gu_rot_out,
                        1,
                        1,
                    )?;
                }
            }
            if any_gu_rot_out {
                vk.barrier();
            }
            for &k in &active_ks {
                let gu_off = self.off_exp_gu + (k as u32) * (2 * moe_inter);
                vk.dispatch(
                    &vk.p_act_mul,
                    &[&self.act_buf, &self.act_buf, &self.act_buf],
                    &ActMulPush {
                        count: moe_inter,
                        a_off: gu_off,
                        b_off: gu_off + moe_inter,
                        d_off: self.off_exp_act + (k as u32) * moe_inter,
                        mode: 0,
                        alpha: 1.0,
                        b_stride: 0,
                    },
                    moe_inter.div_ceil(64),
                    1,
                    1,
                )?;
            }
        } else if en.is_aegon() {
            for &dt in &ExpertDType::ALL {
                if (en.dtype_mask & (1u8 << dt.fmt_id())) == 0 {
                    continue;
                }
                let lay = &model.expert_layouts[dt.fmt_id() as usize];
                for k in 0..top_k {
                    if (mask & (1u16 << k)) == 0 || en.dtype_of(selected[k].0) != dt {
                        continue;
                    }
                    let (slab_idx, byte_off) = exp_locs[k];
                    let eslab = &self.expert_cache.slabs[slab_idx];
                    let base_w = (byte_off / 4) as u32;
                    let k_off = (k as u32) * moe_inter;
                    match dt {
                        ExpertDType::Q2G64 => {
                            vk.dispatch(
                                &vk.p_q2g64_moe_gemm_glu,
                                &[eslab, &self.act_buf, &self.act_buf, &self.act_buf],
                                &Q2g32GemmGluPush {
                                    rows: moe_inter,
                                    cols: hs,
                                    g_qs_word_off: base_w,
                                    g_sc_word_off: base_w + lay.gate_sc_words,
                                    u_qs_word_off: base_w + lay.gate_words,
                                    u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                    x_vec4_off: exp_in_off / 4,
                                    y_f32_off: self.off_exp_act + k_off,
                                    batch: 1,
                                    y_row_stride: moe_inter,
                                    idx_off: 0xFFFF_FFFF,
                                },
                                moe_inter.div_ceil(4).min(65535),
                                1,
                                1,
                            )?;
                        }
                        ExpertDType::Q2G32 => {
                            let push = Q2g32GemvGluPush {
                                rows: moe_inter,
                                cols: hs,
                                g_qs_word_off: base_w,
                                g_sc_word_off: base_w + lay.gate_sc_words,
                                u_qs_word_off: base_w + lay.gate_words,
                                u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                x_vec4_off: exp_in_off / 4,
                                y_f32_off: self.off_exp_act + k_off,
                                mode: 0,
                            };
                            vk.cmd_q2g32_gemv_glu(eslab, &self.act_buf, &self.act_buf, &push)?;
                        }
                        ExpertDType::Q3G32 => {
                            vk.dispatch(
                                &vk.p_q3g32_moe_gemm_glu,
                                &[eslab, &self.act_buf, &self.act_buf, &self.act_buf],
                                &Q3g32GemmGluPush {
                                    rows: moe_inter,
                                    cols: hs,
                                    g_qs_word_off: base_w,
                                    g_hi1_word_off: base_w + lay.gate_hi1_words,
                                    g_sc_word_off: base_w + lay.gate_sc_words,
                                    u_qs_word_off: base_w + lay.gate_words,
                                    u_hi1_word_off: base_w + lay.gate_words + lay.gate_hi1_words,
                                    u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                    x_vec4_off: exp_in_off / 4,
                                    y_f32_off: self.off_exp_act + k_off,
                                    batch: 1,
                                    y_row_stride: moe_inter,
                                    idx_off: 0xFFFF_FFFF,
                                },
                                moe_inter.div_ceil(4).min(65535),
                                1,
                                1,
                            )?;
                        }
                        ExpertDType::Q4G32 => {
                            let push = Q4GemvGluPush {
                                rows: moe_inter,
                                cols: hs,
                                g_qs_word_off: base_w,
                                g_sc_word_off: base_w + lay.gate_sc_words,
                                u_qs_word_off: base_w + lay.gate_words,
                                u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                x_vec4_off: exp_in_off / 4,
                                y_f32_off: self.off_exp_act + k_off,
                                mode: 0,
                            };
                            vk.dispatch_q4_gemv_glu(eslab, &self.act_buf, &self.act_buf, &push)?;
                        }
                    }
                }
            }
        } else {
            for k in 0..top_k {
                if (mask & (1u16 << k)) == 0 {
                    continue;
                }
                let (slab_idx, byte_off) = exp_locs[k];
                let eslab = &self.expert_cache.slabs[slab_idx];
                let base_w = (byte_off / 4) as u32;
                let k_off = (k as u32) * moe_inter;
                vk.dispatch(
                    p_gate,
                    &[eslab, &self.act_buf, &self.act_buf],
                    &Q2kGemvPush {
                        rows: moe_inter, cols: hs,
                        w_word_off: base_w, x_f32_off: self.off_mixed, y_f32_off: self.off_exp_gate + k_off, alpha: 1.0,
                    },
                    moe_inter.div_ceil(4), 1, 1,
                )?;
                vk.dispatch(
                    p_up,
                    &[eslab, &self.act_buf, &self.act_buf],
                    &Q2kGemvPush {
                        rows: moe_inter, cols: hs,
                        w_word_off: base_w + gguf_gate_words, x_f32_off: self.off_mixed, y_f32_off: self.off_exp_up + k_off, alpha: 1.0,
                    },
                    moe_inter.div_ceil(4), 1, 1,
                )?;
            }
        }
        vk.barrier();
        if vk.is_profiling() {
            vk.prof_mark(if l < 22 { "dec_w1_lo" } else { "dec_w1_hi" });
        }

        if !en.is_aegon() && !en.is_fitq() && mask != 0 {
            for k in 0..top_k {
                if (mask & (1u16 << k)) == 0 {
                    continue;
                }
                let k_off = (k as u32) * moe_inter;
                vk.dispatch(
                    &vk.p_act_mul,
                    &[&self.act_buf, &self.act_buf, &self.act_buf],
                    &ActMulPush { count: moe_inter, a_off: self.off_exp_gate + k_off, b_off: self.off_exp_up + k_off, d_off: self.off_exp_act + k_off, mode: 0, alpha: 1.0, b_stride: 0 },
                    moe_inter.div_ceil(64), 1, 1,
                )?;
            }
            vk.barrier();
        }

        let rot_shexp_down = run_shared && layer.shexp_down.had_log2 > 0;
        let rot_exps_down = en.is_aegon() && en.exps_had > 0 && mask != 0;
        if rot_shexp_down || rot_exps_down {
            if rot_shexp_down {
                vk.cmd_fwht(
                    &self.act_buf,
                    &self.act_buf,
                    self.off_shexp_act,
                    self.off_shexp_act,
                    layer.shexp_down.cols,
                    layer.shexp_down.had_log2,
                )?;
            }
            if rot_exps_down {
                for k in 0..top_k {
                    if (mask & (1u16 << k)) == 0 {
                        continue;
                    }
                    let k_off = self.off_exp_act + (k as u32) * moe_inter;
                    vk.cmd_fwht(&self.act_buf, &self.act_buf, k_off, k_off, moe_inter, en.exps_had)?;
                }
            }
            vk.barrier();
            if vk.is_profiling() {
                vk.prof_mark("dec_w2b_fwht");
            }
        }

        if run_shared {
            vk.dispatch_mat_gemv(
                slab,
                &layer.shexp_down,
                None,
                &self.act_buf,
                &self.act_buf,
                self.off_shexp_act / 4,
                self.off_moe_acc,
                1.0,
                0,
            )?;
        }
        if en.is_fitq() {
            let mut active_dn = Vec::with_capacity(top_k);
            for k in 0..top_k {
                if (mask & (1u16 << k)) == 0 {
                    continue;
                }
                active_dn.push((k, model.weights.fitq_expert_header(l, selected[k].0)?));
            }
            let mut any_dn_in_rot = false;
            for &(k, hdr) in &active_dn {
                if hdr.dn_rot_in > 1 {
                    any_dn_in_rot = true;
                    let (slab_idx, byte_off) = exp_locs[k];
                    let eslab = &self.expert_cache.slabs[slab_idx];
                    let base_w = (byte_off / 4) as u32;
                    let act_off = self.off_exp_act + (k as u32) * moe_inter;
                    vk.dispatch(
                        &vk.p_fitq_fwht,
                        &[&self.act_buf, &self.act_buf, eslab, &self.act_buf],
                        &FitqFwhtPush {
                            total_blocks: moe_inter / hdr.dn_rot_in,
                            block_size: hdr.dn_rot_in,
                            vec_len: moe_inter,
                            x_f32_off: act_off,
                            y_f32_off: act_off,
                            signs_word_off: base_w + hdr.dn_in_signs_off_w,
                            idx_off: 0xFFFF_FFFF,
                            mode: 1,
                            batch: 1,
                        },
                        moe_inter / hdr.dn_rot_in,
                        1,
                        1,
                    )?;
                }
            }
            if any_dn_in_rot {
                vk.barrier();
            }
            let mut any_dn_out_rot = false;
            for &(k, hdr) in &active_dn {
                let (slab_idx, byte_off) = exp_locs[k];
                let eslab = &self.expert_cache.slabs[slab_idx];
                let base_w = (byte_off / 4) as u32;
                let act_off = self.off_exp_act + (k as u32) * moe_inter;
                let down_off = self.off_exp_down + (k as u32) * hs;
                vk.dispatch(
                    &vk.p_fitq_gemm,
                    &[eslab, &self.act_buf, &self.act_buf],
                    &FitqGemmPush {
                        rows: hs,
                        cols: moe_inter,
                        streams_word_off: base_w + hdr.dn_streams_off_w,
                        srow_word_off: base_w + hdr.dn_srow_off_w,
                        code_id: hdr.dn_code_id,
                        unit_bits: hdr.dn_unit_bits,
                        x_f32_off: act_off,
                        y_f32_off: down_off,
                        batch: 1,
                        y_row_stride: hs,
                        x_row_stride: moe_inter,
                    },
                    hs.div_ceil(16),
                    1,
                    1,
                )?;
                if hdr.dn_rot_out > 1 {
                    any_dn_out_rot = true;
                }
            }
            if any_dn_out_rot {
                vk.barrier();
                for &(k, hdr) in &active_dn {
                    if hdr.dn_rot_out > 1 {
                        let (slab_idx, byte_off) = exp_locs[k];
                        let eslab = &self.expert_cache.slabs[slab_idx];
                        let base_w = (byte_off / 4) as u32;
                        let down_off = self.off_exp_down + (k as u32) * hs;
                        vk.dispatch(
                            &vk.p_fitq_fwht,
                            &[&self.act_buf, &self.act_buf, eslab, &self.act_buf],
                            &FitqFwhtPush {
                                total_blocks: hs / hdr.dn_rot_out,
                                block_size: hdr.dn_rot_out,
                                vec_len: hs,
                                x_f32_off: down_off,
                                y_f32_off: down_off,
                                signs_word_off: base_w + hdr.dn_out_signs_off_w,
                                idx_off: 0xFFFF_FFFF,
                                mode: 2,
                                batch: 1,
                            },
                            hs / hdr.dn_rot_out,
                            1,
                            1,
                        )?;
                    }
                }
            }
        } else if en.is_aegon() {
            for &dt in &ExpertDType::ALL {
                if (en.dtype_mask & (1u8 << dt.fmt_id())) == 0 {
                    continue;
                }
                let lay = &model.expert_layouts[dt.fmt_id() as usize];
                for k in 0..top_k {
                    if (mask & (1u16 << k)) == 0 || en.dtype_of(selected[k].0) != dt {
                        continue;
                    }
                    let (slab_idx, byte_off) = exp_locs[k];
                    let eslab = &self.expert_cache.slabs[slab_idx];
                    let base_w = (byte_off / 4) as u32;
                    let d_base = base_w + lay.gate_words + lay.up_words;
                    let x_vec4_off = (self.off_exp_act + (k as u32) * moe_inter) / 4;
                    let y_f32_off = self.off_exp_down + (k as u32) * hs;
                    match dt {
                        ExpertDType::Q2G64 => {
                            vk.dispatch(
                                &vk.p_q2g64_moe_gemv,
                                &[eslab, &self.act_buf, &self.act_buf],
                                &Q2g32GemvPush {
                                    rows: hs,
                                    cols: moe_inter,
                                    qs_word_off: d_base,
                                    sc_word_off: d_base + lay.down_sc_words,
                                    x_vec4_off,
                                    y_f32_off,
                                    alpha: 1.0,
                                    add_to_y: 0,
                                },
                                hs.div_ceil(16).min(65535),
                                1,
                                1,
                            )?;
                        }
                        ExpertDType::Q2G32 => {
                            let push = Q2g32GemvPush {
                                rows: hs,
                                cols: moe_inter,
                                qs_word_off: d_base,
                                sc_word_off: d_base + lay.down_sc_words,
                                x_vec4_off,
                                y_f32_off,
                                alpha: 1.0,
                                add_to_y: 0,
                            };
                            vk.cmd_q2g32_gemv(eslab, &self.act_buf, &self.act_buf, &push)?;
                        }
                        ExpertDType::Q3G32 => {
                            vk.dispatch(
                                &vk.p_q3g32_moe_gemv,
                                &[eslab, &self.act_buf, &self.act_buf],
                                &Q3g32GemvPush {
                                    rows: hs,
                                    cols: moe_inter,
                                    qs_word_off: d_base,
                                    hi1_word_off: d_base + lay.down_hi1_words,
                                    sc_word_off: d_base + lay.down_sc_words,
                                    x_vec4_off,
                                    y_f32_off,
                                    alpha: 1.0,
                                    add_to_y: 0,
                                },
                                hs.div_ceil(16).min(65535),
                                1,
                                1,
                            )?;
                        }
                        ExpertDType::Q4G32 => {
                            let push = Q4GemvPush {
                                rows: hs,
                                cols: moe_inter,
                                qs_word_off: d_base,
                                sc_word_off: d_base + lay.down_sc_words,
                                x_vec4_off,
                                y_f32_off,
                                alpha: 1.0,
                                add_to_y: 0,
                            };
                            vk.dispatch_q4_gemv(eslab, &self.act_buf, &self.act_buf, &push)?;
                        }
                    }
                }
            }
        } else {
            for k in 0..top_k {
                if (mask & (1u16 << k)) == 0 {
                    continue;
                }
                let (slab_idx, byte_off) = exp_locs[k];
                let eslab = &self.expert_cache.slabs[slab_idx];
                let base_w = (byte_off / 4) as u32;
                vk.dispatch(
                    p_down,
                    &[eslab, &self.act_buf, &self.act_buf],
                    &Q2kGemvPush {
                        rows: hs, cols: moe_inter,
                        w_word_off: base_w + gguf_gate_words + gguf_up_words,
                        x_f32_off: self.off_exp_act + (k as u32) * moe_inter,
                        y_f32_off: self.off_exp_down + (k as u32) * hs,
                        alpha: 1.0,
                    },
                    hs.div_ceil(4), 1, 1,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn run_ple_layer(&mut self, token_id: u32, ple_w: &PleLayerWeights) -> Result<(), String> {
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
        let mut rows = [0usize; 32];
        for h in 0..h_per {
            rows[h] = ((mix_bi % cfg.ple_head_vocab_sizes[h]) + cfg.ple_head_offsets[h]) as usize;
        }
        for h in 0..h_per {
            let gh = h_per + h;
            rows[gh] = ((mix_tri % cfg.ple_head_vocab_sizes[gh]) + cfg.ple_head_offsets[gh]) as usize;
        }
        match model.weights.matrix("per_layer_token_embd.weight") {
            Ok(TensorView::Gguf { ggml_type, bytes, rows: n_rows, cols }) => {
                if let Ok(stride) = ggml_type.row_bytes(cols) {
                    for gh in 0..(2 * h_per) {
                        let r = rows[gh].min(n_rows - 1);
                        madvise_willneed(unsafe { bytes.as_ptr().add(r * stride) }, stride);
                    }
                }
            }
            Ok(TensorView::AegonQ4RowPacked { bytes, rows: n_rows, cols }) => {
                let stride = aegon_core::quant::q4_row_stride_bytes(cols);
                for gh in 0..(2 * h_per) {
                    let r = rows[gh].min(n_rows - 1);
                    madvise_willneed(unsafe { bytes.as_ptr().add(r * stride) }, stride);
                }
            }
            Ok(TensorView::AegonQ8RowPacked { bytes, rows: n_rows, cols }) => {
                let stride = aegon_core::quant::q8_row_stride_bytes(cols);
                for gh in 0..(2 * h_per) {
                    let r = rows[gh].min(n_rows - 1);
                    madvise_willneed(unsafe { bytes.as_ptr().add(r * stride) }, stride);
                }
            }
            _ => {}
        }
        for gh in 0..(2 * h_per) {
            model.weights.lookup_row_f32(
                "per_layer_token_embd.weight",
                rows[gh],
                &mut self.ple_emb[gh * h_dim..(gh + 1) * h_dim],
            )?;
        }
        let emb_dim = self.ple_emb.len();
        quantize_act_q8_g32(&self.ple_emb, &mut self.act_q[..emb_dim], &mut self.act_sc[..emb_dim / 32], &mut self.act_sum[..emb_dim / 32]);
        let kp_v = model.weights.matrix(&ple_w.key_proj)?;
        gemv_view_pool(&self.pool, kp_v, &self.ple_emb, &self.act_q[..emb_dim], &self.act_sc[..emb_dim / 32], &self.act_sum[..emb_dim / 32], &mut self.ple_key);
        let vp_v = model.weights.matrix(&ple_w.value_proj)?;
        gemv_view_pool(&self.pool, vp_v, &self.ple_emb, &self.act_q[..emb_dim], &self.act_sc[..emb_dim / 32], &self.act_sum[..emb_dim / 32], &mut self.ple_val);
        group_rmsnorm(&self.ple_key, &ple_w.norm_key, hs, eps, &mut self.ple_key_n);
        group_rmsnorm(&self.h_streams_host, &ple_w.norm_query, hs, eps, &mut self.ple_query_n);
        let inv_sqrt_hs = 1.0 / (hs as f32).sqrt();
        for s in 0..hc {
            let off = s * hs;
            let mut dot = 0.0f32;
            for d in 0..hs { dot += self.ple_key_n[off + d] * self.ple_query_n[off + d]; }
            let g_raw = dot * inv_sqrt_hs;
            let g_sign = if g_raw > 0.0 { 1.0 } else if g_raw < 0.0 { -1.0 } else { 0.0 };
            let sig = sigmoid(g_raw.abs().max(1e-6).sqrt() * g_sign);
            for d in 0..hs { self.ple_gv[off + d] = sig * self.ple_val[d]; }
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
            self.h_streams_host[c] += self.ple_gv[c] + silu(conv);
        }
        ple_st.conv_hist[r0 * hc_hs..(r0 + 1) * hc_hs].copy_from_slice(&self.ple_gv_n);
        ple_st.ring_pos = (r0 + 1) % st_len;
        Ok(())
    }

    fn record_single_final_epilogue(&self, compute_logits: bool) -> Result<(), String> {
        let model = &self.model;
        let vk = &model.vk;
        let hs = model.cfg.hidden_size as u32;
        let final_slot = self
            .aux_layer_slot
            .get(model.cfg.num_hidden_layers)
            .copied()
            .flatten();
        if compute_logits || final_slot.is_some() {
            self.record_hc_mix(
                vk,
                &model.lm_slab,
                model.output_hc_norm_f32,
                model.output_hc_down,
                model.output_hc_up,
                false,
            )?;
            if let Some(slot) = final_slot {
                let p_tap = self.p_aux_tap.as_ref().expect("aux tap pipeline");
                let aux_dev = self.aux_verify_dev.as_ref().expect("aux verify dev buffer");
                let hs_v4 = hs / 4;
                vk.dispatch(
                    p_tap,
                    &[&self.act_buf, aux_dev],
                    &AuxTapPush {
                        hs_vec4: hs_v4,
                        n_aux: self.aux_layers.len() as u32,
                        slot,
                        src_vec4_off: self.off_mixed / 4,
                        dst_vec4_off: 0,
                    },
                    hs_v4.div_ceil(64),
                    1,
                    1,
                )?;
            }
        }
        if compute_logits {
            let lm_had = model.lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
            let lm_x = if lm_had > 0 {
                vk.cmd_fwht(
                    &self.act_buf,
                    &self.act_buf,
                    self.off_mixed,
                    self.off_rot,
                    hs,
                    lm_had,
                )?;
                vk.barrier();
                self.off_rot
            } else {
                self.off_mixed
            };
            for chunk in &model.lm_chunks {
                vk.dispatch_mat_gemv(
                    &chunk.slab,
                    &chunk.mat,
                    None,
                    &self.act_buf,
                    &self.io_buf,
                    lm_x / 4,
                    self.io_logits_f32 + chunk.row_start,
                    1.0,
                    0,
                )?;
            }
        }
        if !self.aux_layers.is_empty()
            && self.aux_host_readback
            && let (Some(aux_dev), Some(aux_host)) =
                (self.aux_verify_dev.as_ref(), self.aux_verify_host_buf.as_ref())
        {
            vk.barrier_transfer();
            vk.cmd_copy(
                aux_dev,
                0,
                aux_host,
                0,
                self.aux_layers.len() * (hs as usize) * 4,
            );
        }
        Ok(())
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        self.wait_prewarm_if_pending();
        let _prewarm_guard = self.expert_cache.enter_foreground();
        self.ensure_aux_verify_host_buf()?;
        let _ = self.expert_cache.maybe_check_t2_pressure(self.pinned_bytes());
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let vk = &model.vk;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let top_k = cfg.num_experts_per_tok;
        let moe_inter = cfg.moe_intermediate_size as u32;

        model.weights.lookup_row_f32("token_embd.weight", token_id as usize, &mut self.emb_tmp)?;
        for s in 0..hc {
            self.h_streams_host[s * hs..(s + 1) * hs].copy_from_slice(&self.emb_tmp);
        }
        unsafe {
            ptr::copy_nonoverlapping(self.h_streams_host.as_ptr() as *const u8, self.io_buf.mapped, hc_hs * 4);
        }

        let mut selected = [(0usize, 0.0f32); 16];
        let mut exp_locs = [(0usize, 0usize); 16];
        let mut stg_copies: Vec<StagingCopy> = Vec::with_capacity(top_k);
        let mut pf_stg_copies: Vec<StagingCopy> = Vec::with_capacity(top_k);
        let mut pending_slots: Vec<PendingSlotInfo> = Vec::with_capacity(top_k);
        let mut miss_jobs: Vec<MissJob> = Vec::with_capacity(top_k);
        let mut selected_eids = [0u32; 16];
        let mut trunk_already_run = false;

        let overlap_enabled = std::env::var("AEGON_VK_MOE_OVERLAP")
            .map(|v| v != "0")
            .unwrap_or(true);
        let all_mask = ((1u32 << top_k) - 1) as u16;
        let _ = moe_inter;

        for l in 0..cfg.num_hidden_layers {
            if !trunk_already_run {
                if let Some(ple_w) = &model.ple_weights[l] {
                    let t_ple = std::time::Instant::now();
                    unsafe {
                        ptr::copy_nonoverlapping(self.io_buf.mapped as *const f32, self.h_streams_host.as_mut_ptr(), hc_hs);
                    }
                    self.run_ple_layer(token_id, ple_w)?;
                    unsafe {
                        ptr::copy_nonoverlapping(self.h_streams_host.as_ptr() as *const u8, self.io_buf.mapped, hc_hs * 4);
                    }
                    if self.profile { self.prof_ple_us += t_ple.elapsed().as_micros() as u64; }
                }
                let t_gpu = std::time::Instant::now();
                let do_vk_prof = vk.is_profiling();
                vk.begin_batch()?;
                if do_vk_prof { vk.prof_begin(); }
                vk.cmd_copy(&self.io_buf, 0, &self.act_buf, self.off_h_streams as usize * 4, hc_hs * 4);
                vk.barrier_transfer();
                self.record_layer_trunk(l, pos)?;
                if do_vk_prof { vk.prof_mark("dec_trunk_solo"); }
                vk.submit_and_wait()?;
                if do_vk_prof
                    && let Some((_, phases)) = vk.prof_collect_ms()
                {
                    for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                }
                if self.profile { self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64; }
            }

            let (sh_scale, top_slice) = {
                let r_slice = unsafe {
                    std::slice::from_raw_parts(
                        (self.io_buf.mapped as *const f32).add(self.io_router_f32 as usize),
                        cfg.num_experts,
                    )
                };
                let sh_dot = unsafe {
                    *(self.io_buf.mapped as *const f32).add(self.io_shdot_f32 as usize)
                };
                let max_r = r_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut probs = [0.0f32; 256];
                let mut sum_r = 0.0f32;
                for (i, &v) in r_slice.iter().enumerate() {
                    let e = (v - max_r).exp();
                    probs[i] = e;
                    sum_r += e;
                }
                let inv_r = 1.0 / sum_r;
                for k in 0..top_k {
                    selected[k] = (0, f32::NEG_INFINITY);
                }
                for (eid, &p_raw) in probs[..cfg.num_experts].iter().enumerate() {
                    let p = p_raw * inv_r;
                    if p > selected[top_k - 1].1 {
                        let mut ins = top_k - 1;
                        while ins > 0 && p > selected[ins - 1].1 {
                            selected[ins] = selected[ins - 1];
                            ins -= 1;
                        }
                        selected[ins] = (eid, p);
                    }
                }
                if self.recording_prefill_preds {
                    let slot_vec = &mut self.prefill_last_preds[l];
                    slot_vec.clear();
                    for &(eid, raw_p) in &selected[..top_k] {
                        slot_vec.push((eid as u32, raw_p));
                    }
                }
                let top_sum: f32 = selected[..top_k].iter().map(|&(_, w)| w).sum();
                let inv_t = if top_sum > 0.0 { 1.0 / top_sum } else { 1.0 };
                for pair in &mut selected[..top_k] {
                    pair.1 *= inv_t;
                }
                (sigmoid(sh_dot), &selected[..top_k])
            };

            if let Some(cal) = &mut self.cal_dump {
                let x_slice = unsafe {
                    std::slice::from_raw_parts(
                        (self.io_buf.mapped as *const f32).add(self.io_hidden_f32 as usize),
                        hs,
                    )
                };
                cal.record_token(l, x_slice, top_slice, 1.0)?;
            }
            if self.lookahead && l + 1 < cfg.num_hidden_layers {
                unsafe {
                    let src = (self.io_buf.mapped as *const f32).add(self.io_hidden_f32 as usize);
                    ptr::copy_nonoverlapping(src, self.pred_hidden.as_mut_ptr(), hs);
                }
            }

            unsafe {
                let w_dst = (self.io_buf.mapped as *mut f32).add(self.io_exp_w_f32 as usize);
                for k in 0..top_k {
                    *w_dst.add(k) = top_slice[k].1;
                }
            }

            let en = &model.expert_names[l];
            if vk.is_profiling() && en.is_aegon() {
                for &(eid, _) in top_slice {
                    self.vk_prof_dec_assigns[en.dtype_of(eid).fmt_id() as usize] += 1;
                }
            }
            self.total_routed_assignments += top_k as u64;
            self.total_unique_expert_reads += top_k as u64;
            for k in 0..top_k {
                selected_eids[k] = top_slice[k].0 as u32;
            }
            let hit_mask = self.expert_cache.plan_resolve(
                &model.weights,
                l,
                en,
                &selected_eids[..top_k],
                &mut exp_locs[..top_k],
                &mut stg_copies,
                &mut pending_slots,
                &mut miss_jobs,
            )? as u16;
            let n_misses = miss_jobs.len();
            let miss_mask = all_mask & !hit_mask;
            pf_stg_copies.clear();

            if (n_misses > 0 || !pending_slots.is_empty()) && overlap_enabled {
                let t_gpu = std::time::Instant::now();
                let do_vk_prof = vk.is_profiling();
                vk.begin_batch()?;
                if do_vk_prof { vk.prof_begin(); }
                vk.cmd_copy(&self.io_buf, self.io_exp_w_f32 as usize * 4, &self.act_buf, self.off_exp_w as usize * 4, top_k * 4);
                vk.barrier_transfer();
                if do_vk_prof { vk.prof_mark("dec_upload"); }
                self.record_experts_subset(l, true, hit_mask, top_slice, &exp_locs[..top_k])?;
                if do_vk_prof { vk.prof_mark(if l < 22 { "dec_w3_lo" } else { "dec_w3_hi" }); }
                vk.submit_async()?;

                let t_miss = std::time::Instant::now();
                if n_misses > 0 {
                    self.expert_cache
                        .execute_miss_jobs(&self.pool, &miss_jobs[..n_misses])?;
                }
                for info in pending_slots.drain(..) {
                    self.expert_cache.finish_pending_slot(
                        &model.weights,
                        l,
                        en,
                        info,
                        &mut pf_stg_copies,
                    )?;
                }
                if self.profile { self.prof_miss_us += t_miss.elapsed().as_micros() as u64; }

                vk.wait_fence()?;
                if do_vk_prof
                    && let Some((_, phases)) = vk.prof_collect_ms()
                {
                    for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                }

                vk.begin_batch()?;
                if do_vk_prof { vk.prof_begin(); }
                if !stg_copies.is_empty() || !pf_stg_copies.is_empty() {
                    self.expert_cache
                        .record_dgpu_demote_copies(&stg_copies, &pf_stg_copies);
                    for c in &stg_copies {
                        vk.cmd_copy(&self.expert_cache.staging, c.src_off, &self.expert_cache.slabs[c.dst_slab], c.dst_off, c.len);
                    }
                    for c in &pf_stg_copies {
                        vk.cmd_copy(&self.expert_cache.prefetch_staging, c.src_off, &self.expert_cache.slabs[c.dst_slab], c.dst_off, c.len);
                    }
                    vk.barrier_transfer();
                    if do_vk_prof { vk.prof_mark("dec_upload"); }
                }
                self.record_experts_subset(l, false, miss_mask, top_slice, &exp_locs[..top_k])?;
                vk.barrier();
                if do_vk_prof { vk.prof_mark(if l < 22 { "dec_w3_lo" } else { "dec_w3_hi" }); }

                vk.dispatch(
                    &vk.p_hc_ops,
                    &[&self.act_buf],
                    &HcOpsPush {
                        mode: 5, hs: hs as u32, hc: hc as u32, lr: top_k as u32,
                        a_off: self.off_moe_acc, b_off: self.off_exp_down, c_off: self.off_exp_w, d_off: self.off_h_streams, alpha: sh_scale,
                    },
                    (hs as u32).div_ceil(64), 1, 1,
                )?;
                vk.barrier();
                if do_vk_prof { vk.prof_mark("dec_reduce"); }

                let can_fuse_next = (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
                if can_fuse_next {
                    self.record_layer_trunk(l + 1, pos)?;
                    trunk_already_run = true;
                } else if l + 1 < cfg.num_hidden_layers {
                    vk.barrier_transfer();
                    vk.cmd_copy(&self.act_buf, self.off_h_streams as usize * 4, &self.io_buf, 0, hc_hs * 4);
                    trunk_already_run = false;
                } else {
                    self.record_single_final_epilogue(compute_logits)?;
                    trunk_already_run = false;
                }
                if do_vk_prof { vk.prof_mark(if can_fuse_next { "dec_trunk_fused" } else { "dec_lm_or_copy" }); }
                vk.submit_async()?;
                self.expert_cache.retire_stale_prefetches(l);
                self.submit_next_layer_lookahead(&model, l);
                vk.wait_fence()?;
                if do_vk_prof
                    && let Some((_, phases)) = vk.prof_collect_ms()
                {
                    for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                }
                self.expert_cache.finish_dgpu_demotes();
                self.expert_cache.release_pf_staging();
                if self.profile { self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64; }
            } else {
                if n_misses > 0 || !pending_slots.is_empty() {
                    let t_miss = std::time::Instant::now();
                    if n_misses > 0 {
                        self.expert_cache
                            .execute_miss_jobs(&self.pool, &miss_jobs[..n_misses])?;
                    }
                    for info in pending_slots.drain(..) {
                        self.expert_cache.finish_pending_slot(
                            &model.weights,
                            l,
                            en,
                            info,
                            &mut pf_stg_copies,
                        )?;
                    }
                    if self.profile { self.prof_miss_us += t_miss.elapsed().as_micros() as u64; }
                }

                let t_gpu = std::time::Instant::now();
                let do_vk_prof = vk.is_profiling();
                vk.begin_batch()?;
                if do_vk_prof { vk.prof_begin(); }
                vk.cmd_copy(&self.io_buf, self.io_exp_w_f32 as usize * 4, &self.act_buf, self.off_exp_w as usize * 4, top_k * 4);
                if !stg_copies.is_empty() || !pf_stg_copies.is_empty() {
                    self.expert_cache
                        .record_dgpu_demote_copies(&stg_copies, &pf_stg_copies);
                    for c in &stg_copies {
                        vk.cmd_copy(&self.expert_cache.staging, c.src_off, &self.expert_cache.slabs[c.dst_slab], c.dst_off, c.len);
                    }
                    for c in &pf_stg_copies {
                        vk.cmd_copy(&self.expert_cache.prefetch_staging, c.src_off, &self.expert_cache.slabs[c.dst_slab], c.dst_off, c.len);
                    }
                }
                vk.barrier_transfer();
                if do_vk_prof { vk.prof_mark("dec_upload"); }

                self.record_experts_subset(l, true, all_mask, top_slice, &exp_locs[..top_k])?;
                vk.barrier();
                if do_vk_prof { vk.prof_mark(if l < 22 { "dec_w3_lo" } else { "dec_w3_hi" }); }

                vk.dispatch(
                    &vk.p_hc_ops,
                    &[&self.act_buf],
                    &HcOpsPush {
                        mode: 5, hs: hs as u32, hc: hc as u32, lr: top_k as u32,
                        a_off: self.off_moe_acc, b_off: self.off_exp_down, c_off: self.off_exp_w, d_off: self.off_h_streams, alpha: sh_scale,
                    },
                    (hs as u32).div_ceil(64), 1, 1,
                )?;
                vk.barrier();
                if do_vk_prof { vk.prof_mark("dec_reduce"); }

                let can_fuse_next = (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
                if can_fuse_next {
                    self.record_layer_trunk(l + 1, pos)?;
                    trunk_already_run = true;
                } else if l + 1 < cfg.num_hidden_layers {
                    vk.barrier_transfer();
                    vk.cmd_copy(&self.act_buf, self.off_h_streams as usize * 4, &self.io_buf, 0, hc_hs * 4);
                    trunk_already_run = false;
                } else {
                    self.record_single_final_epilogue(compute_logits)?;
                    trunk_already_run = false;
                }
                if do_vk_prof { vk.prof_mark(if can_fuse_next { "dec_trunk_fused" } else { "dec_lm_or_copy" }); }
                vk.submit_async()?;
                self.expert_cache.retire_stale_prefetches(l);
                self.submit_next_layer_lookahead(&model, l);
                vk.wait_fence()?;
                if do_vk_prof
                    && let Some((_, phases)) = vk.prof_collect_ms()
                {
                    for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                }
                self.expert_cache.finish_dgpu_demotes();
                self.expert_cache.release_pf_staging();
                if self.profile { self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64; }
            }
        }

        self.pos += 1;
        if vk.is_profiling() {
            self.vk_prof_dec_toks += 1;
        }
        if self.profile {
            self.prof_tokens += 1;
        }
        if !self.aux_layers.is_empty() {
            self.aux_verify_rows = 1;
            if self.aux_host_readback
                && let Some(aux_host) = self.aux_verify_host_buf.as_ref()
            {
                let total = self.aux_layers.len() * hs;
                self.aux_verify_host.resize(total, 0.0);
                // SAFETY: `aux_host` is host-visible and holds `total` f32s copied by GPU.
                unsafe {
                    ptr::copy_nonoverlapping(
                        aux_host.mapped as *const f32,
                        self.aux_verify_host.as_mut_ptr(),
                        total,
                    );
                }
            }
        }
        if compute_logits {
            unsafe {
                let src = (self.io_buf.mapped as *const f32).add(self.io_logits_f32 as usize);
                ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
            }
            self.logits_valid = true;
            if self.logits_hash_enabled {
                self.logits_hash = logits_hash_fold(self.logits_hash, &self.logits);
                self.logits_hash_steps += 1;
            }
        } else {
            self.logits_valid = false;
        }
        Ok(())
    }
}
