use super::*;

#[allow(clippy::too_many_arguments)]
fn dispatch_dense_proj_verify(
    vk: &VkContext,
    slab: &VkBuf,
    mat: &MatSlice,
    act_buf: &VkBuf,
    x_raw_off: u32,
    x_off: u32,
    rot_off: u32,
    y_off: u32,
    batch: u32,
    rot_barrier_after: bool,
) -> Result<(), String> {
    if mat.kind == MatKind::Fitq {
        vk.dispatch_fitq_mat(
            slab,
            mat,
            act_buf,
            act_buf,
            act_buf,
            x_raw_off,
            rot_off,
            y_off,
            batch,
            mat.rows,
        )?;
        if rot_barrier_after && mat.fitq.rot_in > 1 {
            vk.barrier();
        }
        Ok(())
    } else {
        vk.dispatch_mat_verify(
            slab,
            mat,
            None,
            act_buf,
            act_buf,
            x_off / 4,
            y_off,
            batch,
            mat.rows,
            1.0,
            0,
            0,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_dense_glu_verify(
    vk: &VkContext,
    slab: &VkBuf,
    gate: &MatSlice,
    up: &MatSlice,
    act_buf: &VkBuf,
    x_raw_off: u32,
    x_off: u32,
    rot_off: u32,
    y_off: u32,
    tmp_up_off: u32,
    batch: u32,
) -> Result<(), String> {
    if gate.kind == MatKind::Fitq || up.kind == MatKind::Fitq {
        let need_rot_bar = up.kind == MatKind::Fitq && up.fitq.rot_in > 1;
        dispatch_dense_proj_verify(
            vk, slab, gate, act_buf, x_raw_off, x_off, rot_off, y_off, batch, need_rot_bar,
        )?;
        dispatch_dense_proj_verify(
            vk, slab, up, act_buf, x_raw_off, x_off, rot_off, tmp_up_off, batch, false,
        )?;
        vk.barrier();
        let cnt = batch * gate.rows;
        vk.dispatch(
            &vk.p_act_mul,
            &[act_buf, act_buf, act_buf],
            &ActMulPush {
                count: cnt,
                a_off: y_off,
                b_off: tmp_up_off,
                d_off: y_off,
                mode: 0,
                alpha: 1.0,
                b_stride: 0,
            },
            cnt.div_ceil(64),
            1,
            1,
        )
    } else {
        vk.dispatch_mat_verify_glu(
            slab,
            gate,
            up,
            act_buf,
            act_buf,
            x_off / 4,
            y_off,
            tmp_up_off,
            batch,
            gate.rows,
            0,
        )
    }
}

impl Qwen35VulkanSession {
    pub(super) fn run_forward_batch(
        &mut self,
        tokens: &[u32],
        out_mode: Qwen35OutMode<'_>,
        set_pending_verify: bool,
    ) -> Result<(), String> {
        let b = tokens.len();
        if b == 0 || b > self.vmax {
            return Err(format!("Qwen35 forward batch expects 1..={} tokens", self.vmax));
        }
        let mut rows = [PrefillRow::Token(0); VMAX_DENSE];
        for (row, &tok) in rows.iter_mut().zip(tokens) {
            *row = PrefillRow::Token(tok);
        }
        let rope0 = self.next_rope_pos()?;
        self.run_forward_rows(&rows[..b], [rope0; 3], out_mode, set_pending_verify)
    }

    pub(super) fn run_forward_rows(
        &mut self,
        rows: &[PrefillRow<'_>],
        rope: RopePos,
        out_mode: Qwen35OutMode<'_>,
        set_pending_verify: bool,
    ) -> Result<(), String> {
        self.run_forward_rows_impl(rows, rope, out_mode, set_pending_verify, false)
    }

    pub(super) fn run_forward_rows_impl(
        &mut self,
        rows: &[PrefillRow<'_>],
        rope: RopePos,
        out_mode: Qwen35OutMode<'_>,
        set_pending_verify: bool,
        force_aux_host_readback: bool,
    ) -> Result<(), String> {
        let b = rows.len();
        debug_assert!((1..=self.vmax).contains(&b));
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        self.wait_prewarm_if_pending();
        let _prewarm_guard = self
            .bounded_moe
            .as_mut()
            .map(|bs| bs.expert_cache.enter_foreground());
        let is_uniform_rope = rope == [rope[0]; 3];
        debug_assert!(is_uniform_rope || b == 1);
        let (rope_pc_pos, rope_pc_mrope_off) = if is_uniform_rope {
            (rope[0], u32::MAX)
        } else {
            (0, self.off_rope)
        };
        let m = Arc::clone(&self.model);
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs = cfg.hidden_size;
        let hs_u = hs as u32;
        let qkv_dim = cfg.ssm_qkv_dim();
        let qkv_u = qkv_dim as u32;
        let inner = cfg.ssm_inner_size;
        let inner_u = inner as u32;
        let qk_u = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let q_u = q_dim as u32;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let kv_u = kv_dim as u32;
        let eps = cfg.rms_norm_eps;
        let b_u = b as u32;
        let compute_logits = !matches!(out_mode, Qwen35OutMode::NoLogits);

        if b > 1 && self.verify_snap_buf.is_none() && m.state_total_f32 > 0 {
            self.verify_snap_buf = Some(vk.alloc_buffer(m.state_total_f32 * 4, vk.is_uma)?);
        }
        if b > 1 && matches!(out_mode, Qwen35OutMode::FullLogitsBatch(_)) && self.verify_io_buf.is_none() {
            self.verify_io_buf = Some(vk.alloc_buffer(self.vmax * cfg.vocab_size * 4, true)?);
        }

        let prof = vk.is_profiling();
        let t_cpu0 = if prof { Some(std::time::Instant::now()) } else { None };
        for (t, row) in rows.iter().enumerate() {
            let dst = &mut self.verify_h_tmp[t * hs..(t + 1) * hs];
            match *row {
                PrefillRow::Token(tid) => m.weights.lookup_row_f32("token_embd.weight", tid as usize, dst)?,
                PrefillRow::Embed(embed) => dst.copy_from_slice(embed),
            }
        }
        let h_in_byte_off = self.io_h_batch_f32 as usize * 4;
        unsafe {
            ptr::copy_nonoverlapping(
                self.verify_h_tmp.as_ptr() as *const u8,
                self.io_buf.mapped.add(h_in_byte_off),
                b * hs * 4,
            );
            if !is_uniform_rope {
                let meta: [f32; 5] = [
                    (3 * cfg.mrope_sections[1]) as f32,
                    (3 * cfg.mrope_sections[2]) as f32,
                    rope[0] as f32,
                    rope[1] as f32,
                    rope[2] as f32,
                ];
                let dst = self.io_buf.mapped.add(self.io_rope_f32 as usize * 4);
                ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, dst, meta.len() * 4);
            }
        }
        let t_cpu1 = if prof { Some(std::time::Instant::now()) } else { None };

        vk.begin_batch()?;
        if prof { vk.prof_begin(); }
        vk.cmd_copy(&self.io_buf, h_in_byte_off, &self.act_buf, self.off_h as usize * 4, b * hs * 4);
        if !is_uniform_rope {
            vk.cmd_copy(
                &self.io_buf,
                self.io_rope_f32 as usize * 4,
                &self.act_buf,
                self.off_rope as usize * 4,
                5 * 4,
            );
        }
        vk.barrier_transfer();
        if prof { vk.prof_mark("upload"); }

        if !m.layers.is_empty() {
            let l0 = &m.layers[0];
            vk.dispatch(
                &vk.p_rmsnorm,
                &[&self.act_buf, &m.slabs[l0.attn_slab_idx], &self.act_buf],
                &RmsNormPush {
                    group_size: hs_u,
                    x_off: self.off_h,
                    w_off: l0.attn_norm_f32,
                    y_off: self.off_norm,
                    eps,
                    w_broadcast: 1,
                },
                b_u, 1, 1,
            )?;
            vk.barrier();
            if prof { vk.prof_mark("norm"); }
        }

        let save_snap_flag = u32::from(b > 1 && self.verify_snap_buf.is_some());

        let mut dn_idx = 0u32;
        let mut sc_idx = 0u32;
        let max_submit_macs = vk.max_submit_macs();
        let mut accum_macs = 0u64;
        let is_bounded_moe = m.moe_mode == Qwen35MoeMode::AegonBounded;
        let mut pending_lookahead_from_layer: Option<usize> = None;
        for (l_idx, layer) in m.layers.iter().enumerate() {
            let l_macs = qwen35_layer_macs(cfg, layer, b, pos0);
            if !is_bounded_moe && accum_macs > 0 && accum_macs.saturating_add(l_macs) > max_submit_macs {
                vk.split_submit()?;
                accum_macs = 0;
            }
            accum_macs = accum_macs.saturating_add(l_macs);
            let attn_slab = &m.slabs[layer.attn_slab_idx];
            let post_op_norm_slab = &m.slabs[layer.post_op_norm_slab_idx];
            let post_attn_norm_slab = &m.slabs[layer.post_attn_norm_slab_idx];
            let post_ffn_norm_slab = &m.slabs[layer.post_ffn_norm_slab_idx];

            match &layer.spec {
                VkLayerSpec::DeltaNet {
                    qkv, gate, ssm_out,
                    ssm_alpha_vec4, ssm_beta_vec4, ssm_conv1d_f32, ssm_a_f32, ssm_dt_bias_f32, ssm_norm_f32,
                    state_conv_f32, state_s_f32,
                } => {
                    let state_buf = self.state_buf.as_ref().expect("DeltaNet layer requires state_buf");
                    let snap_ref: &VkBuf = self.verify_snap_buf.as_ref().unwrap_or(state_buf);
                    let qkv_off = self.off_dn_replay + dn_idx * self.dn_replay_layer_stride;
                    let alpha_off = qkv_off + self.dn_replay_qkv_stride;
                    let beta_off = alpha_off + self.dn_replay_ab_stride;
                    dn_idx += 1;

                    let in_x = if qkv.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, qkv.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    dispatch_dense_proj_verify(
                        vk,
                        attn_slab,
                        qkv,
                        &self.act_buf,
                        self.off_norm,
                        in_x,
                        self.off_rot,
                        qkv_off,
                        b_u,
                        gate.kind == MatKind::Fitq && gate.fitq.rot_in > 1,
                    )?;
                    dispatch_dense_proj_verify(
                        vk,
                        attn_slab,
                        gate,
                        &self.act_buf,
                        self.off_norm,
                        in_x,
                        self.off_rot,
                        self.off_z,
                        b_u,
                        false,
                    )?;
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[attn_slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush { rows: n_vh, cols: hs_u, w_vec4_off: *ssm_alpha_vec4, x_vec4_off: self.off_norm / 4, y_f32_off: alpha_off },
                        n_vh, b_u, 1,
                    )?;
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[attn_slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush { rows: n_vh, cols: hs_u, w_vec4_off: *ssm_beta_vec4, x_vec4_off: self.off_norm / 4, y_f32_off: beta_off },
                        n_vh, b_u, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("dn_proj"); }

                    vk.dispatch(
                        &vk.p_conv_silu_verify,
                        &[&self.act_buf, attn_slab, state_buf, &self.act_buf, snap_ref],
                        &ConvSiluVerifyPush {
                            qkv_dim: qkv_u,
                            in_off: qkv_off,
                            w_off: *ssm_conv1d_f32,
                            hist_off: *state_conv_f32,
                            out_off: self.off_conv,
                            batch: b_u,
                            save_snap: save_snap_flag,
                        },
                        qkv_u.div_ceil(64), 1, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("conv"); }

                    let mut t_off = 0u32;
                    while t_off < b_u {
                        let chunk = (b_u - t_off).min(4);
                        let flags = if t_off == 0 { save_snap_flag } else { 0 };
                        vk.dispatch(
                            &vk.p_deltanet_verify,
                            &[&self.act_buf, attn_slab, state_buf, &self.act_buf, snap_ref],
                            &DeltaNetVerifyPush {
                                n_kh: cfg.ssm_num_k_heads as u32,
                                n_vh,
                                d_k: cfg.ssm_state_size as u32,
                                d_v: cfg.ssm_v_head_dim() as u32,
                                q_off: self.off_conv + t_off * qkv_u,
                                k_off: self.off_conv + qk_u + t_off * qkv_u,
                                v_off: self.off_conv + 2 * qk_u + t_off * qkv_u,
                                z_off: self.off_z + t_off * inner_u,
                                alpha_off: alpha_off + t_off * n_vh,
                                beta_off: beta_off + t_off * n_vh,
                                ssm_a_off: *ssm_a_f32,
                                dt_bias_off: *ssm_dt_bias_f32,
                                ssm_norm_off: *ssm_norm_f32,
                                state_s_off: *state_s_f32,
                                y_off: self.off_attn_out + t_off * inner_u,
                                use_sigmoid_gate: 0,
                                eps,
                                batch: chunk,
                                qkv_stride: qkv_u,
                                z_stride: inner_u,
                                ab_stride: n_vh,
                                flags,
                            },
                            n_vh, 1, 1,
                        )?;
                        vk.barrier();
                        t_off += chunk;
                    }
                    if prof { vk.prof_mark("deltanet"); }

                    let out_x = if ssm_out.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, b_u * ssm_out.cols, ssm_out.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_attn_out
                    };
                    dispatch_dense_proj_verify(
                        vk,
                        attn_slab,
                        ssm_out,
                        &self.act_buf,
                        self.off_attn_out,
                        out_x,
                        self.off_rot,
                        self.off_o,
                        b_u,
                        false,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("dn_out"); }
                }
                VkLayerSpec::FullAttn {
                    q, k, v, o, q_norm_f32, k_norm_f32,
                    head_gate_vec4, sliding_window, rotary_dim, rope_theta, kv_buf_idx,
                } => {
                    let kvb = &self.kv_bufs[*kv_buf_idx];
                    let gate_off = if cfg.gated_attention { self.off_z } else { u32::MAX };
                    let n_heads_u = cfg.num_attention_heads as u32;
                    let in_x = if q.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, q.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    dispatch_dense_proj_verify(
                        vk,
                        attn_slab,
                        q,
                        &self.act_buf,
                        self.off_norm,
                        in_x,
                        self.off_rot,
                        self.off_qkv,
                        b_u,
                        (k.kind == MatKind::Fitq && k.fitq.rot_in > 1)
                            || (v.kind == MatKind::Fitq && v.fitq.rot_in > 1),
                    )?;
                    dispatch_dense_proj_verify(
                        vk,
                        attn_slab,
                        k,
                        &self.act_buf,
                        self.off_norm,
                        in_x,
                        self.off_rot,
                        self.off_k,
                        b_u,
                        v.kind == MatKind::Fitq && v.fitq.rot_in > 1,
                    )?;
                    dispatch_dense_proj_verify(
                        vk,
                        attn_slab,
                        v,
                        &self.act_buf,
                        self.off_norm,
                        in_x,
                        self.off_rot,
                        self.off_v,
                        b_u,
                        false,
                    )?;
                    if *head_gate_vec4 != u32::MAX {
                        vk.dispatch(
                            &vk.p_f32_gemv,
                            &[attn_slab, &self.act_buf, &self.act_buf],
                            &F32GemvPush {
                                rows: n_heads_u,
                                cols: hs_u,
                                w_vec4_off: *head_gate_vec4,
                                x_vec4_off: self.off_norm / 4,
                                y_f32_off: self.off_z,
                            },
                            n_heads_u, b_u, 1,
                        )?;
                    }
                    vk.barrier();
                    if prof { vk.prof_mark("attn_qkv"); }

                    vk.dispatch(
                        &vk.p_qknorm_rope_q8,
                        &[&self.act_buf, attn_slab, &self.act_buf, kvb],
                        &QkNormRopeQ8Push {
                            n_heads: n_heads_u,
                            n_kv: cfg.num_key_value_heads as u32,
                            hd: cfg.head_dim as u32,
                            rope_angles: *rotary_dim / 2,
                            rope_pair_stride: *rotary_dim / 2,
                            rope_denom: *rotary_dim,
                            q_in_off: self.off_qkv,
                            k_in_off: self.off_k,
                            v_in_off: self.off_v,
                            q_out_off: self.off_conv,
                            gate_out_off: gate_off,
                            q_norm_off: *q_norm_f32,
                            k_norm_off: *k_norm_f32,
                            kv_k_q8_off: self.kv_k_q8,
                            kv_k_sc_off: self.kv_k_sc,
                            kv_v_q8_off: self.kv_v_q8,
                            kv_v_sc_off: self.kv_v_sc,
                            kv_slot: pos0 as u32,
                            kv_stride: kv_u,
                            pos: rope_pc_pos,
                            rope_theta: *rope_theta,
                            eps,
                            norm_v: 0,
                            mrope_off: rope_pc_mrope_off,
                        },
                        (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, b_u, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("rope"); }

                    vk.dispatch_attn_q8(
                        &self.act_buf,
                        kvb,
                        &self.act_buf,
                        &self.act_buf,
                        &AttnQ8Push {
                            n_heads: n_heads_u,
                            n_kv: cfg.num_key_value_heads as u32,
                            hd: cfg.head_dim as u32,
                            kv_stride: kv_u,
                            kv_cap: self.max_ctx as u32,
                            is_sliding: *sliding_window,
                            start_pos: 0,
                            seq_len: (pos0 + 1) as u32,
                            q_off: self.off_conv,
                            k_q8_off: self.kv_k_q8,
                            k_sc_off: self.kv_k_sc,
                            v_q8_off: self.kv_v_q8,
                            v_sc_off: self.kv_v_sc,
                            gate_off,
                            out_off: self.off_attn_out,
                            scale: cfg.attention_scale,
                        },
                        b_u,
                        None,
                    )?;
                    vk.barrier();
                    if *head_gate_vec4 != u32::MAX {
                        vk.dispatch(
                            &vk.p_head_gate,
                            &[&self.act_buf, &self.act_buf],
                            &HeadGatePush {
                                n_heads: n_heads_u,
                                hd: cfg.head_dim as u32,
                                gate_off: self.off_z,
                                out_off: self.off_attn_out,
                            },
                            n_heads_u, b_u, 1,
                        )?;
                        vk.barrier();
                    }
                    if prof { vk.prof_mark("attn"); }

                    let o_x = if o.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, b_u * o.cols, o.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_attn_out
                    };
                    dispatch_dense_proj_verify(
                        vk,
                        attn_slab,
                        o,
                        &self.act_buf,
                        self.off_attn_out,
                        o_x,
                        self.off_rot,
                        self.off_o,
                        b_u,
                        false,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("attn_o"); }
                }
                VkLayerSpec::ShortConv { in_proj, out_proj, conv_w_f32, kernel, state_conv_f32 } => {
                    let state_buf = self.state_buf.as_ref().expect("ShortConv layer requires state_buf");
                    let snap_ref: &VkBuf = self.verify_snap_buf.as_ref().unwrap_or(state_buf);
                    let u_save_off = if b > 1 {
                        self.off_sc_replay + sc_idx * self.sc_replay_layer_stride
                    } else {
                        u32::MAX
                    };
                    sc_idx += 1;

                    let in_x = if in_proj.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, in_proj.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    dispatch_dense_proj_verify(
                        vk,
                        attn_slab,
                        in_proj,
                        &self.act_buf,
                        self.off_norm,
                        in_x,
                        self.off_rot,
                        self.off_qkv,
                        b_u,
                        false,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("sc_in"); }

                    vk.dispatch(
                        &vk.p_shortconv,
                        &[&self.act_buf, attn_slab, state_buf, &self.act_buf, snap_ref],
                        &ShortConvPush {
                            hs: hs_u,
                            kernel: *kernel,
                            in_off: self.off_qkv,
                            w_off: *conv_w_f32,
                            hist_off: *state_conv_f32,
                            out_off: self.off_attn_out,
                            u_save_off,
                            batch: b_u,
                            flags: save_snap_flag,
                        },
                        hs_u.div_ceil(64), 1, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("sc_conv"); }

                    let out_x = if out_proj.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_attn_out, self.off_rot, b_u * out_proj.cols, out_proj.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_attn_out
                    };
                    dispatch_dense_proj_verify(
                        vk,
                        attn_slab,
                        out_proj,
                        &self.act_buf,
                        self.off_attn_out,
                        out_x,
                        self.off_rot,
                        self.off_o,
                        b_u,
                        false,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("sc_out"); }
                }
            }

            vk.dispatch(
                &vk.p_rmsnorm_fuse,
                &[&self.act_buf, post_op_norm_slab, post_attn_norm_slab],
                &RmsNormFusePush {
                    group_size: hs_u,
                    x_off: self.off_o,
                    h_off: self.off_h,
                    y_off: self.off_norm,
                    w1_off: layer.post_op_norm_f32,
                    w2_off: layer.post_attn_norm_f32,
                    eps,
                    x_scale: 1.0,
                    h_scale: 1.0,
                },
                b_u, 1, 1,
            )?;
            vk.barrier();
            if prof { vk.prof_mark("norm"); }

            match &layer.ffn {
                VkFfnSpec::Dense { gu_slab_idx, down_slab_idx, gate, up, down } => {
                    let ffn_gu_slab = &m.slabs[*gu_slab_idx];
                    let ffn_down_slab = &m.slabs[*down_slab_idx];
                    let mlp_x = if gate.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, gate.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    dispatch_dense_glu_verify(
                        vk,
                        ffn_gu_slab,
                        gate,
                        up,
                        &self.act_buf,
                        self.off_norm,
                        mlp_x,
                        self.off_rot,
                        self.off_mlp_act,
                        self.off_mlp_up,
                        b_u,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("ffn_gu"); }

                    let down_x = if down.had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mlp_act, self.off_rot, b_u * down.cols, down.had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_mlp_act
                    };
                    dispatch_dense_proj_verify(
                        vk,
                        ffn_down_slab,
                        down,
                        &self.act_buf,
                        self.off_mlp_act,
                        down_x,
                        self.off_rot,
                        self.off_o,
                        b_u,
                        false,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("ffn_down"); }
                }
                VkFfnSpec::Moe {
                    router_slab_idx,
                    router_vec4,
                    bias_f32,
                    gu_kind,
                    down_kind,
                    gu_had_log2,
                    down_had_log2,
                    expert_stride_words,
                    g_qs_rel,
                    g_hi1_rel,
                    g_sc_rel,
                    u_qs_rel,
                    u_hi1_rel,
                    u_sc_rel,
                    d_qs_rel,
                    d_hi1_rel,
                    d_sc_rel,
                    expert_slabs,
                    shared,
                } => {
                    let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                    let moe_meta = self.moe_meta_buf.as_ref().expect("MoE layer requires moe_meta_buf");
                    let router_slab = &m.slabs[*router_slab_idx];
                    let num_exp_u = moe_cfg.num_experts as u32;
                    let top_k_u = moe_cfg.top_k as u32;
                    let exp_inter_u = moe_cfg.expert_intermediate as u32;

                    if let Some(sh) = shared {
                        let sh_in = if sh.gate.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, sh.gate.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_norm
                        };
                        dispatch_dense_glu_verify(
                            vk,
                            &m.slabs[sh.gu_slab_idx],
                            &sh.gate,
                            &sh.up,
                            &self.act_buf,
                            self.off_norm,
                            sh_in,
                            self.off_rot,
                            self.off_mlp_act,
                            self.off_mlp_up,
                            b_u,
                        )?;
                    }
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[router_slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush {
                            rows: num_exp_u,
                            cols: hs_u,
                            w_vec4_off: *router_vec4,
                            x_vec4_off: self.off_norm / 4,
                            y_f32_off: self.off_router_logits,
                        },
                        num_exp_u, b_u, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("moe_route"); }

                    vk.dispatch(
                        &vk.p_moe_topk,
                        &[&self.act_buf, router_slab, moe_meta, moe_meta],
                        &MoeTopkPush {
                            num_experts: num_exp_u,
                            top_k: top_k_u,
                            logits_off: self.off_router_logits,
                            bias_off: *bias_f32,
                            ids_off: self.moe_ids_u32,
                            weights_off: self.moe_w_f32,
                            routed_scaling: moe_cfg.routed_scaling,
                            norm_eps: moe_cfg.norm_eps,
                        },
                        b_u, 1, 1,
                    )?;
                    if let Some(sh) = shared {
                        let sh_down_x = if sh.down.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mlp_act, self.off_rot, b_u * sh.down.cols, sh.down.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_mlp_act
                        };
                        dispatch_dense_proj_verify(
                            vk,
                            &m.slabs[sh.down_slab_idx],
                            &sh.down,
                            &self.act_buf,
                            self.off_mlp_act,
                            sh_down_x,
                            self.off_rot,
                            self.off_o,
                            b_u,
                            false,
                        )?;
                    }
                    vk.barrier();

                    let routed_in = if *gu_had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, *gu_had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };
                    let glu_pipe = match gu_kind {
                        MatKind::Q4G32 => &vk.p_moe_q4_glu[0],
                        MatKind::Q3G32 => &vk.p_moe_q3_glu[0],
                        MatKind::Q2G32 => &vk.p_moe_q2g32_glu[0],
                        other => return Err(format!("unsupported MoE gate/up expert kind {other:?}")),
                    };
                    let glu_gx = exp_inter_u.div_ceil(4);
                    for es in expert_slabs {
                        vk.dispatch(
                            glu_pipe,
                            &[&m.moe_slabs[es.moe_slab_idx], &self.act_buf, &self.act_buf, moe_meta],
                            &MoeGluPush {
                                rows: exp_inter_u,
                                cols: hs_u,
                                e_start: es.e_start,
                                e_end: es.e_end,
                                expert_stride_words: *expert_stride_words,
                                g_qs_rel: *g_qs_rel,
                                g_hi1_rel: *g_hi1_rel,
                                g_sc_rel: *g_sc_rel,
                                u_qs_rel: *u_qs_rel,
                                u_hi1_rel: *u_hi1_rel,
                                u_sc_rel: *u_sc_rel,
                                x_vec4_off: routed_in / 4,
                                y_f32_off: self.off_moe_mid,
                                route_ids_off: self.moe_ids_u32,
                                counts_off: 0,
                                slots_off: 0,
                                batch: b_u,
                                top_k: top_k_u,
                            },
                            glu_gx, top_k_u, b_u,
                        )?;
                    }
                    vk.barrier();
                    if prof { vk.prof_mark("moe_glu"); }

                    let routed_mid = if *down_had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_moe_mid, self.off_moe_mid_rot, b_u * top_k_u * exp_inter_u, *down_had_log2)?;
                        vk.barrier();
                        self.off_moe_mid_rot
                    } else {
                        self.off_moe_mid
                    };
                    let down_pipe = match down_kind {
                        MatKind::Q4G32 => &vk.p_moe_q4_down[0],
                        MatKind::Q3G32 => &vk.p_moe_q3_down[0],
                        MatKind::Q2G32 => &vk.p_moe_q2g32_down[0],
                        other => return Err(format!("unsupported MoE down expert kind {other:?}")),
                    };
                    let down_gx = hs_u.div_ceil(4);
                    for es in expert_slabs {
                        vk.dispatch(
                            down_pipe,
                            &[&m.moe_slabs[es.moe_slab_idx], &self.act_buf, &self.act_buf, moe_meta, moe_meta],
                            &MoeDownPush {
                                rows: hs_u,
                                cols: exp_inter_u,
                                e_start: es.e_start,
                                e_end: es.e_end,
                                expert_stride_words: *expert_stride_words,
                                d_qs_rel: *d_qs_rel,
                                d_hi1_rel: *d_hi1_rel,
                                d_sc_rel: *d_sc_rel,
                                x_vec4_off: routed_mid / 4,
                                y_f32_off: self.off_moe_out,
                                route_ids_off: self.moe_ids_u32,
                                route_w_off: self.moe_w_f32,
                                counts_off: 0,
                                slots_off: 0,
                                batch: b_u,
                                top_k: top_k_u,
                            },
                            down_gx, top_k_u, b_u,
                        )?;
                    }
                    vk.barrier();
                    if prof { vk.prof_mark("moe_down"); }

                    vk.dispatch(
                        &vk.p_moe_reduce,
                        &[&self.act_buf, &self.act_buf],
                        &MoeReducePush {
                            hs: hs_u,
                            top_k: top_k_u,
                            moe_out_off: self.off_moe_out,
                            shared_off: if shared.is_some() { self.off_o } else { u32::MAX },
                            dst_off: self.off_o,
                            batch: b_u,
                        },
                        hs_u.div_ceil(64), b_u, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("moe_red"); }
                }
                VkFfnSpec::AegonMoeResident {
                    router_slab_idx,
                    router_vec4,
                    bias_f32,
                    res: res_layer,
                    shared,
                } => {
                    let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                    let moe_meta = self.moe_meta_buf.as_ref().expect("MoE layer requires moe_meta_buf");
                    let pipes = m.moe_slot_pipes.as_ref().expect("AegonMoeResident requires moe_slot_pipes");
                    let lut_buf = m.moe_lut_buf.as_ref().expect("AegonMoeResident requires moe_lut_buf");
                    let router_slab = &m.slabs[*router_slab_idx];
                    let num_exp_u = moe_cfg.num_experts as u32;
                    let top_k_u = moe_cfg.top_k as u32;
                    let exp_inter_u = moe_cfg.expert_intermediate as u32;

                    if let Some(sh) = shared {
                        let sh_in = if sh.gate.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, sh.gate.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_norm
                        };
                        dispatch_dense_glu_verify(
                            vk,
                            &m.slabs[sh.gu_slab_idx],
                            &sh.gate,
                            &sh.up,
                            &self.act_buf,
                            self.off_norm,
                            sh_in,
                            self.off_rot,
                            self.off_mlp_act,
                            self.off_mlp_up,
                            b_u,
                        )?;
                    }
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[router_slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush {
                            rows: num_exp_u,
                            cols: hs_u,
                            w_vec4_off: *router_vec4,
                            x_vec4_off: self.off_norm / 4,
                            y_f32_off: self.off_router_logits,
                        },
                        num_exp_u, b_u, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("moe_route"); }

                    vk.dispatch(
                        &vk.p_moe_topk,
                        &[&self.act_buf, router_slab, moe_meta, moe_meta],
                        &MoeTopkPush {
                            num_experts: num_exp_u,
                            top_k: top_k_u,
                            logits_off: self.off_router_logits,
                            bias_off: *bias_f32,
                            ids_off: self.moe_ids_u32,
                            weights_off: self.moe_w_f32,
                            routed_scaling: moe_cfg.routed_scaling,
                            norm_eps: moe_cfg.norm_eps,
                        },
                        b_u, 1, 1,
                    )?;
                    if let Some(sh) = shared {
                        let sh_down_x = if sh.down.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mlp_act, self.off_rot, b_u * sh.down.cols, sh.down.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_mlp_act
                        };
                        dispatch_dense_proj_verify(
                            vk,
                            &m.slabs[sh.down_slab_idx],
                            &sh.down,
                            &self.act_buf,
                            self.off_mlp_act,
                            sh_down_x,
                            self.off_rot,
                            self.off_o,
                            b_u,
                            false,
                        )?;
                    }
                    vk.barrier();

                    dispatch_aegon_resident_decode(
                        vk,
                        pipes,
                        &m.moe_expert_layouts,
                        &m.moe_slabs,
                        lut_buf,
                        &self.act_buf,
                        moe_meta,
                        res_layer,
                        hs_u,
                        exp_inter_u,
                        top_k_u,
                        b_u,
                        self.off_norm,
                        self.off_rot,
                        self.off_moe_mid,
                        self.off_moe_mid_rot,
                        self.off_moe_out,
                        self.moe_ids_u32,
                        self.moe_w_f32,
                        shared.is_some(),
                        self.off_o,
                        prof,
                    )?;
                }
                VkFfnSpec::FitqMoeResident {
                    router_slab_idx,
                    router_vec4,
                    bias_f32,
                    res: res_layer,
                    shared,
                } => {
                    let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                    let moe_meta = self.moe_meta_buf.as_ref().expect("MoE layer requires moe_meta_buf");
                    let ids_io = self.fitq_ids_io.as_ref().expect("FitqMoeResident requires fitq_ids_io");
                    let router_slab = &m.slabs[*router_slab_idx];
                    let num_exp_u = moe_cfg.num_experts as u32;
                    let top_k = moe_cfg.top_k;
                    let top_k_u = top_k as u32;
                    let exp_inter_u = moe_cfg.expert_intermediate as u32;

                    if let Some(sh) = shared {
                        let sh_in = if sh.gate.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, sh.gate.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_norm
                        };
                        dispatch_dense_glu_verify(
                            vk,
                            &m.slabs[sh.gu_slab_idx],
                            &sh.gate,
                            &sh.up,
                            &self.act_buf,
                            self.off_norm,
                            sh_in,
                            self.off_rot,
                            self.off_mlp_act,
                            self.off_mlp_up,
                            b_u,
                        )?;
                    }
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[router_slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush {
                            rows: num_exp_u,
                            cols: hs_u,
                            w_vec4_off: *router_vec4,
                            x_vec4_off: self.off_norm / 4,
                            y_f32_off: self.off_router_logits,
                        },
                        num_exp_u, b_u, 1,
                    )?;
                    vk.barrier();
                    if prof { vk.prof_mark("moe_route"); }

                    vk.dispatch(
                        &vk.p_moe_topk,
                        &[&self.act_buf, router_slab, moe_meta, moe_meta],
                        &MoeTopkPush {
                            num_experts: num_exp_u,
                            top_k: top_k_u,
                            logits_off: self.off_router_logits,
                            bias_off: *bias_f32,
                            ids_off: self.moe_ids_u32,
                            weights_off: self.moe_w_f32,
                            routed_scaling: moe_cfg.routed_scaling,
                            norm_eps: moe_cfg.norm_eps,
                        },
                        b_u, 1, 1,
                    )?;
                    if let Some(sh) = shared {
                        let sh_down_x = if sh.down.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mlp_act, self.off_rot, b_u * sh.down.cols, sh.down.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_mlp_act
                        };
                        dispatch_dense_proj_verify(
                            vk,
                            &m.slabs[sh.down_slab_idx],
                            &sh.down,
                            &self.act_buf,
                            self.off_mlp_act,
                            sh_down_x,
                            self.off_rot,
                            self.off_o,
                            b_u,
                            false,
                        )?;
                    }
                    vk.barrier_transfer();
                    let n_ids = b * top_k;
                    vk.cmd_copy(moe_meta, self.moe_ids_u32 as usize * 4, ids_io, 0, n_ids * 4);
                    vk.submit_and_wait()?;
                    let mut route_ids = vec![0u32; n_ids];
                    // SAFETY: submit_and_wait completed GPU write to host-visible ids_io of n_ids u32s.
                    unsafe {
                        ptr::copy_nonoverlapping(ids_io.mapped as *const u32, route_ids.as_mut_ptr(), n_ids);
                    }
                    let mut entries = Vec::with_capacity(n_ids);
                    for (slot_idx, &eid_u32) in route_ids.iter().enumerate() {
                        let ent = &res_layer.experts[eid_u32 as usize];
                        entries.push((slot_idx as u32, ent.moe_slab_idx, ent.byte_off, ent.header));
                    }
                    vk.begin_batch()?;
                    dispatch_fitq_decode_entries(
                        vk,
                        &m.moe_slabs,
                        &self.act_buf,
                        &entries,
                        res_layer.shared_gu_in,
                        hs_u,
                        exp_inter_u,
                        top_k_u,
                        b_u,
                        self.off_norm,
                        self.off_rot,
                        self.off_fitq_in_rot,
                        self.off_fitq_gu,
                        self.off_moe_mid,
                        self.off_moe_out,
                        self.fitq_chunk_cap,
                    )?;
                    dispatch_fitq_weighted_reduce(
                        vk,
                        &self.act_buf,
                        moe_meta,
                        hs_u,
                        top_k_u,
                        b_u,
                        self.moe_w_f32,
                        self.off_fitq_w,
                        self.off_moe_out,
                        shared.is_some(),
                        self.off_o,
                    )?;
                    accum_macs = 0;
                    if prof { vk.prof_mark("moe_fitq"); }
                }
                VkFfnSpec::AegonMoeBounded {
                    router_slab_idx,
                    router_vec4,
                    bias_f32,
                    had_log2: _,
                    shared,
                } | VkFfnSpec::FitqMoeBounded {
                    router_slab_idx,
                    router_vec4,
                    bias_f32,
                    shared_gu_in: _,
                    shared,
                } => {
                    let (had_log2, fitq_shared_gu_in) = match &layer.ffn {
                        VkFfnSpec::AegonMoeBounded { had_log2, .. } => (*had_log2, false),
                        VkFfnSpec::FitqMoeBounded { shared_gu_in, .. } => (0u32, *shared_gu_in),
                        _ => unreachable!(),
                    };
                    let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                    let moe_meta = self.moe_meta_buf.as_ref().expect("MoE layer requires moe_meta_buf");
                    let pipes = m.moe_slot_pipes.as_ref();
                    let bdata = m.bounded_moe.as_ref().expect("AegonMoeBounded requires bounded_moe");
                    let bs = self.bounded_moe.as_mut().expect("AegonMoeBounded session state");
                    let router_slab = &m.slabs[*router_slab_idx];
                    let num_exp_u = moe_cfg.num_experts as u32;
                    let top_k = moe_cfg.top_k;
                    let top_k_u = top_k as u32;
                    let exp_inter_u = moe_cfg.expert_intermediate as u32;
                    let en = &bdata.expert_names[l_idx];
                    let is_fitq = en.is_fitq();
                    let t_rec0 = if bs.profile { Some(std::time::Instant::now()) } else { None };

                    if let Some(sh) = shared {
                        let sh_in = if sh.gate.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, sh.gate.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_norm
                        };
                        dispatch_dense_glu_verify(
                            vk,
                            &m.slabs[sh.gu_slab_idx],
                            &sh.gate,
                            &sh.up,
                            &self.act_buf,
                            self.off_norm,
                            sh_in,
                            self.off_rot,
                            self.off_mlp_act,
                            self.off_mlp_up,
                            b_u,
                        )?;
                    }
                    vk.dispatch(
                        &vk.p_f32_gemv,
                        &[router_slab, &self.act_buf, &self.act_buf],
                        &F32GemvPush {
                            rows: num_exp_u,
                            cols: hs_u,
                            w_vec4_off: *router_vec4,
                            x_vec4_off: self.off_norm / 4,
                            y_f32_off: self.off_router_logits,
                        },
                        num_exp_u, b_u, 1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_moe_topk,
                        &[&self.act_buf, router_slab, moe_meta, moe_meta],
                        &MoeTopkPush {
                            num_experts: num_exp_u,
                            top_k: top_k_u,
                            logits_off: self.off_router_logits,
                            bias_off: *bias_f32,
                            ids_off: self.moe_ids_u32,
                            weights_off: self.moe_w_f32,
                            routed_scaling: moe_cfg.routed_scaling,
                            norm_eps: moe_cfg.norm_eps,
                        },
                        b_u, 1, 1,
                    )?;
                    if let Some(sh) = shared {
                        let sh_down_x = if sh.down.had_log2 > 0 {
                            vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_mlp_act, self.off_rot, b_u * sh.down.cols, sh.down.had_log2)?;
                            vk.barrier();
                            self.off_rot
                        } else {
                            self.off_mlp_act
                        };
                        dispatch_dense_proj_verify(
                            vk,
                            &m.slabs[sh.down_slab_idx],
                            &sh.down,
                            &self.act_buf,
                            self.off_mlp_act,
                            sh_down_x,
                            self.off_rot,
                            self.off_o,
                            b_u,
                            false,
                        )?;
                    }
                    vk.barrier();

                    let routed_in = if !is_fitq && had_log2 > 0 {
                        vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, had_log2)?;
                        vk.barrier();
                        self.off_rot
                    } else {
                        self.off_norm
                    };

                    vk.barrier_transfer();
                    vk.cmd_copy(
                        moe_meta,
                        self.moe_ids_u32 as usize * 4,
                        &bs.decode_io,
                        bs.io_ids_u32 as usize * 4,
                        b * top_k * 4,
                    );
                    let next_has_experts = b == 1
                        && bs.lookahead
                        && (l_idx + 1) < bdata.expert_names.len()
                        && bdata.expert_names[l_idx + 1].has_experts;
                    if next_has_experts {
                        vk.cmd_copy(
                            &self.act_buf,
                            self.off_h as usize * 4,
                            &bs.decode_io,
                            bs.io_pred_h_f32 as usize * 4,
                            hs * 4,
                        );
                    }
                    if let Some(t) = t_rec0 {
                        bs.prof_rec_ns += t.elapsed().as_nanos() as u64;
                    }

                    let t_w = if bs.profile { Some(std::time::Instant::now()) } else { None };
                    if let Some(prev_l) = pending_lookahead_from_layer.take() {
                        vk.submit_async()?;
                        bs.expert_cache.retire_stale_prefetches(prev_l);
                        bs.submit_next_layer_lookahead(
                            &m.weights,
                            bdata,
                            prev_l,
                            eps,
                            moe_cfg.num_experts,
                            top_k,
                        );
                        vk.wait_fence()?;
                    } else {
                        vk.submit_and_wait()?;
                    }
                    if let Some(t) = t_w {
                        bs.prof_wait_ns += t.elapsed().as_nanos() as u64;
                    }
                    bs.expert_cache.finish_dgpu_demotes();
                    bs.expert_cache.release_pf_staging();

                    let t_r = if bs.profile { Some(std::time::Instant::now()) } else { None };
                    let n_ids = b * top_k;
                    unsafe {
                        let src = (bs.decode_io.mapped as *const u32).add(bs.io_ids_u32 as usize);
                        ptr::copy_nonoverlapping(src, bs.route_ids_host.as_mut_ptr(), n_ids);
                        if next_has_experts {
                            let psrc = (bs.decode_io.mapped as *const f32).add(bs.io_pred_h_f32 as usize);
                            ptr::copy_nonoverlapping(psrc, bs.pred_hidden.as_mut_ptr(), hs);
                        }
                    }
                    if let Some(t) = t_r {
                        bs.prof_read_ids_ns += t.elapsed().as_nanos() as u64;
                    }
                    if next_has_experts {
                        pending_lookahead_from_layer = Some(l_idx);
                    }

                    let can_single_fit = if b == 1
                        && (vk.is_uma || top_k <= bs.expert_cache.miss_chunk_cap)
                    {
                        if let Some(caps) = bs.expert_cache.cache.multi_class_capacities() {
                            let mut counts = [0usize; aegon_core::moe_cache::MAX_MULTI_POOL_CLASSES];
                            for &eid in &bs.route_ids_host[..top_k] {
                                let cls = bs.expert_cache.cache.class_of(l_idx, eid);
                                if cls < caps.len() {
                                    counts[cls] += 1;
                                }
                            }
                            counts[..caps.len()].iter().zip(caps.iter()).all(|(&n, &c)| n <= c)
                        } else {
                            top_k <= bs.expert_cache.cache.capacity()
                        }
                    } else {
                        false
                    };

                    if can_single_fit {
                        let t_p = if bs.profile { Some(std::time::Instant::now()) } else { None };
                        let hit_mask = bs.expert_cache.plan_resolve(
                            &m.weights,
                            l_idx,
                            en,
                            &bs.route_ids_host[..top_k],
                            &mut bs.exp_locs[..top_k],
                            &mut bs.stg_copies,
                            &mut bs.pending_slots,
                            &mut bs.miss_jobs,
                        )?;
                        if let Some(t) = t_p {
                            bs.prof_plan_ns += t.elapsed().as_nanos() as u64;
                        }
                        bs.pf_stg_copies.clear();

                        let do_overlap = bs.overlap_decode
                            && hit_mask != 0
                            && (!bs.miss_jobs.is_empty() || !bs.pending_slots.is_empty());

                        if do_overlap {
                            let t_rec_a = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            vk.begin_batch()?;
                            if is_fitq {
                                let mut raw_hits = Vec::with_capacity(top_k);
                                for k in 0..top_k {
                                    if ((hit_mask >> k) & 1) != 0 {
                                        let eid = bs.route_ids_host[k] as usize;
                                        let (sl, off) = bs.exp_locs[k];
                                        let hdr = m.weights.fitq_expert_header(l_idx, eid)?;
                                        raw_hits.push((k as u32, sl, off, hdr));
                                    }
                                }
                                dispatch_fitq_decode_entries(
                                    vk,
                                    &bs.expert_cache.slabs,
                                    &self.act_buf,
                                    &raw_hits,
                                    fitq_shared_gu_in,
                                    hs_u,
                                    exp_inter_u,
                                    top_k_u,
                                    b_u,
                                    self.off_norm,
                                    self.off_rot,
                                    self.off_fitq_in_rot,
                                    self.off_fitq_gu,
                                    self.off_moe_mid,
                                    self.off_moe_out,
                                    self.fitq_chunk_cap,
                                )?;
                            } else {
                                let pipes = pipes.expect("AegonMoeBounded requires moe_slot_pipes");
                                let mut raw_hits: Vec<(u32, usize, usize, ExpertDType)> = Vec::with_capacity(top_k);
                                for k in 0..top_k {
                                    if ((hit_mask >> k) & 1) != 0 {
                                        let eid = bs.route_ids_host[k] as usize;
                                        let (sl, off) = bs.exp_locs[k];
                                        raw_hits.push((k as u32, sl, off, en.dtype_of(eid)));
                                    }
                                }
                                let hit_buckets = pack_decode_buckets(&raw_hits, &mut bs.entries_host);
                                let ent_bytes = bs.entries_host.len() * 4;
                                unsafe {
                                    ptr::copy_nonoverlapping(
                                        bs.entries_host.as_ptr() as *const u8,
                                        bs.decode_io.mapped.add(bs.io_entries_u32 as usize * 4),
                                        ent_bytes,
                                    );
                                }
                                let (ent_buf, ent_base_u32) = if vk.is_uma {
                                    (&bs.decode_io, bs.io_entries_u32)
                                } else {
                                    vk.cmd_copy(
                                        &bs.decode_io,
                                        bs.io_entries_u32 as usize * 4,
                                        &bs.decode_dev_entries,
                                        0,
                                        ent_bytes,
                                    );
                                    vk.barrier_transfer();
                                    (&bs.decode_dev_entries, 0u32)
                                };
                                record_bounded_decode_buckets(
                                    vk,
                                    pipes,
                                    &m.moe_expert_layouts,
                                    &bs.expert_cache.slabs,
                                    &self.act_buf,
                                    moe_meta,
                                    ent_buf,
                                    ent_base_u32,
                                    &hit_buckets,
                                    had_log2,
                                    hs_u,
                                    exp_inter_u,
                                    top_k_u,
                                    b_u,
                                    routed_in,
                                    self.off_moe_mid,
                                    self.off_moe_mid_rot,
                                    self.off_moe_out,
                                    self.moe_w_f32,
                                )?;
                            }
                            if let Some(t) = t_rec_a {
                                bs.prof_rec_ns += t.elapsed().as_nanos() as u64;
                            }
                            vk.submit_async()?;

                            let t_io = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            for info in bs.pending_slots.drain(..) {
                                bs.expert_cache.finish_pending_slot(
                                    &m.weights,
                                    l_idx,
                                    en,
                                    info,
                                    &mut bs.pf_stg_copies,
                                )?;
                            }
                            if !bs.miss_jobs.is_empty() {
                                bs.expert_cache.execute_miss_jobs(&bs.pool, &bs.miss_jobs)?;
                            }
                            if let Some(t) = t_io {
                                bs.prof_miss_io_ns += t.elapsed().as_nanos() as u64;
                            }
                            let t_wa = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            vk.wait_fence()?;
                            if let Some(t) = t_wa {
                                bs.prof_wait_ns += t.elapsed().as_nanos() as u64;
                            }

                            let t_rec_b = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            vk.begin_batch()?;
                            if !vk.is_uma && (!bs.stg_copies.is_empty() || !bs.pf_stg_copies.is_empty()) {
                                bs.expert_cache
                                    .record_dgpu_demote_copies(&bs.stg_copies, &bs.pf_stg_copies);
                                for c in &bs.stg_copies {
                                    vk.cmd_copy(
                                        &bs.expert_cache.staging,
                                        c.src_off,
                                        &bs.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                for c in &bs.pf_stg_copies {
                                    vk.cmd_copy(
                                        &bs.expert_cache.prefetch_staging,
                                        c.src_off,
                                        &bs.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                vk.barrier_transfer();
                            }
                            if is_fitq {
                                let mut raw_misses = Vec::with_capacity(top_k);
                                for k in 0..top_k {
                                    if ((hit_mask >> k) & 1) == 0 {
                                        let eid = bs.route_ids_host[k] as usize;
                                        let (sl, off) = bs.exp_locs[k];
                                        let hdr = m.weights.fitq_expert_header(l_idx, eid)?;
                                        raw_misses.push((k as u32, sl, off, hdr));
                                    }
                                }
                                dispatch_fitq_decode_entries(
                                    vk,
                                    &bs.expert_cache.slabs,
                                    &self.act_buf,
                                    &raw_misses,
                                    fitq_shared_gu_in,
                                    hs_u,
                                    exp_inter_u,
                                    top_k_u,
                                    b_u,
                                    self.off_norm,
                                    self.off_rot,
                                    self.off_fitq_in_rot,
                                    self.off_fitq_gu,
                                    self.off_moe_mid,
                                    self.off_moe_out,
                                    self.fitq_chunk_cap,
                                )?;
                            } else {
                                let pipes = pipes.expect("AegonMoeBounded requires moe_slot_pipes");
                                let mut raw_misses: Vec<(u32, usize, usize, ExpertDType)> = Vec::with_capacity(top_k);
                                for k in 0..top_k {
                                    if ((hit_mask >> k) & 1) == 0 {
                                        let eid = bs.route_ids_host[k] as usize;
                                        let (sl, off) = bs.exp_locs[k];
                                        raw_misses.push((k as u32, sl, off, en.dtype_of(eid)));
                                    }
                                }
                                let miss_buckets = pack_decode_buckets(&raw_misses, &mut bs.entries_host);
                                let ent_bytes = bs.entries_host.len() * 4;
                                unsafe {
                                    ptr::copy_nonoverlapping(
                                        bs.entries_host.as_ptr() as *const u8,
                                        bs.decode_io.mapped.add(bs.io_entries_u32 as usize * 4),
                                        ent_bytes,
                                    );
                                }
                                let (ent_buf, ent_base_u32) = if vk.is_uma {
                                    (&bs.decode_io, bs.io_entries_u32)
                                } else {
                                    vk.cmd_copy(
                                        &bs.decode_io,
                                        bs.io_entries_u32 as usize * 4,
                                        &bs.decode_dev_entries,
                                        0,
                                        ent_bytes,
                                    );
                                    vk.barrier_transfer();
                                    (&bs.decode_dev_entries, 0u32)
                                };
                                record_bounded_decode_buckets(
                                    vk,
                                    pipes,
                                    &m.moe_expert_layouts,
                                    &bs.expert_cache.slabs,
                                    &self.act_buf,
                                    moe_meta,
                                    ent_buf,
                                    ent_base_u32,
                                    &miss_buckets,
                                    had_log2,
                                    hs_u,
                                    exp_inter_u,
                                    top_k_u,
                                    b_u,
                                    routed_in,
                                    self.off_moe_mid,
                                    self.off_moe_mid_rot,
                                    self.off_moe_out,
                                    self.moe_w_f32,
                                )?;
                            }
                            if let Some(t) = t_rec_b {
                                bs.prof_rec_ns += t.elapsed().as_nanos() as u64;
                            }
                        } else {
                            let t_io = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            for info in bs.pending_slots.drain(..) {
                                bs.expert_cache.finish_pending_slot(
                                    &m.weights,
                                    l_idx,
                                    en,
                                    info,
                                    &mut bs.pf_stg_copies,
                                )?;
                            }
                            if !bs.miss_jobs.is_empty() {
                                bs.expert_cache.execute_miss_jobs(&bs.pool, &bs.miss_jobs)?;
                            }
                            if let Some(t) = t_io {
                                bs.prof_miss_io_ns += t.elapsed().as_nanos() as u64;
                            }
                            let t_rec_s = if bs.profile { Some(std::time::Instant::now()) } else { None };
                            vk.begin_batch()?;
                            if !vk.is_uma && (!bs.stg_copies.is_empty() || !bs.pf_stg_copies.is_empty()) {
                                bs.expert_cache
                                    .record_dgpu_demote_copies(&bs.stg_copies, &bs.pf_stg_copies);
                                for c in &bs.stg_copies {
                                    vk.cmd_copy(
                                        &bs.expert_cache.staging,
                                        c.src_off,
                                        &bs.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                for c in &bs.pf_stg_copies {
                                    vk.cmd_copy(
                                        &bs.expert_cache.prefetch_staging,
                                        c.src_off,
                                        &bs.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                vk.barrier_transfer();
                            }
                            if is_fitq {
                                let mut raw_all = Vec::with_capacity(top_k);
                                for k in 0..top_k {
                                    let eid = bs.route_ids_host[k] as usize;
                                    let (sl, off) = bs.exp_locs[k];
                                    let hdr = m.weights.fitq_expert_header(l_idx, eid)?;
                                    raw_all.push((k as u32, sl, off, hdr));
                                }
                                dispatch_fitq_decode_entries(
                                    vk,
                                    &bs.expert_cache.slabs,
                                    &self.act_buf,
                                    &raw_all,
                                    fitq_shared_gu_in,
                                    hs_u,
                                    exp_inter_u,
                                    top_k_u,
                                    b_u,
                                    self.off_norm,
                                    self.off_rot,
                                    self.off_fitq_in_rot,
                                    self.off_fitq_gu,
                                    self.off_moe_mid,
                                    self.off_moe_out,
                                    self.fitq_chunk_cap,
                                )?;
                            } else {
                                let pipes = pipes.expect("AegonMoeBounded requires moe_slot_pipes");
                                let mut raw_all: Vec<(u32, usize, usize, ExpertDType)> = Vec::with_capacity(top_k);
                                for k in 0..top_k {
                                    let eid = bs.route_ids_host[k] as usize;
                                    let (sl, off) = bs.exp_locs[k];
                                    raw_all.push((k as u32, sl, off, en.dtype_of(eid)));
                                }
                                let all_buckets = pack_decode_buckets(&raw_all, &mut bs.entries_host);
                                let ent_bytes = bs.entries_host.len() * 4;
                                unsafe {
                                    ptr::copy_nonoverlapping(
                                        bs.entries_host.as_ptr() as *const u8,
                                        bs.decode_io.mapped.add(bs.io_entries_u32 as usize * 4),
                                        ent_bytes,
                                    );
                                }
                                let (ent_buf, ent_base_u32) = if vk.is_uma {
                                    (&bs.decode_io, bs.io_entries_u32)
                                } else {
                                    vk.cmd_copy(
                                        &bs.decode_io,
                                        bs.io_entries_u32 as usize * 4,
                                        &bs.decode_dev_entries,
                                        0,
                                        ent_bytes,
                                    );
                                    vk.barrier_transfer();
                                    (&bs.decode_dev_entries, 0u32)
                                };
                                record_bounded_decode_buckets(
                                    vk,
                                    pipes,
                                    &m.moe_expert_layouts,
                                    &bs.expert_cache.slabs,
                                    &self.act_buf,
                                    moe_meta,
                                    ent_buf,
                                    ent_base_u32,
                                    &all_buckets,
                                    had_log2,
                                    hs_u,
                                    exp_inter_u,
                                    top_k_u,
                                    b_u,
                                    routed_in,
                                    self.off_moe_mid,
                                    self.off_moe_mid_rot,
                                    self.off_moe_out,
                                    self.moe_w_f32,
                                )?;
                            }
                            if let Some(t) = t_rec_s {
                                bs.prof_rec_ns += t.elapsed().as_nanos() as u64;
                            }
                        }
                    } else {
                        let mut eid_to_slots: Vec<Vec<u32>> = vec![Vec::new(); moe_cfg.num_experts];
                        for slot_idx in 0..n_ids {
                            let eid = bs.route_ids_host[slot_idx] as usize;
                            eid_to_slots[eid].push(slot_idx as u32);
                        }
                        let mut unique_eids: Vec<usize> = Vec::new();
                        let mut unique_u32: Vec<u32> = Vec::new();
                        for (eid, slots) in eid_to_slots.iter().enumerate() {
                            if !slots.is_empty() {
                                unique_eids.push(eid);
                                unique_u32.push(eid as u32);
                            }
                        }
                        bs.expert_cache.prepare_layer_prefetches(l_idx, &unique_u32);
                        let waves = bs.expert_cache.partition_waves(l_idx, &unique_eids);
                        let io_entries_u32 = bs.io_entries_u32;
                        let mut wave_entries_host: Vec<u32> = Vec::with_capacity(n_ids * 2);
                        vk.begin_batch()?;
                        for (wi, wave) in waves.iter().enumerate() {
                            resolve_bounded_wave_and_run(
                                vk,
                                &m.weights,
                                l_idx,
                                en,
                                wave,
                                bs,
                                true,
                                |vk, ec, decode_io, decode_dev_entries, ready, _is_last_chunk| {
                                    if is_fitq {
                                        let mut raw = Vec::new();
                                        for &(sl, off, eid, _) in ready {
                                            let hdr = m.weights.fitq_expert_header(l_idx, eid)?;
                                            for &slot_idx in &eid_to_slots[eid] {
                                                raw.push((slot_idx, sl, off, hdr));
                                            }
                                        }
                                        dispatch_fitq_decode_entries(
                                            vk,
                                            &ec.slabs,
                                            &self.act_buf,
                                            &raw,
                                            fitq_shared_gu_in,
                                            hs_u,
                                            exp_inter_u,
                                            top_k_u,
                                            b_u,
                                            self.off_norm,
                                            self.off_rot,
                                            self.off_fitq_in_rot,
                                            self.off_fitq_gu,
                                            self.off_moe_mid,
                                            self.off_moe_out,
                                            self.fitq_chunk_cap,
                                        )
                                    } else {
                                        let pipes = pipes.expect("AegonMoeBounded requires moe_slot_pipes");
                                        let mut raw: Vec<(u32, usize, usize, ExpertDType)> = Vec::new();
                                        for &(sl, off, eid, dt) in ready {
                                            for &slot_idx in &eid_to_slots[eid] {
                                                raw.push((slot_idx, sl, off, dt));
                                            }
                                        }
                                        let buckets = pack_decode_buckets(&raw, &mut wave_entries_host);
                                        let ent_bytes = wave_entries_host.len() * 4;
                                        unsafe {
                                            ptr::copy_nonoverlapping(
                                                wave_entries_host.as_ptr() as *const u8,
                                                decode_io.mapped.add(io_entries_u32 as usize * 4),
                                                ent_bytes,
                                            );
                                        }
                                        let (ent_buf, ent_base_u32) = if vk.is_uma {
                                            (decode_io, io_entries_u32)
                                        } else {
                                            vk.cmd_copy(
                                                decode_io,
                                                io_entries_u32 as usize * 4,
                                                decode_dev_entries,
                                                0,
                                                ent_bytes,
                                            );
                                            vk.barrier_transfer();
                                            (decode_dev_entries, 0u32)
                                        };
                                        record_bounded_decode_buckets(
                                            vk,
                                            pipes,
                                            &m.moe_expert_layouts,
                                            &ec.slabs,
                                            &self.act_buf,
                                            moe_meta,
                                            ent_buf,
                                            ent_base_u32,
                                            &buckets,
                                            had_log2,
                                            hs_u,
                                            exp_inter_u,
                                            top_k_u,
                                            b_u,
                                            routed_in,
                                            self.off_moe_mid,
                                            self.off_moe_mid_rot,
                                            self.off_moe_out,
                                            self.moe_w_f32,
                                        )
                                    }
                                },
                            )?;
                            if wi + 1 < waves.len() {
                                let t_w = if bs.profile { Some(std::time::Instant::now()) } else { None };
                                vk.submit_and_wait()?;
                                if let Some(t) = t_w {
                                    bs.prof_wait_ns += t.elapsed().as_nanos() as u64;
                                }
                                bs.expert_cache.finish_dgpu_demotes();
                                bs.expert_cache.release_pf_staging();
                                vk.begin_batch()?;
                            }
                        }
                        bs.expert_cache.retire_layer_predictions(l_idx);
                    }

                    if is_fitq {
                        dispatch_fitq_weighted_reduce(
                            vk,
                            &self.act_buf,
                            moe_meta,
                            hs_u,
                            top_k_u,
                            b_u,
                            self.moe_w_f32,
                            self.off_fitq_w,
                            self.off_moe_out,
                            shared.is_some(),
                            self.off_o,
                        )?;
                    } else {
                        vk.barrier();
                        vk.dispatch(
                            &vk.p_moe_reduce,
                            &[&self.act_buf, &self.act_buf],
                            &MoeReducePush {
                                hs: hs_u,
                                top_k: top_k_u,
                                moe_out_off: self.off_moe_out,
                                shared_off: if shared.is_some() { self.off_o } else { u32::MAX },
                                dst_off: self.off_o,
                                batch: b_u,
                            },
                            hs_u.div_ceil(64), b_u, 1,
                        )?;
                        vk.barrier();
                    }
                    accum_macs = 0;
                    bs.prof_layers += 1;
                }
            }

            let (next_w2_slab, next_w2_off) = if l_idx + 1 < m.layers.len() {
                let nl = &m.layers[l_idx + 1];
                (&m.slabs[nl.attn_slab_idx], nl.attn_norm_f32)
            } else if compute_logits {
                (&m.final_norm_slab, m.final_norm_f32)
            } else {
                (post_ffn_norm_slab, u32::MAX)
            };
            vk.dispatch(
                &vk.p_rmsnorm_fuse,
                &[&self.act_buf, post_ffn_norm_slab, next_w2_slab],
                &RmsNormFusePush {
                    group_size: hs_u,
                    x_off: self.off_o,
                    h_off: self.off_h,
                    y_off: self.off_norm,
                    w1_off: layer.post_ffn_norm_f32,
                    w2_off: next_w2_off,
                    eps,
                    x_scale: 1.0,
                    h_scale: 1.0,
                },
                b_u, 1, 1,
            )?;
            vk.barrier();
            if prof { vk.prof_mark("norm"); }

            if let Some(slot) = self.aux_layer_slot.get(l_idx).copied().flatten() {
                let p_tap = self.p_aux_tap.as_ref().expect("aux tap pipeline");
                let aux_dev = self.aux_verify_dev.as_ref().expect("aux verify dev buffer");
                let hs_v4 = hs_u / 4;
                vk.dispatch(
                    p_tap,
                    &[&self.act_buf, aux_dev],
                    &AuxTapPush {
                        hs_vec4: hs_v4,
                        n_aux: self.aux_layers.len() as u32,
                        slot,
                        src_vec4_off: self.off_h / 4,
                        dst_vec4_off: 0,
                    },
                    hs_v4.div_ceil(64),
                    b_u,
                    1,
                )?;
            }
        }

        if compute_logits {
            let lm_macs = (cfg.vocab_size as u64)
                .saturating_mul(hs as u64)
                .saturating_mul(b as u64);
            if !is_bounded_moe && accum_macs > 0 && accum_macs.saturating_add(lm_macs) > max_submit_macs {
                vk.split_submit()?;
            }
            if m.layers.is_empty() {
                vk.dispatch(
                    &vk.p_rmsnorm,
                    &[&self.act_buf, &m.final_norm_slab, &self.act_buf],
                    &RmsNormPush {
                        group_size: hs_u,
                        x_off: self.off_h,
                        w_off: m.final_norm_f32,
                        y_off: self.off_norm,
                        eps,
                        w_broadcast: 1,
                    },
                    b_u, 1, 1,
                )?;
                vk.barrier();
            }
            let lm_had = m.lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
            let lm_x = if lm_had > 0 {
                vk.cmd_fwht(&self.act_buf, &self.act_buf, self.off_norm, self.off_rot, b_u * hs_u, lm_had)?;
                vk.barrier();
                self.off_rot
            } else {
                self.off_norm
            };
            let vocab_u = cfg.vocab_size as u32;
            match &out_mode {
                Qwen35OutMode::Argmax(_) => {
                    for chunk in &m.lm_chunks {
                        vk.dispatch_mat_verify(&chunk.slab, &chunk.mat, None, &self.act_buf, &self.logits_dev_buf, lm_x / 4, chunk.row_start, b_u, vocab_u, 1.0, 0, 0)?;
                    }
                    vk.barrier();
                    if prof { vk.prof_mark("lm_head"); }
                    vk.cmd_argmax(
                        &self.logits_dev_buf,
                        &self.argmax_val_buf,
                        &self.argmax_idx_buf,
                        &self.io_buf,
                        0,
                        vocab_u,
                        vocab_u,
                        b_u,
                        self.io_ids_u32,
                        0.0,
                    )?;
                    if prof { vk.prof_mark("argmax"); }
                }
                Qwen35OutMode::FullLogitsSingle => {
                    if vk.is_uma {
                        for chunk in &m.lm_chunks {
                            vk.dispatch_mat_verify(&chunk.slab, &chunk.mat, None, &self.act_buf, &self.io_buf, lm_x / 4, self.io_logits_f32 + chunk.row_start, b_u, vocab_u, 1.0, 0, 0)?;
                        }
                    } else {
                        for chunk in &m.lm_chunks {
                            vk.dispatch_mat_verify(&chunk.slab, &chunk.mat, None, &self.act_buf, &self.logits_dev_buf, lm_x / 4, chunk.row_start, b_u, vocab_u, 1.0, 0, 0)?;
                        }
                        vk.barrier_transfer();
                        vk.cmd_copy(&self.logits_dev_buf, 0, &self.io_buf, self.io_logits_f32 as usize * 4, cfg.vocab_size * 4);
                    }
                    if prof { vk.prof_mark("lm_head"); }
                }
                Qwen35OutMode::FullLogitsBatch(_) => {
                    let (dst_buf, dst_off_f32) = if b == 1 {
                        (&self.io_buf, self.io_logits_f32)
                    } else {
                        (self.verify_io_buf.as_ref().unwrap(), 0u32)
                    };
                    if vk.is_uma {
                        for chunk in &m.lm_chunks {
                            vk.dispatch_mat_verify(&chunk.slab, &chunk.mat, None, &self.act_buf, dst_buf, lm_x / 4, dst_off_f32 + chunk.row_start, b_u, vocab_u, 1.0, 0, 0)?;
                        }
                    } else {
                        for chunk in &m.lm_chunks {
                            vk.dispatch_mat_verify(&chunk.slab, &chunk.mat, None, &self.act_buf, &self.logits_dev_buf, lm_x / 4, chunk.row_start, b_u, vocab_u, 1.0, 0, 0)?;
                        }
                        vk.barrier_transfer();
                        vk.cmd_copy(&self.logits_dev_buf, 0, dst_buf, dst_off_f32 as usize * 4, b * cfg.vocab_size * 4);
                    }
                    if prof { vk.prof_mark("lm_head"); }
                }
                Qwen35OutMode::NoLogits => {}
            }
            vk.barrier_transfer();
            vk.cmd_copy(
                &self.act_buf,
                self.off_norm as usize * 4,
                &self.io_buf,
                self.io_hidden_f32 as usize * 4,
                b * hs * 4,
            );
        }
        let do_aux_host = !self.aux_layers.is_empty() && (self.aux_host_readback || force_aux_host_readback);
        if do_aux_host {
            let aux_elems = self.vmax * self.aux_layers.len() * hs;
            if self.aux_verify_host_buf.is_none() {
                self.aux_verify_host_buf = Some(vk.alloc_buffer(aux_elems * 4, true)?);
            }
            if self.aux_verify_host.len() < aux_elems {
                self.aux_verify_host.resize(aux_elems, 0.0);
            }
            let aux_dev = self.aux_verify_dev.as_ref().unwrap();
            let aux_host = self.aux_verify_host_buf.as_ref().unwrap();
            vk.barrier_transfer();
            vk.cmd_copy(aux_dev, 0, aux_host, 0, b * self.aux_layers.len() * hs * 4);
        }
        let _ = q_u;
        let _ = pending_lookahead_from_layer.take();
        let t_cpu2 = if prof { Some(std::time::Instant::now()) } else { None };
        let t_final_w = if self.bounded_moe.as_ref().is_some_and(|bs| bs.profile) {
            Some(std::time::Instant::now())
        } else {
            None
        };

        vk.submit_and_wait()?;
        if let Some(bs) = &mut self.bounded_moe {
            if let Some(t) = t_final_w {
                bs.prof_wait_ns += t.elapsed().as_nanos() as u64;
            }
            bs.expert_cache.finish_dgpu_demotes();
            bs.expert_cache.release_pf_staging();
            bs.prof_tokens += b as u64;
            let pinned = m.device_bytes() as u64
                + bs.expert_cache.slabs.iter().map(|s| s.size as u64).sum::<u64>();
            bs.expert_cache.maybe_check_t2_pressure(pinned);
        }
        let t_cpu3 = if prof { Some(std::time::Instant::now()) } else { None };
        self.pos += b;
        self.verify_pending_batch = if set_pending_verify { b } else { 0 };
        if !self.aux_layers.is_empty() {
            self.aux_verify_rows = b;
            if do_aux_host {
                let n_f32 = b * self.aux_layers.len() * hs;
                let aux_host = self.aux_verify_host_buf.as_ref().unwrap();
                unsafe {
                    ptr::copy_nonoverlapping(
                        aux_host.mapped as *const f32,
                        self.aux_verify_host.as_mut_ptr(),
                        n_f32,
                    );
                }
            }
        } else {
            self.aux_verify_rows = 0;
        }
        if compute_logits {
            unsafe {
                let src = (self.io_buf.mapped as *const f32).add(self.io_hidden_f32 as usize);
                ptr::copy_nonoverlapping(src, self.verify_hidden_buf.as_mut_ptr(), b * hs);
            }
            self.verify_hidden_rows = b;
        } else {
            self.verify_hidden_rows = 0;
        }

        match out_mode {
            Qwen35OutMode::NoLogits => {
                self.logits_valid = false;
            }
            Qwen35OutMode::FullLogitsSingle => {
                unsafe {
                    let src = (self.io_buf.mapped as *const f32).add(self.io_logits_f32 as usize);
                    ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
                }
                self.logits_valid = true;
            }
            Qwen35OutMode::FullLogitsBatch(out_logits) => {
                self.logits_valid = false;
                let (src_ptr, base_f32) = if b == 1 {
                    (self.io_buf.mapped as *const f32, self.io_logits_f32 as usize)
                } else {
                    (self.verify_io_buf.as_ref().unwrap().mapped as *const f32, 0usize)
                };
                out_logits.resize_with(b, || vec![0.0f32; cfg.vocab_size]);
                for t in 0..b {
                    out_logits[t].resize(cfg.vocab_size, 0.0);
                    unsafe {
                        let src = src_ptr.add(base_f32 + t * cfg.vocab_size);
                        ptr::copy_nonoverlapping(src, out_logits[t].as_mut_ptr(), cfg.vocab_size);
                    }
                }
            }
            Qwen35OutMode::Argmax(out_ids) => {
                self.logits_valid = false;
                out_ids.resize(b, 0);
                unsafe {
                    let src = (self.io_buf.mapped as *const u32).add(self.io_ids_u32 as usize);
                    ptr::copy_nonoverlapping(src, out_ids.as_mut_ptr(), b);
                }
            }
        }

        if prof && compute_logits {
            let t_cpu4 = std::time::Instant::now();
            static CNT_P: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            static CNT_V: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let show = if b == 1 {
                CNT_P.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 5
            } else if b == 4 {
                CNT_V.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3
            } else {
                false
            };
            if show {
                let emb_ms = (t_cpu1.unwrap() - t_cpu0.unwrap()).as_secs_f64() * 1e3;
                let rec_ms = (t_cpu2.unwrap() - t_cpu1.unwrap()).as_secs_f64() * 1e3;
                let wait_ms = (t_cpu3.unwrap() - t_cpu2.unwrap()).as_secs_f64() * 1e3;
                let read_ms = (t_cpu4 - t_cpu3.unwrap()).as_secs_f64() * 1e3;
                eprint!("[PROF Qwen35 B={b}] CPU emb={emb_ms:.2} rec={rec_ms:.2} wait={wait_ms:.2} read={read_ms:.2}ms");
                if let Some((gtot, phases)) = vk.prof_collect_ms() {
                    eprint!(" | GPU total={gtot:.2}ms:");
                    for (k, v) in phases { eprint!(" {k}={v:.2}"); }
                }
                eprintln!();
            }
        }
        Ok(())
    }
}
