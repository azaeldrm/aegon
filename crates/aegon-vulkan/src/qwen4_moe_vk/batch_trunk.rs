use super::*;

impl Qwen4MoeVulkanSession {
    #[inline]
    pub(super) fn use_moe_dp4a(vk: &VkContext, b_u: u32, exact_fp32: bool) -> bool {
        !exact_fp32
            && b_u >= 8
            && vk.p_q4_gemm_dp4a.is_some()
            && std::env::var("AEGON_VK_MOE_DP4A")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
    }

    #[inline]
    fn use_q4_dp4a(vk: &VkContext, b_u: u32, exact_fp32: bool) -> bool {
        Self::use_moe_dp4a(vk, b_u, exact_fp32) && !(b_u >= 8 && vk.p_q4_gemm_f16.is_some())
    }

    #[inline]
    fn mat_uses_dp4a(vk: &VkContext, m: &MatSlice, b_u: u32, exact_fp32: bool) -> bool {
        if exact_fp32 {
            return false;
        }
        match m.kind {
            MatKind::Q4G32 => Self::use_q4_dp4a(vk, b_u, false),
            _ => b_u >= 8 && m.needs_dp4a_quant(vk, b_u),
        }
    }

    pub(super) fn prepare_trunk_batch_input(
        vk: &VkContext,
        ws: &BatchWorkspace,
        x_f32_off: u32,
        cols: u32,
        b_u: u32,
        mats: &[&MatSlice],
        exact_fp32: bool,
    ) -> Result<u32, String> {
        let had_log2 = mats.first().map(|m| m.had_log2).unwrap_or(0);
        let any_dp4a = mats.iter().any(|m| Self::mat_uses_dp4a(vk, m, b_u, exact_fp32));
        let any_f32 = mats.iter().any(|m| !Self::mat_uses_dp4a(vk, m, b_u, exact_fp32));
        let total_elems = b_u * cols;
        if had_log2 == 0 {
            if any_dp4a {
                vk.cmd_quant_act(
                    &ws.act_buf,
                    &ws.q_buf,
                    &ws.m_buf,
                    x_f32_off,
                    ws.q_trunk_u4 * 4,
                    ws.m_trunk_v2,
                    total_elems,
                    0,
                )?;
                vk.barrier();
            }
            Ok(x_f32_off)
        } else if any_dp4a && !any_f32 {
            vk.cmd_quant_act(
                &ws.act_buf,
                &ws.q_buf,
                &ws.m_buf,
                x_f32_off,
                ws.q_trunk_u4 * 4,
                ws.m_trunk_v2,
                total_elems,
                had_log2,
            )?;
            vk.barrier();
            Ok(x_f32_off)
        } else {
            vk.cmd_fwht(&ws.act_buf, &ws.act_buf, x_f32_off, ws.off_rot, total_elems, had_log2)?;
            vk.barrier();
            if any_dp4a {
                vk.cmd_quant_act(
                    &ws.act_buf,
                    &ws.q_buf,
                    &ws.m_buf,
                    ws.off_rot,
                    ws.q_trunk_u4 * 4,
                    ws.m_trunk_v2,
                    total_elems,
                    0,
                )?;
                vk.barrier();
            }
            Ok(ws.off_rot)
        }
    }

    pub(super) fn dispatch_mat_gemm_batch(
        vk: &VkContext,
        ws: &BatchWorkspace,
        slab: &VkBuf,
        mat: MatSlice,
        x_f32_off: u32,
        out_buf: &VkBuf,
        y_f32_off: u32,
        b_u: u32,
        y_row_stride: u32,
        exact_fp32: bool,
    ) -> Result<(), String> {
        if mat.rows == 0 || b_u == 0 {
            return Ok(());
        }
        if mat.kind != MatKind::Q4G32 {
            if !exact_fp32 && b_u >= 8 {
                return vk.dispatch_mat_gemm(
                    slab,
                    &mat,
                    None,
                    &ws.act_buf,
                    &ws.q_buf,
                    &ws.m_buf,
                    out_buf,
                    x_f32_off,
                    y_f32_off,
                    b_u,
                    y_row_stride,
                );
            }
            return match mat.kind {
                MatKind::Q3G32 => {
                    if exact_fp32 {
                        vk.dispatch(
                            &vk.p_q3g32_gemm_exact,
                            &[slab, &ws.act_buf, out_buf],
                            &Q3g32GemmPush {
                                rows: mat.rows,
                                cols: mat.cols,
                                qs_word_off: mat.qs_word_off,
                                hi1_word_off: mat.hi1_word_off,
                                sc_word_off: mat.sc_word_off,
                                x_vec4_off: x_f32_off / 4,
                                y_f32_off,
                                batch: b_u,
                                y_row_stride,
                            },
                            mat.rows.div_ceil(4).min(65535),
                            b_u.div_ceil(4),
                            1,
                        )
                    } else {
                        vk.dispatch(
                            &vk.p_q3g32_moe_gemm,
                            &[slab, &ws.act_buf, out_buf],
                            &Q3g32GemmPush {
                                rows: mat.rows,
                                cols: mat.cols,
                                qs_word_off: mat.qs_word_off,
                                hi1_word_off: mat.hi1_word_off,
                                sc_word_off: mat.sc_word_off,
                                x_vec4_off: x_f32_off / 4,
                                y_f32_off,
                                batch: b_u,
                                y_row_stride,
                            },
                            mat.rows.div_ceil(16).min(65535),
                            b_u.div_ceil(4),
                            1,
                        )
                    }
                }
                MatKind::Q2G32 => vk.dispatch(
                    &vk.p_q2g32_gemm,
                    &[slab, &ws.act_buf, out_buf],
                    &Q2g32GemmPush {
                        rows: mat.rows,
                        cols: mat.cols,
                        qs_word_off: mat.qs_word_off,
                        sc_word_off: mat.sc_word_off,
                        x_vec4_off: x_f32_off / 4,
                        y_f32_off,
                        batch: b_u,
                        y_row_stride,
                    },
                    mat.rows.div_ceil(16).min(65535),
                    b_u.div_ceil(4),
                    1,
                ),
                MatKind::Q2G64 => {
                    if exact_fp32 {
                        vk.dispatch(
                            &vk.p_q2g64_verify_gemm,
                            &[slab, &ws.act_buf, out_buf],
                            &VerifyGemmPush {
                                rows: mat.rows,
                                cols: mat.cols,
                                qs_word_off: mat.qs_word_off,
                                sc_word_off: mat.sc_word_off,
                                x_vec4_off: x_f32_off / 4,
                                y_f32_off,
                                batch: b_u,
                                y_row_stride,
                                alpha: 1.0,
                                ple_off: 0,
                                ple_stride: 0,
                            },
                            mat.rows.div_ceil(4).min(65535),
                            b_u.div_ceil(4),
                            1,
                        )
                    } else {
                        vk.dispatch(
                            &vk.p_q2g64_moe_gemm,
                            &[slab, &ws.act_buf, out_buf],
                            &Q2g32GemmPush {
                                rows: mat.rows,
                                cols: mat.cols,
                                qs_word_off: mat.qs_word_off,
                                sc_word_off: mat.sc_word_off,
                                x_vec4_off: x_f32_off / 4,
                                y_f32_off,
                                batch: b_u,
                                y_row_stride,
                            },
                            mat.rows.div_ceil(16).min(65535),
                            b_u.div_ceil(4),
                            1,
                        )
                    }
                }
                MatKind::Q4G32 => unreachable!(),
                MatKind::Fitq => return Err("FITQ matrix not supported in qwen4_moe_vk trunk".into()),
            };
        }
        if Self::use_q4_dp4a(vk, b_u, exact_fp32) {
            if b_u >= 8
                && let Some(p_tiled) = &vk.p_q4_gemm_dp4a_tiled
            {
                return vk.dispatch(
                    p_tiled,
                    &[slab, &ws.q_buf, &ws.m_buf, out_buf],
                    &Q4GemmDp4aPush {
                        rows: mat.rows,
                        cols: mat.cols,
                        qs_word_off: mat.qs_word_off,
                        sc_word_off: mat.sc_word_off,
                        q_uvec4_off: ws.q_trunk_u4,
                        meta_vec2_off: ws.m_trunk_v2,
                        y_f32_off,
                        batch: b_u,
                        y_row_stride,
                    },
                    mat.rows.div_ceil(32).min(65535),
                    b_u.div_ceil(32),
                    1,
                );
            }
            if let Some(p_dp4a) = &vk.p_q4_gemm_dp4a {
                return vk.dispatch(
                    p_dp4a,
                    &[slab, &ws.q_buf, &ws.m_buf, out_buf],
                    &Q4GemmDp4aPush {
                        rows: mat.rows,
                        cols: mat.cols,
                        qs_word_off: mat.qs_word_off,
                        sc_word_off: mat.sc_word_off,
                        q_uvec4_off: ws.q_trunk_u4,
                        meta_vec2_off: ws.m_trunk_v2,
                        y_f32_off,
                        batch: b_u,
                        y_row_stride,
                    },
                    mat.rows.div_ceil(4).min(65535),
                    b_u.div_ceil(4),
                    1,
                );
            }
        }
        let n_groups = mat.cols >> 5;
        let q4_needs_gemv_fallback = (n_groups == 8 && (mat.rows & 31) == 0)
            || (exact_fp32
                && (vk.f16_decode
                    || (vk.use_flat_gemv
                        && (n_groups & 63) != 0
                        && (n_groups & 15) == 0
                        && (mat.rows & 15) == 0)));
        if q4_needs_gemv_fallback {
            let x_stride_v4 = mat.cols / 4;
            for t in 0..b_u {
                vk.dispatch_q4_gemv(
                    slab,
                    &ws.act_buf,
                    out_buf,
                    &Q4GemvPush {
                        rows: mat.rows,
                        cols: mat.cols,
                        qs_word_off: mat.qs_word_off,
                        sc_word_off: mat.sc_word_off,
                        x_vec4_off: x_f32_off / 4 + t * x_stride_v4,
                        y_f32_off: y_f32_off + t * y_row_stride,
                        alpha: 1.0,
                        add_to_y: 0,
                    },
                )?;
            }
            return Ok(());
        }
        vk.dispatch(
            &vk.p_q4_gemm_exact,
            &[slab, &ws.act_buf, out_buf],
            &Q4GemmPush {
                rows: mat.rows,
                cols: mat.cols,
                qs_word_off: mat.qs_word_off,
                sc_word_off: mat.sc_word_off,
                x_vec4_off: x_f32_off / 4,
                y_f32_off,
                batch: b_u,
                y_row_stride,
            },
            mat.rows.div_ceil(4).min(65535),
            b_u.div_ceil(4),
            1,
        )
    }

    pub(super) fn record_hc_mix_batch(
        &self,
        ws: &BatchWorkspace,
        b_u: u32,
        slab: &VkBuf,
        norm_f32: u32,
        down: MatSlice,
        up: MatSlice,
        has_inject: bool,
        exact_fp32: bool,
    ) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let vk = &self.model.vk;
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let hc_hs = cfg.hc_hidden_size() as u32;
        let lr = cfg.hc_lowrank as u32;
        let eps = cfg.rms_norm_eps;

        vk.dispatch(
            &vk.p_rmsnorm_batch,
            &[&ws.act_buf, slab, &ws.act_buf],
            &RmsNormBatchPush {
                group_size: hs,
                tok_stride: hc_hs,
                x_off: ws.off_h_streams,
                w_off: norm_f32,
                y_off: ws.off_hc_norm,
                eps,
            },
            hc,
            b_u,
            1,
        )?;
        vk.barrier();

        let down_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_hc_norm, down.cols, b_u, &[&down], exact_fp32)?;
        Self::dispatch_mat_gemm_batch(
            vk,
            ws,
            slab,
            down,
            down_x,
            &ws.act_buf,
            ws.off_hc_down_inj,
            b_u,
            down.rows,
            exact_fp32,
        )?;
        vk.barrier();

        let in_stride = if has_inject { lr + hc } else { lr };
        vk.dispatch(
            &vk.p_hc_ops_batch,
            &[&ws.act_buf, &ws.meta_buf],
            &HcOpsBatchPush {
                mode: 0,
                hs,
                hc,
                lr,
                a_off: ws.off_hc_down_inj,
                b_off: ws.off_hc_down_act,
                c_off: ws.off_hc_inj,
                d_off: 0,
                aux: in_stride,
                meta_sh_off: 0,
                meta_idx_off: 0,
                meta_w_off: 0,
            },
            in_stride.div_ceil(64),
            b_u,
            1,
        )?;
        vk.barrier();

        let up_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_hc_down_act, up.cols, b_u, &[&up], exact_fp32)?;
        Self::dispatch_mat_gemm_batch(
            vk,
            ws,
            slab,
            up,
            up_x,
            &ws.act_buf,
            ws.off_hc_up,
            b_u,
            up.rows,
            exact_fp32,
        )?;
        vk.barrier();

        vk.dispatch(
            &vk.p_hc_ops_batch,
            &[&ws.act_buf, &ws.meta_buf],
            &HcOpsBatchPush {
                mode: 1,
                hs,
                hc,
                lr,
                a_off: ws.off_hc_up,
                b_off: ws.off_hc_norm,
                c_off: ws.off_mixed,
                d_off: 0,
                aux: 0,
                meta_sh_off: 0,
                meta_idx_off: 0,
                meta_w_off: 0,
            },
            hs.div_ceil(64),
            b_u,
            1,
        )?;
        vk.barrier();
        Ok(())
    }

    pub(super) fn record_single_hc_mix_on(
        &self,
        ws: &BatchWorkspace,
        src_h_f32_off: u32,
        slab: &VkBuf,
        norm_f32: u32,
        down: MatSlice,
        up: MatSlice,
    ) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let vk = &self.model.vk;
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let lr = cfg.hc_lowrank as u32;
        let eps = cfg.rms_norm_eps;

        vk.dispatch(
            &vk.p_rmsnorm,
            &[&ws.act_buf, slab, &ws.act_buf],
            &RmsNormPush {
                group_size: hs,
                x_off: src_h_f32_off,
                w_off: norm_f32,
                y_off: ws.off_hc_norm,
                eps,
                w_broadcast: 0,
            },
            hc,
            1,
            1,
        )?;
        vk.barrier();
        let down_x = if down.had_log2 > 0 {
            vk.cmd_fwht(&ws.act_buf, &ws.act_buf, ws.off_hc_norm, ws.off_rot, down.cols, down.had_log2)?;
            vk.barrier();
            ws.off_rot
        } else {
            ws.off_hc_norm
        };
        vk.dispatch_mat_gemv(
            slab,
            &down,
            None,
            &ws.act_buf,
            &ws.act_buf,
            down_x / 4,
            ws.off_hc_down_inj,
            1.0,
            0,
        )?;
        vk.barrier();
        vk.dispatch(
            &vk.p_hc_ops,
            &[&ws.act_buf],
            &HcOpsPush {
                mode: 0,
                hs,
                hc,
                lr,
                a_off: ws.off_hc_down_inj,
                b_off: ws.off_hc_down_act,
                c_off: ws.off_hc_inj,
                d_off: 0,
                alpha: 1.0,
            },
            lr.div_ceil(64),
            1,
            1,
        )?;
        vk.barrier();
        let up_x = if up.had_log2 > 0 {
            vk.cmd_fwht(&ws.act_buf, &ws.act_buf, ws.off_hc_down_act, ws.off_rot, up.cols, up.had_log2)?;
            vk.barrier();
            ws.off_rot
        } else {
            ws.off_hc_down_act
        };
        vk.dispatch_mat_gemv(
            slab,
            &up,
            None,
            &ws.act_buf,
            &ws.act_buf,
            up_x / 4,
            ws.off_hc_up,
            1.0,
            0,
        )?;
        vk.barrier();
        vk.dispatch(
            &vk.p_hc_ops,
            &[&ws.act_buf],
            &HcOpsPush {
                mode: 1,
                hs,
                hc,
                lr,
                a_off: ws.off_hc_up,
                b_off: ws.off_hc_norm,
                c_off: ws.off_mixed,
                d_off: 0,
                alpha: 1.0,
            },
            hs.div_ceil(64),
            1,
            1,
        )?;
        vk.barrier();
        Ok(())
    }

    pub(super) fn record_layer_trunk_batch(
        &self,
        ws: &BatchWorkspace,
        l: usize,
        pos0: usize,
        b_u: u32,
        snap_bufs: Option<&[VkBuf]>,
        exact_fp32: bool,
        aux_dst: Option<&VkBuf>,
    ) -> Result<(), String> {
        let m = &self.model;
        let cfg = &m.cfg;
        let vk = &m.vk;
        let layer = &m.layers[l];
        let slab = &m.slabs[layer.slab_idx];
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let hc_hs = cfg.hc_hidden_size() as u32;
        let qkv_dim = cfg.ssm_qkv_dim() as u32;
        let inner = cfg.ssm_inner_size as u32;
        let qk_dim = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u32;
        let eps = cfg.rms_norm_eps;

        self.record_hc_mix_batch(
            ws,
            b_u,
            slab,
            layer.hc_attn_norm_f32,
            layer.hc_attn_down,
            layer.hc_attn_up,
            true,
            exact_fp32,
        )?;
        if let (Some(dst), Some(slot)) = (aux_dst, self.aux_layer_slot.get(l).copied().flatten()) {
            let p_tap = self.p_aux_tap.as_ref().expect("aux tap pipeline");
            let hs_v4 = hs / 4;
            vk.dispatch(
                p_tap,
                &[&ws.act_buf, dst],
                &AuxTapPush {
                    hs_vec4: hs_v4,
                    n_aux: self.aux_layers.len() as u32,
                    slot,
                    src_vec4_off: ws.off_mixed / 4,
                    dst_vec4_off: 0,
                },
                hs_v4.div_ceil(64),
                b_u,
                1,
            )?;
        }

        match &layer.spec {
            VkQwen4Spec::DeltaNet {
                qkv_gate,
                beta_alpha_vec4,
                ssm_out,
                ssm_conv1d_f32,
                ssm_a_f32,
                ssm_dt_bias_f32,
                ssm_norm_f32,
                state_conv_f32,
                state_s_f32,
            } => {
                let in_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_mixed, hs, b_u, &[qkv_gate], exact_fp32)?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *qkv_gate,
                    in_x,
                    &ws.act_buf,
                    ws.off_qkv_gate,
                    b_u,
                    qkv_gate.rows,
                    exact_fp32,
                )?;
                vk.dispatch(
                    &vk.p_f32_gemv,
                    &[slab, &ws.act_buf, &ws.act_buf],
                    &F32GemvPush {
                        rows: 2 * n_vh,
                        cols: hs,
                        w_vec4_off: *beta_alpha_vec4,
                        x_vec4_off: ws.off_mixed / 4,
                        y_f32_off: ws.off_beta_alpha,
                    },
                    2 * n_vh,
                    b_u,
                    1,
                )?;
                vk.barrier();

                if let Some(sbufs) = snap_bufs {
                    let c_bytes = (cfg.ssm_conv_kernel - 1) * (qkv_dim as usize) * 4;
                    let s_bytes =
                        cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
                    let in_stride = qkv_dim + inner;
                    for t in 0..b_u {
                        vk.dispatch(
                            &vk.p_conv_silu,
                            &[&ws.act_buf, slab, &self.state_buf, &ws.act_buf],
                            &ConvSiluPush {
                                qkv_dim,
                                in_off: ws.off_qkv_gate + t * in_stride,
                                w_off: *ssm_conv1d_f32,
                                hist_off: *state_conv_f32,
                                out_off: ws.off_conv + t * qkv_dim,
                                batch: 1,
                            },
                            qkv_dim.div_ceil(64),
                            1,
                            1,
                        )?;
                        vk.barrier();
                        vk.dispatch(
                            &vk.p_deltanet,
                            &[&ws.act_buf, slab, &self.state_buf, &ws.act_buf],
                            &DeltaNetPush {
                                n_kh: cfg.ssm_num_k_heads as u32,
                                n_vh,
                                d_k: cfg.ssm_state_size as u32,
                                d_v: cfg.ssm_v_head_dim() as u32,
                                q_off: ws.off_conv + t * qkv_dim,
                                k_off: ws.off_conv + t * qkv_dim + qk_dim,
                                v_off: ws.off_conv + t * qkv_dim + 2 * qk_dim,
                                z_off: ws.off_qkv_gate + t * in_stride + qkv_dim,
                                alpha_off: ws.off_beta_alpha + t * 2 * n_vh + n_vh,
                                beta_off: ws.off_beta_alpha + t * 2 * n_vh,
                                ssm_a_off: *ssm_a_f32,
                                dt_bias_off: *ssm_dt_bias_f32,
                                ssm_norm_off: *ssm_norm_f32,
                                state_s_off: *state_s_f32,
                                y_off: ws.off_attn_out + t * inner,
                                use_sigmoid_gate: 1,
                                eps,
                                batch: 1,
                                qkv_stride: 0,
                                z_stride: 0,
                                ab_stride: 0,
                            },
                            n_vh,
                            1,
                            1,
                        )?;
                        if t + 1 < b_u {
                            vk.barrier_transfer();
                            let sb = &sbufs[t as usize];
                            vk.cmd_copy(
                                &self.state_buf,
                                *state_conv_f32 as usize * 4,
                                sb,
                                *state_conv_f32 as usize * 4,
                                c_bytes,
                            );
                            vk.cmd_copy(
                                &self.state_buf,
                                *state_s_f32 as usize * 4,
                                sb,
                                *state_s_f32 as usize * 4,
                                s_bytes,
                            );
                            vk.barrier_transfer();
                        } else {
                            vk.barrier();
                        }
                    }
                } else {
                    vk.dispatch(
                        &vk.p_qwen4_conv_silu,
                        &[&ws.act_buf, slab, &self.state_buf, &ws.act_buf],
                        &Qwen4ConvSiluPush {
                            qkv_dim,
                            z_dim: inner,
                            in_stride: qkv_dim + inner,
                            in_off: ws.off_qkv_gate,
                            w_off: *ssm_conv1d_f32,
                            hist_off: *state_conv_f32,
                            out_off: ws.off_conv,
                            z_out_off: ws.off_z,
                            batch: b_u,
                        },
                        (qkv_dim + inner).div_ceil(64),
                        1,
                        1,
                    )?;
                    vk.barrier();

                    vk.dispatch(
                        &vk.p_deltanet,
                        &[&ws.act_buf, slab, &self.state_buf, &ws.act_buf],
                        &DeltaNetPush {
                            n_kh: cfg.ssm_num_k_heads as u32,
                            n_vh,
                            d_k: cfg.ssm_state_size as u32,
                            d_v: cfg.ssm_v_head_dim() as u32,
                            q_off: ws.off_conv,
                            k_off: ws.off_conv + qk_dim,
                            v_off: ws.off_conv + 2 * qk_dim,
                            z_off: ws.off_z,
                            alpha_off: ws.off_beta_alpha + n_vh,
                            beta_off: ws.off_beta_alpha,
                            ssm_a_off: *ssm_a_f32,
                            dt_bias_off: *ssm_dt_bias_f32,
                            ssm_norm_off: *ssm_norm_f32,
                            state_s_off: *state_s_f32,
                            y_off: ws.off_attn_out,
                            use_sigmoid_gate: 1,
                            eps,
                            batch: b_u,
                            qkv_stride: qkv_dim,
                            z_stride: inner,
                            ab_stride: 2 * n_vh,
                        },
                        n_vh,
                        1,
                        1,
                    )?;
                    vk.barrier();
                }

                let out_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_attn_out, ssm_out.cols, b_u, &[ssm_out], exact_fp32)?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *ssm_out,
                    out_x,
                    &ws.act_buf,
                    ws.off_sublayer,
                    b_u,
                    ssm_out.rows,
                    exact_fp32,
                )?;
                vk.barrier();
            }
            VkQwen4Spec::FullAttn {
                q,
                k,
                v,
                o,
                q_norm_f32,
                k_norm_f32,
                kv_buf_idx,
                kv_k_q8,
                kv_k_sc,
                kv_v_q8,
                kv_v_sc,
            } => {
                let kvb = &self.kv_bufs[*kv_buf_idx];
                let qkv_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_mixed, hs, b_u, &[q, k, v], exact_fp32)?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *q,
                    qkv_x,
                    &ws.act_buf,
                    ws.off_qkv_gate,
                    b_u,
                    q.rows,
                    exact_fp32,
                )?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *k,
                    qkv_x,
                    &ws.act_buf,
                    ws.off_k,
                    b_u,
                    k.rows,
                    exact_fp32,
                )?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *v,
                    qkv_x,
                    &ws.act_buf,
                    ws.off_v,
                    b_u,
                    v.rows,
                    exact_fp32,
                )?;
                vk.barrier();

                vk.dispatch(
                    &vk.p_qknorm_rope_q8,
                    &[&ws.act_buf, slab, &ws.act_buf, kvb],
                    &QkNormRopeQ8Push {
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv: cfg.num_key_value_heads as u32,
                        hd: cfg.head_dim as u32,
                        rope_angles: (cfg.rotary_dim / 2) as u32,
                        rope_pair_stride: (cfg.rotary_dim / 2) as u32,
                        rope_denom: cfg.rotary_dim as u32,
                        q_in_off: ws.off_qkv_gate,
                        k_in_off: ws.off_k,
                        v_in_off: ws.off_v,
                        q_out_off: ws.off_conv,
                        gate_out_off: ws.off_z,
                        q_norm_off: *q_norm_f32,
                        k_norm_off: *k_norm_f32,
                        kv_k_q8_off: *kv_k_q8,
                        kv_k_sc_off: *kv_k_sc,
                        kv_v_q8_off: *kv_v_q8,
                        kv_v_sc_off: *kv_v_sc,
                        kv_slot: pos0 as u32,
                        kv_stride: kv_dim,
                        pos: pos0 as u32,
                        rope_theta: cfg.rope_theta,
                        eps,
                        norm_v: 0,
                        mrope_off: u32::MAX,
                    },
                    (cfg.num_attention_heads + cfg.num_key_value_heads) as u32,
                    b_u,
                    1,
                )?;
                vk.barrier();

                vk.dispatch_attn_q8(
                    &ws.act_buf,
                    kvb,
                    &ws.act_buf,
                    &ws.act_buf,
                    &AttnQ8Push {
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv: cfg.num_key_value_heads as u32,
                        hd: cfg.head_dim as u32,
                        kv_stride: kv_dim,
                        kv_cap: self.max_ctx as u32,
                        is_sliding: 0,
                        start_pos: 0,
                        seq_len: (pos0 + 1) as u32,
                        q_off: ws.off_conv,
                        k_q8_off: *kv_k_q8,
                        k_sc_off: *kv_k_sc,
                        v_q8_off: *kv_v_q8,
                        v_sc_off: *kv_v_sc,
                        gate_off: ws.off_z,
                        out_off: ws.off_attn_out,
                        scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                    },
                    b_u,
                    None,
                )?;
                vk.barrier();

                let o_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_attn_out, o.cols, b_u, &[o], exact_fp32)?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    *o,
                    o_x,
                    &ws.act_buf,
                    ws.off_sublayer,
                    b_u,
                    o.rows,
                    exact_fp32,
                )?;
                vk.barrier();
            }
        }

        vk.dispatch(
            &vk.p_hc_ops_batch,
            &[&ws.act_buf, &ws.meta_buf],
            &HcOpsBatchPush {
                mode: 2,
                hs,
                hc,
                lr: 0,
                a_off: ws.off_h_streams,
                b_off: ws.off_sublayer,
                c_off: ws.off_hc_inj,
                d_off: 0,
                aux: 0,
                meta_sh_off: 0,
                meta_idx_off: 0,
                meta_w_off: 0,
            },
            hc_hs.div_ceil(64),
            b_u,
            1,
        )?;
        vk.barrier();

        self.record_hc_mix_batch(
            ws,
            b_u,
            slab,
            layer.hc_ffn_norm_f32,
            layer.hc_ffn_down,
            layer.hc_ffn_up,
            true,
            exact_fp32,
        )?;

        vk.dispatch(
            &vk.p_f32_gemv,
            &[slab, &ws.act_buf, &ws.io_buf],
            &F32GemvPush {
                rows: cfg.num_experts as u32,
                cols: hs,
                w_vec4_off: layer.router_vec4,
                x_vec4_off: ws.off_mixed / 4,
                y_f32_off: ws.io_router_f32,
            },
            cfg.num_experts as u32,
            b_u,
            1,
        )?;
        vk.dispatch(
            &vk.p_f32_gemv,
            &[slab, &ws.act_buf, &ws.io_buf],
            &F32GemvPush {
                rows: 1,
                cols: hs,
                w_vec4_off: layer.shexp_gate_inp_vec4,
                x_vec4_off: ws.off_mixed / 4,
                y_f32_off: ws.io_shdot_f32,
            },
            1,
            b_u,
            1,
        )?;
        if self.cal_dump.is_some() {
            vk.barrier_transfer();
            vk.cmd_copy(
                &ws.act_buf,
                ws.off_mixed as usize * 4,
                &ws.io_buf,
                ws.io_hidden_f32 as usize * 4,
                (b_u as usize) * (hs as usize) * 4,
            );
        } else if self.lookahead && l + 1 < cfg.num_hidden_layers {
            vk.barrier_transfer();
            let rep_tok = if exact_fp32 { 0 } else { b_u - 1 };
            vk.cmd_copy(
                &ws.act_buf,
                (ws.off_mixed + rep_tok * hs) as usize * 4,
                &ws.io_buf,
                ws.io_hidden_f32 as usize * 4,
                hs as usize * 4,
            );
        }
        Ok(())
    }
}
