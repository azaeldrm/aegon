use super::*;

impl Qwen4MoeVulkanSession {
    #[inline]
    fn dtype_uses_dp4a(vk: &VkContext, b_u: u32, dt: ExpertDType, exact_fp32: bool) -> bool {
        if !Self::use_moe_dp4a(vk, b_u, exact_fp32) {
            return false;
        }
        match dt {
            ExpertDType::Q2G64 => {
                vk.p_q2g64_gemm_dp4a.is_some() || vk.p_q2g64_gemm_dp4a_tiled.is_some()
            }
            ExpertDType::Q2G32 => {
                vk.p_q2g32_gemm_dp4a.is_some() && vk.p_q2g32_gemm_dp4a_glu.is_some()
            }
            ExpertDType::Q3G32 => {
                vk.p_q3g32_gemm_dp4a.is_some() || vk.p_q3g32_gemm_dp4a_tiled.is_some()
            }
            ExpertDType::Q4G32 => {
                vk.p_q4_gemm_dp4a.is_some() || vk.p_q4_gemm_dp4a_tiled.is_some()
            }
        }
    }

    fn dispatch_q4_expert_dp4a(
        vk: &VkContext,
        eslab: &VkBuf,
        ws: &BatchWorkspace,
        push: &Q4GemmDp4aPush,
    ) -> Result<(), String> {
        if push.batch >= 8
            && let Some(p_tiled) = &vk.p_q4_gemm_dp4a_tiled
        {
            return vk.dispatch(
                p_tiled,
                &[eslab, &ws.q_buf, &ws.m_buf, &ws.act_buf],
                push,
                push.rows.div_ceil(32).min(65535),
                push.batch.div_ceil(32),
                1,
            );
        }
        if let Some(p_dp4a) = &vk.p_q4_gemm_dp4a {
            vk.dispatch(
                p_dp4a,
                &[eslab, &ws.q_buf, &ws.m_buf, &ws.act_buf],
                push,
                push.rows.div_ceil(4).min(65535),
                push.batch.div_ceil(4),
                1,
            )
        } else if let Some(p_tiled) = &vk.p_q4_gemm_dp4a_tiled {
            vk.dispatch(
                p_tiled,
                &[eslab, &ws.q_buf, &ws.m_buf, &ws.act_buf],
                push,
                push.rows.div_ceil(32).min(65535),
                push.batch.div_ceil(32),
                1,
            )
        } else {
            Err("Q4_G32 expert DP4A pipeline unavailable".into())
        }
    }

    pub(super) fn record_moe_groups_wave(
        &self,
        ws: &BatchWorkspace,
        l: usize,
        b_u: u32,
        run_shared: bool,
        do_quant_and_gather: bool,
        n_total_assigns: u32,
        groups: &[VkExpertGroup],
        assign_tok: &[u32],
        exact_fp32: bool,
    ) -> Result<(), String> {
        let model = &self.model;
        let cfg = &model.cfg;
        let vk = &model.vk;
        let layer = &model.layers[l];
        let slab = &model.slabs[layer.slab_idx];
        let hs = cfg.hidden_size as u32;
        let sh_inter = cfg.shared_expert_intermediate_size as u32;
        let moe_inter = cfg.moe_intermediate_size as u32;
        let en = &model.expert_names[l];
        let gguf_gate_words = (en.gate_bytes / 4) as u32;
        let gguf_up_words = (en.up_bytes / 4) as u32;
        let p_gate = if en.gate_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };
        let p_up = if en.up_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };
        let p_down = if en.down_ty == GgmlType::Q4K { &vk.p_q4k_gemv } else { &vk.p_q2k_gemv };

        let mut dt_dp4a = [false; 4];
        let mut layer_any_dp4a = false;
        if en.is_aegon() {
            for &dt in &ExpertDType::ALL {
                if (en.dtype_mask & (1u8 << dt.fmt_id())) != 0 {
                    let ok = Self::dtype_uses_dp4a(vk, b_u, dt, exact_fp32);
                    dt_dp4a[dt.fmt_id() as usize] = ok;
                    layer_any_dp4a |= ok;
                }
            }
        }
        let exps_had = if en.is_aegon() { en.exps_had } else { 0 };
        let exp_in_off = if exps_had > 0 { ws.off_exp_in_rot } else { ws.off_mixed };

        if do_quant_and_gather {
            if exps_had > 0 {
                vk.cmd_fwht(
                    &ws.act_buf,
                    &ws.act_buf,
                    ws.off_mixed,
                    ws.off_exp_in_rot,
                    b_u * hs,
                    exps_had,
                )?;
                vk.barrier();
            }
            if layer_any_dp4a && n_total_assigns > 0 {
                let tot_grp = b_u * (hs / 32);
                vk.dispatch(
                    &vk.p_quant_act,
                    &[&ws.act_buf, &ws.q_buf, &ws.m_buf],
                    &QuantActPush {
                        total_groups: tot_grp,
                        x_vec4_off: exp_in_off / 4,
                        q_word_off: ws.q_trunk_u4 * 4,
                        meta_vec2_off: ws.m_trunk_v2,
                    },
                    tot_grp.div_ceil(8),
                    1,
                    1,
                )?;
                vk.barrier();
                vk.dispatch(
                    &vk.p_moe_gather_q8,
                    &[&ws.q_buf, &ws.m_buf, &ws.meta_buf, &ws.q_buf, &ws.m_buf],
                    &MoeGatherQ8Push {
                        cols: hs,
                        n_assigns: n_total_assigns,
                        src_q_off: ws.q_trunk_u4,
                        src_m_off: ws.m_trunk_v2,
                        idx_off: ws.meta_assign_tok_u32,
                        dst_q_off: ws.q_exp_in_u4,
                        dst_m_off: ws.m_exp_in_v2,
                    },
                    1,
                    n_total_assigns,
                    1,
                )?;
                vk.barrier();
            }
        }
        if run_shared {
            let sh_x = Self::prepare_trunk_batch_input(
                vk,
                ws,
                ws.off_mixed,
                hs,
                b_u,
                &[&layer.shexp_gate, &layer.shexp_up],
                exact_fp32,
            )?;
            if exact_fp32 {
                let gate = &layer.shexp_gate;
                let up = &layer.shexp_up;
                if gate.kind == up.kind {
                    let gy = b_u.div_ceil(4);
                    match gate.kind {
                        MatKind::Q4G32 => {
                            let n_groups = gate.cols >> 5;
                            let needs_gemv = vk.f16_decode
                                || (vk.use_flat_gemv
                                    && (n_groups & 63) != 0
                                    && (n_groups & 15) == 0
                                    && (gate.rows & 7) == 0);
                            if needs_gemv {
                                let x_stride_v4 = gate.cols >> 2;
                                for t in 0..b_u {
                                    vk.dispatch_q4_gemv_glu(
                                        slab,
                                        &ws.act_buf,
                                        &ws.act_buf,
                                        &Q4GemvGluPush {
                                            rows: gate.rows,
                                            cols: gate.cols,
                                            g_qs_word_off: gate.qs_word_off,
                                            g_sc_word_off: gate.sc_word_off,
                                            u_qs_word_off: up.qs_word_off,
                                            u_sc_word_off: up.sc_word_off,
                                            x_vec4_off: sh_x / 4 + t * x_stride_v4,
                                            y_f32_off: ws.off_sh_act + t * sh_inter,
                                            mode: 0,
                                        },
                                    )?;
                                }
                            } else {
                                vk.dispatch(
                                    &vk.p_q4_gemm_glu_exact,
                                    &[slab, &ws.act_buf, &ws.act_buf],
                                    &VerifyGemmGluPush {
                                        rows: gate.rows,
                                        cols: gate.cols,
                                        g_qs_word_off: gate.qs_word_off,
                                        g_sc_word_off: gate.sc_word_off,
                                        u_qs_word_off: up.qs_word_off,
                                        u_sc_word_off: up.sc_word_off,
                                        x_vec4_off: sh_x / 4,
                                        y_f32_off: ws.off_sh_act,
                                        batch: b_u,
                                        y_row_stride: sh_inter,
                                        mode: 0,
                                    },
                                    gate.rows.div_ceil(2).min(65535),
                                    gy,
                                    1,
                                )?;
                            }
                        }
                        MatKind::Q3G32 => {
                            vk.dispatch(
                                &vk.p_q3g32_gemm_glu_exact,
                                &[slab, &ws.act_buf, &ws.act_buf],
                                &Q3VerifyGemmGluPush {
                                    rows: gate.rows,
                                    cols: gate.cols,
                                    g_qs_word_off: gate.qs_word_off,
                                    g_hi1_word_off: gate.hi1_word_off,
                                    g_sc_word_off: gate.sc_word_off,
                                    u_qs_word_off: up.qs_word_off,
                                    u_hi1_word_off: up.hi1_word_off,
                                    u_sc_word_off: up.sc_word_off,
                                    x_vec4_off: sh_x / 4,
                                    y_f32_off: ws.off_sh_act,
                                    batch: b_u,
                                    y_row_stride: sh_inter,
                                    mode: 0,
                                },
                                gate.rows.div_ceil(2).min(65535),
                                gy,
                                1,
                            )?;
                        }
                        MatKind::Q2G64 => {
                            vk.dispatch(
                                &vk.p_q2g64_verify_gemm_glu,
                                &[slab, &ws.act_buf, &ws.act_buf],
                                &VerifyGemmGluPush {
                                    rows: gate.rows,
                                    cols: gate.cols,
                                    g_qs_word_off: gate.qs_word_off,
                                    g_sc_word_off: gate.sc_word_off,
                                    u_qs_word_off: up.qs_word_off,
                                    u_sc_word_off: up.sc_word_off,
                                    x_vec4_off: sh_x / 4,
                                    y_f32_off: ws.off_sh_act,
                                    batch: b_u,
                                    y_row_stride: sh_inter,
                                    mode: 0,
                                },
                                gate.rows.div_ceil(4).min(65535),
                                gy,
                                1,
                            )?;
                        }
                        MatKind::Q2G32 => {
                            vk.dispatch(
                                &vk.p_q2g32_gemm_glu,
                                &[slab, &ws.act_buf, &ws.act_buf, &ws.meta_buf],
                                &Q2g32GemmGluPush {
                                    rows: gate.rows,
                                    cols: gate.cols,
                                    g_qs_word_off: gate.qs_word_off,
                                    g_sc_word_off: gate.sc_word_off,
                                    u_qs_word_off: up.qs_word_off,
                                    u_sc_word_off: up.sc_word_off,
                                    x_vec4_off: sh_x / 4,
                                    y_f32_off: ws.off_sh_act,
                                    batch: b_u,
                                    y_row_stride: sh_inter,
                                    idx_off: 0xFFFF_FFFF,
                                },
                                gate.rows.div_ceil(2).min(65535),
                                gy,
                                1,
                            )?;
                        }
                        MatKind::Fitq => {
                            return Err("FITQ shared expert not supported in qwen4_moe_vk".into());
                        }
                    }
                } else {
                    let x_stride_v4 = gate.cols >> 2;
                    for t in 0..b_u {
                        vk.dispatch_mat_gemv_glu(
                            slab,
                            gate,
                            up,
                            &ws.act_buf,
                            &ws.act_buf,
                            sh_x / 4 + t * x_stride_v4,
                            ws.off_sh_act + t * sh_inter,
                            ws.off_sh_up + t * sh_inter,
                            0,
                        )?;
                    }
                }
            } else {
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    layer.shexp_gate,
                    sh_x,
                    &ws.act_buf,
                    ws.off_sh_gate,
                    b_u,
                    layer.shexp_gate.rows,
                    exact_fp32,
                )?;
                Self::dispatch_mat_gemm_batch(
                    vk,
                    ws,
                    slab,
                    layer.shexp_up,
                    sh_x,
                    &ws.act_buf,
                    ws.off_sh_up,
                    b_u,
                    layer.shexp_up.rows,
                    exact_fp32,
                )?;
                vk.barrier();
            }
            if vk.is_profiling() {
                vk.prof_mark("pre_w0_rot_sh");
            }
        } else if do_quant_and_gather && vk.is_profiling() {
            vk.prof_mark("pre_w0_rot_sh");
        }

        let (wave_a_start, wave_a_end, wave_needs_act_mul, wave_needs_down_q8) = if groups.is_empty() {
            (0u32, 0u32, false, false)
        } else {
            let mut a_min = u32::MAX;
            let mut a_max = 0u32;
            let mut need_mul = false;
            let mut need_q8 = false;
            for g in groups {
                a_min = a_min.min(g.a_start);
                a_max = a_max.max(g.a_start + g.m);
                if en.is_aegon() && g.m >= 2 && dt_dp4a[g.dtype.fmt_id() as usize] {
                    need_q8 = true;
                    if g.dtype != ExpertDType::Q2G32 {
                        need_mul = true;
                    }
                }
            }
            (a_min, a_max, need_mul, need_q8)
        };

        if run_shared && !exact_fp32 {
            vk.dispatch(
                &vk.p_act_mul,
                &[&ws.act_buf, &ws.act_buf, &ws.act_buf],
                &ActMulPush {
                    count: b_u * sh_inter,
                    a_off: ws.off_sh_gate,
                    b_off: ws.off_sh_up,
                    d_off: ws.off_sh_act,
                    mode: 0,
                    alpha: 1.0,
                    b_stride: 0,
                },
                (b_u * sh_inter).div_ceil(64),
                1,
                1,
            )?;
        }

        if en.is_fitq() {
            let chunk_cap = ((ws.bmax * cfg.num_experts_per_tok) / 2)
                .max(1)
                .min(ws.bmax) as u32;
            for g in groups {
                let hdr = model.weights.fitq_expert_header(l, g.eid as usize)?;
                let eslab = &self.expert_cache.slabs[g.slab_idx];
                let base_w = (g.byte_off / 4) as u32;
                let mut c0 = 0u32;
                while c0 < g.m {
                    let cm = (g.m - c0).min(chunk_cap);
                    let a0 = g.a_start + c0;
                    if hdr.gu_rot_in > 1 {
                        let nb = cm * (hs / hdr.gu_rot_in);
                        vk.dispatch(
                            &vk.p_fitq_fwht,
                            &[&ws.act_buf, &ws.act_buf, eslab, &ws.meta_buf],
                            &FitqFwhtPush {
                                total_blocks: nb,
                                block_size: hdr.gu_rot_in,
                                vec_len: hs,
                                x_f32_off: ws.off_mixed,
                                y_f32_off: ws.off_exp_in_rot,
                                signs_word_off: base_w + hdr.gu_in_signs_off_w,
                                idx_off: ws.meta_assign_tok_u32 + a0,
                                mode: 1,
                                batch: cm,
                            },
                            nb,
                            1,
                            1,
                        )?;
                        vk.barrier();
                        vk.dispatch(
                            &vk.p_fitq_gemm,
                            &[eslab, &ws.act_buf, &ws.act_buf],
                            &FitqGemmPush {
                                rows: 2 * moe_inter,
                                cols: hs,
                                streams_word_off: base_w + hdr.gu_streams_off_w,
                                srow_word_off: base_w + hdr.gu_srow_off_w,
                                code_id: hdr.gu_code_id,
                                unit_bits: hdr.gu_unit_bits,
                                x_f32_off: ws.off_exp_in_rot,
                                y_f32_off: ws.off_exp_gate,
                                batch: cm,
                                y_row_stride: 2 * moe_inter,
                                x_row_stride: hs,
                            },
                            (2 * moe_inter).div_ceil(16),
                            cm,
                            1,
                        )?;
                    } else {
                        for r in 0..cm {
                            let tok = assign_tok[(a0 + r) as usize];
                            vk.dispatch(
                                &vk.p_fitq_gemm,
                                &[eslab, &ws.act_buf, &ws.act_buf],
                                &FitqGemmPush {
                                    rows: 2 * moe_inter,
                                    cols: hs,
                                    streams_word_off: base_w + hdr.gu_streams_off_w,
                                    srow_word_off: base_w + hdr.gu_srow_off_w,
                                    code_id: hdr.gu_code_id,
                                    unit_bits: hdr.gu_unit_bits,
                                    x_f32_off: ws.off_mixed + tok * hs,
                                    y_f32_off: ws.off_exp_gate + r * 2 * moe_inter,
                                    batch: 1,
                                    y_row_stride: 2 * moe_inter,
                                    x_row_stride: hs,
                                },
                                (2 * moe_inter).div_ceil(16),
                                1,
                                1,
                            )?;
                        }
                    }
                    vk.barrier();
                    if hdr.gu_rot_out > 1 {
                        let nb = cm * ((2 * moe_inter) / hdr.gu_rot_out);
                        vk.dispatch(
                            &vk.p_fitq_fwht,
                            &[&ws.act_buf, &ws.act_buf, eslab, &ws.meta_buf],
                            &FitqFwhtPush {
                                total_blocks: nb,
                                block_size: hdr.gu_rot_out,
                                vec_len: 2 * moe_inter,
                                x_f32_off: ws.off_exp_gate,
                                y_f32_off: ws.off_exp_gate,
                                signs_word_off: base_w + hdr.gu_out_signs_off_w,
                                idx_off: 0xFFFF_FFFF,
                                mode: 2,
                                batch: cm,
                            },
                            nb,
                            1,
                            1,
                        )?;
                        vk.barrier();
                    }
                    for r in 0..cm {
                        let gu_off = ws.off_exp_gate + r * 2 * moe_inter;
                        vk.dispatch(
                            &vk.p_act_mul,
                            &[&ws.act_buf, &ws.act_buf, &ws.act_buf],
                            &ActMulPush {
                                count: moe_inter,
                                a_off: gu_off,
                                b_off: gu_off + moe_inter,
                                d_off: ws.off_exp_act + (a0 + r) * moe_inter,
                                mode: 0,
                                alpha: 1.0,
                                b_stride: 0,
                            },
                            moe_inter.div_ceil(64),
                            1,
                            1,
                        )?;
                    }
                    vk.barrier();
                    c0 += cm;
                }
            }
        } else if en.is_aegon() {
            for &dt in &ExpertDType::ALL {
                if (en.dtype_mask & (1u8 << dt.fmt_id())) == 0 {
                    continue;
                }
                let lay = &model.expert_layouts[dt.fmt_id() as usize];
                let use_dp4a = dt_dp4a[dt.fmt_id() as usize];
                for g in groups {
                    if g.dtype != dt {
                        continue;
                    }
                    let eslab = &self.expert_cache.slabs[g.slab_idx];
                    let base_w = (g.byte_off / 4) as u32;
                    match dt {
                        ExpertDType::Q2G64 => {
                            if g.m >= 2 && use_dp4a {
                                vk.cmd_q2g64_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    exp_in_off / 4,
                                    &Q2GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w,
                                        sc_word_off: base_w + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_gate + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                                vk.cmd_q2g64_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    exp_in_off / 4,
                                    &Q2GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w + lay.gate_words,
                                        sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_up + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                            } else {
                                vk.dispatch(
                                    &vk.p_q2g64_moe_gemm_glu,
                                    &[eslab, &ws.act_buf, &ws.act_buf, &ws.meta_buf],
                                    &Q2g32GemmGluPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        g_qs_word_off: base_w,
                                        g_sc_word_off: base_w + lay.gate_sc_words,
                                        u_qs_word_off: base_w + lay.gate_words,
                                        u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        x_vec4_off: exp_in_off / 4,
                                        y_f32_off: ws.off_exp_act + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                        idx_off: ws.meta_assign_tok_u32 + g.a_start,
                                    },
                                    moe_inter.div_ceil(4).min(65535),
                                    g.m,
                                    1,
                                )?;
                            }
                        }
                        ExpertDType::Q2G32 => {
                            if g.m >= 2 && use_dp4a {
                                vk.cmd_q2g32_gemm_dp4a_glu(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    exp_in_off / 4,
                                    &Q2g32GemmDp4aGluPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        g_qs_word_off: base_w,
                                        g_sc_word_off: base_w + lay.gate_sc_words,
                                        u_qs_word_off: base_w + lay.gate_words,
                                        u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_act + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                            } else if g.m >= 2 {
                                vk.dispatch(
                                    &vk.p_q2g32_gemm_glu,
                                    &[eslab, &ws.act_buf, &ws.act_buf, &ws.meta_buf],
                                    &Q2g32GemmGluPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        g_qs_word_off: base_w,
                                        g_sc_word_off: base_w + lay.gate_sc_words,
                                        u_qs_word_off: base_w + lay.gate_words,
                                        u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        x_vec4_off: exp_in_off / 4,
                                        y_f32_off: ws.off_exp_act + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                        idx_off: ws.meta_assign_tok_u32 + g.a_start,
                                    },
                                    moe_inter.div_ceil(2).min(65535),
                                    g.m.div_ceil(4),
                                    1,
                                )?;
                            } else {
                                for a in g.a_start..g.a_start + g.m {
                                    let tok = assign_tok[a as usize];
                                    vk.cmd_q2g32_gemv_glu(
                                        eslab,
                                        &ws.act_buf,
                                        &ws.act_buf,
                                        &Q2g32GemvGluPush {
                                            rows: moe_inter,
                                            cols: hs,
                                            g_qs_word_off: base_w,
                                            g_sc_word_off: base_w + lay.gate_sc_words,
                                            u_qs_word_off: base_w + lay.gate_words,
                                            u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                            x_vec4_off: (exp_in_off + tok * hs) / 4,
                                            y_f32_off: ws.off_exp_act + a * moe_inter,
                                            mode: 0,
                                        },
                                    )?;
                                }
                            }
                        }
                        ExpertDType::Q3G32 => {
                            if g.m >= 2 && use_dp4a {
                                vk.cmd_q3g32_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    exp_in_off / 4,
                                    &Q3g32GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w,
                                        hi1_word_off: base_w + lay.gate_hi1_words,
                                        sc_word_off: base_w + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_gate + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                                vk.cmd_q3g32_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    exp_in_off / 4,
                                    &Q3g32GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w + lay.gate_words,
                                        hi1_word_off: base_w + lay.gate_words + lay.gate_hi1_words,
                                        sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_up + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                            } else {
                                vk.dispatch(
                                    &vk.p_q3g32_moe_gemm_glu,
                                    &[eslab, &ws.act_buf, &ws.act_buf, &ws.meta_buf],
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
                                        y_f32_off: ws.off_exp_act + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                        idx_off: ws.meta_assign_tok_u32 + g.a_start,
                                    },
                                    moe_inter.div_ceil(4).min(65535),
                                    g.m,
                                    1,
                                )?;
                            }
                        }
                        ExpertDType::Q4G32 => {
                            if g.m >= 2 && use_dp4a {
                                Self::dispatch_q4_expert_dp4a(
                                    vk,
                                    eslab,
                                    ws,
                                    &Q4GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w,
                                        sc_word_off: base_w + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_gate + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                                Self::dispatch_q4_expert_dp4a(
                                    vk,
                                    eslab,
                                    ws,
                                    &Q4GemmDp4aPush {
                                        rows: moe_inter,
                                        cols: hs,
                                        qs_word_off: base_w + lay.gate_words,
                                        sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                        q_uvec4_off: ws.q_exp_in_u4 + g.a_start * (hs / 16),
                                        meta_vec2_off: ws.m_exp_in_v2 + g.a_start * (hs / 32),
                                        y_f32_off: ws.off_exp_up + g.a_start * moe_inter,
                                        batch: g.m,
                                        y_row_stride: moe_inter,
                                    },
                                )?;
                            } else {
                                for a in g.a_start..g.a_start + g.m {
                                    let tok = assign_tok[a as usize];
                                    vk.dispatch_q4_gemv_glu(
                                        eslab,
                                        &ws.act_buf,
                                        &ws.act_buf,
                                        &Q4GemvGluPush {
                                            rows: moe_inter,
                                            cols: hs,
                                            g_qs_word_off: base_w,
                                            g_sc_word_off: base_w + lay.gate_sc_words,
                                            u_qs_word_off: base_w + lay.gate_words,
                                            u_sc_word_off: base_w + lay.gate_words + lay.gate_sc_words,
                                            x_vec4_off: (exp_in_off + tok * hs) / 4,
                                            y_f32_off: ws.off_exp_act + a * moe_inter,
                                            mode: 0,
                                        },
                                    )?;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for g in groups {
                let eslab = &self.expert_cache.slabs[g.slab_idx];
                let base_w = (g.byte_off / 4) as u32;
                for a in g.a_start..g.a_start + g.m {
                    let tok = assign_tok[a as usize];
                    vk.dispatch(
                        p_gate,
                        &[eslab, &ws.act_buf, &ws.act_buf],
                        &Q2kGemvPush {
                            rows: moe_inter,
                            cols: hs,
                            w_word_off: base_w,
                            x_f32_off: ws.off_mixed + tok * hs,
                            y_f32_off: ws.off_exp_gate + a * moe_inter,
                            alpha: 1.0,
                        },
                        moe_inter.div_ceil(4),
                        1,
                        1,
                    )?;
                    vk.dispatch(
                        p_up,
                        &[eslab, &ws.act_buf, &ws.act_buf],
                        &Q2kGemvPush {
                            rows: moe_inter,
                            cols: hs,
                            w_word_off: base_w + gguf_gate_words,
                            x_f32_off: ws.off_mixed + tok * hs,
                            y_f32_off: ws.off_exp_up + a * moe_inter,
                            alpha: 1.0,
                        },
                        moe_inter.div_ceil(4),
                        1,
                        1,
                    )?;
                }
            }
        }
        if run_shared || !groups.is_empty() {
            vk.barrier();
            if vk.is_profiling() {
                vk.prof_mark(if l < 22 { "pre_w1_lo" } else { "pre_w1_hi" });
            }
        }

        let sh_down_x = if run_shared {
            Self::prepare_trunk_batch_input(
                vk,
                ws,
                ws.off_sh_act,
                sh_inter,
                b_u,
                &[&layer.shexp_down],
                exact_fp32,
            )?
        } else {
            ws.off_sh_act
        };
        let mut need_mid_barrier = false;
        if en.is_fitq() {
            need_mid_barrier = false;
        } else if en.is_aegon() {
            if wave_needs_act_mul {
                let mut run_start = 0u32;
                let mut run_end = 0u32;
                for g in groups {
                    let needs = g.m >= 2
                        && dt_dp4a[g.dtype.fmt_id() as usize]
                        && g.dtype != ExpertDType::Q2G32;
                    if needs {
                        if run_end > run_start && g.a_start == run_end {
                            run_end = g.a_start + g.m;
                        } else {
                            if run_end > run_start {
                                let cnt = (run_end - run_start) * moe_inter;
                                vk.dispatch(
                                    &vk.p_act_mul,
                                    &[&ws.act_buf, &ws.act_buf, &ws.act_buf],
                                    &ActMulPush {
                                        count: cnt,
                                        a_off: ws.off_exp_gate + run_start * moe_inter,
                                        b_off: ws.off_exp_up + run_start * moe_inter,
                                        d_off: ws.off_exp_act + run_start * moe_inter,
                                        mode: 0,
                                        alpha: 1.0,
                                        b_stride: 0,
                                    },
                                    cnt.div_ceil(64),
                                    1,
                                    1,
                                )?;
                            }
                            run_start = g.a_start;
                            run_end = g.a_start + g.m;
                        }
                    }
                }
                if run_end > run_start {
                    let cnt = (run_end - run_start) * moe_inter;
                    vk.dispatch(
                        &vk.p_act_mul,
                        &[&ws.act_buf, &ws.act_buf, &ws.act_buf],
                        &ActMulPush {
                            count: cnt,
                            a_off: ws.off_exp_gate + run_start * moe_inter,
                            b_off: ws.off_exp_up + run_start * moe_inter,
                            d_off: ws.off_exp_act + run_start * moe_inter,
                            mode: 0,
                            alpha: 1.0,
                            b_stride: 0,
                        },
                        cnt.div_ceil(64),
                        1,
                        1,
                    )?;
                }
                vk.barrier();
            }
            if exps_had > 0 && wave_a_end > wave_a_start {
                let n_wave_a = wave_a_end - wave_a_start;
                let a_off = ws.off_exp_act + wave_a_start * moe_inter;
                vk.cmd_fwht(&ws.act_buf, &ws.act_buf, a_off, a_off, n_wave_a * moe_inter, exps_had)?;
                vk.barrier();
            }
            if wave_needs_down_q8 && wave_a_end > wave_a_start {
                let n_wave_a = wave_a_end - wave_a_start;
                let tot_grp = n_wave_a * (moe_inter / 32);
                vk.dispatch(
                    &vk.p_quant_act,
                    &[&ws.act_buf, &ws.q_buf, &ws.m_buf],
                    &QuantActPush {
                        total_groups: tot_grp,
                        x_vec4_off: (ws.off_exp_act + wave_a_start * moe_inter) / 4,
                        q_word_off: ws.q_exp_act_u4 * 4,
                        meta_vec2_off: ws.m_exp_act_v2,
                    },
                    tot_grp.div_ceil(8),
                    1,
                    1,
                )?;
                need_mid_barrier = true;
            }
        } else if wave_a_end > wave_a_start {
            let cnt = (wave_a_end - wave_a_start) * moe_inter;
            vk.dispatch(
                &vk.p_act_mul,
                &[&ws.act_buf, &ws.act_buf, &ws.act_buf],
                &ActMulPush {
                    count: cnt,
                    a_off: ws.off_exp_gate + wave_a_start * moe_inter,
                    b_off: ws.off_exp_up + wave_a_start * moe_inter,
                    d_off: ws.off_exp_act + wave_a_start * moe_inter,
                    mode: 0,
                    alpha: 1.0,
                    b_stride: 0,
                },
                cnt.div_ceil(64),
                1,
                1,
            )?;
            need_mid_barrier = true;
        }
        if need_mid_barrier {
            vk.barrier();
        }
        if vk.is_profiling() {
            vk.prof_mark("pre_w15_fwht");
        }

        if run_shared {
            Self::dispatch_mat_gemm_batch(
                vk,
                ws,
                slab,
                layer.shexp_down,
                sh_down_x,
                &ws.act_buf,
                ws.off_moe_acc,
                b_u,
                layer.shexp_down.rows,
                exact_fp32,
            )?;
        }
        if en.is_fitq() {
            for g in groups {
                let hdr = model.weights.fitq_expert_header(l, g.eid as usize)?;
                let eslab = &self.expert_cache.slabs[g.slab_idx];
                let base_w = (g.byte_off / 4) as u32;
                let act_off = ws.off_exp_act + g.a_start * moe_inter;
                let down_off = ws.off_exp_down + g.a_start * hs;
                if hdr.dn_rot_in > 1 {
                    let nb = g.m * (moe_inter / hdr.dn_rot_in);
                    vk.dispatch(
                        &vk.p_fitq_fwht,
                        &[&ws.act_buf, &ws.act_buf, eslab, &ws.meta_buf],
                        &FitqFwhtPush {
                            total_blocks: nb,
                            block_size: hdr.dn_rot_in,
                            vec_len: moe_inter,
                            x_f32_off: act_off,
                            y_f32_off: act_off,
                            signs_word_off: base_w + hdr.dn_in_signs_off_w,
                            idx_off: 0xFFFF_FFFF,
                            mode: 1,
                            batch: g.m,
                        },
                        nb,
                        1,
                        1,
                    )?;
                    vk.barrier();
                }
                vk.dispatch(
                    &vk.p_fitq_gemm,
                    &[eslab, &ws.act_buf, &ws.act_buf],
                    &FitqGemmPush {
                        rows: hs,
                        cols: moe_inter,
                        streams_word_off: base_w + hdr.dn_streams_off_w,
                        srow_word_off: base_w + hdr.dn_srow_off_w,
                        code_id: hdr.dn_code_id,
                        unit_bits: hdr.dn_unit_bits,
                        x_f32_off: act_off,
                        y_f32_off: down_off,
                        batch: g.m,
                        y_row_stride: hs,
                        x_row_stride: moe_inter,
                    },
                    hs.div_ceil(16),
                    g.m,
                    1,
                )?;
                if hdr.dn_rot_out > 1 {
                    vk.barrier();
                    let nb = g.m * (hs / hdr.dn_rot_out);
                    vk.dispatch(
                        &vk.p_fitq_fwht,
                        &[&ws.act_buf, &ws.act_buf, eslab, &ws.meta_buf],
                        &FitqFwhtPush {
                            total_blocks: nb,
                            block_size: hdr.dn_rot_out,
                            vec_len: hs,
                            x_f32_off: down_off,
                            y_f32_off: down_off,
                            signs_word_off: base_w + hdr.dn_out_signs_off_w,
                            idx_off: 0xFFFF_FFFF,
                            mode: 2,
                            batch: g.m,
                        },
                        nb,
                        1,
                        1,
                    )?;
                }
            }
        } else if en.is_aegon() {
            for &dt in &ExpertDType::ALL {
                if (en.dtype_mask & (1u8 << dt.fmt_id())) == 0 {
                    continue;
                }
                let lay = &model.expert_layouts[dt.fmt_id() as usize];
                let use_dp4a = dt_dp4a[dt.fmt_id() as usize];
                for g in groups {
                    if g.dtype != dt {
                        continue;
                    }
                    let eslab = &self.expert_cache.slabs[g.slab_idx];
                    let base_w = (g.byte_off / 4) as u32;
                    let d_base = base_w + lay.gate_words + lay.up_words;
                    match dt {
                        ExpertDType::Q2G64 => {
                            if g.m >= 2 && use_dp4a {
                                let rel_a = g.a_start - wave_a_start;
                                vk.cmd_q2g64_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                    &Q2GemmDp4aPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        q_uvec4_off: ws.q_exp_act_u4 + rel_a * (moe_inter / 16),
                                        meta_vec2_off: ws.m_exp_act_v2 + rel_a * (moe_inter / 32),
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                )?;
                            } else if g.m >= 2 {
                                vk.dispatch(
                                    &vk.p_q2g64_moe_gemm,
                                    &[eslab, &ws.act_buf, &ws.act_buf],
                                    &Q2g32GemmPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        x_vec4_off: (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                    hs.div_ceil(16).min(65535),
                                    g.m.div_ceil(4),
                                    1,
                                )?;
                            } else {
                                let a = g.a_start;
                                vk.dispatch(
                                    &vk.p_q2g64_moe_gemv,
                                    &[eslab, &ws.act_buf, &ws.act_buf],
                                    &Q2g32GemvPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        x_vec4_off: (ws.off_exp_act + a * moe_inter) / 4,
                                        y_f32_off: ws.off_exp_down + a * hs,
                                        alpha: 1.0,
                                        add_to_y: 0,
                                    },
                                    hs.div_ceil(16).min(65535),
                                    1,
                                    1,
                                )?;
                            }
                        }
                        ExpertDType::Q2G32 => {
                            if g.m >= 2 && use_dp4a {
                                let rel_a = g.a_start - wave_a_start;
                                vk.cmd_q2g32_gemm_dp4a(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                    &Q2g32GemmDp4aPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        q_uvec4_off: ws.q_exp_act_u4 + rel_a * (moe_inter / 16),
                                        meta_vec2_off: ws.m_exp_act_v2 + rel_a * (moe_inter / 32),
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                )?;
                            } else if g.m >= 2 {
                                vk.dispatch(
                                    &vk.p_q2g32_gemm,
                                    &[eslab, &ws.act_buf, &ws.act_buf],
                                    &Q2g32GemmPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        x_vec4_off: (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                    hs.div_ceil(16).min(65535),
                                    g.m.div_ceil(4),
                                    1,
                                )?;
                            } else {
                                for a in g.a_start..g.a_start + g.m {
                                    vk.cmd_q2g32_gemv(
                                        eslab,
                                        &ws.act_buf,
                                        &ws.act_buf,
                                        &Q2g32GemvPush {
                                            rows: hs,
                                            cols: moe_inter,
                                            qs_word_off: d_base,
                                            sc_word_off: d_base + lay.down_sc_words,
                                            x_vec4_off: (ws.off_exp_act + a * moe_inter) / 4,
                                            y_f32_off: ws.off_exp_down + a * hs,
                                            alpha: 1.0,
                                            add_to_y: 0,
                                        },
                                    )?;
                                }
                            }
                        }
                        ExpertDType::Q3G32 => {
                            if g.m >= 2 && use_dp4a {
                                let rel_a = g.a_start - wave_a_start;
                                vk.cmd_q3g32_gemm_dp4a_tiled(
                                    eslab,
                                    &ws.act_buf,
                                    &ws.q_buf,
                                    &ws.m_buf,
                                    &ws.act_buf,
                                    (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                    &Q3g32GemmDp4aPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        hi1_word_off: d_base + lay.down_hi1_words,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        q_uvec4_off: ws.q_exp_act_u4 + rel_a * (moe_inter / 16),
                                        meta_vec2_off: ws.m_exp_act_v2 + rel_a * (moe_inter / 32),
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                )?;
                            } else if g.m >= 2 {
                                vk.dispatch(
                                    &vk.p_q3g32_moe_gemm,
                                    &[eslab, &ws.act_buf, &ws.act_buf],
                                    &Q3g32GemmPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        hi1_word_off: d_base + lay.down_hi1_words,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        x_vec4_off: (ws.off_exp_act + g.a_start * moe_inter) / 4,
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                    hs.div_ceil(16).min(65535),
                                    g.m.div_ceil(4),
                                    1,
                                )?;
                            } else {
                                let a = g.a_start;
                                vk.dispatch(
                                    &vk.p_q3g32_moe_gemv,
                                    &[eslab, &ws.act_buf, &ws.act_buf],
                                    &Q3g32GemvPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        hi1_word_off: d_base + lay.down_hi1_words,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        x_vec4_off: (ws.off_exp_act + a * moe_inter) / 4,
                                        y_f32_off: ws.off_exp_down + a * hs,
                                        alpha: 1.0,
                                        add_to_y: 0,
                                    },
                                    hs.div_ceil(16).min(65535),
                                    1,
                                    1,
                                )?;
                            }
                        }
                        ExpertDType::Q4G32 => {
                            if g.m >= 2 && use_dp4a {
                                let rel_a = g.a_start - wave_a_start;
                                Self::dispatch_q4_expert_dp4a(
                                    vk,
                                    eslab,
                                    ws,
                                    &Q4GemmDp4aPush {
                                        rows: hs,
                                        cols: moe_inter,
                                        qs_word_off: d_base,
                                        sc_word_off: d_base + lay.down_sc_words,
                                        q_uvec4_off: ws.q_exp_act_u4 + rel_a * (moe_inter / 16),
                                        meta_vec2_off: ws.m_exp_act_v2 + rel_a * (moe_inter / 32),
                                        y_f32_off: ws.off_exp_down + g.a_start * hs,
                                        batch: g.m,
                                        y_row_stride: hs,
                                    },
                                )?;
                            } else {
                                for a in g.a_start..g.a_start + g.m {
                                    vk.dispatch_q4_gemv(
                                        eslab,
                                        &ws.act_buf,
                                        &ws.act_buf,
                                        &Q4GemvPush {
                                            rows: hs,
                                            cols: moe_inter,
                                            qs_word_off: d_base,
                                            sc_word_off: d_base + lay.down_sc_words,
                                            x_vec4_off: (ws.off_exp_act + a * moe_inter) / 4,
                                            y_f32_off: ws.off_exp_down + a * hs,
                                            alpha: 1.0,
                                            add_to_y: 0,
                                        },
                                    )?;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for g in groups {
                let eslab = &self.expert_cache.slabs[g.slab_idx];
                let base_w = (g.byte_off / 4) as u32;
                let d_base = base_w + gguf_gate_words + gguf_up_words;
                for a in g.a_start..g.a_start + g.m {
                    vk.dispatch(
                        p_down,
                        &[eslab, &ws.act_buf, &ws.act_buf],
                        &Q2kGemvPush {
                            rows: hs,
                            cols: moe_inter,
                            w_word_off: d_base,
                            x_f32_off: ws.off_exp_act + a * moe_inter,
                            y_f32_off: ws.off_exp_down + a * hs,
                            alpha: 1.0,
                        },
                        hs.div_ceil(4),
                        1,
                        1,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn record_moe_epilogue_and_next(
        &self,
        ws: &BatchWorkspace,
        l: usize,
        pos0: usize,
        b_u: u32,
        logits_mode: LogitsMode,
        snap_bufs: Option<&[VkBuf]>,
        exact_fp32: bool,
        aux_dst: Option<&VkBuf>,
        aux_host_dst: Option<&VkBuf>,
    ) -> Result<bool, String> {
        let model = &self.model;
        let cfg = &model.cfg;
        let vk = &model.vk;
        let hs = cfg.hidden_size as u32;
        let hc = cfg.hc_count as u32;
        let hc_hs = cfg.hc_hidden_size() as u32;
        let top_k = cfg.num_experts_per_tok as u32;

        vk.dispatch(
            &vk.p_hc_ops_batch,
            &[&ws.act_buf, &ws.meta_buf],
            &HcOpsBatchPush {
                mode: 5,
                hs,
                hc,
                lr: top_k,
                a_off: ws.off_moe_acc,
                b_off: ws.off_exp_down,
                c_off: ws.off_hc_inj,
                d_off: ws.off_h_streams,
                aux: 0,
                meta_sh_off: ws.meta_sh_u32,
                meta_idx_off: ws.meta_tok_idx_u32,
                meta_w_off: ws.meta_tok_w_u32,
            },
            hs.div_ceil(64),
            b_u,
            1,
        )?;
        vk.barrier();

        let can_fuse_next =
            (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
        if can_fuse_next {
            self.record_layer_trunk_batch(ws, l + 1, pos0, b_u, snap_bufs, exact_fp32, aux_dst)?;
            Ok(true)
        } else if l + 1 < cfg.num_hidden_layers {
            vk.barrier_transfer();
            vk.cmd_copy(
                &ws.act_buf,
                ws.off_h_streams as usize * 4,
                &ws.io_buf,
                ws.io_h_streams_f32 as usize * 4,
                (b_u as usize) * (hc_hs as usize) * 4,
            );
            Ok(false)
        } else {
            let final_slot = self.aux_layer_slot.get(cfg.num_hidden_layers).copied().flatten();
            let tap_final = final_slot.is_some() && aux_dst.is_some();
            match logits_mode {
                LogitsMode::None => {
                    if let (Some(dst), Some(slot)) = (aux_dst, final_slot) {
                        self.record_hc_mix_batch(
                            ws,
                            b_u,
                            &model.lm_slab,
                            model.output_hc_norm_f32,
                            model.output_hc_down,
                            model.output_hc_up,
                            false,
                            exact_fp32,
                        )?;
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
                }
                LogitsMode::LastOnly => {
                    let lm_src = if tap_final {
                        let dst = aux_dst.unwrap();
                        let slot = final_slot.unwrap();
                        self.record_hc_mix_batch(
                            ws,
                            b_u,
                            &model.lm_slab,
                            model.output_hc_norm_f32,
                            model.output_hc_down,
                            model.output_hc_up,
                            false,
                            exact_fp32,
                        )?;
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
                        ws.off_mixed + (b_u - 1) * hs
                    } else {
                        let last_h = ws.off_h_streams + (b_u - 1) * hc_hs;
                        self.record_single_hc_mix_on(
                            ws,
                            last_h,
                            &model.lm_slab,
                            model.output_hc_norm_f32,
                            model.output_hc_down,
                            model.output_hc_up,
                        )?;
                        ws.off_mixed
                    };
                    let lm_had = model.lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
                    let lm_x = if lm_had > 0 {
                        vk.cmd_fwht(&ws.act_buf, &ws.act_buf, lm_src, ws.off_rot, hs, lm_had)?;
                        vk.barrier();
                        ws.off_rot
                    } else {
                        lm_src
                    };
                    for chunk in &model.lm_chunks {
                        vk.dispatch_mat_gemv(
                            &chunk.slab,
                            &chunk.mat,
                            None,
                            &ws.act_buf,
                            &self.io_buf,
                            lm_x / 4,
                            self.io_logits_f32 + chunk.row_start,
                            1.0,
                            0,
                        )?;
                    }
                }
                LogitsMode::All => {
                    self.record_hc_mix_batch(
                        ws,
                        b_u,
                        &model.lm_slab,
                        model.output_hc_norm_f32,
                        model.output_hc_down,
                        model.output_hc_up,
                        false,
                        exact_fp32,
                    )?;
                    if let (Some(dst), Some(slot)) = (aux_dst, final_slot) {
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
                    let lm_mats: Vec<&MatSlice> = model.lm_chunks.iter().map(|c| &c.mat).collect();
                    let lm_x = Self::prepare_trunk_batch_input(vk, ws, ws.off_mixed, hs, b_u, &lm_mats, exact_fp32)?;
                    for chunk in &model.lm_chunks {
                        Self::dispatch_mat_gemm_batch(
                            vk,
                            ws,
                            &chunk.slab,
                            chunk.mat,
                            lm_x,
                            &ws.io_buf,
                            ws.io_logits_f32 + chunk.row_start,
                            b_u,
                            cfg.vocab_size as u32,
                            exact_fp32,
                        )?;
                    }
                }
            }
            if let (Some(dst), Some(host_dst)) = (aux_dst, aux_host_dst) {
                vk.barrier_transfer();
                vk.cmd_copy(
                    dst,
                    0,
                    host_dst,
                    0,
                    (b_u as usize) * self.aux_layers.len() * (hs as usize) * 4,
                );
            }
            Ok(false)
        }
    }
}
