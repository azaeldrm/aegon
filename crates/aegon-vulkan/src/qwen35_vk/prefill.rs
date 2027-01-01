use super::*;

#[allow(clippy::too_many_arguments)]
fn dispatch_dense_proj_batch(
    vk: &VkContext,
    slab: &VkBuf,
    mat: &MatSlice,
    act_buf: &VkBuf,
    q_buf: &VkBuf,
    m_buf: &VkBuf,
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
        vk.dispatch_mat_gemm(
            slab,
            mat,
            None,
            act_buf,
            q_buf,
            m_buf,
            act_buf,
            x_off,
            y_off,
            batch,
            mat.rows,
        )
    }
}

impl Qwen35VulkanSession {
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
            return Ok(());
        }
        if self.pos.saturating_add(total) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let n_aux = self.aux_layers.len();
        if aux_sink.is_some() && n_aux == 0 {
            return Err("prefill_spans_with_aux called without set_aux_hidden_layers".into());
        }
        self.wait_prewarm_if_pending();
        let _prewarm_guard = self
            .bounded_moe
            .as_mut()
            .map(|bs| bs.expert_cache.enter_foreground());
        let sink_prefers_dev = aux_sink.as_ref().is_some_and(|s| s.prefers_device_buffer());
        let rope0 = self.next_rope_pos()?;
        let (rows, next_rope) = flatten_spans(spans, rope0, true);
        let keep_n = self.prefill_hidden_window.min(rows.len());
        let win_start_idx = rows.len() - keep_n;
        if keep_n > 0 {
            self.prefill_hidden_buf.resize(keep_n * hs, 0.0);
            self.prefill_hidden_first_pos = self.pos + win_start_idx;
        } else {
            self.prefill_hidden_buf.clear();
            self.prefill_hidden_first_pos = 0;
        }
        if rows.len() <= 2 {
            for (i, inp) in rows.iter().enumerate() {
                let pos_before = self.pos;
                let in_win = i >= win_start_idx;
                let mode = if i + 1 == rows.len() || in_win {
                    Qwen35OutMode::FullLogitsSingle
                } else {
                    Qwen35OutMode::NoLogits
                };
                self.run_forward_rows_impl(
                    &[inp.row],
                    inp.rope,
                    mode,
                    false,
                    aux_sink.is_some() && !sink_prefers_dev,
                )?;
                if let Some(sink) = aux_sink.as_deref_mut() {
                    if sink_prefers_dev {
                        let dev = self.aux_verify_dev.as_ref().expect("aux verify dev buffer");
                        sink.on_aux_chunk(
                            pos_before,
                            1,
                            AuxHiddenChunk::DeviceBuffer {
                                handle: dev.buffer,
                                byte_offset: 0,
                                dtype: AuxHiddenDtype::F32,
                            },
                        )?;
                    } else {
                        let aux_slice = &self.aux_verify_host[..n_aux * hs];
                        sink.on_aux_chunk(pos_before, 1, AuxHiddenChunk::HostF32(aux_slice))?;
                    }
                }
                if in_win {
                    let dst_idx = i - win_start_idx;
                    self.prefill_hidden_buf[dst_idx * hs..(dst_idx + 1) * hs]
                        .copy_from_slice(&self.verify_hidden_buf[..hs]);
                }
            }
            self.rope_delta = next_rope as i64 - self.pos as i64;
            return Ok(());
        }
        let m = Arc::clone(&self.model);
        let cfg = &m.cfg;
        let vk = &m.vk;
        let hs_u = hs as u32;
        let inter = cfg.intermediate_size;
        let inter_u = inter as u32;
        let qkv_dim = cfg.ssm_qkv_dim();
        let qkv_u = qkv_dim as u32;
        let inner = cfg.ssm_inner_size;
        let qk_u = (cfg.ssm_num_k_heads * cfg.ssm_state_size) as u32;
        let n_vh = cfg.ssm_num_v_heads as u32;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let kv_u = kv_dim as u32;
        let eps = cfg.rms_norm_eps;

        let is_bounded_moe = m.moe_mode == Qwen35MoeMode::AegonBounded;
        let env_override = std::env::var("AEGON_VK_PREFILL_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        let mut batch_cap = qwen35_vk_prefill_batch_size(cfg, is_bounded_moe, env_override);
        if aux_sink.is_some() {
            batch_cap = batch_cap.min(64);
        }
        let bmax = rows.len().min(batch_cap);
        let moe_shared_inter = cfg.moe.as_ref().map(|x| x.shared_intermediate).unwrap_or(0);
        let mlp_inter = inter.max(moe_shared_inter);
        let has_shortconv = m.layers.iter().any(|l| matches!(l.spec, VkLayerSpec::ShortConv { .. }));
        let has_head_gate = cfg.conv_mix.as_ref().is_some_and(|cm| cm.head_gate);
        let align16 = |x: u32| -> u32 { (x + 15) & !15 };
        let mut cur = 0u32;
        let b_h = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_norm = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_qkv = cur; cur = align16(cur + (bmax * qkv_dim.max(cfg.attn_q_rows()).max(if has_shortconv { 3 * hs } else { 0 })) as u32);
        let b_conv = cur; cur = align16(cur + (bmax * qkv_dim.max(q_dim)) as u32);
        let b_z = cur; cur = align16(cur + (bmax * inner.max(if cfg.gated_attention { q_dim } else { 0 }).max(if has_head_gate { cfg.num_attention_heads } else { 0 })) as u32);
        let b_alpha = cur; cur = align16(cur + (bmax * cfg.ssm_num_v_heads) as u32);
        let b_beta = cur; cur = align16(cur + (bmax * cfg.ssm_num_v_heads) as u32);
        let b_k = cur; cur = align16(cur + (bmax * kv_dim) as u32);
        let b_v = cur; cur = align16(cur + (bmax * kv_dim) as u32);
        let b_attn = cur; cur = align16(cur + (bmax * q_dim.max(inner).max(if has_shortconv { hs } else { 0 })) as u32);
        let b_o = cur; cur = align16(cur + (bmax * hs) as u32);
        let b_gate = cur; cur = align16(cur + (bmax * mlp_inter) as u32);
        let b_up = cur; cur = align16(cur + (bmax * mlp_inter) as u32);
        let b_act = cur; cur = align16(cur + (bmax * mlp_inter) as u32);
        let max_q_cols = hs.max(mlp_inter).max(inner).max(q_dim);
        let b_rot = cur; cur = align16(cur + (bmax * max_q_cols) as u32);
        let (b_router_logits, b_moe_mid, b_moe_mid_rot, b_moe_out, b_fitq_w, b_fitq_in_rot, b_fitq_gu, fitq_pre_chunk, bm_ids_u32, bm_w_f32, bm_counts_u32, bm_slots_u32, bm_total) =
            if let Some(moe) = &cfg.moe {
                let rl = cur; cur = align16(cur + (bmax * moe.num_experts) as u32);
                let mid = cur; cur = align16(cur + (bmax * moe.top_k * moe.expert_intermediate) as u32);
                let mid_rot = if m.any_moe_down_had {
                    let o = cur; cur = align16(cur + (bmax * moe.top_k * moe.expert_intermediate) as u32);
                    o
                } else {
                    mid
                };
                let mout = cur; cur = align16(cur + (bmax * moe.top_k * hs) as u32);
                let (fw, fir, fgu, fcap) = if m.is_fitq_moe {
                    let cap = bmax.max(moe.top_k);
                    let w_o = cur; cur = align16(cur + (bmax * moe.top_k) as u32);
                    let ir_o = cur; cur = align16(cur + (cap * hs) as u32);
                    let gu_o = cur; cur = align16(cur + (cap * 2 * moe.expert_intermediate) as u32);
                    (w_o, ir_o, gu_o, cap)
                } else {
                    (0, 0, 0, 0)
                };
                let ids = 0u32;
                let w = align16((bmax * moe.top_k) as u32);
                let cnts = align16(w + (bmax * moe.top_k) as u32);
                let sls = align16(cnts + moe.num_experts as u32);
                let tot = align16(sls + (moe.num_experts * bmax) as u32).max(64);
                (rl, mid, mid_rot, mout, fw, fir, fgu, fcap, ids, w, cnts, sls, tot)
            } else {
                (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            };
        let rope_words = align16((2 + 3 * bmax) as u32);
        let b_rope = cur; cur = align16(cur + rope_words);

        let batch_act = vk.alloc_buffer(cur as usize * 4, false)?;
        let in_rope_f32 = align16((bmax * hs) as u32);
        let batch_in = vk.alloc_buffer((in_rope_f32 + rope_words) as usize * 4, true)?;
        let batch_q = vk.alloc_buffer(bmax * max_q_cols, false)?;
        let batch_m = vk.alloc_buffer(bmax * (max_q_cols / 32) * 8, false)?;
        let batch_moe_meta = if bm_total > 0 {
            Some(vk.alloc_buffer(bm_total as usize * 4, false)?)
        } else {
            None
        };
        let (batch_meta_io, batch_meta_dev, bm_desc_u32, bm_read_ids_u32) =
            if is_bounded_moe {
                let moe = cfg.moe.as_ref().expect("bounded prefill requires moe config");
                let desc_u32 = align16((bmax * moe.top_k) as u32);
                let read_ids_u32 = align16(desc_u32 + (moe.num_experts * 3) as u32);
                let io_words = align16(read_ids_u32 + (bmax * moe.top_k) as u32).max(64);
                let io_b = vk.alloc_buffer(io_words as usize * 4, true)?;
                let dev_b = if !vk.is_uma {
                    Some(vk.alloc_buffer(read_ids_u32.max(64) as usize * 4, false)?)
                } else {
                    None
                };
                (Some(io_b), dev_b, desc_u32, read_ids_u32)
            } else {
                (None, None, 0u32, 0u32)
            };
        let batch_fitq_ids_io = if m.is_fitq_moe && !is_bounded_moe {
            let top_k = cfg.moe.as_ref().map_or(1, |x| x.top_k);
            Some(vk.alloc_buffer((bmax * top_k).max(64) * 4, true)?)
        } else {
            None
        };
        let batch_aux_dev = if aux_sink.is_some() {
            Some(vk.alloc_buffer(bmax * n_aux * hs * 4, false)?)
        } else {
            None
        };
        let batch_aux_host = if aux_sink.is_some() && !sink_prefers_dev {
            Some(vk.alloc_buffer(bmax * n_aux * hs * 4, true)?)
        } else {
            None
        };
        let mut h_batch = vec![0.0f32; bmax * hs];
        let mut rope_batch = vec![0.0f32; 2 + 3 * bmax];

        let mut offset = 0usize;
        let res = (|| -> Result<(), String> {
            while offset < rows.len() {
                let b = (rows.len() - offset).min(bmax);
                let b_u = b as u32;
                let is_final_chunk = offset + b == rows.len();
                let pos0 = self.pos;
                if pos0 + b > self.max_ctx {
                    return Err("context length exceeded".into());
                }

                for t in 0..b {
                    let dst = &mut h_batch[t * hs..(t + 1) * hs];
                    match rows[offset + t].row {
                        PrefillRow::Token(tid) => {
                            m.weights.lookup_row_f32("token_embd.weight", tid as usize, dst)?;
                        }
                        PrefillRow::Embed(embed) => {
                            dst.copy_from_slice(embed);
                        }
                    }
                }
                let r0 = rows[offset].rope[0];
                let is_uniform_seq = (0..b).all(|t| rows[offset + t].rope == [r0 + t as u32; 3]);
                let (rope_pc_pos, rope_pc_mrope_off) = if is_uniform_seq {
                    (r0, u32::MAX)
                } else {
                    rope_batch[0] = (3 * cfg.mrope_sections[1]) as f32;
                    rope_batch[1] = (3 * cfg.mrope_sections[2]) as f32;
                    for t in 0..b {
                        let rp = rows[offset + t].rope;
                        rope_batch[2 + t * 3] = rp[0] as f32;
                        rope_batch[2 + t * 3 + 1] = rp[1] as f32;
                        rope_batch[2 + t * 3 + 2] = rp[2] as f32;
                    }
                    (0, b_rope)
                };
                let rope_copy_len = 2 + 3 * b;
                unsafe {
                    ptr::copy_nonoverlapping(h_batch.as_ptr() as *const u8, batch_in.mapped, b * hs * 4);
                    if !is_uniform_seq {
                        let dst = batch_in.mapped.add(in_rope_f32 as usize * 4);
                        ptr::copy_nonoverlapping(rope_batch.as_ptr() as *const u8, dst, rope_copy_len * 4);
                    }
                }

                vk.begin_batch()?;
                vk.cmd_copy(&batch_in, 0, &batch_act, b_h as usize * 4, b * hs * 4);
                if !is_uniform_seq {
                    vk.cmd_copy(
                        &batch_in,
                        in_rope_f32 as usize * 4,
                        &batch_act,
                        b_rope as usize * 4,
                        rope_copy_len * 4,
                    );
                }
                vk.barrier_transfer();

                if !m.layers.is_empty() {
                    let l0 = &m.layers[0];
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, &m.slabs[l0.attn_slab_idx], &batch_act],
                        &RmsNormPush {
                            group_size: hs_u,
                            x_off: b_h,
                            w_off: l0.attn_norm_f32,
                            y_off: b_norm,
                            eps,
                            w_broadcast: 1,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();
                }

                let max_submit_macs = vk.max_submit_macs();
                let mut accum_macs = 0u64;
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
                            let in_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, qkv.had_log2, &[qkv, gate])?;
                            dispatch_dense_proj_batch(
                                vk,
                                attn_slab,
                                qkv,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_norm,
                                in_x,
                                b_rot,
                                b_qkv,
                                b_u,
                                gate.kind == MatKind::Fitq && gate.fitq.rot_in > 1,
                            )?;
                            dispatch_dense_proj_batch(
                                vk,
                                attn_slab,
                                gate,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_norm,
                                in_x,
                                b_rot,
                                b_z,
                                b_u,
                                false,
                            )?;
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[attn_slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: n_vh, cols: hs_u,
                                    w_vec4_off: *ssm_alpha_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_alpha,
                                },
                                n_vh, b_u, 1,
                            )?;
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[attn_slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: n_vh, cols: hs_u,
                                    w_vec4_off: *ssm_beta_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_beta,
                                },
                                n_vh, b_u, 1,
                            )?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_conv_silu,
                                &[&batch_act, attn_slab, state_buf, &batch_act],
                                &ConvSiluPush {
                                    qkv_dim: qkv_u,
                                    in_off: b_qkv,
                                    w_off: *ssm_conv1d_f32,
                                    hist_off: *state_conv_f32,
                                    out_off: b_conv,
                                    batch: b_u,
                                },
                                qkv_u.div_ceil(64), 1, 1,
                            )?;
                            vk.barrier();
                            vk.dispatch(
                                &vk.p_deltanet,
                                &[&batch_act, attn_slab, state_buf, &batch_act],
                                &DeltaNetPush {
                                    n_kh: cfg.ssm_num_k_heads as u32,
                                    n_vh,
                                    d_k: cfg.ssm_state_size as u32,
                                    d_v: cfg.ssm_v_head_dim() as u32,
                                    q_off: b_conv,
                                    k_off: b_conv + qk_u,
                                    v_off: b_conv + 2 * qk_u,
                                    z_off: b_z,
                                    alpha_off: b_alpha,
                                    beta_off: b_beta,
                                    ssm_a_off: *ssm_a_f32,
                                    dt_bias_off: *ssm_dt_bias_f32,
                                    ssm_norm_off: *ssm_norm_f32,
                                    state_s_off: *state_s_f32,
                                    y_off: b_attn,
                                    use_sigmoid_gate: 0,
                                    eps,
                                    batch: b_u,
                                    qkv_stride: qkv_u,
                                    z_stride: inner as u32,
                                    ab_stride: n_vh,
                                },
                                n_vh, 1, 1,
                            )?;
                            vk.barrier();

                            let out_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_attn, b_rot, ssm_out.cols, b_u, ssm_out.had_log2, &[ssm_out])?;
                            dispatch_dense_proj_batch(
                                vk,
                                attn_slab,
                                ssm_out,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_attn,
                                out_x,
                                b_rot,
                                b_o,
                                b_u,
                                false,
                            )?;
                            vk.barrier();
                        }
                        VkLayerSpec::FullAttn {
                            q, k, v, o, q_norm_f32, k_norm_f32,
                            head_gate_vec4, sliding_window, rotary_dim, rope_theta, kv_buf_idx,
                        } => {
                            let kvb = &self.kv_bufs[*kv_buf_idx];
                            let gate_off = if cfg.gated_attention { b_z } else { u32::MAX };
                            let n_heads_u = cfg.num_attention_heads as u32;
                            let in_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, q.had_log2, &[q, k, v])?;
                            dispatch_dense_proj_batch(
                                vk,
                                attn_slab,
                                q,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_norm,
                                in_x,
                                b_rot,
                                b_qkv,
                                b_u,
                                (k.kind == MatKind::Fitq && k.fitq.rot_in > 1)
                                    || (v.kind == MatKind::Fitq && v.fitq.rot_in > 1),
                            )?;
                            dispatch_dense_proj_batch(
                                vk,
                                attn_slab,
                                k,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_norm,
                                in_x,
                                b_rot,
                                b_k,
                                b_u,
                                v.kind == MatKind::Fitq && v.fitq.rot_in > 1,
                            )?;
                            dispatch_dense_proj_batch(
                                vk,
                                attn_slab,
                                v,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_norm,
                                in_x,
                                b_rot,
                                b_v,
                                b_u,
                                false,
                            )?;
                            if *head_gate_vec4 != u32::MAX {
                                vk.dispatch(
                                    &vk.p_f32_gemv,
                                    &[attn_slab, &batch_act, &batch_act],
                                    &F32GemvPush {
                                        rows: n_heads_u,
                                        cols: hs_u,
                                        w_vec4_off: *head_gate_vec4,
                                        x_vec4_off: b_norm / 4,
                                        y_f32_off: b_z,
                                    },
                                    n_heads_u, b_u, 1,
                                )?;
                            }
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_qknorm_rope_q8,
                                &[&batch_act, attn_slab, &batch_act, kvb],
                                &QkNormRopeQ8Push {
                                    n_heads: n_heads_u,
                                    n_kv: cfg.num_key_value_heads as u32,
                                    hd: cfg.head_dim as u32,
                                    rope_angles: *rotary_dim / 2,
                                    rope_pair_stride: *rotary_dim / 2,
                                    rope_denom: *rotary_dim,
                                    q_in_off: b_qkv,
                                    k_in_off: b_k,
                                    v_in_off: b_v,
                                    q_out_off: b_conv,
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

                            vk.dispatch_attn_q8(
                                &batch_act,
                                kvb,
                                &batch_act,
                                &batch_act,
                                &AttnQ8Push {
                                    n_heads: n_heads_u,
                                    n_kv: cfg.num_key_value_heads as u32,
                                    hd: cfg.head_dim as u32,
                                    kv_stride: kv_u,
                                    kv_cap: self.max_ctx as u32,
                                    is_sliding: *sliding_window,
                                    start_pos: 0,
                                    seq_len: pos0 as u32 + 1,
                                    q_off: b_conv,
                                    k_q8_off: self.kv_k_q8,
                                    k_sc_off: self.kv_k_sc,
                                    v_q8_off: self.kv_v_q8,
                                    v_sc_off: self.kv_v_sc,
                                    gate_off,
                                    out_off: b_attn,
                                    scale: cfg.attention_scale,
                                },
                                b_u,
                                Some(1),
                            )?;
                            vk.barrier();
                            if *head_gate_vec4 != u32::MAX {
                                vk.dispatch(
                                    &vk.p_head_gate,
                                    &[&batch_act, &batch_act],
                                    &HeadGatePush {
                                        n_heads: n_heads_u,
                                        hd: cfg.head_dim as u32,
                                        gate_off: b_z,
                                        out_off: b_attn,
                                    },
                                    n_heads_u, b_u, 1,
                                )?;
                                vk.barrier();
                            }

                            let o_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_attn, b_rot, o.cols, b_u, o.had_log2, &[o])?;
                            dispatch_dense_proj_batch(
                                vk,
                                attn_slab,
                                o,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_attn,
                                o_x,
                                b_rot,
                                b_o,
                                b_u,
                                false,
                            )?;
                            vk.barrier();
                        }
                        VkLayerSpec::ShortConv { in_proj, out_proj, conv_w_f32, kernel, state_conv_f32 } => {
                            let state_buf = self.state_buf.as_ref().expect("ShortConv layer requires state_buf");
                            let in_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, in_proj.had_log2, &[in_proj])?;
                            dispatch_dense_proj_batch(
                                vk,
                                attn_slab,
                                in_proj,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_norm,
                                in_x,
                                b_rot,
                                b_qkv,
                                b_u,
                                false,
                            )?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_shortconv,
                                &[&batch_act, attn_slab, state_buf, &batch_act, state_buf],
                                &ShortConvPush {
                                    hs: hs_u,
                                    kernel: *kernel,
                                    in_off: b_qkv,
                                    w_off: *conv_w_f32,
                                    hist_off: *state_conv_f32,
                                    out_off: b_attn,
                                    u_save_off: u32::MAX,
                                    batch: b_u,
                                    flags: 0,
                                },
                                hs_u.div_ceil(64), 1, 1,
                            )?;
                            vk.barrier();

                            let out_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_attn, b_rot, out_proj.cols, b_u, out_proj.had_log2, &[out_proj])?;
                            dispatch_dense_proj_batch(
                                vk,
                                attn_slab,
                                out_proj,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_attn,
                                out_x,
                                b_rot,
                                b_o,
                                b_u,
                                false,
                            )?;
                            vk.barrier();
                        }
                    }

                    vk.dispatch(
                        &vk.p_rmsnorm_fuse,
                        &[&batch_act, post_op_norm_slab, post_attn_norm_slab],
                        &RmsNormFusePush {
                            group_size: hs_u,
                            x_off: b_o,
                            h_off: b_h,
                            y_off: b_norm,
                            w1_off: layer.post_op_norm_f32,
                            w2_off: layer.post_attn_norm_f32,
                            eps,
                            x_scale: 1.0,
                            h_scale: 1.0,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();

                    match &layer.ffn {
                        VkFfnSpec::Dense { gu_slab_idx, down_slab_idx, gate, up, down } => {
                            let ffn_gu_slab = &m.slabs[*gu_slab_idx];
                            let ffn_down_slab = &m.slabs[*down_slab_idx];
                            let mlp_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, gate.had_log2, &[gate, up])?;

                            dispatch_dense_proj_batch(
                                vk,
                                ffn_gu_slab,
                                gate,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_norm,
                                mlp_x,
                                b_rot,
                                b_gate,
                                b_u,
                                up.kind == MatKind::Fitq && up.fitq.rot_in > 1,
                            )?;
                            dispatch_dense_proj_batch(
                                vk,
                                ffn_gu_slab,
                                up,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_norm,
                                mlp_x,
                                b_rot,
                                b_up,
                                b_u,
                                false,
                            )?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_act_mul,
                                &[&batch_act, &batch_act, &batch_act],
                                &ActMulPush { count: b_u * inter_u, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0, b_stride: 0 },
                                (b_u * inter_u).div_ceil(64), 1, 1,
                            )?;
                            vk.barrier();
                            let down_x = vk.prepare_batch_input(&batch_act, &batch_q, &batch_m, b_act, b_rot, inter_u, b_u, down.had_log2, &[down])?;

                            dispatch_dense_proj_batch(
                                vk,
                                ffn_down_slab,
                                down,
                                &batch_act,
                                &batch_q,
                                &batch_m,
                                b_act,
                                down_x,
                                b_rot,
                                b_o,
                                b_u,
                                false,
                            )?;
                            vk.barrier();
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
                            let moe_meta = batch_moe_meta.as_ref().expect("MoE layer requires batch_moe_meta");
                            let router_slab = &m.slabs[*router_slab_idx];
                            let num_exp_u = moe_cfg.num_experts as u32;
                            let top_k_u = moe_cfg.top_k as u32;
                            let exp_inter_u = moe_cfg.expert_intermediate as u32;

                            if let Some(sh) = shared {
                                let sh_in = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, sh.gate.had_log2, &[&sh.gate, &sh.up],
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.gu_slab_idx],
                                    &sh.gate,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_norm,
                                    sh_in,
                                    b_rot,
                                    b_gate,
                                    b_u,
                                    sh.up.kind == MatKind::Fitq && sh.up.fitq.rot_in > 1,
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.gu_slab_idx],
                                    &sh.up,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_norm,
                                    sh_in,
                                    b_rot,
                                    b_up,
                                    b_u,
                                    false,
                                )?;
                            }
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[router_slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: num_exp_u,
                                    cols: hs_u,
                                    w_vec4_off: *router_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_router_logits,
                                },
                                num_exp_u, b_u, 1,
                            )?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_topk,
                                &[&batch_act, router_slab, moe_meta, moe_meta],
                                &MoeTopkPush {
                                    num_experts: num_exp_u,
                                    top_k: top_k_u,
                                    logits_off: b_router_logits,
                                    bias_off: *bias_f32,
                                    ids_off: bm_ids_u32,
                                    weights_off: bm_w_f32,
                                    routed_scaling: moe_cfg.routed_scaling,
                                    norm_eps: moe_cfg.norm_eps,
                                },
                                b_u, 1, 1,
                            )?;
                            if let Some(sh) = shared {
                                let sh_cnt = b_u * sh.gate.rows;
                                vk.dispatch(
                                    &vk.p_act_mul,
                                    &[&batch_act, &batch_act, &batch_act],
                                    &ActMulPush { count: sh_cnt, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0, b_stride: 0 },
                                    sh_cnt.div_ceil(64), 1, 1,
                                )?;
                            }
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_group,
                                &[moe_meta, moe_meta],
                                &MoeGroupPush {
                                    num_experts: num_exp_u,
                                    batch: b_u,
                                    top_k: top_k_u,
                                    ids_off: bm_ids_u32,
                                    counts_off: bm_counts_u32,
                                    slots_off: bm_slots_u32,
                                },
                                num_exp_u, 1, 1,
                            )?;
                            if let Some(sh) = shared {
                                let sh_down_x = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_act, b_rot, sh.down.cols, b_u, sh.down.had_log2, &[&sh.down],
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.down_slab_idx],
                                    &sh.down,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_act,
                                    sh_down_x,
                                    b_rot,
                                    b_o,
                                    b_u,
                                    false,
                                )?;
                            }
                            vk.barrier();

                            let routed_in = if *gu_had_log2 > 0 {
                                vk.cmd_fwht(&batch_act, &batch_act, b_norm, b_rot, b_u * hs_u, *gu_had_log2)?;
                                vk.barrier();
                                b_rot
                            } else {
                                b_norm
                            };
                            let glu_pipe = match gu_kind {
                                MatKind::Q4G32 => &vk.p_moe_q4_glu[1],
                                MatKind::Q3G32 => &vk.p_moe_q3_glu[1],
                                MatKind::Q2G32 => &vk.p_moe_q2g32_glu[1],
                                other => return Err(format!("unsupported MoE gate/up expert kind {other:?}")),
                            };
                            let glu_gx = exp_inter_u.div_ceil(4);
                            let gz = b_u.div_ceil(8);
                            for es in expert_slabs {
                                vk.dispatch(
                                    glu_pipe,
                                    &[&m.moe_slabs[es.moe_slab_idx], &batch_act, &batch_act, moe_meta],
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
                                        y_f32_off: b_moe_mid,
                                        route_ids_off: bm_ids_u32,
                                        counts_off: bm_counts_u32,
                                        slots_off: bm_slots_u32,
                                        batch: b_u,
                                        top_k: top_k_u,
                                    },
                                    glu_gx, es.e_end - es.e_start, gz,
                                )?;
                            }
                            vk.barrier();

                            let routed_mid = if *down_had_log2 > 0 {
                                vk.cmd_fwht(&batch_act, &batch_act, b_moe_mid, b_moe_mid_rot, b_u * top_k_u * exp_inter_u, *down_had_log2)?;
                                vk.barrier();
                                b_moe_mid_rot
                            } else {
                                b_moe_mid
                            };
                            let down_pipe = match down_kind {
                                MatKind::Q4G32 => &vk.p_moe_q4_down[1],
                                MatKind::Q3G32 => &vk.p_moe_q3_down[1],
                                MatKind::Q2G32 => &vk.p_moe_q2g32_down[1],
                                other => return Err(format!("unsupported MoE down expert kind {other:?}")),
                            };
                            let down_gx = hs_u.div_ceil(4);
                            for es in expert_slabs {
                                vk.dispatch(
                                    down_pipe,
                                    &[&m.moe_slabs[es.moe_slab_idx], &batch_act, &batch_act, moe_meta, moe_meta],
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
                                        y_f32_off: b_moe_out,
                                        route_ids_off: bm_ids_u32,
                                        route_w_off: bm_w_f32,
                                        counts_off: bm_counts_u32,
                                        slots_off: bm_slots_u32,
                                        batch: b_u,
                                        top_k: top_k_u,
                                    },
                                    down_gx, es.e_end - es.e_start, gz,
                                )?;
                            }
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_reduce,
                                &[&batch_act, &batch_act],
                                &MoeReducePush {
                                    hs: hs_u,
                                    top_k: top_k_u,
                                    moe_out_off: b_moe_out,
                                    shared_off: if shared.is_some() { b_o } else { u32::MAX },
                                    dst_off: b_o,
                                    batch: b_u,
                                },
                                hs_u.div_ceil(64), b_u, 1,
                            )?;
                            vk.barrier();
                        }
                        VkFfnSpec::AegonMoeResident {
                            router_slab_idx,
                            router_vec4,
                            bias_f32,
                            res: res_layer,
                            shared,
                        } => {
                            let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                            let moe_meta = batch_moe_meta.as_ref().expect("MoE layer requires batch_moe_meta");
                            let pipes = m.moe_slot_pipes.as_ref().expect("AegonMoeResident requires moe_slot_pipes");
                            let lut_buf = m.moe_lut_buf.as_ref().expect("AegonMoeResident requires moe_lut_buf");
                            let router_slab = &m.slabs[*router_slab_idx];
                            let num_exp_u = moe_cfg.num_experts as u32;
                            let top_k_u = moe_cfg.top_k as u32;
                            let exp_inter_u = moe_cfg.expert_intermediate as u32;

                            if let Some(sh) = shared {
                                let sh_in = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, sh.gate.had_log2, &[&sh.gate, &sh.up],
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.gu_slab_idx],
                                    &sh.gate,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_norm,
                                    sh_in,
                                    b_rot,
                                    b_gate,
                                    b_u,
                                    sh.up.kind == MatKind::Fitq && sh.up.fitq.rot_in > 1,
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.gu_slab_idx],
                                    &sh.up,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_norm,
                                    sh_in,
                                    b_rot,
                                    b_up,
                                    b_u,
                                    false,
                                )?;
                            }
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[router_slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: num_exp_u,
                                    cols: hs_u,
                                    w_vec4_off: *router_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_router_logits,
                                },
                                num_exp_u, b_u, 1,
                            )?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_topk,
                                &[&batch_act, router_slab, moe_meta, moe_meta],
                                &MoeTopkPush {
                                    num_experts: num_exp_u,
                                    top_k: top_k_u,
                                    logits_off: b_router_logits,
                                    bias_off: *bias_f32,
                                    ids_off: bm_ids_u32,
                                    weights_off: bm_w_f32,
                                    routed_scaling: moe_cfg.routed_scaling,
                                    norm_eps: moe_cfg.norm_eps,
                                },
                                b_u, 1, 1,
                            )?;
                            if let Some(sh) = shared {
                                let sh_cnt = b_u * sh.gate.rows;
                                vk.dispatch(
                                    &vk.p_act_mul,
                                    &[&batch_act, &batch_act, &batch_act],
                                    &ActMulPush { count: sh_cnt, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0, b_stride: 0 },
                                    sh_cnt.div_ceil(64), 1, 1,
                                )?;
                            }
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_group,
                                &[moe_meta, moe_meta],
                                &MoeGroupPush {
                                    num_experts: num_exp_u,
                                    batch: b_u,
                                    top_k: top_k_u,
                                    ids_off: bm_ids_u32,
                                    counts_off: bm_counts_u32,
                                    slots_off: bm_slots_u32,
                                },
                                num_exp_u, 1, 1,
                            )?;
                            if let Some(sh) = shared {
                                let sh_down_x = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_act, b_rot, sh.down.cols, b_u, sh.down.had_log2, &[&sh.down],
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.down_slab_idx],
                                    &sh.down,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_act,
                                    sh_down_x,
                                    b_rot,
                                    b_o,
                                    b_u,
                                    false,
                                )?;
                            }
                            vk.barrier();

                            dispatch_aegon_resident_prefill(
                                vk,
                                pipes,
                                &m.moe_expert_layouts,
                                &m.moe_slabs,
                                lut_buf,
                                &batch_act,
                                moe_meta,
                                res_layer,
                                hs_u,
                                exp_inter_u,
                                top_k_u,
                                b_u,
                                b_norm,
                                b_rot,
                                b_moe_mid,
                                b_moe_mid_rot,
                                b_moe_out,
                                bm_ids_u32,
                                bm_w_f32,
                                bm_counts_u32,
                                bm_slots_u32,
                                shared.is_some(),
                                b_o,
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
                            let moe_meta = batch_moe_meta.as_ref().expect("MoE layer requires batch_moe_meta");
                            let ids_io = batch_fitq_ids_io.as_ref().expect("FitqMoeResident prefill requires batch_fitq_ids_io");
                            let router_slab = &m.slabs[*router_slab_idx];
                            let num_exp_u = moe_cfg.num_experts as u32;
                            let top_k = moe_cfg.top_k;
                            let top_k_u = top_k as u32;
                            let exp_inter_u = moe_cfg.expert_intermediate as u32;

                            if let Some(sh) = shared {
                                let sh_in = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, sh.gate.had_log2, &[&sh.gate, &sh.up],
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.gu_slab_idx],
                                    &sh.gate,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_norm,
                                    sh_in,
                                    b_rot,
                                    b_gate,
                                    b_u,
                                    sh.up.kind == MatKind::Fitq && sh.up.fitq.rot_in > 1,
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.gu_slab_idx],
                                    &sh.up,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_norm,
                                    sh_in,
                                    b_rot,
                                    b_up,
                                    b_u,
                                    false,
                                )?;
                            }
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[router_slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: num_exp_u,
                                    cols: hs_u,
                                    w_vec4_off: *router_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_router_logits,
                                },
                                num_exp_u, b_u, 1,
                            )?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_topk,
                                &[&batch_act, router_slab, moe_meta, moe_meta],
                                &MoeTopkPush {
                                    num_experts: num_exp_u,
                                    top_k: top_k_u,
                                    logits_off: b_router_logits,
                                    bias_off: *bias_f32,
                                    ids_off: bm_ids_u32,
                                    weights_off: bm_w_f32,
                                    routed_scaling: moe_cfg.routed_scaling,
                                    norm_eps: moe_cfg.norm_eps,
                                },
                                b_u, 1, 1,
                            )?;
                            if let Some(sh) = shared {
                                let sh_cnt = b_u * sh.gate.rows;
                                vk.dispatch(
                                    &vk.p_act_mul,
                                    &[&batch_act, &batch_act, &batch_act],
                                    &ActMulPush { count: sh_cnt, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0, b_stride: 0 },
                                    sh_cnt.div_ceil(64), 1, 1,
                                )?;
                            }
                            vk.barrier();

                            if let Some(sh) = shared {
                                let sh_down_x = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_act, b_rot, sh.down.cols, b_u, sh.down.had_log2, &[&sh.down],
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.down_slab_idx],
                                    &sh.down,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_act,
                                    sh_down_x,
                                    b_rot,
                                    b_o,
                                    b_u,
                                    false,
                                )?;
                            }
                            vk.barrier_transfer();
                            let n_ids = b * top_k;
                            vk.cmd_copy(moe_meta, bm_ids_u32 as usize * 4, ids_io, 0, n_ids * 4);
                            vk.submit_and_wait()?;
                            let mut route_ids = vec![0u32; n_ids];
                            // SAFETY: submit_and_wait completed GPU write to host-visible ids_io of n_ids u32s.
                            unsafe {
                                ptr::copy_nonoverlapping(ids_io.mapped as *const u32, route_ids.as_mut_ptr(), n_ids);
                            }
                            let mut per_eid: Vec<Vec<u32>> = vec![Vec::new(); moe_cfg.num_experts];
                            for (slot_idx, &eid_u32) in route_ids.iter().enumerate() {
                                per_eid[eid_u32 as usize].push(slot_idx as u32);
                            }
                            let mut groups = Vec::new();
                            for (eid, slots) in per_eid.into_iter().enumerate() {
                                if !slots.is_empty() {
                                    let ent = &res_layer.experts[eid];
                                    groups.push((ent.moe_slab_idx, ent.byte_off, ent.header, slots));
                                }
                            }
                            vk.begin_batch()?;
                            dispatch_fitq_prefill_groups(
                                vk,
                                &m.moe_slabs,
                                &batch_act,
                                &groups,
                                hs_u,
                                exp_inter_u,
                                top_k_u,
                                b_norm,
                                b_fitq_in_rot,
                                b_fitq_gu,
                                b_moe_mid,
                                b_moe_out,
                                fitq_pre_chunk,
                            )?;
                            dispatch_fitq_weighted_reduce(
                                vk,
                                &batch_act,
                                moe_meta,
                                hs_u,
                                top_k_u,
                                b_u,
                                bm_w_f32,
                                b_fitq_w,
                                b_moe_out,
                                shared.is_some(),
                                b_o,
                            )?;
                            accum_macs = 0;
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
                            let had_log2 = match &layer.ffn {
                                VkFfnSpec::AegonMoeBounded { had_log2, .. } => *had_log2,
                                VkFfnSpec::FitqMoeBounded { .. } => 0u32,
                                _ => unreachable!(),
                            };
                            let moe_cfg = cfg.moe.as_ref().expect("MoE layer requires moe config");
                            let moe_meta = batch_moe_meta.as_ref().expect("MoE layer requires batch_moe_meta");
                            let io_meta = batch_meta_io.as_ref().expect("AegonMoeBounded prefill requires batch_meta_io");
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

                            if let Some(sh) = shared {
                                let sh_in = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_norm, b_rot, hs_u, b_u, sh.gate.had_log2, &[&sh.gate, &sh.up],
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.gu_slab_idx],
                                    &sh.gate,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_norm,
                                    sh_in,
                                    b_rot,
                                    b_gate,
                                    b_u,
                                    sh.up.kind == MatKind::Fitq && sh.up.fitq.rot_in > 1,
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.gu_slab_idx],
                                    &sh.up,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_norm,
                                    sh_in,
                                    b_rot,
                                    b_up,
                                    b_u,
                                    false,
                                )?;
                            }
                            vk.dispatch(
                                &vk.p_f32_gemv,
                                &[router_slab, &batch_act, &batch_act],
                                &F32GemvPush {
                                    rows: num_exp_u,
                                    cols: hs_u,
                                    w_vec4_off: *router_vec4,
                                    x_vec4_off: b_norm / 4,
                                    y_f32_off: b_router_logits,
                                },
                                num_exp_u, b_u, 1,
                            )?;
                            vk.barrier();

                            vk.dispatch(
                                &vk.p_moe_topk,
                                &[&batch_act, router_slab, moe_meta, moe_meta],
                                &MoeTopkPush {
                                    num_experts: num_exp_u,
                                    top_k: top_k_u,
                                    logits_off: b_router_logits,
                                    bias_off: *bias_f32,
                                    ids_off: bm_ids_u32,
                                    weights_off: bm_w_f32,
                                    routed_scaling: moe_cfg.routed_scaling,
                                    norm_eps: moe_cfg.norm_eps,
                                },
                                b_u, 1, 1,
                            )?;
                            if let Some(sh) = shared {
                                let sh_cnt = b_u * sh.gate.rows;
                                vk.dispatch(
                                    &vk.p_act_mul,
                                    &[&batch_act, &batch_act, &batch_act],
                                    &ActMulPush { count: sh_cnt, a_off: b_gate, b_off: b_up, d_off: b_act, mode: 0, alpha: 1.0, b_stride: 0 },
                                    sh_cnt.div_ceil(64), 1, 1,
                                )?;
                            }
                            vk.barrier();

                            if let Some(sh) = shared {
                                let sh_down_x = vk.prepare_batch_input(
                                    &batch_act, &batch_q, &batch_m, b_act, b_rot, sh.down.cols, b_u, sh.down.had_log2, &[&sh.down],
                                )?;
                                dispatch_dense_proj_batch(
                                    vk,
                                    &m.slabs[sh.down_slab_idx],
                                    &sh.down,
                                    &batch_act,
                                    &batch_q,
                                    &batch_m,
                                    b_act,
                                    sh_down_x,
                                    b_rot,
                                    b_o,
                                    b_u,
                                    false,
                                )?;
                                vk.barrier();
                            }

                            let routed_in = if !is_fitq && had_log2 > 0 {
                                vk.cmd_fwht(&batch_act, &batch_act, b_norm, b_rot, b_u * hs_u, had_log2)?;
                                vk.barrier();
                                b_rot
                            } else {
                                b_norm
                            };

                            vk.barrier_transfer();
                            vk.cmd_copy(
                                moe_meta,
                                bm_ids_u32 as usize * 4,
                                io_meta,
                                bm_read_ids_u32 as usize * 4,
                                b * top_k * 4,
                            );
                            vk.submit_and_wait()?;
                            bs.expert_cache.finish_dgpu_demotes();
                            bs.expert_cache.release_pf_staging();

                            let n_ids = b * top_k;
                            let mut route_ids = vec![0u32; n_ids];
                            unsafe {
                                let src = (io_meta.mapped as *const u32).add(bm_read_ids_u32 as usize);
                                ptr::copy_nonoverlapping(src, route_ids.as_mut_ptr(), n_ids);
                            }

                            let mut per_eid: Vec<Vec<u32>> = vec![Vec::new(); moe_cfg.num_experts];
                            let mut per_eid_flat: Vec<Vec<u32>> = vec![Vec::new(); moe_cfg.num_experts];
                            for tok in 0..b {
                                for k in 0..top_k {
                                    let slot_idx = tok * top_k + k;
                                    let eid = route_ids[slot_idx] as usize;
                                    per_eid[eid].push(((tok as u32) << 8) | (k as u32));
                                    per_eid_flat[eid].push(slot_idx as u32);
                                }
                            }
                            let mut flat_slots: Vec<u32> = Vec::with_capacity(n_ids);
                            let mut eid_sbase_cnt: Vec<(u32, u32)> = vec![(0, 0); moe_cfg.num_experts];
                            let mut unique_eids: Vec<usize> = Vec::new();
                            let mut unique_u32: Vec<u32> = Vec::new();
                            for (eid, sls) in per_eid.iter().enumerate() {
                                if !sls.is_empty() {
                                    let sbase = flat_slots.len() as u32;
                                    flat_slots.extend_from_slice(sls);
                                    eid_sbase_cnt[eid] = (sbase, sls.len() as u32);
                                    unique_eids.push(eid);
                                    unique_u32.push(eid as u32);
                                }
                            }
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    flat_slots.as_ptr() as *const u8,
                                    io_meta.mapped,
                                    flat_slots.len() * 4,
                                );
                            }

                            bs.expert_cache.prepare_layer_prefetches(l_idx, &unique_u32);
                            let waves = bs.expert_cache.partition_waves(l_idx, &unique_eids);
                            let meta_words_buf = batch_meta_dev.as_ref().unwrap_or(io_meta);
                            let mut desc_host: Vec<u32> = Vec::with_capacity(moe_cfg.num_experts * 3);

                            vk.begin_batch()?;
                            if let Some(dev_meta) = batch_meta_dev.as_ref() {
                                vk.cmd_copy(io_meta, 0, dev_meta, 0, flat_slots.len() * 4);
                                vk.barrier_transfer();
                            }
                            for (wi, wave) in waves.iter().enumerate() {
                                resolve_bounded_wave_and_run(
                                    vk,
                                    &m.weights,
                                    l_idx,
                                    en,
                                    wave,
                                    bs,
                                    false,
                                    |vk, ec, _, _, ready, _is_last_chunk| {
                                        if is_fitq {
                                            let mut groups = Vec::with_capacity(ready.len());
                                            for &(sl, off, eid, _) in ready {
                                                let slots = &per_eid_flat[eid];
                                                if !slots.is_empty() {
                                                    let hdr = m.weights.fitq_expert_header(l_idx, eid)?;
                                                    groups.push((sl, off, hdr, slots.clone()));
                                                }
                                            }
                                            dispatch_fitq_prefill_groups(
                                                vk,
                                                &ec.slabs,
                                                &batch_act,
                                                &groups,
                                                hs_u,
                                                exp_inter_u,
                                                top_k_u,
                                                b_norm,
                                                b_fitq_in_rot,
                                                b_fitq_gu,
                                                b_moe_mid,
                                                b_moe_out,
                                                fitq_pre_chunk,
                                            )
                                        } else {
                                            let pipes = pipes.expect("AegonMoeBounded requires moe_slot_pipes");
                                            let mut groups: Vec<BoundedPrefillGroup> =
                                                Vec::with_capacity(ready.len());
                                            for &(sl, off, eid, dt) in ready {
                                                let (sbase, cnt) = eid_sbase_cnt[eid];
                                                if cnt > 0 {
                                                    groups.push(BoundedPrefillGroup {
                                                        slab_idx: sl,
                                                        dtype: dt,
                                                        byte_off: off,
                                                        sbase,
                                                        cnt,
                                                    });
                                                }
                                            }
                                            record_bounded_prefill_groups(
                                                vk,
                                                pipes,
                                                &m.moe_expert_layouts,
                                                &ec.slabs,
                                                &batch_act,
                                                moe_meta,
                                                meta_words_buf,
                                                &groups,
                                                &mut desc_host,
                                                bm_desc_u32,
                                                had_log2,
                                                hs_u,
                                                exp_inter_u,
                                                top_k_u,
                                                b_u,
                                                routed_in,
                                                b_moe_mid,
                                                b_moe_mid_rot,
                                                b_moe_out,
                                                bm_w_f32,
                                                Some((io_meta, bm_desc_u32 as usize * 4)),
                                            )
                                        }
                                    },
                                )?;
                                if wi + 1 < waves.len() {
                                    vk.submit_and_wait()?;
                                    bs.expert_cache.finish_dgpu_demotes();
                                    bs.expert_cache.release_pf_staging();
                                    vk.begin_batch()?;
                                }
                            }
                            bs.expert_cache.retire_layer_predictions(l_idx);

                            if is_fitq {
                                dispatch_fitq_weighted_reduce(
                                    vk,
                                    &batch_act,
                                    moe_meta,
                                    hs_u,
                                    top_k_u,
                                    b_u,
                                    bm_w_f32,
                                    b_fitq_w,
                                    b_moe_out,
                                    shared.is_some(),
                                    b_o,
                                )?;
                            } else {
                                vk.barrier();
                                vk.dispatch(
                                    &vk.p_moe_reduce,
                                    &[&batch_act, &batch_act],
                                    &MoeReducePush {
                                        hs: hs_u,
                                        top_k: top_k_u,
                                        moe_out_off: b_moe_out,
                                        shared_off: if shared.is_some() { b_o } else { u32::MAX },
                                        dst_off: b_o,
                                        batch: b_u,
                                    },
                                    hs_u.div_ceil(64), b_u, 1,
                                )?;
                                vk.barrier();
                            }
                            accum_macs = 0;
                        }
                    }

                    let (next_w2_slab, next_w2_off) = if l_idx + 1 < m.layers.len() {
                        let nl = &m.layers[l_idx + 1];
                        (&m.slabs[nl.attn_slab_idx], nl.attn_norm_f32)
                    } else {
                        (post_ffn_norm_slab, u32::MAX)
                    };
                    vk.dispatch(
                        &vk.p_rmsnorm_fuse,
                        &[&batch_act, post_ffn_norm_slab, next_w2_slab],
                        &RmsNormFusePush {
                            group_size: hs_u,
                            x_off: b_o,
                            h_off: b_h,
                            y_off: b_norm,
                            w1_off: layer.post_ffn_norm_f32,
                            w2_off: next_w2_off,
                            eps,
                            x_scale: 1.0,
                            h_scale: 1.0,
                        },
                        b_u, 1, 1,
                    )?;
                    vk.barrier();

                    if let (Some(aux_dev), Some(slot)) = (
                        batch_aux_dev.as_ref(),
                        self.aux_layer_slot.get(l_idx).copied().flatten(),
                    ) {
                        let p_tap = self.p_aux_tap.as_ref().expect("aux tap pipeline");
                        let hs_v4 = hs_u / 4;
                        vk.dispatch(
                            p_tap,
                            &[&batch_act, aux_dev],
                            &AuxTapPush {
                                hs_vec4: hs_v4,
                                n_aux: n_aux as u32,
                                slot,
                                src_vec4_off: b_h / 4,
                                dst_vec4_off: 0,
                            },
                            hs_v4.div_ceil(64),
                            b_u,
                            1,
                        )?;
                    }
                }

                if is_final_chunk {
                    let lm_macs = (cfg.vocab_size as u64).saturating_mul(hs as u64);
                    if !is_bounded_moe && accum_macs > 0 && accum_macs.saturating_add(lm_macs) > max_submit_macs {
                        vk.split_submit()?;
                    }
                }

                let logits_io_f32 = self.io_logits_f32;
                let ov_start = offset.max(win_start_idx);
                let ov_end = (offset + b).min(rows.len());
                let ov_cnt = if keep_n > 0 && ov_end > ov_start { ov_end - ov_start } else { 0 };
                let loc_start = ov_start.saturating_sub(offset);

                let lm_had = m.lm_chunks.first().map(|c| c.mat.had_log2).unwrap_or(0);
                if ov_cnt > 0 {
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, &m.final_norm_slab, &batch_act],
                        &RmsNormPush {
                            group_size: hs_u,
                            x_off: b_h + (loc_start as u32) * hs_u,
                            w_off: m.final_norm_f32,
                            y_off: b_norm,
                            eps,
                            w_broadcast: 1,
                        },
                        ov_cnt as u32, 1, 1,
                    )?;
                    vk.barrier();
                    if is_final_chunk {
                        let last_norm_off = b_norm + ((ov_cnt - 1) as u32) * hs_u;
                        let lm_x = if lm_had > 0 {
                            vk.cmd_fwht(&batch_act, &batch_act, last_norm_off, b_rot, hs_u, lm_had)?;
                            vk.barrier();
                            b_rot
                        } else {
                            last_norm_off
                        };
                        for chunk in &m.lm_chunks {
                            vk.dispatch_mat_gemv(
                                &chunk.slab,
                                &chunk.mat,
                                None,
                                &batch_act,
                                &self.io_buf,
                                lm_x / 4,
                                logits_io_f32 + chunk.row_start,
                                1.0,
                                0,
                            )?;
                        }
                    }
                    vk.barrier_transfer();
                    vk.cmd_copy(&batch_act, b_norm as usize * 4, &batch_in, 0, ov_cnt * hs * 4);
                } else if is_final_chunk {
                    let last_h_off = b_h + (b_u - 1) * hs_u;
                    vk.dispatch(
                        &vk.p_rmsnorm,
                        &[&batch_act, &m.final_norm_slab, &batch_act],
                        &RmsNormPush {
                            group_size: hs_u,
                            x_off: last_h_off,
                            w_off: m.final_norm_f32,
                            y_off: b_norm,
                            eps,
                            w_broadcast: 1,
                        },
                        1, 1, 1,
                    )?;
                    vk.barrier();
                    let lm_x = if lm_had > 0 {
                        vk.cmd_fwht(&batch_act, &batch_act, b_norm, b_rot, hs_u, lm_had)?;
                        vk.barrier();
                        b_rot
                    } else {
                        b_norm
                    };
                    for chunk in &m.lm_chunks {
                        vk.dispatch_mat_gemv(
                            &chunk.slab,
                            &chunk.mat,
                            None,
                            &batch_act,
                            &self.io_buf,
                            lm_x / 4,
                            logits_io_f32 + chunk.row_start,
                            1.0,
                            0,
                        )?;
                    }
                    vk.barrier_transfer();
                    vk.cmd_copy(
                        &batch_act,
                        b_norm as usize * 4,
                        &self.io_buf,
                        self.io_hidden_f32 as usize * 4,
                        hs * 4,
                    );
                }

                if let (Some(aux_dev), Some(aux_host)) = (batch_aux_dev.as_ref(), batch_aux_host.as_ref()) {
                    vk.barrier_transfer();
                    vk.cmd_copy(aux_dev, 0, aux_host, 0, b * n_aux * hs * 4);
                }

                vk.submit_and_wait()?;
                if let Some(bs) = &mut self.bounded_moe {
                    bs.expert_cache.finish_dgpu_demotes();
                    bs.expert_cache.release_pf_staging();
                    if is_final_chunk {
                        bs.expert_cache.retire_stale_prefetches(usize::MAX);
                        let pinned = m.device_bytes() as u64
                            + bs.expert_cache.slabs.iter().map(|s| s.size as u64).sum::<u64>();
                        bs.expert_cache.check_t2_pressure_now(pinned);
                    }
                }
                self.pos += b;
                self.verify_pending_batch = 0;
                self.aux_verify_rows = 0;
                offset += b;

                if let Some(sink) = aux_sink.as_deref_mut() {
                    if sink_prefers_dev {
                        let aux_dev = batch_aux_dev.as_ref().unwrap();
                        sink.on_aux_chunk(
                            pos0,
                            b,
                            AuxHiddenChunk::DeviceBuffer {
                                handle: aux_dev.buffer,
                                byte_offset: 0,
                                dtype: AuxHiddenDtype::F32,
                            },
                        )?;
                    } else {
                        let aux_host = batch_aux_host.as_ref().unwrap();
                        let slice = unsafe {
                            std::slice::from_raw_parts(aux_host.mapped as *const f32, b * n_aux * hs)
                        };
                        sink.on_aux_chunk(pos0, b, AuxHiddenChunk::HostF32(slice))?;
                    }
                }

                if ov_cnt > 0 {
                    let dst_base = (ov_start - win_start_idx) * hs;
                    unsafe {
                        let src = batch_in.mapped as *const f32;
                        ptr::copy_nonoverlapping(
                            src,
                            self.prefill_hidden_buf.as_mut_ptr().add(dst_base),
                            ov_cnt * hs,
                        );
                    }
                    if is_final_chunk {
                        let last_base = (keep_n - 1) * hs;
                        self.verify_hidden_buf[..hs]
                            .copy_from_slice(&self.prefill_hidden_buf[last_base..last_base + hs]);
                        self.verify_hidden_rows = 1;
                    }
                } else if is_final_chunk {
                    unsafe {
                        let src = (self.io_buf.mapped as *const f32).add(self.io_hidden_f32 as usize);
                        ptr::copy_nonoverlapping(src, self.verify_hidden_buf.as_mut_ptr(), hs);
                    }
                    self.verify_hidden_rows = 1;
                }

                if is_final_chunk {
                    unsafe {
                        let src = (self.io_buf.mapped as *const f32).add(logits_io_f32 as usize);
                        ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
                    }
                    self.logits_valid = true;
                } else {
                    self.logits_valid = false;
                }
            }
            self.rope_delta = next_rope as i64 - self.pos as i64;
            Ok(())
        })();

        vk.free_buffer(batch_act);
        vk.free_buffer(batch_in);
        vk.free_buffer(batch_q);
        vk.free_buffer(batch_m);
        if let Some(b) = batch_moe_meta {
            vk.free_buffer(b);
        }
        if let Some(b) = batch_meta_io {
            vk.free_buffer(b);
        }
        if let Some(b) = batch_meta_dev {
            vk.free_buffer(b);
        }
        if let Some(b) = batch_fitq_ids_io {
            vk.free_buffer(b);
        }
        if let Some(b) = batch_aux_dev {
            vk.free_buffer(b);
        }
        if let Some(b) = batch_aux_host {
            vk.free_buffer(b);
        }
        res
    }
}
