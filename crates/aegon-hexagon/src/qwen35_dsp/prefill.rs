use super::*;

impl Qwen35HexagonSession {
    pub fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        self.prefill_spans_with_aux(spans, None)
    }

    pub fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        self.prefill_spans_with_aux(&[PrefillSpan::Tokens(tokens)], aux_sink)
    }

    pub fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        mut aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let hs = self.model.cfg.hidden_size;
        for span in spans {
            if let PrefillSpan::Image(embeds) = *span {
                embeds.validate(hs)?;
            }
        }
        let total = spans_len(spans);
        if total == 0 {
            self.prefill_hidden_first_pos = self.pos;
            self.prefill_hidden_buf.clear();
            return Ok(());
        }
        if self.pos.saturating_add(total) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let initial_pos = self.pos;
        let stream_aux = aux_sink.is_some()
            && !self.aux_hidden_layers.is_empty()
            && self.aux_tap_dsp_va != 0;
        let aux_dim = self.aux_hidden_layers.len() * hs;

        let rope0 = self.next_rope_pos()?;
        let (rows, next_rope) = flatten_spans(spans, rope0, true);
        let keep_count = self.prefill_hidden_window.min(rows.len());
        let keep_start = rows.len() - keep_count;
        if keep_count > 0 {
            self.prefill_hidden_first_pos = self.pos + keep_start;
            self.prefill_hidden_buf.resize(keep_count * hs, 0.0f32);
        } else {
            self.prefill_hidden_first_pos = 0;
            self.prefill_hidden_buf.clear();
        }
        if rows.len() <= 1 {
            if let Err(e) = self.forward_row(rows[0].row, rows[0].rope, true) {
                if let Some(sink) = aux_sink.as_mut() {
                    sink.rollback(initial_pos);
                }
                return Err(e);
            }
            if stream_aux
                && let Some(sink) = aux_sink.as_mut()
            {
                let res = if sink.prefers_device_buffer() {
                    sink.on_aux_chunk(
                        initial_pos,
                        1,
                        AuxHiddenChunk::DeviceBuffer {
                            handle: self.aux_tap_dsp_va,
                            byte_offset: 0,
                            dtype: AuxHiddenDtype::F32,
                        },
                    )
                } else {
                    self.sync_aux_tap_to_host(1).and_then(|()| {
                        self.aux_tap_host_synced.set(true);
                        let sl = unsafe {
                            std::slice::from_raw_parts(self.aux_tap_ptr as *const f32, aux_dim)
                        };
                        sink.on_aux_chunk(initial_pos, 1, AuxHiddenChunk::HostF32(sl))
                    })
                };
                if let Err(e) = res {
                    sink.rollback(initial_pos);
                    return Err(e);
                }
            }
            if keep_count > 0 {
                self.prefill_hidden_buf.copy_from_slice(&self.verify_norm[..hs]);
            }
            self.rope_delta = next_rope as i64 - self.pos as i64;
            return Ok(());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let has_aux_tap = !self.aux_hidden_layers.is_empty();
        let moe_max_b = self.moe.as_ref().map(|m| m.max_prefill_batch);
        let env_override = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        let prefill_b = qwen35_prefill_batch_size(cfg, model.hmx_on, moe_max_b, env_override);
        if has_aux_tap && prefill_b > self.aux_tap_max_rows {
            if let Some(sink) = aux_sink.as_mut() {
                sink.rollback(initial_pos);
            }
            return Err(format!(
                "prefill batch {prefill_b} exceeds mapped Hexagon aux tap capacity {}",
                self.aux_tap_max_rows
            ));
        }

        let aux_per_tok = if model.sliding_inv_freq.is_some() { 256 } else { 128 };
        let mut h_in_b = vec![0.0f32; prefill_b * hs];
        let mut h_out_b = vec![0.0f32; prefill_b * hs];
        let mut aux_b = vec![0.0f32; prefill_b * aux_per_tok];
        let mut chunk_ropes = vec![[0u32; 3]; prefill_b];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 17];
        let prof_enabled = crate::dense_profile_enabled();
        let mut prof_chunks = 0usize;
        let mut prof_slabs_wall = std::time::Duration::ZERO;
        let mut prof_dsp_ticks = 0u64;
        let mut prof_sub_ticks = [0u64; 3];
        let mut prof_hmx_ran = 0u64;
        let mut prof_hmx_fb = 0u64;
        let mut prof_attn_sub = [0u64; 4];
        let mut prof_dn_sub = [0u64; 4];

        let mut offset = 0usize;
        let pinned_now = self.pinned_bytes();
        if let Some(ref mut moe) = self.moe {
            let _ = moe.expert_cache.check_t2_pressure_now(pinned_now);
            if let Err(e) = moe.pause_step_link() {
                if let Some(sink) = aux_sink.as_mut() {
                    sink.rollback(initial_pos);
                }
                return Err(e);
            }
        }
        while offset < rows.len() {
            if let Err(e) = self.ensure_aux_tap_active() {
                if let Some(sink) = aux_sink.as_mut() {
                    sink.rollback(initial_pos);
                }
                return Err(e);
            }
            let b = (rows.len() - offset).min(prefill_b);
            let pos0 = self.pos;
            if pos0 + b > self.max_ctx {
                if let Some(sink) = aux_sink.as_mut() {
                    sink.rollback(initial_pos);
                }
                return Err("context length exceeded".into());
            }
            let is_final = offset + b == rows.len();

            for t in 0..b {
                let dst = &mut h_in_b[t * hs..(t + 1) * hs];
                match rows[offset + t].row {
                    PrefillRow::Token(tok) => {
                        if let Err(e) = model.weights.lookup_row_f32("token_embd.weight", tok as usize, dst) {
                            if let Some(sink) = aux_sink.as_mut() {
                                sink.rollback(initial_pos);
                            }
                            return Err(e);
                        }
                    }
                    PrefillRow::Embed(embed) => {
                        dst.copy_from_slice(embed);
                    }
                }
                chunk_ropes[t] = rows[offset + t].rope;
            }
            let aux_len = fill_qwen35_aux_batch(&model, &chunk_ropes[..b], &mut aux_b);
            let t_slabs = std::time::Instant::now();

            for slab in &model.slabs {
                let mut sd = slab.desc_template;
                sd.pos = pos0 as u32;
                sd.state_dsp_va = self.state_dsp_va as u32;

                let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                    ((&mut dummy_in as *mut u32).cast(), 4usize)
                } else {
                    (slab.ptr.cast(), slab.size)
                };
                let (st_arg_ptr, st_arg_len) = if sd.state_dsp_va != 0 {
                    ((&mut dummy_out as *mut u32).cast(), 4usize)
                } else {
                    (self.state_ptr.cast(), self.state_size)
                };

                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: (&sd as *const Qwen35SlabDesc as *mut Qwen35SlabDesc).cast(),
                            n_len: std::mem::size_of::<Qwen35SlabDesc>(),
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: aux_b.as_ptr() as *mut c_void,
                            n_len: aux_len * 4,
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: h_in_b.as_ptr() as *mut c_void,
                            n_len: b * hs * 4,
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: h_out_b.as_mut_ptr().cast(),
                            n_len: b * hs * 4,
                        },
                    },
                    RemoteArg { buf: RemoteBuf { pv: st_arg_ptr, n_len: st_arg_len } },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: stats.as_mut_ptr().cast(),
                            n_len: std::mem::size_of_val(&stats),
                        },
                    },
                ];
                if let Err(e) = model.rpc.invoke(model.dsp_handle, 12, 4, 3, &mut args) {
                    if let Some(sink) = aux_sink.as_mut() {
                        sink.rollback(initial_pos);
                    }
                    return Err(e);
                }
                if prof_enabled {
                    prof_dsp_ticks += stats[1];
                    prof_sub_ticks[0] += stats[4];
                    prof_sub_ticks[1] += stats[5];
                    prof_sub_ticks[2] += stats[6];
                    prof_hmx_ran += stats[7];
                    prof_hmx_fb += stats[8];
                    for k in 0..4 {
                        prof_attn_sub[k] += stats[9 + k];
                        prof_dn_sub[k] += stats[13 + k];
                    }
                }
                h_in_b[..b * hs].copy_from_slice(&h_out_b[..b * hs]);
            }
            if prof_enabled {
                prof_chunks += 1;
                prof_slabs_wall += t_slabs.elapsed();
            }
            if let (Some(moe_data), Some(moe_sess)) = (model.moe.as_ref(), self.moe.as_mut()) {
                let need_h_out = is_final || (keep_count > 0 && offset + b > keep_start);
                if let Err(e) = moe_sess.run_batch(
                    &model,
                    moe_data,
                    pos0,
                    b,
                    self.state_dsp_va,
                    0,
                    0,
                    &aux_b[..b * 128],
                    &mut h_in_b[..b * hs],
                    need_h_out,
                ) {
                    if let Some(sink) = aux_sink.as_mut() {
                        sink.rollback(initial_pos);
                    }
                    return Err(e);
                }
            }

            if stream_aux {
                self.aux_tap_rows = b;
                self.aux_tap_host_synced.set(false);
                if let Some(sink) = aux_sink.as_mut() {
                    let row_bytes = (aux_dim * std::mem::size_of::<f32>()) as u64;
                    let res: Result<(), String> = if sink.prefers_device_buffer() {
                        let mut delivered = 0usize;
                        let mut piece_res = Ok(());
                        while delivered < b {
                            let piece = (b - delivered).min(Q4_PREFILL_MAX_B);
                            let byte_offset = match (delivered as u64).checked_mul(row_bytes) {
                                Some(off) => off,
                                None => {
                                    piece_res = Err("Hexagon aux tap byte_offset overflow".into());
                                    break;
                                }
                            };
                            piece_res = sink.on_aux_chunk(
                                pos0 + delivered,
                                piece,
                                AuxHiddenChunk::DeviceBuffer {
                                    handle: self.aux_tap_dsp_va,
                                    byte_offset,
                                    dtype: AuxHiddenDtype::F32,
                                },
                            );
                            if piece_res.is_err() {
                                break;
                            }
                            delivered += piece;
                        }
                        piece_res
                    } else {
                        self.sync_aux_tap_to_host(b).and_then(|()| {
                            self.aux_tap_host_synced.set(true);
                            // SAFETY: `aux_tap_ptr` holds at least `b * aux_dim` f32s synced from DSP.
                            let all = unsafe {
                                std::slice::from_raw_parts(
                                    self.aux_tap_ptr as *const f32,
                                    b * aux_dim,
                                )
                            };
                            let mut delivered = 0usize;
                            while delivered < b {
                                let piece = (b - delivered).min(Q4_PREFILL_MAX_B);
                                let lo = delivered * aux_dim;
                                let hi = (delivered + piece) * aux_dim;
                                sink.on_aux_chunk(
                                    pos0 + delivered,
                                    piece,
                                    AuxHiddenChunk::HostF32(&all[lo..hi]),
                                )?;
                                delivered += piece;
                            }
                            Ok(())
                        })
                    };
                    if let Err(e) = res {
                        sink.rollback(initial_pos);
                        return Err(e);
                    }
                }
            }

            if keep_count > 0 && offset + b > keep_start {
                let t0 = keep_start.saturating_sub(offset);
                for t in t0..b {
                    let dst_slot = (offset + t) - keep_start;
                    rmsnorm(
                        &h_in_b[t * hs..(t + 1) * hs],
                        &model.final_norm,
                        cfg.rms_norm_eps,
                        &mut self.prefill_hidden_buf[dst_slot * hs..(dst_slot + 1) * hs],
                    );
                }
            }

            self.pos += b;
            self.verify_pending_batch = 0;
            offset += b;

            if is_final {
                self.h.copy_from_slice(&h_in_b[(b - 1) * hs..b * hs]);
                if keep_count > 0 {
                    let last_off = (keep_count - 1) * hs;
                    self.norm_buf.copy_from_slice(&self.prefill_hidden_buf[last_off..last_off + hs]);
                } else {
                    rmsnorm(&self.h, &model.final_norm, cfg.rms_norm_eps, &mut self.norm_buf);
                }
                self.verify_norm[..hs].copy_from_slice(&self.norm_buf);
                if model.lm_head_dsp_va != 0 {
                    model.invoke_dsp_mat(
                        model.lm_head_dsp_va,
                        model.lm_head_is_q3,
                        model.lm_head_striped,
                        model.lm_head_hi_off,
                        model.lm_head_sc_off,
                        cfg.vocab_size,
                        hs,
                        1,
                        &self.norm_buf,
                        &mut self.logits,
                    )?;
                } else {
                    quantize_act_q8_g32(&self.norm_buf, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                    let lm_view = model.weights.matrix(&model.lm_head_name)?;
                    gemv_view_pool(
                        &self.cpu_pool,
                        lm_view,
                        &self.norm_buf,
                        &self.act_q,
                        &self.act_sc,
                        &self.act_sum,
                        &mut self.logits,
                    );
                }
                self.logits_valid = true;
            } else {
                self.logits_valid = false;
            }
        }
        if prof_enabled {
            let dsp_ms = crate::ticks_to_ms(prof_dsp_ticks);
            let wall_ms = prof_slabs_wall.as_secs_f64() * 1e3;
            let [d_proj, d_ab, d_conv, d_rec] = prof_dn_sub.map(crate::ticks_to_ms);
            let dn_detail = if prof_dn_sub.iter().any(|&v| v > 0) {
                format!(" (proj={d_proj:.1} ab={d_ab:.1} conv={d_conv:.1} rec={d_rec:.1})")
            } else {
                String::new()
            };
            let [a_exp, a_hmx, a_sm, a_rest] = prof_attn_sub.map(crate::ticks_to_ms);
            let attn_detail = if prof_attn_sub.iter().any(|&v| v > 0) {
                format!(" (exp={a_exp:.1} hmx={a_hmx:.1} sm={a_sm:.1} rest={a_rest:.1})")
            } else {
                String::new()
            };
            eprintln!(
                "[qwen35-prefill n={} b={prefill_b} chunks={prof_chunks}] slabs={wall_ms:.1} (dsp={dsp_ms:.1} rpc={:.1}) ms | dsp: dn_sc={:.1}{dn_detail} attn={:.1}{attn_detail} mlp={:.1} | hmx: ran={prof_hmx_ran} fallback={prof_hmx_fb}",
                rows.len(),
                (wall_ms - dsp_ms).max(0.0),
                crate::ticks_to_ms(prof_sub_ticks[0]),
                crate::ticks_to_ms(prof_sub_ticks[1]),
                crate::ticks_to_ms(prof_sub_ticks[2]),
            );
        }
        self.rope_delta = next_rope as i64 - self.pos as i64;
        Ok(())
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans(&[PrefillSpan::Tokens(tokens)])
    }

}
