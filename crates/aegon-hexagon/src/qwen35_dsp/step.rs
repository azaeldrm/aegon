use super::*;

impl Qwen35HexagonSession {
    pub fn yield_dsp(&mut self) {
        if let Some(ref mut moe) = self.moe {
            let _ = moe.pause_step_link();
        }
        self.model.yield_dsp();
    }

    pub fn force_yield_dsp(&mut self) {
        if let Some(ref mut moe) = self.moe {
            let _ = moe.pause_step_link();
        }
        self.model.force_yield_dsp();
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let rp = self.next_rope_pos()?;
        self.forward_row(PrefillRow::Token(token_id), [rp; 3], compute_logits)
    }

    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        self.model.ensure_dsp_active()?;
        if self.can_dsp_onecall() {
            let mut out = [0u32; 1];
            self.run_onecall_step(&[token_id], &mut out, false)?;
            return Ok(out[0]);
        }
        let rp = self.next_rope_pos()?;
        if !self.can_dsp_lm_top2() {
            self.forward_row(PrefillRow::Token(token_id), [rp; 3], true)?;
            return Ok(crate::gemma4_dsp::argmax_raw(&self.logits));
        }
        self.forward_row_impl(PrefillRow::Token(token_id), [rp; 3], true, true)
    }

    pub(super) fn forward_row(&mut self, row: PrefillRow<'_>, rope: RopePos, compute_logits: bool) -> Result<(), String> {
        let _ = self.forward_row_impl(row, rope, compute_logits, false)?;
        Ok(())
    }

    pub(super) fn forward_row_impl(&mut self, row: PrefillRow<'_>, rope: RopePos, compute_logits: bool, top2_only: bool) -> Result<u32, String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let pinned_now = self.pinned_bytes();
        if let Some(ref moe_sess) = self.moe {
            let _ = moe_sess.expert_cache.maybe_check_t2_pressure(pinned_now);
        }
        self.ensure_aux_tap_active()?;
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;

        let prof = self.profile && compute_logits;
        let t_emb0 = prof.then(std::time::Instant::now);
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

        let aux_len = fill_qwen35_aux_batch(&model, &[rope], &mut self.aux_buf);
        let emb_ms = crate::elapsed_ms(t_emb0);

        let t_dsp0 = prof.then(std::time::Instant::now);
        let mut dsp_ticks = 0u64;
        let mut dsp_cycles = 0u64;
        let mut sub_ticks = [0u64; 3];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 8];

        for slab in &model.slabs {
            let mut sd = slab.desc_template;
            sd.pos = pos as u32;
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
                        pv: self.aux_buf.as_ptr() as *mut c_void,
                        n_len: aux_len * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h.as_ptr() as *mut c_void,
                        n_len: hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h_out.as_mut_ptr().cast(),
                        n_len: hs * 4,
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
            model.rpc.invoke(model.dsp_handle, 7, 4, 3, &mut args)?;
            if prof {
                dsp_cycles += stats[0];
                dsp_ticks += stats[1];
                sub_ticks[0] += stats[4];
                sub_ticks[1] += stats[5];
                sub_ticks[2] += stats[6];
            }
            self.h.copy_from_slice(&self.h_out);
        }
        if let (Some(moe_data), Some(moe_sess)) = (model.moe.as_ref(), self.moe.as_mut()) {
            moe_sess.run_single(
                &model,
                moe_data,
                pos,
                self.state_dsp_va,
                &self.aux_buf,
                &mut self.h,
            )?;
        }
        let dsp_wall_ms = crate::elapsed_ms(t_dsp0);

        let t_lm0 = prof.then(std::time::Instant::now);
        let mut lm_dsp_ticks = 0u64;
        let mut argmax_id = 0u32;
        let mut top2_res = crate::DspTop2::default();
        let use_top2 = top2_only && self.can_dsp_lm_top2();
        rmsnorm(&self.h, &model.final_norm, cfg.rms_norm_eps, &mut self.norm_buf);
        self.verify_norm[..hs].copy_from_slice(&self.norm_buf);
        if compute_logits {
            if use_top2 {
                let mut t2 = [crate::DspTop2::default(); 1];
                lm_dsp_ticks = model.invoke_dsp_mat_top2(
                    model.lm_head_dsp_va,
                    model.lm_head_striped,
                    model.lm_head_sc_off,
                    cfg.vocab_size,
                    hs,
                    1,
                    &self.norm_buf,
                    &mut t2,
                )?;
                top2_res = t2[0];
                argmax_id = top2_res.best_id;
            } else if model.lm_head_dsp_va != 0 {
                lm_dsp_ticks = model.invoke_dsp_mat(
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
        }
        let lm_ms = crate::elapsed_ms(t_lm0);
        if prof {
            if use_top2 {
                self.logits_hash = crate::hash_top2_entry(self.logits_hash, argmax_id, top2_res);
            } else {
                self.logits_hash = crate::hash_logits_slice(self.logits_hash, &self.logits);
            }
            self.prof_steps += 1;
            let dsp_kern_ms = crate::ticks_to_ms(dsp_ticks);
            let dsp_mhz = if dsp_ticks > 0 {
                (dsp_cycles as f64 / (dsp_ticks as f64 / 19_200_000.0)) / 1e6
            } else {
                0.0
            };
            eprintln!(
                "[qwen35 B=1 pos={pos}] emb={emb_ms:.1} dsp={dsp_kern_ms:.1}({dsp_mhz:.0}MHz) [dn={:.1} attn={:.1} mlp={:.1}] rpc={:.1} lm={lm_ms:.1}(dsp={:.1}) argmax=0.00",
                crate::ticks_to_ms(sub_ticks[0]),
                crate::ticks_to_ms(sub_ticks[1]),
                crate::ticks_to_ms(sub_ticks[2]),
                dsp_wall_ms - dsp_kern_ms,
                crate::ticks_to_ms(lm_dsp_ticks),
            );
        }

        self.pos += 1;
        self.verify_pending_batch = 0;
        if !self.aux_hidden_layers.is_empty() {
            self.aux_tap_rows = 1;
            self.aux_tap_host_synced.set(false);
        }
        self.logits_valid = compute_logits && !use_top2;
        Ok(argmax_id)
    }
}

