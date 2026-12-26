use super::*;

impl Qwen35HexagonSession {
    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        batch_len >= 1
            && batch_len <= self.model.max_verify_batch
            && self.pos + batch_len <= self.max_ctx
            && self.state_dsp_va != 0
            && self.model.restore_entries.len() <= MAX_RESTORE_ENTRIES
            && self
                .moe
                .as_ref()
                .map(|m| batch_len <= m.max_prefill_batch)
                .unwrap_or(true)
    }

    #[inline]
    pub(super) fn can_dsp_lm_top2(&self) -> bool {
        self.hex_argmax && !self.model.lm_head_is_q3 && self.model.lm_head_dsp_va != 0
    }

    #[inline]
    pub(super) fn can_dsp_onecall(&self) -> bool {
        self.moe.is_none()
            && self.hex_onecall
            && self.can_dsp_lm_top2()
            && self.state_dsp_va != 0
            && self.model.meta_dsp_va != 0
    }

    pub(super) fn run_onecall_step(&mut self, tokens: &[u32], out_tokens: &mut [u32], is_verify: bool) -> Result<(), String> {
        let b = tokens.len();
        let max_b = self.model.max_verify_batch;
        if b < 1 || b > max_b {
            return Err(format!("Qwen35 run_onecall_step expects 1..={max_b} tokens"));
        }
        debug_assert!(out_tokens.len() >= b);
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let rope0 = self.next_rope_pos()?;
        let hs = self.model.cfg.hidden_size;
        let aux_per_tok = if self.model.sliding_inv_freq.is_some() { 256 } else { 128 };
        if b >= 2 {
            self.ensure_verify_bufs(false)?;
        } else {
            grow_zeroed(&mut self.verify_h_in, max_b * hs);
            grow_zeroed(&mut self.verify_aux, max_b * aux_per_tok);
        }
        self.ensure_aux_tap_active()?;

        let prof = self.profile;
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let vocab = cfg.vocab_size;

        let t_emb0 = prof.then(std::time::Instant::now);
        let mut ropes = [[0u32; 3]; MAX_VERIFY_BATCH];
        for t in 0..b {
            model.weights.lookup_row_f32(
                "token_embd.weight",
                tokens[t] as usize,
                &mut self.verify_h_in[t * hs..(t + 1) * hs],
            )?;
            let r_cur = rope0 + t as u32;
            ropes[t] = [r_cur; 3];
        }
        let aux_len = fill_qwen35_aux_batch(&model, &ropes[..b], &mut self.verify_aux);
        let emb_ms = crate::elapsed_ms(t_emb0);

        let desc = crate::DenseStepDesc {
            arch: crate::DENSE_ARCH_QWEN35,
            batch: b as u32,
            pos0: pos0 as u32,
            num_slabs: model.slabs.len() as u32,
            hidden_size: hs as u32,
            vocab_size: vocab as u32,
            num_layers: cfg.num_hidden_layers as u32,
            ple_dim: 0,
            rms_norm_eps: cfg.rms_norm_eps,
            mp_scale: 0.0,
            inv_sqrt2: 0.0,
            slab_descs_dsp_va: model.meta_dsp_va as u32,
            kv_state_dsp_va: self.state_dsp_va as u32,
            snap_dsp_va: if b >= 2 { self.snap_dsp_va as u32 } else { 0 },
            snap_step_stride: if b >= 2 { model.snap_step_stride as u32 } else { 0 },
            final_norm_dsp_va: (model.meta_dsp_va + model.meta_final_norm_off as u64) as u32,
            ple_norm_dsp_va: 0,
            ple_mp_dsp_va: 0,
            ple_mp_is_q3: 0,
            ple_mp_hi_off: 0,
            ple_mp_sc_off: 0,
            lm_head_dsp_va: model.lm_head_dsp_va as u32,
            lm_head_sc_off: model.lm_head_sc_off,
            flags: if model.lm_head_striped { crate::DENSE_STEP_FLAG_LM_HEAD_STRIPED } else { 0 },
        };
        let mut stats = [0u64; 16];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const crate::DenseStepDesc as *mut crate::DenseStepDesc).cast(),
                    n_len: std::mem::size_of::<crate::DenseStepDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_aux.as_ptr() as *mut c_void,
                    n_len: aux_len * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_h_in.as_ptr() as *mut c_void,
                    n_len: b * hs * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_norm.as_mut_ptr().cast(),
                    n_len: b * hs * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_top2.as_mut_ptr().cast(),
                    n_len: b * std::mem::size_of::<crate::DspTop2>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&stats),
                },
            },
        ];
        let t_call0 = prof.then(std::time::Instant::now);
        model.rpc.invoke(model.dsp_handle, 29, 3, 3, &mut args)?;
        let call_wall_ms = crate::elapsed_ms(t_call0);

        for t in 0..b {
            out_tokens[t] = self.verify_top2[t].best_id;
        }
        self.pos += b;
        self.verify_pending_batch = if is_verify { b } else { 0 };
        if !self.aux_hidden_layers.is_empty() {
            self.aux_tap_rows = b;
            self.aux_tap_host_synced.set(false);
        }
        self.logits_valid = false;

        if prof {
            for t in 0..b {
                self.logits_hash =
                    crate::hash_top2_entry(self.logits_hash, out_tokens[t], self.verify_top2[t]);
            }
            self.prof_steps += 1;
            let total_dsp_ms = crate::ticks_to_ms(stats[1]);
            let lm_dsp_ms = crate::ticks_to_ms(stats[3]);
            let slabs_dsp_ms = crate::ticks_to_ms(stats[11]);
            let dsp_mhz = if stats[1] > 0 {
                (stats[0] as f64 / (stats[1] as f64 / 19_200_000.0)) / 1e6
            } else {
                0.0
            };
            eprintln!(
                "[qwen35 B={b} pos={pos0}] emb={emb_ms:.1} dsp={slabs_dsp_ms:.1}({dsp_mhz:.0}MHz) [dn={:.1} attn={:.1} mlp={:.1}] rpc={:.1} lm={lm_dsp_ms:.1}(dsp={lm_dsp_ms:.1}) argmax=0.00",
                crate::ticks_to_ms(stats[4]),
                crate::ticks_to_ms(stats[5]),
                crate::ticks_to_ms(stats[6]),
                call_wall_ms - total_dsp_ms,
            );
        }
        Ok(())
    }

    pub(super) fn ensure_verify_bufs(&mut self, need_logits_batch: bool) -> Result<(), String> {
        let hs = self.model.cfg.hidden_size;
        let vocab = self.model.cfg.vocab_size;
        let max_b = self.model.max_verify_batch;
        let aux_per_tok = if self.model.sliding_inv_freq.is_some() { 256 } else { 128 };
        grow_zeroed(&mut self.verify_h_in, max_b * hs);
        grow_zeroed(&mut self.verify_h_out, max_b * hs);
        grow_zeroed(&mut self.verify_norm, max_b * hs);
        grow_zeroed(&mut self.verify_aux, max_b * aux_per_tok);
        if need_logits_batch && self.logits_batch.len() < max_b * vocab {
            self.logits_batch.resize(max_b * vocab, 0.0f32);
        }
        if self.snap_ptr.is_null() && self.model.snap_step_stride > 0 {
            let snap_size = align_up(
                ((max_b - 1) * self.model.snap_step_stride) as u64,
                4096,
            ) as usize;
            let ptr = self.model.rpc.alloc_rpcmem(snap_size)?;
            let fd = match self.model.rpc.to_fd(ptr) {
                Ok(fd) => fd,
                Err(e) => {
                    self.model.rpc.free_rpcmem(ptr);
                    return Err(e);
                }
            };
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: snap_size } }];
            let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args);
            match self.model.rpc.map_static(fd, ptr as u64, snap_size) {
                Ok(rva) if rva != 0 && rva.saturating_add(snap_size as u64) <= u32::MAX as u64 => {
                    self.snap_ptr = ptr;
                    self.snap_size = snap_size;
                    self.snap_dsp_va = rva;
                }
                Ok(rva) => {
                    if rva != 0 {
                        self.model.rpc.unmap_static(rva, snap_size);
                    }
                    self.model.rpc.free_rpcmem(ptr);
                    return Err("failed to map Qwen3.5 DeltaNet snapshot buffer into 32-bit DSP VA".into());
                }
                Err(e) => {
                    self.model.rpc.free_rpcmem(ptr);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn next_rope_pos(&self) -> Result<u32, String> {
        let p = self.pos as i64 + self.rope_delta;
        if p < 0 {
            return Err(format!("invalid negative rotary position {p}"));
        }
        Ok(p as u32)
    }

    pub(super) fn forward_verify_batch_raw(&mut self, tokens: &[u32], want_full_logits: bool) -> Result<Option<Qwen35VerifyProf>, String> {
        let b = tokens.len();
        let max_b = self.model.max_verify_batch;
        if b < 1 || b > max_b {
            return Err(format!("Qwen35 forward_verify_batch expects 1..={max_b} tokens"));
        }
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let rope0 = self.next_rope_pos()?;
        let use_top2 = !want_full_logits && self.can_dsp_lm_top2();
        if let Some(ref mut moe) = self.moe {
            moe.pause_step_link()?;
        }
        self.ensure_verify_bufs(!use_top2)?;
        self.ensure_aux_tap_active()?;

        let prof = self.profile;
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;

        let t_emb0 = prof.then(std::time::Instant::now);
        let mut ropes = [[0u32; 3]; MAX_VERIFY_BATCH];
        for t in 0..b {
            model.weights.lookup_row_f32(
                "token_embd.weight",
                tokens[t] as usize,
                &mut self.verify_h_in[t * hs..(t + 1) * hs],
            )?;
            let r_cur = rope0 + t as u32;
            ropes[t] = [r_cur; 3];
        }
        let aux_len = fill_qwen35_aux_batch(&model, &ropes[..b], &mut self.verify_aux);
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
            sd.pos = pos0 as u32;
            sd.state_dsp_va = self.state_dsp_va as u32;
            if b >= 2 && self.snap_dsp_va != 0 {
                sd.snap_dsp_va = self.snap_dsp_va as u32;
                sd.snap_step_stride = model.snap_step_stride as u32;
            }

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
                        pv: self.verify_aux.as_ptr() as *mut c_void,
                        n_len: aux_len * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_h_in.as_ptr() as *mut c_void,
                        n_len: b * hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_h_out.as_mut_ptr().cast(),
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
            model.rpc.invoke(model.dsp_handle, 12, 4, 3, &mut args)?;
            if prof {
                dsp_cycles += stats[0];
                dsp_ticks += stats[1];
                sub_ticks[0] += stats[4];
                sub_ticks[1] += stats[5];
                sub_ticks[2] += stats[6];
            }
            self.verify_h_in[..b * hs].copy_from_slice(&self.verify_h_out[..b * hs]);
        }
        if let (Some(moe_data), Some(moe_sess)) = (model.moe.as_ref(), self.moe.as_mut()) {
            let (sva, sstride) = if b >= 2 && self.snap_dsp_va != 0 {
                (self.snap_dsp_va, model.snap_step_stride)
            } else {
                (0u64, 0usize)
            };
            moe_sess.run_batch(
                &model,
                moe_data,
                pos0,
                b,
                self.state_dsp_va,
                sva,
                sstride,
                &self.verify_aux[..b * 128],
                &mut self.verify_h_in[..b * hs],
                true,
            )?;
        }
        let dsp_wall_ms = crate::elapsed_ms(t_dsp0);

        let t_lm0 = prof.then(std::time::Instant::now);
        let mut lm_dsp_ticks = 0u64;
        for t in 0..b {
            rmsnorm(
                &self.verify_h_in[t * hs..(t + 1) * hs],
                &model.final_norm,
                cfg.rms_norm_eps,
                &mut self.verify_norm[t * hs..(t + 1) * hs],
            );
        }

        if use_top2 {
            lm_dsp_ticks = model.invoke_dsp_mat_top2(
                model.lm_head_dsp_va,
                model.lm_head_striped,
                model.lm_head_sc_off,
                vocab,
                hs,
                b,
                &self.verify_norm,
                &mut self.verify_top2[..b],
            )?;
        } else if model.lm_head_dsp_va != 0 {
            lm_dsp_ticks = model.invoke_dsp_mat(
                model.lm_head_dsp_va,
                model.lm_head_is_q3,
                model.lm_head_striped,
                model.lm_head_hi_off,
                model.lm_head_sc_off,
                vocab,
                hs,
                b,
                &self.verify_norm,
                &mut self.logits_batch,
            )?;
        } else {
            let lm_view = model.weights.matrix(&model.lm_head_name)?;
            for t in 0..b {
                let nt = &self.verify_norm[t * hs..(t + 1) * hs];
                quantize_act_q8_g32(nt, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                gemv_view_pool(
                    &self.cpu_pool,
                    lm_view,
                    nt,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.logits_batch[t * vocab..(t + 1) * vocab],
                );
            }
        }
        let lm_ms = crate::elapsed_ms(t_lm0);

        self.pos += b;
        self.verify_pending_batch = b;
        if !self.aux_hidden_layers.is_empty() {
            self.aux_tap_rows = b;
            self.aux_tap_host_synced.set(false);
        }
        self.logits_valid = false;
        Ok(prof.then(|| Qwen35VerifyProf {
            pos0,
            b,
            emb_ms,
            dsp_wall_ms,
            dsp_ticks,
            dsp_cycles,
            sub_ticks,
            lm_ms,
            lm_dsp_ms: crate::ticks_to_ms(lm_dsp_ticks),
        }))
    }

    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let vp = self.forward_verify_batch_raw(tokens, true)?;
        let b = tokens.len();
        let vocab = self.model.cfg.vocab_size;

        let t_post0 = vp.as_ref().map(|_| std::time::Instant::now());
        if out_logits.len() < b {
            out_logits.resize_with(b, || vec![0.0f32; vocab]);
        }
        for t in 0..b {
            if out_logits[t].len() != vocab {
                out_logits[t].resize(vocab, 0.0f32);
            }
            out_logits[t].copy_from_slice(&self.logits_batch[t * vocab..(t + 1) * vocab]);
        }
        if let Some(vp) = vp {
            let post_ms = crate::elapsed_ms(t_post0);
            for t in 0..b {
                self.logits_hash = crate::hash_logits_slice(self.logits_hash, &out_logits[t]);
            }
            self.prof_steps += 1;
            vp.emit(post_ms, 0.0);
        }
        Ok(())
    }

    pub fn forward_verify_batch_greedy(
        &mut self,
        tokens: &[u32],
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let b = tokens.len();
        let max_b = self.model.max_verify_batch;
        if b < 1 || b > max_b {
            return Err(format!("Qwen35 forward_verify_batch expects 1..={max_b} tokens"));
        }
        if self.can_dsp_onecall() {
            out_tokens.resize(b, 0);
            return self.run_onecall_step(tokens, out_tokens, true);
        }
        let use_top2 = self.can_dsp_lm_top2();
        let vp = self.forward_verify_batch_raw(tokens, !use_top2)?;
        let vocab = self.model.cfg.vocab_size;
        let t_am0 = vp.as_ref().map(|_| std::time::Instant::now());
        out_tokens.clear();
        out_tokens.reserve(b);
        if use_top2 {
            for t in 0..b {
                out_tokens.push(self.verify_top2[t].best_id);
            }
            if let Some(vp) = vp {
                let am_ms = crate::elapsed_ms(t_am0);
                for t in 0..b {
                    self.logits_hash =
                        crate::hash_top2_entry(self.logits_hash, out_tokens[t], self.verify_top2[t]);
                }
                self.prof_steps += 1;
                vp.emit(0.0, am_ms);
            }
        } else {
            for t in 0..b {
                let row = &self.logits_batch[t * vocab..(t + 1) * vocab];
                out_tokens.push(crate::gemma4_dsp::argmax_raw(row));
            }
            if let Some(vp) = vp {
                let am_ms = crate::elapsed_ms(t_am0);
                self.logits_hash = crate::hash_logits_slice(self.logits_hash, &self.logits_batch[..b * vocab]);
                self.prof_steps += 1;
                vp.emit(0.0, am_ms);
            }
        }
        Ok(())
    }

    pub fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        self.forward_verify_batch_greedy(tokens, out_tokens)
    }

    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        debug_assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
        if keep_tokens < 1 || keep_tokens > batch_len {
            return Err(format!(
                "commit_verify invalid keep_tokens={keep_tokens} for batch_len={batch_len}"
            ));
        }
        if self.verify_pending_batch != batch_len {
            return Err(format!(
                "commit_verify called without matching pending verify batch (pending={}, got={batch_len})",
                self.verify_pending_batch
            ));
        }
        self.verify_pending_batch = 0;
        let pos0 = self.pos - batch_len;
        self.pos = pos0 + keep_tokens;
        if keep_tokens == batch_len {
            return Ok(());
        }
        let need_rec_restore = !self.model.restore_entries.is_empty();
        let need_sliding_restore = self
            .model
            .sliding_restore_layers
            .iter()
            .any(|sl| pos0 + batch_len > sl.cap);
        if !need_rec_restore && !need_sliding_restore {
            return Ok(());
        }
        if self.state_dsp_va == 0 || self.snap_dsp_va == 0 {
            return Err("Qwen3.5 verify rollback requires statically mapped DSP VA".into());
        }

        let invoke_restore = |slot_idx: usize, entries: &[Qwen35RestoreEntry]| -> Result<(), String> {
            let slot_off = slot_idx * self.model.snap_step_stride;
            for chunk in entries.chunks(MAX_RESTORE_ENTRIES) {
                let mut desc = Qwen35RestoreDesc {
                    state_dsp_va: self.state_dsp_va as u32,
                    snap_slot_dsp_va: (self.snap_dsp_va as u32) + slot_off as u32,
                    num_entries: chunk.len() as u32,
                    _pad: 0,
                    entries: [Qwen35RestoreEntry::default(); MAX_RESTORE_ENTRIES],
                };
                desc.entries[..chunk.len()].copy_from_slice(chunk);
                let mut stats = [0u64; 2];
                let mut args = [
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: (&desc as *const Qwen35RestoreDesc as *mut Qwen35RestoreDesc).cast(),
                            n_len: std::mem::size_of::<Qwen35RestoreDesc>(),
                        },
                    },
                    RemoteArg {
                        buf: RemoteBuf {
                            pv: stats.as_mut_ptr().cast(),
                            n_len: std::mem::size_of_val(&stats),
                        },
                    },
                ];
                self.model.rpc.invoke(self.model.dsp_handle, 18, 1, 1, &mut args)?;
            }
            Ok(())
        };

        if need_rec_restore {
            invoke_restore(keep_tokens - 1, &self.model.restore_entries)?;
        }

        if need_sliding_restore {
            let n_kv = self.model.cfg.num_key_value_heads;
            let hd = self.model.cfg.head_dim;
            let per_head = if self.model.kv_format == KvFormat::Q8G32 { 4 } else { 2 };
            let mut sw_entries =
                Vec::with_capacity(self.model.sliding_restore_layers.len() * n_kv * per_head);
            for t in keep_tokens..batch_len {
                let abs_pos = pos0 + t;
                build_sliding_restore_entries(
                    &self.model.sliding_restore_layers,
                    self.model.kv_format,
                    n_kv,
                    hd,
                    abs_pos,
                    &mut sw_entries,
                );
                if !sw_entries.is_empty() {
                    invoke_restore(t - 1, &sw_entries)?;
                }
            }
        }
        Ok(())
    }

}
