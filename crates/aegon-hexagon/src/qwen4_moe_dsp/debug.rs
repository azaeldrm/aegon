use super::*;

impl Qwen4MoeHexagonSession {
    fn dbg_probe_ctrl(
        model: &Qwen4MoeHexagonModel,
        flags: u32,
        tok_idx: u32,
        layer_or_n: u32,
        clear_log: bool,
        dsp_va: u32,
        n_bytes: u32,
        in_data: Option<&[u8]>,
        out_data: Option<&mut [u8]>,
    ) -> Result<(), String> {
        let desc = Qwen4PrefillDesc {
            op_code: 2,
            batch: tok_idx,
            flags,
            hs: layer_or_n,
            hc: u32::from(clear_log),
            gate_bytes: dsp_va,
            up_bytes: n_bytes,
            ..Default::default()
        };
        let mut dummy_out = [0u8; 4];
        let mut args: Vec<RemoteArg> = Vec::with_capacity(3);
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: (&desc as *const Qwen4PrefillDesc) as *mut c_void,
                n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
            },
        });
        if let Some(inp) = in_data {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: inp.as_ptr() as *mut c_void,
                    n_len: inp.len(),
                },
            });
        }
        let n_in = args.len() as u32;
        if let Some(out) = out_data {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: out.as_mut_ptr().cast(),
                    n_len: out.len(),
                },
            });
        } else {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: dummy_out.as_mut_ptr().cast(),
                    n_len: dummy_out.len(),
                },
            });
        }
        model.rpc.invoke(model.dsp_handle, 16, n_in, 1, &mut args)
    }

    pub(super) fn prefill_prof_enable(model: &Qwen4MoeHexagonModel) -> bool {
        Self::dbg_probe_ctrl(model, 8, 1, 0, false, 0, 0, None, None).is_ok()
    }

    pub(super) fn prefill_prof_read_clear(
        model: &Qwen4MoeHexagonModel,
        disable: bool,
    ) -> Option<[u64; Q4PT_COUNT]> {
        let mut ticks = [0u64; Q4PT_COUNT];
        // SAFETY: plain integers viewed as bytes for FastRPC output buffer.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                ticks.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(&ticks),
            )
        };
        let mode = if disable { 0u32 } else { 2u32 };
        Self::dbg_probe_ctrl(model, 8, mode, 0, false, 0, 0, None, Some(bytes))
            .ok()
            .map(|()| ticks)
    }

    pub(super) fn prefill_save_h_streams(
        model: &Qwen4MoeHexagonModel,
        buf: &mut [u8],
    ) -> Result<(), String> {
        Self::dbg_probe_ctrl(model, 9, 0, 0, false, 0, buf.len() as u32, None, Some(buf))
    }

    pub(super) fn prefill_restore_h_streams(
        model: &Qwen4MoeHexagonModel,
        buf: &[u8],
    ) -> Result<(), String> {
        Self::dbg_probe_ctrl(model, 9, 1, 0, false, 0, buf.len() as u32, Some(buf), None)
    }

    pub(super) fn prefill_save_layer_dn(
        &self,
        model: &Qwen4MoeHexagonModel,
        layer: usize,
        buf: &mut [u8],
    ) -> Result<(), String> {
        let ldesc = &model.layer_descs[layer];
        let qkv_dim = model.cfg.ssm_qkv_dim();
        let conv_bytes = 3 * qkv_dim * 4;
        let s_bytes = model.cfg.ssm_num_v_heads * model.cfg.ssm_state_size * model.cfg.ssm_v_head_dim() * 4;
        if buf.len() < conv_bytes + s_bytes {
            return Err("prefill_save_layer_dn buffer too small".into());
        }
        const CHUNK: usize = 256 * 1024;
        for (dst_off, n, out_off) in [
            (ldesc.state_conv_off, conv_bytes, 0usize),
            (ldesc.state_s_off, s_bytes, conv_bytes),
        ] {
            let mut rem = n;
            let mut cur = 0usize;
            while rem > 0 {
                let take = rem.min(CHUNK);
                let va = (self.state_dsp_va as u32) + dst_off + (cur as u32);
                Self::dbg_probe_ctrl(
                    model,
                    3,
                    0,
                    0,
                    false,
                    va,
                    take as u32,
                    None,
                    Some(&mut buf[out_off + cur..out_off + cur + take]),
                )?;
                cur += take;
                rem -= take;
            }
        }
        Ok(())
    }

    pub(super) fn prefill_restore_layer_dn(
        &self,
        model: &Qwen4MoeHexagonModel,
        layer: usize,
        buf: &[u8],
    ) -> Result<(), String> {
        let ldesc = &model.layer_descs[layer];
        let qkv_dim = model.cfg.ssm_qkv_dim();
        let conv_bytes = 3 * qkv_dim * 4;
        let s_bytes = model.cfg.ssm_num_v_heads * model.cfg.ssm_state_size * model.cfg.ssm_v_head_dim() * 4;
        if buf.len() < conv_bytes + s_bytes {
            return Err("prefill_restore_layer_dn buffer too small".into());
        }
        const CHUNK: usize = 256 * 1024;
        for (dst_off, n, in_off) in [
            (ldesc.state_conv_off, conv_bytes, 0usize),
            (ldesc.state_s_off, s_bytes, conv_bytes),
        ] {
            let mut rem = n;
            let mut cur = 0usize;
            while rem > 0 {
                let take = rem.min(CHUNK);
                let va = (self.state_dsp_va as u32) + dst_off + (cur as u32);
                Self::dbg_probe_ctrl(
                    model,
                    4,
                    0,
                    0,
                    false,
                    va,
                    take as u32,
                    Some(&buf[in_off + cur..in_off + cur + take]),
                    None,
                )?;
                cur += take;
                rem -= take;
            }
        }
        Ok(())
    }

    pub(super) fn report_trunk_steps(&self, label: &str) {
        let mut ticks = [0u64; Q4_TRUNK_STEPS.len() + 1];
        // SAFETY: plain integers, viewed as bytes for the call.
        let bytes = unsafe { std::slice::from_raw_parts_mut(ticks.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(&ticks)) };
        if Self::dbg_probe_ctrl(&self.model, 5, 0, 0, false, 0, 0, None, Some(bytes)).is_err() {
            return;
        }
        let layers = ticks[Q4_TRUNK_STEPS.len()];
        if layers == 0 {
            return;
        }
        let tokens = layers as f64 / self.model.cfg.num_hidden_layers as f64;
        let steps: Vec<String> = Q4_TRUNK_STEPS
            .iter()
            .zip(&ticks)
            .map(|(name, &t)| format!("{name} {:.2}", utimer_ns(t) as f64 / 1e6 / tokens))
            .collect();
        eprintln!("[moe-prof {label} trunk] tokens={tokens:.0} ms: {}", steps.join(" | "));
    }

    pub(super) fn save_deltanet_state_for_debug(&self, model: &Qwen4MoeHexagonModel) -> Result<Vec<u8>, String> {
        let total: usize = model.restore_entries.iter().map(|e| e.n_bytes as usize).sum();
        let mut buf = vec![0u8; total];
        let mut off = 0usize;
        const CHUNK: usize = 256 * 1024;
        for e in &model.restore_entries {
            let n = e.n_bytes as usize;
            let mut rem = n;
            let mut cur = 0usize;
            while rem > 0 {
                let take = rem.min(CHUNK);
                let va = (self.state_dsp_va as u32) + e.dst_off + (cur as u32);
                Self::dbg_probe_ctrl(
                    model,
                    3,
                    0,
                    0,
                    false,
                    va,
                    take as u32,
                    None,
                    Some(&mut buf[off + cur..off + cur + take]),
                )?;
                cur += take;
                rem -= take;
            }
            off += n;
        }
        Ok(buf)
    }

    pub(super) fn restore_deltanet_state_for_debug(
        &self,
        model: &Qwen4MoeHexagonModel,
        buf: &[u8],
    ) -> Result<(), String> {
        let mut off = 0usize;
        const CHUNK: usize = 256 * 1024;
        for e in &model.restore_entries {
            let n = e.n_bytes as usize;
            let mut rem = n;
            let mut cur = 0usize;
            while rem > 0 {
                let take = rem.min(CHUNK);
                let va = (self.state_dsp_va as u32) + e.dst_off + (cur as u32);
                Self::dbg_probe_ctrl(
                    model,
                    4,
                    0,
                    0,
                    false,
                    va,
                    take as u32,
                    Some(&buf[off + cur..off + cur + take]),
                    None,
                )?;
                cur += take;
                rem -= take;
            }
            off += n;
        }
        Ok(())
    }

    fn read_dbg_log(&self, model: &Qwen4MoeHexagonModel) -> Result<Vec<Qwen4DbgEntry>, String> {
        let n_layers = model.cfg.num_hidden_layers.min(Q4_DBG_MAX_LAYERS);
        let n_entries = n_layers * Q4_DBG_MAX_TOKS * Q4_DBG_NUM_STAGES;
        let mut entries = vec![Qwen4DbgEntry::default(); n_entries];
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                entries.as_mut_ptr() as *mut u8,
                n_entries * std::mem::size_of::<Qwen4DbgEntry>(),
            )
        };
        Self::dbg_probe_ctrl(
            model,
            2,
            0,
            n_layers as u32,
            false,
            0,
            0,
            None,
            Some(out_bytes),
        )?;
        Ok(entries)
    }

    pub(super) fn forward_verify_batch_debug(
        &mut self,
        model: &Arc<Qwen4MoeHexagonModel>,
        tokens: &[u32],
        logits_out: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        let b = tokens.len();
        let pos0 = self.pos;
        let vocab = model.cfg.vocab_size;
        let saved_h = self.h_streams.clone();
        let saved_ple = self.ple_state.clone();
        let saved_dn = self.save_deltanet_state_for_debug(model)?;

        let mut single_logits: Vec<Vec<f32>> = Vec::with_capacity(b);
        Self::dbg_probe_ctrl(model, 1, 0, 0, true, 0, 0, None, None)?;
        for (t, &tok) in tokens.iter().enumerate() {
            Self::dbg_probe_ctrl(model, 1, t as u32, 0, false, 0, 0, None, None)?;
            self.forward_token(tok, true)?;
            single_logits.push(self.logits.clone());
        }
        let single_log = self.read_dbg_log(model)?;
        Self::dbg_probe_ctrl(model, 0, 0, 0, false, 0, 0, None, None)?;

        self.pos = pos0;
        self.h_streams.copy_from_slice(&saved_h);
        self.ple_state = saved_ple;
        self.restore_deltanet_state_for_debug(model, &saved_dn)?;

        let mut h_streams_b = std::mem::take(&mut self.verify_h_streams_b);
        let mut aux_b = std::mem::take(&mut self.verify_aux_b);
        let mut routes = [Qwen4RouteOut::default(); MAX_VERIFY_BATCH];

        Self::dbg_probe_ctrl(model, 1, 0, 0, true, 0, 0, None, None)?;
        let run_res = self.run_method16_chunk(
            model,
            tokens,
            pos0,
            true,
            true,
            &mut h_streams_b,
            &mut aux_b,
            &mut routes[..b],
        );
        let batch_log = self.read_dbg_log(model);
        let _ = Self::dbg_probe_ctrl(model, 0, 0, 0, false, 0, 0, None, None);

        self.verify_h_streams_b = h_streams_b;
        self.verify_aux_b = aux_b;
        let _ = run_res?;
        let batch_log = batch_log?;

        self.compute_final_logits_batch(model, b)?;
        self.verify_logits_valid = true;
        if logits_out.len() < b {
            logits_out.resize_with(b, || vec![0.0f32; vocab]);
        }
        let mut running_h = self.logits_hash;
        for t in 0..b {
            if logits_out[t].len() != vocab {
                logits_out[t].resize(vocab, 0.0f32);
            }
            logits_out[t].copy_from_slice(&self.verify_logits_batch[t * vocab..(t + 1) * vocab]);
            if self.logits_hash_enabled && t < MAX_VERIFY_BATCH {
                running_h = logits_hash_fold(running_h, &logits_out[t]);
                self.verify_hashes_after[t] = running_h;
            }
        }
        if self.logits_hash_enabled {
            self.verify_hashes_len = b.min(MAX_VERIFY_BATCH);
        }

        let n_layers = model.cfg.num_hidden_layers.min(Q4_DBG_MAX_LAYERS);
        let mut first_diff: Option<(usize, usize, usize, Qwen4DbgEntry, Qwen4DbgEntry)> = None;
        'outer: for l in 0..n_layers {
            for s in 0..Q4_DBG_STAGE_NAMES.len() {
                for t in 0..b.min(Q4_DBG_MAX_TOKS) {
                    let idx = (l * Q4_DBG_MAX_TOKS + t) * Q4_DBG_NUM_STAGES + s;
                    if single_log[idx] != batch_log[idx] {
                        first_diff = Some((l, t, s, single_log[idx], batch_log[idx]));
                        break 'outer;
                    }
                }
            }
        }
        let mut logit_diffs = 0usize;
        let mut first_logit_diff: Option<(usize, usize, f32, f32)> = None;
        for t in 0..b {
            for v in 0..vocab {
                if single_logits[t][v].to_bits() != logits_out[t][v].to_bits() {
                    logit_diffs += 1;
                    if first_logit_diff.is_none() {
                        first_logit_diff = Some((t, v, single_logits[t][v], logits_out[t][v]));
                    }
                }
            }
        }
        if let Some((l, t, s, se, be)) = first_diff {
            eprintln!(
                "[aegon-qwen4-verify-debug] pos={} B={} FIRST_MISMATCH layer={} tok={} stage={} single=(hash={:#018x},first={:#010x},n={}) batch=(hash={:#018x},first={:#010x},n={}) logit_diffs={}",
                pos0,
                b,
                l,
                t,
                Q4_DBG_STAGE_NAMES[s],
                se.hash,
                se.first_bits,
                se.count,
                be.hash,
                be.first_bits,
                be.count,
                logit_diffs
            );
        } else if let Some((t, v, sf, bf)) = first_logit_diff {
            eprintln!(
                "[aegon-qwen4-verify-debug] pos={} B={} ALL_40_LAYERS_EXACT but LM_HEAD_MISMATCH tok={} vocab={} single={} ({:#010x}) batch={} ({:#010x}) total_logit_diffs={}",
                pos0,
                b,
                t,
                v,
                sf,
                sf.to_bits(),
                bf,
                bf.to_bits(),
                logit_diffs
            );
        } else {
            eprintln!(
                "[aegon-qwen4-verify-debug] pos={} B={} EXACT (0 bit diffs across all {} layers x 7 stages + {}x{} logits)",
                pos0, b, n_layers, b, vocab
            );
        }

        self.pos = pos0 + b;
        self.last_verify_batch = b;
        if self.profile {
            self.prof_tokens += b as u64;
        }
        Ok(())
    }
}
