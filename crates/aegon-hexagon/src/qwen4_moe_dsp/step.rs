use super::*;

fn run_ple_layer_batch_core(
    cfg: &Qwen4MoeConfig,
    pool: &CpuPool,
    ple_st: &mut PleState,
    ple_w: &PleLayerWeights,
    chunk_toks: &[u32],
    key_n_b: &[f32],
    val_b: &[f32],
    h_streams_b: &mut [f32],
) {
    let batch = chunk_toks.len();
    let hs = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_hs = cfg.hc_hidden_size();
    let eps = cfg.rms_norm_eps;
    let k_sz = cfg.ple_conv_kernel;
    assert_eq!(k_sz, 4);

    for &tok in chunk_toks {
        ple_st.prev_tokens = next_prev_tokens(cfg, tok, ple_st.prev_tokens);
    }

    let mut gv_all = vec![0.0f32; batch * hc_hs];
    let mut gv_n_all = vec![0.0f32; batch * hc_hs];
    let inv_sqrt_hs = 1.0 / (hs as f32).sqrt();

    struct Phase1Ctx<'a> {
        h_streams_ptr: *const f32,
        key_n_ptr: *const f32,
        val_ptr: *const f32,
        gv_ptr: *mut f32,
        gv_n_ptr: *mut f32,
        norm_query: &'a [f32],
        norm_conv: &'a [f32],
        batch: usize,
        hs: usize,
        hc: usize,
        hc_hs: usize,
        eps: f32,
        inv_sqrt_hs: f32,
    }
    fn phase1_worker(tid: usize, nt: usize, ctx_ptr: usize) {
        // SAFETY: `ctx_ptr` points to `Phase1Ctx` on the caller stack for `dispatch`.
        let ctx = unsafe { &*(ctx_ptr as *const Phase1Ctx<'_>) };
        let mut query_n = vec![0.0f32; ctx.hc_hs];
        let chunk = ctx.batch.div_ceil(nt);
        let t0 = (tid * chunk).min(ctx.batch);
        let t1 = (t0 + chunk).min(ctx.batch);
        for t in t0..t1 {
            let h_off = t * ctx.hc_hs;
            let v_off = t * ctx.hs;
            // SAFETY: each `t` is assigned to exactly one worker, so slices are disjoint.
            unsafe {
                let h_t = std::slice::from_raw_parts(ctx.h_streams_ptr.add(h_off), ctx.hc_hs);
                let kn_t = std::slice::from_raw_parts(ctx.key_n_ptr.add(h_off), ctx.hc_hs);
                let val_t = std::slice::from_raw_parts(ctx.val_ptr.add(v_off), ctx.hs);
                let gv_t = std::slice::from_raw_parts_mut(ctx.gv_ptr.add(h_off), ctx.hc_hs);
                let gv_n_t = std::slice::from_raw_parts_mut(ctx.gv_n_ptr.add(h_off), ctx.hc_hs);
                group_rmsnorm(h_t, ctx.norm_query, ctx.hs, ctx.eps, &mut query_n);
                for s in 0..ctx.hc {
                    let off = s * ctx.hs;
                    let mut dot = 0.0f32;
                    for d in 0..ctx.hs {
                        dot += kn_t[off + d] * query_n[off + d];
                    }
                    let g_raw = dot * ctx.inv_sqrt_hs;
                    let g_sign = if g_raw > 0.0 {
                        1.0
                    } else if g_raw < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    let g = g_raw.abs().max(1e-6).sqrt() * g_sign;
                    let sig = sigmoid(g);
                    for d in 0..ctx.hs {
                        gv_t[off + d] = sig * val_t[d];
                    }
                }
                group_rmsnorm(gv_t, ctx.norm_conv, ctx.hs, ctx.eps, gv_n_t);
            }
        }
    }
    let p1_ctx = Phase1Ctx {
        h_streams_ptr: h_streams_b.as_ptr(),
        key_n_ptr: key_n_b.as_ptr(),
        val_ptr: val_b.as_ptr(),
        gv_ptr: gv_all.as_mut_ptr(),
        gv_n_ptr: gv_n_all.as_mut_ptr(),
        norm_query: &ple_w.norm_query,
        norm_conv: &ple_w.norm_conv,
        batch,
        hs,
        hc,
        hc_hs,
        eps,
        inv_sqrt_hs,
    };
    pool.dispatch(&p1_ctx, phase1_worker);

    let dil = ple_st.dilation;
    let st_len = ple_st.state_len;
    let init_ring_pos = ple_st.ring_pos;

    struct Phase2Ctx<'a> {
        conv_hist_ptr: *mut f32,
        h_streams_ptr: *mut f32,
        gv_ptr: *const f32,
        gv_n_ptr: *const f32,
        conv1d: &'a [f32],
        batch: usize,
        hc_hs: usize,
        k_sz: usize,
        dil: usize,
        st_len: usize,
        init_ring_pos: usize,
    }
    fn phase2_worker(tid: usize, nt: usize, ctx_ptr: usize) {
        // SAFETY: `ctx_ptr` points to `Phase2Ctx` on the caller stack for `dispatch`.
        let ctx = unsafe { &*(ctx_ptr as *const Phase2Ctx<'_>) };
        let chunk = ctx.hc_hs.div_ceil(nt);
        let c0 = (tid * chunk).min(ctx.hc_hs);
        let c1 = (c0 + chunk).min(ctx.hc_hs);
        let mut r0 = ctx.init_ring_pos;
        for t in 0..ctx.batch {
            let r1 = (r0 + ctx.dil) % ctx.st_len;
            let r2 = (r0 + 2 * ctx.dil) % ctx.st_len;
            let h_base = t * ctx.hc_hs;
            let p0 = r0 * ctx.hc_hs;
            let p1 = r1 * ctx.hc_hs;
            let p2 = r2 * ctx.hc_hs;
            for c in c0..c1 {
                let w = &ctx.conv1d[c * ctx.k_sz..(c + 1) * ctx.k_sz];
                // SAFETY: each worker owns a disjoint channel range `c0..c1`.
                unsafe {
                    let ch0 = *ctx.conv_hist_ptr.add(p0 + c);
                    let ch1 = *ctx.conv_hist_ptr.add(p1 + c);
                    let ch2 = *ctx.conv_hist_ptr.add(p2 + c);
                    let gvn = *ctx.gv_n_ptr.add(h_base + c);
                    let gv = *ctx.gv_ptr.add(h_base + c);
                    let conv = w[0] * ch0 + w[1] * ch1 + w[2] * ch2 + w[3] * gvn;
                    *ctx.h_streams_ptr.add(h_base + c) += gv + silu(conv);
                    *ctx.conv_hist_ptr.add(p0 + c) = gvn;
                }
            }
            r0 = (r0 + 1) % ctx.st_len;
        }
    }
    let p2_ctx = Phase2Ctx {
        conv_hist_ptr: ple_st.conv_hist.as_mut_ptr(),
        h_streams_ptr: h_streams_b.as_mut_ptr(),
        gv_ptr: gv_all.as_ptr(),
        gv_n_ptr: gv_n_all.as_ptr(),
        conv1d: &ple_w.conv1d,
        batch,
        hc_hs,
        k_sz,
        dil,
        st_len,
        init_ring_pos,
    };
    pool.dispatch(&p2_ctx, phase2_worker);
    ple_st.ring_pos = (init_ring_pos + batch) % st_len;
}

impl Qwen4MoeHexagonSession {
    pub(super) fn run_ple_layer(&mut self, token_id: u32, ple_w: &PleLayerWeights, prep: &NgramPrep) -> Result<(), String> {
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;

        let t_prof = moe_prof::start();
        let ple_st = self.ple_state.as_mut().ok_or("missing PLE state")?;
        ple_st.prev_tokens = next_prev_tokens(cfg, token_id, ple_st.prev_tokens);
        group_rmsnorm(&self.h_streams, &ple_w.norm_query, hs, eps, &mut self.ple_query_n);

        let inv_sqrt_hs = 1.0 / (hs as f32).sqrt();
        for s in 0..hc {
            let off = s * hs;
            let mut dot = 0.0f32;
            for d in 0..hs {
                dot += prep.key_n[off + d] * self.ple_query_n[off + d];
            }
            let g_raw = dot * inv_sqrt_hs;
            let g_sign = if g_raw > 0.0 { 1.0 } else if g_raw < 0.0 { -1.0 } else { 0.0 };
            let g = g_raw.abs().max(1e-6).sqrt() * g_sign;
            let sig = sigmoid(g);
            for d in 0..hs {
                self.ple_gv[off + d] = sig * prep.val[d];
            }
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
            self.h_streams[c] += self.ple_gv[c] + silu(conv);
        }

        ple_st.conv_hist[r0 * hc_hs..(r0 + 1) * hc_hs].copy_from_slice(&self.ple_gv_n);
        ple_st.ring_pos = (r0 + 1) % st_len;
        if let Some(t) = t_prof {
            moe_prof::NGRAM_ROWS.add(t);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn start_ngram_prep(&self, tokens: &[u32]) -> NgramAhead {
        self.start_ngram_prep_ex(tokens, false)
    }

    pub(super) fn start_ngram_prep_ex(&self, tokens: &[u32], lookup_only: bool) -> NgramAhead {
        let first = self.model.ple_weights.iter().position(|w| w.is_some());
        let (Some(layer), Some(st)) = (first, &self.ple_state) else { return NgramAhead(None) };
        if let Some(ref worker) = self.ngram_worker {
            return worker.submit(layer, tokens, st.prev_tokens, lookup_only);
        }
        NgramAhead(None)
    }

    pub(super) fn run_ple_layer_batch(
        &mut self,
        chunk_toks: &[u32],
        ple_w: &PleLayerWeights,
        key_n_b: &[f32],
        val_b: &[f32],
        h_streams_b: &mut [f32],
        capture_snaps: bool,
    ) -> Result<(), String> {
        let batch = chunk_toks.len();
        if batch == 0 {
            return Ok(());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();

        if capture_snaps || batch < 4 {
            for (t, &tok) in chunk_toks.iter().enumerate() {
                let base = t * hc_hs;
                self.h_streams
                    .copy_from_slice(&h_streams_b[base..base + hc_hs]);
                let prep = NgramPrep {
                    key_n: key_n_b[base..base + hc_hs].to_vec(),
                    val: val_b[t * hs..(t + 1) * hs].to_vec(),
                    emb: Vec::new(),
                };
                self.run_ple_layer(tok, ple_w, &prep)?;
                h_streams_b[base..base + hc_hs].copy_from_slice(&self.h_streams);
                if capture_snaps && t + 1 < batch
                    && let Some(ple) = &self.ple_state
                {
                    self.verify_ple_snaps.capture_step(t, ple);
                }
            }
            return Ok(());
        }

        let t_prof = moe_prof::start();
        let ple_st = self.ple_state.as_mut().ok_or("missing PLE state")?;
        run_ple_layer_batch_core(cfg, &self.pool, ple_st, ple_w, chunk_toks, key_n_b, val_b, h_streams_b);
        if let Some(t) = t_prof {
            moe_prof::NGRAM_ROWS.add(t);
        }
        Ok(())
    }

    pub(super) fn run_ple_proj_batch_dsp(
        &mut self,
        embs: &[f32],
        batch: usize,
        use_hmx: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let desc = self.model.ple_proj_desc().ok_or("missing PLE DSP descriptor")?;
        let hs = self.model.cfg.hidden_size;
        let hc = self.model.cfg.hc_count;
        let hc_hs = self.model.cfg.hc_hidden_size();
        let emb_dim = self.model.cfg.ple_embed_dim();
        if batch == 0 || batch > Q4P_BIG_MAX_B {
            return Err(format!("invalid PLE DSP batch {batch}"));
        }
        if embs.len() < batch * emb_dim {
            return Err("PLE embedding buffer too short".into());
        }
        let pdesc = Qwen4PrefillDesc {
            op_code: 5,
            batch: batch as u32,
            flags: if use_hmx { Q4P_FLAG_TRUNK_HMX } else { 0 },
            hs: hs as u32,
            hc: hc as u32,
            inter: 0,
            gate_bytes: 0,
            up_bytes: 0,
            n_groups: 0,
            snap_dsp_va: 0,
            snap_step_stride: 0,
            snap_conv_off: 0,
            snap_s_off: 0,
            exps_had_log2: 0,
            top_k: 0,
            layer: Qwen4LayerDesc::default(),
        };
        let mut key_n = vec![0.0f32; batch * hc_hs];
        let mut val = vec![0.0f32; batch * hs];
        let mut stats = [0u64; 4];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&pdesc as *const Qwen4PrefillDesc) as *mut c_void,
                    n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const Qwen4PleProjDesc) as *mut c_void,
                    n_len: std::mem::size_of::<Qwen4PleProjDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: embs.as_ptr() as *mut c_void,
                    n_len: batch * emb_dim * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: key_n.as_mut_ptr().cast(),
                    n_len: batch * hc_hs * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&stats),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: val.as_mut_ptr().cast(),
                    n_len: batch * hs * 4,
                },
            },
        ];
        self.model.rpc.invoke(self.model.dsp_handle, 16, 3, 3, &mut args)?;
        if moe_prof::on() {
            moe_prof::DSP_TRUNK.add_ns(utimer_ns(stats[1]));
        }
        Ok((key_n, val))
    }

    pub(super) fn run_ple_proj_dsp(&mut self, emb: &[f32]) -> Result<NgramPrep, String> {
        let desc = self.model.ple_proj_desc().ok_or("missing PLE DSP descriptor")?;
        let hs = self.model.cfg.hidden_size;
        let hc_hs = self.model.cfg.hc_hidden_size();
        let link = self.step_link.as_mut().ok_or("missing step link for PLE DSP")?;
        let mut key_n = vec![0.0f32; hc_hs];
        let mut stats = [0u64; 4];
        link.post_ple_proj(&desc, emb)?;
        link.wait(&mut stats, None, &mut key_n)?;
        // SAFETY: `ple_dsp_ptr` maps `ple_dsp_size` bytes and `val_out_off + hs * 4` fits inside it.
        let val_ptr = unsafe { self.model.ple_dsp_ptr.add(desc.val_out_off as usize) };
        cache_invalidate(val_ptr, hs * 4);
        // SAFETY: `val_ptr` holds `hs` f32 values cleaned by DSP and invalidated above.
        let val = unsafe { std::slice::from_raw_parts(val_ptr.cast::<f32>(), hs).to_vec() };
        if moe_prof::on() {
            moe_prof::DSP_TRUNK.add_ns(utimer_ns(stats[1]));
        }
        Ok(NgramPrep { key_n, val, emb: Vec::new() })
    }

    pub(super) fn prepare_ple_dsp_for_verify(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        chunk_toks: &[u32],
    ) -> Result<Option<Vec<NgramPrep>>, String> {
        if !self.ple_dsp_on
            || self.step_link.is_none()
            || model.ple_proj_desc().is_none()
            || self.ple_state.is_none()
        {
            return Ok(None);
        }
        let Some(first) = model.ple_weights.iter().position(|w| w.is_some()) else {
            return Ok(None);
        };
        let ple_w = model.ple_weights[first].as_ref().unwrap();
        let mut ngram = self.start_ngram_prep_ex(chunk_toks, true);
        let mut preps = self.ngram_prep(&mut ngram, chunk_toks, ple_w)?;
        for p in &mut preps {
            if !p.emb.is_empty() {
                let emb = std::mem::take(&mut p.emb);
                *p = self.run_ple_proj_dsp(&emb)?;
            }
        }
        Ok(Some(preps))
    }

    pub(super) fn ngram_prep(&self, ahead: &mut NgramAhead, tokens: &[u32], ple_w: &PleLayerWeights) -> Result<Vec<NgramPrep>, String> {
        let t = moe_prof::start();
        let res = ahead.take().unwrap_or_else(|| {
            let mut prev = self.ple_state.as_ref().ok_or("missing PLE state")?.prev_tokens;
            tokens
                .iter()
                .map(|&tok| {
                    let prep = NgramPrep::new(&self.model, &self.pool, ple_w, tok, prev);
                    prev = next_prev_tokens(&self.model.cfg, tok, prev);
                    prep
                })
                .collect()
        });
        if let Some(t) = t {
            moe_prof::NGRAM_ROWS.add(t);
        }
        res
    }

    pub(super) fn invoke_layer_start(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        layer: usize,
        pos: usize,
        want_lookahead_hidden: bool,
        route_out: &mut Qwen4RouteOut,
    ) -> Result<(), String> {
        let mut desc = model.layer_descs[layer];
        desc.pos = pos as u32;
        desc.state_dsp_va = self.state_dsp_va as u32;
        let mut stats = [0u64; 4];
        if let Some(link) = self.step_link.as_mut() {
            let t = moe_prof::start();
            let hs = model.cfg.hidden_size;
            link.post_layer_start(
                desc.as_bytes(),
                &self.aux_buf,
                &self.h_streams,
                want_lookahead_hidden,
            )?;
            let h_out: &mut [f32] = if want_lookahead_hidden {
                &mut self.lookahead_hidden[..hs]
            } else {
                &mut []
            };
            link.wait(&mut stats, Some(route_out.as_bytes_mut()), h_out)?;
            if let Some(t) = t {
                moe_prof::RPC.add(t);
                moe_prof::DSP_TRUNK.add_ns(utimer_ns(stats[1]));
            }
            return Ok(());
        }
        self.pause_step_link()?;
        if want_lookahead_hidden {
            let hs = model.cfg.hidden_size;
            let mut args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&desc as *const Qwen4LayerDesc) as *mut c_void,
                        n_len: std::mem::size_of::<Qwen4LayerDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.aux_buf.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&self.aux_buf),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h_streams.as_ptr() as *mut c_void,
                        n_len: self.h_streams.len() * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (route_out as *mut Qwen4RouteOut).cast(),
                        n_len: std::mem::size_of::<Qwen4RouteOut>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.lookahead_hidden.as_mut_ptr().cast(),
                        n_len: hs * 4,
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 8, 3, 3, &mut args)?;
        } else {
            let mut args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&desc as *const Qwen4LayerDesc) as *mut c_void,
                        n_len: std::mem::size_of::<Qwen4LayerDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.aux_buf.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&self.aux_buf),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h_streams.as_ptr() as *mut c_void,
                        n_len: self.h_streams.len() * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (route_out as *mut Qwen4RouteOut).cast(),
                        n_len: std::mem::size_of::<Qwen4RouteOut>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 8, 3, 2, &mut args)?;
        }
        if moe_prof::on() {
            moe_prof::DSP_TRUNK.add_ns(utimer_ns(stats[1]));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_moe_step_with_head(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        method: u32,
        step: &Qwen4MoeStepDesc,
        head: &Qwen4OutputHeadDesc,
        miss_vas: &[u32],
        miss_sync_lens: &[usize],
        miss_slot_strides: &[usize],
        top2_out: &mut DspTop2,
        stats: &mut [u64; 4],
    ) -> Result<(), String> {
        let hs = model.cfg.hidden_size;
        let link = self.step_link.as_mut().ok_or("missing step link for fused output head")?;
        let t = moe_prof::start();
        let ret_mixed = (head.flags & Q4_OUT_HEAD_FLAG_RET_MIXED) != 0;
        let mut route_raw = [0u8; ROUTE_BYTES];
        link.post_with_head(
            method,
            step.as_bytes(),
            head,
            miss_vas,
            miss_sync_lens,
            miss_slot_strides,
        )?;
        let h_out: &mut [f32] = if ret_mixed {
            &mut self.mixed_in[..hs]
        } else {
            &mut []
        };
        link.wait(stats, Some(&mut route_raw), h_out)?;
        if let Some(t) = t {
            moe_prof::RPC.add(t);
            moe_prof::DSP_SYNC.add_ns(utimer_ns(stats[0]));
            moe_prof::DSP_EXPERTS.add_ns(utimer_ns(stats[2]));
            moe_prof::DSP_HEAD.add_ns(utimer_ns(stats[3]));
        }
        // SAFETY: `route_raw` is 128 bytes >= 24 bytes (`DspTop2`), read unaligned to avoid UB.
        *top2_out = unsafe { std::ptr::read_unaligned(route_raw.as_ptr().cast::<DspTop2>()) };
        Ok(())
    }

    fn invoke_moe_step(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        method: u32,
        step: &Qwen4MoeStepDesc,
        miss_ptrs: &[usize],
        miss_vas: &[u32],
        miss_sync_lens: &[usize],
        miss_slot_strides: &[usize],
        lookahead_layer: Option<usize>,
        next_route: &mut Qwen4RouteOut,
        stats: &mut [u64; 4],
    ) -> Result<(), String> {
        debug_assert_eq!(miss_ptrs.len(), miss_sync_lens.len());
        debug_assert_eq!(miss_vas.len(), miss_sync_lens.len());
        debug_assert_eq!(miss_slot_strides.len(), miss_sync_lens.len());
        let hs = model.cfg.hidden_size;
        let hc_hs = model.cfg.hc_hidden_size();
        let top_k = model.cfg.num_experts_per_tok;
        if let Some(link) = self.step_link.as_mut() {
            let t = moe_prof::start();
            link.post_with_sync_lens(
                method,
                step.as_bytes(),
                &self.aux_buf,
                miss_vas,
                miss_sync_lens,
                miss_slot_strides,
            )?;
            if let Some(next_l) = lookahead_layer {
                let tp = moe_prof::start();
                predict_batch_lookahead_with_probs(
                    &self.lookahead_hidden,
                    1,
                    hs,
                    &self.lookahead_routers[next_l],
                    model.cfg.num_experts,
                    top_k,
                    top_k.min(self.prefetch_top),
                    &mut self.lookahead_eids,
                    &mut self.lookahead_scratch,
                );
                if self.recording_prefill_preds {
                    self.prefill_last_preds[next_l].clear();
                    self.prefill_last_preds[next_l].extend_from_slice(&self.lookahead_eids);
                }
                let _ = self.expert_cache.hint_next_layer_experts_gated(
                    &model.weights,
                    next_l,
                    &model.expert_names[next_l],
                    &self.lookahead_eids,
                );
                if let Some(tp) = tp {
                    moe_prof::PREDICT.add(tp);
                }
            }
            let h_out: &mut [f32] = match step.return_h_streams {
                1 => &mut self.h_streams[..hc_hs],
                2 => &mut self.lookahead_hidden[..hs],
                _ => &mut [],
            };
            link.wait(stats, Some(next_route.as_bytes_mut()), h_out)?;
            if let Some(t) = t {
                moe_prof::RPC.add(t);
                moe_prof::DSP_SYNC.add_ns(utimer_ns(stats[0]));
                moe_prof::DSP_EXPERTS.add_ns(utimer_ns(stats[2]));
                moe_prof::DSP_TRUNK.add_ns(utimer_ns(stats[3]));
            }
            return Ok(());
        }
        if let Some(next_l) = lookahead_layer {
            let tp = moe_prof::start();
            predict_batch_lookahead_with_probs(
                &self.lookahead_hidden,
                1,
                hs,
                &self.lookahead_routers[next_l],
                model.cfg.num_experts,
                top_k,
                top_k.min(self.prefetch_top),
                &mut self.lookahead_eids,
                &mut self.lookahead_scratch,
            );
            if self.recording_prefill_preds {
                self.prefill_last_preds[next_l].clear();
                self.prefill_last_preds[next_l].extend_from_slice(&self.lookahead_eids);
            }
            let _ = self.expert_cache.hint_next_layer_experts_gated(
                &model.weights,
                next_l,
                &model.expert_names[next_l],
                &self.lookahead_eids,
            );
            if let Some(tp) = tp {
                moe_prof::PREDICT.add(tp);
            }
        }
        let (inline_miss_ptrs, inline_miss_lens): (&[usize], &[usize]) = if miss_ptrs.len() > 11 {
            sync_miss_ptrs_fastrpc_per_slot(
                &model.rpc,
                model.dsp_handle,
                miss_ptrs,
                miss_sync_lens,
            )?;
            (&[], &[])
        } else {
            (miss_ptrs, miss_sync_lens)
        };
        let mut dummy_h = [0.0f32; 1];
        let mut args: Vec<RemoteArg> = Vec::with_capacity(5 + inline_miss_ptrs.len());
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: (step as *const Qwen4MoeStepDesc) as *mut c_void,
                n_len: std::mem::size_of::<Qwen4MoeStepDesc>(),
            },
        });
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: self.aux_buf.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(&self.aux_buf),
            },
        });
        for (&mp, &sync_len) in inline_miss_ptrs.iter().zip(inline_miss_lens) {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: mp as *mut c_void,
                    n_len: sync_len,
                },
            });
        }
        let n_in = args.len() as u32;

        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: (next_route as *mut Qwen4RouteOut).cast(),
                n_len: std::mem::size_of::<Qwen4RouteOut>(),
            },
        });
        if step.return_h_streams == 1 {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: self.h_streams.as_mut_ptr().cast(),
                    n_len: hc_hs * 4,
                },
            });
        } else if step.return_h_streams == 2 {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: self.lookahead_hidden.as_mut_ptr().cast(),
                    n_len: hs * 4,
                },
            });
        } else {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: dummy_h.as_mut_ptr().cast(),
                    n_len: 4,
                },
            });
        }
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: stats.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(stats),
            },
        });

        model.rpc.invoke(model.dsp_handle, method, n_in, 3, &mut args)?;
        if moe_prof::on() {
            moe_prof::DSP_EXPERTS.add_ns(utimer_ns(stats[2]));
            moe_prof::DSP_TRUNK.add_ns(utimer_ns(stats[3]));
        }
        Ok(())
    }

    pub(super) fn collapse_output_hc_single(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        h_streams: &[f32],
        out_mixed: &mut [f32],
    ) -> Result<(), String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;

        let inv_hc = 1.0 / (hc as f32);
        group_rmsnorm(
            h_streams,
            &model.output_hc_norm,
            hs,
            cfg.rms_norm_eps,
            &mut self.hc_norm_buf,
        );
        let down_had = validate_host_had_log2(
            &model.output_hc_down,
            model.weights.hadamard_log2(&model.output_hc_down),
            hc_hs,
        )?;
        let down_v = model.weights.matrix(&model.output_hc_down)?;
        let down_rot = if down_had != 0 {
            let mut v = self.hc_norm_buf[..hc_hs].to_vec();
            aegon_core::quant::fwht_inplace(&mut v, down_had);
            Some(v)
        } else {
            None
        };
        let down_act = down_rot.as_deref().unwrap_or(&self.hc_norm_buf[..hc_hs]);
        quantize_act_q8_g32(
            down_act,
            &mut self.act_q[..hc_hs],
            &mut self.act_sc[..hc_hs / 32],
            &mut self.act_sum[..hc_hs / 32],
        );
        gemv_view_pool(
            &self.pool,
            down_v,
            down_act,
            &self.act_q[..hc_hs],
            &self.act_sc[..hc_hs / 32],
            &self.act_sum[..hc_hs / 32],
            &mut self.hc_down_act,
        );
        for v in &mut self.hc_down_act {
            *v = silu(*v * inv_hc);
        }
        let up_had = validate_host_had_log2(
            &model.output_hc_up,
            model.weights.hadamard_log2(&model.output_hc_up),
            lr,
        )?;
        if up_had != 0 {
            aegon_core::quant::fwht_inplace(&mut self.hc_down_act[..lr], up_had);
        }
        quantize_act_q8_g32(
            &self.hc_down_act,
            &mut self.act_q[..lr],
            &mut self.act_sc[..lr / 32],
            &mut self.act_sum[..lr / 32],
        );
        let up_v = model.weights.matrix(&model.output_hc_up)?;
        gemv_view_pool(
            &self.pool,
            up_v,
            &self.hc_down_act,
            &self.act_q[..lr],
            &self.act_sc[..lr / 32],
            &self.act_sum[..lr / 32],
            &mut self.hc_up_buf,
        );
        out_mixed.fill(0.0);
        for s in 0..hc {
            let off = s * hs;
            for d in 0..hs {
                out_mixed[d] += sigmoid(self.hc_up_buf[off + d]) * self.hc_norm_buf[off + d];
            }
        }
        for d in 0..hs {
            out_mixed[d] *= inv_hc;
        }
        Ok(())
    }

    pub(super) fn top2_usable(top2: DspTop2, vocab: usize) -> bool {
        (top2.flags & 1) == 0
            && top2.best_bits != 0xff80_0000
            && (top2.best_id as usize) < vocab
    }

    pub(super) fn invoke_lm_head_full_single(&mut self, model: &Qwen4MoeHexagonModel) -> Result<(), String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        if model.lm_head_dsp_va != 0 {
            self.pause_step_link()?;
            let gemv_params = [
                cfg.vocab_size as u32,
                hs as u32,
                model.lm_head_sc_off,
                0u32,
                model.lm_head_dsp_va as u32,
            ];
            let mut dummy = [0u32; 1];
            let mut lm_stats = [0u64; 4];
            let mut lm_args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: dummy.as_mut_ptr().cast(),
                        n_len: 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.mixed_in.as_ptr() as *mut c_void,
                        n_len: hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: gemv_params.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&gemv_params),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.logits.as_mut_ptr().cast(),
                        n_len: cfg.vocab_size * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: lm_stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&lm_stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 3, 3, 2, &mut lm_args)?;
            if moe_prof::on() {
                moe_prof::DSP_HEAD.add_ns(utimer_ns(lm_stats[1]));
            }
        } else {
            let lm_had = validate_host_had_log2(
                &model.lm_head_name,
                model.weights.hadamard_log2(&model.lm_head_name),
                hs,
            )?;
            let lm_rot = if lm_had != 0 {
                let mut v = self.mixed_in[..hs].to_vec();
                aegon_core::quant::fwht_inplace(&mut v, lm_had);
                Some(v)
            } else {
                None
            };
            let lm_act = lm_rot.as_deref().unwrap_or(&self.mixed_in[..hs]);
            quantize_act_q8_g32(
                lm_act,
                &mut self.act_q[..hs],
                &mut self.act_sc[..hs / 32],
                &mut self.act_sum[..hs / 32],
            );
            let lm_v = model.weights.matrix(&model.lm_head_name)?;
            gemv_view_pool(
                &self.pool,
                lm_v,
                lm_act,
                &self.act_q[..hs],
                &self.act_sc[..hs / 32],
                &self.act_sum[..hs / 32],
                &mut self.logits,
            );
        }
        self.logits_valid = true;
        Ok(())
    }

    pub(super) fn compute_final_logits(&mut self, model: &Qwen4MoeHexagonModel) -> Result<(), String> {
        if model.lm_head_dsp_va != 0
            && let Some(link) = self.step_link.as_mut()
        {
            link.begin_pause();
        }
        let h_tmp = std::mem::take(&mut self.h_streams);
        let mut m_tmp = std::mem::take(&mut self.mixed_in);
        let collapse_res = self.collapse_output_hc_single(model, &h_tmp, &mut m_tmp);
        self.h_streams = h_tmp;
        self.mixed_in = m_tmp;
        collapse_res?;
        self.invoke_lm_head_full_single(model)
    }

    pub(super) fn compute_final_logits_top2(
        &mut self,
        model: &Qwen4MoeHexagonModel,
    ) -> Result<(u32, bool), String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let Some((dsp_va, sc_off, _)) = model.lm_head_dsp_info_any() else {
            self.compute_final_logits(model)?;
            return Ok((crate::gemma4_dsp::argmax_raw(&self.logits), false));
        };
        if let Some(link) = self.step_link.as_mut() {
            link.begin_pause();
        }
        let h_tmp = std::mem::take(&mut self.h_streams);
        let mut m_tmp = std::mem::take(&mut self.mixed_in);
        let collapse_res = self.collapse_output_hc_single(model, &h_tmp, &mut m_tmp);
        self.h_streams = h_tmp;
        self.mixed_in = m_tmp;
        collapse_res?;

        self.pause_step_link()?;
        let gemv_params = [
            cfg.vocab_size as u32,
            hs as u32,
            sc_off,
            1u32,
            dsp_va,
            u32::MAX,
            0u32,
            AEGON_GEMV_FLAG_TOP2,
        ];
        let mut dummy = [0u32; 1];
        let mut top2 = DspTop2::default();
        let mut lm_stats = [0u64; 4];
        let mut lm_args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: dummy.as_mut_ptr().cast(),
                    n_len: 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.mixed_in.as_ptr() as *mut c_void,
                    n_len: hs * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: gemv_params.as_ptr() as *mut c_void,
                    n_len: std::mem::size_of_val(&gemv_params),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut top2 as *mut DspTop2).cast(),
                    n_len: std::mem::size_of::<DspTop2>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: lm_stats.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&lm_stats),
                },
            },
        ];
        model.rpc.invoke(model.dsp_handle, 3, 3, 2, &mut lm_args)?;
        if moe_prof::on() {
            moe_prof::DSP_HEAD.add_ns(utimer_ns(lm_stats[1]));
        }
        self.last_top2 = top2;
        if Self::top2_usable(top2, cfg.vocab_size) {
            self.logits_valid = false;
            return Ok((top2.best_id, true));
        }
        self.invoke_lm_head_full_single(model)?;
        Ok((crate::gemma4_dsp::argmax_raw(&self.logits), false))
    }

    pub(super) fn invoke_lm_head_full_batch(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        batch: usize,
    ) -> Result<(), String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        if self.verify_logits_batch.len() < batch * vocab {
            self.verify_logits_batch.resize(batch * vocab, 0.0f32);
        }
        if model.lm_head_dsp_va != 0 && (hs & 255) == 0 {
            let params = [
                vocab as u32,
                hs as u32,
                model.lm_head_sc_off,
                batch as u32,
                model.lm_head_dsp_va as u32,
                0u32,
            ];
            let mut dummy = [0u32; 1];
            let mut lm_stats = [0u64; 4];
            let mut lm_args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: dummy.as_mut_ptr().cast(),
                        n_len: 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_mixed_b.as_ptr() as *mut c_void,
                        n_len: batch * hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: params.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&params),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.verify_logits_batch.as_mut_ptr().cast(),
                        n_len: batch * vocab * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: lm_stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&lm_stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 10, 3, 2, &mut lm_args)?;
        } else {
            let lm_v = model.weights.matrix(&model.lm_head_name)?;
            let lm_had = validate_host_had_log2(
                &model.lm_head_name,
                model.weights.hadamard_log2(&model.lm_head_name),
                hs,
            )?;
            let mut lm_rot = if lm_had != 0 {
                vec![0.0f32; hs]
            } else {
                Vec::new()
            };
            for t in 0..batch {
                let mt = &self.verify_mixed_b[t * hs..(t + 1) * hs];
                let lm_act = if lm_had != 0 {
                    lm_rot.copy_from_slice(mt);
                    aegon_core::quant::fwht_inplace(&mut lm_rot, lm_had);
                    lm_rot.as_slice()
                } else {
                    mt
                };
                quantize_act_q8_g32(
                    lm_act,
                    &mut self.act_q[..hs],
                    &mut self.act_sc[..hs / 32],
                    &mut self.act_sum[..hs / 32],
                );
                gemv_view_pool(
                    &self.pool,
                    lm_v,
                    lm_act,
                    &self.act_q[..hs],
                    &self.act_sc[..hs / 32],
                    &self.act_sum[..hs / 32],
                    &mut self.verify_logits_batch[t * vocab..(t + 1) * vocab],
                );
            }
        }
        Ok(())
    }

    pub(super) fn compute_final_logits_batch(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        batch: usize,
    ) -> Result<(), String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();

        let h_b = std::mem::take(&mut self.verify_h_streams_b);
        let mut m_b = std::mem::take(&mut self.verify_mixed_b);
        let mut collapse_res = Ok(());
        for t in 0..batch {
            let res = self.collapse_output_hc_single(
                model,
                &h_b[t * hc_hs..(t + 1) * hc_hs],
                &mut m_b[t * hs..(t + 1) * hs],
            );
            if res.is_err() {
                collapse_res = res;
                break;
            }
        }
        self.verify_h_streams_b = h_b;
        self.verify_mixed_b = m_b;
        collapse_res?;
        self.invoke_lm_head_full_batch(model, batch)
    }

    pub(super) fn compute_final_logits_batch_top2(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        batch: usize,
    ) -> Result<bool, String> {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let vocab = cfg.vocab_size;

        let Some((dsp_va, sc_off, _)) = model.lm_head_dsp_info_any() else {
            self.compute_final_logits_batch(model, batch)?;
            return Ok(false);
        };

        let h_b = std::mem::take(&mut self.verify_h_streams_b);
        let mut m_b = std::mem::take(&mut self.verify_mixed_b);
        let mut collapse_res = Ok(());
        if let Some(head) = model.output_head_desc(Q4_OUT_HEAD_FLAG_RET_MIXED)
            && self.step_link.is_some()
        {
            for t in 0..batch {
                let mut stats = [0u64; 4];
                let res = self
                    .step_link
                    .as_mut()
                    .unwrap()
                    .post_output_head(&head, &h_b[t * hc_hs..(t + 1) * hc_hs])
                    .and_then(|()| {
                        self.step_link.as_mut().unwrap().wait(
                            &mut stats,
                            None,
                            &mut m_b[t * hs..(t + 1) * hs],
                        )
                    });
                if res.is_err() {
                    collapse_res = res;
                    break;
                }
            }
        } else {
            for t in 0..batch {
                let res = self.collapse_output_hc_single(
                    model,
                    &h_b[t * hc_hs..(t + 1) * hc_hs],
                    &mut m_b[t * hs..(t + 1) * hs],
                );
                if res.is_err() {
                    collapse_res = res;
                    break;
                }
            }
        }
        self.verify_h_streams_b = h_b;
        self.verify_mixed_b = m_b;
        collapse_res?;
        self.pause_step_link()?;

        let params = [
            vocab as u32,
            hs as u32,
            sc_off,
            batch as u32,
            dsp_va,
            0u32,
            0u32,
            AEGON_GEMV_FLAG_TOP2,
        ];
        let mut dummy = [0u32; 1];
        let mut lm_stats = [0u64; 4];
        let mut lm_args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: dummy.as_mut_ptr().cast(),
                    n_len: 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_mixed_b.as_ptr() as *mut c_void,
                    n_len: batch * hs * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: params.as_ptr() as *mut c_void,
                    n_len: std::mem::size_of_val(&params),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_top2.as_mut_ptr().cast(),
                    n_len: batch * std::mem::size_of::<DspTop2>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: lm_stats.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&lm_stats),
                },
            },
        ];
        model.rpc.invoke(model.dsp_handle, 10, 3, 2, &mut lm_args)?;
        if (0..batch).all(|t| Self::top2_usable(self.verify_top2[t], vocab)) {
            return Ok(true);
        }
        self.invoke_lm_head_full_batch(model, batch)?;
        Ok(false)
    }

    pub fn yield_dsp(&mut self) {
        let _ = self.pause_step_link();
        self.model.yield_dsp();
    }

    pub fn force_yield_dsp(&mut self) {
        let _ = self.pause_step_link();
        self.model.force_yield_dsp();
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        self.wait_prewarm_if_pending();
        let _prewarm_guard = self.expert_cache.enter_foreground();
        if compute_logits && moe_prof::on() && std::env::var("AEGON_MOE_REPLAY").is_ok_and(|v| v == "1") {
            let _ = self.forward_token_twice(token_id, false)?;
            return Ok(());
        }
        let _ = self.forward_token_once(token_id, compute_logits, false)?;
        Ok(())
    }

    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        self.model.ensure_dsp_active()?;
        self.wait_prewarm_if_pending();
        let _prewarm_guard = self.expert_cache.enter_foreground();
        let use_top2 = self.can_dsp_lm_top2();
        if moe_prof::on() && std::env::var("AEGON_MOE_REPLAY").is_ok_and(|v| v == "1") {
            return self.forward_token_twice(token_id, use_top2);
        }
        let (tok, _) = self.forward_token_once(token_id, true, use_top2)?;
        if !use_top2 {
            return Ok(crate::gemma4_dsp::argmax_raw(&self.logits));
        }
        Ok(tok)
    }

    fn forward_token_twice(&mut self, token_id: u32, top2_only: bool) -> Result<u32, String> {
        let model = Arc::clone(&self.model);
        moe_prof::set_phase(moe_prof::UNTIMED);
        let (pos, h, ple) = (self.pos, self.h_streams.clone(), self.ple_state.clone());
        let state = self.save_deltanet_state_for_debug(&model)?;
        moe_prof::set_phase(moe_prof::NORMAL);
        let (tok0, used_top2_0) = self.forward_token_once(token_id, true, top2_only)?;
        moe_prof::set_phase(moe_prof::UNTIMED);
        let saved_top2 = self.last_top2;
        let logits = if used_top2_0 { Vec::new() } else { self.logits.clone() };
        self.expert_cache.drain_prefetches();
        self.pos = pos;
        self.h_streams.copy_from_slice(&h);
        self.ple_state = ple;
        self.restore_deltanet_state_for_debug(&model, &state)?;
        let lookahead = std::mem::replace(&mut self.lookahead_enabled, false);
        moe_prof::set_phase(moe_prof::WARM);
        let res = self.forward_token_once(token_id, true, top2_only);
        moe_prof::set_phase(moe_prof::NORMAL);
        self.lookahead_enabled = lookahead;
        let (tok1, used_top2_1) = res?;
        if used_top2_0 && used_top2_1 {
            if saved_top2.best_id != self.last_top2.best_id
                || saved_top2.best_bits != self.last_top2.best_bits
                || saved_top2.second_id != self.last_top2.second_id
                || saved_top2.second_bits != self.last_top2.second_bits
                || saved_top2.flags != self.last_top2.flags
            {
                eprintln!("[moe-prof] replay at {pos} changed top2: {saved_top2:?} -> {:?}", self.last_top2);
            }
        } else if !used_top2_0 && !used_top2_1 {
            let diff = logits.iter().zip(&self.logits).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            if diff != 0 {
                eprintln!("[moe-prof] replay at {pos} changed {diff} logits");
            }
        } else if tok0 != tok1 {
            eprintln!("[moe-prof] replay at {pos} changed argmax: {tok0} -> {tok1}");
        }
        Ok(tok1)
    }

    fn forward_token_once(
        &mut self,
        token_id: u32,
        compute_logits: bool,
        top2_only: bool,
    ) -> Result<(u32, bool), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        self.ensure_aux_tap_active()?;
        let _ = self.expert_cache.maybe_check_t2_pressure(self.pinned_bytes());
        let t_step = moe_prof::start();
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let top_k = cfg.num_experts_per_tok;
        let stats_before = self.expert_cache.stats();

        let lookup_only = self.ple_dsp_on
            && self.step_link.is_some()
            && self.model.ple_proj_desc().is_some();
        let mut ngram = self.start_ngram_prep_ex(&[token_id], lookup_only);

        model
            .weights
            .lookup_row_f32("token_embd.weight", token_id as usize, &mut self.mixed_in)?;
        for s in 0..hc {
            self.h_streams[s * hs..(s + 1) * hs].copy_from_slice(&self.mixed_in);
        }

        let pos_f = pos as f32;
        for (i, &inv_f) in model.inv_freq.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.aux_buf[i] = ang.cos();
            self.aux_buf[64 + i] = ang.sin();
        }

        let mut route = Qwen4RouteOut::default();
        let mut next_route = Qwen4RouteOut::default();
        let mut stats = [0u64; 4];

        let mut trunk_already_run = false;
        let mut have_lookahead_hidden = false;
        let fused_head_desc = if compute_logits && top2_only && self.step_link.is_some() {
            model.output_head_desc(Q4_OUT_HEAD_FLAG_TOP2 | Q4_OUT_HEAD_FLAG_RET_MIXED)
        } else {
            None
        };
        let mut fused_head_done = false;
        let mut fused_top2 = DspTop2::default();
        for l in 0..cfg.num_hidden_layers {
            if !trunk_already_run {
                if let Some(ple_w) = &model.ple_weights[l] {
                    let mut prep = self.ngram_prep(&mut ngram, &[token_id], ple_w)?;
                    if !prep[0].emb.is_empty() {
                        let emb = std::mem::take(&mut prep[0].emb);
                        prep[0] = self.run_ple_proj_dsp(&emb)?;
                    }
                    self.run_ple_layer(token_id, ple_w, &prep[0])?;
                }
                let want_la = self.lookahead_enabled && (l + 1 < cfg.num_hidden_layers);
                self.invoke_layer_start(&model, l, pos, want_la, &mut route)?;
                have_lookahead_hidden = want_la;
            }

            let en = &model.expert_names[l];
            let slot_stride = self.expert_cache.slot_stride();

            let plan = self.expert_cache.plan_decode_layer(
                &model.weights,
                l,
                en,
                &route.top_idx[..top_k],
                &route.top_w[..top_k],
            )?;

            if self.recording_prefill_preds && l == 0 {
                let slot_vec = &mut self.prefill_last_preds[0];
                slot_vec.clear();
                for k in 0..top_k {
                    slot_vec.push((route.top_idx[k], route.top_w[k] * 0.6));
                }
            }

            let lookahead_layer = (self.lookahead_enabled
                && have_lookahead_hidden
                && l + 1 < cfg.num_hidden_layers)
                .then_some(l + 1);

            let can_fuse_next =
                (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
            let want_next_lookahead =
                can_fuse_next && self.lookahead_enabled && (l + 2 < cfg.num_hidden_layers);
            let make_base_step = |items: &[StepExpertItem], with_next: bool| {
                let mut s = build_moe_step_desc(
                    en,
                    hs,
                    hc,
                    cfg.moe_intermediate_size,
                    top_k,
                    items,
                );
                if with_next {
                    if can_fuse_next {
                        s.has_next_layer = 1;
                        s.next_layer = model.layer_descs[l + 1];
                        s.next_layer.pos = pos as u32;
                        s.next_layer.state_dsp_va = self.state_dsp_va as u32;
                        if want_next_lookahead {
                            s.return_h_streams = 2;
                        }
                    } else {
                        s.return_h_streams = 1;
                    }
                }
                s
            };

            let skip_overlap = if self.step_link.is_some() {
                plan.hits.len() < 2
            } else {
                plan.hits.len() < 4 || plan.miss_jobs.len() < 2
            };

            let fuse_tail_head = (l + 1 == cfg.num_hidden_layers) && fused_head_desc.is_some();
            if plan.miss_exec.is_empty() {
                let hit_items = plan.hit_items();
                let step = make_base_step(&hit_items, !fuse_tail_head);
                if let (true, Some(ref head)) = (fuse_tail_head, fused_head_desc) {
                    self.invoke_moe_step_with_head(
                        &model,
                        STEP_LINK_HEAD_M9,
                        &step,
                        head,
                        &[],
                        &[],
                        &[],
                        &mut fused_top2,
                        &mut stats,
                    )?;
                    fused_head_done = true;
                } else {
                    self.invoke_moe_step(
                        &model,
                        9,
                        &step,
                        &[],
                        &[],
                        &[],
                        &[],
                        lookahead_layer,
                        &mut next_route,
                        &mut stats,
                    )?;
                }
            } else if plan.miss_jobs.is_empty() {
                let all_exec = plan.all_items();
                let step = make_base_step(&all_exec, !fuse_tail_head);
                if let (true, Some(ref head)) = (fuse_tail_head, fused_head_desc) {
                    self.invoke_moe_step_with_head(
                        &model,
                        STEP_LINK_HEAD_M9,
                        &step,
                        head,
                        &plan.miss_vas,
                        &plan.miss_sync_lens,
                        &plan.miss_slot_strides,
                        &mut fused_top2,
                        &mut stats,
                    )?;
                    fused_head_done = true;
                } else {
                    self.invoke_moe_step(
                        &model,
                        9,
                        &step,
                        &plan.miss_ptrs,
                        &plan.miss_vas,
                        &plan.miss_sync_lens,
                        &plan.miss_slot_strides,
                        lookahead_layer,
                        &mut next_route,
                        &mut stats,
                    )?;
                }
            } else if skip_overlap {
                let t = moe_prof::start();
                run_miss_jobs_dio(
                    &plan.miss_jobs,
                    en,
                    slot_stride,
                    self.expert_cache.direct_pool(),
                )?;
                if let Some(t) = t {
                    moe_prof::DEMAND_SYNC.add(t);
                }
                let all_exec = plan.all_items();
                let step = make_base_step(&all_exec, !fuse_tail_head);
                if let (true, Some(ref head)) = (fuse_tail_head, fused_head_desc) {
                    self.invoke_moe_step_with_head(
                        &model,
                        STEP_LINK_HEAD_M9,
                        &step,
                        head,
                        &plan.miss_vas,
                        &plan.miss_sync_lens,
                        &plan.miss_slot_strides,
                        &mut fused_top2,
                        &mut stats,
                    )?;
                    fused_head_done = true;
                } else {
                    self.invoke_moe_step(
                        &model,
                        9,
                        &step,
                        &plan.miss_ptrs,
                        &plan.miss_vas,
                        &plan.miss_sync_lens,
                        &plan.miss_slot_strides,
                        lookahead_layer,
                        &mut next_route,
                        &mut stats,
                    )?;
                }
            } else {
                let hit_items = plan.hit_items();
                let hit_step = make_base_step(&hit_items, false);
                let t = moe_prof::start();
                let m15_lookahead = if let Some(link) = self.step_link.as_mut() {
                    link.post(14, hit_step.as_bytes(), &self.aux_buf, &[], 0)?;
                    if let Some(next_l) = lookahead_layer {
                        let tp = moe_prof::start();
                        predict_batch_lookahead_with_probs(
                            &self.lookahead_hidden,
                            1,
                            hs,
                            &self.lookahead_routers[next_l],
                            cfg.num_experts,
                            top_k,
                            top_k.min(self.prefetch_top),
                            &mut self.lookahead_eids,
                            &mut self.lookahead_scratch,
                        );
                        if self.recording_prefill_preds {
                            self.prefill_last_preds[next_l].clear();
                            self.prefill_last_preds[next_l]
                                .extend_from_slice(&self.lookahead_eids);
                        }
                        let _ = self.expert_cache.hint_next_layer_experts_gated(
                            &model.weights,
                            next_l,
                            &model.expert_names[next_l],
                            &self.lookahead_eids,
                        );
                        if let Some(tp) = tp {
                            moe_prof::PREDICT.add(tp);
                        }
                    }
                    let dio_pool = self.expert_cache.direct_pool();
                    std::thread::scope(|s| {
                        run_miss_jobs_in_scope_dio(s, &plan.miss_jobs, en, slot_stride, dio_pool)
                    })?;
                    let dsp_done_early = link.finished();
                    let mut hit_stats = [0u64; 4];
                    link.wait(&mut hit_stats, None, &mut [])?;
                    if let Some(t) = t {
                        let total_ns = t.elapsed().as_nanos() as u64;
                        let m14_dsp_ns = utimer_ns(hit_stats[1]);
                        let m14_rpc_ns = if dsp_done_early {
                            m14_dsp_ns.min(total_ns)
                        } else {
                            total_ns
                        };
                        moe_prof::RPC.add_ns(m14_rpc_ns);
                        moe_prof::RPC_OVERLAP.add_ns(m14_rpc_ns);
                        moe_prof::DSP_EXPERTS.add_ns(m14_dsp_ns);
                        moe_prof::DEMAND_OVERLAP.add_ns(total_ns);
                    }
                    None
                } else {
                    let dio_pool = self.expert_cache.direct_pool();
                    let rpc_res: Result<(), String> = std::thread::scope(|s| {
                        let rpc_handle = s.spawn(|| {
                            let mut hit_stats = [0u64; 4];
                            let mut hit_args = [
                                RemoteArg {
                                    buf: RemoteBuf {
                                        pv: (&hit_step as *const Qwen4MoeStepDesc) as *mut c_void,
                                        n_len: std::mem::size_of::<Qwen4MoeStepDesc>(),
                                    },
                                },
                                RemoteArg {
                                    buf: RemoteBuf {
                                        pv: hit_stats.as_mut_ptr().cast(),
                                        n_len: std::mem::size_of_val(&hit_stats),
                                    },
                                },
                            ];
                            let t = moe_prof::start();
                            let res = model.rpc.invoke(model.dsp_handle, 14, 1, 1, &mut hit_args);
                            if let Some(t) = t {
                                moe_prof::RPC_OVERLAP.add(t);
                                moe_prof::DSP_EXPERTS.add_ns(utimer_ns(hit_stats[1]));
                            }
                            res
                        });
                        let miss_res = run_miss_jobs_in_scope_dio(
                            s,
                            &plan.miss_jobs,
                            en,
                            slot_stride,
                            dio_pool,
                        );
                        let rpc_join = rpc_handle
                            .join()
                            .map_err(|_| "Method 14 worker thread panicked".to_string())?;
                        rpc_join?;
                        miss_res
                    });
                    rpc_res?;
                    if let Some(t) = t {
                        moe_prof::DEMAND_OVERLAP.add(t);
                    }
                    lookahead_layer
                };

                let miss_items = plan.miss_items();
                let miss_step = make_base_step(&miss_items, !fuse_tail_head);
                if let (true, Some(ref head)) = (fuse_tail_head, fused_head_desc) {
                    self.invoke_moe_step_with_head(
                        &model,
                        STEP_LINK_HEAD_M15,
                        &miss_step,
                        head,
                        &plan.miss_vas,
                        &plan.miss_sync_lens,
                        &plan.miss_slot_strides,
                        &mut fused_top2,
                        &mut stats,
                    )?;
                    fused_head_done = true;
                } else {
                    self.invoke_moe_step(
                        &model,
                        15,
                        &miss_step,
                        &plan.miss_ptrs,
                        &plan.miss_vas,
                        &plan.miss_sync_lens,
                        &plan.miss_slot_strides,
                        m15_lookahead,
                        &mut next_route,
                        &mut stats,
                    )?;
                }
            }

            if can_fuse_next {
                route = next_route;
                trunk_already_run = true;
                have_lookahead_hidden = want_next_lookahead;
            } else {
                trunk_already_run = false;
                have_lookahead_hidden = false;
            }
        }

        self.pos += 1;
        if self.profile {
            self.prof_tokens += 1;
        }
        if debug_moe_enabled() && compute_logits {
            let sa = self.expert_cache.stats();
            let dh = sa.hits - stats_before.hits;
            let dm = sa.misses - stats_before.misses;
            let tot = (dh + dm).max(1);
            eprintln!(
                "[aegon-qwen4-moe] decode pos={} hits={} misses={} hit_rate={:.1}% pf_hit={} pf_waste={} slots={}",
                pos,
                dh,
                dm,
                100.0 * (dh as f64) / (tot as f64),
                sa.prefetch_hits - stats_before.prefetch_hits,
                sa.prefetch_wasted - stats_before.prefetch_wasted,
                self.expert_cache.slot_count()
            );
        }
        if !self.aux_hidden_layers.is_empty() {
            self.pause_step_link()?;
            self.aux_tap_rows = 1;
            self.aux_tap_host_synced.set(false);
        }
        if !compute_logits {
            if self.aux_final_slot.is_some() {
                let h_tmp = std::mem::take(&mut self.h_streams);
                let mut m_tmp = std::mem::take(&mut self.mixed_in);
                let collapse_res = self.collapse_output_hc_single(&model, &h_tmp, &mut m_tmp);
                let write_res = if collapse_res.is_ok() {
                    self.write_final_aux_tap_rows(&m_tmp, 1)
                } else {
                    Ok(())
                };
                self.h_streams = h_tmp;
                self.mixed_in = m_tmp;
                collapse_res?;
                write_res?;
            }
            self.logits_valid = false;
            return Ok((0, false));
        }

        let t = moe_prof::start();
        let (tok, used_top2) = if fused_head_done {
            self.last_top2 = fused_top2;
            if Self::top2_usable(fused_top2, cfg.vocab_size) {
                self.logits_valid = false;
                (fused_top2.best_id, true)
            } else {
                self.invoke_lm_head_full_single(&model)?;
                (crate::gemma4_dsp::argmax_raw(&self.logits), false)
            }
        } else if top2_only {
            self.compute_final_logits_top2(&model)?
        } else {
            self.compute_final_logits(&model)?;
            (0, false)
        };
        if self.aux_final_slot.is_some() {
            let m_tmp = std::mem::take(&mut self.mixed_in);
            let wres = self.write_final_aux_tap_rows(&m_tmp, 1);
            self.mixed_in = m_tmp;
            wres?;
        }
        if self.profile || self.logits_hash_enabled {
            if used_top2 {
                self.logits_hash = hash_top2_entry(self.logits_hash, tok, self.last_top2);
            } else {
                self.logits_hash = logits_hash_fold(self.logits_hash, &self.logits);
            }
            self.logits_hash_steps += 1;
        }
        if let (Some(t), Some(t_step)) = (t, t_step) {
            moe_prof::LOGITS.add(t);
            moe_prof::STEP.add(t_step);
        }
        Ok((tok, used_top2))
    }
}

#[cfg(test)]
mod ple_layer_batch_tests {
    use super::*;

    fn rand_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v.push(((x % 2001) as f32 - 1000.0) * scale);
        }
        v
    }

    #[test]
    fn run_ple_layer_batch_matches_serial_bit_exact() {
        let cfg = Qwen4MoeConfig {
            vocab_size: 32,
            hidden_size: 64,
            num_hidden_layers: 2,
            hc_count: 4,
            hc_lowrank: 16,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers: vec![true, false],
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 1,
            ssm_conv_kernel: 4,
            ssm_state_size: 16,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 32,
            shared_expert_intermediate_size: 32,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_head_dim: 32,
            ple_conv_kernel: 4,
            ple_eos_token_id: 0,
            ple_layer_multipliers: vec![17, 31, 47],
            ple_head_offsets: vec![0, 4, 8, 12],
            ple_head_vocab_sizes: vec![4, 4, 4, 4],
            tie_word_embeddings: false,
            eos_token_ids: vec![0],
        };
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let dil = 3usize;
        let st_len = (cfg.ple_conv_kernel - 1) * dil + 1;
        let ple_w = PleLayerWeights {
            key_proj: String::new(),
            value_proj: String::new(),
            norm_key: vec![1.0; hc_hs],
            norm_query: rand_f32(hc_hs, 0x1111_2222, 0.001)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect(),
            norm_conv: rand_f32(hc_hs, 0x3333_4444, 0.001)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect(),
            conv1d: rand_f32(hc_hs * cfg.ple_conv_kernel, 0x5555_6666, 0.0005),
        };
        let pool = CpuPool::new(4);
        let init_hist = rand_f32(st_len * hc_hs, 0x7777_8888, 0.001);

        for &batch in &[4usize, 7, 32] {
            let chunk_toks: Vec<u32> = (0..batch).map(|i| (i % 13) as u32).collect();
            let key_n_b = rand_f32(batch * hc_hs, 0xaaaa_0001 + batch as u64, 0.002);
            let val_b = rand_f32(batch * hs, 0xbbbb_0001 + batch as u64, 0.002);
            let mut h_par = rand_f32(batch * hc_hs, 0xcccc_0001 + batch as u64, 0.002);
            let mut h_ser = h_par.clone();

            let mut st_par = PleState {
                prev_tokens: [0, 5],
                conv_hist: init_hist.clone(),
                ring_pos: 2,
                state_len: st_len,
                dilation: dil,
            };
            let mut st_ser = st_par.clone();

            run_ple_layer_batch_core(&cfg, &pool, &mut st_par, &ple_w, &chunk_toks, &key_n_b, &val_b, &mut h_par);

            let inv_sqrt_hs = 1.0 / (hs as f32).sqrt();
            let mut qn = vec![0.0f32; hc_hs];
            let mut gv = vec![0.0f32; hc_hs];
            let mut gv_n = vec![0.0f32; hc_hs];
            for (t, &tok) in chunk_toks.iter().enumerate() {
                let base = t * hc_hs;
                let ht = &mut h_ser[base..base + hc_hs];
                let kn = &key_n_b[base..base + hc_hs];
                let vl = &val_b[t * hs..(t + 1) * hs];
                st_ser.prev_tokens = next_prev_tokens(&cfg, tok, st_ser.prev_tokens);
                group_rmsnorm(ht, &ple_w.norm_query, hs, cfg.rms_norm_eps, &mut qn);
                for s in 0..hc {
                    let off = s * hs;
                    let mut dot = 0.0f32;
                    for d in 0..hs {
                        dot += kn[off + d] * qn[off + d];
                    }
                    let g_raw = dot * inv_sqrt_hs;
                    let g_sign = if g_raw > 0.0 {
                        1.0
                    } else if g_raw < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    let g = g_raw.abs().max(1e-6).sqrt() * g_sign;
                    let sig = sigmoid(g);
                    for d in 0..hs {
                        gv[off + d] = sig * vl[d];
                    }
                }
                group_rmsnorm(&gv, &ple_w.norm_conv, hs, cfg.rms_norm_eps, &mut gv_n);
                let r0 = st_ser.ring_pos;
                let r1 = (r0 + dil) % st_len;
                let r2 = (r0 + 2 * dil) % st_len;
                let h0 = &st_ser.conv_hist[r0 * hc_hs..(r0 + 1) * hc_hs];
                let h1 = &st_ser.conv_hist[r1 * hc_hs..(r1 + 1) * hc_hs];
                let h2 = &st_ser.conv_hist[r2 * hc_hs..(r2 + 1) * hc_hs];
                for c in 0..hc_hs {
                    let w = &ple_w.conv1d[c * 4..(c + 1) * 4];
                    let conv = w[0] * h0[c] + w[1] * h1[c] + w[2] * h2[c] + w[3] * gv_n[c];
                    ht[c] += gv[c] + silu(conv);
                }
                st_ser.conv_hist[r0 * hc_hs..(r0 + 1) * hc_hs].copy_from_slice(&gv_n);
                st_ser.ring_pos = (r0 + 1) % st_len;
            }

            assert_eq!(st_par.prev_tokens, st_ser.prev_tokens);
            assert_eq!(st_par.ring_pos, st_ser.ring_pos);
            assert_eq!(
                h_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                h_ser.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "h_streams_b mismatch for batch={batch}"
            );
            assert_eq!(
                st_par.conv_hist.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                st_ser.conv_hist.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "conv_hist mismatch for batch={batch}"
            );
        }
    }
}
