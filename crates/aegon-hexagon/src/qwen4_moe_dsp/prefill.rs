use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4VerifyStats {
    pub batch: usize,
    pub unique_experts: u64,
    pub routed_assignments: u64,
    pub demand_misses: u64,
    pub demand_miss_bytes: u64,
    pub dio_bytes: u64,
}

impl Qwen4MoeHexagonSession {
    fn invoke_prefill_moe_chunk(
        model: &Qwen4MoeHexagonModel,
        desc: &Qwen4PrefillDesc,
        groups: &[Qwen4ExpGroup],
        miss_ptrs: &[usize],
        miss_sync_lens: &[usize],
        h_out: Option<&mut [f32]>,
        next_routes: Option<&mut [Qwen4RouteOut]>,
        next_la_out: Option<&mut [f32]>,
    ) -> Result<(), String> {
        debug_assert_eq!(miss_ptrs.len(), miss_sync_lens.len());
        let mut dummy_grp = Qwen4ExpGroup::default();
        let mut dummy_h = [0.0f32; 1];
        let mut stats = [0u64; 4];

        let mut args: Vec<RemoteArg> = Vec::with_capacity(5 + miss_ptrs.len());
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: (desc as *const Qwen4PrefillDesc) as *mut c_void,
                n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
            },
        });
        if groups.is_empty() {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut dummy_grp as *mut Qwen4ExpGroup).cast(),
                    n_len: std::mem::size_of::<Qwen4ExpGroup>(),
                },
            });
        } else {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: groups.as_ptr() as *mut c_void,
                    n_len: std::mem::size_of_val(groups),
                },
            });
        }
        for (&mp, &sync_len) in miss_ptrs.iter().zip(miss_sync_lens) {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: mp as *mut c_void,
                    n_len: sync_len,
                },
            });
        }
        let n_in = args.len() as u32;

        if let Some(ro) = next_routes {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: ro.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(ro),
                },
            });
        } else if let Some(ho) = h_out {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: ho.as_mut_ptr().cast(),
                    n_len: ho.len() * 4,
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
                n_len: std::mem::size_of_val(&stats),
            },
        });
        let mut n_out = 2u32;
        if let Some(la) = next_la_out {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: la.as_mut_ptr().cast(),
                    n_len: la.len() * 4,
                },
            });
            n_out = 3u32;
        }

        model.rpc.invoke(model.dsp_handle, 16, n_in, n_out, &mut args)
    }

    pub(super) fn run_method16_chunk(
        &mut self, model: &Qwen4MoeHexagonModel, chunk_toks: &[u32], pos0: usize,
        capture_snaps: bool, need_final_h: bool,
        h_streams_b: &mut [f32], aux_batch: &mut [f32], routes: &mut [Qwen4RouteOut],
    ) -> Result<Qwen4VerifyStats, String> {
        let ple_prefetched = if capture_snaps { self.prepare_ple_dsp_for_verify(model, chunk_toks)? } else { None };
        if let Some(link) = self.step_link.as_mut() { link.pause()?; }
        self.expert_cache.set_batch_prefetch_mode(true);
        let res = self.run_method16_chunk_inner(
            model,
            chunk_toks,
            pos0,
            capture_snaps,
            need_final_h,
            h_streams_b,
            aux_batch,
            routes,
            ple_prefetched,
        );
        self.expert_cache.set_batch_prefetch_mode(false);
        res
    }

    fn run_method16_chunk_inner(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        chunk_toks: &[u32],
        pos0: usize,
        capture_snaps: bool,
        need_final_h: bool,
        h_streams_b: &mut [f32],
        aux_batch: &mut [f32],
        routes: &mut [Qwen4RouteOut],
        mut ple_prefetched: Option<Vec<NgramPrep>>,
    ) -> Result<Qwen4VerifyStats, String> {
        let cfg = &model.cfg;
        let batch = chunk_toks.len();
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let top_k = cfg.num_experts_per_tok;
        let mut dummy_in = [0.0f32; 1];
        let mut trunk_stats = [0u64; 4];
        let mut pass_stats = Qwen4VerifyStats {
            batch,
            ..Default::default()
        };

        let mut ngram = if ple_prefetched.is_some() {
            NgramAhead(None)
        } else {
            self.start_ngram_prep(chunk_toks)
        };

        for (t, &tok) in chunk_toks.iter().enumerate() {
            model
                .weights
                .lookup_row_f32("token_embd.weight", tok as usize, &mut self.mixed_in)?;
            let base = t * hc_hs;
            for s in 0..hc {
                h_streams_b[base + s * hs..base + (s + 1) * hs].copy_from_slice(&self.mixed_in);
            }
            let pos_f = (pos0 + t) as f32;
            let ab = &mut aux_batch[t * 128..(t + 1) * 128];
            for (i, &inv_f) in model.inv_freq.iter().enumerate() {
                let ang = pos_f * inv_f;
                ab[i] = ang.cos();
                ab[64 + i] = ang.sin();
            }
        }

        let mut trunk_already_run = false;
        let mut have_la_mixed = false;
        for l in 0..cfg.num_hidden_layers {
            if !trunk_already_run {
                let has_ple = model.ple_weights[l].is_some();
                if let Some(ple_w) = &model.ple_weights[l] {
                    let prep = match ple_prefetched.take() {
                        Some(p) => p,
                        None => self.ngram_prep(&mut ngram, chunk_toks, ple_w)?,
                    };
                    for (t, &tok) in chunk_toks.iter().enumerate() {
                        let base = t * hc_hs;
                        self.h_streams
                            .copy_from_slice(&h_streams_b[base..base + hc_hs]);
                        self.run_ple_layer(tok, ple_w, &prep[t])?;
                        h_streams_b[base..base + hc_hs].copy_from_slice(&self.h_streams);
                        if capture_snaps && t + 1 < batch
                            && let Some(ple) = &self.ple_state
                        {
                            self.verify_ple_snaps.capture_step(t, ple);
                        }
                    }
                }

                let load_h_in = (l == 0) || has_ple;
                let mut ldesc = model.layer_descs[l];
                ldesc.pos = pos0 as u32;
                ldesc.state_dsp_va = self.state_dsp_va as u32;

                let use_dn_snap =
                    capture_snaps && batch >= 2 && cfg.is_recurrent(l) && self.snap_dsp_va != 0;
                let (snap_conv_off, snap_s_off, snap_inputs_off) = if use_dn_snap {
                    let (sc, ss) = model.layer_snap_offs[l];
                    let dn_i = model.layer_dn_idx[l].expect("recurrent layer must have dn_idx");
                    let inp_off = layer_snap_inputs_off(
                        model.snap_step_stride,
                        dn_i,
                        self.snap_max_batch,
                        model.snap_input_row_bytes,
                    );
                    (sc, ss, inp_off)
                } else {
                    (0u32, 0u32, 0u32)
                };

                let want_la = self.lookahead_enabled && (l + 1 < cfg.num_hidden_layers);
                if want_la && self.lookahead_mixed_b.len() < batch * hs {
                    self.lookahead_mixed_b.resize(batch * hs, 0.0f32);
                }
                let trunk_flags = (if load_h_in { 1u32 } else { 0u32 })
                    | (if want_la { 2u32 } else { 0u32 })
                    | (if use_dn_snap { Q4P_FLAG_SNAP_REPLAY } else { 0u32 });

                let trunk_desc = Qwen4PrefillDesc {
                    op_code: 0,
                    batch: batch as u32,
                    flags: trunk_flags,
                    hs: hs as u32,
                    hc: hc as u32,
                    inter: cfg.moe_intermediate_size as u32,
                    gate_bytes: 0,
                    up_bytes: 0,
                    n_groups: 0,
                    snap_dsp_va: if use_dn_snap {
                        self.snap_dsp_va as u32
                    } else {
                        0
                    },
                    snap_step_stride: snap_inputs_off,
                    snap_conv_off,
                    snap_s_off,
                    exps_had_log2: 0,
                    top_k: top_k as u32,
                    layer: ldesc,
                };
                if want_la {
                    let mut trunk_args = [
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: (&trunk_desc as *const Qwen4PrefillDesc) as *mut c_void,
                                n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: aux_batch.as_ptr() as *mut c_void,
                                n_len: batch * 128 * 4,
                            },
                        },
                        if load_h_in {
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: h_streams_b.as_ptr() as *mut c_void,
                                    n_len: batch * hc_hs * 4,
                                },
                            }
                        } else {
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: dummy_in.as_mut_ptr().cast(),
                                    n_len: 4,
                                },
                            }
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: routes.as_mut_ptr().cast(),
                                n_len: batch * std::mem::size_of::<Qwen4RouteOut>(),
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: trunk_stats.as_mut_ptr().cast(),
                                n_len: std::mem::size_of_val(&trunk_stats),
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: self.lookahead_mixed_b.as_mut_ptr().cast(),
                                n_len: batch * hs * 4,
                            },
                        },
                    ];
                    model.rpc.invoke(model.dsp_handle, 16, 3, 3, &mut trunk_args)?;
                } else {
                    let mut trunk_args = [
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: (&trunk_desc as *const Qwen4PrefillDesc) as *mut c_void,
                                n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: aux_batch.as_ptr() as *mut c_void,
                                n_len: batch * 128 * 4,
                            },
                        },
                        if load_h_in {
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: h_streams_b.as_ptr() as *mut c_void,
                                    n_len: batch * hc_hs * 4,
                                },
                            }
                        } else {
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: dummy_in.as_mut_ptr().cast(),
                                    n_len: 4,
                                },
                            }
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: routes.as_mut_ptr().cast(),
                                n_len: batch * std::mem::size_of::<Qwen4RouteOut>(),
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: trunk_stats.as_mut_ptr().cast(),
                                n_len: std::mem::size_of_val(&trunk_stats),
                            },
                        },
                    ];
                    model.rpc.invoke(model.dsp_handle, 16, 3, 2, &mut trunk_args)?;
                }
                have_la_mixed = want_la;
            }

            let en = &model.expert_names[l];
            let slot_stride = self.expert_cache.slot_stride();
            let plan = self.expert_cache.plan_grouped_batch(
                &model.weights,
                l,
                en,
                &routes[..batch],
                top_k,
            )?;

            pass_stats.unique_experts += (plan.hit_groups.len() + plan.miss_groups.len()) as u64;
            pass_stats.routed_assignments += (batch * top_k) as u64;
            for j in plan.miss_jobs.iter().flatten() {
                pass_stats.demand_misses += 1;
                pass_stats.demand_miss_bytes += match &j.src {
                    MissSrc::Aegon(b) => b.len() as u64,
                    MissSrc::AegonDirect { payload_len, .. } => *payload_len as u64,
                    MissSrc::Gguf { gate, up, down } => {
                        (gate.len() + up.len() + down.len()) as u64
                    }
                };
            }

            if need_final_h && !capture_snaps && l == 0 && batch > 0 {
                let r_last = &routes[batch - 1];
                let slot_vec = &mut self.prefill_last_preds[0];
                slot_vec.clear();
                for k in 0..top_k {
                    slot_vec.push((r_last.top_idx[k], r_last.top_w[k] * 0.6));
                }
            }

            if have_la_mixed && l + 1 < cfg.num_hidden_layers {
                if need_final_h && !capture_snaps && batch > 0 {
                    let last_h = &self.lookahead_mixed_b[(batch - 1) * hs..batch * hs];
                    predict_batch_lookahead_with_probs(
                        last_h,
                        1,
                        hs,
                        &self.lookahead_routers[l + 1],
                        cfg.num_experts,
                        top_k,
                        top_k,
                        &mut self.prefill_last_preds[l + 1],
                        &mut self.lookahead_scratch,
                    );
                }
                let max_cand = (batch * top_k).min(MAX_BATCH_LOOKAHEAD_EXPERTS);
                predict_batch_lookahead_with_probs(
                    &self.lookahead_mixed_b[..batch * hs],
                    batch,
                    hs,
                    &self.lookahead_routers[l + 1],
                    cfg.num_experts,
                    top_k,
                    max_cand,
                    &mut self.lookahead_eids,
                    &mut self.lookahead_scratch,
                );
                let _ = self.expert_cache.hint_next_layer_experts_gated(
                    &model.weights,
                    l + 1,
                    &model.expert_names[l + 1],
                    &self.lookahead_eids,
                );
            }

            let can_fuse_next =
                (l + 1 < cfg.num_hidden_layers) && model.ple_weights[l + 1].is_none();
            let want_next_la =
                can_fuse_next && self.lookahead_enabled && (l + 2 < cfg.num_hidden_layers);
            if want_next_la && self.lookahead_mixed_b.len() < batch * hs {
                self.lookahead_mixed_b.resize(batch * hs, 0.0f32);
            }
            let next_needs_h = (l + 1 < cfg.num_hidden_layers
                && model.ple_weights[l + 1].is_some())
                || (l + 1 == cfg.num_hidden_layers && need_final_h);

            let make_moe_desc = |n_groups: usize, flags: u32, fuse_next: bool| {
                let mut desc = build_prefill_moe_desc(
                    en,
                    batch,
                    hs,
                    hc,
                    cfg.moe_intermediate_size,
                    top_k,
                    n_groups,
                    flags,
                );
                if fuse_next {
                    let nl = l + 1;
                    desc.flags |= 16u32 | if want_next_la { 32u32 } else { 0u32 };
                    let mut nldesc = model.layer_descs[nl];
                    nldesc.pos = pos0 as u32;
                    nldesc.state_dsp_va = self.state_dsp_va as u32;
                    desc.layer = nldesc;
                    let use_dn_snap = capture_snaps
                        && batch >= 2
                        && cfg.is_recurrent(nl)
                        && self.snap_dsp_va != 0;
                    if use_dn_snap {
                        let (sc, ss) = model.layer_snap_offs[nl];
                        let dn_i = model.layer_dn_idx[nl].expect("recurrent layer must have dn_idx");
                        desc.flags |= Q4P_FLAG_SNAP_REPLAY;
                        desc.snap_dsp_va = self.snap_dsp_va as u32;
                        desc.snap_step_stride = layer_snap_inputs_off(
                            model.snap_step_stride,
                            dn_i,
                            self.snap_max_batch,
                            model.snap_input_row_bytes,
                        );
                        desc.snap_conv_off = sc;
                        desc.snap_s_off = ss;
                    }
                }
                desc
            };

            let n_miss_uniq = plan.miss_groups.len();
            let mut miss_ranges: Vec<std::ops::Range<usize>> = Vec::new();
            let mut ms = 0usize;
            while ms < n_miss_uniq {
                let me = (ms + Q4_PREFILL_MISS_CHUNK).min(n_miss_uniq);
                miss_ranges.push(ms..me);
                ms = me;
            }

            if miss_ranges.is_empty() {
                let flags = 1u32 | 2u32 | if !can_fuse_next && next_needs_h { 4u32 } else { 0u32 };
                let desc = make_moe_desc(plan.hit_groups.len(), flags, can_fuse_next);
                let h_out_opt = if !can_fuse_next && next_needs_h {
                    Some(&mut h_streams_b[..batch * hc_hs])
                } else {
                    None
                };
                let next_ro_opt = if can_fuse_next {
                    Some(&mut routes[..batch])
                } else {
                    None
                };
                let next_la_opt = if want_next_la {
                    Some(&mut self.lookahead_mixed_b[..batch * hs])
                } else {
                    None
                };
                Self::invoke_prefill_moe_chunk(
                    model,
                    &desc,
                    &plan.hit_groups,
                    &[],
                    &[],
                    h_out_opt,
                    next_ro_opt,
                    next_la_opt,
                )?;
            } else {
                let dio_pool = self.expert_cache.direct_pool();
                let first_miss_range = miss_ranges[0].clone();
                let did_prequant = if !plan.hit_groups.is_empty() {
                    let hit_desc = make_moe_desc(plan.hit_groups.len(), 1u32, false);
                    let rpc_res: Result<(), String> = std::thread::scope(|s| {
                        let rpc_handle = s.spawn(|| {
                            Self::invoke_prefill_moe_chunk(
                                model,
                                &hit_desc,
                                &plan.hit_groups,
                                &[],
                                &[],
                                None,
                                None,
                                None,
                            )
                        });
                        let miss_res = run_miss_jobs_opt_in_scope_dio(
                            s,
                            &plan.miss_jobs[first_miss_range],
                            en,
                            slot_stride,
                            dio_pool,
                        );
                        let rpc_join = rpc_handle
                            .join()
                            .map_err(|_| "Method 16 hit thread panicked".to_string())?;
                        rpc_join?;
                        miss_res
                    });
                    rpc_res?;
                    true
                } else {
                    run_miss_jobs_opt_dio(&plan.miss_jobs[first_miss_range], en, slot_stride, dio_pool)?;
                    false
                };

                for ci in 0..miss_ranges.len() {
                    let r_cur = miss_ranges[ci].clone();
                    let is_last = ci + 1 == miss_ranges.len();
                    let fuse_this = is_last && can_fuse_next;
                    let flags = (if ci == 0 && !did_prequant { 1u32 } else { 0u32 })
                        | if is_last {
                            2u32 | if !fuse_this && next_needs_h { 4u32 } else { 0u32 }
                        } else {
                            0u32
                        };
                    let desc = make_moe_desc(r_cur.len(), flags, fuse_this);

                    if !is_last {
                        let r_next = miss_ranges[ci + 1].clone();
                        let rpc_res: Result<(), String> = std::thread::scope(|s| {
                            let rpc_handle = s.spawn(|| {
                                Self::invoke_prefill_moe_chunk(
                                    model,
                                    &desc,
                                    &plan.miss_groups[r_cur.clone()],
                                    &plan.miss_ptrs[r_cur.clone()],
                                    &plan.miss_sync_lens[r_cur.clone()],
                                    None,
                                    None,
                                    None,
                                )
                            });
                            let miss_res = run_miss_jobs_opt_in_scope_dio(
                                s,
                                &plan.miss_jobs[r_next],
                                en,
                                slot_stride,
                                dio_pool,
                            );
                            let rpc_join = rpc_handle
                                .join()
                                .map_err(|_| "Method 16 miss thread panicked".to_string())?;
                            rpc_join?;
                            miss_res
                        });
                        rpc_res?;
                    } else {
                        let h_out_opt = if !fuse_this && next_needs_h {
                            Some(&mut h_streams_b[..batch * hc_hs])
                        } else {
                            None
                        };
                        let next_ro_opt = if fuse_this {
                            Some(&mut routes[..batch])
                        } else {
                            None
                        };
                        let next_la_opt = if fuse_this && want_next_la {
                            Some(&mut self.lookahead_mixed_b[..batch * hs])
                        } else {
                            None
                        };
                        Self::invoke_prefill_moe_chunk(
                            model,
                            &desc,
                            &plan.miss_groups[r_cur.clone()],
                            &plan.miss_ptrs[r_cur.clone()],
                            &plan.miss_sync_lens[r_cur],
                            h_out_opt,
                            next_ro_opt,
                            next_la_opt,
                        )?;
                    }
                }
            }

            if can_fuse_next {
                trunk_already_run = true;
                have_la_mixed = want_next_la;
            } else {
                trunk_already_run = false;
                have_la_mixed = false;
            }
        }
        Ok(pass_stats)
    }

    fn emit_aux_sink_rows(
        &mut self,
        sink: &mut dyn AuxHiddenSink,
        start_pos: usize,
        rows: usize,
    ) -> Result<(), String> {
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        if sink.prefers_device_buffer() {
            sink.on_aux_chunk(
                start_pos,
                rows,
                AuxHiddenChunk::DeviceBuffer {
                    handle: self.aux_tap_dsp_va,
                    byte_offset: 0,
                    dtype: AuxHiddenDtype::F32,
                },
            )
        } else {
            if !self.aux_tap_host_synced.get() {
                self.sync_aux_tap_to_host(rows)?;
                self.aux_tap_host_synced.set(true);
            }
            // SAFETY: `aux_tap_ptr` holds `rows * aux_dim` f32s synced from DSP.
            let sl = unsafe {
                std::slice::from_raw_parts(self.aux_tap_ptr as *const f32, rows * aux_dim)
            };
            sink.on_aux_chunk(start_pos, rows, AuxHiddenChunk::HostF32(sl))
        }
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_tokens_with_aux(tokens, None)
    }

    pub fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        mut aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        if tokens.is_empty() {
            return Ok(());
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err("context length exceeded".into());
        }
        if aux_sink.is_some() && self.aux_hidden_layers.is_empty() {
            return Err("prefill_tokens_with_aux called without set_aux_hidden_layers".into());
        }
        self.recheck_turn_headroom();
        self.ensure_aux_tap_active()?;

        let initial_pos = self.pos;
        let stream_aux = aux_sink.is_some()
            && !self.aux_hidden_layers.is_empty()
            && self.aux_tap_dsp_va != 0;
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();

        for v in &mut self.prefill_last_preds {
            v.clear();
        }
        let requested_b: usize = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Q4_PREFILL_MAX_B)
            .clamp(1, Q4_PREFILL_MAX_B);
        let prefill_b = if let Some((_, caps, _, max_layer)) = self.expert_cache.two_pool_info() {
            compute_max_prefill_batch_two_pool(cfg, caps, max_layer, requested_b)
        } else {
            compute_max_prefill_batch(cfg, self.expert_cache.slot_count(), requested_b)
        };
        let can_batch = model.can_batch_method16 && tokens.len() >= 4 && prefill_b >= 4;

        if !can_batch {
            for (i, &tok) in tokens.iter().enumerate() {
                let is_last = i + 1 == tokens.len();
                let tok_pos = self.pos;
                self.recording_prefill_preds = is_last;
                let r = self.forward_token(tok, is_last);
                self.recording_prefill_preds = false;
                if let Err(e) = r {
                    if let Some(sink) = aux_sink.as_deref_mut() {
                        sink.rollback(initial_pos);
                    }
                    return Err(e);
                }
                if stream_aux
                    && let Some(sink) = aux_sink.as_deref_mut()
                    && let Err(e) = self.emit_aux_sink_rows(sink, tok_pos, 1)
                {
                    sink.rollback(initial_pos);
                    return Err(e);
                }
            }
            if self.lookahead_enabled {
                let _ = self.expert_cache.submit_warmup_prefetches(
                    &model.weights,
                    &model.expert_names,
                    &self.prefill_last_preds,
                );
            }
            return Ok(());
        }

        let stats_before = self.expert_cache.stats();
        let mut h_streams_b = vec![0.0f32; prefill_b * hc_hs];
        let mut aux_batch = vec![0.0f32; prefill_b * 128];
        let mut routes = vec![Qwen4RouteOut::default(); prefill_b];
        let mut final_mixed_b = if self.aux_final_slot.is_some() {
            vec![0.0f32; prefill_b * hs]
        } else {
            Vec::new()
        };

        let mut offset = 0usize;
        while offset < tokens.len() {
            let rem = tokens.len() - offset;
            if rem < 4 {
                for i in offset..tokens.len() {
                    let is_last = i + 1 == tokens.len();
                    let tok_pos = self.pos;
                    self.recording_prefill_preds = is_last;
                    let r = self.forward_token(tokens[i], is_last);
                    self.recording_prefill_preds = false;
                    if let Err(e) = r {
                        if let Some(sink) = aux_sink.as_deref_mut() {
                            sink.rollback(initial_pos);
                        }
                        return Err(e);
                    }
                    if stream_aux
                        && let Some(sink) = aux_sink.as_deref_mut()
                        && let Err(e) = self.emit_aux_sink_rows(sink, tok_pos, 1)
                    {
                        sink.rollback(initial_pos);
                        return Err(e);
                    }
                }
                break;
            }

            let batch = rem.min(prefill_b);
            let chunk_toks = &tokens[offset..offset + batch];
            let is_last_chunk = offset + batch == tokens.len();
            let pos0 = self.pos;
            let need_h = is_last_chunk || self.aux_final_slot.is_some();

            if let Err(e) = self.run_method16_chunk(
                &model,
                chunk_toks,
                pos0,
                false,
                need_h,
                &mut h_streams_b,
                &mut aux_batch,
                &mut routes,
            ) {
                if let Some(sink) = aux_sink.as_deref_mut() {
                    sink.rollback(initial_pos);
                }
                return Err(e);
            }

            if !self.aux_hidden_layers.is_empty() {
                self.aux_tap_rows = batch;
                self.aux_tap_host_synced.set(false);
                if self.aux_final_slot.is_some() {
                    for t in 0..batch {
                        if let Err(e) = self.collapse_output_hc_single(
                            &model,
                            &h_streams_b[t * hc_hs..(t + 1) * hc_hs],
                            &mut final_mixed_b[t * hs..(t + 1) * hs],
                        ) {
                            if let Some(sink) = aux_sink.as_deref_mut() {
                                sink.rollback(initial_pos);
                            }
                            return Err(e);
                        }
                    }
                    if let Err(e) = self.write_final_aux_tap_rows(&final_mixed_b, batch) {
                        if let Some(sink) = aux_sink.as_deref_mut() {
                            sink.rollback(initial_pos);
                        }
                        return Err(e);
                    }
                }
                if stream_aux
                    && let Some(sink) = aux_sink.as_deref_mut()
                    && let Err(e) = self.emit_aux_sink_rows(sink, pos0, batch)
                {
                    sink.rollback(initial_pos);
                    return Err(e);
                }
            }

            self.pos += batch;
            offset += batch;
            if self.profile {
                self.prof_tokens += batch as u64;
            }

            if is_last_chunk {
                let last_base = (batch - 1) * hc_hs;
                self.h_streams
                    .copy_from_slice(&h_streams_b[last_base..last_base + hc_hs]);
                if let Err(e) = self.compute_final_logits(&model) {
                    if let Some(sink) = aux_sink.as_deref_mut() {
                        sink.rollback(initial_pos);
                    }
                    return Err(e);
                }
                if self.logits_hash_enabled {
                    self.logits_hash = logits_hash_fold(self.logits_hash, &self.logits);
                    self.logits_hash_steps += 1;
                }
            }
        }

        if debug_moe_enabled() {
            let sa = self.expert_cache.stats();
            let dh = sa.hits - stats_before.hits;
            let dm = sa.misses - stats_before.misses;
            let tot = (dh + dm).max(1);
            eprintln!(
                "[aegon-qwen4-moe] prefill tokens={} B={} batched=true uniq_hits={} uniq_misses={} hit_rate={:.1}% pf_hit={} pf_waste={} slots={}",
                tokens.len(),
                prefill_b,
                dh,
                dm,
                100.0 * (dh as f64) / (tot as f64),
                sa.prefetch_hits - stats_before.prefetch_hits,
                sa.prefetch_wasted - stats_before.prefetch_wasted,
                self.expert_cache.slot_count()
            );
        }
        moe_prof::report("prefill");
        if self.profile {
            self.report_trunk_steps("prefill");
        }
        if self.lookahead_enabled {
            let _ = self.expert_cache.submit_warmup_prefetches(
                &model.weights,
                &model.expert_names,
                &self.prefill_last_preds,
            );
        }
        Ok(())
    }
}
