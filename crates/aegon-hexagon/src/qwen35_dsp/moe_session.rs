use super::*;

pub(super) struct Qwen35MoeSessionState {
    pub(super) expert_cache: HexagonExpertCache,
    pub(super) cache_budget_bytes: usize,
    pub(super) va_reserve_bytes: usize,
    pub(super) step_link: Option<StepLink>,
    pub(super) step_link_mem: Option<(*mut u8, u64)>,
    pub(super) lookahead_enabled: bool,
    pub(super) prefetch_top: usize,
    pub(super) lookahead_hidden: Vec<f32>,
    pub(super) lookahead_mixed_b: Vec<f32>,
    pub(super) lookahead_eids: Vec<u32>,
    pub(super) lookahead_scratch: Vec<i16>,
    pub(super) requested_prefill_b: usize,
    pub(super) max_prefill_batch: usize,
}

unsafe impl Send for Qwen35MoeSessionState {}

impl Qwen35MoeSessionState {
    pub(super) fn new(model: &Qwen35HexagonModel, moe_data: &Qwen35MoeModelData) -> Result<Self, String> {
        let cfg = &model.cfg;
        let moe = &moe_data.moe_cfg;
        let n_moe_layers = cfg.num_hidden_layers.saturating_sub(moe.first_moe_layer);
        let total_model_experts = n_moe_layers.saturating_mul(moe.num_experts);

        let (step_link, step_link_mem) = match open_step_link_raw(&model.rpc, model.dsp_handle) {
            Ok((link, mem)) => (Some(link), Some(mem)),
            Err(_) => (None, None),
        };

        let all_aegon = !moe_data.expert_names.is_empty()
            && moe_data.expert_names.iter().all(|en| en.is_aegon() || en.is_fitq);
        let already_pinned = model
            .model_pinned_bytes
            .saturating_add(model.state_total_bytes as u64)
            .saturating_add(if step_link_mem.is_some() {
                align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096)
            } else {
                0
            });
        let live_avail = aegon_core::mem_guard::read_mem_available_bytes();
        let eff_mem_avail = match (model.mem_avail_at_load, live_avail) {
            (Some(at_load), Some(live)) => Some(at_load.min(live.saturating_add(already_pinned))),
            (Some(at_load), None) => Some(at_load),
            (None, Some(live)) => Some(live.saturating_add(already_pinned)),
            (None, None) => None,
        };
        let env = Qwen35BudgetEnv::from_live(eff_mem_avail);
        let plan = plan_qwen35_moe_cache_with_window(
            cfg,
            moe,
            &moe_data.expert_names,
            moe_data.max_expert_bytes,
            model.static_mapped_bytes,
            model.static_mapped_bytes,
            env,
            model.va_window_bytes,
        );
        if let Some((req, actual)) = plan.explicit_clamped {
            aegon_core::mem_guard::warn_clamped_moe_cache(req, actual);
        }
        let cache_budget_bytes = plan.cache_budget_bytes;
        let va_reserve_bytes = plan.va_reserve_bytes;

        let expert_cache_res = if all_aegon {
            build_qwen35_aegon_expert_cache(
                Arc::clone(&model.rpc),
                model.dsp_handle,
                &model.weights,
                cfg,
                moe,
                &moe_data.expert_names,
                &plan,
            )
        } else {
            HexagonExpertCache::new_with_max_va(
                Arc::clone(&model.rpc),
                model.dsp_handle,
                cfg.num_hidden_layers,
                moe.num_experts,
                moe.top_k,
                moe_data.max_expert_bytes,
                Some(cache_budget_bytes),
                total_model_experts,
            )
        };
        let expert_cache = match expert_cache_res {
            Ok(c) => c,
            Err(e) => {
                drop(step_link);
                if let Some((ptr, va)) = step_link_mem {
                    let sz = std::mem::size_of::<StepLinkMem>();
                    if va != 0 {
                        model.rpc.unmap_static(va, sz);
                    }
                    model.rpc.free_rpcmem(ptr);
                }
                return Err(e);
            }
        };
        if crate::dense_profile_enabled() && expert_cache.two_pool_info().is_none() {
            let slots = expert_cache.slot_count();
            let pct = if total_model_experts > 0 {
                100.0 * (slots as f64) / (total_model_experts as f64)
            } else {
                0.0
            };
            eprintln!(
                "[qwen35-moe] expert_cache: {slots}/{total_model_experts} slots ({pct:.1}%, {:.1} MiB / {:.1} MiB budget)",
                (slots * expert_cache.slot_stride()) as f64 / (1024.0 * 1024.0),
                cache_budget_bytes as f64 / (1024.0 * 1024.0),
            );
        }
        let lookahead_enabled = std::env::var("AEGON_MOE_LOOKAHEAD")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let prefetch_top: usize = std::env::var("AEGON_MOE_PREFETCH_TOP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(moe.top_k)
            .clamp(1, moe.top_k);
        let requested_b: usize = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Q4_PREFILL_MAX_B)
            .clamp(1, Q4_PREFILL_MAX_B);
        let max_prefill_batch =
            compute_q35_moe_max_prefill_batch_for_cache(cfg, moe, &expert_cache, requested_b);
        Ok(Self {
            expert_cache,
            cache_budget_bytes,
            va_reserve_bytes,
            step_link,
            step_link_mem,
            lookahead_enabled,
            prefetch_top,
            lookahead_hidden: vec![0.0f32; cfg.hidden_size],
            lookahead_mixed_b: Vec::new(),
            lookahead_eids: Vec::with_capacity(MAX_BATCH_LOOKAHEAD_EXPERTS.max(moe.top_k)),
            lookahead_scratch: vec![0i16; cfg.hidden_size],
            requested_prefill_b: requested_b,
            max_prefill_batch,
        })
    }

    pub(super) fn reopen_step_link(&mut self, model: &Qwen35HexagonModel) {
        if self.step_link.is_some() {
            return;
        }
        let Some((ptr, dsp_va)) = self.step_link_mem else {
            return;
        };
        if dsp_va == 0
            || dsp_va > u32::MAX as u64
            || !(ptr as usize).is_multiple_of(std::mem::align_of::<StepLinkMem>())
        {
            return;
        }
        unsafe { std::ptr::write_bytes(ptr, 0, std::mem::size_of::<StepLinkMem>()) };
        let (rpc_c, handle) = (Arc::clone(&model.rpc), model.dsp_handle);
        let serve = Box::new(move |params: [u32; 3]| {
            let mut args = [RemoteArg {
                buf: RemoteBuf {
                    pv: params.as_ptr() as *mut c_void,
                    n_len: std::mem::size_of_val(&params),
                },
            }];
            rpc_c.invoke_untimed(handle, METHOD_STEP_LINK_SERVE, 1, 0, &mut args)
        });
        if let Ok(mut link) = unsafe { StepLink::new(ptr.cast(), dsp_va as u32, serve) } {
            let _ = link.pause();
            self.step_link = Some(link);
        }
    }

    pub(super) fn pause_step_link(&mut self) -> Result<(), String> {
        if let Some(link) = self.step_link.as_mut() {
            link.pause()?;
        }
        Ok(())
    }

    pub(super) fn reserve_va_for_drafter(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
        drafter_va_bytes: usize,
    ) -> Result<usize, String> {
        let cfg = &model.cfg;
        let moe = &moe_data.moe_cfg;
        let n_moe_layers = cfg.num_hidden_layers.saturating_sub(moe.first_moe_layer);
        let total_model_experts = n_moe_layers.saturating_mul(moe.num_experts);
        let max_cache_and_drafter = model
            .va_window_bytes
            .saturating_sub(model.static_mapped_bytes.saturating_add(self.va_reserve_bytes as u64))
            as usize;
        let current_free = max_cache_and_drafter.saturating_sub(self.expert_cache.total_bytes());
        let release_needed = drafter_va_bytes.saturating_sub(current_free);
        if release_needed == 0 {
            return Ok(0);
        }

        let min_slots = (moe.top_k * 2).max(32);
        let had_step_link = self.step_link.take().is_some();
        let res = self.expert_cache.release_va(
            model.dsp_handle,
            release_needed,
            min_slots,
            total_model_experts,
        );
        self.max_prefill_batch = compute_q35_moe_max_prefill_batch_for_cache(
            cfg,
            moe,
            &self.expert_cache,
            self.requested_prefill_b,
        );
        if had_step_link {
            self.reopen_step_link(model);
        }
        res
    }

    pub(super) fn restore_drafter_va(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
    ) -> usize {
        let cfg = &model.cfg;
        let moe = &moe_data.moe_cfg;
        let n_moe_layers = cfg.num_hidden_layers.saturating_sub(moe.first_moe_layer);
        let total_model_experts = n_moe_layers.saturating_mul(moe.num_experts);
        let target_max_va = (model
            .va_window_bytes
            .saturating_sub(model.static_mapped_bytes.saturating_add(self.va_reserve_bytes as u64))
            as usize)
            .min(self.cache_budget_bytes);
        let had_step_link = self.step_link.take().is_some();
        let added =
            self.expert_cache
                .restore_va(model.dsp_handle, target_max_va, total_model_experts);
        self.max_prefill_batch = compute_q35_moe_max_prefill_batch_for_cache(
            cfg,
            moe,
            &self.expert_cache,
            self.requested_prefill_b,
        );
        if had_step_link {
            self.reopen_step_link(model);
        }
        added
    }

    pub(super) fn shutdown(&mut self, rpc: &FastRpc, profile: bool) {
        let st = self.expert_cache.stats();
        let tp_stats = self.expert_cache.two_pool_stats();
        let dio_stats = self.expert_cache.direct_io_stats();
        let t2_stats = self.expert_cache.ram_tier_stats();
        self.expert_cache.drain_prefetches();
        self.step_link.take();
        if let Some((ptr, va)) = self.step_link_mem.take() {
            let sz = std::mem::size_of::<StepLinkMem>();
            if va != 0 {
                rpc.unmap_static(va, sz);
            }
            rpc.free_rpcmem(ptr);
        }
        if profile && (st.hits + st.misses) > 0 {
            if let Some((dts, caps, pbytes, cs)) = tp_stats {
                eprintln!(
                    "[qwen35-moe Profile] two-pool: {}={:.1}% ({}/{}, {} slots / {:.1} MiB, evict={}) | {}={:.1}% ({}/{}, {} slots / {:.1} MiB, evict={})",
                    expert_dtype_label(dts[0]),
                    cs[0].hit_rate() * 100.0,
                    cs[0].hits,
                    cs[0].hits + cs[0].misses,
                    caps[0],
                    pbytes[0] as f64 / (1024.0 * 1024.0),
                    cs[0].evictions,
                    expert_dtype_label(dts[1]),
                    cs[1].hit_rate() * 100.0,
                    cs[1].hits,
                    cs[1].hits + cs[1].misses,
                    caps[1],
                    pbytes[1] as f64 / (1024.0 * 1024.0),
                    cs[1].evictions,
                );
            }
            if let Some((path_label, dio)) = dio_stats {
                eprintln!(
                    "[aegon-dio qwen35-dsp] path={} direct_reads={} bounce_reads={} buffered_reads={} bytes={} ({:.1} MiB)",
                    path_label,
                    dio.direct_reads,
                    dio.bounce_reads,
                    dio.buffered_reads,
                    dio.bytes_read,
                    dio.bytes_read as f64 / (1024.0 * 1024.0),
                );
            }
            if let Some(t2) = t2_stats {
                eprintln!(
                    "[aegon-t2 qwen35-dsp] hits={} misses={} ({:.1}%) demotions={} evictions={} resident={:.1} MiB (peak={:.1} MiB)",
                    t2.hits,
                    t2.misses,
                    t2.hit_rate() * 100.0,
                    t2.demotions,
                    t2.evictions,
                    t2.bytes_resident as f64 / (1024.0 * 1024.0),
                    t2.peak_bytes_resident as f64 / (1024.0 * 1024.0),
                );
            }
        }
    }

    pub(super) fn invoke_layer_start(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
        rel_layer: usize,
        pos: usize,
        state_dsp_va: u64,
        aux_buf: &[f32],
        h: &[f32],
        want_lookahead: bool,
        route_out: &mut Qwen4RouteOut,
    ) -> Result<(), String> {
        self.pause_step_link()?;
        let mut desc = moe_data.layer_descs[rel_layer];
        desc.pos = pos as u32;
        desc.state_dsp_va = state_dsp_va as u32;
        let mut stats = [0u64; 4];
        if want_lookahead {
            let mut args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&desc as *const Qwen4LayerDesc) as *mut c_void,
                        n_len: std::mem::size_of::<Qwen4LayerDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: aux_buf.as_ptr() as *mut c_void,
                        n_len: 128 * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: h.as_ptr() as *mut c_void,
                        n_len: h.len() * 4,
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
                        n_len: h.len() * 4,
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 8, 3, 3, &mut args)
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
                        pv: aux_buf.as_ptr() as *mut c_void,
                        n_len: 128 * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: h.as_ptr() as *mut c_void,
                        n_len: h.len() * 4,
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
            model.rpc.invoke(model.dsp_handle, 8, 3, 2, &mut args)
        }
    }

    pub(super) fn invoke_moe_step(
        &mut self,
        model: &Qwen35HexagonModel,
        method: u32,
        step: &Qwen4MoeStepDesc,
        aux_buf: &[f32],
        h_out: &mut [f32],
        miss_ptrs: &[usize],
        miss_vas: &[u32],
        miss_sync_lens: &[usize],
        miss_slot_strides: &[usize],
        next_route: &mut Qwen4RouteOut,
        stats: &mut [u64; 4],
    ) -> Result<(), String> {
        debug_assert_eq!(miss_ptrs.len(), miss_sync_lens.len());
        debug_assert_eq!(miss_vas.len(), miss_sync_lens.len());
        debug_assert_eq!(miss_slot_strides.len(), miss_sync_lens.len());
        let hs = model.cfg.hidden_size;
        if let Some(link) = self.step_link.as_mut() {
            for (&p, &sync_len) in miss_ptrs.iter().zip(miss_sync_lens) {
                cache_write_back(p as *const u8, sync_len);
            }
            let aux_arr: &[f32; 128] = aux_buf[..128]
                .try_into()
                .map_err(|_| "aux_buf shorter than 128 floats")?;
            link.post_with_sync_lens(
                method,
                step.as_bytes(),
                aux_arr,
                miss_vas,
                miss_sync_lens,
                miss_slot_strides,
            )?;
            let h_dst = match step.return_h_streams {
                1 => &mut h_out[..hs],
                2 => &mut self.lookahead_hidden[..hs],
                _ => &mut [][..],
            };
            link.wait(stats, Some(next_route.as_bytes_mut()), h_dst)?;
            return Ok(());
        }

        let (inline_ptrs, inline_lens): (&[usize], &[usize]) = if miss_ptrs.len() > 11 {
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
        let mut args: Vec<RemoteArg> = Vec::with_capacity(5 + inline_ptrs.len());
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: (step as *const Qwen4MoeStepDesc) as *mut c_void,
                n_len: std::mem::size_of::<Qwen4MoeStepDesc>(),
            },
        });
        args.push(RemoteArg {
            buf: RemoteBuf {
                pv: aux_buf.as_ptr() as *mut c_void,
                n_len: 128 * 4,
            },
        });
        for (&mp, &sync_len) in inline_ptrs.iter().zip(inline_lens) {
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
                    pv: h_out.as_mut_ptr().cast(),
                    n_len: hs * 4,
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
        model.rpc.invoke(model.dsp_handle, method, n_in, 3, &mut args)
    }

    pub(super) fn run_single(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
        pos: usize,
        state_dsp_va: u64,
        aux_buf: &[f32],
        h: &mut [f32],
    ) -> Result<(), String> {
        let res = self.run_single_inner(model, moe_data, pos, state_dsp_va, aux_buf, h);
        let pause_res = self.pause_step_link();
        res?;
        pause_res
    }

    pub(super) fn run_single_inner(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
        pos: usize,
        state_dsp_va: u64,
        aux_buf: &[f32],
        h: &mut [f32],
    ) -> Result<(), String> {
        let cfg = &model.cfg;
        let moe = &moe_data.moe_cfg;
        let hs = cfg.hidden_size;
        let top_k = moe.top_k;
        let first_moe = moe.first_moe_layer;
        let n_moe = cfg.num_hidden_layers - first_moe;

        let mut route = Qwen4RouteOut::default();
        let mut next_route = Qwen4RouteOut::default();
        let mut stats = [0u64; 4];

        let mut trunk_already_run = false;
        let mut have_lookahead_hidden = false;
        for rel in 0..n_moe {
            let l = first_moe + rel;
            if !trunk_already_run {
                let want_la = self.lookahead_enabled && (rel + 1 < n_moe);
                self.invoke_layer_start(
                    model,
                    moe_data,
                    rel,
                    pos,
                    state_dsp_va,
                    aux_buf,
                    h,
                    want_la,
                    &mut route,
                )?;
                have_lookahead_hidden = want_la;
            }

            let en = &moe_data.expert_names[rel];
            let slot_stride = self.expert_cache.slot_stride();

            let plan = self.expert_cache.plan_decode_layer(
                &model.weights,
                l,
                en,
                &route.top_idx[..top_k],
                &route.top_w[..top_k],
            )?;

            if self.lookahead_enabled && have_lookahead_hidden && rel + 1 < n_moe {
                moe_data.lookahead_routers[rel + 1].predict_batch(
                    &self.lookahead_hidden,
                    1,
                    top_k,
                    top_k.min(self.prefetch_top),
                    &mut self.lookahead_eids,
                    &mut self.lookahead_scratch,
                );
                let _ = self.expert_cache.hint_next_layer_experts(
                    &model.weights,
                    l + 1,
                    &moe_data.expert_names[rel + 1],
                    &self.lookahead_eids,
                );
            }

            let can_fuse_next = rel + 1 < n_moe;
            let want_next_lookahead = can_fuse_next && self.lookahead_enabled && (rel + 2 < n_moe);
            let make_base_step = |items: &[StepExpertItem], with_next: bool| {
                let mut s = build_qwen35_moe_step_desc(
                    en,
                    hs,
                    moe.expert_intermediate,
                    top_k,
                    items,
                );
                if with_next {
                    if can_fuse_next {
                        s.has_next_layer = 1;
                        s.next_layer = moe_data.layer_descs[rel + 1];
                        s.next_layer.pos = pos as u32;
                        s.next_layer.state_dsp_va = state_dsp_va as u32;
                        if want_next_lookahead {
                            s.return_h_streams = 2;
                        }
                    } else {
                        s.return_h_streams = 1;
                    }
                }
                s
            };

            if plan.miss_exec.is_empty() {
                let hit_items = plan.hit_items();
                let step = make_base_step(&hit_items, true);
                self.invoke_moe_step(
                    model, 9, &step, aux_buf, h, &[], &[], &[], &[], &mut next_route, &mut stats,
                )?;
            } else if plan.miss_jobs.is_empty() {
                let all_exec = plan.all_items();
                let step = make_base_step(&all_exec, true);
                self.invoke_moe_step(
                    model,
                    9,
                    &step,
                    aux_buf,
                    h,
                    &plan.miss_ptrs,
                    &plan.miss_vas,
                    &plan.miss_sync_lens,
                    &plan.miss_slot_strides,
                    &mut next_route,
                    &mut stats,
                )?;
            } else if plan.hits.len() < 4 || plan.miss_jobs.len() < 2 {
                run_miss_jobs_dio(
                    &plan.miss_jobs,
                    en,
                    slot_stride,
                    self.expert_cache.direct_pool(),
                )?;
                let all_exec = plan.all_items();
                let step = make_base_step(&all_exec, true);
                self.invoke_moe_step(
                    model,
                    9,
                    &step,
                    aux_buf,
                    h,
                    &plan.miss_ptrs,
                    &plan.miss_vas,
                    &plan.miss_sync_lens,
                    &plan.miss_slot_strides,
                    &mut next_route,
                    &mut stats,
                )?;
            } else {
                let hit_items = plan.hit_items();
                let hit_step = make_base_step(&hit_items, false);
                let dio_pool = self.expert_cache.direct_pool();
                if let Some(link) = self.step_link.as_mut() {
                    let aux_arr: &[f32; 128] = aux_buf[..128]
                        .try_into()
                        .map_err(|_| "aux_buf shorter than 128 floats")?;
                    link.post(14, hit_step.as_bytes(), aux_arr, &[], 0)?;
                    std::thread::scope(|s| {
                        run_miss_jobs_in_scope_dio(s, &plan.miss_jobs, en, slot_stride, dio_pool)
                    })?;
                    let mut hit_stats = [0u64; 4];
                    link.wait(&mut hit_stats, None, &mut [])?;
                } else {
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
                            model.rpc.invoke(model.dsp_handle, 14, 1, 1, &mut hit_args)
                        });
                        let io_res = run_miss_jobs_in_scope_dio(
                            s,
                            &plan.miss_jobs,
                            en,
                            slot_stride,
                            dio_pool,
                        );
                        let rpc_r = rpc_handle
                            .join()
                            .map_err(|_| "Method 14 worker thread panicked".to_string())?;
                        io_res?;
                        rpc_r
                    });
                    rpc_res?;
                }

                let miss_items = plan.miss_items();
                let miss_step = make_base_step(&miss_items, true);
                self.invoke_moe_step(
                    model,
                    15,
                    &miss_step,
                    aux_buf,
                    h,
                    &plan.miss_ptrs,
                    &plan.miss_vas,
                    &plan.miss_sync_lens,
                    &plan.miss_slot_strides,
                    &mut next_route,
                    &mut stats,
                )?;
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
        Ok(())
    }

    pub(super) fn invoke_prefill_moe_chunk(
        model: &Qwen35HexagonModel,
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

    pub(super) fn run_batch(
        &mut self,
        model: &Qwen35HexagonModel,
        moe_data: &Qwen35MoeModelData,
        pos0: usize,
        batch: usize,
        state_dsp_va: u64,
        snap_dsp_va: u64,
        snap_step_stride: usize,
        aux_batch: &[f32],
        h_buf: &mut [f32],
        need_final_h: bool,
    ) -> Result<(), String> {
        self.pause_step_link()?;
        let cfg = &model.cfg;
        let moe = &moe_data.moe_cfg;
        let hs = cfg.hidden_size;
        let top_k = moe.top_k;
        let first_moe = moe.first_moe_layer;
        let n_moe = cfg.num_hidden_layers - first_moe;

        let mut routes = vec![Qwen4RouteOut::default(); batch];
        let mut trunk_stats = [0u64; 4];
        let mut trunk_already_run = false;
        let mut have_la_mixed = false;

        for rel in 0..n_moe {
            let l = first_moe + rel;
            if !trunk_already_run {
                let mut ldesc = moe_data.layer_descs[rel];
                ldesc.pos = pos0 as u32;
                ldesc.state_dsp_va = state_dsp_va as u32;

                let want_la = self.lookahead_enabled && (rel + 1 < n_moe);
                if want_la && self.lookahead_mixed_b.len() < batch * hs {
                    self.lookahead_mixed_b.resize(batch * hs, 0.0f32);
                }
                let (snap_conv_off, snap_s_off) = model.layer_snap_offs[l];
                let trunk_flags = 1u32 | if want_la { 2u32 } else { 0u32 };
                let trunk_desc = Qwen4PrefillDesc {
                    op_code: 0,
                    batch: batch as u32,
                    flags: trunk_flags,
                    hs: hs as u32,
                    hc: 1,
                    inter: moe.expert_intermediate as u32,
                    gate_bytes: 0,
                    up_bytes: 0,
                    n_groups: 0,
                    snap_dsp_va: snap_dsp_va as u32,
                    snap_step_stride: snap_step_stride as u32,
                    snap_conv_off,
                    snap_s_off,
                    exps_had_log2: 0,
                    top_k: top_k as u32,
                    layer: ldesc,
                };
                if want_la {
                    let mut args = [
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
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: h_buf.as_ptr() as *mut c_void,
                                n_len: batch * hs * 4,
                            },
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
                    model.rpc.invoke(model.dsp_handle, 16, 3, 3, &mut args)?;
                } else {
                    let mut args = [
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
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: h_buf.as_ptr() as *mut c_void,
                                n_len: batch * hs * 4,
                            },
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
                    model.rpc.invoke(model.dsp_handle, 16, 3, 2, &mut args)?;
                }
                have_la_mixed = want_la;
            }

            let en = &moe_data.expert_names[rel];
            let slot_stride = self.expert_cache.slot_stride();
            let plan = self.expert_cache.plan_grouped_batch(
                &model.weights,
                l,
                en,
                &routes[..batch],
                top_k,
            )?;

            if self.lookahead_enabled && have_la_mixed && rel + 1 < n_moe {
                let max_cand = MAX_BATCH_LOOKAHEAD_EXPERTS
                    .min(batch * top_k)
                    .min(moe.num_experts);
                moe_data.lookahead_routers[rel + 1].predict_batch(
                    &self.lookahead_mixed_b[..batch * hs],
                    batch,
                    top_k,
                    max_cand,
                    &mut self.lookahead_eids,
                    &mut self.lookahead_scratch,
                );
                let _ = self.expert_cache.hint_next_layer_experts(
                    &model.weights,
                    l + 1,
                    &moe_data.expert_names[rel + 1],
                    &self.lookahead_eids,
                );
            }

            let can_fuse_next = rel + 1 < n_moe;
            let want_next_la = can_fuse_next && self.lookahead_enabled && (rel + 2 < n_moe);
            if want_next_la && self.lookahead_mixed_b.len() < batch * hs {
                self.lookahead_mixed_b.resize(batch * hs, 0.0f32);
            }

            let make_moe_desc = |n_groups: usize, extra_flags: u32, fuse_next: bool| {
                let mut desc = build_qwen35_prefill_moe_desc(
                    en,
                    batch,
                    hs,
                    moe.expert_intermediate,
                    top_k,
                    n_groups,
                    extra_flags,
                );
                if fuse_next {
                    desc.flags |= 16u32 | if want_next_la { 32u32 } else { 0u32 };
                    let mut nldesc = moe_data.layer_descs[rel + 1];
                    nldesc.pos = pos0 as u32;
                    nldesc.state_dsp_va = state_dsp_va as u32;
                    let (ns_conv, ns_s) = model.layer_snap_offs[l + 1];
                    desc.snap_dsp_va = snap_dsp_va as u32;
                    desc.snap_step_stride = snap_step_stride as u32;
                    desc.snap_conv_off = ns_conv;
                    desc.snap_s_off = ns_s;
                    desc.layer = nldesc;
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
            let dio_pool = self.expert_cache.direct_pool();

            if miss_ranges.is_empty() {
                let flags = 1u32 | 2u32 | if !can_fuse_next && need_final_h { 4u32 } else { 0u32 };
                let desc = make_moe_desc(plan.hit_groups.len(), flags, can_fuse_next);
                let h_out_opt = (!can_fuse_next && need_final_h).then_some(&mut h_buf[..batch * hs]);
                let next_ro_opt = can_fuse_next.then_some(&mut routes[..batch]);
                let next_la_opt =
                    want_next_la.then_some(&mut self.lookahead_mixed_b[..batch * hs]);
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
                        let io_res = run_miss_jobs_opt_in_scope_dio(
                            s,
                            &plan.miss_jobs[first_miss_range],
                            en,
                            slot_stride,
                            dio_pool,
                        );
                        let rpc_r = rpc_handle
                            .join()
                            .map_err(|_| "Method 16 hit thread panicked".to_string())?;
                        io_res?;
                        rpc_r
                    });
                    rpc_res?;
                    true
                } else {
                    run_miss_jobs_opt_dio(
                        &plan.miss_jobs[first_miss_range],
                        en,
                        slot_stride,
                        dio_pool,
                    )?;
                    false
                };

                for ci in 0..miss_ranges.len() {
                    let r_cur = miss_ranges[ci].clone();
                    let is_last = ci + 1 == miss_ranges.len();
                    let fuse_this = is_last && can_fuse_next;
                    let flags = (if ci == 0 && !did_prequant { 1u32 } else { 0u32 })
                        | if is_last {
                            2u32 | if !fuse_this && need_final_h { 4u32 } else { 0u32 }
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
                            let io_res = run_miss_jobs_opt_in_scope_dio(
                                s,
                                &plan.miss_jobs[r_next],
                                en,
                                slot_stride,
                                dio_pool,
                            );
                            let rpc_r = rpc_handle
                                .join()
                                .map_err(|_| "Method 16 miss thread panicked".to_string())?;
                            io_res?;
                            rpc_r
                        });
                        rpc_res?;
                    } else {
                        let h_out_opt =
                            (!fuse_this && need_final_h).then_some(&mut h_buf[..batch * hs]);
                        let next_ro_opt = fuse_this.then_some(&mut routes[..batch]);
                        let next_la_opt = (fuse_this && want_next_la)
                            .then_some(&mut self.lookahead_mixed_b[..batch * hs]);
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
        Ok(())
    }
}

