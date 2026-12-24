//! `run_batch_chunk`: one batch of tokens through every layer.

use super::*;

impl Qwen4MoeVulkanSession {
    pub(super) fn run_batch_chunk(
        &mut self,
        ws: &BatchWorkspace,
        tokens: &[u32],
        logits_mode: LogitsMode,
        snapshot_deltanet: bool,
        mut logits_out: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), String> {
        let b = tokens.len();
        debug_assert!(b >= 2 && b <= ws.bmax);
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }

        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let vk = &model.vk;
        let hs = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_hs = cfg.hc_hidden_size();
        let top_k = cfg.num_experts_per_tok;
        let n_exp = cfg.num_experts;
        let b_u = b as u32;
        let n_assigns = b * top_k;

        // 1. Embeddings for all b tokens -> ws.io_buf[io_h_streams_f32 ..]
        for (t, &tok) in tokens.iter().enumerate() {
            model
                .weights
                .lookup_row_f32("token_embd.weight", tok as usize, &mut self.emb_tmp)?;
            for s in 0..hc {
                self.h_streams_host[s * hs..(s + 1) * hs].copy_from_slice(&self.emb_tmp);
            }
            unsafe {
                let dst = (ws.io_buf.mapped as *mut f32)
                    .add(ws.io_h_streams_f32 as usize + t * hc_hs);
                ptr::copy_nonoverlapping(self.h_streams_host.as_ptr(), dst, hc_hs);
            }
        }

        let overlap_enabled = std::env::var("AEGON_VK_MOE_OVERLAP")
            .map(|v| v != "0")
            .unwrap_or(true);

        let mut buckets: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); n_exp];
        let mut unique_eids: Vec<usize> = Vec::with_capacity(n_exp);
        let mut sh_scales = vec![0.0f32; b];
        let mut assign_tok = vec![0u32; n_assigns];
        let mut tok_assign_idx = vec![0u32; n_assigns];
        let mut tok_assign_w = vec![0.0f32; n_assigns];
        let mut miss_jobs_cur: Vec<MissJob> = Vec::with_capacity(self.expert_cache.miss_chunk_cap);
        let mut miss_jobs_next: Vec<MissJob> = Vec::with_capacity(self.expert_cache.miss_chunk_cap);
        let mut stg_copies_cur: Vec<StagingCopy> =
            Vec::with_capacity(self.expert_cache.miss_chunk_cap);
        let mut stg_copies_next: Vec<StagingCopy> =
            Vec::with_capacity(self.expert_cache.miss_chunk_cap);
        let mut trunk_already_run = false;

        if snapshot_deltanet {
            self.verify_ple_snaps.clear();
            self.verify_ple_snaps_valid = false;
        }

        for l in 0..cfg.num_hidden_layers {
            if !trunk_already_run {
                if let Some(ple_w) = &model.ple_weights[l] {
                    let t_ple = std::time::Instant::now();
                    for (t, &tok) in tokens.iter().enumerate() {
                        unsafe {
                            let src = (ws.io_buf.mapped as *const f32)
                                .add(ws.io_h_streams_f32 as usize + t * hc_hs);
                            ptr::copy_nonoverlapping(src, self.h_streams_host.as_mut_ptr(), hc_hs);
                        }
                        self.run_ple_layer(tok, ple_w)?;
                        if snapshot_deltanet && t + 1 < b {
                            if let Some(st) = &self.ple_state {
                                self.verify_ple_snaps.push(st.clone());
                            }
                        }
                        unsafe {
                            let dst = (ws.io_buf.mapped as *mut f32)
                                .add(ws.io_h_streams_f32 as usize + t * hc_hs);
                            ptr::copy_nonoverlapping(self.h_streams_host.as_ptr(), dst, hc_hs);
                        }
                    }
                    if snapshot_deltanet && self.ple_state.is_some() {
                        self.verify_ple_snaps_valid = true;
                    }
                    if self.profile {
                        self.prof_ple_us += t_ple.elapsed().as_micros() as u64;
                    }
                }
                let t_gpu = std::time::Instant::now();
                let do_vk_prof = vk.is_profiling();
                let snap_slice = if snapshot_deltanet && !self.verify_snap_bufs.is_empty() {
                    Some(self.verify_snap_bufs.as_slice())
                } else {
                    None
                };
                vk.begin_batch()?;
                if do_vk_prof { vk.prof_begin(); }
                vk.cmd_copy(
                    &ws.io_buf,
                    ws.io_h_streams_f32 as usize * 4,
                    &ws.act_buf,
                    ws.off_h_streams as usize * 4,
                    b * hc_hs * 4,
                );
                vk.barrier_transfer();
                self.record_layer_trunk_batch(ws, l, pos0, b_u, snap_slice)?;
                if do_vk_prof { vk.prof_mark("pre_trunk_solo"); }
                vk.submit_and_wait()?;
                if do_vk_prof {
                    if let Some((_, phases)) = vk.prof_collect_ms() {
                        for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                    }
                }
                if self.profile {
                    self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64;
                }
            }

            // Read back router logits [B, num_experts] + shared expert gate scalars [B]
            for bk in &mut buckets {
                bk.clear();
            }
            unique_eids.clear();
            let mut selected = [(0usize, 0.0f32); 16];
            let mut probs = vec![0.0f32; n_exp];
            for t in 0..b {
                let r_slice = unsafe {
                    std::slice::from_raw_parts(
                        (ws.io_buf.mapped as *const f32)
                            .add(ws.io_router_f32 as usize + t * n_exp),
                        n_exp,
                    )
                };
                let sh_dot = unsafe {
                    *(ws.io_buf.mapped as *const f32).add(ws.io_shdot_f32 as usize + t)
                };
                sh_scales[t] = sigmoid(sh_dot);

                let max_r = r_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_r = 0.0f32;
                for (i, &v) in r_slice.iter().enumerate() {
                    let e = (v - max_r).exp();
                    probs[i] = e;
                    sum_r += e;
                }
                let inv_r = 1.0 / sum_r;
                for k in 0..top_k {
                    selected[k] = (0, f32::NEG_INFINITY);
                }
                for (eid, &p_raw) in probs.iter().enumerate() {
                    let p = p_raw * inv_r;
                    if p > selected[top_k - 1].1 {
                        let mut ins = top_k - 1;
                        while ins > 0 && p > selected[ins - 1].1 {
                            selected[ins] = selected[ins - 1];
                            ins -= 1;
                        }
                        selected[ins] = (eid, p);
                    }
                }
                if logits_mode == LogitsMode::LastOnly && t + 1 == b {
                    let slot_vec = &mut self.prefill_last_preds[l];
                    slot_vec.clear();
                    for &(eid, raw_p) in &selected[..top_k] {
                        slot_vec.push((eid as u32, raw_p));
                    }
                }
                let top_sum: f32 = selected[..top_k].iter().map(|&(_, w)| w).sum();
                let inv_t = if top_sum > 0.0 { 1.0 / top_sum } else { 1.0 };
                for k in 0..top_k {
                    let (eid, w_raw) = selected[k];
                    buckets[eid].push((t as u32, k as u32, w_raw * inv_t));
                }
                if let Some(cal) = &mut self.cal_dump {
                    let x_slice = unsafe {
                        std::slice::from_raw_parts(
                            (ws.io_buf.mapped as *const f32)
                                .add(ws.io_hidden_f32 as usize + t * hs),
                            hs,
                        )
                    };
                    cal.record_token(l, x_slice, &selected[..top_k], inv_t)?;
                }
            }
            for eid in 0..n_exp {
                if !buckets[eid].is_empty() {
                    unique_eids.push(eid);
                }
            }

            if self.lookahead && l + 1 < cfg.num_hidden_layers {
                let rep_off = if self.cal_dump.is_some() {
                    let rep_tok = if b <= 4 { 0 } else { b - 1 };
                    rep_tok * hs
                } else {
                    0
                };
                unsafe {
                    let src = (ws.io_buf.mapped as *const f32)
                        .add(ws.io_hidden_f32 as usize + rep_off);
                    ptr::copy_nonoverlapping(src, self.pred_hidden.as_mut_ptr(), hs);
                }
            }

            self.total_routed_assignments += n_assigns as u64;
            self.total_unique_expert_reads += unique_eids.len() as u64;

            // Start-of-layer LES prefetch hygiene before grouped waves for layer `l`.
            {
                let picked_u32: Vec<u32> = unique_eids.iter().map(|&e| e as u32).collect();
                self.expert_cache.prepare_layer_prefetches(l, &picked_u32);
            }

            let en = &model.expert_names[l];
            if vk.is_profiling() && en.is_aegon() {
                for &eid in &unique_eids {
                    let m = buckets[eid].len() as u64;
                    let idx = en.dtype_of(eid).fmt_id() as usize;
                    self.vk_prof_pre_groups[idx] += 1;
                    self.vk_prof_pre_assigns[idx] += m;
                    if m >= 2 {
                        self.vk_prof_pre_m2_groups[idx] += 1;
                        self.vk_prof_pre_m2_assigns[idx] += m;
                    }
                }
            }
            let waves = self.expert_cache.partition_waves(l, &unique_eids);
            let miss_chunk_cap = self.expert_cache.miss_chunk_cap;
            let n_waves = waves.len();
            let mut global_a_cursor = 0u32;
            let mut wave_assignments: Vec<ExpertAssignment> = Vec::with_capacity(n_assigns);
            let mut pf_stg_copies: Vec<StagingCopy> = Vec::with_capacity(top_k);
            let mut pending_slot_infos: Vec<PendingSlotInfo> = Vec::with_capacity(top_k);
            let mut grouped_plan = std::mem::take(&mut self.grouped_plan);

            let wave_res = (|| -> Result<(), String> {
                for (wave_idx, wave_eids) in waves.iter().enumerate() {
                    let is_first_wave = wave_idx == 0;
                    let is_last_wave = wave_idx + 1 == n_waves;

                    wave_assignments.clear();
                    for &eid in wave_eids {
                        for &(tok, _, w) in &buckets[eid] {
                            wave_assignments.push(ExpertAssignment {
                                token: tok,
                                expert: eid as u32,
                                weight: w,
                            });
                        }
                    }

                    // Resolve this wave via aegon_core::moe_cache::ExpertCache::plan_grouped
                    self.expert_cache.plan_grouped_wave(
                        l,
                        &wave_assignments,
                        &mut grouped_plan,
                    )?;

                    // Partition groups into: hits (including instant-ready UMA prefetches),
                    // pending (still in-flight or needing dGPU staging copy), and misses.
                    let is_uma = vk.is_uma;
                    let mut hit_groups: Vec<VkExpertGroup> =
                        Vec::with_capacity(grouped_plan.hit_groups.len() + grouped_plan.pending_groups.len());
                    let mut post_hit_groups: Vec<VkExpertGroup> =
                        Vec::with_capacity(grouped_plan.pending_groups.len() + grouped_plan.miss_groups.len());
                    pending_slot_infos.clear();
                    pf_stg_copies.clear();

                    for &gi in &grouped_plan.hit_groups {
                        let grp = &grouped_plan.groups[gi];
                        let eid = grp.expert as usize;
                        let (slab_idx, byte_off) = self.expert_cache.slot_locs[grp.slot];
                        let a_start = global_a_cursor;
                        for &(tok, k_slot, w) in &buckets[eid] {
                            let a = global_a_cursor as usize;
                            assign_tok[a] = tok;
                            let tk = (tok as usize) * top_k + (k_slot as usize);
                            tok_assign_idx[tk] = a as u32;
                            tok_assign_w[tk] = w;
                            global_a_cursor += 1;
                        }
                        hit_groups.push(VkExpertGroup {
                            a_start,
                            m: global_a_cursor - a_start,
                            slab_idx,
                            byte_off,
                            dtype: if en.is_aegon() {
                                en.dtype_of(eid)
                            } else {
                                ExpertDType::Q2G32
                            },
                        });
                    }

                    // Pending prefetches: promote already-ready UMA prefetches straight to hits;
                    // others wait in parallel with Submit A and run right after!
                    let mut remaining_pending_gis: Vec<usize> =
                        Vec::with_capacity(grouped_plan.pending_groups.len());
                    for &gi in &grouped_plan.pending_groups {
                        let grp = &grouped_plan.groups[gi];
                        debug_assert_eq!(grp.status, GroupStatus::PrefetchPending);
                        let instant_uma_ready = is_uma
                            && self
                                .expert_cache
                                .prefetch_pool
                                .as_ref()
                                .map(|p| p.try_ready(grp.slot) == PrefetchStatus::Ready)
                                .unwrap_or(false);
                        if instant_uma_ready {
                            if let Some(pos) = self
                                .expert_cache
                                .active_pf_slots
                                .iter()
                                .position(|&(s, _, _)| s == grp.slot)
                            {
                                self.expert_cache.active_pf_slots.swap_remove(pos);
                            }
                            self.expert_cache.cache.prefetch_complete(grp.slot);
                            let eid = grp.expert as usize;
                            let (slab_idx, byte_off) = self.expert_cache.slot_locs[grp.slot];
                            let a_start = global_a_cursor;
                            for &(tok, k_slot, w) in &buckets[eid] {
                                let a = global_a_cursor as usize;
                                assign_tok[a] = tok;
                                let tk = (tok as usize) * top_k + (k_slot as usize);
                                tok_assign_idx[tk] = a as u32;
                                tok_assign_w[tk] = w;
                                global_a_cursor += 1;
                            }
                            hit_groups.push(VkExpertGroup {
                                a_start,
                                m: global_a_cursor - a_start,
                                slab_idx,
                                byte_off,
                                dtype: if en.is_aegon() {
                                    en.dtype_of(eid)
                                } else {
                                    ExpertDType::Q2G32
                                },
                            });
                        } else {
                            remaining_pending_gis.push(gi);
                        }
                    }

                    for &gi in &remaining_pending_gis {
                        let grp = &grouped_plan.groups[gi];
                        let eid = grp.expert as usize;
                        let (slab_idx, byte_off) = self.expert_cache.slot_locs[grp.slot];
                        let a_start = global_a_cursor;
                        for &(tok, k_slot, w) in &buckets[eid] {
                            let a = global_a_cursor as usize;
                            assign_tok[a] = tok;
                            let tk = (tok as usize) * top_k + (k_slot as usize);
                            tok_assign_idx[tk] = a as u32;
                            tok_assign_w[tk] = w;
                            global_a_cursor += 1;
                        }
                        pending_slot_infos.push(PendingSlotInfo {
                            slot: grp.slot,
                            eid,
                            slab_idx,
                            byte_off,
                        });
                        post_hit_groups.push(VkExpertGroup {
                            a_start,
                            m: global_a_cursor - a_start,
                            slab_idx,
                            byte_off,
                            dtype: if en.is_aegon() {
                                en.dtype_of(eid)
                            } else {
                                ExpertDType::Q2G32
                            },
                        });
                    }
                    let n_pending = post_hit_groups.len();

                    for &gi in &grouped_plan.miss_groups {
                        let grp = &grouped_plan.groups[gi];
                        let eid = grp.expert as usize;
                        let (slab_idx, byte_off) = self.expert_cache.slot_locs[grp.slot];
                        let a_start = global_a_cursor;
                        for &(tok, k_slot, w) in &buckets[eid] {
                            let a = global_a_cursor as usize;
                            assign_tok[a] = tok;
                            let tk = (tok as usize) * top_k + (k_slot as usize);
                            tok_assign_idx[tk] = a as u32;
                            tok_assign_w[tk] = w;
                            global_a_cursor += 1;
                        }
                        post_hit_groups.push(VkExpertGroup {
                            a_start,
                            m: global_a_cursor - a_start,
                            slab_idx,
                            byte_off,
                            dtype: if en.is_aegon() {
                                en.dtype_of(eid)
                            } else {
                                ExpertDType::Q2G32
                            },
                        });
                    }

                    // Upload metadata (sh_scales, assign_tok, tok_assign_idx, tok_assign_w) to ws.io_buf
                    unsafe {
                        let base = (ws.io_buf.mapped as *mut u32).add(ws.io_meta_u32 as usize);
                        for t in 0..b {
                            *base.add(ws.meta_sh_u32 as usize + t) = sh_scales[t].to_bits();
                        }
                        ptr::copy_nonoverlapping(
                            assign_tok.as_ptr(),
                            base.add(ws.meta_assign_tok_u32 as usize),
                            n_assigns,
                        );
                        ptr::copy_nonoverlapping(
                            tok_assign_idx.as_ptr(),
                            base.add(ws.meta_tok_idx_u32 as usize),
                            n_assigns,
                        );
                        for i in 0..n_assigns {
                            *base.add(ws.meta_tok_w_u32 as usize + i) = tok_assign_w[i].to_bits();
                        }
                    }

                    let mut miss_ranges: Vec<std::ops::Range<usize>> = Vec::new();
                    let mut ms = 0usize;
                    while ms < grouped_plan.miss_groups.len() {
                        let me = (ms + miss_chunk_cap).min(grouped_plan.miss_groups.len());
                        miss_ranges.push(ms..me);
                        ms = me;
                    }

                    if miss_ranges.is_empty() && n_pending == 0 {
                        // 100% cache hit wave: ONE GPU submission!
                        let t_gpu = std::time::Instant::now();
                        let do_vk_prof = vk.is_profiling();
                        vk.begin_batch()?;
                        if do_vk_prof { vk.prof_begin(); }
                        vk.cmd_copy(
                            &ws.io_buf,
                            ws.io_meta_u32 as usize * 4,
                            &ws.meta_buf,
                            0,
                            ws.meta_total_bytes,
                        );
                        vk.barrier_transfer();
                        if do_vk_prof { vk.prof_mark("pre_upload"); }
                        self.record_moe_groups_wave(
                            ws,
                            l,
                            b_u,
                            is_first_wave,
                            true,
                            global_a_cursor,
                            &hit_groups,
                            &assign_tok,
                        )?;
                        if do_vk_prof {
                            vk.prof_mark(if l < 22 { "pre_w2_lo" } else { "pre_w2_hi" });
                        }
                        if is_last_wave {
                            vk.barrier();
                            let snap_slice = if snapshot_deltanet && !self.verify_snap_bufs.is_empty() {
                                Some(self.verify_snap_bufs.as_slice())
                            } else {
                                None
                            };
                            trunk_already_run = self.record_moe_epilogue_and_next(
                                ws,
                                l,
                                pos0,
                                b_u,
                                logits_mode,
                                snap_slice,
                            )?;
                            if do_vk_prof { vk.prof_mark("pre_epilogue"); }
                        }
                        vk.submit_async()?;
                        if is_last_wave {
                            self.expert_cache.retire_stale_prefetches(l);
                            self.submit_next_layer_lookahead(&model, l);
                        }
                        vk.wait_fence()?;
                        if do_vk_prof {
                            if let Some((_, phases)) = vk.prof_collect_ms() {
                                for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                            }
                        }
                        self.expert_cache.release_pf_staging();
                        if self.profile {
                            self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64;
                        }
                    } else if overlap_enabled {
                        // Double-buffered GPU + UFS pipeline!
                        // Submit A (async): copy meta + quant/gather + Shared Expert (if wave 0) + ALL HIT experts
                        // WHILE CPU completes any PrefetchPending slots AND reads miss_chunk[0] into bank 0!
                        let t_gpu = std::time::Instant::now();
                        let do_vk_prof = vk.is_profiling();
                        miss_jobs_cur.clear();
                        stg_copies_cur.clear();
                        if !miss_ranges.is_empty() {
                            self.expert_cache.prepare_grouped_miss_chunk(
                                &model.weights,
                                l,
                                en,
                                &grouped_plan,
                                &grouped_plan.miss_groups[miss_ranges[0].clone()],
                                0,
                                &mut miss_jobs_cur,
                                &mut stg_copies_cur,
                            )?;
                        }

                        vk.begin_batch()?;
                        if do_vk_prof { vk.prof_begin(); }
                        vk.cmd_copy(
                            &ws.io_buf,
                            ws.io_meta_u32 as usize * 4,
                            &ws.meta_buf,
                            0,
                            ws.meta_total_bytes,
                        );
                        vk.barrier_transfer();
                        if do_vk_prof { vk.prof_mark("pre_upload"); }
                        self.record_moe_groups_wave(
                            ws,
                            l,
                            b_u,
                            is_first_wave,
                            true,
                            global_a_cursor,
                            &hit_groups,
                            &assign_tok,
                        )?;
                        if do_vk_prof {
                            vk.prof_mark(if l < 22 { "pre_w2_lo" } else { "pre_w2_hi" });
                        }
                        vk.submit_async()?;

                        let t_miss = std::time::Instant::now();
                        if !miss_jobs_cur.is_empty() {
                            self.expert_cache
                                .execute_miss_jobs(&self.pool, &miss_jobs_cur)?;
                        }
                        for info in pending_slot_infos.drain(..) {
                            self.expert_cache.finish_pending_slot(
                                &model.weights,
                                l,
                                en,
                                info,
                                &mut pf_stg_copies,
                            )?;
                        }
                        if self.profile {
                            self.prof_miss_us += t_miss.elapsed().as_micros() as u64;
                        }
                        vk.wait_fence()?;
                        if do_vk_prof {
                            if let Some((_, phases)) = vk.prof_collect_ms() {
                                for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                            }
                        }

                        let n_post_chunks = miss_ranges.len().max(1);
                        for ci in 0..n_post_chunks {
                            let is_last_chunk = ci + 1 == n_post_chunks;
                            let is_final_sub = is_last_wave && is_last_chunk;
                            let post_slice = if ci == 0 {
                                let m_end = miss_ranges.first().map(|r| r.end).unwrap_or(0);
                                &post_hit_groups[0..n_pending + m_end]
                            } else {
                                let r = &miss_ranges[ci];
                                &post_hit_groups[n_pending + r.start..n_pending + r.end]
                            };

                            if !is_last_chunk {
                                let next_bank = (ci + 1) & 1;
                                self.expert_cache.prepare_grouped_miss_chunk(
                                    &model.weights,
                                    l,
                                    en,
                                    &grouped_plan,
                                    &grouped_plan.miss_groups[miss_ranges[ci + 1].clone()],
                                    next_bank,
                                    &mut miss_jobs_next,
                                    &mut stg_copies_next,
                                )?;
                            }

                            vk.begin_batch()?;
                            if do_vk_prof { vk.prof_begin(); }
                            let has_pf = ci == 0 && !pf_stg_copies.is_empty();
                            if !stg_copies_cur.is_empty() || has_pf {
                                self.expert_cache.record_dgpu_demote_copies(
                                    &stg_copies_cur,
                                    if has_pf { &pf_stg_copies } else { &[] },
                                );
                                for c in &stg_copies_cur {
                                    vk.cmd_copy(
                                        &self.expert_cache.staging,
                                        c.src_off,
                                        &self.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                if has_pf {
                                    for c in &pf_stg_copies {
                                        vk.cmd_copy(
                                            &self.expert_cache.prefetch_staging,
                                            c.src_off,
                                            &self.expert_cache.slabs[c.dst_slab],
                                            c.dst_off,
                                            c.len,
                                        );
                                    }
                                }
                                vk.barrier_transfer();
                                if do_vk_prof { vk.prof_mark("pre_upload"); }
                            }
                            self.record_moe_groups_wave(
                                ws,
                                l,
                                b_u,
                                false,
                                false,
                                global_a_cursor,
                                post_slice,
                                &assign_tok,
                            )?;
                            if do_vk_prof {
                                vk.prof_mark(if l < 22 { "pre_w2_lo" } else { "pre_w2_hi" });
                            }
                            if is_final_sub {
                                vk.barrier();
                                let snap_slice = if snapshot_deltanet && !self.verify_snap_bufs.is_empty() {
                                    Some(self.verify_snap_bufs.as_slice())
                                } else {
                                    None
                                };
                                trunk_already_run = self.record_moe_epilogue_and_next(
                                    ws,
                                    l,
                                    pos0,
                                    b_u,
                                    logits_mode,
                                    snap_slice,
                                )?;
                                if do_vk_prof { vk.prof_mark("pre_epilogue"); }
                            }

                            if !is_last_chunk {
                                vk.submit_async()?;
                                let t_miss = std::time::Instant::now();
                                self.expert_cache
                                    .execute_miss_jobs(&self.pool, &miss_jobs_next)?;
                                if self.profile {
                                    self.prof_miss_us += t_miss.elapsed().as_micros() as u64;
                                }
                                vk.wait_fence()?;
                                if do_vk_prof {
                                    if let Some((_, phases)) = vk.prof_collect_ms() {
                                        for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                                    }
                                }
                                self.expert_cache.finish_dgpu_demotes();
                                if ci == 0 {
                                    self.expert_cache.release_pf_staging();
                                }
                                std::mem::swap(&mut miss_jobs_cur, &mut miss_jobs_next);
                                std::mem::swap(&mut stg_copies_cur, &mut stg_copies_next);
                            } else {
                                vk.submit_async()?;
                                if is_last_wave {
                                    self.expert_cache.retire_stale_prefetches(l);
                                    self.submit_next_layer_lookahead(&model, l);
                                }
                                vk.wait_fence()?;
                                if do_vk_prof {
                                    if let Some((_, phases)) = vk.prof_collect_ms() {
                                        for (k, v) in phases { *self.vk_prof_totals.entry(k).or_insert(0.0) += v; }
                                    }
                                }
                                self.expert_cache.finish_dgpu_demotes();
                                self.expert_cache.release_pf_staging();
                            }
                        }
                        if self.profile {
                            self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64;
                        }
                    } else {
                        // Overlap disabled: synchronous chunk-by-chunk execution
                        let t_gpu = std::time::Instant::now();
                        vk.begin_batch()?;
                        vk.cmd_copy(
                            &ws.io_buf,
                            ws.io_meta_u32 as usize * 4,
                            &ws.meta_buf,
                            0,
                            ws.meta_total_bytes,
                        );
                        vk.barrier_transfer();
                        self.record_moe_groups_wave(
                            ws,
                            l,
                            b_u,
                            is_first_wave,
                            true,
                            global_a_cursor,
                            &hit_groups,
                            &assign_tok,
                        )?;
                        vk.submit_and_wait()?;

                        for info in pending_slot_infos.drain(..) {
                            self.expert_cache.finish_pending_slot(
                                &model.weights,
                                l,
                                en,
                                info,
                                &mut pf_stg_copies,
                            )?;
                        }
                        let n_post_chunks = miss_ranges.len().max(1);
                        for ci in 0..n_post_chunks {
                            let is_final_sub = is_last_wave && (ci + 1 == n_post_chunks);
                            let post_slice = if ci == 0 {
                                let m_end = miss_ranges.first().map(|r| r.end).unwrap_or(0);
                                &post_hit_groups[0..n_pending + m_end]
                            } else {
                                let r = &miss_ranges[ci];
                                &post_hit_groups[n_pending + r.start..n_pending + r.end]
                            };
                            miss_jobs_cur.clear();
                            stg_copies_cur.clear();
                            if ci < miss_ranges.len() {
                                self.expert_cache.prepare_grouped_miss_chunk(
                                    &model.weights,
                                    l,
                                    en,
                                    &grouped_plan,
                                    &grouped_plan.miss_groups[miss_ranges[ci].clone()],
                                    0,
                                    &mut miss_jobs_cur,
                                    &mut stg_copies_cur,
                                )?;
                                let t_miss = std::time::Instant::now();
                                self.expert_cache
                                    .execute_miss_jobs(&self.pool, &miss_jobs_cur)?;
                                if self.profile {
                                    self.prof_miss_us += t_miss.elapsed().as_micros() as u64;
                                }
                            }
                            vk.begin_batch()?;
                            let has_pf = ci == 0 && !pf_stg_copies.is_empty();
                            if !stg_copies_cur.is_empty() || has_pf {
                                self.expert_cache.record_dgpu_demote_copies(
                                    &stg_copies_cur,
                                    if has_pf { &pf_stg_copies } else { &[] },
                                );
                                for c in &stg_copies_cur {
                                    vk.cmd_copy(
                                        &self.expert_cache.staging,
                                        c.src_off,
                                        &self.expert_cache.slabs[c.dst_slab],
                                        c.dst_off,
                                        c.len,
                                    );
                                }
                                if has_pf {
                                    for c in &pf_stg_copies {
                                        vk.cmd_copy(
                                            &self.expert_cache.prefetch_staging,
                                            c.src_off,
                                            &self.expert_cache.slabs[c.dst_slab],
                                            c.dst_off,
                                            c.len,
                                        );
                                    }
                                }
                                vk.barrier_transfer();
                            }
                            self.record_moe_groups_wave(
                                ws,
                                l,
                                b_u,
                                false,
                                false,
                                global_a_cursor,
                                post_slice,
                                &assign_tok,
                            )?;
                            if is_final_sub {
                                vk.barrier();
                                let snap_slice = if snapshot_deltanet && !self.verify_snap_bufs.is_empty() {
                                    Some(self.verify_snap_bufs.as_slice())
                                } else {
                                    None
                                };
                                trunk_already_run = self.record_moe_epilogue_and_next(
                                    ws,
                                    l,
                                    pos0,
                                    b_u,
                                    logits_mode,
                                    snap_slice,
                                )?;
                            }
                            vk.submit_async()?;
                            if is_final_sub {
                                self.expert_cache.retire_stale_prefetches(l);
                                self.submit_next_layer_lookahead(&model, l);
                            }
                            vk.wait_fence()?;
                            self.expert_cache.finish_dgpu_demotes();
                            if ci == 0 || is_final_sub {
                                self.expert_cache.release_pf_staging();
                            }
                        }
                        if self.profile {
                            self.prof_gpu_us += t_gpu.elapsed().as_micros() as u64;
                        }
                    }
                }
                Ok(())
            })();
            self.grouped_plan = grouped_plan;
            self.expert_cache.retire_layer_predictions(l);
            wave_res?;
        }

        self.pos += b;
        if vk.is_profiling() {
            self.vk_prof_pre_toks += b as u64;
        }
        if self.profile {
            self.prof_tokens += b as u64;
        }
        match logits_mode {
            LogitsMode::None => {
                self.logits_valid = false;
            }
            LogitsMode::LastOnly => {
                unsafe {
                    let src = (self.io_buf.mapped as *const f32).add(self.io_logits_f32 as usize);
                    ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), cfg.vocab_size);
                }
                self.logits_valid = true;
                if self.logits_hash_enabled {
                    self.logits_hash = logits_hash_fold(self.logits_hash, &self.logits);
                    self.logits_hash_steps += 1;
                }
            }
            LogitsMode::All => {
                self.logits_valid = false;
                if let Some(out) = logits_out.as_deref_mut() {
                    out.resize_with(b, || vec![0.0f32; cfg.vocab_size]);
                    let mut running = self.logits_hash;
                    for t in 0..b {
                        out[t].resize(cfg.vocab_size, 0.0);
                        unsafe {
                            let src = (ws.io_buf.mapped as *const f32)
                                .add(ws.io_logits_f32 as usize + t * cfg.vocab_size);
                            ptr::copy_nonoverlapping(src, out[t].as_mut_ptr(), cfg.vocab_size);
                        }
                        if self.logits_hash_enabled && t < 4 {
                            running = logits_hash_fold(running, &out[t]);
                            self.verify_hashes_after[t] = running;
                        }
                    }
                    if self.logits_hash_enabled {
                        self.verify_hashes_len = b.min(4);
                    }
                }
            }
        }
        Ok(())
    }
}
