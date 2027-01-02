use super::*;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4VerifyStats {
    pub batch: usize,
    pub unique_experts: u64,
    pub routed_assignments: u64,
    pub demand_misses: u64,
    pub demand_miss_bytes: u64,
    pub dio_bytes: u64,
}

#[derive(Default)]
struct PrefillProf {
    enabled: bool,
    replay_on: bool,
    wall_ns: u64,
    replay_overhead_ns: u64,
    embd_rope_ns: u64,
    ple_ngram_ns: u64,
    trunk_rpc_ns: u64,
    plan_cpu_ns: u64,
    pf_wait_ns: u64,
    pf_wait_events: u64,
    predict_ns: u64,
    moe_sync_ns: u64,
    load_sync_ns: u64,
    ov_npu_ns: u64,
    ov_load_wait_ns: u64,
    tail_ns: u64,
    final_logits_ns: u64,
    aux_tap_ns: u64,
    dsp_calls_wall_ns: u64,
    dsp_ticks: [u64; Q4PT_COUNT],
    tokens_batched: u64,
    tokens_total: u64,
    unique_experts: u64,
    demand_misses: u64,
    demand_miss_bytes: u64,
    diff_bits: usize,
    diff_layers: usize,
}

impl PrefillProf {
    fn add_dsp_ticks(&mut self, ticks: [u64; Q4PT_COUNT]) {
        for (dst, src) in self.dsp_ticks.iter_mut().zip(ticks) {
            *dst += src;
        }
    }

    fn print_summary(
        &self,
        label: &str,
        prefill_b: usize,
        requested_b: usize,
        pf_hits: u64,
        pf_wasted: u64,
        slots: usize,
    ) {
        let wall_ms = self.wall_ns as f64 / 1e6;
        let to_ms = |ns: u64| ns as f64 / 1e6;
        let accounted_ns = self.embd_rope_ns
            + self.ple_ngram_ns
            + self.trunk_rpc_ns
            + self.plan_cpu_ns
            + self.pf_wait_ns
            + self.predict_ns
            + self.moe_sync_ns
            + self.load_sync_ns
            + self.ov_npu_ns
            + self.ov_load_wait_ns
            + self.tail_ns
            + self.final_logits_ns
            + self.aux_tap_ns;
        let other_ms = (self.wall_ns as i128 - accounted_ns as i128) as f64 / 1e6;
        let tok_s = if wall_ms > 0.0 {
            self.tokens_total as f64 * 1000.0 / wall_ms
        } else {
            0.0
        };
        let layers = self.dsp_ticks[Q4PT_DSP_LAYERS];
        let layer_div = layers.max(1) as f64;
        let calls = self.dsp_ticks[Q4PT_DSP_CALLS];
        let dsp_total_ms = utimer_ns(self.dsp_ticks[Q4PT_DSP_TOTAL]) as f64 / 1e6;
        let dsp_calls_wall_ms = to_ms(self.dsp_calls_wall_ns);
        let call_ov_ms = dsp_calls_wall_ms - dsp_total_ms;

        let mut trunk_sum_ns = 0u64;
        let mut trunk_parts = Vec::with_capacity(Q4P_PROF_TRUNK_NAMES.len());
        for (i, &name) in Q4P_PROF_TRUNK_NAMES.iter().enumerate() {
            let ns = utimer_ns(self.dsp_ticks[i]);
            trunk_sum_ns += ns;
            trunk_parts.push(format!("{name} {:.2}", ns as f64 / 1e6 / layer_div));
        }
        let mut moe_sum_ns = 0u64;
        let mut moe_parts = Vec::with_capacity(Q4P_PROF_MOE_NAMES.len());
        for (i, &name) in Q4P_PROF_MOE_NAMES.iter().enumerate() {
            let ns = utimer_ns(self.dsp_ticks[Q4PT_MOE_QUANT + i]);
            moe_sum_ns += ns;
            moe_parts.push(format!("{name} {:.2}", ns as f64 / 1e6 / layer_div));
        }
        let dsp_total_ns = utimer_ns(self.dsp_ticks[Q4PT_DSP_TOTAL]);
        let dsp_shell_other_ms =
            (dsp_total_ns as i128 - (trunk_sum_ns + moe_sum_ns) as i128) as f64 / 1e6;

        let extra_diff = if self.diff_layers > 0 {
            format!(" diff_bits={} diff_layers={}", self.diff_bits, self.diff_layers)
        } else {
            String::new()
        };
        let b_str = format_prefill_b(prefill_b, requested_b);
        eprintln!(
            "[prefill-prof {label}] tokens={} batched={} layers={} {b_str} wall={:.1} ms ({:.2} tok/s, {:.2} ms/layer) | embd={:.1} ple={:.1} trunk_rpc={:.1} plan_cpu={:.1} pf_wait={:.1} ({}x) predict={:.1} moe_sync={:.1} load_sync={:.1} ov_npu={:.1} ov_load_wait={:.1} tail={:.1} final_logits={:.1} aux={:.1} other={:.1}{extra_diff}",
            self.tokens_total,
            self.tokens_batched,
            layers,
            wall_ms,
            tok_s,
            wall_ms / layer_div,
            to_ms(self.embd_rope_ns),
            to_ms(self.ple_ngram_ns),
            to_ms(self.trunk_rpc_ns),
            to_ms(self.plan_cpu_ns),
            to_ms(self.pf_wait_ns),
            self.pf_wait_events,
            to_ms(self.predict_ns),
            to_ms(self.moe_sync_ns),
            to_ms(self.load_sync_ns),
            to_ms(self.ov_npu_ns),
            to_ms(self.ov_load_wait_ns),
            to_ms(self.tail_ns),
            to_ms(self.final_logits_ns),
            to_ms(self.aux_tap_ns),
            other_ms,
        );
        eprintln!(
            "[prefill-prof {label} dsp] calls={} dsp_calls_wall={:.1} ms dsp_total={:.1} ms ({:.2}/layer) call_overhead={:.1} ms ({:.2}/layer) trunk={:.1} ms ({:.2}/layer) moe={:.1} ms ({:.2}/layer) dsp_other={:.1} ms | {} | {}",
            calls,
            dsp_calls_wall_ms,
            dsp_total_ms,
            dsp_total_ms / layer_div,
            call_ov_ms,
            call_ov_ms / layer_div,
            trunk_sum_ns as f64 / 1e6,
            trunk_sum_ns as f64 / 1e6 / layer_div,
            moe_sum_ns as f64 / 1e6,
            moe_sum_ns as f64 / 1e6 / layer_div,
            dsp_shell_other_ms,
            trunk_parts.join(" "),
            moe_parts.join(" "),
        );
        if self.unique_experts > 0 || self.demand_misses > 0 {
            let hit_rate = if self.unique_experts > 0 {
                100.0 * (self.unique_experts.saturating_sub(self.demand_misses) as f64)
                    / (self.unique_experts as f64)
            } else {
                0.0
            };
            let mb_per_layer =
                (self.demand_miss_bytes as f64) / (1024.0 * 1024.0) / layer_div;
            let kb_per_tok = if self.tokens_batched > 0 {
                (self.demand_miss_bytes as f64) / 1024.0 / (self.tokens_batched as f64)
            } else {
                0.0
            };
            eprintln!(
                "[prefill-prof {label} experts] unique={:.1}/layer misses={:.1}/layer hit_rate={:.1}% demand_bytes={:.2} MiB/layer ({:.1} KiB/tok) total_bytes={:.1} MiB pf_hit={} pf_waste={} slots={}",
                self.unique_experts as f64 / layer_div,
                self.demand_misses as f64 / layer_div,
                hit_rate,
                mb_per_layer,
                kb_per_tok,
                self.demand_miss_bytes as f64 / (1024.0 * 1024.0),
                pf_hits,
                pf_wasted,
                slots,
            );
        }
    }
}

fn prefill_replay_enabled() -> bool {
    std::env::var("AEGON_MOE_REPLAY").is_ok_and(|v| v == "1")
}

fn fitq_hmx_min_m_env() -> u32 {
    static VAL: OnceLock<u32> = OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("AEGON_FITQ_HMX_MIN_M")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|v| v.min(255))
            .unwrap_or(0)
    })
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
        &mut self,
        model: &Qwen4MoeHexagonModel,
        chunk_toks: &[u32],
        pos0: usize,
        capture_snaps: bool,
        need_final_h: bool,
        h_streams_b: &mut [f32],
        aux_batch: &mut [f32],
        routes: &mut [Qwen4RouteOut],
    ) -> Result<Qwen4VerifyStats, String> {
        let ple_prefetched = if capture_snaps {
            self.prepare_ple_dsp_for_verify(model, chunk_toks)?
        } else {
            None
        };
        if let Some(link) = self.step_link.as_mut() {
            link.pause()?;
        }
        let mut dummy_prof = PrefillProf::default();
        let mut dummy_warm = PrefillProf::default();
        let (stats, _next_ple) = self.run_method16_chunk_prof(
            model,
            chunk_toks,
            pos0,
            capture_snaps,
            need_final_h,
            h_streams_b,
            aux_batch,
            routes,
            ple_prefetched,
            NgramAhead(None),
            None,
            self.lookahead_enabled,
            &mut dummy_prof,
            &mut dummy_warm,
        )?;
        Ok(stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_method16_chunk_prof(
        &mut self,
        model: &Qwen4MoeHexagonModel,
        chunk_toks: &[u32],
        pos0: usize,
        capture_snaps: bool,
        need_final_h: bool,
        h_streams_b: &mut [f32],
        aux_batch: &mut [f32],
        routes: &mut [Qwen4RouteOut],
        ple_prefetched: Option<Vec<NgramPrep>>,
        ple_ahead: NgramAhead,
        next_chunk_toks: Option<&[u32]>,
        use_lookahead: bool,
        prof: &mut PrefillProf,
        warm: &mut PrefillProf,
    ) -> Result<(Qwen4VerifyStats, NgramAhead), String> {
        if let Some(link) = self.step_link.as_mut() {
            link.pause()?;
        }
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
            ple_ahead,
            next_chunk_toks,
            use_lookahead,
            prof,
            warm,
        );
        self.expert_cache.set_batch_prefetch_mode(false);
        res
    }

    #[allow(clippy::too_many_arguments)]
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
        ple_ahead: NgramAhead,
        next_chunk_toks: Option<&[u32]>,
        use_lookahead: bool,
        prof: &mut PrefillProf,
        warm: &mut PrefillProf,
    ) -> Result<(Qwen4VerifyStats, NgramAhead), String> {
        let cfg = &model.cfg;
        let batch = chunk_toks.len();
        let is_big = batch > Q4_PREFILL_MAX_B;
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
        let prof_on = prof.enabled;
        let replay_on = prof_on && prof.replay_on && !capture_snaps;
        let h_bytes = batch * hc_hs * 4;
        let qkv_dim = cfg.ssm_qkv_dim();
        let dn_bytes = 3 * qkv_dim * 4
            + cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
        let mut saved_h_in = if replay_on { vec![0u8; h_bytes] } else { Vec::new() };
        let mut saved_h_out = if replay_on { vec![0u8; h_bytes] } else { Vec::new() };
        let mut warm_h_chk = if replay_on { vec![0u8; h_bytes] } else { Vec::new() };
        let mut saved_dn_in = if replay_on { vec![0u8; dn_bytes] } else { Vec::new() };
        let mut saved_dn_out = if replay_on { vec![0u8; dn_bytes] } else { Vec::new() };
        let mut warm_routes = if replay_on {
            vec![Qwen4RouteOut::default(); batch]
        } else {
            Vec::new()
        };
        let mut all_groups: Vec<Qwen4ExpGroup> = Vec::new();

        let trunk_hmx_flag = if !capture_snaps && qwen4_trunk_hmx_enabled() {
            Q4P_FLAG_TRUNK_HMX
        } else {
            0u32
        };
        let use_ple_dsp = !capture_snaps && self.ple_dsp_on && model.ple_proj_desc().is_some();
        let t_embd = prof_on.then(Instant::now);
        let mut ngram = if ple_prefetched.is_some() {
            drop(ple_ahead);
            NgramAhead(None)
        } else if ple_ahead.0.is_some() {
            ple_ahead
        } else {
            self.start_ngram_prep_ex(chunk_toks, use_ple_dsp)
        };
        let mut next_ple_ahead = NgramAhead(None);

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
        if let Some(t) = t_embd {
            prof.embd_rope_ns += t.elapsed().as_nanos() as u64;
        }

        let mut trunk_already_run = false;
        let mut have_la_mixed = false;
        for l in 0..cfg.num_hidden_layers {
            let has_ple = model.ple_weights[l].is_some();
            let load_h_in = (l == 0) || has_ple;
            if replay_on {
                let t_sv = Instant::now();
                if !load_h_in {
                    Self::prefill_save_h_streams(model, &mut saved_h_in)?;
                }
                if cfg.is_recurrent(l) {
                    self.prefill_save_layer_dn(model, l, &mut saved_dn_in)?;
                }
                prof.replay_overhead_ns += t_sv.elapsed().as_nanos() as u64;
            }
            if !trunk_already_run {
                if let Some(ple_w) = &model.ple_weights[l] {
                    let t_ple = prof_on.then(Instant::now);
                    let prep = match ple_prefetched.take() {
                        Some(p) => p,
                        None => self.ngram_prep(&mut ngram, chunk_toks, ple_w)?,
                    };
                    let (key_n_b, val_b) = if use_ple_dsp
                        && prep
                            .first()
                            .is_some_and(|p| p.key_n.is_empty() && !p.emb.is_empty())
                    {
                        let emb_dim = cfg.ple_embed_dim();
                        let mut embs = Vec::with_capacity(batch * emb_dim);
                        for p in &prep {
                            embs.extend_from_slice(&p.emb);
                        }
                        let t_pd = prof_on.then(Instant::now);
                        let res = self.run_ple_proj_batch_dsp(&embs, batch, trunk_hmx_flag != 0)?;
                        if let Some(t) = t_pd {
                            prof.dsp_calls_wall_ns += t.elapsed().as_nanos() as u64;
                        }
                        res
                    } else {
                        let mut kn = Vec::with_capacity(batch * hc_hs);
                        let mut vl = Vec::with_capacity(batch * hs);
                        for p in &prep {
                            kn.extend_from_slice(&p.key_n);
                            vl.extend_from_slice(&p.val);
                        }
                        (kn, vl)
                    };
                    self.run_ple_layer_batch(
                        chunk_toks,
                        ple_w,
                        &key_n_b,
                        &val_b,
                        h_streams_b,
                        capture_snaps,
                    )?;
                    if let Some(nt) = next_chunk_toks
                        && model.ple_weights[l + 1..].iter().all(|w| w.is_none())
                    {
                        next_ple_ahead = self.start_ngram_prep_ex(nt, use_ple_dsp);
                    }
                    if let Some(t) = t_ple {
                        prof.ple_ngram_ns += t.elapsed().as_nanos() as u64;
                    }
                }
                if replay_on && load_h_in {
                    let t_sv = Instant::now();
                    // SAFETY: `h_streams_b` holds `batch * hc_hs` initialized f32 values.
                    let src_b = unsafe {
                        std::slice::from_raw_parts(h_streams_b.as_ptr().cast::<u8>(), h_bytes)
                    };
                    saved_h_in.copy_from_slice(src_b);
                    prof.replay_overhead_ns += t_sv.elapsed().as_nanos() as u64;
                }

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

                let want_la = use_lookahead && (l + 1 < cfg.num_hidden_layers);
                if want_la && self.lookahead_mixed_b.len() < batch * hs {
                    self.lookahead_mixed_b.resize(batch * hs, 0.0f32);
                }
                let en_cur = &model.expert_names[l];
                let big_dtype_flag = if en_cur.is_fitq {
                    Q4P_FLAG_FITQ
                        | if en_cur.fitq_shared_gu_in {
                            Q4P_FLAG_FITQ_SHARED_GU
                        } else {
                            0u32
                        }
                } else if en_cur.is_aegon_mixed() {
                    Q4P_FLAG_MIXED_DTYPE
                } else if let Some(dt) = en_cur.aegon_homogeneous_dtype() {
                    match dt {
                        ExpertDType::Q2G32 => 0u32,
                        ExpertDType::Q2G64 => Q4P_FLAG_IS_G64,
                        ExpertDType::Q3G32 => Q4P_FLAG_IS_Q3G32,
                        ExpertDType::Q4G32 => 0u32,
                    }
                } else {
                    0u32
                };

                let t_tr = prof_on.then(Instant::now);
                if is_big {
                    let trunk_step_b = if en_cur.is_fitq {
                        if !load_h_in && batch > Q4P_TRUNK_MAX_SUB_B {
                            batch
                        } else {
                            Q4P_TRUNK_MAX_SUB_B
                        }
                    } else {
                        Q4_PREFILL_MAX_B
                    };
                    let mut sub_off = 0usize;
                    while sub_off < batch {
                        let sub_b = (batch - sub_off).min(trunk_step_b);
                        let mut sdesc = ldesc;
                        sdesc.pos = (pos0 + sub_off) as u32;
                        let trunk_flags = (if load_h_in { 1u32 } else { 0u32 })
                            | (if want_la { 2u32 } else { 0u32 })
                            | big_dtype_flag
                            | trunk_hmx_flag;
                        let trunk_desc = Qwen4PrefillDesc {
                            op_code: 3,
                            batch: sub_b as u32,
                            flags: trunk_flags,
                            hs: hs as u32,
                            hc: hc as u32,
                            inter: cfg.moe_intermediate_size as u32,
                            gate_bytes: batch as u32,
                            up_bytes: sub_off as u32,
                            n_groups: 0,
                            snap_dsp_va: 0,
                            snap_step_stride: 0,
                            snap_conv_off: 0,
                            snap_s_off: 0,
                            exps_had_log2: en_cur.exps_had_log2,
                            top_k: top_k as u32,
                            layer: sdesc,
                        };
                        let h_arg = if load_h_in {
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: h_streams_b[sub_off * hc_hs..(sub_off + sub_b) * hc_hs].as_ptr() as *mut c_void,
                                    n_len: sub_b * hc_hs * 4,
                                },
                            }
                        } else {
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: dummy_in.as_mut_ptr().cast(),
                                    n_len: 4,
                                },
                            }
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
                                        pv: aux_batch[sub_off * 128..(sub_off + sub_b) * 128].as_ptr() as *mut c_void,
                                        n_len: sub_b * 128 * 4,
                                    },
                                },
                                h_arg,
                                RemoteArg {
                                    buf: RemoteBuf {
                                        pv: routes[sub_off..sub_off + sub_b].as_mut_ptr().cast(),
                                        n_len: sub_b * std::mem::size_of::<Qwen4RouteOut>(),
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
                                        pv: self.lookahead_mixed_b[sub_off * hs..(sub_off + sub_b) * hs].as_mut_ptr().cast(),
                                        n_len: sub_b * hs * 4,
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
                                        pv: aux_batch[sub_off * 128..(sub_off + sub_b) * 128].as_ptr() as *mut c_void,
                                        n_len: sub_b * 128 * 4,
                                    },
                                },
                                h_arg,
                                RemoteArg {
                                    buf: RemoteBuf {
                                        pv: routes[sub_off..sub_off + sub_b].as_mut_ptr().cast(),
                                        n_len: sub_b * std::mem::size_of::<Qwen4RouteOut>(),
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
                        sub_off += sub_b;
                    }
                } else {
                    let trunk_flags = (if load_h_in { 1u32 } else { 0u32 })
                        | (if want_la { 2u32 } else { 0u32 })
                        | (if use_dn_snap { Q4P_FLAG_SNAP_REPLAY } else { 0u32 })
                        | trunk_hmx_flag;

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
                }
                if let Some(t) = t_tr {
                    let dt = t.elapsed().as_nanos() as u64;
                    prof.trunk_rpc_ns += dt;
                    prof.dsp_calls_wall_ns += dt;
                }
                have_la_mixed = want_la;
            }

            const Q4_PREFILL_MAX_UNIQ: usize = 512;
            let en = &model.expert_names[l];
            let slot_stride = self.expert_cache.slot_stride();
            let waves = self
                .expert_cache
                .partition_prefill_waves(l, &routes[..batch], top_k);
            let n_waves = waves.len();
            let mut used_rank_mask = [0u16; Q4P_BIG_MAX_B];
            let mut layer_uniq = 0u64;
            let mut layer_misses = 0u64;
            let mut layer_miss_bytes = 0u64;
            let mut did_prequant = false;
            if replay_on && n_waves == 1 {
                all_groups.clear();
            }

            let can_fuse_next = !is_big
                && !replay_on
                && (l + 1 < cfg.num_hidden_layers)
                && model.ple_weights[l + 1].is_none();
            let want_next_la =
                can_fuse_next && use_lookahead && (l + 2 < cfg.num_hidden_layers);
            if want_next_la && self.lookahead_mixed_b.len() < batch * hs {
                self.lookahead_mixed_b.resize(batch * hs, 0.0f32);
            }
            let next_needs_h = (l + 1 < cfg.num_hidden_layers
                && model.ple_weights[l + 1].is_some())
                || (l + 1 == cfg.num_hidden_layers && need_final_h);

            let make_moe_desc = |n_groups: usize, flags: u32, fuse_next: bool| {
                let eff_flags = if is_big { flags & !1u32 } else { flags };
                let mut desc = build_prefill_moe_desc(
                    en,
                    batch,
                    hs,
                    hc,
                    cfg.moe_intermediate_size,
                    top_k,
                    n_groups,
                    eff_flags,
                );
                if is_big {
                    desc.op_code = 4;
                    if en.is_fitq && batch > Q4P_TRUNK_MAX_SUB_B {
                        desc.flags |= Q4P_FLAG_DIRECT_ACCUM;
                    }
                }
                if en.is_fitq {
                    desc.exps_had_log2 = fitq_hmx_min_m_env();
                }
                if fuse_next {
                    let nl = l + 1;
                    desc.flags |= 16u32 | (if want_next_la { 32u32 } else { 0u32 }) | trunk_hmx_flag;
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

            pass_stats.routed_assignments += (batch * top_k) as u64;

            for (wi, wave_assigns) in waves.iter().enumerate() {
                let is_last_wave = wi + 1 == n_waves;
                let les_before = if prof_on {
                    self.expert_cache.les_stats().0
                } else {
                    PrefetchLesStats::default()
                };
                let t_plan = prof_on.then(Instant::now);
                let plan = if self.expert_cache.engine.ram_tier.is_some() {
                    self.expert_cache.engine.plan_grouped_assignments_deferred(
                        &self.expert_cache.storage,
                        &model.weights,
                        l,
                        en,
                        wave_assigns,
                        &routes[..batch],
                        top_k,
                        &mut used_rank_mask,
                    )?
                } else {
                    self.expert_cache.plan_grouped_assignments(
                        &model.weights,
                        l,
                        en,
                        wave_assigns,
                        &routes[..batch],
                        top_k,
                        &mut used_rank_mask,
                    )?
                };
                let mut t2_pending = plan.t2_pending;
                if let Some(t) = t_plan {
                    let dt = t.elapsed().as_nanos() as u64;
                    let les_after = self.expert_cache.les_stats().0;
                    let dw = les_after.wait_ns.saturating_sub(les_before.wait_ns);
                    let dev = les_after.wait_events.saturating_sub(les_before.wait_events);
                    prof.pf_wait_ns += dw;
                    prof.pf_wait_events += dev;
                    prof.plan_cpu_ns += dt.saturating_sub(dw);
                }

                layer_uniq += plan.unique_experts;
                pass_stats.unique_experts += plan.unique_experts;
                for j in plan.miss_jobs.iter().flatten() {
                    layer_misses += 1;
                    let mb = match &j.src {
                        MissSrc::Aegon(b) => b.len() as u64,
                        MissSrc::AegonDirect { payload_len, .. } => *payload_len as u64,
                        MissSrc::Gguf { gate, up, down } => {
                            (gate.len() + up.len() + down.len()) as u64
                        }
                    };
                    layer_miss_bytes += mb;
                    pass_stats.demand_misses += 1;
                    pass_stats.demand_miss_bytes += mb;
                }

                if replay_on && n_waves == 1 {
                    all_groups.extend_from_slice(&plan.hit_groups);
                    all_groups.extend_from_slice(&plan.miss_groups);
                }

                if is_last_wave
                    && need_final_h
                    && !capture_snaps
                    && l == 0
                    && batch > 0
                {
                    let r_last = &routes[batch - 1];
                    let slot_vec = &mut self.prefill_last_preds[0];
                    slot_vec.clear();
                    for k in 0..top_k {
                        slot_vec.push((r_last.top_idx[k], r_last.top_w[k] * 0.6));
                    }
                }

                let mut hit_ranges: Vec<std::ops::Range<usize>> = Vec::new();
                let mut hs_off = 0usize;
                while hs_off < plan.hit_groups.len() {
                    let he = (hs_off + Q4_PREFILL_MAX_UNIQ).min(plan.hit_groups.len());
                    hit_ranges.push(hs_off..he);
                    hs_off = he;
                }

                let use_dsp_sync = is_big
                    && en.is_fitq
                    && self.expert_cache.engine.prefetch_pool.clean_dcache();
                let n_miss_uniq = plan.miss_ptrs.len();
                let mut miss_ranges: Vec<std::ops::Range<usize>> = Vec::new();
                if use_dsp_sync {
                    let mut ms = 0usize;
                    while ms < n_miss_uniq {
                        let mut me = ms;
                        let mut grp_cnt = 0usize;
                        while me < n_miss_uniq {
                            let gc = plan.miss_group_ranges[me].len();
                            if me > ms && grp_cnt + gc > Q4_PREFILL_MAX_UNIQ {
                                break;
                            }
                            grp_cnt += gc;
                            me += 1;
                        }
                        miss_ranges.push(ms..me);
                        ms = me;
                    }
                } else {
                    let mut ms = 0usize;
                    while ms < n_miss_uniq {
                        let me = (ms + Q4_PREFILL_MISS_CHUNK).min(n_miss_uniq);
                        miss_ranges.push(ms..me);
                        ms = me;
                    }
                }
                let gather_miss_groups = |r: &std::ops::Range<usize>| -> Vec<Qwen4ExpGroup> {
                    let mut out = Vec::with_capacity(r.len());
                    for mi in r.clone() {
                        out.extend_from_slice(&plan.miss_groups[plan.miss_group_ranges[mi].clone()]);
                    }
                    out
                };

                let do_la = is_last_wave && have_la_mixed && l + 1 < cfg.num_hidden_layers;
                let la_want_last_pred = need_final_h && !capture_snaps && batch > 0;
                let la_max_cand = (batch * top_k).min(MAX_BATCH_LOOKAHEAD_EXPERTS);
                let mut la_done = !do_la;

                if miss_ranges.is_empty() {
                    if let Some(pending) = t2_pending.take() {
                        pending.execute_and_finish(&self.pool);
                    }
                    if hit_ranges.is_empty() {
                        if is_last_wave {
                            let fuse_this = can_fuse_next;
                            if do_la && fuse_this && want_next_la {
                                let t_pred = prof_on.then(Instant::now);
                                if la_want_last_pred {
                                    let last_h =
                                        &self.lookahead_mixed_b[(batch - 1) * hs..batch * hs];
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
                                predict_batch_lookahead_with_probs_pool(
                                    &self.pool,
                                    &self.lookahead_mixed_b[..batch * hs],
                                    batch,
                                    hs,
                                    &self.lookahead_routers[l + 1],
                                    cfg.num_experts,
                                    top_k,
                                    la_max_cand,
                                    &mut self.lookahead_eids,
                                    &mut self.lookahead_scratch,
                                );
                                let _ = self.expert_cache.hint_next_layer_experts_gated(
                                    &model.weights,
                                    l + 1,
                                    &model.expert_names[l + 1],
                                    &self.lookahead_eids,
                                );
                                la_done = true;
                                if let Some(t) = t_pred {
                                    prof.predict_ns += t.elapsed().as_nanos() as u64;
                                }
                            }
                            let flags = (if !did_prequant { 1u32 } else { 0u32 })
                                | 2u32
                                | if !fuse_this && next_needs_h { 4u32 } else { 0u32 };
                            did_prequant = true;
                            let desc = make_moe_desc(0, flags, fuse_this);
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
                            if !la_done {
                                let t_ov = prof_on.then(Instant::now);
                                let la_pool = &self.pool;
                                let la_router = &self.lookahead_routers[l + 1];
                                let la_mixed = &self.lookahead_mixed_b[..batch * hs];
                                let la_eids = &mut self.lookahead_eids;
                                let la_scratch = &mut self.lookahead_scratch;
                                let la_last_pred = la_want_last_pred
                                    .then_some(&mut self.prefill_last_preds[l + 1]);
                                let (rpc_res, rpc_ns): (Result<(), String>, u64) =
                                    std::thread::scope(|s| {
                                        let rpc_handle = s.spawn(|| {
                                            let tr = prof_on.then(Instant::now);
                                            let r = Self::invoke_prefill_moe_chunk(
                                                model,
                                                &desc,
                                                &[],
                                                &[],
                                                &[],
                                                h_out_opt,
                                                next_ro_opt,
                                                None,
                                            );
                                            let ns = tr.map_or(0, |x| x.elapsed().as_nanos() as u64);
                                            (r, ns)
                                        });
                                        if let Some(lp) = la_last_pred {
                                            let last_h = &la_mixed[(batch - 1) * hs..batch * hs];
                                            predict_batch_lookahead_with_probs(
                                                last_h,
                                                1,
                                                hs,
                                                la_router,
                                                cfg.num_experts,
                                                top_k,
                                                top_k,
                                                lp,
                                                la_scratch,
                                            );
                                        }
                                        predict_batch_lookahead_with_probs_pool(
                                            la_pool,
                                            la_mixed,
                                            batch,
                                            hs,
                                            la_router,
                                            cfg.num_experts,
                                            top_k,
                                            la_max_cand,
                                            la_eids,
                                            la_scratch,
                                        );
                                        let (rpc_join, ns) = match rpc_handle.join() {
                                            Ok(v) => v,
                                            Err(_) => (
                                                Err("Method 16 empty moe thread panicked".to_string()),
                                                0,
                                            ),
                                        };
                                        (rpc_join, ns)
                                    });
                                let t_hint = prof_on.then(Instant::now);
                                let _ = self.expert_cache.hint_next_layer_experts_gated(
                                    &model.weights,
                                    l + 1,
                                    &model.expert_names[l + 1],
                                    &self.lookahead_eids,
                                );
                                let hint_ns = t_hint.map_or(0, |x| x.elapsed().as_nanos() as u64);
                                if let Some(t) = t_ov {
                                    let ov_wall = t.elapsed().as_nanos() as u64;
                                    let scope_wall = ov_wall.saturating_sub(hint_ns);
                                    prof.ov_npu_ns += scope_wall.min(rpc_ns);
                                    prof.predict_ns += scope_wall.saturating_sub(rpc_ns) + hint_ns;
                                    prof.dsp_calls_wall_ns += rpc_ns;
                                }
                                rpc_res?;
                            } else {
                                let next_la_opt = if want_next_la {
                                    Some(&mut self.lookahead_mixed_b[..batch * hs])
                                } else {
                                    None
                                };
                                let t_m = prof_on.then(Instant::now);
                                Self::invoke_prefill_moe_chunk(
                                    model,
                                    &desc,
                                    &[],
                                    &[],
                                    &[],
                                    h_out_opt,
                                    next_ro_opt,
                                    next_la_opt,
                                )?;
                                if let Some(t) = t_m {
                                    let dt = t.elapsed().as_nanos() as u64;
                                    prof.moe_sync_ns += dt;
                                    prof.dsp_calls_wall_ns += dt;
                                }
                            }
                        }
                    } else {
                        for (hi, hr) in hit_ranges.iter().enumerate() {
                            let is_last_call = is_last_wave && (hi + 1 == hit_ranges.len());
                            let fuse_this = is_last_call && can_fuse_next;
                            if !la_done && fuse_this && want_next_la {
                                let t_pred = prof_on.then(Instant::now);
                                if la_want_last_pred {
                                    let last_h =
                                        &self.lookahead_mixed_b[(batch - 1) * hs..batch * hs];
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
                                predict_batch_lookahead_with_probs_pool(
                                    &self.pool,
                                    &self.lookahead_mixed_b[..batch * hs],
                                    batch,
                                    hs,
                                    &self.lookahead_routers[l + 1],
                                    cfg.num_experts,
                                    top_k,
                                    la_max_cand,
                                    &mut self.lookahead_eids,
                                    &mut self.lookahead_scratch,
                                );
                                let _ = self.expert_cache.hint_next_layer_experts_gated(
                                    &model.weights,
                                    l + 1,
                                    &model.expert_names[l + 1],
                                    &self.lookahead_eids,
                                );
                                la_done = true;
                                if let Some(t) = t_pred {
                                    prof.predict_ns += t.elapsed().as_nanos() as u64;
                                }
                            }
                            let flags = (if !did_prequant { 1u32 } else { 0u32 })
                                | if is_last_call {
                                    2u32 | if !fuse_this && next_needs_h { 4u32 } else { 0u32 }
                                } else {
                                    0u32
                                };
                            did_prequant = true;
                            let desc = make_moe_desc(hr.len(), flags, fuse_this);
                            let h_out_opt = if is_last_call && !fuse_this && next_needs_h {
                                Some(&mut h_streams_b[..batch * hc_hs])
                            } else {
                                None
                            };
                            let next_ro_opt = if fuse_this {
                                Some(&mut routes[..batch])
                            } else {
                                None
                            };
                            if !la_done {
                                let t_ov = prof_on.then(Instant::now);
                                let la_pool = &self.pool;
                                let la_router = &self.lookahead_routers[l + 1];
                                let la_mixed = &self.lookahead_mixed_b[..batch * hs];
                                let la_eids = &mut self.lookahead_eids;
                                let la_scratch = &mut self.lookahead_scratch;
                                let la_last_pred = la_want_last_pred
                                    .then_some(&mut self.prefill_last_preds[l + 1]);
                                let (rpc_res, rpc_ns): (Result<(), String>, u64) =
                                    std::thread::scope(|s| {
                                        let rpc_handle = s.spawn(|| {
                                            let tr = prof_on.then(Instant::now);
                                            let r = Self::invoke_prefill_moe_chunk(
                                                model,
                                                &desc,
                                                &plan.hit_groups[hr.clone()],
                                                &[],
                                                &[],
                                                h_out_opt,
                                                next_ro_opt,
                                                None,
                                            );
                                            let ns = tr.map_or(0, |x| x.elapsed().as_nanos() as u64);
                                            (r, ns)
                                        });
                                        if let Some(lp) = la_last_pred {
                                            let last_h = &la_mixed[(batch - 1) * hs..batch * hs];
                                            predict_batch_lookahead_with_probs(
                                                last_h,
                                                1,
                                                hs,
                                                la_router,
                                                cfg.num_experts,
                                                top_k,
                                                top_k,
                                                lp,
                                                la_scratch,
                                            );
                                        }
                                        predict_batch_lookahead_with_probs_pool(
                                            la_pool,
                                            la_mixed,
                                            batch,
                                            hs,
                                            la_router,
                                            cfg.num_experts,
                                            top_k,
                                            la_max_cand,
                                            la_eids,
                                            la_scratch,
                                        );
                                        let (rpc_join, ns) = match rpc_handle.join() {
                                            Ok(v) => v,
                                            Err(_) => (
                                                Err("Method 16 hit thread panicked".to_string()),
                                                0,
                                            ),
                                        };
                                        (rpc_join, ns)
                                    });
                                let t_hint = prof_on.then(Instant::now);
                                let _ = self.expert_cache.hint_next_layer_experts_gated(
                                    &model.weights,
                                    l + 1,
                                    &model.expert_names[l + 1],
                                    &self.lookahead_eids,
                                );
                                let hint_ns = t_hint.map_or(0, |x| x.elapsed().as_nanos() as u64);
                                la_done = true;
                                if let Some(t) = t_ov {
                                    let ov_wall = t.elapsed().as_nanos() as u64;
                                    let scope_wall = ov_wall.saturating_sub(hint_ns);
                                    prof.ov_npu_ns += scope_wall.min(rpc_ns);
                                    prof.predict_ns += scope_wall.saturating_sub(rpc_ns) + hint_ns;
                                    prof.dsp_calls_wall_ns += rpc_ns;
                                }
                                rpc_res?;
                            } else {
                                let next_la_opt = if fuse_this && want_next_la {
                                    Some(&mut self.lookahead_mixed_b[..batch * hs])
                                } else {
                                    None
                                };
                                let t_m = prof_on.then(Instant::now);
                                Self::invoke_prefill_moe_chunk(
                                    model,
                                    &desc,
                                    &plan.hit_groups[hr.clone()],
                                    &[],
                                    &[],
                                    h_out_opt,
                                    next_ro_opt,
                                    next_la_opt,
                                )?;
                                if let Some(t) = t_m {
                                    let dt = t.elapsed().as_nanos() as u64;
                                    prof.moe_sync_ns += dt;
                                    prof.dsp_calls_wall_ns += dt;
                                }
                            }
                        }
                    }
                } else {
                    let first_miss_range = miss_ranges[0].clone();
                    if !hit_ranges.is_empty() {
                        for (hi, hr) in hit_ranges.iter().enumerate() {
                            let is_last_hit = hi + 1 == hit_ranges.len();
                            let pending_here = if hi == 0 { t2_pending.take() } else { None };
                            let flags = if !did_prequant { 1u32 } else { 0u32 };
                            did_prequant = true;
                            let hit_desc = make_moe_desc(hr.len(), flags, false);
                            if is_last_hit {
                                let t_ov = prof_on.then(Instant::now);
                                let run_la_here = !la_done;
                                let (rpc_res, rpc_ns, hint_ns): (Result<(), String>, u64, u64) =
                                    if run_la_here {
                                        let res = {
                                            let dio_pool = self.expert_cache.direct_pool();
                                            let la_pool = &self.pool;
                                            let la_router = &self.lookahead_routers[l + 1];
                                            let la_mixed = &self.lookahead_mixed_b[..batch * hs];
                                            let la_eids = &mut self.lookahead_eids;
                                            let la_scratch = &mut self.lookahead_scratch;
                                            let la_last_pred = la_want_last_pred
                                                .then_some(&mut self.prefill_last_preds[l + 1]);
                                            std::thread::scope(|s| {
                                                let rpc_handle = s.spawn(|| {
                                                    let tr = prof_on.then(Instant::now);
                                                    let r = Self::invoke_prefill_moe_chunk(
                                                        model,
                                                        &hit_desc,
                                                        &plan.hit_groups[hr.clone()],
                                                        &[],
                                                        &[],
                                                        None,
                                                        None,
                                                        None,
                                                    );
                                                    let ns = tr.map_or(0, |x| {
                                                        x.elapsed().as_nanos() as u64
                                                    });
                                                    (r, ns)
                                                });
                                                let dio_handle = s.spawn(|| {
                                                    run_miss_jobs_opt_in_scope_dio(
                                                        s,
                                                        &plan.miss_jobs[first_miss_range.clone()],
                                                        en,
                                                        slot_stride,
                                                        dio_pool,
                                                    )
                                                });
                                                if let Some(pending) = pending_here {
                                                    pending.execute_and_finish(la_pool);
                                                }
                                                if let Some(lp) = la_last_pred {
                                                    let last_h =
                                                        &la_mixed[(batch - 1) * hs..batch * hs];
                                                    predict_batch_lookahead_with_probs(
                                                        last_h,
                                                        1,
                                                        hs,
                                                        la_router,
                                                        cfg.num_experts,
                                                        top_k,
                                                        top_k,
                                                        lp,
                                                        la_scratch,
                                                    );
                                                }
                                                predict_batch_lookahead_with_probs_pool(
                                                    la_pool,
                                                    la_mixed,
                                                    batch,
                                                    hs,
                                                    la_router,
                                                    cfg.num_experts,
                                                    top_k,
                                                    la_max_cand,
                                                    la_eids,
                                                    la_scratch,
                                                );
                                                let miss_res = match dio_handle.join() {
                                                    Ok(v) => v,
                                                    Err(_) => Err(
                                                        "Miss loader thread panicked".to_string(),
                                                    ),
                                                };
                                                let (rpc_join, ns) = match rpc_handle.join() {
                                                    Ok(v) => v,
                                                    Err(_) => (
                                                        Err("Method 16 hit thread panicked"
                                                            .to_string()),
                                                        0,
                                                    ),
                                                };
                                                (rpc_join.and(miss_res), ns)
                                            })
                                        };
                                        let t_hint = prof_on.then(Instant::now);
                                        let _ = self.expert_cache.hint_next_layer_experts_gated(
                                            &model.weights,
                                            l + 1,
                                            &model.expert_names[l + 1],
                                            &self.lookahead_eids,
                                        );
                                        let hns = t_hint
                                            .map_or(0, |x| x.elapsed().as_nanos() as u64);
                                        la_done = true;
                                        (res.0, res.1, hns)
                                    } else {
                                        let dio_pool = self.expert_cache.direct_pool();
                                        let t2_pool = &self.pool;
                                        let res = std::thread::scope(|s| {
                                            let rpc_handle = s.spawn(|| {
                                                let tr = prof_on.then(Instant::now);
                                                let r = Self::invoke_prefill_moe_chunk(
                                                    model,
                                                    &hit_desc,
                                                    &plan.hit_groups[hr.clone()],
                                                    &[],
                                                    &[],
                                                    None,
                                                    None,
                                                    None,
                                                );
                                                let ns = tr
                                                    .map_or(0, |x| x.elapsed().as_nanos() as u64);
                                                (r, ns)
                                            });
                                            let miss_res = if let Some(pending) = pending_here {
                                                let dio_handle = s.spawn(|| {
                                                    run_miss_jobs_opt_in_scope_dio(
                                                        s,
                                                        &plan.miss_jobs[first_miss_range.clone()],
                                                        en,
                                                        slot_stride,
                                                        dio_pool,
                                                    )
                                                });
                                                pending.execute_and_finish(t2_pool);
                                                match dio_handle.join() {
                                                    Ok(v) => v,
                                                    Err(_) => Err(
                                                        "Miss loader thread panicked".to_string(),
                                                    ),
                                                }
                                            } else {
                                                run_miss_jobs_opt_in_scope_dio(
                                                    s,
                                                    &plan.miss_jobs[first_miss_range.clone()],
                                                    en,
                                                    slot_stride,
                                                    dio_pool,
                                                )
                                            };
                                            let (rpc_join, ns) = match rpc_handle.join() {
                                                Ok(v) => v,
                                                Err(_) => (
                                                    Err("Method 16 hit thread panicked".to_string()),
                                                    0,
                                                ),
                                            };
                                            (rpc_join.and(miss_res), ns)
                                        });
                                        (res.0, res.1, 0)
                                    };
                                if let Some(t) = t_ov {
                                    let ov_wall = t.elapsed().as_nanos() as u64;
                                    let scope_wall = ov_wall.saturating_sub(hint_ns);
                                    prof.ov_npu_ns += scope_wall.min(rpc_ns);
                                    prof.ov_load_wait_ns += scope_wall.saturating_sub(rpc_ns);
                                    prof.predict_ns += hint_ns;
                                    prof.dsp_calls_wall_ns += rpc_ns;
                                }
                                rpc_res?;
                            } else if !la_done {
                                let t_ov = prof_on.then(Instant::now);
                                let la_pool = &self.pool;
                                let la_router = &self.lookahead_routers[l + 1];
                                let la_mixed = &self.lookahead_mixed_b[..batch * hs];
                                let la_eids = &mut self.lookahead_eids;
                                let la_scratch = &mut self.lookahead_scratch;
                                let la_last_pred = la_want_last_pred
                                    .then_some(&mut self.prefill_last_preds[l + 1]);
                                let (rpc_res, rpc_ns): (Result<(), String>, u64) =
                                    std::thread::scope(|s| {
                                        let rpc_handle = s.spawn(|| {
                                            let tr = prof_on.then(Instant::now);
                                            let r = Self::invoke_prefill_moe_chunk(
                                                model,
                                                &hit_desc,
                                                &plan.hit_groups[hr.clone()],
                                                &[],
                                                &[],
                                                None,
                                                None,
                                                None,
                                            );
                                            let ns = tr
                                                .map_or(0, |x| x.elapsed().as_nanos() as u64);
                                            (r, ns)
                                        });
                                        if let Some(pending) = pending_here {
                                            pending.execute_and_finish(la_pool);
                                        }
                                        if let Some(lp) = la_last_pred {
                                            let last_h = &la_mixed[(batch - 1) * hs..batch * hs];
                                            predict_batch_lookahead_with_probs(
                                                last_h,
                                                1,
                                                hs,
                                                la_router,
                                                cfg.num_experts,
                                                top_k,
                                                top_k,
                                                lp,
                                                la_scratch,
                                            );
                                        }
                                        predict_batch_lookahead_with_probs_pool(
                                            la_pool,
                                            la_mixed,
                                            batch,
                                            hs,
                                            la_router,
                                            cfg.num_experts,
                                            top_k,
                                            la_max_cand,
                                            la_eids,
                                            la_scratch,
                                        );
                                        let (rpc_join, ns) = match rpc_handle.join() {
                                            Ok(v) => v,
                                            Err(_) => (
                                                Err("Method 16 hit thread panicked".to_string()),
                                                0,
                                            ),
                                        };
                                        (rpc_join, ns)
                                    });
                                let t_hint = prof_on.then(Instant::now);
                                let _ = self.expert_cache.hint_next_layer_experts_gated(
                                    &model.weights,
                                    l + 1,
                                    &model.expert_names[l + 1],
                                    &self.lookahead_eids,
                                );
                                let hint_ns = t_hint.map_or(0, |x| x.elapsed().as_nanos() as u64);
                                la_done = true;
                                if let Some(t) = t_ov {
                                    let ov_wall = t.elapsed().as_nanos() as u64;
                                    let scope_wall = ov_wall.saturating_sub(hint_ns);
                                    prof.ov_npu_ns += scope_wall.min(rpc_ns);
                                    prof.predict_ns += scope_wall.saturating_sub(rpc_ns) + hint_ns;
                                    prof.dsp_calls_wall_ns += rpc_ns;
                                }
                                rpc_res?;
                            } else if let Some(pending) = pending_here {
                                let t_ov = prof_on.then(Instant::now);
                                let t2_pool = &self.pool;
                                let (rpc_res, rpc_ns): (Result<(), String>, u64) =
                                    std::thread::scope(|s| {
                                        let rpc_handle = s.spawn(|| {
                                            let tr = prof_on.then(Instant::now);
                                            let r = Self::invoke_prefill_moe_chunk(
                                                model,
                                                &hit_desc,
                                                &plan.hit_groups[hr.clone()],
                                                &[],
                                                &[],
                                                None,
                                                None,
                                                None,
                                            );
                                            let ns = tr
                                                .map_or(0, |x| x.elapsed().as_nanos() as u64);
                                            (r, ns)
                                        });
                                        pending.execute_and_finish(t2_pool);
                                        match rpc_handle.join() {
                                            Ok(v) => v,
                                            Err(_) => (
                                                Err("Method 16 hit thread panicked".to_string()),
                                                0,
                                            ),
                                        }
                                    });
                                if let Some(t) = t_ov {
                                    let ov_wall = t.elapsed().as_nanos() as u64;
                                    prof.ov_npu_ns += ov_wall.min(rpc_ns);
                                    prof.ov_load_wait_ns += ov_wall.saturating_sub(rpc_ns);
                                    prof.dsp_calls_wall_ns += rpc_ns;
                                }
                                rpc_res?;
                            } else {
                                let t_m = prof_on.then(Instant::now);
                                Self::invoke_prefill_moe_chunk(
                                    model,
                                    &hit_desc,
                                    &plan.hit_groups[hr.clone()],
                                    &[],
                                    &[],
                                    None,
                                    None,
                                    None,
                                )?;
                                if let Some(t) = t_m {
                                    let dt = t.elapsed().as_nanos() as u64;
                                    prof.moe_sync_ns += dt;
                                    prof.dsp_calls_wall_ns += dt;
                                }
                            }
                        }
                    } else {
                        let t_ld = prof_on.then(Instant::now);
                        let pending_here = t2_pending.take();
                        if !la_done {
                            let dio_pool = self.expert_cache.direct_pool();
                            let la_pool = &self.pool;
                            let la_router = &self.lookahead_routers[l + 1];
                            let la_mixed = &self.lookahead_mixed_b[..batch * hs];
                            let la_eids = &mut self.lookahead_eids;
                            let la_scratch = &mut self.lookahead_scratch;
                            let la_last_pred = la_want_last_pred
                                .then_some(&mut self.prefill_last_preds[l + 1]);
                            let miss_res = std::thread::scope(|s| {
                                let dio_handle = s.spawn(|| {
                                    run_miss_jobs_opt_in_scope_dio(
                                        s,
                                        &plan.miss_jobs[first_miss_range],
                                        en,
                                        slot_stride,
                                        dio_pool,
                                    )
                                });
                                if let Some(pending) = pending_here {
                                    pending.execute_and_finish(la_pool);
                                }
                                if let Some(lp) = la_last_pred {
                                    let last_h = &la_mixed[(batch - 1) * hs..batch * hs];
                                    predict_batch_lookahead_with_probs(
                                        last_h,
                                        1,
                                        hs,
                                        la_router,
                                        cfg.num_experts,
                                        top_k,
                                        top_k,
                                        lp,
                                        la_scratch,
                                    );
                                }
                                predict_batch_lookahead_with_probs_pool(
                                    la_pool,
                                    la_mixed,
                                    batch,
                                    hs,
                                    la_router,
                                    cfg.num_experts,
                                    top_k,
                                    la_max_cand,
                                    la_eids,
                                    la_scratch,
                                );
                                match dio_handle.join() {
                                    Ok(v) => v,
                                    Err(_) => Err("Miss loader thread panicked".to_string()),
                                }
                            });
                            let t_hint = prof_on.then(Instant::now);
                            let _ = self.expert_cache.hint_next_layer_experts_gated(
                                &model.weights,
                                l + 1,
                                &model.expert_names[l + 1],
                                &self.lookahead_eids,
                            );
                            let hint_ns = t_hint.map_or(0, |x| x.elapsed().as_nanos() as u64);
                            if let Some(t) = t_ld {
                                let tot = t.elapsed().as_nanos() as u64;
                                prof.load_sync_ns += tot.saturating_sub(hint_ns);
                                prof.predict_ns += hint_ns;
                            }
                            miss_res?;
                        } else if let Some(pending) = pending_here {
                            let dio_pool = self.expert_cache.direct_pool();
                            let t2_pool = &self.pool;
                            let miss_res = std::thread::scope(|s| {
                                let dio_handle = s.spawn(|| {
                                    run_miss_jobs_opt_in_scope_dio(
                                        s,
                                        &plan.miss_jobs[first_miss_range],
                                        en,
                                        slot_stride,
                                        dio_pool,
                                    )
                                });
                                pending.execute_and_finish(t2_pool);
                                match dio_handle.join() {
                                    Ok(v) => v,
                                    Err(_) => Err("Miss loader thread panicked".to_string()),
                                }
                            });
                            if let Some(t) = t_ld {
                                prof.load_sync_ns += t.elapsed().as_nanos() as u64;
                            }
                            miss_res?;
                        } else {
                            let dio_pool = self.expert_cache.direct_pool();
                            run_miss_jobs_opt_dio(
                                &plan.miss_jobs[first_miss_range],
                                en,
                                slot_stride,
                                dio_pool,
                            )?;
                            if let Some(t) = t_ld {
                                prof.load_sync_ns += t.elapsed().as_nanos() as u64;
                            }
                        }
                    }

                    let dio_pool = self.expert_cache.direct_pool();
                    for ci in 0..miss_ranges.len() {
                        let r_cur = miss_ranges[ci].clone();
                        let is_last_miss = ci + 1 == miss_ranges.len();
                        let is_last_call = is_last_wave && is_last_miss;
                        let fuse_this = is_last_call && can_fuse_next;
                        let flags = (if !did_prequant { 1u32 } else { 0u32 })
                            | if is_last_call {
                                2u32 | if !fuse_this && next_needs_h { 4u32 } else { 0u32 }
                            } else {
                                0u32
                            };
                        did_prequant = true;
                        let cur_groups = gather_miss_groups(&r_cur);
                        let mut desc = make_moe_desc(cur_groups.len(), flags, fuse_this);
                        if use_dsp_sync {
                            let max_sync_len = plan.miss_sync_lens[r_cur.clone()]
                                .iter()
                                .copied()
                                .max()
                                .unwrap_or(0)
                                .div_ceil(128)
                                .saturating_mul(128)
                                .min(slot_stride);
                            desc.flags |= Q4P_FLAG_DSP_SYNC_GROUPS;
                            desc.up_bytes = max_sync_len as u32;
                        }
                        let empty_ptrs: &[usize] = &[];
                        let empty_lens: &[usize] = &[];
                        let (rpc_ptrs, rpc_lens) = if use_dsp_sync {
                            (empty_ptrs, empty_lens)
                        } else {
                            (
                                &plan.miss_ptrs[r_cur.clone()],
                                &plan.miss_sync_lens[r_cur.clone()],
                            )
                        };

                        if !is_last_miss {
                            let r_next = miss_ranges[ci + 1].clone();
                            let t_ov = prof_on.then(Instant::now);
                            let (rpc_res, rpc_ns): (Result<(), String>, u64) =
                                std::thread::scope(|s| {
                                    let rpc_handle = s.spawn(|| {
                                        let tr = prof_on.then(Instant::now);
                                        let r = Self::invoke_prefill_moe_chunk(
                                            model,
                                            &desc,
                                            &cur_groups,
                                            rpc_ptrs,
                                            rpc_lens,
                                            None,
                                            None,
                                            None,
                                        );
                                        let ns = tr.map_or(0, |x| x.elapsed().as_nanos() as u64);
                                        (r, ns)
                                    });
                                    let miss_res = run_miss_jobs_opt_in_scope_dio(
                                        s,
                                        &plan.miss_jobs[r_next],
                                        en,
                                        slot_stride,
                                        dio_pool,
                                    );
                                    let (rpc_join, ns) = match rpc_handle.join() {
                                        Ok(v) => v,
                                        Err(_) => {
                                            (Err("Method 16 miss thread panicked".to_string()), 0)
                                        }
                                    };
                                    (rpc_join.and(miss_res), ns)
                                });
                            if let Some(t) = t_ov {
                                let ov_wall = t.elapsed().as_nanos() as u64;
                                prof.ov_npu_ns += ov_wall.min(rpc_ns);
                                prof.ov_load_wait_ns += ov_wall.saturating_sub(rpc_ns);
                                prof.dsp_calls_wall_ns += rpc_ns;
                            }
                            rpc_res?;
                        } else {
                            let h_out_opt = if is_last_call && !fuse_this && next_needs_h {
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
                            let t_m = prof_on.then(Instant::now);
                            Self::invoke_prefill_moe_chunk(
                                model,
                                &desc,
                                &cur_groups,
                                rpc_ptrs,
                                rpc_lens,
                                h_out_opt,
                                next_ro_opt,
                                next_la_opt,
                            )?;
                            if let Some(t) = t_m {
                                let dt = t.elapsed().as_nanos() as u64;
                                prof.moe_sync_ns += dt;
                                prof.dsp_calls_wall_ns += dt;
                            }
                        }
                    }
                }
            }

            if prof_on {
                prof.unique_experts += layer_uniq;
                prof.demand_misses += layer_misses;
                prof.demand_miss_bytes += layer_miss_bytes;
            }

            if replay_on && n_waves > 1 {
                let t_ro = Instant::now();
                if let Some(dt) = Self::prefill_prof_read_clear(model, false) {
                    prof.add_dsp_ticks(dt);
                }
                prof.replay_overhead_ns += t_ro.elapsed().as_nanos() as u64;
            } else if replay_on {
                let t_ro = Instant::now();
                if let Some(dt) = Self::prefill_prof_read_clear(model, false) {
                    prof.add_dsp_ticks(dt);
                }
                self.expert_cache.drain_prefetches();
                Self::prefill_save_h_streams(model, &mut saved_h_out)?;
                if cfg.is_recurrent(l) {
                    self.prefill_save_layer_dn(model, l, &mut saved_dn_out)?;
                }
                Self::prefill_restore_h_streams(model, &saved_h_in)?;
                if cfg.is_recurrent(l) {
                    self.prefill_restore_layer_dn(model, l, &saved_dn_in)?;
                }
                prof.replay_overhead_ns += t_ro.elapsed().as_nanos() as u64;

                let t_w_wall = Instant::now();
                let t_wt = Instant::now();
                if is_big {
                    let en_cur = &model.expert_names[l];
                    let big_dtype_flag = if en_cur.is_fitq {
                        Q4P_FLAG_FITQ
                            | if en_cur.fitq_shared_gu_in {
                                Q4P_FLAG_FITQ_SHARED_GU
                            } else {
                                0u32
                            }
                    } else if en_cur.is_aegon_mixed() {
                        Q4P_FLAG_MIXED_DTYPE
                    } else if let Some(dt) = en_cur.aegon_homogeneous_dtype() {
                        match dt {
                            ExpertDType::Q2G32 => 0u32,
                            ExpertDType::Q2G64 => Q4P_FLAG_IS_G64,
                            ExpertDType::Q3G32 => Q4P_FLAG_IS_Q3G32,
                            ExpertDType::Q4G32 => 0u32,
                        }
                    } else {
                        0u32
                    };
                    let trunk_step_b = if en_cur.is_fitq {
                        if batch > Q4P_TRUNK_MAX_SUB_B {
                            batch
                        } else {
                            Q4P_TRUNK_MAX_SUB_B
                        }
                    } else {
                        Q4_PREFILL_MAX_B
                    };
                    let mut sub_off = 0usize;
                    while sub_off < batch {
                        let sub_b = (batch - sub_off).min(trunk_step_b);
                        let mut w_ldesc = model.layer_descs[l];
                        w_ldesc.pos = (pos0 + sub_off) as u32;
                        w_ldesc.state_dsp_va = self.state_dsp_va as u32;
                        let w_trunk_desc = Qwen4PrefillDesc {
                            op_code: 3,
                            batch: sub_b as u32,
                            flags: big_dtype_flag | trunk_hmx_flag,
                            hs: hs as u32,
                            hc: hc as u32,
                            inter: cfg.moe_intermediate_size as u32,
                            gate_bytes: batch as u32,
                            up_bytes: sub_off as u32,
                            n_groups: 0,
                            snap_dsp_va: 0,
                            snap_step_stride: 0,
                            snap_conv_off: 0,
                            snap_s_off: 0,
                            exps_had_log2: en_cur.exps_had_log2,
                            top_k: top_k as u32,
                            layer: w_ldesc,
                        };
                        let mut w_trunk_args = [
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: (&w_trunk_desc as *const Qwen4PrefillDesc) as *mut c_void,
                                    n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
                                },
                            },
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: aux_batch[sub_off * 128..(sub_off + sub_b) * 128].as_ptr() as *mut c_void,
                                    n_len: sub_b * 128 * 4,
                                },
                            },
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: dummy_in.as_mut_ptr().cast(),
                                    n_len: 4,
                                },
                            },
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: warm_routes[sub_off..sub_off + sub_b].as_mut_ptr().cast(),
                                    n_len: sub_b * std::mem::size_of::<Qwen4RouteOut>(),
                                },
                            },
                            RemoteArg {
                                buf: RemoteBuf {
                                    pv: trunk_stats.as_mut_ptr().cast(),
                                    n_len: std::mem::size_of_val(&trunk_stats),
                                },
                            },
                        ];
                        model.rpc.invoke(model.dsp_handle, 16, 3, 2, &mut w_trunk_args)?;
                        sub_off += sub_b;
                    }
                } else {
                    let mut w_ldesc = model.layer_descs[l];
                    w_ldesc.pos = pos0 as u32;
                    w_ldesc.state_dsp_va = self.state_dsp_va as u32;
                    let w_trunk_desc = Qwen4PrefillDesc {
                        op_code: 0,
                        batch: batch as u32,
                        flags: trunk_hmx_flag,
                        hs: hs as u32,
                        hc: hc as u32,
                        inter: cfg.moe_intermediate_size as u32,
                        gate_bytes: 0,
                        up_bytes: 0,
                        n_groups: 0,
                        snap_dsp_va: 0,
                        snap_step_stride: 0,
                        snap_conv_off: 0,
                        snap_s_off: 0,
                        exps_had_log2: 0,
                        top_k: top_k as u32,
                        layer: w_ldesc,
                    };
                    let mut w_trunk_args = [
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: (&w_trunk_desc as *const Qwen4PrefillDesc) as *mut c_void,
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
                                pv: dummy_in.as_mut_ptr().cast(),
                                n_len: 4,
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: warm_routes.as_mut_ptr().cast(),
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
                    model.rpc.invoke(model.dsp_handle, 16, 3, 2, &mut w_trunk_args)?;
                }
                let wt_ns = t_wt.elapsed().as_nanos() as u64;
                warm.trunk_rpc_ns += wt_ns;
                warm.dsp_calls_wall_ns += wt_ns;

                let w_moe_desc = make_moe_desc(all_groups.len(), 1u32 | 2u32, false);
                let t_wm = Instant::now();
                Self::invoke_prefill_moe_chunk(
                    model,
                    &w_moe_desc,
                    &all_groups,
                    &[],
                    &[],
                    None,
                    None,
                    None,
                )?;
                let wm_ns = t_wm.elapsed().as_nanos() as u64;
                warm.moe_sync_ns += wm_ns;
                warm.dsp_calls_wall_ns += wm_ns;
                warm.wall_ns += t_w_wall.elapsed().as_nanos() as u64;
                warm.unique_experts += layer_uniq;
                if l == 0 {
                    warm.tokens_batched += batch as u64;
                    warm.tokens_total += batch as u64;
                }

                let t_ro2 = Instant::now();
                if let Some(dt) = Self::prefill_prof_read_clear(model, false) {
                    warm.add_dsp_ticks(dt);
                }
                Self::prefill_save_h_streams(model, &mut warm_h_chk)?;
                let mut l_diff = 0usize;
                for (a, b) in saved_h_out.chunks_exact(4).zip(warm_h_chk.chunks_exact(4)) {
                    if a != b {
                        l_diff += 1;
                    }
                }
                if l_diff > 0 {
                    warm.diff_bits += l_diff;
                    warm.diff_layers += 1;
                }
                Self::prefill_restore_h_streams(model, &saved_h_out)?;
                if cfg.is_recurrent(l) {
                    self.prefill_restore_layer_dn(model, l, &saved_dn_out)?;
                }
                prof.replay_overhead_ns += t_ro2.elapsed().as_nanos() as u64;
            }

            if can_fuse_next {
                trunk_already_run = true;
                have_la_mixed = want_next_la;
            } else {
                trunk_already_run = false;
                have_la_mixed = false;
            }
        }
        Ok((pass_stats, next_ple_ahead))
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
        self.wait_prewarm_if_pending();
        let _fast_guard = aegon_cpu::pool::FastCoreGuard::new();
        let _prewarm_guard = self.expert_cache.enter_foreground();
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

        let total_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);
        let t1_resident = self
            .expert_cache
            .slot_count()
            .saturating_sub(self.expert_cache.engine.cache.empty_slots().len());
        let t2_resident = self
            .expert_cache
            .ram_tier_stats()
            .map_or(0usize, |s| s.slots_occupied as usize);
        let prefill_la = self.lookahead_enabled
            && total_experts > 0
            && t1_resident.saturating_add(t2_resident).saturating_mul(20)
                < total_experts.saturating_mul(19);

        for v in &mut self.prefill_last_preds {
            v.clear();
        }
        let env_prefill_b: Option<usize> = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse().ok());
        let multi_pool = self.expert_cache.multi_pool_info();
        let b_choice = choose_prefill_batch_multi(
            cfg,
            &model.expert_names,
            !self.aux_hidden_layers.is_empty(),
            multi_pool.as_ref().map(|(c, _, m)| (c.as_slice(), m.as_slice())),
            self.expert_cache.slot_count(),
            env_prefill_b,
        );
        let prefill_b = b_choice.used;
        let requested_b = b_choice.requested;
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
        let replay_on = self.profile && prefill_replay_enabled();
        let mut prof = PrefillProf {
            enabled: self.profile,
            replay_on,
            tokens_total: tokens.len() as u64,
            ..Default::default()
        };
        let mut warm = PrefillProf {
            enabled: replay_on,
            ..Default::default()
        };
        let dsp_prof_on = self.profile && Self::prefill_prof_enable(&model);
        let t_prefill_wall = self.profile.then(Instant::now);
        let mut h_streams_b = vec![0.0f32; prefill_b * hc_hs];
        let mut aux_batch = vec![0.0f32; prefill_b * 128];
        let mut routes = vec![Qwen4RouteOut::default(); prefill_b];
        let mut final_mixed_b = if self.aux_final_slot.is_some() {
            vec![0.0f32; prefill_b * hs]
        } else {
            Vec::new()
        };

        let mut offset = 0usize;
        let mut ple_ahead = NgramAhead(None);
        while offset < tokens.len() {
            let rem = tokens.len() - offset;
            if rem < 4 {
                let t_tail = prof.enabled.then(Instant::now);
                for i in offset..tokens.len() {
                    let is_last = i + 1 == tokens.len();
                    let tok_pos = self.pos;
                    self.recording_prefill_preds = is_last;
                    let r = self.forward_token(tokens[i], is_last);
                    self.recording_prefill_preds = false;
                    if let Err(e) = r {
                        if dsp_prof_on {
                            let _ = Self::prefill_prof_read_clear(&model, true);
                        }
                        if let Some(sink) = aux_sink.as_deref_mut() {
                            sink.rollback(initial_pos);
                        }
                        return Err(e);
                    }
                    if stream_aux
                        && let Some(sink) = aux_sink.as_deref_mut()
                        && let Err(e) = self.emit_aux_sink_rows(sink, tok_pos, 1)
                    {
                        if dsp_prof_on {
                            let _ = Self::prefill_prof_read_clear(&model, true);
                        }
                        sink.rollback(initial_pos);
                        return Err(e);
                    }
                }
                if let Some(t) = t_tail {
                    prof.tail_ns += t.elapsed().as_nanos() as u64;
                }
                break;
            }

            let batch = rem.min(prefill_b);
            let chunk_toks = &tokens[offset..offset + batch];
            let next_off = offset + batch;
            let next_rem = tokens.len() - next_off;
            let next_chunk_toks = if next_rem >= 4 {
                Some(&tokens[next_off..next_off + next_rem.min(prefill_b)])
            } else {
                None
            };
            let is_last_chunk = offset + batch == tokens.len();
            let pos0 = self.pos;
            let need_h = is_last_chunk || self.aux_final_slot.is_some();

            match self.run_method16_chunk_prof(
                &model,
                chunk_toks,
                pos0,
                false,
                need_h,
                &mut h_streams_b,
                &mut aux_batch,
                &mut routes,
                None,
                ple_ahead,
                next_chunk_toks,
                prefill_la,
                &mut prof,
                &mut warm,
            ) {
                Ok((_, next_ple)) => {
                    ple_ahead = next_ple;
                }
                Err(e) => {
                    if dsp_prof_on {
                        let _ = Self::prefill_prof_read_clear(&model, true);
                    }
                    if let Some(sink) = aux_sink.as_deref_mut() {
                        sink.rollback(initial_pos);
                    }
                    return Err(e);
                }
            }
            prof.tokens_batched += batch as u64;

            if !self.aux_hidden_layers.is_empty() {
                let t_aux = prof.enabled.then(Instant::now);
                self.aux_tap_rows = batch;
                self.aux_tap_host_synced.set(false);
                if self.aux_final_slot.is_some() {
                    for t in 0..batch {
                        if let Err(e) = self.collapse_output_hc_single(
                            &model,
                            &h_streams_b[t * hc_hs..(t + 1) * hc_hs],
                            &mut final_mixed_b[t * hs..(t + 1) * hs],
                        ) {
                            if dsp_prof_on {
                                let _ = Self::prefill_prof_read_clear(&model, true);
                            }
                            if let Some(sink) = aux_sink.as_deref_mut() {
                                sink.rollback(initial_pos);
                            }
                            return Err(e);
                        }
                    }
                    if let Err(e) = self.write_final_aux_tap_rows(&final_mixed_b, batch) {
                        if dsp_prof_on {
                            let _ = Self::prefill_prof_read_clear(&model, true);
                        }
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
                    if dsp_prof_on {
                        let _ = Self::prefill_prof_read_clear(&model, true);
                    }
                    sink.rollback(initial_pos);
                    return Err(e);
                }
                if let Some(t) = t_aux {
                    prof.aux_tap_ns += t.elapsed().as_nanos() as u64;
                }
            }

            self.pos += batch;
            offset += batch;
            if self.profile {
                self.prof_tokens += batch as u64;
            }

            if is_last_chunk {
                let t_fl = prof.enabled.then(Instant::now);
                let last_base = (batch - 1) * hc_hs;
                self.h_streams
                    .copy_from_slice(&h_streams_b[last_base..last_base + hc_hs]);
                if let Err(e) = self.compute_final_logits(&model) {
                    if dsp_prof_on {
                        let _ = Self::prefill_prof_read_clear(&model, true);
                    }
                    if let Some(sink) = aux_sink.as_deref_mut() {
                        sink.rollback(initial_pos);
                    }
                    return Err(e);
                }
                if self.logits_hash_enabled {
                    self.logits_hash = logits_hash_fold(self.logits_hash, &self.logits);
                    self.logits_hash_steps += 1;
                }
                if let Some(t) = t_fl {
                    prof.final_logits_ns += t.elapsed().as_nanos() as u64;
                }
            }
        }

        if let Some(t) = t_prefill_wall {
            let total_wall = t.elapsed().as_nanos() as u64;
            prof.wall_ns = total_wall
                .saturating_sub(prof.replay_overhead_ns)
                .saturating_sub(warm.wall_ns);
        }
        if dsp_prof_on
            && let Some(dt) = Self::prefill_prof_read_clear(&model, true)
        {
            prof.add_dsp_ticks(dt);
        }

        let sa = self.expert_cache.stats();
        let pf_hits = sa.prefetch_hits - stats_before.prefetch_hits;
        let pf_wasted = sa.prefetch_wasted - stats_before.prefetch_wasted;
        let b_str = format_prefill_b(prefill_b, requested_b);
        if debug_moe_enabled() {
            let dh = sa.hits - stats_before.hits;
            let dm = sa.misses - stats_before.misses;
            let tot = (dh + dm).max(1);
            eprintln!(
                "[aegon-qwen4-moe] prefill tokens={} {b_str} batched=true uniq_hits={} uniq_misses={} hit_rate={:.1}% pf_hit={} pf_waste={} slots={}",
                tokens.len(),
                dh,
                dm,
                100.0 * (dh as f64) / (tot as f64),
                pf_hits,
                pf_wasted,
                self.expert_cache.slot_count()
            );
        }
        moe_prof::report("prefill");
        if self.profile {
            prof.print_summary(
                "normal",
                prefill_b,
                requested_b,
                pf_hits,
                pf_wasted,
                self.expert_cache.slot_count(),
            );
            if replay_on {
                warm.print_summary(
                    "warm",
                    prefill_b,
                    requested_b,
                    0,
                    0,
                    self.expert_cache.slot_count(),
                );
            }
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
