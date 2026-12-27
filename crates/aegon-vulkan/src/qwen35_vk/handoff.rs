use super::*;

impl Qwen35VulkanSession {
    pub fn read_live_state_and_kv(
        &mut self,
        out_bytes: &mut Vec<u8>,
    ) -> Result<Vec<LayerBufferSlice>, String> {
        let cfg = &self.model.cfg;
        let pos = self.pos;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q8_live_bytes = pos * kv_dim;
        let sc_live_bytes = pos * (kv_dim / 32) * 2;
        let conv_bytes = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim() * 4;
        let s_bytes = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim() * 4;
        let sc_conv_bytes = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size * 4);
        let state_bytes = self.model.state_total_f32 * 4;

        let mut slices = Vec::with_capacity(cfg.num_hidden_layers * 4);
        let mut cursor = 0usize;
        let state_dst_base = 0usize;
        if state_bytes > 0 {
            cursor += state_bytes;
        }
        let mut kv_copies: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (l, layer) in self.model.layers.iter().enumerate() {
            match &layer.spec {
                VkLayerSpec::FullAttn { kv_buf_idx, .. } => {
                    if pos > 0 {
                        let pairs = [
                            ("kv_k_q8", self.kv_k_q8 as usize * 4, q8_live_bytes, StateElemKind::I8),
                            ("kv_k_sc", self.kv_k_sc as usize * 4, sc_live_bytes, StateElemKind::F16),
                            ("kv_v_q8", self.kv_v_q8 as usize * 4, q8_live_bytes, StateElemKind::I8),
                            ("kv_v_sc", self.kv_v_sc as usize * 4, sc_live_bytes, StateElemKind::F16),
                        ];
                        for (kind, src_off, len, elem_kind) in pairs {
                            if len > 0 {
                                let dst_off = cursor;
                                cursor += len;
                                kv_copies.push((*kv_buf_idx, src_off, dst_off, len));
                                slices.push(LayerBufferSlice {
                                    layer: l,
                                    kind,
                                    byte_offset: dst_off,
                                    byte_len: len,
                                    elem_kind,
                                });
                            }
                        }
                    }
                }
                VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. } => {
                    if conv_bytes > 0 {
                        slices.push(LayerBufferSlice {
                            layer: l,
                            kind: "dn_conv",
                            byte_offset: state_dst_base + (*state_conv_f32 as usize) * 4,
                            byte_len: conv_bytes,
                            elem_kind: StateElemKind::F32,
                        });
                    }
                    if s_bytes > 0 {
                        slices.push(LayerBufferSlice {
                            layer: l,
                            kind: "dn_s",
                            byte_offset: state_dst_base + (*state_s_f32 as usize) * 4,
                            byte_len: s_bytes,
                            elem_kind: StateElemKind::F32,
                        });
                    }
                }
                VkLayerSpec::ShortConv { state_conv_f32, .. } => {
                    if sc_conv_bytes > 0 {
                        slices.push(LayerBufferSlice {
                            layer: l,
                            kind: "sc_conv",
                            byte_offset: state_dst_base + (*state_conv_f32 as usize) * 4,
                            byte_len: sc_conv_bytes,
                            elem_kind: StateElemKind::F32,
                        });
                    }
                }
            }
        }

        out_bytes.resize(cursor, 0);
        if cursor == 0 {
            return Ok(slices);
        }

        self.ensure_handoff_staging(cursor.max(256))?;
        let staging = self.handoff_staging.as_ref().unwrap();
        let vk = &self.model.vk;
        vk.begin_batch()?;
        if state_bytes > 0
            && let Some(sb) = &self.state_buf
        {
            vk.cmd_copy(sb, 0, &staging.buf, state_dst_base, state_bytes);
        }
        for &(kv_buf_idx, src_off, dst_off, len) in &kv_copies {
            vk.cmd_copy(&self.kv_bufs[kv_buf_idx], src_off, &staging.buf, dst_off, len);
        }
        vk.submit_and_wait()?;
        vk.invalidate_host_buf(staging, 0, cursor)?;
        unsafe {
            ptr::copy_nonoverlapping(staging.buf.mapped, out_bytes.as_mut_ptr(), cursor);
        }
        Ok(slices)
    }

    fn ensure_handoff_staging(&mut self, bytes: usize) -> Result<(), String> {
        if self.handoff_staging.as_ref().is_some_and(|b| b.buf.size >= bytes) {
            return Ok(());
        }
        let alloc_bytes = if let Some(old) = self.handoff_staging.take() {
            let grown = bytes.max(old.buf.size.saturating_mul(2));
            self.model.vk.free_host_buffer(old);
            grown
        } else {
            bytes.saturating_add(bytes / 2).max(bytes)
        };
        let buf = self.model.vk.alloc_host_cached_buffer(alloc_bytes)?;
        self.handoff_staging = Some(buf);
        Ok(())
    }
}

fn validate_qwen35_handoff(
    cfg: &Qwen35Config,
    max_ctx: usize,
    st: &HandoffState,
) -> Result<(), String> {
    if st.arch != "qwen35" {
        return Err(format!("handoff arch mismatch: expected \"qwen35\", got {:?}", st.arch));
    }
    if st.pos > max_ctx {
        return Err(format!("handoff pos {} exceeds session max_ctx {}", st.pos, max_ctx));
    }
    if (st.pos as i64) + st.rope_delta < 0 {
        return Err(format!("handoff pos {} + rope_delta {} is negative", st.pos, st.rope_delta));
    }
    if !cfg.head_dim.is_multiple_of(64) {
        return Err(format!("Qwen3.5 KV handoff requires head_dim % 64 == 0, got {}", cfg.head_dim));
    }
    if st.layers.len() != cfg.num_hidden_layers {
        return Err(format!(
            "handoff layer count mismatch: expected {}, got {}",
            cfg.num_hidden_layers,
            st.layers.len()
        ));
    }
    if !st.logits.is_empty() && st.logits.len() != cfg.vocab_size {
        return Err(format!(
            "handoff logits len mismatch: expected 0 or {}, got {}",
            cfg.vocab_size,
            st.logits.len()
        ));
    }
    let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim();
    let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
    let sc_conv_len = cfg
        .conv_mix
        .as_ref()
        .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
    let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
    for (l, ls) in st.layers.iter().enumerate() {
        match cfg.layer_kind(l) {
            DenseLayerKind::FullAttn => {
                let LayerState::Kv(kv) = ls else {
                    return Err(format!("handoff layer {l}: expected LayerState::Kv for full attention"));
                };
                let expected = kv.n_kv * kv.cap * kv.head_dim;
                if kv.k.len() != expected || kv.v.len() != expected {
                    return Err(format!(
                        "handoff layer {l}: kv buffer len mismatch (k={}, v={}, expected={expected})",
                        kv.k.len(),
                        kv.v.len()
                    ));
                }
                if kv.n_kv != cfg.num_key_value_heads || kv.head_dim != cfg.head_dim {
                    return Err(format!(
                        "handoff layer {l}: kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                        kv.n_kv, kv.head_dim, cfg.num_key_value_heads, cfg.head_dim
                    ));
                }
                if kv.sliding {
                    return Err(format!("handoff layer {l}: Qwen3.5 full-attention layer must be linear (sliding == false)"));
                }
                if st.pos > kv.cap {
                    return Err(format!("handoff layer {l}: pos {} exceeds kv.cap {}", st.pos, kv.cap));
                }
            }
            DenseLayerKind::SlidingAttn => {
                let LayerState::Kv(kv) = ls else {
                    return Err(format!("handoff layer {l}: expected LayerState::Kv for sliding attention"));
                };
                let expected = kv.n_kv * kv.cap * kv.head_dim;
                if kv.k.len() != expected || kv.v.len() != expected {
                    return Err(format!(
                        "handoff layer {l}: sliding kv buffer len mismatch (k={}, v={}, expected={expected})",
                        kv.k.len(),
                        kv.v.len()
                    ));
                }
                let cap_ok = if kv.sliding { kv.cap >= sw } else { st.pos <= kv.cap };
                if kv.n_kv != cfg.num_key_value_heads || kv.head_dim != cfg.head_dim || !cap_ok {
                    return Err(format!(
                        "handoff layer {l}: incompatible sliding KV metadata (n_kv={} hd={} cap={} sliding={} sw={sw})",
                        kv.n_kv, kv.head_dim, kv.cap, kv.sliding
                    ));
                }
            }
            DenseLayerKind::DeltaNet => {
                let LayerState::Recurrent(r) = ls else {
                    return Err(format!("handoff layer {l}: expected LayerState::Recurrent for DeltaNet"));
                };
                if r.conv.len() != conv_len || r.s.len() != s_len {
                    return Err(format!(
                        "handoff layer {l}: DeltaNet state len mismatch (conv={}, s={}, expected conv={conv_len}, s={s_len})",
                        r.conv.len(),
                        r.s.len()
                    ));
                }
            }
            DenseLayerKind::ShortConv => {
                let LayerState::Recurrent(r) = ls else {
                    return Err(format!("handoff layer {l}: expected LayerState::Recurrent for ShortConv"));
                };
                if r.conv.len() != sc_conv_len || !r.s.is_empty() {
                    return Err(format!(
                        "handoff layer {l}: ShortConv state len mismatch (conv={} expected {sc_conv_len}, s={})",
                        r.conv.len(),
                        r.s.len()
                    ));
                }
            }
        }
    }
    Ok(())
}

impl KvStateHandoff for Qwen35VulkanSession {
    fn handoff_arch(&self) -> &'static str {
        "qwen35"
    }

    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if !hd.is_multiple_of(64) {
            return Err(format!("Qwen3.5 KV handoff requires head_dim % 64 == 0, got {hd}"));
        }
        let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let sc_conv_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let src_cap = self.max_ctx;
        let kv_q8_words = self.kv_q8_words;
        let kv_sc_words = self.kv_sc_words;
        let pos = self.pos;

        out.arch.clear();
        out.arch.push_str("qwen35");
        out.pos = pos;
        out.rope_delta = self.rope_delta;

        if out.layers.len() != cfg.num_hidden_layers {
            out.layers.clear();
            out.layers.reserve(cfg.num_hidden_layers);
            for l in 0..cfg.num_hidden_layers {
                match cfg.layer_kind(l) {
                    DenseLayerKind::FullAttn => {
                        out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, src_cap, false)));
                    }
                    DenseLayerKind::SlidingAttn => {
                        out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, sw, true)));
                    }
                    DenseLayerKind::DeltaNet => {
                        out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; conv_len],
                            s: vec![0.0; s_len],
                        }));
                    }
                    DenseLayerKind::ShortConv => {
                        out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; sc_conv_len],
                            s: Vec::new(),
                        }));
                    }
                }
            }
        } else {
            for (l, slot) in out.layers.iter_mut().enumerate() {
                match cfg.layer_kind(l) {
                    DenseLayerKind::FullAttn => match slot {
                        LayerState::Kv(kv) => kv.reshape(n_kv, hd, src_cap, false),
                        _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, src_cap, false)),
                    },
                    DenseLayerKind::SlidingAttn => match slot {
                        LayerState::Kv(kv) => kv.reshape(n_kv, hd, sw, true),
                        _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, sw, true)),
                    },
                    DenseLayerKind::DeltaNet => match slot {
                        LayerState::Recurrent(r) => {
                            r.conv.resize(conv_len, 0.0);
                            r.s.resize(s_len, 0.0);
                        }
                        _ => {
                            *slot = LayerState::Recurrent(RecurrentLayerState {
                                conv: vec![0.0; conv_len],
                                s: vec![0.0; s_len],
                            });
                        }
                    },
                    DenseLayerKind::ShortConv => match slot {
                        LayerState::Recurrent(r) => {
                            r.conv.resize(sc_conv_len, 0.0);
                            r.s.clear();
                        }
                        _ => {
                            *slot = LayerState::Recurrent(RecurrentLayerState {
                                conv: vec![0.0; sc_conv_len],
                                s: Vec::new(),
                            });
                        }
                    },
                }
            }
        }

        enum ExportJob<'a> {
            KvHalf {
                q8: &'a [u32],
                sc: &'a [u32],
                dst: &'a mut [u16],
                dst_cap: usize,
                dst_sliding: bool,
                live: std::ops::Range<usize>,
            },
            Recurrent {
                conv_src: &'a [f32],
                s_src: &'a [f32],
                conv_dst: &'a mut [f32],
                s_dst: &'a mut [f32],
            },
        }

        let num_hidden_layers = cfg.num_hidden_layers;
        let need_stage = !self.model.vk.is_uma;
        let state_bytes = self.model.state_total_f32 * 4;
        let kv_bytes = self.kv_buf_u32 * 4;
        let kv_stage_count = if pos > 0 { self.kv_bufs.len() } else { 0 };
        let total_stage = state_bytes + kv_stage_count * kv_bytes;
        if need_stage && total_stage > 0 {
            self.ensure_handoff_staging(total_stage.max(256))?;
            let staging = self.handoff_staging.as_ref().unwrap();
            let vk = &self.model.vk;
            vk.begin_batch()?;
            if let Some(sb) = &self.state_buf {
                vk.cmd_copy(sb, 0, &staging.buf, 0, state_bytes);
            }
            for i in 0..kv_stage_count {
                vk.cmd_copy(&self.kv_bufs[i], 0, &staging.buf, state_bytes + i * kv_bytes, kv_bytes);
            }
            vk.submit_and_wait()?;
            vk.invalidate_host_buf(staging, 0, total_stage)?;
        }
        let st_f32: &[f32] = if state_bytes > 0 {
            unsafe {
                let ptr = if need_stage {
                    self.handoff_staging.as_ref().unwrap().buf.mapped as *const f32
                } else {
                    self.state_buf.as_ref().unwrap().mapped as *const f32
                };
                std::slice::from_raw_parts(ptr, self.model.state_total_f32)
            }
        } else {
            &[]
        };
        let mut jobs: Vec<ExportJob<'_>> = Vec::with_capacity(num_hidden_layers + self.model.num_kv_bufs);

        for (layer, out_slot) in self.model.layers.iter().zip(out.layers.iter_mut()) {
            match (&layer.spec, out_slot) {
                (
                    VkLayerSpec::FullAttn { kv_buf_idx, .. },
                    LayerState::Kv(kv),
                ) => {
                    if pos > 0 {
                        let raw = unsafe {
                            let ptr = if need_stage {
                                self.handoff_staging
                                    .as_ref()
                                    .unwrap()
                                    .buf
                                    .mapped
                                    .add(state_bytes + (*kv_buf_idx) * kv_bytes) as *const u32
                            } else {
                                self.kv_bufs[*kv_buf_idx].mapped as *const u32
                            };
                            std::slice::from_raw_parts(ptr, self.kv_buf_u32)
                        };
                        let (kq, ks) = (self.kv_k_q8 as usize, self.kv_k_sc as usize);
                        let (vq, vs) = (self.kv_v_q8 as usize, self.kv_v_sc as usize);
                        let live = kv.live_range(pos);
                        let kv_cap = kv.cap;
                        let kv_sliding = kv.sliding;
                        jobs.push(ExportJob::KvHalf {
                            q8: &raw[kq..kq + kv_q8_words],
                            sc: &raw[ks..ks + kv_sc_words],
                            dst: &mut kv.k,
                            dst_cap: kv_cap,
                            dst_sliding: kv_sliding,
                            live: live.clone(),
                        });
                        jobs.push(ExportJob::KvHalf {
                            q8: &raw[vq..vq + kv_q8_words],
                            sc: &raw[vs..vs + kv_sc_words],
                            dst: &mut kv.v,
                            dst_cap: kv_cap,
                            dst_sliding: kv_sliding,
                            live,
                        });
                    }
                }
                (
                    VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    let s0 = *state_s_f32 as usize;
                    jobs.push(ExportJob::Recurrent {
                        conv_src: &st_f32[c0..c0 + conv_len],
                        s_src: &st_f32[s0..s0 + s_len],
                        conv_dst: &mut r.conv,
                        s_dst: &mut r.s,
                    });
                }
                (
                    VkLayerSpec::ShortConv { state_conv_f32, .. },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    jobs.push(ExportJob::Recurrent {
                        conv_src: &st_f32[c0..c0 + sc_conv_len],
                        s_src: &[],
                        conv_dst: &mut r.conv,
                        s_dst: &mut r.s,
                    });
                }
                _ => unreachable!(),
            }
        }

        let run_job = |job: ExportJob<'_>| match job {
            ExportJob::KvHalf { q8, sc, dst, dst_cap, dst_sliding, live } => {
                q8g32_to_f16_head_major(q8, sc, n_kv, hd, src_cap, false, dst_cap, dst_sliding, live, dst);
            }
            ExportJob::Recurrent { conv_src, s_src, conv_dst, s_dst } => {
                conv_dst.copy_from_slice(conv_src);
                if !s_src.is_empty() {
                    s_dst.copy_from_slice(s_src);
                }
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(jobs.len().max(1));
        if n_threads <= 1 {
            for job in jobs {
                run_job(job);
            }
        } else {
            let queue = Mutex::new(jobs);
            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| {
                        while let Some(job) = queue.lock().unwrap().pop() {
                            run_job(job);
                        }
                    });
                }
            });
        }

        if self.logits_valid {
            out.logits.resize(self.logits.len(), 0.0);
            out.logits.copy_from_slice(&self.logits);
        } else {
            out.logits.clear();
        }
        Ok(())
    }

    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        validate_qwen35_handoff(cfg, self.max_ctx, st)?;

        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let sc_conv_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
        let dst_cap = self.max_ctx;
        let kv_q8_words = self.kv_q8_words;
        let kv_sc_words = self.kv_sc_words;
        let pos = st.pos;

        enum ImportJob<'a> {
            KvHalf {
                src: &'a [u16],
                src_cap: usize,
                src_sliding: bool,
                live: std::ops::Range<usize>,
                q8: &'a mut [u32],
                sc: &'a mut [u32],
            },
            Recurrent {
                conv_src: &'a [f32],
                s_src: &'a [f32],
                conv_dst: &'a mut [f32],
                s_dst: &'a mut [f32],
            },
        }

        let num_hidden_layers = cfg.num_hidden_layers;
        let need_stage = !self.model.vk.is_uma;
        let state_bytes = self.model.state_total_f32 * 4;
        let kv_bytes = self.kv_buf_u32 * 4;
        let kv_stage_count = if pos > 0 { self.kv_bufs.len() } else { 0 };
        let total_stage = state_bytes + kv_stage_count * kv_bytes;
        if need_stage && total_stage > 0 {
            self.ensure_handoff_staging(total_stage.max(256))?;
        }
        let stage_base: *mut u8 = if need_stage && total_stage > 0 {
            self.handoff_staging.as_ref().unwrap().buf.mapped
        } else {
            ptr::null_mut()
        };
        let mut st_rest: &mut [f32] = if state_bytes > 0 {
            unsafe {
                let ptr = if need_stage {
                    stage_base as *mut f32
                } else {
                    self.state_buf.as_ref().unwrap().mapped as *mut f32
                };
                std::slice::from_raw_parts_mut(ptr, self.model.state_total_f32)
            }
        } else {
            &mut []
        };
        let mut st_cursor = 0usize;
        let mut kv_idx_cur = 0usize;
        let mut kv_iter = self.kv_bufs.iter_mut();
        let mut jobs: Vec<ImportJob<'_>> = Vec::with_capacity(num_hidden_layers + self.model.num_kv_bufs);

        for (layer, in_slot) in self.model.layers.iter().zip(st.layers.iter()) {
            match (&layer.spec, in_slot) {
                (
                    VkLayerSpec::FullAttn { .. },
                    LayerState::Kv(kv),
                ) => {
                    let kb = kv_iter.next().expect("kv_bufs length matches FullAttn layer count");
                    let this_kv_idx = kv_idx_cur;
                    kv_idx_cur += 1;
                    debug_assert_eq!(self.kv_k_q8 as usize, 0);
                    debug_assert_eq!(self.kv_k_sc as usize, kv_q8_words);
                    debug_assert_eq!(self.kv_v_q8 as usize, kv_q8_words + kv_sc_words);
                    debug_assert_eq!(self.kv_v_sc as usize, 2 * kv_q8_words + kv_sc_words);
                    if pos > 0 {
                        let raw = unsafe {
                            let ptr = if need_stage {
                                stage_base.add(state_bytes + this_kv_idx * kv_bytes) as *mut u32
                            } else {
                                kb.mapped as *mut u32
                            };
                            std::slice::from_raw_parts_mut(ptr, self.kv_buf_u32)
                        };
                        let (k_q8, r1) = raw.split_at_mut(kv_q8_words);
                        let (k_sc, r2) = r1.split_at_mut(kv_sc_words);
                        let (v_q8, v_sc) = r2.split_at_mut(kv_q8_words);
                        let live = kv.live_range(pos);
                        jobs.push(ImportJob::KvHalf {
                            src: &kv.k,
                            src_cap: kv.cap,
                            src_sliding: kv.sliding,
                            live: live.clone(),
                            q8: k_q8,
                            sc: k_sc,
                        });
                        jobs.push(ImportJob::KvHalf {
                            src: &kv.v,
                            src_cap: kv.cap,
                            src_sliding: kv.sliding,
                            live,
                            q8: v_q8,
                            sc: &mut v_sc[..kv_sc_words],
                        });
                    }
                }
                (
                    VkLayerSpec::DeltaNet { state_conv_f32, state_s_f32, .. },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    let s0 = *state_s_f32 as usize;
                    debug_assert!(c0 >= st_cursor && s0 >= c0 + conv_len);
                    let (_, after_pad1) = st_rest.split_at_mut(c0 - st_cursor);
                    let (conv_dst, after_conv) = after_pad1.split_at_mut(conv_len);
                    let (_, after_pad2) = after_conv.split_at_mut(s0 - (c0 + conv_len));
                    let (s_dst, tail) = after_pad2.split_at_mut(s_len);
                    st_rest = tail;
                    st_cursor = s0 + s_len;
                    jobs.push(ImportJob::Recurrent {
                        conv_src: &r.conv,
                        s_src: &r.s,
                        conv_dst,
                        s_dst,
                    });
                }
                (
                    VkLayerSpec::ShortConv { state_conv_f32, .. },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    debug_assert!(c0 >= st_cursor);
                    let (_, after_pad1) = st_rest.split_at_mut(c0 - st_cursor);
                    let (conv_dst, tail) = after_pad1.split_at_mut(sc_conv_len);
                    st_rest = tail;
                    st_cursor = c0 + sc_conv_len;
                    jobs.push(ImportJob::Recurrent {
                        conv_src: &r.conv,
                        s_src: &[],
                        conv_dst,
                        s_dst: &mut [],
                    });
                }
                _ => unreachable!(),
            }
        }

        let run_job = |job: ImportJob<'_>| match job {
            ImportJob::KvHalf { src, src_cap, src_sliding, live, q8, sc } => {
                f16_head_major_to_q8g32(src, n_kv, hd, src_cap, src_sliding, dst_cap, false, live, q8, sc);
            }
            ImportJob::Recurrent { conv_src, s_src, conv_dst, s_dst } => {
                conv_dst.copy_from_slice(conv_src);
                if !s_src.is_empty() {
                    s_dst.copy_from_slice(s_src);
                }
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(jobs.len().max(1));
        if n_threads <= 1 {
            for job in jobs {
                run_job(job);
            }
        } else {
            let queue = Mutex::new(jobs);
            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| {
                        while let Some(job) = queue.lock().unwrap().pop() {
                            run_job(job);
                        }
                    });
                }
            });
        }

        if need_stage && total_stage > 0 {
            let staging = self.handoff_staging.as_ref().unwrap();
            let vk = &self.model.vk;
            vk.flush_host_buf(staging, 0, total_stage)?;
            vk.begin_batch()?;
            if let Some(sb) = &self.state_buf {
                vk.cmd_copy(&staging.buf, 0, sb, 0, state_bytes);
            }
            for i in 0..kv_stage_count {
                vk.cmd_copy(&staging.buf, state_bytes + i * kv_bytes, &self.kv_bufs[i], 0, kv_bytes);
            }
            vk.submit_and_wait()?;
        }

        self.pos = pos;
        self.rope_delta = st.rope_delta;
        self.verify_pending_batch = 0;
        if st.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        }
        Ok(())
    }

}
