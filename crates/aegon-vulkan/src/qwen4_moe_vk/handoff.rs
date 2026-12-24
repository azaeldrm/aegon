//! Exporting and importing session state for the backend handoff.

use super::*;

const QWEN4_MOE_HANDOFF_ARCH: &str = "qwen4_moe";

#[inline]
fn encode_u32_pair_as_f32s(pair: [u32; 2]) -> [f32; 4] {
    [
        ((pair[0] >> 16) & 0xFFFF) as f32,
        (pair[0] & 0xFFFF) as f32,
        ((pair[1] >> 16) & 0xFFFF) as f32,
        (pair[1] & 0xFFFF) as f32,
    ]
}

fn decode_u32_pair_from_f32s(vals: &[f32]) -> Result<[u32; 2], String> {
    if vals.len() != 4 {
        return Err(format!(
            "handoff PLE prev_tokens len mismatch: expected 4 u16-in-f32 lanes, got {}",
            vals.len()
        ));
    }
    let mut halves = [0u32; 4];
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() || v < 0.0 || v > 65535.0 || v.fract() != 0.0 {
            return Err(format!(
                "handoff PLE prev_tokens lane {i} invalid u16 encoding: {v}"
            ));
        }
        halves[i] = v as u32;
    }
    Ok([
        (halves[0] << 16) | halves[1],
        (halves[2] << 16) | halves[3],
    ])
}

pub(super) struct VkBufGuard<'a> {
    pub(super) vk: &'a VkContext,
    buf: Option<VkBuf>,
}

impl<'a> VkBufGuard<'a> {
    pub(super) fn new(vk: &'a VkContext, buf: VkBuf) -> Self {
        Self { vk, buf: Some(buf) }
    }

    pub(super) fn get(&self) -> &VkBuf {
        self.buf.as_ref().unwrap()
    }
}

impl Drop for VkBufGuard<'_> {
    fn drop(&mut self) {
        if let Some(b) = self.buf.take() {
            if b.buffer != 0 {
                self.vk.free_buffer(b);
            }
        }
    }
}

impl Qwen4MoeVulkanSession {
    fn export_state_inner(&mut self, out: &mut HandoffState, as_q8: bool) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let vk = &self.model.vk;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if hd % 64 != 0 {
            return Err(format!(
                "Qwen4 MoE Vulkan KV handoff requires head_dim % 64 == 0, got {hd}"
            ));
        }
        let kv_dim = n_kv * hd;
        let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let pos = self.pos;
        let dst_cap = if as_q8 { pos } else { self.max_ctx };
        let has_ple = self.ple_state.is_some();
        let ple_hc_hs = cfg.hc_hidden_size();
        let ple_conv_len = self
            .ple_state
            .as_ref()
            .map(|p| p.state_len * ple_hc_hs)
            .unwrap_or(0);
        let total_slots = cfg.num_hidden_layers + usize::from(has_ple);

        out.arch.clear();
        out.arch.push_str(QWEN4_MOE_HANDOFF_ARCH);
        out.pos = pos;

        if out.layers.len() != total_slots {
            out.layers.clear();
            out.layers.reserve(total_slots);
            for l in 0..cfg.num_hidden_layers {
                if cfg.is_recurrent(l) {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; conv_len],
                        s: vec![0.0; s_len],
                    }));
                } else if as_q8 {
                    out.layers
                        .push(LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, dst_cap, false)));
                } else {
                    out.layers
                        .push(LayerState::Kv(KvLayerF16::new(n_kv, hd, dst_cap, false)));
                }
            }
            if has_ple {
                out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                    conv: vec![0.0; ple_conv_len],
                    s: vec![0.0; 4],
                }));
            }
        } else {
            for (l, slot) in out.layers[..cfg.num_hidden_layers].iter_mut().enumerate() {
                if cfg.is_recurrent(l) {
                    match slot {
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
                    }
                } else if as_q8 {
                    match slot {
                        LayerState::KvQ8(kv) => kv.reshape(n_kv, hd, dst_cap, false),
                        _ => *slot = LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, dst_cap, false)),
                    }
                } else {
                    match slot {
                        LayerState::Kv(kv) => kv.reshape(n_kv, hd, dst_cap, false),
                        _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, dst_cap, false)),
                    }
                }
            }
            if has_ple {
                let slot = &mut out.layers[cfg.num_hidden_layers];
                match slot {
                    LayerState::Recurrent(r) => {
                        r.conv.resize(ple_conv_len, 0.0);
                        r.s.resize(4, 0.0);
                    }
                    _ => {
                        *slot = LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; ple_conv_len],
                            s: vec![0.0; 4],
                        });
                    }
                }
            }
        }

        // Copy live 0..pos Q8_G32 KV sub-ranges from DEVICE_LOCAL kv_bufs into a single temporary
        // host-visible staging buffer in one GPU batch.
        let align16 = |x: usize| (x + 15) & !15;
        let live_q8_words = pos * (kv_dim / 4);
        let live_sc_words = pos * (kv_dim / 64);
        let live_q8_bytes = live_q8_words * 4;
        let live_sc_bytes = live_sc_words * 4;
        let off_kq = 0usize;
        let off_ks = align16(live_q8_bytes);
        let off_vq = align16(off_ks + live_sc_bytes);
        let off_vs = align16(off_vq + live_q8_bytes);
        let layer_stg_bytes = align16(off_vs + live_sc_bytes);

        let stg_guard = if pos > 0 && self.model.num_full_attn > 0 {
            let total_stg_bytes = (self.model.num_full_attn * layer_stg_bytes).max(256);
            let stg = VkBufGuard::new(vk, vk.alloc_buffer(total_stg_bytes, true)?);
            vk.begin_batch()?;
            for layer in &self.model.layers {
                if let VkQwen4Spec::FullAttn {
                    kv_buf_idx,
                    kv_k_q8,
                    kv_k_sc,
                    kv_v_q8,
                    kv_v_sc,
                    ..
                } = &layer.spec
                {
                    let kvb = &self.kv_bufs[*kv_buf_idx];
                    let base = *kv_buf_idx * layer_stg_bytes;
                    vk.cmd_copy(kvb, (*kv_k_q8 as usize) * 4, stg.get(), base + off_kq, live_q8_bytes);
                    vk.cmd_copy(kvb, (*kv_k_sc as usize) * 4, stg.get(), base + off_ks, live_sc_bytes);
                    vk.cmd_copy(kvb, (*kv_v_q8 as usize) * 4, stg.get(), base + off_vq, live_q8_bytes);
                    vk.cmd_copy(kvb, (*kv_v_sc as usize) * 4, stg.get(), base + off_vs, live_sc_bytes);
                }
            }
            vk.submit_and_wait()?;
            Some(stg)
        } else {
            None
        };

        enum ExportJob<'a> {
            KvHalf {
                q8: &'a [u32],
                sc: &'a [u32],
                dst: &'a mut [u16],
            },
            KvQ8Half {
                q8: &'a [u32],
                sc: &'a [u32],
                dst_q: &'a mut [u8],
                dst_sc: &'a mut [u16],
            },
            DeltaNet {
                conv_src: &'a [f32],
                s_src: &'a [f32],
                conv_dst: &'a mut [f32],
                s_dst: &'a mut [f32],
            },
        }

        let st_f32 = if self.model.state_total_f32 > 0 {
            unsafe {
                std::slice::from_raw_parts(
                    self.state_buf.mapped as *const f32,
                    self.model.state_total_f32,
                )
            }
        } else {
            &[]
        };

        let mut jobs: Vec<ExportJob<'_>> =
            Vec::with_capacity(cfg.num_hidden_layers + self.model.num_full_attn);

        for (layer, out_slot) in self
            .model
            .layers
            .iter()
            .zip(out.layers[..cfg.num_hidden_layers].iter_mut())
        {
            match (&layer.spec, out_slot) {
                (VkQwen4Spec::FullAttn { kv_buf_idx, .. }, LayerState::Kv(kv)) => {
                    if let Some(ref stg) = stg_guard {
                        let base_ptr =
                            unsafe { stg.get().mapped.add(*kv_buf_idx * layer_stg_bytes) };
                        let kq = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_kq) as *const u32,
                                live_q8_words,
                            )
                        };
                        let ks = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_ks) as *const u32,
                                live_sc_words,
                            )
                        };
                        let vq = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_vq) as *const u32,
                                live_q8_words,
                            )
                        };
                        let vs = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_vs) as *const u32,
                                live_sc_words,
                            )
                        };
                        jobs.push(ExportJob::KvHalf {
                            q8: kq,
                            sc: ks,
                            dst: &mut kv.k,
                        });
                        jobs.push(ExportJob::KvHalf {
                            q8: vq,
                            sc: vs,
                            dst: &mut kv.v,
                        });
                    }
                }
                (VkQwen4Spec::FullAttn { kv_buf_idx, .. }, LayerState::KvQ8(kv)) => {
                    if let Some(ref stg) = stg_guard {
                        let base_ptr =
                            unsafe { stg.get().mapped.add(*kv_buf_idx * layer_stg_bytes) };
                        let kq = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_kq) as *const u32,
                                live_q8_words,
                            )
                        };
                        let ks = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_ks) as *const u32,
                                live_sc_words,
                            )
                        };
                        let vq = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_vq) as *const u32,
                                live_q8_words,
                            )
                        };
                        let vs = unsafe {
                            std::slice::from_raw_parts(
                                base_ptr.add(off_vs) as *const u32,
                                live_sc_words,
                            )
                        };
                        jobs.push(ExportJob::KvQ8Half {
                            q8: kq,
                            sc: ks,
                            dst_q: &mut kv.k,
                            dst_sc: &mut kv.k_sc,
                        });
                        jobs.push(ExportJob::KvQ8Half {
                            q8: vq,
                            sc: vs,
                            dst_q: &mut kv.v,
                            dst_sc: &mut kv.v_sc,
                        });
                    }
                }
                (
                    VkQwen4Spec::DeltaNet {
                        state_conv_f32,
                        state_s_f32,
                        ..
                    },
                    LayerState::Recurrent(r),
                ) => {
                    let c0 = *state_conv_f32 as usize;
                    let s0 = *state_s_f32 as usize;
                    jobs.push(ExportJob::DeltaNet {
                        conv_src: &st_f32[c0..c0 + conv_len],
                        s_src: &st_f32[s0..s0 + s_len],
                        conv_dst: &mut r.conv,
                        s_dst: &mut r.s,
                    });
                }
                _ => unreachable!(),
            }
        }

        let run_job = |job: ExportJob<'_>| match job {
            ExportJob::KvHalf { q8, sc, dst } => {
                q8g32_to_f16_head_major(q8, sc, n_kv, hd, pos, false, dst_cap, false, 0..pos, dst);
            }
            ExportJob::KvQ8Half { q8, sc, dst_q, dst_sc } => {
                q8g32_slot_to_head_major(q8, sc, n_kv, hd, pos, false, dst_cap, false, 0..pos, dst_q, dst_sc);
            }
            ExportJob::DeltaNet {
                conv_src,
                s_src,
                conv_dst,
                s_dst,
            } => {
                conv_dst.copy_from_slice(conv_src);
                s_dst.copy_from_slice(s_src);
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
        drop(stg_guard);

        if let Some(ple) = &self.ple_state {
            let LayerState::Recurrent(r) = &mut out.layers[cfg.num_hidden_layers] else {
                unreachable!();
            };
            let st_len = ple.state_len;
            for i in 0..st_len {
                let src_row = (ple.ring_pos + i) % st_len;
                r.conv[i * ple_hc_hs..(i + 1) * ple_hc_hs]
                    .copy_from_slice(&ple.conv_hist[src_row * ple_hc_hs..(src_row + 1) * ple_hc_hs]);
            }
            r.s.copy_from_slice(&encode_u32_pair_as_f32s(ple.prev_tokens));
        }

        out.logits.clear();
        if self.logits_valid {
            out.logits.extend_from_slice(&self.logits);
        }
        Ok(())
    }
}

impl KvStateHandoff for Qwen4MoeVulkanSession {
    fn handoff_arch(&self) -> &'static str {
        QWEN4_MOE_HANDOFF_ARCH
    }

    fn accepts_q8_state(&self) -> bool {
        true
    }

    /// Export Qwen4 MoE Vulkan state into canonical [`HandoffState`]:
    /// - FullAttn layers (`kv_bufs[i]`, `DEVICE_LOCAL` Q8_G32 slot-major): copies live `0..pos`
    ///   sub-ranges into a temporary host-visible staging buffer in one GPU batch, then dequantizes
    ///   in parallel to canonical FP16 head-major `[n_kv][self.max_ctx][head_dim]`.
    /// - DeltaNet layers (`state_buf`, host-visible f32): direct bit-exact `memcpy` of
    ///   `conv_hist` (oldest-row-first) and `s_state` (`[n_v_heads][d_k][d_v]`).
    /// - PLE/Engram state (when `!cfg.ple_layers.is_empty()`): trailing state slot
    ///   `layers[num_hidden_layers]` holds linearized `conv_hist` (rotated so `ring_pos = 0`)
    ///   and exact u16-pair encoded `prev_tokens: [u32; 2]`.
    /// - Logits: copied when `logits_valid`, cleared otherwise.
    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        self.export_state_inner(out, false)
    }

    /// Direct `Q8_G32` head-major export (no dequantization; tightly sized to `pos` slots).
    fn export_state_q8(&mut self, out: &mut HandoffState) -> Result<bool, String> {
        self.export_state_inner(out, true)?;
        Ok(true)
    }

    /// Import canonical [`HandoffState`] into Qwen4 MoE Vulkan session.
    /// Validates all shapes before mutating any GPU or host state; on error the session is untouched.
    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let vk = &self.model.vk;
        if st.arch != QWEN4_MOE_HANDOFF_ARCH {
            return Err(format!(
                "handoff arch mismatch: expected {:?}, got {:?}",
                QWEN4_MOE_HANDOFF_ARCH, st.arch
            ));
        }
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if hd % 64 != 0 {
            return Err(format!(
                "Qwen4 MoE Vulkan KV handoff requires head_dim % 64 == 0, got {hd}"
            ));
        }
        if st.pos > self.max_ctx {
            return Err(format!(
                "handoff pos {} exceeds Vulkan session max_ctx {}",
                st.pos, self.max_ctx
            ));
        }
        let has_ple = self.ple_state.is_some();
        let expected_slots = cfg.num_hidden_layers + usize::from(has_ple);
        if st.layers.len() != expected_slots {
            return Err(format!(
                "handoff layer slot count mismatch: expected {expected_slots}, got {}",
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

        let kv_dim = n_kv * hd;
        let conv_len = (cfg.ssm_conv_kernel - 1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let pos = st.pos;

        let mut seen_fmt: Option<KvFormat> = None;
        for (l, (layer, ls)) in self
            .model
            .layers
            .iter()
            .zip(st.layers[..cfg.num_hidden_layers].iter())
            .enumerate()
        {
            match (&layer.spec, ls) {
                (VkQwen4Spec::FullAttn { .. }, LayerState::Kv(kv)) => {
                    if let Some(prev) = seen_fmt {
                        if prev != KvFormat::F16 {
                            return Err(format!(
                                "handoff layer {l}: mixed KV formats ({prev:?} vs F16)"
                            ));
                        }
                    } else {
                        seen_fmt = Some(KvFormat::F16);
                    }
                    if kv.n_kv != n_kv || kv.head_dim != hd {
                        return Err(format!(
                            "handoff layer {l}: kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                            kv.n_kv, kv.head_dim, n_kv, hd
                        ));
                    }
                    if kv.sliding {
                        return Err(format!(
                            "handoff layer {l}: Qwen4 MoE full-attention layer must be linear (sliding == false)"
                        ));
                    }
                    if pos > kv.cap {
                        return Err(format!(
                            "handoff layer {l}: pos {pos} exceeds kv.cap {}",
                            kv.cap
                        ));
                    }
                    let expected = kv.n_kv * kv.cap * kv.head_dim;
                    if kv.k.len() != expected || kv.v.len() != expected {
                        return Err(format!(
                            "handoff layer {l}: kv buffer len mismatch (k={}, v={}, expected={expected})",
                            kv.k.len(),
                            kv.v.len()
                        ));
                    }
                }
                (VkQwen4Spec::FullAttn { .. }, LayerState::KvQ8(kv)) => {
                    if let Some(prev) = seen_fmt {
                        if prev != KvFormat::Q8G32 {
                            return Err(format!(
                                "handoff layer {l}: mixed KV formats ({prev:?} vs Q8G32)"
                            ));
                        }
                    } else {
                        seen_fmt = Some(KvFormat::Q8G32);
                    }
                    if kv.n_kv != n_kv || kv.head_dim != hd {
                        return Err(format!(
                            "handoff layer {l}: kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                            kv.n_kv, kv.head_dim, n_kv, hd
                        ));
                    }
                    if kv.sliding {
                        return Err(format!(
                            "handoff layer {l}: Qwen4 MoE full-attention layer must be linear (sliding == false)"
                        ));
                    }
                    if pos > kv.cap {
                        return Err(format!(
                            "handoff layer {l}: pos {pos} exceeds kv.cap {}",
                            kv.cap
                        ));
                    }
                    let expected = kv.n_kv * kv.cap * kv.head_dim;
                    let expected_sc = expected / 32;
                    if kv.k.len() != expected
                        || kv.v.len() != expected
                        || kv.k_sc.len() != expected_sc
                        || kv.v_sc.len() != expected_sc
                    {
                        return Err(format!(
                            "handoff layer {l}: q8 kv buffer len mismatch (k={}, v={}, k_sc={}, v_sc={}, expected=({expected},{expected_sc}))",
                            kv.k.len(),
                            kv.v.len(),
                            kv.k_sc.len(),
                            kv.v_sc.len()
                        ));
                    }
                }
                (VkQwen4Spec::DeltaNet { .. }, LayerState::Recurrent(r)) => {
                    if r.conv.len() != conv_len || r.s.len() != s_len {
                        return Err(format!(
                            "handoff layer {l}: DeltaNet len mismatch (conv={}, s={}, expected conv={}, s={})",
                            r.conv.len(),
                            r.s.len(),
                            conv_len,
                            s_len
                        ));
                    }
                }
                (VkQwen4Spec::FullAttn { .. }, _) => {
                    return Err(format!(
                        "handoff layer {l}: expected LayerState::Kv or LayerState::KvQ8 for full attention"
                    ));
                }
                (VkQwen4Spec::DeltaNet { .. }, _) => {
                    return Err(format!(
                        "handoff layer {l}: expected LayerState::Recurrent for DeltaNet"
                    ));
                }
            }
        }

        let decoded_ple = if let Some(ple) = &self.ple_state {
            let LayerState::Recurrent(r) = &st.layers[cfg.num_hidden_layers] else {
                return Err("handoff PLE slot: expected LayerState::Recurrent".into());
            };
            let expected_conv = ple.state_len * cfg.hc_hidden_size();
            if r.conv.len() != expected_conv {
                return Err(format!(
                    "handoff PLE conv_hist len mismatch: got {}, expected {expected_conv}",
                    r.conv.len()
                ));
            }
            let prev_tokens = decode_u32_pair_from_f32s(&r.s)?;
            Some((prev_tokens, &r.conv[..]))
        } else {
            None
        };

        self.expert_cache.cancel_all_prefetches();

        let align16 = |x: usize| (x + 15) & !15;
        let live_q8_words = pos * (kv_dim / 4);
        let live_sc_words = pos * (kv_dim / 64);
        let live_q8_bytes = live_q8_words * 4;
        let live_sc_bytes = live_sc_words * 4;
        let off_kq = 0usize;
        let off_ks = align16(live_q8_bytes);
        let off_vq = align16(off_ks + live_sc_bytes);
        let off_vs = align16(off_vq + live_q8_bytes);
        let layer_stg_bytes = align16(off_vs + live_sc_bytes);

        let stg_guard = if pos > 0 && self.model.num_full_attn > 0 {
            let total_stg_bytes = (self.model.num_full_attn * layer_stg_bytes).max(256);
            let stg = VkBufGuard::new(vk, vk.alloc_buffer(total_stg_bytes, true)?);
            unsafe { ptr::write_bytes(stg.get().mapped, 0, total_stg_bytes) };
            Some(stg)
        } else {
            None
        };

        enum ImportJob<'a> {
            KvHalf {
                src: &'a [u16],
                src_cap: usize,
                q8: &'a mut [u32],
                sc: &'a mut [u32],
            },
            KvQ8Half {
                src_q: &'a [u8],
                src_sc: &'a [u16],
                src_cap: usize,
                q8: &'a mut [u32],
                sc: &'a mut [u32],
            },
            DeltaNet {
                conv_src: &'a [f32],
                s_src: &'a [f32],
                conv_dst: &'a mut [f32],
                s_dst: &'a mut [f32],
            },
        }

        let st_base = self.state_buf.mapped as *mut f32;
        let mut jobs: Vec<ImportJob<'_>> =
            Vec::with_capacity(cfg.num_hidden_layers + self.model.num_full_attn);

        for (layer, ls) in self
            .model
            .layers
            .iter()
            .zip(st.layers[..cfg.num_hidden_layers].iter())
        {
            match (&layer.spec, ls) {
                (VkQwen4Spec::FullAttn { kv_buf_idx, .. }, LayerState::Kv(kv)) => {
                    if let Some(ref stg) = stg_guard {
                        let base_ptr =
                            unsafe { stg.get().mapped.add(*kv_buf_idx * layer_stg_bytes) };
                        let kq = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_kq) as *mut u32,
                                live_q8_words,
                            )
                        };
                        let ks = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_ks) as *mut u32,
                                live_sc_words,
                            )
                        };
                        let vq = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_vq) as *mut u32,
                                live_q8_words,
                            )
                        };
                        let vs = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_vs) as *mut u32,
                                live_sc_words,
                            )
                        };
                        jobs.push(ImportJob::KvHalf {
                            src: &kv.k,
                            src_cap: kv.cap,
                            q8: kq,
                            sc: ks,
                        });
                        jobs.push(ImportJob::KvHalf {
                            src: &kv.v,
                            src_cap: kv.cap,
                            q8: vq,
                            sc: vs,
                        });
                    }
                }
                (VkQwen4Spec::FullAttn { kv_buf_idx, .. }, LayerState::KvQ8(kv)) => {
                    if let Some(ref stg) = stg_guard {
                        let base_ptr =
                            unsafe { stg.get().mapped.add(*kv_buf_idx * layer_stg_bytes) };
                        let kq = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_kq) as *mut u32,
                                live_q8_words,
                            )
                        };
                        let ks = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_ks) as *mut u32,
                                live_sc_words,
                            )
                        };
                        let vq = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_vq) as *mut u32,
                                live_q8_words,
                            )
                        };
                        let vs = unsafe {
                            std::slice::from_raw_parts_mut(
                                base_ptr.add(off_vs) as *mut u32,
                                live_sc_words,
                            )
                        };
                        jobs.push(ImportJob::KvQ8Half {
                            src_q: &kv.k,
                            src_sc: &kv.k_sc,
                            src_cap: kv.cap,
                            q8: kq,
                            sc: ks,
                        });
                        jobs.push(ImportJob::KvQ8Half {
                            src_q: &kv.v,
                            src_sc: &kv.v_sc,
                            src_cap: kv.cap,
                            q8: vq,
                            sc: vs,
                        });
                    }
                }
                (
                    VkQwen4Spec::DeltaNet {
                        state_conv_f32,
                        state_s_f32,
                        ..
                    },
                    LayerState::Recurrent(r),
                ) => {
                    let conv_dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            st_base.add(*state_conv_f32 as usize),
                            conv_len,
                        )
                    };
                    let s_dst = unsafe {
                        std::slice::from_raw_parts_mut(st_base.add(*state_s_f32 as usize), s_len)
                    };
                    jobs.push(ImportJob::DeltaNet {
                        conv_src: &r.conv,
                        s_src: &r.s,
                        conv_dst,
                        s_dst,
                    });
                }
                _ => unreachable!(),
            }
        }

        let run_job = |job: ImportJob<'_>| match job {
            ImportJob::KvHalf {
                src,
                src_cap,
                q8,
                sc,
            } => {
                f16_head_major_to_q8g32(src, n_kv, hd, src_cap, false, pos, false, 0..pos, q8, sc);
            }
            ImportJob::KvQ8Half {
                src_q,
                src_sc,
                src_cap,
                q8,
                sc,
            } => {
                q8g32_head_to_slot_major(src_q, src_sc, n_kv, hd, src_cap, false, pos, false, 0..pos, q8, sc);
            }
            ImportJob::DeltaNet {
                conv_src,
                s_src,
                conv_dst,
                s_dst,
            } => {
                conv_dst.copy_from_slice(conv_src);
                s_dst.copy_from_slice(s_src);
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

        if let Some(ref stg) = stg_guard {
            vk.begin_batch()?;
            for layer in &self.model.layers {
                if let VkQwen4Spec::FullAttn {
                    kv_buf_idx,
                    kv_k_q8,
                    kv_k_sc,
                    kv_v_q8,
                    kv_v_sc,
                    ..
                } = &layer.spec
                {
                    let kvb = &self.kv_bufs[*kv_buf_idx];
                    let base = *kv_buf_idx * layer_stg_bytes;
                    vk.cmd_copy(stg.get(), base + off_kq, kvb, (*kv_k_q8 as usize) * 4, live_q8_bytes);
                    vk.cmd_copy(stg.get(), base + off_ks, kvb, (*kv_k_sc as usize) * 4, live_sc_bytes);
                    vk.cmd_copy(stg.get(), base + off_vq, kvb, (*kv_v_q8 as usize) * 4, live_q8_bytes);
                    vk.cmd_copy(stg.get(), base + off_vs, kvb, (*kv_v_sc as usize) * 4, live_sc_bytes);
                }
            }
            vk.submit_and_wait()?;
        }
        drop(stg_guard);

        if let (Some(ple), Some((prev_tokens, conv_lin))) = (&mut self.ple_state, decoded_ple) {
            ple.prev_tokens = prev_tokens;
            ple.ring_pos = 0;
            ple.conv_hist.copy_from_slice(conv_lin);
        }

        self.pos = pos;
        self.verify_ple_snaps_valid = false;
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
