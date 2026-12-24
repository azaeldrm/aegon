//! Handoff state: importing and exporting K/V and recurrent state as bytes.

use super::*;

/// Canonical [`HandoffState::arch`] tag for Qwen4-35B-A3B MoE (+ Engram PLE).
pub const QWEN4_MOE_HANDOFF_ARCH: &str = "qwen4_moe";

/// Per-layer byte offsets inside Hexagon's persistent `state_ptr` rpcmem buffer.
///
/// Native Hexagon layouts for Qwen4 MoE (`dsp/aegon_dsp/aegon_dsp_skel.c` & `qwen4_moe_async.inc`):
/// - `DeltaNet`: `conv_hist` is `[(ssm_conv_kernel - 1) * qkv_dim]` f32 oldest-row-first;
///   `s_state` is `[ssm_num_v_heads * d_k * d_v]` f32 row-major `[h][d_k][d_v]`.
/// - `FullAttn`: `K` and `V` are **FP32 slot-major** `[kv_capacity][n_kv][head_dim]`
///   (`kv_is_fp16 == 0u`, non-sliding linear slots `0..pos`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4MoeHexLayerOff {
    FullAttn { k_off: usize, v_off: usize },
    DeltaNet { conv_off: usize, s_off: usize },
}

/// Exact byte layout of Hexagon's persistent Qwen4 MoE rpcmem state buffer (`state_ptr`)
/// plus optional host-side PLE/Engram state dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4MoeHexStateLayout {
    pub vocab_size: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub kv_capacity: usize,
    /// `KvFormat::F16` = legacy FP32 slot-major KV; `KvFormat::Q8G32` = head-major `Q8_G32` KV.
    pub format: KvFormat,
    pub conv_len: usize,
    pub s_len: usize,
    pub has_ple: bool,
    pub ple_hc_hs: usize,
    pub ple_state_len: usize,
    pub ple_dilation: usize,
    pub layers: Vec<Qwen4MoeHexLayerOff>,
    pub total_bytes: usize,
}

impl Qwen4MoeHexStateLayout {
    pub fn from_config_with_format(
        cfg: &Qwen4MoeConfig,
        kv_capacity: usize,
        format: KvFormat,
    ) -> Self {
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let conv_len = (cfg.ssm_conv_kernel - 1) * qkv_dim;
        let s_len = cfg.ssm_num_v_heads * d_k * d_v;

        let mut st_cursor = 0u64;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_recurrent(l) {
                let conv_bytes = (conv_len * 4) as u64;
                let s_bytes = (s_len * 4) as u64;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let conv_off = st_cursor as usize;
                st_cursor += conv_bytes;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let s_off = st_cursor as usize;
                st_cursor += s_bytes;
                layers.push(Qwen4MoeHexLayerOff::DeltaNet { conv_off, s_off });
            } else {
                let bytes = hex_kv_tensor_bytes(format, true, n_kv, kv_capacity, hd) as u64;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let k_off = st_cursor as usize;
                st_cursor += bytes;
                st_cursor = align_up(st_cursor, DATA_ALIGN);
                let v_off = st_cursor as usize;
                st_cursor += bytes;
                layers.push(Qwen4MoeHexLayerOff::FullAttn { k_off, v_off });
            }
        }
        let has_ple = !cfg.ple_layers.is_empty();
        let ple_dilation = if has_ple { cfg.ple_ngram_size } else { 0 };
        let ple_state_len = if has_ple {
            (cfg.ple_conv_kernel - 1) * ple_dilation
        } else {
            0
        };
        Self {
            vocab_size: cfg.vocab_size,
            n_kv,
            head_dim: hd,
            kv_capacity,
            format,
            conv_len,
            s_len,
            has_ple,
            ple_hc_hs: cfg.hc_hidden_size(),
            ple_state_len,
            ple_dilation,
            layers,
            total_bytes: align_up(st_cursor, 4096) as usize,
        }
    }

    pub fn from_config(cfg: &Qwen4MoeConfig, kv_capacity: usize) -> Self {
        Self::from_config_with_format(cfg, kv_capacity, KvFormat::F16)
    }

    /// Bytes for one K or V tensor (FP32 slot-major in legacy `fp` mode, head-major `Q8_G32` in `q8` mode).
    #[inline]
    pub fn kv_tensor_bytes(&self) -> usize {
        hex_kv_tensor_bytes(self.format, true, self.n_kv, self.kv_capacity, self.head_dim)
    }

    /// Expected `HandoffState::layers.len()` (`num_hidden_layers`, plus 1 trailing PLE slot when `has_ple`).
    #[inline]
    pub fn expected_handoff_slots(&self) -> usize {
        self.layers.len() + usize::from(self.has_ple)
    }
}

#[inline]
fn copy_f32_to_le_bytes(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), src.len() * 4);
    #[cfg(target_endian = "little")]
    {
        let src_bytes = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, dst.len()) };
        dst.copy_from_slice(src_bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (x, d4) in src.iter().zip(dst.chunks_exact_mut(4)) {
            d4.copy_from_slice(&x.to_le_bytes());
        }
    }
}

#[inline]
fn copy_le_bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len() * 4);
    #[cfg(target_endian = "little")]
    {
        let dst_bytes =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, src.len()) };
        dst_bytes.copy_from_slice(src);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (s4, x) in src.chunks_exact(4).zip(dst.iter_mut()) {
            *x = f32::from_le_bytes([s4[0], s4[1], s4[2], s4[3]]);
        }
    }
}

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

/// Pure host-testable import of canonical [`HandoffState`] into a Hexagon Qwen4 MoE `state_ptr`
/// byte buffer plus optional host-side PLE/Engram state.
///
/// Validates all shapes, bounds, and PLE encoding before writing any byte; on error both
/// `state_bytes` and `ple_state` are left untouched.
pub fn import_qwen4_moe_state_into_bytes(
    layout: &Qwen4MoeHexStateLayout,
    state_bytes: &mut [u8],
    ple_state: &mut Option<Qwen4MoePleState>,
    session_max_ctx: usize,
    st: &HandoffState,
) -> Result<(), String> {
    if st.arch != QWEN4_MOE_HANDOFF_ARCH {
        return Err(format!(
            "handoff arch mismatch: expected {:?}, got {:?}",
            QWEN4_MOE_HANDOFF_ARCH, st.arch
        ));
    }
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon Qwen4 MoE state buffer too small: {} < {}",
            state_bytes.len(),
            layout.total_bytes
        ));
    }
    let eff_cap = session_max_ctx.min(layout.kv_capacity);
    if st.pos > eff_cap {
        return Err(format!(
            "handoff pos {} exceeds Hexagon effective max_ctx {} (session={}, model_cap={})",
            st.pos, eff_cap, session_max_ctx, layout.kv_capacity
        ));
    }
    let expected_slots = layout.expected_handoff_slots();
    if st.layers.len() != expected_slots {
        return Err(format!(
            "handoff layer slot count mismatch: expected {expected_slots} ({} decoder + {} PLE), got {}",
            layout.layers.len(),
            usize::from(layout.has_ple),
            st.layers.len()
        ));
    }
    if !st.logits.is_empty() && st.logits.len() != layout.vocab_size {
        return Err(format!(
            "handoff logits len mismatch: expected 0 or {}, got {}",
            layout.vocab_size,
            st.logits.len()
        ));
    }

    for (l, (off, ls)) in layout.layers.iter().zip(st.layers.iter()).enumerate() {
        match (off, ls) {
            (Qwen4MoeHexLayerOff::FullAttn { .. }, LayerState::Kv(kv)) => {
                if kv.n_kv != layout.n_kv || kv.head_dim != layout.head_dim {
                    return Err(format!(
                        "handoff layer {l}: kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                        kv.n_kv, kv.head_dim, layout.n_kv, layout.head_dim
                    ));
                }
                if kv.sliding {
                    return Err(format!(
                        "handoff layer {l}: Qwen4 MoE full-attention layer must be linear (sliding == false)"
                    ));
                }
                if st.pos > kv.cap {
                    return Err(format!(
                        "handoff layer {l}: pos {} exceeds kv.cap {}",
                        st.pos, kv.cap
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
            (Qwen4MoeHexLayerOff::FullAttn { .. }, LayerState::KvQ8(kv)) => {
                if layout.format != KvFormat::Q8G32 {
                    return Err(format!(
                        "handoff layer {l}: LayerState::KvQ8 rejected because target KV format is {:?}",
                        layout.format
                    ));
                }
                if kv.n_kv != layout.n_kv || kv.head_dim != layout.head_dim {
                    return Err(format!(
                        "handoff layer {l}: q8 kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                        kv.n_kv, kv.head_dim, layout.n_kv, layout.head_dim
                    ));
                }
                if kv.sliding {
                    return Err(format!(
                        "handoff layer {l}: Qwen4 MoE full-attention layer must be linear (sliding == false)"
                    ));
                }
                if st.pos > kv.cap {
                    return Err(format!(
                        "handoff layer {l}: pos {} exceeds kv.cap {}",
                        st.pos, kv.cap
                    ));
                }
                let expected = kv.n_kv * kv.cap * kv.head_dim;
                let sc_expected = expected / 32;
                if kv.k.len() != expected
                    || kv.v.len() != expected
                    || kv.k_sc.len() != sc_expected
                    || kv.v_sc.len() != sc_expected
                {
                    return Err(format!(
                        "handoff layer {l}: q8 kv buffer len mismatch (k={}, v={}, k_sc={}, v_sc={}, expected=({expected},{sc_expected}))",
                        kv.k.len(),
                        kv.v.len(),
                        kv.k_sc.len(),
                        kv.v_sc.len()
                    ));
                }
            }
            (Qwen4MoeHexLayerOff::DeltaNet { .. }, LayerState::Recurrent(r)) => {
                if r.conv.len() != layout.conv_len || r.s.len() != layout.s_len {
                    return Err(format!(
                        "handoff layer {l}: DeltaNet len mismatch (conv={}, s={}, expected conv={}, s={})",
                        r.conv.len(),
                        r.s.len(),
                        layout.conv_len,
                        layout.s_len
                    ));
                }
            }
            (Qwen4MoeHexLayerOff::FullAttn { .. }, _) => {
                return Err(format!(
                    "handoff layer {l}: expected KV LayerState for full attention"
                ));
            }
            (Qwen4MoeHexLayerOff::DeltaNet { .. }, _) => {
                return Err(format!(
                    "handoff layer {l}: expected LayerState::Recurrent for DeltaNet"
                ));
            }
        }
    }

    let decoded_ple = if layout.has_ple {
        let ple_slot = &st.layers[layout.layers.len()];
        let LayerState::Recurrent(r) = ple_slot else {
            return Err("handoff PLE slot: expected LayerState::Recurrent".into());
        };
        let expected_conv = layout.ple_state_len * layout.ple_hc_hs;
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

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let kv_dim = n_kv * hd;
    let dst_cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;
    let pos = st.pos;

    enum Job<'a> {
        KvF32FromF16 {
            src: &'a [u16],
            src_cap: usize,
            dst_bytes: &'a mut [u8],
        },
        KvQ8FromF16 {
            src: &'a [u16],
            src_cap: usize,
            dst_bytes: &'a mut [u8],
        },
        KvQ8FromQ8 {
            src_q: &'a [u8],
            src_sc: &'a [u16],
            src_cap: usize,
            dst_bytes: &'a mut [u8],
        },
        DeltaNet {
            conv_src: &'a [f32],
            s_src: &'a [f32],
            conv_dst: &'a mut [u8],
            s_dst: &'a mut [u8],
        },
    }

    let mut rest = &mut state_bytes[..layout.total_bytes];
    let mut cursor = 0usize;
    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);

    for (off, ls) in layout.layers.iter().zip(st.layers.iter()) {
        match (off, ls) {
            (Qwen4MoeHexLayerOff::FullAttn { k_off, v_off }, LayerState::Kv(kv)) => {
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(kv_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + kv_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(kv_bytes);
                rest = tail;
                cursor = *v_off + kv_bytes;
                if pos > 0 {
                    match layout.format {
                        KvFormat::F16 => {
                            jobs.push(Job::KvF32FromF16 {
                                src: &kv.k,
                                src_cap: kv.cap,
                                dst_bytes: k_dst,
                            });
                            jobs.push(Job::KvF32FromF16 {
                                src: &kv.v,
                                src_cap: kv.cap,
                                dst_bytes: v_dst,
                            });
                        }
                        KvFormat::Q8G32 => {
                            jobs.push(Job::KvQ8FromF16 {
                                src: &kv.k,
                                src_cap: kv.cap,
                                dst_bytes: k_dst,
                            });
                            jobs.push(Job::KvQ8FromF16 {
                                src: &kv.v,
                                src_cap: kv.cap,
                                dst_bytes: v_dst,
                            });
                        }
                    }
                }
            }
            (Qwen4MoeHexLayerOff::FullAttn { k_off, v_off }, LayerState::KvQ8(kv)) => {
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(kv_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + kv_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(kv_bytes);
                rest = tail;
                cursor = *v_off + kv_bytes;
                if pos > 0 {
                    jobs.push(Job::KvQ8FromQ8 {
                        src_q: &kv.k,
                        src_sc: &kv.k_sc,
                        src_cap: kv.cap,
                        dst_bytes: k_dst,
                    });
                    jobs.push(Job::KvQ8FromQ8 {
                        src_q: &kv.v,
                        src_sc: &kv.v_sc,
                        src_cap: kv.cap,
                        dst_bytes: v_dst,
                    });
                }
            }
            (Qwen4MoeHexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
                let (_, after_pad1) = rest.split_at_mut(*conv_off - cursor);
                let (conv_dst, after_conv) = after_pad1.split_at_mut(conv_bytes);
                let (_, after_pad2) = after_conv.split_at_mut(*s_off - (*conv_off + conv_bytes));
                let (s_dst, tail) = after_pad2.split_at_mut(s_bytes);
                rest = tail;
                cursor = *s_off + s_bytes;
                jobs.push(Job::DeltaNet {
                    conv_src: &r.conv,
                    s_src: &r.s,
                    conv_dst,
                    s_dst,
                });
            }
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvF32FromF16 {
            src,
            src_cap,
            dst_bytes,
        } => {
            // Canonical FP16 head-major [n_kv][src_cap][hd] -> Hexagon FP32 slot-major [kv_cap][n_kv][hd]
            for p in 0..pos {
                let slot_base = p * kv_dim;
                for h in 0..n_kv {
                    let s_off = (h * src_cap + p) * hd;
                    let d_off = (slot_base + h * hd) * 4;
                    let src_row = &src[s_off..s_off + hd];
                    let dst_row = &mut dst_bytes[d_off..d_off + hd * 4];
                    for (u, d4) in src_row.iter().zip(dst_row.chunks_exact_mut(4)) {
                        d4.copy_from_slice(&f16_to_f32(*u).to_le_bytes());
                    }
                }
            }
        }
        Job::KvQ8FromF16 {
            src,
            src_cap,
            dst_bytes,
        } => {
            quantize_f16_to_hex_q8_buf(src, n_kv, hd, src_cap, false, dst_cap, false, pos, dst_bytes);
        }
        Job::KvQ8FromQ8 {
            src_q,
            src_sc,
            src_cap,
            dst_bytes,
        } => {
            copy_q8g32_u16sc_to_hex_buf(
                src_q, src_sc, n_kv, hd, src_cap, false, dst_cap, false, pos, dst_bytes,
            );
        }
        Job::DeltaNet {
            conv_src,
            s_src,
            conv_dst,
            s_dst,
        } => {
            copy_f32_to_le_bytes(conv_src, conv_dst);
            copy_f32_to_le_bytes(s_src, s_dst);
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

    if let Some((prev_tokens, conv_lin)) = decoded_ple {
        match ple_state {
            Some(ple) => {
                ple.prev_tokens = prev_tokens;
                ple.ring_pos = 0;
                ple.state_len = layout.ple_state_len;
                ple.dilation = layout.ple_dilation;
                if ple.conv_hist.len() != conv_lin.len() {
                    ple.conv_hist.resize(conv_lin.len(), 0.0);
                }
                ple.conv_hist.copy_from_slice(conv_lin);
            }
            None => {
                *ple_state = Some(Qwen4MoePleState {
                    prev_tokens,
                    conv_hist: conv_lin.to_vec(),
                    ring_pos: 0,
                    state_len: layout.ple_state_len,
                    dilation: layout.ple_dilation,
                });
            }
        }
    }

    Ok(())
}

/// Pure host-testable export from a Hexagon Qwen4 MoE `state_ptr` byte buffer plus optional
/// host-side PLE/Engram state into canonical [`HandoffState`].
pub fn export_qwen4_moe_state_from_bytes(
    layout: &Qwen4MoeHexStateLayout,
    state_bytes: &[u8],
    ple_state: Option<&Qwen4MoePleState>,
    pos: usize,
    logits: &[f32],
    out: &mut HandoffState,
) -> Result<(), String> {
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon Qwen4 MoE state buffer too small: {} < {}",
            state_bytes.len(),
            layout.total_bytes
        ));
    }
    if pos > layout.kv_capacity {
        return Err(format!(
            "pos {} exceeds Hexagon kv_capacity {}",
            pos, layout.kv_capacity
        ));
    }
    if !logits.is_empty() && logits.len() != layout.vocab_size {
        return Err(format!(
            "logits len mismatch: expected 0 or {}, got {}",
            layout.vocab_size,
            logits.len()
        ));
    }
    let expected_ple_conv = layout.ple_state_len * layout.ple_hc_hs;
    if layout.has_ple {
        let Some(ple) = ple_state else {
            return Err("missing PLE state for Qwen4 MoE config with ple_layers".into());
        };
        if ple.state_len != layout.ple_state_len || ple.conv_hist.len() != expected_ple_conv {
            return Err(format!(
                "PLE state shape mismatch: got state_len={} conv_len={}, expected state_len={} conv_len={}",
                ple.state_len,
                ple.conv_hist.len(),
                layout.ple_state_len,
                expected_ple_conv
            ));
        }
        if ple.state_len > 0 && ple.ring_pos >= ple.state_len {
            return Err(format!(
                "PLE ring_pos {} out of bounds for state_len {}",
                ple.ring_pos, ple.state_len
            ));
        }
    }

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let kv_dim = n_kv * hd;
    let cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;
    let total_slots = layout.expected_handoff_slots();

    out.arch.clear();
    out.arch.push_str(QWEN4_MOE_HANDOFF_ARCH);
    out.pos = pos;

    if out.layers.len() != total_slots {
        out.layers.clear();
        out.layers.reserve(total_slots);
        for off in &layout.layers {
            match off {
                Qwen4MoeHexLayerOff::FullAttn { .. } => {
                    out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, cap, false)));
                }
                Qwen4MoeHexLayerOff::DeltaNet { .. } => {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; layout.conv_len],
                        s: vec![0.0; layout.s_len],
                    }));
                }
            }
        }
        if layout.has_ple {
            out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                conv: vec![0.0; expected_ple_conv],
                s: vec![0.0; 4],
            }));
        }
    } else {
        for (off, slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
            match off {
                Qwen4MoeHexLayerOff::FullAttn { .. } => match slot {
                    LayerState::Kv(kv) => kv.reshape(n_kv, hd, cap, false),
                    _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, cap, false)),
                },
                Qwen4MoeHexLayerOff::DeltaNet { .. } => match slot {
                    LayerState::Recurrent(r) => {
                        r.conv.resize(layout.conv_len, 0.0);
                        r.s.resize(layout.s_len, 0.0);
                    }
                    _ => {
                        *slot = LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; layout.conv_len],
                            s: vec![0.0; layout.s_len],
                        });
                    }
                },
            }
        }
        if layout.has_ple {
            let slot = &mut out.layers[layout.layers.len()];
            match slot {
                LayerState::Recurrent(r) => {
                    r.conv.resize(expected_ple_conv, 0.0);
                    r.s.resize(4, 0.0);
                }
                _ => {
                    *slot = LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; expected_ple_conv],
                        s: vec![0.0; 4],
                    });
                }
            }
        }
    }

    enum Job<'a> {
        KvHalf {
            src_bytes: &'a [u8],
            dst: &'a mut [u16],
        },
        DeltaNet {
            conv_src: &'a [u8],
            s_src: &'a [u8],
            conv_dst: &'a mut [f32],
            s_dst: &'a mut [f32],
        },
    }

    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);
    for (off, slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
        match (off, slot) {
            (Qwen4MoeHexLayerOff::FullAttn { k_off, v_off }, LayerState::Kv(kv)) => {
                if pos > 0 {
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*k_off..*k_off + kv_bytes],
                        dst: &mut kv.k,
                    });
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*v_off..*v_off + kv_bytes],
                        dst: &mut kv.v,
                    });
                }
            }
            (Qwen4MoeHexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
                jobs.push(Job::DeltaNet {
                    conv_src: &state_bytes[*conv_off..*conv_off + conv_bytes],
                    s_src: &state_bytes[*s_off..*s_off + s_bytes],
                    conv_dst: &mut r.conv,
                    s_dst: &mut r.s,
                });
            }
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvHalf { src_bytes, dst } => match layout.format {
            KvFormat::F16 => {
                // Hexagon FP32 slot-major [kv_cap][n_kv][hd] -> Canonical FP16 head-major [n_kv][cap][hd]
                for p in 0..pos {
                    let slot_base = p * kv_dim;
                    for h in 0..n_kv {
                        let s_off = (slot_base + h * hd) * 4;
                        let d_off = (h * cap + p) * hd;
                        let src_row = &src_bytes[s_off..s_off + hd * 4];
                        let dst_row = &mut dst[d_off..d_off + hd];
                        for (s4, u) in src_row.chunks_exact(4).zip(dst_row.iter_mut()) {
                            let f = f32::from_le_bytes([s4[0], s4[1], s4[2], s4[3]]);
                            *u = f32_to_f16_fast(f);
                        }
                    }
                }
            }
            KvFormat::Q8G32 => {
                dequantize_hex_q8_buf_to_f16(src_bytes, n_kv, hd, cap, false, pos, dst);
            }
        },
        Job::DeltaNet {
            conv_src,
            s_src,
            conv_dst,
            s_dst,
        } => {
            copy_le_bytes_to_f32(conv_src, conv_dst);
            copy_le_bytes_to_f32(s_src, s_dst);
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

    if layout.has_ple {
        let ple = ple_state.unwrap();
        let LayerState::Recurrent(r) = &mut out.layers[layout.layers.len()] else {
            unreachable!();
        };
        let hc_hs = layout.ple_hc_hs;
        let st_len = ple.state_len;
        for i in 0..st_len {
            let src_row = (ple.ring_pos + i) % st_len;
            r.conv[i * hc_hs..(i + 1) * hc_hs]
                .copy_from_slice(&ple.conv_hist[src_row * hc_hs..(src_row + 1) * hc_hs]);
        }
        r.s.copy_from_slice(&encode_u32_pair_as_f32s(ple.prev_tokens));
    }

    out.logits.clear();
    out.logits.extend_from_slice(logits);
    Ok(())
}

/// Pure host-testable export from a `Q8_G32` Hexagon Qwen4 MoE `state_ptr` buffer plus optional
/// host-side PLE/Engram state into [`HandoffState`] with [`LayerState::KvQ8`] layers (zero dequant).
pub fn export_qwen4_moe_state_q8_from_bytes(
    layout: &Qwen4MoeHexStateLayout,
    state_bytes: &[u8],
    ple_state: Option<&Qwen4MoePleState>,
    pos: usize,
    logits: &[f32],
    out: &mut HandoffState,
) -> Result<(), String> {
    if layout.format != KvFormat::Q8G32 {
        return Err(format!(
            "qwen4 moe hexagon q8 export: layout format is {:?}, expected Q8G32",
            layout.format
        ));
    }
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon Qwen4 MoE state buffer too small: {} < {}",
            state_bytes.len(),
            layout.total_bytes
        ));
    }
    if pos > layout.kv_capacity {
        return Err(format!(
            "pos {} exceeds Hexagon kv_capacity {}",
            pos, layout.kv_capacity
        ));
    }
    if !logits.is_empty() && logits.len() != layout.vocab_size {
        return Err(format!(
            "logits len mismatch: expected 0 or {}, got {}",
            layout.vocab_size,
            logits.len()
        ));
    }
    let expected_ple_conv = layout.ple_state_len * layout.ple_hc_hs;
    if layout.has_ple {
        let Some(ple) = ple_state else {
            return Err("missing PLE state for Qwen4 MoE config with ple_layers".into());
        };
        if ple.state_len != layout.ple_state_len || ple.conv_hist.len() != expected_ple_conv {
            return Err(format!(
                "PLE state shape mismatch: got state_len={} conv_len={}, expected state_len={} conv_len={}",
                ple.state_len,
                ple.conv_hist.len(),
                layout.ple_state_len,
                expected_ple_conv
            ));
        }
        if ple.state_len > 0 && ple.ring_pos >= ple.state_len {
            return Err(format!(
                "PLE ring_pos {} out of bounds for state_len {}",
                ple.ring_pos, ple.state_len
            ));
        }
    }

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;
    let total_slots = layout.expected_handoff_slots();

    out.arch.clear();
    out.arch.push_str(QWEN4_MOE_HANDOFF_ARCH);
    out.pos = pos;

    if out.layers.len() != total_slots {
        out.layers.clear();
        out.layers.reserve(total_slots);
        for off in &layout.layers {
            match off {
                Qwen4MoeHexLayerOff::FullAttn { .. } => {
                    out.layers.push(LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, cap, false)));
                }
                Qwen4MoeHexLayerOff::DeltaNet { .. } => {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; layout.conv_len],
                        s: vec![0.0; layout.s_len],
                    }));
                }
            }
        }
        if layout.has_ple {
            out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                conv: vec![0.0; expected_ple_conv],
                s: vec![0.0; 4],
            }));
        }
    } else {
        for (off, slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
            match off {
                Qwen4MoeHexLayerOff::FullAttn { .. } => match slot {
                    LayerState::KvQ8(kv) => kv.reshape(n_kv, hd, cap, false),
                    _ => *slot = LayerState::KvQ8(KvLayerQ8::new(n_kv, hd, cap, false)),
                },
                Qwen4MoeHexLayerOff::DeltaNet { .. } => match slot {
                    LayerState::Recurrent(r) => {
                        r.conv.resize(layout.conv_len, 0.0);
                        r.s.resize(layout.s_len, 0.0);
                    }
                    _ => {
                        *slot = LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; layout.conv_len],
                            s: vec![0.0; layout.s_len],
                        });
                    }
                },
            }
        }
        if layout.has_ple {
            let slot = &mut out.layers[layout.layers.len()];
            match slot {
                LayerState::Recurrent(r) => {
                    r.conv.resize(expected_ple_conv, 0.0);
                    r.s.resize(4, 0.0);
                }
                _ => {
                    *slot = LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; expected_ple_conv],
                        s: vec![0.0; 4],
                    });
                }
            }
        }
    }

    enum Job<'a> {
        KvQ8 {
            src_bytes: &'a [u8],
            dst_q: &'a mut [u8],
            dst_sc: &'a mut [u16],
        },
        DeltaNet {
            conv_src: &'a [u8],
            s_src: &'a [u8],
            conv_dst: &'a mut [f32],
            s_dst: &'a mut [f32],
        },
    }

    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);
    for (off, slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
        match (off, slot) {
            (Qwen4MoeHexLayerOff::FullAttn { k_off, v_off }, LayerState::KvQ8(kv)) => {
                if pos > 0 {
                    jobs.push(Job::KvQ8 {
                        src_bytes: &state_bytes[*k_off..*k_off + kv_bytes],
                        dst_q: &mut kv.k,
                        dst_sc: &mut kv.k_sc,
                    });
                    jobs.push(Job::KvQ8 {
                        src_bytes: &state_bytes[*v_off..*v_off + kv_bytes],
                        dst_q: &mut kv.v,
                        dst_sc: &mut kv.v_sc,
                    });
                }
            }
            (Qwen4MoeHexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
                jobs.push(Job::DeltaNet {
                    conv_src: &state_bytes[*conv_off..*conv_off + conv_bytes],
                    s_src: &state_bytes[*s_off..*s_off + s_bytes],
                    conv_dst: &mut r.conv,
                    s_dst: &mut r.s,
                });
            }
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvQ8 { src_bytes, dst_q, dst_sc } => {
            export_hex_q8_buf_to_planes(src_bytes, n_kv, hd, cap, false, pos, dst_q, dst_sc);
        }
        Job::DeltaNet { conv_src, s_src, conv_dst, s_dst } => {
            copy_le_bytes_to_f32(conv_src, conv_dst);
            copy_le_bytes_to_f32(s_src, s_dst);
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

    if layout.has_ple {
        let ple = ple_state.unwrap();
        let LayerState::Recurrent(r) = &mut out.layers[layout.layers.len()] else {
            unreachable!();
        };
        let hc_hs = layout.ple_hc_hs;
        let st_len = ple.state_len;
        for i in 0..st_len {
            let src_row = (ple.ring_pos + i) % st_len;
            r.conv[i * hc_hs..(i + 1) * hc_hs]
                .copy_from_slice(&ple.conv_hist[src_row * hc_hs..(src_row + 1) * hc_hs]);
        }
        r.s.copy_from_slice(&encode_u32_pair_as_f32s(ple.prev_tokens));
    }

    out.logits.clear();
    out.logits.extend_from_slice(logits);
    Ok(())
}

pub(super) struct StateSnapLayout {
    pub(super) layer_state_offs: Vec<(u32, u32)>,
    pub(super) layer_snap_offs: Vec<(u32, u32)>,
    pub(super) restore_entries: Vec<Qwen4RestoreEntry>,
    pub(super) state_total_bytes: usize,
    pub(super) snap_step_stride: usize,
}

/// Computes persistent DSP state layout (DeltaNet `conv_hist`/`s_state` + Full-Attn KV)
/// and per-step DeltaNet snapshot layout (128B aligned) for Method 18 rollback.
pub(super) fn build_state_and_snap_layout(
    cfg: &Qwen4MoeConfig,
    max_ctx: usize,
    fmt: KvFormat,
) -> StateSnapLayout {
    let qkv_dim = cfg.ssm_qkv_dim();
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;

    let mut st_cursor = 0u64;
    let mut snap_cursor = 0u64;
    let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
    let mut layer_snap_offs = Vec::with_capacity(cfg.num_hidden_layers);
    let mut restore_entries = Vec::new();

    for l in 0..cfg.num_hidden_layers {
        if cfg.is_recurrent(l) {
            let conv_bytes = ((cfg.ssm_conv_kernel - 1) * qkv_dim * 4) as u64;
            let s_bytes = (cfg.ssm_num_v_heads * d_k * d_v * 4) as u64;
            st_cursor = align_up(st_cursor, DATA_ALIGN);
            let conv_off = st_cursor as u32;
            st_cursor += conv_bytes;
            st_cursor = align_up(st_cursor, DATA_ALIGN);
            let s_off = st_cursor as u32;
            st_cursor += s_bytes;
            layer_state_offs.push((conv_off, s_off));

            snap_cursor = align_up(snap_cursor, DATA_ALIGN);
            let snap_conv_off = snap_cursor as u32;
            snap_cursor += conv_bytes;
            snap_cursor = align_up(snap_cursor, DATA_ALIGN);
            let snap_s_off = snap_cursor as u32;
            snap_cursor += s_bytes;
            layer_snap_offs.push((snap_conv_off, snap_s_off));

            restore_entries.push(Qwen4RestoreEntry {
                dst_off: conv_off,
                src_off: snap_conv_off,
                n_bytes: conv_bytes as u32,
            });
            restore_entries.push(Qwen4RestoreEntry {
                dst_off: s_off,
                src_off: snap_s_off,
                n_bytes: s_bytes as u32,
            });
        } else {
            let bytes = hex_kv_tensor_bytes(fmt, true, n_kv, max_ctx, hd) as u64;
            st_cursor = align_up(st_cursor, DATA_ALIGN);
            let k_off = st_cursor as u32;
            st_cursor += bytes;
            st_cursor = align_up(st_cursor, DATA_ALIGN);
            let v_off = st_cursor as u32;
            st_cursor += bytes;
            layer_state_offs.push((k_off, v_off));
            layer_snap_offs.push((0u32, 0u32));
        }
    }

    StateSnapLayout {
        layer_state_offs,
        layer_snap_offs,
        restore_entries,
        state_total_bytes: align_up(st_cursor, 4096) as usize,
        snap_step_stride: align_up(snap_cursor, DATA_ALIGN) as usize,
    }
}
