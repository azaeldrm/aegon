use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35HexLayerOff {
    FullAttn { k_off: usize, v_off: usize },
    SlidingAttn { k_off: usize, v_off: usize, cap: usize },
    DeltaNet { conv_off: usize, s_off: usize },
    ShortConv { conv_off: usize, conv_len: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen35HexStateLayout {
    pub vocab_size: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub kv_capacity: usize,
    pub sliding_window: usize,
    pub format: KvFormat,
    pub conv_len: usize,
    pub s_len: usize,
    pub layers: Vec<Qwen35HexLayerOff>,
    pub total_bytes: usize,
}

impl Qwen35HexStateLayout {
    pub fn from_config_with_format(
        cfg: &Qwen35Config,
        kv_capacity: usize,
        format: KvFormat,
    ) -> Self {
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * qkv_dim;
        let s_len = cfg.ssm_num_v_heads * d_k * d_v;
        let sc_conv_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let sw_cap = qwen35_sliding_kv_cap(sw, kv_capacity);

        let mut st_cursor = 0u64;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            match cfg.layer_kind(l) {
                DenseLayerKind::FullAttn => {
                    let bytes = hex_kv_tensor_bytes(format, false, n_kv, kv_capacity, hd) as u64;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let k_off = st_cursor as usize;
                    st_cursor += bytes;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let v_off = st_cursor as usize;
                    st_cursor += bytes;
                    layers.push(Qwen35HexLayerOff::FullAttn { k_off, v_off });
                }
                DenseLayerKind::SlidingAttn => {
                    let bytes = hex_kv_tensor_bytes(format, false, n_kv, sw_cap, hd) as u64;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let k_off = st_cursor as usize;
                    st_cursor += bytes;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let v_off = st_cursor as usize;
                    st_cursor += bytes;
                    layers.push(Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap: sw_cap });
                }
                DenseLayerKind::DeltaNet => {
                    let conv_bytes = (conv_len * 4) as u64;
                    let s_bytes = (s_len * 4) as u64;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let conv_off = st_cursor as usize;
                    st_cursor += conv_bytes;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let s_off = st_cursor as usize;
                    st_cursor += s_bytes;
                    layers.push(Qwen35HexLayerOff::DeltaNet { conv_off, s_off });
                }
                DenseLayerKind::ShortConv => {
                    let conv_bytes = (sc_conv_len * 4) as u64;
                    st_cursor = align_up(st_cursor, DATA_ALIGN);
                    let conv_off = st_cursor as usize;
                    st_cursor += conv_bytes;
                    layers.push(Qwen35HexLayerOff::ShortConv {
                        conv_off,
                        conv_len: sc_conv_len,
                    });
                }
            }
        }
        let total_bytes = align_up(st_cursor, 4096) as usize;
        Self {
            vocab_size: cfg.vocab_size,
            n_kv,
            head_dim: hd,
            kv_capacity,
            sliding_window: sw,
            format,
            conv_len,
            s_len,
            layers,
            total_bytes,
        }
    }

    pub fn from_config(cfg: &Qwen35Config, kv_capacity: usize) -> Self {
        Self::from_config_with_format(cfg, kv_capacity, KvFormat::F16)
    }

    #[inline]
    pub fn sliding_kv_capacity(&self) -> usize {
        self.layers
            .iter()
            .find_map(|off| match *off {
                Qwen35HexLayerOff::SlidingAttn { cap, .. } => Some(cap),
                _ => None,
            })
            .unwrap_or(0)
    }

    #[inline]
    pub(crate) fn export_sliding_cap(&self, sw_cap: usize) -> usize {
        if self.sliding_window > 0 {
            self.sliding_window.min(sw_cap)
        } else {
            sw_cap
        }
    }

    #[inline]
    pub fn kv_tensor_bytes(&self) -> usize {
        hex_kv_tensor_bytes(self.format, false, self.n_kv, self.kv_capacity, self.head_dim)
    }

    #[inline]
    pub fn kv_tensor_bytes_for_cap(&self, cap: usize) -> usize {
        hex_kv_tensor_bytes(self.format, false, self.n_kv, cap, self.head_dim)
    }
}

#[inline]
pub fn vhf_pack_f16_row_to_le_bytes(src_linear: &[u16], dst_vhf_bytes: &mut [u8]) {
    debug_assert!(src_linear.len().is_multiple_of(64));
    debug_assert_eq!(dst_vhf_bytes.len(), src_linear.len() * 2);
    for (lin64, dst128) in src_linear.chunks_exact(64).zip(dst_vhf_bytes.chunks_exact_mut(128)) {
        for j in 0..32 {
            let e = lin64[j].to_le_bytes();
            let o = lin64[32 + j].to_le_bytes();
            dst128[j * 4] = e[0];
            dst128[j * 4 + 1] = e[1];
            dst128[j * 4 + 2] = o[0];
            dst128[j * 4 + 3] = o[1];
        }
    }
}

#[inline]
pub fn vhf_unpack_le_bytes_to_f16_row(src_vhf_bytes: &[u8], dst_linear: &mut [u16]) {
    debug_assert!(dst_linear.len().is_multiple_of(64));
    debug_assert_eq!(src_vhf_bytes.len(), dst_linear.len() * 2);
    for (src128, lin64) in src_vhf_bytes.chunks_exact(128).zip(dst_linear.chunks_exact_mut(64)) {
        for j in 0..32 {
            lin64[j] = u16::from_le_bytes([src128[j * 4], src128[j * 4 + 1]]);
            lin64[32 + j] = u16::from_le_bytes([src128[j * 4 + 2], src128[j * 4 + 3]]);
        }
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
        let dst_bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, src.len()) };
        dst_bytes.copy_from_slice(src);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (s4, x) in src.chunks_exact(4).zip(dst.iter_mut()) {
            *x = f32::from_le_bytes([s4[0], s4[1], s4[2], s4[3]]);
        }
    }
}

pub fn import_qwen35_state_into_bytes(
    layout: &Qwen35HexStateLayout,
    state_bytes: &mut [u8],
    session_max_ctx: usize,
    st: &HandoffState,
) -> Result<(), String> {
    if st.arch != "qwen35" {
        return Err(format!("handoff arch mismatch: expected \"qwen35\", got {:?}", st.arch));
    }
    if !layout.head_dim.is_multiple_of(64) {
        return Err(format!("Hexagon Vhf KV requires head_dim % 64 == 0, got {}", layout.head_dim));
    }
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon state buffer too small: {} < {}",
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
    if (st.pos as i64) + st.rope_delta < 0 {
        return Err(format!(
            "handoff pos {} + rope_delta {} is negative",
            st.pos, st.rope_delta
        ));
    }
    if st.layers.len() != layout.layers.len() {
        return Err(format!(
            "handoff layer count mismatch: expected {}, got {}",
            layout.layers.len(),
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
            (Qwen35HexLayerOff::FullAttn { .. }, LayerState::Kv(kv)) => {
                if kv.n_kv != layout.n_kv || kv.head_dim != layout.head_dim {
                    return Err(format!(
                        "handoff layer {l}: kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                        kv.n_kv, kv.head_dim, layout.n_kv, layout.head_dim
                    ));
                }
                if kv.sliding {
                    return Err(format!(
                        "handoff layer {l}: Qwen3.5 full-attention layer must be linear (sliding == false)"
                    ));
                }
                if st.pos > kv.cap {
                    return Err(format!("handoff layer {l}: pos {} exceeds kv.cap {}", st.pos, kv.cap));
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
            (Qwen35HexLayerOff::SlidingAttn { cap: exp_cap, .. }, LayerState::Kv(kv)) => {
                if kv.n_kv != layout.n_kv || kv.head_dim != layout.head_dim {
                    return Err(format!(
                        "handoff layer {l}: sliding kv shape mismatch (got n_kv={} hd={}, expected n_kv={} hd={})",
                        kv.n_kv, kv.head_dim, layout.n_kv, layout.head_dim
                    ));
                }
                if kv.sliding {
                    let min_sw = layout.export_sliding_cap(*exp_cap);
                    if st.pos > kv.cap && kv.cap < min_sw {
                        return Err(format!(
                            "handoff layer {l}: sliding src cap {} < sliding_window {min_sw} at pos {}",
                            kv.cap, st.pos
                        ));
                    }
                } else if st.pos > kv.cap {
                    return Err(format!(
                        "handoff layer {l}: sliding linear src cap {} < pos {}",
                        kv.cap, st.pos
                    ));
                }
                let expected = kv.n_kv * kv.cap * kv.head_dim;
                if kv.k.len() != expected || kv.v.len() != expected {
                    return Err(format!(
                        "handoff layer {l}: sliding kv buffer len mismatch (k={}, v={}, expected={expected})",
                        kv.k.len(),
                        kv.v.len()
                    ));
                }
            }
            (Qwen35HexLayerOff::DeltaNet { .. }, LayerState::Recurrent(r)) => {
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
            (Qwen35HexLayerOff::ShortConv { conv_len, .. }, LayerState::Recurrent(r)) => {
                if r.conv.len() != *conv_len || !r.s.is_empty() {
                    return Err(format!(
                        "handoff layer {l}: ShortConv len mismatch (conv={}, s={}, expected conv={conv_len}, s=0)",
                        r.conv.len(),
                        r.s.len()
                    ));
                }
            }
            (Qwen35HexLayerOff::FullAttn { .. } | Qwen35HexLayerOff::SlidingAttn { .. }, _) => {
                return Err(format!("handoff layer {l}: expected KV LayerState for attention"));
            }
            (Qwen35HexLayerOff::DeltaNet { .. } | Qwen35HexLayerOff::ShortConv { .. }, _) => {
                return Err(format!("handoff layer {l}: expected LayerState::Recurrent for recurrent layer"));
            }
        }
    }

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let dst_cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;
    let pos = st.pos;

    enum Job<'a> {
        KvF16 {
            src: &'a [u16],
            src_cap: usize,
            src_sliding: bool,
            dst_cap: usize,
            dst_sliding: bool,
            dst_bytes: &'a mut [u8],
        },
        KvQ8FromF16 {
            src: &'a [u16],
            src_cap: usize,
            src_sliding: bool,
            dst_cap: usize,
            dst_sliding: bool,
            dst_bytes: &'a mut [u8],
        },
        DeltaNet { conv_src: &'a [f32], s_src: &'a [f32], conv_dst: &'a mut [u8], s_dst: &'a mut [u8] },
        ShortConv { conv_src: &'a [f32], conv_dst: &'a mut [u8] },
    }

    let mut rest = &mut state_bytes[..layout.total_bytes];
    let mut cursor = 0usize;
    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);

    for (off, ls) in layout.layers.iter().zip(st.layers.iter()) {
        match (off, ls) {
            (Qwen35HexLayerOff::FullAttn { k_off, v_off }, LayerState::Kv(kv)) => {
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(kv_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + kv_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(kv_bytes);
                rest = tail;
                cursor = *v_off + kv_bytes;
                if pos > 0 {
                    match layout.format {
                        KvFormat::F16 => {
                            jobs.push(Job::KvF16 { src: &kv.k, src_cap: kv.cap, src_sliding: false, dst_cap, dst_sliding: false, dst_bytes: k_dst });
                            jobs.push(Job::KvF16 { src: &kv.v, src_cap: kv.cap, src_sliding: false, dst_cap, dst_sliding: false, dst_bytes: v_dst });
                        }
                        KvFormat::Q8G32 => {
                            jobs.push(Job::KvQ8FromF16 { src: &kv.k, src_cap: kv.cap, src_sliding: false, dst_cap, dst_sliding: false, dst_bytes: k_dst });
                            jobs.push(Job::KvQ8FromF16 { src: &kv.v, src_cap: kv.cap, src_sliding: false, dst_cap, dst_sliding: false, dst_bytes: v_dst });
                        }
                    }
                }
            }
            (Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap }, LayerState::Kv(kv)) => {
                let sw_bytes = layout.kv_tensor_bytes_for_cap(*cap);
                let (_, after_pad1) = rest.split_at_mut(*k_off - cursor);
                let (k_dst, after_k) = after_pad1.split_at_mut(sw_bytes);
                let (_, after_pad2) = after_k.split_at_mut(*v_off - (*k_off + sw_bytes));
                let (v_dst, tail) = after_pad2.split_at_mut(sw_bytes);
                rest = tail;
                cursor = *v_off + sw_bytes;
                if pos > 0 {
                    match layout.format {
                        KvFormat::F16 => {
                            jobs.push(Job::KvF16 { src: &kv.k, src_cap: kv.cap, src_sliding: kv.sliding, dst_cap: *cap, dst_sliding: true, dst_bytes: k_dst });
                            jobs.push(Job::KvF16 { src: &kv.v, src_cap: kv.cap, src_sliding: kv.sliding, dst_cap: *cap, dst_sliding: true, dst_bytes: v_dst });
                        }
                        KvFormat::Q8G32 => {
                            jobs.push(Job::KvQ8FromF16 { src: &kv.k, src_cap: kv.cap, src_sliding: kv.sliding, dst_cap: *cap, dst_sliding: true, dst_bytes: k_dst });
                            jobs.push(Job::KvQ8FromF16 { src: &kv.v, src_cap: kv.cap, src_sliding: kv.sliding, dst_cap: *cap, dst_sliding: true, dst_bytes: v_dst });
                        }
                    }
                }
            }
            (Qwen35HexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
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
            (Qwen35HexLayerOff::ShortConv { conv_off, conv_len }, LayerState::Recurrent(r)) => {
                let sc_bytes = *conv_len * 4;
                let (_, after_pad) = rest.split_at_mut(*conv_off - cursor);
                let (conv_dst, tail) = after_pad.split_at_mut(sc_bytes);
                rest = tail;
                cursor = *conv_off + sc_bytes;
                jobs.push(Job::ShortConv {
                    conv_src: &r.conv,
                    conv_dst,
                });
            }
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvF16 { src, src_cap, src_sliding, dst_cap: layer_dst_cap, dst_sliding, dst_bytes } => {
            let row_bytes = hd * 2;
            let same_order = (src_cap == layer_dst_cap && src_sliding == dst_sliding)
                || (!dst_sliding && !src_sliding);
            if same_order {
                let live_slots = if dst_sliding { pos.min(layer_dst_cap) } else { pos };
                for h in 0..n_kv {
                    let src_head = h * src_cap * hd;
                    let dst_head = h * layer_dst_cap * row_bytes;
                    for p in 0..live_slots {
                        let s_off = src_head + p * hd;
                        let d_off = dst_head + p * row_bytes;
                        vhf_pack_f16_row_to_le_bytes(
                            &src[s_off..s_off + hd],
                            &mut dst_bytes[d_off..d_off + row_bytes],
                        );
                    }
                }
            } else {
                let src_start = if src_sliding { pos.saturating_sub(src_cap) } else { 0 };
                let start = if dst_sliding { src_start.max(pos.saturating_sub(layer_dst_cap)) } else { src_start };
                for h in 0..n_kv {
                    let src_head = h * src_cap * hd;
                    let dst_head = h * layer_dst_cap * row_bytes;
                    for p in start..pos {
                        let ss = if src_sliding { p % src_cap } else { p };
                        let ds = if dst_sliding { p % layer_dst_cap } else { p };
                        let s_off = src_head + ss * hd;
                        let d_off = dst_head + ds * row_bytes;
                        vhf_pack_f16_row_to_le_bytes(
                            &src[s_off..s_off + hd],
                            &mut dst_bytes[d_off..d_off + row_bytes],
                        );
                    }
                }
            }
        }
        Job::KvQ8FromF16 { src, src_cap, src_sliding, dst_cap: layer_dst_cap, dst_sliding, dst_bytes } => {
            quantize_f16_to_hex_q8_buf(
                src, n_kv, hd, src_cap, src_sliding, layer_dst_cap, dst_sliding, pos, dst_bytes,
            );
        }
        Job::DeltaNet { conv_src, s_src, conv_dst, s_dst } => {
            copy_f32_to_le_bytes(conv_src, conv_dst);
            copy_f32_to_le_bytes(s_src, s_dst);
        }
        Job::ShortConv { conv_src, conv_dst } => {
            copy_f32_to_le_bytes(conv_src, conv_dst);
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

    Ok(())
}

pub fn export_qwen35_state_from_bytes(
    layout: &Qwen35HexStateLayout,
    state_bytes: &[u8],
    pos: usize,
    logits: &[f32],
    out: &mut HandoffState,
) -> Result<(), String> {
    if !layout.head_dim.is_multiple_of(64) {
        return Err(format!("Hexagon Vhf KV requires head_dim % 64 == 0, got {}", layout.head_dim));
    }
    if state_bytes.len() < layout.total_bytes {
        return Err(format!(
            "Hexagon state buffer too small: {} < {}",
            state_bytes.len(),
            layout.total_bytes
        ));
    }
    if pos > layout.kv_capacity {
        return Err(format!("pos {} exceeds Hexagon kv_capacity {}", pos, layout.kv_capacity));
    }
    if !logits.is_empty() && logits.len() != layout.vocab_size {
        return Err(format!(
            "logits len mismatch: expected 0 or {}, got {}",
            layout.vocab_size,
            logits.len()
        ));
    }

    let n_kv = layout.n_kv;
    let hd = layout.head_dim;
    let cap = layout.kv_capacity;
    let kv_bytes = layout.kv_tensor_bytes();
    let conv_bytes = layout.conv_len * 4;
    let s_bytes = layout.s_len * 4;

    out.arch.clear();
    out.arch.push_str("qwen35");
    out.pos = pos;
    out.rope_delta = 0;

    if out.layers.len() != layout.layers.len() {
        out.layers.clear();
        out.layers.reserve(layout.layers.len());
        for off in &layout.layers {
            match *off {
                Qwen35HexLayerOff::FullAttn { .. } => {
                    out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, cap, false)));
                }
                Qwen35HexLayerOff::SlidingAttn { cap: sw_cap, .. } => {
                    let exp_cap = layout.export_sliding_cap(sw_cap);
                    out.layers.push(LayerState::Kv(KvLayerF16::new(n_kv, hd, exp_cap, true)));
                }
                Qwen35HexLayerOff::DeltaNet { .. } => {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; layout.conv_len],
                        s: vec![0.0; layout.s_len],
                    }));
                }
                Qwen35HexLayerOff::ShortConv { conv_len, .. } => {
                    out.layers.push(LayerState::Recurrent(RecurrentLayerState {
                        conv: vec![0.0; conv_len],
                        s: Vec::new(),
                    }));
                }
            }
        }
    } else {
        for (off, slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
            match *off {
                Qwen35HexLayerOff::FullAttn { .. } => match slot {
                    LayerState::Kv(kv) => kv.reshape(n_kv, hd, cap, false),
                    _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, cap, false)),
                },
                Qwen35HexLayerOff::SlidingAttn { cap: sw_cap, .. } => {
                    let exp_cap = layout.export_sliding_cap(sw_cap);
                    match slot {
                        LayerState::Kv(kv) => kv.reshape(n_kv, hd, exp_cap, true),
                        _ => *slot = LayerState::Kv(KvLayerF16::new(n_kv, hd, exp_cap, true)),
                    }
                }
                Qwen35HexLayerOff::DeltaNet { .. } => match slot {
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
                Qwen35HexLayerOff::ShortConv { conv_len, .. } => match slot {
                    LayerState::Recurrent(r) => {
                        r.conv.resize(conv_len, 0.0);
                        r.s.clear();
                    }
                    _ => {
                        *slot = LayerState::Recurrent(RecurrentLayerState {
                            conv: vec![0.0; conv_len],
                            s: Vec::new(),
                        });
                    }
                },
            }
        }
    }

    enum Job<'a> {
        KvHalf {
            src_bytes: &'a [u8],
            src_cap: usize,
            dst_cap: usize,
            sliding: bool,
            dst: &'a mut [u16],
        },
        DeltaNet { conv_src: &'a [u8], s_src: &'a [u8], conv_dst: &'a mut [f32], s_dst: &'a mut [f32] },
        ShortConv { conv_src: &'a [u8], conv_dst: &'a mut [f32] },
    }

    let mut jobs: Vec<Job<'_>> = Vec::with_capacity(layout.layers.len() * 2);
    for (off, out_slot) in layout.layers.iter().zip(out.layers.iter_mut()) {
        match (off, out_slot) {
            (Qwen35HexLayerOff::FullAttn { k_off, v_off }, LayerState::Kv(kv)) => {
                if pos > 0 {
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*k_off..*k_off + kv_bytes],
                        src_cap: cap,
                        dst_cap: cap,
                        sliding: false,
                        dst: &mut kv.k,
                    });
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*v_off..*v_off + kv_bytes],
                        src_cap: cap,
                        dst_cap: cap,
                        sliding: false,
                        dst: &mut kv.v,
                    });
                }
            }
            (Qwen35HexLayerOff::SlidingAttn { k_off, v_off, cap: sw_cap }, LayerState::Kv(kv)) => {
                let exp_cap = layout.export_sliding_cap(*sw_cap);
                let sw_bytes = layout.kv_tensor_bytes_for_cap(*sw_cap);
                if pos > 0 {
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*k_off..*k_off + sw_bytes],
                        src_cap: *sw_cap,
                        dst_cap: exp_cap,
                        sliding: true,
                        dst: &mut kv.k,
                    });
                    jobs.push(Job::KvHalf {
                        src_bytes: &state_bytes[*v_off..*v_off + sw_bytes],
                        src_cap: *sw_cap,
                        dst_cap: exp_cap,
                        sliding: true,
                        dst: &mut kv.v,
                    });
                }
            }
            (Qwen35HexLayerOff::DeltaNet { conv_off, s_off }, LayerState::Recurrent(r)) => {
                jobs.push(Job::DeltaNet {
                    conv_src: &state_bytes[*conv_off..*conv_off + conv_bytes],
                    s_src: &state_bytes[*s_off..*s_off + s_bytes],
                    conv_dst: &mut r.conv,
                    s_dst: &mut r.s,
                });
            }
            (Qwen35HexLayerOff::ShortConv { conv_off, conv_len }, LayerState::Recurrent(r)) => {
                let sc_bytes = *conv_len * 4;
                jobs.push(Job::ShortConv {
                    conv_src: &state_bytes[*conv_off..*conv_off + sc_bytes],
                    conv_dst: &mut r.conv,
                });
            }
            _ => unreachable!(),
        }
    }

    let run_job = |job: Job<'_>| match job {
        Job::KvHalf { src_bytes, src_cap, dst_cap, sliding, dst } => match layout.format {
            KvFormat::F16 => {
                let row_bytes = hd * 2;
                if !sliding || src_cap == dst_cap {
                    let live_slots = if sliding { pos.min(dst_cap) } else { pos };
                    for h in 0..n_kv {
                        let src_head = h * src_cap * row_bytes;
                        let dst_head = h * dst_cap * hd;
                        for p in 0..live_slots {
                            let s_off = src_head + p * row_bytes;
                            let d_off = dst_head + p * hd;
                            vhf_unpack_le_bytes_to_f16_row(
                                &src_bytes[s_off..s_off + row_bytes],
                                &mut dst[d_off..d_off + hd],
                            );
                        }
                    }
                } else {
                    let start = pos.saturating_sub(dst_cap);
                    for h in 0..n_kv {
                        let src_head = h * src_cap * row_bytes;
                        let dst_head = h * dst_cap * hd;
                        for p in start..pos {
                            let s_off = src_head + (p % src_cap) * row_bytes;
                            let d_off = dst_head + (p % dst_cap) * hd;
                            vhf_unpack_le_bytes_to_f16_row(
                                &src_bytes[s_off..s_off + row_bytes],
                                &mut dst[d_off..d_off + hd],
                            );
                        }
                    }
                }
            }
            KvFormat::Q8G32 => {
                if !sliding || src_cap == dst_cap {
                    let live_slots = if sliding { pos.min(dst_cap) } else { pos };
                    dequantize_hex_q8_buf_to_f16(src_bytes, n_kv, hd, src_cap, false, live_slots, dst);
                } else {
                    let sc_off = kv_q8_scale_offset(n_kv, src_cap, hd);
                    let sc_row_bytes = (hd / 32) * 2;
                    let src_q = &src_bytes[..sc_off];
                    let src_sc = &src_bytes[sc_off..];
                    let start = pos.saturating_sub(dst_cap);
                    for h in 0..n_kv {
                        for p in start..pos {
                            let ss = p % src_cap;
                            let ds = p % dst_cap;
                            let qo = (h * src_cap + ss) * hd;
                            let so = (h * src_cap + ss) * sc_row_bytes;
                            let d_off = (h * dst_cap + ds) * hd;
                            dequantize_q8g32_row_to_f16(
                                &src_q[qo..qo + hd],
                                &src_sc[so..so + sc_row_bytes],
                                &mut dst[d_off..d_off + hd],
                            );
                        }
                    }
                }
            }
        },
        Job::DeltaNet { conv_src, s_src, conv_dst, s_dst } => {
            copy_le_bytes_to_f32(conv_src, conv_dst);
            copy_le_bytes_to_f32(s_src, s_dst);
        }
        Job::ShortConv { conv_src, conv_dst } => {
            copy_le_bytes_to_f32(conv_src, conv_dst);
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

    if logits.is_empty() {
        out.logits.clear();
    } else {
        out.logits.resize(logits.len(), 0.0);
        out.logits.copy_from_slice(logits);
    }
    Ok(())
}

