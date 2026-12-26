use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HexagonKvLayerDesc {
    pub k_off: usize,
    pub v_off: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub cap: usize,
    pub sliding: bool,
    pub format: KvFormat,
}

impl HexagonKvLayerDesc {
    #[inline]
    pub fn tensor_bytes(&self) -> usize {
        hex_kv_tensor_bytes(self.format, false, self.n_kv, self.cap, self.head_dim)
    }

    #[inline]
    pub fn scale_offset(&self) -> usize {
        kv_q8_scale_offset(self.n_kv, self.cap, self.head_dim)
    }
}

pub fn compute_gemma4_hexagon_kv_layout_with_format(
    cfg: &Gemma4Config,
    max_ctx: usize,
    fmt: KvFormat,
) -> (Vec<HexagonKvLayerDesc>, usize) {
    let first_shared = cfg.first_kv_shared_layer();
    let n_kv = cfg.num_key_value_heads;
    let mut layout = Vec::with_capacity(first_shared);
    let mut kv_cursor = 0u64;
    for l in 0..first_shared {
        let sliding = cfg.layer_types[l] == LayerType::Sliding;
        let cap = if sliding {
            (cfg.sliding_window + 32).min(max_ctx)
        } else {
            max_ctx
        };
        let head_dim = cfg.layer_head_dim(l);
        let bytes = hex_kv_tensor_bytes(fmt, false, n_kv, cap, head_dim) as u64;
        kv_cursor = align_up(kv_cursor, DATA_ALIGN);
        let k_off = kv_cursor as usize;
        kv_cursor += bytes;
        kv_cursor = align_up(kv_cursor, DATA_ALIGN);
        let v_off = kv_cursor as usize;
        kv_cursor += bytes;
        layout.push(HexagonKvLayerDesc {
            k_off,
            v_off,
            n_kv,
            head_dim,
            cap,
            sliding,
            format: fmt,
        });
    }
    let kv_total_bytes = align_up(kv_cursor, 4096) as usize;
    (layout, kv_total_bytes)
}

pub fn compute_gemma4_hexagon_kv_layout(
    cfg: &Gemma4Config,
    max_ctx: usize,
) -> (Vec<HexagonKvLayerDesc>, usize) {
    compute_gemma4_hexagon_kv_layout_with_format(cfg, max_ctx, KvFormat::F16)
}

#[inline]
pub fn pack_linear_f16_to_hvx_vhf(src: &[u16], dst_bytes: &mut [u8]) {
    debug_assert_eq!(src.len() % 64, 0);
    debug_assert_eq!(dst_bytes.len(), src.len() * 2);
    for (s64, d128) in src.chunks_exact(64).zip(dst_bytes.chunks_exact_mut(128)) {
        let lo = &s64[..32];
        let hi = &s64[32..64];
        for (k, out4) in d128.chunks_exact_mut(4).enumerate() {
            let w = (lo[k] as u32) | ((hi[k] as u32) << 16);
            out4.copy_from_slice(&w.to_le_bytes());
        }
    }
}

#[inline]
pub fn unpack_hvx_vhf_to_linear_f16(src_bytes: &[u8], dst: &mut [u16]) {
    debug_assert_eq!(dst.len() % 64, 0);
    debug_assert_eq!(src_bytes.len(), dst.len() * 2);
    for (s128, d64) in src_bytes.chunks_exact(128).zip(dst.chunks_exact_mut(64)) {
        let (lo, hi) = d64.split_at_mut(32);
        for (k, in4) in s128.chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes([in4[0], in4[1], in4[2], in4[3]]);
            lo[k] = w as u16;
            hi[k] = (w >> 16) as u16;
        }
    }
}

fn import_one_head_to_hex_slice(
    src_kv: &[u16],
    src_cap: usize,
    src_sliding: bool,
    desc: &HexagonKvLayerDesc,
    head: usize,
    pos: usize,
    dst: &mut [u8],
) {
    if pos == 0 {
        return;
    }
    let hd = desc.head_dim;
    let same_layout = src_cap == desc.cap && src_sliding == desc.sliding;
    if same_layout {
        let live_slots = if desc.sliding { pos.min(desc.cap) } else { pos };
        let elems = live_slots * hd;
        let so = head * src_cap * hd;
        pack_linear_f16_to_hvx_vhf(&src_kv[so..so + elems], &mut dst[..elems * 2]);
        return;
    }
    if !desc.sliding && !src_sliding {
        let elems = pos * hd;
        let so = head * src_cap * hd;
        pack_linear_f16_to_hvx_vhf(&src_kv[so..so + elems], &mut dst[..elems * 2]);
        return;
    }
    let src_start = if src_sliding { pos.saturating_sub(src_cap) } else { 0 };
    let start = if desc.sliding {
        src_start.max(pos.saturating_sub(desc.cap))
    } else {
        src_start
    };
    for p in start..pos {
        let ss = if src_sliding { p % src_cap } else { p };
        let ds = if desc.sliding { p % desc.cap } else { p };
        let so = (head * src_cap + ss) * hd;
        let db = ds * hd * 2;
        pack_linear_f16_to_hvx_vhf(&src_kv[so..so + hd], &mut dst[db..db + hd * 2]);
    }
}

fn import_one_layer_to_hex_slices(
    src: &KvLayerF16,
    desc: &HexagonKvLayerDesc,
    pos: usize,
    k_dst: &mut [u8],
    v_dst: &mut [u8],
) {
    let head_bytes = desc.cap * desc.head_dim * 2;
    for (h, (kh, vh)) in k_dst
        .chunks_exact_mut(head_bytes)
        .zip(v_dst.chunks_exact_mut(head_bytes))
        .enumerate()
    {
        import_one_head_to_hex_slice(&src.k, src.cap, src.sliding, desc, h, pos, kh);
        import_one_head_to_hex_slice(&src.v, src.cap, src.sliding, desc, h, pos, vh);
    }
}

pub fn import_gemma4_kv_to_hexagon_buf(
    st: &HandoffState,
    layout: &[HexagonKvLayerDesc],
    max_ctx: usize,
    sliding_window: usize,
    vocab_size: usize,
    kv_buf: &mut [u8],
) -> Result<(), String> {
    if st.arch != "gemma4" {
        return Err(format!("gemma4 hexagon import: arch mismatch {:?} != \"gemma4\"", st.arch));
    }
    if st.pos > max_ctx {
        return Err(format!("gemma4 hexagon import: pos {} exceeds max_ctx {}", st.pos, max_ctx));
    }
    if !st.logits.is_empty() && st.logits.len() != vocab_size {
        return Err(format!(
            "gemma4 hexagon import: logits len {} != vocab_size {}",
            st.logits.len(),
            vocab_size
        ));
    }
    if st.layers.len() != layout.len() {
        return Err(format!(
            "gemma4 hexagon import: layers len {} != producer count {}",
            st.layers.len(),
            layout.len()
        ));
    }

    for (l, (ls, desc)) in st.layers.iter().zip(layout.iter()).enumerate() {
        if desc.head_dim == 0 || desc.head_dim % 64 != 0 {
            return Err(format!(
                "gemma4 hexagon import: layer {l} head_dim {} must be a positive multiple of 64",
                desc.head_dim
            ));
        }
        let LayerState::Kv(src) = ls else {
            return Err(format!(
                "gemma4 hexagon import: layer {l} is not LayerState::Kv"
            ));
        };
        let src_expected = src.n_kv * src.cap * src.head_dim;
        if src.k.len() != src_expected || src.v.len() != src_expected {
            return Err(format!(
                "gemma4 hexagon import: layer {l} k/v len ({},{}) != expected {}",
                src.k.len(),
                src.v.len(),
                src_expected
            ));
        }
        let (src_n_kv, src_hd, src_cap, src_sliding) =
            (src.n_kv, src.head_dim, src.cap, src.sliding);
        if src_n_kv != desc.n_kv || src_hd != desc.head_dim {
            return Err(format!(
                "gemma4 hexagon import: layer {l} shape mismatch src=({src_n_kv},{src_hd}) dst=({},{})",
                desc.n_kv, desc.head_dim
            ));
        }
        let layer_bytes = desc.tensor_bytes();
        if desc.k_off.checked_add(layer_bytes).is_none_or(|end| end > kv_buf.len())
            || desc.v_off.checked_add(layer_bytes).is_none_or(|end| end > kv_buf.len())
        {
            return Err(format!(
                "gemma4 hexagon import: layer {l} offsets ({}, {}) + {} exceed kv_buf len {}",
                desc.k_off,
                desc.v_off,
                layer_bytes,
                kv_buf.len()
            ));
        }
        if !desc.sliding {
            if st.pos > desc.cap {
                return Err(format!(
                    "gemma4 hexagon import: full layer {l} pos {} > dst cap {}",
                    st.pos, desc.cap
                ));
            }
            if st.pos > src_cap {
                return Err(format!(
                    "gemma4 hexagon import: full layer {l} pos {} > src cap {src_cap}",
                    st.pos
                ));
            }
        } else if src_sliding {
            if st.pos > src_cap && src_cap < sliding_window {
                return Err(format!(
                    "gemma4 hexagon import: sliding layer {l} src cap {src_cap} < sliding_window {sliding_window} at pos {}",
                    st.pos
                ));
            }
        } else if st.pos > src_cap {
            return Err(format!(
                "gemma4 hexagon import: sliding layer {l} linear src cap {src_cap} < pos {}",
                st.pos
            ));
        }
    }

    let pos = st.pos;
    if pos == 0 || layout.is_empty() {
        return Ok(());
    }

    let monotonic = {
        let mut cur = 0usize;
        let mut ok = true;
        for d in layout {
            let b = d.tensor_bytes();
            if d.k_off < cur || d.v_off < d.k_off + b {
                ok = false;
                break;
            }
            cur = d.v_off + b;
        }
        ok
    };

    if monotonic {
        enum Task<'a> {
            F16Contiguous {
                src: &'a [u16],
                dst: &'a mut [u8],
            },
            F16Remap {
                src: &'a [u16],
                src_cap: usize,
                src_sliding: bool,
                desc: HexagonKvLayerDesc,
                head: usize,
                dst: &'a mut [u8],
            },
            Q8FromF16 {
                src: &'a [u16],
                src_cap: usize,
                src_sliding: bool,
                desc: HexagonKvLayerDesc,
                dst: &'a mut [u8],
            },
        }
        const SLOT_CHUNK: usize = 512;
        let mut small = Vec::with_capacity(layout.len() * 4);
        let mut big = Vec::new();
        let mut rem = kv_buf;
        let mut cur = 0usize;
        for (ls, &desc) in st.layers.iter().zip(layout.iter()) {
            let b = desc.tensor_bytes();
            let (_, r0) = rem.split_at_mut(desc.k_off - cur);
            let (k_dst, r1) = r0.split_at_mut(b);
            let (_, r2) = r1.split_at_mut(desc.v_off - (desc.k_off + b));
            let (v_dst, r3) = r2.split_at_mut(b);
            rem = r3;
            cur = desc.v_off + b;

            let target = if desc.sliding { &mut small } else { &mut big };
            match (desc.format, ls) {
                (KvFormat::F16, LayerState::Kv(src)) => {
                    let hd = desc.head_dim;
                    let head_bytes = desc.cap * hd * 2;
                    let direct_contiguous = (src.cap == desc.cap && src.sliding == desc.sliding)
                        || (!desc.sliding && !src.sliding);
                    let live_slots = if desc.sliding { pos.min(desc.cap) } else { pos };

                    for (src_all, dst_all) in [(src.k.as_slice(), k_dst), (src.v.as_slice(), v_dst)] {
                        for (h, dst_h) in dst_all.chunks_exact_mut(head_bytes).enumerate() {
                            if direct_contiguous {
                                let so = h * src.cap * hd;
                                let mut d_rem = &mut dst_h[..live_slots * hd * 2];
                                let mut s0 = 0usize;
                                while s0 < live_slots {
                                    let chunk = (live_slots - s0).min(SLOT_CHUNK);
                                    let elems = chunk * hd;
                                    let (d_c, d_rest) = d_rem.split_at_mut(elems * 2);
                                    d_rem = d_rest;
                                    target.push(Task::F16Contiguous {
                                        src: &src_all[so + s0 * hd..so + (s0 + chunk) * hd],
                                        dst: d_c,
                                    });
                                    s0 += chunk;
                                }
                            } else {
                                target.push(Task::F16Remap {
                                    src: src_all,
                                    src_cap: src.cap,
                                    src_sliding: src.sliding,
                                    desc,
                                    head: h,
                                    dst: dst_h,
                                });
                            }
                        }
                    }
                }
                (KvFormat::Q8G32, LayerState::Kv(src)) => {
                    target.push(Task::Q8FromF16 {
                        src: &src.k,
                        src_cap: src.cap,
                        src_sliding: src.sliding,
                        desc,
                        dst: k_dst,
                    });
                    target.push(Task::Q8FromF16 {
                        src: &src.v,
                        src_cap: src.cap,
                        src_sliding: src.sliding,
                        desc,
                        dst: v_dst,
                    });
                }
                _ => unreachable!(),
            }
        }
        small.append(&mut big);

        let run_task = |t: Task<'_>| match t {
            Task::F16Contiguous { src, dst } => pack_linear_f16_to_hvx_vhf(src, dst),
            Task::F16Remap { src, src_cap, src_sliding, desc, head, dst } => {
                import_one_head_to_hex_slice(src, src_cap, src_sliding, &desc, head, pos, dst);
            }
            Task::Q8FromF16 { src, src_cap, src_sliding, desc, dst } => {
                quantize_f16_to_hex_q8_buf(
                    src,
                    desc.n_kv,
                    desc.head_dim,
                    src_cap,
                    src_sliding,
                    desc.cap,
                    desc.sliding,
                    pos,
                    dst,
                );
            }
        };

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(small.len().max(1));
        if n_threads <= 1 {
            for t in small {
                run_task(t);
            }
        } else {
            let mut buckets: Vec<Vec<Task<'_>>> = (0..n_threads).map(|_| Vec::new()).collect();
            let mut loads = vec![0usize; n_threads];
            for t in small.into_iter().rev() {
                let w = match &t {
                    Task::F16Contiguous { src, .. } => src.len(),
                    Task::F16Remap { desc, .. } => pos.min(desc.cap) * desc.head_dim,
                    Task::Q8FromF16 { desc, .. } => {
                        desc.n_kv * pos.min(desc.cap) * desc.head_dim
                    }
                };
                let bi = loads.iter().enumerate().min_by_key(|&(_, &l)| l).unwrap().0;
                loads[bi] += w;
                buckets[bi].push(t);
            }
            std::thread::scope(|s| {
                for bucket in buckets {
                    s.spawn(move || {
                        for t in bucket {
                            run_task(t);
                        }
                    });
                }
            });
        }
    } else {
        for (ls, desc) in st.layers.iter().zip(layout.iter()) {
            let b = desc.tensor_bytes();
            let (k_dst, v_dst) = if desc.k_off < desc.v_off {
                let (head, tail) = kv_buf.split_at_mut(desc.v_off);
                (&mut head[desc.k_off..desc.k_off + b], &mut tail[..b])
            } else {
                let (head, tail) = kv_buf.split_at_mut(desc.k_off);
                (&mut tail[..b], &mut head[desc.v_off..desc.v_off + b])
            };
            match (desc.format, ls) {
                (KvFormat::F16, LayerState::Kv(src)) => {
                    import_one_layer_to_hex_slices(src, desc, pos, k_dst, v_dst);
                }
                (KvFormat::Q8G32, LayerState::Kv(src)) => {
                    quantize_f16_to_hex_q8_buf(
                        &src.k, desc.n_kv, desc.head_dim, src.cap, src.sliding, desc.cap, desc.sliding, pos, k_dst,
                    );
                    quantize_f16_to_hex_q8_buf(
                        &src.v, desc.n_kv, desc.head_dim, src.cap, src.sliding, desc.cap, desc.sliding, pos, v_dst,
                    );
                }
                _ => unreachable!(),
            }
        }
    }

    Ok(())
}

pub fn export_gemma4_kv_from_hexagon_buf(
    kv_buf: &[u8],
    layout: &[HexagonKvLayerDesc],
    pos: usize,
    logits: &[f32],
    out: &mut HandoffState,
) -> Result<(), String> {
    for (l, desc) in layout.iter().enumerate() {
        if desc.head_dim == 0 || desc.head_dim % 64 != 0 {
            return Err(format!(
                "gemma4 hexagon export: layer {l} head_dim {} must be a positive multiple of 64",
                desc.head_dim
            ));
        }
        if !desc.sliding && pos > desc.cap {
            return Err(format!(
                "gemma4 hexagon export: full layer {l} pos {} > cap {}",
                pos, desc.cap
            ));
        }
        let b = desc.tensor_bytes();
        if desc.k_off.checked_add(b).is_none_or(|end| end > kv_buf.len())
            || desc.v_off.checked_add(b).is_none_or(|end| end > kv_buf.len())
        {
            return Err(format!(
                "gemma4 hexagon export: layer {l} offsets ({}, {}) + {} exceed kv_buf len {}",
                desc.k_off,
                desc.v_off,
                b,
                kv_buf.len()
            ));
        }
    }

    out.arch.clear();
    out.arch.push_str("gemma4");
    out.pos = pos;
    out.rope_delta = 0;
    out.logits.resize(logits.len(), 0.0);
    out.logits.copy_from_slice(logits);

    out.layers.truncate(layout.len());
    for (l, desc) in layout.iter().enumerate() {
        if l < out.layers.len() {
            match &mut out.layers[l] {
                LayerState::Kv(kv) => kv.reshape(desc.n_kv, desc.head_dim, desc.cap, desc.sliding),
                slot => *slot = LayerState::Kv(KvLayerF16::new(desc.n_kv, desc.head_dim, desc.cap, desc.sliding)),
            }
        } else {
            out.layers.push(LayerState::Kv(KvLayerF16::new(
                desc.n_kv,
                desc.head_dim,
                desc.cap,
                desc.sliding,
            )));
        }
    }

    if pos == 0 || layout.is_empty() {
        return Ok(());
    }

    enum Task<'a> {
        F16 {
            src: &'a [u8],
            dst: &'a mut [u16],
        },
        Q8Dequant {
            src: &'a [u8],
            desc: HexagonKvLayerDesc,
            dst: &'a mut [u16],
        },
    }
    const SLOT_CHUNK: usize = 512;
    let mut small = Vec::with_capacity(layout.len() * 4);
    let mut big = Vec::new();
    for (ls, &desc) in out.layers.iter_mut().zip(layout.iter()) {
        let LayerState::Kv(kv) = ls else { unreachable!() };
        let b = desc.tensor_bytes();
        let k_src = &kv_buf[desc.k_off..desc.k_off + b];
        let v_src = &kv_buf[desc.v_off..desc.v_off + b];
        let target = if desc.sliding { &mut small } else { &mut big };
        match desc.format {
            KvFormat::F16 => {
                let hd = desc.head_dim;
                let head_elems = desc.cap * hd;
                let live_slots = if desc.sliding { pos.min(desc.cap) } else { pos };
                for (src_all, dst_all) in [(k_src, kv.k.as_mut_slice()), (v_src, kv.v.as_mut_slice())] {
                    for (h, dst_h) in dst_all.chunks_exact_mut(head_elems).enumerate() {
                        let s_base = h * head_elems * 2;
                        let mut d_rem = &mut dst_h[..live_slots * hd];
                        let mut s0 = 0usize;
                        while s0 < live_slots {
                            let chunk = (live_slots - s0).min(SLOT_CHUNK);
                            let elems = chunk * hd;
                            let (d_c, d_rest) = d_rem.split_at_mut(elems);
                            d_rem = d_rest;
                            target.push(Task::F16 {
                                src: &src_all[s_base + s0 * hd * 2..s_base + (s0 + chunk) * hd * 2],
                                dst: d_c,
                            });
                            s0 += chunk;
                        }
                    }
                }
            }
            KvFormat::Q8G32 => {
                target.push(Task::Q8Dequant { src: k_src, desc, dst: kv.k.as_mut_slice() });
                target.push(Task::Q8Dequant { src: v_src, desc, dst: kv.v.as_mut_slice() });
            }
        }
    }
    small.append(&mut big);

    let run_task = |t: Task<'_>| match t {
        Task::F16 { src, dst } => unpack_hvx_vhf_to_linear_f16(src, dst),
        Task::Q8Dequant { src, desc, dst } => {
            dequantize_hex_q8_buf_to_f16(src, desc.n_kv, desc.head_dim, desc.cap, desc.sliding, pos, dst);
        }
    };

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(small.len().max(1));
    if n_threads <= 1 {
        for t in small {
            run_task(t);
        }
    } else {
        let mut buckets: Vec<Vec<Task<'_>>> = (0..n_threads).map(|_| Vec::new()).collect();
        let mut loads = vec![0usize; n_threads];
        for t in small.into_iter().rev() {
            let w = match &t {
                Task::F16 { dst, .. } => dst.len(),
                Task::Q8Dequant { desc, .. } => desc.n_kv * pos.min(desc.cap) * desc.head_dim,
            };
            let bi = loads.iter().enumerate().min_by_key(|&(_, &l)| l).unwrap().0;
            loads[bi] += w;
            buckets[bi].push(t);
        }
        std::thread::scope(|s| {
            for bucket in buckets {
                s.spawn(move || {
                    for t in bucket {
                        run_task(t);
                    }
                });
            }
        });
    }

    Ok(())
}

pub use aegon_core::mtp::MtpKvSlots;

pub fn gemma4_mtp_kv_layer_indices(
    layout: &[HexagonKvLayerDesc],
) -> Result<(usize, usize), String> {
    let last_sliding = layout
        .iter()
        .enumerate()
        .rev()
        .find(|(_, d)| d.sliding)
        .map(|(i, _)| i)
        .ok_or_else(|| "gemma4 read_mtp_kv: no non-shared sliding KV layer".to_string())?;
    let last_full = layout
        .iter()
        .enumerate()
        .rev()
        .find(|(_, d)| !d.sliding)
        .map(|(i, _)| i)
        .ok_or_else(|| "gemma4 read_mtp_kv: no non-shared full KV layer".to_string())?;
    Ok((last_sliding, last_full))
}

pub(super) fn validate_mtp_kv_range(
    sw_desc: &HexagonKvLayerDesc,
    fl_desc: &HexagonKvLayerDesc,
    sliding_window: usize,
    pos: usize,
    from: usize,
    to: usize,
) -> Result<(), String> {
    if from > to {
        return Err(format!("gemma4 read_mtp_kv: invalid range from={from} > to={to}"));
    }
    if to > pos {
        return Err(format!(
            "gemma4 read_mtp_kv: requested end {to} exceeds current session pos {pos}"
        ));
    }
    if from == to {
        return Ok(());
    }
    let eff_sw = if sliding_window > 0 {
        sliding_window.min(sw_desc.cap)
    } else {
        sw_desc.cap
    };
    let earliest_live = pos.saturating_sub(eff_sw);
    if from < earliest_live {
        return Err(format!(
            "gemma4 read_mtp_kv: position {from} already evicted from sliding window (pos={pos}, sliding_window={eff_sw}, earliest_live={earliest_live})"
        ));
    }
    if to > fl_desc.cap {
        return Err(format!(
            "gemma4 read_mtp_kv: end {to} exceeds full-layer KV capacity {}",
            fl_desc.cap
        ));
    }
    Ok(())
}

#[inline]
pub(super) fn gemma4_mtp_kv_raw_row_bytes(fmt: KvFormat, head_dim: usize) -> usize {
    match fmt {
        KvFormat::Q8G32 => head_dim + (head_dim / 32) * 2,
        KvFormat::F16 => head_dim * 2,
    }
}

pub fn unpack_gemma4_mtp_kv_raw(
    raw: &[u8],
    sw_desc: &HexagonKvLayerDesc,
    fl_desc: &HexagonKvLayerDesc,
    n_slots: usize,
    out: &mut MtpKvSlots,
) -> Result<(), String> {
    if sw_desc.format != fl_desc.format {
        return Err(format!(
            "gemma4 read_mtp_kv: sliding format {:?} != full format {:?}",
            sw_desc.format, fl_desc.format
        ));
    }
    let fmt = sw_desc.format;
    let sw_elems = n_slots * sw_desc.n_kv * sw_desc.head_dim;
    let fl_elems = n_slots * fl_desc.n_kv * fl_desc.head_dim;
    let sw_bytes = n_slots * sw_desc.n_kv * gemma4_mtp_kv_raw_row_bytes(fmt, sw_desc.head_dim);
    let fl_bytes = n_slots * fl_desc.n_kv * gemma4_mtp_kv_raw_row_bytes(fmt, fl_desc.head_dim);
    let need_bytes = 2 * (sw_bytes + fl_bytes);
    if raw.len() < need_bytes {
        return Err(format!(
            "gemma4 read_mtp_kv: raw buffer too small ({} < {need_bytes})",
            raw.len()
        ));
    }
    out.sliding_k.resize(sw_elems, 0.0f32);
    out.sliding_v.resize(sw_elems, 0.0f32);
    out.full_k.resize(fl_elems, 0.0f32);
    out.full_v.resize(fl_elems, 0.0f32);

    let mut off = 0usize;
    match fmt {
        KvFormat::F16 => {
            let mut tmp_f16 = vec![0u16; sw_desc.head_dim.max(fl_desc.head_dim)];
            for (dst, n_kv, hd) in [
                (out.sliding_k.as_mut_slice(), sw_desc.n_kv, sw_desc.head_dim),
                (out.sliding_v.as_mut_slice(), sw_desc.n_kv, sw_desc.head_dim),
                (out.full_k.as_mut_slice(), fl_desc.n_kv, fl_desc.head_dim),
                (out.full_v.as_mut_slice(), fl_desc.n_kv, fl_desc.head_dim),
            ] {
                let row_bytes = hd * 2;
                let row_f16 = &mut tmp_f16[..hd];
                for s in 0..n_slots {
                    for h in 0..n_kv {
                        unpack_hvx_vhf_to_linear_f16(&raw[off..off + row_bytes], row_f16);
                        off += row_bytes;
                        let base = (s * n_kv + h) * hd;
                        for d in 0..hd {
                            dst[base + d] = f16_to_f32(row_f16[d]);
                        }
                    }
                }
            }
        }
        KvFormat::Q8G32 => {
            for (dst, n_kv, hd) in [
                (out.sliding_k.as_mut_slice(), sw_desc.n_kv, sw_desc.head_dim),
                (out.sliding_v.as_mut_slice(), sw_desc.n_kv, sw_desc.head_dim),
                (out.full_k.as_mut_slice(), fl_desc.n_kv, fl_desc.head_dim),
                (out.full_v.as_mut_slice(), fl_desc.n_kv, fl_desc.head_dim),
            ] {
                let sc_row_bytes = (hd / 32) * 2;
                for s in 0..n_slots {
                    for h in 0..n_kv {
                        let q_row = &raw[off..off + hd];
                        off += hd;
                        let sc_row = &raw[off..off + sc_row_bytes];
                        off += sc_row_bytes;
                        let base = (s * n_kv + h) * hd;
                        crate::dequantize_q8g32_row_to_f32(
                            q_row,
                            sc_row,
                            &mut dst[base..base + hd],
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn read_gemma4_mtp_kv_from_buf(
    kv_buf: &[u8],
    layout: &[HexagonKvLayerDesc],
    sliding_window: usize,
    pos: usize,
    from: usize,
    to: usize,
    out: &mut MtpKvSlots,
) -> Result<(), String> {
    let (sw_idx, fl_idx) = gemma4_mtp_kv_layer_indices(layout)?;
    let sw_desc = &layout[sw_idx];
    let fl_desc = &layout[fl_idx];
    validate_mtp_kv_range(sw_desc, fl_desc, sliding_window, pos, from, to)?;
    let n_slots = to - from;
    if n_slots == 0 {
        out.sliding_k.clear();
        out.sliding_v.clear();
        out.full_k.clear();
        out.full_v.clear();
        return Ok(());
    }
    for desc in [sw_desc, fl_desc] {
        let b = desc.tensor_bytes();
        if desc.k_off.checked_add(b).is_none_or(|e| e > kv_buf.len())
            || desc.v_off.checked_add(b).is_none_or(|e| e > kv_buf.len())
        {
            return Err("gemma4 read_mtp_kv: kv_buf smaller than layer layout".into());
        }
    }

    let sw_elems = n_slots * sw_desc.n_kv * sw_desc.head_dim;
    let fl_elems = n_slots * fl_desc.n_kv * fl_desc.head_dim;
    out.sliding_k.resize(sw_elems, 0.0f32);
    out.sliding_v.resize(sw_elems, 0.0f32);
    out.full_k.resize(fl_elems, 0.0f32);
    out.full_v.resize(fl_elems, 0.0f32);

    let mut tmp_f16 = vec![0u16; sw_desc.head_dim.max(fl_desc.head_dim)];
    let mut extract_layer = |desc: &HexagonKvLayerDesc, is_v: bool, dst: &mut [f32]| {
        let base_off = if is_v { desc.v_off } else { desc.k_off };
        let hd = desc.head_dim;
        match desc.format {
            KvFormat::F16 => {
                let row_bytes = hd * 2;
                let head_bytes = desc.cap * row_bytes;
                let row_f16 = &mut tmp_f16[..hd];
                for s in 0..n_slots {
                    let p = from + s;
                    let phys = if desc.sliding { p % desc.cap } else { p };
                    for h in 0..desc.n_kv {
                        let src_off = base_off + h * head_bytes + phys * row_bytes;
                        unpack_hvx_vhf_to_linear_f16(&kv_buf[src_off..src_off + row_bytes], row_f16);
                        let dst_base = (s * desc.n_kv + h) * hd;
                        for d in 0..hd {
                            dst[dst_base + d] = f16_to_f32(row_f16[d]);
                        }
                    }
                }
            }
            KvFormat::Q8G32 => {
                let sc_base = base_off + desc.scale_offset();
                let sc_row_bytes = (hd / 32) * 2;
                for s in 0..n_slots {
                    let p = from + s;
                    let phys = if desc.sliding { p % desc.cap } else { p };
                    for h in 0..desc.n_kv {
                        let q_off = base_off + (h * desc.cap + phys) * hd;
                        let sc_off = sc_base + (h * desc.cap + phys) * sc_row_bytes;
                        let dst_base = (s * desc.n_kv + h) * hd;
                        dequantize_q8g32_row_to_f32(
                            &kv_buf[q_off..q_off + hd],
                            &kv_buf[sc_off..sc_off + sc_row_bytes],
                            &mut dst[dst_base..dst_base + hd],
                        );
                    }
                }
            }
        }
    };
    extract_layer(sw_desc, false, &mut out.sliding_k);
    extract_layer(sw_desc, true, &mut out.sliding_v);
    extract_layer(fl_desc, false, &mut out.full_k);
    extract_layer(fl_desc, true, &mut out.full_v);
    Ok(())
}

