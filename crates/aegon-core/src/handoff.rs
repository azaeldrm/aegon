use crate::quant::f16_to_f32;

#[derive(Clone, Debug, Default)]
pub struct KvLayerF16 {
    pub n_kv: usize,
    pub head_dim: usize,
    pub cap: usize,
    pub sliding: bool,
    pub k: Vec<u16>,
    pub v: Vec<u16>,
}

impl KvLayerF16 {
    pub fn new(n_kv: usize, head_dim: usize, cap: usize, sliding: bool) -> Self {
        let n = n_kv * cap * head_dim;
        Self { n_kv, head_dim, cap, sliding, k: vec![0; n], v: vec![0; n] }
    }

    pub fn reshape(&mut self, n_kv: usize, head_dim: usize, cap: usize, sliding: bool) {
        self.n_kv = n_kv;
        self.head_dim = head_dim;
        self.cap = cap;
        self.sliding = sliding;
        let n = n_kv * cap * head_dim;
        self.k.resize(n, 0);
        self.v.resize(n, 0);
    }

    #[inline]
    pub fn live_range(&self, pos: usize) -> std::ops::Range<usize> {
        let start = if self.sliding { pos.saturating_sub(self.cap) } else { 0 };
        start..pos
    }

    #[inline]
    pub fn slot(&self, p: usize) -> usize {
        if self.sliding { p % self.cap } else { p }
    }

    #[inline]
    pub fn offset(&self, head: usize, slot: usize) -> usize {
        (head * self.cap + slot) * self.head_dim
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvFormat {
    #[default]
    F16,
    Q8G32,
}

#[derive(Clone, Debug, Default)]
pub struct KvLayerQ8 {
    pub n_kv: usize,
    pub head_dim: usize,
    pub cap: usize,
    pub sliding: bool,
    pub k: Vec<u8>,
    pub v: Vec<u8>,
    pub k_sc: Vec<u16>,
    pub v_sc: Vec<u16>,
}

impl KvLayerQ8 {
    pub fn new(n_kv: usize, head_dim: usize, cap: usize, sliding: bool) -> Self {
        let mut kv = Self::default();
        kv.reshape(n_kv, head_dim, cap, sliding);
        kv
    }

    pub fn reshape(&mut self, n_kv: usize, head_dim: usize, cap: usize, sliding: bool) {
        debug_assert_eq!(head_dim % 64, 0, "Q8_G32 KV needs head_dim % 64 == 0");
        self.n_kv = n_kv;
        self.head_dim = head_dim;
        self.cap = cap;
        self.sliding = sliding;
        let n = n_kv * cap * head_dim;
        self.k.resize(n, 0);
        self.v.resize(n, 0);
        self.k_sc.resize(n / 32, 0);
        self.v_sc.resize(n / 32, 0);
    }
}

#[inline]
pub fn kv_q8_scale_offset(n_kv: usize, cap: usize, head_dim: usize) -> usize {
    (n_kv * cap * head_dim).next_multiple_of(128)
}

#[inline]
pub fn kv_q8_tensor_bytes(n_kv: usize, cap: usize, head_dim: usize) -> usize {
    kv_q8_scale_offset(n_kv, cap, head_dim) + n_kv * cap * (head_dim / 32) * 2
}

#[derive(Clone, Debug, Default)]
pub struct RecurrentLayerState {
    pub conv: Vec<f32>,
    pub s: Vec<f32>,
}

#[derive(Clone, Debug)]
pub enum LayerState {
    Kv(KvLayerF16),
    KvQ8(KvLayerQ8),
    Recurrent(RecurrentLayerState),
    None,
}

#[derive(Clone, Debug, Default)]
pub struct HandoffState {
    pub arch: String,
    pub pos: usize,
    pub rope_delta: i64,
    pub layers: Vec<LayerState>,
    pub logits: Vec<f32>,
}

impl HandoffState {
    pub fn payload_bytes(&self) -> usize {
        let mut b = self.logits.len() * 4;
        for l in &self.layers {
            match l {
                LayerState::Kv(kv) => b += (kv.k.len() + kv.v.len()) * 2,
                LayerState::KvQ8(kv) => {
                    b += kv.k.len() + kv.v.len() + (kv.k_sc.len() + kv.v_sc.len()) * 2
                }
                LayerState::Recurrent(r) => b += (r.conv.len() + r.s.len()) * 4,
                LayerState::None => {}
            }
        }
        b
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HandoffPhaseTimings {
    pub gpu_ms: f64,
    pub memcpy_ms: f64,
    pub sync_ms: f64,
    pub used_gpu: bool,
}

impl HandoffPhaseTimings {
    #[inline]
    pub fn total_ms(&self) -> f64 {
        self.gpu_ms + self.memcpy_ms + self.sync_ms
    }

    #[inline]
    pub fn add_assign(&mut self, other: Self) {
        self.gpu_ms += other.gpu_ms;
        self.memcpy_ms += other.memcpy_ms;
        self.sync_ms += other.sync_ms;
        self.used_gpu = self.used_gpu || other.used_gpu;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VhfLayerSpec {
    pub n_kv: usize,
    pub head_dim: usize,
    pub cap: usize,
    pub sliding: bool,
    pub format: KvFormat,
}

pub enum VhfLayerRef<'a> {
    Kv {
        n_kv: usize,
        head_dim: usize,
        cap: usize,
        head_stride_slots: usize,
        live_slots: usize,
        sliding: bool,
        k: &'a [u8],
        v: &'a [u8],
    },
    KvQ8 {
        n_kv: usize,
        head_dim: usize,
        cap: usize,
        head_stride_slots: usize,
        live_slots: usize,
        sliding: bool,
        k: &'a [u8],
        v: &'a [u8],
        k_sc: &'a [u8],
        v_sc: &'a [u8],
    },
    Recurrent {
        conv_bytes: &'a [u8],
        s_bytes: &'a [u8],
    },
    None,
}

pub struct VhfTransferView<'a> {
    pub arch: &'a str,
    pub pos: usize,
    pub rope_delta: i64,
    pub layers: &'a [VhfLayerRef<'a>],
    pub logits: &'a [f32],
}

impl VhfTransferView<'_> {
    pub fn live_payload_bytes(&self) -> u64 {
        let mut b = (self.logits.len() * 4) as u64;
        for l in self.layers {
            match l {
                VhfLayerRef::Kv { n_kv, head_dim, live_slots, .. } => {
                    b += (2 * (*n_kv) * (*live_slots) * (*head_dim) * 2) as u64;
                }
                VhfLayerRef::KvQ8 { n_kv, head_dim, live_slots, .. } => {
                    b += (2 * (*n_kv) * (*live_slots) * (*head_dim + *head_dim / 16)) as u64;
                }
                VhfLayerRef::Recurrent { conv_bytes, s_bytes } => {
                    b += (conv_bytes.len() + s_bytes.len()) as u64;
                }
                VhfLayerRef::None => {}
            }
        }
        b
    }
}

#[inline]
pub fn kv_slot_runs(
    positions: std::ops::Range<usize>,
    cap: usize,
    sliding: bool,
) -> (std::ops::Range<usize>, Option<std::ops::Range<usize>>) {
    let len = positions.len();
    if len == 0 {
        return (0..0, None);
    }
    if !sliding {
        return (positions, None);
    }
    let s0 = positions.start % cap;
    if s0 + len <= cap {
        (s0..s0 + len, None)
    } else {
        (s0..cap, Some(0..s0 + len - cap))
    }
}

#[inline]
pub fn pack_f16_to_vhf_bytes(src: &[u16], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % 64, 0);
    debug_assert_eq!(dst.len(), src.len() * 2);
    for (s64, d128) in src.chunks_exact(64).zip(dst.chunks_exact_mut(128)) {
        let lo = &s64[..32];
        let hi = &s64[32..64];
        for (k, out4) in d128.chunks_exact_mut(4).enumerate() {
            let w = (lo[k] as u32) | ((hi[k] as u32) << 16);
            out4.copy_from_slice(&w.to_le_bytes());
        }
    }
}

#[inline]
pub fn unpack_vhf_bytes_to_f16(src: &[u8], dst: &mut [u16]) {
    debug_assert_eq!(dst.len() % 64, 0);
    debug_assert_eq!(src.len(), dst.len() * 2);
    for (s128, d64) in src.chunks_exact(128).zip(dst.chunks_exact_mut(64)) {
        let (lo, hi) = d64.split_at_mut(32);
        for (k, in4) in s128.chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes([in4[0], in4[1], in4[2], in4[3]]);
            lo[k] = w as u16;
            hi[k] = (w >> 16) as u16;
        }
    }
}

pub trait KvStateHandoff {
    fn handoff_arch(&self) -> &'static str;
    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String>;
    fn import_state(&mut self, st: &HandoffState) -> Result<(), String>;

    fn accepts_q8_state(&self) -> bool {
        false
    }

    fn export_state_q8(&mut self, _out: &mut HandoffState) -> Result<bool, String> {
        Ok(false)
    }

    fn supports_vhf_handoff(&self) -> bool {
        false
    }

    fn vhf_layer_specs(&self) -> Option<Vec<Option<VhfLayerSpec>>> {
        None
    }

    fn export_vhf_with(
        &mut self,
        _dst_specs: Option<&[Option<VhfLayerSpec>]>,
        _consumer: &mut dyn FnMut(&VhfTransferView<'_>) -> Result<Option<HandoffPhaseTimings>, String>,
    ) -> Result<Option<(HandoffPhaseTimings, u64)>, String> {
        Ok(None)
    }

    fn prepare_vhf_export(&mut self, _end_pos: usize, _dst_specs: Option<&[Option<VhfLayerSpec>]>) {}

    fn import_vhf(
        &mut self,
        _view: &VhfTransferView<'_>,
    ) -> Result<Option<HandoffPhaseTimings>, String> {
        Ok(None)
    }

    fn last_handoff_phases(&self) -> HandoffPhaseTimings {
        HandoffPhaseTimings::default()
    }
}

pub fn copy_kv_remap(src: &KvLayerF16, dst: &mut KvLayerF16, pos: usize) -> Result<(), String> {
    if src.n_kv != dst.n_kv || src.head_dim != dst.head_dim {
        return Err(format!(
            "kv shape mismatch: src n_kv={} hd={} dst n_kv={} hd={}",
            src.n_kv, src.head_dim, dst.n_kv, dst.head_dim
        ));
    }
    let live = src.live_range(pos);
    if !dst.sliding && pos > dst.cap {
        return Err(format!("kv destination cap {} < pos {}", dst.cap, pos));
    }
    let hd = src.head_dim;
    let same_layout = src.cap == dst.cap && src.sliding == dst.sliding;
    for h in 0..src.n_kv {
        if same_layout && !src.sliding {
            let o = src.offset(h, 0);
            let n = pos * hd;
            dst.k[o..o + n].copy_from_slice(&src.k[o..o + n]);
            dst.v[o..o + n].copy_from_slice(&src.v[o..o + n]);
            continue;
        }
        let start = if dst.sliding { live.start.max(pos.saturating_sub(dst.cap)) } else { live.start };
        for p in start..pos {
            let so = src.offset(h, src.slot(p));
            let d_o = dst.offset(h, dst.slot(p));
            dst.k[d_o..d_o + hd].copy_from_slice(&src.k[so..so + hd]);
            dst.v[d_o..d_o + hd].copy_from_slice(&src.v[so..so + hd]);
        }
    }
    Ok(())
}

#[inline(always)]
pub fn f32_to_f16_fast(x: f32) -> u16 {
    let f32infty: u32 = 255 << 23;
    let f16max: u32 = (127 + 16) << 23;
    let denorm_magic_bits: u32 = ((127 - 15) + (23 - 10) + 1) << 23;
    let sign_mask: u32 = 0x8000_0000;
    let bits = x.to_bits();
    let sign = bits & sign_mask;
    let f = bits ^ sign;
    let o: u32 = if f >= f16max {
        if f > f32infty { 0x7e00 } else { 0x7c00 }
    } else if f < (113 << 23) {
        let v = f32::from_bits(f) + f32::from_bits(denorm_magic_bits);
        v.to_bits().wrapping_sub(denorm_magic_bits)
    } else {
        let mant_odd = (f >> 13) & 1;
        let f2 = f.wrapping_add(((15u32.wrapping_sub(127)) << 23).wrapping_add(0xfff));
        f2.wrapping_add(mant_odd) >> 13
    };
    (o | (sign >> 16)) as u16
}

pub fn q8g32_to_f16_head_major(
    q8: &[u32],
    sc: &[u32],
    n_kv: usize,
    hd: usize,
    src_cap: usize,
    src_sliding: bool,
    dst_cap: usize,
    dst_sliding: bool,
    positions: std::ops::Range<usize>,
    out: &mut [u16],
) {
    debug_assert!(hd % 64 == 0, "Q8_G32 KV needs head_dim % 64 == 0");
    let kv_dim = n_kv * hd;
    let q8_stride = kv_dim / 4;
    let sc_stride = kv_dim / 64;
    let hd_q8 = hd / 4;
    let hd_sc = hd / 64;
    for p in positions {
        let ss = if src_sliding { p % src_cap } else { p };
        let ds = if dst_sliding { p % dst_cap } else { p };
        for h in 0..n_kv {
            let qrow = &q8[ss * q8_stride + h * hd_q8..ss * q8_stride + (h + 1) * hd_q8];
            let srow = &sc[ss * sc_stride + h * hd_sc..ss * sc_stride + (h + 1) * hd_sc];
            let o = (h * dst_cap + ds) * hd;
            let dst = &mut out[o..o + hd];
            for (g, d32) in dst.chunks_exact_mut(32).enumerate() {
                let sw = srow[g >> 1];
                let amax = f16_to_f32(if g & 1 == 0 { sw as u16 } else { (sw >> 16) as u16 });
                let s = amax * (1.0 / 127.0);
                let words = &qrow[g * 8..g * 8 + 8];
                for (w, d4) in words.iter().zip(d32.chunks_exact_mut(4)) {
                    let b = w.to_le_bytes();
                    for i in 0..4 {
                        let q = (b[i] as i8).max(-127) as f32;
                        d4[i] = f32_to_f16_fast(q * s);
                    }
                }
            }
        }
    }
}

pub fn f16_head_major_to_q8g32(
    src: &[u16],
    n_kv: usize,
    hd: usize,
    src_cap: usize,
    src_sliding: bool,
    dst_cap: usize,
    dst_sliding: bool,
    positions: std::ops::Range<usize>,
    q8: &mut [u32],
    sc: &mut [u32],
) {
    debug_assert!(hd % 64 == 0, "Q8_G32 KV needs head_dim % 64 == 0");
    let kv_dim = n_kv * hd;
    let q8_stride = kv_dim / 4;
    let sc_stride = kv_dim / 64;
    let hd_q8 = hd / 4;
    let hd_sc = hd / 64;
    let mut tmp = [0f32; 32];
    for p in positions {
        let ss = if src_sliding { p % src_cap } else { p };
        let ds = if dst_sliding { p % dst_cap } else { p };
        for h in 0..n_kv {
            let o = (h * src_cap + ss) * hd;
            let row = &src[o..o + hd];
            let qbase = ds * q8_stride + h * hd_q8;
            let sbase = ds * sc_stride + h * hd_sc;
            for g in 0..hd / 32 {
                let mut amax = 0f32;
                for i in 0..32 {
                    tmp[i] = f16_to_f32(row[g * 32 + i]);
                    amax = amax.max(tmp[i].abs());
                }
                let h16 = crate::quant::f32_to_f16(amax) as u32;
                let w = &mut sc[sbase + (g >> 1)];
                *w = if g & 1 == 0 { (*w & 0xffff_0000) | h16 } else { (*w & 0xffff) | (h16 << 16) };
                let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
                for j in 0..8 {
                    let mut b = [0u8; 4];
                    for i in 0..4 {
                        let v = (tmp[j * 4 + i] * inv).clamp(-1.0, 1.0) * 127.0;
                        b[i] = (v.round() as i8) as u8;
                    }
                    q8[qbase + g * 8 + j] = u32::from_le_bytes(b);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn q8g32_slot_to_head_major(
    q8: &[u32],
    sc: &[u32],
    n_kv: usize,
    hd: usize,
    src_cap: usize,
    src_sliding: bool,
    dst_cap: usize,
    dst_sliding: bool,
    positions: std::ops::Range<usize>,
    q8_out: &mut [u8],
    sc_out: &mut [u16],
) {
    debug_assert_eq!(hd % 64, 0);
    let (hw, sw) = (hd / 4, hd / 64);
    for p in positions {
        let ss = if src_sliding { p % src_cap } else { p };
        let ds = if dst_sliding { p % dst_cap } else { p };
        for h in 0..n_kv {
            let s = (ss * n_kv + h) * hw;
            let d = (h * dst_cap + ds) * hd;
            for (w, o) in q8[s..s + hw].iter().zip(q8_out[d..d + hd].chunks_exact_mut(4)) {
                o.copy_from_slice(&w.to_le_bytes());
            }
            let s = (ss * n_kv + h) * sw;
            let d = (h * dst_cap + ds) * (hd / 32);
            for (w, o) in sc[s..s + sw].iter().zip(sc_out[d..d + hd / 32].chunks_exact_mut(2)) {
                o[0] = *w as u16;
                o[1] = (*w >> 16) as u16;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn q8g32_head_to_slot_major(
    q8_in: &[u8],
    sc_in: &[u16],
    n_kv: usize,
    hd: usize,
    src_cap: usize,
    src_sliding: bool,
    dst_cap: usize,
    dst_sliding: bool,
    positions: std::ops::Range<usize>,
    q8: &mut [u32],
    sc: &mut [u32],
) {
    debug_assert_eq!(hd % 64, 0);
    let (hw, sw) = (hd / 4, hd / 64);
    for p in positions {
        let ss = if src_sliding { p % src_cap } else { p };
        let ds = if dst_sliding { p % dst_cap } else { p };
        for h in 0..n_kv {
            let s = (h * src_cap + ss) * hd;
            let d = (ds * n_kv + h) * hw;
            for (w, i) in q8[d..d + hw].iter_mut().zip(q8_in[s..s + hd].chunks_exact(4)) {
                *w = u32::from_le_bytes([i[0], i[1], i[2], i[3]]);
            }
            let s = (h * src_cap + ss) * (hd / 32);
            let d = (ds * n_kv + h) * sw;
            for (w, i) in sc[d..d + sw].iter_mut().zip(sc_in[s..s + hd / 32].chunks_exact(2)) {
                *w = i[0] as u32 | ((i[1] as u32) << 16);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16;

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn fast_f16_matches_reference() {
        let mut r = Lcg(7);
        for _ in 0..200_000 {
            let x = r.f() * 70000.0 * r.f().abs().powi(6);
            let (a, b) = (f32_to_f16_fast(x), f32_to_f16(x));
            assert!(a.abs_diff(b) <= 1, "x={x}");
            if a != b {
                let (ea, eb) = ((f16_to_f32(a) - x).abs(), (f16_to_f32(b) - x).abs());
                assert!(ea <= eb, "x={x} fast={a} ref={b}");
            }
        }
        for x in [0.0f32, -0.0, 1.0, -1.0, 65504.0, 65520.0, 1e-8, -6.2e-5, f32::INFINITY] {
            assert_eq!(f32_to_f16_fast(x), f32_to_f16(x), "x={x}");
        }
    }

    #[test]
    fn q8_roundtrip_with_ring_remap() {
        let (n_kv, hd, cap) = (2usize, 128usize, 16usize);
        let pos = 37usize;
        let mut r = Lcg(1);
        let mut canon = KvLayerF16::new(n_kv, hd, cap, true);
        for x in canon.k.iter_mut() {
            *x = f32_to_f16(r.f() * 3.0);
        }
        let words = cap * n_kv * hd / 4;
        let (mut q8, mut sc) = (vec![0u32; words], vec![0u32; cap * n_kv * hd / 64]);
        let live = canon.live_range(pos);
        f16_head_major_to_q8g32(&canon.k, n_kv, hd, cap, true, cap, true, live.clone(), &mut q8, &mut sc);
        let mut back = vec![0u16; canon.k.len()];
        q8g32_to_f16_head_major(&q8, &sc, n_kv, hd, cap, true, cap, true, live.clone(), &mut back);
        for p in live {
            for h in 0..n_kv {
                let o = canon.offset(h, canon.slot(p));
                for g in 0..hd / 32 {
                    let amax = (0..32).map(|i| f16_to_f32(canon.k[o + g * 32 + i]).abs()).fold(0f32, f32::max);
                    for i in 0..32 {
                        let a = f16_to_f32(canon.k[o + g * 32 + i]);
                        let b = f16_to_f32(back[o + g * 32 + i]);
                        assert!((a - b).abs() <= amax / 127.0 * 0.51 + 2e-3, "p={p} h={h} a={a} b={b}");
                    }
                }
            }
        }
    }

    #[test]
    fn q8_head_major_reorder_is_lossless() {
        let (n_kv, hd, vk_cap, hex_cap, pos) = (2usize, 128usize, 40usize, 16usize, 53usize);
        let mut r = Lcg(3);
        let mut q8: Vec<u32> = (0..vk_cap * n_kv * hd / 4).map(|_| (r.f() * 2e9) as i32 as u32).collect();
        let mut sc: Vec<u32> = (0..vk_cap * n_kv * hd / 64).map(|_| (r.f() * 2e9) as i32 as u32).collect();
        let live = pos - hex_cap..pos;
        let mut kv = KvLayerQ8::new(n_kv, hd, hex_cap, true);
        q8g32_slot_to_head_major(
            &q8, &sc, n_kv, hd, vk_cap, true, hex_cap, true, live.clone(), &mut kv.k, &mut kv.k_sc,
        );
        let mut f16s = vec![0u16; n_kv * hex_cap * hd];
        q8g32_to_f16_head_major(&q8, &sc, n_kv, hd, vk_cap, true, hex_cap, true, live.clone(), &mut f16s);
        for (i, &h) in f16s.iter().enumerate() {
            let amax = f16_to_f32(kv.k_sc[i / 32]);
            let x = (kv.k[i] as i8).max(-127) as f32 * (amax * (1.0 / 127.0));
            assert_eq!(f32_to_f16_fast(x), h, "elem {i}");
        }
        let (q8_ref, sc_ref) = (q8.clone(), sc.clone());
        for p in live.clone() {
            let s = p % vk_cap;
            q8[s * n_kv * hd / 4..(s + 1) * n_kv * hd / 4].fill(0);
            sc[s * n_kv * hd / 64..(s + 1) * n_kv * hd / 64].fill(0);
        }
        q8g32_head_to_slot_major(
            &kv.k, &kv.k_sc, n_kv, hd, hex_cap, true, vk_cap, true, live, &mut q8, &mut sc,
        );
        assert_eq!((q8, sc), (q8_ref, sc_ref));
        assert_eq!(kv_q8_tensor_bytes(2, 16, 128), 4096 + 256);
        assert_eq!(kv_q8_scale_offset(1, 1, 64), 128);
    }

    #[test]
    fn remap_ring_into_linear_and_back() {
        let (n_kv, hd) = (1usize, 64usize);
        let pos = 40usize;
        let mut src = KvLayerF16::new(n_kv, hd, 16, true);
        for p in src.live_range(pos) {
            let o = src.offset(0, src.slot(p));
            src.k[o..o + hd].fill(p as u16);
            src.v[o..o + hd].fill(1000 + p as u16);
        }
        let mut big = KvLayerF16::new(n_kv, hd, 64, true);
        copy_kv_remap(&src, &mut big, pos).unwrap();
        for p in src.live_range(pos) {
            let o = big.offset(0, big.slot(p));
            assert_eq!(big.k[o], p as u16);
            assert_eq!(big.v[o + hd - 1], 1000 + p as u16);
        }
        let mut back = KvLayerF16::new(n_kv, hd, 16, true);
        copy_kv_remap(&big, &mut back, pos).unwrap();
        for p in src.live_range(pos) {
            let o = back.offset(0, back.slot(p));
            assert_eq!(back.k[o], p as u16);
        }
        let mut lin_small = KvLayerF16::new(n_kv, hd, 32, false);
        assert!(copy_kv_remap(&src, &mut lin_small, pos).is_err());
    }

    #[test]
    fn vhf_pack_unpack_and_slot_runs_wraparound() {
        let src: Vec<u16> = (0..128u16).map(|i| 0x1000u16.wrapping_add(i.wrapping_mul(37))).collect();
        let mut packed = vec![0u8; src.len() * 2];
        pack_f16_to_vhf_bytes(&src, &mut packed);

        for blk in 0..2 {
            let s = &src[blk * 64..(blk + 1) * 64];
            let p = &packed[blk * 128..(blk + 1) * 128];
            for k in 0..32 {
                let even = u16::from_le_bytes([p[k * 4], p[k * 4 + 1]]);
                let odd = u16::from_le_bytes([p[k * 4 + 2], p[k * 4 + 3]]);
                assert_eq!(even, s[k], "block {blk} even lane {k}");
                assert_eq!(odd, s[32 + k], "block {blk} odd lane {k}");
            }
        }

        let mut unpacked = vec![0u16; src.len()];
        unpack_vhf_bytes_to_f16(&packed, &mut unpacked);
        assert_eq!(unpacked, src);

        assert_eq!(kv_slot_runs(5..5, 16, true), (0..0, None));
        assert_eq!(kv_slot_runs(4..12, 16, false), (4..12, None));
        assert_eq!(kv_slot_runs(18..24, 16, true), (2..8, None));
        assert_eq!(kv_slot_runs(28..38, 16, true), (12..16, Some(0..6)));
    }
}
