//! Backend-neutral session state handoff (Lever #4: Adreno Vulkan prefill → Hexagon decode).
//!
//! A session that can hand its state to another backend implements [`KvStateHandoff`]. The
//! exchange format is [`HandoffState`]: the canonical per-layer state, close to the Hexagon
//! backend's native layout (head-major FP16), and every backend converts at its own boundary.
//!
//! ## Canonical layouts
//! - **Attention KV** ([`KvLayerF16`]): IEEE-754 FP16 bits, head-major `[n_kv][cap][head_dim]`
//!   for both K and V, plain linear order within a head. (The Hexagon zero-shuffle `Vhf` cache
//!   uses the same head-major slots but interleaves each 64-element block, elements 0..32 in even
//!   and 32..64 in odd halfword lanes, as written by `hvx_store_f32_as_vhf`; the Hexagon backend
//!   packs/unpacks that at its boundary.) For a sliding-window
//!   layer (`sliding == true`) the cache is a ring: absolute position `p` lives in slot
//!   `p % cap`. Otherwise position `p` lives in slot `p`.
//! - **Recurrent state** ([`RecurrentLayerState`], Gated DeltaNet): `conv` is the causal conv1d
//!   history `[(conv_kernel - 1)][qkv_dim]` f32, oldest row first; `s` is the recurrent matrix
//!   `[n_v_heads][d_k][d_v]` f32. Backends whose native layout differs must transpose at their
//!   own boundary and document it.
//!
//! [`HandoffState::layers`] is indexed by the backend's *state slot*: for Gemma 4 the KV producer
//! layers `0..first_kv_shared_layer` (KV-shared layers own no state); for Qwen3.5 every decoder
//! layer in order (full-attention layers carry `Kv`, DeltaNet layers `Recurrent`). Future
//! architectures (e.g. Qwen4 MoE) reuse the same two variants.
//!
//! Only slots holding live positions need to be valid: an exporter may leave stale slots as-is
//! and an importer must only read positions `live_range(pos)`.

use crate::quant::f16_to_f32;

/// One attention KV-producer layer in canonical FP16 head-major `[n_kv][cap][head_dim]` layout.
#[derive(Clone, Debug, Default)]
pub struct KvLayerF16 {
    pub n_kv: usize,
    pub head_dim: usize,
    /// Number of slots per head.
    pub cap: usize,
    /// Ring buffer (sliding window): position `p` is stored in slot `p % cap`.
    pub sliding: bool,
    /// FP16 bits, `n_kv * cap * head_dim` elements.
    pub k: Vec<u16>,
    /// FP16 bits, `n_kv * cap * head_dim` elements.
    pub v: Vec<u16>,
}

impl KvLayerF16 {
    pub fn new(n_kv: usize, head_dim: usize, cap: usize, sliding: bool) -> Self {
        let n = n_kv * cap * head_dim;
        Self { n_kv, head_dim, cap, sliding, k: vec![0; n], v: vec![0; n] }
    }

    /// Resize (keeping allocations when the shape is unchanged).
    pub fn reshape(&mut self, n_kv: usize, head_dim: usize, cap: usize, sliding: bool) {
        self.n_kv = n_kv;
        self.head_dim = head_dim;
        self.cap = cap;
        self.sliding = sliding;
        let n = n_kv * cap * head_dim;
        self.k.resize(n, 0);
        self.v.resize(n, 0);
    }

    /// Absolute positions that are live after `pos` tokens have been processed.
    #[inline]
    pub fn live_range(&self, pos: usize) -> std::ops::Range<usize> {
        let start = if self.sliding { pos.saturating_sub(self.cap) } else { 0 };
        start..pos
    }

    /// Slot holding absolute position `p`.
    #[inline]
    pub fn slot(&self, p: usize) -> usize {
        if self.sliding { p % self.cap } else { p }
    }

    /// Element offset of `(head, slot)` in `k` / `v`.
    #[inline]
    pub fn offset(&self, head: usize, slot: usize) -> usize {
        (head * self.cap + slot) * self.head_dim
    }
}

/// Element format of a backend's KV cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvFormat {
    /// Hexagon zero-shuffle FP16 (`Vhf`) in transfer views, linear FP16 in [`HandoffState`].
    #[default]
    F16,
    /// `Q8_G32`: same numbers as Vulkan's KV (see "Vulkan Q8_G32 KV layout" below), head-major.
    Q8G32,
}

/// One attention KV-producer layer in head-major `Q8_G32`.
///
/// `k` / `v` hold `i8` values `[n_kv][cap][head_dim]`; `k_sc` / `v_sc` hold one FP16 `amax` per
/// 32-element group, `[n_kv][cap][head_dim / 32]`. A slot carries the same bytes as the matching
/// Vulkan slot-major row, so moving KV between the backends only reorders rows.
/// Dequant: `x = max(q, -127) / 127 * amax`.
#[derive(Clone, Debug, Default)]
pub struct KvLayerQ8 {
    pub n_kv: usize,
    pub head_dim: usize,
    /// Number of slots per head.
    pub cap: usize,
    /// Ring buffer (sliding window): position `p` is stored in slot `p % cap`.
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

    /// Resize (keeping allocations when the shape is unchanged).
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

/// Byte layout of one K or V tensor stored as head-major `Q8_G32` in a single buffer region:
/// `i8` values at offset 0, then the FP16 scales at [`kv_q8_scale_offset`].
#[inline]
pub fn kv_q8_scale_offset(n_kv: usize, cap: usize, head_dim: usize) -> usize {
    (n_kv * cap * head_dim).next_multiple_of(128)
}

/// Total bytes of one K or V tensor in the layout of [`kv_q8_scale_offset`].
#[inline]
pub fn kv_q8_tensor_bytes(n_kv: usize, cap: usize, head_dim: usize) -> usize {
    kv_q8_scale_offset(n_kv, cap, head_dim) + n_kv * cap * (head_dim / 32) * 2
}

/// Gated DeltaNet recurrent state of one layer.
#[derive(Clone, Debug, Default)]
pub struct RecurrentLayerState {
    /// conv1d history `[(conv_kernel - 1)][qkv_dim]` f32, oldest row first.
    pub conv: Vec<f32>,
    /// Recurrent matrix `[n_v_heads][d_k][d_v]` f32.
    pub s: Vec<f32>,
}

#[derive(Clone, Debug)]
pub enum LayerState {
    Kv(KvLayerF16),
    /// `Q8_G32` KV, only written by [`KvStateHandoff::export_state_q8`].
    KvQ8(KvLayerQ8),
    Recurrent(RecurrentLayerState),
    /// The layer owns no state (e.g. a KV-shared layer when a backend chooses to index every layer).
    None,
}

/// Full transferable session state.
#[derive(Clone, Debug, Default)]
pub struct HandoffState {
    /// Architecture tag (e.g. `"gemma4"`, `"qwen35"`); importers reject a mismatch.
    pub arch: String,
    /// Number of tokens already processed (the next token is written at `pos`).
    pub pos: usize,
    /// Rotary position offset (`next_rope_pos - pos`) after multimodal M-RoPE image spans.
    pub rope_delta: i64,
    /// Per state-slot layer state (see module docs for indexing).
    pub layers: Vec<LayerState>,
    /// Logits of the last processed token (empty when not computed).
    pub logits: Vec<f32>,
}

impl HandoffState {
    /// Bytes of state payload (for logging and RAM accounting).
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

/// Phase timing breakdown (in milliseconds) for a session state handoff.
#[derive(Clone, Copy, Debug, Default)]
pub struct HandoffPhaseTimings {
    /// GPU compute dispatch + wait (or host/device transfer wait) in ms.
    pub gpu_ms: f64,
    /// Host memcpy and/or CPU layout/quant conversion in ms.
    pub memcpy_ms: f64,
    /// Cache synchronization (Vulkan flush/invalidate + FastRPC Method 6) in ms.
    pub sync_ms: f64,
    /// True when the GPU direct Vhf fast path was used; false for the CPU reference path.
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

/// Per-layer KV geometry and element format describing a backend's native KV layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VhfLayerSpec {
    pub n_kv: usize,
    pub head_dim: usize,
    pub cap: usize,
    pub sliding: bool,
    /// Format the receiver stores; the exporter must produce exactly this one.
    pub format: KvFormat,
}

/// One layer in a direct zero-intermediate-copy Vhf handoff view.
pub enum VhfLayerRef<'a> {
    /// Hexagon HVX zero-shuffle `Vhf` FP16 bytes in head-major
    /// `[n_kv][head_stride_slots][head_dim * 2]` order, where each 64-element block packs
    /// elements `0..32` into even halfwords and `32..64` into odd halfwords (little-endian).
    ///
    /// Live positions `live_range` are stored at slot `p % cap` when `sliding == true`, or `p`
    /// when `sliding == false`. `live_slots` is `min(pos, cap)` when `sliding`, else `pos`.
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
    /// Head-major `Q8_G32`: `k` / `v` are `i8` `[n_kv][head_stride_slots][head_dim]`, `k_sc` /
    /// `v_sc` are little-endian FP16 `[n_kv][head_stride_slots][head_dim / 32]`. Slot rules and
    /// `live_slots` are the same as for `Kv`.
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
    /// Gated DeltaNet recurrent state as raw little-endian f32 bytes (`conv` oldest-first,
    /// `s` `[n_v_heads][d_k][d_v]`).
    Recurrent {
        conv_bytes: &'a [u8],
        s_bytes: &'a [u8],
    },
    /// Layer owns no state.
    None,
}

/// Borrowed full session state in Hexagon-native `Vhf` format, enabling single-memcpy
/// Vulkan staging <-> Hexagon rpcmem transfers without an intermediate canonical buffer.
pub struct VhfTransferView<'a> {
    pub arch: &'a str,
    pub pos: usize,
    /// Rotary position offset (`next_rope_pos - pos`) after multimodal M-RoPE image spans.
    pub rope_delta: i64,
    pub layers: &'a [VhfLayerRef<'a>],
    pub logits: &'a [f32],
}

impl VhfTransferView<'_> {
    /// Live payload bytes carried by this transfer view (only live KV slots + recurrent + logits).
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

/// Contiguous slot runs (1, or 2 when ring-wrapped) covering `positions` in a cache of capacity `cap`.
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

/// Pack linear IEEE-754 FP16 elements (`src.len() % 64 == 0`) into Hexagon HVX zero-shuffle
/// `Vhf` little-endian bytes (even halfwords = `0..32`, odd halfwords = `32..64` per 64-elem block).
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

/// Unpack Hexagon HVX zero-shuffle `Vhf` little-endian bytes (`dst.len() % 64 == 0`) back to
/// linear IEEE-754 FP16 `u16` elements. Exact inverse of [`pack_f16_to_vhf_bytes`].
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

/// A session whose state can be moved to or from another backend's session of the same model.
pub trait KvStateHandoff {
    /// Architecture tag written into [`HandoffState::arch`].
    fn handoff_arch(&self) -> &'static str;
    /// Write this session's state into `out`, reusing its allocations where possible.
    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String>;
    /// Replace this session's state with `st`. On error the session must be left reset or unchanged.
    fn import_state(&mut self, st: &HandoffState) -> Result<(), String>;

    /// Whether [`Self::import_state`] takes [`LayerState::KvQ8`] layers.
    fn accepts_q8_state(&self) -> bool {
        false
    }

    /// Like [`Self::export_state`] with KV layers as [`LayerState::KvQ8`] (no dequantization).
    /// Returns `Ok(false)`, leaving `out` unspecified, when this backend's KV is not `Q8_G32`.
    fn export_state_q8(&mut self, _out: &mut HandoffState) -> Result<bool, String> {
        Ok(false)
    }

    /// Whether this session supports direct Hexagon-native `Vhf` transfer (GPU compute export/import
    /// or direct rpcmem memcpy). Defaults to `false` (falls back to canonical [`HandoffState`]).
    fn supports_vhf_handoff(&self) -> bool {
        false
    }

    /// Optional per-layer KV geometry for direct `Vhf` transfer (`Some(spec)` for KV layers,
    /// `None` for non-KV/recurrent layers). Used by a GPU exporter to remap SWA rings directly
    /// into the receiver's slot order.
    fn vhf_layer_specs(&self) -> Option<Vec<Option<VhfLayerSpec>>> {
        None
    }

    /// Export state directly into a borrowed [`VhfTransferView`] (e.g., GPU shader -> `HOST_CACHED`
    /// staging, or Hexagon cache-sync -> borrowed `rpcmem`) and pass it to `consumer` so the
    /// receiver can import with a single memcpy and zero intermediate buffers.
    ///
    /// Returns `Ok(Some((combined_timings, live_payload_bytes)))` when handled, or `Ok(None)` to
    /// fall back to [`Self::export_state`] / [`Self::import_state`].
    fn export_vhf_with(
        &mut self,
        _dst_specs: Option<&[Option<VhfLayerSpec>]>,
        _consumer: &mut dyn FnMut(&VhfTransferView<'_>) -> Result<Option<HandoffPhaseTimings>, String>,
    ) -> Result<Option<(HandoffPhaseTimings, u64)>, String> {
        Ok(None)
    }

    /// Hint, sent before a prefill that will end at `end_pos`, that an [`Self::export_vhf_with`]
    /// follows. Backends may allocate staging in the background so the handoff does not wait for it.
    fn prepare_vhf_export(&mut self, _end_pos: usize, _dst_specs: Option<&[Option<VhfLayerSpec>]>) {}

    /// Import state directly from a borrowed [`VhfTransferView`]. On error the session must be
    /// left reset or unchanged. Returns `Ok(Some(timings))` when handled, or `Ok(None)` to fall
    /// back to canonical [`HandoffState`].
    fn import_vhf(
        &mut self,
        _view: &VhfTransferView<'_>,
    ) -> Result<Option<HandoffPhaseTimings>, String> {
        Ok(None)
    }

    /// Phase timing breakdown of the most recent `export_state` / `import_state` / `*_vhf` call.
    fn last_handoff_phases(&self) -> HandoffPhaseTimings {
        HandoffPhaseTimings::default()
    }
}

/// Copy the live positions of `src` into `dst` (same `n_kv` / `head_dim`), remapping slots when the
/// capacities or ring modes differ. Errors when `dst` cannot hold the live window.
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

// ---------------------------------------------------------------------------------------------
// Fast FP16 <-> F32 (branch-light, auto-vectorizable). Round-to-nearest-even on the normal range.
// ---------------------------------------------------------------------------------------------

/// f32 → f16 bits, branch-light (normals, subnormals, overflow → inf). NaN maps to a quiet NaN.
#[inline(always)]
pub fn f32_to_f16_fast(x: f32) -> u16 {
    // Algorithm after F. Giesen's "float_to_half_fast3_rtne".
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

// ---------------------------------------------------------------------------------------------
// Vulkan Q8_G32 KV layout (vk_qknorm_rope_q8.comp / vk_attn_q8.comp):
//   q8: u32 words, slot-major `[cap][n_kv * hd / 4]`, each word = packSnorm4x8(x / amax)
//       (byte i = round(clamp(x_i / amax, -1, 1) * 127) as i8, little-endian lanes).
//   sc: u32 words, slot-major `[cap][n_kv * hd / 64]`, each word = packHalf2x16(amax_g0, amax_g1)
//       (one f16 amax per 32-element group, low half = even group).
//   Dequant: x = max(q / 127, -1) * amax.
// ---------------------------------------------------------------------------------------------

/// Q8_G32 slot-major → canonical FP16 head-major for absolute positions `positions` of one K or V
/// tensor. `q8` / `sc` are the tensor's word arrays (starting at slot 0); `src_cap` / `src_sliding`
/// describe the Vulkan slot mapping; `dst` describes the canonical layer (its `k` or `v` is `out`).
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

/// Canonical FP16 head-major → Vulkan Q8_G32 slot-major for absolute positions `positions`
/// (inverse of [`q8g32_to_f16_head_major`], same quantizer as the Vulkan KV write shader).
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

/// Reorder Vulkan slot-major `Q8_G32` rows of one K or V tensor into head-major `q8_out` / `sc_out`
/// for `positions`. The output has `dst_cap` slots per head.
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

/// Exact inverse of [`q8g32_slot_to_head_major`].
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
            // The reference rounds ties up and truncates subnormals; the fast path is true RNE, so
            // allow 1 ulp where it is at least as close to x.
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
        let pos = 37usize; // ring wrapped twice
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
        // Dequantizing the head-major copy matches the existing FP16 exporter.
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
