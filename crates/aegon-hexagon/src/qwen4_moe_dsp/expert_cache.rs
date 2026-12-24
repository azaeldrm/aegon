//! `HexagonExpertCache`: the rpcmem slabs behind the slots and their DSP mappings.

use super::*;

pub(crate) struct Qwen4RpcSlab {
    pub(crate) ptr: *mut u8,
    pub(crate) size: usize,
    pub(crate) dsp_va: u64,
}

unsafe impl Send for Qwen4RpcSlab {}
unsafe impl Sync for Qwen4RpcSlab {}

/// Narrow local cache interface used by `Qwen4MoeHexagonSession`, backed by
/// `aegon_core::moe_cache::ExpertCache` (TinyLFU-SLRU) + `aegon_core::moe_prefetch::PrefetchPool`.
pub(crate) trait MoeExpertStore {
    fn slot_stride(&self) -> usize;
    fn slot_count(&self) -> usize;
    fn total_bytes(&self) -> usize;
    fn stats(&self) -> CacheStats;
    fn direct_pool(&self) -> Option<&PrefetchPool>;
    fn direct_io_stats(&self) -> Option<(&'static str, DirectIoStatsSnapshot)>;
    fn ram_tier_stats(&self) -> Option<RamTierStats>;
    fn les_stats(&self) -> (PrefetchLesStats, usize, usize, aegon_core::moe_prefetch::PrefetchGateConfig);
    fn check_t2_pressure_now(&self, pinned_bytes: u64) -> usize;
    fn maybe_check_t2_pressure(&self, pinned_bytes: u64) -> usize;
    fn plan_decode_layer<'a>(
        &mut self,
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        top_idx: &[u32],
        top_w: &[f32],
    ) -> Result<LayerExpertPlan<'a>, String>;
    fn plan_grouped_batch<'a>(
        &mut self,
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        routes: &[Qwen4RouteOut],
        top_k: usize,
    ) -> Result<PrefillExpertPlan<'a>, String>;
    fn hint_next_layer_experts(
        &mut self,
        weights: &WeightSource,
        next_layer: usize,
        next_en: &ExpertNames,
        predicted_eids: &[u32],
    ) -> usize;
    fn hint_next_layer_experts_gated(
        &mut self,
        weights: &WeightSource,
        next_layer: usize,
        next_en: &ExpertNames,
        predicted: &[(u32, f32)],
    ) -> usize;
    fn submit_warmup_prefetches(
        &mut self,
        weights: &WeightSource,
        expert_names: &[ExpertNames],
        per_layer_preds: &[Vec<(u32, f32)>],
    ) -> usize;
    fn drain_prefetches(&mut self);
}

pub(super) fn expert_payload_bytes(
    weights: &WeightSource,
    layer: usize,
    en: &ExpertNames,
    eid: u32,
) -> Result<usize, String> {
    if en.is_aegon() {
        let (_, _, len, _) = weights.expert_location(layer, eid as usize)?;
        Ok(len)
    } else {
        Ok(en.max_payload_bytes())
    }
}

pub(super) fn build_miss_src<'a>(
    weights: &'a WeightSource,
    layer: usize,
    en: &ExpertNames,
    eid: u32,
    direct_file: Option<&DirectExpertFile>,
) -> Result<MissSrc<'a>, String> {
    if en.is_aegon() {
        if let Some(df) = direct_file {
            let (_, loc, _) = weights.expert_io_location(layer, eid as usize)?;
            if loc.aligned_4k {
                return Ok(MissSrc::AegonDirect {
                    file: df.clone(),
                    offset: loc.file_offset,
                    payload_len: loc.payload_len,
                    padded_len: loc.padded_len,
                });
            }
        }
        return Ok(MissSrc::Aegon(weights.expert_bytes(layer, eid as usize)?));
    }
    if en.is_aegon_3d {
        let get_aegon = |name: &str| -> Result<&'a [u8], String> {
            match weights.expert_matrix(name, eid as usize)? {
                TensorView::AegonQ4Soa { bytes, .. }
                | TensorView::AegonQ3Soa { bytes, .. }
                | TensorView::AegonQ2G32Soa { bytes, .. }
                | TensorView::AegonQ2G64Soa { bytes, .. } => Ok(bytes),
                _ => Err(format!("expected .aegon quantized 3D tensor for {name}")),
            }
        };
        Ok(MissSrc::Gguf {
            gate: get_aegon(&en.gate)?,
            up: get_aegon(&en.up)?,
            down: get_aegon(&en.down)?,
        })
    } else {
        let get_gguf = |name: &str, want: usize| -> Result<&'a [u8], String> {
            match weights.expert_matrix(name, eid as usize)? {
                TensorView::Gguf { bytes, .. } => bytes
                    .get(..want)
                    .ok_or_else(|| {
                        format!(
                            "GGUF expert tensor {name}[{eid}] truncated: {} < {want}",
                            bytes.len()
                        )
                    }),
                _ => Err(format!("expected GGUF tensor for {name}")),
            }
        };
        Ok(MissSrc::Gguf {
            gate: get_gguf(&en.gate, en.gate_bytes)?,
            up: get_gguf(&en.up, en.up_bytes)?,
            down: get_gguf(&en.down, en.down_bytes)?,
        })
    }
}

pub(super) fn build_prefetch_src(
    weights: &WeightSource,
    layer: usize,
    en: &ExpertNames,
    eid: u32,
    direct_file: Option<&DirectExpertFile>,
) -> Option<(PrefetchSrc, usize)> {
    if en.is_aegon() {
        if let Some(df) = direct_file {
            let (_, loc, _) = weights.expert_io_location(layer, eid as usize).ok()?;
            if loc.aligned_4k {
                return Some((
                    PrefetchSrc::DirectRead {
                        file: df.clone(),
                        offset: loc.file_offset,
                        payload_len: loc.payload_len,
                        padded_len: loc.padded_len,
                    },
                    loc.payload_len,
                ));
            }
        }
        let (_dt, _file_off, len, _had) = weights.expert_location(layer, eid as usize).ok()?;
        let blob = weights.expert_bytes(layer, eid as usize).ok()?;
        if blob.len() < len {
            return None;
        }
        Some((
            PrefetchSrc::Mmap {
                ptr: blob.as_ptr() as usize,
                len,
            },
            len,
        ))
    } else if en.is_aegon_3d {
        let get_aegon = |name: &str| -> Option<&[u8]> {
            match weights.expert_matrix(name, eid as usize).ok()? {
                TensorView::AegonQ4Soa { bytes, .. }
                | TensorView::AegonQ3Soa { bytes, .. }
                | TensorView::AegonQ2G32Soa { bytes, .. }
                | TensorView::AegonQ2G64Soa { bytes, .. } => Some(bytes),
                _ => None,
            }
        };
        let gate = get_aegon(&en.gate)?;
        let up = get_aegon(&en.up)?;
        let down = get_aegon(&en.down)?;
        if gate.len() != en.gate_bytes || up.len() != en.up_bytes || down.len() != en.down_bytes {
            return None;
        }
        Some((
            PrefetchSrc::MmapSegments {
                segments: [
                    (gate.as_ptr() as usize, en.gate_bytes),
                    (up.as_ptr() as usize, en.up_bytes),
                    (down.as_ptr() as usize, en.down_bytes),
                ],
                count: 3,
            },
            en.gate_bytes + en.up_bytes + en.down_bytes,
        ))
    } else {
        let get_gguf = |name: &str| -> Option<&[u8]> {
            match weights.expert_matrix(name, eid as usize).ok()? {
                TensorView::Gguf { bytes, .. } => Some(bytes),
                _ => None,
            }
        };
        let g = get_gguf(&en.gate)?;
        let u = get_gguf(&en.up)?;
        let d = get_gguf(&en.down)?;
        if g.len() < en.gate_bytes || u.len() < en.up_bytes || d.len() < en.down_bytes {
            return None;
        }
        Some((
            PrefetchSrc::MmapSegments {
                segments: [
                    (g.as_ptr() as usize, en.gate_bytes),
                    (u.as_ptr() as usize, en.up_bytes),
                    (d.as_ptr() as usize, en.down_bytes),
                ],
                count: 3,
            },
            en.gate_bytes + en.up_bytes + en.down_bytes,
        ))
    }
}

pub(crate) fn expert_dtype_label(dt: ExpertDType) -> &'static str {
    match dt {
        ExpertDType::Q2G64 => "Q2_G64",
        ExpertDType::Q2G32 => "Q2_G32",
        ExpertDType::Q3G32 => "Q3_G32",
        ExpertDType::Q4G32 => "Q4_G32",
    }
}

/// Inspect `expert_names` across all layers and return two-pool metadata if, and ONLY if,
/// the file's experts have exactly two distinct aligned slot strides.
/// Uniform files (1 stride) and 3+-stride/GGUF files return `None` and stay on single-pool.
pub(super) fn analyze_expert_size_classes(
    cfg: &Qwen4MoeConfig,
    expert_names: &[ExpertNames],
) -> Option<(TwoPoolClassInfo, [ExpertDType; 2], Vec<u8>)> {
    if expert_names.len() != cfg.num_hidden_layers || expert_names.is_empty() || cfg.num_experts == 0 {
        return None;
    }
    if !expert_names.iter().all(|en| en.is_aegon()) {
        return None;
    }
    let hs = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let mut distinct: Vec<(usize, ExpertDType)> = Vec::new();
    for en in expert_names {
        for eid in 0..cfg.num_experts {
            let dt = en.expert_dtype(eid as u32)?;
            let stride = HexagonExpertCache::slot_stride_for(dt.record_bytes(hs, inter));
            if !distinct.iter().any(|&(s, _)| s == stride) {
                distinct.push((stride, dt));
                if distinct.len() > 2 {
                    return None;
                }
            }
        }
    }
    if distinct.len() != 2 {
        return None;
    }
    distinct.sort_by_key(|&(s, _)| s);
    let strides = [distinct[0].0, distinct[1].0];
    let dtypes = [distinct[0].1, distinct[1].1];

    let mut key_classes = vec![0u8; cfg.num_hidden_layers * cfg.num_experts];
    let mut total_experts = [0usize; 2];
    let mut max_layer_experts = [0usize; 2];
    for (l, en) in expert_names.iter().enumerate() {
        let mut lc = [0usize; 2];
        for eid in 0..cfg.num_experts {
            let dt = en.expert_dtype(eid as u32)?;
            let stride = HexagonExpertCache::slot_stride_for(dt.record_bytes(hs, inter));
            let c = usize::from(stride == strides[1]);
            key_classes[l * cfg.num_experts + eid] = c as u8;
            lc[c] += 1;
            total_experts[c] += 1;
        }
        max_layer_experts[0] = max_layer_experts[0].max(lc[0]);
        max_layer_experts[1] = max_layer_experts[1].max(lc[1]);
    }
    if total_experts[0] == 0 || total_experts[1] == 0 {
        return None;
    }
    Some((
        TwoPoolClassInfo {
            slot_strides: strides,
            total_experts,
            max_layer_experts,
        },
        dtypes,
        key_classes,
    ))
}

pub(crate) struct TwoPoolMeta {
    pub(crate) info: TwoPoolClassInfo,
    pub(crate) dtypes: [ExpertDType; 2],
    pub(crate) floor_slots: [usize; 2],
    pub(crate) pool_slabs: [Vec<(Qwen4RpcSlab, usize)>; 2],
    pub(crate) pool_storage: [Vec<ExpertSlotStorage>; 2],
    pub(crate) pool_bytes: [usize; 2],
    pub(crate) top_k: usize,
    pub(crate) large_pct_override: Option<f64>,
}

/// Bounded statically-mapped `rpcmem` expert cache holding raw `Q2_K`/`Q2_G32`/`Q3_G32`/`Q4_G32`
/// experts (`gate + up + down`) directly addressable by Hexagon v75 4-HVX, backed by
/// `aegon_core::moe_cache::ExpertCachePolicy` (TinyLFU-SLRU, single-pool or two-size-class) +
/// `PrefetchPool`.
pub(crate) struct HexagonExpertCache {
    pub(super) rpc: Arc<FastRpc>,
    pub(super) slabs: Vec<Qwen4RpcSlab>,
    pub(super) storage: Vec<ExpertSlotStorage>,
    pub(super) two_pool: Option<TwoPoolMeta>,
    pub(super) engine: HexagonCacheEngine,
    pub(super) total_bytes: usize,
}

unsafe impl Send for HexagonExpertCache {}

/// Compute the exact `(full_slabs, slots_per_full_slab, rem_slots)` slab layout for a bounded
/// CDSP VA budget `max_va_bytes`, filling the trailing remainder slab instead of wasting up to
/// `EXPERT_CACHE_SLAB_BYTES - 1` of free VA, and capping total slots at `total_model_experts`.
pub fn plan_expert_cache_slabs_for_va(
    max_va_bytes: usize,
    slot_stride: usize,
    total_model_experts: usize,
) -> (usize, usize, usize) {
    if slot_stride == 0 || max_va_bytes < slot_stride || total_model_experts == 0 {
        return (0, 0, 0);
    }
    let max_slots_by_va = max_va_bytes / slot_stride;
    let target_slots = max_slots_by_va.min(total_model_experts);
    let slots_per_slab = (EXPERT_CACHE_SLAB_BYTES / slot_stride).max(1);
    let full_slabs = target_slots / slots_per_slab;
    let rem_slots = target_slots % slots_per_slab;
    (full_slabs, slots_per_slab, rem_slots)
}

/// Compute the 32-bit CDSP VA headroom (bytes) to keep free after `HexagonExpertCache`
/// maps its slabs, so dynamic FastRPC `RemoteArg` mappings (Method 3 single-token `logits`,
/// Method 16 batched prefill buffers, and Method 10 speculative verify `verify_logits_batch`
/// + `verify_mixed_b`) never exhaust 32-bit CDSP VA.
pub(super) fn compute_dsp_dynamic_va_reserve_with(
    cfg: &Qwen4MoeConfig,
    speculative_enabled: bool,
    env_override_mb: Option<usize>,
) -> usize {
    if let Some(mb) = env_override_mb {
        return align_up((mb as u64).saturating_mul(1024 * 1024), 4096) as usize;
    }
    let single_logits = align_up((cfg.vocab_size.saturating_mul(4)) as u64, 4096);
    let prefill_args = align_up(
        (Q4_PREFILL_MAX_B
            .saturating_mul(cfg.hc_hidden_size() + cfg.hidden_size + 128)
            .saturating_mul(4)) as u64,
        4096,
    );
    let non_spec = align_up(
        single_logits.max(prefill_args).saturating_mul(4),
        4 * 1024 * 1024,
    )
    .max(16 * 1024 * 1024);
    if !speculative_enabled {
        return non_spec as usize;
    }
    let verify_logits = align_up(
        (MAX_VERIFY_BATCH
            .saturating_mul(cfg.vocab_size)
            .saturating_mul(4)) as u64,
        4096,
    );
    let verify_args = align_up(
        (MAX_VERIFY_BATCH
            .saturating_mul(cfg.hc_hidden_size() + cfg.hidden_size + 128)
            .saturating_mul(4)) as u64,
        4096,
    );
    let spec_extra = align_up(
        verify_logits.saturating_add(verify_args).saturating_mul(4),
        4 * 1024 * 1024,
    )
    .max(48 * 1024 * 1024);
    non_spec.saturating_add(spec_extra) as usize
}

pub(super) fn compute_dsp_dynamic_va_reserve(cfg: &Qwen4MoeConfig, speculative_enabled: bool) -> usize {
    let env_override_mb = std::env::var("AEGON_DSP_VA_RESERVE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    compute_dsp_dynamic_va_reserve_with(cfg, speculative_enabled, env_override_mb)
}

/// Abstract 32-bit CDSP VA region mapper used by [`allocate_slabs_with_va_reserve`] so both
/// real FastRPC rpcmem slabs and host-side VA exhaustion regression tests run identical logic.
pub(crate) trait DspSlabMapper {
    type Handle;
    fn map_region(&mut self, bytes: usize, sync_for_cache: bool) -> Result<Self::Handle, String>;
    fn unmap_region(&mut self, handle: Self::Handle);
}

pub(crate) struct FastRpcSlabMapper<'a> {
    pub(crate) rpc: &'a FastRpc,
    pub(crate) dsp_handle: u64,
}

impl DspSlabMapper for FastRpcSlabMapper<'_> {
    type Handle = Qwen4RpcSlab;

    fn map_region(&mut self, bytes: usize, sync_for_cache: bool) -> Result<Qwen4RpcSlab, String> {
        if bytes == 0 {
            return Err("cannot map zero-sized Hexagon DSP region".into());
        }
        let ptr = self.rpc.alloc_rpcmem(bytes)?;
        if sync_for_cache {
            unsafe { std::ptr::write_bytes(ptr, 0, bytes) };
        }
        let fd = match self.rpc.to_fd(ptr) {
            Ok(fd) => fd,
            Err(e) => {
                self.rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };
        if sync_for_cache {
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf {
                    pv: ptr.cast(),
                    n_len: bytes,
                },
            }];
            let _ = self.rpc.invoke(self.dsp_handle, 6, 1, 0, &mut sync_args);
        }
        let rva = match self.rpc.map_static(fd, ptr as u64, bytes) {
            Ok(rva) if rva != 0 && rva.saturating_add(bytes as u64) <= u32::MAX as u64 => rva,
            Ok(rva) => {
                if rva != 0 {
                    self.rpc.unmap_static(rva, bytes);
                }
                self.rpc.free_rpcmem(ptr);
                return Err(format!(
                    "failed to statically map {bytes}-byte Hexagon region in 32-bit VA"
                ));
            }
            Err(e) => {
                self.rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };
        Ok(Qwen4RpcSlab {
            ptr,
            size: bytes,
            dsp_va: rva,
        })
    }

    fn unmap_region(&mut self, slab: Qwen4RpcSlab) {
        if slab.dsp_va != 0 {
            self.rpc.unmap_static(slab.dsp_va, slab.size);
        }
        self.rpc.free_rpcmem(slab.ptr);
    }
}

/// Allocate expert cache slabs up to `target_slots` while holding a temporary contiguous
/// `va_reserve_bytes` guard in 32-bit CDSP VA, then release the guard so dynamic FastRPC
/// invocations (Method 3/10/16) always have >= `va_reserve_bytes` of contiguous 32-bit VA free.
///
/// When a full slab fails to map against the VA ceiling, steps down slab size (down to 16 slots)
/// while still holding the guard so we reclaim usable cache VA without starving dynamic RPCs.
pub(crate) fn allocate_slabs_with_va_reserve<M: DspSlabMapper>(
    mapper: &mut M,
    target_slots: usize,
    slots_per_slab: usize,
    slot_stride: usize,
    fallback_slots: usize,
    va_reserve_bytes: usize,
) -> Result<Vec<(M::Handle, usize)>, String> {
    const MIN_STEP_SLOTS: usize = 8;
    const MIN_CACHE_SLOTS: usize = 16;

    // 1. Reserve a contiguous VA guard BEFORE taking any expert cache slab.
    let mut guard = if va_reserve_bytes > 0 {
        Some(mapper.map_region(va_reserve_bytes, false).map_err(|e| {
            format!(
                "failed to reserve {:.1} MiB 32-bit Hexagon DSP VA headroom before expert cache: {e}",
                va_reserve_bytes as f64 / (1024.0 * 1024.0)
            )
        })?)
    } else {
        None
    };

    // 2. Greedily map full slabs, then step down slab size if we hit the VA ceiling with the
    //    guard held, so a smaller trunk cannot eat the dynamic VA reserve and we don't waste an
    //    entire 256 MiB slab when e.g. 192 MiB fits above the reserve.
    let mut allocated: Vec<(M::Handle, usize)> = Vec::new();
    let mut total_slots = 0usize;
    let mut rem_slots = target_slots;
    let mut step_slots = slots_per_slab.max(1);

    while rem_slots > 0 {
        let take = rem_slots.min(step_slots);
        let slab_bytes = take.saturating_mul(slot_stride);
        match mapper.map_region(slab_bytes, true) {
            Ok(handle) => {
                allocated.push((handle, take));
                total_slots = total_slots.saturating_add(take);
                rem_slots -= take;
            }
            Err(_) => {
                if take <= MIN_STEP_SLOTS {
                    break;
                }
                step_slots = (take / 2).max(MIN_STEP_SLOTS);
            }
        }
    }

    // 3. Graceful fallback slab if device RAM or 32-bit DSP VA is tight (still holding the guard).
    if total_slots < MIN_CACHE_SLOTS {
        for (h, _) in allocated.drain(..) {
            mapper.unmap_region(h);
        }
        let fb_slots = fallback_slots.max(1);
        let fb_bytes = fb_slots.saturating_mul(slot_stride);
        match mapper.map_region(fb_bytes, true) {
            Ok(handle) => {
                allocated.push((handle, fb_slots));
            }
            Err(e) => {
                if let Some(g) = guard.take() {
                    mapper.unmap_region(g);
                }
                return Err(format!(
                    "failed to statically map fallback Hexagon expert cache ({fb_slots} slots, {fb_bytes} bytes): {e}"
                ));
            }
        }
    }

    // 4. Release the temporary VA guard so the full contiguous reserve is free for runtime RPCs.
    if let Some(g) = guard.take() {
        mapper.unmap_region(g);
    }

    Ok(allocated)
}

/// Interleaved two-pool slab allocator holding the same temporary contiguous `va_reserve_bytes`
/// 32-bit CDSP VA guard as [`allocate_slabs_with_va_reserve`].
///
/// Allocates slabs proportionally between class 0 (small) and class 1 (large) according to
/// `plan.pool_bytes`, stepping down slab size (down to 8 slots) when approaching the VA ceiling
/// so both pools stay near the target split even when 32-bit VA is tighter than the RAM budget,
/// and falling back to guaranteed per-class floors while still holding the VA guard.
pub(crate) fn allocate_two_pool_slabs_with_va_reserve<M: DspSlabMapper>(
    mapper: &mut M,
    plan: TwoPoolBudgetPlan,
    hard_floor: [usize; 2],
    va_reserve_bytes: usize,
) -> Result<[Vec<(M::Handle, usize)>; 2], String> {
    const MIN_STEP_SLOTS: usize = 8;

    let mut guard = if va_reserve_bytes > 0 {
        Some(mapper.map_region(va_reserve_bytes, false).map_err(|e| {
            format!(
                "failed to reserve {:.1} MiB 32-bit Hexagon DSP VA headroom before two-pool expert cache: {e}",
                va_reserve_bytes as f64 / (1024.0 * 1024.0)
            )
        })?)
    } else {
        None
    };

    let mut allocated: [Vec<(M::Handle, usize)>; 2] = [Vec::new(), Vec::new()];
    let mut alloc_slots = [0usize; 2];
    let mut alloc_bytes = [0usize; 2];
    let mut rem_slots = plan.target_slots;
    let mut step_slots = [plan.slots_per_slab[0].max(1), plan.slots_per_slab[1].max(1)];
    let mut exhausted = [false; 2];
    let target_bytes = [plan.pool_bytes[0].max(1), plan.pool_bytes[1].max(1)];

    loop {
        let can0 = rem_slots[0] > 0 && !exhausted[0];
        let can1 = rem_slots[1] > 0 && !exhausted[1];
        if !can0 && !can1 {
            break;
        }
        let c = if can0 && can1 {
            // Prioritize whichever pool is below its floor first, then whichever is further
            // behind its target byte share.
            if alloc_slots[0] < plan.floor_slots[0] && alloc_slots[1] >= plan.floor_slots[1] {
                0
            } else if alloc_slots[1] < plan.floor_slots[1] && alloc_slots[0] >= plan.floor_slots[0] {
                1
            } else {
                let r0 = (alloc_bytes[0] as f64) / (target_bytes[0] as f64);
                let r1 = (alloc_bytes[1] as f64) / (target_bytes[1] as f64);
                usize::from(r1 < r0)
            }
        } else if can0 {
            0
        } else {
            1
        };

        let take = rem_slots[c].min(step_slots[c]);
        let slab_bytes = take.saturating_mul(plan.slot_strides[c]);
        match mapper.map_region(slab_bytes, true) {
            Ok(handle) => {
                allocated[c].push((handle, take));
                alloc_slots[c] = alloc_slots[c].saturating_add(take);
                alloc_bytes[c] = alloc_bytes[c].saturating_add(slab_bytes);
                rem_slots[c] -= take;
            }
            Err(_) => {
                if take <= MIN_STEP_SLOTS {
                    exhausted[c] = true;
                } else {
                    step_slots[c] = (take / 2).max(MIN_STEP_SLOTS);
                }
            }
        }
    }

    // Tight VA fallback: if either pool fell below its floor (e.g. a stepped-down slab in one
    // pool consumed VA needed by the other pool's floor), release and map guaranteed floor slabs
    // for BOTH pools (trying preferred verify floors first, then hard decode floors) while still
    // holding the VA guard.
    if alloc_slots[0] < plan.floor_slots[0] || alloc_slots[1] < plan.floor_slots[1] {
        for c in 0..2 {
            for (h, _) in allocated[c].drain(..) {
                mapper.unmap_region(h);
            }
        }
        let mut fallback_ok = false;
        for &floors in &[plan.floor_slots, hard_floor] {
            let b0 = floors[0].saturating_mul(plan.slot_strides[0]);
            let b1 = floors[1].saturating_mul(plan.slot_strides[1]);
            if let Ok(h0) = mapper.map_region(b0, true) {
                if let Ok(h1) = mapper.map_region(b1, true) {
                    allocated[0].push((h0, floors[0]));
                    allocated[1].push((h1, floors[1]));
                    fallback_ok = true;
                    break;
                }
                mapper.unmap_region(h0);
            }
        }
        if !fallback_ok {
            if let Some(g) = guard.take() {
                mapper.unmap_region(g);
            }
            return Err(format!(
                "failed to statically map fallback two-pool Hexagon expert cache (floors {}x{} + {}x{})",
                hard_floor[0], plan.slot_strides[0], hard_floor[1], plan.slot_strides[1]
            ));
        }
    }

    if let Some(g) = guard.take() {
        mapper.unmap_region(g);
    }
    Ok(allocated)
}

impl HexagonExpertCache {
    #[inline]
    pub(crate) fn slot_stride_for(max_expert_bytes: usize) -> usize {
        align_up((max_expert_bytes + 128) as u64, 4096) as usize
    }

    pub(crate) fn from_parts(
        rpc: Arc<FastRpc>,
        slabs: Vec<Qwen4RpcSlab>,
        storage: Vec<ExpertSlotStorage>,
        two_pool: Option<TwoPoolMeta>,
        engine: HexagonCacheEngine,
        total_bytes: usize,
    ) -> Self {
        Self {
            rpc,
            slabs,
            storage,
            two_pool,
            engine,
            total_bytes,
        }
    }

    pub(crate) fn new_with_max_va(
        rpc: Arc<FastRpc>,
        dsp_handle: u64,
        num_layers: usize,
        num_experts: usize,
        top_k: usize,
        max_expert_bytes: usize,
        max_va_bytes: Option<usize>,
        total_model_experts: usize,
    ) -> Result<Self, String> {
        let slot_stride = Self::slot_stride_for(max_expert_bytes);
        let slab_plan = plan_slabs(slot_stride, EXPERT_CACHE_SLAB_BYTES);

        let mut slab_slot_counts: Vec<usize> = Vec::new();
        if let Some(budget) = max_va_bytes {
            let (full_slabs, per_slab, rem_slots) =
                plan_expert_cache_slabs_for_va(budget, slot_stride, total_model_experts);
            for _ in 0..full_slabs {
                slab_slot_counts.push(per_slab);
            }
            if rem_slots > 0 {
                slab_slot_counts.push(rem_slots);
            }
        } else {
            let floor_slots = (top_k * 2).max(64).min(total_model_experts.max(1));
            let floor_bytes = (floor_slots as u64).saturating_mul(slot_stride as u64);
            let explicit = aegon_core::mem_guard::explicit_moe_cache_bytes();
            let desired = explicit
                .unwrap_or(slab_plan.budget_bytes as u64)
                .max(slot_stride as u64);
            let clamped = aegon_core::mem_guard::clamp_moe_cache_budget(
                desired,
                explicit,
                0,
                floor_bytes,
                aegon_core::mem_guard::read_mem_available_bytes(),
                aegon_core::mem_guard::mem_margin_bytes(),
            );
            if let Some((req, actual)) = clamped.explicit_clamped {
                aegon_core::mem_guard::warn_clamped_moe_cache(req, actual);
            }
            if clamped.budget_bytes < desired {
                let (full_slabs, per_slab, rem_slots) = plan_expert_cache_slabs_for_va(
                    clamped.budget_bytes as usize,
                    slot_stride,
                    total_model_experts,
                );
                for _ in 0..full_slabs {
                    slab_slot_counts.push(per_slab);
                }
                if rem_slots > 0 {
                    slab_slot_counts.push(rem_slots);
                }
            } else {
                for _ in 0..slab_plan.max_slabs {
                    slab_slot_counts.push(slab_plan.slots_per_slab);
                }
            }
        }

        let mut slabs = Vec::new();
        let mut storage = Vec::new();
        let mut total_bytes = 0usize;

        for slots_this_slab in slab_slot_counts {
            let slab_bytes = slots_this_slab * slot_stride;
            let Ok(slab) = Self::alloc_and_map_slab(&rpc, dsp_handle, slots_this_slab, slot_stride)
            else {
                break;
            };
            let slab_idx = slabs.len();
            for i in 0..slots_this_slab {
                let off = i * slot_stride;
                storage.push(ExpertSlotStorage {
                    slab_idx,
                    offset: off,
                    stride: slot_stride,
                    ptr: unsafe { slab.ptr.add(off) },
                    dsp_va: (slab.dsp_va + off as u64) as u32,
                });
            }
            total_bytes += slab_bytes;
            slabs.push(slab);
        }

        if storage.len() < 16 {
            for s in slabs.drain(..) {
                if s.dsp_va != 0 {
                    rpc.unmap_static(s.dsp_va, s.size);
                }
                rpc.free_rpcmem(s.ptr);
            }
            storage.clear();
            total_bytes = 0;

            let fb_slots = slab_plan.fallback_slots;
            let slab = Self::alloc_and_map_slab(&rpc, dsp_handle, fb_slots, slot_stride)
                .map_err(|_| "failed to statically map fallback Hexagon expert cache".to_string())?;
            for i in 0..fb_slots {
                let off = i * slot_stride;
                storage.push(ExpertSlotStorage {
                    slab_idx: 0,
                    offset: off,
                    stride: slot_stride,
                    ptr: unsafe { slab.ptr.add(off) },
                    dsp_va: (slab.dsp_va + off as u64) as u32,
                });
            }
            total_bytes += slab.size;
            slabs.push(slab);
        }

        let cap = storage.len();
        let engine = HexagonCacheEngine::new(
            num_layers,
            num_experts,
            top_k,
            cap,
            slot_stride,
            PREFETCH_POOL_WORKERS,
        );
        Ok(Self {
            rpc,
            slabs,
            storage,
            two_pool: None,
            engine,
            total_bytes,
        })
    }

    pub(super) fn plan_budget(
        max_expert_bytes: usize,
        trunk_pinned_bytes: u64,
        kv_pinned_bytes: u64,
        t2_min_bytes: u64,
        sys_mem_at_load: Option<(u64, u64)>,
    ) -> Result<(usize, PinnedBudgetPlan), String> {
        let slot_stride = Self::slot_stride_for(max_expert_bytes);
        let budget = plan_slabs_pinned_for_mem(
            slot_stride,
            EXPERT_CACHE_SLAB_BYTES,
            trunk_pinned_bytes,
            kv_pinned_bytes,
            t2_min_bytes,
            sys_mem_at_load,
        )
        .map_err(|e| e.to_string())?;
        Ok((slot_stride, budget))
    }

    pub(super) fn new_with_plan(
        rpc: Arc<FastRpc>,
        dsp_handle: u64,
        weights: &WeightSource,
        cfg: &Qwen4MoeConfig,
        expert_names: &[ExpertNames],
        slot_stride: usize,
        budget: PinnedBudgetPlan,
        va_reserve_bytes: usize,
    ) -> Result<Self, String> {
        let direct_file = open_direct_expert_file_for_weights(weights)?;
        let slab_plan = budget.slab_plan;
        let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);

        // `slab_plan` already enforces the 4.25 GiB / MemAvailable-2.5 GiB pinned ceiling;
        // only allow `mem_guard` to shrink further (e.g. higher AEGON_MEM_MARGIN_MB), never expand.
        let floor_slots = (cfg.num_experts_per_tok * 2)
            .max(64)
            .min(total_model_experts.max(1));
        let floor_bytes = (floor_slots as u64).saturating_mul(slot_stride as u64);
        let explicit = aegon_core::mem_guard::explicit_moe_cache_bytes();
        let desired = (slab_plan.total_planned_bytes() as u64).max(slot_stride as u64);
        let clamped = aegon_core::mem_guard::clamp_moe_cache_budget(
            desired,
            explicit.map(|req| req.min(desired)),
            0,
            floor_bytes,
            aegon_core::mem_guard::read_mem_available_bytes(),
            aegon_core::mem_guard::mem_margin_bytes(),
        );
        if let Some((req, actual)) = clamped.explicit_clamped {
            aegon_core::mem_guard::warn_clamped_moe_cache(req, actual);
        }

        let effective_budget_bytes = clamped.budget_bytes.min(desired) as usize;

        if let Some((info, dtypes, key_classes)) = analyze_expert_size_classes(cfg, expert_names) {
            let large_pct_override = read_q3_pool_pct_env();
            let tp_plan = plan_two_pool_budget(
                info,
                effective_budget_bytes,
                EXPERT_CACHE_SLAB_BYTES,
                cfg.num_experts_per_tok,
                MAX_VERIFY_BATCH,
                large_pct_override,
            )?;
            let hard_floor = [
                cfg.num_experts_per_tok
                    .max(1)
                    .min(info.max_layer_experts[0].max(1))
                    .min(info.total_experts[0]),
                cfg.num_experts_per_tok
                    .max(1)
                    .min(info.max_layer_experts[1].max(1))
                    .min(info.total_experts[1]),
            ];
            let mut mapper = FastRpcSlabMapper {
                rpc: &rpc,
                dsp_handle,
            };
            let mapped = allocate_two_pool_slabs_with_va_reserve(
                &mut mapper,
                tp_plan,
                hard_floor,
                va_reserve_bytes,
            )?;

            let [mapped0, mapped1] = mapped;
            let mut pool_slabs: [Vec<(Qwen4RpcSlab, usize)>; 2] = [Vec::new(), Vec::new()];
            let mut pool_storage: [Vec<ExpertSlotStorage>; 2] = [Vec::new(), Vec::new()];
            let mut pool_bytes = [0usize; 2];
            for (c, slabs_c) in [mapped0, mapped1].into_iter().enumerate() {
                let s_stride = info.slot_strides[c];
                for (slab, n_slots) in slabs_c {
                    let slab_idx = pool_slabs[c].len();
                    for i in 0..n_slots {
                        let off = i * s_stride;
                        pool_storage[c].push(ExpertSlotStorage {
                            slab_idx,
                            offset: off,
                            stride: s_stride,
                            ptr: unsafe { slab.ptr.add(off) },
                            dsp_va: (slab.dsp_va + off as u64) as u32,
                        });
                    }
                    pool_bytes[c] = pool_bytes[c].saturating_add(slab.size);
                    pool_slabs[c].push((slab, n_slots));
                }
            }
            let caps = [pool_storage[0].len(), pool_storage[1].len()];
            let total_bytes = pool_bytes[0].saturating_add(pool_bytes[1]);
            let mut storage = Vec::with_capacity(caps[0] + caps[1]);
            storage.extend_from_slice(&pool_storage[0]);
            storage.extend_from_slice(&pool_storage[1]);

            let cap = storage.len();
            let experts_not_in_t1 = [
                info.total_experts[0].saturating_sub(caps[0]),
                info.total_experts[1].saturating_sub(caps[1]),
            ];
            let layer_payload_bytes: Vec<usize> = expert_names
                .iter()
                .map(|en| en.max_payload_bytes())
                .collect();
            let t2_strides = [
                dtypes[0]
                    .record_bytes(cfg.hidden_size, cfg.moe_intermediate_size)
                    .next_multiple_of(4096)
                    .min(info.slot_strides[0]),
                dtypes[1]
                    .record_bytes(cfg.hidden_size, cfg.moe_intermediate_size)
                    .next_multiple_of(4096)
                    .min(info.slot_strides[1]),
            ];
            let ram_tier = MoeRamTier::from_env_two_class(
                cfg.num_hidden_layers,
                cfg.num_experts,
                t2_strides,
                experts_not_in_t1,
                direct_file.is_some(),
            );
            let mut engine = HexagonCacheEngine::new_two_pool(
                cfg.num_hidden_layers,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                caps,
                key_classes,
                info.slot_strides[1],
                PREFETCH_POOL_WORKERS,
                direct_file,
                ram_tier,
                layer_payload_bytes,
            );
            engine.set_mixed_expert_payloads(cfg.hidden_size, cfg.moe_intermediate_size, expert_names);
            let actual_large_pct = if total_bytes > 0 {
                100.0 * (pool_bytes[1] as f64) / (total_bytes as f64)
            } else {
                0.0
            };
            eprintln!(
                "[Qwen4-HVX] expert_cache two-pool: {}={} slots ({:.1} MiB @ {} KiB) + {}={} slots ({:.1} MiB @ {} KiB) = {} slots ({:.1} MiB, {}_pct={:.1}%)",
                expert_dtype_label(dtypes[0]),
                caps[0],
                pool_bytes[0] as f64 / (1024.0 * 1024.0),
                info.slot_strides[0] / 1024,
                expert_dtype_label(dtypes[1]),
                caps[1],
                pool_bytes[1] as f64 / (1024.0 * 1024.0),
                info.slot_strides[1] / 1024,
                cap,
                total_bytes as f64 / (1024.0 * 1024.0),
                expert_dtype_label(dtypes[1]),
                actual_large_pct,
            );
            let eff_floors = [
                tp_plan.floor_slots[0].min(caps[0]),
                tp_plan.floor_slots[1].min(caps[1]),
            ];
            return Ok(Self {
                rpc,
                slabs: Vec::new(),
                storage,
                two_pool: Some(TwoPoolMeta {
                    info,
                    dtypes,
                    floor_slots: eff_floors,
                    pool_slabs,
                    pool_storage,
                    pool_bytes,
                    top_k: cfg.num_experts_per_tok,
                    large_pct_override,
                }),
                engine,
                total_bytes,
            });
        }

        let (target_slots, slots_per_slab) = if clamped.budget_bytes < desired {
            let (full_slabs, per_slab, rem_slots) = plan_expert_cache_slabs_for_va(
                clamped.budget_bytes as usize,
                slot_stride,
                total_model_experts,
            );
            (
                full_slabs
                    .saturating_mul(per_slab)
                    .saturating_add(rem_slots)
                    .min(total_model_experts),
                per_slab,
            )
        } else {
            (
                slab_plan
                    .max_slabs
                    .saturating_mul(slab_plan.slots_per_slab)
                    .saturating_add(slab_plan.remainder_slots)
                    .min(total_model_experts),
                slab_plan.slots_per_slab,
            )
        };

        let mut mapper = FastRpcSlabMapper {
            rpc: &rpc,
            dsp_handle,
        };
        let mapped_slabs = allocate_slabs_with_va_reserve(
            &mut mapper,
            target_slots,
            slots_per_slab,
            slot_stride,
            slab_plan.fallback_slots,
            va_reserve_bytes,
        )?;

        let mut slabs = Vec::with_capacity(mapped_slabs.len());
        let mut storage = Vec::with_capacity(
            mapped_slabs.iter().map(|(_, n)| *n).sum(),
        );
        let mut total_bytes = 0usize;
        for (slab, n_slots) in mapped_slabs {
            let slab_idx = slabs.len();
            for i in 0..n_slots {
                let off = i * slot_stride;
                storage.push(ExpertSlotStorage {
                    slab_idx,
                    offset: off,
                    stride: slot_stride,
                    ptr: unsafe { slab.ptr.add(off) },
                    dsp_va: (slab.dsp_va + off as u64) as u32,
                });
            }
            total_bytes = total_bytes.saturating_add(slab.size);
            slabs.push(slab);
        }

        let cap = storage.len();
        let experts_not_in_t1 = total_model_experts.saturating_sub(cap);
        let layer_payload_bytes: Vec<usize> = expert_names
            .iter()
            .map(|en| en.max_payload_bytes())
            .collect();
        let t2_slot_stride = layer_payload_bytes
            .iter()
            .copied()
            .max()
            .unwrap_or(slot_stride)
            .next_multiple_of(4096)
            .min(slot_stride);
        let ram_tier = MoeRamTier::from_env(
            cfg.num_hidden_layers,
            cfg.num_experts,
            t2_slot_stride,
            experts_not_in_t1,
            direct_file.is_some(),
        );
        let mut engine = HexagonCacheEngine::new_with_tiers(
            cfg.num_hidden_layers,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cap,
            slot_stride,
            PREFETCH_POOL_WORKERS,
            direct_file,
            ram_tier,
            layer_payload_bytes,
        );
        engine.set_mixed_expert_payloads(cfg.hidden_size, cfg.moe_intermediate_size, expert_names);
        Ok(Self {
            rpc,
            slabs,
            storage,
            two_pool: None,
            engine,
            total_bytes,
        })
    }

    fn alloc_and_map_slab(
        rpc: &FastRpc,
        dsp_handle: u64,
        slots: usize,
        slot_stride: usize,
    ) -> Result<Qwen4RpcSlab, String> {
        let slab_bytes = slots.saturating_mul(slot_stride);
        if slab_bytes == 0 {
            return Err("cannot allocate zero-sized expert cache slab".into());
        }
        let ptr = rpc.alloc_rpcmem(slab_bytes)?;
        unsafe { std::ptr::write_bytes(ptr, 0, slab_bytes) };
        let fd = match rpc.to_fd(ptr) {
            Ok(fd) => fd,
            Err(e) => {
                rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf {
                pv: ptr.cast(),
                n_len: slab_bytes,
            },
        }];
        let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
        let rva = match rpc.map_static(fd, ptr as u64, slab_bytes) {
            Ok(rva) if rva != 0 && rva.saturating_add(slab_bytes as u64) <= u32::MAX as u64 => rva,
            Ok(rva) => {
                if rva != 0 {
                    rpc.unmap_static(rva, slab_bytes);
                }
                rpc.free_rpcmem(ptr);
                return Err(format!(
                    "failed to statically map {slab_bytes}-byte Hexagon expert cache slab in 32-bit VA"
                ));
            }
            Err(e) => {
                rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };
        Ok(Qwen4RpcSlab {
            ptr,
            size: slab_bytes,
            dsp_va: rva,
        })
    }

    pub(crate) fn two_pool_info(&self) -> Option<([ExpertDType; 2], [usize; 2], [usize; 2], [usize; 2])> {
        let meta = self.two_pool.as_ref()?;
        Some((
            meta.dtypes,
            [meta.pool_storage[0].len(), meta.pool_storage[1].len()],
            meta.pool_bytes,
            meta.info.max_layer_experts,
        ))
    }

    pub(crate) fn two_pool_stats(&self) -> Option<([ExpertDType; 2], [usize; 2], [usize; 2], [CacheStats; 2])> {
        let meta = self.two_pool.as_ref()?;
        let cs = self.engine.cache.class_stats()?;
        Some((
            meta.dtypes,
            [meta.pool_storage[0].len(), meta.pool_storage[1].len()],
            meta.pool_bytes,
            cs,
        ))
    }

    /// Release at least `release_bytes` of statically mapped CDSP VA from the tail of the
    /// expert cache so a drafter can map into the 32-bit CDSP window.
    ///
    /// Drains all in-flight prefetches first, drops whole slabs, re-allocates a smaller
    /// remainder slab when dropping whole slabs over-frees by at least one slot, preserves all
    /// surviving hot experts in kept slabs, and marks dropped-slab experts absent.
    /// Returns an error without modifying the cache if keeping `min_slots` (or per-class floors
    /// in two-pool mode) is impossible.
    pub(crate) fn release_va(
        &mut self,
        dsp_handle: u64,
        release_bytes: usize,
        min_slots: usize,
        total_model_experts: usize,
    ) -> Result<usize, String> {
        if release_bytes == 0 {
            return Ok(0);
        }
        if self.two_pool.is_some() {
            return self.release_va_two_pool(dsp_handle, release_bytes, min_slots);
        }
        let slot_stride = self.engine.slot_stride;
        let cur_slots = self.storage.len();
        let release_slots = release_bytes.div_ceil(slot_stride);
        if cur_slots.saturating_sub(release_slots) < min_slots {
            return Err(format!(
                "cannot release {:.2} MiB ({} slots) from Hexagon expert cache: have {} slots ({:.2} MiB), need >= {} slots ({:.2} MiB)",
                release_bytes as f64 / 1048576.0,
                release_slots,
                cur_slots,
                self.total_bytes as f64 / 1048576.0,
                min_slots,
                (min_slots * slot_stride) as f64 / 1048576.0,
            ));
        }

        // Stop all background prefetch workers before unmapping any slab.
        self.engine.drain_prefetches();

        let mut freed_bytes = 0usize;
        while freed_bytes < release_bytes {
            let Some(slab) = self.slabs.pop() else {
                break;
            };
            let slab_slots = slab.size / slot_stride;
            self.rpc.unmap_static(slab.dsp_va, slab.size);
            self.rpc.free_rpcmem(slab.ptr);
            self.total_bytes = self.total_bytes.saturating_sub(slab.size);
            let new_len = self.storage.len().saturating_sub(slab_slots);
            self.storage.truncate(new_len);
            freed_bytes = freed_bytes.saturating_add(slab.size);
        }

        let kept_slots = self.storage.len();

        // If dropping whole slabs freed more than needed, re-allocate a smaller remainder slab
        // so we waste < 1 slot instead of up to a whole EXPERT_CACHE_SLAB_BYTES slab.
        let over_freed = freed_bytes.saturating_sub(release_bytes);
        let mut rem_slots = (over_freed / slot_stride)
            .min(total_model_experts.saturating_sub(kept_slots));
        let slots_per_slab = (EXPERT_CACHE_SLAB_BYTES / slot_stride).max(1);
        while rem_slots > 0 {
            let take = rem_slots.min(slots_per_slab);
            match Self::alloc_and_map_slab(&self.rpc, dsp_handle, take, slot_stride) {
                Ok(slab) => {
                    let slab_idx = self.slabs.len();
                    for i in 0..take {
                        let off = i * slot_stride;
                        self.storage.push(ExpertSlotStorage {
                            slab_idx,
                            offset: off,
                            stride: slot_stride,
                            ptr: unsafe { slab.ptr.add(off) },
                            dsp_va: (slab.dsp_va + off as u64) as u32,
                        });
                    }
                    self.total_bytes = self.total_bytes.saturating_add(slab.size);
                    freed_bytes = freed_bytes.saturating_sub(slab.size);
                    self.slabs.push(slab);
                    rem_slots -= take;
                }
                Err(_) => break,
            }
        }

        self.engine.resize_slots(kept_slots, self.storage.len());
        if self.storage.len() < min_slots {
            return Err(format!(
                "Hexagon expert cache fell below minimum {min_slots} slots after remainder allocation (have {})",
                self.storage.len()
            ));
        }
        Ok(freed_bytes)
    }

    fn release_va_two_pool(
        &mut self,
        dsp_handle: u64,
        release_bytes: usize,
        min_slots: usize,
    ) -> Result<usize, String> {
        let meta = self.two_pool.as_mut().unwrap();
        let strides = meta.info.slot_strides;
        let floors = meta.floor_slots;
        let old_caps = [meta.pool_storage[0].len(), meta.pool_storage[1].len()];
        let surplus_slots = [
            old_caps[0].saturating_sub(floors[0]),
            old_caps[1].saturating_sub(floors[1]),
        ];
        let surplus_bytes = [
            surplus_slots[0].saturating_mul(strides[0]),
            surplus_slots[1].saturating_mul(strides[1]),
        ];
        let max_releasable = surplus_bytes[0].saturating_add(surplus_bytes[1]);
        if release_bytes > max_releasable {
            return Err(format!(
                "cannot release {:.2} MiB from two-pool Hexagon expert cache: max releasable above per-class floors ({}+{}) is {:.2} MiB",
                release_bytes as f64 / 1048576.0,
                floors[0],
                floors[1],
                max_releasable as f64 / 1048576.0,
            ));
        }

        // Partition the byte reduction across both pools proportionally to their surplus above floor.
        let mut target_drop_bytes = [0usize; 2];
        if max_releasable > 0 {
            let d1 = ((release_bytes as f64) * (surplus_bytes[1] as f64) / (max_releasable as f64))
                .round() as usize;
            target_drop_bytes[1] = d1.min(surplus_bytes[1]);
            target_drop_bytes[0] = release_bytes.saturating_sub(target_drop_bytes[1]).min(surplus_bytes[0]);
            if target_drop_bytes[0] + target_drop_bytes[1] < release_bytes {
                let rem = release_bytes - (target_drop_bytes[0] + target_drop_bytes[1]);
                target_drop_bytes[1] = (target_drop_bytes[1] + rem).min(surplus_bytes[1]);
            }
        }
        let target_drop_slots = [
            target_drop_bytes[0].div_ceil(strides[0]).min(surplus_slots[0]),
            target_drop_bytes[1].div_ceil(strides[1]).min(surplus_slots[1]),
        ];
        let target_keep_slots = [
            old_caps[0].saturating_sub(target_drop_slots[0]),
            old_caps[1].saturating_sub(target_drop_slots[1]),
        ];
        if target_keep_slots[0] + target_keep_slots[1] < min_slots {
            return Err(format!(
                "cannot release {:.2} MiB from two-pool Hexagon expert cache: would leave {} slots < min_slots {}",
                release_bytes as f64 / 1048576.0,
                target_keep_slots[0] + target_keep_slots[1],
                min_slots,
            ));
        }

        self.engine.drain_prefetches();
        let meta = self.two_pool.as_mut().unwrap();
        let mut kept_caps = old_caps;
        let mut freed_bytes = 0usize;

        for c in 0..2 {
            let stride = strides[c];
            let target_keep = target_keep_slots[c];
            while meta.pool_storage[c].len() > target_keep {
                let Some((slab, n_slots)) = meta.pool_slabs[c].pop() else {
                    break;
                };
                self.rpc.unmap_static(slab.dsp_va, slab.size);
                self.rpc.free_rpcmem(slab.ptr);
                meta.pool_bytes[c] = meta.pool_bytes[c].saturating_sub(slab.size);
                self.total_bytes = self.total_bytes.saturating_sub(slab.size);
                let new_len = meta.pool_storage[c].len().saturating_sub(n_slots);
                meta.pool_storage[c].truncate(new_len);
                freed_bytes = freed_bytes.saturating_add(slab.size);
            }
            kept_caps[c] = meta.pool_storage[c].len();

            // Re-allocate a smaller remainder slab if popping a whole slab over-freed below target_keep.
            let mut rem_slots = target_keep.saturating_sub(kept_caps[c]);
            let slots_per_slab = (EXPERT_CACHE_SLAB_BYTES / stride).max(1);
            while rem_slots > 0 {
                let take = rem_slots.min(slots_per_slab);
                match Self::alloc_and_map_slab(&self.rpc, dsp_handle, take, stride) {
                    Ok(slab) => {
                        let slab_idx = meta.pool_slabs[c].len();
                        for i in 0..take {
                            let off = i * stride;
                            meta.pool_storage[c].push(ExpertSlotStorage {
                                slab_idx,
                                offset: off,
                                stride,
                                ptr: unsafe { slab.ptr.add(off) },
                                dsp_va: (slab.dsp_va + off as u64) as u32,
                            });
                        }
                        meta.pool_bytes[c] = meta.pool_bytes[c].saturating_add(slab.size);
                        self.total_bytes = self.total_bytes.saturating_add(slab.size);
                        freed_bytes = freed_bytes.saturating_sub(slab.size);
                        meta.pool_slabs[c].push((slab, take));
                        rem_slots -= take;
                    }
                    Err(_) => break,
                }
            }
        }

        let new_caps = [meta.pool_storage[0].len(), meta.pool_storage[1].len()];
        self.storage.clear();
        self.storage.extend_from_slice(&meta.pool_storage[0]);
        self.storage.extend_from_slice(&meta.pool_storage[1]);
        self.engine.resize_two_pool_slots(old_caps, kept_caps, new_caps);

        if new_caps[0] < floors[0] || new_caps[1] < floors[1] || self.storage.len() < min_slots {
            return Err(format!(
                "two-pool Hexagon expert cache fell below floor after remainder allocation (have {}+{}, floors {}+{})",
                new_caps[0], new_caps[1], floors[0], floors[1]
            ));
        }
        Ok(freed_bytes)
    }

    /// Re-grow expert cache slabs up to `target_max_va_bytes` (capped at `total_model_experts`)
    /// when a drafter fails to load or is detached. Preserves all currently cached experts.
    pub(crate) fn restore_va(
        &mut self,
        dsp_handle: u64,
        target_max_va_bytes: usize,
        total_model_experts: usize,
    ) -> usize {
        if self.two_pool.is_some() {
            return self.restore_va_two_pool(dsp_handle, target_max_va_bytes);
        }
        let slot_stride = self.engine.slot_stride;
        if slot_stride == 0 {
            return 0;
        }
        let target_slots = (target_max_va_bytes / slot_stride).min(total_model_experts);
        if self.storage.len() >= target_slots {
            return 0;
        }

        self.engine.drain_prefetches();
        let kept_slots = self.storage.len();
        let slots_per_slab = (EXPERT_CACHE_SLAB_BYTES / slot_stride).max(1);
        let mut need_slots = target_slots - kept_slots;
        let mut added_bytes = 0usize;

        while need_slots > 0 {
            let take = need_slots.min(slots_per_slab);
            match Self::alloc_and_map_slab(&self.rpc, dsp_handle, take, slot_stride) {
                Ok(slab) => {
                    let slab_idx = self.slabs.len();
                    for i in 0..take {
                        let off = i * slot_stride;
                        self.storage.push(ExpertSlotStorage {
                            slab_idx,
                            offset: off,
                            stride: slot_stride,
                            ptr: unsafe { slab.ptr.add(off) },
                            dsp_va: (slab.dsp_va + off as u64) as u32,
                        });
                    }
                    self.total_bytes = self.total_bytes.saturating_add(slab.size);
                    added_bytes = added_bytes.saturating_add(slab.size);
                    self.slabs.push(slab);
                    need_slots -= take;
                }
                Err(_) => break,
            }
        }

        if self.storage.len() != kept_slots {
            self.engine.resize_slots(kept_slots, self.storage.len());
        }
        added_bytes
    }

    fn restore_va_two_pool(&mut self, dsp_handle: u64, target_max_va_bytes: usize) -> usize {
        let (info, top_k, pct_override, old_caps) = {
            let meta = self.two_pool.as_ref().unwrap();
            (
                meta.info,
                meta.top_k,
                meta.large_pct_override,
                [meta.pool_storage[0].len(), meta.pool_storage[1].len()],
            )
        };
        let Ok(plan) = plan_two_pool_budget(
            info,
            target_max_va_bytes,
            EXPERT_CACHE_SLAB_BYTES,
            top_k,
            MAX_VERIFY_BATCH,
            pct_override,
        ) else {
            return 0;
        };
        let target_caps = [
            plan.target_slots[0].max(old_caps[0]),
            plan.target_slots[1].max(old_caps[1]),
        ];
        if target_caps == old_caps {
            return 0;
        }

        self.engine.drain_prefetches();
        let meta = self.two_pool.as_mut().unwrap();
        let mut added_bytes = 0usize;
        for c in 0..2 {
            let stride = info.slot_strides[c];
            let slots_per_slab = (EXPERT_CACHE_SLAB_BYTES / stride).max(1);
            let mut need = target_caps[c].saturating_sub(meta.pool_storage[c].len());
            while need > 0 {
                let take = need.min(slots_per_slab);
                match Self::alloc_and_map_slab(&self.rpc, dsp_handle, take, stride) {
                    Ok(slab) => {
                        let slab_idx = meta.pool_slabs[c].len();
                        for i in 0..take {
                            let off = i * stride;
                            meta.pool_storage[c].push(ExpertSlotStorage {
                                slab_idx,
                                offset: off,
                                stride,
                                ptr: unsafe { slab.ptr.add(off) },
                                dsp_va: (slab.dsp_va + off as u64) as u32,
                            });
                        }
                        meta.pool_bytes[c] = meta.pool_bytes[c].saturating_add(slab.size);
                        self.total_bytes = self.total_bytes.saturating_add(slab.size);
                        added_bytes = added_bytes.saturating_add(slab.size);
                        meta.pool_slabs[c].push((slab, take));
                        need -= take;
                    }
                    Err(_) => break,
                }
            }
        }

        let new_caps = [meta.pool_storage[0].len(), meta.pool_storage[1].len()];
        if new_caps != old_caps {
            self.storage.clear();
            self.storage.extend_from_slice(&meta.pool_storage[0]);
            self.storage.extend_from_slice(&meta.pool_storage[1]);
            self.engine.resize_two_pool_slots(old_caps, old_caps, new_caps);
        }
        added_bytes
    }
}

impl MoeExpertStore for HexagonExpertCache {
    #[inline]
    fn slot_stride(&self) -> usize {
        self.engine.slot_stride
    }

    #[inline]
    fn slot_count(&self) -> usize {
        self.engine.capacity()
    }

    #[inline]
    fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[inline]
    fn stats(&self) -> CacheStats {
        self.engine.stats()
    }

    #[inline]
    fn direct_pool(&self) -> Option<&PrefetchPool> {
        self.engine.direct_pool()
    }

    #[inline]
    fn direct_io_stats(&self) -> Option<(&'static str, DirectIoStatsSnapshot)> {
        self.engine.direct_io_stats()
    }

    #[inline]
    fn ram_tier_stats(&self) -> Option<RamTierStats> {
        self.engine.ram_tier_stats()
    }

    #[inline]
    fn les_stats(&self) -> (PrefetchLesStats, usize, usize, aegon_core::moe_prefetch::PrefetchGateConfig) {
        let t1_prot = self.engine.cache.pred_protected_count();
        let t2_prot = self
            .engine
            .ram_tier
            .as_ref()
            .map(|t| t.pred_protected_count())
            .unwrap_or(0);
        (self.engine.les_stats, t1_prot, t2_prot, self.engine.gate.cfg)
    }

    #[inline]
    fn check_t2_pressure_now(&self, pinned_bytes: u64) -> usize {
        self.engine.check_t2_pressure_now(pinned_bytes)
    }

    #[inline]
    fn maybe_check_t2_pressure(&self, pinned_bytes: u64) -> usize {
        self.engine.maybe_check_t2_pressure(pinned_bytes)
    }

    fn plan_decode_layer<'a>(
        &mut self,
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        top_idx: &[u32],
        top_w: &[f32],
    ) -> Result<LayerExpertPlan<'a>, String> {
        self.engine
            .plan_decode_layer(&self.storage, weights, layer, en, top_idx, top_w)
    }

    fn plan_grouped_batch<'a>(
        &mut self,
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        routes: &[Qwen4RouteOut],
        top_k: usize,
    ) -> Result<PrefillExpertPlan<'a>, String> {
        self.engine
            .plan_grouped_batch(&self.storage, weights, layer, en, routes, top_k)
    }

    fn hint_next_layer_experts(
        &mut self,
        weights: &WeightSource,
        next_layer: usize,
        next_en: &ExpertNames,
        predicted_eids: &[u32],
    ) -> usize {
        self.engine.hint_next_layer_experts(
            &self.storage,
            weights,
            next_layer,
            next_en,
            predicted_eids,
        )
    }

    fn hint_next_layer_experts_gated(
        &mut self,
        weights: &WeightSource,
        next_layer: usize,
        next_en: &ExpertNames,
        predicted: &[(u32, f32)],
    ) -> usize {
        let df = self.engine.direct_file.clone();
        self.engine.submit_prefetches_gated(
            &self.storage,
            next_layer,
            predicted,
            next_en.stripe_spec(),
            true,
            |eid| build_prefetch_src(weights, next_layer, next_en, eid, df.as_ref()),
        )
    }

    fn submit_warmup_prefetches(
        &mut self,
        weights: &WeightSource,
        expert_names: &[ExpertNames],
        per_layer_preds: &[Vec<(u32, f32)>],
    ) -> usize {
        let df = self.engine.direct_file.clone();
        self.engine
            .submit_warmup_prefetches(&self.storage, per_layer_preds, |layer, eid| {
                let en = expert_names.get(layer)?;
                let (src, payload_bytes) =
                    build_prefetch_src(weights, layer, en, eid, df.as_ref())?;
                Some((src, payload_bytes, en.stripe_spec()))
            })
    }

    fn drain_prefetches(&mut self) {
        self.engine.drain_prefetches();
    }
}

impl Drop for HexagonExpertCache {
    fn drop(&mut self) {
        // Protocol step 5: drain all background PrefetchPool workers BEFORE unmapping/freeing slabs!
        self.engine.drain_prefetches();
        for s in &self.slabs {
            if s.dsp_va != 0 {
                self.rpc.unmap_static(s.dsp_va, s.size);
            }
            self.rpc.free_rpcmem(s.ptr);
        }
        if let Some(meta) = self.two_pool.take() {
            for slabs_c in meta.pool_slabs {
                for (s, _) in slabs_c {
                    if s.dsp_va != 0 {
                        self.rpc.unmap_static(s.dsp_va, s.size);
                    }
                    self.rpc.free_rpcmem(s.ptr);
                }
            }
        }
    }
}
