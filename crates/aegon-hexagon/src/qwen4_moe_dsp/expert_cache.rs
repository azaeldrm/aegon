use super::*;

pub(crate) struct Qwen4RpcSlab {
    pub(crate) ptr: *mut u8,
    pub(crate) size: usize,
    pub(crate) dsp_va: u64,
}

unsafe impl Send for Qwen4RpcSlab {}
unsafe impl Sync for Qwen4RpcSlab {}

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
    fn partition_prefill_waves(
        &self,
        _layer: usize,
        routes: &[Qwen4RouteOut],
        top_k: usize,
    ) -> Vec<Vec<ExpertAssignment>> {
        let mut single = Vec::with_capacity(routes.len().saturating_mul(top_k));
        for (t, r) in routes.iter().enumerate() {
            for k in 0..top_k {
                single.push(ExpertAssignment {
                    token: t as u32,
                    expert: r.top_idx[k],
                    weight: r.top_w[k],
                });
            }
        }
        vec![single]
    }
    #[allow(clippy::too_many_arguments)]
    fn plan_grouped_assignments<'a>(
        &mut self,
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        _assignments: &[ExpertAssignment],
        routes: &[Qwen4RouteOut],
        top_k: usize,
        _used_rank_mask: &mut [u16; Q4P_BIG_MAX_B],
    ) -> Result<PrefillExpertPlan<'a>, String> {
        self.plan_grouped_batch(weights, layer, en, routes, top_k)
    }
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
    if en.is_fitq {
        let loc = weights.fitq_expert_location(layer, eid as usize)?;
        Ok(loc.payload_len)
    } else if en.is_aegon() {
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
    if en.is_fitq {
        if let Some(df) = direct_file {
            let loc = weights.fitq_expert_location(layer, eid as usize)?;
            if loc.aligned_4k || df.is_using_buffered() {
                return Ok(MissSrc::AegonDirect {
                    file: df.clone(),
                    offset: loc.file_offset,
                    payload_len: loc.payload_len,
                    padded_len: loc.padded_len,
                });
            }
        }
        return Ok(MissSrc::Aegon(weights.fitq_expert_bytes(layer, eid as usize)?));
    }
    if en.is_aegon() {
        if let Some(df) = direct_file {
            let (_, loc, _) = weights.expert_io_location(layer, eid as usize)?;
            if loc.aligned_4k || df.is_using_buffered() {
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
    if en.is_fitq {
        if let Some(df) = direct_file {
            let loc = weights.fitq_expert_location(layer, eid as usize).ok()?;
            if loc.aligned_4k || df.is_using_buffered() {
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
        let loc = weights.fitq_expert_location(layer, eid as usize).ok()?;
        let blob = weights.fitq_expert_bytes(layer, eid as usize).ok()?;
        if blob.len() < loc.payload_len {
            return None;
        }
        return Some((
            PrefetchSrc::Mmap {
                ptr: blob.as_ptr() as usize,
                len: loc.payload_len,
            },
            loc.payload_len,
        ));
    }
    if en.is_aegon() {
        if let Some(df) = direct_file {
            let (_, loc, _) = weights.expert_io_location(layer, eid as usize).ok()?;
            if loc.aligned_4k || df.is_using_buffered() {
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

pub(super) fn analyze_fitq_size_classes(
    cfg: &Qwen4MoeConfig,
    expert_names: &[ExpertNames],
) -> Option<(MultiPoolClassInfo, Vec<u8>)> {
    if expert_names.len() != cfg.num_hidden_layers || expert_names.is_empty() || cfg.num_experts == 0 {
        return None;
    }
    if !expert_names.iter().all(|en| en.is_fitq) {
        return None;
    }
    let total = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);
    let mut strides = Vec::with_capacity(total);
    for en in expert_names {
        let payloads = en.fitq_payload_bytes.as_ref()?;
        if payloads.len() != cfg.num_experts {
            return None;
        }
        for &p in payloads {
            strides.push(HexagonExpertCache::slot_stride_for(p));
        }
    }
    let mut distinct: Vec<usize> = Vec::new();
    for &s in &strides {
        if !distinct.contains(&s) {
            distinct.push(s);
        }
    }
    if distinct.len() < 2 {
        return None;
    }
    let (info, key_classes) = bucket_expert_strides(
        &strides,
        cfg.num_hidden_layers,
        cfg.num_experts,
        MAX_MULTI_POOL_CLASSES,
    );
    if info.slot_strides.len() < 2 {
        return None;
    }
    Some((info, key_classes))
}

pub(crate) struct MultiPoolMeta {
    pub(crate) info: MultiPoolClassInfo,
    pub(crate) floor_slots: Vec<usize>,
    pub(crate) pool_slabs: Vec<Vec<(Qwen4RpcSlab, usize)>>,
    pub(crate) pool_storage: Vec<Vec<ExpertSlotStorage>>,
    pub(crate) pool_bytes: Vec<usize>,
    pub(crate) top_k: usize,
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

pub(crate) struct HexagonExpertCache {
    pub(super) rpc: Arc<FastRpc>,
    pub(super) slabs: Vec<Qwen4RpcSlab>,
    pub(super) storage: Vec<ExpertSlotStorage>,
    pub(super) two_pool: Option<TwoPoolMeta>,
    pub(super) multi_pool: Option<MultiPoolMeta>,
    pub(super) engine: HexagonCacheEngine,
    pub(super) prewarmer: RamTierPrewarmer,
    pub(super) prewarm_t1_bridge: Option<Arc<PrewarmT1Bridge>>,
    pub(super) total_bytes: usize,
}

unsafe impl Send for HexagonExpertCache {}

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

pub(super) fn compute_dsp_dynamic_va_reserve_for_verify(
    cfg: &Qwen4MoeConfig,
    verify_batch: usize,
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
    if verify_batch <= 1 {
        return non_spec as usize;
    }
    let b = verify_batch.min(MAX_VERIFY_BATCH);
    let verify_logits = align_up(
        (b.saturating_mul(cfg.vocab_size).saturating_mul(4)) as u64,
        4096,
    );
    let verify_args = align_up(
        (b.saturating_mul(cfg.hc_hidden_size() + cfg.hidden_size + 128)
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

#[cfg(test)]
pub(super) fn compute_dsp_dynamic_va_reserve_with(
    cfg: &Qwen4MoeConfig,
    speculative_enabled: bool,
    env_override_mb: Option<usize>,
) -> usize {
    compute_dsp_dynamic_va_reserve_for_verify(
        cfg,
        if speculative_enabled { MAX_VERIFY_BATCH } else { 1 },
        env_override_mb,
    )
}

pub(super) fn compute_dsp_dynamic_va_reserve_batch(
    cfg: &Qwen4MoeConfig,
    verify_batch: usize,
) -> usize {
    let env_override_mb = std::env::var("AEGON_DSP_VA_RESERVE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    compute_dsp_dynamic_va_reserve_for_verify(cfg, verify_batch, env_override_mb)
}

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

    if let Some(g) = guard.take() {
        mapper.unmap_region(g);
    }

    Ok(allocated)
}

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

pub(crate) fn allocate_multi_pool_slabs_with_va_reserve<M: DspSlabMapper>(
    mapper: &mut M,
    plan: MultiPoolBudgetPlan,
    hard_floor: &[usize],
    va_reserve_bytes: usize,
) -> Result<Vec<Vec<(M::Handle, usize)>>, String> {
    const MIN_STEP_SLOTS: usize = 8;
    let k = plan.slot_strides.len();
    debug_assert_eq!(hard_floor.len(), k);

    let mut guard = if va_reserve_bytes > 0 {
        Some(mapper.map_region(va_reserve_bytes, false).map_err(|e| {
            format!(
                "failed to reserve {:.1} MiB 32-bit Hexagon DSP VA headroom before multi-pool expert cache: {e}",
                va_reserve_bytes as f64 / (1024.0 * 1024.0)
            )
        })?)
    } else {
        None
    };

    let mut allocated: Vec<Vec<(M::Handle, usize)>> = (0..k).map(|_| Vec::new()).collect();
    let mut alloc_slots = vec![0usize; k];
    let mut alloc_bytes = vec![0usize; k];
    let mut rem_slots = plan.target_slots.clone();
    let mut step_slots: Vec<usize> = plan.slots_per_slab.iter().map(|&s| s.max(1)).collect();
    let mut exhausted = vec![false; k];
    let target_bytes: Vec<usize> = plan.pool_bytes.iter().map(|&b| b.max(1)).collect();

    loop {
        let mut pick: Option<usize> = None;
        for c in 0..k {
            if rem_slots[c] == 0 || exhausted[c] {
                continue;
            }
            if alloc_slots[c] < plan.floor_slots[c] {
                pick = Some(c);
                break;
            }
        }
        if pick.is_none() {
            let mut best_ratio = f64::INFINITY;
            for c in 0..k {
                if rem_slots[c] == 0 || exhausted[c] {
                    continue;
                }
                let r = (alloc_bytes[c] as f64) / (target_bytes[c] as f64);
                if r < best_ratio {
                    best_ratio = r;
                    pick = Some(c);
                }
            }
        }
        let Some(c) = pick else {
            break;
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

    let floor_ok = (0..k).all(|c| alloc_slots[c] >= plan.floor_slots[c]);
    if !floor_ok {
        for slabs_c in &mut allocated {
            for (h, _) in slabs_c.drain(..) {
                mapper.unmap_region(h);
            }
        }
        let mut fallback_ok = false;
        for floors in [plan.floor_slots.as_slice(), hard_floor] {
            let mut mapped_tmp: Vec<(M::Handle, usize)> = Vec::with_capacity(k);
            let mut ok = true;
            for (c, &fl) in floors.iter().enumerate() {
                let bytes = fl.saturating_mul(plan.slot_strides[c]);
                if bytes == 0 {
                    continue;
                }
                match mapper.map_region(bytes, true) {
                    Ok(h) => mapped_tmp.push((h, fl)),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                let mut iter = mapped_tmp.into_iter();
                for (c, &fl) in floors.iter().enumerate() {
                    if fl.saturating_mul(plan.slot_strides[c]) == 0 {
                        continue;
                    }
                    if let Some(entry) = iter.next() {
                        allocated[c].push(entry);
                    }
                }
                fallback_ok = true;
                break;
            }
            for (h, _) in mapped_tmp {
                mapper.unmap_region(h);
            }
        }
        if !fallback_ok {
            if let Some(g) = guard.take() {
                mapper.unmap_region(g);
            }
            return Err("failed to statically map fallback multi-pool Hexagon expert cache".into());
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
            multi_pool: None,
            engine,
            prewarmer: RamTierPrewarmer::disabled(),
            prewarm_t1_bridge: None,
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
            prefetch_pool_workers(),
        );
        Ok(Self {
            rpc,
            slabs,
            storage,
            two_pool: None,
            multi_pool: None,
            engine,
            prewarmer: RamTierPrewarmer::disabled(),
            prewarm_t1_bridge: None,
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

    #[cfg(test)]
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
        Self::new_with_plan_for_verify(
            rpc,
            dsp_handle,
            weights,
            cfg,
            expert_names,
            slot_stride,
            budget,
            va_reserve_bytes,
            DEFAULT_VERIFY_BATCH,
        )
    }

    pub(crate) fn select_io_and_ram_tier_single(
        weights: &WeightSource,
        num_layers: usize,
        num_experts: usize,
        expert_names: &[ExpertNames],
        t1_slots: usize,
        t1_bytes: usize,
        t2_slot_stride: usize,
        experts_not_in_t1: usize,
        direct_file: Option<DirectExpertFile>,
    ) -> (
        Option<DirectExpertFile>,
        Option<Arc<MoeRamTier>>,
        aegon_core::moe_ram_tier::MincoreProbeStatus,
    ) {
        let remaining_bytes = (experts_not_in_t1 as u64).saturating_mul(t2_slot_stride as u64);
        let (pc_opt, probe_status) = Self::try_open_page_cache_tier(
            weights,
            num_layers,
            num_experts,
            expert_names,
            remaining_bytes,
        );
        let (df, ram_tier) = if let Some((pc_df, pc_t2)) = pc_opt {
            (Some(pc_df), Some(pc_t2))
        } else {
            let ram_tier = MoeRamTier::from_env(
                num_layers,
                num_experts,
                t2_slot_stride,
                experts_not_in_t1,
                direct_file.is_some(),
            );
            (direct_file, ram_tier)
        };
        Self::log_t2_init_profile(
            t1_slots,
            t1_bytes,
            df.as_ref(),
            ram_tier.as_ref(),
            probe_status,
        );
        (df, ram_tier, probe_status)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_io_and_ram_tier_multi(
        weights: &WeightSource,
        num_layers: usize,
        num_experts: usize,
        expert_names: &[ExpertNames],
        t1_slots: usize,
        t1_bytes: usize,
        t2_strides: &[usize],
        experts_not_in_t1: &[usize],
        direct_file: Option<DirectExpertFile>,
    ) -> (
        Option<DirectExpertFile>,
        Option<Arc<MoeRamTier>>,
        aegon_core::moe_ram_tier::MincoreProbeStatus,
    ) {
        let remaining_bytes = t2_strides
            .iter()
            .zip(experts_not_in_t1.iter())
            .fold(0u64, |acc, (&s, &n)| {
                acc.saturating_add((n as u64).saturating_mul(s as u64))
            });
        let (pc_opt, probe_status) = Self::try_open_page_cache_tier(
            weights,
            num_layers,
            num_experts,
            expert_names,
            remaining_bytes,
        );
        let (df, ram_tier) = if let Some((pc_df, pc_t2)) = pc_opt {
            (Some(pc_df), Some(pc_t2))
        } else {
            let ram_tier = MoeRamTier::from_env_multi_class(
                num_layers,
                num_experts,
                t2_strides,
                experts_not_in_t1,
                direct_file.is_some(),
            );
            (direct_file, ram_tier)
        };
        Self::log_t2_init_profile(
            t1_slots,
            t1_bytes,
            df.as_ref(),
            ram_tier.as_ref(),
            probe_status,
        );
        (df, ram_tier, probe_status)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_io_and_ram_tier_two_class(
        weights: &WeightSource,
        num_layers: usize,
        num_experts: usize,
        expert_names: &[ExpertNames],
        t1_slots: usize,
        t1_bytes: usize,
        t2_strides: [usize; 2],
        experts_not_in_t1: [usize; 2],
        direct_file: Option<DirectExpertFile>,
    ) -> (
        Option<DirectExpertFile>,
        Option<Arc<MoeRamTier>>,
        aegon_core::moe_ram_tier::MincoreProbeStatus,
    ) {
        Self::select_io_and_ram_tier_multi(
            weights,
            num_layers,
            num_experts,
            expert_names,
            t1_slots,
            t1_bytes,
            &t2_strides,
            &experts_not_in_t1,
            direct_file,
        )
    }

    fn try_open_page_cache_tier(
        weights: &WeightSource,
        num_layers: usize,
        num_experts: usize,
        expert_names: &[ExpertNames],
        remaining_bytes: u64,
    ) -> (
        Option<(DirectExpertFile, Arc<MoeRamTier>)>,
        aegon_core::moe_ram_tier::MincoreProbeStatus,
    ) {
        use aegon_core::moe_ram_tier::{
            MincoreProbeStatus, PageCacheSpec, RamTierBackend, RamTierMode,
            ram_tier_backend_from_env, ram_tier_mode_from_env,
        };

        let mode = ram_tier_mode_from_env();
        if mode == RamTierMode::Disabled || remaining_bytes == 0 {
            return (None, MincoreProbeStatus::Skipped);
        }
        if !expert_names.iter().all(|en| en.is_aegon() || en.is_fitq) {
            return (None, MincoreProbeStatus::Skipped);
        }
        let backend = ram_tier_backend_from_env();
        let use_pc = match backend {
            RamTierBackend::PageCache => true,
            RamTierBackend::Anon => false,
            RamTierBackend::Auto => false,
        };
        if !use_pc {
            return (None, MincoreProbeStatus::Skipped);
        }
        let Some(spec) = PageCacheSpec::from_weights(weights, num_layers, num_experts) else {
            return (None, MincoreProbeStatus::Skipped);
        };
        let Ok(df) = DirectExpertFile::open_buffered_random(&spec.path) else {
            return (None, MincoreProbeStatus::Skipped);
        };
        let (tier_opt, status) = MoeRamTier::from_mode_page_cache_with_status(
            num_layers,
            num_experts,
            spec,
            remaining_bytes,
            mode,
        );
        match tier_opt {
            Some(tier) => (Some((df, tier)), status),
            None => (None, status),
        }
    }

    fn log_t2_init_profile(
        t1_slots: usize,
        t1_bytes: usize,
        direct_file: Option<&DirectExpertFile>,
        ram_tier: Option<&Arc<MoeRamTier>>,
        probe_status: aegon_core::moe_ram_tier::MincoreProbeStatus,
    ) {
        if !profile_enabled() {
            return;
        }
        let io_label = direct_file
            .map(|df| df.active_path_label())
            .unwrap_or("legacy_mmap");
        if let Some(t2) = ram_tier {
            eprintln!(
                "[aegon-t2 init] t1_slots={} ({:.1} MiB) backend={} classes={} chunk={:.0}MiB max={:.1} MiB eff={:.1} MiB reserve={:.1} MiB io={} mincore={}",
                t1_slots,
                t1_bytes as f64 / (1024.0 * 1024.0),
                t2.backend_label(),
                t2.num_classes(),
                t2.chunk_bytes() as f64 / (1024.0 * 1024.0),
                t2.max_bytes() as f64 / (1024.0 * 1024.0),
                t2.effective_max_bytes() as f64 / (1024.0 * 1024.0),
                t2.reserve_bytes() as f64 / (1024.0 * 1024.0),
                io_label,
                probe_status.as_str(),
            );
        } else {
            eprintln!(
                "[aegon-t2 init] t1_slots={} ({:.1} MiB) backend=disabled io={} mincore={}",
                t1_slots,
                t1_bytes as f64 / (1024.0 * 1024.0),
                io_label,
                probe_status.as_str(),
            );
        }
    }

    fn start_prewarmer_if_enabled(
        engine: &HexagonCacheEngine,
        weights: &WeightSource,
        cfg: &Qwen4MoeConfig,
        expert_names: &[ExpertNames],
        storage: &[ExpertSlotStorage],
    ) -> (RamTierPrewarmer, Option<Arc<PrewarmT1Bridge>>) {
        let Some(ram_tier) = engine.ram_tier.as_ref() else {
            return (RamTierPrewarmer::disabled(), None);
        };
        if !prewarm_enabled_from_env() {
            return (RamTierPrewarmer::disabled(), None);
        }
        let WeightSource::Aegon(af) = weights else {
            return (RamTierPrewarmer::disabled(), None);
        };
        let mut entries =
            Vec::with_capacity(cfg.num_hidden_layers.saturating_mul(cfg.num_experts));
        for (layer, en) in expert_names.iter().enumerate().take(cfg.num_hidden_layers) {
            if is_expert_striped(en.stripe_spec()) {
                continue;
            }
            if en.is_fitq {
                for eid in 0..cfg.num_experts {
                    if let Ok(loc) = weights.fitq_expert_location(layer, eid)
                        && loc.payload_len > 0
                    {
                        entries.push(PrewarmEntry {
                            key: ExpertKey::new(layer, eid as u32),
                            file_offset: loc.file_offset,
                            payload_len: loc.payload_len as u32,
                            padded_len: loc.padded_len.max(loc.payload_len) as u32,
                            pool_class: engine.cache.class_of(layer, eid as u32) as u8,
                        });
                    }
                }
            } else if en.is_aegon() {
                for eid in 0..cfg.num_experts {
                    if let Ok((_, loc, _)) = weights.expert_io_location(layer, eid)
                        && loc.payload_len > 0
                    {
                        entries.push(PrewarmEntry {
                            key: ExpertKey::new(layer, eid as u32),
                            file_offset: loc.file_offset,
                            payload_len: loc.payload_len as u32,
                            padded_len: loc.padded_len.max(loc.payload_len) as u32,
                            pool_class: engine.cache.class_of(layer, eid as u32) as u8,
                        });
                    }
                }
            }
        }
        if entries.is_empty() {
            return (RamTierPrewarmer::disabled(), None);
        }
        let num_classes = engine
            .cache
            .multi_class_capacities()
            .map(|v| v.len())
            .unwrap_or(1)
            .max(1);
        let mut initial_free_slots: Vec<Vec<PrewarmT1Slot>> =
            (0..num_classes).map(|_| Vec::new()).collect();
        for (cls, slot_idx) in engine.cache.empty_slots() {
            if (cls as usize) < num_classes && slot_idx < storage.len() {
                let st = storage[slot_idx];
                initial_free_slots[cls as usize].push(PrewarmT1Slot {
                    slot_idx,
                    ptr: st.ptr,
                    stride: st.stride,
                    pool_class: cls,
                });
            }
        }
        let bridge = Arc::new(PrewarmT1Bridge::new(
            cfg.num_hidden_layers,
            cfg.num_experts,
            num_classes,
            initial_free_slots,
            None,
        ));
        let pinned_bytes: u64 = storage.iter().map(|s| s.stride as u64).sum();
        let prewarm_cfg = PrewarmConfig {
            path: Some(af.path().to_path_buf()),
            entries,
            use_direct_io: engine
                .direct_file
                .as_ref()
                .is_some_and(DirectExpertFile::has_direct),
            t1_bridge: Some(Arc::clone(&bridge)),
            pinned_bytes,
            ..PrewarmConfig::default()
        };
        let prewarmer = RamTierPrewarmer::start(Arc::clone(ram_tier), prewarm_cfg);
        (prewarmer, Some(bridge))
    }

    pub(crate) fn enter_foreground(&mut self) -> OwnedPrewarmPauseGuard {
        let guard = self.prewarmer.enter_foreground_owned();
        self.reap_prewarmed_t1();
        guard
    }

    pub(crate) fn reap_prewarmed_t1(&mut self) {
        if let Some(ref bridge) = self.prewarm_t1_bridge {
            for item in bridge.drain_completed() {
                if self.engine.cache.install_prewarmed_slot(item.slot_idx, item.key) {
                    self.engine.needs_dsp_sync[item.slot_idx] = true;
                    self.engine.needs_cpu_clean[item.slot_idx] = false;
                }
            }
            bridge.clear_free_slots();
        }
    }

    pub(crate) fn prewarm_stats(&self) -> PrewarmStats {
        self.prewarmer.stats()
    }

    pub(crate) fn wait_prewarm_done(&mut self) -> PrewarmStats {
        self.prewarmer.wait_until_done();
        self.reap_prewarmed_t1();
        self.prewarmer.stats()
    }

    pub(super) fn new_with_plan_for_verify(
        rpc: Arc<FastRpc>,
        dsp_handle: u64,
        weights: &WeightSource,
        cfg: &Qwen4MoeConfig,
        expert_names: &[ExpertNames],
        slot_stride: usize,
        budget: PinnedBudgetPlan,
        va_reserve_bytes: usize,
        initial_verify_batch: usize,
    ) -> Result<Self, String> {
        let direct_file = open_direct_expert_file_for_weights(weights)?;
        let slab_plan = budget.slab_plan;
        let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);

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

        if let Some((info, key_classes)) = analyze_fitq_size_classes(cfg, expert_names) {
            let k = info.slot_strides.len();
            let mp_plan = plan_multi_pool_budget(
                &info,
                effective_budget_bytes,
                cfg.num_experts_per_tok,
                EXPERT_CACHE_SLAB_BYTES,
            );
            let hard_floor: Vec<usize> = (0..k)
                .map(|c| {
                    cfg.num_experts_per_tok
                        .max(1)
                        .min(info.max_layer_experts[c].max(1))
                        .min(info.total_experts[c])
                })
                .collect();
            let mut mapper = FastRpcSlabMapper {
                rpc: &rpc,
                dsp_handle,
            };
            let mapped = allocate_multi_pool_slabs_with_va_reserve(
                &mut mapper,
                mp_plan.clone(),
                &hard_floor,
                va_reserve_bytes,
            )?;
            let mut pool_slabs: Vec<Vec<(Qwen4RpcSlab, usize)>> = (0..k).map(|_| Vec::new()).collect();
            let mut pool_storage: Vec<Vec<ExpertSlotStorage>> = (0..k).map(|_| Vec::new()).collect();
            let mut pool_bytes = vec![0usize; k];
            for (c, slabs_c) in mapped.into_iter().enumerate() {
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
            let caps: Vec<usize> = pool_storage.iter().map(Vec::len).collect();
            let total_bytes: usize = pool_bytes.iter().copied().sum();
            let mut storage = Vec::with_capacity(caps.iter().copied().sum());
            for ps in &pool_storage {
                storage.extend_from_slice(ps);
            }
            let cap = storage.len();
            let max_stride = info.slot_strides.iter().copied().max().unwrap_or(slot_stride);
            let layer_payload_bytes: Vec<usize> = expert_names
                .iter()
                .map(|en| en.max_payload_bytes())
                .collect();
            let experts_not_in_t1: Vec<usize> = (0..k)
                .map(|c| info.total_experts[c].saturating_sub(caps[c]))
                .collect();
            let mut max_payload_in_class = vec![0usize; k];
            for (l, en) in expert_names.iter().enumerate().take(cfg.num_hidden_layers) {
                if let Some(ref payloads) = en.fitq_payload_bytes {
                    for (e, &p) in payloads.iter().enumerate().take(cfg.num_experts) {
                        let c = key_classes[l * cfg.num_experts + e] as usize;
                        if c < k {
                            max_payload_in_class[c] = max_payload_in_class[c].max(p);
                        }
                    }
                }
            }
            let t2_strides: Vec<usize> = (0..k)
                .map(|c| {
                    if max_payload_in_class[c] > 0 {
                        max_payload_in_class[c]
                            .next_multiple_of(4096)
                            .min(info.slot_strides[c])
                    } else {
                        info.slot_strides[c]
                    }
                })
                .collect();
            let (direct_file, ram_tier, _) = Self::select_io_and_ram_tier_multi(
                weights,
                cfg.num_hidden_layers,
                cfg.num_experts,
                expert_names,
                cap,
                total_bytes,
                &t2_strides,
                &experts_not_in_t1,
                direct_file,
            );
            let mut engine = HexagonCacheEngine::new_multi_pool(
                cfg.num_hidden_layers,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                caps.clone(),
                key_classes,
                max_stride,
                prefetch_pool_workers(),
                direct_file,
                ram_tier,
                layer_payload_bytes,
            );
            engine.set_fitq_expert_payloads(expert_names);
            let eff_floors: Vec<usize> = (0..k)
                .map(|c| mp_plan.floor_slots[c].min(caps[c]))
                .collect();
            let (prewarmer, prewarm_t1_bridge) =
                Self::start_prewarmer_if_enabled(&engine, weights, cfg, expert_names, &storage);
            return Ok(Self {
                rpc,
                slabs: Vec::new(),
                storage,
                two_pool: None,
                multi_pool: Some(MultiPoolMeta {
                    info,
                    floor_slots: eff_floors,
                    pool_slabs,
                    pool_storage,
                    pool_bytes,
                    top_k: cfg.num_experts_per_tok,
                }),
                engine,
                prewarmer,
                prewarm_t1_bridge,
                total_bytes,
            });
        }

        if let Some((info, dtypes, key_classes)) = analyze_expert_size_classes(cfg, expert_names) {
            let large_pct_override = read_q3_pool_pct_env();
            let tp_plan = plan_two_pool_budget(
                info,
                effective_budget_bytes,
                EXPERT_CACHE_SLAB_BYTES,
                cfg.num_experts_per_tok,
                initial_verify_batch.clamp(1, MAX_VERIFY_BATCH),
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
            let (direct_file, ram_tier, _) = Self::select_io_and_ram_tier_two_class(
                weights,
                cfg.num_hidden_layers,
                cfg.num_experts,
                expert_names,
                cap,
                total_bytes,
                t2_strides,
                experts_not_in_t1,
                direct_file,
            );
            let mut engine = HexagonCacheEngine::new_two_pool(
                cfg.num_hidden_layers,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                caps,
                key_classes,
                info.slot_strides[1],
                prefetch_pool_workers(),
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
            let (prewarmer, prewarm_t1_bridge) =
                Self::start_prewarmer_if_enabled(&engine, weights, cfg, expert_names, &storage);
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
                multi_pool: None,
                engine,
                prewarmer,
                prewarm_t1_bridge,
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
        let (direct_file, ram_tier, _) = Self::select_io_and_ram_tier_single(
            weights,
            cfg.num_hidden_layers,
            cfg.num_experts,
            expert_names,
            cap,
            total_bytes,
            t2_slot_stride,
            experts_not_in_t1,
            direct_file,
        );
        let mut engine = HexagonCacheEngine::new_with_tiers(
            cfg.num_hidden_layers,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cap,
            slot_stride,
            prefetch_pool_workers(),
            direct_file,
            ram_tier,
            layer_payload_bytes,
        );
        engine.set_mixed_expert_payloads(cfg.hidden_size, cfg.moe_intermediate_size, expert_names);
        engine.set_fitq_expert_payloads(expert_names);
        let (prewarmer, prewarm_t1_bridge) =
            Self::start_prewarmer_if_enabled(&engine, weights, cfg, expert_names, &storage);
        Ok(Self {
            rpc,
            slabs,
            storage,
            two_pool: None,
            multi_pool: None,
            engine,
            prewarmer,
            prewarm_t1_bridge,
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

    pub(crate) fn multi_pool_info(&self) -> Option<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        if let Some(meta) = self.two_pool.as_ref() {
            return Some((
                vec![meta.pool_storage[0].len(), meta.pool_storage[1].len()],
                meta.pool_bytes.to_vec(),
                meta.info.max_layer_experts.to_vec(),
            ));
        }
        let meta = self.multi_pool.as_ref()?;
        Some((
            meta.pool_storage.iter().map(Vec::len).collect(),
            meta.pool_bytes.clone(),
            meta.info.max_layer_experts.clone(),
        ))
    }

    pub(crate) fn multi_pool_stats(&self) -> Option<(Vec<usize>, Vec<usize>, Vec<usize>, Vec<CacheStats>)> {
        let meta = self.multi_pool.as_ref()?;
        let cs = self.engine.cache.multi_class_stats()?;
        Some((
            meta.info.slot_strides.clone(),
            meta.pool_storage.iter().map(Vec::len).collect(),
            meta.pool_bytes.clone(),
            cs,
        ))
    }

    pub(crate) fn set_verify_batch_floor(&mut self, verify_batch: usize) {
        let b = verify_batch.clamp(1, MAX_VERIFY_BATCH);
        if let Some(meta) = self.two_pool.as_mut() {
            let need = b.saturating_mul(meta.top_k.max(1));
            for c in 0..2 {
                let hard = meta
                    .top_k
                    .max(1)
                    .min(meta.info.max_layer_experts[c].max(1))
                    .min(meta.info.total_experts[c]);
                let pref = need
                    .min(meta.info.max_layer_experts[c].max(1))
                    .saturating_add(16)
                    .min(meta.info.total_experts[c])
                    .max(hard);
                meta.floor_slots[c] = pref.min(meta.pool_storage[c].len());
            }
            return;
        }
        if let Some(meta) = self.multi_pool.as_mut() {
            let need = b.saturating_mul(meta.top_k.max(1));
            for c in 0..meta.info.slot_strides.len() {
                let hard = meta
                    .top_k
                    .max(1)
                    .min(meta.info.max_layer_experts[c].max(1))
                    .min(meta.info.total_experts[c]);
                let pref = need
                    .min(meta.info.max_layer_experts[c].max(1))
                    .saturating_add(16)
                    .min(meta.info.total_experts[c])
                    .max(hard);
                meta.floor_slots[c] = pref.min(meta.pool_storage[c].len());
            }
        }
    }

    pub(crate) fn can_release_va_for(
        &self,
        release_bytes: usize,
        verify_batch: usize,
        cfg: &Qwen4MoeConfig,
    ) -> bool {
        let b = verify_batch.clamp(1, MAX_VERIFY_BATCH);
        if let Some(meta) = self.two_pool.as_ref() {
            let need0 = (b * cfg.num_experts_per_tok)
                .min(meta.info.max_layer_experts[0])
                .saturating_add(16);
            let need1 = (b * cfg.num_experts_per_tok)
                .min(meta.info.max_layer_experts[1])
                .saturating_add(16);
            let cap0 = meta.pool_storage[0].len();
            let cap1 = meta.pool_storage[1].len();
            if cap0 < need0 || cap1 < need1 {
                return false;
            }
            let surplus = (cap0 - need0)
                .saturating_mul(meta.info.slot_strides[0])
                .saturating_add((cap1 - need1).saturating_mul(meta.info.slot_strides[1]));
            surplus >= release_bytes
        } else if let Some(meta) = self.multi_pool.as_ref() {
            let mut surplus = 0usize;
            for c in 0..meta.info.slot_strides.len() {
                let need = (b * cfg.num_experts_per_tok)
                    .min(meta.info.max_layer_experts[c])
                    .saturating_add(16);
                let cap = meta.pool_storage[c].len();
                if cap < need {
                    return false;
                }
                surplus = surplus.saturating_add((cap - need).saturating_mul(meta.info.slot_strides[c]));
            }
            surplus >= release_bytes
        } else {
            let min_slots = (b * cfg.num_experts_per_tok)
                .min(cfg.num_experts)
                .saturating_add(16);
            let stride = self.engine.slot_stride;
            if stride == 0 {
                return false;
            }
            let release_slots = release_bytes.div_ceil(stride);
            self.storage.len().saturating_sub(release_slots) >= min_slots
        }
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

    pub(crate) fn release_va(
        &mut self,
        dsp_handle: u64,
        release_bytes: usize,
        min_slots: usize,
        total_model_experts: usize,
    ) -> Result<usize, String> {
        let _prewarm_guard = self.enter_foreground();
        if release_bytes == 0 {
            return Ok(0);
        }
        if self.two_pool.is_some() {
            return self.release_va_two_pool(dsp_handle, release_bytes, min_slots);
        }
        if self.multi_pool.is_some() {
            return self.release_va_multi_pool(dsp_handle, release_bytes, min_slots);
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

    pub(crate) fn restore_va(
        &mut self,
        dsp_handle: u64,
        target_max_va_bytes: usize,
        total_model_experts: usize,
    ) -> usize {
        self.restore_va_for_verify(
            dsp_handle,
            target_max_va_bytes,
            total_model_experts,
            DEFAULT_VERIFY_BATCH,
        )
    }

    pub(crate) fn restore_va_for_verify(
        &mut self,
        dsp_handle: u64,
        target_max_va_bytes: usize,
        total_model_experts: usize,
        verify_batch: usize,
    ) -> usize {
        let _prewarm_guard = self.enter_foreground();
        if self.two_pool.is_some() {
            return self.restore_va_two_pool(dsp_handle, target_max_va_bytes, verify_batch);
        }
        if self.multi_pool.is_some() {
            return self.restore_va_multi_pool(dsp_handle, target_max_va_bytes);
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

    fn restore_va_two_pool(
        &mut self,
        dsp_handle: u64,
        target_max_va_bytes: usize,
        verify_batch: usize,
    ) -> usize {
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
            verify_batch.clamp(1, MAX_VERIFY_BATCH),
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

    fn release_va_multi_pool(
        &mut self,
        dsp_handle: u64,
        release_bytes: usize,
        min_slots: usize,
    ) -> Result<usize, String> {
        let meta = self.multi_pool.as_mut().unwrap();
        let k = meta.info.slot_strides.len();
        let old_caps: Vec<usize> = meta.pool_storage.iter().map(Vec::len).collect();
        let surplus_slots: Vec<usize> = (0..k)
            .map(|c| old_caps[c].saturating_sub(meta.floor_slots[c]))
            .collect();
        let surplus_bytes: Vec<usize> = (0..k)
            .map(|c| surplus_slots[c].saturating_mul(meta.info.slot_strides[c]))
            .collect();
        let max_releasable: usize = surplus_bytes.iter().copied().sum();
        if release_bytes > max_releasable {
            return Err(format!(
                "cannot release {:.2} MiB from multi-pool Hexagon expert cache: max releasable is {:.2} MiB",
                release_bytes as f64 / 1048576.0,
                max_releasable as f64 / 1048576.0,
            ));
        }
        let mut target_keep_slots = old_caps.clone();
        let mut rem_drop = release_bytes;
        for c in (0..k).rev() {
            if rem_drop == 0 {
                break;
            }
            let stride = meta.info.slot_strides[c];
            let drop_s = rem_drop.div_ceil(stride).min(surplus_slots[c]);
            target_keep_slots[c] -= drop_s;
            rem_drop = rem_drop.saturating_sub(drop_s.saturating_mul(stride));
        }
        let kept_sum: usize = target_keep_slots.iter().copied().sum();
        if kept_sum < min_slots {
            return Err(format!(
                "cannot release {:.2} MiB from multi-pool Hexagon expert cache: would leave {kept_sum} < min_slots {min_slots}",
                release_bytes as f64 / 1048576.0,
            ));
        }
        self.engine.drain_prefetches();
        let meta = self.multi_pool.as_mut().unwrap();
        let mut kept_caps = old_caps.clone();
        let mut freed_bytes = 0usize;
        for c in 0..k {
            let stride = meta.info.slot_strides[c];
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
        let new_caps: Vec<usize> = meta.pool_storage.iter().map(Vec::len).collect();
        self.storage.clear();
        for ps in &meta.pool_storage {
            self.storage.extend_from_slice(ps);
        }
        self.engine.resize_multi_pool_slots(&old_caps, &kept_caps, &new_caps);
        Ok(freed_bytes)
    }

    fn restore_va_multi_pool(&mut self, dsp_handle: u64, target_max_va_bytes: usize) -> usize {
        let (info, top_k, old_caps) = {
            let meta = self.multi_pool.as_ref().unwrap();
            (
                meta.info.clone(),
                meta.top_k,
                meta.pool_storage.iter().map(Vec::len).collect::<Vec<_>>(),
            )
        };
        let plan = plan_multi_pool_budget(&info, target_max_va_bytes, top_k, EXPERT_CACHE_SLAB_BYTES);
        let k = info.slot_strides.len();
        let target_caps: Vec<usize> = (0..k).map(|c| plan.target_slots[c].max(old_caps[c])).collect();
        if target_caps == old_caps {
            return 0;
        }
        self.engine.drain_prefetches();
        let meta = self.multi_pool.as_mut().unwrap();
        let mut added_bytes = 0usize;
        for c in 0..k {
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
        let new_caps: Vec<usize> = meta.pool_storage.iter().map(Vec::len).collect();
        if new_caps != old_caps {
            self.storage.clear();
            for ps in &meta.pool_storage {
                self.storage.extend_from_slice(ps);
            }
            self.engine.resize_multi_pool_slots(&old_caps, &old_caps, &new_caps);
        }
        added_bytes
    }

    pub(crate) fn set_batch_prefetch_mode(&self, active: bool) {
        if active {
            self.engine.prefetch_pool.set_clean_dcache(false);
            self.engine
                .prefetch_pool
                .set_prefetch_worker_limit(batch_prefetch_workers());
        } else {
            self.engine.prefetch_pool.set_clean_dcache(true);
            self.engine
                .prefetch_pool
                .set_prefetch_worker_limit(usize::MAX);
        }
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

    fn partition_prefill_waves(
        &self,
        layer: usize,
        routes: &[Qwen4RouteOut],
        top_k: usize,
    ) -> Vec<Vec<ExpertAssignment>> {
        self.engine.partition_prefill_waves(layer, routes, top_k)
    }

    fn plan_grouped_assignments<'a>(
        &mut self,
        weights: &'a WeightSource,
        layer: usize,
        en: &ExpertNames,
        assignments: &[ExpertAssignment],
        routes: &[Qwen4RouteOut],
        top_k: usize,
        used_rank_mask: &mut [u16; Q4P_BIG_MAX_B],
    ) -> Result<PrefillExpertPlan<'a>, String> {
        self.engine.plan_grouped_assignments(
            &self.storage,
            weights,
            layer,
            en,
            assignments,
            routes,
            top_k,
            used_rank_mask,
        )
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
        self.prewarmer.stop();
        self.engine.drain_prefetches();
        if profile_enabled() {
            let pw = self.prewarmer.stats();
            if self.engine.ram_tier_stats().is_some() || pw.status != PrewarmStatus::Disabled {
                eprintln!(
                    "[aegon-prewarm summary] prewarm_experts={} (t1={} t2={} total={}) prewarm_mb={:.1} prewarm_ms={} active_ms={} prewarm_mb_s={:.1} prewarm_status={}",
                    pw.experts_prewarmed,
                    pw.t1_experts,
                    pw.t2_experts,
                    pw.experts_total,
                    pw.bytes_prewarmed as f64 / (1024.0 * 1024.0),
                    pw.elapsed_ms,
                    pw.active_ms,
                    pw.active_mb_per_s(),
                    pw.status.as_str(),
                );
            }
        }
        if profile_enabled()
            && let Some(t2) = self.engine.ram_tier_stats()
        {
            eprintln!(
                "[aegon-t2 summary] backend={} hits={} misses={} ({:.1}%) demotions={} evictions={} kernel_reclaimed={} resident={:.1} MiB peak={:.1} MiB slots={} freed_pressure={:.1} MiB ({}) freed_trim={:.1} MiB ({}) eff_max={:.1} MiB cap_grows={} cap_shrinks={}",
                if t2.is_page_cache { "pagecache" } else { "anon" },
                t2.hits,
                t2.misses,
                t2.hit_rate() * 100.0,
                t2.demotions,
                t2.evictions,
                t2.kernel_reclaimed,
                t2.bytes_resident as f64 / (1024.0 * 1024.0),
                t2.peak_bytes_resident as f64 / (1024.0 * 1024.0),
                t2.slots_occupied,
                t2.bytes_freed_pressure as f64 / (1024.0 * 1024.0),
                t2.chunks_freed_pressure,
                t2.bytes_freed_trim as f64 / (1024.0 * 1024.0),
                t2.chunks_freed_trim,
                t2.effective_max_bytes as f64 / (1024.0 * 1024.0),
                t2.cap_grows,
                t2.cap_shrinks,
            );
        }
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
        if let Some(meta) = self.multi_pool.take() {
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

#[cfg(all(test, unix))]
mod page_cache_tier_tests {
    use super::*;
    use aegon_core::moe_ram_tier::{PageCacheEntryLoc, PageCacheSpec, RamTierConfig};
    use std::alloc::{Layout, alloc, dealloc};
    use std::io::Write;

    #[test]
    fn hexagon_cache_engine_page_cache_t2_byte_exact_and_trim_safe() {
        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_hvx_pc_tier_test_{}.bin",
            std::process::id()
        ));
        let padded_len = 16_384usize;
        let payload_bytes = 12_000usize;
        let slot_stride = HexagonExpertCache::slot_stride_for(padded_len);
        let n_layers = 2usize;
        let n_experts = 8usize;
        let n_slots = 2usize;

        let mut file_bytes = vec![0u8; n_layers * n_experts * padded_len];
        let mut locations = Vec::with_capacity(n_layers * n_experts);
        for l in 0..n_layers {
            for e in 0..n_experts {
                let idx = l * n_experts + e;
                let base = idx * padded_len;
                for i in 0..payload_bytes {
                    file_bytes[base + i] = (((l + 1) * 53 + (e + 1) * 97) ^ (i * 29)) as u8;
                }
                locations.push(PageCacheEntryLoc {
                    file_offset: base as u64,
                    payload_len: payload_bytes as u32,
                    padded_len: padded_len as u32,
                });
            }
        }
        {
            let mut f = std::fs::File::create(&tmp_path).unwrap();
            f.write_all(&file_bytes).unwrap();
            f.sync_all().unwrap();
        }

        let df = DirectExpertFile::open_buffered_random(&tmp_path).unwrap();
        df.advise_dontneed(0, file_bytes.len());

        let slab_layout = Layout::from_size_align(n_slots * slot_stride, 4096).unwrap();
        // SAFETY: `slab_layout` has non-zero size and 4096-byte alignment; freed before test returns.
        let slab_ptr = unsafe { alloc(slab_layout) };
        assert!(!slab_ptr.is_null());
        // SAFETY: `slab_ptr` points to `n_slots * slot_stride` writable bytes.
        unsafe { std::ptr::write_bytes(slab_ptr, 0xCC, n_slots * slot_stride) };
        let storage: Vec<ExpertSlotStorage> = (0..n_slots)
            .map(|i| {
                let off = i * slot_stride;
                ExpertSlotStorage {
                    slab_idx: 0,
                    offset: off,
                    stride: slot_stride,
                    // SAFETY: `off < n_slots * slot_stride`.
                    ptr: unsafe { slab_ptr.add(off) },
                    dsp_va: 0x3400_0000 + off as u32,
                }
            })
            .collect();

        let en = ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: true,
            is_aegon_3d: false,
            is_fitq: false,
            fitq_shared_gu_in: false,
            fitq_payload_bytes: None,
            aegon_homo_dtype: Some(ExpertDType::Q2G64),
            aegon_mixed_dtypes: None,
            exp_fmt: 3,
            down_fmt: 3,
            hs: 0,
            inter: 0,
            exps_had_log2: 0,
            gate: String::new(),
            up: String::new(),
            down: String::new(),
            gate_bytes: 4000,
            up_bytes: 4000,
            down_bytes: 4000,
            gate_is_q4k: false,
            up_is_q4k: false,
            down_is_q4k: false,
        };

        let mut t2_cfg = RamTierConfig::new(
            n_layers,
            n_experts,
            padded_len,
            (6 * padded_len) as u64,
        );
        t2_cfg.reserve_bytes = 0;
        t2_cfg.register_global = false;
        let spec = PageCacheSpec {
            path: tmp_path.clone(),
            locations,
            min_offset: 0,
            max_end: file_bytes.len() as u64,
        };
        let t2 = MoeRamTier::new_page_cache(t2_cfg, spec).unwrap();

        let mut eng = HexagonCacheEngine::new_with_tiers(
            n_layers,
            n_experts,
            2,
            n_slots,
            slot_stride,
            1,
            Some(df.clone()),
            Some(Arc::clone(&t2)),
            vec![payload_bytes; n_layers],
        );

        let load_pair = |eng: &mut HexagonCacheEngine, pair: [u32; 2]| {
            let mut decs = [SlotDecision::Hit(0); 2];
            eng.plan_single_with_retry(&storage, 0, &pair, &mut decs).unwrap();
            let mut filled = [false; 2];
            let misses: Vec<_> = decs
                .iter()
                .enumerate()
                .filter_map(|(i, d)| match *d {
                    SlotDecision::Miss(slot) => Some((i, slot, pair[i])),
                    _ => None,
                })
                .collect();
            if !misses.is_empty() {
                let evs = eng.cache.last_evictions();
                eng.resolve_misses_against_t2(&storage, 0, payload_bytes, &misses, evs, &mut filled);
            }
            let mut jobs = Vec::new();
            for (i, d) in decs.iter().enumerate() {
                if let SlotDecision::Miss(slot) = *d
                    && !filled[i]
                {
                    jobs.push(MissJob {
                        dst_addr: storage[slot].ptr as usize,
                        slot_stride,
                        src: MissSrc::AegonDirect {
                            file: df.clone(),
                            offset: (pair[i] as usize * padded_len) as u64,
                            payload_len: payload_bytes,
                            padded_len,
                        },
                    });
                }
            }
            run_miss_jobs_dio(&jobs, &en, slot_stride, eng.direct_pool()).unwrap();
            for (i, d) in decs.iter().enumerate() {
                let slot = d.slot();
                // SAFETY: `storage[slot].ptr` is valid for `slot_stride` bytes.
                let got = unsafe { std::slice::from_raw_parts(storage[slot].ptr, slot_stride) };
                let eid = pair[i] as usize;
                assert_eq!(
                    &got[..payload_bytes],
                    &file_bytes[eid * padded_len..eid * padded_len + payload_bytes]
                );
                assert!(got[payload_bytes..payload_bytes + 128].iter().all(|&b| b == 0));
            }
            for s in 0..n_slots {
                if let Some(k) = eng.cache.slot_key(s) {
                    assert!(!t2.contains(k), "duplicate key {k:?} in T1 and PageCache T2");
                }
            }
        };

        load_pair(&mut eng, [0, 1]);
        assert_eq!(df.stats().buffered_reads, 2);
        assert_eq!(t2.stats().demotions, 0);

        load_pair(&mut eng, [2, 3]);
        assert_eq!(df.stats().buffered_reads, 4);
        assert!(t2.contains(ExpertKey::new(0, 0)));
        assert!(t2.contains(ExpertKey::new(0, 1)));
        assert_eq!(t2.bytes_resident(), (2 * padded_len) as u64);

        load_pair(&mut eng, [0, 1]);
        assert_eq!(
            df.stats().buffered_reads,
            4,
            "PageCache T2 hits must skip flash reads completely"
        );
        assert_eq!(t2.stats().hits, 2);
        assert!(t2.contains(ExpertKey::new(0, 2)));
        assert!(t2.contains(ExpertKey::new(0, 3)));
        assert!(!t2.contains(ExpertKey::new(0, 0)));
        assert!(!t2.contains(ExpertKey::new(0, 1)));

        let freed = t2.trim_all();
        assert_eq!(freed, (2 * padded_len) as u64);
        assert_eq!(t2.bytes_resident(), 0);
        assert!(!t2.is_page_in_core(ExpertKey::new(0, 2)));
        assert!(!t2.is_page_in_core(ExpertKey::new(0, 3)));

        load_pair(&mut eng, [2, 3]);
        assert_eq!(df.stats().buffered_reads, 6);

        eng.drain_prefetches();
        drop(eng);
        // SAFETY: `slab_ptr` was allocated with `slab_layout`.
        unsafe { dealloc(slab_ptr, slab_layout) };
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn mincore_unsupported_falls_back_to_anon_t2_and_direct_io() {
        let _backend = aegon_core::moe_ram_tier::ScopedRamTierBackendOverride::new(
            aegon_core::moe_ram_tier::RamTierBackend::PageCache,
        );
        use aegon_core::format::{AegonWriter, ArchId, DType, TENSOR_FLAG_EXPERT_ALIGN_4K};
        use aegon_core::moe_ram_tier::{MincoreProbeStatus, ScopedMincoreProbeOverride};

        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_hvx_mincore_fb_{}.aegon",
            std::process::id()
        ));
        let hs = 512usize;
        let inter = 256usize;
        let n_layers = 2usize;
        let n_experts = 8usize;
        let dt = ExpertDType::Q2G64;
        let rec = dt.record_bytes(hs, inter);
        let stride_4k = rec.next_multiple_of(4096);

        let mut wr = AegonWriter::create(&tmp_path, ArchId::QwenMoE, b"{}", b"").unwrap();
        for l in 0..n_layers {
            let mut blob = vec![0u8; n_experts * stride_4k];
            for e in 0..n_experts {
                let b0 = e * stride_4k;
                for i in 0..rec {
                    blob[b0 + i] = ((l * 31 + e * 17 + i) & 0xFF) as u8;
                }
            }
            wr.add_tensor_with_flags(
                &format!("blk.{l}.{}", dt.tensor_suffix()),
                dt.dtype(),
                &[n_experts as u64, stride_4k as u64],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
                &blob,
            )
            .unwrap();
        }
        wr.add_tensor("dummy.norm", DType::F32, &[4], &[0u8; 16])
            .unwrap();
        wr.finish().unwrap();

        let ws = WeightSource::open(&tmp_path).unwrap();
        let make_en = || ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: true,
            is_aegon_3d: false,
            is_fitq: false,
            fitq_shared_gu_in: false,
            fitq_payload_bytes: None,
            aegon_homo_dtype: Some(dt),
            aegon_mixed_dtypes: None,
            exp_fmt: 3,
            down_fmt: 3,
            hs,
            inter,
            exps_had_log2: 0,
            gate: String::new(),
            up: String::new(),
            down: String::new(),
            gate_bytes: dt.gate_bytes(hs, inter),
            up_bytes: dt.gate_bytes(hs, inter),
            down_bytes: dt.down_bytes(hs, inter),
            gate_is_q4k: false,
            up_is_q4k: false,
            down_is_q4k: false,
        };
        let ens = vec![make_en(), make_en()];

        let evict_fd = aegon_core::moe_prefetch::DirectExpertFile::open_buffered_random(&tmp_path)
            .unwrap();
        let file_len = std::fs::metadata(&tmp_path).unwrap().len() as usize;
        evict_fd.advise_dontneed(0, file_len);
        drop(evict_fd);

        let df_ok = open_direct_expert_file_for_weights(&ws).unwrap();
        let (sel_df_ok, sel_t2_ok, status_ok) = HexagonExpertCache::select_io_and_ram_tier_single(
            &ws,
            n_layers,
            n_experts,
            &ens,
            4,
            4 * stride_4k,
            stride_4k,
            12,
            df_ok,
        );
        assert_eq!(status_ok, MincoreProbeStatus::Ok);
        assert!(sel_df_ok.as_ref().is_some_and(|d| d.is_using_buffered()));
        assert!(sel_t2_ok.as_ref().is_some_and(|t| t.is_page_cache()));
        drop(sel_t2_ok);

        {
            let _deny = ScopedMincoreProbeOverride::new(false);
            let df_fb = open_direct_expert_file_for_weights(&ws).unwrap();
            let had_direct = df_fb.as_ref().is_some_and(|d| d.has_direct());
            let (sel_df_fb, sel_t2_fb, status_fb) =
                HexagonExpertCache::select_io_and_ram_tier_single(
                    &ws,
                    n_layers,
                    n_experts,
                    &ens,
                    4,
                    4 * stride_4k,
                    stride_4k,
                    12,
                    df_fb,
                );
            assert_eq!(status_fb, MincoreProbeStatus::Unsupported);
            if had_direct {
                assert!(sel_df_fb.as_ref().is_some_and(|d| d.has_direct()));
                let t2 = sel_t2_fb.expect("fallback must keep anonymous T2 active");
                assert!(!t2.is_page_cache());
                assert_eq!(t2.backend_label(), "anon");
            }
        }

        drop(ws);
        let _ = std::fs::remove_file(&tmp_path);
    }
}
