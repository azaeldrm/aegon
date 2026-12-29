use super::*;

static LIVE_TIERS: OnceLock<Mutex<Vec<Weak<MoeRamTier>>>> = OnceLock::new();

fn registry() -> &'static Mutex<Vec<Weak<MoeRamTier>>> {
    LIVE_TIERS.get_or_init(|| Mutex::new(Vec::new()))
}

fn register_tier(tier: &Arc<MoeRamTier>) {
    let mut guard = registry().lock().unwrap();
    guard.retain(|w| w.strong_count() > 0);
    guard.push(Arc::downgrade(tier));
}

struct PageCacheBacking {
    file: unix_page_cache::PageCacheFile,
    locations: Vec<PageCacheEntryLoc>,
    state: Mutex<PageCacheState>,
}

struct AnonBacking {
    num_classes: usize,
    class_strides: [usize; MAX_T2_CLASSES],
    chunk_mmap_bytes: usize,
    slots_per_chunk: [usize; MAX_T2_CLASSES],
    max_slots_per_chunk: usize,
    max_chunks: usize,
    state: Mutex<RamTierState>,
}

enum TierBacking {
    Anon(Box<AnonBacking>),
    PageCache(Box<PageCacheBacking>),
}

fn trim_target_pct(level: i32) -> u64 {
    if level >= TRIM_LEVEL_BACKGROUND {
        100
    } else if level >= TRIM_LEVEL_UI_HIDDEN {
        75
    } else if level >= TRIM_LEVEL_RUNNING_CRITICAL {
        50
    } else if level >= TRIM_LEVEL_MODERATE {
        25
    } else {
        0
    }
}

pub fn trim_all_ram_tiers(level: i32) -> u64 {
    if level < TRIM_LEVEL_MODERATE {
        return 0;
    }
    let live: Vec<Arc<MoeRamTier>> = {
        let mut guard = registry().lock().unwrap();
        let mut out = Vec::with_capacity(guard.len());
        guard.retain(|w| {
            if let Some(arc) = w.upgrade() {
                out.push(arc);
                true
            } else {
                false
            }
        });
        out
    };
    let mut total_freed = 0u64;
    for tier in live {
        total_freed = total_freed.saturating_add(tier.trim_level(level));
    }
    total_freed
}

pub struct MoeRamTier {
    cfg: RamTierConfig,
    hard_max_bytes: u64,
    effective_max_bytes: AtomicU64,
    cap_grows: AtomicU64,
    cap_shrinks: AtomicU64,
    last_cap_change_ms: AtomicU64,
    mem_reader: Arc<dyn Fn() -> Option<(u64, u64)> + Send + Sync>,
    created_at: Instant,
    last_check_ms: AtomicU64,
    backing: TierBacking,
}

impl MoeRamTier {
    pub fn from_env(
        num_layers: usize,
        num_experts: usize,
        slot_stride: usize,
        experts_not_in_t1: usize,
        direct_io_active: bool,
    ) -> Option<Arc<Self>> {
        Self::from_mode(
            num_layers,
            num_experts,
            slot_stride,
            experts_not_in_t1,
            direct_io_active,
            ram_tier_mode_from_env(),
        )
    }

    pub fn from_env_two_class(
        num_layers: usize,
        num_experts: usize,
        slot_strides: [usize; 2],
        experts_not_in_t1: [usize; 2],
        direct_io_active: bool,
    ) -> Option<Arc<Self>> {
        Self::from_mode_two_class(
            num_layers,
            num_experts,
            slot_strides,
            experts_not_in_t1,
            direct_io_active,
            ram_tier_mode_from_env(),
        )
    }

    pub fn from_env_multi_class(
        num_layers: usize,
        num_experts: usize,
        slot_strides: &[usize],
        experts_not_in_t1: &[usize],
        direct_io_active: bool,
    ) -> Option<Arc<Self>> {
        Self::from_mode_multi_class(
            num_layers,
            num_experts,
            slot_strides,
            experts_not_in_t1,
            direct_io_active,
            ram_tier_mode_from_env(),
        )
    }

    pub fn from_env_page_cache(
        num_layers: usize,
        num_experts: usize,
        spec: PageCacheSpec,
        remaining_bytes: u64,
    ) -> Option<Arc<Self>> {
        Self::from_mode_page_cache(
            num_layers,
            num_experts,
            spec,
            remaining_bytes,
            ram_tier_mode_from_env(),
        )
    }

    pub fn from_mode_page_cache(
        num_layers: usize,
        num_experts: usize,
        spec: PageCacheSpec,
        remaining_bytes: u64,
        mode: RamTierMode,
    ) -> Option<Arc<Self>> {
        Self::from_mode_page_cache_with_status(num_layers, num_experts, spec, remaining_bytes, mode)
            .0
    }

    pub fn from_mode_page_cache_with_status(
        num_layers: usize,
        num_experts: usize,
        spec: PageCacheSpec,
        remaining_bytes: u64,
        mode: RamTierMode,
    ) -> (Option<Arc<Self>>, MincoreProbeStatus) {
        if num_layers == 0 || num_experts == 0 || remaining_bytes == 0 {
            return (None, MincoreProbeStatus::Skipped);
        }
        let max_entry = spec
            .locations
            .iter()
            .map(|l| l.padded_len as usize)
            .max()
            .unwrap_or(0);
        if max_entry == 0 {
            return (None, MincoreProbeStatus::Skipped);
        }
        let max_bytes = match mode {
            RamTierMode::Disabled => return (None, MincoreProbeStatus::Skipped),
            RamTierMode::Auto => remaining_bytes,
            RamTierMode::FixedMb(mb) => {
                let cap = (mb as u64).saturating_mul(1024 * 1024);
                cap.min(remaining_bytes)
            }
        };
        if max_bytes < max_entry as u64 {
            return (None, MincoreProbeStatus::Skipped);
        }
        let mut cfg = RamTierConfig::new(num_layers, num_experts, max_entry, max_bytes);
        cfg.hard_max_bytes = remaining_bytes;
        cfg.adaptive_cap = matches!(mode, RamTierMode::Auto);
        cfg.reserve_bytes = ram_tier_reserve_bytes_from_env(0);
        cfg.turn_headroom_margin_bytes = mem_margin_bytes();
        match Self::new_page_cache(cfg, spec) {
            Ok(tier) => (Some(tier), MincoreProbeStatus::Ok),
            Err(e) if e.kind() == io::ErrorKind::Unsupported => {
                (None, MincoreProbeStatus::Unsupported)
            }
            Err(_) => (None, MincoreProbeStatus::Unsupported),
        }
    }

    pub fn from_mode_multi_class(
        num_layers: usize,
        num_experts: usize,
        slot_strides: &[usize],
        experts_not_in_t1: &[usize],
        direct_io_active: bool,
        mode: RamTierMode,
    ) -> Option<Arc<Self>> {
        let mut pairs: Vec<(usize, usize)> = slot_strides
            .iter()
            .zip(experts_not_in_t1.iter())
            .filter_map(|(&s, &n)| if s > 0 && n > 0 { Some((s, n)) } else { None })
            .collect();
        if pairs.is_empty() {
            return None;
        }
        pairs.sort_unstable_by_key(|&(s, _)| s);
        let mut active: Vec<(usize, usize)> = Vec::with_capacity(pairs.len());
        for (s, n) in pairs {
            if let Some(last) = active.last_mut()
                && last.0 == s
            {
                last.1 = last.1.saturating_add(n);
            } else {
                active.push((s, n));
            }
        }
        if active.len() > MAX_T2_CLASSES {
            let n = active.len();
            let mut collapsed: Vec<(usize, usize)> = Vec::with_capacity(MAX_T2_CLASSES);
            let mut start = 0usize;
            for b in 0..MAX_T2_CLASSES {
                let end = ((b + 1) * n) / MAX_T2_CLASSES;
                let max_stride = active[end - 1].0;
                let count: usize = active[start..end].iter().map(|&(_, c)| c).sum();
                collapsed.push((max_stride, count));
                start = end;
            }
            active = collapsed;
        }
        let remaining_bytes = active.iter().fold(0u64, |acc, &(s, n)| {
            acc.saturating_add((n as u64).saturating_mul(s as u64))
        });
        let max_bytes = match mode {
            RamTierMode::Disabled => return None,
            RamTierMode::Auto => {
                if !direct_io_active {
                    return None;
                }
                remaining_bytes
            }
            RamTierMode::FixedMb(mb) => {
                let cap = (mb as u64).saturating_mul(1024 * 1024);
                cap.min(remaining_bytes)
            }
        };
        while active.len() > 1
            && max_bytes < active.last().unwrap().0.next_multiple_of(4096) as u64
        {
            active.pop();
        }
        if active.is_empty() {
            return None;
        }
        let mut max_bytes = max_bytes;
        if active.len() > 2 {
            let min_multi_bytes = (active.len() as u64).saturating_mul(MIN_T2_CHUNK_BYTES as u64);
            if max_bytes < min_multi_bytes {
                let max_stride = active.last().unwrap().0;
                let total_count: usize = active
                    .iter()
                    .fold(0usize, |acc, &(_, c)| acc.saturating_add(c));
                let collapsed_rem = (total_count as u64).saturating_mul(max_stride as u64);
                max_bytes = match mode {
                    RamTierMode::Disabled => return None,
                    RamTierMode::Auto => collapsed_rem,
                    RamTierMode::FixedMb(mb) => (mb as u64)
                        .saturating_mul(1024 * 1024)
                        .min(collapsed_rem),
                };
                active = vec![(max_stride, total_count)];
            }
        }
        if active.len() == 1 {
            let (s0, r0) = active[0];
            let rem = (r0 as u64).saturating_mul(s0 as u64);
            let eff_max = max_bytes.min(rem);
            if eff_max < s0 as u64 {
                return None;
            }
            let mut cfg = RamTierConfig::new(num_layers, num_experts, s0, eff_max);
            cfg.hard_max_bytes = rem;
            cfg.adaptive_cap = matches!(mode, RamTierMode::Auto);
            cfg.chunk_bytes = ram_tier_chunk_bytes_from_env_for_classes(1);
            if (cfg.chunk_bytes as u64) > eff_max {
                cfg.chunk_bytes = eff_max as usize;
            }
            cfg.reserve_bytes = ram_tier_reserve_bytes_from_env(cfg.chunk_bytes as u64);
            cfg.turn_headroom_margin_bytes = mem_margin_bytes();
            return Some(Self::new(cfg));
        }
        let max_s_aligned = active.last().unwrap().0.next_multiple_of(4096) as u64;
        let active_strides: Vec<usize> = active.iter().map(|&(s, _)| s).collect();
        let active_rem = active.iter().fold(0u64, |acc, &(s, n)| {
            acc.saturating_add((n as u64).saturating_mul(s as u64))
        });
        let eff_max = max_bytes.min(active_rem);
        let mut cfg = RamTierConfig::new_multi_class(num_layers, num_experts, &active_strides, eff_max);
        cfg.hard_max_bytes = active_rem;
        cfg.adaptive_cap = matches!(mode, RamTierMode::Auto);
        cfg.chunk_bytes = ram_tier_chunk_bytes_from_env_for_classes(active.len());
        let min_chunks = active.len() as u64;
        if eff_max >= min_chunks * max_s_aligned && eff_max / (cfg.chunk_bytes as u64) < min_chunks
        {
            cfg.chunk_bytes = ((eff_max / min_chunks) as usize).max(max_s_aligned as usize);
        } else if (cfg.chunk_bytes as u64) > eff_max {
            cfg.chunk_bytes = eff_max as usize;
        }
        cfg.reserve_bytes = ram_tier_reserve_bytes_from_env(cfg.chunk_bytes as u64);
        cfg.turn_headroom_margin_bytes = mem_margin_bytes();
        Some(Self::new(cfg))
    }

    pub fn from_mode_two_class(
        num_layers: usize,
        num_experts: usize,
        slot_strides: [usize; 2],
        experts_not_in_t1: [usize; 2],
        direct_io_active: bool,
        mode: RamTierMode,
    ) -> Option<Arc<Self>> {
        let [s0, s1] = slot_strides;
        let [r0, r1] = experts_not_in_t1;
        if s0 == 0 || s1 == 0 || s0 >= s1 {
            return Self::from_mode_multi_class(
                num_layers,
                num_experts,
                &[s0.max(s1)],
                &[r0.saturating_add(r1)],
                direct_io_active,
                mode,
            );
        }
        Self::from_mode_multi_class(
            num_layers,
            num_experts,
            &slot_strides,
            &experts_not_in_t1,
            direct_io_active,
            mode,
        )
    }

    pub fn from_mode(
        num_layers: usize,
        num_experts: usize,
        slot_stride: usize,
        experts_not_in_t1: usize,
        direct_io_active: bool,
        mode: RamTierMode,
    ) -> Option<Arc<Self>> {
        Self::from_mode_multi_class(
            num_layers,
            num_experts,
            &[slot_stride],
            &[experts_not_in_t1],
            direct_io_active,
            mode,
        )
    }

    pub fn new(cfg: RamTierConfig) -> Arc<Self> {
        Self::with_mem_reader(cfg, Arc::new(read_system_memory_effective))
    }

    pub fn new_page_cache(cfg: RamTierConfig, spec: PageCacheSpec) -> io::Result<Arc<Self>> {
        Self::with_page_cache_mem_reader(cfg, spec, Arc::new(read_system_memory_effective))
    }

    pub fn with_page_cache_mem_reader(
        cfg: RamTierConfig,
        spec: PageCacheSpec,
        mem_reader: Arc<dyn Fn() -> Option<(u64, u64)> + Send + Sync>,
    ) -> io::Result<Arc<Self>> {
        let total = cfg
            .num_layers
            .checked_mul(cfg.num_experts)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "expert table overflow"))?;
        if spec.locations.len() != total {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "page-cache locations len mismatch",
            ));
        }
        let hard_max_bytes = if cfg.adaptive_cap {
            cfg.hard_max_bytes.max(cfg.max_bytes)
        } else {
            cfg.max_bytes
        };
        let initial_cap = if cfg.adaptive_cap {
            match (mem_reader)() {
                Some((_, avail)) => avail.saturating_sub(cfg.reserve_bytes).min(cfg.max_bytes),
                None => cfg.max_bytes,
            }
        } else {
            cfg.max_bytes
        };
        let file = unix_page_cache::PageCacheFile::open(&spec.path, spec.min_offset, spec.max_end)?;
        let tier = Arc::new(Self {
            cfg,
            hard_max_bytes,
            effective_max_bytes: AtomicU64::new(initial_cap),
            cap_grows: AtomicU64::new(0),
            cap_shrinks: AtomicU64::new(0),
            last_cap_change_ms: AtomicU64::new(u64::MAX),
            mem_reader,
            created_at: Instant::now(),
            last_check_ms: AtomicU64::new(0),
            backing: TierBacking::PageCache(Box::new(PageCacheBacking {
                file,
                locations: spec.locations,
                state: Mutex::new(PageCacheState::new(total)),
            })),
        });
        if cfg.register_global {
            register_tier(&tier);
        }
        Ok(tier)
    }

    pub fn with_mem_reader(
        cfg: RamTierConfig,
        mem_reader: Arc<dyn Fn() -> Option<(u64, u64)> + Send + Sync>,
    ) -> Arc<Self> {
        assert!(cfg.slot_stride > 0, "slot_stride must be > 0");
        let hard_max_bytes = if cfg.adaptive_cap {
            cfg.hard_max_bytes.max(cfg.max_bytes)
        } else {
            cfg.max_bytes
        };
        let mut active_strides: Vec<usize> = if cfg.num_classes == 0 {
            vec![cfg.slot_stride]
        } else {
            cfg.class_strides[..cfg.num_classes.min(MAX_T2_CLASSES)]
                .iter()
                .copied()
                .filter(|&s| s > 0)
                .collect()
        };
        if active_strides.is_empty() {
            active_strides.push(cfg.slot_stride);
        }
        active_strides.sort_unstable();
        active_strides.dedup();
        let num_classes = active_strides.len();
        let mut class_strides = [0usize; MAX_T2_CLASSES];
        for (i, &s) in active_strides.iter().enumerate() {
            class_strides[i] = s;
        }
        let mut slots_per_chunk = [0usize; MAX_T2_CLASSES];
        let (chunk_mmap_bytes, max_chunks) = if num_classes >= 2 {
            let max_stride = class_strides[num_classes - 1];
            let max_s_aligned = max_stride.next_multiple_of(4096);
            let target = cfg.chunk_bytes.max(max_s_aligned);
            let cap_usize = hard_max_bytes.min(usize::MAX as u64) as usize;
            let chunk_mmap_bytes = if cap_usize >= max_s_aligned {
                (target.min(cap_usize) & !4095).max(max_s_aligned)
            } else {
                max_s_aligned
            };
            for c in 0..num_classes {
                slots_per_chunk[c] = (chunk_mmap_bytes / class_strides[c]).max(1);
            }
            let max_chunks = if hard_max_bytes < chunk_mmap_bytes as u64 {
                0
            } else {
                (hard_max_bytes / chunk_mmap_bytes as u64).min(usize::MAX as u64) as usize
            };
            (chunk_mmap_bytes, max_chunks)
        } else {
            let s0 = class_strides[0];
            let target_chunk = cfg.chunk_bytes.max(s0);
            let max_chunk_by_cap = (hard_max_bytes.min(usize::MAX as u64) as usize).max(s0);
            let eff_chunk_target = target_chunk.min(max_chunk_by_cap);
            let spc = (eff_chunk_target / s0).max(1);
            let raw_chunk_bytes = spc.saturating_mul(s0);
            let chunk_mmap_bytes = raw_chunk_bytes.next_multiple_of(4096);
            let max_chunks = if hard_max_bytes < chunk_mmap_bytes as u64 {
                0
            } else {
                (hard_max_bytes / chunk_mmap_bytes as u64).min(usize::MAX as u64) as usize
            };
            slots_per_chunk[0] = spc;
            (chunk_mmap_bytes, max_chunks)
        };
        let max_slots_per_chunk = slots_per_chunk[0];
        let align_down = |v: u64| {
            let c = chunk_mmap_bytes as u64;
            v.checked_div(c).map_or(0, |n| n * c)
        };
        let initial_cap = if cfg.adaptive_cap {
            let raw = match (mem_reader)() {
                Some((_, avail)) => avail.saturating_sub(cfg.reserve_bytes).min(cfg.max_bytes),
                None => cfg.max_bytes,
            };
            align_down(raw)
        } else {
            align_down(cfg.max_bytes)
        };

        let tier = Arc::new(Self {
            cfg,
            hard_max_bytes,
            effective_max_bytes: AtomicU64::new(initial_cap),
            cap_grows: AtomicU64::new(0),
            cap_shrinks: AtomicU64::new(0),
            last_cap_change_ms: AtomicU64::new(u64::MAX),
            mem_reader,
            created_at: Instant::now(),
            last_check_ms: AtomicU64::new(0),
            backing: TierBacking::Anon(Box::new(AnonBacking {
                num_classes,
                class_strides,
                chunk_mmap_bytes,
                slots_per_chunk,
                max_slots_per_chunk,
                max_chunks,
                state: Mutex::new(RamTierState::new(
                    cfg.num_layers,
                    cfg.num_experts,
                    max_chunks,
                    max_slots_per_chunk,
                )),
            })),
        });
        if cfg.register_global {
            register_tier(&tier);
        }
        tier
    }

    #[inline]
    pub fn is_page_cache(&self) -> bool {
        matches!(self.backing, TierBacking::PageCache(_))
    }

    #[inline]
    pub fn backend_label(&self) -> &'static str {
        match self.backing {
            TierBacking::Anon(_) => "anon",
            TierBacking::PageCache(_) => "pagecache",
        }
    }

    #[inline]
    pub const fn reserve_bytes(&self) -> u64 {
        self.cfg.reserve_bytes
    }

    #[inline]
    pub fn num_classes(&self) -> usize {
        match &self.backing {
            TierBacking::Anon(a) => a.num_classes,
            TierBacking::PageCache(_) => 1,
        }
    }

    #[inline]
    pub fn is_two_class(&self) -> bool {
        match &self.backing {
            TierBacking::Anon(a) => a.num_classes == 2,
            TierBacking::PageCache(_) => false,
        }
    }

    #[inline]
    pub fn is_multi_class(&self) -> bool {
        match &self.backing {
            TierBacking::Anon(a) => a.num_classes >= 2,
            TierBacking::PageCache(_) => false,
        }
    }

    #[inline]
    pub const fn slot_stride(&self) -> usize {
        self.cfg.slot_stride
    }

    #[inline]
    pub fn class_strides(&self) -> [usize; 2] {
        match &self.backing {
            TierBacking::Anon(a) => {
                if a.num_classes >= 2 {
                    [a.class_strides[0], a.class_strides[1]]
                } else {
                    [a.class_strides[0], a.class_strides[0]]
                }
            }
            TierBacking::PageCache(_) => [self.cfg.slot_stride, self.cfg.slot_stride],
        }
    }

    #[inline]
    pub fn multi_class_strides(&self) -> Vec<usize> {
        match &self.backing {
            TierBacking::Anon(a) => a.class_strides[..a.num_classes].to_vec(),
            TierBacking::PageCache(_) => vec![self.cfg.slot_stride],
        }
    }

    #[inline]
    pub fn chunk_bytes(&self) -> usize {
        match &self.backing {
            TierBacking::Anon(a) => a.chunk_mmap_bytes,
            TierBacking::PageCache(_) => self.cfg.chunk_bytes,
        }
    }

    #[inline]
    pub fn slots_per_chunk(&self) -> usize {
        match &self.backing {
            TierBacking::Anon(a) => a.slots_per_chunk[0],
            TierBacking::PageCache(_) => 0,
        }
    }

    #[inline]
    pub fn slots_per_chunk_for_class(&self, cls: usize) -> usize {
        match &self.backing {
            TierBacking::Anon(a) => {
                if cls < a.num_classes {
                    a.slots_per_chunk[cls]
                } else {
                    0
                }
            }
            TierBacking::PageCache(_) => 0,
        }
    }

    #[inline]
    pub fn max_chunks(&self) -> usize {
        match &self.backing {
            TierBacking::Anon(a) => a.max_chunks,
            TierBacking::PageCache(_) => 0,
        }
    }

    #[inline]
    pub const fn max_bytes(&self) -> u64 {
        self.hard_max_bytes
    }

    #[inline]
    pub fn effective_max_bytes(&self) -> u64 {
        self.effective_max_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn cap_shrinks(&self) -> u64 {
        self.cap_shrinks.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn effective_max_chunks(&self) -> usize {
        match &self.backing {
            TierBacking::Anon(a) => {
                let c = a.chunk_mmap_bytes as u64;
                self.effective_max_bytes
                    .load(Ordering::Acquire)
                    .checked_div(c)
                    .unwrap_or(0) as usize
            }
            TierBacking::PageCache(_) => 0,
        }
    }

    #[inline]
    pub const fn is_adaptive(&self) -> bool {
        self.cfg.adaptive_cap
    }

    #[inline]
    fn align_cap_bytes(&self, bytes: u64) -> u64 {
        match &self.backing {
            TierBacking::Anon(a) => {
                let c = a.chunk_mmap_bytes as u64;
                bytes.checked_div(c).map_or(0, |n| n * c)
            }
            TierBacking::PageCache(_) => bytes,
        }
    }

    #[inline]
    fn grow_step_bytes(&self) -> u64 {
        let unit = match &self.backing {
            TierBacking::Anon(a) => a.chunk_mmap_bytes as u64,
            TierBacking::PageCache(_) => self.cfg.slot_stride as u64,
        };
        self.cfg.grow_hysteresis_bytes.max(unit)
    }

    #[inline]
    fn elastic_target_bytes(&self, resident: u64, post_avail: u64) -> u64 {
        let excess = post_avail.saturating_sub(self.cfg.reserve_bytes);
        let raw = match &self.backing {
            TierBacking::Anon(_) => resident.saturating_add(excess).min(self.hard_max_bytes),
            TierBacking::PageCache(_) => excess.min(self.hard_max_bytes),
        };
        self.align_cap_bytes(raw)
    }

    pub fn chunks_resident_by_class(&self) -> [usize; 2] {
        match &self.backing {
            TierBacking::Anon(a) => {
                let st = a.state.lock().unwrap();
                [st.chunks_by_class[0], st.chunks_by_class[1]]
            }
            TierBacking::PageCache(_) => [0, 0],
        }
    }

    pub fn chunks_resident_all_classes(&self) -> Vec<usize> {
        match &self.backing {
            TierBacking::Anon(a) => {
                let st = a.state.lock().unwrap();
                st.chunks_by_class[..a.num_classes].to_vec()
            }
            TierBacking::PageCache(_) => Vec::new(),
        }
    }

    pub fn is_page_in_core(&self, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        match &self.backing {
            TierBacking::Anon(_) => self.contains(key),
            TierBacking::PageCache(pc) => {
                let idx = (key.layer as usize) * self.cfg.num_experts + (key.expert as usize);
                let loc = pc.locations[idx];
                loc.payload_len > 0 && pc.file.is_resident(loc.file_offset, loc.payload_len as usize)
            }
        }
    }

    pub fn contains(&self, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        match &self.backing {
            TierBacking::Anon(a) => a.state.lock().unwrap().key_index.get(key).is_some(),
            TierBacking::PageCache(pc) => {
                let idx = (key.layer as usize) * self.cfg.num_experts + (key.expert as usize);
                let mut st = pc.state.lock().unwrap();
                if !st.nodes[idx].present {
                    return false;
                }
                let loc = pc.locations[idx];
                if pc.file.is_resident(loc.file_offset, loc.payload_len as usize) {
                    true
                } else {
                    st.remove_present(idx, loc.padded_len as u64);
                    st.kernel_reclaimed += 1;
                    false
                }
            }
        }
    }

    pub fn protect_predicted(&self, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        match &self.backing {
            TierBacking::Anon(a) => {
                let mut st = a.state.lock().unwrap();
                let Some(slot_idx) = st.key_index.get(key) else {
                    return false;
                };
                st.set_pred_protected(
                    slot_idx,
                    key.layer as usize,
                    a.max_slots_per_chunk,
                    a.num_classes,
                    &a.slots_per_chunk,
                )
            }
            TierBacking::PageCache(pc) => {
                let idx = (key.layer as usize) * self.cfg.num_experts + (key.expert as usize);
                let mut st = pc.state.lock().unwrap();
                if !st.nodes[idx].present {
                    return false;
                }
                let loc = pc.locations[idx];
                if !pc.file.is_resident(loc.file_offset, loc.payload_len as usize) {
                    st.remove_present(idx, loc.padded_len as u64);
                    st.kernel_reclaimed += 1;
                    return false;
                }
                st.set_pred_protected(idx, key.layer as usize)
            }
        }
    }

    pub fn contains_and_protect(&self, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        match &self.backing {
            TierBacking::Anon(a) => {
                let mut st = a.state.lock().unwrap();
                let Some(slot_idx) = st.key_index.get(key) else {
                    return false;
                };
                let _ = st.set_pred_protected(
                    slot_idx,
                    key.layer as usize,
                    a.max_slots_per_chunk,
                    a.num_classes,
                    &a.slots_per_chunk,
                );
                true
            }
            TierBacking::PageCache(pc) => {
                let idx = (key.layer as usize) * self.cfg.num_experts + (key.expert as usize);
                let mut st = pc.state.lock().unwrap();
                if !st.nodes[idx].present {
                    return false;
                }
                let loc = pc.locations[idx];
                if !pc.file.is_resident(loc.file_offset, loc.payload_len as usize) {
                    st.remove_present(idx, loc.padded_len as u64);
                    st.kernel_reclaimed += 1;
                    return false;
                }
                let _ = st.set_pred_protected(idx, key.layer as usize);
                true
            }
        }
    }

    pub fn is_pred_protected(&self, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        match &self.backing {
            TierBacking::Anon(a) => {
                let st = a.state.lock().unwrap();
                st.key_index
                    .get(key)
                    .is_some_and(|s| st.slots[s].protected_for_layer != NONE_IDX)
            }
            TierBacking::PageCache(pc) => {
                let idx = (key.layer as usize) * self.cfg.num_experts + (key.expert as usize);
                let st = pc.state.lock().unwrap();
                st.nodes[idx].present && st.nodes[idx].protected_for_layer != NONE_IDX
            }
        }
    }

    pub fn retire_predicted_for_layer(&self, layer: usize) -> usize {
        let target = layer as u32;
        match &self.backing {
            TierBacking::Anon(a) => {
                let mut st = a.state.lock().unwrap();
                let mut retired = 0usize;
                let mut i = 0usize;
                while i < st.pred_protected_slots.len() {
                    let slot = st.pred_protected_slots[i];
                    if st.slots[slot].protected_for_layer == target {
                        st.slots[slot].protected_for_layer = NONE_IDX;
                        st.pred_protected_slots.swap_remove(i);
                        if let Some(c) = st.chunks[slot / a.max_slots_per_chunk].as_mut() {
                            c.protected = c.protected.saturating_sub(1);
                        }
                        retired += 1;
                    } else {
                        i += 1;
                    }
                }
                retired
            }
            TierBacking::PageCache(pc) => {
                let mut st = pc.state.lock().unwrap();
                let mut retired = 0usize;
                let mut i = 0usize;
                while i < st.pred_protected_slots.len() {
                    let idx = st.pred_protected_slots[i];
                    if st.nodes[idx].protected_for_layer == target {
                        st.nodes[idx].protected_for_layer = NONE_IDX;
                        st.pred_protected_slots.swap_remove(i);
                        retired += 1;
                    } else {
                        i += 1;
                    }
                }
                retired
            }
        }
    }

    pub fn retire_all_predicted(&self) -> usize {
        match &self.backing {
            TierBacking::Anon(a) => {
                let mut st = a.state.lock().unwrap();
                let retired = st.pred_protected_slots.len();
                let slots: Vec<usize> = std::mem::take(&mut st.pred_protected_slots);
                for slot in slots {
                    st.slots[slot].protected_for_layer = NONE_IDX;
                    if let Some(c) = st.chunks[slot / a.max_slots_per_chunk].as_mut() {
                        c.protected = c.protected.saturating_sub(1);
                    }
                }
                retired
            }
            TierBacking::PageCache(pc) => {
                let mut st = pc.state.lock().unwrap();
                let retired = st.pred_protected_slots.len();
                let slots: Vec<usize> = std::mem::take(&mut st.pred_protected_slots);
                for idx in slots {
                    st.nodes[idx].protected_for_layer = NONE_IDX;
                }
                retired
            }
        }
    }

    pub fn pred_protected_count(&self) -> usize {
        match &self.backing {
            TierBacking::Anon(a) => a.state.lock().unwrap().pred_protected_slots.len(),
            TierBacking::PageCache(pc) => pc.state.lock().unwrap().pred_protected_slots.len(),
        }
    }

    pub fn take_into(&self, key: ExpertKey, dst: &mut [u8]) -> Option<usize> {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return None;
        }
        match &self.backing {
            TierBacking::Anon(a) => {
                let mut st = a.state.lock().unwrap();
                let Some(slot_idx) = st.key_index.get(key) else {
                    st.misses += 1;
                    return None;
                };
                let payload_len = st.slots[slot_idx].payload_len as usize;
                if payload_len > dst.len() {
                    st.misses += 1;
                    return None;
                }
                let src = st.slot_ptr(slot_idx, a.max_slots_per_chunk, &a.class_strides);
                // SAFETY: `src` points to `payload_len` valid bytes in a resident chunk and `dst` is non-overlapping.
                unsafe { ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), payload_len) };

                st.key_index.remove(key);
                st.remove_slot(slot_idx, a.max_slots_per_chunk);
                st.hits += 1;
                Some(payload_len)
            }
            TierBacking::PageCache(pc) => {
                let idx = (key.layer as usize) * self.cfg.num_experts + (key.expert as usize);
                let loc = pc.locations[idx];
                let payload_len = loc.payload_len as usize;
                {
                    let mut st = pc.state.lock().unwrap();
                    if !st.nodes[idx].present || payload_len == 0 || payload_len > dst.len() {
                        st.misses += 1;
                        return None;
                    }
                    if !pc.file.is_resident(loc.file_offset, payload_len) {
                        st.remove_present(idx, loc.padded_len as u64);
                        st.kernel_reclaimed += 1;
                        st.misses += 1;
                        return None;
                    }
                    st.remove_present(idx, loc.padded_len as u64);
                }
                match pc.file.read_into(loc.file_offset, &mut dst[..payload_len]) {
                    Ok(()) => {
                        pc.state.lock().unwrap().hits += 1;
                        Some(payload_len)
                    }
                    Err(_) => {
                        pc.state.lock().unwrap().misses += 1;
                        None
                    }
                }
            }
        }
    }

    fn demote_page_cache(&self, pc: &PageCacheBacking, key: ExpertKey, freq: u8) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        let idx = (key.layer as usize) * self.cfg.num_experts + (key.expert as usize);
        let loc = pc.locations[idx];
        let payload_len = loc.payload_len as usize;
        let padded_len = loc.padded_len as u64;
        if payload_len == 0 || padded_len == 0 {
            return false;
        }
        let cap = self.effective_max_bytes.load(Ordering::Acquire);
        if padded_len > cap {
            pc.file.advise_dontneed(loc.file_offset, loc.padded_len as usize);
            return false;
        }
        if let Some((_, mem_avail)) = (self.mem_reader)()
            && mem_avail < self.cfg.reserve_bytes
        {
            pc.file.advise_dontneed(loc.file_offset, loc.padded_len as usize);
            return false;
        }
        if !pc.file.is_resident(loc.file_offset, payload_len) {
            return false;
        }
        let mut to_evict: Vec<(u64, usize)> = Vec::new();
        {
            let mut st = pc.state.lock().unwrap();
            if st.nodes[idx].present {
                st.nodes[idx].freq = freq;
                st.move_to_front(idx);
                st.demotions += 1;
                return true;
            }
            while st.bytes_resident.saturating_add(padded_len) > cap {
                let Some(victim) = st.find_lru_victim() else {
                    break;
                };
                let vloc = pc.locations[victim];
                st.remove_present(victim, vloc.padded_len as u64);
                st.evictions += 1;
                to_evict.push((vloc.file_offset, vloc.padded_len as usize));
            }
            if st.bytes_resident.saturating_add(padded_len) > cap {
                drop(st);
                for (off, len) in to_evict {
                    pc.file.advise_dontneed(off, len);
                }
                pc.file.advise_dontneed(loc.file_offset, loc.padded_len as usize);
                return false;
            }
            st.nodes[idx].freq = freq;
            st.push_front(idx);
            st.bytes_resident = st.bytes_resident.saturating_add(padded_len);
            if st.bytes_resident > st.peak_bytes_resident {
                st.peak_bytes_resident = st.bytes_resident;
            }
            st.demotions += 1;
        }
        for (off, len) in to_evict {
            pc.file.advise_dontneed(off, len);
        }
        true
    }

    pub fn demote(&self, key: ExpertKey, src: &[u8], freq: u8) -> bool {
        match &self.backing {
            TierBacking::Anon(a) => {
                let effective_max_bytes = self.effective_max_bytes.load(Ordering::Acquire);
                let mut st = a.state.lock().unwrap();
                st.demote_locked(
                    &self.cfg,
                    effective_max_bytes,
                    a.num_classes,
                    &a.class_strides,
                    a.chunk_mmap_bytes,
                    a.max_slots_per_chunk,
                    &a.slots_per_chunk,
                    self.mem_reader.as_ref(),
                    key,
                    src,
                    freq,
                )
            }
            TierBacking::PageCache(pc) => self.demote_page_cache(pc, key, freq),
        }
    }

    pub fn check_prewarm_headroom(&self, next_bytes: usize) -> PrewarmInsertOutcome {
        let effective_max_bytes = self.effective_max_bytes.load(Ordering::Acquire);
        match &self.backing {
            TierBacking::Anon(a) => {
                let Some(cls) = class_for_len(next_bytes, a.num_classes, &a.class_strides) else {
                    return PrewarmInsertOutcome::UnsupportedSize;
                };
                if effective_max_bytes == 0 {
                    return PrewarmInsertOutcome::CapReached;
                }
                let needs_grow = {
                    let st = a.state.lock().unwrap();
                    if st.bytes_resident > effective_max_bytes {
                        return PrewarmInsertOutcome::CapReached;
                    }
                    let has_room = st.has_free_slot(cls)
                        || (a.num_classes > 1 && st.has_empty_chunk_other_than(cls));
                    if has_room {
                        false
                    } else {
                        if st.bytes_resident.saturating_add(a.chunk_mmap_bytes as u64)
                            > effective_max_bytes
                            || st.chunks_resident >= a.max_chunks
                        {
                            return PrewarmInsertOutcome::CapReached;
                        }
                        true
                    }
                };
                if let Some((_, mem_avail)) = (self.mem_reader)() {
                    let needed = if needs_grow {
                        self.cfg
                            .reserve_bytes
                            .saturating_add(a.chunk_mmap_bytes as u64)
                    } else {
                        self.cfg.reserve_bytes
                    };
                    if mem_avail < needed {
                        return PrewarmInsertOutcome::MemoryPressure;
                    }
                }
                PrewarmInsertOutcome::Inserted
            }
            TierBacking::PageCache(pc) => {
                if next_bytes == 0 {
                    return PrewarmInsertOutcome::UnsupportedSize;
                }
                if effective_max_bytes == 0 {
                    return PrewarmInsertOutcome::CapReached;
                }
                if let Some((_, mem_avail)) = (self.mem_reader)()
                    && mem_avail < self.cfg.reserve_bytes
                {
                    return PrewarmInsertOutcome::MemoryPressure;
                }
                let padded = next_bytes.next_multiple_of(4096) as u64;
                let st = pc.state.lock().unwrap();
                if st.bytes_resident.saturating_add(padded) > effective_max_bytes {
                    PrewarmInsertOutcome::CapReached
                } else {
                    PrewarmInsertOutcome::Inserted
                }
            }
        }
    }

    pub fn try_prewarm_insert_anon(&self, key: ExpertKey, src: &[u8]) -> PrewarmInsertOutcome {
        match &self.backing {
            TierBacking::Anon(a) => {
                let effective_max_bytes = self.effective_max_bytes.load(Ordering::Acquire);
                let mut st = a.state.lock().unwrap();
                st.try_prewarm_insert_locked(
                    &self.cfg,
                    effective_max_bytes,
                    a.num_classes,
                    &a.class_strides,
                    a.chunk_mmap_bytes,
                    a.max_slots_per_chunk,
                    &a.slots_per_chunk,
                    self.mem_reader.as_ref(),
                    key,
                    src,
                )
            }
            TierBacking::PageCache(_) => PrewarmInsertOutcome::UnsupportedSize,
        }
    }

    pub fn try_prewarm_page_cache(
        &self,
        key: ExpertKey,
        scratch: &mut Vec<u8>,
    ) -> PrewarmInsertOutcome {
        let TierBacking::PageCache(pc) = &self.backing else {
            return PrewarmInsertOutcome::UnsupportedSize;
        };
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return PrewarmInsertOutcome::UnsupportedSize;
        }
        let idx = (key.layer as usize) * self.cfg.num_experts + (key.expert as usize);
        let loc = pc.locations[idx];
        let payload_len = loc.payload_len as usize;
        let padded_len = loc.padded_len as u64;
        if payload_len == 0 || padded_len == 0 {
            return PrewarmInsertOutcome::UnsupportedSize;
        }
        {
            let mut st = pc.state.lock().unwrap();
            if st.nodes[idx].present {
                if pc.file.is_resident(loc.file_offset, payload_len) {
                    return PrewarmInsertOutcome::AlreadyPresent;
                }
                st.remove_present(idx, padded_len);
                st.kernel_reclaimed += 1;
            }
            let cap = self.effective_max_bytes.load(Ordering::Acquire);
            if cap == 0 || st.bytes_resident.saturating_add(padded_len) > cap {
                return PrewarmInsertOutcome::CapReached;
            }
        }
        if let Some((_, mem_avail)) = (self.mem_reader)()
            && mem_avail < self.cfg.reserve_bytes
        {
            return PrewarmInsertOutcome::MemoryPressure;
        }
        scratch.resize(payload_len, 0u8);
        if let Err(e) = pc.file.read_into(loc.file_offset, &mut scratch[..payload_len]) {
            return if e.kind() == io::ErrorKind::OutOfMemory {
                PrewarmInsertOutcome::MemoryPressure
            } else {
                PrewarmInsertOutcome::UnsupportedSize
            };
        }
        let mut st = pc.state.lock().unwrap();
        if st.nodes[idx].present {
            return PrewarmInsertOutcome::AlreadyPresent;
        }
        let cap = self.effective_max_bytes.load(Ordering::Acquire);
        if cap == 0 || st.bytes_resident.saturating_add(padded_len) > cap {
            drop(st);
            pc.file.advise_dontneed(loc.file_offset, loc.padded_len as usize);
            return PrewarmInsertOutcome::CapReached;
        }
        st.nodes[idx].freq = 0;
        st.push_back(idx);
        st.bytes_resident = st.bytes_resident.saturating_add(padded_len);
        if st.bytes_resident > st.peak_bytes_resident {
            st.peak_bytes_resident = st.bytes_resident;
        }
        PrewarmInsertOutcome::Inserted
    }

    pub fn swap_or_demote(
        &self,
        old_key: ExpertKey,
        old_freq: u8,
        old_len: usize,
        new_key: ExpertKey,
        new_len: usize,
        t1_slot_buf: &mut [u8],
    ) -> bool {
        debug_assert_ne!(old_key, new_key);
        match &self.backing {
            TierBacking::Anon(a) => {
                let mut st = a.state.lock().unwrap();
                let new_in_range = (new_key.layer as usize) < self.cfg.num_layers
                    && (new_key.expert as usize) < self.cfg.num_experts;
                if new_in_range && let Some(slot_idx) = st.key_index.get(new_key) {
                    let stored_len = st.slots[slot_idx].payload_len as usize;
                    let stored_cls = st.slots[slot_idx].class as usize;
                    if stored_len <= t1_slot_buf.len()
                        && old_len <= self.cfg.slot_stride
                        && old_len <= t1_slot_buf.len()
                        && (new_len == 0 || stored_len == new_len)
                    {
                        let old_in_range = (old_key.layer as usize) < self.cfg.num_layers
                            && (old_key.expert as usize) < self.cfg.num_experts;
                        let old_cls_opt = if old_in_range && old_len > 0 {
                            class_for_len(old_len, a.num_classes, &a.class_strides)
                        } else {
                            None
                        };

                        if old_cls_opt == Some(stored_cls) {
                            let t2_ptr =
                                st.slot_ptr(slot_idx, a.max_slots_per_chunk, &a.class_strides);
                            let common = old_len.min(stored_len);
                            let mut tmp = [0u8; 4096];
                            let mut off = 0usize;
                            while off < common {
                                let n = (common - off).min(tmp.len());
                                // SAFETY: `t1_slot_buf` and `t2_ptr` are distinct buffers with at least `common` bytes.
                                unsafe {
                                    ptr::copy_nonoverlapping(
                                        t1_slot_buf.as_ptr().add(off),
                                        tmp.as_mut_ptr(),
                                        n,
                                    );
                                    ptr::copy_nonoverlapping(
                                        t2_ptr.add(off),
                                        t1_slot_buf.as_mut_ptr().add(off),
                                        n,
                                    );
                                    ptr::copy_nonoverlapping(tmp.as_ptr(), t2_ptr.add(off), n);
                                }
                                off += n;
                            }
                            if stored_len > common {
                                // SAFETY: `t2_ptr` holds `stored_len` bytes and `t1_slot_buf` fits `stored_len`.
                                unsafe {
                                    ptr::copy_nonoverlapping(
                                        t2_ptr.add(common),
                                        t1_slot_buf.as_mut_ptr().add(common),
                                        stored_len - common,
                                    );
                                }
                            } else if old_len > common {
                                // SAFETY: `t1_slot_buf` holds `old_len` bytes and `t2_ptr` fits `old_len`.
                                unsafe {
                                    ptr::copy_nonoverlapping(
                                        t1_slot_buf.as_ptr().add(common),
                                        t2_ptr.add(common),
                                        old_len - common,
                                    );
                                }
                            }

                            st.key_index.remove(new_key);
                            st.clear_pred_protected(slot_idx, a.max_slots_per_chunk);
                            if let Some(dup) = st.key_index.get(old_key) {
                                st.key_index.remove(old_key);
                                st.remove_slot(dup, a.max_slots_per_chunk);
                            }
                            st.slots[slot_idx].key = old_key;
                            st.slots[slot_idx].payload_len = old_len as u32;
                            st.slots[slot_idx].freq = old_freq;
                            st.key_index.insert(old_key, slot_idx);
                            st.move_to_front_lru(slot_idx);
                            st.touch_seq = st.touch_seq.wrapping_add(1);
                            let seq = st.touch_seq;
                            if let Some(c) = st.chunks[slot_idx / a.max_slots_per_chunk].as_mut() {
                                c.last_touch_seq = seq;
                            }
                            st.demotions += 1;
                            st.hits += 1;
                            return true;
                        } else if let Some(old_cls) = old_cls_opt {
                            if let Some(dup) = st.key_index.get(old_key) {
                                st.key_index.remove(old_key);
                                st.remove_slot(dup, a.max_slots_per_chunk);
                            }
                            if let Some(dst_slot) = st.pop_free(old_cls) {
                                let dst_ptr =
                                    st.slot_ptr(dst_slot, a.max_slots_per_chunk, &a.class_strides);
                                let src_ptr =
                                    st.slot_ptr(slot_idx, a.max_slots_per_chunk, &a.class_strides);
                                // SAFETY: `dst_ptr`, `src_ptr`, and `t1_slot_buf` are disjoint valid buffers.
                                unsafe {
                                    ptr::copy_nonoverlapping(t1_slot_buf.as_ptr(), dst_ptr, old_len);
                                    ptr::copy_nonoverlapping(
                                        src_ptr,
                                        t1_slot_buf.as_mut_ptr(),
                                        stored_len,
                                    );
                                }
                                st.key_index.remove(new_key);
                                st.remove_slot(slot_idx, a.max_slots_per_chunk);

                                st.slots[dst_slot].key = old_key;
                                st.slots[dst_slot].payload_len = old_len as u32;
                                st.slots[dst_slot].freq = old_freq;
                                st.key_index.insert(old_key, dst_slot);
                                st.push_front(T2SlotState::Occupied, old_cls, dst_slot);
                                st.touch_seq = st.touch_seq.wrapping_add(1);
                                let seq = st.touch_seq;
                                if let Some(c) =
                                    st.chunks[dst_slot / a.max_slots_per_chunk].as_mut()
                                {
                                    c.occupied += 1;
                                    c.last_touch_seq = seq;
                                }
                                st.demotions += 1;
                                st.hits += 1;
                                return true;
                            }
                            let old_bytes = t1_slot_buf[..old_len].to_vec();
                            let src_ptr =
                                st.slot_ptr(slot_idx, a.max_slots_per_chunk, &a.class_strides);
                            // SAFETY: `src_ptr` holds `stored_len` bytes and `t1_slot_buf` fits `stored_len`.
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    src_ptr,
                                    t1_slot_buf.as_mut_ptr(),
                                    stored_len,
                                );
                            }
                            st.key_index.remove(new_key);
                            st.remove_slot(slot_idx, a.max_slots_per_chunk);
                            let effective_max_bytes =
                                self.effective_max_bytes.load(Ordering::Acquire);
                            st.demote_locked(
                                &self.cfg,
                                effective_max_bytes,
                                a.num_classes,
                                &a.class_strides,
                                a.chunk_mmap_bytes,
                                a.max_slots_per_chunk,
                                &a.slots_per_chunk,
                                self.mem_reader.as_ref(),
                                old_key,
                                &old_bytes,
                                old_freq,
                            );
                            st.hits += 1;
                            return true;
                        } else {
                            let src_ptr =
                                st.slot_ptr(slot_idx, a.max_slots_per_chunk, &a.class_strides);
                            // SAFETY: `src_ptr` holds `stored_len` bytes and `t1_slot_buf` fits `stored_len`.
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    src_ptr,
                                    t1_slot_buf.as_mut_ptr(),
                                    stored_len,
                                );
                            }
                            st.key_index.remove(new_key);
                            st.remove_slot(slot_idx, a.max_slots_per_chunk);
                            st.hits += 1;
                            return true;
                        }
                    }
                }

                st.misses += 1;
                if old_len > 0 && old_len <= t1_slot_buf.len() {
                    let effective_max_bytes = self.effective_max_bytes.load(Ordering::Acquire);
                    st.demote_locked(
                        &self.cfg,
                        effective_max_bytes,
                        a.num_classes,
                        &a.class_strides,
                        a.chunk_mmap_bytes,
                        a.max_slots_per_chunk,
                        &a.slots_per_chunk,
                        self.mem_reader.as_ref(),
                        old_key,
                        &t1_slot_buf[..old_len],
                        old_freq,
                    );
                }
                false
            }
            TierBacking::PageCache(pc) => {
                let hit = if new_len == 0 {
                    self.take_into(new_key, t1_slot_buf).is_some()
                } else if new_len <= t1_slot_buf.len() {
                    self.take_into(new_key, &mut t1_slot_buf[..new_len]).is_some()
                } else {
                    pc.state.lock().unwrap().misses += 1;
                    false
                };
                if old_len > 0 {
                    let _ = self.demote_page_cache(pc, old_key, old_freq);
                }
                hit
            }
        }
    }

    pub fn remove(&self, key: ExpertKey) -> bool {
        if (key.layer as usize) >= self.cfg.num_layers
            || (key.expert as usize) >= self.cfg.num_experts
        {
            return false;
        }
        match &self.backing {
            TierBacking::Anon(a) => {
                let mut st = a.state.lock().unwrap();
                let Some(slot_idx) = st.key_index.get(key) else {
                    return false;
                };
                st.key_index.remove(key);
                st.remove_slot(slot_idx, a.max_slots_per_chunk);
                true
            }
            TierBacking::PageCache(pc) => {
                let idx = (key.layer as usize) * self.cfg.num_experts + (key.expert as usize);
                let mut st = pc.state.lock().unwrap();
                if !st.nodes[idx].present {
                    return false;
                }
                let loc = pc.locations[idx];
                st.remove_present(idx, loc.padded_len as u64);
                true
            }
        }
    }

    pub fn maybe_check_pressure(&self, pinned_bytes: u64) -> usize {
        let now_ms = self.created_at.elapsed().as_millis() as u64;
        let last = self.last_check_ms.load(Ordering::Relaxed);
        if now_ms.saturating_sub(last) < self.cfg.pressure_check_interval_ms {
            return 0;
        }
        if self
            .last_check_ms
            .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return 0;
        }
        self.check_pressure_now(pinned_bytes)
    }

    pub fn check_pressure_now(&self, pinned_bytes: u64) -> usize {
        self.check_pressure_inner(pinned_bytes).0
    }

    pub fn check_pressure_now_bytes(&self, pinned_bytes: u64) -> u64 {
        self.check_pressure_inner(pinned_bytes).1
    }

    pub fn rebalance_for_turn(&self, pinned_bytes: u64) -> RebalanceOutcome {
        let sys_mem = (self.mem_reader)();
        let target_free_bytes = self.pressure_deficit_bytes_with(pinned_bytes, sys_mem);
        let (chunks_freed, bytes_freed) = self.shrink_by_bytes(target_free_bytes, false);
        if !self.cfg.adaptive_cap {
            let cap = self.effective_max_bytes.load(Ordering::Acquire);
            return RebalanceOutcome {
                prev_effective_max_bytes: cap,
                effective_max_bytes: cap,
                chunks_freed,
                bytes_freed,
                grew: false,
                shrunk: false,
            };
        }
        let Some((_, mem_avail)) = sys_mem else {
            let cap = self.effective_max_bytes.load(Ordering::Acquire);
            return RebalanceOutcome {
                prev_effective_max_bytes: cap,
                effective_max_bytes: cap,
                chunks_freed,
                bytes_freed,
                grew: false,
                shrunk: false,
            };
        };
        let post_avail = match &self.backing {
            TierBacking::Anon(_) => mem_avail.saturating_add(bytes_freed),
            TierBacking::PageCache(_) => mem_avail,
        };
        let resident = self.bytes_resident();
        let (prev_effective_max_bytes, effective_max_bytes, grew, shrunk) =
            self.adapt_cap(resident, post_avail, bytes_freed > 0);
        RebalanceOutcome {
            prev_effective_max_bytes,
            effective_max_bytes,
            chunks_freed,
            bytes_freed,
            grew,
            shrunk,
        }
    }

    fn adapt_cap(
        &self,
        resident: u64,
        post_avail: u64,
        did_shrink: bool,
    ) -> (u64, u64, bool, bool) {
        let hard_cap = self.align_cap_bytes(self.hard_max_bytes);
        let mut target = self.elastic_target_bytes(resident, post_avail).min(hard_cap);
        if did_shrink {
            target = target.min(self.align_cap_bytes(resident));
        }
        let hysteresis = self.grow_step_bytes();
        loop {
            let cur_cap = self.effective_max_bytes.load(Ordering::Acquire);
            if target < cur_cap {
                let now_ms = self.created_at.elapsed().as_millis() as u64;
                if self
                    .effective_max_bytes
                    .compare_exchange(cur_cap, target, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    self.cap_shrinks.fetch_add(1, Ordering::Relaxed);
                    self.last_cap_change_ms.store(now_ms, Ordering::Release);
                    return (cur_cap, target, false, true);
                }
                continue;
            }
            if target == cur_cap {
                return (cur_cap, cur_cap, false, false);
            }
            if post_avail < self.cfg.reserve_bytes.saturating_add(hysteresis) {
                return (cur_cap, cur_cap, false, false);
            }
            let grows_by = target.saturating_sub(cur_cap);
            let reaches_hard_cap = target == hard_cap;
            if grows_by < hysteresis && !reaches_hard_cap {
                return (cur_cap, cur_cap, false, false);
            }
            let now_ms = self.created_at.elapsed().as_millis() as u64;
            let last = self.last_cap_change_ms.load(Ordering::Acquire);
            if last != u64::MAX
                && now_ms.saturating_sub(last) < self.cfg.pressure_check_interval_ms
            {
                return (cur_cap, cur_cap, false, false);
            }
            if self
                .effective_max_bytes
                .compare_exchange(cur_cap, target, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                self.cap_grows.fetch_add(1, Ordering::Relaxed);
                self.last_cap_change_ms.store(now_ms, Ordering::Release);
                return (cur_cap, target, true, false);
            }
        }
    }

    fn pressure_deficit_bytes(&self, pinned_bytes: u64) -> u64 {
        let sys_mem = (self.mem_reader)();
        self.pressure_deficit_bytes_with(pinned_bytes, sys_mem)
    }

    fn pressure_deficit_bytes_with(&self, pinned_bytes: u64, sys_mem: Option<(u64, u64)>) -> u64 {
        let Some((_, mem_avail)) = sys_mem else {
            return 0;
        };
        let headroom = recheck_pinned_headroom_with(
            pinned_bytes,
            self.cfg.turn_headroom_margin_bytes,
            None,
            sys_mem,
        );
        let shrink_trigger = match &self.backing {
            TierBacking::Anon(a) => self
                .cfg
                .reserve_bytes
                .saturating_sub(a.chunk_mmap_bytes as u64),
            TierBacking::PageCache(_) => self.cfg.reserve_bytes,
        };
        let reserve_deficit = if mem_avail < shrink_trigger {
            self.cfg.reserve_bytes.saturating_sub(mem_avail)
        } else {
            0
        };
        let headroom_deficit = match headroom {
            HeadroomStatus::Low { deficit_bytes, .. } => deficit_bytes,
            HeadroomStatus::Safe { .. } | HeadroomStatus::Unavailable => 0,
        };
        reserve_deficit.max(headroom_deficit)
    }

    fn shrink_by_bytes(&self, target_free_bytes: u64, is_trim: bool) -> (usize, u64) {
        if target_free_bytes == 0 {
            return (0, 0);
        }
        match &self.backing {
            TierBacking::Anon(a) => {
                let mut st = a.state.lock().unwrap();
                let mut freed_chunks = 0usize;
                let mut freed_bytes = 0u64;
                while freed_bytes < target_free_bytes && st.chunks_resident > 0 {
                    let Some(c_idx) = st.pick_coldest_chunk() else {
                        break;
                    };
                    let b = st.free_chunk(
                        c_idx,
                        a.max_slots_per_chunk,
                        &a.slots_per_chunk,
                        is_trim,
                    );
                    if b == 0 {
                        break;
                    }
                    freed_chunks += 1;
                    freed_bytes = freed_bytes.saturating_add(b);
                }
                (freed_chunks, freed_bytes)
            }
            TierBacking::PageCache(pc) => {
                let mut evicted: Vec<(u64, usize)> = Vec::new();
                let mut freed_bytes = 0u64;
                {
                    let mut st = pc.state.lock().unwrap();
                    while freed_bytes < target_free_bytes && st.lru.len > 0 {
                        let Some(victim) = st.find_lru_victim() else {
                            break;
                        };
                        let loc = pc.locations[victim];
                        let len = loc.padded_len as u64;
                        st.remove_present(victim, len);
                        evicted.push((loc.file_offset, loc.padded_len as usize));
                        freed_bytes = freed_bytes.saturating_add(len);
                    }
                    let cnt = evicted.len() as u64;
                    if is_trim {
                        st.entries_freed_trim = st.entries_freed_trim.saturating_add(cnt);
                        st.bytes_freed_trim = st.bytes_freed_trim.saturating_add(freed_bytes);
                    } else {
                        st.entries_freed_pressure = st.entries_freed_pressure.saturating_add(cnt);
                        st.bytes_freed_pressure =
                            st.bytes_freed_pressure.saturating_add(freed_bytes);
                    }
                }
                let freed_count = evicted.len();
                for (off, len) in evicted {
                    pc.file.advise_dontneed(off, len);
                }
                (freed_count, freed_bytes)
            }
        }
    }

    fn check_pressure_inner(&self, pinned_bytes: u64) -> (usize, u64) {
        let out = self.rebalance_for_turn(pinned_bytes);
        (out.chunks_freed, out.bytes_freed)
    }

    pub fn trim_level(&self, level: i32) -> u64 {
        let pct = trim_target_pct(level);
        if pct == 0 {
            return 0;
        }
        if pct >= 100 {
            return self.trim_all();
        }
        let resident = self.bytes_resident();
        let level_target = resident.saturating_mul(pct).div_ceil(100);
        let pressure_target = self.pressure_deficit_bytes(0);
        let target_free = level_target.max(pressure_target);
        self.shrink_by_bytes(target_free, true).1
    }

    pub fn trim_all(&self) -> u64 {
        match &self.backing {
            TierBacking::Anon(a) => {
                let mut st = a.state.lock().unwrap();
                st.trim_all(a.max_slots_per_chunk, &a.slots_per_chunk)
            }
            TierBacking::PageCache(pc) => {
                let freed = {
                    let mut st = pc.state.lock().unwrap();
                    let freed = st.bytes_resident;
                    let cnt = st.lru.len as u64;
                    for node in &mut st.nodes {
                        *node = PcNode::absent();
                    }
                    st.lru = SlotList::empty();
                    st.pred_protected_slots.clear();
                    st.bytes_resident = 0;
                    st.entries_freed_trim = st.entries_freed_trim.saturating_add(cnt);
                    st.bytes_freed_trim = st.bytes_freed_trim.saturating_add(freed);
                    freed
                };
                pc.file.advise_dontneed_all();
                freed
            }
        }
    }

    pub fn stats(&self) -> RamTierStats {
        let effective_max_bytes = self.effective_max_bytes.load(Ordering::Acquire);
        let cap_grows = self.cap_grows.load(Ordering::Relaxed);
        let cap_shrinks = self.cap_shrinks.load(Ordering::Relaxed);
        match &self.backing {
            TierBacking::Anon(a) => {
                let st = a.state.lock().unwrap();
                RamTierStats {
                    hits: st.hits,
                    misses: st.misses,
                    demotions: st.demotions,
                    evictions: st.evictions,
                    kernel_reclaimed: 0,
                    bytes_resident: st.bytes_resident,
                    peak_bytes_resident: st.peak_bytes_resident,
                    effective_max_bytes,
                    cap_grows,
                    cap_shrinks,
                    chunks_allocated: st.chunks_allocated,
                    chunks_resident: st.chunks_resident as u64,
                    chunks_freed_pressure: st.chunks_freed_pressure,
                    chunks_freed_trim: st.chunks_freed_trim,
                    bytes_freed_pressure: st.bytes_freed_pressure,
                    bytes_freed_trim: st.bytes_freed_trim,
                    slots_occupied: st.lru[..a.num_classes]
                        .iter()
                        .map(|l| l.len as u64)
                        .sum(),
                    is_page_cache: false,
                }
            }
            TierBacking::PageCache(pc) => {
                let st = pc.state.lock().unwrap();
                RamTierStats {
                    hits: st.hits,
                    misses: st.misses,
                    demotions: st.demotions,
                    evictions: st.evictions,
                    kernel_reclaimed: st.kernel_reclaimed,
                    bytes_resident: st.bytes_resident,
                    peak_bytes_resident: st.peak_bytes_resident,
                    effective_max_bytes,
                    cap_grows,
                    cap_shrinks,
                    chunks_allocated: 0,
                    chunks_resident: st.lru.len as u64,
                    chunks_freed_pressure: st.entries_freed_pressure,
                    chunks_freed_trim: st.entries_freed_trim,
                    bytes_freed_pressure: st.bytes_freed_pressure,
                    bytes_freed_trim: st.bytes_freed_trim,
                    slots_occupied: st.lru.len as u64,
                    is_page_cache: true,
                }
            }
        }
    }

    pub fn bytes_resident(&self) -> u64 {
        match &self.backing {
            TierBacking::Anon(a) => a.state.lock().unwrap().bytes_resident,
            TierBacking::PageCache(pc) => pc.state.lock().unwrap().bytes_resident,
        }
    }

    pub fn chunks_resident(&self) -> usize {
        match &self.backing {
            TierBacking::Anon(a) => a.state.lock().unwrap().chunks_resident,
            TierBacking::PageCache(pc) => pc.state.lock().unwrap().lru.len,
        }
    }
}

impl Drop for MoeRamTier {
    fn drop(&mut self) {
        match &self.backing {
            TierBacking::Anon(a) => {
                if let Ok(mut st) = a.state.lock() {
                    let _ = st.trim_all(a.max_slots_per_chunk, &a.slots_per_chunk);
                }
            }
            TierBacking::PageCache(pc) => {
                if let Ok(mut st) = pc.state.lock() {
                    for node in &mut st.nodes {
                        *node = PcNode::absent();
                    }
                    st.lru = SlotList::empty();
                    st.pred_protected_slots.clear();
                    st.bytes_resident = 0;
                }
                pc.file.advise_dontneed_all();
            }
        }
    }
}
