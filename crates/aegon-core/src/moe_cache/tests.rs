use super::*;
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

struct ClockBaseline {
    keys: Vec<u64>,
    used: Vec<bool>,
    pin_epoch: Vec<u64>,
    map: HashMap<u64, usize>,
    hand: usize,
    epoch: u64,
    hits: u64,
    misses: u64,
}

impl ClockBaseline {
    fn new(cap: usize) -> Self {
        Self {
            keys: vec![u64::MAX; cap],
            used: vec![false; cap],
            pin_epoch: vec![0; cap],
            map: HashMap::with_capacity(cap * 2),
            hand: 0,
            epoch: 1,
            hits: 0,
            misses: 0,
        }
    }

    fn access_layer(&mut self, layer: usize, experts: &[u32]) {
        self.epoch = self.epoch.wrapping_add(1);
        let cur = self.epoch;
        let mut missed = [false; 16];
        for (i, &eid) in experts.iter().enumerate() {
            let k = ExpertKey::new(layer, eid).to_u64();
            if let Some(&s) = self.map.get(&k) {
                self.used[s] = true;
                self.pin_epoch[s] = cur;
                self.hits += 1;
            } else {
                missed[i] = true;
                self.misses += 1;
            }
        }
        let n = self.keys.len();
        for (i, &eid) in experts.iter().enumerate() {
            if !missed[i] {
                continue;
            }
            let k = ExpertKey::new(layer, eid).to_u64();
            let s = loop {
                let idx = self.hand;
                self.hand += 1;
                if self.hand >= n {
                    self.hand = 0;
                }
                if self.pin_epoch[idx] == cur {
                    continue;
                }
                if self.used[idx] {
                    self.used[idx] = false;
                    continue;
                }
                break idx;
            };
            if self.keys[s] != u64::MAX {
                self.map.remove(&self.keys[s]);
            }
            self.keys[s] = k;
            self.used[s] = true;
            self.pin_epoch[s] = cur;
            self.map.insert(k, s);
        }
    }

    fn hit_rate(&self) -> f64 {
        self.hits as f64 / (self.hits + self.misses) as f64
    }
}

fn zipf_cdf(n: usize, s: f64) -> Vec<f64> {
    let mut cdf = Vec::with_capacity(n);
    let mut acc = 0.0;
    for r in 1..=n {
        acc += 1.0 / (r as f64).powf(s);
        cdf.push(acc);
    }
    for v in &mut cdf {
        *v /= acc;
    }
    cdf
}

fn sample_zipf(rng: &mut Rng, cdf: &[f64]) -> usize {
    let u = rng.next_f64();
    cdf.partition_point(|&c| c < u).min(cdf.len() - 1)
}

#[test]
fn zipf_trace_beats_clock_baseline_across_capacities() {
    let num_layers = 40usize;
    let num_experts = 256usize;
    let top_k = 8usize;
    let total_experts = num_layers * num_experts;
    let num_tokens = 250usize;

    let mut rng = Rng::new(0xAE60_0420_CAFE_BABE);
    let mut perms: Vec<Vec<u32>> = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        let mut p: Vec<u32> = (0..num_experts as u32).collect();
        for i in (1..num_experts).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            p.swap(i, j);
        }
        perms.push(p);
    }

    for &skew in &[0.8f64, 1.0, 1.2] {
        let cdf = zipf_cdf(num_experts, skew);
        let mut trace_rng = Rng::new(0x1234_5678_9ABC_DEF0 ^ (skew.to_bits()));

        let mut trace: Vec<(usize, [u32; 8])> = Vec::with_capacity(num_tokens * num_layers);
        for _tok in 0..num_tokens {
            for layer in 0..num_layers {
                let mut chosen = [0u32; 8];
                let mut k = 0usize;
                while k < top_k {
                    let rank = sample_zipf(&mut trace_rng, &cdf);
                    let eid = perms[layer][rank];
                    if !chosen[..k].contains(&eid) {
                        chosen[k] = eid;
                        k += 1;
                    }
                }
                trace.push((layer, chosen));
            }
        }

        for &pct in &[10usize, 20, 30] {
            let cap = total_experts * pct / 100;
            let mut cache = ExpertCache::new(ExpertCacheConfig::new(
                num_layers,
                num_experts,
                top_k,
                cap,
            ));
            let mut clock = ClockBaseline::new(cap);
            let mut out = [SlotDecision::Hit(0); 8];

            for &(layer, ref exps) in &trace {
                cache.plan_single(layer, exps, &mut out).unwrap();
                clock.access_layer(layer, exps);
            }

            let new_hr = cache.stats().hit_rate();
            let clk_hr = clock.hit_rate();
            println!(
                "Zipf s={skew:.1} cap={pct}% ({cap} slots): TinyLFU-SLRU={:.2}% vs CLOCK={:.2}% (delta={:+.2} pp)",
                new_hr * 100.0,
                clk_hr * 100.0,
                (new_hr - clk_hr) * 100.0
            );
            assert!(
                new_hr > clk_hr,
                "expected TinyLFU-SLRU ({:.4}) > CLOCK ({:.4}) at s={skew}, cap={pct}%",
                new_hr,
                clk_hr
            );
        }
    }
}

#[test]
fn scan_resistance_protects_hot_set_against_one_off_burst() {
    let num_layers = 4;
    let num_experts = 512;
    let top_k = 8;
    let cap = 128;
    let mut cache = ExpertCache::new(ExpertCacheConfig::new(
        num_layers,
        num_experts,
        top_k,
        cap,
    ));
    let mut out = [SlotDecision::Hit(0); 8];

    for _ in 0..10 {
        for chunk in 0..8 {
            let base = (chunk * 8) as u32;
            let exps = [
                base,
                base + 1,
                base + 2,
                base + 3,
                base + 4,
                base + 5,
                base + 6,
                base + 7,
            ];
            cache.plan_single(0, &exps, &mut out).unwrap();
        }
    }
    assert!(cache.protected_len() >= 64);

    for chunk in 0..50 {
        let base = 64 + (chunk * 8) as u32;
        let exps = [
            base,
            base + 1,
            base + 2,
            base + 3,
            base + 4,
            base + 5,
            base + 6,
            base + 7,
        ];
        cache.plan_single(1, &exps, &mut out).unwrap();
    }

    cache.reset_stats();
    for chunk in 0..8 {
        let base = (chunk * 8) as u32;
        let exps = [
            base,
            base + 1,
            base + 2,
            base + 3,
            base + 4,
            base + 5,
            base + 6,
            base + 7,
        ];
        let sum = cache.plan_single(0, &exps, &mut out).unwrap();
        assert_eq!(sum.hits, 8, "hot chunk {chunk} was evicted by one-off scan!");
        assert_eq!(sum.misses, 0);
    }
}

#[test]
fn epoch_pinning_and_duplicate_handling() {
    let mut cache = ExpertCache::new(ExpertCacheConfig::new(2, 64, 8, 8));
    let mut out = [SlotDecision::Hit(0); 8];

    let exps1 = [0, 1, 2, 3, 4, 5, 6, 7];
    let s1 = cache.plan_single(0, &exps1, &mut out).unwrap();
    assert_eq!(s1.misses, 8);
    let mut seen_slots = [false; 8];
    for d in out {
        assert!(d.needs_fill());
        assert!(!seen_slots[d.slot()], "duplicate slot in same epoch!");
        seen_slots[d.slot()] = true;
    }

    let exps2 = [0, 2, 4, 6, 10, 11, 12, 13];
    let s2 = cache.plan_single(0, &exps2, &mut out).unwrap();
    assert_eq!(s2.hits, 4);
    assert_eq!(s2.misses, 4);
    let mut seen2 = [false; 8];
    for (i, d) in out.iter().enumerate() {
        if i < 4 {
            assert!(d.is_hit());
        } else {
            assert!(d.needs_fill());
        }
        assert!(!seen2[d.slot()], "evicted a sibling hit in same epoch!");
        seen2[d.slot()] = true;
    }

    let exps_dup = [20, 20, 21, 22, 23, 24, 25, 26];
    let s_dup = cache.plan_single(1, &exps_dup, &mut out).unwrap();
    assert_eq!(s_dup.misses, 7);
    assert!(matches!(out[0], SlotDecision::Miss(_)));
    assert_eq!(out[1], SlotDecision::DuplicateMiss(out[0].slot()));
}

#[test]
fn grouped_plan_csr_correctness_and_hit_miss_consistency() {
    let mut cache = ExpertCache::new(ExpertCacheConfig::new(4, 256, 8, 128));
    let mut plan = GroupedPlan::with_capacity(256, 32 * 8);

    let mut assignments = Vec::new();
    for tok in 0..16u32 {
        for k in 0..4u32 {
            let eid = (tok * 3 + k * 7) % 32;
            let w = 0.25 + 0.01 * k as f32;
            assignments.push(ExpertAssignment {
                token: tok,
                expert: eid,
                weight: w,
            });
        }
    }

    cache.plan_grouped(0, &assignments, &mut plan).unwrap();
    assert!(plan.hit_groups.is_empty());
    assert_eq!(plan.miss_groups.len(), plan.groups.len());
    assert_eq!(plan.tokens.len(), assignments.len());
    assert_eq!(plan.weights.len(), assignments.len());

    let mut reconstructed: Vec<(u32, u32, u32)> = Vec::new();
    let mut slot_set = std::collections::HashSet::new();
    let mut eid_set = std::collections::HashSet::new();
    for grp in &plan.groups {
        assert!(eid_set.insert(grp.expert), "duplicate expert in GroupedPlan");
        assert!(slot_set.insert(grp.slot), "duplicate slot in GroupedPlan");
        assert_eq!(grp.status, GroupStatus::Miss);
        let toks = plan.group_tokens(grp);
        let ws = plan.group_weights(grp);
        assert_eq!(toks.len(), ws.len());
        assert_eq!(toks.len(), grp.tok_count as usize);
        for (&t, &w) in toks.iter().zip(ws.iter()) {
            reconstructed.push((t, grp.expert, w.to_bits()));
        }
    }
    let mut expected: Vec<(u32, u32, u32)> = assignments
        .iter()
        .map(|a| (a.token, a.expert, a.weight.to_bits()))
        .collect();
    reconstructed.sort_unstable();
    expected.sort_unstable();
    assert_eq!(reconstructed, expected);

    let prev_slots: HashMap<u32, usize> =
        plan.groups.iter().map(|g| (g.expert, g.slot)).collect();
    cache.plan_grouped(0, &assignments, &mut plan).unwrap();
    assert_eq!(plan.hit_groups.len(), plan.groups.len());
    assert!(plan.miss_groups.is_empty());
    for grp in &plan.groups {
        assert_eq!(grp.status, GroupStatus::Hit);
        assert_eq!(grp.slot, prev_slots[&grp.expert]);
    }
}

#[test]
fn large_expert_count_over_4096_and_hashed_index() {
    let mut cache = ExpertCache::new(ExpertCacheConfig::new(64, 8192, 8, 64));
    let mut out = [SlotDecision::Hit(0); 8];

    let high_eids = [4096, 5000, 6000, 7000, 8188, 8189, 8190, 8191];
    let s1 = cache.plan_single(63, &high_eids, &mut out).unwrap();
    assert_eq!(s1.misses, 8);
    let slots1: Vec<usize> = out.iter().map(|d| d.slot()).collect();

    let s2 = cache.plan_single(63, &high_eids, &mut out).unwrap();
    assert_eq!(s2.hits, 8);
    let slots2: Vec<usize> = out.iter().map(|d| d.slot()).collect();
    assert_eq!(slots1, slots2);

    for layer in 0..20 {
        for blk in 0..8 {
            let base = 4096 + (blk * 8) as u32;
            let exps = [
                base,
                base + 1,
                base + 2,
                base + 3,
                base + 4,
                base + 5,
                base + 6,
                base + 7,
            ];
            cache.plan_single(layer, &exps, &mut out).unwrap();
        }
    }
    let mut gplan = GroupedPlan::with_capacity(8192, 16);
    let assigns = [
        ExpertAssignment { token: 0, expert: 8191, weight: 0.6 },
        ExpertAssignment { token: 1, expert: 8191, weight: 0.4 },
        ExpertAssignment { token: 0, expert: 5555, weight: 0.5 },
    ];
    cache.plan_grouped(63, &assigns, &mut gplan).unwrap();
    assert_eq!(gplan.groups.len(), 2);
    assert_eq!(gplan.tokens.len(), 3);
}

#[test]
fn prefetch_lifecycle_never_evicts_protected_and_tracks_stats() {
    let mut cache = ExpertCache::new(ExpertCacheConfig {
        num_layers: 4,
        num_experts: 128,
        top_k: 4,
        capacity: 20,
        probation_capacity: Some(6),
    });
    let mut out = [SlotDecision::Hit(0); 4];

    for _ in 0..3 {
        for g in 0..4 {
            let base = (g * 4) as u32;
            let exps = [base, base + 1, base + 2, base + 3];
            cache.plan_single(0, &exps, &mut out).unwrap();
        }
    }
    assert_eq!(cache.protected_len(), 14);

    let pslot = cache.prefetch_reserve(1, 50).expect("should reserve probation slot");
    assert_eq!(cache.slot_state(pslot), SlotState::Prefetching);
    assert_eq!(cache.inflight_prefetches(), 1);
    assert_eq!(cache.prefetch_reserve(1, 50), None);

    let sum = cache.plan_single(1, &[50, 51, 52, 53], &mut out).unwrap();
    assert_eq!(sum.prefetch_pending, 1);
    assert_eq!(out[0], SlotDecision::PrefetchPending(pslot));
    assert_eq!(cache.stats().prefetch_hits, 1);

    cache.prefetch_complete(pslot);
    assert_eq!(cache.slot_state(pslot), SlotState::Ready);
    assert_eq!(cache.inflight_prefetches(), 0);

    let cslot = cache.prefetch_reserve(2, 99).expect("reserve cancelable slot");
    cache.prefetch_cancel(cslot);
    assert_eq!(cache.slot_state(cslot), SlotState::Empty);
    assert_eq!(cache.inflight_prefetches(), 0);
    assert_eq!(cache.stats().prefetch_wasted, 1);

    let mut reserved = Vec::new();
    for e in 60..80u32 {
        if let Some(s) = cache.prefetch_reserve(3, e) {
            reserved.push(s);
        }
    }
    assert!(!reserved.is_empty());
    assert_eq!(
        cache.protected_len(),
        14,
        "prefetch_reserve must NEVER evict Protected hot entries"
    );
    for s in reserved {
        cache.prefetch_cancel(s);
    }
    assert_eq!(cache.inflight_prefetches(), 0);
}

#[test]
fn meminfo_and_slab_sizing_helpers() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let sample = "\
MemTotal:       11953766 kB
MemFree:         1024000 kB
MemAvailable:    7130316 kB
Buffers:          100000 kB
Cached:          2000000 kB
";
    let (total, avail) = parse_proc_meminfo(sample).unwrap();
    assert_eq!(total, 11_953_766 * 1024);
    assert_eq!(avail, 7_130_316 * 1024);

    let slot_bytes = 983_040;
    let b_12g = auto_budget_bytes_for_mem(total, avail, slot_bytes);
    assert_eq!(b_12g, DEVICE_CAP_12GB_BYTES as usize);

    let b_125g = auto_budget_bytes_for_mem(125 * GIB, 90 * GIB, slot_bytes);
    assert_eq!(b_125g, AUTO_CACHE_MAX_BYTES);

    let plan = plan_slabs_for_budget(b_12g, slot_bytes, 112 * 1024 * 1024);
    assert!(plan.slots_per_slab >= 100);
    assert_eq!(plan.slab_bytes, plan.slots_per_slab * slot_bytes);
    assert!(plan.max_slabs >= 35);
    assert!(plan.total_planned_bytes() <= b_12g);
    assert_eq!(plan.fallback_slots, 64);

    assert_eq!(
        cache_budget_bytes_with(slot_bytes, Some(4096), Some(2048), Some((total, avail))),
        4096 * 1024 * 1024
    );
    assert_eq!(
        cache_budget_bytes_with(slot_bytes, None, Some(2048), Some((total, avail))),
        2048 * 1024 * 1024
    );
    assert_eq!(
        cache_budget_bytes_with(slot_bytes, None, None, None),
        FALLBACK_CACHE_BYTES
    );
}

#[test]
fn pinned_ceiling_profiles_8g_12g_16g_24g_desktop() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let slot_bytes = 983_040usize;
    let vk_slab = 112 * 1024 * 1024;
    let hex_slab = 256 * 1024 * 1024;
    let trunk = 1400 * MIB;
    let kv = 152 * MIB;

    assert_eq!(device_pinned_cap_bytes(7680 * MIB), DEVICE_CAP_8GB_BYTES);
    assert_eq!(pinned_ceiling_bytes(7680 * MIB, 5632 * MIB, 0), DEVICE_CAP_8GB_BYTES);
    let p_8g_ok = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: vk_slab,
        trunk_pinned_bytes: trunk,
        kv_pinned_bytes: kv,
        t2_min_bytes: 0,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: None,
        moe_cache_env_mb: None,
        legacy_cache_env_mb: None,
        sys_mem: Some((7680 * MIB, 4608 * MIB)),
        clamp_explicit_to_ceiling: true,
    })
    .expect("8 GB phone with 4.5 GiB avail should fit");
    assert_eq!(p_8g_ok.ceiling_bytes, 2048 * MIB);
    assert_eq!(p_8g_ok.slab_budget_bytes as u64, 2048 * MIB - trunk - kv);
    assert!(p_8g_ok.total_planned_pinned_bytes() <= p_8g_ok.ceiling_bytes);

    let s24_total = 11_953_766 * 1024;
    assert_eq!(device_pinned_cap_bytes(s24_total), DEVICE_CAP_12GB_BYTES);
    let p_12g = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: vk_slab,
        trunk_pinned_bytes: trunk,
        kv_pinned_bytes: kv,
        t2_min_bytes: 0,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: None,
        moe_cache_env_mb: None,
        legacy_cache_env_mb: None,
        sys_mem: Some((s24_total, 7_130_316 * 1024)),
        clamp_explicit_to_ceiling: true,
    })
    .expect("12 GB phone at 6.8 GiB avail should fit");
    assert_eq!(p_12g.ceiling_bytes, DEVICE_CAP_12GB_BYTES);
    assert!(p_12g.total_planned_pinned_bytes() <= DEVICE_CAP_12GB_BYTES);
    assert!(p_12g.slab_budget_bytes < 3 * GIB as usize);

    for &low_mb in &[1434u64, 1843u64] {
        let err = plan_pinned_budget_with(PinnedBudgetInput {
            slot_bytes,
            max_slab_bytes: hex_slab,
            trunk_pinned_bytes: trunk,
            kv_pinned_bytes: kv,
            t2_min_bytes: 0,
            min_slots: MIN_EXPERT_CACHE_SLOTS,
            pinned_ceiling_env_mb: None,
            moe_cache_env_mb: None,
            legacy_cache_env_mb: None,
            sys_mem: Some((s24_total, low_mb * MIB)),
            clamp_explicit_to_ceiling: true,
        })
        .unwrap_err();
        assert!(matches!(
            err,
            PinnedBudgetError::MandatoryExceedsCeiling { ceiling: 0, .. }
        ));
    }

    let p16_total = 15_564 * MIB;
    assert_eq!(device_pinned_cap_bytes(p16_total), DEVICE_CAP_16GB_BYTES);
    assert_eq!(
        pinned_ceiling_bytes(p16_total, 10_240 * MIB, 0),
        DEVICE_CAP_16GB_BYTES
    );
    assert_eq!(
        pinned_ceiling_bytes(p16_total, 6 * GIB, 0),
        3584 * MIB
    );

    let p24_total = 23_040 * MIB;
    let cap_24g = device_pinned_cap_bytes(p24_total);
    assert!(cap_24g > 10 * GIB && cap_24g < 11 * GIB);
    assert_eq!(pinned_ceiling_bytes(p24_total, 16 * GIB, 0), cap_24g);

    let p_desk = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: vk_slab,
        trunk_pinned_bytes: trunk,
        kv_pinned_bytes: kv,
        t2_min_bytes: 0,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: None,
        moe_cache_env_mb: None,
        legacy_cache_env_mb: None,
        sys_mem: Some((125 * GIB, 90 * GIB)),
        clamp_explicit_to_ceiling: false,
    })
    .expect("125 GB desktop should fit");
    assert_eq!(p_desk.ceiling_bytes, AUTO_CACHE_MAX_BYTES as u64);
    assert_eq!(p_desk.slab_budget_bytes as u64, AUTO_CACHE_MAX_BYTES as u64 - trunk - kv);
    assert!(p_desk.total_planned_pinned_bytes() <= p_desk.ceiling_bytes);
}

#[test]
fn pinned_budget_errors_t2_min_and_env_overrides() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let slot_bytes = 983_040usize;
    let hex_slab = 256 * 1024 * 1024;
    let s24_total = 11_953_766 * 1024;
    let trunk = 1400 * MIB;
    let kv = 152 * MIB;

    let err = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: hex_slab,
        trunk_pinned_bytes: 2 * GIB,
        kv_pinned_bytes: 512 * MIB,
        t2_min_bytes: 0,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: Some(2048),
        moe_cache_env_mb: None,
        legacy_cache_env_mb: None,
        sys_mem: Some((s24_total, 7 * GIB)),
        clamp_explicit_to_ceiling: true,
    })
    .unwrap_err();
    assert!(matches!(err, PinnedBudgetError::MandatoryExceedsCeiling { .. }));
    assert!(err.to_string().contains("refusing to allocate"));

    let err2 = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: hex_slab,
        trunk_pinned_bytes: trunk,
        kv_pinned_bytes: kv,
        t2_min_bytes: 0,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: Some(1552 + 32),
        moe_cache_env_mb: None,
        legacy_cache_env_mb: None,
        sys_mem: Some((s24_total, 7 * GIB)),
        clamp_explicit_to_ceiling: true,
    })
    .unwrap_err();
    assert!(matches!(err2, PinnedBudgetError::InsufficientSlabHeadroom { .. }));

    let p_tight = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: hex_slab,
        trunk_pinned_bytes: trunk,
        kv_pinned_bytes: kv,
        t2_min_bytes: 0,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: Some(1552 + 128),
        moe_cache_env_mb: None,
        legacy_cache_env_mb: None,
        sys_mem: Some((s24_total, 7 * GIB)),
        clamp_explicit_to_ceiling: true,
    })
    .expect("128 MiB remaining should fit >= 64 slots");
    assert_eq!(p_tight.slab_budget_bytes, (128 * MIB) as usize);
    assert!(p_tight.slab_plan.total_planned_bytes() <= (128 * MIB) as usize);
    assert!(p_tight.slab_plan.fallback_bytes <= (128 * MIB) as usize);
    assert!(p_tight.total_planned_pinned_bytes() <= p_tight.ceiling_bytes);

    let p_no_t2 = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: hex_slab,
        trunk_pinned_bytes: trunk,
        kv_pinned_bytes: kv,
        t2_min_bytes: 0,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: None,
        moe_cache_env_mb: None,
        legacy_cache_env_mb: None,
        sys_mem: Some((s24_total, 6 * GIB)),
        clamp_explicit_to_ceiling: true,
    })
    .unwrap();
    let p_with_t2 = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: hex_slab,
        trunk_pinned_bytes: trunk,
        kv_pinned_bytes: kv,
        t2_min_bytes: 512 * MIB,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: None,
        moe_cache_env_mb: None,
        legacy_cache_env_mb: None,
        sys_mem: Some((s24_total, 6 * GIB)),
        clamp_explicit_to_ceiling: true,
    })
    .unwrap();
    assert_eq!(p_no_t2.ceiling_bytes - p_with_t2.ceiling_bytes, 512 * MIB);
    assert_eq!(
        p_no_t2.slab_budget_bytes - p_with_t2.slab_budget_bytes,
        (512 * MIB) as usize
    );

    let p_clamped = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: hex_slab,
        trunk_pinned_bytes: trunk,
        kv_pinned_bytes: kv,
        t2_min_bytes: 0,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: None,
        moe_cache_env_mb: Some(8192),
        legacy_cache_env_mb: None,
        sys_mem: Some((s24_total, 7 * GIB)),
        clamp_explicit_to_ceiling: true,
    })
    .unwrap();
    assert_eq!(p_clamped.ceiling_bytes, DEVICE_CAP_12GB_BYTES);
    assert_eq!(p_clamped.slab_budget_bytes as u64, DEVICE_CAP_12GB_BYTES - trunk - kv);
    assert_eq!(p_clamped.clamped_from_explicit_bytes, Some(8192 * MIB));
    assert!(p_clamped.total_planned_pinned_bytes() <= DEVICE_CAP_12GB_BYTES);

    let p_small_exp = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: hex_slab,
        trunk_pinned_bytes: trunk,
        kv_pinned_bytes: kv,
        t2_min_bytes: 0,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: None,
        moe_cache_env_mb: None,
        legacy_cache_env_mb: Some(1024),
        sys_mem: Some((s24_total, 7 * GIB)),
        clamp_explicit_to_ceiling: true,
    })
    .unwrap();
    assert_eq!(p_small_exp.slab_budget_bytes, (1024 * MIB) as usize);
    assert_eq!(p_small_exp.clamped_from_explicit_bytes, None);

    let p_desk_exp = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: hex_slab,
        trunk_pinned_bytes: trunk,
        kv_pinned_bytes: kv,
        t2_min_bytes: 0,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: None,
        moe_cache_env_mb: Some(14336),
        legacy_cache_env_mb: None,
        sys_mem: Some((125 * GIB, 90 * GIB)),
        clamp_explicit_to_ceiling: false,
    })
    .unwrap();
    assert_eq!(p_desk_exp.slab_budget_bytes, (14336 * MIB) as usize);
    assert_eq!(p_desk_exp.clamped_from_explicit_bytes, None);

    let p_desk_ceil = plan_pinned_budget_with(PinnedBudgetInput {
        slot_bytes,
        max_slab_bytes: hex_slab,
        trunk_pinned_bytes: trunk,
        kv_pinned_bytes: kv,
        t2_min_bytes: 0,
        min_slots: MIN_EXPERT_CACHE_SLOTS,
        pinned_ceiling_env_mb: Some(3072),
        moe_cache_env_mb: Some(4096),
        legacy_cache_env_mb: None,
        sys_mem: Some((125 * GIB, 90 * GIB)),
        clamp_explicit_to_ceiling: false,
    })
    .unwrap();
    assert_eq!(p_desk_ceil.ceiling_bytes, 3072 * MIB);
    assert_eq!(p_desk_ceil.slab_budget_bytes as u64, 3072 * MIB - trunk - kv);
    assert_eq!(p_desk_ceil.clamped_from_explicit_bytes, Some(4096 * MIB));
}

#[test]
fn effective_mem_at_load_and_between_turn_headroom_recheck() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let s24_total = 11_953_766 * 1024;
    let model_trunk = 1400 * MIB;

    assert_eq!(
        effective_mem_at_load(
            Some((s24_total, 6800 * MIB)),
            Some((s24_total, 6800 * MIB - model_trunk)),
            model_trunk,
        ),
        Some((s24_total, 6800 * MIB))
    );
    assert_eq!(
        effective_mem_at_load(
            Some((s24_total, 6800 * MIB)),
            Some((s24_total, 6800 * MIB - model_trunk - GIB)),
            model_trunk,
        ),
        Some((s24_total, 6800 * MIB - GIB))
    );
    assert_eq!(
        effective_mem_at_load(
            Some((125 * GIB, 90 * GIB)),
            Some((125 * GIB, 90 * GIB)),
            model_trunk,
        ),
        Some((125 * GIB, 90 * GIB))
    );

    let ok = recheck_pinned_headroom_with(
        4 * GIB,
        TURN_HEADROOM_MIN_BYTES,
        None,
        Some((s24_total, 2560 * MIB)),
    );
    assert!(ok.is_safe());
    assert_eq!(ok.deficit_bytes(), 0);

    let low_avail = recheck_pinned_headroom_with(
        4 * GIB,
        TURN_HEADROOM_MIN_BYTES,
        None,
        Some((s24_total, 1436 * MIB)),
    );
    assert!(!low_avail.is_safe());
    assert_eq!(low_avail.deficit_bytes(), (1536 - 1436) * MIB);

    let over_cap = recheck_pinned_headroom_with(
        5 * GIB,
        TURN_HEADROOM_MIN_BYTES,
        None,
        Some((s24_total, 3 * GIB)),
    );
    assert!(!over_cap.is_safe());
    assert_eq!(over_cap.deficit_bytes(), 5 * GIB - DEVICE_CAP_12GB_BYTES);

    let unavail = recheck_pinned_headroom_with(4 * GIB, TURN_HEADROOM_MIN_BYTES, None, None);
    assert_eq!(unavail, HeadroomStatus::Unavailable);
    assert!(unavail.is_safe());
}

#[test]
fn grouped_plan_handles_prefetch_pending_and_capacity_error_atomically() {
    let mut cache = ExpertCache::new(ExpertCacheConfig {
        num_layers: 2,
        num_experts: 32,
        top_k: 4,
        capacity: 4,
        probation_capacity: Some(4),
    });
    let pslot = cache.prefetch_reserve(0, 5).unwrap();
    let mut gplan = GroupedPlan::with_capacity(32, 16);

    let too_many = [
        ExpertAssignment { token: 0, expert: 1, weight: 0.2 },
        ExpertAssignment { token: 0, expert: 2, weight: 0.2 },
        ExpertAssignment { token: 0, expert: 3, weight: 0.2 },
        ExpertAssignment { token: 0, expert: 4, weight: 0.2 },
        ExpertAssignment { token: 0, expert: 5, weight: 0.2 },
    ];
    assert!(matches!(
        cache.plan_grouped(0, &too_many, &mut gplan),
        Err(CacheError::InsufficientCapacity { .. })
    ));
    assert_eq!(cache.slot_state(pslot), SlotState::Prefetching);

    let fits = [
        ExpertAssignment { token: 0, expert: 5, weight: 0.5 },
        ExpertAssignment { token: 1, expert: 5, weight: 0.5 },
        ExpertAssignment { token: 0, expert: 1, weight: 0.25 },
        ExpertAssignment { token: 0, expert: 2, weight: 0.25 },
        ExpertAssignment { token: 1, expert: 3, weight: 0.5 },
    ];
    cache.plan_grouped(0, &fits, &mut gplan).unwrap();
    assert_eq!(gplan.pending_groups.len(), 1);
    assert_eq!(gplan.miss_groups.len(), 3);
    let pg = &gplan.groups[gplan.pending_groups[0]];
    assert_eq!(pg.expert, 5);
    assert_eq!(pg.slot, pslot);
    assert_eq!(pg.status, GroupStatus::PrefetchPending);
    assert_eq!(gplan.group_tokens(pg), &[0, 1]);
    cache.prefetch_complete(pslot);
    assert_eq!(cache.slot_state(pslot), SlotState::Ready);
}

#[test]
fn prediction_protection_prevents_eviction_and_releases_on_consume_and_retire() {
    let mut cache = ExpertCache::new(ExpertCacheConfig {
        num_layers: 4,
        num_experts: 64,
        top_k: 4,
        capacity: 16,
        probation_capacity: Some(8),
    });
    assert!(cache.max_pred_protected() >= 2 && cache.max_pred_protected() <= 4);

    let mut dec = [SlotDecision::Hit(0); 4];
    for chunk in 0..4 {
        let base = (chunk * 4) as u32;
        cache
            .plan_single(0, &[base, base + 1, base + 2, base + 3], &mut dec)
            .unwrap();
    }
    assert_eq!(cache.free_len(), 0);

    assert!(cache.protect_predicted(0, 0));
    let (slot_00, _) = cache.peek(0, 0).unwrap();
    assert!(cache.is_pred_protected(slot_00));
    let pf_slot = cache.prefetch_reserve(1, 50).expect("reserve prefetch");
    cache.prefetch_complete(pf_slot);
    assert!(cache.is_pred_protected(pf_slot));
    assert!(cache.peek(0, 0).is_some(), "prefetch_reserve must not evict protected (0, 0)");
    assert_eq!(cache.pred_protected_count(), 2);

    for step in 0..5u32 {
        let base = 20 + step * 4;
        cache
            .plan_single(2, &[base, base + 1, base + 2, base + 3], &mut dec)
            .unwrap();
        assert!(
            cache.peek(1, 50).is_some(),
            "protected prefetched expert (1, 50) evicted at step {step}"
        );
        assert!(
            cache.peek(0, 0).is_some(),
            "protected resident expert (0, 0) evicted at step {step}"
        );
    }

    let pf2 = cache.prefetch_reserve(3, 60).expect("reserve second prefetch");
    cache.prefetch_complete(pf2);
    assert!(cache.peek(1, 50).is_some());
    assert!(cache.peek(0, 0).is_some());

    cache.plan_single(1, &[50, 51, 52, 53], &mut dec).unwrap();
    assert!(matches!(dec[0], SlotDecision::Hit(s) if s == pf_slot));
    assert!(!cache.is_pred_protected(pf_slot));
    assert_eq!(cache.stats().prefetch_hits, 1);

    let retired = cache.retire_predicted_for_layer(0);
    assert_eq!(retired, 1);
    assert!(!cache.is_pred_protected(slot_00));
    assert!(cache.is_pred_protected(pf2));

    let pf3 = cache.prefetch_reserve(3, 61).unwrap();
    assert!(cache.is_pred_protected(pf3));
    cache.prefetch_cancel_queued(pf3);
    assert!(!cache.is_pred_protected(pf3));
    assert_eq!(cache.stats().prefetch_cancelled, 1);
    assert_eq!(cache.stats().prefetch_wasted, 0);
}

#[test]
fn random_trace_with_protection_and_prefetches_never_deadlocks_or_exhausts_slots() {
    let num_layers = 8usize;
    let num_experts = 64usize;
    let top_k = 4usize;
    let cap = 20usize;
    let mut cache = ExpertCache::new(ExpertCacheConfig::new(num_layers, num_experts, top_k, cap));

    let mut rng = 0x51a7_cafe_1234_9999u64;
    let mut next = || {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };

    let mut active_pf: Vec<(usize, usize)> = Vec::new();
    let mut dec = [SlotDecision::Hit(0); 4];
    for step in 0..400usize {
        let layer = step % num_layers;
        let mut picked = [0u32; 4];
        for k in 0..top_k {
            loop {
                let cand = if (next() % 100) < 60 {
                    (next() as usize % 12) as u32
                } else {
                    (next() as usize % num_experts) as u32
                };
                if !picked[..k].contains(&cand) {
                    picked[k] = cand;
                    break;
                }
            }
        }

        let mut i = 0;
        while i < active_pf.len() {
            let (slot, tgt_l) = active_pf[i];
            if tgt_l <= layer {
                if (next() & 1) == 0 {
                    cache.prefetch_cancel_queued(slot);
                } else {
                    cache.prefetch_complete(slot);
                }
                active_pf.swap_remove(i);
            } else {
                i += 1;
            }
        }

        cache.plan_single(layer, &picked, &mut dec).unwrap_or_else(|e| {
            panic!("plan_single failed at step {step}: {e}");
        });
        cache.retire_predicted_for_layer(layer);

        let next_l = (layer + 1) % num_layers;
        for _ in 0..top_k {
            let eid = (next() as usize % num_experts) as u32;
            if cache.peek(next_l, eid).is_some() {
                let _ = cache.protect_predicted(next_l, eid);
            } else if let Some(slot) = cache.prefetch_reserve(next_l, eid) {
                active_pf.push((slot, next_l));
            }
        }
        assert!(cache.pred_protected_count() <= cache.max_pred_protected());
    }
    for (slot, _) in active_pf {
        cache.prefetch_cancel_queued(slot);
    }
    cache.retire_all_predicted();
    assert_eq!(cache.pred_protected_count(), 0);
    assert_eq!(cache.inflight_prefetches(), 0);
}

#[test]
fn twopool_class_isolation_under_eviction_pressure() {
    let num_layers = 4usize;
    let num_experts = 64usize;
    let top_k = 4usize;
    let mut classes = vec![0u8; num_layers * num_experts];
    for l in 0..num_layers {
        for e in 0..num_experts {
            classes[l * num_experts + e] = (e & 1) as u8;
        }
    }
    let mut tp = TwoPoolExpertCache::new(num_layers, num_experts, top_k, [16, 12], classes, 64);

    let mut dec = [SlotDecision::Hit(0); 4];
    for _ in 0..3 {
        tp.plan_single(0, &[1, 3, 5, 7], &mut dec).unwrap();
        for d in dec {
            assert!(d.slot() >= 16 && d.slot() < 28, "class-1 must map to slots 16..28");
        }
        tp.plan_single(0, &[9, 11, 13, 15], &mut dec).unwrap();
        for d in dec {
            assert!(d.slot() >= 16 && d.slot() < 28);
        }
    }

    for l in 0..num_layers {
        for chunk in 0..8u32 {
            let base = chunk * 8;
            let evens = [base, base + 2, base + 4, base + 6];
            tp.plan_single(l, &evens, &mut dec).unwrap();
            for d in dec {
                assert!(d.slot() < 16, "class-0 must stay strictly in slots 0..16");
            }
        }
    }

    tp.reset_stats();
    let s1 = tp.plan_single(0, &[1, 3, 5, 7], &mut dec).unwrap();
    let s2 = tp.plan_single(0, &[9, 11, 13, 15], &mut dec).unwrap();
    assert_eq!(s1.hits, 4);
    assert_eq!(s2.hits, 4);
    assert_eq!(tp.class_stats()[1].hits, 8);
    assert_eq!(tp.class_stats()[1].misses, 0);
    assert_eq!(tp.class_stats()[0].hits + tp.class_stats()[0].misses, 0);

    let pf0 = tp.prefetch_reserve(1, 0).expect("prefetch class 0");
    assert!(pf0 < 16);
    let pf1 = tp.prefetch_reserve(1, 1).expect("prefetch class 1");
    assert!((16..28).contains(&pf1));
    tp.prefetch_complete(pf0);
    tp.prefetch_complete(pf1);

    let mut gplan = GroupedPlan::with_capacity(num_experts, 32);
    let assigns = vec![
        ExpertAssignment { token: 0, expert: 0, weight: 0.5 },
        ExpertAssignment { token: 0, expert: 1, weight: 0.5 },
        ExpertAssignment { token: 1, expert: 0, weight: 0.4 },
        ExpertAssignment { token: 1, expert: 3, weight: 0.6 },
    ];
    tp.plan_grouped(0, &assigns, &mut gplan).unwrap();
    assert_eq!(gplan.groups.len(), 3);
    for g in &gplan.groups {
        if (g.expert & 1) == 0 {
            assert!(g.slot < 16);
        } else {
            assert!(g.slot >= 16 && g.slot < 28);
        }
    }
}

#[test]
fn twopool_floors_budget_ceiling_and_override_clamping() {
    let s0 = 884_736usize;
    let s1 = 1_380_352usize;
    let info = TwoPoolClassInfo {
        slot_strides: [s0, s1],
        total_experts: [8192, 2048],
        max_layer_experts: [236, 128],
    };
    let budget = 2 * 1024 * 1024 * 1024usize;
    let max_slab = 256 * 1024 * 1024usize;

    for pct_opt in [None, Some(0.0), Some(10.0), Some(35.0), Some(50.0), Some(100.0)] {
        let plan = plan_two_pool_budget(info, budget, max_slab, 8, 4, pct_opt).unwrap();
        assert!(
            plan.total_planned_bytes() <= budget,
            "pct={pct_opt:?} exceeded budget: {} > {budget}",
            plan.total_planned_bytes()
        );
        assert!(plan.target_slots[0] >= plan.floor_slots[0]);
        assert!(plan.target_slots[1] >= plan.floor_slots[1]);
        assert!(plan.floor_slots[0] >= 48);
        assert!(plan.floor_slots[1] >= 48);
        assert!(plan.target_slots[0] <= info.total_experts[0]);
        assert!(plan.target_slots[1] <= info.total_experts[1]);
        if pct_opt == Some(0.0) {
            assert_eq!(plan.target_slots[1], plan.floor_slots[1]);
        }
        if pct_opt == Some(100.0) {
            assert!(
                plan.total_budget_bytes - plan.pool_bytes[1] < plan.floor_slots[0] * s0 + s1,
                "100% large should leave < 1 large slot above small floor"
            );
        }
    }

    assert!(plan_two_pool_budget(info, 4 * 1024 * 1024, max_slab, 8, 4, None).is_err());

    let tight = 8 * s0 + 8 * s1 + 4 * s0;
    let plan_tight = plan_two_pool_budget(info, tight, max_slab, 8, 4, Some(50.0)).unwrap();
    assert!(plan_tight.total_planned_bytes() <= tight);
    assert!(plan_tight.target_slots[0] >= 8);
    assert!(plan_tight.target_slots[1] >= 8);
}

#[test]
fn twopool_shrink_and_regrow_preserves_surviving_residents_in_both_classes() {
    let num_layers = 2usize;
    let num_experts = 32usize;
    let mut classes = vec![0u8; num_layers * num_experts];
    for l in 0..num_layers {
        for e in 0..num_experts {
            classes[l * num_experts + e] = u8::from(e >= 16);
        }
    }
    let mut tp = TwoPoolExpertCache::new(num_layers, num_experts, 4, [16, 12], classes, 32);
    let mut dec = [SlotDecision::Hit(0); 4];

    tp.plan_single(0, &[0, 1, 2, 3], &mut dec).unwrap();
    tp.plan_single(0, &[4, 5, 6, 7], &mut dec).unwrap();
    tp.plan_single(0, &[8, 9, 10, 11], &mut dec).unwrap();
    tp.plan_single(0, &[16, 17, 18, 19], &mut dec).unwrap();
    tp.plan_single(0, &[20, 21, 22, 23], &mut dec).unwrap();
    tp.plan_single(0, &[24, 25, 16, 17], &mut dec).unwrap();

    let mut kept_small = Vec::new();
    for e in 0..12u32 {
        if let Some((gs, SlotState::Ready)) = tp.peek(0, e)
            && gs < 8
        {
            kept_small.push((e, gs));
        }
    }
    let mut kept_large = Vec::new();
    for e in 16..26u32 {
        if let Some((gs, SlotState::Ready)) = tp.peek(0, e)
            && (gs - 16) < 6
        {
            kept_large.push((e, gs - 16));
        }
    }
    assert!(!kept_small.is_empty());
    assert!(!kept_large.is_empty());

    let dropped = tp.resize_capacities([8, 6]);
    assert!(dropped[0] > 0 && dropped[1] > 0);
    assert_eq!(tp.class_capacities(), [8, 6]);
    assert_eq!(tp.capacity(), 14);

    for &(e, local) in &kept_small {
        assert_eq!(tp.peek(0, e), Some((local, SlotState::Ready)));
    }
    for &(e, local) in &kept_large {
        assert_eq!(tp.peek(0, e), Some((8 + local, SlotState::Ready)));
    }

    let dropped2 = tp.resize_capacities([14, 10]);
    assert_eq!(dropped2, [0, 0]);
    assert_eq!(tp.class_capacities(), [14, 10]);
    for &(e, local) in &kept_small {
        assert_eq!(tp.peek(0, e), Some((local, SlotState::Ready)));
    }
    for &(e, local) in &kept_large {
        assert_eq!(tp.peek(0, e), Some((14 + local, SlotState::Ready)));
    }
}

#[test]
fn uniform_single_pool_policy_matches_legacy_expert_cache_bit_for_bit() {
    let num_layers = 4usize;
    let num_experts = 64usize;
    let top_k = 8usize;
    let cap = 48usize;

    let mut legacy = ExpertCache::new(ExpertCacheConfig::new(num_layers, num_experts, top_k, cap));
    let mut wrapped = ExpertCachePolicy::Single(ExpertCache::new(ExpertCacheConfig::new(
        num_layers, num_experts, top_k, cap,
    )));

    let mut rng = Rng::new(0x00C0_FFEE_2026_1221);
    let mut d_old = [SlotDecision::Hit(0); 8];
    let mut d_new = [SlotDecision::Hit(0); 8];
    for step in 0..200usize {
        let layer = step % num_layers;
        let mut exps = [0u32; 8];
        for k in 0..top_k {
            loop {
                let cand = (rng.next_u64() as usize % num_experts) as u32;
                if !exps[..k].contains(&cand) {
                    exps[k] = cand;
                    break;
                }
            }
        }
        let s_old = legacy.plan_single(layer, &exps, &mut d_old).unwrap();
        let s_new = wrapped.plan_single(layer, &exps, &mut d_new).unwrap();
        assert_eq!(s_old, s_new, "summary diverged at step {step}");
        assert_eq!(d_old, d_new, "slot assignments diverged at step {step}");
        assert_eq!(
            legacy.last_evictions(),
            wrapped.last_evictions(),
            "evictions diverged at step {step}"
        );
    }
    assert_eq!(legacy.stats(), wrapped.stats());
}

#[test]
#[ignore]
fn twopool_real_trace_sim() {
    use crate::weights::{ExpertDType, WeightSource};
    use std::path::Path;

    let calib_env = std::env::var("AEGON_TWOPOOL_SIM_CALIB")
        .expect("set AEGON_TWOPOOL_SIM_CALIB to a calibration capture dir");
    let model_env = std::env::var("AEGON_TWOPOOL_SIM_MODEL")
        .expect("set AEGON_TWOPOOL_SIM_MODEL to a mixed-expert .aegon file");
    let calib_dir = Path::new(&calib_env);
    let model_path = Path::new(&model_env);
    assert!(calib_dir.exists(), "missing calib dir: {}", calib_dir.display());
    assert!(model_path.exists(), "missing mixed model: {}", model_path.display());

    let meta = std::fs::read_to_string(calib_dir.join("meta.txt")).unwrap();
    let mut layers = 0usize;
    let mut topk = 0usize;
    let mut num_experts = 0usize;
    let mut total_tokens = 0usize;
    let mut doc_lens: Vec<usize> = Vec::new();
    for line in meta.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match k.trim() {
                "layers" => layers = v.trim().parse().unwrap(),
                "topk" => topk = v.trim().parse().unwrap(),
                "experts" => num_experts = v.trim().parse().unwrap(),
                "tokens" => total_tokens = v.trim().parse().unwrap(),
                "doc_lens" => {
                    doc_lens = v
                        .trim()
                        .split(',')
                        .filter(|s| !s.is_empty())
                        .map(|s| s.parse::<usize>().unwrap())
                        .collect();
                }
                _ => {}
            }
        }
    }
    assert_eq!(doc_lens.iter().sum::<usize>(), total_tokens);

    let ws = WeightSource::open(model_path).unwrap();
    let cfg = ws.load_qwen4_moe_config().unwrap();
    let hs = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let align_stride = |rec: usize| (rec + 128).next_multiple_of(4096);
    let s_q2 = align_stride(ExpertDType::Q2G64.record_bytes(hs, inter));
    let s_q3 = align_stride(ExpertDType::Q3G32.record_bytes(hs, inter));

    let mut classes = vec![0u8; layers * num_experts];
    let mut total_c = [0usize; 2];
    let mut max_layer_c = [0usize; 2];
    let mut min_layer_c = [usize::MAX; 2];
    for l in 0..layers {
        let dts = ws.layer_expert_dtypes(l).unwrap();
        let mut lc = [0usize; 2];
        for (e, &dt) in dts.iter().enumerate() {
            let c = match dt {
                ExpertDType::Q2G64 => 0usize,
                ExpertDType::Q3G32 => 1usize,
                other => panic!("unexpected dtype {other:?} at layer {l} eid {e}"),
            };
            classes[l * num_experts + e] = c as u8;
            lc[c] += 1;
            total_c[c] += 1;
        }
        for c in 0..2 {
            max_layer_c[c] = max_layer_c[c].max(lc[c]);
            min_layer_c[c] = min_layer_c[c].min(lc[c]);
        }
    }
    let info = TwoPoolClassInfo {
        slot_strides: [s_q2, s_q3],
        total_experts: total_c,
        max_layer_experts: max_layer_c,
    };
    println!(
        "Model: layers={layers} experts={num_experts} topk={topk} tokens={total_tokens} docs={}",
        doc_lens.len()
    );
    println!(
        "Classes: Q2_G64={} (per-layer {}..={}, stride={} B / {:.3} MiB), Q3_G32={} (per-layer {}..={}, stride={} B / {:.3} MiB)",
        total_c[0], min_layer_c[0], max_layer_c[0], s_q2, s_q2 as f64 / 1_048_576.0,
        total_c[1], min_layer_c[1], max_layer_c[1], s_q3, s_q3 as f64 / 1_048_576.0,
    );

    let mut eids_by_layer: Vec<Vec<u8>> = Vec::with_capacity(layers);
    let mut accesses_by_class = [0u64; 2];
    for l in 0..layers {
        let bytes = std::fs::read(calib_dir.join(format!("layer{l:02}.eid.u8"))).unwrap();
        assert_eq!(bytes.len(), total_tokens * topk);
        for &e in &bytes {
            accesses_by_class[classes[l * num_experts + e as usize] as usize] += 1;
        }
        eids_by_layer.push(bytes);
    }
    let tot_acc = (accesses_by_class[0] + accesses_by_class[1]) as f64;
    println!(
        "Routing mass: Q2_G64={:.2}% ({}) Q3_G32={:.2}% ({}) | per-expert Q3/Q2 hotness ratio={:.2}x",
        100.0 * accesses_by_class[0] as f64 / tot_acc,
        accesses_by_class[0],
        100.0 * accesses_by_class[1] as f64 / tot_acc,
        accesses_by_class[1],
        (accesses_by_class[1] as f64 / total_c[1] as f64)
            / (accesses_by_class[0] as f64 / total_c[0] as f64),
    );
    let byte_prop = 100.0 * (total_c[1] as f64 * s_q3 as f64)
        / (total_c[0] as f64 * s_q2 as f64 + total_c[1] as f64 * s_q3 as f64);
    println!(
        "Byte-proportional Q3 share={byte_prop:.2}%, default_two_pool_large_pct={:.2}%",
        default_two_pool_large_pct(info)
    );

    let replay = |mode_label: &str, budget_bytes: usize, pct_opt: Option<f64>, single_pool: bool| {
        let mut per_doc_hits = 0u64;
        let mut per_doc_misses = 0u64;
        let mut per_doc_c_hits = [0u64; 2];
        let mut per_doc_c_miss = [0u64; 2];
        let mut per_doc_flash_bytes = 0u64;
        let mut cont_hits = 0u64;
        let mut cont_misses = 0u64;
        let mut cont_flash_bytes = 0u64;
        let mut dec = [SlotDecision::Hit(0); 8];
        let mut ebuf = [0u32; 8];

        let (slots_desc, mut cache_per_doc, mut cache_cont) = if single_pool {
            let cap = (budget_bytes / s_q3).min(layers * num_experts);
            (
                format!("{cap:4} (1xQ3)"),
                ExpertCachePolicy::Single(ExpertCache::new(ExpertCacheConfig::new(
                    layers, num_experts, topk, cap,
                ))),
                ExpertCachePolicy::Single(ExpertCache::new(ExpertCacheConfig::new(
                    layers, num_experts, topk, cap,
                ))),
            )
        } else {
            let plan = plan_two_pool_budget(
                info,
                budget_bytes,
                256 * 1024 * 1024,
                topk,
                4,
                pct_opt,
            )
            .unwrap();
            let caps = plan.target_slots;
            (
                format!("{:4} ({:4}+{:4})", caps[0] + caps[1], caps[0], caps[1]),
                ExpertCachePolicy::TwoPool(TwoPoolExpertCache::new(
                    layers, num_experts, topk, caps, classes.clone(), 64,
                )),
                ExpertCachePolicy::TwoPool(TwoPoolExpertCache::new(
                    layers, num_experts, topk, caps, classes.clone(), 64,
                )),
            )
        };

        let mut tok_off = 0usize;
        for &dlen in &doc_lens {
            match &mut cache_per_doc {
                ExpertCachePolicy::Single(c) => c.clear(),
                ExpertCachePolicy::TwoPool(tp) => tp.clear(),
                ExpertCachePolicy::MultiPool(mp) => mp.clear(),
            }
            cache_per_doc.reset_stats();
            for t in tok_off..tok_off + dlen {
                let row_off = t * topk;
                for l in 0..layers {
                    let row = &eids_by_layer[l][row_off..row_off + topk];
                    for k in 0..topk {
                        ebuf[k] = row[k] as u32;
                    }
                    cache_per_doc.plan_single(l, &ebuf, &mut dec).unwrap();
                    for k in 0..topk {
                        if dec[k].needs_fill() {
                            let c = classes[l * num_experts + ebuf[k] as usize] as usize;
                            per_doc_flash_bytes += if c == 0 { s_q2 } else { s_q3 } as u64;
                        }
                    }
                    cache_cont.plan_single(l, &ebuf, &mut dec).unwrap();
                    for k in 0..topk {
                        if dec[k].needs_fill() {
                            let c = classes[l * num_experts + ebuf[k] as usize] as usize;
                            cont_flash_bytes += if c == 0 { s_q2 } else { s_q3 } as u64;
                        }
                    }
                }
            }
            let st = cache_per_doc.stats();
            per_doc_hits += st.hits;
            per_doc_misses += st.misses;
            if let Some(cs) = cache_per_doc.class_stats() {
                for c in 0..2 {
                    per_doc_c_hits[c] += cs[c].hits;
                    per_doc_c_miss[c] += cs[c].misses;
                }
            }
            tok_off += dlen;
        }
        let st_cont = cache_cont.stats();
        cont_hits += st_cont.hits;
        cont_misses += st_cont.misses;

        let hr_doc = 100.0 * per_doc_hits as f64 / (per_doc_hits + per_doc_misses) as f64;
        let hr_cont = 100.0 * cont_hits as f64 / (cont_hits + cont_misses) as f64;
        let mb_tok_doc = per_doc_flash_bytes as f64 / (1_048_576.0 * total_tokens as f64);
        let mb_tok_cont = cont_flash_bytes as f64 / (1_048_576.0 * total_tokens as f64);
        let hr_c0 = if per_doc_c_hits[0] + per_doc_c_miss[0] > 0 {
            100.0 * per_doc_c_hits[0] as f64 / (per_doc_c_hits[0] + per_doc_c_miss[0]) as f64
        } else {
            0.0
        };
        let hr_c1 = if per_doc_c_hits[1] + per_doc_c_miss[1] > 0 {
            100.0 * per_doc_c_hits[1] as f64 / (per_doc_c_hits[1] + per_doc_c_miss[1]) as f64
        } else {
            0.0
        };
        println!(
            "  {mode_label:<18} | {slots_desc:<17} | doc={hr_doc:6.2}% (Q2={hr_c0:5.2}% Q3={hr_c1:5.2}%) {mb_tok_doc:5.2} MiB/tok | cont={hr_cont:6.2}% {mb_tok_cont:5.2} MiB/tok"
        );
    };

    for &gib in &[1.5f64, 2.0, 2.25] {
        let budget = (gib * 1024.0 * 1024.0 * 1024.0) as usize;
        println!("\n=== Budget {gib:.2} GiB ({:.1} MiB) ===", budget as f64 / 1_048_576.0);
        replay("single-1.32MiB", budget, None, true);
        replay("two-pool default", budget, None, false);
        for &pct in &[15.0, 20.0, 25.0, 28.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0] {
            replay(&format!("two-pool Q3={pct:4.1}%"), budget, Some(pct), false);
        }
    }
}

#[test]
fn multi_pool_bucketing_from_12_strides_to_8() {
    let num_layers = 4usize;
    let num_experts = 12usize;
    let distinct: Vec<usize> = (1..=12).map(|i| i * 4096).collect();
    let mut strides = Vec::with_capacity(num_layers * num_experts);
    for _l in 0..num_layers {
        for e in 0..num_experts {
            strides.push(distinct[e]);
        }
    }
    let (info, key_classes) = bucket_expert_strides(&strides, num_layers, num_experts, 8);
    assert_eq!(info.slot_strides.len(), 8);
    assert_eq!(info.total_experts.iter().sum::<usize>(), num_layers * num_experts);
    assert_eq!(key_classes.len(), num_layers * num_experts);
    for w in info.slot_strides.windows(2) {
        assert!(w[0] < w[1]);
    }
    for (idx, &orig) in strides.iter().enumerate() {
        let cls = key_classes[idx] as usize;
        assert!(cls < 8);
        assert!(orig <= info.slot_strides[cls]);
    }

    let (info_exact, kc_exact) = bucket_expert_strides(
        &[4096, 8192, 16384, 4096, 8192, 16384],
        2,
        3,
        8,
    );
    assert_eq!(info_exact.slot_strides, vec![4096, 8192, 16384]);
    assert_eq!(info_exact.total_experts, vec![2, 2, 2]);
    assert_eq!(info_exact.max_layer_experts, vec![1, 1, 1]);
    assert_eq!(kc_exact, vec![0, 1, 2, 0, 1, 2]);
}

#[test]
fn multi_pool_budget_100pct_fit_and_constrained() {
    let info = MultiPoolClassInfo {
        slot_strides: vec![4096, 8192, 16384, 32768],
        total_experts: vec![10, 10, 10, 10],
        max_layer_experts: vec![5, 5, 5, 5],
    };
    let full_bytes: usize = info
        .slot_strides
        .iter()
        .zip(info.total_experts.iter())
        .map(|(&s, &n)| s * n)
        .sum();
    let plan_full = plan_multi_pool_budget(&info, full_bytes, 4, 65536);
    assert_eq!(plan_full.target_slots, info.total_experts);
    assert_eq!(plan_full.total_planned_bytes(), full_bytes);
    assert_eq!(plan_full.slots_per_slab, vec![16, 8, 4, 2]);

    let constrained_budget = full_bytes / 2;
    let plan_c = plan_multi_pool_budget(&info, constrained_budget, 2, 65536);
    assert!(plan_c.total_planned_bytes() <= constrained_budget);
    for c in 0..4 {
        assert!(plan_c.target_slots[c] >= plan_c.floor_slots[c]);
        assert!(plan_c.target_slots[c] <= info.total_experts[c]);
        assert!(plan_c.floor_slots[c] >= 1);
    }
}

#[test]
fn multi_pool_cache_single_grouped_prefetch_and_isolation() {
    let num_layers = 4usize;
    let num_experts = 24usize;
    let top_k = 8usize;
    let num_classes = 8usize;
    let key_classes: Vec<u8> = (0..num_layers * num_experts)
        .map(|i| ((i % num_experts) % num_classes) as u8)
        .collect();
    let caps = vec![4usize; num_classes];
    let mut policy = ExpertCachePolicy::MultiPool(MultiPoolExpertCache::new(
        num_layers,
        num_experts,
        top_k,
        caps.clone(),
        key_classes.clone(),
        64,
    ));
    assert!(policy.is_multi_pool());
    assert!(!policy.is_two_pool());
    assert_eq!(policy.capacity(), 32);
    assert_eq!(policy.multi_class_capacities(), Some(caps.clone()));
    assert_eq!(policy.class_capacities(), None);

    let mut out = [SlotDecision::Hit(0); 8];
    let eids = [0, 1, 2, 3, 4, 5, 6, 7];
    let s1 = policy.plan_single(0, &eids, &mut out).unwrap();
    assert_eq!(s1.misses, 8);
    for (i, &d) in out.iter().enumerate() {
        let cls = policy.slot_class(d.slot());
        assert_eq!(cls, i);
        assert_eq!(policy.class_of(0, eids[i]), i);
    }
    let s2 = policy.plan_single(0, &eids, &mut out).unwrap();
    assert_eq!(s2.hits, 8);

    let pslot = policy.prefetch_reserve_with_eviction(1, 10).unwrap().0;
    assert_eq!(policy.slot_class(pslot), 10 % num_classes);
    assert_eq!(policy.inflight_prefetches(), 1);
    policy.prefetch_complete(pslot);
    assert_eq!(policy.inflight_prefetches(), 0);
    assert_eq!(policy.peek(1, 10), Some((pslot, SlotState::Ready)));

    let cslot = policy.prefetch_reserve_with_eviction(2, 11).unwrap().0;
    assert_eq!(policy.inflight_prefetches(), 1);
    policy.prefetch_cancel(cslot);
    assert_eq!(policy.inflight_prefetches(), 0);
    assert_eq!(policy.peek(2, 11), None);

    let mut gplan = GroupedPlan::with_capacity(num_experts, 64);
    let assigns = vec![
        ExpertAssignment { token: 0, expert: 0, weight: 0.5 },
        ExpertAssignment { token: 1, expert: 0, weight: 0.3 },
        ExpertAssignment { token: 0, expert: 3, weight: 0.2 },
        ExpertAssignment { token: 1, expert: 15, weight: 0.4 },
    ];
    policy.plan_grouped(0, &assigns, &mut gplan).unwrap();
    assert_eq!(gplan.groups.len(), 3);
    assert_eq!(gplan.hit_groups.len(), 2);
    assert_eq!(gplan.miss_groups.len(), 1);
    for grp in &gplan.groups {
        assert_eq!(policy.slot_class(grp.slot), policy.class_of(0, grp.expert));
    }

    for round in 0..10u32 {
        let eid = (round * num_classes as u32) % num_experts as u32;
        let l = (round as usize) % num_layers;
        let _ = policy.plan_single(l, &[eid], &mut out[..1]).unwrap();
    }
    for ev in policy.last_evictions() {
        assert_eq!(policy.slot_class(ev.slot), 0);
        assert_eq!(policy.class_of(ev.key.layer as usize, ev.key.expert), 0);
    }

    let cstats = policy.multi_class_stats().unwrap();
    assert_eq!(cstats.len(), num_classes);
    let mut sum_hits = 0u64;
    let mut sum_misses = 0u64;
    for cs in &cstats {
        sum_hits += cs.hits;
        sum_misses += cs.misses;
    }
    assert_eq!(sum_hits, policy.stats().hits);
    assert_eq!(sum_misses, policy.stats().misses);

    let new_caps = vec![2, 3, 4, 2, 3, 4, 2, 3];
    let deltas = policy.resize_multi_pool_capacities(&new_caps);
    assert_eq!(deltas.len(), num_classes);
    assert_eq!(policy.multi_class_capacities(), Some(new_caps));
    assert_eq!(policy.capacity(), 23);
    policy.clear();
    assert_eq!(policy.peek(0, 0), None);
}

#[test]
fn multi_pool_cache_3_classes() {
    let key_classes: Vec<u8> = (0..18).map(|i| (i % 3) as u8).collect();
    let mut mp = MultiPoolExpertCache::new(3, 6, 3, vec![2, 3, 4], key_classes, 16);
    assert_eq!(mp.num_classes(), 3);
    assert_eq!(mp.capacity(), 9);
    let mut out = [SlotDecision::Hit(0); 3];
    let s = mp.plan_single(0, &[0, 1, 2], &mut out).unwrap();
    assert_eq!(s.misses, 3);
    assert_eq!(mp.slot_class(out[0].slot()), 0);
    assert_eq!(mp.slot_class(out[1].slot()), 1);
    assert_eq!(mp.slot_class(out[2].slot()), 2);
}

#[test]
#[should_panic(expected = "out-of-range class index")]
fn multi_pool_cache_rejects_out_of_range_key_class() {
    let key_classes = vec![0, 1, 2, 0];
    let _ = MultiPoolExpertCache::new(2, 2, 2, vec![2, 2], key_classes, 8);
}

#[test]
fn prewarm_empty_slots_and_install_single_two_multi() {
    let mut single = ExpertCache::new(ExpertCacheConfig::new(2, 16, 2, 4));
    assert_eq!(single.empty_slots(), vec![(0, 0), (0, 1), (0, 2), (0, 3)]);
    assert!(single.install_prewarmed_slot(2, ExpertKey::new(0, 5)));
    assert!(!single.install_prewarmed_slot(2, ExpertKey::new(0, 6)));
    assert!(!single.install_prewarmed_slot(1, ExpertKey::new(0, 5)));
    assert!(!single.install_prewarmed_slot(4, ExpertKey::new(0, 7)));
    assert!(!single.install_prewarmed_slot(1, ExpertKey::new(2, 0)));
    assert_eq!(single.empty_slots(), vec![(0, 0), (0, 1), (0, 3)]);
    let mut out = [SlotDecision::Hit(0); 2];
    let sum = single.plan_single(0, &[5], &mut out[..1]).unwrap();
    assert_eq!(sum.hits, 1);
    assert_eq!(out[0], SlotDecision::Hit(2));

    let mut ev_single = ExpertCache::new(ExpertCacheConfig {
        num_layers: 2,
        num_experts: 16,
        top_k: 2,
        capacity: 3,
        probation_capacity: Some(3),
    });
    let mut ev_out = [SlotDecision::Hit(0); 2];
    ev_single.plan_single(0, &[1, 2], &mut ev_out).unwrap();
    assert!(ev_single.install_prewarmed_slot(2, ExpertKey::new(0, 9)));
    let miss_sum = ev_single.plan_single(0, &[10], &mut ev_out[..1]).unwrap();
    assert_eq!(miss_sum.misses, 1);
    assert_eq!(ev_out[0], SlotDecision::Miss(2));

    let tp_classes: Vec<u8> = (0..16).map(|i| (i % 2) as u8).collect();
    let mut tp = ExpertCachePolicy::TwoPool(TwoPoolExpertCache::new(2, 8, 2, [2, 2], tp_classes, 8));
    assert_eq!(tp.empty_slots(), vec![(0, 0), (0, 1), (1, 2), (1, 3)]);
    assert!(!tp.install_prewarmed_slot(2, ExpertKey::new(0, 0)));
    assert!(!tp.install_prewarmed_slot(0, ExpertKey::new(0, 1)));
    assert!(tp.install_prewarmed_slot(1, ExpertKey::new(0, 0)));
    assert!(tp.install_prewarmed_slot(3, ExpertKey::new(0, 1)));
    assert!(!tp.install_prewarmed_slot(1, ExpertKey::new(0, 2)));
    assert!(!tp.install_prewarmed_slot(0, ExpertKey::new(0, 0)));
    assert_eq!(tp.empty_slots(), vec![(0, 0), (1, 2)]);
    let tp_sum = tp.plan_single(0, &[0, 1], &mut out).unwrap();
    assert_eq!(tp_sum.hits, 2);
    assert_eq!(out[0], SlotDecision::Hit(1));
    assert_eq!(out[1], SlotDecision::Hit(3));

    let mp_classes: Vec<u8> = (0..18).map(|i| (i % 3) as u8).collect();
    let mut mp = ExpertCachePolicy::MultiPool(MultiPoolExpertCache::new(
        3,
        6,
        3,
        vec![2, 1, 2],
        mp_classes,
        8,
    ));
    assert_eq!(mp.empty_slots(), vec![(0, 0), (0, 1), (1, 2), (2, 3), (2, 4)]);
    assert!(!mp.install_prewarmed_slot(2, ExpertKey::new(0, 0)));
    assert!(!mp.install_prewarmed_slot(0, ExpertKey::new(0, 2)));
    assert!(mp.install_prewarmed_slot(1, ExpertKey::new(0, 0)));
    assert!(mp.install_prewarmed_slot(2, ExpertKey::new(0, 1)));
    assert!(mp.install_prewarmed_slot(4, ExpertKey::new(0, 2)));
    assert_eq!(mp.empty_slots(), vec![(0, 0), (2, 3)]);
    let mut mp_out = [SlotDecision::Hit(0); 3];
    let mp_sum = mp.plan_single(0, &[0, 1, 2], &mut mp_out).unwrap();
    assert_eq!(mp_sum.hits, 3);
    assert_eq!(mp_out[0], SlotDecision::Hit(1));
    assert_eq!(mp_out[1], SlotDecision::Hit(2));
    assert_eq!(mp_out[2], SlotDecision::Hit(4));
}

#[test]
fn analyze_fitq_size_classes_and_t2_strides() {
    let uniform_l0 = [3000usize, 3500, 4000, 2000];
    let uniform_l1 = [1000usize, 3900, 4096, 2500];
    assert_eq!(
        analyze_fitq_size_classes(&[&uniform_l0, &uniform_l1], 4, 0),
        None
    );

    assert_eq!(analyze_fitq_size_classes(&[], 4, 0), None);
    assert_eq!(analyze_fitq_size_classes(&[&uniform_l0], 0, 0), None);
    assert_eq!(analyze_fitq_size_classes(&[&uniform_l0], 3, 0), None);
    let with_zero = [4096usize, 0, 8192, 12288];
    assert_eq!(analyze_fitq_size_classes(&[&with_zero], 4, 0), None);

    let tp_l0 = [3968usize, 4096];
    assert_eq!(analyze_fitq_size_classes(&[&tp_l0], 2, 0), None);
    let (tp_info, tp_kc) = analyze_fitq_size_classes(&[&tp_l0], 2, 128).unwrap();
    assert_eq!(tp_info.slot_strides, vec![4096, 8192]);
    assert_eq!(tp_kc, vec![0, 1]);
    let tp_t2 = compute_multi_pool_t2_strides(&tp_info, &tp_kc, &[&tp_l0], 2);
    assert_eq!(tp_t2, vec![4096, 4096]);

    let eight_l0: Vec<usize> = (1..=8).map(|i| i * 4096 - 100).collect();
    let (info8, kc8) = analyze_fitq_size_classes(&[&eight_l0], 8, 128).unwrap();
    assert_eq!(info8.slot_strides.len(), 8);
    assert_eq!(kc8, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    let t2_8 = compute_multi_pool_t2_strides(&info8, &kc8, &[&eight_l0], 8);
    let expected_t2_8: Vec<usize> = (1..=8).map(|i| i * 4096).collect();
    assert_eq!(t2_8, expected_t2_8);

    let twelve_l0: Vec<usize> = (1..=12).map(|i| i * 4096).collect();
    let twelve_l1: Vec<usize> = (1..=12).map(|i| i * 4096 - 500).collect();
    let (info12, kc12) = analyze_fitq_size_classes(&[&twelve_l0, &twelve_l1], 12, 0).unwrap();
    assert_eq!(info12.slot_strides.len(), MAX_MULTI_POOL_CLASSES);
    assert_eq!(kc12.len(), 24);
    let t2_12 = compute_multi_pool_t2_strides(&info12, &kc12, &[&twelve_l0, &twelve_l1], 12);
    assert_eq!(t2_12.len(), MAX_MULTI_POOL_CLASSES);
    for c in 0..MAX_MULTI_POOL_CLASSES {
        assert!(t2_12[c] <= info12.slot_strides[c]);
        assert_eq!(t2_12[c] % 4096, 0);
    }

    assert_eq!(analyze_fitq_size_classes(&[&[3968usize, 3969]], 2, 0), None);
    let (info_tail, kc_tail) = analyze_fitq_size_classes(&[&[3968usize, 3969]], 2, 128).unwrap();
    assert_eq!(info_tail.slot_strides, vec![4096, 8192]);
    assert_eq!(kc_tail, vec![0, 1]);

    let dense: [usize; 0] = [];
    assert_eq!(analyze_fitq_size_classes(&[&dense, &dense], 4, 0), None);
    let l1 = [3000usize, 7000, 11000, 15000];
    let l2 = [15000usize, 11000, 7000, 3000];
    let (info_f1, kc_f1) = analyze_fitq_size_classes(&[&dense, &l1, &l2], 4, 0).unwrap();
    assert_eq!(info_f1.slot_strides, vec![4096, 8192, 12288, 16384]);
    assert_eq!(info_f1.total_experts, vec![2, 2, 2, 2]);
    assert_eq!(info_f1.max_layer_experts, vec![1, 1, 1, 1]);
    assert_eq!(kc_f1.len(), 12);
    assert_eq!(&kc_f1[0..4], &[0, 0, 0, 0]);
    assert_eq!(&kc_f1[4..8], &[0, 1, 2, 3]);
    assert_eq!(&kc_f1[8..12], &[3, 2, 1, 0]);
    let t2_f1 = compute_multi_pool_t2_strides(&info_f1, &kc_f1, &[&dense, &l1, &l2], 4);
    assert_eq!(t2_f1, vec![4096, 8192, 12288, 16384]);
}
