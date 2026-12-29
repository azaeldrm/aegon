use super::*;
use crate::moe_cache::{ExpertCache, ExpertCacheConfig, SlotDecision};

fn make_pattern(layer: usize, expert: u32, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    let seed = ((layer as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ ((expert as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    for (i, b) in v.iter_mut().enumerate() {
        let x = seed.wrapping_add((i as u64).wrapping_mul(131));
        *b = ((x ^ (x >> 13) ^ (x >> 29)) & 0xFF) as u8;
    }
    v
}

fn fake_mem(total: u64, avail: Arc<AtomicU64>) -> Arc<dyn Fn() -> Option<(u64, u64)> + Send + Sync> {
    Arc::new(move || Some((total, avail.load(Ordering::Acquire))))
}

#[test]
fn env_mode_parsing_and_auto_gating() {
    assert_eq!(parse_ram_tier_mode(None), RamTierMode::Auto);
    assert_eq!(parse_ram_tier_mode(Some("")), RamTierMode::Auto);
    assert_eq!(parse_ram_tier_mode(Some("auto")), RamTierMode::Auto);
    assert_eq!(parse_ram_tier_mode(Some("AUTO")), RamTierMode::Auto);
    assert_eq!(parse_ram_tier_mode(Some("0")), RamTierMode::Disabled);
    assert_eq!(parse_ram_tier_mode(Some("off")), RamTierMode::Disabled);
    assert_eq!(parse_ram_tier_mode(Some("false")), RamTierMode::Disabled);
    assert_eq!(parse_ram_tier_mode(Some("512")), RamTierMode::FixedMb(512));
    assert_eq!(parse_ram_tier_mode(Some("2048")), RamTierMode::FixedMb(2048));

    assert!(MoeRamTier::from_mode(4, 32, 4096, 64, false, RamTierMode::Auto).is_none());
    assert!(MoeRamTier::from_mode(4, 32, 4096, 64, true, RamTierMode::Auto).is_some());
    assert!(MoeRamTier::from_mode(4, 32, 4096, 64, true, RamTierMode::Disabled).is_none());
    assert!(MoeRamTier::from_mode(4, 32, 4096, 0, true, RamTierMode::Auto).is_none());
    let t = MoeRamTier::from_mode(4, 256, 8192, 500, true, RamTierMode::FixedMb(1)).unwrap();
    assert_eq!(t.max_bytes(), 1024 * 1024);
}

#[test]
fn t1_t2_demote_promote_round_trip_byte_identical_and_no_duplicates() {
    let slot_stride = 8192usize;
    let payload_len = 7500usize;
    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new(4, 32, slot_stride, 64 * 1024);
    cfg.chunk_bytes = 32 * 1024;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));

    assert_eq!(t2.bytes_resident(), 0);
    assert_eq!(t2.chunks_resident(), 0);

    let k0 = ExpertKey::new(0, 3);
    let k1 = ExpertKey::new(2, 17);
    let p0 = make_pattern(0, 3, payload_len);
    let p1 = make_pattern(2, 17, payload_len);

    assert!(t2.demote(k0, &p0, 5));
    assert!(t2.contains(k0));
    assert_eq!(t2.chunks_resident(), 1);
    assert_eq!(t2.bytes_resident(), 32 * 1024);

    assert!(t2.demote(k1, &p1, 2));
    assert!(t2.contains(k1));
    assert_eq!(t2.stats().demotions, 2);

    let mut dst = vec![0xEEu8; slot_stride];
    assert_eq!(t2.take_into(k0, &mut dst), Some(payload_len));
    assert_eq!(&dst[..payload_len], p0.as_slice());
    assert!(!t2.contains(k0), "no-duplicates: promoted key must be removed from T2");
    assert!(t2.contains(k1));

    assert_eq!(t2.take_into(k0, &mut dst), None);
    assert_eq!(t2.stats().hits, 1);
    assert_eq!(t2.stats().misses, 1);

    let mut slot_buf = vec![0u8; slot_stride];
    slot_buf[..payload_len].copy_from_slice(&p0);
    assert!(t2.swap_or_demote(k0, 9, payload_len, k1, payload_len, &mut slot_buf));
    assert_eq!(&slot_buf[..payload_len], p1.as_slice());
    assert!(t2.contains(k0));
    assert!(!t2.contains(k1));

    let mut check = vec![0u8; slot_stride];
    assert_eq!(t2.take_into(k0, &mut check), Some(payload_len));
    assert_eq!(&check[..payload_len], p0.as_slice());
    assert!(!t2.contains(k0));
}

#[test]
fn lazy_chunk_growth_and_hard_cap_limits() {
    let slot_stride = 4096usize;
    let chunk_bytes = 16 * 1024usize;
    let max_bytes = 48 * 1024u64;
    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new(2, 64, slot_stride, max_bytes);
    cfg.chunk_bytes = chunk_bytes;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));

    assert_eq!(t2.chunks_resident(), 0);
    for e in 0..4u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 1));
    }
    assert_eq!(t2.chunks_resident(), 1);

    for e in 4..8u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 1));
    }
    assert_eq!(t2.chunks_resident(), 2);

    for e in 8..12u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 1));
    }
    assert_eq!(t2.chunks_resident(), 3);
    assert_eq!(t2.bytes_resident(), max_bytes);

    for e in 12..20u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 2));
    }
    let st = t2.stats();
    assert_eq!(st.chunks_resident, 3);
    assert_eq!(st.bytes_resident, max_bytes);
    assert_eq!(st.slots_occupied, 12);
    assert_eq!(st.evictions, 8);
}

static GLOBAL_TRIM_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn shrink_under_simulated_memavailable_pressure_and_trim_hook() {
    let _trim_guard = GLOBAL_TRIM_TEST_LOCK.lock().unwrap();
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let slot_stride = 4096usize;
    let chunk_bytes = 128 * 1024usize;
    let max_chunks = 6usize;
    let avail = Arc::new(AtomicU64::new(5 * GIB));

    let mut cfg = RamTierConfig::new(2, 256, slot_stride, (max_chunks * chunk_bytes) as u64);
    cfg.chunk_bytes = chunk_bytes;
    cfg.reserve_bytes = 2560 * MIB;
    cfg.turn_headroom_margin_bytes = 1536 * MIB;
    cfg.register_global = true;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(12 * GIB, Arc::clone(&avail)));

    for e in 0..192u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 1));
    }
    assert_eq!(t2.chunks_resident(), 6);

    avail.store(cfg.reserve_bytes - (2 * chunk_bytes) as u64, Ordering::Release);
    let freed = t2.check_pressure_now(3 * GIB);
    assert_eq!(freed, 2);
    assert_eq!(t2.chunks_resident(), 4);
    assert_eq!(t2.stats().chunks_freed_pressure, 2);

    assert!(t2.demote(ExpertKey::new(1, 0), &make_pattern(1, 0, slot_stride), 3));
    assert_eq!(t2.chunks_resident(), 4);

    assert_eq!(trim_all_ram_tiers(5), 0);
    assert_eq!(t2.chunks_resident(), 4);

    let freed_bytes = trim_all_ram_tiers(TRIM_LEVEL_BACKGROUND);
    assert!(freed_bytes >= (4 * chunk_bytes) as u64);
    assert_eq!(t2.chunks_resident(), 0);
    assert_eq!(t2.bytes_resident(), 0);
    assert_eq!(t2.stats().slots_occupied, 0);
    assert_eq!(t2.stats().chunks_freed_trim, 4);

    avail.store(6 * GIB, Ordering::Release);
    assert!(t2.demote(ExpertKey::new(1, 1), &make_pattern(1, 1, slot_stride), 4));
    assert_eq!(t2.chunks_resident(), 1);
    let mut out = vec![0u8; slot_stride];
    assert_eq!(t2.take_into(ExpertKey::new(1, 1), &mut out), Some(slot_stride));
    assert_eq!(out, make_pattern(1, 1, slot_stride));
}

#[test]
fn zipf_stress_test_t1_t2_no_duplicates_and_byte_exact_against_file() {
    struct Rng(u64);
    impl Rng {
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

    let num_layers = 4usize;
    let num_experts = 64usize;
    let top_k = 4usize;
    let t1_cap = 32usize;
    let slot_stride = 4096usize;
    let payload_len = 3777usize;

    let mut file_blobs: Vec<Vec<u8>> = Vec::with_capacity(num_layers * num_experts);
    for l in 0..num_layers {
        for e in 0..num_experts as u32 {
            file_blobs.push(make_pattern(l, e, payload_len));
        }
    }

    let mut t1_cache = ExpertCache::new(ExpertCacheConfig::new(
        num_layers,
        num_experts,
        top_k,
        t1_cap,
    ));
    let mut t1_mem = vec![vec![0u8; slot_stride]; t1_cap];

    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new(
        num_layers,
        num_experts,
        slot_stride,
        (96 * slot_stride) as u64,
    );
    cfg.chunk_bytes = 32 * slot_stride;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, Arc::clone(&avail)));

    let mut cdf = Vec::with_capacity(num_experts);
    let mut acc = 0.0;
    for r in 1..=num_experts {
        acc += 1.0 / (r as f64);
        cdf.push(acc);
    }
    for v in &mut cdf {
        *v /= acc;
    }

    let mut rng = Rng(0xAE60_7272_CAFE_1234);
    let mut out = [SlotDecision::Hit(0); 4];

    for step in 0..400usize {
        if step == 200 {
            avail.store(cfg.reserve_bytes - (2 * cfg.chunk_bytes) as u64, Ordering::Release);
            let _ = t2.check_pressure_now(0);
            avail.store(16 * 1024 * 1024 * 1024, Ordering::Release);
        } else if step == 300 {
            let _ = t2.trim_all();
        }

        for layer in 0..num_layers {
            let mut chosen = [0u32; 4];
            let mut k = 0;
            while k < top_k {
                let u = rng.next_f64();
                let eid = cdf.partition_point(|&c| c < u).min(num_experts - 1) as u32;
                if !chosen[..k].contains(&eid) {
                    chosen[k] = eid;
                    k += 1;
                }
            }

            t1_cache.plan_single(layer, &chosen, &mut out).unwrap();
            let evictions: Vec<_> = t1_cache.last_evictions().to_vec();

            let find_ev = |slot: usize| evictions.iter().copied().find(|ev| ev.slot == slot);

            let mut flash_misses = Vec::new();
            for (i, &dec) in out.iter().enumerate() {
                if let SlotDecision::Miss(slot) = dec {
                    let new_key = ExpertKey::new(layer, chosen[i]);
                    if t2.contains(new_key) {
                        if let Some(ev) = find_ev(slot) {
                            let hit = t2.swap_or_demote(
                                ev.key,
                                ev.freq,
                                payload_len,
                                new_key,
                                payload_len,
                                &mut t1_mem[slot],
                            );
                            assert!(hit);
                        } else {
                            assert_eq!(
                                t2.take_into(new_key, &mut t1_mem[slot]),
                                Some(payload_len)
                            );
                        }
                    } else {
                        flash_misses.push((slot, new_key, find_ev(slot)));
                    }
                }
            }
            for (slot, new_key, ev_opt) in flash_misses {
                if let Some(ev) = ev_opt {
                    t2.demote(ev.key, &t1_mem[slot][..payload_len], ev.freq);
                }
                let blob = &file_blobs[(new_key.layer as usize) * num_experts + (new_key.expert as usize)];
                t1_mem[slot][..payload_len].copy_from_slice(blob);
            }

            for (i, &dec) in out.iter().enumerate() {
                let slot = dec.slot();
                let expected = &file_blobs[layer * num_experts + chosen[i] as usize];
                assert_eq!(
                    &t1_mem[slot][..payload_len],
                    expected.as_slice(),
                    "byte mismatch at step={step} layer={layer} expert={}",
                    chosen[i]
                );
            }

            for s in 0..t1_cap {
                if let Some(k) = t1_cache.slot_key(s) {
                    assert!(
                        !t2.contains(k),
                        "duplicate expert {k:?} found in both T1 (slot {s}) and T2 at step {step}"
                    );
                }
            }
        }
    }

    let st = t2.stats();
    assert!(st.demotions > 100, "expected many demotions, got {}", st.demotions);
    assert!(st.hits > 100, "expected many T2 hits on Zipf trace, got {}", st.hits);
    assert!(st.chunks_freed_pressure > 0);
    assert!(st.chunks_freed_trim > 0);
}

#[test]
fn t2_prediction_protection_prevents_eviction_and_releases_cleanly() {
    let slot_stride = 4096usize;
    let payload = 2048usize;
    let mut cfg = RamTierConfig::new(4, 32, slot_stride, (8 * slot_stride) as u64);
    cfg.chunk_bytes = 8 * slot_stride;
    cfg.reserve_bytes = 0;
    cfg.register_global = false;
    let t2 = MoeRamTier::new(cfg);

    for e in 0..8u32 {
        let blob = vec![(e + 1) as u8; payload];
        assert!(t2.demote(ExpertKey::new(0, e), &blob, 1));
    }

    let k0 = ExpertKey::new(0, 0);
    let k1 = ExpertKey::new(0, 1);
    assert!(t2.protect_predicted(k0));
    assert!(t2.contains_and_protect(k1));
    assert!(t2.is_pred_protected(k0));
    assert!(t2.is_pred_protected(k1));
    assert_eq!(t2.pred_protected_count(), 2);

    for e in 0..12u32 {
        let blob = vec![(100 + e) as u8; payload];
        assert!(t2.demote(ExpertKey::new(2, e), &blob, 0));
        assert!(t2.contains(k0), "protected T2 key k0 evicted at e={e}");
        assert!(t2.contains(k1), "protected T2 key k1 evicted at e={e}");
    }

    let mut dst = vec![0u8; payload];
    assert_eq!(t2.take_into(k0, &mut dst), Some(payload));
    assert_eq!(dst, vec![1u8; payload]);
    assert_eq!(t2.pred_protected_count(), 1);
    assert!(!t2.is_pred_protected(k0));

    assert_eq!(t2.retire_predicted_for_layer(0), 1);
    assert_eq!(t2.pred_protected_count(), 0);
    assert!(!t2.is_pred_protected(k1));

    for e in 12..24u32 {
        let blob = vec![(150 + e) as u8; payload];
        assert!(t2.demote(ExpertKey::new(3, e), &blob, 5));
    }
    assert!(!t2.contains(k1));
}

#[test]
fn two_class_both_classes_filled_empty_chunk_migration_and_hard_cap() {
    let small_stride = 4096usize;
    let large_stride = 8192usize;
    let chunk_bytes = 32 * 1024usize;
    let max_bytes = (3 * chunk_bytes) as u64;
    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));

    assert!(
        MoeRamTier::from_mode_two_class(4, 32, [4096, 8192], [10, 10], false, RamTierMode::Auto)
            .is_none()
    );
    assert!(
        MoeRamTier::from_mode_two_class(4, 32, [4096, 8192], [10, 10], true, RamTierMode::Disabled)
            .is_none()
    );
    let collapsed =
        MoeRamTier::from_mode_two_class(4, 32, [4096, 8192], [0, 10], true, RamTierMode::Auto)
            .unwrap();
    assert!(!collapsed.is_two_class());
    assert_eq!(collapsed.slot_stride(), 8192);
    let tc =
        MoeRamTier::from_mode_two_class(4, 32, [4096, 8192], [100, 100], true, RamTierMode::FixedMb(1))
            .unwrap();
    assert!(tc.is_two_class());
    assert_eq!(tc.class_strides(), [4096, 8192]);
    assert!(tc.max_chunks() >= 2);

    let mut cfg = RamTierConfig::new_two_class(4, 64, small_stride, large_stride, max_bytes);
    cfg.chunk_bytes = chunk_bytes;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));
    assert!(t2.is_two_class());
    assert_eq!(t2.slots_per_chunk_for_class(0), 8);
    assert_eq!(t2.slots_per_chunk_for_class(1), 4);
    assert_eq!(t2.max_chunks(), 3);
    assert_eq!(t2.bytes_resident(), 0);

    for e in 0..16u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, 3900), 2));
    }
    for e in 0..4u32 {
        assert!(t2.demote(ExpertKey::new(1, e), &make_pattern(1, e, 7800), 3));
    }
    assert_eq!(t2.chunks_resident_by_class(), [2, 1]);
    assert_eq!(t2.bytes_resident(), max_bytes);
    assert_eq!(t2.stats().slots_occupied, 20);
    assert_eq!(t2.stats().chunks_allocated, 3);

    for e in 16..24u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, 3900), 4));
        assert!(t2.bytes_resident() <= max_bytes);
    }
    for e in 4..8u32 {
        assert!(t2.demote(ExpertKey::new(1, e), &make_pattern(1, e, 7800), 4));
        assert!(t2.bytes_resident() <= max_bytes);
    }
    assert_eq!(t2.chunks_resident_by_class(), [2, 1]);
    assert_eq!(t2.bytes_resident(), max_bytes);

    let mut dst = vec![0u8; large_stride];
    let mut taken = 0usize;
    for e in 0..24u32 {
        let k = ExpertKey::new(0, e);
        if let Some(len) = t2.take_into(k, &mut dst) {
            assert_eq!(len, 3900);
            assert_eq!(&dst[..len], make_pattern(0, e, 3900).as_slice());
            assert!(!t2.contains(k));
            taken += 1;
        }
    }
    assert_eq!(taken, 16);
    let allocs_before = t2.stats().chunks_allocated;
    for e in 10..14u32 {
        assert!(t2.demote(ExpertKey::new(2, e), &make_pattern(2, e, 7800), 2));
    }
    assert_eq!(t2.stats().chunks_allocated, allocs_before, "empty chunk must move without new mmap");
    assert_eq!(t2.chunks_resident_by_class(), [1, 2]);
    assert_eq!(t2.bytes_resident(), max_bytes);

    let _ = t2.trim_all();
    assert_eq!(t2.chunks_resident_by_class(), [0, 0]);
    for e in 0..24u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, 3900), 1));
    }
    assert_eq!(t2.chunks_resident_by_class(), [3, 0]);
    assert!(t2.demote(ExpertKey::new(3, 0), &make_pattern(3, 0, 7800), 5));
    assert_eq!(t2.chunks_resident_by_class(), [2, 1]);
    assert_eq!(t2.bytes_resident(), max_bytes);
    assert_eq!(t2.take_into(ExpertKey::new(3, 0), &mut dst), Some(7800));
    assert_eq!(&dst[..7800], make_pattern(3, 0, 7800).as_slice());
}

#[test]
fn two_class_demote_promote_and_cross_class_swap_no_duplicates() {
    let small_stride = 4096usize;
    let large_stride = 8192usize;
    let small_len = 3700usize;
    let large_len = 7500usize;
    let chunk_bytes = 16 * 1024usize;
    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new_two_class(4, 32, small_stride, large_stride, (2 * chunk_bytes) as u64);
    cfg.chunk_bytes = chunk_bytes;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));

    let s0 = ExpertKey::new(0, 1);
    let s1 = ExpertKey::new(0, 2);
    let l0 = ExpertKey::new(1, 1);
    let l1 = ExpertKey::new(1, 2);
    let ps0 = make_pattern(0, 1, small_len);
    let ps1 = make_pattern(0, 2, small_len);
    let pl0 = make_pattern(1, 1, large_len);
    let pl1 = make_pattern(1, 2, large_len);

    assert!(t2.demote(s0, &ps0, 2));
    assert!(t2.demote(l0, &pl0, 2));
    assert_eq!(t2.chunks_resident_by_class(), [1, 1]);

    let mut buf = vec![0u8; large_stride];
    buf[..small_len].copy_from_slice(&ps1);
    assert!(t2.swap_or_demote(s1, 4, small_len, s0, small_len, &mut buf));
    assert_eq!(&buf[..small_len], ps0.as_slice());
    assert!(t2.contains(s1));
    assert!(!t2.contains(s0));

    buf.fill(0);
    buf[..large_len].copy_from_slice(&pl1);
    assert!(t2.swap_or_demote(l1, 5, large_len, s1, small_len, &mut buf));
    assert_eq!(&buf[..small_len], ps1.as_slice());
    assert!(t2.contains(l1));
    assert!(!t2.contains(s1));

    let s2 = ExpertKey::new(0, 3);
    let l2 = ExpertKey::new(1, 3);
    let ps2 = make_pattern(0, 3, small_len);
    let pl2 = make_pattern(1, 3, large_len);
    assert!(t2.demote(s2, &ps2, 1));
    assert_eq!(t2.stats().slots_occupied, 3);
    buf.fill(0);
    buf[..large_len].copy_from_slice(&pl2);
    assert!(t2.swap_or_demote(l2, 6, large_len, s2, small_len, &mut buf));
    assert_eq!(&buf[..small_len], ps2.as_slice());
    assert!(t2.contains(l2));
    assert!(!t2.contains(s2));
    assert!(t2.bytes_resident() <= (2 * chunk_bytes) as u64);

    buf.fill(0);
    assert_eq!(t2.take_into(l2, &mut buf), Some(large_len));
    assert_eq!(&buf[..large_len], pl2.as_slice());
    assert!(!t2.contains(l2));
}

#[test]
fn two_class_pressure_release_and_trim_both_classes() {
    let _trim_guard = GLOBAL_TRIM_TEST_LOCK.lock().unwrap();
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let small_stride = 4096usize;
    let large_stride = 8192usize;
    let chunk_bytes = 64 * 1024usize;
    let max_chunks = 4usize;
    let avail = Arc::new(AtomicU64::new(5 * GIB));

    let mut cfg = RamTierConfig::new_two_class(
        4,
        128,
        small_stride,
        large_stride,
        (max_chunks * chunk_bytes) as u64,
    );
    cfg.chunk_bytes = chunk_bytes;
    cfg.reserve_bytes = 2560 * MIB;
    cfg.turn_headroom_margin_bytes = 1536 * MIB;
    cfg.register_global = true;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(12 * GIB, Arc::clone(&avail)));

    for e in 0..32u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, small_stride), 1));
    }
    for e in 0..16u32 {
        assert!(t2.demote(ExpertKey::new(1, e), &make_pattern(1, e, large_stride), 2));
    }
    assert_eq!(t2.chunks_resident_by_class(), [2, 2]);
    assert_eq!(t2.bytes_resident(), (4 * chunk_bytes) as u64);

    avail.store(cfg.reserve_bytes - (2 * chunk_bytes) as u64, Ordering::Release);
    assert_eq!(t2.check_pressure_now(3 * GIB), 2);
    assert_eq!(t2.chunks_resident(), 2);
    assert_eq!(t2.chunks_resident_by_class(), [0, 2]);
    assert_eq!(t2.stats().chunks_freed_pressure, 2);

    assert!(t2.demote(ExpertKey::new(2, 0), &make_pattern(2, 0, small_stride), 3));
    assert_eq!(t2.chunks_resident(), 2);
    assert_eq!(t2.chunks_resident_by_class(), [1, 1]);

    let freed = trim_all_ram_tiers(TRIM_LEVEL_BACKGROUND);
    assert!(freed >= (2 * chunk_bytes) as u64);
    assert_eq!(t2.chunks_resident(), 0);
    assert_eq!(t2.chunks_resident_by_class(), [0, 0]);
    assert_eq!(t2.bytes_resident(), 0);
    assert_eq!(t2.stats().slots_occupied, 0);
}

#[test]
fn two_class_zipf_stress_t1_t2_no_duplicates_and_byte_exact() {
    use crate::moe_cache::TwoPoolExpertCache;

    struct Rng(u64);
    impl Rng {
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

    let num_layers = 4usize;
    let num_experts = 48usize;
    let top_k = 4usize;
    let small_stride = 4096usize;
    let large_stride = 8192usize;
    let small_payload = 3800usize;
    let large_payload = 7600usize;

    let mut key_classes = vec![0u8; num_layers * num_experts];
    let mut file_blobs: Vec<Vec<u8>> = Vec::with_capacity(num_layers * num_experts);
    for l in 0..num_layers {
        for e in 0..num_experts {
            let cls = usize::from(e % 3 == 0);
            key_classes[l * num_experts + e] = cls as u8;
            let len = if cls == 0 { small_payload } else { large_payload };
            file_blobs.push(make_pattern(l, e as u32, len));
        }
    }

    let caps = [20usize, 12usize];
    let mut t1 = TwoPoolExpertCache::new(
        num_layers,
        num_experts,
        top_k,
        caps,
        key_classes.clone(),
        top_k,
    );
    let mut t1_mem = vec![vec![0u8; large_stride]; caps[0] + caps[1]];

    let chunk_bytes = 64 * 1024usize;
    let max_bytes = (4 * chunk_bytes) as u64;
    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new_two_class(
        num_layers,
        num_experts,
        small_stride,
        large_stride,
        max_bytes,
    );
    cfg.chunk_bytes = chunk_bytes;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, Arc::clone(&avail)));

    let mut cdf = Vec::with_capacity(num_experts);
    let mut acc = 0.0;
    for r in 1..=num_experts {
        acc += 1.0 / (r as f64);
        cdf.push(acc);
    }
    for v in &mut cdf {
        *v /= acc;
    }

    let mut rng = Rng(0x2C1A_5572_BEEF_9001);
    let mut out = [SlotDecision::Hit(0); 4];
    let mut chosen = [0u32; 4];

    for step in 0..350usize {
        if step == 175 {
            avail.store(cfg.reserve_bytes - (2 * chunk_bytes) as u64, Ordering::Release);
            let _ = t2.check_pressure_now(0);
            avail.store(16 * 1024 * 1024 * 1024, Ordering::Release);
        } else if step == 260 {
            let _ = t2.trim_all();
        }

        for layer in 0..num_layers {
            let mut k = 0;
            while k < top_k {
                let u = rng.next_f64();
                let eid = cdf.partition_point(|&c| c < u).min(num_experts - 1) as u32;
                if !chosen[..k].contains(&eid) {
                    chosen[k] = eid;
                    k += 1;
                }
            }
            t1.plan_single(layer, &chosen, &mut out).unwrap();
            let evictions: Vec<_> = t1.last_evictions().to_vec();
            let find_ev = |slot: usize| evictions.iter().copied().find(|ev| ev.slot == slot);

            let mut flash_misses = Vec::new();
            for (i, &dec) in out.iter().enumerate() {
                if let SlotDecision::Miss(slot) = dec {
                    let nk = ExpertKey::new(layer, chosen[i]);
                    let nlen = file_blobs[layer * num_experts + chosen[i] as usize].len();
                    if t2.contains(nk) {
                        if let Some(ev) = find_ev(slot) {
                            let olen =
                                file_blobs[ev.key.layer as usize * num_experts + ev.key.expert as usize].len();
                            assert!(t2.swap_or_demote(
                                ev.key,
                                ev.freq,
                                olen,
                                nk,
                                nlen,
                                &mut t1_mem[slot],
                            ));
                        } else {
                            assert_eq!(t2.take_into(nk, &mut t1_mem[slot]), Some(nlen));
                        }
                    } else {
                        flash_misses.push((slot, nk, nlen, find_ev(slot)));
                    }
                }
            }
            for (slot, nk, nlen, ev_opt) in flash_misses {
                if let Some(ev) = ev_opt {
                    let olen =
                        file_blobs[ev.key.layer as usize * num_experts + ev.key.expert as usize].len();
                    t2.demote(ev.key, &t1_mem[slot][..olen], ev.freq);
                }
                let blob = &file_blobs[nk.layer as usize * num_experts + nk.expert as usize];
                t1_mem[slot][..nlen].copy_from_slice(blob);
            }

            assert!(t2.bytes_resident() <= max_bytes);
            for (i, &dec) in out.iter().enumerate() {
                let slot = dec.slot();
                let expected = &file_blobs[layer * num_experts + chosen[i] as usize];
                assert_eq!(&t1_mem[slot][..expected.len()], expected.as_slice());
            }
            for s in 0..(caps[0] + caps[1]) {
                if let Some(k) = t1.slot_key(s) {
                    assert!(
                        !t2.contains(k),
                        "duplicate expert {k:?} in both T1 (slot {s}) and T2 at step {step}"
                    );
                }
            }
        }
    }

    let st = t2.stats();
    let by_cls = t2.chunks_resident_by_class();
    assert!(by_cls[0] > 0 && by_cls[1] > 0, "expected both classes active, got {by_cls:?}");
    assert!(st.hits > 100);
    assert!(st.chunks_freed_pressure > 0);
    assert!(st.chunks_freed_trim > 0);
}

#[test]
fn backend_reserve_chunk_and_budget_env_parsing() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    assert_eq!(parse_ram_tier_backend(None), RamTierBackend::Auto);
    assert_eq!(parse_ram_tier_backend(Some("")), RamTierBackend::Auto);
    assert_eq!(parse_ram_tier_backend(Some("auto")), RamTierBackend::Auto);
    assert_eq!(parse_ram_tier_backend(Some("pagecache")), RamTierBackend::PageCache);
    assert_eq!(parse_ram_tier_backend(Some("file")), RamTierBackend::PageCache);
    assert_eq!(parse_ram_tier_backend(Some("anon")), RamTierBackend::Anon);
    assert_eq!(parse_ram_tier_backend(Some("legacy")), RamTierBackend::Anon);

    assert_eq!(parse_ram_tier_chunk_bytes(None), DEFAULT_T2_CHUNK_BYTES);
    assert_eq!(parse_ram_tier_chunk_bytes(Some("128")), 128 * 1024 * 1024);
    assert_eq!(parse_ram_tier_chunk_bytes(Some("1")), MIN_T2_CHUNK_BYTES);
    assert_eq!(parse_ram_tier_chunk_bytes(Some("2048")), MAX_T2_CHUNK_BYTES);

    let margin = 1536 * MIB;
    assert_eq!(parse_ram_tier_reserve_bytes(None, margin, 64 * MIB), 1600 * MIB);
    assert_eq!(parse_ram_tier_reserve_bytes(Some("2560"), margin, 64 * MIB), 2560 * MIB);
    assert_eq!(
        parse_ram_tier_reserve_bytes(Some("256"), margin, 64 * MIB),
        margin,
        "reserve must never drop below mem_guard margin"
    );
    assert_eq!(parse_ram_tier_reserve_bytes(Some("0"), margin, 64 * MIB), margin);

    let b12 = page_cache_auto_budget_bytes(7 * GIB, Some((12 * GIB, 2500 * MIB)));
    assert_eq!(b12, (12 * GIB / 100) * 45);
    let b16 = page_cache_auto_budget_bytes(7 * GIB, Some((16 * GIB, 6 * GIB)));
    assert_eq!(b16, 7 * GIB);
    let b_high_avail = page_cache_auto_budget_bytes(9 * GIB, Some((12 * GIB, 7 * GIB)));
    assert_eq!(b_high_avail, 7 * GIB);
    assert_eq!(page_cache_auto_budget_bytes(3 * GIB, None), 3 * GIB);
}

#[test]
fn anon_tier_respects_mem_guard_override_and_all_trim_levels() {
    use crate::mem_guard::ScopedMemAvailableOverride;

    let _trim_guard = GLOBAL_TRIM_TEST_LOCK.lock().unwrap();
    const MIB: u64 = 1024 * 1024;
    let slot_stride = 4096usize;
    let chunk_bytes = 64 * 1024usize;
    let max_chunks = 8usize;

    let mut cfg = RamTierConfig::new(2, 512, slot_stride, (max_chunks * chunk_bytes) as u64);
    cfg.chunk_bytes = chunk_bytes;
    cfg.reserve_bytes = 1536 * MIB;
    cfg.turn_headroom_margin_bytes = 1536 * MIB;
    cfg.register_global = true;

    let t2 = MoeRamTier::new(cfg);

    {
        let _low = ScopedMemAvailableOverride::new(Some(1500 * MIB));
        assert!(!t2.demote(ExpertKey::new(0, 0), &make_pattern(0, 0, slot_stride), 1));
        assert_eq!(t2.chunks_resident(), 0);
        assert_eq!(t2.bytes_resident(), 0);
    }

    {
        let _plenty = ScopedMemAvailableOverride::new(Some(4096 * MIB));
        for e in 0..128u32 {
            assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 1));
        }
        assert_eq!(t2.chunks_resident(), 8);
        assert_eq!(t2.bytes_resident(), (8 * chunk_bytes) as u64);

        assert_eq!(trim_all_ram_tiers(5), 0);
        assert_eq!(t2.chunks_resident(), 8);

        let freed_mod = trim_all_ram_tiers(TRIM_LEVEL_MODERATE);
        assert!(freed_mod >= (2 * chunk_bytes) as u64);
        assert_eq!(t2.chunks_resident(), 6);

        let freed_crit = trim_all_ram_tiers(TRIM_LEVEL_RUNNING_CRITICAL);
        assert!(freed_crit >= (3 * chunk_bytes) as u64);
        assert_eq!(t2.chunks_resident(), 3);

        let freed_ui = trim_all_ram_tiers(TRIM_LEVEL_UI_HIDDEN);
        assert!(freed_ui >= (2 * chunk_bytes) as u64);
        assert_eq!(t2.chunks_resident(), 0);
        assert_eq!(t2.bytes_resident(), 0);

        for e in 0..64u32 {
            assert!(t2.demote(ExpertKey::new(1, e), &make_pattern(1, e, slot_stride), 2));
        }
        assert_eq!(t2.chunks_resident(), 4);
        let freed_bg = trim_all_ram_tiers(TRIM_LEVEL_COMPLETE);
        assert!(freed_bg >= (4 * chunk_bytes) as u64);
        assert_eq!(t2.chunks_resident(), 0);
        assert_eq!(t2.bytes_resident(), 0);
        assert!(t2.stats().bytes_freed_trim >= (12 * chunk_bytes) as u64);
    }
}

#[cfg(unix)]
#[test]
fn page_cache_tier_growth_correctness_mem_guard_reclaim_and_trim() {
    use crate::moe_prefetch::DirectExpertFile;
    use std::fs::File;
    use std::io::Write;
    use std::os::unix::fs::FileExt;

    let _trim_guard = GLOBAL_TRIM_TEST_LOCK.lock().unwrap();
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    let num_layers = 2usize;
    let num_experts = 16usize;
    let payload_len = 12_288usize;
    let padded_len = 16_384usize;
    let total = num_layers * num_experts;

    let tmp_path = std::env::temp_dir().join(format!(
        "aegon_pc_tier_test_{}.bin",
        std::process::id()
    ));
    let mut raw_file = vec![0u8; total * padded_len];
    let mut locations = Vec::with_capacity(total);
    for l in 0..num_layers {
        for e in 0..num_experts {
            let idx = l * num_experts + e;
            let off = idx * padded_len;
            let pat = make_pattern(l, e as u32, payload_len);
            raw_file[off..off + payload_len].copy_from_slice(&pat);
            locations.push(PageCacheEntryLoc {
                file_offset: off as u64,
                payload_len: payload_len as u32,
                padded_len: padded_len as u32,
            });
        }
    }
    {
        let mut f = File::create(&tmp_path).unwrap();
        f.write_all(&raw_file).unwrap();
        f.sync_all().unwrap();
    }

    let df = DirectExpertFile::open_buffered_random(&tmp_path).unwrap();
    df.advise_dontneed(0, raw_file.len());

    let avail = Arc::new(AtomicU64::new(4 * GIB));
    let max_entries = 8usize;
    let max_bytes = (max_entries * padded_len) as u64;
    let mut cfg = RamTierConfig::new(num_layers, num_experts, padded_len, max_bytes);
    cfg.reserve_bytes = 1536 * MIB;
    cfg.turn_headroom_margin_bytes = 1536 * MIB;
    cfg.register_global = true;

    let spec = PageCacheSpec {
        path: tmp_path.clone(),
        locations: locations.clone(),
        min_offset: 0,
        max_end: raw_file.len() as u64,
    };
    let t2 = MoeRamTier::with_page_cache_mem_reader(
        cfg,
        spec,
        fake_mem(12 * GIB, Arc::clone(&avail)),
    )
    .unwrap();
    assert!(t2.is_page_cache());
    assert_eq!(t2.backend_label(), "pagecache");

    let read_fd = File::open(&tmp_path).unwrap();
    let populate = |l: usize, e: u32| {
        let loc = locations[l * num_experts + e as usize];
        let mut tmp = vec![0u8; loc.payload_len as usize];
        read_fd.read_exact_at(&mut tmp, loc.file_offset).unwrap();
        tmp
    };

    for e in 0..10u32 {
        let expected = populate(0, e);
        assert!(t2.is_page_in_core(ExpertKey::new(0, e)));
        assert!(t2.demote(ExpertKey::new(0, e), &expected, 1));
    }
    assert_eq!(t2.bytes_resident(), max_bytes);
    assert_eq!(t2.chunks_resident(), max_entries);
    assert_eq!(t2.stats().evictions, 2);
    assert!(!t2.contains(ExpertKey::new(0, 0)));
    assert!(!t2.is_page_in_core(ExpertKey::new(0, 0)));
    assert!(t2.contains(ExpertKey::new(0, 9)));

    let mut dst = vec![0xAAu8; padded_len];
    let got_len = t2.take_into(ExpertKey::new(0, 9), &mut dst).unwrap();
    assert_eq!(got_len, payload_len);
    assert_eq!(&dst[..payload_len], make_pattern(0, 9, payload_len).as_slice());
    assert!(!t2.contains(ExpertKey::new(0, 9)));

    let k_new = ExpertKey::new(0, 8);
    let k_old = ExpertKey::new(0, 9);
    assert!(t2.contains(k_new));
    let mut slot_buf = vec![0u8; padded_len];
    assert!(t2.swap_or_demote(k_old, 3, payload_len, k_new, payload_len, &mut slot_buf));
    assert_eq!(&slot_buf[..payload_len], make_pattern(0, 8, payload_len).as_slice());
    assert!(t2.contains(k_old));
    assert!(!t2.contains(k_new));

    let k_ext = ExpertKey::new(0, 7);
    assert!(t2.contains(k_ext));
    let ext_loc = locations[k_ext.expert as usize];
    df.advise_dontneed(ext_loc.file_offset, ext_loc.padded_len as usize);
    assert!(!t2.contains(k_ext));
    assert_eq!(t2.stats().kernel_reclaimed, 1);

    avail.store(1200 * MIB, Ordering::Release);
    let pat_low = populate(1, 0);
    assert!(!t2.demote(ExpertKey::new(1, 0), &pat_low, 5));
    assert!(!t2.contains(ExpertKey::new(1, 0)));
    assert!(!t2.is_page_in_core(ExpertKey::new(1, 0)));

    let before_pressure = t2.bytes_resident();
    assert!(before_pressure > 0);
    let freed_p = t2.check_pressure_now_bytes(0);
    assert_eq!(freed_p, before_pressure);
    assert_eq!(t2.bytes_resident(), 0);
    assert!(t2.stats().bytes_freed_pressure >= before_pressure);

    avail.store(4 * GIB, Ordering::Release);
    for e in 0..8u32 {
        let p = populate(1, e);
        assert!(t2.demote(ExpertKey::new(1, e), &p, 1));
    }
    assert_eq!(t2.chunks_resident(), 8);
    assert_eq!(trim_all_ram_tiers(5), 0);
    assert_eq!(t2.chunks_resident(), 8);

    let freed_mod = trim_all_ram_tiers(TRIM_LEVEL_MODERATE);
    assert!(freed_mod >= (2 * padded_len) as u64);
    assert_eq!(t2.chunks_resident(), 6);

    let freed_ui = trim_all_ram_tiers(TRIM_LEVEL_UI_HIDDEN);
    assert!(freed_ui >= (5 * padded_len) as u64);
    assert_eq!(t2.chunks_resident(), 1);

    let freed_bg = trim_all_ram_tiers(TRIM_LEVEL_BACKGROUND);
    assert!(freed_bg >= padded_len as u64);
    assert_eq!(t2.chunks_resident(), 0);
    assert_eq!(t2.bytes_resident(), 0);
    for e in 0..8u32 {
        assert!(!t2.is_page_in_core(ExpertKey::new(1, e)));
    }

    drop(t2);
    let _ = std::fs::remove_file(&tmp_path);
}

#[cfg(unix)]
#[test]
fn page_cache_probe_unsupported_triggers_clean_fallback_status() {
    use crate::moe_prefetch::DirectExpertFile;
    use std::fs::File;
    use std::io::Write;

    let _trim_guard = GLOBAL_TRIM_TEST_LOCK.lock().unwrap();
    let padded_len = 8192usize;
    let tmp_path = std::env::temp_dir().join(format!(
        "aegon_pc_probe_test_{}.bin",
        std::process::id()
    ));
    {
        let mut f = File::create(&tmp_path).unwrap();
        f.write_all(&vec![0x5Au8; 4 * padded_len]).unwrap();
        f.sync_all().unwrap();
    }
    let df = DirectExpertFile::open_buffered_random(&tmp_path).unwrap();
    df.advise_dontneed(0, 4 * padded_len);
    drop(df);
    let locations: Vec<PageCacheEntryLoc> = (0..4)
        .map(|i| PageCacheEntryLoc {
            file_offset: (i * padded_len) as u64,
            payload_len: padded_len as u32,
            padded_len: padded_len as u32,
        })
        .collect();
    let make_spec = || PageCacheSpec {
        path: tmp_path.clone(),
        locations: locations.clone(),
        min_offset: 0,
        max_end: (4 * padded_len) as u64,
    };

    {
        let _deny = ScopedMincoreProbeOverride::new(false);
        let (tier, status) = MoeRamTier::from_mode_page_cache_with_status(
            1,
            4,
            make_spec(),
            (4 * padded_len) as u64,
            RamTierMode::Auto,
        );
        assert!(tier.is_none());
        assert_eq!(status, MincoreProbeStatus::Unsupported);
        assert_eq!(status.as_str(), "unsupported");
    }

    let (tier_ok, status_ok) = MoeRamTier::from_mode_page_cache_with_status(
        1,
        4,
        make_spec(),
        (4 * padded_len) as u64,
        RamTierMode::Auto,
    );
    let tier_ok = tier_ok.expect("real probe on owned temp file should succeed");
    assert_eq!(status_ok, MincoreProbeStatus::Ok);
    assert_eq!(status_ok.as_str(), "ok");
    assert!(!tier_ok.is_page_in_core(ExpertKey::new(0, 0)));

    drop(tier_ok);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn elastic_anon_starts_low_grows_on_recovery_without_reload() {
    use crate::mem_guard::ScopedMemAvailableOverride;

    let _trim_guard = GLOBAL_TRIM_TEST_LOCK.lock().unwrap();
    const MIB: u64 = 1024 * 1024;
    let slot_stride = 4096usize;
    let experts_not_in_t1 = 2048usize;
    let remaining_bytes = (experts_not_in_t1 * slot_stride) as u64;
    let reserve_default = mem_margin_bytes().saturating_add(remaining_bytes);

    let _low = ScopedMemAvailableOverride::new(Some(reserve_default.saturating_sub(MIB)));
    let t2 = MoeRamTier::from_mode(
        4,
        512,
        slot_stride,
        experts_not_in_t1,
        true,
        RamTierMode::Auto,
    )
    .expect("Auto mode should construct even when initial MemAvailable is tight");
    assert!(t2.is_adaptive());
    assert_eq!(t2.max_bytes(), remaining_bytes);
    assert_eq!(t2.effective_max_bytes(), 0);
    assert_eq!(t2.effective_max_chunks(), 0);
    assert!(!t2.demote(ExpertKey::new(0, 0), &make_pattern(0, 0, slot_stride), 1));
    assert_eq!(t2.bytes_resident(), 0);

    let _high = ScopedMemAvailableOverride::new(Some(
        t2.reserve_bytes()
            .saturating_add(DEFAULT_T2_HYSTERESIS_BYTES)
            .saturating_add(remaining_bytes),
    ));
    let out = t2.rebalance_for_turn(0);
    assert!(out.grew);
    assert!(!out.shrunk);
    assert_eq!(out.prev_effective_max_bytes, 0);
    assert_eq!(out.effective_max_bytes, remaining_bytes);
    assert_eq!(t2.effective_max_bytes(), remaining_bytes);
    assert_eq!(t2.effective_max_chunks(), 1);
    assert_eq!(t2.stats().cap_grows, 1);
    assert_eq!(t2.stats().effective_max_bytes, remaining_bytes);

    assert!(t2.demote(ExpertKey::new(0, 0), &make_pattern(0, 0, slot_stride), 3));
    assert_eq!(t2.chunks_resident(), 1);
    let mut dst = vec![0u8; slot_stride];
    assert_eq!(t2.take_into(ExpertKey::new(0, 0), &mut dst), Some(slot_stride));
    assert_eq!(dst, make_pattern(0, 0, slot_stride));
}

#[test]
fn elastic_anon_shrink_hysteresis_cooldown_and_recovery() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let slot_stride = 4096usize;
    let chunk_bytes = 128 * 1024usize;
    let hard_max = (6 * chunk_bytes) as u64;
    let reserve = 2 * GIB;
    let avail = Arc::new(AtomicU64::new(5 * GIB));

    let mut cfg = RamTierConfig::new(2, 256, slot_stride, hard_max);
    cfg.chunk_bytes = chunk_bytes;
    cfg.reserve_bytes = reserve;
    cfg.turn_headroom_margin_bytes = 1536 * MIB;
    cfg.grow_hysteresis_bytes = 256 * MIB;
    cfg.pressure_check_interval_ms = 0;
    cfg.adaptive_cap = true;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(12 * GIB, Arc::clone(&avail)));
    assert_eq!(t2.effective_max_bytes(), hard_max);

    for e in 0..192u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 1));
    }
    assert_eq!(t2.chunks_resident(), 6);

    avail.store(reserve - (2 * chunk_bytes) as u64, Ordering::Release);
    let shrink_out = t2.rebalance_for_turn(3 * GIB);
    assert_eq!(shrink_out.chunks_freed, 2);
    assert_eq!(shrink_out.bytes_freed, (2 * chunk_bytes) as u64);
    assert!(shrink_out.shrunk);
    assert!(!shrink_out.grew);
    assert_eq!(t2.chunks_resident(), 4);
    assert_eq!(t2.effective_max_bytes(), (4 * chunk_bytes) as u64);
    assert_eq!(t2.stats().cap_shrinks, 1);

    avail.store(reserve + 100 * MIB, Ordering::Release);
    let no_thrash = t2.rebalance_for_turn(3 * GIB);
    assert!(!no_thrash.grew);
    assert!(!no_thrash.shrunk);
    assert_eq!(t2.effective_max_bytes(), (4 * chunk_bytes) as u64);
    assert!(t2.demote(ExpertKey::new(1, 0), &make_pattern(1, 0, slot_stride), 5));
    assert_eq!(t2.chunks_resident(), 4);

    avail.store(reserve + 300 * MIB, Ordering::Release);
    let grow_out = t2.rebalance_for_turn(3 * GIB);
    assert!(grow_out.grew);
    assert!(!grow_out.shrunk);
    assert_eq!(grow_out.effective_max_bytes, hard_max);
    assert_eq!(t2.effective_max_chunks(), 6);
    assert_eq!(t2.stats().cap_grows, 1);

    for e in 1..65u32 {
        assert!(t2.demote(ExpertKey::new(1, e), &make_pattern(1, e, slot_stride), 2));
    }
    assert_eq!(t2.chunks_resident(), 6);

    let mut cfg_cd = cfg;
    cfg_cd.pressure_check_interval_ms = 500;
    let avail_cd = Arc::new(AtomicU64::new(5 * GIB));
    let t2_cd = MoeRamTier::with_mem_reader(cfg_cd, fake_mem(12 * GIB, Arc::clone(&avail_cd)));
    for e in 0..192u32 {
        assert!(t2_cd.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 1));
    }
    avail_cd.store(reserve - (2 * chunk_bytes) as u64, Ordering::Release);
    assert!(t2_cd.rebalance_for_turn(0).shrunk);
    avail_cd.store(reserve + 400 * MIB, Ordering::Release);
    let blocked = t2_cd.rebalance_for_turn(0);
    assert!(!blocked.grew);
    assert_eq!(t2_cd.stats().cap_grows, 0);
}

#[test]
fn elastic_anon_maybe_check_pressure_and_trim_recovery() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let slot_stride = 4096usize;
    let chunk_bytes = 64 * 1024usize;
    let hard_max = (8 * chunk_bytes) as u64;
    let reserve = 2 * GIB;
    let avail = Arc::new(AtomicU64::new(reserve + 2 * chunk_bytes as u64));

    let mut cfg = RamTierConfig::new(2, 256, slot_stride, hard_max);
    cfg.chunk_bytes = chunk_bytes;
    cfg.reserve_bytes = reserve;
    cfg.turn_headroom_margin_bytes = 1536 * MIB;
    cfg.grow_hysteresis_bytes = 256 * MIB;
    cfg.pressure_check_interval_ms = 0;
    cfg.adaptive_cap = true;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(12 * GIB, Arc::clone(&avail)));
    assert_eq!(t2.effective_max_chunks(), 2);

    for e in 0..32u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, slot_stride), 2));
    }
    assert_eq!(t2.chunks_resident(), 2);

    assert!(t2.trim_level(TRIM_LEVEL_MODERATE) >= chunk_bytes as u64);
    assert_eq!(t2.chunks_resident(), 1);
    assert_eq!(t2.trim_all(), chunk_bytes as u64);
    assert_eq!(t2.chunks_resident(), 0);

    avail.store(reserve + 512 * MIB, Ordering::Release);
    assert_eq!(t2.maybe_check_pressure(0), 0);
    assert_eq!(t2.effective_max_bytes(), hard_max);
    assert_eq!(t2.stats().cap_grows, 1);

    for e in 0..128u32 {
        assert!(t2.demote(ExpertKey::new(1, e), &make_pattern(1, e, slot_stride), 3));
    }
    assert_eq!(t2.chunks_resident(), 8);
    assert_eq!(t2.bytes_resident(), hard_max);
}

#[test]
fn elastic_anon_two_class_grows_and_shrinks_both_classes() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let small_stride = 4096usize;
    let large_stride = 8192usize;
    let chunk_bytes = 64 * 1024usize;
    let hard_max = (4 * chunk_bytes) as u64;
    let reserve = 2 * GIB;
    let avail = Arc::new(AtomicU64::new(reserve + chunk_bytes as u64));

    let mut cfg = RamTierConfig::new_two_class(4, 128, small_stride, large_stride, hard_max);
    cfg.chunk_bytes = chunk_bytes;
    cfg.reserve_bytes = reserve;
    cfg.turn_headroom_margin_bytes = 1536 * MIB;
    cfg.grow_hysteresis_bytes = 256 * MIB;
    cfg.pressure_check_interval_ms = 0;
    cfg.adaptive_cap = true;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(12 * GIB, Arc::clone(&avail)));
    assert!(t2.is_two_class());
    assert_eq!(t2.effective_max_chunks(), 1);

    for e in 0..16u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, 3900), 1));
    }
    assert_eq!(t2.chunks_resident_by_class(), [1, 0]);

    avail.store(reserve + 512 * MIB, Ordering::Release);
    let grow = t2.rebalance_for_turn(0);
    assert!(grow.grew);
    assert_eq!(t2.effective_max_chunks(), 4);

    for e in 0..16u32 {
        assert!(t2.demote(ExpertKey::new(1, e), &make_pattern(1, e, 7800), 2));
    }
    for e in 16..32u32 {
        assert!(t2.demote(ExpertKey::new(0, e), &make_pattern(0, e, 3900), 2));
    }
    assert_eq!(t2.chunks_resident_by_class(), [2, 2]);
    assert_eq!(t2.bytes_resident(), hard_max);

    avail.store(reserve - (2 * chunk_bytes) as u64, Ordering::Release);
    let shrink = t2.rebalance_for_turn(0);
    assert!(shrink.shrunk);
    assert_eq!(shrink.chunks_freed, 2);
    assert_eq!(t2.chunks_resident(), 2);
    assert_eq!(t2.effective_max_chunks(), 2);

    avail.store(reserve + 512 * MIB, Ordering::Release);
    let regrow = t2.rebalance_for_turn(0);
    assert!(regrow.grew);
    assert_eq!(t2.effective_max_chunks(), 4);
}

#[test]
fn elastic_fixed_mb_never_grows_or_shrinks_cap() {
    use crate::mem_guard::ScopedMemAvailableOverride;

    let _trim_guard = GLOBAL_TRIM_TEST_LOCK.lock().unwrap();
    const MIB: u64 = 1024 * 1024;
    let _low = ScopedMemAvailableOverride::new(Some(500 * MIB));
    let t2 = MoeRamTier::from_mode(4, 512, 8192, 1024, true, RamTierMode::FixedMb(1)).unwrap();
    assert!(!t2.is_adaptive());
    assert_eq!(t2.max_bytes(), MIB);
    assert_eq!(t2.effective_max_bytes(), MIB);

    let out_low = t2.rebalance_for_turn(0);
    assert!(!out_low.grew);
    assert!(!out_low.shrunk);
    assert_eq!(t2.effective_max_bytes(), MIB);

    let _high = ScopedMemAvailableOverride::new(Some(16 * 1024 * MIB));
    let out_high = t2.rebalance_for_turn(0);
    assert!(!out_high.grew);
    assert!(!out_high.shrunk);
    assert_eq!(t2.effective_max_bytes(), MIB);
    assert_eq!(t2.stats().cap_grows, 0);
    assert_eq!(t2.stats().cap_shrinks, 0);
}

#[cfg(unix)]
#[test]
fn elastic_page_cache_grows_shrinks_hysteresis_and_trim_recovery() {
    use crate::mem_guard::ScopedMemAvailableOverride;
    use crate::moe_prefetch::DirectExpertFile;
    use std::fs::File;
    use std::io::Write;
    use std::os::unix::fs::FileExt;

    let _trim_guard = GLOBAL_TRIM_TEST_LOCK.lock().unwrap();
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let num_layers = 2usize;
    let num_experts = 8usize;
    let payload_len = 12_288usize;
    let padded_len = 16_384usize;
    let total = num_layers * num_experts;
    let hard_max = (total * padded_len) as u64;

    let tmp_path = std::env::temp_dir().join(format!(
        "aegon_pc_elastic_test_{}.bin",
        std::process::id()
    ));
    let mut raw_file = vec![0u8; total * padded_len];
    let mut locations = Vec::with_capacity(total);
    for l in 0..num_layers {
        for e in 0..num_experts {
            let idx = l * num_experts + e;
            let off = idx * padded_len;
            let pat = make_pattern(l, e as u32, payload_len);
            raw_file[off..off + payload_len].copy_from_slice(&pat);
            locations.push(PageCacheEntryLoc {
                file_offset: off as u64,
                payload_len: payload_len as u32,
                padded_len: padded_len as u32,
            });
        }
    }
    {
        let mut f = File::create(&tmp_path).unwrap();
        f.write_all(&raw_file).unwrap();
        f.sync_all().unwrap();
    }
    let df = DirectExpertFile::open_buffered_random(&tmp_path).unwrap();
    df.advise_dontneed(0, raw_file.len());

    let reserve = 2 * GIB;
    let avail = Arc::new(AtomicU64::new(reserve + (2 * padded_len) as u64));
    let mut cfg = RamTierConfig::new(num_layers, num_experts, padded_len, hard_max);
    cfg.hard_max_bytes = hard_max;
    cfg.reserve_bytes = reserve;
    cfg.turn_headroom_margin_bytes = 1536 * MIB;
    cfg.grow_hysteresis_bytes = 256 * MIB;
    cfg.pressure_check_interval_ms = 0;
    cfg.adaptive_cap = true;
    cfg.register_global = false;

    let spec = PageCacheSpec {
        path: tmp_path.clone(),
        locations: locations.clone(),
        min_offset: 0,
        max_end: raw_file.len() as u64,
    };
    let t2 = MoeRamTier::with_page_cache_mem_reader(
        cfg,
        spec.clone(),
        fake_mem(12 * GIB, Arc::clone(&avail)),
    )
    .unwrap();
    assert_eq!(t2.effective_max_bytes(), (2 * padded_len) as u64);

    let read_fd = File::open(&tmp_path).unwrap();
    let populate = |l: usize, e: u32| {
        let loc = locations[l * num_experts + e as usize];
        let mut tmp = vec![0u8; loc.payload_len as usize];
        read_fd.read_exact_at(&mut tmp, loc.file_offset).unwrap();
        tmp
    };

    for e in 0..4u32 {
        let p = populate(0, e);
        assert!(t2.demote(ExpertKey::new(0, e), &p, 1));
    }
    assert_eq!(t2.chunks_resident(), 2);

    avail.store(reserve + 100 * MIB, Ordering::Release);
    assert!(!t2.rebalance_for_turn(0).grew);
    assert_eq!(t2.effective_max_bytes(), (2 * padded_len) as u64);

    avail.store(reserve + 300 * MIB, Ordering::Release);
    let grow = t2.rebalance_for_turn(0);
    assert!(grow.grew);
    assert_eq!(t2.effective_max_bytes(), hard_max);
    assert_eq!(t2.stats().cap_grows, 1);

    for e in 0..8u32 {
        let p = populate(0, e);
        assert!(t2.demote(ExpertKey::new(0, e), &p, 2));
    }
    assert_eq!(t2.chunks_resident(), 8);

    avail.store(reserve - padded_len as u64, Ordering::Release);
    let shrink = t2.rebalance_for_turn(0);
    assert!(shrink.shrunk);
    assert!(shrink.bytes_freed >= padded_len as u64);
    assert_eq!(t2.effective_max_bytes(), 0);
    assert_eq!(t2.stats().cap_shrinks, 1);

    let remaining = t2.bytes_resident();
    assert_eq!(t2.trim_all(), remaining);
    assert_eq!(t2.bytes_resident(), 0);
    avail.store(reserve + 512 * MIB, Ordering::Release);
    let recover = t2.rebalance_for_turn(0);
    assert!(recover.grew);
    assert_eq!(t2.effective_max_bytes(), hard_max);

    let p = populate(1, 0);
    assert!(t2.demote(ExpertKey::new(1, 0), &p, 4));
    let mut dst = vec![0u8; padded_len];
    assert_eq!(t2.take_into(ExpertKey::new(1, 0), &mut dst), Some(payload_len));
    assert_eq!(&dst[..payload_len], make_pattern(1, 0, payload_len).as_slice());

    {
        let _low = ScopedMemAvailableOverride::new(Some(500 * MIB));
        let (auto_tier, status) = MoeRamTier::from_mode_page_cache_with_status(
            num_layers,
            num_experts,
            spec,
            hard_max,
            RamTierMode::Auto,
        );
        assert_eq!(status, MincoreProbeStatus::Ok);
        let auto_tier = auto_tier.unwrap();
        assert!(auto_tier.is_adaptive());
        assert_eq!(auto_tier.effective_max_bytes(), 0);
        let _high = ScopedMemAvailableOverride::new(Some(
            auto_tier
                .reserve_bytes()
                .saturating_add(DEFAULT_T2_HYSTERESIS_BYTES)
                .saturating_add(hard_max),
        ));
        let out = auto_tier.rebalance_for_turn(0);
        assert!(out.grew);
        assert_eq!(auto_tier.effective_max_bytes(), hard_max);
    }

    drop(t2);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn elastic_rebalance_for_turn_latency_sub_100us() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let chunk_bytes = 64 * 1024usize;
    let hard_max = (8 * chunk_bytes) as u64;
    let avail = Arc::new(AtomicU64::new(6 * GIB));

    let mut cfg = RamTierConfig::new(2, 128, 4096, hard_max);
    cfg.chunk_bytes = chunk_bytes;
    cfg.reserve_bytes = 2 * GIB;
    cfg.turn_headroom_margin_bytes = 1536 * MIB;
    cfg.adaptive_cap = true;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(12 * GIB, avail));

    let iters = 1000usize;
    let start = Instant::now();
    for _ in 0..iters {
        let out = t2.rebalance_for_turn(0);
        assert!(!out.grew && !out.shrunk && out.chunks_freed == 0);
    }
    let avg_us = start.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);
    assert!(avg_us < 100.0, "rebalance_for_turn avg latency too high: {avg_us:.2} us");
}

fn write_prewarm_fixture(
    name: &str,
    entries_spec: &[(usize, u32, usize, usize, u8)],
) -> (PathBuf, Vec<PrewarmEntry>) {
    use std::fs::File;
    use std::io::Write;
    let path = std::env::temp_dir().join(format!(
        "aegon_prewarm_{}_{}_{}.bin",
        name,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = File::create(&path).unwrap();
    let mut offset = 0u64;
    let mut entries = Vec::with_capacity(entries_spec.len());
    for &(layer, expert, payload_len, padded_len, pool_class) in entries_spec {
        let mut blob = vec![0u8; padded_len];
        let pat = make_pattern(layer, expert, payload_len);
        blob[..payload_len].copy_from_slice(&pat);
        file.write_all(&blob).unwrap();
        entries.push(PrewarmEntry {
            key: ExpertKey::new(layer, expert),
            file_offset: offset,
            payload_len: payload_len as u32,
            padded_len: padded_len as u32,
            pool_class,
        });
        offset += padded_len as u64;
    }
    file.sync_all().unwrap();
    (path, entries)
}

#[test]
fn prewarm_anon_populates_all_uncached_experts_in_offset_order_and_completes() {
    let mut spec = Vec::new();
    for l in 0..2usize {
        for e in 0..4u32 {
            spec.push((l, e, 3500, 4096, 0));
        }
    }
    let (path, mut entries) = write_prewarm_fixture("anon_single", &spec);
    entries.reverse();

    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new(2, 4, 4096, 64 * 1024);
    cfg.chunk_bytes = 16 * 1024;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, Arc::clone(&avail)));

    let existing_key = ExpertKey::new(0, 2);
    let existing_pat = vec![0x5Au8; 3500];
    assert!(t2.demote(existing_key, &existing_pat, 5));

    let pw = RamTierPrewarmer::start(
        Arc::clone(&t2),
        PrewarmConfig {
            path: Some(path.clone()),
            entries: entries.clone(),
            use_direct_io: true,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: 4096,
            t1_bridge: None,
            pinned_bytes: 0,
        },
    );
    pw.wait_until_done();
    let stats = pw.stats();
    assert_eq!(stats.status, PrewarmStatus::Complete);
    assert_eq!(stats.experts_total, 8);
    assert_eq!(stats.experts_prewarmed, 7);
    assert_eq!(stats.t2_experts, 7);
    assert_eq!(stats.t1_experts, 0);
    assert_eq!(stats.bytes_prewarmed, 7 * 3500);
    assert_eq!(t2.stats().evictions, 0);
    assert_eq!(t2.stats().demotions, 1);

    let mut dst = vec![0u8; 4096];
    assert_eq!(t2.take_into(existing_key, &mut dst), Some(3500));
    assert_eq!(&dst[..3500], existing_pat.as_slice());
    for l in 0..2usize {
        for e in 0..4u32 {
            let k = ExpertKey::new(l, e);
            if k == existing_key {
                continue;
            }
            assert_eq!(t2.take_into(k, &mut dst), Some(3500));
            assert_eq!(&dst[..3500], make_pattern(l, e, 3500).as_slice());
        }
    }
    drop(pw);
    let _ = std::fs::remove_file(&path);

    let two_spec = vec![
        (0, 0, 3000, 4096, 0),
        (0, 1, 7000, 8192, 1),
        (1, 0, 3200, 4096, 0),
        (1, 1, 7500, 8192, 1),
    ];
    let (path2, mut entries2) = write_prewarm_fixture("anon_two", &two_spec);
    entries2.swap(0, 3);
    let mut cfg2 = RamTierConfig::new_two_class(2, 2, 4096, 8192, 64 * 1024);
    cfg2.chunk_bytes = 16 * 1024;
    cfg2.register_global = false;
    let t2_two = MoeRamTier::with_mem_reader(cfg2, fake_mem(24 * 1024 * 1024 * 1024, avail));
    let pw2 = RamTierPrewarmer::start(
        Arc::clone(&t2_two),
        PrewarmConfig {
            path: Some(path2.clone()),
            entries: entries2,
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: 8192,
            t1_bridge: None,
            pinned_bytes: 0,
        },
    );
    pw2.wait_until_done();
    assert_eq!(pw2.stats().status, PrewarmStatus::Complete);
    assert_eq!(pw2.stats().experts_prewarmed, 4);
    let mut dst2 = vec![0u8; 8192];
    for &(l, e, plen, _, _) in &two_spec {
        assert_eq!(t2_two.take_into(ExpertKey::new(l, e), &mut dst2), Some(plen));
        assert_eq!(&dst2[..plen], make_pattern(l, e, plen).as_slice());
    }
    drop(pw2);
    let _ = std::fs::remove_file(&path2);
}

#[test]
fn prewarm_anon_stops_at_cap_reached_without_evicting() {
    let spec: Vec<_> = (0..8u32).map(|e| (0, e, 4096, 4096, 0)).collect();
    let (path, entries) = write_prewarm_fixture("anon_cap", &spec);

    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new(1, 8, 4096, 16 * 1024);
    cfg.chunk_bytes = 16 * 1024;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));

    let hot_key = ExpertKey::new(0, 7);
    let hot_pat = vec![0x77u8; 4096];
    assert!(t2.demote(hot_key, &hot_pat, 9));

    let pw = RamTierPrewarmer::start(
        Arc::clone(&t2),
        PrewarmConfig {
            path: Some(path.clone()),
            entries,
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: 4096,
            t1_bridge: None,
            pinned_bytes: 0,
        },
    );
    pw.wait_until_done();
    let stats = pw.stats();
    assert_eq!(stats.status, PrewarmStatus::CapReached);
    assert_eq!(stats.experts_prewarmed, 3);
    assert_eq!(t2.stats().evictions, 0);
    assert_eq!(t2.stats().slots_occupied, 4);

    let mut dst = vec![0u8; 4096];
    assert_eq!(t2.take_into(hot_key, &mut dst), Some(4096));
    assert_eq!(dst, hot_pat);
    drop(pw);
    let _ = std::fs::remove_file(&path);
}

#[cfg(unix)]
#[test]
fn prewarm_page_cache_populates_and_stops_at_cap() {
    use crate::moe_prefetch::DirectExpertFile;

    let total = 6usize;
    let payload_len = 12_288usize;
    let padded_len = 16_384usize;
    let spec_rows: Vec<_> = (0..total as u32)
        .map(|e| (0, e, payload_len, padded_len, 0))
        .collect();
    let (path, entries) = write_prewarm_fixture("pc", &spec_rows);
    let locations: Vec<PageCacheEntryLoc> = entries
        .iter()
        .map(|e| PageCacheEntryLoc {
            file_offset: e.file_offset,
            payload_len: e.payload_len,
            padded_len: e.padded_len,
        })
        .collect();
    let df = DirectExpertFile::open_buffered_random(&path).unwrap();
    df.advise_dontneed(0, total * padded_len);

    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let pc_spec = PageCacheSpec {
        path: path.clone(),
        locations,
        min_offset: 0,
        max_end: (total * padded_len) as u64,
    };

    let mut cfg_full = RamTierConfig::new(1, total, padded_len, (total * padded_len) as u64);
    cfg_full.register_global = false;
    let t2_full = MoeRamTier::with_page_cache_mem_reader(
        cfg_full,
        pc_spec.clone(),
        fake_mem(24 * 1024 * 1024 * 1024, Arc::clone(&avail)),
    )
    .unwrap();
    let pw_full = RamTierPrewarmer::start(
        Arc::clone(&t2_full),
        PrewarmConfig {
            path: None,
            entries: entries.clone(),
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: padded_len,
            t1_bridge: None,
            pinned_bytes: 0,
        },
    );
    pw_full.wait_until_done();
    assert_eq!(pw_full.stats().status, PrewarmStatus::Complete);
    assert_eq!(pw_full.stats().t2_experts, total as u64);
    assert_eq!(t2_full.stats().evictions, 0);
    let mut dst = vec![0u8; padded_len];
    for e in 0..total as u32 {
        assert_eq!(t2_full.take_into(ExpertKey::new(0, e), &mut dst), Some(payload_len));
        assert_eq!(&dst[..payload_len], make_pattern(0, e, payload_len).as_slice());
    }
    drop(pw_full);
    drop(t2_full);

    df.advise_dontneed(0, total * padded_len);
    let mut cfg_cap = RamTierConfig::new(1, total, padded_len, (3 * padded_len) as u64);
    cfg_cap.register_global = false;
    let t2_cap = MoeRamTier::with_page_cache_mem_reader(
        cfg_cap,
        pc_spec,
        fake_mem(24 * 1024 * 1024 * 1024, avail),
    )
    .unwrap();
    let pw_cap = RamTierPrewarmer::start(
        Arc::clone(&t2_cap),
        PrewarmConfig {
            path: None,
            entries,
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: padded_len,
            t1_bridge: None,
            pinned_bytes: 0,
        },
    );
    pw_cap.wait_until_done();
    assert_eq!(pw_cap.stats().status, PrewarmStatus::CapReached);
    assert_eq!(pw_cap.stats().t2_experts, 3);
    assert_eq!(t2_cap.stats().evictions, 0);
    assert_eq!(t2_cap.stats().slots_occupied, 3);
    drop(pw_cap);
    drop(t2_cap);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn prewarm_foreground_pause_and_resume_without_deadlock() {
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    let spec: Vec<_> = (0..10u32).map(|e| (0, e, 4096, 4096, 0)).collect();
    let (path, entries) = write_prewarm_fixture("pause", &spec);

    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new(1, 10, 4096, 64 * 1024);
    cfg.chunk_bytes = 16 * 1024;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));

    let started = Arc::new(AtomicBool::new(false));
    let started_cb = Arc::clone(&started);
    let mut slot0_buf = vec![0u8; 4096];
    let t1_slot = PrewarmT1Slot {
        slot_idx: 0,
        ptr: slot0_buf.as_mut_ptr(),
        stride: slot0_buf.len(),
        pool_class: 0,
    };
    let bridge = Arc::new(PrewarmT1Bridge::new(
        1,
        10,
        1,
        vec![vec![t1_slot]],
        Some(Box::new(move |_buf, _len, _key| {
            started_cb.store(true, Ordering::Release);
            std::thread::sleep(Duration::from_millis(15));
        })),
    ));

    let pw = RamTierPrewarmer::start(
        Arc::clone(&t2),
        PrewarmConfig {
            path: Some(path.clone()),
            entries,
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: 4096,
            t1_bridge: Some(Arc::clone(&bridge)),
            pinned_bytes: 0,
        },
    );
    while !started.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    let g1 = pw.enter_foreground();
    let g2 = pw.enter_foreground();
    let snap = pw.stats().experts_prewarmed;
    assert!(!pw.is_done());
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(pw.stats().experts_prewarmed, snap);
    let fg_key = ExpertKey::new(0, 9);
    assert!(t2.demote(fg_key, &make_pattern(0, 9, 4096), 4));
    let mut tmp = vec![0u8; 4096];
    assert_eq!(t2.take_into(fg_key, &mut tmp), Some(4096));
    drop(g2);
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(pw.stats().experts_prewarmed, snap);
    drop(g1);
    pw.wait_until_done();
    assert_eq!(pw.stats().status, PrewarmStatus::Complete);
    assert_eq!(pw.stats().t1_experts, 1);
    assert_eq!(pw.stats().t2_experts, 9);
    drop(pw);
    drop(bridge);
    drop(slot0_buf);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn prewarm_stops_cleanly_on_memory_pressure_and_elastic_shrink() {
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let spec: Vec<_> = (0..8u32).map(|e| (0, e, 4096, 4096, 0)).collect();
    let (path, entries) = write_prewarm_fixture("pressure", &spec);

    let reserve = 2 * GIB;
    let avail_low = Arc::new(AtomicU64::new(reserve - MIB));
    let mut cfg_a = RamTierConfig::new(1, 8, 4096, 64 * 1024);
    cfg_a.chunk_bytes = 16 * 1024;
    cfg_a.reserve_bytes = reserve;
    cfg_a.register_global = false;
    let t2_a = MoeRamTier::with_mem_reader(cfg_a, fake_mem(12 * GIB, avail_low));
    let pw_a = RamTierPrewarmer::start(
        Arc::clone(&t2_a),
        PrewarmConfig {
            path: Some(path.clone()),
            entries: entries.clone(),
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: 4096,
            t1_bridge: None,
            pinned_bytes: 0,
        },
    );
    pw_a.wait_until_done();
    assert_eq!(pw_a.stats().status, PrewarmStatus::Pressure);
    assert_eq!(pw_a.stats().experts_prewarmed, 0);
    assert_eq!(t2_a.bytes_resident(), 0);
    drop(pw_a);

    let avail_b = Arc::new(AtomicU64::new(reserve + 256 * 1024));
    let mut cfg_b = RamTierConfig::new(1, 8, 4096, 64 * 1024);
    cfg_b.hard_max_bytes = 64 * 1024;
    cfg_b.chunk_bytes = 16 * 1024;
    cfg_b.reserve_bytes = reserve;
    cfg_b.turn_headroom_margin_bytes = 1536 * MIB;
    cfg_b.adaptive_cap = true;
    cfg_b.register_global = false;
    let t2_b = MoeRamTier::with_mem_reader(cfg_b, fake_mem(12 * GIB, Arc::clone(&avail_b)));
    assert_eq!(t2_b.effective_max_bytes(), 64 * 1024);

    let in_cb = Arc::new(AtomicBool::new(false));
    let proceed = Arc::new(AtomicBool::new(false));
    let in_cb_c = Arc::clone(&in_cb);
    let proceed_c = Arc::clone(&proceed);
    let mut slot0_buf = vec![0u8; 4096];
    let bridge = Arc::new(PrewarmT1Bridge::new(
        1,
        8,
        1,
        vec![vec![PrewarmT1Slot {
            slot_idx: 0,
            ptr: slot0_buf.as_mut_ptr(),
            stride: slot0_buf.len(),
            pool_class: 0,
        }]],
        Some(Box::new(move |_buf, _len, _key| {
            in_cb_c.store(true, Ordering::Release);
            while !proceed_c.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
        })),
    ));
    let pw_b = RamTierPrewarmer::start(
        Arc::clone(&t2_b),
        PrewarmConfig {
            path: Some(path.clone()),
            entries,
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: 4096,
            t1_bridge: Some(Arc::clone(&bridge)),
            pinned_bytes: 0,
        },
    );
    while !in_cb.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    avail_b.store(reserve - MIB, Ordering::Release);
    let reb = t2_b.rebalance_for_turn(0);
    assert!(reb.shrunk);
    assert_eq!(t2_b.cap_shrinks(), 1);
    proceed.store(true, Ordering::Release);
    pw_b.wait_until_done();
    assert_eq!(pw_b.stats().status, PrewarmStatus::Pressure);
    assert_eq!(pw_b.stats().t1_experts, 1);
    assert_eq!(pw_b.stats().t2_experts, 0);
    drop(pw_b);
    drop(bridge);
    drop(slot0_buf);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn prewarm_drop_interrupts_in_progress_and_joins_cleanly() {
    let spec: Vec<_> = (0..128u32).map(|e| (0, e, 4096, 4096, 0)).collect();
    let (path, entries) = write_prewarm_fixture("drop", &spec);
    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new(1, 128, 4096, 512 * 1024);
    cfg.chunk_bytes = 16 * 1024;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));
    let pw = RamTierPrewarmer::start(
        Arc::clone(&t2),
        PrewarmConfig {
            path: Some(path.clone()),
            entries,
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: 4096,
            t1_bridge: None,
            pinned_bytes: 0,
        },
    );
    let t0 = Instant::now();
    drop(pw);
    assert!(t0.elapsed().as_secs() < 5);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn prewarm_env_toggle_zero_spawns_no_thread() {
    assert!(parse_prewarm_enabled(None));
    assert!(parse_prewarm_enabled(Some("")));
    assert!(parse_prewarm_enabled(Some("1")));
    assert!(parse_prewarm_enabled(Some("true")));
    assert!(parse_prewarm_enabled(Some("ON")));
    assert!(!parse_prewarm_enabled(Some("0")));
    assert!(!parse_prewarm_enabled(Some("false")));
    assert!(!parse_prewarm_enabled(Some("OFF")));
    assert!(parse_prewarm_enabled(Some("bogus")));

    let pw = RamTierPrewarmer::disabled();
    assert!(pw.is_done());
    assert_eq!(pw.stats().status, PrewarmStatus::Disabled);
    assert_eq!(pw.stats().status.as_str(), "disabled");
    let _g = pw.enter_foreground();
}

#[test]
fn prewarm_t1_bridge_fills_free_slots_then_spills_to_t2() {
    let payload_len = 3000usize;
    let stride = 4096usize;
    let spec: Vec<_> = (0..5u32).map(|e| (0, e, payload_len, stride, 0)).collect();
    let (path, entries) = write_prewarm_fixture("t1_bridge", &spec);

    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new(1, 5, stride, 64 * 1024);
    cfg.chunk_bytes = 16 * 1024;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));

    let mut bufs = vec![vec![0xAAu8; stride]; 2];
    let slots = vec![
        PrewarmT1Slot {
            slot_idx: 10,
            ptr: bufs[0].as_mut_ptr(),
            stride,
            pool_class: 0,
        },
        PrewarmT1Slot {
            slot_idx: 11,
            ptr: bufs[1].as_mut_ptr(),
            stride,
            pool_class: 0,
        },
    ];
    let bridge = Arc::new(PrewarmT1Bridge::new(1, 5, 1, vec![slots], None));
    bridge.mark_resident(ExpertKey::new(0, 4));

    let pw = RamTierPrewarmer::start(
        Arc::clone(&t2),
        PrewarmConfig {
            path: Some(path.clone()),
            entries,
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: stride,
            t1_bridge: Some(Arc::clone(&bridge)),
            pinned_bytes: 0,
        },
    );
    pw.wait_until_done();
    let stats = pw.stats();
    assert_eq!(stats.status, PrewarmStatus::Complete);
    assert_eq!(stats.t1_experts, 2);
    assert_eq!(stats.t2_experts, 2);
    assert_eq!(stats.experts_prewarmed, 4);

    let completed = bridge.drain_completed();
    assert_eq!(completed.len(), 2);
    for c in completed {
        let buf_idx = c.slot_idx - 10;
        assert_eq!(c.payload_len, payload_len);
        assert!(bridge.is_resident(c.key));
        assert!(!t2.contains(c.key));
        assert_eq!(
            &bufs[buf_idx][..payload_len],
            make_pattern(c.key.layer as usize, c.key.expert, payload_len).as_slice()
        );
        assert!(bufs[buf_idx][payload_len..payload_len + 128].iter().all(|&b| b == 0));
    }
    let mut dst = vec![0u8; stride];
    for e in 2..4u32 {
        assert_eq!(t2.take_into(ExpertKey::new(0, e), &mut dst), Some(payload_len));
        assert_eq!(&dst[..payload_len], make_pattern(0, e, payload_len).as_slice());
    }
    assert!(!t2.contains(ExpertKey::new(0, 4)));
    drop(pw);
    drop(bridge);
    drop(bufs);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn prewarm_multiclass_continues_filling_t1_after_t2_cap() {
    let payload_len = 3000usize;
    let stride = 4096usize;
    let spec = vec![
        (0, 0, payload_len, stride, 0),
        (0, 1, payload_len, stride, 0),
        (0, 2, payload_len, stride, 0),
        (0, 3, payload_len, stride, 0),
        (0, 4, payload_len, stride, 1),
        (0, 5, payload_len, stride, 1),
    ];
    let (path, entries) = write_prewarm_fixture("multiclass_t1_after_t2_cap", &spec);

    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new(2, 8, stride, 16 * 1024);
    cfg.chunk_bytes = 16 * 1024;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));
    for e in 0..3u32 {
        assert!(t2.demote(ExpertKey::new(1, e), &make_pattern(1, e, payload_len), 5));
    }

    let mut bufs = vec![vec![0xAAu8; stride]; 2];
    let bridge = Arc::new(PrewarmT1Bridge::new(
        2,
        8,
        2,
        vec![
            vec![PrewarmT1Slot {
                slot_idx: 20,
                ptr: bufs[0].as_mut_ptr(),
                stride,
                pool_class: 0,
            }],
            vec![PrewarmT1Slot {
                slot_idx: 30,
                ptr: bufs[1].as_mut_ptr(),
                stride,
                pool_class: 1,
            }],
        ],
        None,
    ));
    assert!(bridge.has_any_free_slot());

    let pw = RamTierPrewarmer::start(
        Arc::clone(&t2),
        PrewarmConfig {
            path: Some(path.clone()),
            entries,
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: stride,
            t1_bridge: Some(Arc::clone(&bridge)),
            pinned_bytes: 0,
        },
    );
    pw.wait_until_done();
    let stats = pw.stats();
    assert_eq!(stats.status, PrewarmStatus::CapReached);
    assert_eq!(stats.t1_experts, 2);
    assert_eq!(stats.t2_experts, 1);
    assert_eq!(stats.experts_prewarmed, 3);
    assert_eq!(t2.stats().evictions, 0);
    assert!(!bridge.has_any_free_slot());

    let mut completed = bridge.drain_completed();
    completed.sort_unstable_by_key(|c| c.slot_idx);
    assert_eq!(completed.len(), 2);
    assert_eq!(completed[0].slot_idx, 20);
    assert_eq!(completed[0].key, ExpertKey::new(0, 0));
    assert_eq!(completed[1].slot_idx, 30);
    assert_eq!(completed[1].key, ExpertKey::new(0, 4));
    for (idx, c) in completed.iter().enumerate() {
        assert_eq!(
            &bufs[idx][..payload_len],
            make_pattern(c.key.layer as usize, c.key.expert, payload_len).as_slice()
        );
        assert!(bufs[idx][payload_len..payload_len + 128].iter().all(|&b| b == 0));
    }

    let mut dst = vec![0u8; stride];
    assert_eq!(t2.take_into(ExpertKey::new(0, 1), &mut dst), Some(payload_len));
    assert_eq!(&dst[..payload_len], make_pattern(0, 1, payload_len).as_slice());
    assert!(!t2.contains(ExpertKey::new(0, 2)));
    assert!(!t2.contains(ExpertKey::new(0, 3)));
    assert!(!t2.contains(ExpertKey::new(0, 5)));

    drop(pw);
    drop(bridge);
    drop(bufs);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn multi_class_8bucket_fitq_packing_density_and_16mib_chunks() {
    const KIB: usize = 1024;
    const MIB: usize = 1024 * 1024;

    assert_eq!(parse_ram_tier_chunk_bytes_for_classes(None, 8), 16 * MIB);
    assert_eq!(parse_ram_tier_chunk_bytes_for_classes(None, 2), 64 * MIB);
    assert_eq!(parse_ram_tier_chunk_bytes_for_classes(Some("32"), 8), 32 * MIB);

    let strides: [usize; 8] = [
        320 * KIB,
        384 * KIB,
        448 * KIB,
        512 * KIB,
        560 * KIB,
        624 * KIB,
        688 * KIB,
        784 * KIB,
    ];
    let counts: [usize; 8] = [900, 1200, 1300, 1500, 1200, 850, 600, 450];
    let total_n: usize = counts.iter().sum();
    let max_stride = *strides.last().unwrap();
    let expected_bytes: u64 = strides
        .iter()
        .zip(counts.iter())
        .map(|(&s, &n)| (n as u64) * (s as u64))
        .sum();
    let single_class_bytes = (total_n as u64) * (max_stride as u64);

    let t2_auto = MoeRamTier::from_mode_multi_class(
        40,
        256,
        &strides,
        &counts,
        true,
        RamTierMode::Auto,
    )
    .unwrap();
    assert_eq!(t2_auto.num_classes(), 8);
    assert!(t2_auto.is_multi_class());
    assert!(!t2_auto.is_two_class());
    assert_eq!(t2_auto.chunk_bytes(), 16 * MIB);
    assert_eq!(t2_auto.multi_class_strides(), strides.to_vec());
    assert_eq!(t2_auto.max_bytes(), expected_bytes);
    assert!(t2_auto.max_bytes() * 10 < single_class_bytes * 7);

    let extra_strides: [usize; 10] = [
        256 * KIB,
        320 * KIB,
        384 * KIB,
        448 * KIB,
        512 * KIB,
        560 * KIB,
        624 * KIB,
        688 * KIB,
        736 * KIB,
        784 * KIB,
    ];
    let extra_counts = [100usize; 10];
    let t2_collapsed = MoeRamTier::from_mode_multi_class(
        40,
        256,
        &extra_strides,
        &extra_counts,
        true,
        RamTierMode::Auto,
    )
    .unwrap();
    assert_eq!(t2_collapsed.num_classes(), MAX_T2_CLASSES);
    assert_eq!(t2_collapsed.multi_class_strides().last().copied(), Some(784 * KIB));
    assert_eq!(t2_collapsed.chunk_bytes(), 16 * MIB);

    let avail = Arc::new(AtomicU64::new(16 * 1024 * MIB as u64));
    let budget = (8 * 16 * MIB) as u64;
    let mut cfg_mc = RamTierConfig::new_multi_class(40, 256, &strides, budget);
    cfg_mc.register_global = false;
    let t2_mc = MoeRamTier::with_mem_reader(cfg_mc, fake_mem(24 * 1024 * MIB as u64, Arc::clone(&avail)));
    assert_eq!(t2_mc.num_classes(), 8);
    assert_eq!(t2_mc.chunk_bytes(), 16 * MIB);

    let mut cfg_sc = RamTierConfig::new(40, 256, max_stride, budget);
    cfg_sc.chunk_bytes = 16 * MIB;
    cfg_sc.register_global = false;
    let t2_sc = MoeRamTier::with_mem_reader(cfg_sc, fake_mem(24 * 1024 * MIB as u64, avail));

    let mut mc_inserted = 0usize;
    let mut expected_keys = Vec::new();
    for (cls, &stride) in strides.iter().enumerate() {
        let payload_len = stride - 4096;
        let spc = t2_mc.slots_per_chunk_for_class(cls);
        let pat = make_pattern(cls, 0, payload_len);
        for e in 0..spc {
            let k = ExpertKey::new(cls, e as u32);
            assert!(t2_mc.demote(k, &pat, 1));
            mc_inserted += 1;
            if e == 0 || e + 1 == spc {
                expected_keys.push((k, payload_len, pat.clone()));
            }
        }
    }
    assert_eq!(t2_mc.chunks_resident_all_classes(), vec![1; 8]);
    let sc_capacity = t2_sc.max_chunks() * t2_sc.slots_per_chunk();
    assert!(
        mc_inserted * 10 >= sc_capacity * 14,
        "expected >=1.4x packing density: mc={mc_inserted}, sc={sc_capacity}"
    );

    let mut dst = vec![0u8; max_stride];
    for (k, plen, pat) in expected_keys {
        assert_eq!(t2_mc.take_into(k, &mut dst), Some(plen));
        assert_eq!(&dst[..plen], pat.as_slice());
        assert!(!t2_mc.contains(k));
    }
}

#[test]
fn multi_class_8bucket_elastic_grow_shrink_and_chunk_reclaim() {
    const KIB: usize = 1024;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    let strides: [usize; 8] = [
        4 * KIB,
        8 * KIB,
        12 * KIB,
        16 * KIB,
        20 * KIB,
        24 * KIB,
        28 * KIB,
        32 * KIB,
    ];
    let chunk_bytes = 64 * KIB;
    let max_bytes = (8 * chunk_bytes) as u64;
    let reserve = 256 * MIB;
    let avail = Arc::new(AtomicU64::new(4 * GIB));

    let mut cfg = RamTierConfig::new_multi_class(16, 64, &strides, max_bytes);
    cfg.chunk_bytes = chunk_bytes;
    cfg.hard_max_bytes = max_bytes;
    cfg.reserve_bytes = reserve;
    cfg.grow_hysteresis_bytes = chunk_bytes as u64;
    cfg.turn_headroom_margin_bytes = 128 * MIB;
    cfg.pressure_check_interval_ms = 0;
    cfg.adaptive_cap = true;
    cfg.register_global = false;

    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(8 * GIB, Arc::clone(&avail)));
    assert_eq!(t2.num_classes(), 8);
    assert_eq!(t2.effective_max_bytes(), max_bytes);

    for (cls, &stride) in strides.iter().enumerate() {
        let spc = t2.slots_per_chunk_for_class(cls);
        for e in 0..spc {
            let pat = make_pattern(cls, e as u32, stride - 128);
            assert!(t2.demote(ExpertKey::new(cls, e as u32), &pat, 2));
        }
    }
    assert_eq!(t2.chunks_resident_all_classes(), vec![1; 8]);
    assert_eq!(t2.chunks_resident(), 8);

    let mut dst = vec![0u8; 32 * KIB];
    let c0_spc = t2.slots_per_chunk_for_class(0);
    for e in 0..c0_spc {
        let k = ExpertKey::new(0, e as u32);
        assert_eq!(t2.take_into(k, &mut dst), Some(strides[0] - 128));
    }
    let allocs_before = t2.stats().chunks_allocated;
    let k_c7_extra = ExpertKey::new(7, 60);
    let pat_c7 = make_pattern(7, 60, strides[7] - 128);
    assert!(t2.demote(k_c7_extra, &pat_c7, 5));
    assert_eq!(t2.stats().chunks_allocated, allocs_before);
    let after_reassign = t2.chunks_resident_all_classes();
    assert_eq!(after_reassign[0], 0);
    assert_eq!(after_reassign[7], 2);

    let k_c0_reclaim = ExpertKey::new(0, 50);
    let pat_c0 = make_pattern(0, 50, strides[0] - 128);
    assert!(t2.demote(k_c0_reclaim, &pat_c0, 5));
    assert_eq!(t2.chunks_resident(), 8);
    assert_eq!(t2.chunks_resident_all_classes()[0], 1);
    assert_eq!(t2.take_into(k_c0_reclaim, &mut dst), Some(strides[0] - 128));
    assert_eq!(&dst[..strides[0] - 128], pat_c0.as_slice());

    avail.store(reserve - (3 * chunk_bytes) as u64, Ordering::Release);
    let reb_shrink = t2.rebalance_for_turn(0);
    assert!(reb_shrink.shrunk);
    assert!(reb_shrink.chunks_freed > 0);
    let chunks_after_shrink = t2.chunks_resident();
    assert!(chunks_after_shrink < 8);
    assert!(t2.effective_max_bytes() < max_bytes);

    avail.store(4 * GIB, Ordering::Release);
    let reb_grow = t2.rebalance_for_turn(0);
    assert!(reb_grow.grew);
    assert_eq!(t2.effective_max_bytes(), max_bytes);

    for (cls, &stride) in strides.iter().enumerate() {
        let k = ExpertKey::new(cls + 8, 1);
        let pat = make_pattern(cls + 8, 1, stride - 128);
        assert!(t2.demote(k, &pat, 4));
        assert_eq!(t2.take_into(k, &mut dst), Some(stride - 128));
        assert_eq!(&dst[..stride - 128], pat.as_slice());
    }
}

#[test]
fn prewarm_rebalances_once_on_first_cap_reached_and_continues() {
    const KIB: usize = 1024;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    let payload_len = 3500usize;
    let stride = 4 * KIB;
    let chunk_bytes = 16 * KIB;
    let max_bytes = (4 * chunk_bytes) as u64;
    let spec: Vec<_> = (0..16u32).map(|e| (0, e, payload_len, stride, 0)).collect();
    let (path, entries) = write_prewarm_fixture("rebalance_cap", &spec);
    let reserve = 2 * GIB;

    let avail_grow = Arc::new(AtomicU64::new(reserve + chunk_bytes as u64));
    let mut cfg_grow = RamTierConfig::new(1, 16, stride, max_bytes);
    cfg_grow.hard_max_bytes = max_bytes;
    cfg_grow.chunk_bytes = chunk_bytes;
    cfg_grow.reserve_bytes = reserve;
    cfg_grow.grow_hysteresis_bytes = chunk_bytes as u64;
    cfg_grow.turn_headroom_margin_bytes = GIB;
    cfg_grow.pressure_check_interval_ms = 0;
    cfg_grow.adaptive_cap = true;
    cfg_grow.register_global = false;
    let t2_grow = MoeRamTier::with_mem_reader(cfg_grow, fake_mem(8 * GIB, Arc::clone(&avail_grow)));
    assert_eq!(t2_grow.effective_max_bytes(), chunk_bytes as u64);

    avail_grow.store(reserve + 256 * KIB as u64, Ordering::Release);
    let pw_grow = RamTierPrewarmer::start(
        Arc::clone(&t2_grow),
        PrewarmConfig {
            path: Some(path.clone()),
            entries: entries.clone(),
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: stride,
            t1_bridge: None,
            pinned_bytes: 0,
        },
    );
    pw_grow.wait_until_done();
    let st_grow = pw_grow.stats();
    assert_eq!(st_grow.status, PrewarmStatus::Complete);
    assert_eq!(st_grow.t2_experts, 16);
    assert!(t2_grow.stats().cap_grows >= 1);
    assert_eq!(t2_grow.effective_max_bytes(), max_bytes);
    let mut dst = vec![0u8; stride];
    for e in 0..16u32 {
        assert_eq!(t2_grow.take_into(ExpertKey::new(0, e), &mut dst), Some(payload_len));
        assert_eq!(&dst[..payload_len], make_pattern(0, e, payload_len).as_slice());
    }
    drop(pw_grow);

    let avail_flat = Arc::new(AtomicU64::new(reserve + chunk_bytes as u64));
    let mut cfg_flat = RamTierConfig::new(1, 16, stride, max_bytes);
    cfg_flat.hard_max_bytes = max_bytes;
    cfg_flat.chunk_bytes = chunk_bytes;
    cfg_flat.reserve_bytes = reserve;
    cfg_flat.grow_hysteresis_bytes = (2 * chunk_bytes) as u64;
    cfg_flat.turn_headroom_margin_bytes = GIB;
    cfg_flat.pressure_check_interval_ms = 0;
    cfg_flat.adaptive_cap = true;
    cfg_flat.register_global = false;
    let t2_flat = MoeRamTier::with_mem_reader(cfg_flat, fake_mem(8 * GIB, avail_flat));
    assert_eq!(t2_flat.effective_max_bytes(), chunk_bytes as u64);

    let pw_flat = RamTierPrewarmer::start(
        Arc::clone(&t2_flat),
        PrewarmConfig {
            path: Some(path.clone()),
            entries,
            use_direct_io: false,
            resume_grace_ms: 0,
            headroom_check_interval_bytes: stride,
            t1_bridge: None,
            pinned_bytes: 0,
        },
    );
    pw_flat.wait_until_done();
    let st_flat = pw_flat.stats();
    assert_eq!(st_flat.status, PrewarmStatus::CapReached);
    assert_eq!(st_flat.t2_experts, 4);
    assert_eq!(t2_flat.stats().cap_grows, 0);
    assert_eq!(t2_flat.stats().evictions, 0);
    drop(pw_flat);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn prewarm_wait_env_parser_defaults_off_and_accepts_toggles() {
    assert!(!parse_prewarm_wait(None));
    assert!(!parse_prewarm_wait(Some("")));
    assert!(!parse_prewarm_wait(Some("0")));
    assert!(!parse_prewarm_wait(Some("false")));
    assert!(!parse_prewarm_wait(Some("OFF")));
    assert!(!parse_prewarm_wait(Some("bogus")));
    assert!(parse_prewarm_wait(Some("1")));
    assert!(parse_prewarm_wait(Some("true")));
    assert!(parse_prewarm_wait(Some("ON")));
    assert!(parse_prewarm_wait(Some("  True  ")));
}

#[test]
fn prewarm_stats_active_mb_per_s_handles_zero_and_nonzero() {
    let zero_time = PrewarmStats {
        bytes_prewarmed: 1024 * 1024,
        active_ms: 0,
        ..PrewarmStats::default()
    };
    assert_eq!(zero_time.active_mb_per_s(), 0.0);

    let zero_bytes = PrewarmStats {
        bytes_prewarmed: 0,
        active_ms: 250,
        ..PrewarmStats::default()
    };
    assert_eq!(zero_bytes.active_mb_per_s(), 0.0);

    let rate = PrewarmStats {
        bytes_prewarmed: 64 * 1024 * 1024,
        active_ms: 500,
        ..PrewarmStats::default()
    };
    assert!((rate.active_mb_per_s() - 128.0).abs() < 1e-6);
}

#[test]
fn prewarm_active_ms_excludes_foreground_pause_and_grace() {
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    let spec: Vec<_> = (0..8u32).map(|e| (0, e, 4096, 4096, 0)).collect();
    let (path, entries) = write_prewarm_fixture("active_ms", &spec);

    let avail = Arc::new(AtomicU64::new(16 * 1024 * 1024 * 1024));
    let mut cfg = RamTierConfig::new(1, 8, 4096, 64 * 1024);
    cfg.chunk_bytes = 16 * 1024;
    cfg.register_global = false;
    let t2 = MoeRamTier::with_mem_reader(cfg, fake_mem(24 * 1024 * 1024 * 1024, avail));

    let started = Arc::new(AtomicBool::new(false));
    let started_cb = Arc::clone(&started);
    let mut slot0_buf = vec![0u8; 4096];
    let t1_slot = PrewarmT1Slot {
        slot_idx: 0,
        ptr: slot0_buf.as_mut_ptr(),
        stride: slot0_buf.len(),
        pool_class: 0,
    };
    let bridge = Arc::new(PrewarmT1Bridge::new(
        1,
        8,
        1,
        vec![vec![t1_slot]],
        Some(Box::new(move |_buf, _len, _key| {
            started_cb.store(true, Ordering::Release);
            std::thread::sleep(Duration::from_millis(15));
        })),
    ));

    let pw = RamTierPrewarmer::start(
        Arc::clone(&t2),
        PrewarmConfig {
            path: Some(path.clone()),
            entries,
            use_direct_io: false,
            resume_grace_ms: 50,
            headroom_check_interval_bytes: 4096,
            t1_bridge: Some(Arc::clone(&bridge)),
            pinned_bytes: 0,
        },
    );
    while !started.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    let guard = pw.enter_foreground();
    let paused_snap = pw.stats();
    std::thread::sleep(Duration::from_millis(160));
    let paused_later = pw.stats();
    assert_eq!(paused_later.active_ms, paused_snap.active_ms);
    assert!(
        paused_later.elapsed_ms >= paused_snap.elapsed_ms.saturating_add(120),
        "paused_snap={paused_snap:?} paused_later={paused_later:?}"
    );
    drop(guard);

    pw.wait_until_done();
    let final_stats = pw.stats();
    assert_eq!(final_stats.status, PrewarmStatus::Complete);
    assert_eq!(final_stats.experts_prewarmed, 8);
    assert!(
        final_stats.active_ms < final_stats.elapsed_ms,
        "expected active_ms < elapsed_ms, got {final_stats:?}"
    );
    assert!(
        final_stats.elapsed_ms.saturating_sub(final_stats.active_ms) >= 160,
        "expected paused + grace duration excluded from active_ms, got {final_stats:?}"
    );
    drop(pw);
    drop(bridge);
    drop(slot0_buf);
    let _ = std::fs::remove_file(&path);
}
