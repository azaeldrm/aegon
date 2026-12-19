//! Replays an `AEGON_MOE_TRACE` file through the real `ExpertCache` and reports, per decoded token,
//! where each expert load would come from for different RAM sizes.
//!
//! `moe_sim <trace> <tier1_slots> <ram_slots,ram_slots,...> [lookahead 0|1]`
use aegon_core::moe_cache::*;
use std::collections::{BTreeMap, HashMap, HashSet};

/// LRU set of experts held in ordinary RAM.
struct Lru {
    cap: usize,
    clock: u64,
    at: HashMap<u64, u64>,
    order: BTreeMap<u64, u64>,
}
impl Lru {
    fn new(cap: usize) -> Self {
        Self { cap, clock: 0, at: HashMap::new(), order: BTreeMap::new() }
    }
    fn remove(&mut self, k: u64) -> bool {
        match self.at.remove(&k) {
            Some(t) => self.order.remove(&t).is_some(),
            None => false,
        }
    }
    fn insert(&mut self, k: u64) {
        self.remove(k);
        self.clock += 1;
        self.at.insert(k, self.clock);
        self.order.insert(self.clock, k);
        if self.at.len() > self.cap {
            let (_, old) = self.order.pop_first().unwrap();
            self.at.remove(&old);
        }
    }
}

#[derive(Default)]
struct Count {
    demand: u64,
    demand_cold: u64,
    demand_page: u64,
    demand_victim: u64,
    pre: u64,
    pre_page: u64,
    pre_victim: u64,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).expect("trace");
    let t1: usize = a[2].parse().unwrap();
    let lookahead = a.get(4).map(|s| s != "0").unwrap_or(true);
    for ram in a[3].split(',').map(|s| s.parse::<usize>().unwrap()) {
        let mut c = ExpertCache::new(ExpertCacheConfig::new(40, 256, 8, t1));
        let mut keys: Vec<u64> = vec![u64::MAX; t1];
        let (mut page, mut victim) = (Lru::new(ram), Lru::new(ram));
        let mut seen: HashSet<u64> = HashSet::new();
        let mut n = Count::default();
        let (mut tokens, mut lookups) = (0u64, 0u64);
        let mut plan = GroupedPlan::with_capacity(256, 1024);
        let mut base = CacheStats::default();
        // Returns (cold, found in page cache, found in victim cache) and updates both models.
        let mut load = |keys: &mut Vec<u64>, slot: usize, k: u64| {
            let cold = seen.insert(k);
            let p = page.at.contains_key(&k);
            page.insert(k);
            let v = victim.remove(k);
            let old = std::mem::replace(&mut keys[slot], k);
            if old != u64::MAX && old != k {
                victim.insert(old);
            }
            (cold, p, v)
        };
        for line in text.lines() {
            let mut it = line.split(' ');
            let kind = it.next().unwrap();
            let layer: usize = it.next().unwrap().parse().unwrap();
            let ex: Vec<u32> = it.map(|e| e.parse().unwrap()).collect();
            let key = |e: u32| ExpertKey::new(layer, e).to_u64();
            match kind {
                "P" if lookahead => {
                    if let Some(slot) = c.prefetch_reserve(layer, ex[0]) {
                        c.prefetch_complete(slot);
                        let (_, p, v) = load(&mut keys, slot, key(ex[0]));
                        if tokens > 0 {
                            n.pre += 1;
                            n.pre_page += p as u64;
                            n.pre_victim += v as u64;
                        }
                    }
                }
                "G" => {
                    let asg: Vec<ExpertAssignment> = ex
                        .iter()
                        .map(|&e| ExpertAssignment { token: 0, expert: e, weight: 0.0 })
                        .collect();
                    c.plan_grouped(layer, &asg, &mut plan).unwrap();
                    for g in plan.groups.clone() {
                        if g.status == GroupStatus::Miss {
                            load(&mut keys, g.slot, key(g.expert));
                        }
                    }
                }
                "S" => {
                    if tokens == 0 && layer == 0 {
                        base = c.stats();
                    }
                    if layer == 0 {
                        tokens += 1;
                    }
                    let mut out = vec![SlotDecision::Hit(0); ex.len()];
                    c.plan_single(layer, &ex, &mut out).unwrap();
                    lookups += ex.len() as u64;
                    for (d, &e) in out.iter().zip(&ex) {
                        if let SlotDecision::Miss(slot) = *d {
                            let (cold, p, v) = load(&mut keys, slot, key(e));
                            n.demand += 1;
                            n.demand_cold += cold as u64;
                            n.demand_page += p as u64;
                            n.demand_victim += v as u64;
                        }
                    }
                }
                _ => {}
            }
        }
        let t = tokens as f64;
        let s = c.stats();
        println!(
            "t1={t1} ram={ram:>5} la={} tok={tokens} | per token: lookups {:.0} demand-miss {:.1} (never seen {:.1}) -> flash: page-cache {:.1}, victim-tier {:.1} | prefetch loads {:.1} (used {:.1}) -> flash: page-cache {:.1}, victim-tier {:.1}",
            lookahead as u8,
            lookups as f64 / t,
            n.demand as f64 / t,
            n.demand_cold as f64 / t,
            (n.demand - n.demand_page) as f64 / t,
            (n.demand - n.demand_victim) as f64 / t,
            n.pre as f64 / t,
            (s.prefetch_hits - base.prefetch_hits) as f64 / t,
            (n.pre - n.pre_page) as f64 / t,
            (n.pre - n.pre_victim) as f64 / t,
        );
    }
}
