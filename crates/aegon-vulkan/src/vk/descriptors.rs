//! Descriptor set cache.

use super::*;

pub(super) const DESC_CACHE_MAX_SETS: usize = 2048;

#[derive(Default)]
pub(super) struct FastU64Hasher(u64);

impl std::hash::Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for chunk in bytes.chunks_exact(8) {
            let v = u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            h = (h.rotate_left(5) ^ v).wrapping_mul(0x517cc1b727220a95);
        }
        for &b in bytes.chunks_exact(8).remainder() {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517cc1b727220a95);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.0 = (self.0.rotate_left(5) ^ (v as u64)).wrapping_mul(0x517cc1b727220a95);
    }
}

pub(super) type FastMap<K, V> =
    std::collections::HashMap<K, V, std::hash::BuildHasherDefault<FastU64Hasher>>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct DescCacheKey {
    pub(super) dsl: VkDescriptorSetLayout,
    pub(super) n_bufs: u8,
    pub(super) bufs: [VkBuffer; 8],
}

impl std::hash::Hash for DescCacheKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.dsl);
        state.write_u8(self.n_bufs);
        for &b in &self.bufs[..self.n_bufs as usize] {
            state.write_u64(b);
        }
    }
}

#[derive(Default)]
pub(super) struct DescCacheState {
    pub(super) entries: FastMap<DescCacheKey, VkDescriptorSet>,
    pub(super) buf_refs: FastMap<VkBuffer, Vec<DescCacheKey>>,
    pub(super) dsl_refs: FastMap<VkDescriptorSetLayout, Vec<DescCacheKey>>,
    pub(super) last_pipeline: VkPipeline,
    pub(super) last_desc_layout: VkPipelineLayout,
    pub(super) last_desc_set: VkDescriptorSet,
    pub(super) transient_desc_used: bool,
    pub(super) hits: u64,
    pub(super) misses: u64,
    evictions: u64,
}

impl VkContext {
    /// Descriptor-set cache counters `(hits, misses, evictions, live_entries)`.
    pub fn desc_cache_stats(&self) -> (u64, u64, u64, usize) {
        let st = self.desc_cache.lock().unwrap();
        (st.hits, st.misses, st.evictions, st.entries.len())
    }

    pub(super) fn invalidate_desc_cache_buffer(&self, buffer: VkBuffer) {
        if buffer == 0 {
            return;
        }
        let to_free: Vec<VkDescriptorSet> = {
            let mut st = self.desc_cache.lock().unwrap();
            let Some(keys) = st.buf_refs.remove(&buffer) else {
                return;
            };
            let mut freed = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(ds) = st.entries.remove(&k) {
                    freed.push(ds);
                    if st.last_desc_set == ds {
                        st.last_desc_set = 0;
                        st.last_desc_layout = 0;
                    }
                    if let Some(v) = st.dsl_refs.get_mut(&k.dsl) {
                        v.retain(|x| x != &k);
                        if v.is_empty() {
                            st.dsl_refs.remove(&k.dsl);
                        }
                    }
                    for &other_b in &k.bufs[..k.n_bufs as usize] {
                        if other_b != buffer {
                            if let Some(v) = st.buf_refs.get_mut(&other_b) {
                                v.retain(|x| x != &k);
                                if v.is_empty() {
                                    st.buf_refs.remove(&other_b);
                                }
                            }
                        }
                    }
                }
            }
            st.evictions += freed.len() as u64;
            freed
        };
        if !to_free.is_empty() {
            unsafe {
                let _ = (self.free_desc_sets)(
                    self.device,
                    self.cache_desc_pool,
                    to_free.len() as u32,
                    to_free.as_ptr(),
                );
            }
        }
    }

    pub(super) fn invalidate_desc_cache_pipeline(&self, pipe: &VkPipelineObj) {
        let to_free: Vec<VkDescriptorSet> = {
            let mut st = self.desc_cache.lock().unwrap();
            if st.last_pipeline == pipe.pipeline {
                st.last_pipeline = 0;
            }
            if !pipe.owns_layout {
                return;
            }
            if st.last_desc_layout == pipe.layout {
                st.last_desc_layout = 0;
                st.last_desc_set = 0;
            }
            let Some(keys) = st.dsl_refs.remove(&pipe.dsl) else {
                return;
            };
            let mut freed = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(ds) = st.entries.remove(&k) {
                    freed.push(ds);
                    if st.last_desc_set == ds {
                        st.last_desc_set = 0;
                        st.last_desc_layout = 0;
                    }
                    for &b in &k.bufs[..k.n_bufs as usize] {
                        if let Some(v) = st.buf_refs.get_mut(&b) {
                            v.retain(|x| x != &k);
                            if v.is_empty() {
                                st.buf_refs.remove(&b);
                            }
                        }
                    }
                }
            }
            st.evictions += freed.len() as u64;
            freed
        };
        if !to_free.is_empty() {
            unsafe {
                let _ = (self.free_desc_sets)(
                    self.device,
                    self.cache_desc_pool,
                    to_free.len() as u32,
                    to_free.as_ptr(),
                );
            }
        }
    }
}
