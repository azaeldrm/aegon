//! Long-context Paged `Q8_G32` KV Cache (3.8x smaller than F32, lazy 256-token page allocation)
//! and Qwen4 Query-Sparse Attention (QSA) Indexer for 64K–128K context within mobile RAM.

use crate::quant::{f16_to_f32, f32_to_f16};

pub const KV_PAGE_TOKENS: usize = 256;

/// One 256-token page of `Q8_G32`-quantized K & V tensors for a single layer.
/// Storage per token: `kv_dim` i8 quants + `kv_dim / 32` f16 scales = `1.0625 * kv_dim` bytes.
struct KvPage {
    k_q: Vec<i8>,
    k_sc: Vec<u16>,
    v_q: Vec<i8>,
    v_sc: Vec<u16>,
}

impl KvPage {
    fn new(kv_dim: usize) -> Self {
        let n_grp = kv_dim / 32;
        Self {
            k_q: vec![0i8; KV_PAGE_TOKENS * kv_dim],
            k_sc: vec![0u16; KV_PAGE_TOKENS * n_grp],
            v_q: vec![0i8; KV_PAGE_TOKENS * kv_dim],
            v_sc: vec![0u16; KV_PAGE_TOKENS * n_grp],
        }
    }
}

/// Lazily paged `Q8_G32` KV cache supporting 64K–128K tokens in ~700 MB total across 10 Full GQA layers,
/// while allocating only ~5 MB for short conversations!
pub struct PagedQ8KvCache {
    pub kv_dim: usize,
    pub max_ctx: usize,
    pages: Vec<Option<Box<KvPage>>>,
}

impl PagedQ8KvCache {
    pub fn new(kv_dim: usize, max_ctx: usize) -> Self {
        let num_pages = (max_ctx + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        Self {
            kv_dim,
            max_ctx,
            pages: (0..num_pages).map(|_| None).collect(),
        }
    }

    pub fn reset(&mut self) {
        // Keep allocated pages zeroed or drop excess pages above first page to reclaim RAM
        for (i, slot) in self.pages.iter_mut().enumerate() {
            if i == 0 {
                if let Some(p) = slot.as_mut() {
                    p.k_q.fill(0);
                    p.k_sc.fill(0);
                    p.v_q.fill(0);
                    p.v_sc.fill(0);
                }
            } else {
                *slot = None;
            }
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        let n_grp = self.kv_dim / 32;
        let per_page = KV_PAGE_TOKENS * (self.kv_dim + n_grp * 2) * 2;
        self.pages.iter().filter(|p| p.is_some()).count() * per_page
    }

    #[inline]
    fn quantize_vec_q8(src: &[f32], q_dst: &mut [i8], sc_dst: &mut [u16]) {
        for (g, blk) in src.chunks_exact(32).enumerate() {
            let mut amax = 0.0f32;
            for &v in blk {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let sc = if amax > 0.0 { amax * (1.0 / 127.0) } else { 0.0 };
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            sc_dst[g] = f32_to_f16(sc);
            let qd = &mut q_dst[g * 32..(g + 1) * 32];
            for i in 0..32 {
                qd[i] = (blk[i] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    /// Quantize and write K and V vectors at token position `pos`.
    pub fn write(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        let p_idx = pos / KV_PAGE_TOKENS;
        let slot = pos % KV_PAGE_TOKENS;
        let page = self.pages[p_idx].get_or_insert_with(|| Box::new(KvPage::new(self.kv_dim)));
        let d = self.kv_dim;
        let ng = d / 32;
        Self::quantize_vec_q8(k, &mut page.k_q[slot * d..(slot + 1) * d], &mut page.k_sc[slot * ng..(slot + 1) * ng]);
        Self::quantize_vec_q8(v, &mut page.v_q[slot * d..(slot + 1) * d], &mut page.v_sc[slot * ng..(slot + 1) * ng]);
    }

    /// Direct dot product of F32 query head `qh[0..hd]` against cached `Q8_G32` K head `kh` at token `pos`.
    #[inline]
    pub fn dot_k(&self, pos: usize, kh: usize, hd: usize, qh: &[f32]) -> f32 {
        let p_idx = pos / KV_PAGE_TOKENS;
        let slot = pos % KV_PAGE_TOKENS;
        let Some(page) = self.pages[p_idx].as_deref() else {
            return 0.0;
        };
        let d = self.kv_dim;
        let ng_tok = d / 32;
        let q_off = slot * d + kh * hd;
        let s_off = slot * ng_tok + (kh * hd) / 32;
        let kq = &page.k_q[q_off..q_off + hd];
        let ks = &page.k_sc[s_off..s_off + hd / 32];
        let mut acc = 0.0f32;
        for g in 0..(hd / 32) {
            let sc = f16_to_f32(ks[g]);
            let qb = &qh[g * 32..(g + 1) * 32];
            let kb = &kq[g * 32..(g + 1) * 32];
            let mut sum = 0.0f32;
            for i in 0..32 {
                sum += qb[i] * (kb[i] as f32);
            }
            acc += sum * sc;
        }
        acc
    }

    /// Accumulate `weight * V[pos, kh]` directly into `out[0..hd]` without allocating.
    #[inline]
    pub fn accum_v(&self, pos: usize, kh: usize, hd: usize, weight: f32, out: &mut [f32]) {
        let p_idx = pos / KV_PAGE_TOKENS;
        let slot = pos % KV_PAGE_TOKENS;
        let Some(page) = self.pages[p_idx].as_deref() else {
            return;
        };
        let d = self.kv_dim;
        let ng_tok = d / 32;
        let q_off = slot * d + kh * hd;
        let s_off = slot * ng_tok + (kh * hd) / 32;
        let vq = &page.v_q[q_off..q_off + hd];
        let vs = &page.v_sc[s_off..s_off + hd / 32];
        for g in 0..(hd / 32) {
            let w_sc = weight * f16_to_f32(vs[g]);
            let vb = &vq[g * 32..(g + 1) * 32];
            let od = &mut out[g * 32..(g + 1) * 32];
            for i in 0..32 {
                od[i] += w_sc * (vb[i] as f32);
            }
        }
    }
}

/// Qwen4 Query-Sparse Attention (QSA) Indexer state for one Full Attention layer.
/// Compresses every `compress_ratio` (4) raw indexer keys into 1 normalized, RoPE'd group key;
/// when `seq_len > budget (2048)`, selects Top-`budget / compress_ratio` (512) groups + tail!
pub struct QsaIndexerState {
    pub head_dim: usize,       // 128
    pub n_heads: usize,        // 4
    pub compress_ratio: usize, // 4
    pub budget: usize,         // 2048
    /// Unfinished tail buffer: holds `0..compress_ratio` raw K vectors (`[compress_ratio * head_dim]`).
    tail_k: Vec<f32>,
    tail_len: usize,
    tail_start_pos: usize,
    /// Completed compressed group keys `[num_groups * head_dim]` (after mean -> k_norm -> RoPE at group_start_pos).
    pub compressed_k: Vec<f32>,
    pub num_groups: usize,
}

impl QsaIndexerState {
    pub fn new(n_heads: usize, head_dim: usize, compress_ratio: usize, budget: usize) -> Self {
        Self {
            head_dim,
            n_heads,
            compress_ratio: compress_ratio.max(1),
            budget,
            tail_k: vec![0.0f32; compress_ratio.max(1) * head_dim],
            tail_len: 0,
            tail_start_pos: 0,
            compressed_k: Vec::new(),
            num_groups: 0,
        }
    }

    pub fn reset(&mut self) {
        self.tail_k.fill(0.0);
        self.tail_len = 0;
        self.tail_start_pos = 0;
        self.compressed_k.clear();
        self.num_groups = 0;
    }

    /// Push the current token's raw indexer key `k_raw[0..head_dim]` at `pos`.
    /// When `compress_ratio` keys accumulate, compresses via `mean -> RMSNorm(k_norm) -> RoPE(start_pos)`.
    pub fn push_key(
        &mut self,
        pos: usize,
        k_raw: &[f32],
        k_norm: &[f32],
        rotary_dim: usize,
        inv_freq: &[f32],
        eps: f32,
    ) {
        if self.tail_len == 0 {
            self.tail_start_pos = pos;
        }
        let d = self.head_dim;
        self.tail_k[self.tail_len * d..(self.tail_len + 1) * d].copy_from_slice(&k_raw[..d]);
        self.tail_len += 1;

        if self.tail_len == self.compress_ratio {
            let inv_g = 1.0 / (self.compress_ratio as f32);
            let mut mean = vec![0.0f32; d];
            for t in 0..self.compress_ratio {
                let s = &self.tail_k[t * d..(t + 1) * d];
                for i in 0..d {
                    mean[i] += s[i] * inv_g;
                }
            }
            // RMSNorm
            let sq: f32 = mean.iter().map(|&x| x * x).sum();
            let inv_rms = 1.0 / (sq / (d as f32) + eps).sqrt();
            for i in 0..d {
                mean[i] = mean[i] * inv_rms * k_norm[i];
            }
            // Partial half-split RoPE at group_start_pos
            let half = rotary_dim / 2;
            let p_f = self.tail_start_pos as f32;
            for i in 0..half {
                let ang = p_f * inv_freq[i];
                let c = ang.cos();
                let sn = ang.sin();
                let x0 = mean[i];
                let x1 = mean[i + half];
                mean[i] = x0 * c - x1 * sn;
                mean[i + half] = x1 * c + x0 * sn;
            }
            self.compressed_k.extend_from_slice(&mean);
            self.num_groups += 1;
            self.tail_len = 0;
        }
    }

    /// Select causal token positions to attend to for `seq_len = pos + 1`.
    /// - If `seq_len <= budget`, fills `out_indices` with `0..seq_len` (100% dense exact).
    /// - If `seq_len > budget`, scores all `num_groups` compressed keys using normalized+RoPE'd
    ///   `q_idx[n_heads * head_dim]`, picks Top-`budget / compress_ratio` groups + incomplete tail!
    pub fn select_indices(&self, seq_len: usize, q_idx: &[f32], out_indices: &mut Vec<usize>) {
        out_indices.clear();
        if seq_len <= self.budget {
            out_indices.extend(0..seq_len);
            return;
        }
        let d = self.head_dim;
        let nh = self.n_heads;
        let scale = 1.0 / (d as f32).sqrt();
        let group_budget = (self.budget / self.compress_ratio).min(self.num_groups);

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(self.num_groups);
        for g in 0..self.num_groups {
            let kg = &self.compressed_k[g * d..(g + 1) * d];
            let mut score = 0.0f32;
            for h in 0..nh {
                let qh = &q_idx[h * d..(h + 1) * d];
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += qh[i] * kg[i];
                }
                if dot > 0.0 {
                    score += dot;
                }
            }
            scored.push((g, score * scale));
        }

        // Partial sort for top `group_budget` highest-scoring compressed groups
        if group_budget < scored.len() {
            scored.select_nth_unstable_by(group_budget, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            scored.truncate(group_budget);
        }
        scored.sort_unstable_by_key(|&(g, _)| g);

        for (g, _) in scored {
            let base = g * self.compress_ratio;
            for off in 0..self.compress_ratio {
                let tok = base + off;
                if tok < seq_len {
                    out_indices.push(tok);
                }
            }
        }
        // Always include the incomplete current tail group!
        let tail_start = self.num_groups * self.compress_ratio;
        for tok in tail_start..seq_len {
            out_indices.push(tok);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_q8_kv_accuracy_and_lazy_growth() {
        let hd = 256usize;
        let kv_dim = 512usize;
        let mut cache = PagedQ8KvCache::new(kv_dim, 65536);
        assert_eq!(cache.allocated_bytes(), 0);

        let k: Vec<f32> = (0..kv_dim).map(|i| ((i as f32) * 0.037).sin()).collect();
        let v: Vec<f32> = (0..kv_dim).map(|i| ((i as f32) * 0.023).cos()).collect();
        let q: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.019).sin()).collect();

        cache.write(0, &k, &v);
        cache.write(1024, &k, &v); // allocates only pages 0 and 4!
        assert!(cache.allocated_bytes() < 600_000);

        let ref_dot: f32 = (0..hd).map(|i| q[i] * k[hd + i]).sum();
        let q8_dot = cache.dot_k(1024, 1, hd, &q);
        assert!((ref_dot - q8_dot).abs() < 0.08, "ref={ref_dot} q8={q8_dot}");

        let mut out = vec![0.0f32; hd];
        cache.accum_v(1024, 1, hd, 0.5, &mut out);
        let max_v_err = (0..hd)
            .map(|i| (out[i] - 0.5 * v[hd + i]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_v_err < 0.01, "max_v_err={max_v_err}");
    }

    #[test]
    fn qsa_indexer_compress_and_topk() {
        let mut idx = QsaIndexerState::new(4, 128, 4, 8); // tiny budget=8 (2 groups) for unit test
        let k_norm = vec![1.0f32; 128];
        let inv_freq: Vec<f32> = (0..32).map(|k| 1.0 / 10_000_000.0f32.powf((2 * k) as f32 / 64.0)).collect();

        // Push 14 tokens -> 3 complete groups (0..4, 4..8, 8..12) + 2 tail tokens (12, 13)
        for pos in 0..14 {
            let mut k = vec![0.01f32; 128];
            if pos >= 4 && pos < 8 {
                k[64] = 5.0; // group 1 strong signal in NoPE dim 64
            }
            if pos >= 8 && pos < 12 {
                k[65] = 4.0; // group 2 second strongest
            }
            idx.push_key(pos, &k, &k_norm, 64, &inv_freq, 1e-6);
        }
        assert_eq!(idx.num_groups, 3);
        let mut q = vec![0.0f32; 4 * 128];
        for h in 0..4 {
            q[h * 128 + 64] = 1.0;
            q[h * 128 + 65] = 1.0;
        }
        let mut sel = Vec::new();
        idx.select_indices(14, &q, &mut sel);
        // Should pick groups 1 (4..8) and 2 (8..12) + tail (12, 13), skipping group 0 (0..4)!
        assert_eq!(sel, vec![4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
    }
}
