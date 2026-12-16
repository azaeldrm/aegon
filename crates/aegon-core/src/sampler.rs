//! Token sampler (greedy argmax, temperature, top-k, top-p nucleus) with xorshift64*.

pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    rng_state: u64,
}

impl Sampler {
    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_k,
            top_p,
            rng_state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (bits as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as u32;
        }

        let inv_t = 1.0 / self.temperature;
        let mut cands: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v * inv_t))
            .collect();

        let k = if self.top_k > 0 && self.top_k < cands.len() {
            self.top_k
        } else {
            cands.len().min(256)
        };
        cands.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        cands.truncate(k);
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_v = cands[0].1;
        let mut sum = 0.0f32;
        for (_, v) in &mut cands {
            *v = (*v - max_v).exp();
            sum += *v;
        }
        let inv_sum = 1.0 / sum;
        for (_, v) in &mut cands {
            *v *= inv_sum;
        }

        // Top-p cutoff
        let mut cut = cands.len();
        if self.top_p > 0.0 && self.top_p < 1.0 {
            let mut cum = 0.0f32;
            for (i, &(_, p)) in cands.iter().enumerate() {
                cum += p;
                if cum >= self.top_p {
                    cut = i + 1;
                    break;
                }
            }
        }
        cands.truncate(cut);
        let renorm: f32 = cands.iter().map(|&(_, p)| p).sum();
        let r = self.next_f32() * renorm;
        let mut acc = 0.0f32;
        for &(id, p) in &cands {
            acc += p;
            if r <= acc {
                return id;
            }
        }
        cands[0].0
    }
}
