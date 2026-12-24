//! Q8 K/V attention dispatch, soft cap and argmax.

use super::*;

pub const ATTN_Q8_SPLIT_MIN: u32 = 64;
pub const ATTN_Q8_MAX_SPLIT: u32 = 16;
pub const ATTN_Q8_HEADS_PER_WG: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnQ8Config {
    pub use_old: bool,
    pub split_min: u32,
    pub max_split: u32,
    pub heads_per_wg: u32,
}

impl AttnQ8Config {
    pub fn from_env() -> Result<Self, String> {
        let use_old = match std::env::var("AEGON_VK_ATTN") {
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "old" => true,
                "new" | "" => false,
                other => return Err(format!("invalid AEGON_VK_ATTN={other:?} (expected old|new)")),
            },
            Err(_) => false,
        };
        Ok(Self {
            use_old,
            split_min: ATTN_Q8_SPLIT_MIN,
            max_split: ATTN_Q8_MAX_SPLIT,
            heads_per_wg: ATTN_Q8_HEADS_PER_WG,
        })
    }
}

#[inline]
pub fn attn_q8_splits(n: u32, split_min: u32, max_split: u32) -> u32 {
    let n_blocks = (n + 63) >> 6;
    if n <= split_min || max_split <= 1 || n_blocks <= 1 {
        1
    } else {
        max_split.min(n_blocks)
    }
}

#[inline]
pub fn attn_q8_spec_gh(g: u32, heads_per_wg: u32) -> (usize, u32) {
    // Never 8: on Adreno 750 that variant gives wrong sums and is 2x slower.
    let target = g.min(heads_per_wg.clamp(1, 4));
    if target <= 1 {
        (0, 1)
    } else if target <= 2 {
        (1, 2)
    } else {
        (2, 4)
    }
}

#[inline]
pub fn attn_q8_spec_hd(hd: u32) -> Option<usize> {
    match hd {
        64 => Some(0),
        128 => Some(1),
        256 => Some(2),
        512 => Some(3),
        _ => None,
    }
}

impl VkContext {
    /// Shared split-K attention scratch buffer (~4 MiB) owned by `VkContext`.
    #[inline]
    pub fn attn_scratch_buf(&self) -> &VkBuf {
        &self.attn_scratch_buf
    }

    /// Dispatch Q8_G32 attention with device policy (`AEGON_VK_ATTN`, split/head settings)
    /// and optional per-call split cap (e.g. `Some(1)` for prefill batches).
    pub fn dispatch_attn_q8(
        &self,
        q_buf: &VkBuf,
        kv_buf: &VkBuf,
        gate_buf: &VkBuf,
        out_buf: &VkBuf,
        pc: &crate::ops::AttnQ8Push,
        batch: u32,
        max_split_cap: Option<u32>,
    ) -> Result<(), String> {
        let mut cfg = self.attn_cfg;
        if let Some(cap) = max_split_cap {
            cfg.max_split = cfg.max_split.min(cap).max(1);
        }
        self.dispatch_attn_q8_with(q_buf, kv_buf, gate_buf, out_buf, pc, batch, cfg)
    }

    /// Dispatch Q8_G32 attention with an explicit `AttnQ8Config` (used by tests & benchmarks).
    pub fn dispatch_attn_q8_with(
        &self,
        q_buf: &VkBuf,
        kv_buf: &VkBuf,
        gate_buf: &VkBuf,
        out_buf: &VkBuf,
        pc: &crate::ops::AttnQ8Push,
        batch: u32,
        cfg: AttnQ8Config,
    ) -> Result<(), String> {
        if batch == 0 || pc.n_heads == 0 {
            return Ok(());
        }
        let hd_idx = attn_q8_spec_hd(pc.hd);
        if cfg.use_old || hd_idx.is_none() || pc.n_kv == 0 || (pc.n_heads % pc.n_kv) != 0 {
            return self.dispatch(
                &self.p_attn_q8_old,
                &[q_buf, kv_buf, gate_buf, out_buf],
                pc,
                pc.n_heads,
                batch,
                1,
            );
        }
        let hd_idx = hd_idx.unwrap();
        let max_split = cfg.max_split.clamp(1, 32);
        let g = pc.n_heads / pc.n_kv;
        let (gh_idx, spec_gh) = attn_q8_spec_gh(g, cfg.heads_per_wg);
        let n_hg = (g + spec_gh - 1) / spec_gh;
        let pipe = &self.p_attn_q8_new[gh_idx][hd_idx];

        let mut dispatch_s = 1u32;
        if max_split > 1 {
            let win = if pc.is_sliding == 1 { pc.kv_cap } else { pc.is_sliding };
            for tok in 0..batch {
                let p_cur = pc.start_pos + pc.seq_len - 1 + tok;
                let cur_start = if win != 0 && (p_cur + 1) > win {
                    (p_cur + 1) - win
                } else {
                    pc.start_pos
                };
                let n = (p_cur + 1) - cur_start;
                let s = attn_q8_splits(n, cfg.split_min, max_split);
                if s > dispatch_s {
                    dispatch_s = s;
                }
            }
        }

        if dispatch_s == 1 {
            let new_pc = crate::ops::AttnQ8NewPush {
                n_heads: pc.n_heads,
                n_kv: pc.n_kv,
                hd: pc.hd,
                kv_stride: pc.kv_stride,
                kv_cap: pc.kv_cap,
                is_sliding: pc.is_sliding,
                start_pos: pc.start_pos,
                seq_len: pc.seq_len,
                q_off: pc.q_off,
                k_q8_off: pc.k_q8_off,
                k_sc_off: pc.k_sc_off,
                v_q8_off: pc.v_q8_off,
                v_sc_off: pc.v_sc_off,
                gate_off: pc.gate_off,
                out_off: pc.out_off,
                scale: pc.scale,
                split_min: cfg.split_min,
                max_split,
                scratch_s_stride: 1,
                n_hg,
            };
            return self.dispatch(
                pipe,
                &[q_buf, kv_buf, kv_buf, gate_buf, out_buf, &self.attn_scratch_buf],
                &new_pc,
                pc.n_kv * n_hg,
                batch,
                1,
            );
        }

        let rec_floats = (pc.hd as usize) + 4;
        let per_tok_floats = (pc.n_heads as usize) * (dispatch_s as usize) * rec_floats;
        let scratch_floats = self.attn_scratch_buf.size / 4;
        if per_tok_floats > scratch_floats {
            return Err(format!(
                "attn_scratch_buf too small: need {} bytes for 1 token (n_heads={}, S={}, hd={}), have {} bytes",
                per_tok_floats * 4,
                pc.n_heads,
                dispatch_s,
                pc.hd,
                self.attn_scratch_buf.size
            ));
        }
        let max_sub_b = (scratch_floats / per_tok_floats).min(batch as usize) as u32;
        let q_tok_f32 = pc.n_heads * pc.hd;
        let win = if pc.is_sliding == 1 { pc.kv_cap } else { pc.is_sliding };
        let mut tok_off = 0u32;
        while tok_off < batch {
            if tok_off > 0 {
                self.barrier();
            }
            let sub_b = (batch - tok_off).min(max_sub_b);
            let sub_seq_len = pc.seq_len + tok_off;
            let sub_q_off = pc.q_off + tok_off * q_tok_f32;
            let sub_out_off = pc.out_off + tok_off * q_tok_f32;
            let sub_gate_off = if pc.gate_off != u32::MAX {
                pc.gate_off + tok_off * q_tok_f32
            } else {
                u32::MAX
            };
            let mut sub_s = 1u32;
            for t in 0..sub_b {
                let p_cur = pc.start_pos + sub_seq_len - 1 + t;
                let cur_start = if win != 0 && (p_cur + 1) > win {
                    (p_cur + 1) - win
                } else {
                    pc.start_pos
                };
                let n = (p_cur + 1) - cur_start;
                let s = attn_q8_splits(n, cfg.split_min, max_split);
                if s > sub_s {
                    sub_s = s;
                }
            }
            let new_pc = crate::ops::AttnQ8NewPush {
                n_heads: pc.n_heads,
                n_kv: pc.n_kv,
                hd: pc.hd,
                kv_stride: pc.kv_stride,
                kv_cap: pc.kv_cap,
                is_sliding: pc.is_sliding,
                start_pos: pc.start_pos,
                seq_len: sub_seq_len,
                q_off: sub_q_off,
                k_q8_off: pc.k_q8_off,
                k_sc_off: pc.k_sc_off,
                v_q8_off: pc.v_q8_off,
                v_sc_off: pc.v_sc_off,
                gate_off: sub_gate_off,
                out_off: sub_out_off,
                scale: pc.scale,
                split_min: cfg.split_min,
                max_split,
                scratch_s_stride: sub_s,
                n_hg,
            };
            self.dispatch(
                pipe,
                &[q_buf, kv_buf, kv_buf, gate_buf, out_buf, &self.attn_scratch_buf],
                &new_pc,
                pc.n_kv * n_hg,
                sub_b,
                sub_s,
            )?;
            if sub_s > 1 {
                self.barrier();
                let comb_pc = crate::ops::AttnQ8CombinePush {
                    n_heads: pc.n_heads,
                    hd: pc.hd,
                    kv_cap: pc.kv_cap,
                    is_sliding: pc.is_sliding,
                    start_pos: pc.start_pos,
                    seq_len: sub_seq_len,
                    gate_off: sub_gate_off,
                    out_off: sub_out_off,
                    split_min: cfg.split_min,
                    max_split,
                    scratch_s_stride: sub_s,
                };
                self.dispatch(
                    &self.p_attn_q8_combine,
                    &[&self.attn_scratch_buf, gate_buf, out_buf],
                    &comb_pc,
                    pc.n_heads,
                    sub_b,
                    1,
                )?;
            }
            tok_off += sub_b;
        }
        Ok(())
    }

    /// Dispatch GPU softcap (`tanh(clamp(v * inv_cap, -20, 20)) * cap`), in-place or out-of-place.
    pub fn cmd_softcap(
        &self,
        in_buf: &VkBuf,
        out_buf: &VkBuf,
        in_off: u32,
        out_off: u32,
        count: u32,
        cap: f32,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
        self.dispatch(
            &self.p_softcap,
            &[in_buf, out_buf],
            &crate::ops::SoftcapPush { count, in_off, out_off, cap, inv_cap },
            (count + 255) / 256,
            1,
            1,
        )
    }

    /// Dispatch 2-stage GPU ArgMax with exact first-index-wins tie-breaking and optional softcapping.
    /// `part_val_buf` and `part_idx_buf` must hold at least `batch * 256` floats/u32s.
    /// Writes `batch` winning u32 token IDs to `out_ids_buf[out_u32_off .. out_u32_off + batch]`.
    pub fn cmd_argmax(
        &self,
        logits_buf: &VkBuf,
        part_val_buf: &VkBuf,
        part_idx_buf: &VkBuf,
        out_ids_buf: &VkBuf,
        in_off: u32,
        vocab_size: u32,
        row_stride: u32,
        batch: u32,
        out_u32_off: u32,
        cap: f32,
    ) -> Result<(), String> {
        let num_blocks = ((vocab_size + 255) / 256).clamp(1, 256);
        let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
        self.dispatch(
            &self.p_argmax_s1,
            &[logits_buf, part_val_buf, part_idx_buf],
            &crate::ops::ArgmaxS1Push {
                vocab_size,
                in_off,
                row_stride,
                num_blocks,
                cap,
                inv_cap,
            },
            num_blocks,
            batch,
            1,
        )?;
        self.barrier();
        self.dispatch(
            &self.p_argmax_s2,
            &[part_val_buf, part_idx_buf, out_ids_buf],
            &crate::ops::ArgmaxS2Push { num_blocks, out_u32_off },
            1,
            batch,
            1,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attn_q8_spec_gh_never_selects_8_and_fits_pipeline_table() {
        for g in [0u32, 1, 2, 3, 4, 5, 6, 8, 12, 16, 32, u32::MAX] {
            for hpw in [0u32, 1, 2, 3, 4, 8, 16, u32::MAX] {
                let (row, spec_gh) = attn_q8_spec_gh(g, hpw);
                assert!(row < 3, "row {row} out of bounds for p_attn_q8_new[3][4]");
                assert!(
                    matches!(spec_gh, 1 | 2 | 4),
                    "spec_gh must be 1, 2, or 4 (never 8 on Adreno 750), got {spec_gh} for g={g}, hpw={hpw}"
                );
                assert_eq!(spec_gh, [1, 2, 4][row]);
            }
        }
    }

    #[test]
    fn attn_q8_spec_hd_and_splits_respect_scratch_limits() {
        for &(hd, expected_col) in &[(64u32, 0usize), (128, 1), (256, 2), (512, 3)] {
            assert_eq!(attn_q8_spec_hd(hd), Some(expected_col));
        }
        for bad_hd in [0u32, 32, 96, 192, 1024] {
            assert_eq!(attn_q8_spec_hd(bad_hd), None);
        }
        for n in [0u32, 1, 63, 64, 65, 128, 512, 2048, 65536] {
            let s = attn_q8_splits(n, ATTN_Q8_SPLIT_MIN, ATTN_Q8_MAX_SPLIT);
            assert!(
                (1..=ATTN_Q8_MAX_SPLIT).contains(&s),
                "split count {s} exceeds ATTN_Q8_MAX_SPLIT={ATTN_Q8_MAX_SPLIT} for n={n}"
            );
        }
    }
}
