use super::*;

pub fn gptq_quantize_q2(
    w: &mut [f32],
    rows: usize,
    cols: usize,
    hinv_u: &[f32],
    use_g64: bool,
    dst: &mut [u8],
    sc_off: usize,
    mut w_deq_out: Option<&mut [f32]>,
) {
    let group_size = if use_g64 { 64 } else { 32 };
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(hinv_u.len(), cols * cols);
    debug_assert_eq!(cols % group_size, 0);
    if let Some(ref wd) = w_deq_out {
        debug_assert_eq!(wd.len(), rows * cols);
    }

    dst.fill(0);
    let n_groups = cols / group_size;
    let q_stride = cols / 4;
    let s_stride = n_groups * 2;
    let quarter = group_size / 4;
    let (qs_all, sc_rest) = dst.split_at_mut(sc_off);

    const _: () = assert!(
        GPTQ_BLOCK_SIZE > 0 && GPTQ_BLOCK_SIZE.is_multiple_of(64),
        "GPTQ_BLOCK_SIZE must be a non-zero multiple of 64 for Q2_G64 and Q2_G32 column blocks"
    );
    let block_size = GPTQ_BLOCK_SIZE;
    debug_assert_eq!(block_size % group_size, 0);
    let mut err_buf = vec![0.0f32; rows * block_size];
    let mut cur_sc_f = vec![0.0f32; rows];
    let mut cur_inv_s = vec![0.0f32; rows];
    let mut u_panel = Vec::new();

    for i1 in (0..cols).step_by(block_size) {
        let i2 = (i1 + block_size).min(cols);
        let count = i2 - i1;

        for i in 0..count {
            let col = i1 + i;
            if col % group_size == 0 {
                let g = col / group_size;
                for r in 0..rows {
                    let blk = &w[r * cols + col..r * cols + col + group_size];
                    let (h, s) = find_q2_mse_scale(blk);
                    cur_sc_f[r] = s;
                    cur_inv_s[r] = if s > 0.0 { 1.0 / s } else { 0.0 };
                    let sd = &mut sc_rest[r * s_stride + g * 2..r * s_stride + g * 2 + 2];
                    sd.copy_from_slice(&h.to_le_bytes());
                }
            }

            let g = col / group_size;
            let within = col % group_size;
            let q_sub = within / quarter;
            let j = within % quarter;
            let byte_off = g * quarter + j;
            let shift = (q_sub * 2) as u8;

            let d = hinv_u[col * cols + col];
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let u_row_rem = &hinv_u[col * cols + (col + 1)..col * cols + i2];
            let rem_len = i2 - (col + 1);

            for r in 0..rows {
                let w_val = w[r * cols + col];
                let s = cur_sc_f[r];
                let (u2, q_val) = if s <= 0.0 {
                    (0u8, 0.0f32)
                } else {
                    let u = (w_val * cur_inv_s[r] + 1.5).round().clamp(0.0, 3.0) as u8;
                    (u, (u as f32 - 1.5) * s)
                };
                qs_all[r * q_stride + byte_off] |= u2 << shift;
                if let Some(ref mut wd) = w_deq_out {
                    wd[r * cols + col] = q_val;
                }
                let e = (w_val - q_val) * inv_d;
                err_buf[r * count + i] = e;
                let w_rem = &mut w[r * cols + (col + 1)..r * cols + i2];
                for k in 0..rem_len {
                    w_rem[k] -= e * u_row_rem[k];
                }
            }
        }

        let rem_cols = cols - i2;
        if rem_cols > 0 {
            u_panel.resize(count * rem_cols, 0.0);
            for i in 0..count {
                let src = &hinv_u[(i1 + i) * cols + i2..(i1 + i) * cols + cols];
                u_panel[i * rem_cols..(i + 1) * rem_cols].copy_from_slice(src);
            }
            sgemm_sub_strided(
                &mut w[i2..],
                cols,
                &err_buf[..rows * count],
                count,
                &u_panel[..count * rem_cols],
                rem_cols,
                rows,
                rem_cols,
                count,
            );
        }
    }
}

pub fn gptq_quantize_q3_g32(
    w: &mut [f32],
    rows: usize,
    cols: usize,
    hinv_u: &[f32],
    dst: &mut [u8],
    hi1_off: usize,
    sc_off: usize,
    mut w_deq_out: Option<&mut [f32]>,
) {
    const GROUP_SIZE: usize = 32;
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(hinv_u.len(), cols * cols);
    debug_assert_eq!(cols % GROUP_SIZE, 0);
    if let Some(ref wd) = w_deq_out {
        debug_assert_eq!(wd.len(), rows * cols);
    }

    dst.fill(0);
    let n_groups = cols / GROUP_SIZE;
    let lo2_stride = cols / 4;
    let hi1_stride = cols / 8;
    let s_stride = n_groups * 2;
    let (lo2_all, rest1) = dst.split_at_mut(hi1_off);
    let (hi1_all, sc_rest) = rest1.split_at_mut(sc_off - hi1_off);

    let block_size = GPTQ_BLOCK_SIZE;
    debug_assert_eq!(block_size % GROUP_SIZE, 0);
    let mut err_buf = vec![0.0f32; rows * block_size];
    let mut cur_sc_f = vec![0.0f32; rows];
    let mut cur_inv_s = vec![0.0f32; rows];
    let mut u_panel = Vec::new();

    for i1 in (0..cols).step_by(block_size) {
        let i2 = (i1 + block_size).min(cols);
        let count = i2 - i1;

        for i in 0..count {
            let col = i1 + i;
            if col % GROUP_SIZE == 0 {
                let g = col / GROUP_SIZE;
                for r in 0..rows {
                    let blk = &w[r * cols + col..r * cols + col + GROUP_SIZE];
                    let (h, s) = find_q3_mse_scale(blk);
                    cur_sc_f[r] = s;
                    cur_inv_s[r] = if s > 0.0 { 1.0 / s } else { 0.0 };
                    let sd = &mut sc_rest[r * s_stride + g * 2..r * s_stride + g * 2 + 2];
                    sd.copy_from_slice(&h.to_le_bytes());
                }
            }

            let g = col / GROUP_SIZE;
            let within = col % GROUP_SIZE;
            let q_sub = within / 8;
            let j = within % 8;
            let lo2_byte_off = g * 8 + j;
            let lo2_shift = (q_sub * 2) as u8;
            let hi1_byte_off = g * 4 + (j / 2);
            let hi1_shift = ((j & 1) * 4 + q_sub) as u8;

            let d = hinv_u[col * cols + col];
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let u_row_rem = &hinv_u[col * cols + (col + 1)..col * cols + i2];
            let rem_len = i2 - (col + 1);

            for r in 0..rows {
                let w_val = w[r * cols + col];
                let s = cur_sc_f[r];
                let (u3, q_val) = if s <= 0.0 {
                    (0u8, 0.0f32)
                } else {
                    let u = (w_val * cur_inv_s[r] + 3.5).round().clamp(0.0, 7.0) as u8;
                    (u, (u as f32 - 3.5) * s)
                };
                lo2_all[r * lo2_stride + lo2_byte_off] |= (u3 & 3) << lo2_shift;
                if (u3 & 4) != 0 {
                    hi1_all[r * hi1_stride + hi1_byte_off] |= 1u8 << hi1_shift;
                }
                if let Some(ref mut wd) = w_deq_out {
                    wd[r * cols + col] = q_val;
                }
                let e = (w_val - q_val) * inv_d;
                err_buf[r * count + i] = e;
                let w_rem = &mut w[r * cols + (col + 1)..r * cols + i2];
                for k in 0..rem_len {
                    w_rem[k] -= e * u_row_rem[k];
                }
            }
        }

        let rem_cols = cols - i2;
        if rem_cols > 0 {
            u_panel.resize(count * rem_cols, 0.0);
            for i in 0..count {
                let src = &hinv_u[(i1 + i) * cols + i2..(i1 + i) * cols + cols];
                u_panel[i * rem_cols..(i + 1) * rem_cols].copy_from_slice(src);
            }
            sgemm_sub_strided(
                &mut w[i2..],
                cols,
                &err_buf[..rows * count],
                count,
                &u_panel[..count * rem_cols],
                rem_cols,
                rows,
                rem_cols,
                count,
            );
        }
    }
}

#[inline]
fn find_q4_mse_scale(blk: &[f32]) -> (u16, f32) {
    debug_assert_eq!(blk.len(), 32);
    let mut amax = 0.0f32;
    for &v in blk {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        return (0, 0.0);
    }
    let base_s = amax / 7.0;
    let mut best_h = f32_to_f16(base_s);
    let mut best_s = f16_to_f32(best_h);
    let mut best_err = f32::INFINITY;
    for cand in (13..=21).map(|k| (k as f32 * 0.05) * base_s).chain([amax / 8.0]) {
        let h = f32_to_f16(cand);
        let s = f16_to_f32(h);
        if s <= 0.0 {
            continue;
        }
        let inv_s = 1.0 / s;
        let mut err = 0.0f32;
        for &x in blk {
            let q = (x * inv_s).round().clamp(-8.0, 7.0);
            let d = x - q * s;
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_h = h;
            best_s = s;
        }
    }
    (best_h, best_s)
}

pub fn gptq_quantize_q4_g32_mse_slice(
    w: &mut [f32],
    rows: usize,
    cols: usize,
    hinv_u: &[f32],
    qs_all: &mut [u8],
    sc_all: &mut [u8],
    mut w_deq_out: Option<&mut [f32]>,
) {
    const GROUP_SIZE: usize = 32;
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(hinv_u.len(), cols * cols);
    debug_assert_eq!(cols % GROUP_SIZE, 0);
    let q_stride = cols / 2;
    let n_groups = cols / GROUP_SIZE;
    let s_stride = n_groups * 2;
    debug_assert_eq!(qs_all.len(), rows * q_stride);
    debug_assert_eq!(sc_all.len(), rows * s_stride);
    if let Some(ref wd) = w_deq_out {
        debug_assert_eq!(wd.len(), rows * cols);
    }

    qs_all.fill(0);
    sc_all.fill(0);

    let block_size = GPTQ_BLOCK_SIZE;
    debug_assert_eq!(block_size % GROUP_SIZE, 0);
    let mut err_buf = vec![0.0f32; rows * block_size];
    let mut cur_sc_f = vec![0.0f32; rows];
    let mut cur_inv_s = vec![0.0f32; rows];
    let mut u_panel = Vec::new();

    for i1 in (0..cols).step_by(block_size) {
        let i2 = (i1 + block_size).min(cols);
        let count = i2 - i1;

        for i in 0..count {
            let col = i1 + i;
            if col % GROUP_SIZE == 0 {
                let g = col / GROUP_SIZE;
                for r in 0..rows {
                    let blk = &w[r * cols + col..r * cols + col + GROUP_SIZE];
                    let (h, s) = find_q4_mse_scale(blk);
                    cur_sc_f[r] = s;
                    cur_inv_s[r] = if s > 0.0 { 1.0 / s } else { 0.0 };
                    let sd = &mut sc_all[r * s_stride + g * 2..r * s_stride + g * 2 + 2];
                    sd.copy_from_slice(&h.to_le_bytes());
                }
            }

            let g = col / GROUP_SIZE;
            let within = col % GROUP_SIZE;
            let is_hi = within >= 16;
            let byte_off = g * 16 + (within & 15);
            let shift: u8 = if is_hi { 4 } else { 0 };

            let d = hinv_u[col * cols + col];
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let u_row_rem = &hinv_u[col * cols + (col + 1)..col * cols + i2];
            let rem_len = i2 - (col + 1);

            for r in 0..rows {
                let w_val = w[r * cols + col];
                let s = cur_sc_f[r];
                let (u4, q_val) = if s <= 0.0 {
                    (8u8, 0.0f32)
                } else {
                    let qi = (w_val * cur_inv_s[r]).round().clamp(-8.0, 7.0) as i32;
                    let u = (qi + 8) as u8;
                    (u & 0x0f, (qi as f32) * s)
                };
                qs_all[r * q_stride + byte_off] |= u4 << shift;
                if let Some(ref mut wd) = w_deq_out {
                    wd[r * cols + col] = q_val;
                }
                let e = (w_val - q_val) * inv_d;
                err_buf[r * count + i] = e;
                let w_rem = &mut w[r * cols + (col + 1)..r * cols + i2];
                for k in 0..rem_len {
                    w_rem[k] -= e * u_row_rem[k];
                }
            }
        }

        let rem_cols = cols - i2;
        if rem_cols > 0 {
            u_panel.resize(count * rem_cols, 0.0);
            for i in 0..count {
                let src = &hinv_u[(i1 + i) * cols + i2..(i1 + i) * cols + cols];
                u_panel[i * rem_cols..(i + 1) * rem_cols].copy_from_slice(src);
            }
            sgemm_sub_strided(
                &mut w[i2..],
                cols,
                &err_buf[..rows * count],
                count,
                &u_panel[..count * rem_cols],
                rem_cols,
                rows,
                rem_cols,
                count,
            );
        }
    }
}

pub fn gptq_quantize_q4_g32_mse(
    w: &mut [f32],
    rows: usize,
    cols: usize,
    hinv_u: &[f32],
    dst: &mut [u8],
    sc_off: usize,
    w_deq_out: Option<&mut [f32]>,
) {
    dst.fill(0);
    let q_stride = cols / 2;
    let s_stride = (cols / 32) * 2;
    let (qs_part, sc_part) = dst.split_at_mut(sc_off);
    gptq_quantize_q4_g32_mse_slice(
        w,
        rows,
        cols,
        hinv_u,
        &mut qs_part[..rows * q_stride],
        &mut sc_part[..rows * s_stride],
        w_deq_out,
    );
}

pub fn gptq_quantize_q4_g32_mse_parallel(
    w: &mut [f32],
    rows: usize,
    cols: usize,
    hinv_u: &[f32],
    dst: &mut [u8],
    sc_off: usize,
    num_threads: usize,
) {
    dst.fill(0);
    let q_stride = cols / 2;
    let s_stride = (cols / 32) * 2;
    let (qs_part, sc_part) = dst.split_at_mut(sc_off);
    let qs_all = &mut qs_part[..rows * q_stride];
    let sc_all = &mut sc_part[..rows * s_stride];
    let n_thr = num_threads.clamp(1, rows.max(1));
    if n_thr == 1 || rows < 64 {
        gptq_quantize_q4_g32_mse_slice(w, rows, cols, hinv_u, qs_all, sc_all, None);
        return;
    }
    let rows_per = rows.div_ceil(n_thr);
    std::thread::scope(|s| {
        let mut w_rem = w;
        let mut q_rem = qs_all;
        let mut s_rem = sc_all;
        let mut r0 = 0usize;
        while r0 < rows {
            let take = rows_per.min(rows - r0);
            let (wc, wn) = w_rem.split_at_mut(take * cols);
            let (qc, qn) = q_rem.split_at_mut(take * q_stride);
            let (sc, sn) = s_rem.split_at_mut(take * s_stride);
            w_rem = wn;
            q_rem = qn;
            s_rem = sn;
            r0 += take;
            s.spawn(move || {
                gptq_quantize_q4_g32_mse_slice(wc, take, cols, hinv_u, qc, sc, None);
            });
        }
    });
}

pub fn rtn_quantize_matrix_fmt(
    w: &[f32],
    rows: usize,
    cols: usize,
    fmt: ExpertDType,
    dst: &mut [u8],
) {
    dst.fill(0);
    match fmt {
        ExpertDType::Q2G64 => {
            let sc_off = q2_g64_scales_offset(rows, cols);
            let n_groups = cols / 64;
            let q_stride = cols / 4;
            let s_stride = n_groups * 2;
            let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                quantize_row_q2_g64(
                    &w[r * cols..(r + 1) * cols],
                    &mut qs_all[r * q_stride..(r + 1) * q_stride],
                    &mut sc_tmp,
                );
                let sd = &mut sc_rest[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        ExpertDType::Q2G32 => {
            let sc_off = q2_g32_scales_offset(rows, cols);
            let n_groups = cols / 32;
            let q_stride = cols / 4;
            let s_stride = n_groups * 2;
            let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                quantize_row_q2_g32_mse(
                    &w[r * cols..(r + 1) * cols],
                    &mut qs_all[r * q_stride..(r + 1) * q_stride],
                    &mut sc_tmp,
                );
                let sd = &mut sc_rest[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        ExpertDType::Q3G32 => {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let n_groups = cols / 32;
            let lo2_stride = cols / 4;
            let hi1_stride = cols / 8;
            let s_stride = n_groups * 2;
            let (lo2_all, rest1) = dst.split_at_mut(hi1_off);
            let (hi1_all, sc_rest) = rest1.split_at_mut(sc_off - hi1_off);
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                quantize_row_q3_g32(
                    &w[r * cols..(r + 1) * cols],
                    &mut lo2_all[r * lo2_stride..(r + 1) * lo2_stride],
                    &mut hi1_all[r * hi1_stride..(r + 1) * hi1_stride],
                    &mut sc_tmp,
                );
                let sd = &mut sc_rest[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        ExpertDType::Q4G32 => {
            panic!("rtn_quantize_matrix_fmt does not support Q4G32 experts yet");
        }
    }
}

pub(super) fn rtn_quantize_dequant_fmt(
    w: &[f32],
    rows: usize,
    cols: usize,
    fmt: ExpertDType,
    w_deq: &mut [f32],
) {
    match fmt {
        ExpertDType::Q2G64 | ExpertDType::Q2G32 => {
            rtn_quantize_dequant_q2(w, rows, cols, fmt == ExpertDType::Q2G64, w_deq);
        }
        ExpertDType::Q3G32 => {
            let n_groups = cols / 32;
            let mut lo2 = vec![0u8; cols / 4];
            let mut hi1 = vec![0u8; cols / 8];
            let mut sc = vec![0u16; n_groups];
            let mut sc_bytes = vec![0u8; n_groups * 2];
            for r in 0..rows {
                let row = &w[r * cols..(r + 1) * cols];
                quantize_row_q3_g32(row, &mut lo2, &mut hi1, &mut sc);
                for (g, &h) in sc.iter().enumerate() {
                    sc_bytes[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
                dequantize_row_q3_g32_bytes(
                    &lo2,
                    &hi1,
                    &sc_bytes,
                    &mut w_deq[r * cols..(r + 1) * cols],
                );
            }
        }
        ExpertDType::Q4G32 => {
            panic!("rtn_quantize_dequant_fmt does not support Q4G32 experts yet");
        }
    }
}

#[inline]
pub(super) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(super) fn rtn_quantize_dequant_q2(w: &[f32], rows: usize, cols: usize, use_g64: bool, w_deq: &mut [f32]) {
    let n_groups = if use_g64 { cols / 64 } else { cols / 32 };
    let mut qs = vec![0u8; cols / 4];
    let mut sc = vec![0u16; n_groups];
    let mut sc_bytes = vec![0u8; n_groups * 2];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        if use_g64 {
            quantize_row_q2_g64(row, &mut qs, &mut sc);
        } else {
            quantize_row_q2_g32_mse(row, &mut qs, &mut sc);
        }
        for (g, &h) in sc.iter().enumerate() {
            sc_bytes[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
        let dst = &mut w_deq[r * cols..(r + 1) * cols];
        if use_g64 {
            dequantize_row_q2_g64(&qs, &sc_bytes, dst);
        } else {
            dequantize_row_q2_g32(&qs, &sc_bytes, dst);
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ErrorAccum {
    pub err_rtn: f64,
    pub err_gptq: f64,
    pub ref_norm2: f64,
}

impl ErrorAccum {
    pub fn add(&mut self, other: &Self) {
        self.err_rtn += other.err_rtn;
        self.err_gptq += other.err_gptq;
        self.ref_norm2 += other.ref_norm2;
    }

    pub fn rtn_rel(&self) -> f64 {
        if self.ref_norm2 > 0.0 {
            self.err_rtn / self.ref_norm2
        } else {
            0.0
        }
    }

    pub fn gptq_rel(&self) -> f64 {
        if self.ref_norm2 > 0.0 {
            self.err_gptq / self.ref_norm2
        } else {
            0.0
        }
    }

    pub fn gain_pct(&self) -> f64 {
        if self.err_rtn > 0.0 {
            100.0 * (self.err_rtn - self.err_gptq) / self.err_rtn
        } else {
            0.0
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct LayerCalibMetrics {
    pub layer: usize,
    pub cold_experts: usize,
    pub gate: ErrorAccum,
    pub up: ErrorAccum,
    pub down: ErrorAccum,
    pub ffn_e2e: ErrorAccum,
}

impl LayerCalibMetrics {
    pub fn accumulate(&mut self, other: &Self) {
        self.cold_experts += other.cold_experts;
        self.gate.add(&other.gate);
        self.up.add(&other.up);
        self.down.add(&other.down);
        self.ffn_e2e.add(&other.ffn_e2e);
    }
}

pub(super) fn accum_weighted_output_error(
    acc: &mut ErrorAccum,
    y_true: &[f32],
    y_rtn: &[f32],
    y_gptq: &[f32],
    token_w2: &[f32],
    dim: usize,
) {
    let n_tok = token_w2.len();
    for t in 0..n_tok {
        let w2 = token_w2[t] as f64;
        let off = t * dim;
        let yt = &y_true[off..off + dim];
        let yr = &y_rtn[off..off + dim];
        let yg = &y_gptq[off..off + dim];
        let mut r2 = 0.0f64;
        let mut er = 0.0f64;
        let mut eg = 0.0f64;
        for j in 0..dim {
            let v = yt[j] as f64;
            let dr = v - (yr[j] as f64);
            let dg = v - (yg[j] as f64);
            r2 += v * v;
            er += dr * dr;
            eg += dg * dg;
        }
        acc.ref_norm2 += w2 * r2;
        acc.err_rtn += w2 * er;
        acc.err_gptq += w2 * eg;
    }
}

pub fn pack_expert_gptq_fmt(
    eid: usize,
    hs: usize,
    moe_inter: usize,
    exp_had: u32,
    fmt: ExpertDType,
    w_gate: &mut [f32],
    w_up: &mut [f32],
    w_down: &mut [f32],
    u_gu: &[f32],
    calib: &CalibLayer,
    fit_tokens: usize,
    fit_route: &[(usize, f32)],
    eval_route: Option<&[(usize, f32)]>,
    g_sl: &mut [u8],
    u_sl: &mut [u8],
    d_sl: &mut [u8],
) -> LayerCalibMetrics {
    let mut metrics = LayerCalibMetrics::default();
    let do_eval = eval_route.is_some_and(|r| !r.is_empty());

    let quantize_with_gptq = |w: &mut [f32],
                              rows: usize,
                              cols: usize,
                              u_inv: &[f32],
                              dst: &mut [u8],
                              w_deq_out: Option<&mut [f32]>| {
        match fmt {
            ExpertDType::Q2G64 => {
                let sc_off = q2_g64_scales_offset(rows, cols);
                gptq_quantize_q2(w, rows, cols, u_inv, true, dst, sc_off, w_deq_out);
            }
            ExpertDType::Q2G32 => {
                let sc_off = q2_g32_scales_offset(rows, cols);
                gptq_quantize_q2(w, rows, cols, u_inv, false, dst, sc_off, w_deq_out);
            }
            ExpertDType::Q3G32 => {
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                gptq_quantize_q3_g32(w, rows, cols, u_inv, dst, hi1_off, sc_off, w_deq_out);
            }
            ExpertDType::Q4G32 => {
                panic!("pack_expert_gptq_fmt does not support Q4G32 experts yet");
            }
        }
    };

    let (x_eval, w2_eval) = if let Some(er) = eval_route.filter(|r| !r.is_empty()) {
        let n_ev = er.len();
        let mut xe = vec![0.0f32; n_ev * hs];
        let mut w2 = vec![0.0f32; n_ev];
        for (idx, &(t, rw)) in er.iter().enumerate() {
            xe[idx * hs..(idx + 1) * hs].copy_from_slice(&calib.x_rot[t * hs..(t + 1) * hs]);
            w2[idx] = rw * rw;
        }
        (xe, w2)
    } else {
        (Vec::new(), Vec::new())
    };
    let n_ev = w2_eval.len();

    let mut y_g_true = Vec::new();
    let mut y_g_rtn = Vec::new();
    let mut y_g_gptq = Vec::new();
    let mut w_tmp_rtn = Vec::new();
    if do_eval {
        y_g_true.resize(n_ev * moe_inter, 0.0);
        y_g_rtn.resize(n_ev * moe_inter, 0.0);
        y_g_gptq.resize(n_ev * moe_inter, 0.0);
        sgemm_nt(&mut y_g_true, &x_eval, w_gate, n_ev, moe_inter, hs);
        w_tmp_rtn.resize(moe_inter * hs, 0.0);
        rtn_quantize_dequant_fmt(w_gate, moe_inter, hs, fmt, &mut w_tmp_rtn);
        sgemm_nt(&mut y_g_rtn, &x_eval, &w_tmp_rtn, n_ev, moe_inter, hs);
    }
    let mut w_gate_deq = vec![0.0f32; moe_inter * hs];
    quantize_with_gptq(w_gate, moe_inter, hs, u_gu, g_sl, Some(&mut w_gate_deq));
    if do_eval {
        sgemm_nt(&mut y_g_gptq, &x_eval, &w_gate_deq, n_ev, moe_inter, hs);
        accum_weighted_output_error(
            &mut metrics.gate,
            &y_g_true,
            &y_g_rtn,
            &y_g_gptq,
            &w2_eval,
            moe_inter,
        );
    }

    let mut y_u_true = Vec::new();
    let mut y_u_rtn = Vec::new();
    let mut y_u_gptq = Vec::new();
    if do_eval {
        y_u_true.resize(n_ev * moe_inter, 0.0);
        y_u_rtn.resize(n_ev * moe_inter, 0.0);
        y_u_gptq.resize(n_ev * moe_inter, 0.0);
        sgemm_nt(&mut y_u_true, &x_eval, w_up, n_ev, moe_inter, hs);
        rtn_quantize_dequant_fmt(w_up, moe_inter, hs, fmt, &mut w_tmp_rtn);
        sgemm_nt(&mut y_u_rtn, &x_eval, &w_tmp_rtn, n_ev, moe_inter, hs);
    }
    let mut w_up_deq = vec![0.0f32; moe_inter * hs];
    quantize_with_gptq(w_up, moe_inter, hs, u_gu, u_sl, Some(&mut w_up_deq));
    if do_eval {
        sgemm_nt(&mut y_u_gptq, &x_eval, &w_up_deq, n_ev, moe_inter, hs);
        accum_weighted_output_error(
            &mut metrics.up,
            &y_u_true,
            &y_u_rtn,
            &y_u_gptq,
            &w2_eval,
            moe_inter,
        );
    }

    let n_routed = fit_route.len();
    let target_n = moe_inter.min(fit_tokens);
    let is_cold = n_routed < target_n;
    if is_cold {
        metrics.cold_experts = 1;
    }
    let n_supp = target_n.saturating_sub(n_routed);
    let n_fit_down = n_routed + n_supp;

    let mut x_fit = vec![0.0f32; n_fit_down * hs];
    let mut w_fit = vec![0.0f32; n_fit_down];

    let mut sum_routed_w2 = 0.0f64;
    for (idx, &(t, rw)) in fit_route.iter().enumerate() {
        x_fit[idx * hs..(idx + 1) * hs].copy_from_slice(&calib.x_rot[t * hs..(t + 1) * hs]);
        let w2 = rw * rw;
        w_fit[idx] = w2;
        sum_routed_w2 += w2 as f64;
    }
    let mean_routed_w2 = if n_routed > 0 && sum_routed_w2 > 0.0 {
        (sum_routed_w2 / (n_routed as f64)) as f32
    } else {
        for wf in &mut w_fit[..n_routed] {
            *wf = 1.0;
        }
        1.0f32 / ((calib.topk as f32) * (calib.topk as f32))
    };
    if n_supp > 0 && fit_tokens > 0 {
        let supp_w = DOWN_SUPPLEMENT_GAMMA * mean_routed_w2;
        let step = fit_tokens as f64 / (n_supp as f64);
        let offset = ((eid * 997) % fit_tokens) as f64;
        for k in 0..n_supp {
            let t = ((offset + (k as f64) * step) as usize) % fit_tokens;
            let dst = n_routed + k;
            x_fit[dst * hs..(dst + 1) * hs].copy_from_slice(&calib.x_rot[t * hs..(t + 1) * hs]);
            w_fit[dst] = supp_w;
        }
    }

    let mut g_fit = vec![0.0f32; n_fit_down * moe_inter];
    let mut u_fit = vec![0.0f32; n_fit_down * moe_inter];
    sgemm_nt(&mut g_fit, &x_fit, &w_gate_deq, n_fit_down, moe_inter, hs);
    sgemm_nt(&mut u_fit, &x_fit, &w_up_deq, n_fit_down, moe_inter, hs);
    for idx in 0..g_fit.len() {
        g_fit[idx] = silu(g_fit[idx]) * u_fit[idx];
    }
    if exp_had > 0 {
        for t in 0..n_fit_down {
            fwht_inplace(&mut g_fit[t * moe_inter..(t + 1) * moe_inter], exp_had);
        }
    }

    let mut h_down = compute_hessian(&g_fit, n_fit_down, moe_inter, Some(&w_fit), 1);
    let _lw_alpha = ledoit_wolf_shrink_inplace(&mut h_down, moe_inter, &g_fit, n_fit_down, Some(&w_fit));
    let damp_down = if fmt == ExpertDType::Q3G32 {
        GPTQ_DAMP_Q3_DOWN
    } else {
        GPTQ_DAMP_DOWN
    };
    let u_down = compute_hinv_chol(&h_down, moe_inter, damp_down);

    let mut a_true_ev = Vec::new();
    let mut a_rtn_ev = Vec::new();
    let mut a_gptq_ev = Vec::new();
    let mut y_d_true = Vec::new();
    let mut y_d_rtn = Vec::new();
    let mut y_ffn_rtn = Vec::new();
    if do_eval {
        a_true_ev.resize(n_ev * moe_inter, 0.0);
        a_rtn_ev.resize(n_ev * moe_inter, 0.0);
        a_gptq_ev.resize(n_ev * moe_inter, 0.0);
        for idx in 0..(n_ev * moe_inter) {
            a_true_ev[idx] = silu(y_g_true[idx]) * y_u_true[idx];
            a_rtn_ev[idx] = silu(y_g_rtn[idx]) * y_u_rtn[idx];
            a_gptq_ev[idx] = silu(y_g_gptq[idx]) * y_u_gptq[idx];
        }
        if exp_had > 0 {
            for t in 0..n_ev {
                fwht_inplace(&mut a_true_ev[t * moe_inter..(t + 1) * moe_inter], exp_had);
                fwht_inplace(&mut a_rtn_ev[t * moe_inter..(t + 1) * moe_inter], exp_had);
                fwht_inplace(&mut a_gptq_ev[t * moe_inter..(t + 1) * moe_inter], exp_had);
            }
        }
        y_d_true.resize(n_ev * hs, 0.0);
        y_d_rtn.resize(n_ev * hs, 0.0);
        y_ffn_rtn.resize(n_ev * hs, 0.0);
        sgemm_nt(&mut y_d_true, &a_true_ev, w_down, n_ev, hs, moe_inter);
        w_tmp_rtn.resize(hs * moe_inter, 0.0);
        rtn_quantize_dequant_fmt(w_down, hs, moe_inter, fmt, &mut w_tmp_rtn);
        sgemm_nt(&mut y_d_rtn, &a_true_ev, &w_tmp_rtn, n_ev, hs, moe_inter);
        sgemm_nt(&mut y_ffn_rtn, &a_rtn_ev, &w_tmp_rtn, n_ev, hs, moe_inter);
    }

    let mut w_down_deq = if do_eval {
        vec![0.0f32; hs * moe_inter]
    } else {
        Vec::new()
    };
    quantize_with_gptq(
        w_down,
        hs,
        moe_inter,
        &u_down,
        d_sl,
        if do_eval { Some(&mut w_down_deq) } else { None },
    );

    if do_eval {
        let mut y_d_gptq = vec![0.0f32; n_ev * hs];
        let mut y_ffn_gptq = vec![0.0f32; n_ev * hs];
        sgemm_nt(&mut y_d_gptq, &a_true_ev, &w_down_deq, n_ev, hs, moe_inter);
        sgemm_nt(&mut y_ffn_gptq, &a_gptq_ev, &w_down_deq, n_ev, hs, moe_inter);
        accum_weighted_output_error(
            &mut metrics.down,
            &y_d_true,
            &y_d_rtn,
            &y_d_gptq,
            &w2_eval,
            hs,
        );
        accum_weighted_output_error(
            &mut metrics.ffn_e2e,
            &y_d_true,
            &y_ffn_rtn,
            &y_ffn_gptq,
            &w2_eval,
            hs,
        );
    }

    metrics
}

pub fn pack_expert_gptq(
    eid: usize,
    hs: usize,
    moe_inter: usize,
    exp_had: u32,
    use_g64: bool,
    _g_sc_off: usize,
    _d_sc_off: usize,
    w_gate: &mut [f32],
    w_up: &mut [f32],
    w_down: &mut [f32],
    u_gu: &[f32],
    calib: &CalibLayer,
    fit_tokens: usize,
    fit_route: &[(usize, f32)],
    eval_route: Option<&[(usize, f32)]>,
    g_sl: &mut [u8],
    u_sl: &mut [u8],
    d_sl: &mut [u8],
) -> LayerCalibMetrics {
    let fmt = if use_g64 {
        ExpertDType::Q2G64
    } else {
        ExpertDType::Q2G32
    };
    pack_expert_gptq_fmt(
        eid, hs, moe_inter, exp_had, fmt, w_gate, w_up, w_down, u_gu, calib, fit_tokens, fit_route,
        eval_route, g_sl, u_sl, d_sl,
    )
}
