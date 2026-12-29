use super::*;

impl WeightSource {
    pub fn write_matrix_as_q4_soa(&self, logical_name: &str, dst: &mut [u8]) -> Result<(usize, usize), String> {
        self.write_matrix_as_q4_soa_impl(logical_name, dst, false)
    }

    pub fn write_matrix_as_q4_soa_mse(&self, logical_name: &str, dst: &mut [u8]) -> Result<(usize, usize), String> {
        self.write_matrix_as_q4_soa_impl(logical_name, dst, true)
    }

    pub fn write_matrix_as_unrotated_q4_soa(
        &self,
        logical_name: &str,
        dst: &mut [u8],
    ) -> Result<(usize, usize), String> {
        let had_log2 = self.hadamard_log2(logical_name);
        if had_log2 == 0 {
            return self.write_matrix_as_q4_soa(logical_name, dst);
        }
        let view = self.matrix(logical_name)?;
        if matches!(view, TensorView::AegonFitq { .. }) {
            return Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into());
        }
        let (rows, cols) = match view {
            TensorView::AegonQ4Soa { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ8RowPacked { rows, cols, .. }
            | TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::AegonFitq { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. } => (rows, cols),
        };
        if cols == 0 || !cols.is_multiple_of(32) {
            return Err(format!("invalid cols={cols} for Q4 unrotation of '{logical_name}'"));
        }
        if had_log2 >= usize::BITS {
            return Err(format!("invalid hadamard_log2={had_log2} for '{logical_name}'"));
        }
        let blk = 1usize << had_log2;
        if !cols.is_multiple_of(blk) {
            return Err(format!(
                "cols={cols} not divisible by Hadamard block {blk} for '{logical_name}'"
            ));
        }
        let sc_off = q4_g32_scales_offset(rows, cols);
        let expected = q4_g32_total_bytes(rows, cols);
        if dst.len() < expected {
            return Err(format!("dst too small for {logical_name}: {} < {expected}", dst.len()));
        }
        let q_stride = cols / 2;
        let n_groups = cols / 32;
        let s_stride = n_groups * 2;
        dst[rows * q_stride..sc_off].fill(0);
        dst[sc_off + rows * s_stride..expected].fill(0);
        let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
        let sc_all = &mut sc_rest[..rows * s_stride];
        let n_thr = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(rows.max(1));
        let per_thr = rows.div_ceil(n_thr);
        let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        std::thread::scope(|s| {
            let mut q_rem = &mut qs_all[..rows * q_stride];
            let mut s_rem = sc_all;
            let mut r0 = 0usize;
            while r0 < rows {
                let take = per_thr.min(rows - r0);
                let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                let start_r = r0;
                q_rem = qn;
                s_rem = sn;
                r0 += take;
                let err_ref = &first_err;
                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    let mut sc_tmp = vec![0u16; n_groups];
                    for r in 0..take {
                        if let Err(e) = dequantize_view_row(view, start_r + r, &mut f32_row) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                        crate::quant::fwht_inplace(&mut f32_row, had_log2);
                        quantize_row_q4_g32(
                            &f32_row,
                            &mut qc[r * q_stride..(r + 1) * q_stride],
                            &mut sc_tmp,
                        );
                        let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                        for (g, &hv) in sc_tmp.iter().enumerate() {
                            let b = hv.to_le_bytes();
                            sd[g * 2] = b[0];
                            sd[g * 2 + 1] = b[1];
                        }
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        Ok((rows, cols))
    }

    fn write_matrix_as_q4_soa_impl(
        &self,
        logical_name: &str,
        dst: &mut [u8],
        use_mse: bool,
    ) -> Result<(usize, usize), String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(logical_name)?;
            let sc_off = q4_g32_scales_offset(rows, cols);
            let expected = q4_g32_total_bytes(rows, cols);
            if dst.len() < expected {
                return Err(format!("dst too small for {logical_name}: {} < {expected}", dst.len()));
            }
            let q_stride = cols / 2;
            let n_groups = cols / 32;
            let s_stride = n_groups * 2;
            dst[rows * q_stride..sc_off].fill(0);
            dst[sc_off + rows * s_stride..expected].fill(0);
            let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
            let sc_all = &mut sc_rest[..rows * s_stride];
            let n_thr = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(rows.max(1));
            let per_thr = rows.div_ceil(n_thr);
            let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            std::thread::scope(|s| {
                let mut q_rem = &mut qs_all[..rows * q_stride];
                let mut s_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = per_thr.min(rows - r0);
                    let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                    let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                    let start_r = r0;
                    q_rem = qn;
                    s_rem = sn;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = h.read_matrix_row_f32(logical_name, start_r + r, &mut f32_row) {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                return;
                            }
                            if use_mse {
                                quantize_row_q4_g32_mse(
                                    &f32_row,
                                    &mut qc[r * q_stride..(r + 1) * q_stride],
                                    &mut sc_tmp,
                                );
                            } else {
                                quantize_row_q4_g32(
                                    &f32_row,
                                    &mut qc[r * q_stride..(r + 1) * q_stride],
                                    &mut sc_tmp,
                                );
                            }
                            let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                            for (g, &hv) in sc_tmp.iter().enumerate() {
                                let b = hv.to_le_bytes();
                                sd[g * 2] = b[0];
                                sd[g * 2 + 1] = b[1];
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
            return Ok((rows, cols));
        }
        let view = self.matrix(logical_name)?;
        match view {
            TensorView::AegonQ4Soa { bytes, rows, cols } => {
                if dst.len() < bytes.len() {
                    return Err(format!("dst too small for {logical_name}: {} < {}", dst.len(), bytes.len()));
                }
                dst[..bytes.len()].copy_from_slice(bytes);
                Ok((rows, cols))
            }
            TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::AegonQ8RowPacked { rows, cols, .. } => {
                let sc_off = q4_g32_scales_offset(rows, cols);
                let expected = q4_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {logical_name}: {} < {expected}", dst.len()));
                }
                let q_stride = cols / 2;
                let n_groups = cols / 32;
                let s_stride = n_groups * 2;
                dst[rows * q_stride..sc_off].fill(0);
                dst[sc_off + rows * s_stride..expected].fill(0);
                let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
                let sc_all = &mut sc_rest[..rows * s_stride];
                let n_thr = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(rows.max(1));
                let per_thr = rows.div_ceil(n_thr);
                std::thread::scope(|s| {
                    let mut q_rem = &mut qs_all[..rows * q_stride];
                    let mut s_rem = sc_all;
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let take = per_thr.min(rows - r0);
                        let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                        let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                        let start_r = r0;
                        q_rem = qn;
                        s_rem = sn;
                        r0 += take;
                        s.spawn(move || {
                            let mut f32_row = vec![0.0f32; cols];
                            let mut sc_tmp = vec![0u16; n_groups];
                            for r in 0..take {
                                dequantize_view_row(view, start_r + r, &mut f32_row).unwrap();
                                if use_mse {
                                    quantize_row_q4_g32_mse(
                                        &f32_row,
                                        &mut qc[r * q_stride..(r + 1) * q_stride],
                                        &mut sc_tmp,
                                    );
                                } else {
                                    quantize_row_q4_g32(
                                        &f32_row,
                                        &mut qc[r * q_stride..(r + 1) * q_stride],
                                        &mut sc_tmp,
                                    );
                                }
                                let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                                for (g, &h) in sc_tmp.iter().enumerate() {
                                    let b = h.to_le_bytes();
                                    sd[g * 2] = b[0];
                                    sd[g * 2 + 1] = b[1];
                                }
                            }
                        });
                    }
                });
                Ok((rows, cols))
            }
            TensorView::Gguf { ggml_type, bytes, rows, cols } => {
                let sc_off = q4_g32_scales_offset(rows, cols);
                let expected = q4_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {logical_name}: {} < {expected}", dst.len()));
                }
                let q_stride = cols / 2;
                let n_groups = cols / 32;
                let s_stride = n_groups * 2;
                dst[rows * q_stride..sc_off].fill(0);
                dst[sc_off + rows * s_stride..expected].fill(0);
                let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
                let sc_all = &mut sc_rest[..rows * s_stride];

                if ggml_type == GgmlType::Q4_0 {
                    let row_in = n_groups * 18;
                    for r in 0..rows {
                        let src_row = &bytes[r * row_in..(r + 1) * row_in];
                        let q_dst = &mut qs_all[r * q_stride..(r + 1) * q_stride];
                        let s_dst = &mut sc_all[r * s_stride..(r + 1) * s_stride];
                        for g in 0..n_groups {
                            let blk = &src_row[g * 18..(g + 1) * 18];
                            s_dst[g * 2] = blk[0];
                            s_dst[g * 2 + 1] = blk[1];
                            q_dst[g * 16..(g + 1) * 16].copy_from_slice(&blk[2..18]);
                        }
                    }
                } else {
                    let row_in = ggml_type.row_bytes(cols)?;
                    let n_thr = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(rows.max(1));
                    let per_thr = rows.div_ceil(n_thr);
                    std::thread::scope(|s| {
                        let mut q_rem = &mut qs_all[..rows * q_stride];
                        let mut s_rem = sc_all;
                        let mut r0 = 0usize;
                        while r0 < rows {
                            let take = per_thr.min(rows - r0);
                            let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                            let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                            let in_chunk = &bytes[r0 * row_in..(r0 + take) * row_in];
                            q_rem = qn;
                            s_rem = sn;
                            r0 += take;
                            s.spawn(move || {
                                let mut f32_row = vec![0.0f32; cols];
                                let mut sc_tmp = vec![0u16; n_groups];
                                for r in 0..take {
                                    dequantize_gguf_row(
                                        ggml_type,
                                        &in_chunk[r * row_in..(r + 1) * row_in],
                                        &mut f32_row,
                                    )
                                    .unwrap();
                                    if use_mse {
                                        quantize_row_q4_g32_mse(
                                            &f32_row,
                                            &mut qc[r * q_stride..(r + 1) * q_stride],
                                            &mut sc_tmp,
                                        );
                                    } else {
                                        quantize_row_q4_g32(
                                            &f32_row,
                                            &mut qc[r * q_stride..(r + 1) * q_stride],
                                            &mut sc_tmp,
                                        );
                                    }
                                    let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                                    for (g, &h) in sc_tmp.iter().enumerate() {
                                        let b = h.to_le_bytes();
                                        sd[g * 2] = b[0];
                                        sd[g * 2 + 1] = b[1];
                                    }
                                }
                            });
                        }
                    });
                }
                Ok((rows, cols))
            }
            TensorView::AegonFitq { .. } => {
                Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into())
            }
            TensorView::AegonQ4RowPacked { bytes, rows, cols } => {
                let sc_off = q4_g32_scales_offset(rows, cols);
                let expected = q4_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {logical_name}: {} < {expected}", dst.len()));
                }
                let q_stride = cols / 2;
                let s_stride = (cols / 32) * 2;
                let row_stride = q4_row_stride_bytes(cols);
                dst[rows * q_stride..sc_off].fill(0);
                dst[sc_off + rows * s_stride..expected].fill(0);
                let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
                let sc_all = &mut sc_rest[..rows * s_stride];
                for r in 0..rows {
                    let src = &bytes[r * row_stride..(r + 1) * row_stride];
                    qs_all[r * q_stride..(r + 1) * q_stride].copy_from_slice(&src[..q_stride]);
                    sc_all[r * s_stride..(r + 1) * s_stride].copy_from_slice(&src[q_stride..q_stride + s_stride]);
                }
                Ok((rows, cols))
            }
        }
    }

    pub fn q4_soa_size_bytes(&self, logical_name: &str) -> Result<usize, String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(logical_name)?;
            return Ok(q4_g32_total_bytes(rows, cols));
        }
        let view = self.matrix(logical_name)?;
        match view {
            TensorView::AegonQ4Soa { bytes, .. } => Ok(bytes.len()),
            TensorView::AegonFitq { .. } => {
                Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into())
            }
            TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ8RowPacked { rows, cols, .. } => {
                Ok(q4_g32_total_bytes(rows, cols))
            }
        }
    }

    pub fn q3_soa_size_bytes(&self, name: &str) -> Result<usize, String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(name)?;
            return Ok(q3_g32_total_bytes(rows, cols));
        }
        let view = self.matrix(name)?;
        match view {
            TensorView::AegonQ3Soa { bytes, .. } => Ok(bytes.len()),
            TensorView::AegonFitq { .. } => {
                Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into())
            }
            TensorView::AegonQ4Soa { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ8RowPacked { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. } => Ok(q3_g32_total_bytes(rows, cols)),
        }
    }

    pub fn q2_g32_soa_size_bytes(&self, name: &str) -> Result<usize, String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(name)?;
            return Ok(q2_g32_total_bytes(rows, cols));
        }
        let view = self.matrix(name)?;
        match view {
            TensorView::AegonQ2G32Soa { bytes, .. } => Ok(bytes.len()),
            TensorView::AegonFitq { .. } => {
                Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into())
            }
            TensorView::AegonQ4Soa { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ8RowPacked { rows, cols, .. }
            | TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. } => Ok(q2_g32_total_bytes(rows, cols)),
        }
    }

    pub fn q2_g64_soa_size_bytes(&self, name: &str) -> Result<usize, String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(name)?;
            return Ok(q2_g64_total_bytes(rows, cols));
        }
        let view = self.matrix(name)?;
        match view {
            TensorView::AegonQ2G64Soa { bytes, .. } => Ok(bytes.len()),
            TensorView::AegonFitq { .. } => {
                Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into())
            }
            TensorView::AegonQ4Soa { rows, cols, .. }
            | TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ8RowPacked { rows, cols, .. }
            | TensorView::AegonQ3Soa { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::Gguf { rows, cols, .. } => Ok(q2_g64_total_bytes(rows, cols)),
        }
    }

    pub fn write_matrix_as_q2_g32_soa(&self, name: &str, dst: &mut [u8]) -> Result<(usize, usize), String> {
        let view = self.matrix(name)?;
        if matches!(view, TensorView::AegonFitq { .. }) {
            return Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into());
        }
        if let TensorView::AegonQ2G32Soa { bytes, rows, cols } = view {
            if dst.len() < bytes.len() {
                return Err(format!("dst too small for {name}: {} < {}", dst.len(), bytes.len()));
            }
            dst[..bytes.len()].copy_from_slice(bytes);
            return Ok((rows, cols));
        }
        let (rows, cols) = self.matrix_shape(name)?;
        let sc_off = q2_g32_scales_offset(rows, cols);
        let expected = q2_g32_total_bytes(rows, cols);
        if dst.len() < expected {
            return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
        }
        let q_stride = cols / 4;
        let n_groups = cols / 32;
        let s_stride = n_groups * 2;
        dst[rows * q_stride..sc_off].fill(0);
        dst[sc_off + rows * s_stride..expected].fill(0);

        let (qs_part, sc_rest) = dst.split_at_mut(sc_off);
        let qs_all = &mut qs_part[..rows * q_stride];
        let sc_all = &mut sc_rest[..rows * s_stride];
        let n_thr = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(rows.max(1));
        let per_thr = rows.div_ceil(n_thr);
        std::thread::scope(|s| {
            let mut q_rem = qs_all;
            let mut s_rem = sc_all;
            let mut r0 = 0usize;
            while r0 < rows {
                let take = per_thr.min(rows - r0);
                let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                let start_r = r0;
                q_rem = qn;
                s_rem = sn;
                r0 += take;
                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    let mut sc_tmp = vec![0u16; n_groups];
                    for r in 0..take {
                        dequantize_view_row(view, start_r + r, &mut f32_row).unwrap();
                        quantize_row_q2_g32_mse(
                            &f32_row,
                            &mut qc[r * q_stride..(r + 1) * q_stride],
                            &mut sc_tmp,
                        );
                        let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                        for (g, &h) in sc_tmp.iter().enumerate() {
                            let b = h.to_le_bytes();
                            sd[g * 2] = b[0];
                            sd[g * 2 + 1] = b[1];
                        }
                    }
                });
            }
        });
        Ok((rows, cols))
    }

    pub fn write_matrix_as_q2_g64_soa(&self, name: &str, dst: &mut [u8]) -> Result<(usize, usize), String> {
        let view = self.matrix(name)?;
        if matches!(view, TensorView::AegonFitq { .. }) {
            return Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into());
        }
        if let TensorView::AegonQ2G64Soa { bytes, rows, cols } = view {
            if dst.len() < bytes.len() {
                return Err(format!("dst too small for {name}: {} < {}", dst.len(), bytes.len()));
            }
            dst[..bytes.len()].copy_from_slice(bytes);
            return Ok((rows, cols));
        }
        let (rows, cols) = self.matrix_shape(name)?;
        if cols % 64 != 0 {
            return Err(format!("Q2_G64 requires cols % 64 == 0 for {name}, got {cols}"));
        }
        let sc_off = q2_g64_scales_offset(rows, cols);
        let expected = q2_g64_total_bytes(rows, cols);
        if dst.len() < expected {
            return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
        }
        let q_stride = cols / 4;
        let n_groups = cols / 64;
        let s_stride = n_groups * 2;
        dst[rows * q_stride..sc_off].fill(0);
        dst[sc_off + rows * s_stride..expected].fill(0);

        let (qs_part, sc_rest) = dst.split_at_mut(sc_off);
        let qs_all = &mut qs_part[..rows * q_stride];
        let sc_all = &mut sc_rest[..rows * s_stride];
        let n_thr = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(rows.max(1));
        let per_thr = rows.div_ceil(n_thr);
        std::thread::scope(|s| {
            let mut q_rem = qs_all;
            let mut s_rem = sc_all;
            let mut r0 = 0usize;
            while r0 < rows {
                let take = per_thr.min(rows - r0);
                let (qc, qn) = q_rem.split_at_mut(take * q_stride);
                let (sc, sn) = s_rem.split_at_mut(take * s_stride);
                let start_r = r0;
                q_rem = qn;
                s_rem = sn;
                r0 += take;
                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    let mut sc_tmp = vec![0u16; n_groups];
                    for r in 0..take {
                        dequantize_view_row(view, start_r + r, &mut f32_row).unwrap();
                        quantize_row_q2_g64(
                            &f32_row,
                            &mut qc[r * q_stride..(r + 1) * q_stride],
                            &mut sc_tmp,
                        );
                        let sd = &mut sc[r * s_stride..(r + 1) * s_stride];
                        for (g, &h) in sc_tmp.iter().enumerate() {
                            let b = h.to_le_bytes();
                            sd[g * 2] = b[0];
                            sd[g * 2 + 1] = b[1];
                        }
                    }
                });
            }
        });
        Ok((rows, cols))
    }

    pub fn write_matrix_as_q3_soa(&self, name: &str, dst: &mut [u8]) -> Result<(usize, usize), String> {
        if let Self::HfSafetensors(h) = self {
            let (rows, cols) = h.matrix_shape(name)?;
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let expected = q3_g32_total_bytes(rows, cols);
            if dst.len() < expected {
                return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
            }
            let lo2_stride = cols / 4;
            let hi1_stride = cols / 8;
            let n_groups = cols / 32;
            let sc_stride = n_groups * 2;
            dst[rows * lo2_stride..hi1_off].fill(0);
            dst[hi1_off + rows * hi1_stride..sc_off].fill(0);
            dst[sc_off + rows * sc_stride..expected].fill(0);
            let (lo2_part, rest1) = dst.split_at_mut(hi1_off);
            let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
            let lo2_all = &mut lo2_part[..rows * lo2_stride];
            let hi1_all = &mut hi1_part[..rows * hi1_stride];
            let sc_all = &mut rest2[..rows * sc_stride];
            let n_thr = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(rows.max(1));
            let per_thr = rows.div_ceil(n_thr);
            let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            std::thread::scope(|s| {
                let mut lo2_rem = lo2_all;
                let mut hi1_rem = hi1_all;
                let mut sc_rem = sc_all;
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = per_thr.min(rows - r0);
                    let (lo2_c, lo2_n) = lo2_rem.split_at_mut(take * lo2_stride);
                    let (hi1_c, hi1_n) = hi1_rem.split_at_mut(take * hi1_stride);
                    let (sc_c, sc_n) = sc_rem.split_at_mut(take * sc_stride);
                    let start_r = r0;
                    lo2_rem = lo2_n;
                    hi1_rem = hi1_n;
                    sc_rem = sc_n;
                    r0 += take;
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut f32_row = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for r in 0..take {
                            if let Err(e) = h.read_matrix_row_f32(name, start_r + r, &mut f32_row) {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                return;
                            }
                            quantize_row_q3_g32(
                                &f32_row,
                                &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                                &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                                &mut sc_tmp,
                            );
                            let sd = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                            for (g, &hv) in sc_tmp.iter().enumerate() {
                                let b = hv.to_le_bytes();
                                sd[g * 2] = b[0];
                                sd[g * 2 + 1] = b[1];
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
            return Ok((rows, cols));
        }
        let view = self.matrix(name)?;
        match view {
            TensorView::AegonQ3Soa { bytes, rows, cols } => {
                if dst.len() < bytes.len() {
                    return Err(format!("dst too small for {name}: {} < {}", dst.len(), bytes.len()));
                }
                dst[..bytes.len()].copy_from_slice(bytes);
                Ok((rows, cols))
            }
            TensorView::Gguf { ggml_type, bytes, rows, cols } => {
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let expected = q3_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
                }
                let lo2_stride = cols / 4;
                let hi1_stride = cols / 8;
                let n_groups = cols / 32;
                let sc_stride = n_groups * 2;
                dst[rows * lo2_stride..hi1_off].fill(0);
                dst[hi1_off + rows * hi1_stride..sc_off].fill(0);
                dst[sc_off + rows * sc_stride..expected].fill(0);

                let row_in = ggml_type.row_bytes(cols)?;
                let (lo2_part, rest1) = dst.split_at_mut(hi1_off);
                let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
                let lo2_all = &mut lo2_part[..rows * lo2_stride];
                let hi1_all = &mut hi1_part[..rows * hi1_stride];
                let sc_all = &mut rest2[..rows * sc_stride];

                let n_thr = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(rows.max(1));
                let per_thr = rows.div_ceil(n_thr);
                std::thread::scope(|s| {
                    let mut lo2_rem = lo2_all;
                    let mut hi1_rem = hi1_all;
                    let mut sc_rem = sc_all;
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let take = per_thr.min(rows - r0);
                        let (lo2_c, lo2_n) = lo2_rem.split_at_mut(take * lo2_stride);
                        let (hi1_c, hi1_n) = hi1_rem.split_at_mut(take * hi1_stride);
                        let (sc_c, sc_n) = sc_rem.split_at_mut(take * sc_stride);
                        let in_chunk = &bytes[r0 * row_in..(r0 + take) * row_in];
                        lo2_rem = lo2_n;
                        hi1_rem = hi1_n;
                        sc_rem = sc_n;
                        r0 += take;
                        s.spawn(move || {
                            let mut f32_row = vec![0.0f32; cols];
                            let mut sc_tmp = vec![0u16; n_groups];
                            for r in 0..take {
                                dequantize_gguf_row(
                                    ggml_type,
                                    &in_chunk[r * row_in..(r + 1) * row_in],
                                    &mut f32_row,
                                )
                                .unwrap();
                                quantize_row_q3_g32(
                                    &f32_row,
                                    &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                                    &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                                    &mut sc_tmp,
                                );
                                let sd = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                                for (g, &h) in sc_tmp.iter().enumerate() {
                                    let b = h.to_le_bytes();
                                    sd[g * 2] = b[0];
                                    sd[g * 2 + 1] = b[1];
                                }
                            }
                        });
                    }
                });
                Ok((rows, cols))
            }
            TensorView::AegonQ4Soa { bytes, rows, cols } => {
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let expected = q3_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
                }
                let lo2_stride = cols / 4;
                let hi1_stride = cols / 8;
                let n_groups = cols / 32;
                let sc_stride = n_groups * 2;
                let q4_stride = cols / 2;
                let q4_sc_off = q4_g32_scales_offset(rows, cols);
                dst[rows * lo2_stride..hi1_off].fill(0);
                dst[hi1_off + rows * hi1_stride..sc_off].fill(0);
                dst[sc_off + rows * sc_stride..expected].fill(0);

                let (lo2_part, rest1) = dst.split_at_mut(hi1_off);
                let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
                let lo2_all = &mut lo2_part[..rows * lo2_stride];
                let hi1_all = &mut hi1_part[..rows * hi1_stride];
                let sc_all = &mut rest2[..rows * sc_stride];

                let n_thr = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(rows.max(1));
                let per_thr = rows.div_ceil(n_thr);
                std::thread::scope(|s| {
                    let mut lo2_rem = lo2_all;
                    let mut hi1_rem = hi1_all;
                    let mut sc_rem = sc_all;
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let take = per_thr.min(rows - r0);
                        let (lo2_c, lo2_n) = lo2_rem.split_at_mut(take * lo2_stride);
                        let (hi1_c, hi1_n) = hi1_rem.split_at_mut(take * hi1_stride);
                        let (sc_c, sc_n) = sc_rem.split_at_mut(take * sc_stride);
                        let start_r = r0;
                        lo2_rem = lo2_n;
                        hi1_rem = hi1_n;
                        sc_rem = sc_n;
                        r0 += take;
                        s.spawn(move || {
                            let mut f32_row = vec![0.0f32; cols];
                            let mut sc_tmp = vec![0u16; n_groups];
                            for r in 0..take {
                                let rr = start_r + r;
                                dequantize_row_q4_g32(
                                    &bytes[rr * q4_stride..(rr + 1) * q4_stride],
                                    &bytes[q4_sc_off + rr * sc_stride..q4_sc_off + (rr + 1) * sc_stride],
                                    &mut f32_row,
                                );
                                quantize_row_q3_g32(
                                    &f32_row,
                                    &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                                    &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                                    &mut sc_tmp,
                                );
                                let sd = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                                for (g, &h) in sc_tmp.iter().enumerate() {
                                    let b = h.to_le_bytes();
                                    sd[g * 2] = b[0];
                                    sd[g * 2 + 1] = b[1];
                                }
                            }
                        });
                    }
                });
                Ok((rows, cols))
            }
            TensorView::AegonFitq { .. } => {
                Err("FITQ matrix tensor requires matvec_fitq_matrix_*".into())
            }
            TensorView::AegonQ4RowPacked { rows, cols, .. }
            | TensorView::AegonQ8RowPacked { rows, cols, .. }
            | TensorView::AegonQ2G32Soa { rows, cols, .. }
            | TensorView::AegonQ2G64Soa { rows, cols, .. } => {
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                let expected = q3_g32_total_bytes(rows, cols);
                if dst.len() < expected {
                    return Err(format!("dst too small for {name}: {} < {expected}", dst.len()));
                }
                let lo2_stride = cols / 4;
                let hi1_stride = cols / 8;
                let n_groups = cols / 32;
                let sc_stride = n_groups * 2;
                dst[rows * lo2_stride..hi1_off].fill(0);
                dst[hi1_off + rows * hi1_stride..sc_off].fill(0);
                dst[sc_off + rows * sc_stride..expected].fill(0);

                let (lo2_part, rest1) = dst.split_at_mut(hi1_off);
                let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
                let lo2_all = &mut lo2_part[..rows * lo2_stride];
                let hi1_all = &mut hi1_part[..rows * hi1_stride];
                let sc_all = &mut rest2[..rows * sc_stride];

                let n_thr = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(rows.max(1));
                let per_thr = rows.div_ceil(n_thr);
                std::thread::scope(|s| {
                    let mut lo2_rem = lo2_all;
                    let mut hi1_rem = hi1_all;
                    let mut sc_rem = sc_all;
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let take = per_thr.min(rows - r0);
                        let (lo2_c, lo2_n) = lo2_rem.split_at_mut(take * lo2_stride);
                        let (hi1_c, hi1_n) = hi1_rem.split_at_mut(take * hi1_stride);
                        let (sc_c, sc_n) = sc_rem.split_at_mut(take * sc_stride);
                        let start_r = r0;
                        lo2_rem = lo2_n;
                        hi1_rem = hi1_n;
                        sc_rem = sc_n;
                        r0 += take;
                        s.spawn(move || {
                            let mut f32_row = vec![0.0f32; cols];
                            let mut sc_tmp = vec![0u16; n_groups];
                            for r in 0..take {
                                dequantize_view_row(view, start_r + r, &mut f32_row).unwrap();
                                quantize_row_q3_g32(
                                    &f32_row,
                                    &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                                    &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                                    &mut sc_tmp,
                                );
                                let sd = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                                for (g, &h) in sc_tmp.iter().enumerate() {
                                    let b = h.to_le_bytes();
                                    sd[g * 2] = b[0];
                                    sd[g * 2 + 1] = b[1];
                                }
                            }
                        });
                    }
                });
                Ok((rows, cols))
            }
        }
    }
}
