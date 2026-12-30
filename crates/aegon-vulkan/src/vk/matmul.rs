use super::*;

impl VkContext {
    fn pace_fallback_gemv(&self, accum_macs: &mut u64, token_macs: u64) -> Result<(), String> {
        let limit = self.max_submit_macs();
        if *accum_macs > 0 && accum_macs.saturating_add(token_macs) > limit {
            self.split_submit()?;
            *accum_macs = 0;
        }
        *accum_macs = accum_macs.saturating_add(token_macs);
        Ok(())
    }

    pub fn dispatch_q4_gemv(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        push: &crate::ops::Q4GemvPush,
    ) -> Result<(), String> {
        let n_groups = push.cols >> 5;
        if self.flat_gemv_supported && n_groups == 8 && (push.rows & 31) == 0 && !self.f16_decode {
            return self.dispatch(
                &self.p_q4_gemv_flat,
                &[slab, x_buf, y_buf],
                push,
                (push.rows / 32).min(65535),
                1,
                1,
            );
        }
        if self.use_flat_gemv && (n_groups & 63) != 0 && (n_groups & 15) == 0 && (push.rows & 15) == 0 {
            return self.dispatch(
                &self.p_q4_gemv_flat,
                &[slab, x_buf, y_buf],
                push,
                (push.rows / 16).min(65535),
                1,
                1,
            );
        }
        self.dispatch(
            &self.p_q4_gemv,
            &[slab, x_buf, y_buf],
            push,
            push.rows.div_ceil(4).min(65535),
            1,
            1,
        )
    }

    pub fn dispatch_q4_gemv_glu(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        push: &crate::ops::Q4GemvGluPush,
    ) -> Result<(), String> {
        let n_groups = push.cols >> 5;
        if self.use_flat_gemv && (n_groups & 63) != 0 && (n_groups & 15) == 0 && (push.rows & 7) == 0 {
            return self.dispatch(
                &self.p_q4_gemv_glu_flat,
                &[slab, x_buf, y_buf],
                push,
                (push.rows / 8).min(65535),
                1,
                1,
            );
        }
        self.dispatch(
            &self.p_q4_gemv_glu,
            &[slab, x_buf, y_buf],
            push,
            push.rows.div_ceil(4).min(65535),
            1,
            1,
        )
    }

    pub fn cmd_q3g32_gemv(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        push: &Q3g32GemvPush,
    ) -> Result<(), String> {
        if push.rows == 0 {
            return Ok(());
        }
        self.dispatch(
            &self.p_q3g32_gemv,
            &[slab, x_buf, y_buf],
            push,
            push.rows.div_ceil(4).min(65535),
            1,
            1,
        )
    }

    pub fn cmd_q3g32_gemv_glu(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        push: &Q3g32GemvGluPush,
    ) -> Result<(), String> {
        if push.rows == 0 {
            return Ok(());
        }
        self.dispatch(
            &self.p_q3g32_gemv_glu,
            &[slab, x_buf, y_buf],
            push,
            push.rows.div_ceil(4).min(65535),
            1,
            1,
        )
    }

    pub fn cmd_q3g32_gemm_dp4a_tiled(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        q_buf: &VkBuf,
        m_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        push: &Q3g32GemmDp4aPush,
    ) -> Result<(), String> {
        if push.rows == 0 || push.batch == 0 {
            return Ok(());
        }
        if push.batch >= 8
            && let Some(p_tiled) = &self.p_q3g32_gemm_dp4a_tiled
        {
            return self.dispatch(
                p_tiled,
                &[slab, q_buf, m_buf, y_buf],
                push,
                push.rows.div_ceil(32).min(65535),
                push.batch.div_ceil(32),
                1,
            );
        }
        if let Some(p_dp4a) = &self.p_q3g32_gemm_dp4a {
            self.dispatch(
                p_dp4a,
                &[slab, q_buf, m_buf, y_buf],
                push,
                push.rows.div_ceil(4).min(65535),
                push.batch.div_ceil(4),
                1,
            )
        } else if let Some(p_tiled) = &self.p_q3g32_gemm_dp4a_tiled {
            self.dispatch(
                p_tiled,
                &[slab, q_buf, m_buf, y_buf],
                push,
                push.rows.div_ceil(32).min(65535),
                push.batch.div_ceil(32),
                1,
            )
        } else {
            let x_stride_v4 = push.cols / 4;
            let token_macs = (push.rows as u64) * (push.cols as u64);
            let mut accum_macs = 0u64;
            for t in 0..push.batch {
                self.pace_fallback_gemv(&mut accum_macs, token_macs)?;
                self.cmd_q3g32_gemv(
                    slab,
                    x_buf,
                    y_buf,
                    &Q3g32GemvPush {
                        rows: push.rows,
                        cols: push.cols,
                        qs_word_off: push.qs_word_off,
                        hi1_word_off: push.hi1_word_off,
                        sc_word_off: push.sc_word_off,
                        x_vec4_off: x_vec4_off + t * x_stride_v4,
                        y_f32_off: push.y_f32_off + t * push.y_row_stride,
                        alpha: 1.0,
                        add_to_y: 0,
                    },
                )?;
            }
            Ok(())
        }
    }

    pub fn cmd_q2g32_gemm_dp4a(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        q_buf: &VkBuf,
        m_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        push: &crate::ops::Q2g32GemmDp4aPush,
    ) -> Result<(), String> {
        if push.rows == 0 || push.batch == 0 {
            return Ok(());
        }
        if let Some(p_dp4a) = &self.p_q2g32_gemm_dp4a {
            self.dispatch(
                p_dp4a,
                &[slab, q_buf, m_buf, y_buf],
                push,
                push.rows.div_ceil(16).min(65535),
                push.batch.div_ceil(4),
                1,
            )
        } else {
            let x_stride_v4 = push.cols / 4;
            let token_macs = (push.rows as u64) * (push.cols as u64);
            let mut accum_macs = 0u64;
            for t in 0..push.batch {
                self.pace_fallback_gemv(&mut accum_macs, token_macs)?;
                self.cmd_q2g32_gemv(
                    slab,
                    x_buf,
                    y_buf,
                    &crate::ops::Q2g32GemvPush {
                        rows: push.rows,
                        cols: push.cols,
                        qs_word_off: push.qs_word_off,
                        sc_word_off: push.sc_word_off,
                        x_vec4_off: x_vec4_off + t * x_stride_v4,
                        y_f32_off: push.y_f32_off + t * push.y_row_stride,
                        alpha: 1.0,
                        add_to_y: 0,
                    },
                )?;
            }
            Ok(())
        }
    }

    pub fn cmd_q2g32_gemm_dp4a_glu(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        q_buf: &VkBuf,
        m_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        push: &crate::ops::Q2g32GemmDp4aGluPush,
    ) -> Result<(), String> {
        if push.rows == 0 || push.batch == 0 {
            return Ok(());
        }
        if let Some(p_dp4a) = &self.p_q2g32_gemm_dp4a_glu {
            self.dispatch(
                p_dp4a,
                &[slab, q_buf, m_buf, y_buf],
                push,
                push.rows.div_ceil(8).min(65535),
                push.batch.div_ceil(4),
                1,
            )
        } else {
            let x_stride_v4 = push.cols / 4;
            let token_macs = 2u64 * (push.rows as u64) * (push.cols as u64);
            let mut accum_macs = 0u64;
            for t in 0..push.batch {
                self.pace_fallback_gemv(&mut accum_macs, token_macs)?;
                self.cmd_q2g32_gemv_glu(
                    slab,
                    x_buf,
                    y_buf,
                    &crate::ops::Q2g32GemvGluPush {
                        rows: push.rows,
                        cols: push.cols,
                        g_qs_word_off: push.g_qs_word_off,
                        g_sc_word_off: push.g_sc_word_off,
                        u_qs_word_off: push.u_qs_word_off,
                        u_sc_word_off: push.u_sc_word_off,
                        x_vec4_off: x_vec4_off + t * x_stride_v4,
                        y_f32_off: push.y_f32_off + t * push.y_row_stride,
                        mode: 0,
                    },
                )?;
            }
            Ok(())
        }
    }

    pub fn cmd_fwht(
        &self,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        x_f32_off: u32,
        y_f32_off: u32,
        total_elems: u32,
        had_log2: u32,
    ) -> Result<(), String> {
        if had_log2 == 0 || total_elems == 0 {
            return Ok(());
        }
        debug_assert!(had_log2 == 6 || had_log2 == 7);
        let total_blocks = total_elems >> had_log2;
        self.dispatch(
            &self.p_fwht,
            &[x_buf, y_buf],
            &crate::ops::FwhtPush {
                total_blocks,
                x_f32_off,
                y_f32_off,
                had_log2,
            },
            total_blocks.min(65535),
            1,
            1,
        )
    }

    pub fn cmd_quant_act(
        &self,
        x_buf: &VkBuf,
        q_buf: &VkBuf,
        m_buf: &VkBuf,
        x_f32_off: u32,
        q_word_off: u32,
        meta_vec2_off: u32,
        total_elems: u32,
        had_log2: u32,
    ) -> Result<(), String> {
        if total_elems == 0 {
            return Ok(());
        }
        if had_log2 == 0 {
            let total_groups = total_elems >> 5;
            self.dispatch(
                &self.p_quant_act,
                &[x_buf, q_buf, m_buf],
                &crate::ops::QuantActPush {
                    total_groups,
                    x_vec4_off: x_f32_off / 4,
                    q_word_off,
                    meta_vec2_off,
                },
                total_groups.div_ceil(8),
                1,
                1,
            )
        } else {
            debug_assert!(had_log2 == 6 || had_log2 == 7);
            let total_blocks = total_elems >> had_log2;
            self.dispatch(
                &self.p_quant_act_had,
                &[x_buf, q_buf, m_buf],
                &crate::ops::QuantActHadPush {
                    total_blocks,
                    x_f32_off,
                    q_word_off,
                    meta_vec2_off,
                    had_log2,
                },
                total_blocks.min(65535),
                1,
                1,
            )
        }
    }

    pub fn cmd_q2g32_gemv(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        push: &crate::ops::Q2g32GemvPush,
    ) -> Result<(), String> {
        if push.rows == 0 {
            return Ok(());
        }
        self.dispatch(
            &self.p_q2g32_gemv,
            &[slab, x_buf, y_buf],
            push,
            push.rows.div_ceil(16).min(65535),
            1,
            1,
        )
    }

    pub fn cmd_q2g32_gemv_glu(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        push: &crate::ops::Q2g32GemvGluPush,
    ) -> Result<(), String> {
        if push.rows == 0 {
            return Ok(());
        }
        self.dispatch(
            &self.p_q2g32_gemv_glu,
            &[slab, x_buf, y_buf],
            push,
            push.rows.div_ceil(4).min(65535),
            1,
            1,
        )
    }

    pub fn cmd_q2g32_gemm_dp4a_tiled(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        q_buf: &VkBuf,
        m_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        push: &crate::ops::Q2GemmDp4aPush,
    ) -> Result<(), String> {
        if push.rows == 0 || push.batch == 0 {
            return Ok(());
        }
        if push.batch >= 8
            && let Some(p_tiled) = &self.p_q2g32_gemm_dp4a_tiled
        {
            return self.dispatch(
                p_tiled,
                &[slab, q_buf, m_buf, y_buf],
                push,
                push.rows.div_ceil(32).min(65535),
                push.batch.div_ceil(32),
                1,
            );
        }
        if let Some(p_dp4a) = &self.p_q2g32_trunk_gemm_dp4a {
            self.dispatch(
                p_dp4a,
                &[slab, q_buf, m_buf, y_buf],
                push,
                push.rows.div_ceil(4).min(65535),
                push.batch.div_ceil(4),
                1,
            )
        } else if let Some(p_tiled) = &self.p_q2g32_gemm_dp4a_tiled {
            self.dispatch(
                p_tiled,
                &[slab, q_buf, m_buf, y_buf],
                push,
                push.rows.div_ceil(32).min(65535),
                push.batch.div_ceil(32),
                1,
            )
        } else {
            let x_stride_v4 = push.cols / 4;
            let token_macs = (push.rows as u64) * (push.cols as u64);
            let mut accum_macs = 0u64;
            for t in 0..push.batch {
                self.pace_fallback_gemv(&mut accum_macs, token_macs)?;
                self.cmd_q2g32_gemv(
                    slab,
                    x_buf,
                    y_buf,
                    &crate::ops::Q2g32GemvPush {
                        rows: push.rows,
                        cols: push.cols,
                        qs_word_off: push.qs_word_off,
                        sc_word_off: push.sc_word_off,
                        x_vec4_off: x_vec4_off + t * x_stride_v4,
                        y_f32_off: push.y_f32_off + t * push.y_row_stride,
                        alpha: 1.0,
                        add_to_y: 0,
                    },
                )?;
            }
            Ok(())
        }
    }

    pub fn cmd_q2g64_gemv(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        push: &crate::ops::Q2g32GemvPush,
    ) -> Result<(), String> {
        if push.rows == 0 {
            return Ok(());
        }
        self.dispatch(
            &self.p_q2g64_gemv,
            &[slab, x_buf, y_buf],
            push,
            push.rows.div_ceil(4).min(65535),
            1,
            1,
        )
    }

    pub fn cmd_q2g64_gemv_glu(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        push: &crate::ops::Q2g32GemvGluPush,
    ) -> Result<(), String> {
        if push.rows == 0 {
            return Ok(());
        }
        self.dispatch(
            &self.p_q2g64_gemv_glu,
            &[slab, x_buf, y_buf],
            push,
            push.rows.div_ceil(4).min(65535),
            1,
            1,
        )
    }

    pub fn cmd_q2g64_gemm_dp4a_tiled(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        q_buf: &VkBuf,
        m_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        push: &crate::ops::Q2GemmDp4aPush,
    ) -> Result<(), String> {
        if push.rows == 0 || push.batch == 0 {
            return Ok(());
        }
        if push.batch >= 8
            && let Some(p_tiled) = &self.p_q2g64_gemm_dp4a_tiled
        {
            return self.dispatch(
                p_tiled,
                &[slab, q_buf, m_buf, y_buf],
                push,
                push.rows.div_ceil(32).min(65535),
                push.batch.div_ceil(32),
                1,
            );
        }
        if let Some(p_dp4a) = &self.p_q2g64_gemm_dp4a {
            self.dispatch(
                p_dp4a,
                &[slab, q_buf, m_buf, y_buf],
                push,
                push.rows.div_ceil(4).min(65535),
                push.batch.div_ceil(4),
                1,
            )
        } else if let Some(p_tiled) = &self.p_q2g64_gemm_dp4a_tiled {
            self.dispatch(
                p_tiled,
                &[slab, q_buf, m_buf, y_buf],
                push,
                push.rows.div_ceil(32).min(65535),
                push.batch.div_ceil(32),
                1,
            )
        } else {
            let x_stride_v4 = push.cols / 4;
            let token_macs = (push.rows as u64) * (push.cols as u64);
            let mut accum_macs = 0u64;
            for t in 0..push.batch {
                self.pace_fallback_gemv(&mut accum_macs, token_macs)?;
                self.cmd_q2g64_gemv(
                    slab,
                    x_buf,
                    y_buf,
                    &crate::ops::Q2g32GemvPush {
                        rows: push.rows,
                        cols: push.cols,
                        qs_word_off: push.qs_word_off,
                        sc_word_off: push.sc_word_off,
                        x_vec4_off: x_vec4_off + t * x_stride_v4,
                        y_f32_off: push.y_f32_off + t * push.y_row_stride,
                        alpha: 1.0,
                        add_to_y: 0,
                    },
                )?;
            }
            Ok(())
        }
    }

    pub fn prepare_batch_input(
        &self,
        act_buf: &VkBuf,
        q_buf: &VkBuf,
        m_buf: &VkBuf,
        x_f32_off: u32,
        rot_f32_off: u32,
        cols: u32,
        batch: u32,
        had_log2: u32,
        mats: &[&MatSlice],
    ) -> Result<u32, String> {
        let any_dp4a = mats.iter().any(|m| m.needs_dp4a_quant(self, batch));
        let any_f32 = mats.iter().any(|m| m.needs_f32_gemm_input(self, batch));
        let total_elems = batch * cols;
        if had_log2 == 0 {
            if any_dp4a {
                self.cmd_quant_act(act_buf, q_buf, m_buf, x_f32_off, 0, 0, total_elems, 0)?;
                self.barrier();
            }
            Ok(x_f32_off)
        } else if any_dp4a && !any_f32 {
            self.cmd_quant_act(act_buf, q_buf, m_buf, x_f32_off, 0, 0, total_elems, had_log2)?;
            self.barrier();
            Ok(x_f32_off)
        } else {
            self.cmd_fwht(act_buf, act_buf, x_f32_off, rot_f32_off, total_elems, had_log2)?;
            self.barrier();
            if any_dp4a {
                self.cmd_quant_act(act_buf, q_buf, m_buf, rot_f32_off, 0, 0, total_elems, 0)?;
                self.barrier();
            }
            Ok(rot_f32_off)
        }
    }

    pub fn dispatch_fitq_mat(
        &self,
        slab: &VkBuf,
        mat: &MatSlice,
        x_buf: &VkBuf,
        rot_buf: &VkBuf,
        y_buf: &VkBuf,
        x_f32_off: u32,
        rot_f32_off: u32,
        y_f32_off: u32,
        batch: u32,
        y_row_stride: u32,
    ) -> Result<(), String> {
        if mat.rows == 0 || batch == 0 {
            return Ok(());
        }
        if mat.kind != MatKind::Fitq {
            return Err(format!(
                "dispatch_fitq_mat requires MatKind::Fitq, got {:?}",
                mat.kind
            ));
        }
        if mat.fitq.rot_in == 0 || mat.fitq.rot_out == 0 {
            return Err(format!(
                "dispatch_fitq_mat invalid FITQ rotation rot_in={} rot_out={}",
                mat.fitq.rot_in, mat.fitq.rot_out
            ));
        }
        if !mat.cols.is_multiple_of(mat.fitq.rot_in)
            || !mat.rows.is_multiple_of(mat.fitq.rot_out)
        {
            return Err(format!(
                "dispatch_fitq_mat shape {}x{} not divisible by rot_out={} rot_in={}",
                mat.rows, mat.cols, mat.fitq.rot_out, mat.fitq.rot_in
            ));
        }
        if mat.fitq.rot_out > 1 && y_row_stride != mat.rows {
            return Err(format!(
                "FITQ rot_out={} requires y_row_stride ({y_row_stride}) == rows ({})",
                mat.fitq.rot_out, mat.rows
            ));
        }
        let gx_cap = self.max_compute_workgroup_count[0].clamp(1, 65535);
        let (gemm_x_buf, gemm_x_off) = if mat.fitq.rot_in > 1 {
            let nb = batch * (mat.cols / mat.fitq.rot_in);
            self.dispatch(
                &self.p_fitq_fwht,
                &[x_buf, rot_buf, slab, x_buf],
                &FitqFwhtPush {
                    total_blocks: nb,
                    block_size: mat.fitq.rot_in,
                    vec_len: mat.cols,
                    x_f32_off,
                    y_f32_off: rot_f32_off,
                    signs_word_off: mat.fitq.in_signs_word_off,
                    idx_off: 0xFFFF_FFFF,
                    mode: 1,
                    batch,
                },
                nb.min(gx_cap),
                1,
                1,
            )?;
            self.barrier();
            (rot_buf, rot_f32_off)
        } else {
            (x_buf, x_f32_off)
        };
        if mat.fitq.code_id < 15 {
            self.dispatch(
                &self.p_fitq_dense_gemm,
                &[slab, gemm_x_buf, y_buf],
                &FitqGemmPush {
                    rows: mat.rows,
                    cols: mat.cols,
                    streams_word_off: mat.qs_word_off,
                    srow_word_off: mat.sc_word_off,
                    code_id: mat.fitq.code_id,
                    unit_bits: mat.fitq.unit_bits,
                    x_f32_off: gemm_x_off,
                    y_f32_off,
                    batch,
                    y_row_stride,
                    x_row_stride: mat.cols,
                },
                mat.rows.div_ceil(512),
                batch.div_ceil(8),
                1,
            )?;
        } else {
            self.dispatch(
                &self.p_fitq_gemm,
                &[slab, gemm_x_buf, y_buf],
                &FitqGemmPush {
                    rows: mat.rows,
                    cols: mat.cols,
                    streams_word_off: mat.qs_word_off,
                    srow_word_off: mat.sc_word_off,
                    code_id: mat.fitq.code_id,
                    unit_bits: mat.fitq.unit_bits,
                    x_f32_off: gemm_x_off,
                    y_f32_off,
                    batch,
                    y_row_stride,
                    x_row_stride: mat.cols,
                },
                mat.rows.div_ceil(16),
                batch,
                1,
            )?;
        }
        if mat.fitq.rot_out > 1 {
            self.barrier();
            let nb = batch * (mat.rows / mat.fitq.rot_out);
            self.dispatch(
                &self.p_fitq_fwht,
                &[y_buf, y_buf, slab, y_buf],
                &FitqFwhtPush {
                    total_blocks: nb,
                    block_size: mat.fitq.rot_out,
                    vec_len: mat.rows,
                    x_f32_off: y_f32_off,
                    y_f32_off,
                    signs_word_off: mat.fitq.out_signs_word_off,
                    idx_off: 0xFFFF_FFFF,
                    mode: 2,
                    batch,
                },
                nb.min(gx_cap),
                1,
                1,
            )?;
        }
        Ok(())
    }

    pub fn dispatch_mat_gemm(
        &self,
        slab: &VkBuf,
        mat: &MatSlice,
        rows_override: Option<u32>,
        x_buf: &VkBuf,
        q_buf: &VkBuf,
        m_buf: &VkBuf,
        y_buf: &VkBuf,
        x_f32_off: u32,
        y_f32_off: u32,
        batch: u32,
        y_row_stride: u32,
    ) -> Result<(), String> {
        let rows = rows_override.unwrap_or(mat.rows);
        if rows == 0 || batch == 0 {
            return Ok(());
        }
        match mat.kind {
            MatKind::Q2G64 => self.cmd_q2g64_gemm_dp4a_tiled(
                slab,
                x_buf,
                q_buf,
                m_buf,
                y_buf,
                x_f32_off / 4,
                &crate::ops::Q2GemmDp4aPush {
                    rows,
                    cols: mat.cols,
                    qs_word_off: mat.qs_word_off,
                    sc_word_off: mat.sc_word_off,
                    q_uvec4_off: 0,
                    meta_vec2_off: 0,
                    y_f32_off,
                    batch,
                    y_row_stride,
                },
            ),
            MatKind::Q2G32 => self.cmd_q2g32_gemm_dp4a_tiled(
                slab,
                x_buf,
                q_buf,
                m_buf,
                y_buf,
                x_f32_off / 4,
                &crate::ops::Q2GemmDp4aPush {
                    rows,
                    cols: mat.cols,
                    qs_word_off: mat.qs_word_off,
                    sc_word_off: mat.sc_word_off,
                    q_uvec4_off: 0,
                    meta_vec2_off: 0,
                    y_f32_off,
                    batch,
                    y_row_stride,
                },
            ),
            MatKind::Q3G32 => self.cmd_q3g32_gemm_dp4a_tiled(
                slab,
                x_buf,
                q_buf,
                m_buf,
                y_buf,
                x_f32_off / 4,
                &Q3g32GemmDp4aPush {
                    rows,
                    cols: mat.cols,
                    qs_word_off: mat.qs_word_off,
                    hi1_word_off: mat.hi1_word_off,
                    sc_word_off: mat.sc_word_off,
                    q_uvec4_off: 0,
                    meta_vec2_off: 0,
                    y_f32_off,
                    batch,
                    y_row_stride,
                },
            ),
            MatKind::Q4G32 => {
                if batch >= 8 {
                    if let Some(p_f16) = &self.p_q4_gemm_f16 {
                        return self.dispatch(
                            p_f16,
                            &[slab, x_buf, y_buf],
                            &crate::ops::Q4GemmPush {
                                rows,
                                cols: mat.cols,
                                qs_word_off: mat.qs_word_off,
                                sc_word_off: mat.sc_word_off,
                                x_vec4_off: x_f32_off / 4,
                                y_f32_off,
                                batch,
                                y_row_stride,
                            },
                            rows.div_ceil(32).min(65535),
                            batch.div_ceil(32),
                            1,
                        );
                    }
                    if let Some(p_tiled) = &self.p_q4_gemm_dp4a_tiled {
                        return self.dispatch(
                            p_tiled,
                            &[slab, q_buf, m_buf, y_buf],
                            &crate::ops::Q4GemmDp4aPush {
                                rows,
                                cols: mat.cols,
                                qs_word_off: mat.qs_word_off,
                                sc_word_off: mat.sc_word_off,
                                q_uvec4_off: 0,
                                meta_vec2_off: 0,
                                y_f32_off,
                                batch,
                                y_row_stride,
                            },
                            rows.div_ceil(32).min(65535),
                            batch.div_ceil(32),
                            1,
                        );
                    }
                }
                let gy = batch.div_ceil(4);
                if let Some(p_dp4a) = &self.p_q4_gemm_dp4a {
                    self.dispatch(
                        p_dp4a,
                        &[slab, q_buf, m_buf, y_buf],
                        &crate::ops::Q4GemmDp4aPush {
                            rows,
                            cols: mat.cols,
                            qs_word_off: mat.qs_word_off,
                            sc_word_off: mat.sc_word_off,
                            q_uvec4_off: 0,
                            meta_vec2_off: 0,
                            y_f32_off,
                            batch,
                            y_row_stride,
                        },
                        rows.div_ceil(4).min(65535),
                        gy,
                        1,
                    )
                } else {
                    self.dispatch(
                        &self.p_q4_gemm,
                        &[slab, x_buf, y_buf],
                        &crate::ops::Q4GemmPush {
                            rows,
                            cols: mat.cols,
                            qs_word_off: mat.qs_word_off,
                            sc_word_off: mat.sc_word_off,
                            x_vec4_off: x_f32_off / 4,
                            y_f32_off,
                            batch,
                            y_row_stride,
                        },
                        rows.div_ceil(4).min(65535),
                        gy,
                        1,
                    )
                }
            }
            MatKind::Fitq => Err("FITQ matrix requires dispatch_fitq_mat".into()),
        }
    }

    pub fn dispatch_mat_gemv(
        &self,
        slab: &VkBuf,
        mat: &MatSlice,
        rows_override: Option<u32>,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        y_f32_off: u32,
        alpha: f32,
        add_to_y: u32,
    ) -> Result<(), String> {
        let rows = rows_override.unwrap_or(mat.rows);
        match mat.kind {
            MatKind::Q2G64 => self.cmd_q2g64_gemv(
                slab,
                x_buf,
                y_buf,
                &crate::ops::Q2g32GemvPush {
                    rows,
                    cols: mat.cols,
                    qs_word_off: mat.qs_word_off,
                    sc_word_off: mat.sc_word_off,
                    x_vec4_off,
                    y_f32_off,
                    alpha,
                    add_to_y,
                },
            ),
            MatKind::Q2G32 => self.cmd_q2g32_gemv(
                slab,
                x_buf,
                y_buf,
                &crate::ops::Q2g32GemvPush {
                    rows,
                    cols: mat.cols,
                    qs_word_off: mat.qs_word_off,
                    sc_word_off: mat.sc_word_off,
                    x_vec4_off,
                    y_f32_off,
                    alpha,
                    add_to_y,
                },
            ),
            MatKind::Q3G32 => self.cmd_q3g32_gemv(
                slab,
                x_buf,
                y_buf,
                &Q3g32GemvPush {
                    rows,
                    cols: mat.cols,
                    qs_word_off: mat.qs_word_off,
                    hi1_word_off: mat.hi1_word_off,
                    sc_word_off: mat.sc_word_off,
                    x_vec4_off,
                    y_f32_off,
                    alpha,
                    add_to_y,
                },
            ),
            MatKind::Q4G32 => self.dispatch_q4_gemv(
                slab,
                x_buf,
                y_buf,
                &crate::ops::Q4GemvPush {
                    rows,
                    cols: mat.cols,
                    qs_word_off: mat.qs_word_off,
                    sc_word_off: mat.sc_word_off,
                    x_vec4_off,
                    y_f32_off,
                    alpha,
                    add_to_y,
                },
            ),
            MatKind::Fitq => Err("FITQ matrix requires dispatch_fitq_mat".into()),
        }
    }

    pub fn dispatch_mat_gemv_glu(
        &self,
        slab: &VkBuf,
        gate: &MatSlice,
        up: &MatSlice,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        y_f32_off: u32,
        tmp_up_f32_off: u32,
        mode: u32,
    ) -> Result<(), String> {
        if gate.kind == up.kind {
            match gate.kind {
                MatKind::Q2G64 => self.cmd_q2g64_gemv_glu(
                    slab,
                    x_buf,
                    y_buf,
                    &crate::ops::Q2g32GemvGluPush {
                        rows: gate.rows,
                        cols: gate.cols,
                        g_qs_word_off: gate.qs_word_off,
                        g_sc_word_off: gate.sc_word_off,
                        u_qs_word_off: up.qs_word_off,
                        u_sc_word_off: up.sc_word_off,
                        x_vec4_off,
                        y_f32_off,
                        mode,
                    },
                ),
                MatKind::Q2G32 => self.cmd_q2g32_gemv_glu(
                    slab,
                    x_buf,
                    y_buf,
                    &crate::ops::Q2g32GemvGluPush {
                        rows: gate.rows,
                        cols: gate.cols,
                        g_qs_word_off: gate.qs_word_off,
                        g_sc_word_off: gate.sc_word_off,
                        u_qs_word_off: up.qs_word_off,
                        u_sc_word_off: up.sc_word_off,
                        x_vec4_off,
                        y_f32_off,
                        mode,
                    },
                ),
                MatKind::Q3G32 => self.cmd_q3g32_gemv_glu(
                    slab,
                    x_buf,
                    y_buf,
                    &Q3g32GemvGluPush {
                        rows: gate.rows,
                        cols: gate.cols,
                        g_qs_word_off: gate.qs_word_off,
                        g_hi1_word_off: gate.hi1_word_off,
                        g_sc_word_off: gate.sc_word_off,
                        u_qs_word_off: up.qs_word_off,
                        u_hi1_word_off: up.hi1_word_off,
                        u_sc_word_off: up.sc_word_off,
                        x_vec4_off,
                        y_f32_off,
                        mode,
                    },
                ),
                MatKind::Q4G32 => self.dispatch_q4_gemv_glu(
                    slab,
                    x_buf,
                    y_buf,
                    &crate::ops::Q4GemvGluPush {
                        rows: gate.rows,
                        cols: gate.cols,
                        g_qs_word_off: gate.qs_word_off,
                        g_sc_word_off: gate.sc_word_off,
                        u_qs_word_off: up.qs_word_off,
                        u_sc_word_off: up.sc_word_off,
                        x_vec4_off,
                        y_f32_off,
                        mode,
                    },
                ),
                MatKind::Fitq => Err("FITQ matrix requires dispatch_fitq_mat".into()),
            }
        } else {
            self.dispatch_mat_gemv(slab, gate, None, x_buf, y_buf, x_vec4_off, y_f32_off, 1.0, 0)?;
            self.dispatch_mat_gemv(slab, up, None, x_buf, y_buf, x_vec4_off, tmp_up_f32_off, 1.0, 0)?;
            self.barrier();
            self.dispatch(
                &self.p_act_mul,
                &[y_buf, y_buf, y_buf],
                &crate::ops::ActMulPush {
                    count: gate.rows,
                    a_off: y_f32_off,
                    b_off: tmp_up_f32_off,
                    d_off: y_f32_off,
                    mode,
                    alpha: 1.0,
                    b_stride: 0,
                },
                gate.rows.div_ceil(64),
                1,
                1,
            )
        }
    }
}
