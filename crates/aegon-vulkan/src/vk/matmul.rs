//! Matmul, activation quantizer and FWHT dispatch.

use super::*;

impl VkContext {
    /// (`n_groups=8`, 8x lane utilization on Gemma 4 `ple_proj`), and register-diet MLP-4 64-lane
    /// `p_q4_gemv` elsewhere (full `flat16` opt-in via `AEGON_VK_FLAT_GEMV=2`).
    pub fn dispatch_q4_gemv(
        &self,
        slab: &VkBuf,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        push: &crate::ops::Q4GemvPush,
    ) -> Result<(), String> {
        let n_groups = push.cols >> 5;
        if n_groups == 8 && (push.rows & 31) == 0 && !self.f16_decode {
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
            ((push.rows + 3) / 4).min(65535),
            1,
            1,
        )
    }

    /// Smart fused gate+up+GLU Q4_G32 GEMV dispatcher (2-row register-diet MLP-4 default;
    /// `flat16` opt-in via `AEGON_VK_FLAT_GEMV=2`).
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
            ((push.rows + 3) / 4).min(65535),
            1,
            1,
        )
    }

    /// Dispatch Q3_G32 (3.500 bpw planar SoA) single-token GEMV (`vk_q3g32_gemv.spv`, 4 rows/WG).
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
            ((push.rows + 3) / 4).min(65535),
            1,
            1,
        )
    }

    /// Dispatch fused gate+up+SiLU/GeLU Q3_G32 GEMV (`vk_q3g32_gemv_glu.spv`).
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
            ((push.rows + 3) / 4).min(65535),
            1,
            1,
        )
    }

    /// Dispatch INT8 DP4A Q3_G32 GEMM: uses 32x32 tiled (`vk_q3g32_gemm_dp4a_tiled.spv`) for
    /// `batch >= 8` prefill and 4x4 untiled (`vk_q3g32_gemm_dp4a.spv`) for `batch = 2..7` speculative
    /// verification (8x higher WG occupancy on Adreno 750!). Falls back to per-token `cmd_q3g32_gemv`.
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
        if push.batch >= 8 {
            if let Some(p_tiled) = &self.p_q3g32_gemm_dp4a_tiled {
                return self.dispatch(
                    p_tiled,
                    &[slab, q_buf, m_buf, y_buf],
                    push,
                    ((push.rows + 31) / 32).min(65535),
                    (push.batch + 31) / 32,
                    1,
                );
            }
        }
        if let Some(p_dp4a) = &self.p_q3g32_gemm_dp4a {
            self.dispatch(
                p_dp4a,
                &[slab, q_buf, m_buf, y_buf],
                push,
                ((push.rows + 3) / 4).min(65535),
                (push.batch + 3) / 4,
                1,
            )
        } else if let Some(p_tiled) = &self.p_q3g32_gemm_dp4a_tiled {
            self.dispatch(
                p_tiled,
                &[slab, q_buf, m_buf, y_buf],
                push,
                ((push.rows + 31) / 32).min(65535),
                (push.batch + 31) / 32,
                1,
            )
        } else {
            let x_stride_v4 = push.cols / 4;
            for t in 0..push.batch {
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

    /// Dispatch Q2_G32 INT8 DP4A GEMM (`vk_q2g32_gemm_dp4a.spv`: 16 rows x 4 tokens/WG,
    /// 100% lane utilization on both cols=512 and cols=2048). Falls back cleanly to per-token
    /// `vk_q2g32_gemv.spv` on Vulkan 1.1 devices without DP4A.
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
                ((push.rows + 15) / 16).min(65535),
                (push.batch + 3) / 4,
                1,
            )
        } else {
            let x_stride_v4 = push.cols / 4;
            for t in 0..push.batch {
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

    /// Dispatch fused gate+up+SiLU Q2_G32 INT8 DP4A GEMM (`vk_q2g32_gemm_dp4a_glu.spv`:
    /// 8 rows x 4 tokens/WG). Falls back to per-token `vk_q2g32_gemv_glu.spv` on Vulkan 1.1.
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
                ((push.rows + 7) / 8).min(65535),
                (push.batch + 3) / 4,
                1,
            )
        } else {
            let x_stride_v4 = push.cols / 4;
            for t in 0..push.batch {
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

    /// Dispatch block-diagonal FP32 FWHT (`had_log2 = 6` -> B=64, `had_log2 = 7` -> B=128).
    /// No-op if `had_log2 == 0` or `total_elems == 0`. Supports both out-of-place and in-place.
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

    /// Quantize FP32 activations into `Q8_G32` (`q_buf` + `m_buf`), fusing online FWHT rotation
    /// into a single dispatch (`vk_quant_act_had.spv`) whenever `had_log2 > 0`.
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
                (total_groups + 7) / 8,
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

    /// Dispatch Q2_G32 (2.500 bpw SoA) single-token GEMV (`vk_q2g32_gemv.spv`, 16 rows/WG).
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
            ((push.rows + 15) / 16).min(65535),
            1,
            1,
        )
    }

    /// Dispatch fused gate+up+SiLU/GeLU Q2_G32 GEMV (`vk_q2g32_gemv_glu.spv`).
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
            ((push.rows + 3) / 4).min(65535),
            1,
            1,
        )
    }

    /// Dispatch INT8 DP4A Q2_G32 GEMM (32x32 tiled for `batch >= 8`, 4x4 `vk_q2g32_trunk_gemm_dp4a`
    /// for `batch = 2..7`, per-token `cmd_q2g32_gemv` fallback when DP4A is unavailable).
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
        if push.batch >= 8 {
            if let Some(p_tiled) = &self.p_q2g32_gemm_dp4a_tiled {
                return self.dispatch(
                    p_tiled,
                    &[slab, q_buf, m_buf, y_buf],
                    push,
                    ((push.rows + 31) / 32).min(65535),
                    (push.batch + 31) / 32,
                    1,
                );
            }
        }
        if let Some(p_dp4a) = &self.p_q2g32_trunk_gemm_dp4a {
            self.dispatch(
                p_dp4a,
                &[slab, q_buf, m_buf, y_buf],
                push,
                ((push.rows + 3) / 4).min(65535),
                (push.batch + 3) / 4,
                1,
            )
        } else if let Some(p_tiled) = &self.p_q2g32_gemm_dp4a_tiled {
            self.dispatch(
                p_tiled,
                &[slab, q_buf, m_buf, y_buf],
                push,
                ((push.rows + 31) / 32).min(65535),
                (push.batch + 31) / 32,
                1,
            )
        } else {
            let x_stride_v4 = push.cols / 4;
            for t in 0..push.batch {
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

    /// Dispatch Q2_G64 (2.250 bpw SoA) single-token GEMV (`vk_q2g64_gemv.spv`, 4 rows/WG).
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
            ((push.rows + 3) / 4).min(65535),
            1,
            1,
        )
    }

    /// Dispatch fused gate+up+SiLU/GeLU Q2_G64 GEMV (`vk_q2g64_gemv_glu.spv`).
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
            ((push.rows + 3) / 4).min(65535),
            1,
            1,
        )
    }

    /// Dispatch INT8 DP4A Q2_G64 GEMM (32x32 tiled for `batch >= 8`, 4x4 for `batch = 2..7`,
    /// per-token `cmd_q2g64_gemv` fallback when DP4A is unavailable).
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
        if push.batch >= 8 {
            if let Some(p_tiled) = &self.p_q2g64_gemm_dp4a_tiled {
                return self.dispatch(
                    p_tiled,
                    &[slab, q_buf, m_buf, y_buf],
                    push,
                    ((push.rows + 31) / 32).min(65535),
                    (push.batch + 31) / 32,
                    1,
                );
            }
        }
        if let Some(p_dp4a) = &self.p_q2g64_gemm_dp4a {
            self.dispatch(
                p_dp4a,
                &[slab, q_buf, m_buf, y_buf],
                push,
                ((push.rows + 3) / 4).min(65535),
                (push.batch + 3) / 4,
                1,
            )
        } else if let Some(p_tiled) = &self.p_q2g64_gemm_dp4a_tiled {
            self.dispatch(
                p_tiled,
                &[slab, q_buf, m_buf, y_buf],
                push,
                ((push.rows + 31) / 32).min(65535),
                (push.batch + 31) / 32,
                1,
            )
        } else {
            let x_stride_v4 = push.cols / 4;
            for t in 0..push.batch {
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

    /// Prepare batched input activations (`batch * cols` floats at `x_f32_off`) for a group of matrices
    /// sharing `had_log2`. When all matrices use DP4A (the standard path), fuses FWHT + Q8_G32 quant
    /// into ONE `vk_quant_act_had` dispatch with zero extra FP32 DRAM round-trip.
    /// Returns the f32 offset to pass to `dispatch_mat_gemm` for any non-DP4A fallback consumer.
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
            // Hot path: fuse FWHT + Q8_G32 quant into a single dispatch!
            self.cmd_quant_act(act_buf, q_buf, m_buf, x_f32_off, 0, 0, total_elems, had_log2)?;
            self.barrier();
            Ok(x_f32_off)
        } else {
            // Fallback path when at least one consumer needs rotated FP32 (e.g. non-DP4A or Q4 F16 GEMM)
            self.cmd_fwht(act_buf, act_buf, x_f32_off, rot_f32_off, total_elems, had_log2)?;
            self.barrier();
            if any_dp4a {
                self.cmd_quant_act(act_buf, q_buf, m_buf, rot_f32_off, 0, 0, total_elems, 0)?;
                self.barrier();
            }
            Ok(rot_f32_off)
        }
    }

    /// Unified mixed-precision batched GEMM dispatcher (`Q4_G32`, `Q3_G32`, `Q2_G32`, `Q2_G64`).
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
                            ((rows + 31) / 32).min(65535),
                            (batch + 31) / 32,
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
                            ((rows + 31) / 32).min(65535),
                            (batch + 31) / 32,
                            1,
                        );
                    }
                }
                let gy = (batch + 3) / 4;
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
                        ((rows + 3) / 4).min(65535),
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
                        ((rows + 3) / 4).min(65535),
                        gy,
                        1,
                    )
                }
            }
        }
    }

    /// Unified mixed-precision single-token GEMV dispatcher (`Q4_G32`, `Q3_G32`, `Q2_G32`, `Q2_G64`).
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
        }
    }

    /// Unified mixed-precision fused gate+up+GLU dispatcher (`Q4_G32`, `Q3_G32`, `Q2_G32`, `Q2_G64`,
    /// or safe mixed fallback).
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
                (gate.rows + 63) / 64,
                1,
                1,
            )
        }
    }
}
