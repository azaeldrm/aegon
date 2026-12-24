//! Bit-exact batched matmuls for speculative verify: kernel variants, lazily built pipelines and dispatch.

use super::*;

/// Runtime-selectable Q4_G32 B=5..16 DP4A verify kernel variant (`AEGON_VK_Q4_VERIFY_B16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4VerifyB16Variant {
    /// 64-lane coalesced register-accumulator kernel (4 rows plain / 2 GLU, 4.25 KB write-once LDS, TB in {8, 12, 16}).
    Lane,
    /// Legacy B=5..8 baseline (`vk_q4_verify_dp4a_b8`, chunked B<=4 fallback for B=9..16).
    B8,
}

impl Q4VerifyB16Variant {
    pub const ALL: &'static [Q4VerifyB16Variant] = &[
        Q4VerifyB16Variant::Lane,
        Q4VerifyB16Variant::B8,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Lane => "lane",
            Self::B8 => "b8",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lane" => Some(Self::Lane),
            "b8" => Some(Self::B8),
            _ => None,
        }
    }

    /// The variant named by `AEGON_VK_Q4_VERIFY_B16`, or `None` for the default (`Lane`).
    pub fn from_env() -> Result<Option<Self>, String> {
        match std::env::var("AEGON_VK_Q4_VERIFY_B16") {
            Ok(v) if !v.trim().is_empty() => Self::parse(&v).map(Some).ok_or_else(|| {
                format!("unknown AEGON_VK_Q4_VERIFY_B16='{v}'; expected lane or b8")
            }),
            _ => Ok(None),
        }
    }
}

/// Runtime-selectable Q3_G32 & Q4_G32 verify kernel candidate (`AEGON_VK_VERIFY_KERNEL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyKernel {
    Cur,
    Dp4a,
}

impl VerifyKernel {
    pub const ALL: &'static [VerifyKernel] = &[
        VerifyKernel::Cur,
        VerifyKernel::Dp4a,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Cur => "cur",
            Self::Dp4a => "dp4a",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cur" => Some(Self::Cur),
            "dp4a" => Some(Self::Dp4a),
            _ => None,
        }
    }

    /// The kernel named by `AEGON_VK_VERIFY_KERNEL`, or `None` to choose by device.
    pub fn from_env() -> Result<Option<Self>, String> {
        match std::env::var("AEGON_VK_VERIFY_KERNEL") {
            Ok(v) if !v.trim().is_empty() => Self::parse(&v).map(Some).ok_or_else(|| {
                format!("unknown AEGON_VK_VERIFY_KERNEL='{v}'; expected cur or dp4a")
            }),
            _ => Ok(None),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PipelineStat {
    pub name: String,
    pub value: String,
}

#[derive(Clone, Debug)]
pub struct PipelineExecReport {
    pub name: String,
    pub subgroup_size: u32,
    pub stats: Vec<PipelineStat>,
}

pub struct VerifyCandidatePipelines {
    pub kind: VerifyKernel,
    pub q4_gemm: [VkPipelineObj; 5],
    pub q4_glu: [VkPipelineObj; 5],
    pub q3_gemm: [VkPipelineObj; 5],
    pub q3_glu: [VkPipelineObj; 5],
}

#[derive(Default)]
pub(super) struct Dp4aB8Pipelines {
    // Indexed by `batch - 5` for legacy specialized T_SPEC in 5..=8; lazily compiled on first use.
    pub(super) q4_gemm: [Option<VkPipelineObj>; 4],
    pub(super) q4_glu: [Option<VkPipelineObj>; 4],
    pub(super) q3_gemm: [Option<VkPipelineObj>; 4],
    pub(super) q3_glu: [Option<VkPipelineObj>; 4],
    // Indexed by `n_tb - 2` for Q4 B=5..16 (N_TB in 2..=4 => TB in {8, 12, 16}); lazily compiled.
    pub(super) q4_lane_gemm: [Option<VkPipelineObj>; 3],
    pub(super) q4_lane_glu: [Option<VkPipelineObj>; 3],
}

impl VkContext {
    fn ensure_verify_quant(
        &self,
        x_buf: &VkBuf,
        x_vec4_off: u32,
        cols: u32,
        batch: u32,
    ) -> Result<(), String> {
        let key = (x_buf.buffer, x_vec4_off, cols, batch);
        let last = *self.last_verify_quant.lock().unwrap();
        if last == Some(key) {
            return Ok(());
        }
        let total_groups = batch * (cols >> 5);
        let q8_bytes = (total_groups as usize) * 32;
        let meta_bytes = (total_groups as usize) * 8;
        if q8_bytes > self.verify_q8_buf.size || meta_bytes > self.verify_meta_buf.size {
            return Err(format!(
                "dp4a verify scratch too small for batch={batch} cols={cols} (need {q8_bytes}B/{meta_bytes}B)"
            ));
        }
        if last.is_some() {
            // Kernels since the last barrier may still be reading the previous input.
            self.barrier_raw();
        }
        self.dispatch(
            &self.p_quant_act_verify,
            &[x_buf, &self.verify_q8_buf, &self.verify_meta_buf],
            &crate::ops::QuantActPush {
                total_groups,
                x_vec4_off,
                q_word_off: 0,
                meta_vec2_off: 0,
            },
            (total_groups + 7) / 8,
            1,
            1,
        )?;
        self.barrier_raw();
        *self.last_verify_quant.lock().unwrap() = Some(key);
        self.has_verify_quant.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Human-readable description of the active verify kernel and Q4 B=5..16 variant.
    pub fn verify_kernel_label(&self) -> String {
        match self.verify_kernel {
            VerifyKernel::Cur => "cur".to_string(),
            VerifyKernel::Dp4a => format!("dp4a/{}", self.q4_verify_b16.name()),
        }
    }

    /// Count of lazily compiled B=5..16 dp4a verify pipelines (0 until B>=5 is dispatched).
    pub fn dp4a_b8_compiled_count(&self) -> usize {
        let g = self.dp4a_b8_pipes.lock().unwrap();
        g.q4_gemm.iter().filter(|p| p.is_some()).count()
            + g.q4_glu.iter().filter(|p| p.is_some()).count()
            + g.q3_gemm.iter().filter(|p| p.is_some()).count()
            + g.q3_glu.iter().filter(|p| p.is_some()).count()
            + g.q4_lane_gemm.iter().filter(|p| p.is_some()).count()
            + g.q4_lane_glu.iter().filter(|p| p.is_some()).count()
    }

    fn lazy_pipe_flags(&self) -> VkFlags {
        if self.capture_lazy_pipe_stats {
            VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR
        } else {
            0
        }
    }

    fn get_or_create_dp4a_b8(
        &self,
        kind: MatKind,
        glu: bool,
        batch: u32,
    ) -> Result<VkPipelineObj, String> {
        debug_assert!((5..=8).contains(&batch));
        let idx = (batch - 5) as usize;
        let mut guard = self.dp4a_b8_pipes.lock().unwrap();
        let (slot, spv, push_bytes): (&mut Option<VkPipelineObj>, &[u8], u32) = match (kind, glu) {
            (MatKind::Q4G32, false) => (
                &mut guard.q4_gemm[idx],
                SPV_Q4_VERIFY_DP4A_B8,
                std::mem::size_of::<crate::ops::VerifyDp4aPush>() as u32,
            ),
            (MatKind::Q4G32, true) => (
                &mut guard.q4_glu[idx],
                SPV_Q4_VERIFY_DP4A_GLU_B8,
                std::mem::size_of::<crate::ops::VerifyDp4aGluPush>() as u32,
            ),
            (MatKind::Q3G32, false) => (
                &mut guard.q3_gemm[idx],
                SPV_Q3G32_VERIFY_DP4A_B8,
                std::mem::size_of::<crate::ops::Q3VerifyDp4aPush>() as u32,
            ),
            (MatKind::Q3G32, true) => (
                &mut guard.q3_glu[idx],
                SPV_Q3G32_VERIFY_DP4A_GLU_B8,
                std::mem::size_of::<crate::ops::Q3VerifyDp4aGluPush>() as u32,
            ),
            _ => return Err("dp4a B=5..8 verify only applies to Q4G32/Q3G32".into()),
        };
        if let Some(p) = *slot {
            return Ok(p);
        }
        let pipe = self.create_compute_pipeline_spec_flags(spv, 4, push_bytes, &[batch], self.lazy_pipe_flags())?;
        *slot = Some(pipe);
        Ok(pipe)
    }

    fn get_or_create_q4_dp4a_b16(
        &self,
        variant: Q4VerifyB16Variant,
        glu: bool,
        n_tb: u32,
    ) -> Result<VkPipelineObj, String> {
        debug_assert!((2..=4).contains(&n_tb));
        let idx = (n_tb - 2) as usize;
        let mut guard = self.dp4a_b8_pipes.lock().unwrap();
        let (slot, spv, push_bytes): (&mut Option<VkPipelineObj>, &[u8], u32) = match (variant, glu) {
            (Q4VerifyB16Variant::Lane, false) => (
                &mut guard.q4_lane_gemm[idx],
                SPV_Q4_VERIFY_DP4A_LANE,
                std::mem::size_of::<crate::ops::VerifyDp4aPush>() as u32,
            ),
            (Q4VerifyB16Variant::Lane, true) => (
                &mut guard.q4_lane_glu[idx],
                SPV_Q4_VERIFY_DP4A_GLU_LANE,
                std::mem::size_of::<crate::ops::VerifyDp4aGluPush>() as u32,
            ),
            (Q4VerifyB16Variant::B8, _) => {
                return Err("get_or_create_q4_dp4a_b16 does not apply to B8 variant".into());
            }
        };
        if let Some(p) = *slot {
            return Ok(p);
        }
        let pipe = self.create_compute_pipeline_spec_flags(spv, 4, push_bytes, &[n_tb], self.lazy_pipe_flags())?;
        *slot = Some(pipe);
        Ok(pipe)
    }

    /// Query `VK_KHR_pipeline_executable_properties` statistics for a lazy Q4 B=5..16 DP4A variant.
    pub fn q4_b16_pipeline_stats(
        &self,
        variant: Q4VerifyB16Variant,
        glu: bool,
        batch: u32,
    ) -> Result<Vec<PipelineExecReport>, String> {
        if !self.has_dp4a || !self.has_pipe_exec_props {
            return Ok(Vec::new());
        }
        let pipe = match variant {
            Q4VerifyB16Variant::B8 => self.get_or_create_dp4a_b8(MatKind::Q4G32, glu, batch.clamp(5, 8))?,
            Q4VerifyB16Variant::Lane => {
                let n_tb = ((batch + 3) / 4).clamp(2, 4);
                self.get_or_create_q4_dp4a_b16(variant, glu, n_tb)?
            }
        };
        self.pipeline_stats(&pipe)
    }

    /// Dispatch a Q4_G32 or Q3_G32 plain verify GEMM using an explicit candidate pipeline set.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_verify_mat_with(
        &self,
        kind: VerifyKernel,
        q4_pipes: &[VkPipelineObj; 5],
        q3_pipes: &[VkPipelineObj; 5],
        slab: &VkBuf,
        mat: &MatSlice,
        rows_override: Option<u32>,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        y_f32_off: u32,
        batch: u32,
        y_row_stride: u32,
        alpha: f32,
        ple_off: u32,
        ple_stride: u32,
    ) -> Result<(), String> {
        self.dispatch_verify_mat_with_b16(
            kind,
            self.q4_verify_b16,
            q4_pipes,
            q3_pipes,
            slab,
            mat,
            rows_override,
            x_buf,
            y_buf,
            x_vec4_off,
            y_f32_off,
            batch,
            y_row_stride,
            alpha,
            ple_off,
            ple_stride,
        )
    }

    /// Dispatch a Q4_G32 or Q3_G32 plain verify GEMM with an explicit Q4 B=5..16 DP4A variant.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_verify_mat_with_b16(
        &self,
        kind: VerifyKernel,
        q4_b16: Q4VerifyB16Variant,
        q4_pipes: &[VkPipelineObj; 5],
        q3_pipes: &[VkPipelineObj; 5],
        slab: &VkBuf,
        mat: &MatSlice,
        rows_override: Option<u32>,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        y_f32_off: u32,
        batch: u32,
        y_row_stride: u32,
        alpha: f32,
        ple_off: u32,
        ple_stride: u32,
    ) -> Result<(), String> {
        let rows = rows_override.unwrap_or(mat.rows);
        if rows == 0 || batch == 0 {
            return Ok(());
        }
        let gy = (batch + 3) / 4;
        let spec_idx = if batch <= 4 { batch as usize } else { 0 };
        let gx = ((rows + 3) / 4).min(65535);
        if kind == VerifyKernel::Dp4a {
            self.ensure_verify_quant(x_buf, x_vec4_off, mat.cols, batch)?;
            return match mat.kind {
                MatKind::Q4G32 => {
                    let (pipe, eff_gx, eff_gy) = if (5..=16).contains(&batch) {
                        match q4_b16 {
                            Q4VerifyB16Variant::Lane => {
                                let n_tb = (batch + 3) / 4;
                                let p = self.get_or_create_q4_dp4a_b16(Q4VerifyB16Variant::Lane, false, n_tb)?;
                                (p, gx, 1)
                            }
                            Q4VerifyB16Variant::B8 => {
                                if batch <= 8 {
                                    (self.get_or_create_dp4a_b8(MatKind::Q4G32, false, batch)?, gx, 1)
                                } else {
                                    (q4_pipes[0], gx, gy)
                                }
                            }
                        }
                    } else {
                        (q4_pipes[spec_idx], gx, gy)
                    };
                    self.dispatch(
                        &pipe,
                        &[slab, &self.verify_q8_buf, &self.verify_meta_buf, y_buf],
                        &crate::ops::VerifyDp4aPush {
                            rows,
                            cols: mat.cols,
                            qs_word_off: mat.qs_word_off,
                            sc_word_off: mat.sc_word_off,
                            q_uvec4_off: 0,
                            meta_vec2_off: 0,
                            y_f32_off,
                            batch,
                            y_row_stride,
                            alpha,
                            ple_off,
                            ple_stride,
                        },
                        eff_gx,
                        eff_gy,
                        1,
                    )
                }
                MatKind::Q3G32 => {
                    let use_b8 = (5..=8).contains(&batch);
                    let eff_gy = if use_b8 { 1 } else { gy };
                    let pipe = if use_b8 {
                        self.get_or_create_dp4a_b8(MatKind::Q3G32, false, batch)?
                    } else {
                        q3_pipes[spec_idx]
                    };
                    self.dispatch(
                        &pipe,
                        &[slab, &self.verify_q8_buf, &self.verify_meta_buf, y_buf],
                        &crate::ops::Q3VerifyDp4aPush {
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
                            alpha,
                            ple_off,
                            ple_stride,
                        },
                        gx,
                        eff_gy,
                        1,
                    )
                }
                _ => Err("dp4a verify only applies to Q4G32/Q3G32".into()),
            };
        }
        match mat.kind {
            MatKind::Q4G32 => self.dispatch(
                &q4_pipes[spec_idx],
                &[slab, x_buf, y_buf],
                &crate::ops::VerifyGemmPush {
                    rows,
                    cols: mat.cols,
                    qs_word_off: mat.qs_word_off,
                    sc_word_off: mat.sc_word_off,
                    x_vec4_off,
                    y_f32_off,
                    batch,
                    y_row_stride,
                    alpha,
                    ple_off,
                    ple_stride,
                },
                gx,
                gy,
                1,
            ),
            MatKind::Q3G32 => self.dispatch(
                &q3_pipes[spec_idx],
                &[slab, x_buf, y_buf],
                &crate::ops::Q3VerifyGemmPush {
                    rows,
                    cols: mat.cols,
                    qs_word_off: mat.qs_word_off,
                    hi1_word_off: mat.hi1_word_off,
                    sc_word_off: mat.sc_word_off,
                    x_vec4_off,
                    y_f32_off,
                    batch,
                    y_row_stride,
                    alpha,
                    ple_off,
                    ple_stride,
                },
                gx,
                gy,
                1,
            ),
            _ => Err("dispatch_verify_mat_with only applies to Q4G32/Q3G32".into()),
        }
    }

    /// Dispatch a Q4_G32 or Q3_G32 fused GLU verify GEMM using an explicit candidate pipeline set.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_verify_glu_with(
        &self,
        kind: VerifyKernel,
        q4_glu_pipes: &[VkPipelineObj; 5],
        q3_glu_pipes: &[VkPipelineObj; 5],
        slab: &VkBuf,
        gate: &MatSlice,
        up: &MatSlice,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        y_f32_off: u32,
        batch: u32,
        y_row_stride: u32,
        mode: u32,
    ) -> Result<(), String> {
        self.dispatch_verify_glu_with_b16(
            kind,
            self.q4_verify_b16,
            q4_glu_pipes,
            q3_glu_pipes,
            slab,
            gate,
            up,
            x_buf,
            y_buf,
            x_vec4_off,
            y_f32_off,
            batch,
            y_row_stride,
            mode,
        )
    }

    /// Dispatch a Q4_G32 or Q3_G32 fused GLU verify GEMM with an explicit Q4 B=5..16 DP4A variant.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_verify_glu_with_b16(
        &self,
        kind: VerifyKernel,
        q4_b16: Q4VerifyB16Variant,
        q4_glu_pipes: &[VkPipelineObj; 5],
        q3_glu_pipes: &[VkPipelineObj; 5],
        slab: &VkBuf,
        gate: &MatSlice,
        up: &MatSlice,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        y_f32_off: u32,
        batch: u32,
        y_row_stride: u32,
        mode: u32,
    ) -> Result<(), String> {
        if gate.rows == 0 || batch == 0 {
            return Ok(());
        }
        let gy = (batch + 3) / 4;
        let spec_idx = if batch <= 4 { batch as usize } else { 0 };
        let gx = ((gate.rows + 1) / 2).min(65535);
        if kind == VerifyKernel::Dp4a {
            self.ensure_verify_quant(x_buf, x_vec4_off, gate.cols, batch)?;
            return match gate.kind {
                MatKind::Q4G32 => {
                    let (pipe, eff_gx, eff_gy) = if (5..=16).contains(&batch) {
                        match q4_b16 {
                            Q4VerifyB16Variant::Lane => {
                                let n_tb = (batch + 3) / 4;
                                let p = self.get_or_create_q4_dp4a_b16(Q4VerifyB16Variant::Lane, true, n_tb)?;
                                (p, gx, 1)
                            }
                            Q4VerifyB16Variant::B8 => {
                                if batch <= 8 {
                                    (self.get_or_create_dp4a_b8(MatKind::Q4G32, true, batch)?, gx, 1)
                                } else {
                                    (q4_glu_pipes[0], gx, gy)
                                }
                            }
                        }
                    } else {
                        (q4_glu_pipes[spec_idx], gx, gy)
                    };
                    self.dispatch(
                        &pipe,
                        &[slab, &self.verify_q8_buf, &self.verify_meta_buf, y_buf],
                        &crate::ops::VerifyDp4aGluPush {
                            rows: gate.rows,
                            cols: gate.cols,
                            g_qs_word_off: gate.qs_word_off,
                            g_sc_word_off: gate.sc_word_off,
                            u_qs_word_off: up.qs_word_off,
                            u_sc_word_off: up.sc_word_off,
                            q_uvec4_off: 0,
                            meta_vec2_off: 0,
                            y_f32_off,
                            batch,
                            y_row_stride,
                            mode,
                        },
                        eff_gx,
                        eff_gy,
                        1,
                    )
                }
                MatKind::Q3G32 => {
                    let use_b8 = (5..=8).contains(&batch);
                    let eff_gy = if use_b8 { 1 } else { gy };
                    let pipe = if use_b8 {
                        self.get_or_create_dp4a_b8(MatKind::Q3G32, true, batch)?
                    } else {
                        q3_glu_pipes[spec_idx]
                    };
                    self.dispatch(
                        &pipe,
                        &[slab, &self.verify_q8_buf, &self.verify_meta_buf, y_buf],
                        &crate::ops::Q3VerifyDp4aGluPush {
                            rows: gate.rows,
                            cols: gate.cols,
                            g_qs_word_off: gate.qs_word_off,
                            g_hi1_word_off: gate.hi1_word_off,
                            g_sc_word_off: gate.sc_word_off,
                            u_qs_word_off: up.qs_word_off,
                            u_hi1_word_off: up.hi1_word_off,
                            u_sc_word_off: up.sc_word_off,
                            q_uvec4_off: 0,
                            meta_vec2_off: 0,
                            y_f32_off,
                            batch,
                            y_row_stride,
                            mode,
                        },
                        gx,
                        eff_gy,
                        1,
                    )
                }
                _ => Err("dp4a verify GLU only applies to Q4G32/Q3G32".into()),
            };
        }
        match gate.kind {
            MatKind::Q4G32 => self.dispatch(
                &q4_glu_pipes[spec_idx],
                &[slab, x_buf, y_buf],
                &crate::ops::VerifyGemmGluPush {
                    rows: gate.rows,
                    cols: gate.cols,
                    g_qs_word_off: gate.qs_word_off,
                    g_sc_word_off: gate.sc_word_off,
                    u_qs_word_off: up.qs_word_off,
                    u_sc_word_off: up.sc_word_off,
                    x_vec4_off,
                    y_f32_off,
                    batch,
                    y_row_stride,
                    mode,
                },
                gx,
                gy,
                1,
            ),
            MatKind::Q3G32 => self.dispatch(
                &q3_glu_pipes[spec_idx],
                &[slab, x_buf, y_buf],
                &crate::ops::Q3VerifyGemmGluPush {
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
                    batch,
                    y_row_stride,
                    mode,
                },
                gx,
                gy,
                1,
            ),
            _ => Err("dispatch_verify_glu_with only applies to Q4G32/Q3G32".into()),
        }
    }

    /// Unified bit-exact GEMV/GEMM dispatcher for B = 1..4 (and arbitrary batch).
    /// Both `forward_token` (batch=1) and `forward_verify_batch` (batch=1..4) use the exact same
    /// shader pipeline & arithmetic so every verified row is bit-identical to plain decode!
    pub fn dispatch_mat_verify(
        &self,
        slab: &VkBuf,
        mat: &MatSlice,
        rows_override: Option<u32>,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        y_f32_off: u32,
        batch: u32,
        y_row_stride: u32,
        alpha: f32,
        ple_off: u32,
        ple_stride: u32,
    ) -> Result<(), String> {
        let rows = rows_override.unwrap_or(mat.rows);
        if rows == 0 || batch == 0 {
            return Ok(());
        }
        // If user opted into non-default F16 or flat16 decode via env var, stay bit-exact with it.
        if (self.f16_decode || self.use_flat_gemv) && mat.kind == MatKind::Q4G32 {
            let x_stride_v4 = mat.cols >> 2;
            for t in 0..batch {
                let add_to_y = if ple_off != 0 { ple_off + t * ple_stride } else { 0 };
                self.dispatch_mat_gemv(
                    slab,
                    mat,
                    Some(rows),
                    x_buf,
                    y_buf,
                    x_vec4_off + t * x_stride_v4,
                    y_f32_off + t * y_row_stride,
                    alpha,
                    add_to_y,
                )?;
            }
            return Ok(());
        }
        let gy = (batch + 3) / 4;
        let spec_idx = if batch <= 4 { batch as usize } else { 0 };
        match mat.kind {
            MatKind::Q4G32 => {
                let n_groups = mat.cols >> 5;
                if n_groups == 8 && (rows & 31) == 0 {
                    let push = crate::ops::VerifyGemmPush {
                        rows,
                        cols: mat.cols,
                        qs_word_off: mat.qs_word_off,
                        sc_word_off: mat.sc_word_off,
                        x_vec4_off,
                        y_f32_off,
                        batch,
                        y_row_stride,
                        alpha,
                        ple_off,
                        ple_stride,
                    };
                    self.dispatch(
                        &self.p_q4_verify_flat8[spec_idx],
                        &[slab, x_buf, y_buf],
                        &push,
                        (rows / 32).min(65535),
                        gy,
                        1,
                    )
                } else {
                    self.dispatch_verify_mat_with(
                        self.verify_kernel,
                        &self.p_q4_verify_gemm,
                        &self.p_q3g32_verify_gemm,
                        slab,
                        mat,
                        Some(rows),
                        x_buf,
                        y_buf,
                        x_vec4_off,
                        y_f32_off,
                        batch,
                        y_row_stride,
                        alpha,
                        ple_off,
                        ple_stride,
                    )
                }
            }
            MatKind::Q3G32 => self.dispatch_verify_mat_with(
                self.verify_kernel,
                &self.p_q4_verify_gemm,
                &self.p_q3g32_verify_gemm,
                slab,
                mat,
                Some(rows),
                x_buf,
                y_buf,
                x_vec4_off,
                y_f32_off,
                batch,
                y_row_stride,
                alpha,
                ple_off,
                ple_stride,
            ),
            MatKind::Q2G32 => self.dispatch(
                &self.p_q2g32_verify_gemm,
                &[slab, x_buf, y_buf],
                &crate::ops::VerifyGemmPush {
                    rows,
                    cols: mat.cols,
                    qs_word_off: mat.qs_word_off,
                    sc_word_off: mat.sc_word_off,
                    x_vec4_off,
                    y_f32_off,
                    batch,
                    y_row_stride,
                    alpha,
                    ple_off,
                    ple_stride,
                },
                ((rows + 15) / 16).min(65535),
                gy,
                1,
            ),
            MatKind::Q2G64 => self.dispatch(
                &self.p_q2g64_verify_gemm,
                &[slab, x_buf, y_buf],
                &crate::ops::VerifyGemmPush {
                    rows,
                    cols: mat.cols,
                    qs_word_off: mat.qs_word_off,
                    sc_word_off: mat.sc_word_off,
                    x_vec4_off,
                    y_f32_off,
                    batch,
                    y_row_stride,
                    alpha,
                    ple_off,
                    ple_stride,
                },
                ((rows + 3) / 4).min(65535),
                gy,
                1,
            ),
        }
    }

    /// Unified bit-exact fused gate+up+SiLU/GeLU dispatcher for B = 1..4 (and arbitrary batch).
    pub fn dispatch_mat_verify_glu(
        &self,
        slab: &VkBuf,
        gate: &MatSlice,
        up: &MatSlice,
        x_buf: &VkBuf,
        y_buf: &VkBuf,
        x_vec4_off: u32,
        y_f32_off: u32,
        tmp_up_f32_off: u32,
        batch: u32,
        y_row_stride: u32,
        mode: u32,
    ) -> Result<(), String> {
        if gate.rows == 0 || batch == 0 {
            return Ok(());
        }
        if (self.f16_decode || self.use_flat_gemv) && gate.kind == MatKind::Q4G32 && up.kind == MatKind::Q4G32 {
            let x_stride_v4 = gate.cols >> 2;
            for t in 0..batch {
                self.dispatch_mat_gemv_glu(
                    slab,
                    gate,
                    up,
                    x_buf,
                    y_buf,
                    x_vec4_off + t * x_stride_v4,
                    y_f32_off + t * y_row_stride,
                    tmp_up_f32_off + t * y_row_stride,
                    mode,
                )?;
            }
            return Ok(());
        }
        let gy = (batch + 3) / 4;
        if gate.kind == up.kind {
            match gate.kind {
                MatKind::Q4G32 | MatKind::Q3G32 => self.dispatch_verify_glu_with(
                    self.verify_kernel,
                    &self.p_q4_verify_gemm_glu,
                    &self.p_q3g32_verify_gemm_glu,
                    slab,
                    gate,
                    up,
                    x_buf,
                    y_buf,
                    x_vec4_off,
                    y_f32_off,
                    batch,
                    y_row_stride,
                    mode,
                ),
                MatKind::Q2G32 => self.dispatch(
                    &self.p_q2g32_verify_gemm_glu,
                    &[slab, x_buf, y_buf],
                    &crate::ops::VerifyGemmGluPush {
                        rows: gate.rows,
                        cols: gate.cols,
                        g_qs_word_off: gate.qs_word_off,
                        g_sc_word_off: gate.sc_word_off,
                        u_qs_word_off: up.qs_word_off,
                        u_sc_word_off: up.sc_word_off,
                        x_vec4_off,
                        y_f32_off,
                        batch,
                        y_row_stride,
                        mode,
                    },
                    ((gate.rows + 3) / 4).min(65535),
                    gy,
                    1,
                ),
                MatKind::Q2G64 => self.dispatch(
                    &self.p_q2g64_verify_gemm_glu,
                    &[slab, x_buf, y_buf],
                    &crate::ops::VerifyGemmGluPush {
                        rows: gate.rows,
                        cols: gate.cols,
                        g_qs_word_off: gate.qs_word_off,
                        g_sc_word_off: gate.sc_word_off,
                        u_qs_word_off: up.qs_word_off,
                        u_sc_word_off: up.sc_word_off,
                        x_vec4_off,
                        y_f32_off,
                        batch,
                        y_row_stride,
                        mode,
                    },
                    ((gate.rows + 3) / 4).min(65535),
                    gy,
                    1,
                ),
            }
        } else {
            self.dispatch_mat_verify(slab, gate, None, x_buf, y_buf, x_vec4_off, y_f32_off, batch, y_row_stride, 1.0, 0, 0)?;
            self.dispatch_mat_verify(slab, up, None, x_buf, y_buf, x_vec4_off, tmp_up_f32_off, batch, y_row_stride, 1.0, 0, 0)?;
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
                    b_stride: y_row_stride,
                },
                (gate.rows + 63) / 64,
                batch,
                1,
            )
        }
    }
}
