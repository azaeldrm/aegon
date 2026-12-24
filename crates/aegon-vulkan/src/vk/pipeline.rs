//! Compute pipelines: creation, statistics and destruction.

use super::*;

#[derive(Clone, Copy)]
pub struct VkPipelineObj {
    pub dsl: VkDescriptorSetLayout,
    pub layout: VkPipelineLayout,
    pub pipeline: VkPipeline,
    pub num_bindings: u32,
    pub(super) owns_layout: bool,
}

impl VkContext {
    /// Build a standalone set of Q3_G32 + Q4_G32 (plain & GLU) verify candidate pipelines.
    /// Set `capture_stats = true` to request `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR`
    /// when `self.has_pipe_exec_props` is true.
    pub fn build_verify_candidate(
        &self,
        kind: VerifyKernel,
        capture_stats: bool,
    ) -> Result<VerifyCandidatePipelines, String> {
        let (spv_q4, spv_q4_glu, spv_q3, spv_q3_glu, bindings, q4_p, q4_gp, q3_p, q3_gp) = match kind {
            VerifyKernel::Cur => (
                SPV_Q4_VERIFY_GEMM,
                SPV_Q4_VERIFY_GEMM_GLU,
                SPV_Q3G32_VERIFY_GEMM,
                SPV_Q3G32_VERIFY_GEMM_GLU,
                3u32,
                std::mem::size_of::<crate::ops::VerifyGemmPush>() as u32,
                std::mem::size_of::<crate::ops::VerifyGemmGluPush>() as u32,
                std::mem::size_of::<crate::ops::Q3VerifyGemmPush>() as u32,
                std::mem::size_of::<crate::ops::Q3VerifyGemmGluPush>() as u32,
            ),
            VerifyKernel::Dp4a => {
                if !self.has_dp4a {
                    return Err("dp4a candidate requires shaderIntegerDotProduct".into());
                }
                (
                    SPV_Q4_VERIFY_DP4A,
                    SPV_Q4_VERIFY_DP4A_GLU,
                    SPV_Q3G32_VERIFY_DP4A,
                    SPV_Q3G32_VERIFY_DP4A_GLU,
                    4u32,
                    std::mem::size_of::<crate::ops::VerifyDp4aPush>() as u32,
                    std::mem::size_of::<crate::ops::VerifyDp4aGluPush>() as u32,
                    std::mem::size_of::<crate::ops::Q3VerifyDp4aPush>() as u32,
                    std::mem::size_of::<crate::ops::Q3VerifyDp4aGluPush>() as u32,
                )
            }
        };
        let pipe_flags = if capture_stats && self.has_pipe_exec_props {
            VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR
        } else {
            0
        };
        let make_spec5 = |spv: &[u8], num_bindings: u32, push_bytes: u32| -> Result<[VkPipelineObj; 5], String> {
            let smci = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                code_size: spv.len(),
                p_code: spv.as_ptr() as *const u32,
            };
            let mut sm: VkShaderModule = 0;
            let rc = unsafe { (self.create_shader)(self.device, &smci, ptr::null(), &mut sm) };
            if rc != VK_SUCCESS {
                return Err(format!("vkCreateShaderModule failed: {rc}"));
            }
            let mut out = Vec::with_capacity(5);
            for t_spec in 0u32..5u32 {
                let dsl_bindings: Vec<VkDescriptorSetLayoutBinding> = (0..num_bindings)
                    .map(|i| VkDescriptorSetLayoutBinding {
                        binding: i,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        descriptor_count: 1,
                        stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                        p_immutable_samplers: ptr::null(),
                    })
                    .collect();
                let dslci = VkDescriptorSetLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    binding_count: num_bindings,
                    p_bindings: dsl_bindings.as_ptr(),
                };
                let mut dsl: VkDescriptorSetLayout = 0;
                let rc = unsafe { (self.create_dsl)(self.device, &dslci, ptr::null(), &mut dsl) };
                if rc != VK_SUCCESS {
                    unsafe { (self.destroy_shader)(self.device, sm, ptr::null()) };
                    return Err(format!("vkCreateDescriptorSetLayout failed: {rc}"));
                }
                let pcr = VkPushConstantRange {
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    offset: 0,
                    size: push_bytes,
                };
                let plci = VkPipelineLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    set_layout_count: 1,
                    p_set_layouts: &dsl,
                    push_constant_range_count: if push_bytes > 0 { 1 } else { 0 },
                    p_push_constant_ranges: if push_bytes > 0 { &pcr } else { ptr::null() },
                };
                let mut layout: VkPipelineLayout = 0;
                let rc = unsafe { (self.create_pipe_layout)(self.device, &plci, ptr::null(), &mut layout) };
                if rc != VK_SUCCESS {
                    unsafe { (self.destroy_shader)(self.device, sm, ptr::null()) };
                    return Err(format!("vkCreatePipelineLayout failed: {rc}"));
                }
                let entry = CString::new("main").unwrap();
                let map_entry = VkSpecializationMapEntry {
                    constant_id: 0,
                    offset: 0,
                    size: std::mem::size_of::<u32>(),
                };
                let spec_info = VkSpecializationInfo {
                    map_entry_count: 1,
                    p_map_entries: &map_entry,
                    data_size: std::mem::size_of::<u32>(),
                    p_data: &t_spec as *const u32 as *const c_void,
                };
                let cpci = VkComputePipelineCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: pipe_flags,
                    stage: VkPipelineShaderStageCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        stage: VK_SHADER_STAGE_COMPUTE_BIT,
                        module: sm,
                        p_name: entry.as_ptr(),
                        p_specialization_info: &spec_info as *const VkSpecializationInfo as *const c_void,
                    },
                    layout,
                    base_pipeline_handle: 0,
                    base_pipeline_index: -1,
                };
                let mut pipeline: VkPipeline = 0;
                let rc = unsafe { (self.create_compute_pipes)(self.device, 0, 1, &cpci, ptr::null(), &mut pipeline) };
                if rc != VK_SUCCESS {
                    unsafe { (self.destroy_shader)(self.device, sm, ptr::null()) };
                    return Err(format!("vkCreateComputePipelines(spec={t_spec}) failed: {rc}"));
                }
                out.push(VkPipelineObj { dsl, layout, pipeline, num_bindings, owns_layout: true });
            }
            unsafe { (self.destroy_shader)(self.device, sm, ptr::null()) };
            Ok(out.try_into().unwrap_or_else(|_| unreachable!()))
        };
        Ok(VerifyCandidatePipelines {
            kind,
            q4_gemm: make_spec5(spv_q4, bindings, q4_p)?,
            q4_glu: make_spec5(spv_q4_glu, bindings, q4_gp)?,
            q3_gemm: make_spec5(spv_q3, bindings, q3_p)?,
            q3_glu: make_spec5(spv_q3_glu, bindings, q3_gp)?,
        })
    }

    pub fn destroy_verify_candidate(&self, c: VerifyCandidatePipelines) {
        unsafe {
            let _ = (self.queue_wait_idle)(self.queue);
            for arr in [&c.q4_gemm, &c.q4_glu, &c.q3_gemm, &c.q3_glu] {
                for p in arr {
                    self.invalidate_desc_cache_pipeline(p);
                    (self.destroy_pipeline)(self.device, p.pipeline, ptr::null());
                    if p.owns_layout {
                        (self.destroy_pipe_layout)(self.device, p.layout, ptr::null());
                        (self.destroy_dsl)(self.device, p.dsl, ptr::null());
                    }
                }
            }
        }
    }

    /// Create a single compute pipeline from SPIR-V bytes with u32 specialization constants.
    /// Caller destroys it via `destroy_compute_pipeline`.
    pub fn create_compute_pipeline_spec(
        &self,
        spv: &[u8],
        num_bindings: u32,
        push_bytes: u32,
        spec_u32: &[u32],
    ) -> Result<VkPipelineObj, String> {
        self.create_compute_pipeline_spec_flags(spv, num_bindings, push_bytes, spec_u32, 0)
    }

    pub(super) fn create_compute_pipeline_spec_flags(
        &self,
        spv: &[u8],
        num_bindings: u32,
        push_bytes: u32,
        spec_u32: &[u32],
        pipe_flags: VkFlags,
    ) -> Result<VkPipelineObj, String> {
        if spv.len() % 4 != 0 {
            return Err(format!("SPIR-V byte length {} is not a multiple of 4", spv.len()));
        }
        let words: Vec<u32> = spv
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let smci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: spv.len(),
            p_code: words.as_ptr(),
        };
        let mut sm: VkShaderModule = 0;
        let rc = unsafe { (self.create_shader)(self.device, &smci, ptr::null(), &mut sm) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateShaderModule failed: {rc}"));
        }

        let (dsl, layout, owns_layout) = if (1..=8).contains(&num_bindings)
            && push_bytes <= self.shared_push_range
        {
            (
                self.shared_dsls[num_bindings as usize],
                self.shared_layouts[num_bindings as usize],
                false,
            )
        } else {
            let dsl_bindings: Vec<VkDescriptorSetLayoutBinding> = (0..num_bindings)
                .map(|i| VkDescriptorSetLayoutBinding {
                    binding: i,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: ptr::null(),
                })
                .collect();
            let dslci = VkDescriptorSetLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                binding_count: num_bindings,
                p_bindings: dsl_bindings.as_ptr(),
            };
            let mut dsl: VkDescriptorSetLayout = 0;
            let rc = unsafe { (self.create_dsl)(self.device, &dslci, ptr::null(), &mut dsl) };
            if rc != VK_SUCCESS {
                unsafe { (self.destroy_shader)(self.device, sm, ptr::null()) };
                return Err(format!("vkCreateDescriptorSetLayout failed: {rc}"));
            }

            let pcr = VkPushConstantRange {
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: push_bytes,
            };
            let plci = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &dsl,
                push_constant_range_count: if push_bytes > 0 { 1 } else { 0 },
                p_push_constant_ranges: if push_bytes > 0 { &pcr } else { ptr::null() },
            };
            let mut layout: VkPipelineLayout = 0;
            let rc = unsafe { (self.create_pipe_layout)(self.device, &plci, ptr::null(), &mut layout) };
            if rc != VK_SUCCESS {
                unsafe {
                    (self.destroy_dsl)(self.device, dsl, ptr::null());
                    (self.destroy_shader)(self.device, sm, ptr::null());
                }
                return Err(format!("vkCreatePipelineLayout failed: {rc}"));
            }
            (dsl, layout, true)
        };

        let map_entries: Vec<VkSpecializationMapEntry> = (0..spec_u32.len())
            .map(|i| VkSpecializationMapEntry {
                constant_id: i as u32,
                offset: (i * 4) as u32,
                size: 4,
            })
            .collect();
        let spec_info = VkSpecializationInfo {
            map_entry_count: map_entries.len() as u32,
            p_map_entries: map_entries.as_ptr(),
            data_size: spec_u32.len() * 4,
            p_data: spec_u32.as_ptr() as *const c_void,
        };
        let entry = c"main";
        let cpci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: pipe_flags,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: sm,
                p_name: entry.as_ptr(),
                p_specialization_info: if spec_u32.is_empty() {
                    ptr::null()
                } else {
                    &spec_info as *const VkSpecializationInfo as *const c_void
                },
            },
            layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = 0;
        let rc = unsafe { (self.create_compute_pipes)(self.device, 0, 1, &cpci, ptr::null(), &mut pipeline) };
        unsafe { (self.destroy_shader)(self.device, sm, ptr::null()) };
        if rc != VK_SUCCESS {
            if owns_layout {
                unsafe {
                    (self.destroy_pipe_layout)(self.device, layout, ptr::null());
                    (self.destroy_dsl)(self.device, dsl, ptr::null());
                }
            }
            return Err(format!("vkCreateComputePipelines failed: {rc}"));
        }
        Ok(VkPipelineObj { dsl, layout, pipeline, num_bindings, owns_layout })
    }

    /// Query `VK_KHR_pipeline_executable_properties` statistics for a pipeline created with
    /// `capture_stats = true`. Returns `Ok(vec![])` if the driver does not support the extension.
    pub fn pipeline_stats(&self, pipe: &VkPipelineObj) -> Result<Vec<PipelineExecReport>, String> {
        let (Some(get_props), Some(get_stats)) = (self.get_pipe_exec_props, self.get_pipe_exec_stats) else {
            return Ok(Vec::new());
        };
        let pinfo = VkPipelineInfoKHR {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
            p_next: ptr::null(),
            pipeline: pipe.pipeline,
        };
        let mut count = 0u32;
        let rc = unsafe { get_props(self.device, &pinfo, &mut count, ptr::null_mut()) };
        if rc != VK_SUCCESS {
            return Err(format!("vkGetPipelineExecutablePropertiesKHR(count) failed: {rc}"));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut props: Vec<VkPipelineExecutablePropertiesKHR> = (0..count)
            .map(|_| {
                let mut p: VkPipelineExecutablePropertiesKHR = unsafe { std::mem::zeroed() };
                p.s_type = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
                p
            })
            .collect();
        let rc = unsafe { get_props(self.device, &pinfo, &mut count, props.as_mut_ptr()) };
        if rc != VK_SUCCESS {
            return Err(format!("vkGetPipelineExecutablePropertiesKHR failed: {rc}"));
        }
        let mut reports = Vec::with_capacity(count as usize);
        for (idx, ep) in props.iter().take(count as usize).enumerate() {
            let name = unsafe { CStr::from_ptr(ep.name.as_ptr()) }.to_string_lossy().into_owned();
            let einfo = VkPipelineExecutableInfoKHR {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
                p_next: ptr::null(),
                pipeline: pipe.pipeline,
                executable_index: idx as u32,
            };
            let mut scount = 0u32;
            let rc = unsafe { get_stats(self.device, &einfo, &mut scount, ptr::null_mut()) };
            if rc != VK_SUCCESS {
                return Err(format!("vkGetPipelineExecutableStatisticsKHR(count) failed: {rc}"));
            }
            let mut stats_out = Vec::with_capacity(scount as usize);
            if scount > 0 {
                let mut raw: Vec<VkPipelineExecutableStatisticKHR> = (0..scount)
                    .map(|_| {
                        let mut s: VkPipelineExecutableStatisticKHR = unsafe { std::mem::zeroed() };
                        s.s_type = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
                        s
                    })
                    .collect();
                let rc = unsafe { get_stats(self.device, &einfo, &mut scount, raw.as_mut_ptr()) };
                if rc != VK_SUCCESS {
                    return Err(format!("vkGetPipelineExecutableStatisticsKHR failed: {rc}"));
                }
                for st in raw.iter().take(scount as usize) {
                    let sname = unsafe { CStr::from_ptr(st.name.as_ptr()) }.to_string_lossy().into_owned();
                    let val = unsafe {
                        match st.format {
                            VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR => {
                                if st.value.b32 != 0 { "true".into() } else { "false".into() }
                            }
                            VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR => format!("{}", st.value.i64),
                            VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR => format!("{}", st.value.u64),
                            VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR => format!("{:.2}", st.value.f64),
                            _ => "?".into(),
                        }
                    };
                    stats_out.push(PipelineStat { name: sname, value: val });
                }
            }
            reports.push(PipelineExecReport {
                name,
                subgroup_size: ep.subgroup_size,
                stats: stats_out,
            });
        }
        Ok(reports)
    }

    /// Compile a SPIR-V compute shader into a standalone pipeline with `num_bindings` storage
    /// buffers and `push_bytes` of push constants. Caller destroys it via `destroy_compute_pipeline`.
    pub fn create_compute_pipeline(
        &self,
        spv: &[u8],
        num_bindings: u32,
        push_bytes: u32,
    ) -> Result<VkPipelineObj, String> {
        self.create_compute_pipeline_spec(spv, num_bindings, push_bytes, &[])
    }

    pub fn destroy_compute_pipeline(&self, pipe: VkPipelineObj) {
        self.invalidate_desc_cache_pipeline(&pipe);
        unsafe {
            (self.destroy_pipeline)(self.device, pipe.pipeline, ptr::null());
            if pipe.owns_layout {
                (self.destroy_pipe_layout)(self.device, pipe.layout, ptr::null());
                (self.destroy_dsl)(self.device, pipe.dsl, ptr::null());
            }
        }
    }
}

/// Host staging being allocated on a helper thread while the GPU runs a prefill.
/// `vkAllocateMemory` of 60-150 MB takes tens of ms on Adreno.
pub type PendingHostBuf = std::thread::JoinHandle<Result<VkHostBuf, String>>;
