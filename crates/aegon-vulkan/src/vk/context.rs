//! `VkContext`: the device, its pipelines and its state, and tearing them down.

use super::*;

pub struct VkContext {
    pub device_name: String,
    pub is_uma: bool,
    pub has_dp4a: bool,
    pub has_f16: bool,
    pub has_pipe_exec_props: bool,
    pub verify_kernel: VerifyKernel,
    pub q4_verify_b16: Q4VerifyB16Variant,
    pub(super) capture_lazy_pipe_stats: bool,
    pub attn_cfg: AttnQ8Config,
    pub f16_decode: bool,
    pub use_flat_gemv: bool,
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub max_compute_workgroup_count: [u32; 3],
    pub min_storage_buffer_offset_alignment: u64,
    pub non_coherent_atom_size: u64,
    pub(super) instance: VkInstance,
    pub(super) device: VkDevice,
    pub(super) queue: VkQueue,
    /// System-wide queue priority the driver accepted; `None` is the driver's normal priority.
    pub global_priority: Option<GlobalPriority>,
    pub(super) cmd_pool: VkCommandPool,
    pub(super) cmd_bufs: std::sync::Mutex<Vec<VkCommandBuffer>>,
    pub(super) active_cmd_buf: std::sync::atomic::AtomicPtr<c_void>,
    pub(super) active_cmd_idx: std::sync::atomic::AtomicUsize,
    pub(super) device_lost: std::sync::atomic::AtomicBool,
    pub(super) has_unwaited_submits: std::sync::atomic::AtomicBool,
    pub(super) split_submits: std::sync::atomic::AtomicU64,
    pub(super) max_submit_macs_limit: u64,
    pub(super) fence: VkFence,
    pub(super) desc_pool: VkDescriptorPool,
    pub(super) cache_desc_pool: VkDescriptorPool,
    pub(super) shared_dsls: [VkDescriptorSetLayout; 9],
    pub(super) shared_layouts: [VkPipelineLayout; 9],
    pub(super) shared_push_range: u32,
    pub(super) desc_cache: std::sync::Mutex<DescCacheState>,
    pub(super) mem_props: VkPhysicalDeviceMemoryProperties,
    pub(super) profiler: Option<VkTsProfiler>,
    pub(super) verify_q8_buf: VkBuf,
    pub(super) verify_meta_buf: VkBuf,
    pub(super) attn_scratch_buf: VkBuf,
    pub(super) has_verify_quant: std::sync::atomic::AtomicBool,
    pub(super) last_verify_quant: std::sync::Mutex<Option<(VkBuffer, u32, u32, u32)>>,
    #[cfg(debug_assertions)]
    pub(super) sync_tracker: std::sync::Mutex<SyncRangeTracker>,
    // Built-in compute pipelines
    pub p_q4_gemv: VkPipelineObj,
    pub p_q4_gemv_flat: VkPipelineObj,
    pub p_q4_gemv_glu: VkPipelineObj,
    pub p_q4_gemv_glu_flat: VkPipelineObj,
    pub p_q4_gemm: VkPipelineObj,
    pub p_q4_gemm_exact: VkPipelineObj,
    pub p_q4_gemm_f16: Option<VkPipelineObj>,
    pub p_q4_gemm_dp4a: Option<VkPipelineObj>,
    pub p_q4_gemm_dp4a_tiled: Option<VkPipelineObj>,
    pub p_quant_act: VkPipelineObj,
    pub p_fwht: VkPipelineObj,
    pub p_quant_act_had: VkPipelineObj,
    pub p_q2k_gemv: VkPipelineObj,
    pub p_q4k_gemv: VkPipelineObj,
    pub p_q2g32_gemv: VkPipelineObj,
    pub p_q2g32_gemv_glu: VkPipelineObj,
    pub p_q2g32_gemm: VkPipelineObj,
    pub p_q2g32_gemm_glu: VkPipelineObj,
    pub p_q2g32_gemm_dp4a: Option<VkPipelineObj>,
    pub p_q2g32_gemm_dp4a_glu: Option<VkPipelineObj>,
    pub p_q2g32_trunk_gemm_dp4a: Option<VkPipelineObj>,
    pub p_q2g32_gemm_dp4a_tiled: Option<VkPipelineObj>,
    pub p_q2g64_gemv: VkPipelineObj,
    pub p_q2g64_gemv_glu: VkPipelineObj,
    pub p_q2g64_moe_gemv: VkPipelineObj,
    pub p_q2g64_moe_gemm: VkPipelineObj,
    pub p_q2g64_moe_gemm_glu: VkPipelineObj,
    pub p_q2g64_gemm_dp4a: Option<VkPipelineObj>,
    pub p_q2g64_gemm_dp4a_tiled: Option<VkPipelineObj>,
    pub p_q3g32_gemv: VkPipelineObj,
    pub p_q3g32_gemv_glu: VkPipelineObj,
    pub p_q3g32_moe_gemv: VkPipelineObj,
    pub p_q3g32_moe_gemm: VkPipelineObj,
    pub p_q3g32_moe_gemm_glu: VkPipelineObj,
    pub p_q3g32_gemm_dp4a: Option<VkPipelineObj>,
    pub p_q3g32_gemm_dp4a_tiled: Option<VkPipelineObj>,
    pub p_f32_gemv: VkPipelineObj,
    pub p_rmsnorm: VkPipelineObj,
    pub p_rmsnorm_fuse: VkPipelineObj,
    pub p_act_mul: VkPipelineObj,
    pub p_attn: VkPipelineObj,
    pub p_attn_q8_old: VkPipelineObj,
    pub p_attn_q8_new: [[VkPipelineObj; 4]; 3],
    pub p_attn_q8_combine: VkPipelineObj,
    pub p_deltanet: VkPipelineObj,
    pub p_conv_silu: VkPipelineObj,
    pub p_qknorm_rope: VkPipelineObj,
    pub p_qknorm_rope_q8: VkPipelineObj,
    pub p_hc_ops: VkPipelineObj,
    pub p_hc_ops_batch: VkPipelineObj,
    pub p_rmsnorm_batch: VkPipelineObj,
    pub p_qwen4_conv_silu: VkPipelineObj,
    pub p_moe_gather_q8: VkPipelineObj,
    pub p_kv_export_vhf: Option<VkPipelineObj>,
    pub p_kv_import_vhf: Option<VkPipelineObj>,
    pub p_kv_export_q8: Option<VkPipelineObj>,
    pub p_kv_import_q8: Option<VkPipelineObj>,
    pub p_q4_verify_gemm: [VkPipelineObj; 5],
    pub p_q4_verify_flat8: [VkPipelineObj; 5],
    pub p_q4_verify_gemm_glu: [VkPipelineObj; 5],
    pub p_q3g32_verify_gemm: [VkPipelineObj; 5],
    pub p_q3g32_verify_gemm_glu: [VkPipelineObj; 5],
    pub(super) dp4a_b8_pipes: std::sync::Mutex<Dp4aB8Pipelines>,
    pub p_q2g32_verify_gemm: VkPipelineObj,
    pub p_q2g32_verify_gemm_glu: VkPipelineObj,
    pub p_q2g64_verify_gemm: VkPipelineObj,
    pub p_q2g64_verify_gemm_glu: VkPipelineObj,
    pub p_conv_silu_verify: VkPipelineObj,
    pub p_deltanet_verify: VkPipelineObj,
    pub p_softcap: VkPipelineObj,
    pub p_argmax_s1: VkPipelineObj,
    pub p_argmax_s2: VkPipelineObj,
    pub p_quant_act_verify: VkPipelineObj,
    pub p_moe_topk: VkPipelineObj,
    pub p_moe_group: VkPipelineObj,
    pub p_moe_reduce: VkPipelineObj,
    pub p_shortconv: VkPipelineObj,
    pub p_head_gate: VkPipelineObj,
    pub p_moe_q4_glu: [VkPipelineObj; 2],
    pub p_moe_q4_down: [VkPipelineObj; 2],
    pub p_moe_q3_glu: [VkPipelineObj; 2],
    pub p_moe_q3_down: [VkPipelineObj; 2],
    pub p_moe_q2g32_glu: [VkPipelineObj; 2],
    pub p_moe_q2g32_down: [VkPipelineObj; 2],
    // Function pointers
    pub(super) destroy_instance: PfnDestroyInstance,
    pub(super) destroy_device: PfnDestroyDevice,
    pub(super) create_buffer: PfnCreateBuffer,
    pub(super) destroy_buffer: PfnDestroyBuffer,
    pub(super) get_buf_mem_reqs: PfnGetBufferMemoryRequirements,
    pub(super) alloc_memory: PfnAllocateMemory,
    pub(super) free_memory: PfnFreeMemory,
    pub(super) bind_buf_mem: PfnBindBufferMemory,
    pub(super) map_memory: PfnMapMemory,
    pub(super) unmap_memory: PfnUnmapMemory,
    pub(super) flush_mapped_mem: PfnFlushMappedMemoryRanges,
    pub(super) invalidate_mapped_mem: PfnInvalidateMappedMemoryRanges,
    pub(super) create_shader: PfnCreateShaderModule,
    pub(super) destroy_shader: PfnDestroyShaderModule,
    pub(super) create_dsl: PfnCreateDescriptorSetLayout,
    pub(super) destroy_dsl: PfnDestroyDescriptorSetLayout,
    pub(super) create_pipe_layout: PfnCreatePipelineLayout,
    pub(super) destroy_pipe_layout: PfnDestroyPipelineLayout,
    pub(super) create_compute_pipes: PfnCreateComputePipelines,
    pub(super) destroy_pipeline: PfnDestroyPipeline,
    pub(super) get_pipe_exec_props: Option<PfnGetPipelineExecutablePropertiesKHR>,
    pub(super) get_pipe_exec_stats: Option<PfnGetPipelineExecutableStatisticsKHR>,
    pub(super) destroy_desc_pool: PfnDestroyDescriptorPool,
    pub(super) alloc_desc_sets: PfnAllocateDescriptorSets,
    pub(super) free_desc_sets: PfnFreeDescriptorSets,
    pub(super) reset_desc_pool: PfnResetDescriptorPool,
    pub(super) update_desc_sets: PfnUpdateDescriptorSets,
    pub(super) destroy_cmd_pool: PfnDestroyCommandPool,
    pub(super) alloc_cmd_bufs: PfnAllocateCommandBuffers,
    pub(super) reset_cmd_buf: PfnResetCommandBuffer,
    pub(super) begin_cmd_buf: PfnBeginCommandBuffer,
    pub(super) end_cmd_buf: PfnEndCommandBuffer,
    pub(super) cmd_bind_pipeline: PfnCmdBindPipeline,
    pub(super) cmd_bind_desc_sets: PfnCmdBindDescriptorSets,
    pub(super) cmd_push_constants: PfnCmdPushConstants,
    pub(super) cmd_dispatch: PfnCmdDispatch,
    pub(super) cmd_pipeline_barrier: PfnCmdPipelineBarrier,
    pub(super) cmd_copy_buffer: PfnCmdCopyBuffer,
    pub(super) cmd_fill_buffer: PfnCmdFillBuffer,
    pub(super) destroy_fence: PfnDestroyFence,
    pub(super) wait_for_fences: PfnWaitForFences,
    pub(super) reset_fences: PfnResetFences,
    pub(super) queue_submit: PfnQueueSubmit,
    pub(super) queue_wait_idle: PfnQueueWaitIdle,
}

unsafe impl Send for VkContext {}
unsafe impl Sync for VkContext {}

/// System-wide GPU queue priority (`VK_QUEUE_GLOBAL_PRIORITY_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalPriority {
    Low,
    Medium,
}

impl GlobalPriority {
    pub(super) fn vk_value(self) -> u32 {
        match self {
            Self::Low => 128,
            Self::Medium => 256,
        }
    }

    /// `AEGON_VK_GLOBAL_PRIORITY=low|medium|default`. Android defaults to `low`: the
    /// phone draws its screen with the same GPU, and at normal priority a running batch (0.6 s in
    /// prefill) blocks every frame. At `low` the driver interrupts it for them.
    pub(super) fn from_env() -> Result<Option<Self>, String> {
        match std::env::var("AEGON_VK_GLOBAL_PRIORITY").as_deref() {
            Err(_) | Ok("") => Ok(cfg!(target_os = "android").then_some(Self::Low)),
            Ok("low") => Ok(Some(Self::Low)),
            Ok("medium") => Ok(Some(Self::Medium)),
            Ok("default") => Ok(None),
            Ok(v) => Err(format!("AEGON_VK_GLOBAL_PRIORITY='{v}': expected low, medium or default")),
        }
    }
}

impl VkContext {
    pub fn new() -> Result<Self, String> {
        Self::new_inner(false, None)
    }

    /// Create a Vulkan context with an explicit on-disk pipeline cache path (`None` or empty
    /// falls back to the thread-local [`with_vk_cache_path`] override, else a hashed temp file).
    pub fn new_with_cache_path(cache_path: Option<&Path>) -> Result<Self, String> {
        Self::new_inner(false, cache_path)
    }

    /// Create a Vulkan context with GPU timestamp queries always enabled (for standalone benchmarking).
    pub fn new_for_bench() -> Result<Self, String> {
        Self::new_inner(true, None)
    }

    #[inline]
    pub(super) fn cur_cmd_buf(&self) -> VkCommandBuffer {
        self.active_cmd_buf.load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    pub fn is_device_lost(&self) -> bool {
        self.device_lost.load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    pub fn max_submit_macs(&self) -> u64 {
        self.max_submit_macs_limit
    }

    #[inline]
    pub fn split_submit_count(&self) -> u64 {
        self.split_submits.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn check_not_lost(&self) -> Result<(), String> {
        if self.is_device_lost() {
            Err("Vulkan device lost (VK_ERROR_DEVICE_LOST)".into())
        } else {
            Ok(())
        }
    }

    #[inline]
    pub(super) fn check_vk(&self, rc: VkResult, op: &str) -> Result<(), String> {
        if rc == VK_SUCCESS {
            return Ok(());
        }
        if rc == VK_ERROR_DEVICE_LOST {
            self.device_lost.store(true, std::sync::atomic::Ordering::Release);
            return Err(format!("{op} failed: VK_ERROR_DEVICE_LOST ({rc})"));
        }
        Err(format!("{op} failed: {rc}"))
    }

    #[cfg(test)]
    pub(crate) fn force_device_lost_for_test(&self) {
        self.device_lost.store(true, std::sync::atomic::Ordering::Release);
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.queue_wait_idle)(self.queue);
            for p in [
                &self.p_q4_gemv,
                &self.p_q4_gemv_flat,
                &self.p_q4_gemv_glu,
                &self.p_q4_gemv_glu_flat,
                &self.p_q4_gemm,
                &self.p_q4_gemm_exact,
                &self.p_quant_act,
                &self.p_fwht,
                &self.p_quant_act_had,
                &self.p_q2k_gemv,
                &self.p_q4k_gemv,
                &self.p_q2g32_gemv,
                &self.p_q2g32_gemv_glu,
                &self.p_q2g32_gemm,
                &self.p_q2g32_gemm_glu,
                &self.p_q2g64_gemv,
                &self.p_q2g64_gemv_glu,
                &self.p_q2g64_moe_gemv,
                &self.p_q2g64_moe_gemm,
                &self.p_q2g64_moe_gemm_glu,
                &self.p_q3g32_gemv,
                &self.p_q3g32_gemv_glu,
                &self.p_q3g32_moe_gemv,
                &self.p_q3g32_moe_gemm,
                &self.p_q3g32_moe_gemm_glu,
                &self.p_f32_gemv,
                &self.p_rmsnorm,
                &self.p_rmsnorm_fuse,
                &self.p_act_mul,
                &self.p_attn,
                &self.p_attn_q8_old,
                &self.p_attn_q8_combine,
                &self.p_deltanet,
                &self.p_conv_silu,
                &self.p_qknorm_rope,
                &self.p_qknorm_rope_q8,
                &self.p_hc_ops,
                &self.p_hc_ops_batch,
                &self.p_rmsnorm_batch,
                &self.p_qwen4_conv_silu,
                &self.p_moe_gather_q8,
                &self.p_q2g32_verify_gemm,
                &self.p_q2g32_verify_gemm_glu,
                &self.p_q2g64_verify_gemm,
                &self.p_q2g64_verify_gemm_glu,
                &self.p_conv_silu_verify,
                &self.p_deltanet_verify,
                &self.p_softcap,
                &self.p_argmax_s1,
                &self.p_argmax_s2,
                &self.p_quant_act_verify,
                &self.p_moe_topk,
                &self.p_moe_group,
                &self.p_moe_reduce,
                &self.p_shortconv,
                &self.p_head_gate,
            ] {
                (self.destroy_pipeline)(self.device, p.pipeline, ptr::null());
                if p.owns_layout {
                    (self.destroy_pipe_layout)(self.device, p.layout, ptr::null());
                    (self.destroy_dsl)(self.device, p.dsl, ptr::null());
                }
            }
            for row in &self.p_attn_q8_new {
                for p in row {
                    (self.destroy_pipeline)(self.device, p.pipeline, ptr::null());
                    if p.owns_layout {
                        (self.destroy_pipe_layout)(self.device, p.layout, ptr::null());
                        (self.destroy_dsl)(self.device, p.dsl, ptr::null());
                    }
                }
            }
            for arr in [
                &self.p_moe_q4_glu,
                &self.p_moe_q4_down,
                &self.p_moe_q3_glu,
                &self.p_moe_q3_down,
                &self.p_moe_q2g32_glu,
                &self.p_moe_q2g32_down,
            ] {
                for p in arr {
                    (self.destroy_pipeline)(self.device, p.pipeline, ptr::null());
                    if p.owns_layout {
                        (self.destroy_pipe_layout)(self.device, p.layout, ptr::null());
                        (self.destroy_dsl)(self.device, p.dsl, ptr::null());
                    }
                }
            }
            for arr in [
                &self.p_q4_verify_gemm,
                &self.p_q4_verify_flat8,
                &self.p_q4_verify_gemm_glu,
                &self.p_q3g32_verify_gemm,
                &self.p_q3g32_verify_gemm_glu,
            ] {
                for p in arr {
                    (self.destroy_pipeline)(self.device, p.pipeline, ptr::null());
                    if p.owns_layout {
                        (self.destroy_pipe_layout)(self.device, p.layout, ptr::null());
                        (self.destroy_dsl)(self.device, p.dsl, ptr::null());
                    }
                }
            }
            for opt_p in [
                &self.p_q4_gemm_f16,
                &self.p_q4_gemm_dp4a,
                &self.p_q4_gemm_dp4a_tiled,
                &self.p_q3g32_gemm_dp4a,
                &self.p_q3g32_gemm_dp4a_tiled,
                &self.p_q2g32_gemm_dp4a,
                &self.p_q2g32_gemm_dp4a_glu,
                &self.p_q2g32_trunk_gemm_dp4a,
                &self.p_q2g32_gemm_dp4a_tiled,
                &self.p_q2g64_gemm_dp4a,
                &self.p_q2g64_gemm_dp4a_tiled,
                &self.p_kv_export_vhf,
                &self.p_kv_import_vhf,
                &self.p_kv_export_q8,
                &self.p_kv_import_q8,
            ] {
                if let Some(p) = opt_p {
                    (self.destroy_pipeline)(self.device, p.pipeline, ptr::null());
                    if p.owns_layout {
                        (self.destroy_pipe_layout)(self.device, p.layout, ptr::null());
                        (self.destroy_dsl)(self.device, p.dsl, ptr::null());
                    }
                }
            }
            if let Ok(b8) = self.dp4a_b8_pipes.get_mut() {
                for slice in [
                    &b8.q4_gemm[..],
                    &b8.q4_glu[..],
                    &b8.q3_gemm[..],
                    &b8.q3_glu[..],
                    &b8.q4_lane_gemm[..],
                    &b8.q4_lane_glu[..],
                ] {
                    for opt_p in slice {
                        if let Some(p) = opt_p {
                            (self.destroy_pipeline)(self.device, p.pipeline, ptr::null());
                            if p.owns_layout {
                                (self.destroy_pipe_layout)(self.device, p.layout, ptr::null());
                                (self.destroy_dsl)(self.device, p.dsl, ptr::null());
                            }
                        }
                    }
                }
            }
            for i in 1..=8 {
                if self.shared_layouts[i] != 0 {
                    (self.destroy_pipe_layout)(self.device, self.shared_layouts[i], ptr::null());
                }
                if self.shared_dsls[i] != 0 {
                    (self.destroy_dsl)(self.device, self.shared_dsls[i], ptr::null());
                }
            }
            if let Some(p) = &self.profiler {
                (p.destroy_query_pool)(self.device, p.pool, ptr::null());
            }
            if self.verify_q8_buf.buffer != 0 {
                (self.destroy_buffer)(self.device, self.verify_q8_buf.buffer, ptr::null());
                (self.free_memory)(self.device, self.verify_q8_buf.memory, ptr::null());
            }
            if self.verify_meta_buf.buffer != 0 {
                (self.destroy_buffer)(self.device, self.verify_meta_buf.buffer, ptr::null());
                (self.free_memory)(self.device, self.verify_meta_buf.memory, ptr::null());
            }
            if self.attn_scratch_buf.buffer != 0 {
                (self.destroy_buffer)(self.device, self.attn_scratch_buf.buffer, ptr::null());
                (self.free_memory)(self.device, self.attn_scratch_buf.memory, ptr::null());
            }
            (self.destroy_desc_pool)(self.device, self.cache_desc_pool, ptr::null());
            (self.destroy_desc_pool)(self.device, self.desc_pool, ptr::null());
            (self.destroy_fence)(self.device, self.fence, ptr::null());
            (self.destroy_cmd_pool)(self.device, self.cmd_pool, ptr::null());
            (self.destroy_device)(self.device, ptr::null());
            (self.destroy_instance)(self.instance, ptr::null());
        }
    }
}
