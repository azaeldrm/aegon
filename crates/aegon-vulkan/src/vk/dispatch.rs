//! Recording dispatches and barriers, and submitting command buffers.

use super::*;

impl VkContext {
    pub fn begin_batch(&self) -> Result<(), String> {
        self.check_not_lost()?;
        if self.has_unwaited_submits.swap(false, std::sync::atomic::Ordering::AcqRel) {
            let rc = unsafe { (self.queue_wait_idle)(self.queue) };
            self.check_vk(rc, "vkQueueWaitIdle(begin_batch)")?;
            #[cfg(debug_assertions)]
            self.sync_tracker.lock().unwrap().on_abort_recording();
        }
        #[cfg(debug_assertions)]
        self.sync_tracker.lock().unwrap().on_begin();
        if self.has_verify_quant.swap(false, std::sync::atomic::Ordering::Relaxed) {
            *self.last_verify_quant.lock().unwrap() = None;
        }
        let reset_transient = {
            let mut st = self.desc_cache.lock().unwrap();
            st.last_pipeline = 0;
            st.last_desc_layout = 0;
            st.last_desc_set = 0;
            std::mem::replace(&mut st.transient_desc_used, false)
        };
        let cb0 = self.cmd_bufs.lock().unwrap()[0];
        self.active_cmd_idx.store(0, std::sync::atomic::Ordering::Release);
        self.active_cmd_buf.store(cb0, std::sync::atomic::Ordering::Release);
        if reset_transient {
            let rc = unsafe { (self.reset_desc_pool)(self.device, self.desc_pool, 0) };
            self.check_vk(rc, "vkResetDescriptorPool")?;
        }
        let rc = unsafe { (self.reset_cmd_buf)(cb0, 0) };
        self.check_vk(rc, "vkResetCommandBuffer")?;
        let bi = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        let rc = unsafe { (self.begin_cmd_buf)(cb0, &bi) };
        self.check_vk(rc, "vkBeginCommandBuffer")?;
        // Invalidate GPU L2 cache lines for any HOST_VISIBLE buffers written by CPU before this batch!
        let host_in_mb = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_HOST_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT
                | VK_ACCESS_SHADER_WRITE_BIT
                | VK_ACCESS_TRANSFER_READ_BIT
                | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        unsafe {
            (self.cmd_pipeline_barrier)(
                cb0,
                VK_PIPELINE_STAGE_HOST_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &host_in_mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        Ok(())
    }

    /// Submit the current command buffer without waiting for a fence, then begin recording
    /// into the next command buffer on the same queue. Keeps per-submission GPU time bounded
    /// (avoiding mobile KGSL long-IB hangs when thermally throttled) without CPU stalls.
    pub fn split_submit(&self) -> Result<(), String> {
        self.check_not_lost()?;
        let cur_cb = self.cur_cmd_buf();
        let split_mb = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT
                | VK_ACCESS_SHADER_WRITE_BIT
                | VK_ACCESS_TRANSFER_READ_BIT
                | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        unsafe {
            (self.cmd_pipeline_barrier)(
                cur_cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &split_mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        let rc = unsafe { (self.end_cmd_buf)(cur_cb) };
        self.check_vk(rc, "vkEndCommandBuffer(split)")?;

        let si = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cur_cb,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let rc = unsafe { (self.queue_submit)(self.queue, 1, &si, 0) };
        self.check_vk(rc, "vkQueueSubmit(split)")?;
        self.has_unwaited_submits.store(true, std::sync::atomic::Ordering::Release);
        self.split_submits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        let next_idx = self.active_cmd_idx.load(std::sync::atomic::Ordering::Acquire) + 1;
        let next_cb = {
            let mut bufs = self.cmd_bufs.lock().unwrap();
            if next_idx < bufs.len() {
                bufs[next_idx]
            } else {
                let cbai = VkCommandBufferAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    command_pool: self.cmd_pool,
                    level: 0,
                    command_buffer_count: 1,
                };
                let mut new_cb: VkCommandBuffer = ptr::null_mut();
                let rc = unsafe { (self.alloc_cmd_bufs)(self.device, &cbai, &mut new_cb) };
                self.check_vk(rc, "vkAllocateCommandBuffers(split)")?;
                bufs.push(new_cb);
                new_cb
            }
        };
        let rc = unsafe { (self.reset_cmd_buf)(next_cb, 0) };
        self.check_vk(rc, "vkResetCommandBuffer(split)")?;
        let bi = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        let rc = unsafe { (self.begin_cmd_buf)(next_cb, &bi) };
        self.check_vk(rc, "vkBeginCommandBuffer(split)")?;

        self.active_cmd_idx.store(next_idx, std::sync::atomic::Ordering::Release);
        self.active_cmd_buf.store(next_cb, std::sync::atomic::Ordering::Release);

        // Pipeline and descriptor bindings are scoped per command buffer in Vulkan;
        // do NOT reset `desc_pool` here because earlier split CBs may still be in flight.
        {
            let mut st = self.desc_cache.lock().unwrap();
            st.last_pipeline = 0;
            st.last_desc_layout = 0;
            st.last_desc_set = 0;
        }
        if self.has_verify_quant.swap(false, std::sync::atomic::Ordering::Relaxed) {
            *self.last_verify_quant.lock().unwrap() = None;
        }
        #[cfg(debug_assertions)]
        self.sync_tracker.lock().unwrap().on_split_submit();
        Ok(())
    }

    pub fn dispatch<T>(&self, pipe: &VkPipelineObj, bufs: &[&VkBuf], push: &T, gx: u32, gy: u32, gz: u32) -> Result<(), String> {
        self.check_not_lost()?;
        #[cfg(debug_assertions)]
        self.debug_track_dispatch(pipe, bufs, push, gx, gy, gz);
        let n = bufs.len();
        if n > 8 {
            return Err(format!("dispatch: too many buffers ({n} > 8)"));
        }
        let mut key_bufs = [0u64; 8];
        for (i, b) in bufs.iter().enumerate() {
            key_bufs[i] = b.buffer;
        }
        let key = DescCacheKey {
            dsl: pipe.dsl,
            n_bufs: n as u8,
            bufs: key_bufs,
        };

        let (ds, need_bind_pipe, need_bind_desc) = {
            let mut st = self.desc_cache.lock().unwrap();
            let (ds, is_cached) = if let Some(&cached_ds) = st.entries.get(&key) {
                st.hits += 1;
                (cached_ds, true)
            } else {
                st.misses += 1;
                let mut allocated: VkDescriptorSet = 0;
                let mut cached = false;
                if st.entries.len() < DESC_CACHE_MAX_SETS {
                    let dsai = VkDescriptorSetAllocateInfo {
                        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                        p_next: ptr::null(),
                        descriptor_pool: self.cache_desc_pool,
                        descriptor_set_count: 1,
                        p_set_layouts: &pipe.dsl,
                    };
                    if unsafe { (self.alloc_desc_sets)(self.device, &dsai, &mut allocated) }
                        == VK_SUCCESS
                    {
                        cached = true;
                    }
                }
                if !cached {
                    let dsai = VkDescriptorSetAllocateInfo {
                        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                        p_next: ptr::null(),
                        descriptor_pool: self.desc_pool,
                        descriptor_set_count: 1,
                        p_set_layouts: &pipe.dsl,
                    };
                    let rc = unsafe { (self.alloc_desc_sets)(self.device, &dsai, &mut allocated) };
                    self.check_vk(rc, "vkAllocateDescriptorSets")?;
                    st.transient_desc_used = true;
                }

                let mut infos =
                    [VkDescriptorBufferInfo { buffer: 0, offset: 0, range: VK_WHOLE_SIZE }; 8];
                let mut writes = [VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: allocated,
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: ptr::null(),
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                }; 8];
                for i in 0..n {
                    infos[i] = VkDescriptorBufferInfo {
                        buffer: key_bufs[i],
                        offset: 0,
                        range: VK_WHOLE_SIZE,
                    };
                    writes[i].dst_binding = i as u32;
                    writes[i].p_buffer_info = &infos[i];
                }
                unsafe {
                    (self.update_desc_sets)(
                        self.device,
                        n as u32,
                        writes.as_ptr(),
                        0,
                        ptr::null(),
                    );
                }
                if cached {
                    st.entries.insert(key, allocated);
                    st.dsl_refs.entry(pipe.dsl).or_default().push(key);
                    for i in 0..n {
                        let b = key_bufs[i];
                        if !key_bufs[..i].contains(&b) {
                            st.buf_refs.entry(b).or_default().push(key);
                        }
                    }
                }
                (allocated, cached)
            };

            let need_bind_pipe = st.last_pipeline != pipe.pipeline;
            if need_bind_pipe {
                st.last_pipeline = pipe.pipeline;
            }
            let need_bind_desc =
                !is_cached || st.last_desc_layout != pipe.layout || st.last_desc_set != ds;
            if is_cached {
                if need_bind_desc {
                    st.last_desc_layout = pipe.layout;
                    st.last_desc_set = ds;
                }
            } else {
                st.last_desc_layout = 0;
                st.last_desc_set = 0;
            }
            (ds, need_bind_pipe, need_bind_desc)
        };

        let cb = self.cur_cmd_buf();
        unsafe {
            if need_bind_pipe {
                (self.cmd_bind_pipeline)(
                    cb,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe.pipeline,
                );
            }
            if need_bind_desc {
                (self.cmd_bind_desc_sets)(
                    cb,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe.layout,
                    0,
                    1,
                    &ds,
                    0,
                    ptr::null(),
                );
            }
            (self.cmd_push_constants)(
                cb,
                pipe.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<T>() as u32,
                (push as *const T).cast(),
            );
            (self.cmd_dispatch)(cb, gx, gy, gz);
        }
        Ok(())
    }

    /// Dispatch a compute pipeline with explicit `(buffer, byte_offset, byte_range)` descriptors,
    /// enforcing `min_storage_buffer_offset_alignment`, `max_storage_buffer_range`, and
    /// `max_push_constants_size`.
    pub fn dispatch_ranges<T>(
        &self,
        pipe: &VkPipelineObj,
        bufs: &[(&VkBuf, u64, u64)],
        push: &T,
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> Result<(), String> {
        self.check_not_lost()?;
        let push_sz = std::mem::size_of::<T>() as u32;
        if push_sz > self.max_push_constants_size {
            return Err(format!(
                "push constant size {push_sz} exceeds maxPushConstantsSize {}",
                self.max_push_constants_size
            ));
        }
        if gx > self.max_compute_workgroup_count[0]
            || gy > self.max_compute_workgroup_count[1]
            || gz > self.max_compute_workgroup_count[2]
        {
            return Err(format!(
                "dispatch ({gx},{gy},{gz}) exceeds maxComputeWorkGroupCount {:?}",
                self.max_compute_workgroup_count
            ));
        }
        let align = self.min_storage_buffer_offset_alignment.max(1);
        let max_range = self.max_storage_buffer_range as u64;
        #[cfg(debug_assertions)]
        self.debug_track_dispatch_ranges(pipe, bufs);
        for &(b, off, rng) in bufs {
            if off % align != 0 {
                return Err(format!(
                    "SSBO offset {off} not aligned to minStorageBufferOffsetAlignment {align}"
                ));
            }
            let eff_rng = if rng == VK_WHOLE_SIZE {
                (b.size as u64).saturating_sub(off)
            } else {
                rng
            };
            if eff_rng > max_range {
                return Err(format!(
                    "SSBO range {eff_rng} exceeds maxStorageBufferRange {max_range}"
                ));
            }
        }

        let dsai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: self.desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &pipe.dsl,
        };
        let mut ds: VkDescriptorSet = 0;
        let rc = unsafe { (self.alloc_desc_sets)(self.device, &dsai, &mut ds) };
        self.check_vk(rc, "vkAllocateDescriptorSets")?;

        let mut infos = [VkDescriptorBufferInfo { buffer: 0, offset: 0, range: VK_WHOLE_SIZE }; 8];
        let mut writes = [VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: ds,
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p_image_info: ptr::null(),
            p_buffer_info: ptr::null(),
            p_texel_buffer_view: ptr::null(),
        }; 8];
        let n = bufs.len();
        for (i, &(b, off, rng)) in bufs.iter().enumerate() {
            infos[i] = VkDescriptorBufferInfo {
                buffer: b.buffer,
                offset: off,
                range: rng,
            };
        }
        for i in 0..n {
            writes[i].dst_binding = i as u32;
            writes[i].p_buffer_info = &infos[i];
        }
        let need_bind_pipe = {
            let mut st = self.desc_cache.lock().unwrap();
            st.transient_desc_used = true;
            let bind_pipe = st.last_pipeline != pipe.pipeline;
            st.last_pipeline = pipe.pipeline;
            st.last_desc_layout = 0;
            st.last_desc_set = 0;
            bind_pipe
        };
        let cb = self.cur_cmd_buf();
        unsafe {
            (self.update_desc_sets)(self.device, n as u32, writes.as_ptr(), 0, ptr::null());
            if need_bind_pipe {
                (self.cmd_bind_pipeline)(
                    cb,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe.pipeline,
                );
            }
            (self.cmd_bind_desc_sets)(
                cb,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe.layout,
                0,
                1,
                &ds,
                0,
                ptr::null(),
            );
            (self.cmd_push_constants)(
                cb,
                pipe.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                push_sz,
                (push as *const T).cast(),
            );
            (self.cmd_dispatch)(cb, gx, gy, gz);
        }
        Ok(())
    }

    pub(super) fn barrier_raw(&self) {
        #[cfg(debug_assertions)]
        self.sync_tracker.lock().unwrap().on_barrier_compute();
        let mb = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        unsafe {
            (self.cmd_pipeline_barrier)(
                self.cur_cmd_buf(),
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    pub fn barrier(&self) {
        if self.has_verify_quant.swap(false, std::sync::atomic::Ordering::Relaxed) {
            *self.last_verify_quant.lock().unwrap() = None;
        }
        self.barrier_raw();
    }

    pub fn barrier_transfer(&self) {
        #[cfg(debug_assertions)]
        self.sync_tracker.lock().unwrap().on_barrier_transfer();
        if self.has_verify_quant.swap(false, std::sync::atomic::Ordering::Relaxed) {
            *self.last_verify_quant.lock().unwrap() = None;
        }
        let mb = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT
                | VK_ACCESS_SHADER_WRITE_BIT
                | VK_ACCESS_TRANSFER_READ_BIT
                | VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        unsafe {
            (self.cmd_pipeline_barrier)(
                self.cur_cmd_buf(),
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    pub fn submit_async(&self) -> Result<(), String> {
        self.check_not_lost()?;
        let cb = self.cur_cmd_buf();
        let host_mb = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT
                | VK_ACCESS_SHADER_WRITE_BIT
                | VK_ACCESS_TRANSFER_READ_BIT
                | VK_ACCESS_TRANSFER_WRITE_BIT
                | VK_ACCESS_HOST_READ_BIT
                | VK_ACCESS_HOST_WRITE_BIT,
        };
        unsafe {
            (self.cmd_pipeline_barrier)(
                cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    | VK_PIPELINE_STAGE_TRANSFER_BIT
                    | VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                &host_mb,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        let rc = unsafe { (self.end_cmd_buf)(cb) };
        self.check_vk(rc, "vkEndCommandBuffer")?;
        let rc = unsafe { (self.reset_fences)(self.device, 1, &self.fence) };
        self.check_vk(rc, "vkResetFences")?;
        let si = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cb,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let rc = unsafe { (self.queue_submit)(self.queue, 1, &si, self.fence) };
        self.check_vk(rc, "vkQueueSubmit")?;
        self.has_unwaited_submits.store(true, std::sync::atomic::Ordering::Release);
        #[cfg(debug_assertions)]
        self.sync_tracker.lock().unwrap().on_submit();
        Ok(())
    }

    pub fn wait_fence(&self) -> Result<(), String> {
        self.check_not_lost()?;
        let rc = unsafe { (self.wait_for_fences)(self.device, 1, &self.fence, 1, u64::MAX) };
        self.has_unwaited_submits.store(false, std::sync::atomic::Ordering::Release);
        self.check_vk(rc, "vkWaitForFences")?;
        #[cfg(debug_assertions)]
        self.sync_tracker.lock().unwrap().on_wait_fence();
        Ok(())
    }

    pub fn submit_and_wait(&self) -> Result<(), String> {
        self.submit_async()?;
        self.wait_fence()
    }
}
