use super::*;

pub struct VkBuf {
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    pub size: usize,
    pub mapped: *mut u8,
}

unsafe impl Send for VkBuf {}
unsafe impl Sync for VkBuf {}

pub struct VkHostBuf {
    pub buf: VkBuf,
    pub is_coherent: bool,
    pub is_cached: bool,
    pub alloc_size: u64,
}

unsafe impl Send for VkHostBuf {}
unsafe impl Sync for VkHostBuf {}

impl VkContext {
    fn find_mem_type(&self, type_bits: u32, required: VkFlags, min_size: VkDeviceSize) -> Option<u32> {
        for i in 0..self.mem_props.memory_type_count {
            let mt = self.mem_props.memory_types[i as usize];
            let heap_sz = self.mem_props.memory_heaps[mt.heap_index as usize].size;
            if (type_bits & (1u32 << i)) != 0
                && (mt.property_flags & required) == required
                && heap_sz >= min_size
            {
                return Some(i);
            }
        }
        None
    }

    pub fn alloc_buffer(&self, size: usize, host_visible: bool) -> Result<VkBuf, String> {
        self.check_not_lost()?;
        VK_ALLOC_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let alloc_sz = size.max(16);
        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: alloc_sz as VkDeviceSize,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        let rc = unsafe { (self.create_buffer)(self.device, &bci, ptr::null(), &mut buffer) };
        if rc != VK_SUCCESS {
            self.check_vk(rc, &format!("vkCreateBuffer({alloc_sz})"))?;
        }
        let mut reqs = VkMemoryRequirements::default();
        unsafe { (self.get_buf_mem_reqs)(self.device, buffer, &mut reqs) };

        let mem_idx = if host_visible {
            if self.is_uma {
                self.find_mem_type(
                    reqs.memory_type_bits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                        | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                        | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    reqs.size,
                )
            } else {
                (0..self.mem_props.memory_type_count)
                    .find(|&i| {
                        let mt = self.mem_props.memory_types[i as usize];
                        let f = mt.property_flags;
                        let heap_sz = self.mem_props.memory_heaps[mt.heap_index as usize].size;
                        (reqs.memory_type_bits & (1u32 << i)) != 0
                            && (f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
                                == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
                            && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0
                            && heap_sz >= reqs.size
                    })
                    .or_else(|| {
                        (0..self.mem_props.memory_type_count).find(|&i| {
                            let mt = self.mem_props.memory_types[i as usize];
                            let f = mt.property_flags;
                            let heap_sz = self.mem_props.memory_heaps[mt.heap_index as usize].size;
                            (reqs.memory_type_bits & (1u32 << i)) != 0
                                && (f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
                                    == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0
                                && heap_sz >= reqs.size
                        })
                    })
            }
            .or_else(|| {
                self.find_mem_type(
                    reqs.memory_type_bits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    reqs.size,
                )
            })
            .ok_or("no host-visible Vulkan memory type")?
        } else {
            self.find_mem_type(reqs.memory_type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, reqs.size)
                .or_else(|| self.find_mem_type(reqs.memory_type_bits, 0, reqs.size))
                .ok_or("no device-local Vulkan memory type")?
        };

        let mai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: reqs.size,
            memory_type_index: mem_idx,
        };
        let mut memory: VkDeviceMemory = 0;
        let mut rc = unsafe { (self.alloc_memory)(self.device, &mai, ptr::null(), &mut memory) };
        if rc != VK_SUCCESS && !host_visible {
            if let Some(sys_idx) = self.find_mem_type(
                reqs.memory_type_bits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                reqs.size,
            ) {
                if sys_idx != mem_idx {
                    let mai_sys = VkMemoryAllocateInfo {
                        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                        p_next: ptr::null(),
                        allocation_size: reqs.size,
                        memory_type_index: sys_idx,
                    };
                    rc = unsafe { (self.alloc_memory)(self.device, &mai_sys, ptr::null(), &mut memory) };
                }
            }
        }
        if rc != VK_SUCCESS {
            unsafe { (self.destroy_buffer)(self.device, buffer, ptr::null()) };
            self.check_vk(rc, &format!("vkAllocateMemory({})", reqs.size))?;
        }
        let rc = unsafe { (self.bind_buf_mem)(self.device, buffer, memory, 0) };
        if rc != VK_SUCCESS {
            unsafe {
                (self.free_memory)(self.device, memory, ptr::null());
                (self.destroy_buffer)(self.device, buffer, ptr::null());
            }
            self.check_vk(rc, "vkBindBufferMemory")?;
        }

        let mapped = if host_visible {
            let mut p: *mut c_void = ptr::null_mut();
            let rc = unsafe { (self.map_memory)(self.device, memory, 0, VK_WHOLE_SIZE, 0, &mut p) };
            if rc != VK_SUCCESS {
                unsafe {
                    (self.free_memory)(self.device, memory, ptr::null());
                    (self.destroy_buffer)(self.device, buffer, ptr::null());
                }
                self.check_vk(rc, "vkMapMemory")?;
            }
            p.cast()
        } else {
            ptr::null_mut()
        };

        Ok(VkBuf { buffer, memory, size: alloc_sz, mapped })
    }

    pub fn alloc_host_cached_buffer(&self, size: usize) -> Result<VkHostBuf, String> {
        self.check_not_lost()?;
        VK_ALLOC_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let alloc_sz = size.max(16);
        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: alloc_sz as VkDeviceSize,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        let rc = unsafe { (self.create_buffer)(self.device, &bci, ptr::null(), &mut buffer) };
        if rc != VK_SUCCESS {
            self.check_vk(rc, &format!("vkCreateBuffer({alloc_sz})"))?;
        }
        let mut reqs = VkMemoryRequirements::default();
        unsafe { (self.get_buf_mem_reqs)(self.device, buffer, &mut reqs) };

        let find_exact = |required: VkFlags, forbidden: VkFlags| -> Option<u32> {
            (0..self.mem_props.memory_type_count).find(|&i| {
                let mt = self.mem_props.memory_types[i as usize];
                let f = mt.property_flags;
                let heap_sz = self.mem_props.memory_heaps[mt.heap_index as usize].size;
                (reqs.memory_type_bits & (1u32 << i)) != 0
                    && (f & required) == required
                    && (f & forbidden) == 0
                    && heap_sz >= reqs.size
            })
        };

        let hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        let hc = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        let coh = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

        let mem_idx = if self.is_uma {
            find_exact(dl | hv | hc | coh, 0)
                .or_else(|| find_exact(dl | hv | hc, 0))
                .or_else(|| find_exact(hv | hc | coh, 0))
                .or_else(|| find_exact(hv | hc, 0))
                .or_else(|| find_exact(dl | hv | coh, 0))
                .or_else(|| find_exact(hv | coh, 0))
                .or_else(|| find_exact(hv, 0))
        } else {
            find_exact(hv | hc | coh, dl)
                .or_else(|| find_exact(hv | hc, dl))
                .or_else(|| find_exact(hv | coh, dl))
                .or_else(|| find_exact(hv | hc | coh, 0))
                .or_else(|| find_exact(hv | hc, 0))
                .or_else(|| find_exact(hv | coh, 0))
                .or_else(|| find_exact(hv, 0))
        }
        .ok_or_else(|| {
            unsafe { (self.destroy_buffer)(self.device, buffer, ptr::null()) };
            "no host-visible Vulkan memory type for cached staging".to_string()
        })?;

        let flags = self.mem_props.memory_types[mem_idx as usize].property_flags;
        let is_coherent = (flags & coh) != 0;
        let is_cached = (flags & hc) != 0;

        let mai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: reqs.size,
            memory_type_index: mem_idx,
        };
        let mut memory: VkDeviceMemory = 0;
        let rc = unsafe { (self.alloc_memory)(self.device, &mai, ptr::null(), &mut memory) };
        if rc != VK_SUCCESS {
            unsafe { (self.destroy_buffer)(self.device, buffer, ptr::null()) };
            self.check_vk(rc, &format!("vkAllocateMemory({})", reqs.size))?;
        }
        let rc = unsafe { (self.bind_buf_mem)(self.device, buffer, memory, 0) };
        if rc != VK_SUCCESS {
            unsafe {
                (self.free_memory)(self.device, memory, ptr::null());
                (self.destroy_buffer)(self.device, buffer, ptr::null());
            }
            self.check_vk(rc, "vkBindBufferMemory")?;
        }
        let mut p: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.map_memory)(self.device, memory, 0, VK_WHOLE_SIZE, 0, &mut p) };
        if rc != VK_SUCCESS {
            unsafe {
                (self.free_memory)(self.device, memory, ptr::null());
                (self.destroy_buffer)(self.device, buffer, ptr::null());
            }
            self.check_vk(rc, "vkMapMemory")?;
        }
        Ok(VkHostBuf {
            buf: VkBuf { buffer, memory, size: alloc_sz, mapped: p.cast() },
            is_coherent,
            is_cached,
            alloc_size: reqs.size,
        })
    }

    pub fn free_host_buffer(&self, hbuf: VkHostBuf) {
        self.free_buffer(hbuf.buf);
    }

    pub fn invalidate_host_buf(&self, hbuf: &VkHostBuf, offset: usize, len: usize) -> Result<(), String> {
        self.check_not_lost()?;
        if hbuf.is_coherent || len == 0 {
            return Ok(());
        }
        let atom = self.non_coherent_atom_size.max(1);
        let start = (offset as u64) & !(atom - 1);
        let raw_end = (offset as u64).saturating_add(len as u64);
        let end = ((raw_end + atom - 1) & !(atom - 1)).min(hbuf.alloc_size);
        let size = if end >= hbuf.alloc_size { VK_WHOLE_SIZE } else { end.saturating_sub(start) };
        if size == 0 {
            return Ok(());
        }
        let range = VkMappedMemoryRange {
            s_type: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            p_next: ptr::null(),
            memory: hbuf.buf.memory,
            offset: start,
            size,
        };
        let rc = unsafe { (self.invalidate_mapped_mem)(self.device, 1, &range) };
        self.check_vk(rc, "vkInvalidateMappedMemoryRanges")
    }

    pub fn flush_host_buf(&self, hbuf: &VkHostBuf, offset: usize, len: usize) -> Result<(), String> {
        self.check_not_lost()?;
        if hbuf.is_coherent || len == 0 {
            return Ok(());
        }
        let atom = self.non_coherent_atom_size.max(1);
        let start = (offset as u64) & !(atom - 1);
        let raw_end = (offset as u64).saturating_add(len as u64);
        let end = ((raw_end + atom - 1) & !(atom - 1)).min(hbuf.alloc_size);
        let size = if end >= hbuf.alloc_size { VK_WHOLE_SIZE } else { end.saturating_sub(start) };
        if size == 0 {
            return Ok(());
        }
        let range = VkMappedMemoryRange {
            s_type: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            p_next: ptr::null(),
            memory: hbuf.buf.memory,
            offset: start,
            size,
        };
        let rc = unsafe { (self.flush_mapped_mem)(self.device, 1, &range) };
        self.check_vk(rc, "vkFlushMappedMemoryRanges")
    }

    pub fn upload_device_buffer(&self, bytes: &[u8]) -> Result<VkBuf, String> {
        if self.is_uma {
            let buf = self.alloc_buffer(bytes.len(), true)?;
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), buf.mapped, bytes.len()) };
            return Ok(buf);
        }
        let staging = self.alloc_buffer(bytes.len(), true)?;
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), staging.mapped, bytes.len()) };
        let dev = self.alloc_buffer(bytes.len(), false)?;
        self.copy_buffer_sync(&staging, &dev, bytes.len())?;
        self.free_buffer(staging);
        Ok(dev)
    }

    pub fn cmd_copy(&self, src: &VkBuf, src_off: usize, dst: &VkBuf, dst_off: usize, len: usize) {
        #[cfg(debug_assertions)]
        {
            self.sync_tracker.lock().unwrap().record_op(
                "cmd_copy",
                SyncStage::Transfer,
                &[(src.buffer, src.size as u64, src_off as u64, len as u64, None)],
                &[(dst.buffer, dst.size as u64, dst_off as u64, len as u64, None)],
            );
        }
        let region = VkBufferCopy {
            src_offset: src_off as VkDeviceSize,
            dst_offset: dst_off as VkDeviceSize,
            size: len as VkDeviceSize,
        };
        unsafe { (self.cmd_copy_buffer)(self.cur_cmd_buf(), src.buffer, dst.buffer, 1, &region) };
    }

    pub fn copy_buffer_sync(&self, src: &VkBuf, dst: &VkBuf, len: usize) -> Result<(), String> {
        self.begin_batch()?;
        self.cmd_copy(src, 0, dst, 0, len);
        self.submit_and_wait()
    }

    pub fn cmd_fill_zero(&self, dst: &VkBuf, dst_off: usize, len: usize) {
        if len == 0 {
            return;
        }
        #[cfg(debug_assertions)]
        {
            self.sync_tracker.lock().unwrap().record_op(
                "cmd_fill_zero",
                SyncStage::Transfer,
                &[],
                &[(dst.buffer, dst.size as u64, dst_off as u64, len as u64, None)],
            );
        }
        unsafe { (self.cmd_fill_buffer)(self.cur_cmd_buf(), dst.buffer, dst_off as VkDeviceSize, len as VkDeviceSize, 0) };
    }

    pub fn fill_zero_sync(&self, bufs: &[(&VkBuf, usize)]) -> Result<(), String> {
        self.begin_batch()?;
        for &(b, len) in bufs {
            if len > 0 {
                self.cmd_fill_zero(b, 0, len);
            }
        }
        self.submit_and_wait()
    }

    pub fn free_buffer(&self, buf: VkBuf) {
        if self.has_unwaited_submits.swap(false, std::sync::atomic::Ordering::AcqRel) {
            if !self.is_device_lost() {
                let rc = unsafe { (self.queue_wait_idle)(self.queue) };
                let _ = self.check_vk(rc, "vkQueueWaitIdle(free_buffer)");
            }
            #[cfg(debug_assertions)]
            self.sync_tracker.lock().unwrap().on_abort_recording();
        }
        if buf.buffer != 0 {
            #[cfg(debug_assertions)]
            self.sync_tracker.lock().unwrap().on_free_buffer(buf.buffer);
            self.invalidate_desc_cache_buffer(buf.buffer);
            if self.has_verify_quant.load(std::sync::atomic::Ordering::Relaxed) {
                let mut lvq = self.last_verify_quant.lock().unwrap();
                if lvq.map(|k| k.0 == buf.buffer).unwrap_or(false) {
                    *lvq = None;
                    self.has_verify_quant.store(false, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        unsafe {
            if !buf.mapped.is_null() {
                (self.unmap_memory)(self.device, buf.memory);
            }
            (self.destroy_buffer)(self.device, buf.buffer, ptr::null());
            (self.free_memory)(self.device, buf.memory, ptr::null());
        }
    }
}

pub fn spawn_host_staging(vk: &std::sync::Arc<VkContext>, bytes: usize) -> Option<PendingHostBuf> {
    let vk = std::sync::Arc::clone(vk);
    std::thread::Builder::new()
        .name("aegon-vk-staging".into())
        .spawn(move || {
            let b = vk.alloc_host_cached_buffer(bytes.saturating_add(bytes / 2))?;
            for off in (0..bytes.min(b.buf.size)).step_by(4096) {
                unsafe { std::ptr::read_volatile(b.buf.mapped.add(off)) };
            }
            Ok(b)
        })
        .ok()
}

pub fn join_host_staging(pending: &mut Option<PendingHostBuf>) -> Option<VkHostBuf> {
    pending.take()?.join().ok()?.ok()
}
