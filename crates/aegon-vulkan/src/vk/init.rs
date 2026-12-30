use super::*;

pub(super) fn select_instance_api_version(reported: u32) -> u32 {
    if reported >= vk_make_api_version(0, 1, 3, 0) {
        vk_make_api_version(0, 1, 3, 0)
    } else if reported >= vk_make_api_version(0, 1, 2, 0) {
        vk_make_api_version(0, 1, 2, 0)
    } else {
        vk_make_api_version(0, 1, 1, 0)
    }
}

pub(super) fn select_default_max_submit_macs(is_uma: bool, has_dp4a: bool) -> u64 {
    if is_uma && !has_dp4a {
        VK_MAX_SUBMIT_MACS_NO_DP4A
    } else {
        VK_MAX_SUBMIT_MACS
    }
}

pub(super) fn select_f16_prefill_enabled(env_val: Option<&str>, has_f16: bool) -> bool {
    match env_val.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") => has_f16,
        _ => false,
    }
}

pub(super) fn subgroup_supports_flat_gemv(subgroup_size: u32, supported_operations: VkFlags) -> bool {
    subgroup_size >= 16 && (supported_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0
}

impl VkContext {
    pub(super) fn new_inner(force_timestamps: bool, explicit_cache_path: Option<&Path>) -> Result<Self, String> {
        let verify_kernel_env = VerifyKernel::from_env()?;
        let q4_verify_b16 = Q4VerifyB16Variant::from_env()?.unwrap_or(Q4VerifyB16Variant::Lane);
        let attn_cfg = AttnQ8Config::from_env()?;
        let want_priority = GlobalPriority::from_env()?;
        let mut lib = ptr::null_mut();
        for name in ["libvulkan.so", "libvulkan.so.1"] {
            let c = CString::new(name).unwrap();
            let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
            if !h.is_null() {
                lib = h;
                break;
            }
        }
        if lib.is_null() {
            return Err("dlopen(libvulkan.so / libvulkan.so.1) failed".into());
        }
        let gipa_sym = CString::new("vkGetInstanceProcAddr").unwrap();
        let gipa_ptr = unsafe { dlsym(lib, gipa_sym.as_ptr()) };
        if gipa_ptr.is_null() {
            return Err("dlsym(vkGetInstanceProcAddr) failed".into());
        }
        let get_proc: PfnGetInstanceProcAddr = unsafe { std::mem::transmute(gipa_ptr) };

        let create_instance: PfnCreateInstance = unsafe { load_vk_proc(get_proc, ptr::null_mut(), "vkCreateInstance")? };
        let inst_api_ver = if let Ok(enum_ver) = unsafe {
            load_vk_proc::<PfnEnumerateInstanceVersion>(get_proc, ptr::null_mut(), "vkEnumerateInstanceVersion")
        } {
            let mut v = vk_make_api_version(0, 1, 1, 0);
            if unsafe { enum_ver(&mut v) } == VK_SUCCESS {
                select_instance_api_version(v)
            } else {
                vk_make_api_version(0, 1, 1, 0)
            }
        } else {
            vk_make_api_version(0, 1, 1, 0)
        };
        let app_name = CString::new("aegon").unwrap();
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr(),
            application_version: 1,
            p_engine_name: app_name.as_ptr(),
            engine_version: 1,
            api_version: inst_api_ver,
        };
        let ici = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut instance: VkInstance = ptr::null_mut();
        let rc = unsafe { create_instance(&ici, ptr::null(), &mut instance) };
        if rc != VK_SUCCESS || instance.is_null() {
            return Err(format!("vkCreateInstance failed: {rc}"));
        }

        let destroy_instance: PfnDestroyInstance = unsafe { load_vk_proc(get_proc, instance, "vkDestroyInstance")? };
        let enum_phys: PfnEnumeratePhysicalDevices = unsafe { load_vk_proc(get_proc, instance, "vkEnumeratePhysicalDevices")? };
        let get_phys_props: PfnGetPhysicalDeviceProperties = unsafe { load_vk_proc(get_proc, instance, "vkGetPhysicalDeviceProperties")? };
        let get_phys_mem: PfnGetPhysicalDeviceMemoryProperties = unsafe { load_vk_proc(get_proc, instance, "vkGetPhysicalDeviceMemoryProperties")? };
        let get_qf_props: PfnGetPhysicalDeviceQueueFamilyProperties = unsafe { load_vk_proc(get_proc, instance, "vkGetPhysicalDeviceQueueFamilyProperties")? };
        let create_device: PfnCreateDevice = unsafe { load_vk_proc(get_proc, instance, "vkCreateDevice")? };

        #[cfg(not(target_os = "android"))]
        {
            keep_vk_driver_loaded(create_instance, enum_phys, &ici);
        }

        let mut dev_cnt = 0u32;
        unsafe { enum_phys(instance, &mut dev_cnt, ptr::null_mut()) };
        if dev_cnt == 0 {
            unsafe { destroy_instance(instance, ptr::null()) };
            return Err("no Vulkan physical devices found".into());
        }
        let mut phys_devs = vec![ptr::null_mut(); dev_cnt as usize];
        unsafe { enum_phys(instance, &mut dev_cnt, phys_devs.as_mut_ptr()) };

        let mut best_phys = phys_devs[0];
        let mut best_rank = 0u32;
        let mut best_type = 0u32;
        let mut best_api_ver = 0u32;
        let mut best_name = String::new();
        let mut best_props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
        if let Ok(dev_str) = std::env::var("AEGON_VK_DEVICE")
            && let Ok(idx) = dev_str.trim().parse::<usize>()
        {
            if idx >= phys_devs.len() {
                unsafe { destroy_instance(instance, ptr::null()) };
                return Err(format!(
                    "AEGON_VK_DEVICE={idx} out of range (found {} Vulkan physical devices)",
                    phys_devs.len()
                ));
            }
            let pd = phys_devs[idx];
            let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
            unsafe { get_phys_props(pd, &mut props) };
            best_phys = pd;
            best_type = props.device_type;
            best_api_ver = props.api_version;
            best_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            best_props = props;
            best_rank = 1;
        }
        if best_rank == 0 {
            for &pd in &phys_devs {
                let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
                unsafe { get_phys_props(pd, &mut props) };
                let rank = match props.device_type {
                    2 => 40,
                    1 => 30,
                    3 => 20,
                    _ => 10,
                };
                if rank > best_rank {
                    best_rank = rank;
                    best_type = props.device_type;
                    best_api_ver = props.api_version;
                    best_phys = pd;
                    best_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                        .to_string_lossy()
                        .into_owned();
                    best_props = props;
                }
            }
        }

        let lim_bytes = unsafe {
            std::slice::from_raw_parts(best_props.limits_raw.as_ptr() as *const u8, 504)
        };
        let lim_u32 = |off: usize| -> u32 {
            u32::from_ne_bytes(lim_bytes[off..off + 4].try_into().unwrap())
        };
        let lim_u64 = |off: usize| -> u64 {
            u64::from_ne_bytes(lim_bytes[off..off + 8].try_into().unwrap())
        };
        let max_storage_buffer_range = lim_u32(28).max(128 * 1024 * 1024);
        let max_push_constants_size = lim_u32(32).max(128);
        let max_compute_workgroup_count = [
            lim_u32(220).max(65535),
            lim_u32(224).max(65535),
            lim_u32(228).max(65535),
        ];
        let min_storage_buffer_offset_alignment = lim_u64(328).max(1);
        let timestamp_period_ns = f32::from_ne_bytes(lim_bytes[424..428].try_into().unwrap()) as f64;
        let non_coherent_atom_size = lim_u64(496).max(1);

        let mut qf_cnt = 0u32;
        unsafe { get_qf_props(best_phys, &mut qf_cnt, ptr::null_mut()) };
        let mut qfs = vec![VkQueueFamilyProperties::default(); qf_cnt as usize];
        unsafe { get_qf_props(best_phys, &mut qf_cnt, qfs.as_mut_ptr()) };
        let qf_idx = qfs
            .iter()
            .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            .ok_or("no Vulkan compute queue family")? as u32;

        let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        unsafe { get_phys_mem(best_phys, &mut mem_props) };
        let has_unified_mem = (0..mem_props.memory_type_count as usize).any(|i| {
            let f = mem_props.memory_types[i].property_flags;
            (f & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
                == (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        });
        let is_uma = best_type != 2 && has_unified_mem;

        let dp4a_env_ok = std::env::var("AEGON_VK_DP4A")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let f16_env_ok = std::env::var("AEGON_VK_F16")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let mut ext_has_pipe_exec = false;
        let mut ext_has_f16i8 = false;
        let mut ext_priority: Option<&CStr> = None;
        if let Ok(enum_exts) = unsafe {
            load_vk_proc::<PfnEnumerateDeviceExtensionProperties>(
                get_proc,
                instance,
                "vkEnumerateDeviceExtensionProperties",
            )
        } {
            let mut ext_cnt = 0u32;
            if unsafe { enum_exts(best_phys, ptr::null(), &mut ext_cnt, ptr::null_mut()) } == VK_SUCCESS
                && ext_cnt > 0
            {
                let mut exts: Vec<VkExtensionProperties> = vec![unsafe { std::mem::zeroed() }; ext_cnt as usize];
                if unsafe { enum_exts(best_phys, ptr::null(), &mut ext_cnt, exts.as_mut_ptr()) } == VK_SUCCESS {
                    for e in &exts[..ext_cnt as usize] {
                        let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }.to_string_lossy();
                        if name == "VK_KHR_pipeline_executable_properties" {
                            ext_has_pipe_exec = true;
                        } else if name == "VK_KHR_shader_float16_int8" {
                            ext_has_f16i8 = true;
                        } else if name == "VK_KHR_global_priority" {
                            ext_priority = Some(c"VK_KHR_global_priority");
                        } else if name == "VK_EXT_global_priority" && ext_priority.is_none() {
                            ext_priority = Some(c"VK_EXT_global_priority");
                        }
                    }
                }
            }
        }
        let mut dp_feat = VkPhysicalDeviceShaderIntegerDotProductFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
            p_next: ptr::null_mut(),
            shader_integer_dot_product: 0,
        };
        let mut m4_feat = VkPhysicalDeviceMaintenance4Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES,
            p_next: ptr::null_mut(),
            maintenance4: 0,
        };
        let mut f16_feat = VkPhysicalDeviceShaderFloat16Int8Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            p_next: ptr::null_mut(),
            shader_float16: 0,
            shader_int8: 0,
        };
        let mut pep_feat = VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
            p_next: ptr::null_mut(),
            pipeline_executable_info: 0,
        };
        let mut has_dp4a = false;
        let mut has_maintenance4 = false;
        let mut has_f16 = false;
        let mut has_pipe_exec_props = false;
        let can_vk12 = inst_api_ver >= vk_make_api_version(0, 1, 2, 0)
            && best_api_ver >= vk_make_api_version(0, 1, 2, 0);
        let can_vk13 = inst_api_ver >= vk_make_api_version(0, 1, 3, 0)
            && best_api_ver >= vk_make_api_version(0, 1, 3, 0);
        let query_f16 = can_vk12 || ext_has_f16i8;
        let query_dp4a = can_vk13;
        let query_m4 = can_vk13;
        if let Ok(get_feat2) = unsafe {
            load_vk_proc::<PfnGetPhysicalDeviceFeatures2>(get_proc, instance, "vkGetPhysicalDeviceFeatures2")
        } {
            let mut head: *mut c_void = ptr::null_mut();
            if ext_has_pipe_exec {
                pep_feat.p_next = head;
                head = (&mut pep_feat as *mut VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR).cast();
            }
            if query_m4 {
                m4_feat.p_next = head;
                head = (&mut m4_feat as *mut VkPhysicalDeviceMaintenance4Features).cast();
            }
            if query_dp4a {
                dp_feat.p_next = head;
                head = (&mut dp_feat as *mut VkPhysicalDeviceShaderIntegerDotProductFeatures).cast();
            }
            if query_f16 {
                f16_feat.p_next = head;
                head = (&mut f16_feat as *mut VkPhysicalDeviceShaderFloat16Int8Features).cast();
            }
            if !head.is_null() {
                let mut f2 = VkPhysicalDeviceFeatures2 {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                    p_next: head,
                    features: [0; 55],
                };
                unsafe { get_feat2(best_phys, &mut f2) };
                if query_f16 && f16_env_ok && f16_feat.shader_float16 != 0 {
                    has_f16 = true;
                }
                if dp4a_env_ok && query_dp4a && dp_feat.shader_integer_dot_product != 0 {
                    has_dp4a = true;
                }
                if query_m4 && m4_feat.maintenance4 != 0 {
                    has_maintenance4 = true;
                }
                if ext_has_pipe_exec && pep_feat.pipeline_executable_info != 0 {
                    has_pipe_exec_props = true;
                }
            }
        }
        let (subgroup_size, subgroup_ops, flat_gemv_ok) = if let Ok(get_props2) = unsafe {
            load_vk_proc::<PfnGetPhysicalDeviceProperties2>(get_proc, instance, "vkGetPhysicalDeviceProperties2")
        } {
            let mut sub_props = VkPhysicalDeviceSubgroupProperties {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                p_next: ptr::null_mut(),
                subgroup_size: 0,
                supported_stages: 0,
                supported_operations: 0,
                quad_operations_in_all_stages: 0,
            };
            let mut p2 = VkPhysicalDeviceProperties2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                p_next: (&mut sub_props as *mut VkPhysicalDeviceSubgroupProperties).cast(),
                properties: unsafe { std::mem::zeroed() },
            };
            unsafe { get_props2(best_phys, &mut p2) };
            (
                sub_props.subgroup_size,
                sub_props.supported_operations,
                subgroup_supports_flat_gemv(sub_props.subgroup_size, sub_props.supported_operations),
            )
        } else {
            (0, 0, true)
        };
        f16_feat.shader_float16 = if has_f16 { 1 } else { 0 };
        f16_feat.shader_int8 = 0;
        f16_feat.p_next = ptr::null_mut();
        dp_feat.shader_integer_dot_product = if has_dp4a { 1 } else { 0 };
        dp_feat.p_next = ptr::null_mut();
        m4_feat.maintenance4 = if has_maintenance4 { 1 } else { 0 };
        m4_feat.p_next = ptr::null_mut();
        pep_feat.pipeline_executable_info = if has_pipe_exec_props { 1 } else { 0 };
        pep_feat.p_next = ptr::null_mut();
        let mut dev_pnext_mut: *mut c_void = ptr::null_mut();
        if has_pipe_exec_props {
            pep_feat.p_next = dev_pnext_mut;
            dev_pnext_mut = (&mut pep_feat as *mut VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR).cast();
        }
        if has_maintenance4 {
            m4_feat.p_next = dev_pnext_mut;
            dev_pnext_mut = (&mut m4_feat as *mut VkPhysicalDeviceMaintenance4Features).cast();
        }
        if has_dp4a {
            dp_feat.p_next = dev_pnext_mut;
            dev_pnext_mut = (&mut dp_feat as *mut VkPhysicalDeviceShaderIntegerDotProductFeatures).cast();
        }
        if has_f16 {
            f16_feat.p_next = dev_pnext_mut;
            dev_pnext_mut = (&mut f16_feat as *mut VkPhysicalDeviceShaderFloat16Int8Features).cast();
        }
        let dev_pnext: *const c_void = dev_pnext_mut;
        let pep_ext_name = CString::new("VK_KHR_pipeline_executable_properties").unwrap();
        let f16_ext_name = CString::new("VK_KHR_shader_float16_int8").unwrap();
        let mut enabled_exts: Vec<*const c_char> = Vec::new();
        if has_pipe_exec_props {
            enabled_exts.push(pep_ext_name.as_ptr());
        }
        if has_f16 && !can_vk12 {
            enabled_exts.push(f16_ext_name.as_ptr());
        }

        let create = |exts: &[*const c_char], queue_pnext: *const c_void| {
            let prio = 1.0f32;
            let qci = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: queue_pnext,
                flags: 0,
                queue_family_index: qf_idx,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            let dci = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: dev_pnext,
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &qci,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: exts.len() as u32,
                pp_enabled_extension_names: if exts.is_empty() { ptr::null() } else { exts.as_ptr() },
                p_enabled_features: ptr::null(),
            };
            let mut device: VkDevice = ptr::null_mut();
            let rc = unsafe { create_device(best_phys, &dci, ptr::null(), &mut device) };
            if rc != VK_SUCCESS || device.is_null() { Err(rc) } else { Ok(device) }
        };
        let log_init = std::env::var("AEGON_VK_PROFILE").map(|v| v == "1").unwrap_or(false);
        let mut global_priority = None;
        let mut created = None;
        if let (Some(want), Some(ext)) = (want_priority, ext_priority) {
            let gp = VkDeviceQueueGlobalPriorityCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO,
                p_next: ptr::null(),
                global_priority: want.vk_value(),
            };
            enabled_exts.push(ext.as_ptr());
            match create(&enabled_exts, (&gp as *const VkDeviceQueueGlobalPriorityCreateInfo).cast()) {
                Ok(d) => {
                    global_priority = Some(want);
                    created = Some(d);
                }
                Err(rc) => {
                    enabled_exts.pop();
                    if log_init {
                        eprintln!("[vk] queue priority {want:?} refused: {rc}");
                    }
                }
            }
        }
        if log_init {
            eprintln!(
                "[vk] subgroup: size={subgroup_size}, arith={}, shuffle={}, flat_gemv_ok={flat_gemv_ok}",
                (subgroup_ops & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0,
                (subgroup_ops & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0
            );
            eprintln!(
                "[vk] queue priority: wanted {want_priority:?}, extension {ext_priority:?}, got {global_priority:?}"
            );
        }
        let device = match created.map_or_else(|| create(&enabled_exts, ptr::null()), Ok) {
            Ok(d) => d,
            Err(rc) => {
                unsafe { destroy_instance(instance, ptr::null()) };
                return Err(format!("vkCreateDevice failed: {rc}"));
            }
        };

        let destroy_device: PfnDestroyDevice = unsafe { load_vk_proc(get_proc, instance, "vkDestroyDevice")? };
        let get_device_queue: PfnGetDeviceQueue = unsafe { load_vk_proc(get_proc, instance, "vkGetDeviceQueue")? };
        let create_buffer: PfnCreateBuffer = unsafe { load_vk_proc(get_proc, instance, "vkCreateBuffer")? };
        let destroy_buffer: PfnDestroyBuffer = unsafe { load_vk_proc(get_proc, instance, "vkDestroyBuffer")? };
        let get_buf_mem_reqs: PfnGetBufferMemoryRequirements = unsafe { load_vk_proc(get_proc, instance, "vkGetBufferMemoryRequirements")? };
        let alloc_memory: PfnAllocateMemory = unsafe { load_vk_proc(get_proc, instance, "vkAllocateMemory")? };
        let free_memory: PfnFreeMemory = unsafe { load_vk_proc(get_proc, instance, "vkFreeMemory")? };
        let bind_buf_mem: PfnBindBufferMemory = unsafe { load_vk_proc(get_proc, instance, "vkBindBufferMemory")? };
        let map_memory: PfnMapMemory = unsafe { load_vk_proc(get_proc, instance, "vkMapMemory")? };
        let unmap_memory: PfnUnmapMemory = unsafe { load_vk_proc(get_proc, instance, "vkUnmapMemory")? };
        let flush_mapped_mem: PfnFlushMappedMemoryRanges = unsafe { load_vk_proc(get_proc, instance, "vkFlushMappedMemoryRanges")? };
        let invalidate_mapped_mem: PfnInvalidateMappedMemoryRanges = unsafe { load_vk_proc(get_proc, instance, "vkInvalidateMappedMemoryRanges")? };
        let create_shader: PfnCreateShaderModule = unsafe { load_vk_proc(get_proc, instance, "vkCreateShaderModule")? };
        let destroy_shader: PfnDestroyShaderModule = unsafe { load_vk_proc(get_proc, instance, "vkDestroyShaderModule")? };
        let create_dsl: PfnCreateDescriptorSetLayout = unsafe { load_vk_proc(get_proc, instance, "vkCreateDescriptorSetLayout")? };
        let destroy_dsl: PfnDestroyDescriptorSetLayout = unsafe { load_vk_proc(get_proc, instance, "vkDestroyDescriptorSetLayout")? };
        let create_pipe_layout: PfnCreatePipelineLayout = unsafe { load_vk_proc(get_proc, instance, "vkCreatePipelineLayout")? };
        let destroy_pipe_layout: PfnDestroyPipelineLayout = unsafe { load_vk_proc(get_proc, instance, "vkDestroyPipelineLayout")? };
        let create_pipe_cache: PfnCreatePipelineCache = unsafe { load_vk_proc(get_proc, instance, "vkCreatePipelineCache")? };
        let get_pipe_cache_data: PfnGetPipelineCacheData = unsafe { load_vk_proc(get_proc, instance, "vkGetPipelineCacheData")? };
        let destroy_pipe_cache: PfnDestroyPipelineCache = unsafe { load_vk_proc(get_proc, instance, "vkDestroyPipelineCache")? };
        let create_compute_pipes: PfnCreateComputePipelines = unsafe { load_vk_proc(get_proc, instance, "vkCreateComputePipelines")? };
        let destroy_pipeline: PfnDestroyPipeline = unsafe { load_vk_proc(get_proc, instance, "vkDestroyPipeline")? };
        let create_desc_pool: PfnCreateDescriptorPool = unsafe { load_vk_proc(get_proc, instance, "vkCreateDescriptorPool")? };
        let destroy_desc_pool: PfnDestroyDescriptorPool = unsafe { load_vk_proc(get_proc, instance, "vkDestroyDescriptorPool")? };
        let alloc_desc_sets: PfnAllocateDescriptorSets = unsafe { load_vk_proc(get_proc, instance, "vkAllocateDescriptorSets")? };
        let free_desc_sets: PfnFreeDescriptorSets = unsafe { load_vk_proc(get_proc, instance, "vkFreeDescriptorSets")? };
        let reset_desc_pool: PfnResetDescriptorPool = unsafe { load_vk_proc(get_proc, instance, "vkResetDescriptorPool")? };
        let update_desc_sets: PfnUpdateDescriptorSets = unsafe { load_vk_proc(get_proc, instance, "vkUpdateDescriptorSets")? };
        let create_cmd_pool: PfnCreateCommandPool = unsafe { load_vk_proc(get_proc, instance, "vkCreateCommandPool")? };
        let destroy_cmd_pool: PfnDestroyCommandPool = unsafe { load_vk_proc(get_proc, instance, "vkDestroyCommandPool")? };
        let alloc_cmd_bufs: PfnAllocateCommandBuffers = unsafe { load_vk_proc(get_proc, instance, "vkAllocateCommandBuffers")? };
        let reset_cmd_buf: PfnResetCommandBuffer = unsafe { load_vk_proc(get_proc, instance, "vkResetCommandBuffer")? };
        let begin_cmd_buf: PfnBeginCommandBuffer = unsafe { load_vk_proc(get_proc, instance, "vkBeginCommandBuffer")? };
        let end_cmd_buf: PfnEndCommandBuffer = unsafe { load_vk_proc(get_proc, instance, "vkEndCommandBuffer")? };
        let cmd_bind_pipeline: PfnCmdBindPipeline = unsafe { load_vk_proc(get_proc, instance, "vkCmdBindPipeline")? };
        let cmd_bind_desc_sets: PfnCmdBindDescriptorSets = unsafe { load_vk_proc(get_proc, instance, "vkCmdBindDescriptorSets")? };
        let cmd_push_constants: PfnCmdPushConstants = unsafe { load_vk_proc(get_proc, instance, "vkCmdPushConstants")? };
        let cmd_dispatch: PfnCmdDispatch = unsafe { load_vk_proc(get_proc, instance, "vkCmdDispatch")? };
        let cmd_pipeline_barrier: PfnCmdPipelineBarrier = unsafe { load_vk_proc(get_proc, instance, "vkCmdPipelineBarrier")? };
        let cmd_copy_buffer: PfnCmdCopyBuffer = unsafe { load_vk_proc(get_proc, instance, "vkCmdCopyBuffer")? };
        let cmd_fill_buffer: PfnCmdFillBuffer = unsafe { load_vk_proc(get_proc, instance, "vkCmdFillBuffer")? };
        let create_fence: PfnCreateFence = unsafe { load_vk_proc(get_proc, instance, "vkCreateFence")? };
        let destroy_fence: PfnDestroyFence = unsafe { load_vk_proc(get_proc, instance, "vkDestroyFence")? };
        let wait_for_fences: PfnWaitForFences = unsafe { load_vk_proc(get_proc, instance, "vkWaitForFences")? };
        let reset_fences: PfnResetFences = unsafe { load_vk_proc(get_proc, instance, "vkResetFences")? };
        let queue_submit: PfnQueueSubmit = unsafe { load_vk_proc(get_proc, instance, "vkQueueSubmit")? };
        let queue_wait_idle: PfnQueueWaitIdle = unsafe { load_vk_proc(get_proc, instance, "vkQueueWaitIdle")? };
        let (get_pipe_exec_props, get_pipe_exec_stats) = if has_pipe_exec_props {
            let load_dev = |name: &str| -> *mut c_void {
                let c = CString::new(name).unwrap();
                if let Ok(gdpa) = unsafe { load_vk_proc::<PfnGetDeviceProcAddr>(get_proc, instance, "vkGetDeviceProcAddr") } {
                    let p = unsafe { gdpa(device, c.as_ptr()) };
                    if !p.is_null() {
                        return p;
                    }
                }
                unsafe { get_proc(instance, c.as_ptr()) }
            };
            let p1 = load_dev("vkGetPipelineExecutablePropertiesKHR");
            let p2 = load_dev("vkGetPipelineExecutableStatisticsKHR");
            if !p1.is_null() && !p2.is_null() {
                unsafe {
                    (
                        Some(std::mem::transmute::<*mut c_void, PfnGetPipelineExecutablePropertiesKHR>(p1)),
                        Some(std::mem::transmute::<*mut c_void, PfnGetPipelineExecutableStatisticsKHR>(p2)),
                    )
                }
            } else {
                has_pipe_exec_props = false;
                (None, None)
            }
        } else {
            (None, None)
        };

        let mut queue: VkQueue = ptr::null_mut();
        unsafe { get_device_queue(device, qf_idx, 0, &mut queue) };

        let cpci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: qf_idx,
        };
        let mut cmd_pool: VkCommandPool = 0;
        let rc = unsafe { create_cmd_pool(device, &cpci, ptr::null(), &mut cmd_pool) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateCommandPool failed: {rc}"));
        }
        let cbai = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
        let rc = unsafe { alloc_cmd_bufs(device, &cbai, &mut cmd_buf) };
        if rc != VK_SUCCESS {
            return Err(format!("vkAllocateCommandBuffers failed: {rc}"));
        }

        let fci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = 0;
        let rc = unsafe { create_fence(device, &fci, ptr::null(), &mut fence) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateFence failed: {rc}"));
        }

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 32768,
        };
        let dpci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 8192,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        let mut desc_pool: VkDescriptorPool = 0;
        let rc = unsafe { create_desc_pool(device, &dpci, ptr::null(), &mut desc_pool) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateDescriptorPool failed: {rc}"));
        }

        let cache_pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: (DESC_CACHE_MAX_SETS as u32) * 8,
        };
        let cdpci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            max_sets: DESC_CACHE_MAX_SETS as u32,
            pool_size_count: 1,
            p_pool_sizes: &cache_pool_size,
        };
        let mut cache_desc_pool: VkDescriptorPool = 0;
        let rc = unsafe { create_desc_pool(device, &cdpci, ptr::null(), &mut cache_desc_pool) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateDescriptorPool(cache) failed: {rc}"));
        }

        let profiler = if (force_timestamps || std::env::var("AEGON_VK_PROFILE").map(|v| v == "1").unwrap_or(false))
            && qfs[qf_idx as usize].timestamp_valid_bits > 0
            && timestamp_period_ns > 0.0
        {
            let cap = 4096u32;
            let qpci = VkQueryPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                query_type: VK_QUERY_TYPE_TIMESTAMP,
                query_count: cap,
                pipeline_statistics: 0,
            };
            let create_qp: Option<PfnCreateQueryPool> = unsafe { load_vk_proc(get_proc, instance, "vkCreateQueryPool").ok() };
            let destroy_qp: Option<PfnDestroyQueryPool> = unsafe { load_vk_proc(get_proc, instance, "vkDestroyQueryPool").ok() };
            let cmd_reset_qp: Option<PfnCmdResetQueryPool> = unsafe { load_vk_proc(get_proc, instance, "vkCmdResetQueryPool").ok() };
            let cmd_write_ts: Option<PfnCmdWriteTimestamp> = unsafe { load_vk_proc(get_proc, instance, "vkCmdWriteTimestamp").ok() };
            let get_qp_res: Option<PfnGetQueryPoolResults> = unsafe { load_vk_proc(get_proc, instance, "vkGetQueryPoolResults").ok() };
            if let (Some(cqp), Some(dqp), Some(rqp), Some(wts), Some(gqr)) =
                (create_qp, destroy_qp, cmd_reset_qp, cmd_write_ts, get_qp_res)
            {
                let mut pool: VkQueryPool = 0;
                if unsafe { cqp(device, &qpci, ptr::null(), &mut pool) } == VK_SUCCESS {
                    Some(VkTsProfiler {
                        pool,
                        cap,
                        period_ns: timestamp_period_ns,
                        marks: std::sync::Mutex::new(Vec::with_capacity(cap as usize)),
                        destroy_query_pool: dqp,
                        cmd_reset_query_pool: rqp,
                        cmd_write_timestamp: wts,
                        get_query_pool_results: gqr,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let mut cache_sig: u64 = 0xcbf29ce484222325;
        for spv in [
            SPV_Q4_GEMV, SPV_Q4_GEMV_FLAT, SPV_Q4_GEMV_F16, SPV_Q4_GEMV_GLU, SPV_Q4_GEMV_GLU_FLAT, SPV_Q4_GEMV_GLU_F16,
            SPV_Q4_GEMM, SPV_Q4_GEMM_EXACT, SPV_Q4_GEMM_GLU_EXACT, SPV_Q4_GEMM_F16, SPV_Q4_GEMM_DP4A, SPV_Q4_GEMM_DP4A_TILED,
            SPV_QUANT_ACT, SPV_QUANT_ACT_VERIFY, SPV_FWHT, SPV_FITQ_FWHT, SPV_FITQ_GEMM, SPV_FITQ_DENSE_GEMM, SPV_QUANT_ACT_HAD, SPV_Q2K_GEMV, SPV_Q4K_GEMV,
            SPV_Q2G32_GEMV, SPV_Q2G32_GEMV_GLU, SPV_Q2G32_GEMM, SPV_Q2G32_GEMM_GLU,
            SPV_Q2G32_GEMM_DP4A, SPV_Q2G32_GEMM_DP4A_GLU, SPV_Q2G32_TRUNK_GEMM_DP4A, SPV_Q2G32_GEMM_DP4A_TILED,
            SPV_Q2G64_GEMV, SPV_Q2G64_GEMV_GLU, SPV_Q2G64_GEMM_DP4A, SPV_Q2G64_GEMM_DP4A_TILED,
            SPV_Q3G32_GEMV, SPV_Q3G32_GEMV_GLU, SPV_Q3G32_GEMM_EXACT, SPV_Q3G32_GEMM_GLU_EXACT, SPV_Q3G32_GEMM_DP4A, SPV_Q3G32_GEMM_DP4A_TILED,
            SPV_F32_GEMV, SPV_RMSNORM, SPV_RMSNORM_FUSE, SPV_RMSNORM_BATCH, SPV_ACT_MUL, SPV_ATTN,
            SPV_ATTN_Q8, SPV_ATTN_Q8_OLD, SPV_ATTN_Q8_COMBINE,
            SPV_DELTANET, SPV_CONV_SILU, SPV_QWEN4_CONV_SILU, SPV_QKNORM_ROPE, SPV_QKNORM_ROPE_Q8,
            SPV_HC_OPS, SPV_HC_OPS_BATCH, SPV_MOE_GATHER_Q8,
            SPV_Q4_VERIFY_GEMM, SPV_Q4_VERIFY_FLAT8, SPV_Q4_VERIFY_GEMM_GLU,
            SPV_Q3G32_VERIFY_GEMM, SPV_Q3G32_VERIFY_GEMM_GLU,
            SPV_Q4_VERIFY_DP4A, SPV_Q4_VERIFY_DP4A_GLU,
            SPV_Q3G32_VERIFY_DP4A, SPV_Q3G32_VERIFY_DP4A_GLU,
            SPV_Q2G32_VERIFY_GEMM, SPV_Q2G32_VERIFY_GEMM_GLU,
            SPV_Q2G64_VERIFY_GEMM, SPV_Q2G64_VERIFY_GEMM_GLU,
            SPV_Q2G64_MOE_GEMV, SPV_Q2G64_MOE_GEMM, SPV_Q2G64_MOE_GEMM_GLU,
            SPV_Q3G32_MOE_GEMV, SPV_Q3G32_MOE_GEMM, SPV_Q3G32_MOE_GEMM_GLU,
            SPV_CONV_SILU_VERIFY, SPV_DELTANET_VERIFY, SPV_SOFTCAP, SPV_ARGMAX_S1, SPV_ARGMAX_S2,
            SPV_MOE_TOPK, SPV_MOE_GROUP, SPV_MOE_REDUCE,
            SPV_SHORTCONV, SPV_HEAD_GATE,
            SPV_MOE_Q4_GLU, SPV_MOE_Q4_DOWN, SPV_MOE_Q3_GLU, SPV_MOE_Q3_DOWN,
            SPV_MOE_Q2G32_GLU, SPV_MOE_Q2G32_DOWN,
            SPV_Q4_VERIFY_DP4A_B8, SPV_Q4_VERIFY_DP4A_GLU_B8,
            SPV_Q4_VERIFY_DP4A_LANE, SPV_Q4_VERIFY_DP4A_GLU_LANE,
            SPV_DORY2_GDP, SPV_DORY2_NORM_COND, SPV_DORY2_ELEM, SPV_DORY2_BF16_GEMM, SPV_DORY2_Q4_ADAPTER_UP,
        ] {
            for &b in spv {
                cache_sig = (cache_sig ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
        let configured_cache_path = explicit_cache_path
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .or_else(|| VK_CACHE_PATH_OVERRIDE.with(|cell| cell.borrow().clone()));
        let cache_path = configured_cache_path.unwrap_or_else(|| {
            std::env::temp_dir().join(format!("aegon_vk_cache_{cache_sig:016x}.bin"))
        });
        let init_cache = std::fs::read(&cache_path).unwrap_or_default();
        let pcci = VkPipelineCacheCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            initial_data_size: init_cache.len(),
            p_initial_data: if init_cache.is_empty() { ptr::null() } else { init_cache.as_ptr().cast() },
        };
        let mut pipe_cache: VkPipelineCache = 0;
        let _ = unsafe { create_pipe_cache(device, &pcci, ptr::null(), &mut pipe_cache) };

        let shared_push_range = max_push_constants_size.min(128);
        let mut shared_dsls = [0u64; 9];
        let mut shared_layouts = [0u64; 9];
        for n_b in 1usize..=8usize {
            let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..n_b as u32)
                .map(|b| VkDescriptorSetLayoutBinding {
                    binding: b,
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
                binding_count: n_b as u32,
                p_bindings: bindings.as_ptr(),
            };
            let mut dsl: VkDescriptorSetLayout = 0;
            let rc = unsafe { create_dsl(device, &dslci, ptr::null(), &mut dsl) };
            if rc != VK_SUCCESS {
                return Err(format!("vkCreateDescriptorSetLayout(shared {n_b}) failed: {rc}"));
            }
            let pcr = VkPushConstantRange {
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: shared_push_range,
            };
            let plci = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &dsl,
                push_constant_range_count: 1,
                p_push_constant_ranges: &pcr,
            };
            let mut layout: VkPipelineLayout = 0;
            let rc = unsafe { create_pipe_layout(device, &plci, ptr::null(), &mut layout) };
            if rc != VK_SUCCESS {
                return Err(format!("vkCreatePipelineLayout(shared {n_b}) failed: {rc}"));
            }
            shared_dsls[n_b] = dsl;
            shared_layouts[n_b] = layout;
        }

        let make_pipe_from_sm = |sm: VkShaderModule,
                                 num_bindings: u32,
                                 push_bytes: u32,
                                 flags: VkFlags,
                                 cache: VkPipelineCache,
                                 spec_u32s: &[u32]|
         -> Result<VkPipelineObj, String> {
            let (dsl, layout, owns_layout) = if (1..=8).contains(&num_bindings)
                && push_bytes <= shared_push_range
            {
                (
                    shared_dsls[num_bindings as usize],
                    shared_layouts[num_bindings as usize],
                    false,
                )
            } else {
                let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..num_bindings)
                    .map(|b| VkDescriptorSetLayoutBinding {
                        binding: b,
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
                    p_bindings: bindings.as_ptr(),
                };
                let mut dsl: VkDescriptorSetLayout = 0;
                let rc = unsafe { create_dsl(device, &dslci, ptr::null(), &mut dsl) };
                if rc != VK_SUCCESS {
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
                let rc = unsafe { create_pipe_layout(device, &plci, ptr::null(), &mut layout) };
                if rc != VK_SUCCESS {
                    return Err(format!("vkCreatePipelineLayout failed: {rc}"));
                }
                (dsl, layout, true)
            };
            let entry = CString::new("main").unwrap();
            let map_entries: Vec<VkSpecializationMapEntry> = (0..spec_u32s.len())
                .map(|i| VkSpecializationMapEntry {
                    constant_id: i as u32,
                    offset: (i * std::mem::size_of::<u32>()) as u32,
                    size: std::mem::size_of::<u32>(),
                })
                .collect();
            let spec_info = VkSpecializationInfo {
                map_entry_count: map_entries.len() as u32,
                p_map_entries: map_entries.as_ptr(),
                data_size: std::mem::size_of_val(spec_u32s),
                p_data: spec_u32s.as_ptr() as *const c_void,
            };
            let p_spec = if spec_u32s.is_empty() {
                ptr::null()
            } else {
                &spec_info as *const VkSpecializationInfo as *const c_void
            };
            let cpci = VkComputePipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                p_next: ptr::null(),
                flags,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module: sm,
                    p_name: entry.as_ptr(),
                    p_specialization_info: p_spec,
                },
                layout,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
            };
            let mut pipeline: VkPipeline = 0;
            let rc = unsafe { create_compute_pipes(device, cache, 1, &cpci, ptr::null(), &mut pipeline) };
            if rc != VK_SUCCESS {
                return Err(format!("vkCreateComputePipelines failed: {rc}"));
            }
            Ok(VkPipelineObj { dsl, layout, pipeline, num_bindings, owns_layout })
        };

        let make_shader = |spv: &[u8]| -> Result<VkShaderModule, String> {
            let smci = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                code_size: spv.len(),
                p_code: spv.as_ptr() as *const u32,
            };
            let mut sm: VkShaderModule = 0;
            let rc = unsafe { create_shader(device, &smci, ptr::null(), &mut sm) };
            if rc != VK_SUCCESS {
                return Err(format!("vkCreateShaderModule failed: {rc}"));
            }
            Ok(sm)
        };

        let make_pipe_ex = |spv: &[u8],
                            num_bindings: u32,
                            push_bytes: u32,
                            flags: VkFlags,
                            cache: VkPipelineCache|
         -> Result<VkPipelineObj, String> {
            let sm = make_shader(spv)?;
            let res = make_pipe_from_sm(sm, num_bindings, push_bytes, flags, cache, &[]);
            unsafe { destroy_shader(device, sm, ptr::null()) };
            res
        };

        let make_pipe = |spv: &[u8], num_bindings: u32, push_bytes: u32| -> Result<VkPipelineObj, String> {
            make_pipe_ex(spv, num_bindings, push_bytes, 0, pipe_cache)
        };

        let make_pipe_spec5 = |spv: &[u8], num_bindings: u32, push_bytes: u32| -> Result<[VkPipelineObj; 5], String> {
            let sm = make_shader(spv)?;
            let mut out = Vec::with_capacity(5);
            for t_spec in 0u32..5u32 {
                match make_pipe_from_sm(sm, num_bindings, push_bytes, 0, pipe_cache, &[t_spec]) {
                    Ok(p) => out.push(p),
                    Err(e) => {
                        unsafe { destroy_shader(device, sm, ptr::null()) };
                        return Err(e);
                    }
                }
            }
            unsafe { destroy_shader(device, sm, ptr::null()) };
            Ok(out.try_into().unwrap_or_else(|_| unreachable!()))
        };

        let f16_decode_ok = has_f16
            && std::env::var("AEGON_VK_F16_DECODE").map(|v| v == "1").unwrap_or(false);
        let f16_prefill_env = std::env::var("AEGON_VK_F16_PREFILL").ok();
        let f16_prefill_ok = select_f16_prefill_enabled(f16_prefill_env.as_deref(), has_f16);
        let flat_mode: u32 = if f16_decode_ok {
            0
        } else {
            std::env::var("AEGON_VK_FLAT_GEMV")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(1)
        };
        let mut flat_gemv_supported = flat_gemv_ok;
        let p_q4_gemv = if f16_decode_ok {
            make_pipe(SPV_Q4_GEMV_F16, 3, 32).or_else(|_| make_pipe(SPV_Q4_GEMV, 3, 32))?
        } else {
            make_pipe(SPV_Q4_GEMV, 3, 32)?
        };
        let p_q4_gemv_glu = if f16_decode_ok {
            make_pipe(SPV_Q4_GEMV_GLU_F16, 3, 36).or_else(|_| make_pipe(SPV_Q4_GEMV_GLU, 3, 36))?
        } else {
            make_pipe(SPV_Q4_GEMV_GLU, 3, 36)?
        };
        let (p_q4_gemv_flat, p_q4_gemv_glu_flat) = if flat_gemv_supported {
            match make_pipe(SPV_Q4_GEMV_FLAT, 3, 32) {
                Ok(pf) => match make_pipe(SPV_Q4_GEMV_GLU_FLAT, 3, 36) {
                    Ok(pgf) => (pf, pgf),
                    Err(_) => {
                        unsafe { destroy_pipeline(device, pf.pipeline, ptr::null()) };
                        flat_gemv_supported = false;
                        (make_pipe(SPV_Q4_GEMV, 3, 32)?, make_pipe(SPV_Q4_GEMV_GLU, 3, 36)?)
                    }
                },
                Err(_) => {
                    flat_gemv_supported = false;
                    (make_pipe(SPV_Q4_GEMV, 3, 32)?, make_pipe(SPV_Q4_GEMV_GLU, 3, 36)?)
                }
            }
        } else {
            (make_pipe(SPV_Q4_GEMV, 3, 32)?, make_pipe(SPV_Q4_GEMV_GLU, 3, 36)?)
        };
        let use_flat_gemv = flat_gemv_supported && flat_mode >= 2;
        let p_q4_gemm = make_pipe(SPV_Q4_GEMM, 3, 32)?;
        let p_q4_gemm_exact = make_pipe(SPV_Q4_GEMM_EXACT, 3, 32)?;
        let p_q4_gemm_glu_exact = make_pipe(
            SPV_Q4_GEMM_GLU_EXACT,
            3,
            std::mem::size_of::<crate::ops::VerifyGemmGluPush>() as u32,
        )?;
        let p_q4_gemm_f16 = if f16_prefill_ok {
            make_pipe(SPV_Q4_GEMM_F16, 3, 32).ok()
        } else {
            None
        };
        let p_q4_gemm_dp4a = if has_dp4a {
            match make_pipe(SPV_Q4_GEMM_DP4A, 4, 36) {
                Ok(p) => Some(p),
                Err(_) => {
                    has_dp4a = false;
                    None
                }
            }
        } else {
            None
        };
        let tiled_disabled = std::env::var("AEGON_VK_DP4A_TILED").map(|v| v == "0").unwrap_or(false);
        let p_q4_gemm_dp4a_tiled = if has_dp4a && !tiled_disabled {
            make_pipe(SPV_Q4_GEMM_DP4A_TILED, 4, 36).ok()
        } else {
            None
        };
        let p_quant_act = make_pipe(SPV_QUANT_ACT, 3, 16)?;
        let p_fwht = make_pipe(SPV_FWHT, 2, 16)?;
        let p_fitq_fwht = make_pipe(SPV_FITQ_FWHT, 4, 36)?;
        let p_fitq_gemm = make_pipe(SPV_FITQ_GEMM, 3, 44)?;
        let p_fitq_dense_gemm = make_pipe(SPV_FITQ_DENSE_GEMM, 3, 44)?;
        let p_quant_act_had = make_pipe(SPV_QUANT_ACT_HAD, 3, 20)?;
        let p_q2k_gemv = make_pipe(SPV_Q2K_GEMV, 3, 24)?;
        let p_q4k_gemv = make_pipe(SPV_Q4K_GEMV, 3, 24)?;
        let p_q2g32_gemv = make_pipe(SPV_Q2G32_GEMV, 3, 32)?;
        let p_q2g32_gemv_glu = make_pipe(SPV_Q2G32_GEMV_GLU, 3, 36)?;
        let p_q2g32_gemm = make_pipe(SPV_Q2G32_GEMM, 3, 32)?;
        let p_q2g32_gemm_glu = make_pipe(SPV_Q2G32_GEMM_GLU, 4, 44)?;
        let p_q2g32_gemm_dp4a = if has_dp4a {
            make_pipe(SPV_Q2G32_GEMM_DP4A, 4, 36).ok()
        } else {
            None
        };
        let p_q2g32_gemm_dp4a_glu = if has_dp4a {
            make_pipe(SPV_Q2G32_GEMM_DP4A_GLU, 4, 44).ok()
        } else {
            None
        };
        let p_q2g32_trunk_gemm_dp4a = if has_dp4a {
            make_pipe(SPV_Q2G32_TRUNK_GEMM_DP4A, 4, 36).ok()
        } else {
            None
        };
        let p_q2g32_gemm_dp4a_tiled = if has_dp4a && !tiled_disabled {
            make_pipe(SPV_Q2G32_GEMM_DP4A_TILED, 4, 36).ok()
        } else {
            None
        };
        let p_q2g64_gemv = make_pipe(SPV_Q2G64_GEMV, 3, 32)?;
        let p_q2g64_gemv_glu = make_pipe(SPV_Q2G64_GEMV_GLU, 3, 36)?;
        let p_q2g64_moe_gemv = make_pipe(SPV_Q2G64_MOE_GEMV, 3, 32)?;
        let p_q2g64_moe_gemm = make_pipe(SPV_Q2G64_MOE_GEMM, 3, 32)?;
        let p_q2g64_moe_gemm_glu = make_pipe(SPV_Q2G64_MOE_GEMM_GLU, 4, 44)?;
        let p_q2g64_gemm_dp4a = if has_dp4a {
            make_pipe(SPV_Q2G64_GEMM_DP4A, 4, 36).ok()
        } else {
            None
        };
        let p_q2g64_gemm_dp4a_tiled = if has_dp4a && !tiled_disabled {
            make_pipe(SPV_Q2G64_GEMM_DP4A_TILED, 4, 36).ok()
        } else {
            None
        };
        let p_q3g32_gemv = make_pipe(SPV_Q3G32_GEMV, 3, 36)?;
        let p_q3g32_gemv_glu = make_pipe(SPV_Q3G32_GEMV_GLU, 3, 44)?;
        let p_q3g32_gemm_exact = make_pipe(
            SPV_Q3G32_GEMM_EXACT,
            3,
            std::mem::size_of::<crate::ops::Q3g32GemmPush>() as u32,
        )?;
        let p_q3g32_gemm_glu_exact = make_pipe(
            SPV_Q3G32_GEMM_GLU_EXACT,
            3,
            std::mem::size_of::<crate::ops::Q3VerifyGemmGluPush>() as u32,
        )?;
        let p_q3g32_moe_gemv = make_pipe(SPV_Q3G32_MOE_GEMV, 3, 36)?;
        let p_q3g32_moe_gemm = make_pipe(SPV_Q3G32_MOE_GEMM, 3, 36)?;
        let p_q3g32_moe_gemm_glu = make_pipe(SPV_Q3G32_MOE_GEMM_GLU, 4, 52)?;
        let p_q3g32_gemm_dp4a = if has_dp4a {
            make_pipe(SPV_Q3G32_GEMM_DP4A, 4, 40).ok()
        } else {
            None
        };
        let p_q3g32_gemm_dp4a_tiled = if has_dp4a && !tiled_disabled {
            make_pipe(SPV_Q3G32_GEMM_DP4A_TILED, 4, 40).ok()
        } else {
            None
        };
        let p_f32_gemv = make_pipe(SPV_F32_GEMV, 3, 20)?;
        let p_rmsnorm = make_pipe(
            SPV_RMSNORM,
            3,
            std::mem::size_of::<crate::ops::RmsNormPush>() as u32,
        )?;
        let p_rmsnorm_fuse = make_pipe(SPV_RMSNORM_FUSE, 3, 36)?;
        let p_act_mul = make_pipe(SPV_ACT_MUL, 3, 28)?;
        let p_attn = make_pipe(SPV_ATTN, 5, 56)?;
        let attn_pipe_flags = if force_timestamps && has_pipe_exec_props {
            VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR
        } else {
            0
        };
        let attn_pipe_cache = if attn_pipe_flags != 0 { 0 } else { pipe_cache };
        let p_attn_q8_old = make_pipe_ex(
            SPV_ATTN_Q8_OLD,
            4,
            std::mem::size_of::<crate::ops::AttnQ8Push>() as u32,
            attn_pipe_flags,
            attn_pipe_cache,
        )?;
        let p_attn_q8_combine = make_pipe_ex(
            SPV_ATTN_Q8_COMBINE,
            3,
            std::mem::size_of::<crate::ops::AttnQ8CombinePush>() as u32,
            attn_pipe_flags,
            attn_pipe_cache,
        )?;
        let p_attn_q8_new: [[VkPipelineObj; 4]; 3] = {
            let push_bytes = std::mem::size_of::<crate::ops::AttnQ8NewPush>() as u32;
            let sm = make_shader(SPV_ATTN_Q8)?;
            let mut rows_out: Vec<[VkPipelineObj; 4]> = Vec::with_capacity(3);
            for &spec_gh in &[1u32, 2, 4] {
                let mut row: Vec<VkPipelineObj> = Vec::with_capacity(4);
                for &spec_hd in &[64u32, 128, 256, 512] {
                    match make_pipe_from_sm(sm, 6, push_bytes, attn_pipe_flags, attn_pipe_cache, &[spec_gh, spec_hd]) {
                        Ok(p) => row.push(p),
                        Err(e) => {
                            unsafe { destroy_shader(device, sm, ptr::null()) };
                            return Err(e);
                        }
                    }
                }
                rows_out.push(row.try_into().unwrap_or_else(|_| unreachable!()));
            }
            unsafe { destroy_shader(device, sm, ptr::null()) };
            rows_out.try_into().unwrap_or_else(|_| unreachable!())
        };
        let p_deltanet = make_pipe(SPV_DELTANET, 4, 84)?;
        let p_conv_silu = make_pipe(SPV_CONV_SILU, 4, 24)?;
        let p_qknorm_rope = make_pipe(
            SPV_QKNORM_ROPE,
            4,
            std::mem::size_of::<crate::ops::QkNormRopePush>() as u32,
        )?;
        let p_qknorm_rope_q8 = make_pipe(
            SPV_QKNORM_ROPE_Q8,
            4,
            std::mem::size_of::<crate::ops::QkNormRopeQ8Push>() as u32,
        )?;
        let p_hc_ops = make_pipe(SPV_HC_OPS, 1, 36)?;
        let p_hc_ops_batch = make_pipe(SPV_HC_OPS_BATCH, 2, 48)?;
        let p_rmsnorm_batch = make_pipe(SPV_RMSNORM_BATCH, 3, 24)?;
        let p_qwen4_conv_silu = make_pipe(SPV_QWEN4_CONV_SILU, 4, 36)?;
        let p_moe_gather_q8 = make_pipe(SPV_MOE_GATHER_Q8, 5, 28)?;
        let verify_kernel = verify_kernel_env
            .unwrap_or(if has_dp4a { VerifyKernel::Dp4a } else { VerifyKernel::Cur });
        let (spv_q4_vg, spv_q4_vg_glu, spv_q3_vg, spv_q3_vg_glu, vg_bindings, vg_q4_push, vg_q4_glu_push, vg_q3_push, vg_q3_glu_push) = match verify_kernel {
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
                if !has_dp4a {
                    return Err("AEGON_VK_VERIFY_KERNEL=dp4a requires shaderIntegerDotProduct".into());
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
        let p_q4_verify_gemm = make_pipe_spec5(spv_q4_vg, vg_bindings, vg_q4_push)?;
        let p_q4_verify_flat8 = make_pipe_spec5(SPV_Q4_VERIFY_FLAT8, 3, std::mem::size_of::<crate::ops::VerifyGemmPush>() as u32)?;
        let p_q4_verify_gemm_glu = make_pipe_spec5(spv_q4_vg_glu, vg_bindings, vg_q4_glu_push)?;
        let p_q3g32_verify_gemm = make_pipe_spec5(spv_q3_vg, vg_bindings, vg_q3_push)?;
        let p_q3g32_verify_gemm_glu = make_pipe_spec5(spv_q3_vg_glu, vg_bindings, vg_q3_glu_push)?;
        let p_q2g32_verify_gemm = make_pipe(SPV_Q2G32_VERIFY_GEMM, 3, std::mem::size_of::<crate::ops::VerifyGemmPush>() as u32)?;
        let p_q2g32_verify_gemm_glu = make_pipe(SPV_Q2G32_VERIFY_GEMM_GLU, 3, std::mem::size_of::<crate::ops::VerifyGemmGluPush>() as u32)?;
        let p_q2g64_verify_gemm = make_pipe(SPV_Q2G64_VERIFY_GEMM, 3, std::mem::size_of::<crate::ops::VerifyGemmPush>() as u32)?;
        let p_q2g64_verify_gemm_glu = make_pipe(SPV_Q2G64_VERIFY_GEMM_GLU, 3, std::mem::size_of::<crate::ops::VerifyGemmGluPush>() as u32)?;
        let p_conv_silu_verify = make_pipe(SPV_CONV_SILU_VERIFY, 5, std::mem::size_of::<crate::ops::ConvSiluVerifyPush>() as u32)?;
        let p_deltanet_verify = make_pipe(SPV_DELTANET_VERIFY, 5, std::mem::size_of::<crate::ops::DeltaNetVerifyPush>() as u32)?;
        let p_softcap = make_pipe(SPV_SOFTCAP, 2, std::mem::size_of::<crate::ops::SoftcapPush>() as u32)?;
        let p_argmax_s1 = make_pipe(SPV_ARGMAX_S1, 3, std::mem::size_of::<crate::ops::ArgmaxS1Push>() as u32)?;
        let p_argmax_s2 = make_pipe(SPV_ARGMAX_S2, 3, std::mem::size_of::<crate::ops::ArgmaxS2Push>() as u32)?;
        let p_quant_act_verify = make_pipe(SPV_QUANT_ACT_VERIFY, 3, 16)?;
        let make_pipe_spec2 = |spv: &[u8], num_bindings: u32, push_bytes: u32| -> Result<[VkPipelineObj; 2], String> {
            let sm = make_shader(spv)?;
            let mut out = Vec::with_capacity(2);
            for spec in [0u32, 1u32] {
                match make_pipe_from_sm(sm, num_bindings, push_bytes, 0, pipe_cache, &[spec]) {
                    Ok(p) => out.push(p),
                    Err(e) => {
                        unsafe { destroy_shader(device, sm, ptr::null()) };
                        return Err(e);
                    }
                }
            }
            unsafe { destroy_shader(device, sm, ptr::null()) };
            Ok(out.try_into().unwrap_or_else(|_| unreachable!()))
        };
        let p_moe_topk = make_pipe(SPV_MOE_TOPK, 4, std::mem::size_of::<crate::ops::MoeTopkPush>() as u32)?;
        let p_moe_group = make_pipe(SPV_MOE_GROUP, 2, std::mem::size_of::<crate::ops::MoeGroupPush>() as u32)?;
        let p_moe_reduce = make_pipe(SPV_MOE_REDUCE, 2, std::mem::size_of::<crate::ops::MoeReducePush>() as u32)?;
        let p_shortconv = make_pipe(SPV_SHORTCONV, 5, std::mem::size_of::<crate::ops::ShortConvPush>() as u32)?;
        let p_head_gate = make_pipe(SPV_HEAD_GATE, 2, std::mem::size_of::<crate::ops::HeadGatePush>() as u32)?;
        let p_dory2_gdp = make_pipe(SPV_DORY2_GDP, 5, std::mem::size_of::<crate::ops::Dory2GdpPush>() as u32)?;
        let p_dory2_norm_cond = make_pipe(SPV_DORY2_NORM_COND, 3, std::mem::size_of::<crate::ops::Dory2NormCondPush>() as u32)?;
        let p_dory2_elem = make_pipe(SPV_DORY2_ELEM, 2, std::mem::size_of::<crate::ops::Dory2ElemPush>() as u32)?;
        let p_dory2_bf16_gemm = make_pipe(SPV_DORY2_BF16_GEMM, 3, std::mem::size_of::<crate::ops::Dory2Bf16GemmPush>() as u32)?;
        let p_dory2_q4_adapter_up = make_pipe(SPV_DORY2_Q4_ADAPTER_UP, 4, std::mem::size_of::<crate::ops::Dory2Q4AdapterUpPush>() as u32)?;
        let moe_glu_push = std::mem::size_of::<crate::ops::MoeGluPush>() as u32;
        let moe_down_push = std::mem::size_of::<crate::ops::MoeDownPush>() as u32;
        let p_moe_q4_glu = make_pipe_spec2(SPV_MOE_Q4_GLU, 4, moe_glu_push)?;
        let p_moe_q4_down = make_pipe_spec2(SPV_MOE_Q4_DOWN, 5, moe_down_push)?;
        let p_moe_q3_glu = make_pipe_spec2(SPV_MOE_Q3_GLU, 4, moe_glu_push)?;
        let p_moe_q3_down = make_pipe_spec2(SPV_MOE_Q3_DOWN, 5, moe_down_push)?;
        let p_moe_q2g32_glu = make_pipe_spec2(SPV_MOE_Q2G32_GLU, 4, moe_glu_push)?;
        let p_moe_q2g32_down = make_pipe_spec2(SPV_MOE_Q2G32_DOWN, 5, moe_down_push)?;

        if pipe_cache != 0 {
            let mut sz: usize = 0;
            if unsafe { get_pipe_cache_data(device, pipe_cache, &mut sz, ptr::null_mut()) } == VK_SUCCESS && sz > 0 && sz != init_cache.len() {
                let mut blob = vec![0u8; sz];
                if unsafe { get_pipe_cache_data(device, pipe_cache, &mut sz, blob.as_mut_ptr().cast()) } == VK_SUCCESS {
                    blob.truncate(sz);
                    let _ = std::fs::write(&cache_path, &blob);
                }
            }
            unsafe { destroy_pipe_cache(device, pipe_cache, ptr::null()) };
        }

        let mut ctx = Self {
            device_name: best_name,
            is_uma,
            has_dp4a,
            has_f16,
            has_pipe_exec_props,
            verify_kernel,
            q4_verify_b16,
            capture_lazy_pipe_stats: force_timestamps && has_pipe_exec_props,
            attn_cfg,
            f16_decode: f16_decode_ok,
            flat_gemv_supported,
            use_flat_gemv,
            max_storage_buffer_range,
            max_push_constants_size,
            max_compute_workgroup_count,
            min_storage_buffer_offset_alignment,
            non_coherent_atom_size,
            instance,
            device,
            queue,
            global_priority,
            cmd_pool,
            cmd_bufs: std::sync::Mutex::new(vec![cmd_buf]),
            active_cmd_buf: std::sync::atomic::AtomicPtr::new(cmd_buf),
            active_cmd_idx: std::sync::atomic::AtomicUsize::new(0),
            device_lost: std::sync::atomic::AtomicBool::new(false),
            has_unwaited_submits: std::sync::atomic::AtomicBool::new(false),
            split_submits: std::sync::atomic::AtomicU64::new(0),
            max_submit_macs_limit: std::env::var("AEGON_VK_MAX_SUBMIT_MACS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|&v| v > 0)
                .unwrap_or_else(|| select_default_max_submit_macs(is_uma, has_dp4a)),
            fence,
            desc_pool,
            cache_desc_pool,
            shared_dsls,
            shared_layouts,
            shared_push_range,
            desc_cache: std::sync::Mutex::new(DescCacheState::default()),
            mem_props,
            profiler,
            verify_q8_buf: VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() },
            verify_meta_buf: VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() },
            attn_scratch_buf: VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() },
            has_verify_quant: std::sync::atomic::AtomicBool::new(false),
            last_verify_quant: std::sync::Mutex::new(None),
            #[cfg(debug_assertions)]
            sync_tracker: std::sync::Mutex::new(SyncRangeTracker::default()),
            p_q4_gemv,
            p_q4_gemv_flat,
            p_q4_gemv_glu,
            p_q4_gemv_glu_flat,
            p_q4_gemm,
            p_q4_gemm_exact,
            p_q4_gemm_glu_exact,
            p_q4_gemm_f16,
            p_q4_gemm_dp4a,
            p_q4_gemm_dp4a_tiled,
            p_quant_act,
            p_fwht,
            p_fitq_fwht,
            p_fitq_gemm,
            p_fitq_dense_gemm,
            p_quant_act_had,
            p_q2k_gemv,
            p_q4k_gemv,
            p_q2g32_gemv,
            p_q2g32_gemv_glu,
            p_q2g32_gemm,
            p_q2g32_gemm_glu,
            p_q2g32_gemm_dp4a,
            p_q2g32_gemm_dp4a_glu,
            p_q2g32_trunk_gemm_dp4a,
            p_q2g32_gemm_dp4a_tiled,
            p_q2g64_gemv,
            p_q2g64_gemv_glu,
            p_q2g64_moe_gemv,
            p_q2g64_moe_gemm,
            p_q2g64_moe_gemm_glu,
            p_q2g64_gemm_dp4a,
            p_q2g64_gemm_dp4a_tiled,
            p_q3g32_gemv,
            p_q3g32_gemv_glu,
            p_q3g32_gemm_exact,
            p_q3g32_gemm_glu_exact,
            p_q3g32_moe_gemv,
            p_q3g32_moe_gemm,
            p_q3g32_moe_gemm_glu,
            p_q3g32_gemm_dp4a,
            p_q3g32_gemm_dp4a_tiled,
            p_f32_gemv,
            p_rmsnorm,
            p_rmsnorm_fuse,
            p_act_mul,
            p_attn,
            p_attn_q8_old,
            p_attn_q8_new,
            p_attn_q8_combine,
            p_deltanet,
            p_conv_silu,
            p_qknorm_rope,
            p_qknorm_rope_q8,
            p_hc_ops,
            p_hc_ops_batch,
            p_rmsnorm_batch,
            p_qwen4_conv_silu,
            p_moe_gather_q8,
            p_q4_verify_gemm,
            p_q4_verify_flat8,
            p_q4_verify_gemm_glu,
            p_q3g32_verify_gemm,
            p_q3g32_verify_gemm_glu,
            dp4a_b8_pipes: std::sync::Mutex::new(Dp4aB8Pipelines::default()),
            p_q2g32_verify_gemm,
            p_q2g32_verify_gemm_glu,
            p_q2g64_verify_gemm,
            p_q2g64_verify_gemm_glu,
            p_conv_silu_verify,
            p_deltanet_verify,
            p_softcap,
            p_argmax_s1,
            p_argmax_s2,
            p_quant_act_verify,
            p_moe_topk,
            p_moe_group,
            p_moe_reduce,
            p_shortconv,
            p_head_gate,
            p_dory2_gdp,
            p_dory2_norm_cond,
            p_dory2_elem,
            p_dory2_bf16_gemm,
            p_dory2_q4_adapter_up,
            p_moe_q4_glu,
            p_moe_q4_down,
            p_moe_q3_glu,
            p_moe_q3_down,
            p_moe_q2g32_glu,
            p_moe_q2g32_down,
            destroy_instance,
            destroy_device,
            create_buffer,
            destroy_buffer,
            get_buf_mem_reqs,
            alloc_memory,
            free_memory,
            bind_buf_mem,
            map_memory,
            unmap_memory,
            flush_mapped_mem,
            invalidate_mapped_mem,
            create_shader,
            destroy_shader,
            create_dsl,
            destroy_dsl,
            create_pipe_layout,
            destroy_pipe_layout,
            create_compute_pipes,
            destroy_pipeline,
            get_pipe_exec_props,
            get_pipe_exec_stats,
            destroy_desc_pool,
            alloc_desc_sets,
            free_desc_sets,
            reset_desc_pool,
            update_desc_sets,
            destroy_cmd_pool,
            alloc_cmd_bufs,
            reset_cmd_buf,
            begin_cmd_buf,
            end_cmd_buf,
            cmd_bind_pipeline,
            cmd_bind_desc_sets,
            cmd_push_constants,
            cmd_dispatch,
            cmd_pipeline_barrier,
            cmd_copy_buffer,
            cmd_fill_buffer,
            destroy_fence,
            wait_for_fences,
            reset_fences,
            queue_submit,
            queue_wait_idle,
        };
        ctx.verify_q8_buf = ctx.alloc_buffer(512 * 1024, false)?;
        ctx.verify_meta_buf = ctx.alloc_buffer(128 * 1024, false)?;
        let attn_scratch_bytes = (16usize * 8 * 16 * (512 + 4) * 4)
            .min(ctx.max_storage_buffer_range as usize);
        ctx.attn_scratch_buf = ctx.alloc_buffer(attn_scratch_bytes, false)?;
        Ok(ctx)
    }
}
