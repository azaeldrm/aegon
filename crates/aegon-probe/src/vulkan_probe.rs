use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fmt::Write as _;
use std::ptr;
use std::time::Instant;

const RTLD_NOW: c_int = 2;

const SPV_BW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/probe_bw.spv"));
const SPV_FP16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/probe_fp16.spv"));
const SPV_FP32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/probe_fp32.spv"));

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type VkResult = i32;
type VkBool32 = u32;
type VkFlags = u32;
type VkDeviceSize = u64;
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandPool = u64;
type VkCommandBuffer = *mut c_void;
type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkDescriptorSetLayout = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkPipelineLayout = u64;
type VkShaderModule = u64;
type VkPipeline = u64;
type VkPipelineCache = u64;
type VkFence = u64;

const VK_SUCCESS: VkResult = 0;

// Structure types
const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1000094000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1000082000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: u32 = 1000177000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: u32 = 1000083000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: u32 = 1000280000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: u32 = 1000506000;

const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x2;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x20;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x1;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x2;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x4;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x20;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 2;

const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtensionProperties {
    extension_name: [c_char; 256],
    spec_version: u32,
}

// Define exact Vulkan 1.0 VkPhysicalDeviceProperties header + raw limits buffer.
#[repr(C)]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    limits_raw: [u64; 63],
    sparse_raw: [u8; 20],
}

#[repr(C)]
struct VkPhysicalDeviceProperties2 {
    s_type: u32,
    p_next: *mut c_void,
    properties: VkPhysicalDeviceProperties,
}

const _: () = {
    assert!(
        std::mem::offset_of!(VkPhysicalDeviceProperties, device_name) == 20,
        "VkPhysicalDeviceProperties.device_name must be at offset 20"
    );
    assert!(
        std::mem::offset_of!(VkPhysicalDeviceProperties, pipeline_cache_uuid) == 276,
        "VkPhysicalDeviceProperties.pipeline_cache_uuid must be at offset 276"
    );
    assert!(
        std::mem::offset_of!(VkPhysicalDeviceProperties, limits_raw) == 296,
        "VkPhysicalDeviceProperties.limits_raw must be at the C ABI offset 296"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDeviceProperties>() == 824,
        "the driver writes 824 bytes into VkPhysicalDeviceProperties"
    );
    #[cfg(target_pointer_width = "64")]
    assert!(
        std::mem::offset_of!(VkPhysicalDeviceProperties2, properties) == 16,
        "VkPhysicalDeviceProperties2.properties must be at offset 16 on LP64"
    );
};

#[repr(C)]
struct VkPhysicalDeviceSubgroupProperties {
    s_type: u32,
    p_next: *mut c_void,
    subgroup_size: u32,
    supported_stages: VkFlags,
    supported_operations: VkFlags,
    quad_operations_in_all_stages: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceFeatures {
    features: [VkBool32; 55],
}

#[repr(C)]
struct VkPhysicalDeviceFeatures2 {
    s_type: u32,
    p_next: *mut c_void,
    features: VkPhysicalDeviceFeatures,
}

#[repr(C)]
struct VkPhysicalDeviceFloat16Int8Features {
    s_type: u32,
    p_next: *mut c_void,
    shader_float16: VkBool32,
    shader_int8: VkBool32,
}

#[repr(C)]
struct VkPhysicalDevice8BitStorageFeatures {
    s_type: u32,
    p_next: *mut c_void,
    storage_buffer_8bit_access: VkBool32,
    uniform_and_storage_buffer_8bit_access: VkBool32,
    storage_push_constant_8: VkBool32,
}

#[repr(C)]
struct VkPhysicalDevice16BitStorageFeatures {
    s_type: u32,
    p_next: *mut c_void,
    storage_buffer_16bit_access: VkBool32,
    uniform_and_storage_buffer_16bit_access: VkBool32,
    storage_push_constant_16: VkBool32,
    storage_input_output_16: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    s_type: u32,
    p_next: *mut c_void,
    shader_integer_dot_product: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    s_type: u32,
    p_next: *mut c_void,
    cooperative_matrix: VkBool32,
    cooperative_matrix_robust_buffer_access: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkQueueFamilyProperties {
    queue_flags: VkFlags,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryType {
    property_flags: VkFlags,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryHeap {
    size: VkDeviceSize,
    flags: VkFlags,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const VkPhysicalDeviceFeatures,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    size: VkDeviceSize,
    usage: VkFlags,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: VkDeviceSize,
    memory_type_index: u32,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: VkFlags,
    p_immutable_samplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: VkFlags,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    set_layout_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkFlags,
    module: VkShaderModule,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const c_void,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const VkFlags,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

type PfnGetInstanceProcAddr = unsafe extern "C" fn(VkInstance, *const c_char) -> *mut c_void;

unsafe fn vk_fn<T>(get_addr: PfnGetInstanceProcAddr, inst: VkInstance, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = unsafe { get_addr(inst, c.as_ptr()) };
    if p.is_null() {
        Err(format!("vkGetInstanceProcAddr({name}) returned NULL"))
    } else {
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
}

pub fn run_vulkan_probe() -> String {
    let mut out = String::new();
    let _ = writeln!(out, "\n=== AEGON VULKAN COMPUTE PROBE ===");

    let lib_name = CString::new("libvulkan.so").unwrap();
    let lib = unsafe { dlopen(lib_name.as_ptr(), RTLD_NOW) };
    if lib.is_null() {
        let _ = writeln!(out, "  FAIL: dlopen(libvulkan.so) returned NULL");
        return out;
    }
    let sym = CString::new("vkGetInstanceProcAddr").unwrap();
    let p = unsafe { dlsym(lib, sym.as_ptr()) };
    if p.is_null() {
        let _ = writeln!(out, "  FAIL: dlsym(vkGetInstanceProcAddr) returned NULL");
        return out;
    }
    let get_addr: PfnGetInstanceProcAddr = unsafe { std::mem::transmute(p) };

    if let Err(e) = run_vulkan_inner(get_addr, &mut out) {
        let _ = writeln!(out, "  VULKAN ERROR: {e}");
    }
    out
}

type PfnMapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *mut *mut c_void) -> VkResult;
type PfnUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
type PfnDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
type PfnFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
type PfnDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
type PfnDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);

/// RAII mapped Vulkan `HOST_VISIBLE | HOST_COHERENT` buffer (preferring `DEVICE_LOCAL` on UMA
/// GPUs like Adreno) for testing direct I/O into GPU-mapped memory.
pub struct VkMappedHostBuf {
    inst: VkInstance,
    dev: VkDevice,
    buf: VkBuffer,
    mem: VkDeviceMemory,
    ptr: *mut u8,
    len: usize,
    device_name: String,
    mem_flags: VkFlags,
    unmap_mem: PfnUnmapMemory,
    destroy_buf: PfnDestroyBuffer,
    free_mem: PfnFreeMemory,
    destroy_dev: PfnDestroyDevice,
    destroy_inst: PfnDestroyInstance,
}

impl VkMappedHostBuf {
    pub fn alloc(size: usize) -> Result<Self, String> {
        type FnCreateInstance = unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
        type FnEnumPhysDevs = unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
        type FnGetPhysProps2 = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
        type FnGetQueueProps = unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
        type FnGetMemProps = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
        type FnCreateDevice = unsafe extern "C" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult;
        type FnCreateBuffer = unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult;
        type FnGetBufMemReqs = unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
        type FnAllocMem = unsafe extern "C" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult;
        type FnBindBufMem = unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;

        let mut lib = ptr::null_mut();
        for cand in ["libvulkan.so.1", "libvulkan.so"] {
            let c = CString::new(cand).unwrap();
            let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
            if !h.is_null() {
                lib = h;
                break;
            }
        }
        if lib.is_null() {
            return Err("dlopen(libvulkan.so.1 / libvulkan.so) failed".into());
        }
        let sym = CString::new("vkGetInstanceProcAddr").unwrap();
        let p = unsafe { dlsym(lib, sym.as_ptr()) };
        if p.is_null() {
            return Err("dlsym(vkGetInstanceProcAddr) failed".into());
        }
        let get_addr: PfnGetInstanceProcAddr = unsafe { std::mem::transmute(p) };

        let create_instance: FnCreateInstance = unsafe { vk_fn(get_addr, ptr::null_mut(), "vkCreateInstance")? };
        let app_name = CString::new("aegon-io-probe").unwrap();
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr(),
            application_version: 1,
            p_engine_name: app_name.as_ptr(),
            engine_version: 1,
            api_version: vk_make_api_version(0, 1, 1, 0),
        };
        let inst_ci = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut inst: VkInstance = ptr::null_mut();
        let rc = unsafe { create_instance(&inst_ci, ptr::null(), &mut inst) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateInstance failed: {rc}"));
        }

        let destroy_inst: PfnDestroyInstance = unsafe { vk_fn(get_addr, inst, "vkDestroyInstance")? };
        let enum_phys: FnEnumPhysDevs = unsafe { vk_fn(get_addr, inst, "vkEnumeratePhysicalDevices")? };
        let get_props2: FnGetPhysProps2 = unsafe { vk_fn(get_addr, inst, "vkGetPhysicalDeviceProperties2")? };
        let get_qprops: FnGetQueueProps = unsafe { vk_fn(get_addr, inst, "vkGetPhysicalDeviceQueueFamilyProperties")? };
        let get_mprops: FnGetMemProps = unsafe { vk_fn(get_addr, inst, "vkGetPhysicalDeviceMemoryProperties")? };
        let create_dev: FnCreateDevice = unsafe { vk_fn(get_addr, inst, "vkCreateDevice")? };
        let destroy_dev: PfnDestroyDevice = unsafe { vk_fn(get_addr, inst, "vkDestroyDevice")? };
        let create_buf: FnCreateBuffer = unsafe { vk_fn(get_addr, inst, "vkCreateBuffer")? };
        let destroy_buf: PfnDestroyBuffer = unsafe { vk_fn(get_addr, inst, "vkDestroyBuffer")? };
        let get_buf_reqs: FnGetBufMemReqs = unsafe { vk_fn(get_addr, inst, "vkGetBufferMemoryRequirements")? };
        let alloc_mem: FnAllocMem = unsafe { vk_fn(get_addr, inst, "vkAllocateMemory")? };
        let free_mem: PfnFreeMemory = unsafe { vk_fn(get_addr, inst, "vkFreeMemory")? };
        let bind_buf: FnBindBufMem = unsafe { vk_fn(get_addr, inst, "vkBindBufferMemory")? };
        let map_mem: PfnMapMemory = unsafe { vk_fn(get_addr, inst, "vkMapMemory")? };
        let unmap_mem: PfnUnmapMemory = unsafe { vk_fn(get_addr, inst, "vkUnmapMemory")? };

        let mut count = 0u32;
        unsafe { enum_phys(inst, &mut count, ptr::null_mut()) };
        if count == 0 {
            unsafe { destroy_inst(inst, ptr::null()) };
            return Err("no Vulkan physical devices".into());
        }
        let mut devs = vec![ptr::null_mut(); count as usize];
        unsafe { enum_phys(inst, &mut count, devs.as_mut_ptr()) };
        let dev_idx = std::env::var("AEGON_VK_DEVICE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&i| i < devs.len())
            .unwrap_or(0);
        let phys = devs[dev_idx];

        let mut props2 = VkPhysicalDeviceProperties2 {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            p_next: ptr::null_mut(),
            properties: unsafe { std::mem::zeroed() },
        };
        unsafe { get_props2(phys, &mut props2) };
        let device_name = unsafe { CStr::from_ptr(props2.properties.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let mut qcnt = 0u32;
        unsafe { get_qprops(phys, &mut qcnt, ptr::null_mut()) };
        let mut qprops = vec![unsafe { std::mem::zeroed::<VkQueueFamilyProperties>() }; qcnt as usize];
        unsafe { get_qprops(phys, &mut qcnt, qprops.as_mut_ptr()) };
        let qfam = qprops
            .iter()
            .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            .unwrap_or(0) as u32;

        let prio = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: qfam,
            queue_count: 1,
            p_queue_priorities: &prio,
        };
        let dci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &qci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: ptr::null(),
        };
        let mut dev: VkDevice = ptr::null_mut();
        let rc = unsafe { create_dev(phys, &dci, ptr::null(), &mut dev) };
        if rc != VK_SUCCESS {
            unsafe { destroy_inst(inst, ptr::null()) };
            return Err(format!("vkCreateDevice failed: {rc}"));
        }

        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: size as VkDeviceSize,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buf: VkBuffer = 0;
        let rc = unsafe { create_buf(dev, &bci, ptr::null(), &mut buf) };
        if rc != VK_SUCCESS {
            unsafe {
                destroy_dev(dev, ptr::null());
                destroy_inst(inst, ptr::null());
            }
            return Err(format!("vkCreateBuffer failed: {rc}"));
        }

        let mut reqs: VkMemoryRequirements = unsafe { std::mem::zeroed() };
        unsafe { get_buf_reqs(dev, buf, &mut reqs) };

        let mut mprops: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        unsafe { get_mprops(phys, &mut mprops) };

        let uma_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

        let find_mem = |req_flags: VkFlags| -> Option<(u32, VkFlags)> {
            for i in 0..mprops.memory_type_count {
                if (reqs.memory_type_bits & (1u32 << i)) != 0 {
                    let f = mprops.memory_types[i as usize].property_flags;
                    if (f & req_flags) == req_flags {
                        return Some((i, f));
                    }
                }
            }
            None
        };
        let Some((mem_idx, mem_flags)) = find_mem(uma_flags).or_else(|| find_mem(host_flags)) else {
            unsafe {
                destroy_buf(dev, buf, ptr::null());
                destroy_dev(dev, ptr::null());
                destroy_inst(inst, ptr::null());
            }
            return Err("no HOST_VISIBLE|HOST_COHERENT memory type".into());
        };

        let mai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: reqs.size,
            memory_type_index: mem_idx,
        };
        let mut mem: VkDeviceMemory = 0;
        let rc = unsafe { alloc_mem(dev, &mai, ptr::null(), &mut mem) };
        if rc != VK_SUCCESS {
            unsafe {
                destroy_buf(dev, buf, ptr::null());
                destroy_dev(dev, ptr::null());
                destroy_inst(inst, ptr::null());
            }
            return Err(format!("vkAllocateMemory failed: {rc}"));
        }
        let rc = unsafe { bind_buf(dev, buf, mem, 0) };
        if rc != VK_SUCCESS {
            unsafe {
                free_mem(dev, mem, ptr::null());
                destroy_buf(dev, buf, ptr::null());
                destroy_dev(dev, ptr::null());
                destroy_inst(inst, ptr::null());
            }
            return Err(format!("vkBindBufferMemory failed: {rc}"));
        }
        let mut mapped: *mut c_void = ptr::null_mut();
        let rc = unsafe { map_mem(dev, mem, 0, size as VkDeviceSize, 0, &mut mapped) };
        if rc != VK_SUCCESS || mapped.is_null() {
            unsafe {
                free_mem(dev, mem, ptr::null());
                destroy_buf(dev, buf, ptr::null());
                destroy_dev(dev, ptr::null());
                destroy_inst(inst, ptr::null());
            }
            return Err(format!("vkMapMemory failed: {rc}"));
        }

        Ok(Self {
            inst,
            dev,
            buf,
            mem,
            ptr: mapped.cast(),
            len: size,
            device_name,
            mem_flags,
            unmap_mem,
            destroy_buf,
            free_mem,
            destroy_dev,
            destroy_inst,
        })
    }

    #[inline]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[inline]
    pub fn mem_flags(&self) -> u32 {
        self.mem_flags
    }

    #[inline]
    pub fn is_device_local(&self) -> bool {
        (self.mem_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for VkMappedHostBuf {
    fn drop(&mut self) {
        unsafe {
            (self.unmap_mem)(self.dev, self.mem);
            (self.destroy_buf)(self.dev, self.buf, ptr::null());
            (self.free_mem)(self.dev, self.mem, ptr::null());
            (self.destroy_dev)(self.dev, ptr::null());
            (self.destroy_inst)(self.inst, ptr::null());
        }
    }
}

fn run_vulkan_inner(get_addr: PfnGetInstanceProcAddr, out: &mut String) -> Result<(), String> {
    type FnCreateInstance = unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
    type FnDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
    type FnEnumPhysDevs = unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
    type FnGetPhysProps2 = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
    type FnGetPhysFeats2 = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
    type FnEnumDevExts = unsafe extern "C" fn(VkPhysicalDevice, *const c_char, *mut u32, *mut VkExtensionProperties) -> VkResult;
    type FnGetQueueProps = unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
    type FnGetMemProps = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
    type FnCreateDevice = unsafe extern "C" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult;
    type FnDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
    type FnGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
    type FnCreateBuffer = unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult;
    type FnDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
    type FnGetBufMemReqs = unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
    type FnAllocMem = unsafe extern "C" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult;
    type FnFreeMem = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
    type FnBindBufMem = unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
    type FnCreateDescLayout = unsafe extern "C" fn(VkDevice, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut VkDescriptorSetLayout) -> VkResult;
    type FnDestroyDescLayout = unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
    type FnCreatePipeLayout = unsafe extern "C" fn(VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult;
    type FnDestroyPipeLayout = unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
    type FnCreateShaderMod = unsafe extern "C" fn(VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult;
    type FnDestroyShaderMod = unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);
    type FnCreateCompPipes = unsafe extern "C" fn(VkDevice, VkPipelineCache, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult;
    type FnDestroyPipe = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);
    type FnCreateDescPool = unsafe extern "C" fn(VkDevice, *const VkDescriptorPoolCreateInfo, *const c_void, *mut VkDescriptorPool) -> VkResult;
    type FnDestroyDescPool = unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void);
    type FnAllocDescSets = unsafe extern "C" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult;
    type FnUpdateDescSets = unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
    type FnCreateCmdPool = unsafe extern "C" fn(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult;
    type FnDestroyCmdPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
    type FnAllocCmdBufs = unsafe extern "C" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult;
    type FnBeginCmdBuf = unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
    type FnEndCmdBuf = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;
    type FnCmdBindPipe = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline);
    type FnCmdBindDesc = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, *const u32);
    type FnCmdPushConst = unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
    type FnCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
    type FnQueueSubmit = unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
    type FnQueueWaitIdle = unsafe extern "C" fn(VkQueue) -> VkResult;

    let create_instance: FnCreateInstance = unsafe { vk_fn(get_addr, ptr::null_mut(), "vkCreateInstance")? };
    let app_name = CString::new("aegon-probe").unwrap();
    let app_info = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: ptr::null(),
        p_application_name: app_name.as_ptr(),
        application_version: 1,
        p_engine_name: app_name.as_ptr(),
        engine_version: 1,
        api_version: vk_make_api_version(0, 1, 3, 0),
    };
    let inst_ci = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        p_application_info: &app_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: ptr::null(),
    };
    let mut inst: VkInstance = ptr::null_mut();
    let rc = unsafe { create_instance(&inst_ci, ptr::null(), &mut inst) };
    if rc != VK_SUCCESS {
        return Err(format!("vkCreateInstance failed: {rc}"));
    }

    let destroy_instance: FnDestroyInstance = unsafe { vk_fn(get_addr, inst, "vkDestroyInstance")? };
    let enum_phys: FnEnumPhysDevs = unsafe { vk_fn(get_addr, inst, "vkEnumeratePhysicalDevices")? };
    let get_props2: FnGetPhysProps2 = unsafe { vk_fn(get_addr, inst, "vkGetPhysicalDeviceProperties2")? };
    let get_feats2: FnGetPhysFeats2 = unsafe { vk_fn(get_addr, inst, "vkGetPhysicalDeviceFeatures2")? };
    let enum_exts: FnEnumDevExts = unsafe { vk_fn(get_addr, inst, "vkEnumerateDeviceExtensionProperties")? };
    let get_qprops: FnGetQueueProps = unsafe { vk_fn(get_addr, inst, "vkGetPhysicalDeviceQueueFamilyProperties")? };
    let get_mprops: FnGetMemProps = unsafe { vk_fn(get_addr, inst, "vkGetPhysicalDeviceMemoryProperties")? };
    let create_dev: FnCreateDevice = unsafe { vk_fn(get_addr, inst, "vkCreateDevice")? };
    let destroy_dev: FnDestroyDevice = unsafe { vk_fn(get_addr, inst, "vkDestroyDevice")? };
    let get_queue: FnGetDeviceQueue = unsafe { vk_fn(get_addr, inst, "vkGetDeviceQueue")? };
    let create_buf: FnCreateBuffer = unsafe { vk_fn(get_addr, inst, "vkCreateBuffer")? };
    let destroy_buf: FnDestroyBuffer = unsafe { vk_fn(get_addr, inst, "vkDestroyBuffer")? };
    let get_buf_reqs: FnGetBufMemReqs = unsafe { vk_fn(get_addr, inst, "vkGetBufferMemoryRequirements")? };
    let alloc_mem: FnAllocMem = unsafe { vk_fn(get_addr, inst, "vkAllocateMemory")? };
    let free_mem: FnFreeMem = unsafe { vk_fn(get_addr, inst, "vkFreeMemory")? };
    let bind_buf: FnBindBufMem = unsafe { vk_fn(get_addr, inst, "vkBindBufferMemory")? };
    let create_dsl: FnCreateDescLayout = unsafe { vk_fn(get_addr, inst, "vkCreateDescriptorSetLayout")? };
    let destroy_dsl: FnDestroyDescLayout = unsafe { vk_fn(get_addr, inst, "vkDestroyDescriptorSetLayout")? };
    let create_pl: FnCreatePipeLayout = unsafe { vk_fn(get_addr, inst, "vkCreatePipelineLayout")? };
    let destroy_pl: FnDestroyPipeLayout = unsafe { vk_fn(get_addr, inst, "vkDestroyPipelineLayout")? };
    let create_sm: FnCreateShaderMod = unsafe { vk_fn(get_addr, inst, "vkCreateShaderModule")? };
    let destroy_sm: FnDestroyShaderMod = unsafe { vk_fn(get_addr, inst, "vkDestroyShaderModule")? };
    let create_cp: FnCreateCompPipes = unsafe { vk_fn(get_addr, inst, "vkCreateComputePipelines")? };
    let destroy_pipe: FnDestroyPipe = unsafe { vk_fn(get_addr, inst, "vkDestroyPipeline")? };
    let create_dp: FnCreateDescPool = unsafe { vk_fn(get_addr, inst, "vkCreateDescriptorPool")? };
    let destroy_dp: FnDestroyDescPool = unsafe { vk_fn(get_addr, inst, "vkDestroyDescriptorPool")? };
    let alloc_ds: FnAllocDescSets = unsafe { vk_fn(get_addr, inst, "vkAllocateDescriptorSets")? };
    let update_ds: FnUpdateDescSets = unsafe { vk_fn(get_addr, inst, "vkUpdateDescriptorSets")? };
    let create_cmdp: FnCreateCmdPool = unsafe { vk_fn(get_addr, inst, "vkCreateCommandPool")? };
    let destroy_cmdp: FnDestroyCmdPool = unsafe { vk_fn(get_addr, inst, "vkDestroyCommandPool")? };
    let alloc_cb: FnAllocCmdBufs = unsafe { vk_fn(get_addr, inst, "vkAllocateCommandBuffers")? };
    let begin_cb: FnBeginCmdBuf = unsafe { vk_fn(get_addr, inst, "vkBeginCommandBuffer")? };
    let end_cb: FnEndCmdBuf = unsafe { vk_fn(get_addr, inst, "vkEndCommandBuffer")? };
    let cmd_bind_pipe: FnCmdBindPipe = unsafe { vk_fn(get_addr, inst, "vkCmdBindPipeline")? };
    let cmd_bind_ds: FnCmdBindDesc = unsafe { vk_fn(get_addr, inst, "vkCmdBindDescriptorSets")? };
    let cmd_push: FnCmdPushConst = unsafe { vk_fn(get_addr, inst, "vkCmdPushConstants")? };
    let cmd_dispatch: FnCmdDispatch = unsafe { vk_fn(get_addr, inst, "vkCmdDispatch")? };
    let q_submit: FnQueueSubmit = unsafe { vk_fn(get_addr, inst, "vkQueueSubmit")? };
    let q_wait: FnQueueWaitIdle = unsafe { vk_fn(get_addr, inst, "vkQueueWaitIdle")? };

    let mut count = 0u32;
    unsafe { enum_phys(inst, &mut count, ptr::null_mut()) };
    if count == 0 {
        unsafe { destroy_instance(inst, ptr::null()) };
        return Err("No Vulkan physical devices".to_string());
    }
    let mut devs = vec![ptr::null_mut(); count as usize];
    unsafe { enum_phys(inst, &mut count, devs.as_mut_ptr()) };
    let phys = devs[0];

    // Query properties + subgroup properties
    let mut sub_props = VkPhysicalDeviceSubgroupProperties {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        p_next: ptr::null_mut(),
        subgroup_size: 0,
        supported_stages: 0,
        supported_operations: 0,
        quad_operations_in_all_stages: 0,
    };
    let mut props2 = VkPhysicalDeviceProperties2 {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        p_next: (&mut sub_props as *mut VkPhysicalDeviceSubgroupProperties).cast(),
        properties: unsafe { std::mem::zeroed() },
    };
    unsafe { get_props2(phys, &mut props2) };

    let dev_name = unsafe { CStr::from_ptr(props2.properties.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let api = props2.properties.api_version;
    let _ = writeln!(
        out,
        "  GPU: {dev_name} (vendor=0x{:04x}, device=0x{:04x}, Vulkan {}.{}.{})",
        props2.properties.vendor_id,
        props2.properties.device_id,
        (api >> 22) & 0x7f,
        (api >> 12) & 0x3ff,
        api & 0xfff
    );
    let read_u32 = |off: usize| -> u32 {
        // 4 bytes of alignment padding between pipeline_cache_uuid (off 292) and VkPhysicalDeviceLimits (8B aligned at 296)
        (props2.properties.limits_raw[off / 8].to_ne_bytes()[off % 8..off % 8 + 4])
            .try_into()
            .map(u32::from_ne_bytes)
            .unwrap()
    };
    let max_ssbo = read_u32(28);
    let max_push = read_u32(32);
    let max_shmem = read_u32(216);
    let max_wg_x = read_u32(220);
    let max_wg_y = read_u32(224);
    let max_wg_z = read_u32(228);
    let max_invoc = read_u32(232);
    let _ = writeln!(
        out,
        "  Subgroup size: {} (ops mask=0x{:x})",
        sub_props.subgroup_size, sub_props.supported_operations
    );
    let _ = writeln!(
        out,
        "  Limits: maxStorageBufferRange={} ({:.1} MiB), maxPushConstants={}, maxShmem={} B, maxWG=[{}, {}, {}], maxInvoc={}",
        max_ssbo,
        max_ssbo as f64 / (1024.0 * 1024.0),
        max_push,
        max_shmem,
        max_wg_x,
        max_wg_y,
        max_wg_z,
        max_invoc
    );

    // Query extensions
    let mut ext_cnt = 0u32;
    unsafe { enum_exts(phys, ptr::null(), &mut ext_cnt, ptr::null_mut()) };
    let mut exts = vec![unsafe { std::mem::zeroed::<VkExtensionProperties>() }; ext_cnt as usize];
    unsafe { enum_exts(phys, ptr::null(), &mut ext_cnt, exts.as_mut_ptr()) };
    let has_ext = |target: &str| -> bool {
        exts.iter().any(|e| {
            let s = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }.to_string_lossy();
            s == target
        })
    };
    let has_f16i8 = has_ext("VK_KHR_shader_float16_int8");
    let has_8bit = has_ext("VK_KHR_8bit_storage");
    let has_16bit = has_ext("VK_KHR_16bit_storage");
    let has_idp = has_ext("VK_KHR_shader_integer_dot_product");
    let has_coop = has_ext("VK_KHR_cooperative_matrix");
    let _ = writeln!(
        out,
        "  Extensions: float16_int8={has_f16i8} 8bit_storage={has_8bit} 16bit_storage={has_16bit} int_dot_prod={has_idp} coop_matrix={has_coop}"
    );
    let has_ext_mem_fd = has_ext("VK_KHR_external_memory_fd");
    let has_ext_mem_dmabuf = has_ext("VK_EXT_external_memory_dma_buf");
    let has_ext_mem_ahb = has_ext("VK_ANDROID_external_memory_android_hardware_buffer");
    let has_ext_mem_host = has_ext("VK_EXT_external_memory_host");
    let _ = writeln!(
        out,
        "  ExternalMem: VK_KHR_external_memory_fd={has_ext_mem_fd} VK_EXT_external_memory_dma_buf={has_ext_mem_dmabuf} VK_ANDROID_external_memory_android_hardware_buffer={has_ext_mem_ahb} VK_EXT_external_memory_host={has_ext_mem_host}"
    );

    // Query features chain
    let mut f_coop = VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        p_next: ptr::null_mut(),
        cooperative_matrix: 0,
        cooperative_matrix_robust_buffer_access: 0,
    };
    let mut f_idp = VkPhysicalDeviceShaderIntegerDotProductFeatures {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        p_next: if has_coop { ptr::addr_of_mut!(f_coop).cast() } else { ptr::null_mut() },
        shader_integer_dot_product: 0,
    };
    let mut f_8bit = VkPhysicalDevice8BitStorageFeatures {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
        p_next: ptr::addr_of_mut!(f_idp).cast(),
        storage_buffer_8bit_access: 0,
        uniform_and_storage_buffer_8bit_access: 0,
        storage_push_constant_8: 0,
    };
    let mut f_16bit = VkPhysicalDevice16BitStorageFeatures {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        p_next: ptr::addr_of_mut!(f_8bit).cast(),
        storage_buffer_16bit_access: 0,
        uniform_and_storage_buffer_16bit_access: 0,
        storage_push_constant_16: 0,
        storage_input_output_16: 0,
    };
    let mut f_f16i8 = VkPhysicalDeviceFloat16Int8Features {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        p_next: ptr::addr_of_mut!(f_16bit).cast(),
        shader_float16: 0,
        shader_int8: 0,
    };
    let mut feats2 = VkPhysicalDeviceFeatures2 {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        p_next: ptr::addr_of_mut!(f_f16i8).cast(),
        features: unsafe { std::mem::zeroed() },
    };
    unsafe { get_feats2(phys, &mut feats2) };
    let _ = writeln!(
        out,
        "  Features: fp16={} int8={} buf8={} buf16={} int_dot={} coop_mat={}",
        f_f16i8.shader_float16,
        f_f16i8.shader_int8,
        f_8bit.storage_buffer_8bit_access,
        f_16bit.storage_buffer_16bit_access,
        f_idp.shader_integer_dot_product,
        f_coop.cooperative_matrix
    );

    // Find compute queue family
    let mut qcnt = 0u32;
    unsafe { get_qprops(phys, &mut qcnt, ptr::null_mut()) };
    let mut qprops = vec![unsafe { std::mem::zeroed::<VkQueueFamilyProperties>() }; qcnt as usize];
    unsafe { get_qprops(phys, &mut qcnt, qprops.as_mut_ptr()) };
    let qfam = qprops
        .iter()
        .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
        .ok_or("No compute queue family")? as u32;

    // Create logical device enabling shaderFloat16 if supported
    let prio = 1.0f32;
    let qci = VkDeviceQueueCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        queue_family_index: qfam,
        queue_count: 1,
        p_queue_priorities: &prio,
    };
    let mut enable_f16 = VkPhysicalDeviceFloat16Int8Features {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        p_next: ptr::null_mut(),
        shader_float16: f_f16i8.shader_float16,
        shader_int8: f_f16i8.shader_int8,
    };
    let ext_f16_name = CString::new("VK_KHR_shader_float16_int8").unwrap();
    let enabled_exts = if has_f16i8 { vec![ext_f16_name.as_ptr()] } else { vec![] };
    let dev_ci = VkDeviceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        p_next: if f_f16i8.shader_float16 != 0 {
            (&mut enable_f16 as *mut VkPhysicalDeviceFloat16Int8Features).cast()
        } else {
            ptr::null()
        },
        flags: 0,
        queue_create_info_count: 1,
        p_queue_create_infos: &qci,
        enabled_layer_count: 0,
        pp_enabled_layer_names: ptr::null(),
        enabled_extension_count: enabled_exts.len() as u32,
        pp_enabled_extension_names: enabled_exts.as_ptr(),
        p_enabled_features: ptr::null(),
    };
    let mut dev: VkDevice = ptr::null_mut();
    let rc = unsafe { create_dev(phys, &dev_ci, ptr::null(), &mut dev) };
    if rc != VK_SUCCESS {
        unsafe { destroy_instance(inst, ptr::null()) };
        return Err(format!("vkCreateDevice failed: {rc}"));
    }

    let mut queue: VkQueue = ptr::null_mut();
    unsafe { get_queue(dev, qfam, 0, &mut queue) };

    let mut mprops: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
    unsafe { get_mprops(phys, &mut mprops) };
    let find_mem = |bits: u32, flags: VkFlags| -> Option<u32> {
        for i in 0..mprops.memory_type_count {
            if (bits & (1 << i)) != 0 && (mprops.memory_types[i as usize].property_flags & flags) == flags {
                return Some(i);
            }
        }
        None
    };

    // Allocate 64 MB input buffer + 4 KB output buffer
    let bw_bytes: u64 = 64 * 1024 * 1024;
    let out_bytes: u64 = 4096;
    let make_buf = |size: u64| -> Result<(VkBuffer, VkDeviceMemory), String> {
        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buf: VkBuffer = 0;
        let rc = unsafe { create_buf(dev, &bci, ptr::null(), &mut buf) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateBuffer failed: {rc}"));
        }
        let mut req: VkMemoryRequirements = unsafe { std::mem::zeroed() };
        unsafe { get_buf_reqs(dev, buf, &mut req) };
        let mtype = find_mem(req.memory_type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            .or_else(|| find_mem(req.memory_type_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            .ok_or("No suitable Vulkan memory type")?;
        let mai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: req.size,
            memory_type_index: mtype,
        };
        let mut mem: VkDeviceMemory = 0;
        let rc = unsafe { alloc_mem(dev, &mai, ptr::null(), &mut mem) };
        if rc != VK_SUCCESS {
            unsafe { destroy_buf(dev, buf, ptr::null()) };
            return Err(format!("vkAllocateMemory failed: {rc}"));
        }
        let rc = unsafe { bind_buf(dev, buf, mem, 0) };
        if rc != VK_SUCCESS {
            unsafe {
                free_mem(dev, mem, ptr::null());
                destroy_buf(dev, buf, ptr::null());
            }
            return Err(format!("vkBindBufferMemory failed: {rc}"));
        }
        Ok((buf, mem))
    };

    let (in_buf, in_mem) = make_buf(bw_bytes)?;
    let (out_buf, out_mem) = make_buf(out_bytes)?;

    // Command pool & buffer
    let cpci = VkCommandPoolCreateInfo {
        s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        p_next: ptr::null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queue_family_index: qfam,
    };
    let mut cmd_pool: VkCommandPool = 0;
    unsafe { create_cmdp(dev, &cpci, ptr::null(), &mut cmd_pool) };
    let cbai = VkCommandBufferAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        p_next: ptr::null(),
        command_pool: cmd_pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        command_buffer_count: 1,
    };
    let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
    unsafe { alloc_cb(dev, &cbai, &mut cmd_buf) };

    // Helper to compile SPIR-V and run timed compute benchmark
    let run_shader = |spv: &[u8], bufs: &[(VkBuffer, u64)], pc_bytes: &[u8], groups: u32, runs: u32| -> Result<f64, String> {
        let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..bufs.len() as u32)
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
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
        };
        let mut dsl: VkDescriptorSetLayout = 0;
        if unsafe { create_dsl(dev, &dslci, ptr::null(), &mut dsl) } != VK_SUCCESS {
            return Err("vkCreateDescriptorSetLayout failed".into());
        }
        let pcr = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: pc_bytes.len() as u32,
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
        let mut pl: VkPipelineLayout = 0;
        if unsafe { create_pl(dev, &plci, ptr::null(), &mut pl) } != VK_SUCCESS {
            return Err("vkCreatePipelineLayout failed".into());
        }
        // Align SPIR-V words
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
        if unsafe { create_sm(dev, &smci, ptr::null(), &mut sm) } != VK_SUCCESS {
            return Err("vkCreateShaderModule failed".into());
        }
        let main_name = CString::new("main").unwrap();
        let cp_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: sm,
                p_name: main_name.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pl,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipe: VkPipeline = 0;
        let rc = unsafe { create_cp(dev, 0, 1, &cp_ci, ptr::null(), &mut pipe) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateComputePipelines failed: {rc}"));
        }

        let ps = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: bufs.len() as u32,
        };
        let dpci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &ps,
        };
        let mut dp: VkDescriptorPool = 0;
        unsafe { create_dp(dev, &dpci, ptr::null(), &mut dp) };
        let dsai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: dp,
            descriptor_set_count: 1,
            p_set_layouts: &dsl,
        };
        let mut ds: VkDescriptorSet = 0;
        unsafe { alloc_ds(dev, &dsai, &mut ds) };

        let b_infos: Vec<VkDescriptorBufferInfo> = bufs
            .iter()
            .map(|&(b, sz)| VkDescriptorBufferInfo {
                buffer: b,
                offset: 0,
                range: sz,
            })
            .collect();
        let writes: Vec<VkWriteDescriptorSet> = b_infos
            .iter()
            .enumerate()
            .map(|(i, bi)| VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: ds,
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: bi,
                p_texel_buffer_view: ptr::null(),
            })
            .collect();
        unsafe { update_ds(dev, writes.len() as u32, writes.as_ptr(), 0, ptr::null()) };

        let exec_once = || {
            let bi = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: ptr::null(),
            };
            unsafe {
                begin_cb(cmd_buf, &bi);
                cmd_bind_pipe(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                cmd_bind_ds(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, ptr::null());
                cmd_push(cmd_buf, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes.len() as u32, pc_bytes.as_ptr().cast());
                cmd_dispatch(cmd_buf, groups, 1, 1);
                end_cb(cmd_buf);
                let si = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &cmd_buf,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                q_submit(queue, 1, &si, 0);
                q_wait(queue);
            }
        };

        // Warmup
        exec_once();
        let t0 = Instant::now();
        for _ in 0..runs {
            exec_once();
        }
        let avg_s = t0.elapsed().as_secs_f64() / runs as f64;

        unsafe {
            destroy_dp(dev, dp, ptr::null());
            destroy_pipe(dev, pipe, ptr::null());
            destroy_sm(dev, sm, ptr::null());
            destroy_pl(dev, pl, ptr::null());
            destroy_dsl(dev, dsl, ptr::null());
        }
        Ok(avg_s)
    };

    // 1. GPU Streaming Read Bandwidth (64 MB x 8 iters)
    let num_vec4 = (bw_bytes / 16) as u32;
    let bw_iters = 8u32;
    let mut pc_bw = [0u8; 8];
    pc_bw[0..4].copy_from_slice(&num_vec4.to_le_bytes());
    pc_bw[4..8].copy_from_slice(&bw_iters.to_le_bytes());
    match run_shader(SPV_BW, &[(in_buf, bw_bytes), (out_buf, out_bytes)], &pc_bw, 512, 3) {
        Ok(dt) => {
            let gbps = (bw_bytes as f64 * bw_iters as f64) / dt / 1e9;
            let _ = writeln!(
                out,
                "  GPU Read BW (64MB x {bw_iters}): {gbps:.2} GB/s ({:.2} ms)",
                dt * 1e3
            );
        }
        Err(e) => {
            let _ = writeln!(out, "  GPU Read BW FAILED: {e}");
        }
    }

    // 2. GPU FP32 Peak FMA Compute
    let fma_groups = 1024u32; // 262,144 threads
    let fma_iters = 512u32;   // 512 FLOPs/iter -> 68.7 GFLOPs per dispatch
    let pc_fma = fma_iters.to_le_bytes();
    match run_shader(SPV_FP32, &[(out_buf, out_bytes)], &pc_fma, fma_groups, 3) {
        Ok(dt) => {
            let flops = (fma_groups as f64) * 256.0 * (fma_iters as f64) * 512.0;
            let tflops = flops / dt / 1e12;
            let _ = writeln!(
                out,
                "  GPU FP32 FMA Peak: {tflops:.2} TFLOP/s ({:.2} ms)",
                dt * 1e3
            );
        }
        Err(e) => {
            let _ = writeln!(out, "  GPU FP32 FMA FAILED: {e}");
        }
    }

    // 3. GPU FP16 Peak FMA Compute
    if f_f16i8.shader_float16 != 0 {
        let fp16_iters = 1024u32; // 137.4 GFLOPs per dispatch
        let pc_fp16 = fp16_iters.to_le_bytes();
        match run_shader(SPV_FP16, &[(out_buf, out_bytes)], &pc_fp16, fma_groups, 3) {
            Ok(dt) => {
                let flops = (fma_groups as f64) * 256.0 * (fp16_iters as f64) * 512.0;
                let tflops = flops / dt / 1e12;
                let _ = writeln!(
                    out,
                    "  GPU FP16 FMA Peak: {tflops:.2} TFLOP/s ({:.2} ms)",
                    dt * 1e3
                );
            }
            Err(e) => {
                let _ = writeln!(out, "  GPU FP16 FMA FAILED: {e}");
            }
        }
    } else {
        let _ = writeln!(out, "  GPU FP16 FMA: skipped (shaderFloat16 not supported)");
    }

    unsafe {
        destroy_cmdp(dev, cmd_pool, ptr::null());
        free_mem(dev, in_mem, ptr::null());
        destroy_buf(dev, in_buf, ptr::null());
        free_mem(dev, out_mem, ptr::null());
        destroy_buf(dev, out_buf, ptr::null());
        destroy_dev(dev, ptr::null());
        destroy_instance(inst, ptr::null());
    }
    Ok(())
}
