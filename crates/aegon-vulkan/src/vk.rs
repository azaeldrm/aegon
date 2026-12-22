//! Zero-SDK, zero-dependency Vulkan 1.1 Compute runtime via `dlopen("libvulkan.so")` / `libvulkan.so.1`.
//! Works identically across Qualcomm Adreno 750, MediaTek Mali-G710, and Linux desktop GPUs.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;

thread_local! {
    static VK_CACHE_PATH_OVERRIDE: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
}

/// Runs `f` with a thread-local Vulkan pipeline cache path override so any [`VkContext::new`]
/// called synchronously inside `f` uses `path` without touching process environment variables.
pub fn with_vk_cache_path<R>(path: Option<&Path>, f: impl FnOnce() -> R) -> R {
    struct RestoreGuard(Option<PathBuf>);
    impl Drop for RestoreGuard {
        fn drop(&mut self) {
            VK_CACHE_PATH_OVERRIDE.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }
    let next = path
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf);
    let prev = VK_CACHE_PATH_OVERRIDE.with(|cell| cell.replace(next));
    let _guard = RestoreGuard(prev);
    f()
}

const RTLD_NOW: c_int = 2;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

pub type VkResult = i32;
pub type VkBool32 = u32;
pub type VkFlags = u32;
pub type VkDeviceSize = u64;
pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
pub type VkCommandPool = u64;
pub type VkCommandBuffer = *mut c_void;
pub type VkBuffer = u64;
pub type VkDeviceMemory = u64;
pub type VkDescriptorSetLayout = u64;
pub type VkDescriptorPool = u64;
pub type VkDescriptorSet = u64;
pub type VkPipelineLayout = u64;
pub type VkShaderModule = u64;
pub type VkPipeline = u64;
pub type VkPipelineCache = u64;
pub type VkFence = u64;
pub type VkQueryPool = u64;

const VK_SUCCESS: VkResult = 0;
const VK_ERROR_DEVICE_LOST: VkResult = -4;

/// Target maximum MACs per single Vulkan queue submission (~80-100 ms at full Adreno 750 clock,
/// staying well below mobile GPU watchdog / KGSL `ft_long_ib_detect` limits even at 1/5 clock).
pub const VK_MAX_SUBMIT_MACS: u64 = 40_000_000_000;

/// Approximate device-local scratch allocated by [`VkContext::new`] (`verify_q8_buf` +
/// `verify_meta_buf` + `attn_scratch_buf` ≈ 4.7 MiB).
pub const VK_CONTEXT_SCRATCH_BYTES: u64 = 5 * 1024 * 1024;

static VK_ALLOC_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Monotonic count of Vulkan buffer allocations made in this process (used by tests to verify
/// that a rejected pre-flight memory check performed zero GPU allocations).
#[inline]
pub fn vk_alloc_count() -> u64 {
    VK_ALLOC_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(target_os = "android"))]
static KEEP_VK_DRIVER_LOADED: std::sync::Once = std::sync::Once::new();

#[cfg(not(target_os = "android"))]
fn keep_vk_driver_loaded(
    create_instance: PfnCreateInstance,
    enum_phys: PfnEnumeratePhysicalDevices,
    ici: &VkInstanceCreateInfo,
) {
    KEEP_VK_DRIVER_LOADED.call_once(|| {
        let mut idle: VkInstance = ptr::null_mut();
        if unsafe { create_instance(ici, ptr::null(), &mut idle) } == VK_SUCCESS {
            let mut n = 0u32;
            unsafe { enum_phys(idle, &mut n, ptr::null_mut()) };
        }
    });
}

/// Returns `true` when the selected Vulkan physical device's `DEVICE_LOCAL` allocations draw
/// from pinned system RAM (Android KGSL, `VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`, or UMA /
/// Lavapipe), and `false` for discrete GPUs with dedicated VRAM (e.g. desktop NVIDIA/AMD dGPU).
///
/// Honors [`aegon_core::mem_guard::ScopedVkUmaOverride`] in tests.
pub fn vk_device_shares_system_ram() -> bool {
    if let Some(override_uma) = aegon_core::mem_guard::vk_shares_system_ram_override() {
        return override_uma;
    }
    if cfg!(target_os = "android") {
        return true;
    }
    #[cfg(not(target_os = "android"))]
    {
        probe_vk_device_shares_system_ram_desktop().unwrap_or(false)
    }
    #[cfg(target_os = "android")]
    {
        true
    }
}

#[cfg(not(target_os = "android"))]
fn probe_vk_device_shares_system_ram_desktop() -> Result<bool, String> {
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
    let create_instance: PfnCreateInstance =
        unsafe { load_vk_proc(get_proc, ptr::null_mut(), "vkCreateInstance")? };
    let app_name = CString::new("aegon").unwrap();
    let app_info = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: ptr::null(),
        p_application_name: app_name.as_ptr(),
        application_version: 1,
        p_engine_name: app_name.as_ptr(),
        engine_version: 1,
        api_version: vk_make_api_version(0, 1, 1, 0),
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
    let destroy_instance: PfnDestroyInstance =
        unsafe { load_vk_proc(get_proc, instance, "vkDestroyInstance")? };
    let enum_phys: PfnEnumeratePhysicalDevices =
        unsafe { load_vk_proc(get_proc, instance, "vkEnumeratePhysicalDevices")? };
    let get_phys_props: PfnGetPhysicalDeviceProperties =
        unsafe { load_vk_proc(get_proc, instance, "vkGetPhysicalDeviceProperties")? };
    let get_phys_mem: PfnGetPhysicalDeviceMemoryProperties =
        unsafe { load_vk_proc(get_proc, instance, "vkGetPhysicalDeviceMemoryProperties")? };

    keep_vk_driver_loaded(create_instance, enum_phys, &ici);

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
    if let Ok(dev_str) = std::env::var("AEGON_VK_DEVICE") {
        if let Ok(idx) = dev_str.trim().parse::<usize>() {
            if idx < phys_devs.len() {
                let pd = phys_devs[idx];
                let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
                unsafe { get_phys_props(pd, &mut props) };
                best_phys = pd;
                best_type = props.device_type;
                best_rank = 1;
            }
        }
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
                best_phys = pd;
            }
        }
    }
    let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
    unsafe { get_phys_mem(best_phys, &mut mem_props) };
    let has_unified_mem = (0..mem_props.memory_type_count as usize).any(|i| {
        let f = mem_props.memory_types[i].property_flags;
        (f & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            == (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
    });
    unsafe { destroy_instance(instance, ptr::null()) };
    // Integrated GPU (1) always shares system RAM; Discrete GPU (2) has dedicated VRAM;
    // Virtual (3) / CPU / Lavapipe (4) share system RAM when unified memory is reported.
    Ok(best_type == 1 || (best_type != 2 && has_unified_mem))
}

/// Metadata-only aligned byte size of a quantized weight matrix in Vulkan SoA layout.
pub(crate) fn packed_matrix_bytes_u64(
    weights: &aegon_core::weights::WeightSource,
    name: &str,
) -> Result<u64, String> {
    let sz = if weights.is_q2_g64(name) {
        weights.q2_g64_soa_size_bytes(name)?
    } else if weights.is_q2_g32(name) {
        weights.q2_g32_soa_size_bytes(name)?
    } else if weights.is_q3_g32(name) {
        weights.q3_soa_size_bytes(name)?
    } else {
        weights.q4_soa_size_bytes(name)?
    };
    Ok(aegon_core::format::align_up(sz as u64, aegon_core::format::DATA_ALIGN))
}

/// Metadata-only aligned byte size of an `f32` vector pushed into a Vulkan slab.
#[inline]
pub(crate) fn packed_f32_bytes_u64(elems: usize) -> u64 {
    aegon_core::format::align_up((elems as u64).saturating_mul(4), aegon_core::format::DATA_ALIGN)
}

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO: u32 = 1000174000;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: u32 = 6;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: u32 = 17;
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
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1000082000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR: u32 = 1000269000;
const VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR: u32 = 1000269001;
const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR: u32 = 1000269002;
const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR: u32 = 1000269003;
const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR: u32 = 1000269004;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: u32 = 1000280000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES: u32 = 1000413000;
const VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR: VkFlags = 0x0000_0040;
const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: u32 = 0;
const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: u32 = 1;
const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: u32 = 2;
const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: u32 = 3;

const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x2;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x1;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x2;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x20;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x1;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x2;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x4;
const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x8;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x20;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 2;
const VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT: VkFlags = 1;
const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkFlags = 0x0000_0001;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
const VK_PIPELINE_STAGE_TRANSFER_BIT: VkFlags = 0x0000_1000;
const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkFlags = 0x0000_2000;
const VK_PIPELINE_STAGE_HOST_BIT: VkFlags = 0x0000_4000;
const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
const VK_QUERY_RESULT_64_BIT: VkFlags = 1;
const VK_QUERY_RESULT_WAIT_BIT: VkFlags = 2;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;
const VK_ACCESS_HOST_READ_BIT: VkFlags = 0x0000_2000;
const VK_ACCESS_HOST_WRITE_BIT: VkFlags = 0x0000_4000;
const VK_WHOLE_SIZE: VkDeviceSize = !0u64;

const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

#[repr(C)]
struct VkPhysicalDeviceFeatures2 {
    s_type: u32,
    p_next: *mut c_void,
    features: [VkBool32; 55],
}

#[repr(C)]
struct VkPhysicalDeviceShaderFloat16Int8Features {
    s_type: u32,
    p_next: *mut c_void,
    shader_float16: VkBool32,
    shader_int8: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    s_type: u32,
    p_next: *mut c_void,
    shader_integer_dot_product: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceMaintenance4Features {
    s_type: u32,
    p_next: *mut c_void,
    maintenance4: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtensionProperties {
    extension_name: [c_char; 256],
    spec_version: u32,
}

#[repr(C)]
struct VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR {
    s_type: u32,
    p_next: *mut c_void,
    pipeline_executable_info: VkBool32,
}

#[repr(C)]
struct VkPipelineInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    pipeline: VkPipeline,
}

#[repr(C)]
struct VkPipelineExecutablePropertiesKHR {
    s_type: u32,
    p_next: *mut c_void,
    stages: VkFlags,
    name: [c_char; 256],
    description: [c_char; 256],
    subgroup_size: u32,
}

#[repr(C)]
struct VkPipelineExecutableInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    pipeline: VkPipeline,
    executable_index: u32,
}

#[repr(C)]
union VkPipelineExecutableStatisticValueKHR {
    b32: VkBool32,
    i64: i64,
    u64: u64,
    f64: f64,
}

#[repr(C)]
struct VkPipelineExecutableStatisticKHR {
    s_type: u32,
    p_next: *mut c_void,
    name: [c_char; 256],
    description: [c_char; 256],
    format: u32,
    value: VkPipelineExecutableStatisticValueKHR,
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
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32, // 1=Integrated, 2=Discrete, 3=Virtual, 4=CPU
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    limits_raw: [u64; 63], // 504 bytes, 8-byte aligned (offset 296 in C ABI)
    sparse_raw: [u8; 20],
}

#[repr(C)]
struct VkMappedMemoryRange {
    s_type: u32,
    p_next: *const c_void,
    memory: VkDeviceMemory,
    offset: VkDeviceSize,
    size: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkQueueFamilyProperties {
    queue_flags: VkFlags,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryType {
    property_flags: VkFlags,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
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

/// Same layout, sType and values in `VK_KHR_global_priority` and `VK_EXT_global_priority`.
#[repr(C)]
struct VkDeviceQueueGlobalPriorityCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    global_priority: u32,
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
    p_enabled_features: *const c_void,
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
#[derive(Default)]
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
struct VkBufferCopy {
    src_offset: VkDeviceSize,
    dst_offset: VkDeviceSize,
    size: VkDeviceSize,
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
struct VkSpecializationMapEntry {
    constant_id: u32,
    offset: u32,
    size: usize,
}

#[repr(C)]
struct VkSpecializationInfo {
    map_entry_count: u32,
    p_map_entries: *const VkSpecializationMapEntry,
    data_size: usize,
    p_data: *const c_void,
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
#[derive(Clone, Copy)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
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
struct VkMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: VkFlags,
    dst_access_mask: VkFlags,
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

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
}

#[repr(C)]
struct VkQueryPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    query_type: u32,
    query_count: u32,
    pipeline_statistics: VkFlags,
}

type PfnGetInstanceProcAddr = unsafe extern "C" fn(VkInstance, *const c_char) -> *mut c_void;
type PfnCreateInstance = unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
type PfnDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
type PfnEnumeratePhysicalDevices = unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type PfnGetPhysicalDeviceProperties = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
type PfnGetPhysicalDeviceMemoryProperties = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type PfnGetPhysicalDeviceQueueFamilyProperties = unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type PfnCreateDevice = unsafe extern "C" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult;
type PfnDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
type PfnGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
type PfnCreateBuffer = unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult;
type PfnDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
type PfnGetBufferMemoryRequirements = unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type PfnAllocateMemory = unsafe extern "C" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult;
type PfnFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
type PfnBindBufferMemory = unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
type PfnMapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *mut *mut c_void) -> VkResult;
type PfnUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
type PfnFlushMappedMemoryRanges = unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
type PfnInvalidateMappedMemoryRanges = unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
type PfnCreateShaderModule = unsafe extern "C" fn(VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult;
type PfnDestroyShaderModule = unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);
type PfnCreateDescriptorSetLayout = unsafe extern "C" fn(VkDevice, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut VkDescriptorSetLayout) -> VkResult;
type PfnDestroyDescriptorSetLayout = unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
type PfnCreatePipelineLayout = unsafe extern "C" fn(VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult;
type PfnDestroyPipelineLayout = unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
#[repr(C)]
struct VkPipelineCacheCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    initial_data_size: usize,
    p_initial_data: *const c_void,
}

type PfnCreatePipelineCache = unsafe extern "C" fn(VkDevice, *const VkPipelineCacheCreateInfo, *const c_void, *mut VkPipelineCache) -> VkResult;
type PfnGetPipelineCacheData = unsafe extern "C" fn(VkDevice, VkPipelineCache, *mut usize, *mut c_void) -> VkResult;
type PfnDestroyPipelineCache = unsafe extern "C" fn(VkDevice, VkPipelineCache, *const c_void);
type PfnCreateComputePipelines = unsafe extern "C" fn(VkDevice, VkPipelineCache, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult;
type PfnDestroyPipeline = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);
type PfnCreateDescriptorPool = unsafe extern "C" fn(VkDevice, *const VkDescriptorPoolCreateInfo, *const c_void, *mut VkDescriptorPool) -> VkResult;
type PfnDestroyDescriptorPool = unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void);
type PfnAllocateDescriptorSets = unsafe extern "C" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult;
type PfnFreeDescriptorSets = unsafe extern "C" fn(VkDevice, VkDescriptorPool, u32, *const VkDescriptorSet) -> VkResult;
type PfnResetDescriptorPool = unsafe extern "C" fn(VkDevice, VkDescriptorPool, VkFlags) -> VkResult;
type PfnUpdateDescriptorSets = unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type PfnCreateCommandPool = unsafe extern "C" fn(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult;
type PfnDestroyCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
type PfnAllocateCommandBuffers = unsafe extern "C" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult;
type PfnResetCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult;
type PfnBeginCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
type PfnEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;
type PfnCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline);
type PfnCmdBindDescriptorSets = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, *const u32);
type PfnCmdPushConstants = unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
type PfnCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
type PfnCmdPipelineBarrier = unsafe extern "C" fn(VkCommandBuffer, VkFlags, VkFlags, VkFlags, u32, *const VkMemoryBarrier, u32, *const c_void, u32, *const c_void);
type PfnCmdCopyBuffer = unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy);
type PfnCmdFillBuffer = unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32);
type PfnCreateFence = unsafe extern "C" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> VkResult;
type PfnDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
type PfnWaitForFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;
type PfnResetFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult;
type PfnQueueSubmit = unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
type PfnQueueWaitIdle = unsafe extern "C" fn(VkQueue) -> VkResult;
type PfnCreateQueryPool = unsafe extern "C" fn(VkDevice, *const VkQueryPoolCreateInfo, *const c_void, *mut VkQueryPool) -> VkResult;
type PfnDestroyQueryPool = unsafe extern "C" fn(VkDevice, VkQueryPool, *const c_void);
type PfnCmdResetQueryPool = unsafe extern "C" fn(VkCommandBuffer, VkQueryPool, u32, u32);
type PfnCmdWriteTimestamp = unsafe extern "C" fn(VkCommandBuffer, VkFlags, VkQueryPool, u32);
type PfnGetQueryPoolResults = unsafe extern "C" fn(VkDevice, VkQueryPool, u32, u32, usize, *mut c_void, VkDeviceSize, VkFlags) -> VkResult;
type PfnEnumerateInstanceVersion = unsafe extern "C" fn(*mut u32) -> VkResult;
type PfnGetPhysicalDeviceFeatures2 = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
type PfnEnumerateDeviceExtensionProperties = unsafe extern "C" fn(VkPhysicalDevice, *const c_char, *mut u32, *mut VkExtensionProperties) -> VkResult;
type PfnGetDeviceProcAddr = unsafe extern "C" fn(VkDevice, *const c_char) -> *mut c_void;
type PfnGetPipelineExecutablePropertiesKHR = unsafe extern "C" fn(VkDevice, *const VkPipelineInfoKHR, *mut u32, *mut VkPipelineExecutablePropertiesKHR) -> VkResult;
type PfnGetPipelineExecutableStatisticsKHR = unsafe extern "C" fn(VkDevice, *const VkPipelineExecutableInfoKHR, *mut u32, *mut VkPipelineExecutableStatisticKHR) -> VkResult;

unsafe fn load_vk_proc<T>(get_proc: PfnGetInstanceProcAddr, inst: VkInstance, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = unsafe { get_proc(inst, c.as_ptr()) };
    if p.is_null() {
        Err(format!("vkGetInstanceProcAddr({name}) returned NULL"))
    } else {
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
}

// Embedded SPIR-V shaders validated by spirv-val at compile time
const SPV_Q4_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_gemv.spv"));
const SPV_Q4_GEMV_FLAT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_gemv_flat.spv"));
const SPV_Q4_GEMV_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_gemv_f16.spv"));
const SPV_Q4_GEMV_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_gemv_glu.spv"));
const SPV_Q4_GEMV_GLU_FLAT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_gemv_glu_flat.spv"));
const SPV_Q4_GEMV_GLU_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_gemv_glu_f16.spv"));
const SPV_Q4_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_gemm.spv"));
const SPV_Q4_GEMM_EXACT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_gemm_exact.spv"));
const SPV_Q4_GEMM_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_gemm_f16.spv"));
const SPV_Q4_GEMM_DP4A: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_gemm_dp4a.spv"));
const SPV_Q4_GEMM_DP4A_TILED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_gemm_dp4a_tiled.spv"));
const SPV_QUANT_ACT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_quant_act.spv"));
const SPV_FWHT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_fwht.spv"));
const SPV_QUANT_ACT_HAD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_quant_act_had.spv"));
const SPV_Q2K_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2k_gemv.spv"));
const SPV_Q4K_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4k_gemv.spv"));
const SPV_Q2G32_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g32_gemv.spv"));
const SPV_Q2G32_GEMV_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g32_gemv_glu.spv"));
const SPV_Q2G32_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g32_gemm.spv"));
const SPV_Q2G32_GEMM_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g32_gemm_glu.spv"));
const SPV_Q2G32_GEMM_DP4A: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g32_gemm_dp4a.spv"));
const SPV_Q2G32_GEMM_DP4A_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g32_gemm_dp4a_glu.spv"));
const SPV_Q2G32_TRUNK_GEMM_DP4A: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g32_trunk_gemm_dp4a.spv"));
const SPV_Q2G32_GEMM_DP4A_TILED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g32_gemm_dp4a_tiled.spv"));
const SPV_Q2G64_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g64_gemv.spv"));
const SPV_Q2G64_GEMV_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g64_gemv_glu.spv"));
const SPV_Q2G64_GEMM_DP4A: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g64_gemm_dp4a.spv"));
const SPV_Q2G64_GEMM_DP4A_TILED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g64_gemm_dp4a_tiled.spv"));
const SPV_Q3G32_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_gemv.spv"));
const SPV_Q3G32_GEMV_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_gemv_glu.spv"));
const SPV_Q3G32_GEMM_DP4A: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_gemm_dp4a.spv"));
const SPV_Q3G32_GEMM_DP4A_TILED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_gemm_dp4a_tiled.spv"));
const SPV_F32_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_f32_gemv.spv"));
const SPV_RMSNORM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_rmsnorm.spv"));
const SPV_RMSNORM_FUSE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_rmsnorm_fuse.spv"));
const SPV_ACT_MUL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_act_mul.spv"));
const SPV_ATTN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_attn.spv"));
const SPV_ATTN_Q8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_attn_q8.spv"));
const SPV_ATTN_Q8_OLD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_attn_q8_old.spv"));
const SPV_ATTN_Q8_COMBINE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_attn_q8_combine.spv"));
const SPV_DELTANET: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_deltanet.spv"));
const SPV_CONV_SILU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_conv_silu.spv"));
const SPV_QKNORM_ROPE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_qknorm_rope.spv"));
const SPV_QKNORM_ROPE_Q8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_qknorm_rope_q8.spv"));
const SPV_HC_OPS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_hc_ops.spv"));
const SPV_HC_OPS_BATCH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_hc_ops_batch.spv"));
const SPV_RMSNORM_BATCH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_rmsnorm_batch.spv"));
const SPV_QWEN4_CONV_SILU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_qwen4_conv_silu.spv"));
const SPV_MOE_GATHER_Q8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_gather_q8.spv"));
const SPV_KV_EXPORT_VHF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_kv_export_vhf.spv"));
const SPV_KV_IMPORT_VHF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_kv_import_vhf.spv"));
const SPV_KV_EXPORT_Q8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_kv_export_q8.spv"));
const SPV_KV_IMPORT_Q8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_kv_import_q8.spv"));
const SPV_Q4_VERIFY_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_verify_gemm.spv"));
const SPV_Q4_VERIFY_FLAT8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_verify_flat8.spv"));
const SPV_Q4_VERIFY_GEMM_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_verify_gemm_glu.spv"));
const SPV_Q3G32_VERIFY_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_verify_gemm.spv"));
const SPV_Q3G32_VERIFY_GEMM_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_verify_gemm_glu.spv"));
const SPV_Q2G32_VERIFY_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g32_verify_gemm.spv"));
const SPV_Q2G32_VERIFY_GEMM_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g32_verify_gemm_glu.spv"));
const SPV_Q2G64_VERIFY_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g64_verify_gemm.spv"));
const SPV_Q2G64_VERIFY_GEMM_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g64_verify_gemm_glu.spv"));
const SPV_Q2G64_MOE_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g64_moe_gemv.spv"));
const SPV_Q2G64_MOE_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g64_moe_gemm.spv"));
const SPV_Q2G64_MOE_GEMM_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q2g64_moe_gemm_glu.spv"));
const SPV_Q3G32_MOE_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_moe_gemv.spv"));
const SPV_Q3G32_MOE_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_moe_gemm.spv"));
const SPV_Q3G32_MOE_GEMM_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_moe_gemm_glu.spv"));
const SPV_CONV_SILU_VERIFY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_conv_silu_verify.spv"));
const SPV_DELTANET_VERIFY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_deltanet_verify.spv"));
const SPV_SOFTCAP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_softcap.spv"));
const SPV_ARGMAX_S1: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_argmax_s1.spv"));
const SPV_ARGMAX_S2: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_argmax_s2.spv"));
const SPV_QUANT_ACT_VERIFY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_quant_act_verify.spv"));
const SPV_MOE_TOPK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_topk.spv"));
const SPV_MOE_GROUP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_group.spv"));
const SPV_MOE_REDUCE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_reduce.spv"));
const SPV_SHORTCONV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_shortconv.spv"));
const SPV_HEAD_GATE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_head_gate.spv"));
const SPV_MOE_Q4_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_q4_glu.spv"));
const SPV_MOE_Q4_DOWN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_q4_down.spv"));
const SPV_MOE_Q3_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_q3_glu.spv"));
const SPV_MOE_Q3_DOWN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_q3_down.spv"));
const SPV_MOE_Q2G32_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_q2g32_glu.spv"));
const SPV_MOE_Q2G32_DOWN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_moe_q2g32_down.spv"));
const SPV_Q3G32_VERIFY_DP4A: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_verify_dp4a.spv"));
const SPV_Q3G32_VERIFY_DP4A_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_verify_dp4a_glu.spv"));
const SPV_Q4_VERIFY_DP4A: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_verify_dp4a.spv"));
const SPV_Q4_VERIFY_DP4A_GLU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_verify_dp4a_glu.spv"));
const SPV_Q3G32_VERIFY_DP4A_B8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_verify_dp4a_b8.spv"));
const SPV_Q3G32_VERIFY_DP4A_GLU_B8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q3g32_verify_dp4a_glu_b8.spv"));
const SPV_Q4_VERIFY_DP4A_B8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_verify_dp4a_b8.spv"));
const SPV_Q4_VERIFY_DP4A_GLU_B8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_verify_dp4a_glu_b8.spv"));
const SPV_Q4_VERIFY_DP4A_LANE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_verify_dp4a_lane.spv"));
const SPV_Q4_VERIFY_DP4A_GLU_LANE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_q4_verify_dp4a_glu_lane.spv"));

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

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvExportVhfPush {
    pub q8_off: u32,
    pub sc_off: u32,
    pub out_off: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub src_cap: u32,
    pub src_sliding: u32,
    pub dst_cap: u32,
    pub dst_sliding: u32,
    pub dst_head_stride: u32,
    pub pos_start: u32,
    pub pos_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvImportVhfPush {
    pub in_off: u32,
    pub q8_off: u32,
    pub sc_off: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub src_cap: u32,
    pub src_sliding: u32,
    pub src_head_stride: u32,
    pub dst_cap: u32,
    pub dst_sliding: u32,
    pub pos_start: u32,
    pub pos_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvExportQ8Push {
    pub q8_off: u32,
    pub sc_off: u32,
    pub out_q8_off: u32,
    pub out_sc_off: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub src_cap: u32,
    pub src_sliding: u32,
    pub dst_cap: u32,
    pub dst_sliding: u32,
    pub dst_head_stride: u32,
    pub pos_start: u32,
    pub pos_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvImportQ8Push {
    pub in_q8_off: u32,
    pub in_sc_off: u32,
    pub q8_off: u32,
    pub sc_off: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub src_cap: u32,
    pub src_sliding: u32,
    pub src_head_stride: u32,
    pub dst_cap: u32,
    pub dst_sliding: u32,
    pub pos_start: u32,
    pub pos_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3g32GemvPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub hi1_word_off: u32,
    pub sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub alpha: f32,
    pub add_to_y: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3g32GemvGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_hi1_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_hi1_word_off: u32,
    pub u_sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub mode: u32, // 0 = SiLU(g)*u, 1 = GeLU_tanh(g)*u
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3g32GemmDp4aPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub hi1_word_off: u32,
    pub sc_word_off: u32,
    pub q_uvec4_off: u32,
    pub meta_vec2_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
}

/// Quantization format of a weight matrix stored inside a Vulkan storage slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MatKind {
    #[default]
    Q4G32,
    Q3G32,
    Q2G32,
    Q2G64,
}

/// Mixed-precision weight matrix slice inside a Vulkan storage slab
/// (`Q4_G32`, `Q3_G32`, `Q2_G32`, or `Q2_G64`) with optional online Hadamard rotation (`had_log2`).
#[derive(Clone, Copy, Default)]
pub struct MatSlice {
    pub qs_word_off: u32,
    pub hi1_word_off: u32,
    pub sc_word_off: u32,
    pub rows: u32,
    pub cols: u32,
    pub kind: MatKind,
    pub had_log2: u32,
}

impl MatSlice {
    #[inline]
    pub fn from_q4(m: crate::ops::Q4MatLoc) -> Self {
        Self::from_q4_with_had(m, 0)
    }

    #[inline]
    pub fn from_q4_with_had(m: crate::ops::Q4MatLoc, had_log2: u32) -> Self {
        Self {
            qs_word_off: m.qs_word_off,
            hi1_word_off: 0,
            sc_word_off: m.sc_word_off,
            rows: m.rows,
            cols: m.cols,
            kind: MatKind::Q4G32,
            had_log2,
        }
    }

    #[inline]
    pub fn needs_dp4a_quant(&self, vk: &VkContext, batch: u32) -> bool {
        match self.kind {
            MatKind::Q3G32 => vk.p_q3g32_gemm_dp4a.is_some() || vk.p_q3g32_gemm_dp4a_tiled.is_some(),
            MatKind::Q2G32 => vk.p_q2g32_trunk_gemm_dp4a.is_some() || vk.p_q2g32_gemm_dp4a_tiled.is_some(),
            MatKind::Q2G64 => vk.p_q2g64_gemm_dp4a.is_some() || vk.p_q2g64_gemm_dp4a_tiled.is_some(),
            MatKind::Q4G32 => !(batch >= 8 && vk.p_q4_gemm_f16.is_some()) && vk.p_q4_gemm_dp4a.is_some(),
        }
    }

    #[inline]
    pub fn needs_f32_gemm_input(&self, vk: &VkContext, batch: u32) -> bool {
        !self.needs_dp4a_quant(vk, batch)
    }
}

fn validate_had_log2(name: &str, had_log2: u32, cols: usize) -> Result<(), String> {
    match had_log2 {
        0 => Ok(()),
        6 | 7 => {
            let block = 1usize << had_log2;
            if cols % block != 0 {
                return Err(format!(
                    "tensor '{name}' has had_log2={had_log2} (B={block}) but cols={cols} is not divisible by {block}"
                ));
            }
            Ok(())
        }
        _ => Err(format!("unsupported had_log2={had_log2} on tensor '{name}'")),
    }
}

/// Pack a 2D weight matrix into a `SlabBuilder` in its native `.aegon` SoA format
/// (`Q2_G64`, `Q2_G32`, `Q3_G32`, or `Q4_G32`), preserving its `had_log2` rotation flag.
pub fn push_matrix_auto(
    sb: &mut crate::ops::SlabBuilder,
    weights: &aegon_core::weights::WeightSource,
    name: &str,
) -> Result<MatSlice, String> {
    let had_log2 = weights.hadamard_log2(name);
    if weights.is_q2_g64(name) {
        let aligned = aegon_core::format::align_up(
            sb.data.len() as u64,
            aegon_core::format::DATA_ALIGN,
        ) as usize;
        sb.data.resize(aligned, 0);
        let start = sb.data.len();
        let sz = weights.q2_g64_soa_size_bytes(name)?;
        sb.data.resize(start + sz, 0);
        let (rows, cols) = weights.write_matrix_as_q2_g64_soa(name, &mut sb.data[start..start + sz])?;
        validate_had_log2(name, had_log2, cols)?;
        let sc_off = start + aegon_core::quant::q2_g64_scales_offset(rows, cols);
        Ok(MatSlice {
            qs_word_off: (start / 4) as u32,
            hi1_word_off: 0,
            sc_word_off: (sc_off / 4) as u32,
            rows: rows as u32,
            cols: cols as u32,
            kind: MatKind::Q2G64,
            had_log2,
        })
    } else if weights.is_q2_g32(name) {
        let aligned = aegon_core::format::align_up(
            sb.data.len() as u64,
            aegon_core::format::DATA_ALIGN,
        ) as usize;
        sb.data.resize(aligned, 0);
        let start = sb.data.len();
        let sz = weights.q2_g32_soa_size_bytes(name)?;
        sb.data.resize(start + sz, 0);
        let (rows, cols) = weights.write_matrix_as_q2_g32_soa(name, &mut sb.data[start..start + sz])?;
        validate_had_log2(name, had_log2, cols)?;
        let sc_off = start + aegon_core::quant::q2_g32_scales_offset(rows, cols);
        Ok(MatSlice {
            qs_word_off: (start / 4) as u32,
            hi1_word_off: 0,
            sc_word_off: (sc_off / 4) as u32,
            rows: rows as u32,
            cols: cols as u32,
            kind: MatKind::Q2G32,
            had_log2,
        })
    } else if weights.is_q3_g32(name) {
        let aligned = aegon_core::format::align_up(
            sb.data.len() as u64,
            aegon_core::format::DATA_ALIGN,
        ) as usize;
        sb.data.resize(aligned, 0);
        let start = sb.data.len();
        let sz = weights.q3_soa_size_bytes(name)?;
        sb.data.resize(start + sz, 0);
        let (rows, cols) = weights.write_matrix_as_q3_soa(name, &mut sb.data[start..start + sz])?;
        validate_had_log2(name, had_log2, cols)?;
        let hi1_off = start + aegon_core::quant::q3_g32_hi1_offset(rows, cols);
        let sc_off = start + aegon_core::quant::q3_g32_scales_offset(rows, cols);
        Ok(MatSlice {
            qs_word_off: (start / 4) as u32,
            hi1_word_off: (hi1_off / 4) as u32,
            sc_word_off: (sc_off / 4) as u32,
            rows: rows as u32,
            cols: cols as u32,
            kind: MatKind::Q3G32,
            had_log2,
        })
    } else {
        let loc = sb.push_q4_matrix(weights, name)?;
        validate_had_log2(name, had_log2, loc.cols as usize)?;
        Ok(MatSlice::from_q4_with_had(loc, had_log2))
    }
}

/// One row-slice chunk of a large `lm_head` matrix (`Q4_G32`, `Q3_G32`, `Q2_G32`, or `Q2_G64`),
/// kept strictly <= 112 MiB so every Vulkan storage buffer obeys Adreno/Mali `maxStorageBufferRange = 128 MiB`.
pub struct MixedLmHeadChunk {
    pub slab: VkBuf,
    pub mat: MatSlice,
    pub row_start: u32,
}

pub fn build_lm_head_chunks_auto(
    vk: &VkContext,
    weights: &aegon_core::weights::WeightSource,
    name: &str,
) -> Result<Vec<MixedLmHeadChunk>, String> {
    const MAX_CHUNK_BYTES: usize = 112 * 1024 * 1024;
    let had_log2 = weights.hadamard_log2(name);
    if weights.is_q2_g64(name) {
        let view = weights.matrix(name)?;
        let (bytes, total_rows, cols) = match view {
            aegon_core::weights::TensorView::AegonQ2G64Soa { bytes, rows, cols } => (bytes, rows, cols),
            _ => return Err(format!("expected Q2_G64 SoA tensor for '{name}'")),
        };
        validate_had_log2(name, had_log2, cols)?;
        let q_stride = cols / 4;
        let sc_stride = (cols / 64) * 2;
        let src_sc_off = aegon_core::quant::q2_g64_scales_offset(total_rows, cols);
        let max_rows = ((MAX_CHUNK_BYTES / (q_stride + sc_stride).max(1)) & !15usize).max(16);
        let mut chunks = Vec::new();
        let mut row_start = 0usize;
        while row_start < total_rows {
            let row_count = max_rows.min(total_rows - row_start);
            let dst_sc = aegon_core::quant::q2_g64_scales_offset(row_count, cols);
            let total = aegon_core::quant::q2_g64_total_bytes(row_count, cols);
            let mut sb = crate::ops::SlabBuilder::new();
            sb.data.resize(total, 0);
            sb.data[..row_count * q_stride]
                .copy_from_slice(&bytes[row_start * q_stride..(row_start + row_count) * q_stride]);
            sb.data[dst_sc..dst_sc + row_count * sc_stride].copy_from_slice(
                &bytes[src_sc_off + row_start * sc_stride..src_sc_off + (row_start + row_count) * sc_stride],
            );
            let slab = sb.upload(vk)?;
            chunks.push(MixedLmHeadChunk {
                slab,
                mat: MatSlice {
                    qs_word_off: 0,
                    hi1_word_off: 0,
                    sc_word_off: (dst_sc / 4) as u32,
                    rows: row_count as u32,
                    cols: cols as u32,
                    kind: MatKind::Q2G64,
                    had_log2,
                },
                row_start: row_start as u32,
            });
            row_start += row_count;
        }
        return Ok(chunks);
    }
    if weights.is_q2_g32(name) {
        let view = weights.matrix(name)?;
        let (bytes, total_rows, cols) = match view {
            aegon_core::weights::TensorView::AegonQ2G32Soa { bytes, rows, cols } => (bytes, rows, cols),
            _ => return Err(format!("expected Q2_G32 SoA tensor for '{name}'")),
        };
        validate_had_log2(name, had_log2, cols)?;
        let q_stride = cols / 4;
        let sc_stride = (cols / 32) * 2;
        let src_sc_off = aegon_core::quant::q2_g32_scales_offset(total_rows, cols);
        let max_rows = ((MAX_CHUNK_BYTES / (q_stride + sc_stride).max(1)) & !15usize).max(16);
        let mut chunks = Vec::new();
        let mut row_start = 0usize;
        while row_start < total_rows {
            let row_count = max_rows.min(total_rows - row_start);
            let dst_sc = aegon_core::quant::q2_g32_scales_offset(row_count, cols);
            let total = aegon_core::quant::q2_g32_total_bytes(row_count, cols);
            let mut sb = crate::ops::SlabBuilder::new();
            sb.data.resize(total, 0);
            sb.data[..row_count * q_stride]
                .copy_from_slice(&bytes[row_start * q_stride..(row_start + row_count) * q_stride]);
            sb.data[dst_sc..dst_sc + row_count * sc_stride].copy_from_slice(
                &bytes[src_sc_off + row_start * sc_stride..src_sc_off + (row_start + row_count) * sc_stride],
            );
            let slab = sb.upload(vk)?;
            chunks.push(MixedLmHeadChunk {
                slab,
                mat: MatSlice {
                    qs_word_off: 0,
                    hi1_word_off: 0,
                    sc_word_off: (dst_sc / 4) as u32,
                    rows: row_count as u32,
                    cols: cols as u32,
                    kind: MatKind::Q2G32,
                    had_log2,
                },
                row_start: row_start as u32,
            });
            row_start += row_count;
        }
        return Ok(chunks);
    }
    if !weights.is_q3_g32(name) {
        let q4_chunks = crate::ops::build_lm_head_chunks(vk, weights, name)?;
        if let Some(first) = q4_chunks.first() {
            validate_had_log2(name, had_log2, first.mat.cols as usize)?;
        }
        return Ok(q4_chunks
            .into_iter()
            .map(|c| MixedLmHeadChunk {
                slab: c.slab,
                mat: MatSlice::from_q4_with_had(c.mat, had_log2),
                row_start: c.row_start,
            })
            .collect());
    }
    let view = weights.matrix(name)?;
    let (bytes, total_rows, cols) = match view {
        aegon_core::weights::TensorView::AegonQ3Soa { bytes, rows, cols } => (bytes, rows, cols),
        _ => return Err(format!("expected Q3_G32 SoA tensor for '{name}'")),
    };
    validate_had_log2(name, had_log2, cols)?;
    let lo2_stride = cols / 4;
    let hi1_stride = cols / 8;
    let sc_stride = (cols / 32) * 2;
    let src_hi1_off = aegon_core::quant::q3_g32_hi1_offset(total_rows, cols);
    let src_sc_off = aegon_core::quant::q3_g32_scales_offset(total_rows, cols);
    let bytes_per_row = lo2_stride + hi1_stride + sc_stride;
    let max_rows = ((MAX_CHUNK_BYTES / bytes_per_row.max(1)) & !15usize).max(16);

    let mut chunks = Vec::new();
    let mut row_start = 0usize;
    while row_start < total_rows {
        let row_count = max_rows.min(total_rows - row_start);
        let dst_hi1 = aegon_core::quant::q3_g32_hi1_offset(row_count, cols);
        let dst_sc = aegon_core::quant::q3_g32_scales_offset(row_count, cols);
        let total = aegon_core::quant::q3_g32_total_bytes(row_count, cols);
        let mut sb = crate::ops::SlabBuilder::new();
        sb.data.resize(total, 0);
        sb.data[..row_count * lo2_stride]
            .copy_from_slice(&bytes[row_start * lo2_stride..(row_start + row_count) * lo2_stride]);
        sb.data[dst_hi1..dst_hi1 + row_count * hi1_stride].copy_from_slice(
            &bytes[src_hi1_off + row_start * hi1_stride..src_hi1_off + (row_start + row_count) * hi1_stride],
        );
        sb.data[dst_sc..dst_sc + row_count * sc_stride].copy_from_slice(
            &bytes[src_sc_off + row_start * sc_stride..src_sc_off + (row_start + row_count) * sc_stride],
        );
        let slab = sb.upload(vk)?;
        chunks.push(MixedLmHeadChunk {
            slab,
            mat: MatSlice {
                qs_word_off: 0,
                hi1_word_off: (dst_hi1 / 4) as u32,
                sc_word_off: (dst_sc / 4) as u32,
                rows: row_count as u32,
                cols: cols as u32,
                kind: MatKind::Q3G32,
                had_log2,
            },
            row_start: row_start as u32,
        });
        row_start += row_count;
    }
    Ok(chunks)
}

#[derive(Clone, Copy)]
pub struct VkPipelineObj {
    pub dsl: VkDescriptorSetLayout,
    pub layout: VkPipelineLayout,
    pub pipeline: VkPipeline,
    pub num_bindings: u32,
    owns_layout: bool,
}

pub const ATTN_Q8_SPLIT_MIN: u32 = 64;
pub const ATTN_Q8_MAX_SPLIT: u32 = 16;
pub const ATTN_Q8_HEADS_PER_WG: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnQ8Config {
    pub use_old: bool,
    pub split_min: u32,
    pub max_split: u32,
    pub heads_per_wg: u32,
}

impl AttnQ8Config {
    pub fn from_env() -> Result<Self, String> {
        let use_old = match std::env::var("AEGON_VK_ATTN") {
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "old" => true,
                "new" | "" => false,
                other => return Err(format!("invalid AEGON_VK_ATTN={other:?} (expected old|new)")),
            },
            Err(_) => false,
        };
        Ok(Self {
            use_old,
            split_min: ATTN_Q8_SPLIT_MIN,
            max_split: ATTN_Q8_MAX_SPLIT,
            heads_per_wg: ATTN_Q8_HEADS_PER_WG,
        })
    }
}

#[inline]
pub fn attn_q8_splits(n: u32, split_min: u32, max_split: u32) -> u32 {
    let n_blocks = (n + 63) >> 6;
    if n <= split_min || max_split <= 1 || n_blocks <= 1 {
        1
    } else {
        max_split.min(n_blocks)
    }
}

#[inline]
pub fn attn_q8_spec_gh(g: u32, heads_per_wg: u32) -> (usize, u32) {
    // Never 8: on Adreno 750 that variant gives wrong sums and is 2x slower.
    let target = g.min(heads_per_wg.clamp(1, 4));
    if target <= 1 {
        (0, 1)
    } else if target <= 2 {
        (1, 2)
    } else {
        (2, 4)
    }
}

#[inline]
pub fn attn_q8_spec_hd(hd: u32) -> Option<usize> {
    match hd {
        64 => Some(0),
        128 => Some(1),
        256 => Some(2),
        512 => Some(3),
        _ => None,
    }
}

pub struct VkBuf {
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    pub size: usize,
    pub mapped: *mut u8, // non-null if host-visible
}

unsafe impl Send for VkBuf {}
unsafe impl Sync for VkBuf {}

/// Host-visible Vulkan staging buffer tracking cacheability & coherency properties
/// so non-coherent `HOST_CACHED` buffers on Adreno/mobile GPUs can be explicitly
/// invalidated before CPU reads and flushed after CPU writes.
pub struct VkHostBuf {
    pub buf: VkBuf,
    pub is_coherent: bool,
    pub is_cached: bool,
    pub alloc_size: u64,
}

unsafe impl Send for VkHostBuf {}
unsafe impl Sync for VkHostBuf {}

struct VkTsProfiler {
    pool: VkQueryPool,
    cap: u32,
    period_ns: f64,
    marks: std::sync::Mutex<Vec<&'static str>>,
    destroy_query_pool: PfnDestroyQueryPool,
    cmd_reset_query_pool: PfnCmdResetQueryPool,
    cmd_write_timestamp: PfnCmdWriteTimestamp,
    get_query_pool_results: PfnGetQueryPoolResults,
}

unsafe impl Send for VkTsProfiler {}
unsafe impl Sync for VkTsProfiler {}

const DESC_CACHE_MAX_SETS: usize = 2048;

#[derive(Default)]
struct FastU64Hasher(u64);

impl std::hash::Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for chunk in bytes.chunks_exact(8) {
            let v = u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            h = (h.rotate_left(5) ^ v).wrapping_mul(0x517cc1b727220a95);
        }
        for &b in bytes.chunks_exact(8).remainder() {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517cc1b727220a95);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.0 = (self.0.rotate_left(5) ^ (v as u64)).wrapping_mul(0x517cc1b727220a95);
    }
}

type FastMap<K, V> =
    std::collections::HashMap<K, V, std::hash::BuildHasherDefault<FastU64Hasher>>;

#[derive(Clone, Copy, PartialEq, Eq)]
struct DescCacheKey {
    dsl: VkDescriptorSetLayout,
    n_bufs: u8,
    bufs: [VkBuffer; 8],
}

impl std::hash::Hash for DescCacheKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.dsl);
        state.write_u8(self.n_bufs);
        for &b in &self.bufs[..self.n_bufs as usize] {
            state.write_u64(b);
        }
    }
}

#[derive(Default)]
struct DescCacheState {
    entries: FastMap<DescCacheKey, VkDescriptorSet>,
    buf_refs: FastMap<VkBuffer, Vec<DescCacheKey>>,
    dsl_refs: FastMap<VkDescriptorSetLayout, Vec<DescCacheKey>>,
    last_pipeline: VkPipeline,
    last_desc_layout: VkPipelineLayout,
    last_desc_set: VkDescriptorSet,
    transient_desc_used: bool,
    hits: u64,
    misses: u64,
    evictions: u64,
}

#[derive(Default)]
struct Dp4aB8Pipelines {
    // Indexed by `batch - 5` for legacy specialized T_SPEC in 5..=8; lazily compiled on first use.
    q4_gemm: [Option<VkPipelineObj>; 4],
    q4_glu: [Option<VkPipelineObj>; 4],
    q3_gemm: [Option<VkPipelineObj>; 4],
    q3_glu: [Option<VkPipelineObj>; 4],
    // Indexed by `n_tb - 2` for Q4 B=5..16 (N_TB in 2..=4 => TB in {8, 12, 16}); lazily compiled.
    q4_lane_gemm: [Option<VkPipelineObj>; 3],
    q4_lane_glu: [Option<VkPipelineObj>; 3],
}

#[cfg(debug_assertions)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SyncStage {
    Compute,
    Transfer,
}

#[cfg(debug_assertions)]
const SYNC_DST_COMPUTE: u8 = 1 << 0;
#[cfg(debug_assertions)]
const SYNC_DST_TRANSFER: u8 = 1 << 1;
#[cfg(debug_assertions)]
const SYNC_DST_ALL: u8 = SYNC_DST_COMPUTE | SYNC_DST_TRANSFER;

#[cfg(debug_assertions)]
#[derive(Clone, Copy, Debug)]
struct SyncRange {
    start: u64,
    end: u64,
    stage: SyncStage,
    unsynced_dst: u8,
    op: &'static str,
    /// Optional exclusive partition tag (e.g., MoE expert slab `(e_start, e_end)`):
    /// two writes with disjoint non-empty `[tag_lo, tag_hi)` are guaranteed disjoint slots.
    part: Option<(u32, u32)>,
}

#[cfg(debug_assertions)]
#[derive(Default)]
struct SyncRangeTracker {
    recording: bool,
    in_flight: bool,
    dispatches_checked: u64,
    transfers_checked: u64,
    reads: FastMap<VkBuffer, Vec<SyncRange>>,
    writes: FastMap<VkBuffer, Vec<SyncRange>>,
}

#[cfg(debug_assertions)]
impl SyncRangeTracker {
    fn on_begin(&mut self) {
        assert!(
            !self.in_flight,
            "SyncRangeTracker: begin_batch() called while previous submit_async() has not finished wait_fence()"
        );
        self.recording = true;
        self.reads.clear();
        self.writes.clear();
    }

    fn on_submit(&mut self) {
        assert!(
            self.recording,
            "SyncRangeTracker: submit_async() called without active begin_batch()"
        );
        self.recording = false;
        self.in_flight = true;
        self.reads.clear();
        self.writes.clear();
    }

    fn on_split_submit(&mut self) {
        assert!(
            self.recording,
            "SyncRangeTracker: split_submit() called without active begin_batch()"
        );
        self.reads.clear();
        self.writes.clear();
    }

    fn on_wait_fence(&mut self) {
        self.in_flight = false;
    }

    fn on_abort_recording(&mut self) {
        self.recording = false;
        self.in_flight = false;
        self.reads.clear();
        self.writes.clear();
    }

    fn on_free_buffer(&mut self, buf: VkBuffer) {
        assert!(
            !self.in_flight,
            "SyncRangeTracker: free_buffer(0x{buf:x}) called while a GPU batch is still in flight"
        );
        self.reads.remove(&buf);
        self.writes.remove(&buf);
    }

    fn on_barrier_compute(&mut self) {
        // A COMPUTE -> COMPUTE barrier only synchronizes compute producers with compute consumers;
        // compute ops remain unsynchronized with respect to subsequent transfer ops until a
        // transfer barrier is recorded.
        for v in self.reads.values_mut() {
            for r in v.iter_mut() {
                if r.stage == SyncStage::Compute {
                    r.unsynced_dst &= !SYNC_DST_COMPUTE;
                }
            }
            v.retain(|r| r.unsynced_dst != 0);
        }
        for v in self.writes.values_mut() {
            for w in v.iter_mut() {
                if w.stage == SyncStage::Compute {
                    w.unsynced_dst &= !SYNC_DST_COMPUTE;
                }
            }
            v.retain(|w| w.unsynced_dst != 0);
        }
    }

    fn on_barrier_transfer(&mut self) {
        self.reads.clear();
        self.writes.clear();
    }

    #[inline]
    fn push_range(map: &mut FastMap<VkBuffer, Vec<SyncRange>>, buf: VkBuffer, range: SyncRange) {
        let v = map.entry(buf).or_default();
        if let Some(prev) = v.iter_mut().find(|r| {
            r.start == range.start
                && r.end == range.end
                && r.stage == range.stage
                && r.part == range.part
        }) {
            prev.unsynced_dst |= range.unsynced_dst;
            prev.op = range.op;
            return;
        }
        v.push(range);
    }

    #[inline]
    fn ranges_overlap(a: &SyncRange, b: &SyncRange) -> bool {
        if a.start >= b.end || b.start >= a.end {
            return false;
        }
        if let (Some((a0, a1)), Some((b0, b1))) = (a.part, b.part) {
            if a1 <= b0 || b1 <= a0 {
                return false;
            }
        }
        true
    }

    fn record_op(
        &mut self,
        op: &'static str,
        stage: SyncStage,
        reads: &[(VkBuffer, u64, u64, u64, Option<(u32, u32)>)],
        writes: &[(VkBuffer, u64, u64, u64, Option<(u32, u32)>)],
    ) {
        assert!(
            self.recording,
            "SyncRangeTracker: {op} recorded outside begin_batch()..submit_async()"
        );
        let dst_bit = match stage {
            SyncStage::Compute => {
                self.dispatches_checked += 1;
                SYNC_DST_COMPUTE
            }
            SyncStage::Transfer => {
                self.transfers_checked += 1;
                SYNC_DST_TRANSFER
            }
        };
        for &(buf, buf_sz, start, len, part) in reads {
            if len == 0 {
                continue;
            }
            let end = start.checked_add(len).expect("SyncRangeTracker: read range overflow");
            assert!(
                end <= buf_sz,
                "SyncRangeTracker OOB READ in {op}: buf=0x{buf:x} range=[{start}..{end}) > buf_size={buf_sz}"
            );
            let cur = SyncRange { start, end, stage, unsynced_dst: SYNC_DST_ALL, op, part };
            if let Some(prev_ws) = self.writes.get(&buf) {
                for pw in prev_ws {
                    assert!(
                        (pw.unsynced_dst & dst_bit) == 0 || !Self::ranges_overlap(&cur, pw),
                        "SyncRangeTracker REAL RAW HAZARD: {op} ({stage:?}) reads buf=0x{buf:x} [{start}..{end}) after unsynced write by {} ({:?}) [{:?}..{:?})",
                        pw.op, pw.stage, pw.start, pw.end
                    );
                }
            }
        }
        for &(buf, buf_sz, start, len, part) in writes {
            if len == 0 {
                continue;
            }
            let end = start.checked_add(len).expect("SyncRangeTracker: write range overflow");
            assert!(
                end <= buf_sz,
                "SyncRangeTracker OOB WRITE in {op}: buf=0x{buf:x} range=[{start}..{end}) > buf_size={buf_sz}"
            );
            let cur = SyncRange { start, end, stage, unsynced_dst: SYNC_DST_ALL, op, part };
            if let Some(prev_rs) = self.reads.get(&buf) {
                for pr in prev_rs {
                    assert!(
                        (pr.unsynced_dst & dst_bit) == 0 || !Self::ranges_overlap(&cur, pr),
                        "SyncRangeTracker REAL WAR HAZARD: {op} ({stage:?}) writes buf=0x{buf:x} [{start}..{end}) after unsynced read by {} ({:?}) [{:?}..{:?})",
                        pr.op, pr.stage, pr.start, pr.end
                    );
                }
            }
            if let Some(prev_ws) = self.writes.get(&buf) {
                for pw in prev_ws {
                    assert!(
                        (pw.unsynced_dst & dst_bit) == 0 || !Self::ranges_overlap(&cur, pw),
                        "SyncRangeTracker REAL WAW HAZARD: {op} ({stage:?}) writes buf=0x{buf:x} [{start}..{end}) after unsynced write by {} ({:?}) [{:?}..{:?})",
                        pw.op, pw.stage, pw.start, pw.end
                    );
                }
            }
        }
        for &(buf, _, start, len, part) in reads {
            if len > 0 {
                Self::push_range(
                    &mut self.reads,
                    buf,
                    SyncRange {
                        start,
                        end: start + len,
                        stage,
                        unsynced_dst: SYNC_DST_ALL,
                        op,
                        part,
                    },
                );
            }
        }
        for &(buf, _, start, len, part) in writes {
            if len > 0 {
                Self::push_range(
                    &mut self.writes,
                    buf,
                    SyncRange {
                        start,
                        end: start + len,
                        stage,
                        unsynced_dst: SYNC_DST_ALL,
                        op,
                        part,
                    },
                );
            }
        }
    }
}

pub struct VkContext {
    pub device_name: String,
    pub is_uma: bool,
    pub has_dp4a: bool,
    pub has_f16: bool,
    pub has_pipe_exec_props: bool,
    pub verify_kernel: VerifyKernel,
    pub q4_verify_b16: Q4VerifyB16Variant,
    capture_lazy_pipe_stats: bool,
    pub attn_cfg: AttnQ8Config,
    pub f16_decode: bool,
    pub use_flat_gemv: bool,
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub max_compute_workgroup_count: [u32; 3],
    pub min_storage_buffer_offset_alignment: u64,
    pub non_coherent_atom_size: u64,
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    /// System-wide queue priority the driver accepted; `None` is the driver's normal priority.
    pub global_priority: Option<GlobalPriority>,
    cmd_pool: VkCommandPool,
    cmd_bufs: std::sync::Mutex<Vec<VkCommandBuffer>>,
    active_cmd_buf: std::sync::atomic::AtomicPtr<c_void>,
    active_cmd_idx: std::sync::atomic::AtomicUsize,
    device_lost: std::sync::atomic::AtomicBool,
    has_unwaited_submits: std::sync::atomic::AtomicBool,
    split_submits: std::sync::atomic::AtomicU64,
    max_submit_macs_limit: u64,
    fence: VkFence,
    desc_pool: VkDescriptorPool,
    cache_desc_pool: VkDescriptorPool,
    shared_dsls: [VkDescriptorSetLayout; 9],
    shared_layouts: [VkPipelineLayout; 9],
    shared_push_range: u32,
    desc_cache: std::sync::Mutex<DescCacheState>,
    mem_props: VkPhysicalDeviceMemoryProperties,
    profiler: Option<VkTsProfiler>,
    verify_q8_buf: VkBuf,
    verify_meta_buf: VkBuf,
    attn_scratch_buf: VkBuf,
    has_verify_quant: std::sync::atomic::AtomicBool,
    last_verify_quant: std::sync::Mutex<Option<(VkBuffer, u32, u32, u32)>>,
    #[cfg(debug_assertions)]
    sync_tracker: std::sync::Mutex<SyncRangeTracker>,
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
    dp4a_b8_pipes: std::sync::Mutex<Dp4aB8Pipelines>,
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
    destroy_instance: PfnDestroyInstance,
    destroy_device: PfnDestroyDevice,
    create_buffer: PfnCreateBuffer,
    destroy_buffer: PfnDestroyBuffer,
    get_buf_mem_reqs: PfnGetBufferMemoryRequirements,
    alloc_memory: PfnAllocateMemory,
    free_memory: PfnFreeMemory,
    bind_buf_mem: PfnBindBufferMemory,
    map_memory: PfnMapMemory,
    unmap_memory: PfnUnmapMemory,
    flush_mapped_mem: PfnFlushMappedMemoryRanges,
    invalidate_mapped_mem: PfnInvalidateMappedMemoryRanges,
    create_shader: PfnCreateShaderModule,
    destroy_shader: PfnDestroyShaderModule,
    create_dsl: PfnCreateDescriptorSetLayout,
    destroy_dsl: PfnDestroyDescriptorSetLayout,
    create_pipe_layout: PfnCreatePipelineLayout,
    destroy_pipe_layout: PfnDestroyPipelineLayout,
    create_compute_pipes: PfnCreateComputePipelines,
    destroy_pipeline: PfnDestroyPipeline,
    get_pipe_exec_props: Option<PfnGetPipelineExecutablePropertiesKHR>,
    get_pipe_exec_stats: Option<PfnGetPipelineExecutableStatisticsKHR>,
    destroy_desc_pool: PfnDestroyDescriptorPool,
    alloc_desc_sets: PfnAllocateDescriptorSets,
    free_desc_sets: PfnFreeDescriptorSets,
    reset_desc_pool: PfnResetDescriptorPool,
    update_desc_sets: PfnUpdateDescriptorSets,
    destroy_cmd_pool: PfnDestroyCommandPool,
    alloc_cmd_bufs: PfnAllocateCommandBuffers,
    reset_cmd_buf: PfnResetCommandBuffer,
    begin_cmd_buf: PfnBeginCommandBuffer,
    end_cmd_buf: PfnEndCommandBuffer,
    cmd_bind_pipeline: PfnCmdBindPipeline,
    cmd_bind_desc_sets: PfnCmdBindDescriptorSets,
    cmd_push_constants: PfnCmdPushConstants,
    cmd_dispatch: PfnCmdDispatch,
    cmd_pipeline_barrier: PfnCmdPipelineBarrier,
    cmd_copy_buffer: PfnCmdCopyBuffer,
    cmd_fill_buffer: PfnCmdFillBuffer,
    destroy_fence: PfnDestroyFence,
    wait_for_fences: PfnWaitForFences,
    reset_fences: PfnResetFences,
    queue_submit: PfnQueueSubmit,
    queue_wait_idle: PfnQueueWaitIdle,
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
    fn vk_value(self) -> u32 {
        match self {
            Self::Low => 128,
            Self::Medium => 256,
        }
    }

    /// `AEGON_VK_GLOBAL_PRIORITY=low|medium|default`. Android defaults to `low`: the
    /// phone draws its screen with the same GPU, and at normal priority a running batch (0.6 s in
    /// prefill) blocks every frame. At `low` the driver interrupts it for them.
    fn from_env() -> Result<Option<Self>, String> {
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

    fn new_inner(force_timestamps: bool, explicit_cache_path: Option<&Path>) -> Result<Self, String> {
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
            if unsafe { enum_ver(&mut v) } == VK_SUCCESS && v >= vk_make_api_version(0, 1, 3, 0) {
                vk_make_api_version(0, 1, 3, 0)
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

        // Desktop NVIDIA drivers disappear from the device list after about 10 create/destroy
        // cycles in one process, so one idle instance is kept open to keep the driver loaded.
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

        // Pick physical device: AEGON_VK_DEVICE=<index> overrides default ranking
        // (Discrete(2) > Integrated(1) > Virtual(3) > CPU(4)).
        let mut best_phys = phys_devs[0];
        let mut best_rank = 0u32;
        let mut best_type = 0u32;
        let mut best_api_ver = 0u32;
        let mut best_name = String::new();
        let mut best_props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
        if let Ok(dev_str) = std::env::var("AEGON_VK_DEVICE") {
            if let Ok(idx) = dev_str.trim().parse::<usize>() {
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
        }
        if best_rank == 0 {
            for &pd in &phys_devs {
                let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
                unsafe { get_phys_props(pd, &mut props) };
                let rank = match props.device_type {
                    2 => 40, // Discrete GPU
                    1 => 30, // Integrated GPU (Adreno, Mali, Intel/AMD iGPU)
                    3 => 20, // Virtual GPU
                    _ => 10, // CPU / Lavapipe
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

        // Parse VkPhysicalDeviceLimits from aligned limits_raw (offsets verified against vulkan_core.h).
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
        // True UMA on mobile/integrated GPUs (Adreno/Mali/iGPU: device_type == 1) or Lavapipe (4),
        // NOT discrete GPUs (device_type == 2) whose HOST_VISIBLE|DEVICE_LOCAL BAR is only 256 MB!
        let has_unified_mem = (0..mem_props.memory_type_count as usize).any(|i| {
            let f = mem_props.memory_types[i].property_flags;
            (f & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
                == (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        });
        let is_uma = best_type != 2 && has_unified_mem;

        // Query Vulkan 1.2 FP16 (shaderFloat16), Vulkan 1.3 INT8 DP4A (shaderIntegerDotProduct),
        // and optional VK_KHR_pipeline_executable_properties.
        let dp4a_env_ok = std::env::var("AEGON_VK_DP4A")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let f16_env_ok = std::env::var("AEGON_VK_F16")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let mut ext_has_pipe_exec = false;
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
        if let Ok(get_feat2) = unsafe {
            load_vk_proc::<PfnGetPhysicalDeviceFeatures2>(get_proc, instance, "vkGetPhysicalDeviceFeatures2")
        } {
            let mut head: *mut c_void = ptr::null_mut();
            if ext_has_pipe_exec {
                pep_feat.p_next = head;
                head = (&mut pep_feat as *mut VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR).cast();
            }
            if can_vk13 {
                m4_feat.p_next = head;
                head = (&mut m4_feat as *mut VkPhysicalDeviceMaintenance4Features).cast();
                dp_feat.p_next = head;
                head = (&mut dp_feat as *mut VkPhysicalDeviceShaderIntegerDotProductFeatures).cast();
            }
            if can_vk12 {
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
                if can_vk12 && f16_env_ok && f16_feat.shader_float16 != 0 {
                    has_f16 = true;
                }
                if dp4a_env_ok && can_vk13 && dp_feat.shader_integer_dot_product != 0 {
                    has_dp4a = true;
                }
                if can_vk13 && m4_feat.maintenance4 != 0 {
                    has_maintenance4 = true;
                }
                if ext_has_pipe_exec && pep_feat.pipeline_executable_info != 0 {
                    has_pipe_exec_props = true;
                }
            }
        }
        // Only pass actually enabled feature structs in VkDeviceCreateInfo.pNext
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
        let mut enabled_exts: Vec<*const c_char> = if has_pipe_exec_props {
            vec![pep_ext_name.as_ptr()]
        } else {
            Vec::new()
        };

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
                // The system may refuse it (VK_ERROR_NOT_PERMITTED); run at normal priority then.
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

        // Large transient descriptor pool for dispatch_ranges / overflow fallback (reset only when used).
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

        // Persistent descriptor cache pool keyed by (dsl, buffers), invalidated on buffer/pipeline destroy.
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

        // INT8 dot products make checking 4 tokens about half as expensive on Adreno.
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
        // Persistent on-disk VkPipelineCache so Adreno/Mali/desktop drivers skip SPIR-V recompile on reload!
        let mut cache_sig: u64 = 0xcbf29ce484222325;
        for spv in [
            SPV_Q4_GEMV, SPV_Q4_GEMV_FLAT, SPV_Q4_GEMV_F16, SPV_Q4_GEMV_GLU, SPV_Q4_GEMV_GLU_FLAT, SPV_Q4_GEMV_GLU_F16,
            SPV_Q4_GEMM, SPV_Q4_GEMM_EXACT, SPV_Q4_GEMM_F16, SPV_Q4_GEMM_DP4A, SPV_Q4_GEMM_DP4A_TILED,
            SPV_QUANT_ACT, SPV_QUANT_ACT_VERIFY, SPV_FWHT, SPV_QUANT_ACT_HAD, SPV_Q2K_GEMV, SPV_Q4K_GEMV,
            SPV_Q2G32_GEMV, SPV_Q2G32_GEMV_GLU, SPV_Q2G32_GEMM, SPV_Q2G32_GEMM_GLU,
            SPV_Q2G32_GEMM_DP4A, SPV_Q2G32_GEMM_DP4A_GLU, SPV_Q2G32_TRUNK_GEMM_DP4A, SPV_Q2G32_GEMM_DP4A_TILED,
            SPV_Q2G64_GEMV, SPV_Q2G64_GEMV_GLU, SPV_Q2G64_GEMM_DP4A, SPV_Q2G64_GEMM_DP4A_TILED,
            SPV_Q3G32_GEMV, SPV_Q3G32_GEMV_GLU, SPV_Q3G32_GEMM_DP4A, SPV_Q3G32_GEMM_DP4A_TILED,
            SPV_F32_GEMV, SPV_RMSNORM, SPV_RMSNORM_FUSE, SPV_RMSNORM_BATCH, SPV_ACT_MUL, SPV_ATTN,
            SPV_ATTN_Q8, SPV_ATTN_Q8_OLD, SPV_ATTN_Q8_COMBINE,
            SPV_DELTANET, SPV_CONV_SILU, SPV_QWEN4_CONV_SILU, SPV_QKNORM_ROPE, SPV_QKNORM_ROPE_Q8,
            SPV_HC_OPS, SPV_HC_OPS_BATCH, SPV_MOE_GATHER_Q8, SPV_KV_EXPORT_VHF, SPV_KV_IMPORT_VHF,
            spv_q4_vg, SPV_Q4_VERIFY_FLAT8, spv_q4_vg_glu,
            spv_q3_vg, spv_q3_vg_glu,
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

        // Shared descriptor set layouts & pipeline layouts for 1..=8 SSBO bindings.
        // Vulkan 1.1 guarantees maxPushConstantsSize >= 128; sharing identical set-0 DSL and
        // push-constant range makes consecutive dispatches across different pipelines skip
        // vkCmdBindDescriptorSets and share one cached VkDescriptorSet per buffer tuple.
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
                data_size: spec_u32s.len() * std::mem::size_of::<u32>(),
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
        let f16_prefill_ok = has_f16
            && std::env::var("AEGON_VK_F16_PREFILL").map(|v| v == "1").unwrap_or(false);
        // Only enable zero-LDS 8-group flat path (cols=256 PLE proj) by default;
        // full flat16 path is slower on Adreno 750's 64-wide subgroup shuffles (opt-in via AEGON_VK_FLAT_GEMV=2).
        let flat_mode: u32 = if f16_decode_ok {
            0
        } else {
            std::env::var("AEGON_VK_FLAT_GEMV")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(1)
        };
        let use_flat_gemv = flat_mode >= 2;
        let p_q4_gemv = if f16_decode_ok {
            make_pipe(SPV_Q4_GEMV_F16, 3, 32).or_else(|_| make_pipe(SPV_Q4_GEMV, 3, 32))?
        } else {
            make_pipe(SPV_Q4_GEMV, 3, 32)?
        };
        let p_q4_gemv_flat = make_pipe(SPV_Q4_GEMV_FLAT, 3, 32)?;
        let p_q4_gemv_glu = if f16_decode_ok {
            make_pipe(SPV_Q4_GEMV_GLU_F16, 3, 36).or_else(|_| make_pipe(SPV_Q4_GEMV_GLU, 3, 36))?
        } else {
            make_pipe(SPV_Q4_GEMV_GLU, 3, 36)?
        };
        let p_q4_gemv_glu_flat = make_pipe(SPV_Q4_GEMV_GLU_FLAT, 3, 36)?;
        let p_q4_gemm = make_pipe(SPV_Q4_GEMM, 3, 32)?;
        let p_q4_gemm_exact = make_pipe(SPV_Q4_GEMM_EXACT, 3, 32)?;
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
        let p_rmsnorm = make_pipe(SPV_RMSNORM, 3, 20)?;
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
        let p_qknorm_rope = make_pipe(SPV_QKNORM_ROPE, 4, 84)?;
        let p_qknorm_rope_q8 = make_pipe(SPV_QKNORM_ROPE_Q8, 4, 92)?;
        let p_hc_ops = make_pipe(SPV_HC_OPS, 1, 36)?;
        let p_hc_ops_batch = make_pipe(SPV_HC_OPS_BATCH, 2, 48)?;
        let p_rmsnorm_batch = make_pipe(SPV_RMSNORM_BATCH, 3, 24)?;
        let p_qwen4_conv_silu = make_pipe(SPV_QWEN4_CONV_SILU, 4, 36)?;
        let p_moe_gather_q8 = make_pipe(SPV_MOE_GATHER_Q8, 5, 28)?;
        let p_kv_export_vhf = make_pipe(SPV_KV_EXPORT_VHF, 2, std::mem::size_of::<KvExportVhfPush>() as u32).ok();
        let p_kv_import_vhf = make_pipe(SPV_KV_IMPORT_VHF, 2, std::mem::size_of::<KvImportVhfPush>() as u32).ok();
        let p_kv_export_q8 = make_pipe(SPV_KV_EXPORT_Q8, 2, std::mem::size_of::<KvExportQ8Push>() as u32).ok();
        let p_kv_import_q8 = make_pipe(SPV_KV_IMPORT_Q8, 2, std::mem::size_of::<KvImportQ8Push>() as u32).ok();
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
        let moe_glu_push = std::mem::size_of::<crate::ops::MoeGluPush>() as u32;
        let moe_down_push = std::mem::size_of::<crate::ops::MoeDownPush>() as u32;
        let p_moe_q4_glu = make_pipe_spec2(SPV_MOE_Q4_GLU, 4, moe_glu_push)?;
        let p_moe_q4_down = make_pipe_spec2(SPV_MOE_Q4_DOWN, 5, moe_down_push)?;
        let p_moe_q3_glu = make_pipe_spec2(SPV_MOE_Q3_GLU, 4, moe_glu_push)?;
        let p_moe_q3_down = make_pipe_spec2(SPV_MOE_Q3_DOWN, 5, moe_down_push)?;
        let p_moe_q2g32_glu = make_pipe_spec2(SPV_MOE_Q2G32_GLU, 4, moe_glu_push)?;
        let p_moe_q2g32_down = make_pipe_spec2(SPV_MOE_Q2G32_DOWN, 5, moe_down_push)?;

        // Persist updated pipeline cache binary to disk (best-effort) and release handle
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
                .unwrap_or(VK_MAX_SUBMIT_MACS),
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
            p_q4_gemm_f16,
            p_q4_gemm_dp4a,
            p_q4_gemm_dp4a_tiled,
            p_quant_act,
            p_fwht,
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
            p_kv_export_vhf,
            p_kv_import_vhf,
            p_kv_export_q8,
            p_kv_import_q8,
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
        // Split-K attention scratch: 16 splits * 8 tokens * 16 heads * (512 + 4 header) * 4B (~4.03 MiB)
        let attn_scratch_bytes = (16usize * 8 * 16 * (512 + 4) * 4)
            .min(ctx.max_storage_buffer_range as usize);
        ctx.attn_scratch_buf = ctx.alloc_buffer(attn_scratch_bytes, false)?;
        Ok(ctx)
    }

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

    fn create_compute_pipeline_spec_flags(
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

    /// Allocate a Vulkan storage buffer. Prefers UMA (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`)
    /// on integrated/mobile GPUs; on discrete GPUs uses pure `DEVICE_LOCAL` VRAM for GPU buffers
    /// and system-RAM `HOST_VISIBLE | HOST_COHERENT` for host-visible buffers (never saturating 256 MB BAR!).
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
                // On discrete GPUs, prefer HOST_VISIBLE | HOST_COHERENT | HOST_CACHED system RAM
                // (PCIe-snooped write-back RAM: 100x faster logits readback than uncached WC!).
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
        // If DEVICE_LOCAL VRAM is exhausted (e.g. shared workstation GPU), gracefully fall back to HOST_VISIBLE system RAM!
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

    /// Allocate a host-visible Vulkan staging buffer strongly preferring `HOST_CACHED` memory
    /// so CPU reads (e.g. Vulkan -> Hexagon KV handoff on Adreno) run at full cached DRAM speed
    /// instead of uncached write-combining speed. Tracks `is_coherent` so callers invalidate
    /// before CPU reads and flush after CPU writes when non-coherent.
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
            // On mobile UMA (Adreno/Mali), prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED
            // (coherent first, then non-coherent which Adreno exposes for fast CPU reads).
            find_exact(dl | hv | hc | coh, 0)
                .or_else(|| find_exact(dl | hv | hc, 0))
                .or_else(|| find_exact(hv | hc | coh, 0))
                .or_else(|| find_exact(hv | hc, 0))
                .or_else(|| find_exact(dl | hv | coh, 0))
                .or_else(|| find_exact(hv | coh, 0))
                .or_else(|| find_exact(hv, 0))
        } else {
            // On discrete GPUs, keep staging in system RAM (non-DEVICE_LOCAL) so 256 MB BAR is untouched.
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

    /// Invalidate CPU caches for a GPU-written host buffer range (no-op if `HOST_COHERENT`).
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

    /// Flush CPU writes for a host buffer range before GPU reads (no-op if `HOST_COHERENT`).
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

    /// Upload host bytes into a `DEVICE_LOCAL` buffer (zero-copy memcpy on UMA; fast staging copy on dGPU).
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

    #[inline]
    fn cur_cmd_buf(&self) -> VkCommandBuffer {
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
    fn check_not_lost(&self) -> Result<(), String> {
        if self.is_device_lost() {
            Err("Vulkan device lost (VK_ERROR_DEVICE_LOST)".into())
        } else {
            Ok(())
        }
    }

    #[inline]
    fn check_vk(&self, rc: VkResult, op: &str) -> Result<(), String> {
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

    /// Copy a sub-range from host-visible `src` to `dst` inside the active command batch.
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

    /// Zero-fill a GPU buffer (4-byte aligned size) inside the active command batch.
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

    /// Synchronously zero-fill one or more GPU buffers (used for DEVICE_LOCAL state/KV reset).
    pub fn fill_zero_sync(&self, bufs: &[(&VkBuf, usize)]) -> Result<(), String> {
        self.begin_batch()?;
        for &(b, len) in bufs {
            if len > 0 {
                self.cmd_fill_zero(b, 0, len);
            }
        }
        self.submit_and_wait()
    }

    /// Descriptor-set cache counters `(hits, misses, evictions, live_entries)`.
    pub fn desc_cache_stats(&self) -> (u64, u64, u64, usize) {
        let st = self.desc_cache.lock().unwrap();
        (st.hits, st.misses, st.evictions, st.entries.len())
    }

    fn invalidate_desc_cache_buffer(&self, buffer: VkBuffer) {
        if buffer == 0 {
            return;
        }
        let to_free: Vec<VkDescriptorSet> = {
            let mut st = self.desc_cache.lock().unwrap();
            let Some(keys) = st.buf_refs.remove(&buffer) else {
                return;
            };
            let mut freed = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(ds) = st.entries.remove(&k) {
                    freed.push(ds);
                    if st.last_desc_set == ds {
                        st.last_desc_set = 0;
                        st.last_desc_layout = 0;
                    }
                    if let Some(v) = st.dsl_refs.get_mut(&k.dsl) {
                        v.retain(|x| x != &k);
                        if v.is_empty() {
                            st.dsl_refs.remove(&k.dsl);
                        }
                    }
                    for &other_b in &k.bufs[..k.n_bufs as usize] {
                        if other_b != buffer {
                            if let Some(v) = st.buf_refs.get_mut(&other_b) {
                                v.retain(|x| x != &k);
                                if v.is_empty() {
                                    st.buf_refs.remove(&other_b);
                                }
                            }
                        }
                    }
                }
            }
            st.evictions += freed.len() as u64;
            freed
        };
        if !to_free.is_empty() {
            unsafe {
                let _ = (self.free_desc_sets)(
                    self.device,
                    self.cache_desc_pool,
                    to_free.len() as u32,
                    to_free.as_ptr(),
                );
            }
        }
    }

    fn invalidate_desc_cache_pipeline(&self, pipe: &VkPipelineObj) {
        let to_free: Vec<VkDescriptorSet> = {
            let mut st = self.desc_cache.lock().unwrap();
            if st.last_pipeline == pipe.pipeline {
                st.last_pipeline = 0;
            }
            if !pipe.owns_layout {
                return;
            }
            if st.last_desc_layout == pipe.layout {
                st.last_desc_layout = 0;
                st.last_desc_set = 0;
            }
            let Some(keys) = st.dsl_refs.remove(&pipe.dsl) else {
                return;
            };
            let mut freed = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(ds) = st.entries.remove(&k) {
                    freed.push(ds);
                    if st.last_desc_set == ds {
                        st.last_desc_set = 0;
                        st.last_desc_layout = 0;
                    }
                    for &b in &k.bufs[..k.n_bufs as usize] {
                        if let Some(v) = st.buf_refs.get_mut(&b) {
                            v.retain(|x| x != &k);
                            if v.is_empty() {
                                st.buf_refs.remove(&b);
                            }
                        }
                    }
                }
            }
            st.evictions += freed.len() as u64;
            freed
        };
        if !to_free.is_empty() {
            unsafe {
                let _ = (self.free_desc_sets)(
                    self.device,
                    self.cache_desc_pool,
                    to_free.len() as u32,
                    to_free.as_ptr(),
                );
            }
        }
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

    /// Whether both GPU KV Vhf export and import compute pipelines are available.
    #[inline]
    pub fn has_kv_vhf_pipelines(&self) -> bool {
        self.p_kv_export_vhf.is_some() && self.p_kv_import_vhf.is_some()
    }

    /// Whether both GPU KV Q8_G32 export and import compute pipelines are available.
    #[inline]
    pub fn has_kv_q8_pipelines(&self) -> bool {
        self.p_kv_export_q8.is_some() && self.p_kv_import_q8.is_some()
    }

    /// Record GPU Q8_G32 -> Hexagon Vhf FP16 export dispatch(es) for one K or V tensor,
    /// chunking `pos_count` if needed to stay within `maxComputeWorkGroupCount[0]`.
    pub fn cmd_kv_export_vhf(
        &self,
        kv_buf: &VkBuf,
        kv_byte_off: u64,
        kv_byte_range: u64,
        out_buf: &VkBuf,
        out_byte_off: u64,
        out_byte_range: u64,
        push: &KvExportVhfPush,
    ) -> Result<(), String> {
        let pipe = self
            .p_kv_export_vhf
            .as_ref()
            .ok_or_else(|| "vk_kv_export_vhf pipeline unavailable".to_string())?;
        if push.pos_count == 0 || push.n_kv == 0 || push.hd == 0 {
            return Ok(());
        }
        let words_per_row = push.hd >> 1;
        let max_wg_x = self.max_compute_workgroup_count[0].min(65535);
        let max_pos_per_dispatch = ((max_wg_x as u64 * 64) / (words_per_row as u64).max(1))
            .min(u32::MAX as u64)
            .max(1) as u32;
        let mut done = 0u32;
        while done < push.pos_count {
            let chunk = (push.pos_count - done).min(max_pos_per_dispatch);
            let mut sub = *push;
            sub.pos_start = push.pos_start + done;
            sub.pos_count = chunk;
            let total_words = (chunk as u64) * (words_per_row as u64);
            let gx = total_words.div_ceil(64) as u32;
            self.dispatch_ranges(
                pipe,
                &[
                    (kv_buf, kv_byte_off, kv_byte_range),
                    (out_buf, out_byte_off, out_byte_range),
                ],
                &sub,
                gx,
                push.n_kv,
                1,
            )?;
            done += chunk;
        }
        Ok(())
    }

    /// Record GPU Hexagon Vhf FP16 -> Q8_G32 import dispatch(es) for one K or V tensor,
    /// chunking `pos_count` if needed to stay within `maxComputeWorkGroupCount[0]`.
    pub fn cmd_kv_import_vhf(
        &self,
        in_buf: &VkBuf,
        in_byte_off: u64,
        in_byte_range: u64,
        kv_buf: &VkBuf,
        kv_byte_off: u64,
        kv_byte_range: u64,
        push: &KvImportVhfPush,
    ) -> Result<(), String> {
        let pipe = self
            .p_kv_import_vhf
            .as_ref()
            .ok_or_else(|| "vk_kv_import_vhf pipeline unavailable".to_string())?;
        if push.pos_count == 0 || push.n_kv == 0 || push.hd == 0 {
            return Ok(());
        }
        let n_blk = push.hd >> 6;
        let max_wg_x = self.max_compute_workgroup_count[0].min(65535);
        let max_pos_per_dispatch = ((max_wg_x as u64 * 2) / (n_blk as u64).max(1))
            .min(u32::MAX as u64)
            .max(1) as u32;
        let mut done = 0u32;
        while done < push.pos_count {
            let chunk = (push.pos_count - done).min(max_pos_per_dispatch);
            let mut sub = *push;
            sub.pos_start = push.pos_start + done;
            sub.pos_count = chunk;
            let total_blks = (chunk as u64) * (n_blk as u64);
            let gx = total_blks.div_ceil(2) as u32;
            self.dispatch_ranges(
                pipe,
                &[
                    (in_buf, in_byte_off, in_byte_range),
                    (kv_buf, kv_byte_off, kv_byte_range),
                ],
                &sub,
                gx,
                push.n_kv,
                1,
            )?;
            done += chunk;
        }
        Ok(())
    }

    /// Record GPU Q8_G32 slot-major -> Hexagon Q8_G32 head-major export dispatch(es) for one K or V
    /// tensor, chunking `pos_count` if needed to stay within `maxComputeWorkGroupCount[0]`.
    pub fn cmd_kv_export_q8(
        &self,
        kv_buf: &VkBuf,
        kv_byte_off: u64,
        kv_byte_range: u64,
        out_buf: &VkBuf,
        out_byte_off: u64,
        out_byte_range: u64,
        push: &KvExportQ8Push,
    ) -> Result<(), String> {
        let pipe = self
            .p_kv_export_q8
            .as_ref()
            .ok_or_else(|| "vk_kv_export_q8 pipeline unavailable".to_string())?;
        if push.pos_count == 0 || push.n_kv == 0 || push.hd == 0 {
            return Ok(());
        }
        let q8_wpr = push.hd >> 2;
        let max_wg_x = self.max_compute_workgroup_count[0].min(65535);
        let max_pos_per_dispatch = ((max_wg_x as u64 * 64) / (q8_wpr as u64).max(1))
            .min(u32::MAX as u64)
            .max(1) as u32;
        let mut done = 0u32;
        while done < push.pos_count {
            let chunk = (push.pos_count - done).min(max_pos_per_dispatch);
            let mut sub = *push;
            sub.pos_start = push.pos_start + done;
            sub.pos_count = chunk;
            let total_words = (chunk as u64) * (q8_wpr as u64);
            let gx = total_words.div_ceil(64) as u32;
            self.dispatch_ranges(
                pipe,
                &[
                    (kv_buf, kv_byte_off, kv_byte_range),
                    (out_buf, out_byte_off, out_byte_range),
                ],
                &sub,
                gx,
                push.n_kv,
                1,
            )?;
            done += chunk;
        }
        Ok(())
    }

    /// Record GPU Hexagon Q8_G32 head-major -> Q8_G32 slot-major import dispatch(es) for one K or V
    /// tensor, chunking `pos_count` if needed to stay within `maxComputeWorkGroupCount[0]`.
    pub fn cmd_kv_import_q8(
        &self,
        in_buf: &VkBuf,
        in_byte_off: u64,
        in_byte_range: u64,
        kv_buf: &VkBuf,
        kv_byte_off: u64,
        kv_byte_range: u64,
        push: &KvImportQ8Push,
    ) -> Result<(), String> {
        let pipe = self
            .p_kv_import_q8
            .as_ref()
            .ok_or_else(|| "vk_kv_import_q8 pipeline unavailable".to_string())?;
        if push.pos_count == 0 || push.n_kv == 0 || push.hd == 0 {
            return Ok(());
        }
        let q8_wpr = push.hd >> 2;
        let max_wg_x = self.max_compute_workgroup_count[0].min(65535);
        let max_pos_per_dispatch = ((max_wg_x as u64 * 64) / (q8_wpr as u64).max(1))
            .min(u32::MAX as u64)
            .max(1) as u32;
        let mut done = 0u32;
        while done < push.pos_count {
            let chunk = (push.pos_count - done).min(max_pos_per_dispatch);
            let mut sub = *push;
            sub.pos_start = push.pos_start + done;
            sub.pos_count = chunk;
            let total_words = (chunk as u64) * (q8_wpr as u64);
            let gx = total_words.div_ceil(64) as u32;
            self.dispatch_ranges(
                pipe,
                &[
                    (in_buf, in_byte_off, in_byte_range),
                    (kv_buf, kv_byte_off, kv_byte_range),
                ],
                &sub,
                gx,
                push.n_kv,
                1,
            )?;
            done += chunk;
        }
        Ok(())
    }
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

    /// Shared split-K attention scratch buffer (~4 MiB) owned by `VkContext`.
    #[inline]
    pub fn attn_scratch_buf(&self) -> &VkBuf {
        &self.attn_scratch_buf
    }

    /// Dispatch Q8_G32 attention with device policy (`AEGON_VK_ATTN`, split/head settings)
    /// and optional per-call split cap (e.g. `Some(1)` for prefill batches).
    pub fn dispatch_attn_q8(
        &self,
        q_buf: &VkBuf,
        kv_buf: &VkBuf,
        gate_buf: &VkBuf,
        out_buf: &VkBuf,
        pc: &crate::ops::AttnQ8Push,
        batch: u32,
        max_split_cap: Option<u32>,
    ) -> Result<(), String> {
        let mut cfg = self.attn_cfg;
        if let Some(cap) = max_split_cap {
            cfg.max_split = cfg.max_split.min(cap).max(1);
        }
        self.dispatch_attn_q8_with(q_buf, kv_buf, gate_buf, out_buf, pc, batch, cfg)
    }

    /// Dispatch Q8_G32 attention with an explicit `AttnQ8Config` (used by tests & benchmarks).
    pub fn dispatch_attn_q8_with(
        &self,
        q_buf: &VkBuf,
        kv_buf: &VkBuf,
        gate_buf: &VkBuf,
        out_buf: &VkBuf,
        pc: &crate::ops::AttnQ8Push,
        batch: u32,
        cfg: AttnQ8Config,
    ) -> Result<(), String> {
        if batch == 0 || pc.n_heads == 0 {
            return Ok(());
        }
        let hd_idx = attn_q8_spec_hd(pc.hd);
        if cfg.use_old || hd_idx.is_none() || pc.n_kv == 0 || (pc.n_heads % pc.n_kv) != 0 {
            return self.dispatch(
                &self.p_attn_q8_old,
                &[q_buf, kv_buf, gate_buf, out_buf],
                pc,
                pc.n_heads,
                batch,
                1,
            );
        }
        let hd_idx = hd_idx.unwrap();
        let max_split = cfg.max_split.clamp(1, 32);
        let g = pc.n_heads / pc.n_kv;
        let (gh_idx, spec_gh) = attn_q8_spec_gh(g, cfg.heads_per_wg);
        let n_hg = (g + spec_gh - 1) / spec_gh;
        let pipe = &self.p_attn_q8_new[gh_idx][hd_idx];

        let mut dispatch_s = 1u32;
        if max_split > 1 {
            let win = if pc.is_sliding == 1 { pc.kv_cap } else { pc.is_sliding };
            for tok in 0..batch {
                let p_cur = pc.start_pos + pc.seq_len - 1 + tok;
                let cur_start = if win != 0 && (p_cur + 1) > win {
                    (p_cur + 1) - win
                } else {
                    pc.start_pos
                };
                let n = (p_cur + 1) - cur_start;
                let s = attn_q8_splits(n, cfg.split_min, max_split);
                if s > dispatch_s {
                    dispatch_s = s;
                }
            }
        }

        if dispatch_s == 1 {
            let new_pc = crate::ops::AttnQ8NewPush {
                n_heads: pc.n_heads,
                n_kv: pc.n_kv,
                hd: pc.hd,
                kv_stride: pc.kv_stride,
                kv_cap: pc.kv_cap,
                is_sliding: pc.is_sliding,
                start_pos: pc.start_pos,
                seq_len: pc.seq_len,
                q_off: pc.q_off,
                k_q8_off: pc.k_q8_off,
                k_sc_off: pc.k_sc_off,
                v_q8_off: pc.v_q8_off,
                v_sc_off: pc.v_sc_off,
                gate_off: pc.gate_off,
                out_off: pc.out_off,
                scale: pc.scale,
                split_min: cfg.split_min,
                max_split,
                scratch_s_stride: 1,
                n_hg,
            };
            return self.dispatch(
                pipe,
                &[q_buf, kv_buf, kv_buf, gate_buf, out_buf, &self.attn_scratch_buf],
                &new_pc,
                pc.n_kv * n_hg,
                batch,
                1,
            );
        }

        let rec_floats = (pc.hd as usize) + 4;
        let per_tok_floats = (pc.n_heads as usize) * (dispatch_s as usize) * rec_floats;
        let scratch_floats = self.attn_scratch_buf.size / 4;
        if per_tok_floats > scratch_floats {
            return Err(format!(
                "attn_scratch_buf too small: need {} bytes for 1 token (n_heads={}, S={}, hd={}), have {} bytes",
                per_tok_floats * 4,
                pc.n_heads,
                dispatch_s,
                pc.hd,
                self.attn_scratch_buf.size
            ));
        }
        let max_sub_b = (scratch_floats / per_tok_floats).min(batch as usize) as u32;
        let q_tok_f32 = pc.n_heads * pc.hd;
        let win = if pc.is_sliding == 1 { pc.kv_cap } else { pc.is_sliding };
        let mut tok_off = 0u32;
        while tok_off < batch {
            if tok_off > 0 {
                self.barrier();
            }
            let sub_b = (batch - tok_off).min(max_sub_b);
            let sub_seq_len = pc.seq_len + tok_off;
            let sub_q_off = pc.q_off + tok_off * q_tok_f32;
            let sub_out_off = pc.out_off + tok_off * q_tok_f32;
            let sub_gate_off = if pc.gate_off != u32::MAX {
                pc.gate_off + tok_off * q_tok_f32
            } else {
                u32::MAX
            };
            let mut sub_s = 1u32;
            for t in 0..sub_b {
                let p_cur = pc.start_pos + sub_seq_len - 1 + t;
                let cur_start = if win != 0 && (p_cur + 1) > win {
                    (p_cur + 1) - win
                } else {
                    pc.start_pos
                };
                let n = (p_cur + 1) - cur_start;
                let s = attn_q8_splits(n, cfg.split_min, max_split);
                if s > sub_s {
                    sub_s = s;
                }
            }
            let new_pc = crate::ops::AttnQ8NewPush {
                n_heads: pc.n_heads,
                n_kv: pc.n_kv,
                hd: pc.hd,
                kv_stride: pc.kv_stride,
                kv_cap: pc.kv_cap,
                is_sliding: pc.is_sliding,
                start_pos: pc.start_pos,
                seq_len: sub_seq_len,
                q_off: sub_q_off,
                k_q8_off: pc.k_q8_off,
                k_sc_off: pc.k_sc_off,
                v_q8_off: pc.v_q8_off,
                v_sc_off: pc.v_sc_off,
                gate_off: sub_gate_off,
                out_off: sub_out_off,
                scale: pc.scale,
                split_min: cfg.split_min,
                max_split,
                scratch_s_stride: sub_s,
                n_hg,
            };
            self.dispatch(
                pipe,
                &[q_buf, kv_buf, kv_buf, gate_buf, out_buf, &self.attn_scratch_buf],
                &new_pc,
                pc.n_kv * n_hg,
                sub_b,
                sub_s,
            )?;
            if sub_s > 1 {
                self.barrier();
                let comb_pc = crate::ops::AttnQ8CombinePush {
                    n_heads: pc.n_heads,
                    hd: pc.hd,
                    kv_cap: pc.kv_cap,
                    is_sliding: pc.is_sliding,
                    start_pos: pc.start_pos,
                    seq_len: sub_seq_len,
                    gate_off: sub_gate_off,
                    out_off: sub_out_off,
                    split_min: cfg.split_min,
                    max_split,
                    scratch_s_stride: sub_s,
                };
                self.dispatch(
                    &self.p_attn_q8_combine,
                    &[&self.attn_scratch_buf, gate_buf, out_buf],
                    &comb_pc,
                    pc.n_heads,
                    sub_b,
                    1,
                )?;
            }
            tok_off += sub_b;
        }
        Ok(())
    }

    /// Dispatch GPU softcap (`tanh(clamp(v * inv_cap, -20, 20)) * cap`), in-place or out-of-place.
    pub fn cmd_softcap(
        &self,
        in_buf: &VkBuf,
        out_buf: &VkBuf,
        in_off: u32,
        out_off: u32,
        count: u32,
        cap: f32,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
        self.dispatch(
            &self.p_softcap,
            &[in_buf, out_buf],
            &crate::ops::SoftcapPush { count, in_off, out_off, cap, inv_cap },
            (count + 255) / 256,
            1,
            1,
        )
    }

    /// Dispatch 2-stage GPU ArgMax with exact first-index-wins tie-breaking and optional softcapping.
    /// `part_val_buf` and `part_idx_buf` must hold at least `batch * 256` floats/u32s.
    /// Writes `batch` winning u32 token IDs to `out_ids_buf[out_u32_off .. out_u32_off + batch]`.
    pub fn cmd_argmax(
        &self,
        logits_buf: &VkBuf,
        part_val_buf: &VkBuf,
        part_idx_buf: &VkBuf,
        out_ids_buf: &VkBuf,
        in_off: u32,
        vocab_size: u32,
        row_stride: u32,
        batch: u32,
        out_u32_off: u32,
        cap: f32,
    ) -> Result<(), String> {
        let num_blocks = ((vocab_size + 255) / 256).clamp(1, 256);
        let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
        self.dispatch(
            &self.p_argmax_s1,
            &[logits_buf, part_val_buf, part_idx_buf],
            &crate::ops::ArgmaxS1Push {
                vocab_size,
                in_off,
                row_stride,
                num_blocks,
                cap,
                inv_cap,
            },
            num_blocks,
            batch,
            1,
        )?;
        self.barrier();
        self.dispatch(
            &self.p_argmax_s2,
            &[part_val_buf, part_idx_buf, out_ids_buf],
            &crate::ops::ArgmaxS2Push { num_blocks, out_u32_off },
            1,
            batch,
            1,
        )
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

    fn barrier_raw(&self) {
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

    /// Debug-only tracker counts `(dispatches_checked, transfers_checked)`. Always `(0, 0)` in release.
    pub fn debug_sync_stats(&self) -> (u64, u64) {
        #[cfg(debug_assertions)]
        {
            let st = self.sync_tracker.lock().unwrap();
            (st.dispatches_checked, st.transfers_checked)
        }
        #[cfg(not(debug_assertions))]
        {
            (0, 0)
        }
    }

    #[cfg(debug_assertions)]
    fn debug_track_dispatch_ranges(&self, pipe: &VkPipelineObj, bufs: &[(&VkBuf, u64, u64)]) {
        let eff_len = |b: &VkBuf, off: u64, rng: u64| -> u64 {
            if rng == VK_WHOLE_SIZE {
                (b.size as u64).saturating_sub(off)
            } else {
                rng
            }
        };
        if self.p_kv_export_vhf.is_some_and(|p| p.pipeline == pipe.pipeline) && bufs.len() >= 2 {
            let (kv, ko, kr) = bufs[0];
            let (out, oo, or_) = bufs[1];
            self.sync_tracker.lock().unwrap().record_op(
                "kv_export_vhf",
                SyncStage::Compute,
                &[(kv.buffer, kv.size as u64, ko, eff_len(kv, ko, kr), None)],
                &[(out.buffer, out.size as u64, oo, eff_len(out, oo, or_), None)],
            );
        } else if self.p_kv_import_vhf.is_some_and(|p| p.pipeline == pipe.pipeline) && bufs.len() >= 2 {
            let (inp, io, ir) = bufs[0];
            let (kv, ko, kr) = bufs[1];
            self.sync_tracker.lock().unwrap().record_op(
                "kv_import_vhf",
                SyncStage::Compute,
                &[(inp.buffer, inp.size as u64, io, eff_len(inp, io, ir), None)],
                &[(kv.buffer, kv.size as u64, ko, eff_len(kv, ko, kr), None)],
            );
        } else if self.p_kv_export_q8.is_some_and(|p| p.pipeline == pipe.pipeline) && bufs.len() >= 2 {
            let (kv, ko, kr) = bufs[0];
            let (out, oo, or_) = bufs[1];
            self.sync_tracker.lock().unwrap().record_op(
                "kv_export_q8",
                SyncStage::Compute,
                &[(kv.buffer, kv.size as u64, ko, eff_len(kv, ko, kr), None)],
                &[(out.buffer, out.size as u64, oo, eff_len(out, oo, or_), None)],
            );
        } else if self.p_kv_import_q8.is_some_and(|p| p.pipeline == pipe.pipeline) && bufs.len() >= 2 {
            let (inp, io, ir) = bufs[0];
            let (kv, ko, kr) = bufs[1];
            self.sync_tracker.lock().unwrap().record_op(
                "kv_import_q8",
                SyncStage::Compute,
                &[(inp.buffer, inp.size as u64, io, eff_len(inp, io, ir), None)],
                &[(kv.buffer, kv.size as u64, ko, eff_len(kv, ko, kr), None)],
            );
        }
    }

    #[cfg(debug_assertions)]
    fn debug_track_dispatch<T>(
        &self,
        pipe: &VkPipelineObj,
        bufs: &[&VkBuf],
        push: &T,
        gx: u32,
        gy: u32,
        _gz: u32,
    ) {
        type Rec = (VkBuffer, u64, u64, u64, Option<(u32, u32)>);
        let read_push = |p: &T| -> Option<&[u8]> {
            Some(unsafe {
                std::slice::from_raw_parts((p as *const T).cast::<u8>(), std::mem::size_of::<T>())
            })
        };
        let as_struct = |bytes: &[u8]| -> Option<*const u8> { Some(bytes.as_ptr()) };
        let _ = as_struct;
        let bytes = read_push(push).unwrap();
        let cast_push = |sz: usize| -> bool { bytes.len() == sz };

        let b_rec = |b: &VkBuf, start: u64, len: u64, part: Option<(u32, u32)>| -> Rec {
            (b.buffer, b.size as u64, start, len, part)
        };
        let push_y_rows = |dst: &mut Vec<Rec>,
                           y_buf: &VkBuf,
                           y_f32_off: u32,
                           rows: u32,
                           batch: u32,
                           y_row_stride: u32| {
            if batch == 0 || rows == 0 {
                return;
            }
            if batch == 1 || y_row_stride == rows {
                dst.push(b_rec(
                    y_buf,
                    y_f32_off as u64 * 4,
                    batch as u64 * rows as u64 * 4,
                    None,
                ));
            } else {
                for t in 0..batch as u64 {
                    dst.push(b_rec(
                        y_buf,
                        (y_f32_off as u64 + t * y_row_stride as u64) * 4,
                        rows as u64 * 4,
                        None,
                    ));
                }
            }
        };

        let p = pipe.pipeline;
        let mut r: Vec<Rec> = Vec::new();
        let mut w: Vec<Rec> = Vec::new();
        let op: &'static str;

        let is_opt = |o: &Option<VkPipelineObj>| o.is_some_and(|x| x.pipeline == p);
        let in_arr5 = |a: &[VkPipelineObj; 5]| a.iter().any(|x| x.pipeline == p);
        let in_arr2 = |a: &[VkPipelineObj; 2]| a.iter().any(|x| x.pipeline == p);
        let in_attn_new = self
            .p_attn_q8_new
            .iter()
            .any(|row| row.iter().any(|x| x.pipeline == p));
        let b8_kind = {
            let g = self.dp4a_b8_pipes.lock().unwrap();
            let has = |slice: &[Option<VkPipelineObj>]| slice.iter().any(|o| o.is_some_and(|x| x.pipeline == p));
            if has(&g.q4_gemm) || has(&g.q4_lane_gemm) {
                1u8
            } else if has(&g.q4_glu) || has(&g.q4_lane_glu) {
                2u8
            } else if has(&g.q3_gemm) {
                3u8
            } else if has(&g.q3_glu) {
                4u8
            } else {
                0u8
            }
        };

        if p == self.p_rmsnorm.pipeline && cast_push(std::mem::size_of::<crate::ops::RmsNormPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::RmsNormPush) };
            op = "rmsnorm";
            let n = gx as u64 * pc.group_size as u64 * 4;
            r.push(b_rec(bufs[0], pc.x_off as u64 * 4, n, None));
            if pc.w_off != u32::MAX {
                if (pc.w_off & 0x8000_0000) != 0 {
                    r.push(b_rec(bufs[1], (pc.w_off & 0x7FFF_FFFF) as u64 * 4, pc.group_size as u64 * 4, None));
                } else {
                    r.push(b_rec(bufs[1], pc.w_off as u64 * 4, n, None));
                }
            }
            w.push(b_rec(bufs[2], pc.y_off as u64 * 4, n, None));
        } else if p == self.p_rmsnorm_fuse.pipeline && cast_push(std::mem::size_of::<crate::ops::RmsNormFusePush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::RmsNormFusePush) };
            op = "rmsnorm_fuse";
            let n = gx as u64 * pc.group_size as u64 * 4;
            r.push(b_rec(bufs[0], pc.x_off as u64 * 4, n, None));
            r.push(b_rec(bufs[0], pc.h_off as u64 * 4, n, None));
            w.push(b_rec(bufs[0], pc.h_off as u64 * 4, n, None));
            if pc.w1_off != u32::MAX {
                r.push(b_rec(bufs[1], pc.w1_off as u64 * 4, pc.group_size as u64 * 4, None));
            }
            if pc.w2_off != u32::MAX {
                r.push(b_rec(bufs[2], pc.w2_off as u64 * 4, pc.group_size as u64 * 4, None));
                w.push(b_rec(bufs[0], pc.y_off as u64 * 4, n, None));
            }
        } else if p == self.p_f32_gemv.pipeline && cast_push(std::mem::size_of::<crate::ops::F32GemvPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::F32GemvPush) };
            op = "f32_gemv";
            r.push(b_rec(bufs[0], pc.w_vec4_off as u64 * 16, pc.rows as u64 * pc.cols as u64 * 4, None));
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, gy as u64 * pc.cols as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, gy as u64 * pc.rows as u64 * 4, None));
        } else if p == self.p_act_mul.pipeline && cast_push(std::mem::size_of::<crate::ops::ActMulPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ActMulPush) };
            op = "act_mul";
            let n = gy as u64 * pc.count as u64 * 4;
            r.push(b_rec(bufs[0], pc.a_off as u64 * 4, n, None));
            if pc.mode <= 2 {
                let bs = if pc.b_stride != 0 { pc.b_stride } else { pc.count } as u64;
                if bs == pc.count as u64 || gy <= 1 {
                    r.push(b_rec(bufs[1], pc.b_off as u64 * 4, n, None));
                } else {
                    for t in 0..gy as u64 {
                        r.push(b_rec(bufs[1], (pc.b_off as u64 + t * bs) * 4, pc.count as u64 * 4, None));
                    }
                }
            }
            w.push(b_rec(bufs[2], pc.d_off as u64 * 4, n, None));
        } else if (p == self.p_quant_act.pipeline || p == self.p_quant_act_verify.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::QuantActPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::QuantActPush) };
            op = if p == self.p_quant_act.pipeline { "quant_act" } else { "quant_act_verify" };
            let g = pc.total_groups as u64;
            r.push(b_rec(bufs[0], pc.x_vec4_off as u64 * 16, g * 32 * 4, None));
            w.push(b_rec(bufs[1], pc.q_word_off as u64 * 4, g * 32, None));
            w.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, g * 8, None));
        } else if p == self.p_fwht.pipeline && cast_push(std::mem::size_of::<crate::ops::FwhtPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::FwhtPush) };
            op = "fwht";
            let n = ((pc.total_blocks as u64) << pc.had_log2) * 4;
            r.push(b_rec(bufs[0], pc.x_f32_off as u64 * 4, n, None));
            w.push(b_rec(bufs[1], pc.y_f32_off as u64 * 4, n, None));
        } else if p == self.p_quant_act_had.pipeline && cast_push(std::mem::size_of::<crate::ops::QuantActHadPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::QuantActHadPush) };
            op = "quant_act_had";
            let elems = (pc.total_blocks as u64) << pc.had_log2;
            let groups = elems >> 5;
            r.push(b_rec(bufs[0], pc.x_f32_off as u64 * 4, elems * 4, None));
            w.push(b_rec(bufs[1], pc.q_word_off as u64 * 4, groups * 32, None));
            w.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, groups * 8, None));
        } else if (is_opt(&self.p_q4_gemm_dp4a)
            || is_opt(&self.p_q4_gemm_dp4a_tiled)
            || is_opt(&self.p_q2g32_trunk_gemm_dp4a)
            || is_opt(&self.p_q2g32_gemm_dp4a_tiled)
            || is_opt(&self.p_q2g64_gemm_dp4a)
            || is_opt(&self.p_q2g64_gemm_dp4a_tiled))
            && cast_push(std::mem::size_of::<crate::ops::Q4GemmDp4aPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q4GemmDp4aPush) };
            op = "gemm_dp4a";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if (is_opt(&self.p_q3g32_gemm_dp4a) || is_opt(&self.p_q3g32_gemm_dp4a_tiled))
            && cast_push(std::mem::size_of::<Q3g32GemmDp4aPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const Q3g32GemmDp4aPush) };
            op = "q3_gemm_dp4a";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if (p == self.p_q4_gemm.pipeline
            || p == self.p_q4_gemm_exact.pipeline
            || is_opt(&self.p_q4_gemm_f16)
            || p == self.p_q2g32_gemm.pipeline
            || p == self.p_q2g64_moe_gemm.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::Q4GemmPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q4GemmPush) };
            op = "gemm_f32";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64 * 4, None));
            push_y_rows(&mut w, bufs[2], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if p == self.p_q3g32_moe_gemm.pipeline
            && cast_push(std::mem::size_of::<crate::ops::Q3g32GemmPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q3g32GemmPush) };
            op = "q3_moe_gemm_f32";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64 * 4, None));
            push_y_rows(&mut w, bufs[2], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if (p == self.p_q4_gemv.pipeline
            || p == self.p_q4_gemv_flat.pipeline
            || p == self.p_q2g32_gemv.pipeline
            || p == self.p_q2g64_gemv.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::Q4GemvPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q4GemvPush) };
            op = "gemv";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.cols as u64 * 4, None));
            if pc.add_to_y != 0 {
                r.push(b_rec(bufs[2], pc.add_to_y as u64 * 4, pc.rows as u64 * 4, None));
            }
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, pc.rows as u64 * 4, None));
        } else if p == self.p_q3g32_gemv.pipeline && cast_push(std::mem::size_of::<Q3g32GemvPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const Q3g32GemvPush) };
            op = "q3_gemv";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.cols as u64 * 4, None));
            if pc.add_to_y != 0 {
                r.push(b_rec(bufs[2], pc.add_to_y as u64 * 4, pc.rows as u64 * 4, None));
            }
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, pc.rows as u64 * 4, None));
        } else if (p == self.p_q4_gemv_glu.pipeline
            || p == self.p_q4_gemv_glu_flat.pipeline
            || p == self.p_q2g32_gemv_glu.pipeline
            || p == self.p_q2g64_gemv_glu.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::Q4GemvGluPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q4GemvGluPush) };
            op = "gemv_glu";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.cols as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, pc.rows as u64 * 4, None));
        } else if p == self.p_q3g32_gemv_glu.pipeline && cast_push(std::mem::size_of::<Q3g32GemvGluPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const Q3g32GemvGluPush) };
            op = "q3_gemv_glu";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.cols as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, pc.rows as u64 * 4, None));
        } else if ((in_arr5(&self.p_q4_verify_gemm) && self.verify_kernel == VerifyKernel::Dp4a) || b8_kind == 1)
            && cast_push(std::mem::size_of::<crate::ops::VerifyDp4aPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::VerifyDp4aPush) };
            op = "q4_verify_dp4a";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            if pc.ple_off != 0 {
                push_y_rows(&mut r, bufs[3], pc.ple_off, pc.rows, pc.batch, pc.ple_stride);
            }
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if ((in_arr5(&self.p_q3g32_verify_gemm) && self.verify_kernel == VerifyKernel::Dp4a) || b8_kind == 3)
            && cast_push(std::mem::size_of::<crate::ops::Q3VerifyDp4aPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q3VerifyDp4aPush) };
            op = "q3_verify_dp4a";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            if pc.ple_off != 0 {
                push_y_rows(&mut r, bufs[3], pc.ple_off, pc.rows, pc.batch, pc.ple_stride);
            }
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if ((in_arr5(&self.p_q4_verify_gemm_glu) && self.verify_kernel == VerifyKernel::Dp4a) || b8_kind == 2)
            && cast_push(std::mem::size_of::<crate::ops::VerifyDp4aGluPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::VerifyDp4aGluPush) };
            op = "q4_verify_dp4a_glu";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if ((in_arr5(&self.p_q3g32_verify_gemm_glu) && self.verify_kernel == VerifyKernel::Dp4a) || b8_kind == 4)
            && cast_push(std::mem::size_of::<crate::ops::Q3VerifyDp4aGluPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q3VerifyDp4aGluPush) };
            op = "q3_verify_dp4a_glu";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if ((in_arr5(&self.p_q4_verify_gemm) && self.verify_kernel == VerifyKernel::Cur)
            || in_arr5(&self.p_q4_verify_flat8)
            || p == self.p_q2g32_verify_gemm.pipeline
            || p == self.p_q2g64_verify_gemm.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::VerifyGemmPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::VerifyGemmPush) };
            op = "verify_gemm";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64 * 4, None));
            if pc.ple_off != 0 {
                push_y_rows(&mut r, bufs[2], pc.ple_off, pc.rows, pc.batch, pc.ple_stride);
            }
            push_y_rows(&mut w, bufs[2], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if ((in_arr5(&self.p_q4_verify_gemm_glu) && self.verify_kernel == VerifyKernel::Cur)
            || p == self.p_q2g32_verify_gemm_glu.pipeline
            || p == self.p_q2g64_verify_gemm_glu.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::VerifyGemmGluPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::VerifyGemmGluPush) };
            op = "verify_gemm_glu";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64 * 4, None));
            push_y_rows(&mut w, bufs[2], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if p == self.p_qknorm_rope_q8.pipeline && cast_push(std::mem::size_of::<crate::ops::QkNormRopeQ8Push>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::QkNormRopeQ8Push) };
            op = "qknorm_rope_q8";
            let b = gy as u64;
            let q_dim = pc.n_heads as u64 * pc.hd as u64;
            let q_in_mult = if pc.gate_out_off != u32::MAX { 2 } else { 1 };
            r.push(b_rec(bufs[0], pc.q_in_off as u64 * 4, b * q_dim * q_in_mult * 4, None));
            r.push(b_rec(bufs[0], pc.k_in_off as u64 * 4, b * pc.kv_stride as u64 * 4, None));
            r.push(b_rec(bufs[0], pc.v_in_off as u64 * 4, b * pc.kv_stride as u64 * 4, None));
            if (pc.pos & 0x8000_0000) != 0 {
                r.push(b_rec(bufs[0], (pc.pos & 0x7FFF_FFFF) as u64 * 4, (2 + 3 * b) * 4, None));
            }
            w.push(b_rec(bufs[2], pc.q_out_off as u64 * 4, b * q_dim * 4, None));
            if pc.gate_out_off != u32::MAX {
                w.push(b_rec(bufs[2], pc.gate_out_off as u64 * 4, b * q_dim * 4, None));
            }
            let kv_cap = (pc.norm_v >> 1) as u64;
            let q8_row_b = pc.kv_stride as u64;
            let sc_row_b = (pc.kv_stride as u64 / 64) * 4;
            if kv_cap == 0 {
                let s0 = pc.kv_slot as u64;
                w.push(b_rec(bufs[3], pc.kv_k_q8_off as u64 * 4 + s0 * q8_row_b, b * q8_row_b, None));
                w.push(b_rec(bufs[3], pc.kv_k_sc_off as u64 * 4 + s0 * sc_row_b, b * sc_row_b, None));
                w.push(b_rec(bufs[3], pc.kv_v_q8_off as u64 * 4 + s0 * q8_row_b, b * q8_row_b, None));
                w.push(b_rec(bufs[3], pc.kv_v_sc_off as u64 * 4 + s0 * sc_row_b, b * sc_row_b, None));
            } else {
                w.push(b_rec(bufs[3], 0, bufs[3].size as u64, None));
            }
        } else if in_attn_new && cast_push(std::mem::size_of::<crate::ops::AttnQ8NewPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::AttnQ8NewPush) };
            op = "attn_q8_new";
            let b = gy as u64;
            let q_dim = pc.n_heads as u64 * pc.hd as u64;
            r.push(b_rec(bufs[0], pc.q_off as u64 * 4, b * q_dim * 4, None));
            r.push(b_rec(bufs[1], 0, bufs[1].size as u64, None));
            if pc.gate_off != u32::MAX && pc.scratch_s_stride == 1 {
                r.push(b_rec(bufs[3], pc.gate_off as u64 * 4, b * q_dim * 4, None));
            }
            if pc.scratch_s_stride == 1 {
                w.push(b_rec(bufs[4], pc.out_off as u64 * 4, b * q_dim * 4, None));
            } else {
                let rec_b = (pc.hd as u64 + 4) * 4;
                w.push(b_rec(bufs[5], 0, b * pc.n_heads as u64 * pc.scratch_s_stride as u64 * rec_b, None));
                // Some tokens in a mixed batch may have S==1 and write out_buf directly
                w.push(b_rec(bufs[4], pc.out_off as u64 * 4, b * q_dim * 4, None));
            }
        } else if p == self.p_attn_q8_combine.pipeline && cast_push(std::mem::size_of::<crate::ops::AttnQ8CombinePush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::AttnQ8CombinePush) };
            op = "attn_q8_combine";
            let b = gy as u64;
            let q_dim = pc.n_heads as u64 * pc.hd as u64;
            let rec_b = (pc.hd as u64 + 4) * 4;
            r.push(b_rec(bufs[0], 0, b * pc.n_heads as u64 * pc.scratch_s_stride as u64 * rec_b, None));
            if pc.gate_off != u32::MAX {
                r.push(b_rec(bufs[1], pc.gate_off as u64 * 4, b * q_dim * 4, None));
            }
            w.push(b_rec(bufs[2], pc.out_off as u64 * 4, b * q_dim * 4, None));
        } else if p == self.p_head_gate.pipeline && cast_push(std::mem::size_of::<crate::ops::HeadGatePush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::HeadGatePush) };
            op = "head_gate";
            let b = gy as u64;
            r.push(b_rec(bufs[0], pc.gate_off as u64 * 4, b * pc.n_heads as u64 * 4, None));
            let out_b = b * pc.n_heads as u64 * pc.hd as u64 * 4;
            r.push(b_rec(bufs[1], pc.out_off as u64 * 4, out_b, None));
            w.push(b_rec(bufs[1], pc.out_off as u64 * 4, out_b, None));
        } else if p == self.p_shortconv.pipeline && cast_push(std::mem::size_of::<crate::ops::ShortConvPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ShortConvPush) };
            op = "shortconv";
            let hl = pc.kernel.saturating_sub(1) as u64;
            let hs = pc.hs as u64;
            let b = pc.batch as u64;
            let hist_b = hl * hs * 4;
            r.push(b_rec(bufs[2], pc.hist_off as u64 * 4, hist_b, None));
            w.push(b_rec(bufs[2], pc.hist_off as u64 * 4, hist_b, None));
            if (pc.flags & 2) != 0 {
                r.push(b_rec(bufs[0], pc.in_off as u64 * 4, b * hs * 4, None));
            } else {
                r.push(b_rec(bufs[0], pc.in_off as u64 * 4, b * 3 * hs * 4, None));
                r.push(b_rec(bufs[1], pc.w_off as u64 * 4, hs * pc.kernel as u64 * 4, None));
                w.push(b_rec(bufs[3], pc.out_off as u64 * 4, b * hs * 4, None));
                if pc.u_save_off != u32::MAX {
                    w.push(b_rec(bufs[3], pc.u_save_off as u64 * 4, b * hs * 4, None));
                }
                if (pc.flags & 1) != 0 {
                    w.push(b_rec(bufs[4], pc.hist_off as u64 * 4, hist_b, None));
                }
            }
        } else if p == self.p_conv_silu.pipeline && cast_push(std::mem::size_of::<crate::ops::ConvSiluPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ConvSiluPush) };
            op = "conv_silu";
            let d = pc.qkv_dim as u64;
            let b = pc.batch as u64;
            r.push(b_rec(bufs[0], pc.in_off as u64 * 4, b * d * 4, None));
            r.push(b_rec(bufs[2], pc.hist_off as u64 * 4, 3 * d * 4, None));
            w.push(b_rec(bufs[2], pc.hist_off as u64 * 4, 3 * d * 4, None));
            w.push(b_rec(bufs[3], pc.out_off as u64 * 4, b * d * 4, None));
        } else if p == self.p_conv_silu_verify.pipeline && cast_push(std::mem::size_of::<crate::ops::ConvSiluVerifyPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ConvSiluVerifyPush) };
            op = "conv_silu_verify";
            let d = pc.qkv_dim as u64;
            let b = pc.batch as u64;
            r.push(b_rec(bufs[0], pc.in_off as u64 * 4, b * d * 4, None));
            r.push(b_rec(bufs[2], pc.hist_off as u64 * 4, 3 * d * 4, None));
            w.push(b_rec(bufs[2], pc.hist_off as u64 * 4, 3 * d * 4, None));
            w.push(b_rec(bufs[3], pc.out_off as u64 * 4, b * d * 4, None));
            if pc.save_snap != 0 {
                w.push(b_rec(bufs[4], pc.hist_off as u64 * 4, 3 * d * 4, None));
            }
        } else if p == self.p_deltanet.pipeline && cast_push(std::mem::size_of::<crate::ops::DeltaNetPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::DeltaNetPush) };
            op = "deltanet";
            let b = pc.batch as u64;
            let s_b = pc.n_vh as u64 * pc.d_k as u64 * pc.d_v as u64 * 4;
            r.push(b_rec(bufs[0], pc.q_off as u64 * 4, b * pc.qkv_stride as u64 * 4, None));
            r.push(b_rec(bufs[0], pc.z_off as u64 * 4, b * pc.z_stride as u64 * 4, None));
            r.push(b_rec(bufs[0], pc.alpha_off as u64 * 4, b * pc.ab_stride as u64 * 4, None));
            r.push(b_rec(bufs[0], pc.beta_off as u64 * 4, b * pc.ab_stride as u64 * 4, None));
            r.push(b_rec(bufs[2], pc.state_s_off as u64 * 4, s_b, None));
            w.push(b_rec(bufs[2], pc.state_s_off as u64 * 4, s_b, None));
            w.push(b_rec(bufs[3], pc.y_off as u64 * 4, b * pc.z_stride as u64 * 4, None));
        } else if p == self.p_deltanet_verify.pipeline && cast_push(std::mem::size_of::<crate::ops::DeltaNetVerifyPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::DeltaNetVerifyPush) };
            op = "deltanet_verify";
            let b = pc.batch as u64;
            let s_b = pc.n_vh as u64 * pc.d_k as u64 * pc.d_v as u64 * 4;
            let skip_y = (pc.flags & 2) != 0;
            r.push(b_rec(bufs[0], pc.q_off as u64 * 4, b * pc.qkv_stride as u64 * 4, None));
            if !skip_y {
                r.push(b_rec(bufs[0], pc.z_off as u64 * 4, b * pc.z_stride as u64 * 4, None));
            }
            r.push(b_rec(bufs[0], pc.alpha_off as u64 * 4, b * pc.ab_stride as u64 * 4, None));
            r.push(b_rec(bufs[0], pc.beta_off as u64 * 4, b * pc.ab_stride as u64 * 4, None));
            r.push(b_rec(bufs[2], pc.state_s_off as u64 * 4, s_b, None));
            w.push(b_rec(bufs[2], pc.state_s_off as u64 * 4, s_b, None));
            if !skip_y {
                w.push(b_rec(bufs[3], pc.y_off as u64 * 4, b * pc.z_stride as u64 * 4, None));
            }
            if (pc.flags & 1) != 0 {
                w.push(b_rec(bufs[4], pc.state_s_off as u64 * 4, s_b, None));
            }
        } else if p == self.p_moe_topk.pipeline && cast_push(std::mem::size_of::<crate::ops::MoeTopkPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::MoeTopkPush) };
            op = "moe_topk";
            let b = gx as u64;
            r.push(b_rec(bufs[0], pc.logits_off as u64 * 4, b * pc.num_experts as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.ids_off as u64 * 4, b * pc.top_k as u64 * 4, None));
            w.push(b_rec(bufs[3], pc.weights_off as u64 * 4, b * pc.top_k as u64 * 4, None));
        } else if p == self.p_moe_group.pipeline && cast_push(std::mem::size_of::<crate::ops::MoeGroupPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::MoeGroupPush) };
            op = "moe_group";
            r.push(b_rec(bufs[0], pc.ids_off as u64 * 4, pc.batch as u64 * pc.top_k as u64 * 4, None));
            w.push(b_rec(bufs[1], pc.counts_off as u64 * 4, pc.num_experts as u64 * 4, None));
            w.push(b_rec(bufs[1], pc.slots_off as u64 * 4, pc.num_experts as u64 * pc.batch as u64 * 4, None));
        } else if p == self.p_moe_reduce.pipeline && cast_push(std::mem::size_of::<crate::ops::MoeReducePush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::MoeReducePush) };
            op = "moe_reduce";
            let b = pc.batch as u64;
            r.push(b_rec(bufs[0], pc.moe_out_off as u64 * 4, b * pc.top_k as u64 * pc.hs as u64 * 4, None));
            if pc.shared_off != u32::MAX {
                r.push(b_rec(bufs[1], pc.shared_off as u64 * 4, b * pc.hs as u64 * 4, None));
            }
            w.push(b_rec(bufs[1], pc.dst_off as u64 * 4, b * pc.hs as u64 * 4, None));
        } else if (in_arr2(&self.p_moe_q4_glu) || in_arr2(&self.p_moe_q3_glu) || in_arr2(&self.p_moe_q2g32_glu))
            && cast_push(std::mem::size_of::<crate::ops::MoeGluPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::MoeGluPush) };
            op = "moe_glu";
            let b = pc.batch as u64;
            let part = Some((pc.e_start, pc.e_end));
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, b * pc.cols as u64 * 4, None));
            r.push(b_rec(bufs[3], pc.route_ids_off as u64 * 4, b * pc.top_k as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, b * pc.top_k as u64 * pc.rows as u64 * 4, part));
        } else if (in_arr2(&self.p_moe_q4_down) || in_arr2(&self.p_moe_q3_down) || in_arr2(&self.p_moe_q2g32_down))
            && cast_push(std::mem::size_of::<crate::ops::MoeDownPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::MoeDownPush) };
            op = "moe_down";
            let b = pc.batch as u64;
            let part = Some((pc.e_start, pc.e_end));
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, b * pc.top_k as u64 * pc.cols as u64 * 4, None));
            r.push(b_rec(bufs[3], pc.route_ids_off as u64 * 4, b * pc.top_k as u64 * 4, None));
            r.push(b_rec(bufs[4], pc.route_w_off as u64 * 4, b * pc.top_k as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, b * pc.top_k as u64 * pc.rows as u64 * 4, part));
        } else if p == self.p_argmax_s1.pipeline && cast_push(std::mem::size_of::<crate::ops::ArgmaxS1Push>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ArgmaxS1Push) };
            op = "argmax_s1";
            push_y_rows(&mut r, bufs[0], pc.in_off, pc.vocab_size, gy, pc.row_stride);
            w.push(b_rec(bufs[1], 0, gy as u64 * pc.num_blocks as u64 * 4, None));
            w.push(b_rec(bufs[2], 0, gy as u64 * pc.num_blocks as u64 * 4, None));
        } else if p == self.p_argmax_s2.pipeline && cast_push(std::mem::size_of::<crate::ops::ArgmaxS2Push>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ArgmaxS2Push) };
            op = "argmax_s2";
            r.push(b_rec(bufs[0], 0, gy as u64 * pc.num_blocks as u64 * 4, None));
            r.push(b_rec(bufs[1], 0, gy as u64 * pc.num_blocks as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.out_u32_off as u64 * 4, gy as u64 * 4, None));
        } else {
            return;
        }

        self.sync_tracker
            .lock()
            .unwrap()
            .record_op(op, SyncStage::Compute, &r, &w);
    }

    #[inline]
    pub fn is_profiling(&self) -> bool {
        self.profiler.is_some()
    }

    pub fn prof_begin(&self) {
        if let Some(p) = &self.profiler {
            let mut m = p.marks.lock().unwrap();
            m.clear();
            let cb = self.cur_cmd_buf();
            unsafe {
                (p.cmd_reset_query_pool)(cb, p.pool, 0, p.cap);
                (p.cmd_write_timestamp)(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, p.pool, 0);
            }
            m.push("_start");
        }
    }

    #[inline]
    pub fn prof_mark(&self, label: &'static str) {
        if let Some(p) = &self.profiler {
            let mut m = p.marks.lock().unwrap();
            let idx = m.len() as u32;
            if idx < p.cap {
                let cb = self.cur_cmd_buf();
                unsafe {
                    (p.cmd_write_timestamp)(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, p.pool, idx);
                }
                m.push(label);
            }
        }
    }

    /// Reads accumulated per-label GPU milliseconds after `wait_fence()`.
    pub fn prof_collect_ms(&self) -> Option<(f64, Vec<(&'static str, f64)>)> {
        let p = self.profiler.as_ref()?;
        let m = p.marks.lock().unwrap();
        let n = m.len();
        if n < 2 {
            return None;
        }
        let mut ts = vec![0u64; n];
        let rc = unsafe {
            (p.get_query_pool_results)(
                self.device,
                p.pool,
                0,
                n as u32,
                n * 8,
                ts.as_mut_ptr().cast(),
                8,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        };
        if rc != VK_SUCCESS {
            return None;
        }
        let mut totals: Vec<(&'static str, f64)> = Vec::new();
        for i in 1..n {
            let dt_ms = (ts[i].saturating_sub(ts[i - 1]) as f64) * p.period_ns * 1e-6;
            let lbl = m[i];
            if let Some(entry) = totals.iter_mut().find(|(k, _)| *k == lbl) {
                entry.1 += dt_ms;
            } else {
                totals.push((lbl, dt_ms));
            }
        }
        let total_ms = (ts[n - 1].saturating_sub(ts[0]) as f64) * p.period_ns * 1e-6;
        Some((total_ms, totals))
    }

    pub fn submit_and_wait(&self) -> Result<(), String> {
        self.submit_async()?;
        self.wait_fence()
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

/// Start allocating a staging buffer of `bytes` plus 50% headroom for later turns.
pub fn spawn_host_staging(vk: &std::sync::Arc<VkContext>, bytes: usize) -> Option<PendingHostBuf> {
    let vk = std::sync::Arc::clone(vk);
    std::thread::Builder::new()
        .name("aegon-vk-staging".into())
        .spawn(move || {
            let b = vk.alloc_host_cached_buffer(bytes.saturating_add(bytes / 2))?;
            // Read one byte per page now, so the handoff copy does not take the page faults.
            // Reads only: a write could leave dirty cache lines over later GPU output.
            for off in (0..bytes.min(b.buf.size)).step_by(4096) {
                unsafe { std::ptr::read_volatile(b.buf.mapped.add(off)) };
            }
            Ok(b)
        })
        .ok()
}

/// Wait for a pending allocation. Failure yields `None`; the caller then allocates synchronously.
pub fn join_host_staging(pending: &mut Option<PendingHostBuf>) -> Option<VkHostBuf> {
    pending.take()?.join().ok()?.ok()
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

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::gguf::GgmlType;
    use aegon_core::gguf_quant::dequantize_gguf_row;
    use aegon_core::quant::{q4_g32_scales_offset, q4_g32_total_bytes, quantize_row_q4_g32};

    #[repr(C)]
    struct Q4GemvPush {
        rows: u32,
        cols: u32,
        qs_word_off: u32,
        sc_word_off: u32,
        x_vec4_off: u32,
        y_f32_off: u32,
        alpha: f32,
        add_to_y: u32,
    }

    #[repr(C)]
    struct Q4GemmPush {
        rows: u32,
        cols: u32,
        qs_word_off: u32,
        sc_word_off: u32,
        x_vec4_off: u32,
        y_f32_off: u32,
        batch: u32,
        y_row_stride: u32,
    }

    #[repr(C)]
    struct Q2kGemvPush {
        rows: u32,
        cols: u32,
        w_word_off: u32,
        x_f32_off: u32,
        y_f32_off: u32,
        alpha: f32,
    }

    #[test]
    fn vulkan_q4_gemv_gemm_and_q2k_accuracy() {
        let vk = match VkContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping Vulkan test (no ICD): {e}");
                return;
            }
        };
        eprintln!("Testing Vulkan on: {} (UMA={})", vk.device_name, vk.is_uma);

        // 1. Test Q4_G32 GEMV & batched GEMM (batch=4) against exact float dot product
        let rows = 128usize;
        let cols = 512usize;
        let sc_off = q4_g32_scales_offset(rows, cols);
        let total = q4_g32_total_bytes(rows, cols);
        let mut slab = vec![0u8; total];
        let mut w_deq = vec![0.0f32; rows * cols];
        let mut sc_tmp = vec![0u16; cols / 32];

        let (qs_all, sc_rest) = slab.split_at_mut(sc_off);
        for r in 0..rows {
            let mut row_f = vec![0.0f32; cols];
            for c in 0..cols {
                row_f[c] = (((r * 17 + c * 31) % 251) as f32 - 125.0) * 0.01;
            }
            let q_dst = &mut qs_all[r * (cols / 2)..(r + 1) * (cols / 2)];
            quantize_row_q4_g32(&row_f, q_dst, &mut sc_tmp);
            let s_dst = &mut sc_rest[r * (cols / 32) * 2..(r + 1) * (cols / 32) * 2];
            for (g, &h) in sc_tmp.iter().enumerate() {
                s_dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                let sc = aegon_core::quant::f16_to_f32(h);
                for j in 0..16 {
                    let b = q_dst[g * 16 + j];
                    w_deq[r * cols + g * 32 + j] = ((b & 0x0f) as i32 - 8) as f32 * sc;
                    w_deq[r * cols + g * 32 + 16 + j] = ((b >> 4) as i32 - 8) as f32 * sc;
                }
            }
        }

        let batch = 4usize;
        let mut x_host = vec![0.0f32; batch * cols];
        for t in 0..batch {
            for c in 0..cols {
                x_host[t * cols + c] = (((t * 53 + c * 13) % 199) as f32 - 99.0) * 0.02;
            }
        }

        let w_buf = vk.upload_device_buffer(&slab).unwrap();
        let x_bytes = unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, batch * cols * 4) };
        let x_buf = vk.upload_device_buffer(x_bytes).unwrap();
        let y_buf = vk.alloc_buffer(batch * rows * 4, true).unwrap();

        // Q4 GEMV (token 0)
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_q4_gemv,
            &[&w_buf, &x_buf, &y_buf],
            &Q4GemvPush {
                rows: rows as u32,
                cols: cols as u32,
                qs_word_off: 0,
                sc_word_off: (sc_off / 4) as u32,
                x_vec4_off: 0,
                y_f32_off: 0,
                alpha: 1.0,
                add_to_y: 0,
            },
            ((rows + 3) / 4) as u32,
            1,
            1,
        )
        .unwrap();
        vk.submit_and_wait().unwrap();

        let y_slice = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
        let mut max_err = 0.0f32;
        for r in 0..rows {
            let expected: f32 = (0..cols).map(|c| w_deq[r * cols + c] * x_host[c]).sum();
            let err = (y_slice[r] - expected).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 1e-3, "vk_q4_gemv max_err={max_err}");

        // Q4 GEMM (batch = 4 tokens)
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_q4_gemm,
            &[&w_buf, &x_buf, &y_buf],
            &Q4GemmPush {
                rows: rows as u32,
                cols: cols as u32,
                qs_word_off: 0,
                sc_word_off: (sc_off / 4) as u32,
                x_vec4_off: 0,
                y_f32_off: 0,
                batch: batch as u32,
                y_row_stride: rows as u32,
            },
            ((rows + 3) / 4) as u32,
            ((batch + 3) / 4) as u32,
            1,
        )
        .unwrap();
        vk.submit_and_wait().unwrap();

        let y_all = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, batch * rows) };
        let mut max_gemm_err = 0.0f32;
        for t in 0..batch {
            for r in 0..rows {
                let expected: f32 = (0..cols)
                    .map(|c| w_deq[r * cols + c] * x_host[t * cols + c])
                    .sum();
                let err = (y_all[t * rows + r] - expected).abs();
                if err > max_gemm_err {
                    max_gemm_err = err;
                }
            }
        }
        assert!(max_gemm_err < 1e-3, "vk_q4_gemm max_err={max_gemm_err}");

        // 2. Test lossless native Q2_K GEMV against exact dequantize_gguf_row(Q2K)
        let q2_rows = 32usize;
        let q2_cols = 512usize;
        let q2_stride = GgmlType::Q2K.row_bytes(q2_cols).unwrap();
        let mut q2_raw = vec![0u8; q2_rows * q2_stride];
        for (i, b) in q2_raw.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xff) as u8;
        }
        // Set valid finite f16 d / dmin in each 84B block
        let d_bits = aegon_core::quant::f32_to_f16(0.05).to_le_bytes();
        let dm_bits = aegon_core::quant::f32_to_f16(0.02).to_le_bytes();
        for blk in q2_raw.chunks_exact_mut(84) {
            blk[80..82].copy_from_slice(&d_bits);
            blk[82..84].copy_from_slice(&dm_bits);
        }
        let q2_buf = vk.upload_device_buffer(&q2_raw).unwrap();
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_q2k_gemv,
            &[&q2_buf, &x_buf, &y_buf],
            &Q2kGemvPush {
                rows: q2_rows as u32,
                cols: q2_cols as u32,
                w_word_off: 0,
                x_f32_off: 0,
                y_f32_off: 0,
                alpha: 1.0,
            },
            ((q2_rows + 3) / 4) as u32,
            1,
            1,
        )
        .unwrap();
        vk.submit_and_wait().unwrap();

        let y_q2 = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, q2_rows) };
        let mut max_q2_err = 0.0f32;
        let mut row_f = vec![0.0f32; q2_cols];
        for r in 0..q2_rows {
            dequantize_gguf_row(
                GgmlType::Q2K,
                &q2_raw[r * q2_stride..(r + 1) * q2_stride],
                &mut row_f,
            )
            .unwrap();
            let expected: f32 = (0..q2_cols).map(|c| row_f[c] * x_host[c]).sum();
            let err = (y_q2[r] - expected).abs();
            if err > max_q2_err {
                max_q2_err = err;
            }
        }
        assert!(max_q2_err < 1e-3, "vk_q2k_gemv max_err={max_q2_err}");

        // 3. Test Q2_G32 (2.5 bpw SoA) GEMV against exact dequantized float dot product
        let q2g_rows = 64usize;
        let q2g_cols = 512usize;
        let q2g_sc_off = aegon_core::quant::q2_g32_scales_offset(q2g_rows, q2g_cols);
        let q2g_tot = aegon_core::quant::q2_g32_total_bytes(q2g_rows, q2g_cols);
        let mut q2g_slab = vec![0u8; q2g_tot];
        let mut q2g_deq = vec![0.0f32; q2g_rows * q2g_cols];
        let mut q2g_sc = vec![0u16; q2g_cols / 32];
        for r in 0..q2g_rows {
            let mut rf = vec![0.0f32; q2g_cols];
            for c in 0..q2g_cols {
                rf[c] = (((r * 23 + c * 41) % 211) as f32 - 105.0) * 0.015;
            }
            let qd = &mut q2g_slab[r * (q2g_cols / 4)..(r + 1) * (q2g_cols / 4)];
            aegon_core::quant::quantize_row_q2_g32(&rf, qd, &mut q2g_sc);
            let sd = &mut q2g_slab[q2g_sc_off + r * (q2g_cols / 32) * 2..q2g_sc_off + (r + 1) * (q2g_cols / 32) * 2];
            for (g, &h) in q2g_sc.iter().enumerate() {
                sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
            aegon_core::quant::dequantize_row_q2_g32(
                &q2g_slab[r * (q2g_cols / 4)..(r + 1) * (q2g_cols / 4)],
                &q2g_slab[q2g_sc_off + r * (q2g_cols / 32) * 2..q2g_sc_off + (r + 1) * (q2g_cols / 32) * 2],
                &mut q2g_deq[r * q2g_cols..(r + 1) * q2g_cols],
            );
        }
        let q2g_buf = vk.upload_device_buffer(&q2g_slab).unwrap();
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_q2g32_gemv,
            &[&q2g_buf, &x_buf, &y_buf],
            &crate::ops::Q2g32GemvPush {
                rows: q2g_rows as u32,
                cols: q2g_cols as u32,
                qs_word_off: 0,
                sc_word_off: (q2g_sc_off / 4) as u32,
                x_vec4_off: 0,
                y_f32_off: 0,
                alpha: 1.0,
                add_to_y: 0,
            },
            ((q2g_rows + 15) / 16) as u32,
            1,
            1,
        )
        .unwrap();
        vk.submit_and_wait().unwrap();
        let y_q2g = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, q2g_rows) };
        let mut max_q2g_err = 0.0f32;
        for r in 0..q2g_rows {
            let expected: f32 = (0..q2g_cols).map(|c| q2g_deq[r * q2g_cols + c] * x_host[c]).sum();
            let err = (y_q2g[r] - expected).abs();
            if err > max_q2g_err {
                max_q2g_err = err;
            }
        }
        // Also test fused Q2_G32 gate+up+SiLU (`p_q2g32_gemv_glu`)
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_q2g32_gemv_glu,
            &[&q2g_buf, &x_buf, &y_buf],
            &crate::ops::Q2g32GemvGluPush {
                rows: q2g_rows as u32,
                cols: q2g_cols as u32,
                g_qs_word_off: 0,
                g_sc_word_off: (q2g_sc_off / 4) as u32,
                u_qs_word_off: 0,
                u_sc_word_off: (q2g_sc_off / 4) as u32,
                x_vec4_off: 0,
                y_f32_off: 0,
                mode: 0,
            },
            ((q2g_rows + 3) / 4) as u32,
            1,
            1,
        )
        .unwrap();
        vk.submit_and_wait().unwrap();
        let y_q2g_glu = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, q2g_rows) };
        let mut max_q2g_glu_err = 0.0f32;
        let mut max_q2g_glu_rel = 0.0f32;
        for r in 0..q2g_rows {
            let g: f32 = (0..q2g_cols).map(|c| q2g_deq[r * q2g_cols + c] * x_host[c]).sum();
            let expected = (g / (1.0 + (-g.clamp(-20.0, 20.0)).exp())) * g;
            let err = (y_q2g_glu[r] - expected).abs();
            let rel = err / expected.abs().max(1.0);
            if err > max_q2g_glu_err { max_q2g_glu_err = err; }
            if rel > max_q2g_glu_rel { max_q2g_glu_rel = rel; }
        }
        vk.free_buffer(q2g_buf);
        assert!(max_q2g_err < 1e-3, "vk_q2g32_gemv max_err={max_q2g_err}");
        assert!(max_q2g_glu_rel < 1e-4, "vk_q2g32_gemv_glu max_err={max_q2g_glu_err} rel={max_q2g_glu_rel}");
        eprintln!(
            "Vulkan shader accuracy PASS: q4_gemv={max_err:.2e}, q4_gemm={max_gemm_err:.2e}, q2k_gemv={max_q2_err:.2e}, q2g32_gemv={max_q2g_err:.2e}, q2g32_glu_rel={max_q2g_glu_rel:.2e}"
        );

        vk.free_buffer(q2_buf);
        vk.free_buffer(w_buf);
        vk.free_buffer(x_buf);
        vk.free_buffer(y_buf);
    }

    #[test]
    fn vulkan_dp4a_gemm_and_q8_kv_attn_accuracy() {
        let vk = match VkContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping Vulkan DP4A/Q8KV test (no ICD): {e}");
                return;
            }
        };
        eprintln!(
            "Testing DP4A & Q8 KV on: {} (UMA={}, DP4A={})",
            vk.device_name, vk.is_uma, vk.has_dp4a
        );

        // 1. Test hardware INT8 DP4A (vk_quant_act + vk_q4_gemm_dp4a) against FP32 reference
        if let Some(p_dp4a) = &vk.p_q4_gemm_dp4a {
            let rows = 128usize;
            let cols = 512usize;
            let batch = 8usize;
            let n_groups = cols / 32;
            let sc_off = q4_g32_scales_offset(rows, cols);
            let total = q4_g32_total_bytes(rows, cols);
            let mut slab = vec![0u8; total];
            let mut w_deq = vec![0.0f32; rows * cols];
            let mut sc_tmp = vec![0u16; n_groups];
            let (qs_all, sc_rest) = slab.split_at_mut(sc_off);
            for r in 0..rows {
                let mut row_f = vec![0.0f32; cols];
                for c in 0..cols {
                    row_f[c] = (((r * 17 + c * 31) % 251) as f32 - 125.0) * 0.01;
                }
                let q_dst = &mut qs_all[r * (cols / 2)..(r + 1) * (cols / 2)];
                quantize_row_q4_g32(&row_f, q_dst, &mut sc_tmp);
                let s_dst = &mut sc_rest[r * n_groups * 2..(r + 1) * n_groups * 2];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    s_dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    let sc = aegon_core::quant::f16_to_f32(h);
                    for j in 0..16 {
                        let b = q_dst[g * 16 + j];
                        w_deq[r * cols + g * 32 + j] = ((b & 0x0f) as i32 - 8) as f32 * sc;
                        w_deq[r * cols + g * 32 + 16 + j] = ((b >> 4) as i32 - 8) as f32 * sc;
                    }
                }
            }
            let mut x_host = vec![0.0f32; batch * cols];
            for t in 0..batch {
                for c in 0..cols {
                    x_host[t * cols + c] = (((t * 53 + c * 13) % 199) as f32 - 99.0) * 0.02;
                }
            }
            let w_buf = vk.upload_device_buffer(&slab).unwrap();
            let x_bytes = unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, batch * cols * 4) };
            let x_buf = vk.upload_device_buffer(x_bytes).unwrap();
            let q_buf = vk.alloc_buffer(batch * n_groups * 32, false).unwrap();
            let m_buf = vk.alloc_buffer(batch * n_groups * 8, false).unwrap();
            let y_buf = vk.alloc_buffer(batch * rows * 4, true).unwrap();
            let tot_grp = (batch * n_groups) as u32;
            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_quant_act,
                &[&x_buf, &q_buf, &m_buf],
                &crate::ops::QuantActPush {
                    total_groups: tot_grp,
                    x_vec4_off: 0,
                    q_word_off: 0,
                    meta_vec2_off: 0,
                },
                (tot_grp + 7) / 8,
                1,
                1,
            )
            .unwrap();
            vk.barrier();
            vk.dispatch(
                p_dp4a,
                &[&w_buf, &q_buf, &m_buf, &y_buf],
                &crate::ops::Q4GemmDp4aPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    qs_word_off: 0,
                    sc_word_off: (sc_off / 4) as u32,
                    q_uvec4_off: 0,
                    meta_vec2_off: 0,
                    y_f32_off: 0,
                    batch: batch as u32,
                    y_row_stride: rows as u32,
                },
                ((rows + 3) / 4) as u32,
                ((batch + 3) / 4) as u32,
                1,
            )
            .unwrap();
            vk.submit_and_wait().unwrap();

            let y_dp4a = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, batch * rows) };
            let mut max_abs_f32 = 0.0f32;
            let mut max_abs_q8 = 0.0f32;
            let mut x_q = vec![0i8; cols];
            let mut x_sc = vec![0.0f32; n_groups];
            let mut x_sum = vec![0i32; n_groups];
            for t in 0..batch {
                aegon_core::quant::quantize_act_q8_g32(
                    &x_host[t * cols..(t + 1) * cols],
                    &mut x_q,
                    &mut x_sc,
                    &mut x_sum,
                );
                for r in 0..rows {
                    let expected_f32: f32 = (0..cols)
                        .map(|c| w_deq[r * cols + c] * x_host[t * cols + c])
                        .sum();
                    let mut expected_q8 = 0.0f32;
                    for g in 0..n_groups {
                        let s_off = sc_off + (r * n_groups + g) * 2;
                        let wsc = aegon_core::quant::f16_to_f32(u16::from_le_bytes([slab[s_off], slab[s_off + 1]]));
                        let q_off = r * (cols / 2) + g * 16;
                        let mut idot = 0i32;
                        for j in 0..16 {
                            let b = slab[q_off + j];
                            idot += (b & 0x0f) as i32 * x_q[g * 32 + j] as i32;
                            idot += (b >> 4) as i32 * x_q[g * 32 + 16 + j] as i32;
                        }
                        expected_q8 += wsc * (idot as f32 - 8.0 * x_sum[g] as f32) * x_sc[g];
                    }
                    let err_f32 = (y_dp4a[t * rows + r] - expected_f32).abs();
                    let err_q8 = (y_dp4a[t * rows + r] - expected_q8).abs();
                    if err_f32 > max_abs_f32 { max_abs_f32 = err_f32; }
                    if err_q8 > max_abs_q8 { max_abs_q8 = err_q8; }
                }
            }
            eprintln!("Vulkan DP4A Q4xQ8 GEMM PASS: vs_q8_exact={max_abs_q8:.2e}, vs_f32={max_abs_f32:.4}");
            assert!(max_abs_q8 < 5e-3, "DP4A vs exact Q8xQ4 max_err={max_abs_q8}");

            // Also verify 32x32 shared-memory tiled DP4A GEMM against the exact same Q8xQ4 reference
            if let Some(p_tiled) = &vk.p_q4_gemm_dp4a_tiled {
                let y_tiled_buf = vk.alloc_buffer(batch * rows * 4, true).unwrap();
                vk.begin_batch().unwrap();
                vk.dispatch(
                    p_tiled,
                    &[&w_buf, &q_buf, &m_buf, &y_tiled_buf],
                    &crate::ops::Q4GemmDp4aPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        qs_word_off: 0,
                        sc_word_off: (sc_off / 4) as u32,
                        q_uvec4_off: 0,
                        meta_vec2_off: 0,
                        y_f32_off: 0,
                        batch: batch as u32,
                        y_row_stride: rows as u32,
                    },
                    ((rows + 31) / 32) as u32,
                    ((batch + 31) / 32) as u32,
                    1,
                )
                .unwrap();
                vk.submit_and_wait().unwrap();
                let y_tiled = unsafe { std::slice::from_raw_parts(y_tiled_buf.mapped as *const f32, batch * rows) };
                let mut max_tiled_diff = 0.0f32;
                for i in 0..(batch * rows) {
                    let d = (y_tiled[i] - y_dp4a[i]).abs();
                    if d > max_tiled_diff { max_tiled_diff = d; }
                }
                eprintln!("Vulkan DP4A 32x32 Tiled GEMM PASS: max_diff_vs_4x4={max_tiled_diff:.2e}");
                assert!(max_tiled_diff < 1e-4, "DP4A tiled vs 4x4 max_diff={max_tiled_diff}");
                vk.free_buffer(y_tiled_buf);
            }

            // Also verify 64x32 FP16 f16vec4 tiled GEMM against exact FP32 Q4 dequant reference!
            if let Some(p_f16) = &vk.p_q4_gemm_f16 {
                let y_f16_buf = vk.alloc_buffer(batch * rows * 4, true).unwrap();
                vk.begin_batch().unwrap();
                vk.dispatch(
                    p_f16,
                    &[&w_buf, &x_buf, &y_f16_buf],
                    &crate::ops::Q4GemmPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        qs_word_off: 0,
                        sc_word_off: (sc_off / 4) as u32,
                        x_vec4_off: 0,
                        y_f32_off: 0,
                        batch: batch as u32,
                        y_row_stride: rows as u32,
                    },
                    ((rows + 31) / 32) as u32,
                    ((batch + 31) / 32) as u32,
                    1,
                )
                .unwrap();
                vk.submit_and_wait().unwrap();
                let y_f16 = unsafe { std::slice::from_raw_parts(y_f16_buf.mapped as *const f32, batch * rows) };
                let mut max_f16_err = 0.0f32;
                for t in 0..batch {
                    for r in 0..rows {
                        let expected_f32: f32 = (0..cols)
                            .map(|c| w_deq[r * cols + c] * x_host[t * cols + c])
                            .sum();
                        let e = (y_f16[t * rows + r] - expected_f32).abs();
                        if e > max_f16_err { max_f16_err = e; }
                    }
                }
                eprintln!("Vulkan FP16 32x32 Tiled GEMM PASS: max_err_vs_f32={max_f16_err:.4}");
                assert!(max_f16_err < 0.05, "FP16 64x32 tiled GEMM max_err={max_f16_err}");
                vk.free_buffer(y_f16_buf);
            }

            // Also verify fused gate+up+GeGLU/SiLU decode shader (`p_q4_gemv_glu`) against FP32 reference!
            {
                let y_glu_buf = vk.alloc_buffer(rows * 4, true).unwrap();
                for mode in [0u32, 1u32] {
                    vk.begin_batch().unwrap();
                    vk.dispatch_q4_gemv_glu(
                        &w_buf, &x_buf, &y_glu_buf,
                        &crate::ops::Q4GemvGluPush {
                            rows: rows as u32,
                            cols: cols as u32,
                            g_qs_word_off: 0,
                            g_sc_word_off: (sc_off / 4) as u32,
                            u_qs_word_off: 0,
                            u_sc_word_off: (sc_off / 4) as u32,
                            x_vec4_off: 0,
                            y_f32_off: 0,
                            mode,
                        },
                    )
                    .unwrap();
                    vk.submit_and_wait().unwrap();
                    let y_glu = unsafe { std::slice::from_raw_parts(y_glu_buf.mapped as *const f32, rows) };
                    let mut max_glu_err = 0.0f32;
                    for r in 0..rows {
                        let g: f32 = (0..cols).map(|c| w_deq[r * cols + c] * x_host[c]).sum();
                        let expected = if mode == 0 {
                            (g / (1.0 + (-g).exp())) * g
                        } else {
                            let c = 0.7978845608f32 * (g + 0.044715f32 * g * g * g);
                            (0.5f32 * g * (1.0 + c.tanh())) * g
                        };
                        let e = (y_glu[r] - expected).abs();
                        if e > max_glu_err { max_glu_err = e; }
                    }
                    eprintln!("Vulkan Fused Q4 GEMV+GLU (mode={mode}, f16={}) PASS: max_err={max_glu_err:.4}", vk.has_f16);
                    assert!(max_glu_err < 0.05, "p_q4_gemv_glu mode={mode} max_err={max_glu_err}");
                }
                vk.free_buffer(y_glu_buf);
            }

            vk.free_buffer(w_buf);
            vk.free_buffer(x_buf);
            vk.free_buffer(q_buf);
            vk.free_buffer(m_buf);
            vk.free_buffer(y_buf);
        }

        // 2. Test Q8_G32 KV cache (vk_qknorm_rope_q8 + vk_attn_q8) vs FP32 (vk_qknorm_rope + vk_attn)
        let n_heads = 8u32;
        let n_kv = 2u32;
        let hd = 256u32;
        let kv_stride = n_kv * hd;
        let kv_cap = 16u32;
        let seq_len = 8u32;
        let q_dim = (n_heads * hd) as usize;
        let kv_dim = kv_stride as usize;

        let in_buf = vk.alloc_buffer((q_dim + kv_dim * 2) * 4, true).unwrap();
        let param_buf = vk.alloc_buffer(hd as usize * 2 * 4, true).unwrap();
        let out_f32 = vk.alloc_buffer((q_dim * 2) * 4, true).unwrap();
        let out_q8 = vk.alloc_buffer((q_dim * 2) * 4, true).unwrap();
        let kv_f32 = vk.alloc_buffer((kv_cap as usize) * kv_dim * 2 * 4, false).unwrap();
        let q8_words = (kv_cap as usize) * (kv_dim / 4);
        let sc_words = (kv_cap as usize) * (kv_dim / 64);
        let k_q8_off = 0u32;
        let k_sc_off = q8_words as u32;
        let v_q8_off = k_sc_off + sc_words as u32;
        let v_sc_off = v_q8_off + q8_words as u32;
        let kv_q8 = vk.alloc_buffer((v_sc_off as usize + sc_words) * 4, false).unwrap();

        let norms = vec![1.0f32; hd as usize * 2];
        unsafe {
            ptr::copy_nonoverlapping(norms.as_ptr() as *const u8, param_buf.mapped, norms.len() * 4);
        }

        for pos in 0..seq_len {
            let mut host_in = vec![0.0f32; q_dim + kv_dim * 2];
            for i in 0..host_in.len() {
                host_in[i] = (((pos as usize * 97 + i * 29) % 211) as f32 - 105.0) * 0.015;
            }
            unsafe {
                ptr::copy_nonoverlapping(host_in.as_ptr() as *const u8, in_buf.mapped, host_in.len() * 4);
            }
            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_qknorm_rope,
                &[&in_buf, &param_buf, &out_f32, &kv_f32],
                &crate::ops::QkNormRopePush {
                    n_heads, n_kv, hd,
                    rope_angles: hd / 2, rope_pair_stride: hd / 2, rope_denom: hd,
                    q_in_off: 0, k_in_off: q_dim as u32, v_in_off: (q_dim + kv_dim) as u32,
                    q_out_off: 0, gate_out_off: u32::MAX,
                    q_norm_off: 0, k_norm_off: hd,
                    kv_k_off: 0, kv_v_off: kv_cap * kv_stride,
                    kv_slot: pos, kv_stride, pos, rope_theta: 10000.0, eps: 1e-6, norm_v: 1,
                },
                n_heads + n_kv, 1, 1,
            ).unwrap();
            vk.dispatch(
                &vk.p_qknorm_rope_q8,
                &[&in_buf, &param_buf, &out_q8, &kv_q8],
                &crate::ops::QkNormRopeQ8Push {
                    n_heads, n_kv, hd,
                    rope_angles: hd / 2, rope_pair_stride: hd / 2, rope_denom: hd,
                    q_in_off: 0, k_in_off: q_dim as u32, v_in_off: (q_dim + kv_dim) as u32,
                    q_out_off: 0, gate_out_off: u32::MAX,
                    q_norm_off: 0, k_norm_off: hd,
                    kv_k_q8_off: k_q8_off, kv_k_sc_off: k_sc_off,
                    kv_v_q8_off: v_q8_off, kv_v_sc_off: v_sc_off,
                    kv_slot: pos, kv_stride, pos, rope_theta: 10000.0, eps: 1e-6, norm_v: 1,
                },
                n_heads + n_kv, 1, 1,
            ).unwrap();
            vk.barrier();
            if pos + 1 == seq_len {
                vk.dispatch(
                    &vk.p_attn,
                    &[&out_f32, &kv_f32, &kv_f32, &out_f32, &out_f32],
                    &crate::ops::AttnPush {
                        n_heads, n_kv, hd, kv_stride, kv_cap, is_sliding: 0,
                        start_pos: 0, seq_len, q_off: 0, k_off: 0, v_off: kv_cap * kv_stride,
                        gate_off: u32::MAX, out_off: q_dim as u32, scale: 1.0 / (hd as f32).sqrt(),
                    },
                    n_heads, 1, 1,
                ).unwrap();
                vk.dispatch_attn_q8(
                    &out_q8,
                    &kv_q8,
                    &out_q8,
                    &out_q8,
                    &crate::ops::AttnQ8Push {
                        n_heads, n_kv, hd, kv_stride, kv_cap, is_sliding: 0,
                        start_pos: 0, seq_len, q_off: 0,
                        k_q8_off, k_sc_off, v_q8_off, v_sc_off,
                        gate_off: u32::MAX, out_off: q_dim as u32, scale: 1.0 / (hd as f32).sqrt(),
                    },
                    1,
                    None,
                ).unwrap();
            }
            vk.submit_and_wait().unwrap();
        }
        let res_f32 = unsafe { std::slice::from_raw_parts((out_f32.mapped as *const f32).add(q_dim), q_dim) };
        let res_q8 = unsafe { std::slice::from_raw_parts((out_q8.mapped as *const f32).add(q_dim), q_dim) };
        let mut max_kv_err = 0.0f32;
        for i in 0..q_dim {
            let e = (res_f32[i] - res_q8[i]).abs();
            if e > max_kv_err { max_kv_err = e; }
        }
        eprintln!("Vulkan Q8_G32 KV Attention PASS: max_err={max_kv_err:.5}");
        assert!(max_kv_err < 0.02, "Q8 KV attn max_err={max_kv_err}");

        vk.free_buffer(in_buf);
        vk.free_buffer(param_buf);
        vk.free_buffer(out_f32);
        vk.free_buffer(out_q8);
        vk.free_buffer(kv_f32);
        vk.free_buffer(kv_q8);

        // 3. Fused MoE top_k reduction + shared-expert scale (`vk_hc_ops` mode = 4)
        let hs = 2048usize;
        let top_k = 8usize;
        let sh_scale = 0.73f32;
        let a_off = 0u32;
        let b_off = hs as u32;
        let c_off = (hs + top_k * hs) as u32;
        let mut host = vec![0.0f32; hs + top_k * hs + 16];
        for i in 0..hs {
            host[i] = ((i * 17 % 101) as f32 - 50.0) * 0.02;
        }
        let weights = [0.24f32, 0.19, 0.16, 0.13, 0.10, 0.08, 0.06, 0.04];
        for k in 0..top_k {
            host[c_off as usize + k] = weights[k];
            for i in 0..hs {
                host[b_off as usize + k * hs + i] = (((k * 37 + i * 13) % 127) as f32 - 63.0) * 0.03;
            }
        }
        let mut ref_out = vec![0.0f32; hs];
        for i in 0..hs {
            let mut acc = host[i] * sh_scale;
            for k in 0..top_k {
                acc += weights[k] * host[b_off as usize + k * hs + i];
            }
            ref_out[i] = acc;
        }
        let hc_buf = vk.alloc_buffer(host.len() * 4, true).unwrap();
        unsafe { ptr::copy_nonoverlapping(host.as_ptr() as *const u8, hc_buf.mapped, host.len() * 4); }
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_hc_ops,
            &[&hc_buf],
            &crate::ops::HcOpsPush {
                mode: 4, hs: hs as u32, hc: 4, lr: top_k as u32,
                a_off, b_off, c_off, d_off: 0, alpha: sh_scale,
            },
            (hs as u32 + 63) / 64, 1, 1,
        ).unwrap();
        vk.submit_and_wait().unwrap();
        let got = unsafe { std::slice::from_raw_parts(hc_buf.mapped as *const f32, hs) };
        let mut max_moe_err = 0.0f32;
        for i in 0..hs {
            let e = (got[i] - ref_out[i]).abs();
            if e > max_moe_err { max_moe_err = e; }
        }
        vk.free_buffer(hc_buf);
        assert!(max_moe_err < 1e-5, "vk_hc_ops mode=4 max_err={max_moe_err}");

        // 4. Test fused Post-RMSNorm + Residual Add + Layer Scalar + Next Pre-RMSNorm (`p_rmsnorm_fuse`)
        {
            let batch = 3usize;
            let n = 1536usize;
            let eps = 1e-6f32;
            let mut x_h = vec![0.0f32; batch * n];
            let mut h_h = vec![0.0f32; batch * n];
            let mut w1_h = vec![0.0f32; n];
            let mut w2_h = vec![0.0f32; n];
            for i in 0..batch * n {
                x_h[i] = (((i * 29 + 7) % 199) as f32 - 99.0) * 0.013;
                h_h[i] = (((i * 41 + 13) % 197) as f32 - 98.0) * 0.017;
            }
            for i in 0..n {
                w1_h[i] = 0.7 + ((i * 19 % 53) as f32) * 0.015;
                w2_h[i] = 0.8 + ((i * 23 % 47) as f32) * 0.012;
            }
            let x_off = 0u32;
            let h_off = (batch * n) as u32;
            let y_off = (2 * batch * n) as u32;
            let act_buf = vk.alloc_buffer(3 * batch * n * 4, true).unwrap();
            let w1_buf = vk.alloc_buffer(n * 4, true).unwrap();
            let w2_buf = vk.alloc_buffer(n * 4, true).unwrap();
            unsafe {
                ptr::copy_nonoverlapping(w1_h.as_ptr() as *const u8, w1_buf.mapped, n * 4);
                ptr::copy_nonoverlapping(w2_h.as_ptr() as *const u8, w2_buf.mapped, n * 4);
            }
            for &(use_w1, use_w2, x_scale, h_scale) in &[
                (true, true, 1.0f32, 0.83f32),
                (true, false, std::f32::consts::FRAC_1_SQRT_2, 1.0f32),
                (false, true, 1.0f32, 1.0f32),
            ] {
                unsafe {
                    ptr::copy_nonoverlapping(x_h.as_ptr() as *const u8, act_buf.mapped, batch * n * 4);
                    ptr::copy_nonoverlapping(h_h.as_ptr() as *const u8, act_buf.mapped.add(h_off as usize * 4), batch * n * 4);
                }
                vk.begin_batch().unwrap();
                vk.dispatch(
                    &vk.p_rmsnorm_fuse,
                    &[&act_buf, &w1_buf, &w2_buf],
                    &crate::ops::RmsNormFusePush {
                        group_size: n as u32,
                        x_off,
                        h_off,
                        y_off,
                        w1_off: if use_w1 { 0 } else { u32::MAX },
                        w2_off: if use_w2 { 0 } else { u32::MAX },
                        eps,
                        x_scale,
                        h_scale,
                    },
                    batch as u32, 1, 1,
                ).unwrap();
                vk.submit_and_wait().unwrap();
                let got_h = unsafe { std::slice::from_raw_parts((act_buf.mapped as *const f32).add(h_off as usize), batch * n) };
                let got_y = unsafe { std::slice::from_raw_parts((act_buf.mapped as *const f32).add(y_off as usize), batch * n) };
                let mut max_h_err = 0.0f32;
                let mut max_y_err = 0.0f32;
                let mut first_bad = None;
                for t in 0..batch {
                    let xs = &x_h[t * n..(t + 1) * n];
                    let hs = &h_h[t * n..(t + 1) * n];
                    let inv1 = if use_w1 {
                        let ss: f32 = xs.iter().map(|v| v * v).sum();
                        1.0 / (ss / n as f32 + eps).sqrt()
                    } else { 1.0 };
                    let mut h_ref = vec![0.0f32; n];
                    for i in 0..n {
                        let dx = if use_w1 { xs[i] * inv1 * w1_h[i] * x_scale } else { xs[i] * x_scale };
                        h_ref[i] = (hs[i] + dx) * h_scale;
                        let eh = (got_h[t * n + i] - h_ref[i]).abs();
                        if eh > max_h_err { max_h_err = eh; }
                        if eh > 1e-3 && first_bad.is_none() {
                            first_bad = Some(("h", t, i, got_h[t * n + i], h_ref[i]));
                        }
                    }
                    if use_w2 {
                        let ss2: f32 = h_ref.iter().map(|v| v * v).sum();
                        let inv2 = 1.0 / (ss2 / n as f32 + eps).sqrt();
                        for i in 0..n {
                            let y_ref = h_ref[i] * inv2 * w2_h[i];
                            let ey = (got_y[t * n + i] - y_ref).abs();
                            if ey > max_y_err { max_y_err = ey; }
                            if ey > 1e-3 && first_bad.is_none() {
                                first_bad = Some(("y", t, i, got_y[t * n + i], y_ref));
                            }
                        }
                    }
                }
                let max_err = max_h_err.max(max_y_err);
                assert!(max_err < 1e-4, "p_rmsnorm_fuse (w1={use_w1}, w2={use_w2}) h_err={max_h_err} y_err={max_y_err} first={first_bad:?}");
            }
            vk.free_buffer(act_buf);
            vk.free_buffer(w1_buf);
            vk.free_buffer(w2_buf);
        }

        // 5. Test zero-idle coalesced `p_q4_gemv_flat` & `p_q4_gemv_glu_flat` across all non-64 group shapes!
        for &(rows, cols) in &[(64usize, 256usize), (64, 1536), (64, 2560), (32, 9216)] {
            let n_groups = cols / 32;
            let sz = q4_g32_total_bytes(rows, cols);
            let sc_off = q4_g32_scales_offset(rows, cols);
            let mut w_soa = vec![0u8; sz];
            let mut w_deq = vec![0.0f32; rows * cols];
            let mut sc_tmp = vec![0u16; n_groups];
            let (qs_all, sc_rest) = w_soa.split_at_mut(sc_off);
            for r in 0..rows {
                let mut row_f = vec![0.0f32; cols];
                for c in 0..cols {
                    row_f[c] = ((((r * cols + c) * 31 + 11) % 251) as f32 - 125.0) * 0.008;
                }
                let q_dst = &mut qs_all[r * (cols / 2)..(r + 1) * (cols / 2)];
                quantize_row_q4_g32(&row_f, q_dst, &mut sc_tmp);
                let s_dst = &mut sc_rest[r * n_groups * 2..(r + 1) * n_groups * 2];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    s_dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    let sc = aegon_core::quant::f16_to_f32(h);
                    for j in 0..16 {
                        let b = q_dst[g * 16 + j];
                        w_deq[r * cols + g * 32 + j] = ((b & 0x0f) as i32 - 8) as f32 * sc;
                        w_deq[r * cols + g * 32 + 16 + j] = ((b >> 4) as i32 - 8) as f32 * sc;
                    }
                }
            }
            let mut x_host = vec![0.0f32; cols];
            let mut ple_host = vec![0.0f32; rows];
            for i in 0..cols {
                x_host[i] = (((i * 17 + 3) % 193) as f32 - 96.0) * 0.012;
            }
            for i in 0..rows {
                ple_host[i] = (((i * 13 + 5) % 97) as f32 - 48.0) * 0.03;
            }

            let w_buf = vk.upload_device_buffer(&w_soa).unwrap();
            let x_buf = vk.alloc_buffer(cols * 4, true).unwrap();
            let y_buf = vk.alloc_buffer(rows * 2 * 4, true).unwrap();
            unsafe {
                ptr::copy_nonoverlapping(x_host.as_ptr() as *const u8, x_buf.mapped, cols * 4);
                ptr::copy_nonoverlapping(ple_host.as_ptr() as *const u8, y_buf.mapped.add(rows * 4), rows * 4);
            }

            // Plain GEMV via dispatch_q4_gemv (hits p_q4_gemv_flat!)
            vk.begin_batch().unwrap();
            vk.dispatch_q4_gemv(
                &w_buf, &x_buf, &y_buf,
                &crate::ops::Q4GemvPush {
                    rows: rows as u32, cols: cols as u32,
                    qs_word_off: 0, sc_word_off: (sc_off / 4) as u32,
                    x_vec4_off: 0, y_f32_off: 0, alpha: 0.75, add_to_y: 0,
                },
            ).unwrap();
            vk.submit_and_wait().unwrap();
            let y_got = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
            let mut max_err = 0.0f32;
            let mut bad_info = None;
            for r in 0..rows {
                let ref_v: f32 = (0..cols).map(|c| w_deq[r * cols + c] * x_host[c]).sum::<f32>() * 0.75;
                let e = (y_got[r] - ref_v).abs();
                if e > max_err { max_err = e; }
                if e > 1e-3 && bad_info.is_none() {
                    bad_info = Some((r, y_got[r], ref_v));
                }
            }
            assert!(max_err < 1e-3, "p_q4_gemv_flat ({rows}x{cols}) max_err={max_err} first_bad={bad_info:?} y0..4={:?}", &y_got[..4]);

            // Fused gelu_tanh(y) * ple via add_to_y = rows
            vk.begin_batch().unwrap();
            vk.dispatch_q4_gemv(
                &w_buf, &x_buf, &y_buf,
                &crate::ops::Q4GemvPush {
                    rows: rows as u32, cols: cols as u32,
                    qs_word_off: 0, sc_word_off: (sc_off / 4) as u32,
                    x_vec4_off: 0, y_f32_off: 0, alpha: 1.0, add_to_y: rows as u32,
                },
            ).unwrap();
            vk.submit_and_wait().unwrap();
            let y_got2 = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
            let mut max_ple_err = 0.0f32;
            for r in 0..rows {
                let v: f32 = (0..cols).map(|c| w_deq[r * cols + c] * x_host[c]).sum();
                let inner = (0.79788456f32 * (v + 0.044715f32 * v * v * v)).clamp(-10.0, 10.0);
                let ref_v = (0.5f32 * v * (1.0 + inner.tanh())) * ple_host[r];
                max_ple_err = max_ple_err.max((y_got2[r] - ref_v).abs());
            }
            assert!(max_ple_err < 1e-3, "p_q4_gemv_flat+ple ({rows}x{cols}) max_err={max_ple_err}");

            // Fused gate+up+GLU via dispatch_q4_gemv_glu (hits p_q4_gemv_glu_flat for cols>=1536!)
            if cols >= 1536 {
                for mode in [0u32, 1u32] {
                    vk.begin_batch().unwrap();
                    vk.dispatch_q4_gemv_glu(
                        &w_buf, &x_buf, &y_buf,
                        &crate::ops::Q4GemvGluPush {
                            rows: rows as u32, cols: cols as u32,
                            g_qs_word_off: 0, g_sc_word_off: (sc_off / 4) as u32,
                            u_qs_word_off: 0, u_sc_word_off: (sc_off / 4) as u32,
                            x_vec4_off: 0, y_f32_off: 0, mode,
                        },
                    ).unwrap();
                    vk.submit_and_wait().unwrap();
                    let y_glu = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
                    let mut max_glu_err = 0.0f32;
                    for r in 0..rows {
                        let g: f32 = (0..cols).map(|c| w_deq[r * cols + c] * x_host[c]).sum();
                        let ref_v = if mode == 0 {
                            (g / (1.0 + (-g).exp())) * g
                        } else {
                            let c = 0.7978845608f32 * (g + 0.044715f32 * g * g * g);
                            (0.5f32 * g * (1.0 + c.tanh())) * g
                        };
                        max_glu_err = max_glu_err.max((y_glu[r] - ref_v).abs());
                    }
                    assert!(max_glu_err < 1e-3, "p_q4_gemv_glu_flat ({rows}x{cols}, mode={mode}) max_err={max_glu_err}");
                }
            }
            eprintln!("Vulkan Flat Q4 GEMV & GLU ({rows}x{cols}) PASS: gemv_err={max_err:.6} ple_err={max_ple_err:.6}");

            vk.free_buffer(w_buf);
            vk.free_buffer(x_buf);
            vk.free_buffer(y_buf);
        }
    }

    #[test]
    fn vulkan_q3g32_gemv_glu_and_dp4a_gemm_accuracy() {
        let vk = match VkContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping Vulkan Q3_G32 test (no ICD): {e}");
                return;
            }
        };
        eprintln!(
            "Testing Vulkan Q3_G32 on: {} (UMA={}, DP4A={}, Q3_TILED={})",
            vk.device_name,
            vk.is_uma,
            vk.has_dp4a,
            vk.p_q3g32_gemm_dp4a_tiled.is_some()
        );

        let pool = aegon_cpu::pool::CpuPool::new(4);
        let shapes: &[(usize, usize)] = &[(67, 1536), (64, 2048), (73, 2560)];
        let batches: &[usize] = &[1, 3, 4, 32, 37];

        let mut worst_gemv = 0.0f32;
        let mut worst_ple = 0.0f32;
        let mut worst_glu_silu = 0.0f32;
        let mut worst_glu_gelu = 0.0f32;
        let mut worst_gemm_dp4a = 0.0f32;
        let mut worst_gemm_dp4a_exact = 0.0f32;

        for &(rows, cols) in shapes {
            let n_groups = cols / 32;
            let hi1_off = aegon_core::quant::q3_g32_hi1_offset(rows, cols);
            let sc_off = aegon_core::quant::q3_g32_scales_offset(rows, cols);
            let mat_bytes_len = aegon_core::quant::q3_g32_total_bytes(rows, cols);

            // Generate two distinct deterministic matrices (gate & up) packed into ONE slab
            let mut wg_f32 = vec![0.0f32; rows * cols];
            let mut wu_f32 = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    wg_f32[idx] = ((((idx * 37 + 11) % 251) as f32 - 125.0) * 0.004)
                        + (((r * 13 + c * 7) % 97) as f32 - 48.0) * 0.002;
                    wu_f32[idx] = ((((idx * 29 + 19) % 241) as f32 - 120.0) * 0.004)
                        - (((r * 17 + c * 11) % 89) as f32 - 44.0) * 0.002;
                }
            }
            let wg_q3 = aegon_core::quant::quantize_matrix_q3_g32(&wg_f32, rows, cols);
            let wu_q3 = aegon_core::quant::quantize_matrix_q3_g32(&wu_f32, rows, cols);
            assert_eq!(wg_q3.len(), mat_bytes_len);
            assert_eq!(wu_q3.len(), mat_bytes_len);

            // Pack both into one 128B-aligned slab to verify both zero & non-zero offsets!
            let u_byte_off = aegon_core::format::align_up(
                mat_bytes_len as u64,
                aegon_core::format::DATA_ALIGN,
            ) as usize;
            let mut slab_bytes = vec![0u8; u_byte_off + mat_bytes_len];
            slab_bytes[..mat_bytes_len].copy_from_slice(&wg_q3);
            slab_bytes[u_byte_off..u_byte_off + mat_bytes_len].copy_from_slice(&wu_q3);

            let g_qs_w = 0u32;
            let g_hi1_w = (hi1_off / 4) as u32;
            let g_sc_w = (sc_off / 4) as u32;
            let u_qs_w = (u_byte_off / 4) as u32;
            let u_hi1_w = ((u_byte_off + hi1_off) / 4) as u32;
            let u_sc_w = ((u_byte_off + sc_off) / 4) as u32;

            // Exact dequantized matrices for FP32 GEMV/GLU reference
            let mut wg_deq = vec![0.0f32; rows * cols];
            let mut wu_deq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                aegon_core::quant::dequantize_row_q3_g32_bytes(
                    &wg_q3[r * (cols / 4)..(r + 1) * (cols / 4)],
                    &wg_q3[hi1_off + r * (cols / 8)..hi1_off + (r + 1) * (cols / 8)],
                    &wg_q3[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2],
                    &mut wg_deq[r * cols..(r + 1) * cols],
                );
                aegon_core::quant::dequantize_row_q3_g32_bytes(
                    &wu_q3[r * (cols / 4)..(r + 1) * (cols / 4)],
                    &wu_q3[hi1_off + r * (cols / 8)..hi1_off + (r + 1) * (cols / 8)],
                    &wu_q3[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2],
                    &mut wu_deq[r * cols..(r + 1) * cols],
                );
            }

            let max_batch = *batches.iter().max().unwrap();
            let mut x_host = vec![0.0f32; max_batch * cols];
            for t in 0..max_batch {
                for c in 0..cols {
                    let tf = t as f32;
                    let cf = c as f32;
                    x_host[t * cols + c] =
                        ((tf * 0.371 + cf * 0.193).cos() + 0.35 * (tf * 0.613 - cf * 0.117).sin()) * 0.85;
                }
            }
            let mut ple_host = vec![0.0f32; rows];
            for r in 0..rows {
                ple_host[r] = (((r * 19 + 7) % 103) as f32 - 51.0) * 0.025;
            }

            let w_buf = vk.upload_device_buffer(&slab_bytes).unwrap();
            let x_bytes = unsafe {
                std::slice::from_raw_parts(x_host.as_ptr() as *const u8, max_batch * cols * 4)
            };
            let x_buf = vk.upload_device_buffer(x_bytes).unwrap();
            let y_stride_pad = rows + 5;
            let y_buf = vk.alloc_buffer((max_batch * y_stride_pad + rows).max(rows * 2) * 4, true).unwrap();
            let q_buf = vk.alloc_buffer(max_batch * n_groups * 32, true).unwrap();
            let m_buf = vk.alloc_buffer(max_batch * n_groups * 8, true).unwrap();

            // 1. Plain GEMV (alpha = 0.75, add_to_y = 0) on both W_g and W_u
            let alpha = 0.75f32;
            vk.begin_batch().unwrap();
            vk.cmd_q3g32_gemv(
                &w_buf,
                &x_buf,
                &y_buf,
                &Q3g32GemvPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    qs_word_off: g_qs_w,
                    hi1_word_off: g_hi1_w,
                    sc_word_off: g_sc_w,
                    x_vec4_off: 0,
                    y_f32_off: 0,
                    alpha,
                    add_to_y: 0,
                },
            )
            .unwrap();
            vk.cmd_q3g32_gemv(
                &w_buf,
                &x_buf,
                &y_buf,
                &Q3g32GemvPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    qs_word_off: u_qs_w,
                    hi1_word_off: u_hi1_w,
                    sc_word_off: u_sc_w,
                    x_vec4_off: 0,
                    y_f32_off: rows as u32,
                    alpha: 1.0,
                    add_to_y: 0,
                },
            )
            .unwrap();
            vk.submit_and_wait().unwrap();

            let y_gemv = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows * 2) };
            let mut shape_gemv_err = 0.0f32;
            for r in 0..rows {
                let ref_g: f32 = (0..cols).map(|c| wg_deq[r * cols + c] * x_host[c]).sum::<f32>() * alpha;
                let ref_u: f32 = (0..cols).map(|c| wu_deq[r * cols + c] * x_host[c]).sum();
                shape_gemv_err = shape_gemv_err
                    .max((y_gemv[r] - ref_g).abs())
                    .max((y_gemv[rows + r] - ref_u).abs());
            }
            worst_gemv = worst_gemv.max(shape_gemv_err);
            assert!(
                shape_gemv_err < 5e-4,
                "vk_q3g32_gemv ({rows}x{cols}) max_abs_diff={shape_gemv_err}"
            );

            // Also verify vk_q3g32_gemv matches aegon_cpu::kernels::q3_g32_gemv_pool on exact Q8-quantized x
            {
                let mut xq = vec![0i8; cols];
                let mut xsc = vec![0.0f32; n_groups];
                let mut xsum = vec![0i32; n_groups];
                aegon_core::quant::quantize_act_q8_g32(&x_host[..cols], &mut xq, &mut xsc, &mut xsum);
                let mut cpu_out = vec![0.0f32; rows];
                aegon_cpu::kernels::q3_g32_gemv_pool(&pool, &wg_q3, rows, cols, &xq, &xsc, &xsum, &mut cpu_out);
                let x_q8_f32: Vec<f32> = (0..cols).map(|c| xq[c] as f32 * xsc[c / 32]).collect();
                let x_q8_buf = vk
                    .upload_device_buffer(unsafe {
                        std::slice::from_raw_parts(x_q8_f32.as_ptr() as *const u8, cols * 4)
                    })
                    .unwrap();
                vk.begin_batch().unwrap();
                vk.cmd_q3g32_gemv(
                    &w_buf,
                    &x_q8_buf,
                    &y_buf,
                    &Q3g32GemvPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        qs_word_off: g_qs_w,
                        hi1_word_off: g_hi1_w,
                        sc_word_off: g_sc_w,
                        x_vec4_off: 0,
                        y_f32_off: 0,
                        alpha: 1.0,
                        add_to_y: 0,
                    },
                )
                .unwrap();
                vk.submit_and_wait().unwrap();
                let y_got = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
                let mut pool_diff = 0.0f32;
                for r in 0..rows {
                    pool_diff = pool_diff.max((y_got[r] - cpu_out[r]).abs());
                }
                vk.free_buffer(x_q8_buf);
                worst_gemv = worst_gemv.max(pool_diff);
                assert!(
                    pool_diff < 5e-4,
                    "vk_q3g32_gemv vs q3_g32_gemv_pool ({rows}x{cols}) max_abs_diff={pool_diff}"
                );
            }

            // 2. GEMV with add_to_y > 0 (Gemma 4 PLE gelu_tanh epilogue)
            unsafe {
                ptr::copy_nonoverlapping(
                    ple_host.as_ptr() as *const u8,
                    y_buf.mapped.add(rows * 4),
                    rows * 4,
                );
            }
            vk.begin_batch().unwrap();
            vk.cmd_q3g32_gemv(
                &w_buf,
                &x_buf,
                &y_buf,
                &Q3g32GemvPush {
                    rows: rows as u32,
                    cols: cols as u32,
                    qs_word_off: g_qs_w,
                    hi1_word_off: g_hi1_w,
                    sc_word_off: g_sc_w,
                    x_vec4_off: 0,
                    y_f32_off: 0,
                    alpha: 1.0,
                    add_to_y: rows as u32,
                },
            )
            .unwrap();
            vk.submit_and_wait().unwrap();
            let y_ple = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
            let mut shape_ple_err = 0.0f32;
            for r in 0..rows {
                let v: f32 = (0..cols).map(|c| wg_deq[r * cols + c] * x_host[c]).sum();
                let inner = (0.79788456f32 * (v + 0.044715f32 * v * v * v)).clamp(-10.0, 10.0);
                let ref_v = (0.5f32 * v * (1.0 + inner.tanh())) * ple_host[r];
                shape_ple_err = shape_ple_err.max((y_ple[r] - ref_v).abs());
            }
            worst_ple = worst_ple.max(shape_ple_err);
            assert!(
                shape_ple_err < 5e-4,
                "vk_q3g32_gemv+ple ({rows}x{cols}) max_abs_diff={shape_ple_err}"
            );

            // 3. Fused Q3_G32 GEMV+GLU (mode = 0 SiLU & mode = 1 GeLU_tanh)
            for mode in [0u32, 1u32] {
                vk.begin_batch().unwrap();
                vk.cmd_q3g32_gemv_glu(
                    &w_buf,
                    &x_buf,
                    &y_buf,
                    &Q3g32GemvGluPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        g_qs_word_off: g_qs_w,
                        g_hi1_word_off: g_hi1_w,
                        g_sc_word_off: g_sc_w,
                        u_qs_word_off: u_qs_w,
                        u_hi1_word_off: u_hi1_w,
                        u_sc_word_off: u_sc_w,
                        x_vec4_off: 0,
                        y_f32_off: 0,
                        mode,
                    },
                )
                .unwrap();
                vk.submit_and_wait().unwrap();
                let y_glu = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
                let mut shape_glu_err = 0.0f32;
                for r in 0..rows {
                    let g: f32 = (0..cols).map(|c| wg_deq[r * cols + c] * x_host[c]).sum();
                    let u: f32 = (0..cols).map(|c| wu_deq[r * cols + c] * x_host[c]).sum();
                    let ref_v = if mode == 0 {
                        (g / (1.0 + (-g.clamp(-20.0, 20.0)).exp())) * u
                    } else {
                        let c = (0.7978845608f32 * (g + 0.044715f32 * g * g * g)).clamp(-10.0, 10.0);
                        (0.5f32 * g * (1.0 + c.tanh())) * u
                    };
                    shape_glu_err = shape_glu_err.max((y_glu[r] - ref_v).abs());
                }
                if mode == 0 {
                    worst_glu_silu = worst_glu_silu.max(shape_glu_err);
                } else {
                    worst_glu_gelu = worst_glu_gelu.max(shape_glu_err);
                }
                assert!(
                    shape_glu_err < 5e-4,
                    "vk_q3g32_gemv_glu ({rows}x{cols}, mode={mode}) max_abs_diff={shape_glu_err}"
                );
            }

            // 4. Batched Q3_G32 INT8 DP4A Tiled GEMM paired with vk_quant_act.comp
            let mut xq = vec![0i8; cols];
            let mut xsc = vec![0.0f32; n_groups];
            let mut xsum = vec![0i32; n_groups];
            let mut cpu_ref = vec![0.0f32; rows];
            for &batch in batches {
                let stride = if batch == 37 { y_stride_pad } else { rows };
                let tot_grp = (batch * n_groups) as u32;
                vk.begin_batch().unwrap();
                vk.dispatch(
                    &vk.p_quant_act,
                    &[&x_buf, &q_buf, &m_buf],
                    &crate::ops::QuantActPush {
                        total_groups: tot_grp,
                        x_vec4_off: 0,
                        q_word_off: 0,
                        meta_vec2_off: 0,
                    },
                    (tot_grp + 7) / 8,
                    1,
                    1,
                )
                .unwrap();
                vk.barrier();
                vk.cmd_q3g32_gemm_dp4a_tiled(
                    &w_buf,
                    &x_buf,
                    &q_buf,
                    &m_buf,
                    &y_buf,
                    0,
                    &Q3g32GemmDp4aPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        qs_word_off: u_qs_w,
                        hi1_word_off: u_hi1_w,
                        sc_word_off: u_sc_w,
                        q_uvec4_off: 0,
                        meta_vec2_off: 0,
                        y_f32_off: 0,
                        batch: batch as u32,
                        y_row_stride: stride as u32,
                    },
                )
                .unwrap();
                vk.submit_and_wait().unwrap();

                let y_got = unsafe {
                    std::slice::from_raw_parts(y_buf.mapped as *const f32, batch * stride)
                };
                if vk.p_q3g32_gemm_dp4a_tiled.is_some() {
                    let q_gpu = unsafe {
                        std::slice::from_raw_parts(q_buf.mapped as *const i8, batch * cols)
                    };
                    let mut batch_err = 0.0f32;
                    let mut batch_err_gpu_q = 0.0f32;
                    let mut q_mismatches = 0usize;
                    for t in 0..batch {
                        aegon_core::quant::quantize_act_q8_g32(
                            &x_host[t * cols..(t + 1) * cols],
                            &mut xq,
                            &mut xsc,
                            &mut xsum,
                        );
                        let mut xq_gpu = vec![0i8; cols];
                        let mut xsum_gpu = vec![0i32; n_groups];
                        for g in 0..n_groups {
                            let mut s = 0i32;
                            for j in 0..32 {
                                let v = q_gpu[t * cols + g * 32 + j];
                                xq_gpu[g * 32 + j] = v;
                                s += v as i32;
                                if v != xq[g * 32 + j] {
                                    q_mismatches += 1;
                                }
                            }
                            xsum_gpu[g] = s;
                        }
                        aegon_cpu::kernels::q3_g32_gemv_pool(
                            &pool,
                            &wu_q3,
                            rows,
                            cols,
                            &xq_gpu,
                            &xsc,
                            &xsum_gpu,
                            &mut cpu_ref,
                        );
                        for r in 0..rows {
                            let e = (y_got[t * stride + r] - cpu_ref[r]).abs();
                            if e > batch_err_gpu_q {
                                batch_err_gpu_q = e;
                            }
                        }
                        aegon_cpu::kernels::q3_g32_gemv_pool(
                            &pool,
                            &wu_q3,
                            rows,
                            cols,
                            &xq,
                            &xsc,
                            &xsum,
                            &mut cpu_ref,
                        );
                        for r in 0..rows {
                            let e = (y_got[t * stride + r] - cpu_ref[r]).abs();
                            if e > batch_err {
                                batch_err = e;
                            }
                        }
                    }
                    worst_gemm_dp4a = worst_gemm_dp4a.max(batch_err);
                    worst_gemm_dp4a_exact = worst_gemm_dp4a_exact.max(batch_err_gpu_q);
                    assert!(
                        batch_err_gpu_q < 5e-4,
                        "vk_q3g32_gemm_dp4a_tiled exact ({rows}x{cols}, batch={batch}) max_abs_diff={batch_err_gpu_q}"
                    );
                    assert!(
                        batch_err < 5e-3,
                        "vk_q3g32_gemm_dp4a_tiled ({rows}x{cols}, batch={batch}) max_abs_diff={batch_err} (q_mismatches={q_mismatches})"
                    );
                } else {
                    let mut batch_err = 0.0f32;
                    for t in 0..batch {
                        for r in 0..rows {
                            let expected: f32 = (0..cols)
                                .map(|c| wu_deq[r * cols + c] * x_host[t * cols + c])
                                .sum();
                            let e = (y_got[t * stride + r] - expected).abs();
                            if e > batch_err {
                                batch_err = e;
                            }
                        }
                    }
                    worst_gemm_dp4a = worst_gemm_dp4a.max(batch_err);
                    assert!(
                        batch_err < 5e-4,
                        "vk_q3g32_gemm fallback ({rows}x{cols}, batch={batch}) max_abs_diff={batch_err}"
                    );
                }
            }

            vk.free_buffer(w_buf);
            vk.free_buffer(x_buf);
            vk.free_buffer(y_buf);
            vk.free_buffer(q_buf);
            vk.free_buffer(m_buf);
        }

        eprintln!(
            "Vulkan Q3_G32 accuracy PASS: gemv={worst_gemv:.2e}, ple={worst_ple:.2e}, glu_silu={worst_glu_silu:.2e}, glu_gelu={worst_glu_gelu:.2e}, dp4a_gemm_vs_cpu_q8={worst_gemm_dp4a:.2e}, dp4a_gemm_vs_gpu_q8={worst_gemm_dp4a_exact:.2e}"
        );
    }

    #[test]
    fn vulkan_q2g32_gemm_dp4a_vs_gemv() {
        let vk = match VkContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping Vulkan Q2_G32 GEMM test (no ICD): {e}");
                return;
            }
        };
        eprintln!(
            "Testing Vulkan Q2_G32 DP4A GEMM & GLU on: {} (UMA={}, DP4A={})",
            vk.device_name, vk.is_uma, vk.has_dp4a
        );

        let shapes: &[(usize, usize)] = &[(512, 2048), (2048, 512), (67, 512)];
        let batches: &[usize] = &[1, 2, 3, 4, 7, 16, 33];
        let mut worst_gemm = 0.0f32;
        let mut worst_glu = 0.0f32;

        for &(rows, cols) in shapes {
            let n_groups = cols / 32;
            let sc_off = aegon_core::quant::q2_g32_scales_offset(rows, cols);
            let mat_bytes = aegon_core::quant::q2_g32_total_bytes(rows, cols);

            let build_q2 = |seed: usize| -> Vec<u8> {
                let mut buf = vec![0u8; mat_bytes];
                let (qs_all, sc_rest) = buf.split_at_mut(sc_off);
                let mut row_f = vec![0.0f32; cols];
                let mut sc_u16 = vec![0u16; n_groups];
                for r in 0..rows {
                    for c in 0..cols {
                        let idx = r * cols + c;
                        row_f[c] = ((((idx * (29 + seed) + 13) % 251) as f32 - 125.0) * 0.0004)
                            + (((r * 17 + c * (5 + seed)) % 97) as f32 - 48.0) * 0.0002;
                    }
                    let q_dst = &mut qs_all[r * (cols / 4)..(r + 1) * (cols / 4)];
                    aegon_core::quant::quantize_row_q2_g32(&row_f, q_dst, &mut sc_u16);
                    let s_dst = &mut sc_rest[r * n_groups * 2..(r + 1) * n_groups * 2];
                    for (g, &h) in sc_u16.iter().enumerate() {
                        s_dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                buf
            };

            let wg_q2 = build_q2(0);
            let wu_q2 = build_q2(7);
            let u_byte_off = aegon_core::format::align_up(
                mat_bytes as u64,
                aegon_core::format::DATA_ALIGN,
            ) as usize;
            let mut slab_bytes = vec![0u8; u_byte_off + mat_bytes];
            slab_bytes[..mat_bytes].copy_from_slice(&wg_q2);
            slab_bytes[u_byte_off..u_byte_off + mat_bytes].copy_from_slice(&wu_q2);

            let g_qs_w = 0u32;
            let g_sc_w = (sc_off / 4) as u32;
            let u_qs_w = (u_byte_off / 4) as u32;
            let u_sc_w = ((u_byte_off + sc_off) / 4) as u32;

            let max_batch = *batches.iter().max().unwrap();
            let mut x_host = vec![0.0f32; max_batch * cols];
            let mut x_q8_f32 = vec![0.0f32; max_batch * cols];
            let mut xq_tmp = vec![0i8; cols];
            let mut xsc_tmp = vec![0.0f32; n_groups];
            let mut xsum_tmp = vec![0i32; n_groups];
            for t in 0..max_batch {
                for c in 0..cols {
                    let tf = t as f32;
                    let cf = c as f32;
                    x_host[t * cols + c] =
                        ((tf * 0.371 + cf * 0.193).cos() + 0.35 * (tf * 0.613 - cf * 0.117).sin()) * 0.35;
                }
                aegon_core::quant::quantize_act_q8_g32(
                    &x_host[t * cols..(t + 1) * cols],
                    &mut xq_tmp,
                    &mut xsc_tmp,
                    &mut xsum_tmp,
                );
                for c in 0..cols {
                    x_q8_f32[t * cols + c] = (xq_tmp[c] as f32) * xsc_tmp[c / 32];
                }
            }

            let w_buf = vk.upload_device_buffer(&slab_bytes).unwrap();
            let x_bytes = unsafe {
                std::slice::from_raw_parts(x_host.as_ptr() as *const u8, max_batch * cols * 4)
            };
            let x_buf = vk.upload_device_buffer(x_bytes).unwrap();
            let xq8_bytes = unsafe {
                std::slice::from_raw_parts(x_q8_f32.as_ptr() as *const u8, max_batch * cols * 4)
            };
            let x_q8_buf = vk.upload_device_buffer(xq8_bytes).unwrap();
            let y_stride_pad = rows + 5;
            let y_gemm_buf = vk.alloc_buffer(max_batch * y_stride_pad * 4, true).unwrap();
            let y_ref_buf = vk.alloc_buffer(max_batch * rows * 4, true).unwrap();
            let y_ref_q8_buf = vk.alloc_buffer(max_batch * rows * 4, true).unwrap();
            let q_buf = vk.alloc_buffer(max_batch * n_groups * 32, false).unwrap();
            let m_buf = vk.alloc_buffer(max_batch * n_groups * 8, false).unwrap();

            for &batch in batches {
                let stride = if batch == 33 { y_stride_pad } else { rows };
                let tot_grp = (batch * n_groups) as u32;

                // 1. Plain Q2_G32 DP4A GEMM vs per-token vk_q2g32_gemv (both FP32 x and Q8-matched x)
                vk.begin_batch().unwrap();
                vk.dispatch(
                    &vk.p_quant_act,
                    &[&x_buf, &q_buf, &m_buf],
                    &crate::ops::QuantActPush {
                        total_groups: tot_grp,
                        x_vec4_off: 0,
                        q_word_off: 0,
                        meta_vec2_off: 0,
                    },
                    (tot_grp + 7) / 8,
                    1,
                    1,
                )
                .unwrap();
                vk.barrier();
                vk.cmd_q2g32_gemm_dp4a(
                    &w_buf,
                    &x_buf,
                    &q_buf,
                    &m_buf,
                    &y_gemm_buf,
                    0,
                    &crate::ops::Q2g32GemmDp4aPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        qs_word_off: u_qs_w,
                        sc_word_off: u_sc_w,
                        q_uvec4_off: 0,
                        meta_vec2_off: 0,
                        y_f32_off: 0,
                        batch: batch as u32,
                        y_row_stride: stride as u32,
                    },
                )
                .unwrap();
                for t in 0..batch {
                    vk.dispatch(
                        &vk.p_q2g32_gemv,
                        &[&w_buf, &x_buf, &y_ref_buf],
                        &crate::ops::Q2g32GemvPush {
                            rows: rows as u32,
                            cols: cols as u32,
                            qs_word_off: u_qs_w,
                            sc_word_off: u_sc_w,
                            x_vec4_off: (t * cols / 4) as u32,
                            y_f32_off: (t * rows) as u32,
                            alpha: 1.0,
                            add_to_y: 0,
                        },
                        ((rows + 15) / 16) as u32,
                        1,
                        1,
                    )
                    .unwrap();
                    vk.dispatch(
                        &vk.p_q2g32_gemv,
                        &[&w_buf, &x_q8_buf, &y_ref_q8_buf],
                        &crate::ops::Q2g32GemvPush {
                            rows: rows as u32,
                            cols: cols as u32,
                            qs_word_off: u_qs_w,
                            sc_word_off: u_sc_w,
                            x_vec4_off: (t * cols / 4) as u32,
                            y_f32_off: (t * rows) as u32,
                            alpha: 1.0,
                            add_to_y: 0,
                        },
                        ((rows + 15) / 16) as u32,
                        1,
                        1,
                    )
                    .unwrap();
                }
                vk.submit_and_wait().unwrap();

                let y_got = unsafe {
                    std::slice::from_raw_parts(y_gemm_buf.mapped as *const f32, batch * stride)
                };
                let y_ref = unsafe {
                    std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, batch * rows)
                };
                let y_ref_q8 = unsafe {
                    std::slice::from_raw_parts(y_ref_q8_buf.mapped as *const f32, batch * rows)
                };
                let mut diff = 0.0f32;
                let mut diff_q8 = 0.0f32;
                for t in 0..batch {
                    for r in 0..rows {
                        diff = diff.max((y_got[t * stride + r] - y_ref[t * rows + r]).abs());
                        diff_q8 = diff_q8.max((y_got[t * stride + r] - y_ref_q8[t * rows + r]).abs());
                    }
                }
                worst_gemm = worst_gemm.max(diff);
                assert!(
                    diff_q8 < 5e-4,
                    "vk_q2g32_gemm_dp4a vs q8-matched gemv ({rows}x{cols}, batch={batch}) max_abs_diff={diff_q8}"
                );
                assert!(
                    diff < 5e-3,
                    "vk_q2g32_gemm_dp4a vs fp32 gemv ({rows}x{cols}, batch={batch}) max_abs_diff={diff}"
                );

                // 2. Fused gate+up+SiLU Q2_G32 DP4A GEMM vs per-token vk_q2g32_gemv_glu
                vk.begin_batch().unwrap();
                vk.cmd_q2g32_gemm_dp4a_glu(
                    &w_buf,
                    &x_buf,
                    &q_buf,
                    &m_buf,
                    &y_gemm_buf,
                    0,
                    &crate::ops::Q2g32GemmDp4aGluPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        g_qs_word_off: g_qs_w,
                        g_sc_word_off: g_sc_w,
                        u_qs_word_off: u_qs_w,
                        u_sc_word_off: u_sc_w,
                        q_uvec4_off: 0,
                        meta_vec2_off: 0,
                        y_f32_off: 0,
                        batch: batch as u32,
                        y_row_stride: stride as u32,
                    },
                )
                .unwrap();
                for t in 0..batch {
                    vk.dispatch(
                        &vk.p_q2g32_gemv_glu,
                        &[&w_buf, &x_buf, &y_ref_buf],
                        &crate::ops::Q2g32GemvGluPush {
                            rows: rows as u32,
                            cols: cols as u32,
                            g_qs_word_off: g_qs_w,
                            g_sc_word_off: g_sc_w,
                            u_qs_word_off: u_qs_w,
                            u_sc_word_off: u_sc_w,
                            x_vec4_off: (t * cols / 4) as u32,
                            y_f32_off: (t * rows) as u32,
                            mode: 0,
                        },
                        ((rows + 3) / 4) as u32,
                        1,
                        1,
                    )
                    .unwrap();
                }
                vk.submit_and_wait().unwrap();

                let y_got = unsafe {
                    std::slice::from_raw_parts(y_gemm_buf.mapped as *const f32, batch * stride)
                };
                let y_ref = unsafe {
                    std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, batch * rows)
                };
                let mut glu_diff = 0.0f32;
                for t in 0..batch {
                    for r in 0..rows {
                        glu_diff = glu_diff.max((y_got[t * stride + r] - y_ref[t * rows + r]).abs());
                    }
                }
                worst_glu = worst_glu.max(glu_diff);
                assert!(
                    glu_diff < 5e-3,
                    "vk_q2g32_gemm_dp4a_glu vs gemv_glu ({rows}x{cols}, batch={batch}) max_abs_diff={glu_diff}"
                );

                // 3. Exact FP32 multi-token vk_q2g32_gemm & vk_q2g32_gemm_glu vs per-token GEMV
                vk.begin_batch().unwrap();
                vk.dispatch(
                    &vk.p_q2g32_gemm,
                    &[&w_buf, &x_buf, &y_gemm_buf],
                    &crate::ops::Q2g32GemmPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        qs_word_off: u_qs_w,
                        sc_word_off: u_sc_w,
                        x_vec4_off: 0,
                        y_f32_off: 0,
                        batch: batch as u32,
                        y_row_stride: stride as u32,
                    },
                    ((rows + 15) / 16) as u32,
                    ((batch + 3) / 4) as u32,
                    1,
                )
                .unwrap();
                vk.submit_and_wait().unwrap();
                let y_f32_got = unsafe {
                    std::slice::from_raw_parts(y_gemm_buf.mapped as *const f32, batch * stride)
                };
                // Re-run reference gemv into y_ref_buf (y_ref_buf currently holds glu ref)
                vk.begin_batch().unwrap();
                for t in 0..batch {
                    vk.dispatch(
                        &vk.p_q2g32_gemv,
                        &[&w_buf, &x_buf, &y_ref_buf],
                        &crate::ops::Q2g32GemvPush {
                            rows: rows as u32,
                            cols: cols as u32,
                            qs_word_off: u_qs_w,
                            sc_word_off: u_sc_w,
                            x_vec4_off: (t * cols / 4) as u32,
                            y_f32_off: (t * rows) as u32,
                            alpha: 1.0,
                            add_to_y: 0,
                        },
                        ((rows + 15) / 16) as u32,
                        1,
                        1,
                    )
                    .unwrap();
                }
                vk.submit_and_wait().unwrap();
                let y_f32_ref = unsafe {
                    std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, batch * rows)
                };
                let mut f32_diff = 0.0f32;
                for t in 0..batch {
                    for r in 0..rows {
                        f32_diff = f32_diff.max((y_f32_got[t * stride + r] - y_f32_ref[t * rows + r]).abs());
                    }
                }
                assert!(
                    f32_diff < 1e-4,
                    "vk_q2g32_gemm (FP32) vs gemv ({rows}x{cols}, batch={batch}) max_abs_diff={f32_diff}"
                );

                // Also test indirect token gather via idx_off (shuffled token order)
                let idx_buf = vk.alloc_buffer((batch * 4).max(256), true).unwrap();
                let mut perm: Vec<u32> = (0..batch as u32).map(|t| (t * 7 + 3) % (batch as u32)).collect();
                unsafe {
                    ptr::copy_nonoverlapping(perm.as_ptr(), idx_buf.mapped as *mut u32, batch);
                }

                vk.begin_batch().unwrap();
                vk.dispatch(
                    &vk.p_q2g32_gemm_glu,
                    &[&w_buf, &x_buf, &y_gemm_buf, &idx_buf],
                    &crate::ops::Q2g32GemmGluPush {
                        rows: rows as u32,
                        cols: cols as u32,
                        g_qs_word_off: g_qs_w,
                        g_sc_word_off: g_sc_w,
                        u_qs_word_off: u_qs_w,
                        u_sc_word_off: u_sc_w,
                        x_vec4_off: 0,
                        y_f32_off: 0,
                        batch: batch as u32,
                        y_row_stride: stride as u32,
                        idx_off: 0,
                    },
                    ((rows + 1) / 2) as u32,
                    ((batch + 3) / 4) as u32,
                    1,
                )
                .unwrap();
                for t in 0..batch {
                    vk.dispatch(
                        &vk.p_q2g32_gemv_glu,
                        &[&w_buf, &x_buf, &y_ref_buf],
                        &crate::ops::Q2g32GemvGluPush {
                            rows: rows as u32,
                            cols: cols as u32,
                            g_qs_word_off: g_qs_w,
                            g_sc_word_off: g_sc_w,
                            u_qs_word_off: u_qs_w,
                            u_sc_word_off: u_sc_w,
                            x_vec4_off: (perm[t] as usize * cols / 4) as u32,
                            y_f32_off: (t * rows) as u32,
                            mode: 0,
                        },
                        ((rows + 3) / 4) as u32,
                        1,
                        1,
                    )
                    .unwrap();
                }
                vk.submit_and_wait().unwrap();
                let y_glu_f32_got = unsafe {
                    std::slice::from_raw_parts(y_gemm_buf.mapped as *const f32, batch * stride)
                };
                let y_glu_f32_ref = unsafe {
                    std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, batch * rows)
                };
                let mut glu_f32_diff = 0.0f32;
                for t in 0..batch {
                    for r in 0..rows {
                        glu_f32_diff = glu_f32_diff.max((y_glu_f32_got[t * stride + r] - y_glu_f32_ref[t * rows + r]).abs());
                    }
                }
                vk.free_buffer(idx_buf);
                perm.clear();
                assert!(
                    glu_f32_diff < 1e-6,
                    "vk_q2g32_gemm_glu (FP32 indirect) vs gemv_glu ({rows}x{cols}, batch={batch}) max_abs_diff={glu_f32_diff}"
                );
            }

            vk.free_buffer(w_buf);
            vk.free_buffer(x_buf);
            vk.free_buffer(x_q8_buf);
            vk.free_buffer(y_gemm_buf);
            vk.free_buffer(y_ref_buf);
            vk.free_buffer(y_ref_q8_buf);
            vk.free_buffer(q_buf);
            vk.free_buffer(m_buf);
        }
        eprintln!(
            "Vulkan Q2_G32 DP4A GEMM accuracy PASS: gemm_vs_gemv={worst_gemm:.2e}, glu_vs_gemv_glu={worst_glu:.2e}"
        );
    }

    #[test]
    fn vulkan_fwht_and_fused_quant_accuracy() {
        let vk = match VkContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping Vulkan FWHT test (no ICD): {e}");
                return;
            }
        };
        eprintln!(
            "Testing Vulkan FWHT & fused quant on: {} (UMA={}, DP4A={})",
            vk.device_name, vk.is_uma, vk.has_dp4a
        );

        let dims = [1536usize, 2048, 2560, 6144, 9216, 10240, 12288];
        let mut worst_fwht = 0.0f32;
        let mut worst_inv = 0.0f32;
        let mut worst_dot_rel = 0.0f32;
        let mut worst_meta = 0.0f32;
        let mut total_fused_q_mismatches = 0usize;

        for &had_log2 in &[6u32, 7u32] {
            for &dim in &dims {
                // Include heavy-tailed outliers to stress dynamic range & butterfly order
                let mut x_host = vec![0.0f32; dim];
                let mut w_host = vec![0.0f32; dim];
                for c in 0..dim {
                    let cf = c as f32;
                    let mut xv = (cf * 0.137 + had_log2 as f32).sin() * 0.7
                        + (cf * 0.043).cos() * 0.3;
                    if c % 127 == 13 {
                        xv *= 18.0;
                    }
                    x_host[c] = xv;
                    w_host[c] = (cf * 0.211 - 0.5).cos() * 0.4 + (cf * 0.071).sin() * 0.25;
                }

                let mut x_ref = x_host.clone();
                aegon_core::quant::fwht_inplace(&mut x_ref, had_log2);

                let x_bytes = unsafe {
                    std::slice::from_raw_parts(x_host.as_ptr() as *const u8, dim * 4)
                };
                let x_buf = vk.upload_device_buffer(x_bytes).unwrap();
                let y_buf = vk.alloc_buffer(dim * 4, true).unwrap();

                // 1. Out-of-place FWHT vs aegon_core::quant::fwht_inplace
                vk.begin_batch().unwrap();
                vk.cmd_fwht(&x_buf, &y_buf, 0, 0, dim as u32, had_log2).unwrap();
                vk.submit_and_wait().unwrap();

                let y_got = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, dim) };
                let mut dim_err = 0.0f32;
                for c in 0..dim {
                    dim_err = dim_err.max((y_got[c] - x_ref[c]).abs());
                }
                worst_fwht = worst_fwht.max(dim_err);
                assert!(
                    dim_err < 1e-5,
                    "vk_fwht (B={}, dim={dim}) max_err={dim_err}",
                    1u32 << had_log2
                );

                // 2. Dot product invariance: dot(W·H, x·H_gpu) == dot(W, x) to FP32 precision
                let mut w_rot = w_host.clone();
                aegon_core::quant::hadamard_rotate_rows(&mut w_rot, 1, dim, had_log2);
                let dot_unrot: f64 = (0..dim).map(|c| w_host[c] as f64 * x_host[c] as f64).sum();
                let dot_rot: f64 = (0..dim).map(|c| w_rot[c] as f64 * y_got[c] as f64).sum();
                let rel = ((dot_rot - dot_unrot).abs() / dot_unrot.abs().max(1.0)) as f32;
                worst_dot_rel = worst_dot_rel.max(rel);
                assert!(
                    rel < 1e-5,
                    "dot(W·H, x·H_gpu) vs dot(W, x) (B={}, dim={dim}): unrot={dot_unrot}, rot={dot_rot}, rel={rel}",
                    1u32 << had_log2
                );

                // 3. In-place involution: H * (H * x) == x
                vk.begin_batch().unwrap();
                vk.cmd_fwht(&y_buf, &y_buf, 0, 0, dim as u32, had_log2).unwrap();
                vk.submit_and_wait().unwrap();
                let y_inv = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, dim) };
                let mut inv_err = 0.0f32;
                for c in 0..dim {
                    inv_err = inv_err.max((y_inv[c] - x_host[c]).abs());
                }
                worst_inv = worst_inv.max(inv_err);
                assert!(
                    inv_err < 1e-5,
                    "vk_fwht in-place involution (B={}, dim={dim}) max_err={inv_err}",
                    1u32 << had_log2
                );

                // 4. Fused vk_quant_act_had vs separate vk_fwht + vk_quant_act (batched = 3)
                let batch = 3usize;
                let mut xb_host = vec![0.0f32; batch * dim];
                for t in 0..batch {
                    for c in 0..dim {
                        xb_host[t * dim + c] =
                            ((t as f32 * 0.53 + c as f32 * 0.17).sin() + 0.25 * (c as f32 * 0.09).cos())
                                * if (c + t * 19) % 131 == 7 { 12.0 } else { 1.0 };
                    }
                }
                let xb_buf = vk
                    .upload_device_buffer(unsafe {
                        std::slice::from_raw_parts(xb_host.as_ptr() as *const u8, batch * dim * 4)
                    })
                    .unwrap();
                let rot_buf = vk.alloc_buffer(batch * dim * 4, false).unwrap();
                let q_sep = vk.alloc_buffer(batch * dim, true).unwrap();
                let m_sep = vk.alloc_buffer(batch * (dim / 32) * 8, true).unwrap();
                let q_fus = vk.alloc_buffer(batch * dim, true).unwrap();
                let m_fus = vk.alloc_buffer(batch * (dim / 32) * 8, true).unwrap();

                vk.begin_batch().unwrap();
                vk.cmd_fwht(&xb_buf, &rot_buf, 0, 0, (batch * dim) as u32, had_log2)
                    .unwrap();
                vk.barrier();
                vk.cmd_quant_act(&rot_buf, &q_sep, &m_sep, 0, 0, 0, (batch * dim) as u32, 0)
                    .unwrap();
                vk.cmd_quant_act(&xb_buf, &q_fus, &m_fus, 0, 0, 0, (batch * dim) as u32, had_log2)
                    .unwrap();
                vk.submit_and_wait().unwrap();

                let qs = unsafe { std::slice::from_raw_parts(q_sep.mapped as *const i8, batch * dim) };
                let qf = unsafe { std::slice::from_raw_parts(q_fus.mapped as *const i8, batch * dim) };
                let ms = unsafe { std::slice::from_raw_parts(m_sep.mapped as *const f32, batch * (dim / 32) * 2) };
                let mf = unsafe { std::slice::from_raw_parts(m_fus.mapped as *const f32, batch * (dim / 32) * 2) };

                for i in 0..(batch * dim) {
                    if qs[i] != qf[i] {
                        total_fused_q_mismatches += 1;
                    }
                }
                for i in 0..(batch * (dim / 32) * 2) {
                    worst_meta = worst_meta.max((ms[i] - mf[i]).abs());
                }

                vk.free_buffer(xb_buf);
                vk.free_buffer(rot_buf);
                vk.free_buffer(q_sep);
                vk.free_buffer(m_sep);
                vk.free_buffer(q_fus);
                vk.free_buffer(m_fus);
                vk.free_buffer(x_buf);
                vk.free_buffer(y_buf);
            }
        }
        assert_eq!(
            total_fused_q_mismatches, 0,
            "vk_quant_act_had q_out diverged from vk_fwht + vk_quant_act ({total_fused_q_mismatches} mismatches)"
        );
        assert!(worst_meta < 1e-5, "vk_quant_act_had meta max_err={worst_meta}");
        eprintln!(
            "Vulkan FWHT & fused quant PASS (B=64,128; 7 dims): fwht={worst_fwht:.2e}, involution={worst_inv:.2e}, dot_rel={worst_dot_rel:.2e}, fused_q_mismatches={total_fused_q_mismatches}, meta_diff={worst_meta:.2e}"
        );
    }

    #[test]
    fn vulkan_q2g32_q2g64_gemv_glu_and_dp4a_gemm_accuracy() {
        let vk = match VkContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping Vulkan Q2_G32/Q2_G64 test (no ICD): {e}");
                return;
            }
        };
        eprintln!(
            "Testing Vulkan Q2_G32 & Q2_G64 on: {} (UMA={}, DP4A={}, Q2G32_TILED={}, Q2G64_TILED={})",
            vk.device_name,
            vk.is_uma,
            vk.has_dp4a,
            vk.p_q2g32_gemm_dp4a_tiled.is_some(),
            vk.p_q2g64_gemm_dp4a_tiled.is_some(),
        );

        let pool = aegon_cpu::pool::CpuPool::new(4);
        let shapes: &[(usize, usize)] = &[(67, 1536), (64, 2048), (73, 2560)];
        let batches: &[usize] = &[1, 3, 4, 8, 32, 37];

        for &is_g64 in &[false, true] {
            let label = if is_g64 { "Q2_G64" } else { "Q2_G32" };
            let mut worst_gemv = 0.0f32;
            let mut worst_ple = 0.0f32;
            let mut worst_glu_silu = 0.0f32;
            let mut worst_glu_gelu = 0.0f32;
            let mut worst_gemm_cpu = 0.0f32;
            let mut worst_gemm_exact = 0.0f32;

            for &had_log2 in &[0u32, 6u32, 7u32] {
                for &(rows, cols) in shapes {
                    let n_q8 = cols / 32;
                    let sc_off = if is_g64 {
                        aegon_core::quant::q2_g64_scales_offset(rows, cols)
                    } else {
                        aegon_core::quant::q2_g32_scales_offset(rows, cols)
                    };
                    let mat_bytes_len = if is_g64 {
                        aegon_core::quant::q2_g64_total_bytes(rows, cols)
                    } else {
                        aegon_core::quant::q2_g32_total_bytes(rows, cols)
                    };

                    let mut wg_f32 = vec![0.0f32; rows * cols];
                    let mut wu_f32 = vec![0.0f32; rows * cols];
                    for r in 0..rows {
                        for c in 0..cols {
                            let idx = r * cols + c;
                            wg_f32[idx] = ((((idx * 37 + 11) % 251) as f32 - 125.0) * 0.004)
                                + (((r * 13 + c * 7) % 97) as f32 - 48.0) * 0.002;
                            wu_f32[idx] = ((((idx * 29 + 19) % 241) as f32 - 120.0) * 0.004)
                                - (((r * 17 + c * 11) % 89) as f32 - 44.0) * 0.002;
                        }
                    }
                    if had_log2 > 0 {
                        aegon_core::quant::hadamard_rotate_rows(&mut wg_f32, rows, cols, had_log2);
                        aegon_core::quant::hadamard_rotate_rows(&mut wu_f32, rows, cols, had_log2);
                    }

                    let wg_q2 = if is_g64 {
                        aegon_core::quant::quantize_matrix_q2_g64(&wg_f32, rows, cols)
                    } else {
                        aegon_core::quant::quantize_matrix_q2_g32(&wg_f32, rows, cols)
                    };
                    let wu_q2 = if is_g64 {
                        aegon_core::quant::quantize_matrix_q2_g64(&wu_f32, rows, cols)
                    } else {
                        aegon_core::quant::quantize_matrix_q2_g32(&wu_f32, rows, cols)
                    };
                    assert_eq!(wg_q2.len(), mat_bytes_len);

                    let u_byte_off = aegon_core::format::align_up(
                        mat_bytes_len as u64,
                        aegon_core::format::DATA_ALIGN,
                    ) as usize;
                    let mut slab_bytes = vec![0u8; u_byte_off + mat_bytes_len];
                    slab_bytes[..mat_bytes_len].copy_from_slice(&wg_q2);
                    slab_bytes[u_byte_off..u_byte_off + mat_bytes_len].copy_from_slice(&wu_q2);

                    let kind = if is_g64 { MatKind::Q2G64 } else { MatKind::Q2G32 };
                    let mat_g = MatSlice {
                        qs_word_off: 0,
                        hi1_word_off: 0,
                        sc_word_off: (sc_off / 4) as u32,
                        rows: rows as u32,
                        cols: cols as u32,
                        kind,
                        had_log2,
                    };
                    let mat_u = MatSlice {
                        qs_word_off: (u_byte_off / 4) as u32,
                        hi1_word_off: 0,
                        sc_word_off: ((u_byte_off + sc_off) / 4) as u32,
                        rows: rows as u32,
                        cols: cols as u32,
                        kind,
                        had_log2,
                    };

                    // Dequantized rotated weights for exact FP32 reference
                    let mut wg_deq = vec![0.0f32; rows * cols];
                    let mut wu_deq = vec![0.0f32; rows * cols];
                    let sc_row_bytes = if is_g64 { (cols / 64) * 2 } else { (cols / 32) * 2 };
                    for r in 0..rows {
                        if is_g64 {
                            aegon_core::quant::dequantize_row_q2_g64(
                                &wg_q2[r * (cols / 4)..(r + 1) * (cols / 4)],
                                &wg_q2[sc_off + r * sc_row_bytes..sc_off + (r + 1) * sc_row_bytes],
                                &mut wg_deq[r * cols..(r + 1) * cols],
                            );
                            aegon_core::quant::dequantize_row_q2_g64(
                                &wu_q2[r * (cols / 4)..(r + 1) * (cols / 4)],
                                &wu_q2[sc_off + r * sc_row_bytes..sc_off + (r + 1) * sc_row_bytes],
                                &mut wu_deq[r * cols..(r + 1) * cols],
                            );
                        } else {
                            aegon_core::quant::dequantize_row_q2_g32(
                                &wg_q2[r * (cols / 4)..(r + 1) * (cols / 4)],
                                &wg_q2[sc_off + r * sc_row_bytes..sc_off + (r + 1) * sc_row_bytes],
                                &mut wg_deq[r * cols..(r + 1) * cols],
                            );
                            aegon_core::quant::dequantize_row_q2_g32(
                                &wu_q2[r * (cols / 4)..(r + 1) * (cols / 4)],
                                &wu_q2[sc_off + r * sc_row_bytes..sc_off + (r + 1) * sc_row_bytes],
                                &mut wu_deq[r * cols..(r + 1) * cols],
                            );
                        }
                    }

                    let max_batch = *batches.iter().max().unwrap();
                    let mut x_host = vec![0.0f32; max_batch * cols];
                    let mut x_rot_host = vec![0.0f32; max_batch * cols];
                    for t in 0..max_batch {
                        for c in 0..cols {
                            let tf = t as f32;
                            let cf = c as f32;
                            x_host[t * cols + c] = ((tf * 0.371 + cf * 0.193).cos()
                                + 0.35 * (tf * 0.613 - cf * 0.117).sin())
                                * 0.85;
                        }
                        x_rot_host[t * cols..(t + 1) * cols]
                            .copy_from_slice(&x_host[t * cols..(t + 1) * cols]);
                        if had_log2 > 0 {
                            aegon_core::quant::fwht_inplace(
                                &mut x_rot_host[t * cols..(t + 1) * cols],
                                had_log2,
                            );
                        }
                    }
                    let mut ple_host = vec![0.0f32; rows];
                    for r in 0..rows {
                        ple_host[r] = (((r * 19 + 7) % 103) as f32 - 51.0) * 0.025;
                    }

                    let w_buf = vk.upload_device_buffer(&slab_bytes).unwrap();
                    let act_elems = max_batch * cols * 2; // [x_unrot | x_rot]
                    let act_buf = vk.alloc_buffer(act_elems * 4, true).unwrap();
                    unsafe {
                        ptr::copy_nonoverlapping(
                            x_host.as_ptr() as *const u8,
                            act_buf.mapped,
                            max_batch * cols * 4,
                        );
                    }
                    let rot_off = (max_batch * cols) as u32;
                    let y_stride_pad = rows + 5;
                    let y_buf = vk
                        .alloc_buffer((max_batch * y_stride_pad + rows).max(rows * 2) * 4, true)
                        .unwrap();
                    let q_buf = vk.alloc_buffer(max_batch * n_q8 * 32, true).unwrap();
                    let m_buf = vk.alloc_buffer(max_batch * n_q8 * 8, true).unwrap();

                    // 1. Plain GEMV (alpha = 0.75 & 1.0) with online GPU FWHT when had_log2 > 0
                    let alpha = 0.75f32;
                    vk.begin_batch().unwrap();
                    let x_off = if had_log2 > 0 {
                        vk.cmd_fwht(&act_buf, &act_buf, 0, rot_off, cols as u32, had_log2)
                            .unwrap();
                        vk.barrier();
                        rot_off
                    } else {
                        0
                    };
                    vk.dispatch_mat_gemv(&w_buf, &mat_g, None, &act_buf, &y_buf, x_off / 4, 0, alpha, 0)
                        .unwrap();
                    vk.dispatch_mat_gemv(&w_buf, &mat_u, None, &act_buf, &y_buf, x_off / 4, rows as u32, 1.0, 0)
                        .unwrap();
                    vk.submit_and_wait().unwrap();

                    let y_gemv = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows * 2) };
                    let mut shape_gemv_err = 0.0f32;
                    for r in 0..rows {
                        let ref_g: f32 = (0..cols)
                            .map(|c| wg_deq[r * cols + c] * x_rot_host[c])
                            .sum::<f32>()
                            * alpha;
                        let ref_u: f32 = (0..cols)
                            .map(|c| wu_deq[r * cols + c] * x_rot_host[c])
                            .sum();
                        shape_gemv_err = shape_gemv_err
                            .max((y_gemv[r] - ref_g).abs())
                            .max((y_gemv[rows + r] - ref_u).abs());
                    }
                    worst_gemv = worst_gemv.max(shape_gemv_err);
                    assert!(
                        shape_gemv_err < 5e-4,
                        "{label} GEMV (had={had_log2}, {rows}x{cols}) max_err={shape_gemv_err}"
                    );

                    // 2. GEMV + PLE gelu_tanh epilogue (add_to_y > 0)
                    unsafe {
                        ptr::copy_nonoverlapping(
                            ple_host.as_ptr() as *const u8,
                            y_buf.mapped.add(rows * 4),
                            rows * 4,
                        );
                    }
                    vk.begin_batch().unwrap();
                    vk.dispatch_mat_gemv(
                        &w_buf,
                        &mat_g,
                        None,
                        &act_buf,
                        &y_buf,
                        x_off / 4,
                        0,
                        1.0,
                        rows as u32,
                    )
                    .unwrap();
                    vk.submit_and_wait().unwrap();
                    let y_ple = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
                    let mut shape_ple_err = 0.0f32;
                    for r in 0..rows {
                        let v: f32 = (0..cols).map(|c| wg_deq[r * cols + c] * x_rot_host[c]).sum();
                        let inner = (0.79788456f32 * (v + 0.044715f32 * v * v * v)).clamp(-10.0, 10.0);
                        let ref_v = (0.5f32 * v * (1.0 + inner.tanh())) * ple_host[r];
                        shape_ple_err = shape_ple_err.max((y_ple[r] - ref_v).abs());
                    }
                    worst_ple = worst_ple.max(shape_ple_err);
                    assert!(
                        shape_ple_err < 5e-4,
                        "{label} GEMV+PLE (had={had_log2}, {rows}x{cols}) max_err={shape_ple_err}"
                    );

                    // 3. Fused GEMV+GLU (mode = 0 SiLU & mode = 1 GeLU_tanh)
                    for mode in [0u32, 1u32] {
                        vk.begin_batch().unwrap();
                        vk.dispatch_mat_gemv_glu(
                            &w_buf,
                            &mat_g,
                            &mat_u,
                            &act_buf,
                            &y_buf,
                            x_off / 4,
                            0,
                            rows as u32,
                            mode,
                        )
                        .unwrap();
                        vk.submit_and_wait().unwrap();
                        let y_glu = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, rows) };
                        let mut shape_glu_err = 0.0f32;
                        for r in 0..rows {
                            let g: f32 = (0..cols).map(|c| wg_deq[r * cols + c] * x_rot_host[c]).sum();
                            let u: f32 = (0..cols).map(|c| wu_deq[r * cols + c] * x_rot_host[c]).sum();
                            let ref_v = if mode == 0 {
                                (g / (1.0 + (-g.clamp(-20.0, 20.0)).exp())) * u
                            } else {
                                let c = (0.7978845608f32 * (g + 0.044715f32 * g * g * g)).clamp(-10.0, 10.0);
                                (0.5f32 * g * (1.0 + c.tanh())) * u
                            };
                            shape_glu_err = shape_glu_err.max((y_glu[r] - ref_v).abs());
                        }
                        if mode == 0 {
                            worst_glu_silu = worst_glu_silu.max(shape_glu_err);
                        } else {
                            worst_glu_gelu = worst_glu_gelu.max(shape_glu_err);
                        }
                        assert!(
                            shape_glu_err < 5e-4,
                            "{label} GLU (had={had_log2}, mode={mode}, {rows}x{cols}) max_err={shape_glu_err}"
                        );
                    }

                    // 4. Batched DP4A GEMM (prepare_batch_input fuses FWHT + Q8_G32 quant!) vs CPU kernels
                    let mut xq = vec![0i8; cols];
                    let mut xsc = vec![0.0f32; n_q8];
                    let mut xsum = vec![0i32; n_q8];
                    let mut cpu_ref = vec![0.0f32; rows];
                    for &batch in batches {
                        let stride = if batch == 37 { y_stride_pad } else { rows };
                        vk.begin_batch().unwrap();
                        let gx = vk
                            .prepare_batch_input(
                                &act_buf,
                                &q_buf,
                                &m_buf,
                                0,
                                rot_off,
                                cols as u32,
                                batch as u32,
                                had_log2,
                                &[&mat_u],
                            )
                            .unwrap();
                        vk.dispatch_mat_gemm(
                            &w_buf,
                            &mat_u,
                            None,
                            &act_buf,
                            &q_buf,
                            &m_buf,
                            &y_buf,
                            gx,
                            0,
                            batch as u32,
                            stride as u32,
                        )
                        .unwrap();
                        vk.submit_and_wait().unwrap();

                        let y_got = unsafe {
                            std::slice::from_raw_parts(y_buf.mapped as *const f32, batch * stride)
                        };
                        let q_gpu = unsafe {
                            std::slice::from_raw_parts(q_buf.mapped as *const i8, batch * cols)
                        };
                        let m_gpu = unsafe {
                            std::slice::from_raw_parts(m_buf.mapped as *const f32, batch * n_q8 * 2)
                        };
                        let mut batch_err_cpu = 0.0f32;
                        let mut batch_err_exact = 0.0f32;
                        for t in 0..batch {
                            aegon_core::quant::quantize_act_q8_g32(
                                &x_rot_host[t * cols..(t + 1) * cols],
                                &mut xq,
                                &mut xsc,
                                &mut xsum,
                            );
                            if is_g64 {
                                aegon_cpu::kernels::q2_g64_gemv_pool(
                                    &pool, &wu_q2, rows, cols, &xq, &xsc, &xsum, &mut cpu_ref,
                                );
                            } else {
                                aegon_cpu::kernels::q2_g32_gemv_pool(
                                    &pool, &wu_q2, rows, cols, &xq, &xsc, &xsum, &mut cpu_ref,
                                );
                            }
                            for r in 0..rows {
                                batch_err_cpu = batch_err_cpu.max((y_got[t * stride + r] - cpu_ref[r]).abs());
                            }

                            if mat_u.needs_dp4a_quant(&vk, batch as u32) {
                                let mut xq_gpu = vec![0i8; cols];
                                let mut xsc_gpu = vec![0.0f32; n_q8];
                                let mut xsum_gpu = vec![0i32; n_q8];
                                for g in 0..n_q8 {
                                    xsc_gpu[g] = m_gpu[(t * n_q8 + g) * 2];
                                    let mut s = 0i32;
                                    for j in 0..32 {
                                        let v = q_gpu[t * cols + g * 32 + j];
                                        xq_gpu[g * 32 + j] = v;
                                        s += v as i32;
                                    }
                                    xsum_gpu[g] = s;
                                }
                                if is_g64 {
                                    aegon_cpu::kernels::q2_g64_gemv_pool(
                                        &pool, &wu_q2, rows, cols, &xq_gpu, &xsc_gpu, &xsum_gpu, &mut cpu_ref,
                                    );
                                } else {
                                    aegon_cpu::kernels::q2_g32_gemv_pool(
                                        &pool, &wu_q2, rows, cols, &xq_gpu, &xsc_gpu, &xsum_gpu, &mut cpu_ref,
                                    );
                                }
                                for r in 0..rows {
                                    batch_err_exact =
                                        batch_err_exact.max((y_got[t * stride + r] - cpu_ref[r]).abs());
                                }
                            }
                        }
                        worst_gemm_cpu = worst_gemm_cpu.max(batch_err_cpu);
                        worst_gemm_exact = worst_gemm_exact.max(batch_err_exact);
                        assert!(
                            batch_err_exact < 5e-4,
                            "{label} DP4A GEMM exact (had={had_log2}, {rows}x{cols}, b={batch}) max_err={batch_err_exact}"
                        );
                        assert!(
                            batch_err_cpu < 5e-3,
                            "{label} DP4A GEMM vs CPU Q8 (had={had_log2}, {rows}x{cols}, b={batch}) max_err={batch_err_cpu}"
                        );
                    }

                    vk.free_buffer(w_buf);
                    vk.free_buffer(act_buf);
                    vk.free_buffer(y_buf);
                    vk.free_buffer(q_buf);
                    vk.free_buffer(m_buf);
                }
            }

            eprintln!(
                "Vulkan {label} accuracy PASS (had=0,6,7): gemv={worst_gemv:.2e}, ple={worst_ple:.2e}, glu_silu={worst_glu_silu:.2e}, glu_gelu={worst_glu_gelu:.2e}, dp4a_vs_cpu_q8={worst_gemm_cpu:.2e}, dp4a_vs_gpu_q8={worst_gemm_exact:.2e}"
            );
        }
    }

    #[test]
    fn vk_kv_vhf_export_import_bit_exact_random_and_edges() {
        use aegon_core::handoff::{
            f16_head_major_to_q8g32, f32_to_f16_fast, pack_f16_to_vhf_bytes,
            q8g32_to_f16_head_major,
        };

        let vk = match VkContext::new() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[skip] no Vulkan device: {e}");
                return;
            }
        };
        assert!(vk.has_kv_vhf_pipelines(), "kv_vhf pipelines should compile on Vulkan 1.1+");
        assert!(vk.max_storage_buffer_range >= 128 * 1024 * 1024);
        assert!(vk.max_push_constants_size >= 128);
        assert!(vk.min_storage_buffer_offset_alignment.is_power_of_two());
        assert!(vk.non_coherent_atom_size.is_power_of_two());

        struct Rng(u64);
        impl Rng {
            fn next_u32(&mut self) -> u32 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (self.0 >> 32) as u32
            }
            fn next_f16_finite(&mut self) -> u16 {
                let raw = (self.next_u32() & 0xFFFF) as u16;
                if (raw & 0x7C00) == 0x7C00 {
                    raw & !0x0400 // turn Inf/NaN into finite
                } else {
                    raw
                }
            }
        }
        let mut rng = Rng(0xA360_1234_5678_9ABC);

        // --- 1. Exhaustive edge-value groups for BOTH Import (Vhf -> Q8_G32) and Export (Q8_G32 -> Vhf) ---
        let n_kv = 2usize;
        let hd = 256usize;
        let cap = 32usize;
        let pos = 19usize; // partial lane/WG blocks
        let kv_dim = n_kv * hd;
        let q8_words = cap * (kv_dim / 4);
        let sc_words = cap * (kv_dim / 64);

        let mut lin_f16 = vec![0u16; n_kv * cap * hd];
        // Fill random finite FP16 across all live slots first.
        for v in &mut lin_f16 {
            *v = rng.next_f16_finite();
        }

        // Inject targeted edge-case 32-element groups into head 0, slots 0..16:
        let set_group = |buf: &mut [u16], h: usize, slot: usize, grp: usize, vals: &[u16; 32]| {
            let o = (h * cap + slot) * hd + grp * 32;
            buf[o..o + 32].copy_from_slice(vals);
        };
        // Group 0: all +0.0
        set_group(&mut lin_f16, 0, 0, 0, &[0x0000; 32]);
        // Group 1: all -0.0
        set_group(&mut lin_f16, 0, 0, 1, &[0x8000; 32]);
        // Group 2: mixed +0.0 / -0.0
        let mut g_z = [0u16; 32];
        for i in 0..32 {
            g_z[i] = if i & 1 == 0 { 0x0000 } else { 0x8000 };
        }
        set_group(&mut lin_f16, 0, 0, 2, &g_z);
        // Group 3: all tiny positive subnormals (0x0001..0x0020) -> subnormal amax!
        let mut g_den = [0u16; 32];
        for i in 0..32 {
            g_den[i] = (i as u16) + 1;
        }
        set_group(&mut lin_f16, 0, 0, 3, &g_den);
        // Group 4: mixed +/- subnormals up to 0x03FF / 0x83FF
        let mut g_den2 = [0u16; 32];
        for i in 0..32 {
            let mag = if i == 31 { 0x03FF } else { ((i * 31 + 1) as u16) & 0x03FF };
            g_den2[i] = mag | if i & 1 == 1 { 0x8000 } else { 0 };
        }
        set_group(&mut lin_f16, 0, 0, 4, &g_den2);
        // Group 5: +-max (65504.0 = 0x7BFF, -65504.0 = 0xFBFF) + subnormals + zeros
        let mut g_max = [0u16; 32];
        for i in 0..32 {
            g_max[i] = match i % 5 {
                0 => 0x7BFF,
                1 => 0xFBFF,
                2 => 0x0001,
                3 => 0x8001,
                _ => 0x0000,
            };
        }
        set_group(&mut lin_f16, 0, 0, 5, &g_max);
        // Group 6: all-equal groups (positive normal, negative normal, subnormal, max)
        set_group(&mut lin_f16, 0, 0, 6, &[f32_to_f16_fast(1.375); 32]);
        set_group(&mut lin_f16, 0, 0, 7, &[f32_to_f16_fast(-0.3); 32]);
        set_group(&mut lin_f16, 0, 1, 0, &[0x0001; 32]);
        set_group(&mut lin_f16, 0, 1, 1, &[0xFBFF; 32]);
        // Group: all NaN (qNaN, sNaN, -NaN)
        let mut g_nan = [0x7E00u16; 32];
        for i in 0..32 {
            g_nan[i] = match i % 3 {
                0 => 0x7E00,
                1 => 0x7C01,
                _ => 0xFE01,
            };
        }
        set_group(&mut lin_f16, 0, 1, 2, &g_nan);
        // Group: mixed NaN + finite values (NaN must be ignored in amax and quantized to 0!)
        let mut g_nan_mix = [f32_to_f16_fast(2.5); 32];
        g_nan_mix[0] = 0x7E00;
        g_nan_mix[7] = 0xFE01;
        g_nan_mix[15] = f32_to_f16_fast(-4.0);
        g_nan_mix[31] = 0x7C01;
        set_group(&mut lin_f16, 0, 1, 3, &g_nan_mix);
        // Group: +-Inf mixed with finite (amax=+Inf -> inv=0 -> all codes 0, sc=0x7C00)
        let mut g_inf = [f32_to_f16_fast(1.0); 32];
        g_inf[3] = 0x7C00;
        g_inf[9] = 0xFC00;
        set_group(&mut lin_f16, 0, 1, 4, &g_inf);
        // Groups: exact halfway ties (k + 0.5) / 127 * amax across even/odd k, +/-!
        // With amax = 127.0 (exact in FP16 = 0x57F0!), value (k + 0.5) is exact in FP16 for k <= 126!
        let mut g_ties_pos = [0u16; 32];
        let mut g_ties_neg = [0u16; 32];
        g_ties_pos[0] = f32_to_f16_fast(127.0);
        g_ties_neg[0] = f32_to_f16_fast(-127.0);
        for i in 1..32 {
            g_ties_pos[i] = f32_to_f16_fast((i as f32) - 0.5); // 0.5, 1.5, 2.5, ..., 30.5
            g_ties_neg[i] = f32_to_f16_fast(-((i as f32) - 0.5)); // -0.5, -1.5, ..., -30.5
        }
        set_group(&mut lin_f16, 0, 1, 5, &g_ties_pos);
        set_group(&mut lin_f16, 0, 1, 6, &g_ties_neg);
        // Non-power-of-two amax values (e.g. 3.0, 7.0, 0.3, 65504.0) to stress exact_f16_inv
        let mut g_npt = [0u16; 32];
        g_npt[0] = f32_to_f16_fast(3.0);
        for i in 1..32 {
            g_npt[i] = f32_to_f16_fast(((i as f32) - 16.0) * (3.0 / 16.0));
        }
        set_group(&mut lin_f16, 0, 1, 7, &g_npt);

        // Pack into HVX Vhf bytes
        let mut vhf_in = vec![0u8; n_kv * cap * hd * 2];
        pack_f16_to_vhf_bytes(&lin_f16, &mut vhf_in);

        // CPU reference Import: Vhf (lin_f16) -> Q8_G32
        let mut ref_q8 = vec![0u32; q8_words];
        let mut ref_sc = vec![0u32; sc_words];
        f16_head_major_to_q8g32(&lin_f16, n_kv, hd, cap, false, cap, false, 0..pos, &mut ref_q8, &mut ref_sc);

        // GPU Import with non-zero aligned SSBO offsets!
        let align = (vk.min_storage_buffer_offset_alignment as usize).max(128);
        let in_off = align;
        let kv_off = align;
        let in_host = vk.alloc_host_cached_buffer(in_off + vhf_in.len()).unwrap();
        let kv_host = vk.alloc_host_cached_buffer(kv_off + (q8_words + sc_words) * 4).unwrap();
        unsafe {
            ptr::write_bytes(kv_host.buf.mapped, 0xCC, kv_off + (q8_words + sc_words) * 4);
            ptr::copy_nonoverlapping(vhf_in.as_ptr(), in_host.buf.mapped.add(in_off), vhf_in.len());
        }
        vk.flush_host_buf(&in_host, in_off, vhf_in.len()).unwrap();

        vk.begin_batch().unwrap();
        vk.cmd_kv_import_vhf(
            &in_host.buf,
            in_off as u64,
            vhf_in.len() as u64,
            &kv_host.buf,
            kv_off as u64,
            ((q8_words + sc_words) * 4) as u64,
            &KvImportVhfPush {
                in_off: 0,
                q8_off: 0,
                sc_off: q8_words as u32,
                n_kv: n_kv as u32,
                hd: hd as u32,
                src_cap: cap as u32,
                src_sliding: 0,
                src_head_stride: cap as u32,
                dst_cap: cap as u32,
                dst_sliding: 0,
                pos_start: 0,
                pos_count: pos as u32,
            },
        )
        .unwrap();
        vk.submit_and_wait().unwrap();
        vk.invalidate_host_buf(&kv_host, kv_off, (q8_words + sc_words) * 4).unwrap();

        let gpu_kv = unsafe {
            std::slice::from_raw_parts(kv_host.buf.mapped.add(kv_off) as *const u32, q8_words + sc_words)
        };
        let gpu_q8 = &gpu_kv[..q8_words];
        let gpu_sc = &gpu_kv[q8_words..];

        let live_q8_words = pos * (kv_dim / 4);
        let live_sc_words = pos * (kv_dim / 64);
        for i in 0..live_sc_words {
            assert_eq!(
                gpu_sc[i], ref_sc[i],
                "GPU import sc word mismatch at {i}: gpu=0x{:08x} ref=0x{:08x}",
                gpu_sc[i], ref_sc[i]
            );
        }
        for i in 0..live_q8_words {
            assert_eq!(
                gpu_q8[i], ref_q8[i],
                "GPU import q8 word mismatch at {i}: gpu=0x{:08x} ref=0x{:08x}",
                gpu_q8[i], ref_q8[i]
            );
        }

        // --- 2. Export (Q8_G32 -> Vhf) with edge q8=-128, subnormal/zero/max scales + SWA wrap & odd hd ---
        // Test multiple shapes: hd=64 (1 block), hd=192 (3 blocks), hd=256 (4 blocks), hd=512 (8 blocks)
        // and multiple ring/linear & cap mismatch scenarios!
        let cases: &[(usize, usize, usize, bool, usize, bool, usize)] = &[
            // (n_kv, hd, src_cap, src_sliding, dst_cap, dst_sliding, pos)
            (1, 64, 32, false, 32, false, 1),
            (2, 64, 32, false, 32, false, 7),
            (1, 192, 64, false, 64, false, 63),
            (2, 256, 640, true, 544, true, 37),    // SWA before wrap
            (2, 256, 640, true, 544, true, 544),   // SWA exact dst_cap
            (2, 256, 640, true, 544, true, 545),   // SWA +1 wrap
            (2, 256, 640, true, 544, true, 700),   // SWA wrapped beyond src_cap
            (2, 256, 640, true, 544, true, 1283),  // SWA multi-wrap
            (2, 256, 544, true, 640, true, 700),   // Hex -> Vk SWA wrap (src_cap < dst_cap)
            (2, 512, 16, true, 16, true, 37),      // small cap multi-wrap, hd=512
            (4, 256, 130, false, 130, false, 129), // Qwen3.5-4B n_kv=4 partial block
        ];

        for &(cn_kv, chd, src_cap, src_sl, dst_cap, dst_sl, cpos) in cases {
            let ckv_dim = cn_kv * chd;
            let cq8_w = src_cap * (ckv_dim / 4);
            let csc_w = src_cap * (ckv_dim / 64);
            let mut src_q8 = vec![0u32; cq8_w];
            let mut src_sc = vec![0u32; csc_w];
            for w in &mut src_q8 {
                *w = rng.next_u32();
            }
            // Inject -128 (0x80) bytes and zero bytes into slot 0 to verify clamp(-127)
            src_q8[0] = 0x80_81_7F_00;
            for w in &mut src_sc {
                let lo = rng.next_f16_finite() & 0x7FFF;
                let hi = rng.next_f16_finite() & 0x7FFF;
                *w = (lo as u32) | ((hi as u32) << 16);
            }
            // Edge scales: zero (0x0000), smallest subnormal (0x0001), largest subnormal (0x03FF), max finite (0x7BFF)
            src_sc[0] = 0x0001_0000;
            if src_sc.len() > 1 {
                src_sc[1] = 0x7BFF_03FF;
            }

            let src_start = if src_sl { cpos.saturating_sub(src_cap) } else { 0 };
            let dst_start = if dst_sl { cpos.saturating_sub(dst_cap) } else { 0 };
            let live_start = src_start.max(dst_start);
            let live_range = live_start..cpos;
            let dst_stride = if dst_sl { cpos.min(dst_cap) } else { cpos };

            // CPU reference Export: Q8_G32 -> canonical f16 -> Vhf bytes
            let mut ref_f16 = vec![0u16; cn_kv * dst_cap * chd];
            q8g32_to_f16_head_major(
                &src_q8, &src_sc, cn_kv, chd, src_cap, src_sl, dst_cap, dst_sl, live_range.clone(),
                &mut ref_f16,
            );
            let mut ref_vhf = vec![0u8; cn_kv * dst_stride * chd * 2];
            for h in 0..cn_kv {
                for p in live_range.clone() {
                    let ds = if dst_sl { p % dst_cap } else { p };
                    let fo = (h * dst_cap + ds) * chd;
                    let vo = (h * dst_stride + ds) * chd * 2;
                    pack_f16_to_vhf_bytes(&ref_f16[fo..fo + chd], &mut ref_vhf[vo..vo + chd * 2]);
                }
            }

            // GPU Export
            let kv_b = vk.alloc_host_cached_buffer((cq8_w + csc_w) * 4).unwrap();
            let out_b = vk.alloc_host_cached_buffer(ref_vhf.len()).unwrap();
            unsafe {
                ptr::copy_nonoverlapping(src_q8.as_ptr() as *const u8, kv_b.buf.mapped, cq8_w * 4);
                ptr::copy_nonoverlapping(src_sc.as_ptr() as *const u8, kv_b.buf.mapped.add(cq8_w * 4), csc_w * 4);
                ptr::write_bytes(out_b.buf.mapped, 0xA5, ref_vhf.len());
            }
            vk.flush_host_buf(&kv_b, 0, (cq8_w + csc_w) * 4).unwrap();

            vk.begin_batch().unwrap();
            vk.cmd_kv_export_vhf(
                &kv_b.buf,
                0,
                ((cq8_w + csc_w) * 4) as u64,
                &out_b.buf,
                0,
                ref_vhf.len() as u64,
                &KvExportVhfPush {
                    q8_off: 0,
                    sc_off: cq8_w as u32,
                    out_off: 0,
                    n_kv: cn_kv as u32,
                    hd: chd as u32,
                    src_cap: src_cap as u32,
                    src_sliding: u32::from(src_sl),
                    dst_cap: dst_cap as u32,
                    dst_sliding: u32::from(dst_sl),
                    dst_head_stride: dst_stride as u32,
                    pos_start: live_start as u32,
                    pos_count: live_range.len() as u32,
                },
            )
            .unwrap();
            vk.submit_and_wait().unwrap();
            vk.invalidate_host_buf(&out_b, 0, ref_vhf.len()).unwrap();

            let gpu_vhf = unsafe { std::slice::from_raw_parts(out_b.buf.mapped, ref_vhf.len()) };
            for h in 0..cn_kv {
                for p in live_range.clone() {
                    let ds = if dst_sl { p % dst_cap } else { p };
                    let vo = (h * dst_stride + ds) * chd * 2;
                    assert_eq!(
                        &gpu_vhf[vo..vo + chd * 2],
                        &ref_vhf[vo..vo + chd * 2],
                        "GPU export Vhf bit mismatch: n_kv={cn_kv} hd={chd} ({src_cap},{src_sl})->({dst_cap},{dst_sl}) pos={cpos} h={h} p={p}"
                    );
                }
            }

            // Also roundtrip that exact GPU-exported Vhf through GPU Import into a fresh Q8_G32 buffer
            // and verify bit-for-bit equality against CPU f16_head_major_to_q8g32!
            let dq8_w = dst_cap * (ckv_dim / 4);
            let dsc_w = dst_cap * (ckv_dim / 64);
            let mut ref_imp_q8 = vec![0u32; dq8_w];
            let mut ref_imp_sc = vec![0u32; dsc_w];
            f16_head_major_to_q8g32(
                &ref_f16, cn_kv, chd, dst_cap, dst_sl, dst_cap, dst_sl, live_range.clone(),
                &mut ref_imp_q8, &mut ref_imp_sc,
            );

            let imp_kv_b = vk.alloc_host_cached_buffer((dq8_w + dsc_w) * 4).unwrap();
            unsafe { ptr::write_bytes(imp_kv_b.buf.mapped, 0x55, (dq8_w + dsc_w) * 4); }
            vk.flush_host_buf(&out_b, 0, ref_vhf.len()).unwrap();
            vk.begin_batch().unwrap();
            vk.cmd_kv_import_vhf(
                &out_b.buf,
                0,
                ref_vhf.len() as u64,
                &imp_kv_b.buf,
                0,
                ((dq8_w + dsc_w) * 4) as u64,
                &KvImportVhfPush {
                    in_off: 0,
                    q8_off: 0,
                    sc_off: dq8_w as u32,
                    n_kv: cn_kv as u32,
                    hd: chd as u32,
                    src_cap: dst_cap as u32,
                    src_sliding: u32::from(dst_sl),
                    src_head_stride: dst_stride as u32,
                    dst_cap: dst_cap as u32,
                    dst_sliding: u32::from(dst_sl),
                    pos_start: live_start as u32,
                    pos_count: live_range.len() as u32,
                },
            )
            .unwrap();
            vk.submit_and_wait().unwrap();
            vk.invalidate_host_buf(&imp_kv_b, 0, (dq8_w + dsc_w) * 4).unwrap();

            let got_imp = unsafe {
                std::slice::from_raw_parts(imp_kv_b.buf.mapped as *const u32, dq8_w + dsc_w)
            };
            let q8_row_w = ckv_dim / 4;
            let sc_row_w = ckv_dim / 64;
            for p in live_range.clone() {
                let ds = if dst_sl { p % dst_cap } else { p };
                assert_eq!(
                    &got_imp[dq8_w + ds * sc_row_w..dq8_w + (ds + 1) * sc_row_w],
                    &ref_imp_sc[ds * sc_row_w..(ds + 1) * sc_row_w],
                    "GPU roundtrip import sc mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
                );
                assert_eq!(
                    &got_imp[ds * q8_row_w..(ds + 1) * q8_row_w],
                    &ref_imp_q8[ds * q8_row_w..(ds + 1) * q8_row_w],
                    "GPU roundtrip import q8 mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
                );
            }

            vk.free_host_buffer(kv_b);
            vk.free_host_buffer(out_b);
            vk.free_host_buffer(imp_kv_b);
        }

        let (cached, coherent) = (in_host.is_cached, in_host.is_coherent);
        vk.free_host_buffer(in_host);
        vk.free_host_buffer(kv_host);
        eprintln!(
            "Vulkan KV Vhf export/import bit-exact PASS (host_cached={cached}, host_coherent={coherent}, all edge groups + {} shape/wrap cases)",
            cases.len()
        );
    }

    #[test]
    fn vk_kv_q8_export_import_bit_exact_random_and_edges() {
        use aegon_core::handoff::{
            kv_q8_scale_offset, kv_q8_tensor_bytes, q8g32_head_to_slot_major,
            q8g32_slot_to_head_major,
        };
        let vk = match VkContext::new() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[skip] vk_kv_q8_export_import_bit_exact_random_and_edges: {e}");
                return;
            }
        };
        assert!(vk.has_kv_q8_pipelines(), "vk_kv_export_q8 / vk_kv_import_q8 must compile on Vulkan 1.1");

        struct Rng(u64);
        impl Rng {
            fn next_u32(&mut self) -> u32 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (self.0 >> 32) as u32
            }
        }
        let mut rng = Rng(0xA360_0832_C0DE_0001);

        let cases: &[(usize, usize, usize, bool, usize, bool, usize)] = &[
            // (n_kv, hd, src_cap, src_sliding, dst_cap, dst_sliding, pos)
            (1, 64, 32, false, 32, false, 1),
            (2, 64, 32, false, 32, false, 7),
            (1, 128, 48, false, 64, false, 48),
            (1, 192, 64, false, 64, false, 63),
            (2, 256, 640, true, 544, true, 37),    // SWA before wrap
            (2, 256, 640, true, 544, true, 544),   // SWA exact dst_cap
            (2, 256, 640, true, 544, true, 545),   // SWA +1 wrap
            (2, 256, 640, true, 544, true, 700),   // SWA wrapped beyond src_cap
            (2, 256, 640, true, 544, true, 1283),  // SWA multi-wrap
            (2, 256, 544, true, 640, true, 700),   // Hex -> Vk SWA wrap (src_cap < dst_cap)
            (2, 512, 16, true, 16, true, 37),      // small cap multi-wrap, hd=512
            (4, 256, 130, false, 130, false, 129), // Qwen3.5-4B n_kv=4 partial block
        ];

        let align = (vk.min_storage_buffer_offset_alignment as usize).max(128);
        for &(cn_kv, chd, src_cap, src_sl, dst_cap, dst_sl, cpos) in cases {
            let ckv_dim = cn_kv * chd;
            let cq8_w = src_cap * (ckv_dim / 4);
            let csc_w = src_cap * (ckv_dim / 64);
            let mut src_q8: Vec<u32> = (0..cq8_w).map(|_| rng.next_u32()).collect();
            let mut src_sc: Vec<u32> = (0..csc_w).map(|_| rng.next_u32()).collect();
            // Inject edge byte patterns (-128, -127, 127, 0) and edge scale bit patterns
            src_q8[0] = 0x80_81_7F_00;
            src_sc[0] = 0x7FFF_0000;

            let src_start = if src_sl { cpos.saturating_sub(src_cap) } else { 0 };
            let dst_start = if dst_sl { cpos.saturating_sub(dst_cap) } else { 0 };
            let live_start = src_start.max(dst_start);
            let live_range = live_start..cpos;
            let dst_stride = if dst_sl { cpos.min(dst_cap) } else { cpos };

            // CPU reference Export: slot-major -> head-major (with stride = dst_stride)
            let mut ref_q = vec![0u8; cn_kv * dst_stride * chd];
            let mut ref_sc = vec![0u16; cn_kv * dst_stride * (chd / 32)];
            // Note: q8g32_slot_to_head_major uses dst_cap as head stride; verify per-live-slot match!
            let mut ref_q_full = vec![0u8; cn_kv * dst_cap * chd];
            let mut ref_sc_full = vec![0u16; cn_kv * dst_cap * (chd / 32)];
            q8g32_slot_to_head_major(
                &src_q8,
                &src_sc,
                cn_kv,
                chd,
                src_cap,
                src_sl,
                dst_cap,
                dst_sl,
                live_range.clone(),
                &mut ref_q_full,
                &mut ref_sc_full,
            );
            for h in 0..cn_kv {
                for p in live_range.clone() {
                    let ds = if dst_sl { p % dst_cap } else { p };
                    let s_q = (h * dst_cap + ds) * chd;
                    let d_q = (h * dst_stride + ds) * chd;
                    ref_q[d_q..d_q + chd].copy_from_slice(&ref_q_full[s_q..s_q + chd]);
                    let s_s = (h * dst_cap + ds) * (chd / 32);
                    let d_s = (h * dst_stride + ds) * (chd / 32);
                    ref_sc[d_s..d_s + chd / 32].copy_from_slice(&ref_sc_full[s_s..s_s + chd / 32]);
                }
            }

            let out_sc_off = kv_q8_scale_offset(cn_kv, dst_stride, chd);
            let out_bytes = kv_q8_tensor_bytes(cn_kv, dst_stride, chd);
            let kv_b = vk.alloc_host_cached_buffer(align + (cq8_w + csc_w) * 4).unwrap();
            let out_b = vk.alloc_host_cached_buffer(align + out_bytes).unwrap();
            unsafe {
                ptr::copy_nonoverlapping(src_q8.as_ptr() as *const u8, kv_b.buf.mapped.add(align), cq8_w * 4);
                ptr::copy_nonoverlapping(src_sc.as_ptr() as *const u8, kv_b.buf.mapped.add(align + cq8_w * 4), csc_w * 4);
                ptr::write_bytes(out_b.buf.mapped, 0xA5, align + out_bytes);
            }
            vk.flush_host_buf(&kv_b, align, (cq8_w + csc_w) * 4).unwrap();

            vk.begin_batch().unwrap();
            vk.cmd_kv_export_q8(
                &kv_b.buf,
                align as u64,
                ((cq8_w + csc_w) * 4) as u64,
                &out_b.buf,
                align as u64,
                out_bytes as u64,
                &KvExportQ8Push {
                    q8_off: 0,
                    sc_off: cq8_w as u32,
                    out_q8_off: 0,
                    out_sc_off: (out_sc_off / 4) as u32,
                    n_kv: cn_kv as u32,
                    hd: chd as u32,
                    src_cap: src_cap as u32,
                    src_sliding: u32::from(src_sl),
                    dst_cap: dst_cap as u32,
                    dst_sliding: u32::from(dst_sl),
                    dst_head_stride: dst_stride as u32,
                    pos_start: live_start as u32,
                    pos_count: live_range.len() as u32,
                },
            )
            .unwrap();
            vk.submit_and_wait().unwrap();
            vk.invalidate_host_buf(&out_b, align, out_bytes).unwrap();

            let gpu_out = unsafe { std::slice::from_raw_parts(out_b.buf.mapped.add(align), out_bytes) };
            let gpu_q = &gpu_out[..cn_kv * dst_stride * chd];
            let gpu_sc_bytes = &gpu_out[out_sc_off..out_sc_off + cn_kv * dst_stride * (chd / 16)];
            let ref_sc_bytes = unsafe {
                std::slice::from_raw_parts(ref_sc.as_ptr() as *const u8, ref_sc.len() * 2)
            };
            for h in 0..cn_kv {
                for p in live_range.clone() {
                    let ds = if dst_sl { p % dst_cap } else { p };
                    let qo = (h * dst_stride + ds) * chd;
                    let so = (h * dst_stride + ds) * (chd / 16);
                    assert_eq!(
                        &gpu_q[qo..qo + chd],
                        &ref_q[qo..qo + chd],
                        "GPU Q8 export q mismatch: n_kv={cn_kv} hd={chd} ({src_cap},{src_sl})->({dst_cap},{dst_sl}) pos={cpos} h={h} p={p}"
                    );
                    assert_eq!(
                        &gpu_sc_bytes[so..so + chd / 16],
                        &ref_sc_bytes[so..so + chd / 16],
                        "GPU Q8 export sc mismatch: n_kv={cn_kv} hd={chd} ({src_cap},{src_sl})->({dst_cap},{dst_sl}) pos={cpos} h={h} p={p}"
                    );
                }
            }

            // Roundtrip through GPU Import into a fresh slot-major Q8_G32 buffer and verify
            // bit-for-bit equality against BOTH the original live rows AND CPU q8g32_head_to_slot_major!
            let dq8_w = src_cap * (ckv_dim / 4);
            let dsc_w = src_cap * (ckv_dim / 64);
            let mut ref_imp_q8 = vec![0u32; dq8_w];
            let mut ref_imp_sc = vec![0u32; dsc_w];
            q8g32_head_to_slot_major(
                &ref_q_full,
                &ref_sc_full,
                cn_kv,
                chd,
                dst_cap,
                dst_sl,
                src_cap,
                src_sl,
                live_range.clone(),
                &mut ref_imp_q8,
                &mut ref_imp_sc,
            );

            let imp_kv_b = vk.alloc_host_cached_buffer(align + (dq8_w + dsc_w) * 4).unwrap();
            unsafe { ptr::write_bytes(imp_kv_b.buf.mapped, 0x55, align + (dq8_w + dsc_w) * 4); }
            vk.flush_host_buf(&out_b, align, out_bytes).unwrap();
            vk.begin_batch().unwrap();
            vk.cmd_kv_import_q8(
                &out_b.buf,
                align as u64,
                out_bytes as u64,
                &imp_kv_b.buf,
                align as u64,
                ((dq8_w + dsc_w) * 4) as u64,
                &KvImportQ8Push {
                    in_q8_off: 0,
                    in_sc_off: (out_sc_off / 4) as u32,
                    q8_off: 0,
                    sc_off: dq8_w as u32,
                    n_kv: cn_kv as u32,
                    hd: chd as u32,
                    src_cap: dst_cap as u32,
                    src_sliding: u32::from(dst_sl),
                    src_head_stride: dst_stride as u32,
                    dst_cap: src_cap as u32,
                    dst_sliding: u32::from(src_sl),
                    pos_start: live_start as u32,
                    pos_count: live_range.len() as u32,
                },
            )
            .unwrap();
            vk.submit_and_wait().unwrap();
            vk.invalidate_host_buf(&imp_kv_b, align, (dq8_w + dsc_w) * 4).unwrap();

            let got_imp = unsafe {
                std::slice::from_raw_parts(imp_kv_b.buf.mapped.add(align) as *const u32, dq8_w + dsc_w)
            };
            let q8_row_w = ckv_dim / 4;
            let sc_row_w = ckv_dim / 64;
            for p in live_range.clone() {
                let ss = if src_sl { p % src_cap } else { p };
                assert_eq!(
                    &got_imp[ss * q8_row_w..(ss + 1) * q8_row_w],
                    &src_q8[ss * q8_row_w..(ss + 1) * q8_row_w],
                    "GPU Q8 roundtrip vs original q8 mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
                );
                assert_eq!(
                    &got_imp[dq8_w + ss * sc_row_w..dq8_w + (ss + 1) * sc_row_w],
                    &src_sc[ss * sc_row_w..(ss + 1) * sc_row_w],
                    "GPU Q8 roundtrip vs original sc mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
                );
                assert_eq!(
                    &got_imp[ss * q8_row_w..(ss + 1) * q8_row_w],
                    &ref_imp_q8[ss * q8_row_w..(ss + 1) * q8_row_w],
                    "GPU Q8 roundtrip vs CPU ref q8 mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
                );
                assert_eq!(
                    &got_imp[dq8_w + ss * sc_row_w..dq8_w + (ss + 1) * sc_row_w],
                    &ref_imp_sc[ss * sc_row_w..(ss + 1) * sc_row_w],
                    "GPU Q8 roundtrip vs CPU ref sc mismatch: n_kv={cn_kv} hd={chd} pos={cpos} p={p}"
                );
            }

            vk.free_host_buffer(kv_b);
            vk.free_host_buffer(out_b);
            vk.free_host_buffer(imp_kv_b);
        }
        eprintln!(
            "Vulkan KV Q8 export/import bit-exact PASS ({} shape/wrap cases)",
            cases.len()
        );
    }

    #[test]
    fn test_qknorm_rope_mrope_matches_cpu() {
        let vk = match VkContext::new() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[test_qknorm_rope_mrope_matches_cpu] skipping: {e}");
                return;
            }
        };
        let n_heads = 4u32;
        let n_kv = 2u32;
        let hd = 256u32;
        let rotary_dim = 64u32;
        let sections = [11usize, 11, 10];
        let rope_theta = 10_000_000.0f32;
        let eps = 1e-6f32;
        let q_dim = (n_heads * hd) as usize;
        let kv_dim = (n_kv * hd) as usize;
        let ropes: &[[u32; 3]] = &[
            [3, 3, 3],
            [4, 4, 4],
            [4, 4, 5],
            [4, 5, 4],
            [4, 5, 6],
            [7, 7, 7],
        ];
        let batch = ropes.len();

        let q_in_off = 0u32;
        let k_in_off = (batch * q_dim) as u32;
        let v_in_off = k_in_off + (batch * kv_dim) as u32;
        let rope_off = v_in_off + (batch * kv_dim) as u32;
        let in_len = rope_off as usize + 2 + 3 * batch;

        let in_buf = vk.alloc_buffer(in_len * 4, true).unwrap();
        let param_buf = vk.alloc_buffer(hd as usize * 2 * 4, true).unwrap();
        let out_q8 = vk.alloc_buffer((batch * q_dim) * 4, true).unwrap();
        let out_f32 = vk.alloc_buffer(q_dim * 4, true).unwrap();
        let kv_cap = batch as u32;
        let q8_w = batch * (kv_dim / 4);
        let sc_w = batch * (kv_dim / 64);
        let kv_q8 = vk.alloc_buffer(2 * (q8_w + sc_w) * 4, true).unwrap();
        let kv_f32 = vk.alloc_buffer(2 * kv_dim * 4, true).unwrap();

        let mut host_in = vec![0.0f32; in_len];
        for i in 0..rope_off as usize {
            host_in[i] = (((i * 37 + 13) % 199) as f32 - 99.0) * 0.02;
        }
        host_in[rope_off as usize] = (3 * sections[1]) as f32;
        host_in[rope_off as usize + 1] = (3 * sections[2]) as f32;
        for (t, r) in ropes.iter().enumerate() {
            host_in[rope_off as usize + 2 + t * 3] = r[0] as f32;
            host_in[rope_off as usize + 2 + t * 3 + 1] = r[1] as f32;
            host_in[rope_off as usize + 2 + t * 3 + 2] = r[2] as f32;
        }
        let mut norms = vec![0.0f32; hd as usize * 2];
        for (i, v) in norms.iter_mut().enumerate() {
            *v = 0.7 + ((i * 19) % 41) as f32 * 0.015;
        }
        unsafe {
            ptr::copy_nonoverlapping(host_in.as_ptr() as *const u8, in_buf.mapped, in_len * 4);
            ptr::copy_nonoverlapping(norms.as_ptr() as *const u8, param_buf.mapped, norms.len() * 4);
        }

        // Dispatch batched vk_qknorm_rope_q8 with M-RoPE table
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_qknorm_rope_q8,
            &[&in_buf, &param_buf, &out_q8, &kv_q8],
            &crate::ops::QkNormRopeQ8Push {
                n_heads, n_kv, hd,
                rope_angles: rotary_dim / 2, rope_pair_stride: rotary_dim / 2, rope_denom: rotary_dim,
                q_in_off, k_in_off, v_in_off,
                q_out_off: 0, gate_out_off: u32::MAX,
                q_norm_off: 0, k_norm_off: hd,
                kv_k_q8_off: 0, kv_k_sc_off: q8_w as u32,
                kv_v_q8_off: (q8_w + sc_w) as u32, kv_v_sc_off: (2 * q8_w + sc_w) as u32,
                kv_slot: 0, kv_stride: kv_dim as u32,
                pos: rope_off | 0x8000_0000,
                rope_theta, eps, norm_v: 0,
            },
            n_heads + n_kv, kv_cap, 1,
        ).unwrap();
        vk.submit_and_wait().unwrap();

        let got_q_batch = unsafe { std::slice::from_raw_parts(out_q8.mapped as *const f32, batch * q_dim) };

        // Also test single-token vk_qknorm_rope on token 4 ([4, 5, 6])
        let tok4_rope_off = rope_off;
        host_in[tok4_rope_off as usize + 2] = ropes[4][0] as f32;
        host_in[tok4_rope_off as usize + 3] = ropes[4][1] as f32;
        host_in[tok4_rope_off as usize + 4] = ropes[4][2] as f32;
        unsafe {
            ptr::copy_nonoverlapping(host_in.as_ptr() as *const u8, in_buf.mapped, in_len * 4);
        }
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_qknorm_rope,
            &[&in_buf, &param_buf, &out_f32, &kv_f32],
            &crate::ops::QkNormRopePush {
                n_heads, n_kv, hd,
                rope_angles: rotary_dim / 2, rope_pair_stride: rotary_dim / 2, rope_denom: rotary_dim,
                q_in_off: q_in_off + 4 * q_dim as u32,
                k_in_off: k_in_off + 4 * kv_dim as u32,
                v_in_off: v_in_off + 4 * kv_dim as u32,
                q_out_off: 0, gate_out_off: u32::MAX,
                q_norm_off: 0, k_norm_off: hd,
                kv_k_off: 0, kv_v_off: kv_dim as u32,
                kv_slot: 0, kv_stride: kv_dim as u32,
                pos: tok4_rope_off | 0x8000_0000,
                rope_theta, eps, norm_v: 0,
            },
            n_heads + n_kv, 1, 1,
        ).unwrap();
        vk.submit_and_wait().unwrap();

        let got_q_f32 = unsafe { std::slice::from_raw_parts(out_f32.mapped as *const f32, q_dim) };
        let got_k_f32 = unsafe { std::slice::from_raw_parts(kv_f32.mapped as *const f32, kv_dim) };

        let ref_mrope = |src: &[f32], norm: &[f32], rope: [u32; 3]| -> Vec<f32> {
            let hd_u = hd as usize;
            let ss: f32 = src.iter().map(|&x| x * x).sum();
            let inv = 1.0 / (ss / hd_u as f32 + eps).sqrt();
            let mut v: Vec<f32> = src.iter().zip(norm.iter()).map(|(&x, &w)| x * inv * w).collect();
            let half = (rotary_dim / 2) as usize;
            for i in 0..half {
                let inv_f = 1.0 / rope_theta.powf((2 * i) as f32 / rotary_dim as f32);
                let p = rope[aegon_core::vision::mrope_axis(i, sections)] as f32;
                let ang = p * inv_f;
                let (c, s) = (ang.cos(), ang.sin());
                let (x0, x1) = (v[i], v[i + half]);
                v[i] = x0 * c - x1 * s;
                v[i + half] = x1 * c + x0 * s;
            }
            v
        };

        let mut max_err = 0.0f32;
        for (t, &rp) in ropes.iter().enumerate() {
            for h in 0..n_heads as usize {
                let src = &host_in[q_in_off as usize + t * q_dim + h * hd as usize..q_in_off as usize + t * q_dim + (h + 1) * hd as usize];
                let expected = ref_mrope(src, &norms[..hd as usize], rp);
                let got = &got_q_batch[t * q_dim + h * hd as usize..t * q_dim + (h + 1) * hd as usize];
                for (&a, &b) in got.iter().zip(expected.iter()) {
                    max_err = max_err.max((a - b).abs());
                }
            }
        }
        for h in 0..n_heads as usize {
            let src = &host_in[q_in_off as usize + 4 * q_dim + h * hd as usize..q_in_off as usize + 4 * q_dim + (h + 1) * hd as usize];
            let expected = ref_mrope(src, &norms[..hd as usize], ropes[4]);
            for (&a, &b) in got_q_f32[h * hd as usize..(h + 1) * hd as usize].iter().zip(expected.iter()) {
                max_err = max_err.max((a - b).abs());
            }
        }
        for kh in 0..n_kv as usize {
            let src = &host_in[k_in_off as usize + 4 * kv_dim + kh * hd as usize..k_in_off as usize + 4 * kv_dim + (kh + 1) * hd as usize];
            let expected = ref_mrope(src, &norms[hd as usize..], ropes[4]);
            for (&a, &b) in got_k_f32[kh * hd as usize..(kh + 1) * hd as usize].iter().zip(expected.iter()) {
                max_err = max_err.max((a - b).abs());
            }
        }
        assert!(max_err < 1e-4, "M-RoPE shader mismatch vs CPU: max_err={max_err:.3e}");

        vk.free_buffer(in_buf);
        vk.free_buffer(param_buf);
        vk.free_buffer(out_q8);
        vk.free_buffer(out_f32);
        vk.free_buffer(kv_q8);
        vk.free_buffer(kv_f32);
    }

    #[test]
    fn desc_cache_buffer_reuse_safety() {
        let vk = VkContext::new().expect("VkContext::new");
        let n = 64usize;
        let w_buf = vk.alloc_buffer(n * 4, true).unwrap();
        let y_buf = vk.alloc_buffer(n * 4, true).unwrap();
        unsafe {
            let wp = std::slice::from_raw_parts_mut(w_buf.mapped as *mut f32, n);
            for (i, v) in wp.iter_mut().enumerate() {
                *v = 1.0 + (i as f32) * 0.01;
            }
        }
        let push = crate::ops::RmsNormPush {
            group_size: n as u32,
            x_off: 0,
            w_off: 0,
            y_off: 0,
            eps: 1e-6,
        };

        // 1. Verify cache hit on repeated dispatch with identical buffers.
        let x0 = vk.alloc_buffer(n * 4, true).unwrap();
        unsafe {
            let xp = std::slice::from_raw_parts_mut(x0.mapped as *mut f32, n);
            for (i, v) in xp.iter_mut().enumerate() {
                *v = (i as f32) + 1.0;
            }
        }
        vk.begin_batch().unwrap();
        vk.dispatch(&vk.p_rmsnorm, &[&x0, &w_buf, &y_buf], &push, 1, 1, 1).unwrap();
        vk.barrier();
        vk.dispatch(&vk.p_rmsnorm, &[&x0, &w_buf, &y_buf], &push, 1, 1, 1).unwrap();
        vk.submit_and_wait().unwrap();
        let (hits1, misses1, ev1, live1) = vk.desc_cache_stats();
        assert!(hits1 >= 1, "expected at least 1 cache hit, got {hits1}");
        assert!(misses1 >= 1, "expected at least 1 cache miss, got {misses1}");
        assert_eq!(live1, 1, "expected 1 live cache entry, got {live1}");
        vk.free_buffer(x0);
        let (_, _, ev2, live2) = vk.desc_cache_stats();
        assert!(ev2 > ev1, "free_buffer must evict cached descriptor sets");
        assert_eq!(live2, 0, "expected 0 live entries after freeing x0, got {live2}");

        // 2. Repeated alloc -> dispatch -> free with changing signs/values so driver reuses
        // VkBuffer handles; every output must match the newly allocated buffer, never stale data.
        for round in 0..32u32 {
            let xb = vk.alloc_buffer(n * 4, true).unwrap();
            let sign = if (round & 1) == 0 { 1.0f32 } else { -1.0f32 };
            let shift = (round as f32) * 0.25 + 1.0;
            let mut host_x = vec![0.0f32; n];
            for i in 0..n {
                host_x[i] = sign * (shift + (i as f32) * 0.1);
            }
            unsafe {
                ptr::copy_nonoverlapping(host_x.as_ptr(), xb.mapped as *mut f32, n);
            }
            vk.begin_batch().unwrap();
            vk.dispatch(&vk.p_rmsnorm, &[&xb, &w_buf, &y_buf], &push, 1, 1, 1).unwrap();
            vk.submit_and_wait().unwrap();

            let got = unsafe { std::slice::from_raw_parts(y_buf.mapped as *const f32, n) };
            let ss: f32 = host_x.iter().map(|&v| v * v).sum();
            let inv = 1.0 / (ss / n as f32 + 1e-6).sqrt();
            for i in 0..n {
                let want = host_x[i] * inv * (1.0 + (i as f32) * 0.01);
                let err = (got[i] - want).abs();
                assert!(
                    err < 1e-4,
                    "round {round} idx {i}: got {} want {want} (stale descriptor handle reuse?)",
                    got[i]
                );
            }
            vk.free_buffer(xb);
            let (_, _, _, live_now) = vk.desc_cache_stats();
            assert_eq!(live_now, 0, "round {round}: cache entry leaked after free_buffer");
        }

        // 3. Verify custom pipeline shares the 3-binding descriptor set cleanly with p_rmsnorm,
        //    survives destroy_compute_pipeline, and evicts when x_tmp is freed.
        let custom_pipe = vk
            .create_compute_pipeline(
                include_bytes!(concat!(env!("OUT_DIR"), "/vk_rmsnorm.spv")),
                3,
                std::mem::size_of::<crate::ops::RmsNormPush>() as u32,
            )
            .unwrap();
        let x_tmp = vk.alloc_buffer(n * 4, true).unwrap();
        vk.begin_batch().unwrap();
        vk.dispatch(&custom_pipe, &[&x_tmp, &w_buf, &y_buf], &push, 1, 1, 1).unwrap();
        let (hits_before, _, _, live_before) = vk.desc_cache_stats();
        assert_eq!(live_before, 1);
        vk.barrier();
        vk.dispatch(&vk.p_rmsnorm, &[&x_tmp, &w_buf, &y_buf], &push, 1, 1, 1).unwrap();
        let (hits_after, _, _, live_shared) = vk.desc_cache_stats();
        assert_eq!(live_shared, 1, "shared 3-binding DSL should reuse one descriptor set");
        assert_eq!(hits_after, hits_before + 1, "p_rmsnorm should hit custom_pipe's cached set");
        vk.submit_and_wait().unwrap();
        vk.destroy_compute_pipeline(custom_pipe);

        vk.free_buffer(x_tmp);
        let (_, _, _, live_after_free) = vk.desc_cache_stats();
        assert_eq!(live_after_free, 0);
        vk.free_buffer(w_buf);
        vk.free_buffer(y_buf);
    }

    #[test]
    fn q2g64_and_q3g32_moe_shaders_match_reference() {
        let vk = match VkContext::new() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("skipping Vulkan test: {e}");
                return;
            }
        };
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
        };

        // Test Q2_G64 and Q3_G32 at exact Qwen4-35B MoE dimensions:
        // gate/up: (512, 2048), down: (2048, 512)
        for &(rows, cols) in &[(512usize, 2048usize), (2048usize, 512usize)] {
            let max_b = 7usize;
            let x_host: Vec<f32> = (0..max_b * cols).map(|_| next_f32() * 0.5).collect();
            let x_buf = vk.alloc_buffer(x_host.len() * 4, true).unwrap();
            unsafe {
                ptr::copy_nonoverlapping(x_host.as_ptr(), x_buf.mapped as *mut f32, x_host.len());
            }
            let y_got_buf = vk.alloc_buffer(max_b * rows * 4, true).unwrap();
            let y_ref_buf = vk.alloc_buffer(max_b * rows * 4, true).unwrap();
            let idx_buf = vk.alloc_buffer(64 * 4, true).unwrap();
            let perm: Vec<u32> = (0..16u32).map(|i| (i * 5 + 1) % (max_b as u32)).collect();
            unsafe {
                ptr::copy_nonoverlapping(perm.as_ptr(), idx_buf.mapped as *mut u32, perm.len());
            }

            // --- Q2_G64 ---
            let g_f32: Vec<f32> = (0..rows * cols).map(|_| next_f32() * 0.25).collect();
            let u_f32: Vec<f32> = (0..rows * cols).map(|_| next_f32() * 0.25).collect();
            let gq = aegon_core::quant::quantize_matrix_q2_g64(&g_f32, rows, cols);
            let uq = aegon_core::quant::quantize_matrix_q2_g64(&u_f32, rows, cols);
            let q2_sc_off = aegon_core::quant::q2_g64_scales_offset(rows, cols);
            let mut raw2 = Vec::new();
            let g_qs_w = 0u32;
            let g_sc_w = (q2_sc_off / 4) as u32;
            raw2.extend_from_slice(&gq);
            while raw2.len() % 128 != 0 { raw2.push(0); }
            let u_base = raw2.len();
            let u_qs_w = (u_base / 4) as u32;
            let u_sc_w = ((u_base + q2_sc_off) / 4) as u32;
            raw2.extend_from_slice(&uq);
            while raw2.len() % 256 != 0 { raw2.push(0); }
            let w_q2 = vk.upload_device_buffer(&raw2).unwrap();

            // Q2_G64 moe_gemv vs reference gemv
            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_q2g64_moe_gemv,
                &[&w_q2, &x_buf, &y_got_buf],
                &crate::ops::Q2g32GemvPush {
                    rows: rows as u32, cols: cols as u32,
                    qs_word_off: g_qs_w, sc_word_off: g_sc_w,
                    x_vec4_off: 0, y_f32_off: 0, alpha: 1.0, add_to_y: 0,
                },
                ((rows + 15) / 16) as u32, 1, 1,
            ).unwrap();
            vk.cmd_q2g64_gemv(
                &w_q2, &x_buf, &y_ref_buf,
                &crate::ops::Q2g32GemvPush {
                    rows: rows as u32, cols: cols as u32,
                    qs_word_off: g_qs_w, sc_word_off: g_sc_w,
                    x_vec4_off: 0, y_f32_off: 0, alpha: 1.0, add_to_y: 0,
                },
            ).unwrap();
            vk.submit_and_wait().unwrap();
            let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, rows) };
            let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, rows) };
            let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "q2g64_moe_gemv ({rows}x{cols}) max_diff={diff}");

            // Q2_G64 moe_gemm (batch=1..7) & moe_gemm_glu (batch=1..7, with idx_off=3)
            for &b in &[1usize, 2, 3, 4, 7] {
                vk.begin_batch().unwrap();
                vk.dispatch(
                    &vk.p_q2g64_moe_gemm,
                    &[&w_q2, &x_buf, &y_got_buf],
                    &crate::ops::Q2g32GemmPush {
                        rows: rows as u32, cols: cols as u32,
                        qs_word_off: g_qs_w, sc_word_off: g_sc_w,
                        x_vec4_off: 0, y_f32_off: 0, batch: b as u32, y_row_stride: rows as u32,
                    },
                    ((rows + 15) / 16) as u32, ((b + 3) / 4) as u32, 1,
                ).unwrap();
                for t in 0..b {
                    vk.cmd_q2g64_gemv(
                        &w_q2, &x_buf, &y_ref_buf,
                        &crate::ops::Q2g32GemvPush {
                            rows: rows as u32, cols: cols as u32,
                            qs_word_off: g_qs_w, sc_word_off: g_sc_w,
                            x_vec4_off: (t * cols / 4) as u32, y_f32_off: (t * rows) as u32,
                            alpha: 1.0, add_to_y: 0,
                        },
                    ).unwrap();
                }
                vk.submit_and_wait().unwrap();
                let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, b * rows) };
                let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, b * rows) };
                let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(diff < 1e-4, "q2g64_moe_gemm ({rows}x{cols}, b={b}) max_diff={diff}");

                let idx_off = 3usize;
                vk.begin_batch().unwrap();
                vk.dispatch(
                    &vk.p_q2g64_moe_gemm_glu,
                    &[&w_q2, &x_buf, &y_got_buf, &idx_buf],
                    &crate::ops::Q2g32GemmGluPush {
                        rows: rows as u32, cols: cols as u32,
                        g_qs_word_off: g_qs_w, g_sc_word_off: g_sc_w,
                        u_qs_word_off: u_qs_w, u_sc_word_off: u_sc_w,
                        x_vec4_off: 0, y_f32_off: 0, batch: b as u32, y_row_stride: rows as u32,
                        idx_off: idx_off as u32,
                    },
                    ((rows + 3) / 4) as u32, b as u32, 1,
                ).unwrap();
                for t in 0..b {
                    let src_t = perm[idx_off + t] as usize;
                    vk.cmd_q2g64_gemv_glu(
                        &w_q2, &x_buf, &y_ref_buf,
                        &crate::ops::Q2g32GemvGluPush {
                            rows: rows as u32, cols: cols as u32,
                            g_qs_word_off: g_qs_w, g_sc_word_off: g_sc_w,
                            u_qs_word_off: u_qs_w, u_sc_word_off: u_sc_w,
                            x_vec4_off: (src_t * cols / 4) as u32, y_f32_off: (t * rows) as u32,
                            mode: 0,
                        },
                    ).unwrap();
                }
                vk.submit_and_wait().unwrap();
                let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, b * rows) };
                let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, b * rows) };
                let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(diff < 1e-4, "q2g64_moe_gemm_glu ({rows}x{cols}, b={b}) max_diff={diff}");
            }
            vk.free_buffer(w_q2);

            // --- Q3_G32 ---
            let gq3 = aegon_core::quant::quantize_matrix_q3_g32(&g_f32, rows, cols);
            let uq3 = aegon_core::quant::quantize_matrix_q3_g32(&u_f32, rows, cols);
            let q3_hi_off = aegon_core::quant::q3_g32_hi1_offset(rows, cols);
            let q3_sc_off = aegon_core::quant::q3_g32_scales_offset(rows, cols);
            let mut raw3 = Vec::new();
            let g_qs_w = 0u32;
            let g_hi_w = (q3_hi_off / 4) as u32;
            let g_sc_w = (q3_sc_off / 4) as u32;
            raw3.extend_from_slice(&gq3);
            while raw3.len() % 128 != 0 { raw3.push(0); }
            let u_base = raw3.len();
            let u_qs_w = (u_base / 4) as u32;
            let u_hi_w = ((u_base + q3_hi_off) / 4) as u32;
            let u_sc_w = ((u_base + q3_sc_off) / 4) as u32;
            raw3.extend_from_slice(&uq3);
            while raw3.len() % 256 != 0 { raw3.push(0); }
            let w_q3 = vk.upload_device_buffer(&raw3).unwrap();

            vk.begin_batch().unwrap();
            vk.dispatch(
                &vk.p_q3g32_moe_gemv,
                &[&w_q3, &x_buf, &y_got_buf],
                &Q3g32GemvPush {
                    rows: rows as u32, cols: cols as u32,
                    qs_word_off: g_qs_w, hi1_word_off: g_hi_w, sc_word_off: g_sc_w,
                    x_vec4_off: 0, y_f32_off: 0, alpha: 1.0, add_to_y: 0,
                },
                ((rows + 15) / 16) as u32, 1, 1,
            ).unwrap();
            vk.cmd_q3g32_gemv(
                &w_q3, &x_buf, &y_ref_buf,
                &Q3g32GemvPush {
                    rows: rows as u32, cols: cols as u32,
                    qs_word_off: g_qs_w, hi1_word_off: g_hi_w, sc_word_off: g_sc_w,
                    x_vec4_off: 0, y_f32_off: 0, alpha: 1.0, add_to_y: 0,
                },
            ).unwrap();
            vk.submit_and_wait().unwrap();
            let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, rows) };
            let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, rows) };
            let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "q3g32_moe_gemv ({rows}x{cols}) max_diff={diff}");

            for &b in &[1usize, 2, 3, 4, 7] {
                vk.begin_batch().unwrap();
                vk.dispatch(
                    &vk.p_q3g32_moe_gemm,
                    &[&w_q3, &x_buf, &y_got_buf],
                    &crate::ops::Q3g32GemmPush {
                        rows: rows as u32, cols: cols as u32,
                        qs_word_off: g_qs_w, hi1_word_off: g_hi_w, sc_word_off: g_sc_w,
                        x_vec4_off: 0, y_f32_off: 0, batch: b as u32, y_row_stride: rows as u32,
                    },
                    ((rows + 15) / 16) as u32, ((b + 3) / 4) as u32, 1,
                ).unwrap();
                for t in 0..b {
                    vk.cmd_q3g32_gemv(
                        &w_q3, &x_buf, &y_ref_buf,
                        &Q3g32GemvPush {
                            rows: rows as u32, cols: cols as u32,
                            qs_word_off: g_qs_w, hi1_word_off: g_hi_w, sc_word_off: g_sc_w,
                            x_vec4_off: (t * cols / 4) as u32, y_f32_off: (t * rows) as u32,
                            alpha: 1.0, add_to_y: 0,
                        },
                    ).unwrap();
                }
                vk.submit_and_wait().unwrap();
                let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, b * rows) };
                let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, b * rows) };
                let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(diff < 1e-4, "q3g32_moe_gemm ({rows}x{cols}, b={b}) max_diff={diff}");

                let idx_off = 3usize;
                vk.begin_batch().unwrap();
                vk.dispatch(
                    &vk.p_q3g32_moe_gemm_glu,
                    &[&w_q3, &x_buf, &y_got_buf, &idx_buf],
                    &crate::ops::Q3g32GemmGluPush {
                        rows: rows as u32, cols: cols as u32,
                        g_qs_word_off: g_qs_w, g_hi1_word_off: g_hi_w, g_sc_word_off: g_sc_w,
                        u_qs_word_off: u_qs_w, u_hi1_word_off: u_hi_w, u_sc_word_off: u_sc_w,
                        x_vec4_off: 0, y_f32_off: 0, batch: b as u32, y_row_stride: rows as u32,
                        idx_off: idx_off as u32,
                    },
                    ((rows + 3) / 4) as u32, b as u32, 1,
                ).unwrap();
                for t in 0..b {
                    let src_t = perm[idx_off + t] as usize;
                    vk.cmd_q3g32_gemv_glu(
                        &w_q3, &x_buf, &y_ref_buf,
                        &Q3g32GemvGluPush {
                            rows: rows as u32, cols: cols as u32,
                            g_qs_word_off: g_qs_w, g_hi1_word_off: g_hi_w, g_sc_word_off: g_sc_w,
                            u_qs_word_off: u_qs_w, u_hi1_word_off: u_hi_w, u_sc_word_off: u_sc_w,
                            x_vec4_off: (src_t * cols / 4) as u32, y_f32_off: (t * rows) as u32,
                            mode: 0,
                        },
                    ).unwrap();
                }
                vk.submit_and_wait().unwrap();
                let got = unsafe { std::slice::from_raw_parts(y_got_buf.mapped as *const f32, b * rows) };
                let rref = unsafe { std::slice::from_raw_parts(y_ref_buf.mapped as *const f32, b * rows) };
                let diff = got.iter().zip(rref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(diff < 1e-4, "q3g32_moe_gemm_glu ({rows}x{cols}, b={b}) max_diff={diff}");
            }
            vk.free_buffer(w_q3);
            vk.free_buffer(x_buf);
            vk.free_buffer(y_got_buf);
            vk.free_buffer(y_ref_buf);
            vk.free_buffer(idx_buf);
        }
    }

    #[test]
    fn split_submit_bit_exact() {
        let vk = VkContext::new().expect("VkContext::new");
        let n = 128usize;
        let rounds = 8usize;
        let w_buf = vk.alloc_buffer(n * 4, true).unwrap();
        let a_buf = vk.alloc_buffer(n * 4, true).unwrap();
        let b_buf = vk.alloc_buffer(n * 4, true).unwrap();
        let mut init_x = vec![0.0f32; n];
        unsafe {
            let wp = std::slice::from_raw_parts_mut(w_buf.mapped as *mut f32, n);
            for i in 0..n {
                wp[i] = 0.75 + ((i % 13) as f32) * 0.04;
                init_x[i] = ((i as f32) - 41.5) * 0.17;
            }
        }
        let push = crate::ops::RmsNormPush {
            group_size: n as u32,
            x_off: 0,
            w_off: 0,
            y_off: 0,
            eps: 1e-6,
        };

        // 1. Reference: single submission
        unsafe { ptr::copy_nonoverlapping(init_x.as_ptr(), a_buf.mapped as *mut f32, n); }
        vk.begin_batch().unwrap();
        for r in 0..rounds {
            let (src, dst) = if (r & 1) == 0 { (&a_buf, &b_buf) } else { (&b_buf, &a_buf) };
            vk.dispatch(&vk.p_rmsnorm, &[src, &w_buf, dst], &push, 1, 1, 1).unwrap();
            if r + 1 < rounds {
                vk.barrier();
            }
        }
        vk.submit_and_wait().unwrap();
        let ref_out = unsafe { std::slice::from_raw_parts(a_buf.mapped as *const f32, n) }.to_vec();

        // 2. Multi-submit: split_submit() between every dispatch without fence waits
        let splits_before = vk.split_submit_count();
        unsafe { ptr::copy_nonoverlapping(init_x.as_ptr(), a_buf.mapped as *mut f32, n); }
        vk.begin_batch().unwrap();
        for r in 0..rounds {
            if r > 0 {
                vk.split_submit().unwrap();
            }
            let (src, dst) = if (r & 1) == 0 { (&a_buf, &b_buf) } else { (&b_buf, &a_buf) };
            vk.dispatch(&vk.p_rmsnorm, &[src, &w_buf, dst], &push, 1, 1, 1).unwrap();
        }
        vk.submit_and_wait().unwrap();
        let got_out = unsafe { std::slice::from_raw_parts(a_buf.mapped as *const f32, n) }.to_vec();
        let splits_after = vk.split_submit_count();
        assert_eq!(splits_after - splits_before, (rounds - 1) as u64);

        for i in 0..n {
            assert_eq!(
                got_out[i].to_bits(),
                ref_out[i].to_bits(),
                "split_submit mismatch at idx {i}: got={} ref={}",
                got_out[i],
                ref_out[i]
            );
        }

        vk.free_buffer(a_buf);
        vk.free_buffer(b_buf);
        vk.free_buffer(w_buf);
    }

    #[test]
    fn device_lost_gates_subsequent_ops() {
        let vk = VkContext::new().expect("VkContext::new");
        assert!(!vk.is_device_lost());
        vk.force_device_lost_for_test();
        assert!(vk.is_device_lost());

        let e1 = vk.begin_batch().unwrap_err();
        assert!(e1.contains("VK_ERROR_DEVICE_LOST"), "unexpected begin_batch err: {e1}");
        let e2 = vk.alloc_buffer(64, false).err().expect("alloc_buffer must fail on lost device");
        assert!(e2.contains("VK_ERROR_DEVICE_LOST"), "unexpected alloc_buffer err: {e2}");
        let e3 = vk.split_submit().unwrap_err();
        assert!(e3.contains("VK_ERROR_DEVICE_LOST"), "unexpected split_submit err: {e3}");
        let e4 = vk.submit_async().unwrap_err();
        assert!(e4.contains("VK_ERROR_DEVICE_LOST"), "unexpected submit_async err: {e4}");
        let e5 = vk.wait_fence().unwrap_err();
        assert!(e5.contains("VK_ERROR_DEVICE_LOST"), "unexpected wait_fence err: {e5}");
    }

    #[cfg(debug_assertions)]
    #[test]
    fn sync_range_tracker_compute_barrier_does_not_clear_transfer_hazards() {
        let buf: VkBuffer = 0x1000;
        let sz = 1024u64;

        // 1. Compute write -> barrier() -> Transfer read MUST panic (RAW).
        let raw_res = std::panic::catch_unwind(|| {
            let mut t = SyncRangeTracker::default();
            t.on_begin();
            t.record_op("hc_ops", SyncStage::Compute, &[], &[(buf, sz, 0, 256, None)]);
            t.on_barrier_compute();
            t.record_op("cmd_copy", SyncStage::Transfer, &[(buf, sz, 0, 256, None)], &[]);
        });
        assert!(raw_res.is_err(), "compute write -> barrier() -> transfer read must be flagged as RAW");

        // 2. Compute write -> barrier_transfer() -> Transfer read MUST succeed.
        {
            let mut t = SyncRangeTracker::default();
            t.on_begin();
            t.record_op("hc_ops", SyncStage::Compute, &[], &[(buf, sz, 0, 256, None)]);
            t.on_barrier_transfer();
            t.record_op("cmd_copy", SyncStage::Transfer, &[(buf, sz, 0, 256, None)], &[]);
            t.on_submit();
            t.on_wait_fence();
        }

        // 3. Compute write -> barrier() -> Compute read -> barrier_transfer() -> Transfer read MUST succeed,
        //    whereas Compute write -> barrier() -> Compute read -> Transfer read MUST still panic.
        let chained_res = std::panic::catch_unwind(|| {
            let mut t = SyncRangeTracker::default();
            t.on_begin();
            t.record_op("w1", SyncStage::Compute, &[], &[(buf, sz, 0, 256, None)]);
            t.on_barrier_compute();
            t.record_op("r1", SyncStage::Compute, &[(buf, sz, 0, 256, None)], &[]);
            t.record_op("cmd_copy", SyncStage::Transfer, &[(buf, sz, 0, 256, None)], &[]);
        });
        assert!(
            chained_res.is_err(),
            "compute write -> barrier() -> compute read -> transfer read must still flag RAW"
        );

        // 4. Compute read -> barrier() -> Transfer write MUST panic (WAR).
        let war_res = std::panic::catch_unwind(|| {
            let mut t = SyncRangeTracker::default();
            t.on_begin();
            t.record_op("r1", SyncStage::Compute, &[(buf, sz, 0, 256, None)], &[]);
            t.on_barrier_compute();
            t.record_op("cmd_copy", SyncStage::Transfer, &[], &[(buf, sz, 0, 256, None)]);
        });
        assert!(war_res.is_err(), "compute read -> barrier() -> transfer write must be flagged as WAR");

        // 5. Compute write -> barrier() -> Transfer write MUST panic (WAW).
        let waw_res = std::panic::catch_unwind(|| {
            let mut t = SyncRangeTracker::default();
            t.on_begin();
            t.record_op("w1", SyncStage::Compute, &[], &[(buf, sz, 0, 256, None)]);
            t.on_barrier_compute();
            t.record_op("cmd_fill_zero", SyncStage::Transfer, &[], &[(buf, sz, 0, 256, None)]);
        });
        assert!(waw_res.is_err(), "compute write -> barrier() -> transfer write must be flagged as WAW");

        // 6. Transfer write -> barrier() -> Compute read MUST still panic (RAW).
        let t2c_res = std::panic::catch_unwind(|| {
            let mut t = SyncRangeTracker::default();
            t.on_begin();
            t.record_op("cmd_copy", SyncStage::Transfer, &[], &[(buf, sz, 0, 256, None)]);
            t.on_barrier_compute();
            t.record_op("r1", SyncStage::Compute, &[(buf, sz, 0, 256, None)], &[]);
        });
        assert!(t2c_res.is_err(), "transfer write -> barrier() -> compute read must be flagged as RAW");
    }

    #[test]
    fn vk_pipeline_cache_uses_explicit_and_scoped_paths() {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let pid = std::process::id();
        let explicit_path = std::env::temp_dir().join(format!("aegon_vk_cache_explicit_{pid}_{ts}.bin"));
        let scoped_path = std::env::temp_dir().join(format!("aegon_vk_cache_scoped_{pid}_{ts}.bin"));
        let _ = std::fs::remove_file(&explicit_path);
        let _ = std::fs::remove_file(&scoped_path);

        let vk1 = match VkContext::new_with_cache_path(Some(&explicit_path)) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("skipping vk_pipeline_cache_uses_explicit_and_scoped_paths: {e}");
                return;
            }
        };
        drop(vk1);
        assert!(
            explicit_path.is_file() && std::fs::metadata(&explicit_path).unwrap().len() > 0,
            "expected explicit pipeline cache file to be written at {}",
            explicit_path.display()
        );

        let vk2 = with_vk_cache_path(Some(&scoped_path), VkContext::new)
            .expect("VkContext::new inside with_vk_cache_path");
        drop(vk2);
        assert!(
            scoped_path.is_file() && std::fs::metadata(&scoped_path).unwrap().len() > 0,
            "expected scoped pipeline cache file to be written at {}",
            scoped_path.display()
        );
        // Verify thread-local override was restored to None after with_vk_cache_path exited.
        assert!(VK_CACHE_PATH_OVERRIDE.with(|cell| cell.borrow().is_none()));

        let _ = std::fs::remove_file(&explicit_path);
        let _ = std::fs::remove_file(&scoped_path);
    }
}
