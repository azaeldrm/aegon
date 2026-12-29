use super::*;

pub(super) const RTLD_NOW: c_int = 2;

unsafe extern "C" {
    pub(super) fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    pub(super) fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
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

pub(super) const VK_SUCCESS: VkResult = 0;
pub(super) const VK_ERROR_DEVICE_LOST: VkResult = -4;

pub const VK_MAX_SUBMIT_MACS: u64 = 40_000_000_000;
pub const VK_MAX_SUBMIT_MACS_NO_DP4A: u64 = 4_000_000_000;

pub const VK_CONTEXT_SCRATCH_BYTES: u64 = 5 * 1024 * 1024;

pub(super) const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub(super) const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub(super) const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub(super) const VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO: u32 = 1000174000;
pub(super) const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub(super) const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub(super) const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub(super) const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: u32 = 6;
pub(super) const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub(super) const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
pub(super) const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub(super) const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: u32 = 17;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub(super) const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub(super) const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub(super) const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub(super) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub(super) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub(super) const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
pub(super) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
pub(super) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
pub(super) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1000094000;
pub(super) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1000082000;
pub(super) const VK_SUBGROUP_FEATURE_ARITHMETIC_BIT: VkFlags = 0x04;
pub(super) const VK_SUBGROUP_FEATURE_SHUFFLE_BIT: VkFlags = 0x10;
pub(super) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR: u32 = 1000269000;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR: u32 = 1000269001;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR: u32 = 1000269002;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR: u32 = 1000269003;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR: u32 = 1000269004;
pub(super) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: u32 = 1000280000;
pub(super) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES: u32 = 1000413000;
pub(super) const VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR: VkFlags = 0x0000_0040;
pub(super) const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: u32 = 0;
pub(super) const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: u32 = 1;
pub(super) const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: u32 = 2;
pub(super) const VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: u32 = 3;

pub(super) const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x2;
pub(super) const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x1;
pub(super) const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x2;
pub(super) const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x20;
pub(super) const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x1;
pub(super) const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x2;
pub(super) const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x4;
pub(super) const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x8;
pub(super) const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x20;
pub(super) const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub(super) const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub(super) const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub(super) const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 1;
pub(super) const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 2;
pub(super) const VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT: VkFlags = 1;
pub(super) const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkFlags = 0x0000_0001;
pub(super) const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
pub(super) const VK_PIPELINE_STAGE_TRANSFER_BIT: VkFlags = 0x0000_1000;
pub(super) const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkFlags = 0x0000_2000;
pub(super) const VK_PIPELINE_STAGE_HOST_BIT: VkFlags = 0x0000_4000;
pub(super) const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
pub(super) const VK_QUERY_RESULT_64_BIT: VkFlags = 1;
pub(super) const VK_QUERY_RESULT_WAIT_BIT: VkFlags = 2;
pub(super) const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
pub(super) const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
pub(super) const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
pub(super) const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;
pub(super) const VK_ACCESS_HOST_READ_BIT: VkFlags = 0x0000_2000;
pub(super) const VK_ACCESS_HOST_WRITE_BIT: VkFlags = 0x0000_4000;
pub(super) const VK_WHOLE_SIZE: VkDeviceSize = !0u64;

pub(super) const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceFeatures2 {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) features: [VkBool32; 55],
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceShaderFloat16Int8Features {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) shader_float16: VkBool32,
    pub(super) shader_int8: VkBool32,
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) shader_integer_dot_product: VkBool32,
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceMaintenance4Features {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) maintenance4: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkExtensionProperties {
    pub(super) extension_name: [c_char; 256],
    spec_version: u32,
}

#[repr(C)]
pub(super) struct VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) pipeline_executable_info: VkBool32,
}

#[repr(C)]
pub(super) struct VkPipelineInfoKHR {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) pipeline: VkPipeline,
}

#[repr(C)]
pub(super) struct VkPipelineExecutablePropertiesKHR {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    stages: VkFlags,
    pub(super) name: [c_char; 256],
    description: [c_char; 256],
    pub(super) subgroup_size: u32,
}

#[repr(C)]
pub(super) struct VkPipelineExecutableInfoKHR {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) pipeline: VkPipeline,
    pub(super) executable_index: u32,
}

#[repr(C)]
pub(super) union VkPipelineExecutableStatisticValueKHR {
    pub(super) b32: VkBool32,
    pub(super) i64: i64,
    pub(super) u64: u64,
    pub(super) f64: f64,
}

#[repr(C)]
pub(super) struct VkPipelineExecutableStatisticKHR {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) name: [c_char; 256],
    description: [c_char; 256],
    pub(super) format: u32,
    pub(super) value: VkPipelineExecutableStatisticValueKHR,
}

#[repr(C)]
pub(super) struct VkApplicationInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) p_application_name: *const c_char,
    pub(super) application_version: u32,
    pub(super) p_engine_name: *const c_char,
    pub(super) engine_version: u32,
    pub(super) api_version: u32,
}

#[repr(C)]
pub(super) struct VkInstanceCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) p_application_info: *const VkApplicationInfo,
    pub(super) enabled_layer_count: u32,
    pub(super) pp_enabled_layer_names: *const *const c_char,
    pub(super) enabled_extension_count: u32,
    pub(super) pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceProperties {
    pub(super) api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    pub(super) device_type: u32,
    pub(super) device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    pub(super) limits_raw: [u64; 63],
    sparse_raw: [u8; 20],
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceProperties2 {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) properties: VkPhysicalDeviceProperties,
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceSubgroupProperties {
    pub(super) s_type: u32,
    pub(super) p_next: *mut c_void,
    pub(super) subgroup_size: u32,
    pub(super) supported_stages: VkFlags,
    pub(super) supported_operations: VkFlags,
    pub(super) quad_operations_in_all_stages: VkBool32,
}

const _: () = {
    assert!(
        std::mem::offset_of!(VkPhysicalDeviceProperties2, properties) == 16,
        "VkPhysicalDeviceProperties2::properties must sit at offset 16"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDeviceProperties2>() == 840,
        "VkPhysicalDeviceProperties2 must be 840 bytes"
    );
    assert!(
        std::mem::offset_of!(VkPhysicalDeviceSubgroupProperties, subgroup_size) == 16,
        "VkPhysicalDeviceSubgroupProperties::subgroup_size must sit at offset 16"
    );
    assert!(
        std::mem::offset_of!(VkPhysicalDeviceSubgroupProperties, supported_operations) == 24,
        "VkPhysicalDeviceSubgroupProperties::supported_operations must sit at offset 24"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDeviceSubgroupProperties>() == 32,
        "VkPhysicalDeviceSubgroupProperties must be 32 bytes"
    );
    assert!(
        std::mem::offset_of!(VkPhysicalDeviceProperties, limits_raw) == 296,
        "VkPhysicalDeviceProperties::limits_raw must sit at Vulkan C ABI offset 296"
    );
    assert!(
        std::mem::offset_of!(VkPhysicalDeviceProperties, sparse_raw)
            - std::mem::offset_of!(VkPhysicalDeviceProperties, limits_raw)
            == 504,
        "VkPhysicalDeviceLimits raw region must be 504 bytes"
    );
    assert!(
        std::mem::align_of::<VkPhysicalDeviceProperties>() == 8,
        "VkPhysicalDeviceProperties must be 8-byte aligned"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDeviceProperties>() == 824,
        "VkPhysicalDeviceProperties must match Vulkan C ABI size (824 bytes)"
    );
    assert!(
        std::mem::size_of::<VkDescriptorBufferInfo>() == 24,
        "VkDescriptorBufferInfo must be 24 bytes"
    );
    assert!(
        std::mem::size_of::<VkBufferCopy>() == 24,
        "VkBufferCopy must be 24 bytes"
    );
    assert!(
        std::mem::size_of::<VkMemoryRequirements>() == 24,
        "VkMemoryRequirements must be 24 bytes"
    );
};

#[repr(C)]
pub(super) struct VkMappedMemoryRange {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) memory: VkDeviceMemory,
    pub(super) offset: VkDeviceSize,
    pub(super) size: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkQueueFamilyProperties {
    pub(super) queue_flags: VkFlags,
    pub(super) queue_count: u32,
    pub(super) timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkMemoryType {
    pub(super) property_flags: VkFlags,
    pub(super) heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkMemoryHeap {
    pub(super) size: VkDeviceSize,
    pub(super) flags: VkFlags,
}

#[repr(C)]
pub(super) struct VkPhysicalDeviceMemoryProperties {
    pub(super) memory_type_count: u32,
    pub(super) memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    pub(super) memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
pub(super) struct VkDeviceQueueCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) queue_family_index: u32,
    pub(super) queue_count: u32,
    pub(super) p_queue_priorities: *const f32,
}

#[repr(C)]
pub(super) struct VkDeviceQueueGlobalPriorityCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) global_priority: u32,
}

#[repr(C)]
pub(super) struct VkDeviceCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) queue_create_info_count: u32,
    pub(super) p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub(super) enabled_layer_count: u32,
    pub(super) pp_enabled_layer_names: *const *const c_char,
    pub(super) enabled_extension_count: u32,
    pub(super) pp_enabled_extension_names: *const *const c_char,
    pub(super) p_enabled_features: *const c_void,
}

#[repr(C)]
pub(super) struct VkBufferCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) size: VkDeviceSize,
    pub(super) usage: VkFlags,
    pub(super) sharing_mode: u32,
    pub(super) queue_family_index_count: u32,
    pub(super) p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Default)]
pub(super) struct VkMemoryRequirements {
    pub(super) size: VkDeviceSize,
    alignment: VkDeviceSize,
    pub(super) memory_type_bits: u32,
}

#[repr(C)]
pub(super) struct VkMemoryAllocateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) allocation_size: VkDeviceSize,
    pub(super) memory_type_index: u32,
}

#[repr(C)]
pub(super) struct VkBufferCopy {
    pub(super) src_offset: VkDeviceSize,
    pub(super) dst_offset: VkDeviceSize,
    pub(super) size: VkDeviceSize,
}

#[repr(C)]
pub(super) struct VkShaderModuleCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) code_size: usize,
    pub(super) p_code: *const u32,
}

#[repr(C)]
pub(super) struct VkDescriptorSetLayoutBinding {
    pub(super) binding: u32,
    pub(super) descriptor_type: u32,
    pub(super) descriptor_count: u32,
    pub(super) stage_flags: VkFlags,
    pub(super) p_immutable_samplers: *const c_void,
}

#[repr(C)]
pub(super) struct VkDescriptorSetLayoutCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) binding_count: u32,
    pub(super) p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub(super) struct VkPushConstantRange {
    pub(super) stage_flags: VkFlags,
    pub(super) offset: u32,
    pub(super) size: u32,
}

#[repr(C)]
pub(super) struct VkPipelineLayoutCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) set_layout_count: u32,
    pub(super) p_set_layouts: *const VkDescriptorSetLayout,
    pub(super) push_constant_range_count: u32,
    pub(super) p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
pub(super) struct VkSpecializationMapEntry {
    pub(super) constant_id: u32,
    pub(super) offset: u32,
    pub(super) size: usize,
}

#[repr(C)]
pub(super) struct VkSpecializationInfo {
    pub(super) map_entry_count: u32,
    pub(super) p_map_entries: *const VkSpecializationMapEntry,
    pub(super) data_size: usize,
    pub(super) p_data: *const c_void,
}

#[repr(C)]
pub(super) struct VkPipelineShaderStageCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) stage: VkFlags,
    pub(super) module: VkShaderModule,
    pub(super) p_name: *const c_char,
    pub(super) p_specialization_info: *const c_void,
}

#[repr(C)]
pub(super) struct VkComputePipelineCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) stage: VkPipelineShaderStageCreateInfo,
    pub(super) layout: VkPipelineLayout,
    pub(super) base_pipeline_handle: VkPipeline,
    pub(super) base_pipeline_index: i32,
}

#[repr(C)]
pub(super) struct VkDescriptorPoolSize {
    pub(super) ty: u32,
    pub(super) descriptor_count: u32,
}

#[repr(C)]
pub(super) struct VkDescriptorPoolCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) max_sets: u32,
    pub(super) pool_size_count: u32,
    pub(super) p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub(super) struct VkDescriptorSetAllocateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) descriptor_pool: VkDescriptorPool,
    pub(super) descriptor_set_count: u32,
    pub(super) p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkDescriptorBufferInfo {
    pub(super) buffer: VkBuffer,
    pub(super) offset: VkDeviceSize,
    pub(super) range: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkWriteDescriptorSet {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) dst_set: VkDescriptorSet,
    pub(super) dst_binding: u32,
    pub(super) dst_array_element: u32,
    pub(super) descriptor_count: u32,
    pub(super) descriptor_type: u32,
    pub(super) p_image_info: *const c_void,
    pub(super) p_buffer_info: *const VkDescriptorBufferInfo,
    pub(super) p_texel_buffer_view: *const c_void,
}

#[repr(C)]
pub(super) struct VkCommandPoolCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) queue_family_index: u32,
}

#[repr(C)]
pub(super) struct VkCommandBufferAllocateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) command_pool: VkCommandPool,
    pub(super) level: u32,
    pub(super) command_buffer_count: u32,
}

#[repr(C)]
pub(super) struct VkCommandBufferBeginInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) p_inheritance_info: *const c_void,
}

#[repr(C)]
pub(super) struct VkMemoryBarrier {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) src_access_mask: VkFlags,
    pub(super) dst_access_mask: VkFlags,
}

#[repr(C)]
pub(super) struct VkSubmitInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) wait_semaphore_count: u32,
    pub(super) p_wait_semaphores: *const u64,
    pub(super) p_wait_dst_stage_mask: *const VkFlags,
    pub(super) command_buffer_count: u32,
    pub(super) p_command_buffers: *const VkCommandBuffer,
    pub(super) signal_semaphore_count: u32,
    pub(super) p_signal_semaphores: *const u64,
}

#[repr(C)]
pub(super) struct VkFenceCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
}

#[repr(C)]
pub(super) struct VkQueryPoolCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) query_type: u32,
    pub(super) query_count: u32,
    pub(super) pipeline_statistics: VkFlags,
}

pub(super) type PfnGetInstanceProcAddr = unsafe extern "C" fn(VkInstance, *const c_char) -> *mut c_void;
pub(super) type PfnCreateInstance = unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
pub(super) type PfnDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
pub(super) type PfnEnumeratePhysicalDevices = unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
pub(super) type PfnGetPhysicalDeviceProperties = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
pub(super) type PfnGetPhysicalDeviceMemoryProperties = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
pub(super) type PfnGetPhysicalDeviceQueueFamilyProperties = unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
pub(super) type PfnCreateDevice = unsafe extern "C" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult;
pub(super) type PfnDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
pub(super) type PfnGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
pub(super) type PfnCreateBuffer = unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult;
pub(super) type PfnDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
pub(super) type PfnGetBufferMemoryRequirements = unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
pub(super) type PfnAllocateMemory = unsafe extern "C" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult;
pub(super) type PfnFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
pub(super) type PfnBindBufferMemory = unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
pub(super) type PfnMapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *mut *mut c_void) -> VkResult;
pub(super) type PfnUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
pub(super) type PfnFlushMappedMemoryRanges = unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
pub(super) type PfnInvalidateMappedMemoryRanges = unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
pub(super) type PfnCreateShaderModule = unsafe extern "C" fn(VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult;
pub(super) type PfnDestroyShaderModule = unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);
pub(super) type PfnCreateDescriptorSetLayout = unsafe extern "C" fn(VkDevice, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut VkDescriptorSetLayout) -> VkResult;
pub(super) type PfnDestroyDescriptorSetLayout = unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
pub(super) type PfnCreatePipelineLayout = unsafe extern "C" fn(VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult;
pub(super) type PfnDestroyPipelineLayout = unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
#[repr(C)]
pub(super) struct VkPipelineCacheCreateInfo {
    pub(super) s_type: u32,
    pub(super) p_next: *const c_void,
    pub(super) flags: VkFlags,
    pub(super) initial_data_size: usize,
    pub(super) p_initial_data: *const c_void,
}

pub(super) type PfnCreatePipelineCache = unsafe extern "C" fn(VkDevice, *const VkPipelineCacheCreateInfo, *const c_void, *mut VkPipelineCache) -> VkResult;
pub(super) type PfnGetPipelineCacheData = unsafe extern "C" fn(VkDevice, VkPipelineCache, *mut usize, *mut c_void) -> VkResult;
pub(super) type PfnDestroyPipelineCache = unsafe extern "C" fn(VkDevice, VkPipelineCache, *const c_void);
pub(super) type PfnCreateComputePipelines = unsafe extern "C" fn(VkDevice, VkPipelineCache, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult;
pub(super) type PfnDestroyPipeline = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);
pub(super) type PfnCreateDescriptorPool = unsafe extern "C" fn(VkDevice, *const VkDescriptorPoolCreateInfo, *const c_void, *mut VkDescriptorPool) -> VkResult;
pub(super) type PfnDestroyDescriptorPool = unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void);
pub(super) type PfnAllocateDescriptorSets = unsafe extern "C" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult;
pub(super) type PfnFreeDescriptorSets = unsafe extern "C" fn(VkDevice, VkDescriptorPool, u32, *const VkDescriptorSet) -> VkResult;
pub(super) type PfnResetDescriptorPool = unsafe extern "C" fn(VkDevice, VkDescriptorPool, VkFlags) -> VkResult;
pub(super) type PfnUpdateDescriptorSets = unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
pub(super) type PfnCreateCommandPool = unsafe extern "C" fn(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult;
pub(super) type PfnDestroyCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
pub(super) type PfnAllocateCommandBuffers = unsafe extern "C" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult;
pub(super) type PfnResetCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult;
pub(super) type PfnBeginCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
pub(super) type PfnEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;
pub(super) type PfnCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline);
pub(super) type PfnCmdBindDescriptorSets = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, *const u32);
pub(super) type PfnCmdPushConstants = unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
pub(super) type PfnCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
pub(super) type PfnCmdPipelineBarrier = unsafe extern "C" fn(VkCommandBuffer, VkFlags, VkFlags, VkFlags, u32, *const VkMemoryBarrier, u32, *const c_void, u32, *const c_void);
pub(super) type PfnCmdCopyBuffer = unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy);
pub(super) type PfnCmdFillBuffer = unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32);
pub(super) type PfnCreateFence = unsafe extern "C" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> VkResult;
pub(super) type PfnDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
pub(super) type PfnWaitForFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;
pub(super) type PfnResetFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult;
pub(super) type PfnQueueSubmit = unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
pub(super) type PfnQueueWaitIdle = unsafe extern "C" fn(VkQueue) -> VkResult;
pub(super) type PfnCreateQueryPool = unsafe extern "C" fn(VkDevice, *const VkQueryPoolCreateInfo, *const c_void, *mut VkQueryPool) -> VkResult;
pub(super) type PfnDestroyQueryPool = unsafe extern "C" fn(VkDevice, VkQueryPool, *const c_void);
pub(super) type PfnCmdResetQueryPool = unsafe extern "C" fn(VkCommandBuffer, VkQueryPool, u32, u32);
pub(super) type PfnCmdWriteTimestamp = unsafe extern "C" fn(VkCommandBuffer, VkFlags, VkQueryPool, u32);
pub(super) type PfnGetQueryPoolResults = unsafe extern "C" fn(VkDevice, VkQueryPool, u32, u32, usize, *mut c_void, VkDeviceSize, VkFlags) -> VkResult;
pub(super) type PfnEnumerateInstanceVersion = unsafe extern "C" fn(*mut u32) -> VkResult;
pub(super) type PfnGetPhysicalDeviceFeatures2 = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
pub(super) type PfnGetPhysicalDeviceProperties2 = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
pub(super) type PfnEnumerateDeviceExtensionProperties = unsafe extern "C" fn(VkPhysicalDevice, *const c_char, *mut u32, *mut VkExtensionProperties) -> VkResult;
pub(super) type PfnGetDeviceProcAddr = unsafe extern "C" fn(VkDevice, *const c_char) -> *mut c_void;
pub(super) type PfnGetPipelineExecutablePropertiesKHR = unsafe extern "C" fn(VkDevice, *const VkPipelineInfoKHR, *mut u32, *mut VkPipelineExecutablePropertiesKHR) -> VkResult;
pub(super) type PfnGetPipelineExecutableStatisticsKHR = unsafe extern "C" fn(VkDevice, *const VkPipelineExecutableInfoKHR, *mut u32, *mut VkPipelineExecutableStatisticKHR) -> VkResult;

pub(super) unsafe fn load_vk_proc<T>(get_proc: PfnGetInstanceProcAddr, inst: VkInstance, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = unsafe { get_proc(inst, c.as_ptr()) };
    if p.is_null() {
        Err(format!("vkGetInstanceProcAddr({name}) returned NULL"))
    } else {
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
}
