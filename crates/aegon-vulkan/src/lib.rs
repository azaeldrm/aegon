pub mod dflash_vk;
pub mod dory2_vk;
pub mod dspark_vk;
pub mod gemma4_vk;
pub mod mtp_gemma4_vk;
pub mod mtp_qwen35_vk;
pub mod ops;
pub(crate) mod qwen35_moe_vk;
pub mod qwen35_vk;
pub mod qwen4_moe_vk;
pub mod vision;
pub mod vk;
pub(crate) mod vk_expert_cache;

pub use dflash_vk::{
    DFlashGpuDraftDetailed, DFlashGpuQuant, DFlashGpuTiming, DFlashTargetGpu, DFlashVulkanDrafter,
};
pub use dory2_vk::{
    Dory2KvMode, Dory2VulkanModel, Dory2VulkanSession, Dory2VulkanSnapshot,
    planned_dory2_vulkan_bytes,
};
pub use dspark_vk::{DSparkGpuDraftDetailed, DSparkGpuQuant, DSparkGpuTiming, DSparkVulkanDrafter};
pub use gemma4_vk::{
    Gemma4MtpKvLayerLayout, Gemma4MtpKvLayout, Gemma4VulkanModel, Gemma4VulkanSession, MtpKvSlots,
    planned_gemma4_vulkan_bytes,
};
pub use mtp_gemma4_vk::{Gemma4MtpVulkanDrafter, MtpHeadFormat, TargetEmbedGpu};
pub use mtp_qwen35_vk::{Qwen35MtpGpuConfig, Qwen35MtpVulkanDrafter, Qwen35TargetHeadGpu};
pub use qwen35_moe_vk::{Qwen35MoeMode, Qwen35VkMoeBudgetPlan, plan_qwen35_vk_moe_budget_with};
pub use qwen35_vk::{
    Qwen35VulkanModel, Qwen35VulkanSession, plan_qwen35_vulkan_budget, planned_qwen35_vulkan_bytes,
};
pub use qwen4_moe_vk::{Qwen4MoeVulkanModel, Qwen4MoeVulkanSession, planned_qwen4_moe_vulkan_bytes};
pub use vision::{VisionEncodeProfile, VulkanVisionEncoder};
pub use vk::{vk_alloc_count, vk_device_shares_system_ram};
