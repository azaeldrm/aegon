//! Zero-SDK, zero-dependency Vulkan 1.1 Compute runtime via `dlopen("libvulkan.so")` / `libvulkan.so.1`.
//! Works identically across Qualcomm Adreno 750, MediaTek Mali-G710, and Linux desktop GPUs.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;

mod ffi;
mod spirv;
mod verify;
mod push;
mod matrix;
mod pipeline;
mod attention;
mod buffer;
mod profile;
mod descriptors;
mod sync;
mod context;
mod init;
mod dispatch;
mod kv;
mod matmul;

pub use ffi::*;
use spirv::*;
pub use verify::*;
pub use push::*;
pub use matrix::*;
pub use pipeline::*;
pub use attention::*;
pub use buffer::*;
use profile::*;
use descriptors::*;
#[cfg(debug_assertions)]
use sync::*;
pub use context::*;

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

#[cfg(test)]
mod tests;
