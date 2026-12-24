pub mod hybrid;
pub mod hybrid_moe;
mod multimodal;
pub use multimodal::parse_ppm;
pub use hybrid::{
    HybridBackendSession, HybridConfig, HybridHandoffStats, HybridModelSlot, HybridSession,
    ProcMemoryKiB, read_proc_self_memory_kib,
};
pub use hybrid_moe::{
    Gemma4StagedFactory, Gemma4StagedHybridModel, Gemma4StagedHybridSession, Qwen35StagedFactory,
    Qwen35StagedHybridModel, Qwen35StagedHybridSession, Qwen4MoeHybridModel, Qwen4MoeHybridSession,
    Qwen4MoeStagedFactory, StagedHybridConfig, StagedHybridFactory, StagedHybridModel,
    StagedHybridSession, StagedHybridStats,
};

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use aegon_core::config::{Gemma4Config, ModelArch, Qwen35Config, with_moe_top_k};
use aegon_core::dory2::Dory2KvMode;
use aegon_core::dspark::{AuxHiddenDeviceView, AuxHiddenDtype, AuxHiddenSink, DSparkConfig};
use aegon_core::mem_guard::{HybridMode, choose_hybrid_mode_live};
use aegon_core::mtp::{
    MtpDrafter, MtpKvSlots, MtpQuantFormat, NgramDrafter, verify_draft_ids_eos,
    verify_draft_with_sampler_eos,
};
use aegon_core::pack::{PackError, PackOptions, PackProfile, PackProgress, pack_file_with_vision};
use aegon_core::quant::f16_to_f32;
use aegon_core::sampler::Sampler;
use aegon_core::spec_policy::{AdaptiveSpecPolicy, DraftCostModel, DraftPlan, MAX_DRAFT_K};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillSpan, spans_len};
use aegon_core::vision_image::RgbImage;
use aegon_core::vision_model::VisionWeights;
use aegon_core::weights::WeightSource;
use aegon_cpu::dory2::{Dory2CpuModel, Dory2CpuSession};
use aegon_cpu::dspark::{DSparkCpuDrafter, DSparkQuantFormat, DSparkTargetHead};
use aegon_cpu::gemma4::{Gemma4CpuModel, Gemma4CpuSession};
use aegon_cpu::mtp_gemma4::{FastGemma4MtpDrafter, Gemma4EmbedSource, Gemma4MtpConfig};
use aegon_cpu::mtp_qwen35::{FastQwen35MtpDrafter, Qwen35MtpConfig};
use aegon_cpu::pool::FastCoreGuard;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_cpu::qwen4_moe::{Qwen4MoeCpuModel, Qwen4MoeCpuSession};
use multimodal::{VisionDevice, VisionRuntime, VisionTotals, interleave};
use aegon_hexagon::dory2_dsp::{
    Dory2HexStateLayout, Dory2HexagonModel, Dory2HexagonSession, dory2_max_hexagon_ctx,
};
use aegon_hexagon::dspark_dsp::{
    DSparkHexagonConfig, DSparkHexagonDrafter, estimate_dspark_dsp_memory,
};
use aegon_hexagon::gemma4_dsp::{
    Gemma4HexagonModel, Gemma4HexagonSession, max_hexagon_ctx as gemma4_max_hexagon_ctx,
    planned_gemma4_hexagon_bytes,
};
use aegon_hexagon::hex_kv_format_from_env;
use aegon_hexagon::mtp_gemma4_dsp::Gemma4MtpDspDrafter;
use aegon_hexagon::mtp_qwen35_dsp::{Qwen35MtpDspConfig, Qwen35MtpDspDrafter};
use aegon_hexagon::qwen35_dsp::{
    Qwen35HexagonModel, Qwen35HexagonSession, max_hexagon_ctx as qwen35_max_hexagon_ctx,
    planned_qwen35_hexagon_bytes,
};
use aegon_hexagon::qwen4_moe_dsp::{
    Qwen4MoeHexagonModel, Qwen4MoeHexagonSession, max_hexagon_ctx as qwen4_moe_max_hexagon_ctx,
    planned_qwen4_moe_hexagon_bytes,
};
use aegon_vulkan::{
    DSparkGpuQuant, DSparkVulkanDrafter, Dory2VulkanModel, Dory2VulkanSession,
    Gemma4MtpVulkanDrafter, Gemma4VulkanModel, Gemma4VulkanSession, MtpHeadFormat,
    Qwen35MtpGpuConfig, Qwen35MtpVulkanDrafter, Qwen35VulkanModel, Qwen35VulkanSession,
    Qwen4MoeVulkanModel, Qwen4MoeVulkanSession,
};
use aegon_vulkan::vk::with_vk_cache_path;

mod types;
mod engine;
mod backends;
mod model;
mod drafter;
mod test_support;
mod session_inner;
mod session;
mod decode;
mod images;
mod packing;

pub use types::*;
pub use engine::*;
pub use model::*;
pub use drafter::*;
pub use test_support::*;
use session_inner::*;
pub use session::*;
pub use decode::*;
pub use images::*;
pub use packing::*;

thread_local! {
    static LAST_ERR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl AsRef<str>) {
    let s = msg.as_ref().replace('\0', " ");
    LAST_ERR.with(|c| {
        *c.borrow_mut() = CString::new(s).unwrap_or_else(|_| CString::new("error").unwrap());
    });
}

#[inline]
fn valid_slice_len<T>(len: usize) -> bool {
    let elem = std::mem::size_of::<T>();
    elem == 0 || len <= (isize::MAX as usize) / elem
}

#[inline]
fn ffi_status_guard(
    fn_name: &'static str,
    panic_status: AegonStatus,
    f: impl FnOnce() -> AegonStatus,
) -> AegonStatus {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(st) => st,
        Err(_) => {
            set_last_error(format!("internal panic in {fn_name}"));
            panic_status
        }
    }
}

#[inline]
fn ffi_void_guard(fn_name: &'static str, f: impl FnOnce()) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
        set_last_error(format!("internal panic in {fn_name}"));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_last_error() -> *const c_char {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        LAST_ERR.with(|c| c.borrow().as_ptr())
    }))
    .unwrap_or(c"".as_ptr())
}

#[cfg(test)]
mod abi_tests;

#[cfg(test)]
mod tests;
