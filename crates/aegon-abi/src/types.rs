use super::*;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonBackend {
    Auto = 0,
    Cpu = 1,
    Hexagon = 2,
    Vulkan = 3,
}

impl TryFrom<c_int> for AegonBackend {
    type Error = ();
    fn try_from(v: c_int) -> Result<Self, ()> {
        match v {
            0 => Ok(AegonBackend::Auto),
            1 => Ok(AegonBackend::Cpu),
            2 => Ok(AegonBackend::Hexagon),
            3 => Ok(AegonBackend::Vulkan),
            _ => Err(()),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonStatus {
    Ok = 0,
    ErrInvalidArg = -1,
    ErrIo = -2,
    ErrFormat = -3,
    ErrBackend = -4,
    ErrOom = -5,
    ErrContextFull = -6,
    ErrCancelled = -7,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonPackProfile {
    Q4 = 0,
    Q3M = 1,
    Q3S = 2,
}

impl TryFrom<c_int> for AegonPackProfile {
    type Error = ();
    fn try_from(v: c_int) -> Result<Self, ()> {
        match v {
            0 => Ok(AegonPackProfile::Q4),
            1 => Ok(AegonPackProfile::Q3M),
            2 => Ok(AegonPackProfile::Q3S),
            _ => Err(()),
        }
    }
}

impl From<AegonPackProfile> for PackProfile {
    fn from(p: AegonPackProfile) -> Self {
        match p {
            AegonPackProfile::Q4 => PackProfile::Q4,
            AegonPackProfile::Q3M => PackProfile::Q3M,
            AegonPackProfile::Q3S => PackProfile::Q3S,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonSpeculativeMode {
    Default = 0,
    On = 1,
    Off = 2,
}

impl TryFrom<u32> for AegonSpeculativeMode {
    type Error = ();
    fn try_from(v: u32) -> Result<Self, ()> {
        match v {
            0 => Ok(AegonSpeculativeMode::Default),
            1 => Ok(AegonSpeculativeMode::On),
            2 => Ok(AegonSpeculativeMode::Off),
            _ => Err(()),
        }
    }
}

pub type AegonPackProgressCb =
    Option<unsafe extern "C" fn(f32, *const c_char, *mut c_void) -> c_int>;

#[repr(C)]
pub struct AegonEngineOpts {
    pub backend: AegonBackend,
    pub num_threads: u32,
    pub dsp_lib_dir: *const c_char,
    pub vk_cache_path: *const c_char,
    pub max_context_len: u32,
    pub speculative_mode: u32,
}

#[repr(C)]
pub(super) struct RawAegonEngineOpts {
    pub(super) backend: c_int,
    pub(super) num_threads: u32,
    pub(super) dsp_lib_dir: *const c_char,
    pub(super) vk_cache_path: *const c_char,
    pub(super) max_context_len: u32,
    pub(super) speculative_mode: u32,
}

const _: () = {
    assert!(
        std::mem::size_of::<AegonBackend>() == std::mem::size_of::<c_int>(),
        "aegon_backend_t must match C int size"
    );
    assert!(
        std::mem::align_of::<AegonBackend>() == std::mem::align_of::<c_int>(),
        "aegon_backend_t must match C int align"
    );
    assert!(
        std::mem::size_of::<AegonStatus>() == std::mem::size_of::<c_int>(),
        "aegon_status_t must match C int size"
    );
    assert!(
        std::mem::align_of::<AegonStatus>() == std::mem::align_of::<c_int>(),
        "aegon_status_t must match C int align"
    );
    assert!(
        std::mem::size_of::<AegonPackProfile>() == std::mem::size_of::<c_int>(),
        "aegon_pack_profile_t must match C int size"
    );
    assert!(
        std::mem::align_of::<AegonPackProfile>() == std::mem::align_of::<c_int>(),
        "aegon_pack_profile_t must match C int align"
    );
    assert!(
        std::mem::size_of::<AegonSpeculativeMode>() == std::mem::size_of::<c_int>(),
        "aegon_speculative_mode_t must match C int size"
    );
    assert!(
        std::mem::align_of::<AegonSpeculativeMode>() == std::mem::align_of::<c_int>(),
        "aegon_speculative_mode_t must match C int align"
    );
    assert!(
        std::mem::size_of::<AegonTokenCb>() == std::mem::size_of::<*const c_void>(),
        "aegon_token_cb must have C function pointer size"
    );
    assert!(
        std::mem::align_of::<AegonTokenCb>() == std::mem::align_of::<*const c_void>(),
        "aegon_token_cb must have C function pointer align"
    );
    assert!(
        std::mem::size_of::<AegonPackProgressCb>() == std::mem::size_of::<*const c_void>(),
        "aegon_pack_progress_cb must have C function pointer size"
    );
    assert!(
        std::mem::align_of::<AegonPackProgressCb>() == std::mem::align_of::<*const c_void>(),
        "aegon_pack_progress_cb must have C function pointer align"
    );
    assert!(
        std::mem::size_of::<RawAegonEngineOpts>() == std::mem::size_of::<AegonEngineOpts>(),
        "RawAegonEngineOpts size must match AegonEngineOpts"
    );
    assert!(
        std::mem::align_of::<RawAegonEngineOpts>() == std::mem::align_of::<AegonEngineOpts>(),
        "RawAegonEngineOpts align must match AegonEngineOpts"
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, backend)
            == std::mem::offset_of!(AegonEngineOpts, backend),
        "RawAegonEngineOpts.backend offset must match AegonEngineOpts"
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, num_threads)
            == std::mem::offset_of!(AegonEngineOpts, num_threads),
        "RawAegonEngineOpts.num_threads offset must match AegonEngineOpts"
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, dsp_lib_dir)
            == std::mem::offset_of!(AegonEngineOpts, dsp_lib_dir),
        "RawAegonEngineOpts.dsp_lib_dir offset must match AegonEngineOpts"
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, vk_cache_path)
            == std::mem::offset_of!(AegonEngineOpts, vk_cache_path),
        "RawAegonEngineOpts.vk_cache_path offset must match AegonEngineOpts"
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, max_context_len)
            == std::mem::offset_of!(AegonEngineOpts, max_context_len),
        "RawAegonEngineOpts.max_context_len offset must match AegonEngineOpts"
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, speculative_mode)
            == std::mem::offset_of!(AegonEngineOpts, speculative_mode),
        "RawAegonEngineOpts.speculative_mode offset must match AegonEngineOpts"
    );
};

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<AegonEngineOpts>() == 32, "aegon_engine_opts_t size must be 32 on LP64");
    assert!(std::mem::align_of::<AegonEngineOpts>() == 8, "aegon_engine_opts_t align must be 8 on LP64");
    assert!(std::mem::offset_of!(AegonEngineOpts, backend) == 0, "aegon_engine_opts_t.backend offset");
    assert!(std::mem::offset_of!(AegonEngineOpts, num_threads) == 4, "aegon_engine_opts_t.num_threads offset");
    assert!(std::mem::offset_of!(AegonEngineOpts, dsp_lib_dir) == 8, "aegon_engine_opts_t.dsp_lib_dir offset");
    assert!(std::mem::offset_of!(AegonEngineOpts, vk_cache_path) == 16, "aegon_engine_opts_t.vk_cache_path offset");
    assert!(std::mem::offset_of!(AegonEngineOpts, max_context_len) == 24, "aegon_engine_opts_t.max_context_len offset");
    assert!(std::mem::offset_of!(AegonEngineOpts, speculative_mode) == 28, "aegon_engine_opts_t.speculative_mode offset");

    assert!(std::mem::size_of::<AegonSessionOpts>() == 32, "aegon_session_opts_t size must be 32 on LP64");
    assert!(std::mem::align_of::<AegonSessionOpts>() == 8, "aegon_session_opts_t align must be 8 on LP64");
    assert!(std::mem::offset_of!(AegonSessionOpts, max_context_len) == 0, "aegon_session_opts_t.max_context_len offset");
    assert!(std::mem::offset_of!(AegonSessionOpts, temperature) == 4, "aegon_session_opts_t.temperature offset");
    assert!(std::mem::offset_of!(AegonSessionOpts, top_p) == 8, "aegon_session_opts_t.top_p offset");
    assert!(std::mem::offset_of!(AegonSessionOpts, top_k) == 12, "aegon_session_opts_t.top_k offset");
    assert!(std::mem::offset_of!(AegonSessionOpts, seed) == 16, "aegon_session_opts_t.seed offset");
    assert!(std::mem::offset_of!(AegonSessionOpts, speculative_mode) == 24, "aegon_session_opts_t.speculative_mode offset");

    assert!(std::mem::size_of::<AegonStats>() == 40, "aegon_stats_t size must be 40 on LP64");
    assert!(std::mem::align_of::<AegonStats>() == 8, "aegon_stats_t align must be 8 on LP64");
    assert!(std::mem::offset_of!(AegonStats, active_backend) == 0, "aegon_stats_t.active_backend offset");
    assert!(std::mem::offset_of!(AegonStats, prefill_tokens) == 4, "aegon_stats_t.prefill_tokens offset");
    assert!(std::mem::offset_of!(AegonStats, prefill_ms) == 8, "aegon_stats_t.prefill_ms offset");
    assert!(std::mem::offset_of!(AegonStats, decode_tokens) == 16, "aegon_stats_t.decode_tokens offset");
    assert!(std::mem::offset_of!(AegonStats, decode_ms) == 24, "aegon_stats_t.decode_ms offset");
    assert!(std::mem::offset_of!(AegonStats, vtcm_bytes) == 32, "aegon_stats_t.vtcm_bytes offset");

    assert!(std::mem::size_of::<AegonSpecStats>() == 80, "aegon_spec_stats_t size must be 80 on LP64");
    assert!(std::mem::align_of::<AegonSpecStats>() == 8, "aegon_spec_stats_t align must be 8 on LP64");
    assert!(std::mem::offset_of!(AegonSpecStats, ngram_rounds) == 0, "aegon_spec_stats_t.ngram_rounds offset");
    assert!(std::mem::offset_of!(AegonSpecStats, ngram_drafted) == 8, "aegon_spec_stats_t.ngram_drafted offset");
    assert!(std::mem::offset_of!(AegonSpecStats, ngram_accepted) == 16, "aegon_spec_stats_t.ngram_accepted offset");
    assert!(std::mem::offset_of!(AegonSpecStats, mtp_rounds) == 24, "aegon_spec_stats_t.mtp_rounds offset");
    assert!(std::mem::offset_of!(AegonSpecStats, mtp_drafted) == 32, "aegon_spec_stats_t.mtp_drafted offset");
    assert!(std::mem::offset_of!(AegonSpecStats, mtp_accepted) == 40, "aegon_spec_stats_t.mtp_accepted offset");
    assert!(std::mem::offset_of!(AegonSpecStats, plain_steps) == 48, "aegon_spec_stats_t.plain_steps offset");
    assert!(std::mem::offset_of!(AegonSpecStats, draft_ms) == 56, "aegon_spec_stats_t.draft_ms offset");
    assert!(std::mem::offset_of!(AegonSpecStats, verify_ms) == 64, "aegon_spec_stats_t.verify_ms offset");
    assert!(std::mem::offset_of!(AegonSpecStats, plain_ms) == 72, "aegon_spec_stats_t.plain_ms offset");
};

#[repr(C)]
pub struct AegonSessionOpts {
    pub max_context_len: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
    pub speculative_mode: u32,
}

#[repr(C)]
pub struct AegonStats {
    pub active_backend: AegonBackend,
    pub prefill_tokens: u32,
    pub prefill_ms: f64,
    pub decode_tokens: u32,
    pub decode_ms: f64,
    pub vtcm_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AegonSpecStats {
    pub ngram_rounds: u64,
    pub ngram_drafted: u64,
    pub ngram_accepted: u64,
    pub mtp_rounds: u64,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
    pub plain_steps: u64,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub plain_ms: f64,
}

pub type AegonTokenCb =
    Option<unsafe extern "C" fn(i32, *const c_char, usize, *mut c_void) -> c_int>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcMemoryKiB {
    pub vm_hwm_kib: Option<u64>,
    pub vm_rss_kib: Option<u64>,
}

pub fn parse_proc_status_memory_kib(status_text: &str) -> ProcMemoryKiB {
    let mut mem = ProcMemoryKiB::default();
    for line in status_text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            mem.vm_hwm_kib = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            mem.vm_rss_kib = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        }
    }
    mem
}

pub fn read_proc_self_memory_kib() -> Option<ProcMemoryKiB> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let mem = parse_proc_status_memory_kib(&text);
    if mem.vm_hwm_kib.is_some() || mem.vm_rss_kib.is_some() {
        Some(mem)
    } else {
        None
    }
}
