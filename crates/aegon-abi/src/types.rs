//! C structs and enums of `aegon.h`.

use super::*;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonBackend {
    Auto = 0,
    Cpu = 1,
    Hexagon = 2,
    Vulkan = 3,
    Hybrid = 4,
}

impl TryFrom<c_int> for AegonBackend {
    type Error = ();
    fn try_from(v: c_int) -> Result<Self, ()> {
        match v {
            0 => Ok(AegonBackend::Auto),
            1 => Ok(AegonBackend::Cpu),
            2 => Ok(AegonBackend::Hexagon),
            3 => Ok(AegonBackend::Vulkan),
            4 => Ok(AegonBackend::Hybrid),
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

/// ABI-identical mirror of `AegonEngineOpts` with `backend` as a raw `c_int` so
/// `aegon_engine_create` can read and validate the discriminant without creating
/// a Rust enum value (which would be UB for an out-of-range C `int`).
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
    assert!(std::mem::size_of::<AegonBackend>() == std::mem::size_of::<c_int>());
    assert!(std::mem::align_of::<AegonBackend>() == std::mem::align_of::<c_int>());
    assert!(std::mem::size_of::<AegonPackProfile>() == std::mem::size_of::<c_int>());
    assert!(std::mem::align_of::<AegonPackProfile>() == std::mem::align_of::<c_int>());
    assert!(std::mem::size_of::<AegonSpeculativeMode>() == std::mem::size_of::<c_int>());
    assert!(std::mem::align_of::<AegonSpeculativeMode>() == std::mem::align_of::<c_int>());
    assert!(std::mem::size_of::<RawAegonEngineOpts>() == std::mem::size_of::<AegonEngineOpts>());
    assert!(std::mem::align_of::<RawAegonEngineOpts>() == std::mem::align_of::<AegonEngineOpts>());
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, backend)
            == std::mem::offset_of!(AegonEngineOpts, backend)
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, num_threads)
            == std::mem::offset_of!(AegonEngineOpts, num_threads)
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, dsp_lib_dir)
            == std::mem::offset_of!(AegonEngineOpts, dsp_lib_dir)
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, vk_cache_path)
            == std::mem::offset_of!(AegonEngineOpts, vk_cache_path)
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, max_context_len)
            == std::mem::offset_of!(AegonEngineOpts, max_context_len)
    );
    assert!(
        std::mem::offset_of!(RawAegonEngineOpts, speculative_mode)
            == std::mem::offset_of!(AegonEngineOpts, speculative_mode)
    );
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
