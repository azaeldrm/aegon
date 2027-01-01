use super::*;
use std::sync::RwLock;

pub const AEGON_ABI_VERSION: i32 = 1;
pub const DEFAULT_NPU_WAIT_MS: i32 = 2_000;
pub const VALID_SKIP_ROUTES_MASK: i32 =
    (1 << (AegonRoute::Npu as i32)) | (1 << (AegonRoute::Gpu as i32)) | (1 << (AegonRoute::Cpu as i32));

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonStatus {
    Ok = 0,
    ErrInvalidUse = 1,
    ErrOutOfMemory = 2,
    ErrModelInvalid = 3,
    ErrHardwareFailed = 4,
    ErrNpuBusy = 5,
    ErrEngineBusy = 6,
    ErrCancelled = 7,
    ErrTimeout = 8,
    ErrInput = 9,
    ErrInputTooLong = 10,
    ErrPermission = 11,
    ErrInternal = 12,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonRoute {
    Auto = 0,
    Npu = 1,
    Gpu = 2,
    Cpu = 3,
}

impl TryFrom<c_int> for AegonRoute {
    type Error = ();
    fn try_from(v: c_int) -> Result<Self, ()> {
        match v {
            0 => Ok(AegonRoute::Auto),
            1 => Ok(AegonRoute::Npu),
            2 => Ok(AegonRoute::Gpu),
            3 => Ok(AegonRoute::Cpu),
            _ => Err(()),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonLogLevel {
    Info = 0,
    Warn = 1,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonHardwareEventType {
    Yielded = 0,
    Resumed = 1,
    Waiting = 2,
    FellBack = 3,
    Returned = 4,
    NpuDropped = 5,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AegonHardwareReason {
    None = 0,
    NpuBusy = 1,
    NpuFailed = 2,
    NotSupported = 3,
    AppRequest = 4,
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

pub type AegonLogFn = Option<unsafe extern "C" fn(i32, *const c_char, *mut c_void)>;
pub type AegonHardwareFn =
    Option<unsafe extern "C" fn(*const AegonHardwareEvent, *mut c_void)>;
pub type AegonTokenFn =
    Option<unsafe extern "C" fn(i32, *const c_char, usize, *mut c_void) -> i32>;
pub type AegonPackProgressFn =
    Option<unsafe extern "C" fn(f32, *const c_char, *mut c_void) -> i32>;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AegonHardwareEvent {
    pub struct_size: usize,
    pub r#type: i32,
    pub route: i32,
    pub reason: i32,
    pub job: i64,
    pub waited_ms: f64,
}

impl AegonHardwareEvent {
    pub fn new(
        event_type: AegonHardwareEventType,
        route: AegonRoute,
        reason: AegonHardwareReason,
        job: i64,
        waited_ms: f64,
    ) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            r#type: event_type as i32,
            route: route as i32,
            reason: reason as i32,
            job,
            waited_ms,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AegonOptions {
    pub struct_size: usize,
    pub model_path: *const c_char,
    pub route: AegonRoute,
    pub threads: i32,
    pub low_priority: i32,
    pub npu_wait_ms: i32,
    pub dsp_lib_dir: *const c_char,
    pub vk_cache_path: *const c_char,
    pub max_context_len: u32,
    pub speculative_mode: u32,
    pub moe_top_k: u32,
    pub skip_routes: i32,
}

impl Default for AegonOptions {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            model_path: std::ptr::null(),
            route: AegonRoute::Auto,
            threads: 0,
            low_priority: 1,
            npu_wait_ms: DEFAULT_NPU_WAIT_MS,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: 0,
            speculative_mode: AegonSpeculativeMode::Default as u32,
            moe_top_k: 0,
            skip_routes: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RawAegonOptions {
    pub(super) struct_size: usize,
    pub(super) model_path: *const c_char,
    pub(super) route: c_int,
    pub(super) threads: i32,
    pub(super) low_priority: i32,
    pub(super) npu_wait_ms: i32,
    pub(super) dsp_lib_dir: *const c_char,
    pub(super) vk_cache_path: *const c_char,
    pub(super) max_context_len: u32,
    pub(super) speculative_mode: u32,
    pub(super) moe_top_k: u32,
    pub(super) skip_routes: i32,
}

impl Default for RawAegonOptions {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            model_path: std::ptr::null(),
            route: AegonRoute::Auto as c_int,
            threads: 0,
            low_priority: 1,
            npu_wait_ms: DEFAULT_NPU_WAIT_MS,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: 0,
            speculative_mode: AegonSpeculativeMode::Default as u32,
            moe_top_k: 0,
            skip_routes: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AegonModelInfo {
    pub struct_size: usize,
    pub id: *const c_char,
    pub name: *const c_char,
    pub family: *const c_char,
    pub license: *const c_char,
    pub memory_bytes: i64,
    pub route: AegonRoute,
    pub max_context_len: u32,
    pub vocab_size: u32,
    pub has_vision: i32,
    pub is_moe: i32,
    pub max_loops: u32,
    pub vtcm_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AegonImage {
    pub struct_size: usize,
    pub rgb: *const u8,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub max_tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AegonGenerateParams {
    pub struct_size: usize,
    pub prompt: *const c_char,
    pub prompt_len: usize,
    pub listener: AegonTokenFn,
    pub listener_user: *mut c_void,
    pub job: i64,
    pub max_new_tokens: u32,
    pub max_context_len: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
    pub speculative_mode: u32,
    pub images: *const AegonImage,
    pub image_count: usize,
}

impl Default for AegonGenerateParams {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            prompt: std::ptr::null(),
            prompt_len: 0,
            listener: None,
            listener_user: std::ptr::null_mut(),
            job: 0,
            max_new_tokens: 256,
            max_context_len: 0,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 64,
            seed: 0,
            speculative_mode: AegonSpeculativeMode::Default as u32,
            images: std::ptr::null(),
            image_count: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AegonResult {
    pub struct_size: usize,
    pub job: i64,
    pub route: AegonRoute,
    pub fell_back: i32,
    pub fallback_reason: AegonHardwareReason,
    pub hardware_wait_ms: f64,
    pub first_output_ms: f64,
    pub total_ms: f64,
    pub stopped: i32,
    pub prefill_tokens: u32,
    pub prefill_ms: f64,
    pub decode_tokens: u32,
    pub decode_ms: f64,
    pub vtcm_bytes: u64,
}

impl Default for AegonResult {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            job: 0,
            route: AegonRoute::Cpu,
            fell_back: 0,
            fallback_reason: AegonHardwareReason::None,
            hardware_wait_ms: 0.0,
            first_output_ms: 0.0,
            total_ms: 0.0,
            stopped: 0,
            prefill_tokens: 0,
            prefill_ms: 0.0,
            decode_tokens: 0,
            decode_ms: 0.0,
            vtcm_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AegonSessionOpts {
    pub struct_size: usize,
    pub max_context_len: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
    pub speculative_mode: u32,
}

impl Default for AegonSessionOpts {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            max_context_len: 0,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 64,
            seed: 0,
            speculative_mode: AegonSpeculativeMode::Default as u32,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AegonStats {
    pub struct_size: usize,
    pub route: AegonRoute,
    pub prefill_tokens: u32,
    pub prefill_ms: f64,
    pub decode_tokens: u32,
    pub decode_ms: f64,
    pub vtcm_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AegonSpecStats {
    pub struct_size: usize,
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

impl Default for AegonSpecStats {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            ngram_rounds: 0,
            ngram_drafted: 0,
            ngram_accepted: 0,
            mtp_rounds: 0,
            mtp_drafted: 0,
            mtp_accepted: 0,
            plain_steps: 0,
            draft_ms: 0.0,
            verify_ms: 0.0,
            plain_ms: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AegonVisionStats {
    pub struct_size: usize,
    pub images: u32,
    pub image_tokens: u32,
    pub encode_ms: f64,
    pub load_ms: f64,
    pub encoder_route: AegonRoute,
}

const _: () = {
    assert!(
        std::mem::size_of::<AegonStatus>() == std::mem::size_of::<c_int>(),
        "aegon_status must match C int size"
    );
    assert!(
        std::mem::size_of::<AegonRoute>() == std::mem::size_of::<c_int>(),
        "aegon_route must match C int size"
    );
    assert!(
        std::mem::size_of::<AegonLogLevel>() == std::mem::size_of::<c_int>(),
        "aegon_log_level must match C int size"
    );
    assert!(
        std::mem::size_of::<AegonHardwareEventType>() == std::mem::size_of::<c_int>(),
        "aegon_hardware_event_type must match C int size"
    );
    assert!(
        std::mem::size_of::<AegonHardwareReason>() == std::mem::size_of::<c_int>(),
        "aegon_hardware_reason must match C int size"
    );
    assert!(
        std::mem::size_of::<RawAegonOptions>() == std::mem::size_of::<AegonOptions>(),
        "RawAegonOptions size must match AegonOptions"
    );
    assert!(
        std::mem::align_of::<RawAegonOptions>() == std::mem::align_of::<AegonOptions>(),
        "RawAegonOptions align must match AegonOptions"
    );
    assert!(
        std::mem::offset_of!(RawAegonOptions, route) == std::mem::offset_of!(AegonOptions, route),
        "RawAegonOptions.route offset must match AegonOptions"
    );
    assert!(
        std::mem::offset_of!(RawAegonOptions, skip_routes)
            == std::mem::offset_of!(AegonOptions, skip_routes),
        "RawAegonOptions.skip_routes offset must match AegonOptions"
    );
    assert!(
        std::mem::offset_of!(AegonHardwareEvent, struct_size) == 0,
        "AegonHardwareEvent must start with struct_size"
    );
    assert!(
        std::mem::offset_of!(AegonOptions, struct_size) == 0,
        "AegonOptions must start with struct_size"
    );
    assert!(
        std::mem::offset_of!(AegonModelInfo, struct_size) == 0,
        "AegonModelInfo must start with struct_size"
    );
    assert!(
        std::mem::offset_of!(AegonGenerateParams, struct_size) == 0,
        "AegonGenerateParams must start with struct_size"
    );
    assert!(
        std::mem::offset_of!(AegonResult, struct_size) == 0,
        "AegonResult must start with struct_size"
    );
    assert!(
        std::mem::offset_of!(AegonSessionOpts, struct_size) == 0,
        "AegonSessionOpts must start with struct_size"
    );
    assert!(
        std::mem::offset_of!(AegonStats, struct_size) == 0,
        "AegonStats must start with struct_size"
    );
    assert!(
        std::mem::offset_of!(AegonSpecStats, struct_size) == 0,
        "AegonSpecStats must start with struct_size"
    );
    assert!(
        std::mem::offset_of!(AegonVisionStats, struct_size) == 0,
        "AegonVisionStats must start with struct_size"
    );
};

// SAFETY: caller ensures `dst` points to `caller_size` writable bytes and `src` is a valid `T` starting with `struct_size: usize`.
pub(super) unsafe fn write_versioned_struct<T: Copy>(
    dst: *mut T,
    caller_size: usize,
    mut src: T,
) {
    let full = std::mem::size_of::<T>();
    let n = if caller_size == 0 {
        full
    } else {
        caller_size.min(full)
    };
    if n >= std::mem::size_of::<usize>() {
        // SAFETY: `T` starts with `struct_size: usize` as checked by static assertions.
        unsafe {
            *(&mut src as *mut T as *mut usize) = n;
        }
    }
    // SAFETY: `dst` has at least `n` writable bytes and `src` has at least `n` readable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&src as *const T).cast::<u8>(),
            dst.cast::<u8>(),
            n,
        );
    }
}

// SAFETY: caller ensures `src` points to at least `struct_size` readable bytes starting with `struct_size: usize`.
pub(super) unsafe fn read_versioned_struct<T: Copy + Default>(
    src: *const T,
) -> Result<T, &'static str> {
    if src.is_null() {
        return Err("null struct pointer");
    }
    // SAFETY: `src` is non-null and starts with `struct_size: usize`.
    let caller_size = unsafe { *src.cast::<usize>() };
    if caller_size < std::mem::size_of::<usize>() {
        return Err("struct_size is smaller than sizeof(size_t)");
    }
    let mut dst = T::default();
    let copy_len = caller_size.min(std::mem::size_of::<T>());
    // SAFETY: `src` has at least `copy_len` readable bytes and `dst` has `size_of::<T>() >= copy_len`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            src.cast::<u8>(),
            (&mut dst as *mut T).cast::<u8>(),
            copy_len,
        );
        *(&mut dst as *mut T as *mut usize) = copy_len;
    }
    Ok(dst)
}

static LOG_SINK: RwLock<Option<(unsafe extern "C" fn(i32, *const c_char, *mut c_void), usize)>> =
    RwLock::new(None);

pub(crate) fn aegon_log(level: AegonLogLevel, message: &str) {
    let sink = *LOG_SINK.read().unwrap_or_else(|e| e.into_inner());
    if let Some((f, user)) = sink {
        let clean = message.replace('\0', " ");
        if let Ok(c_msg) = CString::new(clean) {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: `f` and `user` were registered by the caller of `aegon_log_set`.
                unsafe { f(level as i32, c_msg.as_ptr(), user as *mut c_void) };
            }));
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_abi_version() -> i32 {
    AEGON_ABI_VERSION
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_status_name(status: c_int) -> *const c_char {
    match status {
        0 => c"OK".as_ptr(),
        1 => c"INVALID_USE".as_ptr(),
        2 => c"OUT_OF_MEMORY".as_ptr(),
        3 => c"MODEL_INVALID".as_ptr(),
        4 => c"HARDWARE_FAILED".as_ptr(),
        5 => c"NPU_BUSY".as_ptr(),
        6 => c"ENGINE_BUSY".as_ptr(),
        7 => c"CANCELLED".as_ptr(),
        8 => c"TIMEOUT".as_ptr(),
        9 => c"INPUT".as_ptr(),
        10 => c"INPUT_TOO_LONG".as_ptr(),
        11 => c"PERMISSION".as_ptr(),
        12 => c"INTERNAL".as_ptr(),
        _ => c"UNKNOWN".as_ptr(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_log_set(fn_ptr: AegonLogFn, user: *mut c_void) {
    ffi_void_guard("aegon_log_set", || {
        let mut slot = LOG_SINK.write().unwrap_or_else(|e| e.into_inner());
        *slot = fn_ptr.map(|f| (f, user as usize));
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_options_init(p: *mut AegonOptions, struct_size: usize) {
    ffi_void_guard("aegon_options_init", || {
        if p.is_null() || struct_size == 0 {
            return;
        }
        // SAFETY: caller provides `struct_size` writable bytes at `p`.
        unsafe {
            std::ptr::write_bytes(p.cast::<u8>(), 0, struct_size);
            write_versioned_struct(p, struct_size, AegonOptions::default());
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_generate_params_init(
    p: *mut AegonGenerateParams,
    struct_size: usize,
) {
    ffi_void_guard("aegon_generate_params_init", || {
        if p.is_null() || struct_size == 0 {
            return;
        }
        // SAFETY: caller provides `struct_size` writable bytes at `p`.
        unsafe {
            std::ptr::write_bytes(p.cast::<u8>(), 0, struct_size);
            write_versioned_struct(p, struct_size, AegonGenerateParams::default());
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_opts_init(p: *mut AegonSessionOpts, struct_size: usize) {
    ffi_void_guard("aegon_session_opts_init", || {
        if p.is_null() || struct_size == 0 {
            return;
        }
        // SAFETY: caller provides `struct_size` writable bytes at `p`.
        unsafe {
            std::ptr::write_bytes(p.cast::<u8>(), 0, struct_size);
            write_versioned_struct(p, struct_size, AegonSessionOpts::default());
        }
    });
}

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
