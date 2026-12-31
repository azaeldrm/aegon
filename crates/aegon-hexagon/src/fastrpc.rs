use std::cell::{Cell, RefCell};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

static RPCMEM_ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static DSP_LIBRARY_PATH_LOCK: Mutex<()> = Mutex::new(());
const DSP_LIBRARY_ENV_KEYS: [&str; 2] = ["ADSP_LIBRARY_PATH", "DSP_LIBRARY_PATH"];
const DSP_DEFAULT_SEARCH_DIRS: [&str; 2] = ["/vendor/dsp/cdsp", "/system/lib/rfsa/adsp"];

pub const DEFAULT_NPU_WAIT_MS: u32 = 2_000;
pub const DEFAULT_DSP_HANG_TIMEOUT: Duration = Duration::from_millis(3_000);
pub const RULE8_PHANTOM_BUSY_JOBS: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpuAcquireErrorKind {
    Busy,
    NotSupported,
    Broken,
    Timeout,
    Internal,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NpuLeaseNotice {
    Waiting,
    WaitedMs(f64),
    DroppedHang,
    DroppedBroken,
}

thread_local! {
    static NPU_WAIT_MS_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    static NPU_HANG_TIMEOUT_OVERRIDE: Cell<Option<Duration>> = const { Cell::new(None) };
    static NPU_LEASE_OBSERVER: RefCell<Option<*mut dyn FnMut(NpuLeaseNotice)>> = const { RefCell::new(None) };
}

pub fn with_npu_wait_ms<R>(wait_ms: u32, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u32>);
    impl Drop for Restore {
        fn drop(&mut self) {
            NPU_WAIT_MS_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = NPU_WAIT_MS_OVERRIDE.with(|c| c.replace(Some(wait_ms)));
    let _guard = Restore(prev);
    f()
}

pub fn current_npu_wait_budget() -> Duration {
    let ms = NPU_WAIT_MS_OVERRIDE
        .with(|c| c.get())
        .unwrap_or(DEFAULT_NPU_WAIT_MS);
    Duration::from_millis(ms as u64)
}

pub fn with_npu_hang_timeout<R>(timeout: Duration, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Duration>);
    impl Drop for Restore {
        fn drop(&mut self) {
            NPU_HANG_TIMEOUT_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = NPU_HANG_TIMEOUT_OVERRIDE.with(|c| c.replace(Some(timeout)));
    let _guard = Restore(prev);
    f()
}

pub fn current_npu_hang_timeout() -> Duration {
    NPU_HANG_TIMEOUT_OVERRIDE
        .with(|c| c.get())
        .unwrap_or(DEFAULT_DSP_HANG_TIMEOUT)
}

pub fn with_npu_lease_observer<R>(
    mut observer: impl FnMut(NpuLeaseNotice),
    f: impl FnOnce() -> R,
) -> R {
    struct Restore(Option<*mut dyn FnMut(NpuLeaseNotice)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            NPU_LEASE_OBSERVER.with(|c| *c.borrow_mut() = self.0);
        }
    }
    let dyn_ref: &mut dyn FnMut(NpuLeaseNotice) = &mut observer;
    // SAFETY: pointer lifetime is strictly bounded by this stack frame and restored by Restore on Drop.
    let erased: *mut dyn FnMut(NpuLeaseNotice) = unsafe { std::mem::transmute(dyn_ref) };
    let prev = NPU_LEASE_OBSERVER.with(|c| c.borrow_mut().replace(erased));
    let _guard = Restore(prev);
    f()
}

fn emit_lease_notice(notice: NpuLeaseNotice) {
    NPU_LEASE_OBSERVER.with(|c| {
        if let Some(ptr) = *c.borrow() {
            // SAFETY: pointer is set by with_npu_lease_observer on this thread and valid for this frame.
            unsafe { (&mut *ptr)(notice) };
        }
    });
}

pub fn classify_npu_error(msg: &str) -> NpuAcquireErrorKind {
    if msg.contains("NPU busy (retryable)") {
        NpuAcquireErrorKind::Busy
    } else if msg.contains("NPU hung (timeout)") {
        NpuAcquireErrorKind::Timeout
    } else if msg.contains("NPU dropped (hardware failed)")
        || msg.contains("NPU broken (hardware failed)")
    {
        NpuAcquireErrorKind::Broken
    } else if msg.contains("NPU not supported")
        || msg.contains("is unsupported; requires Hexagon")
        || msg.contains("libcdsprpc.so unavailable")
        || msg.contains("does not fit on Hexagon")
        || msg.contains("exceeds Hexagon")
    {
        NpuAcquireErrorKind::NotSupported
    } else {
        NpuAcquireErrorKind::Internal
    }
}

pub fn run_with_watchdog<T: Send + 'static>(
    hang_timeout: Duration,
    f: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let out = f();
        let _ = tx.send(out);
    });
    rx.recv_timeout(hang_timeout).ok()
}

#[inline]
pub fn rpcmem_alloc_count() -> u64 {
    RPCMEM_ALLOC_COUNT.load(Ordering::Relaxed)
}

const RTLD_NOW: c_int = 2;
pub const CDSP_DOMAIN_ID: c_int = 3;
const DSPRPC_CONTROL_LATENCY: c_uint = 1;
const DSPRPC_CONTROL_UNSIGNED_MODULE: c_uint = 2;
const DSPRPC_GET_DSP_INFO: c_uint = 2;
const DSP_ATTR_ARCH_VER: u32 = 6;
pub const MIN_HEXAGON_ARCH_VER: u32 = 0x68;
pub const DSP_SKEL_URI_V75: &str =
    "file:///libaegon_dsp_skel.so?aegon_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
pub const DSP_SKEL_URI_V68: &str =
    "file:///libaegon_dsp_skel_v68.so?aegon_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
const RPC_PM_QOS: u32 = 1;
const RPC_POLL_QOS: u32 = 3;
const MIN_POLL_QOS_ARCH_VER: u32 = 0x69;
pub const RPCMEM_HEAP_ID_SYSTEM: c_int = 25;
pub const RPCMEM_DEFAULT_FLAGS: u32 = 1;

const NEG_ERRNO_EINTR: c_int = -4;
const NEG_ERRNO_EAGAIN: c_int = -11;
const NEG_ERRNO_EBUSY: c_int = -16;
const NEG_ERRNO_ETIMEDOUT: c_int = -110;
const AEE_EITEMBUSY: u32 = 0x0000_0020;
const AEE_EINTERRUPTED: u32 = 0x0000_002e;
const AEE_EWOULDBLOCK: u32 = 0x0000_0204;
const AEE_DSP_EITEMBUSY: u32 = 0x8000_0420;
const AEE_DSP_EINTERRUPTED: u32 = 0x8000_042e;

pub(crate) const DEFAULT_DSP_ACQUIRE_RETRIES: u32 = 100;
pub(crate) const DEFAULT_DSP_ACQUIRE_RETRY_DELAY: Duration = Duration::from_millis(20);
#[cfg(test)]
pub(crate) const DEFAULT_DSP_ACQUIRE_BUDGET: Duration = Duration::from_millis(2_000);
#[cfg(test)]
pub(crate) const HMX_STEP_POWER_UP: u32 = 5;
pub(crate) const HMX_STEP_ACQUIRE: u32 = 8;

#[inline]
pub(crate) fn hmx_init_ok(out5: u64) -> bool {
    ((out5 >> 40) & 1) != 0
}

#[inline]
pub(crate) fn hmx_init_step(out5: u64) -> u32 {
    ((out5 >> 32) & 0xff) as u32
}

#[inline]
pub(crate) fn is_hmx_acquire_busy(hmx_flag: u32, out5: u64) -> bool {
    (hmx_flag & 1) != 0 && !hmx_init_ok(out5) && hmx_init_step(out5) == HMX_STEP_ACQUIRE
}

fn read_dsp_init_flags() -> (u32, u32) {
    let udma_flags = read_hvx_udma_env();
    let hmx_enable = read_hexagon_hmx_env();
    let hmx_attn = read_hexagon_hmx_attn_env();
    let hmx_flag = if hmx_enable == 0 {
        0u32
    } else if hmx_attn == 0 {
        1u32 | 2u32
    } else {
        1u32
    };
    (udma_flags, hmx_flag)
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum DspInitError {
    TransientBusy(String),
    UnprovenBusy(String),
    Hung(String),
    NotSupported(String),
    Fatal(String),
}

pub(crate) fn is_transient_fastrpc_rc(rc: c_int) -> bool {
    matches!(
        rc,
        NEG_ERRNO_EINTR | NEG_ERRNO_EAGAIN | NEG_ERRNO_EBUSY | NEG_ERRNO_ETIMEDOUT
    ) || matches!(
        rc as u32,
        AEE_EITEMBUSY
            | AEE_EINTERRUPTED
            | AEE_EWOULDBLOCK
            | AEE_DSP_EITEMBUSY
            | AEE_DSP_EINTERRUPTED
    )
}

fn log_dsp_init_status(udma_flags: u32, hmx_flag: u32, init_out: &[u64; 6]) {
    if udma_flags != 0 {
        let out4 = init_out[4];
        let dm_status = (out4 & 0xFFFF_FFFF) as u32;
        let hi = (out4 >> 32) as u32;
        let enabled = (hi & (1u32 << 0)) != 0;
        let probe_ok = (hi & (1u32 << 1)) != 0;
        let timeout = (hi & (1u32 << 2)) != 0;
        let dm_err = (hi & (1u32 << 3)) != 0;
        let mismatch = (hi & (1u32 << 4)) != 0;
        let active_mode = (hi >> 5) & 0x7u32;
        if enabled && probe_ok {
            eprintln!(
                "aegon-hexagon: UDMA enabled (probe ok, mode {active_mode}, dm_status=0x{dm_status:08x})"
            );
        } else {
            eprintln!(
                "aegon-hexagon: UDMA requested (mode {udma_flags}) but probe failed (status 0x{out4:016x}, dm=0x{dm_status:08x}, timeout={}, dm_err={}, mismatch={}), using l2fetch",
                timeout as u8, dm_err as u8, mismatch as u8
            );
        }
    }
    eprintln!(
        "aegon-hexagon: {}",
        format_hmx_init_status(hmx_flag, init_out[5])
    );
}

fn retry_dsp_init_with<FInit, FShutdown, FSleep, FElapsed>(
    max_retries: u32,
    retry_delay: Duration,
    max_budget: Duration,
    hmx_flag: u32,
    mut init_once: FInit,
    mut shutdown: FShutdown,
    mut sleep_fn: FSleep,
    mut elapsed_fn: FElapsed,
) -> Result<[u64; 6], String>
where
    FInit: FnMut() -> Result<[u64; 6], DspInitError>,
    FShutdown: FnMut(),
    FSleep: FnMut(Duration),
    FElapsed: FnMut() -> Duration,
{
    let mut emitted_waiting = false;
    for attempt in 0..=max_retries {
        match init_once() {
            Ok(init_out) => {
                if is_hmx_acquire_busy(hmx_flag, init_out[5]) {
                    shutdown();
                    let elapsed = elapsed_fn();
                    if attempt < max_retries && elapsed < max_budget {
                        if !emitted_waiting {
                            emitted_waiting = true;
                            emit_lease_notice(NpuLeaseNotice::Waiting);
                        }
                        sleep_fn(retry_delay.min(max_budget.saturating_sub(elapsed)));
                        continue;
                    }
                    if emitted_waiting {
                        emit_lease_notice(NpuLeaseNotice::WaitedMs(elapsed.as_secs_f64() * 1e3));
                    }
                    return Err(format!(
                        "aegon-hexagon: NPU busy (retryable): HMX unavailable after {} ms ({}; another NPU runtime may be holding HMX)",
                        elapsed.as_millis(),
                        format_hmx_init_status(hmx_flag, init_out[5])
                    ));
                }
                if emitted_waiting {
                    emit_lease_notice(NpuLeaseNotice::WaitedMs(elapsed_fn().as_secs_f64() * 1e3));
                }
                return Ok(init_out);
            }
            Err(DspInitError::TransientBusy(msg)) | Err(DspInitError::UnprovenBusy(msg)) => {
                let elapsed = elapsed_fn();
                if attempt < max_retries && elapsed < max_budget {
                    if !emitted_waiting {
                        emitted_waiting = true;
                        emit_lease_notice(NpuLeaseNotice::Waiting);
                    }
                    sleep_fn(retry_delay.min(max_budget.saturating_sub(elapsed)));
                    continue;
                }
                if emitted_waiting {
                    emit_lease_notice(NpuLeaseNotice::WaitedMs(elapsed.as_secs_f64() * 1e3));
                }
                return Err(format!(
                    "aegon-hexagon: NPU busy (retryable): DSP init unavailable after {} ms ({msg})",
                    elapsed.as_millis()
                ));
            }
            Err(DspInitError::Hung(msg)) => {
                emit_lease_notice(NpuLeaseNotice::DroppedHang);
                return Err(format!("aegon-hexagon: NPU hung (timeout): {msg}"));
            }
            Err(DspInitError::NotSupported(msg)) => {
                return Err(format!("aegon-hexagon: NPU not supported: {msg}"));
            }
            Err(DspInitError::Fatal(msg)) => {
                emit_lease_notice(NpuLeaseNotice::DroppedBroken);
                return Err(msg);
            }
        }
    }
    unreachable!()
}

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn setenv(name: *const c_char, value: *const c_char, overwrite: c_int) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RemoteBuf {
    pub pv: *mut c_void,
    pub n_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union RemoteArg {
    pub buf: RemoteBuf,
    pub h: u32,
    pub h64: u64,
}

#[repr(C)]
struct RemoteRpcControlUnsignedModule {
    domain: c_int,
    enable: c_int,
}

#[repr(C)]
struct RemoteRpcControlLatency {
    enable: u32,
    latency: u32,
}

#[repr(C)]
struct RemoteDspCapability {
    domain: u32,
    attribute_id: u32,
    capability: u32,
}

const _: () = {
    assert!(
        std::mem::size_of::<RemoteBuf>() == 2 * std::mem::size_of::<usize>(),
        "RemoteBuf must match FastRPC remote_buf (void*, size_t) layout"
    );
    assert!(
        std::mem::size_of::<RemoteArg>() == std::mem::size_of::<RemoteBuf>(),
        "RemoteArg union must match FastRPC remote_arg size"
    );
    assert!(
        std::mem::size_of::<RemoteRpcControlUnsignedModule>() == 8,
        "RemoteRpcControlUnsignedModule must be 8 bytes"
    );
    assert!(
        std::mem::size_of::<RemoteRpcControlLatency>() == 8,
        "RemoteRpcControlLatency must be 8 bytes"
    );
    assert!(
        std::mem::size_of::<RemoteDspCapability>() == 12,
        "RemoteDspCapability must be 12 bytes"
    );
};

type FnRemoteSessionControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
type FnRemoteHandleControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
type FnRemoteHandle64Open = unsafe extern "C" fn(*const c_char, *mut u64) -> c_int;
type FnRemoteHandle64Invoke = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> c_int;
type FnRemoteHandle64Close = unsafe extern "C" fn(u64) -> c_int;
type FnRemoteHandle64Control = unsafe extern "C" fn(u64, u32, *mut c_void, u32) -> c_int;
type FnRpcmemInit = unsafe extern "C" fn();
type FnRpcmemAlloc2 = unsafe extern "C" fn(c_int, u32, usize) -> *mut c_void;
type FnRpcmemAlloc = unsafe extern "C" fn(c_int, u32, c_int) -> *mut c_void;
type FnRpcmemFree = unsafe extern "C" fn(*mut c_void);
type FnRpcmemToFd = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnRemoteMemMap = unsafe extern "C" fn(c_int, c_int, c_int, u64, usize, *mut u64) -> c_int;
type FnRemoteMemUnmap = unsafe extern "C" fn(c_int, u64, usize) -> c_int;

#[inline]
pub const fn remote_scalars_make(method: u32, n_in: u32, n_out: u32) -> u32 {
    ((method & 0x1f) << 24) | ((n_in & 0xff) << 16) | ((n_out & 0xff) << 8)
}

pub fn validate_dsp_arch_ver(raw_arch_ver: u32) -> Result<u32, String> {
    let arch = raw_arch_ver & 0xff;
    if arch < MIN_HEXAGON_ARCH_VER {
        return Err(format!(
            "Hexagon DSP v{arch:x} (0x{raw_arch_ver:x}) is unsupported; requires Hexagon v{:x} or newer",
            MIN_HEXAGON_ARCH_VER
        ));
    }
    Ok(arch)
}

pub fn dsp_skel_uri_for_arch(raw_arch_ver: u32) -> Result<&'static str, String> {
    let arch = validate_dsp_arch_ver(raw_arch_ver)?;
    if arch >= 0x75 {
        Ok(DSP_SKEL_URI_V75)
    } else {
        Ok(DSP_SKEL_URI_V68)
    }
}

pub struct FastRpc {
    remote_session_control: FnRemoteSessionControl,
    remote_handle_control: Option<FnRemoteHandleControl>,
    remote_handle64_open: FnRemoteHandle64Open,
    remote_handle64_invoke: FnRemoteHandle64Invoke,
    remote_handle64_close: FnRemoteHandle64Close,
    remote_handle64_control: Option<FnRemoteHandle64Control>,
    rpcmem_alloc2: Option<FnRpcmemAlloc2>,
    rpcmem_alloc: FnRpcmemAlloc,
    rpcmem_free: FnRpcmemFree,
    rpcmem_to_fd: Option<FnRpcmemToFd>,
    remote_mem_map: Option<FnRemoteMemMap>,
    remote_mem_unmap: Option<FnRemoteMemUnmap>,
    dsp_arch: Option<u32>,
    dsp_dir: Option<String>,
}

unsafe impl Send for FastRpc {}
unsafe impl Sync for FastRpc {}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let c_name = CString::new(name).unwrap();
    let ptr = unsafe { dlsym(handle, c_name.as_ptr()) };
    if ptr.is_null() {
        Err(format!("dlsym({name}) failed"))
    } else {
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }
}

fn normalize_dsp_dir(dir: &str) -> &str {
    if dir.is_empty() {
        return "";
    }
    let trimmed = dir.trim_end_matches('/');
    if trimmed.is_empty() {
        "/"
    } else {
        trimmed
    }
}

fn merge_dsp_library_path(existing: Option<&str>, dsp_dir: &str) -> String {
    let mut entries: Vec<&str> = Vec::new();
    if let Some(raw) = existing {
        for seg in raw.split(';') {
            let norm = normalize_dsp_dir(seg);
            if !norm.is_empty() && !entries.contains(&norm) {
                entries.push(norm);
            }
        }
    }
    let mut prepend: Vec<&str> = Vec::new();
    for seg in dsp_dir.split(';') {
        let norm = normalize_dsp_dir(seg);
        if !norm.is_empty() && !entries.contains(&norm) && !prepend.contains(&norm) {
            prepend.push(norm);
        }
    }
    if !prepend.is_empty() {
        prepend.extend(entries);
        entries = prepend;
    }
    for default_dir in DSP_DEFAULT_SEARCH_DIRS {
        if !entries.contains(&default_dir) {
            entries.push(default_dir);
        }
    }
    entries.join(";")
}

fn ensure_dsp_library_path_with(
    dsp_dir: Option<&str>,
    mut get_env: impl FnMut(&str) -> Option<String>,
    mut set_env: impl FnMut(&str, &str),
) {
    let Some(raw_dir) = dsp_dir else {
        return;
    };
    if !raw_dir.split(';').any(|s| !normalize_dsp_dir(s).is_empty()) {
        return;
    }
    let adsp_cur = get_env(DSP_LIBRARY_ENV_KEYS[0]);
    let dsp_cur = get_env(DSP_LIBRARY_ENV_KEYS[1]);
    let mut seed = String::new();
    if let Some(a) = adsp_cur.as_deref() {
        seed.push_str(a);
    }
    if let Some(d) = dsp_cur.as_deref() {
        if !seed.is_empty() {
            seed.push(';');
        }
        seed.push_str(d);
    }
    let merged = merge_dsp_library_path(
        if seed.is_empty() {
            None
        } else {
            Some(seed.as_str())
        },
        raw_dir,
    );
    for (key, cur) in [
        (DSP_LIBRARY_ENV_KEYS[0], adsp_cur),
        (DSP_LIBRARY_ENV_KEYS[1], dsp_cur),
    ] {
        if cur.as_deref() != Some(merged.as_str()) {
            set_env(key, &merged);
        }
    }
}

fn ensure_dsp_library_path_locked(dsp_dir: Option<&str>) {
    ensure_dsp_library_path_with(
        dsp_dir,
        |key| std::env::var(key).ok(),
        |key, val| {
            if let (Ok(k), Ok(v)) = (CString::new(key), CString::new(val)) {
                // SAFETY: DSP_LIBRARY_PATH_LOCK serializes Aegon's env reads, setenv, and
                // remote_handle64_open calls; setenv is skipped when the env already matches;
                // k and v are valid NUL-terminated CStrings. Co-loaded runtimes must avoid
                // racing setenv against FastRpc::open.
                let rc = unsafe { setenv(k.as_ptr(), v.as_ptr(), 1) };
                if rc != 0 {
                    eprintln!(
                        "aegon-hexagon: warning: setenv({key}) failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
            }
        },
    );
}

fn ensure_dsp_library_path(dsp_dir: Option<&str>) {
    let Some(raw_dir) = dsp_dir else {
        return;
    };
    if !raw_dir.split(';').any(|s| !normalize_dsp_dir(s).is_empty()) {
        return;
    }
    let _guard = DSP_LIBRARY_PATH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_dsp_library_path_locked(Some(raw_dir));
}

impl FastRpc {
    pub fn load(dsp_dir: Option<&str>) -> Result<Self, String> {
        let dsp_dir = match dsp_dir {
            Some(raw) if raw.contains('\0') => {
                return Err("dsp_dir contains interior NUL byte".into());
            }
            Some(raw) => {
                let mut parts: Vec<&str> = Vec::new();
                for seg in raw.split(';') {
                    let norm = normalize_dsp_dir(seg);
                    if !norm.is_empty() && !parts.contains(&norm) {
                        parts.push(norm);
                    }
                }
                if parts.is_empty() {
                    None
                } else {
                    Some(parts.join(";"))
                }
            }
            None => None,
        };
        ensure_dsp_library_path(dsp_dir.as_deref());
        let mut handle = std::ptr::null_mut();
        let mut last_err = String::new();
        for path in ["libcdsprpc.so", "/vendor/lib64/libcdsprpc.so"] {
            let c_path = CString::new(path).unwrap();
            let h = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
            if !h.is_null() {
                handle = h;
                break;
            }
            let e = unsafe { dlerror() };
            if !e.is_null() {
                last_err = unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned();
            }
        }
        if handle.is_null() {
            return Err(format!("libcdsprpc.so unavailable: {last_err}"));
        }

        let mut api = unsafe {
            Self {
                remote_session_control: load_sym(handle, "remote_session_control")?,
                remote_handle_control: load_sym(handle, "remote_handle_control").ok(),
                remote_handle64_open: load_sym(handle, "remote_handle64_open")?,
                remote_handle64_invoke: load_sym(handle, "remote_handle64_invoke")?,
                remote_handle64_close: load_sym(handle, "remote_handle64_close")?,
                remote_handle64_control: load_sym(handle, "remote_handle64_control").ok(),
                rpcmem_alloc2: load_sym(handle, "rpcmem_alloc2").ok(),
                rpcmem_alloc: load_sym(handle, "rpcmem_alloc")?,
                rpcmem_free: load_sym(handle, "rpcmem_free")?,
                rpcmem_to_fd: load_sym(handle, "rpcmem_to_fd").ok(),
                remote_mem_map: load_sym(handle, "remote_mem_map").ok(),
                remote_mem_unmap: load_sym(handle, "remote_mem_unmap").ok(),
                dsp_arch: None,
                dsp_dir,
            }
        };
        if let Ok(init) = unsafe { load_sym::<FnRpcmemInit>(handle, "rpcmem_init") } {
            unsafe { init() };
        }
        api.dsp_arch = if let Some(raw) = api.query_dsp_arch_ver()? {
            Some(validate_dsp_arch_ver(raw)?)
        } else {
            None
        };
        Ok(api)
    }

    pub fn dsp_arch(&self) -> Option<u32> {
        self.dsp_arch
    }

    pub fn dsp_skel_uri(&self) -> Result<&'static str, String> {
        dsp_skel_uri_for_arch(self.dsp_arch.unwrap_or(0x75))
    }

    pub fn query_dsp_arch_ver(&self) -> Result<Option<u32>, String> {
        let Some(ctrl) = self.remote_handle_control else {
            return Ok(None);
        };
        let mut cap = RemoteDspCapability {
            domain: CDSP_DOMAIN_ID as u32,
            attribute_id: DSP_ATTR_ARCH_VER,
            capability: 0,
        };
        let rc = unsafe {
            ctrl(
                DSPRPC_GET_DSP_INFO,
                (&mut cap as *mut RemoteDspCapability).cast(),
                std::mem::size_of::<RemoteDspCapability>() as u32,
            )
        };
        if rc == 0 {
            Ok(Some(cap.capability))
        } else {
            Err(format!(
                "remote_handle_control(DSPRPC_GET_DSP_INFO, ARCH_VER) failed: 0x{:08x}",
                rc as u32
            ))
        }
    }

    pub fn enable_unsigned_pd(&self) -> Result<(), String> {
        let mut cfg = RemoteRpcControlUnsignedModule {
            domain: CDSP_DOMAIN_ID,
            enable: 1,
        };
        let rc = unsafe {
            (self.remote_session_control)(
                DSPRPC_CONTROL_UNSIGNED_MODULE,
                (&mut cfg as *mut RemoteRpcControlUnsignedModule).cast(),
                std::mem::size_of::<RemoteRpcControlUnsignedModule>() as u32,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("enable_unsigned_pd failed: 0x{:08x}", rc as u32))
        }
    }

    pub fn open(&self, uri: &str) -> Result<u64, String> {
        let guard = DSP_LIBRARY_PATH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ensure_dsp_library_path_locked(self.dsp_dir.as_deref());
        let c_uri = CString::new(uri).unwrap();
        let mut h = 0u64;
        let rc = unsafe { (self.remote_handle64_open)(c_uri.as_ptr(), &mut h) };
        drop(guard);
        self.finish_open(uri, rc, h)
    }

    #[cfg(test)]
    fn open_with_env(
        &self,
        uri: &str,
        ensure_env: impl FnOnce(Option<&str>),
    ) -> Result<u64, String> {
        ensure_env(self.dsp_dir.as_deref());
        let c_uri = CString::new(uri).unwrap();
        let mut h = 0u64;
        let rc = unsafe { (self.remote_handle64_open)(c_uri.as_ptr(), &mut h) };
        self.finish_open(uri, rc, h)
    }

    fn finish_open(&self, uri: &str, rc: c_int, h: u64) -> Result<u64, String> {
        if rc == 0 {
            if let Some(ctrl) = self.remote_handle64_control {
                let set_latency = |enable: u32, latency: u32| {
                    let mut lc = RemoteRpcControlLatency { enable, latency };
                    unsafe {
                        ctrl(
                            h,
                            DSPRPC_CONTROL_LATENCY,
                            (&mut lc as *mut RemoteRpcControlLatency).cast(),
                            std::mem::size_of::<RemoteRpcControlLatency>() as u32,
                        )
                    }
                };
                if self.dsp_arch.is_some_and(|a| a < MIN_POLL_QOS_ARCH_VER)
                    || set_latency(RPC_POLL_QOS, 1000) != 0
                {
                    let _ = set_latency(RPC_PM_QOS, 100);
                }
            }
            Ok(h)
        } else {
            Err(format!("remote_handle64_open({uri}) failed: 0x{:08x}", rc as u32))
        }
    }

    pub(crate) fn invoke_rc(
        &self,
        handle: u64,
        method: u32,
        n_in: u32,
        n_out: u32,
        args: &mut [RemoteArg],
    ) -> Result<c_int, String> {
        let t = aegon_core::moe_prof::start();
        let res = self.invoke_untimed_rc(handle, method, n_in, n_out, args);
        if let Some(t) = t {
            aegon_core::moe_prof::RPC.add(t);
        }
        res
    }

    pub(crate) fn invoke_untimed_rc(
        &self,
        handle: u64,
        method: u32,
        n_in: u32,
        n_out: u32,
        args: &mut [RemoteArg],
    ) -> Result<c_int, String> {
        if method > 0x1f {
            return Err(format!(
                "remote_handle64_invoke: method {method} exceeds 5-bit field width (max 31)"
            ));
        }
        if n_in > 0xff || n_out > 0xff {
            return Err(format!(
                "remote_handle64_invoke: buffer count n_in={n_in}, n_out={n_out} exceeds 8-bit field width (max 255)"
            ));
        }
        let needed = (n_in as usize).saturating_add(n_out as usize);
        if args.len() < needed {
            return Err(format!(
                "remote_handle64_invoke(method={method}): args.len()={} < n_in+n_out={needed}",
                args.len()
            ));
        }
        let sc = remote_scalars_make(method, n_in, n_out);
        Ok(unsafe { (self.remote_handle64_invoke)(handle, sc, args.as_mut_ptr()) })
    }

    pub fn invoke(&self, handle: u64, method: u32, n_in: u32, n_out: u32, args: &mut [RemoteArg]) -> Result<(), String> {
        let rc = self.invoke_rc(handle, method, n_in, n_out, args)?;
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("remote_handle64_invoke(method={method}) failed: 0x{:08x}", rc as u32))
        }
    }

    pub fn invoke_untimed(
        &self,
        handle: u64,
        method: u32,
        n_in: u32,
        n_out: u32,
        args: &mut [RemoteArg],
    ) -> Result<(), String> {
        let rc = self.invoke_untimed_rc(handle, method, n_in, n_out, args)?;
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("remote_handle64_invoke(method={method}) failed: 0x{:08x}", rc as u32))
        }
    }

    pub fn close(&self, handle: u64) {
        unsafe {
            let _ = (self.remote_handle64_close)(handle);
        }
    }

    pub fn alloc_rpcmem(&self, size: usize) -> Result<*mut u8, String> {
        let ptr = if let Some(alloc2) = self.rpcmem_alloc2 {
            RPCMEM_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            unsafe { alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size) }
        } else {
            let size_i32 = c_int::try_from(size)
                .map_err(|_| format!("rpcmem_alloc({size}) exceeds c_int::MAX without rpcmem_alloc2"))?;
            RPCMEM_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            unsafe { (self.rpcmem_alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size_i32) }
        };
        if ptr.is_null() {
            Err(format!("rpcmem_alloc({size}) returned NULL"))
        } else {
            Ok(ptr.cast())
        }
    }

    pub fn free_rpcmem(&self, ptr: *mut u8) {
        if !ptr.is_null() {
            unsafe { (self.rpcmem_free)(ptr.cast()) };
        }
    }

    pub fn to_fd(&self, ptr: *mut u8) -> Result<c_int, String> {
        let f = self.rpcmem_to_fd.ok_or("rpcmem_to_fd missing")?;
        let fd = unsafe { f(ptr.cast()) };
        if fd < 0 {
            Err("rpcmem_to_fd returned negative fd".into())
        } else {
            Ok(fd)
        }
    }

    pub fn map_static(&self, fd: c_int, vaddr: u64, size: usize) -> Result<u64, String> {
        let f = self.remote_mem_map.ok_or("remote_mem_map missing")?;
        let mut rva = 0u64;
        let rc = unsafe { f(CDSP_DOMAIN_ID, fd, 0, vaddr, size, &mut rva) };
        if rc == 0 {
            Ok(rva)
        } else {
            Err(format!("remote_mem_map(size={size}) failed: 0x{:08x}", rc as u32))
        }
    }

    pub fn unmap_static(&self, rva: u64, size: usize) {
        if let Some(f) = self.remote_mem_unmap {
            unsafe {
                let _ = f(CDSP_DOMAIN_ID, rva, size);
            }
        }
    }

    pub fn dsp_init_with_udma(
        &self,
        dsp_handle: u64,
        req_threads: u32,
        req_vtcm: u32,
    ) -> Result<[u64; 6], String> {
        self.dsp_init_with_udma_quiet(dsp_handle, req_threads, req_vtcm, true)
    }

    fn dsp_init_once_with_flags(
        &self,
        dsp_handle: u64,
        req_threads: u32,
        req_vtcm: u32,
        udma_flags: u32,
        hmx_flag: u32,
    ) -> Result<[u64; 6], DspInitError> {
        let init_params = [req_threads, req_vtcm, udma_flags, hmx_flag];
        let mut init_out = [0u64; 6];
        let mut init_args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: init_params.as_ptr() as *mut c_void,
                    n_len: std::mem::size_of_val(&init_params),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: init_out.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&init_out),
                },
            },
        ];
        let rc = self
            .invoke_rc(dsp_handle, 2, 1, 1, &mut init_args)
            .map_err(DspInitError::Fatal)?;
        if rc != 0 {
            let msg = format!("remote_handle64_invoke(method=2) failed: 0x{:08x}", rc as u32);
            return if is_transient_fastrpc_rc(rc) {
                Err(DspInitError::TransientBusy(msg))
            } else {
                Err(DspInitError::Fatal(msg))
            };
        }
        match init_out[0] {
            0 => Ok(init_out),
            1 => Err(DspInitError::TransientBusy(
                "DSP op_init failed with status 1 (VTCM busy)".into(),
            )),
            status => Err(DspInitError::Fatal(format!(
                "DSP op_init failed with status {status}"
            ))),
        }
    }

    pub(crate) fn dsp_init_once(
        &self,
        dsp_handle: u64,
        req_threads: u32,
        req_vtcm: u32,
    ) -> Result<[u64; 6], DspInitError> {
        let (udma_flags, hmx_flag) = read_dsp_init_flags();
        self.dsp_init_once_with_flags(dsp_handle, req_threads, req_vtcm, udma_flags, hmx_flag)
    }

    pub(crate) fn dsp_init_once_watched(
        self: &Arc<Self>,
        dsp_handle: u64,
        req_threads: u32,
        req_vtcm: u32,
        udma_flags: u32,
        hmx_flag: u32,
        hang_timeout: Duration,
    ) -> Result<[u64; 6], DspInitError> {
        let rpc = Arc::clone(self);
        match run_with_watchdog(hang_timeout, move || {
            rpc.dsp_init_once_with_flags(dsp_handle, req_threads, req_vtcm, udma_flags, hmx_flag)
        }) {
            Some(res) => res,
            None => Err(DspInitError::Hung(format!(
                "DSP op_init did not return within {} ms",
                hang_timeout.as_millis()
            ))),
        }
    }

    pub fn dsp_init_with_udma_watched(
        self: &Arc<Self>,
        dsp_handle: u64,
        req_threads: u32,
        req_vtcm: u32,
    ) -> Result<[u64; 6], String> {
        self.dsp_init_with_udma_quiet_watched(dsp_handle, req_threads, req_vtcm, true)
    }

    pub fn dsp_init_with_udma_quiet_watched(
        self: &Arc<Self>,
        dsp_handle: u64,
        req_threads: u32,
        req_vtcm: u32,
        log_status: bool,
    ) -> Result<[u64; 6], String> {
        let (udma_flags, hmx_flag) = read_dsp_init_flags();
        let budget = current_npu_wait_budget();
        let hang_timeout = current_npu_hang_timeout();
        let max_retries = (budget.as_millis() / DEFAULT_DSP_ACQUIRE_RETRY_DELAY.as_millis().max(1))
            .max(1)
            .min(u32::MAX as u128) as u32;
        let t0 = Instant::now();
        let init_out = retry_dsp_init_with(
            max_retries,
            DEFAULT_DSP_ACQUIRE_RETRY_DELAY,
            budget,
            hmx_flag,
            || {
                self.dsp_init_once_watched(
                    dsp_handle,
                    req_threads,
                    req_vtcm,
                    udma_flags,
                    hmx_flag,
                    hang_timeout,
                )
            },
            || self.dsp_shutdown(dsp_handle),
            std::thread::sleep,
            || t0.elapsed(),
        )?;
        if log_status {
            log_dsp_init_status(udma_flags, hmx_flag, &init_out);
        }
        Ok(init_out)
    }

    pub fn dsp_init_with_udma_quiet(
        &self,
        dsp_handle: u64,
        req_threads: u32,
        req_vtcm: u32,
        log_status: bool,
    ) -> Result<[u64; 6], String> {
        let (udma_flags, hmx_flag) = read_dsp_init_flags();
        let budget = current_npu_wait_budget();
        let t0 = Instant::now();
        let init_out = retry_dsp_init_with(
            DEFAULT_DSP_ACQUIRE_RETRIES,
            DEFAULT_DSP_ACQUIRE_RETRY_DELAY,
            budget,
            hmx_flag,
            || {
                self.dsp_init_once_with_flags(
                    dsp_handle,
                    req_threads,
                    req_vtcm,
                    udma_flags,
                    hmx_flag,
                )
            },
            || self.dsp_shutdown(dsp_handle),
            std::thread::sleep,
            || t0.elapsed(),
        )?;
        if log_status {
            log_dsp_init_status(udma_flags, hmx_flag, &init_out);
        }
        Ok(init_out)
    }

    pub fn dsp_shutdown(&self, dsp_handle: u64) {
        let mut dummy = [0u64; 1];
        let mut args = [RemoteArg {
            buf: RemoteBuf {
                pv: dummy.as_mut_ptr().cast(),
                n_len: 8,
            },
        }];
        let _ = self.invoke(dsp_handle, 5, 0, 1, &mut args);
    }
}

pub(crate) fn map_mandatory_rpcmem(
    rpc: &FastRpc,
    dsp_handle: u64,
    ptr: *mut u8,
    size: usize,
    label: &str,
) -> Result<u64, String> {
    let fd = rpc
        .to_fd(ptr)
        .map_err(|e| format!("{label}: CDSP 32-bit VA mapping failed (to_fd): {e}"))?;
    let mut sync_args = [RemoteArg {
        buf: RemoteBuf {
            pv: ptr.cast(),
            n_len: size,
        },
    }];
    rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args)
        .map_err(|e| format!("{label}: CDSP 32-bit VA mapping failed (sync): {e}"))?;
    let rva = rpc
        .map_static(fd, ptr as u64, size)
        .map_err(|e| format!("{label}: CDSP 32-bit VA mapping failed: {e}"))?;
    if rva == 0 || rva.saturating_add(size as u64) > u32::MAX as u64 {
        if rva != 0 {
            rpc.unmap_static(rva, size);
        }
        return Err(format!(
            "{label}: CDSP 32-bit VA mapping failed (rva=0x{rva:x}, size={size} exceeds 32-bit range)"
        ));
    }
    Ok(rva)
}

pub(crate) struct LoadGuard {
    rpc: std::sync::Arc<FastRpc>,
    dsp_handle: u64,
    mapped: Vec<(*mut u8, u64, usize)>,
    active: bool,
}

impl LoadGuard {
    pub(crate) fn new(rpc: std::sync::Arc<FastRpc>, dsp_handle: u64) -> Self {
        Self {
            rpc,
            dsp_handle,
            mapped: Vec::new(),
            active: true,
        }
    }

    pub(crate) fn track(&mut self, ptr: *mut u8, dsp_va: u64, size: usize) -> usize {
        let idx = self.mapped.len();
        self.mapped.push((ptr, dsp_va, size));
        idx
    }

    pub(crate) fn set_va(&mut self, idx: usize, dsp_va: u64) {
        self.mapped[idx].1 = dsp_va;
    }

    pub(crate) fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for LoadGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        for (ptr, dsp_va, size) in self.mapped.drain(..).rev() {
            if dsp_va != 0 {
                self.rpc.unmap_static(dsp_va, size);
            }
            if !ptr.is_null() {
                self.rpc.free_rpcmem(ptr);
            }
        }
        self.rpc.close(self.dsp_handle);
    }
}

pub fn read_hexagon_keep_npu_env() -> bool {
    parse_hexagon_keep_npu_env(std::env::var("AEGON_HEXAGON_KEEP_NPU").ok().as_deref())
}

pub(crate) fn parse_hexagon_keep_npu_env(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim),
        Some("1") | Some("true") | Some("TRUE") | Some("yes") | Some("YES")
    )
}

pub struct DspResourceLease {
    active: AtomicBool,
    dropped: AtomicBool,
    unproven_busy_jobs: AtomicU32,
    lock: Mutex<()>,
    req_threads: u32,
    req_vtcm: u32,
    require_striped_vtcm: bool,
    require_hmx: bool,
    wait_budget: Duration,
    hang_timeout: Duration,
}

impl DspResourceLease {
    pub fn new(
        req_threads: u32,
        req_vtcm: u32,
        require_striped_vtcm: bool,
        require_hmx: bool,
        initially_active: bool,
    ) -> Self {
        Self {
            active: AtomicBool::new(initially_active),
            dropped: AtomicBool::new(false),
            unproven_busy_jobs: AtomicU32::new(0),
            lock: Mutex::new(()),
            req_threads,
            req_vtcm,
            require_striped_vtcm,
            require_hmx,
            wait_budget: current_npu_wait_budget(),
            hang_timeout: current_npu_hang_timeout(),
        }
    }

    pub fn with_timeouts(mut self, wait_budget: Duration, hang_timeout: Duration) -> Self {
        self.wait_budget = wait_budget;
        self.hang_timeout = hang_timeout;
        self
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_dropped(&self) -> bool {
        self.dropped.load(Ordering::Acquire)
    }

    pub fn ensure_active(&self, rpc: &FastRpc, dsp_handle: u64) -> Result<(), String> {
        if self.dropped.load(Ordering::Acquire) {
            return Err("aegon-hexagon: NPU dropped (hardware failed): reload model to retry NPU".into());
        }
        if self.active.load(Ordering::Acquire) {
            return Ok(());
        }
        let budget = self.wait_budget;
        let max_retries = (budget.as_millis() / DEFAULT_DSP_ACQUIRE_RETRY_DELAY.as_millis().max(1))
            .max(1)
            .min(u32::MAX as u128) as u32;
        let t0 = Instant::now();
        self.ensure_active_with(
            max_retries,
            DEFAULT_DSP_ACQUIRE_RETRY_DELAY,
            budget,
            || rpc.dsp_init_once(dsp_handle, self.req_threads, self.req_vtcm),
            || rpc.dsp_shutdown(dsp_handle),
            crate::hvx_stripe_enabled,
            std::thread::sleep,
            || t0.elapsed(),
        )
    }

    pub fn ensure_active_watched(&self, rpc: &Arc<FastRpc>, dsp_handle: u64) -> Result<(), String> {
        if self.dropped.load(Ordering::Acquire) {
            return Err("aegon-hexagon: NPU dropped (hardware failed): reload model to retry NPU".into());
        }
        if self.active.load(Ordering::Acquire) {
            return Ok(());
        }
        let (udma_flags, hmx_flag) = read_dsp_init_flags();
        let budget = self.wait_budget;
        let hang_timeout = self.hang_timeout;
        let max_retries = (budget.as_millis() / DEFAULT_DSP_ACQUIRE_RETRY_DELAY.as_millis().max(1))
            .max(1)
            .min(u32::MAX as u128) as u32;
        let t0 = Instant::now();
        self.ensure_active_with(
            max_retries,
            DEFAULT_DSP_ACQUIRE_RETRY_DELAY,
            budget,
            || {
                rpc.dsp_init_once_watched(
                    dsp_handle,
                    self.req_threads,
                    self.req_vtcm,
                    udma_flags,
                    hmx_flag,
                    hang_timeout,
                )
            },
            || rpc.dsp_shutdown(dsp_handle),
            crate::hvx_stripe_enabled,
            std::thread::sleep,
            || t0.elapsed(),
        )
    }

    pub(crate) fn ensure_active_with<FInit, FShutdown, FStripe, FSleep, FElapsed>(
        &self,
        max_retries: u32,
        retry_delay: Duration,
        max_budget: Duration,
        mut init_once: FInit,
        mut shutdown: FShutdown,
        mut is_striped_vtcm: FStripe,
        mut sleep_fn: FSleep,
        mut elapsed_fn: FElapsed,
    ) -> Result<(), String>
    where
        FInit: FnMut() -> Result<[u64; 6], DspInitError>,
        FShutdown: FnMut(),
        FStripe: FnMut(u64) -> bool,
        FSleep: FnMut(Duration),
        FElapsed: FnMut() -> Duration,
    {
        if self.dropped.load(Ordering::Acquire) {
            return Err("aegon-hexagon: NPU dropped (hardware failed): reload model to retry NPU".into());
        }
        if self.active.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.dropped.load(Ordering::Acquire) {
            return Err("aegon-hexagon: NPU dropped (hardware failed): reload model to retry NPU".into());
        }
        if self.active.load(Ordering::Acquire) {
            return Ok(());
        }
        let t0 = Instant::now();
        let mut emitted_waiting = false;
        let mut saw_proven_contention = false;
        for attempt in 0..=max_retries {
            match init_once() {
                Ok(init_out) => {
                    if self.require_striped_vtcm && !is_striped_vtcm(init_out[1]) {
                        shutdown();
                        saw_proven_contention = true;
                        self.unproven_busy_jobs.store(0, Ordering::Release);
                        let elapsed = elapsed_fn();
                        if attempt < max_retries && elapsed < max_budget {
                            if !emitted_waiting {
                                emitted_waiting = true;
                                emit_lease_notice(NpuLeaseNotice::Waiting);
                            }
                            sleep_fn(retry_delay.min(max_budget.saturating_sub(elapsed)));
                            continue;
                        }
                        if emitted_waiting {
                            emit_lease_notice(NpuLeaseNotice::WaitedMs(elapsed.as_secs_f64() * 1e3));
                        }
                        return Err(format!(
                            "aegon-hexagon: NPU busy (retryable): 8 MB VTCM unavailable on re-acquire after {} ms (got {} bytes; another NPU runtime may be holding VTCM)",
                            elapsed.as_millis(),
                            init_out[1]
                        ));
                    }
                    if self.require_hmx && !hmx_init_ok(init_out[5]) {
                        shutdown();
                        saw_proven_contention = true;
                        self.unproven_busy_jobs.store(0, Ordering::Release);
                        let elapsed = elapsed_fn();
                        if attempt < max_retries && elapsed < max_budget {
                            if !emitted_waiting {
                                emitted_waiting = true;
                                emit_lease_notice(NpuLeaseNotice::Waiting);
                            }
                            sleep_fn(retry_delay.min(max_budget.saturating_sub(elapsed)));
                            continue;
                        }
                        if emitted_waiting {
                            emit_lease_notice(NpuLeaseNotice::WaitedMs(elapsed.as_secs_f64() * 1e3));
                        }
                        return Err(format!(
                            "aegon-hexagon: NPU busy (retryable): HMX unavailable on re-acquire after {} ms ({}; another NPU runtime may be holding HMX)",
                            elapsed.as_millis(),
                            format_hmx_init_status(1, init_out[5])
                        ));
                    }
                    if emitted_waiting {
                        emit_lease_notice(NpuLeaseNotice::WaitedMs(elapsed_fn().as_secs_f64() * 1e3));
                    }
                    if std::env::var("AEGON_PROFILE").is_ok_and(|v| v == "1") {
                        let hmx_on = hmx_init_ok(init_out[5]);
                        eprintln!(
                            "[aegon-hexagon] re-acquired NPU resources in {:.2} ms (vtcm={} KiB, hmx={})",
                            t0.elapsed().as_secs_f64() * 1e3,
                            init_out[1] / 1024,
                            if hmx_on { "on" } else { "off" }
                        );
                    }
                    self.unproven_busy_jobs.store(0, Ordering::Release);
                    self.active.store(true, Ordering::Release);
                    return Ok(());
                }
                Err(DspInitError::TransientBusy(msg)) => {
                    saw_proven_contention = true;
                    self.unproven_busy_jobs.store(0, Ordering::Release);
                    let elapsed = elapsed_fn();
                    if attempt < max_retries && elapsed < max_budget {
                        if !emitted_waiting {
                            emitted_waiting = true;
                            emit_lease_notice(NpuLeaseNotice::Waiting);
                        }
                        sleep_fn(retry_delay.min(max_budget.saturating_sub(elapsed)));
                        continue;
                    }
                    if emitted_waiting {
                        emit_lease_notice(NpuLeaseNotice::WaitedMs(elapsed.as_secs_f64() * 1e3));
                    }
                    return Err(format!(
                        "aegon-hexagon: NPU busy (retryable): DSP init unavailable on re-acquire after {} ms ({msg})",
                        elapsed.as_millis()
                    ));
                }
                Err(DspInitError::UnprovenBusy(msg)) => {
                    let elapsed = elapsed_fn();
                    if attempt < max_retries && elapsed < max_budget {
                        if !emitted_waiting {
                            emitted_waiting = true;
                            emit_lease_notice(NpuLeaseNotice::Waiting);
                        }
                        sleep_fn(retry_delay.min(max_budget.saturating_sub(elapsed)));
                        continue;
                    }
                    if emitted_waiting {
                        emit_lease_notice(NpuLeaseNotice::WaitedMs(elapsed.as_secs_f64() * 1e3));
                    }
                    if !saw_proven_contention {
                        let jobs = self.unproven_busy_jobs.fetch_add(1, Ordering::AcqRel) + 1;
                        if jobs >= RULE8_PHANTOM_BUSY_JOBS {
                            self.dropped.store(true, Ordering::Release);
                            emit_lease_notice(NpuLeaseNotice::DroppedBroken);
                            return Err(format!(
                                "aegon-hexagon: NPU broken (hardware failed): unproven busy across {jobs} jobs ({msg})"
                            ));
                        }
                    }
                    return Err(format!(
                        "aegon-hexagon: NPU busy (retryable): DSP init unavailable on re-acquire after {} ms ({msg})",
                        elapsed.as_millis()
                    ));
                }
                Err(DspInitError::Hung(msg)) => {
                    self.dropped.store(true, Ordering::Release);
                    emit_lease_notice(NpuLeaseNotice::DroppedHang);
                    return Err(format!("aegon-hexagon: NPU hung (timeout): {msg}"));
                }
                Err(DspInitError::NotSupported(msg)) => {
                    return Err(format!("aegon-hexagon: NPU not supported: {msg}"));
                }
                Err(DspInitError::Fatal(msg)) => {
                    self.dropped.store(true, Ordering::Release);
                    emit_lease_notice(NpuLeaseNotice::DroppedBroken);
                    return Err(msg);
                }
            }
        }
        unreachable!()
    }

    pub fn yield_resources(&self, rpc: &FastRpc, dsp_handle: u64) {
        if read_hexagon_keep_npu_env() || !self.active.load(Ordering::Acquire) {
            return;
        }
        self.force_yield_resources(rpc, dsp_handle);
    }

    pub fn force_yield_resources(&self, rpc: &FastRpc, dsp_handle: u64) {
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        let t0 = Instant::now();
        rpc.dsp_shutdown(dsp_handle);
        self.active.store(false, Ordering::Release);
        if std::env::var("AEGON_PROFILE").is_ok_and(|v| v == "1") {
            eprintln!(
                "[aegon-hexagon] yielded NPU resources in {:.2} ms",
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
    }
}

pub fn read_hvx_udma_env() -> u32 {
    parse_hvx_udma_env(std::env::var("AEGON_HVX_UDMA").ok().as_deref())
}

pub(crate) fn parse_hvx_udma_env(val: Option<&str>) -> u32 {
    match val {
        Some("0") => 0,
        Some("2") => 2,
        _ => 1,
    }
}

pub fn read_hexagon_hmx_env() -> u32 {
    parse_hexagon_hmx_env(std::env::var("AEGON_HEXAGON_HMX").ok().as_deref())
}

pub(crate) fn parse_hexagon_hmx_env(val: Option<&str>) -> u32 {
    match val {
        Some("0") => 0,
        _ => 1,
    }
}

pub fn read_hexagon_hmx_attn_env() -> u32 {
    parse_hexagon_hmx_attn_env(std::env::var("AEGON_HEXAGON_HMX_ATTN").ok().as_deref())
}

pub(crate) fn parse_hexagon_hmx_attn_env(val: Option<&str>) -> u32 {
    match val {
        Some("0") => 0,
        _ => 1,
    }
}

pub fn format_hmx_init_status(requested: u32, out5: u64) -> String {
    let rc = (out5 & 0xFFFF_FFFF) as u32;
    let step = hmx_init_step(out5);
    let ok = hmx_init_ok(out5);
    if ok {
        if (requested & 2) != 0 {
            return format!("HMX on (ctx=0x{rc:08x}, attn=off)");
        }
        return format!("HMX on (ctx=0x{rc:08x})");
    }
    if (requested & 1) == 0 && step == 1 {
        return "HMX off: disabled by AEGON_HEXAGON_HMX=0".to_string();
    }
    let reason = match step {
        0 => "uninitialized",
        1 => "disabled",
        2 => "not compiled",
        3 => "vtcm too small",
        4 => "compute_resource symbols missing",
        5 => "power_up (type 13) failed",
        6 => "compute_resource_attr_init failed",
        7 => "compute_resource_attr_set_hmx_param failed",
        8 => "compute_resource_acquire failed",
        9 => "disabled at runtime",
        _ => "unknown error",
    };
    format!("HMX off: {reason} (rc=0x{rc:08x})")
}

#[cfg(test)]
pub(crate) mod test_va_rpc {
    use super::*;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

    const PROT_READ_WRITE: c_int = 3;
    const MAP_PRIVATE_ANON: c_int = 0x22;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: isize,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }

    struct State {
        va_limit: usize,
        mapped_bytes: usize,
        next_rva: u64,
        allocs: HashMap<usize, usize>,
        mappings: HashMap<u64, usize>,
    }

    impl State {
        fn new() -> Self {
            Self {
                va_limit: usize::MAX,
                mapped_bytes: 0,
                next_rva: 0x0100_0000,
                allocs: HashMap::new(),
                mappings: HashMap::new(),
            }
        }
    }

    fn test_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    fn state() -> &'static Mutex<State> {
        static STATE: OnceLock<Mutex<State>> = OnceLock::new();
        STATE.get_or_init(|| Mutex::new(State::new()))
    }

    unsafe extern "C" fn mock_session_control(_: u32, _: *mut c_void, _: u32) -> c_int {
        0
    }
    unsafe extern "C" fn mock_open(_: *const c_char, h: *mut u64) -> c_int {
        unsafe { *h = 1 };
        0
    }
    unsafe extern "C" fn mock_invoke(_: u64, _: u32, _: *mut RemoteArg) -> c_int {
        0
    }
    unsafe extern "C" fn mock_close(_: u64) -> c_int {
        0
    }
    unsafe extern "C" fn mock_alloc2(_: c_int, _: u32, size: usize) -> *mut c_void {
        let sz = size.max(4096).next_multiple_of(4096);
        let p = unsafe { mmap(std::ptr::null_mut(), sz, PROT_READ_WRITE, MAP_PRIVATE_ANON, -1, 0) };
        if p as usize == usize::MAX {
            return std::ptr::null_mut();
        }
        state().lock().unwrap().allocs.insert(p as usize, sz);
        p
    }
    unsafe extern "C" fn mock_alloc(h: c_int, f: u32, size: c_int) -> *mut c_void {
        if size < 0 {
            return std::ptr::null_mut();
        }
        unsafe { mock_alloc2(h, f, size as usize) }
    }
    unsafe extern "C" fn mock_free(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        if let Some(sz) = state().lock().unwrap().allocs.remove(&(ptr as usize)) {
            unsafe {
                munmap(ptr, sz);
            }
        }
    }
    unsafe extern "C" fn mock_to_fd(_: *mut c_void) -> c_int {
        1
    }
    unsafe extern "C" fn mock_map(
        _: c_int,
        _: c_int,
        _: c_int,
        _: u64,
        size: usize,
        out_rva: *mut u64,
    ) -> c_int {
        let mut st = state().lock().unwrap();
        let aligned = size.max(4096).next_multiple_of(4096);
        if st.mapped_bytes.saturating_add(aligned) > st.va_limit {
            return -12;
        }
        let rva = st.next_rva;
        let next = rva.saturating_add(aligned as u64);
        if next > u32::MAX as u64 {
            st.next_rva = 0x0100_0000;
        }
        let rva = st.next_rva;
        st.next_rva = rva.saturating_add(aligned as u64);
        st.mapped_bytes = st.mapped_bytes.saturating_add(aligned);
        st.mappings.insert(rva, aligned);
        unsafe { *out_rva = rva };
        0
    }
    unsafe extern "C" fn mock_unmap(_: c_int, rva: u64, size: usize) -> c_int {
        let mut st = state().lock().unwrap();
        let aligned = st
            .mappings
            .remove(&rva)
            .unwrap_or_else(|| size.max(4096).next_multiple_of(4096));
        st.mapped_bytes = st.mapped_bytes.saturating_sub(aligned);
        0
    }

    pub(crate) struct TestVaGuard {
        _guard: MutexGuard<'static, ()>,
        pub rpc: Arc<FastRpc>,
    }

    impl TestVaGuard {
        pub(crate) fn new(va_limit_bytes: usize) -> Self {
            let guard = test_lock().lock().unwrap_or_else(|e| e.into_inner());
            {
                let mut st = state().lock().unwrap();
                st.va_limit = va_limit_bytes;
                st.mapped_bytes = 0;
                st.next_rva = 0x0100_0000;
                st.mappings.clear();
            }
            let rpc = Arc::new(FastRpc {
                remote_session_control: mock_session_control,
                remote_handle_control: None,
                remote_handle64_open: mock_open,
                remote_handle64_invoke: mock_invoke,
                remote_handle64_close: mock_close,
                remote_handle64_control: None,
                rpcmem_alloc2: Some(mock_alloc2),
                rpcmem_alloc: mock_alloc,
                rpcmem_free: mock_free,
                rpcmem_to_fd: Some(mock_to_fd),
                remote_mem_map: Some(mock_map),
                remote_mem_unmap: Some(mock_unmap),
                dsp_arch: None,
                dsp_dir: None,
            });
            Self { _guard: guard, rpc }
        }

        pub(crate) fn mapped_bytes(&self) -> usize {
            state().lock().unwrap().mapped_bytes
        }

        pub(crate) fn va_limit(&self) -> usize {
            state().lock().unwrap().va_limit
        }

        pub(crate) fn reserve_static_mapped(&self, bytes: usize) {
            let mut st = state().lock().unwrap();
            let aligned = bytes.next_multiple_of(4096);
            assert!(
                st.mapped_bytes + aligned <= st.va_limit,
                "static reservation exceeds test VA limit"
            );
            st.mapped_bytes += aligned;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn test_parse_hvx_udma_env_defaults_on() {
        assert_eq!(parse_hvx_udma_env(None), 1);
        assert_eq!(parse_hvx_udma_env(Some("")), 1);
        assert_eq!(parse_hvx_udma_env(Some("1")), 1);
        assert_eq!(parse_hvx_udma_env(Some("0")), 0);
        assert_eq!(parse_hvx_udma_env(Some("2")), 2);
    }

    #[test]
    fn invoke_validates_arg_slice_len_and_field_widths() {
        static INVOKE_CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn counting_invoke(_: u64, _: u32, _: *mut RemoteArg) -> c_int {
            INVOKE_CALLS.fetch_add(1, Ordering::SeqCst);
            0
        }
        unsafe extern "C" fn dummy_sc(_: u32, _: *mut c_void, _: u32) -> c_int { 0 }
        unsafe extern "C" fn dummy_open(_: *const c_char, _: *mut u64) -> c_int { 0 }
        unsafe extern "C" fn dummy_close(_: u64) -> c_int { 0 }
        unsafe extern "C" fn dummy_alloc(_: c_int, _: u32, _: c_int) -> *mut c_void {
            std::ptr::null_mut()
        }
        unsafe extern "C" fn dummy_free(_: *mut c_void) {}

        let rpc = FastRpc {
            remote_session_control: dummy_sc,
            remote_handle_control: None,
            remote_handle64_open: dummy_open,
            remote_handle64_invoke: counting_invoke,
            remote_handle64_close: dummy_close,
            remote_handle64_control: None,
            rpcmem_alloc2: None,
            rpcmem_alloc: dummy_alloc,
            rpcmem_free: dummy_free,
            rpcmem_to_fd: None,
            remote_mem_map: None,
            remote_mem_unmap: None,
            dsp_arch: None,
            dsp_dir: None,
        };

        let before = INVOKE_CALLS.load(Ordering::SeqCst);
        let mut args = [RemoteArg { h: 0 }; 2];
        assert!(rpc.invoke_untimed(1, 2, 2, 1, &mut args).is_err());
        assert!(rpc.invoke(1, 2, 1, 2, &mut args).is_err());
        assert!(rpc.invoke_untimed(1, 32, 0, 0, &mut args).is_err());
        assert!(rpc.invoke_untimed(1, 2, 256, 0, &mut args).is_err());
        assert!(rpc.invoke_untimed(1, 2, 0, 256, &mut args).is_err());
        assert_eq!(INVOKE_CALLS.load(Ordering::SeqCst), before);

        rpc.invoke_untimed(1, 2, 1, 1, &mut args).unwrap();
        assert_eq!(INVOKE_CALLS.load(Ordering::SeqCst), before + 1);
    }

    #[test]
    fn alloc_rpcmem_fallback_rejects_size_over_c_int_max() {
        static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn dummy_sc(_: u32, _: *mut c_void, _: u32) -> c_int { 0 }
        unsafe extern "C" fn dummy_open(_: *const c_char, _: *mut u64) -> c_int { 0 }
        unsafe extern "C" fn dummy_invoke(_: u64, _: u32, _: *mut RemoteArg) -> c_int { 0 }
        unsafe extern "C" fn dummy_close(_: u64) -> c_int { 0 }
        unsafe extern "C" fn counting_alloc(_: c_int, _: u32, _: c_int) -> *mut c_void {
            ALLOC_CALLS.fetch_add(1, Ordering::SeqCst);
            std::ptr::null_mut()
        }
        unsafe extern "C" fn dummy_free(_: *mut c_void) {}

        let rpc = FastRpc {
            remote_session_control: dummy_sc,
            remote_handle_control: None,
            remote_handle64_open: dummy_open,
            remote_handle64_invoke: dummy_invoke,
            remote_handle64_close: dummy_close,
            remote_handle64_control: None,
            rpcmem_alloc2: None,
            rpcmem_alloc: counting_alloc,
            rpcmem_free: dummy_free,
            rpcmem_to_fd: None,
            remote_mem_map: None,
            remote_mem_unmap: None,
            dsp_arch: None,
            dsp_dir: None,
        };

        let calls_before = ALLOC_CALLS.load(Ordering::SeqCst);
        let err = rpc.alloc_rpcmem((c_int::MAX as usize) + 1).unwrap_err();
        assert!(err.contains("c_int::MAX"), "unexpected err: {err}");
        assert_eq!(ALLOC_CALLS.load(Ordering::SeqCst), calls_before);
    }

    #[test]
    fn merge_dsp_library_path_preserves_existing_and_normalizes_segments() {
        assert_eq!(
            merge_dsp_library_path(None, "/app/files/dsp"),
            "/app/files/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            merge_dsp_library_path(Some("/roar/dsp;/siren/dsp"), "/app/files/dsp"),
            "/app/files/dsp;/roar/dsp;/siren/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            merge_dsp_library_path(
                Some("/roar/dsp;/app/files/dsp/;/vendor/dsp/cdsp/;/siren/dsp;/system/lib/rfsa/adsp/"),
                "/app/files/dsp"
            ),
            "/roar/dsp;/app/files/dsp;/vendor/dsp/cdsp;/siren/dsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            merge_dsp_library_path(
                Some(";;/app/dsp/;;/vendor/dsp/cdsp/;/app/dsp;;"),
                "/app/dsp/"
            ),
            "/app/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            merge_dsp_library_path(Some("///;/app/dsp/"), "/app/dsp"),
            "/;/app/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            merge_dsp_library_path(Some("/roar/dsp"), "///"),
            "/;/roar/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            merge_dsp_library_path(None, "/vendor/dsp/cdsp"),
            "/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            merge_dsp_library_path(Some("/roar/dsp"), ""),
            "/roar/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            merge_dsp_library_path(Some("/roar/dsp;/aegon/b"), "/aegon/a/;/aegon/b/;/aegon/a"),
            "/aegon/a;/roar/dsp;/aegon/b;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
    }

    #[test]
    fn ensure_dsp_library_path_is_idempotent_noop_when_empty_and_recovers_from_clobber() {
        let env: std::cell::RefCell<HashMap<String, String>> =
            std::cell::RefCell::new(HashMap::new());
        let apply = |dsp_dir: Option<&str>| {
            let mut writes: Vec<(String, String)> = Vec::new();
            ensure_dsp_library_path_with(
                dsp_dir,
                |k| env.borrow().get(k).cloned(),
                |k, v| {
                    writes.push((k.to_owned(), v.to_owned()));
                    env.borrow_mut().insert(k.to_owned(), v.to_owned());
                },
            );
            writes
        };

        assert!(apply(None).is_empty());
        assert!(apply(Some("")).is_empty());
        assert!(apply(Some(";;;")).is_empty());
        assert!(env.borrow().is_empty());

        let expected = "/app/files/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
        let writes = apply(Some("/app/files/dsp/"));
        assert_eq!(
            env.borrow().get("ADSP_LIBRARY_PATH").map(String::as_str),
            Some(expected)
        );
        assert_eq!(
            env.borrow().get("DSP_LIBRARY_PATH").map(String::as_str),
            Some(expected)
        );
        assert_eq!(writes.len(), 2);

        let writes = apply(Some("/app/files/dsp"));
        assert!(writes.is_empty());

        env.borrow_mut().insert(
            "ADSP_LIBRARY_PATH".to_owned(),
            "/siren/dsp".to_owned(),
        );
        env.borrow_mut().insert(
            "DSP_LIBRARY_PATH".to_owned(),
            "/roar/dsp".to_owned(),
        );
        let union_expected = "/app/files/dsp;/siren/dsp;/roar/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
        let writes = apply(Some("/app/files/dsp"));
        assert_eq!(
            env.borrow().get("ADSP_LIBRARY_PATH").map(String::as_str),
            Some(union_expected)
        );
        assert_eq!(
            env.borrow().get("DSP_LIBRARY_PATH").map(String::as_str),
            Some(union_expected)
        );
        assert_eq!(writes.len(), 2);
        assert!(apply(Some("/app/files/dsp")).is_empty());

        env.borrow_mut().clear();
        let multi_expected = "/aegon/a;/aegon/b;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
        let writes = apply(Some("/aegon/a/;/aegon/b"));
        assert_eq!(
            env.borrow().get("ADSP_LIBRARY_PATH").map(String::as_str),
            Some(multi_expected)
        );
        assert_eq!(
            env.borrow().get("DSP_LIBRARY_PATH").map(String::as_str),
            Some(multi_expected)
        );
        assert_eq!(writes.len(), 2);
        assert!(apply(Some("/aegon/a/;/aegon/b")).is_empty());
    }

    #[test]
    fn fast_rpc_load_rejects_interior_nul_in_dsp_dir() {
        let err = FastRpc::load(Some("/bad\0dir")).err().expect("must reject NUL");
        assert!(err.contains("NUL"), "unexpected err: {err}");
    }

    #[test]
    fn open_re_ensures_dsp_library_path_before_remote_handle64_open() {
        static EVENTS: OnceLock<Mutex<Vec<&'static str>>> = OnceLock::new();
        static SEEN_ADSP: OnceLock<Mutex<Option<String>>> = OnceLock::new();

        unsafe extern "C" fn dummy_sc(_: u32, _: *mut c_void, _: u32) -> c_int { 0 }
        unsafe extern "C" fn recording_open(_: *const c_char, h: *mut u64) -> c_int {
            EVENTS.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap().push("open");
            unsafe { *h = 9 };
            0
        }
        unsafe extern "C" fn dummy_invoke(_: u64, _: u32, _: *mut RemoteArg) -> c_int { 0 }
        unsafe extern "C" fn dummy_close(_: u64) -> c_int { 0 }
        unsafe extern "C" fn dummy_alloc(_: c_int, _: u32, _: c_int) -> *mut c_void {
            std::ptr::null_mut()
        }
        unsafe extern "C" fn dummy_free(_: *mut c_void) {}

        let rpc = FastRpc {
            remote_session_control: dummy_sc,
            remote_handle_control: None,
            remote_handle64_open: recording_open,
            remote_handle64_invoke: dummy_invoke,
            remote_handle64_close: dummy_close,
            remote_handle64_control: None,
            rpcmem_alloc2: None,
            rpcmem_alloc: dummy_alloc,
            rpcmem_free: dummy_free,
            rpcmem_to_fd: None,
            remote_mem_map: None,
            remote_mem_unmap: None,
            dsp_arch: Some(0x75),
            dsp_dir: Some("/app/files/dsp".to_owned()),
        };

        let events = EVENTS.get_or_init(|| Mutex::new(Vec::new()));
        let seen_adsp = SEEN_ADSP.get_or_init(|| Mutex::new(None));
        let env: std::cell::RefCell<HashMap<String, String>> =
            std::cell::RefCell::new(HashMap::new());
        env.borrow_mut().insert(
            "ADSP_LIBRARY_PATH".to_owned(),
            "/siren/dsp;/vendor/dsp/cdsp".to_owned(),
        );
        env.borrow_mut().insert(
            "DSP_LIBRARY_PATH".to_owned(),
            "/roar/dsp;/vendor/dsp/cdsp".to_owned(),
        );

        events.lock().unwrap().clear();
        let h1 = rpc
            .open_with_env(DSP_SKEL_URI_V75, |dir| {
                events.lock().unwrap().push("ensure_env");
                assert_eq!(dir, Some("/app/files/dsp"));
                ensure_dsp_library_path_with(
                    dir,
                    |k| env.borrow().get(k).cloned(),
                    |k, v| {
                        env.borrow_mut().insert(k.to_owned(), v.to_owned());
                    },
                );
                *seen_adsp.lock().unwrap() = env.borrow().get("ADSP_LIBRARY_PATH").cloned();
            })
            .unwrap();
        assert_eq!(h1, 9);
        assert_eq!(*events.lock().unwrap(), vec!["ensure_env", "open"]);
        assert_eq!(
            seen_adsp.lock().unwrap().as_deref(),
            Some("/app/files/dsp;/siren/dsp;/vendor/dsp/cdsp;/roar/dsp;/system/lib/rfsa/adsp")
        );
        assert_eq!(
            env.borrow().get("DSP_LIBRARY_PATH").map(String::as_str),
            Some("/app/files/dsp;/siren/dsp;/vendor/dsp/cdsp;/roar/dsp;/system/lib/rfsa/adsp")
        );

        env.borrow_mut().insert(
            "ADSP_LIBRARY_PATH".to_owned(),
            "/siren/dsp;/vendor/dsp/cdsp".to_owned(),
        );
        events.lock().unwrap().clear();
        let h2 = rpc
            .open_with_env(DSP_SKEL_URI_V75, |dir| {
                events.lock().unwrap().push("ensure_env");
                ensure_dsp_library_path_with(
                    dir,
                    |k| env.borrow().get(k).cloned(),
                    |k, v| {
                        env.borrow_mut().insert(k.to_owned(), v.to_owned());
                    },
                );
                *seen_adsp.lock().unwrap() = env.borrow().get("ADSP_LIBRARY_PATH").cloned();
            })
            .unwrap();
        assert_eq!(h2, 9);
        assert_eq!(*events.lock().unwrap(), vec!["ensure_env", "open"]);
        assert_eq!(
            seen_adsp.lock().unwrap().as_deref(),
            Some("/siren/dsp;/vendor/dsp/cdsp;/app/files/dsp;/roar/dsp;/system/lib/rfsa/adsp")
        );
    }

    #[test]
    fn hexagon_hmx_env_and_status_formatting() {
        assert_eq!(parse_hexagon_hmx_env(None), 1);
        assert_eq!(parse_hexagon_hmx_env(Some("1")), 1);
        assert_eq!(parse_hexagon_hmx_env(Some("0")), 0);
        assert_eq!(parse_hexagon_hmx_attn_env(None), 1);
        assert_eq!(parse_hexagon_hmx_attn_env(Some("1")), 1);
        assert_eq!(parse_hexagon_hmx_attn_env(Some("0")), 0);
        let on = format_hmx_init_status(1, ((1u64 << 8) << 32) | 0x7405_2930);
        assert!(on.starts_with("HMX on"), "got {on}");
        let on_no_attn = format_hmx_init_status(1 | 2, ((1u64 << 8) << 32) | 0x7405_2930);
        assert!(on_no_attn.contains("attn=off"), "got {on_no_attn}");
        let off_env = format_hmx_init_status(0, 1u64 << 32);
        assert!(off_env.contains("HMX off:"), "got {off_env}");
        let off_pwr = format_hmx_init_status(1, (5u64 << 32) | 0xFFFF_FFFD);
        assert!(off_pwr.contains("power_up"), "got {off_pwr}");
    }

    #[test]
    fn dsp_resource_lease_yields_reacquires_and_retries_busy_vtcm() {
        assert!(!parse_hexagon_keep_npu_env(None));
        assert!(!parse_hexagon_keep_npu_env(Some("0")));
        assert!(parse_hexagon_keep_npu_env(Some("1")));
        assert!(parse_hexagon_keep_npu_env(Some("true")));

        static INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
        static SHUTDOWN_CALLS: AtomicUsize = AtomicUsize::new(0);
        static BUSY_LEFT: AtomicUsize = AtomicUsize::new(2);

        unsafe extern "C" fn dummy_sc(_: u32, _: *mut c_void, _: u32) -> c_int { 0 }
        unsafe extern "C" fn dummy_open(_: *const c_char, _: *mut u64) -> c_int { 0 }
        unsafe extern "C" fn mock_invoke(_: u64, sc: u32, pra: *mut RemoteArg) -> c_int {
            let method = sc >> 24;
            match method {
                2 => {
                    INIT_CALLS.fetch_add(1, Ordering::SeqCst);
                    let out = unsafe { std::slice::from_raw_parts_mut((*pra.add(1)).buf.pv as *mut u64, 6) };
                    let rem = BUSY_LEFT.load(Ordering::SeqCst);
                    if rem > 0 && BUSY_LEFT.compare_exchange(rem, rem - 1, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
                        out[0] = 1;
                    } else {
                        out[0] = 0;
                        out[1] = 8 * 1024 * 1024;
                        out[2] = 4;
                        out[5] = (1u64 << 40) | 0x1234;
                    }
                    0
                }
                5 => {
                    SHUTDOWN_CALLS.fetch_add(1, Ordering::SeqCst);
                    0
                }
                _ => -1,
            }
        }
        unsafe extern "C" fn dummy_close(_: u64) -> c_int { 0 }
        unsafe extern "C" fn dummy_alloc(_: c_int, _: u32, _: c_int) -> *mut c_void { std::ptr::null_mut() }
        unsafe extern "C" fn dummy_free(_: *mut c_void) {}

        let rpc = FastRpc {
            remote_session_control: dummy_sc,
            remote_handle_control: None,
            remote_handle64_open: dummy_open,
            remote_handle64_invoke: mock_invoke,
            remote_handle64_close: dummy_close,
            remote_handle64_control: None,
            rpcmem_alloc2: None,
            rpcmem_alloc: dummy_alloc,
            rpcmem_free: dummy_free,
            rpcmem_to_fd: None,
            remote_mem_map: None,
            remote_mem_unmap: None,
            dsp_arch: None,
            dsp_dir: None,
        };

        INIT_CALLS.store(0, Ordering::SeqCst);
        SHUTDOWN_CALLS.store(0, Ordering::SeqCst);
        BUSY_LEFT.store(2, Ordering::SeqCst);

        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, true, false);
        assert!(!lease.is_active());
        lease.ensure_active(&rpc, 1).unwrap();
        assert!(lease.is_active());
        assert_eq!(INIT_CALLS.load(Ordering::SeqCst), 3);

        lease.ensure_active(&rpc, 1).unwrap();
        assert_eq!(INIT_CALLS.load(Ordering::SeqCst), 3);

        lease.yield_resources(&rpc, 1);
        assert!(!lease.is_active());
        assert_eq!(SHUTDOWN_CALLS.load(Ordering::SeqCst), 1);
        lease.yield_resources(&rpc, 1);
        assert_eq!(SHUTDOWN_CALLS.load(Ordering::SeqCst), 1);

        lease.ensure_active(&rpc, 1).unwrap();
        assert!(lease.is_active());
        assert_eq!(INIT_CALLS.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn remote_scalars_make_matches_dsp_bit_layout() {
        for &(method, n_in, n_out) in &[
            (0u32, 0u32, 0u32),
            (2, 1, 1),
            (6, 1, 0),
            (6, 0, 1),
            (16, 13, 3),
            (27, 1, 1),
            (31, 5, 2),
            (31, 255, 255),
        ] {
            let sc = remote_scalars_make(method, n_in, n_out);
            assert_eq!((sc >> 24) & 0x1f, method, "method bits mismatch for {method}");
            assert_eq!((sc >> 16) & 0xff, n_in, "inbufs bits mismatch for {n_in}");
            assert_eq!((sc >> 8) & 0xff, n_out, "outbufs bits mismatch for {n_out}");
            assert_eq!(sc & 0xff, 0, "handle bits must be zero");
        }
    }

    #[test]
    fn validate_dsp_arch_ver_enforces_hexagon_v68_minimum() {
        let zero_err = validate_dsp_arch_ver(0x0000).unwrap_err();
        assert!(zero_err.contains("v0"), "unexpected err: {zero_err}");
        assert!(zero_err.contains("v68"), "unexpected err: {zero_err}");

        let v66_err = validate_dsp_arch_ver(0x0066).unwrap_err();
        assert!(v66_err.contains("v66"), "unexpected err: {v66_err}");
        assert!(v66_err.contains("v68"), "unexpected err: {v66_err}");

        let v67_err = validate_dsp_arch_ver(0x0067).unwrap_err();
        assert!(v67_err.contains("v67"), "unexpected err: {v67_err}");
        assert!(v67_err.contains("v68"), "unexpected err: {v67_err}");

        let masked_v66_err = validate_dsp_arch_ver(0x8d66).unwrap_err();
        assert!(masked_v66_err.contains("v66"), "unexpected err: {masked_v66_err}");
        assert!(masked_v66_err.contains("v68"), "unexpected err: {masked_v66_err}");
        assert!(masked_v66_err.contains("0x8d66"), "unexpected err: {masked_v66_err}");

        assert_eq!(validate_dsp_arch_ver(0x0068), Ok(0x68));
        assert_eq!(validate_dsp_arch_ver(0x8d68), Ok(0x68));
        assert_eq!(validate_dsp_arch_ver(0x0069), Ok(0x69));
        assert_eq!(validate_dsp_arch_ver(0x1008c69), Ok(0x69));
        assert_eq!(validate_dsp_arch_ver(0x0073), Ok(0x73));
        assert_eq!(validate_dsp_arch_ver(0x0074), Ok(0x74));
        assert_eq!(validate_dsp_arch_ver(0x0075), Ok(0x75));
        assert_eq!(validate_dsp_arch_ver(0x8d75), Ok(0x75));
        assert_eq!(validate_dsp_arch_ver(0x0079), Ok(0x79));
        assert_eq!(validate_dsp_arch_ver(0x0081), Ok(0x81));
    }

    #[test]
    fn dsp_skel_uri_for_arch_routes_v68_and_v75_skeletons() {
        for raw in [0x66u32, 0x67, 0x8d66] {
            let err = dsp_skel_uri_for_arch(raw).unwrap_err();
            assert!(err.contains("v68"), "unexpected err for 0x{raw:x}: {err}");
        }
        for raw in [0x68u32, 0x8d68, 0x69, 0x1008c69, 0x73, 0x74] {
            assert_eq!(
                dsp_skel_uri_for_arch(raw),
                Ok(DSP_SKEL_URI_V68),
                "expected v68 URI for 0x{raw:x}"
            );
        }
        for raw in [0x75u32, 0x8d75, 0x79] {
            assert_eq!(
                dsp_skel_uri_for_arch(raw),
                Ok(DSP_SKEL_URI_V75),
                "expected v75 URI for 0x{raw:x}"
            );
        }
    }

    #[test]
    fn open_latency_qos_skips_poll_on_v68_and_falls_back_on_error() {
        static CALLS: OnceLock<Mutex<Vec<(u32, u32)>>> = OnceLock::new();
        static FAIL_POLL: AtomicBool = AtomicBool::new(false);

        unsafe extern "C" fn dummy_sc(_: u32, _: *mut c_void, _: u32) -> c_int { 0 }
        unsafe extern "C" fn dummy_open(_: *const c_char, h: *mut u64) -> c_int {
            unsafe { *h = 7 };
            0
        }
        unsafe extern "C" fn dummy_invoke(_: u64, _: u32, _: *mut RemoteArg) -> c_int { 0 }
        unsafe extern "C" fn dummy_close(_: u64) -> c_int { 0 }
        unsafe extern "C" fn dummy_alloc(_: c_int, _: u32, _: c_int) -> *mut c_void {
            std::ptr::null_mut()
        }
        unsafe extern "C" fn dummy_free(_: *mut c_void) {}
        unsafe extern "C" fn record_ctrl(
            handle: u64,
            req: u32,
            data: *mut c_void,
            len: u32,
        ) -> c_int {
            assert_eq!(handle, 7);
            assert_eq!(req, DSPRPC_CONTROL_LATENCY);
            assert_eq!(len, 8);
            let lc = unsafe { &*(data.cast::<RemoteRpcControlLatency>()) };
            CALLS
                .get_or_init(|| Mutex::new(Vec::new()))
                .lock()
                .unwrap()
                .push((lc.enable, lc.latency));
            if lc.enable == RPC_POLL_QOS && FAIL_POLL.load(Ordering::SeqCst) {
                0xe
            } else {
                0
            }
        }

        let make_rpc = |dsp_arch| FastRpc {
            remote_session_control: dummy_sc,
            remote_handle_control: None,
            remote_handle64_open: dummy_open,
            remote_handle64_invoke: dummy_invoke,
            remote_handle64_close: dummy_close,
            remote_handle64_control: Some(record_ctrl),
            rpcmem_alloc2: None,
            rpcmem_alloc: dummy_alloc,
            rpcmem_free: dummy_free,
            rpcmem_to_fd: None,
            remote_mem_map: None,
            remote_mem_unmap: None,
            dsp_arch,
            dsp_dir: None,
        };

        let calls = CALLS.get_or_init(|| Mutex::new(Vec::new()));

        calls.lock().unwrap().clear();
        FAIL_POLL.store(false, Ordering::SeqCst);
        let v68 = make_rpc(Some(0x68));
        assert_eq!(v68.dsp_arch(), Some(0x68));
        assert_eq!(v68.dsp_skel_uri(), Ok(DSP_SKEL_URI_V68));
        assert_eq!(v68.open(DSP_SKEL_URI_V68), Ok(7));
        assert_eq!(*calls.lock().unwrap(), vec![(RPC_PM_QOS, 100)]);

        calls.lock().unwrap().clear();
        let v69 = make_rpc(Some(0x69));
        assert_eq!(v69.dsp_arch(), Some(0x69));
        assert_eq!(v69.dsp_skel_uri(), Ok(DSP_SKEL_URI_V68));
        assert_eq!(v69.open(DSP_SKEL_URI_V68), Ok(7));
        assert_eq!(*calls.lock().unwrap(), vec![(RPC_POLL_QOS, 1000)]);

        calls.lock().unwrap().clear();
        FAIL_POLL.store(true, Ordering::SeqCst);
        let unknown = make_rpc(None);
        assert_eq!(unknown.dsp_arch(), None);
        assert_eq!(unknown.dsp_skel_uri(), Ok(DSP_SKEL_URI_V75));
        assert_eq!(unknown.open(DSP_SKEL_URI_V75), Ok(7));
        assert_eq!(
            *calls.lock().unwrap(),
            vec![(RPC_POLL_QOS, 1000), (RPC_PM_QOS, 100)]
        );
    }

    #[test]
    fn query_dsp_arch_ver_handles_absent_ok_and_error() {
        unsafe extern "C" fn dummy_sc(_: u32, _: *mut c_void, _: u32) -> c_int { 0 }
        unsafe extern "C" fn dummy_open(_: *const c_char, _: *mut u64) -> c_int { 0 }
        unsafe extern "C" fn dummy_invoke(_: u64, _: u32, _: *mut RemoteArg) -> c_int { 0 }
        unsafe extern "C" fn dummy_close(_: u64) -> c_int { 0 }
        unsafe extern "C" fn dummy_alloc(_: c_int, _: u32, _: c_int) -> *mut c_void {
            std::ptr::null_mut()
        }
        unsafe extern "C" fn dummy_free(_: *mut c_void) {}
        unsafe extern "C" fn ctrl_ok(req: u32, data: *mut c_void, len: u32) -> c_int {
            assert_eq!(req, DSPRPC_GET_DSP_INFO);
            assert_eq!(len, 12);
            let cap = unsafe { &mut *(data.cast::<RemoteDspCapability>()) };
            assert_eq!(cap.domain, CDSP_DOMAIN_ID as u32);
            assert_eq!(cap.attribute_id, DSP_ATTR_ARCH_VER);
            cap.capability = 0x8d68;
            0
        }
        unsafe extern "C" fn ctrl_err(_: u32, _: *mut c_void, _: u32) -> c_int {
            -1
        }

        let make_rpc = |ctrl| FastRpc {
            remote_session_control: dummy_sc,
            remote_handle_control: ctrl,
            remote_handle64_open: dummy_open,
            remote_handle64_invoke: dummy_invoke,
            remote_handle64_close: dummy_close,
            remote_handle64_control: None,
            rpcmem_alloc2: None,
            rpcmem_alloc: dummy_alloc,
            rpcmem_free: dummy_free,
            rpcmem_to_fd: None,
            remote_mem_map: None,
            remote_mem_unmap: None,
            dsp_arch: None,
            dsp_dir: None,
        };

        assert_eq!(make_rpc(None).query_dsp_arch_ver(), Ok(None));
        assert_eq!(make_rpc(Some(ctrl_ok)).query_dsp_arch_ver(), Ok(Some(0x8d68)));
        let err = make_rpc(Some(ctrl_err)).query_dsp_arch_ver().unwrap_err();
        assert!(err.contains("DSPRPC_GET_DSP_INFO"), "unexpected err: {err}");
        assert!(err.contains("0xffffffff"), "unexpected err: {err}");
    }

    #[test]
    fn map_mandatory_rpcmem_rejects_errors_zero_and_high_va_and_unmaps_oob() {
        static MAP_MODE: AtomicUsize = AtomicUsize::new(0);
        static UNMAP_CALLS: OnceLock<Mutex<Vec<(u64, usize)>>> = OnceLock::new();

        unsafe extern "C" fn dummy_sc(_: u32, _: *mut c_void, _: u32) -> c_int { 0 }
        unsafe extern "C" fn dummy_open(_: *const c_char, _: *mut u64) -> c_int { 0 }
        unsafe extern "C" fn dummy_invoke(_: u64, _: u32, _: *mut RemoteArg) -> c_int { 0 }
        unsafe extern "C" fn dummy_close(_: u64) -> c_int { 0 }
        unsafe extern "C" fn dummy_alloc(_: c_int, _: u32, _: c_int) -> *mut c_void {
            std::ptr::null_mut()
        }
        unsafe extern "C" fn dummy_free(_: *mut c_void) {}
        unsafe extern "C" fn mock_to_fd(_: *mut c_void) -> c_int { 42 }
        unsafe extern "C" fn mock_map(
            _: c_int,
            _: c_int,
            _: c_int,
            _: u64,
            _: usize,
            out_rva: *mut u64,
        ) -> c_int {
            match MAP_MODE.load(Ordering::SeqCst) {
                0 => {
                    unsafe { *out_rva = 0x1000_0000 };
                    0
                }
                1 => 0x0e,
                2 => -1,
                3 => {
                    unsafe { *out_rva = 0 };
                    0
                }
                _ => {
                    unsafe { *out_rva = u32::MAX as u64 };
                    0
                }
            }
        }
        unsafe extern "C" fn mock_unmap(_: c_int, rva: u64, size: usize) -> c_int {
            UNMAP_CALLS
                .get_or_init(|| Mutex::new(Vec::new()))
                .lock()
                .unwrap()
                .push((rva, size));
            0
        }

        let rpc = FastRpc {
            remote_session_control: dummy_sc,
            remote_handle_control: None,
            remote_handle64_open: dummy_open,
            remote_handle64_invoke: dummy_invoke,
            remote_handle64_close: dummy_close,
            remote_handle64_control: None,
            rpcmem_alloc2: None,
            rpcmem_alloc: dummy_alloc,
            rpcmem_free: dummy_free,
            rpcmem_to_fd: Some(mock_to_fd),
            remote_mem_map: Some(mock_map),
            remote_mem_unmap: Some(mock_unmap),
            dsp_arch: Some(0x68),
            dsp_dir: None,
        };
        let mut byte = 0u8;
        let ptr = &mut byte as *mut u8;
        let unmaps = UNMAP_CALLS.get_or_init(|| Mutex::new(Vec::new()));

        unmaps.lock().unwrap().clear();
        MAP_MODE.store(0, Ordering::SeqCst);
        assert_eq!(map_mandatory_rpcmem(&rpc, 1, ptr, 4096, "ok"), Ok(0x1000_0000));
        assert!(unmaps.lock().unwrap().is_empty());

        MAP_MODE.store(1, Ordering::SeqCst);
        let e1 = map_mandatory_rpcmem(&rpc, 1, ptr, 4096, "efault").unwrap_err();
        assert!(e1.contains("efault") && e1.contains("CDSP 32-bit VA") && e1.contains("0x0000000e"), "{e1}");
        assert!(unmaps.lock().unwrap().is_empty());

        MAP_MODE.store(2, Ordering::SeqCst);
        let e2 = map_mandatory_rpcmem(&rpc, 1, ptr, 4096, "neg1").unwrap_err();
        assert!(e2.contains("neg1") && e2.contains("0xffffffff"), "{e2}");
        assert!(unmaps.lock().unwrap().is_empty());

        MAP_MODE.store(3, Ordering::SeqCst);
        let e3 = map_mandatory_rpcmem(&rpc, 1, ptr, 4096, "zero").unwrap_err();
        assert!(e3.contains("zero") && e3.contains("rva=0x0"), "{e3}");
        assert!(unmaps.lock().unwrap().is_empty());

        MAP_MODE.store(4, Ordering::SeqCst);
        let e4 = map_mandatory_rpcmem(&rpc, 1, ptr, 4096, "oob").unwrap_err();
        assert!(e4.contains("oob") && e4.contains("32-bit"), "{e4}");
        assert_eq!(*unmaps.lock().unwrap(), vec![(u32::MAX as u64, 4096)]);
    }

    fn hmx_out5(step: u32, ok: bool, rc: u32) -> u64 {
        let hi = (step & 0xff) | (if ok { 1u32 << 8 } else { 0 });
        (u64::from(hi) << 32) | u64::from(rc)
    }

    fn init_out_with_vtcm(vtcm_bytes: u64) -> [u64; 6] {
        [0, vtcm_bytes, 4, 0, 0, 0]
    }

    fn init_out_with_vtcm_and_hmx(vtcm_bytes: u64, out5: u64) -> [u64; 6] {
        [0, vtcm_bytes, 4, 0, 0, out5]
    }

    fn test_vtcm_striped(vtcm_bytes: u64) -> bool {
        vtcm_bytes >= crate::VTCM_STRIPE_END_BYTES
    }

    #[test]
    fn default_dsp_acquire_budget_is_two_seconds() {
        assert_eq!(DEFAULT_DSP_ACQUIRE_BUDGET, Duration::from_millis(2000));
        assert_eq!(
            DEFAULT_DSP_ACQUIRE_RETRY_DELAY * DEFAULT_DSP_ACQUIRE_RETRIES,
            DEFAULT_DSP_ACQUIRE_BUDGET
        );
    }

    #[test]
    fn hmx_init_status_decoding_and_acquire_busy_classification() {
        let hmx_ok = hmx_out5(0, true, 0x7405_2930);
        assert!(hmx_init_ok(hmx_ok));
        assert_eq!(hmx_init_step(hmx_ok), 0);
        assert!(!is_hmx_acquire_busy(1, hmx_ok));
        assert!(!is_hmx_acquire_busy(1 | 2, hmx_ok));
        assert!(!is_hmx_acquire_busy(0, hmx_ok));

        let acquire_busy = hmx_out5(HMX_STEP_ACQUIRE, false, 0);
        assert!(!hmx_init_ok(acquire_busy));
        assert_eq!(hmx_init_step(acquire_busy), HMX_STEP_ACQUIRE);
        assert!(is_hmx_acquire_busy(1, acquire_busy));
        assert!(is_hmx_acquire_busy(1 | 2, acquire_busy));
        assert!(!is_hmx_acquire_busy(0, acquire_busy));

        let acquire_ok = hmx_out5(HMX_STEP_ACQUIRE, true, 0x1234);
        assert!(hmx_init_ok(acquire_ok));
        assert!(!is_hmx_acquire_busy(1, acquire_ok));

        let hmx_ok_powered = hmx_out5(0, true, 0x7405_2930) | (1u64 << 41);
        assert!(hmx_init_ok(hmx_ok_powered));
        assert_eq!(hmx_init_step(hmx_ok_powered), 0);
        assert!(!is_hmx_acquire_busy(1, hmx_ok_powered));

        let acquire_busy_powered = hmx_out5(HMX_STEP_ACQUIRE, false, 0) | (1u64 << 41);
        assert!(!hmx_init_ok(acquire_busy_powered));
        assert_eq!(hmx_init_step(acquire_busy_powered), HMX_STEP_ACQUIRE);
        assert!(is_hmx_acquire_busy(1, acquire_busy_powered));

        for step in [0u32, 1, 2, 3, 4, 5, 6, 7, 9] {
            let out5 = hmx_out5(step, false, 0);
            assert!(!hmx_init_ok(out5));
            assert_eq!(hmx_init_step(out5), step);
            assert!(
                !is_hmx_acquire_busy(1, out5),
                "step {step} should not be classified as HMX acquire busy"
            );
        }
    }

    #[test]
    fn ensure_active_with_immediate_success_and_fast_path() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, false, false);
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        lease
            .ensure_active_with(
                5,
                Duration::from_millis(20),
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    inits += 1;
                    Ok(init_out_with_vtcm(8 * 1024 * 1024))
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
        assert!(lease.is_active());
        assert_eq!(inits, 1);
        assert_eq!(shutdowns, 0);
        assert!(sleeps.is_empty());

        lease
            .ensure_active_with(
                5,
                Duration::from_millis(20),
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    inits += 1;
                    Ok(init_out_with_vtcm(8 * 1024 * 1024))
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
        assert!(lease.is_active());
        assert_eq!(inits, 1);
        assert_eq!(shutdowns, 0);
        assert!(sleeps.is_empty());
    }

    #[test]
    fn ensure_active_with_retries_small_vtcm_then_succeeds() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, false, false);
        let delay = Duration::from_millis(20);
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        lease
            .ensure_active_with(
                5,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    inits += 1;
                    if inits <= 3 {
                        Ok(init_out_with_vtcm(4 * 1024 * 1024))
                    } else {
                        Ok(init_out_with_vtcm(8 * 1024 * 1024))
                    }
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
        assert!(lease.is_active());
        assert_eq!(inits, 4);
        assert_eq!(shutdowns, 3);
        assert_eq!(sleeps, vec![delay; 3]);
    }

    #[test]
    fn ensure_active_with_retries_transient_init_busy_then_succeeds() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, false, false);
        let delay = Duration::from_millis(20);
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        lease
            .ensure_active_with(
                5,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    inits += 1;
                    if inits <= 3 {
                        Err(DspInitError::TransientBusy("busy".into()))
                    } else {
                        Ok(init_out_with_vtcm(8 * 1024 * 1024))
                    }
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
        assert!(lease.is_active());
        assert_eq!(inits, 4);
        assert_eq!(shutdowns, 0);
        assert_eq!(sleeps, vec![delay; 3]);
    }

    #[test]
    fn ensure_active_with_retries_mixed_transient_busy_and_small_vtcm() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, false, false);
        let delay = Duration::from_millis(20);
        let mut seq = vec![
            Err(DspInitError::TransientBusy("eagain".into())),
            Ok(init_out_with_vtcm(4 * 1024 * 1024)),
            Err(DspInitError::TransientBusy("vtcm busy".into())),
            Ok(init_out_with_vtcm(4 * 1024 * 1024)),
            Ok(init_out_with_vtcm(8 * 1024 * 1024)),
        ]
        .into_iter();
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        lease
            .ensure_active_with(
                4,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    inits += 1;
                    seq.next().unwrap()
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
        assert!(lease.is_active());
        assert_eq!(inits, 5);
        assert_eq!(shutdowns, 2);
        assert_eq!(sleeps, vec![delay; 4]);
    }

    #[test]
    fn ensure_active_with_exhausts_small_vtcm_then_recovers_cleanly() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, false, false);
        let delay = Duration::from_millis(20);
        let max_retries = 3u32;
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        let err = lease
            .ensure_active_with(
                max_retries,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    inits += 1;
                    Ok(init_out_with_vtcm(4 * 1024 * 1024))
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap_err();
        assert!(err.contains("busy"), "unexpected err: {err}");
        assert!(err.contains("retryable"), "unexpected err: {err}");
        assert!(err.contains("unavailable"), "unexpected err: {err}");
        assert!(!lease.is_active());
        assert_eq!(inits, (max_retries + 1) as usize);
        assert_eq!(shutdowns, (max_retries + 1) as usize);
        assert_eq!(sleeps, vec![delay; max_retries as usize]);

        let mut retry_inits = 0usize;
        let mut retry_shutdowns = 0usize;
        let mut retry_sleeps = Vec::new();
        lease
            .ensure_active_with(
                max_retries,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    retry_inits += 1;
                    Ok(init_out_with_vtcm(8 * 1024 * 1024))
                },
                || retry_shutdowns += 1,
                test_vtcm_striped,
                |d| retry_sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
        assert!(lease.is_active());
        assert_eq!(retry_inits, 1);
        assert_eq!(retry_shutdowns, 0);
        assert!(retry_sleeps.is_empty());
    }

    #[test]
    fn ensure_active_with_exhausts_transient_busy_then_recovers_cleanly() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, false, false);
        let delay = Duration::from_millis(20);
        let max_retries = 3u32;
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        let err = lease
            .ensure_active_with(
                max_retries,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    inits += 1;
                    Err(DspInitError::TransientBusy("ebusy".into()))
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap_err();
        assert!(err.contains("busy"), "unexpected err: {err}");
        assert!(err.contains("retryable"), "unexpected err: {err}");
        assert!(err.contains("unavailable"), "unexpected err: {err}");
        assert!(!lease.is_active());
        assert_eq!(inits, (max_retries + 1) as usize);
        assert_eq!(shutdowns, 0);
        assert_eq!(sleeps, vec![delay; max_retries as usize]);

        let mut retry_inits = 0usize;
        let mut retry_shutdowns = 0usize;
        let mut retry_sleeps = Vec::new();
        lease
            .ensure_active_with(
                max_retries,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    retry_inits += 1;
                    Ok(init_out_with_vtcm(8 * 1024 * 1024))
                },
                || retry_shutdowns += 1,
                test_vtcm_striped,
                |d| retry_sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
        assert!(lease.is_active());
        assert_eq!(retry_inits, 1);
        assert_eq!(retry_shutdowns, 0);
        assert!(retry_sleeps.is_empty());
    }

    #[test]
    fn ensure_active_with_fatal_error_fails_fast() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, false, false);
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        let err = lease
            .ensure_active_with(
                5,
                Duration::from_millis(20),
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    inits += 1;
                    Err(DspInitError::Fatal("DSP op_init failed with status 2".into()))
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap_err();
        assert_eq!(err, "DSP op_init failed with status 2");
        assert!(!lease.is_active());
        assert_eq!(inits, 1);
        assert_eq!(shutdowns, 0);
        assert!(sleeps.is_empty());
    }

    #[test]
    fn ensure_active_with_require_hmx_retries_and_succeeds() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, true, false);
        let delay = Duration::from_millis(20);
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        lease
            .ensure_active_with(
                5,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    inits += 1;
                    if inits <= 3 {
                        Ok(init_out_with_vtcm_and_hmx(
                            8 * 1024 * 1024,
                            hmx_out5(HMX_STEP_ACQUIRE, false, 0),
                        ))
                    } else {
                        Ok(init_out_with_vtcm_and_hmx(
                            8 * 1024 * 1024,
                            hmx_out5(0, true, 0x1234),
                        ))
                    }
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
        assert!(lease.is_active());
        assert_eq!(inits, 4);
        assert_eq!(shutdowns, 3);
        assert_eq!(sleeps, vec![delay; 3]);
    }

    #[test]
    fn ensure_active_with_require_hmx_exhausts_then_recovers_cleanly() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, true, false);
        let delay = Duration::from_millis(20);
        let max_retries = 3u32;
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        let err = lease
            .ensure_active_with(
                max_retries,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    inits += 1;
                    Ok(init_out_with_vtcm_and_hmx(
                        8 * 1024 * 1024,
                        hmx_out5(HMX_STEP_ACQUIRE, false, 0),
                    ))
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap_err();
        assert!(err.contains("busy"), "unexpected err: {err}");
        assert!(err.contains("retryable"), "unexpected err: {err}");
        assert!(err.contains("HMX"), "unexpected err: {err}");
        assert!(err.contains("unavailable"), "unexpected err: {err}");
        assert!(!lease.is_active());
        assert_eq!(inits, (max_retries + 1) as usize);
        assert_eq!(shutdowns, (max_retries + 1) as usize);
        assert_eq!(sleeps, vec![delay; max_retries as usize]);

        let mut retry_inits = 0usize;
        let mut retry_shutdowns = 0usize;
        let mut retry_sleeps = Vec::new();
        lease
            .ensure_active_with(
                max_retries,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    retry_inits += 1;
                    Ok(init_out_with_vtcm_and_hmx(
                        8 * 1024 * 1024,
                        hmx_out5(0, true, 0x1234),
                    ))
                },
                || retry_shutdowns += 1,
                test_vtcm_striped,
                |d| retry_sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
        assert!(lease.is_active());
        assert_eq!(retry_inits, 1);
        assert_eq!(retry_shutdowns, 0);
        assert!(retry_sleeps.is_empty());
    }

    #[test]
    fn ensure_active_with_require_hmx_false_accepts_hmx_off_immediately() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, false, false);
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        lease
            .ensure_active_with(
                5,
                Duration::from_millis(20),
                DEFAULT_DSP_ACQUIRE_BUDGET,
                || {
                    inits += 1;
                    Ok(init_out_with_vtcm_and_hmx(
                        8 * 1024 * 1024,
                        hmx_out5(HMX_STEP_ACQUIRE, false, 0),
                    ))
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
        assert!(lease.is_active());
        assert_eq!(inits, 1);
        assert_eq!(shutdowns, 0);
        assert!(sleeps.is_empty());
    }

    #[test]
    fn ensure_active_with_stops_at_wall_clock_budget_before_max_retries() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, true, false);
        let delay = Duration::from_millis(20);
        let budget = Duration::from_millis(300);
        let clock = std::cell::Cell::new(Duration::ZERO);
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        let err = lease
            .ensure_active_with(
                100,
                delay,
                budget,
                || {
                    inits += 1;
                    clock.set(clock.get() + Duration::from_millis(100));
                    Ok(init_out_with_vtcm_and_hmx(
                        8 * 1024 * 1024,
                        hmx_out5(HMX_STEP_ACQUIRE, false, 0),
                    ))
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |d| {
                    sleeps.push(d);
                    clock.set(clock.get() + d);
                },
                || clock.get(),
            )
            .unwrap_err();
        assert!(err.contains("busy"), "unexpected err: {err}");
        assert!(err.contains("retryable"), "unexpected err: {err}");
        assert!(err.contains("HMX"), "unexpected err: {err}");
        assert!(err.contains("340 ms"), "unexpected err: {err}");
        assert!(!lease.is_active());
        assert_eq!(inits, 3);
        assert_eq!(shutdowns, 3);
        assert_eq!(sleeps, vec![delay; 2]);
    }

    #[test]
    fn retry_dsp_init_with_handles_transient_timeout_and_fatal() {
        let delay = Duration::from_millis(20);
        let mut inits = 0usize;
        let mut shutdowns = 0usize;
        let mut sleeps = Vec::new();
        let out = retry_dsp_init_with(
            3,
            delay,
            DEFAULT_DSP_ACQUIRE_BUDGET,
            1,
            || {
                inits += 1;
                if inits <= 2 {
                    Err(DspInitError::TransientBusy("busy".into()))
                } else {
                    Ok(init_out_with_vtcm_and_hmx(
                        8 * 1024 * 1024,
                        hmx_out5(0, true, 0x1234),
                    ))
                }
            },
            || shutdowns += 1,
            |d| sleeps.push(d),
            || Duration::ZERO,
        )
        .unwrap();
        assert_eq!(out[1], 8 * 1024 * 1024);
        assert_eq!(inits, 3);
        assert_eq!(shutdowns, 0);
        assert_eq!(sleeps, vec![delay; 2]);

        let mut timeout_inits = 0usize;
        let mut timeout_shutdowns = 0usize;
        let mut timeout_sleeps = Vec::new();
        let err = retry_dsp_init_with(
            2,
            delay,
            DEFAULT_DSP_ACQUIRE_BUDGET,
            1,
            || {
                timeout_inits += 1;
                Err(DspInitError::TransientBusy("ebusy".into()))
            },
            || timeout_shutdowns += 1,
            |d| timeout_sleeps.push(d),
            || Duration::ZERO,
        )
        .unwrap_err();
        assert!(err.contains("busy"), "unexpected err: {err}");
        assert!(err.contains("retryable"), "unexpected err: {err}");
        assert!(err.contains("unavailable"), "unexpected err: {err}");
        assert_eq!(timeout_inits, 3);
        assert_eq!(timeout_shutdowns, 0);
        assert_eq!(timeout_sleeps, vec![delay; 2]);

        let mut fatal_inits = 0usize;
        let mut fatal_shutdowns = 0usize;
        let mut fatal_sleeps = Vec::new();
        let fatal_err = retry_dsp_init_with(
            4,
            delay,
            DEFAULT_DSP_ACQUIRE_BUDGET,
            1,
            || {
                fatal_inits += 1;
                Err(DspInitError::Fatal("fatal init failure".into()))
            },
            || fatal_shutdowns += 1,
            |d| fatal_sleeps.push(d),
            || Duration::ZERO,
        )
        .unwrap_err();
        assert_eq!(fatal_err, "fatal init failure");
        assert_eq!(fatal_inits, 1);
        assert_eq!(fatal_shutdowns, 0);
        assert!(fatal_sleeps.is_empty());
    }

    #[test]
    fn retry_dsp_init_with_handles_hmx_acquire_busy_and_non_busy_hmx_off() {
        let delay = Duration::from_millis(20);

        for hmx_flag in [1u32, 1u32 | 2u32] {
            let mut inits = 0usize;
            let mut shutdowns = 0usize;
            let mut sleeps = Vec::new();
            let out = retry_dsp_init_with(
                5,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                hmx_flag,
                || {
                    inits += 1;
                    if inits <= 2 {
                        Ok(init_out_with_vtcm_and_hmx(
                            8 * 1024 * 1024,
                            hmx_out5(HMX_STEP_ACQUIRE, false, 0),
                        ))
                    } else {
                        Ok(init_out_with_vtcm_and_hmx(
                            8 * 1024 * 1024,
                            hmx_out5(0, true, 0x5678),
                        ))
                    }
                },
                || shutdowns += 1,
                |d| sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
            assert!(hmx_init_ok(out[5]));
            assert_eq!(inits, 3);
            assert_eq!(shutdowns, 2);
            assert_eq!(sleeps, vec![delay; 2]);
        }

        let mut exhaust_inits = 0usize;
        let mut exhaust_shutdowns = 0usize;
        let mut exhaust_sleeps = Vec::new();
        let err = retry_dsp_init_with(
            2,
            delay,
            DEFAULT_DSP_ACQUIRE_BUDGET,
            1,
            || {
                exhaust_inits += 1;
                Ok(init_out_with_vtcm_and_hmx(
                    8 * 1024 * 1024,
                    hmx_out5(HMX_STEP_ACQUIRE, false, 0),
                ))
            },
            || exhaust_shutdowns += 1,
            |d| exhaust_sleeps.push(d),
            || Duration::ZERO,
        )
        .unwrap_err();
        assert!(err.contains("busy"), "unexpected err: {err}");
        assert!(err.contains("retryable"), "unexpected err: {err}");
        assert!(err.contains("HMX"), "unexpected err: {err}");
        assert!(err.contains("unavailable"), "unexpected err: {err}");
        assert_eq!(exhaust_inits, 3);
        assert_eq!(exhaust_shutdowns, 3);
        assert_eq!(exhaust_sleeps, vec![delay; 2]);

        let budget = Duration::from_millis(300);
        let clock = std::cell::Cell::new(Duration::ZERO);
        let mut budget_inits = 0usize;
        let mut budget_shutdowns = 0usize;
        let mut budget_sleeps = Vec::new();
        let budget_err = retry_dsp_init_with(
            100,
            delay,
            budget,
            1,
            || {
                budget_inits += 1;
                clock.set(clock.get() + Duration::from_millis(100));
                Ok(init_out_with_vtcm_and_hmx(
                    8 * 1024 * 1024,
                    hmx_out5(HMX_STEP_ACQUIRE, false, 0),
                ))
            },
            || budget_shutdowns += 1,
            |d| {
                budget_sleeps.push(d);
                clock.set(clock.get() + d);
            },
            || clock.get(),
        )
        .unwrap_err();
        assert!(budget_err.contains("busy"), "unexpected err: {budget_err}");
        assert!(budget_err.contains("retryable"), "unexpected err: {budget_err}");
        assert!(budget_err.contains("HMX"), "unexpected err: {budget_err}");
        assert!(budget_err.contains("340 ms"), "unexpected err: {budget_err}");
        assert_eq!(budget_inits, 3);
        assert_eq!(budget_shutdowns, 3);
        assert_eq!(budget_sleeps, vec![delay; 2]);

        for (hmx_flag, step) in [(1u32, 4u32), (1, 1), (1, 5), (0, HMX_STEP_ACQUIRE)] {
            let mut non_busy_inits = 0usize;
            let mut non_busy_shutdowns = 0usize;
            let mut non_busy_sleeps = Vec::new();
            let out = retry_dsp_init_with(
                5,
                delay,
                DEFAULT_DSP_ACQUIRE_BUDGET,
                hmx_flag,
                || {
                    non_busy_inits += 1;
                    Ok(init_out_with_vtcm_and_hmx(
                        8 * 1024 * 1024,
                        hmx_out5(step, false, 0),
                    ))
                },
                || non_busy_shutdowns += 1,
                |d| non_busy_sleeps.push(d),
                || Duration::ZERO,
            )
            .unwrap();
            assert!(!hmx_init_ok(out[5]));
            assert_eq!(non_busy_inits, 1);
            assert_eq!(non_busy_shutdowns, 0);
            assert!(non_busy_sleeps.is_empty());
        }
    }

    #[test]
    fn transient_fastrpc_rc_and_dsp_init_once_classification() {
        let transient_rcs: [c_int; 9] = [
            -16,
            -11,
            -4,
            -110,
            0x20,
            0x2e,
            0x204,
            0x8000_0420u32 as c_int,
            0x8000_042eu32 as c_int,
        ];
        for rc in transient_rcs {
            assert!(
                is_transient_fastrpc_rc(rc),
                "expected transient rc for 0x{:08x} ({rc})",
                rc as u32
            );
        }

        let fatal_rcs: [c_int; 11] = [
            -1,
            -9,
            -22,
            -99,
            4,
            11,
            14,
            16,
            110,
            0x8000_0406u32 as c_int,
            0x8000_040eu32 as c_int,
        ];
        for rc in fatal_rcs {
            assert!(
                !is_transient_fastrpc_rc(rc),
                "expected fatal rc for 0x{:08x} ({rc})",
                rc as u32
            );
        }

        static NEXT_RC: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
        static NEXT_STATUS: AtomicU64 = AtomicU64::new(0);
        static CALL_COUNT: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn dummy_sc(_: u32, _: *mut c_void, _: u32) -> c_int { 0 }
        unsafe extern "C" fn dummy_open(_: *const c_char, _: *mut u64) -> c_int { 0 }
        unsafe extern "C" fn mock_init_invoke(_: u64, sc: u32, pra: *mut RemoteArg) -> c_int {
            assert_eq!(sc >> 24, 2);
            CALL_COUNT.fetch_add(1, Ordering::SeqCst);
            let rc = NEXT_RC.load(Ordering::SeqCst);
            if rc == 0 {
                let out = unsafe {
                    std::slice::from_raw_parts_mut((*pra.add(1)).buf.pv as *mut u64, 6)
                };
                out[0] = NEXT_STATUS.load(Ordering::SeqCst);
                out[1] = 8 * 1024 * 1024;
            }
            rc
        }
        unsafe extern "C" fn dummy_close(_: u64) -> c_int { 0 }
        unsafe extern "C" fn dummy_alloc(_: c_int, _: u32, _: c_int) -> *mut c_void {
            std::ptr::null_mut()
        }
        unsafe extern "C" fn dummy_free(_: *mut c_void) {}

        let rpc = FastRpc {
            remote_session_control: dummy_sc,
            remote_handle_control: None,
            remote_handle64_open: dummy_open,
            remote_handle64_invoke: mock_init_invoke,
            remote_handle64_close: dummy_close,
            remote_handle64_control: None,
            rpcmem_alloc2: None,
            rpcmem_alloc: dummy_alloc,
            rpcmem_free: dummy_free,
            rpcmem_to_fd: None,
            remote_mem_map: None,
            remote_mem_unmap: None,
            dsp_arch: None,
            dsp_dir: None,
        };

        for rc in transient_rcs {
            CALL_COUNT.store(0, Ordering::SeqCst);
            NEXT_RC.store(rc, Ordering::SeqCst);
            let err = rpc.dsp_init_once(1, 4, 8 * 1024 * 1024).unwrap_err();
            assert_eq!(CALL_COUNT.load(Ordering::SeqCst), 1);
            let expected = format!("remote_handle64_invoke(method=2) failed: 0x{:08x}", rc as u32);
            assert_eq!(err, DspInitError::TransientBusy(expected));
        }

        for rc in fatal_rcs {
            CALL_COUNT.store(0, Ordering::SeqCst);
            NEXT_RC.store(rc, Ordering::SeqCst);
            let err = rpc.dsp_init_once(1, 4, 8 * 1024 * 1024).unwrap_err();
            assert_eq!(CALL_COUNT.load(Ordering::SeqCst), 1);
            let expected = format!("remote_handle64_invoke(method=2) failed: 0x{:08x}", rc as u32);
            assert_eq!(err, DspInitError::Fatal(expected));
        }

        CALL_COUNT.store(0, Ordering::SeqCst);
        NEXT_RC.store(0, Ordering::SeqCst);
        NEXT_STATUS.store(1, Ordering::SeqCst);
        let status_busy = rpc.dsp_init_once(1, 4, 8 * 1024 * 1024).unwrap_err();
        assert_eq!(CALL_COUNT.load(Ordering::SeqCst), 1);
        assert_eq!(
            status_busy,
            DspInitError::TransientBusy("DSP op_init failed with status 1 (VTCM busy)".into())
        );

        CALL_COUNT.store(0, Ordering::SeqCst);
        NEXT_STATUS.store(2, Ordering::SeqCst);
        let status_fatal = rpc.dsp_init_once(1, 4, 8 * 1024 * 1024).unwrap_err();
        assert_eq!(CALL_COUNT.load(Ordering::SeqCst), 1);
        assert_eq!(
            status_fatal,
            DspInitError::Fatal("DSP op_init failed with status 2".into())
        );

        CALL_COUNT.store(0, Ordering::SeqCst);
        NEXT_STATUS.store(0, Ordering::SeqCst);
        let ok = rpc.dsp_init_once(1, 4, 8 * 1024 * 1024).unwrap();
        assert_eq!(CALL_COUNT.load(Ordering::SeqCst), 1);
        assert_eq!(ok[0], 0);
        assert_eq!(ok[1], 8 * 1024 * 1024);
    }

    #[test]
    fn section8_a_partial_grant_without_hmx_releases_and_retries() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, true, false);
        let attempts = Cell::new(0usize);
        let mut shutdowns = 0usize;
        let mut notices = Vec::new();
        with_npu_lease_observer(
            |n| notices.push(n),
            || {
                lease
                    .ensure_active_with(
                        5,
                        Duration::from_millis(5),
                        Duration::from_millis(200),
                        || {
                            let n = attempts.get() + 1;
                            attempts.set(n);
                            if n <= 2 {
                                Ok(init_out_with_vtcm_and_hmx(
                                    8 * 1024 * 1024,
                                    hmx_out5(HMX_STEP_ACQUIRE, false, 0),
                                ))
                            } else {
                                Ok(init_out_with_vtcm_and_hmx(
                                    8 * 1024 * 1024,
                                    hmx_out5(0, true, 0x99),
                                ))
                            }
                        },
                        || shutdowns += 1,
                        test_vtcm_striped,
                        |_| {},
                        || Duration::from_millis((attempts.get() as u64) * 5),
                    )
                    .unwrap();
            },
        );
        assert!(lease.is_active());
        assert!(!lease.is_dropped());
        assert_eq!(attempts.get(), 3);
        assert_eq!(shutdowns, 2);
        assert!(notices.contains(&NpuLeaseNotice::Waiting));
        assert!(notices.iter().any(|n| matches!(n, NpuLeaseNotice::WaitedMs(_))));
    }

    #[test]
    fn section8_b_partial_vtcm_lock_and_power_vote_failures_release_and_retry() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, true, false);
        let attempts = Cell::new(0usize);
        let mut shutdowns = 0usize;
        lease
            .ensure_active_with(
                5,
                Duration::from_millis(5),
                Duration::from_millis(200),
                || {
                    let n = attempts.get() + 1;
                    attempts.set(n);
                    match n {
                        1 => Ok(init_out_with_vtcm_and_hmx(
                            4 * 1024 * 1024,
                            hmx_out5(0, true, 0x1),
                        )),
                        2 => Ok(init_out_with_vtcm_and_hmx(
                            8 * 1024 * 1024,
                            hmx_out5(HMX_STEP_ACQUIRE, false, 0x20),
                        )),
                        3 => Ok(init_out_with_vtcm_and_hmx(
                            8 * 1024 * 1024,
                            hmx_out5(HMX_STEP_POWER_UP, false, 0x10),
                        )),
                        _ => Ok(init_out_with_vtcm_and_hmx(
                            8 * 1024 * 1024,
                            hmx_out5(0, true, 0x2),
                        )),
                    }
                },
                || shutdowns += 1,
                test_vtcm_striped,
                |_| {},
                || Duration::from_millis((attempts.get() as u64) * 5),
            )
            .unwrap();
        assert!(lease.is_active());
        assert!(!lease.is_dropped());
        assert_eq!(attempts.get(), 4);
        assert_eq!(shutdowns, 3);
    }

    #[test]
    fn section8_c_and_d_busy_under_and_over_limit_never_drops_npu() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, true, false);
        let clock = std::cell::Cell::new(Duration::ZERO);
        let mut notices = Vec::new();
        let err = with_npu_lease_observer(
            |n| notices.push(n),
            || {
                lease
                    .ensure_active_with(
                        20,
                        Duration::from_millis(10),
                        Duration::from_millis(50),
                        || {
                            clock.set(clock.get() + Duration::from_millis(20));
                            Err(DspInitError::TransientBusy("VTCM busy".into()))
                        },
                        || {},
                        test_vtcm_striped,
                        |d| clock.set(clock.get() + d),
                        || clock.get(),
                    )
                    .unwrap_err()
            },
        );
        assert_eq!(classify_npu_error(&err), NpuAcquireErrorKind::Busy);
        assert!(!lease.is_active());
        assert!(!lease.is_dropped());
        assert_eq!(notices.iter().filter(|n| **n == NpuLeaseNotice::Waiting).count(), 1);

        let mut ok_attempts = 0usize;
        lease
            .ensure_active_with(
                5,
                Duration::from_millis(10),
                Duration::from_millis(50),
                || {
                    ok_attempts += 1;
                    Ok(init_out_with_vtcm_and_hmx(
                        8 * 1024 * 1024,
                        hmx_out5(0, true, 0x77),
                    ))
                },
                || {},
                test_vtcm_striped,
                |_| {},
                || Duration::ZERO,
            )
            .unwrap();
        assert!(lease.is_active());
        assert!(!lease.is_dropped());
        assert_eq!(ok_attempts, 1);
    }

    #[test]
    fn section8_e_hang_watchdog_drops_npu_and_fails_fast_until_reload() {
        assert_eq!(DEFAULT_DSP_HANG_TIMEOUT, Duration::from_millis(3_000));
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let t0 = Instant::now();
        let hang_res = run_with_watchdog(Duration::from_millis(40), move || {
            let _ = release_rx.recv_timeout(Duration::from_secs(2));
            42u32
        });
        assert!(hang_res.is_none());
        assert!(t0.elapsed() < Duration::from_millis(500));
        let _ = release_tx.send(());

        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, true, false);
        let mut notices = Vec::new();
        let err = with_npu_lease_observer(
            |n| notices.push(n),
            || {
                lease
                    .ensure_active_with(
                        5,
                        Duration::from_millis(10),
                        Duration::from_millis(200),
                        || Err(DspInitError::Hung("DSP op_init hung".into())),
                        || {},
                        test_vtcm_striped,
                        |_| {},
                        || Duration::ZERO,
                    )
                    .unwrap_err()
            },
        );
        assert_eq!(classify_npu_error(&err), NpuAcquireErrorKind::Timeout);
        assert!(lease.is_dropped());
        assert!(notices.contains(&NpuLeaseNotice::DroppedHang));

        let mut called = false;
        let next_err = lease
            .ensure_active_with(
                5,
                Duration::from_millis(10),
                Duration::from_millis(200),
                || {
                    called = true;
                    Ok(init_out_with_vtcm_and_hmx(
                        8 * 1024 * 1024,
                        hmx_out5(0, true, 0x1),
                    ))
                },
                || {},
                test_vtcm_striped,
                |_| {},
                || Duration::ZERO,
            )
            .unwrap_err();
        assert!(!called);
        assert_eq!(classify_npu_error(&next_err), NpuAcquireErrorKind::Broken);
    }

    #[test]
    fn section8_f_busy_at_load_retries_and_never_drops_npu() {
        let attempts = Cell::new(0usize);
        let mut shutdowns = 0usize;
        let ok = retry_dsp_init_with(
            10,
            Duration::from_millis(5),
            Duration::from_millis(100),
            1,
            || {
                let n = attempts.get() + 1;
                attempts.set(n);
                if n <= 2 {
                    Ok(init_out_with_vtcm_and_hmx(
                        8 * 1024 * 1024,
                        hmx_out5(HMX_STEP_ACQUIRE, false, 0),
                    ))
                } else {
                    Ok(init_out_with_vtcm_and_hmx(
                        8 * 1024 * 1024,
                        hmx_out5(0, true, 0x55),
                    ))
                }
            },
            || shutdowns += 1,
            |_| {},
            || Duration::from_millis((attempts.get() as u64) * 5),
        )
        .unwrap();
        assert!(hmx_init_ok(ok[5]));
        assert_eq!(attempts.get(), 3);
        assert_eq!(shutdowns, 2);

        let clock = std::cell::Cell::new(Duration::ZERO);
        let err = retry_dsp_init_with(
            10,
            Duration::from_millis(10),
            Duration::from_millis(40),
            1,
            || {
                clock.set(clock.get() + Duration::from_millis(20));
                Err(DspInitError::TransientBusy("held at load".into()))
            },
            || {},
            |d| clock.set(clock.get() + d),
            || clock.get(),
        )
        .unwrap_err();
        assert_eq!(classify_npu_error(&err), NpuAcquireErrorKind::Busy);
    }

    #[test]
    fn rule8_unproven_busy_drops_only_on_third_separate_job() {
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, true, true, false);
        for job in 1..=3 {
            let clock = std::cell::Cell::new(Duration::ZERO);
            let err = lease
                .ensure_active_with(
                    10,
                    Duration::from_millis(10),
                    Duration::from_millis(30),
                    || {
                        clock.set(clock.get() + Duration::from_millis(20));
                        Err(DspInitError::UnprovenBusy("all memory reported free".into()))
                    },
                    || {},
                    test_vtcm_striped,
                    |d| clock.set(clock.get() + d),
                    || clock.get(),
                )
                .unwrap_err();
            if job < 3 {
                assert_eq!(classify_npu_error(&err), NpuAcquireErrorKind::Busy);
                assert!(!lease.is_dropped());
            } else {
                assert_eq!(classify_npu_error(&err), NpuAcquireErrorKind::Broken);
                assert!(lease.is_dropped());
            }
        }
    }
}
