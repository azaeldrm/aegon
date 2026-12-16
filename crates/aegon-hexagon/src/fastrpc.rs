//! Minimal zero-SDK FastRPC client (`dlopen("libcdsprpc.so")`).

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};

const RTLD_NOW: c_int = 2;
pub const CDSP_DOMAIN_ID: c_int = 3;
const DSPRPC_CONTROL_LATENCY: c_uint = 1;
const DSPRPC_CONTROL_UNSIGNED_MODULE: c_uint = 2;
const RPC_POLL_QOS: u32 = 3;
pub const RPCMEM_HEAP_ID_SYSTEM: c_int = 25;
pub const RPCMEM_DEFAULT_FLAGS: u32 = 1;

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

type FnRemoteSessionControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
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

pub struct FastRpc {
    remote_session_control: FnRemoteSessionControl,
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

impl FastRpc {
    pub fn load(dsp_dir: Option<&str>) -> Result<Self, String> {
        if let Some(dir) = dsp_dir {
            if !dir.is_empty() {
                let val = format!("{dir};/vendor/dsp/cdsp;/system/lib/rfsa/adsp");
                for key in ["ADSP_LIBRARY_PATH", "DSP_LIBRARY_PATH"] {
                    let k = CString::new(key).unwrap();
                    let v = CString::new(val.clone()).unwrap();
                    unsafe { setenv(k.as_ptr(), v.as_ptr(), 1) };
                }
            }
        }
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

        let api = unsafe {
            Self {
                remote_session_control: load_sym(handle, "remote_session_control")?,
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
            }
        };
        if let Ok(init) = unsafe { load_sym::<FnRpcmemInit>(handle, "rpcmem_init") } {
            unsafe { init() };
        }
        Ok(api)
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
        let c_uri = CString::new(uri).unwrap();
        let mut h = 0u64;
        let rc = unsafe { (self.remote_handle64_open)(c_uri.as_ptr(), &mut h) };
        if rc == 0 {
            if let Some(ctrl) = self.remote_handle64_control {
                let mut lc = RemoteRpcControlLatency {
                    enable: RPC_POLL_QOS,
                    latency: 1000,
                };
                let _ = unsafe {
                    ctrl(
                        h,
                        DSPRPC_CONTROL_LATENCY,
                        (&mut lc as *mut RemoteRpcControlLatency).cast(),
                        std::mem::size_of::<RemoteRpcControlLatency>() as u32,
                    )
                };
            }
            Ok(h)
        } else {
            Err(format!("remote_handle64_open({uri}) failed: 0x{:08x}", rc as u32))
        }
    }

    pub fn invoke(&self, handle: u64, method: u32, n_in: u32, n_out: u32, args: &mut [RemoteArg]) -> Result<(), String> {
        let sc = remote_scalars_make(method, n_in, n_out);
        let rc = unsafe { (self.remote_handle64_invoke)(handle, sc, args.as_mut_ptr()) };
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
            unsafe { alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size) }
        } else {
            unsafe { (self.rpcmem_alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size as c_int) }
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
        // flags = 0 (REMOTE_MAP_MEM_STATIC writeback cached)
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
}
