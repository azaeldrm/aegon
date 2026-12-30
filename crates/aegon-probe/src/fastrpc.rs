use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fmt::Write as _;
use std::sync::OnceLock;
use std::time::Instant;

static PROBE_DSP_DIR: OnceLock<Option<String>> = OnceLock::new();
const DSP_SEARCH_SUFFIX: &str = ";/vendor/dsp/cdsp;/system/lib/rfsa/adsp";

const RTLD_NOW: c_int = 2;

const CDSP_DOMAIN_ID: c_int = 3;
const DSPRPC_CONTROL_LATENCY: c_uint = 1;
const DSPRPC_GET_DSP_INFO: c_uint = 2;
const DSPRPC_CONTROL_UNSIGNED_MODULE: c_uint = 2;

const RPC_PM_QOS: u32 = 1;
const RPC_POLL_QOS: u32 = 3;

const RPCMEM_HEAP_ID_SYSTEM: c_int = 25;
const RPCMEM_DEFAULT_FLAGS: u32 = 1;

const UTIMER_HZ: f64 = 19_200_000.0;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn setenv(name: *const c_char, value: *const c_char, overwrite: c_int) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RemoteBuf {
    pv: *mut c_void,
    n_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
union RemoteArg {
    buf: RemoteBuf,
    h: u32,
    h64: u64,
}

#[repr(C)]
struct RemoteDspCapability {
    domain: u32,
    attribute_id: u32,
    capability: u32,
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

const _: () = {
    assert!(
        std::mem::size_of::<RemoteBuf>() == 2 * std::mem::size_of::<usize>(),
        "FastRPC remote_buf must be two pointer-sized words"
    );
    assert!(
        std::mem::offset_of!(RemoteBuf, pv) == 0
            && std::mem::offset_of!(RemoteBuf, n_len) == std::mem::size_of::<usize>(),
        "FastRPC remote_buf field offsets must match C ABI"
    );
    assert!(
        std::mem::size_of::<RemoteArg>() == std::mem::size_of::<RemoteBuf>(),
        "FastRPC remote_arg union size must match remote_buf"
    );
    assert!(
        std::mem::size_of::<RemoteDspCapability>() == 12,
        "FastRPC remote_dsp_capability size must be 12 bytes"
    );
    assert!(
        std::mem::size_of::<RemoteRpcControlUnsignedModule>() == 8,
        "FastRPC remote_rpc_control_unsigned_module size must be 8 bytes"
    );
    assert!(
        std::mem::size_of::<RemoteRpcControlLatency>() == 8,
        "FastRPC remote_rpc_control_latency size must be 8 bytes"
    );
};

type FnRemoteHandleControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
type FnRemoteSessionControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
type FnRemoteHandle64Open = unsafe extern "C" fn(*const c_char, *mut u64) -> c_int;
type FnRemoteHandle64Invoke = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> c_int;
type FnRemoteHandle64Close = unsafe extern "C" fn(u64) -> c_int;
type FnRemoteHandle64Control = unsafe extern "C" fn(u64, u32, *mut c_void, u32) -> c_int;
type FnRpcmemInit = unsafe extern "C" fn();
type FnRpcmemAlloc2 = unsafe extern "C" fn(c_int, u32, usize) -> *mut c_void;
type FnRpcmemAlloc = unsafe extern "C" fn(c_int, u32, c_int) -> *mut c_void;
type FnRpcmemFree = unsafe extern "C" fn(*mut c_void);

#[inline]
const fn remote_scalars_make(method: u32, n_in: u32, n_out: u32) -> u32 {
    ((method & 0x1f) << 24) | ((n_in & 0xff) << 16) | ((n_out & 0xff) << 8)
}

struct Cdsprpc {
    remote_handle_control: FnRemoteHandleControl,
    remote_session_control: FnRemoteSessionControl,
    remote_handle64_open: FnRemoteHandle64Open,
    remote_handle64_invoke: FnRemoteHandle64Invoke,
    remote_handle64_close: FnRemoteHandle64Close,
    remote_handle64_control: Option<FnRemoteHandle64Control>,
    rpcmem_init: Option<FnRpcmemInit>,
    rpcmem_alloc2: Option<FnRpcmemAlloc2>,
    rpcmem_alloc: FnRpcmemAlloc,
    rpcmem_free: FnRpcmemFree,
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let c_name = CString::new(name).unwrap();
    let ptr = unsafe { dlsym(handle, c_name.as_ptr()) };
    if ptr.is_null() {
        Err(format!("dlsym({name}) failed"))
    } else {
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }
}

impl Cdsprpc {
    fn load() -> Result<(Self, &'static str), String> {
        let candidates = ["libcdsprpc.so", "/vendor/lib64/libcdsprpc.so"];
        let mut handle = std::ptr::null_mut();
        let mut loaded_from = "";
        let mut last_err = String::new();
        for &path in &candidates {
            let c_path = CString::new(path).unwrap();
            let h = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
            if !h.is_null() {
                handle = h;
                loaded_from = path;
                break;
            }
            let err_ptr = unsafe { dlerror() };
            if !err_ptr.is_null() {
                last_err = unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned();
            }
        }
        if handle.is_null() {
            return Err(format!("dlopen(libcdsprpc.so) failed: {last_err}"));
        }

        let api = unsafe {
            Self {
                remote_handle_control: load_sym(handle, "remote_handle_control")?,
                remote_session_control: load_sym(handle, "remote_session_control")?,
                remote_handle64_open: load_sym(handle, "remote_handle64_open")?,
                remote_handle64_invoke: load_sym(handle, "remote_handle64_invoke")?,
                remote_handle64_close: load_sym(handle, "remote_handle64_close")?,
                remote_handle64_control: load_sym(handle, "remote_handle64_control").ok(),
                rpcmem_init: load_sym(handle, "rpcmem_init").ok(),
                rpcmem_alloc2: load_sym(handle, "rpcmem_alloc2").ok(),
                rpcmem_alloc: load_sym(handle, "rpcmem_alloc")?,
                rpcmem_free: load_sym(handle, "rpcmem_free")?,
            }
        };
        if let Some(init) = api.rpcmem_init {
            unsafe { init() };
        }
        Ok((api, loaded_from))
    }

    fn alloc_rpcmem(&self, size: usize) -> Result<*mut u8, String> {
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

    fn query_cap(&self, attr_id: u32) -> Result<u32, c_int> {
        let mut cap = RemoteDspCapability {
            domain: CDSP_DOMAIN_ID as u32,
            attribute_id: attr_id,
            capability: 0,
        };
        let rc = unsafe {
            (self.remote_handle_control)(
                DSPRPC_GET_DSP_INFO,
                (&mut cap as *mut RemoteDspCapability).cast(),
                std::mem::size_of::<RemoteDspCapability>() as u32,
            )
        };
        if rc == 0 { Ok(cap.capability) } else { Err(rc) }
    }
}

pub struct RpcmemBuf {
    rpc: Cdsprpc,
    loaded_from: &'static str,
    ptr: *mut u8,
    len: usize,
}

impl RpcmemBuf {
    pub fn alloc(size: usize) -> Result<Self, String> {
        let (rpc, loaded_from) = Cdsprpc::load()?;
        let ptr = rpc.alloc_rpcmem(size)?;
        Ok(Self {
            rpc,
            loaded_from,
            ptr,
            len: size,
        })
    }

    #[inline]
    pub fn loaded_from(&self) -> &'static str {
        self.loaded_from
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for RpcmemBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.rpc.rpcmem_free)(self.ptr.cast()) };
        }
    }
}

pub fn run_fastrpc_probe(dsp_dir: &str) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "=== AEGON HEXAGON CDSP PROBE ===");

    let requested = if dsp_dir.is_empty() {
        None
    } else {
        Some(dsp_dir.to_owned())
    };
    let mut initialized_now = false;
    let stored = PROBE_DSP_DIR.get_or_init(|| {
        initialized_now = true;
        if let Some(ref dir) = requested {
            let val = format!("{dir}{DSP_SEARCH_SUFFIX}");
            if let Ok(v) = CString::new(val) {
                for key in ["ADSP_LIBRARY_PATH", "DSP_LIBRARY_PATH"] {
                    let k = CString::new(key).unwrap();
                    unsafe { setenv(k.as_ptr(), v.as_ptr(), 1) };
                }
            }
        }
        requested.clone()
    });
    if initialized_now {
        if let Some(ref dir) = requested {
            let _ = writeln!(out, "ADSP_LIBRARY_PATH={dir}{DSP_SEARCH_SUFFIX}");
        }
    } else if let Some(ref req) = requested
        && stored.as_deref() != Some(req.as_str())
    {
        let _ = writeln!(
            out,
            "WARN: ignoring dsp_dir '{req}'; ADSP_LIBRARY_PATH was already initialized once as {:?}",
            stored.as_deref().unwrap_or("<unset>")
        );
    }

    let (rpc, lib_path) = match Cdsprpc::load() {
        Ok(v) => v,
        Err(e) => {
            let _ = writeln!(out, "FAIL: {e}");
            return out;
        }
    };
    let _ = writeln!(out, "Loaded FastRPC library: {lib_path}");

    let attrs: &[(u32, &str)] = &[
        (0, "DOMAIN_SUPPORT"),
        (1, "UNSIGNED_PD_SUPPORT"),
        (2, "HVX_SUPPORT_64B"),
        (3, "HVX_SUPPORT_128B"),
        (4, "VTCM_PAGE"),
        (5, "VTCM_COUNT"),
        (6, "ARCH_VER"),
        (7, "HMX_SUPPORT_DEPTH"),
        (8, "HMX_SUPPORT_SPATIAL"),
        (9, "ASYNC_FASTRPC_SUPPORT"),
        (10, "CAP_10"),
        (11, "CAP_11"),
        (12, "CAP_12"),
        (13, "CAP_13"),
        (14, "DSP_IMAGE_CONFIG"),
        (15, "CAP_15"),
        (16, "CAP_16"),
        (17, "CAP_17"),
        (18, "CAP_18"),
        (19, "CAP_19"),
        (20, "CAP_20"),
    ];
    let _ = writeln!(out, "\n--- CDSP Capabilities (DSPRPC_GET_DSP_INFO) ---");
    let mut total_vtcm_mb = 0u32;
    let mut vtcm_page = 0u32;
    let mut vtcm_cnt = 0u32;
    for &(id, name) in attrs {
        match rpc.query_cap(id) {
            Ok(v) => {
                if id == 4 {
                    vtcm_page = v;
                }
                if id == 5 {
                    vtcm_cnt = v;
                }
                if id == 6 {
                    let _ = writeln!(out, "  {name:<24} = 0x{v:x} (v{:x})", v & 0xff);
                } else {
                    let _ = writeln!(out, "  {name:<24} = {v}");
                }
            }
            Err(rc) => {
                let _ = writeln!(out, "  {name:<24} = ERR(0x{:08x})", rc as u32);
            }
        }
    }
    if vtcm_page > 0 && vtcm_cnt > 0 {
        total_vtcm_mb = (vtcm_page * vtcm_cnt) / (1024 * 1024);
        let _ = writeln!(
            out,
            "  VTCM total               = {} bytes ({total_vtcm_mb} MB)",
            vtcm_page as u64 * vtcm_cnt as u64
        );
    }

    let mut unsigned_cfg = RemoteRpcControlUnsignedModule {
        domain: CDSP_DOMAIN_ID,
        enable: 1,
    };
    let rc_u = unsafe {
        (rpc.remote_session_control)(
            DSPRPC_CONTROL_UNSIGNED_MODULE,
            (&mut unsigned_cfg as *mut RemoteRpcControlUnsignedModule).cast(),
            std::mem::size_of::<RemoteRpcControlUnsignedModule>() as u32,
        )
    };
    let _ = writeln!(
        out,
        "\n--- Unsigned PD & Module Load ---\n  remote_session_control(UNSIGNED_MODULE) rc = 0x{:08x}",
        rc_u as u32
    );

    let uris: &[(&str, u32)] = &[
        ("file:///libaegon_probe_skel.so?aegon_probe_skel_handle_invoke&_modver=1.0&_dom=cdsp", 2),
        ("file:///libaegon_probe_skel.so?aegon_probe_skel_invoke&_dom=cdsp", 0),
    ];
    let mut handle: u64 = 0;
    let mut method_base: u32 = 2;
    let mut opened = false;
    for &(uri_str, mbase) in uris {
        let uri = CString::new(uri_str).unwrap();
        let t_open = Instant::now();
        let rc_open = unsafe { (rpc.remote_handle64_open)(uri.as_ptr(), &mut handle) };
        let open_ms = t_open.elapsed().as_secs_f64() * 1e3;
        let _ = writeln!(
            out,
            "  remote_handle64_open({uri_str}) rc = 0x{:08x}, handle = 0x{handle:016x} ({open_ms:.2} ms)",
            rc_open as u32
        );
        if rc_open == 0 {
            method_base = mbase;
            opened = true;
            break;
        }
    }
    if !opened {
        let _ = writeln!(out, "FAIL: Could not open unsigned CDSP module!");
        return out;
    }

    let _ = writeln!(out, "\n--- Method 0: PING & FastRPC Latency ---");
    let magic: u32 = 0x1357_2468;
    let mut ping_out = [0u64; 4];
    let mut args = [
        RemoteArg {
            buf: RemoteBuf {
                pv: (&magic as *const u32 as *mut u32).cast(),
                n_len: 4,
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: ping_out.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(&ping_out),
            },
        },
    ];
    let sc_ping = remote_scalars_make(method_base, 1, 1);
    let rc_ping = unsafe { (rpc.remote_handle64_invoke)(handle, sc_ping, args.as_mut_ptr()) };

    let mut expected_acc = magic;
    for _ in 0..1000 {
        expected_acc = expected_acc.wrapping_mul(1664525).wrapping_add(1013904223);
    }
    let expected_word = ((magic ^ 0xAE60_1234) as u64) | ((expected_acc as u64) << 32);
    let ping_ok = rc_ping == 0 && ping_out[0] == expected_word;
    let _ = writeln!(
        out,
        "  PING rc=0x{:08x} match={ping_ok} (got=0x{:016x}, exp=0x{:016x}) upcycle={} utimer={} loop_cyc={}",
        rc_ping as u32, ping_out[0], expected_word, ping_out[1], ping_out[2], ping_out[3]
    );

    let qos_modes: &[(&str, Option<(u32, u32)>)] = &[
        ("default", None),
        ("RPC_PM_QOS(100us)", Some((RPC_PM_QOS, 100))),
        ("RPC_POLL_QOS(500us)", Some((RPC_POLL_QOS, 500))),
    ];
    for &(label, cfg) in qos_modes {
        let mut ctrl_rc_str = String::from("n/a");
        if let (Some(ctrl), Some((mode, lat))) = (rpc.remote_handle64_control, cfg) {
            let mut lc = RemoteRpcControlLatency {
                enable: mode,
                latency: lat,
            };
            let rc_ctrl = unsafe {
                ctrl(
                    handle,
                    DSPRPC_CONTROL_LATENCY,
                    (&mut lc as *mut RemoteRpcControlLatency).cast(),
                    std::mem::size_of::<RemoteRpcControlLatency>() as u32,
                )
            };
            ctrl_rc_str = format!("0x{:x}", rc_ctrl as u32);
        }
        for _ in 0..10 {
            let _ = unsafe { (rpc.remote_handle64_invoke)(handle, sc_ping, args.as_mut_ptr()) };
        }
        let iters = 200;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = unsafe { (rpc.remote_handle64_invoke)(handle, sc_ping, args.as_mut_ptr()) };
        }
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let _ = writeln!(out, "  FastRPC RTT [{label:<20}]: {avg_us:.1} us/call (ctrl_rc={ctrl_rc_str})");
    }

    let _ = writeln!(out, "\n--- Method 1: DSP Runtime Symbols & VTCM Query ---");
    let mut sym_out = [0u32; 8];
    let mut sym_args = [RemoteArg {
        buf: RemoteBuf {
            pv: sym_out.as_mut_ptr().cast(),
            n_len: std::mem::size_of_val(&sym_out),
        },
    }];
    let rc_sym = unsafe {
        (rpc.remote_handle64_invoke)(handle, remote_scalars_make(method_base + 1, 0, 1), sym_args.as_mut_ptr())
    };
    let mask = sym_out[0];
    let sym_names: &[(u32, &str)] = &[
        (0, "qurt_hvx_lock"),
        (1, "qurt_hvx_unlock"),
        (2, "qurt_hvx_get_mode"),
        (3, "qurt_sysclock_get_hw_ticks"),
        (4, "qurt_mem_pool_attach"),
        (5, "qurt_mem_region_create"),
        (6, "qurt_thread_create"),
        (7, "HAP_compute_res_attr_init"),
        (8, "HAP_compute_res_attr_set_vtcm_param"),
        (9, "HAP_compute_res_attr_set_vtcm_param_v2"),
        (10, "HAP_compute_res_attr_get_vtcm_ptr"),
        (11, "HAP_compute_res_attr_get_vtcm_ptr_v2"),
        (12, "HAP_compute_res_acquire"),
        (13, "HAP_compute_res_release"),
        (14, "HAP_compute_res_query_VTCM"),
        (15, "HAP_power_set"),
        (16, "HAP_power_get"),
        (17, "HAP_request_VTCM"),
        (18, "HAP_release_VTCM"),
        (19, "HAP_query_total_VTCM"),
        (20, "HAP_query_avail_VTCM"),
    ];
    let present: Vec<&str> = sym_names
        .iter()
        .filter(|&&(b, _)| (mask & (1u32 << b)) != 0)
        .map(|&(_, n)| n)
        .collect();
    let _ = writeln!(
        out,
        "  PROBE_SYMS rc=0x{:08x} mask=0x{mask:08x} ({} / {} symbols present)",
        rc_sym as u32,
        present.len(),
        sym_names.len()
    );
    let _ = writeln!(out, "  Present: {}", present.join(", "));
    let _ = writeln!(
        out,
        "  hvx_mode={} total_vtcm={}x{} avail_vtcm={} max_page={} num_pages={} query_rc=0x{:x}",
        sym_out[1] as i32, sym_out[2], sym_out[3], sym_out[4], sym_out[5], sym_out[6], sym_out[7]
    );

    let _ = writeln!(out, "\n--- Method 2: HVX 128B INT8 Dot4 Verification ---");
    let n_bytes: usize = 64 * 1024;
    let buf_a = unsafe { (rpc.rpcmem_alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, n_bytes as c_int) };
    let buf_b = unsafe { (rpc.rpcmem_alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, n_bytes as c_int) };
    let buf_c = unsafe { (rpc.rpcmem_alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, n_bytes as c_int) };
    if buf_a.is_null() || buf_b.is_null() || buf_c.is_null() {
        let _ = writeln!(out, "  FAIL: rpcmem_alloc returned NULL");
    } else {
        let sa = unsafe { std::slice::from_raw_parts_mut(buf_a as *mut u8, n_bytes) };
        let sb = unsafe { std::slice::from_raw_parts_mut(buf_b as *mut i8, n_bytes) };
        let sc_out = unsafe { std::slice::from_raw_parts_mut(buf_c as *mut i32, n_bytes / 4) };
        for i in 0..n_bytes {
            sa[i] = ((i.wrapping_mul(37).wrapping_add(13)) & 0xff) as u8;
            sb[i] = (((i.wrapping_mul(17).wrapping_add(5)) & 0xff) as i32 - 128) as i8;
        }
        sc_out.fill(0);
        let mut hvx_stats = [0u64; 4];
        let mut hvx_args = [
            RemoteArg { buf: RemoteBuf { pv: buf_a, n_len: n_bytes } },
            RemoteArg { buf: RemoteBuf { pv: buf_b, n_len: n_bytes } },
            RemoteArg { buf: RemoteBuf { pv: buf_c, n_len: n_bytes } },
            RemoteArg {
                buf: RemoteBuf {
                    pv: hvx_stats.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&hvx_stats),
                },
            },
        ];
        let rc_hvx = unsafe {
            (rpc.remote_handle64_invoke)(handle, remote_scalars_make(method_base + 2, 2, 2), hvx_args.as_mut_ptr())
        };
        let mut mismatches = 0usize;
        let mut first_mismatch = None;
        for lane in 0..(n_bytes / 4) {
            let base = lane * 4;
            let expected = (sa[base] as i32) * (sb[base] as i32)
                + (sa[base + 1] as i32) * (sb[base + 1] as i32)
                + (sa[base + 2] as i32) * (sb[base + 2] as i32)
                + (sa[base + 3] as i32) * (sb[base + 3] as i32);
            if sc_out[lane] != expected {
                mismatches += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some((lane, sc_out[lane], expected));
                }
            }
        }
        let us = (hvx_stats[1] as f64 / UTIMER_HZ) * 1e6;
        let est_mhz = if hvx_stats[1] > 0 {
            (hvx_stats[0] as f64 / (hvx_stats[1] as f64 / UTIMER_HZ)) / 1e6
        } else {
            0.0
        };
        let _ = writeln!(
            out,
            "  HVX_DOT4 rc=0x{:08x} lanes={} mismatches={} lock_rc={} mode={} cycles={} utimer={} ({us:.2} us, ~{est_mhz:.0} MHz)",
            rc_hvx as u32,
            n_bytes / 4,
            mismatches,
            hvx_stats[2] as i64,
            hvx_stats[3],
            hvx_stats[0],
            hvx_stats[1]
        );
        if let Some((l, got, exp)) = first_mismatch {
            let _ = writeln!(out, "  First mismatch lane {l}: got={got} exp={exp}");
        }
        unsafe {
            (rpc.rpcmem_free)(buf_a);
            (rpc.rpcmem_free)(buf_b);
            (rpc.rpcmem_free)(buf_c);
        }
    }

    let _ = writeln!(out, "\n--- Method 3: VTCM Acquisition & HVX Ceiling (Single HVX Thread) ---");
    let req_bytes: u32 = if total_vtcm_mb >= 8 {
        8 * 1024 * 1024
    } else if total_vtcm_mb > 0 {
        total_vtcm_mb * 1024 * 1024
    } else {
        8 * 1024 * 1024
    };
    let vtcm_iters: u32 = 32;
    let vtcm_params = [req_bytes, vtcm_iters];
    let mut vtcm_out = [0u64; 8];
    let mut vtcm_args = [
        RemoteArg {
            buf: RemoteBuf {
                pv: vtcm_params.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(&vtcm_params),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: vtcm_out.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(&vtcm_out),
            },
        },
    ];
    let rc_vtcm = unsafe {
        (rpc.remote_handle64_invoke)(handle, remote_scalars_make(method_base + 3, 1, 1), vtcm_args.as_mut_ptr())
    };
    let _ = writeln!(
        out,
        "  VTCM_BENCH rc=0x{:08x} status={} acquired={} bytes ({:.2} MB) vtcm_va=0x{:08x} chk=0x{:x}",
        rc_vtcm as u32,
        vtcm_out[0],
        vtcm_out[1],
        vtcm_out[1] as f64 / (1024.0 * 1024.0),
        vtcm_out[2],
        vtcm_out[3]
    );
    if rc_vtcm == 0 && vtcm_out[0] == 0 {
        let got_bytes = vtcm_out[1] as f64;
        let read_s = vtcm_out[5] as f64 / UTIMER_HZ;
        let read_gbps = (got_bytes * vtcm_iters as f64) / read_s / 1e9;
        let read_mhz = (vtcm_out[4] as f64 / read_s) / 1e6;

        let mac_vecs = (vtcm_out[1] / 128).min(512) as f64;
        let total_macs = mac_vecs * 128.0 * (vtcm_iters as f64 * 4.0);
        let mac_s = vtcm_out[7] as f64 / UTIMER_HZ;
        let mac_gops = (total_macs * 2.0) / mac_s / 1e9;
        let mac_mhz = (vtcm_out[6] as f64 / mac_s) / 1e6;
        let macs_per_cyc = total_macs / (vtcm_out[6] as f64).max(1.0);
        let _ = writeln!(
            out,
            "  VTCM Read BW (1 HVX thread): {read_gbps:.2} GB/s ({:.2} ms, ~{read_mhz:.0} MHz)",
            read_s * 1e3
        );
        let _ = writeln!(
            out,
            "  VTCM INT8 vrmpybusv (1 thr): {mac_gops:.1} GOPS ({macs_per_cyc:.1} MACs/cyc, ~{mac_mhz:.0} MHz)"
        );
    }

    let _ = writeln!(out, "\n--- Method 4: LPDDR5X Streaming Read BW from Hexagon HVX (1 Thread) ---");
    let ddr_bytes: usize = 16 * 1024 * 1024;
    let ddr_iters: u32 = 8;
    let ddr_buf = unsafe { (rpc.rpcmem_alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, ddr_bytes as c_int) };
    if ddr_buf.is_null() {
        let _ = writeln!(out, "  FAIL: rpcmem_alloc(16MB) returned NULL");
    } else {
        unsafe {
            std::ptr::write_bytes(ddr_buf as *mut u8, 0x5Au8, ddr_bytes);
        }
        let mut ddr_out = [0u64; 4];
        let mut ddr_args = [
            RemoteArg { buf: RemoteBuf { pv: ddr_buf, n_len: ddr_bytes } },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&ddr_iters as *const u32 as *mut u32).cast(),
                    n_len: 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: ddr_out.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&ddr_out),
                },
            },
        ];
        let rc_ddr = unsafe {
            (rpc.remote_handle64_invoke)(handle, remote_scalars_make(method_base + 4, 2, 1), ddr_args.as_mut_ptr())
        };
        let ddr_s = ddr_out[1] as f64 / UTIMER_HZ;
        let ddr_gbps = (ddr_out[3] as f64) / ddr_s / 1e9;
        let ddr_mhz = (ddr_out[0] as f64 / ddr_s) / 1e6;
        let _ = writeln!(
            out,
            "  DDR_BW rc=0x{:08x} read={} MB in {:.2} ms -> {ddr_gbps:.2} GB/s (~{ddr_mhz:.0} MHz, chk=0x{:x})",
            rc_ddr as u32,
            ddr_out[3] / (1024 * 1024),
            ddr_s * 1e3,
            ddr_out[2]
        );
        unsafe { (rpc.rpcmem_free)(ddr_buf) };
    }

    let _ = writeln!(out, "\n--- Method 8: Threading Probe (QuRT vs pthread_attr vs pthread NULL) ---");
    let thr_sym_names: &[(u32, &str)] = &[
        (0, "qurt_thread_create"),
        (1, "qurt_thread_join"),
        (2, "qurt_thread_exit"),
        (3, "qurt_thread_attr_init"),
        (4, "qurt_thread_attr_set_name"),
        (5, "qurt_thread_attr_set_stack_addr"),
        (6, "qurt_thread_attr_set_stack_size"),
        (7, "qurt_thread_attr_set_priority"),
        (8, "qurt_thread_get_id"),
        (9, "qurt_thread_get_priority"),
        (10, "pthread_create"),
        (11, "pthread_join"),
        (12, "pthread_attr_init"),
        (13, "pthread_attr_setstacksize"),
        (14, "pthread_attr_destroy"),
        (15, "qurt_thread_attr_get"),
    ];
    let run_thr_mode = |mode: u32| -> (c_int, [u32; 32]) {
        let mut tout = [0u32; 32];
        let mut targs = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mode as *const u32 as *mut u32).cast(),
                    n_len: 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: tout.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&tout),
                },
            },
        ];
        let rc = unsafe {
            (rpc.remote_handle64_invoke)(handle, remote_scalars_make(method_base + 8, 1, 1), targs.as_mut_ptr())
        };
        (rc, tout)
    };
    let (rc_t0, t0_out) = run_thr_mode(0);
    let present_t: Vec<&str> = thr_sym_names.iter().filter(|&&(b, _)| (t0_out[0] & (1u32 << b)) != 0).map(|&(_, n)| n).collect();
    let _ = writeln!(
        out,
        "  THR_SYMS rc=0x{:08x} mask=0x{:04x} self_tid=0x{:x} self_prio={} attr_get_rc=0x{:x} sp_sample=0x{:08x} present=[{}]",
        rc_t0 as u32, t0_out[0], t0_out[1], t0_out[2], t0_out[3], t0_out[4], present_t.join(", ")
    );
    let _ = writeln!(
        out,
        "  QURT_ATTR_DUMP[0..8]:  [0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:08x}]",
        t0_out[16], t0_out[17], t0_out[18], t0_out[19], t0_out[20], t0_out[21], t0_out[22], t0_out[23]
    );
    let _ = writeln!(
        out,
        "  QURT_ATTR_DUMP[8..16]: [0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:08x}, 0x{:08x}]",
        t0_out[24], t0_out[25], t0_out[26], t0_out[27], t0_out[28], t0_out[29], t0_out[30], t0_out[31]
    );
    let (rc_t1, t1_out) = run_thr_mode(1);
    let _ = writeln!(
        out,
        "  QURT_THREADS(3W) rc=0x{:08x} st=0x{:x} created={} joined={} hvx_ok={} rcs=[0x{:x},0x{:x},0x{:x}] jrcs=[0x{:x},0x{:x},0x{:x}] chks=[0x{:x},0x{:x},0x{:x}]",
        rc_t1 as u32, t1_out[0], t1_out[7], t1_out[8], t1_out[9],
        t1_out[1], t1_out[2], t1_out[3], t1_out[4], t1_out[5], t1_out[6],
        t1_out[10], t1_out[11], t1_out[12]
    );

    let _ = writeln!(out, "\n--- Method 7: UDMA 1D & 2D Probe (dmstart/dmpoll) ---");
    let mut udma_out = [0u32; 16];
    let mut udma_args = [RemoteArg {
        buf: RemoteBuf {
            pv: udma_out.as_mut_ptr().cast(),
            n_len: std::mem::size_of_val(&udma_out),
        },
    }];
    let rc_udma = unsafe {
        (rpc.remote_handle64_invoke)(handle, remote_scalars_make(method_base + 7, 0, 1), udma_args.as_mut_ptr())
    };
    let _ = writeln!(
        out,
        "  UDMA rc=0x{:08x} status={} | 1D(4KB): dm0=0x{:08x} timeout={} mismatch={} ticks={} | 2D(256x8): dm0=0x{:08x} timeout={} mismatch={} ticks={}",
        rc_udma as u32, udma_out[0],
        udma_out[1], udma_out[2], udma_out[3], udma_out[4],
        udma_out[5], udma_out[6], udma_out[7], udma_out[8]
    );

    let _ = writeln!(out, "\n--- Method 6: HMX Unsigned-PD Runtime & Power Probe ---");
    let mut hmx_out = [0u32; 32];
    let mut hmx_args = [RemoteArg {
        buf: RemoteBuf {
            pv: hmx_out.as_mut_ptr().cast(),
            n_len: std::mem::size_of_val(&hmx_out),
        },
    }];
    let rc_hmx = unsafe {
        (rpc.remote_handle64_invoke)(handle, remote_scalars_make(method_base + 6, 0, 1), hmx_args.as_mut_ptr())
    };
    let hmx_names: &[(u32, &str)] = &[
        (0, "qurt_hmx_lock"),
        (1, "qurt_hmx_unlock"),
        (2, "qurt_hmx_assign"),
        (3, "qurt_hmx_release"),
        (4, "qurt_hmx_get_mode"),
        (5, "qurt_hmx_context_size"),
        (6, "qurt_sysenv_get_hmx_info"),
        (7, "HAP_compute_res_attr_set_hmx_param"),
        (8, "HAP_compute_res_hmx_lock"),
        (9, "HAP_compute_res_hmx_unlock"),
        (10, "HAP_compute_res_hmx_lock2"),
        (11, "HAP_compute_res_hmx_unlock2"),
        (12, "dlsym"),
    ];
    let present_w: Vec<&str> = hmx_names.iter().filter(|&&(b, _)| (hmx_out[0] & (1u32 << b)) != 0).map(|&(_, n)| n).collect();
    let present_d: Vec<&str> = hmx_names.iter().filter(|&&(b, _)| b < 12 && (hmx_out[1] & (1u32 << b)) != 0).map(|&(_, n)| n).collect();
    let _ = writeln!(out, "  PROBE_HMX rc=0x{:08x} weak_mask=0x{:08x} dlsym_mask=0x{:08x}", rc_hmx as u32, hmx_out[0], hmx_out[1]);
    let _ = writeln!(out, "  Weak present:  {}", if present_w.is_empty() { "(none)".to_string() } else { present_w.join(", ") });
    let _ = writeln!(out, "  dlsym present: {}", if present_d.is_empty() { "(none)".to_string() } else { present_d.join(", ") });
    let _ = writeln!(
        out,
        "  HAP_power_set(type=13): 0x{:x}",
        hmx_out[7]
    );
    let _ = writeln!(
        out,
        "  qurt_hmx: mode=0x{:x}",
        hmx_out[13]
    );
    let cr_names: &[(u32, &str)] = &[
        (0, "compute_resource_attr_init"),
        (1, "compute_resource_attr_init_v2"),
        (2, "compute_resource_attr_set_hmx_param"),
        (3, "compute_resource_acquire"),
        (4, "compute_resource_release"),
        (5, "compute_resource_hmx_lock"),
        (6, "compute_resource_hmx_unlock"),
    ];
    let present_cr_w: Vec<&str> = cr_names.iter().filter(|&&(b, _)| (hmx_out[16] & (1u32 << b)) != 0).map(|&(_, n)| n).collect();
    let present_cr_d: Vec<&str> = cr_names.iter().filter(|&&(b, _)| (hmx_out[16] & (1u32 << (b + 8))) != 0).map(|&(_, n)| n).collect();
    let _ = writeln!(
        out,
        "  compute_resource mask=0x{:04x} weak=[{}] dlsym=[{}]",
        hmx_out[16],
        if present_cr_w.is_empty() { "(none)".to_string() } else { present_cr_w.join(", ") },
        if present_cr_d.is_empty() { "(none)".to_string() } else { present_cr_d.join(", ") }
    );
    let _ = writeln!(
        out,
        "  compute_resource flow: pwr13=0x{:x} init=0x{:x} set_hmx=0x{:x} acq_ctx=0x{:x} lock=0x{:x} unlock=0x{:x} rel=0x{:x}",
        hmx_out[17], hmx_out[18], hmx_out[19], hmx_out[20], hmx_out[21], hmx_out[22], hmx_out[23]
    );

    {
        let _ = writeln!(out, "\n--- Method 5: Multi-Threaded HVX Ceilings (1, 2, 4 HVX Contexts) ---");
        let mt_ddr_bytes: usize = 32 * 1024 * 1024;
        let mt_buf = unsafe { (rpc.rpcmem_alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, mt_ddr_bytes as c_int) };
        if mt_buf.is_null() {
            let _ = writeln!(out, "  FAIL: rpcmem_alloc(32MB) returned NULL");
        } else {
            unsafe { std::ptr::write_bytes(mt_buf as *mut u8, 0x3Cu8, mt_ddr_bytes) };
            let cases: &[(u32, &str, u32, bool)] = &[
                (0, "VTCM Read BW", 64, false),
                (1, "VTCM INT8 vrmpybusv", 2048, true),
                (2, "DDR 32MB Read (plain)", 6, false),
                (3, "DDR 32MB Read (l2fetch)", 6, false),
            ];
            for &(mode, label, iters, is_mac) in cases {
                for &nt in &[1u32, 2u32, 4u32] {
                    let params = [mode, nt, iters, req_bytes];
                    let mut mt_out = [0u64; 8];
                    let mut mt_args = [
                        RemoteArg { buf: RemoteBuf { pv: mt_buf, n_len: mt_ddr_bytes } },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: params.as_ptr() as *mut c_void,
                                n_len: std::mem::size_of_val(&params),
                            },
                        },
                        RemoteArg {
                            buf: RemoteBuf {
                                pv: mt_out.as_mut_ptr().cast(),
                                n_len: std::mem::size_of_val(&mt_out),
                            },
                        },
                    ];
                    let rc_mt = unsafe {
                        (rpc.remote_handle64_invoke)(handle, remote_scalars_make(method_base + 5, 2, 1), mt_args.as_mut_ptr())
                    };
                    if rc_mt != 0 || mt_out[0] != 0 {
                        let _ = writeln!(
                            out,
                            "  {label:<24} [{nt}T]: rc=0x{:08x} status={} thr_backend={}",
                            rc_mt as u32, mt_out[0], mt_out[5]
                        );
                        continue;
                    }
                    let dt = mt_out[2] as f64 / UTIMER_HZ;
                    let mhz = (mt_out[1] as f64 / dt) / 1e6;
                    if is_mac {
                        let gops = (mt_out[3] as f64 * 2.0) / dt / 1e9;
                        let macs_cyc = mt_out[3] as f64 / (mt_out[1] as f64).max(1.0);
                        let _ = writeln!(
                            out,
                            "  {label:<24} [{nt}T]: {gops:7.1} GOPS ({macs_cyc:5.1} MACs/cyc, locks={}/{nt}, {:.2} ms, ~{mhz:.0} MHz, backend={})",
                            mt_out[6],
                            dt * 1e3,
                            mt_out[5]
                        );
                    } else {
                        let gbps = (mt_out[3] as f64) / dt / 1e9;
                        let _ = writeln!(
                            out,
                            "  {label:<24} [{nt}T]: {gbps:7.2} GB/s (locks={}/{nt}, {:.2} ms, ~{mhz:.0} MHz, backend={})",
                            mt_out[6],
                            dt * 1e3,
                            mt_out[5]
                        );
                    }
                }
            }
            unsafe { (rpc.rpcmem_free)(mt_buf) };
        }
    }

    if std::env::var("AEGON_PROBE_PTHREAD_NULL").is_ok_and(|v| v == "1") {
        let (rc_t3, t3_out) = run_thr_mode(3);
        let _ = writeln!(
            out,
            "  PTHREAD_NULL(1W) rc=0x{:08x} st=0x{:x} created={} joined={} hvx_ok={} rc0=0x{:x} jrc0=0x{:x}",
            rc_t3 as u32, t3_out[0], t3_out[7], t3_out[8], t3_out[9], t3_out[1], t3_out[4]
        );
    }

    let rc_close = unsafe { (rpc.remote_handle64_close)(handle) };
    let _ = writeln!(out, "\n  remote_handle64_close rc = 0x{:08x}", rc_close as u32);
    out
}
