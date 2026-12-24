pub mod cpu_probe;
pub mod fastrpc;
pub mod io_probe;
pub mod vulkan_probe;

use std::ffi::{CStr, CString, c_char, c_void};

pub fn run_all_probes(dsp_dir: &str) -> String {
    let mut report = String::new();
    report.push_str(&fastrpc::run_fastrpc_probe(dsp_dir));
    report.push_str(&vulkan_probe::run_vulkan_probe());
    report.push_str(&cpu_probe::run_cpu_probe());
    report
}

// Minimal hand-written JNI bridge (zero external crates) for Android APK sandbox test.
#[repr(C)]
pub struct JNINativeInterface {
    _reserved: [*const c_void; 4],
    _pad1: [*const c_void; 163],
    // Index 167 = NewStringUTF, Index 169 = GetStringUTFChars, Index 170 = ReleaseStringUTFChars
    new_string_utf: unsafe extern "C" fn(*mut *const JNINativeInterface, *const c_char) -> *mut c_void,
    _pad2: *const c_void,
    get_string_utf_chars: unsafe extern "C" fn(*mut *const JNINativeInterface, *mut c_void, *mut u8) -> *const c_char,
    release_string_utf_chars: unsafe extern "C" fn(*mut *const JNINativeInterface, *mut c_void, *const c_char),
}

const _: () = {
    let ptr_sz = std::mem::size_of::<*const c_void>();
    assert!(
        std::mem::offset_of!(JNINativeInterface, new_string_utf) == 167 * ptr_sz,
        "JNINativeInterface.new_string_utf must sit at JNI vtable index 167"
    );
    assert!(
        std::mem::offset_of!(JNINativeInterface, get_string_utf_chars) == 169 * ptr_sz,
        "JNINativeInterface.get_string_utf_chars must sit at JNI vtable index 169"
    );
    assert!(
        std::mem::offset_of!(JNINativeInterface, release_string_utf_chars) == 170 * ptr_sz,
        "JNINativeInterface.release_string_utf_chars must sit at JNI vtable index 170"
    );
};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn Java_dev_aegon_probe_ProbeActivity_nativeRunProbe(
    env: *mut *const JNINativeInterface,
    _thiz: *mut c_void,
    j_dsp_dir: *mut c_void,
) -> *mut c_void {
    let vtable = unsafe { &**env };
    let dsp_dir = if j_dsp_dir.is_null() {
        String::new()
    } else {
        let cstr_ptr = unsafe { (vtable.get_string_utf_chars)(env, j_dsp_dir, std::ptr::null_mut()) };
        let s = unsafe { CStr::from_ptr(cstr_ptr) }.to_string_lossy().into_owned();
        unsafe { (vtable.release_string_utf_chars)(env, j_dsp_dir, cstr_ptr) };
        s
    };

    let report = run_all_probes(&dsp_dir);
    let c_report = CString::new(report.replace('\0', " ")).unwrap_or_else(|_| CString::new("err").unwrap());
    unsafe { (vtable.new_string_utf)(env, c_report.as_ptr()) }
}
