//! `aegon_pack_file*`.

use super::*;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_pack_file(
    input_gguf_path: *const c_char,
    output_aegon_path: *const c_char,
    profile: c_int,
    cb: AegonPackProgressCb,
    user_data: *mut c_void,
) -> AegonStatus {
    ffi_status_guard("aegon_pack_file", AegonStatus::ErrFormat, || unsafe {
        aegon_pack_file_with_vision(
            input_gguf_path,
            std::ptr::null(),
            output_aegon_path,
            profile,
            cb,
            user_data,
        )
    })
}

unsafe fn path_arg(p: *const c_char) -> std::path::PathBuf {
    let c = unsafe { CStr::from_ptr(p) };
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Path::new(std::ffi::OsStr::from_bytes(c.to_bytes())).to_path_buf()
    }
    #[cfg(not(unix))]
    {
        Path::new(c.to_string_lossy().as_ref()).to_path_buf()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_pack_file_with_vision(
    input_gguf_path: *const c_char,
    vision_gguf_path: *const c_char,
    output_aegon_path: *const c_char,
    profile: c_int,
    cb: AegonPackProgressCb,
    user_data: *mut c_void,
) -> AegonStatus {
    ffi_status_guard("aegon_pack_file_with_vision", AegonStatus::ErrFormat, || {
        let profile = match AegonPackProfile::try_from(profile) {
            Ok(p) => p,
            Err(()) => {
                set_last_error(format!("invalid pack profile enum value: {profile}"));
                return AegonStatus::ErrInvalidArg;
            }
        };
        if input_gguf_path.is_null() || output_aegon_path.is_null() {
            set_last_error("null path argument to aegon_pack_file");
            return AegonStatus::ErrInvalidArg;
        }
        let in_path = unsafe { path_arg(input_gguf_path) };
        let out_path = unsafe { path_arg(output_aegon_path) };
        let vision_path =
            (!vision_gguf_path.is_null()).then(|| unsafe { path_arg(vision_gguf_path) });
        if [Some(&in_path), Some(&out_path), vision_path.as_ref()]
            .into_iter()
            .flatten()
            .any(|p| p.as_os_str().is_empty())
        {
            set_last_error("empty path argument to aegon_pack_file");
            return AegonStatus::ErrInvalidArg;
        }

        let opts = PackOptions::new(PackProfile::from(profile));
        let mut progress_cb = |p: PackProgress| -> bool {
            let Some(f) = cb else {
                return true;
            };
            let clean = p.stage.replace('\0', " ");
            let c_stage = CString::new(clean).ok();
            let stage_ptr = c_stage.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
            let rc = unsafe { f(p.fraction, stage_ptr, user_data) };
            rc == 0
        };

        match pack_file_with_vision(
            &in_path,
            vision_path.as_deref(),
            &out_path,
            &opts,
            &mut progress_cb,
        ) {
            Ok(_summary) => AegonStatus::Ok,
            Err(err) => {
                set_last_error(err.to_string());
                match err {
                    PackError::Cancelled => AegonStatus::ErrCancelled,
                    PackError::InvalidArg(_) => AegonStatus::ErrInvalidArg,
                    PackError::Io(_) => AegonStatus::ErrIo,
                    PackError::Format(_) => AegonStatus::ErrFormat,
                }
            }
        }
    })
}
