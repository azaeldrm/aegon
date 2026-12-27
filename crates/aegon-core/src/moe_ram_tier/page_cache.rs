use super::*;

#[cfg(unix)]
pub(super) mod unix_anon {
    use std::ffi::{c_int, c_void};
    use std::ptr;

    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_PRIVATE: c_int = 0x02;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const MAP_ANONYMOUS: c_int = 0x20;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const MAP_ANONYMOUS: c_int = 0x1000;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    const MADV_DONTNEED: c_int = 4;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    }

    pub fn alloc_anon(len: usize) -> Option<*mut u8> {
        if len == 0 {
            return None;
        }
        let p = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == MAP_FAILED || p.is_null() {
            None
        } else {
            Some(p as *mut u8)
        }
    }

    pub unsafe fn free_anon(ptr: *mut u8, len: usize) {
        if ptr.is_null() || len == 0 {
            return;
        }
        unsafe {
            let _ = madvise(ptr as *mut c_void, len, MADV_DONTNEED);
            let _ = munmap(ptr as *mut c_void, len);
        }
    }
}

#[cfg(not(unix))]
pub(super) mod unix_anon {
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    pub fn alloc_anon(len: usize) -> Option<*mut u8> {
        let layout = Layout::from_size_align(len, 4096).ok()?;
        let p = unsafe { alloc_zeroed(layout) };
        if p.is_null() { None } else { Some(p) }
    }

    pub unsafe fn free_anon(ptr: *mut u8, len: usize) {
        if ptr.is_null() || len == 0 {
            return;
        }
        if let Ok(layout) = Layout::from_size_align(len, 4096) {
            unsafe { dealloc(ptr, layout) };
        }
    }
}

#[cfg(unix)]
pub(super) mod unix_page_cache {
    use std::ffi::{c_int, c_void};
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use std::ptr;

    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 0x02;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    const MADV_DONTNEED: c_int = 4;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
        fn mincore(addr: *mut c_void, length: usize, vec: *mut u8) -> c_int;
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn fadvise(fd: c_int, offset: u64, len: usize, advice: c_int) {
        unsafe extern "C" {
            fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
        }
        let off = offset.min(i64::MAX as u64) as i64;
        let sz = (len as u64).min(i64::MAX as u64) as i64;
        // SAFETY: `fd` is an open read-only file descriptor; `posix_fadvise` only hints kernel cache.
        unsafe {
            let _ = posix_fadvise(fd, off, sz, advice);
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn fadvise(_fd: c_int, _offset: u64, _len: usize, _advice: c_int) {}

    pub struct PageCacheFile {
        file: File,
        mmap_ptr: *mut u8,
        map_start: u64,
        map_len: usize,
    }

    // SAFETY: `PageCacheFile` holds a read-only fd and read-only mmap address queried via `mincore`/`pread`/`fadvise`.
    unsafe impl Send for PageCacheFile {}
    // SAFETY: `PageCacheFile` performs only thread-safe read-only syscalls (`pread`, `mincore`, `posix_fadvise`).
    unsafe impl Sync for PageCacheFile {}

    impl PageCacheFile {
        pub fn open(path: &Path, min_offset: u64, max_end: u64) -> io::Result<Self> {
            let file = File::open(path)?;
            let file_len = file.metadata()?.len();
            let map_start = min_offset & !4095u64;
            let eff_end = max_end.min(file_len);
            if eff_end <= map_start {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "empty page-cache file range",
                ));
            }
            let map_len = (eff_end - map_start) as usize;
            let map_len_aligned = map_len.next_multiple_of(4096);
            fadvise(file.as_raw_fd(), 0, 0, 1);
            // SAFETY: mapping read-only file range `[map_start .. map_start + map_len_aligned]` for `mincore`.
            let p = unsafe {
                mmap(
                    ptr::null_mut(),
                    map_len_aligned,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    map_start as i64,
                )
            };
            if p == MAP_FAILED || p.is_null() {
                return Err(io::Error::last_os_error());
            }
            let mincore_ok = match super::mincore_probe_override() {
                Some(forced) => forced,
                None => {
                    let probe_len = map_len.min(4096);
                    let mut scratch = [0u8; 4096];
                    let mut done = 0usize;
                    let mut read_ok = true;
                    while done < probe_len {
                        match file.read_at(&mut scratch[done..probe_len], map_start + done as u64) {
                            Ok(0) => {
                                read_ok = false;
                                break;
                            }
                            Ok(n) => done += n,
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            Err(_) => {
                                read_ok = false;
                                break;
                            }
                        }
                    }
                    let mut probe = [0u8; 1];
                    // SAFETY: `p` is a valid page-aligned mmap of at least 4096 bytes and `probe` holds 1 byte.
                    let rc = unsafe { mincore(p, 4096, probe.as_mut_ptr()) };
                    // SAFETY: `[p .. p + 4096]` is within our read-only mapping.
                    unsafe {
                        let _ = madvise(p, 4096, MADV_DONTNEED);
                    }
                    fadvise(file.as_raw_fd(), map_start, 4096, 4);
                    read_ok && rc == 0 && (probe[0] & 1) != 0
                }
            };
            if !mincore_ok {
                // SAFETY: `p` was returned by `mmap` with length `map_len_aligned`.
                unsafe {
                    let _ = munmap(p, map_len_aligned);
                }
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "mincore does not report page-cache residency for this file",
                ));
            }
            Ok(Self {
                file,
                mmap_ptr: p as *mut u8,
                map_start,
                map_len: map_len_aligned,
            })
        }

        pub fn is_resident(&self, file_offset: u64, len: usize) -> bool {
            if len == 0 || file_offset < self.map_start {
                return false;
            }
            let rel = (file_offset - self.map_start) as usize;
            let page_rel = rel & !4095usize;
            let end_rel = rel.saturating_add(len);
            if end_rel > self.map_len {
                return false;
            }
            let span = end_rel - page_rel;
            let pages = span.div_ceil(4096);
            if pages == 0 {
                return false;
            }
            let query_len = pages * 4096;
            if page_rel.saturating_add(query_len) > self.map_len {
                return false;
            }
            let mut stack_vec = [0u8; 512];
            let mut heap_vec = Vec::new();
            let buf: &mut [u8] = if pages <= stack_vec.len() {
                &mut stack_vec[..pages]
            } else {
                heap_vec.resize(pages, 0u8);
                &mut heap_vec[..]
            };
            // SAFETY: `[mmap_ptr + page_rel .. +query_len]` lies inside the mapped range and `buf.len() == pages`.
            let rc = unsafe {
                mincore(
                    self.mmap_ptr.add(page_rel) as *mut c_void,
                    query_len,
                    buf.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return false;
            }
            let in_core = buf.iter().filter(|&&b| (b & 1) != 0).count();
            in_core.saturating_mul(10) >= pages.saturating_mul(9)
        }

        pub fn read_into(&self, file_offset: u64, dst: &mut [u8]) -> io::Result<()> {
            let mut done = 0usize;
            while done < dst.len() {
                match self.file.read_at(&mut dst[done..], file_offset + done as u64) {
                    Ok(0) => {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "unexpected EOF reading page-cache expert",
                        ));
                    }
                    Ok(n) => done += n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        }

        pub fn advise_dontneed(&self, file_offset: u64, len: usize) {
            if len == 0 || file_offset < self.map_start {
                return;
            }
            let aligned_off = file_offset & !4095u64;
            let end = file_offset.saturating_add(len as u64).next_multiple_of(4096);
            let span = (end - aligned_off) as usize;
            if aligned_off >= self.map_start {
                let rel = (aligned_off - self.map_start) as usize;
                if rel.saturating_add(span) <= self.map_len {
                    // SAFETY: `[mmap_ptr + rel .. +span]` lies within our read-only mmap.
                    unsafe {
                        let _ = madvise(
                            self.mmap_ptr.add(rel) as *mut c_void,
                            span,
                            MADV_DONTNEED,
                        );
                    }
                }
            }
            fadvise(self.file.as_raw_fd(), aligned_off, span, 4);
        }

        pub fn advise_dontneed_all(&self) {
            // SAFETY: `[mmap_ptr .. +map_len]` is our full read-only mapping.
            unsafe {
                let _ = madvise(self.mmap_ptr as *mut c_void, self.map_len, MADV_DONTNEED);
            }
            fadvise(self.file.as_raw_fd(), self.map_start, self.map_len, 4);
        }
    }

    impl Drop for PageCacheFile {
        fn drop(&mut self) {
            if !self.mmap_ptr.is_null() && self.map_len > 0 {
                // SAFETY: `mmap_ptr` was allocated by `mmap` with length `map_len`.
                unsafe {
                    let _ = munmap(self.mmap_ptr as *mut c_void, self.map_len);
                }
                self.mmap_ptr = ptr::null_mut();
                self.map_len = 0;
            }
        }
    }
}

#[cfg(not(unix))]
pub(super) mod unix_page_cache {
    use std::io;
    use std::path::Path;

    pub struct PageCacheFile;

    impl PageCacheFile {
        pub fn open(_path: &Path, _min_offset: u64, _max_end: u64) -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "page-cache RAM tier requires Unix",
            ))
        }
        pub fn is_resident(&self, _file_offset: u64, _len: usize) -> bool {
            false
        }
        pub fn read_into(&self, _file_offset: u64, _dst: &mut [u8]) -> io::Result<()> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "page-cache RAM tier requires Unix",
            ))
        }
        pub fn advise_dontneed(&self, _file_offset: u64, _len: usize) {}
        pub fn advise_dontneed_all(&self) {}
    }
}
