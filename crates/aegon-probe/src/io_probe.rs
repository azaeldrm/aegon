//! Standalone Android / Linux storage & direct-I/O capability probe.
//!
//! Checks in a few seconds:
//! 1. Legacy Linux AIO (`io_setup` / `io_destroy`, raw syscalls — tests seccomp allowlist on Android)
//! 2. `/sys/block/sda/queue/nr_hw_queues` (plus other `sd*`/`nvme*`/`mmcblk*`/`dm-*` and the block
//!    device backing the target file)
//! 3. `statx(STATX_DIOALIGN)` (raw syscall — prints `dio_mem_align` / `dio_offset_align`)
//! 4. `O_DIRECT` `pread` of an aligned file range into:
//!    (a) a 4 KiB-aligned heap buffer
//!    (b) an `rpcmem` buffer via `libcdsprpc.so` (reusing `crate::fastrpc::RpcmemBuf`)
//!    (c) a mapped Vulkan `HOST_VISIBLE` buffer (reusing `crate::vulkan_probe::VkMappedHostBuf`)

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::{CString, c_int, c_long, c_void};
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{Error as IoError, Write as _};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

const AT_FDCWD: c_int = -100;
const STATX_BASIC_STATS: u32 = 0x0000_07ff;
const STATX_DIOALIGN: u32 = 0x0000_2000;
const POSIX_FADV_DONTNEED: c_int = 4;

#[cfg(target_arch = "aarch64")]
const O_DIRECT: c_int = 0o200000;
#[cfg(not(target_arch = "aarch64"))]
const O_DIRECT: c_int = 0o040000;

#[cfg(target_arch = "x86_64")]
const SYS_IO_SETUP: c_long = 206;
#[cfg(target_arch = "x86_64")]
const SYS_IO_DESTROY: c_long = 207;
#[cfg(target_arch = "x86_64")]
const SYS_STATX: c_long = 332;

#[cfg(target_arch = "aarch64")]
const SYS_IO_SETUP: c_long = 0;
#[cfg(target_arch = "aarch64")]
const SYS_IO_DESTROY: c_long = 1;
#[cfg(target_arch = "aarch64")]
const SYS_STATX: c_long = 291;

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;
    fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StatxTimestamp {
    tv_sec: i64,
    tv_nsec: u32,
    __reserved: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Statx {
    stx_mask: u32,
    stx_blksize: u32,
    stx_attributes: u64,
    stx_nlink: u32,
    stx_uid: u32,
    stx_gid: u32,
    stx_mode: u16,
    __spare0: [u16; 1],
    stx_ino: u64,
    stx_size: u64,
    stx_blocks: u64,
    stx_attributes_mask: u64,
    stx_atime: StatxTimestamp,
    stx_btime: StatxTimestamp,
    stx_ctime: StatxTimestamp,
    stx_mtime: StatxTimestamp,
    stx_rdev_major: u32,
    stx_rdev_minor: u32,
    stx_dev_major: u32,
    stx_dev_minor: u32,
    stx_mnt_id: u64,
    stx_dio_mem_align: u32,
    stx_dio_offset_align: u32,
    stx_subvol: u64,
    stx_atomic_write_unit_min: u32,
    stx_atomic_write_unit_max: u32,
    stx_atomic_write_segments_max: u32,
    stx_dio_read_offset_align: u32,
    stx_atomic_write_unit_max_opt: u32,
    __spare2: [u32; 1],
    __spare3: [u64; 8],
}

const _: () = {
    assert!(std::mem::size_of::<Statx>() == 256, "Linux struct statx must be 256 bytes");
    assert!(std::mem::offset_of!(Statx, stx_mask) == 0, "struct statx.stx_mask offset must be 0");
    assert!(std::mem::offset_of!(Statx, stx_dev_major) == 136, "struct statx.stx_dev_major offset must be 136");
    assert!(std::mem::offset_of!(Statx, stx_dev_minor) == 140, "struct statx.stx_dev_minor offset must be 140");
    assert!(std::mem::offset_of!(Statx, stx_dio_mem_align) == 152, "struct statx.stx_dio_mem_align offset must be 152");
    assert!(std::mem::offset_of!(Statx, stx_dio_offset_align) == 156, "struct statx.stx_dio_offset_align offset must be 156");
    assert!(std::mem::offset_of!(Statx, stx_dio_read_offset_align) == 180, "struct statx.stx_dio_read_offset_align offset must be 180");
};

/// Configuration for [`run_io_probe`].
#[derive(Debug, Clone)]
pub struct IoProbeConfig {
    /// Target file to probe. When `None`, a temporary 4 MiB file is created and removed automatically.
    pub file: Option<PathBuf>,
    /// Byte offset to read (must be 4 KiB-aligned for `O_DIRECT`).
    pub offset: u64,
    /// Byte length to read per iteration (must be a 4 KiB multiple for `O_DIRECT`).
    pub len: usize,
    /// Number of timed `O_DIRECT` `pread` iterations per buffer type.
    pub iters: usize,
    /// Skip the Vulkan `HOST_VISIBLE` buffer test if true.
    pub skip_vulkan: bool,
}

impl Default for IoProbeConfig {
    fn default() -> Self {
        Self {
            file: None,
            offset: 0,
            len: 1024 * 1024, // 1 MiB (close to one MoE expert)
            iters: 16,
            skip_vulkan: false,
        }
    }
}

fn fmt_os_err(err: &IoError) -> String {
    match err.raw_os_error() {
        Some(code) => format!("errno={code} ({err})"),
        None => format!("{err}"),
    }
}

fn probe_aio_syscalls(out: &mut String) {
    let _ = writeln!(out, "\n[1] Legacy Linux AIO (io_setup / io_destroy)");
    let mut ctx: usize = 0;
    let rc_setup = unsafe { syscall(SYS_IO_SETUP, 8u32 as c_long, (&mut ctx as *mut usize) as c_long) };
    if rc_setup != 0 {
        let err = IoError::last_os_error();
        let _ = writeln!(out, "  io_setup(8): FAIL {}", fmt_os_err(&err));
        return;
    }
    let _ = writeln!(out, "  io_setup(8): OK (ctx=0x{ctx:x})");
    let rc_destroy = unsafe { syscall(SYS_IO_DESTROY, ctx as c_long) };
    if rc_destroy != 0 {
        let err = IoError::last_os_error();
        let _ = writeln!(out, "  io_destroy(0x{ctx:x}): FAIL {}", fmt_os_err(&err));
    } else {
        let _ = writeln!(out, "  io_destroy: OK");
    }
}

fn call_statx(path: &Path) -> Result<Statx, IoError> {
    let c_path = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| IoError::from_raw_os_error(22))?;
    let mut stx: Statx = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        syscall(
            SYS_STATX,
            AT_FDCWD as c_long,
            c_path.as_ptr() as c_long,
            0 as c_long,
            (STATX_BASIC_STATS | STATX_DIOALIGN) as c_long,
            (&mut stx as *mut Statx) as c_long,
        )
    };
    if rc == 0 {
        Ok(stx)
    } else {
        Err(IoError::last_os_error())
    }
}

fn read_sysfs_trimmed(path: &Path) -> Result<String, IoError> {
    std::fs::read_to_string(path).map(|s| s.trim().to_string())
}

fn count_mq_queues(queue_dir: &Path) -> Result<usize, IoError> {
    let mq_dir = queue_dir
        .parent()
        .map(|p| p.join("mq"))
        .unwrap_or_else(|| PathBuf::from("/nonexistent"));
    let rd = std::fs::read_dir(&mq_dir)?;
    let count = rd
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_str()
                .map(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                .unwrap_or(false)
        })
        .count();
    Ok(count)
}

fn print_block_queue_info(out: &mut String, label: &str, queue_dir: &Path) {
    let nr_hw = read_sysfs_trimmed(&queue_dir.join("nr_hw_queues"));
    let mq_cnt = count_mq_queues(queue_dir).map(|n| n.to_string());
    let lbs = read_sysfs_trimmed(&queue_dir.join("logical_block_size"));
    let pbs = read_sysfs_trimmed(&queue_dir.join("physical_block_size"));
    let max_kb = read_sysfs_trimmed(&queue_dir.join("max_sectors_kb"));
    let sched = read_sysfs_trimmed(&queue_dir.join("scheduler"));
    let fmt_r = |r: Result<String, IoError>| match r {
        Ok(v) => v,
        Err(e) => format!("ERR({})", fmt_os_err(&e)),
    };
    let _ = writeln!(
        out,
        "  {label}: nr_hw_queues={} mq_queues={} logical_bs={} physical_bs={} max_sectors_kb={} scheduler={}",
        fmt_r(nr_hw),
        fmt_r(mq_cnt),
        fmt_r(lbs),
        fmt_r(pbs),
        fmt_r(max_kb),
        fmt_r(sched)
    );
}

fn probe_block_queues(out: &mut String, target_path: &Path, stx: Option<&Statx>) {
    let _ = writeln!(out, "\n[2] Block device hardware queues (/sys/block/*/queue/nr_hw_queues)");

    // Always report /sys/block/sda explicitly (the primary UFS LUN on Snapdragon/S24 Ultra)
    let sda_q = Path::new("/sys/block/sda/queue");
    if sda_q.exists() {
        print_block_queue_info(out, "/sys/block/sda", sda_q);
    } else {
        let _ = writeln!(out, "  /sys/block/sda: not present");
    }

    // Scan /sys/block for sd*, nvme*, mmcblk*, dm-*, ufs*
    match std::fs::read_dir("/sys/block") {
        Ok(rd) => {
            let mut names: Vec<String> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| {
                    n != "sda"
                        && (n.starts_with("sd")
                            || n.starts_with("nvme")
                            || n.starts_with("mmcblk")
                            || n.starts_with("dm-")
                            || n.starts_with("ufs"))
                })
                .collect();
            names.sort();
            for name in names.iter().take(16) {
                let q = PathBuf::from("/sys/block").join(name).join("queue");
                print_block_queue_info(out, &format!("/sys/block/{name}"), &q);
            }
            if names.len() > 16 {
                let _ = writeln!(out, "  ... ({} more block devices omitted)", names.len() - 16);
            }
        }
        Err(e) => {
            let _ = writeln!(out, "  readdir(/sys/block): FAIL {}", fmt_os_err(&e));
        }
    }

    // Trace the block device backing `target_path`
    if let Some(s) = stx {
        let dev_id = format!("{}:{}", s.stx_dev_major, s.stx_dev_minor);
        let _ = writeln!(out, "  target_file: {} (dev={dev_id})", target_path.display());

        if let Ok(mi) = std::fs::read_to_string("/proc/self/mountinfo") {
            let canon = std::fs::canonicalize(target_path).unwrap_or_else(|_| target_path.to_path_buf());
            let canon_str = canon.to_string_lossy();
            let mut best: Option<(usize, &str, &str, &str)> = None;
            let mut fallback: Option<(&str, &str, &str)> = None;
            for line in mi.lines() {
                let fields: Vec<&str> = line.split_whitespace().collect();
                if fields.get(2).copied() == Some(dev_id.as_str())
                    && let Some(sep) = fields.iter().position(|&f| f == "-")
                {
                    let mnt = fields.get(4).copied().unwrap_or("?");
                    let fstype = fields.get(sep + 1).copied().unwrap_or("?");
                    let src = fields.get(sep + 2).copied().unwrap_or("?");
                    if fallback.is_none() {
                        fallback = Some((mnt, fstype, src));
                    }
                    if canon_str.starts_with(mnt)
                        && best.map(|(l, _, _, _)| mnt.len() > l).unwrap_or(true)
                    {
                        best = Some((mnt.len(), mnt, fstype, src));
                    }
                }
            }
            if let Some((_, mnt, fstype, src)) = best {
                let _ = writeln!(out, "  mountinfo: mount={mnt} fstype={fstype} source={src}");
            } else if let Some((mnt, fstype, src)) = fallback {
                let _ = writeln!(out, "  mountinfo: mount={mnt} fstype={fstype} source={src}");
            }
        }

        let dev_link = PathBuf::from(format!("/sys/dev/block/{dev_id}"));
        match std::fs::canonicalize(&dev_link) {
            Ok(sys_dev) => {
                let _ = writeln!(out, "  sysfs_dev: {}", sys_dev.display());
                // Direct queue (whole disk / dm-*) or parent queue (partition)
                let direct_q = sys_dev.join("queue");
                if direct_q.exists() {
                    print_block_queue_info(out, "  target_dev", &direct_q);
                } else if let Some(parent) = sys_dev.parent() {
                    let pq = parent.join("queue");
                    if pq.exists() {
                        let pname = parent
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| "parent".into());
                        print_block_queue_info(out, &format!("  target_parent({pname})"), &pq);
                    }
                }
                // If backed by dm-*, also inspect slaves (e.g. dm-default-key -> sda38 -> sda)
                let slaves_dir = sys_dev.join("slaves");
                if let Ok(slaves) = std::fs::read_dir(&slaves_dir) {
                    for sl in slaves.flatten() {
                        let sname = sl.file_name().to_string_lossy().into_owned();
                        let spath = std::fs::canonicalize(sl.path()).unwrap_or_else(|_| sl.path());
                        if spath.join("queue").exists() {
                            print_block_queue_info(out, &format!("  slave({sname})"), &spath.join("queue"));
                        } else if let Some(p) = spath.parent()
                            && p.join("queue").exists()
                        {
                            let pname = p
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_else(|| sname.clone());
                            print_block_queue_info(
                                out,
                                &format!("  slave({sname})->parent({pname})"),
                                &p.join("queue"),
                            );
                        }
                    }
                }
            }
            Err(e) => {
                let _ = writeln!(
                    out,
                    "  sysfs_dev({}): FAIL {}",
                    dev_link.display(),
                    fmt_os_err(&e)
                );
            }
        }
    }
}

fn pread_exact_raw(fd: c_int, offset: u64, dst: &mut [u8]) -> Result<(), IoError> {
    let mut done = 0usize;
    while done < dst.len() {
        let rc = unsafe {
            pread(
                fd,
                dst.as_mut_ptr().add(done).cast(),
                dst.len() - done,
                (offset + done as u64) as i64,
            )
        };
        if rc < 0 {
            let err = IoError::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            return Err(IoError::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF in pread",
            ));
        }
        done += rc as usize;
    }
    Ok(())
}

struct DirectBenchSpec<'a> {
    direct_fd: c_int,
    buf_fd: c_int,
    offset: u64,
    iters: usize,
    ref_bytes: &'a [u8],
}

fn bench_odirect_into(out: &mut String, label: &str, spec: &DirectBenchSpec<'_>, dst: &mut [u8]) {
    let ptr = dst.as_ptr() as usize;
    let align_mod = ptr % 4096;
    let mut times_ms = Vec::with_capacity(spec.iters);

    for _ in 0..spec.iters {
        dst.fill(0x5A);
        unsafe {
            let _ = posix_fadvise(
                spec.buf_fd,
                spec.offset as i64,
                dst.len() as i64,
                POSIX_FADV_DONTNEED,
            );
        }
        let t0 = Instant::now();
        if let Err(e) = pread_exact_raw(spec.direct_fd, spec.offset, dst) {
            let _ = writeln!(
                out,
                "  {label}: FAIL {} (ptr=0x{ptr:x}, ptr%4096={align_mod}, off={}, len={})",
                fmt_os_err(&e),
                spec.offset,
                dst.len()
            );
            return;
        }
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    let matched = dst == spec.ref_bytes;
    times_ms.sort_by(f64::total_cmp);
    let p50_ms = times_ms[times_ms.len() / 2];
    let total_s: f64 = times_ms.iter().sum::<f64>() / 1e3;
    let mb_s = if total_s > 0.0 {
        (spec.iters * dst.len()) as f64 / total_s / (1024.0 * 1024.0)
    } else {
        0.0
    };
    let p50_mb_s = if p50_ms > 0.0 {
        (dst.len() as f64) / (p50_ms / 1e3) / (1024.0 * 1024.0)
    } else {
        0.0
    };
    let _ = writeln!(
        out,
        "  {label}: OK (ptr=0x{ptr:x}, ptr%4096={align_mod}, iters={}, p50={p50_ms:.3} ms, avg={mb_s:.1} MiB/s, p50_bw={p50_mb_s:.1} MiB/s, verify={})",
        spec.iters,
        if matched { "match" } else { "MISMATCH" }
    );
}

struct AlignedHeapBuf {
    ptr: *mut u8,
    layout: Layout,
}

impl AlignedHeapBuf {
    fn new(len: usize) -> Result<Self, String> {
        let layout = Layout::from_size_align(len, 4096).map_err(|e| e.to_string())?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(format!("alloc_zeroed({len}, 4096) returned NULL"));
        }
        Ok(Self { ptr, layout })
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedHeapBuf {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

struct TempProbeFile(PathBuf);

impl TempProbeFile {
    fn create(size: usize) -> Result<Self, IoError> {
        let path = std::env::temp_dir().join(format!(
            "aegon_io_probe_{}.bin",
            std::process::id()
        ));
        let mut f = File::create(&path)?;
        let mut chunk = vec![0u8; 64 * 1024];
        let mut written = 0usize;
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        while written < size {
            let take = chunk.len().min(size - written);
            for b in &mut chunk[..take] {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *b = (x >> 24) as u8;
            }
            f.write_all(&chunk[..take])?;
            written += take;
        }
        f.sync_all()?;
        Ok(Self(path))
    }
}

impl Drop for TempProbeFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Run the full storage / `O_DIRECT` / AIO / `statx` capability probe and return a formatted report.
pub fn run_io_probe(cfg: &IoProbeConfig) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "=== AEGON STORAGE & O_DIRECT PROBE ===");

    // Prepare target file (existing or auto-generated temp file)
    let temp_guard: Option<TempProbeFile>;
    let target_path: PathBuf = match &cfg.file {
        Some(p) => {
            temp_guard = None;
            p.clone()
        }
        None => {
            let min_size = ((cfg.offset as usize).saturating_add(cfg.len)).max(4 * 1024 * 1024);
            let aligned_size = (min_size + 4095) & !4095;
            match TempProbeFile::create(aligned_size) {
                Ok(t) => {
                    let p = t.0.clone();
                    temp_guard = Some(t);
                    p
                }
                Err(e) => {
                    let _ = writeln!(out, "  FAIL: create temp probe file: {}", fmt_os_err(&e));
                    return out;
                }
            }
        }
    };
    let _keep_alive = &temp_guard;

    // 1. Legacy AIO syscalls
    probe_aio_syscalls(&mut out);

    // 3 (query statx early so we can also use stx_dev_major:minor in section 2)
    let stx_res = call_statx(&target_path);

    // 2. Block device hardware queues
    probe_block_queues(&mut out, &target_path, stx_res.as_ref().ok());

    // 3. statx(STATX_DIOALIGN)
    let _ = writeln!(out, "\n[3] statx(STATX_DIOALIGN) for {}", target_path.display());
    let file_size = match &stx_res {
        Ok(stx) => {
            let got_dio = (stx.stx_mask & STATX_DIOALIGN) != 0;
            let _ = writeln!(
                out,
                "  statx: OK (mask=0x{:x}, dioalign_supported={}, dio_mem_align={}, dio_offset_align={}, dio_read_offset_align={}, blksize={}, size={}, dev={}:{})",
                stx.stx_mask,
                got_dio,
                stx.stx_dio_mem_align,
                stx.stx_dio_offset_align,
                stx.stx_dio_read_offset_align,
                stx.stx_blksize,
                stx.stx_size,
                stx.stx_dev_major,
                stx.stx_dev_minor
            );
            stx.stx_size
        }
        Err(e) => {
            let _ = writeln!(out, "  statx: FAIL {}", fmt_os_err(e));
            std::fs::metadata(&target_path).map(|m| m.len()).unwrap_or(0)
        }
    };

    // 4. O_DIRECT pread into (a) heap, (b) rpcmem, (c) Vulkan HOST_VISIBLE
    let _ = writeln!(out, "\n[4] O_DIRECT pread tests");
    let offset = cfg.offset & !4095;
    let avail = file_size.saturating_sub(offset) as usize;
    let len = (cfg.len.min(avail)) & !4095;
    let iters = cfg.iters.max(1);
    if len == 0 {
        let _ = writeln!(
            out,
            "  SKIP: aligned read range is empty (file_size={file_size}, offset={offset}, req_len={})",
            cfg.len
        );
        return out;
    }
    let _ = writeln!(
        out,
        "  file={} offset={} (off%4096={}) len={} (len%4096={}) iters={iters}",
        target_path.display(),
        offset,
        offset % 4096,
        len,
        len % 4096
    );

    let buf_file = match File::open(&target_path) {
        Ok(f) => f,
        Err(e) => {
            let _ = writeln!(out, "  open(buffered): FAIL {}", fmt_os_err(&e));
            return out;
        }
    };
    let direct_file = match OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(&target_path)
    {
        Ok(f) => f,
        Err(e) => {
            let _ = writeln!(out, "  open(O_DIRECT): FAIL {}", fmt_os_err(&e));
            return out;
        }
    };

    let mut ref_bytes = vec![0u8; len];
    if let Err(e) = pread_exact_raw(buf_file.as_raw_fd(), offset, &mut ref_bytes) {
        let _ = writeln!(out, "  buffered reference pread: FAIL {}", fmt_os_err(&e));
        return out;
    }

    let spec = DirectBenchSpec {
        direct_fd: direct_file.as_raw_fd(),
        buf_fd: buf_file.as_raw_fd(),
        offset,
        iters,
        ref_bytes: &ref_bytes,
    };

    // (a) Page-aligned heap buffer
    match AlignedHeapBuf::new(len) {
        Ok(mut heap_buf) => bench_odirect_into(&mut out, "(a) heap_aligned_4k", &spec, heap_buf.as_mut_slice()),
        Err(e) => {
            let _ = writeln!(out, "  (a) heap_aligned_4k: alloc FAIL ({e})");
        }
    }

    // (b) rpcmem buffer (via existing crate::fastrpc::RpcmemBuf)
    match crate::fastrpc::RpcmemBuf::alloc(len) {
        Ok(mut rpc_buf) => {
            let from = rpc_buf.loaded_from();
            let label = format!("(b) rpcmem[{from}]");
            bench_odirect_into(&mut out, &label, &spec, rpc_buf.as_mut_slice());
        }
        Err(e) => {
            let _ = writeln!(out, "  (b) rpcmem: unavailable ({e})");
        }
    }

    // (c) Mapped Vulkan HOST_VISIBLE buffer (via existing crate::vulkan_probe::VkMappedHostBuf)
    if cfg.skip_vulkan {
        let _ = writeln!(out, "  (c) vulkan_host_visible: skipped (--no-vulkan)");
    } else {
        match crate::vulkan_probe::VkMappedHostBuf::alloc(len) {
            Ok(mut vk_buf) => {
                let label = format!(
                    "(c) vulkan[{}, flags=0x{:x}, dev_local={}]",
                    vk_buf.device_name(),
                    vk_buf.mem_flags(),
                    vk_buf.is_device_local()
                );
                bench_odirect_into(&mut out, &label, &spec, vk_buf.as_mut_slice());
            }
            Err(e) => {
                let _ = writeln!(out, "  (c) vulkan_host_visible: unavailable ({e})");
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn io_probe_runs_cleanly_on_host() {
        let cfg = IoProbeConfig {
            file: None,
            offset: 0,
            len: 256 * 1024,
            iters: 4,
            skip_vulkan: true, // keep unit test headless/GPU-free
        };
        let report = run_io_probe(&cfg);
        assert!(report.contains("Legacy Linux AIO"));
        assert!(report.contains("statx(STATX_DIOALIGN)"));
        assert!(report.contains("(a) heap_aligned_4k: OK"), "report:\n{report}");
        assert!(report.contains("verify=match"), "report:\n{report}");
        assert!(report.contains("(b) rpcmem:"), "report:\n{report}");
    }
}
