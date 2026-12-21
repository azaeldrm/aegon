//! How fast can single MoE experts be read? Random experts of an `.aegon` file, by access method and
//! thread count, plus plain RAM copies and the engine's actual single-thread big-core direct I/O path
//! (`direct` vs `bounce` vs `buffered`).
//!
//! Usage:
//!   `moe_io_bench <model.aegon> [reads per case] [--engine|--raw]`
use aegon_core::format::align_up;
use aegon_core::moe_prefetch::{DirectExpertFile, DirectIoMode, DirectReadReq, PrefetchPool};
use aegon_core::weights::{AegonExpertLocation, WeightSource};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

unsafe extern "C" {
    fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
}
const O_DIRECT: i32 = if cfg!(target_arch = "aarch64") { 0o200000 } else { 0o040000 };

struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

impl AlignedBuf {
    fn new_zeroed(len: usize) -> Self {
        let layout = Layout::from_size_align(len.max(4096), 4096).unwrap();
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "aligned alloc failed");
        Self {
            ptr,
            len: len.max(4096),
        }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.len, 4096).unwrap();
        unsafe { dealloc(self.ptr, layout) };
    }
}

fn evict_picks(buf_fd: i32, picks: &[(AegonExpertLocation, usize)]) {
    for &(loc, ptr) in picks {
        unsafe {
            madvise((ptr & !4095) as *mut _, loc.payload_len + (ptr & 4095), 4);
            posix_fadvise(buf_fd, loc.file_offset as i64, loc.padded_len as i64, 4);
        }
    }
}

fn run_engine_bench(model_path: &Path, w: &WeightSource, buf_fd: i32, picks: &[(AegonExpertLocation, usize)]) {
    let first_loc = picks[0].0;
    let slot_stride = align_up(first_loc.padded_len as u64, 4096) as usize;
    let pool = PrefetchPool::new_direct(4);
    println!(
        "\n--- Engine Read Path (1 big-core I/O thread, pinned_cpu={:?}, aligned_4k={}, payload={}, padded={}, slot_stride={}) ---",
        pool.pinned_cpu(),
        first_loc.aligned_4k,
        first_loc.payload_len,
        first_loc.padded_len,
        slot_stride,
    );

    let dst = AlignedBuf::new_zeroed(slot_stride);
    let cases = [
        ("engine_direct", false, false),
        ("engine_bounce", true, false),
        ("engine_buffered", false, true),
    ];

    for (label, force_bounce, force_buffered) in cases {
        let mode = if force_buffered {
            DirectIoMode::Off
        } else {
            DirectIoMode::Auto
        };
        let df = DirectExpertFile::open(model_path, mode).expect("open DirectExpertFile");
        if force_bounce {
            df.set_force_bounce(true);
        }
        if force_buffered {
            df.set_force_buffered(true);
        }
        evict_picks(buf_fd, picks);

        let mut lats = Vec::with_capacity(picks.len());
        let mut mismatches = 0usize;
        let t_all = Instant::now();
        for &(loc, mmap_ptr) in picks {
            let t0 = Instant::now();
            unsafe {
                pool.read_demand(DirectReadReq {
                    file: df.clone(),
                    offset: loc.file_offset,
                    payload_len: loc.payload_len,
                    padded_len: loc.padded_len,
                    dst: dst.ptr,
                    dst_cap: slot_stride,
                })
                .expect("engine read_demand");
            }
            lats.push(t0.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(&dst);
            // Spot-verify byte identity against mmap payload on first 4 reads (without faulting every expert).
            if lats.len() <= 4 {
                let expected = unsafe { std::slice::from_raw_parts(mmap_ptr as *const u8, loc.payload_len) };
                if &dst.as_slice()[..loc.payload_len] != expected {
                    mismatches += 1;
                }
            }
        }
        let secs = t_all.elapsed().as_secs_f64();
        lats.sort_by(f64::total_cmp);
        let st = df.stats();
        let total_payload: usize = picks.iter().map(|(loc, _)| loc.payload_len).sum();
        println!(
            "{label:>15} {:>6.2} GB/s  p50 {:>6.3} ms  p90 {:>6.3} ms | path={} direct={} bounce={} buffered={} bytes={:.1} MiB verify={}",
            total_payload as f64 / secs / 1e9,
            lats[lats.len() / 2],
            lats[lats.len() * 9 / 10],
            df.active_path_label(),
            st.direct_reads,
            st.bounce_reads,
            st.buffered_reads,
            st.bytes_read as f64 / (1024.0 * 1024.0),
            if mismatches == 0 { "OK" } else { "MISMATCH" },
        );
        assert_eq!(mismatches, 0, "{label} had byte mismatches vs mmap!");
    }
    let _ = w;
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: moe_io_bench <model.aegon> [reads per case] [--engine|--raw]");
        std::process::exit(1);
    }
    let model_path = Path::new(&args[1]);
    let mut n = 96usize;
    let mut engine_only = false;
    let mut raw_only = false;
    for arg in &args[2..] {
        match arg.as_str() {
            "--engine" => engine_only = true,
            "--raw" => raw_only = true,
            other => {
                if let Ok(v) = other.parse::<usize>() {
                    n = v;
                }
            }
        }
    }

    let w = WeightSource::open(model_path).expect("open");
    let cfg = w.load_qwen4_moe_config().ok();
    let num_layers = cfg.as_ref().map(|c| c.num_hidden_layers).unwrap_or(40);
    let num_experts = cfg.as_ref().map(|c| c.num_experts).unwrap_or(256);

    let blob = |l: usize, e: usize| {
        w.aegon_q2g64_expert(l, e)
            .or_else(|_| w.aegon_q2g32_expert(l, e))
            .unwrap()
    };
    let loc0 = w.aegon_expert_location(0, 0).expect("aegon_expert_location(0, 0)");
    let buf = std::fs::File::open(model_path).unwrap();
    let dir = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(model_path)
        .ok();
    println!(
        "expert={} bytes (padded={}), offset%4096={}, stride%4096={}, aligned_4k={}, direct_open={}",
        loc0.payload_len,
        loc0.padded_len,
        loc0.file_offset % 4096,
        loc0.padded_len % 4096,
        loc0.aligned_4k,
        dir.is_some()
    );

    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ std::process::id() as u64;
    let mut gen_picks = || -> Vec<(AegonExpertLocation, usize)> {
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let l = (x as usize) % num_layers;
                let e = ((x >> 20) as usize) % num_experts;
                let loc = w.aegon_expert_location(l, e).unwrap();
                let ptr = blob(l, e).as_ptr() as usize;
                (loc, ptr)
            })
            .collect()
    };

    if !raw_only {
        let picks = gen_picks();
        run_engine_bench(model_path, &w, buf.as_raw_fd(), &picks);
    }

    if engine_only {
        return;
    }

    let len = loc0.payload_len;
    println!("\n--- Raw Access Methods (1/2/4/8 threads) ---");
    for (what, name) in ["mmap", "pread", "o_direct", "ram"].iter().enumerate() {
        for thr in [1usize, 2, 4, 8] {
            let picks = gen_picks();
            evict_picks(buf.as_raw_fd(), &picks);
            let mut ram = AlignedBuf::new_zeroed(len * 64);
            ram.as_mut_slice().fill(1);
            let ram_ref = ram.as_slice();
            let next = AtomicUsize::new(0);
            let t = Instant::now();
            let lat: Vec<f64> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..thr)
                    .map(|_| {
                        let (next, picks, buf, dir) = (&next, &picks, &buf, &dir);
                        s.spawn(move || {
                            let mut dst = AlignedBuf::new_zeroed(len + 8192);
                            let dst_sl = dst.as_mut_slice();
                            let mut v = vec![];
                            loop {
                                let i = next.fetch_add(1, Ordering::Relaxed);
                                let Some(&(loc, p)) = picks.get(i) else { break v };
                                let off = loc.file_offset;
                                let t = Instant::now();
                                match what {
                                    0 => unsafe {
                                        madvise((p & !4095) as *mut _, len + (p & 4095), 3);
                                        std::ptr::copy_nonoverlapping(p as *const u8, dst_sl.as_mut_ptr(), len);
                                    },
                                    1 => buf.read_exact_at(&mut dst_sl[..len], off).unwrap(),
                                    2 => {
                                        let Some(d) = dir else { break v };
                                        let lo = off & !4095;
                                        let end = (off + len as u64).next_multiple_of(4096);
                                        d.read_exact_at(&mut dst_sl[..(end - lo) as usize], lo).unwrap();
                                    }
                                    _ => dst_sl[..len].copy_from_slice(&ram_ref[(i % 64) * len..][..len]),
                                }
                                v.push(t.elapsed().as_secs_f64() * 1e3);
                                std::hint::black_box(&dst_sl);
                            }
                        })
                    })
                    .collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            });
            let secs = t.elapsed().as_secs_f64();
            let mut l = lat;
            l.sort_by(f64::total_cmp);
            if l.is_empty() {
                continue;
            }
            println!(
                "{name:>8} threads={thr} {:>6.2} GB/s  per expert p50 {:.3} ms p90 {:.3} ms",
                (l.len() * len) as f64 / secs / 1e9,
                l[l.len() / 2],
                l[l.len() * 9 / 10]
            );
        }
    }
}
