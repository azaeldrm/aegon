//! How fast can single MoE experts be read? Random experts of an `.aegon` file, by access method and
//! thread count, plus plain RAM copies. `moe_io_bench <model.aegon> [reads per case]`
use aegon_core::weights::WeightSource;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

unsafe extern "C" {
    fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
}
const O_DIRECT: i32 = if cfg!(target_arch = "aarch64") { 0o200000 } else { 0o040000 };

fn aligned(len: usize) -> &'static mut [u8] {
    let l = std::alloc::Layout::from_size_align(len, 4096).unwrap();
    // SAFETY: freshly allocated, zeroed, never freed.
    unsafe { std::slice::from_raw_parts_mut(std::alloc::alloc_zeroed(l), len) }
}

fn main() {
    use std::os::fd::AsRawFd;
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(96);
    let w = WeightSource::open(std::path::Path::new(&a[1])).expect("open");
    let blob = |l: usize, e: usize| w.aegon_q2g32_expert(l, e).or_else(|_| w.aegon_q2g64_expert(l, e)).unwrap();
    let buf = std::fs::File::open(&a[1]).unwrap();
    let dir = std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(&a[1]).ok();
    // File offset of expert (0, 0): find its first 4 KiB through the mapping base in /proc/self/maps.
    let first = blob(0, 0).as_ptr() as usize;
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    let file_off = |p: usize| -> u64 {
        for l in maps.lines() {
            let mut f = l.split_whitespace();
            let (lo, hi) = f.next().unwrap().split_once('-').unwrap();
            let (lo, hi) = (usize::from_str_radix(lo, 16).unwrap(), usize::from_str_radix(hi, 16).unwrap());
            if (lo..hi).contains(&p) {
                return u64::from_str_radix(f.nth(1).unwrap(), 16).unwrap() + (p - lo) as u64;
            }
        }
        panic!("not mapped")
    };
    let len = blob(0, 0).len();
    println!("expert={len} bytes, offset%4096={}, stride%4096={}, direct={}", file_off(first) % 4096, len % 4096, dir.is_some());
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ std::process::id() as u64;
    for (what, name) in ["mmap", "pread", "o_direct", "ram"].iter().enumerate() {
        for thr in [1usize, 2, 4, 8] {
            let picks: Vec<(u64, usize)> = (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let b = blob((x % 40) as usize, (x >> 20) as usize % 256);
                    (file_off(b.as_ptr() as usize), b.as_ptr() as usize)
                })
                .collect();
            for &(off, p) in &picks {
                // Drop the expert from the mapping and the file cache so it must come from flash.
                unsafe {
                    madvise((p & !4095) as *mut _, len, 4);
                    posix_fadvise(buf.as_raw_fd(), off as i64, len as i64, 4);
                }
            }
            let ram = aligned(len * 64);
            ram.fill(1);
            let ram = &*ram;
            let next = AtomicUsize::new(0);
            let t = Instant::now();
            let lat: Vec<f64> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..thr)
                    .map(|_| {
                        let (next, picks, buf, dir) = (&next, &picks, &buf, &dir);
                        s.spawn(move || {
                            let dst = aligned(len + 8192);
                            dst.fill(0);
                            let mut v = vec![];
                            loop {
                                let i = next.fetch_add(1, Ordering::Relaxed);
                                let Some(&(off, p)) = picks.get(i) else { break v };
                                let t = Instant::now();
                                match what {
                                    0 => unsafe {
                                        madvise((p & !4095) as *mut _, len + (p & 4095), 3);
                                        std::ptr::copy_nonoverlapping(p as *const u8, dst.as_mut_ptr(), len);
                                    },
                                    1 => buf.read_exact_at(&mut dst[..len], off).unwrap(),
                                    2 => {
                                        let Some(d) = dir else { break v };
                                        let lo = off & !4095;
                                        let end = (off + len as u64).next_multiple_of(4096);
                                        d.read_exact_at(&mut dst[..(end - lo) as usize], lo).unwrap();
                                    }
                                    _ => dst[..len].copy_from_slice(&ram[(i % 64) * len..][..len]),
                                }
                                v.push(t.elapsed().as_secs_f64() * 1e3);
                                std::hint::black_box(&dst);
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
            println!("{name:>8} threads={thr} {:>6.2} GB/s  per expert p50 {:.3} ms p90 {:.3} ms", (l.len() * len) as f64 / secs / 1e9, l[l.len() / 2], l[l.len() * 9 / 10]);
        }
    }
}
