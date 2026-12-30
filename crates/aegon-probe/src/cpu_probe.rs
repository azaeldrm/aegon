use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

pub fn run_cpu_probe() -> String {
    let mut out = String::new();
    let _ = writeln!(out, "\n=== AEGON ARM64 CPU PROBE ===");

    let n_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let _ = writeln!(out, "  Logical CPUs: {n_cpus}");

    let buf_bytes = 64 * 1024 * 1024;
    let buf: Arc<Vec<u64>> = Arc::new(vec![0x5A5A_A5A5_1234_5678u64; buf_bytes / 8]);
    let iters = 6usize;

    for &threads in &[1usize, 4, n_cpus] {
        if threads > n_cpus {
            continue;
        }
        let chunk_len = buf.len() / threads;
        let t0 = Instant::now();
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let b = Arc::clone(&buf);
            let start = t * chunk_len;
            let end = if t + 1 == threads { b.len() } else { start + chunk_len };
            handles.push(std::thread::spawn(move || {
                let slice = &b[start..end];
                let mut a0 = 0u64;
                let mut a1 = 0u64;
                let mut a2 = 0u64;
                let mut a3 = 0u64;
                for _ in 0..iters {
                    let mut i = 0usize;
                    while i + 4 <= slice.len() {
                        unsafe {
                            a0 = a0.wrapping_add(*slice.get_unchecked(i));
                            a1 = a1.wrapping_add(*slice.get_unchecked(i + 1));
                            a2 = a2.wrapping_add(*slice.get_unchecked(i + 2));
                            a3 = a3.wrapping_add(*slice.get_unchecked(i + 3));
                        }
                        i += 4;
                    }
                }
                a0 ^ a1 ^ a2 ^ a3
            }));
        }
        let mut chk = 0u64;
        for h in handles {
            chk ^= h.join().unwrap_or(0);
        }
        let dt = t0.elapsed().as_secs_f64();
        let total_bytes = (buf_bytes * iters) as f64;
        let gbps = total_bytes / dt / 1e9;
        let _ = writeln!(
            out,
            "  CPU Read BW ({threads} thr, 64MB x {iters}): {gbps:.2} GB/s ({:.2} ms, chk=0x{:x})",
            dt * 1e3,
            chk & 0xffff
        );
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            for &threads in &[1usize, 4, n_cpus] {
                if threads > n_cpus {
                    continue;
                }
                let loop_iters: u64 = 10_000_000;
                let t0 = Instant::now();
                let mut handles = Vec::with_capacity(threads);
                for _ in 0..threads {
                    handles.push(std::thread::spawn(move || unsafe { bench_sdot_asm(loop_iters) }));
                }
                let mut chk = 0u64;
                for h in handles {
                    chk ^= h.join().unwrap_or(0);
                }
                let dt = t0.elapsed().as_secs_f64();
                let total_ops = (threads as f64) * (loop_iters as f64) * 256.0;
                let gops = total_ops / dt / 1e9;
                let _ = writeln!(
                    out,
                    "  CPU INT8 sdot ({threads} thr): {gops:.1} GOPS ({:.2} ms, chk=0x{:x})",
                    dt * 1e3,
                    chk & 0xffff
                );
            }
        } else {
            let _ = writeln!(out, "  CPU INT8 sdot: unsupported (no dotprod)");
        }

        if std::arch::is_aarch64_feature_detected!("i8mm") {
            for &threads in &[1usize, 4, n_cpus] {
                if threads > n_cpus {
                    continue;
                }
                let loop_iters: u64 = 10_000_000;
                let t0 = Instant::now();
                let mut handles = Vec::with_capacity(threads);
                for _ in 0..threads {
                    handles.push(std::thread::spawn(move || unsafe { bench_smmla_asm(loop_iters) }));
                }
                let mut chk = 0u64;
                for h in handles {
                    chk ^= h.join().unwrap_or(0);
                }
                let dt = t0.elapsed().as_secs_f64();
                let total_ops = (threads as f64) * (loop_iters as f64) * 512.0;
                let gops = total_ops / dt / 1e9;
                let _ = writeln!(
                    out,
                    "  CPU INT8 smmla ({threads} thr): {gops:.1} GOPS ({:.2} ms, chk=0x{:x})",
                    dt * 1e3,
                    chk & 0xffff
                );
            }
        } else {
            let _ = writeln!(out, "  CPU INT8 smmla: unsupported (no i8mm)");
        }
    }

    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn bench_sdot_asm(iters: u64) -> u64 {
    let out: u64;
    unsafe {
        std::arch::asm!(
            "dup v0.16b, wzr",
            "dup v1.16b, wzr",
            "dup v2.16b, wzr",
            "dup v3.16b, wzr",
            "movi v4.16b, #3",
            "movi v5.16b, #5",
            "1:",
            "sdot v0.4s, v4.16b, v5.16b",
            "sdot v1.4s, v4.16b, v5.16b",
            "sdot v2.4s, v4.16b, v5.16b",
            "sdot v3.4s, v4.16b, v5.16b",
            "sdot v0.4s, v4.16b, v5.16b",
            "sdot v1.4s, v4.16b, v5.16b",
            "sdot v2.4s, v4.16b, v5.16b",
            "sdot v3.4s, v4.16b, v5.16b",
            "subs {cnt}, {cnt}, #1",
            "b.ne 1b",
            "add v0.4s, v0.4s, v1.4s",
            "add v2.4s, v2.4s, v3.4s",
            "add v0.4s, v0.4s, v2.4s",
            "umov {res}, v0.d[0]",
            cnt = inout(reg) iters => _,
            res = out(reg) out,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            options(nomem, nostack)
        );
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn bench_smmla_asm(iters: u64) -> u64 {
    let out: u64;
    unsafe {
        std::arch::asm!(
            "dup v0.16b, wzr",
            "dup v1.16b, wzr",
            "dup v2.16b, wzr",
            "dup v3.16b, wzr",
            "movi v4.16b, #3",
            "movi v5.16b, #5",
            "1:",
            "smmla v0.4s, v4.16b, v5.16b",
            "smmla v1.4s, v4.16b, v5.16b",
            "smmla v2.4s, v4.16b, v5.16b",
            "smmla v3.4s, v4.16b, v5.16b",
            "smmla v0.4s, v4.16b, v5.16b",
            "smmla v1.4s, v4.16b, v5.16b",
            "smmla v2.4s, v4.16b, v5.16b",
            "smmla v3.4s, v4.16b, v5.16b",
            "subs {cnt}, {cnt}, #1",
            "b.ne 1b",
            "add v0.4s, v0.4s, v1.4s",
            "add v2.4s, v2.4s, v3.4s",
            "add v0.4s, v0.4s, v2.4s",
            "umov {res}, v0.d[0]",
            cnt = inout(reg) iters => _,
            res = out(reg) out,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            options(nomem, nostack)
        );
    }
    out
}
