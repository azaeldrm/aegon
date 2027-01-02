use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

struct Job {
    func: fn(usize, usize, usize),
    ctx_ptr: usize,
    epoch: usize,
}

struct Shared {
    n_threads: usize,
    dispatch_lock: Mutex<()>,
    job: Mutex<Job>,
    cv: Condvar,
    done: AtomicUsize,
    stop: AtomicBool,
    epoch: AtomicUsize,
}

const SPIN_BEFORE_SLEEP: usize = 1000;

pub struct CpuPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl CpuPool {
    pub fn new(num_threads: usize) -> Self {
        let n = num_threads.max(1);
        let fast_mask = if cfg!(target_os = "android") {
            cached_fast_core_mask()
        } else {
            0
        };
        let shared = Arc::new(Shared {
            n_threads: n,
            dispatch_lock: Mutex::new(()),
            job: Mutex::new(Job {
                func: noop_job,
                ctx_ptr: 0,
                epoch: 0,
            }),
            cv: Condvar::new(),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            epoch: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(n.saturating_sub(1));
        for tid in 1..n {
            let sh = Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                if fast_mask != 0
                    && let Some(cur) = affinity::get()
                    && cur & fast_mask != 0
                    && cur & fast_mask != cur
                {
                    let _ = affinity::set(cur & fast_mask);
                }
                let mut last_epoch = 0usize;
                loop {
                    for _ in 0..SPIN_BEFORE_SLEEP {
                        if sh.epoch.load(Ordering::Acquire) != last_epoch {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    let (f, ctx) = {
                        let mut g = sh.job.lock().unwrap();
                        while g.epoch == last_epoch && !sh.stop.load(Ordering::Acquire) {
                            g = sh.cv.wait(g).unwrap();
                        }
                        if sh.stop.load(Ordering::Acquire) {
                            return;
                        }
                        last_epoch = g.epoch;
                        (g.func, g.ctx_ptr)
                    };
                    f(tid, sh.n_threads, ctx);
                    sh.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, workers }
    }

    pub fn num_threads(&self) -> usize {
        self.shared.n_threads
    }

    pub fn dispatch<T>(&self, ctx: &T, func: fn(usize, usize, usize)) {
        let n = self.shared.n_threads;
        let ptr = (ctx as *const T) as usize;
        if n <= 1 {
            func(0, 1, ptr);
            return;
        }
        let _dispatch_guard = self.shared.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.shared.done.store(0, Ordering::Release);
        {
            let mut g = self.shared.job.lock().unwrap();
            g.func = func;
            g.ctx_ptr = ptr;
            g.epoch = g.epoch.wrapping_add(1);
            self.shared.epoch.store(g.epoch, Ordering::Release);
            self.shared.cv.notify_all();
        }
        func(0, n, ptr);
        self.shared.done.fetch_add(1, Ordering::Release);
        while self.shared.done.load(Ordering::Acquire) < n {
            std::hint::spin_loop();
        }
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        {
            let _g = self.shared.job.lock().unwrap();
            self.shared.cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn noop_job(_: usize, _: usize, _: usize) {}

pub struct FastCoreGuard {
    saved: Option<u64>,
}

fn cached_fast_core_mask() -> u64 {
    static FAST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FAST.get_or_init(fast_core_mask)
}

impl FastCoreGuard {
    pub fn new() -> Self {
        let fast = cached_fast_core_mask();
        let saved = if fast == 0 { None } else { affinity::get() };
        match saved {
            Some(cur) if cur & fast != 0 && cur & fast != cur && affinity::set(cur & fast) => {
                Self { saved: Some(cur) }
            }
            _ => Self { saved: None },
        }
    }
}

impl Default for FastCoreGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for FastCoreGuard {
    fn drop(&mut self) {
        if let Some(mask) = self.saved {
            affinity::set(mask);
        }
    }
}

fn fast_core_mask() -> u64 {
    if !cfg!(target_arch = "aarch64") {
        return 0;
    }
    let mut freqs = Vec::new();
    for cpu in 0..64 {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
        match std::fs::read_to_string(path).ok().and_then(|s| s.trim().parse::<u64>().ok()) {
            Some(f) => freqs.push((cpu, f)),
            None => break,
        }
    }
    let slowest = freqs.iter().map(|&(_, f)| f).min().unwrap_or(0);
    freqs.iter().filter(|&&(_, f)| f > slowest).fold(0u64, |m, &(cpu, _)| m | 1 << cpu)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod affinity {
    unsafe extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }

    pub fn get() -> Option<u64> {
        let mut m = [0u64; 16];
        let rc = unsafe { sched_getaffinity(0, std::mem::size_of_val(&m), m.as_mut_ptr()) };
        (rc >= 0 && m[1..].iter().all(|&w| w == 0)).then_some(m[0])
    }

    pub fn set(mask: u64) -> bool {
        unsafe { sched_setaffinity(0, 8, &mask) == 0 }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
mod affinity {
    pub fn get() -> Option<u64> {
        None
    }
    pub fn set(_mask: u64) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_runs_every_thread_for_bursts_and_after_idle() {
        static HITS: AtomicUsize = AtomicUsize::new(0);
        fn job(tid: usize, _n: usize, _ctx: usize) {
            HITS.fetch_add(1 << (tid * 16), Ordering::Relaxed);
        }
        let pool = CpuPool::new(3);
        for i in 0..2000 {
            if i % 500 == 499 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            pool.dispatch(&(), job);
        }
        assert_eq!(HITS.load(Ordering::Relaxed), 2000 | 2000 << 16 | 2000 << 32);
    }

    #[test]
    fn pool_serializes_concurrent_dispatch_callers() {
        struct Ctx {
            tag: usize,
            sum: AtomicUsize,
        }
        fn job(tid: usize, _n: usize, ctx_ptr: usize) {
            // SAFETY: `ctx_ptr` points to a live `Ctx` on the dispatching thread's stack.
            let ctx = unsafe { &*(ctx_ptr as *const Ctx) };
            ctx.sum.fetch_add(ctx.tag + tid, Ordering::Relaxed);
        }
        let pool = Arc::new(CpuPool::new(4));
        let mut handles = Vec::new();
        for c in 0..4usize {
            let p = Arc::clone(&pool);
            handles.push(std::thread::spawn(move || {
                let tag = (c + 1) * 100;
                for _ in 0..500 {
                    let ctx = Ctx { tag, sum: AtomicUsize::new(0) };
                    p.dispatch(&ctx, job);
                    assert_eq!(ctx.sum.load(Ordering::Relaxed), 4 * tag + 6);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn fast_core_guard_restores_affinity() {
        let before = affinity::get();
        let fast = fast_core_mask();
        {
            let _g = FastCoreGuard::new();
            if let (Some(b), true) = (before, fast != 0) {
                assert_eq!(affinity::get(), Some(if b & fast != 0 { b & fast } else { b }));
            }
        }
        assert_eq!(affinity::get(), before);
    }
}
