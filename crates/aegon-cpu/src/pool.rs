//! Lightweight zero-dependency persistent worker thread pool for GEMV row partitioning.
//! Eliminates per-GEMV pthread create/join overhead (336 GEMVs per token in Gemma 4 E4B).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

struct Job {
    func: fn(usize, usize, usize), // (tid, num_threads, ctx_ptr)
    ctx_ptr: usize,
    epoch: usize,
}

struct Shared {
    n_threads: usize,
    job: Mutex<Job>,
    cv: Condvar,
    done: AtomicUsize,
    stop: AtomicBool,
}

pub struct CpuPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl CpuPool {
    pub fn new(num_threads: usize) -> Self {
        let n = num_threads.max(1);
        let shared = Arc::new(Shared {
            n_threads: n,
            job: Mutex::new(Job {
                func: noop_job,
                ctx_ptr: 0,
                epoch: 0,
            }),
            cv: Condvar::new(),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(n.saturating_sub(1));
        for tid in 1..n {
            let sh = Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                let mut last_epoch = 0usize;
                loop {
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

    /// Execute `func(tid, n_threads, ctx)` across all `n_threads` synchronously.
    /// Safety: caller ensures `ctx` remains valid until `dispatch` returns.
    pub fn dispatch<T>(&self, ctx: &T, func: fn(usize, usize, usize)) {
        let n = self.shared.n_threads;
        let ptr = (ctx as *const T) as usize;
        if n <= 1 {
            func(0, 1, ptr);
            return;
        }
        self.shared.done.store(0, Ordering::Release);
        {
            let mut g = self.shared.job.lock().unwrap();
            g.func = func;
            g.ctx_ptr = ptr;
            g.epoch = g.epoch.wrapping_add(1);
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
