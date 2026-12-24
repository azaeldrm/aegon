//! GPU timestamps.

use super::*;

pub(super) struct VkTsProfiler {
    pub(super) pool: VkQueryPool,
    pub(super) cap: u32,
    pub(super) period_ns: f64,
    pub(super) marks: std::sync::Mutex<Vec<&'static str>>,
    pub(super) destroy_query_pool: PfnDestroyQueryPool,
    pub(super) cmd_reset_query_pool: PfnCmdResetQueryPool,
    pub(super) cmd_write_timestamp: PfnCmdWriteTimestamp,
    pub(super) get_query_pool_results: PfnGetQueryPoolResults,
}

unsafe impl Send for VkTsProfiler {}
unsafe impl Sync for VkTsProfiler {}

impl VkContext {
    #[inline]
    pub fn is_profiling(&self) -> bool {
        self.profiler.is_some()
    }

    pub fn prof_begin(&self) {
        if let Some(p) = &self.profiler {
            let mut m = p.marks.lock().unwrap();
            m.clear();
            let cb = self.cur_cmd_buf();
            unsafe {
                (p.cmd_reset_query_pool)(cb, p.pool, 0, p.cap);
                (p.cmd_write_timestamp)(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, p.pool, 0);
            }
            m.push("_start");
        }
    }

    #[inline]
    pub fn prof_mark(&self, label: &'static str) {
        if let Some(p) = &self.profiler {
            let mut m = p.marks.lock().unwrap();
            let idx = m.len() as u32;
            if idx < p.cap {
                let cb = self.cur_cmd_buf();
                unsafe {
                    (p.cmd_write_timestamp)(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, p.pool, idx);
                }
                m.push(label);
            }
        }
    }

    /// Reads accumulated per-label GPU milliseconds after `wait_fence()`.
    pub fn prof_collect_ms(&self) -> Option<(f64, Vec<(&'static str, f64)>)> {
        let p = self.profiler.as_ref()?;
        let m = p.marks.lock().unwrap();
        let n = m.len();
        if n < 2 {
            return None;
        }
        let mut ts = vec![0u64; n];
        let rc = unsafe {
            (p.get_query_pool_results)(
                self.device,
                p.pool,
                0,
                n as u32,
                n * 8,
                ts.as_mut_ptr().cast(),
                8,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        };
        if rc != VK_SUCCESS {
            return None;
        }
        let mut totals: Vec<(&'static str, f64)> = Vec::new();
        for i in 1..n {
            let dt_ms = (ts[i].saturating_sub(ts[i - 1]) as f64) * p.period_ns * 1e-6;
            let lbl = m[i];
            if let Some(entry) = totals.iter_mut().find(|(k, _)| *k == lbl) {
                entry.1 += dt_ms;
            } else {
                totals.push((lbl, dt_ms));
            }
        }
        let total_ms = (ts[n - 1].saturating_sub(ts[0]) as f64) * p.period_ns * 1e-6;
        Some((total_ms, totals))
    }
}
