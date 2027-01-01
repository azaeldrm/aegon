use super::*;
use std::cell::Cell;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

static NEXT_COORD_ID: AtomicUsize = AtomicUsize::new(1);
static NEXT_INTERNAL_JOB_ID: AtomicI64 = AtomicI64::new(1);
const MAX_SAFE_JS_JOB: i64 = (1i64 << 53) - 1;

thread_local! {
    static ACTIVE_LISTENER_COORD: Cell<usize> = const { Cell::new(0) };
    static IN_EVENT_DISPATCH_COORD: Cell<usize> = const { Cell::new(0) };
}

pub(super) struct ListenerScopeGuard {
    prev: usize,
}

impl ListenerScopeGuard {
    pub(super) fn enter(coord_id: usize) -> Self {
        let prev = ACTIVE_LISTENER_COORD.with(|c| c.replace(coord_id));
        Self { prev }
    }
}

impl Drop for ListenerScopeGuard {
    fn drop(&mut self) {
        ACTIVE_LISTENER_COORD.with(|c| c.set(self.prev));
    }
}

enum DispatchMsg {
    Event(AegonHardwareEvent),
    SetListener(
        Option<(unsafe extern "C" fn(*const AegonHardwareEvent, *mut c_void), usize)>,
        Option<mpsc::Sender<()>>,
    ),
    Shutdown,
}

#[derive(Clone, Copy, Debug)]
struct ActiveJob {
    id: i64,
    cancelled: bool,
    holding_hw: bool,
}

struct CoordState {
    closed: bool,
    active_job: Option<ActiveJob>,
    yield_requested: bool,
    yielded_emitted: bool,
    npu_dropped: bool,
    current_route: AegonRoute,
}

pub(super) struct EngineCoordinator {
    id: usize,
    state: Mutex<CoordState>,
    cv: Condvar,
    tx: Mutex<Option<mpsc::Sender<DispatchMsg>>>,
    dispatcher: Mutex<Option<JoinHandle<()>>>,
}

impl EngineCoordinator {
    pub(super) fn new(initial_route: AegonRoute) -> Self {
        let id = NEXT_COORD_ID.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel::<DispatchMsg>();
        let handle = std::thread::Builder::new()
            .name(format!("aegon-hw-ev-{id}"))
            .spawn(move || {
                IN_EVENT_DISPATCH_COORD.with(|c| c.set(id));
                let mut listener: Option<(
                    unsafe extern "C" fn(*const AegonHardwareEvent, *mut c_void),
                    usize,
                )> = None;
                while let Ok(msg) = rx.recv() {
                    match msg {
                        DispatchMsg::Event(ev) => {
                            if let Some((f, user)) = listener {
                                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    // SAFETY: `f` and `user` were registered by `aegon_hardware_listener_set`.
                                    unsafe { f(&ev, user as *mut c_void) };
                                }));
                            }
                        }
                        DispatchMsg::SetListener(next, ack) => {
                            listener = next;
                            if let Some(ack_tx) = ack {
                                let _ = ack_tx.send(());
                            }
                        }
                        DispatchMsg::Shutdown => break,
                    }
                }
                IN_EVENT_DISPATCH_COORD.with(|c| c.set(0));
            })
            .ok();
        Self {
            id,
            state: Mutex::new(CoordState {
                closed: false,
                active_job: None,
                yield_requested: false,
                yielded_emitted: false,
                npu_dropped: false,
                current_route: initial_route,
            }),
            cv: Condvar::new(),
            tx: Mutex::new(if handle.is_some() { Some(tx) } else { None }),
            dispatcher: Mutex::new(handle),
        }
    }

    pub(super) fn id(&self) -> usize {
        self.id
    }

    pub(super) fn resolve_job_id(&self, caller_job: i64) -> i64 {
        if caller_job > 0 {
            return caller_job;
        }
        loop {
            let cur = NEXT_INTERNAL_JOB_ID.load(Ordering::Relaxed);
            let next = if cur >= MAX_SAFE_JS_JOB { 1 } else { cur + 1 };
            if NEXT_INTERNAL_JOB_ID
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return cur;
            }
        }
    }

    pub(super) fn route(&self) -> AegonRoute {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .current_route
    }

    pub(super) fn is_yielded(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .yield_requested
    }

    #[cfg(test)]
    pub(super) fn is_npu_dropped(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .npu_dropped
    }

    fn enqueue_event(&self, ev: AegonHardwareEvent) {
        if let Some(ref tx) = *self.tx.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = tx.send(DispatchMsg::Event(ev));
        }
    }

    pub(super) fn set_hardware_listener(&self, fn_ptr: AegonHardwareFn, user: *mut c_void) {
        let next = fn_ptr.map(|f| (f, user as usize));
        let in_dispatch = IN_EVENT_DISPATCH_COORD.with(|c| c.get() == self.id);
        let maybe_rx = {
            let tx_guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref tx) = *tx_guard {
                if in_dispatch {
                    let _ = tx.send(DispatchMsg::SetListener(next, None));
                    None
                } else {
                    let (ack_tx, ack_rx) = mpsc::channel();
                    if tx.send(DispatchMsg::SetListener(next, Some(ack_tx))).is_ok() {
                        Some(ack_rx)
                    } else {
                        None
                    }
                }
            } else {
                None
            }
        };
        if let Some(ack_rx) = maybe_rx {
            let _ = ack_rx.recv();
        }
    }

    pub(super) fn emit_waiting(&self, job: i64) {
        self.enqueue_event(AegonHardwareEvent::new(
            AegonHardwareEventType::Waiting,
            AegonRoute::Npu,
            AegonHardwareReason::NpuBusy,
            job,
            0.0,
        ));
    }

    pub(super) fn mark_npu_dropped(&self, job: i64) {
        let emit = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.npu_dropped {
                false
            } else {
                st.npu_dropped = true;
                true
            }
        };
        if emit {
            self.enqueue_event(AegonHardwareEvent::new(
                AegonHardwareEventType::NpuDropped,
                AegonRoute::Npu,
                AegonHardwareReason::NpuFailed,
                job,
                0.0,
            ));
        }
    }

    pub(super) fn begin_job(self: &Arc<Self>, job: i64) -> Result<JobGuard, AegonStatus> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed {
            set_last_error("engine is closed");
            return Err(AegonStatus::ErrInvalidUse);
        }
        if st.active_job.is_some() {
            set_last_error("engine is already running a job");
            return Err(AegonStatus::ErrEngineBusy);
        }
        if st.npu_dropped && st.current_route == AegonRoute::Npu {
            set_last_error("NPU was dropped after a hardware failure; reload the model to retry");
            return Err(AegonStatus::ErrHardwareFailed);
        }
        st.active_job = Some(ActiveJob {
            id: job,
            cancelled: false,
            holding_hw: false,
        });
        while st.yield_requested && !st.closed && !st.active_job.unwrap().cancelled {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.closed || st.active_job.unwrap().cancelled {
            st.active_job = None;
            self.cv.notify_all();
            set_last_error("generation cancelled");
            return Err(AegonStatus::ErrCancelled);
        }
        if st.npu_dropped && st.current_route == AegonRoute::Npu {
            st.active_job = None;
            self.cv.notify_all();
            set_last_error("NPU was dropped after a hardware failure; reload the model to retry");
            return Err(AegonStatus::ErrHardwareFailed);
        }
        let uses_hw = matches!(st.current_route, AegonRoute::Npu | AegonRoute::Gpu);
        if let Some(ref mut aj) = st.active_job {
            aj.holding_hw = uses_hw;
        }
        Ok(JobGuard {
            coord: Arc::clone(self),
        })
    }

    pub(super) fn safe_point(&self, mut release_hw: impl FnMut()) -> Result<bool, AegonStatus> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(aj) = st.active_job else {
            return Err(AegonStatus::ErrInternal);
        };
        if st.closed || aj.cancelled {
            set_last_error("generation cancelled");
            return Err(AegonStatus::ErrCancelled);
        }
        if !st.yield_requested {
            return Ok(false);
        }
        let job_id = aj.id;
        let route = st.current_route;
        drop(st);

        release_hw();

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut active) = st.active_job {
            active.holding_hw = false;
        }
        let emit_yielded = if st.yield_requested && !st.yielded_emitted {
            st.yielded_emitted = true;
            true
        } else {
            false
        };
        self.cv.notify_all();
        if emit_yielded {
            self.enqueue_event(AegonHardwareEvent::new(
                AegonHardwareEventType::Yielded,
                route,
                AegonHardwareReason::AppRequest,
                job_id,
                0.0,
            ));
        }
        while st.yield_requested
            && !st.closed
            && st.active_job.is_some_and(|active| !active.cancelled)
        {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.closed || st.active_job.is_none_or(|active| active.cancelled) {
            set_last_error("generation cancelled");
            return Err(AegonStatus::ErrCancelled);
        }
        if st.npu_dropped && st.current_route == AegonRoute::Npu {
            set_last_error("NPU was dropped after a hardware failure; reload the model to retry");
            return Err(AegonStatus::ErrHardwareFailed);
        }
        let uses_hw = matches!(st.current_route, AegonRoute::Npu | AegonRoute::Gpu);
        if let Some(ref mut active) = st.active_job {
            active.holding_hw = uses_hw;
        }
        Ok(true)
    }

    pub(super) fn yield_hardware(&self, timeout_ms: i32) -> AegonStatus {
        if timeout_ms < 0 {
            set_last_error(format!("negative timeout_ms in aegon_yield: {timeout_ms}"));
            return AegonStatus::ErrInvalidUse;
        }
        let in_listener = ACTIVE_LISTENER_COORD.with(|c| c.get() == self.id);
        if in_listener && timeout_ms != 0 {
            set_last_error("aegon_yield with non-zero timeout_ms is not allowed inside the job listener");
            return AegonStatus::ErrInvalidUse;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed {
            set_last_error("engine is closed");
            return AegonStatus::ErrInvalidUse;
        }
        st.yield_requested = true;
        let hw_free = |s: &CoordState| {
            s.active_job.is_none()
                || s.current_route == AegonRoute::Cpu
                || !s.active_job.unwrap().holding_hw
        };
        if hw_free(&st) {
            let emit = !st.yielded_emitted;
            if emit {
                st.yielded_emitted = true;
            }
            let route = st.current_route;
            let job_id = st.active_job.map_or(0, |a| a.id);
            drop(st);
            if emit {
                self.enqueue_event(AegonHardwareEvent::new(
                    AegonHardwareEventType::Yielded,
                    route,
                    AegonHardwareReason::AppRequest,
                    job_id,
                    0.0,
                ));
            }
            return AegonStatus::Ok;
        }
        if timeout_ms == 0 {
            set_last_error("hardware not free yet; yield request remains active");
            return AegonStatus::ErrTimeout;
        }
        let deadline = Instant::now() + Duration::from_millis(timeout_ms as u64);
        loop {
            if st.closed {
                set_last_error("engine closed while waiting for hardware yield");
                return AegonStatus::ErrCancelled;
            }
            if !st.yield_requested {
                set_last_error("hardware yield was resumed before completion");
                return AegonStatus::ErrTimeout;
            }
            if hw_free(&st) {
                return AegonStatus::Ok;
            }
            let now = Instant::now();
            if now >= deadline {
                set_last_error("timed out waiting for hardware yield; request remains active");
                return AegonStatus::ErrTimeout;
            }
            let wait_dur = deadline.saturating_duration_since(now);
            let (next_st, _) = self
                .cv
                .wait_timeout(st, wait_dur)
                .unwrap_or_else(|e| e.into_inner());
            st = next_st;
        }
    }

    pub(super) fn resume_hardware(&self) -> AegonStatus {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed {
            set_last_error("engine is closed");
            return AegonStatus::ErrInvalidUse;
        }
        let was_yielded = st.yield_requested || st.yielded_emitted;
        st.yield_requested = false;
        st.yielded_emitted = false;
        let route = st.current_route;
        let job_id = st.active_job.map_or(0, |a| a.id);
        self.cv.notify_all();
        drop(st);
        if was_yielded {
            self.enqueue_event(AegonHardwareEvent::new(
                AegonHardwareEventType::Resumed,
                route,
                AegonHardwareReason::AppRequest,
                job_id,
                0.0,
            ));
        }
        AegonStatus::Ok
    }

    pub(super) fn cancel(&self, job: i64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut aj) = st.active_job
            && (job == 0 || aj.id == job)
        {
            aj.cancelled = true;
            self.cv.notify_all();
        }
    }

    pub(super) fn close_and_drain(&self) {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.closed = true;
            st.yield_requested = false;
            if let Some(ref mut aj) = st.active_job {
                aj.cancelled = true;
            }
            self.cv.notify_all();
            while st.active_job.is_some() {
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
        let tx_opt = self.tx.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(tx) = tx_opt {
            let _ = tx.send(DispatchMsg::Shutdown);
        }
        let handle_opt = self
            .dispatcher
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(handle) = handle_opt
            && IN_EVENT_DISPATCH_COORD.with(|c| c.get() != self.id)
        {
            let _ = handle.join();
        }
    }
}

pub(super) struct JobGuard {
    coord: Arc<EngineCoordinator>,
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        let emit = {
            let mut st = self.coord.state.lock().unwrap_or_else(|e| e.into_inner());
            let job_id = st.active_job.map_or(0, |a| a.id);
            st.active_job = None;
            let emit_yielded = if st.yield_requested && !st.yielded_emitted && !st.closed {
                st.yielded_emitted = true;
                Some((st.current_route, job_id))
            } else {
                None
            };
            self.coord.cv.notify_all();
            emit_yielded
        };
        if let Some((route, job_id)) = emit {
            self.coord.enqueue_event(AegonHardwareEvent::new(
                AegonHardwareEventType::Yielded,
                route,
                AegonHardwareReason::AppRequest,
                job_id,
                0.0,
            ));
        }
    }
}
