use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const METHOD_STEP_LINK_SERVE: u32 = 27;
pub const STEP_LINK_HEAD_M9: u32 = 0x10009;
pub const STEP_LINK_HEAD_M15: u32 = 0x1000f;
pub const STEP_LINK_OUTPUT_HEAD: u32 = 0x10010;
pub const STEP_LINK_PLE_PROJ: u32 = 0x10011;
pub const Q4_OUT_HEAD_FLAG_TOP2: u32 = 1;
pub const Q4_OUT_HEAD_FLAG_RET_MIXED: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4PleProjDesc {
    pub hs: u32,
    pub hc: u32,
    pub emb_dim: u32,
    pub eps: f32,
    pub ple_slab_va: u32,
    pub norm_key_off: u32,
    pub key_qs_off: u32,
    pub key_sc_off: u32,
    pub val_qs_off: u32,
    pub val_sc_off: u32,
    pub val_out_off: u32,
    pub _pad: u32,
}
const _: () = assert!(std::mem::size_of::<Qwen4PleProjDesc>() == 48);

impl Qwen4PleProjDesc {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `#[repr(C)]` plain integers and floats, no padding holes.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast(), std::mem::size_of::<Self>()) }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4OutputHeadDesc {
    pub flags: u32,
    pub hs: u32,
    pub hc: u32,
    pub lr: u32,
    pub vocab: u32,
    pub eps: f32,
    pub hc_slab_va: u32,
    pub norm_off: u32,
    pub down_qs_off: u32,
    pub down_sc_off: u32,
    pub up_qs_off: u32,
    pub up_sc_off: u32,
    pub lm_head_va: u32,
    pub lm_head_sc_off: u32,
    pub _pad: [u32; 2],
}
const _: () = assert!(std::mem::size_of::<Qwen4OutputHeadDesc>() == 64);

impl Qwen4OutputHeadDesc {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `#[repr(C)]` plain integers and floats, no padding holes.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast(), std::mem::size_of::<Self>()) }
    }
}
const DEFAULT_IDLE_MS: u32 = 100;
const UTIMER_TICKS_PER_MS: u32 = 19_200;
const STOP: u32 = u32::MAX;

fn idle_ticks_from_env() -> u32 {
    let ms = std::env::var("AEGON_STEP_LINK_IDLE_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map(|v| v.clamp(1, 1000))
        .unwrap_or(DEFAULT_IDLE_MS);
    ms.saturating_mul(UTIMER_TICKS_PER_MS)
}
const MAX_SYNC: usize = 16;
const TIMEOUT: Duration = Duration::from_secs(5);
const RC_UNKNOWN_METHOD: i32 = -99;

pub const STEP_BYTES: usize = 508;
pub const ROUTE_BYTES: usize = 128;

#[repr(C, align(128))]
pub struct StepLinkMem {
    cmd_seq: AtomicU32,
    method: u32,
    n_sync: u32,
    sync_bytes: u32,
    sync_va: [u32; MAX_SYNC],
    sync_len_128: [u16; MAX_SYNC],
    _pad0: [u32; 4],
    aux: [f32; 128],
    step: [u8; STEP_BYTES],
    _pad1: [u32; 1],
    done_seq: AtomicU32,
    rc: i32,
    _pad2: [u32; 30],
    stats: [u64; 4],
    _pad3: [u32; 24],
    route: [u8; ROUTE_BYTES],
    h_out: [f32; 4 * 2048],
}
const _: () = {
    assert!(
        std::mem::align_of::<StepLinkMem>() == 128,
        "StepLinkMem must be 128-byte aligned for DSP L2 cache maintenance"
    );
    assert!(
        std::mem::offset_of!(StepLinkMem, sync_len_128) == 80,
        "StepLinkMem::sync_len_128 must match step_link_t offset 80"
    );
    assert!(
        std::mem::offset_of!(StepLinkMem, aux) == 128,
        "StepLinkMem::aux must match step_link_t offset 128"
    );
    assert!(
        std::mem::offset_of!(StepLinkMem, step) == 640,
        "StepLinkMem::step must match step_link_t offset 640"
    );
    assert!(
        std::mem::offset_of!(StepLinkMem, done_seq) == 1152,
        "StepLinkMem::done_seq must match step_link_t offset 1152"
    );
    assert!(
        std::mem::offset_of!(StepLinkMem, done_seq) % 128 == 0,
        "StepLinkMem host-written and DSP-written sections must not share a 128-byte cache line"
    );
    assert!(
        std::mem::offset_of!(StepLinkMem, stats) == 1280,
        "StepLinkMem::stats must match step_link_t offset 1280"
    );
    assert!(
        std::mem::offset_of!(StepLinkMem, route) == 1408,
        "StepLinkMem::route must match step_link_t offset 1408"
    );
    assert!(
        std::mem::offset_of!(StepLinkMem, h_out) == 1536,
        "StepLinkMem::h_out must match step_link_t offset 1536"
    );
    assert!(
        std::mem::size_of::<StepLinkMem>() == 34_304,
        "StepLinkMem total size must match step_link_t (34304 bytes)"
    );
};

pub use aegon_core::moe_prefetch::cache_write_back;

pub(crate) fn cache_invalidate(ptr: *const u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: as above; user space only has "clean and invalidate", which is safe on clean lines.
    unsafe {
        std::arch::asm!("dsb sy", options(nostack, preserves_flags));
        let mut p = ptr as usize & !63;
        while p < ptr as usize + len {
            std::arch::asm!("dc civac, {}", in(reg) p, options(nostack, preserves_flags));
            p += 64;
        }
        std::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (ptr, len);
}

#[derive(Default)]
struct Control {
    start: Option<u32>,
    in_serve: bool,
    quit: bool,
    error: Option<String>,
}

#[derive(Default)]
struct Shared {
    control: Mutex<Control>,
    wake: Condvar,
    idle: Condvar,
    serving: AtomicBool,
}

pub type ServeFn = Box<dyn Fn([u32; 3]) -> Result<(), String> + Send>;

pub struct StepLink {
    mem: *mut StepLinkMem,
    seq: u32,
    pause_posted: bool,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

// SAFETY: `mem` is only accessed through `&mut self`; the DSP follows the mailbox protocol.
unsafe impl Send for StepLink {}

fn pack_sync_lens(
    sync_va: &[u32],
    sync_lens: &[usize],
    slot_strides: &[usize],
) -> Result<[u16; MAX_SYNC], String> {
    if sync_va.len() > MAX_SYNC {
        return Err(format!("step link: {} slots to sync, limit {MAX_SYNC}", sync_va.len()));
    }
    if sync_lens.len() != sync_va.len() || slot_strides.len() != sync_va.len() {
        return Err(format!(
            "step link: sync metadata length mismatch (va={}, lens={}, strides={})",
            sync_va.len(),
            sync_lens.len(),
            slot_strides.len()
        ));
    }
    let mut packed = [0u16; MAX_SYNC];
    for i in 0..sync_va.len() {
        let len = sync_lens[i];
        let stride = slot_strides[i];
        if len == 0 {
            return Err(format!("step link: zero sync_len for slot {i}"));
        }
        let units = len.div_ceil(128);
        if units > u16::MAX as usize {
            return Err(format!(
                "step link: sync_len {len} ({units} x 128B) overflows u16 for slot {i}"
            ));
        }
        let rounded = units * 128;
        debug_assert!(
            rounded <= stride,
            "step link: rounded sync_len {rounded} exceeds slot stride {stride}"
        );
        if rounded > stride {
            return Err(format!(
                "step link: rounded sync_len {rounded} exceeds slot stride {stride} for slot {i}"
            ));
        }
        packed[i] = units as u16;
    }
    Ok(packed)
}

impl StepLink {
    pub unsafe fn new(mem: *mut StepLinkMem, dsp_va: u32, serve: ServeFn) -> Result<Self, String> {
        cache_write_back(mem.cast(), std::mem::size_of::<StepLinkMem>());
        let shared = Arc::new(Shared::default());
        let sh = shared.clone();
        let idle_ticks = idle_ticks_from_env();
        let thread = std::thread::Builder::new()
            .name("aegon-step-link".into())
            .spawn(move || {
                loop {
                    let last = {
                        let mut c = sh.control.lock().unwrap();
                        loop {
                            if let Some(last) = c.start.take() {
                                c.in_serve = true;
                                break last;
                            }
                            if c.quit {
                                return;
                            }
                            c = sh.wake.wait(c).unwrap();
                        }
                    };
                    let res = serve([dsp_va, last, idle_ticks]);
                    {
                        let mut c = sh.control.lock().unwrap();
                        if let Err(e) = res {
                            c.error = Some(e);
                        }
                        c.in_serve = false;
                        sh.serving.store(false, Ordering::Release);
                        sh.idle.notify_all();
                    }
                }
            })
            .map_err(|e| format!("step link thread: {e}"))?;
        let mut link = Self { mem, seq: 0, pause_posted: false, shared, thread: Some(thread) };
        link.post(0, &[0; STEP_BYTES], &[0.0; 128], &[], 0)?;
        match link.wait_rc()? {
            RC_UNKNOWN_METHOD => Ok(link),
            rc => Err(format!("step link check answered {rc}")),
        }
    }

    fn start_serving(&self, last_done: u32) {
        if aegon_core::moe_prof::on() {
            aegon_core::moe_prof::SL_RESTART.add_ns(0);
        }
        let mut c = self.shared.control.lock().unwrap();
        self.shared.serving.store(true, Ordering::Release);
        c.start = Some(last_done);
        self.shared.wake.notify_one();
    }

    #[inline]
    pub fn is_serving(&self) -> bool {
        self.shared.serving.load(Ordering::Acquire)
    }

    pub fn begin_pause(&mut self) {
        if self.pause_posted {
            return;
        }
        {
            let mut c = self.shared.control.lock().unwrap();
            if !c.in_serve {
                c.start = None;
                self.shared.serving.store(false, Ordering::Release);
                return;
            }
        }
        // SAFETY: we own `mem`, and no other request is in flight when `begin_pause` is called.
        unsafe {
            (*self.mem).method = STOP;
            (*self.mem).n_sync = 0;
        }
        self.publish();
        self.pause_posted = true;
    }

    pub fn pause(&mut self) -> Result<(), String> {
        let t = aegon_core::moe_prof::start();
        if !self.pause_posted {
            {
                let mut c = self.shared.control.lock().unwrap();
                if !c.in_serve {
                    c.start = None;
                    self.shared.serving.store(false, Ordering::Release);
                    if let Some(e) = c.error.take() {
                        return Err(format!("step link: {e}"));
                    }
                    return Ok(());
                }
            }
            // SAFETY: we own `mem`, and no other request is in flight when `pause` is called.
            unsafe {
                (*self.mem).method = STOP;
                (*self.mem).n_sync = 0;
            }
            self.publish();
        }
        self.pause_posted = false;

        let deadline = Instant::now() + TIMEOUT;
        let mut c = self.shared.control.lock().unwrap();
        while c.in_serve {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return Err("step link: timed out waiting for Method 27 to pause".into());
            };
            let (guard, wait_res) = self.shared.idle.wait_timeout(c, rem).unwrap();
            c = guard;
            if wait_res.timed_out() && c.in_serve {
                return Err("step link: timed out waiting for Method 27 to pause".into());
            }
        }
        if let Some(t) = t {
            aegon_core::moe_prof::SL_PAUSE.add(t);
        }
        if let Some(e) = c.error.take() {
            return Err(format!("step link: {e}"));
        }
        Ok(())
    }

    pub fn post_layer_start(
        &mut self,
        desc_bytes: &[u8],
        aux: &[f32; 128],
        h_streams: &[f32],
        want_lookahead: bool,
    ) -> Result<(), String> {
        if self.pause_posted {
            self.pause()?;
        }
        const MAX_H_OUT: usize = 4 * 2048;
        if desc_bytes.len() > STEP_BYTES {
            return Err(format!(
                "step link: layer_start desc {} exceeds STEP_BYTES {}",
                desc_bytes.len(),
                STEP_BYTES
            ));
        }
        if h_streams.len() > MAX_H_OUT {
            return Err(format!(
                "step link: h_streams length {} exceeds mailbox capacity {}",
                h_streams.len(),
                MAX_H_OUT
            ));
        }
        // SAFETY: we own `mem`; DSP reads only after `cmd_seq` is published.
        unsafe {
            let m = self.mem;
            (&mut (*m).step)[..desc_bytes.len()].copy_from_slice(desc_bytes);
            (*m).aux = *aux;
            (&mut (*m).h_out)[..h_streams.len()].copy_from_slice(h_streams);
            (*m).n_sync = 0;
            (*m).sync_bytes = u32::from(want_lookahead);
            (*m).method = 8;
            cache_write_back((*m).h_out.as_ptr().cast(), h_streams.len() * 4);
        }
        self.publish();
        if !self.shared.serving.load(Ordering::Acquire) {
            self.start_serving(self.seq.wrapping_sub(1));
        }
        Ok(())
    }

    pub fn post(
        &mut self,
        method: u32,
        step: &[u8; STEP_BYTES],
        aux: &[f32; 128],
        sync_va: &[u32],
        sync_bytes: usize,
    ) -> Result<(), String> {
        self.post_inner(method, step, aux, sync_va, sync_bytes, [0u16; MAX_SYNC])
    }

    pub fn post_with_head(
        &mut self,
        method: u32,
        step: &[u8; STEP_BYTES],
        head: &Qwen4OutputHeadDesc,
        sync_va: &[u32],
        sync_lens: &[usize],
        slot_strides: &[usize],
    ) -> Result<(), String> {
        let mut aux_bytes = [0f32; 128];
        // SAFETY: `aux_bytes` is 512 bytes >= 64 bytes (`Qwen4OutputHeadDesc`).
        unsafe {
            std::ptr::copy_nonoverlapping(
                head.as_bytes().as_ptr(),
                aux_bytes.as_mut_ptr().cast::<u8>(),
                std::mem::size_of::<Qwen4OutputHeadDesc>(),
            );
        }
        let packed = pack_sync_lens(sync_va, sync_lens, slot_strides)?;
        let max_sync = sync_lens.iter().copied().max().unwrap_or(0);
        self.post_inner(method, step, &aux_bytes, sync_va, max_sync, packed)
    }

    pub fn post_ple_proj(
        &mut self,
        desc: &Qwen4PleProjDesc,
        emb: &[f32],
    ) -> Result<(), String> {
        if self.pause_posted {
            self.pause()?;
        }
        const MAX_H_OUT: usize = 4 * 2048;
        if emb.len() > MAX_H_OUT {
            return Err(format!(
                "step link: ple emb length {} exceeds mailbox capacity {}",
                emb.len(),
                MAX_H_OUT
            ));
        }
        let mut aux_bytes = [0f32; 128];
        // SAFETY: `aux_bytes` is 512 bytes >= 48 bytes (`Qwen4PleProjDesc`).
        unsafe {
            std::ptr::copy_nonoverlapping(
                desc.as_bytes().as_ptr(),
                aux_bytes.as_mut_ptr().cast::<u8>(),
                std::mem::size_of::<Qwen4PleProjDesc>(),
            );
            let m = self.mem;
            (*m).aux = aux_bytes;
            (&mut (*m).h_out)[..emb.len()].copy_from_slice(emb);
            (*m).n_sync = 0;
            (*m).sync_bytes = 0;
            (*m).method = STEP_LINK_PLE_PROJ;
            cache_write_back((*m).h_out.as_ptr().cast(), emb.len() * 4);
        }
        self.publish();
        if !self.shared.serving.load(Ordering::Acquire) {
            self.start_serving(self.seq.wrapping_sub(1));
        }
        Ok(())
    }

    pub fn post_output_head(
        &mut self,
        head: &Qwen4OutputHeadDesc,
        h_streams: &[f32],
    ) -> Result<(), String> {
        if self.pause_posted {
            self.pause()?;
        }
        const MAX_H_OUT: usize = 4 * 2048;
        if h_streams.len() > MAX_H_OUT {
            return Err(format!(
                "step link: h_streams length {} exceeds mailbox capacity {}",
                h_streams.len(),
                MAX_H_OUT
            ));
        }
        let mut aux_bytes = [0f32; 128];
        // SAFETY: `aux_bytes` is 512 bytes >= 64 bytes (`Qwen4OutputHeadDesc`).
        unsafe {
            std::ptr::copy_nonoverlapping(
                head.as_bytes().as_ptr(),
                aux_bytes.as_mut_ptr().cast::<u8>(),
                std::mem::size_of::<Qwen4OutputHeadDesc>(),
            );
            let m = self.mem;
            (*m).aux = aux_bytes;
            (&mut (*m).h_out)[..h_streams.len()].copy_from_slice(h_streams);
            (*m).n_sync = 0;
            (*m).sync_bytes = 0;
            (*m).method = STEP_LINK_OUTPUT_HEAD;
            cache_write_back((*m).h_out.as_ptr().cast(), h_streams.len() * 4);
        }
        self.publish();
        if !self.shared.serving.load(Ordering::Acquire) {
            self.start_serving(self.seq.wrapping_sub(1));
        }
        Ok(())
    }

    pub fn post_with_sync_lens(
        &mut self,
        method: u32,
        step: &[u8; STEP_BYTES],
        aux: &[f32; 128],
        sync_va: &[u32],
        sync_lens: &[usize],
        slot_strides: &[usize],
    ) -> Result<(), String> {
        let packed = pack_sync_lens(sync_va, sync_lens, slot_strides)?;
        let max_sync = sync_lens.iter().copied().max().unwrap_or(0);
        self.post_inner(method, step, aux, sync_va, max_sync, packed)
    }

    fn post_inner(
        &mut self,
        method: u32,
        step: &[u8; STEP_BYTES],
        aux: &[f32; 128],
        sync_va: &[u32],
        sync_bytes: usize,
        sync_len_128: [u16; MAX_SYNC],
    ) -> Result<(), String> {
        if self.pause_posted {
            self.pause()?;
        }
        if sync_va.len() > MAX_SYNC {
            return Err(format!("step link: {} slots to sync, limit {MAX_SYNC}", sync_va.len()));
        }
        // SAFETY: we own `mem`, and the DSP reads the request only after `cmd_seq` changes.
        // All 16 `sync_len_128` entries live at offset 80..112 (< `done_seq` at 1152) and are
        // written before `publish()` cleans and publishes `cmd_seq`, so no stale length survives.
        unsafe {
            let m = self.mem;
            (*m).step = *step;
            (*m).aux = *aux;
            (&mut (*m).sync_va)[..sync_va.len()].copy_from_slice(sync_va);
            (*m).sync_len_128 = sync_len_128;
            (*m).n_sync = sync_va.len() as u32;
            (*m).sync_bytes = sync_bytes as u32;
            (*m).method = method;
        }
        self.publish();
        if !self.shared.serving.load(Ordering::Acquire) {
            self.start_serving(self.seq.wrapping_sub(1));
        }
        Ok(())
    }

    fn publish(&mut self) {
        self.seq = self.seq.wrapping_add(1);
        cache_write_back(self.mem.cast(), std::mem::offset_of!(StepLinkMem, done_seq));
        // SAFETY: valid for the lifetime of the link.
        unsafe { (*self.mem).cmd_seq.store(self.seq, Ordering::Release) };
        cache_write_back(self.mem.cast(), 64);
    }

    pub(crate) fn finished(&self) -> bool {
        // SAFETY: valid for the lifetime of the link; the CPU never writes this line.
        unsafe {
            let done = &raw const (*self.mem).done_seq;
            cache_invalidate(done.cast(), 8);
            (*done).load(Ordering::Acquire) == self.seq
        }
    }

    fn wait_rc(&mut self) -> Result<i32, String> {
        let t0 = Instant::now();
        let mut spins = 0u32;
        while !self.finished() {
            spins = spins.wrapping_add(1);
            std::hint::spin_loop();
            if !spins.is_multiple_of(256) {
                continue;
            }
            if !self.shared.serving.load(Ordering::Acquire) && !self.finished() {
                if let Some(e) = self.shared.control.lock().unwrap().error.take() {
                    return Err(format!("step link: {e}"));
                }
                self.start_serving(self.seq.wrapping_sub(1));
            }
            if t0.elapsed() > TIMEOUT {
                return Err("step link: no answer from the DSP".into());
            }
        }
        // SAFETY: the DSP has finished writing this answer.
        Ok(unsafe { (*self.mem).rc })
    }

    pub fn wait(
        &mut self,
        stats: &mut [u64; 4],
        route: Option<&mut [u8; ROUTE_BYTES]>,
        h_out: &mut [f32],
    ) -> Result<(), String> {
        let rc = self.wait_rc()?;
        if rc != 0 {
            return Err(format!("step link: DSP step failed: {rc}"));
        }
        const MAX_H_OUT: usize = 4 * 2048;
        if h_out.len() > MAX_H_OUT {
            return Err(format!(
                "step link: h_out length {} exceeds mailbox capacity {}",
                h_out.len(),
                MAX_H_OUT
            ));
        }
        let out = std::mem::offset_of!(StepLinkMem, stats);
        let len = std::mem::offset_of!(StepLinkMem, h_out) - out + h_out.len() * 4;
        // SAFETY: the DSP has finished writing, and `h_out.len() <= MAX_H_OUT` is checked above.
        unsafe {
            cache_invalidate(self.mem.cast::<u8>().add(out), len);
            *stats = (*self.mem).stats;
            if let Some(r) = route {
                *r = (*self.mem).route;
            }
            h_out.copy_from_slice(&(&(*self.mem).h_out)[..h_out.len()]);
        }
        Ok(())
    }
}

impl Drop for StepLink {
    fn drop(&mut self) {
        let _ = self.pause();
        self.shared.control.lock().unwrap().quit = true;
        self.shared.wake.notify_one();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct RecordedStepLinkReq {
    pub method: u32,
    pub n_sync: u32,
    pub sync_bytes: u32,
    pub sync_va: Vec<u32>,
    pub sync_len_128: [u16; MAX_SYNC],
    pub step: [u8; STEP_BYTES],
}

#[cfg(test)]
pub(crate) fn fake_dsp_recorder(
    mem: usize,
    log: Arc<Mutex<Vec<RecordedStepLinkReq>>>,
) -> ServeFn {
    Box::new(move |[_va, mut last, _]| {
        let m = mem as *mut StepLinkMem;
        loop {
            // SAFETY: caller keeps the mailbox alive for the lifetime of `StepLink`.
            unsafe {
                let seq = (*m).cmd_seq.load(Ordering::Acquire);
                if seq == last {
                    std::thread::yield_now();
                    continue;
                }
                let method = (*m).method;
                let stop = method == STOP;
                if !stop {
                    if method == 8 || method == 9 || method == 14 || method == 15 {
                        let n_sync = (*m).n_sync;
                        let n = (n_sync as usize).min(MAX_SYNC);
                        log.lock().unwrap().push(RecordedStepLinkReq {
                            method,
                            n_sync,
                            sync_bytes: (*m).sync_bytes,
                            sync_va: (&(*m).sync_va)[..n].to_vec(),
                            sync_len_128: (*m).sync_len_128,
                            step: (*m).step,
                        });
                        (*m).rc = 0;
                    } else {
                        (*m).rc = RC_UNKNOWN_METHOD;
                    }
                    (*m).stats = [seq as u64, (*m).n_sync as u64, (*m).sync_bytes as u64, 0];
                }
                last = seq;
                (*m).done_seq.store(seq, Ordering::Release);
                if stop {
                    return Ok(());
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn fake_dsp(mem: usize, calls: Arc<AtomicUsize>, idle: Duration) -> ServeFn {
        Box::new(move |[va, mut last, _]| {
            assert_eq!(va, 0x1000);
            calls.fetch_add(1, Ordering::SeqCst);
            let m = mem as *mut StepLinkMem;
            let mut t = Instant::now();
            loop {
                // SAFETY: the test keeps the mailbox alive and follows the protocol.
                unsafe {
                    let seq = (*m).cmd_seq.load(Ordering::Acquire);
                    if seq == last {
                        if t.elapsed() > idle {
                            return Ok(());
                        }
                        std::thread::yield_now();
                        continue;
                    }
                    let stop = (*m).method == STOP;
                    if !stop {
                        (*m).rc = if (*m).method == 9 || (*m).method == 8 { 0 } else { RC_UNKNOWN_METHOD };
                        if (*m).method == 8 {
                            for i in 0..128 {
                                (*m).h_out[i] += (*m).aux[i];
                            }
                        } else {
                            for i in 0..128 {
                                (*m).h_out[i] = (*m).aux[i] + (*m).step[0] as f32;
                            }
                        }
                        (*m).stats = [seq as u64, (*m).n_sync as u64, (*m).sync_va[0] as u64, (*m).sync_bytes as u64];
                        (*m).route = [(*m).step[1]; ROUTE_BYTES];
                    }
                    last = seq;
                    (*m).done_seq.store(seq, Ordering::Release);
                    if stop {
                        return Ok(());
                    }
                }
                t = Instant::now();
            }
        })
    }

    fn mailbox() -> Box<StepLinkMem> {
        // SAFETY: all fields are plain numbers.
        unsafe { Box::new(std::mem::zeroed()) }
    }

    fn run_steps(link: &mut StepLink, n: usize, pause: Duration) {
        for i in 0..n {
            let mut step = [0u8; STEP_BYTES];
            step[0] = i as u8;
            step[1] = !(i as u8);
            let aux: [f32; 128] = std::array::from_fn(|k| (k * 1000 + i) as f32);
            link.post(9, &step, &aux, &[i as u32 + 7], 4096).unwrap();
            let (mut stats, mut route, mut h) = ([0; 4], [0; ROUTE_BYTES], [0.0; 128]);
            link.wait(&mut stats, Some(&mut route), &mut h).unwrap();
            assert_eq!(stats[1..], [1, i as u64 + 7, 4096]);
            assert!(route.iter().all(|&b| b == !(i as u8)));
            assert!(h.iter().zip(&aux).all(|(h, a)| *h == a + (i as u8) as f32));
            std::thread::sleep(pause);
        }
    }

    #[test]
    fn steps_share_one_call() {
        let mut mem = mailbox();
        let p: *mut StepLinkMem = &mut *mem;
        let calls = Arc::new(AtomicUsize::new(0));
        let mut link = unsafe { StepLink::new(p, 0x1000, fake_dsp(p as usize, calls.clone(), TIMEOUT)) }.unwrap();
        run_steps(&mut link, 2000, Duration::ZERO);
        drop(link);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn idle_call_is_restarted() {
        let mut mem = mailbox();
        let p: *mut StepLinkMem = &mut *mem;
        let calls = Arc::new(AtomicUsize::new(0));
        let idle = Duration::from_micros(200);
        let mut link = unsafe { StepLink::new(p, 0x1000, fake_dsp(p as usize, calls.clone(), idle)) }.unwrap();
        run_steps(&mut link, 1000, Duration::from_micros(150));
        std::thread::sleep(Duration::from_millis(5));
        run_steps(&mut link, 1, Duration::ZERO);
        drop(link);
        assert!(calls.load(Ordering::SeqCst) >= 2);
    }

    #[test]
    fn failures_are_reported() {
        let mut mem = mailbox();
        let p: *mut StepLinkMem = &mut *mem;
        let res = unsafe { StepLink::new(p, 0x1000, Box::new(|_| Err("no such method".into()))) };
        assert!(res.err().unwrap().contains("no such method"));

        let mut mem = mailbox();
        let p: *mut StepLinkMem = &mut *mem;
        let calls = Arc::new(AtomicUsize::new(0));
        let mut link = unsafe { StepLink::new(p, 0x1000, fake_dsp(p as usize, calls, TIMEOUT)) }.unwrap();
        assert!(link.post(9, &[0; STEP_BYTES], &[0.0; 128], &[0; 17], 1).is_err());
        link.post(3, &[0; STEP_BYTES], &[0.0; 128], &[], 0).unwrap();
        assert!(link.wait(&mut [0; 4], None, &mut []).unwrap_err().contains("-99"));
        run_steps(&mut link, 3, Duration::ZERO);
    }

    #[test]
    fn wait_rejects_oversized_h_out_before_invalidate() {
        let mut mem = mailbox();
        let p: *mut StepLinkMem = &mut *mem;
        let calls = Arc::new(AtomicUsize::new(0));
        let mut link =
            unsafe { StepLink::new(p, 0x1000, fake_dsp(p as usize, calls, TIMEOUT)) }.unwrap();
        let step = [0u8; STEP_BYTES];
        let aux = [0.0f32; 128];
        link.post(9, &step, &aux, &[], 0).unwrap();
        let mut stats = [0u64; 4];
        let mut oversized = vec![0.0f32; 4 * 2048 + 1];
        let err = link.wait(&mut stats, None, &mut oversized).unwrap_err();
        assert!(err.contains("exceeds mailbox capacity"), "unexpected err: {err}");
        run_steps(&mut link, 2, Duration::ZERO);
    }

    #[test]
    fn begin_pause_and_post_layer_start_work() {
        let mut mem = mailbox();
        let p: *mut StepLinkMem = &mut *mem;
        let calls = Arc::new(AtomicUsize::new(0));
        let mut link =
            unsafe { StepLink::new(p, 0x1000, fake_dsp(p as usize, calls.clone(), TIMEOUT)) }
                .unwrap();
        let desc = [3u8; 312];
        let aux = [2.0f32; 128];
        let h_in = [5.0f32; 128];
        link.post_layer_start(&desc, &aux, &h_in, true).unwrap();
        let (mut stats, mut route, mut la) = ([0u64; 4], [0u8; ROUTE_BYTES], [0.0f32; 128]);
        link.wait(&mut stats, Some(&mut route), &mut la).unwrap();
        assert!(la.iter().all(|&v| v == 7.0));
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        link.begin_pause();
        link.begin_pause();
        link.pause().unwrap();
        assert!(!link.is_serving());
        link.pause().unwrap();

        link.post_layer_start(&desc, &aux, &h_in, false).unwrap();
        link.wait(&mut stats, Some(&mut route), &mut []).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
}
