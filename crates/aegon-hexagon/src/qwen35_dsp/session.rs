use super::*;

pub struct Qwen35HexagonSession {
    pub model: Arc<Qwen35HexagonModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pub rope_delta: i64,
    pub(super) state_ptr: *mut u8,
    pub(super) state_size: usize,
    pub(super) state_dsp_va: u64,
    pub(super) snap_ptr: *mut u8,
    pub(super) snap_size: usize,
    pub(super) snap_dsp_va: u64,
    pub(super) moe: Option<Qwen35MoeSessionState>,
    pub(super) verify_pending_batch: usize,
    pub(super) cpu_pool: CpuPool,
    pub(super) h: Vec<f32>,
    pub(super) h_out: Vec<f32>,
    pub(super) norm_buf: Vec<f32>,
    pub(super) aux_buf: Vec<f32>,
    pub(super) act_q: Vec<i8>,
    pub(super) act_sc: Vec<f32>,
    pub(super) act_sum: Vec<i32>,
    pub(super) verify_h_in: Vec<f32>,
    pub(super) verify_h_out: Vec<f32>,
    pub(super) verify_norm: Vec<f32>,
    pub(super) verify_aux: Vec<f32>,
    pub(super) logits_batch: Vec<f32>,
    pub(super) logits_valid: bool,
    pub(super) prefill_hidden_window: usize,
    pub(super) prefill_hidden_first_pos: usize,
    pub(super) prefill_hidden_buf: Vec<f32>,
    pub(super) hex_argmax: bool,
    pub(super) hex_onecall: bool,
    pub(super) verify_top2: [crate::DspTop2; MAX_VERIFY_BATCH],
    pub(super) session_id: u64,
    pub(super) aux_hidden_layers: Vec<usize>,
    pub(super) aux_tap_cfg: AegonAuxTapCfg,
    pub(super) aux_tap_ptr: *mut u8,
    pub(super) aux_tap_size: usize,
    pub(super) aux_tap_dsp_va: u64,
    pub(super) aux_tap_max_rows: usize,
    pub(super) aux_tap_rows: usize,
    pub(super) aux_tap_host_synced: Cell<bool>,
    pub(super) profile: bool,
    pub(super) logits_hash: u64,
    pub(super) prof_steps: u64,
    pub logits: Vec<f32>,
}

pub(super) struct Qwen35VerifyProf {
    pub(super) pos0: usize,
    pub(super) b: usize,
    pub(super) emb_ms: f64,
    pub(super) dsp_wall_ms: f64,
    pub(super) dsp_ticks: u64,
    pub(super) dsp_cycles: u64,
    pub(super) sub_ticks: [u64; 3],
    pub(super) lm_ms: f64,
    pub(super) lm_dsp_ms: f64,
}

impl Qwen35VerifyProf {
    pub(super) fn emit(&self, extra_lm_ms: f64, argmax_ms: f64) {
        let dsp_kern_ms = crate::ticks_to_ms(self.dsp_ticks);
        let dsp_mhz = if self.dsp_ticks > 0 {
            (self.dsp_cycles as f64 / (self.dsp_ticks as f64 / 19_200_000.0)) / 1e6
        } else {
            0.0
        };
        eprintln!(
            "[qwen35 B={} pos={}] emb={:.1} dsp={:.1}({:.0}MHz) [dn={:.1} attn={:.1} mlp={:.1}] rpc={:.1} lm={:.1}(dsp={:.1}) argmax={:.2}",
            self.b,
            self.pos0,
            self.emb_ms,
            dsp_kern_ms,
            dsp_mhz,
            crate::ticks_to_ms(self.sub_ticks[0]),
            crate::ticks_to_ms(self.sub_ticks[1]),
            crate::ticks_to_ms(self.sub_ticks[2]),
            self.dsp_wall_ms - dsp_kern_ms,
            self.lm_ms + extra_lm_ms,
            self.lm_dsp_ms,
            argmax_ms,
        );
    }
}

impl Qwen35HexagonSession {
    pub fn new(model: Arc<Qwen35HexagonModel>, max_ctx: usize, cpu_threads: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let state_size = model.state_total_bytes;
        let state_ptr = model.rpc.alloc_rpcmem(state_size)?;
        unsafe { std::ptr::write_bytes(state_ptr, 0, state_size) };

        let mut state_dsp_va = 0u64;
        if let Ok(fd) = model.rpc.to_fd(state_ptr) {
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: state_ptr.cast(), n_len: state_size } }];
            let _ = model.rpc.invoke(model.dsp_handle, 6, 1, 0, &mut sync_args);
            if let Ok(rva) = model.rpc.map_static(fd, state_ptr as u64, state_size) {
                if rva != 0 && rva <= u32::MAX as u64 {
                    state_dsp_va = rva;
                } else if rva != 0 {
                    model.rpc.unmap_static(rva, state_size);
                }
            }
        }

        let n_thr = if cpu_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
        } else {
            cpu_threads
        };
        let hs = cfg.hidden_size;

        let moe = if let Some(ref moe_data) = model.moe {
            match Qwen35MoeSessionState::new(&model, moe_data) {
                Ok(m) => Some(m),
                Err(e) => {
                    if state_dsp_va != 0 {
                        model.rpc.unmap_static(state_dsp_va, state_size);
                    }
                    model.rpc.free_rpcmem(state_ptr);
                    return Err(e);
                }
            }
        } else {
            None
        };

        let aux_floats = if model.sliding_inv_freq.is_some() { 256 } else { 128 };
        let session_id = model.aux_tap_tracker.alloc_session_id();
        let max_verify_b = model.max_verify_batch;
        let effective_ctx = max_ctx.min(model.state_layout.kv_capacity);
        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            rope_delta: 0,
            state_ptr,
            state_size,
            state_dsp_va,
            snap_ptr: std::ptr::null_mut(),
            snap_size: 0,
            snap_dsp_va: 0,
            moe,
            verify_pending_batch: 0,
            cpu_pool: CpuPool::new(n_thr),
            h: vec![0.0f32; hs],
            h_out: vec![0.0f32; hs],
            norm_buf: vec![0.0f32; hs],
            aux_buf: vec![0.0f32; aux_floats],
            act_q: vec![0i8; hs],
            act_sc: vec![0.0f32; hs / 32],
            act_sum: vec![0i32; hs / 32],
            verify_h_in: Vec::new(),
            verify_h_out: Vec::new(),
            verify_norm: vec![0.0f32; max_verify_b * hs],
            verify_aux: Vec::new(),
            logits_batch: Vec::new(),
            logits_valid: false,
            prefill_hidden_window: 0,
            prefill_hidden_first_pos: 0,
            prefill_hidden_buf: Vec::new(),
            hex_argmax: crate::hex_argmax_enabled(),
            hex_onecall: crate::hex_onecall_enabled(),
            verify_top2: [crate::DspTop2::default(); MAX_VERIFY_BATCH],
            session_id,
            aux_hidden_layers: Vec::new(),
            aux_tap_cfg: AegonAuxTapCfg::default(),
            aux_tap_ptr: std::ptr::null_mut(),
            aux_tap_size: 0,
            aux_tap_dsp_va: 0,
            aux_tap_max_rows: 0,
            aux_tap_rows: 0,
            aux_tap_host_synced: Cell::new(false),
            profile: crate::dense_profile_enabled(),
            logits_hash: crate::DENSE_LOGITS_HASH_INIT,
            prof_steps: 0,
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    #[inline]
    pub fn pinned_bytes(&self) -> u64 {
        let moe_bytes = self.moe.as_ref().map_or(0u64, |m| {
            let sl = if m.step_link_mem.is_some() {
                align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096)
            } else {
                0
            };
            (m.expert_cache.total_bytes() as u64).saturating_add(sl)
        });
        self.model
            .model_pinned_bytes
            .saturating_add(self.state_size as u64)
            .saturating_add(self.snap_size as u64)
            .saturating_add(self.aux_tap_size as u64)
            .saturating_add(moe_bytes)
    }

    pub fn reset(&mut self) {
        if let Some(ref mut moe) = self.moe {
            let _ = moe.pause_step_link();
            moe.expert_cache.drain_prefetches();
        }
        self.pos = 0;
        self.rope_delta = 0;
        self.verify_pending_batch = 0;
        self.aux_tap_rows = 0;
        self.aux_tap_host_synced.set(false);
        self.logits_valid = false;
        self.logits.fill(0.0);
        self.verify_norm.fill(0.0);
        self.prefill_hidden_first_pos = 0;
        self.prefill_hidden_buf.clear();
        let mut drain_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut drain_args);
        unsafe { std::ptr::write_bytes(self.state_ptr, 0, self.state_size) };
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args);
    }

    #[inline]
    pub fn verify_hidden(&self, row: usize) -> &[f32] {
        let hs = self.model.cfg.hidden_size;
        &self.verify_norm[row * hs..(row + 1) * hs]
    }

    #[inline]
    pub fn set_prefill_hidden_window(&mut self, n: usize) {
        self.prefill_hidden_window = n;
        if n == 0 {
            self.prefill_hidden_buf.clear();
            self.prefill_hidden_first_pos = 0;
        }
    }

    #[inline]
    pub fn prefill_hidden(&self) -> (usize, &[f32]) {
        (self.prefill_hidden_first_pos, &self.prefill_hidden_buf)
    }

    #[inline]
    pub fn supports_aux_hidden(&self) -> bool {
        true
    }

    #[inline]
    pub fn aux_hidden_layers(&self) -> &[usize] {
        &self.aux_hidden_layers
    }

    pub(super) fn send_aux_tap_cfg(&self, cfg: &AegonAuxTapCfg) -> Result<(), String> {
        let pdesc = Qwen4PrefillDesc { op_code: 2, flags: 6, ..Default::default() };
        let mut dummy_out = 0u32;
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&pdesc as *const Qwen4PrefillDesc) as *mut c_void,
                    n_len: std::mem::size_of::<Qwen4PrefillDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (cfg as *const AegonAuxTapCfg) as *mut c_void,
                    n_len: std::mem::size_of::<AegonAuxTapCfg>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut dummy_out as *mut u32).cast(),
                    n_len: 4,
                },
            },
        ];
        self.model.rpc.invoke(self.model.dsp_handle, 16, 2, 1, &mut args)
    }

    pub(super) fn free_aux_tap_buf(&mut self) {
        if self.aux_tap_dsp_va != 0 {
            self.model.rpc.unmap_static(self.aux_tap_dsp_va, self.aux_tap_size);
            self.aux_tap_dsp_va = 0;
        }
        if !self.aux_tap_ptr.is_null() {
            self.model.rpc.free_rpcmem(self.aux_tap_ptr);
            self.aux_tap_ptr = std::ptr::null_mut();
        }
        self.aux_tap_size = 0;
        self.aux_tap_max_rows = 0;
    }

    #[inline]
    pub(super) fn ensure_aux_tap_active(&self) -> Result<(), String> {
        let desired = if self.aux_hidden_layers.is_empty() {
            None
        } else {
            Some(&self.aux_tap_cfg)
        };
        self.model
            .aux_tap_tracker
            .ensure_active(self.session_id, desired, |cfg| self.send_aux_tap_cfg(cfg))
    }

    pub fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        let n_layers = self.model.cfg.num_hidden_layers;
        if layers.len() > AEGON_AUX_TAP_MAX_LAYERS {
            return Err(format!(
                "set_aux_hidden_layers: {} layers exceeds Hexagon max {AEGON_AUX_TAP_MAX_LAYERS}",
                layers.len()
            ));
        }
        let mut seen = Vec::with_capacity(layers.len());
        for &l in layers {
            if l >= n_layers {
                return Err(format!(
                    "set_aux_hidden_layers: layer {l} >= num_hidden_layers {n_layers}"
                ));
            }
            if seen.contains(&l) {
                return Err(format!("set_aux_hidden_layers: duplicate layer {l}"));
            }
            seen.push(l);
        }

        self.model.ensure_dsp_active()?;
        self.model
            .aux_tap_tracker
            .release_if_owner(self.session_id, |cfg| self.send_aux_tap_cfg(cfg))?;
        self.free_aux_tap_buf();
        self.aux_hidden_layers.clear();
        self.aux_tap_cfg = AegonAuxTapCfg::default();
        self.aux_tap_rows = 0;
        self.aux_tap_host_synced.set(false);

        if seen.is_empty() {
            return Ok(());
        }

        let hs = self.model.cfg.hidden_size;
        let aux_dim = seen.len() * hs;
        let moe_max_b = self.moe.as_ref().map(|m| m.max_prefill_batch);
        let max_prefill_b = qwen35_prefill_max_batch(&self.model.cfg, moe_max_b);
        let env_override = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        let required_b = qwen35_prefill_batch_size(
            &self.model.cfg,
            self.model.hmx_on,
            moe_max_b,
            env_override,
        )
        .max(self.model.max_verify_batch);
        let desired_b = max_prefill_b
            .max(Q4_PREFILL_MAX_B)
            .max(self.model.max_verify_batch);

        let try_alloc_map = |rows: usize| -> Result<(*mut u8, usize, u64), String> {
            let tap_bytes = align_up((rows * aux_dim * 4) as u64, 4096) as usize;
            let ptr = self.model.rpc.alloc_rpcmem(tap_bytes)?;
            // SAFETY: freshly allocated RPCMEM buffer of `tap_bytes` bytes.
            unsafe { std::ptr::write_bytes(ptr, 0, tap_bytes) };
            let fd = match self.model.rpc.to_fd(ptr) {
                Ok(fd) => fd,
                Err(e) => {
                    self.model.rpc.free_rpcmem(ptr);
                    return Err(e);
                }
            };
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf {
                    pv: ptr.cast(),
                    n_len: tap_bytes,
                },
            }];
            let _ = self
                .model
                .rpc
                .invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args);
            match self.model.rpc.map_static(fd, ptr as u64, tap_bytes) {
                Ok(rva) if rva != 0 && rva.saturating_add(tap_bytes as u64) <= u32::MAX as u64 => {
                    Ok((ptr, tap_bytes, rva))
                }
                Ok(rva) => {
                    if rva != 0 {
                        self.model.rpc.unmap_static(rva, tap_bytes);
                    }
                    self.model.rpc.free_rpcmem(ptr);
                    Err(format!(
                        "failed to map {rows}-row ({:.2} MiB) Hexagon aux-hidden tap buffer into 32-bit DSP VA",
                        tap_bytes as f64 / 1048576.0
                    ))
                }
                Err(e) => {
                    self.model.rpc.free_rpcmem(ptr);
                    Err(e)
                }
            }
        };

        let (allocated_rows, ptr, tap_bytes, rva) = match try_alloc_map(desired_b) {
            Ok((p, sz, va)) => (desired_b, p, sz, va),
            Err(first_err) if required_b < desired_b => match try_alloc_map(required_b) {
                Ok((p, sz, va)) => (required_b, p, sz, va),
                Err(second_err) => {
                    return Err(format!(
                        "failed to map Hexagon aux-hidden tap buffer ({desired_b} rows: {first_err}; fallback {required_b} rows: {second_err})"
                    ));
                }
            },
            Err(first_err) => return Err(first_err),
        };

        let mut dsp_cfg = AegonAuxTapCfg {
            tap_buf_dsp_va: rva as u32,
            row_stride_f32: aux_dim as u32,
            hs: hs as u32,
            num_taps: seen.len() as u32,
            tap_layers: [0u32; AEGON_AUX_TAP_MAX_LAYERS],
        };
        for (i, &l) in seen.iter().enumerate() {
            dsp_cfg.tap_layers[i] = l as u32;
        }
        if let Err(e) = self
            .model
            .aux_tap_tracker
            .install(self.session_id, &dsp_cfg, |cfg| self.send_aux_tap_cfg(cfg))
        {
            self.model.rpc.unmap_static(rva, tap_bytes);
            self.model.rpc.free_rpcmem(ptr);
            return Err(e);
        }

        self.aux_hidden_layers = seen;
        self.aux_tap_cfg = dsp_cfg;
        self.aux_tap_ptr = ptr;
        self.aux_tap_size = tap_bytes;
        self.aux_tap_dsp_va = rva;
        self.aux_tap_max_rows = allocated_rows;
        Ok(())
    }

    pub(super) fn sync_aux_tap_to_host(&self, rows: usize) -> Result<(), String> {
        if rows == 0 || self.aux_tap_ptr.is_null() || self.aux_hidden_layers.is_empty() {
            return Ok(());
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        let bytes = (rows * aux_dim * 4).min(self.aux_tap_size);
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.aux_tap_ptr.cast(), n_len: bytes },
        }];
        self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)
    }

    pub fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        if self.aux_hidden_layers.is_empty()
            || self.aux_tap_ptr.is_null()
            || row >= self.aux_tap_rows
        {
            return &[];
        }
        if !self.aux_tap_host_synced.get()
            && self.sync_aux_tap_to_host(self.aux_tap_rows).is_ok()
        {
            self.aux_tap_host_synced.set(true);
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        let all = unsafe {
            std::slice::from_raw_parts(self.aux_tap_ptr as *const f32, self.aux_tap_rows * aux_dim)
        };
        &all[row * aux_dim..(row + 1) * aux_dim]
    }

    pub fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        if self.aux_hidden_layers.is_empty() || self.aux_tap_dsp_va == 0 || self.aux_tap_rows == 0
        {
            return None;
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        Some(AuxHiddenDeviceView {
            handle: self.aux_tap_dsp_va,
            byte_offset: 0,
            row_stride_bytes: aux_dim * 4,
            rows: self.aux_tap_rows,
            dtype: AuxHiddenDtype::F32,
        })
    }

    pub fn reserve_va_for_drafter(&mut self, drafter_va_bytes: usize) -> Result<(), String> {
        const RUNTIME_VA_HEADROOM: u64 = 16 * 1024 * 1024;
        if let (Some(moe_sess), Some(moe_data)) = (self.moe.as_mut(), self.model.moe.as_ref()) {
            moe_sess
                .reserve_va_for_drafter(&self.model, moe_data, drafter_va_bytes)
                .map(|_| ())
        } else {
            let needed = self
                .model
                .static_mapped_bytes
                .saturating_add(drafter_va_bytes as u64)
                .saturating_add(RUNTIME_VA_HEADROOM);
            if needed > HEXAGON_DENSE_MAPPED_RPCMEM_BYTES {
                return Err(format!(
                    "insufficient Hexagon CDSP VA for drafter: target static {:.1} MiB + drafter {:.1} MiB + 16 MiB headroom = {:.1} MiB > {:.1} MiB limit",
                    self.model.static_mapped_bytes as f64 / 1048576.0,
                    drafter_va_bytes as f64 / 1048576.0,
                    needed as f64 / 1048576.0,
                    HEXAGON_DENSE_MAPPED_RPCMEM_BYTES as f64 / 1048576.0,
                ));
            }
            Ok(())
        }
    }

    pub fn restore_drafter_va(&mut self) {
        if let (Some(moe_sess), Some(moe_data)) = (self.moe.as_mut(), self.model.moe.as_ref()) {
            moe_sess.restore_drafter_va(&self.model, moe_data);
        }
    }

}

impl KvStateHandoff for Qwen35HexagonSession {
    fn handoff_arch(&self) -> &'static str {
        "qwen35"
    }

    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;

        let state_slice = unsafe { std::slice::from_raw_parts(self.state_ptr, self.state_size) };
        let logits = if self.logits_valid { &self.logits[..] } else { &[] };
        let res = export_qwen35_state_from_bytes(&self.model.state_layout, state_slice, self.pos, logits, out);
        if res.is_ok() {
            out.rope_delta = self.rope_delta;
        }
        res
    }

    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        if self.pos > 0 {
            let mut drain_args = [RemoteArg {
                buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
            }];
            let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut drain_args);
        }
        let state_slice = unsafe { std::slice::from_raw_parts_mut(self.state_ptr, self.state_size) };
        import_qwen35_state_into_bytes(&self.model.state_layout, state_slice, self.max_ctx, st)?;

        let mut sync_args = [RemoteArg {
            buf: RemoteBuf { pv: self.state_ptr.cast(), n_len: self.state_size },
        }];
        if let Err(e) = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args) {
            self.reset();
            return Err(format!("Hexagon state cache sync failed during import_state: {e}"));
        }

        self.pos = st.pos;
        self.rope_delta = st.rope_delta;
        self.verify_pending_batch = 0;
        self.aux_tap_rows = 0;
        self.aux_tap_host_synced.set(false);
        if st.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        }
        Ok(())
    }
}

impl Drop for Qwen35HexagonSession {
    fn drop(&mut self) {
        if self.profile && self.prof_steps > 0 {
            eprintln!("[dense-prof] logits hash {:016x}", self.logits_hash);
        }
        if let Some(ref mut moe) = self.moe {
            moe.shutdown(&self.model.rpc, self.profile);
        }
        self.moe.take();
        if !self.aux_hidden_layers.is_empty() {
            let _ = self
                .model
                .aux_tap_tracker
                .release_if_owner(self.session_id, |cfg| self.send_aux_tap_cfg(cfg));
        }
        self.free_aux_tap_buf();
        if self.snap_dsp_va != 0 {
            self.model.rpc.unmap_static(self.snap_dsp_va, self.snap_size);
        }
        if !self.snap_ptr.is_null() {
            self.model.rpc.free_rpcmem(self.snap_ptr);
        }
        if self.state_dsp_va != 0 {
            self.model.rpc.unmap_static(self.state_dsp_va, self.state_size);
        }
        self.model.rpc.free_rpcmem(self.state_ptr);
    }
}

