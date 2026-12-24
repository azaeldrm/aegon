use std::sync::Arc;

use aegon_core::dory2::{Dory2KvMode, Dory2Region};
use aegon_core::handoff::{KvFormat, kv_q8_scale_offset};
use aegon_cpu::pool::CpuPool;

use crate::DspTop2;
use crate::fastrpc::{RemoteArg, RemoteBuf};

use super::budget::{check_dory2_hexagon_memory_fit, dory2_max_prefill_b};
use super::desc::{
    DORY2_HVX_PREFILL_B, DORY2_STEP_FLAG_ALL_NORM_OUT, DORY2_STEP_FLAG_COMPUTE_HEAD,
    DORY2_STEP_FLAG_KV_Q8, DORY2_STEP_FLAG_LM_HEAD_STRIPED, DORY2_STEP_FLAG_STATE_PROJ_STRIPED,
    DORY2_SUBOP_STEP, Dory2HexLayerSlot, Dory2HexStateLayout, Dory2LayerDesc, Dory2StepDesc,
    transpose_gdp_s_dsp_to_host, transpose_gdp_s_host_to_dsp,
};
use super::model::{Dory2HexagonModel, MappedBuf};

#[derive(Clone)]
enum HexSnapshotSlot {
    Gdp {
        conv_hist: Vec<f32>,
        s_mat: Vec<f32>,
    },
    Kv {
        k_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
    },
    SharedKvAlias(usize),
    Mlp,
}

#[derive(Clone)]
pub struct Dory2HexagonSnapshot {
    pos: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
    kv_format: KvFormat,
    slots: Vec<HexSnapshotSlot>,
    norm_buf: Vec<f32>,
    logits: Vec<f32>,
    logits_valid: bool,
    last_top2: DspTop2,
}

impl Dory2HexagonSnapshot {
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn loops(&self) -> usize {
        self.loops
    }

    pub fn kv_mode(&self) -> Dory2KvMode {
        self.kv_mode
    }
}

pub struct Dory2HexagonSession {
    pub model: Arc<Dory2HexagonModel>,
    pub max_ctx: usize,
    pub pos: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
    state_layout: Dory2HexStateLayout,
    state_buf: Option<MappedBuf>,
    unusable_reason: Option<String>,
    vlayers_buf: MappedBuf,
    cpu_pool: CpuPool,
    prefill_b: usize,
    h_batch: Vec<f32>,
    norm_buf: Vec<f32>,
    norm_batch: Vec<f32>,
    last_top2: DspTop2,
    last_stats: [u64; 23],
    logits_valid: bool,
    pub logits: Vec<f32>,
}

fn alloc_zeroed_state_buf(model: &Dory2HexagonModel, size: usize) -> Result<MappedBuf, String> {
    let (ptr, dsp_va) = model.backend.alloc_mapped(size)?;
    // SAFETY: `ptr` was just uniquely allocated by `alloc_mapped` for `size` bytes.
    unsafe { std::ptr::write_bytes(ptr, 0, size) };
    if let Err(e) = model.backend.sync_to_device(ptr, size) {
        model.backend.free_mapped(ptr, dsp_va, size);
        return Err(e);
    }
    Ok(MappedBuf { ptr, size, dsp_va })
}

fn build_vlayer_descs(
    model: &Dory2HexagonModel,
    state_layout: &Dory2HexStateLayout,
    loops: usize,
) -> Vec<Dory2LayerDesc> {
    let cfg = &model.cfg;
    let hs = cfg.hidden_size;
    let rank = cfg.adapter_rank;
    let total = cfg.virtual_layers(loops);
    let mut out = Vec::with_capacity(total);

    let mut push_vl = |l: usize, k: usize, cond_row: Option<usize>| {
        let vidx = out.len();
        debug_assert_eq!(vidx, cfg.virtual_index(l, k, loops));
        let tmpl = &model.layers[l];
        let mut d = tmpl.desc;
        if let Some(row) = cond_row {
            d.cond_gamma_off = tmpl.gamma_base_off + (row * hs * 4) as u32;
            d.cond_beta_off = tmpl.beta_base_off + (row * hs * 4) as u32;
            d.cond_gate_off = tmpl.gate_base_off + (row * hs * 4) as u32;
            d.cond_ag_off = tmpl.ag_base_off + (row * rank * 4) as u32;
        }
        match state_layout.slots[vidx] {
            Dory2HexLayerSlot::Gdp { conv_off, s_off } => {
                d.state0_off = conv_off as u32;
                d.state1_off = s_off as u32;
            }
            Dory2HexLayerSlot::Kv { k_off, v_off }
            | Dory2HexLayerSlot::SharedKvAlias { k_off, v_off, .. } => {
                d.state0_off = k_off as u32;
                d.state1_off = v_off as u32;
            }
            Dory2HexLayerSlot::Mlp => {}
        }
        out.push(d);
    };

    for l in 0..cfg.n_input_layers {
        push_vl(l, 0, None);
    }
    for k in 0..loops {
        let crow = cfg.cond_index(loops, k);
        for l in cfg.n_input_layers..cfg.n_input_layers + cfg.n_recurrent_layers {
            push_vl(l, k, Some(crow));
        }
    }
    let out_row = loops - 1;
    for l in cfg.n_input_layers + cfg.n_recurrent_layers..cfg.num_layers() {
        push_vl(l, 0, Some(out_row));
    }
    assert_eq!(out.len(), total);
    out
}

fn write_vlayers_to_buf(
    model: &Dory2HexagonModel,
    vlayers_buf: &MappedBuf,
    vlayers: &[Dory2LayerDesc],
) -> Result<(), String> {
    let bytes = std::mem::size_of_val(vlayers);
    if bytes > vlayers_buf.size {
        return Err(format!(
            "dory2 vlayers buffer overflow: {bytes} > {}",
            vlayers_buf.size
        ));
    }
    // SAFETY: `vlayers_buf.ptr` is uniquely owned and `bytes <= vlayers_buf.size`.
    unsafe {
        std::ptr::write_bytes(vlayers_buf.ptr, 0, vlayers_buf.size);
        std::ptr::copy_nonoverlapping(vlayers.as_ptr() as *const u8, vlayers_buf.ptr, bytes);
    }
    model.backend.sync_to_device(vlayers_buf.ptr, vlayers_buf.size)
}

fn kv_live_slice_copy(
    src_tensor: &[u8],
    fmt: KvFormat,
    n_kv: usize,
    cap: usize,
    hd: usize,
    pos: usize,
) -> Vec<u8> {
    if pos == 0 {
        return Vec::new();
    }
    match fmt {
        KvFormat::Q8G32 => {
            let sc_off = kv_q8_scale_offset(n_kv, cap, hd);
            let sc_row = (hd / 32) * 2;
            let q_len = n_kv * pos * hd;
            let sc_len = n_kv * pos * sc_row;
            let mut out = vec![0u8; q_len + sc_len];
            let (out_q, out_sc) = out.split_at_mut(q_len);
            let (src_q, src_sc) = src_tensor.split_at(sc_off);
            for h in 0..n_kv {
                let sq = h * cap * hd;
                let dq = h * pos * hd;
                out_q[dq..dq + pos * hd].copy_from_slice(&src_q[sq..sq + pos * hd]);
                let ss = h * cap * sc_row;
                let ds = h * pos * sc_row;
                out_sc[ds..ds + pos * sc_row].copy_from_slice(&src_sc[ss..ss + pos * sc_row]);
            }
            out
        }
        KvFormat::F16 => {
            let row_b = hd * 2;
            let mut out = vec![0u8; n_kv * pos * row_b];
            for h in 0..n_kv {
                let s = h * cap * row_b;
                let d = h * pos * row_b;
                out[d..d + pos * row_b].copy_from_slice(&src_tensor[s..s + pos * row_b]);
            }
            out
        }
    }
}

fn kv_live_slice_restore(
    src_packed: &[u8],
    dst_tensor: &mut [u8],
    fmt: KvFormat,
    n_kv: usize,
    cap: usize,
    hd: usize,
    pos: usize,
) -> Result<(), String> {
    if pos == 0 {
        return Ok(());
    }
    match fmt {
        KvFormat::Q8G32 => {
            let sc_off = kv_q8_scale_offset(n_kv, cap, hd);
            let sc_row = (hd / 32) * 2;
            let q_len = n_kv * pos * hd;
            let sc_len = n_kv * pos * sc_row;
            if src_packed.len() != q_len + sc_len {
                return Err("dory2 snapshot Q8 KV length mismatch".into());
            }
            let (in_q, in_sc) = src_packed.split_at(q_len);
            let (dst_q, dst_sc) = dst_tensor.split_at_mut(sc_off);
            for h in 0..n_kv {
                let sq = h * pos * hd;
                let dq = h * cap * hd;
                dst_q[dq..dq + pos * hd].copy_from_slice(&in_q[sq..sq + pos * hd]);
                let ss = h * pos * sc_row;
                let ds = h * cap * sc_row;
                dst_sc[ds..ds + pos * sc_row].copy_from_slice(&in_sc[ss..ss + pos * sc_row]);
            }
            Ok(())
        }
        KvFormat::F16 => {
            let row_b = hd * 2;
            if src_packed.len() != n_kv * pos * row_b {
                return Err("dory2 snapshot F16 KV length mismatch".into());
            }
            for h in 0..n_kv {
                let s = h * pos * row_b;
                let d = h * cap * row_b;
                dst_tensor[d..d + pos * row_b].copy_from_slice(&src_packed[s..s + pos * row_b]);
            }
            Ok(())
        }
    }
}

impl Dory2HexagonSession {
    pub fn new(
        model: Arc<Dory2HexagonModel>,
        max_ctx: usize,
        cpu_threads: usize,
    ) -> Result<Self, String> {
        let default_loops = model.cfg.default_loops;
        Self::with_options(model, max_ctx, cpu_threads, default_loops, Dory2KvMode::PerLoop)
    }

    pub fn with_options(
        model: Arc<Dory2HexagonModel>,
        max_ctx: usize,
        cpu_threads: usize,
        loops: usize,
        kv_mode: Dory2KvMode,
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        if max_ctx == 0 {
            return Err("dory2 max_ctx must be > 0".into());
        }
        if loops < 1 || loops > cfg.max_loops {
            return Err(format!(
                "dory2 loops {loops} out of range 1..={}",
                cfg.max_loops
            ));
        }

        let effective_ctx = max_ctx.min(model.max_ctx);
        let state_layout =
            Dory2HexStateLayout::from_config(cfg, effective_ctx, loops, kv_mode, model.kv_format);
        check_dory2_hexagon_memory_fit(
            cfg,
            model.static_model_bytes,
            model.vlayers_max_bytes,
            state_layout.total_bytes,
            effective_ctx,
            loops,
            kv_mode,
            model.kv_format,
        )?;

        let state_buf = alloc_zeroed_state_buf(&model, state_layout.total_bytes)?;
        let (vl_ptr, vl_va) = match model.backend.alloc_mapped(model.vlayers_max_bytes) {
            Ok(v) => v,
            Err(e) => {
                model
                    .backend
                    .free_mapped(state_buf.ptr, state_buf.dsp_va, state_buf.size);
                return Err(e);
            }
        };
        let vlayers_buf = MappedBuf {
            ptr: vl_ptr,
            size: model.vlayers_max_bytes,
            dsp_va: vl_va,
        };
        let vlayers = build_vlayer_descs(&model, &state_layout, loops);
        if let Err(e) = write_vlayers_to_buf(&model, &vlayers_buf, &vlayers) {
            model
                .backend
                .free_mapped(vlayers_buf.ptr, vlayers_buf.dsp_va, vlayers_buf.size);
            model
                .backend
                .free_mapped(state_buf.ptr, state_buf.dsp_va, state_buf.size);
            return Err(e);
        }

        let n_thr = if cpu_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        } else {
            cpu_threads
        };
        let hs = cfg.hidden_size;
        let max_b = dory2_max_prefill_b(cfg);
        let default_b = if model.hmx_on {
            max_b
        } else {
            max_b.min(DORY2_HVX_PREFILL_B)
        };
        let prefill_b = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_b)
            .clamp(1, max_b);

        Ok(Self {
            max_ctx: effective_ctx,
            pos: 0,
            loops,
            kv_mode,
            state_layout,
            state_buf: Some(state_buf),
            unusable_reason: None,
            vlayers_buf,
            cpu_pool: CpuPool::new(n_thr),
            prefill_b,
            h_batch: vec![0.0f32; prefill_b * hs],
            norm_buf: vec![0.0f32; hs],
            norm_batch: Vec::new(),
            last_top2: DspTop2::default(),
            last_stats: [0u64; 23],
            logits_valid: false,
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        })
    }

    pub fn loops(&self) -> usize {
        self.loops
    }

    pub fn kv_mode(&self) -> Dory2KvMode {
        self.kv_mode
    }

    pub fn virtual_layer_count(&self) -> usize {
        self.state_layout.slots.len()
    }

    fn ensure_usable(&self) -> Result<(), String> {
        if let Some(ref reason) = self.unusable_reason {
            return Err(reason.clone());
        }
        if self.state_buf.is_none() {
            return Err("dory2 hexagon session has no mapped state buffer".into());
        }
        Ok(())
    }

    fn state_buf_ref(&self) -> Result<&MappedBuf, String> {
        self.ensure_usable()?;
        self.state_buf
            .as_ref()
            .ok_or_else(|| "dory2 hexagon session has no mapped state buffer".into())
    }

    fn reconfigure_state(&mut self, loops: usize, kv_mode: Dory2KvMode) -> Result<(), String> {
        self.ensure_usable()?;
        if self.pos > 0 {
            return Err(format!(
                "cannot reconfigure dory2 state with non-empty history (pos={}); call reset() first",
                self.pos
            ));
        }
        let cfg = &self.model.cfg;
        let new_layout =
            Dory2HexStateLayout::from_config(cfg, self.max_ctx, loops, kv_mode, self.model.kv_format);
        check_dory2_hexagon_memory_fit(
            cfg,
            self.model.static_model_bytes,
            self.model.vlayers_max_bytes,
            new_layout.total_bytes,
            self.max_ctx,
            loops,
            kv_mode,
            self.model.kv_format,
        )?;
        let new_vlayers = build_vlayer_descs(&self.model, &new_layout, loops);
        let new_vlayers_bytes = std::mem::size_of_val(new_vlayers.as_slice());
        if new_vlayers_bytes > self.vlayers_buf.size {
            return Err(format!(
                "dory2 vlayers buffer overflow: {new_vlayers_bytes} > {}",
                self.vlayers_buf.size
            ));
        }

        let old_size = self.state_layout.total_bytes;
        if let Some(old_state) = self.state_buf.take() {
            self.model
                .backend
                .free_mapped(old_state.ptr, old_state.dsp_va, old_state.size);
        }

        let new_state = match alloc_zeroed_state_buf(&self.model, new_layout.total_bytes) {
            Ok(buf) => buf,
            Err(alloc_err) => match alloc_zeroed_state_buf(&self.model, old_size) {
                Ok(restored) => {
                    self.state_buf = Some(restored);
                    return Err(format!(
                        "dory2 hexagon reconfigure_state failed to allocate new state ({} bytes): {alloc_err}; restored previous state (loops={}, kv_mode={:?})",
                        new_layout.total_bytes, self.loops, self.kv_mode
                    ));
                }
                Err(restore_err) => {
                    let msg = format!(
                        "dory2 hexagon session unusable: reconfigure_state failed ({alloc_err}) and failed to restore previous state ({restore_err})"
                    );
                    self.unusable_reason = Some(msg.clone());
                    return Err(msg);
                }
            },
        };

        if let Err(vl_err) = write_vlayers_to_buf(&self.model, &self.vlayers_buf, &new_vlayers) {
            self.model
                .backend
                .free_mapped(new_state.ptr, new_state.dsp_va, new_state.size);
            let old_vlayers = build_vlayer_descs(&self.model, &self.state_layout, self.loops);
            let rollback_res =
                write_vlayers_to_buf(&self.model, &self.vlayers_buf, &old_vlayers).and_then(|()| {
                    alloc_zeroed_state_buf(&self.model, old_size).map(|buf| {
                        self.state_buf = Some(buf);
                    })
                });
            match rollback_res {
                Ok(()) => {
                    return Err(format!(
                        "dory2 hexagon reconfigure_state failed writing vlayers ({vl_err}); restored previous state (loops={}, kv_mode={:?})",
                        self.loops, self.kv_mode
                    ));
                }
                Err(rollback_err) => {
                    let msg = format!(
                        "dory2 hexagon session unusable: reconfigure_state failed writing vlayers ({vl_err}) and failed to restore previous vlayers/state ({rollback_err})"
                    );
                    self.unusable_reason = Some(msg.clone());
                    return Err(msg);
                }
            }
        }

        self.state_buf = Some(new_state);
        self.state_layout = new_layout;
        self.loops = loops;
        self.kv_mode = kv_mode;
        self.logits_valid = false;
        Ok(())
    }

    pub fn set_loops(&mut self, loops: usize) -> Result<(), String> {
        self.ensure_usable()?;
        let max_loops = self.model.cfg.max_loops;
        if loops < 1 || loops > max_loops {
            return Err(format!("dory2 loops {loops} out of range 1..={max_loops}"));
        }
        if loops == self.loops {
            return Ok(());
        }
        if self.pos > 0 {
            return Err(format!(
                "cannot change dory2 loops from {} to {loops} with non-empty history (pos={}); call reset() first",
                self.loops, self.pos
            ));
        }
        self.reconfigure_state(loops, self.kv_mode)
    }

    pub fn set_kv_mode(&mut self, kv_mode: Dory2KvMode) -> Result<(), String> {
        self.ensure_usable()?;
        if kv_mode == self.kv_mode {
            return Ok(());
        }
        if self.pos > 0 {
            return Err(format!(
                "cannot change dory2 kv_mode with non-empty history (pos={}); call reset() first",
                self.pos
            ));
        }
        self.reconfigure_state(self.loops, kv_mode)
    }

    pub fn reset(&mut self) {
        if let Some(ref state_buf) = self.state_buf {
            let _ = self
                .model
                .backend
                .sync_from_device(state_buf.ptr, state_buf.size);
            // SAFETY: `state_buf.ptr` is uniquely owned by this session for `state_buf.size` bytes.
            unsafe { std::ptr::write_bytes(state_buf.ptr, 0, state_buf.size) };
            let _ = self
                .model
                .backend
                .sync_to_device(state_buf.ptr, state_buf.size);
        }
        self.pos = 0;
        self.norm_buf.fill(0.0);
        self.logits.fill(0.0);
        self.logits_valid = false;
        self.last_top2 = DspTop2::default();
    }

    pub fn truncate(&mut self, new_pos: usize) -> Result<(), String> {
        self.ensure_usable()?;
        if new_pos > self.pos {
            return Err(format!(
                "cannot truncate dory2 session to {new_pos} beyond current pos {}",
                self.pos
            ));
        }
        if new_pos == self.pos {
            return Ok(());
        }
        Err(format!(
            "cannot truncate dory2 session from {} to {new_pos}: recurrent GDP/conv states cannot be truncated in place; use snapshot()/restore() or reset()",
            self.pos
        ))
    }

    pub fn gdp_state(&mut self, layer: usize, k: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.ensure_usable()?;
        let cfg = &self.model.cfg;
        if layer >= cfg.num_layers() {
            return Err(format!(
                "dory2 layer {layer} out of range 0..{}",
                cfg.num_layers()
            ));
        }
        match cfg.region(layer) {
            Dory2Region::Input | Dory2Region::Output if k != 0 => {
                return Err(format!(
                    "dory2 non-recurrent layer {layer} requires k == 0, got {k}"
                ));
            }
            Dory2Region::Recurrent if k >= self.loops => {
                return Err(format!(
                    "dory2 recurrent layer {layer} loop k={k} out of range 0..{}",
                    self.loops
                ));
            }
            _ => {}
        }
        let vidx = cfg.virtual_index(layer, k, self.loops);
        let (conv_off, s_off) = match self.state_layout.slots[vidx] {
            Dory2HexLayerSlot::Gdp { conv_off, s_off } => (conv_off, s_off),
            _ => return Err(format!("dory2 layer {layer} is not a GDP layer")),
        };
        let state_buf = self.state_buf_ref()?;
        self.model
            .backend
            .sync_from_device(state_buf.ptr, state_buf.size)?;
        // SAFETY: `state_buf.ptr` is uniquely owned and `sync_from_device` completed.
        let raw = unsafe { std::slice::from_raw_parts(state_buf.ptr, state_buf.size) };
        let conv_len = self.state_layout.conv_len;
        let s_len = self.state_layout.s_len;
        let mut conv_hist = vec![0.0f32; conv_len];
        for i in 0..conv_len {
            let b = &raw[conv_off + i * 4..conv_off + i * 4 + 4];
            conv_hist[i] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        let mut dsp_s = vec![0.0f32; s_len];
        for i in 0..s_len {
            let b = &raw[s_off + i * 4..s_off + i * 4 + 4];
            dsp_s[i] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        let mut host_s = vec![0.0f32; s_len];
        transpose_gdp_s_dsp_to_host(
            &dsp_s,
            &mut host_s,
            cfg.gdp_value_heads,
            cfg.gdp_value_dim,
            cfg.gdp_key_dim,
        );
        Ok((conv_hist, host_s))
    }

    pub fn snapshot(&mut self) -> Result<Dory2HexagonSnapshot, String> {
        let state_buf = self.state_buf_ref()?;
        let state_ptr = state_buf.ptr;
        let state_size = state_buf.size;
        let cfg = &self.model.cfg;
        self.model.backend.sync_from_device(state_ptr, state_size)?;
        // SAFETY: `state_ptr` is uniquely owned and `sync_from_device` completed.
        let raw = unsafe { std::slice::from_raw_parts(state_ptr, state_size) };
        let conv_len = self.state_layout.conv_len;
        let s_len = self.state_layout.s_len;
        let kv_bytes = self.state_layout.kv_tensor_bytes;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let cap = self.state_layout.kv_capacity;
        let fmt = self.state_layout.kv_format;
        let pos = self.pos;

        let mut dsp_s_tmp = vec![0.0f32; s_len];
        let mut slots = Vec::with_capacity(self.state_layout.slots.len());
        for &slot in &self.state_layout.slots {
            match slot {
                Dory2HexLayerSlot::Gdp { conv_off, s_off } => {
                    let mut conv_hist = vec![0.0f32; conv_len];
                    for i in 0..conv_len {
                        let b = &raw[conv_off + i * 4..conv_off + i * 4 + 4];
                        conv_hist[i] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                    for i in 0..s_len {
                        let b = &raw[s_off + i * 4..s_off + i * 4 + 4];
                        dsp_s_tmp[i] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                    let mut s_mat = vec![0.0f32; s_len];
                    transpose_gdp_s_dsp_to_host(
                        &dsp_s_tmp,
                        &mut s_mat,
                        cfg.gdp_value_heads,
                        cfg.gdp_value_dim,
                        cfg.gdp_key_dim,
                    );
                    slots.push(HexSnapshotSlot::Gdp { conv_hist, s_mat });
                }
                Dory2HexLayerSlot::Kv { k_off, v_off } => {
                    let k_bytes = kv_live_slice_copy(
                        &raw[k_off..k_off + kv_bytes],
                        fmt,
                        n_kv,
                        cap,
                        hd,
                        pos,
                    );
                    let v_bytes = kv_live_slice_copy(
                        &raw[v_off..v_off + kv_bytes],
                        fmt,
                        n_kv,
                        cap,
                        hd,
                        pos,
                    );
                    slots.push(HexSnapshotSlot::Kv { k_bytes, v_bytes });
                }
                Dory2HexLayerSlot::SharedKvAlias { base_vidx, .. } => {
                    slots.push(HexSnapshotSlot::SharedKvAlias(base_vidx));
                }
                Dory2HexLayerSlot::Mlp => slots.push(HexSnapshotSlot::Mlp),
            }
        }

        Ok(Dory2HexagonSnapshot {
            pos,
            loops: self.loops,
            kv_mode: self.kv_mode,
            kv_format: fmt,
            slots,
            norm_buf: self.norm_buf.clone(),
            logits: self.logits.clone(),
            logits_valid: self.logits_valid,
            last_top2: self.last_top2,
        })
    }

    pub fn restore(&mut self, snap: &Dory2HexagonSnapshot) -> Result<(), String> {
        self.ensure_usable()?;
        if snap.pos > self.max_ctx {
            return Err(format!(
                "cannot restore dory2 snapshot pos {} > max_ctx {}",
                snap.pos, self.max_ctx
            ));
        }
        if snap.loops != self.loops {
            return Err(format!(
                "cannot restore dory2 snapshot with loops={} into session with loops={}",
                snap.loops, self.loops
            ));
        }
        if snap.kv_mode != self.kv_mode {
            return Err(format!(
                "cannot restore dory2 snapshot with kv_mode={:?} into session with kv_mode={:?}",
                snap.kv_mode, self.kv_mode
            ));
        }
        if snap.kv_format != self.state_layout.kv_format {
            return Err(format!(
                "cannot restore dory2 snapshot with kv_format={:?} into session with kv_format={:?}",
                snap.kv_format, self.state_layout.kv_format
            ));
        }
        if snap.slots.len() != self.state_layout.slots.len()
            || snap.norm_buf.len() != self.norm_buf.len()
            || snap.logits.len() != self.logits.len()
        {
            return Err("dory2 snapshot does not match session model shape".into());
        }

        let cfg = &self.model.cfg;
        let conv_len = self.state_layout.conv_len;
        let s_len = self.state_layout.s_len;
        for (&dst_slot, src_slot) in self.state_layout.slots.iter().zip(snap.slots.iter()) {
            match (dst_slot, src_slot) {
                (Dory2HexLayerSlot::Gdp { .. }, HexSnapshotSlot::Gdp { conv_hist, s_mat }) => {
                    if conv_hist.len() != conv_len || s_mat.len() != s_len {
                        return Err("dory2 snapshot GDP state length mismatch".into());
                    }
                }
                (Dory2HexLayerSlot::Kv { .. }, HexSnapshotSlot::Kv { .. }) => {}
                (
                    Dory2HexLayerSlot::SharedKvAlias { base_vidx: a, .. },
                    HexSnapshotSlot::SharedKvAlias(b),
                ) if a == *b => {}
                (Dory2HexLayerSlot::Mlp, HexSnapshotSlot::Mlp) => {}
                _ => return Err("dory2 snapshot slot kind mismatch".into()),
            }
        }

        let state_buf = self.state_buf_ref()?;
        let state_ptr = state_buf.ptr;
        let state_size = state_buf.size;
        self.model.backend.sync_from_device(state_ptr, state_size)?;
        // SAFETY: `state_ptr` is uniquely owned and drained from DSP L2.
        let raw = unsafe { std::slice::from_raw_parts_mut(state_ptr, state_size) };
        let kv_bytes = self.state_layout.kv_tensor_bytes;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let cap = self.state_layout.kv_capacity;
        let fmt = self.state_layout.kv_format;
        let mut dsp_s_tmp = vec![0.0f32; s_len];

        for (&dst_slot, src_slot) in self.state_layout.slots.iter().zip(snap.slots.iter()) {
            match (dst_slot, src_slot) {
                (
                    Dory2HexLayerSlot::Gdp { conv_off, s_off },
                    HexSnapshotSlot::Gdp { conv_hist, s_mat },
                ) => {
                    for (i, &val) in conv_hist.iter().enumerate() {
                        raw[conv_off + i * 4..conv_off + i * 4 + 4]
                            .copy_from_slice(&val.to_le_bytes());
                    }
                    transpose_gdp_s_host_to_dsp(
                        s_mat,
                        &mut dsp_s_tmp,
                        cfg.gdp_value_heads,
                        cfg.gdp_value_dim,
                        cfg.gdp_key_dim,
                    );
                    for (i, &val) in dsp_s_tmp.iter().enumerate() {
                        raw[s_off + i * 4..s_off + i * 4 + 4]
                            .copy_from_slice(&val.to_le_bytes());
                    }
                }
                (
                    Dory2HexLayerSlot::Kv { k_off, v_off },
                    HexSnapshotSlot::Kv { k_bytes, v_bytes },
                ) => {
                    kv_live_slice_restore(
                        k_bytes,
                        &mut raw[k_off..k_off + kv_bytes],
                        fmt,
                        n_kv,
                        cap,
                        hd,
                        snap.pos,
                    )?;
                    kv_live_slice_restore(
                        v_bytes,
                        &mut raw[v_off..v_off + kv_bytes],
                        fmt,
                        n_kv,
                        cap,
                        hd,
                        snap.pos,
                    )?;
                }
                _ => {}
            }
        }
        self.model.backend.sync_to_device(state_ptr, state_size)?;

        self.pos = snap.pos;
        self.norm_buf.copy_from_slice(&snap.norm_buf);
        self.logits.copy_from_slice(&snap.logits);
        self.logits_valid = snap.logits_valid;
        self.last_top2 = snap.last_top2;
        Ok(())
    }

    pub fn last_hidden(&self) -> &[f32] {
        &self.norm_buf
    }

    pub fn last_top2(&self) -> DspTop2 {
        self.last_top2
    }

    pub fn prefill_chunk_size(&self) -> usize {
        self.prefill_b
    }

    pub fn last_step_stats(&self) -> [u64; 23] {
        self.last_stats
    }

    pub fn read_logits(&mut self) -> Result<&[f32], String> {
        self.ensure_usable()?;
        if !self.logits_valid {
            self.model
                .lm_head_logits(&self.cpu_pool, &self.norm_buf, &mut self.logits)?;
            self.logits_valid = true;
        }
        Ok(&self.logits)
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), String> {
        if self.pos.saturating_add(tokens.len()) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let vocab = self.model.cfg.vocab_size;
        for (i, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= vocab {
                return Err(format!("dory2 token[{i}]={tok} out of range 0..{vocab}"));
            }
        }
        Ok(())
    }

    fn run_dsp_chunk(
        &mut self,
        tokens: &[u32],
        compute_head: bool,
        all_norm_out: bool,
    ) -> Result<[u64; 23], String> {
        let state_dsp_va = self.state_buf_ref()?.dsp_va as u32;
        let b = tokens.len();
        debug_assert!((1..=self.prefill_b).contains(&b));
        self.model.ensure_dsp_active()?;

        let cfg = &self.model.cfg;
        let hs = cfg.hidden_size;
        if self.h_batch.len() < b * hs {
            self.h_batch.resize(b * hs, 0.0);
        }
        if all_norm_out && self.norm_batch.len() < b * hs {
            self.norm_batch.resize(b * hs, 0.0);
        }
        for (t, &tok) in tokens.iter().enumerate() {
            self.model
                .embed_token(tok, &mut self.h_batch[t * hs..(t + 1) * hs])?;
        }

        let mut flags = 0u32;
        if self.state_layout.kv_format == KvFormat::Q8G32 {
            flags |= DORY2_STEP_FLAG_KV_Q8;
        }
        if self.model.lm_head_striped {
            flags |= DORY2_STEP_FLAG_LM_HEAD_STRIPED;
        }
        if self.model.seam_offs.state_proj_striped {
            flags |= DORY2_STEP_FLAG_STATE_PROJ_STRIPED;
        }
        if compute_head {
            flags |= DORY2_STEP_FLAG_COMPUTE_HEAD;
        }
        if all_norm_out {
            flags |= DORY2_STEP_FLAG_ALL_NORM_OUT;
        }

        let lm_va = self.model.lm_head.as_ref().map_or(0u32, |b| b.dsp_va as u32);
        let so = &self.model.seam_offs;
        let mut desc = Dory2StepDesc {
            subop: DORY2_SUBOP_STEP,
            flags,
            batch: b as u32,
            pos0: self.pos as u32,
            loops: self.loops as u32,
            n_input_layers: cfg.n_input_layers as u32,
            n_recurrent_layers: cfg.n_recurrent_layers as u32,
            n_output_layers: cfg.n_output_layers as u32,
            hidden_size: hs as u32,
            intermediate_size: cfg.intermediate_size as u32,
            vocab_size: cfg.vocab_size as u32,
            num_heads: cfg.num_attention_heads as u32,
            num_kv_heads: cfg.num_key_value_heads as u32,
            head_dim: cfg.head_dim as u32,
            kv_capacity: self.state_layout.kv_capacity as u32,
            gdp_value_heads: cfg.gdp_value_heads as u32,
            gdp_value_dim: cfg.gdp_value_dim as u32,
            gdp_key_heads: cfg.gdp_key_heads as u32,
            gdp_key_dim: cfg.gdp_key_dim as u32,
            gdp_writes: cfg.gdp_writes as u32,
            conv_kernel: cfg.conv_kernel as u32,
            adapter_rank: cfg.adapter_rank as u32,
            max_loops: cfg.max_loops as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            vlayers_dsp_va: self.vlayers_buf.dsp_va as u32,
            state_dsp_va,
            seam_dsp_va: self.model.seam.dsp_va as u32,
            entry_norm_off: so.entry_norm_off,
            base_alpha_off: so.base_alpha_off,
            entry_gamma_off: so.entry_gamma_off,
            entry_beta_off: so.entry_beta_off,
            input_mix_off: so.input_mix_off,
            exit_gate_off: so.exit_gate_off,
            state_proj_qs_off: so.state_proj_qs_off,
            state_proj_hi_off: so.state_proj_hi_off,
            state_proj_sc_off: so.state_proj_sc_off,
            state_proj_bias_off: so.state_proj_bias_off,
            state_proj_dtype: so.state_proj_dtype_pack,
            output_norm_off: so.output_norm_off,
            lm_head_dsp_va: lm_va,
            lm_head_sc_off: self.model.lm_head_sc_off,
            lm_head_had_log2: self.model.lm_head_had_log2,
        };

        let norm_slice: &mut [f32] = if all_norm_out {
            &mut self.norm_batch[..b * hs]
        } else {
            &mut self.norm_buf[..hs]
        };
        let mut top2 = DspTop2::default();
        let mut stats = [0u64; 23];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut desc as *mut Dory2StepDesc).cast(),
                    n_len: std::mem::size_of::<Dory2StepDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.h_batch.as_mut_ptr().cast(),
                    n_len: b * hs * std::mem::size_of::<f32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: norm_slice.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(norm_slice),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut top2 as *mut DspTop2).cast(),
                    n_len: std::mem::size_of::<DspTop2>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&stats),
                },
            },
        ];

        self.model.backend.invoke_dory2_step(&mut args)?;
        if all_norm_out {
            self.norm_buf
                .copy_from_slice(&self.norm_batch[(b - 1) * hs..b * hs]);
        }
        self.last_top2 = top2;
        self.last_stats = stats;
        self.logits_valid = false;
        self.pos += b;
        Ok(stats)
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        self.ensure_usable()?;
        self.validate_tokens(&[token_id])?;
        let _ = self.run_dsp_chunk(&[token_id], false, false)?;
        if compute_logits {
            self.model
                .lm_head_logits(&self.cpu_pool, &self.norm_buf, &mut self.logits)?;
            self.logits_valid = true;
        }
        Ok(())
    }

    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        self.ensure_usable()?;
        self.validate_tokens(&[token_id])?;
        if self.model.has_dsp_lm_head() {
            let _ = self.run_dsp_chunk(&[token_id], true, false)?;
            if (self.last_top2.flags & 1) == 0 && self.last_top2.best_bits != 0xff80_0000 {
                return Ok(self.last_top2.best_id);
            }
        } else {
            let _ = self.run_dsp_chunk(&[token_id], false, false)?;
        }
        let logits = self.read_logits()?;
        Ok(crate::gemma4_dsp::argmax_raw(logits))
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.ensure_usable()?;
        if tokens.is_empty() {
            return Ok(());
        }
        self.validate_tokens(tokens)?;
        let profile = crate::dense_profile_enabled();
        let t_all = if profile {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut acc = [0u64; 23];
        let mut chunks = 0usize;
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.prefill_b);
            let is_last = off + take == tokens.len();
            let st = self.run_dsp_chunk(&tokens[off..off + take], is_last && self.model.has_dsp_lm_head(), false)?;
            if profile {
                for (a, &v) in acc.iter_mut().zip(st.iter()) {
                    *a = a.saturating_add(v);
                }
                chunks += 1;
            }
            off += take;
        }
        if let Some(t0) = t_all {
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let ms = crate::ticks_to_ms;
            eprintln!(
                "[dory2 prefill n={} chunks={} b={} K={}] wall={:.1} dsp={:.1} ms | gdp={:.1} (mat={:.1} conv={:.1} recur={:.1} [p={:.1} c={:.1} n={:.1}]) attn={:.1} (mat={:.1} exp={:.1} hmx={:.1} sm={:.1} rest={:.1}) mlp={:.1} (up={:.1} act={:.1} dn={:.1}) cond={:.1} head={:.1} | hmx: ran={} fallback={}",
                tokens.len(),
                chunks,
                self.prefill_b,
                self.loops,
                wall_ms,
                ms(acc[1]),
                ms(acc[2]),
                ms(acc[9]),
                ms(acc[10]),
                ms(acc[11]),
                ms(acc[20]),
                ms(acc[21]),
                ms(acc[22]),
                ms(acc[3]),
                ms(acc[12]),
                ms(acc[13]),
                ms(acc[14]),
                ms(acc[15]),
                ms(acc[16]),
                ms(acc[4]),
                ms(acc[17]),
                ms(acc[18]),
                ms(acc[19]),
                ms(acc[5]),
                ms(acc[6]),
                acc[7],
                acc[8],
            );
        }
        Ok(())
    }

    pub fn prefill_tokens_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.ensure_usable()?;
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_tokens(tokens)?;
        let vocab = self.model.cfg.vocab_size;
        let hs = self.model.cfg.hidden_size;
        let mut out = vec![0.0f32; tokens.len() * vocab];
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.prefill_b);
            let _ = self.run_dsp_chunk(&tokens[off..off + take], false, true)?;
            for t in 0..take {
                self.model.lm_head_logits(
                    &self.cpu_pool,
                    &self.norm_batch[t * hs..(t + 1) * hs],
                    &mut out[(off + t) * vocab..(off + t + 1) * vocab],
                )?;
            }
            off += take;
        }
        self.logits
            .copy_from_slice(&out[(tokens.len() - 1) * vocab..tokens.len() * vocab]);
        self.logits_valid = true;
        Ok(out)
    }
}

impl Drop for Dory2HexagonSession {
    fn drop(&mut self) {
        self.model
            .backend
            .free_mapped(self.vlayers_buf.ptr, self.vlayers_buf.dsp_va, self.vlayers_buf.size);
        if let Some(state_buf) = self.state_buf.take() {
            self.model
                .backend
                .free_mapped(state_buf.ptr, state_buf.dsp_va, state_buf.size);
        }
    }
}
