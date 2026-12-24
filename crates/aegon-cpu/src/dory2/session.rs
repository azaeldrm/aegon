use std::sync::Arc;

use aegon_core::dory2::{Dory2Config, Dory2KvMode, Dory2LayerKind, Dory2Region};

use crate::kernels::{rmsnorm, rmsnorm_noscale};
use crate::pool::CpuPool;

use super::model::{Dory2CpuModel, LayerMixer};
use super::{
    ActScratch, gdp_key_head_for_value_head, gdp_recurrence_step, linear_view_pool, sigmoid, silu,
    softplus,
};

#[derive(Clone)]
struct Dory2GdpState {
    conv_hist: Vec<f32>,
    s_mat: Vec<f32>,
}

#[derive(Clone)]
struct Dory2KvCache {
    kv_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl Dory2KvCache {
    fn new(max_ctx: usize, kv_dim: usize) -> Self {
        let len = max_ctx * kv_dim;
        Self {
            kv_dim,
            k: vec![0.0f32; len],
            v: vec![0.0f32; len],
        }
    }

    fn write_pos(&mut self, pos: usize, k_new: &[f32], v_new: &[f32]) {
        let off = pos * self.kv_dim;
        self.k[off..off + self.kv_dim].copy_from_slice(k_new);
        self.v[off..off + self.kv_dim].copy_from_slice(v_new);
    }
}

enum VirtualLayerState {
    Gdp(Dory2GdpState),
    Kv(Dory2KvCache),
    SharedKvAlias(usize),
    Mlp,
}

#[derive(Clone)]
enum SnapshotSlot {
    Gdp { conv_hist: Vec<f32>, s_mat: Vec<f32> },
    Kv { k: Vec<f32>, v: Vec<f32> },
    SharedKvAlias(usize),
    Mlp,
}

#[derive(Clone)]
pub struct Dory2CpuSnapshot {
    pos: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
    slots: Vec<SnapshotSlot>,
    h: Vec<f32>,
    norm_buf: Vec<f32>,
    logits: Vec<f32>,
}

impl Dory2CpuSnapshot {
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

struct SessionScratch {
    x_buf: Vec<f32>,
    y_buf: Vec<f32>,
    ad_down_buf: Vec<f32>,
    ad_up_buf: Vec<f32>,
    state_proj_buf: Vec<f32>,
    mlp_buf: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_out_buf: Vec<f32>,
    scores_buf: Vec<f32>,
    gdp_in_buf: Vec<f32>,
    conv_out_buf: Vec<f32>,
    gdp_decay_buf: Vec<f32>,
    gdp_out_buf: Vec<f32>,
    gdp_norm_buf: Vec<f32>,
    act: ActScratch,
}

impl SessionScratch {
    fn new(cfg: &Dory2Config, max_ctx: usize) -> Self {
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let vd = cfg.gdp_value_total();
        let rank = cfg.adapter_rank;
        let max_k = hs.max(inter).max(q_dim).max(vd).max(rank);
        Self {
            x_buf: vec![0.0f32; hs],
            y_buf: vec![0.0f32; hs],
            ad_down_buf: vec![0.0f32; rank.max(1)],
            ad_up_buf: vec![0.0f32; hs],
            state_proj_buf: vec![0.0f32; hs],
            mlp_buf: vec![0.0f32; inter],
            q_buf: vec![0.0f32; q_dim],
            k_buf: vec![0.0f32; kv_dim],
            v_buf: vec![0.0f32; kv_dim],
            attn_out_buf: vec![0.0f32; q_dim],
            scores_buf: vec![0.0f32; max_ctx],
            gdp_in_buf: vec![0.0f32; cfg.gdp_in_rows()],
            conv_out_buf: vec![0.0f32; cfg.conv_channels()],
            gdp_decay_buf: vec![0.0f32; cfg.gdp_value_heads],
            gdp_out_buf: vec![0.0f32; vd],
            gdp_norm_buf: vec![0.0f32; vd],
            act: ActScratch::new(max_k),
        }
    }
}

fn alloc_virtual_states(
    cfg: &Dory2Config,
    max_ctx: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
) -> Vec<VirtualLayerState> {
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let conv_len = cfg.conv_state_len();
    let s_len = cfg.gdp_state_len();
    let total = cfg.virtual_layers(loops);
    let mut states = Vec::with_capacity(total);

    let push_slot = |states: &mut Vec<VirtualLayerState>, layer: usize, k: usize| {
        match cfg.layer_kinds[layer] {
            Dory2LayerKind::Gdp => states.push(VirtualLayerState::Gdp(Dory2GdpState {
                conv_hist: vec![0.0f32; conv_len],
                s_mat: vec![0.0f32; s_len],
            })),
            Dory2LayerKind::Attention => {
                if cfg.region(layer) == Dory2Region::Recurrent
                    && kv_mode == Dory2KvMode::LastLoop
                    && k > 0
                {
                    let base = cfg.virtual_index(layer, 0, loops);
                    states.push(VirtualLayerState::SharedKvAlias(base));
                } else {
                    states.push(VirtualLayerState::Kv(Dory2KvCache::new(max_ctx, kv_dim)));
                }
            }
            Dory2LayerKind::Mlp => states.push(VirtualLayerState::Mlp),
        }
    };

    for l in 0..cfg.n_input_layers {
        debug_assert_eq!(states.len(), cfg.virtual_index(l, 0, loops));
        push_slot(&mut states, l, 0);
    }
    for k in 0..loops {
        for l in cfg.n_input_layers..cfg.n_input_layers + cfg.n_recurrent_layers {
            debug_assert_eq!(states.len(), cfg.virtual_index(l, k, loops));
            push_slot(&mut states, l, k);
        }
    }
    for l in cfg.n_input_layers + cfg.n_recurrent_layers..cfg.num_layers() {
        debug_assert_eq!(states.len(), cfg.virtual_index(l, 0, loops));
        push_slot(&mut states, l, 0);
    }
    assert_eq!(states.len(), total);
    states
}

#[allow(clippy::too_many_arguments)]
fn run_layer_token(
    pool: &CpuPool,
    model: &Dory2CpuModel,
    loops: usize,
    states: &mut [VirtualLayerState],
    sc: &mut SessionScratch,
    layer: usize,
    k_loop: usize,
    cond_row: Option<usize>,
    token_pos: usize,
    h: &mut [f32],
) -> Result<(), String> {
    let cfg = &model.cfg;
    let hs = cfg.hidden_size;
    let lw = &model.layers[layer];

    rmsnorm(h, &lw.norm, cfg.rms_norm_eps, &mut sc.x_buf);

    if let (Some(cond), Some(row)) = (&lw.cond, cond_row) {
        let gamma = &cond.gamma[row * hs..(row + 1) * hs];
        let beta = &cond.beta[row * hs..(row + 1) * hs];
        for j in 0..hs {
            sc.x_buf[j] = sc.x_buf[j] * (1.0 + gamma[j]) + beta[j];
        }
        let rank = cfg.adapter_rank;
        linear_view_pool(
            pool,
            model.weights.matrix(&cond.down_name)?,
            cond.down_had,
            &sc.x_buf,
            &mut sc.act,
            &mut sc.ad_down_buf[..rank],
        );
        let ag = &cond.adapter_gate[row * rank..(row + 1) * rank];
        for r in 0..rank {
            sc.ad_down_buf[r] *= ag[r];
        }
        linear_view_pool(
            pool,
            model.weights.matrix(&cond.up_name)?,
            cond.up_had,
            &sc.ad_down_buf[..rank],
            &mut sc.act,
            &mut sc.ad_up_buf,
        );
        for j in 0..hs {
            sc.x_buf[j] += sc.ad_up_buf[j];
        }
    }

    match &lw.mixer {
        LayerMixer::Mlp {
            up_name,
            up_had,
            down_name,
            down_had,
        } => {
            linear_view_pool(
                pool,
                model.weights.matrix(up_name)?,
                *up_had,
                &sc.x_buf,
                &mut sc.act,
                &mut sc.mlp_buf,
            );
            for v in &mut sc.mlp_buf {
                let r = v.max(0.0);
                *v = r * r;
            }
            linear_view_pool(
                pool,
                model.weights.matrix(down_name)?,
                *down_had,
                &sc.mlp_buf,
                &mut sc.act,
                &mut sc.y_buf,
            );
        }
        LayerMixer::Attention {
            q_name,
            q_had,
            k_name,
            k_had,
            v_name,
            v_had,
            o_name,
            o_had,
        } => {
            let nh = cfg.num_attention_heads;
            let nk = cfg.num_key_value_heads;
            let hd = cfg.head_dim;
            linear_view_pool(
                pool,
                model.weights.matrix(q_name)?,
                *q_had,
                &sc.x_buf,
                &mut sc.act,
                &mut sc.q_buf,
            );
            linear_view_pool(
                pool,
                model.weights.matrix(k_name)?,
                *k_had,
                &sc.x_buf,
                &mut sc.act,
                &mut sc.k_buf,
            );
            linear_view_pool(
                pool,
                model.weights.matrix(v_name)?,
                *v_had,
                &sc.x_buf,
                &mut sc.act,
                &mut sc.v_buf,
            );

            let v_idx = cfg.virtual_index(layer, k_loop, loops);
            let kv_slot = match states[v_idx] {
                VirtualLayerState::Kv(_) => v_idx,
                VirtualLayerState::SharedKvAlias(base) => base,
                _ => return Err(format!("dory2 attention state mismatch at layer {layer}")),
            };
            let kv = match &mut states[kv_slot] {
                VirtualLayerState::Kv(kv) => kv,
                _ => return Err(format!("dory2 invalid KV alias at layer {layer}")),
            };
            kv.write_pos(token_pos, &sc.k_buf, &sc.v_buf);

            let seq_len = token_pos + 1;
            let gqa = nh / nk;
            let kv_stride = nk * hd;
            let scale = 1.0f32 / (hd as f32).sqrt();
            for head in 0..nh {
                let kvh = head / gqa;
                let qh = &sc.q_buf[head * hd..(head + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kh = &kv.k[t * kv_stride + kvh * hd..t * kv_stride + (kvh + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * kh[d];
                    }
                    let s = dot * scale;
                    sc.scores_buf[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for t in 0..seq_len {
                    let e = (sc.scores_buf[t] - max_s).exp();
                    sc.scores_buf[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp;
                let out_h = &mut sc.attn_out_buf[head * hd..(head + 1) * hd];
                out_h.fill(0.0);
                for t in 0..seq_len {
                    let w = sc.scores_buf[t] * inv_sum;
                    let vh = &kv.v[t * kv_stride + kvh * hd..t * kv_stride + (kvh + 1) * hd];
                    for d in 0..hd {
                        out_h[d] += w * vh[d];
                    }
                }
            }

            linear_view_pool(
                pool,
                model.weights.matrix(o_name)?,
                *o_had,
                &sc.attn_out_buf,
                &mut sc.act,
                &mut sc.y_buf,
            );
        }
        LayerMixer::Gdp {
            in_name,
            in_had,
            out_name,
            out_had,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
        } => {
            let m = cfg.gdp_writes;
            let hv = cfg.gdp_value_heads;
            let dv = cfg.gdp_value_dim;
            let hk = cfg.gdp_key_heads;
            let dk = cfg.gdp_key_dim;
            let vd = cfg.gdp_value_total();
            let kd = cfg.gdp_key_total();
            let conv_ch = cfg.conv_channels();
            let kern = cfg.conv_kernel;
            let hist_len = kern - 1;

            linear_view_pool(
                pool,
                model.weights.matrix(in_name)?,
                *in_had,
                &sc.x_buf,
                &mut sc.act,
                &mut sc.gdp_in_buf,
            );

            let mix = &sc.gdp_in_buf[..conv_ch];
            let z_in = &sc.gdp_in_buf[conv_ch..conv_ch + vd];
            let b_in = &sc.gdp_in_buf[conv_ch + vd..conv_ch + vd + m * hv];
            let a_in = &sc.gdp_in_buf[conv_ch + vd + m * hv..conv_ch + vd + m * hv + hv];

            let v_idx = cfg.virtual_index(layer, k_loop, loops);
            let gdp_st = match &mut states[v_idx] {
                VirtualLayerState::Gdp(st) => st,
                _ => return Err(format!("dory2 GDP state mismatch at layer {layer}")),
            };

            for c in 0..conv_ch {
                let w_row = &conv_w[c * kern..(c + 1) * kern];
                let mut acc = 0.0f32;
                for j in 0..hist_len {
                    acc += gdp_st.conv_hist[j * conv_ch + c] * w_row[j];
                }
                acc += mix[c] * w_row[hist_len];
                sc.conv_out_buf[c] = silu(acc);
            }
            if hist_len > 1 {
                gdp_st.conv_hist.copy_within(conv_ch..hist_len * conv_ch, 0);
            }
            if hist_len >= 1 {
                gdp_st.conv_hist[(hist_len - 1) * conv_ch..hist_len * conv_ch]
                    .copy_from_slice(mix);
            }

            let v_len = m * vd;
            let k_len = m * kd;
            let (v_slice, rest) = sc.conv_out_buf.split_at_mut(v_len);
            let (k_slice, q_slice) = rest.split_at_mut(k_len);

            for s in 0..m {
                for kh in 0..hk {
                    let ks = &mut k_slice[s * kd + kh * dk..s * kd + (kh + 1) * dk];
                    let mut ss = 0.0f32;
                    for &val in ks.iter() {
                        ss += val * val;
                    }
                    let inv = 1.0f32 / (ss + 1e-6).sqrt();
                    for val in ks.iter_mut() {
                        *val *= inv;
                    }
                }
            }
            let q_scale = 1.0f32 / (dk as f32).sqrt();
            for kh in 0..hk {
                let qh = &mut q_slice[kh * dk..(kh + 1) * dk];
                let mut ss = 0.0f32;
                for &val in qh.iter() {
                    ss += val * val;
                }
                let inv = (1.0f32 / (ss + 1e-6).sqrt()) * q_scale;
                for val in qh.iter_mut() {
                    *val *= inv;
                }
            }

            for h_idx in 0..hv {
                sc.gdp_decay_buf[h_idx] =
                    (-(a_log[h_idx].exp()) * softplus(a_in[h_idx] + dt_bias[h_idx])).exp();
            }

            gdp_recurrence_step(
                v_slice,
                k_slice,
                q_slice,
                b_in,
                &sc.gdp_decay_buf,
                m,
                hv,
                dv,
                hk,
                dk,
                &mut gdp_st.s_mat,
                &mut sc.gdp_out_buf,
                |h_idx| gdp_key_head_for_value_head(h_idx, hv, hk),
            );

            for i in 0..vd {
                sc.gdp_out_buf[i] *= silu(z_in[i]);
            }
            let grp_len = vd / hk;
            for g in 0..hk {
                let src = &sc.gdp_out_buf[g * grp_len..(g + 1) * grp_len];
                let dst = &mut sc.gdp_norm_buf[g * grp_len..(g + 1) * grp_len];
                rmsnorm_noscale(src, cfg.rms_norm_eps, dst);
            }
            for i in 0..vd {
                sc.gdp_norm_buf[i] *= norm_w[i];
            }

            linear_view_pool(
                pool,
                model.weights.matrix(out_name)?,
                *out_had,
                &sc.gdp_norm_buf,
                &mut sc.act,
                &mut sc.y_buf,
            );
        }
    }

    if let (Some(cond), Some(row)) = (&lw.cond, cond_row) {
        let gate = &cond.gate[row * hs..(row + 1) * hs];
        for j in 0..hs {
            sc.y_buf[j] *= 1.0 + gate[j];
        }
    }

    for j in 0..hs {
        h[j] += sc.y_buf[j];
    }

    Ok(())
}

pub struct Dory2CpuSession {
    pub model: Arc<Dory2CpuModel>,
    pub max_ctx: usize,
    pub num_threads: usize,
    pool: CpuPool,
    pub pos: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
    states: Vec<VirtualLayerState>,
    h: Vec<f32>,
    h_in: Vec<f32>,
    state_buf: Vec<f32>,
    li_buf: Vec<f32>,
    norm_buf: Vec<f32>,
    scratch: SessionScratch,
    pub logits: Vec<f32>,
}

type TapCb<'a> = Option<&'a mut dyn FnMut(usize, usize, &[f32])>;

impl Dory2CpuSession {
    pub fn new(model: Arc<Dory2CpuModel>, max_ctx: usize, num_threads: usize) -> Self {
        let default_loops = model.cfg.default_loops;
        Self::with_options(
            model,
            max_ctx,
            num_threads,
            default_loops,
            Dory2KvMode::PerLoop,
        )
        .expect("default Dory2 session options must be valid")
    }

    pub fn with_options(
        model: Arc<Dory2CpuModel>,
        max_ctx: usize,
        num_threads: usize,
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

        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        } else {
            num_threads
        };

        let hs = cfg.hidden_size;
        let states = alloc_virtual_states(cfg, max_ctx, loops, kv_mode);
        let scratch = SessionScratch::new(cfg, max_ctx);

        Ok(Self {
            max_ctx,
            num_threads: n_thr,
            pool: CpuPool::new(n_thr),
            pos: 0,
            loops,
            kv_mode,
            states,
            h: vec![0.0f32; hs],
            h_in: vec![0.0f32; hs],
            state_buf: vec![0.0f32; hs],
            li_buf: vec![0.0f32; hs],
            norm_buf: vec![0.0f32; hs],
            scratch,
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

    pub fn set_loops(&mut self, loops: usize) -> Result<(), String> {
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
        self.loops = loops;
        self.states = alloc_virtual_states(&self.model.cfg, self.max_ctx, loops, self.kv_mode);
        Ok(())
    }

    pub fn set_kv_mode(&mut self, kv_mode: Dory2KvMode) -> Result<(), String> {
        if kv_mode == self.kv_mode {
            return Ok(());
        }
        if self.pos > 0 {
            return Err(format!(
                "cannot change dory2 kv_mode with non-empty history (pos={}); call reset() first",
                self.pos
            ));
        }
        self.kv_mode = kv_mode;
        self.states = alloc_virtual_states(&self.model.cfg, self.max_ctx, self.loops, kv_mode);
        Ok(())
    }

    pub fn virtual_layer_count(&self) -> usize {
        self.states.len()
    }

    pub fn gdp_state(&self, layer: usize, k: usize) -> Result<(&[f32], &[f32]), String> {
        let v = self.checked_virtual_index(layer, k)?;
        match &self.states[v] {
            VirtualLayerState::Gdp(st) => Ok((&st.conv_hist, &st.s_mat)),
            _ => Err(format!("dory2 layer {layer} is not a GDP layer")),
        }
    }

    pub fn kv_state(&self, layer: usize, k: usize) -> Result<(&[f32], &[f32]), String> {
        let v = self.checked_virtual_index(layer, k)?;
        let idx = match self.states[v] {
            VirtualLayerState::Kv(_) => v,
            VirtualLayerState::SharedKvAlias(base) => base,
            _ => return Err(format!("dory2 layer {layer} is not an Attention layer")),
        };
        match &self.states[idx] {
            VirtualLayerState::Kv(kv) => {
                let len = self.pos * kv.kv_dim;
                Ok((&kv.k[..len], &kv.v[..len]))
            }
            _ => Err(format!("dory2 invalid KV alias for layer {layer}")),
        }
    }

    fn checked_virtual_index(&self, layer: usize, k: usize) -> Result<usize, String> {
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
        Ok(cfg.virtual_index(layer, k, self.loops))
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for st in &mut self.states {
            match st {
                VirtualLayerState::Gdp(g) => {
                    g.conv_hist.fill(0.0);
                    g.s_mat.fill(0.0);
                }
                VirtualLayerState::Kv(kv) => {
                    kv.k.fill(0.0);
                    kv.v.fill(0.0);
                }
                VirtualLayerState::SharedKvAlias(_) | VirtualLayerState::Mlp => {}
            }
        }
        self.h.fill(0.0);
        self.norm_buf.fill(0.0);
        self.logits.fill(0.0);
    }

    pub fn truncate(&mut self, new_pos: usize) -> Result<(), String> {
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

    pub fn snapshot(&self) -> Dory2CpuSnapshot {
        let pos = self.pos;
        let slots = self
            .states
            .iter()
            .map(|st| match st {
                VirtualLayerState::Gdp(g) => SnapshotSlot::Gdp {
                    conv_hist: g.conv_hist.clone(),
                    s_mat: g.s_mat.clone(),
                },
                VirtualLayerState::Kv(kv) => {
                    let len = pos * kv.kv_dim;
                    SnapshotSlot::Kv {
                        k: kv.k[..len].to_vec(),
                        v: kv.v[..len].to_vec(),
                    }
                }
                VirtualLayerState::SharedKvAlias(base) => SnapshotSlot::SharedKvAlias(*base),
                VirtualLayerState::Mlp => SnapshotSlot::Mlp,
            })
            .collect();
        Dory2CpuSnapshot {
            pos,
            loops: self.loops,
            kv_mode: self.kv_mode,
            slots,
            h: self.h.clone(),
            norm_buf: self.norm_buf.clone(),
            logits: self.logits.clone(),
        }
    }

    pub fn restore(&mut self, snap: &Dory2CpuSnapshot) -> Result<(), String> {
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
        if snap.slots.len() != self.states.len()
            || snap.h.len() != self.h.len()
            || snap.norm_buf.len() != self.norm_buf.len()
            || snap.logits.len() != self.logits.len()
        {
            return Err("dory2 snapshot does not match session model shape".into());
        }
        for (dst, src) in self.states.iter().zip(snap.slots.iter()) {
            match (dst, src) {
                (VirtualLayerState::Gdp(dg), SnapshotSlot::Gdp { conv_hist, s_mat }) => {
                    if dg.conv_hist.len() != conv_hist.len() || dg.s_mat.len() != s_mat.len() {
                        return Err("dory2 snapshot GDP state length mismatch".into());
                    }
                }
                (VirtualLayerState::Kv(dkv), SnapshotSlot::Kv { k, v }) => {
                    let exp = snap.pos * dkv.kv_dim;
                    if k.len() != exp || v.len() != exp {
                        return Err("dory2 snapshot KV length mismatch".into());
                    }
                }
                (VirtualLayerState::SharedKvAlias(a), SnapshotSlot::SharedKvAlias(b))
                    if a == b => {}
                (VirtualLayerState::Mlp, SnapshotSlot::Mlp) => {}
                _ => return Err("dory2 snapshot slot kind mismatch".into()),
            }
        }
        for (dst, src) in self.states.iter_mut().zip(snap.slots.iter()) {
            match (dst, src) {
                (VirtualLayerState::Gdp(dg), SnapshotSlot::Gdp { conv_hist, s_mat }) => {
                    dg.conv_hist.copy_from_slice(conv_hist);
                    dg.s_mat.copy_from_slice(s_mat);
                }
                (VirtualLayerState::Kv(dkv), SnapshotSlot::Kv { k, v }) => {
                    let len = k.len();
                    dkv.k[..len].copy_from_slice(k);
                    dkv.v[..len].copy_from_slice(v);
                }
                _ => {}
            }
        }
        self.pos = snap.pos;
        self.h.copy_from_slice(&snap.h);
        self.norm_buf.copy_from_slice(&snap.norm_buf);
        self.logits.copy_from_slice(&snap.logits);
        Ok(())
    }

    pub fn last_hidden(&self) -> &[f32] {
        &self.norm_buf
    }

    pub fn last_hidden_pre_norm(&self) -> &[f32] {
        &self.h
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_tokens_with_taps(tokens, None)
    }

    pub fn prefill_tokens_with_taps(
        &mut self,
        tokens: &[u32],
        mut taps: TapCb<'_>,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.validate_batch(tokens)?;
        if self.kv_mode == Dory2KvMode::LastLoop && tokens.len() > 1 && self.loops > 1 {
            return self.prefill_last_loop_batch(tokens, None, &mut taps);
        }
        for (i, &tok) in tokens.iter().enumerate() {
            let is_last = i + 1 == tokens.len();
            self.forward_token_impl(tok, is_last, &mut taps)?;
        }
        Ok(())
    }

    pub fn prefill_tokens_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_batch(tokens)?;
        let vocab = self.model.cfg.vocab_size;
        let mut out = vec![0.0f32; tokens.len() * vocab];
        let mut none_taps: TapCb<'_> = None;
        if self.kv_mode == Dory2KvMode::LastLoop && tokens.len() > 1 && self.loops > 1 {
            self.prefill_last_loop_batch(tokens, Some(&mut out), &mut none_taps)?;
            return Ok(out);
        }
        for (i, &tok) in tokens.iter().enumerate() {
            self.forward_token_impl(tok, true, &mut none_taps)?;
            out[i * vocab..(i + 1) * vocab].copy_from_slice(&self.logits);
        }
        Ok(out)
    }

    fn validate_batch(&self, tokens: &[u32]) -> Result<(), String> {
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

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let mut none_taps: TapCb<'_> = None;
        self.forward_token_impl(token_id, compute_logits, &mut none_taps)
    }

    pub fn forward_token_with_taps(
        &mut self,
        token_id: u32,
        compute_logits: bool,
        mut taps: TapCb<'_>,
    ) -> Result<(), String> {
        self.forward_token_impl(token_id, compute_logits, &mut taps)
    }

    fn forward_token_impl(
        &mut self,
        token_id: u32,
        compute_logits: bool,
        taps: &mut TapCb<'_>,
    ) -> Result<(), String> {
        if self.pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let ni = cfg.n_input_layers;
        let nr = cfg.n_recurrent_layers;
        let loops = self.loops;
        let pos = self.pos;

        model.embed_token(token_id, &mut self.h)?;

        for l in 0..ni {
            run_layer_token(
                &self.pool,
                &model,
                loops,
                &mut self.states,
                &mut self.scratch,
                l,
                0,
                None,
                pos,
                &mut self.h,
            )?;
            if let Some(cb) = taps.as_deref_mut() {
                cb(l, 0, &self.h);
            }
        }

        self.h_in.copy_from_slice(&self.h);
        self.state_buf.copy_from_slice(&self.h);

        for k in 0..loops {
            let cond_row = cfg.cond_index(loops, k);
            for j in 0..hs {
                self.li_buf[j] = self.state_buf[j] + self.h_in[j];
            }
            if k == 0 {
                self.h.copy_from_slice(&self.li_buf);
            } else {
                rmsnorm(
                    &self.li_buf,
                    &model.entry_norm,
                    cfg.rms_norm_eps,
                    &mut self.h,
                );
                let eg = &model.entry_gamma[cond_row * hs..(cond_row + 1) * hs];
                let eb = &model.entry_beta[cond_row * hs..(cond_row + 1) * hs];
                let im = &model.input_mix[cond_row * hs..(cond_row + 1) * hs];
                for j in 0..hs {
                    self.h[j] = self.h[j] * (1.0 + eg[j]) + eb[j] + im[j] * self.h_in[j];
                }
            }

            for l in ni..ni + nr {
                run_layer_token(
                    &self.pool,
                    &model,
                    loops,
                    &mut self.states,
                    &mut self.scratch,
                    l,
                    k,
                    Some(cond_row),
                    pos,
                    &mut self.h,
                )?;
                if let Some(cb) = taps.as_deref_mut() {
                    cb(l, k, &self.h);
                }
            }

            let sp_view = model.weights.matrix("loop.state_proj.weight")?;
            linear_view_pool(
                &self.pool,
                sp_view,
                model.state_proj_had,
                &self.li_buf,
                &mut self.scratch.act,
                &mut self.scratch.state_proj_buf,
            );
            let ex = &model.exit_gate[cond_row * hs..(cond_row + 1) * hs];
            let k0_bias = if k == 0 { 1.0f32 } else { 0.0f32 };
            for j in 0..hs {
                let beta = sigmoid(self.scratch.state_proj_buf[j] + model.state_proj_bias[j])
                    * model.base_alpha[j];
                let new_val = self.state_buf[j] + beta * (self.h[j] - self.state_buf[j]);
                self.state_buf[j] += (k0_bias + ex[j]) * (new_val - self.state_buf[j]);
            }
        }

        self.h.copy_from_slice(&self.state_buf);
        let out_row = loops - 1;
        for l in ni + nr..cfg.num_layers() {
            run_layer_token(
                &self.pool,
                &model,
                loops,
                &mut self.states,
                &mut self.scratch,
                l,
                0,
                Some(out_row),
                pos,
                &mut self.h,
            )?;
            if let Some(cb) = taps.as_deref_mut() {
                cb(l, 0, &self.h);
            }
        }

        if compute_logits {
            rmsnorm(&self.h, &model.output_norm, cfg.rms_norm_eps, &mut self.norm_buf);
            let out_view = model.weights.matrix("output.weight")?;
            linear_view_pool(
                &self.pool,
                out_view,
                model.output_had,
                &self.norm_buf,
                &mut self.scratch.act,
                &mut self.logits,
            );
        }

        self.pos += 1;
        Ok(())
    }

    fn prefill_last_loop_batch(
        &mut self,
        tokens: &[u32],
        all_logits: Option<&mut [f32]>,
        taps: &mut TapCb<'_>,
    ) -> Result<(), String> {
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let ni = cfg.n_input_layers;
        let nr = cfg.n_recurrent_layers;
        let loops = self.loops;
        let pos0 = self.pos;
        let batch_len = tokens.len();

        let mut h_batch = vec![0.0f32; batch_len * hs];
        for (t, &tok) in tokens.iter().enumerate() {
            model.embed_token(tok, &mut h_batch[t * hs..(t + 1) * hs])?;
        }

        for l in 0..ni {
            for t in 0..batch_len {
                run_layer_token(
                    &self.pool,
                    &model,
                    loops,
                    &mut self.states,
                    &mut self.scratch,
                    l,
                    0,
                    None,
                    pos0 + t,
                    &mut h_batch[t * hs..(t + 1) * hs],
                )?;
            }
            if let Some(cb) = taps.as_deref_mut() {
                cb(l, 0, &h_batch[(batch_len - 1) * hs..batch_len * hs]);
            }
        }

        let h_in_batch = h_batch.clone();
        let mut state_batch = h_batch.clone();
        let mut li_batch = vec![0.0f32; batch_len * hs];

        for k in 0..loops {
            let cond_row = cfg.cond_index(loops, k);
            let eg = &model.entry_gamma[cond_row * hs..(cond_row + 1) * hs];
            let eb = &model.entry_beta[cond_row * hs..(cond_row + 1) * hs];
            let im = &model.input_mix[cond_row * hs..(cond_row + 1) * hs];

            for t in 0..batch_len {
                let off = t * hs;
                let li_t = &mut li_batch[off..off + hs];
                let st_t = &state_batch[off..off + hs];
                let hi_t = &h_in_batch[off..off + hs];
                for j in 0..hs {
                    li_t[j] = st_t[j] + hi_t[j];
                }
                let h_t = &mut h_batch[off..off + hs];
                if k == 0 {
                    h_t.copy_from_slice(li_t);
                } else {
                    rmsnorm(li_t, &model.entry_norm, cfg.rms_norm_eps, h_t);
                    for j in 0..hs {
                        h_t[j] = h_t[j] * (1.0 + eg[j]) + eb[j] + im[j] * hi_t[j];
                    }
                }
            }

            for l in ni..ni + nr {
                for t in 0..batch_len {
                    run_layer_token(
                        &self.pool,
                        &model,
                        loops,
                        &mut self.states,
                        &mut self.scratch,
                        l,
                        k,
                        Some(cond_row),
                        pos0 + t,
                        &mut h_batch[t * hs..(t + 1) * hs],
                    )?;
                }
                if let Some(cb) = taps.as_deref_mut() {
                    cb(l, k, &h_batch[(batch_len - 1) * hs..batch_len * hs]);
                }
            }

            let sp_view = model.weights.matrix("loop.state_proj.weight")?;
            let ex = &model.exit_gate[cond_row * hs..(cond_row + 1) * hs];
            let k0_bias = if k == 0 { 1.0f32 } else { 0.0f32 };
            for t in 0..batch_len {
                let off = t * hs;
                let li_t = &li_batch[off..off + hs];
                linear_view_pool(
                    &self.pool,
                    sp_view,
                    model.state_proj_had,
                    li_t,
                    &mut self.scratch.act,
                    &mut self.scratch.state_proj_buf,
                );
                let h_t = &h_batch[off..off + hs];
                let st_t = &mut state_batch[off..off + hs];
                for j in 0..hs {
                    let beta = sigmoid(self.scratch.state_proj_buf[j] + model.state_proj_bias[j])
                        * model.base_alpha[j];
                    let new_val = st_t[j] + beta * (h_t[j] - st_t[j]);
                    st_t[j] += (k0_bias + ex[j]) * (new_val - st_t[j]);
                }
            }
        }

        h_batch.copy_from_slice(&state_batch);
        let out_row = loops - 1;
        for l in ni + nr..cfg.num_layers() {
            for t in 0..batch_len {
                run_layer_token(
                    &self.pool,
                    &model,
                    loops,
                    &mut self.states,
                    &mut self.scratch,
                    l,
                    0,
                    Some(out_row),
                    pos0 + t,
                    &mut h_batch[t * hs..(t + 1) * hs],
                )?;
            }
            if let Some(cb) = taps.as_deref_mut() {
                cb(l, 0, &h_batch[(batch_len - 1) * hs..batch_len * hs]);
            }
        }

        let last_off = (batch_len - 1) * hs;
        self.h.copy_from_slice(&h_batch[last_off..last_off + hs]);
        let out_view = model.weights.matrix("output.weight")?;
        if let Some(out_all) = all_logits {
            let vocab = cfg.vocab_size;
            for t in 0..batch_len {
                rmsnorm(
                    &h_batch[t * hs..(t + 1) * hs],
                    &model.output_norm,
                    cfg.rms_norm_eps,
                    &mut self.norm_buf,
                );
                linear_view_pool(
                    &self.pool,
                    out_view,
                    model.output_had,
                    &self.norm_buf,
                    &mut self.scratch.act,
                    &mut out_all[t * vocab..(t + 1) * vocab],
                );
            }
            self.logits
                .copy_from_slice(&out_all[(batch_len - 1) * vocab..batch_len * vocab]);
        } else {
            rmsnorm(&self.h, &model.output_norm, cfg.rms_norm_eps, &mut self.norm_buf);
            linear_view_pool(
                &self.pool,
                out_view,
                model.output_had,
                &self.norm_buf,
                &mut self.scratch.act,
                &mut self.logits,
            );
        }

        self.pos = pos0 + batch_len;
        Ok(())
    }
}
