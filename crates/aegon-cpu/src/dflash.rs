use std::path::Path;

use aegon_core::dflash::{DFlashConfig, DFlashLoader, DFlashTensor};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenSink};
use aegon_core::handoff::f32_to_f16_fast;
use aegon_core::mtp::MtpDrafterCost;
use aegon_core::quant::quantize_act_q8_g32;

use crate::dspark::{
    DSparkMatrix, DSparkTargetHead, apply_half_split_rope, dot_f32, mat_gemm_pool, silu,
};
use crate::kernels::rmsnorm;
use crate::mtp_gemma4::{axpy_f32_f16_u16, dot_f32_f16_u16};
use crate::pool::CpuPool;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlashQuantFormat {
    F32,
    Q8G32,
    Q4G32,
    Q4G32Mse,
}

impl DFlashQuantFormat {
    pub fn from_env_or(default: Self) -> Self {
        match std::env::var("AEGON_DFLASH_QUANT")
            .ok()
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("f32") => Self::F32,
            Some("q8") | Some("q8g32") => Self::Q8G32,
            Some("q4") | Some("q4g32") => Self::Q4G32,
            Some("q4mse") | Some("q4_mse") | Some("q4g32mse") => Self::Q4G32Mse,
            _ => default,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8G32 => "q8",
            Self::Q4G32 => "q4",
            Self::Q4G32Mse => "q4mse",
        }
    }
}

fn load_matrix(
    loader: &DFlashLoader,
    tensor: DFlashTensor,
    fmt: DFlashQuantFormat,
    num_threads: usize,
) -> Result<DSparkMatrix, String> {
    let shape = tensor.expected_shape(loader.cfg());
    if shape.len() != 2 {
        return Err(format!(
            "DFlash load_matrix: {:?} is not 2D ({:?})",
            tensor, shape
        ));
    }
    let (rows, cols) = (shape[0], shape[1]);
    match fmt {
        DFlashQuantFormat::F32 => Ok(DSparkMatrix::F32 {
            rows,
            cols,
            data: loader.read_matrix_f32(tensor)?,
        }),
        DFlashQuantFormat::Q8G32 => {
            let (bytes, r, c) = loader.quantize_matrix_q8_g32(tensor, num_threads)?;
            Ok(DSparkMatrix::Q8G32 {
                rows: r,
                cols: c,
                bytes,
            })
        }
        DFlashQuantFormat::Q4G32 => {
            let (bytes, r, c) = loader.quantize_matrix_q4_g32(tensor, false, num_threads)?;
            Ok(DSparkMatrix::Q4G32 {
                rows: r,
                cols: c,
                bytes,
            })
        }
        DFlashQuantFormat::Q4G32Mse => {
            let (bytes, r, c) = loader.quantize_matrix_q4_g32(tensor, true, num_threads)?;
            Ok(DSparkMatrix::Q4G32 {
                rows: r,
                cols: c,
                bytes,
            })
        }
    }
}

fn load_selector_table(
    loader: &DFlashLoader,
    tensor: DFlashTensor,
    fmt: DFlashQuantFormat,
    num_threads: usize,
) -> Result<DSparkMatrix, String> {
    let table_fmt = match fmt {
        DFlashQuantFormat::F32 => DFlashQuantFormat::F32,
        DFlashQuantFormat::Q8G32 | DFlashQuantFormat::Q4G32 | DFlashQuantFormat::Q4G32Mse => {
            DFlashQuantFormat::Q8G32
        }
    };
    load_matrix(loader, tensor, table_fmt, num_threads)
}

#[inline]
fn logit_better(av: f32, ai: u32, bv: f32, bi: u32) -> bool {
    if av > bv {
        true
    } else if av == bv {
        ai < bi
    } else {
        false
    }
}

fn top_k_and_mass(row: &[f32], top_k: usize) -> (Vec<u32>, Vec<f32>, f32) {
    let k = top_k.min(row.len());
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (idx, &val) in row.iter().enumerate() {
        let i = idx as u32;
        if val.is_nan() {
            continue;
        }
        if best.len() == k {
            let last = best[k - 1];
            if !logit_better(val, i, last.0, last.1) {
                continue;
            }
        }
        let pos = best
            .iter()
            .position(|&(bv, bi)| logit_better(val, i, bv, bi))
            .unwrap_or(best.len());
        best.insert(pos, (val, i));
        if best.len() > k {
            best.pop();
        }
    }
    let mut ids = Vec::with_capacity(k);
    let mut vals = Vec::with_capacity(k);
    for &(v, i) in &best {
        ids.push(i);
        vals.push(v);
    }
    let max_v = best.first().map_or(0.0f64, |&(v, _)| v as f64);
    let mut sum_all = 0.0f64;
    for &v in row {
        if !v.is_nan() {
            sum_all += ((v as f64) - max_v).exp();
        }
    }
    let mut sum_top = 0.0f64;
    for &(v, _) in &best {
        sum_top += ((v as f64) - max_v).exp();
    }
    let mass = if sum_all > 0.0 && sum_top > 0.0 {
        (sum_top.ln() - sum_all.ln()).min(0.0) as f32
    } else {
        0.0
    };
    (ids, vals, mass)
}

fn apply_dynamic_conv_side0(
    x: &[f32],
    base: &[f32],
    d: &[f32],
    block: usize,
    hs: usize,
    group_size: usize,
    out: &mut [f32],
) {
    let ng = hs / group_size;
    let d_stride = 4 * ng;
    let b0 = &base[..hs];
    let b1 = &base[hs..2 * hs];
    for m in 0..block {
        let d0 = &d[m * d_stride..m * d_stride + ng];
        let d1 = &d[m * d_stride + ng..m * d_stride + 2 * ng];
        let xm = &x[m * hs..(m + 1) * hs];
        let om = &mut out[m * hs..(m + 1) * hs];
        if m == 0 {
            for g in 0..ng {
                let dg0 = d0[g];
                let start = g * group_size;
                for i in start..start + group_size {
                    om[i] = (b0[i] + dg0) * xm[i];
                }
            }
        } else {
            let xp = &x[(m - 1) * hs..m * hs];
            for g in 0..ng {
                let dg0 = d0[g];
                let dg1 = d1[g];
                let start = g * group_size;
                for i in start..start + group_size {
                    om[i] = (b0[i] + dg0) * xm[i] + (b1[i] + dg1) * xp[i];
                }
            }
        }
    }
}

fn apply_dynamic_conv_side1_residual(
    o: &[f32],
    base: &[f32],
    d: &[f32],
    block: usize,
    hs: usize,
    group_size: usize,
    h: &mut [f32],
) {
    let ng = hs / group_size;
    let d_stride = 4 * ng;
    let b0 = &base[2 * hs..3 * hs];
    let b1 = &base[3 * hs..4 * hs];
    for m in 0..block {
        let d0 = &d[m * d_stride + 2 * ng..m * d_stride + 3 * ng];
        let d1 = &d[m * d_stride + 3 * ng..m * d_stride + 4 * ng];
        let om = &o[m * hs..(m + 1) * hs];
        let hm = &mut h[m * hs..(m + 1) * hs];
        if m == 0 {
            for g in 0..ng {
                let dg0 = d0[g];
                let start = g * group_size;
                for i in start..start + group_size {
                    hm[i] += (b0[i] + dg0) * om[i];
                }
            }
        } else {
            let op = &o[(m - 1) * hs..m * hs];
            for g in 0..ng {
                let dg0 = d0[g];
                let dg1 = d1[g];
                let start = g * group_size;
                for i in start..start + group_size {
                    hm[i] += (b0[i] + dg0) * om[i] + (b1[i] + dg1) * op[i];
                }
            }
        }
    }
}

struct DFlashConvWeights {
    base_kernel: Vec<f32>,
    kernel_projection: DSparkMatrix,
}

struct DFlashSelectorWeights {
    hidden_projection: DSparkMatrix,
    predecessor_codebook: DSparkMatrix,
    successor_codebook: DSparkMatrix,
}

struct DFlashLayerWeights {
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    q_proj: DSparkMatrix,
    k_proj: DSparkMatrix,
    v_proj: DSparkMatrix,
    o_proj: DSparkMatrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate_proj: DSparkMatrix,
    up_proj: DSparkMatrix,
    down_proj: DSparkMatrix,
    attention_conv: Option<DFlashConvWeights>,
    mlp_conv: Option<DFlashConvWeights>,
}

enum CtxKvStorage {
    F32 { k: Vec<Vec<f32>>, v: Vec<Vec<f32>> },
    F16 { k: Vec<Vec<u16>>, v: Vec<Vec<u16>> },
}

pub struct DFlashDraftDetailed {
    pub tokens: Vec<u32>,
    pub conf_probs: Vec<f32>,
    pub log_probs: Vec<f32>,
    pub hidden: Vec<f32>,
    pub top_ids: Vec<u32>,
    pub top_logits: Vec<f32>,
    pub top_mass: Vec<f32>,
    pub selector_scores: Vec<f32>,
    pub selector_log_probs: Vec<f32>,
}

pub struct DFlashCpuDrafter {
    pub cfg: DFlashConfig,
    pub fmt: DFlashQuantFormat,
    pub cost: MtpDrafterCost,
    pub max_ctx: usize,
    ctx_len: usize,
    context_window: Option<usize>,
    pool: CpuPool,
    target_head: DSparkTargetHead,
    draft_lm_head: Option<DSparkMatrix>,
    draft_to_target: Option<Vec<u32>>,

    fc: DSparkMatrix,
    hidden_norm: Vec<f32>,
    norm: Vec<f32>,
    layers: Vec<DFlashLayerWeights>,
    selector: Option<DFlashSelectorWeights>,
    inv_freq: Vec<f32>,
    mask_embed: Vec<f32>,

    ctx_kv: CtxKvStorage,

    h_buf: Vec<f32>,
    n_buf: Vec<f32>,
    conv_d_buf: Vec<f32>,
    conv_x_buf: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_out: Vec<f32>,
    o_buf: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_down: Vec<f32>,
    base_logits: Vec<f32>,
    full_logits_scratch: Vec<f32>,
    sel_hp_buf: Vec<f32>,
    sel_pred_row: Vec<f32>,
    sel_succ_row: Vec<f32>,
    sel_q_row: Vec<f32>,
    scores_buf: Vec<f32>,
    cos_buf: Vec<f32>,
    sin_buf: Vec<f32>,
    ingest_ctx: Vec<f32>,
    ingest_k: Vec<f32>,
    ingest_v: Vec<f32>,
    ingest_cos: Vec<f32>,
    ingest_sin: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
}

const DFLASH_INGEST_CHUNK: usize = 64;

impl DFlashCpuDrafter {
    pub const RECOMMENDED_QUANT: DFlashQuantFormat = DFlashQuantFormat::Q4G32;

    pub fn load(
        draft_dir: impl AsRef<Path>,
        target_head: DSparkTargetHead,
        fmt: DFlashQuantFormat,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let loader = DFlashLoader::open(draft_dir)?;
        Self::from_loader(&loader, target_head, fmt, max_ctx, num_threads)
    }

    pub fn from_loader(
        loader: &DFlashLoader,
        target_head: DSparkTargetHead,
        fmt: DFlashQuantFormat,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let cfg = loader.cfg().clone();
        target_head.validate_dims(cfg.vocab_size, cfg.hidden_size)?;
        let cost = loader.cost();
        let n_thr = num_threads.max(1);
        let pool = CpuPool::new(n_thr);

        let fc = load_matrix(loader, DFlashTensor::Fc, fmt, n_thr)?;
        let hidden_norm = loader.read_vector_f32(DFlashTensor::HiddenNorm)?;
        let norm = loader.read_vector_f32(DFlashTensor::Norm)?;

        let draft_lm_head = if loader.has_draft_lm_head() {
            Some(load_matrix(loader, DFlashTensor::DraftLmHead, fmt, n_thr)?)
        } else {
            None
        };
        let draft_to_target = loader.draft_to_target().map(|s| s.to_vec());

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let (attention_conv, mlp_conv) = if cfg.conv.is_some() {
                (
                    Some(DFlashConvWeights {
                        base_kernel: loader.read_vector_f32(DFlashTensor::LayerAttnConvBase(l))?,
                        kernel_projection: load_matrix(
                            loader,
                            DFlashTensor::LayerAttnConvProj(l),
                            fmt,
                            n_thr,
                        )?,
                    }),
                    Some(DFlashConvWeights {
                        base_kernel: loader.read_vector_f32(DFlashTensor::LayerMlpConvBase(l))?,
                        kernel_projection: load_matrix(
                            loader,
                            DFlashTensor::LayerMlpConvProj(l),
                            fmt,
                            n_thr,
                        )?,
                    }),
                )
            } else {
                (None, None)
            };
            layers.push(DFlashLayerWeights {
                input_layernorm: loader.read_vector_f32(DFlashTensor::LayerInputNorm(l))?,
                post_attention_layernorm: loader
                    .read_vector_f32(DFlashTensor::LayerPostAttnNorm(l))?,
                q_proj: load_matrix(loader, DFlashTensor::LayerQProj(l), fmt, n_thr)?,
                k_proj: load_matrix(loader, DFlashTensor::LayerKProj(l), fmt, n_thr)?,
                v_proj: load_matrix(loader, DFlashTensor::LayerVProj(l), fmt, n_thr)?,
                o_proj: load_matrix(loader, DFlashTensor::LayerOProj(l), fmt, n_thr)?,
                q_norm: loader.read_vector_f32(DFlashTensor::LayerQNorm(l))?,
                k_norm: loader.read_vector_f32(DFlashTensor::LayerKNorm(l))?,
                gate_proj: load_matrix(loader, DFlashTensor::LayerGateProj(l), fmt, n_thr)?,
                up_proj: load_matrix(loader, DFlashTensor::LayerUpProj(l), fmt, n_thr)?,
                down_proj: load_matrix(loader, DFlashTensor::LayerDownProj(l), fmt, n_thr)?,
                attention_conv,
                mlp_conv,
            });
        }

        let selector = if cfg.selector.is_some() {
            Some(DFlashSelectorWeights {
                hidden_projection: load_matrix(
                    loader,
                    DFlashTensor::SelectorHiddenProj,
                    fmt,
                    n_thr,
                )?,
                predecessor_codebook: load_selector_table(
                    loader,
                    DFlashTensor::SelectorPredCodebook,
                    fmt,
                    n_thr,
                )?,
                successor_codebook: load_selector_table(
                    loader,
                    DFlashTensor::SelectorSuccCodebook,
                    fmt,
                    n_thr,
                )?,
            })
        } else {
            None
        };

        let hd = cfg.head_dim;
        let half = hd / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / hd as f32))
            .collect();

        let hs = cfg.hidden_size;
        let mut mask_embed = vec![0.0f32; hs];
        target_head.lookup_embed(cfg.mask_token_id, &mut mask_embed)?;

        let n_layers = cfg.num_hidden_layers;
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;
        let inter = cfg.intermediate_size;
        let b = cfg.block_size;
        let n_pred = cfg.max_draft_tokens();
        let conv_rows = cfg.conv_proj_rows();
        let sel_rank = cfg.selector.map_or(0, |s| s.rank);

        let ctx_kv = match fmt {
            DFlashQuantFormat::F32 => CtxKvStorage::F32 {
                k: vec![vec![0.0f32; max_ctx * kv_dim]; n_layers],
                v: vec![vec![0.0f32; max_ctx * kv_dim]; n_layers],
            },
            DFlashQuantFormat::Q8G32 | DFlashQuantFormat::Q4G32 | DFlashQuantFormat::Q4G32Mse => {
                CtxKvStorage::F16 {
                    k: vec![vec![0u16; max_ctx * kv_dim]; n_layers],
                    v: vec![vec![0u16; max_ctx * kv_dim]; n_layers],
                }
            }
        };

        let max_act_dim = (DFLASH_INGEST_CHUNK * cfg.aux_dim())
            .max(b * hs.max(q_dim).max(inter))
            .max(sel_rank);
        let context_window = cfg.sliding_window;

        Ok(Self {
            cfg,
            fmt,
            cost,
            max_ctx,
            ctx_len: 0,
            context_window,
            pool,
            target_head,
            draft_lm_head,
            draft_to_target,
            fc,
            hidden_norm,
            norm,
            layers,
            selector,
            inv_freq,
            mask_embed,
            ctx_kv,
            h_buf: vec![0.0f32; b * hs],
            n_buf: vec![0.0f32; b * hs],
            conv_d_buf: vec![0.0f32; b * conv_rows],
            conv_x_buf: vec![0.0f32; b * hs],
            q_buf: vec![0.0f32; b * q_dim],
            k_buf: vec![0.0f32; b * kv_dim],
            v_buf: vec![0.0f32; b * kv_dim],
            attn_out: vec![0.0f32; b * q_dim],
            o_buf: vec![0.0f32; b * hs],
            mlp_gate: vec![0.0f32; b * inter],
            mlp_up: vec![0.0f32; b * inter],
            mlp_down: vec![0.0f32; b * hs],
            base_logits: Vec::new(),
            full_logits_scratch: Vec::new(),
            sel_hp_buf: vec![0.0f32; n_pred * sel_rank],
            sel_pred_row: vec![0.0f32; sel_rank],
            sel_succ_row: vec![0.0f32; sel_rank],
            sel_q_row: vec![0.0f32; sel_rank],
            scores_buf: vec![0.0f32; max_ctx + b],
            cos_buf: vec![0.0f32; b * half],
            sin_buf: vec![0.0f32; b * half],
            ingest_ctx: vec![0.0f32; DFLASH_INGEST_CHUNK * hs],
            ingest_k: vec![0.0f32; DFLASH_INGEST_CHUNK * kv_dim],
            ingest_v: vec![0.0f32; DFLASH_INGEST_CHUNK * kv_dim],
            ingest_cos: vec![0.0f32; DFLASH_INGEST_CHUNK * half],
            ingest_sin: vec![0.0f32; DFLASH_INGEST_CHUNK * half],
            act_q: vec![0i8; max_act_dim],
            act_sc: vec![0.0f32; max_act_dim / 32 + 64],
            act_sum: vec![0i32; max_act_dim / 32 + 64],
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let mut total = self.fc.byte_len()
            + (self.hidden_norm.len() + self.norm.len()) * 4
            + self.draft_lm_head.as_ref().map_or(0, |m| m.byte_len())
            + self.draft_to_target.as_ref().map_or(0, |v| v.len() * 4);
        if let Some(sel) = &self.selector {
            total += sel.hidden_projection.byte_len()
                + sel.predecessor_codebook.byte_len()
                + sel.successor_codebook.byte_len();
        }
        for l in &self.layers {
            total += l.q_proj.byte_len()
                + l.k_proj.byte_len()
                + l.v_proj.byte_len()
                + l.o_proj.byte_len()
                + l.gate_proj.byte_len()
                + l.up_proj.byte_len()
                + l.down_proj.byte_len()
                + (l.input_layernorm.len()
                    + l.post_attention_layernorm.len()
                    + l.q_norm.len()
                    + l.k_norm.len())
                    * 4;
            if let Some(c) = &l.attention_conv {
                total += c.base_kernel.len() * 4 + c.kernel_projection.byte_len();
            }
            if let Some(c) = &l.mlp_conv {
                total += c.base_kernel.len() * 4 + c.kernel_projection.byte_len();
            }
        }
        total
    }

    #[inline]
    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    pub fn set_context_window(&mut self, window: Option<usize>) {
        self.context_window = window;
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    pub fn rollback(&mut self, new_pos: usize) {
        self.ctx_len = new_pos.min(self.ctx_len);
    }

    #[inline]
    fn ctx_window_start(&self, p_ctx: usize, block_row: usize) -> usize {
        match self.context_window {
            Some(w) => (p_ctx + block_row + 1).saturating_sub(w).min(p_ctx),
            None => 0,
        }
    }

    #[inline]
    fn map_draft_id(&self, draft_id: u32) -> u32 {
        match &self.draft_to_target {
            Some(map) => map[draft_id as usize],
            None => draft_id,
        }
    }

    fn quantize_batch(&mut self, x: &[f32], batch: usize, cols: usize) {
        if self.fmt == DFlashQuantFormat::F32 {
            return;
        }
        let n_groups = cols / 32;
        for t in 0..batch {
            quantize_act_q8_g32(
                &x[t * cols..(t + 1) * cols],
                &mut self.act_q[t * cols..(t + 1) * cols],
                &mut self.act_sc[t * n_groups..(t + 1) * n_groups],
                &mut self.act_sum[t * n_groups..(t + 1) * n_groups],
            );
        }
    }

    pub fn ingest_aux_context(
        &mut self,
        start_pos: usize,
        count: usize,
        aux_f32: &[f32],
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let aux_dim = self.cfg.aux_dim();
        if aux_f32.len() != count * aux_dim {
            return Err(format!(
                "DFlash ingest_aux_context: len {} != count({count}) * aux_dim({aux_dim})",
                aux_f32.len()
            ));
        }
        if start_pos != self.ctx_len {
            return Err(format!(
                "DFlash ingest_aux_context: start_pos {start_pos} != ctx_len {}",
                self.ctx_len
            ));
        }
        if start_pos + count > self.max_ctx {
            return Err(format!(
                "DFlash ingest_aux_context: end {} > max_ctx {}",
                start_pos + count,
                self.max_ctx
            ));
        }

        let hs = self.cfg.hidden_size;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let kv_dim = n_kv * hd;
        let half = hd / 2;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.cfg.num_hidden_layers;

        let mut offset = 0usize;
        while offset < count {
            let chunk = (count - offset).min(DFLASH_INGEST_CHUNK);
            let pos0 = start_pos + offset;
            let aux_sl = &aux_f32[offset * aux_dim..(offset + chunk) * aux_dim];

            self.quantize_batch(aux_sl, chunk, aux_dim);
            let aux_ng = aux_dim / 32;
            mat_gemm_pool(
                &self.pool,
                &self.fc,
                chunk,
                aux_sl,
                &self.act_q[..chunk * aux_dim],
                &self.act_sc[..chunk * aux_ng],
                &self.act_sum[..chunk * aux_ng],
                &mut self.ingest_ctx[..chunk * hs],
            );
            for t in 0..chunk {
                let mut tmp = [0.0f32; 4096];
                let slice = &mut self.ingest_ctx[t * hs..(t + 1) * hs];
                if hs <= tmp.len() {
                    rmsnorm(slice, &self.hidden_norm, eps, &mut tmp[..hs]);
                    slice.copy_from_slice(&tmp[..hs]);
                } else {
                    let mut vtmp = vec![0.0f32; hs];
                    rmsnorm(slice, &self.hidden_norm, eps, &mut vtmp);
                    slice.copy_from_slice(&vtmp);
                }
            }

            for t in 0..chunk {
                let p = (pos0 + t) as f32;
                for i in 0..half {
                    let ang = p * self.inv_freq[i];
                    self.ingest_cos[t * half + i] = ang.cos();
                    self.ingest_sin[t * half + i] = ang.sin();
                }
            }

            if self.fmt != DFlashQuantFormat::F32 {
                let hs_ng = hs / 32;
                for t in 0..chunk {
                    quantize_act_q8_g32(
                        &self.ingest_ctx[t * hs..(t + 1) * hs],
                        &mut self.act_q[t * hs..(t + 1) * hs],
                        &mut self.act_sc[t * hs_ng..(t + 1) * hs_ng],
                        &mut self.act_sum[t * hs_ng..(t + 1) * hs_ng],
                    );
                }
            }
            let hs_ng = hs / 32;

            for l in 0..n_layers {
                mat_gemm_pool(
                    &self.pool,
                    &self.layers[l].k_proj,
                    chunk,
                    &self.ingest_ctx[..chunk * hs],
                    &self.act_q[..chunk * hs],
                    &self.act_sc[..chunk * hs_ng],
                    &self.act_sum[..chunk * hs_ng],
                    &mut self.ingest_k[..chunk * kv_dim],
                );
                mat_gemm_pool(
                    &self.pool,
                    &self.layers[l].v_proj,
                    chunk,
                    &self.ingest_ctx[..chunk * hs],
                    &self.act_q[..chunk * hs],
                    &self.act_sc[..chunk * hs_ng],
                    &self.act_sum[..chunk * hs_ng],
                    &mut self.ingest_v[..chunk * kv_dim],
                );

                let mut k_tmp = [0.0f32; 512];
                for t in 0..chunk {
                    let cos_t = &self.ingest_cos[t * half..(t + 1) * half];
                    let sin_t = &self.ingest_sin[t * half..(t + 1) * half];
                    for h in 0..n_kv {
                        let base = t * kv_dim + h * hd;
                        let ks = &mut self.ingest_k[base..base + hd];
                        rmsnorm(ks, &self.layers[l].k_norm, eps, &mut k_tmp[..hd]);
                        apply_half_split_rope(&mut k_tmp[..hd], cos_t, sin_t);
                        ks.copy_from_slice(&k_tmp[..hd]);
                    }
                }

                let dst_off = pos0 * kv_dim;
                let n_elem = chunk * kv_dim;
                match &mut self.ctx_kv {
                    CtxKvStorage::F32 { k, v } => {
                        k[l][dst_off..dst_off + n_elem]
                            .copy_from_slice(&self.ingest_k[..n_elem]);
                        v[l][dst_off..dst_off + n_elem]
                            .copy_from_slice(&self.ingest_v[..n_elem]);
                    }
                    CtxKvStorage::F16 { k, v } => {
                        let dk = &mut k[l][dst_off..dst_off + n_elem];
                        let dv = &mut v[l][dst_off..dst_off + n_elem];
                        for i in 0..n_elem {
                            dk[i] = f32_to_f16_fast(self.ingest_k[i]);
                            dv[i] = f32_to_f16_fast(self.ingest_v[i]);
                        }
                    }
                }
            }

            offset += chunk;
        }
        self.ctx_len = start_pos + count;
        Ok(())
    }

    pub fn draft(
        &mut self,
        last_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        let mut unused_lp = Vec::new();
        self.draft_impl(
            last_token,
            k_max,
            out_tokens,
            out_confidence,
            &mut unused_lp,
            None,
        )
    }

    pub fn draft_detailed(
        &mut self,
        last_token: u32,
        k_max: usize,
    ) -> Result<DFlashDraftDetailed, String> {
        let mut tokens = Vec::new();
        let mut conf_probs = Vec::new();
        let mut log_probs = Vec::new();
        let mut extra = DetailedCapture::default();
        self.draft_impl(
            last_token,
            k_max,
            &mut tokens,
            &mut conf_probs,
            &mut log_probs,
            Some(&mut extra),
        )?;
        Ok(DFlashDraftDetailed {
            tokens,
            conf_probs,
            log_probs,
            hidden: extra.hidden,
            top_ids: extra.top_ids,
            top_logits: extra.top_logits,
            top_mass: extra.top_mass,
            selector_scores: extra.selector_scores,
            selector_log_probs: extra.selector_log_probs,
        })
    }

    fn draft_impl(
        &mut self,
        anchor_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
        out_log_probs: &mut Vec<f32>,
        mut detailed: Option<&mut DetailedCapture>,
    ) -> Result<(), String> {
        out_tokens.clear();
        out_confidence.clear();
        out_log_probs.clear();

        let b = self.cfg.block_size;
        let n_pred = self.cfg.max_draft_tokens();
        let k_keep = k_max.min(n_pred);
        if k_keep == 0 {
            return Ok(());
        }
        let run_b = if self.cfg.block_causal { 1 + k_keep } else { b };

        let p_ctx = self.ctx_len;
        let hs = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let q_dim = nh * hd;
        let kv_dim = n_kv * hd;
        let inter = self.cfg.intermediate_size;
        let dv = self.cfg.draft_vocab_size;
        let full_vocab = self.cfg.vocab_size;
        let half = hd / 2;
        let eps = self.cfg.rms_norm_eps;
        let gqa_group = nh / n_kv;
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let conv_rows = self.cfg.conv_proj_rows();
        let conv_group = self.cfg.conv.map_or(0, |c| c.group_size);

        self.target_head
            .lookup_embed(anchor_token, &mut self.h_buf[..hs])?;
        for t in 1..run_b {
            self.h_buf[t * hs..(t + 1) * hs].copy_from_slice(&self.mask_embed);
        }

        for t in 0..run_b {
            let pos_f = (p_ctx + t) as f32;
            for i in 0..half {
                let ang = pos_f * self.inv_freq[i];
                self.cos_buf[t * half + i] = ang.cos();
                self.sin_buf[t * half + i] = ang.sin();
            }
        }

        let max_total_k = p_ctx + run_b;
        if self.scores_buf.len() < max_total_k {
            self.scores_buf.resize(max_total_k, 0.0);
        }

        let hs_ng = hs / 32;
        let q_ng = q_dim / 32;
        let inter_ng = inter / 32;
        let mut head_tmp = [0.0f32; 512];

        for l in 0..self.cfg.num_hidden_layers {
            for t in 0..run_b {
                rmsnorm(
                    &self.h_buf[t * hs..(t + 1) * hs],
                    &self.layers[l].input_layernorm,
                    eps,
                    &mut self.n_buf[t * hs..(t + 1) * hs],
                );
            }
            if self.fmt != DFlashQuantFormat::F32 {
                for t in 0..run_b {
                    quantize_act_q8_g32(
                        &self.n_buf[t * hs..(t + 1) * hs],
                        &mut self.act_q[t * hs..(t + 1) * hs],
                        &mut self.act_sc[t * hs_ng..(t + 1) * hs_ng],
                        &mut self.act_sum[t * hs_ng..(t + 1) * hs_ng],
                    );
                }
            }

            let attn_in = if let Some(conv) = &self.layers[l].attention_conv {
                mat_gemm_pool(
                    &self.pool,
                    &conv.kernel_projection,
                    run_b,
                    &self.n_buf[..run_b * hs],
                    &self.act_q[..run_b * hs],
                    &self.act_sc[..run_b * hs_ng],
                    &self.act_sum[..run_b * hs_ng],
                    &mut self.conv_d_buf[..run_b * conv_rows],
                );
                apply_dynamic_conv_side0(
                    &self.n_buf[..run_b * hs],
                    &conv.base_kernel,
                    &self.conv_d_buf[..run_b * conv_rows],
                    run_b,
                    hs,
                    conv_group,
                    &mut self.conv_x_buf[..run_b * hs],
                );
                if self.fmt != DFlashQuantFormat::F32 {
                    for t in 0..run_b {
                        quantize_act_q8_g32(
                            &self.conv_x_buf[t * hs..(t + 1) * hs],
                            &mut self.act_q[t * hs..(t + 1) * hs],
                            &mut self.act_sc[t * hs_ng..(t + 1) * hs_ng],
                            &mut self.act_sum[t * hs_ng..(t + 1) * hs_ng],
                        );
                    }
                }
                &self.conv_x_buf[..run_b * hs]
            } else {
                &self.n_buf[..run_b * hs]
            };

            mat_gemm_pool(
                &self.pool,
                &self.layers[l].q_proj,
                run_b,
                attn_in,
                &self.act_q[..run_b * hs],
                &self.act_sc[..run_b * hs_ng],
                &self.act_sum[..run_b * hs_ng],
                &mut self.q_buf[..run_b * q_dim],
            );
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].k_proj,
                run_b,
                attn_in,
                &self.act_q[..run_b * hs],
                &self.act_sc[..run_b * hs_ng],
                &self.act_sum[..run_b * hs_ng],
                &mut self.k_buf[..run_b * kv_dim],
            );
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].v_proj,
                run_b,
                attn_in,
                &self.act_q[..run_b * hs],
                &self.act_sc[..run_b * hs_ng],
                &self.act_sum[..run_b * hs_ng],
                &mut self.v_buf[..run_b * kv_dim],
            );

            for t in 0..run_b {
                let cos_t = &self.cos_buf[t * half..(t + 1) * half];
                let sin_t = &self.sin_buf[t * half..(t + 1) * half];
                for qh in 0..nh {
                    let base = t * q_dim + qh * hd;
                    let qs = &mut self.q_buf[base..base + hd];
                    rmsnorm(qs, &self.layers[l].q_norm, eps, &mut head_tmp[..hd]);
                    apply_half_split_rope(&mut head_tmp[..hd], cos_t, sin_t);
                    qs.copy_from_slice(&head_tmp[..hd]);
                }
                for kvh in 0..n_kv {
                    let base = t * kv_dim + kvh * hd;
                    let ks = &mut self.k_buf[base..base + hd];
                    rmsnorm(ks, &self.layers[l].k_norm, eps, &mut head_tmp[..hd]);
                    apply_half_split_rope(&mut head_tmp[..hd], cos_t, sin_t);
                    ks.copy_from_slice(&head_tmp[..hd]);
                }
            }

            self.attn_out[..run_b * q_dim].fill(0.0);
            for t in 0..run_b {
                let ctx_start = self.ctx_window_start(p_ctx, t);
                let n_ctx = p_ctx - ctx_start;
                let (blk_lo, blk_hi) = if self.cfg.block_causal {
                    let lo = match self.context_window {
                        Some(w) => (t + 1).saturating_sub(w),
                        None => 0,
                    };
                    (lo, t + 1)
                } else {
                    (0, run_b)
                };
                let n_blk = blk_hi - blk_lo;
                let total_k = n_ctx + n_blk;
                for qh in 0..nh {
                    let kvh = qh / gqa_group;
                    let q_vec = &self.q_buf[t * q_dim + qh * hd..t * q_dim + (qh + 1) * hd];
                    let scores = &mut self.scores_buf[..total_k];
                    let mut max_s = f32::NEG_INFINITY;

                    match &self.ctx_kv {
                        CtxKvStorage::F32 { k, .. } => {
                            let ck = &k[l];
                            for j in 0..n_ctx {
                                let kb = (ctx_start + j) * kv_dim + kvh * hd;
                                let s = dot_f32(q_vec, &ck[kb..kb + hd]) * attn_scale;
                                scores[j] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                        }
                        CtxKvStorage::F16 { k, .. } => {
                            let ck = &k[l];
                            for j in 0..n_ctx {
                                let kb = (ctx_start + j) * kv_dim + kvh * hd;
                                let s = dot_f32_f16_u16(q_vec, &ck[kb..kb + hd]) * attn_scale;
                                scores[j] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                        }
                    }
                    for bj in 0..n_blk {
                        let kb = (blk_lo + bj) * kv_dim + kvh * hd;
                        let s = dot_f32(q_vec, &self.k_buf[kb..kb + hd]) * attn_scale;
                        scores[n_ctx + bj] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }

                    let mut sum_exp = 0.0f32;
                    for s in scores.iter_mut() {
                        let e = (*s - max_s).exp();
                        *s = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0 / sum_exp;
                    let out_h = &mut self.attn_out[t * q_dim + qh * hd..t * q_dim + (qh + 1) * hd];
                    match &self.ctx_kv {
                        CtxKvStorage::F32 { v, .. } => {
                            let cv = &v[l];
                            for j in 0..n_ctx {
                                let w = scores[j] * inv_sum;
                                let vb = (ctx_start + j) * kv_dim + kvh * hd;
                                for d in 0..hd {
                                    out_h[d] += w * cv[vb + d];
                                }
                            }
                        }
                        CtxKvStorage::F16 { v, .. } => {
                            let cv = &v[l];
                            for j in 0..n_ctx {
                                let w = scores[j] * inv_sum;
                                let vb = (ctx_start + j) * kv_dim + kvh * hd;
                                axpy_f32_f16_u16(w, &cv[vb..vb + hd], out_h);
                            }
                        }
                    }
                    for bj in 0..n_blk {
                        let w = scores[n_ctx + bj] * inv_sum;
                        let vb = (blk_lo + bj) * kv_dim + kvh * hd;
                        for d in 0..hd {
                            out_h[d] += w * self.v_buf[vb + d];
                        }
                    }
                }
            }

            if self.fmt != DFlashQuantFormat::F32 {
                for t in 0..run_b {
                    quantize_act_q8_g32(
                        &self.attn_out[t * q_dim..(t + 1) * q_dim],
                        &mut self.act_q[t * q_dim..(t + 1) * q_dim],
                        &mut self.act_sc[t * q_ng..(t + 1) * q_ng],
                        &mut self.act_sum[t * q_ng..(t + 1) * q_ng],
                    );
                }
            }
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].o_proj,
                run_b,
                &self.attn_out[..run_b * q_dim],
                &self.act_q[..run_b * q_dim],
                &self.act_sc[..run_b * q_ng],
                &self.act_sum[..run_b * q_ng],
                &mut self.o_buf[..run_b * hs],
            );
            if let Some(conv) = &self.layers[l].attention_conv {
                apply_dynamic_conv_side1_residual(
                    &self.o_buf[..run_b * hs],
                    &conv.base_kernel,
                    &self.conv_d_buf[..run_b * conv_rows],
                    run_b,
                    hs,
                    conv_group,
                    &mut self.h_buf[..run_b * hs],
                );
            } else {
                for i in 0..run_b * hs {
                    self.h_buf[i] += self.o_buf[i];
                }
            }

            for t in 0..run_b {
                rmsnorm(
                    &self.h_buf[t * hs..(t + 1) * hs],
                    &self.layers[l].post_attention_layernorm,
                    eps,
                    &mut self.n_buf[t * hs..(t + 1) * hs],
                );
            }
            if self.fmt != DFlashQuantFormat::F32 {
                for t in 0..run_b {
                    quantize_act_q8_g32(
                        &self.n_buf[t * hs..(t + 1) * hs],
                        &mut self.act_q[t * hs..(t + 1) * hs],
                        &mut self.act_sc[t * hs_ng..(t + 1) * hs_ng],
                        &mut self.act_sum[t * hs_ng..(t + 1) * hs_ng],
                    );
                }
            }

            let mlp_in = if let Some(conv) = &self.layers[l].mlp_conv {
                mat_gemm_pool(
                    &self.pool,
                    &conv.kernel_projection,
                    run_b,
                    &self.n_buf[..run_b * hs],
                    &self.act_q[..run_b * hs],
                    &self.act_sc[..run_b * hs_ng],
                    &self.act_sum[..run_b * hs_ng],
                    &mut self.conv_d_buf[..run_b * conv_rows],
                );
                apply_dynamic_conv_side0(
                    &self.n_buf[..run_b * hs],
                    &conv.base_kernel,
                    &self.conv_d_buf[..run_b * conv_rows],
                    run_b,
                    hs,
                    conv_group,
                    &mut self.conv_x_buf[..run_b * hs],
                );
                if self.fmt != DFlashQuantFormat::F32 {
                    for t in 0..run_b {
                        quantize_act_q8_g32(
                            &self.conv_x_buf[t * hs..(t + 1) * hs],
                            &mut self.act_q[t * hs..(t + 1) * hs],
                            &mut self.act_sc[t * hs_ng..(t + 1) * hs_ng],
                            &mut self.act_sum[t * hs_ng..(t + 1) * hs_ng],
                        );
                    }
                }
                &self.conv_x_buf[..run_b * hs]
            } else {
                &self.n_buf[..run_b * hs]
            };

            mat_gemm_pool(
                &self.pool,
                &self.layers[l].gate_proj,
                run_b,
                mlp_in,
                &self.act_q[..run_b * hs],
                &self.act_sc[..run_b * hs_ng],
                &self.act_sum[..run_b * hs_ng],
                &mut self.mlp_gate[..run_b * inter],
            );
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].up_proj,
                run_b,
                mlp_in,
                &self.act_q[..run_b * hs],
                &self.act_sc[..run_b * hs_ng],
                &self.act_sum[..run_b * hs_ng],
                &mut self.mlp_up[..run_b * inter],
            );
            for i in 0..run_b * inter {
                self.mlp_gate[i] = silu(self.mlp_gate[i]) * self.mlp_up[i];
            }
            if self.fmt != DFlashQuantFormat::F32 {
                for t in 0..run_b {
                    quantize_act_q8_g32(
                        &self.mlp_gate[t * inter..(t + 1) * inter],
                        &mut self.act_q[t * inter..(t + 1) * inter],
                        &mut self.act_sc[t * inter_ng..(t + 1) * inter_ng],
                        &mut self.act_sum[t * inter_ng..(t + 1) * inter_ng],
                    );
                }
            }
            mat_gemm_pool(
                &self.pool,
                &self.layers[l].down_proj,
                run_b,
                &self.mlp_gate[..run_b * inter],
                &self.act_q[..run_b * inter],
                &self.act_sc[..run_b * inter_ng],
                &self.act_sum[..run_b * inter_ng],
                &mut self.mlp_down[..run_b * hs],
            );
            if let Some(conv) = &self.layers[l].mlp_conv {
                apply_dynamic_conv_side1_residual(
                    &self.mlp_down[..run_b * hs],
                    &conv.base_kernel,
                    &self.conv_d_buf[..run_b * conv_rows],
                    run_b,
                    hs,
                    conv_group,
                    &mut self.h_buf[..run_b * hs],
                );
            } else {
                for i in 0..run_b * hs {
                    self.h_buf[i] += self.mlp_down[i];
                }
            }
        }

        let norm_rows = if detailed.is_some() { run_b } else { 1 + k_keep };
        let head_rows = if detailed.is_some() { run_b - 1 } else { k_keep };
        let norm_end = norm_rows.max(1 + head_rows);
        for t in 0..norm_end {
            rmsnorm(
                &self.h_buf[t * hs..(t + 1) * hs],
                &self.norm,
                eps,
                &mut self.n_buf[t * hs..(t + 1) * hs],
            );
        }
        if let Some(det) = detailed.as_deref_mut() {
            det.hidden = self.n_buf[..run_b * hs].to_vec();
        }

        let draft_h = &self.n_buf[hs..(1 + head_rows) * hs];
        if self.base_logits.len() < head_rows * dv {
            self.base_logits.resize(head_rows * dv, 0.0);
        }

        let need_act_q_head = (self.draft_lm_head.is_some() && self.fmt != DFlashQuantFormat::F32)
            || (self.draft_lm_head.is_none()
                && matches!(self.target_head, DSparkTargetHead::WeightSource { .. })
                && hs.is_multiple_of(32))
            || (self.selector.is_some() && self.fmt != DFlashQuantFormat::F32);
        if need_act_q_head {
            for t in 0..head_rows {
                quantize_act_q8_g32(
                    &draft_h[t * hs..(t + 1) * hs],
                    &mut self.act_q[t * hs..(t + 1) * hs],
                    &mut self.act_sc[t * hs_ng..(t + 1) * hs_ng],
                    &mut self.act_sum[t * hs_ng..(t + 1) * hs_ng],
                );
            }
        }

        if let Some(lm_head) = &self.draft_lm_head {
            mat_gemm_pool(
                &self.pool,
                lm_head,
                head_rows,
                draft_h,
                &self.act_q[..head_rows * hs],
                &self.act_sc[..head_rows * hs_ng],
                &self.act_sum[..head_rows * hs_ng],
                &mut self.base_logits[..head_rows * dv],
            );
        } else if let Some(d2t) = &self.draft_to_target {
            if self.full_logits_scratch.len() < head_rows * full_vocab {
                self.full_logits_scratch.resize(head_rows * full_vocab, 0.0);
            }
            self.target_head.lm_head_gemm(
                &self.pool,
                head_rows,
                draft_h,
                &self.act_q[..head_rows * hs],
                &self.act_sc[..head_rows * hs_ng],
                &self.act_sum[..head_rows * hs_ng],
                &mut self.full_logits_scratch[..head_rows * full_vocab],
            )?;
            for t in 0..head_rows {
                let src = &self.full_logits_scratch[t * full_vocab..(t + 1) * full_vocab];
                let dst = &mut self.base_logits[t * dv..(t + 1) * dv];
                for (di, &tid) in d2t.iter().enumerate() {
                    dst[di] = src[tid as usize];
                }
            }
        } else {
            self.target_head.lm_head_gemm(
                &self.pool,
                head_rows,
                draft_h,
                &self.act_q[..head_rows * hs],
                &self.act_sc[..head_rows * hs_ng],
                &self.act_sum[..head_rows * hs_ng],
                &mut self.base_logits[..head_rows * dv],
            )?;
        }

        if let Some(sel_cfg) = self.cfg.selector {
            let sel = self
                .selector
                .as_ref()
                .ok_or_else(|| "DFlash selector weights missing".to_string())?;
            let rank = sel_cfg.rank;
            let top_k = sel_cfg.top_k.min(dv);

            mat_gemm_pool(
                &self.pool,
                &sel.hidden_projection,
                head_rows,
                draft_h,
                &self.act_q[..head_rows * hs],
                &self.act_sc[..head_rows * hs_ng],
                &self.act_sum[..head_rows * hs_ng],
                &mut self.sel_hp_buf[..head_rows * rank],
            );

            let mut cand_draft = Vec::with_capacity(head_rows * top_k);
            let mut cand_target = Vec::with_capacity(head_rows * top_k);
            let mut cand_u = Vec::with_capacity(head_rows * top_k);
            let mut cand_mass = Vec::with_capacity(head_rows);

            for d in 0..head_rows {
                let row = &self.base_logits[d * dv..(d + 1) * dv];
                let (ids, vals, mass) = top_k_and_mass(row, top_k);
                for &id in &ids {
                    cand_draft.push(id);
                    cand_target.push(self.map_draft_id(id));
                }
                cand_u.extend_from_slice(&vals);
                cand_mass.push(mass);
            }

            if let Some(det) = detailed.as_deref_mut() {
                det.top_ids = cand_target.clone();
                det.top_logits = cand_u.clone();
                det.top_mass = cand_mass.clone();
                det.selector_scores.clear();
                det.selector_log_probs.clear();
            }

            let score_candidates = |pred_tok: u32,
                                    d: usize,
                                    pred_row: &mut [f32],
                                    succ_row: &mut [f32],
                                    q_row: &mut [f32],
                                    scores_out: &mut [f32],
                                    logp_out: &mut [f32]|
             -> Result<(), String> {
                sel.predecessor_codebook
                    .decode_row_f32(pred_tok as usize, pred_row)?;
                let hp = &self.sel_hp_buf[d * rank..(d + 1) * rank];
                for r in 0..rank {
                    q_row[r] = pred_row[r] * hp[r];
                }
                let mut max_s = f32::NEG_INFINITY;
                for c in 0..top_k {
                    let b_draft = cand_draft[d * top_k + c] as usize;
                    sel.successor_codebook.decode_row_f32(b_draft, succ_row)?;
                    let s = cand_u[d * top_k + c] + dot_f32(q_row, succ_row);
                    scores_out[c] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &s in &scores_out[..top_k] {
                    sum_exp += ((s as f64) - (max_s as f64)).exp();
                }
                let lse = (max_s as f64) + sum_exp.ln();
                let mass_d = cand_mass[d] as f64;
                for c in 0..top_k {
                    logp_out[c] = ((scores_out[c] as f64) - lse + mass_d) as f32;
                }
                Ok(())
            };

            let mut step_scores = vec![0.0f32; top_k];
            let mut step_logp = vec![0.0f32; top_k];

            let mut prev = anchor_token;
            for d in 0..k_keep {
                score_candidates(
                    prev,
                    d,
                    &mut self.sel_pred_row,
                    &mut self.sel_succ_row,
                    &mut self.sel_q_row,
                    &mut step_scores,
                    &mut step_logp,
                )?;
                let mut best_c = 0usize;
                let mut best_s = step_scores[0];
                for (c, &s) in step_scores.iter().enumerate().skip(1) {
                    if s > best_s {
                        best_s = s;
                        best_c = c;
                    }
                }
                if let Some(det) = detailed.as_deref_mut() {
                    det.selector_scores.extend_from_slice(&step_scores);
                    det.selector_log_probs.extend_from_slice(&step_logp);
                }
                let tok = cand_target[d * top_k + best_c];
                let lp = step_logp[best_c];
                out_tokens.push(tok);
                out_log_probs.push(lp);
                out_confidence.push(lp.exp());
                prev = tok;
            }
        } else {
            for d in 0..head_rows {
                let row = &self.base_logits[d * dv..(d + 1) * dv];
                let (ids, vals, mass) = top_k_and_mass(row, 1);
                let tok = self.map_draft_id(ids[0]);
                if let Some(det) = detailed.as_deref_mut() {
                    det.top_ids.push(tok);
                    det.top_logits.push(vals[0]);
                    det.top_mass.push(mass);
                }
                if d < k_keep {
                    out_tokens.push(tok);
                    out_log_probs.push(mass);
                    out_confidence.push(mass.exp());
                }
            }
        }

        Ok(())
    }
}

#[derive(Default)]
struct DetailedCapture {
    hidden: Vec<f32>,
    top_ids: Vec<u32>,
    top_logits: Vec<f32>,
    top_mass: Vec<f32>,
    selector_scores: Vec<f32>,
    selector_log_probs: Vec<f32>,
}

impl AuxHiddenSink for DFlashCpuDrafter {
    fn prefers_device_buffer(&self) -> bool {
        false
    }

    fn on_aux_chunk(
        &mut self,
        start_pos: usize,
        count: usize,
        chunk: AuxHiddenChunk<'_>,
    ) -> Result<(), String> {
        match chunk {
            AuxHiddenChunk::HostF32(sl) => self.ingest_aux_context(start_pos, count, sl),
            AuxHiddenChunk::DeviceBuffer { .. } => {
                Err("DFlashCpuDrafter requires AuxHiddenChunk::HostF32".into())
            }
        }
    }

    fn rollback(&mut self, pos: usize) {
        DFlashCpuDrafter::rollback(self, pos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::dflash::{DFlashConvConfig, DFlashSelectorConfig, DFlashVariant};
    use aegon_core::mtp_weights::SafetensorsFile;

    fn build_synthetic_safetensors(tensors: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header_entries = Vec::new();
        let mut payload = Vec::new();
        for &(name, dtype, shape, raw) in tensors {
            let start = payload.len();
            payload.extend_from_slice(raw);
            let end = payload.len();
            let shape_s = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", header_entries.join(","));
        let hbytes = header.as_bytes();
        let mut buf = Vec::with_capacity(8 + hbytes.len() + payload.len());
        buf.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(hbytes);
        buf.extend_from_slice(&payload);
        buf
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn make_tiny_dflash(
        variant: DFlashVariant,
        sliding_window: Option<usize>,
        with_draft_lm_head: bool,
    ) -> (DFlashLoader, Vec<f32>, Vec<f32>) {
        let is_v2 = variant.is_v2();
        let vocab_size = 32usize;
        let draft_vocab_size = if variant == DFlashVariant::SpeculatorsDFlashV1 {
            16
        } else {
            vocab_size
        };
        let head_dim = if variant == DFlashVariant::SpeculatorsDFlash2 {
            16
        } else {
            8
        };
        let hidden_size = 64usize;
        let num_attention_heads = hidden_size / head_dim;
        let num_key_value_heads = (num_attention_heads / 2).max(1);
        let cfg = DFlashConfig {
            variant,
            architecture: match variant {
                DFlashVariant::Lfm3DFlash2 => "DFlash2DraftLfm3".into(),
                DFlashVariant::RadixArkDFlash2 | DFlashVariant::SpeculatorsDFlash2 => {
                    "DFlash2DraftModel".into()
                }
                DFlashVariant::SpeculatorsDFlashV1 => "DFlashDraftModel".into(),
            },
            verifier_architecture: None,
            vocab_size,
            draft_vocab_size,
            hidden_size,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_is_neox_style: variant != DFlashVariant::Lfm3DFlash2,
            sliding_window,
            block_causal: matches!(
                variant,
                DFlashVariant::RadixArkDFlash2 | DFlashVariant::SpeculatorsDFlashV1
            ),
            block_size: 5,
            mask_token_id: 31,
            target_layer_ids: vec![0, 1],
            num_target_layers: Some(2),
            conv: is_v2.then_some(DFlashConvConfig {
                kernel_size: 2,
                group_size: 8,
            }),
            selector: is_v2.then_some(DFlashSelectorConfig { rank: 32, top_k: 4 }),
            eos_token_ids: vec![0],
        };

        let mut seed = 0xDF1A_5401u64 ^ (variant as u64).wrapping_mul(0x9E37_79B9);
        let mut nf = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.25
        };
        let mut mk = |n: usize| -> Vec<f32> { (0..n).map(|_| nf()).collect() };

        let hs = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let conv_rows = cfg.conv_proj_rows();

        let (op_name, qn_name, kn_name, g_name, u_name, d_name) =
            if variant == DFlashVariant::Lfm3DFlash2 {
                ("out_proj", "q_layernorm", "k_layernorm", "w1", "w3", "w2")
            } else {
                ("o_proj", "q_norm", "k_norm", "gate_proj", "up_proj", "down_proj")
            };

        let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        owned.push((
            "fc.weight".into(),
            "F32",
            vec![hs, cfg.aux_dim()],
            f32_bytes(&mk(hs * cfg.aux_dim())),
        ));
        owned.push((
            "hidden_norm.weight".into(),
            "F32",
            vec![hs],
            f32_bytes(&(0..hs).map(|i| 0.8 + (i % 5) as f32 * 0.1).collect::<Vec<_>>()),
        ));
        owned.push((
            "norm.weight".into(),
            "F32",
            vec![hs],
            f32_bytes(&(0..hs).map(|i| 0.9 + (i % 4) as f32 * 0.05).collect::<Vec<_>>()),
        ));
        for l in 0..cfg.num_hidden_layers {
            owned.push((
                format!("layers.{l}.input_layernorm.weight"),
                "F32",
                vec![hs],
                f32_bytes(&vec![1.0; hs]),
            ));
            owned.push((
                format!("layers.{l}.post_attention_layernorm.weight"),
                "F32",
                vec![hs],
                f32_bytes(&vec![1.0; hs]),
            ));
            owned.push((
                format!("layers.{l}.self_attn.q_proj.weight"),
                "F32",
                vec![q_dim, hs],
                f32_bytes(&mk(q_dim * hs)),
            ));
            owned.push((
                format!("layers.{l}.self_attn.k_proj.weight"),
                "F32",
                vec![kv_dim, hs],
                f32_bytes(&mk(kv_dim * hs)),
            ));
            owned.push((
                format!("layers.{l}.self_attn.v_proj.weight"),
                "F32",
                vec![kv_dim, hs],
                f32_bytes(&mk(kv_dim * hs)),
            ));
            owned.push((
                format!("layers.{l}.self_attn.{op_name}.weight"),
                "F32",
                vec![hs, q_dim],
                f32_bytes(&mk(hs * q_dim)),
            ));
            owned.push((
                format!("layers.{l}.self_attn.{qn_name}.weight"),
                "F32",
                vec![cfg.head_dim],
                f32_bytes(
                    &(0..cfg.head_dim)
                        .map(|i| 0.8 + i as f32 * 0.04)
                        .collect::<Vec<_>>(),
                ),
            ));
            owned.push((
                format!("layers.{l}.self_attn.{kn_name}.weight"),
                "F32",
                vec![cfg.head_dim],
                f32_bytes(
                    &(0..cfg.head_dim)
                        .map(|i| 0.7 + i as f32 * 0.05)
                        .collect::<Vec<_>>(),
                ),
            ));
            owned.push((
                format!("layers.{l}.mlp.{g_name}.weight"),
                "F32",
                vec![inter, hs],
                f32_bytes(&mk(inter * hs)),
            ));
            owned.push((
                format!("layers.{l}.mlp.{u_name}.weight"),
                "F32",
                vec![inter, hs],
                f32_bytes(&mk(inter * hs)),
            ));
            owned.push((
                format!("layers.{l}.mlp.{d_name}.weight"),
                "F32",
                vec![hs, inter],
                f32_bytes(&mk(hs * inter)),
            ));
            if is_v2 {
                let mut bk = mk(2 * 2 * hs);
                for v in &mut bk {
                    *v *= 0.25;
                }
                for i in 0..hs {
                    bk[i] += 1.0;
                    bk[2 * hs + i] += 1.0;
                }
                let kproj: Vec<f32> = mk(conv_rows * hs).into_iter().map(|v| v * 0.2).collect();
                owned.push((
                    format!("layers.{l}.attention_conv.base_kernel"),
                    "F32",
                    vec![2, 2, hs],
                    f32_bytes(&bk),
                ));
                owned.push((
                    format!("layers.{l}.attention_conv.kernel_projection.weight"),
                    "F32",
                    vec![conv_rows, hs],
                    f32_bytes(&kproj),
                ));
                owned.push((
                    format!("layers.{l}.mlp_conv.base_kernel"),
                    "F32",
                    vec![2, 2, hs],
                    f32_bytes(&bk),
                ));
                owned.push((
                    format!("layers.{l}.mlp_conv.kernel_projection.weight"),
                    "F32",
                    vec![conv_rows, hs],
                    f32_bytes(&kproj),
                ));
            }
        }
        if let Some(sc) = cfg.selector {
            owned.push((
                "candidate_selector.hidden_projection.weight".into(),
                "F32",
                vec![sc.rank, hs],
                f32_bytes(&mk(sc.rank * hs)),
            ));
            owned.push((
                "candidate_selector.predecessor_codebook".into(),
                "F32",
                vec![vocab_size, sc.rank],
                f32_bytes(&mk(vocab_size * sc.rank)),
            ));
            owned.push((
                "candidate_selector.successor_codebook".into(),
                "F32",
                vec![draft_vocab_size, sc.rank],
                f32_bytes(&mk(draft_vocab_size * sc.rank)),
            ));
        }
        if cfg.has_reduced_vocab() {
            let d2t: Vec<u8> = (0..draft_vocab_size)
                .map(|d| (d as i64) * 2 - (d as i64))
                .flat_map(|delta| delta.to_le_bytes())
                .collect();
            owned.push(("d2t".into(), "I64", vec![draft_vocab_size], d2t));
            if with_draft_lm_head {
                owned.push((
                    "lm_head.weight".into(),
                    "F32",
                    vec![draft_vocab_size, hs],
                    f32_bytes(&mk(draft_vocab_size * hs)),
                ));
            }
        }

        let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
            .collect();
        let raw = build_synthetic_safetensors(&refs);
        let st = SafetensorsFile::from_bytes(raw).unwrap();
        let loader = DFlashLoader::from_parts(cfg, st).unwrap();
        let embed: Vec<f32> = mk(vocab_size * hs).into_iter().map(|v| v * 4.0).collect();
        let lm_head = mk(vocab_size * hs);
        (loader, embed, lm_head)
    }

    #[test]
    fn dynamic_conv_row0_zero_padded_and_causal_taps() {
        let block = 3usize;
        let hs = 4usize;
        let group_size = 2usize;
        let ng = hs / group_size;
        let base = vec![
            1.0, 2.0, 3.0, 4.0,
            0.5, 0.25, -0.5, 1.0,
            2.0, 1.0, 0.5, -1.0,
            0.1, 0.2, 0.3, 0.4,
        ];
        let mut d = vec![0.0f32; block * 4 * ng];
        d[0] = 0.1;
        d[1] = 0.2;
        d[2] = 9.0;
        d[3] = 8.0;
        d[4] = 0.5;
        d[5] = -0.5;
        d[6] = 7.0;
        d[7] = 6.0;
        d[8] = -0.1;
        d[9] = 0.3;
        d[10] = 0.2;
        d[11] = -0.2;
        d[12] = 0.25;
        d[13] = 0.75;
        d[14] = 0.5;
        d[15] = -0.1;

        let x = vec![
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            -1.0, -2.0, -3.0, -4.0,
        ];
        let mut out = vec![0.0f32; block * hs];
        apply_dynamic_conv_side0(&x, &base, &d, block, hs, group_size, &mut out);

        assert!((out[0] - (1.0 + 0.1) * 1.0).abs() < 1e-6);
        assert!((out[1] - (2.0 + 0.1) * 2.0).abs() < 1e-6);
        assert!((out[2] - (3.0 + 0.2) * 3.0).abs() < 1e-6);
        assert!((out[3] - (4.0 + 0.2) * 4.0).abs() < 1e-6);

        assert!((out[4] - ((1.0 - 0.1) * 5.0 + (0.5 + 0.2) * 1.0)).abs() < 1e-6);
        assert!((out[6] - ((3.0 + 0.3) * 7.0 + (-0.5 - 0.2) * 3.0)).abs() < 1e-6);

        let mut h = vec![10.0f32; block * hs];
        apply_dynamic_conv_side1_residual(&x, &base, &d, block, hs, group_size, &mut h);
        assert!((h[0] - (10.0 + (2.0 + 0.5) * 1.0)).abs() < 1e-6);
        assert!((h[2] - (10.0 + (0.5 - 0.5) * 3.0)).abs() < 1e-6);
        assert!((h[4] - (10.0 + (2.0 + 0.25) * 5.0 + (0.1 + 0.5) * 1.0)).abs() < 1e-6);
    }

    #[test]
    fn selector_overrides_unary_argmax_and_confidence_is_exp_logp() {
        let (loader, embed, lm_head) = make_tiny_dflash(DFlashVariant::Lfm3DFlash2, None, false);
        let cfg = loader.cfg().clone();
        let mut d_greedy = DFlashCpuDrafter::from_loader(
            &loader,
            DSparkTargetHead::InMemoryF32 {
                vocab_size: cfg.vocab_size,
                hidden_size: cfg.hidden_size,
                embed: embed.clone(),
                lm_head: lm_head.clone(),
            },
            DFlashQuantFormat::F32,
            32,
            2,
        )
        .unwrap();
        let aux = vec![0.1f32; 4 * cfg.aux_dim()];
        d_greedy.ingest_aux_context(0, 4, &aux).unwrap();

        let det_g = d_greedy.draft_detailed(2, cfg.max_draft_tokens()).unwrap();
        assert_eq!(det_g.tokens.len(), cfg.max_draft_tokens());
        assert_eq!(det_g.hidden.len(), cfg.block_size * cfg.hidden_size);
        let top_k = cfg.selector.unwrap().top_k;
        for step in 0..cfg.max_draft_tokens() {
            let lp = det_g.log_probs[step];
            assert!(lp <= 1e-6, "logp must be <= 0, got {lp}");
            assert!((det_g.conf_probs[step] - lp.exp()).abs() < 1e-6);
            let step_lps = &det_g.selector_log_probs[step * top_k..(step + 1) * top_k];
            let sum_p: f32 = step_lps.iter().map(|v| v.exp()).sum();
            let expected_mass = det_g.top_mass[step].exp();
            assert!(
                (sum_p - expected_mass).abs() < 1e-5,
                "sum exp(logp) {sum_p} != exp(mass) {expected_mass}"
            );
            let step_scores = &det_g.selector_scores[step * top_k..(step + 1) * top_k];
            let best_c = step_scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0;
            assert_eq!(det_g.tokens[step], det_g.top_ids[step * top_k + best_c]);
        }

        for k in 1..=cfg.max_draft_tokens() {
            let mut toks = Vec::new();
            let mut conf = Vec::new();
            d_greedy.draft(2, k, &mut toks, &mut conf).unwrap();
            assert_eq!(toks, det_g.tokens[..k]);
            assert_eq!(conf, det_g.conf_probs[..k]);
        }
    }

    #[test]
    fn block_causal_masks_future_block_rows_while_bidirectional_uses_them() {
        let aux = vec![0.1f32; 4 * 128];
        for (variant, expect_same_row0) in [
            (DFlashVariant::RadixArkDFlash2, true),
            (DFlashVariant::Lfm3DFlash2, false),
        ] {
            let (loader, embed, lm_head) = make_tiny_dflash(variant, None, false);
            let cfg = loader.cfg().clone();
            let mut embed_alt = embed.clone();
            let mask_off = (cfg.mask_token_id as usize) * cfg.hidden_size;
            for v in &mut embed_alt[mask_off..mask_off + cfg.hidden_size] {
                *v = -*v * 4.0 + 0.5;
            }
            let run = |e: Vec<f32>| {
                let mut d = DFlashCpuDrafter::from_loader(
                    &loader,
                    DSparkTargetHead::InMemoryF32 {
                        vocab_size: cfg.vocab_size,
                        hidden_size: cfg.hidden_size,
                        embed: e,
                        lm_head: lm_head.clone(),
                    },
                    DFlashQuantFormat::F32,
                    32,
                    2,
                )
                .unwrap();
                d.ingest_aux_context(0, 4, &aux).unwrap();
                d.draft_detailed(3, cfg.max_draft_tokens()).unwrap()
            };
            let r1 = run(embed);
            let r2 = run(embed_alt);
            let row0_eq = r1.hidden[..cfg.hidden_size]
                .iter()
                .zip(&r2.hidden[..cfg.hidden_size])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert_eq!(row0_eq, expect_same_row0, "variant={variant:?}");
        }
    }

    #[test]
    fn sliding_window_edge_ignores_evicted_context_and_uses_in_window_context() {
        let (loader_sw, embed, lm_head) =
            make_tiny_dflash(DFlashVariant::RadixArkDFlash2, Some(4), false);
        let cfg = loader_sw.cfg().clone();
        let aux_dim = cfg.aux_dim();
        let aux_a: Vec<f32> = (0..6 * aux_dim)
            .map(|i| (((i * 17 + 3) % 89) as f32 - 44.0) * 0.03)
            .collect();
        let mut aux_evicted = aux_a.clone();
        for v in &mut aux_evicted[..3 * aux_dim] {
            *v = -*v * 3.0 + 0.7;
        }
        let mut aux_edge = aux_a.clone();
        for v in &mut aux_edge[3 * aux_dim..4 * aux_dim] {
            *v = -*v * 3.0 + 0.7;
        }

        let run_sw = |aux: &[f32]| {
            let mut d = DFlashCpuDrafter::from_loader(
                &loader_sw,
                DSparkTargetHead::InMemoryF32 {
                    vocab_size: cfg.vocab_size,
                    hidden_size: cfg.hidden_size,
                    embed: embed.clone(),
                    lm_head: lm_head.clone(),
                },
                DFlashQuantFormat::F32,
                32,
                2,
            )
            .unwrap();
            d.ingest_aux_context(0, 6, aux).unwrap();
            d.draft_detailed(5, cfg.max_draft_tokens()).unwrap()
        };

        let r_a = run_sw(&aux_a);
        let r_evicted = run_sw(&aux_evicted);
        let r_edge = run_sw(&aux_edge);

        assert_eq!(
            r_a.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            r_evicted.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(r_a.tokens, r_evicted.tokens);
        assert_ne!(
            r_a.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            r_edge.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let (loader_bidir_sw, embed_b, lm_head_b) =
            make_tiny_dflash(DFlashVariant::SpeculatorsDFlash2, Some(4), false);
        let run_bidir_sw = |aux: &[f32]| {
            let mut d = DFlashCpuDrafter::from_loader(
                &loader_bidir_sw,
                DSparkTargetHead::InMemoryF32 {
                    vocab_size: cfg.vocab_size,
                    hidden_size: cfg.hidden_size,
                    embed: embed_b.clone(),
                    lm_head: lm_head_b.clone(),
                },
                DFlashQuantFormat::F32,
                32,
                2,
            )
            .unwrap();
            d.ingest_aux_context(0, 6, aux).unwrap();
            d.draft_detailed(5, cfg.max_draft_tokens()).unwrap()
        };
        let rb_a = run_bidir_sw(&aux_a);
        let rb_ev = run_bidir_sw(&aux_evicted);
        let rb_edge = run_bidir_sw(&aux_edge);
        assert_eq!(
            rb_a.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            rb_ev.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_ne!(
            rb_a.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            rb_edge.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let (loader_full, embed_f, lm_head_f) =
            make_tiny_dflash(DFlashVariant::Lfm3DFlash2, None, false);
        let run_full = |aux: &[f32]| {
            let mut d = DFlashCpuDrafter::from_loader(
                &loader_full,
                DSparkTargetHead::InMemoryF32 {
                    vocab_size: cfg.vocab_size,
                    hidden_size: cfg.hidden_size,
                    embed: embed_f.clone(),
                    lm_head: lm_head_f.clone(),
                },
                DFlashQuantFormat::F32,
                32,
                2,
            )
            .unwrap();
            d.ingest_aux_context(0, 6, aux).unwrap();
            d.draft_detailed(5, cfg.max_draft_tokens()).unwrap()
        };
        let rf_a = run_full(&aux_a);
        let rf_ev = run_full(&aux_evicted);
        assert_ne!(
            rf_a.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            rf_ev.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn all_variants_rollback_reset_partial_k_max_and_quant_consistency() {
        let cases = [
            (DFlashVariant::Lfm3DFlash2, None, false),
            (DFlashVariant::RadixArkDFlash2, Some(8), false),
            (DFlashVariant::SpeculatorsDFlash2, Some(8), false),
            (DFlashVariant::SpeculatorsDFlashV1, Some(8), true),
            (DFlashVariant::SpeculatorsDFlashV1, Some(8), false),
        ];
        for (variant, sw, with_lm_head) in cases {
            let (loader, embed, lm_head) = make_tiny_dflash(variant, sw, with_lm_head);
            let cfg = loader.cfg().clone();
            let aux_dim = cfg.aux_dim();
            let aux_all: Vec<f32> = (0..10 * aux_dim)
                .map(|i| (((i * 23 + 11) % 97) as f32 - 48.0) * 0.03)
                .collect();

            let mk = |fmt: DFlashQuantFormat| {
                DFlashCpuDrafter::from_loader(
                    &loader,
                    DSparkTargetHead::InMemoryF32 {
                        vocab_size: cfg.vocab_size,
                        hidden_size: cfg.hidden_size,
                        embed: embed.clone(),
                        lm_head: lm_head.clone(),
                    },
                    fmt,
                    64,
                    2,
                )
                .unwrap()
            };

            let mut d_one = mk(DFlashQuantFormat::F32);
            d_one.ingest_aux_context(0, 10, &aux_all).unwrap();
            let r_one = d_one.draft_detailed(4, cfg.max_draft_tokens()).unwrap();

            if variant == DFlashVariant::SpeculatorsDFlashV1 {
                for &tok in &r_one.tokens {
                    assert_eq!(tok % 2, 0, "reduced vocab map only contains even target IDs");
                }
            }

            for k in 1..=cfg.max_draft_tokens() {
                let mut toks = Vec::new();
                let mut conf = Vec::new();
                d_one.draft(4, k, &mut toks, &mut conf).unwrap();
                assert_eq!(toks, r_one.tokens[..k], "variant={variant:?} k={k}");
                assert_eq!(conf, r_one.conf_probs[..k], "variant={variant:?} k={k}");
                let det_k = d_one.draft_detailed(4, k).unwrap();
                assert_eq!(det_k.tokens, r_one.tokens[..k], "variant={variant:?} k={k}");
                assert_eq!(
                    det_k.hidden[..(1 + k) * cfg.hidden_size]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    r_one.hidden[..(1 + k) * cfg.hidden_size]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "variant={variant:?} k={k} hidden mismatch"
                );
            }

            let mut d_chk = mk(DFlashQuantFormat::F32);
            d_chk
                .on_aux_chunk(0, 3, AuxHiddenChunk::HostF32(&aux_all[..3 * aux_dim]))
                .unwrap();
            d_chk
                .on_aux_chunk(
                    3,
                    4,
                    AuxHiddenChunk::HostF32(&aux_all[3 * aux_dim..7 * aux_dim]),
                )
                .unwrap();
            d_chk
                .on_aux_chunk(
                    7,
                    3,
                    AuxHiddenChunk::HostF32(&aux_all[7 * aux_dim..10 * aux_dim]),
                )
                .unwrap();
            let r_chk = d_chk.draft_detailed(4, cfg.max_draft_tokens()).unwrap();
            assert_eq!(r_one.tokens, r_chk.tokens);
            assert_eq!(
                r_one.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                r_chk.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            let mut dummy_t = Vec::new();
            let mut dummy_c = Vec::new();
            d_chk.draft(9, cfg.max_draft_tokens(), &mut dummy_t, &mut dummy_c).unwrap();
            assert_eq!(d_chk.ctx_len(), 10);

            d_chk.rollback(6);
            assert_eq!(d_chk.ctx_len(), 6);
            d_chk
                .ingest_aux_context(6, 4, &aux_all[6 * aux_dim..10 * aux_dim])
                .unwrap();
            let r_rb = d_chk.draft_detailed(4, cfg.max_draft_tokens()).unwrap();
            assert_eq!(r_one.tokens, r_rb.tokens);
            assert_eq!(
                r_one.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                r_rb.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            d_chk.reset();
            assert_eq!(d_chk.ctx_len(), 0);
            d_chk.ingest_aux_context(0, 10, &aux_all).unwrap();
            let r_rst = d_chk.draft_detailed(4, cfg.max_draft_tokens()).unwrap();
            assert_eq!(r_one.tokens, r_rst.tokens);
            assert_eq!(
                r_one.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                r_rst.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            for fmt in [DFlashQuantFormat::Q8G32, DFlashQuantFormat::Q4G32] {
                let mut dq = mk(fmt);
                dq.ingest_aux_context(0, 10, &aux_all).unwrap();
                let rq = dq.draft_detailed(4, cfg.max_draft_tokens()).unwrap();
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&a, &b) in r_one.hidden.iter().zip(rq.hidden.iter()) {
                    dot += (a as f64) * (b as f64);
                    na += (a as f64) * (a as f64);
                    nb += (b as f64) * (b as f64);
                }
                let cos = dot / (na * nb).sqrt();
                let min_cos = if fmt == DFlashQuantFormat::Q8G32 {
                    0.999
                } else {
                    0.96
                };
                assert!(
                    cos > min_cos,
                    "variant={variant:?} fmt={fmt:?} cos={cos:.6}"
                );
            }
        }
    }
}
