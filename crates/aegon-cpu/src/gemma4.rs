use std::sync::Arc;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::handoff::{
    HandoffState, KvLayerF16, KvStateHandoff, LayerState, f32_to_f16_fast,
};
use aegon_core::mtp::{KvCacheView, MtpKvSlots};
use aegon_core::quant::{f16_to_f32, fwht_inplace, quantize_act_q8_g32};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{PrefillRow, PrefillSpan, flatten_spans, spans_len};
use aegon_core::weights::{TensorView, WeightSource};

#[inline]
fn view_needs_q8(view: TensorView<'_>) -> bool {
    !matches!(view, TensorView::AegonFitq { .. })
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn prep_act_rot_cached<'a>(
    src: &'a [f32],
    had_log2: u32,
    need_q8: bool,
    rot_buf: &'a mut [f32],
    act_q: &mut [i8],
    act_sc: &mut [f32],
    act_sum: &mut [i32],
    last_rot_had: &mut Option<u32>,
    last_q8_had: &mut Option<u32>,
) -> &'a [f32] {
    let n = src.len();
    if had_log2 > 0 {
        if *last_rot_had != Some(had_log2) {
            let r = &mut rot_buf[..n];
            r.copy_from_slice(src);
            fwht_inplace(r, had_log2);
            *last_rot_had = Some(had_log2);
            *last_q8_had = None;
        }
        if need_q8 && *last_q8_had != Some(had_log2) {
            quantize_act_q8_g32(
                &rot_buf[..n],
                &mut act_q[..n],
                &mut act_sc[..n / 32],
                &mut act_sum[..n / 32],
            );
            *last_q8_had = Some(had_log2);
        }
        &rot_buf[..n]
    } else {
        if need_q8 && *last_q8_had != Some(0) {
            quantize_act_q8_g32(
                src,
                &mut act_q[..n],
                &mut act_sc[..n / 32],
                &mut act_sum[..n / 32],
            );
            *last_q8_had = Some(0);
        }
        src
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn prep_act_rot_batch_cached<'a>(
    src: &'a [f32],
    b: usize,
    n: usize,
    had_log2: u32,
    need_q8: bool,
    rot_buf: &'a mut [f32],
    act_q: &mut [i8],
    act_sc: &mut [f32],
    act_sum: &mut [i32],
    last_rot_had: &mut Option<u32>,
    last_q8_had: &mut Option<u32>,
) -> &'a [f32] {
    let ng = n / 32;
    if had_log2 > 0 {
        if *last_rot_had != Some(had_log2) {
            for t in 0..b {
                let s = &src[t * n..(t + 1) * n];
                let r = &mut rot_buf[t * n..(t + 1) * n];
                r.copy_from_slice(s);
                fwht_inplace(r, had_log2);
            }
            *last_rot_had = Some(had_log2);
            *last_q8_had = None;
        }
        if need_q8 && *last_q8_had != Some(had_log2) {
            for t in 0..b {
                let r = &rot_buf[t * n..(t + 1) * n];
                quantize_act_q8_g32(
                    r,
                    &mut act_q[t * n..(t + 1) * n],
                    &mut act_sc[t * ng..(t + 1) * ng],
                    &mut act_sum[t * ng..(t + 1) * ng],
                );
            }
            *last_q8_had = Some(had_log2);
        }
        &rot_buf[..b * n]
    } else {
        if need_q8 && *last_q8_had != Some(0) {
            for t in 0..b {
                let s = &src[t * n..(t + 1) * n];
                quantize_act_q8_g32(
                    s,
                    &mut act_q[t * n..(t + 1) * n],
                    &mut act_sc[t * ng..(t + 1) * ng],
                    &mut act_sum[t * ng..(t + 1) * ng],
                );
            }
            *last_q8_had = Some(0);
        }
        &src[..b * n]
    }
}

fn checked_had_log2(weights: &WeightSource, name: &str) -> Result<u32, String> {
    let had = weights.hadamard_log2(name);
    if weights.is_fitq(name) && had != 0 {
        return Err(format!(
            "gemma4 FITQ tensor '{name}' must have hadamard_log2 == 0, got {had}"
        ));
    }
    Ok(had)
}

use crate::kernels::{
    apply_rope_head, gelu_pytorch_tanh, gemm_view_pool, gemv_view_pool, rmsnorm, rmsnorm_noscale,
};
use crate::pool::CpuPool;

struct LayerWeightsRef {
    in_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    pre_ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    post_ple_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Option<Vec<f32>>,
    scalar: f32,
    q_name: String,
    k_name: Option<String>,
    v_name: Option<String>,
    o_name: String,
    gate_name: String,
    up_name: String,
    down_name: String,
    ple_gate_name: String,
    ple_proj_name: String,
    q_had: u32,
    k_had: u32,
    v_had: u32,
    o_had: u32,
    gate_had: u32,
    up_had: u32,
    down_had: u32,
    ple_gate_had: u32,
    ple_proj_had: u32,
}

pub struct Gemma4CpuModel {
    pub weights: WeightSource,
    pub cfg: Gemma4Config,
    pub tokenizer: AegonTokenizer,
    final_norm: Vec<f32>,
    ple_proj_norm: Vec<f32>,
    ple_model_proj_had: u32,
    layers: Vec<LayerWeightsRef>,
    inv_freq_sliding: Vec<f32>,
    inv_freq_full: Vec<f32>,
}

impl Gemma4CpuModel {
    pub fn load(weights: WeightSource) -> Result<Self, String> {
        let cfg = weights.load_gemma4_config()?;
        let tokenizer = weights.load_tokenizer()?;

        let final_norm = weights.read_f32_vec("final_norm")?;
        let ple_proj_norm = if cfg.hidden_size_per_layer_input > 0 {
            weights.read_f32_vec("ple_proj_norm")?
        } else {
            Vec::new()
        };
        let ple_model_proj_had = if cfg.hidden_size_per_layer_input > 0 {
            checked_had_log2(&weights, "ple_model_proj")?
        } else {
            0
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("l{l}");
            let shared = cfg.is_kv_shared(l);
            let scalar_v = weights.read_f32_vec(&format!("{p}.scalar"))?;
            let q_name = format!("{p}.q");
            let k_name = if !shared { Some(format!("{p}.k")) } else { None };
            let v_name = if !shared { Some(format!("{p}.v")) } else { None };
            let o_name = format!("{p}.o");
            let gate_name = format!("{p}.gate");
            let up_name = format!("{p}.up");
            let down_name = format!("{p}.down");
            let ple_gate_name = format!("{p}.ple_gate");
            let ple_proj_name = format!("{p}.ple_proj");

            let q_had = checked_had_log2(&weights, &q_name)?;
            let k_had = if let Some(ref kn) = k_name {
                checked_had_log2(&weights, kn)?
            } else {
                0
            };
            let v_had = if let Some(ref vn) = v_name
                && weights.has_tensor(vn)
            {
                checked_had_log2(&weights, vn)?
            } else {
                0
            };
            let o_had = checked_had_log2(&weights, &o_name)?;
            let gate_had = checked_had_log2(&weights, &gate_name)?;
            let up_had = checked_had_log2(&weights, &up_name)?;
            let down_had = checked_had_log2(&weights, &down_name)?;
            let ple_gate_had = if cfg.hidden_size_per_layer_input > 0 {
                checked_had_log2(&weights, &ple_gate_name)?
            } else {
                0
            };
            let ple_proj_had = if cfg.hidden_size_per_layer_input > 0 {
                checked_had_log2(&weights, &ple_proj_name)?
            } else {
                0
            };

            layers.push(LayerWeightsRef {
                in_norm: weights.read_f32_vec(&format!("{p}.in_norm"))?,
                post_attn_norm: weights.read_f32_vec(&format!("{p}.post_attn_norm"))?,
                pre_ffn_norm: weights.read_f32_vec(&format!("{p}.pre_ffn_norm"))?,
                post_ffn_norm: weights.read_f32_vec(&format!("{p}.post_ffn_norm"))?,
                post_ple_norm: if cfg.hidden_size_per_layer_input > 0 {
                    weights.read_f32_vec(&format!("{p}.post_ple_norm"))?
                } else {
                    Vec::new()
                },
                q_norm: weights.read_f32_vec(&format!("{p}.q_norm"))?,
                k_norm: if !shared {
                    Some(weights.read_f32_vec(&format!("{p}.k_norm"))?)
                } else {
                    None
                },
                scalar: scalar_v[0],
                q_name,
                k_name,
                v_name,
                o_name,
                gate_name,
                up_name,
                down_name,
                ple_gate_name,
                ple_proj_name,
                q_had,
                k_had,
                v_had,
                o_had,
                gate_had,
                up_had,
                down_had,
                ple_gate_had,
                ple_proj_had,
            });
        }

        let half_s = cfg.head_dim / 2;
        let inv_freq_sliding: Vec<f32> = (0..half_s)
            .map(|k| 1.0 / cfg.rope_theta_sliding.powf((2 * k) as f32 / cfg.head_dim as f32))
            .collect();

        let half_f = cfg.global_head_dim / 2;
        let rope_angles = ((cfg.partial_rotary_factor_full * cfg.global_head_dim as f32) / 2.0) as usize;
        let inv_freq_full: Vec<f32> = (0..half_f)
            .map(|k| {
                if k < rope_angles {
                    1.0 / cfg.rope_theta_full.powf((2 * k) as f32 / cfg.global_head_dim as f32)
                } else {
                    0.0
                }
            })
            .collect();

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            final_norm,
            ple_proj_norm,
            ple_model_proj_had,
            layers,
            inv_freq_sliding,
            inv_freq_full,
        })
    }

    pub fn embed_token_scaled(&self, token_id: u32, out: &mut [f32]) -> Result<(), String> {
        let hs = self.cfg.hidden_size;
        if out.len() != hs {
            return Err(format!(
                "embed_token_scaled: out len {} != hidden_size {hs}",
                out.len()
            ));
        }
        self.weights.lookup_row_f32("embed", token_id as usize, out)?;
        let scale = (hs as f32).sqrt();
        for v in out.iter_mut() {
            *v *= scale;
        }
        Ok(())
    }

    pub fn last_sliding_kv_layer(&self) -> Option<usize> {
        let first_shared = self.cfg.first_kv_shared_layer();
        (0..first_shared)
            .rev()
            .find(|&l| self.cfg.layer_types[l] == LayerType::Sliding)
    }

    pub fn last_full_kv_layer(&self) -> Option<usize> {
        let first_shared = self.cfg.first_kv_shared_layer();
        (0..first_shared)
            .rev()
            .find(|&l| self.cfg.layer_types[l] == LayerType::Full)
    }
}

struct LayerKvCache {
    is_sliding: bool,
    capacity: usize,
    n_kv_heads: usize,
    head_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl LayerKvCache {
    fn new(is_sliding: bool, capacity: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        let len = capacity * n_kv_heads * head_dim;
        Self {
            is_sliding,
            capacity,
            n_kv_heads,
            head_dim,
            k: vec![0.0f32; len],
            v: vec![0.0f32; len],
        }
    }

    #[inline]
    fn write_pos(&mut self, pos: usize, k_new: &[f32], v_new: &[f32]) {
        let slot = if self.is_sliding {
            pos % self.capacity
        } else {
            pos
        };
        let stride = self.n_kv_heads * self.head_dim;
        let off = slot * stride;
        self.k[off..off + stride].copy_from_slice(k_new);
        self.v[off..off + stride].copy_from_slice(v_new);
    }
}

const GEMMA4_CPU_VERIFY_MAX_B: usize = 4;

const _: () = assert!(
    GEMMA4_CPU_VERIFY_MAX_B >= 2
        && GEMMA4_CPU_VERIFY_MAX_B <= aegon_core::spec_policy::MAX_DRAFT_K + 1,
    "GEMMA4_CPU_VERIFY_MAX_B must lie within speculative verify range 2..=MAX_DRAFT_K+1"
);

struct Gemma4VerifyScratch {
    h: Vec<f32>,
    norm: Vec<f32>,
    ple_all: Vec<f32>,
    ple_tok: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    o: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    ple_gate: Vec<f32>,
    ple_proj: Vec<f32>,
    rot: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    logits: Vec<f32>,
    kv_backup_k: Vec<Vec<f32>>,
    kv_backup_v: Vec<Vec<f32>>,
}

impl Gemma4VerifyScratch {
    fn new(cfg: &Gemma4Config, kv_caches: &[LayerKvCache]) -> Self {
        let bmax = GEMMA4_CPU_VERIFY_MAX_B;
        let hs = cfg.hidden_size;
        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_inter = cfg.max_intermediate_size();
        let max_q = cfg.num_attention_heads * max_hd;
        let max_kv = cfg.num_key_value_heads * max_hd;
        let max_k = hs.max(max_inter).max(max_q);
        let ple_total = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
        let ple_dim = cfg.hidden_size_per_layer_input.max(1);

        let mut kv_backup_k = Vec::with_capacity(kv_caches.len());
        let mut kv_backup_v = Vec::with_capacity(kv_caches.len());
        for kv in kv_caches {
            if kv.is_sliding {
                let sz = (bmax - 1) * kv.n_kv_heads * kv.head_dim;
                kv_backup_k.push(vec![0.0f32; sz]);
                kv_backup_v.push(vec![0.0f32; sz]);
            } else {
                kv_backup_k.push(Vec::new());
                kv_backup_v.push(Vec::new());
            }
        }

        Self {
            h: vec![0.0f32; bmax * hs],
            norm: vec![0.0f32; bmax * hs],
            ple_all: vec![0.0f32; bmax * ple_total],
            ple_tok: vec![0.0f32; bmax * ple_total],
            q: vec![0.0f32; bmax * max_q],
            k: vec![0.0f32; bmax * max_kv],
            v: vec![0.0f32; bmax * max_kv],
            attn_out: vec![0.0f32; bmax * max_q],
            o: vec![0.0f32; bmax * hs],
            gate: vec![0.0f32; bmax * max_inter],
            up: vec![0.0f32; bmax * max_inter],
            down: vec![0.0f32; bmax * hs],
            ple_gate: vec![0.0f32; bmax * ple_dim],
            ple_proj: vec![0.0f32; bmax * hs],
            rot: vec![0.0f32; bmax * max_k],
            act_q: vec![0i8; bmax * max_k],
            act_sc: vec![0.0f32; bmax * (max_k / 32)],
            act_sum: vec![0i32; bmax * (max_k / 32)],
            logits: vec![0.0f32; bmax * cfg.vocab_size],
            kv_backup_k,
            kv_backup_v,
        }
    }
}

pub struct Gemma4CpuSession {
    pub model: Arc<Gemma4CpuModel>,
    pub max_ctx: usize,
    pub num_threads: usize,
    pool: CpuPool,
    pub pos: usize,
    kv_caches: Vec<LayerKvCache>,

    h: Vec<f32>,
    norm_buf: Vec<f32>,
    ple_all: Vec<f32>,
    ple_tok: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_out: Vec<f32>,
    o_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    down_buf: Vec<f32>,
    ple_gate_buf: Vec<f32>,
    ple_proj_buf: Vec<f32>,
    scores_buf: Vec<f32>,
    cos_s: Vec<f32>,
    sin_s: Vec<f32>,
    cos_f: Vec<f32>,
    sin_f: Vec<f32>,
    rot_buf: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    verify_hidden_buf: Vec<f32>,
    verify_hidden_rows: usize,
    verify_start_pos: usize,
    verify_last_batch_len: usize,
    verify_scratch: Option<Box<Gemma4VerifyScratch>>,
    pub logits: Vec<f32>,
}

impl Gemma4CpuSession {
    pub fn new(model: Arc<Gemma4CpuModel>, max_ctx: usize, num_threads: usize) -> Self {
        let cfg = &model.cfg;
        let first_shared = cfg.first_kv_shared_layer();
        let mut kv_caches = Vec::with_capacity(first_shared);
        for l in 0..first_shared {
            let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
            let cap = if is_sliding {
                cfg.sliding_window.min(max_ctx)
            } else {
                max_ctx
            };
            kv_caches.push(LayerKvCache::new(
                is_sliding,
                cap,
                cfg.num_key_value_heads,
                cfg.layer_head_dim(l),
            ));
        }

        let max_hd = cfg.head_dim.max(cfg.global_head_dim);
        let max_inter = cfg.max_intermediate_size();
        let max_k = cfg.hidden_size.max(max_inter).max(cfg.num_attention_heads * max_hd);
        let ple_total = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;

        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
        } else {
            num_threads
        };

        Self {
            max_ctx,
            num_threads: n_thr,
            pool: CpuPool::new(n_thr),
            pos: 0,
            kv_caches,
            h: vec![0.0f32; cfg.hidden_size],
            norm_buf: vec![0.0f32; cfg.hidden_size],
            ple_all: vec![0.0f32; ple_total],
            ple_tok: vec![0.0f32; ple_total],
            q_buf: vec![0.0f32; cfg.num_attention_heads * max_hd],
            k_buf: vec![0.0f32; cfg.num_key_value_heads * max_hd],
            v_buf: vec![0.0f32; cfg.num_key_value_heads * max_hd],
            attn_out: vec![0.0f32; cfg.num_attention_heads * max_hd],
            o_buf: vec![0.0f32; cfg.hidden_size],
            gate_buf: vec![0.0f32; max_inter],
            up_buf: vec![0.0f32; max_inter],
            down_buf: vec![0.0f32; cfg.hidden_size],
            ple_gate_buf: vec![0.0f32; cfg.hidden_size_per_layer_input.max(1)],
            ple_proj_buf: vec![0.0f32; cfg.hidden_size],
            scores_buf: vec![0.0f32; max_ctx],
            cos_s: vec![0.0f32; cfg.head_dim / 2],
            sin_s: vec![0.0f32; cfg.head_dim / 2],
            cos_f: vec![0.0f32; cfg.global_head_dim / 2],
            sin_f: vec![0.0f32; cfg.global_head_dim / 2],
            rot_buf: vec![0.0f32; max_k],
            act_q: vec![0i8; max_k],
            act_sc: vec![0.0f32; max_k / 32],
            act_sum: vec![0i32; max_k / 32],
            verify_hidden_buf: vec![0.0f32; GEMMA4_CPU_VERIFY_MAX_B * cfg.hidden_size],
            verify_hidden_rows: 0,
            verify_start_pos: 0,
            verify_last_batch_len: 0,
            verify_scratch: None,
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.verify_hidden_rows = 0;
        self.verify_last_batch_len = 0;
    }

    pub fn verify_hidden(&self, row: usize) -> &[f32] {
        let hs = self.model.cfg.hidden_size;
        assert!(
            row < self.verify_hidden_rows,
            "Gemma4CpuSession::verify_hidden row {row} out of range (last step had {} rows)",
            self.verify_hidden_rows
        );
        &self.verify_hidden_buf[row * hs..(row + 1) * hs]
    }

    pub fn read_mtp_kv(&mut self, from: usize, to: usize, out: &mut MtpKvSlots) -> Result<(), String> {
        if from > to {
            return Err(format!("read_mtp_kv: invalid range [{from}, {to})"));
        }
        if to > self.pos {
            return Err(format!(
                "read_mtp_kv: end position {to} exceeds current session pos {}",
                self.pos
            ));
        }
        if from == to {
            out.sliding_k.clear();
            out.sliding_v.clear();
            out.full_k.clear();
            out.full_v.clear();
            return Ok(());
        }
        let sl_idx = self
            .model
            .last_sliding_kv_layer()
            .ok_or("read_mtp_kv: target Gemma 4 model has no non-shared sliding KV layer")?;
        let fl_idx = self
            .model
            .last_full_kv_layer()
            .ok_or("read_mtp_kv: target Gemma 4 model has no non-shared full KV layer")?;
        let sl = &self.kv_caches[sl_idx];
        let fl = &self.kv_caches[fl_idx];
        let eff_win = self.model.cfg.sliding_window.min(sl.capacity);
        if self.pos > eff_win && from < self.pos - eff_win {
            return Err(format!(
                "read_mtp_kv: position {from} evicted from sliding window (pos={}, sliding_window={}, cap={})",
                self.pos, self.model.cfg.sliding_window, sl.capacity
            ));
        }
        let n_slots = to - from;
        let sl_stride = sl.n_kv_heads * sl.head_dim;
        let fl_stride = fl.n_kv_heads * fl.head_dim;
        out.sliding_k.resize(n_slots * sl_stride, 0.0);
        out.sliding_v.resize(n_slots * sl_stride, 0.0);
        out.full_k.resize(n_slots * fl_stride, 0.0);
        out.full_v.resize(n_slots * fl_stride, 0.0);
        for (i, abs_p) in (from..to).enumerate() {
            let s_slot = if sl.is_sliding { abs_p % sl.capacity } else { abs_p };
            let f_slot = if fl.is_sliding { abs_p % fl.capacity } else { abs_p };
            out.sliding_k[i * sl_stride..(i + 1) * sl_stride]
                .copy_from_slice(&sl.k[s_slot * sl_stride..(s_slot + 1) * sl_stride]);
            out.sliding_v[i * sl_stride..(i + 1) * sl_stride]
                .copy_from_slice(&sl.v[s_slot * sl_stride..(s_slot + 1) * sl_stride]);
            out.full_k[i * fl_stride..(i + 1) * fl_stride]
                .copy_from_slice(&fl.k[f_slot * fl_stride..(f_slot + 1) * fl_stride]);
            out.full_v[i * fl_stride..(i + 1) * fl_stride]
                .copy_from_slice(&fl.v[f_slot * fl_stride..(f_slot + 1) * fl_stride]);
        }
        Ok(())
    }

    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        (1..=GEMMA4_CPU_VERIFY_MAX_B).contains(&batch_len)
            && self.pos + batch_len <= self.max_ctx
    }

    pub fn rollback_pos(&mut self, new_pos: usize) {
        assert!(
            new_pos <= self.pos,
            "rollback_pos({new_pos}) > current pos ({})",
            self.pos
        );
        self.pos = new_pos;
    }

    pub fn last_hidden(&self) -> &[f32] {
        &self.norm_buf
    }

    pub fn last_hidden_pre_norm(&self) -> &[f32] {
        &self.h
    }

    pub fn kv_layer_view(&self, layer_idx: usize) -> Option<KvCacheView<'_>> {
        let kv = self.kv_caches.get(layer_idx)?;
        Some(KvCacheView {
            is_sliding: kv.is_sliding,
            capacity: kv.capacity,
            kv_len: self.pos,
            n_kv_heads: kv.n_kv_heads,
            head_dim: kv.head_dim,
            k: &kv.k,
            v: &kv.v,
        })
    }

    pub fn shared_kv_views(&self) -> Result<(KvCacheView<'_>, KvCacheView<'_>), String> {
        let sl_idx = self
            .model
            .last_sliding_kv_layer()
            .ok_or("target Gemma 4 model has no non-shared sliding KV layer")?;
        let fl_idx = self
            .model
            .last_full_kv_layer()
            .ok_or("target Gemma 4 model has no non-shared full KV layer")?;
        let sl = self
            .kv_layer_view(sl_idx)
            .ok_or("missing sliding KV cache")?;
        let fl = self.kv_layer_view(fl_idx).ok_or("missing full KV cache")?;
        Ok((sl, fl))
    }

    pub fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        let hs = self.model.cfg.hidden_size;
        for span in spans {
            if let PrefillSpan::Image(embeds) = *span {
                embeds.validate(hs)?;
            }
        }
        let total = spans_len(spans);
        if total == 0 {
            return Ok(());
        }
        if self.pos.saturating_add(total) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let (rows, _) = flatten_spans(spans, self.pos as u32, false);
        for (i, inp) in rows.iter().enumerate() {
            self.forward_row(inp.row, i + 1 == rows.len())?;
        }
        Ok(())
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans(&[PrefillSpan::Tokens(tokens)])
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        self.forward_row(PrefillRow::Token(token_id), compute_logits)
    }

    fn forward_row(&mut self, row: PrefillRow<'_>, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;

        let ple_token_id = match row {
            PrefillRow::Token(token_id) => {
                model.weights.lookup_row_f32("embed", token_id as usize, &mut self.h)?;
                let embed_scale = (hs as f32).sqrt();
                for v in &mut self.h {
                    *v *= embed_scale;
                }
                token_id
            }
            PrefillRow::Embed(embed) => {
                self.h.copy_from_slice(embed);
                0
            }
        };

        let ple_dim = cfg.hidden_size_per_layer_input;
        if ple_dim > 0 {
            model.weights.lookup_row_f32("ple", ple_token_id as usize, &mut self.ple_tok)?;
            let tok_scale = (ple_dim as f32).sqrt();
            for v in &mut self.ple_tok {
                *v *= tok_scale;
            }

            let ple_mp_view = model.weights.matrix("ple_model_proj")?;
            let ple_mp_x = prep_act_rot_cached(
                &self.h[..hs],
                model.ple_model_proj_had,
                view_needs_q8(ple_mp_view),
                &mut self.rot_buf,
                &mut self.act_q,
                &mut self.act_sc,
                &mut self.act_sum,
                &mut None,
                &mut None,
            );
            gemv_view_pool(
                &self.pool,
                ple_mp_view,
                ple_mp_x,
                &self.act_q[..hs],
                &self.act_sc[..hs / 32],
                &self.act_sum[..hs / 32],
                &mut self.ple_all,
            );
            let mp_scale = (hs as f32).powf(-0.5);
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            let mut tmp_norm = vec![0.0f32; ple_dim];
            for l in 0..cfg.num_hidden_layers {
                let slice = &mut self.ple_all[l * ple_dim..(l + 1) * ple_dim];
                for v in slice.iter_mut() {
                    *v *= mp_scale;
                }
                rmsnorm(slice, &model.ple_proj_norm, cfg.rms_norm_eps, &mut tmp_norm);
                let tok_s = &self.ple_tok[l * ple_dim..(l + 1) * ple_dim];
                for i in 0..ple_dim {
                    slice[i] = (tmp_norm[i] + tok_s[i]) * inv_sqrt2;
                }
            }
        }

        let pos_f = pos as f32;
        for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.cos_s[i] = ang.cos();
            self.sin_s[i] = ang.sin();
        }
        for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.cos_f[i] = ang.cos();
            self.sin_f[i] = ang.sin();
        }

        let max_layers = if compute_logits {
            cfg.num_hidden_layers
        } else {
            cfg.first_kv_shared_layer()
        };

        for l in 0..max_layers {
            let lw = &model.layers[l];
            let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
            let hd = cfg.layer_head_dim(l);
            let n_heads = cfg.num_attention_heads;
            let n_kv = cfg.num_key_value_heads;
            let q_dim = n_heads * hd;
            let kv_dim = n_kv * hd;
            let shared = cfg.is_kv_shared(l);
            let kv_idx = cfg.kv_cache_layer(l);

            rmsnorm(&self.h, &lw.in_norm, cfg.rms_norm_eps, &mut self.norm_buf);
            let mut qkv_rot_had = None;
            let mut qkv_q8_had = None;
            let q_view = model.weights.matrix(&lw.q_name)?;
            let q_x = prep_act_rot_cached(
                &self.norm_buf[..hs],
                lw.q_had,
                view_needs_q8(q_view),
                &mut self.rot_buf,
                &mut self.act_q,
                &mut self.act_sc,
                &mut self.act_sum,
                &mut qkv_rot_had,
                &mut qkv_q8_had,
            );
            gemv_view_pool(
                &self.pool,
                q_view,
                q_x,
                &self.act_q[..hs],
                &self.act_sc[..hs / 32],
                &self.act_sum[..hs / 32],
                &mut self.q_buf[..q_dim],
            );

            let (cos, sin) = if is_sliding {
                (&self.cos_s[..hd / 2], &self.sin_s[..hd / 2])
            } else {
                (&self.cos_f[..hd / 2], &self.sin_f[..hd / 2])
            };
            let mut head_tmp = vec![0.0f32; hd];
            for head in 0..n_heads {
                let sl = &mut self.q_buf[head * hd..(head + 1) * hd];
                rmsnorm(sl, &lw.q_norm, cfg.rms_norm_eps, &mut head_tmp);
                apply_rope_head(&mut head_tmp, cos, sin);
                sl.copy_from_slice(&head_tmp);
            }

            if !shared {
                let k_view = model.weights.matrix(lw.k_name.as_ref().unwrap())?;
                let k_x = prep_act_rot_cached(
                    &self.norm_buf[..hs],
                    lw.k_had,
                    view_needs_q8(k_view),
                    &mut self.rot_buf,
                    &mut self.act_q,
                    &mut self.act_sc,
                    &mut self.act_sum,
                    &mut qkv_rot_had,
                    &mut qkv_q8_had,
                );
                gemv_view_pool(
                    &self.pool,
                    k_view,
                    k_x,
                    &self.act_q[..hs],
                    &self.act_sc[..hs / 32],
                    &self.act_sum[..hs / 32],
                    &mut self.k_buf[..kv_dim],
                );
                let v_view = model.weights.matrix(lw.v_name.as_ref().unwrap())?;
                let v_x = prep_act_rot_cached(
                    &self.norm_buf[..hs],
                    lw.v_had,
                    view_needs_q8(v_view),
                    &mut self.rot_buf,
                    &mut self.act_q,
                    &mut self.act_sc,
                    &mut self.act_sum,
                    &mut qkv_rot_had,
                    &mut qkv_q8_had,
                );
                gemv_view_pool(
                    &self.pool,
                    v_view,
                    v_x,
                    &self.act_q[..hs],
                    &self.act_sc[..hs / 32],
                    &self.act_sum[..hs / 32],
                    &mut self.v_buf[..kv_dim],
                );
                let k_norm = lw.k_norm.as_ref().unwrap();
                for head in 0..n_kv {
                    let ksl = &mut self.k_buf[head * hd..(head + 1) * hd];
                    rmsnorm(ksl, k_norm, cfg.rms_norm_eps, &mut head_tmp);
                    apply_rope_head(&mut head_tmp, cos, sin);
                    ksl.copy_from_slice(&head_tmp);

                    let vsl = &mut self.v_buf[head * hd..(head + 1) * hd];
                    rmsnorm_noscale(vsl, cfg.rms_norm_eps, &mut head_tmp);
                    vsl.copy_from_slice(&head_tmp);
                }
                self.kv_caches[kv_idx].write_pos(pos, &self.k_buf[..kv_dim], &self.v_buf[..kv_dim]);
            }

            let kv_cache = &self.kv_caches[kv_idx];
            let start_pos = if is_sliding && pos + 1 > kv_cache.capacity {
                pos + 1 - kv_cache.capacity
            } else {
                0
            };
            let seq_len = pos + 1 - start_pos;
            let gqa_group = n_heads / n_kv;
            let kv_stride = n_kv * hd;

            for head in 0..n_heads {
                let kvh = head / gqa_group;
                let qh = &self.q_buf[head * hd..(head + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let abs_p = start_pos + t;
                    let slot = if kv_cache.is_sliding {
                        abs_p % kv_cache.capacity
                    } else {
                        abs_p
                    };
                    let kh = &kv_cache.k[slot * kv_stride + kvh * hd..slot * kv_stride + (kvh + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qh[d] * kh[d];
                    }
                    self.scores_buf[t] = dot;
                    if dot > max_s {
                        max_s = dot;
                    }
                }
                let mut sum_exp = 0.0f32;
                for t in 0..seq_len {
                    let e = (self.scores_buf[t] - max_s).exp();
                    self.scores_buf[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp;
                let out_h = &mut self.attn_out[head * hd..(head + 1) * hd];
                out_h.fill(0.0);
                for t in 0..seq_len {
                    let w = self.scores_buf[t] * inv_sum;
                    let abs_p = start_pos + t;
                    let slot = if kv_cache.is_sliding {
                        abs_p % kv_cache.capacity
                    } else {
                        abs_p
                    };
                    let vh = &kv_cache.v[slot * kv_stride + kvh * hd..slot * kv_stride + (kvh + 1) * hd];
                    for d in 0..hd {
                        out_h[d] += w * vh[d];
                    }
                }
            }

            let o_view = model.weights.matrix(&lw.o_name)?;
            let o_x = prep_act_rot_cached(
                &self.attn_out[..q_dim],
                lw.o_had,
                view_needs_q8(o_view),
                &mut self.rot_buf,
                &mut self.act_q,
                &mut self.act_sc,
                &mut self.act_sum,
                &mut None,
                &mut None,
            );
            gemv_view_pool(
                &self.pool,
                o_view,
                o_x,
                &self.act_q[..q_dim],
                &self.act_sc[..q_dim / 32],
                &self.act_sum[..q_dim / 32],
                &mut self.o_buf,
            );
            rmsnorm(&self.o_buf, &lw.post_attn_norm, cfg.rms_norm_eps, &mut self.norm_buf);
            for i in 0..hs {
                self.h[i] += self.norm_buf[i];
            }

            rmsnorm(&self.h, &lw.pre_ffn_norm, cfg.rms_norm_eps, &mut self.norm_buf);
            let mut mlp_rot_had = None;
            let mut mlp_q8_had = None;
            let inter = cfg.layer_intermediate_size(l);
            let gate_view = model.weights.matrix(&lw.gate_name)?;
            let gate_x = prep_act_rot_cached(
                &self.norm_buf[..hs],
                lw.gate_had,
                view_needs_q8(gate_view),
                &mut self.rot_buf,
                &mut self.act_q,
                &mut self.act_sc,
                &mut self.act_sum,
                &mut mlp_rot_had,
                &mut mlp_q8_had,
            );
            gemv_view_pool(
                &self.pool,
                gate_view,
                gate_x,
                &self.act_q[..hs],
                &self.act_sc[..hs / 32],
                &self.act_sum[..hs / 32],
                &mut self.gate_buf[..inter],
            );
            let up_view = model.weights.matrix(&lw.up_name)?;
            let up_x = prep_act_rot_cached(
                &self.norm_buf[..hs],
                lw.up_had,
                view_needs_q8(up_view),
                &mut self.rot_buf,
                &mut self.act_q,
                &mut self.act_sc,
                &mut self.act_sum,
                &mut mlp_rot_had,
                &mut mlp_q8_had,
            );
            gemv_view_pool(
                &self.pool,
                up_view,
                up_x,
                &self.act_q[..hs],
                &self.act_sc[..hs / 32],
                &self.act_sum[..hs / 32],
                &mut self.up_buf[..inter],
            );
            for i in 0..inter {
                self.gate_buf[i] = gelu_pytorch_tanh(self.gate_buf[i]) * self.up_buf[i];
            }
            let down_view = model.weights.matrix(&lw.down_name)?;
            let down_x = prep_act_rot_cached(
                &self.gate_buf[..inter],
                lw.down_had,
                view_needs_q8(down_view),
                &mut self.rot_buf,
                &mut self.act_q,
                &mut self.act_sc,
                &mut self.act_sum,
                &mut None,
                &mut None,
            );
            gemv_view_pool(
                &self.pool,
                down_view,
                down_x,
                &self.act_q[..inter],
                &self.act_sc[..inter / 32],
                &self.act_sum[..inter / 32],
                &mut self.down_buf,
            );
            rmsnorm(&self.down_buf, &lw.post_ffn_norm, cfg.rms_norm_eps, &mut self.norm_buf);
            for i in 0..hs {
                self.h[i] += self.norm_buf[i];
            }

            if ple_dim > 0 {
                let pg_view = model.weights.matrix(&lw.ple_gate_name)?;
                let pg_x = prep_act_rot_cached(
                    &self.h[..hs],
                    lw.ple_gate_had,
                    view_needs_q8(pg_view),
                    &mut self.rot_buf,
                    &mut self.act_q,
                    &mut self.act_sc,
                    &mut self.act_sum,
                    &mut None,
                    &mut None,
                );
                gemv_view_pool(
                    &self.pool,
                    pg_view,
                    pg_x,
                    &self.act_q[..hs],
                    &self.act_sc[..hs / 32],
                    &self.act_sum[..hs / 32],
                    &mut self.ple_gate_buf[..ple_dim],
                );
                let ple_l = &self.ple_all[l * ple_dim..(l + 1) * ple_dim];
                for i in 0..ple_dim {
                    self.ple_gate_buf[i] = gelu_pytorch_tanh(self.ple_gate_buf[i]) * ple_l[i];
                }
                let pp_view = model.weights.matrix(&lw.ple_proj_name)?;
                let pp_x = prep_act_rot_cached(
                    &self.ple_gate_buf[..ple_dim],
                    lw.ple_proj_had,
                    view_needs_q8(pp_view),
                    &mut self.rot_buf,
                    &mut self.act_q,
                    &mut self.act_sc,
                    &mut self.act_sum,
                    &mut None,
                    &mut None,
                );
                gemv_view_pool(
                    &self.pool,
                    pp_view,
                    pp_x,
                    &self.act_q[..ple_dim],
                    &self.act_sc[..ple_dim / 32],
                    &self.act_sum[..ple_dim / 32],
                    &mut self.ple_proj_buf,
                );
                rmsnorm(&self.ple_proj_buf, &lw.post_ple_norm, cfg.rms_norm_eps, &mut self.norm_buf);
                for i in 0..hs {
                    self.h[i] += self.norm_buf[i];
                }
            }

            if lw.scalar != 1.0 {
                for v in &mut self.h {
                    *v *= lw.scalar;
                }
            }
        }

        if compute_logits {
            rmsnorm(&self.h, &model.final_norm, cfg.rms_norm_eps, &mut self.norm_buf);
            self.verify_hidden_buf[..hs].copy_from_slice(&self.norm_buf);
            self.verify_hidden_rows = 1;
            let embed_view = model.weights.matrix("embed")?;
            if view_needs_q8(embed_view) {
                quantize_act_q8_g32(
                    &self.norm_buf,
                    &mut self.act_q[..hs],
                    &mut self.act_sc[..hs / 32],
                    &mut self.act_sum[..hs / 32],
                );
            }
            gemv_view_pool(
                &self.pool,
                embed_view,
                &self.norm_buf[..hs],
                &self.act_q[..hs],
                &self.act_sc[..hs / 32],
                &self.act_sum[..hs / 32],
                &mut self.logits,
            );
            if cfg.final_logit_softcapping > 0.0 {
                let cap = cfg.final_logit_softcapping;
                let inv_cap = 1.0 / cap;
                for v in &mut self.logits {
                    *v = cap * (*v * inv_cap).tanh();
                }
            }
        } else {
            self.verify_hidden_rows = 0;
        }

        self.pos += 1;
        Ok(())
    }

    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        let b = tokens.len();
        if b == 0 || b > GEMMA4_CPU_VERIFY_MAX_B {
            return Err(format!(
                "Gemma4CpuSession::forward_verify_batch: invalid batch len {b}"
            ));
        }
        let start_pos = self.pos;
        if start_pos + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let vocab = self.model.cfg.vocab_size;
        if out_logits.len() < b {
            out_logits.resize_with(b, || vec![0.0f32; vocab]);
        }
        for row in &mut out_logits[..b] {
            if row.len() != vocab {
                row.resize(vocab, 0.0);
            }
        }
        if b == 1 {
            self.forward_token(tokens[0], true)?;
            out_logits[0].copy_from_slice(&self.logits);
            self.verify_start_pos = start_pos;
            self.verify_last_batch_len = 1;
            return Ok(());
        }

        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_total = cfg.num_hidden_layers * ple_dim;

        let mut scratch = self
            .verify_scratch
            .take()
            .unwrap_or_else(|| Box::new(Gemma4VerifyScratch::new(cfg, &self.kv_caches)));

        let res = (|| -> Result<(), String> {
            let embed_scale = (hs as f32).sqrt();
            for (t, &tok) in tokens.iter().enumerate() {
                let ht = &mut scratch.h[t * hs..(t + 1) * hs];
                model.weights.lookup_row_f32("embed", tok as usize, ht)?;
                for v in ht.iter_mut() {
                    *v *= embed_scale;
                }
            }

            if ple_dim > 0 {
                let tok_scale = (ple_dim as f32).sqrt();
                for (t, &tok) in tokens.iter().enumerate() {
                    let pt = &mut scratch.ple_tok[t * ple_total..(t + 1) * ple_total];
                    model.weights.lookup_row_f32("ple", tok as usize, pt)?;
                    for v in pt.iter_mut() {
                        *v *= tok_scale;
                    }
                }
                let ple_mp_view = model.weights.matrix("ple_model_proj")?;
                let ple_mp_x = prep_act_rot_batch_cached(
                    &scratch.h[..b * hs],
                    b,
                    hs,
                    model.ple_model_proj_had,
                    view_needs_q8(ple_mp_view),
                    &mut scratch.rot,
                    &mut scratch.act_q,
                    &mut scratch.act_sc,
                    &mut scratch.act_sum,
                    &mut None,
                    &mut None,
                );
                gemm_view_pool(
                    &self.pool,
                    ple_mp_view,
                    b,
                    ple_mp_x,
                    &scratch.act_q[..b * hs],
                    &scratch.act_sc[..b * (hs / 32)],
                    &scratch.act_sum[..b * (hs / 32)],
                    &mut scratch.ple_all[..b * ple_total],
                );
                let mp_scale = (hs as f32).powf(-0.5);
                let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
                let mut tmp_norm = vec![0.0f32; ple_dim];
                for t in 0..b {
                    let base = t * ple_total;
                    for l in 0..cfg.num_hidden_layers {
                        let sl = &mut scratch.ple_all[base + l * ple_dim..base + (l + 1) * ple_dim];
                        for v in sl.iter_mut() {
                            *v *= mp_scale;
                        }
                        rmsnorm(sl, &model.ple_proj_norm, cfg.rms_norm_eps, &mut tmp_norm);
                        let tok_s = &scratch.ple_tok[base + l * ple_dim..base + (l + 1) * ple_dim];
                        for i in 0..ple_dim {
                            sl[i] = (tmp_norm[i] + tok_s[i]) * inv_sqrt2;
                        }
                    }
                }
            }

            let half_s = cfg.head_dim / 2;
            let half_f = cfg.global_head_dim / 2;
            let mut cos_s_b = vec![0.0f32; b * half_s];
            let mut sin_s_b = vec![0.0f32; b * half_s];
            let mut cos_f_b = vec![0.0f32; b * half_f];
            let mut sin_f_b = vec![0.0f32; b * half_f];
            for t in 0..b {
                let pos_f = (start_pos + t) as f32;
                for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    cos_s_b[t * half_s + i] = ang.cos();
                    sin_s_b[t * half_s + i] = ang.sin();
                }
                for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    cos_f_b[t * half_f + i] = ang.cos();
                    sin_f_b[t * half_f + i] = ang.sin();
                }
            }

            let max_hd = cfg.head_dim.max(cfg.global_head_dim);
            let mut head_tmp = vec![0.0f32; max_hd];

            for l in 0..cfg.num_hidden_layers {
                let lw = &model.layers[l];
                let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
                let hd = cfg.layer_head_dim(l);
                let n_heads = cfg.num_attention_heads;
                let n_kv = cfg.num_key_value_heads;
                let q_dim = n_heads * hd;
                let kv_dim = n_kv * hd;
                let shared = cfg.is_kv_shared(l);
                let kv_idx = cfg.kv_cache_layer(l);

                for t in 0..b {
                    rmsnorm(
                        &scratch.h[t * hs..(t + 1) * hs],
                        &lw.in_norm,
                        cfg.rms_norm_eps,
                        &mut scratch.norm[t * hs..(t + 1) * hs],
                    );
                }
                let mut qkv_rot_had = None;
                let mut qkv_q8_had = None;
                let q_view = model.weights.matrix(&lw.q_name)?;
                let q_x = prep_act_rot_batch_cached(
                    &scratch.norm[..b * hs],
                    b,
                    hs,
                    lw.q_had,
                    view_needs_q8(q_view),
                    &mut scratch.rot,
                    &mut scratch.act_q,
                    &mut scratch.act_sc,
                    &mut scratch.act_sum,
                    &mut qkv_rot_had,
                    &mut qkv_q8_had,
                );
                gemm_view_pool(
                    &self.pool,
                    q_view,
                    b,
                    q_x,
                    &scratch.act_q[..b * hs],
                    &scratch.act_sc[..b * (hs / 32)],
                    &scratch.act_sum[..b * (hs / 32)],
                    &mut scratch.q[..b * q_dim],
                );
                if !shared {
                    let k_view = model.weights.matrix(lw.k_name.as_ref().unwrap())?;
                    let k_x = prep_act_rot_batch_cached(
                        &scratch.norm[..b * hs],
                        b,
                        hs,
                        lw.k_had,
                        view_needs_q8(k_view),
                        &mut scratch.rot,
                        &mut scratch.act_q,
                        &mut scratch.act_sc,
                        &mut scratch.act_sum,
                        &mut qkv_rot_had,
                        &mut qkv_q8_had,
                    );
                    gemm_view_pool(
                        &self.pool,
                        k_view,
                        b,
                        k_x,
                        &scratch.act_q[..b * hs],
                        &scratch.act_sc[..b * (hs / 32)],
                        &scratch.act_sum[..b * (hs / 32)],
                        &mut scratch.k[..b * kv_dim],
                    );
                    let v_view = model.weights.matrix(lw.v_name.as_ref().unwrap())?;
                    let v_x = prep_act_rot_batch_cached(
                        &scratch.norm[..b * hs],
                        b,
                        hs,
                        lw.v_had,
                        view_needs_q8(v_view),
                        &mut scratch.rot,
                        &mut scratch.act_q,
                        &mut scratch.act_sc,
                        &mut scratch.act_sum,
                        &mut qkv_rot_had,
                        &mut qkv_q8_had,
                    );
                    gemm_view_pool(
                        &self.pool,
                        v_view,
                        b,
                        v_x,
                        &scratch.act_q[..b * hs],
                        &scratch.act_sc[..b * (hs / 32)],
                        &scratch.act_sum[..b * (hs / 32)],
                        &mut scratch.v[..b * kv_dim],
                    );
                }

                let gqa_group = n_heads / n_kv;
                let kv_stride = n_kv * hd;
                for t in 0..b {
                    let pos = start_pos + t;
                    let (cos, sin) = if is_sliding {
                        (
                            &cos_s_b[t * half_s..t * half_s + hd / 2],
                            &sin_s_b[t * half_s..t * half_s + hd / 2],
                        )
                    } else {
                        (
                            &cos_f_b[t * half_f..t * half_f + hd / 2],
                            &sin_f_b[t * half_f..t * half_f + hd / 2],
                        )
                    };
                    for head in 0..n_heads {
                        let sl = &mut scratch.q[t * q_dim + head * hd..t * q_dim + (head + 1) * hd];
                        rmsnorm(sl, &lw.q_norm, cfg.rms_norm_eps, &mut head_tmp[..hd]);
                        apply_rope_head(&mut head_tmp[..hd], cos, sin);
                        sl.copy_from_slice(&head_tmp[..hd]);
                    }
                    if !shared {
                        let k_norm = lw.k_norm.as_ref().unwrap();
                        for head in 0..n_kv {
                            let ksl = &mut scratch.k[t * kv_dim + head * hd..t * kv_dim + (head + 1) * hd];
                            rmsnorm(ksl, k_norm, cfg.rms_norm_eps, &mut head_tmp[..hd]);
                            apply_rope_head(&mut head_tmp[..hd], cos, sin);
                            ksl.copy_from_slice(&head_tmp[..hd]);

                            let vsl = &mut scratch.v[t * kv_dim + head * hd..t * kv_dim + (head + 1) * hd];
                            rmsnorm_noscale(vsl, cfg.rms_norm_eps, &mut head_tmp[..hd]);
                            vsl.copy_from_slice(&head_tmp[..hd]);
                        }
                        let kv_cache = &mut self.kv_caches[kv_idx];
                        if kv_cache.is_sliding && t > 0 && pos >= kv_cache.capacity {
                            let slot = pos % kv_cache.capacity;
                            let off = slot * kv_stride;
                            let b_off = (t - 1) * kv_stride;
                            scratch.kv_backup_k[kv_idx][b_off..b_off + kv_stride]
                                .copy_from_slice(&kv_cache.k[off..off + kv_stride]);
                            scratch.kv_backup_v[kv_idx][b_off..b_off + kv_stride]
                                .copy_from_slice(&kv_cache.v[off..off + kv_stride]);
                        }
                        kv_cache.write_pos(
                            pos,
                            &scratch.k[t * kv_dim..(t + 1) * kv_dim],
                            &scratch.v[t * kv_dim..(t + 1) * kv_dim],
                        );
                    }

                    let kv_cache = &self.kv_caches[kv_idx];
                    let cap = kv_cache.capacity;
                    let written_count = if shared { b } else { t + 1 };
                    let last_written = start_pos + written_count - 1;
                    let win_start = if is_sliding && pos + 1 > cap {
                        pos + 1 - cap
                    } else {
                        0
                    };
                    let seq_len = pos + 1 - win_start;

                    for head in 0..n_heads {
                        let kvh = head / gqa_group;
                        let qh = &scratch.q[t * q_dim + head * hd..t * q_dim + (head + 1) * hd];
                        let mut max_s = f32::NEG_INFINITY;
                        for s_i in 0..seq_len {
                            let abs_p = win_start + s_i;
                            let kh = if kv_cache.is_sliding && abs_p + cap <= last_written {
                                let t_ov = abs_p + cap - start_pos;
                                let b_off = (t_ov - 1) * kv_stride + kvh * hd;
                                &scratch.kv_backup_k[kv_idx][b_off..b_off + hd]
                            } else {
                                let slot = if kv_cache.is_sliding { abs_p % cap } else { abs_p };
                                &kv_cache.k[slot * kv_stride + kvh * hd..slot * kv_stride + (kvh + 1) * hd]
                            };
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qh[d] * kh[d];
                            }
                            self.scores_buf[s_i] = dot;
                            if dot > max_s {
                                max_s = dot;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for s_i in 0..seq_len {
                            let e = (self.scores_buf[s_i] - max_s).exp();
                            self.scores_buf[s_i] = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        let out_h = &mut scratch.attn_out[t * q_dim + head * hd..t * q_dim + (head + 1) * hd];
                        out_h.fill(0.0);
                        for s_i in 0..seq_len {
                            let w = self.scores_buf[s_i] * inv_sum;
                            let abs_p = win_start + s_i;
                            let vh = if kv_cache.is_sliding && abs_p + cap <= last_written {
                                let t_ov = abs_p + cap - start_pos;
                                let b_off = (t_ov - 1) * kv_stride + kvh * hd;
                                &scratch.kv_backup_v[kv_idx][b_off..b_off + hd]
                            } else {
                                let slot = if kv_cache.is_sliding { abs_p % cap } else { abs_p };
                                &kv_cache.v[slot * kv_stride + kvh * hd..slot * kv_stride + (kvh + 1) * hd]
                            };
                            for d in 0..hd {
                                out_h[d] += w * vh[d];
                            }
                        }
                    }
                }

                let o_view = model.weights.matrix(&lw.o_name)?;
                let o_x = prep_act_rot_batch_cached(
                    &scratch.attn_out[..b * q_dim],
                    b,
                    q_dim,
                    lw.o_had,
                    view_needs_q8(o_view),
                    &mut scratch.rot,
                    &mut scratch.act_q,
                    &mut scratch.act_sc,
                    &mut scratch.act_sum,
                    &mut None,
                    &mut None,
                );
                gemm_view_pool(
                    &self.pool,
                    o_view,
                    b,
                    o_x,
                    &scratch.act_q[..b * q_dim],
                    &scratch.act_sc[..b * (q_dim / 32)],
                    &scratch.act_sum[..b * (q_dim / 32)],
                    &mut scratch.o[..b * hs],
                );
                for t in 0..b {
                    rmsnorm(
                        &scratch.o[t * hs..(t + 1) * hs],
                        &lw.post_attn_norm,
                        cfg.rms_norm_eps,
                        &mut scratch.norm[t * hs..(t + 1) * hs],
                    );
                    for i in 0..hs {
                        scratch.h[t * hs + i] += scratch.norm[t * hs + i];
                    }
                }

                for t in 0..b {
                    rmsnorm(
                        &scratch.h[t * hs..(t + 1) * hs],
                        &lw.pre_ffn_norm,
                        cfg.rms_norm_eps,
                        &mut scratch.norm[t * hs..(t + 1) * hs],
                    );
                }
                let mut mlp_rot_had = None;
                let mut mlp_q8_had = None;
                let inter = cfg.layer_intermediate_size(l);
                let gate_view = model.weights.matrix(&lw.gate_name)?;
                let gate_x = prep_act_rot_batch_cached(
                    &scratch.norm[..b * hs],
                    b,
                    hs,
                    lw.gate_had,
                    view_needs_q8(gate_view),
                    &mut scratch.rot,
                    &mut scratch.act_q,
                    &mut scratch.act_sc,
                    &mut scratch.act_sum,
                    &mut mlp_rot_had,
                    &mut mlp_q8_had,
                );
                gemm_view_pool(
                    &self.pool,
                    gate_view,
                    b,
                    gate_x,
                    &scratch.act_q[..b * hs],
                    &scratch.act_sc[..b * (hs / 32)],
                    &scratch.act_sum[..b * (hs / 32)],
                    &mut scratch.gate[..b * inter],
                );
                let up_view = model.weights.matrix(&lw.up_name)?;
                let up_x = prep_act_rot_batch_cached(
                    &scratch.norm[..b * hs],
                    b,
                    hs,
                    lw.up_had,
                    view_needs_q8(up_view),
                    &mut scratch.rot,
                    &mut scratch.act_q,
                    &mut scratch.act_sc,
                    &mut scratch.act_sum,
                    &mut mlp_rot_had,
                    &mut mlp_q8_had,
                );
                gemm_view_pool(
                    &self.pool,
                    up_view,
                    b,
                    up_x,
                    &scratch.act_q[..b * hs],
                    &scratch.act_sc[..b * (hs / 32)],
                    &scratch.act_sum[..b * (hs / 32)],
                    &mut scratch.up[..b * inter],
                );
                for i in 0..b * inter {
                    scratch.gate[i] = gelu_pytorch_tanh(scratch.gate[i]) * scratch.up[i];
                }
                let down_view = model.weights.matrix(&lw.down_name)?;
                let down_x = prep_act_rot_batch_cached(
                    &scratch.gate[..b * inter],
                    b,
                    inter,
                    lw.down_had,
                    view_needs_q8(down_view),
                    &mut scratch.rot,
                    &mut scratch.act_q,
                    &mut scratch.act_sc,
                    &mut scratch.act_sum,
                    &mut None,
                    &mut None,
                );
                gemm_view_pool(
                    &self.pool,
                    down_view,
                    b,
                    down_x,
                    &scratch.act_q[..b * inter],
                    &scratch.act_sc[..b * (inter / 32)],
                    &scratch.act_sum[..b * (inter / 32)],
                    &mut scratch.down[..b * hs],
                );
                for t in 0..b {
                    rmsnorm(
                        &scratch.down[t * hs..(t + 1) * hs],
                        &lw.post_ffn_norm,
                        cfg.rms_norm_eps,
                        &mut scratch.norm[t * hs..(t + 1) * hs],
                    );
                    for i in 0..hs {
                        scratch.h[t * hs + i] += scratch.norm[t * hs + i];
                    }
                }

                if ple_dim > 0 {
                    let pg_view = model.weights.matrix(&lw.ple_gate_name)?;
                    let pg_x = prep_act_rot_batch_cached(
                        &scratch.h[..b * hs],
                        b,
                        hs,
                        lw.ple_gate_had,
                        view_needs_q8(pg_view),
                        &mut scratch.rot,
                        &mut scratch.act_q,
                        &mut scratch.act_sc,
                        &mut scratch.act_sum,
                        &mut None,
                        &mut None,
                    );
                    gemm_view_pool(
                        &self.pool,
                        pg_view,
                        b,
                        pg_x,
                        &scratch.act_q[..b * hs],
                        &scratch.act_sc[..b * (hs / 32)],
                        &scratch.act_sum[..b * (hs / 32)],
                        &mut scratch.ple_gate[..b * ple_dim],
                    );
                    for t in 0..b {
                        let ple_l = &scratch.ple_all[t * ple_total + l * ple_dim..t * ple_total + (l + 1) * ple_dim];
                        let pg_t = &mut scratch.ple_gate[t * ple_dim..(t + 1) * ple_dim];
                        for i in 0..ple_dim {
                            pg_t[i] = gelu_pytorch_tanh(pg_t[i]) * ple_l[i];
                        }
                    }
                    let pp_view = model.weights.matrix(&lw.ple_proj_name)?;
                    let pp_x = prep_act_rot_batch_cached(
                        &scratch.ple_gate[..b * ple_dim],
                        b,
                        ple_dim,
                        lw.ple_proj_had,
                        view_needs_q8(pp_view),
                        &mut scratch.rot,
                        &mut scratch.act_q,
                        &mut scratch.act_sc,
                        &mut scratch.act_sum,
                        &mut None,
                        &mut None,
                    );
                    gemm_view_pool(
                        &self.pool,
                        pp_view,
                        b,
                        pp_x,
                        &scratch.act_q[..b * ple_dim],
                        &scratch.act_sc[..b * (ple_dim / 32)],
                        &scratch.act_sum[..b * (ple_dim / 32)],
                        &mut scratch.ple_proj[..b * hs],
                    );
                    for t in 0..b {
                        rmsnorm(
                            &scratch.ple_proj[t * hs..(t + 1) * hs],
                            &lw.post_ple_norm,
                            cfg.rms_norm_eps,
                            &mut scratch.norm[t * hs..(t + 1) * hs],
                        );
                        for i in 0..hs {
                            scratch.h[t * hs + i] += scratch.norm[t * hs + i];
                        }
                    }
                }

                if lw.scalar != 1.0 {
                    for v in &mut scratch.h[..b * hs] {
                        *v *= lw.scalar;
                    }
                }
            }

            for t in 0..b {
                rmsnorm(
                    &scratch.h[t * hs..(t + 1) * hs],
                    &model.final_norm,
                    cfg.rms_norm_eps,
                    &mut scratch.norm[t * hs..(t + 1) * hs],
                );
            }
            self.verify_hidden_buf[..b * hs].copy_from_slice(&scratch.norm[..b * hs]);
            self.verify_hidden_rows = b;
            self.norm_buf.copy_from_slice(&scratch.norm[(b - 1) * hs..b * hs]);
            self.h.copy_from_slice(&scratch.h[(b - 1) * hs..b * hs]);

            let embed_view = model.weights.matrix("embed")?;
            let embed_x = prep_act_rot_batch_cached(
                &scratch.norm[..b * hs],
                b,
                hs,
                0,
                view_needs_q8(embed_view),
                &mut scratch.rot,
                &mut scratch.act_q,
                &mut scratch.act_sc,
                &mut scratch.act_sum,
                &mut None,
                &mut None,
            );
            gemm_view_pool(
                &self.pool,
                embed_view,
                b,
                embed_x,
                &scratch.act_q[..b * hs],
                &scratch.act_sc[..b * (hs / 32)],
                &scratch.act_sum[..b * (hs / 32)],
                &mut scratch.logits[..b * vocab],
            );
            for t in 0..b {
                let src = &mut scratch.logits[t * vocab..(t + 1) * vocab];
                if cfg.final_logit_softcapping > 0.0 {
                    let cap = cfg.final_logit_softcapping;
                    let inv_cap = 1.0 / cap;
                    for v in src.iter_mut() {
                        *v = cap * (*v * inv_cap).tanh();
                    }
                }
                out_logits[t].copy_from_slice(src);
            }
            self.logits.copy_from_slice(&out_logits[b - 1]);
            self.pos = start_pos + b;
            self.verify_start_pos = start_pos;
            self.verify_last_batch_len = b;
            Ok(())
        })();

        self.verify_scratch = Some(scratch);
        res
    }

    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        if batch_len == 0 || batch_len != self.verify_last_batch_len {
            return Err(format!(
                "Gemma4CpuSession::commit_verify: batch_len {batch_len} != last {}",
                self.verify_last_batch_len
            ));
        }
        if keep_tokens == 0 || keep_tokens > batch_len {
            return Err(format!(
                "Gemma4CpuSession::commit_verify: keep_tokens {keep_tokens} out of 1..={batch_len}"
            ));
        }
        let start_pos = self.verify_start_pos;
        if keep_tokens < batch_len
            && let Some(scratch) = &self.verify_scratch
        {
            for (kv_idx, kv_cache) in self.kv_caches.iter_mut().enumerate() {
                if !kv_cache.is_sliding {
                    continue;
                }
                let kv_stride = kv_cache.n_kv_heads * kv_cache.head_dim;
                for t_ov in (keep_tokens..batch_len).rev() {
                    let pos = start_pos + t_ov;
                    if pos >= kv_cache.capacity {
                        let slot = pos % kv_cache.capacity;
                        let off = slot * kv_stride;
                        let b_off = (t_ov - 1) * kv_stride;
                        kv_cache.k[off..off + kv_stride].copy_from_slice(
                            &scratch.kv_backup_k[kv_idx][b_off..b_off + kv_stride],
                        );
                        kv_cache.v[off..off + kv_stride].copy_from_slice(
                            &scratch.kv_backup_v[kv_idx][b_off..b_off + kv_stride],
                        );
                    }
                }
            }
        }
        self.pos = start_pos + keep_tokens;
        self.verify_last_batch_len = 0;
        Ok(())
    }
}

impl KvStateHandoff for Gemma4CpuSession {
    fn handoff_arch(&self) -> &'static str {
        "gemma4"
    }

    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        let pos = self.pos;
        out.arch.clear();
        out.arch.push_str("gemma4");
        out.pos = pos;
        out.rope_delta = 0;
        out.logits.resize(self.logits.len(), 0.0);
        out.logits.copy_from_slice(&self.logits);

        out.layers.truncate(self.kv_caches.len());
        for (l, cache) in self.kv_caches.iter().enumerate() {
            if l < out.layers.len() {
                match &mut out.layers[l] {
                    LayerState::Kv(kv) => {
                        kv.reshape(cache.n_kv_heads, cache.head_dim, cache.capacity, cache.is_sliding);
                    }
                    slot => {
                        *slot = LayerState::Kv(KvLayerF16::new(
                            cache.n_kv_heads,
                            cache.head_dim,
                            cache.capacity,
                            cache.is_sliding,
                        ));
                    }
                }
            } else {
                out.layers.push(LayerState::Kv(KvLayerF16::new(
                    cache.n_kv_heads,
                    cache.head_dim,
                    cache.capacity,
                    cache.is_sliding,
                )));
            }
            let LayerState::Kv(kv) = &mut out.layers[l] else { unreachable!() };
            let live = kv.live_range(pos);
            let hd = cache.head_dim;
            let stride = cache.n_kv_heads * hd;
            for p in live {
                let s = kv.slot(p);
                for h in 0..cache.n_kv_heads {
                    let src_off = s * stride + h * hd;
                    let dst_off = kv.offset(h, s);
                    for d in 0..hd {
                        kv.k[dst_off + d] = f32_to_f16_fast(cache.k[src_off + d]);
                        kv.v[dst_off + d] = f32_to_f16_fast(cache.v[src_off + d]);
                    }
                }
            }
        }
        Ok(())
    }

    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        if st.arch != "gemma4" {
            return Err(format!("gemma4 cpu import: arch mismatch {:?} != \"gemma4\"", st.arch));
        }
        if st.pos > self.max_ctx {
            return Err(format!("gemma4 cpu import: pos {} exceeds max_ctx {}", st.pos, self.max_ctx));
        }
        if !st.logits.is_empty() && st.logits.len() != cfg.vocab_size {
            return Err(format!(
                "gemma4 cpu import: logits len {} != vocab_size {}",
                st.logits.len(),
                cfg.vocab_size
            ));
        }
        if st.layers.len() != self.kv_caches.len() {
            return Err(format!(
                "gemma4 cpu import: layers len {} != producer count {}",
                st.layers.len(),
                self.kv_caches.len()
            ));
        }

        for (l, (ls, cache)) in st.layers.iter().zip(self.kv_caches.iter()).enumerate() {
            let LayerState::Kv(src) = ls else {
                return Err(format!("gemma4 cpu import: layer {l} is not LayerState::Kv"));
            };
            if src.n_kv != cache.n_kv_heads || src.head_dim != cache.head_dim {
                return Err(format!(
                    "gemma4 cpu import: layer {l} shape mismatch src=({},{}) dst=({},{})",
                    src.n_kv, src.head_dim, cache.n_kv_heads, cache.head_dim
                ));
            }
            let expected = src.n_kv * src.cap * src.head_dim;
            if src.k.len() != expected || src.v.len() != expected {
                return Err(format!(
                    "gemma4 cpu import: layer {l} k/v len ({},{}) != expected {}",
                    src.k.len(),
                    src.v.len(),
                    expected
                ));
            }
            if !cache.is_sliding {
                if st.pos > cache.capacity || st.pos > src.cap {
                    return Err(format!(
                        "gemma4 cpu import: full layer {l} pos {} exceeds cap (src={}, dst={})",
                        st.pos, src.cap, cache.capacity
                    ));
                }
            } else if src.sliding {
                if st.pos > src.cap && src.cap < cfg.sliding_window {
                    return Err(format!(
                        "gemma4 cpu import: sliding layer {l} src.cap {} < sliding_window {}",
                        src.cap, cfg.sliding_window
                    ));
                }
            } else if st.pos > src.cap {
                return Err(format!(
                    "gemma4 cpu import: sliding layer {l} linear src.cap {} < pos {}",
                    src.cap, st.pos
                ));
            }
        }

        for (ls, cache) in st.layers.iter().zip(self.kv_caches.iter_mut()) {
            let LayerState::Kv(src) = ls else { unreachable!() };
            let live = src.live_range(st.pos);
            let start = if cache.is_sliding {
                live.start.max(st.pos.saturating_sub(cache.capacity))
            } else {
                live.start
            };
            let hd = cache.head_dim;
            let stride = cache.n_kv_heads * hd;
            for p in start..st.pos {
                let ss = src.slot(p);
                let ds = if cache.is_sliding { p % cache.capacity } else { p };
                for h in 0..cache.n_kv_heads {
                    let src_off = src.offset(h, ss);
                    let dst_off = ds * stride + h * hd;
                    for d in 0..hd {
                        cache.k[dst_off + d] = f16_to_f32(src.k[src_off + d]);
                        cache.v[dst_off + d] = f16_to_f32(src.v[src_off + d]);
                    }
                }
            }
        }

        self.pos = st.pos;
        if !st.logits.is_empty() {
            self.logits.copy_from_slice(&st.logits);
        } else {
            self.logits.fill(0.0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::fitq::{
        FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, dequantize_fitq_matrix_f32, fitq_code_by_name,
        pack_fitq_matrix_record,
    };
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::{
        q4_g32_scales_offset, q4_g32_total_bytes, q4_row_stride_bytes,
        quantize_row_packed_q4_g32, quantize_row_q4_g32,
    };

    fn rng_u32(state: &mut u64) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 16) as u32
    }

    fn rng_f32(state: &mut u64) -> f32 {
        ((rng_u32(state) & 0x00FF_FFFF) as f32 / 8_388_608.0) - 1.0
    }

    fn sign_words(n: usize, state: &mut u64) -> Vec<u32> {
        let nw = n.div_ceil(32);
        let mut out = vec![0u32; nw];
        for (i, w) in out.iter_mut().enumerate() {
            let mut v = rng_u32(state);
            if i + 1 == nw && (n & 31) != 0 {
                v &= (1u32 << (n & 31)) - 1;
            }
            *w = v;
        }
        out
    }

    fn make_fitq_pair(
        rows: usize,
        cols: usize,
        code_name: &str,
        rot_in: usize,
        rot_out: usize,
        rng: &mut u64,
    ) -> (Vec<u8>, Vec<u8>) {
        let s_row: Vec<f32> = if code_name == "plain8" {
            (0..rows).map(|r| 0.001 + 0.00002 * (r as f32)).collect()
        } else {
            (0..rows).map(|r| 0.01 + 0.0003 * (r as f32)).collect()
        };
        let in_sw = if rot_in > 1 {
            Some(sign_words(cols, rng))
        } else {
            None
        };
        let out_sw = if rot_out > 1 {
            Some(sign_words(rows, rng))
        } else {
            None
        };
        let (code_id, unit, streams_raw) = if code_name == "plain8" {
            let raw: Vec<u8> = (0..rows * cols)
                .map(|_| (rng_u32(rng) & 0xFF) as u8)
                .collect();
            (FITQ_PLAIN8_CODE_ID, 1.0f32, raw)
        } else {
            let spec = fitq_code_by_name(code_name).unwrap();
            let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
            let words: Vec<u32> = (0..nw).map(|_| rng_u32(rng)).collect();
            let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            (spec.id, spec.default_unit, raw)
        };
        let (rec, _) = pack_fitq_matrix_record(
            rows,
            cols,
            &FitqMatrixPackInput {
                code_id,
                rot_in,
                rot_out,
                unit,
                streams_or_u8: &streams_raw,
                s_row: &s_row,
                out_signs_words: out_sw.as_deref(),
                in_signs_words: in_sw.as_deref(),
            },
        )
        .unwrap();
        let w_deq = dequantize_fitq_matrix_f32(&rec).unwrap();
        let w_f32: Vec<u8> = w_deq.iter().flat_map(|v| v.to_le_bytes()).collect();
        (rec, w_f32)
    }

    fn make_q4_rowpacked(rows: usize, cols: usize, rng: &mut u64) -> Vec<u8> {
        let stride = q4_row_stride_bytes(cols);
        let mut out = vec![0u8; rows * stride];
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            for v in &mut row {
                *v = rng_f32(rng) * 0.08;
            }
            quantize_row_packed_q4_g32(&row, &mut out[r * stride..(r + 1) * stride]);
        }
        out
    }

    fn make_q4_soa(rows: usize, cols: usize, rng: &mut u64) -> Vec<u8> {
        let sc_off = q4_g32_scales_offset(rows, cols);
        let mut out = vec![0u8; q4_g32_total_bytes(rows, cols)];
        let q_stride = cols / 2;
        let ng = cols / 32;
        let s_stride = ng * 2;
        let mut row = vec![0.0f32; cols];
        let mut sc = vec![0u16; ng];
        for r in 0..rows {
            for v in &mut row {
                *v = rng_f32(rng) * 0.08;
            }
            quantize_row_q4_g32(&row, &mut out[r * q_stride..(r + 1) * q_stride], &mut sc);
            let dst = &mut out[sc_off + r * s_stride..sc_off + (r + 1) * s_stride];
            for (g, &h) in sc.iter().enumerate() {
                dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        out
    }

    fn make_q4_soa_rotated(rows: usize, cols: usize, had_log2: u32, rng: &mut u64) -> Vec<u8> {
        let sc_off = q4_g32_scales_offset(rows, cols);
        let mut out = vec![0u8; q4_g32_total_bytes(rows, cols)];
        let q_stride = cols / 2;
        let ng = cols / 32;
        let s_stride = ng * 2;
        let mut row = vec![0.0f32; cols];
        let mut sc = vec![0u16; ng];
        for r in 0..rows {
            for v in &mut row {
                *v = rng_f32(rng) * 0.12;
            }
            fwht_inplace(&mut row, had_log2);
            quantize_row_q4_g32(&row, &mut out[r * q_stride..(r + 1) * q_stride], &mut sc);
            let dst = &mut out[sc_off + r * s_stride..sc_off + (r + 1) * s_stride];
            for (g, &h) in sc.iter().enumerate() {
                dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        out
    }

    fn make_f32_ones(n: usize) -> Vec<u8> {
        (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
    }

    fn dummy_tok_bytes(vocab: usize) -> Vec<u8> {
        AegonTokenizer {
            vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
            token_to_id: std::collections::HashMap::new(),
            merges: std::collections::HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens: [0; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelGpt2,
        }
        .to_bytes()
    }

    fn cosine_and_argmax(a: &[f32], b: &[f32]) -> (f64, usize, usize, f32) {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        let mut max_err = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
            max_err = max_err.max((x - y).abs());
        }
        let cos = dot / (na * nb).sqrt().max(1e-12);
        let am = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|p, q| p.1.total_cmp(q.1))
                .unwrap()
                .0
        };
        (cos, am(a), am(b), max_err)
    }

    fn build_gemma4_fitq_and_ref_pair(
        fitq_path: &std::path::Path,
        ref_path: &std::path::Path,
        use_ple: bool,
        use_double_wide_and_shared: bool,
        seed: u64,
    ) {
        let vocab = 32usize;
        let hs = 64usize;
        let inter = 64usize;
        let n_layers = 4usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let hd = 32usize;
        let ple_dim = if use_ple { 32 } else { 0 };
        let cfg = Gemma4Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: inter,
            use_double_wide_mlp: use_double_wide_and_shared,
            num_hidden_layers: n_layers,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim: hd,
            global_head_dim: hd,
            sliding_window: 8,
            num_kv_shared_layers: if use_double_wide_and_shared { 2 } else { 0 },
            hidden_size_per_layer_input: ple_dim,
            vocab_size_per_layer_input: if use_ple { vocab } else { 0 },
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 0.25,
            tie_word_embeddings: true,
            bos_token_id: 2,
            eos_token_ids: vec![1],
            layer_types: vec![
                LayerType::Sliding,
                LayerType::Full,
                LayerType::Sliding,
                LayerType::Full,
            ],
        };
        let cfg_json = cfg.to_json_bytes();
        let tok_bytes = dummy_tok_bytes(vocab);
        let mut wr_fitq =
            AegonWriter::create(fitq_path, ArchId::Gemma4Text, &cfg_json, &tok_bytes).unwrap();
        let mut wr_ref =
            AegonWriter::create(ref_path, ArchId::Gemma4Text, &cfg_json, &tok_bytes).unwrap();

        let mut rng = seed;
        let emb = make_q4_rowpacked(vocab, hs, &mut rng);
        let final_norm = make_f32_ones(hs);
        for wr in [&mut wr_fitq, &mut wr_ref] {
            wr.add_tensor("embed", DType::Q4G32, &[vocab as u64, hs as u64], &emb)
                .unwrap();
            wr.add_tensor("final_norm", DType::F32, &[hs as u64], &final_norm)
                .unwrap();
        }
        if ple_dim > 0 {
            let ple = make_q4_rowpacked(vocab, n_layers * ple_dim, &mut rng);
            let ple_mp = make_q4_soa(n_layers * ple_dim, hs, &mut rng);
            let ple_pn = make_f32_ones(ple_dim);
            for wr in [&mut wr_fitq, &mut wr_ref] {
                wr.add_tensor(
                    "ple",
                    DType::Q4G32,
                    &[vocab as u64, (n_layers * ple_dim) as u64],
                    &ple,
                )
                .unwrap();
                wr.add_tensor(
                    "ple_model_proj",
                    DType::Q4G32,
                    &[(n_layers * ple_dim) as u64, hs as u64],
                    &ple_mp,
                )
                .unwrap();
                wr.add_tensor("ple_proj_norm", DType::F32, &[ple_dim as u64], &ple_pn)
                    .unwrap();
            }
        }

        let code_specs: [(&str, usize, usize); 6] = [
            ("fq2p5", 64, 1),
            ("fq2p5", 64, 32),
            ("fq4", 64, 1),
            ("fq4", 64, 32),
            ("plain8", 1, 1),
            ("plain8", 64, 32),
        ];

        for l in 0..n_layers {
            let p = format!("l{l}");
            let shared = cfg.is_kv_shared(l);
            let li = cfg.layer_intermediate_size(l);
            let q_dim = n_heads * hd;
            let kv_dim = n_kv * hd;
            let n_hs = make_f32_ones(hs);
            let n_hd = make_f32_ones(hd);
            let sc_one = 1.0f32.to_le_bytes().to_vec();
            for wr in [&mut wr_fitq, &mut wr_ref] {
                wr.add_tensor(&format!("{p}.in_norm"), DType::F32, &[hs as u64], &n_hs)
                    .unwrap();
                wr.add_tensor(
                    &format!("{p}.post_attn_norm"),
                    DType::F32,
                    &[hs as u64],
                    &n_hs,
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.pre_ffn_norm"),
                    DType::F32,
                    &[hs as u64],
                    &n_hs,
                )
                .unwrap();
                wr.add_tensor(
                    &format!("{p}.post_ffn_norm"),
                    DType::F32,
                    &[hs as u64],
                    &n_hs,
                )
                .unwrap();
                wr.add_tensor(&format!("{p}.q_norm"), DType::F32, &[hd as u64], &n_hd)
                    .unwrap();
                wr.add_tensor(&format!("{p}.scalar"), DType::F32, &[1], &sc_one)
                    .unwrap();
                if !shared {
                    wr.add_tensor(&format!("{p}.k_norm"), DType::F32, &[hd as u64], &n_hd)
                        .unwrap();
                }
            }
            if ple_dim > 0 {
                let pg = make_q4_soa(ple_dim, hs, &mut rng);
                let pp = make_q4_soa(hs, ple_dim, &mut rng);
                for wr in [&mut wr_fitq, &mut wr_ref] {
                    wr.add_tensor(
                        &format!("{p}.post_ple_norm"),
                        DType::F32,
                        &[hs as u64],
                        &n_hs,
                    )
                    .unwrap();
                    wr.add_tensor(
                        &format!("{p}.ple_gate"),
                        DType::Q4G32,
                        &[ple_dim as u64, hs as u64],
                        &pg,
                    )
                    .unwrap();
                    wr.add_tensor(
                        &format!("{p}.ple_proj"),
                        DType::Q4G32,
                        &[hs as u64, ple_dim as u64],
                        &pp,
                    )
                    .unwrap();
                }
            }

            let mut add_fitq = |suf: &str, r: usize, c: usize, idx: usize| {
                let (cn, ri, ro) = code_specs[(l * 7 + idx) % code_specs.len()];
                let (fitq_b, ref_b) = make_fitq_pair(r, c, cn, ri, ro, &mut rng);
                let name = format!("{p}.{suf}");
                wr_fitq
                    .add_tensor_with_flags(&name, DType::Fitq, &[r as u64, c as u64], 0, &fitq_b)
                    .unwrap();
                wr_ref
                    .add_tensor(&name, DType::F32, &[r as u64, c as u64], &ref_b)
                    .unwrap();
            };
            add_fitq("q", q_dim, hs, 0);
            if !shared {
                add_fitq("k", kv_dim, hs, 1);
                add_fitq("v", kv_dim, hs, 2);
            }
            add_fitq("o", hs, q_dim, 3);
            add_fitq("gate", li, hs, 4);
            add_fitq("up", li, hs, 5);
            add_fitq("down", hs, li, 6);
        }
        wr_fitq.finish().unwrap();
        wr_ref.finish().unwrap();
    }

    #[test]
    fn gemma4_dense_fitq_cpu_forward_parity_ple_and_non_ple() {
        let pid = std::process::id();
        let cases = [
            ("e2b_ple_shared_dw", true, true, 0x6E44_0001u64),
            ("non_ple_unshared", false, false, 0x6E44_0002u64),
        ];
        for (tag, use_ple, use_dw_shared, seed) in cases {
            let fitq_path = std::env::temp_dir().join(format!("aegon_g4_fitq_{tag}_{pid}.aegon"));
            let ref_path = std::env::temp_dir().join(format!("aegon_g4_ref_{tag}_{pid}.aegon"));
            build_gemma4_fitq_and_ref_pair(&fitq_path, &ref_path, use_ple, use_dw_shared, seed);
            let m_fitq = Arc::new(Gemma4CpuModel::load(WeightSource::open(&fitq_path).unwrap()).unwrap());
            let m_ref = Arc::new(Gemma4CpuModel::load(WeightSource::open(&ref_path).unwrap()).unwrap());
            let _ = std::fs::remove_file(&fitq_path);
            let _ = std::fs::remove_file(&ref_path);

            let mut s_fitq = Gemma4CpuSession::new(Arc::clone(&m_fitq), 64, 2);
            let mut s_ref = Gemma4CpuSession::new(Arc::clone(&m_ref), 64, 2);

            let prompt = [2u32, 5, 11, 17, 23];
            s_fitq.prefill_tokens(&prompt).unwrap();
            s_ref.prefill_tokens(&prompt).unwrap();
            let (cos, am_f, am_r, err) = cosine_and_argmax(&s_fitq.logits, &s_ref.logits);
            assert!(cos > 0.9999, "{tag} prefill cos={cos} err={err}");
            assert_eq!(am_f, am_r, "{tag} prefill argmax");

            for &tok in &[3u32, 9, 14, 29] {
                s_fitq.forward_token(tok, true).unwrap();
                s_ref.forward_token(tok, true).unwrap();
                let (cos, am_f, am_r, err) = cosine_and_argmax(&s_fitq.logits, &s_ref.logits);
                assert!(cos > 0.9999, "{tag} decode tok={tok} cos={cos} err={err}");
                assert_eq!(am_f, am_r, "{tag} decode tok={tok} argmax");
            }

            let mut b_fitq = Vec::new();
            let mut b_ref = Vec::new();
            let vtoks = [4u32, 8, 12, 16];
            s_fitq.forward_verify_batch(&vtoks, &mut b_fitq).unwrap();
            s_ref.forward_verify_batch(&vtoks, &mut b_ref).unwrap();
            for t in 0..vtoks.len() {
                let (cos, am_f, am_r, err) = cosine_and_argmax(&b_fitq[t], &b_ref[t]);
                assert!(cos > 0.9999, "{tag} verify row={t} cos={cos} err={err}");
                assert_eq!(am_f, am_r, "{tag} verify row={t} argmax");
            }
            s_fitq.commit_verify(vtoks.len(), 2).unwrap();
            s_ref.commit_verify(vtoks.len(), 2).unwrap();
            s_fitq.forward_token(7, true).unwrap();
            s_ref.forward_token(7, true).unwrap();
            let (cos, am_f, am_r, err) = cosine_and_argmax(&s_fitq.logits, &s_ref.logits);
            assert!(cos > 0.9999, "{tag} post-commit cos={cos} err={err}");
            assert_eq!(am_f, am_r, "{tag} post-commit argmax");
        }
    }

    #[test]
    fn gemma4_partial_fitq_mixed_had_log2_parity() {
        let pid = std::process::id();
        let mix_path = std::env::temp_dir().join(format!("aegon_g4_mix_{pid}.aegon"));
        let ref_path = std::env::temp_dir().join(format!("aegon_g4_mix_ref_{pid}.aegon"));

        let vocab = 32usize;
        let hs = 64usize;
        let inter = 64usize;
        let n_layers = 2usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let hd = 32usize;
        let cfg = Gemma4Config {
            vocab_size: vocab,
            hidden_size: hs,
            intermediate_size: inter,
            use_double_wide_mlp: false,
            num_hidden_layers: n_layers,
            num_attention_heads: n_heads,
            num_key_value_heads: n_kv,
            head_dim: hd,
            global_head_dim: hd,
            sliding_window: 16,
            num_kv_shared_layers: 0,
            hidden_size_per_layer_input: 0,
            vocab_size_per_layer_input: 0,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            rope_theta_sliding: 10000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 0.25,
            tie_word_embeddings: true,
            bos_token_id: 2,
            eos_token_ids: vec![1],
            layer_types: vec![LayerType::Sliding, LayerType::Full],
        };
        let cfg_json = cfg.to_json_bytes();
        let tok_bytes = dummy_tok_bytes(vocab);
        let mut wr_mix =
            AegonWriter::create(&mix_path, ArchId::Gemma4Text, &cfg_json, &tok_bytes).unwrap();
        let mut wr_ref =
            AegonWriter::create(&ref_path, ArchId::Gemma4Text, &cfg_json, &tok_bytes).unwrap();

        let mut rng = 0x517C_0042u64;
        let emb = make_q4_rowpacked(vocab, hs, &mut rng);
        let final_norm = make_f32_ones(hs);
        for wr in [&mut wr_mix, &mut wr_ref] {
            wr.add_tensor("embed", DType::Q4G32, &[vocab as u64, hs as u64], &emb)
                .unwrap();
            wr.add_tensor("final_norm", DType::F32, &[hs as u64], &final_norm)
                .unwrap();
        }
        let had_flag = 6u32;
        for l in 0..n_layers {
            let p = format!("l{l}");
            let n_hs = make_f32_ones(hs);
            let n_hd = make_f32_ones(hd);
            let sc_one = 1.0f32.to_le_bytes().to_vec();
            for wr in [&mut wr_mix, &mut wr_ref] {
                wr.add_tensor(&format!("{p}.in_norm"), DType::F32, &[hs as u64], &n_hs).unwrap();
                wr.add_tensor(&format!("{p}.post_attn_norm"), DType::F32, &[hs as u64], &n_hs).unwrap();
                wr.add_tensor(&format!("{p}.pre_ffn_norm"), DType::F32, &[hs as u64], &n_hs).unwrap();
                wr.add_tensor(&format!("{p}.post_ffn_norm"), DType::F32, &[hs as u64], &n_hs).unwrap();
                wr.add_tensor(&format!("{p}.q_norm"), DType::F32, &[hd as u64], &n_hd).unwrap();
                wr.add_tensor(&format!("{p}.k_norm"), DType::F32, &[hd as u64], &n_hd).unwrap();
                wr.add_tensor(&format!("{p}.scalar"), DType::F32, &[1], &sc_one).unwrap();
            }

            let is_fitq_q = l == 0;
            let is_fitq_k = l == 1;
            let is_fitq_gate = l == 0;
            let is_fitq_up = l == 1;

            let mut put_mat = |suf: &str, r: usize, c: usize, use_fitq: bool| {
                let name = format!("{p}.{suf}");
                if use_fitq {
                    let (fb, rb) = make_fitq_pair(r, c, "fq2p5", 64, 32, &mut rng);
                    wr_mix.add_tensor_with_flags(&name, DType::Fitq, &[r as u64, c as u64], 0, &fb).unwrap();
                    wr_ref.add_tensor(&name, DType::F32, &[r as u64, c as u64], &rb).unwrap();
                } else {
                    let q4 = make_q4_soa_rotated(r, c, 6, &mut rng);
                    wr_mix.add_tensor_with_flags(&name, DType::Q4G32, &[r as u64, c as u64], had_flag, &q4).unwrap();
                    wr_ref.add_tensor_with_flags(&name, DType::Q4G32, &[r as u64, c as u64], had_flag, &q4).unwrap();
                }
            };
            put_mat("q", n_heads * hd, hs, is_fitq_q);
            put_mat("k", n_kv * hd, hs, is_fitq_k);
            put_mat("v", n_kv * hd, hs, false);
            put_mat("o", hs, n_heads * hd, true);
            put_mat("gate", inter, hs, is_fitq_gate);
            put_mat("up", inter, hs, is_fitq_up);
            put_mat("down", hs, inter, false);
        }
        wr_mix.finish().unwrap();
        wr_ref.finish().unwrap();

        let m_mix = Arc::new(Gemma4CpuModel::load(WeightSource::open(&mix_path).unwrap()).unwrap());
        let m_ref = Arc::new(Gemma4CpuModel::load(WeightSource::open(&ref_path).unwrap()).unwrap());
        let _ = std::fs::remove_file(&mix_path);
        let _ = std::fs::remove_file(&ref_path);

        let mut s_mix = Gemma4CpuSession::new(Arc::clone(&m_mix), 32, 2);
        let mut s_ref = Gemma4CpuSession::new(Arc::clone(&m_ref), 32, 2);
        s_mix.prefill_tokens(&[1, 6, 13, 21]).unwrap();
        s_ref.prefill_tokens(&[1, 6, 13, 21]).unwrap();
        let (cos, am_m, am_r, err) = cosine_and_argmax(&s_mix.logits, &s_ref.logits);
        assert!(cos > 0.99999 && err <= 1e-4, "mixed prefill cos={cos} err={err}");
        assert_eq!(am_m, am_r);

        let mut b_mix = Vec::new();
        let mut b_ref = Vec::new();
        s_mix.forward_verify_batch(&[4, 10, 18], &mut b_mix).unwrap();
        s_ref.forward_verify_batch(&[4, 10, 18], &mut b_ref).unwrap();
        for t in 0..3 {
            let (cos, am_m, am_r, err) = cosine_and_argmax(&b_mix[t], &b_ref[t]);
            assert!(cos > 0.99999 && err <= 1e-4, "mixed verify row={t} cos={cos} err={err}");
            assert_eq!(am_m, am_r);
        }
    }
}
