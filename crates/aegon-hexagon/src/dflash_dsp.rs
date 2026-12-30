use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aegon_core::dflash::{DFlashConfig, DFlashLoader, DFlashTensor};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenDtype, AuxHiddenSink};
use aegon_core::format::align_up;
use aegon_core::handoff::kv_q8_tensor_bytes;
use aegon_core::mtp_weights::{q8_g32_scales_offset, q8_g32_total_bytes};
use aegon_core::quant::{f16_to_f32, q4_g32_scales_offset, q4_g32_total_bytes};
use aegon_core::config::Qwen4MoeConfig;
use aegon_core::weights::WeightSource;

use crate::dspark_dsp::stripe_q4_g32_in_place;
use crate::fastrpc::{FastRpc, RemoteArg, RemoteBuf};
use crate::mtp_qwen35_dsp::RpcmemMapping;
use crate::qwen35_dsp::Qwen35HexagonModel;
use crate::qwen4_moe_dsp::Qwen4MoeHexagonModel;

pub const DSP_METHOD_DFLASH: u32 = 31;
pub const DFLASH_SUBOP_INGEST: u32 = 8;
pub const DFLASH_SUBOP_DRAFT: u32 = 9;

pub const DFLASH_MAX_LAYERS: usize = 12;
pub const DFLASH_MAX_BLOCK: usize = 16;
pub const DFLASH_MAX_DRAFT: usize = 15;
pub const DFLASH_MAX_INGEST: usize = 32;
pub const DFLASH_SEL_TOP_K: usize = 16;
pub const DFLASH_MAX_SEL_RANK: usize = 256;

pub const DFLASH_LM_HEAD_PLAIN: u32 = 0;
pub const DFLASH_LM_HEAD_STRIPED: u32 = 1;

pub const DFLASH_FLAG_BLOCK_CAUSAL: u32 = 1 << 0;
pub const DFLASH_FLAG_HAS_CONV: u32 = 1 << 1;
pub const DFLASH_FLAG_HAS_SELECTOR: u32 = 1 << 2;
pub const DFLASH_FLAG_USE_DRAFT_HEAD: u32 = 1 << 3;
pub const DFLASH_FLAG_RETURN_HIDDEN: u32 = 1 << 4;
pub const DFLASH_FLAG_KV_Q8: u32 = 1 << 5;
pub const DFLASH_FLAG_ALLOW_HMX: u32 = 1 << 6;
pub const DFLASH_FLAG_PROFILE: u32 = 1 << 7;
pub const DFLASH_FLAG_OPT1: u32 = 1 << 8;
pub const DFLASH_FLAG_OPT2: u32 = 1 << 9;
pub const DFLASH_FLAG_OPT3: u32 = 1 << 10;

pub const DFLASH_PATH_PROJ_HMX: u32 = 1 << 0;
pub const DFLASH_PATH_PROJ_HVX: u32 = 1 << 1;
pub const DFLASH_PATH_ATTN_HMX: u32 = 1 << 2;
pub const DFLASH_PATH_ATTN_HVX: u32 = 1 << 3;
pub const DFLASH_PATH_MLP_HMX: u32 = 1 << 4;
pub const DFLASH_PATH_MLP_HVX: u32 = 1 << 5;
pub const DFLASH_PATH_HEAD_HMX: u32 = 1 << 6;
pub const DFLASH_PATH_HEAD_HVX: u32 = 1 << 7;
pub const DFLASH_PATH_UDMA: u32 = 1 << 8;
pub const DFLASH_PATH_HMX_UDMA: u32 = 1 << 9;
pub const DFLASH_PATH_UDMA_TRIPPED: u32 = 1 << 10;
pub const DFLASH_STATS_LEN: usize = 16;

pub const DFLASH_HMX_MIN_B: u32 = 5;
pub const DFLASH_HEAD_V_CHUNK: usize = 8192;
pub const DFLASH_HEAD_V_CHUNK_OPT1: usize = 16384;
pub const DFLASH_DEFAULT_KV_WINDOW: usize = 512;

const DSP_TIMER_HZ: f64 = 19_200_000.0;

#[inline]
fn ticks_to_ms(ticks: u64) -> f64 {
    (ticks as f64) * 1000.0 / DSP_TIMER_HZ
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DFlashLayerOff {
    pub in_ln_off: u32,
    pub post_ln_off: u32,
    pub q_norm_off: u32,
    pub k_norm_off: u32,
    pub q_qs_off: u32,
    pub q_sc_off: u32,
    pub k_qs_off: u32,
    pub k_sc_off: u32,
    pub v_qs_off: u32,
    pub v_sc_off: u32,
    pub o_qs_off: u32,
    pub o_sc_off: u32,
    pub gate_qs_off: u32,
    pub gate_sc_off: u32,
    pub up_qs_off: u32,
    pub up_sc_off: u32,
    pub down_qs_off: u32,
    pub down_sc_off: u32,
    pub attn_conv_base_off: u32,
    pub attn_conv_kp_qs_off: u32,
    pub attn_conv_kp_sc_off: u32,
    pub mlp_conv_base_off: u32,
    pub mlp_conv_kp_qs_off: u32,
    pub mlp_conv_kp_sc_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DFlashDesc {
    pub subop: u32,
    pub flags: u32,
    pub lm_head_layout: u32,
    pub num_layers: u32,
    pub num_tap_layers: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub block_size: u32,
    pub conv_group_size: u32,
    pub conv_kernel_size: u32,
    pub sel_rank: u32,
    pub sel_top_k: u32,
    pub kv_window: u32,
    pub kv_slot_cap: u32,
    pub kv_layer_stride: u32,
    pub kv_v_off: u32,
    pub ctx_len: u32,
    pub n_tokens: u32,
    pub k_max: u32,
    pub rms_norm_eps: f32,
    pub weight_slab_va: u32,
    pub kv_buf_va: u32,
    pub lm_head_va: u32,
    pub lm_head_sc_off: u32,
    pub aux_dsp_va: u32,
    pub mask_embed_off: u32,
    pub hidden_norm_off: u32,
    pub final_norm_off: u32,
    pub fc_qs_off: u32,
    pub fc_sc_off: u32,
    pub sel_hp_qs_off: u32,
    pub sel_hp_sc_off: u32,
    pub draft_head_qs_off: u32,
    pub draft_head_sc_off: u32,
    pub hmx_min_b: u32,
    pub d2t_mask_off: u32,
    pub layers: [DFlashLayerOff; DFLASH_MAX_LAYERS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DFlashOut {
    pub produced: u32,
    pub ctx_len_after: u32,
    pub hmx_ran: u32,
    pub hmx_fallback: u32,
    pub top_ids: [u32; DFLASH_MAX_DRAFT * DFLASH_SEL_TOP_K],
    pub top_logits: [f32; DFLASH_MAX_DRAFT * DFLASH_SEL_TOP_K],
    pub top_mass: [f32; DFLASH_MAX_DRAFT],
    pub reserved_f32: f32,
    pub hp: [f32; DFLASH_MAX_DRAFT * DFLASH_MAX_SEL_RANK],
}

impl Default for DFlashOut {
    fn default() -> Self {
        Self {
            produced: 0,
            ctx_len_after: 0,
            hmx_ran: 0,
            hmx_fallback: 0,
            top_ids: [0; DFLASH_MAX_DRAFT * DFLASH_SEL_TOP_K],
            top_logits: [0.0; DFLASH_MAX_DRAFT * DFLASH_SEL_TOP_K],
            top_mass: [0.0; DFLASH_MAX_DRAFT],
            reserved_f32: 0.0,
            hp: [0.0; DFLASH_MAX_DRAFT * DFLASH_MAX_SEL_RANK],
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<DFlashLayerOff>() == 24 * 4);
    assert!(std::mem::size_of::<DFlashDesc>() == 40 * 4 + DFLASH_MAX_LAYERS * 24 * 4);
    assert!(
        std::mem::size_of::<DFlashOut>()
            == 16
                + DFLASH_MAX_DRAFT * DFLASH_SEL_TOP_K * 8
                + DFLASH_MAX_DRAFT * 4
                + 4
                + DFLASH_MAX_DRAFT * DFLASH_MAX_SEL_RANK * 4
    );
};

#[derive(Clone, Copy, Debug)]
pub struct DFlashHexagonConfig {
    pub kv_window_override: Option<usize>,
    pub mse_q4: bool,
    pub kv_q8: bool,
    pub allow_hmx: bool,
    pub hmx_min_b: u32,
    pub opt1: bool,
    pub opt2: bool,
    pub opt3: bool,
}

pub fn parse_dflash_opt_env(raw: Option<&str>, default: bool) -> bool {
    match raw.map(str::trim) {
        Some("1" | "true" | "TRUE" | "on" | "ON") => true,
        Some("0" | "false" | "FALSE" | "off" | "OFF") => false,
        _ => default,
    }
}

pub fn parse_dflash_hmx_env(
    hex_hmx: Option<&str>,
    dflash_hmx: Option<&str>,
    min_b_raw: Option<&str>,
) -> (bool, u32) {
    let is_off = |v: Option<&str>| {
        matches!(
            v.map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF" | "none" | "NONE")
        )
    };
    let allow_hmx = !is_off(hex_hmx) && !is_off(dflash_hmx);
    let hmx_min_b = match min_b_raw.map(str::trim) {
        Some("0" | "off" | "OFF" | "none" | "NONE" | "false" | "FALSE") => u32::MAX,
        Some(s) => s
            .parse::<u32>()
            .ok()
            .filter(|&v| v >= 1)
            .unwrap_or(DFLASH_HMX_MIN_B),
        None => DFLASH_HMX_MIN_B,
    };
    (allow_hmx, hmx_min_b)
}

impl Default for DFlashHexagonConfig {
    fn default() -> Self {
        let hex_hmx = std::env::var("AEGON_HEXAGON_HMX").ok();
        let dflash_hmx = std::env::var("AEGON_DFLASH_HMX").ok();
        let min_b_raw = std::env::var("AEGON_DFLASH_HMX_MIN_B").ok();
        let (allow_hmx, hmx_min_b) = parse_dflash_hmx_env(
            hex_hmx.as_deref(),
            dflash_hmx.as_deref(),
            min_b_raw.as_deref(),
        );
        let opt1 = parse_dflash_opt_env(std::env::var("AEGON_DFLASH_OPT1").ok().as_deref(), true);
        let opt2 = parse_dflash_opt_env(std::env::var("AEGON_DFLASH_OPT2").ok().as_deref(), true);
        let opt3 = parse_dflash_opt_env(std::env::var("AEGON_DFLASH_OPT3").ok().as_deref(), false);
        let kv_q8 = !matches!(
            std::env::var("AEGON_HEX_KV").ok().as_deref(),
            Some("fp") | Some("FP")
        );
        let mse_q4 = matches!(
            std::env::var("AEGON_DFLASH_MSE_Q4").ok().as_deref(),
            Some("1") | Some("true") | Some("TRUE")
        );
        Self {
            kv_window_override: None,
            mse_q4,
            kv_q8,
            allow_hmx,
            hmx_min_b,
            opt1,
            opt2,
            opt3,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DFlashSlabLayout {
    pub total_bytes: usize,
    pub mask_embed_off: u32,
    pub hidden_norm_off: u32,
    pub final_norm_off: u32,
    pub fc_qs_off: u32,
    pub fc_sc_off: u32,
    pub sel_hp_qs_off: u32,
    pub sel_hp_sc_off: u32,
    pub draft_head_qs_off: u32,
    pub draft_head_sc_off: u32,
    pub d2t_mask_off: u32,
    pub layers: [DFlashLayerOff; DFLASH_MAX_LAYERS],
}

impl DFlashSlabLayout {
    pub fn compute(
        cfg: &DFlashConfig,
        has_own_lm_head: bool,
        has_d2t_mask: bool,
    ) -> Result<Self, String> {
        if cfg.num_hidden_layers == 0 || cfg.num_hidden_layers > DFLASH_MAX_LAYERS {
            return Err(format!(
                "DFlash num_hidden_layers={} out of supported range 1..={DFLASH_MAX_LAYERS}",
                cfg.num_hidden_layers
            ));
        }
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let aux_dim = cfg.aux_dim();

        let mut off = 128u64;
        let alloc_f32 = |off: &mut u64, n: usize| -> u32 {
            *off = align_up(*off, 128);
            let cur = *off as u32;
            *off += (n * 4) as u64;
            cur
        };
        let alloc_bytes = |off: &mut u64, n: usize| -> u32 {
            *off = align_up(*off, 128);
            let cur = *off as u32;
            *off += n as u64;
            cur
        };
        let alloc_q4 = |off: &mut u64, rows: usize, cols: usize| -> (u32, u32) {
            *off = align_up(*off, 128);
            let qs_off = *off as u32;
            let sc_rel = q4_g32_scales_offset(rows, cols) as u32;
            let total = q4_g32_total_bytes(rows, cols) as u64;
            *off += total;
            (qs_off, qs_off + sc_rel)
        };

        let mask_embed_off = alloc_f32(&mut off, hs);
        let hidden_norm_off = alloc_f32(&mut off, hs);
        let final_norm_off = alloc_f32(&mut off, hs);
        let (fc_qs_off, fc_sc_off) = alloc_q4(&mut off, hs, aux_dim);

        let (sel_hp_qs_off, sel_hp_sc_off) = if let Some(sel) = cfg.selector {
            alloc_q4(&mut off, sel.rank, hs)
        } else {
            (0, 0)
        };
        let (draft_head_qs_off, draft_head_sc_off) = if has_own_lm_head {
            alloc_q4(&mut off, cfg.draft_vocab_size, hs)
        } else {
            (0, 0)
        };
        let d2t_mask_off = if has_d2t_mask && !has_own_lm_head {
            alloc_bytes(&mut off, cfg.vocab_size.div_ceil(8))
        } else {
            0
        };

        let conv_rows = cfg
            .conv
            .map(|c| 4 * (hs / c.group_size))
            .unwrap_or(0);

        let q_stride = hs / 2;
        let sc_stride = (hs / 32) * 2;
        let qkv_rows = q_dim + 2 * kv_dim;
        let mut layers = [DFlashLayerOff::default(); DFLASH_MAX_LAYERS];
        for l in layers.iter_mut().take(cfg.num_hidden_layers) {
            let in_ln_off = alloc_f32(&mut off, hs);
            let post_ln_off = alloc_f32(&mut off, hs);
            let q_norm_off = alloc_f32(&mut off, cfg.head_dim);
            let k_norm_off = alloc_f32(&mut off, cfg.head_dim);
            off = align_up(off, 128);
            let q_qs_off = off as u32;
            let k_qs_off = q_qs_off + (q_dim * q_stride) as u32;
            let v_qs_off = k_qs_off + (kv_dim * q_stride) as u32;
            off += (qkv_rows * q_stride) as u64;
            off = align_up(off, 128);
            let q_sc_off = off as u32;
            let k_sc_off = q_sc_off + (q_dim * sc_stride) as u32;
            let v_sc_off = k_sc_off + (kv_dim * sc_stride) as u32;
            off += (qkv_rows * sc_stride) as u64;
            let (o_qs_off, o_sc_off) = alloc_q4(&mut off, hs, q_dim);
            let (gate_qs_off, gate_sc_off) = alloc_q4(&mut off, inter, hs);
            let (up_qs_off, up_sc_off) = alloc_q4(&mut off, inter, hs);
            let (down_qs_off, down_sc_off) = alloc_q4(&mut off, hs, inter);
            let (
                attn_conv_base_off,
                attn_conv_kp_qs_off,
                attn_conv_kp_sc_off,
                mlp_conv_base_off,
                mlp_conv_kp_qs_off,
                mlp_conv_kp_sc_off,
            ) = if cfg.conv.is_some() {
                let ab = alloc_f32(&mut off, 4 * hs);
                let (aq, asc) = alloc_q4(&mut off, conv_rows, hs);
                let mb = alloc_f32(&mut off, 4 * hs);
                let (mq, msc) = alloc_q4(&mut off, conv_rows, hs);
                (ab, aq, asc, mb, mq, msc)
            } else {
                (0, 0, 0, 0, 0, 0)
            };
            *l = DFlashLayerOff {
                in_ln_off,
                post_ln_off,
                q_norm_off,
                k_norm_off,
                q_qs_off,
                q_sc_off,
                k_qs_off,
                k_sc_off,
                v_qs_off,
                v_sc_off,
                o_qs_off,
                o_sc_off,
                gate_qs_off,
                gate_sc_off,
                up_qs_off,
                up_sc_off,
                down_qs_off,
                down_sc_off,
                attn_conv_base_off,
                attn_conv_kp_qs_off,
                attn_conv_kp_sc_off,
                mlp_conv_base_off,
                mlp_conv_kp_qs_off,
                mlp_conv_kp_sc_off,
            };
        }

        let total_bytes = align_up(off, 4096) as usize;
        Ok(Self {
            total_bytes,
            mask_embed_off,
            hidden_norm_off,
            final_norm_off,
            fc_qs_off,
            fc_sc_off,
            sel_hp_qs_off,
            sel_hp_sc_off,
            draft_head_qs_off,
            draft_head_sc_off,
            d2t_mask_off,
            layers,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DFlashKvLayout {
    pub kv_window: usize,
    pub kv_slot_cap: usize,
    pub max_rollback_guard: usize,
    pub kv_q8: bool,
    pub kv_v_off: u32,
    pub kv_layer_stride: u32,
    pub total_bytes: usize,
}

impl DFlashKvLayout {
    pub fn compute(cfg: &DFlashConfig, kv_window: usize, kv_q8: bool) -> Result<Self, String> {
        if kv_window == 0 {
            return Err("DFlash kv_window must be > 0".into());
        }
        let max_cap = if kv_q8 {
            crate::HEXAGON_MAX_CTX_Q8
        } else {
            crate::HEXAGON_MAX_CTX_FP
        };
        let slack = (DFLASH_MAX_INGEST + cfg.block_size).max(2 * cfg.block_size);
        let min_cap = kv_window + slack;
        let kv_slot_cap = align_up(min_cap as u64, 16) as usize;
        if kv_slot_cap > max_cap {
            return Err(format!(
                "DFlash kv_slot_cap {kv_slot_cap} exceeds DSP limit {max_cap}"
            ));
        }
        let half_raw = if kv_q8 {
            kv_q8_tensor_bytes(cfg.num_key_value_heads, kv_slot_cap, cfg.head_dim)
        } else {
            cfg.num_key_value_heads * kv_slot_cap * cfg.head_dim * 2
        };
        let half_bytes = align_up(half_raw as u64, 128) as usize;
        let kv_v_off = half_bytes as u32;
        let kv_layer_stride = (2 * half_bytes) as u32;
        let total_bytes = align_up(
            (cfg.num_hidden_layers * (kv_layer_stride as usize)) as u64,
            4096,
        ) as usize;
        let max_rollback_guard = kv_slot_cap - kv_window - cfg.block_size;
        Ok(Self {
            kv_window,
            kv_slot_cap,
            max_rollback_guard,
            kv_q8,
            kv_v_off,
            kv_layer_stride,
            total_bytes,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DFlashRingGuard {
    kv_window: usize,
    kv_slot_cap: usize,
    ctx_len: usize,
    high_water_written: usize,
    needs_reingest: bool,
}

impl DFlashRingGuard {
    pub fn new(kv_window: usize, kv_slot_cap: usize) -> Self {
        Self {
            kv_window,
            kv_slot_cap,
            ctx_len: 0,
            high_water_written: 0,
            needs_reingest: false,
        }
    }

    #[inline]
    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    #[inline]
    pub fn high_water_written(&self) -> usize {
        self.high_water_written
    }

    #[inline]
    pub fn needs_reingest(&self) -> bool {
        self.needs_reingest
    }

    #[inline]
    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.high_water_written = 0;
        self.needs_reingest = false;
    }

    #[inline]
    pub fn check_ready(&self) -> Result<(), String> {
        if self.needs_reingest {
            return Err(
                "DFlashHexagonDrafter KV ring was invalidated by a deep rollback; call reset() and re-ingest context"
                    .into(),
            );
        }
        Ok(())
    }

    #[inline]
    pub fn record_ingest(&mut self, new_ctx_len: usize) {
        self.ctx_len = new_ctx_len;
        self.high_water_written = self.high_water_written.max(new_ctx_len);
    }

    #[inline]
    pub fn record_draft(&mut self, run_b: usize) {
        self.high_water_written = self.high_water_written.max(self.ctx_len + run_b);
    }

    pub fn rollback(&mut self, new_pos: usize) -> bool {
        if self.needs_reingest {
            return false;
        }
        let target = new_pos.min(self.ctx_len);
        if target == 0 {
            self.ctx_len = 0;
            self.high_water_written = 0;
            return true;
        }
        let live_start = target.saturating_sub(self.kv_window);
        if self.high_water_written > live_start + self.kv_slot_cap {
            self.needs_reingest = true;
            self.ctx_len = 0;
            self.high_water_written = 0;
            return false;
        }
        self.ctx_len = target;
        true
    }
}

pub fn validate_qwen4_lm_head(
    weights: &WeightSource,
    cfg: &Qwen4MoeConfig,
    lm_head_va: u32,
    lm_head_sc_off: u32,
) -> Result<(), String> {
    if lm_head_va == 0 {
        return Err(
            "DFlashHexagonDrafter requires a Q4_G32 Qwen4 target lm_head mapped on the Hexagon DSP"
                .into(),
        );
    }
    if (lm_head_va & 127) != 0 {
        return Err(format!(
            "DFlashHexagonDrafter Qwen4 lm_head_va {lm_head_va:#x} is not 128-byte aligned"
        ));
    }
    let lm_head_name = if cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };
    let had = weights.hadamard_log2(lm_head_name);
    if had != 0 {
        return Err(format!(
            "DFlashHexagonDrafter rejects rotated Qwen4 lm_head '{lm_head_name}' (had_log2={had})"
        ));
    }
    if weights.is_q2_g32(lm_head_name)
        || weights.is_q2_g64(lm_head_name)
        || weights.is_q3_g32(lm_head_name)
    {
        return Err(format!(
            "DFlashHexagonDrafter requires Q4_G32 Qwen4 lm_head '{lm_head_name}'"
        ));
    }
    weights.q4_soa_size_bytes(lm_head_name).map_err(|e| {
        format!("DFlashHexagonDrafter Qwen4 lm_head '{lm_head_name}' is not Q4_G32-compatible: {e}")
    })?;
    let expected_sc_off = q4_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32;
    if lm_head_sc_off != expected_sc_off {
        return Err(format!(
            "DFlashHexagonDrafter Qwen4 lm_head_sc_off {lm_head_sc_off} != expected Q4_G32 offset {expected_sc_off}"
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct DFlashDspMemoryReport {
    pub kv_window: usize,
    pub kv_slot_cap: usize,
    pub kv_q8: bool,
    pub weight_slab_bytes: usize,
    pub kv_buf_bytes: usize,
    pub total_dsp_va_bytes: usize,
    pub total_pinned_rpcmem_bytes: usize,
    pub host_selector_bytes: usize,
    pub reused_target_lm_head_bytes: usize,
}

pub fn effective_kv_window(cfg: &DFlashConfig, override_win: Option<usize>) -> usize {
    override_win
        .or(cfg.sliding_window)
        .unwrap_or(DFLASH_DEFAULT_KV_WINDOW)
}

pub fn estimate_dflash_dsp_memory(
    cfg: &DFlashConfig,
    has_own_lm_head: bool,
    has_d2t_mask: bool,
    kv_window_override: Option<usize>,
    kv_q8: bool,
) -> Result<DFlashDspMemoryReport, String> {
    let kv_window = effective_kv_window(cfg, kv_window_override);
    let slab = DFlashSlabLayout::compute(cfg, has_own_lm_head, has_d2t_mask)?;
    let kv = DFlashKvLayout::compute(cfg, kv_window, kv_q8)?;
    let host_selector_bytes = if let Some(sel) = cfg.selector {
        let pred_bytes = q8_g32_total_bytes(cfg.vocab_size, sel.rank);
        let succ_bytes = q8_g32_total_bytes(cfg.draft_vocab_size, sel.rank);
        pred_bytes + succ_bytes
    } else {
        0
    };
    let reused_target_lm_head_bytes = if has_own_lm_head {
        0
    } else {
        q4_g32_total_bytes(cfg.vocab_size, cfg.hidden_size)
    };
    let total_dsp_va_bytes = slab.total_bytes + kv.total_bytes;
    Ok(DFlashDspMemoryReport {
        kv_window,
        kv_slot_cap: kv.kv_slot_cap,
        kv_q8,
        weight_slab_bytes: slab.total_bytes,
        kv_buf_bytes: kv.total_bytes,
        total_dsp_va_bytes,
        total_pinned_rpcmem_bytes: total_dsp_va_bytes,
        host_selector_bytes,
        reused_target_lm_head_bytes,
    })
}

pub fn fill_dflash_rope_cs(inv_freq: &[f32], pos: usize, dst: &mut [f32]) {
    let half = inv_freq.len();
    debug_assert_eq!(dst.len(), half * 2);
    let p = pos as f32;
    for i in 0..half {
        let ang = p * inv_freq[i];
        let (s, c) = ang.sin_cos();
        dst[i] = c;
        dst[half + i] = s;
    }
}

fn write_f32_slice(dst: &mut [u8], off: u32, vals: &[f32]) {
    let start = off as usize;
    let end = start + vals.len() * 4;
    for (chunk, &v) in dst[start..end].chunks_exact_mut(4).zip(vals.iter()) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

pub fn pack_dflash_weight_slab_into(
    loader: &DFlashLoader,
    mask_embed: &[f32],
    layout: &DFlashSlabLayout,
    mse_q4: bool,
    num_threads: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    if dst.len() < layout.total_bytes {
        return Err(format!(
            "DFlash weight slab buffer {} < required {}",
            dst.len(),
            layout.total_bytes
        ));
    }
    let cfg = loader.cfg();
    let hs = cfg.hidden_size;
    if mask_embed.len() != hs {
        return Err(format!(
            "DFlash mask_embed len {} != hidden_size {hs}",
            mask_embed.len()
        ));
    }
    dst[..layout.total_bytes].fill(0);

    write_f32_slice(dst, layout.mask_embed_off, mask_embed);

    let hidden_norm = loader.read_vector_f32(DFlashTensor::HiddenNorm)?;
    let final_norm = loader.read_vector_f32(DFlashTensor::Norm)?;
    write_f32_slice(dst, layout.hidden_norm_off, &hidden_norm);
    write_f32_slice(dst, layout.final_norm_off, &final_norm);

    let write_q4_striped =
        |dst: &mut [u8], qs_off: u32, sc_off: u32, tensor: DFlashTensor| -> Result<(), String> {
            let (mut bytes, rows, cols) = loader.quantize_matrix_q4_g32(tensor, mse_q4, num_threads)?;
            let q_stride = cols / 2;
            let q_bytes = rows * q_stride;
            let sc_rel = q4_g32_scales_offset(rows, cols);
            let sc_bytes = rows * (cols / 32) * 2;
            stripe_q4_g32_in_place(&mut bytes[..q_bytes], rows, cols);
            let qs_start = qs_off as usize;
            dst[qs_start..qs_start + q_bytes].copy_from_slice(&bytes[..q_bytes]);
            let sc_start = sc_off as usize;
            dst[sc_start..sc_start + sc_bytes].copy_from_slice(&bytes[sc_rel..sc_rel + sc_bytes]);
            Ok(())
        };

    write_q4_striped(dst, layout.fc_qs_off, layout.fc_sc_off, DFlashTensor::Fc)?;
    if cfg.selector.is_some() {
        write_q4_striped(
            dst,
            layout.sel_hp_qs_off,
            layout.sel_hp_sc_off,
            DFlashTensor::SelectorHiddenProj,
        )?;
    }
    if layout.draft_head_qs_off != 0 {
        write_q4_striped(
            dst,
            layout.draft_head_qs_off,
            layout.draft_head_sc_off,
            DFlashTensor::DraftLmHead,
        )?;
    }
    if layout.d2t_mask_off != 0
        && let Some(d2t) = loader.draft_to_target()
    {
        let start = layout.d2t_mask_off as usize;
        for &tid in d2t {
            let idx = tid as usize;
            if idx < cfg.vocab_size {
                dst[start + (idx >> 3)] |= 1u8 << (idx & 7);
            }
        }
    }

    for l in 0..cfg.num_hidden_layers {
        let lo = &layout.layers[l];
        write_f32_slice(dst, lo.in_ln_off, &loader.read_vector_f32(DFlashTensor::LayerInputNorm(l))?);
        write_f32_slice(dst, lo.post_ln_off, &loader.read_vector_f32(DFlashTensor::LayerPostAttnNorm(l))?);
        write_f32_slice(dst, lo.q_norm_off, &loader.read_vector_f32(DFlashTensor::LayerQNorm(l))?);
        write_f32_slice(dst, lo.k_norm_off, &loader.read_vector_f32(DFlashTensor::LayerKNorm(l))?);
        write_q4_striped(dst, lo.q_qs_off, lo.q_sc_off, DFlashTensor::LayerQProj(l))?;
        write_q4_striped(dst, lo.k_qs_off, lo.k_sc_off, DFlashTensor::LayerKProj(l))?;
        write_q4_striped(dst, lo.v_qs_off, lo.v_sc_off, DFlashTensor::LayerVProj(l))?;
        write_q4_striped(dst, lo.o_qs_off, lo.o_sc_off, DFlashTensor::LayerOProj(l))?;
        write_q4_striped(dst, lo.gate_qs_off, lo.gate_sc_off, DFlashTensor::LayerGateProj(l))?;
        write_q4_striped(dst, lo.up_qs_off, lo.up_sc_off, DFlashTensor::LayerUpProj(l))?;
        write_q4_striped(dst, lo.down_qs_off, lo.down_sc_off, DFlashTensor::LayerDownProj(l))?;
        if cfg.conv.is_some() {
            write_f32_slice(
                dst,
                lo.attn_conv_base_off,
                &loader.read_vector_f32(DFlashTensor::LayerAttnConvBase(l))?,
            );
            write_q4_striped(
                dst,
                lo.attn_conv_kp_qs_off,
                lo.attn_conv_kp_sc_off,
                DFlashTensor::LayerAttnConvProj(l),
            )?;
            write_f32_slice(
                dst,
                lo.mlp_conv_base_off,
                &loader.read_vector_f32(DFlashTensor::LayerMlpConvBase(l))?,
            );
            write_q4_striped(
                dst,
                lo.mlp_conv_kp_qs_off,
                lo.mlp_conv_kp_sc_off,
                DFlashTensor::LayerMlpConvProj(l),
            )?;
        }
    }

    Ok(())
}

pub struct DFlashHostSelector {
    pub rank: usize,
    pub top_k: usize,
    pub pred_rows: usize,
    pub succ_rows: usize,
    pred_bytes: Vec<u8>,
    succ_bytes: Vec<u8>,
    draft_to_target: Option<Vec<u32>>,
    has_own_lm_head: bool,
}

impl DFlashHostSelector {
    pub fn from_loader(loader: &DFlashLoader, num_threads: usize) -> Result<Option<Self>, String> {
        let cfg = loader.cfg();
        let Some(sel) = cfg.selector else {
            return Ok(None);
        };
        let (pred_bytes, pred_rows, pred_cols) =
            loader.quantize_matrix_q8_g32(DFlashTensor::SelectorPredCodebook, num_threads)?;
        let (succ_bytes, succ_rows, succ_cols) =
            loader.quantize_matrix_q8_g32(DFlashTensor::SelectorSuccCodebook, num_threads)?;
        if pred_cols != sel.rank || succ_cols != sel.rank {
            return Err(format!(
                "DFlash selector codebook rank mismatch: pred={pred_cols}, succ={succ_cols}, cfg={}",
                sel.rank
            ));
        }
        let draft_to_target = loader.draft_to_target().map(|s| s.to_vec());
        Ok(Some(Self {
            rank: sel.rank,
            top_k: sel.top_k,
            pred_rows,
            succ_rows,
            pred_bytes,
            succ_bytes,
            draft_to_target,
            has_own_lm_head: loader.has_draft_lm_head(),
        }))
    }

    pub fn byte_len(&self) -> usize {
        self.pred_bytes.len() + self.succ_bytes.len()
    }

    fn decode_q8_row(bytes: &[u8], rows: usize, cols: usize, row: usize, dst: &mut [f32]) -> Result<(), String> {
        if row >= rows || dst.len() != cols {
            return Err(format!(
                "DFlashHostSelector Q8 row out of bounds: row={row}/{rows}, dst={}/{cols}",
                dst.len()
            ));
        }
        let n_groups = cols / 32;
        let sc_off = q8_g32_scales_offset(rows, cols);
        let s_stride = n_groups * 2;
        let qs = &bytes[row * cols..(row + 1) * cols];
        let sc = &bytes[sc_off + row * s_stride..sc_off + (row + 1) * s_stride];
        for g in 0..n_groups {
            let s = f16_to_f32(u16::from_le_bytes([sc[g * 2], sc[g * 2 + 1]]));
            let base = g * 32;
            for j in 0..32 {
                dst[base + j] = (qs[base + j] as i8 as f32) * s;
            }
        }
        Ok(())
    }

    fn dot_q8_row(bytes: &[u8], rows: usize, cols: usize, row: usize, q: &[f32]) -> Result<f32, String> {
        if row >= rows || q.len() != cols {
            return Err(format!(
                "DFlashHostSelector Q8 dot out of bounds: row={row}/{rows}, q={}/{cols}",
                q.len()
            ));
        }
        let n_groups = cols / 32;
        let sc_off = q8_g32_scales_offset(rows, cols);
        let s_stride = n_groups * 2;
        let qs = &bytes[row * cols..(row + 1) * cols];
        let sc = &bytes[sc_off + row * s_stride..sc_off + (row + 1) * s_stride];
        let mut total = 0.0f32;
        for g in 0..n_groups {
            let s = f16_to_f32(u16::from_le_bytes([sc[g * 2], sc[g * 2 + 1]]));
            let base = g * 32;
            let mut acc = 0.0f32;
            for j in 0..32 {
                acc += q[base + j] * (qs[base + j] as i8 as f32);
            }
            total += acc * s;
        }
        Ok(total)
    }

    pub fn select_chain(
        &self,
        anchor_token: u32,
        out: &DFlashOut,
        k_keep: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        out_tokens.clear();
        out_confidence.clear();
        let n = k_keep.min(out.produced as usize);
        if n == 0 {
            return Ok(());
        }
        let top_k = self.top_k.min(self.succ_rows).min(DFLASH_SEL_TOP_K);
        let mut pred_row = vec![0.0f32; self.rank];
        let mut q_row = vec![0.0f32; self.rank];
        let mut step_scores = vec![0.0f32; top_k];

        let mut prev = anchor_token;
        for d in 0..n {
            Self::decode_q8_row(
                &self.pred_bytes,
                self.pred_rows,
                self.rank,
                prev as usize,
                &mut pred_row,
            )?;
            let hp = &out.hp[d * self.rank..(d + 1) * self.rank];
            for r in 0..self.rank {
                q_row[r] = pred_row[r] * hp[r];
            }
            let cand_off = d * DFLASH_SEL_TOP_K;
            let mut max_s = f32::NEG_INFINITY;
            for c in 0..top_k {
                let raw_id = out.top_ids[cand_off + c] as usize;
                let s = out.top_logits[cand_off + c]
                    + Self::dot_q8_row(&self.succ_bytes, self.succ_rows, self.rank, raw_id, &q_row)?;
                step_scores[c] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f64;
            for &s in &step_scores {
                sum_exp += ((s as f64) - (max_s as f64)).exp();
            }
            let lse = (max_s as f64) + sum_exp.ln();
            let mass_d = out.top_mass[d] as f64;

            let mut best_c = 0usize;
            let mut best_s = step_scores[0];
            for (c, &s) in step_scores.iter().enumerate().skip(1) {
                if s > best_s {
                    best_s = s;
                    best_c = c;
                }
            }
            let raw_best = out.top_ids[cand_off + best_c];
            let target_tok = if self.has_own_lm_head {
                self.draft_to_target
                    .as_ref()
                    .and_then(|m| m.get(raw_best as usize).copied())
                    .unwrap_or(raw_best)
            } else {
                raw_best
            };
            let logp = ((best_s as f64) - lse + mass_d) as f32;
            out_tokens.push(target_tok);
            out_confidence.push(logp.exp());
            prev = target_tok;
        }
        Ok(())
    }
}

pub fn decode_v1_chain(
    out: &DFlashOut,
    k_keep: usize,
    has_own_lm_head: bool,
    draft_to_target: Option<&[u32]>,
    out_tokens: &mut Vec<u32>,
    out_confidence: &mut Vec<f32>,
) {
    out_tokens.clear();
    out_confidence.clear();
    let n = k_keep.min(out.produced as usize);
    for d in 0..n {
        let raw_id = out.top_ids[d * DFLASH_SEL_TOP_K];
        let tok = if has_own_lm_head {
            draft_to_target
                .and_then(|m| m.get(raw_id as usize).copied())
                .unwrap_or(raw_id)
        } else {
            raw_id
        };
        out_tokens.push(tok);
        out_confidence.push(out.top_mass[d].exp());
    }
}

pub fn format_dflash_path_mask(mask: u32) -> String {
    let stage = |hmx_bit: u32, hvx_bit: u32| -> &'static str {
        match ((mask & hmx_bit) != 0, (mask & hvx_bit) != 0) {
            (true, false) => "hmx",
            (false, true) => "hvx",
            (true, true) => "mix",
            (false, false) => "-",
        }
    };
    let p = stage(DFLASH_PATH_PROJ_HMX, DFLASH_PATH_PROJ_HVX);
    let a = stage(DFLASH_PATH_ATTN_HMX, DFLASH_PATH_ATTN_HVX);
    let m = stage(DFLASH_PATH_MLP_HMX, DFLASH_PATH_MLP_HVX);
    let h = stage(DFLASH_PATH_HEAD_HMX, DFLASH_PATH_HEAD_HVX);
    let udma = if (mask & DFLASH_PATH_UDMA) != 0 { 1 } else { 0 };
    let mut s = format!("p={p},a={a},m={m},h={h},udma={udma}");
    if (mask & DFLASH_PATH_HMX_UDMA) != 0 {
        s.push_str(",hmx_udma=1");
    }
    if (mask & DFLASH_PATH_UDMA_TRIPPED) != 0 {
        s.push_str(",udma_trip=1");
    }
    s
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DFlashProfileCounters {
    pub ingest_calls: u64,
    pub ingest_tokens: u64,
    pub ingest_wall_ms: f64,
    pub ingest_dsp_ms: f64,
    pub ingest_fc_ms: f64,
    pub ingest_kv_ms: f64,
    pub draft_rounds: u64,
    pub draft_tokens: u64,
    pub draft_wall_ms: f64,
    pub draft_dsp_ms: f64,
    pub draft_proj_ms: f64,
    pub draft_attn_ms: f64,
    pub draft_mlp_ms: f64,
    pub draft_head_ms: f64,
    pub draft_selector_ms: f64,
    pub draft_conv_ms: f64,
    pub draft_conv_kp_ms: f64,
    pub draft_norm_rope_ms: f64,
    pub draft_act_pack_ms: f64,
    pub draft_mlp_gu_ms: f64,
    pub draft_mlp_down_ms: f64,
    pub draft_head_topk_ms: f64,
    pub path_mask: u32,
    pub hmx_ran: u64,
    pub hmx_fallback: u64,
}

impl DFlashProfileCounters {
    pub fn format_summary(&self) -> String {
        let r = self.draft_rounds.max(1) as f64;
        format!(
            "[dflash-hex] rounds={} toks={} path=[{}] avg_round={:.2}ms (dsp={:.2}ms: proj={:.2}ms attn={:.2}ms mlp={:.2}ms head={:.2}ms sel={:.2}ms | sub: conv={:.2}ms kp={:.2}ms nr={:.2}ms act={:.2}ms gu={:.2}ms dn={:.2}ms topk={:.2}ms) ingest={}tok/{}calls wall={:.2}ms (dsp={:.2}ms: fc={:.2}ms kv={:.2}ms) hmx={}/fb={}",
            self.draft_rounds,
            self.draft_tokens,
            format_dflash_path_mask(self.path_mask),
            self.draft_wall_ms / r,
            self.draft_dsp_ms / r,
            self.draft_proj_ms / r,
            self.draft_attn_ms / r,
            self.draft_mlp_ms / r,
            self.draft_head_ms / r,
            self.draft_selector_ms / r,
            self.draft_conv_ms / r,
            self.draft_conv_kp_ms / r,
            self.draft_norm_rope_ms / r,
            self.draft_act_pack_ms / r,
            self.draft_mlp_gu_ms / r,
            self.draft_mlp_down_ms / r,
            self.draft_head_topk_ms / r,
            self.ingest_tokens,
            self.ingest_calls,
            self.ingest_wall_ms,
            self.ingest_dsp_ms,
            self.ingest_fc_ms,
            self.ingest_kv_ms,
            self.hmx_ran,
            self.hmx_fallback,
        )
    }
}

enum DFlashHexTarget {
    Qwen35(Arc<Qwen35HexagonModel>),
    Qwen4Moe(Arc<Qwen4MoeHexagonModel>),
}

impl DFlashHexTarget {
    fn rpc(&self) -> &Arc<FastRpc> {
        match self {
            Self::Qwen35(m) => &m.rpc,
            Self::Qwen4Moe(m) => &m.rpc,
        }
    }

    fn dsp_handle(&self) -> u64 {
        match self {
            Self::Qwen35(m) => m.dsp_handle,
            Self::Qwen4Moe(m) => m.dsp_handle,
        }
    }

    fn weights(&self) -> &WeightSource {
        match self {
            Self::Qwen35(m) => &m.weights,
            Self::Qwen4Moe(m) => &m.weights,
        }
    }

    fn ensure_dsp_active(&self) -> Result<(), String> {
        match self {
            Self::Qwen35(m) => m.ensure_dsp_active(),
            Self::Qwen4Moe(m) => m.ensure_dsp_active(),
        }
    }

    fn yield_dsp(&self) {
        match self {
            Self::Qwen35(m) => m.yield_dsp(),
            Self::Qwen4Moe(m) => m.yield_dsp(),
        }
    }
}

pub struct DFlashHexagonDrafter {
    pub cfg: DFlashConfig,
    pub dsp_cfg: DFlashHexagonConfig,

    draft_dir: PathBuf,
    has_own_lm_head: bool,
    slab_layout: DFlashSlabLayout,
    kv_layout: DFlashKvLayout,
    weight_va: u32,
    kv_va: u32,
    lm_head_va: u32,
    lm_head_sc_off: u32,
    lm_head_layout: u32,

    kv_map: RpcmemMapping,
    weight_map: RpcmemMapping,
    model: Arc<DFlashHexTarget>,

    selector: Option<DFlashHostSelector>,
    draft_to_target: Option<Vec<u32>>,
    inv_freq: Vec<f32>,
    ring: DFlashRingGuard,

    anchor_embed_buf: Vec<f32>,
    call_rope_cs: Vec<f32>,
    prefers_device_prefill: bool,
    profile: bool,
    udma_trip_logged: bool,
    counters: DFlashProfileCounters,
}

// SAFETY: All RpcmemMapping pointers and DSP handles are exclusively owned or thread-safe Arc.
unsafe impl Send for DFlashHexagonDrafter {}

pub(crate) fn validate_dflash_vtcm(vtcm_bytes: u64) -> Result<(), String> {
    if !crate::hvx_stripe_enabled(vtcm_bytes) {
        let mb = vtcm_bytes as f64 / (1024.0 * 1024.0);
        return Err(format!(
            "DFlashHexagonDrafter requires striped HVX VTCM (>= 6.5 MB VTCM and AEGON_HVX_NO_STRIPE unset); got {mb:.1} MB"
        ));
    }
    Ok(())
}

impl DFlashHexagonDrafter {
    pub fn load_for_target(
        dir: impl AsRef<Path>,
        model: Arc<Qwen35HexagonModel>,
        dsp_cfg: DFlashHexagonConfig,
        num_threads: usize,
    ) -> Result<Self, String> {
        validate_dflash_vtcm(model.vtcm_bytes)?;
        let dir = dir.as_ref();
        let loader = DFlashLoader::open(dir)?;
        let cfg = loader.cfg().clone();
        cfg.validate_against_target(&model.cfg)?;

        let (lm_head_va, lm_head_sc_off, lm_head_is_striped) = if loader.has_draft_lm_head() {
            (0u32, 0u32, true)
        } else {
            model.lm_head_dsp_info_any().ok_or_else(|| {
                "DFlashHexagonDrafter requires a Q4_G32 target lm_head mapped on the Hexagon DSP"
                    .to_string()
            })?
        };
        Self::load_with_target(
            dir,
            &loader,
            Arc::new(DFlashHexTarget::Qwen35(model)),
            lm_head_va,
            lm_head_sc_off,
            lm_head_is_striped,
            dsp_cfg,
            num_threads,
        )
    }

    pub fn load_for_qwen4(
        dir: impl AsRef<Path>,
        model: Arc<Qwen4MoeHexagonModel>,
        dsp_cfg: DFlashHexagonConfig,
        num_threads: usize,
    ) -> Result<Self, String> {
        validate_dflash_vtcm(model.vtcm_bytes)?;
        let dir = dir.as_ref();
        let loader = DFlashLoader::open(dir)?;
        let cfg = loader.cfg().clone();
        cfg.validate_against_qwen4_moe(&model.cfg)?;
        let (lm_head_va, lm_head_sc_off, lm_head_is_striped) = if loader.has_draft_lm_head() {
            (0u32, 0u32, true)
        } else {
            let (va, sc_off, is_striped) = model.lm_head_dsp_info_any().ok_or_else(|| {
                "DFlashHexagonDrafter requires an unrotated, 128-byte aligned Q4_G32 Qwen4 target lm_head mapped on the Hexagon DSP"
                    .to_string()
            })?;
            validate_qwen4_lm_head(&model.weights, &model.cfg, va, sc_off)?;
            (va, sc_off, is_striped)
        };
        Self::load_with_target(
            dir,
            &loader,
            Arc::new(DFlashHexTarget::Qwen4Moe(model)),
            lm_head_va,
            lm_head_sc_off,
            lm_head_is_striped,
            dsp_cfg,
            num_threads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_with_target(
        dir: &Path,
        loader: &DFlashLoader,
        model: Arc<DFlashHexTarget>,
        lm_head_va: u32,
        lm_head_sc_off: u32,
        lm_head_is_striped: bool,
        dsp_cfg: DFlashHexagonConfig,
        num_threads: usize,
    ) -> Result<Self, String> {
        let cfg = loader.cfg().clone();
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;
        let aux_dim = cfg.aux_dim();

        if hs == 0 || hs > 4096 || !hs.is_multiple_of(256) {
            return Err(format!(
                "DFlashHexagonDrafter requires hidden_size ({hs}) in 256..=4096 and multiple of 256"
            ));
        }
        if inter == 0 || inter > 16384 || !inter.is_multiple_of(256) {
            return Err(format!(
                "DFlashHexagonDrafter requires intermediate_size ({inter}) in 256..=16384 and multiple of 256"
            ));
        }
        if aux_dim == 0 || aux_dim > 16384 || !aux_dim.is_multiple_of(256) {
            return Err(format!(
                "DFlashHexagonDrafter unsupported aux_dim={aux_dim}"
            ));
        }
        if (hd != 64 && hd != 128 && hd != 256) || q_dim > 8192 || kv_dim > 4096 {
            return Err(format!(
                "DFlashHexagonDrafter unsupported attention geometry (nh={}, nkv={}, hd={hd})",
                cfg.num_attention_heads, cfg.num_key_value_heads
            ));
        }
        if cfg.block_size < 2 || cfg.block_size > DFLASH_MAX_BLOCK {
            return Err(format!(
                "DFlashHexagonDrafter unsupported block_size={} (expected 2..={DFLASH_MAX_BLOCK})",
                cfg.block_size
            ));
        }
        if let Some(conv) = cfg.conv {
            if conv.kernel_size != 2 || conv.group_size == 0 || !hs.is_multiple_of(conv.group_size)
            {
                return Err(format!(
                    "DFlashHexagonDrafter unsupported dynamic conv config (k={}, g={})",
                    conv.kernel_size, conv.group_size
                ));
            }
            if 4 * (hs / conv.group_size) > 1024 {
                return Err("DFlashHexagonDrafter dynamic conv rows exceed 1024".into());
            }
        }
        if let Some(sel) = cfg.selector
            && (sel.rank == 0 || sel.rank > DFLASH_MAX_SEL_RANK || sel.top_k == 0 || sel.top_k > DFLASH_SEL_TOP_K)
        {
            return Err(format!(
                "DFlashHexagonDrafter unsupported selector (rank={}, top_k={})",
                sel.rank, sel.top_k
            ));
        }

        let has_own_lm_head = loader.has_draft_lm_head();
        let draft_to_target = loader.draft_to_target().map(|s| s.to_vec());
        let has_d2t_mask = draft_to_target.is_some() && !has_own_lm_head;
        let kv_window = effective_kv_window(&cfg, dsp_cfg.kv_window_override);
        let slab_layout = DFlashSlabLayout::compute(&cfg, has_own_lm_head, has_d2t_mask)?;
        let kv_layout = DFlashKvLayout::compute(&cfg, kv_window, dsp_cfg.kv_q8)?;

        let mut mask_embed = vec![0.0f32; hs];
        model.weights().lookup_row_f32(
            "token_embd.weight",
            cfg.mask_token_id as usize,
            &mut mask_embed,
        )?;

        let mut weight_map =
            RpcmemMapping::alloc_zeroed(Arc::clone(model.rpc()), slab_layout.total_bytes)?;
        pack_dflash_weight_slab_into(
            loader,
            &mask_embed,
            &slab_layout,
            dsp_cfg.mse_q4,
            num_threads,
            weight_map.as_mut_slice(),
        )?;
        model.ensure_dsp_active()?;
        let weight_va = weight_map.sync_and_map(model.dsp_handle(), "dflash_weights")?;

        let mut kv_map =
            RpcmemMapping::alloc_zeroed(Arc::clone(model.rpc()), kv_layout.total_bytes)?;
        model.ensure_dsp_active()?;
        let kv_va = kv_map.sync_and_map(model.dsp_handle(), "dflash_kv")?;

        let selector = DFlashHostSelector::from_loader(loader, num_threads)?;

        let half = hd / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / hd as f32))
            .collect();

        let lm_head_layout = if lm_head_is_striped {
            DFLASH_LM_HEAD_STRIPED
        } else {
            DFLASH_LM_HEAD_PLAIN
        };

        Ok(Self {
            cfg,
            dsp_cfg,
            draft_dir: dir.to_path_buf(),
            has_own_lm_head,
            slab_layout,
            kv_layout,
            weight_va,
            kv_va,
            lm_head_va,
            lm_head_sc_off,
            lm_head_layout,
            kv_map,
            weight_map,
            model,
            selector,
            draft_to_target,
            inv_freq,
            ring: DFlashRingGuard::new(kv_layout.kv_window, kv_layout.kv_slot_cap),
            anchor_embed_buf: vec![0.0f32; hs],
            call_rope_cs: Vec::with_capacity(DFLASH_MAX_INGEST * hd),
            prefers_device_prefill: true,
            profile: crate::dense_profile_enabled(),
            udma_trip_logged: false,
            counters: DFlashProfileCounters::default(),
        })
    }

    #[inline]
    pub fn ctx_len(&self) -> usize {
        self.ring.ctx_len()
    }

    #[inline]
    pub fn needs_reingest(&self) -> bool {
        self.ring.needs_reingest()
    }

    #[inline]
    pub fn kv_window(&self) -> usize {
        self.kv_layout.kv_window
    }

    #[inline]
    pub fn kv_slot_cap(&self) -> usize {
        self.kv_layout.kv_slot_cap
    }

    #[inline]
    pub fn max_rollback_guard(&self) -> usize {
        self.kv_layout.max_rollback_guard
    }

    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.weight_map.as_slice().len()
    }

    #[inline]
    pub fn kv_bytes(&self) -> usize {
        self.kv_map.as_slice().len()
    }

    #[inline]
    pub fn total_dsp_va_bytes(&self) -> usize {
        self.weight_bytes() + self.kv_bytes()
    }

    #[inline]
    pub fn host_selector_bytes(&self) -> usize {
        self.selector.as_ref().map_or(0, |s| s.byte_len())
    }

    #[inline]
    pub fn draft_dir(&self) -> &Path {
        &self.draft_dir
    }

    #[inline]
    pub fn set_prefers_device_prefill(&mut self, enable: bool) {
        self.prefers_device_prefill = enable;
    }

    #[inline]
    pub fn counters(&self) -> DFlashProfileCounters {
        self.counters
    }

    #[inline]
    pub fn yield_dsp(&self) {
        self.model.yield_dsp();
    }

    pub fn reset(&mut self) {
        self.ring.reset();
    }

    pub fn rollback(&mut self, new_pos: usize) {
        self.ring.rollback(new_pos);
    }

    fn build_flags(&self, return_hidden: bool) -> u32 {
        let mut flags = 0u32;
        if self.cfg.block_causal {
            flags |= DFLASH_FLAG_BLOCK_CAUSAL;
        }
        if self.cfg.conv.is_some() {
            flags |= DFLASH_FLAG_HAS_CONV;
        }
        if self.cfg.selector.is_some() {
            flags |= DFLASH_FLAG_HAS_SELECTOR;
        }
        if self.has_own_lm_head {
            flags |= DFLASH_FLAG_USE_DRAFT_HEAD;
        }
        if return_hidden {
            flags |= DFLASH_FLAG_RETURN_HIDDEN;
        }
        if self.kv_layout.kv_q8 {
            flags |= DFLASH_FLAG_KV_Q8;
        }
        if self.dsp_cfg.allow_hmx {
            flags |= DFLASH_FLAG_ALLOW_HMX;
        }
        if self.profile {
            flags |= DFLASH_FLAG_PROFILE;
        }
        if self.dsp_cfg.opt1 {
            flags |= DFLASH_FLAG_OPT1;
        }
        if self.dsp_cfg.opt2 {
            flags |= DFLASH_FLAG_OPT2;
        }
        if self.dsp_cfg.opt3 {
            flags |= DFLASH_FLAG_OPT3;
        }
        flags
    }

    fn build_desc(
        &self,
        subop: u32,
        n_tokens: usize,
        k_max: usize,
        aux_dsp_va: u32,
        return_hidden: bool,
    ) -> DFlashDesc {
        let (conv_group_size, conv_kernel_size) = self
            .cfg
            .conv
            .map(|c| (c.group_size as u32, c.kernel_size as u32))
            .unwrap_or((0, 0));
        let (sel_rank, sel_top_k) = self
            .cfg
            .selector
            .map(|s| (s.rank as u32, s.top_k as u32))
            .unwrap_or((0, 0));
        let head_vocab = if self.has_own_lm_head {
            self.cfg.draft_vocab_size as u32
        } else {
            self.cfg.vocab_size as u32
        };
        DFlashDesc {
            subop,
            flags: self.build_flags(return_hidden),
            lm_head_layout: self.lm_head_layout,
            num_layers: self.cfg.num_hidden_layers as u32,
            num_tap_layers: self.cfg.target_layer_ids.len() as u32,
            hidden_size: self.cfg.hidden_size as u32,
            intermediate_size: self.cfg.intermediate_size as u32,
            num_heads: self.cfg.num_attention_heads as u32,
            num_kv_heads: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            vocab_size: head_vocab,
            block_size: self.cfg.block_size as u32,
            conv_group_size,
            conv_kernel_size,
            sel_rank,
            sel_top_k,
            kv_window: self.kv_layout.kv_window as u32,
            kv_slot_cap: self.kv_layout.kv_slot_cap as u32,
            kv_layer_stride: self.kv_layout.kv_layer_stride,
            kv_v_off: self.kv_layout.kv_v_off,
            ctx_len: self.ring.ctx_len() as u32,
            n_tokens: n_tokens as u32,
            k_max: k_max as u32,
            rms_norm_eps: self.cfg.rms_norm_eps,
            weight_slab_va: self.weight_va,
            kv_buf_va: self.kv_va,
            lm_head_va: self.lm_head_va,
            lm_head_sc_off: self.lm_head_sc_off,
            aux_dsp_va,
            mask_embed_off: self.slab_layout.mask_embed_off,
            hidden_norm_off: self.slab_layout.hidden_norm_off,
            final_norm_off: self.slab_layout.final_norm_off,
            fc_qs_off: self.slab_layout.fc_qs_off,
            fc_sc_off: self.slab_layout.fc_sc_off,
            sel_hp_qs_off: self.slab_layout.sel_hp_qs_off,
            sel_hp_sc_off: self.slab_layout.sel_hp_sc_off,
            draft_head_qs_off: self.slab_layout.draft_head_qs_off,
            draft_head_sc_off: self.slab_layout.draft_head_sc_off,
            hmx_min_b: self.dsp_cfg.hmx_min_b,
            d2t_mask_off: self.slab_layout.d2t_mask_off,
            layers: self.slab_layout.layers,
        }
    }

    fn ingest_one_chunk(
        &mut self,
        start_pos: usize,
        count: usize,
        host_aux: Option<&[f32]>,
        aux_dsp_va: u32,
    ) -> Result<(), String> {
        self.ring.check_ready()?;
        if count == 0 {
            return Ok(());
        }
        if count > DFLASH_MAX_INGEST {
            return Err(format!(
                "DFlashHexagonDrafter ingest chunk {count} > {DFLASH_MAX_INGEST}"
            ));
        }
        if start_pos != self.ring.ctx_len() {
            return Err(format!(
                "DFlashHexagonDrafter ingest: start_pos {start_pos} != ctx_len {}",
                self.ring.ctx_len()
            ));
        }
        let aux_dim = self.cfg.aux_dim();
        if let Some(sl) = host_aux
            && sl.len() != count * aux_dim
        {
            return Err(format!(
                "DFlashHexagonDrafter ingest: aux len {} != count({count}) * aux_dim({aux_dim})",
                sl.len()
            ));
        }

        let hd = self.cfg.head_dim;
        self.call_rope_cs.resize(count * hd, 0.0);
        for i in 0..count {
            fill_dflash_rope_cs(
                &self.inv_freq,
                start_pos + i,
                &mut self.call_rope_cs[i * hd..(i + 1) * hd],
            );
        }

        let desc = self.build_desc(DFLASH_SUBOP_INGEST, count, 0, aux_dsp_va, false);
        let mut dummy_aux = 0.0f32;
        let (aux_ptr, aux_len) = match host_aux {
            Some(sl) => (sl.as_ptr() as *mut c_void, std::mem::size_of_val(sl)),
            None => (
                (&mut dummy_aux as *mut f32).cast(),
                std::mem::size_of::<f32>(),
            ),
        };
        let mut out = DFlashOut::default();
        let mut stats = [0u64; 8];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const DFlashDesc as *mut DFlashDesc).cast(),
                    n_len: std::mem::size_of::<DFlashDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: aux_ptr,
                    n_len: aux_len,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.call_rope_cs.as_ptr() as *mut c_void,
                    n_len: self.call_rope_cs.len() * std::mem::size_of::<f32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut out as *mut DFlashOut).cast(),
                    n_len: std::mem::size_of::<DFlashOut>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: stats.len() * std::mem::size_of::<u64>(),
                },
            },
        ];

        self.model.ensure_dsp_active()?;
        let t0 = Instant::now();
        self.model
            .rpc()
            .invoke(self.model.dsp_handle(), DSP_METHOD_DFLASH, 3, 2, &mut args)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        self.ring.record_ingest(out.ctx_len_after as usize);

        let dsp_ms = ticks_to_ms(stats[1]);
        let fc_ms = ticks_to_ms(stats[2]);
        let kv_ms = ticks_to_ms(stats[3]);
        self.counters.ingest_calls += 1;
        self.counters.ingest_tokens += count as u64;
        self.counters.ingest_wall_ms += wall_ms;
        self.counters.ingest_dsp_ms += dsp_ms;
        self.counters.ingest_fc_ms += fc_ms;
        self.counters.ingest_kv_ms += kv_ms;
        self.counters.hmx_ran += out.hmx_ran as u64;
        self.counters.hmx_fallback += out.hmx_fallback as u64;

        if self.profile {
            eprintln!(
                "[dflash-hex] ingest n={count} pos={start_pos}..{} dev={} wall={wall_ms:.2}ms dsp={dsp_ms:.2}ms (fc={fc_ms:.2}ms kv={kv_ms:.2}ms) hmx={}/fb={}",
                self.ring.ctx_len(),
                aux_dsp_va != 0,
                out.hmx_ran,
                out.hmx_fallback,
            );
        }
        Ok(())
    }

    pub fn ingest_aux_context(
        &mut self,
        start_pos: usize,
        count: usize,
        aux_f32: &[f32],
    ) -> Result<(), String> {
        let aux_dim = self.cfg.aux_dim();
        if aux_f32.len() != count * aux_dim {
            return Err(format!(
                "DFlashHexagonDrafter ingest: aux len {} != count({count}) * aux_dim({aux_dim})",
                aux_f32.len()
            ));
        }
        let mut done = 0usize;
        while done < count {
            let chunk = (count - done).min(DFLASH_MAX_INGEST);
            let slice = &aux_f32[done * aux_dim..(done + chunk) * aux_dim];
            self.ingest_one_chunk(start_pos + done, chunk, Some(slice), 0)?;
            done += chunk;
        }
        Ok(())
    }

    pub fn ingest_aux_device(
        &mut self,
        start_pos: usize,
        count: usize,
        aux_dsp_va: u64,
    ) -> Result<(), String> {
        let row_bytes = (self.cfg.aux_dim() * std::mem::size_of::<f32>()) as u64;
        let mut done = 0usize;
        while done < count {
            let chunk = (count - done).min(DFLASH_MAX_INGEST);
            let va = aux_dsp_va
                .checked_add((done as u64) * row_bytes)
                .ok_or("DFlash aux_dsp_va overflow")?;
            let va32 = u32::try_from(va)
                .map_err(|_| format!("DFlash aux_dsp_va {va:#x} out of 32-bit DSP range"))?;
            if va32 == 0 {
                return Err("DFlash aux_dsp_va is null".into());
            }
            self.ingest_one_chunk(start_pos + done, chunk, None, va32)?;
            done += chunk;
        }
        Ok(())
    }

    pub fn draft(
        &mut self,
        anchor_token: u32,
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        out_tokens.clear();
        out_confidence.clear();
        self.ring.check_ready()?;
        let n_pred = self.cfg.max_draft_tokens().min(DFLASH_MAX_DRAFT);
        let k_keep = k_max.min(n_pred);
        if k_keep == 0 {
            return Ok(());
        }
        let run_b = if self.cfg.block_causal {
            1 + k_keep
        } else {
            self.cfg.block_size
        };

        self.model.weights().lookup_row_f32(
            "token_embd.weight",
            anchor_token as usize,
            &mut self.anchor_embed_buf,
        )?;
        let hd = self.cfg.head_dim;
        self.call_rope_cs.resize(run_b * hd, 0.0);
        for t in 0..run_b {
            fill_dflash_rope_cs(
                &self.inv_freq,
                self.ring.ctx_len() + t,
                &mut self.call_rope_cs[t * hd..(t + 1) * hd],
            );
        }

        let desc = self.build_desc(DFLASH_SUBOP_DRAFT, 0, k_keep, 0, false);
        let mut out = DFlashOut::default();
        let mut stats = [0u64; DFLASH_STATS_LEN];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const DFlashDesc as *mut DFlashDesc).cast(),
                    n_len: std::mem::size_of::<DFlashDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.anchor_embed_buf.as_ptr() as *mut c_void,
                    n_len: self.anchor_embed_buf.len() * std::mem::size_of::<f32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.call_rope_cs.as_ptr() as *mut c_void,
                    n_len: self.call_rope_cs.len() * std::mem::size_of::<f32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut out as *mut DFlashOut).cast(),
                    n_len: std::mem::size_of::<DFlashOut>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: stats.len() * std::mem::size_of::<u64>(),
                },
            },
        ];

        self.model.ensure_dsp_active()?;
        let t0 = Instant::now();
        self.model
            .rpc()
            .invoke(self.model.dsp_handle(), DSP_METHOD_DFLASH, 3, 2, &mut args)?;
        self.ring.record_draft(run_b);

        let ts0 = Instant::now();
        if let Some(ref sel) = self.selector {
            sel.select_chain(anchor_token, &out, k_keep, out_tokens, out_confidence)?;
        } else {
            decode_v1_chain(
                &out,
                k_keep,
                self.has_own_lm_head,
                self.draft_to_target.as_deref(),
                out_tokens,
                out_confidence,
            );
        }
        let sel_ms = ts0.elapsed().as_secs_f64() * 1000.0;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let dsp_ms = ticks_to_ms(stats[1]);
        let proj_ms = ticks_to_ms(stats[2]);
        let attn_ms = ticks_to_ms(stats[3]);
        let mlp_ms = ticks_to_ms(stats[4]);
        let head_ms = ticks_to_ms(stats[5]);
        let conv_ms = ticks_to_ms(stats[8]);
        let conv_kp_ms = ticks_to_ms(stats[9]);
        let norm_rope_ms = ticks_to_ms(stats[10]);
        let act_pack_ms = ticks_to_ms(stats[11]);
        let mlp_gu_ms = ticks_to_ms(stats[12]);
        let mlp_down_ms = ticks_to_ms(stats[13]);
        let head_topk_ms = ticks_to_ms(stats[14]);
        let path_mask = stats[15] as u32;
        if (path_mask & DFLASH_PATH_UDMA_TRIPPED) != 0 && !self.udma_trip_logged {
            self.udma_trip_logged = true;
            eprintln!(
                "[dflash-hex] WARNING: HMX UDMA staging hit a timeout or DM error and set g_udma_disabled=1; UDMA is now disabled for both DFlash and the target model for the rest of this process"
            );
        }

        self.counters.draft_rounds += 1;
        self.counters.draft_tokens += out_tokens.len() as u64;
        self.counters.draft_wall_ms += wall_ms;
        self.counters.draft_dsp_ms += dsp_ms;
        self.counters.draft_proj_ms += proj_ms;
        self.counters.draft_attn_ms += attn_ms;
        self.counters.draft_mlp_ms += mlp_ms;
        self.counters.draft_head_ms += head_ms;
        self.counters.draft_selector_ms += sel_ms;
        self.counters.draft_conv_ms += conv_ms;
        self.counters.draft_conv_kp_ms += conv_kp_ms;
        self.counters.draft_norm_rope_ms += norm_rope_ms;
        self.counters.draft_act_pack_ms += act_pack_ms;
        self.counters.draft_mlp_gu_ms += mlp_gu_ms;
        self.counters.draft_mlp_down_ms += mlp_down_ms;
        self.counters.draft_head_topk_ms += head_topk_ms;
        self.counters.path_mask |= path_mask;
        self.counters.hmx_ran += out.hmx_ran as u64;
        self.counters.hmx_fallback += out.hmx_fallback as u64;

        if self.profile {
            eprintln!(
                "[dflash-hex] draft k={}/{run_b} ctx={} path=[{}] min_b={} opt={}{}{} wall={wall_ms:.2}ms dsp={dsp_ms:.2}ms (proj={proj_ms:.2}ms attn={attn_ms:.2}ms mlp={mlp_ms:.2}ms head={head_ms:.2}ms sel={sel_ms:.2}ms | sub: conv={conv_ms:.2}ms kp={conv_kp_ms:.2}ms nr={norm_rope_ms:.2}ms act={act_pack_ms:.2}ms gu={mlp_gu_ms:.2}ms dn={mlp_down_ms:.2}ms topk={head_topk_ms:.2}ms) hmx={}/fb={}",
                out_tokens.len(),
                self.ring.ctx_len(),
                format_dflash_path_mask(path_mask),
                self.dsp_cfg.hmx_min_b,
                u8::from(self.dsp_cfg.opt1),
                u8::from(self.dsp_cfg.opt2),
                u8::from(self.dsp_cfg.opt3),
                out.hmx_ran,
                out.hmx_fallback,
            );
        }
        Ok(())
    }
}

impl Drop for DFlashHexagonDrafter {
    fn drop(&mut self) {
        if self.profile && (self.counters.draft_rounds > 0 || self.counters.ingest_calls > 0) {
            eprintln!("{}", self.counters.format_summary());
        }
    }
}

impl AuxHiddenSink for DFlashHexagonDrafter {
    fn prefers_device_buffer(&self) -> bool {
        self.prefers_device_prefill
    }

    fn on_aux_chunk(
        &mut self,
        start_pos: usize,
        count: usize,
        chunk: AuxHiddenChunk<'_>,
    ) -> Result<(), String> {
        match chunk {
            AuxHiddenChunk::DeviceBuffer {
                handle,
                byte_offset,
                dtype,
            } => {
                if dtype != AuxHiddenDtype::F32 {
                    return Err(format!(
                        "DFlashHexagonDrafter expects AuxHiddenDtype::F32, got {dtype:?}"
                    ));
                }
                let va = handle
                    .checked_add(byte_offset)
                    .ok_or("DFlash aux_dsp_va overflow")?;
                self.ingest_aux_device(start_pos, count, va)
            }
            AuxHiddenChunk::HostF32(sl) => self.ingest_aux_context(start_pos, count, sl),
        }
    }

    fn rollback(&mut self, pos: usize) {
        DFlashHexagonDrafter::rollback(self, pos);
    }
}

#[cfg(test)]
mod vtcm_tests {
    use super::*;

    #[test]
    fn validate_dflash_vtcm_rejects_4mb_and_accepts_8mb() {
        let err = validate_dflash_vtcm(4 * 1024 * 1024).unwrap_err();
        assert!(err.contains("DFlashHexagonDrafter") && err.contains("4.0 MB"), "{err}");
        assert!(validate_dflash_vtcm(crate::VTCM_STRIPE_END_BYTES - 1).is_err());
        if crate::hvx_stripe_enabled(8 * 1024 * 1024) {
            assert!(validate_dflash_vtcm(8 * 1024 * 1024).is_ok());
        }
    }
}
