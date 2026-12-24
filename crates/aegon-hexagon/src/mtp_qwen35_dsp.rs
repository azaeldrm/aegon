//! Hexagon v75 NPU Qwen3.5 MTP drafter (`Qwen3_5MultiTokenPredictor`).
//!
//! Architecture: one full-attention decoder layer with its own Zero-Shuffle FP16 (`Vhf`) KV cache
//! in Hexagon rpcmem, taking `fc(concat(rmsnorm(embed(tok)), rmsnorm(hidden)))`, followed by the
//! target's statically mapped `lm_head_dsp_va` on prefix rows `0..shortlist_n` plus optional
//! gathered `extra_ids` seen in the prompt and output.
//!
//! All `k` draft steps — plus any deferred committed `(token, hidden)` pairs from the previous
//! verify round — execute inside ONE FastRPC call (Method 31, `MTP_SUBOP_QWEN35_DRAFT`), reusing
//! the target's mapped `lm_head_dsp_va` for both token embeddings and shortlist scoring (zero copy).

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::Qwen35Config;
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::handoff::{KvFormat, kv_q8_scale_offset};
use aegon_core::mtp::{MtpDrafter, MtpQuantFormat};
use aegon_core::mtp_weights::{SafetensorsFile, q8_g32_scales_offset, q8_g32_total_bytes};
use aegon_core::quant::{f16_to_f32, q4_g32_scales_offset, q4_g32_total_bytes};
use aegon_cpu::mtp_qwen35::{FastQwen35MtpDrafter, Qwen35MtpConfig};

use crate::fastrpc::{FastRpc, RemoteArg, RemoteBuf};
use crate::qwen35_dsp::{Qwen35HexagonModel, vhf_unpack_le_bytes_to_f16_row};
use crate::{
    MAT_DTYPE_Q4_G32, dequantize_q8g32_row_to_f32, elapsed_ms, hex_kv_format_to_dsp_u32,
    hex_kv_max_ctx_cap, hex_kv_tensor_bytes, ticks_to_ms,
};

const DSP_METHOD_MTP: u32 = 31;
const MTP_SUBOP_QWEN35_COMMIT: u32 = 1;
const MTP_SUBOP_QWEN35_DRAFT: u32 = 2;
const MAT_DTYPE_Q8_G32: u32 = 4;
pub const MTP_LM_HEAD_LAYOUT_PLAIN: u32 = 0;
pub const MTP_LM_HEAD_LAYOUT_STRIPED: u32 = 1;

pub const MTP_MAX_DRAFT_K: usize = 16;
pub const MTP_MAX_EXTRA_SHORTLIST: usize = 2048;

/// Runtime configuration for [`Qwen35MtpDspDrafter`] (quantization, shortlist size, extra set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen35MtpDspConfig {
    pub quant_fmt: MtpQuantFormat,
    pub shortlist_n: usize,
    pub use_extra_shortlist: bool,
}

impl Qwen35MtpDspConfig {
    pub const DEFAULT_SHORTLIST_N: usize = 65_536;
    pub const DEFAULT_USE_EXTRA: bool = true;

    /// Default configuration by target hidden size:
    /// - 4B (`hidden_size > 2048`): `Q4_G32 + 64K + extra` (~65 MiB weights, runs on Hexagon NPU).
    /// - 2B (`hidden_size <= 2048`): `Q8_G32 + 64K + extra` (reserved for future Q8 HVX path).
    pub fn default_for_hidden(hidden_size: usize) -> Self {
        let quant_fmt = if hidden_size > 2048 {
            MtpQuantFormat::Q4G32
        } else {
            MtpQuantFormat::Q8G32
        };
        Self {
            quant_fmt,
            shortlist_n: Self::DEFAULT_SHORTLIST_N,
            use_extra_shortlist: Self::DEFAULT_USE_EXTRA,
        }
    }

    /// Parse overrides from `AEGON_MTP_QWEN_QUANT` (`q4|q8|q4_mse`),
    /// `AEGON_MTP_SHORTLIST` (positive integer rows), and `AEGON_MTP_EXTRA_HEAD` (`0|1`),
    /// starting from [`Self::default_for_hidden`].
    pub fn from_env_for_hidden(hidden_size: usize) -> Result<Self, String> {
        let mut cfg = Self::default_for_hidden(hidden_size);
        if let Ok(v) = std::env::var("AEGON_MTP_QWEN_QUANT") {
            let s = v.trim().to_ascii_lowercase();
            if !s.is_empty() {
                cfg.quant_fmt = match s.as_str() {
                    "q8" | "q8_g32" => MtpQuantFormat::Q8G32,
                    "q4" | "q4_g32" => MtpQuantFormat::Q4G32,
                    "q4_mse" | "q4_g32_mse" => MtpQuantFormat::Q4G32Mse,
                    other => {
                        return Err(format!(
                            "invalid AEGON_MTP_QWEN_QUANT='{other}' (expected 'q4', 'q8', or 'q4_mse')"
                        ));
                    }
                };
            }
        }
        if let Ok(v) = std::env::var("AEGON_MTP_SHORTLIST") {
            let s = v.trim();
            if !s.is_empty() {
                let n: usize = s.parse().map_err(|_| {
                    format!("invalid AEGON_MTP_SHORTLIST='{s}' (expected positive integer)")
                })?;
                if n == 0 {
                    return Err("AEGON_MTP_SHORTLIST must be > 0".into());
                }
                cfg.shortlist_n = n;
            }
        }
        if let Ok(v) = std::env::var("AEGON_MTP_EXTRA_HEAD") {
            let s = v.trim().to_ascii_lowercase();
            if !s.is_empty() {
                cfg.use_extra_shortlist = match s.as_str() {
                    "1" | "true" | "yes" | "on" => true,
                    "0" | "false" | "no" | "off" => false,
                    other => {
                        return Err(format!(
                            "invalid AEGON_MTP_EXTRA_HEAD='{other}' (expected '0' or '1')"
                        ));
                    }
                };
            }
        }
        Ok(cfg)
    }

    /// True if this quantization format is supported on the Hexagon NPU.
    #[inline]
    pub fn is_supported_on_dsp(&self) -> bool {
        matches!(
            self.quant_fmt,
            MtpQuantFormat::Q4G32 | MtpQuantFormat::Q4G32Mse | MtpQuantFormat::Q8G32
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MtpQwen35Desc {
    pub subop: u32,
    pub mat_dtype: u32,
    pub lm_head_dtype: u32,
    pub lm_head_layout: u32,

    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub vocab_size: u32,
    pub shortlist_n: u32,

    pub kv_capacity: u32,
    pub kv_len0: u32,
    pub n_commit: u32,
    pub k_max: u32,

    pub n_extra: u32,
    pub last_token: u32,
    pub rms_norm_eps: f32,
    pub conf_threshold: f32,

    pub weight_slab_va: u32,
    pub kv_buf_va: u32,
    pub kv_v_off: u32,
    pub lm_head_va: u32,
    pub lm_head_sc_off: u32,
    pub kv_format: u32,

    pub pre_fc_norm_e_off: u32,
    pub pre_fc_norm_h_off: u32,
    pub input_ln_off: u32,
    pub q_norm_off: u32,
    pub k_norm_off: u32,
    pub post_attn_ln_off: u32,
    pub final_norm_off: u32,
    pub reserved1: u32,

    pub fc_qs_off: u32,
    pub fc_sc_off: u32,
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
}

const _: () = assert!(std::mem::size_of::<MtpQwen35Desc>() == 200);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MtpDraftOut {
    produced: u32,
    kv_len_after_commit: u32,
    tokens: [u32; MTP_MAX_DRAFT_K],
    probs: [f32; MTP_MAX_DRAFT_K],
}

impl Default for MtpDraftOut {
    fn default() -> Self {
        Self {
            produced: 0,
            kv_len_after_commit: 0,
            tokens: [0u32; MTP_MAX_DRAFT_K],
            probs: [0.0f32; MTP_MAX_DRAFT_K],
        }
    }
}

const _: () = assert!(std::mem::size_of::<MtpDraftOut>() == 136);

/// Byte offsets of all 7 norms and 8 linear matrices inside the MTP weight slab.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpSlabLayout {
    pub total_bytes: usize,
    pub pre_fc_norm_e_off: u32,
    pub pre_fc_norm_h_off: u32,
    pub input_ln_off: u32,
    pub q_norm_off: u32,
    pub k_norm_off: u32,
    pub post_attn_ln_off: u32,
    pub final_norm_off: u32,
    pub fc_qs_off: u32,
    pub fc_sc_off: u32,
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
}

impl MtpSlabLayout {
    #[doc(hidden)]
    pub fn compute(cfg: &Qwen35MtpConfig, fmt: MtpQuantFormat) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;

        let mut cursor = 0u64;
        let alloc_f32 = |cur: &mut u64, n: usize| -> Result<u32, String> {
            *cur = align_up(*cur, DATA_ALIGN);
            let off = u32::try_from(*cur).map_err(|_| "MTP weight slab overflow (>4 GiB)")?;
            *cur += (n * 4) as u64;
            Ok(off)
        };
        let alloc_mat = |cur: &mut u64, rows: usize, cols: usize| -> Result<(u32, u32), String> {
            *cur = align_up(*cur, DATA_ALIGN);
            let qs_off = u32::try_from(*cur).map_err(|_| "MTP weight slab overflow (>4 GiB)")?;
            let (sc_rel, total) = match fmt {
                MtpQuantFormat::Q4G32 | MtpQuantFormat::Q4G32Mse => {
                    (q4_g32_scales_offset(rows, cols), q4_g32_total_bytes(rows, cols))
                }
                MtpQuantFormat::Q8G32 => {
                    (q8_g32_scales_offset(rows, cols), q8_g32_total_bytes(rows, cols))
                }
            };
            let sc_off = u32::try_from(*cur + sc_rel as u64)
                .map_err(|_| "MTP weight slab overflow (>4 GiB)")?;
            *cur += total as u64;
            Ok((qs_off, sc_off))
        };

        let pre_fc_norm_e_off = alloc_f32(&mut cursor, h)?;
        let pre_fc_norm_h_off = alloc_f32(&mut cursor, h)?;
        let input_ln_off = alloc_f32(&mut cursor, h)?;
        let q_norm_off = alloc_f32(&mut cursor, hd)?;
        let k_norm_off = alloc_f32(&mut cursor, hd)?;
        let post_attn_ln_off = alloc_f32(&mut cursor, h)?;
        let final_norm_off = alloc_f32(&mut cursor, h)?;

        let (fc_qs_off, fc_sc_off) = alloc_mat(&mut cursor, h, 2 * h)?;
        let (q_qs_off, q_sc_off) = alloc_mat(&mut cursor, q_dim * 2, h)?;
        let (k_qs_off, k_sc_off) = alloc_mat(&mut cursor, kv_dim, h)?;
        let (v_qs_off, v_sc_off) = alloc_mat(&mut cursor, kv_dim, h)?;
        let (o_qs_off, o_sc_off) = alloc_mat(&mut cursor, h, q_dim)?;
        let (gate_qs_off, gate_sc_off) = alloc_mat(&mut cursor, inter, h)?;
        let (up_qs_off, up_sc_off) = alloc_mat(&mut cursor, inter, h)?;
        let (down_qs_off, down_sc_off) = alloc_mat(&mut cursor, h, inter)?;

        let total_bytes = align_up(cursor, 4096) as usize;
        Ok(Self {
            total_bytes,
            pre_fc_norm_e_off,
            pre_fc_norm_h_off,
            input_ln_off,
            q_norm_off,
            k_norm_off,
            post_attn_ln_off,
            final_norm_off,
            fc_qs_off,
            fc_sc_off,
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
        })
    }
}

/// RAII wrapper for an rpcmem buffer statically mapped into 32-bit Hexagon DSP VA.
/// Guarantees cleanup on any failure path during load as well as on drop/replacement.
pub(crate) struct RpcmemMapping {
    rpc: Arc<FastRpc>,
    ptr: *mut u8,
    size: usize,
    dsp_va: u64,
}

unsafe impl Send for RpcmemMapping {}

impl RpcmemMapping {
    pub(crate) fn alloc_zeroed(rpc: Arc<FastRpc>, size: usize) -> Result<Self, String> {
        let alloc_sz = align_up(size.max(4096) as u64, 4096) as usize;
        let ptr = rpc.alloc_rpcmem(alloc_sz)?;
        unsafe { std::ptr::write_bytes(ptr, 0, alloc_sz) };
        Ok(Self {
            rpc,
            ptr,
            size: alloc_sz,
            dsp_va: 0,
        })
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }

    /// Flush CPU writes via Method 6 `(in=1, out=0)` and map statically into 32-bit DSP VA.
    pub(crate) fn sync_and_map(&mut self, dsp_handle: u64, label: &str) -> Result<u32, String> {
        let fd = self
            .rpc
            .to_fd(self.ptr)
            .map_err(|e| format!("{label}: rpcmem_to_fd failed: {e}"))?;
        let mut sync_args = [RemoteArg {
            buf: RemoteBuf {
                pv: self.ptr.cast(),
                n_len: self.size,
            },
        }];
        self.rpc
            .invoke(dsp_handle, 6, 1, 0, &mut sync_args)
            .map_err(|e| format!("{label}: Method 6 CPU->DSP sync failed: {e}"))?;
        let rva = self
            .rpc
            .map_static(fd, self.ptr as u64, self.size)
            .map_err(|e| format!("{label}: remote_mem_map failed: {e}"))?;
        if rva == 0 || rva.saturating_add(self.size as u64) > u32::MAX as u64 {
            if rva != 0 {
                self.rpc.unmap_static(rva, self.size);
            }
            return Err(format!(
                "{label}: DSP VA 0x{rva:x} + {} exceeds 32-bit DSP VA space",
                self.size
            ));
        }
        self.dsp_va = rva;
        Ok(rva as u32)
    }
}

impl Drop for RpcmemMapping {
    fn drop(&mut self) {
        if self.dsp_va != 0 {
            self.rpc.unmap_static(self.dsp_va, self.size);
            self.dsp_va = 0;
        }
        if !self.ptr.is_null() {
            self.rpc.free_rpcmem(self.ptr);
            self.ptr = std::ptr::null_mut();
        }
    }
}

fn read_zero_centered_norm_ref(
    st: &SafetensorsFile,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let mut w = st.read_f32_checked_ref(name, &[expected_len])?;
    for v in &mut w {
        *v += 1.0;
    }
    Ok(w)
}

fn write_f32_at(slab: &mut [u8], off: u32, vals: &[f32]) {
    let dst = &mut slab[off as usize..off as usize + vals.len() * 4];
    unsafe {
        std::ptr::copy_nonoverlapping(vals.as_ptr() as *const u8, dst.as_mut_ptr(), vals.len() * 4);
    }
}

#[doc(hidden)]
pub fn pack_mtp_weight_slab_into(
    st: &SafetensorsFile,
    cfg: &Qwen35MtpConfig,
    fmt: MtpQuantFormat,
    layout: &MtpSlabLayout,
    num_threads: usize,
    slab: &mut [u8],
) -> Result<(), String> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let hd = cfg.head_dim;
    let q_dim = cfg.num_attention_heads * hd;
    let kv_dim = cfg.num_key_value_heads * hd;
    let n_thr = num_threads.max(1);

    if slab.len() < layout.total_bytes {
        return Err(format!(
            "MTP weight slab buffer too small ({} < {})",
            slab.len(),
            layout.total_bytes
        ));
    }

    write_f32_at(
        slab,
        layout.pre_fc_norm_e_off,
        &read_zero_centered_norm_ref(st, "mtp.pre_fc_norm_embedding.weight", h)?,
    );
    write_f32_at(
        slab,
        layout.pre_fc_norm_h_off,
        &read_zero_centered_norm_ref(st, "mtp.pre_fc_norm_hidden.weight", h)?,
    );
    write_f32_at(
        slab,
        layout.input_ln_off,
        &read_zero_centered_norm_ref(st, "mtp.layers.0.input_layernorm.weight", h)?,
    );
    write_f32_at(
        slab,
        layout.q_norm_off,
        &read_zero_centered_norm_ref(st, "mtp.layers.0.self_attn.q_norm.weight", hd)?,
    );
    write_f32_at(
        slab,
        layout.k_norm_off,
        &read_zero_centered_norm_ref(st, "mtp.layers.0.self_attn.k_norm.weight", hd)?,
    );
    write_f32_at(
        slab,
        layout.post_attn_ln_off,
        &read_zero_centered_norm_ref(st, "mtp.layers.0.post_attention_layernorm.weight", h)?,
    );
    write_f32_at(
        slab,
        layout.final_norm_off,
        &read_zero_centered_norm_ref(st, "mtp.norm.weight", h)?,
    );

    let write_mat = |slab: &mut [u8], name: &str, rows: usize, cols: usize, qs_off: u32| -> Result<(), String> {
        let bytes = match fmt {
            MtpQuantFormat::Q4G32 => st.quantize_tensor_q4_g32(name, rows, cols, false, n_thr)?,
            MtpQuantFormat::Q4G32Mse => st.quantize_tensor_q4_g32(name, rows, cols, true, n_thr)?,
            MtpQuantFormat::Q8G32 => st.quantize_tensor_q8_g32(name, rows, cols, n_thr)?,
        };
        let dst = &mut slab[qs_off as usize..qs_off as usize + bytes.len()];
        dst.copy_from_slice(&bytes);
        Ok(())
    };

    write_mat(slab, "mtp.fc.weight", h, 2 * h, layout.fc_qs_off)?;
    write_mat(slab, "mtp.layers.0.self_attn.q_proj.weight", q_dim * 2, h, layout.q_qs_off)?;
    write_mat(slab, "mtp.layers.0.self_attn.k_proj.weight", kv_dim, h, layout.k_qs_off)?;
    write_mat(slab, "mtp.layers.0.self_attn.v_proj.weight", kv_dim, h, layout.v_qs_off)?;
    write_mat(slab, "mtp.layers.0.self_attn.o_proj.weight", h, q_dim, layout.o_qs_off)?;
    write_mat(slab, "mtp.layers.0.mlp.gate_proj.weight", inter, h, layout.gate_qs_off)?;
    write_mat(slab, "mtp.layers.0.mlp.up_proj.weight", inter, h, layout.up_qs_off)?;
    write_mat(slab, "mtp.layers.0.mlp.down_proj.weight", h, inter, layout.down_qs_off)?;
    Ok(())
}

/// Fill one step's 128-float `[cos[0..64], sin[0..64]]` RoPE table for Qwen3.5 MTP partial RoPE.
#[doc(hidden)]
#[inline]
pub fn fill_mtp_rope_cs(inv_freq: &[f32], rope_pos: usize, dst: &mut [f32]) {
    debug_assert!(dst.len() >= 128 && inv_freq.len() <= 64);
    let pos_f = rope_pos as f32;
    let half = inv_freq.len();
    for i in 0..half {
        let ang = pos_f * inv_freq[i];
        dst[i] = ang.cos();
        dst[64 + i] = ang.sin();
    }
    for i in half..64 {
        dst[i] = 1.0;
        dst[64 + i] = 0.0;
    }
}

/// Hexagon v75 NPU implementation of Qwen3.5's single-layer MTP drafter.
///
/// Field drop order matters: `kv_map` and `weight_map` are declared *before* `model` so both
/// rpcmem static mappings are unmapped and freed while `model.dsp_handle` is still open.
pub struct Qwen35MtpDspDrafter {
    pub cfg: Qwen35MtpConfig,
    pub quant_fmt: MtpQuantFormat,
    pub shortlist_n: usize,
    pub use_extra_shortlist: bool,
    pub confidence_threshold: f32,
    pub max_ctx: usize,
    kv_format: KvFormat,

    draft_dir: Option<PathBuf>,
    layout: MtpSlabLayout,
    weight_va: u32,
    kv_va: u32,
    kv_v_off: u32,
    lm_head_va: u32,
    lm_head_sc_off: u32,
    lm_head_layout: u32,

    // Dropped before `model` so unmap_static/free_rpcmem run while dsp_handle is valid.
    kv_map: RpcmemMapping,
    weight_map: RpcmemMapping,
    model: Arc<Qwen35HexagonModel>,

    inv_freq: Vec<f32>,
    dsp_kv_len: usize,
    rope_offset: usize,

    // Deferred commit queue (batched directly into the next Method 31 DRAFT call)
    pending_tokens: Vec<u32>,
    pending_hiddens: Vec<f32>,

    // Dynamic extra shortlist token IDs >= shortlist_n seen in prompt/output
    extra_ids: Vec<u32>,

    // Reusable host staging buffers (zero per-step allocation)
    call_hiddens: Vec<f32>,
    call_rope_cs: Vec<f32>,
    profile: bool,
}

unsafe impl Send for Qwen35MtpDspDrafter {}

impl Qwen35MtpDspDrafter {
    /// Load and validate a Hexagon NPU Qwen3.5 MTP drafter attached to a target [`Qwen35HexagonModel`].
    /// Reuses the target's mapped `lm_head_dsp_va` with zero copy.
    pub fn load_for_target(
        dir: impl AsRef<Path>,
        model: Arc<Qwen35HexagonModel>,
        dsp_cfg: Qwen35MtpDspConfig,
        max_ctx: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        if !dsp_cfg.is_supported_on_dsp() {
            return Err(format!(
                "Qwen35MtpDspDrafter does not support {:?} weights on Hexagon NPU yet (requires Q4_G32)",
                dsp_cfg.quant_fmt
            ));
        }
        let (lm_head_va, lm_head_sc_off) = model.lm_head_dsp_info().ok_or_else(|| {
            "Qwen35MtpDspDrafter requires a tied Q4_G32 target lm_head mapped on the Hexagon DSP"
                .to_string()
        })?;
        let lm_head_layout = if model.lm_head_striped() {
            MTP_LM_HEAD_LAYOUT_STRIPED
        } else {
            MTP_LM_HEAD_LAYOUT_PLAIN
        };

        let cfg = Qwen35MtpConfig::from_file(dir.join("config.json"))?;
        Self::validate_against_target(&cfg, &model.cfg)?;

        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;

        if h == 0 || h > 4096 || h % 256 != 0 {
            return Err(format!(
                "Qwen35MtpDspDrafter requires hidden_size ({h}) in 256..=4096 and multiple of 256"
            ));
        }
        if inter == 0 || inter > 16384 || inter % 256 != 0 {
            return Err(format!(
                "Qwen35MtpDspDrafter requires intermediate_size ({inter}) in 256..=16384 and multiple of 256"
            ));
        }
        if hd < 64 || hd % 64 != 0 || q_dim > 8192 || kv_dim > 4096 {
            return Err(format!(
                "Qwen35MtpDspDrafter unsupported attention geometry (n_heads={n_heads}, n_kv={n_kv}, hd={hd})"
            ));
        }
        if cfg.rotary_dim == 0 || cfg.rotary_dim > 128 || cfg.rotary_dim % 2 != 0 {
            return Err(format!(
                "Qwen35MtpDspDrafter unsupported rotary_dim ({})",
                cfg.rotary_dim
            ));
        }
        let kv_format = model.kv_format();
        let max_supported_ctx = hex_kv_max_ctx_cap(kv_format);
        if max_ctx == 0 || max_ctx > max_supported_ctx {
            return Err(format!(
                "Qwen35MtpDspDrafter requires max_ctx ({max_ctx}) in 1..={max_supported_ctx} for {kv_format:?}"
            ));
        }

        let eff_shortlist = dsp_cfg.shortlist_n.min(cfg.vocab_size).max(1);
        if eff_shortlist > 1_000_000 {
            return Err(format!(
                "Qwen35MtpDspDrafter shortlist_n ({eff_shortlist}) exceeds DSP scratch capacity"
            ));
        }

        let st = SafetensorsFile::open(dir.join("mtp.safetensors"))?;
        let layout = MtpSlabLayout::compute(&cfg, dsp_cfg.quant_fmt)?;

        // 1. Allocate & populate weight slab directly in rpcmem (RAII frees on any error).
        let mut weight_map = RpcmemMapping::alloc_zeroed(Arc::clone(&model.rpc), layout.total_bytes)?;
        pack_mtp_weight_slab_into(
            &st,
            &cfg,
            dsp_cfg.quant_fmt,
            &layout,
            num_threads,
            weight_map.as_mut_slice(),
        )?;
        let weight_va = weight_map.sync_and_map(model.dsp_handle, "mtp_qwen35_weights")?;

        // 2. Allocate & map MTP's own KV cache ([n_kv, max_ctx, hd] x 2 in model's KV format).
        let kv_half_bytes = align_up(
            hex_kv_tensor_bytes(kv_format, false, n_kv, max_ctx, hd) as u64,
            DATA_ALIGN,
        ) as usize;
        let kv_total_bytes = align_up((kv_half_bytes * 2) as u64, 4096) as usize;
        let mut kv_map = RpcmemMapping::alloc_zeroed(Arc::clone(&model.rpc), kv_total_bytes)?;
        let kv_va = kv_map.sync_and_map(model.dsp_handle, "mtp_qwen35_kv")?;

        let half_r = cfg.rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half_r)
            .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
            .collect();

        Ok(Self {
            cfg,
            quant_fmt: dsp_cfg.quant_fmt,
            shortlist_n: eff_shortlist,
            use_extra_shortlist: dsp_cfg.use_extra_shortlist,
            confidence_threshold: 0.0,
            max_ctx,
            kv_format,
            draft_dir: Some(dir.to_path_buf()),
            layout,
            weight_va,
            kv_va,
            kv_v_off: kv_half_bytes as u32,
            lm_head_va,
            lm_head_sc_off,
            lm_head_layout,
            kv_map,
            weight_map,
            model,
            inv_freq,
            dsp_kv_len: 0,
            rope_offset: 1,
            pending_tokens: Vec::with_capacity(16),
            pending_hiddens: Vec::with_capacity(16 * h),
            extra_ids: Vec::with_capacity(MTP_MAX_EXTRA_SHORTLIST),
            call_hiddens: Vec::with_capacity(32 * h),
            call_rope_cs: Vec::with_capacity(32 * 128),
            profile: crate::dense_profile_enabled(),
        })
    }

    pub fn validate_against_target(
        cfg: &Qwen35MtpConfig,
        target: &Qwen35Config,
    ) -> Result<(), String> {
        FastQwen35MtpDrafter::validate_against_target(cfg, target)
    }

    /// Logical committed KV length (includes deferred commits not yet flushed to DSP).
    #[inline]
    pub fn kv_len(&self) -> usize {
        self.dsp_kv_len + self.pending_tokens.len()
    }

    /// KV slots already written into DSP `kv_map`.
    #[inline]
    pub fn dsp_kv_len(&self) -> usize {
        self.dsp_kv_len
    }

    #[inline]
    pub fn rope_offset(&self) -> usize {
        self.rope_offset
    }

    pub fn draft_dir(&self) -> Option<&Path> {
        self.draft_dir.as_deref()
    }

    pub fn extra_ids(&self) -> &[u32] {
        &self.extra_ids
    }

    pub fn weight_rpcmem_bytes(&self) -> usize {
        self.weight_map.size
    }

    pub fn kv_rpcmem_bytes(&self) -> usize {
        self.kv_map.size
    }

    pub fn total_rpcmem_bytes(&self) -> usize {
        self.weight_map.size + self.kv_map.size
    }

    #[inline]
    pub fn record_history_token(&mut self, tok: u32) {
        if !self.use_extra_shortlist {
            return;
        }
        if (tok as usize) >= self.shortlist_n
            && (tok as usize) < self.cfg.vocab_size
            && self.extra_ids.len() < MTP_MAX_EXTRA_SHORTLIST
            && !self.extra_ids.contains(&tok)
        {
            self.extra_ids.push(tok);
        }
    }

    fn build_desc(
        &self,
        subop: u32,
        n_commit: usize,
        k_max: usize,
        last_token: u32,
        n_extra: usize,
    ) -> MtpQwen35Desc {
        let mat_dtype = match self.quant_fmt {
            MtpQuantFormat::Q4G32 | MtpQuantFormat::Q4G32Mse => MAT_DTYPE_Q4_G32,
            MtpQuantFormat::Q8G32 => MAT_DTYPE_Q8_G32,
        };
        MtpQwen35Desc {
            subop,
            mat_dtype,
            lm_head_dtype: MAT_DTYPE_Q4_G32,
            lm_head_layout: self.lm_head_layout,
            hidden_size: self.cfg.hidden_size as u32,
            intermediate_size: self.cfg.intermediate_size as u32,
            num_heads: self.cfg.num_attention_heads as u32,
            num_kv_heads: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            rotary_dim: self.cfg.rotary_dim as u32,
            vocab_size: self.cfg.vocab_size as u32,
            shortlist_n: self.shortlist_n as u32,
            kv_capacity: self.max_ctx as u32,
            kv_len0: self.dsp_kv_len as u32,
            n_commit: n_commit as u32,
            k_max: k_max as u32,
            n_extra: n_extra as u32,
            last_token,
            rms_norm_eps: self.cfg.rms_norm_eps,
            conf_threshold: self.confidence_threshold,
            weight_slab_va: self.weight_va,
            kv_buf_va: self.kv_va,
            kv_v_off: self.kv_v_off,
            lm_head_va: self.lm_head_va,
            lm_head_sc_off: self.lm_head_sc_off,
            kv_format: hex_kv_format_to_dsp_u32(self.kv_format, false),
            pre_fc_norm_e_off: self.layout.pre_fc_norm_e_off,
            pre_fc_norm_h_off: self.layout.pre_fc_norm_h_off,
            input_ln_off: self.layout.input_ln_off,
            q_norm_off: self.layout.q_norm_off,
            k_norm_off: self.layout.k_norm_off,
            post_attn_ln_off: self.layout.post_attn_ln_off,
            final_norm_off: self.layout.final_norm_off,
            reserved1: 0,
            fc_qs_off: self.layout.fc_qs_off,
            fc_sc_off: self.layout.fc_sc_off,
            q_qs_off: self.layout.q_qs_off,
            q_sc_off: self.layout.q_sc_off,
            k_qs_off: self.layout.k_qs_off,
            k_sc_off: self.layout.k_sc_off,
            v_qs_off: self.layout.v_qs_off,
            v_sc_off: self.layout.v_sc_off,
            o_qs_off: self.layout.o_qs_off,
            o_sc_off: self.layout.o_sc_off,
            gate_qs_off: self.layout.gate_qs_off,
            gate_sc_off: self.layout.gate_sc_off,
            up_qs_off: self.layout.up_qs_off,
            up_sc_off: self.layout.up_sc_off,
            down_qs_off: self.layout.down_qs_off,
            down_sc_off: self.layout.down_sc_off,
        }
    }

    fn run_commit_rpc(&mut self, tokens: &[u32], hiddens: &[f32]) -> Result<(), String> {
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        if hiddens.len() != n * h {
            return Err(format!(
                "Qwen35MtpDspDrafter::commit: hiddens len {} != {} * {h}",
                hiddens.len(),
                n
            ));
        }
        if self.dsp_kv_len + n > self.max_ctx {
            return Err(format!(
                "Qwen35MtpDspDrafter KV cache full ({} + {n} > {})",
                self.dsp_kv_len, self.max_ctx
            ));
        }

        self.call_rope_cs.resize(n * 128, 0.0);
        for i in 0..n {
            let rope_pos = self.rope_offset + self.dsp_kv_len + i;
            fill_mtp_rope_cs(&self.inv_freq, rope_pos, &mut self.call_rope_cs[i * 128..(i + 1) * 128]);
        }

        let desc = self.build_desc(MTP_SUBOP_QWEN35_COMMIT, n, 0, 0, 0);
        let mut dummy_extra = 0u32;
        let mut out = MtpDraftOut::default();
        let mut stats = [0u64; 8];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const MtpQwen35Desc as *mut MtpQwen35Desc).cast(),
                    n_len: std::mem::size_of::<MtpQwen35Desc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: tokens.as_ptr() as *mut c_void,
                    n_len: n * std::mem::size_of::<u32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: hiddens.as_ptr() as *mut c_void,
                    n_len: hiddens.len() * std::mem::size_of::<f32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.call_rope_cs.as_ptr() as *mut c_void,
                    n_len: n * 128 * std::mem::size_of::<f32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut dummy_extra as *mut u32).cast(),
                    n_len: std::mem::size_of::<u32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut out as *mut MtpDraftOut).cast(),
                    n_len: std::mem::size_of::<MtpDraftOut>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&stats),
                },
            },
        ];

        self.model.ensure_dsp_active()?;
        let t0 = self.profile.then(Instant::now);
        self.model
            .rpc
            .invoke(self.model.dsp_handle, DSP_METHOD_MTP, 5, 2, &mut args)
            .map_err(|e| format!("Method 31 MTP_SUBOP_QWEN35_COMMIT failed: {e}"))?;
        self.dsp_kv_len = out.kv_len_after_commit as usize;
        if let Some(t0) = t0 {
            eprintln!(
                "[mtp-qwen35-dsp commit n={n}] wall={:.2}ms dsp={:.2}ms",
                t0.elapsed().as_secs_f64() * 1e3,
                ticks_to_ms(stats[1]),
            );
        }
        Ok(())
    }

    /// Batched prompt fill from a trailing window `[first_pos, first_pos + window_tokens.len())`
    /// matching [`FastQwen35MtpDrafter::prefill_prompt_window`].
    pub fn prefill_prompt_window(
        &mut self,
        all_prompt_tokens: &[u32],
        first_pos: usize,
        window_tokens: &[u32],
        window_hiddens: &[f32],
        reset_history: bool,
    ) -> Result<(), String> {
        let l = window_tokens.len();
        let h = self.cfg.hidden_size;
        if window_hiddens.len() != l * h {
            return Err(format!(
                "Qwen35MtpDspDrafter::prefill_prompt_window: window_hiddens len {} != {} * {h}",
                window_hiddens.len(),
                l
            ));
        }
        self.dsp_kv_len = 0;
        self.pending_tokens.clear();
        self.pending_hiddens.clear();
        if reset_history {
            self.extra_ids.clear();
        }
        for &tok in all_prompt_tokens {
            self.record_history_token(tok);
        }
        if l <= 1 {
            self.rope_offset = (first_pos + l).max(1);
            return Ok(());
        }
        let n_pairs = l - 1;
        if n_pairs > self.max_ctx {
            return Err(format!(
                "Qwen35MtpDspDrafter::prefill_prompt_window: n_pairs ({n_pairs}) > max_ctx ({})",
                self.max_ctx
            ));
        }
        self.rope_offset = first_pos + 1;
        self.run_commit_rpc(&window_tokens[1..l], &window_hiddens[..n_pairs * h])
    }

    /// Batched prompt fill matching [`FastQwen35MtpDrafter::prefill_prompt`].
    pub fn prefill_prompt(
        &mut self,
        prompt_tokens: &[u32],
        prompt_hiddens: &[f32],
        max_window: usize,
    ) -> Result<(), String> {
        let l = prompt_tokens.len();
        let h = self.cfg.hidden_size;
        if prompt_hiddens.len() != l * h {
            return Err(format!(
                "Qwen35MtpDspDrafter::prefill_prompt: prompt_hiddens len {} != {} * {h}",
                prompt_hiddens.len(),
                l
            ));
        }
        self.reset();
        for &tok in prompt_tokens {
            self.record_history_token(tok);
        }
        if l <= 1 || max_window == 0 {
            self.rope_offset = l.max(1);
            return Ok(());
        }
        let n_pairs = l - 1;
        let start = n_pairs.saturating_sub(max_window);
        self.rope_offset = start + 1;
        self.run_commit_rpc(&prompt_tokens[start + 1..l], &prompt_hiddens[start * h..n_pairs * h])
    }

    /// Flush any deferred `commit` pairs onto DSP `kv_map` immediately (normal decode batches
    /// pending commits into the next `draft()` FastRPC call with zero extra round-trip).
    pub fn flush_pending(&mut self) -> Result<(), String> {
        if self.pending_tokens.is_empty() {
            return Ok(());
        }
        let toks = std::mem::take(&mut self.pending_tokens);
        let hids = std::mem::take(&mut self.pending_hiddens);
        let res = self.run_commit_rpc(&toks, &hids);
        if res.is_err() {
            self.pending_tokens = toks;
            self.pending_hiddens = hids;
        }
        res
    }

    /// Read back active DSP KV cache `[0..kv_len * kv_dim]` as f32 (for parity tests).
    /// Drains dirty Hexagon L2 lines via Method 6 `(in=0, out=1)` before CPU reads `kv_map`.
    pub fn read_kv_f32(&mut self, out_k: &mut Vec<f32>, out_v: &mut Vec<f32>) -> Result<(), String> {
        self.flush_pending()?;
        let n = self.dsp_kv_len;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let kv_dim = n_kv * hd;
        out_k.clear();
        out_v.clear();
        if n == 0 {
            return Ok(());
        }

        let mut sync_args = [RemoteArg {
            buf: RemoteBuf {
                pv: self.kv_map.ptr.cast(),
                n_len: self.kv_map.size,
            },
        }];
        self.model
            .rpc
            .invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)
            .map_err(|e| format!("Qwen35MtpDspDrafter::read_kv_f32 sync failed: {e}"))?;

        let raw = self.kv_map.as_slice();
        let k_base = &raw[..self.kv_v_off as usize];
        let v_base = &raw[self.kv_v_off as usize..];
        out_k.resize(n * kv_dim, 0.0);
        out_v.resize(n * kv_dim, 0.0);

        match self.kv_format {
            KvFormat::F16 => {
                let row_bytes = hd * 2;
                let mut f16_row = vec![0u16; hd];
                for slot in 0..n {
                    for head in 0..n_kv {
                        let off = (head * self.max_ctx + slot) * row_bytes;
                        vhf_unpack_le_bytes_to_f16_row(&k_base[off..off + row_bytes], &mut f16_row);
                        let k_dst =
                            &mut out_k[slot * kv_dim + head * hd..slot * kv_dim + (head + 1) * hd];
                        for d in 0..hd {
                            k_dst[d] = f16_to_f32(f16_row[d]);
                        }
                        vhf_unpack_le_bytes_to_f16_row(&v_base[off..off + row_bytes], &mut f16_row);
                        let v_dst =
                            &mut out_v[slot * kv_dim + head * hd..slot * kv_dim + (head + 1) * hd];
                        for d in 0..hd {
                            v_dst[d] = f16_to_f32(f16_row[d]);
                        }
                    }
                }
            }
            KvFormat::Q8G32 => {
                let sc_off = kv_q8_scale_offset(n_kv, self.max_ctx, hd);
                let sc_row_bytes = (hd / 32) * 2;
                let (k_q, k_sc) = k_base.split_at(sc_off);
                let (v_q, v_sc) = v_base.split_at(sc_off);
                for slot in 0..n {
                    for head in 0..n_kv {
                        let qo = (head * self.max_ctx + slot) * hd;
                        let so = (head * self.max_ctx + slot) * sc_row_bytes;
                        let k_dst =
                            &mut out_k[slot * kv_dim + head * hd..slot * kv_dim + (head + 1) * hd];
                        dequantize_q8g32_row_to_f32(
                            &k_q[qo..qo + hd],
                            &k_sc[so..so + sc_row_bytes],
                            k_dst,
                        );
                        let v_dst =
                            &mut out_v[slot * kv_dim + head * hd..slot * kv_dim + (head + 1) * hd];
                        dequantize_q8g32_row_to_f32(
                            &v_q[qo..qo + hd],
                            &v_sc[so..so + sc_row_bytes],
                            v_dst,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    pub fn state_equals(&mut self, other: &mut Self) -> Result<bool, String> {
        self.flush_pending()?;
        other.flush_pending()?;
        if self.dsp_kv_len != other.dsp_kv_len || self.rope_offset != other.rope_offset {
            return Ok(false);
        }
        let mut a = self.extra_ids.clone();
        let mut b = other.extra_ids.clone();
        a.sort_unstable();
        b.sort_unstable();
        if a != b {
            return Ok(false);
        }
        let (mut ak, mut av, mut bk, mut bv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        self.read_kv_f32(&mut ak, &mut av)?;
        other.read_kv_f32(&mut bk, &mut bv)?;
        Ok(ak == bk && av == bv)
    }

    /// Set the optional top-1 softmax probability gate (`0.0` disables early stopping).
    pub fn set_confidence_threshold(&mut self, threshold: f32) {
        self.confidence_threshold = threshold.clamp(0.0, 1.0);
    }
}

impl MtpDrafter for Qwen35MtpDspDrafter {
    fn draft(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        out_tokens.clear();
        out_confidence.clear();
        if k_max == 0 {
            return Ok(());
        }
        if k_max > MTP_MAX_DRAFT_K {
            return Err(format!(
                "Qwen35MtpDspDrafter::draft: k_max ({k_max}) exceeds MTP_MAX_DRAFT_K ({MTP_MAX_DRAFT_K})"
            ));
        }
        let h = self.cfg.hidden_size;
        if last_hidden.len() != h {
            return Err(format!(
                "Qwen35MtpDspDrafter::draft: last_hidden len {} != hidden_size {h}",
                last_hidden.len()
            ));
        }
        if self.kv_len() >= self.max_ctx {
            return Err(format!(
                "Qwen35MtpDspDrafter KV cache full (max_ctx={})",
                self.max_ctx
            ));
        }

        self.record_history_token(last_token);
        let n_commit = self.pending_tokens.len();
        let n_extra = if self.use_extra_shortlist {
            self.extra_ids.len()
        } else {
            0
        };

        // Pack [pending_hiddens..., last_hidden] and all (n_commit + k_max) RoPE tables once.
        self.call_hiddens.clear();
        self.call_hiddens.reserve((n_commit + 1) * h);
        self.call_hiddens.extend_from_slice(&self.pending_hiddens);
        self.call_hiddens.extend_from_slice(last_hidden);

        let total_steps = n_commit + k_max;
        self.call_rope_cs.resize(total_steps * 128, 0.0);
        for i in 0..total_steps {
            let rope_pos = self.rope_offset + self.dsp_kv_len + i;
            fill_mtp_rope_cs(&self.inv_freq, rope_pos, &mut self.call_rope_cs[i * 128..(i + 1) * 128]);
        }

        let desc = self.build_desc(MTP_SUBOP_QWEN35_DRAFT, n_commit, k_max, last_token, n_extra);
        let mut dummy_tok = 0u32;
        let mut dummy_extra = 0u32;
        let (tok_ptr, tok_len) = if n_commit > 0 {
            (
                self.pending_tokens.as_ptr() as *mut c_void,
                n_commit * std::mem::size_of::<u32>(),
            )
        } else {
            ((&mut dummy_tok as *mut u32).cast(), std::mem::size_of::<u32>())
        };
        let (extra_ptr, extra_len) = if n_extra > 0 {
            (
                self.extra_ids.as_ptr() as *mut c_void,
                n_extra * std::mem::size_of::<u32>(),
            )
        } else {
            ((&mut dummy_extra as *mut u32).cast(), std::mem::size_of::<u32>())
        };

        let mut out = MtpDraftOut::default();
        let mut stats = [0u64; 8];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const MtpQwen35Desc as *mut MtpQwen35Desc).cast(),
                    n_len: std::mem::size_of::<MtpQwen35Desc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: tok_ptr,
                    n_len: tok_len,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.call_hiddens.as_ptr() as *mut c_void,
                    n_len: self.call_hiddens.len() * std::mem::size_of::<f32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.call_rope_cs.as_ptr() as *mut c_void,
                    n_len: total_steps * 128 * std::mem::size_of::<f32>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: extra_ptr,
                    n_len: extra_len,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&mut out as *mut MtpDraftOut).cast(),
                    n_len: std::mem::size_of::<MtpDraftOut>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&stats),
                },
            },
        ];

        self.model.ensure_dsp_active()?;
        let t0 = self.profile.then(Instant::now);
        self.model
            .rpc
            .invoke(self.model.dsp_handle, DSP_METHOD_MTP, 5, 2, &mut args)
            .map_err(|e| format!("Method 31 MTP_SUBOP_QWEN35_DRAFT failed: {e}"))?;
        let wall_ms = elapsed_ms(t0);

        // Commit succeeded: clear pending queue and advance dsp_kv_len to committed slot (step 0).
        self.pending_tokens.clear();
        self.pending_hiddens.clear();
        self.dsp_kv_len = out.kv_len_after_commit as usize;

        let produced = (out.produced as usize).min(k_max);
        out_tokens.extend_from_slice(&out.tokens[..produced]);
        out_confidence.extend_from_slice(&out.probs[..produced]);

        if self.profile {
            eprintln!(
                "[mtp-qwen35-dsp k={produced}/{k_max} commit={n_commit} extra={n_extra} kv={}] wall={wall_ms:.2}ms dsp={:.2}ms (commit={:.2} layer={:.2} head={:.2} red={:.2})",
                self.dsp_kv_len,
                ticks_to_ms(stats[1]),
                ticks_to_ms(stats[2]),
                ticks_to_ms(stats[3]),
                ticks_to_ms(stats[4]),
                ticks_to_ms(stats[5]),
            );
        }
        Ok(())
    }

    fn commit(&mut self, accepted_tokens: &[u32], accepted_hiddens: &[f32]) -> Result<(), String> {
        let n = accepted_tokens.len();
        if n == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        if accepted_hiddens.len() != n * h {
            return Err(format!(
                "Qwen35MtpDspDrafter::commit: hiddens len {} != {} * {h}",
                accepted_hiddens.len(),
                n
            ));
        }
        if self.kv_len() + n > self.max_ctx {
            return Err(format!(
                "Qwen35MtpDspDrafter::commit: KV cache full ({} + {n} > {})",
                self.kv_len(),
                self.max_ctx
            ));
        }
        for &tok in accepted_tokens {
            self.record_history_token(tok);
        }
        self.pending_tokens.extend_from_slice(accepted_tokens);
        self.pending_hiddens.extend_from_slice(accepted_hiddens);
        Ok(())
    }

    fn reset(&mut self) {
        self.dsp_kv_len = 0;
        self.rope_offset = 1;
        self.pending_tokens.clear();
        self.pending_hiddens.clear();
        self.extra_ids.clear();
    }

    fn rollback(&mut self, new_kv_len: usize) {
        let cur = self.kv_len();
        assert!(
            new_kv_len <= cur,
            "Qwen35MtpDspDrafter::rollback({new_kv_len}) > current kv_len ({cur})"
        );
        if new_kv_len >= self.dsp_kv_len {
            let keep_pending = new_kv_len - self.dsp_kv_len;
            self.pending_tokens.truncate(keep_pending);
            self.pending_hiddens.truncate(keep_pending * self.cfg.hidden_size);
        } else {
            self.pending_tokens.clear();
            self.pending_hiddens.clear();
            self.dsp_kv_len = new_kv_len;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_cfg(h: usize, inter: usize) -> Qwen35MtpConfig {
        Qwen35MtpConfig {
            vocab_size: 248_320,
            hidden_size: h,
            intermediate_size: inter,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 256,
            rotary_dim: 64,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
        }
    }

    #[test]
    fn dsp_config_defaults_q4_for_4b_and_q8_for_2b() {
        let c4 = Qwen35MtpDspConfig::default_for_hidden(2560);
        assert_eq!(c4.quant_fmt, MtpQuantFormat::Q4G32);
        assert!(c4.is_supported_on_dsp());
        assert_eq!(c4.shortlist_n, 65_536);
        assert!(c4.use_extra_shortlist);

        let c2 = Qwen35MtpDspConfig::default_for_hidden(2048);
        assert_eq!(c2.quant_fmt, MtpQuantFormat::Q8G32);
        assert!(c2.is_supported_on_dsp());
    }

    #[test]
    fn slab_layout_alignment_and_size_for_q4_and_q8() {
        let cfg = synthetic_cfg(2560, 9216);
        let l4 = MtpSlabLayout::compute(&cfg, MtpQuantFormat::Q4G32).unwrap();
        assert_eq!(l4.total_bytes % 4096, 0);
        // Qwen3.5-4B Q4_G32 weights + 7 norms = ~64.7 MiB
        assert!(l4.total_bytes > 60 * 1024 * 1024 && l4.total_bytes < 70 * 1024 * 1024);
        for off in [
            l4.pre_fc_norm_e_off,
            l4.pre_fc_norm_h_off,
            l4.input_ln_off,
            l4.q_norm_off,
            l4.k_norm_off,
            l4.post_attn_ln_off,
            l4.final_norm_off,
            l4.fc_qs_off,
            l4.fc_sc_off,
            l4.q_qs_off,
            l4.q_sc_off,
            l4.k_qs_off,
            l4.k_sc_off,
            l4.v_qs_off,
            l4.v_sc_off,
            l4.o_qs_off,
            l4.o_sc_off,
            l4.gate_qs_off,
            l4.gate_sc_off,
            l4.up_qs_off,
            l4.up_sc_off,
            l4.down_qs_off,
            l4.down_sc_off,
        ] {
            assert_eq!(off as u64 % DATA_ALIGN, 0, "offset {off} not 128B aligned");
        }

        // Future Q8_G32 layout readiness check
        let l8 = MtpSlabLayout::compute(&cfg, MtpQuantFormat::Q8G32).unwrap();
        assert_eq!(l8.total_bytes % 4096, 0);
        assert!(l8.total_bytes > 120 * 1024 * 1024 && l8.total_bytes < 130 * 1024 * 1024);
    }

    #[test]
    fn fill_mtp_rope_cs_matches_exact_trig() {
        let inv_freq: Vec<f32> = (0..32)
            .map(|k| 1.0 / 10_000_000.0f32.powf((2 * k) as f32 / 64.0))
            .collect();
        let mut cs = [0.0f32; 128];
        fill_mtp_rope_cs(&inv_freq, 42, &mut cs);
        for i in 0..32 {
            let ang = 42.0f32 * inv_freq[i];
            assert_eq!(cs[i], ang.cos());
            assert_eq!(cs[64 + i], ang.sin());
        }
        for i in 32..64 {
            assert_eq!(cs[i], 1.0);
            assert_eq!(cs[64 + i], 0.0);
        }
    }
}
