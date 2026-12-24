//! Hexagon v75 NPU Gemma 4 Assistant (MTP) drafter (`Gemma4AssistantForCausalLM`).
//!
//! Runs all `k` draft tokens in ONE FastRPC call (Method 31, `MTP_SUBOP_GEMMA4_DRAFT = 4`),
//! reading the target session's committed Zero-Shuffle FP16 (`Vhf`) KV cache (`kv_dsp_va`) and
//! tied target embedding rows (`lm_head_dsp_va`) directly in place on the Hexagon DSP with zero
//! KV readback or mirror duplication.
//!
//! At load time, `model.embed_tokens.weight` (`[vocab, 256]`) is permuted into cluster order
//! (`token_ordering[c * per_centroid + j]`) and quantized to `Q8_G32` SoA (`~68 MiB`) so each
//! selected centroid is a contiguous `128 x 256` (`34 KB`) UDMA burst on HVX.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::{Gemma4Config, LayerType};
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::mtp::MtpDrafter;
use aegon_core::mtp_weights::{
    SafetensorsFile, decode_raw_f32_row, q8_g32_scales_offset, q8_g32_total_bytes,
    quantize_row_q8_g32,
};
use aegon_cpu::mtp_gemma4::{FastGemma4MtpDrafter, Gemma4MtpConfig};

use crate::fastrpc::{RemoteArg, RemoteBuf};
use crate::gemma4_dsp::{
    Gemma4HexagonModel, Gemma4HexagonSession, HexagonKvLayerDesc, gemma4_mtp_kv_layer_indices,
};
use crate::mtp_qwen35_dsp::{MTP_MAX_DRAFT_K, RpcmemMapping};
use crate::{
    MAT_DTYPE_Q4_G32, elapsed_ms, hex_kv_format_to_dsp_u32, hex_kv_max_ctx_cap, ticks_to_ms,
};

const DSP_METHOD_MTP: u32 = 31;
const MTP_SUBOP_GEMMA4_DRAFT: u32 = 4;
const MTP_GEMMA4_MAX_LAYERS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MtpGemma4LayerDesc {
    pub is_sliding: u32,
    pub head_dim: u32,
    pub layer_scalar: f32,
    pub in_ln_off: u32,
    pub q_qs_off: u32,
    pub q_sc_off: u32,
    pub q_norm_off: u32,
    pub o_qs_off: u32,
    pub o_sc_off: u32,
    pub post_attn_ln_off: u32,
    pub pre_ffn_ln_off: u32,
    pub gate_qs_off: u32,
    pub gate_sc_off: u32,
    pub up_qs_off: u32,
    pub up_sc_off: u32,
    pub down_qs_off: u32,
    pub down_sc_off: u32,
    pub post_ffn_ln_off: u32,
}

const _: () = assert!(std::mem::size_of::<MtpGemma4LayerDesc>() == 72);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MtpGemma4Desc {
    pub subop: u32,
    pub lm_head_dtype: u32,
    pub lm_head_layout: u32,
    pub use_ordered_embeddings: u32,

    pub backbone_hidden_size: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_layers: u32,

    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub global_head_dim: u32,

    pub sliding_window: u32,
    pub vocab_size: u32,
    pub num_centroids: u32,
    pub top_k: u32,

    pub per_centroid: u32,
    pub k_max: u32,
    pub last_token: u32,
    pub kv_len: u32,

    pub sw_kv_cap: u32,
    pub fl_kv_cap: u32,
    pub sw_k_off: u32,
    pub sw_v_off: u32,

    pub fl_k_off: u32,
    pub fl_v_off: u32,
    pub rms_norm_eps: f32,
    pub embed_scale: f32,

    pub conf_threshold: f32,
    pub weight_slab_va: u32,
    pub head_qs_va: u32,
    pub head_sc_off: u32,

    pub token_ordering_off: u32,
    pub target_kv_va: u32,
    pub target_lm_head_va: u32,
    pub target_lm_head_sc_off: u32,

    pub pre_qs_off: u32,
    pub pre_sc_off: u32,
    pub post_qs_off: u32,
    pub post_sc_off: u32,

    pub final_norm_off: u32,
    pub centroids_qs_off: u32,
    pub centroids_sc_off: u32,
    pub kv_format: u32,

    pub layers: [MtpGemma4LayerDesc; MTP_GEMMA4_MAX_LAYERS],
}

const _: () = assert!(std::mem::size_of::<MtpGemma4Desc>() == 752);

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

/// Byte offsets of all trunk norms, Q8_G32 matrices, centroids, and token ordering in the slab.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4MtpSlabLayout {
    pub total_bytes: usize,
    pub pre_qs_off: u32,
    pub pre_sc_off: u32,
    pub post_qs_off: u32,
    pub post_sc_off: u32,
    pub final_norm_off: u32,
    pub centroids_qs_off: u32,
    pub centroids_sc_off: u32,
    pub token_ordering_off: u32,
    pub layers: Vec<Gemma4MtpLayerOffsets>,
}

#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemma4MtpLayerOffsets {
    pub is_sliding: bool,
    pub head_dim: usize,
    pub in_ln_off: u32,
    pub q_qs_off: u32,
    pub q_sc_off: u32,
    pub q_norm_off: u32,
    pub o_qs_off: u32,
    pub o_sc_off: u32,
    pub post_attn_ln_off: u32,
    pub pre_ffn_ln_off: u32,
    pub gate_qs_off: u32,
    pub gate_sc_off: u32,
    pub up_qs_off: u32,
    pub up_sc_off: u32,
    pub down_qs_off: u32,
    pub down_sc_off: u32,
    pub post_ffn_ln_off: u32,
}

impl Gemma4MtpSlabLayout {
    #[doc(hidden)]
    pub fn compute(cfg: &Gemma4MtpConfig) -> Result<Self, String> {
        let bh = cfg.backbone_hidden_size;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let nh = cfg.num_attention_heads;
        let vocab = cfg.vocab_size;

        let mut cursor = 0u64;
        let alloc_f32 = |cur: &mut u64, n: usize| -> Result<u32, String> {
            *cur = align_up(*cur, DATA_ALIGN);
            let off = u32::try_from(*cur).map_err(|_| "Gemma 4 MTP slab overflow (>4 GiB)")?;
            *cur += (n * 4) as u64;
            Ok(off)
        };
        let alloc_q8 = |cur: &mut u64, rows: usize, cols: usize| -> Result<(u32, u32), String> {
            *cur = align_up(*cur, DATA_ALIGN);
            let qs_off = u32::try_from(*cur).map_err(|_| "Gemma 4 MTP slab overflow (>4 GiB)")?;
            let sc_rel = q8_g32_scales_offset(rows, cols);
            let total = q8_g32_total_bytes(rows, cols);
            let sc_off = u32::try_from(*cur + sc_rel as u64)
                .map_err(|_| "Gemma 4 MTP slab overflow (>4 GiB)")?;
            *cur += total as u64;
            Ok((qs_off, sc_off))
        };

        let (pre_qs_off, pre_sc_off) = alloc_q8(&mut cursor, h, 2 * bh)?;
        let (post_qs_off, post_sc_off) = alloc_q8(&mut cursor, bh, h)?;
        let final_norm_off = alloc_f32(&mut cursor, h)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
            let hd = cfg.layer_head_dim(l);
            let q_dim = nh * hd;

            let in_ln_off = alloc_f32(&mut cursor, h)?;
            let (q_qs_off, q_sc_off) = alloc_q8(&mut cursor, q_dim, h)?;
            let q_norm_off = alloc_f32(&mut cursor, hd)?;
            let (o_qs_off, o_sc_off) = alloc_q8(&mut cursor, h, q_dim)?;
            let post_attn_ln_off = alloc_f32(&mut cursor, h)?;
            let pre_ffn_ln_off = alloc_f32(&mut cursor, h)?;
            let (gate_qs_off, gate_sc_off) = alloc_q8(&mut cursor, inter, h)?;
            let (up_qs_off, up_sc_off) = alloc_q8(&mut cursor, inter, h)?;
            let (down_qs_off, down_sc_off) = alloc_q8(&mut cursor, h, inter)?;
            let post_ffn_ln_off = alloc_f32(&mut cursor, h)?;

            layers.push(Gemma4MtpLayerOffsets {
                is_sliding,
                head_dim: hd,
                in_ln_off,
                q_qs_off,
                q_sc_off,
                q_norm_off,
                o_qs_off,
                o_sc_off,
                post_attn_ln_off,
                pre_ffn_ln_off,
                gate_qs_off,
                gate_sc_off,
                up_qs_off,
                up_sc_off,
                down_qs_off,
                down_sc_off,
                post_ffn_ln_off,
            });
        }

        let (centroids_qs_off, centroids_sc_off, token_ordering_off) = if cfg.use_ordered_embeddings {
            let (cqs, csc) = alloc_q8(&mut cursor, cfg.num_centroids, h)?;
            let ord = alloc_f32(&mut cursor, vocab)?;
            (cqs, csc, ord)
        } else {
            (0, 0, 0)
        };

        let total_bytes = align_up(cursor, 4096) as usize;
        Ok(Self {
            total_bytes,
            pre_qs_off,
            pre_sc_off,
            post_qs_off,
            post_sc_off,
            final_norm_off,
            centroids_qs_off,
            centroids_sc_off,
            token_ordering_off,
            layers,
        })
    }
}

fn write_f32_at(slab: &mut [u8], off: u32, vals: &[f32]) {
    let dst = &mut slab[off as usize..off as usize + vals.len() * 4];
    unsafe {
        std::ptr::copy_nonoverlapping(vals.as_ptr() as *const u8, dst.as_mut_ptr(), vals.len() * 4);
    }
}

fn write_u32_at(slab: &mut [u8], off: u32, vals: &[u32]) {
    let dst = &mut slab[off as usize..off as usize + vals.len() * 4];
    unsafe {
        std::ptr::copy_nonoverlapping(vals.as_ptr() as *const u8, dst.as_mut_ptr(), vals.len() * 4);
    }
}

/// Pack all Gemma 4 MTP trunk norms, Q8_G32 matrices, centroids, and token ordering into `slab`.
/// Returns `(layer_scalars, token_ordering)` where `token_ordering` is non-empty when
/// `cfg.use_ordered_embeddings` is true.
#[doc(hidden)]
pub fn pack_gemma4_mtp_trunk_into(
    st: &SafetensorsFile,
    cfg: &Gemma4MtpConfig,
    layout: &Gemma4MtpSlabLayout,
    num_threads: usize,
    slab: &mut [u8],
) -> Result<(Vec<f32>, Vec<u32>), String> {
    let bh = cfg.backbone_hidden_size;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let nh = cfg.num_attention_heads;
    let vocab = cfg.vocab_size;
    let n_thr = num_threads.max(1);

    if slab.len() < layout.total_bytes {
        return Err(format!(
            "Gemma 4 MTP trunk slab too small ({} < {})",
            slab.len(),
            layout.total_bytes
        ));
    }

    let write_q8 = |slab: &mut [u8], name: &str, rows: usize, cols: usize, qs_off: u32| -> Result<(), String> {
        let bytes = st.quantize_tensor_q8_g32(name, rows, cols, n_thr)?;
        let dst = &mut slab[qs_off as usize..qs_off as usize + bytes.len()];
        dst.copy_from_slice(&bytes);
        Ok(())
    };

    write_q8(slab, "pre_projection.weight", h, 2 * bh, layout.pre_qs_off)?;
    write_q8(slab, "post_projection.weight", bh, h, layout.post_qs_off)?;
    write_f32_at(
        slab,
        layout.final_norm_off,
        &st.read_f32_checked_ref("model.norm.weight", &[h])?,
    );

    let mut layer_scalars = Vec::with_capacity(cfg.num_hidden_layers);
    for (l, lo) in layout.layers.iter().enumerate() {
        let p = format!("model.layers.{l}");
        let hd = lo.head_dim;
        let q_dim = nh * hd;

        let scalar_v = st.read_f32_checked_ref(&format!("{p}.layer_scalar"), &[1])?;
        layer_scalars.push(scalar_v[0]);

        write_f32_at(
            slab,
            lo.in_ln_off,
            &st.read_f32_checked_ref(&format!("{p}.input_layernorm.weight"), &[h])?,
        );
        write_q8(slab, &format!("{p}.self_attn.q_proj.weight"), q_dim, h, lo.q_qs_off)?;
        write_f32_at(
            slab,
            lo.q_norm_off,
            &st.read_f32_checked_ref(&format!("{p}.self_attn.q_norm.weight"), &[hd])?,
        );
        write_q8(slab, &format!("{p}.self_attn.o_proj.weight"), h, q_dim, lo.o_qs_off)?;
        write_f32_at(
            slab,
            lo.post_attn_ln_off,
            &st.read_f32_checked_ref(&format!("{p}.post_attention_layernorm.weight"), &[h])?,
        );
        write_f32_at(
            slab,
            lo.pre_ffn_ln_off,
            &st.read_f32_checked_ref(&format!("{p}.pre_feedforward_layernorm.weight"), &[h])?,
        );
        write_q8(slab, &format!("{p}.mlp.gate_proj.weight"), inter, h, lo.gate_qs_off)?;
        write_q8(slab, &format!("{p}.mlp.up_proj.weight"), inter, h, lo.up_qs_off)?;
        write_q8(slab, &format!("{p}.mlp.down_proj.weight"), h, inter, lo.down_qs_off)?;
        write_f32_at(
            slab,
            lo.post_ffn_ln_off,
            &st.read_f32_checked_ref(&format!("{p}.post_feedforward_layernorm.weight"), &[h])?,
        );
    }

    let token_ordering = if cfg.use_ordered_embeddings {
        write_q8(
            slab,
            "masked_embedding.centroids.weight",
            cfg.num_centroids,
            h,
            layout.centroids_qs_off,
        )?;
        let ord = st.read_u32_indices_ref("masked_embedding.token_ordering")?;
        if ord.len() != vocab {
            return Err(format!(
                "masked_embedding.token_ordering len {} != vocab_size {vocab}",
                ord.len()
            ));
        }
        for &tok in &ord {
            if tok as usize >= vocab {
                return Err(format!(
                    "masked_embedding.token_ordering contains out-of-range token id {tok} >= {vocab}"
                ));
            }
        }
        write_u32_at(slab, layout.token_ordering_off, &ord);
        ord
    } else {
        Vec::new()
    };

    Ok((layer_scalars, token_ordering))
}

/// Pack `model.embed_tokens.weight` (`[vocab, h]`) into `Q8_G32` SoA inside `dst`.
/// When `token_ordering` is non-empty, row `r` of `dst` holds token `token_ordering[r]`
/// (cluster-ordered so every cluster `c` is a contiguous `per_centroid x h` block).
#[doc(hidden)]
pub fn pack_gemma4_mtp_head_q8_into(
    st: &SafetensorsFile,
    vocab: usize,
    h: usize,
    token_ordering: &[u32],
    num_threads: usize,
    dst: &mut [u8],
) -> Result<usize, String> {
    if h == 0 || h % 32 != 0 {
        return Err(format!("Gemma 4 MTP head hidden_size {h} must be multiple of 32"));
    }
    let sc_off = q8_g32_scales_offset(vocab, h);
    let total = q8_g32_total_bytes(vocab, h);
    if dst.len() < total {
        return Err(format!("Gemma 4 MTP head buffer too small ({} < {total})", dst.len()));
    }
    if !token_ordering.is_empty() && token_ordering.len() != vocab {
        return Err(format!(
            "token_ordering len {} != vocab {vocab}",
            token_ordering.len()
        ));
    }

    let (info, raw) = st.tensor_bytes_checked("model.embed_tokens.weight", &[vocab, h])?;
    let dtype = info.dtype;
    let raw_row_bytes = h * dtype.elem_bytes();
    let sc_row_bytes = (h / 32) * 2;
    let n_thr = num_threads.max(1).min(vocab.max(1));

    let (qs_part, sc_part) = dst[..total].split_at_mut(sc_off);
    let qs_valid = &mut qs_part[..vocab * h];
    let sc_valid = &mut sc_part[..vocab * sc_row_bytes];

    let rows_per_thr = (vocab + n_thr - 1) / n_thr;
    let ordered = !token_ordering.is_empty();

    let err_res: Result<(), String> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_thr);
        let mut qs_rem = qs_valid;
        let mut sc_rem = sc_valid;
        for t in 0..n_thr {
            let r0 = t * rows_per_thr;
            if r0 >= vocab {
                break;
            }
            let r1 = (r0 + rows_per_thr).min(vocab);
            let count = r1 - r0;
            let (q_chunk, q_next) = qs_rem.split_at_mut(count * h);
            let (s_chunk, s_next) = sc_rem.split_at_mut(count * sc_row_bytes);
            qs_rem = q_next;
            sc_rem = s_next;

            handles.push(scope.spawn(move || -> Result<(), String> {
                let mut f32_row = vec![0.0f32; h];
                for i in 0..count {
                    let dst_r = r0 + i;
                    let src_r = if ordered {
                        token_ordering[dst_r] as usize
                    } else {
                        dst_r
                    };
                    let raw_sl = &raw[src_r * raw_row_bytes..(src_r + 1) * raw_row_bytes];
                    decode_raw_f32_row(dtype, raw_sl, &mut f32_row)?;
                    quantize_row_q8_g32(
                        &f32_row,
                        &mut q_chunk[i * h..(i + 1) * h],
                        &mut s_chunk[i * sc_row_bytes..(i + 1) * sc_row_bytes],
                    );
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().map_err(|_| "Gemma 4 MTP head quantize thread panicked".to_string())??;
        }
        Ok(())
    });
    err_res?;
    Ok(sc_off)
}

/// Fill `[cos_s(hd/2), sin_s(hd/2), cos_f(ghd/2), sin_f(ghd/2)]` for constant `position_id`.
#[doc(hidden)]
pub fn fill_gemma4_mtp_rope_cs(
    position_id: usize,
    inv_freq_sliding: &[f32],
    inv_freq_full: &[f32],
    dst: &mut [f32],
) {
    let hs = inv_freq_sliding.len();
    let hf = inv_freq_full.len();
    debug_assert_eq!(dst.len(), 2 * hs + 2 * hf);
    let pos_f = position_id as f32;
    for (i, &inv_f) in inv_freq_sliding.iter().enumerate() {
        let ang = pos_f * inv_f;
        dst[i] = ang.cos();
        dst[hs + i] = ang.sin();
    }
    let f_off = 2 * hs;
    for (i, &inv_f) in inv_freq_full.iter().enumerate() {
        let ang = pos_f * inv_f;
        dst[f_off + i] = ang.cos();
        dst[f_off + hf + i] = ang.sin();
    }
}

/// Compute `(inv_freq_sliding, inv_freq_full)` matching `Gemma4MtpDrafter` proportional RoPE.
#[doc(hidden)]
pub fn compute_gemma4_mtp_inv_freq(cfg: &Gemma4MtpConfig) -> (Vec<f32>, Vec<f32>) {
    let half_s = cfg.head_dim / 2;
    let inv_freq_sliding: Vec<f32> = (0..half_s)
        .map(|k| 1.0 / cfg.rope_theta_sliding.powf((2 * k) as f32 / cfg.head_dim as f32))
        .collect();

    let half_f = cfg.global_head_dim / 2;
    let rope_angles =
        ((cfg.partial_rotary_factor_full * cfg.global_head_dim as f32) / 2.0) as usize;
    let inv_freq_full: Vec<f32> = (0..half_f)
        .map(|k| {
            if k < rope_angles {
                1.0 / cfg
                    .rope_theta_full
                    .powf((2 * k) as f32 / cfg.global_head_dim as f32)
            } else {
                0.0
            }
        })
        .collect();
    (inv_freq_sliding, inv_freq_full)
}

/// Hexagon v75 NPU implementation of Gemma 4 Assistant (`Gemma4AssistantForCausalLM`).
///
/// Field drop order matters: `head_map` and `weight_map` are declared *before* `model` so both
/// static rpcmem mappings are unmapped and freed while `model.dsp_handle` is still open.
pub struct Gemma4MtpDspDrafter {
    pub cfg: Gemma4MtpConfig,
    pub confidence_threshold: f32,

    draft_dir: Option<PathBuf>,
    layout: Gemma4MtpSlabLayout,
    layer_scalars: Vec<f32>,
    weight_va: u32,
    head_va: u32,
    head_sc_off: u32,
    lm_head_va: u32,
    lm_head_sc_off: u32,
    lm_head_layout: u32,
    sw_desc: HexagonKvLayerDesc,
    fl_desc: HexagonKvLayerDesc,

    // Dropped before `model` so unmap_static/free_rpcmem run while dsp_handle is valid.
    head_map: RpcmemMapping,
    weight_map: RpcmemMapping,
    model: Arc<Gemma4HexagonModel>,

    bound_kv_va: u32,
    kv_len: usize,
    inv_freq_sliding: Vec<f32>,
    inv_freq_full: Vec<f32>,
    rope_cs_buf: Vec<f32>,
    profile: bool,
}

unsafe impl Send for Gemma4MtpDspDrafter {}

impl Gemma4MtpDspDrafter {
    /// Load and validate a Hexagon NPU Gemma 4 Assistant drafter attached to a target
    /// [`Gemma4HexagonModel`]. Reuses the target's mapped `lm_head_dsp_va` and session `kv_dsp_va`
    /// directly in place with zero KV readback.
    pub fn load_for_target(
        dir: impl AsRef<Path>,
        model: Arc<Gemma4HexagonModel>,
        num_threads: usize,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let (lm_head_va, lm_head_sc_off) = model.lm_head_dsp_info().ok_or_else(|| {
            "Gemma4MtpDspDrafter requires a Q4_G32 target lm_head mapped on the Hexagon DSP"
                .to_string()
        })?;

        let cfg = Gemma4MtpConfig::from_file(dir.join("config.json"))?;
        FastGemma4MtpDrafter::validate_against_target(&cfg, &model.cfg)?;

        let bh = cfg.backbone_hidden_size;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let nh = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let hd_s = cfg.head_dim;
        let hd_f = cfg.global_head_dim;

        if bh == 0 || bh > 4096 || bh % 256 != 0 {
            return Err(format!(
                "Gemma4MtpDspDrafter requires backbone_hidden_size ({bh}) in 256..=4096 and multiple of 256"
            ));
        }
        if h == 0 || h > 1024 || h % 256 != 0 {
            return Err(format!(
                "Gemma4MtpDspDrafter requires hidden_size ({h}) in 256..=1024 and multiple of 256"
            ));
        }
        if inter == 0 || inter > 4096 || inter % 256 != 0 {
            return Err(format!(
                "Gemma4MtpDspDrafter requires intermediate_size ({inter}) in 256..=4096 and multiple of 256"
            ));
        }
        if cfg.num_hidden_layers == 0 || cfg.num_hidden_layers > MTP_GEMMA4_MAX_LAYERS {
            return Err(format!(
                "Gemma4MtpDspDrafter requires 1..={MTP_GEMMA4_MAX_LAYERS} layers, got {}",
                cfg.num_hidden_layers
            ));
        }
        if nh == 0 || n_kv == 0 || nh % n_kv != 0 || nh > 16 || nh * hd_s > 4096 || nh * hd_f > 4096 {
            return Err(format!(
                "Gemma4MtpDspDrafter unsupported attention geometry (nh={nh}, n_kv={n_kv}, hd_s={hd_s}, hd_f={hd_f})"
            ));
        }
        if hd_s < 64 || hd_s % 64 != 0 || hd_f < 64 || hd_f % 64 != 0 {
            return Err(format!(
                "Gemma4MtpDspDrafter requires head_dim ({hd_s}) and global_head_dim ({hd_f}) multiples of 64"
            ));
        }
        if cfg.use_ordered_embeddings {
            if h != 256 {
                return Err(format!(
                    "Gemma4MtpDspDrafter clustered head requires hidden_size == 256, got {h}"
                ));
            }
            if cfg.num_centroids == 0 || cfg.vocab_size % cfg.num_centroids != 0 {
                return Err(format!(
                    "Gemma4MtpDspDrafter vocab_size ({}) not divisible by num_centroids ({})",
                    cfg.vocab_size, cfg.num_centroids
                ));
            }
            let per_c = cfg.vocab_size / cfg.num_centroids;
            let k_cent = cfg.centroid_intermediate_top_k.min(cfg.num_centroids);
            if k_cent == 0 || k_cent * per_c > 16384 {
                return Err(format!(
                    "Gemma4MtpDspDrafter clustered candidate count ({} * {per_c}) exceeds 16384",
                    k_cent
                ));
            }
        }

        let kv_layout = model.kv_layout();
        let (sw_idx, fl_idx) = gemma4_mtp_kv_layer_indices(kv_layout)?;
        let sw_desc = kv_layout[sw_idx];
        let fl_desc = kv_layout[fl_idx];
        if sw_desc.n_kv != n_kv || sw_desc.head_dim != hd_s {
            return Err(format!(
                "Gemma4MtpDspDrafter target sliding KV ({}, hd={}) mismatches drafter ({n_kv}, hd={hd_s})",
                sw_desc.n_kv, sw_desc.head_dim
            ));
        }
        if fl_desc.n_kv != n_kv || fl_desc.head_dim != hd_f {
            return Err(format!(
                "Gemma4MtpDspDrafter target full KV ({}, hd={}) mismatches drafter ({n_kv}, hd={hd_f})",
                fl_desc.n_kv, fl_desc.head_dim
            ));
        }
        let max_cap = hex_kv_max_ctx_cap(model.kv_format());
        if fl_desc.cap > max_cap {
            return Err(format!(
                "Gemma4MtpDspDrafter target full KV cap ({}) exceeds max supported ({max_cap}) for {:?}",
                fl_desc.cap,
                model.kv_format()
            ));
        }

        let t0 = Instant::now();
        let st = SafetensorsFile::open(dir.join("model.safetensors"))?;
        let layout = Gemma4MtpSlabLayout::compute(&cfg)?;

        let mut weight_map = RpcmemMapping::alloc_zeroed(Arc::clone(&model.rpc), layout.total_bytes)?;
        let (layer_scalars, token_ordering) =
            pack_gemma4_mtp_trunk_into(&st, &cfg, &layout, num_threads, weight_map.as_mut_slice())?;
        let weight_va = weight_map.sync_and_map(model.dsp_handle, "mtp_gemma4_trunk")?;

        let head_total = q8_g32_total_bytes(cfg.vocab_size, h);
        let mut head_map = RpcmemMapping::alloc_zeroed(Arc::clone(&model.rpc), head_total)?;
        let head_sc_off = pack_gemma4_mtp_head_q8_into(
            &st,
            cfg.vocab_size,
            h,
            &token_ordering,
            num_threads,
            head_map.as_mut_slice(),
        )?;
        let head_va = head_map.sync_and_map(model.dsp_handle, "mtp_gemma4_head")?;

        let (inv_freq_sliding, inv_freq_full) = compute_gemma4_mtp_inv_freq(&cfg);
        let rope_cs_buf = vec![0.0f32; hd_s + hd_f];

        let profile = std::env::var("AEGON_MTP_PROFILE")
            .ok()
            .filter(|v| !v.is_empty() && v != "0")
            .is_some();

        eprintln!(
            "aegon: Gemma 4 MTP NPU drafter ready (bh={bh} h={h} L={} Q8_G32 trunk={:.1}MiB head={:.1}MiB cluster_ordered={} in {:.0}ms)",
            cfg.num_hidden_layers,
            layout.total_bytes as f64 / (1024.0 * 1024.0),
            head_total as f64 / (1024.0 * 1024.0),
            cfg.use_ordered_embeddings,
            elapsed_ms(Some(t0))
        );

        Ok(Self {
            cfg,
            confidence_threshold: 0.0,
            draft_dir: Some(dir.to_path_buf()),
            layout,
            layer_scalars,
            weight_va,
            head_va,
            head_sc_off: head_sc_off as u32,
            lm_head_va,
            lm_head_sc_off,
            lm_head_layout: u32::from(model.lm_head_striped()),
            sw_desc,
            fl_desc,
            head_map,
            weight_map,
            model,
            bound_kv_va: 0,
            kv_len: 0,
            inv_freq_sliding,
            inv_freq_full,
            rope_cs_buf,
            profile,
        })
    }

    pub fn validate_against_target(
        dcfg: &Gemma4MtpConfig,
        tcfg: &Gemma4Config,
    ) -> Result<(), String> {
        FastGemma4MtpDrafter::validate_against_target(dcfg, tcfg)
    }

    #[inline]
    pub fn draft_dir(&self) -> Option<&Path> {
        self.draft_dir.as_deref()
    }

    #[inline]
    pub fn bind_target_kv_va(&mut self, kv_va: u32) {
        self.bound_kv_va = kv_va;
    }

    #[inline]
    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    #[inline]
    pub fn set_kv_len(&mut self, kv_len: usize) {
        self.kv_len = kv_len;
    }

    pub fn reset(&mut self) {
        self.kv_len = 0;
    }

    fn build_desc(&self, last_token: u32, k_max: usize, kv_va: u32, kv_len: usize) -> MtpGemma4Desc {
        let mut layers = [MtpGemma4LayerDesc::default(); MTP_GEMMA4_MAX_LAYERS];
        for (i, (lo, &lsc)) in self.layout.layers.iter().zip(&self.layer_scalars).enumerate() {
            layers[i] = MtpGemma4LayerDesc {
                is_sliding: u32::from(lo.is_sliding),
                head_dim: lo.head_dim as u32,
                layer_scalar: lsc,
                in_ln_off: lo.in_ln_off,
                q_qs_off: lo.q_qs_off,
                q_sc_off: lo.q_sc_off,
                q_norm_off: lo.q_norm_off,
                o_qs_off: lo.o_qs_off,
                o_sc_off: lo.o_sc_off,
                post_attn_ln_off: lo.post_attn_ln_off,
                pre_ffn_ln_off: lo.pre_ffn_ln_off,
                gate_qs_off: lo.gate_qs_off,
                gate_sc_off: lo.gate_sc_off,
                up_qs_off: lo.up_qs_off,
                up_sc_off: lo.up_sc_off,
                down_qs_off: lo.down_qs_off,
                down_sc_off: lo.down_sc_off,
                post_ffn_ln_off: lo.post_ffn_ln_off,
            };
        }

        let per_c = if self.cfg.use_ordered_embeddings && self.cfg.num_centroids > 0 {
            self.cfg.vocab_size / self.cfg.num_centroids
        } else {
            0
        };

        MtpGemma4Desc {
            subop: MTP_SUBOP_GEMMA4_DRAFT,
            lm_head_dtype: MAT_DTYPE_Q4_G32,
            lm_head_layout: self.lm_head_layout,
            use_ordered_embeddings: u32::from(self.cfg.use_ordered_embeddings),
            backbone_hidden_size: self.cfg.backbone_hidden_size as u32,
            hidden_size: self.cfg.hidden_size as u32,
            intermediate_size: self.cfg.intermediate_size as u32,
            num_layers: self.cfg.num_hidden_layers as u32,
            num_heads: self.cfg.num_attention_heads as u32,
            num_kv_heads: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            global_head_dim: self.cfg.global_head_dim as u32,
            sliding_window: self.cfg.sliding_window as u32,
            vocab_size: self.cfg.vocab_size as u32,
            num_centroids: self.cfg.num_centroids as u32,
            top_k: self.cfg.centroid_intermediate_top_k as u32,
            per_centroid: per_c as u32,
            k_max: k_max as u32,
            last_token,
            kv_len: kv_len as u32,
            sw_kv_cap: self.sw_desc.cap as u32,
            fl_kv_cap: self.fl_desc.cap as u32,
            sw_k_off: self.sw_desc.k_off as u32,
            sw_v_off: self.sw_desc.v_off as u32,
            fl_k_off: self.fl_desc.k_off as u32,
            fl_v_off: self.fl_desc.v_off as u32,
            rms_norm_eps: self.cfg.rms_norm_eps,
            embed_scale: (self.cfg.backbone_hidden_size as f32).sqrt(),
            conf_threshold: self.confidence_threshold,
            weight_slab_va: self.weight_va,
            head_qs_va: self.head_va,
            head_sc_off: self.head_sc_off,
            token_ordering_off: self.layout.token_ordering_off,
            target_kv_va: kv_va,
            target_lm_head_va: self.lm_head_va,
            target_lm_head_sc_off: self.lm_head_sc_off,
            pre_qs_off: self.layout.pre_qs_off,
            pre_sc_off: self.layout.pre_sc_off,
            post_qs_off: self.layout.post_qs_off,
            post_sc_off: self.layout.post_sc_off,
            final_norm_off: self.layout.final_norm_off,
            centroids_qs_off: self.layout.centroids_qs_off,
            centroids_sc_off: self.layout.centroids_sc_off,
            kv_format: hex_kv_format_to_dsp_u32(self.model.kv_format(), false),
            layers,
        }
    }

    /// Draft up to `k_max` greedy tokens in ONE FastRPC call reading directly from the target
    /// session's committed DSP KV cache at `kv_len = sess.pos`.
    pub fn draft_with_session(
        &mut self,
        sess: &Gemma4HexagonSession,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        let kv_va = sess.kv_dsp_va().ok_or_else(|| {
            "Gemma4MtpDspDrafter requires target session with statically mapped kv_dsp_va".to_string()
        })?;
        self.draft_with_kv(last_token, last_hidden, k_max, kv_va, sess.pos, out_tokens, out_confidence)
    }

    /// Draft up to `k_max` greedy tokens using an explicit target DSP `kv_va` and `kv_len`.
    pub fn draft_with_kv(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        kv_va: u32,
        kv_len: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        out_tokens.clear();
        out_confidence.clear();
        if k_max == 0 {
            return Ok(());
        }
        let bh = self.cfg.backbone_hidden_size;
        if last_hidden.len() != bh {
            return Err(format!(
                "Gemma4MtpDspDrafter::draft_with_kv: last_hidden len {} != backbone_hidden_size {bh}",
                last_hidden.len()
            ));
        }
        if kv_len > self.fl_desc.cap {
            return Err(format!(
                "Gemma4MtpDspDrafter::draft_with_kv: kv_len ({kv_len}) exceeds full KV capacity ({})",
                self.fl_desc.cap
            ));
        }
        if kv_len > 0 && kv_va == 0 {
            return Err("Gemma4MtpDspDrafter::draft_with_kv: missing target kv_dsp_va".to_string());
        }

        let eff_k = k_max.min(MTP_MAX_DRAFT_K);
        fill_gemma4_mtp_rope_cs(
            kv_len,
            &self.inv_freq_sliding,
            &self.inv_freq_full,
            &mut self.rope_cs_buf,
        );

        let desc = self.build_desc(last_token, eff_k, kv_va, kv_len);
        let mut out = MtpDraftOut::default();
        let mut stats = [0u64; 8];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const MtpGemma4Desc) as *mut c_void,
                    n_len: std::mem::size_of::<MtpGemma4Desc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: last_hidden.as_ptr() as *mut c_void,
                    n_len: last_hidden.len() * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.rope_cs_buf.as_ptr() as *mut c_void,
                    n_len: self.rope_cs_buf.len() * 4,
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
        let t0 = Instant::now();
        self.model
            .rpc
            .invoke(self.model.dsp_handle, DSP_METHOD_MTP, 3, 2, &mut args)?;
        let wall_ms = elapsed_ms(Some(t0));

        let produced = (out.produced as usize).min(eff_k);
        for i in 0..produced {
            out_tokens.push(out.tokens[i]);
            out_confidence.push(out.probs[i]);
        }
        self.kv_len = kv_len;

        if self.profile {
            eprintln!(
                "[mtp-g4-dsp] kv={} k={}/{} wall={:.3}ms dsp={:.3}ms (trunk={:.3} attn={:.3} head={:.3} red={:.3})",
                kv_len,
                produced,
                eff_k,
                wall_ms,
                ticks_to_ms(stats[1]),
                ticks_to_ms(stats[2]),
                ticks_to_ms(stats[3]),
                ticks_to_ms(stats[4]),
                ticks_to_ms(stats[5]),
            );
        }

        let _ = (&self.head_map, &self.weight_map);
        Ok(())
    }
}

impl MtpDrafter for Gemma4MtpDspDrafter {
    fn reset(&mut self) {
        Gemma4MtpDspDrafter::reset(self);
    }

    fn commit(&mut self, _tokens: &[u32], _hiddens: &[f32]) -> Result<(), String> {
        Ok(())
    }

    fn rollback(&mut self, keep_len: usize) {
        self.kv_len = self.kv_len.min(keep_len);
    }

    fn draft(
        &mut self,
        last_token: u32,
        last_hidden: &[f32],
        k_max: usize,
        out_tokens: &mut Vec<u32>,
        out_confidence: &mut Vec<f32>,
    ) -> Result<(), String> {
        self.draft_with_kv(
            last_token,
            last_hidden,
            k_max,
            self.bound_kv_va,
            self.kv_len,
            out_tokens,
            out_confidence,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::mtp_weights::{SafetensorDtype, encode_safetensors};
    use aegon_core::quant::f16_to_f32;

    fn synthetic_g4_cfg(bh: usize, n_kv: usize, vocab: usize, ordered: bool) -> Gemma4MtpConfig {
        Gemma4MtpConfig {
            backbone_hidden_size: bh,
            hidden_size: 256,
            intermediate_size: 2048,
            vocab_size: vocab,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: n_kv,
            head_dim: 256,
            global_head_dim: 512,
            sliding_window: 512,
            rms_norm_eps: 1e-6,
            rope_theta_sliding: 10_000.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 0.25,
            layer_types: vec![
                LayerType::Sliding,
                LayerType::Sliding,
                LayerType::Sliding,
                LayerType::Full,
            ],
            use_ordered_embeddings: ordered,
            num_centroids: 2048,
            centroid_intermediate_top_k: 32,
        }
    }

    #[test]
    fn gemma4_mtp_slab_layout_alignment_and_sizes() {
        for (bh, n_kv, min_mb, max_mb) in [(1536, 1, 11, 15), (2560, 2, 12, 16)] {
            let cfg = synthetic_g4_cfg(bh, n_kv, 262_144, true);
            let lay = Gemma4MtpSlabLayout::compute(&cfg).unwrap();
            assert_eq!(lay.total_bytes % 4096, 0);
            assert!(
                lay.total_bytes >= min_mb * 1024 * 1024 && lay.total_bytes <= max_mb * 1024 * 1024,
                "unexpected slab size {} for bh={bh}",
                lay.total_bytes
            );
            for off in [
                lay.pre_qs_off,
                lay.pre_sc_off,
                lay.post_qs_off,
                lay.post_sc_off,
                lay.final_norm_off,
                lay.centroids_qs_off,
                lay.centroids_sc_off,
                lay.token_ordering_off,
            ] {
                assert_eq!(off % 128, 0, "offset {off} not 128B aligned");
            }
            for l in &lay.layers {
                for off in [
                    l.in_ln_off,
                    l.q_qs_off,
                    l.q_sc_off,
                    l.q_norm_off,
                    l.o_qs_off,
                    l.o_sc_off,
                    l.post_attn_ln_off,
                    l.pre_ffn_ln_off,
                    l.gate_qs_off,
                    l.gate_sc_off,
                    l.up_qs_off,
                    l.up_sc_off,
                    l.down_qs_off,
                    l.down_sc_off,
                    l.post_ffn_ln_off,
                ] {
                    assert_eq!(off % 128, 0, "layer offset {off} not 128B aligned");
                }
            }
        }
    }

    #[test]
    fn cluster_ordered_head_packing_reorders_rows_exactly() {
        let vocab = 16usize;
        let h = 256usize;
        let mut raw_f32 = vec![0.0f32; vocab * h];
        for tok in 0..vocab {
            for d in 0..h {
                raw_f32[tok * h + d] = ((tok as f32 + 1.0) * 0.05) * (((d % 17) as f32) - 8.0);
            }
        }
        let raw_bytes: Vec<u8> = raw_f32.iter().flat_map(|f| f.to_le_bytes()).collect();
        let st_bytes = encode_safetensors(&[(
            "model.embed_tokens.weight",
            SafetensorDtype::F32,
            &[vocab, h],
            &raw_bytes,
        )]);
        let st = SafetensorsFile::from_bytes(st_bytes).unwrap();

        let ordering: Vec<u32> = (0..vocab as u32).rev().collect();
        let mut dst = vec![0u8; q8_g32_total_bytes(vocab, h)];
        let sc_off = pack_gemma4_mtp_head_q8_into(&st, vocab, h, &ordering, 2, &mut dst).unwrap();
        assert_eq!(sc_off, q8_g32_scales_offset(vocab, h));

        // Verify ordered row r holds dequantized weights of token `ordering[r]`.
        let n_g = h / 32;
        for (dst_r, &tok) in ordering.iter().enumerate() {
            for g in 0..n_g {
                let s_off = sc_off + (dst_r * n_g + g) * 2;
                let sc = f16_to_f32(u16::from_le_bytes([dst[s_off], dst[s_off + 1]]));
                for j in 0..32 {
                    let q = dst[dst_r * h + g * 32 + j] as i8;
                    let approx = (q as f32) * sc;
                    let exact = raw_f32[(tok as usize) * h + g * 32 + j];
                    assert!(
                        (approx - exact).abs() < 0.05,
                        "row {dst_r} (tok {tok}) d={}: approx={approx} exact={exact}",
                        g * 32 + j
                    );
                }
            }
        }
    }

    #[test]
    fn rope_cs_matches_proportional_full_and_sliding() {
        let cfg = synthetic_g4_cfg(1536, 1, 262_144, true);
        let (inv_s, inv_f) = compute_gemma4_mtp_inv_freq(&cfg);
        assert_eq!(inv_s.len(), 128);
        assert_eq!(inv_f.len(), 256);
        // First 64 angles of full layer rotate, remaining 192 are NoPE (inv_freq == 0.0 -> cos=1, sin=0)
        assert!(inv_f[63] > 0.0);
        assert_eq!(inv_f[64], 0.0);
        let mut buf = vec![0.0f32; cfg.head_dim + cfg.global_head_dim];
        fill_gemma4_mtp_rope_cs(77, &inv_s, &inv_f, &mut buf);
        assert!((buf[0] - (77.0f32 * inv_s[0]).cos()).abs() < 1e-6);
        assert!((buf[128] - (77.0f32 * inv_s[0]).sin()).abs() < 1e-6);
        assert_eq!(buf[256 + 64], 1.0);
        assert_eq!(buf[256 + 256 + 64], 0.0);
    }
}
