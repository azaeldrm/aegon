use std::sync::Arc;

use aegon_core::dory2::{Dory2Config, Dory2LayerKind, Dory2Region};
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::gguf::GgmlType;
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{TensorView, WeightSource};

use crate::ops::SlabBuilder;
use crate::vk::{
    MatSlice, VK_CONTEXT_SCRATCH_BYTES, VkBuf, VkContext, build_lm_head_chunks_auto,
    push_matrix_auto_allow_fitq, vk_device_shares_system_ram,
};

pub(crate) const DORY2_PREFILL_BATCH: usize = 256;

#[derive(Clone, Copy)]
pub(crate) enum Dory2Mat {
    Quant(MatSlice),
    Bf16 {
        word_off: u32,
        rows: u32,
        cols: u32,
    },
}

impl Dory2Mat {
    #[inline]
    pub(crate) fn rows(self) -> u32 {
        match self {
            Self::Quant(m) => m.rows,
            Self::Bf16 { rows, .. } => rows,
        }
    }

    #[inline]
    pub(crate) fn cols(self) -> u32 {
        match self {
            Self::Quant(m) => m.cols,
            Self::Bf16 { cols, .. } => cols,
        }
    }

    #[inline]
    pub(crate) fn had_log2(self) -> u32 {
        match self {
            Self::Quant(m) => m.had_log2,
            Self::Bf16 { .. } => 0,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SlabMat {
    pub(crate) slab_idx: usize,
    pub(crate) mat: Dory2Mat,
}

pub(crate) struct Dory2LmHeadChunk {
    pub(crate) slab: VkBuf,
    pub(crate) mat: Dory2Mat,
    pub(crate) row_start: u32,
}

pub(crate) struct VkLoopCond {
    pub(crate) down: SlabMat,
    pub(crate) up: SlabMat,
    pub(crate) gamma_f32: u32,
    pub(crate) beta_f32: u32,
    pub(crate) gate_f32: u32,
    pub(crate) adapter_gate_f32: u32,
}

pub(crate) enum VkLayerMixer {
    Gdp {
        in_mat: SlabMat,
        out_mat: SlabMat,
        conv_w_f32: u32,
        a_log_f32: u32,
        dt_bias_f32: u32,
        norm_w_f32: u32,
    },
    Attention {
        q: SlabMat,
        k: SlabMat,
        v: SlabMat,
        o: SlabMat,
    },
    Mlp {
        up: SlabMat,
        down: SlabMat,
    },
}

pub(crate) struct VkDory2Layer {
    pub(crate) param_slab_idx: usize,
    pub(crate) norm_f32: u32,
    pub(crate) cond: Option<VkLoopCond>,
    pub(crate) mixer: VkLayerMixer,
}

pub struct Dory2VulkanModel {
    pub weights: WeightSource,
    pub cfg: Dory2Config,
    pub tokenizer: AegonTokenizer,
    pub vk: Arc<VkContext>,
    pub(crate) slabs: Vec<VkBuf>,
    pub(crate) loop_param_slab: VkBuf,
    pub(crate) entry_norm_f32: u32,
    pub(crate) base_alpha_f32: u32,
    pub(crate) entry_gamma_f32: u32,
    pub(crate) entry_beta_f32: u32,
    pub(crate) input_mix_f32: u32,
    pub(crate) exit_gate_f32: u32,
    pub(crate) state_proj_bias_f32: u32,
    pub(crate) state_proj: SlabMat,
    pub(crate) final_norm_slab: VkBuf,
    pub(crate) final_norm_f32: u32,
    pub(crate) layers: Vec<VkDory2Layer>,
    pub(crate) lm_chunks: Vec<Dory2LmHeadChunk>,
    pub(crate) max_ctx: usize,
}

// SAFETY: VkContext and VkBuf are thread-safe Vulkan handle wrappers synchronized by VkContext.
unsafe impl Send for Dory2VulkanModel {}
// SAFETY: VkContext and VkBuf are thread-safe Vulkan handle wrappers synchronized by VkContext.
unsafe impl Sync for Dory2VulkanModel {}

impl Drop for Dory2VulkanModel {
    fn drop(&mut self) {
        for s in self.slabs.drain(..) {
            self.vk.free_buffer(s);
        }
        let empty = VkBuf {
            buffer: 0,
            memory: 0,
            size: 0,
            mapped: std::ptr::null_mut(),
        };
        let lp = std::mem::replace(&mut self.loop_param_slab, empty);
        if lp.buffer != 0 {
            self.vk.free_buffer(lp);
        }
        let fn_slab = std::mem::replace(
            &mut self.final_norm_slab,
            VkBuf {
                buffer: 0,
                memory: 0,
                size: 0,
                mapped: std::ptr::null_mut(),
            },
        );
        if fn_slab.buffer != 0 {
            self.vk.free_buffer(fn_slab);
        }
        for c in self.lm_chunks.drain(..) {
            self.vk.free_buffer(c.slab);
        }
    }
}

#[cfg(unix)]
fn madvise_dontneed_slice(bytes: &[u8]) {
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    const MADV_DONTNEED: i32 = 4;
    if bytes.is_empty() {
        return;
    }
    // SAFETY: getpagesize has no preconditions and returns the OS page size.
    let ps = unsafe { getpagesize() };
    let page_size = if ps > 0 && (ps as usize).is_power_of_two() {
        ps as usize
    } else {
        4096
    };
    if let Some((start, end)) =
        aegon_core::weights::interior_page_range(bytes.as_ptr() as usize, bytes.len(), page_size)
    {
        // SAFETY: start..end is an interior page-aligned subrange of the mmap-backed slice.
        unsafe {
            madvise(start as *mut std::ffi::c_void, end - start, MADV_DONTNEED);
        }
    }
}

#[cfg(not(unix))]
fn madvise_dontneed_slice(_bytes: &[u8]) {}

fn release_matrix_pages(weights: &WeightSource, name: &str) {
    if name == "token_embd.weight" {
        return;
    }
    if let Ok(view) = weights.matrix(name) {
        let bytes = match view {
            TensorView::AegonQ4Soa { bytes, .. }
            | TensorView::AegonQ4RowPacked { bytes, .. }
            | TensorView::AegonQ8RowPacked { bytes, .. }
            | TensorView::AegonQ3Soa { bytes, .. }
            | TensorView::AegonQ2G32Soa { bytes, .. }
            | TensorView::AegonQ2G64Soa { bytes, .. }
            | TensorView::AegonFitq { bytes, .. }
            | TensorView::Gguf { bytes, .. } => bytes,
        };
        madvise_dontneed_slice(bytes);
    }
}

fn packed_dory2_matrix_bytes(weights: &WeightSource, name: &str) -> Result<usize, String> {
    let view = weights.matrix(name)?;
    let sz = match view {
        TensorView::Gguf {
            ggml_type: GgmlType::BF16,
            bytes,
            ..
        } => bytes.len(),
        _ if weights.is_fitq(name) => weights.fitq_matrix_size_bytes(name)?,
        _ if weights.is_q2_g64(name) => weights.q2_g64_soa_size_bytes(name)?,
        _ if weights.is_q2_g32(name) => weights.q2_g32_soa_size_bytes(name)?,
        _ if weights.is_q3_g32(name) => weights.q3_soa_size_bytes(name)?,
        _ => weights.q4_soa_size_bytes(name)?,
    };
    Ok(align_up(sz as u64, DATA_ALIGN) as usize)
}

#[inline]
fn packed_f32_bytes(elems: usize) -> usize {
    align_up((elems * 4) as u64, DATA_ALIGN) as usize
}

fn push_f32_exact(
    sb: &mut SlabBuilder,
    weights: &WeightSource,
    name: &str,
    exp_len: usize,
) -> Result<u32, String> {
    let v = weights.read_f32_vec(name)?;
    if v.len() != exp_len {
        return Err(format!(
            "dory2 tensor '{name}' len {} != expected {exp_len}",
            v.len()
        ));
    }
    Ok(sb.push_f32_slice(&v))
}

fn push_dory2_matrix(
    vk: &VkContext,
    slabs: &mut Vec<VkBuf>,
    sb: &mut SlabBuilder,
    pending_release: &mut Vec<String>,
    max_slab_bytes: usize,
    weights: &WeightSource,
    name: &str,
    exp_rows: usize,
    exp_cols: usize,
) -> Result<SlabMat, String> {
    let needed = packed_dory2_matrix_bytes(weights, name)?;
    let projected = align_up((sb.data.len() + needed + DATA_ALIGN as usize) as u64, 256) as usize;
    if !sb.data.is_empty() && projected > max_slab_bytes {
        let finished = std::mem::take(sb);
        slabs.push(finished.upload(vk)?);
        for released in pending_release.drain(..) {
            release_matrix_pages(weights, &released);
        }
    }
    let slab_idx = slabs.len();
    let view = weights.matrix(name)?;
    let mat = match view {
        TensorView::Gguf {
            ggml_type: GgmlType::BF16,
            bytes,
            rows,
            cols,
        } => {
            if rows != exp_rows || cols != exp_cols {
                return Err(format!(
                    "dory2 tensor '{name}' shape [{rows}, {cols}] != expected [{exp_rows}, {exp_cols}]"
                ));
            }
            if !cols.is_multiple_of(4) {
                return Err(format!(
                    "dory2 BF16 tensor '{name}' cols={cols} must be a multiple of 4"
                ));
            }
            let aligned = align_up(sb.data.len() as u64, DATA_ALIGN) as usize;
            sb.data.resize(aligned, 0);
            let start = sb.data.len();
            sb.data.extend_from_slice(bytes);
            Dory2Mat::Bf16 {
                word_off: (start / 4) as u32,
                rows: rows as u32,
                cols: cols as u32,
            }
        }
        TensorView::Gguf {
            ggml_type: GgmlType::F32,
            ..
        } => {
            return Err(format!(
                "dory2 Vulkan backend does not support F32 weight matrix '{name}'; pack as Q4G32 or BF16"
            ));
        }
        _ => {
            let ms = push_matrix_auto_allow_fitq(sb, weights, name)?;
            if ms.rows as usize != exp_rows || ms.cols as usize != exp_cols {
                return Err(format!(
                    "dory2 tensor '{name}' shape [{}, {}] != expected [{exp_rows}, {exp_cols}]",
                    ms.rows, ms.cols
                ));
            }
            Dory2Mat::Quant(ms)
        }
    };
    pending_release.push(name.to_string());
    Ok(SlabMat { slab_idx, mat })
}

fn build_dory2_lm_head_chunks(
    vk: &VkContext,
    weights: &WeightSource,
    name: &str,
    exp_rows: usize,
    exp_cols: usize,
) -> Result<Vec<Dory2LmHeadChunk>, String> {
    const MAX_CHUNK_BYTES: usize = 112 * 1024 * 1024;
    let view = weights.matrix(name)?;
    match view {
        TensorView::Gguf {
            ggml_type: GgmlType::BF16,
            bytes,
            rows,
            cols,
        } => {
            if rows != exp_rows || cols != exp_cols {
                return Err(format!(
                    "dory2 tensor '{name}' shape [{rows}, {cols}] != expected [{exp_rows}, {exp_cols}]"
                ));
            }
            if !cols.is_multiple_of(4) {
                return Err(format!(
                    "dory2 BF16 tensor '{name}' cols={cols} must be a multiple of 4"
                ));
            }
            let row_bytes = cols * 2;
            let max_rows = ((MAX_CHUNK_BYTES / row_bytes.max(1)) & !15usize).max(16);
            let mut chunks = Vec::new();
            let mut row_start = 0usize;
            while row_start < rows {
                let row_count = max_rows.min(rows - row_start);
                let mut sb = SlabBuilder::new();
                sb.data.extend_from_slice(
                    &bytes[row_start * row_bytes..(row_start + row_count) * row_bytes],
                );
                let slab = sb.upload(vk)?;
                chunks.push(Dory2LmHeadChunk {
                    slab,
                    mat: Dory2Mat::Bf16 {
                        word_off: 0,
                        rows: row_count as u32,
                        cols: cols as u32,
                    },
                    row_start: row_start as u32,
                });
                row_start += row_count;
            }
            Ok(chunks)
        }
        TensorView::Gguf {
            ggml_type: GgmlType::F32,
            ..
        } => Err(format!(
            "dory2 Vulkan backend does not support F32 weight matrix '{name}'; pack as Q4G32 or BF16"
        )),
        _ => {
            let chunks = build_lm_head_chunks_auto(vk, weights, name)?;
            let total_rows: usize = chunks.iter().map(|c| c.mat.rows as usize).sum();
            let cols = chunks.first().map_or(0, |c| c.mat.cols as usize);
            if total_rows != exp_rows || cols != exp_cols {
                return Err(format!(
                    "dory2 tensor '{name}' shape [{total_rows}, {cols}] != expected [{exp_rows}, {exp_cols}]"
                ));
            }
            Ok(chunks
                .into_iter()
                .map(|c| Dory2LmHeadChunk {
                    slab: c.slab,
                    mat: Dory2Mat::Quant(c.mat),
                    row_start: c.row_start,
                })
                .collect())
        }
    }
}

fn validate_dory2_vk_config(cfg: &Dory2Config) -> Result<(), String> {
    cfg.validate()?;
    if !cfg.hidden_size.is_multiple_of(4) {
        return Err(format!(
            "dory2 Vulkan requires hidden_size ({}) % 4 == 0",
            cfg.hidden_size
        ));
    }
    if cfg.conv_kernel != 4 {
        return Err(format!(
            "dory2 Vulkan requires conv_kernel == 4, got {}",
            cfg.conv_kernel
        ));
    }
    if cfg.gdp_value_dim > 32
        || cfg.gdp_key_dim > 64
        || cfg.gdp_writes > 4
        || !cfg.gdp_value_dim.is_multiple_of(4)
        || !cfg.gdp_key_dim.is_multiple_of(4)
    {
        return Err(format!(
            "dory2 Vulkan GDP limits exceeded: dv={} (<=32, %4==0), dk={} (<=64, %4==0), writes={} (<=4)",
            cfg.gdp_value_dim, cfg.gdp_key_dim, cfg.gdp_writes
        ));
    }
    if cfg.head_dim < 64 || !cfg.head_dim.is_multiple_of(64) || cfg.head_dim > 512 {
        return Err(format!(
            "dory2 Vulkan requires head_dim in {{64,128,256,512}}, got {}",
            cfg.head_dim
        ));
    }
    Ok(())
}

pub fn planned_dory2_vulkan_bytes(weights: &WeightSource, max_ctx: usize) -> Result<u64, String> {
    let cfg = weights.load_dory2_config()?;
    validate_dory2_vk_config(&cfg)?;
    let hs = cfg.hidden_size;
    let vd = cfg.gdp_value_total();
    let conv_ch = cfg.conv_channels();
    let cond_rows = cfg.cond_rows();
    let rank = cfg.adapter_rank;

    let mut total = VK_CONTEXT_SCRATCH_BYTES;
    total = total
        .saturating_add(packed_dory2_matrix_bytes(weights, "output.weight")? as u64)
        .saturating_add(packed_dory2_matrix_bytes(weights, "loop.state_proj.weight")? as u64)
        .saturating_add(packed_f32_bytes(hs) as u64 * 4)
        .saturating_add(packed_f32_bytes(cond_rows * hs) as u64 * 4);

    for l in 0..cfg.num_layers() {
        let p = format!("blk.{l}");
        total = total.saturating_add(packed_f32_bytes(hs) as u64);
        match cfg.region(l) {
            Dory2Region::Input => {}
            Dory2Region::Recurrent | Dory2Region::Output => {
                let rows = if cfg.region(l) == Dory2Region::Recurrent {
                    cond_rows
                } else {
                    cfg.max_loops
                };
                total = total
                    .saturating_add(packed_dory2_matrix_bytes(weights, &format!("{p}.loop_down.weight"))? as u64)
                    .saturating_add(packed_dory2_matrix_bytes(weights, &format!("{p}.loop_up.weight"))? as u64)
                    .saturating_add(packed_f32_bytes(rows * hs) as u64 * 3)
                    .saturating_add(packed_f32_bytes(rows * rank) as u64);
            }
        }
        match cfg.layer_kinds[l] {
            Dory2LayerKind::Gdp => {
                total = total
                    .saturating_add(packed_dory2_matrix_bytes(weights, &format!("{p}.gdp_in.weight"))? as u64)
                    .saturating_add(packed_dory2_matrix_bytes(weights, &format!("{p}.gdp_out.weight"))? as u64)
                    .saturating_add(packed_f32_bytes(conv_ch * cfg.conv_kernel) as u64)
                    .saturating_add(packed_f32_bytes(cfg.gdp_value_heads) as u64 * 2)
                    .saturating_add(packed_f32_bytes(vd) as u64);
            }
            Dory2LayerKind::Attention => {
                total = total
                    .saturating_add(packed_dory2_matrix_bytes(weights, &format!("{p}.attn_q.weight"))? as u64)
                    .saturating_add(packed_dory2_matrix_bytes(weights, &format!("{p}.attn_k.weight"))? as u64)
                    .saturating_add(packed_dory2_matrix_bytes(weights, &format!("{p}.attn_v.weight"))? as u64)
                    .saturating_add(packed_dory2_matrix_bytes(weights, &format!("{p}.attn_output.weight"))? as u64);
            }
            Dory2LayerKind::Mlp => {
                total = total
                    .saturating_add(packed_dory2_matrix_bytes(weights, &format!("{p}.ffn_up.weight"))? as u64)
                    .saturating_add(packed_dory2_matrix_bytes(weights, &format!("{p}.ffn_down.weight"))? as u64);
            }
        }
    }

    let loops = cfg.default_loops;
    let mut n_attn = 0u64;
    let mut n_gdp = 0u64;
    for l in 0..cfg.num_layers() {
        let mult = if cfg.region(l) == Dory2Region::Recurrent {
            loops as u64
        } else {
            1
        };
        match cfg.layer_kinds[l] {
            Dory2LayerKind::Attention => n_attn += mult,
            Dory2LayerKind::Gdp => n_gdp += mult,
            Dory2LayerKind::Mlp => {}
        }
    }
    let kv_bytes = Dory2VulkanModel::kv_bytes_per_layer(&cfg, max_ctx) as u64;
    let gdp_bytes = ((cfg.conv_state_len() + cfg.gdp_state_len()) as u64) * 4;
    let act_bytes = (DORY2_PREFILL_BATCH as u64)
        .saturating_mul((6 * hs + cfg.gdp_in_rows() + conv_ch + 2 * vd + cfg.intermediate_size) as u64)
        .saturating_mul(4);
    Ok(total
        .saturating_add(n_attn.saturating_mul(kv_bytes))
        .saturating_add(n_gdp.saturating_mul(gdp_bytes))
        .saturating_add(act_bytes))
}

impl Dory2VulkanModel {
    pub fn kv_bytes_per_layer(cfg: &Dory2Config, ctx: usize) -> usize {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q8_words = ctx * (kv_dim / 4);
        let sc_words = ctx * (kv_dim / 64);
        2 * (q8_words + sc_words) * 4
    }

    pub fn device_bytes(&self) -> usize {
        self.slabs.iter().map(|s| s.size).sum::<usize>()
            + self.loop_param_slab.size
            + self.final_norm_slab.size
            + self.lm_chunks.iter().map(|c| c.slab.size).sum::<usize>()
    }

    pub fn load(weights: WeightSource, max_ctx: usize) -> Result<Self, String> {
        if vk_device_shares_system_ram() {
            let planned = planned_dory2_vulkan_bytes(&weights, max_ctx)?;
            aegon_core::mem_guard::check_pinned_memory(planned, None)?;
        }
        let vk = Arc::new(VkContext::new()?);
        Self::load_with_vk_checked(weights, max_ctx, vk, false)
    }

    pub fn load_with_vk(
        weights: WeightSource,
        max_ctx: usize,
        vk: Arc<VkContext>,
    ) -> Result<Self, String> {
        Self::load_with_vk_checked(weights, max_ctx, vk, true)
    }

    fn load_with_vk_checked(
        weights: WeightSource,
        max_ctx: usize,
        vk: Arc<VkContext>,
        check_mem: bool,
    ) -> Result<Self, String> {
        let cfg = weights.load_dory2_config()?;
        validate_dory2_vk_config(&cfg)?;
        if max_ctx == 0 {
            return Err("dory2 max_ctx must be > 0".into());
        }
        if check_mem && vk_device_shares_system_ram() {
            let planned = planned_dory2_vulkan_bytes(&weights, max_ctx)?;
            aegon_core::mem_guard::check_pinned_memory(planned, None)?;
        }
        let tokenizer = weights.load_tokenizer()?;

        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let vd = cfg.gdp_value_total();
        let conv_ch = cfg.conv_channels();
        let gdp_in_rows = cfg.gdp_in_rows();
        let rank = cfg.adapter_rank;
        let cond_rows = cfg.cond_rows();

        let (emb_rows, emb_cols) = weights.matrix_shape("token_embd.weight")?;
        if emb_rows != vocab || emb_cols != hs {
            return Err(format!(
                "dory2 token_embd.weight shape [{emb_rows}, {emb_cols}] != expected [{vocab}, {hs}]"
            ));
        }

        let max_slab_bytes = (vk.max_storage_buffer_range as usize).min(112 * 1024 * 1024);
        let mut slabs: Vec<VkBuf> = Vec::new();
        let mut sb = SlabBuilder::new();
        let mut pending_release: Vec<String> = Vec::new();

        let mut loop_sb = SlabBuilder::new();
        let entry_norm_f32 = push_f32_exact(&mut loop_sb, &weights, "loop.entry_norm.weight", hs)?;
        let base_alpha_f32 = push_f32_exact(&mut loop_sb, &weights, "loop.base_alpha", hs)?;
        let entry_gamma_f32 =
            push_f32_exact(&mut loop_sb, &weights, "loop.entry_gamma", cond_rows * hs)?;
        let entry_beta_f32 =
            push_f32_exact(&mut loop_sb, &weights, "loop.entry_beta", cond_rows * hs)?;
        let input_mix_f32 =
            push_f32_exact(&mut loop_sb, &weights, "loop.input_mix", cond_rows * hs)?;
        let exit_gate_f32 =
            push_f32_exact(&mut loop_sb, &weights, "loop.exit_gate", cond_rows * hs)?;
        let state_proj_bias_f32 =
            push_f32_exact(&mut loop_sb, &weights, "loop.state_proj.bias", hs)?;
        let loop_param_slab = loop_sb.upload(&vk)?;

        let state_proj = push_dory2_matrix(
            &vk,
            &mut slabs,
            &mut sb,
            &mut pending_release,
            max_slab_bytes,
            &weights,
            "loop.state_proj.weight",
            hs,
            hs,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_layers());
        for l in 0..cfg.num_layers() {
            let p = format!("blk.{l}");
            let mut param_bytes = packed_f32_bytes(hs);
            if cfg.region(l) != Dory2Region::Input {
                let rows = if cfg.region(l) == Dory2Region::Recurrent {
                    cond_rows
                } else {
                    cfg.max_loops
                };
                param_bytes += 3 * packed_f32_bytes(rows * hs) + packed_f32_bytes(rows * rank);
            }
            if cfg.layer_kinds[l] == Dory2LayerKind::Gdp {
                param_bytes += packed_f32_bytes(conv_ch * cfg.conv_kernel)
                    + 2 * packed_f32_bytes(cfg.gdp_value_heads)
                    + packed_f32_bytes(vd);
            }
            let projected =
                align_up((sb.data.len() + param_bytes + DATA_ALIGN as usize) as u64, 256) as usize;
            if !sb.data.is_empty() && projected > max_slab_bytes {
                let finished = std::mem::take(&mut sb);
                slabs.push(finished.upload(&vk)?);
                for released in pending_release.drain(..) {
                    release_matrix_pages(&weights, &released);
                }
            }
            let param_slab_idx = slabs.len();
            let norm_f32 = push_f32_exact(&mut sb, &weights, &format!("{p}.norm.weight"), hs)?;
            let cond_offs = match cfg.region(l) {
                Dory2Region::Input => None,
                Dory2Region::Recurrent | Dory2Region::Output => {
                    let rows = if cfg.region(l) == Dory2Region::Recurrent {
                        cond_rows
                    } else {
                        cfg.max_loops
                    };
                    let gamma_f32 =
                        push_f32_exact(&mut sb, &weights, &format!("{p}.loop_gamma"), rows * hs)?;
                    let beta_f32 =
                        push_f32_exact(&mut sb, &weights, &format!("{p}.loop_beta"), rows * hs)?;
                    let gate_f32 =
                        push_f32_exact(&mut sb, &weights, &format!("{p}.loop_gate"), rows * hs)?;
                    let adapter_gate_f32 = push_f32_exact(
                        &mut sb,
                        &weights,
                        &format!("{p}.loop_adapter_gate"),
                        rows * rank,
                    )?;
                    Some((gamma_f32, beta_f32, gate_f32, adapter_gate_f32))
                }
            };
            let gdp_param_offs = if cfg.layer_kinds[l] == Dory2LayerKind::Gdp {
                let conv_w_f32 = push_f32_exact(
                    &mut sb,
                    &weights,
                    &format!("{p}.gdp_conv.weight"),
                    conv_ch * cfg.conv_kernel,
                )?;
                let a_log_f32 = push_f32_exact(
                    &mut sb,
                    &weights,
                    &format!("{p}.gdp_a_log"),
                    cfg.gdp_value_heads,
                )?;
                let dt_bias_f32 = push_f32_exact(
                    &mut sb,
                    &weights,
                    &format!("{p}.gdp_dt_bias"),
                    cfg.gdp_value_heads,
                )?;
                let norm_w_f32 =
                    push_f32_exact(&mut sb, &weights, &format!("{p}.gdp_norm.weight"), vd)?;
                Some((conv_w_f32, a_log_f32, dt_bias_f32, norm_w_f32))
            } else {
                None
            };

            let cond = if let Some((gamma_f32, beta_f32, gate_f32, adapter_gate_f32)) = cond_offs {
                let down = push_dory2_matrix(
                    &vk,
                    &mut slabs,
                    &mut sb,
                    &mut pending_release,
                    max_slab_bytes,
                    &weights,
                    &format!("{p}.loop_down.weight"),
                    rank,
                    hs,
                )?;
                let up = push_dory2_matrix(
                    &vk,
                    &mut slabs,
                    &mut sb,
                    &mut pending_release,
                    max_slab_bytes,
                    &weights,
                    &format!("{p}.loop_up.weight"),
                    hs,
                    rank,
                )?;
                Some(VkLoopCond {
                    down,
                    up,
                    gamma_f32,
                    beta_f32,
                    gate_f32,
                    adapter_gate_f32,
                })
            } else {
                None
            };

            let mixer = match cfg.layer_kinds[l] {
                Dory2LayerKind::Gdp => {
                    let (conv_w_f32, a_log_f32, dt_bias_f32, norm_w_f32) = gdp_param_offs.unwrap();
                    let in_mat = push_dory2_matrix(
                        &vk,
                        &mut slabs,
                        &mut sb,
                        &mut pending_release,
                        max_slab_bytes,
                        &weights,
                        &format!("{p}.gdp_in.weight"),
                        gdp_in_rows,
                        hs,
                    )?;
                    let out_mat = push_dory2_matrix(
                        &vk,
                        &mut slabs,
                        &mut sb,
                        &mut pending_release,
                        max_slab_bytes,
                        &weights,
                        &format!("{p}.gdp_out.weight"),
                        hs,
                        vd,
                    )?;
                    VkLayerMixer::Gdp {
                        in_mat,
                        out_mat,
                        conv_w_f32,
                        a_log_f32,
                        dt_bias_f32,
                        norm_w_f32,
                    }
                }
                Dory2LayerKind::Attention => {
                    let q = push_dory2_matrix(
                        &vk,
                        &mut slabs,
                        &mut sb,
                        &mut pending_release,
                        max_slab_bytes,
                        &weights,
                        &format!("{p}.attn_q.weight"),
                        q_dim,
                        hs,
                    )?;
                    let k = push_dory2_matrix(
                        &vk,
                        &mut slabs,
                        &mut sb,
                        &mut pending_release,
                        max_slab_bytes,
                        &weights,
                        &format!("{p}.attn_k.weight"),
                        kv_dim,
                        hs,
                    )?;
                    let v = push_dory2_matrix(
                        &vk,
                        &mut slabs,
                        &mut sb,
                        &mut pending_release,
                        max_slab_bytes,
                        &weights,
                        &format!("{p}.attn_v.weight"),
                        kv_dim,
                        hs,
                    )?;
                    let o = push_dory2_matrix(
                        &vk,
                        &mut slabs,
                        &mut sb,
                        &mut pending_release,
                        max_slab_bytes,
                        &weights,
                        &format!("{p}.attn_output.weight"),
                        hs,
                        q_dim,
                    )?;
                    VkLayerMixer::Attention { q, k, v, o }
                }
                Dory2LayerKind::Mlp => {
                    let up = push_dory2_matrix(
                        &vk,
                        &mut slabs,
                        &mut sb,
                        &mut pending_release,
                        max_slab_bytes,
                        &weights,
                        &format!("{p}.ffn_up.weight"),
                        inter,
                        hs,
                    )?;
                    let down = push_dory2_matrix(
                        &vk,
                        &mut slabs,
                        &mut sb,
                        &mut pending_release,
                        max_slab_bytes,
                        &weights,
                        &format!("{p}.ffn_down.weight"),
                        hs,
                        inter,
                    )?;
                    VkLayerMixer::Mlp { up, down }
                }
            };

            layers.push(VkDory2Layer {
                param_slab_idx,
                norm_f32,
                cond,
                mixer,
            });
        }

        if !sb.data.is_empty() {
            slabs.push(sb.upload(&vk)?);
            for released in pending_release.drain(..) {
                release_matrix_pages(&weights, &released);
            }
        }

        let mut fn_sb = SlabBuilder::new();
        let final_norm_f32 = push_f32_exact(&mut fn_sb, &weights, "output_norm.weight", hs)?;
        let final_norm_slab = fn_sb.upload(&vk)?;

        let lm_chunks = build_dory2_lm_head_chunks(&vk, &weights, "output.weight", vocab, hs)?;
        release_matrix_pages(&weights, "output.weight");

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            vk,
            slabs,
            loop_param_slab,
            entry_norm_f32,
            base_alpha_f32,
            entry_gamma_f32,
            entry_beta_f32,
            input_mix_f32,
            exit_gate_f32,
            state_proj_bias_f32,
            state_proj,
            final_norm_slab,
            final_norm_f32,
            layers,
            lm_chunks,
            max_ctx,
        })
    }
}
