//! Shared Vulkan vision primitives: pipelines, weight slab builders, RAII buffers, and dispatchers.

use std::ops::Deref;
use std::ptr;

use aegon_core::quant::f32_to_f16;
use aegon_core::vision_model::VisionWeights;

use crate::vk::{VkBuf, VkContext, VkPipelineObj};

const SPV_VIS_GEMM_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_vis_gemm_f16.spv"));
const SPV_VIS_GEMM_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_vis_gemm_f32.spv"));
const SPV_VIS_ATTN_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_vis_attn_f16.spv"));
const SPV_VIS_ATTN_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_vis_attn_f32.spv"));
const SPV_VIS_NORM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_vis_norm.spv"));
const SPV_VIS_GEMMA4_QKV_NORM_ROPE: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_vis_gemma4_qkv_norm_rope.spv"));
const SPV_VIS_QWEN_ROPE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_vis_qwen_rope.spv"));
const SPV_VIS_ELEM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_vis_elem.spv"));

pub const VK_WHOLE_SIZE: u64 = !0u64;

pub const GEMM_BIAS: u32 = 1;
pub const GEMM_CLAMP_IN: u32 = 2;
pub const GEMM_CLAMP_OUT: u32 = 4;
pub const GEMM_ADD_TO_Y: u32 = 8;
pub const GEMM_GELU_TANH: u32 = 16;
pub const GEMM_GELU_ERF: u32 = 32;

pub const NORM_RMS: u32 = 0;
pub const NORM_RMS_ADD: u32 = 1;
pub const NORM_RMS_UNSCALED: u32 = 2;
pub const NORM_LAYER: u32 = 3;

pub const ELEM_GELU_TANH_MUL: u32 = 0;
pub const ELEM_PATCH_RASTER: u32 = 1;
pub const ELEM_PATCH_BLOCK: u32 = 2;
pub const ELEM_GEMMA4_POS: u32 = 3;
pub const ELEM_QWEN_POS: u32 = 4;
pub const ELEM_GEMMA4_POOL: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmPush {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub w_row_u4: u32,
    pub w_u4_off: u32,
    pub x_v4_off: u32,
    pub y_f32_off: u32,
    pub b_f32_off: u32,
    pub flags: u32,
    pub in_min: f32,
    pub in_max: f32,
    pub out_min: f32,
    pub out_max: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnPush {
    pub seq_len: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub q_v4_off: u32,
    pub k_v4_off: u32,
    pub v_v4_off: u32,
    pub o_v4_off: u32,
    pub q_tok_v4_stride: u32,
    pub kv_tok_v4_stride: u32,
    pub o_tok_v4_stride: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NormPush {
    pub n_rows: u32,
    pub dim: u32,
    pub x_off: u32,
    pub y_off: u32,
    pub w_off: u32,
    pub b_off: u32,
    pub mode: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Gemma4QkvNormRopePush {
    pub n_patches: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub qn_off: u32,
    pub kn_off: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QwenRopePush {
    pub n_patches: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub qkv_off: u32,
    pub row_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ElemPush {
    pub mode: u32,
    pub src_off: u32,
    pub dst_off: u32,
    pub p0: u32,
    pub p1: u32,
    pub p2: u32,
    pub p3: u32,
    pub p4: u32,
    pub p5: u32,
    pub p6: u32,
}

const _: () = {
    const fn check_push<T>(expected: usize) {
        let sz = std::mem::size_of::<T>();
        assert!(sz == expected, "Vision push-constant struct byte size mismatch with shader");
        assert!(sz <= 128, "Vision push-constant struct exceeds guaranteed 128-byte Vulkan 1.1 limit");
        assert!(sz % 4 == 0, "Vision push-constant struct size must be a multiple of 4 bytes");
    }
    check_push::<GemmPush>(52);
    check_push::<AttnPush>(44);
    check_push::<NormPush>(32);
    check_push::<Gemma4QkvNormRopePush>(36);
    check_push::<QwenRopePush>(20);
    check_push::<ElemPush>(40);
};

pub struct VisionPipelines {
    pub gemm_f32: VkPipelineObj,
    pub gemm_f16: Option<VkPipelineObj>,
    pub attn_f32: VkPipelineObj,
    pub attn_f16: Option<VkPipelineObj>,
    pub norm: VkPipelineObj,
    pub gemma4_qkv_norm_rope: VkPipelineObj,
    pub qwen_rope: VkPipelineObj,
    pub elem: VkPipelineObj,
}

impl VisionPipelines {
    pub fn create(vk: &VkContext) -> Result<Self, String> {
        let mut gemm_f32 = None;
        let mut gemm_f16 = None;
        let mut attn_f32 = None;
        let mut attn_f16 = None;
        let mut norm = None;
        let mut gemma4_qkv_norm_rope = None;
        let mut qwen_rope = None;
        let mut elem = None;

        let res = (|| -> Result<(), String> {
            gemm_f32 = Some(vk.create_compute_pipeline(
                SPV_VIS_GEMM_F32,
                4,
                size_of::<GemmPush>() as u32,
            )?);
            if vk.has_f16 {
                gemm_f16 = vk
                    .create_compute_pipeline(SPV_VIS_GEMM_F16, 4, size_of::<GemmPush>() as u32)
                    .ok();
            }
            attn_f32 = Some(vk.create_compute_pipeline(
                SPV_VIS_ATTN_F32,
                4,
                size_of::<AttnPush>() as u32,
            )?);
            if vk.has_f16 {
                attn_f16 = vk
                    .create_compute_pipeline(SPV_VIS_ATTN_F16, 4, size_of::<AttnPush>() as u32)
                    .ok();
            }
            norm = Some(vk.create_compute_pipeline(
                SPV_VIS_NORM,
                3,
                size_of::<NormPush>() as u32,
            )?);
            gemma4_qkv_norm_rope = Some(vk.create_compute_pipeline(
                SPV_VIS_GEMMA4_QKV_NORM_ROPE,
                3,
                size_of::<Gemma4QkvNormRopePush>() as u32,
            )?);
            qwen_rope = Some(vk.create_compute_pipeline(
                SPV_VIS_QWEN_ROPE,
                2,
                size_of::<QwenRopePush>() as u32,
            )?);
            elem = Some(vk.create_compute_pipeline(
                SPV_VIS_ELEM,
                3,
                size_of::<ElemPush>() as u32,
            )?);
            Ok(())
        })();

        if let Err(e) = res {
            for p in [
                gemm_f32,
                gemm_f16,
                attn_f32,
                attn_f16,
                norm,
                gemma4_qkv_norm_rope,
                qwen_rope,
                elem,
            ]
            .into_iter()
            .flatten()
            {
                vk.destroy_compute_pipeline(p);
            }
            return Err(e);
        }

        Ok(Self {
            gemm_f32: gemm_f32.unwrap(),
            gemm_f16,
            attn_f32: attn_f32.unwrap(),
            attn_f16,
            norm: norm.unwrap(),
            gemma4_qkv_norm_rope: gemma4_qkv_norm_rope.unwrap(),
            qwen_rope: qwen_rope.unwrap(),
            elem: elem.unwrap(),
        })
    }

    pub fn using_f16(&self) -> bool {
        self.gemm_f16.is_some()
    }

    pub fn destroy(self, vk: &VkContext) {
        vk.destroy_compute_pipeline(self.gemm_f32);
        if let Some(p) = self.gemm_f16 {
            vk.destroy_compute_pipeline(p);
        }
        vk.destroy_compute_pipeline(self.attn_f32);
        if let Some(p) = self.attn_f16 {
            vk.destroy_compute_pipeline(p);
        }
        vk.destroy_compute_pipeline(self.norm);
        vk.destroy_compute_pipeline(self.gemma4_qkv_norm_rope);
        vk.destroy_compute_pipeline(self.qwen_rope);
        vk.destroy_compute_pipeline(self.elem);
    }
}

pub struct WorkspaceReq {
    pub hidden_bytes: usize,
    pub aux1_bytes: usize,
    pub aux2_bytes: usize,
    pub meta_bytes: usize,
    pub staging_bytes: usize,
    pub aux1_host_on_uma: bool,
    pub norm_host_on_uma: bool,
}

/// Reusable transient activation workspace; freed on `release_workspace` or encoder `Drop`.
pub struct VisionWorkspace {
    pub buf_hidden: VkBuf,
    pub buf_norm: VkBuf,
    pub buf_aux1: VkBuf,
    pub buf_aux2: VkBuf,
    pub buf_meta: VkBuf,
    pub staging: Option<VkBuf>,
    aux1_host_on_uma: bool,
    norm_host_on_uma: bool,
}

impl VisionWorkspace {
    pub fn total_bytes(&self) -> usize {
        self.buf_hidden.size
            + self.buf_norm.size
            + self.buf_aux1.size
            + self.buf_aux2.size
            + self.buf_meta.size
            + self.staging.as_ref().map_or(0, |b| b.size)
    }

    pub fn destroy(self, vk: &VkContext) {
        vk.free_buffer(self.buf_hidden);
        vk.free_buffer(self.buf_norm);
        vk.free_buffer(self.buf_aux1);
        vk.free_buffer(self.buf_aux2);
        vk.free_buffer(self.buf_meta);
        if let Some(s) = self.staging {
            vk.free_buffer(s);
        }
    }

    fn satisfies(&self, req: &WorkspaceReq, uma: bool) -> bool {
        let stg_ok = if uma {
            true
        } else {
            self.staging.as_ref().is_some_and(|s| s.size >= req.staging_bytes)
        };
        self.buf_hidden.size >= req.hidden_bytes
            && self.buf_norm.size >= req.hidden_bytes
            && self.buf_aux1.size >= req.aux1_bytes
            && self.buf_aux2.size >= req.aux2_bytes
            && self.buf_meta.size >= req.meta_bytes
            && stg_ok
            && (!uma || !req.aux1_host_on_uma || self.aux1_host_on_uma)
            && (!uma || !req.norm_host_on_uma || self.norm_host_on_uma)
    }

    pub fn ensure<'a>(
        slot: &'a mut Option<VisionWorkspace>,
        vk: &VkContext,
        req: WorkspaceReq,
    ) -> Result<&'a VisionWorkspace, String> {
        let uma = vk.is_uma;
        let need_realloc = match slot.as_ref() {
            Some(ws) => !ws.satisfies(&req, uma),
            None => true,
        };
        if need_realloc {
            if let Some(old) = slot.take() {
                old.destroy(vk);
            }
            let max_range = vk.max_storage_buffer_range as usize;
            let check = |sz: usize| -> Result<(), String> {
                if sz > max_range {
                    Err(format!(
                        "vision buffer size {sz} exceeds maxStorageBufferRange {max_range}"
                    ))
                } else {
                    Ok(())
                }
            };
            check(req.hidden_bytes)?;
            check(req.aux1_bytes)?;
            check(req.aux2_bytes)?;
            check(req.meta_bytes)?;
            if !uma {
                check(req.staging_bytes)?;
            }

            let buf_hidden = OwnedBuf::alloc(vk, req.hidden_bytes, uma)?;
            let buf_norm = OwnedBuf::alloc(vk, req.hidden_bytes, uma && req.norm_host_on_uma)?;
            let buf_aux1 = OwnedBuf::alloc(vk, req.aux1_bytes, uma && req.aux1_host_on_uma)?;
            let buf_aux2 = OwnedBuf::alloc(vk, req.aux2_bytes, uma)?;
            let buf_meta = OwnedBuf::alloc(vk, req.meta_bytes, uma)?;
            let staging = if !uma {
                Some(OwnedBuf::alloc(vk, req.staging_bytes, true)?)
            } else {
                None
            };

            *slot = Some(VisionWorkspace {
                buf_hidden: buf_hidden.into_inner(),
                buf_norm: buf_norm.into_inner(),
                buf_aux1: buf_aux1.into_inner(),
                buf_aux2: buf_aux2.into_inner(),
                buf_meta: buf_meta.into_inner(),
                staging: staging.map(OwnedBuf::into_inner),
                aux1_host_on_uma: req.aux1_host_on_uma,
                norm_host_on_uma: req.norm_host_on_uma,
            });
        }
        Ok(slot.as_ref().unwrap())
    }
}

/// RAII wrapper around `VkBuf` so partially allocated workspaces are freed on error.
pub struct OwnedBuf<'a> {
    vk: &'a VkContext,
    buf: Option<VkBuf>,
}

impl<'a> OwnedBuf<'a> {
    pub fn alloc(vk: &'a VkContext, bytes: usize, host_visible: bool) -> Result<Self, String> {
        let max_range = vk.max_storage_buffer_range as usize;
        if bytes > max_range {
            return Err(format!(
                "vision buffer size {bytes} exceeds maxStorageBufferRange {max_range}"
            ));
        }
        let buf = vk.alloc_buffer(bytes, host_visible)?;
        Ok(Self { vk, buf: Some(buf) })
    }

    pub fn into_inner(mut self) -> VkBuf {
        self.buf.take().expect("OwnedBuf already moved")
    }
}

impl Deref for OwnedBuf<'_> {
    type Target = VkBuf;

    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("OwnedBuf already dropped")
    }
}

impl Drop for OwnedBuf<'_> {
    fn drop(&mut self) {
        if let Some(b) = self.buf.take() {
            self.vk.free_buffer(b);
        }
    }
}

/// Location of a row-major `[rows, cols]` F16 weight matrix inside the F16 slab list.
#[derive(Clone, Copy)]
pub struct F16MatLoc {
    pub slab_idx: usize,
    pub w_u4_off: u32,
    pub w_row_u4: u32,
    pub rows: u32,
    pub cols: u32,
}

/// Packs F16 matrices into <= 112 MiB storage slabs so every buffer obeys mobile
/// `maxStorageBufferRange = 128 MiB`.
pub struct F16SlabBuilder<'a> {
    vk: &'a VkContext,
    max_slab_bytes: usize,
    cur: Vec<u8>,
    slabs: Vec<VkBuf>,
    total_bytes: usize,
}

impl<'a> F16SlabBuilder<'a> {
    pub fn new(vk: &'a VkContext) -> Self {
        let max_slab_bytes = (112 * 1024 * 1024).min(vk.max_storage_buffer_range as usize);
        Self {
            vk,
            max_slab_bytes,
            cur: Vec::new(),
            slabs: Vec::new(),
            total_bytes: 0,
        }
    }

    fn flush_cur(&mut self) -> Result<(), String> {
        if self.cur.is_empty() {
            return Ok(());
        }
        let buf = self.vk.upload_device_buffer(&self.cur)?;
        self.total_bytes += buf.size;
        self.slabs.push(buf);
        self.cur.clear();
        Ok(())
    }

    /// Push a 2D weight tensor verifying `[expected_cols, expected_rows]` GGUF order.
    pub fn push_matrix(
        &mut self,
        weights: &VisionWeights,
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<F16MatLoc, String> {
        let dims = weights.dims(name)?;
        if dims.len() != 2 || dims[0] != expected_cols || dims[1] != expected_rows {
            return Err(format!(
                "vision tensor '{name}' has dims {dims:?}, expected [{expected_cols}, {expected_rows}]"
            ));
        }
        self.push_raw_tensor(weights, name, expected_rows, expected_cols)
    }

    /// Push a 4D Conv2D weight `[kw, kh, in_ch, out_ch]` as `[out_ch, in_ch * kh * kw]`.
    pub fn push_conv2d(
        &mut self,
        weights: &VisionWeights,
        name: &str,
        out_ch: usize,
        in_ch: usize,
        kh: usize,
        kw: usize,
    ) -> Result<F16MatLoc, String> {
        let dims = weights.dims(name)?;
        if dims != [kw, kh, in_ch, out_ch] {
            return Err(format!(
                "vision tensor '{name}' has dims {dims:?}, expected [{kw}, {kh}, {in_ch}, {out_ch}]"
            ));
        }
        self.push_raw_tensor(weights, name, out_ch, in_ch * kh * kw)
    }

    fn push_raw_tensor(
        &mut self,
        weights: &VisionWeights,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<F16MatLoc, String> {
        let (raw, is_f16) = weights.raw(name)?;
        let expected_elems = rows * cols;
        if is_f16 {
            if raw.len() != expected_elems * 2 {
                return Err(format!("vision tensor '{name}' byte length mismatch"));
            }
            self.push_f16_bytes(rows, cols, raw)
        } else {
            if raw.len() != expected_elems * 4 {
                return Err(format!("vision tensor '{name}' byte length mismatch"));
            }
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            self.push_f32_as_f16(rows, cols, &vals)
        }
    }

    pub fn push_f32_as_f16(
        &mut self,
        rows: usize,
        cols: usize,
        vals: &[f32],
    ) -> Result<F16MatLoc, String> {
        debug_assert_eq!(vals.len(), rows * cols);
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        self.push_f16_bytes(rows, cols, &bytes)
    }

    fn push_f16_bytes(
        &mut self,
        rows: usize,
        cols: usize,
        raw: &[u8],
    ) -> Result<F16MatLoc, String> {
        let w_row_u4 = cols.div_ceil(8);
        let row_bytes = w_row_u4 * 16;
        let total = rows * row_bytes;
        if total > self.max_slab_bytes {
            return Err(format!(
                "single weight matrix ({total} B) exceeds max slab size ({} B)",
                self.max_slab_bytes
            ));
        }

        // Align current offset to 16 bytes (uvec4 boundary).
        let aligned = (self.cur.len() + 15) & !15;
        if aligned + total > self.max_slab_bytes {
            self.flush_cur()?;
        } else {
            self.cur.resize(aligned, 0);
        }

        let slab_idx = self.slabs.len();
        let w_u4_off = (self.cur.len() / 16) as u32;
        if cols % 8 == 0 {
            self.cur.extend_from_slice(raw);
        } else {
            let src_row_bytes = cols * 2;
            let pad_bytes = row_bytes - src_row_bytes;
            self.cur.reserve(total);
            for r in 0..rows {
                let s0 = r * src_row_bytes;
                self.cur.extend_from_slice(&raw[s0..s0 + src_row_bytes]);
                self.cur.resize(self.cur.len() + pad_bytes, 0);
            }
        }

        Ok(F16MatLoc {
            slab_idx,
            w_u4_off,
            w_row_u4: w_row_u4 as u32,
            rows: rows as u32,
            cols: cols as u32,
        })
    }

    pub fn finish(mut self) -> Result<(Vec<VkBuf>, usize), String> {
        self.flush_cur()?;
        let slabs = std::mem::take(&mut self.slabs);
        let total = self.total_bytes;
        Ok((slabs, total))
    }
}

impl Drop for F16SlabBuilder<'_> {
    fn drop(&mut self) {
        for b in self.slabs.drain(..) {
            self.vk.free_buffer(b);
        }
    }
}

/// Packs 1D F32 weights (norms, biases, position tables) into one device-local F32 buffer.
pub struct F32ParamBuilder {
    data: Vec<f32>,
}

impl F32ParamBuilder {
    pub fn new() -> Self {
        Self { data: Vec::new() }
    }

    pub fn push_tensor(
        &mut self,
        weights: &VisionWeights,
        name: &str,
        expected: usize,
    ) -> Result<u32, String> {
        let v = weights.tensor_f32(name)?;
        if v.len() != expected {
            return Err(format!(
                "vision tensor '{name}' has {} values, expected {expected}",
                v.len()
            ));
        }
        Ok(self.push_slice(&v))
    }

    pub fn push_slice(&mut self, vals: &[f32]) -> u32 {
        let off = self.data.len() as u32;
        self.data.extend_from_slice(vals);
        off
    }

    pub fn finish(self, vk: &VkContext) -> Result<(VkBuf, usize), String> {
        let bytes: &[u8] = if self.data.is_empty() {
            &[0u8; 16]
        } else {
            unsafe {
                std::slice::from_raw_parts(self.data.as_ptr() as *const u8, self.data.len() * 4)
            }
        };
        let buf = vk.upload_device_buffer(bytes)?;
        let sz = buf.size;
        Ok((buf, sz))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_gemm(
    vk: &VkContext,
    pipes: &VisionPipelines,
    use_f16: bool,
    w_slabs: &[VkBuf],
    mat: F16MatLoc,
    x_buf: &VkBuf,
    x_v4_off: u32,
    param_buf: &VkBuf,
    b_f32_off: u32,
    y_buf: &VkBuf,
    y_f32_off: u32,
    m: u32,
    flags: u32,
    clamp: [f32; 4],
) -> Result<(), String> {
    let pipe = if use_f16 {
        pipes.gemm_f16.as_ref().unwrap_or(&pipes.gemm_f32)
    } else {
        &pipes.gemm_f32
    };
    let push = GemmPush {
        m,
        n: mat.rows,
        k: mat.cols,
        w_row_u4: mat.w_row_u4,
        w_u4_off: mat.w_u4_off,
        x_v4_off,
        y_f32_off,
        b_f32_off,
        flags,
        in_min: clamp[0],
        in_max: clamp[1],
        out_min: clamp[2],
        out_max: clamp[3],
    };
    let gx = mat.rows.div_ceil(64);
    let gy = m.div_ceil(64);
    vk.dispatch_ranges(
        pipe,
        &[
            (&w_slabs[mat.slab_idx], 0, VK_WHOLE_SIZE),
            (x_buf, 0, VK_WHOLE_SIZE),
            (param_buf, 0, VK_WHOLE_SIZE),
            (y_buf, 0, VK_WHOLE_SIZE),
        ],
        &push,
        gx,
        gy,
        1,
    )
}

pub fn dispatch_attn(
    vk: &VkContext,
    pipes: &VisionPipelines,
    use_f16: bool,
    q_buf: &VkBuf,
    k_buf: &VkBuf,
    v_buf: &VkBuf,
    o_buf: &VkBuf,
    push: AttnPush,
) -> Result<(), String> {
    let pipe = if use_f16 {
        pipes.attn_f16.as_ref().unwrap_or(&pipes.attn_f32)
    } else {
        &pipes.attn_f32
    };
    let gx = push.seq_len.div_ceil(16);
    let gy = push.num_heads;
    vk.dispatch_ranges(
        pipe,
        &[
            (q_buf, 0, VK_WHOLE_SIZE),
            (k_buf, 0, VK_WHOLE_SIZE),
            (v_buf, 0, VK_WHOLE_SIZE),
            (o_buf, 0, VK_WHOLE_SIZE),
        ],
        &push,
        gx,
        gy,
        1,
    )
}

pub fn dispatch_norm(
    vk: &VkContext,
    pipes: &VisionPipelines,
    x_buf: &VkBuf,
    param_buf: &VkBuf,
    y_buf: &VkBuf,
    push: NormPush,
) -> Result<(), String> {
    let gx = push.n_rows.min(32768);
    let gy = push.n_rows.div_ceil(32768);
    vk.dispatch_ranges(
        &pipes.norm,
        &[
            (x_buf, 0, VK_WHOLE_SIZE),
            (param_buf, 0, VK_WHOLE_SIZE),
            (y_buf, 0, VK_WHOLE_SIZE),
        ],
        &push,
        gx,
        gy,
        1,
    )
}

pub fn dispatch_elem(
    vk: &VkContext,
    pipes: &VisionPipelines,
    src_buf: &VkBuf,
    param_buf: &VkBuf,
    dst_buf: &VkBuf,
    push: ElemPush,
    total_elems: usize,
) -> Result<(), String> {
    let n_wg = (total_elems as u32).div_ceil(256);
    let gx = n_wg.min(32768);
    let gy = n_wg.div_ceil(32768);
    vk.dispatch_ranges(
        &pipes.elem,
        &[
            (src_buf, 0, VK_WHOLE_SIZE),
            (param_buf, 0, VK_WHOLE_SIZE),
            (dst_buf, 0, VK_WHOLE_SIZE),
        ],
        &push,
        gx,
        gy,
        1,
    )
}

/// Write `src` f32 slice into `dst` (direct memcpy on UMA; staging copy inside active batch on dGPU).
pub fn write_f32_to_host(buf: &VkBuf, offset_f32: usize, src: &[f32]) {
    debug_assert!(!buf.mapped.is_null());
    debug_assert!((offset_f32 + src.len()) * 4 <= buf.size);
    unsafe {
        let dst_ptr = (buf.mapped as *mut f32).add(offset_f32);
        ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, src.len());
    }
}

/// Read `count` f32 values from a host-visible buffer.
pub fn read_f32_from_host(buf: &VkBuf, offset_f32: usize, count: usize) -> Vec<f32> {
    debug_assert!(!buf.mapped.is_null());
    debug_assert!((offset_f32 + count) * 4 <= buf.size);
    let mut out = vec![0.0f32; count];
    unsafe {
        let src_ptr = (buf.mapped as *const f32).add(offset_f32);
        ptr::copy_nonoverlapping(src_ptr, out.as_mut_ptr(), count);
    }
    out
}

/// Read back `count` f32 values from `gpu_buf` (already synchronized or via a quick copy submit on dGPU).
pub fn download_f32(
    vk: &VkContext,
    gpu_buf: &VkBuf,
    offset_f32: usize,
    count: usize,
    staging: Option<&VkBuf>,
) -> Result<Vec<f32>, String> {
    if !gpu_buf.mapped.is_null() {
        return Ok(read_f32_from_host(gpu_buf, offset_f32, count));
    }
    let stg = staging.ok_or("missing staging buffer on discrete GPU")?;
    vk.begin_batch()?;
    vk.cmd_copy(gpu_buf, offset_f32 * 4, stg, 0, count * 4);
    vk.submit_and_wait()?;
    Ok(read_f32_from_host(stg, 0, count))
}
