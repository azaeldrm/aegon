//! Gemma 4 Vulkan vision encoder (`gemma4v`).

use std::time::Instant;

use aegon_core::quant::f16_to_f32;
use aegon_core::vision::ImageEmbeds;
use aegon_core::vision_model::{VisionConfig, VisionWeights};

use crate::vk::{VkBuf, VkContext};

use super::ops::{
    AttnPush, ELEM_GEMMA4_POOL, ELEM_GEMMA4_POS, ELEM_GELU_TANH_MUL, ELEM_PATCH_RASTER, ElemPush,
    F16MatLoc, F16SlabBuilder, F32ParamBuilder, GEMM_CLAMP_IN, GEMM_CLAMP_OUT,
    Gemma4QkvNormRopePush, NORM_RMS, NORM_RMS_ADD, NORM_RMS_UNSCALED, NormPush, VK_WHOLE_SIZE,
    VisionPipelines, VisionWorkspace, WorkspaceReq, dispatch_attn, dispatch_elem, dispatch_gemm,
    dispatch_norm, download_f32, read_f32_from_host, write_f32_to_host,
};

const LAYERS_PER_SUBMIT: usize = 4;

#[derive(Clone, Copy)]
struct ClampedMat {
    mat: F16MatLoc,
    clamp: [f32; 4],
    flags: u32,
}

impl ClampedMat {
    fn push(
        sb: &mut F16SlabBuilder<'_>,
        weights: &VisionWeights,
        prefix: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let mat = sb.push_matrix(weights, &format!("{prefix}.weight"), rows, cols)?;
        let clamp = weights.clamp(prefix)?;
        let mut flags = 0u32;
        if clamp[0] != f32::MIN || clamp[1] != f32::MAX {
            flags |= GEMM_CLAMP_IN;
        }
        if clamp[2] != f32::MIN || clamp[3] != f32::MAX {
            flags |= GEMM_CLAMP_OUT;
        }
        Ok(Self { mat, clamp, flags })
    }
}

struct Gemma4Layer {
    ln1_off: u32,
    attn_q: ClampedMat,
    attn_k: ClampedMat,
    attn_v: ClampedMat,
    attn_q_norm_off: u32,
    attn_k_norm_off: u32,
    attn_out: ClampedMat,
    attn_post_norm_off: u32,
    ln2_off: u32,
    ffn_gate: ClampedMat,
    ffn_up: ClampedMat,
    ffn_down: ClampedMat,
    ffn_post_norm_off: u32,
}

pub(crate) struct Gemma4VulkanVision {
    cfg: VisionConfig,
    weights_ref: VisionWeights, // mmap-backed reference for reading only active pos_embd rows
    pos_size: usize,
    w_slabs: Vec<VkBuf>,
    param_buf: VkBuf,
    weight_bytes: usize,
    patch_mat: F16MatLoc,
    layers: Vec<Gemma4Layer>,
    std_bias_off: Option<u32>,
    std_scale_off: Option<u32>,
    mm_input_proj: ClampedMat,
}

impl Gemma4VulkanVision {
    pub(crate) fn load(vk: &VkContext, weights: &VisionWeights) -> Result<Self, String> {
        let cfg = weights.cfg.clone();
        let h = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let hd = cfg.head_dim();
        let p = cfg.patch_size;
        if hd > 64 || hd % 4 != 0 {
            return Err(format!("Gemma 4 Vulkan vision requires head_dim <= 64 multiple of 4, got {hd}"));
        }
        if h % 4 != 0 || ff % 4 != 0 || (3 * p * p) % 4 != 0 {
            return Err(format!("Gemma 4 Vulkan vision requires h/ff/patch_dim divisible by 4"));
        }

        let pos_dims = weights.dims("v.position_embd.weight")?;
        if pos_dims.len() != 3 || pos_dims[0] != h || pos_dims[2] != 2 {
            return Err(format!(
                "v.position_embd.weight has dims {pos_dims:?}, expected [{h}, pos_size, 2]"
            ));
        }
        let pos_size = pos_dims[1];
        // Validate raw tensor accessibility up front.
        let _ = weights.raw("v.position_embd.weight")?;

        let mut f16_sb = F16SlabBuilder::new(vk);
        let mut f32_pb = F32ParamBuilder::new();

        let patch_mat = f16_sb.push_conv2d(weights, "v.patch_embd.weight", h, 3, p, p)?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let pfx = format!("v.blk.{i}");
            layers.push(Gemma4Layer {
                ln1_off: f32_pb.push_tensor(weights, &format!("{pfx}.ln1.weight"), h)?,
                attn_q: ClampedMat::push(&mut f16_sb, weights, &format!("{pfx}.attn_q"), h, h)?,
                attn_k: ClampedMat::push(&mut f16_sb, weights, &format!("{pfx}.attn_k"), h, h)?,
                attn_v: ClampedMat::push(&mut f16_sb, weights, &format!("{pfx}.attn_v"), h, h)?,
                attn_q_norm_off: f32_pb.push_tensor(
                    weights,
                    &format!("{pfx}.attn_q_norm.weight"),
                    hd,
                )?,
                attn_k_norm_off: f32_pb.push_tensor(
                    weights,
                    &format!("{pfx}.attn_k_norm.weight"),
                    hd,
                )?,
                attn_out: ClampedMat::push(&mut f16_sb, weights, &format!("{pfx}.attn_out"), h, h)?,
                attn_post_norm_off: f32_pb.push_tensor(
                    weights,
                    &format!("{pfx}.attn_post_norm.weight"),
                    h,
                )?,
                ln2_off: f32_pb.push_tensor(weights, &format!("{pfx}.ln2.weight"), h)?,
                ffn_gate: ClampedMat::push(
                    &mut f16_sb,
                    weights,
                    &format!("{pfx}.ffn_gate"),
                    ff,
                    h,
                )?,
                ffn_up: ClampedMat::push(&mut f16_sb, weights, &format!("{pfx}.ffn_up"), ff, h)?,
                ffn_down: ClampedMat::push(
                    &mut f16_sb,
                    weights,
                    &format!("{pfx}.ffn_down"),
                    h,
                    ff,
                )?,
                ffn_post_norm_off: f32_pb.push_tensor(
                    weights,
                    &format!("{pfx}.ffn_post_norm.weight"),
                    h,
                )?,
            });
        }

        let (std_bias_off, std_scale_off) =
            if weights.has_tensor("v.std_bias") && weights.has_tensor("v.std_scale") {
                (
                    Some(f32_pb.push_tensor(weights, "v.std_bias", h)?),
                    Some(f32_pb.push_tensor(weights, "v.std_scale", h)?),
                )
            } else {
                (None, None)
            };

        let mm_input_proj = ClampedMat::push(&mut f16_sb, weights, "mm.input_projection", cfg.out_dim, h)?;

        let (w_slabs, w_bytes) = f16_sb.finish()?;
        let (param_buf, p_bytes) = match f32_pb.finish(vk) {
            Ok(v) => v,
            Err(e) => {
                for b in w_slabs {
                    vk.free_buffer(b);
                }
                return Err(e);
            }
        };

        Ok(Self {
            cfg,
            weights_ref: weights.clone(),
            pos_size,
            w_slabs,
            param_buf,
            weight_bytes: w_bytes + p_bytes,
            patch_mat,
            layers,
            std_bias_off,
            std_scale_off,
            mm_input_proj,
        })
    }

    pub(crate) fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    pub(crate) fn destroy(&mut self, vk: &VkContext) {
        for b in self.w_slabs.drain(..) {
            vk.free_buffer(b);
        }
        if self.param_buf.buffer != 0 {
            let b = std::mem::replace(
                &mut self.param_buf,
                VkBuf { buffer: 0, memory: 0, size: 0, mapped: std::ptr::null_mut() },
            );
            vk.free_buffer(b);
        }
    }

    fn read_active_pos_xy(&self, pw: usize, ph: usize) -> Result<Vec<f32>, String> {
        let h = self.cfg.hidden_size;
        let (raw, is_f16) = self.weights_ref.raw("v.position_embd.weight")?;
        let mut out = Vec::with_capacity((pw + ph) * h);
        let read_range = |start_elem: usize, count: usize, dst: &mut Vec<f32>| {
            if is_f16 {
                let bytes = &raw[start_elem * 2..(start_elem + count) * 2];
                for c in bytes.chunks_exact(2) {
                    dst.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                }
            } else {
                let bytes = &raw[start_elem * 4..(start_elem + count) * 4];
                for c in bytes.chunks_exact(4) {
                    dst.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
        };
        read_range(0, pw * h, &mut out);
        read_range(self.pos_size * h, ph * h, &mut out);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_with_taps(
        &self,
        vk: &VkContext,
        pipes: &VisionPipelines,
        ws_slot: &mut Option<VisionWorkspace>,
        pixels: &[f32],
        width: usize,
        height: usize,
        mut tap: Option<&mut dyn FnMut(&str, &[f32])>,
    ) -> Result<(ImageEmbeds, Vec<f64>, usize), String> {
        let p = self.cfg.patch_size;
        let merge = self.cfg.merge;
        let h = self.cfg.hidden_size;
        let ff = self.cfg.intermediate_size;
        let nh = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let eps = self.cfg.norm_eps;

        let pw = width / p;
        let ph = height / p;
        if pw > self.pos_size || ph > self.pos_size {
            return Err(format!(
                "patch grid {pw}x{ph} exceeds Gemma 4 position table size {}",
                self.pos_size
            ));
        }
        let n_patches = pw * ph;
        let grid_w = pw / merge;
        let grid_h = ph / merge;
        let n_out = grid_w * grid_h;
        let patch_dim = 3 * p * p;

        // Precompute RoPE table [n_patches, hd] + active 2D pos embeddings [(pw + ph), h].
        let rope_data = precompute_gemma4_rope_packed(pw, ph, hd, self.cfg.rope_theta());
        let pos_xy = self.read_active_pos_xy(pw, ph)?;
        let pos_xy_off_f32 = rope_data.len();
        let meta_elems = rope_data.len() + pos_xy.len();

        let hidden_elems = n_patches * h;
        let aux1_elems = (n_patches * 3 * h)
            .max(n_patches * ff)
            .max(n_patches * patch_dim);
        let aux2_elems = (n_patches * ff)
            .max(n_patches * h)
            .max(n_out * self.cfg.out_dim)
            .max(pixels.len());

        let pixels_bytes = pixels.len() * 4;
        let meta_bytes = meta_elems * 4;
        let out_elems = n_out * self.cfg.out_dim;
        let out_bytes = out_elems * 4;
        let mut stg_bytes = (pixels_bytes + meta_bytes).max(out_bytes);
        if tap.is_some() {
            stg_bytes = stg_bytes.max(hidden_elems * 4);
        }

        let ws = VisionWorkspace::ensure(
            ws_slot,
            vk,
            WorkspaceReq {
                hidden_bytes: hidden_elems * 4,
                aux1_bytes: aux1_elems * 4,
                aux2_bytes: aux2_elems * 4,
                meta_bytes,
                staging_bytes: stg_bytes,
                aux1_host_on_uma: tap.is_some(),
                norm_host_on_uma: false,
            },
        )?;
        let buf_hidden = &ws.buf_hidden;
        let buf_norm = &ws.buf_norm;
        let buf_aux1 = &ws.buf_aux1;
        let buf_aux2 = &ws.buf_aux2;
        let buf_meta = &ws.buf_meta;
        let staging = ws.staging.as_ref();
        let total_gpu_bytes = self.weight_bytes + ws.total_bytes();

        if vk.is_uma {
            write_f32_to_host(buf_aux2, 0, pixels);
            write_f32_to_host(buf_meta, 0, &rope_data);
            write_f32_to_host(buf_meta, pos_xy_off_f32, &pos_xy);
        } else {
            let stg = staging.unwrap();
            write_f32_to_host(stg, 0, pixels);
            write_f32_to_host(stg, pixels.len(), &rope_data);
            write_f32_to_host(stg, pixels.len() + pos_xy_off_f32, &pos_xy);
        }

        let mut submit_ms = Vec::new();
        let has_taps = tap.is_some();
        let layers_per_submit = if has_taps { 1 } else { LAYERS_PER_SUBMIT };

        let mut batch_open = false;
        let start_batch = |open: &mut bool| -> Result<(), String> {
            if !*open {
                vk.begin_batch()?;
                *open = true;
            }
            Ok(())
        };
        let flush_batch = |open: &mut bool, times: &mut Vec<f64>| -> Result<(), String> {
            if *open {
                let t0 = Instant::now();
                vk.submit_and_wait()?;
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
                *open = false;
            }
            Ok(())
        };

        start_batch(&mut batch_open)?;
        if let Some(stg) = staging {
            vk.cmd_copy(stg, 0, buf_aux2, 0, pixels_bytes);
            vk.cmd_copy(stg, pixels_bytes, buf_meta, 0, meta_bytes);
            vk.barrier_transfer();
        }

        // Extract raster patches [3, H, W] -> [n_patches, 3*p*p], project, add 2D position embd.
        dispatch_elem(
            vk,
            pipes,
            &buf_aux2,
            &self.param_buf,
            &buf_aux1,
            ElemPush {
                mode: ELEM_PATCH_RASTER,
                src_off: 0,
                dst_off: 0,
                p0: width as u32,
                p1: height as u32,
                p2: p as u32,
                p3: 0,
                p4: 0,
                p5: 0,
                p6: 0,
            },
            n_patches * patch_dim,
        )?;
        vk.barrier();

        dispatch_gemm(
            vk,
            pipes,
            true,
            &self.w_slabs,
            self.patch_mat,
            &buf_aux1,
            0,
            &self.param_buf,
            0,
            &buf_hidden,
            0,
            n_patches as u32,
            0,
            [f32::MIN, f32::MAX, f32::MIN, f32::MAX],
        )?;
        vk.barrier();

        dispatch_elem(
            vk,
            pipes,
            &buf_meta,
            &self.param_buf,
            &buf_hidden,
            ElemPush {
                mode: ELEM_GEMMA4_POS,
                src_off: pos_xy_off_f32 as u32,
                dst_off: 0,
                p0: pw as u32,
                p1: ph as u32,
                p2: h as u32,
                p3: 0,
                p4: 0,
                p5: 0,
                p6: 0,
            },
            hidden_elems,
        )?;
        vk.barrier();

        if let Some(cb) = tap.as_deref_mut() {
            flush_batch(&mut batch_open, &mut submit_ms)?;
            let vals = download_f32(vk, buf_hidden, 0, hidden_elems, staging)?;
            cb("patch", &vals);
        }

        let q_off = 0u32;
        let k_off = (n_patches * h) as u32;
        let v_off = (2 * n_patches * h) as u32;
        let h_v4 = (h / 4) as u32;

        for (il, layer) in self.layers.iter().enumerate() {
            start_batch(&mut batch_open)?;

            // ln1: hidden -> norm
            dispatch_norm(
                vk,
                pipes,
                &buf_hidden,
                &self.param_buf,
                &buf_norm,
                NormPush {
                    n_rows: n_patches as u32,
                    dim: h as u32,
                    x_off: 0,
                    y_off: 0,
                    w_off: layer.ln1_off,
                    b_off: 0,
                    mode: NORM_RMS,
                    eps,
                },
            )?;
            vk.barrier();

            // Q, K, V read norm_buf and write disjoint slices of buf_aux1 (no inter-GEMM barriers).
            for (proj, y_off) in [
                (layer.attn_q, q_off),
                (layer.attn_k, k_off),
                (layer.attn_v, v_off),
            ] {
                dispatch_gemm(
                    vk,
                    pipes,
                    true,
                    &self.w_slabs,
                    proj.mat,
                    &buf_norm,
                    0,
                    &self.param_buf,
                    0,
                    &buf_aux1,
                    y_off,
                    n_patches as u32,
                    proj.flags,
                    proj.clamp,
                )?;
            }
            vk.barrier();

            // Fused per-head Q/K RMSNorm + 2D RoPE and unscaled V RMSNorm in-place on buf_aux1.
            vk.dispatch_ranges(
                &pipes.gemma4_qkv_norm_rope,
                &[
                    (&buf_aux1, 0, VK_WHOLE_SIZE),
                    (&self.param_buf, 0, VK_WHOLE_SIZE),
                    (&buf_meta, 0, VK_WHOLE_SIZE),
                ],
                &Gemma4QkvNormRopePush {
                    n_patches: n_patches as u32,
                    num_heads: nh as u32,
                    head_dim: hd as u32,
                    q_off,
                    k_off,
                    v_off,
                    qn_off: layer.attn_q_norm_off,
                    kn_off: layer.attn_k_norm_off,
                    eps,
                },
                (nh * 3) as u32,
                n_patches as u32,
                1,
            )?;
            vk.barrier();

            // Bidirectional FlashAttention (scale 1.0): buf_aux1 -> buf_aux2.
            // Keep attention in FP32 because Gemma 4 uses scale 1.0 where FP16 Q*K rounding
            // gets exponentially amplified by softmax.
            dispatch_attn(
                vk,
                pipes,
                false,
                &buf_aux1,
                &buf_aux1,
                &buf_aux1,
                &buf_aux2,
                AttnPush {
                    seq_len: n_patches as u32,
                    num_heads: nh as u32,
                    head_dim: hd as u32,
                    q_v4_off: q_off / 4,
                    k_v4_off: k_off / 4,
                    v_v4_off: v_off / 4,
                    o_v4_off: 0,
                    q_tok_v4_stride: h_v4,
                    kv_tok_v4_stride: h_v4,
                    o_tok_v4_stride: h_v4,
                    scale: 1.0,
                },
            )?;
            vk.barrier();

            // attn_out: buf_aux2 -> buf_norm.
            dispatch_gemm(
                vk,
                pipes,
                true,
                &self.w_slabs,
                layer.attn_out.mat,
                &buf_aux2,
                0,
                &self.param_buf,
                0,
                &buf_norm,
                0,
                n_patches as u32,
                layer.attn_out.flags,
                layer.attn_out.clamp,
            )?;
            vk.barrier();

            // attn_post_norm + residual add into hidden.
            dispatch_norm(
                vk,
                pipes,
                &buf_norm,
                &self.param_buf,
                &buf_hidden,
                NormPush {
                    n_rows: n_patches as u32,
                    dim: h as u32,
                    x_off: 0,
                    y_off: 0,
                    w_off: layer.attn_post_norm_off,
                    b_off: 0,
                    mode: NORM_RMS_ADD,
                    eps,
                },
            )?;
            vk.barrier();

            // ln2: hidden -> norm.
            dispatch_norm(
                vk,
                pipes,
                &buf_hidden,
                &self.param_buf,
                &buf_norm,
                NormPush {
                    n_rows: n_patches as u32,
                    dim: h as u32,
                    x_off: 0,
                    y_off: 0,
                    w_off: layer.ln2_off,
                    b_off: 0,
                    mode: NORM_RMS,
                    eps,
                },
            )?;
            vk.barrier();

            // ffn_gate (buf_aux1) and ffn_up (buf_aux2) both read buf_norm (no barrier between).
            dispatch_gemm(
                vk,
                pipes,
                true,
                &self.w_slabs,
                layer.ffn_gate.mat,
                &buf_norm,
                0,
                &self.param_buf,
                0,
                &buf_aux1,
                0,
                n_patches as u32,
                layer.ffn_gate.flags,
                layer.ffn_gate.clamp,
            )?;
            dispatch_gemm(
                vk,
                pipes,
                true,
                &self.w_slabs,
                layer.ffn_up.mat,
                &buf_norm,
                0,
                &self.param_buf,
                0,
                &buf_aux2,
                0,
                n_patches as u32,
                layer.ffn_up.flags,
                layer.ffn_up.clamp,
            )?;
            vk.barrier();

            // gelu_pytorch_tanh(gate) * up in-place on buf_aux1.
            dispatch_elem(
                vk,
                pipes,
                &buf_aux2,
                &self.param_buf,
                &buf_aux1,
                ElemPush {
                    mode: ELEM_GELU_TANH_MUL,
                    src_off: 0,
                    dst_off: 0,
                    p0: (n_patches * ff) as u32,
                    p1: 0,
                    p2: 0,
                    p3: 0,
                    p4: 0,
                    p5: 0,
                    p6: 0,
                },
                n_patches * ff,
            )?;
            vk.barrier();

            // ffn_down: buf_aux1 -> buf_norm.
            dispatch_gemm(
                vk,
                pipes,
                true,
                &self.w_slabs,
                layer.ffn_down.mat,
                &buf_aux1,
                0,
                &self.param_buf,
                0,
                &buf_norm,
                0,
                n_patches as u32,
                layer.ffn_down.flags,
                layer.ffn_down.clamp,
            )?;
            vk.barrier();

            // ffn_post_norm + residual add into hidden.
            dispatch_norm(
                vk,
                pipes,
                &buf_norm,
                &self.param_buf,
                &buf_hidden,
                NormPush {
                    n_rows: n_patches as u32,
                    dim: h as u32,
                    x_off: 0,
                    y_off: 0,
                    w_off: layer.ffn_post_norm_off,
                    b_off: 0,
                    mode: NORM_RMS_ADD,
                    eps,
                },
            )?;
            vk.barrier();

            let is_last_layer = il + 1 == self.layers.len();
            if has_taps {
                flush_batch(&mut batch_open, &mut submit_ms)?;
                if let Some(cb) = tap.as_deref_mut() {
                    let vals = download_f32(vk, buf_hidden, 0, hidden_elems, staging)?;
                    cb(&format!("layer.{il}"), &vals);
                }
            } else if !is_last_layer && (il + 1) % layers_per_submit == 0 {
                flush_batch(&mut batch_open, &mut submit_ms)?;
            }
        }

        // Spatial merge x merge average pooling scaled by sqrt(h) (+ optional std_bias/std_scale).
        start_batch(&mut batch_open)?;
        let (has_std, sb_off, ss_off) = match (self.std_bias_off, self.std_scale_off) {
            (Some(b), Some(s)) => (1u32, b, s),
            _ => (0u32, 0u32, 0u32),
        };
        dispatch_elem(
            vk,
            pipes,
            &buf_hidden,
            &self.param_buf,
            &buf_aux1,
            ElemPush {
                mode: ELEM_GEMMA4_POOL,
                src_off: 0,
                dst_off: 0,
                p0: pw as u32,
                p1: ph as u32,
                p2: h as u32,
                p3: merge as u32,
                p4: sb_off,
                p5: ss_off,
                p6: has_std,
            },
            n_out * h,
        )?;
        vk.barrier();

        if let Some(cb) = tap.as_deref_mut() {
            flush_batch(&mut batch_open, &mut submit_ms)?;
            let vals = download_f32(vk, buf_aux1, 0, n_out * h, staging)?;
            cb("pooled", &vals);
            start_batch(&mut batch_open)?;
        }

        // Unscaled RMSNorm -> mm.input_projection.
        dispatch_norm(
            vk,
            pipes,
            &buf_aux1,
            &self.param_buf,
            &buf_norm,
            NormPush {
                n_rows: n_out as u32,
                dim: h as u32,
                x_off: 0,
                y_off: 0,
                w_off: 0,
                b_off: 0,
                mode: NORM_RMS_UNSCALED,
                eps,
            },
        )?;
        vk.barrier();

        dispatch_gemm(
            vk,
            pipes,
            true,
            &self.w_slabs,
            self.mm_input_proj.mat,
            &buf_norm,
            0,
            &self.param_buf,
            0,
            &buf_aux2,
            0,
            n_out as u32,
            self.mm_input_proj.flags,
            self.mm_input_proj.clamp,
        )?;

        if let Some(stg) = staging {
            vk.barrier_transfer();
            vk.cmd_copy(buf_aux2, 0, stg, 0, out_bytes);
        }
        flush_batch(&mut batch_open, &mut submit_ms)?;

        let out = if let Some(stg) = staging {
            read_f32_from_host(stg, 0, out_elems)
        } else {
            read_f32_from_host(buf_aux2, 0, out_elems)
        };

        if let Some(cb) = tap.as_deref_mut() {
            cb("out", &out);
        }

        Ok((
            ImageEmbeds {
                data: out,
                dim: self.cfg.out_dim,
                grid_w,
                grid_h,
            },
            submit_ms,
            total_gpu_bytes,
        ))
    }
}

/// Packed Gemma 4 2D axial RoPE table `[pw * ph, head_dim]`:
/// per token `[cos_x (quarter), sin_x (quarter), cos_y (quarter), sin_y (quarter)]`.
fn precompute_gemma4_rope_packed(pw: usize, ph: usize, head_dim: usize, theta: f32) -> Vec<f32> {
    let spatial_dim = head_dim / 2;
    let quarter = head_dim / 4;
    let inv_freq: Vec<f32> = (0..quarter)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / spatial_dim as f32))
        .collect();

    let mut out = vec![0.0f32; pw * ph * head_dim];
    for py in 0..ph {
        for px in 0..pw {
            let base = (py * pw + px) * head_dim;
            for i in 0..quarter {
                let ax = (px as f32) * inv_freq[i];
                let ay = (py as f32) * inv_freq[i];
                out[base + i] = ax.cos();
                out[base + quarter + i] = ax.sin();
                out[base + spatial_dim + i] = ay.cos();
                out[base + spatial_dim + quarter + i] = ay.sin();
            }
        }
    }
    out
}
