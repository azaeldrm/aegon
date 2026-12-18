//! Qwen3.5 Vulkan vision encoder (`qwen3vl_merger`).

use std::time::Instant;

use aegon_core::vision::ImageEmbeds;
use aegon_core::vision_model::{VisionConfig, VisionWeights};

use crate::vk::{VkBuf, VkContext};

use super::ops::{
    AttnPush, ELEM_PATCH_BLOCK, ELEM_QWEN_POS, ElemPush, F16MatLoc, F16SlabBuilder,
    F32ParamBuilder, GEMM_ADD_TO_Y, GEMM_BIAS, GEMM_GELU_ERF, GEMM_GELU_TANH, NORM_LAYER, NormPush,
    QwenRopePush, VK_WHOLE_SIZE, VisionPipelines, VisionWorkspace, WorkspaceReq, dispatch_attn,
    dispatch_elem, dispatch_gemm, dispatch_norm, download_f32, read_f32_from_host,
    write_f32_to_host,
};

const LAYERS_PER_SUBMIT: usize = 4;

struct Qwen35Layer {
    ln1_w: u32,
    ln1_b: u32,
    qkv_w: F16MatLoc,
    qkv_b: u32,
    attn_out_w: F16MatLoc,
    attn_out_b: u32,
    ln2_w: u32,
    ln2_b: u32,
    ffn_up_w: F16MatLoc,
    ffn_up_b: u32,
    ffn_down_w: F16MatLoc,
    ffn_down_b: u32,
}

pub(crate) struct Qwen35VulkanVision {
    cfg: VisionConfig,
    w_slabs: Vec<VkBuf>,
    param_buf: VkBuf,
    weight_bytes: usize,
    patch_w0: F16MatLoc,
    patch_w1: F16MatLoc,
    patch_b: u32,
    pos_embd_off: u32,
    pos_side: usize,
    layers: Vec<Qwen35Layer>,
    post_ln_w: u32,
    post_ln_b: u32,
    mm0_w: F16MatLoc,
    mm0_b: u32,
    mm2_w: F16MatLoc,
    mm2_b: u32,
}

impl Qwen35VulkanVision {
    pub(crate) fn load(vk: &VkContext, weights: &VisionWeights) -> Result<Self, String> {
        let cfg = weights.cfg.clone();
        let h = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let hd = cfg.head_dim();
        let p = cfg.patch_size;
        let merge_dim = h * cfg.merge * cfg.merge;

        if hd > 64 || hd % 4 != 0 {
            return Err(format!("Qwen3.5 Vulkan vision requires head_dim <= 64 multiple of 4, got {hd}"));
        }
        if h % 4 != 0 || ff % 4 != 0 || (3 * p * p) % 4 != 0 {
            return Err("Qwen3.5 Vulkan vision requires h/ff/patch_dim divisible by 4".into());
        }

        let pos_dims = weights.dims("v.position_embd.weight")?;
        if pos_dims.len() != 2 || pos_dims[0] != h {
            return Err(format!(
                "v.position_embd.weight has dims {pos_dims:?}, expected [{h}, side*side]"
            ));
        }
        let num_pos = pos_dims[1];
        let pos_side = (num_pos as f64).sqrt().round() as usize;
        if pos_side * pos_side != num_pos {
            return Err(format!(
                "v.position_embd.weight length {num_pos} is not a perfect square"
            ));
        }

        let mut f16_sb = F16SlabBuilder::new(vk);
        let mut f32_pb = F32ParamBuilder::new();

        // Keep both temporal Conv3D(kt=2) kernels in raw F16 and sum their FP32 outputs, avoiding
        // F16 re-quantization of (w0 + w1).
        let patch_w0 = f16_sb.push_conv2d(weights, "v.patch_embd.weight", h, 3, p, p)?;
        let patch_w1 = f16_sb.push_conv2d(weights, "v.patch_embd.weight.1", h, 3, p, p)?;
        let patch_b = f32_pb.push_tensor(weights, "v.patch_embd.bias", h)?;
        let pos_embd_off = f32_pb.push_tensor(weights, "v.position_embd.weight", num_pos * h)?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let pfx = format!("v.blk.{i}");
            layers.push(Qwen35Layer {
                ln1_w: f32_pb.push_tensor(weights, &format!("{pfx}.ln1.weight"), h)?,
                ln1_b: f32_pb.push_tensor(weights, &format!("{pfx}.ln1.bias"), h)?,
                qkv_w: f16_sb.push_matrix(weights, &format!("{pfx}.attn_qkv.weight"), 3 * h, h)?,
                qkv_b: f32_pb.push_tensor(weights, &format!("{pfx}.attn_qkv.bias"), 3 * h)?,
                attn_out_w: f16_sb.push_matrix(weights, &format!("{pfx}.attn_out.weight"), h, h)?,
                attn_out_b: f32_pb.push_tensor(weights, &format!("{pfx}.attn_out.bias"), h)?,
                ln2_w: f32_pb.push_tensor(weights, &format!("{pfx}.ln2.weight"), h)?,
                ln2_b: f32_pb.push_tensor(weights, &format!("{pfx}.ln2.bias"), h)?,
                ffn_up_w: f16_sb.push_matrix(weights, &format!("{pfx}.ffn_up.weight"), ff, h)?,
                ffn_up_b: f32_pb.push_tensor(weights, &format!("{pfx}.ffn_up.bias"), ff)?,
                ffn_down_w: f16_sb.push_matrix(weights, &format!("{pfx}.ffn_down.weight"), h, ff)?,
                ffn_down_b: f32_pb.push_tensor(weights, &format!("{pfx}.ffn_down.bias"), h)?,
            });
        }

        let post_ln_w = f32_pb.push_tensor(weights, "v.post_ln.weight", h)?;
        let post_ln_b = f32_pb.push_tensor(weights, "v.post_ln.bias", h)?;
        let mm0_w = f16_sb.push_matrix(weights, "mm.0.weight", merge_dim, merge_dim)?;
        let mm0_b = f32_pb.push_tensor(weights, "mm.0.bias", merge_dim)?;
        let mm2_w = f16_sb.push_matrix(weights, "mm.2.weight", cfg.out_dim, merge_dim)?;
        let mm2_b = f32_pb.push_tensor(weights, "mm.2.bias", cfg.out_dim)?;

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
            w_slabs,
            param_buf,
            weight_bytes: w_bytes + p_bytes,
            patch_w0,
            patch_w1,
            patch_b,
            pos_embd_off,
            pos_side,
            layers,
            post_ln_w,
            post_ln_b,
            mm0_w,
            mm0_b,
            mm2_w,
            mm2_b,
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
        let grid_w = pw / merge;
        let grid_h = ph / merge;
        let n_patches = pw * ph;
        let n_out = grid_w * grid_h;
        let merge_dim = h * merge * merge;
        let patch_dim = 3 * p * p;

        let rope_data = precompute_qwen_rope_packed(pw, ph, merge, hd, self.cfg.rope_theta());

        let hidden_elems = n_patches * h;
        let aux1_elems = (n_patches * 3 * h)
            .max(n_patches * ff)
            .max(n_patches * patch_dim)
            .max(n_out * merge_dim);
        let aux2_elems = hidden_elems
            .max(n_out * self.cfg.out_dim)
            .max(pixels.len());

        let pixels_bytes = pixels.len() * 4;
        let meta_bytes = rope_data.len() * 4;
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
                aux1_host_on_uma: false,
                norm_host_on_uma: tap.is_some(),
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
        } else {
            let stg = staging.unwrap();
            write_f32_to_host(stg, 0, pixels);
            write_f32_to_host(stg, pixels.len(), &rope_data);
        }

        let mut submit_ms = Vec::new();
        let has_taps = tap.is_some();
        let layers_per_submit = if has_taps { 1 } else { LAYERS_PER_SUBMIT };
        let no_clamp = [f32::MIN, f32::MAX, f32::MIN, f32::MAX];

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

        // Extract patches in 2x2 merge block order, project + bias, add bilinear position embd.
        dispatch_elem(
            vk,
            pipes,
            &buf_aux2,
            &self.param_buf,
            &buf_aux1,
            ElemPush {
                mode: ELEM_PATCH_BLOCK,
                src_off: 0,
                dst_off: 0,
                p0: width as u32,
                p1: height as u32,
                p2: p as u32,
                p3: merge as u32,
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
            false,
            &self.w_slabs,
            self.patch_w0,
            &buf_aux1,
            0,
            &self.param_buf,
            0,
            &buf_hidden,
            0,
            n_patches as u32,
            0,
            no_clamp,
        )?;
        vk.barrier();

        dispatch_gemm(
            vk,
            pipes,
            false,
            &self.w_slabs,
            self.patch_w1,
            &buf_aux1,
            0,
            &self.param_buf,
            self.patch_b,
            &buf_hidden,
            0,
            n_patches as u32,
            GEMM_BIAS | GEMM_ADD_TO_Y,
            no_clamp,
        )?;
        vk.barrier();

        dispatch_elem(
            vk,
            pipes,
            &self.param_buf,
            &self.param_buf,
            &buf_hidden,
            ElemPush {
                mode: ELEM_QWEN_POS,
                src_off: self.pos_embd_off,
                dst_off: 0,
                p0: pw as u32,
                p1: ph as u32,
                p2: h as u32,
                p3: merge as u32,
                p4: self.pos_side as u32,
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

        let attn_scale = 1.0 / (hd as f32).sqrt();
        let h_v4 = (h / 4) as u32;
        let qkv_v4_stride = (3 * h / 4) as u32;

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
                    w_off: layer.ln1_w,
                    b_off: layer.ln1_b,
                    mode: NORM_LAYER,
                    eps,
                },
            )?;
            vk.barrier();

            // Fused QKV: norm -> buf_aux1 [n_patches, 3*h]
            dispatch_gemm(
                vk,
                pipes,
                false,
                &self.w_slabs,
                layer.qkv_w,
                &buf_norm,
                0,
                &self.param_buf,
                layer.qkv_b,
                &buf_aux1,
                0,
                n_patches as u32,
                GEMM_BIAS,
                no_clamp,
            )?;
            vk.barrier();

            // In-place Qwen 2D RoPE on Q and K slices of buf_aux1.
            vk.dispatch_ranges(
                &pipes.qwen_rope,
                &[
                    (&buf_aux1, 0, VK_WHOLE_SIZE),
                    (&buf_meta, 0, VK_WHOLE_SIZE),
                ],
                &QwenRopePush {
                    n_patches: n_patches as u32,
                    num_heads: nh as u32,
                    head_dim: hd as u32,
                    qkv_off: 0,
                    row_stride: (3 * h) as u32,
                },
                (nh * 2) as u32,
                n_patches as u32,
                1,
            )?;
            vk.barrier();

            // Bidirectional FlashAttention reading strided Q/K/V directly from buf_aux1 -> buf_aux2.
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
                    q_v4_off: 0,
                    k_v4_off: h_v4,
                    v_v4_off: 2 * h_v4,
                    o_v4_off: 0,
                    q_tok_v4_stride: qkv_v4_stride,
                    kv_tok_v4_stride: qkv_v4_stride,
                    o_tok_v4_stride: h_v4,
                    scale: attn_scale,
                },
            )?;
            vk.barrier();

            // attn_out + bias + fused residual add directly into hidden.
            // Qwen3.5 ViT layers amplify 1e-3 perturbations across sink patches (layers 9..23),
            // so the trunk uses FP32 compute on F16 weights while the merger uses FP16.
            dispatch_gemm(
                vk,
                pipes,
                false,
                &self.w_slabs,
                layer.attn_out_w,
                &buf_aux2,
                0,
                &self.param_buf,
                layer.attn_out_b,
                &buf_hidden,
                0,
                n_patches as u32,
                GEMM_BIAS | GEMM_ADD_TO_Y,
                no_clamp,
            )?;
            vk.barrier();

            // ln2: hidden -> norm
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
                    w_off: layer.ln2_w,
                    b_off: layer.ln2_b,
                    mode: NORM_LAYER,
                    eps,
                },
            )?;
            vk.barrier();

            // ffn_up + bias + fused gelu_pytorch_tanh: norm -> buf_aux1 [n_patches, ff]
            dispatch_gemm(
                vk,
                pipes,
                false,
                &self.w_slabs,
                layer.ffn_up_w,
                &buf_norm,
                0,
                &self.param_buf,
                layer.ffn_up_b,
                &buf_aux1,
                0,
                n_patches as u32,
                GEMM_BIAS | GEMM_GELU_TANH,
                no_clamp,
            )?;
            vk.barrier();

            // ffn_down + bias + fused residual add directly into hidden.
            // Keep ffn_down in FP32 because gelu(ffn_up) is unnormalized and reaches large outliers.
            dispatch_gemm(
                vk,
                pipes,
                false,
                &self.w_slabs,
                layer.ffn_down_w,
                &buf_aux1,
                0,
                &self.param_buf,
                layer.ffn_down_b,
                &buf_hidden,
                0,
                n_patches as u32,
                GEMM_BIAS | GEMM_ADD_TO_Y,
                no_clamp,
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

        // Post-LayerNorm per patch; block order makes [n_patches, h] contiguous [n_out, merge_dim].
        start_batch(&mut batch_open)?;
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
                w_off: self.post_ln_w,
                b_off: self.post_ln_b,
                mode: NORM_LAYER,
                eps,
            },
        )?;
        vk.barrier();

        if let Some(cb) = tap.as_deref_mut() {
            flush_batch(&mut batch_open, &mut submit_ms)?;
            let vals = download_f32(vk, buf_norm, 0, hidden_elems, staging)?;
            cb("merged_in", &vals);
            start_batch(&mut batch_open)?;
        }

        // Merger MLP: mm.0 + bias + exact erf GELU -> mm.2 + bias.
        dispatch_gemm(
            vk,
            pipes,
            true,
            &self.w_slabs,
            self.mm0_w,
            &buf_norm,
            0,
            &self.param_buf,
            self.mm0_b,
            &buf_aux1,
            0,
            n_out as u32,
            GEMM_BIAS | GEMM_GELU_ERF,
            no_clamp,
        )?;
        vk.barrier();

        dispatch_gemm(
            vk,
            pipes,
            true,
            &self.w_slabs,
            self.mm2_w,
            &buf_aux1,
            0,
            &self.param_buf,
            self.mm2_b,
            &buf_aux2,
            0,
            n_out as u32,
            GEMM_BIAS,
            no_clamp,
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

/// Packed Qwen3.5 2D RoPE table `[pw * ph, head_dim]` in `merge x merge` block order:
/// per token `[cos (half), sin (half)]` where first `quarter` use `y` and second `quarter` use `x`.
fn precompute_qwen_rope_packed(
    pw: usize,
    ph: usize,
    merge: usize,
    head_dim: usize,
    theta: f32,
) -> Vec<f32> {
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let inv_freq: Vec<f32> = (0..quarter)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / half as f32))
        .collect();

    let gw = pw / merge;
    let gh = ph / merge;
    let mut out = vec![0.0f32; pw * ph * head_dim];

    let mut tok = 0usize;
    for by in 0..gh {
        for bx in 0..gw {
            for dy in 0..merge {
                for dx in 0..merge {
                    let py = (by * merge + dy) as f32;
                    let px = (bx * merge + dx) as f32;
                    let base = tok * head_dim;
                    for i in 0..quarter {
                        let ay = py * inv_freq[i];
                        let ax = px * inv_freq[i];
                        out[base + i] = ay.cos();
                        out[base + quarter + i] = ax.cos();
                        out[base + half + i] = ay.sin();
                        out[base + half + quarter + i] = ax.sin();
                    }
                    tok += 1;
                }
            }
        }
    }
    out
}
