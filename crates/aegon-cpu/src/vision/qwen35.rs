use aegon_core::vision::ImageEmbeds;
use aegon_core::vision_model::{VisionConfig, VisionWeights};

use crate::pool::CpuPool;

use super::ops::{
    WeightMatrix, add_inplace, apply_qwen_rope_2d, bidirectional_attention, gelu_erf_inplace,
    gelu_tanh_inplace, layernorm_rows, linear_nt,
};

struct Qwen35Layer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv_w: WeightMatrix,
    qkv_b: Vec<f32>,
    attn_out_w: WeightMatrix,
    attn_out_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ffn_up_w: WeightMatrix,
    ffn_up_b: Vec<f32>,
    ffn_down_w: WeightMatrix,
    ffn_down_b: Vec<f32>,
}

pub(crate) struct Qwen35Vision {
    cfg: VisionConfig,
    patch_weight: WeightMatrix,
    patch_bias: Vec<f32>,
    pos_embd: Vec<f32>,
    pos_side: usize,
    layers: Vec<Qwen35Layer>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    mm0_w: WeightMatrix,
    mm0_b: Vec<f32>,
    mm2_w: WeightMatrix,
    mm2_b: Vec<f32>,
}

impl Qwen35Vision {
    pub(crate) fn load(weights: &VisionWeights) -> Result<Self, String> {
        let cfg = weights.cfg.clone();
        let h = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let p = cfg.patch_size;
        let merge_dim = h * cfg.merge * cfg.merge;

        let p_dims = weights.dims("v.patch_embd.weight")?;
        if p_dims != [p, p, 3, h] {
            return Err(format!(
                "v.patch_embd.weight has dims {p_dims:?}, expected [{p}, {p}, 3, {h}]"
            ));
        }
        let p1_dims = weights.dims("v.patch_embd.weight.1")?;
        if p1_dims != p_dims {
            return Err(format!(
                "v.patch_embd.weight.1 has dims {p1_dims:?}, expected {p_dims:?}"
            ));
        }
        let mut w0 = weights.tensor_f32("v.patch_embd.weight")?;
        let w1 = weights.tensor_f32("v.patch_embd.weight.1")?;
        for (a, &b) in w0.iter_mut().zip(w1.iter()) {
            *a += b;
        }
        let patch_weight = WeightMatrix::from_f32(h, 3 * p * p, w0);
        let patch_bias = load_vec(weights, "v.patch_embd.bias", h)?;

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
        let pos_embd = weights.tensor_f32("v.position_embd.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let pfx = format!("v.blk.{i}");
            layers.push(Qwen35Layer {
                ln1_w: load_vec(weights, &format!("{pfx}.ln1.weight"), h)?,
                ln1_b: load_vec(weights, &format!("{pfx}.ln1.bias"), h)?,
                qkv_w: WeightMatrix::load(weights, &format!("{pfx}.attn_qkv.weight"), 3 * h, h)?,
                qkv_b: load_vec(weights, &format!("{pfx}.attn_qkv.bias"), 3 * h)?,
                attn_out_w: WeightMatrix::load(weights, &format!("{pfx}.attn_out.weight"), h, h)?,
                attn_out_b: load_vec(weights, &format!("{pfx}.attn_out.bias"), h)?,
                ln2_w: load_vec(weights, &format!("{pfx}.ln2.weight"), h)?,
                ln2_b: load_vec(weights, &format!("{pfx}.ln2.bias"), h)?,
                ffn_up_w: WeightMatrix::load(weights, &format!("{pfx}.ffn_up.weight"), ff, h)?,
                ffn_up_b: load_vec(weights, &format!("{pfx}.ffn_up.bias"), ff)?,
                ffn_down_w: WeightMatrix::load(weights, &format!("{pfx}.ffn_down.weight"), h, ff)?,
                ffn_down_b: load_vec(weights, &format!("{pfx}.ffn_down.bias"), h)?,
            });
        }

        let post_ln_w = load_vec(weights, "v.post_ln.weight", h)?;
        let post_ln_b = load_vec(weights, "v.post_ln.bias", h)?;
        let mm0_w = WeightMatrix::load(weights, "mm.0.weight", merge_dim, merge_dim)?;
        let mm0_b = load_vec(weights, "mm.0.bias", merge_dim)?;
        let mm2_w = WeightMatrix::load(weights, "mm.2.weight", cfg.out_dim, merge_dim)?;
        let mm2_b = load_vec(weights, "mm.2.bias", cfg.out_dim)?;

        Ok(Self {
            cfg,
            patch_weight,
            patch_bias,
            pos_embd,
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

    pub(crate) fn encode_with_taps(
        &self,
        pool: &CpuPool,
        pixels: &[f32],
        width: usize,
        height: usize,
        mut tap: Option<&mut dyn FnMut(&str, &[f32])>,
    ) -> Result<ImageEmbeds, String> {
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
        let mut patch_buf = vec![0.0f32; n_patches * patch_dim];
        extract_patches_block_order(pixels, width, height, p, merge, &mut patch_buf);

        let mut hidden = vec![0.0f32; n_patches * h];
        linear_nt(
            pool,
            &patch_buf,
            n_patches,
            &self.patch_weight,
            Some(&self.patch_bias),
            None,
            &mut hidden,
        );

        add_bilinear_pos_embed_block_order(
            &mut hidden,
            &self.pos_embd,
            self.pos_side,
            pw,
            ph,
            merge,
            h,
        );
        if let Some(cb) = tap.as_deref_mut() {
            cb("patch", &hidden);
        }

        let (rope_cos, rope_sin) =
            precompute_qwen_rope(pw, ph, merge, hd, self.cfg.rope_theta());

        let attn_scale = 1.0 / (hd as f32).sqrt();
        let mut norm_buf = vec![0.0f32; n_patches * h];
        let mut qkv_buf = vec![0.0f32; n_patches * 3 * h];
        let mut q = vec![0.0f32; n_patches * h];
        let mut k = vec![0.0f32; n_patches * h];
        let mut v = vec![0.0f32; n_patches * h];
        let mut attn_buf = vec![0.0f32; n_patches * h];
        let mut proj_buf = vec![0.0f32; n_patches * h];
        let mut ffn_buf = vec![0.0f32; n_patches * ff];

        for (il, layer) in self.layers.iter().enumerate() {
            layernorm_rows(&hidden, &layer.ln1_w, &layer.ln1_b, n_patches, h, eps, &mut norm_buf);
            linear_nt(
                pool,
                &norm_buf,
                n_patches,
                &layer.qkv_w,
                Some(&layer.qkv_b),
                None,
                &mut qkv_buf,
            );

            for t in 0..n_patches {
                let row = &qkv_buf[t * 3 * h..(t + 1) * 3 * h];
                q[t * h..(t + 1) * h].copy_from_slice(&row[..h]);
                k[t * h..(t + 1) * h].copy_from_slice(&row[h..2 * h]);
                v[t * h..(t + 1) * h].copy_from_slice(&row[2 * h..3 * h]);
            }

            apply_qwen_rope_2d(&mut q, n_patches, nh, hd, &rope_cos, &rope_sin);
            apply_qwen_rope_2d(&mut k, n_patches, nh, hd, &rope_cos, &rope_sin);

            bidirectional_attention(pool, &q, &k, &v, n_patches, nh, hd, attn_scale, &mut attn_buf);

            linear_nt(
                pool,
                &attn_buf,
                n_patches,
                &layer.attn_out_w,
                Some(&layer.attn_out_b),
                None,
                &mut proj_buf,
            );
            add_inplace(&mut hidden, &proj_buf);

            layernorm_rows(&hidden, &layer.ln2_w, &layer.ln2_b, n_patches, h, eps, &mut norm_buf);
            linear_nt(
                pool,
                &norm_buf,
                n_patches,
                &layer.ffn_up_w,
                Some(&layer.ffn_up_b),
                None,
                &mut ffn_buf,
            );
            gelu_tanh_inplace(&mut ffn_buf);
            linear_nt(
                pool,
                &ffn_buf,
                n_patches,
                &layer.ffn_down_w,
                Some(&layer.ffn_down_b),
                None,
                &mut proj_buf,
            );
            add_inplace(&mut hidden, &proj_buf);

            if let Some(cb) = tap.as_deref_mut() {
                cb(&format!("layer.{il}"), &hidden);
            }
        }

        layernorm_rows(&hidden, &self.post_ln_w, &self.post_ln_b, n_patches, h, eps, &mut norm_buf);
        if let Some(cb) = tap.as_deref_mut() {
            cb("merged_in", &norm_buf);
        }

        let mut m0 = vec![0.0f32; n_out * merge_dim];
        linear_nt(pool, &norm_buf, n_out, &self.mm0_w, Some(&self.mm0_b), None, &mut m0);
        gelu_erf_inplace(&mut m0);

        let mut out = vec![0.0f32; n_out * self.cfg.out_dim];
        linear_nt(pool, &m0, n_out, &self.mm2_w, Some(&self.mm2_b), None, &mut out);
        if let Some(cb) = tap.as_deref_mut() {
            cb("out", &out);
        }

        Ok(ImageEmbeds {
            data: out,
            dim: self.cfg.out_dim,
            grid_w,
            grid_h,
        })
    }
}

fn load_vec(weights: &VisionWeights, name: &str, expected: usize) -> Result<Vec<f32>, String> {
    let v = weights.tensor_f32(name)?;
    if v.len() != expected {
        return Err(format!(
            "vision tensor '{name}' has {} values, expected {expected}",
            v.len()
        ));
    }
    Ok(v)
}

pub(crate) fn extract_patches_block_order(
    pixels: &[f32],
    width: usize,
    height: usize,
    p: usize,
    merge: usize,
    out: &mut [f32],
) {
    let pw = width / p;
    let ph = height / p;
    let gw = pw / merge;
    let gh = ph / merge;
    let plane = width * height;
    let patch_area = p * p;
    let patch_dim = 3 * patch_area;
    debug_assert_eq!(out.len(), pw * ph * patch_dim);

    let mut tok = 0usize;
    for by in 0..gh {
        for bx in 0..gw {
            for dy in 0..merge {
                for dx in 0..merge {
                    let py = by * merge + dy;
                    let px = bx * merge + dx;
                    let dst = &mut out[tok * patch_dim..(tok + 1) * patch_dim];
                    for c in 0..3 {
                        let ch_base = c * plane;
                        let dst_c = &mut dst[c * patch_area..(c + 1) * patch_area];
                        for ky in 0..p {
                            let row_start = ch_base + (py * p + ky) * width + px * p;
                            dst_c[ky * p..(ky + 1) * p]
                                .copy_from_slice(&pixels[row_start..row_start + p]);
                        }
                    }
                    tok += 1;
                }
            }
        }
    }
}

pub(crate) fn add_bilinear_pos_embed_block_order(
    hidden: &mut [f32],
    pos_embd: &[f32],
    side: usize,
    pw: usize,
    ph: usize,
    merge: usize,
    h: usize,
) {
    let gw = pw / merge;
    let gh = ph / merge;
    let max_idx = side - 1;
    let denom_y = (ph.saturating_sub(1)).max(1) as f32;
    let denom_x = (pw.saturating_sub(1)).max(1) as f32;

    let mut tok = 0usize;
    for by in 0..gh {
        for bx in 0..gw {
            for dy in 0..merge {
                for dx in 0..merge {
                    let py = by * merge + dy;
                    let px = bx * merge + dx;

                    let sy = (py as f32) * (max_idx as f32) / denom_y;
                    let sx = (px as f32) * (max_idx as f32) / denom_x;

                    let y0_f = sy.floor();
                    let x0_f = sx.floor();
                    let y0 = (y0_f as usize).min(max_idx);
                    let x0 = (x0_f as usize).min(max_idx);
                    let y1 = (y0 + 1).min(max_idx);
                    let x1 = (x0 + 1).min(max_idx);

                    let wy1 = sy - y0_f;
                    let wy0 = 1.0 - wy1;
                    let wx1 = sx - x0_f;
                    let wx0 = 1.0 - wx1;

                    let w00 = wy0 * wx0;
                    let w01 = wy0 * wx1;
                    let w10 = wy1 * wx0;
                    let w11 = wy1 * wx1;

                    let r00 = &pos_embd[(y0 * side + x0) * h..(y0 * side + x0 + 1) * h];
                    let r01 = &pos_embd[(y0 * side + x1) * h..(y0 * side + x1 + 1) * h];
                    let r10 = &pos_embd[(y1 * side + x0) * h..(y1 * side + x0 + 1) * h];
                    let r11 = &pos_embd[(y1 * side + x1) * h..(y1 * side + x1 + 1) * h];

                    let dst = &mut hidden[tok * h..(tok + 1) * h];
                    for d in 0..h {
                        dst[d] += w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
                    }
                    tok += 1;
                }
            }
        }
    }
}

pub(crate) fn precompute_qwen_rope(
    pw: usize,
    ph: usize,
    merge: usize,
    head_dim: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let inv_freq: Vec<f32> = (0..quarter)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / half as f32))
        .collect();

    let gw = pw / merge;
    let gh = ph / merge;
    let n = pw * ph;
    let mut cos = vec![0.0f32; n * half];
    let mut sin = vec![0.0f32; n * half];

    let mut tok = 0usize;
    for by in 0..gh {
        for bx in 0..gw {
            for dy in 0..merge {
                for dx in 0..merge {
                    let py = (by * merge + dy) as f32;
                    let px = (bx * merge + dx) as f32;
                    let off = tok * half;
                    for i in 0..quarter {
                        let ay = py * inv_freq[i];
                        let ax = px * inv_freq[i];
                        cos[off + i] = ay.cos();
                        sin[off + i] = ay.sin();
                        cos[off + quarter + i] = ax.cos();
                        sin[off + quarter + i] = ax.sin();
                    }
                    tok += 1;
                }
            }
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_pos_embed_align_corners_hand_checked() {
        let table = [0.0f32, 2.0, 4.0, 6.0];
        let mut out = vec![0.0f32; 8];
        add_bilinear_pos_embed_block_order(&mut out, &table, 2, 4, 2, 2, 1);

        let expected = [
            0.0,
            2.0 / 3.0,
            4.0,
            4.0 + 2.0 / 3.0,
            4.0 / 3.0,
            2.0,
            4.0 + 4.0 / 3.0,
            6.0,
        ];
        for (i, (&g, &e)) in out.iter().zip(expected.iter()).enumerate() {
            assert!((g - e).abs() < 1e-6, "tok {i}: got {g} expected {e}");
        }
    }

    #[test]
    fn block_order_patch_extraction_matches_2x2_layout() {
        let (w, h) = (4, 2);
        let mut pixels = vec![0.0f32; 3 * w * h];
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    pixels[c * w * h + y * w + x] = (c * 100 + y * 10 + x) as f32;
                }
            }
        }
        let mut out = vec![0.0f32; 8 * 3];
        extract_patches_block_order(&pixels, w, h, 1, 2, &mut out);
        let coords = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)];
        for (t, &(y, x)) in coords.iter().enumerate() {
            assert_eq!(out[t * 3], (y * 10 + x) as f32);
            assert_eq!(out[t * 3 + 1], (100 + y * 10 + x) as f32);
            assert_eq!(out[t * 3 + 2], (200 + y * 10 + x) as f32);
        }
    }
}
