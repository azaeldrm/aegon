use aegon_core::vision::ImageEmbeds;
use aegon_core::vision_model::{VisionConfig, VisionWeights};

use crate::kernels::gelu_pytorch_tanh;
use crate::pool::CpuPool;

use super::ops::{
    WeightMatrix, add_inplace, apply_gemma4_rope_2d, bidirectional_attention, clamp_input,
    linear_nt, rmsnorm_rows,
};

struct ClampedLinear {
    weight: WeightMatrix,
    in_min: f32,
    in_max: f32,
    out_clamp: Option<(f32, f32)>,
}

impl ClampedLinear {
    fn load(
        weights: &VisionWeights,
        prefix: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let weight = WeightMatrix::load(weights, &format!("{prefix}.weight"), rows, cols)?;
        let c = weights.clamp(prefix)?;
        let out_clamp = if c[2] == f32::MIN && c[3] == f32::MAX {
            None
        } else {
            Some((c[2], c[3]))
        };
        Ok(Self {
            weight,
            in_min: c[0],
            in_max: c[1],
            out_clamp,
        })
    }

    fn apply(&self, pool: &CpuPool, x: &[f32], m: usize, scratch: &mut [f32], out: &mut [f32]) {
        let inp = clamp_input(x, self.in_min, self.in_max, &mut scratch[..m * self.weight.cols]);
        linear_nt(pool, inp, m, &self.weight, None, self.out_clamp, out);
    }
}

struct Gemma4Layer {
    ln1: Vec<f32>,
    attn_q: ClampedLinear,
    attn_k: ClampedLinear,
    attn_v: ClampedLinear,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_out: ClampedLinear,
    attn_post_norm: Vec<f32>,
    ln2: Vec<f32>,
    ffn_gate: ClampedLinear,
    ffn_up: ClampedLinear,
    ffn_down: ClampedLinear,
    ffn_post_norm: Vec<f32>,
}

pub(crate) struct Gemma4Vision {
    cfg: VisionConfig,
    patch_weight: WeightMatrix,
    pos_embd: Vec<f32>,
    pos_size: usize,
    layers: Vec<Gemma4Layer>,
    std_bias: Option<Vec<f32>>,
    std_scale: Option<Vec<f32>>,
    mm_input_proj: ClampedLinear,
}

impl Gemma4Vision {
    pub(crate) fn load(weights: &VisionWeights) -> Result<Self, String> {
        let cfg = weights.cfg.clone();
        let h = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let hd = cfg.head_dim();
        let p = cfg.patch_size;

        let patch_weight = WeightMatrix::load_conv2d(weights, "v.patch_embd.weight", h, 3, p, p)?;

        let pos_dims = weights.dims("v.position_embd.weight")?;
        if pos_dims.len() != 3 || pos_dims[0] != h || pos_dims[2] != 2 {
            return Err(format!(
                "v.position_embd.weight has dims {pos_dims:?}, expected [{h}, pos_size, 2]"
            ));
        }
        let pos_size = pos_dims[1];
        let pos_embd = weights.tensor_f32("v.position_embd.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let pfx = format!("v.blk.{i}");
            layers.push(Gemma4Layer {
                ln1: load_vec(weights, &format!("{pfx}.ln1.weight"), h)?,
                attn_q: ClampedLinear::load(weights, &format!("{pfx}.attn_q"), h, h)?,
                attn_k: ClampedLinear::load(weights, &format!("{pfx}.attn_k"), h, h)?,
                attn_v: ClampedLinear::load(weights, &format!("{pfx}.attn_v"), h, h)?,
                attn_q_norm: load_vec(weights, &format!("{pfx}.attn_q_norm.weight"), hd)?,
                attn_k_norm: load_vec(weights, &format!("{pfx}.attn_k_norm.weight"), hd)?,
                attn_out: ClampedLinear::load(weights, &format!("{pfx}.attn_out"), h, h)?,
                attn_post_norm: load_vec(weights, &format!("{pfx}.attn_post_norm.weight"), h)?,
                ln2: load_vec(weights, &format!("{pfx}.ln2.weight"), h)?,
                ffn_gate: ClampedLinear::load(weights, &format!("{pfx}.ffn_gate"), ff, h)?,
                ffn_up: ClampedLinear::load(weights, &format!("{pfx}.ffn_up"), ff, h)?,
                ffn_down: ClampedLinear::load(weights, &format!("{pfx}.ffn_down"), h, ff)?,
                ffn_post_norm: load_vec(weights, &format!("{pfx}.ffn_post_norm.weight"), h)?,
            });
        }

        let (std_bias, std_scale) =
            if weights.has_tensor("v.std_bias") && weights.has_tensor("v.std_scale") {
                (
                    Some(load_vec(weights, "v.std_bias", h)?),
                    Some(load_vec(weights, "v.std_scale", h)?),
                )
            } else {
                (None, None)
            };

        let mm_input_proj = ClampedLinear::load(weights, "mm.input_projection", cfg.out_dim, h)?;

        Ok(Self {
            cfg,
            patch_weight,
            pos_embd,
            pos_size,
            layers,
            std_bias,
            std_scale,
            mm_input_proj,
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
        let mut patch_buf = vec![0.0f32; n_patches * patch_dim];
        extract_patches_raster(pixels, width, height, p, &mut patch_buf);

        let mut hidden = vec![0.0f32; n_patches * h];
        linear_nt(pool, &patch_buf, n_patches, &self.patch_weight, None, None, &mut hidden);

        add_gemma4_pos_embed(&mut hidden, &self.pos_embd, self.pos_size, pw, ph, h);
        if let Some(cb) = tap.as_deref_mut() {
            cb("patch", &hidden);
        }

        let (cos_x, sin_x, cos_y, sin_y) = precompute_gemma4_rope(pw, ph, hd, self.cfg.rope_theta());

        let mut norm_buf = vec![0.0f32; n_patches * h];
        let mut clamp_scratch = vec![0.0f32; n_patches * ff.max(h)];
        let mut q = vec![0.0f32; n_patches * h];
        let mut k = vec![0.0f32; n_patches * h];
        let mut v = vec![0.0f32; n_patches * h];
        let mut q_normed = vec![0.0f32; n_patches * h];
        let mut k_normed = vec![0.0f32; n_patches * h];
        let mut v_normed = vec![0.0f32; n_patches * h];
        let mut attn_buf = vec![0.0f32; n_patches * h];
        let mut proj_buf = vec![0.0f32; n_patches * h];
        let mut gate_buf = vec![0.0f32; n_patches * ff];
        let mut up_buf = vec![0.0f32; n_patches * ff];

        for (il, layer) in self.layers.iter().enumerate() {
            rmsnorm_rows(&hidden, Some(&layer.ln1), n_patches, h, eps, &mut norm_buf);
            layer.attn_q.apply(pool, &norm_buf, n_patches, &mut clamp_scratch, &mut q);
            layer.attn_k.apply(pool, &norm_buf, n_patches, &mut clamp_scratch, &mut k);
            layer.attn_v.apply(pool, &norm_buf, n_patches, &mut clamp_scratch, &mut v);

            rmsnorm_rows(&q, Some(&layer.attn_q_norm), n_patches * nh, hd, eps, &mut q_normed);
            rmsnorm_rows(&k, Some(&layer.attn_k_norm), n_patches * nh, hd, eps, &mut k_normed);
            rmsnorm_rows(&v, None, n_patches * nh, hd, eps, &mut v_normed);

            apply_gemma4_rope_2d(&mut q_normed, n_patches, nh, hd, &cos_x, &sin_x, &cos_y, &sin_y);
            apply_gemma4_rope_2d(&mut k_normed, n_patches, nh, hd, &cos_x, &sin_x, &cos_y, &sin_y);

            bidirectional_attention(pool, &q_normed, &k_normed, &v_normed, n_patches, nh, hd, 1.0, &mut attn_buf);

            layer.attn_out.apply(pool, &attn_buf, n_patches, &mut clamp_scratch, &mut proj_buf);
            rmsnorm_rows(&proj_buf, Some(&layer.attn_post_norm), n_patches, h, eps, &mut norm_buf);
            add_inplace(&mut hidden, &norm_buf);

            rmsnorm_rows(&hidden, Some(&layer.ln2), n_patches, h, eps, &mut norm_buf);
            layer.ffn_gate.apply(pool, &norm_buf, n_patches, &mut clamp_scratch, &mut gate_buf);
            layer.ffn_up.apply(pool, &norm_buf, n_patches, &mut clamp_scratch, &mut up_buf);
            for (g, &u) in gate_buf.iter_mut().zip(up_buf.iter()) {
                *g = gelu_pytorch_tanh(*g) * u;
            }
            layer.ffn_down.apply(pool, &gate_buf, n_patches, &mut clamp_scratch, &mut proj_buf);
            rmsnorm_rows(&proj_buf, Some(&layer.ffn_post_norm), n_patches, h, eps, &mut norm_buf);
            add_inplace(&mut hidden, &norm_buf);

            if let Some(cb) = tap.as_deref_mut() {
                cb(&format!("layer.{il}"), &hidden);
            }
        }

        let mut pooled = vec![0.0f32; n_out * h];
        avg_pool_2d_scaled(&hidden, pw, ph, h, merge, &mut pooled);
        if let (Some(bias), Some(scale)) = (&self.std_bias, &self.std_scale) {
            for r in 0..n_out {
                let row = &mut pooled[r * h..(r + 1) * h];
                for i in 0..h {
                    row[i] = (row[i] - bias[i]) * scale[i];
                }
            }
        }
        if let Some(cb) = tap.as_deref_mut() {
            cb("pooled", &pooled);
        }

        let mut pooled_normed = vec![0.0f32; n_out * h];
        rmsnorm_rows(&pooled, None, n_out, h, eps, &mut pooled_normed);
        let mut out = vec![0.0f32; n_out * self.cfg.out_dim];
        self.mm_input_proj
            .apply(pool, &pooled_normed, n_out, &mut clamp_scratch, &mut out);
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

pub(crate) fn extract_patches_raster(
    pixels: &[f32],
    width: usize,
    height: usize,
    p: usize,
    out: &mut [f32],
) {
    let pw = width / p;
    let ph = height / p;
    let plane = width * height;
    let patch_area = p * p;
    let patch_dim = 3 * patch_area;
    debug_assert_eq!(out.len(), pw * ph * patch_dim);

    for py in 0..ph {
        for px in 0..pw {
            let dst = &mut out[(py * pw + px) * patch_dim..(py * pw + px + 1) * patch_dim];
            for c in 0..3 {
                let ch_base = c * plane;
                let dst_c = &mut dst[c * patch_area..(c + 1) * patch_area];
                for dy in 0..p {
                    let row_start = ch_base + (py * p + dy) * width + px * p;
                    dst_c[dy * p..(dy + 1) * p].copy_from_slice(&pixels[row_start..row_start + p]);
                }
            }
        }
    }
}

pub(crate) fn add_gemma4_pos_embed(
    hidden: &mut [f32],
    pos_embd: &[f32],
    pos_size: usize,
    pw: usize,
    ph: usize,
    h: usize,
) {
    let tbl_x = &pos_embd[..pos_size * h];
    let tbl_y = &pos_embd[pos_size * h..2 * pos_size * h];
    for py in 0..ph {
        let ey = &tbl_y[py * h..(py + 1) * h];
        for px in 0..pw {
            let ex = &tbl_x[px * h..(px + 1) * h];
            let dst = &mut hidden[(py * pw + px) * h..(py * pw + px + 1) * h];
            for d in 0..h {
                dst[d] += ex[d] + ey[d];
            }
        }
    }
}

pub(crate) fn precompute_gemma4_rope(
    pw: usize,
    ph: usize,
    head_dim: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let spatial_dim = head_dim / 2;
    let quarter = head_dim / 4;
    let inv_freq: Vec<f32> = (0..quarter)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / spatial_dim as f32))
        .collect();

    let n = pw * ph;
    let mut cos_x = vec![0.0f32; n * quarter];
    let mut sin_x = vec![0.0f32; n * quarter];
    let mut cos_y = vec![0.0f32; n * quarter];
    let mut sin_y = vec![0.0f32; n * quarter];

    for py in 0..ph {
        for px in 0..pw {
            let off = (py * pw + px) * quarter;
            for i in 0..quarter {
                let ax = (px as f32) * inv_freq[i];
                let ay = (py as f32) * inv_freq[i];
                cos_x[off + i] = ax.cos();
                sin_x[off + i] = ax.sin();
                cos_y[off + i] = ay.cos();
                sin_y[off + i] = ay.sin();
            }
        }
    }
    (cos_x, sin_x, cos_y, sin_y)
}

pub(crate) fn avg_pool_2d_scaled(
    src: &[f32],
    pw: usize,
    ph: usize,
    h: usize,
    merge: usize,
    out: &mut [f32],
) {
    let gw = pw / merge;
    let gh = ph / merge;
    let scale = (h as f32).sqrt() / ((merge * merge) as f32);
    debug_assert_eq!(out.len(), gw * gh * h);

    for oy in 0..gh {
        for ox in 0..gw {
            let dst = &mut out[(oy * gw + ox) * h..(oy * gw + ox + 1) * h];
            dst.fill(0.0);
            for dy in 0..merge {
                for dx in 0..merge {
                    let py = oy * merge + dy;
                    let px = ox * merge + dx;
                    let s = &src[(py * pw + px) * h..(py * pw + px + 1) * h];
                    for d in 0..h {
                        dst[d] += s[d];
                    }
                }
            }
            for v in dst.iter_mut() {
                *v *= scale;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avg_pool_2d_scaled_hand_checked() {
        let src: Vec<f32> = (1..=9).map(|x| x as f32).collect();
        let mut out = [0.0f32; 1];
        avg_pool_2d_scaled(&src, 3, 3, 1, 3, &mut out);
        assert!((out[0] - 5.0).abs() < 1e-6);

        let mut src2 = vec![0.0f32; 18 * 4];
        for py in 0..3 {
            for px in 0..6 {
                let block = if px < 3 { 1.0 } else { 3.0 };
                for d in 0..4 {
                    src2[(py * 6 + px) * 4 + d] = block + d as f32;
                }
            }
        }
        let mut out2 = vec![0.0f32; 2 * 4];
        avg_pool_2d_scaled(&src2, 6, 3, 4, 3, &mut out2);
        for d in 0..4 {
            assert!((out2[d] - (1.0 + d as f32) * 2.0).abs() < 1e-5);
            assert!((out2[4 + d] - (3.0 + d as f32) * 2.0).abs() < 1e-5);
        }
    }

    #[test]
    fn pos_embed_adds_x_then_y_tables() {
        let tbl = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
            10.0, 20.0, 30.0, 40.0, 50.0, 60.0,
        ];
        let mut hidden = vec![0.0f32; 6 * 2];
        add_gemma4_pos_embed(&mut hidden, &tbl, 3, 3, 2, 2);
        assert_eq!(&hidden[10..12], &[35.0, 46.0]);
        assert_eq!(&hidden[2..4], &[13.0, 24.0]);
    }
}
