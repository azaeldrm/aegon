//! Image validation, target-size calculation, Pillow-compatible bicubic resampling, and
//! normalization to planar RGB `[3][height][width]` for vision encoders.

use crate::vision_model::{VisionArch, VisionConfig};

/// Maximum accepted width or height for an input image.
pub const MAX_IMAGE_SIDE: usize = 16384;

/// Fixed-point fractional bits used by Pillow's resampling kernel (`32 - 8 - 2`).
const PRECISION_BITS: u32 = 22;

/// Borrowed, validated 8-bit RGB image buffer (top-to-bottom rows, 3 bytes per pixel).
#[derive(Clone, Copy, Debug)]
pub struct RgbImage<'a> {
    rgb: &'a [u8],
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a> RgbImage<'a> {
    /// Validate an RGB buffer. `stride == 0` uses tightly packed rows (`width * 3`).
    pub fn new(rgb: &'a [u8], width: usize, height: usize, stride: usize) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("image dimensions must be non-zero, got {width}x{height}"));
        }
        if width > MAX_IMAGE_SIDE || height > MAX_IMAGE_SIDE {
            return Err(format!(
                "image dimensions {width}x{height} exceed maximum side {MAX_IMAGE_SIDE}"
            ));
        }
        let row_bytes = width
            .checked_mul(3)
            .ok_or_else(|| format!("image row byte count overflow for width {width}"))?;
        let stride = if stride == 0 { row_bytes } else { stride };
        if stride < row_bytes {
            return Err(format!(
                "image stride {stride} is smaller than row width {row_bytes}"
            ));
        }
        if stride > isize::MAX as usize {
            return Err(format!("image stride {stride} overflows addressable memory"));
        }
        let required = (height - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or_else(|| format!("image buffer size overflow for {width}x{height} stride {stride}"))?;
        if rgb.len() < required {
            return Err(format!(
                "image buffer has {} bytes, need at least {required} for {width}x{height} (stride {stride})",
                rgb.len()
            ));
        }
        Ok(Self {
            rgb,
            width,
            height,
            stride,
        })
    }

    pub fn rgb(&self) -> &'a [u8] {
        self.rgb
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn stride(&self) -> usize {
        self.stride
    }
}

/// Normalized planar RGB tensor `[3][height][width]` ready for patch embedding.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchInput {
    pub pixels: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

/// When raising the short edge of a thin image to `factor` pushes the area over `max_pixels`,
/// shorten the long edge to the largest aligned size that fits.
fn limit_long_edge(mut w: usize, mut h: usize, factor: usize, max_pixels: u64) -> (usize, usize) {
    if (w as u64) * (h as u64) > max_pixels {
        let f = factor as u64;
        if w > h {
            w = ((max_pixels / (h as u64) / f) * f).max(f) as usize;
        } else {
            h = ((max_pixels / (w as u64) / f) * f).max(f) as usize;
        }
    }
    (w, h)
}

/// Gemma 4 aspect-preserving target size (f32 math, round-half-away-from-zero, then long-edge cap).
fn target_size_gemma4(
    w: usize,
    h: usize,
    factor: usize,
    min_pixels: u64,
    max_pixels: u64,
) -> (usize, usize) {
    let f = factor as f32;
    let wf = w as f32;
    let hf = h as f32;
    let round_by = |x: f32| -> usize { ((x / f).round() as usize) * factor };
    let ceil_by = |x: f32| -> usize { ((x / f).ceil() as usize) * factor };
    let floor_by = |x: f32| -> usize { ((x / f).floor() as usize) * factor };

    let mut w_bar = round_by(wf).max(factor);
    let mut h_bar = round_by(hf).max(factor);
    let area = (w_bar as u64) * (h_bar as u64);

    if max_pixels > 0 && area > max_pixels {
        let beta = (hf * wf / (max_pixels as f32)).sqrt();
        h_bar = floor_by(hf / beta).max(factor);
        w_bar = floor_by(wf / beta).max(factor);
    } else if min_pixels > 0 && area < min_pixels {
        let beta = ((min_pixels as f32) / (hf * wf)).sqrt();
        h_bar = ceil_by(hf * beta);
        w_bar = ceil_by(wf * beta);
    }

    if max_pixels > 0 {
        limit_long_edge(w_bar, h_bar, factor, max_pixels)
    } else {
        (w_bar, h_bar)
    }
}

/// Qwen3.5 `smart_resize` for still images (`n_frames = temporal_factor = 1`, f64 math,
/// round-half-to-even), followed by a long-edge cap so thin images stay within the token budget.
fn target_size_qwen35(
    w: usize,
    h: usize,
    factor: usize,
    min_pixels: u64,
    max_pixels: u64,
) -> (usize, usize) {
    let f = factor as f64;
    let wf = w as f64;
    let hf = h as f64;

    let mut h_bar = ((hf / f).round_ties_even() as usize) * factor;
    let mut w_bar = ((wf / f).round_ties_even() as usize) * factor;
    let area = (h_bar as u64) * (w_bar as u64);

    if max_pixels > 0 && area > max_pixels {
        let beta = (hf * wf / (max_pixels as f64)).sqrt();
        h_bar = ((hf / beta / f).floor() as usize) * factor;
        w_bar = ((wf / beta / f).floor() as usize) * factor;
    } else if min_pixels > 0 && area < min_pixels {
        let beta = ((min_pixels as f64) / (hf * wf)).sqrt();
        h_bar = ((hf * beta / f).ceil() as usize) * factor;
        w_bar = ((wf * beta / f).ceil() as usize) * factor;
    }

    w_bar = w_bar.max(factor);
    h_bar = h_bar.max(factor);
    if max_pixels > 0 {
        limit_long_edge(w_bar, h_bar, factor, max_pixels)
    } else {
        (w_bar, h_bar)
    }
}

/// Compute the resized `(width, height)` for an input image of size `w`x`h`.
///
/// Both output sides are multiples of `cfg.patch_size * cfg.merge`. `max_tokens` overrides
/// `cfg.max_tokens` after clamping to the model family's supported range (`70..=1120` for
/// Gemma 4, `8..=4096` for Qwen3.5).
pub fn target_size(
    cfg: &VisionConfig,
    w: usize,
    h: usize,
    max_tokens: Option<usize>,
) -> (usize, usize) {
    if w == 0 || h == 0 {
        return (0, 0);
    }
    let factor = cfg.patch_size.saturating_mul(cfg.merge);
    if factor == 0 {
        return (0, 0);
    }
    let token_px = (factor as u64) * (factor as u64);
    let requested_max = max_tokens.unwrap_or(cfg.max_tokens);

    match cfg.arch {
        VisionArch::Gemma4 => {
            let max_tok = requested_max.clamp(70, 1120);
            let min_tok = cfg.min_tokens.min(max_tok);
            target_size_gemma4(w, h, factor, (min_tok as u64) * token_px, (max_tok as u64) * token_px)
        }
        VisionArch::Qwen35 => {
            let max_tok = requested_max.clamp(8, 4096);
            let min_tok = cfg.min_tokens.min(max_tok);
            target_size_qwen35(w, h, factor, (min_tok as u64) * token_px, (max_tok as u64) * token_px)
        }
    }
}

/// Pillow bicubic filter kernel (`a = -0.5`, support `[-2, 2]`).
#[inline]
fn bicubic_kernel(x: f64) -> f64 {
    let x = x.abs();
    const A: f64 = -0.5;
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

struct ResampleCoeffs {
    ksize: usize,
    /// `(first_src_idx, count)` for each output pixel.
    bounds: Vec<(usize, usize)>,
    /// Fixed-point (`2^PRECISION_BITS`) weights laid out as `[out_size][ksize]`.
    weights: Vec<i32>,
}

fn precompute_bicubic_coeffs(in_size: usize, out_size: usize) -> ResampleCoeffs {
    const FILTER_SUPPORT: f64 = 2.0;

    let scale = in_size as f64 / out_size as f64;
    let filter_scale = scale.max(1.0);
    let support = FILTER_SUPPORT * filter_scale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let inv_filter_scale = 1.0 / filter_scale;
    let fxp_scale = (1u32 << PRECISION_BITS) as f64;

    let mut bounds = Vec::with_capacity(out_size);
    let mut weights = vec![0i32; out_size * ksize];
    let mut row_f64 = vec![0.0f64; ksize];

    for out_i in 0..out_size {
        let center = (out_i as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as isize).max(0) as usize;
        let xmax = ((center + support + 0.5) as isize).clamp(0, in_size as isize) as usize;
        let count = xmax.saturating_sub(xmin);

        let mut sum = 0.0f64;
        for j in 0..count {
            let w = bicubic_kernel(((xmin + j) as f64 - center + 0.5) * inv_filter_scale);
            row_f64[j] = w;
            sum += w;
        }

        let dst = &mut weights[out_i * ksize..out_i * ksize + count];
        for j in 0..count {
            let norm = if sum != 0.0 { row_f64[j] / sum } else { row_f64[j] };
            // Match Pillow's +/-0.5 then truncate-toward-zero fixed-point rounding.
            let rounded = norm * fxp_scale + if norm < 0.0 { -0.5 } else { 0.5 };
            dst[j] = rounded as i32;
        }
        bounds.push((xmin, count));
    }

    ResampleCoeffs {
        ksize,
        bounds,
        weights,
    }
}

fn resample_horizontal(
    src: &[u8],
    src_stride: usize,
    height: usize,
    dst_w: usize,
    coeffs: &ResampleCoeffs,
) -> Vec<u8> {
    let bias: i32 = 1 << (PRECISION_BITS - 1);
    let dst_row_bytes = dst_w * 3;
    let mut out = vec![0u8; dst_row_bytes * height];

    for y in 0..height {
        let src_row = &src[y * src_stride..];
        let dst_row = &mut out[y * dst_row_bytes..(y + 1) * dst_row_bytes];
        for x in 0..dst_w {
            let (xmin, count) = coeffs.bounds[x];
            let k = &coeffs.weights[x * coeffs.ksize..x * coeffs.ksize + count];
            let mut s0 = bias;
            let mut s1 = bias;
            let mut s2 = bias;
            let base = xmin * 3;
            for j in 0..count {
                let w = k[j];
                let p = base + j * 3;
                s0 += (src_row[p] as i32) * w;
                s1 += (src_row[p + 1] as i32) * w;
                s2 += (src_row[p + 2] as i32) * w;
            }
            dst_row[x * 3] = clip_u8(s0 >> PRECISION_BITS);
            dst_row[x * 3 + 1] = clip_u8(s1 >> PRECISION_BITS);
            dst_row[x * 3 + 2] = clip_u8(s2 >> PRECISION_BITS);
        }
    }
    out
}

fn resample_vertical(
    src: &[u8],
    src_stride: usize,
    width: usize,
    dst_h: usize,
    coeffs: &ResampleCoeffs,
) -> Vec<u8> {
    let bias: i32 = 1 << (PRECISION_BITS - 1);
    let row_elems = width * 3;
    let mut out = vec![0u8; row_elems * dst_h];
    let mut acc = vec![0i32; row_elems];

    for y in 0..dst_h {
        let (ymin, count) = coeffs.bounds[y];
        let k = &coeffs.weights[y * coeffs.ksize..y * coeffs.ksize + count];
        acc.fill(bias);
        for j in 0..count {
            let src_row = &src[(ymin + j) * src_stride..(ymin + j) * src_stride + row_elems];
            let w = k[j];
            for i in 0..row_elems {
                acc[i] += (src_row[i] as i32) * w;
            }
        }
        let dst_row = &mut out[y * row_elems..(y + 1) * row_elems];
        for i in 0..row_elems {
            dst_row[i] = clip_u8(acc[i] >> PRECISION_BITS);
        }
    }
    out
}

/// Resize an RGB image using Pillow-compatible separable bicubic resampling (`a = -0.5`,
/// 22-bit fixed-point arithmetic). Skips any axis whose size is unchanged.
pub fn resize_rgb_bicubic(img: &RgbImage<'_>, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let need_h = dst_w != img.width;
    let need_v = dst_h != img.height;

    match (need_h, need_v) {
        (true, true) => {
            let h_coeffs = precompute_bicubic_coeffs(img.width, dst_w);
            let v_coeffs = precompute_bicubic_coeffs(img.height, dst_h);
            let tmp = resample_horizontal(img.rgb, img.stride, img.height, dst_w, &h_coeffs);
            resample_vertical(&tmp, dst_w * 3, dst_w, dst_h, &v_coeffs)
        }
        (true, false) => {
            let h_coeffs = precompute_bicubic_coeffs(img.width, dst_w);
            resample_horizontal(img.rgb, img.stride, img.height, dst_w, &h_coeffs)
        }
        (false, true) => {
            let v_coeffs = precompute_bicubic_coeffs(img.height, dst_h);
            resample_vertical(img.rgb, img.stride, img.width, dst_h, &v_coeffs)
        }
        (false, false) => {
            let row_bytes = img.width * 3;
            let mut out = Vec::with_capacity(row_bytes * img.height);
            for y in 0..img.height {
                let start = y * img.stride;
                out.extend_from_slice(&img.rgb[start..start + row_bytes]);
            }
            out
        }
    }
}

fn normalize_planar_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> PatchInput {
    let mut lut = [[0.0f32; 256]; 3];
    for c in 0..3 {
        for v in 0..256 {
            lut[c][v] = (v as f32 / 255.0 - mean[c]) / std[c];
        }
    }

    let plane = width * height;
    let mut pixels = vec![0.0f32; 3 * plane];
    let (r_plane, rest) = pixels.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    for y in 0..height {
        let src_row = &rgb[y * stride..y * stride + width * 3];
        let row_off = y * width;
        for x in 0..width {
            let p = x * 3;
            r_plane[row_off + x] = lut[0][src_row[p] as usize];
            g_plane[row_off + x] = lut[1][src_row[p + 1] as usize];
            b_plane[row_off + x] = lut[2][src_row[p + 2] as usize];
        }
    }

    PatchInput {
        pixels,
        width,
        height,
    }
}

/// Resize `img` to the model's target size and normalize into planar RGB `[3][height][width]`.
pub fn preprocess(
    cfg: &VisionConfig,
    img: &RgbImage<'_>,
    max_tokens: Option<usize>,
) -> Result<PatchInput, String> {
    if cfg.patch_size == 0 || cfg.merge == 0 {
        return Err("vision config has zero patch_size or merge".into());
    }
    if cfg.image_mean.iter().any(|&m| !m.is_finite())
        || cfg.image_std.iter().any(|&s| s == 0.0 || !s.is_finite())
    {
        return Err("vision config has invalid image normalization constants".into());
    }

    let (dst_w, dst_h) = target_size(cfg, img.width, img.height, max_tokens);
    if dst_w == 0 || dst_h == 0 {
        return Err(format!(
            "invalid target size {dst_w}x{dst_h} for input {}x{}",
            img.width, img.height
        ));
    }

    if dst_w == img.width && dst_h == img.height {
        Ok(normalize_planar_rgb(
            img.rgb,
            img.width,
            img.height,
            img.stride,
            cfg.image_mean,
            cfg.image_std,
        ))
    } else {
        let resized = resize_rgb_bicubic(img, dst_w, dst_h);
        Ok(normalize_planar_rgb(
            &resized,
            dst_w,
            dst_h,
            dst_w * 3,
            cfg.image_mean,
            cfg.image_std,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gemma4_cfg() -> VisionConfig {
        VisionConfig {
            arch: VisionArch::Gemma4,
            hidden_size: 768,
            intermediate_size: 3072,
            num_layers: 16,
            num_heads: 12,
            patch_size: 16,
            merge: 3,
            out_dim: 1536,
            norm_eps: 1e-6,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            min_tokens: 70,
            max_tokens: 280,
        }
    }

    fn qwen35_cfg() -> VisionConfig {
        VisionConfig {
            arch: VisionArch::Qwen35,
            hidden_size: 1024,
            intermediate_size: 4096,
            num_layers: 24,
            num_heads: 16,
            patch_size: 16,
            merge: 2,
            out_dim: 2048,
            norm_eps: 1e-6,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            min_tokens: 8,
            max_tokens: 1024,
        }
    }

    fn synthetic_rgb(w: usize, h: usize) -> Vec<u8> {
        let mut buf = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                buf[idx] = ((x * 37 + y * 73 + 11) % 256) as u8;
                buf[idx + 1] = ((x * 91 + y * 29 + 137) % 256) as u8;
                buf[idx + 2] = ((x * 13 + y * 53 + 211) % 256) as u8;
            }
        }
        buf
    }

    // Reference outputs generated with Pillow 13.0.0 Image.resize(..., Image.Resampling.BICUBIC).
    const EXPECTED_DOWNSCALE_11X9_TO_5X4: &[u8] = &[
        96, 116, 105, 145, 127, 110, 125, 131, 55, 99, 105, 91, 138, 131, 121, 125, 135, 114,
        107, 135, 141, 132, 111, 176, 131, 121, 153, 108, 119, 167, 134, 124, 156, 127, 122, 108,
        107, 149, 92, 129, 129, 74, 140, 129, 87, 90, 121, 84, 130, 118, 114, 140, 131, 144, 102,
        135, 179, 116, 162, 209,
    ];

    const EXPECTED_UPSCALE_4X3_TO_9X7: &[u8] = &[
        1, 123, 230, 8, 149, 232, 24, 218, 238, 43, 247, 245, 60, 157, 251, 76, 64, 255, 95, 82,
        255, 111, 139, 255, 118, 160, 255, 14, 133, 190, 21, 148, 192, 37, 190, 198, 56, 204, 205,
        73, 135, 211, 89, 68, 216, 109, 91, 223, 126, 145, 229, 134, 165, 231, 44, 156, 93, 51,
        145, 95, 67, 121, 101, 86, 97, 108, 102, 80, 114, 119, 76, 119, 145, 111, 126, 169, 158,
        132, 179, 177, 134, 81, 182, 7, 88, 146, 9, 104, 59, 15, 123, 0, 22, 140, 31, 28, 156, 87,
        33, 175, 134, 40, 191, 174, 46, 198, 192, 48, 118, 198, 17, 125, 159, 19, 141, 62, 25,
        160, 0, 32, 184, 36, 38, 196, 101, 43, 168, 150, 50, 128, 189, 56, 116, 207, 58, 148, 209,
        53, 155, 172, 55, 171, 84, 61, 190, 24, 68, 221, 56, 74, 228, 113, 79, 151, 161, 86, 52,
        201, 92, 19, 219, 94, 161, 214, 65, 168, 178, 67, 184, 91, 73, 203, 32, 80, 238, 63, 86,
        243, 119, 91, 145, 166, 98, 22, 206, 104, 0, 224, 106,
    ];

    const EXPECTED_SAME_5X4: &[u8] = &[
        11, 137, 211, 48, 228, 224, 85, 63, 237, 122, 154, 250, 159, 245, 7, 84, 166, 8, 121, 1,
        21, 158, 92, 34, 195, 183, 47, 232, 18, 60, 157, 195, 61, 194, 30, 74, 231, 121, 87, 12,
        212, 100, 49, 47, 113, 230, 224, 114, 11, 59, 127, 48, 150, 140, 85, 241, 153, 122, 76,
        166,
    ];

    const EXPECTED_HORIZ_ONLY_9X4_TO_4X4: &[u8] = &[
        36, 160, 228, 117, 152, 190, 196, 145, 17, 65, 66, 50, 109, 82, 17, 194, 103, 45, 77, 112,
        75, 91, 103, 103, 193, 111, 70, 92, 132, 98, 83, 141, 128, 172, 132, 156, 102, 140, 123,
        70, 169, 151, 174, 90, 181, 142, 111, 209,
    ];

    const EXPECTED_VERT_ONLY_4X9_TO_4X4: &[u8] = &[
        68, 157, 93, 108, 94, 106, 145, 83, 119, 132, 181, 133, 161, 225, 106, 86, 46, 119, 132,
        146, 132, 89, 178, 141, 120, 89, 142, 153, 122, 155, 110, 206, 168, 156, 42, 70, 72, 86,
        76, 110, 184, 89, 97, 58, 102, 134, 110, 118,
    ];

    #[test]
    fn bicubic_matches_pillow_exactly() {
        let cases: &[(&str, usize, usize, usize, usize, &[u8])] = &[
            ("downscale", 11, 9, 5, 4, EXPECTED_DOWNSCALE_11X9_TO_5X4),
            ("upscale", 4, 3, 9, 7, EXPECTED_UPSCALE_4X3_TO_9X7),
            ("same", 5, 4, 5, 4, EXPECTED_SAME_5X4),
            ("horiz_only", 9, 4, 4, 4, EXPECTED_HORIZ_ONLY_9X4_TO_4X4),
            ("vert_only", 4, 9, 4, 4, EXPECTED_VERT_ONLY_4X9_TO_4X4),
        ];
        for &(name, sw, sh, dw, dh, expected) in cases {
            let src = synthetic_rgb(sw, sh);
            let img = RgbImage::new(&src, sw, sh, 0).unwrap();
            let got = resize_rgb_bicubic(&img, dw, dh);
            assert_eq!(got.as_slice(), expected, "mismatch on {name}");

            // Same result when input rows carry trailing padding bytes.
            let pad_stride = sw * 3 + 7;
            let mut strided = vec![0xAAu8; sh * pad_stride];
            for y in 0..sh {
                strided[y * pad_stride..y * pad_stride + sw * 3]
                    .copy_from_slice(&src[y * sw * 3..(y + 1) * sw * 3]);
            }
            let img_s = RgbImage::new(&strided, sw, sh, pad_stride).unwrap();
            assert_eq!(
                resize_rgb_bicubic(&img_s, dw, dh).as_slice(),
                expected,
                "strided mismatch on {name}"
            );
        }
    }

    #[test]
    fn target_sizes_gemma4() {
        let cfg = gemma4_cfg();
        let factor = cfg.patch_size * cfg.merge; // 48
        let cases = [
            ((640, 488), (624, 480)),
            ((4000, 3000), (912, 672)),
            ((3000, 4000), (672, 912)),
            ((32, 32), (432, 432)),
            ((5000, 40), (4992, 48)),
            ((1, 1), (432, 432)),
        ];
        for ((w, h), expected) in cases {
            let got = target_size(&cfg, w, h, None);
            assert_eq!(got, expected, "gemma4 {w}x{h}");
            assert_eq!(got.0 % factor, 0);
            assert_eq!(got.1 % factor, 0);
            let toks = (got.0 / factor) * (got.1 / factor);
            assert!((70..=280).contains(&toks), "gemma4 {w}x{h} -> {toks} tokens");
        }

        // Caller max clamping to 70..=1120 and long-edge limit on thin images.
        let (tw, th) = target_size(&cfg, 5000, 40, Some(10));
        assert_eq!((tw, th), (3360, 48));
        assert_eq!((tw / factor) * (th / factor), 70);

        let (tw_hi, th_hi) = target_size(&cfg, 4000, 3000, Some(9999));
        let toks_hi = (tw_hi / factor) * (th_hi / factor);
        assert!(toks_hi <= 1120 && toks_hi > 280, "clamped high max gave {toks_hi}");
    }

    #[test]
    fn target_sizes_qwen35() {
        let cfg = qwen35_cfg();
        let factor = cfg.patch_size * cfg.merge; // 32
        let cases = [
            ((640, 488), (640, 480)),
            ((4000, 3000), (1152, 864)),
            ((3000, 4000), (864, 1152)),
            ((32, 32), (96, 96)),
            ((5000, 40), (4992, 32)),
            ((1, 1), (96, 96)),
        ];
        for ((w, h), expected) in cases {
            let got = target_size(&cfg, w, h, None);
            assert_eq!(got, expected, "qwen35 {w}x{h}");
            assert_eq!(got.0 % factor, 0);
            assert_eq!(got.1 % factor, 0);
            let toks = (got.0 / factor) * (got.1 / factor);
            assert!((8..=1024).contains(&toks), "qwen35 {w}x{h} -> {toks} tokens");
        }

        // Round-half-to-even check: 48/32 = 1.5 -> 2 (even), 80/32 = 2.5 -> 2 (even).
        assert_eq!(target_size(&cfg, 48, 320, None), (64, 320));
        assert_eq!(target_size(&cfg, 80, 320, None), (64, 320));

        // Very thin image with tight max_tokens stays at or under max.
        let (tw, th) = target_size(&cfg, 5000, 40, Some(100));
        assert_eq!((tw, th), (3200, 32));
        assert_eq!((tw / factor) * (th / factor), 100);

        // Caller max clamping to 8..=4096.
        let (tw_lo, th_lo) = target_size(&cfg, 5000, 40, Some(1));
        assert_eq!((tw_lo, th_lo), (256, 32));
        assert_eq!((tw_lo / factor) * (th_lo / factor), 8);

        let (tw_hi, th_hi) = target_size(&cfg, 4000, 3000, Some(100_000));
        let toks_hi = (tw_hi / factor) * (th_hi / factor);
        assert!(toks_hi <= 4096 && toks_hi > 1024, "clamped high max gave {toks_hi}");
    }

    #[test]
    fn rgb_image_validation_and_preprocess_planar_layout() {
        let buf = vec![0u8; 64];
        assert!(RgbImage::new(&buf, 0, 4, 0).is_err());
        assert!(RgbImage::new(&buf, 4, 0, 0).is_err());
        assert!(RgbImage::new(&buf, MAX_IMAGE_SIDE + 1, 1, 0).is_err());
        assert!(RgbImage::new(&buf, 1, MAX_IMAGE_SIDE + 1, 0).is_err());
        assert!(RgbImage::new(&buf[..11], 2, 2, 0).is_err());
        assert!(RgbImage::new(&buf, 2, 2, 5).is_err()); // stride < width * 3
        assert!(RgbImage::new(&buf, 2, 2, usize::MAX).is_err()); // overflow
        assert!(RgbImage::new(&buf, 2, 1, usize::MAX).is_err()); // > isize::MAX
        // Strided buffer too short for second row.
        assert!(RgbImage::new(&buf[..15], 2, 2, 10).is_err());
        // Tight strided buffer: (2-1)*10 + 6 = 16 bytes is valid.
        let ok = RgbImage::new(&buf[..16], 2, 2, 10).unwrap();
        assert_eq!((ok.width(), ok.height(), ok.stride()), (2, 2, 10));

        // Unchanged-size preprocess normalizes planar [3][H][W] accurately.
        let cfg = qwen35_cfg();
        let w = 96;
        let h = 96;
        let stride = w * 3 + 5;
        let mut raw = vec![0u8; h * stride];
        // Pixel (0, 0) = (0, 128, 255), pixel (1, 0) = (255, 0, 51)
        raw[0] = 0;
        raw[1] = 128;
        raw[2] = 255;
        raw[3] = 255;
        raw[4] = 0;
        raw[5] = 51;
        let img = RgbImage::new(&raw, w, h, stride).unwrap();
        let out = preprocess(&cfg, &img, None).unwrap();
        assert_eq!((out.width, out.height), (w, h));
        assert_eq!(out.pixels.len(), 3 * w * h);
        let plane = w * h;
        assert!((out.pixels[0] - (-1.0)).abs() < 1e-6);
        assert!((out.pixels[plane] - ((128.0 / 255.0 - 0.5) / 0.5)).abs() < 1e-6);
        assert!((out.pixels[2 * plane] - 1.0).abs() < 1e-6);
        assert!((out.pixels[1] - 1.0).abs() < 1e-6);
        assert!((out.pixels[plane + 1] - (-1.0)).abs() < 1e-6);
        assert!((out.pixels[2 * plane + 1] - ((51.0 / 255.0 - 0.5) / 0.5)).abs() < 1e-6);
    }
}
