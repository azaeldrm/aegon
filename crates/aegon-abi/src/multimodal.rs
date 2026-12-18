//! Prompts with images: splitting at markers, running the vision encoder and prefilling the result.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{IMAGE_MARKER, ImageEmbeds, PrefillSpan};
use aegon_core::vision_image::{RgbImage, preprocess};
use aegon_core::vision_model::{VisionArch, VisionWeights};
use aegon_core::weights::WeightSource;
use aegon_cpu::vision::VisionEncoder;

use crate::AegonBackend;

/// The vision part of a loaded model. The encoder is built on the first image, so text-only use
/// of a vision model costs no extra memory or load time.
pub(crate) struct VisionRuntime {
    weights: VisionWeights,
    num_threads: usize,
    encoder: Mutex<Option<Arc<VisionEncoder>>>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct VisionTotals {
    pub images: u32,
    pub image_tokens: u32,
    pub encode_ms: f64,
    pub backend: AegonBackend,
}

impl Default for VisionTotals {
    fn default() -> Self {
        Self { images: 0, image_tokens: 0, encode_ms: 0.0, backend: AegonBackend::Cpu }
    }
}

/// The caller's thread count, or half the cores when it is left at 0. One thread, the session
/// default, would take close to a minute per image.
fn encoder_threads(requested: usize) -> usize {
    match requested {
        0 => std::thread::available_parallelism().map_or(4, |n| n.get() / 2).clamp(1, 12),
        n => n,
    }
}

impl VisionRuntime {
    pub(crate) fn from_model(weights: &WeightSource, num_threads: usize) -> Result<Option<Arc<Self>>, String> {
        Ok(VisionWeights::from_model(weights)?.map(|weights| {
            Arc::new(Self { weights, num_threads: encoder_threads(num_threads), encoder: Mutex::new(None) })
        }))
    }

    fn encoder(&self) -> Result<Arc<VisionEncoder>, String> {
        let mut slot = self.encoder.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = slot.as_ref() {
            return Ok(Arc::clone(e));
        }
        let e = Arc::new(VisionEncoder::load(&self.weights, self.num_threads)?);
        *slot = Some(Arc::clone(&e));
        Ok(e)
    }

    /// Encode `images` in order and add their cost to `totals`.
    pub(crate) fn encode(
        &self,
        images: &[(RgbImage<'_>, Option<usize>)],
        totals: &mut VisionTotals,
    ) -> Result<Vec<ImageEmbeds>, String> {
        let t0 = Instant::now();
        let encoder = self.encoder()?;
        let mut out = Vec::with_capacity(images.len());
        for (image, max_tokens) in images {
            let input = preprocess(&self.weights.cfg, image, *max_tokens)?;
            out.push(encoder.encode(&input.pixels, input.width, input.height)?);
        }
        totals.images += out.len() as u32;
        totals.image_tokens += out.iter().map(|e| e.n_tokens() as u32).sum::<u32>();
        totals.encode_ms += t0.elapsed().as_secs_f64() * 1e3;
        totals.backend = AegonBackend::Cpu;
        Ok(out)
    }

    fn boundary_tokens(&self) -> (&'static str, &'static str) {
        match self.weights.cfg.arch {
            VisionArch::Gemma4 => ("<|image>", "<image|>"),
            VisionArch::Qwen35 => ("<|vision_start|>", "<|vision_end|>"),
        }
    }

    /// Tokenize the text around each marker. Piece `i` ends with the begin-image token of image `i`
    /// and piece `i + 1` starts with its end-image token.
    pub(crate) fn tokenize_around_images(
        &self,
        tokenizer: &AegonTokenizer,
        prompt: &str,
        image_count: usize,
        add_bos: bool,
    ) -> Result<Vec<Vec<u32>>, String> {
        let parts = split_prompt(prompt, image_count)?;
        let (begin, end) = self.boundary_tokens();
        let single = |s: &str| match tokenizer.encode(s, false)[..] {
            [id] => Ok(id),
            _ => Err(format!("the model's vocabulary has no '{s}' token")),
        };
        let (begin, end) = (single(begin)?, single(end)?);
        Ok(parts
            .iter()
            .enumerate()
            .map(|(i, text)| {
                let mut ids = if i > 0 { vec![end] } else { Vec::new() };
                let bos = add_bos && i == 0;
                if bos || !text.is_empty() {
                    ids.extend(tokenizer.encode(text, bos));
                }
                if i < image_count {
                    ids.push(begin);
                }
                ids
            })
            .collect())
    }
}

pub(crate) fn split_prompt(prompt: &str, image_count: usize) -> Result<Vec<&str>, String> {
    let parts: Vec<&str> = prompt.split(IMAGE_MARKER).collect();
    if parts.len() != image_count + 1 {
        return Err(format!("prompt has {} image markers but {image_count} images were given", parts.len() - 1));
    }
    Ok(parts)
}

/// Text pieces and images in prompt order.
pub(crate) fn interleave<'a>(text: &'a [Vec<u32>], images: &'a [ImageEmbeds]) -> Vec<PrefillSpan<'a>> {
    let mut spans = Vec::with_capacity(text.len() + images.len());
    for (i, ids) in text.iter().enumerate() {
        if !ids.is_empty() {
            spans.push(PrefillSpan::Tokens(ids));
        }
        if let Some(e) = images.get(i) {
            spans.push(PrefillSpan::Image(e));
        }
    }
    spans
}

/// Read a binary PPM (`P6`, 8 bits per channel) for the command-line tool: width, height, RGB bytes.
pub fn parse_ppm(bytes: &[u8]) -> Result<(u32, u32, &[u8]), String> {
    let mut pos = 0usize;
    let mut field = || -> Result<&str, String> {
        loop {
            while bytes.get(pos).is_some_and(u8::is_ascii_whitespace) {
                pos += 1;
            }
            if bytes.get(pos) != Some(&b'#') {
                break;
            }
            while bytes.get(pos).is_some_and(|&b| b != b'\n') {
                pos += 1;
            }
        }
        let start = pos;
        while bytes.get(pos).is_some_and(|b| !b.is_ascii_whitespace()) {
            pos += 1;
        }
        std::str::from_utf8(&bytes[start..pos]).map_err(|_| "bad PPM header".to_string())
    };
    if field()? != "P6" {
        return Err("not a binary PPM (P6) image".into());
    }
    let mut number = || field()?.parse::<u32>().map_err(|_| "bad PPM header".to_string());
    let (w, h, max) = (number()?, number()?, number()?);
    if max != 255 {
        return Err(format!("PPM with maximum value {max} is not supported, only 255"));
    }
    let data = bytes.get(pos + 1..).unwrap_or(&[]);
    let need = (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(3)).ok_or("PPM is too large")?;
    if need == 0 || data.len() < need {
        return Err(format!("PPM holds {} bytes of pixels, expected {need}", data.len()));
    }
    Ok((w, h, &data[..need]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_requires_one_marker_per_image() {
        let p = format!("a{IMAGE_MARKER}b{IMAGE_MARKER}");
        assert_eq!(split_prompt(&p, 2).unwrap(), ["a", "b", ""]);
        assert!(split_prompt(&p, 1).is_err());
        assert!(split_prompt("plain", 1).is_err());
        assert_eq!(split_prompt("plain", 0).unwrap(), ["plain"]);
    }

    #[test]
    fn interleave_keeps_prompt_order_and_skips_empty_text() {
        let e = ImageEmbeds { data: vec![0.0; 4], dim: 2, grid_w: 2, grid_h: 1 };
        let text = [vec![1, 2], vec![], vec![3]];
        let images = [e.clone(), e];
        let kinds: Vec<usize> = interleave(&text, &images)
            .iter()
            .map(|s| match s {
                PrefillSpan::Tokens(t) => t.len(),
                PrefillSpan::Image(_) => 0,
            })
            .collect();
        assert_eq!(kinds, [2, 0, 0, 1]);
    }

    #[test]
    fn ppm_header_with_comment_parses() {
        let mut f = b"P6\n# made by a tool\n2 1\n255\n".to_vec();
        f.extend([1, 2, 3, 4, 5, 6]);
        assert_eq!(parse_ppm(&f).unwrap(), (2, 1, &[1u8, 2, 3, 4, 5, 6][..]));
        f.pop();
        assert!(parse_ppm(&f).is_err());
        assert!(parse_ppm(b"P5\n1 1\n255\n0").is_err());
        assert!(parse_ppm(b"").is_err());
    }
}
