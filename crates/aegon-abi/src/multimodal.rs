//! Prompts with images: splitting at markers, running the vision encoder and prefilling the result.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{IMAGE_MARKER, ImageEmbeds, PrefillSpan};
use aegon_core::vision_image::{RgbImage, preprocess};
use aegon_core::vision_model::{VisionArch, VisionWeights};
use aegon_cpu::vision::VisionEncoder;
use aegon_vulkan::VulkanVisionEncoder;
use aegon_vulkan::vk::{VkContext, with_vk_cache_path};

use crate::AegonBackend;

/// Where the vision encoder runs.
pub(crate) enum VisionDevice {
    Cpu,
    /// On the GPU, in the text model's context when it has one. Falls back to the CPU.
    Vulkan(Option<Arc<VkContext>>),
}

enum Encoder {
    Cpu(VisionEncoder),
    Vulkan(VulkanVisionEncoder),
}

/// The vision part of a loaded model. The encoder is built on the first image, so text-only use
/// of a vision model costs no extra memory or load time.
pub(crate) struct VisionRuntime {
    weights: VisionWeights,
    device: VisionDevice,
    num_threads: usize,
    vk_cache_path: Option<PathBuf>,
    encoder: Mutex<Option<Encoder>>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct VisionTotals {
    pub images: u32,
    pub image_tokens: u32,
    pub encode_ms: f64,
    pub load_ms: f64,
    pub backend: AegonBackend,
}

impl Default for VisionTotals {
    fn default() -> Self {
        Self { images: 0, image_tokens: 0, encode_ms: 0.0, load_ms: 0.0, backend: AegonBackend::Cpu }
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
    pub(crate) fn new(
        weights: VisionWeights,
        device: VisionDevice,
        num_threads: usize,
        vk_cache_path: Option<PathBuf>,
    ) -> Self {
        Self {
            weights,
            device,
            num_threads: encoder_threads(num_threads),
            vk_cache_path,
            encoder: Mutex::new(None),
        }
    }

    fn load_cpu(&self) -> Result<Encoder, String> {
        Ok(Encoder::Cpu(VisionEncoder::load(&self.weights, self.num_threads)?))
    }

    fn load_encoder(&self) -> Result<Encoder, String> {
        if let VisionDevice::Vulkan(ctx) = &self.device {
            let res = with_vk_cache_path(self.vk_cache_path.as_deref(), || {
                VulkanVisionEncoder::load(&self.weights, ctx.clone())
            });
            match res {
                Ok(e) => return Ok(Encoder::Vulkan(e)),
                Err(e) => eprintln!("[aegon] vision encoder can't use the GPU, using the CPU: {e}"),
            }
        }
        self.load_cpu()
    }

    /// Encode `images` in order and add their cost to `totals`.
    pub(crate) fn encode(
        &self,
        images: &[(RgbImage<'_>, Option<usize>)],
        totals: &mut VisionTotals,
    ) -> Result<Vec<ImageEmbeds>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        // Held for the whole call: sessions of one model share the encoder.
        // Keep the loaded encoder inside `slot` so errors in preprocess/encode never drop it.
        let mut slot = self.encoder.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            let t_load = Instant::now();
            let e = self.load_encoder()?;
            totals.load_ms += t_load.elapsed().as_secs_f64() * 1e3;
            *slot = Some(e);
        }
        let encoder = slot.as_mut().unwrap();
        let t0 = Instant::now();
        let mut out = Vec::with_capacity(images.len());
        for (image, max_tokens) in images {
            let input = preprocess(&self.weights.cfg, image, *max_tokens)?;
            let (pixels, w, h) = (&input.pixels, input.width, input.height);
            let embeds = match encoder {
                Encoder::Cpu(e) => e.encode(pixels, w, h)?,
                Encoder::Vulkan(e) => match e.encode(pixels, w, h) {
                    Ok(embeds) => embeds,
                    Err(err) => {
                        eprintln!("[aegon] vision encoder failed on the GPU, using the CPU: {err}");
                        *encoder = self.load_cpu()?;
                        match encoder {
                            Encoder::Cpu(e) => e.encode(pixels, w, h)?,
                            Encoder::Vulkan(_) => unreachable!("load_cpu returns a CPU encoder"),
                        }
                    }
                },
            };
            out.push(embeds);
        }
        totals.backend = match encoder {
            Encoder::Cpu(_) => AegonBackend::Cpu,
            Encoder::Vulkan(e) => {
                e.release_workspace();
                AegonBackend::Vulkan
            }
        };
        totals.images += out.len() as u32;
        totals.image_tokens += out.iter().map(|e| e.n_tokens() as u32).sum::<u32>();
        totals.encode_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }

    #[cfg(test)]
    pub(crate) fn is_loaded(&self) -> bool {
        self.encoder.lock().unwrap_or_else(|e| e.into_inner()).is_some()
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

    #[test]
    fn vision_runtime_keeps_loaded_encoder_on_encode_error() {
        use aegon_core::format::{AegonWriter, ArchId, DType};
        use aegon_core::vision_model::VisionConfig;
        use aegon_core::weights::WeightSource;

        let path = std::env::temp_dir().join(format!(
            "aegon_vision_keep_encoder_test_{}.aegon",
            std::process::id()
        ));
        let vcfg = VisionConfig {
            arch: VisionArch::Qwen35,
            hidden_size: 4,
            intermediate_size: 4,
            num_layers: 1,
            num_heads: 1,
            patch_size: 2,
            merge: 2,
            out_dim: 8,
            norm_eps: 1e-5,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            min_tokens: 1,
            max_tokens: 16,
        };
        let cfg_json = format!("{{\"vision\":{}}}", vcfg.to_json());
        let zeros = |n: usize| -> Vec<u8> { vec![0u8; n * 4] };
        let ones = |n: usize| -> Vec<u8> {
            (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
        };
        let (h, ff, p, merge_dim, out_dim) = (4usize, 4usize, 2usize, 16usize, 8usize);
        let mut wr = AegonWriter::create(&path, ArchId::GqaDense, cfg_json.as_bytes(), &[]).unwrap();
        wr.add_tensor("v.patch_embd.weight", DType::F32, &[p as u64, p as u64, 3, h as u64], &zeros(p * p * 3 * h)).unwrap();
        wr.add_tensor("v.patch_embd.weight.1", DType::F32, &[p as u64, p as u64, 3, h as u64], &zeros(p * p * 3 * h)).unwrap();
        wr.add_tensor("v.patch_embd.bias", DType::F32, &[h as u64], &zeros(h)).unwrap();
        wr.add_tensor("v.position_embd.weight", DType::F32, &[h as u64, 16], &zeros(h * 16)).unwrap();
        wr.add_tensor("v.blk.0.ln1.weight", DType::F32, &[h as u64], &ones(h)).unwrap();
        wr.add_tensor("v.blk.0.ln1.bias", DType::F32, &[h as u64], &zeros(h)).unwrap();
        wr.add_tensor("v.blk.0.attn_qkv.weight", DType::F32, &[h as u64, (3 * h) as u64], &zeros(3 * h * h)).unwrap();
        wr.add_tensor("v.blk.0.attn_qkv.bias", DType::F32, &[(3 * h) as u64], &zeros(3 * h)).unwrap();
        wr.add_tensor("v.blk.0.attn_out.weight", DType::F32, &[h as u64, h as u64], &zeros(h * h)).unwrap();
        wr.add_tensor("v.blk.0.attn_out.bias", DType::F32, &[h as u64], &zeros(h)).unwrap();
        wr.add_tensor("v.blk.0.ln2.weight", DType::F32, &[h as u64], &ones(h)).unwrap();
        wr.add_tensor("v.blk.0.ln2.bias", DType::F32, &[h as u64], &zeros(h)).unwrap();
        wr.add_tensor("v.blk.0.ffn_up.weight", DType::F32, &[h as u64, ff as u64], &zeros(h * ff)).unwrap();
        wr.add_tensor("v.blk.0.ffn_up.bias", DType::F32, &[ff as u64], &zeros(ff)).unwrap();
        wr.add_tensor("v.blk.0.ffn_down.weight", DType::F32, &[ff as u64, h as u64], &zeros(ff * h)).unwrap();
        wr.add_tensor("v.blk.0.ffn_down.bias", DType::F32, &[h as u64], &zeros(h)).unwrap();
        wr.add_tensor("v.post_ln.weight", DType::F32, &[h as u64], &ones(h)).unwrap();
        wr.add_tensor("v.post_ln.bias", DType::F32, &[h as u64], &zeros(h)).unwrap();
        wr.add_tensor("mm.0.weight", DType::F32, &[merge_dim as u64, merge_dim as u64], &zeros(merge_dim * merge_dim)).unwrap();
        wr.add_tensor("mm.0.bias", DType::F32, &[merge_dim as u64], &zeros(merge_dim)).unwrap();
        wr.add_tensor("mm.2.weight", DType::F32, &[merge_dim as u64, out_dim as u64], &zeros(merge_dim * out_dim)).unwrap();
        wr.add_tensor("mm.2.bias", DType::F32, &[out_dim as u64], &zeros(out_dim)).unwrap();
        wr.finish().unwrap();

        let ws = WeightSource::open(&path).unwrap();
        let vw = VisionWeights::from_model(&ws).unwrap().expect("vision weights");
        let mut rt = VisionRuntime::new(vw, VisionDevice::Cpu, 1, None);

        let rgb = vec![128u8; 8 * 8 * 3];
        let img = RgbImage::new(&rgb, 8, 8, 0).unwrap();

        // First call loads the encoder and succeeds.
        let mut t1 = VisionTotals::default();
        let embeds = rt.encode(&[(img, Some(8))], &mut t1).unwrap();
        assert_eq!(embeds.len(), 1);
        assert!(rt.is_loaded());
        assert_eq!(t1.images, 1);

        // Trigger a preprocess error while encoder is already loaded.
        rt.weights.cfg.image_std = [0.0; 3];
        let mut t2 = VisionTotals::default();
        assert!(rt.encode(&[(img, Some(8))], &mut t2).is_err());
        // Encoder must remain cached in `self.encoder`, not dropped!
        assert!(rt.is_loaded(), "encoder was dropped on preprocess error");
        assert_eq!(t2.images, 0);
        assert_eq!(t2.load_ms, 0.0);

        // Restore valid config: subsequent encode reuses cached encoder (load_ms == 0).
        rt.weights.cfg.image_std = [0.5; 3];
        let mut t3 = VisionTotals::default();
        assert!(rt.encode(&[(img, Some(8))], &mut t3).is_ok());
        assert_eq!(t3.load_ms, 0.0);
        assert_eq!(t3.images, 1);

        let _ = std::fs::remove_file(&path);
    }
}
