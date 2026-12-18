//! Reference CPU vision encoders for Gemma 4 (`gemma4v`) and Qwen3.5 (`qwen3vl_merger`).

mod gemma4;
mod ops;
mod qwen35;

use aegon_core::vision::ImageEmbeds;
use aegon_core::vision_model::{VisionArch, VisionConfig, VisionWeights};

use crate::pool::CpuPool;

enum Impl {
    Gemma4(gemma4::Gemma4Vision),
    Qwen35(qwen35::Qwen35Vision),
}

/// CPU reference vision encoder backed by the persistent [`CpuPool`].
pub struct VisionEncoder {
    cfg: VisionConfig,
    inner: Impl,
    pool: CpuPool,
}

impl VisionEncoder {
    /// Load vision weights from a GGUF or `.aegon` container and initialize a thread pool.
    pub fn load(weights: &VisionWeights, num_threads: usize) -> Result<Self, String> {
        let cfg = weights.cfg.clone();
        let inner = match cfg.arch {
            VisionArch::Gemma4 => Impl::Gemma4(gemma4::Gemma4Vision::load(weights)?),
            VisionArch::Qwen35 => Impl::Qwen35(qwen35::Qwen35Vision::load(weights)?),
        };
        Ok(Self {
            cfg,
            inner,
            pool: CpuPool::new(num_threads),
        })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    /// Encode normalized planar RGB `[3][height][width]` pixels into decoder-ready embeddings.
    /// Both `width` and `height` must be positive multiples of `patch_size * merge`.
    pub fn encode(&self, pixels: &[f32], width: usize, height: usize) -> Result<ImageEmbeds, String> {
        self.encode_inner(pixels, width, height, None)
    }

    /// Same as [`Self::encode`], invoking `tap(name, values)` for intermediate activations:
    /// `"patch"`, `"layer.N"`, `"pooled"` (Gemma 4) / `"merged_in"` (Qwen3.5), and `"out"`.
    pub fn encode_with_taps(
        &self,
        pixels: &[f32],
        width: usize,
        height: usize,
        tap: &mut dyn FnMut(&str, &[f32]),
    ) -> Result<ImageEmbeds, String> {
        self.encode_inner(pixels, width, height, Some(tap))
    }

    fn encode_inner(
        &self,
        pixels: &[f32],
        width: usize,
        height: usize,
        tap: Option<&mut dyn FnMut(&str, &[f32])>,
    ) -> Result<ImageEmbeds, String> {
        let side_mult = self.cfg.patch_size * self.cfg.merge;
        if width == 0 || height == 0 || width % side_mult != 0 || height % side_mult != 0 {
            return Err(format!(
                "image size {width}x{height} must be positive multiples of {side_mult}"
            ));
        }
        let expected = 3usize
            .checked_mul(width)
            .and_then(|n| n.checked_mul(height))
            .ok_or_else(|| format!("image size {width}x{height} overflows"))?;
        if pixels.len() != expected {
            return Err(format!(
                "pixel buffer has {} values, expected {expected} for 3x{height}x{width}",
                pixels.len()
            ));
        }

        match &self.inner {
            Impl::Gemma4(enc) => enc.encode_with_taps(&self.pool, pixels, width, height, tap),
            Impl::Qwen35(enc) => enc.encode_with_taps(&self.pool, pixels, width, height, tap),
        }
    }
}
