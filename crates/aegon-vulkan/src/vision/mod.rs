mod gemma4;
mod ops;
mod qwen35;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use aegon_core::vision::ImageEmbeds;
use aegon_core::vision_model::{VisionArch, VisionConfig, VisionWeights};

use crate::vk::VkContext;

use self::ops::{VisionPipelines, VisionWorkspace};

#[derive(Clone, Debug)]
pub struct VisionEncodeProfile {
    pub submit_ms: Vec<f64>,
    pub total_ms: f64,
    pub peak_gpu_bytes: usize,
}

enum Impl {
    Gemma4(gemma4::Gemma4VulkanVision),
    Qwen35(qwen35::Qwen35VulkanVision),
}

pub struct VulkanVisionEncoder {
    cfg: VisionConfig,
    vk: Arc<VkContext>,
    pipes: Option<VisionPipelines>,
    inner: Impl,
    workspace: Mutex<Option<VisionWorkspace>>,
    peak_gpu_bytes: AtomicUsize,
    last_profile: Mutex<Option<VisionEncodeProfile>>,
}

impl VulkanVisionEncoder {
    pub fn load(weights: &VisionWeights, vk: Option<Arc<VkContext>>) -> Result<Self, String> {
        let vk = match vk {
            Some(ctx) => ctx,
            None => Arc::new(VkContext::new()?),
        };
        let pipes = VisionPipelines::create(&vk)?;
        let cfg = weights.cfg.clone();
        let inner = match cfg.arch {
            VisionArch::Gemma4 => match gemma4::Gemma4VulkanVision::load(&vk, weights) {
                Ok(enc) => Impl::Gemma4(enc),
                Err(e) => {
                    pipes.destroy(&vk);
                    return Err(e);
                }
            },
            VisionArch::Qwen35 => match qwen35::Qwen35VulkanVision::load(&vk, weights) {
                Ok(enc) => Impl::Qwen35(enc),
                Err(e) => {
                    pipes.destroy(&vk);
                    return Err(e);
                }
            },
        };
        let weight_bytes = match &inner {
            Impl::Gemma4(e) => e.weight_bytes(),
            Impl::Qwen35(e) => e.weight_bytes(),
        };
        Ok(Self {
            cfg,
            vk,
            pipes: Some(pipes),
            inner,
            workspace: Mutex::new(None),
            peak_gpu_bytes: AtomicUsize::new(weight_bytes),
            last_profile: Mutex::new(None),
        })
    }

    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    pub fn vk(&self) -> &Arc<VkContext> {
        &self.vk
    }

    pub fn using_f16(&self) -> bool {
        self.pipes.as_ref().is_some_and(VisionPipelines::using_f16)
    }

    pub fn weight_bytes(&self) -> usize {
        match &self.inner {
            Impl::Gemma4(e) => e.weight_bytes(),
            Impl::Qwen35(e) => e.weight_bytes(),
        }
    }

    pub fn peak_gpu_bytes(&self) -> usize {
        self.peak_gpu_bytes.load(Ordering::Relaxed)
    }

    pub fn last_profile(&self) -> Option<VisionEncodeProfile> {
        self.last_profile.lock().ok().and_then(|g| g.clone())
    }

    pub fn release_workspace(&self) {
        if let Ok(mut guard) = self.workspace.lock()
            && let Some(ws) = guard.take()
        {
            ws.destroy(&self.vk);
        }
    }

    pub fn encode(&self, pixels: &[f32], width: usize, height: usize) -> Result<ImageEmbeds, String> {
        self.encode_inner(pixels, width, height, None)
    }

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
        if width == 0 || height == 0 || !width.is_multiple_of(side_mult) || !height.is_multiple_of(side_mult) {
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

        let pipes = self.pipes.as_ref().expect("VulkanVisionEncoder dropped");
        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|_| "vision workspace mutex poisoned".to_string())?;
        let t_total = Instant::now();
        let (embeds, submit_ms, total_gpu_bytes) = match &self.inner {
            Impl::Gemma4(enc) => {
                enc.encode_with_taps(&self.vk, pipes, &mut ws_guard, pixels, width, height, tap)?
            }
            Impl::Qwen35(enc) => {
                enc.encode_with_taps(&self.vk, pipes, &mut ws_guard, pixels, width, height, tap)?
            }
        };
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        self.peak_gpu_bytes
            .fetch_max(total_gpu_bytes, Ordering::Relaxed);
        if let Ok(mut guard) = self.last_profile.lock() {
            *guard = Some(VisionEncodeProfile {
                submit_ms,
                total_ms,
                peak_gpu_bytes: total_gpu_bytes,
            });
        }

        Ok(embeds)
    }
}

impl Drop for VulkanVisionEncoder {
    fn drop(&mut self) {
        self.release_workspace();
        match &mut self.inner {
            Impl::Gemma4(enc) => enc.destroy(&self.vk),
            Impl::Qwen35(enc) => enc.destroy(&self.vk),
        }
        if let Some(pipes) = self.pipes.take() {
            pipes.destroy(&self.vk);
        }
    }
}
