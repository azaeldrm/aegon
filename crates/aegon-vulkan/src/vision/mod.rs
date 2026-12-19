//! Vulkan compute vision encoders for Gemma 4 (`gemma4v`) and Qwen3.5 (`qwen3vl_merger`).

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

/// Timing and GPU memory summary of a single `encode` or `encode_with_taps` call.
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

/// Vulkan compute vision encoder sharing a [`VkContext`] with the text model or creating its own.
///
/// Transient activation workspaces are reused across calls to avoid repeated `vkAllocateMemory`
/// stalls and can be freed explicitly via [`Self::release_workspace`] or automatically on [`Drop`].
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
    /// Load vision weights onto `vk`, or create a standalone [`VkContext`] when `vk` is `None`.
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

    /// Whether the active GEMM pipeline uses native FP16 arithmetic.
    pub fn using_f16(&self) -> bool {
        self.pipes.as_ref().is_some_and(VisionPipelines::using_f16)
    }

    /// Persistent GPU memory held by weights (bytes).
    pub fn weight_bytes(&self) -> usize {
        match &self.inner {
            Impl::Gemma4(e) => e.weight_bytes(),
            Impl::Qwen35(e) => e.weight_bytes(),
        }
    }

    /// High-water GPU memory observed across `load` and all `encode` calls (weights + workspace).
    pub fn peak_gpu_bytes(&self) -> usize {
        self.peak_gpu_bytes.load(Ordering::Relaxed)
    }

    /// Timing and memory profile of the most recent `encode` / `encode_with_taps` call.
    pub fn last_profile(&self) -> Option<VisionEncodeProfile> {
        self.last_profile.lock().ok().and_then(|g| g.clone())
    }

    /// Release transient activation workspace buffers while keeping weights loaded.
    pub fn release_workspace(&self) {
        if let Ok(mut guard) = self.workspace.lock() {
            if let Some(ws) = guard.take() {
                ws.destroy(&self.vk);
            }
        }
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
