//! Vision encoder configuration and weights, read from an `mmproj` GGUF or from an `.aegon` file
//! that embeds one. Tensor names are the GGUF names (`v.*`, `mm.*`) in both containers.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::format::{AegonFile, DType};
use crate::gguf::{GgmlType, GgufFile};
use crate::gguf_quant::dequantize_gguf_row;
use crate::json::{JsonValue, parse_json};
use crate::quant::{bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::weights::WeightSource;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionArch {
    /// `gemma4v`: RMSNorm ViT with clamped linears, 2D RoPE and 3x3 average pooling.
    Gemma4,
    /// `qwen3vl_merger`: LayerNorm ViT with fused QKV, 2D RoPE and a 2x2 merger MLP.
    Qwen35,
}

impl VisionArch {
    fn from_projector(s: &str) -> Result<Self, String> {
        match s {
            "gemma4v" => Ok(Self::Gemma4),
            "qwen3vl_merger" => Ok(Self::Qwen35),
            other => Err(format!("unsupported vision projector '{other}'")),
        }
    }

    fn projector(self) -> &'static str {
        match self {
            Self::Gemma4 => "gemma4v",
            Self::Qwen35 => "qwen3vl_merger",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub arch: VisionArch,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    /// Patches per output token along each side (3 for Gemma 4 pooling, 2 for the Qwen merger).
    pub merge: usize,
    /// Width of the output rows, equal to the text model's hidden size.
    pub out_dim: usize,
    pub norm_eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub min_tokens: usize,
    /// Default limit on image tokens; callers may ask for a different one per image.
    pub max_tokens: usize,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Base of the encoder's 2D rotary embedding.
    pub fn rope_theta(&self) -> f32 {
        match self.arch {
            VisionArch::Gemma4 => 100.0,
            VisionArch::Qwen35 => 10000.0,
        }
    }

    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let projector = g
            .meta("clip.vision.projector_type")
            .or_else(|| g.meta("clip.projector_type"))
            .and_then(|v| v.as_str())
            .ok_or("not a vision file: missing projector type")?;
        let arch = VisionArch::from_projector(projector)?;
        let get = |k: &str| {
            g.meta(&format!("clip.vision.{k}"))
                .and_then(|v| v.as_usize())
                .ok_or_else(|| format!("vision file is missing clip.vision.{k}"))
        };
        if let Some(layers) = g.meta_bool_array("clip.vision.is_deepstack_layers") {
            if layers.contains(&true) {
                return Err("vision encoders with deepstack layers are not supported".into());
            }
        }
        let (merge, min_tokens, max_tokens) = match arch {
            VisionArch::Gemma4 => (3, 70, 280),
            VisionArch::Qwen35 => (2, 8, 1024),
        };
        let cfg = Self {
            arch,
            hidden_size: get("embedding_length")?,
            intermediate_size: get("feed_forward_length")?,
            num_layers: get("block_count")?,
            num_heads: get("attention.head_count")?,
            patch_size: get("patch_size")?,
            merge,
            out_dim: get("projection_dim")?,
            norm_eps: g
                .meta("clip.vision.attention.layer_norm_epsilon")
                .and_then(|v| v.as_f32())
                .unwrap_or(1e-6),
            // Gemma 4 takes pixels in 0..1 and maps them to -1..1 itself, which is the same as 0.5/0.5.
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            min_tokens,
            max_tokens,
        };
        cfg.check()?;
        Ok(cfg)
    }

    fn check(&self) -> Result<(), String> {
        let sizes = [
            self.hidden_size, self.intermediate_size, self.num_layers, self.num_heads,
            self.patch_size, self.merge, self.out_dim, self.min_tokens,
        ];
        if sizes.contains(&0) || self.hidden_size % self.num_heads != 0 || self.max_tokens < self.min_tokens {
            return Err(format!("invalid vision config: {self:?}"));
        }
        Ok(())
    }

    /// Value of the `"vision"` key in the `.aegon` config JSON.
    pub fn to_json(&self) -> String {
        let arr = |a: [f32; 3]| format!("[{},{},{}]", a[0], a[1], a[2]);
        format!(
            concat!(
                "{{\"projector\":\"{}\",\"hidden_size\":{},\"intermediate_size\":{},\"num_layers\":{},",
                "\"num_heads\":{},\"patch_size\":{},\"merge\":{},\"out_dim\":{},\"norm_eps\":{},",
                "\"image_mean\":{},\"image_std\":{},\"min_tokens\":{},\"max_tokens\":{}}}"
            ),
            self.arch.projector(), self.hidden_size, self.intermediate_size, self.num_layers,
            self.num_heads, self.patch_size, self.merge, self.out_dim, self.norm_eps,
            arr(self.image_mean), arr(self.image_std), self.min_tokens, self.max_tokens,
        )
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let get = |k: &str| {
            v.get(k).and_then(JsonValue::as_usize).ok_or_else(|| format!("vision config is missing '{k}'"))
        };
        let arr = |k: &str| -> Result<[f32; 3], String> {
            let a = v.get(k).and_then(JsonValue::as_arr).unwrap_or(&[]);
            let f: Vec<f32> = a.iter().filter_map(JsonValue::as_f64).map(|x| x as f32).collect();
            f.try_into().map_err(|_| format!("vision config is missing '{k}'"))
        };
        let cfg = Self {
            arch: VisionArch::from_projector(
                v.get("projector").and_then(JsonValue::as_str).ok_or("vision config is missing 'projector'")?,
            )?,
            hidden_size: get("hidden_size")?,
            intermediate_size: get("intermediate_size")?,
            num_layers: get("num_layers")?,
            num_heads: get("num_heads")?,
            patch_size: get("patch_size")?,
            merge: get("merge")?,
            out_dim: get("out_dim")?,
            norm_eps: v.get("norm_eps").and_then(JsonValue::as_f64).ok_or("vision config is missing 'norm_eps'")? as f32,
            image_mean: arr("image_mean")?,
            image_std: arr("image_std")?,
            min_tokens: get("min_tokens")?,
            max_tokens: get("max_tokens")?,
        };
        cfg.check()?;
        Ok(cfg)
    }
}

/// Image encoder tensors; audio ones are left out.
fn is_encoder_tensor(name: &str) -> bool {
    name.starts_with("v.") || (name.starts_with("mm.") && !name.starts_with("mm.a."))
}

#[derive(Clone)]
enum Source {
    /// The file, and its BF16 encoder tensors converted to F16 (Google ships them as BF16; the engines read F16).
    Gguf(Arc<GgufFile>, Arc<HashMap<String, Vec<u8>>>),
    Aegon(Arc<AegonFile>),
}

/// Vision encoder weights, memory-mapped from either container.
#[derive(Clone)]
pub struct VisionWeights {
    pub cfg: VisionConfig,
    source: Source,
}

impl VisionWeights {
    /// Open an `mmproj` GGUF.
    pub fn open_gguf(path: &Path) -> Result<Self, String> {
        let g = GgufFile::open(path)?;
        let cfg = VisionConfig::from_gguf(&g)?;
        let mut halves = HashMap::new();
        for t in g.tensors.iter().filter(|t| t.ggml_type == GgmlType::BF16 && is_encoder_tensor(&t.name)) {
            let half = g.tensor(&t.name)?.1.chunks_exact(2);
            let half = half.flat_map(|c| f32_to_f16(bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).to_le_bytes());
            halves.insert(t.name.clone(), half.collect());
        }
        Ok(Self { cfg, source: Source::Gguf(Arc::new(g), Arc::new(halves)) })
    }

    /// The encoder embedded in a loaded model, or `None` when the model is text-only.
    pub fn from_model(weights: &WeightSource) -> Result<Option<Self>, String> {
        let WeightSource::Aegon(f) = weights else { return Ok(None) };
        let root = parse_json(f.config_bytes())?;
        match root.get("vision") {
            None => Ok(None),
            Some(v) => Ok(Some(Self { cfg: VisionConfig::from_json(v)?, source: Source::Aegon(Arc::clone(f)) })),
        }
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        match &self.source {
            Source::Gguf(g, _) => g.has_tensor(name),
            Source::Aegon(f) => f.has_tensor(name),
        }
    }

    /// Dimensions with the fastest-varying one first (GGUF order) in both containers.
    pub fn dims(&self, name: &str) -> Result<Vec<usize>, String> {
        Ok(match &self.source {
            Source::Gguf(g, _) => g.tensor(name)?.0.dims.iter().map(|&d| d as usize).collect(),
            Source::Aegon(f) => {
                let e = f.tensor(name)?.0;
                e.shape[..e.ndim as usize].iter().map(|&d| d as usize).collect()
            }
        })
    }

    /// Raw little-endian bytes and whether they are F16 (`true`) or F32 (`false`).
    pub fn raw(&self, name: &str) -> Result<(&[u8], bool), String> {
        match &self.source {
            Source::Gguf(g, halves) => {
                let (info, bytes) = g.tensor(name)?;
                if let Some(half) = halves.get(name) {
                    return Ok((half, true));
                }
                match info.ggml_type {
                    GgmlType::F16 => Ok((bytes, true)),
                    GgmlType::F32 => Ok((bytes, false)),
                    other => Err(format!("vision tensor '{name}' has unsupported type {other:?}")),
                }
            }
            Source::Aegon(f) => {
                let (e, bytes) = f.tensor(name)?;
                match e.dtype {
                    DType::F16 => Ok((bytes, true)),
                    DType::F32 => Ok((bytes, false)),
                    other => Err(format!("vision tensor '{name}' has unsupported type {other:?}")),
                }
            }
        }
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        if let Source::Gguf(g, _) = &self.source {
            let (info, bytes) = g.tensor(name)?;
            let mut out = vec![0.0; info.dims.iter().product::<u64>() as usize];
            dequantize_gguf_row(info.ggml_type, bytes, &mut out)?;
            return Ok(out);
        }
        let (bytes, half) = self.raw(name)?;
        Ok(if half {
            bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
        } else {
            bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        })
    }

    /// `(input_min, input_max, output_min, output_max)` of a Gemma 4 clamped linear, given its
    /// name without `.weight`. Missing values mean no limit.
    pub fn clamp(&self, layer: &str) -> Result<[f32; 4], String> {
        let mut out = [f32::MIN, f32::MAX, f32::MIN, f32::MAX];
        for (slot, key) in out.iter_mut().zip(["input_min", "input_max", "output_min", "output_max"]) {
            let name = format!("{layer}.{key}");
            if self.has_tensor(&name) {
                *slot = *self.tensor_f32(&name)?.first().ok_or_else(|| format!("empty tensor '{name}'"))?;
            }
        }
        Ok(out)
    }

    /// Every encoder tensor, in file order (audio tensors are left out).
    pub fn tensor_names(&self) -> Vec<String> {
        let all: Vec<&str> = match &self.source {
            Source::Gguf(g, _) => g.tensors.iter().map(|t| t.name.as_str()).collect(),
            Source::Aegon(f) => f.tensors.iter().map(|t| t.name.as_str()).collect(),
        };
        all.into_iter()
            .filter(|n| is_encoder_tensor(n))
            .map(str::to_string)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> VisionConfig {
        VisionConfig {
            arch: VisionArch::Qwen35, hidden_size: 1024, intermediate_size: 4096, num_layers: 24, num_heads: 16,
            patch_size: 16, merge: 2, out_dim: 2048, norm_eps: 1e-6, image_mean: [0.5; 3], image_std: [0.5; 3],
            min_tokens: 8, max_tokens: 1024,
        }
    }

    #[test]
    fn config_json_round_trips() {
        for arch in [VisionArch::Gemma4, VisionArch::Qwen35] {
            let cfg = VisionConfig { arch, ..config() };
            assert_eq!(VisionConfig::from_json(&parse_json(cfg.to_json().as_bytes()).unwrap()).unwrap(), cfg);
        }
    }

    #[test]
    fn bad_configs_are_rejected() {
        let bad = VisionConfig { num_heads: 0, ..config() };
        assert!(VisionConfig::from_json(&parse_json(bad.to_json().as_bytes()).unwrap()).is_err());
        assert!(VisionConfig::from_json(&parse_json(b"{\"projector\":\"llava\"}").unwrap()).is_err());
    }

    /// Needs the real files: set AEGON_VISION_MODELS to the folder with the `*-mmproj-F16.gguf` files.
    #[test]
    #[ignore]
    fn real_files_open() {
        let dir = std::path::PathBuf::from(std::env::var("AEGON_VISION_MODELS").expect("AEGON_VISION_MODELS"));
        for (name, hidden, layers, out, count) in [
            ("gemma-4-E2B", 768, 16, 1536, 659), ("gemma-4-E4B", 768, 16, 2560, 659),
            ("Qwen3.5-2B", 1024, 24, 2048, 298), ("Qwen3.5-4B", 1024, 24, 2560, 298),
        ] {
            let w = VisionWeights::open_gguf(&dir.join(format!("{name}-mmproj-F16.gguf"))).unwrap();
            assert_eq!((w.cfg.hidden_size, w.cfg.num_layers, w.cfg.out_dim), (hidden, layers, out), "{name}");
            let names = w.tensor_names();
            assert_eq!(names.len(), count, "{name}");
            for n in &names {
                assert!(w.raw(n).is_ok(), "{name} {n}");
            }
            if w.cfg.arch == VisionArch::Gemma4 {
                let c = w.clamp("v.blk.0.attn_q").unwrap();
                assert!(c[0] < c[1] && c[2] < c[3] && c[1] < 1e6, "{c:?}");
            }
        }
    }
}
