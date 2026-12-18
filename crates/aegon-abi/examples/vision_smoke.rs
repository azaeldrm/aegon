//! Vision checks for a phone that has text models but no vision files, so nothing large is copied:
//!
//! - `embed <vision.aegon|mmproj.gguf> <image.ppm> <out.emb> [max_tokens]`: on a computer, encode an
//!   image and save the result (about 2 MB).
//! - `splice <text model> <in.emb> <vulkan|hexagon|hybrid> <dsp_dir> <question>`: on the phone,
//!   answer a question about that image.
//! - `encoder <gemma|qwen|mmproj.gguf> <scratch dir>`: on the phone, build a full-size encoder with made-up
//!   weights, time it on the GPU and compare its output with the CPU encoder.

use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon::hybrid::{HybridBackendSession, HybridConfig, HybridSession};
use aegon_core::config::ModelArch;
use aegon_core::quant::f32_to_f16;
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::vision::{ImageEmbeds, PrefillSpan};
use aegon_core::vision_image::{RgbImage, preprocess};
use aegon_core::vision_model::{VisionArch, VisionWeights};
use aegon_core::weights::WeightSource;
use aegon_cpu::vision::VisionEncoder;
use aegon_hexagon::gemma4_dsp::{Gemma4HexagonModel, Gemma4HexagonSession};
use aegon_hexagon::qwen35_dsp::{Qwen35HexagonModel, Qwen35HexagonSession};
use aegon_vulkan::{
    Gemma4VulkanModel, Gemma4VulkanSession, Qwen35VulkanModel, Qwen35VulkanSession, VulkanVisionEncoder,
};

type Res<T> = Result<T, Box<dyn std::error::Error>>;
const MAX_CTX: usize = 1024;

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a[..] {
        ["embed", model, image, out] => embed(model, image, out, None),
        ["embed", model, image, out, max] => embed(model, image, out, Some(max.parse()?)),
        ["splice", model, emb, backend, dsp_dir, question] => splice(model, emb, backend, dsp_dir, question),
        ["encoder", family, dir] => encoder(family, Path::new(dir)),
        _ => Err("see the top of vision_smoke.rs for usage".into()),
    }
}

fn embed(model: &str, image: &str, out: &str, max_tokens: Option<usize>) -> Res<()> {
    let weights = if model.ends_with(".gguf") {
        VisionWeights::open_gguf(Path::new(model))?
    } else {
        VisionWeights::from_model(&WeightSource::open(Path::new(model))?)?.ok_or("no vision encoder")?
    };
    let file = std::fs::read(image)?;
    let (w, h, rgb) = aegon::parse_ppm(&file)?;
    let input = preprocess(&weights.cfg, &RgbImage::new(rgb, w as usize, h as usize, 0)?, max_tokens)?;
    let e = VisionEncoder::load(&weights, 12)?.encode(&input.pixels, input.width, input.height)?;
    let mut bytes = Vec::new();
    for v in [e.dim, e.grid_w, e.grid_h] {
        bytes.extend((v as u32).to_le_bytes());
    }
    bytes.extend(e.data.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(out, &bytes)?;
    println!("{out}: {}x{} tokens of width {}, {} bytes", e.grid_w, e.grid_h, e.dim, bytes.len());
    Ok(())
}

fn read_embeds(path: &str) -> Res<ImageEmbeds> {
    let bytes = std::fs::read(path)?;
    let words: Vec<[u8; 4]> = bytes.chunks_exact(4).map(|c| c.try_into().unwrap()).collect();
    let [dim, grid_w, grid_h] = [0, 1, 2].map(|i| u32::from_le_bytes(words[i]) as usize);
    Ok(ImageEmbeds { data: words[3..].iter().map(|w| f32::from_le_bytes(*w)).collect(), dim, grid_w, grid_h })
}

fn argmax(v: &[f32]) -> u32 {
    (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap_or(0) as u32
}

/// The two calls `answer` needs, shared by single sessions and `HybridSession`.
trait Chat {
    fn prefill(&mut self, spans: &[PrefillSpan<'_>]) -> Result<u32, String>;
    fn step(&mut self, token: u32) -> Result<u32, String>;
}

struct Single<S>(S);

impl<S: HybridBackendSession> Chat for Single<S> {
    fn prefill(&mut self, spans: &[PrefillSpan<'_>]) -> Result<u32, String> {
        self.0.prefill_spans(spans)?;
        Ok(argmax(self.0.logits()))
    }
    fn step(&mut self, token: u32) -> Result<u32, String> {
        self.0.forward_token(token, true)?;
        Ok(argmax(self.0.logits()))
    }
}

struct Pair<P: HybridBackendSession, D: HybridBackendSession>(HybridSession<P, D>);

impl<P: HybridBackendSession, D: HybridBackendSession> Chat for Pair<P, D> {
    fn prefill(&mut self, spans: &[PrefillSpan<'_>]) -> Result<u32, String> {
        self.0.prefill_spans(spans)?;
        Ok(argmax(self.0.logits()))
    }
    fn step(&mut self, token: u32) -> Result<u32, String> {
        self.0.forward_token(token, true)?;
        Ok(argmax(self.0.logits()))
    }
}

fn splice(model: &str, emb: &str, backend: &str, dsp: &str, question: &str) -> Res<()> {
    let image = read_embeds(emb)?;
    let w = WeightSource::open(Path::new(model))?;
    let tokenizer = w.load_tokenizer()?;
    let gemma = match w.arch() {
        ModelArch::Gemma4 => true,
        ModelArch::Qwen35 => false,
        other => return Err(format!("{other:?} has no vision support").into()),
    };
    macro_rules! session {
        ($vm:ident, $vs:ident, [$($extra:expr)?], $hm:ident, $hs:ident) => {{
            let vulkan = || -> Res<_> { Ok($vs::new(Arc::new($vm::load(w.clone(), MAX_CTX)?), MAX_CTX $(, $extra)?)?) };
            let hexagon = || -> Res<_> { Ok($hs::new(Arc::new($hm::load(w.clone(), dsp, MAX_CTX)?), MAX_CTX, 4)?) };
            let chat: Box<dyn Chat> = match backend {
                "vulkan" => Box::new(Single(vulkan()?)),
                "hexagon" => Box::new(Single(hexagon()?)),
                "hybrid" => {
                    let decode = hexagon()?;
                    Box::new(Pair(HybridSession::new(Some(vulkan()?), decode, HybridConfig::default(), None)))
                }
                other => return Err(format!("unknown backend {other}").into()),
            };
            chat
        }};
    }
    let mut chat = if gemma {
        session!(Gemma4VulkanModel, Gemma4VulkanSession, [4], Gemma4HexagonModel, Gemma4HexagonSession)
    } else {
        session!(Qwen35VulkanModel, Qwen35VulkanSession, [], Qwen35HexagonModel, Qwen35HexagonSession)
    };
    answer(chat.as_mut(), &tokenizer, gemma, &image, backend, question)
}

fn answer(chat: &mut dyn Chat, tok: &AegonTokenizer, gemma: bool, image: &ImageEmbeds, backend: &str, question: &str) -> Res<()> {
    let (before, after, stop) = if gemma {
        ("<|turn>user\n<|image>".to_string(), format!("<image|>{question}<turn|>\n<|turn>model\n"), "<turn|>")
    } else {
        (
            "<|im_start|>user\n<|vision_start|>".to_string(),
            format!("<|vision_end|>{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"),
            "<|im_end|>",
        )
    };
    let (before, after) = (tok.encode(&before, true), tok.encode(&after, false));
    let stop = tok.encode(stop, false)[0];
    let spans = [PrefillSpan::Tokens(&before), PrefillSpan::Image(image), PrefillSpan::Tokens(&after)];
    let t = Instant::now();
    let mut next = chat.prefill(&spans)?;
    let prefill_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let mut ids = Vec::new();
    while next != stop && ids.len() < 70 {
        ids.push(next);
        next = chat.step(next)?;
    }
    println!("[{backend}] {}", tok.decode(&ids).trim());
    println!(
        "[{backend}] prefill {} rows ({} image) in {prefill_ms:.0} ms, {:.1} tok/s decode",
        before.len() + after.len() + image.n_tokens(), image.n_tokens(), ids.len() as f64 / t.elapsed().as_secs_f64()
    );
    Ok(())
}

/// A vision GGUF with the real tensor shapes and repeatable random weights.
fn write_synthetic(path: &Path, gemma: bool) -> Res<()> {
    let (h, ff, layers, heads, out) = if gemma { (768, 3072, 16, 12, 1536) } else { (1024, 4096, 24, 16, 2048) };
    // (name, dims with the fastest first, half precision, scale: random in -scale..scale, or if <= 0 all equal to 1 + scale)
    let mut tensors: Vec<(String, Vec<usize>, bool, f32)> = Vec::new();
    let mut add = |n: String, d: &[usize], half: bool, s: f32| tensors.push((n, d.to_vec(), half, s));
    let unit = |inputs: usize| (3.0 / inputs as f32).sqrt(); // keeps activations near unit size
    add("v.patch_embd.weight".into(), &[16, 16, 3, h], true, unit(768));
    if gemma {
        add("v.position_embd.weight".into(), &[h, 10240, 2], false, 0.1);
        add("mm.input_projection.weight".into(), &[h, out], true, unit(h));
    } else {
        add("v.patch_embd.weight.1".into(), &[16, 16, 3, h], true, unit(768));
        add("v.patch_embd.bias".into(), &[h], false, 0.1);
        add("v.position_embd.weight".into(), &[h, 2304], false, 0.1);
        add("v.post_ln.weight".into(), &[h], false, 0.0);
        add("v.post_ln.bias".into(), &[h], false, 0.1);
        add("mm.0.weight".into(), &[4 * h, 4 * h], true, unit(4 * h));
        add("mm.0.bias".into(), &[4 * h], false, 0.1);
        add("mm.2.weight".into(), &[4 * h, out], true, unit(4 * h));
        add("mm.2.bias".into(), &[out], false, 0.1);
    }
    for i in 0..layers {
        let mut blk = |n: &str, d: &[usize], half: bool, s: f32| add(format!("v.blk.{i}.{n}"), d, half, s);
        let linears: &[(&str, usize, usize)] = if gemma {
            &[("attn_q", h, h), ("attn_k", h, h), ("attn_v", h, h), ("attn_out", h, h), ("ffn_gate", h, ff), ("ffn_up", h, ff), ("ffn_down", ff, h)]
        } else {
            &[("attn_qkv", h, 3 * h), ("attn_out", h, h), ("ffn_up", h, ff), ("ffn_down", ff, h)]
        };
        for &(n, from, to) in linears {
            blk(&format!("{n}.weight"), &[from, to], true, unit(from));
            if !gemma {
                blk(&format!("{n}.bias"), &[to], false, 0.1);
            }
        }
        for n in ["ln1", "ln2"] {
            blk(&format!("{n}.weight"), &[h], false, 0.0);
            if !gemma {
                blk(&format!("{n}.bias"), &[h], false, 0.1);
            }
        }
        if gemma {
            // Small Q/K norms: with random weights, sharper attention turns tiny rounding differences
            // into different outputs, which real weights don't do.
            for (n, d, s) in [("attn_q_norm", h / heads, -0.75), ("attn_k_norm", h / heads, -0.75), ("attn_post_norm", h, 0.0), ("ffn_post_norm", h, 0.0)] {
                blk(&format!("{n}.weight"), &[d], false, s);
            }
        }
    }

    let text = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    let mut head = Vec::new();
    head.extend(b"GGUF");
    head.extend(3u32.to_le_bytes());
    head.extend((tensors.len() as u64).to_le_bytes());
    let numbers = [
        ("embedding_length", h), ("feed_forward_length", ff), ("block_count", layers),
        ("attention.head_count", heads), ("patch_size", 16), ("projection_dim", out),
    ];
    head.extend((numbers.len() as u64 + 2).to_le_bytes());
    for (k, v) in [("general.architecture", "clip"), ("clip.projector_type", if gemma { "gemma4v" } else { "qwen3vl_merger" })] {
        text(&mut head, k);
        head.extend(8u32.to_le_bytes());
        text(&mut head, v);
    }
    for (k, v) in numbers {
        text(&mut head, &format!("clip.vision.{k}"));
        head.extend(4u32.to_le_bytes());
        head.extend((v as u32).to_le_bytes());
    }
    let size = |d: &[usize], half: bool| d.iter().product::<usize>() * if half { 2 } else { 4 };
    let mut offset = 0usize;
    for (name, dims, half, _) in &tensors {
        text(&mut head, name);
        head.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|&d| head.extend((d as u64).to_le_bytes()));
        head.extend((*half as u32).to_le_bytes()); // GGML types: 0 = F32, 1 = F16
        head.extend((offset as u64).to_le_bytes());
        offset += size(dims, *half).next_multiple_of(32);
    }
    head.resize(head.len().next_multiple_of(32), 0);

    let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path)?);
    f.write_all(&head)?;
    let mut seed = 0x9E37_79B9u32;
    for (_, dims, half, scale) in &tensors {
        for _ in 0..dims.iter().product::<usize>() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let v = if *scale <= 0.0 { 1.0 + *scale } else { (seed as f32 / u32::MAX as f32 * 2.0 - 1.0) * scale };
            if *half { f.write_all(&f32_to_f16(v).to_le_bytes())? } else { f.write_all(&v.to_le_bytes())? }
        }
        let bytes = size(dims, *half);
        f.write_all(&vec![0u8; bytes.next_multiple_of(32) - bytes])?;
    }
    f.flush()?;
    Ok(())
}

fn encoder(family: &str, dir: &Path) -> Res<()> {
    let synthetic = dir.join(format!("synthetic-{family}.gguf"));
    let weights = match family {
        "gemma" | "qwen" => {
            write_synthetic(&synthetic, family == "gemma")?;
            VisionWeights::open_gguf(&synthetic)?
        }
        file => VisionWeights::open_gguf(Path::new(file))?,
    };
    let gemma = weights.cfg.arch == VisionArch::Gemma4;
    // The size the app uses for a 4:3 photo: 266 tokens for Gemma, 475 for Qwen.
    let (w, h) = if gemma { (912, 672) } else { (800, 608) };
    let pixels: Vec<f32> = (0..3 * w * h)
        .map(|i| {
            let (c, y, x) = (i / (w * h), i / w % h, i % w);
            ((x as f32 * 0.031).sin() + (y as f32 * 0.047 + c as f32).cos()) * 0.5
        })
        .collect();
    let t = Instant::now();
    let gpu = VulkanVisionEncoder::load(&weights, None)?;
    println!("[{family}] GPU load {:.0} ms, fp16 {}, weights {} MiB", t.elapsed().as_secs_f64() * 1e3, gpu.using_f16(), gpu.weight_bytes() >> 20);
    let mut got = gpu.encode(&pixels, w, h)?;
    for run in 0..4 {
        if run > 0 {
            got = gpu.encode(&pixels, w, h)?;
        }
        let p = gpu.last_profile().ok_or("no profile")?;
        let submits: Vec<u32> = p.submit_ms.iter().map(|&ms| ms.round() as u32).collect();
        println!("[{family}] GPU run {run}: {:.0} ms for {} tokens, submits {submits:?}, {} MiB", p.total_ms, got.n_tokens(), p.peak_gpu_bytes >> 20);
    }
    drop(gpu);
    let threads = std::thread::available_parallelism()?.get() / 2;
    let cpu = VisionEncoder::load(&weights, threads)?;
    let t = Instant::now();
    let want = cpu.encode(&pixels, w, h)?;
    println!("[{family}] CPU ({threads} threads): {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let cos = |a: &[f32], b: &[f32]| {
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(&p, &q)| p as f64 * q as f64).sum::<f64>();
        dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
    };
    let worst = got.data.chunks(got.dim).zip(want.data.chunks(want.dim)).map(|(a, b)| cos(a, b)).fold(1.0, f64::min);
    let _ = std::fs::remove_file(&synthetic);
    let ok = worst > 0.999; // also false for NaN
    println!("[{family}] GPU vs CPU: worst token cosine {worst:.6} {}", if ok { "PASS" } else { "FAIL" });
    if ok { Ok(()) } else { Err("GPU and CPU encoders disagree".into()) }
}
