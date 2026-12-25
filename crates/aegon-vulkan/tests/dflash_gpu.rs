use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
use aegon_core::dflash::{DFlashLoader, DFlashVariant};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenSink};
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::handoff::{HandoffState, KvStateHandoff, LayerState};
use aegon_core::mtp::verify_draft_ids_eos;
use aegon_core::mtp_weights::{SafetensorDtype, SafetensorsFile};
use aegon_core::quant::{q4_row_stride_bytes, quantize_row_packed_q4_g32};
use aegon_core::tokenizer::{AegonTokenizer, PreTokenizer};
use aegon_core::weights::WeightSource;
use aegon_cpu::dflash::{DFlashCpuDrafter, DFlashQuantFormat};
use aegon_cpu::dspark::DSparkTargetHead;
use aegon_vulkan::{
    DFlashGpuQuant, DFlashTargetGpu, DFlashVulkanDrafter, Qwen4MoeVulkanModel,
    Qwen4MoeVulkanSession, Qwen35VulkanModel, Qwen35VulkanSession,
};

struct HostVecSink {
    aux_dim: usize,
    rows: Vec<f32>,
}

impl AuxHiddenSink for HostVecSink {
    fn on_aux_chunk(
        &mut self,
        start_pos: usize,
        count: usize,
        chunk: AuxHiddenChunk<'_>,
    ) -> Result<(), String> {
        let cur = self.rows.len() / self.aux_dim;
        if start_pos != cur {
            return Err(format!("HostVecSink start_pos {start_pos} != cur {cur}"));
        }
        match chunk {
            AuxHiddenChunk::HostF32(sl) => {
                if sl.len() != count * self.aux_dim {
                    return Err(format!(
                        "HostVecSink len {} != {} * {}",
                        sl.len(),
                        count,
                        self.aux_dim
                    ));
                }
                self.rows.extend_from_slice(sl);
                Ok(())
            }
            AuxHiddenChunk::DeviceBuffer { .. } => {
                Err("HostVecSink does not accept DeviceBuffer".into())
            }
        }
    }
}

fn write_safetensors_typed(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut header = String::from("{");
    let mut data = Vec::<u8>::new();
    for (i, &(name, dtype, shape, raw)) in tensors.iter().enumerate() {
        let start = data.len();
        data.extend_from_slice(raw);
        let end = data.len();
        if i > 0 {
            header.push(',');
        }
        let shape_s = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    header.push('}');
    let hb = header.as_bytes();
    let mut out = Vec::with_capacity(8 + hb.len() + data.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(hb);
    out.extend_from_slice(&data);
    std::fs::write(path, out).expect("write safetensors");
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn argmax_slice(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i as u32
}

fn next_f(s: &mut u64, scale: f32) -> f32 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * scale
}

fn mk_f32_vec(s: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| next_f(s, scale)).collect()
}

fn mk_bf16_bytes(s: &mut u64, n: usize, scale: f32) -> Vec<u8> {
    (0..n)
        .flat_map(|_| ((next_f(s, scale).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn mk_q4_row_packed_bytes(s: &mut u64, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    let stride = q4_row_stride_bytes(cols);
    let mut out = vec![0u8; rows * stride];
    let mut row_f32 = vec![0.0f32; cols];
    for r in 0..rows {
        for x in &mut row_f32 {
            *x = next_f(s, scale);
        }
        quantize_row_packed_q4_g32(&row_f32, &mut out[r * stride..(r + 1) * stride]);
    }
    out
}

fn ones_bytes(n: usize) -> Vec<u8> {
    (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
}

fn write_synth_target_aegon(
    path: &Path,
    hs: usize,
    inter: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    vocab: usize,
    conv_k: usize,
    seed: &mut u64,
) -> Qwen35Config {
    let layer_kinds = vec![
        DenseLayerKind::ShortConv,
        DenseLayerKind::FullAttn,
        DenseLayerKind::ShortConv,
        DenseLayerKind::FullAttn,
    ];
    let target_cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: inter,
        num_hidden_layers: layer_kinds.len(),
        num_attention_heads: nh,
        num_key_value_heads: nkv,
        head_dim: hd,
        rotary_dim: hd,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        full_attention_interval: 1,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_v_heads: 0,
        ssm_num_k_heads: 0,
        ssm_inner_size: 0,
        eos_token_ids: vec![0],
        mrope_sections: [0, 0, 0],
        tie_word_embeddings: true,
        gated_attention: false,
        qk_norm: true,
        attention_scale: 1.0 / (hd as f32).sqrt(),
        moe: None,
        conv_mix: Some(ConvMixConfig {
            layer_kinds: layer_kinds.clone(),
            conv_kernel: conv_k,
            sandwich_norm: false,
            head_gate: false,
            sliding_window: 0,
            sliding_rope_theta: 0.0,
        }),
    };
    let dummy_tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: HashMap::new(),
        special_tokens: Vec::new(),
        byte_tokens: [0; 256],
        bos_id: 1,
        eos_id: 0,
        is_gpt2_byte_bpe: false,
        add_bos_default: false,
        pre_tokenizer: PreTokenizer::ByteLevelCl100kBase,
    };

    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let mut wr = AegonWriter::create(
        path,
        ArchId::GqaDense,
        &target_cfg.to_json_bytes(),
        &dummy_tok.to_bytes(),
    )
    .unwrap();
    wr.add_tensor(
        "token_embd.weight",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        &mk_q4_row_packed_bytes(seed, vocab, hs, 0.4),
    )
    .unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones_bytes(hs))
        .unwrap();
    for (l, &k) in layer_kinds.iter().enumerate() {
        wr.add_tensor(&format!("blk.{l}.attn_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.post_attention_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
        if k == DenseLayerKind::ShortConv {
            wr.add_tensor(&format!("blk.{l}.shortconv.in_proj.weight"), DType::BF16, &[(3 * hs) as u64, hs as u64], &mk_bf16_bytes(seed, 3 * hs * hs, 0.25)).unwrap();
            wr.add_tensor(&format!("blk.{l}.shortconv.out_proj.weight"), DType::BF16, &[hs as u64, hs as u64], &mk_bf16_bytes(seed, hs * hs, 0.25)).unwrap();
            wr.add_tensor(&format!("blk.{l}.shortconv.conv.weight"), DType::F32, &[hs as u64, conv_k as u64], &f32_bytes(&mk_f32_vec(seed, hs * conv_k, 0.25))).unwrap();
        } else {
            wr.add_tensor(&format!("blk.{l}.attn_q.weight"), DType::BF16, &[q_dim as u64, hs as u64], &mk_bf16_bytes(seed, q_dim * hs, 0.25)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k.weight"), DType::BF16, &[kv_dim as u64, hs as u64], &mk_bf16_bytes(seed, kv_dim * hs, 0.25)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_v.weight"), DType::BF16, &[kv_dim as u64, hs as u64], &mk_bf16_bytes(seed, kv_dim * hs, 0.25)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_output.weight"), DType::BF16, &[hs as u64, q_dim as u64], &mk_bf16_bytes(seed, hs * q_dim, 0.25)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_q_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
        }
        wr.add_tensor(&format!("blk.{l}.ffn_gate.weight"), DType::BF16, &[inter as u64, hs as u64], &mk_bf16_bytes(seed, inter * hs, 0.25)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_up.weight"), DType::BF16, &[inter as u64, hs as u64], &mk_bf16_bytes(seed, inter * hs, 0.25)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_down.weight"), DType::BF16, &[hs as u64, inter as u64], &mk_bf16_bytes(seed, hs * inter, 0.25)).unwrap();
    }
    wr.finish().unwrap();
    target_cfg
}

struct SynthDFlashSpec {
    variant: DFlashVariant,
    hs: usize,
    inter: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    vocab: usize,
    draft_vocab: usize,
    block_size: usize,
    sliding_window: Option<usize>,
    block_causal: bool,
    with_draft_lm_head: bool,
    n_layers: usize,
    tap_layers: Vec<usize>,
    sel_rank: usize,
    sel_top_k: usize,
}

fn write_synth_dflash_dir(dir: &Path, spec: &SynthDFlashSpec, seed: &mut u64) {
    std::fs::create_dir_all(dir).unwrap();
    let is_v2 = spec.variant.is_v2();
    let tap_s = spec
        .tap_layers
        .iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let sw_json = match spec.sliding_window {
        Some(w) => format!(",\"use_sliding_window\":true,\"sliding_window\":{w}"),
        None => String::new(),
    };
    let cfg_json = match spec.variant {
        DFlashVariant::Lfm3DFlash2 => format!(
            "{{\"architectures\":[\"DFlash2DraftLfm3\"],\"model_type\":\"lfm3_dflash2_draft\",\"hidden_size\":{},\"intermediate_size\":{},\"num_hidden_layers\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},\"vocab_size\":{},\"norm_eps\":1e-5,\"rope_theta\":10000.0,\"rope_is_neox_style\":false,\"block_size\":{},\"mask_token_id\":{},\"target_layer_ids\":[{tap_s}],\"num_target_layers\":4,\"conv_kernel_size\":2,\"conv_group_size\":16,\"selector_rank\":{},\"selector_top_k\":{},\"is_causal\":{}{sw_json}}}",
            spec.hs, spec.inter, spec.n_layers, spec.nh, spec.nkv, spec.hd, spec.vocab,
            spec.block_size, spec.vocab - 1, spec.sel_rank, spec.sel_top_k, spec.block_causal
        ),
        DFlashVariant::RadixArkDFlash2 => format!(
            "{{\"architectures\":[\"DFlash2DraftModel\"],\"hidden_size\":{},\"intermediate_size\":{},\"num_hidden_layers\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},\"vocab_size\":{},\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,\"rope_is_neox_style\":true,\"is_causal\":{},\"dflash_config\":{{\"block_size\":{},\"mask_token_id\":{},\"target_layer_ids\":[{tap_s}],\"num_target_layers\":4,\"conv_kernel_size\":2,\"conv_group_size\":16,\"selector_rank\":{},\"selector_top_k\":{}}}{sw_json}}}",
            spec.hs, spec.inter, spec.n_layers, spec.nh, spec.nkv, spec.hd, spec.vocab,
            spec.block_causal, spec.block_size, spec.vocab - 1, spec.sel_rank, spec.sel_top_k
        ),
        DFlashVariant::SpeculatorsDFlash2 => format!(
            "{{\"architectures\":[\"DFlash2DraftModel\"],\"speculators_model_type\":\"dflash2\",\"block_size\":{},\"mask_token_id\":{},\"aux_hidden_state_layer_ids\":[{tap_s}],\"conv_kernel_size\":2,\"conv_group_size\":16,\"selector_rank\":{},\"selector_top_k\":{},\"sliding_window_non_causal\":{},\"transformer_layer_config\":{{\"hidden_size\":{},\"intermediate_size\":{},\"num_hidden_layers\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},\"vocab_size\":{},\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0{sw_json}}}}}",
            spec.block_size, spec.vocab - 1, spec.sel_rank, spec.sel_top_k, !spec.block_causal,
            spec.hs, spec.inter, spec.n_layers, spec.nh, spec.nkv, spec.hd, spec.vocab
        ),
        DFlashVariant::SpeculatorsDFlashV1 => format!(
            "{{\"architectures\":[\"DFlashDraftModel\"],\"speculators_model_type\":\"dflash\",\"block_size\":{},\"mask_token_id\":{},\"aux_hidden_state_layer_ids\":[{tap_s}],\"draft_vocab_size\":{},\"is_causal\":{},\"transformer_layer_config\":{{\"hidden_size\":{},\"intermediate_size\":{},\"num_hidden_layers\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},\"vocab_size\":{},\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0{sw_json}}}}}",
            spec.block_size, spec.vocab - 1, spec.draft_vocab, spec.block_causal,
            spec.hs, spec.inter, spec.n_layers, spec.nh, spec.nkv, spec.hd, spec.vocab
        ),
    };
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();

    let hs = spec.hs;
    let aux_dim = spec.tap_layers.len() * hs;
    let q_dim = spec.nh * spec.hd;
    let kv_dim = spec.nkv * spec.hd;
    let inter = spec.inter;
    let conv_rows = 4 * (hs / 16);
    let (op_name, qn_name, kn_name, g_name, u_name, d_name) =
        if spec.variant == DFlashVariant::Lfm3DFlash2 {
            ("out_proj", "q_layernorm", "k_layernorm", "w1", "w3", "w2")
        } else {
            ("o_proj", "q_norm", "k_norm", "gate_proj", "up_proj", "down_proj")
        };

    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    owned.push((
        "fc.weight".into(),
        "F32",
        vec![hs, aux_dim],
        f32_bytes(&mk_f32_vec(seed, hs * aux_dim, 0.2)),
    ));
    owned.push((
        "hidden_norm.weight".into(),
        "F32",
        vec![hs],
        f32_bytes(&(0..hs).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect::<Vec<_>>()),
    ));
    owned.push((
        "norm.weight".into(),
        "F32",
        vec![hs],
        f32_bytes(&(0..hs).map(|i| 0.85 + (i % 4) as f32 * 0.05).collect::<Vec<_>>()),
    ));

    for l in 0..spec.n_layers {
        owned.push((format!("layers.{l}.input_layernorm.weight"), "F32", vec![hs], f32_bytes(&vec![1.0; hs])));
        owned.push((format!("layers.{l}.post_attention_layernorm.weight"), "F32", vec![hs], f32_bytes(&vec![1.0; hs])));
        owned.push((format!("layers.{l}.self_attn.q_proj.weight"), "F32", vec![q_dim, hs], f32_bytes(&mk_f32_vec(seed, q_dim * hs, 0.2))));
        owned.push((format!("layers.{l}.self_attn.k_proj.weight"), "F32", vec![kv_dim, hs], f32_bytes(&mk_f32_vec(seed, kv_dim * hs, 0.2))));
        owned.push((format!("layers.{l}.self_attn.v_proj.weight"), "F32", vec![kv_dim, hs], f32_bytes(&mk_f32_vec(seed, kv_dim * hs, 0.2))));
        owned.push((format!("layers.{l}.self_attn.{op_name}.weight"), "F32", vec![hs, q_dim], f32_bytes(&mk_f32_vec(seed, hs * q_dim, 0.2))));
        owned.push((format!("layers.{l}.self_attn.{qn_name}.weight"), "F32", vec![spec.hd], f32_bytes(&(0..spec.hd).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect::<Vec<_>>())));
        owned.push((format!("layers.{l}.self_attn.{kn_name}.weight"), "F32", vec![spec.hd], f32_bytes(&(0..spec.hd).map(|i| 0.75 + (i % 6) as f32 * 0.06).collect::<Vec<_>>())));
        owned.push((format!("layers.{l}.mlp.{g_name}.weight"), "F32", vec![inter, hs], f32_bytes(&mk_f32_vec(seed, inter * hs, 0.2))));
        owned.push((format!("layers.{l}.mlp.{u_name}.weight"), "F32", vec![inter, hs], f32_bytes(&mk_f32_vec(seed, inter * hs, 0.2))));
        owned.push((format!("layers.{l}.mlp.{d_name}.weight"), "F32", vec![hs, inter], f32_bytes(&mk_f32_vec(seed, hs * inter, 0.2))));
        if is_v2 {
            let mut bk_a = mk_f32_vec(seed, 4 * hs, 0.15);
            let mut bk_m = mk_f32_vec(seed, 4 * hs, 0.15);
            for i in 0..hs {
                bk_a[i] += 1.0;
                bk_a[2 * hs + i] += 1.0;
                bk_m[i] += 1.0;
                bk_m[2 * hs + i] += 1.0;
            }
            owned.push((format!("layers.{l}.attention_conv.base_kernel"), "F32", vec![2, 2, hs], f32_bytes(&bk_a)));
            owned.push((format!("layers.{l}.attention_conv.kernel_projection.weight"), "F32", vec![conv_rows, hs], f32_bytes(&mk_f32_vec(seed, conv_rows * hs, 0.15))));
            owned.push((format!("layers.{l}.mlp_conv.base_kernel"), "F32", vec![2, 2, hs], f32_bytes(&bk_m)));
            owned.push((format!("layers.{l}.mlp_conv.kernel_projection.weight"), "F32", vec![conv_rows, hs], f32_bytes(&mk_f32_vec(seed, conv_rows * hs, 0.15))));
        }
    }

    if is_v2 {
        owned.push((
            "candidate_selector.hidden_projection.weight".into(),
            "F32",
            vec![spec.sel_rank, hs],
            f32_bytes(&mk_f32_vec(seed, spec.sel_rank * hs, 0.25)),
        ));
        owned.push((
            "candidate_selector.predecessor_codebook".into(),
            "F32",
            vec![spec.vocab, spec.sel_rank],
            f32_bytes(&mk_f32_vec(seed, spec.vocab * spec.sel_rank, 0.35)),
        ));
        owned.push((
            "candidate_selector.successor_codebook".into(),
            "F32",
            vec![spec.draft_vocab, spec.sel_rank],
            f32_bytes(&mk_f32_vec(seed, spec.draft_vocab * spec.sel_rank, 0.35)),
        ));
    }
    if spec.draft_vocab < spec.vocab {
        let mut d2t_deltas = Vec::with_capacity(spec.draft_vocab);
        for d in 0..spec.draft_vocab {
            let tid = (d * 2 + 1) % spec.vocab;
            d2t_deltas.push(tid as i32 - d as i32);
        }
        owned.push(("d2t".into(), "I32", vec![spec.draft_vocab], i32_bytes(&d2t_deltas)));
    }
    if spec.with_draft_lm_head {
        owned.push((
            "lm_head.weight".into(),
            "F32",
            vec![spec.draft_vocab, hs],
            f32_bytes(&mk_f32_vec(seed, spec.draft_vocab * hs, 0.3)),
        ));
    }

    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
        .collect();
    write_safetensors_typed(&dir.join("model.safetensors"), &refs);
}

#[test]
fn synthetic_dflash_all_variants_vs_cpu() {
    let tmp_root =
        std::env::temp_dir().join(format!("aegon_vk_dflash_variants_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_root);
    std::fs::create_dir_all(&tmp_root).unwrap();

    let (hs, inter, vocab) = (128usize, 256usize, 128usize);
    let mut seed = 0xDF1A_5490u64;
    let target_path = tmp_root.join("target.aegon");
    write_synth_target_aegon(&target_path, hs, inter, 2, 2, 64, vocab, 3, &mut seed);

    let ws_target = WeightSource::open(&target_path).expect("open target");
    let model = Arc::new(Qwen35VulkanModel::load(ws_target, 512).expect("load vk target"));

    let cases: [(&str, SynthDFlashSpec, usize, usize); 5] = [
        (
            "lfm3_bidir_hd64_b16",
            SynthDFlashSpec {
                variant: DFlashVariant::Lfm3DFlash2,
                hs,
                inter,
                nh: 2,
                nkv: 2,
                hd: 64,
                vocab,
                draft_vocab: vocab,
                block_size: 16,
                sliding_window: None,
                block_causal: false,
                with_draft_lm_head: false,
                n_layers: 2,
                tap_layers: vec![0, 2, 3],
                sel_rank: 64,
                sel_top_k: 16,
            },
            45,
            5,
        ),
        (
            "radixark_causal_hd128_sw32",
            SynthDFlashSpec {
                variant: DFlashVariant::RadixArkDFlash2,
                hs,
                inter,
                nh: 4,
                nkv: 1,
                hd: 128,
                vocab,
                draft_vocab: vocab,
                block_size: 8,
                sliding_window: Some(32),
                block_causal: true,
                with_draft_lm_head: false,
                n_layers: 2,
                tap_layers: vec![0, 1, 3],
                sel_rank: 64,
                sel_top_k: 16,
            },
            50,
            4,
        ),
        (
            "redhatai_bidir_hd256_sw32",
            SynthDFlashSpec {
                variant: DFlashVariant::SpeculatorsDFlash2,
                hs,
                inter,
                nh: 4,
                nkv: 1,
                hd: 256,
                vocab,
                draft_vocab: vocab,
                block_size: 8,
                sliding_window: Some(32),
                block_causal: false,
                with_draft_lm_head: false,
                n_layers: 2,
                tap_layers: vec![0, 2, 3],
                sel_rank: 64,
                sel_top_k: 16,
            },
            50,
            7,
        ),
        (
            "v1_reduced_bundled_head",
            SynthDFlashSpec {
                variant: DFlashVariant::SpeculatorsDFlashV1,
                hs,
                inter,
                nh: 2,
                nkv: 1,
                hd: 64,
                vocab,
                draft_vocab: 64,
                block_size: 8,
                sliding_window: None,
                block_causal: true,
                with_draft_lm_head: true,
                n_layers: 2,
                tap_layers: vec![1, 3],
                sel_rank: 0,
                sel_top_k: 1,
            },
            30,
            5,
        ),
        (
            "v1_reduced_sliced_target_head",
            SynthDFlashSpec {
                variant: DFlashVariant::SpeculatorsDFlashV1,
                hs,
                inter,
                nh: 2,
                nkv: 1,
                hd: 64,
                vocab,
                draft_vocab: 64,
                block_size: 8,
                sliding_window: Some(24),
                block_causal: false,
                with_draft_lm_head: false,
                n_layers: 2,
                tap_layers: vec![0, 3],
                sel_rank: 0,
                sel_top_k: 1,
            },
            40,
            6,
        ),
    ];

    for (label, spec, p_ctx, k_partial) in &cases {
        let ddir = tmp_root.join(label);
        write_synth_dflash_dir(&ddir, spec, &mut seed);
        let aux_dim = spec.tap_layers.len() * spec.hs;
        let aux_rows = mk_f32_vec(&mut seed, p_ctx * aux_dim, 0.5);

        for (gpu_q, cpu_q) in [
            (DFlashGpuQuant::Q8G32, DFlashQuantFormat::Q8G32),
            (DFlashGpuQuant::Q4G32, DFlashQuantFormat::Q4G32),
        ] {
            let loader = DFlashLoader::open(&ddir).expect("open dflash loader");
            let mut gpu = DFlashVulkanDrafter::from_loader(
                &loader,
                DFlashTargetGpu::from_qwen35(Arc::clone(&model)),
                gpu_q,
                512,
                2,
            )
            .expect("load gpu drafter");
            assert_eq!(gpu.kv_allocated_bytes(), 0, "{label}: KV must allocate lazily");
            assert!(gpu.max_slab_bytes() <= 112 * 1024 * 1024);
            if spec.variant.is_v2() {
                assert!(gpu.host_selector_bytes() > 0);
            }

            let ws_cpu = WeightSource::open(&target_path).unwrap();
            let mut cpu = DFlashCpuDrafter::from_loader(
                &loader,
                DSparkTargetHead::from_weight_source(ws_cpu),
                cpu_q,
                512,
                2,
            )
            .expect("load cpu drafter");

            gpu.ingest_aux_host(0, *p_ctx, &aux_rows).unwrap();
            cpu.ingest_aux_context(0, *p_ctx, &aux_rows).unwrap();
            assert_eq!(gpu.ctx_len(), *p_ctx);
            assert!(gpu.kv_allocated_bytes() > 0);

            let det_gpu = gpu.draft_detailed(17, *k_partial).unwrap();
            let det_cpu = cpu.draft_detailed(17, *k_partial).unwrap();
            assert_eq!(det_gpu.tokens.len(), *k_partial);
            assert_eq!(det_cpu.tokens.len(), *k_partial);
            assert_eq!(det_gpu.hidden.len(), det_cpu.hidden.len());

            let h_cos = cosine_sim(&det_gpu.hidden, &det_cpu.hidden);
            let max_u_err = det_gpu
                .top_logits
                .iter()
                .zip(det_cpu.top_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_m_err = det_gpu
                .top_mass
                .iter()
                .zip(det_cpu.top_mass.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[synth {label} {}] h_cos={h_cos:.6} max_u_err={max_u_err:.5} max_m_err={max_m_err:.5} gpu_toks={:?} cpu_toks={:?}",
                gpu_q.as_str(),
                det_gpu.tokens,
                det_cpu.tokens
            );
            assert!(
                h_cos > 0.997,
                "{label} ({}): hidden cosine {h_cos} too low",
                gpu_q.as_str()
            );
            assert!(
                max_m_err < 0.05,
                "{label} ({}): mass err {max_m_err} too high",
                gpu_q.as_str()
            );

            let mut fast_toks = Vec::new();
            let mut fast_conf = Vec::new();
            gpu.draft(17, *k_partial, &mut fast_toks, &mut fast_conf).unwrap();
            assert_eq!(
                fast_toks, det_gpu.tokens,
                "{label} ({}): fast draft != detailed draft",
                gpu_q.as_str()
            );
            for (&a, &b) in fast_conf.iter().zip(det_gpu.conf_probs.iter()) {
                assert!((a - b).abs() < 1e-5, "{label}: conf mismatch {a} vs {b}");
            }

            let mut prof_toks = Vec::new();
            let mut prof_conf = Vec::new();
            let timing = gpu
                .draft_profiled(17, *k_partial, &mut prof_toks, &mut prof_conf)
                .unwrap();
            assert_eq!(prof_toks, det_gpu.tokens);
            assert!(timing.total_ms >= 0.0);
        }
    }

    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn synthetic_dflash_device_ingest_lifecycle_splitk_and_ring_kv() {
    let tmp_root =
        std::env::temp_dir().join(format!("aegon_vk_dflash_lifecycle_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_root);
    std::fs::create_dir_all(&tmp_root).unwrap();

    let (hs, inter, vocab) = (128usize, 256usize, 128usize);
    let mut seed = 0xDF1A_5577u64;
    let target_path = tmp_root.join("target.aegon");
    write_synth_target_aegon(&target_path, hs, inter, 2, 2, 64, vocab, 3, &mut seed);

    let tap_layers = vec![0usize, 2, 3];
    let aux_dim = tap_layers.len() * hs;
    let lfm_dir = tmp_root.join("lfm3_dflash2");
    write_synth_dflash_dir(
        &lfm_dir,
        &SynthDFlashSpec {
            variant: DFlashVariant::Lfm3DFlash2,
            hs,
            inter,
            nh: 2,
            nkv: 2,
            hd: 64,
            vocab,
            draft_vocab: vocab,
            block_size: 16,
            sliding_window: None,
            block_causal: false,
            with_draft_lm_head: false,
            n_layers: 2,
            tap_layers: tap_layers.clone(),
            sel_rank: 64,
            sel_top_k: 16,
        },
        &mut seed,
    );

    let ws = WeightSource::open(&target_path).unwrap();
    let model = Arc::new(Qwen35VulkanModel::load(ws, 512).unwrap());

    let prompt: Vec<u32> = (0..75).map(|i| ((i * 7 + 3) % (vocab - 1) + 1) as u32).collect();
    let verify_toks: Vec<u32> = vec![5, 9, 13, 17, 21, 25, 29, 33];

    let mut sess_host = Qwen35VulkanSession::new(Arc::clone(&model), 512).unwrap();
    sess_host.set_aux_hidden_layers(&tap_layers).unwrap();
    let mut host_sink = HostVecSink {
        aux_dim,
        rows: Vec::new(),
    };
    sess_host
        .prefill_tokens_with_aux(&prompt, Some(&mut host_sink))
        .unwrap();

    let mut gpu_dev = DFlashVulkanDrafter::load_for_target(
        &lfm_dir,
        Arc::clone(&model),
        DFlashGpuQuant::Q4G32,
        512,
        2,
    )
    .unwrap();
    let mut gpu_host = DFlashVulkanDrafter::load_for_target(
        &lfm_dir,
        Arc::clone(&model),
        DFlashGpuQuant::Q4G32,
        512,
        2,
    )
    .unwrap();

    let mut sess_dev = Qwen35VulkanSession::new(Arc::clone(&model), 512).unwrap();
    sess_dev.set_aux_host_readback(false);
    sess_dev.set_aux_hidden_layers(&tap_layers).unwrap();
    sess_dev
        .prefill_tokens_with_aux(&prompt, Some(&mut gpu_dev))
        .unwrap();
    assert_eq!(gpu_dev.ctx_len(), prompt.len());

    gpu_host.ingest_aux_host(0, prompt.len(), &host_sink.rows).unwrap();
    let det_dev = gpu_dev.draft_detailed(42, 7).unwrap();
    let det_host = gpu_host.draft_detailed(42, 7).unwrap();
    let max_dh = det_dev
        .hidden
        .iter()
        .zip(det_host.hidden.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_dh < 1e-4, "DeviceBuffer vs HostF32 hidden diff={max_dh}");
    assert_eq!(det_dev.tokens, det_host.tokens);

    let mut ids = Vec::new();
    sess_dev.forward_verify_argmax(&verify_toks[..4], &mut ids).unwrap();
    sess_dev.commit_verify(4, 3).unwrap();
    let view = sess_dev.verify_aux_hidden_device().expect("device view");
    gpu_dev.defer_device_aux(prompt.len(), 3, view).unwrap();
    gpu_host
        .ingest_aux_device(prompt.len(), 3, view.handle, view.byte_offset)
        .unwrap();
    assert_eq!(gpu_dev.ctx_len(), prompt.len() + 3);
    let det_fused = gpu_dev.draft_detailed(17, 7).unwrap();
    let det_imm = gpu_host.draft_detailed(17, 7).unwrap();
    let max_fi = det_fused
        .hidden
        .iter()
        .zip(det_imm.hidden.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_fi < 1e-5, "deferred vs immediate hidden diff={max_fi}");
    assert_eq!(det_fused.tokens, det_imm.tokens);

    gpu_dev.rollback(prompt.len());
    assert_eq!(gpu_dev.ctx_len(), prompt.len());
    let det_rb = gpu_dev.draft_detailed(42, 7).unwrap();
    assert_eq!(det_rb.tokens, det_dev.tokens);

    gpu_dev.reset();
    assert_eq!(gpu_dev.ctx_len(), 0);
    gpu_dev.ingest_aux_host(0, prompt.len(), &host_sink.rows).unwrap();
    let det_rs = gpu_dev.draft_detailed(42, 7).unwrap();
    assert_eq!(det_rs.tokens, det_dev.tokens);

    sess_dev.reset();
    gpu_dev.reset();
    gpu_host.reset();
    sess_dev
        .prefill_tokens_with_aux(&prompt, Some(&mut gpu_dev))
        .unwrap();
    gpu_host.ingest_aux_host(0, prompt.len(), &host_sink.rows).unwrap();
    let mut tok = argmax_slice(&sess_dev.logits);
    for _ in 0..10 {
        gpu_dev.stash_pending_aux().unwrap();
        let pos_before = sess_dev.pos;
        tok = sess_dev.forward_token_argmax(tok).unwrap();
        let v = sess_dev.verify_aux_hidden_device().unwrap();
        gpu_dev.defer_device_aux(pos_before, 1, v).unwrap();
        gpu_host.ingest_aux_device(pos_before, 1, v.handle, v.byte_offset).unwrap();
    }
    assert_eq!(gpu_dev.gathered_aux_rows(), 9);
    let rb_pos = prompt.len() + 6;
    gpu_dev.rollback(rb_pos);
    gpu_host.rollback(rb_pos);
    assert_eq!(gpu_dev.gathered_aux_rows(), 6);
    let det_g_dev = gpu_dev.draft_detailed(tok, 7).unwrap();
    let det_g_host = gpu_host.draft_detailed(tok, 7).unwrap();
    assert_eq!(gpu_dev.gathered_aux_rows(), 0);
    assert_eq!(det_g_dev.tokens, det_g_host.tokens);

    let long_p: Vec<u32> = (0..320).map(|i| ((i * 11 + 5) % (vocab - 1) + 1) as u32).collect();
    sess_dev.reset();
    gpu_dev.reset();
    sess_dev
        .prefill_tokens_with_aux(&long_p, Some(&mut gpu_dev))
        .unwrap();
    sess_host.reset();
    let mut long_sink = HostVecSink {
        aux_dim,
        rows: Vec::new(),
    };
    sess_host
        .prefill_tokens_with_aux(&long_p, Some(&mut long_sink))
        .unwrap();
    let ws2 = WeightSource::open(&target_path).unwrap();
    let mut cpu_lfm = DFlashCpuDrafter::load(
        &lfm_dir,
        DSparkTargetHead::from_weight_source(ws2),
        DFlashQuantFormat::Q4G32,
        512,
        2,
    )
    .unwrap();
    cpu_lfm.ingest_aux_context(0, 320, &long_sink.rows).unwrap();
    let det_g320 = gpu_dev.draft_detailed(19, 7).unwrap();
    let det_c320 = cpu_lfm.draft_detailed(19, 7).unwrap();
    let cos_320 = cosine_sim(&det_g320.hidden, &det_c320.hidden);
    assert!(cos_320 > 0.997, "split-K P=320 GPU vs CPU hidden cos={cos_320}");

    let sw_dir = tmp_root.join("ring_sw_causal");
    write_synth_dflash_dir(
        &sw_dir,
        &SynthDFlashSpec {
            variant: DFlashVariant::RadixArkDFlash2,
            hs,
            inter,
            nh: 2,
            nkv: 1,
            hd: 64,
            vocab,
            draft_vocab: vocab,
            block_size: 8,
            sliding_window: Some(24),
            block_causal: true,
            with_draft_lm_head: false,
            n_layers: 2,
            tap_layers: tap_layers.clone(),
            sel_rank: 64,
            sel_top_k: 16,
        },
        &mut seed,
    );
    let sw_loader = DFlashLoader::open(&sw_dir).unwrap();
    let mut gpu_ring = DFlashVulkanDrafter::from_loader(
        &sw_loader,
        DFlashTargetGpu::from_qwen35(Arc::clone(&model)),
        DFlashGpuQuant::Q8G32,
        4200,
        2,
    )
    .unwrap();
    assert!(gpu_ring.ctx_ring_cap() > 0, "expected ring KV mode for max_ctx=4200, sw=24");
    let ws3 = WeightSource::open(&target_path).unwrap();
    let mut cpu_sw = DFlashCpuDrafter::from_loader(
        &sw_loader,
        DSparkTargetHead::from_weight_source(ws3),
        DFlashQuantFormat::Q8G32,
        4200,
        2,
    )
    .unwrap();
    let ring_n = gpu_ring.ctx_ring_cap() + 60;
    let ring_aux = mk_f32_vec(&mut seed, ring_n * aux_dim, 0.4);
    gpu_ring.ingest_aux_host(0, ring_n, &ring_aux).unwrap();
    cpu_sw.ingest_aux_context(0, ring_n, &ring_aux).unwrap();
    let det_ring_gpu = gpu_ring.draft_detailed(23, 7).unwrap();
    let det_ring_cpu = cpu_sw.draft_detailed(23, 7).unwrap();
    let cos_ring = cosine_sim(&det_ring_gpu.hidden, &det_ring_cpu.hidden);
    assert!(cos_ring > 0.997, "ring KV wraparound hidden cos={cos_ring}");
    assert_eq!(det_ring_gpu.tokens, det_ring_cpu.tokens, "ring KV wraparound tokens mismatch");

    let mut sess_plain = Qwen35VulkanSession::new(Arc::clone(&model), 512).unwrap();
    let p1: Vec<u32> = (0..18).map(|i| ((i * 5 + 2) % (vocab - 1) + 1) as u32).collect();
    let p2: Vec<u32> = (0..10).map(|i| ((i * 9 + 7) % (vocab - 1) + 1) as u32).collect();

    let run_plain = |s: &mut Qwen35VulkanSession, pr: &[u32], n_gen: usize| -> Vec<u32> {
        s.prefill_tokens(pr).unwrap();
        let mut t = argmax_slice(&s.logits);
        let mut out = vec![t];
        for _ in 1..n_gen {
            t = s.forward_token_argmax(t).unwrap();
            out.push(t);
        }
        out
    };
    let run_spec = |s: &mut Qwen35VulkanSession,
                    d: &mut DFlashVulkanDrafter,
                    pr: &[u32],
                    n_gen: usize|
     -> Vec<u32> {
        d.flush_pending_aux().unwrap();
        s.prefill_tokens_with_aux(pr, Some(d)).unwrap();
        assert_eq!(d.ctx_len(), s.pos);
        let mut t = argmax_slice(&s.logits);
        let mut out = vec![t];
        let k_pat = [7usize, 5, 3, 7, 2];
        let corrupt_pat: [Option<usize>; 5] = [Some(0), Some(2), None, Some(1), None];
        let mut step = 0usize;
        let (mut dtoks, mut dconf, mut vbatch, mut vids) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        while out.len() < n_gen {
            let rem = n_gen - out.len();
            let k = k_pat[step % k_pat.len()].min(rem);
            let pos_before = s.pos;
            d.draft(t, k, &mut dtoks, &mut dconf).unwrap();
            if let Some(cp) = corrupt_pat[step % corrupt_pat.len()]
                && cp < dtoks.len()
            {
                dtoks[cp] = (dtoks[cp] + 1) % (vocab as u32);
            }
            vbatch.clear();
            vbatch.push(t);
            vbatch.extend_from_slice(&dtoks);
            s.forward_verify_argmax(&vbatch, &mut vids).unwrap();
            let outcome = verify_draft_ids_eos(&dtoks, &vids[..dtoks.len() + 1], &[]);
            s.commit_verify(vbatch.len(), outcome.keep_tokens).unwrap();
            let view = s.verify_aux_hidden_device().unwrap();
            d.defer_device_aux(pos_before, outcome.keep_tokens, view).unwrap();
            for &et in &outcome.emitted {
                if out.len() < n_gen {
                    out.push(et);
                }
                t = et;
            }
            step += 1;
        }
        out
    };

    sess_plain.reset();
    sess_dev.reset();
    gpu_dev.reset();
    let plain_t1 = run_plain(&mut sess_plain, &p1, 24);
    let spec_t1 = run_spec(&mut sess_dev, &mut gpu_dev, &p1, 24);
    assert_eq!(spec_t1, plain_t1, "Turn 1 SPEC ON != SPEC OFF");

    let mut st_plain = HandoffState::default();
    let mut st_spec = HandoffState::default();
    sess_plain.export_state(&mut st_plain).unwrap();
    sess_dev.export_state(&mut st_spec).unwrap();
    assert_handoff_state_eq("Turn 1 state", &st_plain, &st_spec);

    let plain_t2 = run_plain(&mut sess_plain, &p2, 16);
    let spec_t2 = run_spec(&mut sess_dev, &mut gpu_dev, &p2, 16);
    assert_eq!(spec_t2, plain_t2, "Turn 2 SPEC ON != SPEC OFF");

    let _ = std::fs::remove_dir_all(&tmp_root);
}

fn assert_handoff_state_eq(label: &str, a: &HandoffState, b: &HandoffState) {
    assert_eq!(a.pos, b.pos, "{label}: pos mismatch");
    assert_eq!(a.layers.len(), b.layers.len(), "{label}: layers len mismatch");
    for (l, (la, lb)) in a.layers.iter().zip(b.layers.iter()).enumerate() {
        match (la, lb) {
            (LayerState::Kv(ka), LayerState::Kv(kb)) => {
                for p in ka.live_range(a.pos) {
                    let s = if ka.sliding { p % ka.cap } else { p };
                    for h in 0..ka.n_kv {
                        let off = (h * ka.cap + s) * ka.head_dim;
                        let end = off + ka.head_dim;
                        assert_eq!(&ka.k[off..end], &kb.k[off..end], "{label} L{l} p{p} h{h} K");
                        assert_eq!(&ka.v[off..end], &kb.v[off..end], "{label} L{l} p{p} h{h} V");
                    }
                }
            }
            (LayerState::Recurrent(da), LayerState::Recurrent(db)) => {
                assert_eq!(da.conv.len(), db.conv.len());
                for (i, (&x, &y)) in da.conv.iter().zip(db.conv.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} L{l} conv[{i}]");
                }
                assert_eq!(da.s.len(), db.s.len());
                for (i, (&x, &y)) in da.s.iter().zip(db.s.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} L{l} s[{i}]");
                }
            }
            (LayerState::None, LayerState::None) => {}
            _ => panic!("{label} L{l}: mismatched LayerState"),
        }
    }
}

fn read_st_i32(st: &SafetensorsFile, name: &str) -> Vec<i32> {
    let (info, raw) = st.tensor_bytes(name).unwrap();
    match info.dtype {
        SafetensorDtype::I32 => raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        SafetensorDtype::I64 => raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32)
            .collect(),
        other => panic!("tensor {name} unexpected dtype {other:?}"),
    }
}

fn read_st_f32(st: &SafetensorsFile, name: &str) -> Vec<f32> {
    let (info, raw) = st.tensor_bytes(name).unwrap();
    assert_eq!(info.dtype, SafetensorDtype::F32, "tensor {name}");
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn eval_gpu_horizons_cached(
    drafter: &mut DFlashVulkanDrafter,
    prompt_len: usize,
    seq: &[u32],
    taps: &[f32],
    horizons: &[usize],
) -> (Vec<(usize, usize, f64)>, f64) {
    let aux_dim = drafter.cfg.aux_dim();
    let b = drafter.cfg.block_size;
    let n_pred = drafter.cfg.max_draft_tokens();
    let mut cache: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut total_ms = 0.0f64;
    let mut total_drafts = 0usize;

    drafter.reset();
    let mut out = Vec::with_capacity(horizons.len());
    for &k in horizons {
        let mut p = prompt_len;
        let mut full_toks = 0usize;
        let mut full_rounds = 0usize;
        let mut toks = Vec::new();
        let mut conf = Vec::new();
        while p + 1 < seq.len() {
            if let Entry::Vacant(e) = cache.entry(p) {
                if drafter.ctx_len() > p {
                    drafter.rollback(p);
                }
                while drafter.ctx_len() < p {
                    let cur = drafter.ctx_len();
                    let chunk = (p - cur).min(64);
                    drafter
                        .ingest_aux_host(cur, chunk, &taps[cur * aux_dim..(cur + chunk) * aux_dim])
                        .unwrap();
                }
                let t0 = Instant::now();
                drafter.draft(seq[p], n_pred, &mut toks, &mut conf).unwrap();
                total_ms += t0.elapsed().as_secs_f64() * 1e3;
                total_drafts += 1;
                e.insert(toks.clone());
            }
            let ch = &cache[&p];
            let lim = k.min(ch.len());
            let mut acc = 0usize;
            while acc < lim && p + 1 + acc < seq.len() && ch[acc] == seq[p + 1 + acc] {
                acc += 1;
            }
            if p + b + 1 < seq.len() {
                full_toks += acc + 1;
                full_rounds += 1;
            }
            p += acc + 1;
        }
        let tpr = full_toks as f64 / full_rounds.max(1) as f64;
        out.push((full_toks, full_rounds, tpr));
    }
    (out, total_ms / total_drafts.max(1) as f64)
}

#[test]
#[ignore]
fn real_lfm3_dflash2_fixtures_and_speed() {
    let target_aegon = "/srv/code/aegon/.local/models/lfm3-1.7b-q4.aegon";
    let draft_hf = "/srv/code/aegon/.local/models/hf/LFM3-1.7B-DFlash2";
    let fixtures = [
        ("prose", "/srv/code/aegon/.local/missions/dflash2/ref/lfm3_prose.safetensors"),
        ("code", "/srv/code/aegon/.local/missions/dflash2/ref/lfm3_code.safetensors"),
        ("maths", "/srv/code/aegon/.local/missions/dflash2/ref/lfm3_maths.safetensors"),
        ("quote", "/srv/code/aegon/.local/missions/dflash2/ref/lfm3_quote.safetensors"),
    ];
    assert!(Path::new(target_aegon).is_file(), "missing {target_aegon}");
    assert!(Path::new(draft_hf).is_dir(), "missing {draft_hf}");

    let max_ctx = 2048usize;
    let ws = WeightSource::open(Path::new(target_aegon)).expect("open lfm3 target");
    let model = Arc::new(Qwen35VulkanModel::load(ws, max_ctx).expect("load lfm3 vk model"));
    let loader = DFlashLoader::open(draft_hf).expect("open lfm3 dflash2");

    let b = loader.cfg().block_size;
    let n_pred = loader.cfg().max_draft_tokens();
    let hs = loader.cfg().hidden_size;
    let aux_dim = loader.cfg().aux_dim();
    let horizons = [3usize, 5, 7, 15];

    for (gpu_q, cpu_q) in [
        (DFlashGpuQuant::Q4G32, DFlashQuantFormat::Q4G32),
        (DFlashGpuQuant::Q8G32, DFlashQuantFormat::Q8G32),
    ] {
        let mut gpu = DFlashVulkanDrafter::from_loader(
            &loader,
            DFlashTargetGpu::from_qwen35(Arc::clone(&model)),
            gpu_q,
            max_ctx,
            8,
        )
        .expect("load gpu lfm3 drafter");
        let ws_cpu = WeightSource::open(Path::new(target_aegon)).unwrap();
        let mut cpu = DFlashCpuDrafter::from_loader(
            &loader,
            DSparkTargetHead::from_weight_source(ws_cpu),
            cpu_q,
            max_ctx,
            16,
        )
        .expect("load cpu lfm3 drafter");

        eprintln!(
            "\n=== LFM3-1.7B-DFlash2 Vulkan {} (dev_weights={:.1} MiB, host_sel={:.1} MiB, max_slab={:.1} MiB) ===",
            gpu_q.as_str(),
            gpu.device_weight_bytes() as f64 / (1024.0 * 1024.0),
            gpu.host_selector_bytes() as f64 / (1024.0 * 1024.0),
            gpu.max_slab_bytes() as f64 / (1024.0 * 1024.0),
        );

        let mut total_rounds = 0usize;
        let mut exact_vs_cpu_rounds = 0usize;
        let mut exact_vs_ref_rounds = 0usize;
        let mut token_match_vs_cpu = 0usize;
        let mut token_match_vs_ref = 0usize;
        let mut total_tokens = 0usize;
        let mut min_h_cos_cpu = 1.0f64;
        let mut min_h_cos_ref = 1.0f64;

        let mut tot_toks = [0usize; 4];
        let mut tot_rds = [0usize; 4];
        let mut avg_ms_sum = 0.0f64;

        for (fname, fpath) in &fixtures {
            let st = SafetensorsFile::open(fpath).unwrap();
            let prompt_len = read_st_i32(&st, "prompt_ids").len();
            let seq: Vec<u32> = read_st_i32(&st, "seq_ids").iter().map(|&x| x as u32).collect();
            let taps = read_st_f32(&st, "taps");
            let round_pos = read_st_i32(&st, "round_positions");
            let ref_hidden = read_st_f32(&st, "round_hidden_normed");
            let ref_chain = read_st_i32(&st, "round_chain_greedy");

            gpu.reset();
            cpu.reset();
            let mut ingested = 0usize;
            for (r_idx, &p_i32) in round_pos.iter().enumerate() {
                let p = p_i32 as usize;
                while ingested < p {
                    let chunk = (p - ingested).min(64);
                    let sl = &taps[ingested * aux_dim..(ingested + chunk) * aux_dim];
                    gpu.ingest_aux_host(ingested, chunk, sl).unwrap();
                    cpu.ingest_aux_context(ingested, chunk, sl).unwrap();
                    ingested += chunk;
                }
                let anchor = seq[p];
                let dg = gpu.draft_detailed(anchor, n_pred).unwrap();
                let dc = cpu.draft_detailed(anchor, n_pred).unwrap();
                let rh = &ref_hidden[r_idx * b * hs..(r_idx + 1) * b * hs];
                let rch: Vec<u32> = ref_chain[r_idx * n_pred..(r_idx + 1) * n_pred]
                    .iter()
                    .map(|&x| x as u32)
                    .collect();

                let c_cpu = cosine_sim(&dg.hidden, &dc.hidden);
                let c_ref = cosine_sim(&dg.hidden, rh);
                min_h_cos_cpu = min_h_cos_cpu.min(c_cpu);
                min_h_cos_ref = min_h_cos_ref.min(c_ref);

                total_rounds += 1;
                total_tokens += n_pred;
                if dg.tokens == dc.tokens {
                    exact_vs_cpu_rounds += 1;
                }
                if dg.tokens == rch {
                    exact_vs_ref_rounds += 1;
                }
                for d in 0..n_pred {
                    if dg.tokens[d] == dc.tokens[d] {
                        token_match_vs_cpu += 1;
                    }
                    if dg.tokens[d] == rch[d] {
                        token_match_vs_ref += 1;
                    }
                }
            }

            let (h_res, avg_ms) = eval_gpu_horizons_cached(&mut gpu, prompt_len, &seq, &taps, &horizons);
            avg_ms_sum += avg_ms;
            for (i, &(ft, fr, _)) in h_res.iter().enumerate() {
                tot_toks[i] += ft;
                tot_rds[i] += fr;
            }
            eprintln!(
                "  [{fname:5}] tok/rnd: k=3:{:.3} k=5:{:.3} k=7:{:.3} k=15:{:.3}  (avg {:.2} ms/round)",
                h_res[0].2, h_res[1].2, h_res[2].2, h_res[3].2, avg_ms
            );
        }

        let agg: Vec<f64> = (0..4)
            .map(|i| tot_toks[i] as f64 / tot_rds[i].max(1) as f64)
            .collect();
        eprintln!(
            "  [TOTAL {}] 24 rounds: vs_cpu={}/{} ({}/{} tok, min_h_cos={:.5}), vs_ref={}/{} ({}/{} tok, min_h_cos={:.5})",
            gpu_q.as_str(),
            exact_vs_cpu_rounds,
            total_rounds,
            token_match_vs_cpu,
            total_tokens,
            min_h_cos_cpu,
            exact_vs_ref_rounds,
            total_rounds,
            token_match_vs_ref,
            total_tokens,
            min_h_cos_ref
        );
        eprintln!(
            "  [TOTAL {}] tok/rnd: k=3:{:.3} ({}/{}) k=5:{:.3} ({}/{}) k=7:{:.3} ({}/{}) k=15:{:.3} ({}/{})  avg={:.2} ms/round",
            gpu_q.as_str(),
            agg[0], tot_toks[0], tot_rds[0],
            agg[1], tot_toks[1], tot_rds[1],
            agg[2], tot_toks[2], tot_rds[2],
            agg[3], tot_toks[3], tot_rds[3],
            avg_ms_sum / fixtures.len() as f64
        );

        let st0 = SafetensorsFile::open(fixtures[0].1).unwrap();
        let seq0: Vec<u32> = read_st_i32(&st0, "seq_ids").iter().map(|&x| x as u32).collect();
        let taps0 = read_st_f32(&st0, "taps");
        gpu.reset();
        gpu.ingest_aux_host(0, 128, &taps0[..128 * aux_dim]).unwrap();
        let (mut pt, mut pc) = (Vec::new(), Vec::new());
        for &k in &[3usize, 5, 7, 15] {
            for _ in 0..20 {
                gpu.draft(seq0[128], k, &mut pt, &mut pc).unwrap();
            }
            let iters = 30usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                gpu.draft(seq0[128], k, &mut pt, &mut pc).unwrap();
            }
            let single_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let prof = gpu.draft_profiled(seq0[128], k, &mut pt, &mut pc).unwrap();
            eprintln!(
                "  [SPEED {} P=128 k={k:2}] single_submit={single_ms:.2} ms  profiled(layers={:.2} head_topk={:.2} sel={:.2} tot={:.2})",
                gpu_q.as_str(),
                prof.layers_ms,
                prof.head_topk_ms,
                prof.selector_ms,
                prof.total_ms
            );
        }

        assert!(min_h_cos_cpu > 0.995, "{} min_h_cos_cpu={min_h_cos_cpu}", gpu_q.as_str());
        assert!(agg[3] > 3.4, "{} k=15 tok/rnd {} unexpectedly low", gpu_q.as_str(), agg[3]);
    }

    let st0 = SafetensorsFile::open(fixtures[0].1).unwrap();
    let prompt0: Vec<u32> = read_st_i32(&st0, "prompt_ids").iter().map(|&x| x as u32).collect();
    let mut sess_plain = Qwen35VulkanSession::new(Arc::clone(&model), max_ctx).unwrap();
    sess_plain.prefill_tokens(&prompt0).unwrap();
    let mut tok = argmax_slice(&sess_plain.logits);
    let mut plain_out = vec![tok];
    let n_gen = 64usize;
    while plain_out.len() < n_gen {
        tok = sess_plain.forward_token_argmax(tok).unwrap();
        plain_out.push(tok);
    }

    let mut gpu_e2e = DFlashVulkanDrafter::load_for_target(
        draft_hf,
        Arc::clone(&model),
        DFlashGpuQuant::Q4G32,
        max_ctx,
        8,
    )
    .unwrap();
    let mut sess_spec = Qwen35VulkanSession::new(Arc::clone(&model), max_ctx).unwrap();
    sess_spec.set_aux_host_readback(false);
    let lfm_taps = gpu_e2e.cfg.tap_after_layers().unwrap();
    sess_spec.set_aux_hidden_layers(&lfm_taps).unwrap();
    sess_spec
        .prefill_tokens_with_aux(&prompt0, Some(&mut gpu_e2e))
        .unwrap();
    let mut st = argmax_slice(&sess_spec.logits);
    let mut spec_out = vec![st];
    let (mut dtoks, mut dconf, mut vbatch, mut vids) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut rounds = 0usize;
    while spec_out.len() < n_gen {
        let rem = n_gen - spec_out.len();
        let k = 7usize.min(rem);
        let pos_before = sess_spec.pos;
        gpu_e2e.draft(st, k, &mut dtoks, &mut dconf).unwrap();
        vbatch.clear();
        vbatch.push(st);
        vbatch.extend_from_slice(&dtoks);
        sess_spec.forward_verify_argmax(&vbatch, &mut vids).unwrap();
        let outcome = verify_draft_ids_eos(&dtoks, &vids[..dtoks.len() + 1], &[]);
        sess_spec.commit_verify(vbatch.len(), outcome.keep_tokens).unwrap();
        let view = sess_spec.verify_aux_hidden_device().unwrap();
        gpu_e2e
            .defer_device_aux(pos_before, outcome.keep_tokens, view)
            .unwrap();
        rounds += 1;
        for &et in &outcome.emitted {
            if spec_out.len() < n_gen {
                spec_out.push(et);
            }
            st = et;
        }
    }
    eprintln!(
        "  [E2E LFM3-1.7B Q4 k=7] {} tokens in {} rounds ({:.2} tok/round), exact_vs_plain={}",
        spec_out.len(),
        rounds,
        (spec_out.len() - 1) as f64 / rounds.max(1) as f64,
        spec_out == plain_out
    );
    assert_eq!(spec_out, plain_out, "real LFM3-1.7B SPEC ON != SPEC OFF");
}

#[test]
#[ignore]
fn real_qwen4_dflash2_fixtures_and_speed() {
    let q4_aegon = "/srv/code/aegon/.local/models/qwen4-35b-a3b-q2g64-a4k.aegon";
    let models = [
        (
            "RadixArk",
            "/srv/code/aegon/.local/models/hf/Qwen4-35B-A3B-Dflash2",
            [
                ("prose", "/srv/code/aegon/.local/missions/dflash2/ref/qwen4_radixark_prose_1.safetensors"),
                ("code", "/srv/code/aegon/.local/missions/dflash2/ref/qwen4_radixark_code_1.safetensors"),
            ],
        ),
        (
            "RedHatAI",
            "/srv/code/aegon/.local/models/hf/Qwen4-35B-A3B-speculator.dflash2",
            [
                ("prose", "/srv/code/aegon/.local/missions/dflash2/ref/qwen4_redhatai_prose_1.safetensors"),
                ("code", "/srv/code/aegon/.local/missions/dflash2/ref/qwen4_redhatai_code_1.safetensors"),
            ],
        ),
    ];
    assert!(Path::new(q4_aegon).is_file(), "missing {q4_aegon}");

    let vk = Arc::new(aegon_vulkan::vk::VkContext::new().expect("vk context"));
    let ws = WeightSource::open(Path::new(q4_aegon)).expect("open qwen4 aegon");
    let q4_cfg = ws.load_qwen4_moe_config().expect("qwen4 config");
    let horizons = [3usize, 5, 7];

    for (name, dir, fixtures) in &models {
        assert!(Path::new(dir).is_dir(), "missing {dir}");
        let loader = DFlashLoader::open(dir).expect("open qwen4 drafter");
        loader.cfg().validate_against_qwen4_moe(&q4_cfg).expect("validate against qwen4");
        let b = loader.cfg().block_size;
        let n_pred = loader.cfg().max_draft_tokens();
        let hs = loader.cfg().hidden_size;
        let aux_dim = loader.cfg().aux_dim();

        for (gpu_q, cpu_q) in [
            (DFlashGpuQuant::Q4G32, DFlashQuantFormat::Q4G32),
            (DFlashGpuQuant::Q8G32, DFlashQuantFormat::Q8G32),
        ] {
            let ws_g = WeightSource::open(Path::new(q4_aegon)).unwrap();
            let mut gpu = DFlashVulkanDrafter::load_for_qwen4_weight_source(
                dir,
                Arc::clone(&vk),
                ws_g,
                gpu_q,
                2100,
                8,
            )
            .expect("load qwen4 gpu drafter");
            let ws_c = WeightSource::open(Path::new(q4_aegon)).unwrap();
            let mut cpu = DFlashCpuDrafter::from_loader(
                &loader,
                DSparkTargetHead::from_weight_source(ws_c),
                cpu_q,
                2100,
                16,
            )
            .expect("load qwen4 cpu drafter");

            let mut total_rounds = 0usize;
            let mut exact_vs_cpu_rounds = 0usize;
            let mut exact_vs_ref_rounds = 0usize;
            let mut tok_vs_cpu = 0usize;
            let mut tok_vs_ref = 0usize;
            let mut total_toks = 0usize;
            let mut min_h_cos_cpu = 1.0f64;
            let mut min_h_cos_ref = 1.0f64;
            let mut agg_toks = [0usize; 3];
            let mut agg_rds = [0usize; 3];

            for (fname, fpath) in fixtures {
                let st = SafetensorsFile::open(fpath).unwrap();
                let prompt_len = read_st_i32(&st, "prompt_ids").len();
                let seq: Vec<u32> = read_st_i32(&st, "seq_ids").iter().map(|&x| x as u32).collect();
                let taps = read_st_f32(&st, "taps");
                let round_pos = read_st_i32(&st, "round_positions");
                let ref_hidden = read_st_f32(&st, "round_hidden_normed");
                let ref_chain = read_st_i32(&st, "round_chain_greedy");

                gpu.reset();
                cpu.reset();
                let mut ingested = 0usize;
                for (r_idx, &p_i32) in round_pos.iter().enumerate() {
                    let p = p_i32 as usize;
                    while ingested < p {
                        let chunk = (p - ingested).min(64);
                        let sl = &taps[ingested * aux_dim..(ingested + chunk) * aux_dim];
                        gpu.ingest_aux_host(ingested, chunk, sl).unwrap();
                        cpu.ingest_aux_context(ingested, chunk, sl).unwrap();
                        ingested += chunk;
                    }
                    let dg = gpu.draft_detailed(seq[p], n_pred).unwrap();
                    let dc = cpu.draft_detailed(seq[p], n_pred).unwrap();
                    let rh = &ref_hidden[r_idx * b * hs..(r_idx + 1) * b * hs];
                    let rch: Vec<u32> = ref_chain[r_idx * n_pred..(r_idx + 1) * n_pred]
                        .iter()
                        .map(|&x| x as u32)
                        .collect();
                    min_h_cos_cpu = min_h_cos_cpu.min(cosine_sim(&dg.hidden, &dc.hidden));
                    min_h_cos_ref = min_h_cos_ref.min(cosine_sim(&dg.hidden, rh));
                    total_rounds += 1;
                    total_toks += n_pred;
                    if dg.tokens == dc.tokens {
                        exact_vs_cpu_rounds += 1;
                    }
                    if dg.tokens == rch {
                        exact_vs_ref_rounds += 1;
                    }
                    for d in 0..n_pred {
                        if dg.tokens[d] == dc.tokens[d] {
                            tok_vs_cpu += 1;
                        }
                        if dg.tokens[d] == rch[d] {
                            tok_vs_ref += 1;
                        }
                    }
                }
                let (h_res, _) = eval_gpu_horizons_cached(&mut gpu, prompt_len, &seq, &taps, &horizons);
                for (i, &(ft, fr, _)) in h_res.iter().enumerate() {
                    agg_toks[i] += ft;
                    agg_rds[i] += fr;
                }
                eprintln!(
                    "  [Qwen4 {name} {} {fname:5}] tok/rnd: k=3:{:.3} k=5:{:.3} k=7:{:.3}",
                    gpu_q.as_str(),
                    h_res[0].2,
                    h_res[1].2,
                    h_res[2].2
                );
            }

            let st0 = SafetensorsFile::open(fixtures[0].1).unwrap();
            let seq0: Vec<u32> = read_st_i32(&st0, "seq_ids").iter().map(|&x| x as u32).collect();
            let taps0 = read_st_f32(&st0, "taps");
            gpu.reset();
            cpu.reset();
            gpu.ingest_aux_host(0, 32, &taps0[..32 * aux_dim]).unwrap();
            cpu.ingest_aux_context(0, 32, &taps0[..32 * aux_dim]).unwrap();
            let dg32 = gpu.draft_detailed(seq0[32], n_pred).unwrap();
            let dc32 = cpu.draft_detailed(seq0[32], n_pred).unwrap();
            let h_cos_real32 = cosine_sim(&dg32.hidden, &dc32.hidden);
            assert!(
                h_cos_real32 > 0.999,
                "Qwen4 {name} {} P=32 real taps h_cos={h_cos_real32}",
                gpu_q.as_str()
            );

            gpu.reset();
            gpu.ingest_aux_host(0, 128, &taps0[..128 * aux_dim]).unwrap();
            let (mut pt, mut pc) = (Vec::new(), Vec::new());
            let mut spd = [0.0f64; 3];
            for (ki, &k) in horizons.iter().enumerate() {
                for _ in 0..20 {
                    gpu.draft(seq0[128], k, &mut pt, &mut pc).unwrap();
                }
                let iters = 30usize;
                let t0 = Instant::now();
                for _ in 0..iters {
                    gpu.draft(seq0[128], k, &mut pt, &mut pc).unwrap();
                }
                spd[ki] = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            }
            let agg: Vec<f64> = (0..3)
                .map(|i| agg_toks[i] as f64 / agg_rds[i].max(1) as f64)
                .collect();
            eprintln!(
                "[Qwen4 {name} {} TOTAL] 12 rds: vs_cpu={exact_vs_cpu_rounds}/{total_rounds} ({tok_vs_cpu}/{total_toks} tok, min_h_cos={min_h_cos_cpu:.5}, P=32_real_cos={h_cos_real32:.5}), vs_ref={exact_vs_ref_rounds}/{total_rounds} ({tok_vs_ref}/{total_toks} tok, min_h_cos={min_h_cos_ref:.5}) | tok/rnd k=3:{:.3} k=5:{:.3} k=7:{:.3} | P=128 ms k=3:{:.2} k=5:{:.2} k=7:{:.2}",
                gpu_q.as_str(),
                agg[0], agg[1], agg[2],
                spd[0], spd[1], spd[2]
            );
            assert!(min_h_cos_cpu > 0.995, "Qwen4 {name} {} min_h_cos_cpu={min_h_cos_cpu}", gpu_q.as_str());
        }
    }
}

#[test]
#[ignore]
fn real_granite_dflash_v1_fixtures_and_speed() {
    let target_aegon = "/srv/code/aegon/.local/models/granite-4.2-3b-q4.aegon";
    let draft_hf = "/srv/code/aegon/.local/models/hf/granite-4.2-3b-speculator.dflash";
    let fixtures = [
        ("prose", "/srv/code/aegon/.local/missions/dflash2/ref/granite_prose_1.safetensors"),
        ("code", "/srv/code/aegon/.local/missions/dflash2/ref/granite_code_1.safetensors"),
    ];
    assert!(Path::new(target_aegon).is_file(), "missing {target_aegon}");
    assert!(Path::new(draft_hf).is_dir(), "missing {draft_hf}");

    let max_ctx = 2048usize;
    let ws = WeightSource::open(Path::new(target_aegon)).expect("open granite target");
    let model = Arc::new(Qwen35VulkanModel::load(ws, max_ctx).expect("load granite vk model"));
    let loader = DFlashLoader::open(draft_hf).expect("open granite dflash");
    let b = loader.cfg().block_size;
    let n_pred = loader.cfg().max_draft_tokens();
    let hs = loader.cfg().hidden_size;
    let aux_dim = loader.cfg().aux_dim();
    let horizons = [3usize, 5, 7, 15];

    for (gpu_q, cpu_q) in [
        (DFlashGpuQuant::Q4G32, DFlashQuantFormat::Q4G32),
        (DFlashGpuQuant::Q8G32, DFlashQuantFormat::Q8G32),
    ] {
        let mut gpu = DFlashVulkanDrafter::load_for_target(
            draft_hf,
            Arc::clone(&model),
            gpu_q,
            max_ctx,
            8,
        )
        .expect("load granite gpu drafter");
        let ws_c = WeightSource::open(Path::new(target_aegon)).unwrap();
        let mut cpu = DFlashCpuDrafter::from_loader(
            &loader,
            DSparkTargetHead::from_weight_source(ws_c),
            cpu_q,
            max_ctx,
            16,
        )
        .expect("load granite cpu drafter");

        let mut total_rounds = 0usize;
        let mut exact_vs_cpu_rounds = 0usize;
        let mut exact_vs_ref_rounds = 0usize;
        let mut tok_vs_cpu = 0usize;
        let mut tok_vs_ref = 0usize;
        let mut total_toks = 0usize;
        let mut min_h_cos_cpu = 1.0f64;
        let mut min_h_cos_ref = 1.0f64;
        let mut agg_toks = [0usize; 4];
        let mut agg_rds = [0usize; 4];

        for (fname, fpath) in &fixtures {
            let st = SafetensorsFile::open(fpath).unwrap();
            let prompt_len = read_st_i32(&st, "prompt_ids").len();
            let seq: Vec<u32> = read_st_i32(&st, "seq_ids").iter().map(|&x| x as u32).collect();
            let taps = read_st_f32(&st, "taps");
            let round_pos = read_st_i32(&st, "round_positions");
            let ref_hidden = read_st_f32(&st, "round_hidden_normed");
            let ref_chain = read_st_i32(&st, "round_chain_target_ids");

            gpu.reset();
            cpu.reset();
            let mut ingested = 0usize;
            for (r_idx, &p_i32) in round_pos.iter().enumerate() {
                let p = p_i32 as usize;
                while ingested < p {
                    let chunk = (p - ingested).min(64);
                    let sl = &taps[ingested * aux_dim..(ingested + chunk) * aux_dim];
                    gpu.ingest_aux_host(ingested, chunk, sl).unwrap();
                    cpu.ingest_aux_context(ingested, chunk, sl).unwrap();
                    ingested += chunk;
                }
                let dg = gpu.draft_detailed(seq[p], n_pred).unwrap();
                let dc = cpu.draft_detailed(seq[p], n_pred).unwrap();
                let rh = &ref_hidden[r_idx * b * hs..(r_idx + 1) * b * hs];
                let rch: Vec<u32> = ref_chain[r_idx * n_pred..(r_idx + 1) * n_pred]
                    .iter()
                    .map(|&x| x as u32)
                    .collect();
                min_h_cos_cpu = min_h_cos_cpu.min(cosine_sim(&dg.hidden, &dc.hidden));
                min_h_cos_ref = min_h_cos_ref.min(cosine_sim(&dg.hidden, rh));
                total_rounds += 1;
                total_toks += n_pred;
                if dg.tokens == dc.tokens {
                    exact_vs_cpu_rounds += 1;
                }
                if dg.tokens == rch {
                    exact_vs_ref_rounds += 1;
                }
                for d in 0..n_pred {
                    if dg.tokens[d] == dc.tokens[d] {
                        tok_vs_cpu += 1;
                    }
                    if dg.tokens[d] == rch[d] {
                        tok_vs_ref += 1;
                    }
                }
            }
            let (h_res, _) = eval_gpu_horizons_cached(&mut gpu, prompt_len, &seq, &taps, &horizons);
            for (i, &(ft, fr, _)) in h_res.iter().enumerate() {
                agg_toks[i] += ft;
                agg_rds[i] += fr;
            }
            eprintln!(
                "  [Granite {} {fname:5}] tok/rnd: k=3:{:.3} k=5:{:.3} k=7:{:.3} k=15:{:.3}",
                gpu_q.as_str(),
                h_res[0].2,
                h_res[1].2,
                h_res[2].2,
                h_res[3].2
            );
        }

        let st0 = SafetensorsFile::open(fixtures[0].1).unwrap();
        let seq0: Vec<u32> = read_st_i32(&st0, "seq_ids").iter().map(|&x| x as u32).collect();
        let taps0 = read_st_f32(&st0, "taps");
        gpu.reset();
        gpu.ingest_aux_host(0, 128, &taps0[..128 * aux_dim]).unwrap();
        let (mut pt, mut pc) = (Vec::new(), Vec::new());
        let mut spd = [0.0f64; 4];
        for (ki, &k) in horizons.iter().enumerate() {
            for _ in 0..20 {
                gpu.draft(seq0[128], k, &mut pt, &mut pc).unwrap();
            }
            let iters = 30usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                gpu.draft(seq0[128], k, &mut pt, &mut pc).unwrap();
            }
            spd[ki] = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        }
        let agg: Vec<f64> = (0..4)
            .map(|i| agg_toks[i] as f64 / agg_rds[i].max(1) as f64)
            .collect();
        eprintln!(
            "[Granite {} TOTAL] 12 rds: vs_cpu={exact_vs_cpu_rounds}/{total_rounds} ({tok_vs_cpu}/{total_toks} tok, min_h_cos={min_h_cos_cpu:.5}), vs_ref={exact_vs_ref_rounds}/{total_rounds} ({tok_vs_ref}/{total_toks} tok, min_h_cos={min_h_cos_ref:.5}) | tok/rnd k=3:{:.3} k=5:{:.3} k=7:{:.3} k=15:{:.3} | P=128 ms k=3:{:.2} k=5:{:.2} k=7:{:.2} k=15:{:.2} | dev_wt={:.1} MiB",
            gpu_q.as_str(),
            agg[0], agg[1], agg[2], agg[3],
            spd[0], spd[1], spd[2], spd[3],
            gpu.device_weight_bytes() as f64 / (1024.0 * 1024.0),
        );
        assert!(min_h_cos_cpu > 0.995, "Granite {} min_h_cos_cpu={min_h_cos_cpu}", gpu_q.as_str());
    }
}

#[test]
#[ignore]
fn real_lfm3_dflash2_e2e_4prompts_and_tap_audit() {
    let target_aegon = "/srv/code/aegon/.local/models/lfm3-1.7b-q4.aegon";
    let draft_hf = "/srv/code/aegon/.local/models/hf/LFM3-1.7B-DFlash2";
    let fixtures = [
        ("prose", "/srv/code/aegon/.local/missions/dflash2/ref/lfm3_prose.safetensors"),
        ("code", "/srv/code/aegon/.local/missions/dflash2/ref/lfm3_code.safetensors"),
        ("maths", "/srv/code/aegon/.local/missions/dflash2/ref/lfm3_maths.safetensors"),
        ("quote", "/srv/code/aegon/.local/missions/dflash2/ref/lfm3_quote.safetensors"),
    ];
    assert!(Path::new(target_aegon).is_file(), "missing {target_aegon}");
    assert!(Path::new(draft_hf).is_dir(), "missing {draft_hf}");

    let max_ctx = 2048usize;
    let n_gen = 256usize;
    let ws = WeightSource::open(Path::new(target_aegon)).expect("open lfm3 target");
    let model = Arc::new(Qwen35VulkanModel::load(ws, max_ctx).expect("load lfm3 vk model"));
    let mut drafter = DFlashVulkanDrafter::load_for_target(
        draft_hf,
        Arc::clone(&model),
        DFlashGpuQuant::Q4G32,
        max_ctx,
        8,
    )
    .expect("load lfm3 dflash2 gpu");
    let mut replay_drafter = DFlashVulkanDrafter::load_for_target(
        draft_hf,
        Arc::clone(&model),
        DFlashGpuQuant::Q4G32,
        max_ctx,
        8,
    )
    .expect("load lfm3 replay drafter");

    let tap_layers = drafter.cfg.tap_after_layers().expect("tap_after_layers");
    let n_taps = tap_layers.len();
    let hs = drafter.cfg.hidden_size;
    let aux_dim = drafter.cfg.aux_dim();
    assert_eq!(aux_dim, n_taps * hs);

    let mut sess_plain = Qwen35VulkanSession::new(Arc::clone(&model), max_ctx).unwrap();
    let mut sess_spec = Qwen35VulkanSession::new(Arc::clone(&model), max_ctx).unwrap();
    let mut sess_audit = Qwen35VulkanSession::new(Arc::clone(&model), max_ctx).unwrap();

    let st_prose = SafetensorsFile::open(fixtures[0].1).unwrap();
    let prose_prompt: Vec<u32> = read_st_i32(&st_prose, "prompt_ids").iter().map(|&x| x as u32).collect();
    let prose_fix_seq: Vec<u32> = read_st_i32(&st_prose, "seq_ids").iter().map(|&x| x as u32).collect();
    let prose_fix_taps = read_st_f32(&st_prose, "taps");

    sess_audit.reset();
    sess_audit.set_aux_host_readback(true);
    sess_audit.set_aux_hidden_layers(&tap_layers).unwrap();
    let mut live_taps_rows: Vec<f32> = Vec::new();
    let mut prompt_sink = HostVecSink {
        aux_dim,
        rows: Vec::new(),
    };
    sess_audit
        .prefill_tokens_with_aux(&prose_prompt, Some(&mut prompt_sink))
        .unwrap();
    live_taps_rows.extend_from_slice(&prompt_sink.rows);

    eprintln!("\n=== (c) LFM3 Q4 engine prompt taps vs BF16 fixture taps (prose, {} tokens) ===", prose_prompt.len());
    for (ti, &layer_id) in tap_layers.iter().enumerate() {
        let mut eng_layer = Vec::with_capacity(prose_prompt.len() * hs);
        let mut fix_layer = Vec::with_capacity(prose_prompt.len() * hs);
        let mut max_err = 0.0f32;
        for p in 0..prose_prompt.len() {
            let e_sl = &prompt_sink.rows[p * aux_dim + ti * hs..p * aux_dim + (ti + 1) * hs];
            let f_sl = &prose_fix_taps[p * aux_dim + ti * hs..p * aux_dim + (ti + 1) * hs];
            eng_layer.extend_from_slice(e_sl);
            fix_layer.extend_from_slice(f_sl);
            for (&a, &b) in e_sl.iter().zip(f_sl.iter()) {
                max_err = max_err.max((a - b).abs());
            }
        }
        let cos = cosine_sim(&eng_layer, &fix_layer);
        eprintln!("  layer {layer_id:2}: cos={cos:.6} max_abs_err={max_err:.5}");
    }

    drafter.reset();
    drafter
        .ingest_aux_host(0, prose_prompt.len(), &prompt_sink.rows)
        .unwrap();
    let mut st = argmax_slice(&sess_audit.logits);
    let mut audit_gen = vec![st];
    let mut round_records: Vec<(usize, u32, usize, Vec<u32>, usize)> = Vec::new();
    let (mut dtoks, mut dconf, mut vbatch, mut vids) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    while audit_gen.len() < 64 {
        let rem = 64 - audit_gen.len();
        let k = 7usize.min(rem);
        let pos_before = sess_audit.pos;
        drafter.draft(st, k, &mut dtoks, &mut dconf).unwrap();
        vbatch.clear();
        vbatch.push(st);
        vbatch.extend_from_slice(&dtoks);
        sess_audit.forward_verify_argmax(&vbatch, &mut vids).unwrap();
        let outcome = verify_draft_ids_eos(&dtoks, &vids[..dtoks.len() + 1], &[]);
        sess_audit
            .commit_verify(vbatch.len(), outcome.keep_tokens)
            .unwrap();
        for j in 0..outcome.keep_tokens {
            live_taps_rows.extend_from_slice(sess_audit.verify_aux_hidden(j));
        }
        let view = sess_audit.verify_aux_hidden_device().unwrap();
        drafter
            .defer_device_aux(pos_before, outcome.keep_tokens, view)
            .unwrap();
        round_records.push((pos_before, st, k, dtoks.clone(), outcome.keep_tokens));
        for &et in &outcome.emitted {
            audit_gen.push(et);
            st = et;
        }
    }

    let mut audit_full_seq = prose_prompt.clone();
    audit_full_seq.extend_from_slice(&audit_gen[..audit_gen.len() - 1]);
    assert_eq!(live_taps_rows.len(), audit_full_seq.len() * aux_dim);

    let mut seq_taps_rows: Vec<f32> = Vec::with_capacity(audit_full_seq.len() * aux_dim);
    sess_audit.reset();
    sess_audit.set_aux_host_readback(true);
    sess_audit.set_aux_hidden_layers(&tap_layers).unwrap();
    let mut seq_prompt_sink = HostVecSink {
        aux_dim,
        rows: Vec::new(),
    };
    sess_audit
        .prefill_tokens_with_aux(&prose_prompt, Some(&mut seq_prompt_sink))
        .unwrap();
    seq_taps_rows.extend_from_slice(&seq_prompt_sink.rows);
    for &t in &audit_gen[..audit_gen.len() - 1] {
        sess_audit.forward_token(t, false).unwrap();
        seq_taps_rows.extend_from_slice(sess_audit.verify_aux_hidden(0));
    }
    assert_eq!(seq_taps_rows.len(), live_taps_rows.len());

    eprintln!(
        "\n=== (b1) Live-loop taps vs plain sequential-decode taps (prose 64 tok, {} total rows, {} rounds) ===",
        audit_full_seq.len(),
        round_records.len()
    );
    let mut seq_max_err_all = 0.0f32;
    for (ti, &layer_id) in tap_layers.iter().enumerate() {
        let mut live_l = Vec::with_capacity(audit_full_seq.len() * hs);
        let mut seq_l = Vec::with_capacity(audit_full_seq.len() * hs);
        let mut max_err = 0.0f32;
        for p in 0..audit_full_seq.len() {
            let lv = &live_taps_rows[p * aux_dim + ti * hs..p * aux_dim + (ti + 1) * hs];
            let sv = &seq_taps_rows[p * aux_dim + ti * hs..p * aux_dim + (ti + 1) * hs];
            live_l.extend_from_slice(lv);
            seq_l.extend_from_slice(sv);
            for (&a, &b) in lv.iter().zip(sv.iter()) {
                max_err = max_err.max((a - b).abs());
            }
        }
        seq_max_err_all = seq_max_err_all.max(max_err);
        let cos = cosine_sim(&live_l, &seq_l);
        eprintln!("  layer {layer_id:2}: cos={cos:.6} max_abs_err={max_err:.6}");
        assert!(max_err < 1e-4, "live vs sequential tap layer {layer_id} max_err={max_err}");
    }
    eprintln!("  seq_max_err_all={seq_max_err_all:.6}");

    sess_audit.reset();
    let mut plain_prefill_sink = HostVecSink {
        aux_dim,
        rows: Vec::new(),
    };
    sess_audit
        .prefill_tokens_with_aux(&audit_full_seq, Some(&mut plain_prefill_sink))
        .unwrap();
    assert_eq!(plain_prefill_sink.rows.len(), live_taps_rows.len());

    eprintln!(
        "\n=== (b2) Live-loop taps vs plain tiled-prefill taps (prose 64 tok, {} total rows, {} rounds) ===",
        audit_full_seq.len(),
        round_records.len()
    );
    let mut first_bad_pos: Option<(usize, usize, f32)> = None;
    for (ti, &layer_id) in tap_layers.iter().enumerate() {
        let mut live_l = Vec::with_capacity(audit_full_seq.len() * hs);
        let mut pre_l = Vec::with_capacity(audit_full_seq.len() * hs);
        let mut max_err = 0.0f32;
        for p in 0..audit_full_seq.len() {
            let lv = &live_taps_rows[p * aux_dim + ti * hs..p * aux_dim + (ti + 1) * hs];
            let pr = &plain_prefill_sink.rows[p * aux_dim + ti * hs..p * aux_dim + (ti + 1) * hs];
            live_l.extend_from_slice(lv);
            pre_l.extend_from_slice(pr);
            let mut row_err = 0.0f32;
            for (&a, &b) in lv.iter().zip(pr.iter()) {
                row_err = row_err.max((a - b).abs());
            }
            max_err = max_err.max(row_err);
            if row_err > 0.05 && first_bad_pos.is_none() {
                first_bad_pos = Some((p, layer_id, row_err));
            }
        }
        let cos = cosine_sim(&live_l, &pre_l);
        eprintln!("  layer {layer_id:2}: cos={cos:.6} max_abs_err={max_err:.5}");
        assert!(cos > 0.999, "live vs prefill tap layer {layer_id} cos={cos}");
    }
    eprintln!("  first_bad_pos(>0.05)={first_bad_pos:?}");

    replay_drafter.reset();
    let mut replay_ingested = 0usize;
    let mut replay_matched_keep_rounds = 0usize;
    let mut replay_matched_exact_drafts = 0usize;
    let mut replay_total_keep = 0usize;
    let mut live_total_keep = 0usize;
    let mut replay_first_keep_mismatch: Option<(usize, usize, usize, usize)> = None;
    for (r_idx, (p, anchor, k, live_draft, live_keep)) in round_records.iter().enumerate() {
        while replay_ingested < *p {
            let chunk = (*p - replay_ingested).min(64);
            replay_drafter
                .ingest_aux_host(
                    replay_ingested,
                    chunk,
                    &plain_prefill_sink.rows
                        [replay_ingested * aux_dim..(replay_ingested + chunk) * aux_dim],
                )
                .unwrap();
            replay_ingested += chunk;
        }
        let mut rtoks = Vec::new();
        let mut rconf = Vec::new();
        replay_drafter.draft(*anchor, *k, &mut rtoks, &mut rconf).unwrap();
        let mut r_acc = 0usize;
        while r_acc < rtoks.len()
            && *p + 1 + r_acc < prose_prompt.len() + audit_gen.len()
            && rtoks[r_acc] == audit_gen[*p + 1 + r_acc - prose_prompt.len()]
        {
            r_acc += 1;
        }
        let r_keep = r_acc + 1;
        replay_total_keep += r_keep;
        live_total_keep += *live_keep;
        if r_keep == *live_keep {
            replay_matched_keep_rounds += 1;
        } else if replay_first_keep_mismatch.is_none() {
            replay_first_keep_mismatch = Some((r_idx, *p, *live_keep, r_keep));
        }
        if rtoks == *live_draft {
            replay_matched_exact_drafts += 1;
        }
    }
    eprintln!(
        "\n=== (a) Offline replay vs live loop (prose 64 tok): keep_matched={}/{}, exact_draft_chains={}/{}, live_keep={live_total_keep}, replay_keep={replay_total_keep}, first_keep_mismatch={replay_first_keep_mismatch:?} ===",
        replay_matched_keep_rounds,
        round_records.len(),
        replay_matched_exact_drafts,
        round_records.len()
    );
    assert_eq!(
        replay_total_keep, live_total_keep,
        "offline replay total keep != live loop"
    );
    assert_eq!(
        replay_matched_keep_rounds,
        round_records.len(),
        "offline replay keep mismatch: {replay_first_keep_mismatch:?}"
    );

    let first64_fix_end = (prose_prompt.len() + 64).min(prose_fix_seq.len());
    let mut fix64_match_prefix = 0usize;
    while fix64_match_prefix < audit_gen.len()
        && prose_prompt.len() + fix64_match_prefix < prose_fix_seq.len()
        && audit_gen[fix64_match_prefix] == prose_fix_seq[prose_prompt.len() + fix64_match_prefix]
    {
        fix64_match_prefix += 1;
    }
    let (fix64_res, _) = eval_gpu_horizons_cached(
        &mut replay_drafter,
        prose_prompt.len(),
        &prose_fix_seq[..first64_fix_end],
        &prose_fix_taps,
        &[7],
    );
    eprintln!(
        "  [prose first-64 comparison] live_Q4={:.3} ({}/{}), fixture_BF16_first64={:.3} ({}/{}), Q4_vs_BF16_common_prefix={fix64_match_prefix}/64 tok",
        live_total_keep as f64 / round_records.len().max(1) as f64,
        live_total_keep,
        round_records.len(),
        fix64_res[0].2,
        fix64_res[0].0,
        fix64_res[0].1
    );

    eprintln!("\n=== LFM3-1.7B E2E (4 prompts x {n_gen} new tokens, k=3, 7, 15, Q4_G32) ===");
    sess_plain.reset();
    sess_plain.prefill_tokens(&prose_prompt).unwrap();
    let _ = sess_plain.forward_token_argmax(argmax_slice(&sess_plain.logits)).unwrap();

    for (fname, fpath) in &fixtures {
        let st_f = SafetensorsFile::open(fpath).unwrap();
        let prompt: Vec<u32> = read_st_i32(&st_f, "prompt_ids").iter().map(|&x| x as u32).collect();

        sess_plain.reset();
        sess_plain.prefill_tokens(&prompt).unwrap();
        let mut ptok = argmax_slice(&sess_plain.logits);
        let mut plain_out = vec![ptok];
        let t_plain = Instant::now();
        while plain_out.len() < n_gen {
            ptok = sess_plain.forward_token_argmax(ptok).unwrap();
            plain_out.push(ptok);
        }
        let plain_s = t_plain.elapsed().as_secs_f64();
        let plain_tps = (plain_out.len() - 1) as f64 / plain_s;
        eprintln!(
            "  [{fname:5} PLAIN] {n_gen} tok in {:.1} ms  ({plain_tps:.1} tok/s)",
            plain_s * 1e3
        );

        let mut seq_replay_taps: Vec<f32> = Vec::with_capacity((prompt.len() + plain_out.len() - 1) * aux_dim);
        sess_audit.reset();
        sess_audit.set_aux_host_readback(true);
        sess_audit.set_aux_hidden_layers(&tap_layers).unwrap();
        let mut pr_sink = HostVecSink {
            aux_dim,
            rows: Vec::new(),
        };
        sess_audit
            .prefill_tokens_with_aux(&prompt, Some(&mut pr_sink))
            .unwrap();
        seq_replay_taps.extend_from_slice(&pr_sink.rows);
        for &t in &plain_out[..plain_out.len() - 1] {
            sess_audit.forward_token(t, false).unwrap();
            seq_replay_taps.extend_from_slice(sess_audit.verify_aux_hidden(0));
        }

        for &k_cfg in &[3usize, 7, 15] {
            sess_spec.reset();
            drafter.reset();
            sess_spec.set_aux_host_readback(false);
            sess_spec.set_aux_hidden_layers(&tap_layers).unwrap();
            sess_spec
                .prefill_tokens_with_aux(&prompt, Some(&mut drafter))
                .unwrap();

            let mut cur = argmax_slice(&sess_spec.logits);
            let mut spec_out = vec![cur];
            let mut rounds = 0usize;
            let mut draft_s = 0.0f64;
            let mut verify_s = 0.0f64;
            let mut commit_s = 0.0f64;
            let mut live_rounds: Vec<(usize, u32, usize, usize)> = Vec::new();
            let t_net = Instant::now();
            while spec_out.len() < n_gen {
                let rem = n_gen - spec_out.len();
                let k = k_cfg.min(rem);
                let pos_before = sess_spec.pos;
                let td = Instant::now();
                drafter.draft(cur, k, &mut dtoks, &mut dconf).unwrap();
                draft_s += td.elapsed().as_secs_f64();

                vbatch.clear();
                vbatch.push(cur);
                vbatch.extend_from_slice(&dtoks);
                let tv = Instant::now();
                sess_spec.forward_verify_argmax(&vbatch, &mut vids).unwrap();
                verify_s += tv.elapsed().as_secs_f64();

                let outcome = verify_draft_ids_eos(&dtoks, &vids[..dtoks.len() + 1], &[]);
                let tc = Instant::now();
                sess_spec
                    .commit_verify(vbatch.len(), outcome.keep_tokens)
                    .unwrap();
                let view = sess_spec.verify_aux_hidden_device().unwrap();
                drafter
                    .defer_device_aux(pos_before, outcome.keep_tokens, view)
                    .unwrap();
                commit_s += tc.elapsed().as_secs_f64();

                live_rounds.push((pos_before, cur, k, outcome.keep_tokens));
                rounds += 1;
                for &et in &outcome.emitted {
                    if spec_out.len() < n_gen {
                        spec_out.push(et);
                    }
                    cur = et;
                }
            }
            let net_s = t_net.elapsed().as_secs_f64();
            let net_tps = (spec_out.len() - 1) as f64 / net_s;
            let tpr = (spec_out.len() - 1) as f64 / rounds.max(1) as f64;

            if spec_out != plain_out {
                let diff_pos = spec_out
                    .iter()
                    .zip(plain_out.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                panic!(
                    "LFM3 {fname} k={k_cfg}: SPEC ON != SPEC OFF at pos {diff_pos}: spec={} plain={}",
                    spec_out[diff_pos], plain_out[diff_pos]
                );
            }

            if k_cfg == 7 {
                replay_drafter.reset();
                let mut r_ing = 0usize;
                let mut r_keep_sum = 0usize;
                let mut l_keep_sum = 0usize;
                let mut r_mismatch = 0usize;
                for &(p, anchor, k, l_keep) in &live_rounds {
                    while r_ing < p {
                        let chunk = (p - r_ing).min(64);
                        replay_drafter
                            .ingest_aux_host(
                                r_ing,
                                chunk,
                                &seq_replay_taps[r_ing * aux_dim..(r_ing + chunk) * aux_dim],
                            )
                            .unwrap();
                        r_ing += chunk;
                    }
                    let mut rtoks = Vec::new();
                    let mut rconf = Vec::new();
                    replay_drafter.draft(anchor, k, &mut rtoks, &mut rconf).unwrap();
                    let mut acc = 0usize;
                    while acc < rtoks.len()
                        && p + 1 + acc - prompt.len() < plain_out.len()
                        && rtoks[acc] == plain_out[p + 1 + acc - prompt.len()]
                    {
                        acc += 1;
                    }
                    let r_keep = acc + 1;
                    r_keep_sum += r_keep;
                    l_keep_sum += l_keep;
                    if r_keep != l_keep {
                        r_mismatch += 1;
                    }
                }
                assert_eq!(
                    r_mismatch, 0,
                    "LFM3 {fname} k=7 offline replay keep {r_keep_sum} != live {l_keep_sum} (mismatched rounds={r_mismatch})"
                );
                assert_eq!(r_keep_sum, l_keep_sum);
            }

            eprintln!(
                "  [{fname:5} k={k_cfg:2}] {net_tps:5.1} tok/s ({:.2}x vs plain) | {tpr:.3} tok/rnd ({rounds:3} rds) | draft={:.1}ms verify={:.1}ms commit={:.1}ms tot={:.1}ms | exact=true",
                net_tps / plain_tps,
                draft_s * 1e3,
                verify_s * 1e3,
                commit_s * 1e3,
                net_s * 1e3
            );
        }
    }
}

#[test]
#[ignore]
fn real_qwen4_moe_dflash2_radixark_e2e() {
    let pack = "/srv/data/models/aegon/packs/hf-wave2/Qwen4-35B-A3B-aegon/Qwen4-35B-A3B-q2_m.aegon";
    let draft_hf = "/srv/code/aegon/.local/models/hf/Qwen4-35B-A3B-Dflash2";
    let fixtures = [
        ("prose", "/srv/code/aegon/.local/missions/dflash2/ref/qwen4_radixark_prose_1.safetensors"),
        ("code", "/srv/code/aegon/.local/missions/dflash2/ref/qwen4_radixark_code_1.safetensors"),
    ];
    assert!(Path::new(pack).is_file(), "missing {pack}");
    assert!(Path::new(draft_hf).is_dir(), "missing {draft_hf}");

    let max_ctx = 1024usize;
    let n_gen = 96usize;
    let ws = WeightSource::open(Path::new(pack)).expect("open qwen4 q2_m");
    let model = Arc::new(Qwen4MoeVulkanModel::load(ws, max_ctx).expect("load qwen4 vk model"));
    let mut drafter = DFlashVulkanDrafter::load_for_qwen4_moe(
        draft_hf,
        Arc::clone(&model),
        DFlashGpuQuant::Q4G32,
        max_ctx,
        8,
    )
    .expect("load radixark for qwen4_moe");
    let tap_layers = drafter.cfg.tap_input_layers();
    assert_eq!(tap_layers, vec![20, 24, 28, 32, 36]);

    let mut sess = Qwen4MoeVulkanSession::new_with_speculative(Arc::clone(&model), max_ctx, 8, true)
        .expect("qwen4 vk session");
    assert!(sess.supports_aux_hidden());
    assert!(sess.can_speculative_verify(8));

    eprintln!(
        "\n=== Qwen4-35B-A3B q2_m + RadixArk DFlash2 Q4 E2E (zero-copy shared head, dev_wt={:.1} MiB, host_sel={:.1} MiB, {n_gen} new tokens, k=1, 3, 7) ===",
        drafter.device_weight_bytes() as f64 / (1024.0 * 1024.0),
        drafter.host_selector_bytes() as f64 / (1024.0 * 1024.0),
    );

    let (mut dtoks, mut dconf, mut vbatch) = (Vec::new(), Vec::new(), Vec::new());
    let mut v_logits: Vec<Vec<f32>> = Vec::new();
    let mut vids: Vec<u32> = Vec::new();

    for (fname, fpath) in &fixtures {
        let st_f = SafetensorsFile::open(fpath).unwrap();
        let prompt: Vec<u32> = read_st_i32(&st_f, "prompt_ids").iter().map(|&x| x as u32).collect();

        sess.set_aux_hidden_layers(&[]).unwrap();
        sess.reset();
        sess.prefill_tokens(&prompt).unwrap();
        let mut ptok = argmax_slice(&sess.logits);
        let mut plain_out = vec![ptok];
        let t_plain = Instant::now();
        while plain_out.len() < n_gen {
            sess.forward_token(ptok, true).unwrap();
            ptok = argmax_slice(&sess.logits);
            plain_out.push(ptok);
        }
        let plain_s = t_plain.elapsed().as_secs_f64();
        let plain_tps = (plain_out.len() - 1) as f64 / plain_s;
        eprintln!(
            "  [{fname:5} PLAIN] {n_gen} tok in {:.1} ms  ({plain_tps:.2} tok/s)",
            plain_s * 1e3
        );

        for &k_cfg in &[1usize, 3, 7] {
            sess.reset();
            drafter.reset();
            sess.set_aux_host_readback(false);
            sess.set_aux_hidden_layers(&tap_layers).unwrap();
            sess.prefill_tokens_with_aux(&prompt, Some(&mut drafter))
                .unwrap();
            assert_eq!(drafter.ctx_len(), prompt.len());

            let mut cur = argmax_slice(&sess.logits);
            let mut spec_out = vec![cur];
            let mut rounds = 0usize;
            let mut draft_s = 0.0f64;
            let mut verify_s = 0.0f64;
            let mut commit_s = 0.0f64;
            let t_net = Instant::now();
            while spec_out.len() < n_gen {
                let rem = n_gen - spec_out.len();
                let k = k_cfg.min(rem);
                let pos_before = sess.pos;
                let td = Instant::now();
                drafter.draft(cur, k, &mut dtoks, &mut dconf).unwrap();
                draft_s += td.elapsed().as_secs_f64();

                vbatch.clear();
                vbatch.push(cur);
                vbatch.extend_from_slice(&dtoks);
                let tv = Instant::now();
                sess.forward_verify_batch(&vbatch, &mut v_logits).unwrap();
                vids.clear();
                for row in &v_logits {
                    vids.push(argmax_slice(row));
                }
                verify_s += tv.elapsed().as_secs_f64();

                let outcome = verify_draft_ids_eos(&dtoks, &vids[..dtoks.len() + 1], &[]);
                let tc = Instant::now();
                sess.commit_verify(vbatch.len(), outcome.keep_tokens).unwrap();
                let view = sess.verify_aux_hidden_device().unwrap();
                drafter
                    .defer_device_aux(pos_before, outcome.keep_tokens, view)
                    .unwrap();
                commit_s += tc.elapsed().as_secs_f64();

                rounds += 1;
                for &et in &outcome.emitted {
                    if spec_out.len() < n_gen {
                        spec_out.push(et);
                    }
                    cur = et;
                }
            }
            let net_s = t_net.elapsed().as_secs_f64();
            let net_tps = (spec_out.len() - 1) as f64 / net_s;
            let tpr = (spec_out.len() - 1) as f64 / rounds.max(1) as f64;

            if spec_out != plain_out {
                let diff_pos = spec_out
                    .iter()
                    .zip(plain_out.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                panic!(
                    "Qwen4 {fname} k={k_cfg}: SPEC ON != SPEC OFF at pos {diff_pos}: spec={} plain={}",
                    spec_out[diff_pos], plain_out[diff_pos]
                );
            }
            eprintln!(
                "  [{fname:5} k={k_cfg}] {net_tps:6.2} tok/s ({:.2}x vs plain) | {tpr:.3} tok/rnd ({rounds:3} rds) | draft={:.1}ms verify={:.1}ms commit={:.1}ms tot={:.1}ms | exact=true",
                net_tps / plain_tps,
                draft_s * 1e3,
                verify_s * 1e3,
                commit_s * 1e3,
                net_s * 1e3
            );
        }
    }
}

#[test]
#[ignore]
fn real_qwen4_dflash2_checkpoints_gpu_vs_cpu() {
    let q4_aegon = "/srv/code/aegon/.local/models/qwen4-35b-a3b-q2g64-a4k.aegon";
    let checkpoints = [
        ("RadixArk", "/srv/code/aegon/.local/models/hf/Qwen4-35B-A3B-Dflash2"),
        ("RedHatAI", "/srv/code/aegon/.local/models/hf/Qwen4-35B-A3B-speculator.dflash2"),
    ];
    assert!(Path::new(q4_aegon).is_file(), "missing {q4_aegon}");

    let vk = Arc::new(aegon_vulkan::vk::VkContext::new().expect("vk context"));
    let ws = WeightSource::open(Path::new(q4_aegon)).expect("open qwen4 aegon");
    let q4_cfg = ws.load_qwen4_moe_config().expect("qwen4 config");

    for (name, dir) in &checkpoints {
        assert!(Path::new(dir).is_dir(), "missing {dir}");
        let loader = DFlashLoader::open(dir).expect("open qwen4 drafter");
        loader.cfg().validate_against_qwen4_moe(&q4_cfg).expect("validate against qwen4");

        for (gpu_q, cpu_q) in [
            (DFlashGpuQuant::Q8G32, DFlashQuantFormat::Q8G32),
            (DFlashGpuQuant::Q4G32, DFlashQuantFormat::Q4G32),
        ] {
            let ws_g = WeightSource::open(Path::new(q4_aegon)).unwrap();
            let mut gpu = DFlashVulkanDrafter::load_for_qwen4_weight_source(
                dir,
                Arc::clone(&vk),
                ws_g,
                gpu_q,
                2100,
                8,
            )
            .expect("load qwen4 gpu drafter");
            let ws_c = WeightSource::open(Path::new(q4_aegon)).unwrap();
            let mut cpu = DFlashCpuDrafter::from_loader(
                &loader,
                DSparkTargetHead::from_weight_source(ws_c),
                cpu_q,
                2100,
                16,
            )
            .expect("load qwen4 cpu drafter");

            let aux_dim = loader.cfg().aux_dim();
            let mut seed = 0x5177_4040u64;
            let p_test = 2060usize;
            let aux = mk_f32_vec(&mut seed, p_test * aux_dim, 0.25);

            gpu.ingest_aux_host(0, 32, &aux[..32 * aux_dim]).unwrap();
            cpu.ingest_aux_context(0, 32, &aux[..32 * aux_dim]).unwrap();
            let det_g32 = gpu.draft_detailed(42, 7).unwrap();
            let det_c32 = cpu.draft_detailed(42, 7).unwrap();
            let h_cos_32 = cosine_sim(&det_g32.hidden, &det_c32.hidden);
            let hs = loader.cfg().hidden_size;
            let row_cos32: Vec<f64> = (0..loader.cfg().block_size)
                .map(|r| cosine_sim(&det_g32.hidden[r * hs..(r + 1) * hs], &det_c32.hidden[r * hs..(r + 1) * hs]))
                .collect();

            gpu.ingest_aux_host(32, p_test - 32, &aux[32 * aux_dim..]).unwrap();
            cpu.ingest_aux_context(32, p_test - 32, &aux[32 * aux_dim..]).unwrap();
            let det_g = gpu.draft_detailed(42, 7).unwrap();
            let det_c = cpu.draft_detailed(42, 7).unwrap();
            let h_cos = cosine_sim(&det_g.hidden, &det_c.hidden);

            let (mut pt, mut pc) = (Vec::new(), Vec::new());
            for _ in 0..20 {
                gpu.draft(42, 7, &mut pt, &mut pc).unwrap();
            }
            let iters = 20usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                gpu.draft(42, 7, &mut pt, &mut pc).unwrap();
            }
            let ms_k7 = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            for _ in 0..5 {
                gpu.draft(42, 3, &mut pt, &mut pc).unwrap();
            }
            let t1 = Instant::now();
            for _ in 0..iters {
                gpu.draft(42, 3, &mut pt, &mut pc).unwrap();
            }
            let ms_k3 = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let prof7 = gpu.draft_profiled(42, 7, &mut pt, &mut pc).unwrap();
            eprintln!(
                "[Qwen4 {name} {} P=32/{p_test} causal={} hd={}] h_cos32={h_cos_32:.5} rows32={:.4?} h_cos={h_cos:.5} gpu_toks={:?} cpu_toks={:?} ms(k=3)={ms_k3:.2} ms(k=7)={ms_k7:.2} prof7(L={:.2} H={:.2} S={:.2}) dev_wt={:.1} MiB host_sel={:.1} MiB",
                gpu_q.as_str(),
                loader.cfg().block_causal,
                loader.cfg().head_dim,
                row_cos32,
                det_g.tokens,
                det_c.tokens,
                prof7.layers_ms,
                prof7.head_topk_ms,
                prof7.selector_ms,
                gpu.device_weight_bytes() as f64 / (1024.0 * 1024.0),
                gpu.host_selector_bytes() as f64 / (1024.0 * 1024.0),
            );
            assert!(h_cos > 0.985, "Qwen4 {name} {} P={p_test} h_cos={h_cos}", gpu_q.as_str());
        }
    }
}
