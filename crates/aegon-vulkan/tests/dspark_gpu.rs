use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
use aegon_core::dspark::{AuxHiddenChunk, AuxHiddenSink};
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::handoff::{HandoffState, KvStateHandoff, LayerState};
use aegon_core::json::parse_json;
use aegon_core::mtp::verify_draft_ids_eos;
use aegon_core::tokenizer::{AegonTokenizer, PreTokenizer};
use aegon_core::weights::WeightSource;
use aegon_cpu::dspark::{DSparkCpuDrafter, DSparkQuantFormat, DSparkTargetHead};
use aegon_vulkan::{
    DSparkGpuQuant, DSparkGpuTiming, DSparkVulkanDrafter, Qwen35VulkanModel, Qwen35VulkanSession,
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

fn write_safetensors_f32(path: &Path, tensors: &[(&str, &[usize], Vec<f32>)]) {
    let mut header = String::from("{");
    let mut data = Vec::<u8>::new();
    for (i, (name, shape, vals)) in tensors.iter().enumerate() {
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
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
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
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

fn read_f32_file(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Synthetic end-to-end GPU test for:
/// 1. `Qwen35VulkanSession` aux-hidden tap (chunked prefill > 64 tok + verify B=1..=8 vs sequential,
///    and zero-cost disable `&[]`).
/// 2. `DSparkVulkanDrafter` lazy KV allocation, `<= 112 MiB` slab bound, `DeviceBuffer` prefill
///    streaming == `HostF32` ingest, `defer_device_aux` == immediate `ingest_aux_device`,
///    `rollback(pos)` + `reset()`, non-neox RoPE, and tight parity against `DSparkCpuDrafter` Q8.
#[test]
fn synthetic_aux_tap_and_dspark_gpu_lifecycle() {
    let (hs, inter, nh, nkv, hd, vocab, conv_k) = (128usize, 256usize, 2usize, 2usize, 64usize, 128usize, 3usize);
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

    let mut seed = 0x5EED_D59Au64;
    let next_f = |s: &mut u64| -> f32 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.25
    };
    let mk_f32_vec = |s: &mut u64, n: usize| -> Vec<f32> { (0..n).map(|_| next_f(s)).collect() };
    let mk_bf16_bytes = |s: &mut u64, n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|_| ((next_f(s).to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    };
    let mk_f32_bytes = |s: &mut u64, n: usize| -> Vec<u8> {
        (0..n).flat_map(|_| next_f(s).to_le_bytes()).collect()
    };
    let ones_bytes = |n: usize| -> Vec<u8> {
        (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
    };

    let tmp_root = std::env::temp_dir().join(format!("aegon_vk_dspark_synth_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_root);
    std::fs::create_dir_all(&tmp_root).unwrap();
    let target_path = tmp_root.join("target.aegon");
    let draft_dir = tmp_root.join("dspark_dir");
    std::fs::create_dir_all(&draft_dir).unwrap();

    let dummy_tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: std::collections::HashMap::new(),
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
        &target_path,
        ArchId::GqaDense,
        &target_cfg.to_json_bytes(),
        &dummy_tok.to_bytes(),
    )
    .unwrap();
    wr.add_tensor("token_embd.weight", DType::BF16, &[vocab as u64, hs as u64], &mk_bf16_bytes(&mut seed, vocab * hs)).unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
    for (l, &k) in layer_kinds.iter().enumerate() {
        wr.add_tensor(&format!("blk.{l}.attn_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.post_attention_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
        if k == DenseLayerKind::ShortConv {
            wr.add_tensor(&format!("blk.{l}.shortconv.in_proj.weight"), DType::BF16, &[(3 * hs) as u64, hs as u64], &mk_bf16_bytes(&mut seed, 3 * hs * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.shortconv.out_proj.weight"), DType::BF16, &[hs as u64, hs as u64], &mk_bf16_bytes(&mut seed, hs * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.shortconv.conv.weight"), DType::F32, &[hs as u64, conv_k as u64], &mk_f32_bytes(&mut seed, hs * conv_k)).unwrap();
        } else {
            wr.add_tensor(&format!("blk.{l}.attn_q.weight"), DType::BF16, &[q_dim as u64, hs as u64], &mk_bf16_bytes(&mut seed, q_dim * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k.weight"), DType::BF16, &[kv_dim as u64, hs as u64], &mk_bf16_bytes(&mut seed, kv_dim * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_v.weight"), DType::BF16, &[kv_dim as u64, hs as u64], &mk_bf16_bytes(&mut seed, kv_dim * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_output.weight"), DType::BF16, &[hs as u64, q_dim as u64], &mk_bf16_bytes(&mut seed, hs * q_dim)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_q_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
        }
        wr.add_tensor(&format!("blk.{l}.ffn_gate.weight"), DType::BF16, &[inter as u64, hs as u64], &mk_bf16_bytes(&mut seed, inter * hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_up.weight"), DType::BF16, &[inter as u64, hs as u64], &mk_bf16_bytes(&mut seed, inter * hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_down.weight"), DType::BF16, &[hs as u64, inter as u64], &mk_bf16_bytes(&mut seed, hs * inter)).unwrap();
    }
    wr.finish().unwrap();

    // Build matching 2-layer non-neox DSpark draft directory
    let rank = 64usize;
    let tap_layers = [0usize, 2, 3];
    let aux_dim = tap_layers.len() * hs;
    let draft_cfg_json = format!(
        "{{\"architectures\":[\"Lfm2DSparkDraftModel\"],\"hidden_size\":{hs},\"num_hidden_layers\":2,\"num_attention_heads\":{nh},\"num_key_value_heads\":{nkv},\"head_dim\":{hd},\"intermediate_size\":{inter},\"rms_norm_eps\":1e-5,\"vocab_size\":{vocab},\"rope_theta\":10000.0,\"block_size\":7,\"dflash_config\":{{\"mask_token_id\":127,\"target_layer_ids\":[0,2,3],\"num_target_layers\":4}},\"markov_rank\":{rank},\"rope_is_neox_style\":false,\"enable_confidence_head\":true,\"markov_head_type\":\"vanilla\"}}"
    );
    std::fs::write(draft_dir.join("config.json"), draft_cfg_json).unwrap();
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("fc.weight".into(), vec![hs, aux_dim], mk_f32_vec(&mut seed, hs * aux_dim)),
        ("hidden_norm.weight".into(), vec![hs], vec![1.0; hs]),
        ("norm.weight".into(), vec![hs], vec![1.0; hs]),
        ("markov_head.markov_w1.weight".into(), vec![vocab, rank], mk_f32_vec(&mut seed, vocab * rank)),
        ("markov_head.markov_w2.weight".into(), vec![vocab, rank], mk_f32_vec(&mut seed, vocab * rank)),
        ("confidence_head.proj.weight".into(), vec![1, hs + rank], mk_f32_vec(&mut seed, hs + rank)),
        ("confidence_head.proj.bias".into(), vec![1], vec![0.15]),
    ];
    for l in 0..2 {
        tensors.push((format!("layers.{l}.input_layernorm.weight"), vec![hs], vec![1.0; hs]));
        tensors.push((format!("layers.{l}.post_attention_layernorm.weight"), vec![hs], vec![1.0; hs]));
        tensors.push((format!("layers.{l}.self_attn.q_proj.weight"), vec![q_dim, hs], mk_f32_vec(&mut seed, q_dim * hs)));
        tensors.push((format!("layers.{l}.self_attn.k_proj.weight"), vec![kv_dim, hs], mk_f32_vec(&mut seed, kv_dim * hs)));
        tensors.push((format!("layers.{l}.self_attn.v_proj.weight"), vec![kv_dim, hs], mk_f32_vec(&mut seed, kv_dim * hs)));
        tensors.push((format!("layers.{l}.self_attn.o_proj.weight"), vec![hs, q_dim], mk_f32_vec(&mut seed, hs * q_dim)));
        tensors.push((format!("layers.{l}.self_attn.q_norm.weight"), vec![hd], vec![1.0; hd]));
        tensors.push((format!("layers.{l}.self_attn.k_norm.weight"), vec![hd], vec![1.0; hd]));
        tensors.push((format!("layers.{l}.mlp.gate_proj.weight"), vec![inter, hs], mk_f32_vec(&mut seed, inter * hs)));
        tensors.push((format!("layers.{l}.mlp.up_proj.weight"), vec![inter, hs], mk_f32_vec(&mut seed, inter * hs)));
        tensors.push((format!("layers.{l}.mlp.down_proj.weight"), vec![hs, inter], mk_f32_vec(&mut seed, hs * inter)));
    }
    let refs: Vec<(&str, &[usize], Vec<f32>)> = tensors
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.clone()))
        .collect();
    write_safetensors_f32(&draft_dir.join("model.safetensors"), &refs);

    let ws = WeightSource::open(&target_path).expect("open target");
    let model = Arc::new(Qwen35VulkanModel::load(ws, 512).expect("load vk target"));

    // --- 1. Target Aux-Hidden Tap: chunked prefill (>64 tok) + verify B=1..=8 vs sequential ---
    let prompt: Vec<u32> = (0..70).map(|i| ((i * 7 + 3) % (vocab - 1) + 1) as u32).collect();
    let verify_toks: Vec<u32> = vec![5, 9, 13, 17, 21, 25, 29, 33];

    let mut sess_seq = Qwen35VulkanSession::new(Arc::clone(&model), 512).unwrap();
    assert!(sess_seq.supports_aux_hidden());
    sess_seq.set_aux_hidden_layers(&tap_layers).unwrap();
    let mut seq_aux = Vec::with_capacity((prompt.len() + verify_toks.len()) * aux_dim);
    for &t in &prompt {
        sess_seq.forward_token(t, false).unwrap();
        seq_aux.extend_from_slice(sess_seq.verify_aux_hidden(0));
    }
    for &t in &verify_toks {
        sess_seq.forward_token(t, true).unwrap();
        seq_aux.extend_from_slice(sess_seq.verify_aux_hidden(0));
    }

    let mut sess_chk = Qwen35VulkanSession::new(Arc::clone(&model), 512).unwrap();
    sess_chk.set_aux_hidden_layers(&tap_layers).unwrap();
    let mut host_sink = HostVecSink { aux_dim, rows: Vec::new() };
    sess_chk.prefill_tokens_with_aux(&prompt, Some(&mut host_sink)).unwrap();
    assert_eq!(host_sink.rows.len(), prompt.len() * aux_dim);
    let prefill_cos = cosine_sim(&host_sink.rows, &seq_aux[..prompt.len() * aux_dim]);
    let max_prefill_err = host_sink
        .rows
        .iter()
        .zip(seq_aux[..prompt.len() * aux_dim].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_c0 = host_sink.rows[..64 * aux_dim]
        .iter()
        .zip(seq_aux[..64 * aux_dim].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_c1 = host_sink.rows[64 * aux_dim..]
        .iter()
        .zip(seq_aux[64 * aux_dim..prompt.len() * aux_dim].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[synth] prefill aux tap vs seq: cos={prefill_cos:.6}, max_err={max_prefill_err:.5} (c0={max_c0:.5}, c1={max_c1:.5})");
    assert!(
        prefill_cos > 0.9995 && max_prefill_err < 0.2,
        "chunked prefill aux tap cos={prefill_cos} max_err={max_prefill_err}"
    );

    let mut v_logits = Vec::new();
    sess_chk.forward_verify_batch(&verify_toks, &mut v_logits).unwrap();
    for j in 0..verify_toks.len() {
        let row = sess_chk.verify_aux_hidden(j);
        let ref_row = &seq_aux[(prompt.len() + j) * aux_dim..(prompt.len() + j + 1) * aux_dim];
        let vcos = cosine_sim(row, ref_row);
        let err = row.iter().zip(ref_row.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(vcos > 0.9995 && err < 0.2, "verify B=8 aux tap row {j} cos={vcos} max_err={err}");
    }

    // Disabling aux tap frees buffers & returns empty slices cleanly.
    sess_chk.set_aux_hidden_layers(&[]).unwrap();
    assert!(sess_chk.verify_aux_hidden(0).is_empty());
    assert!(sess_chk.verify_aux_hidden_device().is_none());

    // --- 2. DSparkVulkanDrafter: lazy KV, slab bound, DeviceBuffer == HostF32, defer == immediate, rollback/reset, parity vs CPU Q8 ---
    let mut gpu_dev = DSparkVulkanDrafter::load_for_target(
        &draft_dir,
        Arc::clone(&model),
        DSparkGpuQuant::Q8G32,
        512,
        2,
    )
    .expect("load gpu drafter");
    assert_eq!(gpu_dev.kv_allocated_bytes(), 0, "KV must be lazily allocated");
    assert!(
        gpu_dev.max_slab_bytes() <= 112 * 1024 * 1024,
        "slab {} exceeds 112 MiB",
        gpu_dev.max_slab_bytes()
    );
    assert!(gpu_dev.device_weight_bytes() > 0);
    assert!(gpu_dev.prefers_device_buffer());

    let mut gpu_host = DSparkVulkanDrafter::load_for_target(
        &draft_dir,
        Arc::clone(&model),
        DSparkGpuQuant::Q8G32,
        512,
        2,
    )
    .expect("load gpu drafter 2");

    // Stream via DeviceBuffer (zero host readback) on sess_dev
    let mut sess_dev = Qwen35VulkanSession::new(Arc::clone(&model), 512).unwrap();
    sess_dev.set_aux_host_readback(false);
    sess_dev.set_aux_hidden_layers(&tap_layers).unwrap();
    sess_dev.prefill_tokens_with_aux(&prompt, Some(&mut gpu_dev)).unwrap();
    assert_eq!(gpu_dev.ctx_len(), prompt.len());
    assert!(gpu_dev.kv_allocated_bytes() > 0, "KV should allocate on first ingest");

    // Ingest same aux via HostF32 on gpu_host
    gpu_host.ingest_aux_host(0, prompt.len(), &host_sink.rows).unwrap();
    assert_eq!(gpu_host.ctx_len(), prompt.len());

    let det_dev = gpu_dev.draft_detailed(42, 7).unwrap();
    let det_host = gpu_host.draft_detailed(42, 7).unwrap();
    let max_dh = det_dev
        .base_logits
        .iter()
        .zip(det_host.base_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_dh < 1e-4, "DeviceBuffer vs HostF32 base_logits diff={max_dh}");
    assert_eq!(det_dev.tokens, det_host.tokens);

    // Compare defer_device_aux (fused into draft) vs immediate ingest_aux_device
    let mut ids = Vec::new();
    sess_dev.forward_verify_argmax(&verify_toks[..4], &mut ids).unwrap();
    sess_dev.commit_verify(4, 3).unwrap();
    let view = sess_dev.verify_aux_hidden_device().expect("device view");
    gpu_dev.defer_device_aux(prompt.len(), 3, view).unwrap();
    gpu_host
        .ingest_aux_device(prompt.len(), 3, view.handle, view.byte_offset)
        .unwrap();
    assert_eq!(gpu_dev.ctx_len(), prompt.len() + 3);
    assert_eq!(gpu_host.ctx_len(), prompt.len() + 3);
    let det_fused = gpu_dev.draft_detailed(17, 7).unwrap();
    let det_imm = gpu_host.draft_detailed(17, 7).unwrap();
    let max_fi = det_fused
        .base_logits
        .iter()
        .zip(det_imm.base_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_fi < 1e-5, "deferred vs immediate device aux diff={max_fi}");
    assert_eq!(det_fused.tokens, det_imm.tokens);

    // Test rollback(prompt.len()) matches det_dev bit-for-bit
    gpu_dev.rollback(prompt.len());
    assert_eq!(gpu_dev.ctx_len(), prompt.len());
    let det_rb = gpu_dev.draft_detailed(42, 7).unwrap();
    assert_eq!(det_rb.tokens, det_dev.tokens);
    let max_rb = det_rb
        .base_logits
        .iter()
        .zip(det_dev.base_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_rb < 1e-5, "rollback base_logits diff={max_rb}");

    // Test reset() + re-ingest matches det_dev bit-for-bit
    gpu_dev.reset();
    assert_eq!(gpu_dev.ctx_len(), 0);
    gpu_dev.ingest_aux_host(0, prompt.len(), &host_sink.rows).unwrap();
    let det_rs = gpu_dev.draft_detailed(42, 7).unwrap();
    assert_eq!(det_rs.tokens, det_dev.tokens);

    // Compare GPU Q8G32 vs CPU DSparkCpuDrafter Q8G32
    let ws2 = WeightSource::open(&target_path).unwrap();
    let mut cpu_d = DSparkCpuDrafter::load(
        &draft_dir,
        DSparkTargetHead::from_weight_source(ws2),
        DSparkQuantFormat::Q8G32,
        512,
        2,
    )
    .expect("load cpu drafter");
    cpu_d.ingest_aux_context(0, prompt.len(), &host_sink.rows).unwrap();
    let det_cpu = cpu_d.draft_detailed(42, 7).unwrap();
    let cos_gpu_cpu = cosine_sim(&det_dev.base_logits, &det_cpu.base_logits);
    let max_conf_err = det_dev
        .conf_logits
        .iter()
        .zip(det_cpu.conf_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let gpu_nan = det_dev.base_logits.iter().filter(|x| !x.is_finite()).count();
    let cpu_nan = det_cpu.base_logits.iter().filter(|x| !x.is_finite()).count();
    eprintln!(
        "[synth] GPU Q8 vs CPU Q8: base_logits cos={cos_gpu_cpu:.6} (gpu_nan={gpu_nan} cpu_nan={cpu_nan} gpu0={:?} cpu0={:?}), conf_max_err={max_conf_err:.5}, gpu_toks={:?}, cpu_toks={:?}",
        &det_dev.base_logits[..4], &det_cpu.base_logits[..4], det_dev.tokens, det_cpu.tokens
    );
    // GPU target lm_chunks are Q4_G32 while CPU WeightSource reads raw BF16 directly,
    // so ~0.997 cosine similarity is expected on random synthetic weights.
    assert!(cos_gpu_cpu > 0.995, "GPU Q8 vs CPU Q8 base_logits cos={cos_gpu_cpu}");
    assert!(max_conf_err < 0.05, "GPU Q8 vs CPU Q8 conf_max_err={max_conf_err}");

    // --- 3. Split-K attention path (P = 320 > split_min = 256) vs CPU Q8 ---
    let long_p: Vec<u32> = (0..320).map(|i| ((i * 11 + 5) % (vocab - 1) + 1) as u32).collect();
    sess_dev.reset();
    gpu_dev.reset();
    sess_dev.prefill_tokens_with_aux(&long_p, Some(&mut gpu_dev)).unwrap();
    assert_eq!(gpu_dev.ctx_len(), 320);

    sess_chk.reset();
    sess_chk.set_aux_hidden_layers(&tap_layers).unwrap();
    let mut long_sink = HostVecSink { aux_dim, rows: Vec::new() };
    sess_chk.prefill_tokens_with_aux(&long_p, Some(&mut long_sink)).unwrap();
    cpu_d.reset();
    cpu_d.ingest_aux_context(0, 320, &long_sink.rows).unwrap();
    let det_gpu_320 = gpu_dev.draft_detailed(19, 7).unwrap();
    let det_cpu_320 = cpu_d.draft_detailed(19, 7).unwrap();
    let cos_320 = cosine_sim(&det_gpu_320.base_logits, &det_cpu_320.base_logits);
    assert!(cos_320 > 0.995, "split-K P=320 GPU Q8 vs CPU Q8 cos={cos_320}");

    // --- 4. Bit-exact SPEC ON vs SPEC OFF lossless parity (tokens + KV/ShortConv state + Turn 2 + reset) ---
    let mut sess_plain = Qwen35VulkanSession::new(Arc::clone(&model), 512).unwrap();
    let p1: Vec<u32> = (0..18).map(|i| ((i * 5 + 2) % (vocab - 1) + 1) as u32).collect();
    let p2: Vec<u32> = (0..10).map(|i| ((i * 9 + 7) % (vocab - 1) + 1) as u32).collect();

    let run_plain_turn = |s: &mut Qwen35VulkanSession, pr: &[u32], n_gen: usize| -> Vec<u32> {
        s.prefill_tokens(pr).unwrap();
        let mut t = argmax_slice(&s.logits);
        let mut out = vec![t];
        for _ in 1..n_gen {
            t = s.forward_token_argmax(t).unwrap();
            out.push(t);
        }
        out
    };
    let run_spec_turn = |s: &mut Qwen35VulkanSession,
                         d: &mut DSparkVulkanDrafter,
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
            if let Some(cp) = corrupt_pat[step % corrupt_pat.len()] {
                if cp < dtoks.len() {
                    dtoks[cp] = (dtoks[cp] + 1) % (vocab as u32);
                }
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
    let plain_t1 = run_plain_turn(&mut sess_plain, &p1, 24);
    let spec_t1 = run_spec_turn(&mut sess_dev, &mut gpu_dev, &p1, 24);
    assert_eq!(spec_t1, plain_t1, "Turn 1 SPEC ON != SPEC OFF");

    let mut st_plain = HandoffState::default();
    let mut st_spec = HandoffState::default();
    sess_plain.export_state(&mut st_plain).unwrap();
    sess_dev.export_state(&mut st_spec).unwrap();
    assert_handoff_state_eq("Turn 1 KV+ShortConv state", &st_plain, &st_spec);

    let plain_t2 = run_plain_turn(&mut sess_plain, &p2, 16);
    let spec_t2 = run_spec_turn(&mut sess_dev, &mut gpu_dev, &p2, 16);
    assert_eq!(spec_t2, plain_t2, "Turn 2 follow-up SPEC ON != SPEC OFF");
    sess_plain.export_state(&mut st_plain).unwrap();
    sess_dev.export_state(&mut st_spec).unwrap();
    assert_handoff_state_eq("Turn 2 KV+ShortConv state", &st_plain, &st_spec);

    // Reset + re-run Turn 1 must match bit-for-bit
    sess_dev.reset();
    gpu_dev.reset();
    let spec_t1_after_reset = run_spec_turn(&mut sess_dev, &mut gpu_dev, &p1, 24);
    assert_eq!(spec_t1_after_reset, plain_t1, "Post-reset Turn 1 SPEC ON != SPEC OFF");

    // --- 5. Q4G32 drafter exercises borrowed aux VkBuf through quant_act/verify in SyncRangeTracker ---
    let mut gpu_q4_dev = DSparkVulkanDrafter::load_for_target(
        &draft_dir,
        Arc::clone(&model),
        DSparkGpuQuant::Q4G32,
        512,
        2,
    )
    .expect("load Q4G32 gpu drafter (dev)");
    let mut gpu_q4_host = DSparkVulkanDrafter::load_for_target(
        &draft_dir,
        Arc::clone(&model),
        DSparkGpuQuant::Q4G32,
        512,
        2,
    )
    .expect("load Q4G32 gpu drafter (host)");
    sess_dev.reset();
    // count > 8 hits prepare_batch_input(&aux_ref) + dispatch_mat_gemm
    sess_dev.prefill_tokens_with_aux(&prompt, Some(&mut gpu_q4_dev)).unwrap();
    gpu_q4_host.ingest_aux_host(0, prompt.len(), &host_sink.rows).unwrap();
    // count <= 8 hits dispatch_mat_verify(&aux_ref) via both deferred and immediate paths
    let mut q4_ids = Vec::new();
    sess_dev.forward_verify_argmax(&verify_toks[..4], &mut q4_ids).unwrap();
    sess_dev.commit_verify(4, 3).unwrap();
    let q4_view = sess_dev.verify_aux_hidden_device().expect("q4 device view");
    gpu_q4_dev.defer_device_aux(prompt.len(), 3, q4_view).unwrap();
    gpu_q4_host
        .ingest_aux_device(prompt.len(), 3, q4_view.handle, q4_view.byte_offset)
        .unwrap();
    let det_q4_dev = gpu_q4_dev.draft_detailed(17, 7).unwrap();
    let det_q4_host = gpu_q4_host.draft_detailed(17, 7).unwrap();
    assert_eq!(det_q4_dev.tokens, det_q4_host.tokens);

    // --- 6. Device aux-gather buffer (stash_pending_aux across plain steps + fused wake-up + rollback) ---
    sess_dev.reset();
    gpu_q4_dev.reset();
    gpu_q4_host.reset();
    sess_dev.prefill_tokens_with_aux(&prompt, Some(&mut gpu_q4_dev)).unwrap();
    gpu_q4_host.ingest_aux_host(0, prompt.len(), &host_sink.rows).unwrap();
    let mut seq_gather_tok = argmax_slice(&sess_dev.logits);
    // Simulate 10 paused plain steps: stash_pending_aux gathers rows into device buffer without running fc+KV!
    for _ in 0..10 {
        gpu_q4_dev.stash_pending_aux().unwrap();
        let pos_before = sess_dev.pos;
        seq_gather_tok = sess_dev.forward_token_argmax(seq_gather_tok).unwrap();
        let view = sess_dev.verify_aux_hidden_device().expect("plain dev aux");
        gpu_q4_dev.defer_device_aux(pos_before, 1, view).unwrap();
        gpu_q4_host
            .ingest_aux_device(pos_before, 1, view.handle, view.byte_offset)
            .unwrap();
    }
    assert_eq!(gpu_q4_dev.gathered_aux_rows(), 9);
    assert_eq!(gpu_q4_dev.ctx_len(), prompt.len() + 10);
    // Test rollback trimming into gathered buffer
    let rb_pos = prompt.len() + 6;
    gpu_q4_dev.rollback(rb_pos);
    gpu_q4_host.rollback(rb_pos);
    assert_eq!(gpu_q4_dev.ctx_len(), rb_pos);
    assert_eq!(gpu_q4_dev.gathered_aux_rows(), 6);
    // Wake-up draft() fuses the 6 gathered rows into one submission and matches immediate ingest!
    let det_g_dev = gpu_q4_dev.draft_detailed(seq_gather_tok, 7).unwrap();
    let det_g_host = gpu_q4_host.draft_detailed(seq_gather_tok, 7).unwrap();
    assert_eq!(gpu_q4_dev.gathered_aux_rows(), 0);
    assert_eq!(det_g_dev.tokens, det_g_host.tokens);
    let max_gd = det_g_dev
        .base_logits
        .iter()
        .zip(det_g_host.base_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_gd < 1e-4, "gathered aux wake-up base_logits diff={max_gd}");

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
                assert_eq!(da.conv.len(), db.conv.len(), "{label} L{l} conv len");
                for (i, (&x, &y)) in da.conv.iter().zip(db.conv.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} L{l} conv[{i}] {x} != {y}");
                }
                assert_eq!(da.s.len(), db.s.len(), "{label} L{l} s len");
                for (i, (&x, &y)) in da.s.iter().zip(db.s.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} L{l} s[{i}] {x} != {y}");
                }
            }
            (LayerState::None, LayerState::None) => {}
            _ => panic!("{label} L{l}: mismatched LayerState variants"),
        }
    }
}

struct RealPair {
    name: &'static str,
    target_aegon: &'static str,
    draft_hf: &'static str,
    ref_stem: &'static str,
}

const REAL_PAIRS: &[RealPair] = &[
    RealPair {
        name: "MiniCPM5-2B",
        target_aegon: "/srv/code/aegon/.local/models/minicpm5-2b-q4.aegon",
        draft_hf: "/srv/code/aegon/.local/models/hf/MiniCPM5-2B-DSpark",
        ref_stem: "/srv/code/aegon/.local/missions/model-expansion/ref/dspark/ref/minicpm5-2b",
    },
    RealPair {
        name: "MiniCPM5-15B-A2.5B",
        target_aegon: "/srv/code/aegon/.local/models/minicpm5-15b-q3m.aegon",
        draft_hf: "/srv/code/aegon/.local/models/hf/MiniCPM5-15B-A2.5B-DSpark",
        ref_stem: "/srv/code/aegon/.local/missions/model-expansion/ref/dspark/ref/minicpm5-15b",
    },
    RealPair {
        name: "LFM2.5-8B-A1B",
        target_aegon: "/srv/code/aegon/.local/models/lfm2.5-8b-q4.aegon",
        draft_hf: "/srv/code/aegon/.local/models/hf/LFM2.5-8B-A1B-DSpark",
        ref_stem: "/srv/code/aegon/.local/missions/model-expansion/ref/dspark/ref/lfm2.5-8b",
    },
    RealPair {
        name: "LFM3-1.7B",
        target_aegon: "/srv/code/aegon/.local/models/lfm3-1.7b-q4.aegon",
        draft_hf: "/srv/code/aegon/.local/models/hf/LFM3-1.7B-DSpark",
        ref_stem: "/srv/code/aegon/.local/missions/lfm3-dflash2/ref/lfm3-1.7b-dspark",
    },
];

struct RefCase {
    name: String,
    prompt_len: usize,
    seq: Vec<u32>,
    round0_anchor: u32,
    round0_draft: Vec<u32>,
    round0_conf: Vec<f32>,
    ref_tok_per_round: f64,
}

fn load_ref_cases(ref_stem: &str) -> (usize, Vec<usize>, Vec<RefCase>) {
    let json_path = format!("{ref_stem}.json");
    let bytes = std::fs::read(&json_path).unwrap_or_else(|e| panic!("read {json_path}: {e}"));
    let root = parse_json(&bytes).expect("parse ref json");
    let cfg = root.get("config").expect("config");
    let gamma = cfg.get("gamma").and_then(|v| v.as_usize()).unwrap();
    let tap_layers: Vec<usize> = cfg
        .get("target_layer_ids")
        .and_then(|v| v.as_arr())
        .unwrap()
        .iter()
        .map(|v| v.as_usize().unwrap())
        .collect();
    let cases_obj = root.get("cases").expect("cases");
    let mut out = Vec::new();
    for cname in ["math", "code", "general"] {
        let c = cases_obj.get(cname).expect(cname);
        let prompt_len = c.get("prompt_len").and_then(|v| v.as_usize()).unwrap();
        let seq: Vec<u32> = c
            .get("seq")
            .and_then(|v| v.as_arr())
            .unwrap()
            .iter()
            .map(|v| v.as_usize().unwrap() as u32)
            .collect();
        let r0 = &c.get("rounds").and_then(|v| v.as_arr()).unwrap()[0];
        let round0_anchor = r0.get("anchor").and_then(|v| v.as_usize()).unwrap() as u32;
        let round0_draft: Vec<u32> = r0
            .get("draft")
            .and_then(|v| v.as_arr())
            .unwrap()
            .iter()
            .map(|v| v.as_usize().unwrap() as u32)
            .collect();
        let round0_conf: Vec<f32> = r0
            .get("conf")
            .and_then(|v| v.as_arr())
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let ref_tok_per_round = c.get("tokens_per_round").and_then(|v| v.as_f64()).unwrap();
        out.push(RefCase {
            name: cname.to_string(),
            prompt_len,
            seq,
            round0_anchor,
            round0_draft,
            round0_conf,
            ref_tok_per_round,
        });
    }
    (gamma, tap_layers, out)
}

fn run_real_pair(pair: &RealPair) {
    assert!(
        Path::new(pair.target_aegon).is_file(),
        "missing target {}",
        pair.target_aegon
    );
    assert!(
        Path::new(pair.draft_hf).is_dir(),
        "missing draft {}",
        pair.draft_hf
    );

    let (gamma, tap_layers, cases) = load_ref_cases(pair.ref_stem);
    let ref_aux = read_f32_file(Path::new(&format!("{}.aux.f32", pair.ref_stem)));
    let ref_base = read_f32_file(Path::new(&format!("{}.base.f32", pair.ref_stem)));

    let max_ctx = 2048usize;
    let ws = WeightSource::open(Path::new(pair.target_aegon)).expect("open target");
    let model = Arc::new(Qwen35VulkanModel::load(ws, max_ctx).expect("load vk target"));
    let eos_ids = model.cfg.eos_token_ids.clone();
    let max_k = gamma.min(7); // target verify batch VMAX=8 -> k <= 7

    eprintln!("\n==================== {} ====================", pair.name);
    eprintln!(
        "target={} draft={} gamma={} verify_k={} tap_layers={:?}",
        pair.target_aegon, pair.draft_hf, gamma, max_k, tap_layers
    );

    // 1. Plain baseline (SPEC OFF, aux tap DISABLED) across the 3 prompts (160 tokens each)
    let mut sess_plain = Qwen35VulkanSession::new(Arc::clone(&model), max_ctx).unwrap();
    let mut baseline_seqs: Vec<Vec<u32>> = Vec::new();
    let mut baseline_toks_s: Vec<f64> = Vec::new();
    let gen_tokens = 160usize;
    // Warmup 1 step so GPU clocks/caches settle
    sess_plain.prefill_tokens(&cases[0].seq[..cases[0].prompt_len]).unwrap();
    let _ = sess_plain.forward_token_argmax(cases[0].round0_anchor).unwrap();
    sess_plain.reset();

    for c in &cases {
        sess_plain.reset();
        let prompt = &c.seq[..c.prompt_len];
        sess_plain.prefill_tokens(prompt).unwrap();
        let mut tok = argmax_slice(&sess_plain.logits);
        let mut emitted = vec![tok];
        let t0 = Instant::now();
        while emitted.len() < gen_tokens && !eos_ids.contains(&tok) {
            tok = sess_plain.forward_token_argmax(tok).unwrap();
            emitted.push(tok);
        }
        let dt = t0.elapsed().as_secs_f64();
        let tps = (emitted.len().saturating_sub(1)) as f64 / dt;
        eprintln!(
            "  [PLAIN] {:7} gen={} tok  {:.2} tok/s  ({:.2} ms/tok)",
            c.name,
            emitted.len(),
            tps,
            dt * 1e3 / (emitted.len().saturating_sub(1).max(1) as f64)
        );
        baseline_seqs.push(emitted);
        baseline_toks_s.push(tps);
    }

    // 2. Test BOTH Q4G32 (default) and Q8G32
    for quant in [DSparkGpuQuant::Q4G32, DSparkGpuQuant::Q8G32] {
        let mut drafter = DSparkVulkanDrafter::load_for_target(
            pair.draft_hf,
            Arc::clone(&model),
            quant,
            max_ctx,
            4,
        )
        .expect("load gpu drafter");
        assert_eq!(drafter.kv_allocated_bytes(), 0, "KV must be lazy");
        assert!(
            drafter.max_slab_bytes() <= 112 * 1024 * 1024,
            "slab {} > 112 MiB",
            drafter.max_slab_bytes()
        );
        eprintln!(
            "\n  --- quant={:?}  dev_weights={:.2} MiB  max_slab={:.2} MiB  kv(2048)={:.2} MiB  kv(8192)={:.2} MiB ---",
            quant,
            drafter.device_weight_bytes() as f64 / (1024.0 * 1024.0),
            drafter.max_slab_bytes() as f64 / (1024.0 * 1024.0),
            drafter.kv_bytes_for_ctx(2048) as f64 / (1024.0 * 1024.0),
            drafter.kv_bytes_for_ctx(8192) as f64 / (1024.0 * 1024.0),
        );

        // 2a. Round-0 ref exactness on math prompt's exact BF16 ref_aux
        let p0 = cases[0].prompt_len;
        drafter.ingest_aux_host(0, p0, &ref_aux).unwrap();
        let det0 = drafter.draft_detailed(cases[0].round0_anchor, gamma).unwrap();
        let base_cos = cosine_sim(&det0.base_logits, &ref_base);
        let conf_max_err = det0
            .conf_logits
            .iter()
            .zip(cases[0].round0_conf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let conf_mean_err = det0
            .conf_logits
            .iter()
            .zip(cases[0].round0_conf.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (gamma as f32);
        let exact_tok_matches = det0
            .tokens
            .iter()
            .zip(cases[0].round0_draft.iter())
            .filter(|(a, b)| a == b)
            .count();
        let prefix_matches = det0
            .tokens
            .iter()
            .zip(cases[0].round0_draft.iter())
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "  [REF r0] base_logits cos={:.6}  conf_err(max/mean)={:.4}/{:.4}  tok_match={}/{} (prefix={})  gpu={:?}  ref={:?}",
            base_cos, conf_max_err, conf_mean_err, exact_tok_matches, gamma, prefix_matches, det0.tokens, cases[0].round0_draft
        );
        let min_cos = if quant == DSparkGpuQuant::Q8G32 { 0.985 } else { 0.97 };
        assert!(base_cos > min_cos, "round-0 base_logits cosine too low: {base_cos} (min {min_cos})");

        // 2b. Full rollout with OWN Vulkan target tap (DeviceBuffer zero-readback + fused draft)
        let mut sess_spec = Qwen35VulkanSession::new(Arc::clone(&model), max_ctx).unwrap();
        sess_spec.set_aux_host_readback(false);
        sess_spec.set_aux_hidden_layers(&tap_layers).unwrap();

        let mut draft_toks = Vec::with_capacity(max_k);
        let mut draft_conf = Vec::with_capacity(max_k);
        let mut v_batch = Vec::with_capacity(max_k + 1);
        let mut v_ids = Vec::with_capacity(max_k + 1);

        // Warm up drafter + target dp4a verify pipelines once before timing
        {
            let wp = &cases[0].seq[..cases[0].prompt_len.min(16)];
            sess_spec.prefill_tokens_with_aux(wp, Some(&mut drafter)).unwrap();
            let wt = argmax_slice(&sess_spec.logits);
            drafter.draft(wt, max_k, &mut draft_toks, &mut draft_conf).unwrap();
            v_batch.clear();
            v_batch.push(wt);
            v_batch.extend_from_slice(&draft_toks);
            sess_spec.forward_verify_argmax(&v_batch, &mut v_ids).unwrap();
            sess_spec.commit_verify(v_batch.len(), 1).unwrap();
            sess_spec.reset();
            drafter.reset();
        }

        let mut sum_tpr = 0.0f64;
        let mut sum_spec_tps = 0.0f64;
        let mut sum_plain_tps = 0.0f64;
        let mut prof_accum = DSparkGpuTiming::default();
        let mut prof_count = 0usize;

        for (ci, c) in cases.iter().enumerate() {
            sess_spec.reset();
            drafter.reset();
            let prompt = &c.seq[..c.prompt_len];
            sess_spec.prefill_tokens_with_aux(prompt, Some(&mut drafter)).unwrap();
            assert_eq!(drafter.ctx_len(), c.prompt_len);

            let mut tok = argmax_slice(&sess_spec.logits);
            let mut emitted = vec![tok];
            let mut rounds = 0usize;
            let mut total_draft_ms = 0.0f64;
            let mut total_verify_ms = 0.0f64;

            let t0 = Instant::now();
            while emitted.len() < gen_tokens && !eos_ids.contains(&tok) {
                let rem = gen_tokens - emitted.len();
                let k = max_k.min(rem);
                let pos_before = sess_spec.pos;

                let td = Instant::now();
                drafter.draft(tok, k, &mut draft_toks, &mut draft_conf).unwrap();
                total_draft_ms += td.elapsed().as_secs_f64() * 1e3;

                let tv = Instant::now();
                v_batch.clear();
                v_batch.push(tok);
                v_batch.extend_from_slice(&draft_toks);
                sess_spec.forward_verify_argmax(&v_batch, &mut v_ids).unwrap();
                let outcome = verify_draft_ids_eos(&draft_toks, &v_ids[..draft_toks.len() + 1], &eos_ids);
                sess_spec.commit_verify(v_batch.len(), outcome.keep_tokens).unwrap();
                let view = sess_spec.verify_aux_hidden_device().expect("dev aux view");
                drafter.defer_device_aux(pos_before, outcome.keep_tokens, view).unwrap();
                total_verify_ms += tv.elapsed().as_secs_f64() * 1e3;

                for &et in &outcome.emitted {
                    if emitted.len() < gen_tokens {
                        emitted.push(et);
                    }
                    tok = et;
                    if eos_ids.contains(&et) {
                        break;
                    }
                }
                rounds += 1;
            }
            let dt = t0.elapsed().as_secs_f64();
            let gen_step_toks = emitted.len().saturating_sub(1);
            let tpr = gen_step_toks as f64 / (rounds.max(1) as f64);
            let spec_tps = gen_step_toks as f64 / dt;
            let speedup = spec_tps / baseline_toks_s[ci];
            sum_tpr += tpr;
            sum_spec_tps += spec_tps;
            sum_plain_tps += baseline_toks_s[ci];

            // Verify 100% bit-exact lossless SPEC parity!
            assert_eq!(
                emitted, baseline_seqs[ci],
                "{} {:?} case {} SPEC ON != SPEC OFF!",
                pair.name, quant, c.name
            );

            eprintln!(
                "  [SPEC ] {:7} tpr={:.2} (ref={:.2})  {:.2} tok/s (plain={:.2}, {:.2}x)  draft={:.2}ms/rnd  verify={:.2}ms/rnd  rounds={}  LOSSLESS=PASS",
                c.name,
                tpr,
                c.ref_tok_per_round,
                spec_tps,
                baseline_toks_s[ci],
                speedup,
                total_draft_ms / (rounds.max(1) as f64),
                total_verify_ms / (rounds.max(1) as f64),
                rounds,
            );

            // Collect 5 profiled drafts (after 1st case, at current P ~ 200) for phase split,
            // re-deferring a real 4-row device aux slice each iteration so `ctx` reflects steady-state.
            if ci == 0 {
                let _ = drafter.flush_pending_aux();
                let saved_len = drafter.ctx_len();
                let view_opt = sess_spec.verify_aux_hidden_device();
                for _ in 0..5 {
                    if let Some(view) = view_opt {
                        let cnt = view.rows.min(4).min(saved_len);
                        if cnt > 0 {
                            drafter.rollback(saved_len - cnt);
                            drafter.defer_device_aux(saved_len - cnt, cnt, view).unwrap();
                        }
                    }
                    let t = drafter
                        .draft_profiled(tok, max_k, &mut draft_toks, &mut draft_conf)
                        .unwrap();
                    prof_accum.ctx_ms += t.ctx_ms;
                    prof_accum.layers_ms += t.layers_ms;
                    prof_accum.head_ms += t.head_ms;
                    prof_accum.markov_ms += t.markov_ms;
                    prof_accum.total_ms += t.total_ms;
                    prof_count += 1;
                }
            }
        }

        let n_cases = cases.len() as f64;
        let pc = prof_count.max(1) as f64;
        eprintln!(
            "  [MEAN ] {:?}: tpr={:.2}  spec={:.2} tok/s vs plain={:.2} tok/s ({:.2}x) | phase_split(ms): ctx={:.2} layers={:.2} head={:.2} markov={:.2} total={:.2}",
            quant,
            sum_tpr / n_cases,
            sum_spec_tps / n_cases,
            sum_plain_tps / n_cases,
            sum_spec_tps / sum_plain_tps,
            prof_accum.ctx_ms / pc,
            prof_accum.layers_ms / pc,
            prof_accum.head_ms / pc,
            prof_accum.markov_ms / pc,
            prof_accum.total_ms / pc,
        );

        // Teacher-forced on the reference text, full-block drafts: tokens/round is directly
        // comparable with the reference (the rollouts above follow the quantized target's own text).
        for c in &cases {
            sess_spec.reset();
            drafter.reset();
            let (mut done, mut p, mut rounds, mut full, mut full_toks) = (0usize, c.prompt_len, 0usize, 0usize, 0usize);
            while p + 1 < c.seq.len() {
                sess_spec.prefill_tokens_with_aux(&c.seq[done..p], Some(&mut drafter)).unwrap();
                done = p;
                drafter.draft(c.seq[p], gamma, &mut draft_toks, &mut draft_conf).unwrap();
                let acc = draft_toks.iter().zip(&c.seq[p + 1..]).take_while(|(a, b)| a == b).count();
                if p + 1 + gamma < c.seq.len() {
                    full += 1;
                    full_toks += acc + 1;
                }
                rounds += 1;
                p += acc + 1;
            }
            let tpr = full_toks as f64 / full.max(1) as f64;
            eprintln!("  [FORCE] {:7} tpr={:.2} (ref={:.2})  rounds={}", c.name, tpr, c.ref_tok_per_round, rounds);
        }

        // 2c. Long-context (P >= 1152), rollback, reset, and Turn-2 follow-up on Q4G32
        if quant == DSparkGpuQuant::Q4G32 {
            // Build 1152-token prompt by repeating math sequence
            let mut long_prompt = Vec::with_capacity(1152);
            while long_prompt.len() < 1152 {
                let take = (1152 - long_prompt.len()).min(cases[0].seq.len());
                long_prompt.extend_from_slice(&cases[0].seq[..take]);
            }
            let followup = &cases[1].seq[..cases[1].prompt_len];

            // Plain reference: long_prompt (32 gen) + followup (32 gen)
            sess_plain.reset();
            sess_plain.prefill_tokens(&long_prompt).unwrap();
            let mut p_tok = argmax_slice(&sess_plain.logits);
            let mut plain_t1 = vec![p_tok];
            for _ in 0..31 {
                if eos_ids.contains(&p_tok) { break; }
                p_tok = sess_plain.forward_token_argmax(p_tok).unwrap();
                plain_t1.push(p_tok);
            }
            sess_plain.prefill_tokens(followup).unwrap();
            let mut p_tok2 = argmax_slice(&sess_plain.logits);
            let mut plain_t2 = vec![p_tok2];
            for _ in 0..31 {
                if eos_ids.contains(&p_tok2) { break; }
                p_tok2 = sess_plain.forward_token_argmax(p_tok2).unwrap();
                plain_t2.push(p_tok2);
            }

            // Spec run: long_prompt (32 gen) + rollback check + flush + followup (32 gen)
            sess_spec.reset();
            drafter.reset();
            sess_spec.prefill_tokens_with_aux(&long_prompt, Some(&mut drafter)).unwrap();
            assert_eq!(drafter.ctx_len(), 1152);

            // Warm up 1 draft and average 5 profiled drafts at P=1152 for steady-state long-ctx GPU timing
            let anchor_1152 = argmax_slice(&sess_spec.logits);
            let _ = drafter.draft_profiled(anchor_1152, max_k, &mut draft_toks, &mut draft_conf).unwrap();
            let mut t_long = DSparkGpuTiming::default();
            for _ in 0..5 {
                let t = drafter
                    .draft_profiled(anchor_1152, max_k, &mut draft_toks, &mut draft_conf)
                    .unwrap();
                t_long.layers_ms += t.layers_ms / 5.0;
                t_long.head_ms += t.head_ms / 5.0;
                t_long.markov_ms += t.markov_ms / 5.0;
                t_long.total_ms += t.total_ms / 5.0;
            }

            let mut s_tok = argmax_slice(&sess_spec.logits);
            let mut spec_t1 = vec![s_tok];
            let mut long_rounds = 0usize;
            while spec_t1.len() < plain_t1.len() && !eos_ids.contains(&s_tok) {
                let rem = plain_t1.len() - spec_t1.len();
                let k = max_k.min(rem.saturating_sub(1));
                let pos_before = sess_spec.pos;
                if k == 0 {
                    drafter.flush_pending_aux().unwrap();
                    s_tok = sess_spec.forward_token_argmax(s_tok).unwrap();
                    let view = sess_spec.verify_aux_hidden_device().unwrap();
                    drafter.defer_device_aux(pos_before, 1, view).unwrap();
                    spec_t1.push(s_tok);
                } else {
                    drafter.draft(s_tok, k, &mut draft_toks, &mut draft_conf).unwrap();
                    v_batch.clear();
                    v_batch.push(s_tok);
                    v_batch.extend_from_slice(&draft_toks);
                    sess_spec.forward_verify_argmax(&v_batch, &mut v_ids).unwrap();
                    let outcome = verify_draft_ids_eos(&draft_toks, &v_ids[..draft_toks.len() + 1], &eos_ids);
                    sess_spec.commit_verify(v_batch.len(), outcome.keep_tokens).unwrap();
                    let view = sess_spec.verify_aux_hidden_device().unwrap();
                    drafter.defer_device_aux(pos_before, outcome.keep_tokens, view).unwrap();
                    for &et in &outcome.emitted {
                        spec_t1.push(et);
                        s_tok = et;
                        if eos_ids.contains(&et) { break; }
                    }
                    long_rounds += 1;
                }
            }
            assert_eq!(spec_t1, plain_t1, "{} long_1152 Turn 1 SPEC mismatch!", pair.name);
            assert_eq!(sess_spec.pos, 1152 + plain_t1.len() - 1);

            // Follow-up Turn 2: flush deferred aux before prefill!
            drafter.flush_pending_aux().unwrap();
            assert_eq!(drafter.ctx_len(), sess_spec.pos);
            sess_spec.prefill_tokens_with_aux(followup, Some(&mut drafter)).unwrap();
            assert_eq!(drafter.ctx_len(), sess_spec.pos);

            let mut s_tok2 = argmax_slice(&sess_spec.logits);
            let mut spec_t2 = vec![s_tok2];
            while spec_t2.len() < plain_t2.len() && !eos_ids.contains(&s_tok2) {
                let rem = plain_t2.len() - spec_t2.len();
                let k = max_k.min(rem.saturating_sub(1));
                let pos_before = sess_spec.pos;
                if k == 0 {
                    drafter.flush_pending_aux().unwrap();
                    s_tok2 = sess_spec.forward_token_argmax(s_tok2).unwrap();
                    let view = sess_spec.verify_aux_hidden_device().unwrap();
                    drafter.defer_device_aux(pos_before, 1, view).unwrap();
                    spec_t2.push(s_tok2);
                } else {
                    drafter.draft(s_tok2, k, &mut draft_toks, &mut draft_conf).unwrap();
                    v_batch.clear();
                    v_batch.push(s_tok2);
                    v_batch.extend_from_slice(&draft_toks);
                    sess_spec.forward_verify_argmax(&v_batch, &mut v_ids).unwrap();
                    let outcome = verify_draft_ids_eos(&draft_toks, &v_ids[..draft_toks.len() + 1], &eos_ids);
                    sess_spec.commit_verify(v_batch.len(), outcome.keep_tokens).unwrap();
                    let view = sess_spec.verify_aux_hidden_device().unwrap();
                    drafter.defer_device_aux(pos_before, outcome.keep_tokens, view).unwrap();
                    for &et in &outcome.emitted {
                        spec_t2.push(et);
                        s_tok2 = et;
                        if eos_ids.contains(&et) { break; }
                    }
                }
            }
            assert_eq!(spec_t2, plain_t2, "{} long_1152 Turn 2 follow-up SPEC mismatch!", pair.name);

            // Rollback + reset check
            let before_rb = drafter.ctx_len();
            drafter.rollback(before_rb.saturating_sub(10));
            assert_eq!(drafter.ctx_len(), before_rb.saturating_sub(10));
            drafter.reset();
            assert_eq!(drafter.ctx_len(), 0);

            eprintln!(
                "  [LONG ] P=1152 t1_tpr={:.2}  draft@1152={:.2}ms (layers={:.2} head={:.2} markov={:.2})  Turn1+Turn2+Rollback+Reset=PASS",
                (spec_t1.len().saturating_sub(1)) as f64 / (long_rounds.max(1) as f64),
                t_long.total_ms,
                t_long.layers_ms,
                t_long.head_ms,
                t_long.markov_ms,
            );
        }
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

#[test]
#[ignore]
fn real_dspark_gpu_minicpm5_2b() {
    run_real_pair(&REAL_PAIRS[0]);
}

#[test]
#[ignore]
fn real_dspark_gpu_minicpm5_15b() {
    // The references come from the original model, trained with 16 experts per token.
    aegon_core::config::with_moe_top_k(Some(16), || run_real_pair(&REAL_PAIRS[1]));
}

#[test]
#[ignore]
fn real_dspark_gpu_lfm25_8b() {
    run_real_pair(&REAL_PAIRS[2]);
}

#[test]
#[ignore]
fn real_dspark_gpu_lfm3_1_7b() {
    run_real_pair(&REAL_PAIRS[3]);
}
