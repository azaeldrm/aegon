use super::*;
use aegon_core::pack::pack_file;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn kv_str(kvs: &mut Vec<(String, Vec<u8>)>, k: &str, v: &str) {
    let mut b = Vec::new();
    b.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut b, v);
    kvs.push((k.to_string(), b));
}

fn kv_u32(kvs: &mut Vec<(String, Vec<u8>)>, k: &str, v: u32) {
    let mut b = Vec::new();
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
    kvs.push((k.to_string(), b));
}

fn build_tiny_gemma4_gguf(path: &Path) {
    let mut kvs: Vec<(String, Vec<u8>)> = Vec::new();
    kv_str(&mut kvs, "general.architecture", "gemma4");
    kv_u32(&mut kvs, "gemma4.block_count", 4);
    kv_u32(&mut kvs, "gemma4.embedding_length", 512);
    kv_u32(&mut kvs, "gemma4.feed_forward_length", 512);
    kv_u32(&mut kvs, "gemma4.attention.head_count", 2);
    kv_u32(&mut kvs, "gemma4.attention.head_count_kv", 1);
    kv_u32(&mut kvs, "gemma4.attention.key_length", 256);
    kv_u32(&mut kvs, "gemma4.attention.key_length_swa", 256);
    kv_u32(&mut kvs, "gemma4.attention.sliding_window", 64);
    kv_u32(&mut kvs, "gemma4.attention.shared_kv_layers", 1);
    kv_u32(&mut kvs, "gemma4.embedding_length_per_layer_input", 0);
    {
        let toks = ["<pad>", "<eos>", "<bos>", "hello", "world", "a", "b", "c"];
        let mut b = Vec::new();
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&(toks.len() as u64).to_le_bytes());
        for t in toks {
            push_str(&mut b, t);
        }
        kvs.push(("tokenizer.ggml.tokens".to_string(), b));
    }
    kv_u32(&mut kvs, "tokenizer.ggml.bos_token_id", 2);
    kv_u32(&mut kvs, "tokenizer.ggml.eos_token_id", 1);

    let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut add_f32 = |name: &str, dims: &[u64], seed: u32| {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let mut data = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = (((i as u32).wrapping_add(seed) as f32) * 0.17).sin() * 0.5;
            data.extend_from_slice(&v.to_le_bytes());
        }
        tensors.push((name.to_string(), dims.to_vec(), data));
    };

    add_f32("token_embd.weight", &[512, 8], 1);
    add_f32("output_norm.weight", &[512], 2);
    for l in 0..4u32 {
        let s = 10 + l * 20;
        add_f32(&format!("blk.{l}.attn_norm.weight"), &[512], s);
        add_f32(&format!("blk.{l}.post_attention_norm.weight"), &[512], s + 1);
        add_f32(&format!("blk.{l}.ffn_norm.weight"), &[512], s + 2);
        add_f32(&format!("blk.{l}.post_ffw_norm.weight"), &[512], s + 3);
        add_f32(&format!("blk.{l}.layer_output_scale.weight"), &[1], s + 4);
        add_f32(&format!("blk.{l}.attn_q_norm.weight"), &[256], s + 5);
        add_f32(&format!("blk.{l}.attn_q.weight"), &[512, 512], s + 6);
        add_f32(&format!("blk.{l}.attn_output.weight"), &[512, 512], s + 7);
        if l < 3 {
            add_f32(&format!("blk.{l}.attn_k_norm.weight"), &[256], s + 8);
            add_f32(&format!("blk.{l}.attn_k.weight"), &[512, 256], s + 9);
            add_f32(&format!("blk.{l}.attn_v.weight"), &[512, 256], s + 10);
        }
        add_f32(&format!("blk.{l}.ffn_gate.weight"), &[512, 512], s + 11);
        add_f32(&format!("blk.{l}.ffn_up.weight"), &[512, 512], s + 12);
        add_f32(&format!("blk.{l}.ffn_down.weight"), &[512, 512], s + 13);
    }

    let align = 32usize;
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in &kvs {
        push_str(&mut hdr, k);
        hdr.extend_from_slice(v);
    }
    let mut rel_off = 0usize;
    let mut rel_offs = Vec::with_capacity(tensors.len());
    for (_, _, data) in &tensors {
        rel_off = (rel_off + align - 1) & !(align - 1);
        rel_offs.push(rel_off as u64);
        rel_off += data.len();
    }
    for ((name, dims, _), &off) in tensors.iter().zip(rel_offs.iter()) {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
    }
    let pad = ((hdr.len() + align - 1) & !(align - 1)) - hdr.len();
    hdr.resize(hdr.len() + pad, 0);

    let mut f = File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    let mut cur = 0usize;
    for ((_, _, data), &off) in tensors.iter().zip(rel_offs.iter()) {
        let target = off as usize;
        if target > cur {
            f.write_all(&vec![0u8; target - cur]).unwrap();
            cur = target;
        }
        f.write_all(data).unwrap();
        cur += data.len();
    }
    f.flush().unwrap();
}

fn tmp_file(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("aegon_abi_pack_test_{}_{}", std::process::id(), tag))
}

struct CbState {
    fractions: Vec<f32>,
    stages: Vec<String>,
    cancel_after: Option<f32>,
}

unsafe extern "C" fn test_progress_cb(
    fraction: f32,
    stage: *const c_char,
    user_data: *mut c_void,
) -> i32 {
    let state = unsafe { &mut *(user_data as *mut CbState) };
    state.fractions.push(fraction);
    if !stage.is_null() {
        let s = unsafe { CStr::from_ptr(stage) }.to_string_lossy().into_owned();
        state.stages.push(s);
    }
    if let Some(thresh) = state.cancel_after
        && fraction > thresh
    {
        return 0;
    }
    1
}

#[test]
fn c_abi_pack_file_roundtrip_progress_and_matches_library() {
    let gguf = tmp_file("gemma4.gguf");
    let out_c = tmp_file("gemma4_cabi.aegon");
    let out_rs = tmp_file("gemma4_rust.aegon");
    build_tiny_gemma4_gguf(&gguf);

    let c_in = CString::new(gguf.to_string_lossy().as_ref()).unwrap();
    let c_out = CString::new(out_c.to_string_lossy().as_ref()).unwrap();

    let mut state = CbState {
        fractions: Vec::new(),
        stages: Vec::new(),
        cancel_after: None,
    };
    let status = unsafe {
        aegon_pack_file(
            c_in.as_ptr(),
            c_out.as_ptr(),
            AegonPackProfile::Q3M as c_int,
            Some(test_progress_cb),
            (&mut state as *mut CbState).cast(),
        )
    };
    assert_eq!(status, AegonStatus::Ok);
    assert!(state.fractions.len() >= 4);
    assert_eq!(*state.fractions.first().unwrap(), 0.0);
    assert_eq!(*state.fractions.last().unwrap(), 1.0);
    for w in state.fractions.windows(2) {
        assert!(w[1] >= w[0], "non-monotonic C ABI progress: {} -> {}", w[0], w[1]);
    }
    assert_eq!(state.stages.len(), state.fractions.len());

    pack_file(&gguf, &out_rs, &PackOptions::new(PackProfile::Q3M), &mut |_| true).unwrap();
    assert_eq!(std::fs::read(&out_c).unwrap(), std::fs::read(&out_rs).unwrap());

    let out_null_cb = tmp_file("gemma4_null_cb.aegon");
    let c_out_null = CString::new(out_null_cb.to_string_lossy().as_ref()).unwrap();
    let status_null = unsafe {
        aegon_pack_file(
            c_in.as_ptr(),
            c_out_null.as_ptr(),
            AegonPackProfile::Q4 as c_int,
            None,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(status_null, AegonStatus::Ok);
    assert!(out_null_cb.exists());

    let _ = std::fs::remove_file(&gguf);
    let _ = std::fs::remove_file(&out_c);
    let _ = std::fs::remove_file(&out_rs);
    let _ = std::fs::remove_file(&out_null_cb);
}

#[test]
fn c_abi_pack_file_cancel_and_error_codes() {
    let gguf = tmp_file("gemma4_cancel.gguf");
    let out_cancel = tmp_file("gemma4_cancel.aegon");
    let tmp_cancel = aegon_core::pack::tmp_path_for(&out_cancel);
    build_tiny_gemma4_gguf(&gguf);

    let c_in = CString::new(gguf.to_string_lossy().as_ref()).unwrap();
    let c_out = CString::new(out_cancel.to_string_lossy().as_ref()).unwrap();

    let mut state = CbState {
        fractions: Vec::new(),
        stages: Vec::new(),
        cancel_after: Some(0.25),
    };
    let status = unsafe {
        aegon_pack_file(
            c_in.as_ptr(),
            c_out.as_ptr(),
            AegonPackProfile::Q3S as c_int,
            Some(test_progress_cb),
            (&mut state as *mut CbState).cast(),
        )
    };
    assert_eq!(status, AegonStatus::ErrCancelled);
    assert_eq!(status as i32, 7);
    assert!(!out_cancel.exists());
    assert!(!tmp_cancel.exists());
    let err_msg = unsafe { CStr::from_ptr(aegon_last_error()) }
        .to_string_lossy()
        .into_owned();
    assert!(!err_msg.is_empty());

    let st_null = unsafe {
        aegon_pack_file(
            std::ptr::null(),
            c_out.as_ptr(),
            AegonPackProfile::Q4 as c_int,
            None,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(st_null, AegonStatus::ErrInvalidUse);

    let c_missing = CString::new("/tmp/aegon_definitely_missing_input_file.gguf").unwrap();
    let st_io = unsafe {
        aegon_pack_file(
            c_missing.as_ptr(),
            c_out.as_ptr(),
            AegonPackProfile::Q4 as c_int,
            None,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(st_io, AegonStatus::ErrModelInvalid);

    let bad_file = tmp_file("bad_magic.gguf");
    std::fs::write(&bad_file, b"NOT_A_GGUF_FILE_AT_ALL_12345").unwrap();
    let c_bad = CString::new(bad_file.to_string_lossy().as_ref()).unwrap();
    let st_fmt = unsafe {
        aegon_pack_file(
            c_bad.as_ptr(),
            c_out.as_ptr(),
            AegonPackProfile::Q4 as c_int,
            None,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(st_fmt, AegonStatus::ErrModelInvalid);

    let _ = std::fs::remove_file(&bad_file);
    let _ = std::fs::remove_file(&gguf);
}

#[test]
fn parse_spec_max_k_defaults_and_clamps() {
    assert_eq!(parse_spec_max_k_str(None), 3);
    assert_eq!(parse_spec_max_k_str(Some("")), 3);
    assert_eq!(parse_spec_max_k_str(Some("bad")), 3);
    assert_eq!(parse_spec_max_k_str(Some("0")), 1);
    assert_eq!(parse_spec_max_k_str(Some("1")), 1);
    assert_eq!(parse_spec_max_k_str(Some("3")), 3);
    assert_eq!(parse_spec_max_k_str(Some("7")), 7);
    assert_eq!(parse_spec_max_k_str(Some("99")), 7);
}

#[test]
fn speculative_room_step_down_respects_verify_cap_and_context_edge() {
    assert_eq!(speculative_room_step_down(128, 10, 3, |b| b <= 3), 2);
    assert_eq!(speculative_room_step_down(128, 10, 7, |b| b <= 3), 2);
    assert_eq!(speculative_room_step_down(128, 10, 7, |b| b <= 8), 7);
    assert_eq!(speculative_room_step_down(128, 10, 7, |b| b <= 2), 1);
    assert_eq!(speculative_room_step_down(128, 10, 3, |b| b <= 1), 0);
    assert_eq!(speculative_room_step_down(128, 125, 7, |b| b <= 8), 2);
    assert_eq!(speculative_room_step_down(128, 127, 7, |b| b <= 8), 0);
}

#[test]
fn parse_mtp_device_pref_accepts_cpu_gpu_npu_and_auto() {
    assert_eq!(parse_mtp_device_pref(None), MtpDevicePref::Auto);
    assert_eq!(parse_mtp_device_pref(Some("")), MtpDevicePref::Auto);
    assert_eq!(parse_mtp_device_pref(Some("   ")), MtpDevicePref::Auto);
    assert_eq!(parse_mtp_device_pref(Some("cpu")), MtpDevicePref::Cpu);
    assert_eq!(parse_mtp_device_pref(Some("CPU")), MtpDevicePref::Cpu);
    assert_eq!(parse_mtp_device_pref(Some("gpu")), MtpDevicePref::Gpu);
    assert_eq!(parse_mtp_device_pref(Some("Gpu")), MtpDevicePref::Gpu);
    assert_eq!(parse_mtp_device_pref(Some("npu")), MtpDevicePref::Npu);
    assert_eq!(parse_mtp_device_pref(Some(" NPU ")), MtpDevicePref::Npu);
    assert_eq!(parse_mtp_device_pref(Some("bogus")), MtpDevicePref::Cpu);
}

#[test]
fn dspark_abi_spec_parity_followup_rollback_and_reset() {
    use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
    use aegon_core::format::{AegonWriter, ArchId, DType};

    let (hs, inter, nh, nkv, hd, vocab, conv_k) = (32, 64, 2, 1, 16, 32, 3);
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

    let mut seed = 0xAB10_D59Au64;
    let mut nf = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.3
    };
    let mut mk_f32_bytes = |n: usize| -> Vec<u8> {
        (0..n).flat_map(|_| nf().to_le_bytes()).collect()
    };
    let ones_bytes = |n: usize| -> Vec<u8> {
        (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
    };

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
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
    };
    let target_path = tmp_file("dspark_target.aegon");
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let mut wr = AegonWriter::create(
        &target_path,
        ArchId::GqaDense,
        &target_cfg.to_json_bytes(),
        &dummy_tok.to_bytes(),
    )
    .unwrap();
    wr.add_tensor("token_embd.weight", DType::F32, &[vocab as u64, hs as u64], &mk_f32_bytes(vocab * hs)).unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
    for (l, &k) in layer_kinds.iter().enumerate() {
        wr.add_tensor(&format!("blk.{l}.attn_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.post_attention_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
        if k == DenseLayerKind::ShortConv {
            wr.add_tensor(&format!("blk.{l}.shortconv.in_proj.weight"), DType::F32, &[(3 * hs) as u64, hs as u64], &mk_f32_bytes(3 * hs * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.shortconv.out_proj.weight"), DType::F32, &[hs as u64, hs as u64], &mk_f32_bytes(hs * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.shortconv.conv.weight"), DType::F32, &[hs as u64, conv_k as u64], &mk_f32_bytes(hs * conv_k)).unwrap();
        } else {
            wr.add_tensor(&format!("blk.{l}.attn_q.weight"), DType::F32, &[q_dim as u64, hs as u64], &mk_f32_bytes(q_dim * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_bytes(kv_dim * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_v.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_bytes(kv_dim * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_output.weight"), DType::F32, &[hs as u64, q_dim as u64], &mk_f32_bytes(hs * q_dim)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_q_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
        }
        wr.add_tensor(&format!("blk.{l}.ffn_gate.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_bytes(inter * hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_up.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_bytes(inter * hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_down.weight"), DType::F32, &[hs as u64, inter as u64], &mk_f32_bytes(hs * inter)).unwrap();
    }
    wr.finish().unwrap();

    let draft_dir = tmp_file("dspark_draft_dir");
    let bad_dir = tmp_file("dspark_bad_dir");
    std::fs::create_dir_all(&draft_dir).unwrap();
    std::fs::create_dir_all(&bad_dir).unwrap();

    let rank = 32usize;
    let d_cfg_json = format!(
        "{{\"architectures\":[\"Lfm2DSparkDraftModel\"],\"hidden_size\":{hs},\"num_hidden_layers\":2,\"num_attention_heads\":{nh},\"num_key_value_heads\":{nkv},\"head_dim\":{hd},\"intermediate_size\":{inter},\"rms_norm_eps\":1e-5,\"vocab_size\":{vocab},\"rope_theta\":10000.0,\"block_size\":7,\"dflash_config\":{{\"mask_token_id\":31,\"target_layer_ids\":[0,2,3],\"num_target_layers\":4}},\"markov_rank\":{rank},\"rope_is_neox_style\":false,\"enable_confidence_head\":true,\"markov_head_type\":\"vanilla\"}}"
    );
    std::fs::write(draft_dir.join("config.json"), &d_cfg_json).unwrap();
    let bad_cfg_json = d_cfg_json.replace("\"num_target_layers\":4", "\"num_target_layers\":99");
    std::fs::write(bad_dir.join("config.json"), &bad_cfg_json).unwrap();

    let aux_dim = 3 * hs;
    let mut st_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("fc.weight".into(), vec![hs, aux_dim], mk_f32_bytes(hs * aux_dim)),
        ("hidden_norm.weight".into(), vec![hs], ones_bytes(hs)),
        ("norm.weight".into(), vec![hs], ones_bytes(hs)),
        ("markov_head.markov_w1.weight".into(), vec![vocab, rank], mk_f32_bytes(vocab * rank)),
        ("markov_head.markov_w2.weight".into(), vec![vocab, rank], mk_f32_bytes(vocab * rank)),
        ("confidence_head.proj.weight".into(), vec![1, hs + rank], mk_f32_bytes(hs + rank)),
        ("confidence_head.proj.bias".into(), vec![1], 0.5f32.to_le_bytes().to_vec()),
    ];
    for l in 0..2 {
        st_tensors.push((format!("layers.{l}.input_layernorm.weight"), vec![hs], ones_bytes(hs)));
        st_tensors.push((format!("layers.{l}.post_attention_layernorm.weight"), vec![hs], ones_bytes(hs)));
        st_tensors.push((format!("layers.{l}.self_attn.q_proj.weight"), vec![q_dim, hs], mk_f32_bytes(q_dim * hs)));
        st_tensors.push((format!("layers.{l}.self_attn.k_proj.weight"), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)));
        st_tensors.push((format!("layers.{l}.self_attn.v_proj.weight"), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)));
        st_tensors.push((format!("layers.{l}.self_attn.o_proj.weight"), vec![hs, q_dim], mk_f32_bytes(hs * q_dim)));
        st_tensors.push((format!("layers.{l}.self_attn.q_norm.weight"), vec![hd], ones_bytes(hd)));
        st_tensors.push((format!("layers.{l}.self_attn.k_norm.weight"), vec![hd], ones_bytes(hd)));
        st_tensors.push((format!("layers.{l}.mlp.gate_proj.weight"), vec![inter, hs], mk_f32_bytes(inter * hs)));
        st_tensors.push((format!("layers.{l}.mlp.up_proj.weight"), vec![inter, hs], mk_f32_bytes(inter * hs)));
        st_tensors.push((format!("layers.{l}.mlp.down_proj.weight"), vec![hs, inter], mk_f32_bytes(hs * inter)));
    }
    let mut hdr_entries = Vec::new();
    let mut payload = Vec::new();
    for (name, shape, data) in &st_tensors {
        let s = payload.len();
        payload.extend_from_slice(data);
        let e = payload.len();
        let ss = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        hdr_entries.push(format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{ss}],\"data_offsets\":[{s},{e}]}}"));
    }
    let hdr = format!("{{{}}}", hdr_entries.join(","));
    let mut st_bytes = Vec::with_capacity(8 + hdr.len() + payload.len());
    st_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(hdr.as_bytes());
    st_bytes.extend_from_slice(&payload);
    std::fs::write(draft_dir.join("model.safetensors"), &st_bytes).unwrap();
    std::fs::write(bad_dir.join("model.safetensors"), &st_bytes).unwrap();

    let c_target = CString::new(target_path.to_string_lossy().as_ref()).unwrap();
    let mut opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_target.as_ptr();
    opts.route = AegonRoute::Cpu;
    opts.threads = 2;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_load(&opts, &mut engine) }, AegonStatus::Ok);

    let s_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 128,
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        seed: 42,
        speculative_mode: AegonSpeculativeMode::Default as u32,
    };
    let mut base_s: *mut AegonSession = std::ptr::null_mut();
    let mut spec_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut base_s) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut spec_s) }, AegonStatus::Ok);
    unsafe { (*base_s).speculative_enabled = false };
    unsafe { (*spec_s).speculative_enabled = true };

    let c_bad = CString::new(bad_dir.to_string_lossy().as_ref()).unwrap();
    assert_eq!(
        unsafe { aegon_session_set_draft_model(spec_s, c_bad.as_ptr()) },
        AegonStatus::ErrModelInvalid
    );

    let c_draft = CString::new(draft_dir.to_string_lossy().as_ref()).unwrap();
    assert_eq!(
        unsafe { aegon_session_set_draft_model(spec_s, c_draft.as_ptr()) },
        AegonStatus::Ok
    );
    unsafe {
        assert_eq!((*spec_s).spec_max_k, 7);
        assert_eq!((*spec_s).spec_policy.cost_model(), DraftCostModel::FixedPass);
        (*spec_s).test_hooks = Some(SpecTestHooks {
            disable_ngram: true,
            forced_k_pattern: vec![7, 5, 3],
            corrupt_pos_pattern: vec![Some(0), Some(2), None],
        });
    }

    let run_turn = |s: *mut AegonSession, prompt: &[i32], steps: usize| -> Vec<i32> {
        assert_eq!(
            unsafe { aegon_session_prefill(s, prompt.as_ptr(), prompt.len()) },
            AegonStatus::Ok
        );
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            let mut tok = -1i32;
            assert_eq!(unsafe { aegon_session_decode_step(s, &mut tok) }, AegonStatus::Ok);
            out.push(tok);
        }
        out
    };

    let p1 = [1i32, 2, 3, 4, 5, 6, 7, 8];
    let p2 = [9i32, 10, 11, 12];
    let b1 = run_turn(base_s, &p1, 20);
    let s1 = run_turn(spec_s, &p1, 20);
    assert_eq!(b1, s1, "Turn 1 SPEC on != SPEC off");
    let b2 = run_turn(base_s, &p2, 16);
    let s2 = run_turn(spec_s, &p2, 16);
    assert_eq!(b2, s2, "Follow-up turn SPEC on != SPEC off");

    let mut stats = AegonSpecStats::default();
    assert_eq!(unsafe { aegon_session_get_spec_stats(spec_s, &mut stats) }, AegonStatus::Ok);
    assert!(stats.mtp_rounds >= 3, "expected DSpark verify rounds, got {stats:?}");

    unsafe {
        aegon_session_reset(base_s);
        aegon_session_reset(spec_s);
    }
    let b1_after = run_turn(base_s, &p1, 20);
    let s1_after = run_turn(spec_s, &p1, 20);
    assert_eq!(b1, b1_after);
    assert_eq!(b1, s1_after, "Post-reset Turn 1 SPEC on != SPEC off");

    unsafe {
        aegon_session_reset(spec_s);
        assert_eq!(aegon_session_set_draft_model(spec_s, std::ptr::null()), AegonStatus::Ok);
        assert_eq!((*spec_s).spec_policy.cost_model(), DraftCostModel::PerToken);
        assert_eq!((*spec_s).spec_max_k, 3);
    }

    unsafe {
        aegon_session_destroy(base_s);
        aegon_session_destroy(spec_s);
        aegon_unload(engine);
    }
    let _ = std::fs::remove_file(&target_path);
    let _ = std::fs::remove_dir_all(&draft_dir);
    let _ = std::fs::remove_dir_all(&bad_dir);
}

#[test]
fn aegon_trim_memory_drops_registered_t2_chunks() {
    use aegon_core::moe_cache::ExpertKey;
    use aegon_core::moe_ram_tier::{MoeRamTier, RamTierConfig, TRIM_LEVEL_BACKGROUND};

    let mut cfg = RamTierConfig::new(2, 16, 4096, 32 * 4096);
    cfg.chunk_bytes = 8 * 4096;
    cfg.reserve_bytes = 0;
    cfg.register_global = true;
    let t2 = MoeRamTier::new(cfg);

    assert!(t2.demote(ExpertKey::new(0, 1), &vec![0x42u8; 4096], 2));
    assert_eq!(t2.chunks_resident(), 1);
    let expected_bytes = t2.bytes_resident();
    assert!(expected_bytes > 0);

    let freed = unsafe { aegon_trim_memory(TRIM_LEVEL_BACKGROUND) };
    assert!(freed >= expected_bytes);
    assert_eq!(t2.chunks_resident(), 0);
    assert_eq!(t2.bytes_resident(), 0);
}

fn build_tiny_qwen35_vision_aegon(path: &Path) {
    use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::vision_model::{VisionArch, VisionConfig};

    let (hs, inter, nh, nkv, hd, vocab, conv_k) = (32, 64, 2, 1, 16, 32, 3);
    let layer_kinds = vec![DenseLayerKind::ShortConv, DenseLayerKind::FullAttn];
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
    let vcfg = VisionConfig {
        arch: VisionArch::Qwen35,
        hidden_size: 4,
        intermediate_size: 4,
        num_layers: 1,
        num_heads: 1,
        patch_size: 2,
        merge: 2,
        out_dim: hs,
        norm_eps: 1e-5,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
        min_tokens: 1,
        max_tokens: 16,
    };
    let base_json = String::from_utf8(target_cfg.to_json_bytes()).unwrap();
    let trimmed = base_json.trim_end();
    let cfg_with_vision = format!(
        "{},\"vision\":{}}}",
        &trimmed[..trimmed.len() - 1],
        vcfg.to_json()
    );

    let mut vocab_vec: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    vocab_vec[2] = "<|vision_start|>".to_string();
    vocab_vec[3] = "<|vision_end|>".to_string();
    let token_to_id: std::collections::HashMap<String, u32> = vocab_vec
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i as u32))
        .collect();
    let dummy_tok = AegonTokenizer {
        vocab: vocab_vec,
        token_to_id,
        merges: std::collections::HashMap::new(),
        special_tokens: vec![
            ("<|vision_start|>".to_string(), 2),
            ("<|vision_end|>".to_string(), 3),
        ],
        byte_tokens: [0; 256],
        bos_id: 1,
        eos_id: 0,
        is_gpt2_byte_bpe: false,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
    };

    let zeros = |n: usize| -> Vec<u8> { vec![0u8; n * 4] };
    let ones = |n: usize| -> Vec<u8> {
        (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
    };
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let mut wr = AegonWriter::create(
        path,
        ArchId::GqaDense,
        cfg_with_vision.as_bytes(),
        &dummy_tok.to_bytes(),
    )
    .unwrap();
    wr.add_tensor("token_embd.weight", DType::F32, &[vocab as u64, hs as u64], &zeros(vocab * hs)).unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones(hs)).unwrap();
    for (l, &k) in layer_kinds.iter().enumerate() {
        wr.add_tensor(&format!("blk.{l}.attn_norm.weight"), DType::F32, &[hs as u64], &ones(hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.post_attention_norm.weight"), DType::F32, &[hs as u64], &ones(hs)).unwrap();
        if k == DenseLayerKind::ShortConv {
            wr.add_tensor(&format!("blk.{l}.shortconv.in_proj.weight"), DType::F32, &[(3 * hs) as u64, hs as u64], &zeros(3 * hs * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.shortconv.out_proj.weight"), DType::F32, &[hs as u64, hs as u64], &zeros(hs * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.shortconv.conv.weight"), DType::F32, &[hs as u64, conv_k as u64], &zeros(hs * conv_k)).unwrap();
        } else {
            wr.add_tensor(&format!("blk.{l}.attn_q.weight"), DType::F32, &[q_dim as u64, hs as u64], &zeros(q_dim * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k.weight"), DType::F32, &[kv_dim as u64, hs as u64], &zeros(kv_dim * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_v.weight"), DType::F32, &[kv_dim as u64, hs as u64], &zeros(kv_dim * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_output.weight"), DType::F32, &[hs as u64, q_dim as u64], &zeros(hs * q_dim)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_q_norm.weight"), DType::F32, &[hd as u64], &ones(hd)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k_norm.weight"), DType::F32, &[hd as u64], &ones(hd)).unwrap();
        }
        wr.add_tensor(&format!("blk.{l}.ffn_gate.weight"), DType::F32, &[inter as u64, hs as u64], &zeros(inter * hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_up.weight"), DType::F32, &[inter as u64, hs as u64], &zeros(inter * hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_down.weight"), DType::F32, &[hs as u64, inter as u64], &zeros(hs * inter)).unwrap();
    }
    let (vh, vff, vp, merge_dim) = (4usize, 4usize, 2usize, 16usize);
    wr.add_tensor("v.patch_embd.weight", DType::F32, &[vp as u64, vp as u64, 3, vh as u64], &zeros(vp * vp * 3 * vh)).unwrap();
    wr.add_tensor("v.patch_embd.weight.1", DType::F32, &[vp as u64, vp as u64, 3, vh as u64], &zeros(vp * vp * 3 * vh)).unwrap();
    wr.add_tensor("v.patch_embd.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
    wr.add_tensor("v.position_embd.weight", DType::F32, &[vh as u64, 16], &zeros(vh * 16)).unwrap();
    wr.add_tensor("v.blk.0.ln1.weight", DType::F32, &[vh as u64], &ones(vh)).unwrap();
    wr.add_tensor("v.blk.0.ln1.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
    wr.add_tensor("v.blk.0.attn_qkv.weight", DType::F32, &[vh as u64, (3 * vh) as u64], &zeros(3 * vh * vh)).unwrap();
    wr.add_tensor("v.blk.0.attn_qkv.bias", DType::F32, &[(3 * vh) as u64], &zeros(3 * vh)).unwrap();
    wr.add_tensor("v.blk.0.attn_out.weight", DType::F32, &[vh as u64, vh as u64], &zeros(vh * vh)).unwrap();
    wr.add_tensor("v.blk.0.attn_out.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
    wr.add_tensor("v.blk.0.ln2.weight", DType::F32, &[vh as u64], &ones(vh)).unwrap();
    wr.add_tensor("v.blk.0.ln2.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
    wr.add_tensor("v.blk.0.ffn_up.weight", DType::F32, &[vh as u64, vff as u64], &zeros(vh * vff)).unwrap();
    wr.add_tensor("v.blk.0.ffn_up.bias", DType::F32, &[vff as u64], &zeros(vff)).unwrap();
    wr.add_tensor("v.blk.0.ffn_down.weight", DType::F32, &[vff as u64, vh as u64], &zeros(vff * vh)).unwrap();
    wr.add_tensor("v.blk.0.ffn_down.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
    wr.add_tensor("v.post_ln.weight", DType::F32, &[vh as u64], &ones(vh)).unwrap();
    wr.add_tensor("v.post_ln.bias", DType::F32, &[vh as u64], &zeros(vh)).unwrap();
    wr.add_tensor("mm.0.weight", DType::F32, &[merge_dim as u64, merge_dim as u64], &zeros(merge_dim * merge_dim)).unwrap();
    wr.add_tensor("mm.0.bias", DType::F32, &[merge_dim as u64], &zeros(merge_dim)).unwrap();
    wr.add_tensor("mm.2.weight", DType::F32, &[merge_dim as u64, hs as u64], &zeros(merge_dim * hs)).unwrap();
    wr.add_tensor("mm.2.bias", DType::F32, &[hs as u64], &zeros(hs)).unwrap();
    wr.finish().unwrap();
}

#[test]
fn non_vision_model_reports_no_vision_and_rejects_multimodal_before_encoding() {
    let vision_path = tmp_file("non_vision_gate_vw.aegon");
    let dory_path = tmp_file("non_vision_gate_dory2.aegon");
    build_tiny_qwen35_vision_aegon(&vision_path);
    abi_tests::build_mock_hexagon_dory2_pack(&dory_path, 5);

    let vw_ws = WeightSource::open(&vision_path).unwrap();
    let vw = VisionWeights::from_model(&vw_ws).unwrap().expect("embedded vision weights");
    let dory_ws = WeightSource::open(&dory_path).unwrap();
    let dory_model = Dory2CpuModel::load(dory_ws).unwrap();
    let model_inner = ModelInner::Dory2Cpu(Arc::new(dory_model));
    assert!(!model_inner.supports_vision());

    let vision_for_model = if model_inner.supports_vision() {
        Some(Arc::new(VisionRuntime::new(vw.clone(), model_inner.vision_device(), 1, None, true)))
    } else {
        None
    };
    let meta = CachedModelMeta {
        id: CString::new("dory2").unwrap(),
        name: CString::new("dory2").unwrap(),
        family: CString::new("dory2").unwrap(),
        license: CString::new("").unwrap(),
        memory_bytes: 0,
        max_context_len: 64,
        vocab_size: model_inner.tokenizer().vocab.len() as u32,
        has_vision: vision_for_model.is_some() as i32,
        is_moe: 0,
        max_loops: model_inner.max_loops(),
        vtcm_bytes: 0,
    };
    let aegon_engine = AegonEngine {
        model: model_inner,
        model_path: dory_path.clone(),
        vision: vision_for_model,
        coord: Arc::new(EngineCoordinator::new(AegonRoute::Cpu)),
        meta,
        num_threads: 1,
        npu_wait_ms: DEFAULT_NPU_WAIT_MS as u32,
        loaded_max_ctx: Some(64),
        speculative_enabled: true,
        standalone: Mutex::new(None),
    };
    assert_eq!(unsafe { aegon_model_has_vision(&aegon_engine) }, 0);

    let mut s_ptr: *mut AegonSession = std::ptr::null_mut();
    let s_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 64,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        seed: 1,
        speculative_mode: 0,
    };
    assert_eq!(
        unsafe { aegon_session_create(&aegon_engine as *const AegonEngine as *mut AegonEngine, &s_opts, &mut s_ptr) },
        AegonStatus::Ok
    );
    let rt = Arc::new(VisionRuntime::new(vw, VisionDevice::Cpu, 1, None, true));
    unsafe { (*s_ptr).vision = Some(Arc::clone(&rt)) };

    let prompt = format!("t4{}t5", aegon_core::vision::IMAGE_MARKER);
    let rgb = [100u8; 8 * 8 * 3];
    let img = AegonImage {
        struct_size: std::mem::size_of::<AegonImage>(),
        rgb: rgb.as_ptr(),
        width: 8,
        height: 8,
        stride: 0,
        max_tokens: 8,
    };
    let st = unsafe {
        aegon_session_prefill_multimodal(
            s_ptr,
            prompt.as_ptr().cast(),
            prompt.len(),
            &img,
            1,
        )
    };
    assert_eq!(st, AegonStatus::ErrInput);
    assert!(!rt.is_loaded(), "encoder must not be loaded/run on non-span backend");
    let mut vs = AegonVisionStats {
        struct_size: std::mem::size_of::<AegonVisionStats>(),
        images: 99,
        image_tokens: 99,
        encode_ms: 99.0,
        load_ms: 99.0,
        encoder_route: AegonRoute::Gpu,
    };
    assert_eq!(unsafe { aegon_session_get_vision_stats(s_ptr, &mut vs) }, AegonStatus::Ok);
    assert_eq!(vs.images, 0);
    assert_eq!(vs.image_tokens, 0);
    assert_eq!(vs.encode_ms, 0.0);
    assert_eq!(vs.load_ms, 0.0);

    unsafe { aegon_session_destroy(s_ptr) };
    aegon_engine.coord.close_and_drain();
    let _ = std::fs::remove_file(&vision_path);
    let _ = std::fs::remove_file(&dory_path);
}

#[test]
fn multimodal_prefill_error_does_not_count_vision_encode_stats_but_keeps_load_ms() {
    let path = tmp_file("vision_stats_commit.aegon");
    build_tiny_qwen35_vision_aegon(&path);

    let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();
    let mut opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_path.as_ptr();
    opts.route = AegonRoute::Cpu;
    opts.threads = 1;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_load(&opts, &mut engine) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_model_has_vision(engine) }, 1);

    let small_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 4,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        seed: 1,
        speculative_mode: 0,
    };
    let mut small_sess: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(engine, &small_opts, &mut small_sess) }, AegonStatus::Ok);

    let prompt = format!("t4{}t5", aegon_core::vision::IMAGE_MARKER);
    let rgb = [128u8; 8 * 8 * 3];
    let img = AegonImage {
        struct_size: std::mem::size_of::<AegonImage>(),
        rgb: rgb.as_ptr(),
        width: 8,
        height: 8,
        stride: 0,
        max_tokens: 8,
    };
    let st = unsafe {
        aegon_session_prefill_multimodal(
            small_sess,
            prompt.as_ptr().cast(),
            prompt.len(),
            &img,
            1,
        )
    };
    assert_eq!(st, AegonStatus::ErrInputTooLong);
    let mut vs = AegonVisionStats {
        struct_size: std::mem::size_of::<AegonVisionStats>(),
        images: 99,
        image_tokens: 99,
        encode_ms: 99.0,
        load_ms: -1.0,
        encoder_route: AegonRoute::Gpu,
    };
    assert_eq!(unsafe { aegon_session_get_vision_stats(small_sess, &mut vs) }, AegonStatus::Ok);
    assert_eq!(vs.images, 0, "failed prefill must not increment vision images");
    assert_eq!(vs.image_tokens, 0, "failed prefill must not increment image_tokens");
    assert_eq!(vs.encode_ms, 0.0, "failed prefill must not add encode_ms");
    assert!(vs.load_ms >= 0.0, "load_ms must be preserved");
    assert!(
        unsafe { (*engine).vision.as_ref().unwrap().is_loaded() },
        "encoder must remain cached after failed prefill"
    );

    let ok_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 64,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        seed: 1,
        speculative_mode: 0,
    };
    let mut ok_sess: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(engine, &ok_opts, &mut ok_sess) }, AegonStatus::Ok);
    let st2 = unsafe {
        aegon_session_prefill_multimodal(
            ok_sess,
            prompt.as_ptr().cast(),
            prompt.len(),
            &img,
            1,
        )
    };
    assert_eq!(st2, AegonStatus::Ok);
    let mut vs2 = AegonVisionStats {
        struct_size: std::mem::size_of::<AegonVisionStats>(),
        images: 0,
        image_tokens: 0,
        encode_ms: 0.0,
        load_ms: -1.0,
        encoder_route: AegonRoute::Gpu,
    };
    assert_eq!(unsafe { aegon_session_get_vision_stats(ok_sess, &mut vs2) }, AegonStatus::Ok);
    assert_eq!(vs2.images, 1);
    assert!(vs2.image_tokens > 0);
    assert!(vs2.encode_ms >= 0.0);
    assert_eq!(vs2.load_ms, 0.0, "cached encoder must not reload");
    assert_eq!(vs2.encoder_route, AegonRoute::Cpu);

    unsafe {
        aegon_session_destroy(small_sess);
        aegon_session_destroy(ok_sess);
        aegon_unload(engine);
    }
    let _ = std::fs::remove_file(&path);
}

struct SyntheticQwen35DraftFixture {
    target_path: PathBuf,
    dspark_dir: PathBuf,
    qwen_mtp_dir: PathBuf,
    invalid_non_dspark_dir: PathBuf,
    missing_weights_mtp_dir: PathBuf,
}

impl Drop for SyntheticQwen35DraftFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.target_path);
        let _ = std::fs::remove_dir_all(&self.dspark_dir);
        let _ = std::fs::remove_dir_all(&self.qwen_mtp_dir);
        let _ = std::fs::remove_dir_all(&self.invalid_non_dspark_dir);
        let _ = std::fs::remove_dir_all(&self.missing_weights_mtp_dir);
    }
}

impl SyntheticQwen35DraftFixture {
    fn build(tag: &str) -> Self {
        use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
        use aegon_core::format::{AegonWriter, ArchId, DType};

        let (hs, inter, nh, nkv, hd, vocab, conv_k) = (32, 64, 2, 1, 16, 32, 3);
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

        let mut seed = 0xC401_C405u64;
        let mut nf = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.3
        };
        let mut mk_f32_bytes = |n: usize| -> Vec<u8> {
            (0..n).flat_map(|_| nf().to_le_bytes()).collect()
        };
        let ones_bytes = |n: usize| -> Vec<u8> {
            (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
        };
        let zeros_bytes = |n: usize| -> Vec<u8> { vec![0u8; n * 4] };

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
            pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
        };

        let target_path = tmp_file(&format!("{tag}_target.aegon"));
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let mut wr = AegonWriter::create(
            &target_path,
            ArchId::GqaDense,
            &target_cfg.to_json_bytes(),
            &dummy_tok.to_bytes(),
        )
        .unwrap();
        wr.add_tensor("token_embd.weight", DType::F32, &[vocab as u64, hs as u64], &mk_f32_bytes(vocab * hs)).unwrap();
        wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
        for (l, &k) in layer_kinds.iter().enumerate() {
            wr.add_tensor(&format!("blk.{l}.attn_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.post_attention_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
            if k == DenseLayerKind::ShortConv {
                wr.add_tensor(&format!("blk.{l}.shortconv.in_proj.weight"), DType::F32, &[(3 * hs) as u64, hs as u64], &mk_f32_bytes(3 * hs * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.shortconv.out_proj.weight"), DType::F32, &[hs as u64, hs as u64], &mk_f32_bytes(hs * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.shortconv.conv.weight"), DType::F32, &[hs as u64, conv_k as u64], &mk_f32_bytes(hs * conv_k)).unwrap();
            } else {
                wr.add_tensor(&format!("blk.{l}.attn_q.weight"), DType::F32, &[q_dim as u64, hs as u64], &mk_f32_bytes(q_dim * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_k.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_bytes(kv_dim * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_v.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_bytes(kv_dim * hs)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_output.weight"), DType::F32, &[hs as u64, q_dim as u64], &mk_f32_bytes(hs * q_dim)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_q_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
                wr.add_tensor(&format!("blk.{l}.attn_k_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
            }
            wr.add_tensor(&format!("blk.{l}.ffn_gate.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_bytes(inter * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.ffn_up.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_bytes(inter * hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.ffn_down.weight"), DType::F32, &[hs as u64, inter as u64], &mk_f32_bytes(hs * inter)).unwrap();
        }
        wr.finish().unwrap();

        let write_safetensors = |path: &Path, tensors: &[(String, Vec<usize>, Vec<u8>)]| {
            let mut hdr_entries = Vec::new();
            let mut payload = Vec::new();
            for (name, shape, data) in tensors {
                let s = payload.len();
                payload.extend_from_slice(data);
                let e = payload.len();
                let ss = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
                hdr_entries.push(format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{ss}],\"data_offsets\":[{s},{e}]}}"));
            }
            let hdr = format!("{{{}}}", hdr_entries.join(","));
            let mut bytes = Vec::with_capacity(8 + hdr.len() + payload.len());
            bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            bytes.extend_from_slice(hdr.as_bytes());
            bytes.extend_from_slice(&payload);
            std::fs::write(path, &bytes).unwrap();
        };

        let dspark_dir = tmp_file(&format!("{tag}_dspark"));
        std::fs::create_dir_all(&dspark_dir).unwrap();
        let rank = 32usize;
        let d_cfg_json = format!(
            "{{\"architectures\":[\"Lfm2DSparkDraftModel\"],\"hidden_size\":{hs},\"num_hidden_layers\":2,\"num_attention_heads\":{nh},\"num_key_value_heads\":{nkv},\"head_dim\":{hd},\"intermediate_size\":{inter},\"rms_norm_eps\":1e-5,\"vocab_size\":{vocab},\"rope_theta\":10000.0,\"block_size\":7,\"dflash_config\":{{\"mask_token_id\":31,\"target_layer_ids\":[0,2,3],\"num_target_layers\":4}},\"markov_rank\":{rank},\"rope_is_neox_style\":false,\"enable_confidence_head\":true,\"markov_head_type\":\"vanilla\"}}"
        );
        std::fs::write(dspark_dir.join("config.json"), &d_cfg_json).unwrap();
        let aux_dim = 3 * hs;
        let mut ds_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            ("fc.weight".into(), vec![hs, aux_dim], mk_f32_bytes(hs * aux_dim)),
            ("hidden_norm.weight".into(), vec![hs], ones_bytes(hs)),
            ("norm.weight".into(), vec![hs], ones_bytes(hs)),
            ("markov_head.markov_w1.weight".into(), vec![vocab, rank], mk_f32_bytes(vocab * rank)),
            ("markov_head.markov_w2.weight".into(), vec![vocab, rank], mk_f32_bytes(vocab * rank)),
            ("confidence_head.proj.weight".into(), vec![1, hs + rank], mk_f32_bytes(hs + rank)),
            ("confidence_head.proj.bias".into(), vec![1], 0.5f32.to_le_bytes().to_vec()),
        ];
        for l in 0..2 {
            ds_tensors.push((format!("layers.{l}.input_layernorm.weight"), vec![hs], ones_bytes(hs)));
            ds_tensors.push((format!("layers.{l}.post_attention_layernorm.weight"), vec![hs], ones_bytes(hs)));
            ds_tensors.push((format!("layers.{l}.self_attn.q_proj.weight"), vec![q_dim, hs], mk_f32_bytes(q_dim * hs)));
            ds_tensors.push((format!("layers.{l}.self_attn.k_proj.weight"), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)));
            ds_tensors.push((format!("layers.{l}.self_attn.v_proj.weight"), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)));
            ds_tensors.push((format!("layers.{l}.self_attn.o_proj.weight"), vec![hs, q_dim], mk_f32_bytes(hs * q_dim)));
            ds_tensors.push((format!("layers.{l}.self_attn.q_norm.weight"), vec![hd], ones_bytes(hd)));
            ds_tensors.push((format!("layers.{l}.self_attn.k_norm.weight"), vec![hd], ones_bytes(hd)));
            ds_tensors.push((format!("layers.{l}.mlp.gate_proj.weight"), vec![inter, hs], mk_f32_bytes(inter * hs)));
            ds_tensors.push((format!("layers.{l}.mlp.up_proj.weight"), vec![inter, hs], mk_f32_bytes(inter * hs)));
            ds_tensors.push((format!("layers.{l}.mlp.down_proj.weight"), vec![hs, inter], mk_f32_bytes(hs * inter)));
        }
        write_safetensors(&dspark_dir.join("model.safetensors"), &ds_tensors);

        let qwen_mtp_dir = tmp_file(&format!("{tag}_qwen_mtp"));
        std::fs::create_dir_all(&qwen_mtp_dir).unwrap();
        let q_cfg_json = format!(
            "{{\"vocab_size\":{vocab},\"hidden_size\":{hs},\"intermediate_size\":{inter},\"num_attention_heads\":{nh},\"num_key_value_heads\":{nkv},\"head_dim\":{hd},\"rope_parameters\":{{\"rope_theta\":10000.0,\"partial_rotary_factor\":1.0}},\"rms_norm_eps\":1e-5}}"
        );
        std::fs::write(qwen_mtp_dir.join("config.json"), &q_cfg_json).unwrap();
        let q_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            ("mtp.pre_fc_norm_embedding.weight".into(), vec![hs], zeros_bytes(hs)),
            ("mtp.pre_fc_norm_hidden.weight".into(), vec![hs], zeros_bytes(hs)),
            ("mtp.fc.weight".into(), vec![hs, 2 * hs], mk_f32_bytes(hs * 2 * hs)),
            ("mtp.layers.0.input_layernorm.weight".into(), vec![hs], zeros_bytes(hs)),
            ("mtp.layers.0.self_attn.q_proj.weight".into(), vec![q_dim * 2, hs], mk_f32_bytes(q_dim * 2 * hs)),
            ("mtp.layers.0.self_attn.k_proj.weight".into(), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)),
            ("mtp.layers.0.self_attn.v_proj.weight".into(), vec![kv_dim, hs], mk_f32_bytes(kv_dim * hs)),
            ("mtp.layers.0.self_attn.o_proj.weight".into(), vec![hs, q_dim], mk_f32_bytes(hs * q_dim)),
            ("mtp.layers.0.self_attn.q_norm.weight".into(), vec![hd], zeros_bytes(hd)),
            ("mtp.layers.0.self_attn.k_norm.weight".into(), vec![hd], zeros_bytes(hd)),
            ("mtp.layers.0.post_attention_layernorm.weight".into(), vec![hs], zeros_bytes(hs)),
            ("mtp.layers.0.mlp.gate_proj.weight".into(), vec![inter, hs], mk_f32_bytes(inter * hs)),
            ("mtp.layers.0.mlp.up_proj.weight".into(), vec![inter, hs], mk_f32_bytes(inter * hs)),
            ("mtp.layers.0.mlp.down_proj.weight".into(), vec![hs, inter], mk_f32_bytes(hs * inter)),
            ("mtp.norm.weight".into(), vec![hs], zeros_bytes(hs)),
        ];
        write_safetensors(&qwen_mtp_dir.join("mtp.safetensors"), &q_tensors);

        let invalid_non_dspark_dir = tmp_file(&format!("{tag}_bad_mtp"));
        std::fs::create_dir_all(&invalid_non_dspark_dir).unwrap();
        std::fs::write(invalid_non_dspark_dir.join("config.json"), b"{not valid json").unwrap();

        let missing_weights_mtp_dir = tmp_file(&format!("{tag}_missing_mtp"));
        std::fs::create_dir_all(&missing_weights_mtp_dir).unwrap();
        std::fs::write(missing_weights_mtp_dir.join("config.json"), &q_cfg_json).unwrap();

        Self {
            target_path,
            dspark_dir,
            qwen_mtp_dir,
            invalid_non_dspark_dir,
            missing_weights_mtp_dir,
        }
    }
}

#[test]
fn dspark_paused_for_session_allows_turn2_prefill_and_decode() {
    let fx = SyntheticQwen35DraftFixture::build("c4_01_pause");
    let c_target = CString::new(fx.target_path.to_string_lossy().as_ref()).unwrap();
    let mut opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_target.as_ptr();
    opts.route = AegonRoute::Cpu;
    opts.threads = 2;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_load(&opts, &mut engine) }, AegonStatus::Ok);

    let s_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 128,
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        seed: 42,
        speculative_mode: 0,
    };
    let mut base_s: *mut AegonSession = std::ptr::null_mut();
    let mut spec_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut base_s) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut spec_s) }, AegonStatus::Ok);
    unsafe {
        (*base_s).speculative_enabled = false;
        (*spec_s).speculative_enabled = true;
    }
    let c_dspark = CString::new(fx.dspark_dir.to_string_lossy().as_ref()).unwrap();
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_dspark.as_ptr()) }, AegonStatus::Ok);

    unsafe {
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: Vec::new(),
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
        (*spec_s).spec_policy.record_plain(1.0);
        for _ in 0..6 {
            (*spec_s).spec_policy.record_mtp_verify(3, 10.0, 3, 10.0, 0, &[0.1, 0.1, 0.1], false);
        }
    }

    let run_turn = |s: *mut AegonSession, prompt: &[i32], steps: usize| -> Vec<i32> {
        assert_eq!(
            unsafe { aegon_session_prefill(s, prompt.as_ptr(), prompt.len()) },
            AegonStatus::Ok,
            "prefill failed: {}",
            unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy()
        );
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            let mut tok = -1i32;
            assert_eq!(unsafe { aegon_session_decode_step(s, &mut tok) }, AegonStatus::Ok);
            out.push(tok);
        }
        out
    };

    let p1 = [1i32, 2, 3, 4, 5, 6];
    let p2 = [7i32, 8, 9, 10];
    let b1 = run_turn(base_s, &p1, 8);
    let s1 = run_turn(spec_s, &p1, 8);
    assert_eq!(b1, s1, "Turn 1 mismatch");
    unsafe {
        assert!((*spec_s).spec_policy.is_paused(), "expected adaptive pause on Turn 1");
        assert!(
            !(*spec_s).dspark_cpu_aux_buf.is_empty(),
            "paused CPU DSpark should buffer skipped aux rows for cheap recovery"
        );
    }

    let b2 = run_turn(base_s, &p2, 8);
    let s2 = run_turn(spec_s, &p2, 8);
    assert_eq!(b2, s2, "Turn 2 mismatch after DSpark pause");

    unsafe {
        aegon_session_reset(base_s);
        aegon_session_reset(spec_s);
        assert!(!(*spec_s).dspark_paused_for_session);
        assert!(!(*spec_s).spec_policy.is_paused());
        assert!((*spec_s).dspark_cpu_aux_buf.is_empty());
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![3],
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
    }
    let b1_post = run_turn(base_s, &p1, 8);
    let s1_post = run_turn(spec_s, &p1, 8);
    assert_eq!(b1_post, s1_post, "Post-reset Turn 1 mismatch");

    unsafe {
        aegon_session_destroy(base_s);
        aegon_session_destroy(spec_s);
        aegon_unload(engine);
    }
}

#[test]
fn draft_model_detach_error_isolation_and_dspark_to_qwen35_switch() {
    let fx = SyntheticQwen35DraftFixture::build("c4_05_switch");
    let c_target = CString::new(fx.target_path.to_string_lossy().as_ref()).unwrap();
    let mut opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_target.as_ptr();
    opts.route = AegonRoute::Cpu;
    opts.threads = 2;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_load(&opts, &mut engine) }, AegonStatus::Ok);

    let s_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 128,
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        seed: 42,
        speculative_mode: 0,
    };
    let mut base_s: *mut AegonSession = std::ptr::null_mut();
    let mut spec_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut base_s) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut spec_s) }, AegonStatus::Ok);
    unsafe {
        (*base_s).speculative_enabled = false;
        (*spec_s).speculative_enabled = true;
    }

    let c_dspark = CString::new(fx.dspark_dir.to_string_lossy().as_ref()).unwrap();
    let c_qwen = CString::new(fx.qwen_mtp_dir.to_string_lossy().as_ref()).unwrap();
    let c_bad = CString::new(fx.invalid_non_dspark_dir.to_string_lossy().as_ref()).unwrap();
    let c_missing = CString::new(fx.missing_weights_mtp_dir.to_string_lossy().as_ref()).unwrap();
    let c_empty = CString::new("").unwrap();

    for detach_ptr in [std::ptr::null(), c_empty.as_ptr()] {
        assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_dspark.as_ptr()) }, AegonStatus::Ok);
        unsafe {
            assert!(!(*spec_s).dspark_tap_layers.is_empty());
            (*spec_s).dspark_paused_for_session = true;
            assert_eq!(aegon_session_set_draft_model(spec_s, detach_ptr), AegonStatus::Ok);
            assert!((*spec_s).dspark_tap_layers.is_empty());
            assert!(!(*spec_s).dspark_paused_for_session);
            aegon_session_reset(spec_s);
            assert!((*spec_s).dspark_tap_layers.is_empty());
            assert!(!(*spec_s).dspark_paused_for_session);
        }
        let p = [1i32, 2, 3, 4];
        assert_eq!(unsafe { aegon_session_prefill(spec_s, p.as_ptr(), p.len()) }, AegonStatus::Ok);
        let mut tok = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut tok) }, AegonStatus::Ok);
        assert!(unsafe { (*spec_s).inner.verify_aux_hidden(0).is_empty() });
        unsafe { aegon_session_reset(spec_s) };
    }

    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_dspark.as_ptr()) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_bad.as_ptr()) }, AegonStatus::ErrModelInvalid);
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_missing.as_ptr()) }, AegonStatus::ErrModelInvalid);
    unsafe {
        assert!((*spec_s).mtp_drafter.as_ref().is_some_and(|d| d.is_dspark()));
        assert_eq!((*spec_s).spec_max_k, 7);
        assert_eq!((*spec_s).spec_policy.cost_model(), DraftCostModel::FixedPass);
        assert!(!(*spec_s).spec_policy.cold_start_guard());
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![3],
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
    }
    let p1 = [1i32, 2, 3, 4, 5, 6];
    let p2 = [7i32, 8, 9, 10];
    let run_turn = |s: *mut AegonSession, prompt: &[i32], steps: usize| -> Vec<i32> {
        assert_eq!(unsafe { aegon_session_prefill(s, prompt.as_ptr(), prompt.len()) }, AegonStatus::Ok);
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            let mut tok = -1i32;
            assert_eq!(unsafe { aegon_session_decode_step(s, &mut tok) }, AegonStatus::Ok);
            out.push(tok);
        }
        out
    };
    let b1 = run_turn(base_s, &p1, 8);
    let s1 = run_turn(spec_s, &p1, 8);
    assert_eq!(b1, s1, "DSpark broken after rejected replacement draft dir");
    let mut st = AegonSpecStats::default();
    assert_eq!(unsafe { aegon_session_get_spec_stats(spec_s, &mut st) }, AegonStatus::Ok);
    assert!(st.mtp_rounds > 0);

    unsafe {
        aegon_session_reset(base_s);
        aegon_session_reset(spec_s);
    }
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_qwen.as_ptr()) }, AegonStatus::Ok);
    unsafe {
        assert!((*spec_s).mtp_drafter.as_ref().is_some_and(|d| d.is_qwen35()));
        assert_eq!((*spec_s).spec_max_k, 3);
        assert_eq!((*spec_s).spec_policy.cost_model(), DraftCostModel::PerToken);
        assert!((*spec_s).dspark_tap_layers.is_empty());
        assert!(!(*spec_s).dspark_paused_for_session);
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![3, 2, 1],
            disable_ngram: true,
            corrupt_pos_pattern: vec![None, Some(0), Some(1)],
        });
    }
    let b1_q = run_turn(base_s, &p1, 8);
    let s1_q = run_turn(spec_s, &p1, 8);
    assert_eq!(b1_q, s1_q, "Turn 1 mismatch after DSpark -> Qwen3.5 MTP switch");
    let b2_q = run_turn(base_s, &p2, 8);
    let s2_q = run_turn(spec_s, &p2, 8);
    assert_eq!(b2_q, s2_q, "Turn 2 mismatch after DSpark -> Qwen3.5 MTP switch");
    let mut st2 = AegonSpecStats::default();
    assert_eq!(unsafe { aegon_session_get_spec_stats(spec_s, &mut st2) }, AegonStatus::Ok);
    assert!(st2.mtp_rounds > 0);

    unsafe {
        aegon_session_destroy(base_s);
        aegon_session_destroy(spec_s);
        aegon_unload(engine);
    }
}

#[test]
fn ffi_rejects_invalid_enum_values_negative_tokens_and_oversized_slices() {
    let c_dummy = CString::new("/tmp/does_not_matter.aegon").unwrap();
    for bad_route in [-1 as c_int, 4, 5, 999, c_int::MIN, c_int::MAX] {
        let raw = RawAegonOptions {
            struct_size: std::mem::size_of::<RawAegonOptions>(),
            model_path: c_dummy.as_ptr(),
            route: bad_route,
            threads: 1,
            low_priority: 1,
            npu_wait_ms: DEFAULT_NPU_WAIT_MS,
            dsp_lib_dir: std::ptr::null(),
            vk_cache_path: std::ptr::null(),
            max_context_len: 0,
            speculative_mode: 0,
            moe_top_k: 0,
            skip_routes: 0,
        };
        let mut engine: *mut AegonEngine = std::ptr::null_mut();
        let st = unsafe {
            aegon_load(
                (&raw as *const RawAegonOptions).cast::<AegonOptions>(),
                &mut engine,
            )
        };
        assert_eq!(st, AegonStatus::ErrInvalidUse, "route={bad_route}");
        assert!(engine.is_null());
        let err = unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy();
        assert!(err.contains("invalid route"), "unexpected err: {err}");
    }

    let c_in = CString::new("/tmp/does_not_matter_in.gguf").unwrap();
    let c_out = CString::new("/tmp/does_not_matter_out.aegon").unwrap();
    for bad_profile in [-1 as c_int, 3, 42, c_int::MIN, c_int::MAX] {
        let st = unsafe {
            aegon_pack_file(
                c_in.as_ptr(),
                c_out.as_ptr(),
                bad_profile,
                None,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(st, AegonStatus::ErrInvalidUse, "profile={bad_profile}");
        let st2 = unsafe {
            aegon_pack_file_with_vision(
                c_in.as_ptr(),
                std::ptr::null(),
                c_out.as_ptr(),
                bad_profile,
                None,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(st2, AegonStatus::ErrInvalidUse, "profile={bad_profile}");
    }

    let path = tmp_file("ffi_hardening_model.aegon");
    build_tiny_qwen35_vision_aegon(&path);
    let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();
    let mut e_opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut e_opts, std::mem::size_of::<AegonOptions>()) };
    e_opts.model_path = c_path.as_ptr();
    e_opts.route = AegonRoute::Cpu;
    e_opts.threads = 1;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_load(&e_opts, &mut engine) }, AegonStatus::Ok);
    let s_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 64,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        seed: 1,
        speculative_mode: 0,
    };
    let mut sess: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut sess) }, AegonStatus::Ok);

    let bad_toks = [1i32, -1, 2];
    assert_eq!(
        unsafe { aegon_session_prefill(sess, bad_toks.as_ptr(), bad_toks.len()) },
        AegonStatus::ErrInput
    );
    assert_eq!(unsafe { session_pos(sess) }, 0);
    let min_tok = [i32::MIN];
    assert_eq!(
        unsafe { aegon_session_prefill(sess, min_tok.as_ptr(), min_tok.len()) },
        AegonStatus::ErrInput
    );
    assert_eq!(unsafe { session_pos(sess) }, 0);

    let huge_i32_len = (isize::MAX as usize) / std::mem::size_of::<i32>() + 1;
    let dummy_tok = 1i32;
    assert_eq!(
        unsafe { aegon_session_prefill(sess, &dummy_tok, huge_i32_len) },
        AegonStatus::ErrInvalidUse
    );
    let mut out_count = 0usize;
    let dummy_text = b"hi";
    assert_eq!(
        unsafe {
            aegon_tokenize(
                engine,
                dummy_text.as_ptr().cast(),
                (isize::MAX as usize) + 1,
                0,
                std::ptr::null_mut(),
                0,
                &mut out_count,
            )
        },
        AegonStatus::ErrInvalidUse
    );
    let mut dummy_out = 0i32;
    assert_eq!(
        unsafe {
            aegon_tokenize(
                engine,
                dummy_text.as_ptr().cast(),
                dummy_text.len(),
                0,
                &mut dummy_out,
                huge_i32_len,
                &mut out_count,
            )
        },
        AegonStatus::ErrInvalidUse
    );

    let dummy_px = [0u8; 3];
    let huge_img = AegonImage {
        struct_size: std::mem::size_of::<AegonImage>(),
        rgb: dummy_px.as_ptr(),
        width: u32::MAX,
        height: 1,
        stride: 0,
        max_tokens: 0,
    };
    let prompt = format!("t4{}t5", aegon_core::vision::IMAGE_MARKER);
    assert_eq!(
        unsafe {
            aegon_session_prefill_multimodal(
                sess,
                prompt.as_ptr().cast(),
                (isize::MAX as usize) + 1,
                std::ptr::null(),
                0,
            )
        },
        AegonStatus::ErrInvalidUse
    );
    let huge_img_count = (isize::MAX as usize) / std::mem::size_of::<AegonImage>() + 1;
    assert_eq!(
        unsafe {
            aegon_session_prefill_multimodal(
                sess,
                prompt.as_ptr().cast(),
                prompt.len(),
                &huge_img,
                huge_img_count,
            )
        },
        AegonStatus::ErrInvalidUse
    );
    assert_eq!(
        unsafe {
            aegon_session_prefill_multimodal(
                sess,
                prompt.as_ptr().cast(),
                prompt.len(),
                &huge_img,
                1,
            )
        },
        AegonStatus::ErrInput
    );

    let st_panic = ffi_status_guard("test_panic", AegonStatus::ErrInternal, || {
        panic!("synthetic ffi panic")
    });
    assert_eq!(st_panic, AegonStatus::ErrInternal);
    let err = unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy();
    assert!(err.contains("internal panic in test_panic"), "unexpected err: {err}");

    unsafe {
        aegon_session_destroy(sess);
        aegon_unload(engine);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn session_speculative_mode_inherits_engine_and_allows_explicit_override() {
    let path = tmp_file("session_spec_mode.aegon");
    build_tiny_qwen35_vision_aegon(&path);
    let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();

    for (eng_mode, expected_default) in [
        (AegonSpeculativeMode::Off, false),
        (AegonSpeculativeMode::On, true),
    ] {
        let mut e_opts = AegonOptions::default();
        unsafe { aegon_options_init(&mut e_opts, std::mem::size_of::<AegonOptions>()) };
        e_opts.model_path = c_path.as_ptr();
        e_opts.route = AegonRoute::Cpu;
        e_opts.threads = 1;
        e_opts.max_context_len = 512;
        e_opts.speculative_mode = eng_mode as u32;
        let mut engine: *mut AegonEngine = std::ptr::null_mut();
        assert_eq!(unsafe { aegon_load(&e_opts, &mut engine) }, AegonStatus::Ok);

        let cases = [
            (AegonSpeculativeMode::Default as u32, expected_default),
            (AegonSpeculativeMode::On as u32, true),
            (AegonSpeculativeMode::Off as u32, false),
        ];
        for (sess_mode, expected) in cases {
            let s_opts = AegonSessionOpts {
                struct_size: std::mem::size_of::<AegonSessionOpts>(),
                max_context_len: 64,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 1,
                seed: 1,
                speculative_mode: sess_mode,
            };
            let mut sess: *mut AegonSession = std::ptr::null_mut();
            assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut sess) }, AegonStatus::Ok);
            assert_eq!(unsafe { (*sess).speculative_enabled }, expected);
            unsafe { aegon_session_destroy(sess) };
        }

        let bad_s_opts = AegonSessionOpts {
            struct_size: std::mem::size_of::<AegonSessionOpts>(),
            max_context_len: 64,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: 1,
            speculative_mode: 9,
        };
        let mut bad_sess: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(
            unsafe { aegon_session_create(engine, &bad_s_opts, &mut bad_sess) },
            AegonStatus::ErrInvalidUse
        );
        assert!(bad_sess.is_null());

        unsafe { aegon_unload(engine) };
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn choose_hexagon_max_ctx_enforces_explicit_and_default_rules() {
    assert_eq!(choose_hexagon_max_ctx(1024, 8192, 9472, false), Ok(1024));
    assert_eq!(choose_hexagon_max_ctx(16384, 8192, 65536, false), Ok(16384));
    assert_eq!(choose_hexagon_max_ctx(16384, 8192, 45568, true), Ok(16384));
    assert_eq!(choose_hexagon_max_ctx(9472, 8192, 9472, false), Ok(9472));

    let err = choose_hexagon_max_ctx(16384, 8192, 9472, false).unwrap_err();
    assert!(err.contains("16384"), "missing requested in err: {err}");
    assert!(err.contains("9472"), "missing limit in err: {err}");

    let err_zero = choose_hexagon_max_ctx(4096, 8192, 0, false).unwrap_err();
    assert!(err_zero.contains("4096"), "missing requested in err: {err_zero}");
    assert!(err_zero.contains('0'), "missing limit in err: {err_zero}");

    assert_eq!(choose_hexagon_max_ctx(0, 8192, 65536, false), Ok(8192));
    assert_eq!(choose_hexagon_max_ctx(0, 8192, 4096, false), Ok(4096));
    assert_eq!(choose_hexagon_max_ctx(0, 8192, 45568, true), Ok(4096));
    assert_eq!(choose_hexagon_max_ctx(0, 8192, 2048, true), Ok(2048));
    assert!(choose_hexagon_max_ctx(0, 8192, 0, false).is_err());
    assert!(choose_hexagon_max_ctx(0, 8192, 0, true).is_err());

    assert_eq!(resolve_engine_max_ctx_with_env(4096, None), (4096, 4096));
    assert_eq!(resolve_engine_max_ctx_with_env(4096, Some("16384")), (4096, 4096));
    assert_eq!(resolve_engine_max_ctx_with_env(64, None), (256, 256));
    assert_eq!(resolve_engine_max_ctx_with_env(0, Some("12288")), (12288, 12288));
    assert_eq!(resolve_engine_max_ctx_with_env(0, Some("128")), (0, 8192));
    assert_eq!(resolve_engine_max_ctx_with_env(0, Some("not-a-num")), (0, 8192));
    assert_eq!(resolve_engine_max_ctx_with_env(0, None), (0, 8192));
}

fn build_tiny_gqa_aegon_for_ctx_tests(path: &Path, head_dim: usize, max_pos: Option<usize>) {
    use aegon_core::format::{AegonWriter, ArchId, DType};
    let hs = 256usize;
    let nh = 4usize;
    let nkv = 2usize;
    let inter = 256usize;
    let vocab = 64usize;
    let q_dim = nh * head_dim;
    let kv_dim = nkv * head_dim;

    let max_pos_field = match max_pos {
        Some(n) => format!(r#""max_position_embeddings":{n},"#),
        None => String::new(),
    };
    let cfg_json = format!(
        r#"{{"model_type":"gqa_dense","hidden_size":{hs},"intermediate_size":{inter},"num_hidden_layers":1,"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{head_dim},"vocab_size":{vocab},"rms_norm_eps":1e-6,"rope_theta":10000.0,"partial_rotary_factor":1.0,"full_attention_interval":1,"ssm_conv_kernel":0,"ssm_state_size":0,"ssm_num_k_heads":0,"ssm_num_v_heads":0,"ssm_inner_size":0,"eos_token_ids":[0],"tie_word_embeddings":true,"gated_attention":false,"qk_norm":false,"attention_scale":0.125,{max_pos_field}"layer_kinds":["full_attn"]}}"#
    );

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
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
    };

    let zeros = |n: usize| vec![0u8; n * 4];
    let mut wr = AegonWriter::create(
        path,
        ArchId::GqaDense,
        cfg_json.as_bytes(),
        &dummy_tok.to_bytes(),
    )
    .unwrap();
    wr.add_tensor("token_embd.weight", DType::F32, &[vocab as u64, hs as u64], &zeros(vocab * hs)).unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &zeros(hs)).unwrap();
    wr.add_tensor("blk.0.attn_norm.weight", DType::F32, &[hs as u64], &zeros(hs)).unwrap();
    wr.add_tensor("blk.0.post_attention_norm.weight", DType::F32, &[hs as u64], &zeros(hs)).unwrap();
    wr.add_tensor("blk.0.attn_q.weight", DType::F32, &[q_dim as u64, hs as u64], &zeros(q_dim * hs)).unwrap();
    wr.add_tensor("blk.0.attn_k.weight", DType::F32, &[kv_dim as u64, hs as u64], &zeros(kv_dim * hs)).unwrap();
    wr.add_tensor("blk.0.attn_v.weight", DType::F32, &[kv_dim as u64, hs as u64], &zeros(kv_dim * hs)).unwrap();
    wr.add_tensor("blk.0.attn_output.weight", DType::F32, &[hs as u64, q_dim as u64], &zeros(hs * q_dim)).unwrap();
    wr.add_tensor("blk.0.ffn_gate.weight", DType::F32, &[inter as u64, hs as u64], &zeros(inter * hs)).unwrap();
    wr.add_tensor("blk.0.ffn_up.weight", DType::F32, &[inter as u64, hs as u64], &zeros(inter * hs)).unwrap();
    wr.add_tensor("blk.0.ffn_down.weight", DType::F32, &[hs as u64, inter as u64], &zeros(hs * inter)).unwrap();
    wr.finish().unwrap();
}

#[test]
fn cpu_only_build_resolves_auto_to_cpu_and_rejects_accelerators() {
    use AegonRoute::*;
    assert_eq!(resolve_build_route(Auto, true), Ok(Cpu));
    assert_eq!(resolve_build_route(Cpu, true), Ok(Cpu));
    for b in [Npu, Gpu] {
        assert!(resolve_build_route(b, true).unwrap_err().contains("CPU only"));
    }
    for b in [Auto, Cpu, Npu, Gpu] {
        assert_eq!(resolve_build_route(b, false), Ok(b));
    }
}

#[test]
fn aegon_model_max_context_metadata_only_and_unambiguous_zero() {
    let with_max = tmp_file("max_ctx_with_declared.aegon");
    let without_max = tmp_file("max_ctx_without_declared.aegon");
    let unsupported_hex = tmp_file("max_ctx_unsupported_hex.aegon");
    build_tiny_gqa_aegon_for_ctx_tests(&with_max, 64, Some(32768));
    build_tiny_gqa_aegon_for_ctx_tests(&without_max, 64, None);
    build_tiny_gqa_aegon_for_ctx_tests(&unsupported_hex, 16, Some(8192));

    let c_with = CString::new(with_max.to_string_lossy().as_ref()).unwrap();
    let c_without = CString::new(without_max.to_string_lossy().as_ref()).unwrap();
    let c_unsup = CString::new(unsupported_hex.to_string_lossy().as_ref()).unwrap();
    let c_missing = CString::new("/tmp/aegon_nonexistent_max_ctx_model.aegon").unwrap();

    let mut out: u32 = 999;
    assert_eq!(
        unsafe { aegon_model_max_context(99, c_with.as_ptr(), &mut out) },
        AegonStatus::ErrInvalidUse
    );
    assert_eq!(out, 0);
    assert_eq!(
        unsafe { aegon_model_max_context(AegonRoute::Npu as c_int, std::ptr::null(), &mut out) },
        AegonStatus::ErrInvalidUse
    );
    assert_eq!(
        unsafe { aegon_model_max_context(AegonRoute::Npu as c_int, c_with.as_ptr(), std::ptr::null_mut()) },
        AegonStatus::ErrInvalidUse
    );

    out = 999;
    assert_eq!(
        unsafe { aegon_model_max_context(AegonRoute::Npu as c_int, c_missing.as_ptr(), &mut out) },
        AegonStatus::ErrModelInvalid
    );
    assert_eq!(out, 0);

    let mut hex_max: u32 = 0;
    assert_eq!(
        unsafe { aegon_model_max_context(AegonRoute::Npu as c_int, c_with.as_ptr(), &mut hex_max) },
        AegonStatus::Ok
    );
    assert_eq!(hex_max, 32768);

    for route in [AegonRoute::Gpu, AegonRoute::Cpu, AegonRoute::Auto] {
        let mut declared: u32 = 0;
        assert_eq!(
            unsafe { aegon_model_max_context(route as c_int, c_with.as_ptr(), &mut declared) },
            AegonStatus::Ok
        );
        assert_eq!(declared, 32768);
    }

    for route in [AegonRoute::Gpu, AegonRoute::Cpu, AegonRoute::Auto] {
        let mut declared: u32 = 123;
        assert_eq!(
            unsafe { aegon_model_max_context(route as c_int, c_without.as_ptr(), &mut declared) },
            AegonStatus::Ok
        );
        assert_eq!(declared, 0);
    }

    let mut lim: u32 = 123;
    assert_eq!(
        unsafe { aegon_model_max_context(AegonRoute::Npu as c_int, c_unsup.as_ptr(), &mut lim) },
        AegonStatus::ErrHardwareFailed
    );
    assert_eq!(lim, 0);
    let err = unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy();
    assert!(!err.is_empty());

    let mut opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut opts, std::mem::size_of::<AegonOptions>()) };
    opts.model_path = c_with.as_ptr();
    opts.route = AegonRoute::Npu;
    opts.threads = 1;
    opts.max_context_len = 65536;
    let mut engine = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_load(&opts, &mut engine) },
        AegonStatus::ErrHardwareFailed
    );
    assert!(engine.is_null());
    let err = unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy().into_owned();
    assert!(err.contains("65536"), "error should name requested ctx: {err}");
    assert!(err.contains("32768"), "error should name model limit: {err}");

    let _ = std::fs::remove_file(&with_max);
    let _ = std::fs::remove_file(&without_max);
    let _ = std::fs::remove_file(&unsupported_hex);
}

#[test]
fn session_max_ctx_clamps_to_loaded_model_and_reports_via_aegon_session_max_context() {
    assert_eq!(unsafe { aegon_session_max_context(std::ptr::null()) }, 0);

    let path = tmp_file("sess_ctx_bounds.aegon");
    build_tiny_qwen35_vision_aegon(&path);
    let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();

    let mut e_opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut e_opts, std::mem::size_of::<AegonOptions>()) };
    e_opts.model_path = c_path.as_ptr();
    e_opts.route = AegonRoute::Cpu;
    e_opts.threads = 1;
    e_opts.max_context_len = 512;
    let mut cpu_engine = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_load(&e_opts, &mut cpu_engine) }, AegonStatus::Ok);

    let mut sess_big = std::ptr::null_mut();
    let big_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 4096,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        seed: 1,
        speculative_mode: 0,
    };
    assert_eq!(unsafe { aegon_session_create(cpu_engine, &big_opts, &mut sess_big) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_max_context(sess_big) }, 4096);

    let mut sess_def = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(cpu_engine, std::ptr::null(), &mut sess_def) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_max_context(sess_def) }, 2048);

    unsafe {
        aegon_session_destroy(sess_big);
        aegon_session_destroy(sess_def);
        aegon_unload(cpu_engine);
    }

    let ws = WeightSource::open(&path).unwrap();
    let cpu_loaded = Qwen35CpuModel::load(ws).unwrap();
    let meta = CachedModelMeta {
        id: CString::new("fixed").unwrap(),
        name: CString::new("fixed").unwrap(),
        family: CString::new("qwen35").unwrap(),
        license: CString::new("").unwrap(),
        memory_bytes: 0,
        max_context_len: 64,
        vocab_size: cpu_loaded.tokenizer.vocab.len() as u32,
        has_vision: 0,
        is_moe: 0,
        max_loops: 1,
        vtcm_bytes: 0,
    };
    let fixed_engine = AegonEngine {
        model: ModelInner::Qwen35Cpu(Arc::new(cpu_loaded)),
        model_path: path.clone(),
        vision: None,
        coord: Arc::new(EngineCoordinator::new(AegonRoute::Cpu)),
        meta,
        num_threads: 1,
        npu_wait_ms: DEFAULT_NPU_WAIT_MS as u32,
        loaded_max_ctx: Some(64),
        speculative_enabled: true,
        standalone: Mutex::new(None),
    };
    let fixed_ptr = &fixed_engine as *const AegonEngine as *mut AegonEngine;

    for (req_ctx, expected_ctx) in [(32u32, 32u32), (64, 64), (128, 64), (0, 64)] {
        let mut s = std::ptr::null_mut();
        let s_opts = AegonSessionOpts {
            struct_size: std::mem::size_of::<AegonSessionOpts>(),
            max_context_len: req_ctx,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: 1,
            speculative_mode: 0,
        };
        assert_eq!(
            unsafe { aegon_session_create(fixed_ptr, &s_opts, &mut s) },
            AegonStatus::Ok,
            "req_ctx={req_ctx}"
        );
        assert_eq!(
            unsafe { aegon_session_max_context(s) },
            expected_ctx,
            "req_ctx={req_ctx}"
        );
        unsafe { aegon_session_destroy(s) };
    }

    let mut null_opts_sess = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_session_create(fixed_ptr, std::ptr::null(), &mut null_opts_sess) },
        AegonStatus::Ok
    );
    assert_eq!(unsafe { aegon_session_max_context(null_opts_sess) }, 64);
    unsafe { aegon_session_destroy(null_opts_sess) };
    fixed_engine.coord.close_and_drain();

    let _ = std::fs::remove_file(&path);
}

#[test]
fn session_set_sampling_preserves_kv_repro_and_validates_args() {
    use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
    use aegon_core::format::{AegonWriter, ArchId, DType};

    assert_eq!(
        unsafe { aegon_session_set_sampling(std::ptr::null_mut(), 0.7, 0.95, 64, 1) },
        AegonStatus::ErrInvalidUse
    );

    let (hs, inter, nh, nkv, hd, vocab, conv_k) = (32, 64, 2, 1, 16, 32, 3);
    let layer_kinds = vec![DenseLayerKind::FullAttn, DenseLayerKind::FullAttn];
    let cfg = Qwen35Config {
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

    let mut rng = 0x5A11_91E5u64;
    let mut nf_scaled = |scale: f32| -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * scale
    };
    let mut mk_f32_scaled = |n: usize, scale: f32| -> Vec<u8> {
        (0..n).flat_map(|_| nf_scaled(scale).to_le_bytes()).collect()
    };
    let ones = |n: usize| -> Vec<u8> {
        (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
    };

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
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
    };

    let path = tmp_file("set_sampling_synth.aegon");
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let mut wr = AegonWriter::create(
        &path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &dummy_tok.to_bytes(),
    )
    .unwrap();
    wr.add_tensor("token_embd.weight", DType::F32, &[vocab as u64, hs as u64], &mk_f32_scaled(vocab * hs, 0.8)).unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones(hs)).unwrap();
    for l in 0..layer_kinds.len() {
        wr.add_tensor(&format!("blk.{l}.attn_norm.weight"), DType::F32, &[hs as u64], &ones(hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.post_attention_norm.weight"), DType::F32, &[hs as u64], &ones(hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.attn_q.weight"), DType::F32, &[q_dim as u64, hs as u64], &mk_f32_scaled(q_dim * hs, 1.0)).unwrap();
        wr.add_tensor(&format!("blk.{l}.attn_k.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_scaled(kv_dim * hs, 1.0)).unwrap();
        wr.add_tensor(&format!("blk.{l}.attn_v.weight"), DType::F32, &[kv_dim as u64, hs as u64], &mk_f32_scaled(kv_dim * hs, 1.5)).unwrap();
        wr.add_tensor(&format!("blk.{l}.attn_output.weight"), DType::F32, &[hs as u64, q_dim as u64], &mk_f32_scaled(hs * q_dim, 1.5)).unwrap();
        wr.add_tensor(&format!("blk.{l}.attn_q_norm.weight"), DType::F32, &[hd as u64], &ones(hd)).unwrap();
        wr.add_tensor(&format!("blk.{l}.attn_k_norm.weight"), DType::F32, &[hd as u64], &ones(hd)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_gate.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_scaled(inter * hs, 0.1)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_up.weight"), DType::F32, &[inter as u64, hs as u64], &mk_f32_scaled(inter * hs, 0.1)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_down.weight"), DType::F32, &[hs as u64, inter as u64], &mk_f32_scaled(hs * inter, 0.1)).unwrap();
    }
    wr.finish().unwrap();

    let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();
    let mut e_opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut e_opts, std::mem::size_of::<AegonOptions>()) };
    e_opts.model_path = c_path.as_ptr();
    e_opts.route = AegonRoute::Cpu;
    e_opts.threads = 1;
    e_opts.speculative_mode = AegonSpeculativeMode::Off as u32;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_load(&e_opts, &mut engine) }, AegonStatus::Ok);

    let legacy_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 64,
        temperature: -0.5,
        top_p: 1.5,
        top_k: 0,
        seed: 7,
        speculative_mode: AegonSpeculativeMode::Off as u32,
    };
    let mut legacy_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_session_create(engine, &legacy_opts, &mut legacy_s) },
        AegonStatus::Ok
    );
    unsafe { aegon_session_destroy(legacy_s) };

    let greedy_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 128,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 1,
        speculative_mode: AegonSpeculativeMode::Off as u32,
    };
    let mut ref_s: *mut AegonSession = std::ptr::null_mut();
    let mut mut_s: *mut AegonSession = std::ptr::null_mut();
    let mut cold_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(engine, &greedy_opts, &mut ref_s) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_create(engine, &greedy_opts, &mut mut_s) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_create(engine, &greedy_opts, &mut cold_s) }, AegonStatus::Ok);

    let non_finite_cases = [
        (f32::NAN, 0.95f32),
        (f32::INFINITY, 0.95f32),
        (f32::NEG_INFINITY, 0.95f32),
        (0.7f32, f32::NAN),
        (0.7f32, f32::INFINITY),
        (0.7f32, f32::NEG_INFINITY),
    ];
    for (bad_t, bad_p) in non_finite_cases {
        assert_eq!(
            unsafe { aegon_session_set_sampling(mut_s, bad_t, bad_p, 16, 99) },
            AegonStatus::ErrInvalidUse,
            "set_sampling should reject non-finite temp={bad_t}, top_p={bad_p}"
        );
    }
    unsafe {
        assert_eq!((*mut_s).sampler.temperature, 0.0);
        assert_eq!((*mut_s).sampler.top_p, 1.0);
        assert_eq!((*mut_s).sampler.top_k, 0);
    }

    assert_eq!(unsafe { aegon_session_set_sampling(mut_s, -0.5, 1.5, 0, 1) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_set_sampling(mut_s, 0.0, 1.0, 0, 1) }, AegonStatus::Ok);

    let run_turn = |s: *mut AegonSession, prompt: &[i32], steps: usize| -> Vec<i32> {
        assert_eq!(unsafe { aegon_session_prefill(s, prompt.as_ptr(), prompt.len()) }, AegonStatus::Ok);
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            let mut tok = -1i32;
            assert_eq!(unsafe { aegon_session_decode_step(s, &mut tok) }, AegonStatus::Ok);
            out.push(tok);
        }
        out
    };

    let p1 = [1i32, 3, 5, 7, 9, 11, 13, 15];
    let p2 = [2i32, 4, 6, 8];
    let t1_ref = run_turn(ref_s, &p1, 8);
    let t1_mut = run_turn(mut_s, &p1, 8);
    assert_eq!(t1_ref, t1_mut);

    let pos_before = unsafe { (*mut_s).inner.pos() };
    let last_tok_before = unsafe { (*mut_s).last_token };
    assert!(pos_before > p1.len());

    assert_eq!(unsafe { aegon_session_set_sampling(mut_s, 0.8, 0.9, 16, 123) }, AegonStatus::Ok);
    assert_eq!(unsafe { (*mut_s).inner.pos() }, pos_before);
    assert_eq!(unsafe { (*mut_s).last_token }, last_tok_before);

    assert_eq!(unsafe { aegon_session_set_sampling(mut_s, 0.0, 0.0, 64, 999) }, AegonStatus::Ok);
    assert_eq!(unsafe { (*mut_s).inner.pos() }, pos_before);
    assert_eq!(unsafe { (*mut_s).last_token }, last_tok_before);

    let t2_ref = run_turn(ref_s, &p2, 10);
    let t2_mut = run_turn(mut_s, &p2, 10);
    assert_eq!(t2_ref, t2_mut, "continuation after set_sampling must match untouched session");
    assert_eq!(unsafe { (*ref_s).inner.pos() }, unsafe { (*mut_s).inner.pos() });

    let t2_cold = run_turn(cold_s, &p2, 10);
    assert_ne!(t2_mut, t2_cold, "continuation must depend on preserved Turn 1 KV cache");

    let seeded_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 128,
        temperature: 1.2,
        top_p: 0.95,
        top_k: 32,
        seed: 4242,
        speculative_mode: AegonSpeculativeMode::Off as u32,
    };
    let mut fresh_seeded: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(engine, &seeded_opts, &mut fresh_seeded) }, AegonStatus::Ok);
    let seeded_fresh_out = run_turn(fresh_seeded, &p1, 12);

    unsafe { aegon_session_reset(mut_s) };
    assert_eq!(unsafe { aegon_session_set_sampling(mut_s, 1.2, 0.95, 32, 4242) }, AegonStatus::Ok);
    let seeded_via_set = run_turn(mut_s, &p1, 12);
    assert_eq!(seeded_via_set, seeded_fresh_out, "set_sampling with seed S must match fresh session with seed S");

    unsafe { aegon_session_reset(mut_s) };
    let after_reset_out = run_turn(mut_s, &p1, 12);
    assert_ne!(after_reset_out, seeded_via_set, "aegon_session_reset must not reseed the sampler");

    unsafe {
        aegon_session_destroy(fresh_seeded);
        aegon_session_destroy(cold_s);
        aegon_session_destroy(mut_s);
        aegon_session_destroy(ref_s);
        aegon_unload(engine);
    }
    let _ = std::fs::remove_file(&path);
}

fn write_synthetic_dflash2_lfm3_dir(
    dir: &Path,
    hs: usize,
    inter: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    vocab: usize,
    target_layer_ids: &[usize],
    num_target_layers: usize,
    seed_base: u64,
) {
    std::fs::create_dir_all(dir).unwrap();
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let aux_dim = target_layer_ids.len() * hs;
    let conv_g = 32usize;
    let conv_rows = 4 * (hs / conv_g);
    let rank = 32usize;
    let top_k = 4usize;
    let ids_str = target_layer_ids
        .iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let cfg_json = format!(
        "{{\"architectures\":[\"DFlash2DraftLfm3\"],\"model_type\":\"lfm3_dflash2_draft\",\"hidden_size\":{hs},\"num_hidden_layers\":2,\"num_attention_heads\":{nh},\"num_key_value_heads\":{nkv},\"head_dim\":{hd},\"intermediate_size\":{inter},\"rms_norm_eps\":1e-5,\"vocab_size\":{vocab},\"rope_theta\":10000.0,\"block_size\":8,\"mask_token_id\":{},\"target_layer_ids\":[{ids_str}],\"num_target_layers\":{num_target_layers},\"conv_kernel_size\":2,\"conv_group_size\":{conv_g},\"selector_rank\":{rank},\"selector_top_k\":{top_k},\"rope_is_neox_style\":false,\"sliding_window\":64,\"use_sliding_window\":true,\"sliding_window_non_causal\":true}}",
        vocab - 1
    );
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();

    let mut seed = seed_base;
    let mut mk_f32 = |n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = ((seed >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.25;
                v.to_le_bytes()
            })
            .collect()
    };
    let ones = |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("fc.weight".into(), vec![hs, aux_dim], mk_f32(hs * aux_dim)),
        ("hidden_norm.weight".into(), vec![hs], ones(hs)),
        ("norm.weight".into(), vec![hs], ones(hs)),
        ("candidate_selector.hidden_projection.weight".into(), vec![rank, hs], mk_f32(rank * hs)),
        ("candidate_selector.predecessor_codebook".into(), vec![vocab, rank], mk_f32(vocab * rank)),
        ("candidate_selector.successor_codebook".into(), vec![vocab, rank], mk_f32(vocab * rank)),
    ];
    for l in 0..2 {
        tensors.push((format!("layers.{l}.input_layernorm.weight"), vec![hs], ones(hs)));
        tensors.push((format!("layers.{l}.post_attention_layernorm.weight"), vec![hs], ones(hs)));
        tensors.push((format!("layers.{l}.self_attn.q_proj.weight"), vec![q_dim, hs], mk_f32(q_dim * hs)));
        tensors.push((format!("layers.{l}.self_attn.k_proj.weight"), vec![kv_dim, hs], mk_f32(kv_dim * hs)));
        tensors.push((format!("layers.{l}.self_attn.v_proj.weight"), vec![kv_dim, hs], mk_f32(kv_dim * hs)));
        tensors.push((format!("layers.{l}.self_attn.out_proj.weight"), vec![hs, q_dim], mk_f32(hs * q_dim)));
        tensors.push((format!("layers.{l}.self_attn.q_layernorm.weight"), vec![hd], ones(hd)));
        tensors.push((format!("layers.{l}.self_attn.k_layernorm.weight"), vec![hd], ones(hd)));
        tensors.push((format!("layers.{l}.mlp.w1.weight"), vec![inter, hs], mk_f32(inter * hs)));
        tensors.push((format!("layers.{l}.mlp.w3.weight"), vec![inter, hs], mk_f32(inter * hs)));
        tensors.push((format!("layers.{l}.mlp.w2.weight"), vec![hs, inter], mk_f32(hs * inter)));
        tensors.push((format!("layers.{l}.attention_conv.base_kernel"), vec![2, 2, hs], mk_f32(4 * hs)));
        tensors.push((format!("layers.{l}.attention_conv.kernel_projection.weight"), vec![conv_rows, hs], mk_f32(conv_rows * hs)));
        tensors.push((format!("layers.{l}.mlp_conv.base_kernel"), vec![2, 2, hs], mk_f32(4 * hs)));
        tensors.push((format!("layers.{l}.mlp_conv.kernel_projection.weight"), vec![conv_rows, hs], mk_f32(conv_rows * hs)));
    }
    let mut hdr_entries = Vec::new();
    let mut payload = Vec::new();
    for (name, shape, data) in &tensors {
        let s = payload.len();
        payload.extend_from_slice(data);
        let e = payload.len();
        let ss = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        hdr_entries.push(format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{ss}],\"data_offsets\":[{s},{e}]}}"));
    }
    let hdr = format!("{{{}}}", hdr_entries.join(","));
    let mut bytes = Vec::with_capacity(8 + hdr.len() + payload.len());
    bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    bytes.extend_from_slice(hdr.as_bytes());
    bytes.extend_from_slice(&payload);
    std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
}

#[test]
fn dflash_abi_errors_pause_switch_and_handoff_state_roundtrip() {
    use aegon_core::handoff::{HandoffState, KvStateHandoff};

    let fx = SyntheticQwen35DraftFixture::build("dflash_unit");
    let dflash_dir = tmp_file("dflash_unit_dflash2");
    write_synthetic_dflash2_lfm3_dir(&dflash_dir, 32, 64, 2, 1, 16, 32, &[0, 2, 3], 4, 0xDF20_1111);

    let dflash_missing_st = tmp_file("dflash_unit_missing_st");
    std::fs::create_dir_all(&dflash_missing_st).unwrap();
    std::fs::copy(dflash_dir.join("config.json"), dflash_missing_st.join("config.json")).unwrap();

    let dflash_bad_hs = tmp_file("dflash_unit_bad_hs");
    write_synthetic_dflash2_lfm3_dir(&dflash_bad_hs, 128, 128, 2, 1, 64, 32, &[0, 2, 3], 4, 0xDF20_2222);

    let c_target = CString::new(fx.target_path.to_string_lossy().as_ref()).unwrap();
    let mut e_opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut e_opts, std::mem::size_of::<AegonOptions>()) };
    e_opts.model_path = c_target.as_ptr();
    e_opts.route = AegonRoute::Cpu;
    e_opts.threads = 2;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_load(&e_opts, &mut engine) }, AegonStatus::Ok);

    let s_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: 128,
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        seed: 42,
        speculative_mode: 0,
    };
    let mut base_s: *mut AegonSession = std::ptr::null_mut();
    let mut spec_s: *mut AegonSession = std::ptr::null_mut();
    let mut restore_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut base_s) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut spec_s) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_create(engine, &s_opts, &mut restore_s) }, AegonStatus::Ok);
    unsafe {
        (*base_s).speculative_enabled = false;
        (*spec_s).speculative_enabled = true;
        (*restore_s).speculative_enabled = false;
    }

    let c_dflash = CString::new(dflash_dir.to_string_lossy().as_ref()).unwrap();
    let c_dspark = CString::new(fx.dspark_dir.to_string_lossy().as_ref()).unwrap();
    let c_qwen = CString::new(fx.qwen_mtp_dir.to_string_lossy().as_ref()).unwrap();
    let c_miss_st = CString::new(dflash_missing_st.to_string_lossy().as_ref()).unwrap();
    let c_bad_hs = CString::new(dflash_bad_hs.to_string_lossy().as_ref()).unwrap();

    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_miss_st.as_ptr()) }, AegonStatus::ErrModelInvalid);
    let err_miss = unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy().into_owned();
    assert!(
        err_miss.contains(&dflash_missing_st.to_string_lossy().into_owned())
            && err_miss.contains("model.safetensors"),
        "expected dir + reason in error: {err_miss}"
    );

    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_bad_hs.as_ptr()) }, AegonStatus::ErrModelInvalid);
    let err_hs = unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy().into_owned();
    assert!(
        err_hs.contains(&dflash_bad_hs.to_string_lossy().into_owned())
            && err_hs.contains("hidden_size"),
        "expected dir + reason in error: {err_hs}"
    );

    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_dflash.as_ptr()) }, AegonStatus::Ok);
    unsafe {
        assert!((*spec_s).mtp_drafter.as_ref().is_some_and(|d| d.is_dflash()));
        assert_eq!((*spec_s).dspark_tap_layers, vec![0, 2, 3]);
        assert_eq!((*spec_s).spec_max_k, 7);
        assert_eq!((*spec_s).spec_policy.cost_model(), DraftCostModel::FixedPass);
        assert!((*spec_s).spec_policy.cold_start_guard());
    }

    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_bad_hs.as_ptr()) }, AegonStatus::ErrModelInvalid);
    unsafe {
        assert!((*spec_s).mtp_drafter.as_ref().is_some_and(|d| d.is_dflash()));
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![3, 2, 1, 0, 3],
            disable_ngram: true,
            corrupt_pos_pattern: vec![None, Some(0), Some(1), None, Some(2)],
        });
    }

    let run_turn = |s: *mut AegonSession, prompt: &[i32], steps: usize| -> Vec<i32> {
        assert_eq!(
            unsafe { aegon_session_prefill(s, prompt.as_ptr(), prompt.len()) },
            AegonStatus::Ok,
            "prefill failed: {}",
            unsafe { CStr::from_ptr(aegon_last_error()) }.to_string_lossy()
        );
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            let mut tok = -1i32;
            assert_eq!(unsafe { aegon_session_decode_step(s, &mut tok) }, AegonStatus::Ok);
            out.push(tok);
        }
        out
    };

    let p1 = [1i32, 2, 3, 4, 5, 6];
    let p2 = [7i32, 8, 9, 10];
    let b1 = run_turn(base_s, &p1, 10);
    let s1 = run_turn(spec_s, &p1, 10);
    assert_eq!(s1, b1, "DFlash Turn 1 mismatch");

    let mut st_plain = HandoffState::default();
    let mut st_spec = HandoffState::default();
    unsafe {
        if let SessionInner::Qwen35Cpu(ref mut inner) = (*base_s).inner {
            inner.export_state(&mut st_plain).unwrap();
        } else {
            panic!("expected Qwen35Cpu");
        }
        if let SessionInner::Qwen35Cpu(ref mut inner) = (*spec_s).inner {
            inner.export_state(&mut st_spec).unwrap();
        } else {
            panic!("expected Qwen35Cpu");
        }
    }
    assert_eq!(st_spec.pos, st_plain.pos);
    assert_eq!(st_spec.layers.len(), st_plain.layers.len());
    unsafe {
        if let SessionInner::Qwen35Cpu(ref mut inner) = (*restore_s).inner {
            inner.import_state(&st_spec).unwrap();
        }
        (*restore_s).last_token = (*spec_s).last_token;
    }

    let mut cont_spec = Vec::new();
    let mut cont_restore = Vec::new();
    for _ in 0..6 {
        let mut ts = -1i32;
        let mut tr = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(restore_s, &mut tr) }, AegonStatus::Ok);
        cont_spec.push(ts);
        cont_restore.push(tr);
    }
    assert_eq!(cont_restore, cont_spec, "restored session state diverged from DFlash session");
    for _ in 0..6 {
        let mut tb = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
    }

    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_dspark.as_ptr()) }, AegonStatus::ErrInvalidUse);
    let b2 = run_turn(base_s, &p2, 8);
    let s2 = run_turn(spec_s, &p2, 8);
    assert_eq!(s2, b2, "DFlash Turn 2 mismatch");

    unsafe {
        aegon_session_reset(base_s);
        aegon_session_reset(spec_s);
    }
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_dspark.as_ptr()) }, AegonStatus::Ok);
    unsafe { assert!((*spec_s).mtp_drafter.as_ref().is_some_and(|d| d.is_dspark())) };
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_qwen.as_ptr()) }, AegonStatus::Ok);
    unsafe { assert!((*spec_s).mtp_drafter.as_ref().is_some_and(|d| d.is_qwen35())) };
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_dflash.as_ptr()) }, AegonStatus::Ok);
    unsafe {
        assert!((*spec_s).mtp_drafter.as_ref().is_some_and(|d| d.is_dflash()));
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: Vec::new(),
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
        (*spec_s).spec_policy.record_plain(1.0);
        for _ in 0..6 {
            (*spec_s).spec_policy.record_mtp_verify(3, 10.0, 3, 10.0, 0, &[0.1, 0.1, 0.1], false);
        }
    }
    let bp1 = run_turn(base_s, &p1, 8);
    let sp1 = run_turn(spec_s, &p1, 8);
    assert_eq!(sp1, bp1, "DFlash paused Turn 1 mismatch");
    unsafe {
        assert!((*spec_s).spec_policy.is_paused());
        assert!(!(*spec_s).dspark_cpu_aux_buf.is_empty());
    }
    let bp2 = run_turn(base_s, &p2, 8);
    let sp2 = run_turn(spec_s, &p2, 8);
    assert_eq!(sp2, bp2, "DFlash paused Turn 2 mismatch");

    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, std::ptr::null()) }, AegonStatus::Ok);
    let mut b_tail = Vec::new();
    let mut s_tail = Vec::new();
    for _ in 0..4 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        b_tail.push(tb);
        s_tail.push(ts);
    }
    assert_eq!(s_tail, b_tail, "mid-session detach continuation mismatch");

    unsafe {
        aegon_session_destroy(restore_s);
        aegon_session_destroy(base_s);
        aegon_session_destroy(spec_s);
        aegon_unload(engine);
    }
    let _ = std::fs::remove_dir_all(&dflash_dir);
    let _ = std::fs::remove_dir_all(&dflash_missing_st);
    let _ = std::fs::remove_dir_all(&dflash_bad_hs);
}

#[test]
fn dflash_npu_deep_rollback_guard_and_turn_detach_recovery() {
    use aegon_hexagon::dflash_dsp::DFlashRingGuard;

    let mut ring = DFlashRingGuard::new(512, 544);
    ring.record_ingest(600);
    ring.record_draft(8);
    assert!(ring.rollback(590));
    assert!(!ring.needs_reingest());
    assert!(ring.check_ready().is_ok());

    ring.record_ingest(633);
    assert!(!ring.rollback(600));
    assert!(ring.needs_reingest());
    assert!(ring.check_ready().is_err());

    ring.reset();
    assert!(!ring.needs_reingest());
    assert!(ring.check_ready().is_ok());

    let fx = SyntheticQwen35DraftFixture::build("dflash_deep_rb");
    let dflash_dir = tmp_file("dflash_deep_rb_dir");
    write_synthetic_dflash2_lfm3_dir(&dflash_dir, 32, 64, 2, 1, 16, 32, &[0, 2, 3], 4, 0xDF30_1111);

    let c_target = CString::new(fx.target_path.to_string_lossy().as_ref()).unwrap();
    let max_ctx = 128u32;
    let mut e_opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut e_opts, std::mem::size_of::<AegonOptions>()) };
    e_opts.model_path = c_target.as_ptr();
    e_opts.route = AegonRoute::Cpu;
    e_opts.threads = 2;
    e_opts.max_context_len = max_ctx;
    e_opts.speculative_mode = AegonSpeculativeMode::Default as u32;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_load(&e_opts, &mut engine) }, AegonStatus::Ok);

    let base_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: max_ctx,
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        seed: 7,
        speculative_mode: AegonSpeculativeMode::Off as u32,
    };
    let spec_opts = AegonSessionOpts {
        speculative_mode: AegonSpeculativeMode::On as u32,
        ..base_opts
    };
    let mut base_s: *mut AegonSession = std::ptr::null_mut();
    let mut spec_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(engine, &base_opts, &mut base_s) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_create(engine, &spec_opts, &mut spec_s) }, AegonStatus::Ok);
    let c_dflash = CString::new(dflash_dir.to_string_lossy().as_ref()).unwrap();
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_dflash.as_ptr()) }, AegonStatus::Ok);

    let p1 = [1i32, 2, 3, 4, 5, 6];
    let p2 = [7i32, 8, 9, 10];
    assert_eq!(unsafe { aegon_session_prefill(base_s, p1.as_ptr(), p1.len()) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_prefill(spec_s, p1.as_ptr(), p1.len()) }, AegonStatus::Ok);

    unsafe {
        pause_aux_drafter_for_session(&mut *spec_s).unwrap();
        assert!((*spec_s).dspark_paused_for_session);
        assert!((*spec_s).inner.verify_aux_hidden(0).is_empty());
        assert!((*spec_s).dspark_cpu_aux_buf.is_empty());
        assert!((*spec_s).mtp_drafter.as_ref().is_some_and(|d| d.is_dflash()));
    }

    let mut b1 = Vec::new();
    let mut s1 = Vec::new();
    for _ in 0..8 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        b1.push(tb);
        s1.push(ts);
    }
    assert_eq!(s1, b1, "Turn 1 continuation after deep-rollback detach mismatch");

    assert_eq!(unsafe { aegon_session_prefill(base_s, p2.as_ptr(), p2.len()) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_prefill(spec_s, p2.as_ptr(), p2.len()) }, AegonStatus::Ok);
    let mut b2 = Vec::new();
    let mut s2 = Vec::new();
    for _ in 0..6 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        b2.push(tb);
        s2.push(ts);
    }
    assert_eq!(s2, b2, "Turn 2 continuation while detached mismatch");

    unsafe {
        aegon_session_reset(base_s);
        aegon_session_reset(spec_s);
        assert!(!(*spec_s).dspark_paused_for_session);
        assert_eq!((*spec_s).dspark_tap_layers, vec![0, 2, 3]);
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![3],
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
    }
    assert_eq!(unsafe { aegon_session_prefill(base_s, p1.as_ptr(), p1.len()) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_prefill(spec_s, p1.as_ptr(), p1.len()) }, AegonStatus::Ok);
    let mut br = Vec::new();
    let mut sr = Vec::new();
    for _ in 0..8 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        br.push(tb);
        sr.push(ts);
    }
    assert_eq!(sr, br, "Post-reset drafting re-enable mismatch");
    let mut st = AegonSpecStats::default();
    assert_eq!(unsafe { aegon_session_get_spec_stats(spec_s, &mut st) }, AegonStatus::Ok);
    assert!(st.mtp_rounds > 0, "expected DFlash drafting to resume after reset");

    unsafe {
        aegon_session_destroy(base_s);
        aegon_session_destroy(spec_s);
        aegon_unload(engine);
    }
    let _ = std::fs::remove_dir_all(&dflash_dir);
}

#[cfg(target_os = "linux")]
const HEX_HOST_FASTRPC_SHIM_C: &str = r#"
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>

#include "aegon_dsp_skel.c"

static void *xalloc_low32(size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) return NULL;
    uintptr_t u = (uintptr_t)p;
    if (u == 0u || u + sz > (uintptr_t)0xFFFFFFFFu) {
        munmap(p, sz);
        return NULL;
    }
    memset(p, 0, sz);
    return p;
}

static void xfree_low32(void *p, size_t bytes) {
    size_t sz = (bytes + 4095u) & ~(size_t)4095u;
    if (sz == 0u) sz = 4096u;
    munmap(p, sz);
}

typedef struct {
    void *ptr;
    size_t size;
} host_alloc_t;

static pthread_mutex_t g_alloc_mu = PTHREAD_MUTEX_INITIALIZER;
static host_alloc_t g_allocs[2048];
static size_t g_alloc_n = 0;

void rpcmem_init(void) {}

void *rpcmem_alloc2(int heapid, uint32_t flags, size_t size) {
    (void)heapid; (void)flags;
    size_t sz = (size + 4095u) & ~(size_t)4095u;
    if (sz == 0) sz = 4096u;
    void *p = xalloc_low32(sz);
    pthread_mutex_lock(&g_alloc_mu);
    if (g_alloc_n < 2048) {
        g_allocs[g_alloc_n].ptr = p;
        g_allocs[g_alloc_n].size = sz;
        g_alloc_n++;
    }
    pthread_mutex_unlock(&g_alloc_mu);
    return p;
}

void *rpcmem_alloc(int heapid, uint32_t flags, int size) {
    return rpcmem_alloc2(heapid, flags, (size > 0) ? (size_t)size : 4096u);
}

void rpcmem_free(void *po) {
    if (!po) return;
    size_t sz = 0;
    pthread_mutex_lock(&g_alloc_mu);
    for (size_t i = 0; i < g_alloc_n; i++) {
        if (g_allocs[i].ptr == po) {
            sz = g_allocs[i].size;
            g_allocs[i] = g_allocs[--g_alloc_n];
            break;
        }
    }
    pthread_mutex_unlock(&g_alloc_mu);
    if (sz > 0) xfree_low32(po, sz);
}

int rpcmem_to_fd(void *po) { return po ? 100 : -1; }

int remote_mem_map(int domain, int fd, int flags, uint64_t vaddrin, size_t size, uint64_t *vaddrout) {
    (void)domain; (void)flags; (void)size;
    if (fd < 0 || !vaddrout || vaddrin == 0 || vaddrin > 0xFFFFFFFFULL) return -1;
    *vaddrout = vaddrin;
    return 0;
}

int remote_mem_unmap(int domain, uint64_t vaddr, size_t size) {
    (void)domain; (void)vaddr; (void)size;
    return 0;
}

int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    (void)req; (void)data; (void)datalen;
    return 0;
}

int remote_handle64_open(const char *uri, uint64_t *h) {
    (void)uri;
    if (!h) return -1;
    *h = 1ULL;
    return 0;
}

int remote_handle64_control(uint64_t h, uint32_t req, void *data, uint32_t datalen) {
    (void)h; (void)req; (void)data; (void)datalen;
    return 0;
}

int remote_handle64_invoke(uint64_t h, uint32_t sc, remote_arg *pra) {
    return aegon_dsp_skel_handle_invoke(h, sc, pra);
}

int remote_handle64_close(uint64_t h) {
    (void)h;
    return 0;
}
"#;

#[cfg(target_os = "linux")]
fn write_synthetic_qwen35_hexagon_pack(path: &Path) {
    use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen35Config};
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::{
        q4_row_stride_bytes, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
    };

    let (hs, inter, nh, nkv, hd, vocab, conv_k) = (256usize, 256usize, 4usize, 2usize, 64usize, 64usize, 3usize);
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
        tie_word_embeddings: false,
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

    let gen_f32 = |seed: &mut u64, n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((*seed >> 40) as f32 / ((1u32 << 24) as f32) - 0.5) * 2.0 * scale
            })
            .collect()
    };
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let ones_bytes = |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };
    let q4_mat = |seed: &mut u64, r: usize, c: usize| -> Vec<u8> {
        let vals = gen_f32(seed, r * c, 0.12);
        quantize_matrix_q4_g32(&vals, r, c)
    };
    let rowpacked = |seed: &mut u64, r: usize, c: usize| -> Vec<u8> {
        let vals = gen_f32(seed, r * c, 0.25);
        let rs = q4_row_stride_bytes(c);
        let mut out = vec![0u8; r * rs];
        for row in 0..r {
            quantize_row_packed_q4_g32(
                &vals[row * c..(row + 1) * c],
                &mut out[row * rs..(row + 1) * rs],
            );
        }
        out
    };

    let mut seed = 0xD4F0_9911u64;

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
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::ByteLevelCl100kBase,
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
    wr.add_tensor("token_embd.weight", DType::Q4G32, &[vocab as u64, hs as u64], &rowpacked(&mut seed, vocab, hs)).unwrap();
    wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &q4_mat(&mut seed, vocab, hs)).unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
    for (l, &k) in layer_kinds.iter().enumerate() {
        wr.add_tensor(&format!("blk.{l}.attn_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.post_attention_norm.weight"), DType::F32, &[hs as u64], &ones_bytes(hs)).unwrap();
        if k == DenseLayerKind::ShortConv {
            wr.add_tensor(&format!("blk.{l}.shortconv.in_proj.weight"), DType::Q4G32, &[(3 * hs) as u64, hs as u64], &q4_mat(&mut seed, 3 * hs, hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.shortconv.out_proj.weight"), DType::Q4G32, &[hs as u64, hs as u64], &q4_mat(&mut seed, hs, hs)).unwrap();
            let conv_w = gen_f32(&mut seed, hs * conv_k, 0.15);
            wr.add_tensor(&format!("blk.{l}.shortconv.conv.weight"), DType::F32, &[hs as u64, conv_k as u64], &f32_bytes(&conv_w)).unwrap();
        } else {
            wr.add_tensor(&format!("blk.{l}.attn_q.weight"), DType::Q4G32, &[q_dim as u64, hs as u64], &q4_mat(&mut seed, q_dim, hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &q4_mat(&mut seed, kv_dim, hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_v.weight"), DType::Q4G32, &[kv_dim as u64, hs as u64], &q4_mat(&mut seed, kv_dim, hs)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_output.weight"), DType::Q4G32, &[hs as u64, q_dim as u64], &q4_mat(&mut seed, hs, q_dim)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_q_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
            wr.add_tensor(&format!("blk.{l}.attn_k_norm.weight"), DType::F32, &[hd as u64], &ones_bytes(hd)).unwrap();
        }
        wr.add_tensor(&format!("blk.{l}.ffn_gate.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(&mut seed, inter, hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_up.weight"), DType::Q4G32, &[inter as u64, hs as u64], &q4_mat(&mut seed, inter, hs)).unwrap();
        wr.add_tensor(&format!("blk.{l}.ffn_down.weight"), DType::Q4G32, &[hs as u64, inter as u64], &q4_mat(&mut seed, hs, inter)).unwrap();
    }
    wr.finish().unwrap();
}

#[cfg(target_os = "linux")]
fn run_dflash_npu_emu_child(dsp_dir: &Path, model_path: &Path, dflash_a: &Path, dflash_b: &Path) {
    use aegon_hexagon::dflash_dsp::DFLASH_MAX_INGEST;

    let c_dsp = CString::new(dsp_dir.to_string_lossy().as_ref()).unwrap();
    let c_target = CString::new(model_path.to_string_lossy().as_ref()).unwrap();
    let max_ctx = 256u32;
    let mut e_opts = AegonOptions::default();
    unsafe { aegon_options_init(&mut e_opts, std::mem::size_of::<AegonOptions>()) };
    e_opts.model_path = c_target.as_ptr();
    e_opts.route = AegonRoute::Npu;
    e_opts.threads = 2;
    e_opts.dsp_lib_dir = c_dsp.as_ptr();
    e_opts.max_context_len = max_ctx;
    e_opts.speculative_mode = AegonSpeculativeMode::Default as u32;
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_load(&e_opts, &mut engine) }, AegonStatus::Ok);

    let base_opts = AegonSessionOpts {
        struct_size: std::mem::size_of::<AegonSessionOpts>(),
        max_context_len: max_ctx,
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        seed: 7,
        speculative_mode: AegonSpeculativeMode::Off as u32,
    };
    let spec_opts = AegonSessionOpts {
        speculative_mode: AegonSpeculativeMode::On as u32,
        ..base_opts
    };
    let mut base_s: *mut AegonSession = std::ptr::null_mut();
    let mut spec_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(engine, &base_opts, &mut base_s) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_create(engine, &spec_opts, &mut spec_s) }, AegonStatus::Ok);

    let c_da = CString::new(dflash_a.to_string_lossy().as_ref()).unwrap();
    let c_db = CString::new(dflash_b.to_string_lossy().as_ref()).unwrap();
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_da.as_ptr()) }, AegonStatus::Ok);

    let npu_state = |s: *const AegonSession| -> (usize, usize, u64, u64, u64, usize) {
        let sr = unsafe { &*s };
        let Some(MtpSessionDrafter::DFlashNpu(d)) = sr.mtp_drafter.as_ref() else {
            panic!("expected MtpSessionDrafter::DFlashNpu");
        };
        let c = d.counters();
        let aux_dim = d.cfg.aux_dim();
        let buf_rows = sr.dflash_npu_aux_buf.len() / aux_dim;
        assert_eq!(sr.dflash_npu_aux_buf.len() % aux_dim, 0);
        assert!(buf_rows <= DFLASH_MAX_INGEST, "buffer exceeded DFLASH_MAX_INGEST: {buf_rows}");
        (d.ctx_len(), buf_rows, c.ingest_calls, c.ingest_tokens, c.draft_rounds, sr.inner.pos())
    };

    let p1 = [2i32, 3, 4, 5, 6, 7, 8, 9];
    assert_eq!(unsafe { aegon_session_prefill(base_s, p1.as_ptr(), p1.len()) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_prefill(spec_s, p1.as_ptr(), p1.len()) }, AegonStatus::Ok);
    let (ctx0, buf0, ing0, ing_toks0, dr0, pos0) = npu_state(spec_s);
    assert_eq!(ctx0, p1.len());
    assert_eq!(buf0, 0);
    assert_eq!(pos0, p1.len());
    assert_eq!(ing_toks0, p1.len() as u64);

    unsafe {
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: Vec::new(),
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
        (*spec_s).spec_policy.record_plain(4.0);
        (*spec_s).spec_policy.record_plain(4.0);
        for _ in 0..4 {
            (*spec_s)
                .spec_policy
                .record_mtp_verify(3, 4.0, 3, 8.0, 0, &[0.1, 0.1, 0.1], false);
        }
    }
    let mut b_toks = Vec::new();
    let mut s_toks = Vec::new();
    for step in 0..31 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        b_toks.push(tb);
        s_toks.push(ts);
        let (ctx, buf, ing, _, dr, pos) = npu_state(spec_s);
        assert!(unsafe { (*spec_s).spec_policy.is_paused() }, "expected paused at step {step}");
        assert!(
            !unsafe { (*spec_s).dspark_paused_for_session },
            "DFlashNpu must not set dspark_paused_for_session on policy pause"
        );
        assert_eq!(ing, ing0, "paused step {step} must not call drafter ingest");
        assert_eq!(dr, dr0, "paused step {step} must not call drafter draft");
        assert_eq!(buf, step + 1);
        assert_eq!(ctx + buf, pos);
    }
    assert_eq!(s_toks, b_toks, "31 paused steps token mismatch");

    let mut tb32 = -1i32;
    let mut ts32 = -1i32;
    assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb32) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts32) }, AegonStatus::Ok);
    b_toks.push(tb32);
    s_toks.push(ts32);
    assert_eq!(s_toks, b_toks, "32-row block flush token mismatch");
    let (ctx_32, buf_32, ing_32, ing_toks_32, dr_32, pos_32) = npu_state(spec_s);
    assert_eq!(ing_32, ing0 + 1, "reaching 32 buffered rows must trigger exactly 1 batched ingest");
    assert_eq!(ing_toks_32, (p1.len() + DFLASH_MAX_INGEST) as u64);
    assert_eq!(buf_32, 0);
    assert_eq!(ctx_32, pos_32);
    assert_eq!(dr_32, dr0);

    let mut woke = false;
    for step in 0..40 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        b_toks.push(tb);
        s_toks.push(ts);
        let (ctx, buf, ing, _, dr, pos) = npu_state(spec_s);
        assert_eq!(ctx + buf, pos);
        if dr > dr_32 {
            woke = true;
            break;
        }
        if step < 31 {
            assert_eq!(ing, ing_32, "paused step after 32-row flush must not call ingest");
        }
    }
    assert!(woke, "expected organic mid-turn wakeup probe after policy pause on DFlashNpu");
    assert_eq!(s_toks, b_toks, "mid-turn wakeup recovery token mismatch");

    unsafe {
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![3, 2],
            disable_ngram: true,
            corrupt_pos_pattern: vec![Some(1), Some(0)],
        });
    }
    for _ in 0..10 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        b_toks.push(tb);
        s_toks.push(ts);
    }
    assert_eq!(s_toks, b_toks, "partial acceptance MTP mismatch");
    let (ctx_pa, buf_pa, _, _, _, pos_pa) = npu_state(spec_s);
    assert_eq!(ctx_pa + buf_pa, pos_pa);

    unsafe {
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![0],
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
    }
    while npu_state(spec_s).1 < DFLASH_MAX_INGEST - 1 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        assert_eq!(ts, tb, "pre-ngram paused fill mismatch");
        b_toks.push(tb);
        s_toks.push(ts);
    }
    let mut b_ng = Vec::new();
    for _ in 0..3 {
        let mut tb = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        b_ng.push(tb);
        b_toks.push(tb);
    }
    let bad_tok = ((b_ng[2] as u32) + 1) % 64;
    let last_tok_now = unsafe { (*spec_s).last_token.unwrap() };
    unsafe {
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![0],
            disable_ngram: false,
            corrupt_pos_pattern: Vec::new(),
        });
        let seed_ng = [
            last_tok_now,
            b_ng[0] as u32,
            b_ng[1] as u32,
            bad_tok,
            last_tok_now,
            b_ng[0] as u32,
            b_ng[1] as u32,
            bad_tok,
        ];
        (*spec_s).drafter.extend_tokens(&seed_ng);
        (*spec_s).drafter.push_token(last_tok_now);
    }
    let ng_before = unsafe { (*spec_s).spec_stats.ngram_rounds };
    let ing_before_ng = npu_state(spec_s).2;
    let mut s_ng = Vec::new();
    for _ in 0..3 {
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        s_ng.push(ts);
        s_toks.push(ts);
    }
    assert_eq!(s_ng, b_ng, "n-gram partial-acceptance buffered overflow mismatch");
    let ng_after = unsafe { (*spec_s).spec_stats.ngram_rounds };
    let (ctx_ng, buf_ng, ing_ng, _, _, pos_ng) = npu_state(spec_s);
    assert!(ng_after > ng_before, "expected n-gram round to fire while paused/buffered");
    assert_eq!(ing_ng, ing_before_ng + 1, "31 buffered + 3 kept must pre-flush 31 rows once");
    assert_eq!(buf_ng, 3, "only the 3 kept n-gram rows must remain buffered");
    assert_eq!(ctx_ng + buf_ng, pos_ng);

    unsafe {
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![0],
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
    }
    let repeat_p = [2i32, 3, 4, 5, 6];
    assert_eq!(unsafe { aegon_session_prefill(base_s, repeat_p.as_ptr(), repeat_p.len()) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_prefill(spec_s, repeat_p.as_ptr(), repeat_p.len()) }, AegonStatus::Ok);
    let (ctx_t2, buf_t2, _, _, _, pos_t2) = npu_state(spec_s);
    assert_eq!(buf_t2, 0, "new turn prefill must flush buffered rows");
    assert_eq!(ctx_t2, pos_t2);

    for _ in 0..6 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        b_toks.push(tb);
        s_toks.push(ts);
    }
    assert_eq!(s_toks, b_toks, "turn 2 decode after paused turn 1 mismatch");
    let (ctx_pre_fail, buf_pre_fail, _, _, _, pos_pre_fail) = npu_state(spec_s);
    assert!(buf_pre_fail > 0);
    assert_eq!(ctx_pre_fail + buf_pre_fail, pos_pre_fail);

    let huge_prompt = vec![3i32; max_ctx as usize];
    assert_eq!(
        unsafe { aegon_session_prefill(spec_s, huge_prompt.as_ptr(), huge_prompt.len()) },
        AegonStatus::ErrInputTooLong
    );
    let (ctx_after_fail, buf_after_fail, _, _, _, pos_after_fail) = npu_state(spec_s);
    assert_eq!(pos_after_fail, pos_pre_fail);
    assert_eq!(buf_after_fail, 0);
    assert_eq!(ctx_after_fail, pos_pre_fail);

    unsafe {
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![3],
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
    }
    let dr_before_t2_rec = npu_state(spec_s).4;
    let mut tb = -1i32;
    let mut ts = -1i32;
    assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
    assert_eq!(ts, tb, "post-failed-prefill recovery token mismatch");
    assert!(npu_state(spec_s).4 > dr_before_t2_rec);

    unsafe {
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![0],
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
    }
    while unsafe { (*base_s).inner.pos() } < max_ctx as usize {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        assert_eq!(ts, tb, "decode-to-context-full mismatch");
    }
    let (ctx_full, buf_full, _, _, _, pos_full) = npu_state(spec_s);
    assert_eq!(pos_full, max_ctx as usize);
    assert_eq!(ctx_full + buf_full, max_ctx as usize);
    let mut ts_over = -1i32;
    assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts_over) }, AegonStatus::ErrInputTooLong);
    let (ctx_over, buf_over, _, _, _, pos_over) = npu_state(spec_s);
    assert_eq!(pos_over, max_ctx as usize);
    assert_eq!(ctx_over + buf_over, max_ctx as usize);

    unsafe {
        aegon_session_reset(base_s);
        aegon_session_reset(spec_s);
    }
    let (ctx_rst, buf_rst, _, _, _, pos_rst) = npu_state(spec_s);
    assert_eq!(ctx_rst, 0);
    assert_eq!(buf_rst, 0);
    assert_eq!(pos_rst, 0);
    assert!(!unsafe { (*spec_s).dspark_paused_for_session });

    assert_eq!(unsafe { aegon_session_prefill(base_s, p1.as_ptr(), p1.len()) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_prefill(spec_s, p1.as_ptr(), p1.len()) }, AegonStatus::Ok);
    for _ in 0..4 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        assert_eq!(ts, tb, "post-reset decode mismatch");
    }
    assert!(npu_state(spec_s).1 > 0);
    assert!(unsafe { (*spec_s).spec_policy.cold_start_guard() });
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, std::ptr::null()) }, AegonStatus::Ok);
    assert!(unsafe { (*spec_s).dflash_npu_aux_buf.is_empty() });
    assert!(!unsafe { (*spec_s).spec_policy.cold_start_guard() });

    unsafe {
        aegon_session_reset(base_s);
        aegon_session_reset(spec_s);
    }
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_db.as_ptr()) }, AegonStatus::Ok);
    assert!(unsafe { (*spec_s).spec_policy.cold_start_guard() });
    unsafe {
        (*spec_s).test_hooks = Some(SpecTestHooks {
            forced_k_pattern: vec![2],
            disable_ngram: true,
            corrupt_pos_pattern: Vec::new(),
        });
    }
    assert_eq!(unsafe { aegon_session_prefill(base_s, p1.as_ptr(), p1.len()) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_prefill(spec_s, p1.as_ptr(), p1.len()) }, AegonStatus::Ok);
    for _ in 0..8 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        assert_eq!(unsafe { aegon_session_decode_step(base_s, &mut tb) }, AegonStatus::Ok);
        assert_eq!(unsafe { aegon_session_decode_step(spec_s, &mut ts) }, AegonStatus::Ok);
        assert_eq!(ts, tb, "post-drafter-swap decode mismatch");
    }
    assert!(npu_state(spec_s).4 > 0);

    unsafe {
        aegon_session_destroy(base_s);
        aegon_session_destroy(spec_s);
        aegon_unload(engine);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn dflash_npu_recoverable_pause_and_edge_cases_on_host_emulator() {
    if let Ok(dsp_dir) = std::env::var("AEGON_DFLASH_NPU_EMU_DSP_DIR") {
        let model_path = PathBuf::from(std::env::var("AEGON_DFLASH_NPU_EMU_MODEL").unwrap());
        let dflash_a = PathBuf::from(std::env::var("AEGON_DFLASH_NPU_EMU_DA").unwrap());
        let dflash_b = PathBuf::from(std::env::var("AEGON_DFLASH_NPU_EMU_DB").unwrap());
        run_dflash_npu_emu_child(Path::new(&dsp_dir), &model_path, &dflash_a, &dflash_b);
        return;
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dsp_dir = manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("dsp/aegon_dsp");
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("aegon_dflash_npu_emu_{pid}"));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let shim_c = tmp_dir.join("host_fastrpc_shim.c");
    let shim_so = tmp_dir.join("libcdsprpc.so");
    std::fs::write(&shim_c, HEX_HOST_FASTRPC_SHIM_C).unwrap();
    let status = std::process::Command::new("cc")
        .args([
            "-O0",
            "-fPIC",
            "-shared",
            "-Wno-unused-function",
            "-Wno-psabi",
            "-I",
        ])
        .arg(&dsp_dir)
        .arg(&shim_c)
        .arg("-o")
        .arg(&shim_so)
        .args(["-lpthread", "-lm"])
        .status()
        .expect("compile host FastRPC emulator shim");
    assert!(status.success(), "compiling host FastRPC emulator shim failed");

    let model_path = tmp_dir.join("synth_qwen35_hex.aegon");
    write_synthetic_qwen35_hexagon_pack(&model_path);
    let dflash_a = tmp_dir.join("dflash_a");
    let dflash_b = tmp_dir.join("dflash_b");
    write_synthetic_dflash2_lfm3_dir(&dflash_a, 256, 256, 4, 2, 64, 64, &[0, 2, 3], 4, 0xDF40_1111);
    write_synthetic_dflash2_lfm3_dir(&dflash_b, 256, 256, 4, 2, 64, 64, &[0, 2, 3], 4, 0xDF40_2222);

    let exe = std::env::current_exe().expect("current test executable");
    let out = std::process::Command::new(&exe)
        .args([
            "--exact",
            "tests::dflash_npu_recoverable_pause_and_edge_cases_on_host_emulator",
            "--nocapture",
        ])
        .env("LD_LIBRARY_PATH", &tmp_dir)
        .env("AEGON_MTP_DEVICE", "npu")
        .env("AEGON_DFLASH_NPU_EMU_DSP_DIR", &tmp_dir)
        .env("AEGON_DFLASH_NPU_EMU_MODEL", &model_path)
        .env("AEGON_DFLASH_NPU_EMU_DA", &dflash_a)
        .env("AEGON_DFLASH_NPU_EMU_DB", &dflash_b)
        .output()
        .expect("run host HVX emulator child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert!(
        out.status.success(),
        "DFlash NPU host emulator child failed (rc={:?}):\nstderr:\n{stderr}\nstdout:\n{stdout}",
        out.status.code()
    );
}
