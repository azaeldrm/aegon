use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, OnceLock};

use aegon_core::config::Qwen35Config;
use aegon_core::fitq::{
    FITQ_PLAIN8_CODE_ID, FitqMatrixPackInput, fitq_code_by_name, pack_fitq_matrix_record,
};
use aegon_core::format::{AegonWriter, ArchId, DATA_ALIGN, DType, align_up};
use aegon_core::handoff::KvFormat;
use aegon_core::quant::{
    q4_g32_scales_offset, q4_g32_total_bytes, q4_row_stride_bytes, quantize_row_packed_q4_g32,
    quantize_row_q4_g32,
};
use aegon_core::tokenizer::{AegonTokenizer, PreTokenizer};
use aegon_core::weights::WeightSource;
use aegon_cpu::qwen35::{Qwen35CpuModel, Qwen35CpuSession};
use aegon_hexagon::qwen35_dsp::{
    HEXAGON_DENSE_MAPPED_RPCMEM_BYTES, Qwen35HexLayerOff, Qwen35HexStateLayout,
    check_qwen35_hexagon_memory_budget_with_reserve, fill_qwen35_mrope_aux, max_hexagon_ctx,
    validate_qwen35_hexagon_config, validate_qwen35_hexagon_norm_quant_tails,
};

const MAX_SLAB_LAYERS: usize = 16;
const QWEN35_LAYER_FULL_ATTN: u32 = 1;
const QWEN35_SLAB_FLAG_QK_NORM: u32 = 1 << 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestQwen35LayerDesc {
    layer_idx: u32,
    is_full_attn: u32,
    attn_norm_off: u32,
    post_attn_norm_off: u32,
    qkv_qs_off: u32,
    qkv_sc_off: u32,
    gate_dn_qs_off: u32,
    gate_dn_sc_off: u32,
    ssm_out_qs_off: u32,
    ssm_out_sc_off: u32,
    ssm_alpha_f32_off: u32,
    ssm_beta_f32_off: u32,
    ssm_conv1d_off: u32,
    ssm_a_off: u32,
    ssm_dt_bias_off: u32,
    ssm_norm_off: u32,
    state_conv_off: u32,
    state_s_off: u32,
    snap_conv_off: u32,
    snap_s_off: u32,
    q_qs_off: u32,
    q_sc_off: u32,
    k_qs_off: u32,
    k_sc_off: u32,
    v_qs_off: u32,
    v_sc_off: u32,
    o_qs_off: u32,
    o_sc_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    kv_k_off: u32,
    kv_v_off: u32,
    ffn_gate_qs_off: u32,
    ffn_gate_sc_off: u32,
    ffn_up_qs_off: u32,
    ffn_up_sc_off: u32,
    ffn_down_qs_off: u32,
    ffn_down_sc_off: u32,
    q3_mask: u32,
    qkv_hi_off: u32,
    gate_dn_hi_off: u32,
    ssm_out_hi_off: u32,
    q_hi_off: u32,
    k_hi_off: u32,
    v_hi_off: u32,
    o_hi_off: u32,
    ffn_gate_hi_off: u32,
    ffn_up_hi_off: u32,
    ffn_down_hi_off: u32,
    mat_dtypes: u32,
    had_log2_pack: u32,
    post_op_norm_off: u32,
    post_ffn_norm_off: u32,
    head_gate_f32_off: u32,
    fitq_mask: u32,
}
const _: () = assert!(std::mem::size_of::<TestQwen35LayerDesc>() == 220);

#[repr(C)]
#[derive(Clone, Copy)]
struct TestQwen35SlabDesc {
    num_layers: u32,
    pos: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    ssm_num_k_heads: u32,
    ssm_num_v_heads: u32,
    ssm_state_size: u32,
    ssm_inner_size: u32,
    kv_capacity: u32,
    rms_norm_eps: f32,
    slab_dsp_va: u32,
    state_dsp_va: u32,
    snap_dsp_va: u32,
    snap_step_stride: u32,
    attention_scale: f32,
    flags: u32,
    conv_kernel: u32,
    sliding_window: u32,
    sw_kv_capacity: u32,
    layers: [TestQwen35LayerDesc; MAX_SLAB_LAYERS],
}
const _: () = assert!(std::mem::size_of::<TestQwen35SlabDesc>() == 92 + MAX_SLAB_LAYERS * 220);

fn build_hmx_fitq_dense_verify() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
        let src = dsp_dir.join("hmx_fitq_dense_verify.c");
        let out = std::env::temp_dir().join(format!(
            "aegon_hmx_fitq_dense_verify_{}",
            std::process::id()
        ));
        let status = Command::new("cc")
            .args([
                "-O0",
                "-fno-strict-aliasing",
                "-Wall",
                "-Wextra",
                "-Wno-psabi",
                "-Wno-unused-function",
                "-Wno-unused-parameter",
                "-Werror",
                "-DAEGON_HMX_HOST_SIM",
            ])
            .arg("-I")
            .arg(&dsp_dir)
            .arg(&src)
            .args(["-lm", "-lpthread", "-o"])
            .arg(&out)
            .status()
            .expect("compile hmx_fitq_dense_verify.c");
        assert!(status.success(), "compiling hmx_fitq_dense_verify.c failed");
        out
    })
}

fn rng_u64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

fn rng_f32(s: &mut u64, amp: f32) -> f32 {
    let u = ((rng_u64(s) >> 11) as f64) / ((1u64 << 53) as f64);
    ((u * 2.0 - 1.0) * amp as f64) as f32
}

fn make_sign_words(len: usize, rng: &mut u64) -> Vec<u32> {
    let nw = len.div_ceil(32);
    (0..nw).map(|_| rng_u64(rng) as u32).collect()
}

fn make_fitq_record(
    rows: usize,
    cols: usize,
    code_name: &str,
    rot_in: usize,
    rot_out: usize,
    rng: &mut u64,
) -> Vec<u8> {
    let s_row: Vec<f32> = if code_name == "plain8" {
        (0..rows)
            .map(|_| 0.0005 * (0.5 + 0.5 * ((rng_u64(rng) & 255) as f32 / 255.0)))
            .collect()
    } else {
        (0..rows)
            .map(|_| 0.008 * (0.5 + 0.5 * ((rng_u64(rng) & 255) as f32 / 255.0)))
            .collect()
    };
    let in_sw = (rot_in > 1).then(|| make_sign_words(cols, rng));
    let out_sw = (rot_out > 1).then(|| make_sign_words(rows, rng));
    let (code_id, unit, raw) = if code_name == "plain8" {
        let b: Vec<u8> = (0..rows * cols).map(|_| (rng_u64(rng) & 255) as u8).collect();
        (FITQ_PLAIN8_CODE_ID, 1.0f32, b)
    } else {
        let spec = fitq_code_by_name(code_name).unwrap();
        let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
        let b: Vec<u8> = (0..nw)
            .flat_map(|_| (rng_u64(rng) as u32).to_le_bytes())
            .collect();
        (spec.id, 0.0625f32, b)
    };
    pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id,
            rot_in,
            rot_out,
            unit,
            streams_or_u8: &raw,
            s_row: &s_row,
            out_signs_words: out_sw.as_deref(),
            in_signs_words: in_sw.as_deref(),
        },
    )
    .unwrap()
    .0
}

fn make_q4_rowpacked(rows: usize, cols: usize, rng: &mut u64) -> Vec<u8> {
    let stride = q4_row_stride_bytes(cols);
    let mut out = vec![0u8; rows * stride];
    let mut f32_row = vec![0.0f32; cols];
    for r in 0..rows {
        for v in &mut f32_row {
            *v = rng_f32(rng, 0.05);
        }
        quantize_row_packed_q4_g32(&f32_row, &mut out[r * stride..(r + 1) * stride]);
    }
    out
}

fn make_q4_soa(rows: usize, cols: usize, rng: &mut u64) -> Vec<u8> {
    let sc_off = q4_g32_scales_offset(rows, cols);
    let total = q4_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total];
    let q_stride = cols / 2;
    let ng = cols / 32;
    let s_stride = ng * 2;
    let mut f32_row = vec![0.0f32; cols];
    let mut sc = vec![0u16; ng];
    for r in 0..rows {
        for v in &mut f32_row {
            *v = rng_f32(rng, 0.05);
        }
        quantize_row_q4_g32(
            &f32_row,
            &mut out[r * q_stride..(r + 1) * q_stride],
            &mut sc,
        );
        let dst_sc = &mut out[sc_off + r * s_stride..sc_off + (r + 1) * s_stride];
        for (i, &s) in sc.iter().enumerate() {
            dst_sc[i * 2..i * 2 + 2].copy_from_slice(&s.to_le_bytes());
        }
    }
    out
}

fn dummy_tokenizer(vocab: usize) -> AegonTokenizer {
    AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: HashMap::new(),
        merges: HashMap::new(),
        special_tokens: Vec::new(),
        byte_tokens: [0; 256],
        bos_id: 0,
        eos_id: 1,
        is_gpt2_byte_bpe: true,
        add_bos_default: false,
        pre_tokenizer: PreTokenizer::ByteLevelGpt2,
    }
}

fn as_bytes<T>(v: &T) -> &[u8] {
    // SAFETY: T is a plain #[repr(C)] POD descriptor with no drop glue or padding references.
    unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    assert_eq!(b.len() % 4, 0);
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn stats(got: &[f32], reference: &[f32]) -> (f64, f64, f64) {
    assert_eq!(got.len(), reference.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut diff2 = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&a, &b) in got.iter().zip(reference.iter()) {
        let a = a as f64;
        let b = b as f64;
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        dot += a * b;
        na += a * a;
        nb += b * b;
        diff2 += (a - b) * (a - b);
    }
    let rel_l2 = if nb > 0.0 {
        (diff2 / nb).sqrt()
    } else {
        diff2.sqrt()
    };
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na * nb).sqrt()
    } else {
        0.0
    };
    (cos, rel_l2, max_abs)
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0
}

fn parse_hmx_counts(stdout: &str) -> (u64, u64) {
    let key = "hmx_counts=(";
    let idx = stdout
        .find(key)
        .unwrap_or_else(|| panic!("missing hmx_counts in stdout:\n{stdout}"));
    let rest = &stdout[idx + key.len()..];
    let end = rest.find(')').expect("unterminated hmx_counts");
    let mut parts = rest[..end].split(',');
    let ok = parts.next().unwrap().parse::<u64>().unwrap();
    let fb = parts.next().unwrap().parse::<u64>().unwrap();
    (ok, fb)
}

fn write_synthetic_fitq_gqa_aegon(
    path: &std::path::Path,
    cfg: &Qwen35Config,
    layer_specs: &[[(&str, usize, usize); 7]],
    seed: u64,
) {
    let mut rng = seed;
    let cfg_json = cfg.to_json_bytes();
    let tok_bytes = dummy_tokenizer(cfg.vocab_size).to_bytes();
    let mut wr = AegonWriter::create(path, ArchId::GqaDense, &cfg_json, &tok_bytes).unwrap();
    let emb = make_q4_rowpacked(cfg.vocab_size, cfg.hidden_size, &mut rng);
    let head = make_q4_soa(cfg.vocab_size, cfg.hidden_size, &mut rng);
    let out_norm: Vec<u8> = (0..cfg.hidden_size)
        .flat_map(|_| (0.85f32 + 0.3 * ((rng_u64(&mut rng) & 255) as f32 / 255.0)).to_le_bytes())
        .collect();
    wr.add_tensor(
        "token_embd.weight",
        DType::Q4G32,
        &[cfg.vocab_size as u64, cfg.hidden_size as u64],
        &emb,
    )
    .unwrap();
    wr.add_tensor(
        "output.weight",
        DType::Q4G32,
        &[cfg.vocab_size as u64, cfg.hidden_size as u64],
        &head,
    )
    .unwrap();
    wr.add_tensor(
        "output_norm.weight",
        DType::F32,
        &[cfg.hidden_size as u64],
        &out_norm,
    )
    .unwrap();

    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let hd = cfg.head_dim;
    for (l, specs) in layer_specs.iter().enumerate() {
        let p = format!("blk.{l}");
        let make_norm = |n: usize, r: &mut u64| -> Vec<u8> {
            (0..n)
                .flat_map(|_| (0.8f32 + 0.4 * ((rng_u64(r) & 255) as f32 / 255.0)).to_le_bytes())
                .collect()
        };
        wr.add_tensor(
            &format!("{p}.attn_norm.weight"),
            DType::F32,
            &[hs as u64],
            &make_norm(hs, &mut rng),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.post_attention_norm.weight"),
            DType::F32,
            &[hs as u64],
            &make_norm(hs, &mut rng),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.attn_q_norm.weight"),
            DType::F32,
            &[hd as u64],
            &make_norm(hd, &mut rng),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.attn_k_norm.weight"),
            DType::F32,
            &[hd as u64],
            &make_norm(hd, &mut rng),
        )
        .unwrap();
        let mats = [
            ("attn_q.weight", q_dim, hs),
            ("attn_k.weight", kv_dim, hs),
            ("attn_v.weight", kv_dim, hs),
            ("attn_output.weight", hs, q_dim),
            ("ffn_gate.weight", inter, hs),
            ("ffn_up.weight", inter, hs),
            ("ffn_down.weight", hs, inter),
        ];
        for (i, (suffix, rows, cols)) in mats.iter().enumerate() {
            let (code, rot_in, rot_out) = specs[i];
            let rec = make_fitq_record(*rows, *cols, code, rot_in, rot_out, &mut rng);
            wr.add_tensor_with_flags(
                &format!("{p}.{suffix}"),
                DType::Fitq,
                &[*rows as u64, *cols as u64],
                0,
                &rec,
            )
            .unwrap();
        }
    }
    wr.finish().unwrap();
}

#[test]
fn hmx_fitq_tile_expander_and_granite_gemm_host_sim() {
    let bin = build_hmx_fitq_dense_verify();
    let out = Command::new(bin)
        .arg("--tile-gemm")
        .output()
        .expect("run hmx_fitq_dense_verify --tile-gemm");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "hmx_fitq_dense_verify --tile-gemm failed:\n{stdout}\n{stderr}"
    );
    assert!(stdout.contains("PASS tile_expand bit-exact"), "{stdout}");
    assert!(stdout.contains("PASS hvx_dense_gemv_all_codes (15 codes)"), "{stdout}");
    assert!(stdout.contains("PASS v68_int32_to_f32_and_a8_quant"), "{stdout}");
    assert!(stdout.contains("PASS hvx_dense_gemv_non512_rows"), "{stdout}");
    assert!(stdout.contains("PASS runtime_fail_fallback"), "{stdout}");
    assert!(stdout.contains("ALL PASSED"), "{stdout}");
}

#[test]
fn hmx_fitq_gqa_dense_e2e_host_sim() {
    let bin = build_hmx_fitq_dense_verify();
    let out = Command::new(bin)
        .arg("--gqa-e2e")
        .output()
        .expect("run hmx_fitq_dense_verify --gqa-e2e");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "hmx_fitq_dense_verify --gqa-e2e failed:\n{stdout}\n{stderr}"
    );
    let (hmx_ok, hmx_fb) = parse_hmx_counts(&stdout);
    assert_eq!(hmx_ok, 14, "{stdout}");
    assert_eq!(hmx_fb, 0, "{stdout}");
    assert!(stdout.contains("ALL PASSED"), "{stdout}");
}

#[test]
fn dense_fitq_gqa_hexagon_budget_and_cpu_oracle_parity() {
    let dir = std::env::temp_dir().join(format!("aegon_dense_fitq_hmx_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let cfg = Qwen35Config {
        vocab_size: 128,
        hidden_size: 512,
        intermediate_size: 1024,
        num_hidden_layers: 2,
        full_attention_interval: 1,
        num_attention_heads: 8,
        num_key_value_heads: 4,
        head_dim: 64,
        rotary_dim: 64,
        mrope_sections: Qwen35Config::default_mrope_sections(64),
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
        qk_norm: true,
        gated_attention: false,
        attention_scale: 1.0 / (64.0f32).sqrt(),
        moe: None,
        conv_mix: None,
    };

    let layer_specs: [[(&str, usize, usize); 7]; 2] = [
        [
            ("fq2", 256, 64),
            ("plain8", 256, 1),
            ("fq3p5", 256, 64),
            ("fq2p5", 256, 1),
            ("fq2", 256, 64),
            ("fq3", 256, 1),
            ("fq3p5", 256, 64),
        ],
        [
            ("fq2p5", 256, 1),
            ("fq4", 256, 64),
            ("plain8", 256, 1),
            ("fq2", 256, 64),
            ("fq3", 256, 1),
            ("fq2", 256, 64),
            ("fq2p5", 256, 1),
        ],
    ];

    let model_path = dir.join("dense_fitq_2l.aegon");
    write_synthetic_fitq_gqa_aegon(&model_path, &cfg, &layer_specs, 0xF17D_2026_1229);

    let ws_budget = WeightSource::open(&model_path).unwrap();
    validate_qwen35_hexagon_config(&cfg).unwrap();
    validate_qwen35_hexagon_norm_quant_tails(&cfg, &ws_budget).unwrap();
    let max_ctx_fitq = max_hexagon_ctx(&ws_budget, KvFormat::F16, 0).unwrap();
    assert!(max_ctx_fitq >= 4096, "expected max_ctx >= 4096, got {max_ctx_fitq}");

    let fitq_mat_bytes: u64 = (0..cfg.num_hidden_layers)
        .flat_map(|l| {
            [
                format!("blk.{l}.attn_q.weight"),
                format!("blk.{l}.attn_k.weight"),
                format!("blk.{l}.attn_v.weight"),
                format!("blk.{l}.attn_output.weight"),
                format!("blk.{l}.ffn_gate.weight"),
                format!("blk.{l}.ffn_up.weight"),
                format!("blk.{l}.ffn_down.weight"),
            ]
        })
        .map(|n| ws_budget.fitq_matrix_bytes(&n).unwrap().0.len() as u64)
        .sum();
    let hs = cfg.hidden_size as u64;
    let inter = cfg.intermediate_size as u64;
    let q_dim = (cfg.num_attention_heads * cfg.head_dim) as u64;
    let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u64;
    let q4_mat_bytes = (cfg.num_hidden_layers as u64)
        * (q_dim * hs + 2 * kv_dim * hs + hs * q_dim + 2 * inter * hs + hs * inter)
        / 2;
    assert!(
        fitq_mat_bytes < q4_mat_bytes,
        "FITQ matrices ({fitq_mat_bytes} B) should be smaller than Q4 ({q4_mat_bytes} B)"
    );

    let granite_cfg = Qwen35Config {
        vocab_size: 100_352,
        hidden_size: 4096,
        intermediate_size: 12_800,
        num_hidden_layers: 40,
        full_attention_interval: 1,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        rotary_dim: 128,
        mrope_sections: Qwen35Config::default_mrope_sections(128),
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: true,
        eos_token_ids: vec![],
        qk_norm: false,
        gated_attention: false,
        attention_scale: 1.0 / (128.0f32).sqrt(),
        moe: None,
        conv_mix: None,
    };
    validate_qwen35_hexagon_config(&granite_cfg).unwrap();
    let g_hs = granite_cfg.hidden_size as u64;
    let g_inter = granite_cfg.intermediate_size as u64;
    let g_q = (granite_cfg.num_attention_heads * granite_cfg.head_dim) as u64;
    let g_kv = (granite_cfg.num_key_value_heads * granite_cfg.head_dim) as u64;
    let g_params_per_layer =
        g_q * g_hs + 2 * g_kv * g_hs + g_hs * g_q + 2 * g_inter * g_hs + g_hs * g_inter;
    let g_fitq_slab_est = (granite_cfg.num_hidden_layers as u64) * (g_params_per_layer * 20 / 64);
    let g_q4_slab_est = (granite_cfg.num_hidden_layers as u64) * (g_params_per_layer * 9 / 16);
    assert!(g_fitq_slab_est < HEXAGON_DENSE_MAPPED_RPCMEM_BYTES);
    assert!(g_q4_slab_est > HEXAGON_DENSE_MAPPED_RPCMEM_BYTES);
    let g_state = Qwen35HexStateLayout::from_config_with_format(&granite_cfg, 4096, KvFormat::Q8G32);
    let g_budget = check_qwen35_hexagon_memory_budget_with_reserve(
        g_fitq_slab_est,
        g_state.total_bytes as u64,
        0,
        64 * 1024 * 1024,
        HEXAGON_DENSE_MAPPED_RPCMEM_BYTES,
    );
    assert!(g_budget.is_ok(), "Granite 4.2 8B FITQ 2.5bpw+Q8KV@4k budget must fit: {g_budget:?}");

    let batch = 32usize;
    let kv_cap = 64usize;
    let prompt: Vec<u32> = (0..batch).map(|i| ((i * 7 + 3) % cfg.vocab_size) as u32).collect();

    let cpu_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&model_path).unwrap()).unwrap());
    let mut cpu_sess = Qwen35CpuSession::new(Arc::clone(&cpu_model), kv_cap, 2);
    cpu_sess.set_prefill_hidden_window(batch);
    cpu_sess.prefill_tokens(&prompt).unwrap();
    let (_, cpu_hidden_all) = cpu_sess.prefill_hidden();
    assert_eq!(cpu_hidden_all.len(), batch * cfg.hidden_size);
    let cpu_logits = cpu_sess.logits.clone();
    let cpu_top1 = argmax(&cpu_logits);

    let mut h_in = vec![0.0f32; batch * cfg.hidden_size];
    for (t, &tok) in prompt.iter().enumerate() {
        cpu_model
            .embed_token(tok, &mut h_in[t * cfg.hidden_size..(t + 1) * cfg.hidden_size])
            .unwrap();
    }

    let ws = WeightSource::open(&model_path).unwrap();
    let state_layout = Qwen35HexStateLayout::from_config_with_format(&cfg, kv_cap, KvFormat::F16);
    let mut slab_bytes = Vec::<u8>::new();
    let push_aligned = |buf: &mut Vec<u8>, src: &[u8]| -> u32 {
        let off = align_up(buf.len() as u64, DATA_ALIGN) as usize;
        buf.resize(off, 0);
        buf.extend_from_slice(src);
        off as u32
    };
    let push_f32 = |buf: &mut Vec<u8>, name: &str| -> u32 {
        let v = ws.read_f32_vec(name).unwrap();
        push_aligned(buf, &f32_slice_to_bytes(&v))
    };
    let push_fitq = |buf: &mut Vec<u8>, name: &str, rows: usize, cols: usize| -> u32 {
        let (bytes, hdr) = ws.fitq_matrix_bytes(name).unwrap();
        hdr.validate_against_dims(rows, cols).unwrap();
        push_aligned(buf, bytes)
    };

    let mut layers = [TestQwen35LayerDesc::default(); MAX_SLAB_LAYERS];
    let q_dim_u = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim_u = cfg.num_key_value_heads * cfg.head_dim;
    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        let (k_off, v_off) = match state_layout.layers[l] {
            Qwen35HexLayerOff::FullAttn { k_off, v_off } => (k_off as u32, v_off as u32),
            other => panic!("expected FullAttn, got {other:?}"),
        };
        let mut d = TestQwen35LayerDesc {
            layer_idx: l as u32,
            is_full_attn: QWEN35_LAYER_FULL_ATTN,
            attn_norm_off: push_f32(&mut slab_bytes, &format!("{p}.attn_norm.weight")),
            post_attn_norm_off: push_f32(&mut slab_bytes, &format!("{p}.post_attention_norm.weight")),
            q_norm_off: push_f32(&mut slab_bytes, &format!("{p}.attn_q_norm.weight")),
            k_norm_off: push_f32(&mut slab_bytes, &format!("{p}.attn_k_norm.weight")),
            kv_k_off: k_off,
            kv_v_off: v_off,
            fitq_mask: 0x7f,
            ..Default::default()
        };
        d.q_qs_off = push_fitq(&mut slab_bytes, &format!("{p}.attn_q.weight"), q_dim_u, cfg.hidden_size);
        d.k_qs_off = push_fitq(&mut slab_bytes, &format!("{p}.attn_k.weight"), kv_dim_u, cfg.hidden_size);
        d.v_qs_off = push_fitq(&mut slab_bytes, &format!("{p}.attn_v.weight"), kv_dim_u, cfg.hidden_size);
        d.o_qs_off = push_fitq(&mut slab_bytes, &format!("{p}.attn_output.weight"), cfg.hidden_size, q_dim_u);
        d.ffn_gate_qs_off =
            push_fitq(&mut slab_bytes, &format!("{p}.ffn_gate.weight"), cfg.intermediate_size, cfg.hidden_size);
        d.ffn_up_qs_off =
            push_fitq(&mut slab_bytes, &format!("{p}.ffn_up.weight"), cfg.intermediate_size, cfg.hidden_size);
        d.ffn_down_qs_off =
            push_fitq(&mut slab_bytes, &format!("{p}.ffn_down.weight"), cfg.hidden_size, cfg.intermediate_size);
        layers[l] = d;
    }

    let desc = TestQwen35SlabDesc {
        num_layers: cfg.num_hidden_layers as u32,
        pos: 0,
        hidden_size: cfg.hidden_size as u32,
        intermediate_size: cfg.intermediate_size as u32,
        num_heads: cfg.num_attention_heads as u32,
        num_kv_heads: cfg.num_key_value_heads as u32,
        head_dim: cfg.head_dim as u32,
        rotary_dim: cfg.rotary_dim as u32,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_state_size: 0,
        ssm_inner_size: 0,
        kv_capacity: kv_cap as u32,
        rms_norm_eps: cfg.rms_norm_eps,
        slab_dsp_va: 0,
        state_dsp_va: 0,
        snap_dsp_va: 0,
        snap_step_stride: 0,
        attention_scale: cfg.attention_scale,
        flags: QWEN35_SLAB_FLAG_QK_NORM,
        conv_kernel: 0,
        sliding_window: 0,
        sw_kv_capacity: 0,
        layers,
    };

    let inv_freq: Vec<f32> = (0..cfg.rotary_dim / 2)
        .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
        .collect();
    let mut aux = vec![0.0f32; batch * 128];
    for t in 0..batch {
        fill_qwen35_mrope_aux(
            &inv_freq,
            cfg.mrope_sections,
            [t as u32, t as u32, t as u32],
            &mut aux[t * 128..(t + 1) * 128],
        );
    }

    let desc_path = dir.join("desc.bin");
    let slab_path = dir.join("slab.bin");
    let aux_path = dir.join("aux.bin");
    let h_in_path = dir.join("h_in.bin");
    let out_hmx_path = dir.join("h_out_hmx.bin");
    let out_hvx_path = dir.join("h_out_hvx.bin");
    let out_b1_path = dir.join("h_out_b1.bin");

    std::fs::write(&desc_path, as_bytes(&desc)).unwrap();
    std::fs::write(&slab_path, &slab_bytes).unwrap();
    std::fs::write(&aux_path, f32_slice_to_bytes(&aux)).unwrap();
    std::fs::write(&h_in_path, f32_slice_to_bytes(&h_in)).unwrap();

    let bin = build_hmx_fitq_dense_verify();
    let out = Command::new(bin)
        .arg("--verify-slab")
        .arg(&desc_path)
        .arg(&slab_path)
        .arg(&aux_path)
        .arg(&h_in_path)
        .arg(&out_hmx_path)
        .arg(&out_hvx_path)
        .arg(&out_b1_path)
        .output()
        .expect("run hmx_fitq_dense_verify --verify-slab");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "hmx_fitq_dense_verify --verify-slab failed:\n{stdout}\n{stderr}"
    );
    let (hmx_ok, hmx_fb) = parse_hmx_counts(&stdout);
    assert_eq!(hmx_ok, 14, "{stdout}");
    assert_eq!(hmx_fb, 0, "{stdout}");

    let h_out_hmx_raw = bytes_to_f32_vec(&std::fs::read(&out_hmx_path).unwrap());
    let h_out_hvx_raw = bytes_to_f32_vec(&std::fs::read(&out_hvx_path).unwrap());
    let h_out_b1_raw = bytes_to_f32_vec(&std::fs::read(&out_b1_path).unwrap());
    let (_, _, hvx_b1_max) = stats(&h_out_hvx_raw, &h_out_b1_raw);

    let out_norm = ws.read_f32_vec("output_norm.weight").unwrap();
    let apply_final_norm = |raw: &[f32]| -> Vec<f32> {
        let hs = cfg.hidden_size;
        let mut normed = vec![0.0f32; raw.len()];
        for t in 0..batch {
            let x = &raw[t * hs..(t + 1) * hs];
            let ss: f32 = x.iter().map(|v| v * v).sum();
            let inv = 1.0f32 / (ss / (hs as f32) + cfg.rms_norm_eps).sqrt();
            let y = &mut normed[t * hs..(t + 1) * hs];
            for i in 0..hs {
                y[i] = x[i] * inv * out_norm[i];
            }
        }
        normed
    };
    let h_out_hmx = apply_final_norm(&h_out_hmx_raw);
    let h_out_hvx = apply_final_norm(&h_out_hvx_raw);
    let h_out_b1 = apply_final_norm(&h_out_b1_raw);

    let (hmx_cos, hmx_rel, hmx_max) = stats(&h_out_hmx, cpu_hidden_all);
    let (hvx_cos, hvx_rel, hvx_max) = stats(&h_out_hvx, cpu_hidden_all);
    let (b1_cos, b1_rel, b1_max) = stats(&h_out_b1, cpu_hidden_all);

    let last = (batch - 1) * cfg.hidden_size;
    let mut logits_hmx = vec![0.0f32; cfg.vocab_size];
    let mut logits_hvx = vec![0.0f32; cfg.vocab_size];
    let mut logits_b1 = vec![0.0f32; cfg.vocab_size];
    cpu_sess
        .compute_lm_head(&h_out_hmx[last..last + cfg.hidden_size], &mut logits_hmx)
        .unwrap();
    cpu_sess
        .compute_lm_head(&h_out_hvx[last..last + cfg.hidden_size], &mut logits_hvx)
        .unwrap();
    cpu_sess
        .compute_lm_head(&h_out_b1[last..last + cfg.hidden_size], &mut logits_b1)
        .unwrap();

    let hmx_top1 = argmax(&logits_hmx);
    let hvx_top1 = argmax(&logits_hvx);
    let b1_top1 = argmax(&logits_b1);

    eprintln!(
        "ORACLE PARITY: hmx(cos={hmx_cos:.7} rel={hmx_rel:.3e} max={hmx_max:.3e} top1={hmx_top1}) \
         hvx(cos={hvx_cos:.7} rel={hvx_rel:.3e} max={hvx_max:.3e} top1={hvx_top1}) \
         b1(cos={b1_cos:.7} rel={b1_rel:.3e} max={b1_max:.3e} top1={b1_top1}) \
         hvx_vs_b1(max={hvx_b1_max:.3e}) cpu_top1={cpu_top1} \
         fitq_mat_bytes={fitq_mat_bytes} q4_mat_bytes={q4_mat_bytes} max_ctx_fitq={max_ctx_fitq}"
    );

    assert!(hmx_cos > 0.9999 && hmx_rel < 5e-3, "hmx vs cpu: cos={hmx_cos} rel={hmx_rel}");
    assert!(hvx_cos > 0.9999, "hvx vs cpu: cos={hvx_cos} rel={hvx_rel}");
    assert!(b1_cos > 0.9999, "b1 vs cpu: cos={b1_cos} rel={b1_rel}");
    assert!(hvx_b1_max <= 1e-4, "hvx vs b1 max_abs={hvx_b1_max}");
    assert_eq!(hmx_top1, cpu_top1);
    assert_eq!(hvx_top1, cpu_top1);
    assert_eq!(b1_top1, cpu_top1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hmx_fitq_pr11_regressions_host_sim() {
    let bin = build_hmx_fitq_dense_verify();
    let out = Command::new(bin)
        .arg("--regressions")
        .output()
        .expect("run hmx_fitq_dense_verify --regressions");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "hmx_fitq_dense_verify --regressions failed:\n{stdout}\n{stderr}"
    );
    assert!(stdout.contains("PASS reg_h1_call0"), "{stdout}");
    assert!(stdout.contains("PASS reg_h1_call1"), "{stdout}");
    assert!(stdout.contains("PASS reg_h2_mixed_fitq_q4"), "{stdout}");
    assert!(stdout.contains("PASS reg_m2_rot2048_tight_vtcm"), "{stdout}");
    assert!(stdout.contains("PASS reg_m2_rot2048_soft_fallback"), "{stdout}");
    assert!(stdout.contains("PASS reg_m6_unit_0"), "{stdout}");
    assert!(stdout.contains("PASS reg_m6_unit_1"), "{stdout}");
    assert!(stdout.contains("PASS reg_m5_invalid_hdr_and_fwht_guard"), "{stdout}");
    assert!(stdout.contains("PASS reg_h3_hs768_mixed"), "{stdout}");
    assert!(stdout.contains("ALL PASSED"), "{stdout}");
}

#[test]
fn dense_fitq_hs768_cpu_oracle_parity() {
    let dir = std::env::temp_dir().join(format!("aegon_dense_fitq_hs768_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let cfg = Qwen35Config {
        vocab_size: 128,
        hidden_size: 768,
        intermediate_size: 1536,
        num_hidden_layers: 2,
        full_attention_interval: 1,
        num_attention_heads: 12,
        num_key_value_heads: 4,
        head_dim: 64,
        rotary_dim: 64,
        mrope_sections: Qwen35Config::default_mrope_sections(64),
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
        qk_norm: true,
        gated_attention: false,
        attention_scale: 1.0 / (64.0f32).sqrt(),
        moe: None,
        conv_mix: None,
    };

    let layer_specs: [[(&str, usize, usize); 7]; 2] = [
        [
            ("fq2", 256, 64),
            ("plain8", 256, 1),
            ("fq3p5", 256, 64),
            ("fq2p5", 256, 1),
            ("fq2", 256, 64),
            ("fq3", 256, 1),
            ("fq3p5", 256, 64),
        ],
        [
            ("fq2p5", 256, 1),
            ("fq4", 256, 64),
            ("plain8", 256, 1),
            ("fq2", 256, 64),
            ("fq3", 256, 1),
            ("fq2", 256, 64),
            ("fq2p5", 256, 1),
        ],
    ];

    let model_path = dir.join("dense_fitq_hs768.aegon");
    write_synthetic_fitq_gqa_aegon(&model_path, &cfg, &layer_specs, 0xF17D_0768_2026);
    validate_qwen35_hexagon_config(&cfg).unwrap();

    let batch = 8usize;
    let kv_cap = 32usize;
    let prompt: Vec<u32> = (0..batch).map(|i| ((i * 5 + 1) % cfg.vocab_size) as u32).collect();

    let cpu_model = Arc::new(Qwen35CpuModel::load(WeightSource::open(&model_path).unwrap()).unwrap());
    let mut cpu_sess = Qwen35CpuSession::new(Arc::clone(&cpu_model), kv_cap, 2);
    cpu_sess.set_prefill_hidden_window(batch);
    cpu_sess.prefill_tokens(&prompt).unwrap();
    let (_, cpu_hidden_all) = cpu_sess.prefill_hidden();

    let mut h_in = vec![0.0f32; batch * cfg.hidden_size];
    for (t, &tok) in prompt.iter().enumerate() {
        cpu_model
            .embed_token(tok, &mut h_in[t * cfg.hidden_size..(t + 1) * cfg.hidden_size])
            .unwrap();
    }

    let ws = WeightSource::open(&model_path).unwrap();
    let state_layout = Qwen35HexStateLayout::from_config_with_format(&cfg, kv_cap, KvFormat::F16);
    let mut slab_bytes = Vec::<u8>::new();
    let push_aligned = |buf: &mut Vec<u8>, src: &[u8]| -> u32 {
        let off = align_up(buf.len() as u64, DATA_ALIGN) as usize;
        buf.resize(off, 0);
        buf.extend_from_slice(src);
        off as u32
    };
    let push_f32 = |buf: &mut Vec<u8>, name: &str| -> u32 {
        let v = ws.read_f32_vec(name).unwrap();
        push_aligned(buf, &f32_slice_to_bytes(&v))
    };
    let push_fitq = |buf: &mut Vec<u8>, name: &str, rows: usize, cols: usize| -> u32 {
        let (bytes, hdr) = ws.fitq_matrix_bytes(name).unwrap();
        hdr.validate_against_dims(rows, cols).unwrap();
        push_aligned(buf, bytes)
    };

    let mut layers = [TestQwen35LayerDesc::default(); MAX_SLAB_LAYERS];
    let q_dim_u = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim_u = cfg.num_key_value_heads * cfg.head_dim;
    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        let (k_off, v_off) = match state_layout.layers[l] {
            Qwen35HexLayerOff::FullAttn { k_off, v_off } => (k_off as u32, v_off as u32),
            other => panic!("expected FullAttn, got {other:?}"),
        };
        let mut d = TestQwen35LayerDesc {
            layer_idx: l as u32,
            is_full_attn: QWEN35_LAYER_FULL_ATTN,
            attn_norm_off: push_f32(&mut slab_bytes, &format!("{p}.attn_norm.weight")),
            post_attn_norm_off: push_f32(&mut slab_bytes, &format!("{p}.post_attention_norm.weight")),
            q_norm_off: push_f32(&mut slab_bytes, &format!("{p}.attn_q_norm.weight")),
            k_norm_off: push_f32(&mut slab_bytes, &format!("{p}.attn_k_norm.weight")),
            kv_k_off: k_off,
            kv_v_off: v_off,
            fitq_mask: 0x7f,
            ..Default::default()
        };
        d.q_qs_off = push_fitq(&mut slab_bytes, &format!("{p}.attn_q.weight"), q_dim_u, cfg.hidden_size);
        d.k_qs_off = push_fitq(&mut slab_bytes, &format!("{p}.attn_k.weight"), kv_dim_u, cfg.hidden_size);
        d.v_qs_off = push_fitq(&mut slab_bytes, &format!("{p}.attn_v.weight"), kv_dim_u, cfg.hidden_size);
        d.o_qs_off = push_fitq(&mut slab_bytes, &format!("{p}.attn_output.weight"), cfg.hidden_size, q_dim_u);
        d.ffn_gate_qs_off =
            push_fitq(&mut slab_bytes, &format!("{p}.ffn_gate.weight"), cfg.intermediate_size, cfg.hidden_size);
        d.ffn_up_qs_off =
            push_fitq(&mut slab_bytes, &format!("{p}.ffn_up.weight"), cfg.intermediate_size, cfg.hidden_size);
        d.ffn_down_qs_off =
            push_fitq(&mut slab_bytes, &format!("{p}.ffn_down.weight"), cfg.hidden_size, cfg.intermediate_size);
        layers[l] = d;
    }

    let desc = TestQwen35SlabDesc {
        num_layers: cfg.num_hidden_layers as u32,
        pos: 0,
        hidden_size: cfg.hidden_size as u32,
        intermediate_size: cfg.intermediate_size as u32,
        num_heads: cfg.num_attention_heads as u32,
        num_kv_heads: cfg.num_key_value_heads as u32,
        head_dim: cfg.head_dim as u32,
        rotary_dim: cfg.rotary_dim as u32,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_state_size: 0,
        ssm_inner_size: 0,
        kv_capacity: kv_cap as u32,
        rms_norm_eps: cfg.rms_norm_eps,
        slab_dsp_va: 0,
        state_dsp_va: 0,
        snap_dsp_va: 0,
        snap_step_stride: 0,
        attention_scale: cfg.attention_scale,
        flags: QWEN35_SLAB_FLAG_QK_NORM,
        conv_kernel: 0,
        sliding_window: 0,
        sw_kv_capacity: 0,
        layers,
    };

    let inv_freq: Vec<f32> = (0..cfg.rotary_dim / 2)
        .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
        .collect();
    let mut aux = vec![0.0f32; batch * 128];
    for t in 0..batch {
        fill_qwen35_mrope_aux(
            &inv_freq,
            cfg.mrope_sections,
            [t as u32, t as u32, t as u32],
            &mut aux[t * 128..(t + 1) * 128],
        );
    }

    let desc_path = dir.join("desc.bin");
    let slab_path = dir.join("slab.bin");
    let aux_path = dir.join("aux.bin");
    let h_in_path = dir.join("h_in.bin");
    let out_hmx_path = dir.join("h_out_hmx.bin");
    let out_hvx_path = dir.join("h_out_hvx.bin");
    let out_b1_path = dir.join("h_out_b1.bin");

    std::fs::write(&desc_path, as_bytes(&desc)).unwrap();
    std::fs::write(&slab_path, &slab_bytes).unwrap();
    std::fs::write(&aux_path, f32_slice_to_bytes(&aux)).unwrap();
    std::fs::write(&h_in_path, f32_slice_to_bytes(&h_in)).unwrap();

    let bin = build_hmx_fitq_dense_verify();
    let out = Command::new(bin)
        .arg("--verify-slab")
        .arg(&desc_path)
        .arg(&slab_path)
        .arg(&aux_path)
        .arg(&h_in_path)
        .arg(&out_hmx_path)
        .arg(&out_hvx_path)
        .arg(&out_b1_path)
        .output()
        .expect("run hmx_fitq_dense_verify --verify-slab hs768");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "hs768 verify failed:\n{stdout}\n{stderr}");

    let h_out_hvx_raw = bytes_to_f32_vec(&std::fs::read(&out_hvx_path).unwrap());
    let h_out_b1_raw = bytes_to_f32_vec(&std::fs::read(&out_b1_path).unwrap());
    let (_, _, hvx_b1_max) = stats(&h_out_hvx_raw, &h_out_b1_raw);

    let out_norm = ws.read_f32_vec("output_norm.weight").unwrap();
    let apply_final_norm = |raw: &[f32]| -> Vec<f32> {
        let hs = cfg.hidden_size;
        let mut normed = vec![0.0f32; raw.len()];
        for t in 0..batch {
            let x = &raw[t * hs..(t + 1) * hs];
            let ss: f32 = x.iter().map(|v| v * v).sum();
            let inv = 1.0f32 / (ss / (hs as f32) + cfg.rms_norm_eps).sqrt();
            let y = &mut normed[t * hs..(t + 1) * hs];
            for i in 0..hs {
                y[i] = x[i] * inv * out_norm[i];
            }
        }
        normed
    };
    let h_out_hvx = apply_final_norm(&h_out_hvx_raw);
    let h_out_b1 = apply_final_norm(&h_out_b1_raw);
    let (hvx_cos, hvx_rel, _) = stats(&h_out_hvx, cpu_hidden_all);
    let (b1_cos, b1_rel, _) = stats(&h_out_b1, cpu_hidden_all);
    let (tail_cos, tail_rel, _) = stats(&h_out_b1[512..768], &cpu_hidden_all[512..768]);
    assert!(hvx_cos > 0.9999, "hs768 hvx vs cpu: cos={hvx_cos} rel={hvx_rel}");
    assert!(b1_cos > 0.9999, "hs768 b1 vs cpu: cos={b1_cos} rel={b1_rel}");
    assert!(tail_cos > 0.9999, "hs768 tail vs cpu: cos={tail_cos} rel={tail_rel}");
    assert!(hvx_b1_max <= 1e-4, "hs768 hvx vs b1 max={hvx_b1_max}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dense_fitq_loader_rejects_non_qwen35_and_nonzero_had_log2() {
    let dir = std::env::temp_dir().join(format!("aegon_dense_fitq_reject_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut rng = 0xDEAD_BEEF_1234_5678u64;
    let tok_bytes = dummy_tokenizer(128).to_bytes();

    let gemma_path = dir.join("gemma4_fitq.aegon");
    let gemma_cfg = aegon_core::config::Gemma4Config {
        vocab_size: 128,
        hidden_size: 512,
        intermediate_size: 1024,
        use_double_wide_mlp: false,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        global_head_dim: 64,
        sliding_window: 128,
        num_kv_shared_layers: 0,
        hidden_size_per_layer_input: 0,
        vocab_size_per_layer_input: 0,
        rms_norm_eps: 1e-5,
        final_logit_softcapping: 0.0,
        rope_theta_sliding: 10_000.0,
        rope_theta_full: 10_000.0,
        partial_rotary_factor_full: 1.0,
        tie_word_embeddings: true,
        bos_token_id: 0,
        eos_token_ids: vec![1],
        layer_types: vec![aegon_core::config::LayerType::Full],
    };
    let mut gwr = AegonWriter::create(&gemma_path, ArchId::Gemma4Text, &gemma_cfg.to_json_bytes(), &tok_bytes).unwrap();
    gwr.add_tensor("token_embd.weight", DType::Q4G32, &[128, 512], &make_q4_rowpacked(128, 512, &mut rng)).unwrap();
    gwr.add_tensor("output_norm.weight", DType::F32, &[512], &f32_slice_to_bytes(&vec![1.0f32; 512])).unwrap();
    for name in [
        "l0.in_norm",
        "l0.post_attn_norm",
        "l0.pre_ffn_norm",
        "l0.post_ffn_norm",
    ] {
        gwr.add_tensor(name, DType::F32, &[512], &f32_slice_to_bytes(&vec![1.0f32; 512])).unwrap();
    }
    for name in ["l0.q_norm", "l0.k_norm"] {
        gwr.add_tensor(name, DType::F32, &[64], &f32_slice_to_bytes(&vec![1.0f32; 64])).unwrap();
    }
    gwr.add_tensor("l0.q", DType::Fitq, &[256, 512], &make_fitq_record(256, 512, "fq2", 256, 1, &mut rng)).unwrap();
    for (n, r, c) in [
        ("l0.k", 128, 512),
        ("l0.v", 128, 512),
        ("l0.o", 512, 256),
        ("l0.gate", 1024, 512),
        ("l0.up", 1024, 512),
        ("l0.down", 512, 1024),
    ] {
        gwr.add_tensor(n, DType::Q4G32, &[r as u64, c as u64], &make_q4_soa(r, c, &mut rng)).unwrap();
    }
    gwr.finish().unwrap();
    let gws = WeightSource::open(&gemma_path).unwrap();
    let gbytes = aegon_hexagon::gemma4_dsp::planned_gemma4_hexagon_bytes_with_format(&gws, 64, KvFormat::F16)
        .expect("gemma4_dsp must accept 2D FITQ dense linear tensor");
    assert!(gbytes > 0);

    let gemma_ple_path = dir.join("gemma4_fitq_ple.aegon");
    let mut gemma_ple_cfg = gemma_cfg.clone();
    gemma_ple_cfg.hidden_size_per_layer_input = 256;
    gemma_ple_cfg.vocab_size_per_layer_input = 128;
    let mut gpwr = AegonWriter::create(&gemma_ple_path, ArchId::Gemma4Text, &gemma_ple_cfg.to_json_bytes(), &tok_bytes).unwrap();
    gpwr.add_tensor("embed", DType::Q4G32, &[128, 512], &make_q4_rowpacked(128, 512, &mut rng)).unwrap();
    gpwr.add_tensor("ple", DType::Q4G32, &[128, 256], &make_q4_rowpacked(128, 256, &mut rng)).unwrap();
    gpwr.add_tensor("ple_model_proj", DType::Q4G32, &[256, 512], &make_q4_soa(256, 512, &mut rng)).unwrap();
    gpwr.add_tensor("ple_proj_norm", DType::F32, &[256], &f32_slice_to_bytes(&vec![1.0f32; 256])).unwrap();
    gpwr.add_tensor("final_norm", DType::F32, &[512], &f32_slice_to_bytes(&vec![1.0f32; 512])).unwrap();
    for name in [
        "l0.in_norm",
        "l0.post_attn_norm",
        "l0.pre_ffn_norm",
        "l0.post_ffn_norm",
        "l0.post_ple_norm",
    ] {
        gpwr.add_tensor(name, DType::F32, &[512], &f32_slice_to_bytes(&vec![1.0f32; 512])).unwrap();
    }
    gpwr.add_tensor("l0.scalar", DType::F32, &[1], &f32_slice_to_bytes(&[1.0f32])).unwrap();
    for name in ["l0.q_norm", "l0.k_norm"] {
        gpwr.add_tensor(name, DType::F32, &[64], &f32_slice_to_bytes(&vec![1.0f32; 64])).unwrap();
    }
    for (n, r, c) in [
        ("l0.q", 256, 512),
        ("l0.k", 128, 512),
        ("l0.v", 128, 512),
        ("l0.o", 512, 256),
        ("l0.gate", 1024, 512),
        ("l0.up", 1024, 512),
        ("l0.down", 512, 1024),
        ("l0.ple_proj", 512, 256),
    ] {
        gpwr.add_tensor(n, DType::Q4G32, &[r as u64, c as u64], &make_q4_soa(r, c, &mut rng)).unwrap();
    }
    gpwr.add_tensor("l0.ple_gate", DType::Fitq, &[256, 512], &make_fitq_record(256, 512, "fq2", 256, 1, &mut rng)).unwrap();
    gpwr.finish().unwrap();
    let gpws = WeightSource::open(&gemma_ple_path).unwrap();
    let gerr = aegon_hexagon::gemma4_dsp::planned_gemma4_hexagon_bytes_with_format(&gpws, 64, KvFormat::F16)
        .expect_err("gemma4_dsp must reject 2D FITQ tensor on PLE projection");
    assert!(gerr.contains("FITQ"), "unexpected gemma4 ple error: {gerr}");

    let q_path = dir.join("qwen35_fitq_had.aegon");
    let cfg = Qwen35Config {
        vocab_size: 128,
        hidden_size: 512,
        intermediate_size: 1024,
        num_hidden_layers: 1,
        full_attention_interval: 1,
        num_attention_heads: 8,
        num_key_value_heads: 4,
        head_dim: 64,
        rotary_dim: 64,
        mrope_sections: Qwen35Config::default_mrope_sections(64),
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
        qk_norm: true,
        gated_attention: false,
        attention_scale: 1.0 / (64.0f32).sqrt(),
        moe: None,
        conv_mix: None,
    };
    let mut qwr = AegonWriter::create(&q_path, ArchId::GqaDense, &cfg.to_json_bytes(), &tok_bytes).unwrap();
    qwr.add_tensor("token_embd.weight", DType::Q4G32, &[128, 512], &make_q4_rowpacked(128, 512, &mut rng)).unwrap();
    qwr.add_tensor("output.weight", DType::Q4G32, &[128, 512], &make_q4_soa(128, 512, &mut rng)).unwrap();
    qwr.add_tensor("output_norm.weight", DType::F32, &[512], &f32_slice_to_bytes(&vec![1.0f32; 512])).unwrap();
    for (n, len) in [
        ("blk.0.attn_norm.weight", 512),
        ("blk.0.post_attention_norm.weight", 512),
        ("blk.0.attn_q_norm.weight", 64),
        ("blk.0.attn_k_norm.weight", 64),
    ] {
        qwr.add_tensor(n, DType::F32, &[len as u64], &f32_slice_to_bytes(&vec![1.0f32; len])).unwrap();
    }
    qwr.add_tensor_with_flags(
        "blk.0.attn_q.weight",
        DType::Fitq,
        &[512, 512],
        6,
        &make_fitq_record(512, 512, "fq2", 256, 1, &mut rng),
    )
    .unwrap();
    for (n, r, c) in [
        ("blk.0.attn_k.weight", 256, 512),
        ("blk.0.attn_v.weight", 256, 512),
        ("blk.0.attn_output.weight", 512, 512),
        ("blk.0.ffn_gate.weight", 1024, 512),
        ("blk.0.ffn_up.weight", 1024, 512),
        ("blk.0.ffn_down.weight", 512, 1024),
    ] {
        qwr.add_tensor(n, DType::Q4G32, &[r as u64, c as u64], &make_q4_soa(r, c, &mut rng)).unwrap();
    }
    qwr.finish().unwrap();
    let qws = WeightSource::open(&q_path).unwrap();
    let qerr = max_hexagon_ctx(&qws, KvFormat::F16, 0)
        .expect_err("qwen35_dsp must reject 2D FITQ tensor with non-zero had_log2");
    assert!(qerr.contains("had_log2"), "unexpected qwen35 error: {qerr}");

    let _ = std::fs::remove_dir_all(&dir);
}
