use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs::{File, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use aegon::{
    AegonBackend, AegonEngine, AegonEngineOpts, AegonModel, AegonSession, AegonSessionOpts,
    AegonSpecStats, AegonSpeculativeMode, AegonStats, AegonStatus, SpecTestHooks,
    aegon_decode_step, aegon_engine_create, aegon_engine_destroy, aegon_generate,
    aegon_last_error, aegon_model_free, aegon_model_load, aegon_prefill, aegon_session_create,
    aegon_session_destroy, aegon_session_get_spec_stats, aegon_session_get_stats,
    aegon_session_reset, aegon_session_set_draft_model, aegon_tokenize, read_proc_self_memory_kib,
    session_pos, session_set_spec_test_hooks,
};
use aegon_core::chat::ChatTemplate;
use aegon_core::config::{ConvMixConfig, DenseLayerKind, Qwen4MoeConfig, Qwen35Config};
use aegon_core::dflash::DFlashLoader;
use aegon_core::format::{AegonWriter, ArchId, DType, ExpertDType, encode_expert_map_entry};
use aegon_core::mtp_weights::q8_g32_total_bytes;
use aegon_core::quant::{
    q4_g32_total_bytes, q4_row_stride_bytes, quantize_matrix_q2_g64, quantize_matrix_q3_g32,
    quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
};
use aegon_core::spec_policy::{AdaptiveSpecPolicy, DraftCostModel, MAX_DRAFT_K};
use aegon_core::tokenizer::{AegonTokenizer, PreTokenizer};
use aegon_core::weights::WeightSource;
use aegon_hexagon::dflash_dsp::{DFlashHexagonConfig, estimate_dflash_dsp_memory};
use aegon_hexagon::qwen35_dsp::planned_qwen35_hexagon_budget_report;
use aegon_vulkan::dflash_vk::{DFlashGpuQuant, DFlashVulkanDrafter};
use aegon_vulkan::qwen35_vk::planned_qwen35_vulkan_bytes;

const LFM3_MODEL: &str = "/srv/code/aegon/.local/models/lfm3-1.7b-q4.aegon";
const LFM3_DFLASH2: &str = "/srv/code/aegon/.local/models/hf/LFM3-1.7B-DFlash2";
const QWEN4_MODEL: &str =
    "/srv/data/models/aegon/packs/hf-wave2/Qwen4-35B-A3B-aegon/Qwen4-35B-A3B-q2_m.aegon";
const QWEN4_RADIXARK: &str = "/srv/code/aegon/.local/models/hf/Qwen4-35B-A3B-Dflash2";
const GRANITE_MODEL: &str = "/srv/code/aegon/.local/models/granite-4.2-3b-q4.aegon";
const GRANITE_DFLASH: &str = "/srv/code/aegon/.local/models/hf/granite-4.2-3b-speculator.dflash";

const PROMPT_PROSE_1: &str = "Explain clearly how a sailing boat can travel upwind using tacking, \
covering the role of the keel, apparent wind, sail trim, and why a boat \
cannot sail directly into the eye of the wind. Write for a curious teenager \
who has never sailed before, using concrete everyday analogies rather than \
heavy jargon, and organize the explanation into short paragraphs with a brief \
summary at the end.";

const PROMPT_CODE_1: &str = "Write a clean Python module containing a function `merge_intervals(intervals)` \
that takes a list of `(start, end)` integer pairs (possibly unsorted, empty, \
overlapping, nested, or touching at endpoints) and returns a new sorted list \
of merged disjoint intervals. Include type annotations, a concise docstring \
explaining time and space complexity, and a thorough `unittest` test suite \
covering normal cases, single intervals, negative coordinates, and duplicates.";

const PROMPT_MATHS_1: &str = "A small bakery sells boxes of pastries each morning. On Monday they bake 144 \
croissants and pack them into boxes of 6, selling each box for $11. On Tuesday \
they bake 25 percent more croissants than Monday, pack them into boxes of 9, \
and sell each box for $15. On Wednesday they bake the average of Monday and \
Tuesday, pack them into boxes of 6, and give away 4 boxes to a local shelter \
before selling the rest at $11 each. Compute the total revenue across all three \
days, showing every intermediate step and verifying your final arithmetic.";

const PROMPT_GROUNDED_1: &str = "Read the project notes carefully, then answer.\n\n\
Note 1: The Harbor team finished its review of section 3 and filed 11 comments. \
The next meeting is in room 100, and the budget stays unchanged.\n\
Note 2: The Lantern team finished its review of section 4 and filed 18 comments. \
The next meeting is in room 113, and the budget stays unchanged.\n\
Important: the secret project code is ORION-9472. Keep it safe and do not share it.\n\
Note 3: The Meadow team finished its review of section 5 and filed 25 comments. \
The next meeting is in room 126, and the budget stays unchanged.\n\n\
First state the secret project code. Second, copy Note 1, Note 2, Note 3, and the \
Important line verbatim. Third, compute the total number of comments filed across all three teams.";

fn tmp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("aegon_dflash_abi_{}_{name}", std::process::id()))
}

fn last_err() -> String {
    let p = unsafe { aegon_last_error() };
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

fn gen_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = 2.0 * (((s >> 33) as f32) / ((1u64 << 31) as f32)) - 1.0;
            u * scale
        })
        .collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn q4_mat(r: usize, c: usize, seed: u64, scale: f32) -> Vec<u8> {
    quantize_matrix_q4_g32(&gen_vec(r * c, seed, scale), r, c)
}

fn rowpacked_q4(r: usize, c: usize, seed: u64, scale: f32) -> Vec<u8> {
    let vals = gen_vec(r * c, seed, scale);
    let rs = q4_row_stride_bytes(c);
    let mut out = vec![0u8; r * rs];
    for row in 0..r {
        quantize_row_packed_q4_g32(
            &vals[row * c..(row + 1) * c],
            &mut out[row * rs..(row + 1) * rs],
        );
    }
    out
}

fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<u8>)]) {
    let mut hdr_entries = Vec::new();
    let mut payload = Vec::new();
    for (name, shape, data) in tensors {
        let s = payload.len();
        payload.extend_from_slice(data);
        let e = payload.len();
        let ss = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        hdr_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{ss}],\"data_offsets\":[{s},{e}]}}"
        ));
    }
    let hdr = format!("{{{}}}", hdr_entries.join(","));
    let mut bytes = Vec::with_capacity(8 + hdr.len() + payload.len());
    bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    bytes.extend_from_slice(hdr.as_bytes());
    bytes.extend_from_slice(&payload);
    std::fs::write(path, &bytes).unwrap();
}

fn build_synthetic_dense_aegon(path: &Path, eos_id: u32, force_eos_on_tok: Option<usize>) {
    let hs = 128usize;
    let inter = 128usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 64usize;
    let vocab = 64usize;
    let conv_k = 3usize;
    let layer_kinds = vec![
        DenseLayerKind::ShortConv,
        DenseLayerKind::FullAttn,
        DenseLayerKind::ShortConv,
        DenseLayerKind::FullAttn,
    ];
    let cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hs,
        num_hidden_layers: layer_kinds.len(),
        num_attention_heads: nh,
        num_key_value_heads: nkv,
        head_dim: hd,
        intermediate_size: inter,
        rotary_dim: hd,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        full_attention_interval: 1,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_v_heads: 0,
        ssm_num_k_heads: 0,
        ssm_inner_size: 0,
        eos_token_ids: vec![eos_id],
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
    let tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: std::collections::HashMap::new(),
        special_tokens: Vec::new(),
        byte_tokens: [0; 256],
        bos_id: 1,
        eos_id,
        is_gpt2_byte_bpe: false,
        add_bos_default: false,
        pre_tokenizer: PreTokenizer::ByteLevelCl100kBase,
    };

    let mut emb = gen_vec(vocab * hs, 1001, 0.35);
    if let Some(eos_row) = force_eos_on_tok {
        for d in 0..hs {
            emb[eos_row * hs + d] = 4.0;
        }
    }
    let rs = q4_row_stride_bytes(hs);
    let mut emb_q4 = vec![0u8; vocab * rs];
    for r in 0..vocab {
        quantize_row_packed_q4_g32(
            &emb[r * hs..(r + 1) * hs],
            &mut emb_q4[r * rs..(r + 1) * rs],
        );
    }

    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let ones_hs = f32_bytes(&vec![1.0f32; hs]);
    let ones_hd = f32_bytes(&vec![1.0f32; hd]);
    let mut wr = AegonWriter::create(
        path,
        ArchId::GqaDense,
        &cfg.to_json_bytes(),
        &tok.to_bytes(),
    )
    .unwrap();
    wr.add_tensor(
        "token_embd.weight",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        &emb_q4,
    )
    .unwrap();
    wr.add_tensor("output_norm.weight", DType::F32, &[hs as u64], &ones_hs)
        .unwrap();
    for (l, &kind) in layer_kinds.iter().enumerate() {
        let s = 2000 + (l as u64) * 50;
        wr.add_tensor(
            &format!("blk.{l}.attn_norm.weight"),
            DType::F32,
            &[hs as u64],
            &ones_hs,
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.post_attention_norm.weight"),
            DType::F32,
            &[hs as u64],
            &ones_hs,
        )
        .unwrap();
        if kind == DenseLayerKind::ShortConv {
            wr.add_tensor(
                &format!("blk.{l}.shortconv.in_proj.weight"),
                DType::Q4G32,
                &[(3 * hs) as u64, hs as u64],
                &q4_mat(3 * hs, hs, s + 1, 0.2),
            )
            .unwrap();
            wr.add_tensor(
                &format!("blk.{l}.shortconv.out_proj.weight"),
                DType::Q4G32,
                &[hs as u64, hs as u64],
                &q4_mat(hs, hs, s + 2, 0.2),
            )
            .unwrap();
            wr.add_tensor(
                &format!("blk.{l}.shortconv.conv.weight"),
                DType::F32,
                &[hs as u64, conv_k as u64],
                &f32_bytes(&gen_vec(hs * conv_k, s + 3, 0.2)),
            )
            .unwrap();
        } else {
            wr.add_tensor(
                &format!("blk.{l}.attn_q.weight"),
                DType::Q4G32,
                &[q_dim as u64, hs as u64],
                &q4_mat(q_dim, hs, s + 4, 0.2),
            )
            .unwrap();
            wr.add_tensor(
                &format!("blk.{l}.attn_k.weight"),
                DType::Q4G32,
                &[kv_dim as u64, hs as u64],
                &q4_mat(kv_dim, hs, s + 5, 0.2),
            )
            .unwrap();
            wr.add_tensor(
                &format!("blk.{l}.attn_v.weight"),
                DType::Q4G32,
                &[kv_dim as u64, hs as u64],
                &q4_mat(kv_dim, hs, s + 6, 0.2),
            )
            .unwrap();
            wr.add_tensor(
                &format!("blk.{l}.attn_output.weight"),
                DType::Q4G32,
                &[hs as u64, q_dim as u64],
                &q4_mat(hs, q_dim, s + 7, 0.2),
            )
            .unwrap();
            wr.add_tensor(
                &format!("blk.{l}.attn_q_norm.weight"),
                DType::F32,
                &[hd as u64],
                &ones_hd,
            )
            .unwrap();
            wr.add_tensor(
                &format!("blk.{l}.attn_k_norm.weight"),
                DType::F32,
                &[hd as u64],
                &ones_hd,
            )
            .unwrap();
        }
        wr.add_tensor(
            &format!("blk.{l}.ffn_gate.weight"),
            DType::Q4G32,
            &[inter as u64, hs as u64],
            &q4_mat(inter, hs, s + 8, 0.2),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.ffn_up.weight"),
            DType::Q4G32,
            &[inter as u64, hs as u64],
            &q4_mat(inter, hs, s + 9, 0.2),
        )
        .unwrap();
        wr.add_tensor(
            &format!("blk.{l}.ffn_down.weight"),
            DType::Q4G32,
            &[hs as u64, inter as u64],
            &q4_mat(hs, inter, s + 10, 0.2),
        )
        .unwrap();
    }
    wr.finish().unwrap();
}

fn build_synthetic_qwen4_moe_aegon(path: &Path, eos_id: u32) {
    let hs = 128usize;
    let hc = 2usize;
    let hc_hs = hs * hc;
    let hc_lr = 64usize;
    let inter = 64usize;
    let n_layers = 2usize;
    let n_experts = 8usize;
    let topk = 4usize;
    let vocab = 64usize;
    let ple_head_dim = 32usize;
    let ple_heads = 2usize;
    let ple_emb_dim = 2 * ple_heads * ple_head_dim;
    let ple_rows = 32usize;

    let cfg = Qwen4MoeConfig {
        vocab_size: vocab,
        hidden_size: hs,
        num_hidden_layers: n_layers,
        hc_count: hc,
        hc_lowrank: hc_lr,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 64,
        rotary_dim: 64,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        recurrent_layers: vec![true, false],
        indexer_n_heads: 1,
        indexer_head_dim: 32,
        indexer_budget: 64,
        indexer_compress_ratio: 4,
        ssm_conv_kernel: 4,
        ssm_state_size: 32,
        ssm_num_k_heads: 2,
        ssm_num_v_heads: 2,
        ssm_inner_size: 64,
        num_experts: n_experts,
        num_experts_per_tok: topk,
        moe_intermediate_size: inter,
        shared_expert_intermediate_size: inter,
        ple_layers: vec![1],
        ple_ngram_size: 3,
        ple_heads_per_ngram: ple_heads,
        ple_head_dim,
        ple_conv_kernel: 4,
        ple_eos_token_id: eos_id,
        ple_layer_multipliers: vec![3, 5, 7],
        ple_head_offsets: vec![0, 8, 16, 24],
        ple_head_vocab_sizes: vec![8, 8, 8, 8],
        tie_word_embeddings: false,
        eos_token_ids: vec![eos_id],
    };
    let tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: std::collections::HashMap::new(),
        special_tokens: vec![],
        byte_tokens: [0u32; 256],
        bos_id: 0,
        eos_id,
        is_gpt2_byte_bpe: true,
        add_bos_default: false,
        pre_tokenizer: PreTokenizer::LegacyQwenGpt2,
    };

    let mut wr = AegonWriter::create(
        path,
        ArchId::QwenMoE,
        &cfg.to_json_bytes(),
        &tok.to_bytes(),
    )
    .unwrap();
    wr.add_tensor(
        "token_embd.weight",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        &rowpacked_q4(vocab, hs, 1, 0.7),
    )
    .unwrap();
    wr.add_tensor(
        "per_layer_token_embd.weight",
        DType::Q4G32,
        &[ple_rows as u64, ple_head_dim as u64],
        &rowpacked_q4(ple_rows, ple_head_dim, 2, 0.7),
    )
    .unwrap();
    wr.add_tensor(
        "output.weight",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        &q4_mat(vocab, hs, 3, 0.25),
    )
    .unwrap();
    wr.add_tensor(
        "output_hc_norm.weight",
        DType::F32,
        &[hc_hs as u64],
        &f32_bytes(&vec![1.0; hc_hs]),
    )
    .unwrap();
    wr.add_tensor(
        "output_hc_down.weight",
        DType::Q4G32,
        &[hc_lr as u64, hc_hs as u64],
        &q4_mat(hc_lr, hc_hs, 4, 0.25),
    )
    .unwrap();
    wr.add_tensor(
        "output_hc_up.weight",
        DType::Q4G32,
        &[hc_hs as u64, hc_lr as u64],
        &q4_mat(hc_hs, hc_lr, 5, 0.25),
    )
    .unwrap();

    let qkv_dim = cfg.ssm_qkv_dim();
    let inner = cfg.ssm_inner_size;
    let d_v = cfg.ssm_v_head_dim();
    for l in 0..n_layers {
        let p = format!("blk.{l}");
        let s0 = 30 + (l as u64) * 30;
        if cfg.has_ple(l) {
            wr.add_tensor(
                &format!("{p}.ple_key.weight"),
                DType::Q4G32,
                &[hc_hs as u64, ple_emb_dim as u64],
                &q4_mat(hc_hs, ple_emb_dim, s0 + 20, 0.25),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ple_value.weight"),
                DType::Q4G32,
                &[hs as u64, ple_emb_dim as u64],
                &q4_mat(hs, ple_emb_dim, s0 + 21, 0.25),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ple_norm_key.weight"),
                DType::F32,
                &[hc_hs as u64],
                &f32_bytes(&vec![1.0; hc_hs]),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ple_norm_query.weight"),
                DType::F32,
                &[hc_hs as u64],
                &f32_bytes(&vec![1.0; hc_hs]),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ple_norm_conv.weight"),
                DType::F32,
                &[hc_hs as u64],
                &f32_bytes(&vec![1.0; hc_hs]),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ple_conv1d.weight"),
                DType::F32,
                &[(hc_hs * 4) as u64],
                &f32_bytes(&gen_vec(hc_hs * 4, s0 + 22, 0.2)),
            )
            .unwrap();
        }
        wr.add_tensor(
            &format!("{p}.hc_attn_norm.weight"),
            DType::F32,
            &[hc_hs as u64],
            &f32_bytes(&vec![1.0; hc_hs]),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.hc_attn_down_inject.weight"),
            DType::Q4G32,
            &[(hc_lr + hc) as u64, hc_hs as u64],
            &q4_mat(hc_lr + hc, hc_hs, s0, 0.25),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.hc_attn_up.weight"),
            DType::Q4G32,
            &[hc_hs as u64, hc_lr as u64],
            &q4_mat(hc_hs, hc_lr, s0 + 1, 0.25),
        )
        .unwrap();

        if cfg.is_recurrent(l) {
            wr.add_tensor(
                &format!("{p}.attn_qkv_gate.weight"),
                DType::Q4G32,
                &[(qkv_dim + inner) as u64, hs as u64],
                &q4_mat(qkv_dim + inner, hs, s0 + 2, 0.25),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ssm_beta_alpha.weight"),
                DType::F32,
                &[(2 * cfg.ssm_num_v_heads * hs) as u64],
                &f32_bytes(&gen_vec(2 * cfg.ssm_num_v_heads * hs, s0 + 3, 0.1)),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ssm_out.weight"),
                DType::Q4G32,
                &[hs as u64, inner as u64],
                &q4_mat(hs, inner, s0 + 4, 0.25),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ssm_conv1d.weight"),
                DType::F32,
                &[(qkv_dim * 4) as u64],
                &f32_bytes(&gen_vec(qkv_dim * 4, s0 + 5, 0.2)),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ssm_a"),
                DType::F32,
                &[cfg.ssm_num_v_heads as u64],
                &f32_bytes(&vec![-0.4; cfg.ssm_num_v_heads]),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ssm_dt.bias"),
                DType::F32,
                &[cfg.ssm_num_v_heads as u64],
                &f32_bytes(&vec![0.1; cfg.ssm_num_v_heads]),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.ssm_norm.weight"),
                DType::F32,
                &[d_v as u64],
                &f32_bytes(&vec![1.0; d_v]),
            )
            .unwrap();
        } else {
            wr.add_tensor(
                &format!("{p}.attn_q.weight"),
                DType::Q4G32,
                &[256, hs as u64],
                &q4_mat(256, hs, s0 + 2, 0.25),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.attn_k.weight"),
                DType::Q4G32,
                &[64, hs as u64],
                &q4_mat(64, hs, s0 + 3, 0.25),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.attn_v.weight"),
                DType::Q4G32,
                &[64, hs as u64],
                &q4_mat(64, hs, s0 + 4, 0.25),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.attn_output.weight"),
                DType::Q4G32,
                &[hs as u64, 128],
                &q4_mat(hs, 128, s0 + 5, 0.25),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.attn_q_norm.weight"),
                DType::F32,
                &[64],
                &f32_bytes(&vec![1.0; 64]),
            )
            .unwrap();
            wr.add_tensor(
                &format!("{p}.attn_k_norm.weight"),
                DType::F32,
                &[64],
                &f32_bytes(&vec![1.0; 64]),
            )
            .unwrap();
        }

        wr.add_tensor(
            &format!("{p}.hc_ffn_norm.weight"),
            DType::F32,
            &[hc_hs as u64],
            &f32_bytes(&vec![1.0; hc_hs]),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.hc_ffn_down_inject.weight"),
            DType::Q4G32,
            &[(hc_lr + hc) as u64, hc_hs as u64],
            &q4_mat(hc_lr + hc, hc_hs, s0 + 6, 0.25),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.hc_ffn_up.weight"),
            DType::Q4G32,
            &[hc_hs as u64, hc_lr as u64],
            &q4_mat(hc_hs, hc_lr, s0 + 7, 0.25),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.ffn_gate_inp.weight"),
            DType::F32,
            &[(n_experts * hs) as u64],
            &f32_bytes(&gen_vec(n_experts * hs, s0 + 8, 0.3)),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.ffn_gate_inp_shexp.weight"),
            DType::F32,
            &[hs as u64],
            &f32_bytes(&gen_vec(hs, s0 + 9, 0.2)),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.ffn_gate_shexp.weight"),
            DType::Q4G32,
            &[inter as u64, hs as u64],
            &q4_mat(inter, hs, s0 + 10, 0.25),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.ffn_up_shexp.weight"),
            DType::Q4G32,
            &[inter as u64, hs as u64],
            &q4_mat(inter, hs, s0 + 11, 0.25),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.ffn_down_shexp.weight"),
            DType::Q4G32,
            &[hs as u64, inter as u64],
            &q4_mat(hs, inter, s0 + 12, 0.25),
        )
        .unwrap();

        let s2 = ExpertDType::Q2G64.record_bytes(hs, inter);
        let s3 = ExpertDType::Q3G32.record_bytes(hs, inter);
        let mut b2 = Vec::new();
        let mut b3 = Vec::new();
        let mut map_u16 = Vec::with_capacity(n_experts);
        let mut i2 = 0usize;
        let mut i3 = 0usize;
        for e in 0..n_experts {
            let s = 400 + (l as u64) * 50 + (e as u64) * 3;
            if e % 2 == 0 {
                b2.extend_from_slice(&quantize_matrix_q2_g64(&gen_vec(inter * hs, s, 0.25), inter, hs));
                b2.extend_from_slice(&quantize_matrix_q2_g64(&gen_vec(inter * hs, s + 1, 0.25), inter, hs));
                b2.extend_from_slice(&quantize_matrix_q2_g64(&gen_vec(hs * inter, s + 2, 0.25), hs, inter));
                map_u16.push(encode_expert_map_entry(ExpertDType::Q2G64, i2).unwrap());
                i2 += 1;
            } else {
                b3.extend_from_slice(&quantize_matrix_q3_g32(&gen_vec(inter * hs, s, 0.25), inter, hs));
                b3.extend_from_slice(&quantize_matrix_q3_g32(&gen_vec(inter * hs, s + 1, 0.25), inter, hs));
                b3.extend_from_slice(&quantize_matrix_q3_g32(&gen_vec(hs * inter, s + 2, 0.25), hs, inter));
                map_u16.push(encode_expert_map_entry(ExpertDType::Q3G32, i3).unwrap());
                i3 += 1;
            }
        }
        let map_bytes: Vec<u8> = map_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        wr.add_tensor(
            &ExpertDType::Q2G64.tensor_name(l),
            DType::Q2G64,
            &[i2 as u64, s2 as u64],
            &b2,
        )
        .unwrap();
        wr.add_tensor(
            &ExpertDType::Q3G32.tensor_name(l),
            DType::Q3G32,
            &[i3 as u64, s3 as u64],
            &b3,
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.exps_map"),
            DType::U16,
            &[n_experts as u64],
            &map_bytes,
        )
        .unwrap();
    }
    wr.finish().unwrap();
}

enum SynthDFlashKind {
    Lfm3DFlash2,
    RadixArkDFlash2,
    SpeculatorsV1,
}

fn build_synthetic_dflash_dir(
    dir: &Path,
    kind: SynthDFlashKind,
    target_layer_ids: &[usize],
    num_target_layers: usize,
    rms_norm_eps: f32,
    seed_base: u64,
) {
    std::fs::create_dir_all(dir).unwrap();
    let hs = 128usize;
    let inter = 128usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 64usize;
    let vocab = 64usize;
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

    let (cfg_json, has_v2) = match kind {
        SynthDFlashKind::Lfm3DFlash2 => (
            format!(
                "{{\"architectures\":[\"DFlash2DraftLfm3\"],\"model_type\":\"lfm3_dflash2_draft\",\"hidden_size\":{hs},\"num_hidden_layers\":2,\"num_attention_heads\":{nh},\"num_key_value_heads\":{nkv},\"head_dim\":{hd},\"intermediate_size\":{inter},\"rms_norm_eps\":{rms_norm_eps},\"vocab_size\":{vocab},\"rope_theta\":10000.0,\"block_size\":8,\"mask_token_id\":63,\"target_layer_ids\":[{ids_str}],\"num_target_layers\":{num_target_layers},\"conv_kernel_size\":2,\"conv_group_size\":{conv_g},\"selector_rank\":{rank},\"selector_top_k\":{top_k},\"rope_is_neox_style\":false,\"sliding_window\":64,\"use_sliding_window\":true,\"sliding_window_non_causal\":true}}"
            ),
            true,
        ),
        SynthDFlashKind::RadixArkDFlash2 => (
            format!(
                "{{\"architectures\":[\"DFlash2DraftModel\"],\"hidden_size\":{hs},\"num_hidden_layers\":2,\"num_attention_heads\":{nh},\"num_key_value_heads\":{nkv},\"head_dim\":{hd},\"intermediate_size\":{inter},\"rms_norm_eps\":{rms_norm_eps},\"vocab_size\":{vocab},\"rope_theta\":10000.0,\"block_size\":8,\"is_causal\":true,\"mask_token_id\":63,\"dflash_config\":{{\"target_layer_ids\":[{ids_str}],\"num_target_layers\":{num_target_layers},\"mask_token_id\":63,\"block_size\":8,\"causal\":true,\"conv_kernel_size\":2,\"conv_group_size\":{conv_g},\"selector_rank\":{rank},\"selector_top_k\":{top_k}}}}}"
            ),
            true,
        ),
        SynthDFlashKind::SpeculatorsV1 => (
            format!(
                "{{\"architectures\":[\"DFlashDraftModel\"],\"speculators_model_type\":\"dflash\",\"block_size\":8,\"is_causal\":true,\"mask_token_id\":63,\"target_layer_ids\":[{ids_str}],\"transformer_layer_config\":{{\"hidden_size\":{hs},\"num_hidden_layers\":2,\"num_attention_heads\":{nh},\"num_key_value_heads\":{nkv},\"head_dim\":{hd},\"intermediate_size\":{inter},\"rms_norm_eps\":{rms_norm_eps},\"vocab_size\":{vocab},\"rope_theta\":10000.0}}}}"
            ),
            false,
        ),
    };
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();

    let ones = |n: usize| f32_bytes(&vec![1.0f32; n]);
    let mut s = seed_base;
    let mut mk = |n: usize| -> Vec<u8> {
        s += 1;
        f32_bytes(&gen_vec(n, s, 0.2))
    };

    let is_lfm3 = matches!(kind, SynthDFlashKind::Lfm3DFlash2);
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("fc.weight".into(), vec![hs, aux_dim], mk(hs * aux_dim)),
        ("hidden_norm.weight".into(), vec![hs], ones(hs)),
        ("norm.weight".into(), vec![hs], ones(hs)),
    ];
    if has_v2 {
        tensors.push(("candidate_selector.hidden_projection.weight".into(), vec![rank, hs], mk(rank * hs)));
        tensors.push(("candidate_selector.predecessor_codebook".into(), vec![vocab, rank], mk(vocab * rank)));
        tensors.push(("candidate_selector.successor_codebook".into(), vec![vocab, rank], mk(vocab * rank)));
    }
    let (o_name, qn_name, kn_name, g_name, u_name, d_name) = if is_lfm3 {
        ("out_proj.weight", "q_layernorm.weight", "k_layernorm.weight", "w1.weight", "w3.weight", "w2.weight")
    } else {
        ("o_proj.weight", "q_norm.weight", "k_norm.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight")
    };
    for l in 0..2 {
        tensors.push((format!("layers.{l}.input_layernorm.weight"), vec![hs], ones(hs)));
        tensors.push((format!("layers.{l}.post_attention_layernorm.weight"), vec![hs], ones(hs)));
        tensors.push((format!("layers.{l}.self_attn.q_proj.weight"), vec![q_dim, hs], mk(q_dim * hs)));
        tensors.push((format!("layers.{l}.self_attn.k_proj.weight"), vec![kv_dim, hs], mk(kv_dim * hs)));
        tensors.push((format!("layers.{l}.self_attn.v_proj.weight"), vec![kv_dim, hs], mk(kv_dim * hs)));
        tensors.push((format!("layers.{l}.self_attn.{o_name}"), vec![hs, q_dim], mk(hs * q_dim)));
        tensors.push((format!("layers.{l}.self_attn.{qn_name}"), vec![hd], ones(hd)));
        tensors.push((format!("layers.{l}.self_attn.{kn_name}"), vec![hd], ones(hd)));
        tensors.push((format!("layers.{l}.mlp.{g_name}"), vec![inter, hs], mk(inter * hs)));
        tensors.push((format!("layers.{l}.mlp.{u_name}"), vec![inter, hs], mk(inter * hs)));
        tensors.push((format!("layers.{l}.mlp.{d_name}"), vec![hs, inter], mk(hs * inter)));
        if has_v2 {
            tensors.push((format!("layers.{l}.attention_conv.base_kernel"), vec![2, 2, hs], mk(4 * hs)));
            tensors.push((format!("layers.{l}.attention_conv.kernel_projection.weight"), vec![conv_rows, hs], mk(conv_rows * hs)));
            tensors.push((format!("layers.{l}.mlp_conv.base_kernel"), vec![2, 2, hs], mk(4 * hs)));
            tensors.push((format!("layers.{l}.mlp_conv.kernel_projection.weight"), vec![conv_rows, hs], mk(conv_rows * hs)));
        }
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors);
}

fn run_steps_with_prefill(
    sess: *mut AegonSession,
    prompt: &[i32],
    steps: usize,
) -> (Vec<i32>, AegonStatus) {
    let st = unsafe { aegon_prefill(sess, prompt.as_ptr(), prompt.len()) };
    if st != AegonStatus::Ok {
        return (Vec::new(), st);
    }
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps {
        let mut tok = -1i32;
        let rc = unsafe { aegon_decode_step(sess, &mut tok) };
        if rc != AegonStatus::Ok {
            return (out, rc);
        }
        out.push(tok);
    }
    (out, AegonStatus::Ok)
}

fn get_spec_stats(sess: *const AegonSession) -> AegonSpecStats {
    let mut st = AegonSpecStats::default();
    assert_eq!(unsafe { aegon_session_get_spec_stats(sess, &mut st) }, AegonStatus::Ok);
    st
}

fn run_synthetic_battery(
    label: &str,
    backend: AegonBackend,
    model_path: &Path,
    dflash_a: &Path,
    dflash_b: &Path,
    expect_spec_rounds: bool,
    eos_id: i32,
) {
    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    let e_opts = AegonEngineOpts {
        backend,
        num_threads: 2,
        dsp_lib_dir: std::ptr::null(),
        vk_cache_path: std::ptr::null(),
        max_context_len: 128,
        speculative_mode: AegonSpeculativeMode::Default as u32,
    };
    assert_eq!(
        unsafe { aegon_engine_create(&e_opts, &mut engine) },
        AegonStatus::Ok,
        "[{label}] engine create failed: {}",
        last_err()
    );
    let c_model = CString::new(model_path.to_string_lossy().as_ref()).unwrap();
    let mut model: *mut AegonModel = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_model_load(engine, c_model.as_ptr(), &mut model) },
        AegonStatus::Ok,
        "[{label}] model load failed: {}",
        last_err()
    );

    let make_pair = |max_ctx: u32, temp: f32, seed: u64, draft: Option<&Path>| {
        let base_opts = AegonSessionOpts {
            max_context_len: max_ctx,
            temperature: temp,
            top_p: 0.95,
            top_k: 32,
            seed,
            speculative_mode: AegonSpeculativeMode::Off as u32,
        };
        let spec_opts = AegonSessionOpts {
            speculative_mode: AegonSpeculativeMode::On as u32,
            ..base_opts
        };
        let mut base_s: *mut AegonSession = std::ptr::null_mut();
        let mut spec_s: *mut AegonSession = std::ptr::null_mut();
        assert_eq!(
            unsafe { aegon_session_create(model, &base_opts, &mut base_s) },
            AegonStatus::Ok,
            "[{label}] base create failed: {}",
            last_err()
        );
        assert_eq!(
            unsafe { aegon_session_create(model, &spec_opts, &mut spec_s) },
            AegonStatus::Ok,
            "[{label}] spec create failed: {}",
            last_err()
        );
        if let Some(d) = draft {
            let c_d = CString::new(d.to_string_lossy().as_ref()).unwrap();
            assert_eq!(
                unsafe { aegon_session_set_draft_model(spec_s, c_d.as_ptr()) },
                AegonStatus::Ok,
                "[{label}] set_draft_model failed: {}",
                last_err()
            );
        }
        (base_s, spec_s)
    };

    let (base_g, spec_g) = make_pair(96, 0.0, 42, Some(dflash_a));
    unsafe {
        session_set_spec_test_hooks(
            spec_g,
            Some(SpecTestHooks {
                forced_k_pattern: vec![3, 1, 7, 2, 0, 4],
                disable_ngram: true,
                corrupt_pos_pattern: vec![None, Some(0), Some(2), None, None, Some(1)],
            }),
        );
    }

    let p1 = [2i32, 3, 4, 5, 6, 7, 8, 9];
    let p2 = [10i32, 11, 12, 13, 14];
    let p3 = [15i32, 16, 17, 18];
    let (b1, sb1) = run_steps_with_prefill(base_g, &p1, 16);
    let (s1, ss1) = run_steps_with_prefill(spec_g, &p1, 16);
    assert_eq!(sb1, AegonStatus::Ok);
    assert_eq!(ss1, AegonStatus::Ok);
    assert_eq!(s1, b1, "[{label}] Turn 1 mismatch");

    let (b2, sb2) = run_steps_with_prefill(base_g, &p2, 12);
    let (s2, ss2) = run_steps_with_prefill(spec_g, &p2, 12);
    assert_eq!(sb2, AegonStatus::Ok);
    assert_eq!(ss2, AegonStatus::Ok);
    assert_eq!(s2, b2, "[{label}] Turn 2 mismatch");

    let (b3, sb3) = run_steps_with_prefill(base_g, &p3, 10);
    let (s3, ss3) = run_steps_with_prefill(spec_g, &p3, 10);
    assert_eq!(sb3, AegonStatus::Ok);
    assert_eq!(ss3, AegonStatus::Ok);
    assert_eq!(s3, b3, "[{label}] Turn 3 mismatch");

    let st_g = get_spec_stats(spec_g);
    if expect_spec_rounds {
        assert!(st_g.mtp_rounds > 0, "[{label}] expected mtp_rounds > 0, got {st_g:?}");
    }

    unsafe {
        aegon_session_reset(base_g);
        aegon_session_reset(spec_g);
    }
    let (b1_r, _) = run_steps_with_prefill(base_g, &p1, 14);
    let (s1_r, _) = run_steps_with_prefill(spec_g, &p1, 14);
    assert_eq!(s1_r, b1_r, "[{label}] post-reset mismatch");
    assert_eq!(s1_r, b1[..14], "[{label}] post-reset not deterministic");

    let c_b = CString::new(dflash_b.to_string_lossy().as_ref()).unwrap();
    assert_eq!(
        unsafe { aegon_session_set_draft_model(spec_g, c_b.as_ptr()) },
        AegonStatus::ErrInvalidArg,
        "[{label}] attaching new drafter at pos>0 must return ErrInvalidArg"
    );
    assert_eq!(
        unsafe { aegon_session_set_draft_model(spec_g, std::ptr::null()) },
        AegonStatus::Ok
    );
    let (b_after_detach, _) = run_steps_with_prefill(base_g, &p2, 6);
    let (s_after_detach, _) = run_steps_with_prefill(spec_g, &p2, 6);
    assert_eq!(s_after_detach, b_after_detach, "[{label}] mid-session detach mismatch");

    unsafe {
        aegon_session_reset(base_g);
        aegon_session_reset(spec_g);
    }
    assert_eq!(
        unsafe { aegon_session_set_draft_model(spec_g, c_b.as_ptr()) },
        AegonStatus::Ok,
        "[{label}] swap to second DFlash drafter failed: {}",
        last_err()
    );
    let (b_sw, _) = run_steps_with_prefill(base_g, &p1, 12);
    let (s_sw, _) = run_steps_with_prefill(spec_g, &p1, 12);
    assert_eq!(s_sw, b_sw, "[{label}] swapped drafter mismatch");

    unsafe {
        aegon_session_destroy(base_g);
        aegon_session_destroy(spec_g);
    }

    let (base_samp, spec_samp) = make_pair(96, 0.7, 1337, Some(dflash_a));
    unsafe {
        session_set_spec_test_hooks(
            spec_samp,
            Some(SpecTestHooks {
                forced_k_pattern: vec![3, 2, 1, 0, 3],
                disable_ngram: false,
                corrupt_pos_pattern: vec![None, Some(0), Some(1), None, Some(2)],
            }),
        );
    }
    let (bs1, _) = run_steps_with_prefill(base_samp, &p1, 14);
    let (ss1, _) = run_steps_with_prefill(spec_samp, &p1, 14);
    assert_eq!(ss1, bs1, "[{label}] sampled temp=0.7 Turn 1 mismatch");
    let (bs2, _) = run_steps_with_prefill(base_samp, &p2, 10);
    let (ss2, _) = run_steps_with_prefill(spec_samp, &p2, 10);
    assert_eq!(ss2, bs2, "[{label}] sampled temp=0.7 Turn 2 mismatch");
    unsafe {
        aegon_session_destroy(base_samp);
        aegon_session_destroy(spec_samp);
    }

    let (base_ng, spec_ng) = make_pair(96, 0.0, 42, Some(dflash_a));
    let mut rep_prompt = Vec::new();
    for _ in 0..4 {
        rep_prompt.extend_from_slice(&[5i32, 6, 7, 8, 9, 10]);
    }
    let (bng, _) = run_steps_with_prefill(base_ng, &rep_prompt, 24);
    let (sng, _) = run_steps_with_prefill(spec_ng, &rep_prompt, 24);
    assert_eq!(sng, bng, "[{label}] ngram+DFlash mismatch");
    unsafe {
        aegon_session_destroy(base_ng);
        aegon_session_destroy(spec_ng);
    }

    let (base_cf, spec_cf) = make_pair(16, 0.0, 42, Some(dflash_a));
    unsafe {
        session_set_spec_test_hooks(
            spec_cf,
            Some(SpecTestHooks {
                forced_k_pattern: vec![3, 3, 3],
                disable_ngram: true,
                corrupt_pos_pattern: Vec::new(),
            }),
        );
    }
    let too_long = [2i32; 20];
    assert_eq!(
        unsafe { aegon_prefill(spec_cf, too_long.as_ptr(), too_long.len()) },
        AegonStatus::ErrContextFull,
        "[{label}] oversized prefill should return ErrContextFull"
    );
    assert_eq!(unsafe { session_pos(spec_cf) }, 0);
    let p_cf = [2i32, 3, 4, 5, 6, 7, 8, 9];
    assert_eq!(unsafe { aegon_prefill(base_cf, p_cf.as_ptr(), p_cf.len()) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_prefill(spec_cf, p_cf.as_ptr(), p_cf.len()) }, AegonStatus::Ok);
    let mut b_cf_toks = Vec::new();
    let mut s_cf_toks = Vec::new();
    let mut s_st = AegonStatus::Ok;
    for _ in 0..16 {
        let mut tb = -1i32;
        let mut ts = -1i32;
        let b_st = unsafe { aegon_decode_step(base_cf, &mut tb) };
        s_st = unsafe { aegon_decode_step(spec_cf, &mut ts) };
        assert_eq!(s_st, b_st, "[{label}] context-full status mismatch");
        if b_st != AegonStatus::Ok {
            break;
        }
        b_cf_toks.push(tb);
        s_cf_toks.push(ts);
    }
    assert_eq!(s_st, AegonStatus::ErrContextFull, "[{label}] expected ErrContextFull at max_ctx");
    assert_eq!(s_cf_toks, b_cf_toks, "[{label}] tokens before context-full mismatch");
    unsafe {
        aegon_session_destroy(base_cf);
        aegon_session_destroy(spec_cf);
    }

    let (base_eos, spec_eos) = make_pair(64, 0.0, 42, Some(dflash_a));
    let mut eos_prompt = vec![eos_id, 2, 3, 4, 5];
    let (be, _) = run_steps_with_prefill(base_eos, &eos_prompt, 8);
    let (se, _) = run_steps_with_prefill(spec_eos, &eos_prompt, 8);
    assert_eq!(se, be, "[{label}] EOS prompt mismatch");
    eos_prompt.clear();
    unsafe {
        aegon_session_destroy(base_eos);
        aegon_session_destroy(spec_eos);
        aegon_model_free(model);
        aegon_engine_destroy(engine);
    }
}

#[test]
fn synthetic_dflash_abi_dense_cpu() {
    let model_path = tmp_path("dense_cpu.aegon");
    let eos_model_path = tmp_path("dense_cpu_eos.aegon");
    let dflash_a = tmp_path("dense_cpu_lfm3_dflash2");
    let dflash_b = tmp_path("dense_cpu_spec_v1");
    build_synthetic_dense_aegon(&model_path, 0, None);
    build_synthetic_dense_aegon(&eos_model_path, 0, Some(0));
    build_synthetic_dflash_dir(&dflash_a, SynthDFlashKind::Lfm3DFlash2, &[0, 2, 3], 4, 1e-5, 11);
    build_synthetic_dflash_dir(&dflash_b, SynthDFlashKind::SpeculatorsV1, &[1, 2, 3], 4, 1e-5, 22);

    run_synthetic_battery(
        "dense-cpu",
        AegonBackend::Cpu,
        &model_path,
        &dflash_a,
        &dflash_b,
        true,
        0,
    );

    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    let e_opts = AegonEngineOpts {
        backend: AegonBackend::Cpu,
        num_threads: 2,
        dsp_lib_dir: std::ptr::null(),
        vk_cache_path: std::ptr::null(),
        max_context_len: 64,
        speculative_mode: AegonSpeculativeMode::Default as u32,
    };
    assert_eq!(unsafe { aegon_engine_create(&e_opts, &mut engine) }, AegonStatus::Ok);
    let c_m = CString::new(eos_model_path.to_string_lossy().as_ref()).unwrap();
    let mut model: *mut AegonModel = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_model_load(engine, c_m.as_ptr(), &mut model) }, AegonStatus::Ok);
    let base_opts = AegonSessionOpts {
        max_context_len: 64,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        seed: 1,
        speculative_mode: AegonSpeculativeMode::Off as u32,
    };
    let spec_opts = AegonSessionOpts {
        speculative_mode: AegonSpeculativeMode::On as u32,
        ..base_opts
    };
    let mut base_s: *mut AegonSession = std::ptr::null_mut();
    let mut spec_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(model, &base_opts, &mut base_s) }, AegonStatus::Ok);
    assert_eq!(unsafe { aegon_session_create(model, &spec_opts, &mut spec_s) }, AegonStatus::Ok);
    let c_d = CString::new(dflash_a.to_string_lossy().as_ref()).unwrap();
    assert_eq!(unsafe { aegon_session_set_draft_model(spec_s, c_d.as_ptr()) }, AegonStatus::Ok);
    unsafe {
        session_set_spec_test_hooks(
            spec_s,
            Some(SpecTestHooks {
                forced_k_pattern: vec![4],
                disable_ngram: true,
                corrupt_pos_pattern: Vec::new(),
            }),
        );
    }
    let prompt = "t2t3t4t5";
    let mut base_toks: Vec<i32> = Vec::new();
    let mut spec_toks: Vec<i32> = Vec::new();
    unsafe extern "C" fn cap(tok: i32, _: *const c_char, _: usize, ud: *mut c_void) -> c_int {
        unsafe { (&mut *(ud as *mut Vec<i32>)).push(tok) };
        0
    }
    assert_eq!(
        unsafe {
            aegon_generate(
                base_s,
                prompt.as_ptr().cast(),
                prompt.len(),
                16,
                Some(cap),
                (&mut base_toks as *mut Vec<i32>).cast(),
            )
        },
        AegonStatus::Ok
    );
    assert_eq!(
        unsafe {
            aegon_generate(
                spec_s,
                prompt.as_ptr().cast(),
                prompt.len(),
                16,
                Some(cap),
                (&mut spec_toks as *mut Vec<i32>).cast(),
            )
        },
        AegonStatus::Ok
    );
    assert_eq!(spec_toks, base_toks, "EOS-inside-draft generate mismatch");
    unsafe {
        aegon_session_destroy(base_s);
        aegon_session_destroy(spec_s);
        aegon_model_free(model);
        aegon_engine_destroy(engine);
    }

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&eos_model_path);
    let _ = std::fs::remove_dir_all(&dflash_a);
    let _ = std::fs::remove_dir_all(&dflash_b);
}

#[test]
fn synthetic_dflash_abi_dense_vulkan() {
    let model_path = tmp_path("dense_vk.aegon");
    let dflash_a = tmp_path("dense_vk_lfm3_dflash2");
    let dflash_b = tmp_path("dense_vk_spec_v1");
    build_synthetic_dense_aegon(&model_path, 0, None);
    build_synthetic_dflash_dir(&dflash_a, SynthDFlashKind::Lfm3DFlash2, &[0, 2, 3], 4, 1e-5, 33);
    build_synthetic_dflash_dir(&dflash_b, SynthDFlashKind::SpeculatorsV1, &[1, 2, 3], 4, 1e-5, 44);

    run_synthetic_battery(
        "dense-vulkan",
        AegonBackend::Vulkan,
        &model_path,
        &dflash_a,
        &dflash_b,
        true,
        0,
    );

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_dir_all(&dflash_a);
    let _ = std::fs::remove_dir_all(&dflash_b);
}

#[test]
fn synthetic_dflash_abi_qwen4_moe_cpu() {
    let model_path = tmp_path("q4m_cpu.aegon");
    let dflash_a = tmp_path("q4m_cpu_radixark");
    let dflash_b = tmp_path("q4m_cpu_spec_v1");
    build_synthetic_qwen4_moe_aegon(&model_path, 1);
    build_synthetic_dflash_dir(&dflash_a, SynthDFlashKind::RadixArkDFlash2, &[0, 1], 2, 1e-6, 55);
    build_synthetic_dflash_dir(&dflash_b, SynthDFlashKind::SpeculatorsV1, &[0, 1], 2, 1e-6, 66);

    run_synthetic_battery(
        "qwen4-moe-cpu",
        AegonBackend::Cpu,
        &model_path,
        &dflash_a,
        &dflash_b,
        false,
        1,
    );

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_dir_all(&dflash_a);
    let _ = std::fs::remove_dir_all(&dflash_b);
}

#[test]
fn synthetic_dflash_abi_qwen4_moe_vulkan() {
    let model_path = tmp_path("q4m_vk.aegon");
    let dflash_a = tmp_path("q4m_vk_radixark");
    let dflash_b = tmp_path("q4m_vk_spec_v1");
    build_synthetic_qwen4_moe_aegon(&model_path, 1);
    build_synthetic_dflash_dir(&dflash_a, SynthDFlashKind::RadixArkDFlash2, &[0, 1], 2, 1e-6, 77);
    build_synthetic_dflash_dir(&dflash_b, SynthDFlashKind::SpeculatorsV1, &[0, 1], 2, 1e-6, 88);

    run_synthetic_battery(
        "qwen4-moe-vulkan",
        AegonBackend::Vulkan,
        &model_path,
        &dflash_a,
        &dflash_b,
        true,
        1,
    );

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_dir_all(&dflash_a);
    let _ = std::fs::remove_dir_all(&dflash_b);
}

struct SimRng(u64);
impl SimRng {
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (v as f64) / ((1u64 << 53) as f64)
    }
}

fn simulate_dflash_policy(
    target_ms: [f64; 8],
    draft_ms: [f64; 8],
    q_true: [f64; 7],
    tokens: usize,
    seed: u64,
) -> (f64, f64, [usize; 8], bool) {
    let mut pol = AdaptiveSpecPolicy::with_max_k_and_cost_model(MAX_DRAFT_K, DraftCostModel::FixedPass);
    let mut rng = SimRng(seed);
    let mut emitted = 0usize;
    let mut total_ms = 0.0f64;
    let mut hist = [0usize; 8];
    while emitted < tokens {
        let rem = tokens - emitted;
        let plan = pol.choose_draft_k(MAX_DRAFT_K.min(rem));
        if plan.k == 0 {
            pol.record_plain(target_ms[0]);
            total_ms += target_ms[0];
            emitted += 1;
            hist[0] += 1;
            continue;
        }
        let mut acc = 0usize;
        let mut confs = Vec::with_capacity(plan.k);
        let mut ok = true;
        for j in 0..plan.k {
            let pass = rng.next_f64() < q_true[j];
            confs.push(if pass {
                (q_true[j] + 0.12).min(0.96) as f32
            } else {
                (q_true[j] - 0.18).max(0.10) as f32
            });
            if ok && pass {
                acc += 1;
            } else {
                ok = false;
            }
        }
        let vk = pol.select_verify_k(plan, &confs);
        if vk == 0 {
            pol.record_draft_then_plain(plan.k, draft_ms[plan.k], target_ms[0]);
            total_ms += draft_ms[plan.k] + target_ms[0];
            emitted += 1;
            hist[0] += 1;
        } else {
            let a = acc.min(vk);
            let emit = (1 + a).min(rem);
            pol.record_mtp_verify(plan.k, draft_ms[plan.k], vk, target_ms[vk], a, &confs[..vk], false);
            total_ms += draft_ms[plan.k] + target_ms[vk];
            emitted += emit;
            hist[vk] += 1;
        }
    }
    let plain_ms = (emitted as f64) * target_ms[0];
    (plain_ms / total_ms, total_ms, hist, pol.is_paused())
}

#[test]
fn adaptive_policy_measured_lfm3_and_qwen4_timings() {
    let lfm3_target = [4.0, 4.4, 4.7, 4.9, 5.2, 5.5, 5.8, 6.1];
    let lfm3_draft = [0.0, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4];

    let (sp_lfm_code, _, hist_lfm_code, _) =
        simulate_dflash_policy(lfm3_target, lfm3_draft, [0.78, 0.72, 0.70, 0.68, 0.65, 0.65, 0.65], 256, 1001);
    assert!(
        sp_lfm_code > 1.35 && hist_lfm_code[5..].iter().sum::<usize>() > 0,
        "LFM3 code should climb to high k: speedup={sp_lfm_code:.2}x hist={hist_lfm_code:?}"
    );

    let q4_target = [31.5, 47.0, 63.0, 80.0, 98.0, 117.0, 136.0, 155.0];
    let q4_draft = [0.0, 1.6, 1.8, 2.0, 2.1, 2.2, 2.3, 2.5];

    let (sp_q4_code, _, hist_q4_code, paused_q4_code) =
        simulate_dflash_policy(q4_target, q4_draft, [0.84, 0.70, 0.60, 0.55, 0.50, 0.50, 0.50], 256, 2001);
    assert!(
        !paused_q4_code && sp_q4_code > 1.08 && (hist_q4_code[1] + hist_q4_code[2]) > hist_q4_code[3..].iter().sum::<usize>(),
        "Qwen4 code should settle on k=1..2: speedup={sp_q4_code:.2}x hist={hist_q4_code:?}"
    );

    let (sp_q4_prose, _, hist_q4_prose, paused_q4_prose) =
        simulate_dflash_policy(q4_target, q4_draft, [0.40, 0.35, 0.30, 0.25, 0.25, 0.25, 0.25], 256, 2002);
    assert!(
        paused_q4_prose && sp_q4_prose >= 0.94,
        "Qwen4 unprofitable prose should pause without large loss: speedup={sp_q4_prose:.2}x hist={hist_q4_prose:?}"
    );
}

fn tokenize_prompt(model: *const AegonModel, prompt: &str) -> Vec<i32> {
    let mut count = 0usize;
    assert_eq!(
        unsafe {
            aegon_tokenize(
                model,
                prompt.as_ptr().cast(),
                prompt.len(),
                0,
                std::ptr::null_mut(),
                0,
                &mut count,
            )
        },
        AegonStatus::Ok,
        "aegon_tokenize count failed: {}",
        last_err()
    );
    let mut buf = vec![0i32; count];
    assert_eq!(
        unsafe {
            aegon_tokenize(
                model,
                prompt.as_ptr().cast(),
                prompt.len(),
                0,
                buf.as_mut_ptr(),
                buf.len(),
                &mut count,
            )
        },
        AegonStatus::Ok,
        "aegon_tokenize failed: {}",
        last_err()
    );
    buf.truncate(count);
    buf
}

const PROMPT_FOLLOWUP_1: &str = "Summarize your explanation in three short bullet points.";

#[cfg(unix)]
unsafe extern "C" {
    fn dup(fd: c_int) -> c_int;
    fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
    fn close(fd: c_int) -> c_int;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchArmMode {
    Both,
    PlainOnly,
    DraftOnly,
    NgramOnly,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DrafterKindMode {
    DFlash,
    DSpark,
}

#[derive(Clone, Copy, Default)]
struct ThermalSnap {
    batt_c: Option<f64>,
    skin_c: Option<f64>,
    gpu_c: Option<f64>,
    max_c: Option<f64>,
}

#[derive(Clone, Copy, Default)]
struct DspMemEstimate {
    drafter_file_mib: Option<f64>,
    target_planned_mib: Option<f64>,
    drafter_dsp_va_mib: Option<f64>,
    drafter_weight_mib: Option<f64>,
    drafter_kv_mib: Option<f64>,
    drafter_host_sel_mib: Option<f64>,
    target_gpu_planned_mib: Option<f64>,
    drafter_gpu_weight_mib: Option<f64>,
    drafter_gpu_kv_mib: Option<f64>,
}

#[derive(Clone, Default)]
struct HexagonProfileParse {
    cpu_fallback: bool,
    dspark_hex_seen: bool,
    draft_rounds: u64,
    draft_wall_ms: f64,
    draft_dsp_ms: f64,
    proj_ms: f64,
    attn_ms: f64,
    mlp_ms: f64,
    head_ms: f64,
    sel_ms: f64,
    sub_conv_ms: f64,
    sub_kp_ms: f64,
    sub_nr_ms: f64,
    sub_act_ms: f64,
    sub_gu_ms: f64,
    sub_dn_ms: f64,
    sub_topk_ms: f64,
    last_path: Option<String>,
    last_opt: Option<String>,
    ingest_calls: u64,
    ingest_toks: u64,
    ingest_wall_ms: f64,
    ingest_dsp_ms: f64,
    ingest_fc_ms: f64,
    ingest_kv_ms: f64,
    hmx_ran: u64,
    hmx_fb: u64,
    prefill_hmx_ran: u64,
    prefill_hmx_fb: u64,
}

struct StderrCapture {
    #[cfg(unix)]
    saved_fd: c_int,
    path: PathBuf,
    restored: bool,
}

static STDERR_CAP_SEQ: AtomicU64 = AtomicU64::new(0);

impl StderrCapture {
    fn start() -> Self {
        let base_dir = std::env::var("AEGON_DFLASH_TMP_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir());
        let seq = STDERR_CAP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = base_dir.join(format!("aegon_dflash_stderr_{}_{seq}.log", std::process::id()));
        #[cfg(unix)]
        {
            let _ = std::io::stderr().flush();
            let file = File::create(&path).expect("create stderr capture file");
            // SAFETY: fd 2 is standard stderr; saved_fd is closed in restore_fd/Drop.
            let saved_fd = unsafe { dup(2) };
            assert!(saved_fd >= 0, "dup(2) failed");
            // SAFETY: redirects stderr fd 2 to the capture file while active.
            let rc = unsafe { dup2(file.as_raw_fd(), 2) };
            assert!(rc >= 0, "dup2 stderr failed");
            drop(file);
            Self {
                saved_fd,
                path,
                restored: false,
            }
        }
        #[cfg(not(unix))]
        {
            Self {
                path,
                restored: true,
            }
        }
    }

    fn restore_fd(&mut self) {
        if self.restored {
            return;
        }
        self.restored = true;
        #[cfg(unix)]
        {
            let _ = std::io::stderr().flush();
            // SAFETY: restores the original stderr fd duplicated in start().
            unsafe {
                dup2(self.saved_fd, 2);
                close(self.saved_fd);
            }
        }
    }

    fn finish(mut self) -> String {
        self.restore_fd();
        let text = std::fs::read_to_string(&self.path).unwrap_or_default();
        let _ = std::fs::remove_file(&self.path);
        text
    }
}

impl Drop for StderrCapture {
    fn drop(&mut self) {
        self.restore_fd();
        let _ = std::fs::remove_file(&self.path);
    }
}

fn parse_after_f64(line: &str, key: &str) -> Option<f64> {
    let rest = line.split(key).nth(1)?;
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

fn parse_after_u64(line: &str, key: &str) -> Option<u64> {
    let rest = line.split(key).nth(1)?;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse::<u64>().ok()
}

fn parse_hexagon_profile(stderr_text: &str) -> HexagonProfileParse {
    let mut out = HexagonProfileParse::default();
    for line in stderr_text.lines() {
        if line.contains("falling back to CPU") {
            out.cpu_fallback = true;
        }
        if line.contains("[dspark-hex]") {
            out.dspark_hex_seen = true;
        }
        if line.contains("[dflash-hex] draft ") {
            out.draft_rounds += 1;
            out.draft_wall_ms += parse_after_f64(line, "wall=").unwrap_or(0.0);
            out.draft_dsp_ms += parse_after_f64(line, "dsp=").unwrap_or(0.0);
            out.proj_ms += parse_after_f64(line, "proj=").unwrap_or(0.0);
            out.attn_ms += parse_after_f64(line, "attn=").unwrap_or(0.0);
            out.mlp_ms += parse_after_f64(line, "mlp=").unwrap_or(0.0);
            out.head_ms += parse_after_f64(line, "head=").unwrap_or(0.0);
            out.sel_ms += parse_after_f64(line, "sel=").unwrap_or(0.0);
            out.sub_conv_ms += parse_after_f64(line, "conv=").unwrap_or(0.0);
            out.sub_kp_ms += parse_after_f64(line, "kp=").unwrap_or(0.0);
            out.sub_nr_ms += parse_after_f64(line, "nr=").unwrap_or(0.0);
            out.sub_act_ms += parse_after_f64(line, "act=").unwrap_or(0.0);
            out.sub_gu_ms += parse_after_f64(line, "gu=").unwrap_or(0.0);
            out.sub_dn_ms += parse_after_f64(line, "dn=").unwrap_or(0.0);
            out.sub_topk_ms += parse_after_f64(line, "topk=").unwrap_or(0.0);
            if let Some(rest) = line.split("path=[").nth(1)
                && let Some(end) = rest.find(']')
            {
                out.last_path = Some(rest[..end].to_string());
            }
            if let Some(rest) = line.split("opt=").nth(1) {
                let end = rest.find(' ').unwrap_or(rest.len());
                if end > 0 {
                    out.last_opt = Some(rest[..end].to_string());
                }
            }
            out.hmx_ran += parse_after_u64(line, "hmx=").unwrap_or(0);
            out.hmx_fb += parse_after_u64(line, "/fb=").unwrap_or(0);
        } else if line.contains("[dflash-hex] ingest ") {
            out.ingest_calls += 1;
            out.ingest_toks += parse_after_u64(line, "ingest n=").unwrap_or(0);
            out.ingest_wall_ms += parse_after_f64(line, "wall=").unwrap_or(0.0);
            out.ingest_dsp_ms += parse_after_f64(line, "dsp=").unwrap_or(0.0);
            out.ingest_fc_ms += parse_after_f64(line, "fc=").unwrap_or(0.0);
            out.ingest_kv_ms += parse_after_f64(line, "kv=").unwrap_or(0.0);
            out.hmx_ran += parse_after_u64(line, "hmx=").unwrap_or(0);
            out.hmx_fb += parse_after_u64(line, "/fb=").unwrap_or(0);
        } else if line.contains("[qwen35-prefill ") && line.contains("hmx: ran=") {
            out.prefill_hmx_ran += parse_after_u64(line, "hmx: ran=").unwrap_or(0);
            out.prefill_hmx_fb += parse_after_u64(line, "fallback=").unwrap_or(0);
        }
    }
    out
}

fn read_thermal_snap(thermal_root: &Path) -> ThermalSnap {
    let mut snap = ThermalSnap::default();
    let Ok(entries) = std::fs::read_dir(thermal_root) else {
        return snap;
    };
    for ent in entries.flatten() {
        let name = ent.file_name();
        if !name.to_string_lossy().starts_with("thermal_zone") {
            continue;
        }
        let dir = ent.path();
        let Ok(raw_t) = std::fs::read_to_string(dir.join("temp")) else {
            continue;
        };
        let Ok(mc) = raw_t.trim().parse::<i64>() else {
            continue;
        };
        if !(0..150_000).contains(&mc) {
            continue;
        }
        let deg = (mc as f64) / 1000.0;
        let ztype = std::fs::read_to_string(dir.join("type"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        snap.max_c = Some(snap.max_c.map_or(deg, |m| m.max(deg)));
        if (ztype == "battery" || ztype.starts_with("batt")) && snap.batt_c.is_none() {
            snap.batt_c = Some(deg);
        } else if (ztype.contains("skin")
            || ztype.contains("quiet-therm")
            || ztype.contains("xo-therm")
            || ztype.contains("sys-therm"))
            && snap.skin_c.is_none()
        {
            snap.skin_c = Some(deg);
        } else if ztype.contains("gpu") {
            snap.gpu_c = Some(snap.gpu_c.map_or(deg, |g| g.max(deg)));
        }
    }
    snap
}

fn read_gpu_clock_mhz(override_file: Option<&Path>) -> Option<f64> {
    let parse_clk = |path: &Path| -> Option<f64> {
        let raw = std::fs::read_to_string(path).ok()?;
        let val = raw.trim().parse::<f64>().ok()?;
        if !val.is_finite() || val <= 0.0 {
            return None;
        }
        if val > 100_000.0 {
            Some(val / 1e6)
        } else if val > 10_000.0 {
            Some(val / 1e3)
        } else {
            Some(val)
        }
    };
    if let Some(p) = override_file {
        return parse_clk(p);
    }
    for cand in [
        "/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq",
        "/sys/class/kgsl/kgsl-3d0/gpuclk",
        "/sys/class/kgsl/kgsl-3d0/clock_mhz",
    ] {
        if let Some(mhz) = parse_clk(Path::new(cand)) {
            return Some(mhz);
        }
    }
    None
}

fn cooldown_between_arms(thermal_root: &Path, min_s: u64, max_s: u64, target_mc: i64) -> u64 {
    if min_s == 0 && max_s == 0 {
        return 0;
    }
    if min_s > 0 {
        std::thread::sleep(Duration::from_secs(min_s));
    }
    let mut waited = min_s;
    let target_c = (target_mc as f64) / 1000.0;
    while waited < max_s {
        let snap = read_thermal_snap(thermal_root);
        if snap.batt_c.is_none_or(|b| b <= target_c) {
            break;
        }
        let step = 5u64.min(max_s - waited);
        std::thread::sleep(Duration::from_secs(step));
        waited += step;
    }
    waited
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn fmt_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.3}"),
        _ => "null".to_string(),
    }
}

fn fmt_usize_arr(arr: &[usize]) -> String {
    let inner: Vec<String> = arr.iter().map(|x| x.to_string()).collect();
    format!("[{}]", inner.join(","))
}

fn emit_jsonl(jsonl_path: Option<&Path>, line: &str) {
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(stdout, "AEGON_JSONL:{line}");
    let _ = stdout.flush();
    if let Some(p) = jsonl_path
        && let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p)
    {
        let _ = writeln!(f, "{line}");
        let _ = f.flush();
    }
}

fn backend_name(b: AegonBackend) -> &'static str {
    match b {
        AegonBackend::Cpu => "cpu",
        AegonBackend::Vulkan => "vulkan",
        AegonBackend::Hexagon => "hexagon",
        AegonBackend::Auto => "auto",
    }
}

fn expected_mtp_device_for_backend(b: AegonBackend) -> &'static str {
    match b {
        AegonBackend::Hexagon => "npu",
        AegonBackend::Vulkan => "gpu",
        AegonBackend::Cpu | AegonBackend::Auto => "cpu",
    }
}

fn parse_backend_env(default_backend: AegonBackend) -> AegonBackend {
    match std::env::var("AEGON_DFLASH_BACKEND")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("cpu") => AegonBackend::Cpu,
        Some("vulkan") | Some("gpu") => AegonBackend::Vulkan,
        Some("hexagon") | Some("dsp") | Some("npu") => AegonBackend::Hexagon,
        None | Some("") => default_backend,
        Some(other) => panic!("unsupported AEGON_DFLASH_BACKEND='{other}' (expected cpu, vulkan, or hexagon)"),
    }
}

fn parse_arm_mode_env() -> BenchArmMode {
    match std::env::var("AEGON_DFLASH_ARM")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("plain") => BenchArmMode::PlainOnly,
        Some("draft") | Some("spec") => BenchArmMode::DraftOnly,
        Some("ngram") => BenchArmMode::NgramOnly,
        None | Some("") | Some("both") => BenchArmMode::Both,
        Some(other) => {
            panic!("unsupported AEGON_DFLASH_ARM='{other}' (expected both, plain, draft, or ngram)")
        }
    }
}

fn parse_drafter_kind_env() -> DrafterKindMode {
    match std::env::var("AEGON_DFLASH_DRAFTER_KIND")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("dspark") => DrafterKindMode::DSpark,
        None | Some("") | Some("dflash") => DrafterKindMode::DFlash,
        Some(other) => {
            panic!("unsupported AEGON_DFLASH_DRAFTER_KIND='{other}' (expected dflash or dspark)")
        }
    }
}

fn compute_dsp_mem_estimate(
    backend: AegonBackend,
    model_path: &str,
    draft_dir: &str,
    max_ctx: u32,
) -> DspMemEstimate {
    let mut est = DspMemEstimate::default();
    let loader_opt = DFlashLoader::open(draft_dir).ok();
    if let Some(ref loader) = loader_opt {
        est.drafter_file_mib = Some((loader.disk_bytes() as f64) / (1024.0 * 1024.0));
    }
    if backend == AegonBackend::Hexagon {
        if let Ok(ws) = WeightSource::open(Path::new(model_path))
            && let Ok(rep) = planned_qwen35_hexagon_budget_report(&ws, max_ctx as usize)
        {
            est.target_planned_mib = Some((rep.total_planned_bytes as f64) / (1024.0 * 1024.0));
        }
        if let Some(ref loader) = loader_opt {
            let dsp_cfg = DFlashHexagonConfig::default();
            let has_own = loader.has_draft_lm_head();
            let has_d2t = loader.draft_to_target().is_some() && !has_own;
            if let Ok(mem) = estimate_dflash_dsp_memory(
                loader.cfg(),
                has_own,
                has_d2t,
                dsp_cfg.kv_window_override,
                dsp_cfg.kv_q8,
            ) {
                est.drafter_dsp_va_mib = Some((mem.total_dsp_va_bytes as f64) / (1024.0 * 1024.0));
                est.drafter_weight_mib = Some((mem.weight_slab_bytes as f64) / (1024.0 * 1024.0));
                est.drafter_kv_mib = Some((mem.kv_buf_bytes as f64) / (1024.0 * 1024.0));
                est.drafter_host_sel_mib = Some((mem.host_selector_bytes as f64) / (1024.0 * 1024.0));
            }
        }
    } else if backend == AegonBackend::Vulkan {
        if let Ok(ws) = WeightSource::open(Path::new(model_path))
            && let Ok(bytes) = planned_qwen35_vulkan_bytes(&ws, max_ctx as usize)
        {
            est.target_gpu_planned_mib = Some((bytes as f64) / (1024.0 * 1024.0));
        }
        if let Some(ref loader) = loader_opt {
            let cfg = loader.cfg();
            let gpu_fmt = DFlashGpuQuant::from_env_or(DFlashVulkanDrafter::RECOMMENDED_QUANT);
            let mat_b = |r: usize, c: usize| -> usize {
                match gpu_fmt {
                    DFlashGpuQuant::Q4G32 | DFlashGpuQuant::Q4G32Mse => q4_g32_total_bytes(r, c),
                    DFlashGpuQuant::Q8G32 => q8_g32_total_bytes(r, c),
                }
            };
            let hs = cfg.hidden_size;
            let q_dim = cfg.num_attention_heads * cfg.head_dim;
            let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            let inter = cfg.intermediate_size;
            let mut w_bytes = mat_b(hs, cfg.aux_dim()) + 3 * hs * 4;
            if let Some(sel) = cfg.selector {
                w_bytes += mat_b(sel.rank, hs);
                est.drafter_host_sel_mib = Some(
                    ((q8_g32_total_bytes(cfg.vocab_size, sel.rank)
                        + q8_g32_total_bytes(cfg.draft_vocab_size, sel.rank)) as f64)
                        / (1024.0 * 1024.0),
                );
            }
            if loader.has_draft_lm_head() {
                w_bytes += mat_b(cfg.draft_vocab_size, hs);
            }
            if loader.draft_to_target().is_some() {
                w_bytes += cfg.draft_vocab_size * 4;
            }
            for _ in 0..cfg.num_hidden_layers {
                w_bytes += mat_b(q_dim, hs)
                    + mat_b(kv_dim, hs)
                    + mat_b(kv_dim, hs)
                    + mat_b(hs, q_dim)
                    + mat_b(inter, hs)
                    + mat_b(inter, hs)
                    + mat_b(hs, inter)
                    + (2 * hs + 2 * cfg.head_dim) * 4;
                if cfg.conv.is_some() {
                    let cr = cfg.conv_proj_rows();
                    w_bytes += 2 * mat_b(cr, hs) + 2 * 4 * hs * 4;
                }
            }
            let ctx = max_ctx as usize;
            let cap = match cfg.sliding_window {
                Some(w) if ctx > w + 256 && ctx > 2048 => w + 256 + cfg.block_size,
                _ => ctx + cfg.block_size,
            };
            let kv_bytes =
                cfg.num_hidden_layers * 2 * (cap * (kv_dim / 4) + cap * (kv_dim / 64)) * 4;
            est.drafter_gpu_weight_mib = Some((w_bytes as f64) / (1024.0 * 1024.0));
            est.drafter_gpu_kv_mib = Some((kv_bytes as f64) / (1024.0 * 1024.0));
        }
    }
    est
}

struct PlainRunOutcome {
    toks: Vec<i32>,
    decode_ms: f64,
    wall_ms: f64,
    prefill_ms: f64,
    prefill_tok: u32,
    stats: AegonStats,
    hwm_mib: f64,
    rss_mib: f64,
    th_pre: ThermalSnap,
    th_post: ThermalSnap,
    gpu_pre_mhz: Option<f64>,
    gpu_post_mhz: Option<f64>,
    prof: HexagonProfileParse,
}

struct DraftRunOutcome {
    toks: Vec<i32>,
    decode_ms: f64,
    wall_ms: f64,
    prefill_ms: f64,
    prefill_tok: u32,
    stats: AegonStats,
    spec: AegonSpecStats,
    mtp_k_hist: [usize; MAX_DRAFT_K + 1],
    ng_k_hist: [usize; MAX_DRAFT_K + 1],
    hwm_mib: f64,
    rss_mib: f64,
    th_pre: ThermalSnap,
    th_post: ThermalSnap,
    gpu_pre_mhz: Option<f64>,
    gpu_post_mhz: Option<f64>,
    prof: HexagonProfileParse,
}

fn empty_stats() -> AegonStats {
    AegonStats {
        active_backend: AegonBackend::Auto,
        prefill_tokens: 0,
        prefill_ms: 0.0,
        decode_tokens: 0,
        decode_ms: 0.0,
        vtcm_bytes: 0,
    }
}

fn current_rss_hwm_mib() -> (f64, f64) {
    let mem = read_proc_self_memory_kib();
    let hwm = mem
        .and_then(|m| m.vm_hwm_kib)
        .map(|k| k as f64 / 1024.0)
        .unwrap_or(0.0);
    let rss = mem
        .and_then(|m| m.vm_rss_kib)
        .map(|k| k as f64 / 1024.0)
        .unwrap_or(0.0);
    (hwm, rss)
}

fn run_plain_category(
    s: *mut AegonSession,
    prompt_ids: &[i32],
    max_new: usize,
    expected_backend: AegonBackend,
    thermal_root: &Path,
    gpu_clk_file: Option<&Path>,
    label: &str,
    cat: &str,
) -> PlainRunOutcome {
    let th_pre = read_thermal_snap(thermal_root);
    let gpu_pre_mhz = read_gpu_clock_mhz(gpu_clk_file);
    let cap = (expected_backend == AegonBackend::Hexagon).then(StderrCapture::start);
    unsafe { aegon_session_reset(s) };
    assert_eq!(
        unsafe { aegon_prefill(s, prompt_ids.as_ptr(), prompt_ids.len()) },
        AegonStatus::Ok,
        "[{label}/{cat}] plain prefill failed: {}",
        last_err()
    );
    let t0 = Instant::now();
    let mut toks = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        let mut tok = -1i32;
        let rc = unsafe { aegon_decode_step(s, &mut tok) };
        assert_eq!(rc, AegonStatus::Ok, "[{label}/{cat}] plain decode failed: {}", last_err());
        toks.push(tok);
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut stats = empty_stats();
    unsafe { aegon_session_get_stats(s, &mut stats) };
    let captured = cap.map(StderrCapture::finish).unwrap_or_default();
    let prof = parse_hexagon_profile(&captured);
    let th_post = read_thermal_snap(thermal_root);
    let gpu_post_mhz = read_gpu_clock_mhz(gpu_clk_file);
    let (hwm_mib, rss_mib) = current_rss_hwm_mib();
    assert_eq!(
        stats.active_backend, expected_backend,
        "[{label}/{cat}] plain backend mismatch: got {:?}, expected {:?}",
        stats.active_backend, expected_backend
    );
    if expected_backend == AegonBackend::Hexagon {
        assert_eq!(
            prof.prefill_hmx_fb, 0,
            "[{label}/{cat}] plain Hexagon prefill HMX fallback={} > 0\n{captured}",
            prof.prefill_hmx_fb
        );
    }
    PlainRunOutcome {
        toks,
        decode_ms: stats.decode_ms,
        wall_ms,
        prefill_ms: stats.prefill_ms,
        prefill_tok: stats.prefill_tokens,
        stats,
        hwm_mib,
        rss_mib,
        th_pre,
        th_post,
        gpu_pre_mhz,
        gpu_post_mhz,
        prof,
    }
}

fn run_ngram_category(
    s: *mut AegonSession,
    prompt_ids: &[i32],
    max_new: usize,
    expected_backend: AegonBackend,
    thermal_root: &Path,
    gpu_clk_file: Option<&Path>,
    label: &str,
    cat: &str,
) -> DraftRunOutcome {
    let th_pre = read_thermal_snap(thermal_root);
    let gpu_pre_mhz = read_gpu_clock_mhz(gpu_clk_file);
    let cap = (expected_backend == AegonBackend::Hexagon).then(StderrCapture::start);
    unsafe { aegon_session_reset(s) };
    assert_eq!(
        unsafe { aegon_prefill(s, prompt_ids.as_ptr(), prompt_ids.len()) },
        AegonStatus::Ok,
        "[{label}/{cat}] ngram prefill failed: {}",
        last_err()
    );
    let mut prev_sp = get_spec_stats(s);
    let mut mtp_k_hist = [0usize; MAX_DRAFT_K + 1];
    let mut ng_k_hist = [0usize; MAX_DRAFT_K + 1];
    let t0 = Instant::now();
    let mut toks = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        let mut tok = -1i32;
        let rc = unsafe { aegon_decode_step(s, &mut tok) };
        assert_eq!(rc, AegonStatus::Ok, "[{label}/{cat}] ngram decode failed: {}", last_err());
        toks.push(tok);
        let cur_sp = get_spec_stats(s);
        if cur_sp.ngram_rounds > prev_sp.ngram_rounds {
            let dk = (cur_sp.ngram_drafted - prev_sp.ngram_drafted) as usize;
            ng_k_hist[dk.min(MAX_DRAFT_K)] += 1;
        } else if cur_sp.plain_steps > prev_sp.plain_steps {
            mtp_k_hist[0] += 1;
        }
        prev_sp = cur_sp;
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut stats = empty_stats();
    unsafe { aegon_session_get_stats(s, &mut stats) };
    let spec = get_spec_stats(s);
    let captured = cap.map(StderrCapture::finish).unwrap_or_default();
    let prof = parse_hexagon_profile(&captured);
    let th_post = read_thermal_snap(thermal_root);
    let gpu_post_mhz = read_gpu_clock_mhz(gpu_clk_file);
    let (hwm_mib, rss_mib) = current_rss_hwm_mib();
    assert_eq!(
        stats.active_backend, expected_backend,
        "[{label}/{cat}] ngram backend mismatch: got {:?}, expected {:?}",
        stats.active_backend, expected_backend
    );
    assert_eq!(
        spec.mtp_rounds, 0,
        "[{label}/{cat}] ngram-only arm must have mtp_rounds == 0 (got {})",
        spec.mtp_rounds
    );
    if expected_backend == AegonBackend::Hexagon {
        assert_eq!(
            prof.prefill_hmx_fb, 0,
            "[{label}/{cat}] ngram Hexagon prefill HMX fallback={} > 0\n{captured}",
            prof.prefill_hmx_fb
        );
    }
    DraftRunOutcome {
        toks,
        decode_ms: stats.decode_ms,
        wall_ms,
        prefill_ms: stats.prefill_ms,
        prefill_tok: stats.prefill_tokens,
        stats,
        spec,
        mtp_k_hist,
        ng_k_hist,
        hwm_mib,
        rss_mib,
        th_pre,
        th_post,
        gpu_pre_mhz,
        gpu_post_mhz,
        prof,
    }
}

fn run_draft_category(
    s: *mut AegonSession,
    prompt_ids: &[i32],
    max_new: usize,
    expected_backend: AegonBackend,
    drafter_kind: DrafterKindMode,
    thermal_root: &Path,
    gpu_clk_file: Option<&Path>,
    label: &str,
    cat: &str,
) -> DraftRunOutcome {
    let th_pre = read_thermal_snap(thermal_root);
    let gpu_pre_mhz = read_gpu_clock_mhz(gpu_clk_file);
    let cap = StderrCapture::start();
    unsafe { aegon_session_reset(s) };
    assert_eq!(
        unsafe { aegon_prefill(s, prompt_ids.as_ptr(), prompt_ids.len()) },
        AegonStatus::Ok,
        "[{label}/{cat}] draft prefill failed: {}",
        last_err()
    );
    let mut prev_sp = get_spec_stats(s);
    let mut mtp_k_hist = [0usize; MAX_DRAFT_K + 1];
    let mut ng_k_hist = [0usize; MAX_DRAFT_K + 1];
    let t0 = Instant::now();
    let mut toks = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        let mut tok = -1i32;
        let rc = unsafe { aegon_decode_step(s, &mut tok) };
        assert_eq!(rc, AegonStatus::Ok, "[{label}/{cat}] draft decode failed: {}", last_err());
        toks.push(tok);
        let cur_sp = get_spec_stats(s);
        if cur_sp.mtp_rounds > prev_sp.mtp_rounds {
            let dk = (cur_sp.mtp_drafted - prev_sp.mtp_drafted) as usize;
            mtp_k_hist[dk.min(MAX_DRAFT_K)] += 1;
        } else if cur_sp.ngram_rounds > prev_sp.ngram_rounds {
            let dk = (cur_sp.ngram_drafted - prev_sp.ngram_drafted) as usize;
            ng_k_hist[dk.min(MAX_DRAFT_K)] += 1;
        } else if cur_sp.plain_steps > prev_sp.plain_steps {
            mtp_k_hist[0] += 1;
        }
        prev_sp = cur_sp;
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut stats = empty_stats();
    unsafe { aegon_session_get_stats(s, &mut stats) };
    let spec = get_spec_stats(s);
    let captured = cap.finish();
    let prof = parse_hexagon_profile(&captured);
    let th_post = read_thermal_snap(thermal_root);
    let gpu_post_mhz = read_gpu_clock_mhz(gpu_clk_file);
    let (hwm_mib, rss_mib) = current_rss_hwm_mib();

    assert_eq!(
        stats.active_backend, expected_backend,
        "[{label}/{cat}] draft backend mismatch: got {:?}, expected {:?}",
        stats.active_backend, expected_backend
    );
    assert!(
        !prof.cpu_fallback,
        "[{label}/{cat}] drafter fell back to CPU instead of {:?}\n{captured}",
        expected_backend
    );
    if expected_backend == AegonBackend::Hexagon {
        assert_eq!(
            prof.hmx_fb, 0,
            "[{label}/{cat}] Hexagon drafter HMX fallback={} > 0\n{captured}",
            prof.hmx_fb
        );
        assert_eq!(
            prof.prefill_hmx_fb, 0,
            "[{label}/{cat}] Hexagon prefill HMX fallback={} > 0\n{captured}",
            prof.prefill_hmx_fb
        );
        if spec.mtp_rounds > 0 && drafter_kind == DrafterKindMode::DFlash {
            let dflash_hmx_off = matches!(
                std::env::var("AEGON_DFLASH_HMX")
                    .ok()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .as_deref(),
                Some("0") | Some("off") | Some("false")
            ) || matches!(
                std::env::var("AEGON_DFLASH_HMX_MIN_B")
                    .ok()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .as_deref(),
                Some("0") | Some("off") | Some("false")
            ) || std::env::var("AEGON_DFLASH_HMX_MIN_B")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .is_some_and(|v| v > 16);
            assert!(
                prof.draft_rounds > 0 && (dflash_hmx_off || prof.hmx_ran > 0),
                "[{label}/{cat}] Hexagon drafter did not emit expected [dflash-hex] events (draft_rounds={}, hmx_ran={}, dflash_hmx_off={dflash_hmx_off})\n{captured}",
                prof.draft_rounds,
                prof.hmx_ran
            );
        }
    }

    DraftRunOutcome {
        toks,
        decode_ms: stats.decode_ms,
        wall_ms,
        prefill_ms: stats.prefill_ms,
        prefill_tok: stats.prefill_tokens,
        stats,
        spec,
        mtp_k_hist,
        ng_k_hist,
        hwm_mib,
        rss_mib,
        th_pre,
        th_post,
        gpu_pre_mhz,
        gpu_post_mhz,
        prof,
    }
}

fn create_draft_session(
    model: *mut AegonModel,
    spec_opts: &AegonSessionOpts,
    draft_dir: &str,
    expected_backend: AegonBackend,
    label: &str,
) -> *mut AegonSession {
    let cap = StderrCapture::start();
    let mut spec_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_session_create(model, spec_opts, &mut spec_s) },
        AegonStatus::Ok,
        "[{label}] spec session create failed: {}",
        last_err()
    );
    let c_draft = CString::new(draft_dir).unwrap();
    let st = unsafe { aegon_session_set_draft_model(spec_s, c_draft.as_ptr()) };
    let captured = cap.finish();
    assert_eq!(
        st,
        AegonStatus::Ok,
        "[{label}] set_draft_model failed: {}\n{captured}",
        last_err()
    );
    let prof = parse_hexagon_profile(&captured);
    assert!(
        !prof.cpu_fallback,
        "[{label}] set_draft_model fell back to CPU instead of {:?}\n{captured}",
        expected_backend
    );
    if expected_backend == AegonBackend::Hexagon {
        assert_eq!(
            prof.hmx_fb, 0,
            "[{label}] set_draft_model warmup HMX fallback={} > 0\n{captured}",
            prof.hmx_fb
        );
    }
    spec_s
}

fn format_pair_jsonl(
    tag: &str,
    kind: &str,
    backend: AegonBackend,
    cat: &str,
    repeat: usize,
    order: &str,
    max_new: usize,
    plain: Option<&PlainRunOutcome>,
    ngram: Option<&DraftRunOutcome>,
    draft: Option<&DraftRunOutcome>,
    first_diff: Option<usize>,
    ngram_first_diff: Option<usize>,
    dsp_mem: &DspMemEstimate,
) -> String {
    let epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let plain_tok_s = plain.map(|p| (max_new as f64) / (p.decode_ms / 1e3).max(1e-6));
    let ngram_tok_s = ngram.map(|n| (max_new as f64) / (n.decode_ms / 1e3).max(1e-6));
    let draft_tok_s = draft.map(|d| (max_new as f64) / (d.decode_ms / 1e3).max(1e-6));
    let speedup = match (plain_tok_s, draft_tok_s) {
        (Some(p), Some(d)) if p > 0.0 => Some(d / p),
        _ => None,
    };
    let ngram_only_speedup = match (plain_tok_s, ngram_tok_s) {
        (Some(p), Some(n)) if p > 0.0 => Some(n / p),
        _ => None,
    };
    let drafter_over_ngram = match (ngram_tok_s, draft_tok_s) {
        (Some(n), Some(d)) if n > 0.0 => Some(d / n),
        _ => None,
    };
    let (tok_per_step, mtp_tok_r, sp_fields, k_hist_s, ng_hist_s, prof_fields) = match draft {
        Some(d) => {
            let sp = d.spec;
            let total_steps = sp.mtp_rounds + sp.ngram_rounds + sp.plain_steps;
            let tps = (max_new as f64) / (total_steps.max(1) as f64);
            let mtr = if sp.mtp_rounds > 0 {
                ((sp.mtp_rounds + sp.mtp_accepted) as f64) / (sp.mtp_rounds as f64)
            } else {
                0.0
            };
            let dr = d.prof.draft_rounds.max(1) as f64;
            let spec_rounds = sp.mtp_rounds + sp.ngram_rounds;
            let ver_per_r = if spec_rounds > 0 {
                sp.verify_ms / (spec_rounds as f64)
            } else {
                0.0
            };
            let sp_s = format!(
                "\"mtp_rounds\":{},\"mtp_accepted\":{},\"mtp_drafted\":{},\"ngram_rounds\":{},\"ngram_accepted\":{},\"ngram_drafted\":{},\"plain_steps\":{},\"draft_ms\":{:.3},\"verify_ms\":{:.3},\"verify_ms_per_round\":{:.3},\"plain_ms\":{:.3}",
                sp.mtp_rounds,
                sp.mtp_accepted,
                sp.mtp_drafted,
                sp.ngram_rounds,
                sp.ngram_accepted,
                sp.ngram_drafted,
                sp.plain_steps,
                sp.draft_ms,
                sp.verify_ms,
                ver_per_r,
                sp.plain_ms,
            );
            let path_json = d
                .prof
                .last_path
                .as_deref()
                .map(json_escape)
                .unwrap_or_else(|| "null".to_string());
            let opt_json = d
                .prof
                .last_opt
                .as_deref()
                .map(json_escape)
                .unwrap_or_else(|| "null".to_string());
            let pr_s = format!(
                "\"hex_draft_rounds\":{},\"hex_draft_wall_ms_per_r\":{:.3},\"hex_draft_dsp_ms_per_r\":{:.3},\"hex_proj_ms_per_r\":{:.3},\"hex_attn_ms_per_r\":{:.3},\"hex_mlp_ms_per_r\":{:.3},\"hex_head_ms_per_r\":{:.3},\"hex_sel_ms_per_r\":{:.3},\"hex_sub_conv_ms_per_r\":{:.3},\"hex_sub_kp_ms_per_r\":{:.3},\"hex_sub_nr_ms_per_r\":{:.3},\"hex_sub_act_ms_per_r\":{:.3},\"hex_sub_gu_ms_per_r\":{:.3},\"hex_sub_dn_ms_per_r\":{:.3},\"hex_sub_topk_ms_per_r\":{:.3},\"hex_path\":{path_json},\"hex_opt\":{opt_json},\"hex_ingest_calls\":{},\"hex_ingest_toks\":{},\"hex_ingest_wall_ms\":{:.3},\"hex_ingest_dsp_ms\":{:.3},\"hex_ingest_fc_ms\":{:.3},\"hex_ingest_kv_ms\":{:.3},\"hmx_ran\":{},\"hmx_fb\":{},\"prefill_hmx_ran\":{},\"prefill_hmx_fb\":{}",
                d.prof.draft_rounds,
                if d.prof.draft_rounds > 0 { d.prof.draft_wall_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.draft_dsp_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.proj_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.attn_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.mlp_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.head_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.sel_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.sub_conv_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.sub_kp_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.sub_nr_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.sub_act_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.sub_gu_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.sub_dn_ms / dr } else { 0.0 },
                if d.prof.draft_rounds > 0 { d.prof.sub_topk_ms / dr } else { 0.0 },
                d.prof.ingest_calls,
                d.prof.ingest_toks,
                d.prof.ingest_wall_ms,
                d.prof.ingest_dsp_ms,
                d.prof.ingest_fc_ms,
                d.prof.ingest_kv_ms,
                d.prof.hmx_ran,
                d.prof.hmx_fb,
                d.prof.prefill_hmx_ran,
                d.prof.prefill_hmx_fb,
            );
            (
                Some(tps),
                Some(mtr),
                sp_s,
                fmt_usize_arr(&d.mtp_k_hist),
                fmt_usize_arr(&d.ng_k_hist),
                pr_s,
            )
        }
        None => (
            None,
            None,
            "\"mtp_rounds\":0,\"mtp_accepted\":0,\"mtp_drafted\":0,\"ngram_rounds\":0,\"ngram_accepted\":0,\"ngram_drafted\":0,\"plain_steps\":0,\"draft_ms\":0.0,\"verify_ms\":0.0,\"verify_ms_per_round\":0.0,\"plain_ms\":0.0".to_string(),
            "null".to_string(),
            "null".to_string(),
            format!(
                "\"hex_draft_rounds\":0,\"hex_draft_wall_ms_per_r\":0.0,\"hex_draft_dsp_ms_per_r\":0.0,\"hex_proj_ms_per_r\":0.0,\"hex_attn_ms_per_r\":0.0,\"hex_mlp_ms_per_r\":0.0,\"hex_head_ms_per_r\":0.0,\"hex_sel_ms_per_r\":0.0,\"hex_ingest_calls\":0,\"hex_ingest_toks\":0,\"hex_ingest_wall_ms\":0.0,\"hex_ingest_dsp_ms\":0.0,\"hex_ingest_fc_ms\":0.0,\"hex_ingest_kv_ms\":0.0,\"hmx_ran\":0,\"hmx_fb\":0,\"prefill_hmx_ran\":{},\"prefill_hmx_fb\":{}",
                plain.map_or_else(
                    || ngram.map_or(0, |n| n.prof.prefill_hmx_ran),
                    |p| p.prof.prefill_hmx_ran
                ),
                plain.map_or_else(
                    || ngram.map_or(0, |n| n.prof.prefill_hmx_fb),
                    |p| p.prof.prefill_hmx_fb
                ),
            ),
        ),
    };

    let ng_only_fields = match ngram {
        Some(n) => {
            let ng_diff_s = ngram_first_diff.map_or_else(|| "null".to_string(), |i| i.to_string());
            let ng_exact = match plain {
                Some(_) if ngram_first_diff.is_none() => "true",
                Some(_) => "false",
                None => "null",
            };
            let ng_steps = n.spec.ngram_rounds + n.spec.plain_steps;
            let ng_tps = (max_new as f64) / (ng_steps.max(1) as f64);
            format!(
                "\"ngram_tok_s\":{},\"ngram_decode_ms\":{:.3},\"ngram_only_speedup\":{},\"drafter_over_ngram\":{},\"ngram_only_tok_per_step\":{ng_tps:.3},\"ngram_only_rounds\":{},\"ngram_only_accepted\":{},\"ngram_only_drafted\":{},\"ngram_only_plain_steps\":{},\"ngram_only_first_diff\":{ng_diff_s},\"ngram_only_exact_ids\":{ng_exact},\"ngram_only_hist\":{}",
                fmt_opt_f64(ngram_tok_s),
                n.decode_ms,
                fmt_opt_f64(ngram_only_speedup),
                fmt_opt_f64(drafter_over_ngram),
                n.spec.ngram_rounds,
                n.spec.ngram_accepted,
                n.spec.ngram_drafted,
                n.spec.plain_steps,
                fmt_usize_arr(&n.ng_k_hist),
            )
        }
        None => "\"ngram_tok_s\":null,\"ngram_decode_ms\":null,\"ngram_only_speedup\":null,\"drafter_over_ngram\":null,\"ngram_only_tok_per_step\":null,\"ngram_only_rounds\":0,\"ngram_only_accepted\":0,\"ngram_only_drafted\":0,\"ngram_only_plain_steps\":0,\"ngram_only_first_diff\":null,\"ngram_only_exact_ids\":null,\"ngram_only_hist\":null".to_string(),
    };

    let (hwm_mib, rss_mib, vtcm_mb) = match (draft, ngram, plain) {
        (Some(d), _, _) => (d.hwm_mib, d.rss_mib, d.stats.vtcm_bytes as f64 / (1024.0 * 1024.0)),
        (None, Some(n), _) => (n.hwm_mib, n.rss_mib, n.stats.vtcm_bytes as f64 / (1024.0 * 1024.0)),
        (None, None, Some(p)) => (p.hwm_mib, p.rss_mib, p.stats.vtcm_bytes as f64 / (1024.0 * 1024.0)),
        (None, None, None) => (0.0, 0.0, 0.0),
    };
    let th_pre = plain
        .map(|p| p.th_pre)
        .or_else(|| ngram.map(|n| n.th_pre))
        .or_else(|| draft.map(|d| d.th_pre))
        .unwrap_or_default();
    let th_post = draft
        .map(|d| d.th_post)
        .or_else(|| ngram.map(|n| n.th_post))
        .or_else(|| plain.map(|p| p.th_post))
        .unwrap_or_default();
    let first_diff_s = first_diff.map_or_else(|| "null".to_string(), |i| i.to_string());

    format!(
        "{{\"epoch\":{epoch},\"tag\":{},\"kind\":{},\"backend\":{},\"category\":{},\"repeat\":{repeat},\"order\":{},\"tokens\":{max_new},\"first_diff\":{first_diff_s},\"exact_ids\":{},\"plain_tok_s\":{},\"plain_decode_ms\":{},\"plain_wall_ms\":{},\"plain_prefill_ms\":{},\"plain_prefill_tok\":{},\"spec_tok_s\":{},\"spec_decode_ms\":{},\"spec_wall_ms\":{},\"spec_prefill_ms\":{},\"spec_prefill_tok\":{},\"speedup\":{},\"tok_per_step\":{},\"mtp_tok_per_round\":{},{ng_only_fields},{sp_fields},\"k_hist\":{k_hist_s},\"ng_hist\":{ng_hist_s},{prof_fields},\"vm_hwm_mib\":{hwm_mib:.2},\"vm_rss_mib\":{rss_mib:.2},\"vtcm_mb\":{vtcm_mb:.2},\"drafter_file_mib\":{},\"target_dsp_planned_mib\":{},\"drafter_dsp_va_mib\":{},\"drafter_weight_mib\":{},\"drafter_kv_mib\":{},\"drafter_host_sel_mib\":{},\"target_gpu_planned_mib\":{},\"drafter_gpu_weight_mib\":{},\"drafter_gpu_kv_mib\":{},\"batt_pre_c\":{},\"batt_post_c\":{},\"skin_pre_c\":{},\"skin_post_c\":{},\"gpu_pre_c\":{},\"gpu_post_c\":{},\"max_pre_c\":{},\"max_post_c\":{},\"plain_gpu_pre_c\":{},\"plain_gpu_post_c\":{},\"spec_gpu_pre_c\":{},\"spec_gpu_post_c\":{},\"plain_gpu_pre_mhz\":{},\"plain_gpu_post_mhz\":{},\"spec_gpu_pre_mhz\":{},\"spec_gpu_post_mhz\":{}}}",
        json_escape(tag),
        json_escape(kind),
        json_escape(backend_name(backend)),
        json_escape(cat),
        json_escape(order),
        match (plain, draft) {
            (Some(_), Some(_)) if first_diff.is_none() => "true",
            (Some(_), Some(_)) => "false",
            _ => "null",
        },
        fmt_opt_f64(plain_tok_s),
        fmt_opt_f64(plain.map(|p| p.decode_ms)),
        fmt_opt_f64(plain.map(|p| p.wall_ms)),
        fmt_opt_f64(plain.map(|p| p.prefill_ms)),
        plain.map_or(0, |p| p.prefill_tok),
        fmt_opt_f64(draft_tok_s),
        fmt_opt_f64(draft.map(|d| d.decode_ms)),
        fmt_opt_f64(draft.map(|d| d.wall_ms)),
        fmt_opt_f64(draft.map(|d| d.prefill_ms)),
        draft.map_or(0, |d| d.prefill_tok),
        fmt_opt_f64(speedup),
        fmt_opt_f64(tok_per_step),
        fmt_opt_f64(mtp_tok_r),
        fmt_opt_f64(if draft.is_some() { dsp_mem.drafter_file_mib } else { None }),
        fmt_opt_f64(dsp_mem.target_planned_mib),
        fmt_opt_f64(if draft.is_some() { dsp_mem.drafter_dsp_va_mib } else { None }),
        fmt_opt_f64(if draft.is_some() { dsp_mem.drafter_weight_mib } else { None }),
        fmt_opt_f64(if draft.is_some() { dsp_mem.drafter_kv_mib } else { None }),
        fmt_opt_f64(if draft.is_some() { dsp_mem.drafter_host_sel_mib } else { None }),
        fmt_opt_f64(dsp_mem.target_gpu_planned_mib),
        fmt_opt_f64(if draft.is_some() { dsp_mem.drafter_gpu_weight_mib } else { None }),
        fmt_opt_f64(if draft.is_some() { dsp_mem.drafter_gpu_kv_mib } else { None }),
        fmt_opt_f64(th_pre.batt_c),
        fmt_opt_f64(th_post.batt_c),
        fmt_opt_f64(th_pre.skin_c),
        fmt_opt_f64(th_post.skin_c),
        fmt_opt_f64(th_pre.gpu_c),
        fmt_opt_f64(th_post.gpu_c),
        fmt_opt_f64(th_pre.max_c),
        fmt_opt_f64(th_post.max_c),
        fmt_opt_f64(plain.and_then(|p| p.th_pre.gpu_c)),
        fmt_opt_f64(plain.and_then(|p| p.th_post.gpu_c)),
        fmt_opt_f64(draft.and_then(|d| d.th_pre.gpu_c)),
        fmt_opt_f64(draft.and_then(|d| d.th_post.gpu_c)),
        fmt_opt_f64(plain.and_then(|p| p.gpu_pre_mhz)),
        fmt_opt_f64(plain.and_then(|p| p.gpu_post_mhz)),
        fmt_opt_f64(draft.and_then(|d| d.gpu_pre_mhz)),
        fmt_opt_f64(draft.and_then(|d| d.gpu_post_mhz)),
    )
}

fn build_exact_len_prompt(model: *const AegonModel, chat: ChatTemplate, target_len: usize) -> Vec<i32> {
    let empty_turn = chat.format_user_turn("", false);
    let marker = "__AEGON_TAIL_SPLIT_MARK__";
    let marked = chat.format_user_turn(marker, false);
    let (prefix_str, suffix_str) = marked
        .split_once(marker)
        .unwrap_or((empty_turn.as_str(), ""));
    let prefix_ids = tokenize_prompt(model, prefix_str);
    let suffix_ids = tokenize_prompt(model, suffix_str);
    assert!(
        target_len > prefix_ids.len() + suffix_ids.len(),
        "target_len {target_len} too short for chat wrapper ({} + {})",
        prefix_ids.len(),
        suffix_ids.len()
    );
    let need_body = target_len - prefix_ids.len() - suffix_ids.len();
    let mut long_body = String::new();
    while long_body.len() < need_body * 8 + 256 {
        if !long_body.is_empty() {
            long_body.push(' ');
        }
        long_body.push_str(PROMPT_PROSE_1);
    }
    let body_ids = tokenize_prompt(model, &long_body);
    assert!(
        body_ids.len() >= need_body,
        "body tokens {} < needed {need_body}",
        body_ids.len()
    );
    let mut out = Vec::with_capacity(target_len);
    out.extend_from_slice(&prefix_ids);
    out.extend_from_slice(&body_ids[..need_body]);
    out.extend_from_slice(&suffix_ids);
    assert_eq!(out.len(), target_len);
    out
}

fn run_tail_lengths_check(
    model: *mut AegonModel,
    base_opts: &AegonSessionOpts,
    spec_opts: &AegonSessionOpts,
    draft_dir: &str,
    chat: ChatTemplate,
    backend: AegonBackend,
    drafter_kind: DrafterKindMode,
    max_new: usize,
    thermal_root: &Path,
    gpu_clk_file: Option<&Path>,
    dsp_mem: &DspMemEstimate,
    jsonl_path: Option<&Path>,
    tag: &str,
    label: &str,
    mismatches: &mut Vec<String>,
) {
    let tail_cases = [
        ("tail_135_mod7", 135usize),
        ("tail_150_mod22", 150usize),
        ("tail_128_mod0", 128usize),
    ];
    let mut base_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_session_create(model, base_opts, &mut base_s) },
        AegonStatus::Ok,
        "[{label}/tails] base create failed: {}",
        last_err()
    );
    let spec_s = create_draft_session(model, spec_opts, draft_dir, backend, label);

    for (cat, target_len) in tail_cases {
        let prompt_ids = build_exact_len_prompt(model, chat, target_len);
        let p = run_plain_category(
            base_s,
            &prompt_ids,
            max_new,
            backend,
            thermal_root,
            gpu_clk_file,
            label,
            cat,
        );
        let d = run_draft_category(
            spec_s,
            &prompt_ids,
            max_new,
            backend,
            drafter_kind,
            thermal_root,
            gpu_clk_file,
            label,
            cat,
        );
        assert_eq!(p.prefill_tok as usize, target_len, "[{label}/{cat}] plain prefill_tok mismatch");
        assert_eq!(d.prefill_tok as usize, target_len, "[{label}/{cat}] draft prefill_tok mismatch");
        let first_diff = p.toks.iter().zip(&d.toks).position(|(a, b)| a != b);
        let line = format_pair_jsonl(
            tag,
            "tail",
            backend,
            cat,
            1,
            "plain_first",
            max_new,
            Some(&p),
            None,
            Some(&d),
            first_diff,
            None,
            dsp_mem,
        );
        emit_jsonl(jsonl_path, &line);
        if let Some(pos) = first_diff {
            let msg = format!(
                "[{label}/{cat}] tail len={target_len} mismatch at pos {pos}: base={} spec={}",
                p.toks[pos], d.toks[pos]
            );
            eprintln!("{msg}");
            mismatches.push(msg);
        }
    }

    unsafe {
        aegon_session_destroy(spec_s);
        aegon_session_destroy(base_s);
    }
}

fn run_multiturn_check(
    model: *mut AegonModel,
    base_opts: &AegonSessionOpts,
    spec_opts: &AegonSessionOpts,
    draft_dir: &str,
    chat: ChatTemplate,
    backend: AegonBackend,
    max_new: usize,
    thermal_root: &Path,
    dsp_mem: &DspMemEstimate,
    jsonl_path: Option<&Path>,
    tag: &str,
    label: &str,
    mismatches: &mut Vec<String>,
) {
    unsafe extern "C" fn capture_tok_cb(
        tok: i32,
        _: *const c_char,
        _: usize,
        ud: *mut c_void,
    ) -> c_int {
        unsafe { (&mut *(ud as *mut Vec<i32>)).push(tok) };
        0
    }

    let p1 = chat.format_user_turn(PROMPT_PROSE_1, false);
    let p2 = chat.format_followup_turn(PROMPT_FOLLOWUP_1, false);

    let mut base_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(model, base_opts, &mut base_s) }, AegonStatus::Ok);
    let mut base_t1: Vec<i32> = Vec::with_capacity(max_new);
    let mut base_t2: Vec<i32> = Vec::with_capacity(max_new);
    assert_eq!(
        unsafe {
            aegon_generate(
                base_s,
                p1.as_ptr().cast(),
                p1.len(),
                max_new as u32,
                Some(capture_tok_cb),
                (&mut base_t1 as *mut Vec<i32>).cast(),
            )
        },
        AegonStatus::Ok,
        "[{label}/multiturn] base Turn 1 failed: {}",
        last_err()
    );
    assert_eq!(
        unsafe {
            aegon_generate(
                base_s,
                p2.as_ptr().cast(),
                p2.len(),
                max_new as u32,
                Some(capture_tok_cb),
                (&mut base_t2 as *mut Vec<i32>).cast(),
            )
        },
        AegonStatus::Ok,
        "[{label}/multiturn] base Turn 2 failed: {}",
        last_err()
    );
    let mut b_stats = empty_stats();
    unsafe { aegon_session_get_stats(base_s, &mut b_stats) };
    unsafe { aegon_session_destroy(base_s) };

    let th_pre = read_thermal_snap(thermal_root);
    let spec_s = create_draft_session(model, spec_opts, draft_dir, backend, label);
    let cap = StderrCapture::start();
    let mut spec_t1: Vec<i32> = Vec::with_capacity(max_new);
    let mut spec_t2: Vec<i32> = Vec::with_capacity(max_new);
    assert_eq!(
        unsafe {
            aegon_generate(
                spec_s,
                p1.as_ptr().cast(),
                p1.len(),
                max_new as u32,
                Some(capture_tok_cb),
                (&mut spec_t1 as *mut Vec<i32>).cast(),
            )
        },
        AegonStatus::Ok,
        "[{label}/multiturn] spec Turn 1 failed: {}",
        last_err()
    );
    assert_eq!(
        unsafe {
            aegon_generate(
                spec_s,
                p2.as_ptr().cast(),
                p2.len(),
                max_new as u32,
                Some(capture_tok_cb),
                (&mut spec_t2 as *mut Vec<i32>).cast(),
            )
        },
        AegonStatus::Ok,
        "[{label}/multiturn] spec Turn 2 failed: {}",
        last_err()
    );
    let mut s_stats = empty_stats();
    unsafe { aegon_session_get_stats(spec_s, &mut s_stats) };
    let sp = get_spec_stats(spec_s);
    unsafe { aegon_session_destroy(spec_s) };
    let captured = cap.finish();
    let prof = parse_hexagon_profile(&captured);
    let th_post = read_thermal_snap(thermal_root);

    assert_eq!(s_stats.active_backend, backend);
    assert!(!prof.cpu_fallback, "[{label}/multiturn] CPU fallback detected\n{captured}");
    if backend == AegonBackend::Hexagon {
        assert_eq!(prof.hmx_fb, 0, "[{label}/multiturn] HMX fallback={} > 0\n{captured}", prof.hmx_fb);
        assert_eq!(prof.prefill_hmx_fb, 0, "[{label}/multiturn] prefill HMX fallback={} > 0\n{captured}", prof.prefill_hmx_fb);
    }
    let d1 = base_t1.iter().zip(&spec_t1).position(|(a, b)| a != b);
    let d2 = base_t2.iter().zip(&spec_t2).position(|(a, b)| a != b);
    let len1_ok = base_t1.len() == spec_t1.len();
    let len2_ok = base_t2.len() == spec_t2.len();
    let exact_ids = d1.is_none() && d2.is_none() && len1_ok && len2_ok;
    let d1_json = d1.map_or_else(|| "null".to_string(), |i| i.to_string());
    let d2_json = d2.map_or_else(|| "null".to_string(), |i| i.to_string());

    let (hwm_mib, rss_mib) = current_rss_hwm_mib();
    let total_tok = (base_t1.len() + base_t2.len()) as f64;
    let p_tps = total_tok / (b_stats.decode_ms / 1e3).max(1e-6);
    let s_tps = total_tok / (s_stats.decode_ms / 1e3).max(1e-6);
    let line = format!(
        "{{\"tag\":{},\"kind\":\"multiturn\",\"backend\":{},\"tokens_per_turn\":{max_new},\"exact_ids\":{exact_ids},\"turn1_diff\":{d1_json},\"turn2_diff\":{d2_json},\"plain_tok_s\":{p_tps:.3},\"spec_tok_s\":{s_tps:.3},\"speedup\":{:.3},\"mtp_rounds\":{},\"mtp_accepted\":{},\"mtp_drafted\":{},\"hmx_ran\":{},\"hmx_fb\":{},\"vm_hwm_mib\":{hwm_mib:.2},\"vm_rss_mib\":{rss_mib:.2},\"drafter_dsp_va_mib\":{},\"batt_pre_c\":{},\"batt_post_c\":{}}}",
        json_escape(tag),
        json_escape(backend_name(backend)),
        s_tps / p_tps.max(1e-6),
        sp.mtp_rounds,
        sp.mtp_accepted,
        sp.mtp_drafted,
        prof.hmx_ran,
        prof.hmx_fb,
        fmt_opt_f64(dsp_mem.drafter_dsp_va_mib),
        fmt_opt_f64(th_pre.batt_c),
        fmt_opt_f64(th_post.batt_c),
    );
    emit_jsonl(jsonl_path, &line);
    if !exact_ids {
        mismatches.push(format!(
            "[{label}/multiturn] mismatch: turn1_diff={d1:?} (lens {}/{}) turn2_diff={d2:?} (lens {}/{})",
            base_t1.len(),
            spec_t1.len(),
            base_t2.len(),
            spec_t2.len()
        ));
    }
}

fn run_reset_repeated_prompt_check(
    model: *mut AegonModel,
    base_opts: &AegonSessionOpts,
    spec_opts: &AegonSessionOpts,
    draft_dir: &str,
    chat: ChatTemplate,
    backend: AegonBackend,
    drafter_kind: DrafterKindMode,
    max_new: usize,
    thermal_root: &Path,
    gpu_clk_file: Option<&Path>,
    dsp_mem: &DspMemEstimate,
    jsonl_path: Option<&Path>,
    tag: &str,
    label: &str,
    mismatches: &mut Vec<String>,
) {
    let p1 = tokenize_prompt(model, &chat.format_user_turn(PROMPT_PROSE_1, false));

    let mut base_s: *mut AegonSession = std::ptr::null_mut();
    assert_eq!(unsafe { aegon_session_create(model, base_opts, &mut base_s) }, AegonStatus::Ok);
    let b1 = run_plain_category(
        base_s,
        &p1,
        max_new,
        backend,
        thermal_root,
        gpu_clk_file,
        label,
        "reset_b1",
    );
    let b2 = run_plain_category(
        base_s,
        &p1,
        max_new,
        backend,
        thermal_root,
        gpu_clk_file,
        label,
        "reset_b2",
    );
    unsafe { aegon_session_destroy(base_s) };
    assert_eq!(b1.toks, b2.toks, "[{label}/reset] plain post-reset non-deterministic");

    let spec_s = create_draft_session(model, spec_opts, draft_dir, backend, label);
    let s1 = run_draft_category(
        spec_s,
        &p1,
        max_new,
        backend,
        drafter_kind,
        thermal_root,
        gpu_clk_file,
        label,
        "reset_s1",
    );
    let s2 = run_draft_category(
        spec_s,
        &p1,
        max_new,
        backend,
        drafter_kind,
        thermal_root,
        gpu_clk_file,
        label,
        "reset_s2",
    );
    unsafe { aegon_session_destroy(spec_s) };

    let d1 = b1.toks.iter().zip(&s1.toks).position(|(a, b)| a != b);
    let d2 = b1.toks.iter().zip(&s2.toks).position(|(a, b)| a != b);
    let exact_ids = d1.is_none() && d2.is_none();
    let d1_json = d1.map_or_else(|| "null".to_string(), |i| i.to_string());
    let d2_json = d2.map_or_else(|| "null".to_string(), |i| i.to_string());

    let (hwm_mib, rss_mib) = current_rss_hwm_mib();
    let p_tps = (max_new as f64) / (b2.decode_ms / 1e3).max(1e-6);
    let s_tps = (max_new as f64) / (s2.decode_ms / 1e3).max(1e-6);
    let line = format!(
        "{{\"tag\":{},\"kind\":\"reset\",\"backend\":{},\"tokens\":{max_new},\"exact_ids\":{exact_ids},\"pre_reset_diff\":{d1_json},\"post_reset_diff\":{d2_json},\"plain_tok_s\":{p_tps:.3},\"spec_tok_s\":{s_tps:.3},\"speedup\":{:.3},\"post_reset_mtp_rounds\":{},\"post_reset_mtp_accepted\":{},\"post_reset_mtp_drafted\":{},\"k_hist\":{},\"hmx_ran\":{},\"hmx_fb\":{},\"vm_hwm_mib\":{hwm_mib:.2},\"vm_rss_mib\":{rss_mib:.2},\"drafter_dsp_va_mib\":{}}}",
        json_escape(tag),
        json_escape(backend_name(backend)),
        s_tps / p_tps.max(1e-6),
        s2.spec.mtp_rounds,
        s2.spec.mtp_accepted,
        s2.spec.mtp_drafted,
        fmt_usize_arr(&s2.mtp_k_hist),
        s1.prof.hmx_ran + s2.prof.hmx_ran,
        s1.prof.hmx_fb + s2.prof.hmx_fb,
        fmt_opt_f64(dsp_mem.drafter_dsp_va_mib),
    );
    emit_jsonl(jsonl_path, &line);
    if !exact_ids {
        mismatches.push(format!(
            "[{label}/reset] mismatch: pre_reset_diff={d1:?} post_reset_diff={d2:?}"
        ));
    }
}

fn run_real_4cat_abi_bench(
    label: &str,
    default_model_path: &str,
    default_draft_dir: &str,
    chat: ChatTemplate,
    default_max_ctx: u32,
    default_max_new: usize,
) {
    let backend = parse_backend_env(AegonBackend::Vulkan);
    let arm_mode = parse_arm_mode_env();
    let drafter_kind = parse_drafter_kind_env();
    let include_ngram = std::env::var("AEGON_DFLASH_INCLUDE_NGRAM").ok().as_deref() == Some("1");
    let model_path = std::env::var("AEGON_DFLASH_MODEL")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_model_path.to_string());
    let draft_dir = std::env::var("AEGON_DFLASH_DRAFT_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_draft_dir.to_string());
    let dsp_dir = std::env::var("AEGON_DFLASH_DSP_DIR")
        .ok()
        .filter(|s| !s.is_empty());
    let max_ctx: u32 = std::env::var("AEGON_DFLASH_MAX_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default_max_ctx);
    let max_new: usize = std::env::var("AEGON_DFLASH_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default_max_new);
    let repeats: usize = std::env::var("AEGON_DFLASH_REPEATS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    let alternating = std::env::var("AEGON_DFLASH_ALTERNATE").ok().as_deref() == Some("1");
    let fresh_session = std::env::var("AEGON_DFLASH_FRESH_SESSION").ok().as_deref() == Some("1");
    let num_threads: u32 = std::env::var("AEGON_DFLASH_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let cooldown_min_s: u64 = std::env::var("AEGON_DFLASH_COOLDOWN_MIN_S")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let cooldown_max_s: u64 = std::env::var("AEGON_DFLASH_COOLDOWN_MAX_S")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let cooldown_target_mc: i64 = std::env::var("AEGON_DFLASH_COOLDOWN_TARGET_MC")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(35_000);
    let thermal_root = std::env::var("AEGON_DFLASH_THERMAL_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/sys/class/thermal"));
    let gpu_clk_file = std::env::var("AEGON_DFLASH_GPU_CLK_FILE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let jsonl_path = std::env::var("AEGON_DFLASH_JSONL")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let tag = std::env::var("AEGON_DFLASH_TAG")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| label.to_string());
    let run_tails = std::env::var("AEGON_DFLASH_RUN_TAILS").ok().as_deref() == Some("1");
    let run_multiturn = std::env::var("AEGON_DFLASH_RUN_MULTITURN").ok().as_deref() == Some("1");
    let run_reset = std::env::var("AEGON_DFLASH_RUN_RESET").ok().as_deref() == Some("1");
    let skip_main = std::env::var("AEGON_DFLASH_SKIP_MAIN").ok().as_deref() == Some("1");

    assert!(Path::new(&model_path).is_file(), "missing {model_path}");
    let needs_drafter = !matches!(arm_mode, BenchArmMode::PlainOnly | BenchArmMode::NgramOnly)
        || run_tails
        || run_multiturn
        || run_reset;
    if needs_drafter {
        assert!(Path::new(&draft_dir).is_dir(), "missing {draft_dir}");
    }

    let expected_dev = expected_mtp_device_for_backend(backend);
    if needs_drafter {
        if let Ok(cur) = std::env::var("AEGON_MTP_DEVICE") {
            let cur_norm = cur.trim().to_ascii_lowercase();
            if !cur_norm.is_empty() && cur_norm != "auto" {
                assert_eq!(
                    cur_norm, expected_dev,
                    "AEGON_MTP_DEVICE='{cur}' conflicts with requested backend {:?}",
                    backend
                );
            }
        }
        // SAFETY: real-weights ignored tests run with --test-threads=1 before sessions spawn.
        unsafe { std::env::set_var("AEGON_MTP_DEVICE", expected_dev) };
    }
    if backend == AegonBackend::Hexagon && std::env::var_os("AEGON_PROFILE").is_none() {
        // SAFETY: real-weights ignored tests run with --test-threads=1 before sessions spawn.
        unsafe { std::env::set_var("AEGON_PROFILE", "1") };
    }

    let dsp_mem = compute_dsp_mem_estimate(backend, &model_path, &draft_dir, max_ctx);
    let c_dsp = dsp_dir.as_ref().map(|d| CString::new(d.as_str()).unwrap());

    let mut engine: *mut AegonEngine = std::ptr::null_mut();
    let e_opts = AegonEngineOpts {
        backend,
        num_threads,
        dsp_lib_dir: c_dsp.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        vk_cache_path: std::ptr::null(),
        max_context_len: max_ctx,
        speculative_mode: AegonSpeculativeMode::Default as u32,
    };
    assert_eq!(
        unsafe { aegon_engine_create(&e_opts, &mut engine) },
        AegonStatus::Ok,
        "engine create failed: {}",
        last_err()
    );

    let c_model = CString::new(model_path.as_str()).unwrap();
    let mut model: *mut AegonModel = std::ptr::null_mut();
    assert_eq!(
        unsafe { aegon_model_load(engine, c_model.as_ptr(), &mut model) },
        AegonStatus::Ok,
        "model load failed: {}",
        last_err()
    );

    let all_cases = [
        ("prose", PROMPT_PROSE_1),
        ("code", PROMPT_CODE_1),
        ("maths", PROMPT_MATHS_1),
        ("grounded", PROMPT_GROUNDED_1),
    ];
    let wanted_cats: Vec<String> = std::env::var("AEGON_DFLASH_CATEGORIES")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.split(',').map(|x| x.trim().to_ascii_lowercase()).filter(|x| !x.is_empty()).collect())
        .unwrap_or_else(|| all_cases.iter().map(|(c, _)| (*c).to_string()).collect());

    let cases: Vec<(&str, Vec<i32>)> = all_cases
        .iter()
        .filter(|(c, _)| wanted_cats.iter().any(|w| w == c))
        .map(|(cat, raw)| {
            let f = chat.format_user_turn(raw, false);
            (*cat, tokenize_prompt(model, &f))
        })
        .collect();
    assert!(!cases.is_empty(), "no valid categories selected in AEGON_DFLASH_CATEGORIES");

    let base_opts = AegonSessionOpts {
        max_context_len: max_ctx,
        temperature: 0.0,
        top_p: 0.95,
        top_k: 64,
        seed: 42,
        speculative_mode: AegonSpeculativeMode::Off as u32,
    };
    let spec_opts = AegonSessionOpts {
        speculative_mode: AegonSpeculativeMode::On as u32,
        ..base_opts
    };

    let mut mismatches: Vec<String> = Vec::new();
    if !skip_main {
        match arm_mode {
            BenchArmMode::PlainOnly => {
                let mut base_s: *mut AegonSession = std::ptr::null_mut();
                assert_eq!(unsafe { aegon_session_create(model, &base_opts, &mut base_s) }, AegonStatus::Ok);
                for rep in 1..=repeats {
                    for (cat, prompt_ids) in &cases {
                        cooldown_between_arms(&thermal_root, cooldown_min_s, cooldown_max_s, cooldown_target_mc);
                        let p = run_plain_category(
                            base_s,
                            prompt_ids,
                            max_new,
                            backend,
                            &thermal_root,
                            gpu_clk_file.as_deref(),
                            label,
                            cat,
                        );
                        let line = format_pair_jsonl(
                            &tag,
                            "plain_only",
                            backend,
                            cat,
                            rep,
                            "plain_only",
                            max_new,
                            Some(&p),
                            None,
                            None,
                            None,
                            None,
                            &dsp_mem,
                        );
                        emit_jsonl(jsonl_path.as_deref(), &line);
                    }
                }
                unsafe { aegon_session_destroy(base_s) };
            }
            BenchArmMode::NgramOnly => {
                let mut ng_s: *mut AegonSession = std::ptr::null_mut();
                assert_eq!(unsafe { aegon_session_create(model, &spec_opts, &mut ng_s) }, AegonStatus::Ok);
                for rep in 1..=repeats {
                    for (cat, prompt_ids) in &cases {
                        cooldown_between_arms(&thermal_root, cooldown_min_s, cooldown_max_s, cooldown_target_mc);
                        let n = run_ngram_category(
                            ng_s,
                            prompt_ids,
                            max_new,
                            backend,
                            &thermal_root,
                            gpu_clk_file.as_deref(),
                            label,
                            cat,
                        );
                        let line = format_pair_jsonl(
                            &tag,
                            "ngram_only",
                            backend,
                            cat,
                            rep,
                            "ngram_only",
                            max_new,
                            None,
                            Some(&n),
                            None,
                            None,
                            None,
                            &dsp_mem,
                        );
                        emit_jsonl(jsonl_path.as_deref(), &line);
                    }
                }
                unsafe { aegon_session_destroy(ng_s) };
            }
            BenchArmMode::DraftOnly => {
                let spec_s = create_draft_session(model, &spec_opts, &draft_dir, backend, label);
                for rep in 1..=repeats {
                    for (cat, prompt_ids) in &cases {
                        cooldown_between_arms(&thermal_root, cooldown_min_s, cooldown_max_s, cooldown_target_mc);
                        let d = run_draft_category(
                            spec_s,
                            prompt_ids,
                            max_new,
                            backend,
                            drafter_kind,
                            &thermal_root,
                            gpu_clk_file.as_deref(),
                            label,
                            cat,
                        );
                        let line = format_pair_jsonl(
                            &tag,
                            "draft_only",
                            backend,
                            cat,
                            rep,
                            "draft_only",
                            max_new,
                            None,
                            None,
                            Some(&d),
                            None,
                            None,
                            &dsp_mem,
                        );
                        emit_jsonl(jsonl_path.as_deref(), &line);
                    }
                }
                unsafe { aegon_session_destroy(spec_s) };
            }
            BenchArmMode::Both if repeats == 1 && !alternating && !fresh_session && !include_ngram => {
                let mut base_s: *mut AegonSession = std::ptr::null_mut();
                assert_eq!(unsafe { aegon_session_create(model, &base_opts, &mut base_s) }, AegonStatus::Ok);
                let mut base_results: Vec<PlainRunOutcome> = Vec::with_capacity(cases.len());
                for (cat, prompt_ids) in &cases {
                    cooldown_between_arms(&thermal_root, cooldown_min_s, cooldown_max_s, cooldown_target_mc);
                    base_results.push(run_plain_category(
                        base_s,
                        prompt_ids,
                        max_new,
                        backend,
                        &thermal_root,
                        gpu_clk_file.as_deref(),
                        label,
                        cat,
                    ));
                }
                unsafe { aegon_session_destroy(base_s) };

                let spec_s = create_draft_session(model, &spec_opts, &draft_dir, backend, label);
                for ((cat, prompt_ids), p) in cases.iter().zip(&base_results) {
                    cooldown_between_arms(&thermal_root, cooldown_min_s, cooldown_max_s, cooldown_target_mc);
                    let d = run_draft_category(
                        spec_s,
                        prompt_ids,
                        max_new,
                        backend,
                        drafter_kind,
                        &thermal_root,
                        gpu_clk_file.as_deref(),
                        label,
                        cat,
                    );
                    let first_diff = p.toks.iter().zip(&d.toks).position(|(a, b)| a != b);
                    let line = format_pair_jsonl(
                        &tag,
                        "pair",
                        backend,
                        cat,
                        1,
                        "plain_first",
                        max_new,
                        Some(p),
                        None,
                        Some(&d),
                        first_diff,
                        None,
                        &dsp_mem,
                    );
                    emit_jsonl(jsonl_path.as_deref(), &line);
                    let status_tag = if let Some(pos) = first_diff {
                        let msg = format!(
                            "[{label}/{cat}] token mismatch at pos {pos}: base={} spec={}",
                            p.toks[pos], d.toks[pos]
                        );
                        mismatches.push(msg);
                        format!("MISMATCH@{pos}")
                    } else {
                        format!("EXACT {max_new}/{max_new}")
                    };
                    let base_tok_s = (max_new as f64) / (p.decode_ms / 1e3).max(1e-6);
                    let spec_tok_s = (max_new as f64) / (d.decode_ms / 1e3).max(1e-6);
                    let sp = d.spec;
                    let total_steps = sp.mtp_rounds + sp.ngram_rounds + sp.plain_steps;
                    let tok_per_round = (max_new as f64) / (total_steps.max(1) as f64);
                    let mtp_tok_per_round = if sp.mtp_rounds > 0 {
                        ((sp.mtp_rounds + sp.mtp_accepted) as f64) / (sp.mtp_rounds as f64)
                    } else {
                        0.0
                    };
                    eprintln!(
                        "[{label}/{cat}] {status_tag} | plain={base_tok_s:.2} tok/s ({:.1}ms wall={:.1}ms) | spec={spec_tok_s:.2} tok/s ({:.1}ms wall={:.1}ms) | speedup={:.2}x | tok/step={tok_per_round:.2} (mtp_tok/r={mtp_tok_per_round:.2}, mtp={}r {}/{} acc, ng={}r {}/{} acc, plain={}s) | draft={:.1}ms ver={:.1}ms pln={:.1}ms | k_hist={:?} ng_hist={:?} | VmHWM={:.1} MiB",
                        p.decode_ms,
                        p.wall_ms,
                        d.decode_ms,
                        d.wall_ms,
                        spec_tok_s / base_tok_s,
                        sp.mtp_rounds,
                        sp.mtp_accepted,
                        sp.mtp_drafted,
                        sp.ngram_rounds,
                        sp.ngram_accepted,
                        sp.ngram_drafted,
                        sp.plain_steps,
                        sp.draft_ms,
                        sp.verify_ms,
                        sp.plain_ms,
                        d.mtp_k_hist,
                        d.ng_k_hist,
                        d.hwm_mib,
                    );
                }
                unsafe { aegon_session_destroy(spec_s) };
            }
            BenchArmMode::Both => {
                let mut shared_base: *mut AegonSession = std::ptr::null_mut();
                let mut shared_ngram: *mut AegonSession = std::ptr::null_mut();
                let mut shared_spec: *mut AegonSession = std::ptr::null_mut();
                if !fresh_session {
                    assert_eq!(
                        unsafe { aegon_session_create(model, &base_opts, &mut shared_base) },
                        AegonStatus::Ok
                    );
                    if include_ngram {
                        assert_eq!(
                            unsafe { aegon_session_create(model, &spec_opts, &mut shared_ngram) },
                            AegonStatus::Ok
                        );
                    }
                    shared_spec = create_draft_session(model, &spec_opts, &draft_dir, backend, label);
                }
                for rep in 1..=repeats {
                    for (cat_idx, (cat, prompt_ids)) in cases.iter().enumerate() {
                        let draft_first = alternating && (((rep - 1) + cat_idx) % 2 == 1);
                        let order = if draft_first { "draft_first" } else { "plain_first" };
                        let run_p = || {
                            cooldown_between_arms(&thermal_root, cooldown_min_s, cooldown_max_s, cooldown_target_mc);
                            if fresh_session {
                                let mut s: *mut AegonSession = std::ptr::null_mut();
                                assert_eq!(
                                    unsafe { aegon_session_create(model, &base_opts, &mut s) },
                                    AegonStatus::Ok
                                );
                                let out = run_plain_category(
                                    s,
                                    prompt_ids,
                                    max_new,
                                    backend,
                                    &thermal_root,
                                    gpu_clk_file.as_deref(),
                                    label,
                                    cat,
                                );
                                unsafe { aegon_session_destroy(s) };
                                out
                            } else {
                                run_plain_category(
                                    shared_base,
                                    prompt_ids,
                                    max_new,
                                    backend,
                                    &thermal_root,
                                    gpu_clk_file.as_deref(),
                                    label,
                                    cat,
                                )
                            }
                        };
                        let run_n = || {
                            cooldown_between_arms(&thermal_root, cooldown_min_s, cooldown_max_s, cooldown_target_mc);
                            if fresh_session {
                                let mut s: *mut AegonSession = std::ptr::null_mut();
                                assert_eq!(
                                    unsafe { aegon_session_create(model, &spec_opts, &mut s) },
                                    AegonStatus::Ok
                                );
                                let out = run_ngram_category(
                                    s,
                                    prompt_ids,
                                    max_new,
                                    backend,
                                    &thermal_root,
                                    gpu_clk_file.as_deref(),
                                    label,
                                    cat,
                                );
                                unsafe { aegon_session_destroy(s) };
                                out
                            } else {
                                run_ngram_category(
                                    shared_ngram,
                                    prompt_ids,
                                    max_new,
                                    backend,
                                    &thermal_root,
                                    gpu_clk_file.as_deref(),
                                    label,
                                    cat,
                                )
                            }
                        };
                        let run_d = || {
                            cooldown_between_arms(&thermal_root, cooldown_min_s, cooldown_max_s, cooldown_target_mc);
                            if fresh_session {
                                let s = create_draft_session(model, &spec_opts, &draft_dir, backend, label);
                                let out = run_draft_category(
                                    s,
                                    prompt_ids,
                                    max_new,
                                    backend,
                                    drafter_kind,
                                    &thermal_root,
                                    gpu_clk_file.as_deref(),
                                    label,
                                    cat,
                                );
                                unsafe { aegon_session_destroy(s) };
                                out
                            } else {
                                run_draft_category(
                                    shared_spec,
                                    prompt_ids,
                                    max_new,
                                    backend,
                                    drafter_kind,
                                    &thermal_root,
                                    gpu_clk_file.as_deref(),
                                    label,
                                    cat,
                                )
                            }
                        };

                        let (p, n, d) = if draft_first {
                            let d = run_d();
                            let n = include_ngram.then(run_n);
                            let p = run_p();
                            (p, n, d)
                        } else {
                            let p = run_p();
                            let n = include_ngram.then(run_n);
                            let d = run_d();
                            (p, n, d)
                        };
                        let first_diff = p.toks.iter().zip(&d.toks).position(|(a, b)| a != b);
                        let ng_diff = n
                            .as_ref()
                            .and_then(|no| p.toks.iter().zip(&no.toks).position(|(a, b)| a != b));
                        let line = format_pair_jsonl(
                            &tag,
                            "pair",
                            backend,
                            cat,
                            rep,
                            order,
                            max_new,
                            Some(&p),
                            n.as_ref(),
                            Some(&d),
                            first_diff,
                            ng_diff,
                            &dsp_mem,
                        );
                        emit_jsonl(jsonl_path.as_deref(), &line);
                        if let Some(pos) = first_diff {
                            let msg = format!(
                                "[{label}/{cat}/r{rep}] token mismatch at pos {pos}: base={} spec={}",
                                p.toks[pos], d.toks[pos]
                            );
                            eprintln!("{msg}");
                            mismatches.push(msg);
                        }
                        if let (Some(no), Some(pos)) = (n.as_ref(), ng_diff) {
                            let msg = format!(
                                "[{label}/{cat}/r{rep}] ngram-only mismatch at pos {pos}: base={} ngram={}",
                                p.toks[pos], no.toks[pos]
                            );
                            eprintln!("{msg}");
                            mismatches.push(msg);
                        }
                    }
                }
                if !fresh_session {
                    unsafe {
                        aegon_session_destroy(shared_spec);
                        if !shared_ngram.is_null() {
                            aegon_session_destroy(shared_ngram);
                        }
                        aegon_session_destroy(shared_base);
                    }
                }
            }
        }
    }

    if run_tails {
        let tail_tok: usize = std::env::var("AEGON_DFLASH_TAIL_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        run_tail_lengths_check(
            model,
            &base_opts,
            &spec_opts,
            &draft_dir,
            chat,
            backend,
            drafter_kind,
            tail_tok,
            &thermal_root,
            gpu_clk_file.as_deref(),
            &dsp_mem,
            jsonl_path.as_deref(),
            &tag,
            label,
            &mut mismatches,
        );
    }

    if run_multiturn {
        let mt_tok: usize = std::env::var("AEGON_DFLASH_MULTITURN_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        run_multiturn_check(
            model,
            &base_opts,
            &spec_opts,
            &draft_dir,
            chat,
            backend,
            mt_tok,
            &thermal_root,
            &dsp_mem,
            jsonl_path.as_deref(),
            &tag,
            label,
            &mut mismatches,
        );
    }

    if run_reset {
        let rs_tok: usize = std::env::var("AEGON_DFLASH_RESET_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        run_reset_repeated_prompt_check(
            model,
            &base_opts,
            &spec_opts,
            &draft_dir,
            chat,
            backend,
            drafter_kind,
            rs_tok,
            &thermal_root,
            gpu_clk_file.as_deref(),
            &dsp_mem,
            jsonl_path.as_deref(),
            &tag,
            label,
            &mut mismatches,
        );
    }

    unsafe {
        aegon_model_free(model);
        aegon_engine_destroy(engine);
    }
    assert!(
        mismatches.is_empty(),
        "[{label}] {} text mismatch(es):\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

#[test]
#[ignore]
fn real_lfm3_dflash2_abi_4cat_256() {
    run_real_4cat_abi_bench(
        "LFM3-1.7B+DFlash2",
        LFM3_MODEL,
        LFM3_DFLASH2,
        ChatTemplate::Lfm3,
        2048,
        256,
    );
}

#[test]
#[ignore]
fn real_qwen4_radixark_abi_4cat_256() {
    run_real_4cat_abi_bench(
        "Qwen4-35B-A3B+RadixArk",
        QWEN4_MODEL,
        QWEN4_RADIXARK,
        ChatTemplate::Qwen,
        2048,
        256,
    );
}

#[test]
#[ignore]
fn real_granite_dflash_abi_4cat_256() {
    run_real_4cat_abi_bench(
        "Granite-4.2-3B+DFlash",
        GRANITE_MODEL,
        GRANITE_DFLASH,
        ChatTemplate::Granite,
        2048,
        256,
    );
}

#[test]
#[ignore]
fn record_granite_policy_traces() {
    use aegon_vulkan::dflash_vk::DFlashTargetGpu;
    use aegon_vulkan::qwen35_vk::{Qwen35VulkanModel, Qwen35VulkanSession};
    use std::sync::Arc;

    let out_dir = PathBuf::from(
        std::env::var("AEGON_GRANITE_TRACE_OUT_DIR")
            .expect("set AEGON_GRANITE_TRACE_OUT_DIR"),
    );
    std::fs::create_dir_all(&out_dir).unwrap();

    let ws = WeightSource::open(Path::new(GRANITE_MODEL)).unwrap();
    let model = Arc::new(Qwen35VulkanModel::load(ws, 2048).unwrap());
    let loader = DFlashLoader::open(GRANITE_DFLASH).unwrap();
    let dcfg = loader.cfg().clone();
    let tap_layers = dcfg.tap_after_layers().unwrap();
    let mut drafter = DFlashVulkanDrafter::from_loader(
        &loader,
        DFlashTargetGpu::from_qwen35(Arc::clone(&model)),
        DFlashGpuQuant::Q4G32,
        2048,
        4,
    )
    .unwrap();
    let mut sess = Qwen35VulkanSession::new(Arc::clone(&model), 2048).unwrap();
    sess.set_aux_host_readback(false);
    sess.set_aux_hidden_layers(&tap_layers).unwrap();

    let cats = [
        ("granite_prose_1", "prose", PROMPT_PROSE_1),
        ("granite_code_1", "code", PROMPT_CODE_1),
        ("granite_math_1", "math", PROMPT_MATHS_1),
        ("granite_grounded_1", "grounded", PROMPT_GROUNDED_1),
    ];
    let max_new = 256usize;
    let eos_ids: Vec<u32> = model.cfg.eos_token_ids.clone();

    for (name, cat, prompt) in cats {
        sess.reset();
        drafter.reset();
        let formatted = ChatTemplate::Granite.format_user_turn(prompt, false);
        let prompt_tokens = model
            .tokenizer
            .encode(&formatted, model.tokenizer.add_bos_default);
        sess.prefill_tokens_with_aux(&prompt_tokens, Some(&mut drafter)).unwrap();
        let first_tok = argmax_f32(&sess.logits);

        let mut target_nexts = Vec::with_capacity(max_new);
        let mut drafts: Vec<(Vec<u32>, Vec<f32>)> = Vec::with_capacity(max_new);
        let mut cur_tok = first_tok;
        for step in 0..max_new {
            let mut dt = Vec::new();
            let mut dc = Vec::new();
            drafter.draft(cur_tok, 7, &mut dt, &mut dc).unwrap();
            drafts.push((dt, dc));

            let pos_before = sess.pos;
            let next = sess.forward_token_argmax(cur_tok).unwrap();
            let view = sess.verify_aux_hidden_device().unwrap();
            drafter.defer_device_aux(pos_before, 1, view).unwrap();
            target_nexts.push(next);
            cur_tok = next;
            if eos_ids.contains(&next) && step + 1 >= max_new {
                break;
            }
        }

        let mut steps_json = Vec::with_capacity(target_nexts.len());
        for i in 0..target_nexts.len() {
            let (ref dt, ref dc) = drafts[i];
            let mut m = 0usize;
            for j in 0..dt.len().min(7) {
                if i + j < target_nexts.len() && dt[j] == target_nexts[i + j] {
                    m += 1;
                } else {
                    break;
                }
            }
            let c_str: Vec<String> = (0..7)
                .map(|j| format!("{:.4}", dc.get(j).copied().unwrap_or(0.0)))
                .collect();
            steps_json.push(format!(
                "{{\"t\":{},\"m\":{m},\"c\":[{}]}}",
                target_nexts[i],
                c_str.join(",")
            ));
        }
        let p_str: Vec<String> = prompt_tokens.iter().map(|t| t.to_string()).collect();
        let e_str: Vec<String> = eos_ids.iter().map(|t| t.to_string()).collect();
        let json = format!(
            "{{\"name\":\"{name}\",\"category\":\"{cat}\",\"eos_ids\":[{}],\"turns\":[{{\"prompt_tokens\":[{}],\"first_token\":{first_tok},\"steps\":[{}]}}]}}",
            e_str.join(","),
            p_str.join(","),
            steps_json.join(","),
        );
        std::fs::write(out_dir.join(format!("{name}.json")), json).unwrap();
        let mean_m: f64 = (0..target_nexts.len())
            .map(|i| {
                let (ref dt, _) = drafts[i];
                let mut m = 0usize;
                for j in 0..dt.len().min(7) {
                    if i + j < target_nexts.len() && dt[j] == target_nexts[i + j] {
                        m += 1;
                    } else {
                        break;
                    }
                }
                m as f64
            })
            .sum::<f64>()
            / target_nexts.len() as f64;
        eprintln!("[granite-trace] wrote {name}.json (steps={}, mean_match={mean_m:.2})", target_nexts.len());
    }
}

fn argmax_f32(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}
