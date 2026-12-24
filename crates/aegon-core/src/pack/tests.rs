use super::*;

#[test]
fn pack_profile_layer_and_col_policy() {
    let n_layers = 42usize;
    // q4: never Q3
    for l in 0..n_layers {
        assert!(!PackProfile::Q4.want_q3_mlp(l, n_layers));
        assert!(!PackProfile::Q4.want_q3_attn(l, n_layers));
    }
    // q3_m: middle layers 1..40 MLP only, never attn
    for l in 0..n_layers {
        let expected_mid = l >= 1 && l < n_layers - 2;
        assert_eq!(PackProfile::Q3M.want_q3_mlp(l, n_layers), expected_mid);
        assert!(!PackProfile::Q3M.want_q3_attn(l, n_layers));
    }
    // q3_s: middle layers 1..40 both MLP and attn
    for l in 0..n_layers {
        let expected_mid = l >= 1 && l < n_layers - 2;
        assert_eq!(PackProfile::Q3S.want_q3_mlp(l, n_layers), expected_mid);
        assert_eq!(PackProfile::Q3S.want_q3_attn(l, n_layers), expected_mid);
    }
    // Layer 0 and final 2 layers always Q4
    assert!(!PackProfile::Q3S.want_q3_mlp(0, 42));
    assert!(!PackProfile::Q3S.want_q3_mlp(40, 42));
    assert!(!PackProfile::Q3S.want_q3_mlp(41, 42));
    assert!(PackProfile::Q3S.want_q3_mlp(1, 42));
    assert!(PackProfile::Q3S.want_q3_mlp(39, 42));

    // Column alignment eligibility (keeps ple_proj cols=256 in Q4_G32)
    assert!(!PackProfile::eligible_q3_cols(256));
    assert!(!PackProfile::eligible_q3_cols(384));
    assert!(PackProfile::eligible_q3_cols(512));
    assert!(PackProfile::eligible_q3_cols(1536));
    assert!(PackProfile::eligible_q3_cols(2560));
    assert!(PackProfile::eligible_q3_cols(10240));
}

#[test]
fn q2_m_policy_and_trunk_bpw_targets() {
    assert_eq!(PackProfile::from_str("q2_m").unwrap(), PackProfile::Q2M);
    assert_eq!(parse_hadamard_block("64").unwrap(), 6);
    assert_eq!(parse_hadamard_block("128").unwrap(), 7);
    assert!(parse_hadamard_block("32").is_err());

    // Group Hadamard eligibility: only Q2M sets flags, and only when every member is divisible by B
    assert_eq!(PackProfile::Q4.trunk_group_had_log2(6, &[2048, 2048]), 0);
    assert_eq!(PackProfile::Q3M.trunk_group_had_log2(6, &[2048, 2048]), 0);
    assert_eq!(PackProfile::Q3S.trunk_group_had_log2(6, &[2048, 2048]), 0);
    assert_eq!(PackProfile::Q2M.trunk_group_had_log2(6, &[2560, 2560, 2560]), 6);
    assert_eq!(PackProfile::Q2M.trunk_group_had_log2(7, &[2560, 2560, 2560]), 7);
    assert_eq!(PackProfile::Q2M.trunk_group_had_log2(7, &[2560, 192]), 0);
    assert_eq!(PackProfile::Q2M.trunk_group_had_log2(6, &[2560, 192]), 6);

    // Exhaustive decision table for Q2M: each TrunkKind x edge/middle x eligible/ineligible cols
    let n = 40usize;
    let edge_layers = [0usize, n - 2, n - 1];
    let mid_layers = [1usize, 3, 20, n - 3];
    let all_kinds = [
        TrunkKind::FullAttnQk,
        TrunkKind::FullAttnVo,
        TrunkKind::SlidingOrDeltaNet,
        TrunkKind::Mlp,
        TrunkKind::SharedExpert,
    ];
    // Edge layers: Q4_G32 for EVERY trunk kind and column width
    for &l in &edge_layers {
        for &k in &all_kinds {
            for &c in &[16usize, 32, 64, 256, 384, 512, 2048, 4096, 6144] {
                assert_eq!(
                    PackProfile::Q2M.trunk_quant(l, n, k, c),
                    MatrixQuant::Q4G32,
                    "edge layer l={l} kind={k:?} cols={c} must be Q4G32"
                );
            }
        }
    }
    // Middle layers:
    for &l in &mid_layers {
        // SharedExpert & FullAttnVo: always Q4_G32 regardless of cols
        for &k in &[TrunkKind::SharedExpert, TrunkKind::FullAttnVo] {
            for &c in &[32usize, 64, 256, 512, 2048, 4096] {
                assert_eq!(
                    PackProfile::Q2M.trunk_quant(l, n, k, c),
                    MatrixQuant::Q4G32,
                    "middle l={l} kind={k:?} cols={c} must be Q4G32"
                );
            }
        }
        // FullAttnQk & SlidingOrDeltaNet: Q3_G32 when cols eligible (>=512 && %512==0), else Q4_G32
        for &k in &[TrunkKind::FullAttnQk, TrunkKind::SlidingOrDeltaNet] {
            for &c in &[512usize, 1536, 2048, 4096] {
                assert_eq!(
                    PackProfile::Q2M.trunk_quant(l, n, k, c),
                    MatrixQuant::Q3G32,
                    "middle l={l} kind={k:?} eligible cols={c} must be Q3G32"
                );
            }
            for &c in &[32usize, 64, 256, 384, 768] {
                assert_eq!(
                    PackProfile::Q2M.trunk_quant(l, n, k, c),
                    MatrixQuant::Q4G32,
                    "middle l={l} kind={k:?} ineligible cols={c} must be Q4G32"
                );
            }
        }
        // Dense Mlp: Q2_G64 when %64==0, Q2_G32 when %32==0, else Q4_G32
        for &c in &[64usize, 256, 512, 2048, 6144] {
            assert_eq!(
                PackProfile::Q2M.trunk_quant(l, n, TrunkKind::Mlp, c),
                MatrixQuant::Q2G64,
                "middle l={l} Mlp cols={c} must be Q2G64"
            );
        }
        for &c in &[32usize, 96, 160] {
            assert_eq!(
                PackProfile::Q2M.trunk_quant(l, n, TrunkKind::Mlp, c),
                MatrixQuant::Q2G32,
                "middle l={l} Mlp cols={c} must be Q2G32"
            );
        }
        assert_eq!(PackProfile::Q2M.trunk_quant(l, n, TrunkKind::Mlp, 16), MatrixQuant::Q4G32);
    }

    // Non-Q2M profiles keep existing behavior across all TrunkKind variants
    for &l in &[0usize, 1, 3, n - 2, n - 1] {
        for &k in &all_kinds {
            assert_eq!(PackProfile::Q4.trunk_quant(l, n, k, 2048), MatrixQuant::Q4G32);
            let exp_q3m = if k == TrunkKind::Mlp && l >= 1 && l + 2 < n {
                MatrixQuant::Q3G32
            } else {
                MatrixQuant::Q4G32
            };
            assert_eq!(PackProfile::Q3M.trunk_quant(l, n, k, 2048), exp_q3m);
            let exp_q3s = if k != TrunkKind::SharedExpert && l >= 1 && l + 2 < n {
                MatrixQuant::Q3G32
            } else {
                MatrixQuant::Q4G32
            };
            assert_eq!(PackProfile::Q3S.trunk_quant(l, n, k, 2048), exp_q3s);
        }
    }

    // 1. Qwen3.5-2B (24L, hs=2048, inter=6144, full attn every 4th layer)
    let mut st_qwen2b = PackStats::default();
    for l in 0..24usize {
        let is_full = (l + 1) % 4 == 0;
        if is_full {
            for &(r, c, k) in &[
                (4096, 2048, TrunkKind::FullAttnQk),
                (512, 2048, TrunkKind::FullAttnQk),
                (512, 2048, TrunkKind::FullAttnVo),
                (2048, 2048, TrunkKind::FullAttnVo),
            ] {
                let q = PackProfile::Q2M.trunk_quant(l, 24, k, c);
                st_qwen2b.record_trunk(r, c, quant_total_bytes(q, r, c));
            }
        } else {
            for &(r, c) in &[(6144, 2048), (2048, 2048), (2048, 2048)] {
                let q = PackProfile::Q2M.trunk_quant(l, 24, TrunkKind::SlidingOrDeltaNet, c);
                st_qwen2b.record_trunk(r, c, quant_total_bytes(q, r, c));
            }
        }
        for &(r, c) in &[(6144, 2048), (6144, 2048), (2048, 6144)] {
            let q = PackProfile::Q2M.trunk_quant(l, 24, TrunkKind::Mlp, c);
            st_qwen2b.record_trunk(r, c, quant_total_bytes(q, r, c));
        }
    }
    let bpw_qwen2b = st_qwen2b.trunk_bpw();
    assert!(
        (2.75..=3.05).contains(&bpw_qwen2b),
        "Qwen3.5-2B trunk bpw={bpw_qwen2b:.3} outside 2.75..=3.05"
    );

    // 2. Gemma4-E4B (42L, hs=2560, inter=10240, full attn every 6th layer, 18 shared KV layers)
    let mut st_gemma = PackStats::default();
    for l in 0..42usize {
        let is_full = (l + 1) % 6 == 0;
        let shared = l >= 24;
        let (qk_kind, vo_kind) = if is_full {
            (TrunkKind::FullAttnQk, TrunkKind::FullAttnVo)
        } else {
            (TrunkKind::SlidingOrDeltaNet, TrunkKind::SlidingOrDeltaNet)
        };
        let (q_dim, kv_dim) = if is_full { (4096, 1024) } else { (2048, 512) };
        for &(r, c, k) in &[(q_dim, 2560, qk_kind), (2560, q_dim, vo_kind)] {
            let q = PackProfile::Q2M.trunk_quant(l, 42, k, c);
            st_gemma.record_trunk(r, c, quant_total_bytes(q, r, c));
        }
        if !shared {
            for &(r, c, k) in &[(kv_dim, 2560, qk_kind), (kv_dim, 2560, vo_kind)] {
                let q = PackProfile::Q2M.trunk_quant(l, 42, k, c);
                st_gemma.record_trunk(r, c, quant_total_bytes(q, r, c));
            }
        }
        for &(r, c) in &[(10240, 2560), (10240, 2560), (2560, 10240)] {
            let q = PackProfile::Q2M.trunk_quant(l, 42, TrunkKind::Mlp, c);
            st_gemma.record_trunk(r, c, quant_total_bytes(q, r, c));
        }
    }
    let bpw_gemma = st_gemma.trunk_bpw();
    assert!(
        (2.50..=2.80).contains(&bpw_gemma),
        "Gemma4-E4B trunk bpw={bpw_gemma:.3} outside 2.50..=2.80"
    );
}

// Minimal zero-dependency GGUF v3 builder for unit testing all 3 packer architectures.
struct TestGgufBuilder {
    kvs: Vec<(String, Vec<u8>)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

impl TestGgufBuilder {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_str(&mut self, k: &str, v: &str) {
        let mut b = Vec::new();
        b.extend_from_slice(&8u32.to_le_bytes());
        Self::push_str(&mut b, v);
        self.kvs.push((k.to_string(), b));
    }

    fn kv_u32(&mut self, k: &str, v: u32) {
        let mut b = Vec::new();
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push((k.to_string(), b));
    }

    fn kv_f32(&mut self, k: &str, v: f32) {
        let mut b = Vec::new();
        b.extend_from_slice(&6u32.to_le_bytes());
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push((k.to_string(), b));
    }

    fn kv_str_array(&mut self, k: &str, vals: &[&str]) {
        let mut b = Vec::new();
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            Self::push_str(&mut b, v);
        }
        self.kvs.push((k.to_string(), b));
    }

    fn kv_bool_array(&mut self, k: &str, vals: &[bool]) {
        let mut b = Vec::new();
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&7u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.push(if v { 1 } else { 0 });
        }
        self.kvs.push((k.to_string(), b));
    }

    fn kv_u32_array(&mut self, k: &str, vals: &[u32]) {
        let mut b = Vec::new();
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.kvs.push((k.to_string(), b));
    }

    fn add_f32_tensor(&mut self, name: &str, dims: &[u64], seed: u32) {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let mut data = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = (((i as u32).wrapping_add(seed) as f32) * 0.13).sin() * 0.5;
            data.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((name.to_string(), dims.to_vec(), 0u32, data));
    }

    fn add_f32_tensor_vals(&mut self, name: &str, dims: &[u64], vals: &[f32]) {
        let mut data = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((name.to_string(), dims.to_vec(), 0u32, data));
    }

    fn add_f16_tensor(&mut self, name: &str, dims: &[u64], seed: u32) {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let mut data = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (((i as u32).wrapping_add(seed) as f32) * 0.17).cos() * 0.5;
            data.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        self.tensors.push((name.to_string(), dims.to_vec(), 1u32, data));
    }

    fn add_bf16_tensor(&mut self, name: &str, dims: &[u64], seed: u32) {
        let n = dims.iter().product::<u64>() as u32;
        let v = |i: u32| (i.wrapping_add(seed) as f32 * 0.17).cos() * 0.5;
        let data = (0..n).flat_map(|i| f32_to_bf16(v(i)).to_le_bytes()).collect();
        self.tensors.push((name.to_string(), dims.to_vec(), 30u32, data));
    }

    fn write_to(&self, path: &Path) {
        use std::io::Write;
        let align = 32usize;
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in &self.kvs {
            Self::push_str(&mut hdr, k);
            hdr.extend_from_slice(v);
        }
        let mut rel_off = 0usize;
        let mut rel_offs = Vec::with_capacity(self.tensors.len());
        for (_, _, _, data) in &self.tensors {
            rel_off = (rel_off + align - 1) & !(align - 1);
            rel_offs.push(rel_off as u64);
            rel_off += data.len();
        }
        for ((name, dims, gtype, _), &off) in self.tensors.iter().zip(rel_offs.iter()) {
            Self::push_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&gtype.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        let pad = ((hdr.len() + align - 1) & !(align - 1)) - hdr.len();
        hdr.resize(hdr.len() + pad, 0);

        let mut f = File::create(path).unwrap();
        f.write_all(&hdr).unwrap();
        let mut cur = 0usize;
        for ((_, _, _, data), &off) in self.tensors.iter().zip(rel_offs.iter()) {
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
}

fn test_tmp_file(tag: &str) -> PathBuf {
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("aegon_pack_test_{}_{}_{}", std::process::id(), id, tag))
}

fn build_tiny_gemma4_gguf(path: &Path) {
    let mut b = TestGgufBuilder::new();
    b.kv_str("general.architecture", "gemma4");
    b.kv_u32("gemma4.block_count", 4);
    b.kv_u32("gemma4.embedding_length", 512);
    b.kv_u32("gemma4.feed_forward_length", 512);
    b.kv_u32("gemma4.attention.head_count", 2);
    b.kv_u32("gemma4.attention.head_count_kv", 1);
    b.kv_u32("gemma4.attention.key_length", 256);
    b.kv_u32("gemma4.attention.key_length_swa", 256);
    b.kv_u32("gemma4.attention.sliding_window", 64);
    b.kv_u32("gemma4.attention.shared_kv_layers", 1);
    b.kv_u32("gemma4.embedding_length_per_layer_input", 256);
    b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<eos>", "<bos>", "hello", "world", "!", "a", "b"]);
    b.kv_u32("tokenizer.ggml.bos_token_id", 2);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);

    // dims are [cols, rows] in GGUF order
    b.add_f32_tensor("token_embd.weight", &[512, 8], 1);
    b.add_f32_tensor("per_layer_token_embd.weight", &[1024, 8], 2);
    b.add_f32_tensor("per_layer_model_proj.weight", &[512, 1024], 3);
    b.add_f32_tensor("per_layer_proj_norm.weight", &[256], 4);
    b.add_f32_tensor("output_norm.weight", &[512], 5);
    for l in 0..4u32 {
        let s = 100 + l * 20;
        b.add_f32_tensor(&format!("blk.{l}.attn_norm.weight"), &[512], s);
        b.add_f32_tensor(&format!("blk.{l}.post_attention_norm.weight"), &[512], s + 1);
        b.add_f32_tensor(&format!("blk.{l}.ffn_norm.weight"), &[512], s + 2);
        b.add_f32_tensor(&format!("blk.{l}.post_ffw_norm.weight"), &[512], s + 3);
        b.add_f32_tensor(&format!("blk.{l}.layer_output_scale.weight"), &[1], s + 4);
        b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[256], s + 5);
        b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[512, 512], s + 6);
        b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[512, 512], s + 7);
        if l < 3 {
            b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[256], s + 8);
            b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[512, 256], s + 9);
            b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[512, 256], s + 10);
        }
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate.weight"), &[512, 512], s + 11);
        b.add_f32_tensor(&format!("blk.{l}.ffn_up.weight"), &[512, 512], s + 12);
        b.add_f32_tensor(&format!("blk.{l}.ffn_down.weight"), &[512, 512], s + 13);
        b.add_f32_tensor(&format!("blk.{l}.inp_gate.weight"), &[512, 256], s + 14);
        b.add_f32_tensor(&format!("blk.{l}.proj.weight"), &[256, 512], s + 15);
        b.add_f32_tensor(&format!("blk.{l}.post_norm.weight"), &[512], s + 16);
    }
    b.write_to(path);
}

fn build_tiny_qwen35_gguf(path: &Path) {
    let mut b = TestGgufBuilder::new();
    b.kv_str("general.architecture", "qwen35");
    b.kv_u32("qwen35.block_count", 4);
    b.kv_u32("qwen35.embedding_length", 512);
    b.kv_u32("qwen35.feed_forward_length", 512);
    b.kv_u32("qwen35.full_attention_interval", 4);
    b.kv_u32("qwen35.attention.head_count", 2);
    b.kv_u32("qwen35.attention.head_count_kv", 1);
    b.kv_u32("qwen35.attention.key_length", 256);
    b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<|im_end|>", "hi", "there"]);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);

    b.add_f32_tensor("token_embd.weight", &[512, 4], 1);
    b.add_f32_tensor("output.weight", &[512, 4], 2);
    b.add_f32_tensor("output_norm.weight", &[512], 3);
    for l in 0..4u32 {
        let s = 200 + l * 20;
        b.add_f32_tensor(&format!("blk.{l}.attn_norm.weight"), &[512], s);
        b.add_f32_tensor(&format!("blk.{l}.post_attention_norm.weight"), &[512], s + 1);
        if l == 3 {
            b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[512, 512], s + 2);
            b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[512, 256], s + 3);
            b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[512, 256], s + 4);
            b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[512, 512], s + 5);
            b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[256], s + 6);
            b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[256], s + 7);
        } else {
            b.add_f32_tensor(&format!("blk.{l}.attn_qkv.weight"), &[512, 512], s + 2);
            b.add_f32_tensor(&format!("blk.{l}.attn_gate.weight"), &[512, 512], s + 3);
            b.add_f32_tensor(&format!("blk.{l}.ssm_out.weight"), &[512, 512], s + 4);
            b.add_f32_tensor(&format!("blk.{l}.ssm_alpha.weight"), &[64], s + 5);
            b.add_f32_tensor(&format!("blk.{l}.ssm_beta.weight"), &[64], s + 6);
            b.add_f32_tensor(&format!("blk.{l}.ssm_conv1d.weight"), &[64], s + 7);
            b.add_f32_tensor(&format!("blk.{l}.ssm_a"), &[16], s + 8);
            b.add_f32_tensor(&format!("blk.{l}.ssm_dt.bias"), &[16], s + 9);
            b.add_f32_tensor(&format!("blk.{l}.ssm_norm.weight"), &[128], s + 10);
        }
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate.weight"), &[512, 512], s + 11);
        b.add_f32_tensor(&format!("blk.{l}.ffn_up.weight"), &[512, 512], s + 12);
        b.add_f32_tensor(&format!("blk.{l}.ffn_down.weight"), &[512, 512], s + 13);
    }
    b.write_to(path);
}

fn build_tiny_qwen4_moe_gguf(path: &Path) {
    let mut b = TestGgufBuilder::new();
    b.kv_str("general.architecture", "qwen4exp");
    b.kv_u32("qwen4exp.block_count", 2);
    b.kv_u32("qwen4exp.embedding_length", 64);
    b.kv_bool_array("qwen4exp.attention.recurrent_layers", &[true, false]);
    b.kv_u32("qwen4exp.expert_count", 10);
    b.kv_u32("qwen4exp.expert_used_count", 2);
    b.kv_u32("qwen4exp.expert_feed_forward_length", 64);
    b.kv_u32("qwen4exp.expert_shared_feed_forward_length", 64);
    b.kv_u32_array("qwen4exp.ple.layers", &[0]);
    b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<|im_end|>", "moe", "test"]);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);

    b.add_f32_tensor("token_embd.weight", &[64, 4], 1);
    b.add_f32_tensor("output.weight", &[64, 4], 2);
    b.add_f32_tensor("output_hc_norm.weight", &[64], 3);
    b.add_f32_tensor("output_hc_down.weight", &[64, 64], 4);
    b.add_f32_tensor("output_hc_up.weight", &[64, 64], 5);
    b.add_f32_tensor("per_layer_token_embd.weight", &[64, 4], 6);
    for l in 0..2u32 {
        let s = 300 + l * 30;
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_norm.weight"), &[64], s);
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_down_inject.weight"), &[64, 64], s + 1);
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_up.weight"), &[64, 64], s + 2);
        if l == 0 {
            b.add_f32_tensor(&format!("blk.{l}.attn_qkv_gate.weight"), &[64, 64], s + 3);
            b.add_f32_tensor(&format!("blk.{l}.ssm_beta_alpha.weight"), &[32], s + 4);
            b.add_f32_tensor(&format!("blk.{l}.ssm_out.weight"), &[64, 64], s + 5);
            b.add_f32_tensor(&format!("blk.{l}.ssm_conv1d.weight"), &[32], s + 6);
            b.add_f32_tensor(&format!("blk.{l}.ssm_a"), &[8], s + 7);
            b.add_f32_tensor(&format!("blk.{l}.ssm_dt.bias"), &[8], s + 8);
            b.add_f32_tensor(&format!("blk.{l}.ssm_norm.weight"), &[32], s + 9);
        } else {
            b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[64, 64], s + 3);
            b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[64, 64], s + 4);
            b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[64, 64], s + 5);
            b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[64, 64], s + 6);
            b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[32], s + 7);
            b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[32], s + 8);
        }
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_norm.weight"), &[64], s + 10);
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_down_inject.weight"), &[64, 64], s + 11);
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_up.weight"), &[64, 64], s + 12);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[64], s + 13);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), &[64], s + 14);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &[64, 64], s + 15);
        b.add_f32_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &[64, 64], s + 16);
        b.add_f32_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &[64, 64], s + 17);
        if l == 0 {
            b.add_f32_tensor(&format!("blk.{l}.ple_key.weight"), &[64, 64], s + 18);
            b.add_f32_tensor(&format!("blk.{l}.ple_value.weight"), &[64, 64], s + 19);
            b.add_f32_tensor(&format!("blk.{l}.ple_norm_key.weight"), &[64], s + 20);
            b.add_f32_tensor(&format!("blk.{l}.ple_norm_query.weight"), &[64], s + 21);
            b.add_f32_tensor(&format!("blk.{l}.ple_norm_conv.weight"), &[64], s + 22);
            b.add_f32_tensor(&format!("blk.{l}.ple_conv1d.weight"), &[32], s + 23);
        }
        // 3D expert tensors [cols, rows, num_experts]
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_exps.weight"), &[64, 64, 10], s + 24);
        b.add_f32_tensor(&format!("blk.{l}.ffn_up_exps.weight"), &[64, 64, 10], s + 25);
        b.add_f32_tensor(&format!("blk.{l}.ffn_down_exps.weight"), &[64, 64, 10], s + 26);
    }
    b.write_to(path);
}

fn assert_progress_monotonic_to_one(events: &[PackProgress]) {
    assert!(events.len() >= 4, "expected >=4 progress events, got {}", events.len());
    assert_eq!(events.first().unwrap().fraction, 0.0);
    assert_eq!(events.last().unwrap().fraction, 1.0);
    for w in events.windows(2) {
        assert!(
            w[1].fraction >= w[0].fraction,
            "progress not monotonic: {} -> {}",
            w[0].fraction,
            w[1].fraction
        );
        assert!(w[1].fraction >= 0.0 && w[1].fraction <= 1.0);
    }
    assert!(events.iter().all(|e| !e.stage.is_empty()));
}

#[test]
fn pack_file_gemma4_profiles_progress_and_roundtrip() {
    let gguf = test_tmp_file("gemma4.gguf");
    build_tiny_gemma4_gguf(&gguf);

    for profile in [PackProfile::Q4, PackProfile::Q3M, PackProfile::Q3S, PackProfile::Q2M] {
        let out = test_tmp_file(&format!("gemma4_{}.aegon", profile.as_str()));
        let mut events = Vec::new();
        let summary = pack_file(&gguf, &out, &PackOptions::new(profile), &mut |p| {
            events.push(p);
            true
        })
        .unwrap();

        assert_eq!(summary.arch, ModelArch::Gemma4);
        assert_eq!(summary.profile, profile);
        assert_eq!(summary.had_log2, if profile == PackProfile::Q2M { 6 } else { 0 });
        assert!(summary.output_bytes > 4096);
        assert!(!tmp_path_for(&out).exists(), ".tmp file must be cleaned up");
        assert_progress_monotonic_to_one(&events);

        let ws = WeightSource::open(&out).unwrap();
        assert_eq!(ws.arch(), ModelArch::Gemma4);
        if profile == PackProfile::Q2M {
            // Edge layers (0, 2, 3) -> rotated Q4_G32
            for t in ["l0.gate", "l0.q", "l2.gate", "l3.gate", "l3.q", "l3.o"] {
                assert!(!ws.is_q3_g32(t) && !ws.is_q2_g64(t) && !ws.is_q2_g32(t), "{t} must be Q4_G32");
                assert_eq!(ws.hadamard_log2(t), 6, "{t} must be rotated");
            }
            // Middle sliding layer 1: MLP -> rotated Q2_G64, sliding attn -> rotated Q3_G32
            assert!(ws.is_q2_g64("l1.gate"));
            assert!(ws.is_q3_g32("l1.q"));
            assert!(ws.is_q3_g32("l1.k"));
            assert!(ws.is_q3_g32("l1.v"));
            assert!(ws.is_q3_g32("l1.o"));
            assert_eq!(ws.hadamard_log2("l1.gate"), 6);
            assert_eq!(ws.hadamard_log2("l1.q"), 6);
            // PLE never rotated, stays Q4
            assert!(!ws.is_q3_g32("l1.ple_proj"));
            assert!(!ws.is_q2_g64("l1.ple_proj"));
            assert_eq!(ws.hadamard_log2("l1.ple_proj"), 0);
            assert!(summary.stats.q2_g64_tensors > 0);
            assert!(summary.stats.q3_tensors > 0);
            assert!(summary.stats.rotated_tensors > 0);
        } else {
            assert!(!ws.is_q3_g32("l0.gate"));
            assert!(!ws.is_q3_g32("l2.gate"));
            assert!(!ws.is_q3_g32("l3.gate"));
            assert_eq!(ws.is_q3_g32("l1.gate"), matches!(profile, PackProfile::Q3M | PackProfile::Q3S));
            assert_eq!(ws.is_q3_g32("l1.q"), matches!(profile, PackProfile::Q3S));
            assert_eq!(ws.hadamard_log2("l1.gate"), 0);
            // ple_proj has cols=256 so always Q4 even in Q3S
            assert!(!ws.is_q3_g32("l1.ple_proj"));
        }

        let _ = std::fs::remove_file(&out);
    }
    let _ = std::fs::remove_file(&gguf);
}

#[test]
fn pack_file_qwen35_profiles_progress_and_roundtrip() {
    let gguf = test_tmp_file("qwen35.gguf");
    build_tiny_qwen35_gguf(&gguf);

    for profile in [PackProfile::Q4, PackProfile::Q3M, PackProfile::Q3S, PackProfile::Q2M] {
        let out = test_tmp_file(&format!("qwen35_{}.aegon", profile.as_str()));
        let mut events = Vec::new();
        let summary = pack_file(&gguf, &out, &PackOptions::new(profile), &mut |p| {
            events.push(p);
            true
        })
        .unwrap();

        assert_eq!(summary.arch, ModelArch::Qwen35);
        assert!(!tmp_path_for(&out).exists());
        assert_progress_monotonic_to_one(&events);

        let ws = WeightSource::open(&out).unwrap();
        assert_eq!(ws.arch(), ModelArch::Qwen35);
        if profile == PackProfile::Q2M {
            // Middle DeltaNet layer 1: MLP -> Q2_G64, DeltaNet projections -> Q3_G32
            assert!(ws.is_q2_g64("blk.1.ffn_gate.weight"));
            assert!(ws.is_q3_g32("blk.1.attn_qkv.weight"));
            assert!(ws.is_q3_g32("blk.1.attn_gate.weight"));
            assert!(ws.is_q3_g32("blk.1.ssm_out.weight"));
            assert_eq!(ws.hadamard_log2("blk.1.ffn_gate.weight"), 6);
            assert_eq!(ws.hadamard_log2("blk.1.attn_qkv.weight"), 6);
            // Edge layer 3 (last 2): Q4_G32 (rotated)
            for t in [
                "blk.0.ffn_gate.weight",
                "blk.2.ffn_gate.weight",
                "blk.3.attn_q.weight",
                "blk.3.attn_v.weight",
                "blk.3.attn_output.weight",
            ] {
                assert!(!ws.is_q3_g32(t) && !ws.is_q2_g64(t) && !ws.is_q2_g32(t), "{t} must be Q4_G32");
                assert_eq!(ws.hadamard_log2(t), 6, "{t} must be rotated");
            }
        } else {
            assert_eq!(
                ws.is_q3_g32("blk.1.ffn_gate.weight"),
                matches!(profile, PackProfile::Q3M | PackProfile::Q3S)
            );
            assert_eq!(
                ws.is_q3_g32("blk.1.attn_qkv.weight"),
                matches!(profile, PackProfile::Q3S)
            );
            assert_eq!(ws.hadamard_log2("blk.1.ffn_gate.weight"), 0);
        }
        let _ = std::fs::remove_file(&out);
    }
    let _ = std::fs::remove_file(&gguf);
}

/// Plain max-abs Q4 made Qwen3.5-2B and MiniCPM5-2B stop calling tools, so `q4` must clip by default.
#[test]
fn pack_q4_profile_clips_by_default() {
    let gguf = test_tmp_file("qwen35_mse_src.gguf");
    build_tiny_qwen35_gguf(&gguf);
    let src = WeightSource::open(&gguf).unwrap();
    let names = ["token_embd.weight", "blk.0.attn_qkv.weight", "blk.1.ffn_down.weight", "blk.3.attn_q.weight"];
    let mut errs = [0.0f64; 2];
    for (i, plain) in [true, false].into_iter().enumerate() {
        let out = test_tmp_file(&format!("qwen35_mse_{i}.aegon"));
        let mut opts = PackOptions::new(PackProfile::Q4);
        if plain {
            opts.mse_q4 = false;
        }
        pack_file(&gguf, &out, &opts, &mut |_| true).unwrap();
        let ws = WeightSource::open(&out).unwrap();
        for n in names {
            let (rows, cols) = src.matrix_shape(n).unwrap();
            let (mut a, mut b) = (vec![0.0f32; cols], vec![0.0f32; cols]);
            for r in 0..rows {
                src.read_matrix_row_f32(n, r, &mut a).unwrap();
                ws.read_matrix_row_f32(n, r, &mut b).unwrap();
                errs[i] += a.iter().zip(&b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>();
            }
        }
        drop(ws);
        let _ = std::fs::remove_file(&out);
    }
    let _ = std::fs::remove_file(&gguf);
    assert!(errs[1] < 0.95 * errs[0], "default q4 error {} vs plain {}", errs[1], errs[0]);
}

#[test]
fn pack_file_qwen4_moe_q2g32_progress_and_roundtrip() {
    let gguf = test_tmp_file("qwen4_moe.gguf");
    build_tiny_qwen4_moe_gguf(&gguf);

    for profile in [PackProfile::Q4, PackProfile::Q2M] {
        let out = test_tmp_file(&format!("qwen4_moe_{}.aegon", profile.as_str()));
        let mut events = Vec::new();
        let summary = pack_file(&gguf, &out, &PackOptions::new(profile), &mut |p| {
            events.push(p);
            true
        })
        .unwrap();

        assert_eq!(summary.arch, ModelArch::Qwen4Moe);
        assert_eq!(summary.stats.q2_g32_tensors, 2);
        assert!(summary.stats.q2_g32_bytes > 0);
        assert!(!tmp_path_for(&out).exists());
        assert_progress_monotonic_to_one(&events);

        let ws = WeightSource::open(&out).unwrap();
        assert_eq!(ws.arch(), ModelArch::Qwen4Moe);
        let exp_had = if profile == PackProfile::Q2M { 6 } else { 0 };
        for l in 0..2 {
            assert_eq!(ws.hadamard_log2(&format!("blk.{l}.exps_q2g32")), exp_had);
            for eid in 0..10 {
                let slice = ws.aegon_q2g32_expert(l, eid).unwrap();
                assert!(!slice.is_empty());
            }
        }

        let _ = std::fs::remove_file(&out);
    }
    let _ = std::fs::remove_file(&gguf);
}

#[test]
fn pack_file_qwen4_moe_q2m_stage1_allocation() {
    // 6-layer Qwen4 MoE with cols=512 (Q3-eligible):
    //   edge layers: 0 (DeltaNet), 4 (DeltaNet), 5 (FullAttn) -> all Q4_G32
    //   middle DeltaNet: 1, 2 -> attn_qkv_gate & ssm_out Q3_G32; shexp Q4_G32
    //   middle FullAttn: 3    -> attn_q & attn_k Q3_G32; attn_v & attn_output Q4_G32; shexp Q4_G32
    let gguf = test_tmp_file("qwen4_moe_6l.gguf");
    let mut b = TestGgufBuilder::new();
    let n_layers = 6usize;
    let rec = [true, true, true, false, true, false];
    b.kv_str("general.architecture", "qwen4exp");
    b.kv_u32("qwen4exp.block_count", n_layers as u32);
    b.kv_u32("qwen4exp.embedding_length", 512);
    b.kv_bool_array("qwen4exp.attention.recurrent_layers", &rec);
    b.kv_u32("qwen4exp.expert_count", 2);
    b.kv_u32("qwen4exp.expert_used_count", 1);
    b.kv_u32("qwen4exp.expert_feed_forward_length", 512);
    b.kv_u32("qwen4exp.expert_shared_feed_forward_length", 512);
    b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<|im_end|>", "moe", "test"]);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);

    b.add_f32_tensor("token_embd.weight", &[512, 4], 1);
    b.add_f32_tensor("output.weight", &[512, 4], 2);
    b.add_f32_tensor("output_hc_norm.weight", &[512], 3);
    b.add_f32_tensor("output_hc_down.weight", &[512, 64], 4);
    b.add_f32_tensor("output_hc_up.weight", &[64, 512], 5);
    for l in 0..n_layers {
        let s = 500 + (l as u32) * 30;
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_norm.weight"), &[512], s);
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_down_inject.weight"), &[512, 64], s + 1);
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_up.weight"), &[64, 512], s + 2);
        if rec[l] {
            b.add_f32_tensor(&format!("blk.{l}.attn_qkv_gate.weight"), &[512, 512], s + 3);
            b.add_f32_tensor(&format!("blk.{l}.ssm_beta_alpha.weight"), &[32], s + 4);
            b.add_f32_tensor(&format!("blk.{l}.ssm_out.weight"), &[512, 512], s + 5);
            b.add_f32_tensor(&format!("blk.{l}.ssm_conv1d.weight"), &[32], s + 6);
            b.add_f32_tensor(&format!("blk.{l}.ssm_a"), &[8], s + 7);
            b.add_f32_tensor(&format!("blk.{l}.ssm_dt.bias"), &[8], s + 8);
            b.add_f32_tensor(&format!("blk.{l}.ssm_norm.weight"), &[32], s + 9);
        } else {
            b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[512, 512], s + 3);
            b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[512, 512], s + 4);
            b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[512, 512], s + 5);
            b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[512, 512], s + 6);
            b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[32], s + 7);
            b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[32], s + 8);
        }
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_norm.weight"), &[512], s + 10);
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_down_inject.weight"), &[512, 64], s + 11);
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_up.weight"), &[64, 512], s + 12);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[512], s + 13);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), &[512], s + 14);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &[512, 512], s + 15);
        b.add_f32_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &[512, 512], s + 16);
        b.add_f32_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &[512, 512], s + 17);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_exps.weight"), &[512, 512, 2], s + 24);
        b.add_f32_tensor(&format!("blk.{l}.ffn_up_exps.weight"), &[512, 512, 2], s + 25);
        b.add_f32_tensor(&format!("blk.{l}.ffn_down_exps.weight"), &[512, 512, 2], s + 26);
    }
    b.write_to(&gguf);

    let out = test_tmp_file("qwen4_moe_6l_q2m.aegon");
    let summary = pack_file(&gguf, &out, &PackOptions::new(PackProfile::Q2M), &mut |_| true).unwrap();
    assert_eq!(summary.arch, ModelArch::Qwen4Moe);
    assert_eq!(summary.stats.q2_g64_tensors, 0, "no trunk tensor should be Q2_G64 in Qwen4 MoE");

    let ws = WeightSource::open(&out).unwrap();
    let assert_q4_rot = |name: &str| {
        assert!(!ws.is_q3_g32(name) && !ws.is_q2_g32(name) && !ws.is_q2_g64(name), "{name} must be Q4_G32");
        assert_eq!(ws.hadamard_log2(name), 6, "{name} must have had_log2=6");
    };
    let assert_q3_rot = |name: &str| {
        assert!(ws.is_q3_g32(name), "{name} must be Q3_G32");
        assert_eq!(ws.hadamard_log2(name), 6, "{name} must have had_log2=6");
    };

    // Non-trunk stays unrotated Q4_G32
    assert_eq!(ws.hadamard_log2("token_embd.weight"), 0);
    assert_eq!(ws.hadamard_log2("output.weight"), 0);
    assert!(!ws.is_q3_g32("output.weight"));

    for l in 0..n_layers {
        let p = format!("blk.{l}");
        // Shared expert: Q4_G32 (rotated) in EVERY layer
        assert_q4_rot(&format!("{p}.ffn_gate_shexp.weight"));
        assert_q4_rot(&format!("{p}.ffn_up_shexp.weight"));
        assert_q4_rot(&format!("{p}.ffn_down_shexp.weight"));
        // Routed experts: rotated Q2_G32
        assert_eq!(ws.hadamard_log2(&format!("{p}.exps_q2g32")), 6);

        let is_edge = l == 0 || l + 2 >= n_layers;
        if rec[l] {
            if is_edge {
                assert_q4_rot(&format!("{p}.attn_qkv_gate.weight"));
                assert_q4_rot(&format!("{p}.ssm_out.weight"));
            } else {
                assert_q3_rot(&format!("{p}.attn_qkv_gate.weight"));
                assert_q3_rot(&format!("{p}.ssm_out.weight"));
            }
        } else if is_edge {
            assert_q4_rot(&format!("{p}.attn_q.weight"));
            assert_q4_rot(&format!("{p}.attn_k.weight"));
            assert_q4_rot(&format!("{p}.attn_v.weight"));
            assert_q4_rot(&format!("{p}.attn_output.weight"));
        } else {
            // Middle full-attention: Q/K = Q3_G32, V/O = Q4_G32, all sharing qkv_had=6
            assert_q3_rot(&format!("{p}.attn_q.weight"));
            assert_q3_rot(&format!("{p}.attn_k.weight"));
            assert_q4_rot(&format!("{p}.attn_v.weight"));
            assert_q4_rot(&format!("{p}.attn_output.weight"));
        }
    }

    let _ = std::fs::remove_file(&out);
    let _ = std::fs::remove_file(&gguf);
}

#[test]
fn pack_file_cancel_deletes_partial_output() {
    let gguf = test_tmp_file("gemma4_cancel.gguf");
    build_tiny_gemma4_gguf(&gguf);
    let out = test_tmp_file("gemma4_cancel.aegon");
    let tmp = tmp_path_for(&out);

    // Cancel mid-way once fraction > 0.25 (after tmp file has been created and written to)
    let mut last_frac = 0.0f32;
    let err = pack_file(&gguf, &out, &PackOptions::new(PackProfile::Q3M), &mut |p| {
        last_frac = p.fraction;
        p.fraction <= 0.25
    })
    .unwrap_err();

    assert_eq!(err, PackError::Cancelled);
    assert!(last_frac > 0.25 && last_frac < 1.0, "expected mid-pack cancel, got {last_frac}");
    assert!(!out.exists(), "cancelled pack must not create output file");
    assert!(!tmp.exists(), "cancelled pack must delete partial .tmp file");

    // Cancel immediately at 0.0 when an existing output file is present: must leave existing intact
    std::fs::write(&out, b"existing-sentinel").unwrap();
    let err2 = pack_file(&gguf, &out, &PackOptions::new(PackProfile::Q4), &mut |_| false)
        .unwrap_err();
    assert_eq!(err2, PackError::Cancelled);
    assert_eq!(std::fs::read(&out).unwrap(), b"existing-sentinel");
    assert!(!tmp.exists());

    let _ = std::fs::remove_file(&out);
    let _ = std::fs::remove_file(&gguf);
}

fn build_tiny_vision_gguf(
    path: &Path,
    projector: &str,
    out_dim: u32,
    pos_overflow: bool,
    include_audio: bool,
) {
    let mut b = TestGgufBuilder::new();
    b.kv_str("general.architecture", "clip");
    if projector == "gemma4v" {
        b.kv_str("clip.vision.projector_type", projector);
    } else {
        b.kv_str("clip.projector_type", projector);
    }
    b.kv_u32("clip.vision.embedding_length", 64);
    b.kv_u32("clip.vision.feed_forward_length", 128);
    b.kv_u32("clip.vision.block_count", 2);
    b.kv_u32("clip.vision.attention.head_count", 4);
    b.kv_u32("clip.vision.patch_size", 16);
    b.kv_u32("clip.vision.projection_dim", out_dim);
    b.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6);

    if include_audio {
        b.add_f32_tensor("a.blk.0.ln1.weight", &[64], 1);
        b.add_f16_tensor("mm.a.input_projection.weight", &[64, out_dim as u64], 2);
    }
    b.add_f16_tensor("mm.input_projection.weight", &[64, out_dim as u64], 10);
    b.add_f32_tensor("v.blk.0.ln1.weight", &[64], 11);
    b.add_bf16_tensor("v.blk.0.attn_q.weight", &[64, 64], 12); // Google's own mmproj files are BF16
    b.add_f16_tensor("v.patch_embd.weight", &[16, 16, 3, 64], 13);
    let pos_dims: &[u64] = if projector == "gemma4v" { &[64, 8, 2] } else { &[64, 16] };
    if pos_overflow {
        let n: usize = pos_dims.iter().map(|&d| d as usize).product();
        let mut vals = vec![1.0f32; n];
        vals[0] = 100_000.0; // overflows f16 max (65504)
        b.add_f32_tensor_vals("v.position_embd.weight", pos_dims, &vals);
    } else {
        b.add_f32_tensor("v.position_embd.weight", pos_dims, 14);
    }
    b.write_to(path);
}

#[test]
fn pack_file_with_vision_roundtrip_gemma4_and_qwen35() {
    let gemma_txt = test_tmp_file("vis_rt_gemma_txt.gguf");
    let gemma_vis = test_tmp_file("vis_rt_gemma_vis.gguf");
    let gemma_vis_ovf = test_tmp_file("vis_rt_gemma_vis_ovf.gguf");
    let gemma_out = test_tmp_file("vis_rt_gemma.aegon");
    let gemma_out_ovf = test_tmp_file("vis_rt_gemma_ovf.aegon");
    let gemma_out_txt = test_tmp_file("vis_rt_gemma_txt.aegon");

    build_tiny_gemma4_gguf(&gemma_txt);
    build_tiny_vision_gguf(&gemma_vis, "gemma4v", 512, false, true);
    build_tiny_vision_gguf(&gemma_vis_ovf, "gemma4v", 512, true, false);

    // Text-only pack has no vision block.
    pack_file(&gemma_txt, &gemma_out_txt, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
    let ws_txt = WeightSource::open(&gemma_out_txt).unwrap();
    assert!(VisionWeights::from_model(&ws_txt).unwrap().is_none());

    // Gemma 4 + Gemma vision round-trip (position_embd downcast to F16, audio excluded).
    let mut events = Vec::new();
    let summary = pack_file_with_vision(
        &gemma_txt,
        Some(&gemma_vis),
        &gemma_out,
        &PackOptions::new(PackProfile::Q4),
        &mut |p| {
            events.push(p);
            true
        },
    )
    .unwrap();
    assert_progress_monotonic_to_one(&events);
    assert!(events.iter().any(|e| e.stage.starts_with("Packing vision")));
    assert!(summary.stats.f16_tensors >= 4);

    let src_vw = VisionWeights::open_gguf(&gemma_vis).unwrap();
    let ws = WeightSource::open(&gemma_out).unwrap();
    let _ = ws.load_gemma4_config().unwrap();
    let packed_vw = VisionWeights::from_model(&ws).unwrap().expect("embedded vision");
    assert_eq!(packed_vw.cfg, src_vw.cfg);
    assert_eq!(packed_vw.tensor_names(), src_vw.tensor_names());
    assert!(!packed_vw.has_tensor("a.blk.0.ln1.weight"));
    assert!(!packed_vw.has_tensor("mm.a.input_projection.weight"));
    for name in src_vw.tensor_names() {
        assert_eq!(packed_vw.dims(&name).unwrap(), src_vw.dims(&name).unwrap(), "{name}");
        if name == "v.position_embd.weight" {
            let (_, is_f16) = packed_vw.raw(&name).unwrap();
            assert!(is_f16, "position_embd should downcast to F16");
            let src_vals = src_vw.tensor_f32(&name).unwrap();
            let dst_vals = packed_vw.tensor_f32(&name).unwrap();
            assert_eq!(src_vals.len(), dst_vals.len());
            let max_abs = src_vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let max_err = src_vals
                .iter()
                .zip(dst_vals.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-3 * max_abs);
        } else {
            assert_eq!(packed_vw.raw(&name).unwrap(), src_vw.raw(&name).unwrap(), "{name}");
            assert_eq!(packed_vw.tensor_f32(&name).unwrap(), src_vw.tensor_f32(&name).unwrap(), "{name}");
        }
    }

    // Overflowing v.position_embd.weight stays F32 byte-for-byte.
    pack_file_with_vision(
        &gemma_txt,
        Some(&gemma_vis_ovf),
        &gemma_out_ovf,
        &PackOptions::new(PackProfile::Q4),
        &mut |_| true,
    )
    .unwrap();
    let src_ovf = VisionWeights::open_gguf(&gemma_vis_ovf).unwrap();
    let ws_ovf = WeightSource::open(&gemma_out_ovf).unwrap();
    let packed_ovf = VisionWeights::from_model(&ws_ovf).unwrap().unwrap();
    let (bytes, is_f16) = packed_ovf.raw("v.position_embd.weight").unwrap();
    assert!(!is_f16, "overflowing position_embd must remain F32");
    assert_eq!(bytes, src_ovf.raw("v.position_embd.weight").unwrap().0);

    // Qwen3.5 + Qwen vision round-trip.
    let qwen_txt = test_tmp_file("vis_rt_qwen_txt.gguf");
    let qwen_vis = test_tmp_file("vis_rt_qwen_vis.gguf");
    let qwen_out = test_tmp_file("vis_rt_qwen.aegon");
    build_tiny_qwen35_gguf(&qwen_txt);
    build_tiny_vision_gguf(&qwen_vis, "qwen3vl_merger", 512, false, false);

    let mut q_events = Vec::new();
    pack_file_with_vision(
        &qwen_txt,
        Some(&qwen_vis),
        &qwen_out,
        &PackOptions::new(PackProfile::Q4),
        &mut |p| {
            q_events.push(p);
            true
        },
    )
    .unwrap();
    assert_progress_monotonic_to_one(&q_events);

    let src_qvw = VisionWeights::open_gguf(&qwen_vis).unwrap();
    let qws = WeightSource::open(&qwen_out).unwrap();
    let _ = qws.load_qwen35_config().unwrap();
    let packed_qvw = VisionWeights::from_model(&qws).unwrap().expect("embedded qwen vision");
    assert_eq!(packed_qvw.cfg, src_qvw.cfg);
    assert_eq!(packed_qvw.tensor_names(), src_qvw.tensor_names());
    for name in src_qvw.tensor_names() {
        assert_eq!(packed_qvw.dims(&name).unwrap(), src_qvw.dims(&name).unwrap());
        if name == "v.position_embd.weight" {
            assert!(packed_qvw.raw(&name).unwrap().1);
        } else {
            assert_eq!(packed_qvw.raw(&name).unwrap(), src_qvw.raw(&name).unwrap());
        }
    }

    for p in [
        gemma_txt,
        gemma_vis,
        gemma_vis_ovf,
        gemma_out,
        gemma_out_ovf,
        gemma_out_txt,
        qwen_txt,
        qwen_vis,
        qwen_out,
    ] {
        let _ = std::fs::remove_file(&p);
    }
}

#[test]
fn pack_file_with_vision_rejects_mismatches_before_writing() {
    let gemma_txt = test_tmp_file("vis_err_gemma_txt.gguf");
    let qwen_txt = test_tmp_file("vis_err_qwen_txt.gguf");
    let moe_txt = test_tmp_file("vis_err_moe_txt.gguf");
    let gemma_vis_512 = test_tmp_file("vis_err_gemma_512.gguf");
    let gemma_vis_256 = test_tmp_file("vis_err_gemma_256.gguf");
    let qwen_vis_512 = test_tmp_file("vis_err_qwen_512.gguf");
    let out = test_tmp_file("vis_err_out.aegon");

    build_tiny_gemma4_gguf(&gemma_txt);
    build_tiny_qwen35_gguf(&qwen_txt);
    build_tiny_qwen4_moe_gguf(&moe_txt);
    build_tiny_vision_gguf(&gemma_vis_512, "gemma4v", 512, false, false);
    build_tiny_vision_gguf(&gemma_vis_256, "gemma4v", 256, false, false);
    build_tiny_vision_gguf(&qwen_vis_512, "qwen3vl_merger", 512, false, false);

    for (txt, vis) in [
        (&gemma_txt, &qwen_vis_512),
        (&qwen_txt, &gemma_vis_512),
        (&gemma_txt, &gemma_vis_256),
        (&moe_txt, &qwen_vis_512),
    ] {
        let err = pack_file_with_vision(
            txt,
            Some(vis),
            &out,
            &PackOptions::new(PackProfile::Q4),
            &mut |_| true,
        )
        .unwrap_err();
        assert!(matches!(err, PackError::Format(_)), "expected Format error, got {err:?}");
        assert!(!out.exists());
        assert!(!tmp_path_for(&out).exists());
    }

    let missing = test_tmp_file("does_not_exist_mmproj.gguf");
    let err = pack_file_with_vision(
        &gemma_txt,
        Some(&missing),
        &out,
        &PackOptions::new(PackProfile::Q4),
        &mut |_| true,
    )
    .unwrap_err();
    assert!(matches!(err, PackError::Io(_)), "expected Io error, got {err:?}");
    assert!(!out.exists());
    assert!(!tmp_path_for(&out).exists());

    for p in [gemma_txt, qwen_txt, moe_txt, gemma_vis_512, gemma_vis_256, qwen_vis_512, out] {
        let _ = std::fs::remove_file(&p);
    }
}

#[test]
fn pack_file_with_vision_cancel_during_vision_deletes_tmp() {
    let gemma_txt = test_tmp_file("vis_cancel_txt.gguf");
    let gemma_vis = test_tmp_file("vis_cancel_vis.gguf");
    let out = test_tmp_file("vis_cancel_out.aegon");
    let tmp = tmp_path_for(&out);

    build_tiny_gemma4_gguf(&gemma_txt);
    build_tiny_vision_gguf(&gemma_vis, "gemma4v", 512, false, false);

    let mut saw_vision = false;
    let err = pack_file_with_vision(
        &gemma_txt,
        Some(&gemma_vis),
        &out,
        &PackOptions::new(PackProfile::Q4),
        &mut |p| {
            if p.stage.starts_with("Packing vision") {
                saw_vision = true;
                return false;
            }
            true
        },
    )
    .unwrap_err();

    assert_eq!(err, PackError::Cancelled);
    assert!(saw_vision, "expected cancellation during vision stage");
    assert!(!out.exists());
    assert!(!tmp.exists(), ".tmp must be deleted when cancelled during vision packing");

    let _ = std::fs::remove_file(&gemma_txt);
    let _ = std::fs::remove_file(&gemma_vis);
}

fn write_synthetic_calib_dir(
    dir: &Path,
    layers: usize,
    hidden: usize,
    experts: usize,
    topk: usize,
    doc_lens: &[usize],
) {
    std::fs::create_dir_all(dir).unwrap();
    let tokens: usize = doc_lens.iter().sum();
    let doc_lens_str = doc_lens
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let meta = format!(
        "version=1\nmodel=synthetic.gguf\nhidden={hidden}\nlayers={layers}\ntopk={topk}\nexperts={experts}\ntokens={tokens}\ndocs={}\ndoc_lens={doc_lens_str}\n",
        doc_lens.len()
    );
    std::fs::write(dir.join("meta.txt"), meta).unwrap();

    let mut st = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_norm = || -> f32 {
        let mut u = || -> f32 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (((st >> 40) as u32) as f32 + 1.0) / ((1u32 << 24) as f32 + 1.0)
        };
        let u1 = u();
        let u2 = u();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    };

    let rank = (hidden / 4).max(4);
    for l in 0..layers {
        // Correlated low-rank + noise basis so Hessian has strong off-diagonal structure
        let basis: Vec<f32> = (0..rank * hidden).map(|_| next_norm()).collect();
        let mut x_bytes = Vec::with_capacity(tokens * hidden * 2);
        let mut eids = Vec::with_capacity(tokens * topk);
        let mut w_bytes = Vec::with_capacity(tokens * topk * 2);
        for t in 0..tokens {
            let z: Vec<f32> = (0..rank).map(|_| next_norm()).collect();
            for c in 0..hidden {
                let mut s = 0.0f32;
                for k in 0..rank {
                    s += z[k] * basis[k * hidden + c];
                }
                let val = s / (rank as f32).sqrt() + 0.05 * next_norm();
                x_bytes.extend_from_slice(&f32_to_f16(val).to_le_bytes());
            }
            let mut sum_w = 0.0f32;
            let mut rw = Vec::with_capacity(topk);
            for k in 0..topk {
                let eid = ((t * 3 + k * 7 + l) % experts) as u8;
                eids.push(eid);
                let v = 1.0f32 / ((k + 1) as f32);
                rw.push(v);
                sum_w += v;
            }
            for v in rw {
                w_bytes.extend_from_slice(&f32_to_f16(v / sum_w).to_le_bytes());
            }
        }
        std::fs::write(dir.join(format!("layer{l:02}.x.f16")), &x_bytes).unwrap();
        std::fs::write(dir.join(format!("layer{l:02}.eid.u8")), &eids).unwrap();
        std::fs::write(dir.join(format!("layer{l:02}.w.f16")), &w_bytes).unwrap();
    }
}

#[test]
fn pack_file_qwen4_moe_without_calib_is_byte_identical() {
    let gguf = test_tmp_file("qwen4_moe_nocalib.gguf");
    build_tiny_qwen4_moe_gguf(&gguf);
    let out_a = test_tmp_file("qwen4_moe_nocalib_a.aegon");
    let out_b = test_tmp_file("qwen4_moe_nocalib_b.aegon");

    let opts = PackOptions::new(PackProfile::Q2M);
    assert!(opts.calib_dir.is_none());
    pack_file(&gguf, &out_a, &opts, &mut |_| true).unwrap();
    pack_file(&gguf, &out_b, &opts, &mut |_| true).unwrap();

    let bytes_a = std::fs::read(&out_a).unwrap();
    let bytes_b = std::fs::read(&out_b).unwrap();
    assert_eq!(bytes_a, bytes_b, "non-calib packing must be deterministic and byte-identical");

    // Independently verify expert 0 of layer 0 matches direct Hadamard + quantize_row_q2_g32_mse
    let src = WeightSource::open(&gguf).unwrap();
    let dst = WeightSource::open(&out_a).unwrap();
    let exp0 = dst.aegon_q2g32_expert(0, 0).unwrap();
    let g_bytes = q2_g32_total_bytes(64, 64);
    let g_sc_off = q2_g32_scales_offset(64, 64);
    let mut expected_g = vec![0u8; g_bytes];
    let view = src.expert_matrix("blk.0.ffn_gate_exps.weight", 0).unwrap();
    let TensorView::Gguf { ggml_type, bytes, rows, cols } = view else {
        panic!("expected gguf");
    };
    let row_in = ggml_type.row_bytes(cols).unwrap();
    let (qs_all, sc_rest) = expected_g.split_at_mut(g_sc_off);
    let mut row_f32 = vec![0.0f32; cols];
    let mut sc_tmp = vec![0u16; cols / 32];
    for r in 0..rows {
        dequantize_gguf_row(ggml_type, &bytes[r * row_in..(r + 1) * row_in], &mut row_f32).unwrap();
        fwht_inplace(&mut row_f32, 6);
        quantize_row_q2_g32_mse(&row_f32, &mut qs_all[r * (cols / 4)..(r + 1) * (cols / 4)], &mut sc_tmp);
        for (g, &h) in sc_tmp.iter().enumerate() {
            sc_rest[r * (cols / 32) * 2 + g * 2..r * (cols / 32) * 2 + g * 2 + 2]
                .copy_from_slice(&h.to_le_bytes());
        }
    }
    assert_eq!(&exp0[..g_bytes], &expected_g[..]);

    for p in [gguf, out_a, out_b] {
        let _ = std::fs::remove_file(&p);
    }
}

fn write_minimal_safetensors(path: &Path, tensors: &[(&str, &str, Vec<u64>, &[u8])]) {
    let mut hdr_entries = Vec::new();
    let mut off = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        let end = off + bytes.len();
        let sh: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        hdr_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
            sh.join(",")
        ));
        off = end;
    }
    let hdr = format!("{{{}}}", hdr_entries.join(","));
    let hdr_bytes = hdr.as_bytes();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + off);
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr_bytes);
    for (_, _, _, bytes) in tensors {
        out.extend_from_slice(bytes);
    }
    std::fs::write(path, out).unwrap();
}

fn write_minimal_hf_byte_tokenizer(path: &Path) {
    let mut vocab_entries = Vec::new();
    for b in 0u8..=255 {
        let ch = match b {
            b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => b as char,
            _ => {
                let mut n = 0u32;
                for x in 0..b {
                    if !matches!(x, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                        n += 1;
                    }
                }
                char::from_u32(256 + n).unwrap()
            }
        };
        let s = match ch {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            c => c.to_string(),
        };
        vocab_entries.push(format!("\"{s}\":{b}"));
    }
    let json = format!(
        r#"{{
                "normalizer": null,
                "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}},
                "added_tokens": [
                    {{"id": 256, "content": "<|im_start|>", "special": true}},
                    {{"id": 257, "content": "<|im_end|>", "special": true}}
                ],
                "model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}
            }}"#,
        vocab_entries.join(",")
    );
    std::fs::write(path, json).unwrap();
}

fn build_tiny_hf_gqa_dir(dir: &Path, config_json: &str, sharded: bool, extra_bias: bool) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), config_json).unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id": [257, 258]}"#,
    )
    .unwrap();
    write_minimal_hf_byte_tokenizer(&dir.join("tokenizer.json"));

    let vocab = 260usize;
    let hs = 64usize;
    let inter = 128usize;
    let kv_dim = 32usize;
    let mk_bf16 = |n: usize, seed: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|i| {
                let v = (((i + seed) % 17) as f32 - 8.0) * 0.05;
                f32_to_bf16(v).to_le_bytes()
            })
            .collect()
    };
    let norm_one = |n: usize| -> Vec<u8> {
        (0..n).flat_map(|_| f32_to_bf16(1.0).to_le_bytes()).collect()
    };

    let emb = mk_bf16(vocab * hs, 1);
    let lm = mk_bf16(vocab * hs, 2);
    let fnorm = norm_one(hs);
    let n1 = norm_one(hs);
    let n2 = norm_one(hs);
    let q = mk_bf16(hs * hs, 3);
    let k = mk_bf16(kv_dim * hs, 4);
    let v = mk_bf16(kv_dim * hs, 5);
    let o = mk_bf16(hs * hs, 6);
    let gate = mk_bf16(inter * hs, 7);
    let up = mk_bf16(inter * hs, 8);
    let down = mk_bf16(hs * inter, 9);
    let bias = mk_bf16(hs, 10);

    if sharded {
        let s1_name = "model-00001-of-00002.safetensors";
        let s2_name = "model-00002-of-00002.safetensors";
        let s1_tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = vec![
            ("model.embed_tokens.weight", "BF16", vec![vocab as u64, hs as u64], &emb),
            ("model.norm.weight", "BF16", vec![hs as u64], &fnorm),
            ("model.layers.0.input_layernorm.weight", "BF16", vec![hs as u64], &n1),
            ("model.layers.0.post_attention_layernorm.weight", "BF16", vec![hs as u64], &n2),
            ("model.layers.0.self_attn.q_proj.weight", "BF16", vec![hs as u64, hs as u64], &q),
            ("model.layers.0.self_attn.k_proj.weight", "BF16", vec![kv_dim as u64, hs as u64], &k),
            ("model.layers.0.self_attn.v_proj.weight", "BF16", vec![kv_dim as u64, hs as u64], &v),
            ("model.layers.0.self_attn.o_proj.weight", "BF16", vec![hs as u64, hs as u64], &o),
        ];
        let mut s2_tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = vec![
            ("lm_head.weight", "BF16", vec![vocab as u64, hs as u64], &lm),
            ("model.layers.0.mlp.gate_proj.weight", "BF16", vec![inter as u64, hs as u64], &gate),
            ("model.layers.0.mlp.up_proj.weight", "BF16", vec![inter as u64, hs as u64], &up),
            ("model.layers.0.mlp.down_proj.weight", "BF16", vec![hs as u64, inter as u64], &down),
        ];
        if extra_bias {
            s2_tensors.push(("model.layers.0.self_attn.q_proj.bias", "BF16", vec![hs as u64], &bias));
        }
        write_minimal_safetensors(&dir.join(s1_name), &s1_tensors);
        write_minimal_safetensors(&dir.join(s2_name), &s2_tensors);
        let mut wm = Vec::new();
        for (name, _, _, _) in &s1_tensors {
            wm.push(format!("\"{name}\":\"{s1_name}\""));
        }
        for (name, _, _, _) in &s2_tensors {
            wm.push(format!("\"{name}\":\"{s2_name}\""));
        }
        let idx = format!("{{\"weight_map\":{{{}}}}}", wm.join(","));
        std::fs::write(dir.join("model.safetensors.index.json"), idx).unwrap();
    } else {
        let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = vec![
            ("model.embed_tokens.weight", "BF16", vec![vocab as u64, hs as u64], &emb),
            ("lm_head.weight", "BF16", vec![vocab as u64, hs as u64], &lm),
            ("model.norm.weight", "BF16", vec![hs as u64], &fnorm),
            ("model.layers.0.input_layernorm.weight", "BF16", vec![hs as u64], &n1),
            ("model.layers.0.post_attention_layernorm.weight", "BF16", vec![hs as u64], &n2),
            ("model.layers.0.self_attn.q_proj.weight", "BF16", vec![hs as u64, hs as u64], &q),
            ("model.layers.0.self_attn.k_proj.weight", "BF16", vec![kv_dim as u64, hs as u64], &k),
            ("model.layers.0.self_attn.v_proj.weight", "BF16", vec![kv_dim as u64, hs as u64], &v),
            ("model.layers.0.self_attn.o_proj.weight", "BF16", vec![hs as u64, hs as u64], &o),
            ("model.layers.0.mlp.gate_proj.weight", "BF16", vec![inter as u64, hs as u64], &gate),
            ("model.layers.0.mlp.up_proj.weight", "BF16", vec![inter as u64, hs as u64], &up),
            ("model.layers.0.mlp.down_proj.weight", "BF16", vec![hs as u64, inter as u64], &down),
        ];
        write_minimal_safetensors(&dir.join("model-00000-of-00001.safetensors"), &tensors);
    }
}

#[test]
fn pack_hf_granite_sharded_and_llama_single_shard_and_bf16() {
    let granite_cfg = r#"{
            "model_type": "granite",
            "vocab_size": 260,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
            "attention_multiplier": 0.0625,
            "embedding_multiplier": 1.0,
            "residual_multiplier": 1.0,
            "logits_scaling": 1.0,
            "attention_bias": false,
            "mlp_bias": false,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "bos_token_id": 256,
            "eos_token_id": 257
        }"#;
    let dir = test_tmp_file("hf_granite_sharded");
    let out_q4 = test_tmp_file("hf_granite_sharded_q4.aegon");
    let out_bf16 = test_tmp_file("hf_granite_sharded_bf16.aegon");
    build_tiny_hf_gqa_dir(&dir, granite_cfg, true, false);

    let sum_q4 = pack_file(&dir, &out_q4, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
    assert_eq!(sum_q4.arch, ModelArch::GqaDense);
    let ws = WeightSource::open(&out_q4).unwrap();
    assert_eq!(ws.arch(), ModelArch::GqaDense);
    let cfg = ws.load_qwen35_config().unwrap();
    assert_eq!(cfg.head_dim, 16);
    assert_eq!(cfg.rotary_dim, 16);
    assert_eq!(cfg.full_attention_interval, 1);
    assert!(!cfg.qk_norm);
    assert!(!cfg.gated_attention);
    assert_eq!(cfg.attention_scale, 0.0625);
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert_eq!(cfg.eos_token_ids, vec![257, 258]);
    assert!(!ws.has_tensor("blk.0.attn_q_norm.weight"));
    assert!(ws.has_tensor("output.weight"));

    // BF16 profile keeps exact raw BF16 bytes and exposes TensorView::Gguf(BF16)
    let sum_bf16 = pack_file(&dir, &out_bf16, &PackOptions::new(PackProfile::Bf16), &mut |_| true).unwrap();
    assert_eq!(sum_bf16.arch, ModelArch::GqaDense);
    assert_eq!(sum_bf16.stats.bf16_tensors, 9); // embed + lm_head + 7 trunk
    let ws_bf16 = WeightSource::open(&out_bf16).unwrap();
    assert!(matches!(
        ws_bf16.matrix("blk.0.attn_q.weight").unwrap(),
        TensorView::Gguf { ggml_type: crate::gguf::GgmlType::BF16, rows: 64, cols: 64, .. }
    ));
    assert!(matches!(
        ws_bf16.matrix("token_embd.weight").unwrap(),
        TensorView::Gguf { ggml_type: crate::gguf::GgmlType::BF16, rows: 260, cols: 64, .. }
    ));

    // Single-shard model-00000-of-00001.safetensors without index.json (Llama)
    let llama_cfg = r#"{
            "model_type": "llama",
            "vocab_size": 260,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "bos_token_id": 0,
            "eos_token_id": [1, 257]
        }"#;
    let dir2 = test_tmp_file("hf_llama_single");
    let out2 = test_tmp_file("hf_llama_single.aegon");
    build_tiny_hf_gqa_dir(&dir2, llama_cfg, false, false);
    let sum2 = pack_file(&dir2, &out2, &PackOptions::new(PackProfile::Q3M), &mut |_| true).unwrap();
    assert_eq!(sum2.arch, ModelArch::GqaDense);
    let ws2 = WeightSource::open(&out2).unwrap();
    let cfg2 = ws2.load_qwen35_config().unwrap();
    assert_eq!(cfg2.eos_token_ids, vec![1, 257, 258]);
    assert_eq!(cfg2.attention_scale, Qwen35Config::default_attention_scale(16));

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir2);
    let _ = std::fs::remove_file(&out_q4);
    let _ = std::fs::remove_file(&out_bf16);
    let _ = std::fs::remove_file(&out2);
}

#[test]
fn pack_hf_gqa_rejects_unsupported_config_options() {
    let base = |extra: &str| {
        format!(
            r#"{{
                    "model_type": "granite",
                    "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
                    "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
                    "rms_norm_eps": 1e-5, "rope_theta": 10000000, "hidden_act": "silu",
                    {extra}
                    "tie_word_embeddings": false
                }}"#
        )
    };
    let bad_configs = [
        base(r#""embedding_multiplier": 12.0,"#),
        base(r#""residual_multiplier": 0.22,"#),
        base(r#""logits_scaling": 16.0,"#),
        base(r#""attention_bias": true,"#),
        base(r#""mlp_bias": true,"#),
        base(r#""rope_parameters": {"rope_theta": 10000000, "rope_type": "yarn"},"#),
        base(r#""rope_scaling": {"rope_type": "llama3", "factor": 8.0},"#),
        r#"{
                "model_type": "llama", "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
                "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6, "rope_theta": 5000000, "hidden_act": "gelu"
            }"#
        .to_string(),
    ];

    let dir = test_tmp_file("hf_gqa_reject");
    let out = test_tmp_file("hf_gqa_reject.aegon");
    for (i, cfg) in bad_configs.iter().enumerate() {
        build_tiny_hf_gqa_dir(&dir, cfg, true, false);
        let err = pack_file(&dir, &out, &PackOptions::new(PackProfile::Q4), &mut |_| true)
            .expect_err(&format!("case {i} must be rejected"));
        assert!(matches!(err, PackError::Format(_)), "case {i}: {err:?}");
        assert!(!out.exists());
    }

    // Also reject unexpected bias tensor even when config doesn't set attention_bias=true
    build_tiny_hf_gqa_dir(&dir, &base(""), true, true);
    let err = pack_file(&dir, &out, &PackOptions::new(PackProfile::Q4), &mut |_| true)
        .expect_err("bias tensor must be rejected");
    assert!(matches!(err, PackError::Format(_)), "{err:?}");

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(&out);
}

#[test]
fn repack_synthetic_qwen35_and_gemma4_is_byte_identical() {
    let qwen_src = test_tmp_file("det_qwen.gguf");
    let qwen_a = test_tmp_file("det_qwen_a.aegon");
    let qwen_b = test_tmp_file("det_qwen_b.aegon");
    build_tiny_qwen35_gguf(&qwen_src);
    pack_file(&qwen_src, &qwen_a, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
    pack_file(&qwen_src, &qwen_b, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
    assert_eq!(std::fs::read(&qwen_a).unwrap(), std::fs::read(&qwen_b).unwrap());

    let gemma_src = test_tmp_file("det_gemma.gguf");
    let gemma_a = test_tmp_file("det_gemma_a.aegon");
    let gemma_b = test_tmp_file("det_gemma_b.aegon");
    build_tiny_gemma4_gguf(&gemma_src);
    pack_file(&gemma_src, &gemma_a, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
    pack_file(&gemma_src, &gemma_b, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
    assert_eq!(std::fs::read(&gemma_a).unwrap(), std::fs::read(&gemma_b).unwrap());

    for p in [qwen_src, qwen_a, qwen_b, gemma_src, gemma_a, gemma_b] {
        let _ = std::fs::remove_file(&p);
    }
}

#[test]
fn pack_file_qwen4_moe_with_synthetic_calib_gptq_and_report() {
    // Build a synthetic Qwen4 MoE GGUF with realistic Gaussian expert weights (hs=128, moe_inter=128)
    let gguf = test_tmp_file("qwen4_moe_gptq.gguf");
    let hs = 128usize;
    let moe_inter = 128usize;
    let n_layers = 2usize;
    let n_experts = 4usize;
    let topk = 2usize;
    let mut b = TestGgufBuilder::new();
    b.kv_str("general.architecture", "qwen4exp");
    b.kv_u32("qwen4exp.block_count", n_layers as u32);
    b.kv_u32("qwen4exp.embedding_length", hs as u32);
    b.kv_bool_array("qwen4exp.attention.recurrent_layers", &[true, false]);
    b.kv_u32("qwen4exp.expert_count", n_experts as u32);
    b.kv_u32("qwen4exp.expert_used_count", topk as u32);
    b.kv_u32("qwen4exp.expert_feed_forward_length", moe_inter as u32);
    b.kv_u32("qwen4exp.expert_shared_feed_forward_length", moe_inter as u32);
    b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<|im_end|>", "moe", "test"]);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);

    let mut st = 0x1234_5678_9abc_def1u64;
    let mut gen_gauss = |n: usize, scale: f32| -> Vec<f32> {
        let mut u = || -> f32 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (((st >> 40) as u32) as f32 + 1.0) / ((1u32 << 24) as f32 + 1.0)
        };
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            let r = (-2.0 * u().ln()).sqrt();
            let th = 2.0 * std::f32::consts::PI * u();
            v.push(r * th.cos() * scale);
            if v.len() < n {
                v.push(r * th.sin() * scale);
            }
        }
        v
    };

    b.add_f32_tensor("token_embd.weight", &[hs as u64, 4], 1);
    b.add_f32_tensor("output.weight", &[hs as u64, 4], 2);
    b.add_f32_tensor("output_hc_norm.weight", &[hs as u64], 3);
    b.add_f32_tensor("output_hc_down.weight", &[hs as u64, 64], 4);
    b.add_f32_tensor("output_hc_up.weight", &[64, hs as u64], 5);
    for l in 0..n_layers {
        let s = 700 + (l as u32) * 30;
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_norm.weight"), &[hs as u64], s);
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_down_inject.weight"), &[hs as u64, 64], s + 1);
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_up.weight"), &[64, hs as u64], s + 2);
        if l == 0 {
            b.add_f32_tensor(&format!("blk.{l}.attn_qkv_gate.weight"), &[hs as u64, hs as u64], s + 3);
            b.add_f32_tensor(&format!("blk.{l}.ssm_beta_alpha.weight"), &[32], s + 4);
            b.add_f32_tensor(&format!("blk.{l}.ssm_out.weight"), &[hs as u64, hs as u64], s + 5);
            b.add_f32_tensor(&format!("blk.{l}.ssm_conv1d.weight"), &[32], s + 6);
            b.add_f32_tensor(&format!("blk.{l}.ssm_a"), &[8], s + 7);
            b.add_f32_tensor(&format!("blk.{l}.ssm_dt.bias"), &[8], s + 8);
            b.add_f32_tensor(&format!("blk.{l}.ssm_norm.weight"), &[32], s + 9);
        } else {
            b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[hs as u64, hs as u64], s + 3);
            b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[hs as u64, hs as u64], s + 4);
            b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[hs as u64, hs as u64], s + 5);
            b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[hs as u64, hs as u64], s + 6);
            b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[32], s + 7);
            b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[32], s + 8);
        }
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_norm.weight"), &[hs as u64], s + 10);
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_down_inject.weight"), &[hs as u64, 64], s + 11);
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_up.weight"), &[64, hs as u64], s + 12);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[hs as u64], s + 13);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), &[hs as u64], s + 14);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &[hs as u64, moe_inter as u64], s + 15);
        b.add_f32_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &[hs as u64, moe_inter as u64], s + 16);
        b.add_f32_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &[moe_inter as u64, hs as u64], s + 17);
        let wg = gen_gauss(hs * moe_inter * n_experts, 0.08);
        let wu = gen_gauss(hs * moe_inter * n_experts, 0.08);
        let wd = gen_gauss(moe_inter * hs * n_experts, 0.08);
        b.add_f32_tensor_vals(&format!("blk.{l}.ffn_gate_exps.weight"), &[hs as u64, moe_inter as u64, n_experts as u64], &wg);
        b.add_f32_tensor_vals(&format!("blk.{l}.ffn_up_exps.weight"), &[hs as u64, moe_inter as u64, n_experts as u64], &wu);
        b.add_f32_tensor_vals(&format!("blk.{l}.ffn_down_exps.weight"), &[moe_inter as u64, hs as u64, n_experts as u64], &wd);
    }
    b.write_to(&gguf);

    let calib_dir = test_tmp_file("qwen4_moe_calib_dir");
    write_synthetic_calib_dir(&calib_dir, n_layers, hs, n_experts, topk, &[128, 128, 128, 128, 128]);

    for use_g64 in [false, true] {
        let tag = if use_g64 { "g64" } else { "g32" };
        let out_rtn = test_tmp_file(&format!("qwen4_moe_rtn_{tag}.aegon"));
        let out_gptq = test_tmp_file(&format!("qwen4_moe_gptq_{tag}.aegon"));
        let report_path = test_tmp_file(&format!("qwen4_moe_gptq_{tag}_report.json"));

        let mut opts_rtn = PackOptions::new(PackProfile::Q2M);
        opts_rtn.moe_q2_g64 = use_g64;
        let sum_rtn = pack_file(&gguf, &out_rtn, &opts_rtn, &mut |_| true).unwrap();

        let mut opts_gptq = opts_rtn.clone();
        opts_gptq.calib_dir = Some(calib_dir.clone());
        opts_gptq.calib_report = Some(report_path.clone());
        let sum_gptq = pack_file(&gguf, &out_gptq, &opts_gptq, &mut |_| true).unwrap();

        // Exact same archive byte size, stats, and Hadamard flags
        assert_eq!(sum_gptq.output_bytes, sum_rtn.output_bytes);
        assert_eq!(sum_gptq.stats, sum_rtn.stats);

        let ws = WeightSource::open(&out_gptq).unwrap();
        assert_eq!(ws.arch(), ModelArch::Qwen4Moe);
        let exps_tensor = if use_g64 { "blk.0.exps_q2g64" } else { "blk.0.exps_q2g32" };
        assert_eq!(ws.hadamard_log2(exps_tensor), 6);

        // Verify JSON report parses and GPTQ reduces held-out output error
        let rep_str = std::fs::read_to_string(&report_path).unwrap();
        let rep_json = parse_json(rep_str.as_bytes()).unwrap();
        assert_eq!(rep_json.get("split").and_then(|v| v.as_str()), Some("holdout"));
        assert_eq!(rep_json.get("fit_tokens").and_then(|v| v.as_u64()), Some(512));
        assert_eq!(rep_json.get("eval_tokens").and_then(|v| v.as_u64()), Some(128));
        let layers = rep_json.get("layers").and_then(|v| v.as_arr()).unwrap();
        assert_eq!(layers.len(), n_layers);
        let totals = rep_json.get("totals").unwrap();
        for proj in ["gate", "up", "down", "ffn_e2e"] {
            let rtn = totals.get(&format!("{proj}_rtn")).and_then(|v| v.as_f64()).unwrap();
            let gptq = totals.get(&format!("{proj}_gptq")).and_then(|v| v.as_f64()).unwrap();
            assert!(
                gptq < rtn,
                "{tag} {proj}: expected GPTQ ({gptq:.6}) < RTN ({rtn:.6})"
            );
        }

        // Also test --calib-all-tokens (no report, fits all 640 tokens)
        let out_all = test_tmp_file(&format!("qwen4_moe_gptq_all_{tag}.aegon"));
        let mut opts_all = opts_rtn.clone();
        opts_all.calib_dir = Some(calib_dir.clone());
        opts_all.calib_holdout = Some(false);
        let sum_all = pack_file(&gguf, &out_all, &opts_all, &mut |_| true).unwrap();
        assert_eq!(sum_all.output_bytes, sum_rtn.output_bytes);

        for p in [out_rtn, out_gptq, out_all, report_path] {
            let _ = std::fs::remove_file(&p);
        }
    }

    let _ = std::fs::remove_file(&gguf);
    let _ = std::fs::remove_dir_all(&calib_dir);
}

#[test]
fn pack_file_qwen4_moe_mixed_precision_roundtrip_and_report() {
    let gguf = test_tmp_file("qwen4_moe_s3mix.gguf");
    let hs = 128usize;
    let moe_inter = 128usize;
    let n_layers = 2usize;
    let n_experts = 10usize;
    let topk = 2usize;
    let mut b = TestGgufBuilder::new();
    b.kv_str("general.architecture", "qwen4exp");
    b.kv_u32("qwen4exp.block_count", n_layers as u32);
    b.kv_u32("qwen4exp.embedding_length", hs as u32);
    b.kv_bool_array("qwen4exp.attention.recurrent_layers", &[true, false]);
    b.kv_u32("qwen4exp.expert_count", n_experts as u32);
    b.kv_u32("qwen4exp.expert_used_count", topk as u32);
    b.kv_u32("qwen4exp.expert_feed_forward_length", moe_inter as u32);
    b.kv_u32("qwen4exp.expert_shared_feed_forward_length", moe_inter as u32);
    b.kv_str_array("tokenizer.ggml.tokens", &["<pad>", "<|im_end|>", "moe", "test"]);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);

    let mut st = 0x5555_aaaa_1234_5679u64;
    let mut gen_gauss = |n: usize, scale: f32| -> Vec<f32> {
        let mut u = || -> f32 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (((st >> 40) as u32) as f32 + 1.0) / ((1u32 << 24) as f32 + 1.0)
        };
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            let r = (-2.0 * u().ln()).sqrt();
            let th = 2.0 * std::f32::consts::PI * u();
            v.push(r * th.cos() * scale);
            if v.len() < n {
                v.push(r * th.sin() * scale);
            }
        }
        v
    };

    b.add_f32_tensor("token_embd.weight", &[hs as u64, 4], 1);
    b.add_f32_tensor("output.weight", &[hs as u64, 4], 2);
    b.add_f32_tensor("output_hc_norm.weight", &[hs as u64], 3);
    b.add_f32_tensor("output_hc_down.weight", &[hs as u64, 64], 4);
    b.add_f32_tensor("output_hc_up.weight", &[64, hs as u64], 5);
    for l in 0..n_layers {
        let s = 900 + (l as u32) * 30;
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_norm.weight"), &[hs as u64], s);
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_down_inject.weight"), &[hs as u64, 64], s + 1);
        b.add_f32_tensor(&format!("blk.{l}.hc_attn_up.weight"), &[64, hs as u64], s + 2);
        if l == 0 {
            b.add_f32_tensor(&format!("blk.{l}.attn_qkv_gate.weight"), &[hs as u64, hs as u64], s + 3);
            b.add_f32_tensor(&format!("blk.{l}.ssm_beta_alpha.weight"), &[32], s + 4);
            b.add_f32_tensor(&format!("blk.{l}.ssm_out.weight"), &[hs as u64, hs as u64], s + 5);
            b.add_f32_tensor(&format!("blk.{l}.ssm_conv1d.weight"), &[32], s + 6);
            b.add_f32_tensor(&format!("blk.{l}.ssm_a"), &[8], s + 7);
            b.add_f32_tensor(&format!("blk.{l}.ssm_dt.bias"), &[8], s + 8);
            b.add_f32_tensor(&format!("blk.{l}.ssm_norm.weight"), &[32], s + 9);
        } else {
            b.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[hs as u64, hs as u64], s + 3);
            b.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[hs as u64, hs as u64], s + 4);
            b.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[hs as u64, hs as u64], s + 5);
            b.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[hs as u64, hs as u64], s + 6);
            b.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[32], s + 7);
            b.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[32], s + 8);
        }
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_norm.weight"), &[hs as u64], s + 10);
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_down_inject.weight"), &[hs as u64, 64], s + 11);
        b.add_f32_tensor(&format!("blk.{l}.hc_ffn_up.weight"), &[64, hs as u64], s + 12);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[hs as u64], s + 13);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), &[hs as u64], s + 14);
        b.add_f32_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &[hs as u64, moe_inter as u64], s + 15);
        b.add_f32_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &[hs as u64, moe_inter as u64], s + 16);
        b.add_f32_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &[moe_inter as u64, hs as u64], s + 17);
        // Make expert scales vary so both layers get mixed allocations
        let wg = gen_gauss(hs * moe_inter * n_experts, 0.08);
        let wu = gen_gauss(hs * moe_inter * n_experts, 0.08);
        let mut wd = gen_gauss(moe_inter * hs * n_experts, 0.08);
        // Boost expert 0 in layer 0 and expert 1 in layer 1 so they are clear Q3 winners
        let boost_e = if l == 0 { 0 } else { 1 };
        for v in &mut wd[boost_e * hs * moe_inter..(boost_e + 1) * hs * moe_inter] {
            *v *= 4.0;
        }
        b.add_f32_tensor_vals(&format!("blk.{l}.ffn_gate_exps.weight"), &[hs as u64, moe_inter as u64, n_experts as u64], &wg);
        b.add_f32_tensor_vals(&format!("blk.{l}.ffn_up_exps.weight"), &[hs as u64, moe_inter as u64, n_experts as u64], &wu);
        b.add_f32_tensor_vals(&format!("blk.{l}.ffn_down_exps.weight"), &[moe_inter as u64, hs as u64, n_experts as u64], &wd);
    }
    b.write_to(&gguf);

    let calib_dir = test_tmp_file("qwen4_moe_s3mix_calib");
    write_synthetic_calib_dir(&calib_dir, n_layers, hs, n_experts, topk, &[128, 128, 128, 128, 128]);

    let out_mix = test_tmp_file("qwen4_moe_s3mix.aegon");
    let out_mix_legacy = test_tmp_file("qwen4_moe_s3mix_legacy.aegon");
    let out_mix_repacked = test_tmp_file("qwen4_moe_s3mix_repacked.aegon");
    let rep_path = test_tmp_file("qwen4_moe_s3mix_report.json");

    // Reject --moe-mixed without --calib
    let mut bad_opts = PackOptions::new(PackProfile::Q2M);
    bad_opts.moe_mixed_budget = Some(1.00);
    assert!(matches!(
        pack_file(&gguf, &out_mix, &bad_opts, &mut |_| true),
        Err(PackError::InvalidArg(_))
    ));

    let mut opts = PackOptions::new(PackProfile::Q2M);
    opts.calib_dir = Some(calib_dir.clone());
    opts.calib_report = Some(rep_path.clone());
    opts.moe_mixed_budget = Some(1.00);
    opts.moe_mixed_pin_super = 2;
    opts.moe_mixed_layer_norm = true;

    let mut events = Vec::new();
    pack_file(&gguf, &out_mix, &opts, &mut |p| {
        events.push(p);
        true
    })
    .unwrap();
    assert_progress_monotonic_to_one(&events);

    // Also pack legacy (non-4K-aligned) mixed pack and verify repack_aegon_align_4k matches aligned pack byte-for-byte
    let mut opts_leg = opts.clone();
    opts_leg.align_experts_4k = false;
    opts_leg.calib_report = None;
    opts_leg.calib_holdout = Some(true);
    pack_file(&gguf, &out_mix_legacy, &opts_leg, &mut |_| true).unwrap();
    let rep_sum = repack_aegon_align_4k(&out_mix_legacy, &out_mix_repacked, true, false).unwrap();
    assert!(rep_sum.aligned_expert_tensors >= n_layers);
    assert_eq!(
        std::fs::read(&out_mix).unwrap(),
        std::fs::read(&out_mix_repacked).unwrap(),
        "4K-aligned mixed pack and repacked legacy mixed pack must be byte-identical"
    );

    let ws = WeightSource::open(&out_mix).unwrap();
    let ws_leg = WeightSource::open(&out_mix_legacy).unwrap();
    assert_eq!(ws.max_expert_bytes(), ExpertDType::Q3G32.record_bytes(hs, moe_inter));
    assert_eq!(
        ws.max_expert_padded_bytes() as u64,
        align_up(ExpertDType::Q3G32.record_bytes(hs, moe_inter) as u64, EXPERT_ALIGN)
    );
    let mut total_q3 = 0usize;
    let mut total_q2g64 = 0usize;
    for l in 0..n_layers {
        assert!(ws.has_aegon_experts(l));
        assert_eq!(ws.layer_expert_had_log2(l), 6);
        let dts = ws.layer_expert_dtypes(l).unwrap();
        assert_eq!(dts.len(), n_experts);
        let n_q3 = dts.iter().filter(|&&d| d == ExpertDType::Q3G32).count();
        let n_q2 = dts.iter().filter(|&&d| d == ExpertDType::Q2G64).count();
        assert_eq!(n_q3 + n_q2, n_experts);
        assert_eq!(ws.has_tensor(&format!("blk.{l}.exps_map")), n_q3 > 0 && n_q2 > 0);
        for (eid, &dt) in dts.iter().enumerate() {
            let (loc_dt, off, len, had) = ws.expert_location(l, eid).unwrap();
            let (io_dt, io_loc, io_had) = ws.expert_io_location(l, eid).unwrap();
            assert_eq!(loc_dt, dt);
            assert_eq!(io_dt, dt);
            assert_eq!(len, dt.record_bytes(hs, moe_inter));
            assert_eq!(io_loc.file_offset, off);
            assert_eq!(io_loc.payload_len, len);
            assert!(io_loc.aligned_4k, "mixed expert (L{l}, E{eid}) must be 4 KiB aligned");
            assert_eq!(io_loc.file_offset % EXPERT_ALIGN, 0);
            assert_eq!(io_loc.padded_len as u64 % EXPERT_ALIGN, 0);
            assert_eq!(had, 6);
            assert_eq!(io_had, 6);
            assert_eq!(ws.expert_bytes(l, eid).unwrap().len(), len);
            assert_eq!(
                ws.expert_bytes(l, eid).unwrap(),
                ws_leg.expert_bytes(l, eid).unwrap(),
                "aligned and legacy mixed expert payloads must match byte-for-byte"
            );
        }
        total_q3 += n_q3;
        total_q2g64 += n_q2;
    }
    assert!(total_q3 > 0 && total_q2g64 > 0);
    // Boosted experts (L0,E0) and (L1,E1) should be Q3_G32
    assert_eq!(ws.expert_dtype(0, 0).unwrap(), ExpertDType::Q3G32);
    assert_eq!(ws.expert_dtype(1, 1).unwrap(), ExpertDType::Q3G32);

    let rep_str = std::fs::read_to_string(&rep_path).unwrap();
    let rep_json = parse_json(rep_str.as_bytes()).unwrap();
    assert_eq!(
        rep_json.get("moe_dtype").and_then(|v| v.as_str()),
        Some("MIXED(Q2_G64+Q3_G32)")
    );
    let ma = rep_json.get("mixed_alloc").expect("mixed_alloc in JSON");
    assert_eq!(ma.get("total_q3_g32").and_then(|v| v.as_u64()), Some(total_q3 as u64));
    assert_eq!(ma.get("total_q2_g64").and_then(|v| v.as_u64()), Some(total_q2g64 as u64));
    let totals = rep_json.get("totals").unwrap();
    let e2e_rtn = totals.get("ffn_e2e_rtn").and_then(|v| v.as_f64()).unwrap();
    let e2e_gptq = totals.get("ffn_e2e_gptq").and_then(|v| v.as_f64()).unwrap();
    assert!(e2e_gptq < e2e_rtn, "mixed GPTQ ({e2e_gptq:.6}) must beat RTN ({e2e_rtn:.6})");

    for p in [gguf, out_mix, out_mix_legacy, out_mix_repacked, rep_path] {
        let _ = std::fs::remove_file(&p);
    }
    let _ = std::fs::remove_dir_all(&calib_dir);
}

fn build_tiny_hf_minicpm5_moe_dir(
    dir: &Path,
    config_json: &str,
    num_layers: usize,
    first_moe_layer: usize,
    num_experts: usize,
    n_shared: usize,
    extra_bias: bool,
) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), config_json).unwrap();
    write_minimal_hf_byte_tokenizer(&dir.join("tokenizer.json"));

    let hs = 64usize;
    let dense_inter = 128usize;
    let exp_inter = 64usize;
    let sh_inter = n_shared * exp_inter;
    let vocab = 260usize;
    let q_rows = 128usize; // gated: 2 * (4 * 16)
    let kv_dim = 32usize;  // 2 * 16
    let q_dim = 64usize;   // 4 * 16

    let make_bf16 = |n: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (((i.wrapping_mul(17).wrapping_add(seed * 31)) % 101) as f32 - 50.0) * 0.01;
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    };
    let make_f32_bias = |n: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = ((i as f32) - (n as f32) * 0.5 + (seed as f32) * 0.1) * 0.05;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    let mut owned: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
    owned.push(("model.embed_tokens.weight".into(), "BF16".into(), vec![vocab as u64, hs as u64], make_bf16(vocab * hs, 1)));
    owned.push(("lm_head.weight".into(), "BF16".into(), vec![vocab as u64, hs as u64], make_bf16(vocab * hs, 2)));
    owned.push(("model.norm.weight".into(), "BF16".into(), vec![hs as u64], make_bf16(hs, 3)));

    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        owned.push((format!("{p}.input_layernorm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 10 + l)));
        owned.push((format!("{p}.post_attention_layernorm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 20 + l)));
        owned.push((format!("{p}.self_attn.q_proj.weight"), "BF16".into(), vec![q_rows as u64, hs as u64], make_bf16(q_rows * hs, 30 + l)));
        owned.push((format!("{p}.self_attn.k_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], make_bf16(kv_dim * hs, 40 + l)));
        owned.push((format!("{p}.self_attn.v_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], make_bf16(kv_dim * hs, 50 + l)));
        owned.push((format!("{p}.self_attn.o_proj.weight"), "BF16".into(), vec![hs as u64, q_dim as u64], make_bf16(hs * q_dim, 60 + l)));
        if extra_bias && l == 0 {
            owned.push((format!("{p}.self_attn.q_proj.bias"), "BF16".into(), vec![q_rows as u64], make_bf16(q_rows, 999)));
        }
        if l < first_moe_layer {
            owned.push((format!("{p}.mlp.gate_proj.weight"), "BF16".into(), vec![dense_inter as u64, hs as u64], make_bf16(dense_inter * hs, 70 + l)));
            owned.push((format!("{p}.mlp.up_proj.weight"), "BF16".into(), vec![dense_inter as u64, hs as u64], make_bf16(dense_inter * hs, 80 + l)));
            owned.push((format!("{p}.mlp.down_proj.weight"), "BF16".into(), vec![hs as u64, dense_inter as u64], make_bf16(hs * dense_inter, 90 + l)));
        } else {
            owned.push((format!("{p}.mlp.gate.weight"), "BF16".into(), vec![num_experts as u64, hs as u64], make_bf16(num_experts * hs, 100 + l)));
            owned.push((format!("{p}.mlp.gate.e_score_correction_bias"), "F32".into(), vec![num_experts as u64], make_f32_bias(num_experts, 110 + l)));
            if sh_inter > 0 {
                owned.push((format!("{p}.mlp.shared_experts.gate_proj.weight"), "BF16".into(), vec![sh_inter as u64, hs as u64], make_bf16(sh_inter * hs, 120 + l)));
                owned.push((format!("{p}.mlp.shared_experts.up_proj.weight"), "BF16".into(), vec![sh_inter as u64, hs as u64], make_bf16(sh_inter * hs, 130 + l)));
                owned.push((format!("{p}.mlp.shared_experts.down_proj.weight"), "BF16".into(), vec![hs as u64, sh_inter as u64], make_bf16(hs * sh_inter, 140 + l)));
            }
            for e in 0..num_experts {
                owned.push((format!("{p}.mlp.experts.{e}.gate_proj.weight"), "BF16".into(), vec![exp_inter as u64, hs as u64], make_bf16(exp_inter * hs, 200 + l * 32 + e)));
                owned.push((format!("{p}.mlp.experts.{e}.up_proj.weight"), "BF16".into(), vec![exp_inter as u64, hs as u64], make_bf16(exp_inter * hs, 300 + l * 32 + e)));
                owned.push((format!("{p}.mlp.experts.{e}.down_proj.weight"), "BF16".into(), vec![hs as u64, exp_inter as u64], make_bf16(hs * exp_inter, 400 + l * 32 + e)));
            }
        }
    }

    // Split across 2 shards with index.json to test sharded streaming.
    let split = owned.len() / 2;
    let s0 = "model-00001-of-00002.safetensors";
    let s1 = "model-00002-of-00002.safetensors";
    let refs0: Vec<(&str, &str, Vec<u64>, &[u8])> = owned[..split]
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.clone(), b.as_slice()))
        .collect();
    let refs1: Vec<(&str, &str, Vec<u64>, &[u8])> = owned[split..]
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.clone(), b.as_slice()))
        .collect();
    write_minimal_safetensors(&dir.join(s0), &refs0);
    write_minimal_safetensors(&dir.join(s1), &refs1);
    let mut wm = String::from("{\"weight_map\":{");
    for (i, (n, _, _, _)) in owned.iter().enumerate() {
        if i > 0 {
            wm.push(',');
        }
        let shard = if i < split { s0 } else { s1 };
        wm.push_str(&format!("\"{n}\":\"{shard}\""));
    }
    wm.push_str("}}");
    std::fs::write(dir.join("model.safetensors.index.json"), wm).unwrap();
}

#[test]
fn pack_hf_minicpm5_moe_profiles_and_3d_layout() {
    // 6 layers: layer 0 dense, layers 1..=5 MoE -> in q3m: edge MoE layers {1,2,4,5} are Q4, middle {3} is Q3!
    let cfg_json = r#"{
            "model_type": "minicpm5_moe",
            "vocab_size": 260,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "bos_token_id": 0,
            "eos_token_id": [1, 257],
            "moe_intermediate_size": 64,
            "n_routed_experts": 6,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "use_gated_attention": true,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true
        }"#;
    let dir = test_tmp_file("hf_minicpm5_moe");
    build_tiny_hf_minicpm5_moe_dir(&dir, cfg_json, 6, 1, 6, 1, false);

    // 1. Q3M: edge MoE layers (1,2,4,5) Q4, middle (3) Q3; trunk/shared/layer0/head Q4
    let out_q3m = test_tmp_file("hf_minicpm5_moe_q3m.aegon");
    let mut events = Vec::new();
    let sum = pack_file(&dir, &out_q3m, &PackOptions::new(PackProfile::Q3M), &mut |p| {
        events.push(p);
        true
    })
    .unwrap();
    assert_eq!(sum.arch, ModelArch::GqaDense);
    assert_progress_monotonic_to_one(&events);

    let ws = WeightSource::open(&out_q3m).unwrap();
    assert_eq!(ws.arch(), ModelArch::GqaDense);
    let cfg = ws.load_qwen35_config().unwrap();
    assert!(cfg.gated_attention && !cfg.qk_norm);
    let moe = cfg.moe.as_ref().expect("moe config must be present");
    assert_eq!(moe.num_experts, 6);
    assert_eq!(moe.top_k, 2);
    assert_eq!(moe.expert_intermediate, 64);
    assert_eq!(moe.shared_intermediate, 64);
    assert_eq!(moe.first_moe_layer, 1);
    assert_eq!(moe.routed_scaling, 3.66);
    assert_eq!(moe.norm_eps, 1e-20);

    // Layer 0 dense FFN Q4; attention Q4 everywhere
    assert!(ws.has_tensor("blk.0.ffn_gate.weight"));
    assert!(!ws.has_tensor("blk.0.ffn_gate_exps.weight"));
    assert!(!ws.is_q3_g32("blk.0.ffn_gate.weight"));
    assert!(!ws.is_q3_g32("blk.3.attn_q.weight"));
    assert!(!ws.is_q3_g32("blk.3.ffn_gate_shexp.weight"));
    for l in 1..6 {
        let expected_dt = if l == 3 { DType::Q3G32 } else { DType::Q4G32 };
        let g = ws.aegon_expert_tensor(&format!("blk.{l}.ffn_gate_exps.weight")).unwrap();
        assert_eq!(g.dtype, expected_dt, "layer {l} gate_exps dtype");
        assert_eq!((g.num_experts, g.rows, g.cols, g.had_log2), (6, 64, 64, 0));
        assert_eq!(g.expert_stride % 128, 0);
        assert_eq!(g.bytes.len(), 6 * g.expert_stride);
        // Every expert addressable by offset via WeightSource::expert_matrix
        for e in 0..6 {
            let v = ws.expert_matrix(&format!("blk.{l}.ffn_down_exps.weight"), e).unwrap();
            match expected_dt {
                DType::Q3G32 => assert!(matches!(v, TensorView::AegonQ3Soa { rows: 64, cols: 64, .. })),
                DType::Q4G32 => assert!(matches!(v, TensorView::AegonQ4Soa { rows: 64, cols: 64, .. })),
                _ => unreachable!(),
            }
        }
        assert_eq!(ws.read_f32_vec(&format!("blk.{l}.ffn_gate_inp.weight")).unwrap().len(), 6 * 64);
        assert_eq!(ws.read_f32_vec(&format!("blk.{l}.exp_probs_b.bias")).unwrap().len(), 6);
    }

    // 2. Q4, Q2M (rotated Q2_G32 experts), and BF16 profiles
    let out_q4 = test_tmp_file("hf_minicpm5_moe_q4.aegon");
    pack_file(&dir, &out_q4, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
    let ws_q4 = WeightSource::open(&out_q4).unwrap();
    for l in 1..6 {
        assert_eq!(ws_q4.aegon_expert_tensor(&format!("blk.{l}.ffn_gate_exps.weight")).unwrap().dtype, DType::Q4G32);
    }

    let out_q2m = test_tmp_file("hf_minicpm5_moe_q2m.aegon");
    pack_file(&dir, &out_q2m, &PackOptions::new(PackProfile::Q2M), &mut |_| true).unwrap();
    let ws_q2m = WeightSource::open(&out_q2m).unwrap();
    assert!(!ws_q2m.has_aegon_experts(0));
    assert!(ws_q2m.has_tensor("blk.0.ffn_gate.weight"));
    let expected_q2_payload = ExpertDType::Q2G32.record_bytes(64, 64);
    let expected_q2_stride = align_up(expected_q2_payload as u64, EXPERT_ALIGN) as usize;
    assert_eq!(ws_q2m.max_expert_bytes(), expected_q2_payload);
    assert_eq!(ws_q2m.max_expert_padded_bytes(), expected_q2_stride);
    for l in 1..6 {
        assert!(ws_q2m.has_aegon_experts(l));
        assert!(!ws_q2m.has_tensor(&format!("blk.{l}.ffn_gate_exps.weight")));
        assert_eq!(ws_q2m.layer_expert_had_log2(l), 6);
        assert_eq!(ws_q2m.layer_expert_dtypes(l).unwrap(), vec![ExpertDType::Q2G32; 6]);
        for e in 0..6 {
            let loc = ws_q2m.aegon_expert_location(l, e).unwrap();
            assert!(loc.aligned_4k);
            assert_eq!(loc.file_offset % EXPERT_ALIGN, 0);
            assert_eq!(loc.payload_len, expected_q2_payload);
            assert_eq!(loc.padded_len, expected_q2_stride);
            assert_eq!(ws_q2m.expert_bytes(l, e).unwrap().len(), expected_q2_payload);
        }
        assert_eq!(ws_q2m.hadamard_log2(&format!("blk.{l}.attn_q.weight")), 0);
        assert_eq!(ws_q2m.hadamard_log2(&format!("blk.{l}.ffn_gate_shexp.weight")), 0);
    }

    let out_bf16 = test_tmp_file("hf_minicpm5_moe_bf16.aegon");
    pack_file(&dir, &out_bf16, &PackOptions::new(PackProfile::Bf16), &mut |_| true).unwrap();
    let ws_bf16 = WeightSource::open(&out_bf16).unwrap();
    let gb = ws_bf16.aegon_expert_tensor("blk.3.ffn_gate_exps.weight").unwrap();
    assert_eq!(gb.dtype, DType::BF16);
    assert!(matches!(
        ws_bf16.expert_matrix("blk.3.ffn_gate_exps.weight", 2).unwrap(),
        TensorView::Gguf { ggml_type: crate::gguf::GgmlType::BF16, rows: 64, cols: 64, .. }
    ));

    for p in [&out_q3m, &out_q4, &out_q2m, &out_bf16] {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pack_hf_minicpm5_moe_rejects_unsupported_configs_and_biases() {
    let base = |extra: &str| {
        format!(
            r#"{{
                    "model_type": "minicpm5_moe",
                    "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
                    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                    "head_dim": 16, "rms_norm_eps": 1e-6, "rope_theta": 5000000,
                    "hidden_act": "silu", "tie_word_embeddings": false,
                    "moe_intermediate_size": 64, "n_routed_experts": 4, "n_shared_experts": 1,
                    "num_experts_per_tok": 2, "first_k_dense_replace": 1,
                    "routed_scaling_factor": 3.66,
                    {extra}
                    "bos_token_id": 0
                }}"#
        )
    };
    let bad = [
        base(r#""n_group": 2,"#),
        base(r#""topk_group": 2,"#),
        base(r#""norm_topk_prob": false,"#),
        base(r#""use_gated_attention": false,"#),
        base(r#""attention_bias": true,"#),
        base(r#""mlp_layer_types": ["sparse", "dense"],"#),
        r#"{
                "model_type": "minicpm5_moe",
                "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 16, "rms_norm_eps": 1e-6, "rope_theta": 5000000,
                "hidden_act": "gelu", "moe_intermediate_size": 64,
                "n_routed_experts": 4, "num_experts_per_tok": 2
            }"#
        .to_string(),
    ];

    let dir = test_tmp_file("hf_minicpm5_moe_reject");
    let out = test_tmp_file("hf_minicpm5_moe_reject.aegon");
    for (i, cfg) in bad.iter().enumerate() {
        build_tiny_hf_minicpm5_moe_dir(&dir, cfg, 2, 1, 4, 1, false);
        let err = pack_file(&dir, &out, &PackOptions::new(PackProfile::Q4), &mut |_| true)
            .expect_err(&format!("case {i} must be rejected"));
        assert!(matches!(err, PackError::Format(_)), "case {i}: {err:?}");
    }

    // Extra .bias tensor rejected even when config has valid options
    build_tiny_hf_minicpm5_moe_dir(&dir, &base(""), 2, 1, 4, 1, true);
    let err = pack_file(&dir, &out, &PackOptions::new(PackProfile::Q4), &mut |_| true)
        .expect_err("extra .bias tensor must be rejected");
    assert!(matches!(err, PackError::Format(_)), "{err:?}");

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(&out);
}

fn build_tiny_hf_lfm3_dir(dir: &Path, config_json: &str, extra_conv_bias: bool) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), config_json).unwrap();
    write_minimal_hf_byte_tokenizer(&dir.join("tokenizer.json"));

    let hs = 64usize;
    let inter = 128usize;
    let vocab = 260usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 16usize;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let conv_k = 7usize;

    let make_bf16 = |n: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (((i.wrapping_mul(17).wrapping_add(seed * 31)) % 101) as f32 - 50.0) * 0.01;
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    };
    // Distinctive per-row values for Q/K and per-element values for q_norm/k_norm to test permutation!
    let make_tagged_rows_bf16 = |rows: usize, cols: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            let v = (r as f32 + 1.0) * 0.01;
            let b = f32_to_bf16(v).to_le_bytes();
            for _ in 0..cols {
                out.extend_from_slice(&b);
            }
        }
        out
    };
    let make_ramp_bf16 = |n: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (i as f32 + 1.0) * 0.1;
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    };

    let mut owned: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
    owned.push(("model.embed_tokens.weight".into(), "BF16".into(), vec![vocab as u64, hs as u64], make_bf16(vocab * hs, 1)));
    owned.push(("model.embedding_norm.weight".into(), "BF16".into(), vec![hs as u64], make_bf16(hs, 2)));

    // 4 layers: conv, full_attention, sliding_attention, conv
    let kinds = ["conv", "full_attention", "sliding_attention", "conv"];
    for (l, &k) in kinds.iter().enumerate() {
        let p = format!("model.layers.{l}");
        owned.push((format!("{p}.operator_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 10 + l)));
        owned.push((format!("{p}.ffn_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 20 + l)));
        owned.push((format!("{p}.post_operator_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 30 + l)));
        owned.push((format!("{p}.post_ffn_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 40 + l)));
        if k == "conv" {
            owned.push((format!("{p}.conv.in_proj.weight"), "BF16".into(), vec![(3 * hs) as u64, hs as u64], make_bf16(3 * hs * hs, 50 + l)));
            owned.push((format!("{p}.conv.out_proj.weight"), "BF16".into(), vec![hs as u64, hs as u64], make_bf16(hs * hs, 60 + l)));
            owned.push((format!("{p}.conv.conv.weight"), "BF16".into(), vec![hs as u64, 1, conv_k as u64], make_bf16(hs * conv_k, 70 + l)));
            if extra_conv_bias && l == 0 {
                owned.push((format!("{p}.conv.conv.bias"), "BF16".into(), vec![hs as u64], make_bf16(hs, 999)));
            }
        } else {
            owned.push((format!("{p}.self_attn.q_proj.weight"), "BF16".into(), vec![q_dim as u64, hs as u64], make_tagged_rows_bf16(q_dim, hs)));
            owned.push((format!("{p}.self_attn.k_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], make_tagged_rows_bf16(kv_dim, hs)));
            owned.push((format!("{p}.self_attn.v_proj.weight"), "BF16".into(), vec![kv_dim as u64, hs as u64], make_bf16(kv_dim * hs, 80 + l)));
            owned.push((format!("{p}.self_attn.o_proj.weight"), "BF16".into(), vec![hs as u64, q_dim as u64], make_bf16(hs * q_dim, 90 + l)));
            owned.push((format!("{p}.self_attn.q_norm.weight"), "BF16".into(), vec![hd as u64], make_ramp_bf16(hd)));
            owned.push((format!("{p}.self_attn.k_norm.weight"), "BF16".into(), vec![hd as u64], make_ramp_bf16(hd)));
            owned.push((format!("{p}.self_attn.gate_proj.weight"), "BF16".into(), vec![n_heads as u64, hs as u64], make_bf16(n_heads * hs, 100 + l)));
        }
        owned.push((format!("{p}.feed_forward.w1.weight"), "BF16".into(), vec![inter as u64, hs as u64], make_bf16(inter * hs, 110 + l)));
        owned.push((format!("{p}.feed_forward.w3.weight"), "BF16".into(), vec![inter as u64, hs as u64], make_bf16(inter * hs, 120 + l)));
        owned.push((format!("{p}.feed_forward.w2.weight"), "BF16".into(), vec![hs as u64, inter as u64], make_bf16(hs * inter, 130 + l)));
    }
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.clone(), b.as_slice()))
        .collect();
    write_minimal_safetensors(&dir.join("model.safetensors"), &refs);
}

#[test]
fn pack_hf_lfm3_reorder_and_config_validation() {
    let valid_cfg = r#"{
            "model_type": "lfm3",
            "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "norm_eps": 1e-5, "conv_L_cache": 7, "conv_bias": false,
            "layer_types": ["conv", "full_attention", "sliding_attention", "conv"],
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
            },
            "sliding_window": 256, "tie_word_embeddings": true, "use_sandwich_norm": true,
            "bos_token_id": 0, "eos_token_id": 1
        }"#;
    let dir = test_tmp_file("hf_lfm3");
    let out_bf16 = test_tmp_file("hf_lfm3_bf16.aegon");
    let out_q4 = test_tmp_file("hf_lfm3_q4.aegon");
    build_tiny_hf_lfm3_dir(&dir, valid_cfg, false);

    pack_file(&dir, &out_bf16, &PackOptions::new(PackProfile::Bf16), &mut |_| true).unwrap();
    pack_file(&dir, &out_q4, &PackOptions::new(PackProfile::Q4), &mut |_| true).unwrap();
    let ws = WeightSource::open(&out_bf16).unwrap();
    let cfg = ws.load_qwen35_config().unwrap();
    assert!(cfg.qk_norm && !cfg.gated_attention && cfg.tie_word_embeddings);
    assert_eq!(cfg.rotary_dim, 8);
    assert!((cfg.rope_theta - 1000.0).abs() < 1e-3);
    let cm = cfg.conv_mix.as_ref().expect("conv_mix must be set");
    assert_eq!(cm.conv_kernel, 7);
    assert!(cm.sandwich_norm && cm.head_gate);
    assert_eq!(cm.sliding_window, 256);
    assert_eq!(cm.sliding_rope_theta, 10000.0);

    // Full-attention layer 1 q_norm/k_norm ARE reordered [0..4, 8..12, 4..8, 12..16];
    // Sliding-attention layer 2 q_norm/k_norm are NOT reordered!
    let perm = [0usize, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15];
    let qn_full = ws.read_f32_vec("blk.1.attn_q_norm.weight").unwrap();
    let qn_slide = ws.read_f32_vec("blk.2.attn_q_norm.weight").unwrap();
    for d in 0..16 {
        let expected_full = bf16_to_f32(f32_to_bf16((perm[d] as f32 + 1.0) * 0.1));
        let expected_slide = bf16_to_f32(f32_to_bf16((d as f32 + 1.0) * 0.1));
        assert_eq!(qn_full[d], expected_full, "full q_norm[{d}]");
        assert_eq!(qn_slide[d], expected_slide, "slide q_norm[{d}]");
    }
    // Full-attention layer 1 attn_q rows are reordered per head; layer 2 is untouched
    let mut row = vec![0.0f32; 64];
    for h in 0..4 {
        for d in 0..16 {
            ws.lookup_row_f32("blk.1.attn_q.weight", h * 16 + d, &mut row).unwrap();
            let want = bf16_to_f32(f32_to_bf16(((h * 16 + perm[d]) as f32 + 1.0) * 0.01));
            assert_eq!(row[0], want, "full attn_q head={h} d={d}");
            ws.lookup_row_f32("blk.2.attn_q.weight", h * 16 + d, &mut row).unwrap();
            let want_s = bf16_to_f32(f32_to_bf16(((h * 16 + d) as f32 + 1.0) * 0.01));
            assert_eq!(row[0], want_s, "slide attn_q head={h} d={d}");
        }
    }
    assert_eq!(ws.read_f32_vec("blk.0.shortconv.conv.weight").unwrap().len(), 64 * 7);
    assert_eq!(ws.read_f32_vec("blk.1.attn_head_gate.weight").unwrap().len(), 4 * 64);
    assert_eq!(ws.read_f32_vec("blk.1.post_op_norm.weight").unwrap().len(), 64);
    assert_eq!(ws.read_f32_vec("blk.1.post_ffn_norm.weight").unwrap().len(), 64);

    // Rejection tests: conv_bias=true, bad rope_type, extra conv bias tensor
    let bad_conv_bias = valid_cfg.replace("\"conv_bias\": false", "\"conv_bias\": true");
    let bad_rope = valid_cfg.replace("\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"");
    let out_bad = test_tmp_file("hf_lfm3_bad.aegon");
    for bad in [&bad_conv_bias, &bad_rope] {
        build_tiny_hf_lfm3_dir(&dir, bad, false);
        assert!(pack_file(&dir, &out_bad, &PackOptions::new(PackProfile::Q4), &mut |_| true).is_err());
    }
    build_tiny_hf_lfm3_dir(&dir, valid_cfg, true);
    assert!(pack_file(&dir, &out_bad, &PackOptions::new(PackProfile::Q4), &mut |_| true).is_err());

    for p in [&out_bf16, &out_q4, &out_bad] {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pack_hf_lfm2_moe_profiles_and_validation() {
    let cfg_json = r#"{
            "model_type": "lfm2_moe",
            "vocab_size": 260, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "norm_eps": 1e-5, "conv_L_cache": 3, "conv_bias": false,
            "layer_types": ["conv", "full_attention", "conv", "conv", "full_attention", "conv"],
            "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"},
            "tie_word_embeddings": true,
            "num_dense_layers": 1, "num_experts": 6, "num_experts_per_tok": 2,
            "moe_intermediate_size": 64, "norm_topk_prob": true,
            "routed_scaling_factor": 1.0, "use_expert_bias": true,
            "bos_token_id": 0, "eos_token_id": 1
        }"#;
    let dir = test_tmp_file("hf_lfm2_moe");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();
    write_minimal_hf_byte_tokenizer(&dir.join("tokenizer.json"));

    let hs = 64usize;
    let inter = 128usize;
    let exp_inter = 64usize;
    let n_exp = 6usize;
    let vocab = 260usize;
    let make_bf16 = |n: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (((i.wrapping_mul(19).wrapping_add(seed * 23)) % 97) as f32 - 48.0) * 0.01;
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    };
    let mut owned: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
    owned.push(("model.embed_tokens.weight".into(), "BF16".into(), vec![vocab as u64, hs as u64], make_bf16(vocab * hs, 1)));
    owned.push(("model.embedding_norm.weight".into(), "BF16".into(), vec![hs as u64], make_bf16(hs, 2)));
    let kinds = ["conv", "full_attention", "conv", "conv", "full_attention", "conv"];
    for (l, &k) in kinds.iter().enumerate() {
        let p = format!("model.layers.{l}");
        owned.push((format!("{p}.operator_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 10 + l)));
        owned.push((format!("{p}.ffn_norm.weight"), "BF16".into(), vec![hs as u64], make_bf16(hs, 20 + l)));
        if k == "conv" {
            owned.push((format!("{p}.conv.in_proj.weight"), "BF16".into(), vec![(3 * hs) as u64, hs as u64], make_bf16(3 * hs * hs, 30 + l)));
            owned.push((format!("{p}.conv.out_proj.weight"), "BF16".into(), vec![hs as u64, hs as u64], make_bf16(hs * hs, 40 + l)));
            owned.push((format!("{p}.conv.conv.weight"), "BF16".into(), vec![hs as u64, 1, 3], make_bf16(hs * 3, 50 + l)));
        } else {
            owned.push((format!("{p}.self_attn.q_proj.weight"), "BF16".into(), vec![64, hs as u64], make_bf16(64 * hs, 60 + l)));
            owned.push((format!("{p}.self_attn.k_proj.weight"), "BF16".into(), vec![32, hs as u64], make_bf16(32 * hs, 70 + l)));
            owned.push((format!("{p}.self_attn.v_proj.weight"), "BF16".into(), vec![32, hs as u64], make_bf16(32 * hs, 80 + l)));
            owned.push((format!("{p}.self_attn.out_proj.weight"), "BF16".into(), vec![hs as u64, 64], make_bf16(hs * 64, 90 + l)));
            owned.push((format!("{p}.self_attn.q_layernorm.weight"), "BF16".into(), vec![16], make_bf16(16, 91 + l)));
            owned.push((format!("{p}.self_attn.k_layernorm.weight"), "BF16".into(), vec![16], make_bf16(16, 92 + l)));
        }
        if l == 0 {
            owned.push((format!("{p}.feed_forward.w1.weight"), "BF16".into(), vec![inter as u64, hs as u64], make_bf16(inter * hs, 100 + l)));
            owned.push((format!("{p}.feed_forward.w3.weight"), "BF16".into(), vec![inter as u64, hs as u64], make_bf16(inter * hs, 110 + l)));
            owned.push((format!("{p}.feed_forward.w2.weight"), "BF16".into(), vec![hs as u64, inter as u64], make_bf16(hs * inter, 120 + l)));
        } else {
            owned.push((format!("{p}.feed_forward.gate.weight"), "BF16".into(), vec![n_exp as u64, hs as u64], make_bf16(n_exp * hs, 130 + l)));
            let bias: Vec<u8> = (0..n_exp).flat_map(|e| ((e as f32) * 0.02).to_le_bytes()).collect();
            owned.push((format!("{p}.feed_forward.expert_bias"), "F32".into(), vec![n_exp as u64], bias));
            for e in 0..n_exp {
                owned.push((format!("{p}.feed_forward.experts.{e}.w1.weight"), "BF16".into(), vec![exp_inter as u64, hs as u64], make_bf16(exp_inter * hs, 200 + l * 16 + e)));
                owned.push((format!("{p}.feed_forward.experts.{e}.w3.weight"), "BF16".into(), vec![exp_inter as u64, hs as u64], make_bf16(exp_inter * hs, 300 + l * 16 + e)));
                owned.push((format!("{p}.feed_forward.experts.{e}.w2.weight"), "BF16".into(), vec![hs as u64, exp_inter as u64], make_bf16(hs * exp_inter, 400 + l * 16 + e)));
            }
        }
    }
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.clone(), b.as_slice()))
        .collect();
    write_minimal_safetensors(&dir.join("model.safetensors"), &refs);

    let out_q3m = test_tmp_file("hf_lfm2_moe_q3m.aegon");
    pack_file(&dir, &out_q3m, &PackOptions::new(PackProfile::Q3M), &mut |_| true).unwrap();
    let ws = WeightSource::open(&out_q3m).unwrap();
    let cfg = ws.load_qwen35_config().unwrap();
    let moe = cfg.moe.as_ref().unwrap();
    assert_eq!(moe.num_experts, 6);
    assert_eq!(moe.top_k, 2);
    assert_eq!(moe.shared_intermediate, 0);
    assert_eq!(moe.norm_eps, 1e-6);
    assert_eq!(moe.routed_scaling, 1.0);
    assert_eq!(cfg.conv_mix.as_ref().unwrap().conv_kernel, 3);
    // Edge MoE layers (1,2,4,5) Q4; middle MoE layer (3) Q3
    assert_eq!(ws.aegon_expert_tensor("blk.1.ffn_gate_exps.weight").unwrap().dtype, DType::Q4G32);
    assert_eq!(ws.aegon_expert_tensor("blk.3.ffn_gate_exps.weight").unwrap().dtype, DType::Q3G32);
    assert_eq!(ws.aegon_expert_tensor("blk.5.ffn_gate_exps.weight").unwrap().dtype, DType::Q4G32);
    assert!(!ws.has_tensor("blk.3.ffn_gate_shexp.weight"));

    // Reject norm_topk_prob=false
    std::fs::write(dir.join("config.json"), cfg_json.replace("\"norm_topk_prob\": true", "\"norm_topk_prob\": false")).unwrap();
    let out_bad = test_tmp_file("hf_lfm2_moe_bad.aegon");
    assert!(pack_file(&dir, &out_bad, &PackOptions::new(PackProfile::Q4), &mut |_| true).is_err());

    for p in [&out_q3m, &out_bad] {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pack_and_repack_qwen4_moe_4k_alignment_roundtrip() {
    let gguf = test_tmp_file("qwen4_moe_align4k.gguf");
    build_tiny_qwen4_moe_gguf(&gguf);

    // Test both Q2_G32 (unrotated Q4 profile), Q2_G64 (Q3M profile), and rotated Q2_G32 (Q2M profile)
    for (tag, profile, moe_g64) in [
        ("q2g32", PackProfile::Q4, false),
        ("q2g64", PackProfile::Q3M, true),
        ("q2m_rot", PackProfile::Q2M, false),
    ] {
        let legacy_path = test_tmp_file(&format!("qwen4_moe_{tag}_legacy.aegon"));
        let aligned_path = test_tmp_file(&format!("qwen4_moe_{tag}_aligned.aegon"));
        let repacked_path = test_tmp_file(&format!("qwen4_moe_{tag}_repacked.aegon"));
        let repacked2_path = test_tmp_file(&format!("qwen4_moe_{tag}_repacked2.aegon"));

        let mut legacy_opts = PackOptions::new(profile);
        legacy_opts.moe_q2_g64 = moe_g64;
        legacy_opts.align_experts_4k = false;

        let mut aligned_opts = PackOptions::new(profile);
        aligned_opts.moe_q2_g64 = moe_g64;
        aligned_opts.align_experts_4k = true;

        pack_file(&gguf, &legacy_path, &legacy_opts, &mut |_| true).unwrap();
        pack_file(&gguf, &aligned_path, &aligned_opts, &mut |_| true).unwrap();

        let rep_sum = repack_aegon_align_4k(&legacy_path, &repacked_path, true, false).unwrap();
        assert_eq!(rep_sum.aligned_expert_tensors, 2);
        assert_eq!(rep_sum.total_experts_verified, 20);

        // Idempotency: repacking an already-aligned archive succeeds and matches byte-for-byte
        let rep_sum2 = repack_aegon_align_4k(&repacked_path, &repacked2_path, true, false).unwrap();
        assert_eq!(rep_sum2.output_bytes, rep_sum.output_bytes);
        assert_eq!(
            std::fs::read(&repacked_path).unwrap(),
            std::fs::read(&repacked2_path).unwrap()
        );

        // Freshly packed aligned file and repacked legacy file must be byte-for-byte identical!
        assert_eq!(
            std::fs::read(&aligned_path).unwrap(),
            std::fs::read(&repacked_path).unwrap(),
            "aligned pack and repacked legacy archive diverged for {tag}"
        );

        // Reject overwriting source in place
        assert!(repack_aegon_align_4k(&legacy_path, &legacy_path, true, false).is_err());

        let ws_legacy = WeightSource::open(&legacy_path).unwrap();
        let ws_aligned = WeightSource::open(&aligned_path).unwrap();
        let ws_repacked = WeightSource::open(&repacked_path).unwrap();

        let exp_had = if profile == PackProfile::Q2M { 6 } else { 0 };
        let exp_tensor_suffix = if moe_g64 { "exps_q2g64" } else { "exps_q2g32" };

        for l in 0..2 {
            let tname = format!("blk.{l}.{exp_tensor_suffix}");
            assert_eq!(ws_legacy.hadamard_log2(&tname), exp_had);
            assert_eq!(ws_aligned.hadamard_log2(&tname), exp_had);
            assert_eq!(ws_repacked.hadamard_log2(&tname), exp_had);

            // Inspect raw TensorEntry flags and padding on aligned file
            if let WeightSource::Aegon(af_leg) = &ws_legacy {
                let (el, _) = af_leg.tensor(&tname).unwrap();
                assert!(!el.is_expert_align_4k());
            }
            if let WeightSource::Aegon(af_al) = &ws_aligned {
                let (ea, raw_bytes) = af_al.tensor(&tname).unwrap();
                assert!(ea.is_expert_align_4k());
                assert_eq!(ea.data_offset % EXPERT_ALIGN, 0);
                assert_eq!(ea.shape[1] % EXPERT_ALIGN, 0);
                let stride = ea.shape[1] as usize;
                let loc0 = ws_aligned.aegon_expert_location(l, 0).unwrap();
                assert!(loc0.payload_len < loc0.padded_len);
                for eid in 0..10 {
                    let tail = &raw_bytes[eid * stride + loc0.payload_len..(eid + 1) * stride];
                    assert!(tail.iter().all(|&b| b == 0), "non-zero padding in {tname}[{eid}]");
                }
            }

            for eid in 0..10 {
                let loc_leg = ws_legacy.aegon_expert_location(l, eid).unwrap();
                let loc_al = ws_aligned.aegon_expert_location(l, eid).unwrap();
                let loc_rep = ws_repacked.aegon_expert_location(l, eid).unwrap();

                assert_eq!(loc_leg.payload_len, loc_leg.padded_len);
                assert!(!loc_leg.aligned_4k, "tiny synthetic legacy expert should not be 4K-aligned");

                assert_eq!(loc_al, loc_rep);
                assert!(loc_al.aligned_4k);
                assert_eq!(loc_al.file_offset % EXPERT_ALIGN, 0);
                assert_eq!(loc_al.padded_len as u64 % EXPERT_ALIGN, 0);
                assert_eq!(loc_al.payload_len, loc_leg.payload_len);
                assert_eq!(
                    loc_al.padded_len as u64,
                    align_up(loc_leg.payload_len as u64, EXPERT_ALIGN)
                );

                // Payload slices returned by legacy and aligned loaders must be byte-identical
                let (s_leg, s_al, s_rep) = if moe_g64 {
                    (
                        ws_legacy.aegon_q2g64_expert(l, eid).unwrap(),
                        ws_aligned.aegon_q2g64_expert(l, eid).unwrap(),
                        ws_repacked.aegon_q2g64_expert(l, eid).unwrap(),
                    )
                } else {
                    (
                        ws_legacy.aegon_q2g32_expert(l, eid).unwrap(),
                        ws_aligned.aegon_q2g32_expert(l, eid).unwrap(),
                        ws_repacked.aegon_q2g32_expert(l, eid).unwrap(),
                    )
                };
                assert_eq!(s_leg.len(), loc_leg.payload_len);
                assert_eq!(s_al, s_leg, "payload mismatch between legacy and aligned for {tag} l={l} e={eid}");
                assert_eq!(s_rep, s_leg, "payload mismatch between legacy and repacked for {tag} l={l} e={eid}");
            }
        }

        for p in [&legacy_path, &aligned_path, &repacked_path, &repacked2_path] {
            let _ = std::fs::remove_file(p);
        }
    }
    let _ = std::fs::remove_file(&gguf);
}

#[test]
fn pack_hf_gqa_dense_moe_stage3_gptq_mixed_estimator_and_repack() {
    // 4 layers: layer 0 dense, layers 1..4 MoE (6 experts, top_k=2, hs=64, exp_inter=64)
    let cfg_json = r#"{
            "model_type": "minicpm5_moe",
            "vocab_size": 260,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "bos_token_id": 0,
            "eos_token_id": [1, 257],
            "moe_intermediate_size": 64,
            "n_routed_experts": 6,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "use_gated_attention": true,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true
        }"#;
    let dir = test_tmp_file("hf_gqa_moe_stage3");
    build_tiny_hf_minicpm5_moe_dir(&dir, cfg_json, 4, 1, 6, 1, false);

    // 1. Estimator works for GqaDense-MoE across budgets 1.0 / 1.15 / 1.3 / 1.4 (all-Q3)
    let mut prev_bytes = 0u64;
    for (budget, expect_mixed) in [(1.00, true), (1.15, true), (1.30, true), (1.40, false)] {
        let mut opts = PackOptions::new(PackProfile::Q2M);
        opts.moe_mixed_budget = Some(budget);
        let est = estimate_pack_plan(&dir, &opts).unwrap();
        assert_eq!(est.arch, ModelArch::GqaDense);
        assert_eq!(est.arch_id, ArchId::GqaDense);
        assert!(est.estimated_payload_bytes > prev_bytes);
        prev_bytes = est.estimated_payload_bytes;
        if !expect_mixed {
            let mut opts_mix = PackOptions::new(PackProfile::Q2M);
            opts_mix.moe_mixed_budget = Some(1.15);
            let est_mix = estimate_pack_plan(&dir, &opts_mix).unwrap();
            assert!(est.planned_tensor_count < est_mix.planned_tensor_count);
        }
    }

    // 2. Build synthetic calibration capture omitting layer00.* (first_moe_layer=1),
    //    with topk=2, experts=6, layers=4, and routing weights scaled by 3.66.
    let calib_dir = test_tmp_file("hf_gqa_moe_stage3_calib");
    let _ = std::fs::remove_dir_all(&calib_dir);
    std::fs::create_dir_all(&calib_dir).unwrap();
    let n_tok = 96usize;
    let hs = 64usize;
    let topk = 2usize;
    let num_experts = 6usize;
    std::fs::write(
        calib_dir.join("meta.txt"),
        format!(
            "version=1\nmodel=synth\nhidden={hs}\nlayers=4\ntopk={topk}\nexperts={num_experts}\ntokens={n_tok}\ndocs=4\ndoc_lens=24,24,24,24\n"
        ),
    )
    .unwrap();
    let mut st = 0x1234_5678_9abc_def0u64;
    let mut next_f = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    for l in 1..4usize {
        let mut xb = Vec::with_capacity(n_tok * hs * 2);
        let mut eb = Vec::with_capacity(n_tok * topk);
        let mut wb = Vec::with_capacity(n_tok * topk * 2);
        // Correlated low-rank + strong-channel activations so GPTQ beats RTN substantially.
        let mut basis = vec![0.0f32; 8 * hs];
        for v in &mut basis {
            *v = next_f();
        }
        for t in 0..n_tok {
            let mut x = vec![0.0f32; hs];
            for k in 0..8 {
                let c = next_f() * (if k < 2 { 4.0 } else { 0.5 });
                for j in 0..hs {
                    x[j] += c * basis[k * hs + j];
                }
            }
            for &v in &x {
                xb.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            let e0 = ((t + l) % num_experts) as u8;
            let e1 = ((t + l + 3) % num_experts) as u8;
            eb.push(e0);
            eb.push(e1);
            // Final multipliers including 3.66 scaling
            wb.extend_from_slice(&f32_to_f16(0.65 * 3.66).to_le_bytes());
            wb.extend_from_slice(&f32_to_f16(0.35 * 3.66).to_le_bytes());
        }
        let pfx = format!("layer{l:02}");
        std::fs::write(calib_dir.join(format!("{pfx}.x.f16")), xb).unwrap();
        std::fs::write(calib_dir.join(format!("{pfx}.eid.u8")), eb).unwrap();
        std::fs::write(calib_dir.join(format!("{pfx}.w.f16")), wb).unwrap();
    }
    assert!(!calib_dir.join("layer00.x.f16").exists());

    // 3. Calibrated GPTQ pack with report lowers FFN e2e error vs RTN
    let out_gptq = test_tmp_file("hf_gqa_moe_stage3_gptq.aegon");
    let rep_path = test_tmp_file("hf_gqa_moe_stage3_report.json");
    let mut opts_gptq = PackOptions::new(PackProfile::Q2M);
    opts_gptq.moe_q2_g64 = true;
    opts_gptq.calib_dir = Some(calib_dir.clone());
    opts_gptq.calib_report = Some(rep_path.clone());
    pack_file(&dir, &out_gptq, &opts_gptq, &mut |_| true).unwrap();
    let rep_json = std::fs::read_to_string(&rep_path).unwrap();
    let rep_val = parse_json(rep_json.as_bytes()).unwrap();
    let totals = rep_val.get("totals").unwrap();
    let rtn = totals.get("ffn_e2e_rtn").unwrap().as_f64().unwrap();
    let gptq = totals.get("ffn_e2e_gptq").unwrap().as_f64().unwrap();
    assert!(
        gptq < rtn,
        "expected GPTQ to lower GqaDense-MoE FFN e2e error vs RTN: rtn={rtn:.5}, gptq={gptq:.5}"
    );
    assert_eq!(rep_val.get("layers").unwrap().as_arr().unwrap().len(), 3);

    // 4. Mixed pack (budget=1.15, 4K-aligned & legacy) + repack roundtrip
    let out_mix_4k = test_tmp_file("hf_gqa_moe_stage3_mix_4k.aegon");
    let out_mix_leg = test_tmp_file("hf_gqa_moe_stage3_mix_leg.aegon");
    let out_mix_repack_same = test_tmp_file("hf_gqa_moe_stage3_mix_repack_same.aegon");
    let out_mix_repack_leg = test_tmp_file("hf_gqa_moe_stage3_mix_repack_leg.aegon");
    let mut opts_mix = PackOptions::new(PackProfile::Q2M);
    opts_mix.calib_dir = Some(calib_dir.clone());
    opts_mix.calib_holdout = Some(false);
    opts_mix.moe_mixed_budget = Some(1.15);
    opts_mix.moe_mixed_pin_super = 2;
    pack_file(&dir, &out_mix_4k, &opts_mix, &mut |_| true).unwrap();

    let mut opts_mix_leg = opts_mix.clone();
    opts_mix_leg.align_experts_4k = false;
    pack_file(&dir, &out_mix_leg, &opts_mix_leg, &mut |_| true).unwrap();

    let ws_mix = WeightSource::open(&out_mix_4k).unwrap();
    assert!(!ws_mix.has_aegon_experts(0));
    assert!(ws_mix.has_tensor("blk.0.ffn_gate.weight"));
    assert_eq!(ws_mix.hadamard_log2("blk.0.ffn_gate.weight"), 0);
    let mut total_q3 = 0usize;
    let mut total_q2 = 0usize;
    for l in 1..4usize {
        assert!(ws_mix.has_aegon_experts(l));
        assert_eq!(ws_mix.layer_expert_had_log2(l), 6);
        assert_eq!(ws_mix.hadamard_log2(&format!("blk.{l}.attn_q.weight")), 0);
        assert_eq!(ws_mix.hadamard_log2(&format!("blk.{l}.ffn_gate_shexp.weight")), 0);
        let dts = ws_mix.layer_expert_dtypes(l).unwrap();
        assert_eq!(dts.len(), num_experts);
        for (e, &dt) in dts.iter().enumerate() {
            match dt {
                ExpertDType::Q3G32 => total_q3 += 1,
                ExpertDType::Q2G64 => total_q2 += 1,
                other => panic!("unexpected dtype {other:?}"),
            }
            let loc = ws_mix.aegon_expert_location(l, e).unwrap();
            assert!(loc.aligned_4k);
            assert_eq!(loc.file_offset % EXPERT_ALIGN, 0);
            assert_eq!(loc.payload_len, dt.record_bytes(hs, 64));
            assert_eq!(ws_mix.expert_bytes(l, e).unwrap().len(), loc.payload_len);
        }
    }
    assert_eq!(total_q3, 9, "budget=1.15 on 18 experts should upgrade 50% (9) to Q3_G32");
    assert_eq!(total_q2, 9);

    // repack copies already-4K-aligned new-layout pack unchanged, and converts legacy to match 4K byte-for-byte
    let rep_same = repack_aegon_align_4k(&out_mix_4k, &out_mix_repack_same, true, false).unwrap();
    assert_eq!(rep_same.input_bytes, rep_same.output_bytes);
    assert_eq!(
        std::fs::read(&out_mix_4k).unwrap(),
        std::fs::read(&out_mix_repack_same).unwrap(),
        "repack must copy already-4K-aligned new-layout pack byte-for-byte unchanged"
    );
    repack_aegon_align_4k(&out_mix_leg, &out_mix_repack_leg, true, false).unwrap();
    assert_eq!(
        std::fs::read(&out_mix_4k).unwrap(),
        std::fs::read(&out_mix_repack_leg).unwrap(),
        "repack of legacy new-layout pack must match 4K-aligned pack byte-for-byte"
    );

    // 5. All-Q3 budget (1.40x) upgrades all 18 experts to Q3_G32 and omits blk.L.exps_map
    let out_all_q3 = test_tmp_file("hf_gqa_moe_stage3_allq3.aegon");
    let mut opts_all_q3 = opts_mix.clone();
    opts_all_q3.moe_mixed_budget = Some(1.40);
    pack_file(&dir, &out_all_q3, &opts_all_q3, &mut |_| true).unwrap();
    let ws_q3 = WeightSource::open(&out_all_q3).unwrap();
    for l in 1..4usize {
        assert_eq!(ws_q3.layer_expert_dtypes(l).unwrap(), vec![ExpertDType::Q3G32; num_experts]);
        assert!(!ws_q3.has_tensor(&format!("blk.{l}.exps_map")));
    }

    // 6. Old 3D pack still works through repack_aegon_align_4k
    let out_old_3d = test_tmp_file("hf_gqa_moe_stage3_old3d.aegon");
    let out_old_3d_rep = test_tmp_file("hf_gqa_moe_stage3_old3d_rep.aegon");
    pack_file(&dir, &out_old_3d, &PackOptions::new(PackProfile::Q3M), &mut |_| true).unwrap();
    repack_aegon_align_4k(&out_old_3d, &out_old_3d_rep, true, false).unwrap();
    assert!(WeightSource::open(&out_old_3d_rep).unwrap().has_tensor("blk.1.ffn_gate_exps.weight"));

    for p in [
        &out_gptq,
        &rep_path,
        &out_mix_4k,
        &out_mix_leg,
        &out_mix_repack_same,
        &out_mix_repack_leg,
        &out_all_q3,
        &out_old_3d,
        &out_old_3d_rep,
    ] {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_dir_all(&calib_dir);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pack_hf_gqa_dense_moe_trunk_gptq_had64_and_copy_experts() {
    use crate::gptq::write_triu_f64_hessian;
    use crate::quant::dequantize_row_q4_g32;

    // 4 layers: layer 0 dense, layers 1..4 MoE (6 experts, top_k=2, hs=64, attn_o=64, inter=128, exp=64, shared=64)
    let cfg_json = r#"{
            "model_type": "minicpm5_moe",
            "vocab_size": 260,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "bos_token_id": 0,
            "eos_token_id": [1, 257],
            "moe_intermediate_size": 64,
            "n_routed_experts": 6,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "use_gated_attention": true,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true
        }"#;
    let dir = test_tmp_file("hf_gqa_moe_trunk_gptq");
    build_tiny_hf_minicpm5_moe_dir(&dir, cfg_json, 4, 1, 6, 1, false);

    // 1. Build base mixed pack (Q2_G64 + Q3_G32 experts, unrotated RTN trunk) via calib
    let calib_dir = test_tmp_file("hf_gqa_moe_trunk_gptq_calib");
    let _ = std::fs::remove_dir_all(&calib_dir);
    let th_dir = calib_dir.join("trunk_hess");
    std::fs::create_dir_all(&th_dir).unwrap();

    let hs = 64usize;
    let n_tok = 96usize;
    let topk = 2usize;
    let num_experts = 6usize;
    std::fs::write(
        calib_dir.join("meta.txt"),
        format!(
            "version=1\nmodel=synth\nhidden={hs}\nlayers=4\ntopk={topk}\nexperts={num_experts}\ntokens={n_tok}\ndocs=4\ndoc_lens=24,24,24,24\n"
        ),
    )
    .unwrap();
    let mut st = 0x9988_7766_5544_3322u64;
    let mut next_f = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    for l in 1..4usize {
        let mut xb = Vec::with_capacity(n_tok * hs * 2);
        let mut eb = Vec::with_capacity(n_tok * topk);
        let mut wb = Vec::with_capacity(n_tok * topk * 2);
        for t in 0..n_tok {
            for _ in 0..hs {
                xb.extend_from_slice(&f32_to_f16(next_f()).to_le_bytes());
            }
            eb.push(((t + l) % num_experts) as u8);
            eb.push(((t + l + 2) % num_experts) as u8);
            wb.extend_from_slice(&f32_to_f16(0.6 * 3.66).to_le_bytes());
            wb.extend_from_slice(&f32_to_f16(0.4 * 3.66).to_le_bytes());
        }
        let pfx = format!("layer{l:02}");
        std::fs::write(calib_dir.join(format!("{pfx}.x.f16")), xb).unwrap();
        std::fs::write(calib_dir.join(format!("{pfx}.eid.u8")), eb).unwrap();
        std::fs::write(calib_dir.join(format!("{pfx}.w.f16")), wb).unwrap();
    }

    // Helper to create strongly correlated SPD Hessian H = (1/M) X^T X
    let mut make_corr_hess = |cols: usize| -> Vec<f64> {
        let m = cols * 3;
        let mut basis = vec![0.0f64; 4 * cols];
        for v in &mut basis {
            *v = next_f() as f64;
        }
        let mut h = vec![0.0f64; cols * cols];
        let mut x = vec![0.0f64; cols];
        for _ in 0..m {
            let c0 = (next_f() as f64) * 12.0;
            let c1 = (next_f() as f64) * 8.0;
            let c2 = (next_f() as f64) * 4.0;
            let c3 = (next_f() as f64) * 2.0;
            for j in 0..cols {
                x[j] = c0 * basis[j]
                    + c1 * basis[cols + j]
                    + c2 * basis[2 * cols + j]
                    + c3 * basis[3 * cols + j]
                    + (next_f() as f64) * 0.25;
            }
            for i in 0..cols {
                let xi = x[i];
                for j in i..cols {
                    h[i * cols + j] += xi * x[j];
                }
            }
        }
        for i in 0..cols {
            h[i * cols + i] /= m as f64;
            for j in (i + 1)..cols {
                let v = h[i * cols + j] / (m as f64);
                h[i * cols + j] = v;
                h[j * cols + i] = v;
            }
        }
        h
    };

    std::fs::write(
        th_dir.join("meta.txt"),
        "version=1\nformat=triu_f64_le\nmodel=synth\ntokens=96\ndocs=4\nlayers=4\nfirst_moe_layer=1\nhidden=64\nattn_o_cols=64\ndense_inter=128\nshared_inter=64\n",
    )
    .unwrap();
    let h_l0_attn = make_corr_hess(64);
    write_triu_f64_hessian(&th_dir.join("layer00.attn_in.triu.f64"), &h_l0_attn, 64).unwrap();
    write_triu_f64_hessian(&th_dir.join("layer00.attn_o_in.triu.f64"), &make_corr_hess(64), 64).unwrap();
    write_triu_f64_hessian(&th_dir.join("layer00.mlp_in.triu.f64"), &make_corr_hess(64), 64).unwrap();
    write_triu_f64_hessian(&th_dir.join("layer00.mlp_down_in.triu.f64"), &make_corr_hess(128), 128).unwrap();
    for l in 1..4usize {
        write_triu_f64_hessian(&th_dir.join(format!("layer{l:02}.attn_in.triu.f64")), &make_corr_hess(64), 64).unwrap();
        write_triu_f64_hessian(&th_dir.join(format!("layer{l:02}.attn_o_in.triu.f64")), &make_corr_hess(64), 64).unwrap();
        write_triu_f64_hessian(&th_dir.join(format!("layer{l:02}.shared_in.triu.f64")), &make_corr_hess(64), 64).unwrap();
        write_triu_f64_hessian(&th_dir.join(format!("layer{l:02}.shared_down_in.triu.f64")), &make_corr_hess(64), 64).unwrap();
    }
    let h_lm = make_corr_hess(64);
    write_triu_f64_hessian(&th_dir.join("lm_head_in.triu.f64"), &h_lm, 64).unwrap();

    // Pack base mixed archive (unrotated RTN trunk)
    let out_base = test_tmp_file("hf_gqa_moe_trunk_base.aegon");
    let mut opts_base = PackOptions::new(PackProfile::Q2M);
    opts_base.calib_dir = Some(calib_dir.clone());
    opts_base.calib_holdout = Some(false);
    opts_base.moe_mixed_budget = Some(1.15);
    opts_base.moe_mixed_pin_super = 1;
    pack_file(&dir, &out_base, &opts_base, &mut |_| true).unwrap();

    // 2. Pack trunk GPTQ (unrotated, had=0) + copy experts from base
    let out_t0 = test_tmp_file("hf_gqa_moe_trunk_t0.aegon");
    let mut opts_t0 = PackOptions::new(PackProfile::Q2M);
    opts_t0.calib_dir = Some(calib_dir.clone());
    opts_t0.trunk_gptq = true;
    opts_t0.trunk_had_log2 = 0;
    opts_t0.copy_experts_from = Some(out_base.clone());
    pack_file(&dir, &out_t0, &opts_t0, &mut |_| true).unwrap();

    // 3. Pack trunk GPTQ + Had64 (had=6) + copy experts from base
    let out_t64 = test_tmp_file("hf_gqa_moe_trunk_t64.aegon");
    let mut opts_t64 = PackOptions::new(PackProfile::Q2M);
    opts_t64.calib_dir = Some(calib_dir.clone());
    opts_t64.trunk_gptq = true;
    opts_t64.trunk_had_log2 = 6;
    opts_t64.copy_experts_from = Some(out_base.clone());
    let est_t64 = estimate_pack_plan(&dir, &opts_t64).unwrap();
    assert!(est_t64.estimated_payload_bytes > 0);
    pack_file(&dir, &out_t64, &opts_t64, &mut |_| true).unwrap();

    // Verify flags & exact byte-for-byte expert copy
    let af_base = AegonFile::open(&out_base).unwrap();
    let af_t0 = AegonFile::open(&out_t0).unwrap();
    let af_t64 = AegonFile::open(&out_t64).unwrap();

    // lm_head is ALWAYS unrotated
    assert_eq!(af_t0.tensor("output.weight").unwrap().0.had_log2(), 0);
    assert_eq!(af_t64.tensor("output.weight").unwrap().0.had_log2(), 0);

    for l in 0..4usize {
        let p = format!("blk.{l}");
        for suf in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"] {
            let name = format!("{p}.{suf}");
            assert_eq!(af_t0.tensor(&name).unwrap().0.had_log2(), 0);
            assert_eq!(af_t64.tensor(&name).unwrap().0.had_log2(), 6, "{name}");
        }
        if l == 0 {
            for suf in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                let name = format!("{p}.{suf}");
                assert_eq!(af_t0.tensor(&name).unwrap().0.had_log2(), 0);
                assert_eq!(af_t64.tensor(&name).unwrap().0.had_log2(), 6, "{name}");
            }
        } else {
            for suf in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"] {
                let name = format!("{p}.{suf}");
                assert_eq!(af_t0.tensor(&name).unwrap().0.had_log2(), 0);
                assert_eq!(af_t64.tensor(&name).unwrap().0.had_log2(), 6, "{name}");
            }
            // Byte-for-byte expert records & exps_map copy
            for fmt in ExpertDType::ALL {
                let name = fmt.tensor_name(l);
                match af_base.tensor(&name) {
                    Ok((eb, bb)) => {
                        for af_x in [&af_t0, &af_t64] {
                            let (ex, bx) = af_x.tensor(&name).unwrap();
                            assert_eq!(ex.dtype, eb.dtype);
                            assert_eq!(ex.shape, eb.shape);
                            assert_eq!(ex.flags, eb.flags);
                            assert_eq!(bx, bb, "expert payload mismatch for {name}");
                        }
                    }
                    Err(_) => {
                        assert!(af_t0.tensor(&name).is_err());
                        assert!(af_t64.tensor(&name).is_err());
                    }
                }
            }
            let map_name = format!("{p}.exps_map");
            let (mb_e, mb_b) = af_base.tensor(&map_name).unwrap();
            for af_x in [&af_t0, &af_t64] {
                let (mx_e, mx_b) = af_x.tensor(&map_name).unwrap();
                assert_eq!(mx_e.shape, mb_e.shape);
                assert_eq!(mx_b, mb_b, "exps_map mismatch for {map_name}");
            }
        }
    }

    // Verify GPTQ (both t0 and t64) strictly lowers weighted output MSE vs RTN on blk.0.attn_k & lm_head
    let shards = StShardSet::open(&dir).unwrap();
    let eval_q4_mse = |af: &AegonFile, aegon_name: &str, hf_name: &str, h: &[f64]| -> f64 {
        let (e, b) = af.tensor(aegon_name).unwrap();
        let rows = e.shape[0] as usize;
        let cols = e.shape[1] as usize;
        let had = e.had_log2();
        let mut w_ref = vec![0.0f32; rows * cols];
        shards.read_matrix_f32_rot(hf_name, rows, cols, 0, &mut w_ref).unwrap();

        let sc_off = q4_g32_scales_offset(rows, cols);
        let q_stride = cols / 2;
        let s_stride = (cols / 32) * 2;
        let (qs_p, sc_p) = b.split_at(sc_off);
        let mut mse = 0.0f64;
        let mut row_q = vec![0.0f32; cols];
        let mut diff = vec![0.0f64; cols];
        for r in 0..rows {
            dequantize_row_q4_g32(
                &qs_p[r * q_stride..(r + 1) * q_stride],
                &sc_p[r * s_stride..(r + 1) * s_stride],
                &mut row_q,
            );
            if had > 0 {
                // W_rot = W R => deq W = W_rot R (R is symmetric orthogonal)
                fwht_inplace(&mut row_q, had);
            }
            for c in 0..cols {
                diff[c] = (w_ref[r * cols + c] - row_q[c]) as f64;
            }
            for i in 0..cols {
                let mut s = 0.0f64;
                for j in 0..cols {
                    s += h[i * cols + j] * diff[j];
                }
                mse += diff[i] * s;
            }
        }
        mse
    };
    let mse_k_rtn = eval_q4_mse(&af_base, "blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight", &h_l0_attn);
    let mse_k_t0 = eval_q4_mse(&af_t0, "blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight", &h_l0_attn);
    let mse_k_t64 = eval_q4_mse(&af_t64, "blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight", &h_l0_attn);
    assert!(mse_k_t0 < mse_k_rtn * 0.80, "t0 k_proj MSE {mse_k_t0:.3e} vs RTN {mse_k_rtn:.3e}");
    assert!(mse_k_t64 < mse_k_rtn * 0.80, "t64 k_proj MSE {mse_k_t64:.3e} vs RTN {mse_k_rtn:.3e}");

    let mse_lm_rtn = eval_q4_mse(&af_base, "output.weight", "lm_head.weight", &h_lm);
    let mse_lm_t64 = eval_q4_mse(&af_t64, "output.weight", "lm_head.weight", &h_lm);
    assert!(mse_lm_t64 < mse_lm_rtn * 0.80, "lm_head GPTQ MSE {mse_lm_t64:.3e} vs RTN {mse_lm_rtn:.3e}");

    // 4. Negative validation checks
    let out_bad = test_tmp_file("hf_gqa_moe_trunk_bad.aegon");
    // (a) trunk_had_log2 without trunk_gptq
    let mut bad1 = PackOptions::new(PackProfile::Q2M);
    bad1.trunk_had_log2 = 6;
    assert!(pack_file(&dir, &out_bad, &bad1, &mut |_| true).is_err());
    // (b) copy_experts_from combined with moe_mixed_budget
    let mut bad2 = opts_t64.clone();
    bad2.moe_mixed_budget = Some(1.0);
    assert!(pack_file(&dir, &out_bad, &bad2, &mut |_| true).is_err());
    // (c) copy_experts_from alignment mismatch (source is 4K, requested legacy)
    let mut bad3 = opts_t64.clone();
    bad3.align_experts_4k = false;
    assert!(pack_file(&dir, &out_bad, &bad3, &mut |_| true).is_err());
    // (d) copy_experts_from mismatched model dimensions (num_experts=4 vs 6)
    let cfg_mismatch = cfg_json.replace("\"n_routed_experts\": 6", "\"n_routed_experts\": 4");
    let dir_mm = test_tmp_file("hf_gqa_moe_trunk_mm");
    build_tiny_hf_minicpm5_moe_dir(&dir_mm, &cfg_mismatch, 4, 1, 4, 1, false);
    let mut bad4 = PackOptions::new(PackProfile::Q2M);
    bad4.copy_experts_from = Some(out_base.clone());
    assert!(pack_file(&dir_mm, &out_bad, &bad4, &mut |_| true).is_err());

    // (e) unfactorizable (all-zero) trunk Hessian errors naming the Hessian file (never silently falls back to RTN)
    write_triu_f64_hessian(&th_dir.join("layer00.attn_in.triu.f64"), &vec![0.0f64; 64 * 64], 64).unwrap();
    let err_bad_h = pack_file(&dir, &out_bad, &opts_t64, &mut |_| true).unwrap_err();
    let err_bad_h_msg = err_bad_h.to_string();
    assert!(
        err_bad_h_msg.contains("layer00.attn_in.triu.f64"),
        "expected trunk Hessian error to name layer00.attn_in.triu.f64, got: {err_bad_h_msg}"
    );

    // (f) --moe-mixed-per-layer end-to-end packing (equal Q3 counts + remainder rule) and flag conflicts
    let out_per_layer = test_tmp_file("hf_gqa_moe_per_layer.aegon");
    let mut opts_pl = PackOptions::new(PackProfile::Q2M);
    opts_pl.calib_dir = Some(calib_dir.clone());
    opts_pl.calib_holdout = Some(false);
    // 3 MoE layers × 6 experts = 18 experts; each upgrade adds 0.5/18x.
    // budget = 0.90 + 10/36 + 1e-6 -> 10 Q3 total => L1: 4, L2: 3, L3: 3
    opts_pl.moe_mixed_budget = Some(0.90 + 10.0 / 36.0 + 1e-4);
    opts_pl.moe_mixed_per_layer = true;
    opts_pl.moe_mixed_pin_super = 0;
    pack_file(&dir, &out_per_layer, &opts_pl, &mut |_| true).unwrap();
    let ws_pl = WeightSource::open(&out_per_layer).unwrap();
    let q3_counts: Vec<usize> = (1..4)
        .map(|l| {
            ws_pl
                .layer_expert_dtypes(l)
                .unwrap()
                .iter()
                .filter(|&&d| d == ExpertDType::Q3G32)
                .count()
        })
        .collect();
    assert_eq!(q3_counts, vec![4, 3, 3], "expected equal Q3 counts with remainder on L1");
    let _ = std::fs::remove_file(&out_per_layer);

    // Flag conflict: --moe-mixed-per-layer + --moe-mixed-layer-norm rejected
    let mut bad_pl_ln = opts_pl.clone();
    bad_pl_ln.moe_mixed_layer_norm = true;
    assert!(pack_file(&dir, &out_bad, &bad_pl_ln, &mut |_| true).is_err());
    // Flag conflict: --moe-mixed-per-layer without --moe-mixed rejected
    let mut bad_pl_nobudget = PackOptions::new(PackProfile::Q2M);
    bad_pl_nobudget.moe_mixed_per_layer = true;
    assert!(pack_file(&dir, &out_bad, &bad_pl_nobudget, &mut |_| true).is_err());

    for p in [&out_base, &out_t0, &out_t64, &out_bad] {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_dir_all(&calib_dir);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir_mm);
}
