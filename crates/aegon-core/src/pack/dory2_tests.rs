use super::*;
use crate::dory2::{Dory2LayerKind, Dory2Region};
use crate::tokenizer::PreTokenizer;

fn make_bf16_tensor(n: usize, seed: u32) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(n * 2);
    let mut vals = Vec::with_capacity(n);
    let mut x = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    for _ in 0..n {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        let f = (((x >> 8) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.4;
        let b = f32_to_bf16(f);
        bytes.extend_from_slice(&b.to_le_bytes());
        vals.push(f64::from(bf16_to_f32(b)));
    }
    (bytes, vals)
}

fn write_safetensors_file(path: &Path, entries: &[(&str, &str, &[usize], &[u8])]) {
    let mut hdr_parts = Vec::with_capacity(entries.len());
    let mut offset = 0usize;
    for &(name, dtype, shape, data) in entries {
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        let end = offset + data.len();
        hdr_parts.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{offset},{end}]}}",
            shape_s.join(",")
        ));
        offset = end;
    }
    let hdr_json = format!("{{{}}}", hdr_parts.join(","));
    let hdr_bytes = hdr_json.as_bytes();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
    f.write_all(hdr_bytes).unwrap();
    for &(_, _, _, data) in entries {
        f.write_all(data).unwrap();
    }
}

fn minimal_dory2_tokenizer_json() -> String {
    let mut vocab_entries = Vec::new();
    let mut extra = 0u32;
    for b in 0usize..256 {
        let printable = (b'!' as usize..=b'~' as usize).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
        let ch = if printable {
            b as u8 as char
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        let esc = match ch {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            c => c.to_string(),
        };
        vocab_entries.push(format!("\"{esc}\":{}", b + 16));
    }
    vocab_entries.push("\"<unk>\":0".into());
    vocab_entries.push("\"<s>\":1".into());
    vocab_entries.push("\"</s>\":2".into());
    vocab_entries.push("\"<|im_start|>\":10".into());
    vocab_entries.push("\"<|im_end|>\":11".into());
    vocab_entries.push("\"<think>\":12".into());
    vocab_entries.push("\"</think>\":13".into());
    let pat = r#"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#;
    let pat_esc = pat.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        r#"{{
            "normalizer": null,
            "pre_tokenizer": {{
                "type": "Sequence",
                "pretokenizers": [
                    {{"type": "Split", "pattern": {{"Regex": "{pat_esc}"}}, "behavior": "Isolated", "invert": false}},
                    {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}}
                ]
            }},
            "added_tokens": [
                {{"id": 0, "content": "<unk>", "special": true}},
                {{"id": 1, "content": "<s>", "special": true}},
                {{"id": 2, "content": "</s>", "special": true}},
                {{"id": 10, "content": "<|im_start|>", "special": true}},
                {{"id": 11, "content": "<|im_end|>", "special": true}},
                {{"id": 12, "content": "<think>", "special": false}},
                {{"id": 13, "content": "</think>", "special": false}}
            ],
            "model": {{
                "type": "BPE",
                "ignore_merges": true,
                "vocab": {{{}}},
                "merges": []
            }}
        }}"#,
        vocab_entries.join(",")
    )
}

struct SyntheticDory2Dir {
    dir: PathBuf,
    tensors_f64: HashMap<String, Vec<f64>>,
}

impl Drop for SyntheticDory2Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn create_synthetic_dory2_hf(
    tag: &str,
    extra_tensor: Option<(&str, Vec<usize>)>,
    omit_tensor: Option<&str>,
    bad_shape_tensor: Option<(&str, Vec<usize>)>,
    bad_layer_type: Option<&str>,
) -> SyntheticDory2Dir {
    let dir = std::env::temp_dir().join(format!(
        "aegon_dory2_pack_test_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let vocab = 320usize;
    let hs = 64usize;
    let inter = 128usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let hd = 16usize;
    let v_heads = 4usize;
    let v_dim = 16usize;
    let k_heads = 2usize;
    let k_dim = 16usize;
    let writes = 3usize;
    let conv_k = 4usize;
    let rank = 32usize;
    let cond_dim = 16usize;
    let v_tot = v_heads * v_dim;
    let k_tot = k_heads * k_dim;
    let conv_ch = writes * (v_tot + k_tot) + k_tot;

    let layer_types = [
        "linear_attention",
        "mlp",
        "full_attention",
        bad_layer_type.unwrap_or("linear_attention"),
        "mlp",
        "full_attention",
    ];
    let lt_json: Vec<String> = layer_types.iter().map(|s| format!("\"{s}\"")).collect();
    let cfg_json = format!(
        r#"{{
            "architectures": ["Dory2ForCausalLM"],
            "model_type": "dory2",
            "vocab_size": {vocab},
            "hidden_size": {hs},
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-05,
            "max_position_embeddings": 4096,
            "bos_token_id": 1,
            "eos_token_id": 11,
            "num_hidden_layers": 6,
            "num_attention_heads": {n_heads},
            "num_key_value_heads": {n_kv},
            "head_dim": {hd},
            "intermediate_size": {inter},
            "hidden_act": "relu2",
            "linear_num_value_heads": {v_heads},
            "linear_value_head_dim": {v_dim},
            "linear_num_key_heads": {k_heads},
            "linear_key_head_dim": {k_dim},
            "linear_conv_kernel_dim": {conv_k},
            "linear_num_householder": {writes},
            "n_input_layers": 2,
            "n_recurrent_layers": 2,
            "n_output_layers": 2,
            "n_recurrent_loops": 4,
            "loop_conditioning_hidden_size": {cond_dim},
            "loop_conditioning_max_loops": 4,
            "loop_adapter_rank": {rank},
            "loop_input_mixing": true,
            "layer_types": [{}]
        }}"#,
        lt_json.join(",")
    );
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"bos_token_id": 1, "eos_token_id": [2, 11]}"#,
    )
    .unwrap();
    std::fs::write(dir.join("tokenizer.json"), minimal_dory2_tokenizer_json()).unwrap();

    let mut specs: Vec<(String, Vec<usize>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, hs]),
        ("lm_head.weight".into(), vec![vocab, hs]),
        ("model.norm_f.weight".into(), vec![hs]),
        ("model.loop_conditioner.mlp.0.weight".into(), vec![cond_dim, 2 * cond_dim]),
        ("model.loop_conditioner.mlp.0.bias".into(), vec![cond_dim]),
        ("model.loop_conditioner.mlp.2.weight".into(), vec![cond_dim, cond_dim]),
        ("model.loop_conditioner.mlp.2.bias".into(), vec![cond_dim]),
        ("model.loop_seam.entry_norm.weight".into(), vec![hs]),
        ("model.state_update.base_alpha_raw".into(), vec![hs]),
        ("model.loop_seam.entry_gamma.weight".into(), vec![hs, cond_dim]),
        ("model.loop_seam.entry_gamma.bias".into(), vec![hs]),
        ("model.loop_seam.entry_beta.weight".into(), vec![hs, cond_dim]),
        ("model.loop_seam.entry_beta.bias".into(), vec![hs]),
        ("model.loop_seam.input_mix.weight".into(), vec![hs, cond_dim]),
        ("model.loop_seam.input_mix.bias".into(), vec![hs]),
        ("model.loop_seam.exit_gate.weight".into(), vec![hs, cond_dim]),
        ("model.loop_seam.exit_gate.bias".into(), vec![hs]),
        ("model.state_update.proj.weight".into(), vec![hs, hs]),
        ("model.state_update.proj.bias".into(), vec![hs]),
    ];

    let kinds = [
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Attention,
        Dory2LayerKind::Gdp,
        Dory2LayerKind::Mlp,
        Dory2LayerKind::Attention,
    ];
    for (l, &kind) in kinds.iter().enumerate() {
        let p = format!("model.layers.{l}");
        specs.push((format!("{p}.norm.weight"), vec![hs]));
        match kind {
            Dory2LayerKind::Gdp => {
                specs.push((format!("{p}.mixer.v_proj.weight"), vec![writes * v_tot, hs]));
                specs.push((format!("{p}.mixer.k_proj.weight"), vec![writes * k_tot, hs]));
                specs.push((format!("{p}.mixer.q_proj.weight"), vec![k_tot, hs]));
                specs.push((format!("{p}.mixer.z_proj.weight"), vec![v_tot, hs]));
                specs.push((format!("{p}.mixer.b_proj.weight"), vec![writes * v_heads, hs]));
                specs.push((format!("{p}.mixer.a_proj.weight"), vec![v_heads, hs]));
                specs.push((format!("{p}.mixer.conv1d.weight"), vec![conv_ch, 1, conv_k]));
                specs.push((format!("{p}.mixer.A_log"), vec![v_heads]));
                specs.push((format!("{p}.mixer.dt_bias"), vec![v_heads]));
                specs.push((format!("{p}.mixer.norm.weight"), vec![v_tot]));
                specs.push((format!("{p}.mixer.out_proj.weight"), vec![hs, v_tot]));
            }
            Dory2LayerKind::Attention => {
                specs.push((format!("{p}.mixer.q_proj.weight"), vec![n_heads * hd, hs]));
                specs.push((format!("{p}.mixer.k_proj.weight"), vec![n_kv * hd, hs]));
                specs.push((format!("{p}.mixer.v_proj.weight"), vec![n_kv * hd, hs]));
                specs.push((format!("{p}.mixer.o_proj.weight"), vec![hs, n_heads * hd]));
            }
            Dory2LayerKind::Mlp => {
                specs.push((format!("{p}.mixer.up_proj.weight"), vec![inter, hs]));
                specs.push((format!("{p}.mixer.down_proj.weight"), vec![hs, inter]));
            }
        }
        if l >= 2 {
            let lc = format!("{p}.loop_conditioning");
            specs.push((format!("{lc}.down_proj.weight"), vec![rank, hs]));
            specs.push((format!("{lc}.up_proj.weight"), vec![hs, rank]));
            specs.push((format!("{lc}.gamma_head.weight"), vec![hs, cond_dim]));
            specs.push((format!("{lc}.gamma_head.bias"), vec![hs]));
            specs.push((format!("{lc}.beta_head.weight"), vec![hs, cond_dim]));
            specs.push((format!("{lc}.beta_head.bias"), vec![hs]));
            specs.push((format!("{lc}.gate_head.weight"), vec![hs, cond_dim]));
            specs.push((format!("{lc}.gate_head.bias"), vec![hs]));
            specs.push((format!("{lc}.adapter_gate.weight"), vec![rank, cond_dim]));
            specs.push((format!("{lc}.adapter_gate.bias"), vec![rank]));
        }
    }

    if let Some((ename, eshape)) = extra_tensor {
        specs.push((ename.to_string(), eshape));
    }

    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut tensors_f64 = HashMap::new();
    for (idx, (name, mut shape)) in specs.into_iter().enumerate() {
        if omit_tensor == Some(name.as_str()) {
            continue;
        }
        if let Some((bname, ref bshape)) = bad_shape_tensor
            && bname == name
        {
            shape = bshape.clone();
        }
        let n: usize = shape.iter().product();
        let (bytes, vals) = make_bf16_tensor(n, (idx as u32) + 1);
        tensors_f64.insert(name.clone(), vals);
        owned.push((name, shape, bytes));
    }

    let split = owned.len() / 2;
    let s1: Vec<(&str, &str, &[usize], &[u8])> = owned[..split]
        .iter()
        .map(|(n, s, b)| (n.as_str(), "BF16", s.as_slice(), b.as_slice()))
        .collect();
    let s2: Vec<(&str, &str, &[usize], &[u8])> = owned[split..]
        .iter()
        .map(|(n, s, b)| (n.as_str(), "BF16", s.as_slice(), b.as_slice()))
        .collect();
    write_safetensors_file(&dir.join("model-00001-of-00002.safetensors"), &s1);
    write_safetensors_file(&dir.join("model-00002-of-00002.safetensors"), &s2);

    let mut wm = Vec::with_capacity(owned.len());
    for (i, (n, _, _)) in owned.iter().enumerate() {
        let shard = if i < split {
            "model-00001-of-00002.safetensors"
        } else {
            "model-00002-of-00002.safetensors"
        };
        wm.push(format!("\"{n}\":\"{shard}\""));
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"metadata\":{{}},\"weight_map\":{{{}}}}}", wm.join(",")),
    )
    .unwrap();

    SyntheticDory2Dir { dir, tensors_f64 }
}

fn ref_linear_f64(w: &[f64], b: &[f64], x: &[f64], out_dim: usize, in_dim: usize) -> Vec<f64> {
    (0..out_dim)
        .map(|o| {
            let mut acc = b[o];
            for j in 0..in_dim {
                acc += w[o * in_dim + j] * x[j];
            }
            acc
        })
        .collect()
}

fn ref_cond(tensors: &HashMap<String, Vec<f64>>, d: usize, progress: f64, budget: f64) -> Vec<f64> {
    let half = d / 2;
    let fr: Vec<f64> = (0..half)
        .map(|i| (-100.0_f64.ln() * (i as f64) / (half as f64)).exp())
        .collect();
    let mut x = Vec::with_capacity(2 * d);
    for v in [progress, budget] {
        for &f in &fr {
            x.push((v * f * 100.0).cos());
        }
        for &f in &fr {
            x.push((v * f * 100.0).sin());
        }
    }
    let mut h = ref_linear_f64(
        &tensors["model.loop_conditioner.mlp.0.weight"],
        &tensors["model.loop_conditioner.mlp.0.bias"],
        &x,
        d,
        2 * d,
    );
    for v in &mut h {
        *v = *v / (1.0 + (-*v).exp());
    }
    ref_linear_f64(
        &tensors["model.loop_conditioner.mlp.2.weight"],
        &tensors["model.loop_conditioner.mlp.2.bias"],
        &h,
        d,
        d,
    )
}

#[test]
fn dory2_pack_q4_and_bf16_roundtrip_and_tables() {
    let syn = create_synthetic_dory2_hf("ok", None, None, None, None);
    let out_q4 = syn.dir.join("out_q4.aegon");
    let out_bf16 = syn.dir.join("out_bf16.aegon");

    for (profile, out_path) in [(PackProfile::Q4, &out_q4), (PackProfile::Bf16, &out_bf16)] {
        let opts = PackOptions::new(profile);
        let est = estimate_pack_plan(&syn.dir, &opts).unwrap();
        assert_eq!(est.arch, ModelArch::Dory2);
        assert_eq!(est.arch_id, ArchId::Dory2);

        let summary = pack_file(&syn.dir, out_path, &opts, &mut |_| true).unwrap();
        assert_eq!(summary.arch, ModelArch::Dory2);
        assert_eq!(summary.profile, profile);

        let af = AegonFile::open(out_path).unwrap();
        assert_eq!(af.header.arch_id, ArchId::Dory2);
        assert_eq!(af.tensors.len(), est.planned_tensor_count);
        let actual_payload: u64 = af.tensors.iter().map(|t| t.data_size).sum();
        assert_eq!(actual_payload, est.estimated_payload_bytes);

        let ws = WeightSource::open(out_path).unwrap();
        assert_eq!(ws.arch(), ModelArch::Dory2);
        let cfg = ws.load_dory2_config().unwrap();
        assert_eq!(cfg.num_layers(), 6);
        assert_eq!(cfg.default_loops, 2);
        assert_eq!(cfg.max_loops, 4);
        assert_eq!(cfg.eos_token_ids, vec![2, 11]);

        let tok = ws.load_tokenizer().unwrap();
        assert_eq!(tok.pre_tokenizer, PreTokenizer::ByteLevelDory2);
        assert!(!tok.add_bos_default);

        assert!(!ws.has_tensor("model.loop_conditioner.mlp.0.weight"));
        assert!(!ws.has_tensor("blk.0.loop_gamma"));
        assert!(!ws.has_tensor("blk.1.loop_down.weight"));

        assert_eq!(ws.matrix_shape("token_embd.weight").unwrap(), (320, 64));
        assert_eq!(ws.matrix_shape("output.weight").unwrap(), (320, 64));
        assert_eq!(ws.read_f32_vec("output_norm.weight").unwrap().len(), 64);
        assert_eq!(ws.matrix_shape("loop.state_proj.weight").unwrap(), (64, 64));
        assert_eq!(ws.read_f32_vec("loop.state_proj.bias").unwrap().len(), 64);

        let base_alpha = ws.read_f32_vec("loop.base_alpha").unwrap();
        for (i, &got) in base_alpha.iter().enumerate() {
            let x = syn.tensors_f64["model.state_update.base_alpha_raw"][i];
            let want = ((1.0 + x.exp()).ln()) as f32;
            assert!((got - want).abs() <= 1e-6, "base_alpha[{i}] got={got} want={want}");
        }

        let entry_gamma = ws.read_f32_vec("loop.entry_gamma").unwrap();
        let entry_beta = ws.read_f32_vec("loop.entry_beta").unwrap();
        let input_mix = ws.read_f32_vec("loop.input_mix").unwrap();
        let exit_gate = ws.read_f32_vec("loop.exit_gate").unwrap();
        assert_eq!(entry_gamma.len(), 10 * 64);
        assert_eq!(exit_gate.len(), 10 * 64);

        for loops in 1..=4usize {
            let budget = (loops as f64) / 4.0;
            for k in 0..loops {
                let row_idx = cfg.cond_index(loops, k);
                let cv = ref_cond(&syn.tensors_f64, 16, ((k + 1) as f64) / (loops as f64), budget);
                let eg_row = &entry_gamma[row_idx * 64..(row_idx + 1) * 64];
                let eb_row = &entry_beta[row_idx * 64..(row_idx + 1) * 64];
                let im_row = &input_mix[row_idx * 64..(row_idx + 1) * 64];
                let xg_row = &exit_gate[row_idx * 64..(row_idx + 1) * 64];
                if k == 0 {
                    assert!(eg_row.iter().all(|&v| v == 0.0));
                    assert!(eb_row.iter().all(|&v| v == 0.0));
                    assert!(im_row.iter().all(|&v| v == 0.0));
                } else {
                    let want_eg = ref_linear_f64(
                        &syn.tensors_f64["model.loop_seam.entry_gamma.weight"],
                        &syn.tensors_f64["model.loop_seam.entry_gamma.bias"],
                        &cv,
                        64,
                        16,
                    );
                    for j in 0..64 {
                        assert_eq!(eg_row[j], want_eg[j] as f32);
                    }
                }
                let want_xg = ref_linear_f64(
                    &syn.tensors_f64["model.loop_seam.exit_gate.weight"],
                    &syn.tensors_f64["model.loop_seam.exit_gate.bias"],
                    &cv,
                    64,
                    16,
                );
                for j in 0..64 {
                    assert_eq!(xg_row[j], want_xg[j] as f32);
                }
            }
        }

        let rec_gamma = ws.read_f32_vec("blk.2.loop_gamma").unwrap();
        assert_eq!(rec_gamma.len(), 10 * 64);
        let rec_ag = ws.read_f32_vec("blk.2.loop_adapter_gate").unwrap();
        assert_eq!(rec_ag.len(), 10 * 32);

        let out_gamma = ws.read_f32_vec("blk.4.loop_gamma").unwrap();
        assert_eq!(out_gamma.len(), 4 * 64);
        let out_ag = ws.read_f32_vec("blk.4.loop_adapter_gate").unwrap();
        assert_eq!(out_ag.len(), 4 * 32);
        for loops in 1..=4usize {
            let cv = ref_cond(&syn.tensors_f64, 16, 1.0, (loops as f64) / 4.0);
            let want = ref_linear_f64(
                &syn.tensors_f64["model.layers.4.loop_conditioning.gamma_head.weight"],
                &syn.tensors_f64["model.layers.4.loop_conditioning.gamma_head.bias"],
                &cv,
                64,
                16,
            );
            let got = &out_gamma[(loops - 1) * 64..loops * 64];
            for j in 0..64 {
                assert_eq!(got[j], want[j] as f32);
            }
        }

        for l in 0..cfg.num_layers() {
            assert_eq!(ws.read_f32_vec(&format!("blk.{l}.norm.weight")).unwrap().len(), 64);
            match cfg.layer_kinds[l] {
                Dory2LayerKind::Gdp => {
                    assert_eq!(
                        ws.matrix_shape(&format!("blk.{l}.gdp_in.weight")).unwrap(),
                        (cfg.gdp_in_rows(), 64)
                    );
                    let (conv_e, _) = af.tensor(&format!("blk.{l}.gdp_conv.weight")).unwrap();
                    assert_eq!(conv_e.ndim, 2);
                    assert_eq!(&conv_e.shape[..2], &[cfg.conv_channels() as u64, 4]);
                    assert_eq!(ws.read_f32_vec(&format!("blk.{l}.gdp_a_log")).unwrap().len(), 4);
                    assert_eq!(ws.read_f32_vec(&format!("blk.{l}.gdp_dt_bias")).unwrap().len(), 4);
                    assert_eq!(ws.read_f32_vec(&format!("blk.{l}.gdp_norm.weight")).unwrap().len(), 64);
                    assert_eq!(ws.matrix_shape(&format!("blk.{l}.gdp_out.weight")).unwrap(), (64, 64));
                }
                Dory2LayerKind::Attention => {
                    assert_eq!(ws.matrix_shape(&format!("blk.{l}.attn_q.weight")).unwrap(), (64, 64));
                    assert_eq!(ws.matrix_shape(&format!("blk.{l}.attn_k.weight")).unwrap(), (32, 64));
                    assert_eq!(ws.matrix_shape(&format!("blk.{l}.attn_v.weight")).unwrap(), (32, 64));
                    assert_eq!(ws.matrix_shape(&format!("blk.{l}.attn_output.weight")).unwrap(), (64, 64));
                }
                Dory2LayerKind::Mlp => {
                    assert_eq!(ws.matrix_shape(&format!("blk.{l}.ffn_up.weight")).unwrap(), (128, 64));
                    assert_eq!(ws.matrix_shape(&format!("blk.{l}.ffn_down.weight")).unwrap(), (64, 128));
                }
            }
            if matches!(cfg.region(l), Dory2Region::Recurrent | Dory2Region::Output) {
                assert_eq!(ws.matrix_shape(&format!("blk.{l}.loop_down.weight")).unwrap(), (32, 64));
                assert_eq!(ws.matrix_shape(&format!("blk.{l}.loop_up.weight")).unwrap(), (64, 32));
            }
        }

        if profile == PackProfile::Bf16 {
            let mut row = vec![0.0f32; 64];
            let expected_concat: Vec<&str> = vec![
                "model.layers.0.mixer.v_proj.weight",
                "model.layers.0.mixer.k_proj.weight",
                "model.layers.0.mixer.q_proj.weight",
                "model.layers.0.mixer.z_proj.weight",
                "model.layers.0.mixer.b_proj.weight",
                "model.layers.0.mixer.a_proj.weight",
            ];
            let mut r_off = 0usize;
            for name in expected_concat {
                let vals = &syn.tensors_f64[name];
                let n_rows = vals.len() / 64;
                for r in 0..n_rows {
                    ws.read_matrix_row_f32("blk.0.gdp_in.weight", r_off + r, &mut row)
                        .unwrap();
                    for c in 0..64 {
                        assert_eq!(row[c], vals[r * 64 + c] as f32);
                    }
                }
                r_off += n_rows;
            }
            assert_eq!(r_off, cfg.gdp_in_rows());
        }
    }
}

#[test]
fn dory2_pack_rejects_unconsumed_missing_bad_shape_and_unknown_layer() {
    let extra = create_synthetic_dory2_hf(
        "extra",
        Some(("model.unexpected_weight", vec![16])),
        None,
        None,
        None,
    );
    let err = pack_file(&extra.dir, &extra.dir.join("out.aegon"), &PackOptions::default(), &mut |_| true)
        .unwrap_err()
        .to_string();
    assert!(err.contains("model.unexpected_weight"), "unexpected err: {err}");

    let missing = create_synthetic_dory2_hf(
        "missing",
        None,
        Some("model.layers.3.mixer.dt_bias"),
        None,
        None,
    );
    let err = pack_file(&missing.dir, &missing.dir.join("out.aegon"), &PackOptions::default(), &mut |_| true)
        .unwrap_err()
        .to_string();
    assert!(err.contains("model.layers.3.mixer.dt_bias"), "unexpected err: {err}");

    let bad_shape = create_synthetic_dory2_hf(
        "bad_shape",
        None,
        None,
        Some(("model.layers.2.mixer.k_proj.weight", vec![64, 64])),
        None,
    );
    let err = pack_file(&bad_shape.dir, &bad_shape.dir.join("out.aegon"), &PackOptions::default(), &mut |_| true)
        .unwrap_err()
        .to_string();
    assert!(err.contains("model.layers.2.mixer.k_proj.weight"), "unexpected err: {err}");

    let bad_layer = create_synthetic_dory2_hf(
        "bad_layer",
        None,
        None,
        None,
        Some("mamba_v9"),
    );
    let err = pack_file(&bad_layer.dir, &bad_layer.dir.join("out.aegon"), &PackOptions::default(), &mut |_| true)
        .unwrap_err()
        .to_string();
    assert!(err.contains("mamba_v9"), "unexpected err: {err}");

    let ok = create_synthetic_dory2_hf("bad_prof", None, None, None, None);
    let err = pack_file(
        &ok.dir,
        &ok.dir.join("out.aegon"),
        &PackOptions::new(PackProfile::Q2M),
        &mut |_| true,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("q2_m"), "unexpected err: {err}");
}
