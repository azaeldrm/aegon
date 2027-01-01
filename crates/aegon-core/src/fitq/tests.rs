use super::*;
use std::path::PathBuf;
use std::process::Command;

fn find_vectors_v2_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("AEGON_FITQ_VECTORS_V2") {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            return Some(pb);
        }
    }
    for anc in Path::new(env!("CARGO_MANIFEST_DIR")).ancestors() {
        let cand = anc.join(".local/missions/qwen4-fitq2-eval/fitq/vectors_v2");
        if cand.is_dir() {
            return Some(cand);
        }
    }
    None
}

fn f32_vec_sha256(vals: &[f32]) -> String {
    let mut b = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    sha256_hex(&b)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn parse_expected_json(vectors_dir: &Path) -> JsonValue {
    let path = vectors_dir.join("EXPECTED.json");
    let raw = fs::read(&path).expect("read EXPECTED.json");
    parse_json(&raw).expect("parse EXPECTED.json")
}

fn verify_vectors_variant(vectors_dir: &Path, variant: &str) {
    let dir = vectors_dir.join(variant);
    let ckpt = FitqCheckpoint::open(&dir).expect("open vectors_v2 checkpoint");
    let expected = parse_expected_json(vectors_dir);
    let fexp = expected
        .get("files")
        .and_then(|v| v.get(variant))
        .expect("variant in EXPECTED.json");
    let exp_wsha = fexp.get("weights_sha256").unwrap().as_str().unwrap();
    assert_eq!(ckpt.weights_sha256, exp_wsha);

    let tensors_exp = fexp.get("tensors").unwrap().as_obj().unwrap();
    for (name, texp) in tensors_exp {
        let kind = texp.get("kind").unwrap().as_str().unwrap();
        match kind {
            "signs" => {
                let (blk, neg) = ckpt.read_signs_neg(name).expect("read signs");
                assert_eq!(blk, texp.get("block").unwrap().as_usize().unwrap());
                assert_eq!(neg.len(), texp.get("n").unwrap().as_usize().unwrap());
                assert_eq!(
                    sha256_hex(&neg),
                    texp.get("neg_sha256").unwrap().as_str().unwrap(),
                    "signs mismatch for {name}"
                );
            }
            "exact" => {
                let rec = ckpt.records.get(name).unwrap();
                let FitqRecordKind::Exact { data_key, .. } = &rec.kind else {
                    panic!("expected exact for {name}");
                };
                let raw = ckpt.raw_part(data_key).unwrap();
                assert_eq!(
                    sha256_hex(raw),
                    texp.get("raw_sha256").unwrap().as_str().unwrap(),
                    "exact mismatch for {name}"
                );
            }
            "packed" | "plain8" => {
                let rot = ckpt.decode_rotated_f32(name).expect("decode rotated");
                assert_eq!(
                    f32_vec_sha256(&rot),
                    texp.get("rotated_f32_sha256").unwrap().as_str().unwrap(),
                    "rotated mismatch for {name}"
                );
                let orig = ckpt.decode_unrotated_f32(name).expect("decode unrotated");
                let first16: Vec<f32> = texp
                    .get("first16_orig")
                    .unwrap()
                    .as_arr()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect();
                assert!(
                    max_abs_diff(&orig[..16], &first16) <= 1e-4,
                    "orig first16 mismatch for {name}"
                );
                let orig_sha_exp = texp.get("orig_f32_sha256").unwrap().as_str().unwrap();
                let orig_sha_got = f32_vec_sha256(&orig);
                if orig_sha_got != orig_sha_exp {
                    let b64_bytes = Command::new("python3")
                        .arg("-c")
                        .arg("import base64,json,sys; d=json.load(open(sys.argv[1])); sys.stdout.buffer.write(base64.b64decode(d['files'][sys.argv[2]]['tensors'][sys.argv[3]]['orig_f32_b64']))")
                        .arg(vectors_dir.join("EXPECTED.json"))
                        .arg(variant)
                        .arg(name)
                        .output()
                        .expect("decode orig_f32_b64");
                    assert!(b64_bytes.status.success());
                    let exp_vals = read_f32_le_vec(&b64_bytes.stdout).unwrap();
                    let err = max_abs_diff(&orig, &exp_vals);
                    assert!(err <= 1e-4, "orig max abs err {err} > 1e-4 for {name}");
                }
            }
            "int8row" | "packedrow" => {
                let vals = ckpt.decode_rotated_f32(name).expect("decode row table");
                let first16: Vec<f32> = texp
                    .get("first16")
                    .unwrap()
                    .as_arr()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect();
                assert!(
                    max_abs_diff(&vals[..16], &first16) <= 1e-4,
                    "table first16 mismatch for {name}"
                );
                assert_eq!(
                    f32_vec_sha256(&vals),
                    texp.get("values_f32_sha256").unwrap().as_str().unwrap(),
                    "table sha mismatch for {name}"
                );
            }
            other => panic!("unexpected kind {other}"),
        }
    }
}

#[test]
fn test_fitq_normative_weights_sha256_vector() {
    let manifest_json = r#"{
        "tensor_sha256": {
            "L0.in.q": "1111111111111111111111111111111111111111111111111111111111111111",
            "model.layers.0.self_attn.q_proj.weight": "2222222222222222222222222222222222222222222222222222222222222222"
        },
        "tensors": {
            "L0.in.q": {"block":16,"kind":"signs","layer":0,"n":16,"role":"signs","shape":[16],"shard":0,"parts":{"bits":"a"}},
            "model.layers.0.self_attn.q_proj.weight": {"code":"fq0p5","effort":"1x","kind":"packed","layer":0,"role":"attn","rot_in":16,"rot_out":1,"shape":[16,16],"sign_in":"L0.in.q","tile_order":"input_major","unit":0.7529288530349731,"shard":1,"parts":{"streams":"b","s_row":"c"}}
        }
    }"#;
    let parsed = parse_json(manifest_json.as_bytes()).unwrap();
    let got = compute_weights_sha256_v2(
        parsed.get("tensors").unwrap(),
        parsed.get("tensor_sha256").unwrap(),
    )
    .unwrap();
    assert_eq!(
        got,
        "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"
    );
}

#[test]
fn test_fitq_vectors_v2_single_and_sharded() {
    let Some(vectors_dir) = find_vectors_v2_dir() else {
        eprintln!("skipped: FITQ vectors_v2 directory not found");
        return;
    };
    verify_vectors_variant(&vectors_dir, "single");
    verify_vectors_variant(&vectors_dir, "sharded");
}

#[test]
fn test_fitq_vectors_v2_e2e_256x512() {
    let Some(vectors_dir) = find_vectors_v2_dir() else {
        eprintln!("skipped: FITQ vectors_v2 directory not found");
        return;
    };
    let dir = vectors_dir.join("e2e_256x512");
    let ckpt = FitqCheckpoint::open(&dir).expect("open e2e_256x512");
    let exp_raw = fs::read(dir.join("e2e_expected.json")).expect("read e2e_expected.json");
    let exp_json = parse_json(&exp_raw).expect("parse e2e_expected.json");
    assert_eq!(
        ckpt.weights_sha256,
        exp_json.get("weights_sha256").unwrap().as_str().unwrap()
    );
    let npz_path = dir.join("e2e_reference.npz");
    let dump_dir = std::env::temp_dir().join(format!("aegon-fitq-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dump_dir);
    fs::create_dir_all(&dump_dir).unwrap();
    let st = Command::new("python3")
        .arg("-c")
        .arg(
            "import os,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); out=sys.argv[2]; \
             [open(os.path.join(out,n),'wb').write(z.read(n)) for n in z.namelist()]",
        )
        .arg(&npz_path)
        .arg(&dump_dir)
        .status()
        .expect("extract npz");
    assert!(st.success());

    let read_npy_bytes = |fname: &str| -> Vec<u8> {
        let raw = fs::read(dump_dir.join(fname)).unwrap();
        assert_eq!(&raw[..6], b"\x93NUMPY");
        let hlen = u16::from_le_bytes([raw[8], raw[9]]) as usize;
        raw[10 + hlen..].to_vec()
    };

    let x_raw = read_f32_le_vec(&read_npy_bytes("X.npy")).unwrap();
    let x_rot_exp = read_f32_le_vec(&read_npy_bytes("X_rot.npy")).unwrap();
    let x_q_exp: Vec<i8> = read_npy_bytes("X_q.npy")
        .into_iter()
        .map(|b| b as i8)
        .collect();
    let x_sc_exp = read_f32_le_vec(&read_npy_bytes("X_scale.npy")).unwrap();
    let x_bsum_exp: Vec<i32> = read_npy_bytes("X_block_sum.npy")
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let (in_blk, in_neg) = ckpt.read_signs_neg("L0.in.x").unwrap();
    assert_eq!(in_blk, 128);
    let batch = 4usize;
    let n = 256usize;
    let k = 512usize;
    let mut x_rot_all = Vec::with_capacity(batch * k);
    let mut x_q_all = Vec::with_capacity(batch * k);
    let mut x_sc_all = Vec::new();
    let mut x_bsum_all = Vec::new();
    for b in 0..batch {
        let xr = apply_rht_in_f32(&x_raw[b * k..(b + 1) * k], Some(&in_neg), in_blk).unwrap();
        let (q, sc, bs) = a8_block_quantize(&xr, ckpt.a8_block_size);
        x_rot_all.extend_from_slice(&xr);
        x_q_all.extend_from_slice(&q);
        x_sc_all.extend_from_slice(&sc);
        x_bsum_all.extend_from_slice(&bs);
    }
    assert!(max_abs_diff(&x_rot_all, &x_rot_exp) <= 1e-4);
    assert_eq!(x_q_all, x_q_exp);
    assert!(max_abs_diff(&x_sc_all, &x_sc_exp) <= 1e-6);
    assert_eq!(x_bsum_all, x_bsum_exp);

    let codes_obj = exp_json.get("codes").unwrap().as_obj().unwrap();
    for (cname, cexp) in codes_obj {
        let tname = cexp.get("tensor").unwrap().as_str().unwrap();
        let rec = ckpt.records.get(tname).unwrap();
        let FitqRecordKind::Packed {
            code,
            unit,
            rot_out,
            streams_key,
            s_row_key,
            out_signs_key,
            ..
        } = &rec.kind
        else {
            panic!("expected packed for {tname}");
        };
        let streams = ckpt.read_part_u32(streams_key).unwrap();
        let streams_hvx = interleave_streams_hvx(&streams, n, k, code.words_per_tile).unwrap();
        let s_row = ckpt.read_part_f32(s_row_key).unwrap();
        let out_words = ckpt.read_part_u32(out_signs_key.as_deref().unwrap()).unwrap();
        let y_a8_exp = read_f32_le_vec(&read_npy_bytes(&format!("y_a8__{cname}.npy"))).unwrap();
        let y_fp32_exp = read_f32_le_vec(&read_npy_bytes(&format!("y_fp32__{cname}.npy"))).unwrap();

        let mut y_a8_got = vec![0.0f32; batch * n];
        let mut y_fp32_got = vec![0.0f32; batch * n];
        let mut y_tmp = vec![0.0f32; n];
        let w_orig = ckpt.decode_unrotated_f32(tname).unwrap();
        for b in 0..batch {
            matvec_fitq_hvx_a8(
                code.id,
                n,
                k,
                &streams_hvx,
                &s_row,
                *unit,
                &x_rot_all[b * k..(b + 1) * k],
                true,
                &mut y_tmp,
            )
            .unwrap();
            apply_fwht_and_signs_out_f32(&mut y_tmp, *rot_out, Some(&out_words));
            y_a8_got[b * n..(b + 1) * n].copy_from_slice(&y_tmp);

            let mut y_f = vec![0.0f32; n];
            for r in 0..n {
                let mut sum = 0.0f64;
                for c in 0..k {
                    sum += (w_orig[r * k + c] as f64) * (x_raw[b * k + c] as f64);
                }
                y_f[r] = sum as f32;
            }
            y_fp32_got[b * n..(b + 1) * n].copy_from_slice(&y_f);
        }
        let err_a8 = max_abs_diff(&y_a8_got, &y_a8_exp);
        let err_fp32 = max_abs_diff(&y_fp32_got, &y_fp32_exp);
        assert!(err_a8 <= 1e-4, "y_a8 err {err_a8} > 1e-4 for {cname}");
        assert!(err_fp32 <= 1e-4, "y_fp32 err {err_fp32} > 1e-4 for {cname}");
    }
    let _ = fs::remove_dir_all(&dump_dir);
}

#[test]
fn test_fitq_hvx_interleave_roundtrip_and_matvec_equivalence() {
    for &rows in &[16usize, 256, 512, 528, 1024] {
        for &cols in &[16usize, 128, 256] {
            let w_words = 14usize;
            let n_tiles = (rows / 16) * (cols / 16);
            let src: Vec<u32> = (0..(n_tiles * w_words)).map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A).collect();
            let hvx = interleave_streams_hvx(&src, rows, cols, w_words).unwrap();
            assert_eq!(hvx.len(), src.len());
            let back = deinterleave_streams_hvx(&hvx, rows, cols, w_words).unwrap();
            assert_eq!(back, src);
        }
    }

    let rows = 528usize;
    let cols = 128usize;
    let code = fitq_code_by_name("fq2").unwrap();
    let nt = (rows / 16) * (cols / 16);
    let streams = vec![0x0102_0304u32; nt * code.words_per_tile];
    let hvx = interleave_streams_hvx(&streams, rows, cols, code.words_per_tile).unwrap();
    let s_row: Vec<f32> = (0..rows).map(|r| 0.01 * (r as f32 + 1.0)).collect();
    let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.13).sin()).collect();
    let w_rot = decode_packed_rotated_f32(code, rows, cols, &streams, code.default_unit, &s_row).unwrap();
    let mut y_ref = vec![0.0f32; rows];
    for r in 0..rows {
        let mut s = 0.0f64;
        for c in 0..cols {
            s += (w_rot[r * cols + c] as f64) * (x[c] as f64);
        }
        y_ref[r] = s as f32;
    }
    let mut y_got = vec![0.0f32; rows];
    matvec_fitq_hvx_f32(code.id, rows, cols, &hvx, &s_row, code.default_unit, &x, &mut y_got).unwrap();
    assert!(max_abs_diff(&y_got, &y_ref) <= 1e-4);
}

#[test]
fn test_fitq_expert_record_hvx_alignment_and_run_a8() {
    let hs = 256usize;
    let inter = 128usize;
    let gu_code = fitq_code_by_name("fq1p5").unwrap();
    let dn_code = fitq_code_by_name("fq3").unwrap();
    let gu_streams: Vec<u8> = vec![0u8; (2 * inter / 16) * (hs / 16) * gu_code.words_per_tile * 4];
    let dn_streams: Vec<u8> = vec![0u8; (hs / 16) * (inter / 16) * dn_code.words_per_tile * 4];
    let gu_srow: Vec<f32> = (0..2 * inter).map(|r| 0.02 + 0.0001 * r as f32).collect();
    let dn_srow: Vec<f32> = (0..hs).map(|r| 0.03 + 0.0001 * r as f32).collect();
    let gu_in_signs = vec![0x5A5A_A5A5u32; hs.div_ceil(32)];
    let gu_out_signs = vec![0x3333_CCCCu32; (2 * inter).div_ceil(32)];
    let dn_in_signs = vec![0x0F0F_F0F0u32; inter.div_ceil(32)];
    let dn_out_signs = vec![0xAAAA_5555u32; hs.div_ceil(32)];

    let gu_in = FitqMatrixPackInput {
        code_id: gu_code.id,
        rot_in: 256,
        rot_out: 128,
        unit: gu_code.default_unit,
        streams_or_u8: &gu_streams,
        s_row: &gu_srow,
        out_signs_words: Some(&gu_out_signs),
        in_signs_words: Some(&gu_in_signs),
    };
    let dn_in = FitqMatrixPackInput {
        code_id: dn_code.id,
        rot_in: 128,
        rot_out: 256,
        unit: dn_code.default_unit,
        streams_or_u8: &dn_streams,
        s_row: &dn_srow,
        out_signs_words: Some(&dn_out_signs),
        in_signs_words: Some(&dn_in_signs),
    };
    let (rec, hdr) = pack_fitq_expert_record_from_parts(hs, inter, &gu_in, &dn_in).unwrap();
    assert_eq!(hdr.flags, FITQ_EXPERT_FLAG_HVX_INTERLEAVED);
    assert_eq!(hdr.gu_streams_off_w as usize % FITQ_SECTION_ALIGN_WORDS, 0);
    assert_eq!(hdr.gu_srow_off_w as usize % FITQ_SECTION_ALIGN_WORDS, 0);
    assert_eq!(hdr.dn_streams_off_w as usize % FITQ_SECTION_ALIGN_WORDS, 0);
    assert_eq!(hdr.dn_srow_off_w as usize % FITQ_SECTION_ALIGN_WORDS, 0);
    assert_eq!(rec.len() % 128, 0);

    let x: Vec<f32> = (0..hs).map(|i| ((i as f32) * 0.17).cos()).collect();
    let mut out = vec![0.0f32; hs];
    run_fitq_expert_record_a8(&rec, &x, &mut out).unwrap();
    assert!(out.iter().all(|v| v.is_finite()));

    let mut bad_rec = rec.clone();
    bad_rec[19 * 4..20 * 4].copy_from_slice(&0u32.to_le_bytes());
    assert!(FitqExpertHeader::from_bytes(&bad_rec).is_err());

    let mut bad_align = rec.clone();
    let shifted = hdr.gu_srow_off_w + 1;
    bad_align[10 * 4..11 * 4].copy_from_slice(&shifted.to_le_bytes());
    assert!(FitqExpertHeader::from_bytes(&bad_align).is_err());
}

#[test]
fn test_fitq_expert_record_plain8_and_rot_out_2048() {
    let hs = 2048usize;
    let inter = 16usize;
    let gu_bytes: Vec<u8> = (0..(2 * inter * hs)).map(|i| (i % 256) as u8).collect();
    let dn_bytes: Vec<u8> = (0..(hs * inter)).map(|i| ((i * 3) % 256) as u8).collect();
    let gu_srow = vec![0.01f32; 2 * inter];
    let dn_srow = vec![0.01f32; hs];
    let gu_out_signs = vec![0x0000_FFFFu32; (2 * inter).div_ceil(32)];
    let dn_out_signs = vec![0x1234_5678u32; hs.div_ceil(32)];
    let gu_in = FitqMatrixPackInput {
        code_id: FITQ_PLAIN8_CODE_ID,
        rot_in: 1,
        rot_out: 16,
        unit: 1.0,
        streams_or_u8: &gu_bytes,
        s_row: &gu_srow,
        out_signs_words: Some(&gu_out_signs),
        in_signs_words: None,
    };
    let dn_in = FitqMatrixPackInput {
        code_id: FITQ_PLAIN8_CODE_ID,
        rot_in: 1,
        rot_out: 2048,
        unit: 1.0,
        streams_or_u8: &dn_bytes,
        s_row: &dn_srow,
        out_signs_words: Some(&dn_out_signs),
        in_signs_words: None,
    };
    let (rec, hdr) = pack_fitq_expert_record_from_parts(hs, inter, &gu_in, &dn_in).unwrap();
    assert_eq!(hdr.dn_rot_out, 2048);
    let x: Vec<f32> = (0..hs).map(|i| ((i as f32) * 0.01).sin()).collect();
    let mut out = vec![0.0f32; hs];
    run_fitq_expert_record_a8(&rec, &x, &mut out).unwrap();
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn test_fitq_one_flipped_bit_fails() {
    let Some(vectors_dir) = find_vectors_v2_dir() else {
        eprintln!("skipped: FITQ vectors_v2 directory not found");
        return;
    };
    let dir = vectors_dir.join("single");
    let ckpt = FitqCheckpoint::open(&dir).unwrap();
    let tname = "model.language_model.layers.0.proj_fq3.weight";
    let rec = ckpt.records.get(tname).unwrap();
    let FitqRecordKind::Packed {
        code,
        unit,
        streams_key,
        s_row_key,
        ..
    } = &rec.kind
    else {
        panic!("expected packed");
    };
    let mut streams = ckpt.read_part_u32(streams_key).unwrap();
    let s_row = ckpt.read_part_f32(s_row_key).unwrap();
    let good = decode_packed_rotated_f32(*code, rec.shape[0], rec.shape[1], &streams, *unit, &s_row)
        .unwrap();
    streams[0] ^= 1;
    let bad = decode_packed_rotated_f32(*code, rec.shape[0], rec.shape[1], &streams, *unit, &s_row)
        .unwrap();
    assert_ne!(f32_vec_sha256(&good), f32_vec_sha256(&bad));
    assert!(max_abs_diff(&good, &bad) > 0.0);

    let tmp_dir = std::env::temp_dir().join(format!("aegon-fitq-corrupt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    for entry in fs::read_dir(&dir).unwrap() {
        let e = entry.unwrap();
        fs::copy(e.path(), tmp_dir.join(e.file_name())).unwrap();
    }
    let st_path = tmp_dir.join("model.safetensors");
    let mut st_bytes = fs::read(&st_path).unwrap();
    let info = ckpt.st_tensors.get(streams_key).unwrap();
    st_bytes[info.data_offset] ^= 1;
    fs::write(&st_path, &st_bytes).unwrap();
    let err = FitqCheckpoint::open(&tmp_dir).err().expect("corrupted shard must fail");
    assert!(err.contains("sha256"), "unexpected error: {err}");
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_fitq_refusals() {
    assert!(fitq_code_by_name("t2").is_err());
    assert!(fitq_code_by_name("t6").is_err());
    assert!(fitq_code_by_name("fq99").is_err());
    assert!(validate_linear_s_row(&[f32::NAN], 1).is_err());
    assert!(validate_linear_s_row(&[f32::INFINITY], 1).is_err());
    assert!(validate_linear_s_row(&[0.0], 1).is_err());
    assert!(validate_unit(f32::NAN).is_err());
    assert!(validate_unit(-1.0).is_err());
    assert!(validate_signs_words(&[0x1_0000], 16, 16).is_err());

    let code = fitq_code_by_name("fq3").unwrap();
    let mut words = vec![0u32; 24];
    words[0] = 0x1;
    let mut q = [0u8; 256];
    let ok = decode_tile_q(code, &words, &mut q);
    assert!(ok.is_ok());

    let mut short_words = vec![0u32; 10];
    short_words[1] = 0x1;
    let mut short_q = vec![0u8; 32];
    let code_pad = fitq_code_by_name("fq1p75").unwrap();
    assert!(decode_ring_q(code_pad, 8, &short_words, &mut short_q).is_err());
    let mut bad_half = vec![0u32; 10];
    bad_half[1] = 0x10;
    assert!(decode_ring_q(code, 4, &bad_half, &mut short_q).is_err());
}

fn sign_test_fitq_manifest(template_with_zero_sig: &str) -> String {
    let zeros = "0".repeat(64);
    assert!(template_with_zero_sig.contains(&format!("\"signature\":\"{zeros}\"")));
    let sig = sha256_hex(template_with_zero_sig.as_bytes());
    template_with_zero_sig.replacen(&format!("\"signature\":\"{zeros}\""), &format!("\"signature\":\"{sig}\""), 1)
}

fn make_minimal_safetensors(entries: &[(&str, &str, &[usize], &[u8])]) -> (Vec<u8>, usize) {
    let mut off = 0usize;
    let mut header_parts = Vec::with_capacity(entries.len());
    let mut body = Vec::new();
    for (name, dtype, shape, data) in entries {
        let start = off;
        let end = start + data.len();
        let shape_s = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header_parts.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
        ));
        body.extend_from_slice(data);
        off = end;
    }
    let header_json = format!("{{{}}}", header_parts.join(","));
    let hb = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + hb.len() + body.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(hb);
    let data_offset = out.len();
    out.extend_from_slice(&body);
    (out, data_offset)
}

#[test]
fn test_fitq_manifest_rejects_shard_path_traversal() {
    let zeros = "0".repeat(64);
    let empty_tensors_val = crate::json::parse_json(b"{}").unwrap();
    let weights_sha = compute_weights_sha256_v2(&empty_tensors_val, &empty_tensors_val).unwrap();
    for (idx, bad_file) in [
        "../evil.safetensors",
        "/etc/passwd",
        "sub/shard.safetensors",
        "dir\\shard.safetensors",
        "",
        "..",
    ]
    .iter()
    .enumerate()
    {
        let tmp = std::env::temp_dir().join(format!(
            "aegon-fitq-bad-shard-{}-{idx}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let escaped = bad_file.replace('\\', "\\\\");
        let raw = format!(
            "{{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\",\"meta\":{{\"partial\":null,\"names\":{{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"}},\"signature\":\"{zeros}\",\"weights_sha256\":\"{weights_sha}\",\"tensor_sha256\":{{}},\"shards\":[{{\"file\":\"{escaped}\",\"bytes\":8,\"data_offset\":8,\"sha256\":\"{zeros}\"}}]}},\"tensors\":{{}}}}"
        );
        let signed = sign_test_fitq_manifest(&raw);
        fs::write(tmp.join("fitq_manifest.json"), signed.as_bytes()).unwrap();
        let err = FitqCheckpoint::open_with_options(&tmp, false, false, false)
            .err()
            .unwrap_or_else(|| panic!("expected rejection for shard file '{bad_file}'"));
        assert!(
            err.contains("invalid meta.shards[0].file"),
            "unexpected error for '{bad_file}': {err}"
        );
        let _ = fs::remove_dir_all(&tmp);
    }
}

#[test]
fn test_fitq_manifest_rejects_non_2d_int8row_and_packedrow() {
    let zeros = "0".repeat(64);
    let (st_bytes, doff) = make_minimal_safetensors(&[
        ("sc", "F16", &[2], &[0u8; 4]),
        ("u8", "U8", &[4], &[128u8; 4]),
        ("st", "U32", &[4], &[0u8; 16]),
    ]);
    let st_sha = sha256_hex(&st_bytes);
    let cases = [
        (
            "int8row_1d",
            "\"t0\":{\"kind\":\"int8row\",\"layer\":0,\"role\":\"embed\",\"shape\":[4],\"shard\":0,\"parts\":{\"scale\":\"sc\",\"u8\":\"u8\"}}",
            "int8row tensor 't0' must be 2D",
        ),
        (
            "packedrow_3d",
            "\"t0\":{\"kind\":\"packedrow\",\"layer\":0,\"role\":\"embed\",\"shape\":[1,2,32],\"shard\":0,\"code\":\"fq3\",\"unit\":0.5,\"parts\":{\"scale\":\"sc\",\"streams\":\"st\"}}",
            "packedrow tensor 't0' must be 2D",
        ),
    ];
    for (tag, tensor_entry, want_err) in cases {
        let tmp = std::env::temp_dir().join(format!(
            "aegon-fitq-shape-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("shard.safetensors"), &st_bytes).unwrap();
        let tensors_json = format!("{{{tensor_entry}}}");
        let tsha_json = format!("{{\"t0\":\"{zeros}\"}}");
        let t_val = crate::json::parse_json(tensors_json.as_bytes()).unwrap();
        let s_val = crate::json::parse_json(tsha_json.as_bytes()).unwrap();
        let weights_sha = compute_weights_sha256_v2(&t_val, &s_val).unwrap();
        let raw = format!(
            "{{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\",\"meta\":{{\"partial\":null,\"names\":{{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"}},\"signature\":\"{zeros}\",\"weights_sha256\":\"{weights_sha}\",\"tensor_sha256\":{tsha_json},\"shards\":[{{\"file\":\"shard.safetensors\",\"bytes\":{},\"data_offset\":{doff},\"sha256\":\"{st_sha}\"}}]}},\"tensors\":{tensors_json}}}",
            st_bytes.len()
        );
        let signed = sign_test_fitq_manifest(&raw);
        fs::write(tmp.join("fitq_manifest.json"), signed.as_bytes()).unwrap();
        let err = FitqCheckpoint::open_with_options(&tmp, false, false, false)
            .err()
            .unwrap_or_else(|| panic!("expected error for {tag}"));
        assert!(err.contains(want_err), "tag={tag} got: {err}");
        let _ = fs::remove_dir_all(&tmp);
    }
}

#[test]
fn test_fitq_hardening_overflow_unit_srow_and_a8_quant() {
    let code = fitq_code_by_name("fq3").unwrap();
    let big_mul16 = (usize::MAX / 16) & !15usize;
    assert!(ring_word_counts(code, usize::MAX & !3usize).is_err());
    assert!(decode_ring_q(code, usize::MAX & !3usize, &[], &mut []).is_err());
    assert!(decode_packed_q_matrix(code, big_mul16, 32, &[]).is_err());
    assert!(decode_plain8_rotated_f32(big_mul16, 32, &[], &[]).is_err());
    assert!(decode_int8row_f32(usize::MAX, 2, &[], &[]).is_err());
    assert!(packedrow_row_words(code, 64).is_ok());
    assert!(decode_packedrow_f32(code, usize::MAX, 64, 0.5, &[], &[]).is_err());

    let hs = 32usize;
    let inter = 16usize;
    let gu_bytes = vec![128u8; 2 * inter * hs];
    let dn_bytes = vec![128u8; hs * inter];
    let gu_srow = vec![0.25f32; 2 * inter];
    let dn_srow = vec![0.25f32; hs];
    let gu_in = FitqMatrixPackInput {
        code_id: FITQ_PLAIN8_CODE_ID,
        rot_in: 1,
        rot_out: 1,
        unit: 1.0,
        streams_or_u8: &gu_bytes,
        s_row: &gu_srow,
        out_signs_words: None,
        in_signs_words: None,
    };
    let dn_in = FitqMatrixPackInput {
        code_id: FITQ_PLAIN8_CODE_ID,
        rot_in: 1,
        rot_out: 1,
        unit: 1.0,
        streams_or_u8: &dn_bytes,
        s_row: &dn_srow,
        out_signs_words: None,
        in_signs_words: None,
    };
    let (rec, hdr) = pack_fitq_expert_record_from_parts(hs, inter, &gu_in, &dn_in).unwrap();

    for bad_u in [0.0f32, -0.5f32, f32::NAN, f32::INFINITY] {
        let mut bad_gu = rec.clone();
        bad_gu[7 * 4..8 * 4].copy_from_slice(&bad_u.to_bits().to_le_bytes());
        assert!(FitqExpertHeader::from_bytes(&bad_gu).is_err());
        let mut bad_dn = rec.clone();
        bad_dn[8 * 4..9 * 4].copy_from_slice(&bad_u.to_bits().to_le_bytes());
        assert!(FitqExpertHeader::from_bytes(&bad_dn).is_err());
    }

    for bad_s in [0.0f32, f32::NAN, f32::INFINITY] {
        let mut bad_gu_s = rec.clone();
        let off = hdr.gu_srow_off_w as usize * 4;
        bad_gu_s[off..off + 4].copy_from_slice(&bad_s.to_bits().to_le_bytes());
        assert!(FitqExpertHeader::from_bytes(&bad_gu_s).is_err());
        let mut bad_dn_s = rec.clone();
        let off = hdr.dn_srow_off_w as usize * 4;
        bad_dn_s[off..off + 4].copy_from_slice(&bad_s.to_bits().to_le_bytes());
        assert!(FitqExpertHeader::from_bytes(&bad_dn_s).is_err());
    }

    let (q0, sc0, sm0) = a8_block_quantize(&[], Some(128));
    assert!(q0.is_empty() && sc0.is_empty() && sm0.is_empty());

    let (qz, scz, smz) = a8_block_quantize(&[1.0, -2.0, 0.5, -0.25], Some(0));
    assert_eq!(qz.len(), 4);
    assert_eq!(scz.len(), 1);
    assert_eq!(smz.len(), 1);

    let x64: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1 - 3.0).collect();
    let (q64, sc64, sm64) = a8_block_quantize(&x64, Some(128));
    assert_eq!(q64.len(), 64);
    assert_eq!(sc64.len(), 1);
    assert_eq!(sm64.len(), 1);
}

fn test_rng_u32(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as u32
}

fn test_rng_f32(state: &mut u64) -> f32 {
    ((test_rng_u32(state) & 0x00FF_FFFF) as f32 / 8_388_608.0) - 1.0
}

fn make_sign_words(n: usize, state: &mut u64) -> Vec<u32> {
    let nw = n.div_ceil(32);
    let mut out = vec![0u32; nw];
    for (i, w) in out.iter_mut().enumerate() {
        let mut v = test_rng_u32(state);
        if i + 1 == nw && (n & 31) != 0 {
            v &= (1u32 << (n & 31)) - 1;
        }
        *w = v;
    }
    out
}

fn make_st_shard_bytes(tensors: &[(&str, &str, &[u64], &[u8])]) -> (Vec<u8>, usize) {
    let mut header = String::from("{");
    let mut body = Vec::new();
    for (idx, (name, dtype, shape, raw)) in tensors.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let start = body.len();
        body.extend_from_slice(raw);
        let end = body.len();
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
    let hdr_bytes = header.as_bytes();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + body.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr_bytes);
    out.extend_from_slice(&body);
    (out, 8 + hdr_bytes.len())
}

fn write_byte_tokenizer_json(path: &Path) {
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
    fs::write(path, json).unwrap();
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let b = v.to_bits();
        let r = ((b >> 16) & 1).wrapping_add(0x7FFF);
        let h = (b.wrapping_add(r) >> 16) as u16;
        out.extend_from_slice(&h.to_le_bytes());
    }
    out
}

fn build_synthetic_dense_hf_dir(dir: &Path, hs: usize, inter: usize, q_dim: usize, kv_dim: usize) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).unwrap();
    let vocab = 260usize;
    let cfg_json = format!(
        r#"{{
            "model_type": "granite",
            "vocab_size": {vocab},
            "hidden_size": {hs},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {},
            "num_key_value_heads": {},
            "head_dim": 16,
            "rms_norm_eps": 1e-5,
            "rope_theta": 100000.0,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "attention_multiplier": 0.25,
            "embedding_multiplier": 1.0,
            "residual_multiplier": 1.0,
            "logits_scaling": 1.0,
            "bos_token_id": 0,
            "eos_token_id": [1, 257]
        }}"#,
        q_dim / 16,
        kv_dim / 16
    );
    fs::write(dir.join("config.json"), cfg_json).unwrap();
    write_byte_tokenizer_json(&dir.join("tokenizer.json"));

    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mk_mat = |n: usize, r: &mut u64| -> Vec<u8> {
        let v: Vec<f32> = (0..n).map(|_| test_rng_f32(r) * 0.15).collect();
        f32_to_bf16_bytes(&v)
    };
    let mk_norm = |n: usize| -> Vec<u8> { f32_to_bf16_bytes(&vec![1.0f32; n]) };

    let owned: Vec<(String, Vec<u64>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab as u64, hs as u64], mk_mat(vocab * hs, &mut rng)),
        ("lm_head.weight".into(), vec![vocab as u64, hs as u64], mk_mat(vocab * hs, &mut rng)),
        ("model.norm.weight".into(), vec![hs as u64], mk_norm(hs)),
        ("model.layers.0.input_layernorm.weight".into(), vec![hs as u64], mk_norm(hs)),
        ("model.layers.0.post_attention_layernorm.weight".into(), vec![hs as u64], mk_norm(hs)),
        ("model.layers.0.self_attn.q_proj.weight".into(), vec![q_dim as u64, hs as u64], mk_mat(q_dim * hs, &mut rng)),
        ("model.layers.0.self_attn.k_proj.weight".into(), vec![kv_dim as u64, hs as u64], mk_mat(kv_dim * hs, &mut rng)),
        ("model.layers.0.self_attn.v_proj.weight".into(), vec![kv_dim as u64, hs as u64], mk_mat(kv_dim * hs, &mut rng)),
        ("model.layers.0.self_attn.o_proj.weight".into(), vec![hs as u64, q_dim as u64], mk_mat(hs * q_dim, &mut rng)),
        ("model.layers.0.mlp.gate_proj.weight".into(), vec![inter as u64, hs as u64], mk_mat(inter * hs, &mut rng)),
        ("model.layers.0.mlp.up_proj.weight".into(), vec![inter as u64, hs as u64], mk_mat(inter * hs, &mut rng)),
        ("model.layers.0.mlp.down_proj.weight".into(), vec![hs as u64, inter as u64], mk_mat(hs * inter, &mut rng)),
    ];
    let refs: Vec<(&str, &str, &[u64], &[u8])> = owned
        .iter()
        .map(|(n, sh, b)| (n.as_str(), "BF16", sh.as_slice(), b.as_slice()))
        .collect();
    let (st_bytes, _) = make_st_shard_bytes(&refs);
    fs::write(dir.join("model.safetensors"), st_bytes).unwrap();
}

struct SynthFitqMat {
    name: String,
    rows: usize,
    cols: usize,
    code_name: &'static str,
    unit: Option<f32>,
    rot_in: usize,
    rot_out: usize,
    sign_in_key: Option<String>,
    streams_raw: Vec<u8>,
    s_row_raw: Vec<u8>,
    out_signs_raw: Option<Vec<u8>>,
}

fn write_synthetic_dense_fitq_ckpt(
    dir: &Path,
    hs: usize,
    inter: usize,
    q_dim: usize,
    kv_dim: usize,
) -> (Vec<String>, BTreeMap<String, Vec<u8>>) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).unwrap();
    let mut rng = 0x55AA_9966_0123_4567u64;

    let in_hs_words = make_sign_words(hs, &mut rng);
    let in_hs_bytes: Vec<u8> = in_hs_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let in_inter_words = make_sign_words(inter, &mut rng);
    let in_inter_bytes: Vec<u8> = in_inter_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let specs: [(&str, usize, usize, &str, usize, usize, Option<&str>); 7] = [
        ("model.layers.0.self_attn.q_proj.weight", q_dim, hs, "fq2", 64, 32, Some("L0.in.hs")),
        ("model.layers.0.self_attn.k_proj.weight", kv_dim, hs, "fq3", 64, 1, Some("L0.in.hs")),
        ("model.layers.0.self_attn.v_proj.weight", kv_dim, hs, "fq3p5", 64, 32, Some("L0.in.hs")),
        ("model.layers.0.self_attn.o_proj.weight", hs, q_dim, "fq4", 64, 32, Some("L0.in.hs")),
        ("model.layers.0.mlp.gate_proj.weight", inter, hs, "fq1p5", 64, 32, Some("L0.in.hs")),
        ("model.layers.0.mlp.up_proj.weight", inter, hs, "fq2p5", 64, 1, Some("L0.in.hs")),
        ("model.layers.0.mlp.down_proj.weight", hs, inter, "plain8", 64, 32, Some("L0.in.inter")),
    ];

    let mut mats = Vec::new();
    let mut packed_records = BTreeMap::new();
    let mut names = Vec::new();
    for (name, rows, cols, cname, rot_in, rot_out, sign_in_key) in specs {
        names.push(name.to_string());
        let s_row: Vec<f32> = if cname == "plain8" {
            (0..rows).map(|r| 0.001 + 0.00002 * (r as f32)).collect()
        } else {
            (0..rows).map(|r| 0.015 + 0.0005 * (r as f32)).collect()
        };
        let s_row_raw: Vec<u8> = s_row.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_signs_words = if rot_out > 1 {
            Some(make_sign_words(rows, &mut rng))
        } else {
            None
        };
        let out_signs_raw = out_signs_words
            .as_ref()
            .map(|sw| sw.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());

        let (unit, streams_raw, code_id) = if cname == "plain8" {
            let b: Vec<u8> = (0..(rows * cols)).map(|_| (test_rng_u32(&mut rng) & 0xFF) as u8).collect();
            (None, b, FITQ_PLAIN8_CODE_ID)
        } else {
            let spec = fitq_code_by_name(cname).unwrap();
            let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
            let words: Vec<u32> = (0..nw).map(|_| test_rng_u32(&mut rng) & 0x0101_0101).collect();
            let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            (Some(spec.default_unit), raw, spec.id)
        };
        let in_sw = match sign_in_key {
            Some("L0.in.hs") => Some(in_hs_words.as_slice()),
            Some("L0.in.inter") => Some(in_inter_words.as_slice()),
            _ => None,
        };
        let (rec_bytes, _) = pack_fitq_matrix_record(
            rows,
            cols,
            &FitqMatrixPackInput {
                code_id,
                rot_in,
                rot_out,
                unit: unit.unwrap_or(1.0),
                streams_or_u8: &streams_raw,
                s_row: &s_row,
                out_signs_words: out_signs_words.as_deref(),
                in_signs_words: in_sw,
            },
        )
        .unwrap();
        packed_records.insert(name.to_string(), rec_bytes);
        mats.push(SynthFitqMat {
            name: name.to_string(),
            rows,
            cols,
            code_name: cname,
            unit,
            rot_in,
            rot_out,
            sign_in_key: sign_in_key.map(|s| s.to_string()),
            streams_raw,
            s_row_raw,
            out_signs_raw,
        });
    }

    let mut owned_parts: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut t_entries = Vec::new();
    let mut ts_entries = Vec::new();

    for (sname, n, sbytes) in [
        ("L0.in.hs", hs, &in_hs_bytes),
        ("L0.in.inter", inter, &in_inter_bytes),
    ] {
        let pkey = format!("{sname}.bits");
        owned_parts.push((pkey.clone(), "U32".into(), vec![n.div_ceil(32) as u64], sbytes.clone()));
        t_entries.push(format!(
            "\"{sname}\":{{\"block\":64,\"kind\":\"signs\",\"layer\":0,\"n\":{n},\"parts\":{{\"bits\":\"{pkey}\"}},\"role\":\"signs\",\"shape\":[{n}],\"shard\":0}}"
        ));
        ts_entries.push(format!("\"{sname}\":\"{}\"", sha256_hex(sbytes)));
    }

    for m in &mats {
        let srow_key = format!("{}.s_row", m.name);
        let mut part_pairs = BTreeMap::new();
        let mut hash_chunks: Vec<&[u8]> = Vec::new();
        if m.code_name == "plain8" {
            let u8_key = format!("{}.u8", m.name);
            owned_parts.push((u8_key.clone(), "U8".into(), vec![m.rows as u64, m.cols as u64], m.streams_raw.clone()));
            part_pairs.insert("u8", u8_key);
        } else {
            let st_key = format!("{}.streams", m.name);
            owned_parts.push((
                st_key.clone(),
                "U32".into(),
                vec![(m.streams_raw.len() / 4) as u64],
                m.streams_raw.clone(),
            ));
            part_pairs.insert("streams", st_key);
        }
        owned_parts.push((srow_key.clone(), "F32".into(), vec![m.rows as u64], m.s_row_raw.clone()));
        part_pairs.insert("s_row", srow_key);
        if let Some(ref os_raw) = m.out_signs_raw {
            let os_key = format!("{}.out_signs", m.name);
            owned_parts.push((os_key.clone(), "U32".into(), vec![(os_raw.len() / 4) as u64], os_raw.clone()));
            part_pairs.insert("out_signs", os_key);
        }
        let mut parts_json_entries = Vec::new();
        for (pk, pv) in &part_pairs {
            parts_json_entries.push(format!("\"{pk}\":\"{pv}\""));
            let (_, _, _, raw) = owned_parts.iter().find(|(n, _, _, _)| n == pv).unwrap();
            hash_chunks.push(raw.as_slice());
        }
        let t_sha = bytes_to_hex(&sha256_chunks(&hash_chunks));
        let sign_in_json = match &m.sign_in_key {
            Some(s) => format!("\"{s}\""),
            None => "null".to_string(),
        };
        if m.code_name == "plain8" {
            t_entries.push(format!(
                "\"{}\":{{\"kind\":\"plain8\",\"layer\":0,\"parts\":{{{}}},\"role\":\"dense\",\"rot_in\":{},\"rot_out\":{},\"shape\":[{},{}],\"shard\":0,\"sign_in\":{sign_in_json}}}",
                m.name,
                parts_json_entries.join(","),
                m.rot_in,
                m.rot_out,
                m.rows,
                m.cols
            ));
        } else {
            let u = m.unit.unwrap();
            t_entries.push(format!(
                "\"{}\":{{\"code\":\"{}\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,\"parts\":{{{}}},\"role\":\"dense\",\"rot_in\":{},\"rot_out\":{},\"shape\":[{},{}],\"shard\":0,\"sign_in\":{sign_in_json},\"tile_order\":\"input_major\",\"unit\":{u:.10}}}",
                m.name,
                m.code_name,
                parts_json_entries.join(","),
                m.rot_in,
                m.rot_out,
                m.rows,
                m.cols
            ));
        }
        ts_entries.push(format!("\"{}\":\"{t_sha}\"", m.name));
    }

    let st_refs: Vec<(&str, &str, &[u64], &[u8])> = owned_parts
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
        .collect();
    let (shard_bytes, data_off) = make_st_shard_bytes(&st_refs);
    let shard_name = "model-00000-of-00001.safetensors";
    fs::write(dir.join(shard_name), &shard_bytes).unwrap();
    let shard_sha = sha256_hex(&shard_bytes);

    let tensors_json = format!("{{{}}}", t_entries.join(","));
    let ts_json = format!("{{{}}}", ts_entries.join(","));
    let tensors_val = parse_json(tensors_json.as_bytes()).unwrap();
    let ts_val = parse_json(ts_json.as_bytes()).unwrap();
    let weights_sha = compute_weights_sha256_v2(&tensors_val, &ts_val).unwrap();
    let zero_sig = "0".repeat(64);
    let mk_manifest = |sig: &str| {
        format!(
            "{{\"format\":\"FITQ\",\"meta\":{{\"a8_block_size\":128,\"names\":{{\"embedding\":\"model.embed_tokens.weight\",\"experts\":\"model.layers.{{l}}.mlp.experts.\",\"head\":\"lm_head.weight\",\"layers\":\"model.layers.\"}},\"partial\":null,\"shards\":[{{\"bytes\":{},\"data_offset\":{data_off},\"file\":\"{shard_name}\",\"sha256\":\"{shard_sha}\"}}],\"signature\":\"{sig}\",\"tensor_sha256\":{ts_json},\"weights_sha256\":\"{weights_sha}\"}},\"tensors\":{tensors_json},\"tile_order\":\"input_major\",\"version\":2}}",
            shard_bytes.len()
        )
    };
    let sig = sha256_hex(mk_manifest(&zero_sig).as_bytes());
    fs::write(dir.join("fitq_manifest.json"), mk_manifest(&sig).as_bytes()).unwrap();
    (names, packed_records)
}

#[test]
fn test_fitq_matrix_header_validation() {
    let rows = 64usize;
    let cols = 64usize;
    let spec = fitq_code_by_name("fq2").unwrap();
    let streams = vec![0u8; (rows / 16) * (cols / 16) * spec.words_per_tile * 4];
    let s_row = vec![0.02f32; rows];
    let in_signs = vec![0x55AA_55AAu32; cols.div_ceil(32)];
    let out_signs = vec![0x33CC_33CCu32; rows.div_ceil(32)];
    let (rec, hdr) = pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id: spec.id,
            rot_in: 64,
            rot_out: 32,
            unit: spec.default_unit,
            streams_or_u8: &streams,
            s_row: &s_row,
            out_signs_words: Some(&out_signs),
            in_signs_words: Some(&in_signs),
        },
    )
    .unwrap();
    assert_eq!(hdr.magic, FITQ_MATRIX_MAGIC);
    assert_eq!(hdr.to_bytes(), rec[..FITQ_MATRIX_HEADER_BYTES]);
    assert_eq!(FitqMatrixHeader::from_bytes(&rec).unwrap(), hdr);
    assert!(hdr.validate_against_dims(rows, cols).is_ok());
    assert!(hdr.validate_against_dims(rows, cols + 16).is_err());

    let set_word = |buf: &mut [u8], idx: usize, val: u32| {
        buf[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
    };
    let mut bad = rec.clone();
    set_word(&mut bad, 0, FITQ_EXPERT_MAGIC);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let mut bad = rec.clone();
    set_word(&mut bad, 1, 16);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let mut bad = rec.clone();
    set_word(&mut bad, 4, 48);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let mut bad = rec.clone();
    set_word(&mut bad, 5, 128);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let mut bad = rec.clone();
    set_word(&mut bad, 6, f32::NAN.to_bits());
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let mut bad = rec.clone();
    set_word(&mut bad, 7, 0);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let mut bad = rec.clone();
    set_word(&mut bad, 8, hdr.streams_off_w + 1);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let mut bad = rec.clone();
    set_word(&mut bad, 9, hdr.srow_off_w + 16);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let mut bad = rec.clone();
    set_word(&mut bad, 10, (rec.len() / 4) as u32);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let mut bad = rec.clone();
    set_word(&mut bad, 11, hdr.out_signs_off_w + 1);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let mut bad = rec.clone();
    set_word(&mut bad, 12, 1);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let mut bad = rec.clone();
    bad.truncate(rec.len() - 4);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());

    let (rec_no_rot, hdr_no_rot) = pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id: FITQ_PLAIN8_CODE_ID,
            rot_in: 1,
            rot_out: 1,
            unit: 1.0,
            streams_or_u8: &vec![128u8; rows * cols],
            s_row: &s_row,
            out_signs_words: None,
            in_signs_words: None,
        },
    )
    .unwrap();
    assert_eq!(hdr_no_rot.in_signs_off_w, 0);
    assert_eq!(hdr_no_rot.out_signs_off_w, 0);
    assert_eq!(hdr_no_rot.unit_bits, 1.0f32.to_bits());
    let mut bad = rec_no_rot.clone();
    set_word(&mut bad, 10, 32);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());
    let mut bad = rec_no_rot.clone();
    set_word(&mut bad, 11, 32);
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());
    let mut bad = rec_no_rot.clone();
    set_word(&mut bad, 6, 2.0f32.to_bits());
    assert!(FitqMatrixHeader::from_bytes(&bad).is_err());
}

#[test]
fn test_fitq_matrix_matvec_and_dequantize_all_codes() {
    let rows = 64usize;
    let cols = 128usize;
    let mut rng = 0xDEAD_BEEF_CAFE_1234u64;
    let x: Vec<f32> = (0..cols).map(|_| test_rng_f32(&mut rng)).collect();
    let code_names: Vec<&str> = FITQ_CODES
        .iter()
        .map(|c| c.name)
        .chain(std::iter::once("plain8"))
        .collect();
    assert_eq!(code_names.len(), 16);
    let rot_configs = [(1usize, 1usize), (64usize, 1usize), (64usize, 32usize)];

    for cname in code_names {
        let s_row: Vec<f32> = if cname == "plain8" {
            (0..rows).map(|r| 0.001 + 0.00002 * (r as f32)).collect()
        } else {
            (0..rows).map(|r| 0.01 + 0.0004 * (r as f32)).collect()
        };
        for (rot_in, rot_out) in rot_configs {
            let in_sw = if rot_in > 1 {
                Some(make_sign_words(cols, &mut rng))
            } else {
                None
            };
            let out_sw = if rot_out > 1 {
                Some(make_sign_words(rows, &mut rng))
            } else {
                None
            };
            let (code_id, unit, streams_raw) = if cname == "plain8" {
                let raw: Vec<u8> = (0..rows * cols)
                    .map(|_| (test_rng_u32(&mut rng) & 0xFF) as u8)
                    .collect();
                (FITQ_PLAIN8_CODE_ID, 1.0f32, raw)
            } else {
                let spec = fitq_code_by_name(cname).unwrap();
                let nw = (rows / 16) * (cols / 16) * spec.words_per_tile;
                let words: Vec<u32> = (0..nw).map(|_| test_rng_u32(&mut rng)).collect();
                let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                (spec.id, spec.default_unit, raw)
            };
            let (rec, _) = pack_fitq_matrix_record(
                rows,
                cols,
                &FitqMatrixPackInput {
                    code_id,
                    rot_in,
                    rot_out,
                    unit,
                    streams_or_u8: &streams_raw,
                    s_row: &s_row,
                    out_signs_words: out_sw.as_deref(),
                    in_signs_words: in_sw.as_deref(),
                },
            )
            .unwrap();
            let w_deq = dequantize_fitq_matrix_f32(&rec).unwrap();
            let mut y_ref = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += (w_deq[r * cols + c] as f64) * (x[c] as f64);
                }
                y_ref[r] = acc as f32;
            }
            let mut y_f32 = vec![0.0f32; rows];
            let mut y_a8 = vec![0.0f32; rows];
            matvec_fitq_matrix_f32(&rec, &x, &mut y_f32).unwrap();
            matvec_fitq_matrix_a8(&rec, &x, &mut y_a8).unwrap();

            let err_f32 = max_abs_diff(&y_f32, &y_ref);
            assert!(
                err_f32 <= 1e-5,
                "code={cname} rot=({rot_in},{rot_out}) f32 err {err_f32} > 1e-5"
            );
            let ref_norm: f64 = y_ref.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            let a8_diff: f64 = y_a8
                .iter()
                .zip(y_ref.iter())
                .map(|(&a, &b)| ((a - b) as f64) * ((a - b) as f64))
                .sum::<f64>()
                .sqrt();
            let rel_a8 = a8_diff / ref_norm.max(1e-12);
            assert!(
                rel_a8 <= 5e-2,
                "code={cname} rot=({rot_in},{rot_out}) a8 rel err {rel_a8} > 5e-2"
            );
        }
    }
}

#[test]
fn test_pack_dense_fitq_from_hf_and_base_roundtrip() {
    let hs = 64usize;
    let inter = 128usize;
    let q_dim = 64usize;
    let kv_dim = 64usize;
    let pid = std::process::id();
    let hf_dir = std::env::temp_dir().join(format!("aegon-dense-fitq-hf-{pid}"));
    let fitq_dir = std::env::temp_dir().join(format!("aegon-dense-fitq-ckpt-{pid}"));
    let base_out = std::env::temp_dir().join(format!("aegon-dense-fitq-base-{pid}.aegon"));
    let out_from_hf = std::env::temp_dir().join(format!("aegon-dense-fitq-from-hf-{pid}.aegon"));
    let out_from_base = std::env::temp_dir().join(format!("aegon-dense-fitq-from-base-{pid}.aegon"));

    build_synthetic_dense_hf_dir(&hf_dir, hs, inter, q_dim, kv_dim);
    let (_, packed_records) = write_synthetic_dense_fitq_ckpt(&fitq_dir, hs, inter, q_dim, kv_dim);

    let rep_hf = pack_dense_fitq_from_hf(&hf_dir, &fitq_dir, &out_from_hf, false, false, true).unwrap();
    assert_eq!(rep_hf.fitq_tensors, 7);
    assert!(rep_hf.kept_tensors >= 4);

    let pack_opts = crate::pack::PackOptions::new(crate::pack::PackProfile::Q4);
    crate::pack::pack_file(&hf_dir, &base_out, &pack_opts, &mut |_| true).unwrap();
    let rep_base = pack_dense_fitq_from_base(&base_out, &fitq_dir, &out_from_base, false, false, true).unwrap();
    assert_eq!(rep_base.fitq_tensors, 7);
    assert_eq!(rep_base.kept_tensors, rep_hf.kept_tensors);
    assert_eq!(rep_base.fitq_bytes, rep_hf.fitq_bytes);

    let mapping = [
        ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"),
        ("blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight"),
        ("blk.0.attn_v.weight", "model.layers.0.self_attn.v_proj.weight"),
        ("blk.0.attn_output.weight", "model.layers.0.self_attn.o_proj.weight"),
        ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj.weight"),
        ("blk.0.ffn_up.weight", "model.layers.0.mlp.up_proj.weight"),
        ("blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight"),
    ];

    for out_path in [&out_from_hf, &out_from_base] {
        let af = AegonFile::open(out_path).unwrap();
        let (emb_e, _) = af.tensor("token_embd.weight").unwrap();
        assert_eq!(emb_e.dtype, DType::Q4G32);
        assert_eq!(emb_e.flags, 0);
        let (out_e, _) = af.tensor("output.weight").unwrap();
        assert_eq!(out_e.dtype, DType::Q4G32);
        assert_eq!(out_e.flags, 0);
        let (norm_e, _) = af.tensor("output_norm.weight").unwrap();
        assert_eq!(norm_e.dtype, DType::F32);

        let ws = crate::weights::WeightSource::open(out_path).unwrap();
        for (aegon_name, hf_name) in mapping {
            let (e, raw) = af.tensor(aegon_name).unwrap();
            assert_eq!(e.dtype, DType::Fitq);
            assert_eq!(e.ndim, 2);
            assert_eq!(e.flags, 0);
            assert!(ws.is_fitq(aegon_name));
            assert_eq!(raw, packed_records[hf_name].as_slice());

            let (bytes, hdr) = ws.fitq_matrix_bytes(aegon_name).unwrap();
            let cols = hdr.cols as usize;
            let rows = hdr.rows as usize;
            let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.19).sin()).collect();
            let mut y_mv = vec![0.0f32; rows];
            matvec_fitq_matrix_f32(bytes, &x, &mut y_mv).unwrap();
            let w_deq = dequantize_fitq_matrix_f32(bytes).unwrap();
            let mut y_ref = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += (w_deq[r * cols + c] as f64) * (x[c] as f64);
                }
                y_ref[r] = acc as f32;
            }
            assert!(
                max_abs_diff(&y_mv, &y_ref) <= 1e-5,
                "roundtrip mismatch on {aegon_name}"
            );
        }
    }

    let _ = fs::remove_dir_all(&hf_dir);
    let _ = fs::remove_dir_all(&fitq_dir);
    let _ = fs::remove_file(&base_out);
    let _ = fs::remove_file(&out_from_hf);
    let _ = fs::remove_file(&out_from_base);
}

#[test]
fn test_fitq_matrix_header_rejects_overlapping_and_out_of_order_spans() {
    let rows = 64usize;
    let cols = 64usize;
    let spec = fitq_code_by_name("fq2").unwrap();
    let streams = vec![0u8; (rows / 16) * (cols / 16) * spec.words_per_tile * 4];
    let s_row = vec![0.02f32; rows];
    let in_signs = vec![0x55AA_55AAu32; cols.div_ceil(32)];
    let out_signs = vec![0x33CC_33CCu32; rows.div_ceil(32)];
    let (rec, hdr) = pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id: spec.id,
            rot_in: 64,
            rot_out: 32,
            unit: spec.default_unit,
            streams_or_u8: &streams,
            s_row: &s_row,
            out_signs_words: Some(&out_signs),
            in_signs_words: Some(&in_signs),
        },
    )
    .unwrap();
    assert!(FitqMatrixHeader::from_bytes(&rec).is_ok());

    let set_word = |buf: &mut [u8], idx: usize, val: u32| {
        buf[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
    };

    let mut srow_overlaps_streams = rec.clone();
    set_word(&mut srow_overlaps_streams, 9, hdr.streams_off_w);
    assert!(FitqMatrixHeader::from_bytes(&srow_overlaps_streams).is_err());

    let mut in_signs_overlaps_srow = rec.clone();
    set_word(&mut in_signs_overlaps_srow, 10, hdr.srow_off_w);
    assert!(FitqMatrixHeader::from_bytes(&in_signs_overlaps_srow).is_err());

    let mut out_signs_overlaps_in_signs = rec.clone();
    set_word(&mut out_signs_overlaps_in_signs, 11, hdr.in_signs_off_w);
    assert!(FitqMatrixHeader::from_bytes(&out_signs_overlaps_in_signs).is_err());

    let mut signs_swapped = rec.clone();
    set_word(&mut signs_swapped, 10, hdr.out_signs_off_w);
    set_word(&mut signs_swapped, 11, hdr.in_signs_off_w);
    assert!(FitqMatrixHeader::from_bytes(&signs_swapped).is_err());
}

#[test]
fn test_fitq_matrix_record_validation_srow_sign_tails_and_ring_pad() {
    let rows = 48usize;
    let cols = 48usize;
    let spec = fitq_code_by_name("fq2").unwrap();
    let streams = vec![0u8; (rows / 16) * (cols / 16) * spec.words_per_tile * 4];
    let s_row = vec![0.02f32; rows];
    let valid_signs = vec![0x0000_FFFFu32, 0x0000_FFFFu32];

    let (rec, hdr) = pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id: spec.id,
            rot_in: 16,
            rot_out: 16,
            unit: spec.default_unit,
            streams_or_u8: &streams,
            s_row: &s_row,
            out_signs_words: Some(&valid_signs),
            in_signs_words: Some(&valid_signs),
        },
    )
    .unwrap();
    assert_eq!(validate_fitq_matrix_record(&rec).unwrap(), hdr);
    assert_eq!(validate_fitq_matrix_record_full(&rec).unwrap(), hdr);

    let mut tile_q = [0u8; 256];
    for spec_any in FITQ_CODES {
        let mut seed = 0x9E37_79B9u32 ^ ((spec_any.id as u32) << 16);
        for pat in [0x0000_0000u32, 0xFFFF_FFFF, 0xAAAA_AAAA, 0x5555_5555, 0xF0F0_F0F0] {
            let words = vec![pat; spec_any.words_per_tile];
            decode_tile_q(spec_any, &words, &mut tile_q).unwrap();
            assert!(tile_q.iter().all(|&q| q <= spec_any.q_max));
        }
        let rand_words: Vec<u32> = (0..spec_any.words_per_tile)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                seed
            })
            .collect();
        decode_tile_q(spec_any, &rand_words, &mut tile_q).unwrap();
        assert!(tile_q.iter().all(|&q| q <= spec_any.q_max));
    }

    let set_word = |buf: &mut [u8], idx: usize, val: u32| {
        buf[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
    };
    let x = vec![0.5f32; cols];
    let mut y = vec![0.0f32; rows];

    for bad_s in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0f32,
        1e-40f32,
    ] {
        let mut bad = rec.clone();
        set_word(&mut bad, hdr.srow_off_w as usize + 3, bad_s.to_bits());
        assert!(validate_fitq_matrix_record(&bad).is_err(), "accepted bad s_row={bad_s}");
        assert!(matvec_fitq_matrix_f32(&bad, &x, &mut y).is_err());
        assert!(matvec_fitq_matrix_with_header_f32(&hdr, &bad, &x, &mut y).is_err());
    }

    let bad_signs = vec![0x0000_FFFFu32, 0x0001_0000u32];
    assert!(pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id: spec.id,
            rot_in: 16,
            rot_out: 16,
            unit: spec.default_unit,
            streams_or_u8: &streams,
            s_row: &s_row,
            out_signs_words: Some(&valid_signs),
            in_signs_words: Some(&bad_signs),
        },
    )
    .is_err());
    assert!(pack_fitq_matrix_record(
        rows,
        cols,
        &FitqMatrixPackInput {
            code_id: spec.id,
            rot_in: 16,
            rot_out: 16,
            unit: spec.default_unit,
            streams_or_u8: &streams,
            s_row: &s_row,
            out_signs_words: Some(&bad_signs),
            in_signs_words: Some(&valid_signs),
        },
    )
    .is_err());

    let mut bad_in = rec.clone();
    set_word(&mut bad_in, hdr.in_signs_off_w as usize + 1, 0x0001_0000u32);
    assert!(validate_fitq_matrix_record(&bad_in).is_err());
    assert!(matvec_fitq_matrix_with_header_f32(&hdr, &bad_in, &x, &mut y).is_err());

    let mut bad_out = rec.clone();
    set_word(&mut bad_out, hdr.out_signs_off_w as usize + 1, 0x8000_0000u32);
    assert!(validate_fitq_matrix_record(&bad_out).is_err());
    assert!(matvec_fitq_matrix_with_header_f32(&hdr, &bad_out, &x, &mut y).is_err());

    let fq1p75 = fitq_code_by_name("fq1p75").unwrap();
    let mut ring_words = vec![0u32; 4];
    let mut q_out = vec![0u8; 8 * fq1p75.vec_len];
    assert!(decode_ring_q(fq1p75, 8, &ring_words, &mut q_out).is_ok());
    ring_words[1] = 1;
    assert!(decode_ring_q(fq1p75, 8, &ring_words, &mut q_out).is_err());

    let fq3 = fitq_code_by_name("fq3").unwrap();
    let (wc, wf) = ring_word_counts(fq3, 12).unwrap();
    let mut fq3_words = vec![0u32; wc + wf];
    let mut q3_out = vec![0u8; 12 * fq3.vec_len];
    assert!(decode_ring_q(fq3, 12, &fq3_words, &mut q3_out).is_ok());
    fq3_words[wc + wf - 1] = 0x1000_0000;
    assert!(decode_ring_q(fq3, 12, &fq3_words, &mut q3_out).is_err());

    let fq5 = fitq_code_by_name("fq5").unwrap();
    let (wc5, wf5) = ring_word_counts(fq5, 12).unwrap();
    let mut fq5_words = vec![0u32; wc5 + wf5];
    let mut q5_out = vec![0u8; 12 * fq5.vec_len];
    assert!(decode_ring_q(fq5, 12, &fq5_words, &mut q5_out).is_ok());
    fq5_words[wc5 + wf5 - 1] = 0x4000_0000;
    assert!(decode_ring_q(fq5, 12, &fq5_words, &mut q5_out).is_err());
}

fn write_custom_dense_ckpt(dir: &Path, mats: &[(&str, usize, usize, &str, &[u8], &[f32])]) {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).unwrap();
    let mut owned_parts: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut t_entries = Vec::new();
    let mut ts_entries = Vec::new();
    for &(name, rows, cols, cname, streams_raw, s_row) in mats {
        let s_row_raw: Vec<u8> = s_row.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut part_pairs = BTreeMap::new();
        let mut hash_chunks: Vec<&[u8]> = Vec::new();
        let st_key = format!("{name}.streams");
        owned_parts.push((
            st_key.clone(),
            "U32".into(),
            vec![(streams_raw.len() / 4) as u64],
            streams_raw.to_vec(),
        ));
        part_pairs.insert("streams", st_key);
        let srow_key = format!("{name}.s_row");
        owned_parts.push((srow_key.clone(), "F32".into(), vec![rows as u64], s_row_raw));
        part_pairs.insert("s_row", srow_key);
        let mut parts_json_entries = Vec::new();
        for (pk, pv) in &part_pairs {
            parts_json_entries.push(format!("\"{pk}\":\"{pv}\""));
            let (_, _, _, raw) = owned_parts.iter().find(|(n, _, _, _)| n == pv).unwrap();
            hash_chunks.push(raw.as_slice());
        }
        let t_sha = bytes_to_hex(&sha256_chunks(&hash_chunks));
        let spec = fitq_code_by_name(cname).unwrap();
        t_entries.push(format!(
            "\"{name}\":{{\"code\":\"{cname}\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,\"parts\":{{{}}},\"role\":\"dense\",\"rot_in\":1,\"rot_out\":1,\"shape\":[{rows},{cols}],\"shard\":0,\"sign_in\":null,\"tile_order\":\"input_major\",\"unit\":{:.10}}}",
            parts_json_entries.join(","),
            spec.default_unit
        ));
        ts_entries.push(format!("\"{name}\":\"{t_sha}\""));
    }
    let st_refs: Vec<(&str, &str, &[u64], &[u8])> = owned_parts
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
        .collect();
    let (shard_bytes, data_off) = make_st_shard_bytes(&st_refs);
    let shard_name = "model-00000-of-00001.safetensors";
    fs::write(dir.join(shard_name), &shard_bytes).unwrap();
    let shard_sha = sha256_hex(&shard_bytes);
    let tensors_json = format!("{{{}}}", t_entries.join(","));
    let ts_json = format!("{{{}}}", ts_entries.join(","));
    let tensors_val = parse_json(tensors_json.as_bytes()).unwrap();
    let ts_val = parse_json(ts_json.as_bytes()).unwrap();
    let weights_sha = compute_weights_sha256_v2(&tensors_val, &ts_val).unwrap();
    let zero_sig = "0".repeat(64);
    let mk_manifest = |sig: &str| {
        format!(
            "{{\"format\":\"FITQ\",\"meta\":{{\"a8_block_size\":128,\"names\":{{\"embedding\":\"model.embed_tokens.weight\",\"experts\":\"model.layers.{{l}}.mlp.experts.\",\"head\":\"lm_head.weight\",\"layers\":\"model.layers.\"}},\"partial\":null,\"shards\":[{{\"bytes\":{},\"data_offset\":{data_off},\"file\":\"{shard_name}\",\"sha256\":\"{shard_sha}\"}}],\"signature\":\"{sig}\",\"tensor_sha256\":{ts_json},\"weights_sha256\":\"{weights_sha}\"}},\"tensors\":{tensors_json},\"tile_order\":\"input_major\",\"version\":2}}",
            shard_bytes.len()
        )
    };
    let sig = sha256_hex(mk_manifest(&zero_sig).as_bytes());
    fs::write(dir.join("fitq_manifest.json"), mk_manifest(&sig).as_bytes()).unwrap();
}

#[test]
fn test_pack_dense_fitq_atomicity_aliasing_and_unmatched() {
    let hs = 64usize;
    let inter = 128usize;
    let q_dim = 64usize;
    let kv_dim = 64usize;
    let pid = std::process::id();
    let root = std::env::temp_dir().join(format!("aegon-dense-fitq-atomicity-{pid}"));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let hf_dir = root.join("hf");
    let base_path = root.join("base.aegon");
    let out_dir = root.join("out");
    fs::create_dir_all(&out_dir).unwrap();
    let out_path = out_dir.join("existing.aegon");
    build_synthetic_dense_hf_dir(&hf_dir, hs, inter, q_dim, kv_dim);
    let pack_opts = crate::pack::PackOptions::new(crate::pack::PackProfile::Q4);
    crate::pack::pack_file(&hf_dir, &base_path, &pack_opts, &mut |_| true).unwrap();
    let orig_base = fs::read(&base_path).unwrap();

    let ckpt_zero = root.join("ckpt_zero");
    let spec = fitq_code_by_name("fq2").unwrap();
    let st_64 = vec![0u8; (64 / 16) * (64 / 16) * spec.words_per_tile * 4];
    let srow_64 = vec![0.02f32; 64];
    write_custom_dense_ckpt(
        &ckpt_zero,
        &[("lm_head.weight", 64, 64, "fq2", &st_64, &srow_64)],
    );

    assert!(pack_dense_fitq_from_base(&base_path, &ckpt_zero, &base_path, false, false, true).is_err());
    assert_eq!(fs::read(&base_path).unwrap(), orig_base);

    #[cfg(unix)]
    {
        let alias_link = root.join("base-alias.aegon");
        std::os::unix::fs::symlink(&base_path, &alias_link).unwrap();
        assert!(
            pack_dense_fitq_from_base(&base_path, &ckpt_zero, &alias_link, false, false, true)
                .is_err()
        );
        assert_eq!(fs::read(&base_path).unwrap(), orig_base);
    }

    let sentinel = b"PREEXISTING_VALID_OUTPUT_SENTINEL".to_vec();
    fs::write(&out_path, &sentinel).unwrap();
    assert!(pack_dense_fitq_from_base(&base_path, &ckpt_zero, &out_path, false, false, true).is_err());
    assert_eq!(fs::read(&out_path).unwrap(), sentinel);
    assert_eq!(fs::read_dir(&out_dir).unwrap().count(), 1);

    let ckpt_bad_srow = root.join("ckpt_bad_srow");
    let mut bad_srow = vec![0.02f32; 64];
    bad_srow[5] = f32::NAN;
    write_custom_dense_ckpt(
        &ckpt_bad_srow,
        &[(
            "model.layers.0.self_attn.q_proj.weight",
            64,
            64,
            "fq2",
            &st_64,
            &bad_srow,
        )],
    );
    assert!(
        pack_dense_fitq_from_base(&base_path, &ckpt_bad_srow, &out_path, false, false, true)
            .is_err()
    );
    assert_eq!(fs::read(&out_path).unwrap(), sentinel);
    assert_eq!(fs::read_dir(&out_dir).unwrap().count(), 1);

    let ckpt_unmatched = root.join("ckpt_unmatched");
    write_custom_dense_ckpt(
        &ckpt_unmatched,
        &[
            (
                "model.layers.0.self_attn.q_proj.weight",
                64,
                64,
                "fq2",
                &st_64,
                &srow_64,
            ),
            ("z_extra.weight", 64, 64, "fq2", &st_64, &srow_64),
            ("lm_head.weight", 64, 64, "fq2", &st_64, &srow_64),
        ],
    );
    let rep =
        pack_dense_fitq_from_base(&base_path, &ckpt_unmatched, &out_path, false, false, true)
            .unwrap();
    assert_eq!(rep.fitq_tensors, 1);
    assert_eq!(
        rep.unmatched_records,
        vec!["lm_head.weight".to_string(), "z_extra.weight".to_string()]
    );
    assert_eq!(fs::read_dir(&out_dir).unwrap().count(), 1);

    let _ = fs::remove_dir_all(&root);
}

struct SynthFitqSpec<'a> {
    hf_name: &'a str,
    rows: usize,
    cols: usize,
    code_name: &'a str,
    rot_in: usize,
    rot_out: usize,
}

fn write_synth_fitq_ckpt_with_prefix(
    dir: &Path,
    layers_pfx: &str,
    specs: &[SynthFitqSpec<'_>],
    seed: u64,
) -> BTreeMap<String, Vec<u8>> {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).unwrap();
    let mut rng = seed;

    let mut sign_in_keys: BTreeMap<(usize, usize), (String, Vec<u32>, Vec<u8>)> = BTreeMap::new();
    for s in specs {
        if s.rot_in > 1 && !sign_in_keys.contains_key(&(s.cols, s.rot_in)) {
            let sw = make_sign_words(s.cols, &mut rng);
            let raw: Vec<u8> = sw.iter().flat_map(|w| w.to_le_bytes()).collect();
            let key = format!("L0.in.{}.{}", s.cols, s.rot_in);
            sign_in_keys.insert((s.cols, s.rot_in), (key, sw, raw));
        }
    }

    let mut owned_parts: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut t_entries = Vec::new();
    let mut ts_entries = Vec::new();
    let mut packed_records = BTreeMap::new();

    for (&(n, blk), (sname, _, sbytes)) in &sign_in_keys {
        let pkey = format!("{sname}.bits");
        owned_parts.push((
            pkey.clone(),
            "U32".into(),
            vec![n.div_ceil(32) as u64],
            sbytes.clone(),
        ));
        t_entries.push(format!(
            "\"{sname}\":{{\"block\":{blk},\"kind\":\"signs\",\"layer\":0,\"n\":{n},\"parts\":{{\"bits\":\"{pkey}\"}},\"role\":\"signs\",\"shape\":[{n}],\"shard\":0}}"
        ));
        ts_entries.push(format!("\"{sname}\":\"{}\"", sha256_hex(sbytes)));
    }

    for s in specs {
        let s_row: Vec<f32> = if s.code_name == "plain8" {
            (0..s.rows)
                .map(|r| 0.001 + 0.00002 * (r as f32))
                .collect()
        } else {
            (0..s.rows)
                .map(|r| 0.015 + 0.0005 * (r as f32))
                .collect()
        };
        let s_row_raw: Vec<u8> = s_row.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_sw = if s.rot_out > 1 {
            Some(make_sign_words(s.rows, &mut rng))
        } else {
            None
        };
        let out_raw = out_sw
            .as_ref()
            .map(|sw| sw.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());

        let (unit, streams_raw, code_id) = if s.code_name == "plain8" {
            let b: Vec<u8> = (0..(s.rows * s.cols))
                .map(|_| (test_rng_u32(&mut rng) & 0xFF) as u8)
                .collect();
            (None, b, FITQ_PLAIN8_CODE_ID)
        } else {
            let spec = fitq_code_by_name(s.code_name).unwrap();
            let nw = (s.rows / 16) * (s.cols / 16) * spec.words_per_tile;
            let words: Vec<u32> = (0..nw)
                .map(|_| test_rng_u32(&mut rng) & 0x0101_0101)
                .collect();
            let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            (Some(spec.default_unit), raw, spec.id)
        };
        let (sign_in_key, in_sw) = if s.rot_in > 1 {
            let (k, sw, _) = sign_in_keys.get(&(s.cols, s.rot_in)).unwrap();
            (Some(k.as_str()), Some(sw.as_slice()))
        } else {
            (None, None)
        };

        let (rec_bytes, _) = pack_fitq_matrix_record(
            s.rows,
            s.cols,
            &FitqMatrixPackInput {
                code_id,
                rot_in: s.rot_in,
                rot_out: s.rot_out,
                unit: unit.unwrap_or(1.0),
                streams_or_u8: &streams_raw,
                s_row: &s_row,
                out_signs_words: out_sw.as_deref(),
                in_signs_words: in_sw,
            },
        )
        .unwrap();
        packed_records.insert(s.hf_name.to_string(), rec_bytes);

        let mut part_pairs = BTreeMap::new();
        if s.code_name == "plain8" {
            let u8_key = format!("{}.u8", s.hf_name);
            owned_parts.push((
                u8_key.clone(),
                "U8".into(),
                vec![s.rows as u64, s.cols as u64],
                streams_raw,
            ));
            part_pairs.insert("u8", u8_key);
        } else {
            let st_key = format!("{}.streams", s.hf_name);
            owned_parts.push((
                st_key.clone(),
                "U32".into(),
                vec![(streams_raw.len() / 4) as u64],
                streams_raw,
            ));
            part_pairs.insert("streams", st_key);
        }
        let srow_key = format!("{}.s_row", s.hf_name);
        owned_parts.push((
            srow_key.clone(),
            "F32".into(),
            vec![s.rows as u64],
            s_row_raw,
        ));
        part_pairs.insert("s_row", srow_key);
        if let Some(os_raw) = out_raw {
            let os_key = format!("{}.out_signs", s.hf_name);
            owned_parts.push((
                os_key.clone(),
                "U32".into(),
                vec![(os_raw.len() / 4) as u64],
                os_raw,
            ));
            part_pairs.insert("out_signs", os_key);
        }
        let mut parts_json_entries = Vec::new();
        let mut hash_chunks: Vec<&[u8]> = Vec::new();
        for (pk, pv) in &part_pairs {
            parts_json_entries.push(format!("\"{pk}\":\"{pv}\""));
            let (_, _, _, raw) = owned_parts.iter().find(|(n, _, _, _)| n == pv).unwrap();
            hash_chunks.push(raw.as_slice());
        }
        let t_sha = bytes_to_hex(&sha256_chunks(&hash_chunks));
        let sign_in_json = match sign_in_key {
            Some(k) => format!("\"{k}\""),
            None => "null".to_string(),
        };
        if s.code_name == "plain8" {
            t_entries.push(format!(
                "\"{}\":{{\"kind\":\"plain8\",\"layer\":0,\"parts\":{{{}}},\"role\":\"dense\",\"rot_in\":{},\"rot_out\":{},\"shape\":[{},{}],\"shard\":0,\"sign_in\":{sign_in_json}}}",
                s.hf_name,
                parts_json_entries.join(","),
                s.rot_in,
                s.rot_out,
                s.rows,
                s.cols
            ));
        } else {
            let u = unit.unwrap();
            t_entries.push(format!(
                "\"{}\":{{\"code\":\"{}\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,\"parts\":{{{}}},\"role\":\"dense\",\"rot_in\":{},\"rot_out\":{},\"shape\":[{},{}],\"shard\":0,\"sign_in\":{sign_in_json},\"tile_order\":\"input_major\",\"unit\":{u:.10}}}",
                s.hf_name,
                s.code_name,
                parts_json_entries.join(","),
                s.rot_in,
                s.rot_out,
                s.rows,
                s.cols
            ));
        }
        ts_entries.push(format!("\"{}\":\"{t_sha}\"", s.hf_name));
    }

    let st_refs: Vec<(&str, &str, &[u64], &[u8])> = owned_parts
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
        .collect();
    let (shard_bytes, data_off) = make_st_shard_bytes(&st_refs);
    let shard_name = "model-00000-of-00001.safetensors";
    fs::write(dir.join(shard_name), &shard_bytes).unwrap();
    let shard_sha = sha256_hex(&shard_bytes);
    let tensors_json = format!("{{{}}}", t_entries.join(","));
    let ts_json = format!("{{{}}}", ts_entries.join(","));
    let tensors_val = parse_json(tensors_json.as_bytes()).unwrap();
    let ts_val = parse_json(ts_json.as_bytes()).unwrap();
    let weights_sha = compute_weights_sha256_v2(&tensors_val, &ts_val).unwrap();
    let zero_sig = "0".repeat(64);
    let mk_manifest = |sig: &str| {
        format!(
            "{{\"format\":\"FITQ\",\"meta\":{{\"a8_block_size\":128,\"names\":{{\"embedding\":\"model.embed_tokens.weight\",\"experts\":\"{layers_pfx}{{l}}.mlp.experts.\",\"head\":\"lm_head.weight\",\"layers\":\"{layers_pfx}\"}},\"partial\":null,\"shards\":[{{\"bytes\":{},\"data_offset\":{data_off},\"file\":\"{shard_name}\",\"sha256\":\"{shard_sha}\"}}],\"signature\":\"{sig}\",\"tensor_sha256\":{ts_json},\"weights_sha256\":\"{weights_sha}\"}},\"tensors\":{tensors_json},\"tile_order\":\"input_major\",\"version\":2}}",
            shard_bytes.len()
        )
    };
    let sig = sha256_hex(mk_manifest(&zero_sig).as_bytes());
    fs::write(dir.join("fitq_manifest.json"), mk_manifest(&sig).as_bytes()).unwrap();
    packed_records
}

fn synth_f32_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = seed;
    (0..n)
        .flat_map(|_| (test_rng_f32(&mut rng) * 0.25).to_le_bytes())
        .collect()
}

fn synth_q4_soa_bytes(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let sc_off = crate::quant::q4_g32_scales_offset(rows, cols);
    let total = crate::quant::q4_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total];
    let q_stride = cols / 2;
    let ng = cols / 32;
    let s_stride = ng * 2;
    let mut rng = seed;
    let mut row = vec![0.0f32; cols];
    let mut sc = vec![0u16; ng];
    for r in 0..rows {
        for v in &mut row {
            *v = test_rng_f32(&mut rng) * 0.1;
        }
        crate::quant::quantize_row_q4_g32(
            &row,
            &mut out[r * q_stride..(r + 1) * q_stride],
            &mut sc,
        );
        let dst = &mut out[sc_off + r * s_stride..sc_off + (r + 1) * s_stride];
        for (g, &h) in sc.iter().enumerate() {
            dst[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    out
}

#[test]
fn test_dense_fitq_candidate_names_gemma4_and_dory2_guards() {
    let sp = dense_fitq_candidate_names("loop.state_proj.weight", "model.layers.").unwrap();
    assert_eq!(
        sp,
        vec![
            "model.state_update.proj.weight",
            "model.language_model.state_update.proj.weight",
            "loop.state_proj.weight",
        ]
    );
    let sp_custom =
        dense_fitq_candidate_names("loop.state_proj.weight", "custom_lm.layers.").unwrap();
    assert_eq!(sp_custom[0], "custom_lm.state_update.proj.weight");
    assert!(dense_fitq_candidate_names("l+0.q", "model.language_model.layers.").is_none());
    assert!(dense_fitq_candidate_names("l0.ple_gate", "model.language_model.layers.").is_none());
    assert!(dense_fitq_candidate_names("l0.ple_proj", "model.language_model.layers.").is_none());
    assert!(dense_fitq_candidate_names("ple_model_proj", "model.language_model.layers.").is_none());
    assert!(dense_fitq_candidate_names("vision.patch_embed.weight", "model.language_model.layers.").is_none());
    assert!(dense_fitq_candidate_names("blk.0.gdp_conv.weight", "model.layers.").is_none());
    assert!(dense_fitq_candidate_names("blk.0.gdp_a_log", "model.layers.").is_none());
    assert!(dense_fitq_candidate_names("blk.0.gdp_dt_bias", "model.layers.").is_none());
    assert!(dense_fitq_candidate_names("blk.0.gdp_norm.weight", "model.layers.").is_none());
    assert!(dense_fitq_candidate_names("loop.state_proj.bias", "model.layers.").is_none());
    assert!(dense_fitq_candidate_names("token_embd.weight", "model.layers.").is_none());
    assert!(dense_fitq_candidate_names("output.weight", "model.layers.").is_none());
    let g_in = dense_fitq_candidate_names("blk.0.gdp_in.weight", "model.layers.").unwrap();
    assert!(g_in.contains(&"model.layers.0.mixer.gdp_in.weight".to_string()));
    assert!(g_in.contains(&"model.layers.0.mixer.in_proj.weight".to_string()));
}

#[test]
fn test_pack_dense_fitq_gemma4_roundtrip() {
    use crate::config::{Gemma4Config, LayerType};
    use crate::format::ArchId;

    let vocab = 32usize;
    let hs = 64usize;
    let inter = 64usize;
    let n_layers = 4usize;
    let n_heads = 2usize;
    let n_kv = 2usize;
    let hd_s = 32usize;
    let hd_f = 32usize;
    let ple_dim = 32usize;
    let cfg = Gemma4Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: inter,
        use_double_wide_mlp: true,
        num_hidden_layers: n_layers,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd_s,
        global_head_dim: hd_f,
        sliding_window: 16,
        num_kv_shared_layers: 2,
        hidden_size_per_layer_input: ple_dim,
        vocab_size_per_layer_input: vocab,
        rms_norm_eps: 1e-6,
        final_logit_softcapping: 30.0,
        rope_theta_sliding: 10000.0,
        rope_theta_full: 1_000_000.0,
        partial_rotary_factor_full: 0.25,
        tie_word_embeddings: true,
        bos_token_id: 2,
        eos_token_ids: vec![1],
        layer_types: vec![
            LayerType::Sliding,
            LayerType::Full,
            LayerType::Sliding,
            LayerType::Full,
        ],
    };

    let pid = std::process::id();
    let root = std::env::temp_dir().join(format!("aegon-dense-fitq-gemma4-{pid}"));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let base_path = root.join("base.aegon");
    let fitq_dir = root.join("fitq");
    let out_path = root.join("out.aegon");

    let mut wr = AegonWriter::create(
        &base_path,
        ArchId::Gemma4Text,
        &cfg.to_json_bytes(),
        b"{}",
    )
    .unwrap();

    let mut kept_bytes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut put_kept = |wr: &mut AegonWriter, name: &str, dt: DType, sh: &[u64], data: Vec<u8>| {
        wr.add_tensor(name, dt, sh, &data).unwrap();
        kept_bytes.insert(name.to_string(), data);
    };

    put_kept(
        &mut wr,
        "embed",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        synth_q4_soa_bytes(vocab, hs, 1),
    );
    put_kept(
        &mut wr,
        "ple",
        DType::Q4G32,
        &[vocab as u64, (n_layers * ple_dim) as u64],
        synth_q4_soa_bytes(vocab, n_layers * ple_dim, 2),
    );
    put_kept(
        &mut wr,
        "ple_model_proj",
        DType::Q4G32,
        &[(n_layers * ple_dim) as u64, hs as u64],
        synth_q4_soa_bytes(n_layers * ple_dim, hs, 3),
    );
    put_kept(
        &mut wr,
        "ple_proj_norm",
        DType::F32,
        &[ple_dim as u64],
        synth_f32_bytes(ple_dim, 4),
    );
    put_kept(
        &mut wr,
        "final_norm",
        DType::F32,
        &[hs as u64],
        synth_f32_bytes(hs, 5),
    );
    put_kept(
        &mut wr,
        "vision.patch_embed.weight",
        DType::F32,
        &[16, 16],
        synth_f32_bytes(256, 6),
    );

    let mut specs = Vec::new();
    let mut expected_fitq: Vec<(String, String, usize, usize)> = Vec::new();
    let pfx = "model.language_model.layers.";
    for l in 0..n_layers {
        let p = format!("l{l}");
        let hd = cfg.layer_head_dim(l);
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let li = cfg.layer_intermediate_size(l);
        let shared = cfg.is_kv_shared(l);
        put_kept(
            &mut wr,
            &format!("{p}.in_norm"),
            DType::F32,
            &[hs as u64],
            synth_f32_bytes(hs, 100 + l as u64),
        );
        put_kept(
            &mut wr,
            &format!("{p}.post_attn_norm"),
            DType::F32,
            &[hs as u64],
            synth_f32_bytes(hs, 110 + l as u64),
        );
        put_kept(
            &mut wr,
            &format!("{p}.pre_ffn_norm"),
            DType::F32,
            &[hs as u64],
            synth_f32_bytes(hs, 120 + l as u64),
        );
        put_kept(
            &mut wr,
            &format!("{p}.post_ffn_norm"),
            DType::F32,
            &[hs as u64],
            synth_f32_bytes(hs, 130 + l as u64),
        );
        put_kept(
            &mut wr,
            &format!("{p}.post_ple_norm"),
            DType::F32,
            &[hs as u64],
            synth_f32_bytes(hs, 140 + l as u64),
        );
        put_kept(
            &mut wr,
            &format!("{p}.q_norm"),
            DType::F32,
            &[hd as u64],
            synth_f32_bytes(hd, 150 + l as u64),
        );
        put_kept(
            &mut wr,
            &format!("{p}.scalar"),
            DType::F32,
            &[1],
            1.0f32.to_le_bytes().to_vec(),
        );
        put_kept(
            &mut wr,
            &format!("{p}.ple_gate"),
            DType::Q4G32,
            &[ple_dim as u64, hs as u64],
            synth_q4_soa_bytes(ple_dim, hs, 160 + l as u64),
        );
        put_kept(
            &mut wr,
            &format!("{p}.ple_proj"),
            DType::Q4G32,
            &[hs as u64, ple_dim as u64],
            synth_q4_soa_bytes(hs, ple_dim, 170 + l as u64),
        );

        let mut add_lin = |wr: &mut AegonWriter, short: &str, hf_s: &str, rows: usize, cols: usize| {
            let aname = format!("{p}.{short}");
            wr.add_tensor(
                &aname,
                DType::Q4G32,
                &[rows as u64, cols as u64],
                &synth_q4_soa_bytes(rows, cols, 200 + l as u64 + rows as u64),
            )
            .unwrap();
            let hname = format!("{pfx}{l}.{hf_s}");
            expected_fitq.push((aname, hname, rows, cols));
        };
        add_lin(&mut wr, "q", "self_attn.q_proj.weight", q_dim, hs);
        if !shared {
            put_kept(
                &mut wr,
                &format!("{p}.k_norm"),
                DType::F32,
                &[hd as u64],
                synth_f32_bytes(hd, 180 + l as u64),
            );
            add_lin(&mut wr, "k", "self_attn.k_proj.weight", kv_dim, hs);
            add_lin(&mut wr, "v", "self_attn.v_proj.weight", kv_dim, hs);
        }
        add_lin(&mut wr, "o", "self_attn.o_proj.weight", hs, q_dim);
        add_lin(&mut wr, "gate", "mlp.gate_proj.weight", li, hs);
        add_lin(&mut wr, "up", "mlp.up_proj.weight", li, hs);
        add_lin(&mut wr, "down", "mlp.down_proj.weight", hs, li);
    }
    wr.finish().unwrap();

    let code_cycle: [(&str, usize, usize); 4] = [
        ("fq2p5", 64, 32),
        ("fq4", 64, 1),
        ("plain8", 1, 1),
        ("fq3", 64, 32),
    ];
    for (idx, (_, hname, rows, cols)) in expected_fitq.iter().enumerate() {
        let (cname, ri, ro) = code_cycle[idx % code_cycle.len()];
        specs.push(SynthFitqSpec {
            hf_name: hname,
            rows: *rows,
            cols: *cols,
            code_name: cname,
            rot_in: if ri <= *cols && cols.is_multiple_of(ri) { ri } else { 1 },
            rot_out: if ro <= *rows && rows.is_multiple_of(ro) { ro } else { 1 },
        });
    }
    let packed_records =
        write_synth_fitq_ckpt_with_prefix(&fitq_dir, pfx, &specs, 0x000A_11CE_0001);

    let rep = pack_dense_fitq_from_base(&base_path, &fitq_dir, &out_path, false, false, true).unwrap();
    assert_eq!(rep.fitq_tensors, expected_fitq.len());
    assert_eq!(rep.kept_tensors, kept_bytes.len());
    assert!(
        rep.unmatched_records.iter().all(|n| n.starts_with("L0.in.")),
        "unexpected unmatched records: {:?}",
        rep.unmatched_records
    );

    let af = AegonFile::open(&out_path).unwrap();
    let ws = crate::weights::WeightSource::open(&out_path).unwrap();
    for (aname, hname, rows, cols) in &expected_fitq {
        let (e, raw) = af.tensor(aname).unwrap();
        assert_eq!(e.dtype, DType::Fitq, "{aname}");
        assert_eq!(e.ndim, 2, "{aname}");
        assert_eq!(e.flags, 0, "{aname}");
        assert_eq!(&e.shape[..2], &[*rows as u64, *cols as u64], "{aname}");
        assert_eq!(raw, packed_records[hname].as_slice(), "{aname}");
        assert_eq!(ws.fitq_matrix_size_bytes(aname).unwrap(), raw.len());
        let (bytes, hdr) = ws.fitq_matrix_bytes(aname).unwrap();
        assert_eq!(hdr.rows as usize, *rows);
        assert_eq!(hdr.cols as usize, *cols);
        let x: Vec<f32> = (0..*cols).map(|i| ((i as f32) * 0.13).cos()).collect();
        let mut y_mv = vec![0.0f32; *rows];
        matvec_fitq_matrix_f32(bytes, &x, &mut y_mv).unwrap();
        assert!(y_mv.iter().all(|v| v.is_finite()));
    }
    for (kname, kbytes) in &kept_bytes {
        let (e, raw) = af.tensor(kname).unwrap();
        assert_ne!(e.dtype, DType::Fitq, "{kname} must stay intact");
        assert_eq!(raw, kbytes.as_slice(), "{kname} bytes altered");
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_pack_dense_fitq_dory2_roundtrip() {
    use crate::dory2::{Dory2Config, Dory2LayerKind, Dory2Region};
    use crate::format::ArchId;

    let vocab = 32usize;
    let hs = 64usize;
    let inter = 128usize;
    let n_heads = 2usize;
    let n_kv = 2usize;
    let hd = 32usize;
    let rank = 32usize;
    let cfg = Dory2Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: inter,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd,
        gdp_value_heads: 4,
        gdp_value_dim: 16,
        gdp_key_heads: 2,
        gdp_key_dim: 16,
        gdp_writes: 3,
        conv_kernel: 4,
        n_input_layers: 2,
        n_recurrent_layers: 2,
        n_output_layers: 2,
        adapter_rank: rank,
        rms_norm_eps: 1e-5,
        max_position_embeddings: 64,
        layer_kinds: vec![
            Dory2LayerKind::Gdp,
            Dory2LayerKind::Attention,
            Dory2LayerKind::Gdp,
            Dory2LayerKind::Mlp,
            Dory2LayerKind::Attention,
            Dory2LayerKind::Mlp,
        ],
        max_loops: 3,
        default_loops: 2,
        eos_token_ids: vec![2],
    };
    cfg.validate().unwrap();
    let cond_rows = cfg.cond_rows();
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let vd = cfg.gdp_value_total();
    let conv_ch = cfg.conv_channels();
    let gdp_in_rows = cfg.gdp_in_rows();

    let pid = std::process::id();
    let root = std::env::temp_dir().join(format!("aegon-dense-fitq-dory2-{pid}"));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let base_path = root.join("base.aegon");
    let fitq_dir = root.join("fitq");
    let out_path = root.join("out.aegon");

    let mut wr = AegonWriter::create(&base_path, ArchId::Dory2, &cfg.to_json_bytes(), b"{}").unwrap();
    let mut kept_bytes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut put_kept = |wr: &mut AegonWriter, name: &str, dt: DType, sh: &[u64], data: Vec<u8>| {
        wr.add_tensor(name, dt, sh, &data).unwrap();
        kept_bytes.insert(name.to_string(), data);
    };

    put_kept(
        &mut wr,
        "token_embd.weight",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        synth_q4_soa_bytes(vocab, hs, 1),
    );
    put_kept(
        &mut wr,
        "output.weight",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        synth_q4_soa_bytes(vocab, hs, 2),
    );
    put_kept(
        &mut wr,
        "output_norm.weight",
        DType::F32,
        &[hs as u64],
        synth_f32_bytes(hs, 3),
    );
    put_kept(
        &mut wr,
        "loop.entry_norm.weight",
        DType::F32,
        &[hs as u64],
        synth_f32_bytes(hs, 4),
    );
    put_kept(
        &mut wr,
        "loop.base_alpha",
        DType::F32,
        &[hs as u64],
        synth_f32_bytes(hs, 5),
    );
    put_kept(
        &mut wr,
        "loop.entry_gamma",
        DType::F32,
        &[cond_rows as u64, hs as u64],
        synth_f32_bytes(cond_rows * hs, 6),
    );
    put_kept(
        &mut wr,
        "loop.entry_beta",
        DType::F32,
        &[cond_rows as u64, hs as u64],
        synth_f32_bytes(cond_rows * hs, 7),
    );
    put_kept(
        &mut wr,
        "loop.input_mix",
        DType::F32,
        &[cond_rows as u64, hs as u64],
        synth_f32_bytes(cond_rows * hs, 8),
    );
    put_kept(
        &mut wr,
        "loop.exit_gate",
        DType::F32,
        &[cond_rows as u64, hs as u64],
        synth_f32_bytes(cond_rows * hs, 9),
    );
    put_kept(
        &mut wr,
        "loop.state_proj.bias",
        DType::F32,
        &[hs as u64],
        synth_f32_bytes(hs, 10),
    );

    let mut expected_fitq: Vec<(String, String, usize, usize)> = Vec::new();
    wr.add_tensor(
        "loop.state_proj.weight",
        DType::Q4G32,
        &[hs as u64, hs as u64],
        &synth_q4_soa_bytes(hs, hs, 11),
    )
    .unwrap();
    expected_fitq.push((
        "loop.state_proj.weight".into(),
        "model.state_update.proj.weight".into(),
        hs,
        hs,
    ));

    let pfx = "model.layers.";
    for l in 0..cfg.num_layers() {
        let p = format!("blk.{l}");
        put_kept(
            &mut wr,
            &format!("{p}.norm.weight"),
            DType::F32,
            &[hs as u64],
            synth_f32_bytes(hs, 100 + l as u64),
        );
        if cfg.region(l) != Dory2Region::Input {
            let rows = if cfg.region(l) == Dory2Region::Recurrent {
                cond_rows
            } else {
                cfg.max_loops
            };
            put_kept(
                &mut wr,
                &format!("{p}.loop_gamma"),
                DType::F32,
                &[rows as u64, hs as u64],
                synth_f32_bytes(rows * hs, 110 + l as u64),
            );
            put_kept(
                &mut wr,
                &format!("{p}.loop_beta"),
                DType::F32,
                &[rows as u64, hs as u64],
                synth_f32_bytes(rows * hs, 120 + l as u64),
            );
            put_kept(
                &mut wr,
                &format!("{p}.loop_gate"),
                DType::F32,
                &[rows as u64, hs as u64],
                synth_f32_bytes(rows * hs, 130 + l as u64),
            );
            put_kept(
                &mut wr,
                &format!("{p}.loop_adapter_gate"),
                DType::F32,
                &[rows as u64, rank as u64],
                synth_f32_bytes(rows * rank, 140 + l as u64),
            );
            let dn = format!("{p}.loop_down.weight");
            let up = format!("{p}.loop_up.weight");
            wr.add_tensor(&dn, DType::Q4G32, &[rank as u64, hs as u64], &synth_q4_soa_bytes(rank, hs, 150 + l as u64)).unwrap();
            wr.add_tensor(&up, DType::Q4G32, &[hs as u64, rank as u64], &synth_q4_soa_bytes(hs, rank, 160 + l as u64)).unwrap();
            expected_fitq.push((dn, format!("{pfx}{l}.loop_conditioning.down_proj.weight"), rank, hs));
            expected_fitq.push((up, format!("{pfx}{l}.loop_conditioning.up_proj.weight"), hs, rank));
        }
        match cfg.layer_kinds[l] {
            Dory2LayerKind::Gdp => {
                put_kept(
                    &mut wr,
                    &format!("{p}.gdp_conv.weight"),
                    DType::F32,
                    &[conv_ch as u64, cfg.conv_kernel as u64],
                    synth_f32_bytes(conv_ch * cfg.conv_kernel, 200 + l as u64),
                );
                put_kept(
                    &mut wr,
                    &format!("{p}.gdp_a_log"),
                    DType::F32,
                    &[cfg.gdp_value_heads as u64],
                    synth_f32_bytes(cfg.gdp_value_heads, 210 + l as u64),
                );
                put_kept(
                    &mut wr,
                    &format!("{p}.gdp_dt_bias"),
                    DType::F32,
                    &[cfg.gdp_value_heads as u64],
                    synth_f32_bytes(cfg.gdp_value_heads, 220 + l as u64),
                );
                put_kept(
                    &mut wr,
                    &format!("{p}.gdp_norm.weight"),
                    DType::F32,
                    &[vd as u64],
                    synth_f32_bytes(vd, 230 + l as u64),
                );
                assert!(gdp_in_rows.is_multiple_of(16));
                let gi = format!("{p}.gdp_in.weight");
                wr.add_tensor(&gi, DType::Q4G32, &[gdp_in_rows as u64, hs as u64], &synth_q4_soa_bytes(gdp_in_rows, hs, 240 + l as u64)).unwrap();
                let hf_gi = if l == 0 {
                    format!("{pfx}{l}.mixer.gdp_in.weight")
                } else {
                    format!("{pfx}{l}.mixer.in_proj.weight")
                };
                expected_fitq.push((gi, hf_gi, gdp_in_rows, hs));
                let go = format!("{p}.gdp_out.weight");
                wr.add_tensor(&go, DType::Q4G32, &[hs as u64, vd as u64], &synth_q4_soa_bytes(hs, vd, 250 + l as u64)).unwrap();
                expected_fitq.push((go, format!("{pfx}{l}.mixer.out_proj.weight"), hs, vd));
            }
            Dory2LayerKind::Attention => {
                for (suf, hf_s, r, c, sd) in [
                    ("attn_q.weight", "mixer.q_proj.weight", q_dim, hs, 300),
                    ("attn_k.weight", "mixer.k_proj.weight", kv_dim, hs, 310),
                    ("attn_v.weight", "mixer.v_proj.weight", kv_dim, hs, 320),
                    ("attn_output.weight", "mixer.o_proj.weight", hs, q_dim, 330),
                ] {
                    let an = format!("{p}.{suf}");
                    wr.add_tensor(&an, DType::Q4G32, &[r as u64, c as u64], &synth_q4_soa_bytes(r, c, sd + l as u64)).unwrap();
                    expected_fitq.push((an, format!("{pfx}{l}.{hf_s}"), r, c));
                }
            }
            Dory2LayerKind::Mlp => {
                for (suf, hf_s, r, c, sd) in [
                    ("ffn_up.weight", "mixer.up_proj.weight", inter, hs, 400),
                    ("ffn_down.weight", "mixer.down_proj.weight", hs, inter, 410),
                ] {
                    let an = format!("{p}.{suf}");
                    wr.add_tensor(&an, DType::Q4G32, &[r as u64, c as u64], &synth_q4_soa_bytes(r, c, sd + l as u64)).unwrap();
                    expected_fitq.push((an, format!("{pfx}{l}.{hf_s}"), r, c));
                }
            }
        }
    }
    wr.finish().unwrap();

    let code_cycle: [(&str, usize, usize); 4] = [
        ("fq2p5", 64, 16),
        ("fq4", 32, 1),
        ("plain8", 1, 1),
        ("fq3", 64, 32),
    ];
    let mut specs = Vec::new();
    for (idx, (_, hname, rows, cols)) in expected_fitq.iter().enumerate() {
        let (cname, ri, ro) = code_cycle[idx % code_cycle.len()];
        specs.push(SynthFitqSpec {
            hf_name: hname,
            rows: *rows,
            cols: *cols,
            code_name: cname,
            rot_in: if ri <= *cols && cols.is_multiple_of(ri) { ri } else { 1 },
            rot_out: if ro <= *rows && rows.is_multiple_of(ro) { ro } else { 1 },
        });
    }
    let packed_records = write_synth_fitq_ckpt_with_prefix(&fitq_dir, pfx, &specs, 0xD021_0002);

    let rep = pack_dense_fitq_from_base(&base_path, &fitq_dir, &out_path, false, false, true).unwrap();
    assert_eq!(rep.fitq_tensors, expected_fitq.len());
    assert_eq!(rep.kept_tensors, kept_bytes.len());
    assert!(
        rep.unmatched_records.iter().all(|n| n.starts_with("L0.in.")),
        "unexpected unmatched records: {:?}",
        rep.unmatched_records
    );

    let af = AegonFile::open(&out_path).unwrap();
    let ws = crate::weights::WeightSource::open(&out_path).unwrap();
    for (aname, hname, rows, cols) in &expected_fitq {
        let (e, raw) = af.tensor(aname).unwrap();
        assert_eq!(e.dtype, DType::Fitq, "{aname}");
        assert_eq!(e.ndim, 2, "{aname}");
        assert_eq!(e.flags, 0, "{aname}");
        assert_eq!(&e.shape[..2], &[*rows as u64, *cols as u64], "{aname}");
        assert_eq!(raw, packed_records[hname].as_slice(), "{aname}");
        assert_eq!(ws.fitq_matrix_size_bytes(aname).unwrap(), raw.len());
        let (bytes, hdr) = ws.fitq_matrix_bytes(aname).unwrap();
        assert_eq!(hdr.rows as usize, *rows);
        assert_eq!(hdr.cols as usize, *cols);
        let x: Vec<f32> = (0..*cols).map(|i| ((i as f32) * 0.11).sin()).collect();
        let mut y_mv = vec![0.0f32; *rows];
        matvec_fitq_matrix_f32(bytes, &x, &mut y_mv).unwrap();
        assert!(y_mv.iter().all(|v| v.is_finite()));
    }
    for (kname, kbytes) in &kept_bytes {
        let (e, raw) = af.tensor(kname).unwrap();
        assert_ne!(e.dtype, DType::Fitq, "{kname} must stay intact");
        assert_eq!(raw, kbytes.as_slice(), "{kname} bytes altered");
    }

    let _ = fs::remove_dir_all(&root);
}

fn ref_permute_rows_f32(
    src: &[f32],
    rows: usize,
    cols: usize,
    prefix_rows: usize,
    block_rows: usize,
    perm: &[usize],
) -> Vec<f32> {
    assert_eq!(src.len(), rows * cols);
    assert_eq!(prefix_rows + perm.len() * block_rows, rows);
    let mut dst = src.to_vec();
    let chunk = block_rows * cols;
    for (dst_h, &src_h) in perm.iter().enumerate() {
        let s0 = (prefix_rows + src_h * block_rows) * cols;
        let d0 = (prefix_rows + dst_h * block_rows) * cols;
        dst[d0..d0 + chunk].copy_from_slice(&src[s0..s0 + chunk]);
    }
    dst
}

fn ref_permute_cols_f32(
    src: &[f32],
    rows: usize,
    cols: usize,
    block_cols: usize,
    perm: &[usize],
) -> Vec<f32> {
    assert_eq!(src.len(), rows * cols);
    assert_eq!(perm.len() * block_cols, cols);
    let mut dst = src.to_vec();
    for r in 0..rows {
        let ro = r * cols;
        for (dst_h, &src_h) in perm.iter().enumerate() {
            let s0 = ro + src_h * block_cols;
            let d0 = ro + dst_h * block_cols;
            dst[d0..d0 + block_cols].copy_from_slice(&src[s0..s0 + block_cols]);
        }
    }
    dst
}

fn ref_matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += (w[r * cols + c] as f64) * (x[c] as f64);
        }
        y[r] = acc as f32;
    }
    y
}

fn assert_no_temp_files(dir: &Path) {
    for entry in fs::read_dir(dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(
            !name.ends_with(".tmp"),
            "leftover temp file in {}: {name}",
            dir.display()
        );
    }
}

struct Qwen35FitqFixture {
    root: PathBuf,
    base_path: PathBuf,
    fitq_dir: PathBuf,
    out_path: PathBuf,
    packed_records: BTreeMap<String, Vec<u8>>,
    kept_bytes: BTreeMap<String, Vec<u8>>,
    qkv_dim: usize,
    qk_rows: usize,
    inner: usize,
    v_head_dim: usize,
    hs: usize,
    inter: usize,
}

fn make_qwen35_fitq_fixture(
    tag: &str,
    n_k: usize,
    n_v: usize,
    state_size: usize,
    v_head_dim: usize,
    code_name: &str,
    rot_in_qkv_gate: usize,
    rot_out_qkv: usize,
    rot_out_gate: usize,
    rot_in_ssm_out: usize,
    rot_out_ssm_out: usize,
) -> Qwen35FitqFixture {
    use crate::config::Qwen35Config;
    use crate::format::ArchId;

    let vocab = 32usize;
    let hs = 64usize;
    let inter = 64usize;
    let inner = n_v * v_head_dim;
    let qk_rows = 2 * n_k * state_size;
    let qkv_dim = qk_rows + inner;
    let n_heads = 2usize;
    let n_kv = 2usize;
    let hd = 32usize;
    let cfg = Qwen35Config {
        vocab_size: vocab,
        hidden_size: hs,
        intermediate_size: inter,
        num_hidden_layers: 2,
        full_attention_interval: 2,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: hd,
        rotary_dim: 16,
        mrope_sections: Qwen35Config::default_mrope_sections(16),
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 4,
        ssm_state_size: state_size,
        ssm_num_k_heads: n_k,
        ssm_num_v_heads: n_v,
        ssm_inner_size: inner,
        tie_word_embeddings: true,
        eos_token_ids: vec![1],
        qk_norm: true,
        gated_attention: true,
        attention_scale: Qwen35Config::default_attention_scale(hd),
        moe: None,
        conv_mix: None,
    };

    let root = std::env::temp_dir().join(format!("aegon-fitq-vperm-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let base_path = root.join("base.aegon");
    let fitq_dir = root.join("fitq");
    let out_path = root.join("out.aegon");

    let mut wr = AegonWriter::create(
        &base_path,
        ArchId::QwenDense,
        &cfg.to_json_bytes(),
        b"{}",
    )
    .unwrap();
    let mut kept_bytes = BTreeMap::new();
    let mut put_kept = |wr: &mut AegonWriter, name: &str, dt: DType, sh: &[u64], data: Vec<u8>| {
        wr.add_tensor(name, dt, sh, &data).unwrap();
        kept_bytes.insert(name.to_string(), data);
    };
    put_kept(
        &mut wr,
        "token_embd.weight",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        synth_q4_soa_bytes(vocab, hs, 1),
    );
    put_kept(
        &mut wr,
        "blk.0.ssm_norm.weight",
        DType::F32,
        &[v_head_dim as u64],
        synth_f32_bytes(v_head_dim, 2),
    );

    let pfx = "model.language_model.layers.";
    let mut specs = Vec::new();
    let mut add_lin = |wr: &mut AegonWriter,
                       aname: &str,
                       hname: &'static str,
                       rows: usize,
                       cols: usize,
                       cn: &'static str,
                       ri: usize,
                       ro: usize,
                       seed: u64| {
        wr.add_tensor(
            aname,
            DType::Q4G32,
            &[rows as u64, cols as u64],
            &synth_q4_soa_bytes(rows, cols, seed),
        )
        .unwrap();
        specs.push(SynthFitqSpec {
            hf_name: hname,
            rows,
            cols,
            code_name: cn,
            rot_in: ri,
            rot_out: ro,
        });
    };

    let cn_static: &'static str = match code_name {
        "plain8" => "plain8",
        "fq3" => "fq3",
        other => panic!("unexpected code_name {other}"),
    };
    let q_rows = cfg.attn_q_rows();
    let kv_rows = n_kv * hd;
    let out_cols = n_heads * hd;

    add_lin(&mut wr, "blk.0.attn_qkv.weight", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", qkv_dim, hs, cn_static, rot_in_qkv_gate, rot_out_qkv, 10);
    add_lin(&mut wr, "blk.0.attn_gate.weight", "model.language_model.layers.0.linear_attn.in_proj_z.weight", inner, hs, cn_static, rot_in_qkv_gate, rot_out_gate, 11);
    add_lin(&mut wr, "blk.0.ssm_out.weight", "model.language_model.layers.0.linear_attn.out_proj.weight", hs, inner, cn_static, rot_in_ssm_out, rot_out_ssm_out, 12);
    add_lin(&mut wr, "blk.0.ffn_gate.weight", "model.language_model.layers.0.mlp.gate_proj.weight", inter, hs, cn_static, 32, 32, 13);
    add_lin(&mut wr, "blk.0.ffn_up.weight", "model.language_model.layers.0.mlp.up_proj.weight", inter, hs, cn_static, 32, 32, 14);
    add_lin(&mut wr, "blk.0.ffn_down.weight", "model.language_model.layers.0.mlp.down_proj.weight", hs, inter, cn_static, 32, 32, 15);
    add_lin(&mut wr, "blk.1.attn_q.weight", "model.language_model.layers.1.self_attn.q_proj.weight", q_rows, hs, cn_static, 32, 32, 20);
    add_lin(&mut wr, "blk.1.attn_k.weight", "model.language_model.layers.1.self_attn.k_proj.weight", kv_rows, hs, cn_static, 32, 32, 21);
    add_lin(&mut wr, "blk.1.attn_v.weight", "model.language_model.layers.1.self_attn.v_proj.weight", kv_rows, hs, cn_static, 32, 32, 22);
    add_lin(&mut wr, "blk.1.attn_output.weight", "model.language_model.layers.1.self_attn.o_proj.weight", hs, out_cols, cn_static, 32, 32, 23);
    add_lin(&mut wr, "blk.1.ffn_gate.weight", "model.language_model.layers.1.mlp.gate_proj.weight", inter, hs, cn_static, 32, 32, 24);
    add_lin(&mut wr, "blk.1.ffn_up.weight", "model.language_model.layers.1.mlp.up_proj.weight", inter, hs, cn_static, 32, 32, 25);
    add_lin(&mut wr, "blk.1.ffn_down.weight", "model.language_model.layers.1.mlp.down_proj.weight", hs, inter, cn_static, 32, 32, 26);
    wr.finish().unwrap();

    let packed_records = write_synth_fitq_ckpt_with_prefix(&fitq_dir, pfx, &specs, 0xF170_55AA);
    Qwen35FitqFixture {
        root,
        base_path,
        fitq_dir,
        out_path,
        packed_records,
        kept_bytes,
        qkv_dim,
        qk_rows,
        inner,
        v_head_dim,
        hs,
        inter,
    }
}

#[test]
fn test_ssm_v_head_perm_and_plan_selection() {
    use crate::config::{ConvMixConfig, DenseLayerKind, Qwen35Config, Qwen4MoeConfig};
    use crate::format::ArchId;

    assert_eq!(ssm_v_head_perm(1, 1).unwrap(), None);
    assert_eq!(ssm_v_head_perm(2, 2).unwrap(), None);
    assert_eq!(ssm_v_head_perm(16, 16).unwrap(), None);
    assert_eq!(ssm_v_head_perm(2, 4).unwrap(), Some(vec![0, 2, 1, 3]));
    assert_eq!(ssm_v_head_perm(2, 6).unwrap(), Some(vec![0, 3, 1, 4, 2, 5]));
    let mut exp_16_32 = Vec::with_capacity(32);
    for sub in 0..2 {
        for k in 0..16 {
            exp_16_32.push(k * 2 + sub);
        }
    }
    assert_eq!(ssm_v_head_perm(16, 32).unwrap(), Some(exp_16_32));
    assert!(ssm_v_head_perm(0, 4).is_err());
    assert!(ssm_v_head_perm(4, 0).is_err());
    assert!(ssm_v_head_perm(0, 0).is_err());
    assert!(ssm_v_head_perm(3, 5).is_err());
    assert!(ssm_v_head_perm(4, 2).is_err());

    let conv_only = Qwen35Config {
        vocab_size: 32,
        hidden_size: 64,
        intermediate_size: 64,
        num_hidden_layers: 2,
        full_attention_interval: 1,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 32,
        rotary_dim: 16,
        mrope_sections: Qwen35Config::default_mrope_sections(16),
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_num_k_heads: 0,
        ssm_num_v_heads: 0,
        ssm_inner_size: 0,
        tie_word_embeddings: true,
        eos_token_ids: vec![1],
        qk_norm: true,
        gated_attention: false,
        attention_scale: Qwen35Config::default_attention_scale(32),
        moe: None,
        conv_mix: Some(ConvMixConfig {
            layer_kinds: vec![DenseLayerKind::ShortConv, DenseLayerKind::FullAttn],
            conv_kernel: 3,
            sandwich_norm: false,
            head_gate: false,
            sliding_window: 0,
            sliding_rope_theta: 10000.0,
        }),
    };
    assert!(
        DeltaNetVPermPlan::from_base(ArchId::QwenDense, &conv_only.to_json_bytes())
            .unwrap()
            .is_none()
    );

    let q4_cfg = Qwen4MoeConfig {
        vocab_size: 32,
        hidden_size: 64,
        num_hidden_layers: 2,
        hc_count: 2,
        hc_lowrank: 16,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 32,
        rotary_dim: 16,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        recurrent_layers: vec![true, false],
        indexer_n_heads: 2,
        indexer_head_dim: 16,
        indexer_budget: 64,
        indexer_compress_ratio: 4,
        ssm_conv_kernel: 4,
        ssm_state_size: 16,
        ssm_num_k_heads: 2,
        ssm_num_v_heads: 4,
        ssm_inner_size: 128,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: 32,
        shared_expert_intermediate_size: 32,
        ple_layers: vec![],
        ple_ngram_size: 3,
        ple_heads_per_ngram: 4,
        ple_head_dim: 16,
        ple_conv_kernel: 4,
        ple_eos_token_id: 1,
        ple_layer_multipliers: vec![],
        ple_head_offsets: vec![],
        ple_head_vocab_sizes: vec![],
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
    };
    let plan = DeltaNetVPermPlan::from_base(ArchId::QwenMoE, &q4_cfg.to_json_bytes())
        .unwrap()
        .expect("qwen4_moe recurrent plan");
    assert_eq!(plan.qk_rows, 64);
    assert_eq!(plan.v_head_dim, 32);
    assert_eq!(plan.perm, vec![0, 2, 1, 3]);
    assert!(plan.perm_for_tensor("blk.0.attn_qkv.weight").is_none());
    assert!(plan.perm_for_tensor("blk.0.attn_gate.weight").is_none());
    assert!(matches!(
        plan.perm_for_tensor("blk.0.ssm_out.weight"),
        Some(MatrixPerm::Cols { block_cols: 32, .. })
    ));
    assert!(plan.perm_for_tensor("blk.1.ssm_out.weight").is_none());
    assert!(plan.perm_for_tensor("blk.0.ffn_gate.weight").is_none());
    assert!(
        DeltaNetVPermPlan::from_base(ArchId::Gemma4Text, &q4_cfg.to_json_bytes())
            .unwrap()
            .is_none()
    );
    assert!(
        DeltaNetVPermPlan::from_base(ArchId::GqaDense, &q4_cfg.to_json_bytes())
            .unwrap()
            .is_none()
    );
    assert!(
        DeltaNetVPermPlan::from_base(ArchId::Dory2, &q4_cfg.to_json_bytes())
            .unwrap()
            .is_none()
    );
}

#[test]
fn test_pack_dense_fitq_qwen35_identity_noop() {
    let fx = make_qwen35_fitq_fixture("id", 2, 2, 16, 32, "fq3", 32, 32, 32, 32, 32);
    let rep =
        pack_dense_fitq_from_base(&fx.base_path, &fx.fitq_dir, &fx.out_path, false, false, true)
            .unwrap();
    assert_eq!(rep.fitq_tensors, 13);
    assert_eq!(rep.kept_tensors, fx.kept_bytes.len());

    let af = AegonFile::open(&fx.out_path).unwrap();
    for (aname, hname) in [
        ("blk.0.attn_qkv.weight", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
        ("blk.0.attn_gate.weight", "model.language_model.layers.0.linear_attn.in_proj_z.weight"),
        ("blk.0.ssm_out.weight", "model.language_model.layers.0.linear_attn.out_proj.weight"),
    ] {
        let (e, raw) = af.tensor(aname).unwrap();
        assert_eq!(e.dtype, DType::Fitq);
        assert_eq!(raw, fx.packed_records[hname].as_slice(), "{aname} should be byte-identical");
        let rows = e.shape[0] as usize;
        let cols = e.shape[1] as usize;
        let w_ref = dequantize_fitq_matrix_f32(&fx.packed_records[hname]).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.19).sin()).collect();
        let y_ref = ref_matvec_f32(&w_ref, rows, cols, &x);
        let mut y_got = vec![0.0f32; rows];
        matvec_fitq_matrix_f32(raw, &x, &mut y_got).unwrap();
        assert!(max_abs_diff(&y_got, &y_ref) <= 1e-5, "{aname} matvec mismatch");
    }
    let _ = fs::remove_dir_all(&fx.root);
}

fn invert_perm(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; perm.len()];
    for (dst, &src) in perm.iter().enumerate() {
        inv[src] = dst;
    }
    inv
}

#[test]
fn test_pack_dense_fitq_qwen35_vperm_packed_and_plain8() {
    for (tag, n_k, n_v, code_name, v_head_dim, rot) in [
        ("fq3_32", 2usize, 4usize, "fq3", 32usize, 32usize),
        ("fq3_16", 2, 4, "fq3", 16, 16),
        ("plain8_32", 2, 4, "plain8", 32, 32),
        ("fq3_noninv_64_r32", 2, 6, "fq3", 64, 32),
        ("plain8_noninv_32_r16", 2, 6, "plain8", 32, 16),
    ] {
        let fx = make_qwen35_fitq_fixture(
            tag, n_k, n_v, 16, v_head_dim, code_name, rot, rot, rot, rot, rot,
        );
        let perm = ssm_v_head_perm(n_k, n_v).unwrap().unwrap();
        let inv_perm = invert_perm(&perm);
        let non_involution = perm != inv_perm;
        if n_v == 6 {
            assert_eq!(perm, vec![0, 3, 1, 4, 2, 5]);
            assert!(non_involution);
        }
        let rep = pack_dense_fitq_from_base(
            &fx.base_path,
            &fx.fitq_dir,
            &fx.out_path,
            false,
            false,
            true,
        )
        .unwrap();
        assert_eq!(rep.fitq_tensors, 13, "{tag}");
        assert_eq!(rep.kept_tensors, fx.kept_bytes.len(), "{tag}");

        let af = AegonFile::open(&fx.out_path).unwrap();

        let qkv_h = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
        let gate_h = "model.language_model.layers.0.linear_attn.in_proj_z.weight";
        let out_h = "model.language_model.layers.0.linear_attn.out_proj.weight";

        let (_, qkv_raw) = af.tensor("blk.0.attn_qkv.weight").unwrap();
        let w_qkv_unperm = dequantize_fitq_matrix_f32(&fx.packed_records[qkv_h]).unwrap();
        let w_qkv_ref = ref_permute_rows_f32(
            &w_qkv_unperm,
            fx.qkv_dim,
            fx.hs,
            fx.qk_rows,
            fx.v_head_dim,
            &perm,
        );
        let w_qkv_got = dequantize_fitq_matrix_f32(qkv_raw).unwrap();
        assert!(
            max_abs_diff(&w_qkv_got, &w_qkv_ref) <= 1e-5,
            "{tag} attn_qkv dequant mismatch"
        );
        if non_involution {
            let w_qkv_inv = ref_permute_rows_f32(
                &w_qkv_unperm,
                fx.qkv_dim,
                fx.hs,
                fx.qk_rows,
                fx.v_head_dim,
                &inv_perm,
            );
            assert!(
                max_abs_diff(&w_qkv_got, &w_qkv_inv) > 1e-3,
                "{tag} attn_qkv matched inverse permutation"
            );
        }
        let x_hs: Vec<f32> = (0..fx.hs).map(|i| ((i as f32) * 0.17).cos()).collect();
        let mut y_qkv = vec![0.0f32; fx.qkv_dim];
        matvec_fitq_matrix_f32(qkv_raw, &x_hs, &mut y_qkv).unwrap();
        assert!(
            max_abs_diff(&y_qkv, &ref_matvec_f32(&w_qkv_ref, fx.qkv_dim, fx.hs, &x_hs)) <= 1e-5,
            "{tag} attn_qkv matvec mismatch"
        );
        assert_eq!(
            &w_qkv_got[..fx.qk_rows * fx.hs],
            &w_qkv_unperm[..fx.qk_rows * fx.hs],
            "{tag} attn_qkv QK prefix must stay untouched"
        );

        let (_, gate_raw) = af.tensor("blk.0.attn_gate.weight").unwrap();
        let w_gate_unperm = dequantize_fitq_matrix_f32(&fx.packed_records[gate_h]).unwrap();
        let w_gate_ref =
            ref_permute_rows_f32(&w_gate_unperm, fx.inner, fx.hs, 0, fx.v_head_dim, &perm);
        let w_gate_got = dequantize_fitq_matrix_f32(gate_raw).unwrap();
        assert!(
            max_abs_diff(&w_gate_got, &w_gate_ref) <= 1e-5,
            "{tag} attn_gate dequant mismatch"
        );
        if non_involution {
            let w_gate_inv =
                ref_permute_rows_f32(&w_gate_unperm, fx.inner, fx.hs, 0, fx.v_head_dim, &inv_perm);
            assert!(
                max_abs_diff(&w_gate_got, &w_gate_inv) > 1e-3,
                "{tag} attn_gate matched inverse permutation"
            );
        }
        let mut y_gate = vec![0.0f32; fx.inner];
        matvec_fitq_matrix_f32(gate_raw, &x_hs, &mut y_gate).unwrap();
        assert!(
            max_abs_diff(&y_gate, &ref_matvec_f32(&w_gate_ref, fx.inner, fx.hs, &x_hs)) <= 1e-5,
            "{tag} attn_gate matvec mismatch"
        );

        let (_, out_raw) = af.tensor("blk.0.ssm_out.weight").unwrap();
        let w_out_unperm = dequantize_fitq_matrix_f32(&fx.packed_records[out_h]).unwrap();
        let w_out_ref =
            ref_permute_cols_f32(&w_out_unperm, fx.hs, fx.inner, fx.v_head_dim, &perm);
        let w_out_got = dequantize_fitq_matrix_f32(out_raw).unwrap();
        assert!(
            max_abs_diff(&w_out_got, &w_out_ref) <= 1e-5,
            "{tag} ssm_out dequant mismatch"
        );
        if non_involution {
            let w_out_inv =
                ref_permute_cols_f32(&w_out_unperm, fx.hs, fx.inner, fx.v_head_dim, &inv_perm);
            assert!(
                max_abs_diff(&w_out_got, &w_out_inv) > 1e-3,
                "{tag} ssm_out matched inverse permutation"
            );
        }
        let x_in: Vec<f32> = (0..fx.inner).map(|i| ((i as f32) * 0.23).sin()).collect();
        let mut y_out = vec![0.0f32; fx.hs];
        matvec_fitq_matrix_f32(out_raw, &x_in, &mut y_out).unwrap();
        assert!(
            max_abs_diff(&y_out, &ref_matvec_f32(&w_out_ref, fx.hs, fx.inner, &x_in)) <= 1e-5,
            "{tag} ssm_out matvec mismatch"
        );

        assert_ne!(qkv_raw, fx.packed_records[qkv_h].as_slice());
        assert_ne!(gate_raw, fx.packed_records[gate_h].as_slice());
        assert_ne!(out_raw, fx.packed_records[out_h].as_slice());

        for (aname, hname) in [
            ("blk.0.ffn_gate.weight", "model.language_model.layers.0.mlp.gate_proj.weight"),
            ("blk.0.ffn_up.weight", "model.language_model.layers.0.mlp.up_proj.weight"),
            ("blk.0.ffn_down.weight", "model.language_model.layers.0.mlp.down_proj.weight"),
            ("blk.1.attn_q.weight", "model.language_model.layers.1.self_attn.q_proj.weight"),
            ("blk.1.attn_k.weight", "model.language_model.layers.1.self_attn.k_proj.weight"),
            ("blk.1.attn_v.weight", "model.language_model.layers.1.self_attn.v_proj.weight"),
            ("blk.1.attn_output.weight", "model.language_model.layers.1.self_attn.o_proj.weight"),
            ("blk.1.ffn_gate.weight", "model.language_model.layers.1.mlp.gate_proj.weight"),
            ("blk.1.ffn_up.weight", "model.language_model.layers.1.mlp.up_proj.weight"),
            ("blk.1.ffn_down.weight", "model.language_model.layers.1.mlp.down_proj.weight"),
        ] {
            let (_, raw) = af.tensor(aname).unwrap();
            assert_eq!(
                raw,
                fx.packed_records[hname].as_slice(),
                "{tag} {aname} must not be permuted"
            );
        }
        assert_eq!(fx.inter, 64);
        for (kname, kbytes) in &fx.kept_bytes {
            let (_, raw) = af.tensor(kname).unwrap();
            assert_eq!(raw, kbytes.as_slice(), "{tag} {kname} bytes altered");
        }
        let _ = fs::remove_dir_all(&fx.root);
    }
}

#[test]
fn test_pack_dense_fitq_qwen35_vperm_matches_hf_safetensors_source() {
    use crate::weights::HfSafetensorsSource;

    let n_k = 2usize;
    let n_v = 6usize;
    let state_size = 16usize;
    let v_head_dim = 32usize;
    let vocab = 258usize;
    let hs = 64usize;
    let inter = 64usize;
    let n_heads = 2usize;
    let n_kv = 2usize;
    let hd = 32usize;
    let inner = n_v * v_head_dim;
    let qk_rows = 2 * n_k * state_size;
    let qkv_dim = qk_rows + inner;

    let fx = make_qwen35_fitq_fixture(
        "hf_xcheck",
        n_k,
        n_v,
        state_size,
        v_head_dim,
        "plain8",
        1,
        1,
        1,
        1,
        1,
    );
    let qkv_h = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
    let gate_h = "model.language_model.layers.0.linear_attn.in_proj_z.weight";
    let out_h = "model.language_model.layers.0.linear_attn.out_proj.weight";

    let qkv_f32 = dequantize_fitq_matrix_f32(&fx.packed_records[qkv_h]).unwrap();
    let gate_f32 = dequantize_fitq_matrix_f32(&fx.packed_records[gate_h]).unwrap();
    let out_f32 = dequantize_fitq_matrix_f32(&fx.packed_records[out_h]).unwrap();

    let to_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let hf_dir = fx.root.join("hf");
    fs::create_dir_all(&hf_dir).unwrap();
    write_byte_tokenizer_json(&hf_dir.join("tokenizer.json"));
    let cfg_json = format!(
        r#"{{
            "model_type": "qwen3_5_text",
            "vocab_size": {vocab},
            "hidden_size": {hs},
            "intermediate_size": {inter},
            "num_hidden_layers": 2,
            "full_attention_interval": 2,
            "num_attention_heads": {n_heads},
            "num_key_value_heads": {n_kv},
            "head_dim": {hd},
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": {state_size},
            "linear_num_key_heads": {n_k},
            "linear_num_value_heads": {n_v},
            "linear_value_head_dim": {v_head_dim},
            "tie_word_embeddings": true
        }}"#
    );
    fs::write(hf_dir.join("config.json"), cfg_json).unwrap();

    let emb_b = to_bytes(&vec![0.0f32; vocab * hs]);
    let norm_hs_b = to_bytes(&vec![0.0f32; hs]);
    let norm_hd_b = to_bytes(&vec![0.0f32; hd]);
    let norm_vhd_b = to_bytes(&vec![0.0f32; v_head_dim]);
    let qkv_b = to_bytes(&qkv_f32);
    let gate_b = to_bytes(&gate_f32);
    let out_b = to_bytes(&out_f32);
    let ab_b = to_bytes(&vec![0.0f32; n_v * hs]);
    let conv_b = to_bytes(&vec![0.0f32; qkv_dim * 4]);
    let v_b = to_bytes(&vec![0.0f32; n_v]);
    let mlp_gu_b = to_bytes(&vec![0.0f32; inter * hs]);
    let mlp_d_b = to_bytes(&vec![0.0f32; hs * inter]);
    let q_b = to_bytes(&vec![0.0f32; n_heads * hd * 2 * hs]);
    let kv_b = to_bytes(&vec![0.0f32; n_kv * hd * hs]);
    let o_b = to_bytes(&vec![0.0f32; hs * n_heads * hd]);

    let s_vocab = [vocab as u64, hs as u64];
    let s_hs = [hs as u64];
    let s_hd = [hd as u64];
    let s_vhd = [v_head_dim as u64];
    let s_qkv = [qkv_dim as u64, hs as u64];
    let s_gate = [inner as u64, hs as u64];
    let s_out = [hs as u64, inner as u64];
    let s_ab = [n_v as u64, hs as u64];
    let s_conv = [qkv_dim as u64, 1, 4];
    let s_nv = [n_v as u64];
    let s_mlp_gu = [inter as u64, hs as u64];
    let s_mlp_d = [hs as u64, inter as u64];
    let s_q = [(n_heads * hd * 2) as u64, hs as u64];
    let s_kv = [(n_kv * hd) as u64, hs as u64];
    let s_o = [hs as u64, (n_heads * hd) as u64];

    let entries: Vec<(&str, &str, &[u64], &[u8])> = vec![
        ("model.language_model.embed_tokens.weight", "F32", &s_vocab, &emb_b),
        ("model.language_model.norm.weight", "F32", &s_hs, &norm_hs_b),
        ("model.language_model.layers.0.input_layernorm.weight", "F32", &s_hs, &norm_hs_b),
        ("model.language_model.layers.0.post_attention_layernorm.weight", "F32", &s_hs, &norm_hs_b),
        (qkv_h, "F32", &s_qkv, &qkv_b),
        (gate_h, "F32", &s_gate, &gate_b),
        (out_h, "F32", &s_out, &out_b),
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight", "F32", &s_ab, &ab_b),
        ("model.language_model.layers.0.linear_attn.in_proj_b.weight", "F32", &s_ab, &ab_b),
        ("model.language_model.layers.0.linear_attn.conv1d.weight", "F32", &s_conv, &conv_b),
        ("model.language_model.layers.0.linear_attn.A_log", "F32", &s_nv, &v_b),
        ("model.language_model.layers.0.linear_attn.dt_bias", "F32", &s_nv, &v_b),
        ("model.language_model.layers.0.linear_attn.norm.weight", "F32", &s_vhd, &norm_vhd_b),
        ("model.language_model.layers.0.mlp.gate_proj.weight", "F32", &s_mlp_gu, &mlp_gu_b),
        ("model.language_model.layers.0.mlp.up_proj.weight", "F32", &s_mlp_gu, &mlp_gu_b),
        ("model.language_model.layers.0.mlp.down_proj.weight", "F32", &s_mlp_d, &mlp_d_b),
        ("model.language_model.layers.1.input_layernorm.weight", "F32", &s_hs, &norm_hs_b),
        ("model.language_model.layers.1.post_attention_layernorm.weight", "F32", &s_hs, &norm_hs_b),
        ("model.language_model.layers.1.self_attn.q_proj.weight", "F32", &s_q, &q_b),
        ("model.language_model.layers.1.self_attn.k_proj.weight", "F32", &s_kv, &kv_b),
        ("model.language_model.layers.1.self_attn.v_proj.weight", "F32", &s_kv, &kv_b),
        ("model.language_model.layers.1.self_attn.o_proj.weight", "F32", &s_o, &o_b),
        ("model.language_model.layers.1.self_attn.q_norm.weight", "F32", &s_hd, &norm_hd_b),
        ("model.language_model.layers.1.self_attn.k_norm.weight", "F32", &s_hd, &norm_hd_b),
        ("model.language_model.layers.1.mlp.gate_proj.weight", "F32", &s_mlp_gu, &mlp_gu_b),
        ("model.language_model.layers.1.mlp.up_proj.weight", "F32", &s_mlp_gu, &mlp_gu_b),
        ("model.language_model.layers.1.mlp.down_proj.weight", "F32", &s_mlp_d, &mlp_d_b),
    ];
    let (st_bytes, _) = make_st_shard_bytes(&entries);
    fs::write(hf_dir.join("model.safetensors"), st_bytes).unwrap();

    let hf = HfSafetensorsSource::open(&hf_dir).unwrap();
    let rep =
        pack_dense_fitq_from_base(&fx.base_path, &fx.fitq_dir, &fx.out_path, false, false, true)
            .unwrap();
    assert_eq!(rep.fitq_tensors, 13);

    let af = AegonFile::open(&fx.out_path).unwrap();
    let inv_perm = invert_perm(&[0, 3, 1, 4, 2, 5]);
    for (aname, unperm, is_rows, prefix, rows, cols) in [
        ("blk.0.attn_qkv.weight", &qkv_f32, true, qk_rows, qkv_dim, hs),
        ("blk.0.attn_gate.weight", &gate_f32, true, 0, inner, hs),
        ("blk.0.ssm_out.weight", &out_f32, false, 0, hs, inner),
    ] {
        let hf_w = hf.read_f32_vec(aname).unwrap();
        let (_, fitq_raw) = af.tensor(aname).unwrap();
        let fitq_w = dequantize_fitq_matrix_f32(fitq_raw).unwrap();
        assert!(
            max_abs_diff(&fitq_w, &hf_w) <= 1e-5,
            "{aname}: FITQ permutation disagrees with HfSafetensorsSource"
        );
        let inv_w = if is_rows {
            ref_permute_rows_f32(unperm, rows, cols, prefix, v_head_dim, &inv_perm)
        } else {
            ref_permute_cols_f32(unperm, rows, cols, v_head_dim, &inv_perm)
        };
        assert!(
            max_abs_diff(&fitq_w, &inv_w) > 1e-3,
            "{aname}: failed to distinguish forward perm from inverse"
        );
    }

    let _ = fs::remove_dir_all(&fx.root);
}

#[test]
fn test_pack_dense_fitq_qwen35_vperm_rejects_bad_alignments() {
    let cases: [(&str, usize, usize, usize, usize, usize, usize, usize, &str); 5] = [
        ("qkv_rot_out", 16, 32, 32, 64, 32, 32, 32, "not aligned to rot_out=64"),
        ("gate_rot_out", 16, 32, 32, 32, 64, 32, 32, "not aligned to rot_out=64"),
        ("out_rot_in", 16, 32, 32, 32, 32, 64, 32, "not aligned to rot_in=64"),
        ("qk_prefix_rot_out", 8, 40, 32, 64, 32, 32, 32, "prefix=32 block=40 not aligned to rot_out=64"),
        ("packed_dim_24", 16, 24, 8, 8, 8, 8, 8, "not aligned to 16"),
    ];
    for (tag, state_size, v_head_dim, ri_qg, ro_qkv, ro_gate, ri_out, ro_out, want) in cases {
        let fx = make_qwen35_fitq_fixture(
            tag, 2, 4, state_size, v_head_dim, "fq3", ri_qg, ro_qkv, ro_gate, ri_out, ro_out,
        );
        let err = pack_dense_fitq_from_base(
            &fx.base_path,
            &fx.fitq_dir,
            &fx.out_path,
            false,
            false,
            true,
        )
        .err()
        .unwrap_or_else(|| panic!("{tag}: expected alignment error"));
        assert!(err.contains(want), "{tag}: got error '{err}', expected '{want}'");
        assert!(!fx.out_path.exists(), "{tag}: out_path must not exist on failure");
        assert_no_temp_files(&fx.root);
        let _ = fs::remove_dir_all(&fx.root);
    }

    let fx_col = make_qwen35_fitq_fixture("col_packed_24", 2, 4, 16, 24, "fq3", 8, 8, 8, 8, 8);
    let col_only_dir = fx_col.root.join("fitq_col_only");
    write_synth_fitq_ckpt_with_prefix(
        &col_only_dir,
        "model.language_model.layers.",
        &[SynthFitqSpec {
            hf_name: "model.language_model.layers.0.linear_attn.out_proj.weight",
            rows: fx_col.hs,
            cols: fx_col.inner,
            code_name: "fq3",
            rot_in: 8,
            rot_out: 8,
        }],
        0xC012_4001,
    );
    let err = pack_dense_fitq_from_base(
        &fx_col.base_path,
        &col_only_dir,
        &fx_col.out_path,
        false,
        false,
        true,
    )
    .expect_err("col_packed_24: expected alignment error");
    assert!(
        err.contains("packed col permutation block=24 not aligned to 16"),
        "col_packed_24: got error '{err}'"
    );
    assert!(!fx_col.out_path.exists());
    assert_no_temp_files(&fx_col.root);
    let _ = fs::remove_dir_all(&fx_col.root);
}

#[test]
fn test_format_expert_tensor_name_forms() {
    let mk = |layers: &str, experts: &str| FitqNames {
        embedding: String::new(),
        experts: experts.to_string(),
        head: String::new(),
        layers: layers.to_string(),
    };
    assert_eq!(
        format_expert_tensor_name(&mk("model.layers.", "mlp.experts"), 0, 1, "gate_up"),
        "model.layers.0.mlp.experts.1.gate_up"
    );
    assert_eq!(
        format_expert_tensor_name(&mk("model.layers.", "{l}.mlp.experts."), 0, 1, "gate_up"),
        "model.layers.0.mlp.experts.1.gate_up"
    );
    assert_eq!(
        format_expert_tensor_name(&mk("model.layers.", ".{l}.mlp.experts."), 2, 5, "down"),
        "model.layers.2.mlp.experts.5.down"
    );
    assert_eq!(
        format_expert_tensor_name(
            &mk("model.layers.", "model.layers.{l}.mlp.experts."),
            0,
            1,
            "gate_up"
        ),
        "model.layers.0.mlp.experts.1.gate_up"
    );
    assert_eq!(
        format_expert_tensor_name(
            &mk(
                "model.language_model.layers.",
                "model.language_model.layers.{l}.mlp.experts."
            ),
            3,
            7,
            "down"
        ),
        "model.language_model.layers.3.mlp.experts.7.down"
    );
    assert_eq!(
        format_expert_tensor_name(
            &mk("model.layers.", "model.layers_alt.{l}.mlp.experts."),
            1,
            2,
            "gate_up"
        ),
        "model.layers.model.layers_alt.1.mlp.experts.2.gate_up"
    );
}
