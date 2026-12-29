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
