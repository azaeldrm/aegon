use super::*;
use aegon_core::fitq::{
    FITQ_PLAIN8_CODE_ID, FitqCheckpoint, FitqMatrixPackInput, FitqRecordKind, apply_rht_in_f32,
    decode_packed_rotated_f32, decode_plain8_rotated_f32, decode_signs, fitq_code_by_name,
    fitq_matrix_payload_words, interleave_streams_hvx, pack_fitq_expert_record_from_parts,
    unrotate_weight_f64_to_f32,
};
use aegon_core::format::{
    AegonFile, AegonWriter, ArchId, DType, EXPERT_ALIGN, TENSOR_FLAG_EXPERT_ALIGN_4K, align_up,
    encode_fitq_layer_dir,
};
use aegon_core::quant::{
    dequantize_row_packed_q4_g32, dequantize_row_q4_g32, q4_g32_scales_offset, q4_row_stride_bytes,
    quantize_matrix_q3_g32, quantize_matrix_q4_g32, quantize_row_packed_q4_g32,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn find_vectors_e2e_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("AEGON_FITQ_VECTORS_V2") {
        let pb = PathBuf::from(p).join("e2e_256x512");
        if pb.is_dir() {
            return Some(pb);
        }
    }
    for anc in Path::new(env!("CARGO_MANIFEST_DIR")).ancestors() {
        let cand = anc.join(".local/missions/qwen4-fitq2-eval/fitq/vectors_v2/e2e_256x512");
        if cand.is_dir() {
            return Some(cand);
        }
    }
    None
}

fn gen_u32(n: usize, seed: u64) -> Vec<u32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 32) as u32
        })
        .collect()
}

fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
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

fn gen_signs_words(n: usize, seed: u64) -> Vec<u32> {
    let mut w = gen_u32(n.div_ceil(32), seed);
    let rem = n & 31;
    if rem != 0 {
        let last = w.len() - 1;
        w[last] &= (1u32 << rem) - 1;
    }
    w
}

fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn rel_l2_err(got: &[f32], exp: &[f32]) -> f32 {
    assert_eq!(got.len(), exp.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &b) in got.iter().zip(exp.iter()) {
        let d = (a as f64) - (b as f64);
        num += d * d;
        den += (b as f64) * (b as f64);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

fn upload_bytes(vk: &VkContext, bytes: &[u8]) -> VkBuf {
    let buf = vk.alloc_buffer(bytes.len().max(256), true).unwrap();
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf.mapped, bytes.len());
    }
    buf
}

fn upload_u32(vk: &VkContext, words: &[u32]) -> VkBuf {
    upload_bytes(vk, &words_to_le_bytes(words))
}

fn upload_f32(vk: &VkContext, vals: &[f32]) -> VkBuf {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(vk, &bytes)
}

fn read_f32_buf(_vk: &VkContext, buf: &VkBuf, len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    unsafe {
        ptr::copy_nonoverlapping(buf.mapped as *const f32, out.as_mut_ptr(), len);
    }
    out
}

fn run_vk_fitq_matvec_with_rot(
    vk: &VkContext,
    code_id: u32,
    n: usize,
    k: usize,
    streams_u32: &[u32],
    s_row: &[f32],
    unit: f32,
    rot_in: usize,
    in_signs: &[u32],
    rot_out: usize,
    out_signs: &[u32],
    x_batch: &[f32],
    batch: usize,
) -> Vec<f32> {
    let mut slab_words = Vec::new();
    let streams_off = slab_words.len() as u32;
    slab_words.extend_from_slice(streams_u32);
    let srow_off = slab_words.len() as u32;
    for &s in s_row {
        slab_words.push(s.to_bits());
    }
    let in_signs_off = slab_words.len() as u32;
    if rot_in > 1 {
        slab_words.extend_from_slice(in_signs);
    } else {
        slab_words.push(0);
    }
    let out_signs_off = slab_words.len() as u32;
    if rot_out > 1 {
        slab_words.extend_from_slice(out_signs);
    } else {
        slab_words.push(0);
    }

    let eslab = upload_u32(vk, &slab_words);
    let x_buf = upload_f32(vk, x_batch);
    let x_rot_buf = upload_f32(vk, &vec![0.0f32; batch * k]);
    let y_buf = upload_f32(vk, &vec![0.0f32; batch * n]);
    let idx_buf = upload_u32(vk, &[0u32; 4]);

    vk.begin_batch().unwrap();
    let x_src = if rot_in > 1 {
        let nb = (batch * (k / rot_in)) as u32;
        vk.dispatch(
            &vk.p_fitq_fwht,
            &[&x_buf, &x_rot_buf, &eslab, &idx_buf],
            &FitqFwhtPush {
                total_blocks: nb,
                block_size: rot_in as u32,
                vec_len: k as u32,
                x_f32_off: 0,
                y_f32_off: 0,
                signs_word_off: in_signs_off,
                idx_off: 0xFFFF_FFFF,
                mode: 1,
                batch: batch as u32,
            },
            nb,
            1,
            1,
        )
        .unwrap();
        vk.barrier();
        &x_rot_buf
    } else {
        &x_buf
    };
    vk.dispatch(
        &vk.p_fitq_gemm,
        &[&eslab, x_src, &y_buf],
        &FitqGemmPush {
            rows: n as u32,
            cols: k as u32,
            streams_word_off: streams_off,
            srow_word_off: srow_off,
            code_id,
            unit_bits: unit.to_bits(),
            x_f32_off: 0,
            y_f32_off: 0,
            batch: batch as u32,
            y_row_stride: n as u32,
            x_row_stride: k as u32,
        },
        (n as u32).div_ceil(16),
        batch as u32,
        1,
    )
    .unwrap();
    if rot_out > 1 {
        vk.barrier();
        let nb = (batch * (n / rot_out)) as u32;
        vk.dispatch(
            &vk.p_fitq_fwht,
            &[&y_buf, &y_buf, &eslab, &idx_buf],
            &FitqFwhtPush {
                total_blocks: nb,
                block_size: rot_out as u32,
                vec_len: n as u32,
                x_f32_off: 0,
                y_f32_off: 0,
                signs_word_off: out_signs_off,
                idx_off: 0xFFFF_FFFF,
                mode: 2,
                batch: batch as u32,
            },
            nb,
            1,
            1,
        )
        .unwrap();
    }
    vk.submit_and_wait().unwrap();
    let out = read_f32_buf(vk, &y_buf, batch * n);
    vk.free_buffer(eslab);
    vk.free_buffer(x_buf);
    vk.free_buffer(x_rot_buf);
    vk.free_buffer(y_buf);
    vk.free_buffer(idx_buf);
    out
}

#[test]
fn fitq_vk_fwht_all_widths_and_gather_parity() {
    let vk = VkContext::new().expect("create VkContext");
    eprintln!("fitq_vk_fwht test device: {}", vk.device_name);
    for exp in 1..=11 {
        let block = 1usize << exp;
        let vec_len = 2048usize;
        let batch = 3usize;
        let x = gen_f32(batch * vec_len, 100 + exp as u64, 1.5);
        let sw = gen_signs_words(vec_len, 200 + exp as u64);
        let neg = decode_signs(&sw, vec_len, block).unwrap();
        let idx = [2u32, 0, 1];
        let x_buf = upload_f32(&vk, &x);
        let y_buf = upload_f32(&vk, &vec![0.0f32; batch * vec_len]);
        let s_buf = upload_u32(&vk, &sw);
        let i_buf = upload_u32(&vk, &idx);

        vk.begin_batch().unwrap();
        let nb = (batch * (vec_len / block)) as u32;
        vk.dispatch(
            &vk.p_fitq_fwht,
            &[&x_buf, &y_buf, &s_buf, &i_buf],
            &FitqFwhtPush {
                total_blocks: nb,
                block_size: block as u32,
                vec_len: vec_len as u32,
                x_f32_off: 0,
                y_f32_off: 0,
                signs_word_off: 0,
                idx_off: 0,
                mode: 1,
                batch: batch as u32,
            },
            nb,
            1,
            1,
        )
        .unwrap();
        vk.submit_and_wait().unwrap();
        let got_in = read_f32_buf(&vk, &y_buf, batch * vec_len);
        let mut exp_in = Vec::with_capacity(batch * vec_len);
        for &src_t in &idx {
            let st = src_t as usize;
            let r = apply_rht_in_f32(&x[st * vec_len..(st + 1) * vec_len], Some(&neg), block)
                .unwrap();
            exp_in.extend_from_slice(&r);
        }
        let err_in = rel_l2_err(&got_in, &exp_in);
        assert!(
            err_in <= 1e-5,
            "vk_fitq_fwht mode=1 block={block} rel_err={err_in}"
        );

        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_fitq_fwht,
            &[&y_buf, &y_buf, &s_buf, &i_buf],
            &FitqFwhtPush {
                total_blocks: nb,
                block_size: block as u32,
                vec_len: vec_len as u32,
                x_f32_off: 0,
                y_f32_off: 0,
                signs_word_off: 0,
                idx_off: 0xFFFF_FFFF,
                mode: 2,
                batch: batch as u32,
            },
            nb,
            1,
            1,
        )
        .unwrap();
        vk.submit_and_wait().unwrap();
        let got_rt = read_f32_buf(&vk, &y_buf, batch * vec_len);
        let mut exp_rt = Vec::with_capacity(batch * vec_len);
        for &src_t in &idx {
            let st = src_t as usize;
            exp_rt.extend_from_slice(&x[st * vec_len..(st + 1) * vec_len]);
        }
        let err_rt = rel_l2_err(&got_rt, &exp_rt);
        assert!(
            err_rt <= 1e-5,
            "vk_fitq_fwht roundtrip block={block} rel_err={err_rt}"
        );
        vk.free_buffer(x_buf);
        vk.free_buffer(y_buf);
        vk.free_buffer(s_buf);
        vk.free_buffer(i_buf);
    }
}

#[test]
fn fitq_vk_gemm_all_codes_and_vectors_v2_parity() {
    let vk = VkContext::new().expect("create VkContext");
    eprintln!("fitq_vk_gemm test device: {}", vk.device_name);

    if let Some(dir) = find_vectors_e2e_dir() {
        let ckpt = FitqCheckpoint::open(&dir).expect("open e2e_256x512");
        let npz_path = dir.join("e2e_reference.npz");
        let dump_dir =
            std::env::temp_dir().join(format!("aegon-fitq-vk-e2e-{}", std::process::id()));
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
            .unwrap();
        assert!(st.success());
        let read_npy_f32 = |fname: &str| -> Vec<f32> {
            let raw = fs::read(dump_dir.join(fname)).unwrap();
            let hlen = u16::from_le_bytes([raw[8], raw[9]]) as usize;
            raw[10 + hlen..]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let x_raw = read_npy_f32("X.npy");
        let (_, _, in_sw) = ckpt.read_signs_words("L0.in.x").unwrap();
        let all_codes = [
            "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5",
            "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
        ];
        for cname in all_codes {
            let tname = format!("model.language_model.layers.0.proj_{cname}.weight");
            let rec = ckpt.records().get(&tname).unwrap();
            let FitqRecordKind::Packed {
                code,
                unit,
                rot_in,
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
            let hvx_streams =
                interleave_streams_hvx(&streams, 256, 512, code.words_per_tile).unwrap();
            let s_row = ckpt.read_part_f32(s_row_key).unwrap();
            let out_sw = ckpt
                .read_part_u32(out_signs_key.as_deref().unwrap())
                .unwrap();
            let got = run_vk_fitq_matvec_with_rot(
                &vk,
                code.id as u32,
                256,
                512,
                &hvx_streams,
                &s_row,
                *unit,
                *rot_in,
                &in_sw,
                *rot_out,
                &out_sw,
                &x_raw,
                4,
            );
            let exp = read_npy_f32(&format!("y_fp32__{cname}.npy"));
            let err = rel_l2_err(&got, &exp);
            eprintln!("  e2e_256x512 {cname}: rel_l2_err={err:.3e}");
            assert!(err <= 1e-4, "e2e_256x512 {cname} rel_l2_err={err}");
        }
        let _ = fs::remove_dir_all(&dump_dir);
    } else {
        eprintln!("skipped e2e_256x512 fixture check: FITQ vectors_v2 not found");
    }

    let cases: [(&str, usize, usize, usize, usize); 12] = [
        ("fq0p5", 528, 256, 128, 1),
        ("fq0p75", 1024, 2048, 2048, 512),
        ("fq1", 1024, 2048, 128, 128),
        ("fq1p25", 1024, 2048, 1, 1),
        ("fq1p5", 2048, 512, 512, 2048),
        ("fq1p75", 2048, 512, 64, 1),
        ("fq2", 2048, 512, 1, 256),
        ("fq3", 1024, 2048, 128, 64),
        ("fq5", 2048, 512, 128, 128),
        ("fq5p5", 528, 512, 128, 1),
        ("fq6", 1024, 2048, 2048, 1),
        ("plain8", 1024, 2048, 128, 128),
    ];
    for (idx, &(cname, n, k, ri, ro)) in cases.iter().enumerate() {
        let seed = 9000 + (idx as u64) * 17;
        let x = gen_f32(2 * k, seed, 1.0);
        let s_row = gen_f32(n, seed + 1, 0.25)
            .into_iter()
            .map(|v| if v.abs() < 0.01 { 0.05 } else { v })
            .collect::<Vec<_>>();
        let in_sw = gen_signs_words(k, seed + 2);
        let out_sw = gen_signs_words(n, seed + 3);
        let in_neg = if ri > 1 {
            Some(decode_signs(&in_sw, k, ri).unwrap())
        } else {
            None
        };
        let out_neg = if ro > 1 {
            Some(decode_signs(&out_sw, n, ro).unwrap())
        } else {
            None
        };
        let (code_id, unit, streams_u32, w_tilde) = if cname == "plain8" {
            let u32_data = gen_u32((n * k) / 4, seed + 4);
            let u8_data = words_to_le_bytes(&u32_data);
            let wt = decode_plain8_rotated_f32(n, k, &u8_data, &s_row).unwrap();
            (FITQ_PLAIN8_CODE_ID as u32, 1.0f32, u32_data, wt)
        } else {
            let spec = fitq_code_by_name(cname).unwrap();
            let nw = fitq_matrix_payload_words(spec.id, n, k).unwrap();
            let st_w = gen_u32(nw, seed + 4);
            let wt = decode_packed_rotated_f32(spec, n, k, &st_w, spec.default_unit, &s_row).unwrap();
            let hvx_w = interleave_streams_hvx(&st_w, n, k, spec.words_per_tile).unwrap();
            (spec.id as u32, spec.default_unit, hvx_w, wt)
        };
        let w_orig = unrotate_weight_f64_to_f32(
            &w_tilde,
            n,
            k,
            ri,
            in_neg.as_deref(),
            ro,
            out_neg.as_deref(),
        )
        .unwrap();
        let mut exp = vec![0.0f32; 2 * n];
        for b in 0..2 {
            for r in 0..n {
                let mut acc = 0.0f64;
                for c in 0..k {
                    acc += (w_orig[r * k + c] as f64) * (x[b * k + c] as f64);
                }
                exp[b * n + r] = acc as f32;
            }
        }
        let got = run_vk_fitq_matvec_with_rot(
            &vk,
            code_id,
            n,
            k,
            &streams_u32,
            &s_row,
            unit,
            ri,
            &in_sw,
            ro,
            &out_sw,
            &x,
            2,
        );
        let err = rel_l2_err(&got, &exp);
        eprintln!("  random {cname} [{n}x{k}] rot=({ri},{ro}): rel_l2_err={err:.3e}");
        assert!(
            err <= 1e-4,
            "random {cname} [{n}x{k}] rot=({ri},{ro}) rel_l2_err={err}"
        );
    }
}

fn build_synthetic_fitq_expert(
    hs: usize,
    inter: usize,
    gu_code_name: &str,
    dn_code_name: &str,
    gu_ri: usize,
    gu_ro: usize,
    dn_ri: usize,
    dn_ro: usize,
    seed: u64,
) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let make_mat = |n: usize, k: usize, cname: &str, ri: usize, ro: usize, s0: u64| {
        let s_row: Vec<f32> = gen_f32(n, s0 + 1, 0.25)
            .into_iter()
            .map(|v| if v.abs() < 0.02 { 0.05 } else { v })
            .collect();
        let in_sw = if ri > 1 {
            gen_signs_words(k, s0 + 2)
        } else {
            Vec::new()
        };
        let out_sw = if ro > 1 {
            gen_signs_words(n, s0 + 3)
        } else {
            Vec::new()
        };
        let in_neg = if ri > 1 {
            Some(decode_signs(&in_sw, k, ri).unwrap())
        } else {
            None
        };
        let out_neg = if ro > 1 {
            Some(decode_signs(&out_sw, n, ro).unwrap())
        } else {
            None
        };
        let (cid, unit, payload_bytes, w_tilde) = if cname == "plain8" {
            let u32_d = gen_u32((n * k) / 4, s0 + 4);
            let u8_d = words_to_le_bytes(&u32_d);
            let wt = decode_plain8_rotated_f32(n, k, &u8_d, &s_row).unwrap();
            (FITQ_PLAIN8_CODE_ID, 1.0f32, u8_d, wt)
        } else {
            let spec = fitq_code_by_name(cname).unwrap();
            let nw = fitq_matrix_payload_words(spec.id, n, k).unwrap();
            let st_w = gen_u32(nw, s0 + 4);
            let wt = decode_packed_rotated_f32(spec, n, k, &st_w, spec.default_unit, &s_row).unwrap();
            (spec.id, spec.default_unit, words_to_le_bytes(&st_w), wt)
        };
        let w_orig = unrotate_weight_f64_to_f32(
            &w_tilde,
            n,
            k,
            ri,
            in_neg.as_deref(),
            ro,
            out_neg.as_deref(),
        )
        .unwrap();
        (cid, unit, payload_bytes, s_row, out_sw, in_sw, w_orig)
    };

    let gu = make_mat(2 * inter, hs, gu_code_name, gu_ri, gu_ro, seed);
    let dn = make_mat(hs, inter, dn_code_name, dn_ri, dn_ro, seed + 50);

    let gu_in = FitqMatrixPackInput {
        code_id: gu.0,
        rot_in: gu_ri,
        rot_out: gu_ro,
        unit: gu.1,
        streams_or_u8: &gu.2,
        s_row: &gu.3,
        out_signs_words: if gu_ro > 1 { Some(&gu.4) } else { None },
        in_signs_words: if gu_ri > 1 { Some(&gu.5) } else { None },
    };
    let dn_in = FitqMatrixPackInput {
        code_id: dn.0,
        rot_in: dn_ri,
        rot_out: dn_ro,
        unit: dn.1,
        streams_or_u8: &dn.2,
        s_row: &dn.3,
        out_signs_words: if dn_ro > 1 { Some(&dn.4) } else { None },
        in_signs_words: if dn_ri > 1 { Some(&dn.5) } else { None },
    };
    let (bytes, _) = pack_fitq_expert_record_from_parts(hs, inter, &gu_in, &dn_in).unwrap();
    (bytes, gu.6, dn.6)
}

fn encode_fitq_layer_1d(blobs: &[Vec<u8>]) -> Vec<u8> {
    let dir_bytes = align_up(
        (aegon_core::format::FITQ_LAYER_DIR_HEADER_BYTES
            + blobs.len() * aegon_core::format::FITQ_LAYER_DIR_ENTRY_BYTES) as u64,
        EXPERT_ALIGN,
    );
    let mut entries = Vec::with_capacity(blobs.len());
    let mut cur = dir_bytes;
    for b in blobs {
        let payload_len = b.len() as u32;
        let padded_len = align_up(b.len() as u64, EXPERT_ALIGN) as u32;
        entries.push((cur, payload_len, padded_len));
        cur += padded_len as u64;
    }
    let mut out = vec![0u8; cur as usize];
    let dir = encode_fitq_layer_dir(&entries);
    out[..dir.len()].copy_from_slice(&dir);
    for (b, &(rel_off, payload_len, _)) in blobs.iter().zip(entries.iter()) {
        let s = rel_off as usize;
        out[s..s + payload_len as usize].copy_from_slice(b);
    }
    out
}

fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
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

fn dequant_q4_mat(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    let sc_off = q4_g32_scales_offset(rows, cols);
    let q_row_b = cols / 2;
    let sc_row_b = (cols / 32) * 2;
    for r in 0..rows {
        dequantize_row_q4_g32(
            &bytes[r * q_row_b..(r + 1) * q_row_b],
            &bytes[sc_off + r * sc_row_b..sc_off + (r + 1) * sc_row_b],
            &mut out[r * cols..(r + 1) * cols],
        );
    }
    out
}

#[test]
fn fitq_vk_whole_model_single_batch_cpu_oracle_parity() {
    let hs = 64usize;
    let hc = 2usize;
    let hc_hs = hs * hc;
    let hc_lr = 32usize;
    let inter = 64usize;
    let n_layers = 2usize;
    let n_experts = 6usize;
    let topk = 4usize;
    let vocab = 16usize;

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
        recurrent_layers: vec![false, false],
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
        ple_layers: vec![],
        ple_ngram_size: 3,
        ple_heads_per_ngram: 2,
        ple_head_dim: 32,
        ple_conv_kernel: 4,
        ple_eos_token_id: 1,
        ple_layer_multipliers: vec![],
        ple_head_offsets: vec![],
        ple_head_vocab_sizes: vec![],
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
    };
    let cfg_bytes = cfg.to_json_bytes();
    let tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: std::collections::HashMap::new(),
        special_tokens: vec![],
        byte_tokens: [0u32; 256],
        bos_id: 0,
        eos_id: 1,
        is_gpt2_byte_bpe: true,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
    };
    let tok_bytes = tok.to_bytes();
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let q4_mat = |r: usize, c: usize, seed: u64| -> (Vec<u8>, Vec<f32>) {
        let q = quantize_matrix_q4_g32(&gen_f32(r * c, seed, 0.25), r, c);
        let d = dequant_q4_mat(&q, r, c);
        (q, d)
    };

    let tmp_path =
        std::env::temp_dir().join(format!("aegon-fitq-whole-{}.aegon", std::process::id()));
    let _ = fs::remove_file(&tmp_path);

    let fitq_specs: [(&str, &str, usize, usize, usize, usize); 6] = [
        ("fq0p5", "fq1", 64, 32, 32, 64),
        ("fq0p75", "fq1p5", 64, 16, 1, 1),
        ("fq1p75", "fq2", 1, 64, 64, 1),
        ("fq3", "plain8", 64, 1, 16, 64),
        ("fq5", "fq6", 64, 64, 64, 32),
        ("fq2", "fq3", 32, 32, 32, 64),
    ];
    let mut fitq_l0_blobs = Vec::new();
    let mut fitq_l0_gu_dense = Vec::new();
    let mut fitq_l0_dn_dense = Vec::new();
    for (e, &(gc, dc, gri, gro, dri, dro)) in fitq_specs.iter().enumerate() {
        let (blob, gu_d, dn_d) = build_synthetic_fitq_expert(
            hs,
            inter,
            gc,
            dc,
            gri,
            gro,
            dri,
            dro,
            5000 + (e as u64) * 100,
        );
        fitq_l0_blobs.push(blob);
        fitq_l0_gu_dense.push(gu_d);
        fitq_l0_dn_dense.push(dn_d);
    }
    let l0_packed_1d = encode_fitq_layer_1d(&fitq_l0_blobs);

    let emb_raw = gen_f32(vocab * hs, 1, 0.8);
    let rs = q4_row_stride_bytes(hs);
    let mut emb_packed = vec![0u8; vocab * rs];
    let mut emb_deq = vec![0.0f32; vocab * hs];
    for row in 0..vocab {
        quantize_row_packed_q4_g32(
            &emb_raw[row * hs..(row + 1) * hs],
            &mut emb_packed[row * rs..(row + 1) * rs],
        );
        dequantize_row_packed_q4_g32(
            &emb_packed[row * rs..(row + 1) * rs],
            &mut emb_deq[row * hs..(row + 1) * hs],
        );
    }

    struct LayerOracle {
        hc_attn_down: Vec<f32>,
        hc_attn_up: Vec<f32>,
        q: Vec<f32>,
        v: Vec<f32>,
        o: Vec<f32>,
        hc_ffn_down: Vec<f32>,
        hc_ffn_up: Vec<f32>,
        router: Vec<f32>,
        sh_inp: Vec<f32>,
        sh_gate: Vec<f32>,
        sh_up: Vec<f32>,
        sh_down: Vec<f32>,
    }

    let mut wr = AegonWriter::create(&tmp_path, ArchId::QwenMoE, &cfg_bytes, &tok_bytes).unwrap();
    wr.add_tensor(
        "token_embd.weight",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        &emb_packed,
    )
    .unwrap();
    let (lm_q, lm_d) = q4_mat(vocab, hs, 2);
    wr.add_tensor("output.weight", DType::Q4G32, &[vocab as u64, hs as u64], &lm_q)
        .unwrap();
    wr.add_tensor(
        "output_hc_norm.weight",
        DType::F32,
        &[hc_hs as u64],
        &f32_bytes(&vec![1.0; hc_hs]),
    )
    .unwrap();
    let (ohd_q, ohd_d) = q4_mat(hc_lr, hc_hs, 3);
    wr.add_tensor(
        "output_hc_down.weight",
        DType::Q4G32,
        &[hc_lr as u64, hc_hs as u64],
        &ohd_q,
    )
    .unwrap();
    let (ohu_q, ohu_d) = q4_mat(hc_hs, hc_lr, 4);
    wr.add_tensor(
        "output_hc_up.weight",
        DType::Q4G32,
        &[hc_hs as u64, hc_lr as u64],
        &ohu_q,
    )
    .unwrap();

    let mut l_oracles = Vec::new();
    for l in 0..n_layers {
        let p = format!("blk.{l}");
        let s0 = 10 + (l as u64) * 20;
        wr.add_tensor(
            &format!("{p}.hc_attn_norm.weight"),
            DType::F32,
            &[hc_hs as u64],
            &f32_bytes(&vec![1.0; hc_hs]),
        )
        .unwrap();
        let (had_q, had_d) = q4_mat(hc_lr + hc, hc_hs, s0);
        wr.add_tensor(
            &format!("{p}.hc_attn_down_inject.weight"),
            DType::Q4G32,
            &[(hc_lr + hc) as u64, hc_hs as u64],
            &had_q,
        )
        .unwrap();
        let (hau_q, hau_d) = q4_mat(hc_hs, hc_lr, s0 + 1);
        wr.add_tensor(
            &format!("{p}.hc_attn_up.weight"),
            DType::Q4G32,
            &[hc_hs as u64, hc_lr as u64],
            &hau_q,
        )
        .unwrap();
        let (q_q, q_d) = q4_mat(256, hs, s0 + 2);
        wr.add_tensor(&format!("{p}.attn_q.weight"), DType::Q4G32, &[256, hs as u64], &q_q)
            .unwrap();
        let (k_q, _k_d) = q4_mat(64, hs, s0 + 3);
        wr.add_tensor(&format!("{p}.attn_k.weight"), DType::Q4G32, &[64, hs as u64], &k_q)
            .unwrap();
        let (v_q, v_d) = q4_mat(64, hs, s0 + 4);
        wr.add_tensor(&format!("{p}.attn_v.weight"), DType::Q4G32, &[64, hs as u64], &v_q)
            .unwrap();
        let (o_q, o_d) = q4_mat(hs, 128, s0 + 5);
        wr.add_tensor(
            &format!("{p}.attn_output.weight"),
            DType::Q4G32,
            &[hs as u64, 128],
            &o_q,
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
        wr.add_tensor(
            &format!("{p}.hc_ffn_norm.weight"),
            DType::F32,
            &[hc_hs as u64],
            &f32_bytes(&vec![1.0; hc_hs]),
        )
        .unwrap();
        let (hfd_q, hfd_d) = q4_mat(hc_lr + hc, hc_hs, s0 + 6);
        wr.add_tensor(
            &format!("{p}.hc_ffn_down_inject.weight"),
            DType::Q4G32,
            &[(hc_lr + hc) as u64, hc_hs as u64],
            &hfd_q,
        )
        .unwrap();
        let (hfu_q, hfu_d) = q4_mat(hc_hs, hc_lr, s0 + 7);
        wr.add_tensor(
            &format!("{p}.hc_ffn_up.weight"),
            DType::Q4G32,
            &[hc_hs as u64, hc_lr as u64],
            &hfu_q,
        )
        .unwrap();
        let router = gen_f32(n_experts * hs, s0 + 8, 0.35);
        wr.add_tensor(
            &format!("{p}.ffn_gate_inp.weight"),
            DType::F32,
            &[n_experts as u64, hs as u64],
            &f32_bytes(&router),
        )
        .unwrap();
        let sh_inp = gen_f32(hs, s0 + 9, 0.2);
        wr.add_tensor(
            &format!("{p}.ffn_gate_inp_shexp.weight"),
            DType::F32,
            &[hs as u64],
            &f32_bytes(&sh_inp),
        )
        .unwrap();
        let (sg_q, sg_d) = q4_mat(inter, hs, s0 + 10);
        wr.add_tensor(
            &format!("{p}.ffn_gate_shexp.weight"),
            DType::Q4G32,
            &[inter as u64, hs as u64],
            &sg_q,
        )
        .unwrap();
        let (su_q, su_d) = q4_mat(inter, hs, s0 + 11);
        wr.add_tensor(
            &format!("{p}.ffn_up_shexp.weight"),
            DType::Q4G32,
            &[inter as u64, hs as u64],
            &su_q,
        )
        .unwrap();
        let (sd_q, sd_d) = q4_mat(hs, inter, s0 + 12);
        wr.add_tensor(
            &format!("{p}.ffn_down_shexp.weight"),
            DType::Q4G32,
            &[hs as u64, inter as u64],
            &sd_q,
        )
        .unwrap();

        if l == 0 {
            wr.add_tensor_with_flags(
                "blk.0.exps_fitq",
                DType::Fitq,
                &[l0_packed_1d.len() as u64],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
                &l0_packed_1d,
            )
            .unwrap();
        } else {
            let stride = ExpertDType::Q3G32.record_bytes(hs, inter);
            let mut blob = Vec::new();
            for e in 0..n_experts {
                let s = 8000 + (e as u64) * 3;
                blob.extend_from_slice(&quantize_matrix_q3_g32(
                    &gen_f32(inter * hs, s, 0.25),
                    inter,
                    hs,
                ));
                blob.extend_from_slice(&quantize_matrix_q3_g32(
                    &gen_f32(inter * hs, s + 1, 0.25),
                    inter,
                    hs,
                ));
                blob.extend_from_slice(&quantize_matrix_q3_g32(
                    &gen_f32(hs * inter, s + 2, 0.25),
                    hs,
                    inter,
                ));
            }
            wr.add_tensor(
                &ExpertDType::Q3G32.tensor_name(l),
                DType::Q3G32,
                &[n_experts as u64, stride as u64],
                &blob,
            )
            .unwrap();
        }
        l_oracles.push(LayerOracle {
            hc_attn_down: had_d,
            hc_attn_up: hau_d,
            q: q_d,
            v: v_d,
            o: o_d,
            hc_ffn_down: hfd_d,
            hc_ffn_up: hfu_d,
            router,
            sh_inp,
            sh_gate: sg_d,
            sh_up: su_d,
            sh_down: sd_d,
        });
    }
    wr.finish().unwrap();

    let weights = WeightSource::open(&tmp_path).expect("open synthetic FITQ model");
    let model = Arc::new(Qwen4MoeVulkanModel::load(weights, 32).expect("load synthetic FITQ VK"));
    let prompt = [2u32, 5, 1, 9, 4, 7];

    let mut s_single = Qwen4MoeVulkanSession::new(Arc::clone(&model), 32, 2).unwrap();
    for (i, &tok) in prompt.iter().enumerate() {
        s_single
            .forward_token(tok, i + 1 == prompt.len())
            .expect("single forward_token");
    }
    let logits_single = s_single.logits.clone();

    let mut s_batch = Qwen4MoeVulkanSession::new(Arc::clone(&model), 32, 2).unwrap();
    s_batch
        .prefill_tokens(&prompt)
        .expect("batch prefill_tokens");
    let logits_batch = s_batch.logits.clone();

    let sb_err = rel_l2_err(&logits_batch, &logits_single);
    eprintln!("whole-model FITQ single vs batch logits rel_l2_err={sb_err:.3e}");
    assert!(
        sb_err <= 1e-4,
        "single vs batch logits rel_l2_err={sb_err}"
    );

    let mut s_ver = Qwen4MoeVulkanSession::new(Arc::clone(&model), 32, 2).unwrap();
    s_ver.prefill_tokens(&prompt[..2]).unwrap();
    let mut v_logits = Vec::new();
    s_ver
        .forward_verify_batch(&prompt[2..], &mut v_logits)
        .expect("verify batch");
    let ver_err = rel_l2_err(v_logits.last().unwrap(), &logits_single);
    eprintln!("whole-model FITQ single vs verify_batch(b=4) rel_l2_err={ver_err:.3e}");
    assert!(ver_err <= 1e-4, "verify_batch rel_l2_err={ver_err}");

    drop(s_ver);
    drop(s_batch);
    drop(s_single);
    drop(model);
    let tmp_l1 =
        std::env::temp_dir().join(format!("aegon-fitq-l1-oracle-{}.aegon", std::process::id()));
    let _ = fs::remove_file(&tmp_l1);
    let mut cfg1 = cfg.clone();
    cfg1.num_hidden_layers = 1;
    cfg1.recurrent_layers = vec![false];
    let mut wr1 =
        AegonWriter::create(&tmp_l1, ArchId::QwenMoE, &cfg1.to_json_bytes(), &tok_bytes).unwrap();
    let src_l1 = AegonFile::open(&tmp_path).unwrap();
    for t in &src_l1.tensors {
        if t.name.starts_with("blk.1.") {
            continue;
        }
        let (_, d) = src_l1.tensor(&t.name).unwrap();
        wr1.add_tensor_with_flags(&t.name, t.dtype, &t.shape[..t.ndim as usize], t.flags, d)
            .unwrap();
    }
    wr1.finish().unwrap();
    let m1 = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(&tmp_l1).unwrap(), 32).unwrap());
    let mut s1 = Qwen4MoeVulkanSession::new(Arc::clone(&m1), 32, 2).unwrap();
    s1.forward_token(prompt[0], true).unwrap();
    let vk_l1_single = s1.logits.clone();
    let mut s1b = Qwen4MoeVulkanSession::new(Arc::clone(&m1), 32, 2).unwrap();
    s1b.prefill_tokens(&prompt[..1]).unwrap();
    let vk_l1_batch = s1b.logits.clone();

    let oracle_l0 = &l_oracles[0];
    let mut h_streams = vec![0.0f32; hc_hs];
    let emb_row = &emb_deq[(prompt[0] as usize) * hs..(prompt[0] as usize + 1) * hs];
    for c in 0..hc {
        h_streams[c * hs..(c + 1) * hs].copy_from_slice(emb_row);
    }
    let hc_mix_oracle = |streams: &[f32], down: &[f32], up: &[f32], has_inj: bool| -> (Vec<f32>, Vec<f32>) {
        let mut norm = vec![0.0f32; hc_hs];
        group_rmsnorm(streams, &vec![1.0; hc_hs], hs, cfg.rms_norm_eps, &mut norm);
        let inv_hc = 1.0 / (hc as f32);
        let di = matvec_f32(down, hc_lr + if has_inj { hc } else { 0 }, hc_hs, &norm);
        let da: Vec<f32> = di[..hc_lr].iter().map(|&v| silu(v * inv_hc)).collect();
        let inj: Vec<f32> = if has_inj {
            di[hc_lr..].iter().map(|&v| 2.0 * sigmoid(v * inv_hc)).collect()
        } else {
            vec![]
        };
        let up_v = matvec_f32(up, hc_hs, hc_lr, &da);
        let mut mixed = vec![0.0f32; hs];
        for i in 0..hs {
            let mut acc = 0.0f32;
            for c in 0..hc {
                acc += sigmoid(up_v[c * hs + i]) * norm[c * hs + i];
            }
            mixed[i] = acc * inv_hc;
        }
        (mixed, inj)
    };
    let (mixed_a, inj_a) =
        hc_mix_oracle(&h_streams, &oracle_l0.hc_attn_down, &oracle_l0.hc_attn_up, true);
    let q_v = matvec_f32(&oracle_l0.q, 256, hs, &mixed_a);
    let v_raw = matvec_f32(&oracle_l0.v, 64, hs, &mixed_a);
    let mut v_q8 = vec![0i8; 64];
    let mut v_sc = vec![0.0f32; 2];
    quantize_act_q8_g32(&v_raw, &mut v_q8, &mut v_sc, &mut [0i32; 2]);
    let v_v: Vec<f32> = (0..64).map(|i| (v_q8[i] as f32) * v_sc[i / 32]).collect();
    let mut ao = vec![0.0f32; 128];
    for h in 0..2 {
        for d in 0..64 {
            ao[h * 64 + d] = v_v[d] * sigmoid(q_v[h * 128 + 64 + d]);
        }
    }
    let sub_a = matvec_f32(&oracle_l0.o, hs, 128, &ao);
    for c in 0..hc {
        for i in 0..hs {
            h_streams[c * hs + i] += inj_a[c] * sub_a[i];
        }
    }
    let (mixed_f, inj_f) =
        hc_mix_oracle(&h_streams, &oracle_l0.hc_ffn_down, &oracle_l0.hc_ffn_up, true);
    let r_logits = matvec_f32(&oracle_l0.router, n_experts, hs, &mixed_f);
    let mut order: Vec<usize> = (0..n_experts).collect();
    order.sort_by(|&a, &b| r_logits[b].partial_cmp(&r_logits[a]).unwrap());
    let mut w_top: Vec<f32> = order[..topk].iter().map(|&e| r_logits[e]).collect();
    let max_l = w_top.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_e = 0.0f32;
    for v in &mut w_top {
        *v = (*v - max_l).exp();
        sum_e += *v;
    }
    for v in &mut w_top {
        *v /= sum_e;
    }
    let mut moe_oracle = vec![0.0f32; hs];
    let sh_g = matvec_f32(&oracle_l0.sh_gate, inter, hs, &mixed_f);
    let sh_u = matvec_f32(&oracle_l0.sh_up, inter, hs, &mixed_f);
    let sh_a: Vec<f32> = sh_g.iter().zip(sh_u.iter()).map(|(&g, &u)| silu(g) * u).collect();
    let sh_d = matvec_f32(&oracle_l0.sh_down, hs, inter, &sh_a);
    let sh_dot: f32 = oracle_l0.sh_inp.iter().zip(mixed_f.iter()).map(|(&a, &b)| a * b).sum();
    let sh_w = sigmoid(sh_dot);
    for i in 0..hs {
        moe_oracle[i] += sh_w * sh_d[i];
    }
    for (k, &eid) in order[..topk].iter().enumerate() {
        let gu = matvec_f32(&fitq_l0_gu_dense[eid], 2 * inter, hs, &mixed_f);
        let act: Vec<f32> = (0..inter).map(|i| silu(gu[i]) * gu[inter + i]).collect();
        let dn = matvec_f32(&fitq_l0_dn_dense[eid], hs, inter, &act);
        for i in 0..hs {
            moe_oracle[i] += w_top[k] * dn[i];
        }
    }
    for c in 0..hc {
        for i in 0..hs {
            h_streams[c * hs + i] += inj_f[c] * moe_oracle[i];
        }
    }
    let (h_final, _) = hc_mix_oracle(&h_streams, &ohd_d, &ohu_d, false);
    let oracle_logits = matvec_f32(&lm_d, vocab, hs, &h_final);

    let err_oracle_s = rel_l2_err(&vk_l1_single, &oracle_logits);
    let err_oracle_b = rel_l2_err(&vk_l1_batch, &oracle_logits);
    eprintln!(
        "1-layer FITQ CPU dense oracle vs VK single rel_l2_err={err_oracle_s:.3e}, vs batch={err_oracle_b:.3e}"
    );
    assert!(
        err_oracle_s <= 1e-3,
        "CPU dense oracle vs VK single rel_l2_err={err_oracle_s}"
    );
    assert!(
        err_oracle_b <= 1e-3,
        "CPU dense oracle vs VK batch rel_l2_err={err_oracle_b}"
    );

    let _ = fs::remove_file(&tmp_l1);

    drop(s1b);
    drop(s1);
    drop(m1);
    let tmp_q4 =
        std::env::temp_dir().join(format!("aegon-q4-l1-oracle-{}.aegon", std::process::id()));
    let _ = fs::remove_file(&tmp_q4);
    let mut wr_q4 =
        AegonWriter::create(&tmp_q4, ArchId::QwenMoE, &cfg1.to_json_bytes(), &tok_bytes).unwrap();
    for t in &src_l1.tensors {
        if t.name.starts_with("blk.1.") || t.name == "blk.0.exps_fitq" {
            continue;
        }
        let (_, d) = src_l1.tensor(&t.name).unwrap();
        wr_q4
            .add_tensor_with_flags(&t.name, t.dtype, &t.shape[..t.ndim as usize], t.flags, d)
            .unwrap();
    }
    let q4_rec_bytes = ExpertDType::Q4G32.record_bytes(hs, inter);
    let mut q4_exps_blob = Vec::with_capacity(n_experts * q4_rec_bytes);
    let mut q4_l0_g = Vec::with_capacity(n_experts);
    let mut q4_l0_u = Vec::with_capacity(n_experts);
    let mut q4_l0_d = Vec::with_capacity(n_experts);
    for e in 0..n_experts {
        let s = 9200 + (e as u64) * 3;
        let (gq, gd) = q4_mat(inter, hs, s);
        let (uq, ud) = q4_mat(inter, hs, s + 1);
        let (dq, dd) = q4_mat(hs, inter, s + 2);
        q4_exps_blob.extend_from_slice(&gq);
        q4_exps_blob.extend_from_slice(&uq);
        q4_exps_blob.extend_from_slice(&dq);
        q4_l0_g.push(gd);
        q4_l0_u.push(ud);
        q4_l0_d.push(dd);
    }
    wr_q4
        .add_tensor(
            &ExpertDType::Q4G32.tensor_name(0),
            DType::Q4G32,
            &[n_experts as u64, q4_rec_bytes as u64],
            &q4_exps_blob,
        )
        .unwrap();
    wr_q4.finish().unwrap();
    drop(src_l1);
    let mq4 = Arc::new(Qwen4MoeVulkanModel::load(WeightSource::open(&tmp_q4).unwrap(), 32).unwrap());
    let mut sq4 = Qwen4MoeVulkanSession::new(Arc::clone(&mq4), 32, 2).unwrap();
    sq4.forward_token(prompt[0], true).unwrap();
    let vk_q4_single = sq4.logits.clone();
    let mut sq4b = Qwen4MoeVulkanSession::new(Arc::clone(&mq4), 32, 2).unwrap();
    sq4b.prefill_tokens(&prompt[..1]).unwrap();
    let vk_q4_batch = sq4b.logits.clone();

    let mut h_q4 = vec![0.0f32; hc_hs];
    for c in 0..hc {
        h_q4[c * hs..(c + 1) * hs].copy_from_slice(emb_row);
    }
    for c in 0..hc {
        for i in 0..hs {
            h_q4[c * hs + i] += inj_a[c] * sub_a[i];
        }
    }
    let mut moe_q4 = vec![0.0f32; hs];
    for i in 0..hs {
        moe_q4[i] += sh_w * sh_d[i];
    }
    for (k, &eid) in order[..topk].iter().enumerate() {
        let gv = matvec_f32(&q4_l0_g[eid], inter, hs, &mixed_f);
        let uv = matvec_f32(&q4_l0_u[eid], inter, hs, &mixed_f);
        let act: Vec<f32> = gv.iter().zip(uv.iter()).map(|(&g, &u)| silu(g) * u).collect();
        let dn = matvec_f32(&q4_l0_d[eid], hs, inter, &act);
        for i in 0..hs {
            moe_q4[i] += w_top[k] * dn[i];
        }
    }
    for c in 0..hc {
        for i in 0..hs {
            h_q4[c * hs + i] += inj_f[c] * moe_q4[i];
        }
    }
    let (h_q4_final, _) = hc_mix_oracle(&h_q4, &ohd_d, &ohu_d, false);
    let q4_oracle_logits = matvec_f32(&lm_d, vocab, hs, &h_q4_final);
    let err_q4_s = rel_l2_err(&vk_q4_single, &q4_oracle_logits);
    let err_q4_b = rel_l2_err(&vk_q4_batch, &q4_oracle_logits);
    eprintln!(
        "1-layer Q4G32 CPU dense oracle vs VK single rel_l2_err={err_q4_s:.3e}, vs batch={err_q4_b:.3e}"
    );
    assert!(
        err_q4_s <= 1e-3,
        "Q4G32 CPU oracle vs VK single rel_l2_err={err_q4_s}"
    );
    let _ = fs::remove_file(&tmp_q4);
    let _ = fs::remove_file(&tmp_path);
}

fn build_synthetic_fitq_expert_blob_only(
    hs: usize,
    inter: usize,
    gu_code_name: &str,
    dn_code_name: &str,
    gu_ri: usize,
    gu_ro: usize,
    dn_ri: usize,
    dn_ro: usize,
    seed: u64,
) -> Vec<u8> {
    let make_mat = |n: usize, k: usize, cname: &str, ri: usize, ro: usize, s0: u64| {
        let s_row: Vec<f32> = gen_f32(n, s0 + 1, 0.25)
            .into_iter()
            .map(|v| if v.abs() < 0.02 { 0.05 } else { v })
            .collect();
        let in_sw = if ri > 1 {
            gen_signs_words(k, s0 + 2)
        } else {
            Vec::new()
        };
        let out_sw = if ro > 1 {
            gen_signs_words(n, s0 + 3)
        } else {
            Vec::new()
        };
        let (cid, unit, payload_bytes) = if cname == "plain8" {
            let u32_d = gen_u32((n * k) / 4, s0 + 4);
            (FITQ_PLAIN8_CODE_ID, 1.0f32, words_to_le_bytes(&u32_d))
        } else {
            let spec = fitq_code_by_name(cname).unwrap();
            let nw = fitq_matrix_payload_words(spec.id, n, k).unwrap();
            let st_w = gen_u32(nw, s0 + 4);
            (spec.id, spec.default_unit, words_to_le_bytes(&st_w))
        };
        (cid, unit, payload_bytes, s_row, out_sw, in_sw)
    };

    let gu = make_mat(2 * inter, hs, gu_code_name, gu_ri, gu_ro, seed);
    let dn = make_mat(hs, inter, dn_code_name, dn_ri, dn_ro, seed + 50);
    let gu_in = FitqMatrixPackInput {
        code_id: gu.0,
        rot_in: gu_ri,
        rot_out: gu_ro,
        unit: gu.1,
        streams_or_u8: &gu.2,
        s_row: &gu.3,
        out_signs_words: if gu_ro > 1 { Some(&gu.4) } else { None },
        in_signs_words: if gu_ri > 1 { Some(&gu.5) } else { None },
    };
    let dn_in = FitqMatrixPackInput {
        code_id: dn.0,
        rot_in: dn_ri,
        rot_out: dn_ro,
        unit: dn.1,
        streams_or_u8: &dn.2,
        s_row: &dn.3,
        out_signs_words: if dn_ro > 1 { Some(&dn.4) } else { None },
        in_signs_words: if dn_ri > 1 { Some(&dn.5) } else { None },
    };
    let (bytes, _) = pack_fitq_expert_record_from_parts(hs, inter, &gu_in, &dn_in).unwrap();
    bytes
}

fn write_synthetic_8class_fitq_model(path: &Path) -> usize {
    let hs = 512usize;
    let hc = 2usize;
    let hc_hs = hs * hc;
    let hc_lr = 64usize;
    let inter = 512usize;
    let n_layers = 8usize;
    let n_experts = 24usize;
    let topk = 2usize;
    let vocab = 32usize;

    let cfg = Qwen4MoeConfig {
        vocab_size: vocab,
        hidden_size: hs,
        num_hidden_layers: n_layers,
        hc_count: hc,
        hc_lowrank: hc_lr,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 64,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        recurrent_layers: vec![false; n_layers],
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
        ple_layers: vec![],
        ple_ngram_size: 3,
        ple_heads_per_ngram: 2,
        ple_head_dim: 32,
        ple_conv_kernel: 4,
        ple_eos_token_id: 1,
        ple_layer_multipliers: vec![],
        ple_head_offsets: vec![],
        ple_head_vocab_sizes: vec![],
        tie_word_embeddings: false,
        eos_token_ids: vec![1],
    };
    let cfg_bytes = cfg.to_json_bytes();
    let tok = AegonTokenizer {
        vocab: (0..vocab).map(|i| format!("t{i}")).collect(),
        token_to_id: (0..vocab).map(|i| (format!("t{i}"), i as u32)).collect(),
        merges: std::collections::HashMap::new(),
        special_tokens: vec![],
        byte_tokens: [0u32; 256],
        bos_id: 0,
        eos_id: 1,
        is_gpt2_byte_bpe: true,
        add_bos_default: false,
        pre_tokenizer: aegon_core::tokenizer::PreTokenizer::LegacyQwenGpt2,
    };
    let tok_bytes = tok.to_bytes();
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let q4_mat = |r: usize, c: usize, seed: u64| -> Vec<u8> {
        quantize_matrix_q4_g32(&gen_f32(r * c, seed, 0.25), r, c)
    };

    let class_codes: [&str; 8] = [
        "fq0p5", "fq0p75", "fq1", "fq1p5", "fq2", "fq3", "fq5", "plain8",
    ];
    let mut distinct_strides = Vec::new();
    let mut wr = AegonWriter::create(path, ArchId::QwenMoE, &cfg_bytes, &tok_bytes).unwrap();
    let emb_raw = gen_f32(vocab * hs, 1, 0.8);
    let rs = q4_row_stride_bytes(hs);
    let mut emb_packed = vec![0u8; vocab * rs];
    for row in 0..vocab {
        quantize_row_packed_q4_g32(
            &emb_raw[row * hs..(row + 1) * hs],
            &mut emb_packed[row * rs..(row + 1) * rs],
        );
    }
    wr.add_tensor(
        "token_embd.weight",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        &emb_packed,
    )
    .unwrap();
    wr.add_tensor(
        "output.weight",
        DType::Q4G32,
        &[vocab as u64, hs as u64],
        &q4_mat(vocab, hs, 2),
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
        &q4_mat(hc_lr, hc_hs, 3),
    )
    .unwrap();
    wr.add_tensor(
        "output_hc_up.weight",
        DType::Q4G32,
        &[hc_hs as u64, hc_lr as u64],
        &q4_mat(hc_hs, hc_lr, 4),
    )
    .unwrap();

    for l in 0..n_layers {
        let p = format!("blk.{l}");
        let s0 = 100 + (l as u64) * 50;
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
            &q4_mat(hc_lr + hc, hc_hs, s0),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.hc_attn_up.weight"),
            DType::Q4G32,
            &[hc_hs as u64, hc_lr as u64],
            &q4_mat(hc_hs, hc_lr, s0 + 1),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.attn_q.weight"),
            DType::Q4G32,
            &[512, hs as u64],
            &q4_mat(512, hs, s0 + 2),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.attn_k.weight"),
            DType::Q4G32,
            &[128, hs as u64],
            &q4_mat(128, hs, s0 + 3),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.attn_v.weight"),
            DType::Q4G32,
            &[128, hs as u64],
            &q4_mat(128, hs, s0 + 4),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.attn_output.weight"),
            DType::Q4G32,
            &[hs as u64, 256],
            &q4_mat(hs, 256, s0 + 5),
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
            &q4_mat(hc_lr + hc, hc_hs, s0 + 6),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.hc_ffn_up.weight"),
            DType::Q4G32,
            &[hc_hs as u64, hc_lr as u64],
            &q4_mat(hc_hs, hc_lr, s0 + 7),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.ffn_gate_inp.weight"),
            DType::F32,
            &[n_experts as u64, hs as u64],
            &f32_bytes(&gen_f32(n_experts * hs, s0 + 8, 0.35)),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.ffn_gate_inp_shexp.weight"),
            DType::F32,
            &[hs as u64],
            &f32_bytes(&gen_f32(hs, s0 + 9, 0.2)),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.ffn_gate_shexp.weight"),
            DType::Q4G32,
            &[inter as u64, hs as u64],
            &q4_mat(inter, hs, s0 + 10),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.ffn_up_shexp.weight"),
            DType::Q4G32,
            &[inter as u64, hs as u64],
            &q4_mat(inter, hs, s0 + 11),
        )
        .unwrap();
        wr.add_tensor(
            &format!("{p}.ffn_down_shexp.weight"),
            DType::Q4G32,
            &[hs as u64, inter as u64],
            &q4_mat(hs, inter, s0 + 12),
        )
        .unwrap();

        let mut blobs = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let cname = class_codes[e % class_codes.len()];
            let blob = build_synthetic_fitq_expert_blob_only(
                hs,
                inter,
                cname,
                cname,
                64,
                1,
                1,
                64,
                20000 + (l as u64) * 1000 + (e as u64) * 17,
            );
            let s = align_up(blob.len() as u64, 4096) as usize;
            if l == 0 && !distinct_strides.contains(&s) {
                distinct_strides.push(s);
            }
            blobs.push(blob);
        }
        let packed = encode_fitq_layer_1d(&blobs);
        wr.add_tensor_with_flags(
            &format!("{p}.exps_fitq"),
            DType::Fitq,
            &[packed.len() as u64],
            TENSOR_FLAG_EXPERT_ALIGN_4K,
            &packed,
        )
        .unwrap();
    }
    wr.finish().unwrap();
    distinct_strides.len()
}

#[test]
fn fitq_vk_multi_pool_8_class_and_t2_sizing() {
    if std::env::var("AEGON_VK_MP_CHILD").is_ok() {
        let model_path = std::env::var("AEGON_VK_MP_MODEL").unwrap();
        let expected_classes: usize = std::env::var("AEGON_VK_MP_CLASSES")
            .unwrap()
            .parse()
            .unwrap();
        let ws = WeightSource::open(Path::new(&model_path)).unwrap();
        let model = Arc::new(Qwen4MoeVulkanModel::load(ws, 64).unwrap());
        let prompt: Vec<u32> = vec![2, 5, 1, 9, 4, 7, 3, 11];

        let mut sess = Qwen4MoeVulkanSession::new(Arc::clone(&model), 64, 2).unwrap();
        assert!(sess.expert_cache.cache.is_multi_pool());
        let strides = sess.expert_cache.multi_pool_strides.as_ref().unwrap();
        assert_eq!(strides.len(), expected_classes);
        let t2 = sess.expert_cache.ram_tier.as_ref().expect("T2 active");
        assert_eq!(t2.num_classes(), 8, "expected 8 T2 classes, got {}", t2.num_classes());
        assert!(t2.chunk_bytes() <= aegon_core::moe_ram_tier::DEFAULT_T2_MULTI_CLASS_CHUNK_BYTES);

        for (i, &tok) in prompt.iter().enumerate() {
            sess.forward_token(tok, i + 1 == prompt.len()).unwrap();
        }
        let logits_single = sess.logits.clone();

        let mut s_batch = Qwen4MoeVulkanSession::new(Arc::clone(&model), 64, 2).unwrap();
        s_batch.prefill_tokens(&prompt).unwrap();
        let logits_batch = s_batch.logits.clone();

        let sb_err = rel_l2_err(&logits_batch, &logits_single);
        assert!(sb_err <= 1e-4, "8-class single vs batch rel_l2_err={sb_err}");

        let mut s_ver = Qwen4MoeVulkanSession::new(Arc::clone(&model), 64, 2).unwrap();
        s_ver.prefill_tokens(&prompt[..4]).unwrap();
        let mut v_logits = Vec::new();
        s_ver
            .forward_verify_batch(&prompt[4..], &mut v_logits)
            .unwrap();
        let ver_err = rel_l2_err(v_logits.last().unwrap(), &logits_single);
        assert!(
            ver_err <= 1e-4,
            "8-class single vs verify_batch rel_l2_err={ver_err}"
        );
        return;
    }

    let tmp_dir =
        std::env::temp_dir().join(format!("aegon_vk_mp8_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let model_path = tmp_dir.join("mp8_fitq.aegon");
    let n_classes = write_synthetic_8class_fitq_model(&model_path);
    assert_eq!(n_classes, 8, "expected 8 distinct 4 KiB-aligned classes");

    let out = Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg("qwen4_moe_vk::fitq_tests::fitq_vk_multi_pool_8_class_and_t2_sizing")
        .arg("--nocapture")
        .env("AEGON_VK_MP_CHILD", "1")
        .env("AEGON_VK_MP_MODEL", &model_path)
        .env("AEGON_VK_MP_CLASSES", n_classes.to_string())
        .env("AEGON_MOE_CACHE_MB", "5")
        .env("AEGON_MOE_RAM_TIER_MB", "64")
        .env("AEGON_MOE_RAM_TIER_RESERVE_MB", "0")
        .env("AEGON_MOE_PREWARM", "0")
        .env("AEGON_PROFILE", "1")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn fitq_vk_prewarm_populates_and_matches_disabled_bit_exact() {
    if std::env::var("AEGON_VK_PW_CHILD").is_ok() {
        let model_path = std::env::var("AEGON_VK_PW_MODEL").unwrap();
        let mode = std::env::var("AEGON_VK_PW_MODE").unwrap();
        let out_path = std::env::var("AEGON_VK_PW_LOGITS").unwrap();
        let ws = WeightSource::open(Path::new(&model_path)).unwrap();
        let model = Arc::new(Qwen4MoeVulkanModel::load(ws, 64).unwrap());
        let mut sess = Qwen4MoeVulkanSession::new(Arc::clone(&model), 64, 2).unwrap();
        assert!(sess.expert_cache.ram_tier.is_some(), "expected T2 active");
        if mode == "drop_mid_prewarm" {
            drop(sess);
            return;
        }
        if mode == "enabled" {
            let pw = sess.wait_prewarm_done();
            assert!(
                matches!(
                    pw.status,
                    aegon_core::moe_ram_tier::PrewarmStatus::Complete
                        | aegon_core::moe_ram_tier::PrewarmStatus::CapReached
                ),
                "expected Complete or CapReached: {pw:?}"
            );
            assert!(pw.active_ms <= pw.elapsed_ms, "pw={pw:?}");
            if model.vk.is_uma {
                assert!(pw.t1_experts > 0, "UMA expected t1_experts > 0: {pw:?}");
                assert!(pw.t2_experts > 0, "UMA expected t2_experts > 0: {pw:?}");
                assert_eq!(
                    pw.experts_prewarmed,
                    pw.t1_experts.saturating_add(pw.t2_experts),
                    "UMA pw={pw:?}"
                );
            } else {
                assert_eq!(pw.t1_experts, 0, "dGPU expected t1_experts == 0: {pw:?}");
                assert!(pw.t2_experts > 0, "dGPU expected t2_experts > 0: {pw:?}");
                assert_eq!(pw.experts_prewarmed, pw.t2_experts, "dGPU pw={pw:?}");
            }
        } else {
            let pw = sess.prewarm_stats();
            assert_eq!(
                pw.status,
                aegon_core::moe_ram_tier::PrewarmStatus::Disabled,
                "pw={pw:?}"
            );
            assert_eq!(pw.experts_prewarmed, 0, "pw={pw:?}");
            assert!(sess.expert_cache.prewarm_t1_bridge.is_none());
        }

        let prompt: Vec<u32> = (0u32..12u32).map(|i| i % 32).collect();
        sess.prefill_tokens(&prompt).unwrap();
        let mut out_logits = sess.logits.clone();
        sess.forward_token(7, true).unwrap();
        out_logits.extend_from_slice(&sess.logits);

        let mut b = Vec::with_capacity(out_logits.len() * 4);
        for v in out_logits {
            b.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        fs::write(&out_path, &b).unwrap();
        return;
    }

    let tmp_dir =
        std::env::temp_dir().join(format!("aegon_vk_pw_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let model_path = tmp_dir.join("pw_mp8_fitq.aegon");
    let n_classes = write_synthetic_8class_fitq_model(&model_path);
    assert_eq!(n_classes, 8);

    let run_child = |tag: &str, mode: &str, prewarm_env: &str| -> (Vec<f32>, String) {
        let lp = tmp_dir.join(format!("logits_{tag}.bin"));
        let out = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("qwen4_moe_vk::fitq_tests::fitq_vk_prewarm_populates_and_matches_disabled_bit_exact")
            .arg("--nocapture")
            .env("AEGON_VK_PW_CHILD", "1")
            .env("AEGON_VK_PW_MODEL", &model_path)
            .env("AEGON_VK_PW_MODE", mode)
            .env("AEGON_VK_PW_LOGITS", &lp)
            .env("AEGON_MOE_CACHE_MB", "5")
            .env("AEGON_MOE_RAM_TIER_MB", "64")
            .env("AEGON_MOE_RAM_TIER_RESERVE_MB", "0")
            .env("AEGON_MOE_PREWARM", prewarm_env)
            .env("AEGON_PROFILE", "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            out.status.success(),
            "child {tag} failed:\nstdout:\n{}\nstderr:\n{stderr}",
            String::from_utf8_lossy(&out.stdout),
        );
        if mode == "drop_mid_prewarm" {
            return (Vec::new(), stderr);
        }
        let lb = fs::read(&lp).unwrap();
        let logits = lb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        (logits, stderr)
    };

    let (enabled_l, enabled_err) = run_child("enabled", "enabled", "1");
    let (disabled_l, disabled_err) = run_child("disabled", "disabled", "0");
    let _ = run_child("drop_mid", "drop_mid_prewarm", "1");

    assert!(enabled_err.contains("[aegon-prewarm vk]"), "stderr={enabled_err}");
    assert!(enabled_err.contains("[aegon-prewarm summary]"), "stderr={enabled_err}");
    assert!(enabled_err.contains("active_ms="), "stderr={enabled_err}");
    assert!(enabled_err.contains("prewarm_mb_s="), "stderr={enabled_err}");
    assert!(
        enabled_err.contains("prewarm_status=complete")
            || enabled_err.contains("prewarm_status=cap_reached"),
        "stderr={enabled_err}"
    );
    assert!(disabled_err.contains("prewarm_status=disabled"), "stderr={disabled_err}");

    let diff_bits = enabled_l
        .iter()
        .zip(disabled_l.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(diff_bits, 0, "prewarm enabled vs disabled diff_bits={diff_bits}");

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn fitq_vk_prewarm_wait_populates_and_reports_active_ms() {
    if std::env::var("AEGON_VK_PW_WAIT_CHILD").is_ok() {
        let model_path = std::env::var("AEGON_VK_PW_WAIT_MODEL").unwrap();
        let mode = std::env::var("AEGON_VK_PW_WAIT_MODE").unwrap();
        let ws = WeightSource::open(Path::new(&model_path)).unwrap();
        let model = Arc::new(Qwen4MoeVulkanModel::load(ws, 64).unwrap());
        let mut sess = Qwen4MoeVulkanSession::new(Arc::clone(&model), 64, 2).unwrap();
        assert!(sess.expert_cache.ram_tier.is_some(), "expected T2 active");
        if mode == "env_wait" {
            assert!(
                sess.prewarm_wait_pending(),
                "expected prewarm_wait_pending=true under AEGON_MOE_PREWARM_WAIT=1"
            );
        } else {
            assert!(!sess.prewarm_wait_pending());
            let pw = sess.wait_prewarm_done();
            assert!(!sess.prewarm_wait_pending());
            assert!(
                matches!(
                    pw.status,
                    aegon_core::moe_ram_tier::PrewarmStatus::Complete
                        | aegon_core::moe_ram_tier::PrewarmStatus::CapReached
                ),
                "explicit wait expected Complete or CapReached: {pw:?}"
            );
            assert!(pw.active_ms <= pw.elapsed_ms, "pw={pw:?}");
            assert!(pw.active_mb_per_s() >= 0.0, "pw={pw:?}");
            if model.vk.is_uma {
                assert!(pw.t1_experts > 0, "UMA pw={pw:?}");
                assert!(pw.t2_experts > 0, "UMA pw={pw:?}");
                if let Some(ref bridge) = sess.expert_cache.prewarm_t1_bridge {
                    assert!(
                        bridge.drain_completed().is_empty(),
                        "expected T1 prewarmed slots already reaped by wait_prewarm_done"
                    );
                }
            } else {
                assert_eq!(pw.t1_experts, 0, "dGPU pw={pw:?}");
                assert!(pw.t2_experts > 0, "dGPU pw={pw:?}");
            }
        }

        let prompt: Vec<u32> = (0u32..12u32).map(|i| i % 32).collect();
        sess.prefill_tokens(&prompt).unwrap();
        assert!(
            !sess.prewarm_wait_pending(),
            "expected prewarm_wait_pending cleared before/at turn 1"
        );
        sess.forward_token(7, true).unwrap();

        let pw = sess.prewarm_stats();
        assert!(
            matches!(
                pw.status,
                aegon_core::moe_ram_tier::PrewarmStatus::Complete
                    | aegon_core::moe_ram_tier::PrewarmStatus::CapReached
            ),
            "mode={mode} pw={pw:?}"
        );
        assert!(pw.active_ms <= pw.elapsed_ms, "mode={mode} pw={pw:?}");
        assert!(pw.t2_experts > 0, "mode={mode} pw={pw:?}");
        return;
    }

    let tmp_dir =
        std::env::temp_dir().join(format!("aegon_vk_pw_wait_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let model_path = tmp_dir.join("pw_wait_mp8_fitq.aegon");
    let n_classes = write_synthetic_8class_fitq_model(&model_path);
    assert_eq!(n_classes, 8);

    for (mode, wait_env) in [("env_wait", "1"), ("explicit", "0")] {
        let out = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("qwen4_moe_vk::fitq_tests::fitq_vk_prewarm_wait_populates_and_reports_active_ms")
            .arg("--nocapture")
            .env("AEGON_VK_PW_WAIT_CHILD", "1")
            .env("AEGON_VK_PW_WAIT_MODEL", &model_path)
            .env("AEGON_VK_PW_WAIT_MODE", mode)
            .env("AEGON_MOE_CACHE_MB", "5")
            .env("AEGON_MOE_RAM_TIER_MB", "64")
            .env("AEGON_MOE_RAM_TIER_RESERVE_MB", "0")
            .env("AEGON_MOE_PREWARM", "1")
            .env("AEGON_MOE_PREWARM_WAIT", wait_env)
            .env("AEGON_PROFILE", "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            out.status.success(),
            "child {mode} failed:\nstdout:\n{}\nstderr:\n{stderr}",
            String::from_utf8_lossy(&out.stdout),
        );
        assert!(stderr.contains("[aegon-prewarm vk]"), "mode={mode} stderr={stderr}");
        assert!(stderr.contains("[aegon-prewarm summary]"), "mode={mode} stderr={stderr}");
        assert!(stderr.contains("active_ms="), "mode={mode} stderr={stderr}");
        assert!(stderr.contains("prewarm_mb_s="), "mode={mode} stderr={stderr}");
        assert!(
            stderr.contains("prewarm_status=complete")
                || stderr.contains("prewarm_status=cap_reached"),
            "mode={mode} stderr={stderr}"
        );
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}
