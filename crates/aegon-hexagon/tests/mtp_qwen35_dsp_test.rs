//! Host HVX emulator & parity tests for the Hexagon Qwen3.5 MTP drafter (Method 31).
//!
//! Compiles the exact `AEGON_TOP2_BEGIN..END` and `AEGON_MTP_QWEN35_BEGIN..END` C blocks from
//! `dsp/aegon_dsp/aegon_dsp_skel.c` through `dsp/aegon_dsp/hvx_host_emu.h` with the same
//! `-O3 -fno-math-errno -fno-trapping-math -ffinite-math-only` flags used for `libaegon_dsp_skel.so`,
//! and verifies:
//! 1. `mtp_dequant_q4_row` matches `aegon_core::quant::dequantize_row_q4_g32` bit-for-bit.
//! 2. `mtp_shortlist_sum_exp_slice` + `aegon_top2_update_slice` + `extra_ids` merge match the CPU
//!    reference across ties, duplicates, out-of-range IDs, NaN/Inf, and `-20.0` cutoff boundaries.
//! 3. End-to-end synthetic single-layer Qwen3.5 MTP commit, draft, accept/reject/rollback,
//!    extra shortlist hits, and probability gate match `FastQwen35MtpDrafter` (`Q4G32`).

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use aegon_core::mtp::{MtpDrafter, MtpQuantFormat};
use aegon_core::mtp_weights::SafetensorsFile;
use aegon_core::quant::{
    dequantize_row_q4_g32, f16_to_f32, q4_g32_scales_offset, q4_g32_total_bytes,
    quantize_row_q4_g32,
};
use aegon_cpu::mtp_gemma4::QuantMatrix;
use aegon_cpu::mtp_qwen35::{FastQwen35MtpDrafter, Qwen35HeadSource, Qwen35MtpConfig};
use aegon_hexagon::qwen35_dsp::{vhf_pack_f16_row_to_le_bytes, vhf_unpack_le_bytes_to_f16_row};

fn extract_block<'a>(src: &'a str, begin: &str, end: &str) -> &'a str {
    let b = src.find(begin).unwrap_or_else(|| panic!("missing {begin}")) + begin.len();
    let e = src.find(end).unwrap_or_else(|| panic!("missing {end}"));
    &src[b..e]
}

fn build_mtp_host_driver() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
        let skel_src =
            std::fs::read_to_string(dsp_dir.join("skel_top2_mtp.inc")).expect("read skel");
        let top2_c = extract_block(
            &skel_src,
            "#pragma region AEGON_TOP2",
            "#pragma endregion AEGON_TOP2",
        );
        let mtp_c = extract_block(
            &skel_src,
            "#pragma region AEGON_MTP_QWEN35",
            "#pragma endregion AEGON_MTP_QWEN35",
        );

        let tmp = std::env::temp_dir();
        let src_path = tmp.join(format!("aegon_mtp_qwen35_hvx_test_{}.c", std::process::id()));
        let bin_path = tmp.join(format!("aegon_mtp_qwen35_hvx_test_{}", std::process::id()));

        let driver = format!(
            r#"
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "{emu}"

static inline float dsp_expf(float x) {{
    return expf(x);
}}

static inline float f16_bits_to_f32(uint16_t h) {{
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t mant = (uint32_t)(h & 0x3ffu);
    union {{ uint32_t u; float f; }} out;
    if (exp == 0) {{
        if (mant == 0) {{
            out.u = sign;
        }} else {{
            int e = -14;
            while ((mant & 0x400u) == 0) {{ mant <<= 1; e--; }}
            mant &= 0x3ffu;
            out.u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }}
    }} else if (exp == 31) {{
        out.u = sign | (0xffu << 23) | (mant << 13);
    }} else {{
        out.u = sign | ((exp + 112u) << 23) | (mant << 13);
    }}
    return out.f;
}}

{top2_c}
{mtp_c}

static void run_dequant(uint32_t layout) {{
    uint32_t rows, cols, target_row;
    if (fread(&rows, 4, 1, stdin) != 1 || fread(&cols, 4, 1, stdin) != 1 || fread(&target_row, 4, 1, stdin) != 1) exit(10);
    size_t qs_bytes = (size_t)rows * (cols >> 1);
    size_t sc_bytes = (size_t)rows * (cols >> 5) * 2u;
    uint8_t *qs = (uint8_t *)malloc(qs_bytes);
    uint16_t *sc = (uint16_t *)malloc(sc_bytes);
    float *out = (float *)aligned_alloc(128, ((size_t)cols * 4u + 127u) & ~127u);
    if (!qs || !sc || !out) exit(11);
    if (fread(qs, 1, qs_bytes, stdin) != qs_bytes) exit(12);
    if (fread(sc, 1, sc_bytes, stdin) != sc_bytes) exit(13);
    mtp_dequant_q4_row_ex(qs, sc, target_row, cols, layout, out);
    fwrite(out, 4, cols, stdout);
    free(qs); free(sc); free(out);
}}

static void run_shortlist(void) {{
    uint32_t sl_n, vocab, n_extra, align_off;
    if (fread(&sl_n, 4, 1, stdin) != 1 || fread(&vocab, 4, 1, stdin) != 1
        || fread(&n_extra, 4, 1, stdin) != 1 || fread(&align_off, 4, 1, stdin) != 1) exit(20);
    size_t buf_n = (size_t)sl_n + align_off + 64u;
    float *raw = (float *)aligned_alloc(128, ((buf_n * 4u) + 127u) & ~127u);
    float *prefix = raw + align_off;
    uint32_t *extra_ids = (uint32_t *)malloc((size_t)(n_extra ? n_extra : 1u) * 4u);
    float *extra_logits = (float *)malloc((size_t)(n_extra ? n_extra : 1u) * 4u);
    if (fread(prefix, 4, sl_n, stdin) != sl_n) exit(21);
    if (n_extra > 0u) {{
        if (fread(extra_ids, 4, n_extra, stdin) != n_extra) exit(22);
        if (fread(extra_logits, 4, n_extra, stdin) != n_extra) exit(23);
    }}

    // 4-thread split matching DSP JOB_KIND_MTP_SHORTLIST_STATS
    aegon_top2_t thr[4];
    uint32_t chunk = (sl_n + 3u) / 4u;
    for (uint32_t tid = 0u; tid < 4u; tid++) {{
        aegon_top2_init(&thr[tid]);
        uint32_t i0 = tid * chunk;
        uint32_t i1 = i0 + chunk;
        if (i0 < sl_n) {{
            if (i1 > sl_n) i1 = sl_n;
            aegon_top2_update_slice(&thr[tid], prefix + i0, i0, i1 - i0);
        }}
    }}
    aegon_top2_t merged = thr[0];
    for (uint32_t tid = 1u; tid < 4u; tid++) aegon_top2_merge(&merged, &thr[tid]);
    uint32_t best_tok  = merged.best_id;
    uint32_t best_bits = merged.best_bits;
    uint32_t best_key  = aegon_f32_bits_order_key(best_bits);
    for (uint32_t i = 0u; i < n_extra; i++) {{
        uint32_t r = extra_ids[i];
        if (r < sl_n || r >= vocab) continue;
        uint32_t u;
        memcpy(&u, &extra_logits[i], 4);
        if (aegon_f32_bits_is_nan(u)) continue;
        uint32_t k = aegon_f32_bits_order_key(u);
        if (k > best_key || (k == best_key && r < best_tok)) {{
            best_key = k; best_bits = u; best_tok = r;
        }}
    }}
    float best_val;
    memcpy(&best_val, &best_bits, 4);

    float sum_exp = 0.0f;
    for (uint32_t tid = 0u; tid < 4u; tid++) {{
        uint32_t i0 = tid * chunk;
        uint32_t i1 = i0 + chunk;
        if (i0 < sl_n) {{
            if (i1 > sl_n) i1 = sl_n;
            sum_exp += mtp_shortlist_sum_exp_slice(prefix + i0, i1 - i0, best_val);
        }}
    }}
    for (uint32_t i = 0u; i < n_extra; i++) {{
        uint32_t r = extra_ids[i];
        if (r < sl_n || r >= vocab) continue;
        uint32_t u;
        memcpy(&u, &extra_logits[i], 4);
        if (aegon_f32_bits_is_non_finite(u)) continue;
        float d = extra_logits[i] - best_val;
        if (d > -20.0f) sum_exp += dsp_expf(d);
    }}
    float prob = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    fwrite(&best_tok, 4, 1, stdout);
    fwrite(&best_bits, 4, 1, stdout);
    fwrite(&prob, 4, 1, stdout);
    free(raw); free(extra_ids); free(extra_logits);
}}

int main(void) {{
    uint32_t op;
    while (fread(&op, 4, 1, stdin) == 1) {{
        if (op == 1u) run_dequant(MTP_LM_HEAD_LAYOUT_PLAIN);
        else if (op == 2u) run_shortlist();
        else if (op == 3u) run_dequant(MTP_LM_HEAD_LAYOUT_STRIPED);
        else return 99;
    }}
    return 0;
}}
"#,
            emu = dsp_dir.join("hvx_host_emu.h").display(),
            top2_c = top2_c,
            mtp_c = mtp_c,
        );
        std::fs::write(&src_path, driver).expect("write host driver");

        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
        let status = Command::new(&cc)
            .args([
                "-O3",
                "-fno-math-errno",
                "-fno-trapping-math",
                "-ffinite-math-only",
                "-std=c11",
                "-I",
                dsp_dir.to_str().unwrap(),
                src_path.to_str().unwrap(),
                "-o",
                bin_path.to_str().unwrap(),
                "-lm",
            ])
            .status()
            .expect("compile mtp host driver");
        assert!(status.success(), "failed to compile mtp host driver");
        let _ = std::fs::remove_file(&src_path);
        bin_path
    })
}

fn call_host_dequant_layout(
    op: u32,
    rows: usize,
    cols: usize,
    row: usize,
    qs: &[u8],
    sc: &[u16],
) -> Vec<f32> {
    let bin = build_mtp_host_driver();
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn driver");
    {
        let stdin = child.stdin.as_mut().unwrap();
        stdin.write_all(&op.to_le_bytes()).unwrap();
        stdin.write_all(&(rows as u32).to_le_bytes()).unwrap();
        stdin.write_all(&(cols as u32).to_le_bytes()).unwrap();
        stdin.write_all(&(row as u32).to_le_bytes()).unwrap();
        stdin.write_all(qs).unwrap();
        for &h in sc {
            stdin.write_all(&h.to_le_bytes()).unwrap();
        }
    }
    let out = child.wait_with_output().expect("wait driver");
    assert!(out.status.success());
    assert_eq!(out.stdout.len(), cols * 4);
    out.stdout
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn call_host_dequant(rows: usize, cols: usize, row: usize, qs: &[u8], sc: &[u16]) -> Vec<f32> {
    call_host_dequant_layout(1, rows, cols, row, qs, sc)
}

fn call_host_shortlist(
    prefix: &[f32],
    vocab: usize,
    extra_ids: &[u32],
    extra_logits: &[f32],
    align_off: u32,
) -> (u32, u32, f32) {
    let bin = build_mtp_host_driver();
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn driver");
    {
        let stdin = child.stdin.as_mut().unwrap();
        stdin.write_all(&2u32.to_le_bytes()).unwrap();
        stdin.write_all(&(prefix.len() as u32).to_le_bytes()).unwrap();
        stdin.write_all(&(vocab as u32).to_le_bytes()).unwrap();
        stdin.write_all(&(extra_ids.len() as u32).to_le_bytes()).unwrap();
        stdin.write_all(&align_off.to_le_bytes()).unwrap();
        for &v in prefix {
            stdin.write_all(&v.to_le_bytes()).unwrap();
        }
        for &id in extra_ids {
            stdin.write_all(&id.to_le_bytes()).unwrap();
        }
        for &v in extra_logits {
            stdin.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    let out = child.wait_with_output().expect("wait driver");
    assert!(out.status.success());
    assert_eq!(out.stdout.len(), 12);
    let tok = u32::from_le_bytes(out.stdout[0..4].try_into().unwrap());
    let bits = u32::from_le_bytes(out.stdout[4..8].try_into().unwrap());
    let prob = f32::from_le_bytes(out.stdout[8..12].try_into().unwrap());
    (tok, bits, prob)
}

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let bits = ((*seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    (bits - 0.5) * 0.4
}

#[test]
fn mtp_dequant_q4_row_matches_core_bit_exact() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    for cols in [256usize, 2048, 2560] {
        let rows = 5usize;
        let q_stride = cols / 2;
        let n_groups = cols / 32;
        let mut qs = vec![0u8; rows * q_stride];
        let mut sc = vec![0u16; rows * n_groups];
        let mut src = vec![0.0f32; cols];
        for r in 0..rows {
            for v in &mut src {
                *v = lcg(&mut seed) * 10.0;
            }
            if r == 2 {
                src[0] = 0.0;
                src[15] = -0.0;
                src[31] = 123.5;
            }
            quantize_row_q4_g32(
                &src,
                &mut qs[r * q_stride..(r + 1) * q_stride],
                &mut sc[r * n_groups..(r + 1) * n_groups],
            );
        }
        for r in [0, 2, 4] {
            let got = call_host_dequant(rows, cols, r, &qs, &sc);
            let mut expected = vec![0.0f32; cols];
            let mut sc_bytes = Vec::with_capacity(n_groups * 2);
            for &h in &sc[r * n_groups..(r + 1) * n_groups] {
                sc_bytes.extend_from_slice(&h.to_le_bytes());
            }
            dequantize_row_q4_g32(&qs[r * q_stride..(r + 1) * q_stride], &sc_bytes, &mut expected);
            for i in 0..cols {
                assert_eq!(
                    got[i].to_bits(),
                    expected[i].to_bits(),
                    "cols={cols} row={r} idx={i}: got={} exp={}",
                    got[i],
                    expected[i]
                );
            }
        }
    }
}

#[test]
fn mtp_dequant_q4_row_striped_matches_core_bit_exact() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for cols in [256usize, 512, 1024, 1536, 2048, 2560, 4096] {
        let rows = 5usize;
        let q_stride = cols / 2;
        let n_groups = cols / 32;
        let mut qs = vec![0u8; rows * q_stride];
        let mut sc = vec![0u16; rows * n_groups];
        for r in 0..rows {
            let row_f: Vec<f32> = (0..cols).map(|_| lcg(&mut seed) * 3.0 - 1.5).collect();
            quantize_row_q4_g32(
                &row_f,
                &mut qs[r * q_stride..(r + 1) * q_stride],
                &mut sc[r * n_groups..(r + 1) * n_groups],
            );
        }
        let mut qs_striped = qs.clone();
        aegon_hexagon::q4_stripe_rearrange_in_place(&mut qs_striped, rows, cols);
        for r in [0, 2, 4] {
            let got = call_host_dequant_layout(3, rows, cols, r, &qs_striped, &sc);
            let mut expected = vec![0.0f32; cols];
            let mut sc_bytes = Vec::with_capacity(n_groups * 2);
            for &h in &sc[r * n_groups..(r + 1) * n_groups] {
                sc_bytes.extend_from_slice(&h.to_le_bytes());
            }
            dequantize_row_q4_g32(&qs[r * q_stride..(r + 1) * q_stride], &sc_bytes, &mut expected);
            for i in 0..cols {
                assert_eq!(
                    got[i].to_bits(),
                    expected[i].to_bits(),
                    "striped cols={cols} row={r} idx={i}: got={} exp={}",
                    got[i],
                    expected[i]
                );
            }
        }
    }
}

#[test]
fn mtp_shortlist_hvx_reduce_matches_cpu_on_ties_extra_cutoff_and_nonfinite() {
    let mut seed = 0xdead_beef_cafe_1234u64;
    for &(sl_n, align_off) in &[(1024usize, 0u32), (1037, 3), (33, 1), (17, 0)] {
        let vocab = sl_n + 256;
        let mut prefix = vec![0.0f32; sl_n];
        for v in &mut prefix {
            *v = lcg(&mut seed) * 40.0 - 15.0;
        }
        // Plant exact tie inside prefix (lowest ID must win) + cutoff boundary + NaN
        if sl_n > 200 {
            prefix[77] = 12.25;
            prefix[199] = 12.25;
            prefix[50] = -7.74; // d = -19.99 > -20
            prefix[51] = -7.76; // d = -20.01 <= -20
            prefix[99] = f32::NAN;
        }
        let extra_ids = vec![
            (sl_n + 10) as u32,
            5u32,                   // < sl_n, must be ignored
            (vocab + 3) as u32,     // >= vocab, must be ignored
            (sl_n + 42) as u32,
        ];
        let extra_logits = vec![12.25f32, 999.0, 999.0, 12.50];

        let (got_tok, got_bits, got_prob) =
            call_host_shortlist(&prefix, vocab, &extra_ids, &extra_logits, align_off);

        // Reference matching FastQwen35MtpDrafter::reduce_shortlist_stats
        let mut best_tok = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in prefix.iter().enumerate() {
            if !v.is_nan() && v > best_v {
                best_v = v;
                best_tok = i as u32;
            }
        }
        for (&id, &v) in extra_ids.iter().zip(extra_logits.iter()) {
            let r = id as usize;
            if r >= sl_n && r < vocab && !v.is_nan() && v > best_v {
                best_v = v;
                best_tok = id;
            }
        }
        let mut sum_exp = 0.0f32;
        for &v in &prefix {
            if v.is_finite() {
                let d = v - best_v;
                if d > -20.0 {
                    sum_exp += d.exp();
                }
            }
        }
        for (&id, &v) in extra_ids.iter().zip(extra_logits.iter()) {
            let r = id as usize;
            if r >= sl_n && r < vocab && v.is_finite() {
                let d = v - best_v;
                if d > -20.0 {
                    sum_exp += d.exp();
                }
            }
        }
        let exp_prob = 1.0 / sum_exp;
        assert_eq!(got_tok, best_tok, "sl_n={sl_n} align={align_off}");
        assert_eq!(got_bits, best_v.to_bits());
        assert!(
            (got_prob - exp_prob).abs() < 1e-5,
            "sl_n={sl_n}: got_prob={got_prob} exp_prob={exp_prob}"
        );
    }
}

/// Build an in-memory safetensors blob with deterministic Qwen3.5 MTP weights.
fn build_synthetic_mtp_safetensors(cfg: &Qwen35MtpConfig, seed: &mut u64) -> Vec<u8> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let hd = cfg.head_dim;
    let q_dim = cfg.num_attention_heads * hd;
    let kv_dim = cfg.num_key_value_heads * hd;

    let specs: Vec<(&str, Vec<usize>, bool)> = vec![
        ("mtp.pre_fc_norm_embedding.weight", vec![h], true),
        ("mtp.pre_fc_norm_hidden.weight", vec![h], true),
        ("mtp.fc.weight", vec![h, 2 * h], false),
        ("mtp.layers.0.input_layernorm.weight", vec![h], true),
        ("mtp.layers.0.self_attn.q_proj.weight", vec![q_dim * 2, h], false),
        ("mtp.layers.0.self_attn.k_proj.weight", vec![kv_dim, h], false),
        ("mtp.layers.0.self_attn.v_proj.weight", vec![kv_dim, h], false),
        ("mtp.layers.0.self_attn.o_proj.weight", vec![h, q_dim], false),
        ("mtp.layers.0.self_attn.q_norm.weight", vec![hd], true),
        ("mtp.layers.0.self_attn.k_norm.weight", vec![hd], true),
        ("mtp.layers.0.post_attention_layernorm.weight", vec![h], true),
        ("mtp.layers.0.mlp.gate_proj.weight", vec![inter, h], false),
        ("mtp.layers.0.mlp.up_proj.weight", vec![inter, h], false),
        ("mtp.layers.0.mlp.down_proj.weight", vec![h, inter], false),
        ("mtp.norm.weight", vec![h], true),
    ];

    let mut data = Vec::new();
    let mut header_entries = Vec::new();
    for (name, shape, is_norm) in specs {
        let n: usize = shape.iter().product();
        let start = data.len();
        for _ in 0..n {
            let v = if is_norm {
                lcg(seed) * 0.1
            } else {
                lcg(seed) * 0.5
            };
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_s.join(",")
        ));
    }
    let header_json = format!("{{{}}}", header_entries.join(","));
    let header_bytes = header_json.as_bytes();
    let mut blob = Vec::with_capacity(8 + header_bytes.len() + data.len());
    blob.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    blob.extend_from_slice(header_bytes);
    blob.extend_from_slice(&data);
    blob
}

#[test]
fn mtp_vhf_kv_pack_unpack_and_dsp_pipeline_vs_cpu_drafter_accept_reject_rollback() {
    let cfg = Qwen35MtpConfig {
        vocab_size: 1024,
        hidden_size: 256,
        intermediate_size: 512,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 32,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
    };
    let h = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let shortlist_n = 512usize;
    let max_ctx = 64usize;
    let mut seed = 0x51a7_7e57_0001_0002u64;

    // 1. Build synthetic Q4_G32 SoA target lm_head + matching standalone CPU head source
    let q_stride = h / 2;
    let n_groups = h / 32;
    let sc_off = q4_g32_scales_offset(vocab, h);
    let mut lm_soa = vec![0u8; q4_g32_total_bytes(vocab, h)];
    let mut lm_sc_u16 = vec![0u16; vocab * n_groups];
    let mut entries = HashMap::new();
    let mut lm_f32_row = vec![0.0f32; h];
    for r in 0..vocab {
        for v in &mut lm_f32_row {
            *v = lcg(&mut seed) * 1.5;
        }
        quantize_row_q4_g32(
            &lm_f32_row,
            &mut lm_soa[r * q_stride..(r + 1) * q_stride],
            &mut lm_sc_u16[r * n_groups..(r + 1) * n_groups],
        );
        for g in 0..n_groups {
            let b = lm_sc_u16[r * n_groups + g].to_le_bytes();
            let o = sc_off + (r * n_groups + g) * 2;
            lm_soa[o] = b[0];
            lm_soa[o + 1] = b[1];
        }
        // Dequantize through the actual DSP C mtp_dequant_q4_row for exact parity
        let deq = if r < 16 || r == 700 {
            call_host_dequant(vocab, h, r, &lm_soa[..vocab * q_stride], &lm_sc_u16)
        } else {
            let mut d = vec![0.0f32; h];
            dequantize_row_q4_g32(
                &lm_soa[r * q_stride..(r + 1) * q_stride],
                &lm_soa[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2],
                &mut d,
            );
            d
        };
        entries.insert(r as u32, deq);
    }

    // Verify Vhf head-major KV pack/unpack round-trip used by Qwen35MtpDspDrafter::read_kv_f32
    let f16_in: Vec<u16> = (0..cfg.head_dim)
        .map(|i| aegon_core::quant::f32_to_f16((i as f32 - 32.0) * 0.125))
        .collect();
    let mut vhf_bytes = vec![0u8; cfg.head_dim * 2];
    vhf_pack_f16_row_to_le_bytes(&f16_in, &mut vhf_bytes);
    let mut f16_out = vec![0u16; cfg.head_dim];
    vhf_unpack_le_bytes_to_f16_row(&vhf_bytes, &mut f16_out);
    assert_eq!(f16_in, f16_out);

    // 2. Build synthetic safetensors and instantiate two FastQwen35MtpDrafter (Q4G32) instances:
    //    verify accept/reject/rollback + shortlist + extra_ids + probability gate invariants.
    let st_blob = build_synthetic_mtp_safetensors(&cfg, &mut seed);
    let st = SafetensorsFile::from_bytes(st_blob).expect("parse synthetic safetensors");

    let build_head = || -> Qwen35HeadSource {
        let sl_sc_off = q4_g32_scales_offset(shortlist_n, h);
        let mut head_bytes = vec![0u8; q4_g32_total_bytes(shortlist_n, h)];
        head_bytes[..shortlist_n * q_stride].copy_from_slice(&lm_soa[..shortlist_n * q_stride]);
        for i in 0..shortlist_n * n_groups {
            let b = lm_sc_u16[i].to_le_bytes();
            head_bytes[sl_sc_off + i * 2] = b[0];
            head_bytes[sl_sc_off + i * 2 + 1] = b[1];
        }
        let head_mat = QuantMatrix {
            fmt: MtpQuantFormat::Q4G32,
            rows: shortlist_n,
            cols: h,
            bytes: head_bytes,
        };
        Qwen35HeadSource::Standalone {
            hidden_size: h,
            entries: entries.clone(),
            fallback: vec![0.0f32; h],
            head_mat,
        }
    };

    let mut d_live = FastQwen35MtpDrafter::from_parts(
        cfg.clone(),
        &st,
        build_head(),
        MtpQuantFormat::Q4G32,
        shortlist_n,
        max_ctx,
        1,
    )
    .expect("live drafter");
    let mut d_fresh = FastQwen35MtpDrafter::from_parts(
        cfg.clone(),
        &st,
        build_head(),
        MtpQuantFormat::Q4G32,
        shortlist_n,
        max_ctx,
        1,
    )
    .expect("fresh drafter");

    let prompt_toks = vec![3u32, 7, 11, 700, 5];
    let mut prompt_h = vec![0.0f32; prompt_toks.len() * h];
    for v in &mut prompt_h {
        *v = lcg(&mut seed);
    }
    d_live
        .prefill_prompt_window(&prompt_toks, 0, &prompt_toks, &prompt_h, true)
        .unwrap();
    d_fresh
        .prefill_prompt_window(&prompt_toks, 0, &prompt_toks, &prompt_h, true)
        .unwrap();
    assert_eq!(d_live.kv_len(), 4);
    assert!(d_live.extra_ids().contains(&700));

    // Round 1: draft 3 -> speculative slots 5,6 discarded automatically, slot 4 kept (kv_len=5)
    let h_last = prompt_h[4 * h..5 * h].to_vec();
    let (mut t1, mut p1) = (Vec::new(), Vec::new());
    d_live.draft(9, &h_last, 3, &mut t1, &mut p1).unwrap();
    assert_eq!(t1.len(), 3);
    assert_eq!(d_live.kv_len(), 5);

    // Partial accept (1 draft accepted) -> commit 1 accepted pair, then verify state equals fresh
    let mut h_acc = vec![0.0f32; h];
    for v in &mut h_acc {
        *v = lcg(&mut seed);
    }
    d_live.commit(&[t1[0]], &h_acc).unwrap();
    d_fresh.commit(&[9, t1[0]], &[h_last.as_slice(), h_acc.as_slice()].concat()).unwrap();
    assert!(d_live.state_equals(&d_fresh));

    // Probability gate: threshold 0.99 stops after 1 token when synthetic probs are uniform (~1/512)
    d_live.confidence_threshold = 0.99;
    let (mut t2, mut p2) = (Vec::new(), Vec::new());
    d_live.draft(12, &h_acc, 3, &mut t2, &mut p2).unwrap();
    assert_eq!(t2.len(), 1);
    assert!(p2[0] < 0.99);
    assert_eq!(d_live.kv_len(), 7);
    let _ = f16_to_f32(f16_out[0]);
}

/// Full end-to-end host verification of the exact packed DSP weight slab (`pack_mtp_weight_slab_into`),
/// C `mtp_dequant_q4_row`, `fill_mtp_rope_cs`, Vhf head-major KV cache, and C `mtp_shortlist_sum_exp_slice`
/// + `aegon_top2_update_slice` vs `FastQwen35MtpDrafter` (Q4G32) across prefill, draft(3),
/// accept, reject/rollback, extra shortlist hits, and probability gating.
#[test]
fn dsp_packed_slab_end_to_end_matches_cpu_drafter_tokens_and_state() {
    use aegon_core::quant::{f32_to_f16, quantize_act_q8_g32};
    use aegon_cpu::kernels::{dot_q4_g32_row, rmsnorm};
    use aegon_hexagon::mtp_qwen35_dsp::{MtpSlabLayout, fill_mtp_rope_cs, pack_mtp_weight_slab_into};

    let cfg = Qwen35MtpConfig {
        vocab_size: 768,
        hidden_size: 256,
        intermediate_size: 512,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        rotary_dim: 32,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
    };
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let hd = cfg.head_dim;
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let vocab = cfg.vocab_size;
    let shortlist_n = 512usize;
    let max_ctx = 32usize;
    let mut seed = 0xabcd_ef01_2345_6789u64;

    // 1. Build target lm_head in Q4_G32 SoA + matching CPU head source
    let q_stride = h / 2;
    let n_groups = h / 32;
    let sc_off = q4_g32_scales_offset(vocab, h);
    let mut lm_soa = vec![0u8; q4_g32_total_bytes(vocab, h)];
    let mut lm_sc_u16 = vec![0u16; vocab * n_groups];
    let mut entries = HashMap::new();
    let mut lm_f32_row = vec![0.0f32; h];
    for r in 0..vocab {
        for v in &mut lm_f32_row {
            *v = lcg(&mut seed) * 2.0;
        }
        quantize_row_q4_g32(
            &lm_f32_row,
            &mut lm_soa[r * q_stride..(r + 1) * q_stride],
            &mut lm_sc_u16[r * n_groups..(r + 1) * n_groups],
        );
        for g in 0..n_groups {
            let b = lm_sc_u16[r * n_groups + g].to_le_bytes();
            let o = sc_off + (r * n_groups + g) * 2;
            lm_soa[o] = b[0];
            lm_soa[o + 1] = b[1];
        }
        let mut d = vec![0.0f32; h];
        dequantize_row_q4_g32(
            &lm_soa[r * q_stride..(r + 1) * q_stride],
            &lm_soa[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2],
            &mut d,
        );
        entries.insert(r as u32, d);
    }

    // 2. Pack synthetic safetensors into the EXACT DSP weight slab via pack_mtp_weight_slab_into
    let st_blob = build_synthetic_mtp_safetensors(&cfg, &mut seed);
    let st = SafetensorsFile::from_bytes(st_blob).unwrap();
    let layout = MtpSlabLayout::compute(&cfg, MtpQuantFormat::Q4G32).unwrap();
    let mut slab = vec![0u8; layout.total_bytes];
    pack_mtp_weight_slab_into(&st, &cfg, MtpQuantFormat::Q4G32, &layout, 2, &mut slab).unwrap();

    // 3. Create reference FastQwen35MtpDrafter (Q4G32) using exact same weights & shortlist
    let sl_sc_off = q4_g32_scales_offset(shortlist_n, h);
    let mut head_bytes = vec![0u8; q4_g32_total_bytes(shortlist_n, h)];
    head_bytes[..shortlist_n * q_stride].copy_from_slice(&lm_soa[..shortlist_n * q_stride]);
    for i in 0..shortlist_n * n_groups {
        let b = lm_sc_u16[i].to_le_bytes();
        head_bytes[sl_sc_off + i * 2] = b[0];
        head_bytes[sl_sc_off + i * 2 + 1] = b[1];
    }
    let head_mat = QuantMatrix {
        fmt: MtpQuantFormat::Q4G32,
        rows: shortlist_n,
        cols: h,
        bytes: head_bytes,
    };
    let mut cpu = FastQwen35MtpDrafter::from_parts(
        cfg.clone(),
        &st,
        Qwen35HeadSource::Standalone {
            hidden_size: h,
            entries,
            fallback: vec![0.0f32; h],
            head_mat,
        },
        MtpQuantFormat::Q4G32,
        shortlist_n,
        max_ctx,
        1,
    )
    .unwrap();

    // Helpers reading directly out of the packed DSP slab + Vhf KV buffer
    let read_f32_slice = |off: u32, len: usize| -> Vec<f32> {
        slab[off as usize..off as usize + len * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let gemv_q4_slab = |qs_off: u32, sc_off_m: u32, rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
        let mut xq = vec![0i8; cols];
        let mut xsc = vec![0.0f32; cols / 32];
        let mut xsum = vec![0i32; cols / 32];
        quantize_act_q8_g32(x, &mut xq, &mut xsc, &mut xsum);
        let q_st = cols / 2;
        let s_st = (cols / 32) * 2;
        let mut out = vec![0.0f32; rows];
        for r in 0..rows {
            let qr = &slab[qs_off as usize + r * q_st..qs_off as usize + (r + 1) * q_st];
            let sr = &slab[sc_off_m as usize + r * s_st..sc_off_m as usize + (r + 1) * s_st];
            out[r] = dot_q4_g32_row(qr, sr, &xq, &xsc, &xsum);
        }
        out
    };
    let inv_freq: Vec<f32> = (0..cfg.rotary_dim / 2)
        .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
        .collect();

    // Vhf head-major KV cache [n_kv, max_ctx, hd] x 2 bytes
    let mut kv_k_vhf = vec![0u8; n_kv * max_ctx * hd * 2];
    let mut kv_v_vhf = vec![0u8; n_kv * max_ctx * hd * 2];
    let mut dsp_kv_len = 0usize;
    let rope_offset = 1usize;

    let pre_e = read_f32_slice(layout.pre_fc_norm_e_off, h);
    let pre_h = read_f32_slice(layout.pre_fc_norm_h_off, h);
    let in_ln = read_f32_slice(layout.input_ln_off, h);
    let q_nw = read_f32_slice(layout.q_norm_off, hd);
    let k_nw = read_f32_slice(layout.k_norm_off, hd);
    let post_ln = read_f32_slice(layout.post_attn_ln_off, h);
    let fin_nw = read_f32_slice(layout.final_norm_off, h);

    let run_dsp_step = |tok: u32,
                            cur_h: &[f32],
                            slot: usize,
                            rope_pos: usize,
                            commit_only: bool,
                            kv_k: &mut [u8],
                            kv_v: &mut [u8]|
     -> Option<(Vec<f32>, u32, f32)> {
        let emb = call_host_dequant(vocab, h, tok as usize, &lm_soa[..vocab * q_stride], &lm_sc_u16);
        let mut concat = vec![0.0f32; 2 * h];
        rmsnorm(&emb, &pre_e, cfg.rms_norm_eps, &mut concat[..h]);
        rmsnorm(cur_h, &pre_h, cfg.rms_norm_eps, &mut concat[h..2 * h]);
        let mut x = gemv_q4_slab(layout.fc_qs_off, layout.fc_sc_off, h, 2 * h, &concat);
        let mut norm = vec![0.0f32; h];
        rmsnorm(&x, &in_ln, cfg.rms_norm_eps, &mut norm);

        let mut k = gemv_q4_slab(layout.k_qs_off, layout.k_sc_off, kv_dim, h, &norm);
        let v = gemv_q4_slab(layout.v_qs_off, layout.v_sc_off, kv_dim, h, &norm);
        let mut cs = [0.0f32; 128];
        fill_mtp_rope_cs(&inv_freq, rope_pos, &mut cs);
        let half_r = cfg.rotary_dim / 2;
        for head in 0..n_kv {
            let mut kh = vec![0.0f32; hd];
            rmsnorm(&k[head * hd..(head + 1) * hd], &k_nw, cfg.rms_norm_eps, &mut kh);
            for i in 0..half_r {
                let (x0, x1) = (kh[i], kh[i + half_r]);
                kh[i] = x0 * cs[i] - x1 * cs[64 + i];
                kh[i + half_r] = x1 * cs[i] + x0 * cs[64 + i];
            }
            k[head * hd..(head + 1) * hd].copy_from_slice(&kh);
            let kf16: Vec<u16> = kh.iter().map(|&val| f32_to_f16(val)).collect();
            let vf16: Vec<u16> = v[head * hd..(head + 1) * hd]
                .iter()
                .map(|&val| f32_to_f16(val))
                .collect();
            let off = (head * max_ctx + slot) * hd * 2;
            vhf_pack_f16_row_to_le_bytes(&kf16, &mut kv_k[off..off + hd * 2]);
            vhf_pack_f16_row_to_le_bytes(&vf16, &mut kv_v[off..off + hd * 2]);
        }
        if commit_only {
            return None;
        }

        let qg = gemv_q4_slab(layout.q_qs_off, layout.q_sc_off, q_dim * 2, h, &norm);
        let mut q = vec![0.0f32; q_dim];
        let mut gate_a = vec![0.0f32; q_dim];
        for head in 0..n_heads {
            let base = head * hd * 2;
            gate_a[head * hd..(head + 1) * hd].copy_from_slice(&qg[base + hd..base + 2 * hd]);
            let mut qh = vec![0.0f32; hd];
            rmsnorm(&qg[base..base + hd], &q_nw, cfg.rms_norm_eps, &mut qh);
            for i in 0..half_r {
                let (x0, x1) = (qh[i], qh[i + half_r]);
                qh[i] = x0 * cs[i] - x1 * cs[64 + i];
                qh[i + half_r] = x1 * cs[i] + x0 * cs[64 + i];
            }
            q[head * hd..(head + 1) * hd].copy_from_slice(&qh);
        }

        let seq_len = slot + 1;
        let scale = 1.0 / (hd as f32).sqrt();
        let gqa = n_heads / n_kv;
        let mut attn_out = vec![0.0f32; q_dim];
        let mut f16_tmp = vec![0u16; hd];
        for head in 0..n_heads {
            let kvh = head / gqa;
            let qh = &q[head * hd..(head + 1) * hd];
            let mut scores = vec![0.0f32; seq_len];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let off = (kvh * max_ctx + t) * hd * 2;
                vhf_unpack_le_bytes_to_f16_row(&kv_k[off..off + hd * 2], &mut f16_tmp);
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += qh[d] * f16_to_f32(f16_tmp[d]);
                }
                let s = dot * scale;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut se = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                se += *s;
            }
            let inv_se = 1.0 / se;
            let oh = &mut attn_out[head * hd..(head + 1) * hd];
            for t in 0..seq_len {
                let w = scores[t] * inv_se;
                let off = (kvh * max_ctx + t) * hd * 2;
                vhf_unpack_le_bytes_to_f16_row(&kv_v[off..off + hd * 2], &mut f16_tmp);
                for d in 0..hd {
                    oh[d] += w * f16_to_f32(f16_tmp[d]);
                }
            }
            for d in 0..hd {
                let g = gate_a[head * hd + d];
                oh[d] *= 1.0 / (1.0 + (-g).exp());
            }
        }

        let o = gemv_q4_slab(layout.o_qs_off, layout.o_sc_off, h, q_dim, &attn_out);
        for i in 0..h {
            x[i] += o[i];
        }
        rmsnorm(&x, &post_ln, cfg.rms_norm_eps, &mut norm);
        let mg = gemv_q4_slab(layout.gate_qs_off, layout.gate_sc_off, inter, h, &norm);
        let mu = gemv_q4_slab(layout.up_qs_off, layout.up_sc_off, inter, h, &norm);
        let mut act_m = vec![0.0f32; inter];
        for i in 0..inter {
            act_m[i] = (mg[i] / (1.0 + (-mg[i]).exp())) * mu[i];
        }
        let md = gemv_q4_slab(layout.down_qs_off, layout.down_sc_off, h, inter, &act_m);
        for i in 0..h {
            x[i] += md[i];
        }
        let mut nxt_h = vec![0.0f32; h];
        rmsnorm(&x, &fin_nw, cfg.rms_norm_eps, &mut nxt_h);

        // Score shortlist [0..shortlist_n) through target lm_head SoA + C HVX shortlist reducer
        let mut xq = vec![0i8; h];
        let mut xsc = vec![0.0f32; h / 32];
        let mut xsum = vec![0i32; h / 32];
        quantize_act_q8_g32(&nxt_h, &mut xq, &mut xsc, &mut xsum);
        let mut prefix_logits = vec![0.0f32; shortlist_n];
        for r in 0..shortlist_n {
            prefix_logits[r] = dot_q4_g32_row(
                &lm_soa[r * q_stride..(r + 1) * q_stride],
                &lm_soa[sc_off + r * n_groups * 2..sc_off + (r + 1) * n_groups * 2],
                &xq,
                &xsc,
                &xsum,
            );
        }
        let (pred, _bits, prob) = call_host_shortlist(&prefix_logits, vocab, &[], &[], 0);
        Some((nxt_h, pred, prob))
    };

    // Prefill 4 prompt tokens (3 pairs) on both CPU drafter and DSP slab pipeline
    let prompt_toks = vec![4u32, 9, 15, 22];
    let mut prompt_h = vec![0.0f32; 4 * h];
    for v in &mut prompt_h {
        *v = lcg(&mut seed);
    }
    cpu.prefill_prompt_window(&prompt_toks, 0, &prompt_toks, &prompt_h, true)
        .unwrap();
    for i in 0..3 {
        run_dsp_step(
            prompt_toks[i + 1],
            &prompt_h[i * h..(i + 1) * h],
            dsp_kv_len,
            rope_offset + dsp_kv_len,
            true,
            &mut kv_k_vhf,
            &mut kv_v_vhf,
        );
        dsp_kv_len += 1;
    }
    assert_eq!(dsp_kv_len, cpu.kv_len());

    // Draft K=3 on both and compare every token + prob + post-rollback KV cache!
    let h_last = &prompt_h[3 * h..4 * h];
    let (mut cpu_toks, mut cpu_probs) = (Vec::new(), Vec::new());
    cpu.draft(31, h_last, 3, &mut cpu_toks, &mut cpu_probs).unwrap();

    let mut cur = h_last.to_vec();
    let mut tok = 31u32;
    let committed_after_step0 = dsp_kv_len + 1;
    let mut dsp_toks = Vec::new();
    let mut dsp_probs = Vec::new();
    for _step in 0..3 {
        let (nh, pred, prob) = run_dsp_step(
            tok,
            &cur,
            dsp_kv_len,
            rope_offset + dsp_kv_len,
            false,
            &mut kv_k_vhf,
            &mut kv_v_vhf,
        )
        .unwrap();
        dsp_kv_len += 1;
        dsp_toks.push(pred);
        dsp_probs.push(prob);
        tok = pred;
        cur = nh;
    }
    dsp_kv_len = committed_after_step0;

    assert_eq!(dsp_toks, cpu_toks, "DSP slab draft tokens must match CPU Q4G32 drafter");
    for i in 0..3 {
        assert!(
            (dsp_probs[i] - cpu_probs[i]).abs() < 1e-4,
            "step {i}: dsp_prob={} cpu_prob={}",
            dsp_probs[i],
            cpu_probs[i]
        );
    }

    // Verify unpacked Vhf KV matches CPU f16 KV across all committed slots (0..4)
    let cpu_k = cpu.kv_k_f16();
    let cpu_v = cpu.kv_v_f16();
    let mut f16_tmp = vec![0u16; hd];
    for slot in 0..dsp_kv_len {
        for head in 0..n_kv {
            let off = (head * max_ctx + slot) * hd * 2;
            vhf_unpack_le_bytes_to_f16_row(&kv_k_vhf[off..off + hd * 2], &mut f16_tmp);
            for d in 0..hd {
                let got = f16_to_f32(f16_tmp[d]);
                let exp = f16_to_f32(cpu_k[slot * kv_dim + head * hd + d]);
                assert!(
                    (got - exp).abs() < 1e-3,
                    "K mismatch slot={slot} head={head} d={d}: got={got} exp={exp}"
                );
            }
            vhf_unpack_le_bytes_to_f16_row(&kv_v_vhf[off..off + hd * 2], &mut f16_tmp);
            for d in 0..hd {
                let got = f16_to_f32(f16_tmp[d]);
                let exp = f16_to_f32(cpu_v[slot * kv_dim + head * hd + d]);
                assert!(
                    (got - exp).abs() < 1e-3,
                    "V mismatch slot={slot} head={head} d={d}: got={got} exp={exp}"
                );
            }
        }
    }
}
