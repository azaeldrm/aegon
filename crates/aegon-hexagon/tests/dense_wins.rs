use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use aegon_core::weights::interior_page_range;
use aegon_hexagon::{DspTop2, resolve_top2_softcap};

fn softcap_ref(v: f32, cap: f32) -> f32 {
    let inv_cap = 1.0 / cap;
    let x = v * inv_cap;
    let th = if x >= 4.97 {
        1.0
    } else if x <= -4.97 {
        -1.0
    } else {
        let x2 = x * x;
        x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))
            / (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)))
    };
    cap * th
}

fn cpu_argmax_ref(logits: &[f32], cap: f32) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        let sv = if cap > 0.0 { softcap_ref(v, cap) } else { v };
        if sv > best_v {
            best_v = sv;
            best_i = i;
        }
    }
    best_i as u32
}

/// Independent pure-Rust bit-exact scalar oracle for `DspTop2`.
fn scalar_top2_ref(bits_slice: &[u32]) -> DspTop2 {
    let is_nf = |u: u32| (u & 0x7f80_0000) == 0x7f80_0000;
    let is_nan = |u: u32| (u & 0x7fff_ffff) > 0x7f80_0000;
    let order_key = |mut u: u32| {
        if u == 0x8000_0000 {
            u = 0;
        }
        if (u & 0x8000_0000) != 0 {
            !u
        } else {
            u ^ 0x8000_0000
        }
    };
    let mut best_id = 0u32;
    let mut best_bits = 0xff80_0000u32;
    let mut kb = order_key(best_bits);
    let mut sec_id = u32::MAX;
    let mut sec_bits = 0xff80_0000u32;
    let mut ks = order_key(sec_bits);
    let mut flags = 0u32;

    for (i, &u) in bits_slice.iter().enumerate() {
        if is_nf(u) {
            flags |= 1;
            if is_nan(u) {
                continue;
            }
        }
        let k = order_key(u);
        if k > ks {
            if k > kb {
                if best_bits != 0xff80_0000 {
                    sec_id = best_id;
                    sec_bits = best_bits;
                    ks = kb;
                }
                best_id = i as u32;
                best_bits = u;
                kb = k;
            } else if k < kb {
                sec_id = i as u32;
                sec_bits = u;
                ks = k;
            }
        }
    }
    DspTop2 {
        best_id,
        best_bits,
        second_id: sec_id,
        second_bits: sec_bits,
        flags,
        reserved: 0,
    }
}

/// Extract the exact `AEGON_TOP2_BEGIN .. AEGON_TOP2_END` C implementation from `skel_top2_mtp.inc`
/// and compile it through the host HVX emulator (`dsp/aegon_dsp/hvx_host_emu.h`) with the exact
/// `-O3 -fno-math-errno -fno-trapping-math -ffinite-math-only` flags used for `libaegon_dsp_skel.so`.
fn build_top2_host_driver() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dsp_dir = manifest_dir.join("../../dsp/aegon_dsp");
        let skel_path = dsp_dir.join("skel_top2_mtp.inc");
        let skel_src = std::fs::read_to_string(&skel_path).expect("read skel_top2_mtp.inc");
        let begin_marker = "#pragma region AEGON_TOP2";
        let end_marker = "#pragma endregion AEGON_TOP2";
        let begin = skel_src
            .find(begin_marker)
            .expect("missing #pragma region AEGON_TOP2")
            + begin_marker.len();
        let end = skel_src
            .find(end_marker)
            .expect("missing #pragma endregion AEGON_TOP2");
        let top2_c = &skel_src[begin..end];

        let tmp_dir = std::env::temp_dir();
        let src_path = tmp_dir.join(format!("aegon_top2_hvx_test_{}.c", std::process::id()));
        let bin_path = tmp_dir.join(format!("aegon_top2_hvx_test_{}", std::process::id()));

        let driver = format!(
            r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hvx_host_emu.h"

{top2_c}

int main(void) {{
    // Binary protocol: repeated queries:
    //   u32 batch (0 => EOF), u32 rows, u32 n_threads, u32 tile_rows, u32 misalign_elems
    //   followed by batch * rows u32 raw IEEE-754 float bits.
    // Output per query: batch * aegon_top2_t (24 bytes each).
    for (;;) {{
        uint32_t hdr[5];
        if (fread(hdr, sizeof(uint32_t), 5, stdin) != 5) break;
        uint32_t batch = hdr[0];
        uint32_t rows = hdr[1];
        uint32_t nt = hdr[2];
        uint32_t tile_rows = hdr[3];
        uint32_t misalign = hdr[4];
        if (batch == 0u) break;
        if (batch > AEGON_TOP2_MAX_B || nt == 0u || nt > 4u || tile_rows == 0u || misalign > 63u) return 2;

        size_t total = (size_t)batch * (size_t)rows;
        float *buf = (float *)malloc(total * sizeof(float));
        if (!buf) return 3;
        if (fread(buf, sizeof(float), total, stdin) != total) return 4;

        // Staging buffer with 128B base alignment + controlled misalign offset to exercise both
        // aligned and unaligned HVX loads and exact slice boundaries.
        size_t stage_elems = (size_t)tile_rows + 128u;
        float *stage_raw = NULL;
        if (posix_memalign((void **)&stage_raw, 128, stage_elems * sizeof(float)) != 0) return 6;

        aegon_top2_t thr[4][AEGON_TOP2_MAX_B];
        for (uint32_t tid = 0u; tid < nt; tid++) {{
            for (uint32_t t = 0u; t < batch; t++) aegon_top2_init(&thr[tid][t]);
            uint32_t chunk = (rows + nt - 1u) / nt;
            uint32_t r0 = tid * chunk;
            uint32_t r1 = r0 + chunk;
            if (r0 >= rows) continue;
            if (r1 > rows) r1 = rows;
            for (uint32_t r_cur = r0; r_cur < r1; ) {{
                uint32_t take = r1 - r_cur;
                if (take > tile_rows) take = tile_rows;
                for (uint32_t t = 0u; t < batch; t++) {{
                    // Fill guard sentinel (+Inf) around the active slice so any OOB read is caught!
                    uint32_t sentinel = 0x7f800000u;
                    for (size_t s = 0; s < stage_elems; s++) memcpy(stage_raw + s, &sentinel, 4);
                    float *slice = stage_raw + misalign;
                    memcpy(slice, buf + (size_t)t * rows + r_cur, (size_t)take * sizeof(float));
                    aegon_top2_update_slice(&thr[tid][t], slice, r_cur, take);
                }}
                r_cur += take;
            }}
        }}

        aegon_top2_t out[AEGON_TOP2_MAX_B];
        for (uint32_t t = 0u; t < batch; t++) {{
            aegon_top2_t merged = thr[0][t];
            for (uint32_t tid = 1u; tid < nt; tid++) {{
                aegon_top2_merge(&merged, &thr[tid][t]);
            }}
            out[t] = merged;
        }}
        if (fwrite(out, sizeof(aegon_top2_t), batch, stdout) != batch) return 5;
        free(stage_raw);
        free(buf);
    }}
    return 0;
}}
"#
        );

        std::fs::write(&src_path, driver).expect("write top2 HVX test C file");
        let status = Command::new("cc")
            .args([
                "-O3",
                "-fno-math-errno",
                "-fno-trapping-math",
                "-ffinite-math-only",
                "-Wall",
                "-Wextra",
                "-Werror",
            ])
            .arg("-I")
            .arg(&dsp_dir)
            .arg(&src_path)
            .arg("-o")
            .arg(&bin_path)
            .status()
            .expect("invoke cc");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success(), "compiling C HVX top2 driver failed");
        bin_path
    })
}

fn run_c_top2_batch(
    queries: &[(usize, usize, usize, usize, usize, Vec<u32>)],
) -> Vec<Vec<DspTop2>> {
    let bin = build_top2_host_driver();
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn top2 HVX driver");

    {
        let mut stdin = child.stdin.take().unwrap();
        for (batch, rows, nt, tile_rows, misalign, bits) in queries {
            assert_eq!(bits.len(), batch * rows);
            stdin.write_all(&(*batch as u32).to_le_bytes()).unwrap();
            stdin.write_all(&(*rows as u32).to_le_bytes()).unwrap();
            stdin.write_all(&(*nt as u32).to_le_bytes()).unwrap();
            stdin.write_all(&(*tile_rows as u32).to_le_bytes()).unwrap();
            stdin.write_all(&(*misalign as u32).to_le_bytes()).unwrap();
            for &b in bits {
                stdin.write_all(&b.to_le_bytes()).unwrap();
            }
        }
        for _ in 0..5 {
            stdin.write_all(&0u32.to_le_bytes()).unwrap();
        }
    }

    let output = child.wait_with_output().expect("wait top2 HVX driver");
    assert!(
        output.status.success(),
        "top2 HVX driver failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let mut cur = 0usize;
    let mut res = Vec::with_capacity(queries.len());
    for (batch, _, _, _, _, _) in queries {
        let mut row = Vec::with_capacity(*batch);
        for _ in 0..*batch {
            let mut words = [0u32; 6];
            for w in &mut words {
                *w = u32::from_le_bytes(output.stdout[cur..cur + 4].try_into().unwrap());
                cur += 4;
            }
            row.push(DspTop2 {
                best_id: words[0],
                best_bits: words[1],
                second_id: words[2],
                second_bits: words[3],
                flags: words[4],
                reserved: words[5],
            });
        }
        res.push(row);
    }
    assert_eq!(cur, output.stdout.len());
    res
}

fn check_case_all_splits(batch_rows: &[Vec<f32>], label: &str) {
    let b = batch_rows.len();
    assert!((1..=4).contains(&b));
    let rows = batch_rows[0].len();
    let mut flat_bits = Vec::with_capacity(b * rows);
    let mut ref_top2s = Vec::with_capacity(b);
    for r in batch_rows {
        assert_eq!(r.len(), rows);
        let bits: Vec<u32> = r.iter().map(|v| v.to_bits()).collect();
        ref_top2s.push(scalar_top2_ref(&bits));
        flat_bits.extend_from_slice(&bits);
    }

    let mut queries = Vec::new();
    for &nt in &[1usize, 2, 3, 4] {
        for &tile in &[1usize, 31, 32, 33, 64, 97, 256] {
            for &misalign in &[0usize, 1, 15, 31] {
                queries.push((b, rows, nt, tile, misalign, flat_bits.clone()));
            }
        }
    }
    let results = run_c_top2_batch(&queries);

    for (qi, top2_batch) in results.iter().enumerate() {
        let (_, _, nt, tile, misalign, _) = queries[qi];
        for t in 0..b {
            let logits = &batch_rows[t];
            let top2 = top2_batch[t];

            // 1. Exact bit-for-bit DspTop2 match against pure scalar reference!
            assert_eq!(
                top2, ref_top2s[t],
                "{label}: HVX prefilter diverged from scalar oracle (B={b} t={t} rows={rows} nt={nt} tile={tile} misalign={misalign})"
            );

            // 2. Raw argmax (cap = 0.0, e.g. Qwen3.5)
            let expected_raw = cpu_argmax_ref(logits, 0.0);
            assert_eq!(
                resolve_top2_softcap(top2, 0.0),
                Some(expected_raw),
                "{label}: raw mismatch (B={b} t={t} rows={rows} nt={nt} tile={tile} misalign={misalign})"
            );

            // 3. Gemma softcap (cap = 30.0)
            let expected_cap = cpu_argmax_ref(logits, 30.0);
            if let Some(cert_id) = resolve_top2_softcap(top2, 30.0) {
                assert_eq!(
                    cert_id, expected_cap,
                    "{label}: softcap cert mismatch (B={b} t={t} rows={rows} nt={nt} tile={tile} misalign={misalign})"
                );
            }
        }
    }
}

#[test]
fn dsp_top2_ties_nan_signed_zero_and_softcap_edge_cases() {
    let qnan = f32::NAN;
    let neg_nan = f32::from_bits(0xffc0_0001);
    let snan_bits = f32::from_bits(0x7f80_0001);
    let pos_min_sub = f32::from_bits(1);
    let neg_min_sub = f32::from_bits(0x8000_0001);

    let cases: &[(&str, Vec<f32>)] = &[
        ("single_finite", vec![3.5]),
        ("single_neg_zero", vec![-0.0]),
        ("single_nan", vec![qnan]),
        ("single_neg_inf", vec![f32::NEG_INFINITY]),
        ("single_pos_inf", vec![f32::INFINITY]),
        ("all_equal", vec![5.0; 97]),
        ("all_neg_zero", vec![-0.0; 65]),
        ("neg_zero_then_pos_zero", vec![-0.0, 0.0, -1.0, 0.0, -0.0]),
        ("pos_zero_then_neg_zero", vec![0.0, -0.0, -1.0, -0.0, 0.0]),
        ("neg_then_zeros", vec![-1.0, -0.0, 0.0, -2.0, 0.0]),
        ("subnormals", vec![-1.0, neg_min_sub, -0.0, 0.0, pos_min_sub, -0.0]),
        ("ties_across_threads", vec![1.0, 7.0, 2.0, 7.0, 3.0, 7.0, 4.0, 7.0, 5.0]),
        ("second_tie_across_threads", vec![3.0, 5.0, 3.0, 1.0, 3.0, 5.0, 2.0]),
        ("nan_first_then_finite", vec![qnan, -1e30, -1e20, -1e38]),
        ("nan_and_neg_inf_only", vec![qnan, f32::NEG_INFINITY, neg_nan, snan_bits]),
        ("neg_inf_then_nan", vec![f32::NEG_INFINITY, qnan, f32::NEG_INFINITY]),
        ("pos_inf_ties", vec![1.0, f32::INFINITY, 100.0, f32::INFINITY, qnan]),
        ("neg_inf_then_neg_finite", vec![f32::NEG_INFINITY, -1e38, -1e37, f32::NEG_INFINITY]),
        ("softcap_saturation_tie", vec![10.0, 160.0, 200.0, 150.0, 250.0]),
        ("softcap_near_tie", vec![10.0, 148.9999, 149.0, 12.0, 5.0]),
    ];

    for (name, v) in cases {
        check_case_all_splits(std::slice::from_ref(v), name);
    }

    // Explicitly verify Gemma softcap certificate returns None on saturation tie & NaN
    let sat_res = run_c_top2_batch(&[(
        1,
        5,
        4,
        2,
        1,
        [10.0f32, 160.0, 200.0, 150.0, 250.0]
            .iter()
            .map(|x| x.to_bits())
            .collect(),
    )]);
    assert_eq!(
        resolve_top2_softcap(sat_res[0][0], 30.0),
        None,
        "saturation tie must trigger exact softcap fallback"
    );
    let nan_res = run_c_top2_batch(&[(
        1,
        4,
        4,
        2,
        3,
        [1.0f32, f32::NAN, 5.0, 2.0]
            .iter()
            .map(|x| x.to_bits())
            .collect(),
    )]);
    assert_eq!(nan_res[0][0].flags & 1, 1);
    assert_eq!(resolve_top2_softcap(nan_res[0][0], 0.0), Some(2));
    assert_eq!(
        resolve_top2_softcap(nan_res[0][0], 30.0),
        None,
        "non-finite logit must trigger exact softcap fallback"
    );
}

#[test]
fn dsp_top2_hvx_prefilter_ascending_descending_hidden_nonfinite_and_signed_zero() {
    let pos_min_sub = f32::from_bits(1);
    let neg_min_sub = f32::from_bits(0x8000_0001);
    let neg_nan = f32::from_bits(0xffc0_1234);

    // 1. Strictly ascending across multiple 32-lane HVX vectors (every vector beats thresh)
    let asc_pos: Vec<f32> = (0..289).map(|i| i as f32 * 0.25).collect();
    check_case_all_splits(&[asc_pos], "ascending_pos_289");

    let asc_signed: Vec<f32> = (-200..201).map(|i| i as f32 * 0.5).collect();
    check_case_all_splits(&[asc_signed], "ascending_neg_to_pos_401");

    // 2. Strictly descending (HVX prefilter skips every vector after the first!)
    let desc: Vec<f32> = (0..289).rev().map(|i| i as f32 * 0.25 - 50.0).collect();
    check_case_all_splits(&[desc], "descending_289");

    // 3. All negative finite ascending & descending (exercises negative signed-ordered mapping)
    let all_neg_asc: Vec<f32> = (1..290).rev().map(|i| -(i as f32)).collect();
    check_case_all_splits(&[all_neg_asc], "all_neg_ascending_289");
    let all_neg_desc: Vec<f32> = (1..290).map(|i| -(i as f32)).collect();
    check_case_all_splits(&[all_neg_desc], "all_neg_descending_289");

    // 4. Hidden non-finite (-Inf, -NaN, +NaN, +Inf) buried in lanes 0, 17, 31 of a late vector
    //    after huge positive best/second so only the non-finite detector can trigger scalar!
    for &(label, nf_val) in &[
        ("hidden_neg_inf", f32::NEG_INFINITY),
        ("hidden_neg_nan", neg_nan),
        ("hidden_pos_nan", f32::NAN),
        ("hidden_pos_inf", f32::INFINITY),
    ] {
        for &lane in &[0usize, 17, 31] {
            let mut v = vec![-100.0f32; 257];
            v[0] = 1000.0;
            v[1] = 500.0;
            v[128 + lane] = nf_val;
            check_case_all_splits(&[v], &format!("{label}_lane{lane}"));
        }
    }

    // 5. Hidden spike in lanes 0, 15, 31 beating only second (not best) or beating best
    for &lane in &[0usize, 15, 31] {
        let mut v_sec = vec![-50.0f32; 193];
        v_sec[0] = 100.0;
        v_sec[1] = 10.0;
        v_sec[96 + lane] = 50.0; // beats second only
        check_case_all_splits(&[v_sec], &format!("hidden_second_spike_lane{lane}"));

        let mut v_tie = vec![-50.0f32; 193];
        v_tie[0] = 100.0;
        v_tie[1] = 10.0;
        v_tie[96 + lane] = 100.0; // exact tie with best in late vector
        check_case_all_splits(&[v_tie], &format!("hidden_best_tie_lane{lane}"));
    }

    // 6. -0.0 / +0.0 / subnormals spanning 32-lane vector boundaries with second = +/-0.0 and -min_sub
    let mut v_zero_a = vec![-10.0f32; 131];
    v_zero_a[0] = 1.0;
    v_zero_a[1] = -0.0; // second = -0.0
    v_zero_a[64] = 0.0; // +0.0 in later vector (must stay exact: tie with -0.0, index 1 wins)
    v_zero_a[96] = pos_min_sub; // strictly > +/-0.0 -> new second!
    check_case_all_splits(&[v_zero_a], "hvx_signed_zero_to_pos_sub");

    let mut v_zero_b = vec![-10.0f32; 131];
    v_zero_b[0] = 1.0;
    v_zero_b[1] = neg_min_sub; // second = -min_sub
    v_zero_b[64 + 31] = -0.0; // -0.0 in lane 31 beats -min_sub!
    v_zero_b[96] = 0.0; // +0.0 ties -0.0, index 95 must still win!
    check_case_all_splits(&[v_zero_b], "hvx_neg_sub_to_signed_zero");

    // 7. Extreme finite bounds (-FLT_MAX / +FLT_MAX)
    let mut v_ext = vec![-f32::MAX; 129];
    v_ext[0] = f32::MAX;
    v_ext[64 + 13] = -f32::MAX;
    v_ext[96 + 7] = f32::from_bits(0x7f7f_fffe); // one ULP below +FLT_MAX
    check_case_all_splits(&[v_ext], "hvx_extreme_finite");
}

#[test]
fn dsp_top2_batched_b1_to_b4_and_remainders() {
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u32 = || -> u32 {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    };

    for &rows in &[1usize, 2, 3, 4, 5, 7, 15, 31, 32, 33, 63, 64, 65, 95, 96, 97, 255, 256, 257, 513] {
        for b in 1..=4 {
            let mut batch = Vec::with_capacity(b);
            for t in 0..b {
                let mut v = Vec::with_capacity(rows);
                for i in 0..rows {
                    let r = next_u32();
                    let val = match r % 97 {
                        0 => -0.0f32,
                        1 => 0.0f32,
                        2 if t == 3 => f32::NAN,
                        3 if t == 2 => f32::NEG_INFINITY,
                        _ => ((r as i32) as f32) * 1e-8 + (i as f32) * 1e-4,
                    };
                    v.push(val);
                }
                if rows >= 4 && t % 2 == 1 {
                    let peak = 42.5f32;
                    v[rows / 3] = peak;
                    v[rows - 1] = peak;
                }
                batch.push(v);
            }
            check_case_all_splits(&batch, &format!("fuzz_B{b}_R{rows}"));
        }
    }
}

#[test]
fn ple_interior_page_range_maths() {
    // 4 KB pages
    assert_eq!(interior_page_range(0, 4096, 4096), Some((0, 4096)));
    assert_eq!(interior_page_range(4096, 8192, 4096), Some((4096, 12288)));
    assert_eq!(interior_page_range(4097, 8192, 4096), Some((8192, 12288)));
    assert_eq!(interior_page_range(4096, 8191, 4096), Some((4096, 8192)));
    assert_eq!(interior_page_range(128, 4096, 4096), None);
    assert_eq!(interior_page_range(128, 8063, 4096), None);
    assert_eq!(interior_page_range(128, 8064, 4096), Some((4096, 8192)));
    assert_eq!(interior_page_range(0, 4095, 4096), None);
    assert_eq!(interior_page_range(0, 0, 4096), None);

    // 16 KB pages (Android 16 KB page devices)
    assert_eq!(interior_page_range(16384, 32768, 16384), Some((16384, 49152)));
    assert_eq!(interior_page_range(16384 + 128, 32768, 16384), Some((32768, 49152)));
    assert_eq!(interior_page_range(128, 32768 - 129, 16384), None);

    // Invalid page sizes & overflow guards
    assert_eq!(interior_page_range(0, 8192, 0), None);
    assert_eq!(interior_page_range(0, 8192, 3000), None);
    assert_eq!(interior_page_range(usize::MAX - 10, 100, 4096), None);

    // Invariant check: returned range [s, e) is ALWAYS page-aligned and strictly within [addr, addr + len)
    for &ps in &[4096usize, 16384usize] {
        for addr in (0..ps * 2).step_by(257) {
            for len in (0..ps * 4).step_by(509) {
                let end = addr + len;
                match interior_page_range(addr, len, ps) {
                    Some((s, e)) => {
                        assert_eq!(s % ps, 0);
                        assert_eq!(e % ps, 0);
                        assert!(s >= addr);
                        assert!(e <= end);
                        assert!(e > s);
                        // Maximal: cannot include the page before s or after e
                        assert!(s == 0 || s - ps < addr);
                        assert!(e + ps > end);
                    }
                    None => {
                        // Verify no full page [p, p+ps) fits inside [addr, end)
                        let first = (addr + ps - 1) & !(ps - 1);
                        assert!(first + ps > end);
                    }
                }
            }
        }
    }
}
