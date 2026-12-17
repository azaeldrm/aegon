//! Zero-SDK Qualcomm Hexagon v75 CDSP backend (`dlopen("libcdsprpc.so")`).
//! Full persistent 4-HVX + 8 MB VTCM Gemma 4, Qwen3.5, and Qwen4 MoE DSP kernels.

pub mod fastrpc;
pub mod gemma4_dsp;
pub mod qwen35_dsp;
pub mod qwen4_moe_dsp;

pub use gemma4_dsp::{Gemma4HexagonModel, Gemma4HexagonSession};

use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::quant::{
    q2_g32_scales_offset, q2_g64_scales_offset, q3_g32_hi1_offset, q3_g32_scales_offset,
    q4_g32_scales_offset,
};
use aegon_core::weights::WeightSource;

pub(crate) const MAT_DTYPE_Q4_G32: u32 = 0;
pub(crate) const MAT_DTYPE_Q3_G32: u32 = 1;
pub(crate) const MAT_DTYPE_Q2_G32: u32 = 2;
pub(crate) const MAT_DTYPE_Q2_G64: u32 = 3;

#[inline]
pub(crate) fn pack_mat_dtype(mask: &mut u32, slot: u32, dtype: u32) {
    debug_assert!(dtype <= 3 && slot < 16);
    *mask = (*mask & !(3u32 << (slot * 2))) | ((dtype & 3u32) << (slot * 2));
}

#[inline]
pub(crate) fn mat_dtype_at(mask: u32, slot: u32) -> u32 {
    (mask >> (slot * 2)) & 3u32
}

#[inline]
pub(crate) fn pack_had_log2(pack: &mut u32, group: u32, had_log2: u32) {
    debug_assert!(had_log2 <= 0xf && group < 8);
    *pack = (*pack & !(0xfu32 << (group * 4))) | ((had_log2 & 0xfu32) << (group * 4));
}

#[inline]
pub(crate) fn validate_had_log2(name: &str, had_log2: u32, cols: usize) -> Result<u32, String> {
    match had_log2 {
        0 => Ok(0),
        6 | 7 => {
            let block = 1usize << had_log2;
            if cols < block || cols % block != 0 {
                return Err(format!(
                    "Hexagon FWHT requires cols % {block} == 0 for tensor '{name}' (got cols={cols}, hadamard_log2={had_log2})"
                ));
            }
            Ok(had_log2)
        }
        other => Err(format!(
            "unsupported hadamard_log2={other} on Hexagon for tensor '{name}' (expected 0, 6, or 7)"
        )),
    }
}

#[inline]
pub(crate) fn merge_group_had(
    group_label: &str,
    first_name: &str,
    first_had: u32,
    other_name: &str,
    other_had: u32,
) -> Result<u32, String> {
    if first_had != other_had {
        return Err(format!(
            "mismatched hadamard_log2 in shared-input group '{group_label}': '{first_name}' has {first_had}, '{other_name}' has {other_had}"
        ));
    }
    Ok(first_had)
}

#[inline]
pub(crate) fn select_dsp_mat_dtype(weights: &WeightSource, name: &str, cols: usize) -> u32 {
    if cols >= 512 && cols % 512 == 0 {
        if weights.is_q2_g64(name) {
            return MAT_DTYPE_Q2_G64;
        }
        if weights.is_q2_g32(name) {
            return MAT_DTYPE_Q2_G32;
        }
        if weights.is_q3_g32(name) {
            return MAT_DTYPE_Q3_G32;
        }
    }
    MAT_DTYPE_Q4_G32
}

/// Measure & reserve a quantized weight matrix inside a contiguous rpcmem slab.
/// Returns `(qs_off, hi_off, sc_off, dtype, had_log2)`.
pub(crate) fn alloc_dsp_mat(
    weights: &WeightSource,
    cursor: &mut u64,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<(u32, u32, u32, u32, u32), String> {
    let had_log2 = validate_had_log2(name, weights.hadamard_log2(name), cols)?;
    let dtype = select_dsp_mat_dtype(weights, name, cols);
    let len = match dtype {
        MAT_DTYPE_Q2_G64 => weights.q2_g64_soa_size_bytes(name)?,
        MAT_DTYPE_Q2_G32 => weights.q2_g32_soa_size_bytes(name)?,
        MAT_DTYPE_Q3_G32 => weights.q3_soa_size_bytes(name)?,
        _ => weights.q4_soa_size_bytes(name)?,
    };
    *cursor = align_up(*cursor, DATA_ALIGN);
    let off = *cursor as u32;
    *cursor += len as u64;
    let (hi, sc) = match dtype {
        MAT_DTYPE_Q2_G64 => (0u32, off + q2_g64_scales_offset(rows, cols) as u32),
        MAT_DTYPE_Q2_G32 => (0u32, off + q2_g32_scales_offset(rows, cols) as u32),
        MAT_DTYPE_Q3_G32 => (
            off + q3_g32_hi1_offset(rows, cols) as u32,
            off + q3_g32_scales_offset(rows, cols) as u32,
        ),
        _ => (0u32, off + q4_g32_scales_offset(rows, cols) as u32),
    };
    Ok((off, hi, sc, dtype, had_log2))
}

/// Copy / repack a quantized weight matrix into its reserved rpcmem slab slot.
pub(crate) fn copy_dsp_mat(
    weights: &WeightSource,
    buf: &mut [u8],
    name: &str,
    off: u32,
    dtype: u32,
) -> Result<(), String> {
    match dtype {
        MAT_DTYPE_Q2_G64 => {
            let sz = weights.q2_g64_soa_size_bytes(name)?;
            weights.write_matrix_as_q2_g64_soa(name, &mut buf[off as usize..off as usize + sz])?;
        }
        MAT_DTYPE_Q2_G32 => {
            let sz = weights.q2_g32_soa_size_bytes(name)?;
            weights.write_matrix_as_q2_g32_soa(name, &mut buf[off as usize..off as usize + sz])?;
        }
        MAT_DTYPE_Q3_G32 => {
            let sz = weights.q3_soa_size_bytes(name)?;
            weights.write_matrix_as_q3_soa(name, &mut buf[off as usize..off as usize + sz])?;
        }
        _ => {
            let sz = weights.q4_soa_size_bytes(name)?;
            weights.write_matrix_as_q4_soa(name, &mut buf[off as usize..off as usize + sz])?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::quant::{
        f16_to_f32, f32_to_f16, fwht_inplace, hadamard_rotate_rows, q2_g32_scales_offset,
        q2_g64_scales_offset, quantize_act_q8_g32, quantize_matrix_q2_g32, quantize_matrix_q2_g64,
    };
    use aegon_cpu::kernels::{dot_q2_g32_row, dot_q2_g64_row};
    use std::io::Write;
    use std::path::PathBuf;
    use std::process::{Command, Stdio};
    use std::sync::OnceLock;

    fn build_hvx_host_verify() -> &'static PathBuf {
        static BIN: OnceLock<PathBuf> = OnceLock::new();
        BIN.get_or_init(|| {
            let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let dsp_dir = manifest_dir
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("dsp/aegon_dsp");
            let src = dsp_dir.join("hvx_host_verify.c");
            let out = std::env::temp_dir().join(format!(
                "aegon_hvx_host_verify_{}",
                std::process::id()
            ));
            let status = Command::new("cc")
                .args(["-O2", "-Wall", "-Wextra", "-Wno-psabi", "-Werror"])
                .arg(format!("-I{}", dsp_dir.display()))
                .arg(&src)
                .arg("-o")
                .arg(&out)
                .arg("-lm")
                .status()
                .expect("failed to invoke host C compiler `cc`");
            assert!(status.success(), "compiling hvx_host_verify.c failed");
            out
        })
    }

    fn run_hvx_fwht(x: &[f32], had_log2: u32) -> Vec<f32> {
        let bin = build_hvx_host_verify();
        let mut child = Command::new(bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn hvx_host_verify");
        {
            let mut stdin = child.stdin.take().unwrap();
            stdin.write_all(&1u32.to_le_bytes()).unwrap();
            stdin.write_all(&(x.len() as u32).to_le_bytes()).unwrap();
            stdin.write_all(&had_log2.to_le_bytes()).unwrap();
            for &v in x {
                stdin.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        let output = child.wait_with_output().expect("wait hvx_host_verify");
        assert!(
            output.status.success(),
            "hvx_host_verify failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout.len(), x.len() * 4);
        output
            .stdout
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn run_hvx_q2_gemv(
        op: u32,
        mat: &[u8],
        rows: usize,
        cols: usize,
        had_log2: u32,
        sc_off: usize,
        x: &[f32],
    ) -> Vec<f32> {
        let bin = build_hvx_host_verify();
        let mut child = Command::new(bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn hvx_host_verify");
        {
            let mut stdin = child.stdin.take().unwrap();
            stdin.write_all(&op.to_le_bytes()).unwrap();
            stdin.write_all(&(rows as u32).to_le_bytes()).unwrap();
            stdin.write_all(&(cols as u32).to_le_bytes()).unwrap();
            stdin.write_all(&had_log2.to_le_bytes()).unwrap();
            stdin.write_all(&(sc_off as u32).to_le_bytes()).unwrap();
            stdin.write_all(&(mat.len() as u32).to_le_bytes()).unwrap();
            stdin.write_all(mat).unwrap();
            for &v in x {
                stdin.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        let output = child.wait_with_output().expect("wait hvx_host_verify");
        assert!(
            output.status.success(),
            "hvx_host_verify failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout.len(), rows * 4);
        output
            .stdout
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn synth_vec(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let s = ((i + seed) as f32 * 0.173 + 0.41).sin();
                let c = ((i + seed) as f32 * 0.067 - 0.23).cos();
                s * 0.85 + c * 0.35
            })
            .collect()
    }

    fn synth_mat(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let h = i
                    .wrapping_add(seed)
                    .wrapping_mul(1664525)
                    .wrapping_add(1013904223);
                (((h >> 16) & 0xff) as f32 / 128.0 - 1.0) * 0.12
            })
            .collect()
    }

    #[test]
    fn test_hvx_fwht_matches_aegon_core() {
        for &(cols, had_log2) in &[
            (64usize, 6u32),
            (128, 6),
            (256, 6),
            (2048, 6),
            (2560, 6),
            (10240, 6),
            (128, 7),
            (256, 7),
            (2048, 7),
            (2560, 7),
            (10240, 7),
        ] {
            let x = synth_vec(cols, cols + had_log2 as usize);
            let mut y_ref = x.clone();
            fwht_inplace(&mut y_ref, had_log2);
            let y_hvx = run_hvx_fwht(&x, had_log2);

            let max_diff = y_hvx
                .iter()
                .zip(y_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "HVX FWHT mismatch for cols={cols} had_log2={had_log2}: max_diff={max_diff:.2e}"
            );

            // Involution property: H(H(x)) == x
            let y_inv = run_hvx_fwht(&y_hvx, had_log2);
            let inv_diff = y_inv
                .iter()
                .zip(x.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                inv_diff < 1e-6,
                "HVX FWHT involution failed for cols={cols} had_log2={had_log2}: max_diff={inv_diff:.2e}"
            );
        }
    }

    #[test]
    fn test_hvx_q2_g32_matches_aegon_cpu_all_alignments() {
        for &(rows, cols, had_log2) in &[
            (1usize, 512usize, 0u32),
            (7, 512, 6),
            (17, 1024, 7),
            (13, 1536, 6),
            (9, 2048, 7),   // aligned cols % 2048 == 0 fast path
            (15, 2560, 6),  // rem == 1 mod32 + safe tail
            (11, 4096, 7),  // aligned
            (5, 9216, 6),   // rem == 2 mod32 + safe tail
        ] {
            let w = synth_mat(rows, cols, rows * 31 + cols);
            let mat = quantize_matrix_q2_g32(&w, rows, cols);
            let sc_off = q2_g32_scales_offset(rows, cols);
            let x = synth_vec(cols, rows + cols + had_log2 as usize);

            let y_hvx = run_hvx_q2_gemv(2, &mat, rows, cols, had_log2, sc_off, &x);

            let mut x_rot = x.clone();
            if had_log2 != 0 {
                fwht_inplace(&mut x_rot, had_log2);
            }
            let mut xq = vec![0i8; cols];
            let mut xsc = vec![0.0f32; cols / 32];
            let mut xsum = vec![0i32; cols / 32];
            quantize_act_q8_g32(&x_rot, &mut xq, &mut xsc, &mut xsum);

            let q_stride = cols / 4;
            let s_stride = (cols / 32) * 2;
            let xsc_f16: Vec<f32> = xsc.iter().map(|&s| f16_to_f32(f32_to_f16(s * 0.5)) * 2.0).collect();
            let mut max_diff_f32 = 0.0f32;
            let mut max_diff_f16 = 0.0f32;
            for r in 0..rows {
                let y_ref_f32 = dot_q2_g32_row(
                    &mat[r * q_stride..(r + 1) * q_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    &xq,
                    &xsc,
                    &xsum,
                );
                let y_ref_f16 = dot_q2_g32_row(
                    &mat[r * q_stride..(r + 1) * q_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    &xq,
                    &xsc_f16,
                    &xsum,
                );
                max_diff_f32 = max_diff_f32.max((y_hvx[r] - y_ref_f32).abs());
                max_diff_f16 = max_diff_f16.max((y_hvx[r] - y_ref_f16).abs());
            }
            assert!(
                max_diff_f16 < 2e-5,
                "HVX Q2_G32 exact f16-xsc mismatch [{rows}x{cols}] had={had_log2}: max_diff_f16={max_diff_f16:.2e}"
            );
            let tol_f32 = 1.5e-3f32 * ((cols as f32 / 2560.0).sqrt()).max(1.0);
            assert!(
                max_diff_f32 < tol_f32,
                "HVX Q2_G32 f32-xsc mismatch [{rows}x{cols}] had={had_log2}: max_diff_f32={max_diff_f32:.6} >= {tol_f32:.6}"
            );
        }
    }

    #[test]
    fn test_hvx_q2_g64_matches_aegon_cpu_all_alignments() {
        for &(rows, cols, had_log2) in &[
            (1usize, 512usize, 0u32),
            (19, 512, 6),    // rem == 1, small sc_row_bytes (tests safe_raw + mod16!)
            (17, 1024, 7),   // rem == 2
            (17, 1536, 6),   // rem == 3
            (13, 2048, 7),   // n_sb == 1 (odd n_sb branch), rem == 0
            (15, 2560, 6),   // n_sb == 1, rem == 1 (Gemma4 E4B / Qwen3.5-4B)
            (9, 4096, 7),    // cols % 4096 == 0 aligned fast path!
            (11, 6144, 6),   // n_sb == 3 (paired + odd), rem == 0
            (5, 8192, 7),    // cols % 4096 == 0 aligned fast path!
            (7, 9216, 6),    // n_sb == 4, rem == 2 (Qwen3.5-4B down)
            (7, 10240, 7),   // n_sb == 5, rem == 0 (Gemma4 E4B down)
        ] {
            let w = synth_mat(rows, cols, rows * 17 + cols);
            let mat = quantize_matrix_q2_g64(&w, rows, cols);
            let sc_off = q2_g64_scales_offset(rows, cols);
            let x = synth_vec(cols, rows * 3 + cols + had_log2 as usize);

            let y_hvx = run_hvx_q2_gemv(3, &mat, rows, cols, had_log2, sc_off, &x);

            let mut x_rot = x.clone();
            if had_log2 != 0 {
                fwht_inplace(&mut x_rot, had_log2);
            }
            let mut xq = vec![0i8; cols];
            let mut xsc = vec![0.0f32; cols / 32];
            let mut xsum = vec![0i32; cols / 32];
            quantize_act_q8_g32(&x_rot, &mut xq, &mut xsc, &mut xsum);

            let q_stride = cols / 4;
            let s_stride = (cols / 64) * 2;
            let xsc_f16: Vec<f32> = xsc.iter().map(|&s| f16_to_f32(f32_to_f16(s * 0.5)) * 2.0).collect();
            let mut max_diff_f32 = 0.0f32;
            let mut max_diff_f16 = 0.0f32;
            for r in 0..rows {
                let y_ref_f32 = dot_q2_g64_row(
                    &mat[r * q_stride..(r + 1) * q_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    &xq,
                    &xsc,
                    &xsum,
                );
                let y_ref_f16 = dot_q2_g64_row(
                    &mat[r * q_stride..(r + 1) * q_stride],
                    &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                    &xq,
                    &xsc_f16,
                    &xsum,
                );
                max_diff_f32 = max_diff_f32.max((y_hvx[r] - y_ref_f32).abs());
                max_diff_f16 = max_diff_f16.max((y_hvx[r] - y_ref_f16).abs());
            }
            assert!(
                max_diff_f16 < 2e-5,
                "HVX Q2_G64 exact f16-xsc mismatch [{rows}x{cols}] had={had_log2}: max_diff_f16={max_diff_f16:.2e}"
            );
            let tol_f32 = 1.5e-3f32 * ((cols as f32 / 2560.0).sqrt()).max(1.0);
            assert!(
                max_diff_f32 < tol_f32,
                "HVX Q2_G64 f32-xsc mismatch [{rows}x{cols}] had={had_log2}: max_diff_f32={max_diff_f32:.6} >= {tol_f32:.6}"
            );
        }
    }

    #[test]
    fn test_hvx_hadamard_rotated_q2_beats_unrotated_on_outliers() {
        let rows = 8usize;
        let cols = 1024usize;
        let had_log2 = 7u32;
        let mut w = synth_mat(rows, cols, 777);
        // Inject heavy channel outliers across blocks typical of LLM MLP/attention layers
        for r in 0..rows {
            for blk in (0..cols).step_by(128) {
                w[r * cols + blk + 13] *= 20.0;
                w[r * cols + blk + 79] *= -18.0;
            }
        }
        let x = synth_vec(cols, 999);
        let y_f32: Vec<f32> = (0..rows)
            .map(|r| {
                w[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect();

        // Unrotated Q2_G64
        let mat_raw = quantize_matrix_q2_g64(&w, rows, cols);
        let y_raw = run_hvx_q2_gemv(
            3,
            &mat_raw,
            rows,
            cols,
            0,
            q2_g64_scales_offset(rows, cols),
            &x,
        );
        let mse_raw: f32 = y_raw
            .iter()
            .zip(y_f32.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / rows as f32;

        // Hadamard-rotated Q2_G64 (weights rotated at pack time, activations rotated by HVX FWHT!)
        let mut w_rot = w.clone();
        hadamard_rotate_rows(&mut w_rot, rows, cols, had_log2);
        let mat_rot = quantize_matrix_q2_g64(&w_rot, rows, cols);
        let y_rot = run_hvx_q2_gemv(
            3,
            &mat_rot,
            rows,
            cols,
            had_log2,
            q2_g64_scales_offset(rows, cols),
            &x,
        );
        let mse_rot: f32 = y_rot
            .iter()
            .zip(y_f32.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / rows as f32;

        assert!(
            mse_rot < mse_raw * 0.5,
            "expected Hadamard-rotated HVX Q2_G64 to slash outlier MSE: rot={mse_rot:.6} vs raw={mse_raw:.6}"
        );
    }

    #[test]
    fn test_hvx_glu_fwht_quant_q2_matches_cpu() {
        let bin = build_hvx_host_verify();
        for &(is_g64, glu_mode, had_log2, rows, cols) in &[
            (false, 1u32, 6u32, 7usize, 1536usize),
            (false, 2u32, 7u32, 9usize, 2560usize),
            (true, 1u32, 6u32, 7usize, 1536usize),
            (true, 2u32, 7u32, 9usize, 2560usize),
        ] {
            let w = synth_mat(rows, cols, rows * 13 + cols);
            let (mat, sc_off) = if is_g64 {
                (quantize_matrix_q2_g64(&w, rows, cols), q2_g64_scales_offset(rows, cols))
            } else {
                (quantize_matrix_q2_g32(&w, rows, cols), q2_g32_scales_offset(rows, cols))
            };
            let g = synth_vec(cols, 11);
            let u = synth_vec(cols, 29);

            let mut child = Command::new(bin)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn hvx_host_verify");
            {
                let mut stdin = child.stdin.take().unwrap();
                stdin.write_all(&4u32.to_le_bytes()).unwrap();
                stdin.write_all(&(rows as u32).to_le_bytes()).unwrap();
                stdin.write_all(&(cols as u32).to_le_bytes()).unwrap();
                stdin.write_all(&(is_g64 as u32).to_le_bytes()).unwrap();
                stdin.write_all(&glu_mode.to_le_bytes()).unwrap();
                stdin.write_all(&had_log2.to_le_bytes()).unwrap();
                stdin.write_all(&(sc_off as u32).to_le_bytes()).unwrap();
                stdin.write_all(&(mat.len() as u32).to_le_bytes()).unwrap();
                stdin.write_all(&mat).unwrap();
                for &v in &g { stdin.write_all(&v.to_le_bytes()).unwrap(); }
                for &v in &u { stdin.write_all(&v.to_le_bytes()).unwrap(); }
            }
            let output = child.wait_with_output().expect("wait hvx_host_verify");
            assert!(output.status.success());
            let y_hvx: Vec<f32> = output
                .stdout
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            let mut act: Vec<f32> = g
                .iter()
                .zip(u.iter())
                .map(|(&gv, &uv)| {
                    let a = if glu_mode == 1 {
                        gv / (1.0 + (-gv).exp())
                    } else {
                        0.5 * gv * (1.0 + (0.7978845608 * (gv + 0.044715 * gv * gv * gv)).tanh())
                    };
                    a * uv
                })
                .collect();
            fwht_inplace(&mut act, had_log2);
            let mut xq = vec![0i8; cols];
            let mut xsc = vec![0.0f32; cols / 32];
            let mut xsum = vec![0i32; cols / 32];
            quantize_act_q8_g32(&act, &mut xq, &mut xsc, &mut xsum);
            let xsc_f16: Vec<f32> = xsc.iter().map(|&s| f16_to_f32(f32_to_f16(s * 0.5)) * 2.0).collect();

            let q_stride = cols / 4;
            let s_stride = if is_g64 { (cols / 64) * 2 } else { (cols / 32) * 2 };
            let mut max_diff_f16 = 0.0f32;
            for r in 0..rows {
                let y_ref = if is_g64 {
                    dot_q2_g64_row(
                        &mat[r * q_stride..(r + 1) * q_stride],
                        &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                        &xq,
                        &xsc_f16,
                        &xsum,
                    )
                } else {
                    dot_q2_g32_row(
                        &mat[r * q_stride..(r + 1) * q_stride],
                        &mat[sc_off + r * s_stride..sc_off + (r + 1) * s_stride],
                        &xq,
                        &xsc_f16,
                        &xsum,
                    )
                };
                max_diff_f16 = max_diff_f16.max((y_hvx[r] - y_ref).abs());
            }
            assert!(
                max_diff_f16 < 2e-5,
                "HVX GLU+FWHT+Q2 mismatch is_g64={is_g64} glu={glu_mode} had={had_log2}: max_diff_f16={max_diff_f16:.2e}"
            );
        }
    }

    #[test]
    fn test_descriptor_packing_and_validation() {
        let mut md = 0u32;
        pack_mat_dtype(&mut md, 0, MAT_DTYPE_Q4_G32);
        pack_mat_dtype(&mut md, 1, MAT_DTYPE_Q3_G32);
        pack_mat_dtype(&mut md, 2, MAT_DTYPE_Q2_G32);
        pack_mat_dtype(&mut md, 3, MAT_DTYPE_Q2_G64);
        assert_eq!(mat_dtype_at(md, 0), MAT_DTYPE_Q4_G32);
        assert_eq!(mat_dtype_at(md, 1), MAT_DTYPE_Q3_G32);
        assert_eq!(mat_dtype_at(md, 2), MAT_DTYPE_Q2_G32);
        assert_eq!(mat_dtype_at(md, 3), MAT_DTYPE_Q2_G64);

        let mut hp = 0u32;
        pack_had_log2(&mut hp, 0, 6);
        pack_had_log2(&mut hp, 3, 7);
        assert_eq!(hp & 0xf, 6);
        assert_eq!((hp >> 12) & 0xf, 7);

        assert_eq!(validate_had_log2("ok0", 0, 256).unwrap(), 0);
        assert_eq!(validate_had_log2("ok6", 6, 2560).unwrap(), 6);
        assert_eq!(validate_had_log2("ok7", 7, 2560).unwrap(), 7);
        assert!(validate_had_log2("bad_val", 5, 2560).is_err());
        assert!(validate_had_log2("bad_cols", 7, 64).is_err());
        assert_eq!(merge_group_had("g", "a", 6, "b", 6).unwrap(), 6);
        assert!(merge_group_had("g", "a", 6, "b", 7).is_err());
    }
}
