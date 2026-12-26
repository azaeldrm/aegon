use super::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sgemm_sub_kernel_avx2(
    c: &mut [f32],
    ldc: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    use std::arch::x86_64::*;

    const NC: usize = 128;
    let mut j0 = 0usize;
    while j0 < n {
        let j_end = (j0 + NC).min(n);
        let j_vec_end = j0 + ((j_end - j0) & !15);

        let mut i = 0usize;
        while i + 6 <= m {
            let mut j = j0;
            while j < j_vec_end {
                unsafe {
                    let c0_ptr = c.as_mut_ptr().add(i * ldc + j);
                    let c1_ptr = c.as_mut_ptr().add((i + 1) * ldc + j);
                    let c2_ptr = c.as_mut_ptr().add((i + 2) * ldc + j);
                    let c3_ptr = c.as_mut_ptr().add((i + 3) * ldc + j);
                    let c4_ptr = c.as_mut_ptr().add((i + 4) * ldc + j);
                    let c5_ptr = c.as_mut_ptr().add((i + 5) * ldc + j);

                    let mut c00 = _mm256_loadu_ps(c0_ptr);
                    let mut c01 = _mm256_loadu_ps(c0_ptr.add(8));
                    let mut c10 = _mm256_loadu_ps(c1_ptr);
                    let mut c11 = _mm256_loadu_ps(c1_ptr.add(8));
                    let mut c20 = _mm256_loadu_ps(c2_ptr);
                    let mut c21 = _mm256_loadu_ps(c2_ptr.add(8));
                    let mut c30 = _mm256_loadu_ps(c3_ptr);
                    let mut c31 = _mm256_loadu_ps(c3_ptr.add(8));
                    let mut c40 = _mm256_loadu_ps(c4_ptr);
                    let mut c41 = _mm256_loadu_ps(c4_ptr.add(8));
                    let mut c50 = _mm256_loadu_ps(c5_ptr);
                    let mut c51 = _mm256_loadu_ps(c5_ptr.add(8));

                    let a0_ptr = a.as_ptr().add(i * lda);
                    let a1_ptr = a.as_ptr().add((i + 1) * lda);
                    let a2_ptr = a.as_ptr().add((i + 2) * lda);
                    let a3_ptr = a.as_ptr().add((i + 3) * lda);
                    let a4_ptr = a.as_ptr().add((i + 4) * lda);
                    let a5_ptr = a.as_ptr().add((i + 5) * lda);
                    let mut b_ptr = b.as_ptr().add(j);

                    for p in 0..k {
                        let b0 = _mm256_loadu_ps(b_ptr);
                        let b1 = _mm256_loadu_ps(b_ptr.add(8));
                        let a0 = _mm256_set1_ps(*a0_ptr.add(p));
                        c00 = _mm256_fnmadd_ps(a0, b0, c00);
                        c01 = _mm256_fnmadd_ps(a0, b1, c01);
                        let a1 = _mm256_set1_ps(*a1_ptr.add(p));
                        c10 = _mm256_fnmadd_ps(a1, b0, c10);
                        c11 = _mm256_fnmadd_ps(a1, b1, c11);
                        let a2 = _mm256_set1_ps(*a2_ptr.add(p));
                        c20 = _mm256_fnmadd_ps(a2, b0, c20);
                        c21 = _mm256_fnmadd_ps(a2, b1, c21);
                        let a3 = _mm256_set1_ps(*a3_ptr.add(p));
                        c30 = _mm256_fnmadd_ps(a3, b0, c30);
                        c31 = _mm256_fnmadd_ps(a3, b1, c31);
                        let a4 = _mm256_set1_ps(*a4_ptr.add(p));
                        c40 = _mm256_fnmadd_ps(a4, b0, c40);
                        c41 = _mm256_fnmadd_ps(a4, b1, c41);
                        let a5 = _mm256_set1_ps(*a5_ptr.add(p));
                        c50 = _mm256_fnmadd_ps(a5, b0, c50);
                        c51 = _mm256_fnmadd_ps(a5, b1, c51);
                        b_ptr = b_ptr.add(ldb);
                    }

                    _mm256_storeu_ps(c0_ptr, c00);
                    _mm256_storeu_ps(c0_ptr.add(8), c01);
                    _mm256_storeu_ps(c1_ptr, c10);
                    _mm256_storeu_ps(c1_ptr.add(8), c11);
                    _mm256_storeu_ps(c2_ptr, c20);
                    _mm256_storeu_ps(c2_ptr.add(8), c21);
                    _mm256_storeu_ps(c3_ptr, c30);
                    _mm256_storeu_ps(c3_ptr.add(8), c31);
                    _mm256_storeu_ps(c4_ptr, c40);
                    _mm256_storeu_ps(c4_ptr.add(8), c41);
                    _mm256_storeu_ps(c5_ptr, c50);
                    _mm256_storeu_ps(c5_ptr.add(8), c51);
                }
                j += 16;
            }
            for jj in j_vec_end..j_end {
                for r in i..i + 6 {
                    let mut acc = c[r * ldc + jj];
                    for p in 0..k {
                        acc -= a[r * lda + p] * b[p * ldb + jj];
                    }
                    c[r * ldc + jj] = acc;
                }
            }
            i += 6;
        }
        while i < m {
            let mut j = j0;
            while j < j_vec_end {
                unsafe {
                    let c_ptr = c.as_mut_ptr().add(i * ldc + j);
                    let mut c0 = _mm256_loadu_ps(c_ptr);
                    let mut c1 = _mm256_loadu_ps(c_ptr.add(8));
                    let a_ptr = a.as_ptr().add(i * lda);
                    let mut b_ptr = b.as_ptr().add(j);
                    for p in 0..k {
                        let av = _mm256_set1_ps(*a_ptr.add(p));
                        c0 = _mm256_fnmadd_ps(av, _mm256_loadu_ps(b_ptr), c0);
                        c1 = _mm256_fnmadd_ps(av, _mm256_loadu_ps(b_ptr.add(8)), c1);
                        b_ptr = b_ptr.add(ldb);
                    }
                    _mm256_storeu_ps(c_ptr, c0);
                    _mm256_storeu_ps(c_ptr.add(8), c1);
                }
                j += 16;
            }
            for jj in j_vec_end..j_end {
                let mut acc = c[i * ldc + jj];
                for p in 0..k {
                    acc -= a[i * lda + p] * b[p * ldb + jj];
                }
                c[i * ldc + jj] = acc;
            }
            i += 1;
        }
        j0 = j_end;
    }
}

pub(crate) fn sgemm_sub_strided(
    c: &mut [f32],
    ldc: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    debug_assert!(c.len() >= (m - 1) * ldc + n);
    debug_assert!(a.len() >= (m - 1) * lda + k);
    debug_assert!(b.len() >= (k - 1) * ldb + n);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { sgemm_sub_kernel_avx2(c, ldc, a, lda, b, ldb, m, n, k) };
            return;
        }
    }

    for i in 0..m {
        let c_row = &mut c[i * ldc..i * ldc + n];
        let a_row = &a[i * lda..i * lda + k];
        for p in 0..k {
            let av = a_row[p];
            let b_row = &b[p * ldb..p * ldb + n];
            for j in 0..n {
                c_row[j] -= av * b_row[j];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum4 = _mm_add_ps(lo, hi);
    let hi2 = _mm_movehl_ps(sum4, sum4);
    let sum2 = _mm_add_ps(sum4, hi2);
    let hi1 = _mm_shuffle_ps::<1>(sum2, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, hi1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sgemm_nt_kernel_avx2(c: &mut [f32], a: &[f32], b: &[f32], m: usize, n: usize, k: usize) {
    use std::arch::x86_64::*;

    let k_vec = k & !7;
    let mut i = 0usize;
    while i + 3 <= m {
        let a0 = unsafe { a.as_ptr().add(i * k) };
        let a1 = unsafe { a.as_ptr().add((i + 1) * k) };
        let a2 = unsafe { a.as_ptr().add((i + 2) * k) };
        let mut j = 0usize;
        while j + 4 <= n {
            unsafe {
                let b0 = b.as_ptr().add(j * k);
                let b1 = b.as_ptr().add((j + 1) * k);
                let b2 = b.as_ptr().add((j + 2) * k);
                let b3 = b.as_ptr().add((j + 3) * k);

                let mut s00 = _mm256_setzero_ps();
                let mut s01 = _mm256_setzero_ps();
                let mut s02 = _mm256_setzero_ps();
                let mut s03 = _mm256_setzero_ps();
                let mut s10 = _mm256_setzero_ps();
                let mut s11 = _mm256_setzero_ps();
                let mut s12 = _mm256_setzero_ps();
                let mut s13 = _mm256_setzero_ps();
                let mut s20 = _mm256_setzero_ps();
                let mut s21 = _mm256_setzero_ps();
                let mut s22 = _mm256_setzero_ps();
                let mut s23 = _mm256_setzero_ps();

                let mut p = 0usize;
                while p < k_vec {
                    let va0 = _mm256_loadu_ps(a0.add(p));
                    let va1 = _mm256_loadu_ps(a1.add(p));
                    let va2 = _mm256_loadu_ps(a2.add(p));

                    let vb0 = _mm256_loadu_ps(b0.add(p));
                    s00 = _mm256_fmadd_ps(va0, vb0, s00);
                    s10 = _mm256_fmadd_ps(va1, vb0, s10);
                    s20 = _mm256_fmadd_ps(va2, vb0, s20);

                    let vb1 = _mm256_loadu_ps(b1.add(p));
                    s01 = _mm256_fmadd_ps(va0, vb1, s01);
                    s11 = _mm256_fmadd_ps(va1, vb1, s11);
                    s21 = _mm256_fmadd_ps(va2, vb1, s21);

                    let vb2 = _mm256_loadu_ps(b2.add(p));
                    s02 = _mm256_fmadd_ps(va0, vb2, s02);
                    s12 = _mm256_fmadd_ps(va1, vb2, s12);
                    s22 = _mm256_fmadd_ps(va2, vb2, s22);

                    let vb3 = _mm256_loadu_ps(b3.add(p));
                    s03 = _mm256_fmadd_ps(va0, vb3, s03);
                    s13 = _mm256_fmadd_ps(va1, vb3, s13);
                    s23 = _mm256_fmadd_ps(va2, vb3, s23);

                    p += 8;
                }

                let mut vals = [
                    [hsum256_ps(s00), hsum256_ps(s01), hsum256_ps(s02), hsum256_ps(s03)],
                    [hsum256_ps(s10), hsum256_ps(s11), hsum256_ps(s12), hsum256_ps(s13)],
                    [hsum256_ps(s20), hsum256_ps(s21), hsum256_ps(s22), hsum256_ps(s23)],
                ];
                for pp in k_vec..k {
                    let av0 = *a0.add(pp);
                    let av1 = *a1.add(pp);
                    let av2 = *a2.add(pp);
                    let bv = [*b0.add(pp), *b1.add(pp), *b2.add(pp), *b3.add(pp)];
                    for jj in 0..4 {
                        vals[0][jj] += av0 * bv[jj];
                        vals[1][jj] += av1 * bv[jj];
                        vals[2][jj] += av2 * bv[jj];
                    }
                }
                for rr in 0..3 {
                    let dst = &mut c[(i + rr) * n + j..(i + rr) * n + j + 4];
                    dst.copy_from_slice(&vals[rr]);
                }
            }
            j += 4;
        }
        while j < n {
            for rr in 0..3 {
                let mut acc = 0.0f32;
                let ar = &a[(i + rr) * k..(i + rr + 1) * k];
                let br = &b[j * k..(j + 1) * k];
                for p in 0..k {
                    acc += ar[p] * br[p];
                }
                c[(i + rr) * n + j] = acc;
            }
            j += 1;
        }
        i += 3;
    }
    while i < m {
        let ar = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let br = &b[j * k..(j + 1) * k];
            unsafe {
                let mut s = _mm256_setzero_ps();
                let mut p = 0usize;
                while p < k_vec {
                    s = _mm256_fmadd_ps(
                        _mm256_loadu_ps(ar.as_ptr().add(p)),
                        _mm256_loadu_ps(br.as_ptr().add(p)),
                        s,
                    );
                    p += 8;
                }
                let mut acc = hsum256_ps(s);
                for pp in k_vec..k {
                    acc += ar[pp] * br[pp];
                }
                c[i * n + j] = acc;
            }
        }
        i += 1;
    }
}

pub(crate) fn sgemm_nt(c: &mut [f32], a: &[f32], b: &[f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(c.len(), m * n);
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { sgemm_nt_kernel_avx2(c, a, b, m, n, k) };
            return;
        }
    }

    for i in 0..m {
        let ar = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let br = &b[j * k..(j + 1) * k];
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += ar[p] * br[p];
            }
            c[i * n + j] = acc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn syrk_strip_chunk_avx2(
    h_strip: &mut [f64],
    cols: usize,
    i_start: usize,
    i_end: usize,
    y: &[f32],
    tb: usize,
) {
    use std::arch::x86_64::*;

    let mut i = i_start;
    while i + 6 <= i_end {
        let j_start = i & !15;
        let j_vec_end = cols & !15;
        let mut j = j_start;
        while j < j_vec_end {
            unsafe {
                let mut c00 = _mm256_setzero_ps();
                let mut c01 = _mm256_setzero_ps();
                let mut c10 = _mm256_setzero_ps();
                let mut c11 = _mm256_setzero_ps();
                let mut c20 = _mm256_setzero_ps();
                let mut c21 = _mm256_setzero_ps();
                let mut c30 = _mm256_setzero_ps();
                let mut c31 = _mm256_setzero_ps();
                let mut c40 = _mm256_setzero_ps();
                let mut c41 = _mm256_setzero_ps();
                let mut c50 = _mm256_setzero_ps();
                let mut c51 = _mm256_setzero_ps();

                let mut y_row = y.as_ptr();
                for _t in 0..tb {
                    let b0 = _mm256_loadu_ps(y_row.add(j));
                    let b1 = _mm256_loadu_ps(y_row.add(j + 8));
                    let a0 = _mm256_set1_ps(*y_row.add(i));
                    c00 = _mm256_fmadd_ps(a0, b0, c00);
                    c01 = _mm256_fmadd_ps(a0, b1, c01);
                    let a1 = _mm256_set1_ps(*y_row.add(i + 1));
                    c10 = _mm256_fmadd_ps(a1, b0, c10);
                    c11 = _mm256_fmadd_ps(a1, b1, c11);
                    let a2 = _mm256_set1_ps(*y_row.add(i + 2));
                    c20 = _mm256_fmadd_ps(a2, b0, c20);
                    c21 = _mm256_fmadd_ps(a2, b1, c21);
                    let a3 = _mm256_set1_ps(*y_row.add(i + 3));
                    c30 = _mm256_fmadd_ps(a3, b0, c30);
                    c31 = _mm256_fmadd_ps(a3, b1, c31);
                    let a4 = _mm256_set1_ps(*y_row.add(i + 4));
                    c40 = _mm256_fmadd_ps(a4, b0, c40);
                    c41 = _mm256_fmadd_ps(a4, b1, c41);
                    let a5 = _mm256_set1_ps(*y_row.add(i + 5));
                    c50 = _mm256_fmadd_ps(a5, b0, c50);
                    c51 = _mm256_fmadd_ps(a5, b1, c51);
                    y_row = y_row.add(cols);
                }

                let mut tmp = [[0.0f32; 16]; 6];
                _mm256_storeu_ps(tmp[0].as_mut_ptr(), c00);
                _mm256_storeu_ps(tmp[0].as_mut_ptr().add(8), c01);
                _mm256_storeu_ps(tmp[1].as_mut_ptr(), c10);
                _mm256_storeu_ps(tmp[1].as_mut_ptr().add(8), c11);
                _mm256_storeu_ps(tmp[2].as_mut_ptr(), c20);
                _mm256_storeu_ps(tmp[2].as_mut_ptr().add(8), c21);
                _mm256_storeu_ps(tmp[3].as_mut_ptr(), c30);
                _mm256_storeu_ps(tmp[3].as_mut_ptr().add(8), c31);
                _mm256_storeu_ps(tmp[4].as_mut_ptr(), c40);
                _mm256_storeu_ps(tmp[4].as_mut_ptr().add(8), c41);
                _mm256_storeu_ps(tmp[5].as_mut_ptr(), c50);
                _mm256_storeu_ps(tmp[5].as_mut_ptr().add(8), c51);

                for rr in 0..6 {
                    let row_idx = i + rr;
                    let dst = &mut h_strip[(row_idx - i_start) * cols..];
                    let k_lo = row_idx.saturating_sub(j);
                    for kk in k_lo..16 {
                        dst[j + kk] += tmp[rr][kk] as f64;
                    }
                }
            }
            j += 16;
        }
        for jj in j_vec_end..cols {
            for rr in 0..6 {
                let row_idx = i + rr;
                if jj < row_idx {
                    continue;
                }
                let mut acc = 0.0f64;
                for t in 0..tb {
                    acc += (y[t * cols + row_idx] as f64) * (y[t * cols + jj] as f64);
                }
                h_strip[(row_idx - i_start) * cols + jj] += acc;
            }
        }
        i += 6;
    }
    while i < i_end {
        let j_start = i & !15;
        let j_vec_end = cols & !15;
        let mut j = j_start;
        while j < j_vec_end {
            unsafe {
                let mut c0 = _mm256_setzero_ps();
                let mut c1 = _mm256_setzero_ps();
                let mut y_row = y.as_ptr();
                for _t in 0..tb {
                    let av = _mm256_set1_ps(*y_row.add(i));
                    c0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(y_row.add(j)), c0);
                    c1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(y_row.add(j + 8)), c1);
                    y_row = y_row.add(cols);
                }
                let mut tmp = [0.0f32; 16];
                _mm256_storeu_ps(tmp.as_mut_ptr(), c0);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), c1);
                let dst = &mut h_strip[(i - i_start) * cols..];
                let k_lo = i.saturating_sub(j);
                for kk in k_lo..16 {
                    dst[j + kk] += tmp[kk] as f64;
                }
            }
            j += 16;
        }
        for jj in j_vec_end..cols {
            if jj < i {
                continue;
            }
            let mut acc = 0.0f64;
            for t in 0..tb {
                acc += (y[t * cols + i] as f64) * (y[t * cols + jj] as f64);
            }
            h_strip[(i - i_start) * cols + jj] += acc;
        }
        i += 1;
    }
}

fn syrk_strip_chunk_scalar(
    h_strip: &mut [f64],
    cols: usize,
    i_start: usize,
    i_end: usize,
    y: &[f32],
    tb: usize,
) {
    for t in 0..tb {
        let yr = &y[t * cols..(t + 1) * cols];
        for i in i_start..i_end {
            let yi = yr[i] as f64;
            let dst = &mut h_strip[(i - i_start) * cols..];
            for j in i..cols {
                dst[j] += yi * (yr[j] as f64);
            }
        }
    }
}

pub fn compute_hessian(
    x: &[f32],
    n_rows: usize,
    cols: usize,
    row_weights: Option<&[f32]>,
    num_threads: usize,
) -> Vec<f64> {
    debug_assert_eq!(x.len(), n_rows * cols);
    if let Some(w) = row_weights {
        debug_assert_eq!(w.len(), n_rows);
    }
    let mut h = vec![0.0f64; cols * cols];
    if n_rows == 0 || cols == 0 {
        return h;
    }

    let z: f64 = match row_weights {
        Some(w) => w.iter().map(|&v| v.max(0.0) as f64).sum(),
        None => n_rows as f64,
    };
    if z <= 0.0 {
        return h;
    }

    const TB: usize = 256;
    let use_avx2 = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };

    let nt = if cols >= 256 {
        num_threads.max(1).min(cols / 32)
    } else {
        1
    };

    if nt <= 1 {
        let mut y_buf = Vec::new();
        let mut t0 = 0usize;
        while t0 < n_rows {
            let tb = TB.min(n_rows - t0);
            let y_slice: &[f32] = if let Some(w) = row_weights {
                y_buf.resize(tb * cols, 0.0);
                for tt in 0..tb {
                    let s = w[t0 + tt].max(0.0).sqrt();
                    let src = &x[(t0 + tt) * cols..(t0 + tt + 1) * cols];
                    let dst = &mut y_buf[tt * cols..(tt + 1) * cols];
                    for c in 0..cols {
                        dst[c] = src[c] * s;
                    }
                }
                &y_buf[..tb * cols]
            } else {
                &x[t0 * cols..(t0 + tb) * cols]
            };
            if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    syrk_strip_chunk_avx2(&mut h, cols, 0, cols, y_slice, tb);
                }
            } else {
                syrk_strip_chunk_scalar(&mut h, cols, 0, cols, y_slice, tb);
            }
            t0 += tb;
        }
    } else {
        let weighted_storage: Option<Vec<f32>> = row_weights.map(|w| {
            let mut y = vec![0.0f32; n_rows * cols];
            for t in 0..n_rows {
                let s = w[t].max(0.0).sqrt();
                let src = &x[t * cols..(t + 1) * cols];
                let dst = &mut y[t * cols..(t + 1) * cols];
                for c in 0..cols {
                    dst[c] = src[c] * s;
                }
            }
            y
        });
        let y_all: &[f32] = weighted_storage.as_deref().unwrap_or(x);

        let mut bounds = Vec::with_capacity(nt + 1);
        bounds.push(0usize);
        for k in 1..nt {
            let frac = k as f64 / nt as f64;
            let x_pos = (1.0 - (1.0 - frac).sqrt()) * (cols as f64);
            let b = ((x_pos.round() as usize) / 6 * 6).clamp(*bounds.last().unwrap() + 1, cols - 1);
            if b > *bounds.last().unwrap() && b < cols {
                bounds.push(b);
            }
        }
        bounds.push(cols);

        std::thread::scope(|s| {
            let mut rem = h.as_mut_slice();
            for pair in bounds.windows(2) {
                let i_start = pair[0];
                let i_end = pair[1];
                let strip_len = (i_end - i_start) * cols;
                let (strip, next) = rem.split_at_mut(strip_len);
                rem = next;
                s.spawn(move || {
                    let mut t0 = 0usize;
                    while t0 < n_rows {
                        let tb = TB.min(n_rows - t0);
                        let y_slice = &y_all[t0 * cols..(t0 + tb) * cols];
                        if use_avx2 {
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                syrk_strip_chunk_avx2(strip, cols, i_start, i_end, y_slice, tb);
                            }
                        } else {
                            syrk_strip_chunk_scalar(strip, cols, i_start, i_end, y_slice, tb);
                        }
                        t0 += tb;
                    }
                });
            }
        });
    }

    let inv_z = 1.0 / z;
    for i in 0..cols {
        h[i * cols + i] *= inv_z;
        for j in (i + 1)..cols {
            let v = h[i * cols + j] * inv_z;
            h[i * cols + j] = v;
            h[j * cols + i] = v;
        }
    }
    h
}

fn reverse_cholesky_upper_inplace(r: &mut [f64], n: usize) -> bool {
    let mut col_buf = vec![0.0f64; n];
    for k in (0..n).rev() {
        let diag = r[k * n + k];
        if !diag.is_finite() || diag <= 1e-18 {
            return false;
        }
        let r_kk = diag.sqrt();
        r[k * n + k] = r_kk;
        let inv_r_kk = 1.0 / r_kk;
        for i in 0..k {
            let v = r[i * n + k] * inv_r_kk;
            r[i * n + k] = v;
            col_buf[i] = v;
        }
        for i in 0..k {
            let rik = col_buf[i];
            let row = &mut r[i * n..i * n + k];
            let cb = &col_buf[..k];
            for j in i..k {
                row[j] -= rik * cb[j];
            }
        }
    }
    true
}

fn invert_upper_triangular(r: &[f64], n: usize) -> Vec<f64> {
    let mut u = vec![0.0f64; n * n];
    for i in (0..n).rev() {
        let inv_rii = 1.0 / r[i * n + i];
        u[i * n + i] = inv_rii;
        let neg_inv = -inv_rii;
        let (u_top, u_bot) = u.split_at_mut((i + 1) * n);
        let u_row_i = &mut u_top[i * n..(i + 1) * n];
        for k in (i + 1)..n {
            let factor = neg_inv * r[i * n + k];
            if factor != 0.0 {
                let u_row_k = &u_bot[(k - (i + 1)) * n..(k - i) * n];
                for j in k..n {
                    u_row_i[j] += factor * u_row_k[j];
                }
            }
        }
    }
    u
}

pub fn ledoit_wolf_shrink_inplace(
    h: &mut [f64],
    cols: usize,
    x: &[f32],
    n_rows: usize,
    row_weights: Option<&[f32]>,
) -> f64 {
    if cols == 0 || n_rows == 0 {
        return 0.0;
    }
    let mut sum_w = 0.0f64;
    let mut sum_w2 = 0.0f64;
    let mut sum_w_norm4 = 0.0f64;
    for t in 0..n_rows {
        let wt = match row_weights {
            Some(rw) => rw[t].max(0.0) as f64,
            None => 1.0,
        };
        if wt <= 0.0 {
            continue;
        }
        sum_w += wt;
        sum_w2 += wt * wt;
        let row = &x[t * cols..(t + 1) * cols];
        let mut n2 = 0.0f64;
        for &v in row {
            let vf = v as f64;
            n2 += vf * vf;
        }
        sum_w_norm4 += wt * n2 * n2;
    }
    if sum_w <= 0.0 {
        return 1.0;
    }
    let c2 = sum_w2 / (sum_w * sum_w);
    if c2 >= 0.9999 {
        let mu: f64 = (0..cols).map(|i| h[i * cols + i]).sum::<f64>() / (cols as f64);
        h.fill(0.0);
        for i in 0..cols {
            h[i * cols + i] = mu;
        }
        return 1.0;
    }

    let mu: f64 = (0..cols).map(|i| h[i * cols + i]).sum::<f64>() / (cols as f64);
    let mut h_frob2 = 0.0f64;
    for &v in h.iter() {
        h_frob2 += v * v;
    }
    let delta2 = (h_frob2 - (cols as f64) * mu * mu).max(0.0);
    if delta2 <= 1e-30 {
        return 0.0;
    }
    let mean_norm4 = sum_w_norm4 / sum_w;
    let beta2 = ((c2 / (1.0 - c2)) * (mean_norm4 - h_frob2).max(0.0)).max(0.0);
    let alpha = (beta2 / delta2).clamp(0.0, 1.0);

    let one_m = 1.0 - alpha;
    for i in 0..cols {
        for j in 0..cols {
            h[i * cols + j] *= one_m;
        }
        h[i * cols + i] += alpha * mu;
    }
    alpha
}

pub fn compute_hinv_chol(h: &[f64], cols: usize, damp_ratio: f64) -> Vec<f32> {
    debug_assert_eq!(h.len(), cols * cols);
    let make_identity = || -> Vec<f32> {
        let mut id = vec![0.0f32; cols * cols];
        for i in 0..cols {
            id[i * cols + i] = 1.0;
        }
        id
    };

    if cols == 0 {
        return Vec::new();
    }
    let mut diag_sum = 0.0f64;
    for i in 0..cols {
        diag_sum += h[i * cols + i];
    }
    let mean_diag = diag_sum / (cols as f64);
    if !mean_diag.is_finite() || mean_diag <= 0.0 {
        return make_identity();
    }

    let base_damp = (damp_ratio * mean_diag).max(1e-12);
    let mut work = vec![0.0f64; cols * cols];
    for &mult in &[1.0f64, 2.0, 5.0, 10.0, 50.0, 100.0, 1000.0] {
        let damp = base_damp * mult;
        work.copy_from_slice(h);
        for i in 0..cols {
            work[i * cols + i] += damp;
        }
        if reverse_cholesky_upper_inplace(&mut work, cols) {
            let u_f64 = invert_upper_triangular(&work, cols);
            let mut u_f32 = vec![0.0f32; cols * cols];
            for i in 0..cols {
                for j in i..cols {
                    u_f32[i * cols + j] = u_f64[i * cols + j] as f32;
                }
            }
            return u_f32;
        }
    }
    make_identity()
}

fn reverse_cholesky_upper_inplace_parallel(r: &mut [f64], n: usize, num_threads: usize) -> bool {
    const BLK: usize = 64;
    if num_threads <= 1 || n < 256 {
        return reverse_cholesky_upper_inplace(r, n);
    }

    let mut k1 = n;
    while k1 > 0 {
        let k0 = k1.saturating_sub(BLK);
        let b = k1 - k0;

        let mut col_buf = [0.0f64; BLK];
        for k in (k0..k1).rev() {
            let diag = r[k * n + k];
            if !diag.is_finite() || diag <= 1e-18 {
                return false;
            }
            let r_kk = diag.sqrt();
            r[k * n + k] = r_kk;
            let inv_r_kk = 1.0 / r_kk;
            let k_rel = k - k0;
            for i in k0..k {
                let v = r[i * n + k] * inv_r_kk;
                r[i * n + k] = v;
                col_buf[i - k0] = v;
            }
            for i in k0..k {
                let rik = col_buf[i - k0];
                let row = &mut r[i * n..i * n + k];
                for j in i..k {
                    row[j] -= rik * col_buf[j - k0];
                }
            }
            let _ = k_rel;
        }

        if k0 == 0 {
            break;
        }

        let mut r22 = [0.0f64; BLK * BLK];
        for i in 0..b {
            for j in i..b {
                r22[i * BLK + j] = r[(k0 + i) * n + (k0 + j)];
            }
        }
        let mut r22_inv_diag = [0.0f64; BLK];
        for i in 0..b {
            r22_inv_diag[i] = 1.0 / r22[i * BLK + i];
        }

        let (top_rows, _) = r.split_at_mut(k0 * n);
        let mut r12 = vec![0.0f64; k0 * b];
        let thr_solve = num_threads.min(k0.max(1));
        if thr_solve <= 1 || k0 < 128 {
            for i in 0..k0 {
                let row = &mut top_rows[i * n + k0..i * n + k1];
                let dst = &mut r12[i * b..(i + 1) * b];
                for j in (0..b).rev() {
                    let mut sum = row[j];
                    for m in (j + 1)..b {
                        sum -= dst[m] * r22[j * BLK + m];
                    }
                    let v = sum * r22_inv_diag[j];
                    row[j] = v;
                    dst[j] = v;
                }
            }
        } else {
            let rows_per = k0.div_ceil(thr_solve);
            std::thread::scope(|s| {
                let mut tr_rem = &mut *top_rows;
                let mut r12_rem = r12.as_mut_slice();
                let mut i0 = 0usize;
                while i0 < k0 {
                    let take = rows_per.min(k0 - i0);
                    let (tr_c, tr_n) = tr_rem.split_at_mut(take * n);
                    let (r12_c, r12_n) = r12_rem.split_at_mut(take * b);
                    tr_rem = tr_n;
                    r12_rem = r12_n;
                    i0 += take;
                    let r22_ref = &r22;
                    let inv_ref = &r22_inv_diag;
                    s.spawn(move || {
                        for ri in 0..take {
                            let row = &mut tr_c[ri * n + k0..ri * n + k1];
                            let dst = &mut r12_c[ri * b..(ri + 1) * b];
                            for j in (0..b).rev() {
                                let mut sum = row[j];
                                for m in (j + 1)..b {
                                    sum -= dst[m] * r22_ref[j * BLK + m];
                                }
                                let v = sum * inv_ref[j];
                                row[j] = v;
                                dst[j] = v;
                            }
                        }
                    });
                }
            });
        }

        let thr_upd = num_threads.min((k0 / 32).max(1));
        if thr_upd <= 1 {
            for i in 0..k0 {
                let ri_sl = &r12[i * b..(i + 1) * b];
                let dst_row = &mut top_rows[i * n..i * n + k0];
                for j in i..k0 {
                    let rj_sl = &r12[j * b..(j + 1) * b];
                    let mut dot = 0.0f64;
                    for m in 0..b {
                        dot += ri_sl[m] * rj_sl[m];
                    }
                    dst_row[j] -= dot;
                }
            }
        } else {
            let mut cuts = Vec::with_capacity(thr_upd + 1);
            cuts.push(0usize);
            for t in 1..thr_upd {
                let frac = (t as f64) / (thr_upd as f64);
                let c = ((k0 as f64) * (1.0 - (1.0 - frac).sqrt())).round() as usize;
                let prev = *cuts.last().unwrap();
                cuts.push(c.clamp(prev, k0));
            }
            cuts.push(k0);

            std::thread::scope(|s| {
                let mut tr_rem = &mut *top_rows;
                let r12_ref = r12.as_slice();
                for t in 0..thr_upd {
                    let r_start = cuts[t];
                    let r_end = cuts[t + 1];
                    let take = r_end - r_start;
                    let (tr_c, tr_n) = tr_rem.split_at_mut(take * n);
                    tr_rem = tr_n;
                    if take == 0 {
                        continue;
                    }
                    s.spawn(move || {
                        for local_i in 0..take {
                            let i = r_start + local_i;
                            let ri_sl = &r12_ref[i * b..(i + 1) * b];
                            let dst_row = &mut tr_c[local_i * n..local_i * n + k0];
                            for j in i..k0 {
                                let rj_sl = &r12_ref[j * b..(j + 1) * b];
                                let mut dot = 0.0f64;
                                for m in 0..b {
                                    dot += ri_sl[m] * rj_sl[m];
                                }
                                dst_row[j] -= dot;
                            }
                        }
                    });
                }
            });
        }

        k1 = k0;
    }
    true
}

fn invert_upper_triangular_to_f32_parallel(r: &[f64], n: usize, num_threads: usize) -> Vec<f32> {
    if num_threads <= 1 || n < 256 {
        let u_f64 = invert_upper_triangular(r, n);
        let mut u_f32 = vec![0.0f32; n * n];
        for i in 0..n {
            for j in i..n {
                u_f32[i * n + j] = u_f64[i * n + j] as f32;
            }
        }
        return u_f32;
    }

    const COL_BLK: usize = 64;
    let n_blks = n.div_ceil(COL_BLK);
    let next_blk = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, usize, Vec<f32>)>> = Mutex::new(Vec::with_capacity(n_blks));
    let n_thr = num_threads.min(n_blks.max(1));

    std::thread::scope(|s| {
        for _ in 0..n_thr {
            let next_ref = &next_blk;
            let res_ref = &results;
            s.spawn(move || {
                let mut local_u = Vec::<f64>::new();
                loop {
                    let bidx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if bidx >= n_blks {
                        break;
                    }
                    let blk_id = n_blks - 1 - bidx;
                    let j0 = blk_id * COL_BLK;
                    let j1 = (j0 + COL_BLK).min(n);
                    let w = j1 - j0;
                    local_u.clear();
                    local_u.resize(j1 * w, 0.0);

                    for i in (0..j1).rev() {
                        let inv_rii = 1.0 / r[i * n + i];
                        if i >= j0 {
                            local_u[i * w + (i - j0)] = inv_rii;
                        }
                        let neg_inv = -inv_rii;
                        let (u_top, u_bot) = local_u.split_at_mut((i + 1) * w);
                        let u_row_i = &mut u_top[i * w..(i + 1) * w];
                        for k in (i + 1)..j1 {
                            let factor = neg_inv * r[i * n + k];
                            if factor != 0.0 {
                                let u_row_k = &u_bot[(k - (i + 1)) * w..(k - i) * w];
                                let jj0 = k.saturating_sub(j0);
                                for jj in jj0..w {
                                    u_row_i[jj] += factor * u_row_k[jj];
                                }
                            }
                        }
                    }

                    let mut out_f32 = vec![0.0f32; j1 * w];
                    for idx in 0..j1 * w {
                        out_f32[idx] = local_u[idx] as f32;
                    }
                    res_ref.lock().unwrap().push((j0, j1, out_f32));
                }
            });
        }
    });

    let mut u_f32 = vec![0.0f32; n * n];
    for (j0, j1, strip) in results.into_inner().unwrap() {
        let w = j1 - j0;
        for i in 0..j1 {
            let jj0 = i.saturating_sub(j0);
            let src = &strip[i * w + jj0..(i + 1) * w];
            let dst = &mut u_f32[i * n + j0 + jj0..i * n + j1];
            dst.copy_from_slice(src);
        }
    }
    u_f32
}

pub fn try_compute_hinv_chol_parallel(
    h: &[f64],
    cols: usize,
    damp_ratio: f64,
    num_threads: usize,
) -> Result<(Vec<f32>, f64), String> {
    if h.len() != cols.saturating_mul(cols) {
        return Err(format!("Hessian len {} != cols*cols ({}*{} )", h.len(), cols, cols));
    }
    if cols == 0 {
        return Err("empty Hessian (cols == 0)".into());
    }
    if !h.iter().all(|v| v.is_finite()) {
        return Err("Hessian contains non-finite (NaN/Inf) entries".into());
    }
    let mut diag_sum = 0.0f64;
    for i in 0..cols {
        diag_sum += h[i * cols + i];
    }
    let mean_diag = diag_sum / (cols as f64);
    if !mean_diag.is_finite() || mean_diag <= 0.0 {
        return Err(format!(
            "Hessian mean diagonal is non-positive or non-finite ({mean_diag:.6e})"
        ));
    }

    let base_damp = (damp_ratio * mean_diag).max(1e-12);
    let mut work = vec![0.0f64; cols * cols];
    const MULTS: &[f64] = &[1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 1000.0];
    for &mult in MULTS {
        let damp = base_damp * mult;
        work.copy_from_slice(h);
        for i in 0..cols {
            work[i * cols + i] += damp;
        }
        if reverse_cholesky_upper_inplace_parallel(&mut work, cols, num_threads) {
            let u_f32 = invert_upper_triangular_to_f32_parallel(&work, cols, num_threads);
            if u_f32.iter().all(|v| v.is_finite()) {
                return Ok((u_f32, mult));
            }
        }
    }
    Err(format!(
        "Cholesky factorization failed at all damping levels (base_damp={damp_ratio}, max_mult=1000, mean_diag={mean_diag:.6e})"
    ))
}

pub fn compute_hinv_chol_parallel(
    h: &[f64],
    cols: usize,
    damp_ratio: f64,
    num_threads: usize,
) -> Vec<f32> {
    debug_assert_eq!(h.len(), cols * cols);
    if cols == 0 {
        return Vec::new();
    }
    if let Ok((u, _)) = try_compute_hinv_chol_parallel(h, cols, damp_ratio, num_threads) {
        return u;
    }
    let mut id = vec![0.0f32; cols * cols];
    for i in 0..cols {
        id[i * cols + i] = 1.0;
    }
    id
}
