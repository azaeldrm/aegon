//! Independent CPU-reference & bit-exactness verification for every Vulkan matrix verify kernel
//! (plain and GLU, both SiLU and GeLU modes, alpha + fused PLE epilogue, Q2_G32, Q2_G64, Q3_G32,
//! Q4_G32, Q4 flat8, and all candidate kernels across real model widths and odd row counts).

use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::quant::{
    dequantize_row_q2_g32, dequantize_row_q2_g64, dequantize_row_q3_g32_bytes,
    dequantize_row_q4_g32, f32_to_f16, q2_g32_scales_offset, q2_g32_total_bytes,
    q2_g64_scales_offset, q2_g64_total_bytes, q3_g32_hi1_offset, q3_g32_scales_offset,
    q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
};
use aegon_vulkan::vk::{MatKind, MatSlice, Q4VerifyB16Variant, VerifyKernel, VkBuf, VkContext};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (u - 0.5) * 2.0 * scale
    }
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for b in dst.iter_mut() {
            *b = (self.next_u64() & 0xFF) as u8;
        }
    }
}

fn push_synthetic_mat(rng: &mut Rng, kind: MatKind, rows: usize, cols: usize, slab: &mut Vec<u8>) -> MatSlice {
    let aligned = align_up(slab.len() as u64, DATA_ALIGN) as usize;
    slab.resize(aligned, 0);
    let start = slab.len();
    match kind {
        MatKind::Q4G32 => {
            let sz = q4_g32_total_bytes(rows, cols);
            let sc_off = q4_g32_scales_offset(rows, cols);
            slab.resize(start + sz, 0);
            rng.fill_bytes(&mut slab[start..start + rows * (cols / 2)]);
            for i in 0..(rows * (cols / 32)) {
                let h = f32_to_f16(0.004 + rng.f32(0.015).abs()).to_le_bytes();
                slab[start + sc_off + i * 2..start + sc_off + i * 2 + 2].copy_from_slice(&h);
            }
            MatSlice {
                kind,
                qs_word_off: (start / 4) as u32,
                hi1_word_off: 0,
                sc_word_off: ((start + sc_off) / 4) as u32,
                rows: rows as u32,
                cols: cols as u32,
                had_log2: 0,
            }
        }
        MatKind::Q3G32 => {
            let sz = q3_g32_total_bytes(rows, cols);
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            slab.resize(start + sz, 0);
            rng.fill_bytes(&mut slab[start..start + rows * (cols / 4)]);
            rng.fill_bytes(&mut slab[start + hi1_off..start + hi1_off + rows * (cols / 8)]);
            for i in 0..(rows * (cols / 32)) {
                let h = f32_to_f16(0.008 + rng.f32(0.025).abs()).to_le_bytes();
                slab[start + sc_off + i * 2..start + sc_off + i * 2 + 2].copy_from_slice(&h);
            }
            MatSlice {
                kind,
                qs_word_off: (start / 4) as u32,
                hi1_word_off: ((start + hi1_off) / 4) as u32,
                sc_word_off: ((start + sc_off) / 4) as u32,
                rows: rows as u32,
                cols: cols as u32,
                had_log2: 0,
            }
        }
        MatKind::Q2G32 => {
            let sz = q2_g32_total_bytes(rows, cols);
            let sc_off = q2_g32_scales_offset(rows, cols);
            slab.resize(start + sz, 0);
            rng.fill_bytes(&mut slab[start..start + rows * (cols / 4)]);
            for i in 0..(rows * (cols / 32)) {
                let h = f32_to_f16(0.01 + rng.f32(0.03).abs()).to_le_bytes();
                slab[start + sc_off + i * 2..start + sc_off + i * 2 + 2].copy_from_slice(&h);
            }
            MatSlice {
                kind,
                qs_word_off: (start / 4) as u32,
                hi1_word_off: 0,
                sc_word_off: ((start + sc_off) / 4) as u32,
                rows: rows as u32,
                cols: cols as u32,
                had_log2: 0,
            }
        }
        MatKind::Q2G64 => {
            let sz = q2_g64_total_bytes(rows, cols);
            let sc_off = q2_g64_scales_offset(rows, cols);
            slab.resize(start + sz, 0);
            rng.fill_bytes(&mut slab[start..start + rows * (cols / 4)]);
            for i in 0..(rows * (cols / 64)) {
                let h = f32_to_f16(0.01 + rng.f32(0.03).abs()).to_le_bytes();
                slab[start + sc_off + i * 2..start + sc_off + i * 2 + 2].copy_from_slice(&h);
            }
            MatSlice {
                kind,
                qs_word_off: (start / 4) as u32,
                hi1_word_off: 0,
                sc_word_off: ((start + sc_off) / 4) as u32,
                rows: rows as u32,
                cols: cols as u32,
                had_log2: 0,
            }
        }
    }
}

fn dequant_row(slab: &[u8], mat: &MatSlice, r: usize, dst: &mut [f32]) {
    let cols = mat.cols as usize;
    let qs_base = (mat.qs_word_off as usize) * 4;
    let sc_base = (mat.sc_word_off as usize) * 4;
    match mat.kind {
        MatKind::Q4G32 => {
            let ng = cols / 32;
            dequantize_row_q4_g32(
                &slab[qs_base + r * (cols / 2)..qs_base + (r + 1) * (cols / 2)],
                &slab[sc_base + r * ng * 2..sc_base + (r + 1) * ng * 2],
                dst,
            );
        }
        MatKind::Q3G32 => {
            let ng = cols / 32;
            let hi1_base = (mat.hi1_word_off as usize) * 4;
            dequantize_row_q3_g32_bytes(
                &slab[qs_base + r * (cols / 4)..qs_base + (r + 1) * (cols / 4)],
                &slab[hi1_base + r * (cols / 8)..hi1_base + (r + 1) * (cols / 8)],
                &slab[sc_base + r * ng * 2..sc_base + (r + 1) * ng * 2],
                dst,
            );
        }
        MatKind::Q2G32 => {
            let ng = cols / 32;
            dequantize_row_q2_g32(
                &slab[qs_base + r * (cols / 4)..qs_base + (r + 1) * (cols / 4)],
                &slab[sc_base + r * ng * 2..sc_base + (r + 1) * ng * 2],
                dst,
            );
        }
        MatKind::Q2G64 => {
            let ng = cols / 64;
            dequantize_row_q2_g64(
                &slab[qs_base + r * (cols / 4)..qs_base + (r + 1) * (cols / 4)],
                &slab[sc_base + r * ng * 2..sc_base + (r + 1) * ng * 2],
                dst,
            );
        }
    }
}

fn gelu_tanh(v: f32) -> f32 {
    let inner = 0.79788456f32 * (v + 0.044715f32 * v * v * v);
    0.5 * v * (1.0 + inner.clamp(-10.0, 10.0).tanh())
}

fn cpu_plain(
    slab: &[u8],
    mat: &MatSlice,
    x: &[f32],
    batch: usize,
    alpha: f32,
    ple: Option<&[f32]>,
) -> Vec<f32> {
    let rows = mat.rows as usize;
    let cols = mat.cols as usize;
    let mut out = vec![0.0f32; batch * rows];
    let mut w = vec![0.0f32; cols];
    for r in 0..rows {
        dequant_row(slab, mat, r, &mut w);
        for t in 0..batch {
            let xt = &x[t * cols..(t + 1) * cols];
            let mut s = 0.0f64;
            for c in 0..cols {
                s += (w[c] as f64) * (xt[c] as f64);
            }
            let mut v = (s as f32) * alpha;
            if let Some(p) = ple {
                v = gelu_tanh(v) * p[t * rows + r];
            }
            out[t * rows + r] = v;
        }
    }
    out
}

fn cpu_glu(
    slab: &[u8],
    gate: &MatSlice,
    up: &MatSlice,
    x: &[f32],
    batch: usize,
    mode: u32,
) -> Vec<f32> {
    let rows = gate.rows as usize;
    let cols = gate.cols as usize;
    let mut out = vec![0.0f32; batch * rows];
    let mut wg = vec![0.0f32; cols];
    let mut wu = vec![0.0f32; cols];
    for r in 0..rows {
        dequant_row(slab, gate, r, &mut wg);
        dequant_row(slab, up, r, &mut wu);
        for t in 0..batch {
            let xt = &x[t * cols..(t + 1) * cols];
            let (mut sg, mut su) = (0.0f64, 0.0f64);
            for c in 0..cols {
                sg += (wg[c] as f64) * (xt[c] as f64);
                su += (wu[c] as f64) * (xt[c] as f64);
            }
            let g = sg as f32;
            let u = su as f32;
            out[t * rows + r] = if mode == 0 {
                (g / (1.0 + (-g.clamp(-20.0, 20.0)).exp())) * u
            } else {
                gelu_tanh(g) * u
            };
        }
    }
    out
}

fn read_f32(b: &VkBuf, off: usize, n: usize) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts((b.mapped as *const f32).add(off), n) }.to_vec()
}

fn rel_err(reference: &[f32], got: &[f32]) -> f32 {
    let peak = reference.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
    let mut worst = 0.0f32;
    for (a, b) in reference.iter().zip(got) {
        let d = if b.is_finite() { (a - b).abs() } else { f32::INFINITY };
        if d > worst {
            worst = d;
        }
    }
    worst / peak
}

fn diff_bits(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

#[test]
fn matrix_verify_kernels_match_cpu_and_are_bit_exact() {
    let vk = VkContext::new().expect("VkContext::new");
    let mut rng = Rng(0x51A7_9E37_79B9_7F4A);
    let mut failures = Vec::new();

    // 1. Test Q2_G32, Q2_G64, and Q4 flat8 via dispatch_mat_verify / dispatch_mat_verify_glu
    for &(kind, rows, cols) in &[
        (MatKind::Q2G32, 35usize, 1536usize),
        (MatKind::Q2G32, 64, 2560),
        (MatKind::Q2G32, 37, 6144),
        (MatKind::Q2G64, 35, 1536),
        (MatKind::Q2G64, 64, 2560),
        (MatKind::Q2G64, 37, 6144),
        (MatKind::Q4G32, 64, 256),  // Q4 flat8 (n_groups == 8, rows % 32 == 0)
        (MatKind::Q4G32, 128, 256), // Q4 flat8 larger
    ] {
        let mut slab_bytes = Vec::new();
        let m_gate = push_synthetic_mat(&mut rng, kind, rows, cols, &mut slab_bytes);
        let m_up = push_synthetic_mat(&mut rng, kind, rows, cols, &mut slab_bytes);
        let aligned = align_up(slab_bytes.len() as u64, 256) as usize;
        slab_bytes.resize(aligned, 0);
        let slab = vk.upload_device_buffer(&slab_bytes).unwrap();

        let max_b = 4usize;
        let x_data: Vec<f32> = (0..max_b * cols).map(|_| rng.f32(1.2)).collect();
        let ple_data: Vec<f32> = (0..max_b * rows).map(|_| rng.f32(1.0)).collect();
        let x_buf = vk.alloc_buffer(x_data.len() * 4, true).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(x_data.as_ptr(), x_buf.mapped as *mut f32, x_data.len()) };
        // y_buf holds [0..max_b*rows] output + [ple_off..ple_off+max_b*rows] ple input
        let ple_off = (max_b * rows + 64) as u32;
        let y_buf = vk.alloc_buffer(((ple_off as usize) + max_b * rows) * 4, true).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(
                ple_data.as_ptr(),
                (y_buf.mapped as *mut f32).add(ple_off as usize),
                ple_data.len(),
            );
        }

        // Plain (alpha=1.0, no PLE) and Plain (alpha=0.025, fused PLE)
        for &(tag, alpha, use_ple) in &[("plain", 1.0f32, false), ("ple", 0.025f32, true)] {
            let cpu = cpu_plain(
                &slab_bytes,
                &m_gate,
                &x_data,
                max_b,
                alpha,
                if use_ple { Some(&ple_data) } else { None },
            );
            let mut b1_ref = vec![0.0f32; max_b * rows];
            for t in 0..max_b {
                vk.begin_batch().unwrap();
                vk.dispatch_mat_verify(
                    &slab,
                    &m_gate,
                    None,
                    &x_buf,
                    &y_buf,
                    (t * cols / 4) as u32,
                    0,
                    1,
                    rows as u32,
                    alpha,
                    if use_ple { ple_off + (t * rows) as u32 } else { 0 },
                    rows as u32,
                )
                .unwrap();
                vk.submit_and_wait().unwrap();
                b1_ref[t * rows..(t + 1) * rows].copy_from_slice(&read_f32(&y_buf, 0, rows));
            }
            let err = rel_err(&cpu, &b1_ref);
            if !(err < 1e-4) {
                failures.push(format!("{kind:?} {tag} {rows}x{cols}: cpu rel_err={err:.3e}"));
            }
            for b in 2..=max_b {
                vk.begin_batch().unwrap();
                vk.dispatch_mat_verify(
                    &slab,
                    &m_gate,
                    None,
                    &x_buf,
                    &y_buf,
                    0,
                    0,
                    b as u32,
                    rows as u32,
                    alpha,
                    if use_ple { ple_off } else { 0 },
                    rows as u32,
                )
                .unwrap();
                vk.submit_and_wait().unwrap();
                let got = read_f32(&y_buf, 0, b * rows);
                let db = diff_bits(&b1_ref[..b * rows], &got);
                if db != 0 {
                    failures.push(format!("{kind:?} {tag} {rows}x{cols} B={b}: {db} differing bits vs B=1"));
                }
            }
        }

        // GLU both modes (skip for Q4 flat8 256-col check)
        if cols >= 1536 {
            for mode in 0..=1u32 {
                let cpu = cpu_glu(&slab_bytes, &m_gate, &m_up, &x_data, max_b, mode);
                let mut b1_ref = vec![0.0f32; max_b * rows];
                for t in 0..max_b {
                    vk.begin_batch().unwrap();
                    vk.dispatch_mat_verify_glu(
                        &slab,
                        &m_gate,
                        &m_up,
                        &x_buf,
                        &y_buf,
                        (t * cols / 4) as u32,
                        0,
                        ple_off,
                        1,
                        rows as u32,
                        mode,
                    )
                    .unwrap();
                    vk.submit_and_wait().unwrap();
                    b1_ref[t * rows..(t + 1) * rows].copy_from_slice(&read_f32(&y_buf, 0, rows));
                }
                let err = rel_err(&cpu, &b1_ref);
                if !(err < 1e-4) {
                    failures.push(format!("{kind:?} glu(m={mode}) {rows}x{cols}: cpu rel_err={err:.3e}"));
                }
                for b in 2..=max_b {
                    vk.begin_batch().unwrap();
                    vk.dispatch_mat_verify_glu(
                        &slab,
                        &m_gate,
                        &m_up,
                        &x_buf,
                        &y_buf,
                        0,
                        0,
                        ple_off,
                        b as u32,
                        rows as u32,
                        mode,
                    )
                    .unwrap();
                    vk.submit_and_wait().unwrap();
                    let got = read_f32(&y_buf, 0, b * rows);
                    let db = diff_bits(&b1_ref[..b * rows], &got);
                    if db != 0 {
                        failures.push(format!(
                            "{kind:?} glu(m={mode}) {rows}x{cols} B={b}: {db} differing bits vs B=1"
                        ));
                    }
                }
            }
        }

        vk.free_buffer(slab);
        vk.free_buffer(x_buf);
        vk.free_buffer(y_buf);
    }

    // 1. Ensure lazy B=5..8 dp4a pipelines are NOT compiled after startup or B<=4 dispatches.
    assert_eq!(
        vk.dp4a_b8_compiled_count(),
        0,
        "B=5..8 dp4a pipelines must stay uncompiled when only B<=4 has been dispatched"
    );

    // 2. Test ALL Q3_G32 and Q4_G32 candidates (and every Q4 B=5..16 DP4A variant) across real
    //    dense-model widths, non-multiples of 64 groups, odd row counts not divisible by any tile,
    //    and every B = 1..=16!
    let mut cands = Vec::new();
    for &k in VerifyKernel::ALL {
        match vk.build_verify_candidate(k, false) {
            Ok(c) => cands.push(c),
            Err(e) => println!("note: skipping unsupported candidate {}: {e}", k.name()),
        }
    }

    let test_shapes: &[(MatKind, usize, usize)] = &[
        (MatKind::Q3G32, 35, 1536),
        (MatKind::Q3G32, 64, 2048),
        (MatKind::Q3G32, 37, 2560),
        (MatKind::Q3G32, 19, 6144),
        (MatKind::Q3G32, 17, 10240),
        (MatKind::Q4G32, 35, 1536),  // 48 groups (< 64)
        (MatKind::Q4G32, 67, 2048),  // 64 groups, odd rows not divisible by 2/4/5/8/10/16/32
        (MatKind::Q4G32, 37, 2080),  // 65 groups (odd & non-multiple of 64!)
        (MatKind::Q4G32, 37, 2560),  // 80 groups (non-multiple of 64)
        (MatKind::Q4G32, 19, 6144),  // 192 groups, odd rows
        (MatKind::Q4G32, 17, 10240), // 320 groups, odd rows
    ];

    for &(kind, rows, cols) in test_shapes {
        let mut slab_bytes = Vec::new();
        let m_gate = push_synthetic_mat(&mut rng, kind, rows, cols, &mut slab_bytes);
        let m_up = push_synthetic_mat(&mut rng, kind, rows, cols, &mut slab_bytes);
        let aligned = align_up(slab_bytes.len() as u64, 256) as usize;
        slab_bytes.resize(aligned, 0);
        let slab = vk.upload_device_buffer(&slab_bytes).unwrap();

        let max_b = 16usize; // covers B=1..4 + all B=5..16 variants (and Q3 B=5..8 + chunked B=9..16)
        let x_data: Vec<f32> = (0..max_b * cols).map(|_| rng.f32(1.2)).collect();
        let ple_data: Vec<f32> = (0..max_b * rows).map(|_| rng.f32(1.0)).collect();
        let x_buf = vk.alloc_buffer(x_data.len() * 4, true).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(x_data.as_ptr(), x_buf.mapped as *mut f32, x_data.len()) };
        let ple_off = (max_b * rows + 64) as u32;
        let y_buf = vk.alloc_buffer(((ple_off as usize) + max_b * rows) * 4, true).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(
                ple_data.as_ptr(),
                (y_buf.mapped as *mut f32).add(ple_off as usize),
                ple_data.len(),
            );
        }

        let cpu_p = cpu_plain(&slab_bytes, &m_gate, &x_data, max_b, 1.0, None);
        let cpu_ple = cpu_plain(&slab_bytes, &m_gate, &x_data, max_b, 0.03125, Some(&ple_data));
        let cpu_g0 = cpu_glu(&slab_bytes, &m_gate, &m_up, &x_data, max_b, 0);
        let cpu_g1 = cpu_glu(&slab_bytes, &m_gate, &m_up, &x_data, max_b, 1);

        for cand in &cands {
            let tol = match cand.kind {
                VerifyKernel::Dp4a => 3.5e-2f32,
                _ => 1e-4f32,
            };
            let b16_variants: &[Q4VerifyB16Variant] = if cand.kind == VerifyKernel::Dp4a && kind == MatKind::Q4G32 {
                Q4VerifyB16Variant::ALL
            } else {
                &[Q4VerifyB16Variant::B8]
            };

            // Plain + PLE
            for (tag, alpha, use_ple, cpu_ref) in [
                ("plain", 1.0f32, false, &cpu_p),
                ("ple", 0.03125f32, true, &cpu_ple),
            ] {
                let mut b1_ref = vec![0.0f32; max_b * rows];
                for t in 0..max_b {
                    vk.begin_batch().unwrap();
                    vk.dispatch_verify_mat_with_b16(
                        cand.kind,
                        Q4VerifyB16Variant::B8,
                        &cand.q4_gemm,
                        &cand.q3_gemm,
                        &slab,
                        &m_gate,
                        None,
                        &x_buf,
                        &y_buf,
                        (t * cols / 4) as u32,
                        0,
                        1,
                        rows as u32,
                        alpha,
                        if use_ple { ple_off + (t * rows) as u32 } else { 0 },
                        rows as u32,
                    )
                    .unwrap();
                    vk.submit_and_wait().unwrap();
                    b1_ref[t * rows..(t + 1) * rows].copy_from_slice(&read_f32(&y_buf, 0, rows));
                }
                let err = rel_err(cpu_ref, &b1_ref);
                if !(err < tol) {
                    failures.push(format!(
                        "{} {kind:?} {tag} {rows}x{cols}: cpu rel_err={err:.3e} >= {tol:.1e}",
                        cand.kind.name()
                    ));
                }
                for &var in b16_variants {
                    for b in 1..=max_b {
                        vk.begin_batch().unwrap();
                        vk.dispatch_verify_mat_with_b16(
                            cand.kind,
                            var,
                            &cand.q4_gemm,
                            &cand.q3_gemm,
                            &slab,
                            &m_gate,
                            None,
                            &x_buf,
                            &y_buf,
                            0,
                            0,
                            b as u32,
                            rows as u32,
                            alpha,
                            if use_ple { ple_off } else { 0 },
                            rows as u32,
                        )
                        .unwrap();
                        vk.submit_and_wait().unwrap();
                        let got = read_f32(&y_buf, 0, b * rows);
                        let db = diff_bits(&b1_ref[..b * rows], &got);
                        if db != 0 {
                            failures.push(format!(
                                "{}/{} {kind:?} {tag} {rows}x{cols} B={b}: {db} differing bits vs B=1",
                                cand.kind.name(),
                                var.name()
                            ));
                        }
                    }
                }
            }

            // GLU mode 0 (SiLU) and mode 1 (GeLU)
            for (mode, cpu_ref) in [(0u32, &cpu_g0), (1u32, &cpu_g1)] {
                let mut b1_ref = vec![0.0f32; max_b * rows];
                for t in 0..max_b {
                    vk.begin_batch().unwrap();
                    vk.dispatch_verify_glu_with_b16(
                        cand.kind,
                        Q4VerifyB16Variant::B8,
                        &cand.q4_glu,
                        &cand.q3_glu,
                        &slab,
                        &m_gate,
                        &m_up,
                        &x_buf,
                        &y_buf,
                        (t * cols / 4) as u32,
                        0,
                        1,
                        rows as u32,
                        mode,
                    )
                    .unwrap();
                    vk.submit_and_wait().unwrap();
                    b1_ref[t * rows..(t + 1) * rows].copy_from_slice(&read_f32(&y_buf, 0, rows));
                }
                let err = rel_err(cpu_ref, &b1_ref);
                if !(err < tol) {
                    failures.push(format!(
                        "{} {kind:?} glu(m={mode}) {rows}x{cols}: cpu rel_err={err:.3e} >= {tol:.1e}",
                        cand.kind.name()
                    ));
                }
                for &var in b16_variants {
                    for b in 1..=max_b {
                        vk.begin_batch().unwrap();
                        vk.dispatch_verify_glu_with_b16(
                            cand.kind,
                            var,
                            &cand.q4_glu,
                            &cand.q3_glu,
                            &slab,
                            &m_gate,
                            &m_up,
                            &x_buf,
                            &y_buf,
                            0,
                            0,
                            b as u32,
                            rows as u32,
                            mode,
                        )
                        .unwrap();
                        vk.submit_and_wait().unwrap();
                        let got = read_f32(&y_buf, 0, b * rows);
                        let db = diff_bits(&b1_ref[..b * rows], &got);
                        if db != 0 {
                            failures.push(format!(
                                "{}/{} {kind:?} glu(m={mode}) {rows}x{cols} B={b}: {db} differing bits vs B=1",
                                cand.kind.name(),
                                var.name()
                            ));
                        }
                    }
                }
            }
        }

        vk.free_buffer(slab);
        vk.free_buffer(x_buf);
        vk.free_buffer(y_buf);
    }

    if vk.has_dp4a {
        assert_eq!(
            vk.dp4a_b8_compiled_count(),
            34,
            "expected all 34 lazy B=5..16 dp4a pipelines (16 legacy B=5..8 + 18 Q4 lane/tiled/reg N_TB=2..4) to be compiled"
        );
    }

    for c in cands {
        vk.destroy_verify_candidate(c);
    }
    assert!(
        failures.is_empty(),
        "matrix verify kernel check failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}
