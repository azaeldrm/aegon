use super::*;

#[derive(Debug, Clone, Default)]
pub struct ExpertSensitivity {
    pub layer: usize,
    pub expert: usize,
    pub n_fit: usize,
    pub sig: f64,
    pub err_q2g64: f64,
    pub err_q3g32: f64,
    pub s_max: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixedAllocConfig {
    pub budget: f64,
    pub alpha: f64,
    pub layer_normalized: bool,
    pub per_layer: bool,
    pub pin_super: usize,
    pub pin_edge_layers: usize,
}

impl Default for MixedAllocConfig {
    fn default() -> Self {
        Self {
            budget: 1.00,
            alpha: DEFAULT_MOE_MIXED_ALPHA,
            layer_normalized: false,
            per_layer: false,
            pin_super: DEFAULT_MOE_MIXED_PIN_SUPER,
            pin_edge_layers: 0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LayerAllocSummary {
    pub layer: usize,
    pub q3_count: usize,
    pub q2g64_count: usize,
    pub pinned_super_count: usize,
    pub expert_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct MixedAllocPlan {
    pub config: MixedAllocConfig,
    pub first_moe_layer: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub dtypes: Vec<Vec<ExpertDType>>,
    pub pinned_super: Vec<(usize, usize, f32)>,
    pub layers: Vec<LayerAllocSummary>,
    pub total_q3: usize,
    pub total_q2g64: usize,
    pub total_expert_bytes: u64,
    pub uniform_q2g32_bytes: u64,
    pub budget_bytes: u64,
}

impl MixedAllocPlan {
    pub fn layer_summary(&self, layer: usize) -> Option<&LayerAllocSummary> {
        if layer < self.first_moe_layer || layer >= self.num_layers {
            return None;
        }
        self.layers.get(layer - self.first_moe_layer)
    }

    pub fn print_stderr(&self) {
        let obj = if self.config.per_layer {
            "per-layer"
        } else if self.config.layer_normalized {
            "layer-norm"
        } else {
            "raw"
        };
        let ratio = if self.uniform_q2g32_bytes > 0 {
            self.total_expert_bytes as f64 / self.uniform_q2g32_bytes as f64
        } else {
            0.0
        };
        eprintln!(
            "Stage 3 mixed-precision allocation [budget={:.3}x | alpha={:.2} | obj={} | pin_super={} ({} pinned)]:",
            self.config.budget,
            self.config.alpha,
            obj,
            self.config.pin_super,
            self.pinned_super.len(),
        );
        eprintln!(
            "  {:>5} | {:>6} | {:>6} | {:>6} | {:>12}",
            "layer", "Q3_G32", "Q2_G64", "pinned", "expert_MiB"
        );
        for ls in &self.layers {
            eprintln!(
                "  L{:02}   | {:>6} | {:>6} | {:>6} | {:>12.2}",
                ls.layer,
                ls.q3_count,
                ls.q2g64_count,
                ls.pinned_super_count,
                ls.expert_bytes as f64 / (1024.0 * 1024.0),
            );
        }
        eprintln!(
            "  TOTAL | {:>6} | {:>6} | {:>6} | {:>12.2} ({} B = {:.4}x uniform Q2_G32)",
            self.total_q3,
            self.total_q2g64,
            self.pinned_super.len(),
            self.total_expert_bytes as f64 / (1024.0 * 1024.0),
            self.total_expert_bytes,
            ratio,
        );
    }
}

#[cfg(target_arch = "x86_64")]
fn transpose_nk_to_kn(src: &[f32], dst: &mut [f32], n: usize, k: usize) {
    const T: usize = 16;
    let mut r0 = 0usize;
    while r0 < n {
        let r_end = (r0 + T).min(n);
        let mut c0 = 0usize;
        while c0 < k {
            let c_end = (c0 + T).min(k);
            for r in r0..r_end {
                let srow = &src[r * k..];
                for c in c0..c_end {
                    dst[c * n + r] = srow[c];
                }
            }
            c0 = c_end;
        }
        r0 = r_end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sgemm_nn_avx2(c: &mut [f32], a: &[f32], bt: &[f32], m: usize, n: usize, k: usize) {
    use std::arch::x86_64::*;

    c.fill(0.0);
    const KC: usize = 256;
    const NC: usize = 128;

    let mut p0 = 0usize;
    while p0 < k {
        let p_end = (p0 + KC).min(k);
        let mut j0 = 0usize;
        while j0 < n {
            let j_end = (j0 + NC).min(n);
            let j_vec_end = j0 + ((j_end - j0) & !15);
            let mut i = 0usize;
            while i + 6 <= m {
                let mut j = j0;
                while j < j_vec_end {
                    unsafe {
                        let c0p = c.as_mut_ptr().add(i * n + j);
                        let c1p = c.as_mut_ptr().add((i + 1) * n + j);
                        let c2p = c.as_mut_ptr().add((i + 2) * n + j);
                        let c3p = c.as_mut_ptr().add((i + 3) * n + j);
                        let c4p = c.as_mut_ptr().add((i + 4) * n + j);
                        let c5p = c.as_mut_ptr().add((i + 5) * n + j);

                        let mut c00 = _mm256_loadu_ps(c0p);
                        let mut c01 = _mm256_loadu_ps(c0p.add(8));
                        let mut c10 = _mm256_loadu_ps(c1p);
                        let mut c11 = _mm256_loadu_ps(c1p.add(8));
                        let mut c20 = _mm256_loadu_ps(c2p);
                        let mut c21 = _mm256_loadu_ps(c2p.add(8));
                        let mut c30 = _mm256_loadu_ps(c3p);
                        let mut c31 = _mm256_loadu_ps(c3p.add(8));
                        let mut c40 = _mm256_loadu_ps(c4p);
                        let mut c41 = _mm256_loadu_ps(c4p.add(8));
                        let mut c50 = _mm256_loadu_ps(c5p);
                        let mut c51 = _mm256_loadu_ps(c5p.add(8));

                        let a0p = a.as_ptr().add(i * k);
                        let a1p = a.as_ptr().add((i + 1) * k);
                        let a2p = a.as_ptr().add((i + 2) * k);
                        let a3p = a.as_ptr().add((i + 3) * k);
                        let a4p = a.as_ptr().add((i + 4) * k);
                        let a5p = a.as_ptr().add((i + 5) * k);
                        let mut bp = bt.as_ptr().add(p0 * n + j);

                        for p in p0..p_end {
                            let b0 = _mm256_loadu_ps(bp);
                            let b1 = _mm256_loadu_ps(bp.add(8));
                            let a0 = _mm256_set1_ps(*a0p.add(p));
                            c00 = _mm256_fmadd_ps(a0, b0, c00);
                            c01 = _mm256_fmadd_ps(a0, b1, c01);
                            let a1 = _mm256_set1_ps(*a1p.add(p));
                            c10 = _mm256_fmadd_ps(a1, b0, c10);
                            c11 = _mm256_fmadd_ps(a1, b1, c11);
                            let a2 = _mm256_set1_ps(*a2p.add(p));
                            c20 = _mm256_fmadd_ps(a2, b0, c20);
                            c21 = _mm256_fmadd_ps(a2, b1, c21);
                            let a3 = _mm256_set1_ps(*a3p.add(p));
                            c30 = _mm256_fmadd_ps(a3, b0, c30);
                            c31 = _mm256_fmadd_ps(a3, b1, c31);
                            let a4 = _mm256_set1_ps(*a4p.add(p));
                            c40 = _mm256_fmadd_ps(a4, b0, c40);
                            c41 = _mm256_fmadd_ps(a4, b1, c41);
                            let a5 = _mm256_set1_ps(*a5p.add(p));
                            c50 = _mm256_fmadd_ps(a5, b0, c50);
                            c51 = _mm256_fmadd_ps(a5, b1, c51);
                            bp = bp.add(n);
                        }

                        _mm256_storeu_ps(c0p, c00);
                        _mm256_storeu_ps(c0p.add(8), c01);
                        _mm256_storeu_ps(c1p, c10);
                        _mm256_storeu_ps(c1p.add(8), c11);
                        _mm256_storeu_ps(c2p, c20);
                        _mm256_storeu_ps(c2p.add(8), c21);
                        _mm256_storeu_ps(c3p, c30);
                        _mm256_storeu_ps(c3p.add(8), c31);
                        _mm256_storeu_ps(c4p, c40);
                        _mm256_storeu_ps(c4p.add(8), c41);
                        _mm256_storeu_ps(c5p, c50);
                        _mm256_storeu_ps(c5p.add(8), c51);
                    }
                    j += 16;
                }
                for jj in j_vec_end..j_end {
                    for rr in i..i + 6 {
                        let mut acc = c[rr * n + jj];
                        for p in p0..p_end {
                            acc += a[rr * k + p] * bt[p * n + jj];
                        }
                        c[rr * n + jj] = acc;
                    }
                }
                i += 6;
            }
            while i < m {
                let mut j = j0;
                while j < j_vec_end {
                    unsafe {
                        let cp = c.as_mut_ptr().add(i * n + j);
                        let mut c0 = _mm256_loadu_ps(cp);
                        let mut c1 = _mm256_loadu_ps(cp.add(8));
                        let ap = a.as_ptr().add(i * k);
                        let mut bp = bt.as_ptr().add(p0 * n + j);
                        for p in p0..p_end {
                            let av = _mm256_set1_ps(*ap.add(p));
                            c0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bp), c0);
                            c1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bp.add(8)), c1);
                            bp = bp.add(n);
                        }
                        _mm256_storeu_ps(cp, c0);
                        _mm256_storeu_ps(cp.add(8), c1);
                    }
                    j += 16;
                }
                for jj in j_vec_end..j_end {
                    let mut acc = c[i * n + jj];
                    for p in p0..p_end {
                        acc += a[i * k + p] * bt[p * n + jj];
                    }
                    c[i * n + jj] = acc;
                }
                i += 1;
            }
            j0 = j_end;
        }
        p0 = p_end;
    }
}

fn sgemm_nt_fast(c: &mut [f32], a: &[f32], b: &[f32], bt: &mut [f32], m: usize, n: usize, k: usize) {
    let _ = bt;
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            transpose_nk_to_kn(b, &mut bt[..k * n], n, k);
            unsafe { sgemm_nn_avx2(c, a, &bt[..k * n], m, n, k) };
            return;
        }
    }
    sgemm_nt(c, a, b, m, n, k);
}

fn load_gguf_expert_rotated(
    weights: &WeightSource,
    name: &str,
    eid: usize,
    rows: usize,
    cols: usize,
    had_log2: u32,
    dst: &mut [f32],
) -> Result<(), String> {
    match weights.expert_matrix(name, eid)? {
        TensorView::Gguf {
            ggml_type,
            bytes,
            rows: r,
            cols: c,
        } => {
            if r != rows || c != cols {
                return Err(format!(
                    "{name}[{eid}] shape mismatch: got [{r}, {c}], expected [{rows}, {cols}]"
                ));
            }
            let stride = ggml_type.row_bytes(cols)?;
            for row in 0..rows {
                let d = &mut dst[row * cols..(row + 1) * cols];
                dequantize_gguf_row(ggml_type, &bytes[row * stride..(row + 1) * stride], d)?;
                if had_log2 > 0 {
                    fwht_inplace(d, had_log2);
                }
            }
            Ok(())
        }
        _ => Err(format!("expected GGUF tensor for {name}")),
    }
}

pub fn compute_layer_expert_sensitivities_with<F>(
    calib: &CalibLayer,
    layer: usize,
    hs: usize,
    inter: usize,
    num_experts: usize,
    had_log2: u32,
    fit_tokens: usize,
    num_threads: usize,
    load_expert: F,
) -> Result<Vec<ExpertSensitivity>, String>
where
    F: Fn(usize, &mut [f32], &mut [f32], &mut [f32]) -> Result<(), String> + Sync,
{
    let mut recs: Vec<ExpertSensitivity> = (0..num_experts)
        .map(|e| ExpertSensitivity {
            layer,
            expert: e,
            ..Default::default()
        })
        .collect();
    if fit_tokens == 0 || num_experts == 0 {
        return Ok(recs);
    }

    let routes = calib.expert_routes(0, fit_tokens, num_experts);

    let nt = num_threads.max(1).min(num_experts);
    let next_e = AtomicUsize::new(0);
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    let recs_ptr = recs.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for _ in 0..nt {
            let routes_ref = &routes;
            let err_ref = &first_err;
            let load_ref = &load_expert;
            let next_ref = &next_e;
            s.spawn(move || {
                let mut wg = vec![0.0f32; inter * hs];
                let mut wu = vec![0.0f32; inter * hs];
                let mut wd = vec![0.0f32; hs * inter];
                let mut wg_q = vec![0.0f32; inter * hs];
                let mut wu_q = vec![0.0f32; inter * hs];
                let mut wd_q = vec![0.0f32; hs * inter];
                let mut bt = vec![0.0f32; inter * hs];
                let mut x_e = Vec::<f32>::new();
                let mut g_out = Vec::<f32>::new();
                let mut u_out = Vec::<f32>::new();
                let mut y_true = Vec::<f32>::new();
                let mut y_hat = Vec::<f32>::new();

                loop {
                    let e = next_ref.fetch_add(1, Ordering::Relaxed);
                    if e >= num_experts {
                        break;
                    }
                    if err_ref.lock().unwrap().is_some() {
                        break;
                    }
                    let rt = &routes_ref[e];
                    let n = rt.len();
                    let mut rec = ExpertSensitivity {
                        layer,
                        expert: e,
                        n_fit: n,
                        ..Default::default()
                    };
                    if n == 0 {
                        unsafe {
                            *(recs_ptr as *mut ExpertSensitivity).add(e) = rec;
                        }
                        continue;
                    }

                    if let Err(err) = load_ref(e, &mut wg, &mut wu, &mut wd) {
                        let mut guard = err_ref.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(err);
                        }
                        break;
                    }

                    x_e.resize(n * hs, 0.0);
                    for (i, &(tok, _)) in rt.iter().enumerate() {
                        x_e[i * hs..(i + 1) * hs]
                            .copy_from_slice(&calib.x_rot[tok * hs..(tok + 1) * hs]);
                    }
                    g_out.resize(n * inter, 0.0);
                    u_out.resize(n * inter, 0.0);
                    y_true.resize(n * hs, 0.0);
                    y_hat.resize(n * hs, 0.0);

                    sgemm_nt_fast(&mut g_out, &x_e, &wg, &mut bt, n, inter, hs);
                    sgemm_nt_fast(&mut u_out, &x_e, &wu, &mut bt, n, inter, hs);
                    for i in 0..n {
                        let gr = &mut g_out[i * inter..(i + 1) * inter];
                        let ur = &u_out[i * inter..(i + 1) * inter];
                        for j in 0..inter {
                            gr[j] = silu(gr[j]) * ur[j];
                        }
                        if had_log2 > 0 {
                            fwht_inplace(gr, had_log2);
                        }
                    }
                    sgemm_nt_fast(&mut y_true, &g_out, &wd, &mut bt, n, hs, inter);

                    for (i, &(_, rw)) in rt.iter().enumerate() {
                        let yr = &y_true[i * hs..(i + 1) * hs];
                        let mut norm2 = 0.0f64;
                        let mut inf_norm = 0.0f32;
                        for &v in yr {
                            let vf = v as f64;
                            norm2 += vf * vf;
                            let av = v.abs();
                            if av > inf_norm {
                                inf_norm = av;
                            }
                        }
                        let w2 = (rw as f64) * (rw as f64);
                        rec.sig += w2 * norm2;
                        if inf_norm > rec.s_max {
                            rec.s_max = inf_norm;
                        }
                    }

                    for fmt in [ExpertDType::Q2G64, ExpertDType::Q3G32] {
                        rtn_quantize_dequant_fmt(&wg, inter, hs, fmt, &mut wg_q);
                        rtn_quantize_dequant_fmt(&wu, inter, hs, fmt, &mut wu_q);
                        rtn_quantize_dequant_fmt(&wd, hs, inter, fmt, &mut wd_q);

                        sgemm_nt_fast(&mut g_out, &x_e, &wg_q, &mut bt, n, inter, hs);
                        sgemm_nt_fast(&mut u_out, &x_e, &wu_q, &mut bt, n, inter, hs);
                        for i in 0..n {
                            let gr = &mut g_out[i * inter..(i + 1) * inter];
                            let ur = &u_out[i * inter..(i + 1) * inter];
                            for j in 0..inter {
                                gr[j] = silu(gr[j]) * ur[j];
                            }
                            if had_log2 > 0 {
                                fwht_inplace(gr, had_log2);
                            }
                        }
                        sgemm_nt_fast(&mut y_hat, &g_out, &wd_q, &mut bt, n, hs, inter);

                        let mut err_sum = 0.0f64;
                        for (i, &(_, rw)) in rt.iter().enumerate() {
                            let yt = &y_true[i * hs..(i + 1) * hs];
                            let yh = &y_hat[i * hs..(i + 1) * hs];
                            let mut d2 = 0.0f64;
                            for r in 0..hs {
                                let d = (yt[r] - yh[r]) as f64;
                                d2 += d * d;
                            }
                            let w2 = (rw as f64) * (rw as f64);
                            err_sum += w2 * d2;
                        }
                        if fmt == ExpertDType::Q2G64 {
                            rec.err_q2g64 = err_sum;
                        } else {
                            rec.err_q3g32 = err_sum;
                        }
                    }

                    unsafe {
                        *(recs_ptr as *mut ExpertSensitivity).add(e) = rec;
                    }
                }
            });
        }
    });

    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(e);
    }
    Ok(recs)
}

pub fn compute_layer_expert_sensitivities(
    weights: &WeightSource,
    calib: &CalibLayer,
    layer: usize,
    hs: usize,
    inter: usize,
    num_experts: usize,
    had_log2: u32,
    fit_tokens: usize,
    num_threads: usize,
) -> Result<Vec<ExpertSensitivity>, String> {
    let g_name = format!("blk.{layer}.ffn_gate_exps.weight");
    let u_name = format!("blk.{layer}.ffn_up_exps.weight");
    let d_name = format!("blk.{layer}.ffn_down_exps.weight");
    compute_layer_expert_sensitivities_with(
        calib,
        layer,
        hs,
        inter,
        num_experts,
        had_log2,
        fit_tokens,
        num_threads,
        |e, wg, wu, wd| {
            load_gguf_expert_rotated(weights, &g_name, e, inter, hs, had_log2, wg)?;
            load_gguf_expert_rotated(weights, &u_name, e, inter, hs, had_log2, wu)?;
            load_gguf_expert_rotated(weights, &d_name, e, hs, inter, had_log2, wd)?;
            Ok(())
        },
    )
}

pub fn allocate_mixed_experts_from_layer(
    sensitivities: &[ExpertSensitivity],
    first_moe_layer: usize,
    num_layers: usize,
    num_experts: usize,
    hs: usize,
    inter: usize,
    config: MixedAllocConfig,
) -> Result<MixedAllocPlan, String> {
    if !config.budget.is_finite() || config.budget <= 0.0 {
        return Err(format!("invalid --moe-mixed budget {}", config.budget));
    }
    if !config.alpha.is_finite() || !(0.0..=1.0).contains(&config.alpha) {
        return Err(format!(
            "invalid --moe-mixed-alpha {} (must be in [0.0, 1.0])",
            config.alpha
        ));
    }
    if config.per_layer && config.layer_normalized {
        return Err(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-layer-norm".into(),
        );
    }
    if config.per_layer && config.pin_edge_layers > 0 {
        return Err(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-pin-edge-layers".into(),
        );
    }
    if first_moe_layer >= num_layers {
        return Err(format!(
            "first_moe_layer ({first_moe_layer}) >= num_layers ({num_layers})"
        ));
    }
    let moe_layers = num_layers - first_moe_layer;
    let n_total = moe_layers * num_experts;
    if sensitivities.len() != n_total {
        return Err(format!(
            "sensitivities len {} != moe_layers({moe_layers}) * num_experts({num_experts}) ({n_total})",
            sensitivities.len()
        ));
    }

    let b_q2g64 = ExpertDType::Q2G64.record_bytes(hs, inter) as u64;
    let b_q2g32 = ExpertDType::Q2G32.record_bytes(hs, inter) as u64;
    let b_q3g32 = ExpertDType::Q3G32.record_bytes(hs, inter) as u64;
    if b_q3g32 <= b_q2g64 {
        return Err("Q3_G32 record size must exceed Q2_G64 record size".into());
    }
    let delta_bytes = b_q3g32 - b_q2g64;
    let uniform_q2g32_bytes = (n_total as u64) * b_q2g32;
    let budget_bytes = ((uniform_q2g32_bytes as f64) * config.budget).round() as u64;
    let min_bytes = (n_total as u64) * b_q2g64;
    let max_bytes = (n_total as u64) * b_q3g32;
    if budget_bytes < min_bytes {
        return Err(format!(
            "--moe-mixed budget {:.4}x ({budget_bytes} B) is smaller than all-Q2_G64 minimum ({min_bytes} B = {:.4}x)",
            config.budget,
            min_bytes as f64 / uniform_q2g32_bytes.max(1) as f64
        ));
    }

    let mut grid: Vec<Option<&ExpertSensitivity>> = vec![None; n_total];
    for r in sensitivities {
        if r.layer < first_moe_layer || r.layer >= num_layers || r.expert >= num_experts {
            return Err(format!(
                "sensitivity record out of range: layer={} (expected {}..{}) expert={}",
                r.layer, first_moe_layer, num_layers, r.expert
            ));
        }
        let li = r.layer - first_moe_layer;
        grid[li * num_experts + r.expert] = Some(r);
    }
    let recs: Vec<&ExpertSensitivity> = grid
        .into_iter()
        .enumerate()
        .map(|(i, o)| o.ok_or_else(|| format!("missing sensitivity record at flat index {i}")))
        .collect::<Result<_, _>>()?;

    let mut layer_sig = vec![0.0f64; moe_layers];
    for r in &recs {
        layer_sig[r.layer - first_moe_layer] += r.sig;
    }
    let mut obj_q2 = vec![0.0f64; n_total];
    let mut obj_q3 = vec![0.0f64; n_total];
    for (idx, r) in recs.iter().enumerate() {
        if config.layer_normalized {
            let ls = layer_sig[r.layer - first_moe_layer];
            if ls > 1e-30 {
                obj_q2[idx] = r.err_q2g64 / ls;
                obj_q3[idx] = r.err_q3g32 / ls;
            }
        } else {
            obj_q2[idx] = r.err_q2g64;
            obj_q3[idx] = r.err_q3g32;
        }
    }

    let alpha = config.alpha;
    let one_m = 1.0 - alpha;
    let mut shrunk_gain = vec![0.0f64; n_total];
    for li in 0..moe_layers {
        let base = li * num_experts;
        let mean_q2: f64 = obj_q2[base..base + num_experts].iter().sum::<f64>()
            / (num_experts.max(1) as f64);
        let mean_q3: f64 = obj_q3[base..base + num_experts].iter().sum::<f64>()
            / (num_experts.max(1) as f64);
        for e in 0..num_experts {
            let idx = base + e;
            let sq2 = one_m * obj_q2[idx] + alpha * mean_q2;
            let sq3 = one_m * obj_q3[idx] + alpha * mean_q3;
            shrunk_gain[idx] = sq2 - sq3;
        }
    }

    let mut assign = vec![ExpertDType::Q2G64; n_total];
    let mut is_pinned = vec![false; n_total];
    let mut is_pinned_super = vec![false; n_total];
    let mut used_bytes = min_bytes;
    let mut pinned_super = Vec::new();

    if config.per_layer {
        let total_q3_budget = (((budget_bytes - min_bytes) / delta_bytes) as usize).min(n_total);
        let base_q3 = total_q3_budget / moe_layers;
        let rem_q3 = total_q3_budget % moe_layers;
        let target_q3: Vec<usize> = (0..moe_layers)
            .map(|li| (base_q3 + usize::from(li < rem_q3)).min(num_experts))
            .collect();
        let mut layer_q3_used = vec![0usize; moe_layers];

        if config.pin_super > 0 {
            let mut by_smax: Vec<(usize, f32)> = recs
                .iter()
                .enumerate()
                .filter(|(_, r)| r.s_max > 0.0 && r.s_max.is_finite())
                .map(|(idx, r)| (idx, r.s_max))
                .collect();
            by_smax.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(idx, smax) in by_smax.iter().take(config.pin_super) {
                let li = idx / num_experts;
                if !is_pinned[idx] && layer_q3_used[li] < target_q3[li] {
                    assign[idx] = ExpertDType::Q3G32;
                    is_pinned[idx] = true;
                    is_pinned_super[idx] = true;
                    layer_q3_used[li] += 1;
                    used_bytes += delta_bytes;
                    pinned_super.push((recs[idx].layer, recs[idx].expert, smax));
                }
            }
        }

        for li in 0..moe_layers {
            let need = target_q3[li].saturating_sub(layer_q3_used[li]);
            if need == 0 {
                continue;
            }
            let base = li * num_experts;
            let mut layer_cands: Vec<(usize, f64)> = (0..num_experts)
                .filter(|&e| !is_pinned[base + e])
                .map(|e| (e, shrunk_gain[base + e]))
                .collect();
            layer_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(e, _) in layer_cands.iter().take(need) {
                assign[base + e] = ExpertDType::Q3G32;
                used_bytes += delta_bytes;
            }
        }
    } else {
        if config.pin_edge_layers > 0 {
            let mut edge_idxs: Vec<usize> = Vec::new();
            for li in 0..moe_layers {
                if li < config.pin_edge_layers || li + config.pin_edge_layers >= moe_layers {
                    let base = li * num_experts;
                    for e in 0..num_experts {
                        edge_idxs.push(base + e);
                    }
                }
            }
            edge_idxs.sort_by(|&a, &b| shrunk_gain[b].total_cmp(&shrunk_gain[a]).then_with(|| a.cmp(&b)));
            for idx in edge_idxs {
                if used_bytes + delta_bytes > budget_bytes {
                    break;
                }
                assign[idx] = ExpertDType::Q3G32;
                is_pinned[idx] = true;
                used_bytes += delta_bytes;
            }
        }

        if config.pin_super > 0 {
            let mut by_smax: Vec<(usize, f32)> = recs
                .iter()
                .enumerate()
                .filter(|(_, r)| r.s_max > 0.0 && r.s_max.is_finite())
                .map(|(idx, r)| (idx, r.s_max))
                .collect();
            by_smax.sort_by(|a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            for &(idx, smax) in by_smax.iter().take(config.pin_super) {
                if !is_pinned[idx] {
                    if used_bytes + delta_bytes > budget_bytes {
                        break;
                    }
                    assign[idx] = ExpertDType::Q3G32;
                    is_pinned[idx] = true;
                    used_bytes += delta_bytes;
                }
                is_pinned_super[idx] = true;
                pinned_super.push((recs[idx].layer, recs[idx].expert, smax));
            }
        }

        let mut candidates: Vec<(usize, f64)> = (0..n_total)
            .filter(|&idx| !is_pinned[idx] && shrunk_gain[idx] > 0.0)
            .map(|idx| (idx, shrunk_gain[idx] / (delta_bytes as f64)))
            .collect();
        candidates.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        for &(idx, _slope) in &candidates {
            if used_bytes + delta_bytes <= budget_bytes {
                assign[idx] = ExpertDType::Q3G32;
                used_bytes += delta_bytes;
            } else {
                break;
            }
        }
        if budget_bytes >= max_bytes {
            for idx in 0..n_total {
                if assign[idx] != ExpertDType::Q3G32 && used_bytes + delta_bytes <= budget_bytes {
                    assign[idx] = ExpertDType::Q3G32;
                    used_bytes += delta_bytes;
                }
            }
        }
    }

    let mut dtypes = vec![Vec::new(); num_layers];
    let mut layers = Vec::with_capacity(moe_layers);
    let mut total_q3 = 0usize;
    let mut total_q2g64 = 0usize;
    for li in 0..moe_layers {
        let model_layer = first_moe_layer + li;
        let base = li * num_experts;
        let row = assign[base..base + num_experts].to_vec();
        let mut q3_count = 0usize;
        let mut q2g64_count = 0usize;
        let mut pinned_super_count = 0usize;
        for e in 0..num_experts {
            if is_pinned_super[base + e] {
                pinned_super_count += 1;
            }
            match row[e] {
                ExpertDType::Q3G32 => q3_count += 1,
                ExpertDType::Q2G64 => q2g64_count += 1,
                _ => {}
            }
        }
        let expert_bytes = (q3_count as u64) * b_q3g32 + (q2g64_count as u64) * b_q2g64;
        total_q3 += q3_count;
        total_q2g64 += q2g64_count;
        dtypes[model_layer] = row;
        layers.push(LayerAllocSummary {
            layer: model_layer,
            q3_count,
            q2g64_count,
            pinned_super_count,
            expert_bytes,
        });
    }

    Ok(MixedAllocPlan {
        config,
        first_moe_layer,
        num_layers,
        num_experts,
        dtypes,
        pinned_super,
        layers,
        total_q3,
        total_q2g64,
        total_expert_bytes: used_bytes,
        uniform_q2g32_bytes,
        budget_bytes,
    })
}

pub fn allocate_mixed_experts(
    sensitivities: &[ExpertSensitivity],
    num_layers: usize,
    num_experts: usize,
    hs: usize,
    inter: usize,
    config: MixedAllocConfig,
) -> Result<MixedAllocPlan, String> {
    allocate_mixed_experts_from_layer(sensitivities, 0, num_layers, num_experts, hs, inter, config)
}
