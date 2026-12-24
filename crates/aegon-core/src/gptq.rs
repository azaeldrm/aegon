//! Calibration-aware GPTQ rounding for Qwen4 MoE routed experts (`Q2_G32` / `Q2_G64`).
//!
//! Design:
//! - `gate` / `up` (`[moe_inter, hidden]`): one shared per-layer Hessian
//!   `H_l = (1 / N) X_l^T X_l` rotated into the packer's blockwise Hadamard basis
//!   (`H_rot = R H_l R = (X_l R)^T (X_l R)`), damped by `λ = GPTQ_DAMP_GATE_UP * mean(diag)`,
//!   factorized once per layer and reused across all routed experts.
//! - `down` (`[hidden, moe_inter]`): per-expert Hessian built from the intra-expert
//!   quantized intermediate activations `â_e = silu(Ŵ_gate x) ⊙ (Ŵ_up x)` over tokens routed
//!   to expert `e`, weighted by `w_{t,e}^2` (matching the MoE layer output MSE contribution).
//!   Cold experts with fewer than `moe_inter` routed fit tokens are supplemented up to
//!   `moe_inter` tokens with a deterministic uniform subsample weighted by
//!   `DOWN_SUPPLEMENT_GAMMA * mean(w^2)` before damping (`GPTQ_DAMP_DOWN`).
//! - Blockwise lazy-update GPTQ (`GPTQ_BLOCK_SIZE = 128`, static groups of 32 or 64 cols)
//!   using the exact same `find_q2_mse_scale` and symmetric 2-bit layout as RTN.

use std::fmt::Write as _;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::format::ExpertDType;
use crate::gguf_quant::dequantize_gguf_row;
use crate::quant::{
    dequantize_row_q2_g32, dequantize_row_q2_g64, dequantize_row_q3_g32_bytes, f16_to_f32,
    f32_to_f16, find_q2_mse_scale, find_q3_mse_scale, fwht_inplace, q2_g32_scales_offset,
    q2_g64_scales_offset, q3_g32_hi1_offset, q3_g32_scales_offset, quantize_row_q2_g32_mse,
    quantize_row_q2_g64, quantize_row_q3_g32,
};
use crate::weights::{TensorView, WeightSource};

/// Block size for lazy-batch GPTQ column updates (must be a multiple of 64).
pub const GPTQ_BLOCK_SIZE: usize = 128;

/// Relative diagonal damping `λ = damp * mean(diag(H))` for `gate` / `up` shared Hessians (Q2).
/// 2-bit static-group GPTQ (`{-1.5, -0.5, +0.5, +1.5} * s`) requires much stronger damping than
/// 4-bit (`0.01`) to avoid clipping saturation in trailing columns while preserving compensation
/// along dominant activation directions (ablated across Qwen4-35B L00/L06/L11/L24/L32/L39).
pub const GPTQ_DAMP_GATE_UP: f64 = 0.70;

/// Relative diagonal damping `λ = damp * mean(diag(H))` for per-expert `down` Hessians (Q2,
/// applied after Ledoit-Wolf shrinkage toward `μ I`).
pub const GPTQ_DAMP_DOWN: f64 = 1.00;

/// Relative diagonal damping for `Q3_G32` (`±3.5 s`) `gate` / `up` shared Hessians.
pub const GPTQ_DAMP_Q3_GATE_UP: f64 = 0.15;

/// Relative diagonal damping for `Q3_G32` (`±3.5 s`) per-expert `down` Hessians.
pub const GPTQ_DAMP_Q3_DOWN: f64 = 0.25;

/// Relative diagonal damping for 4-bit trunk / shared / `lm_head` `Q4_G32 MSE + GPTQ`.
pub const GPTQ_DAMP_Q4_TRUNK: f64 = 0.01;

/// Default shrinkage factor `α` toward layer mean for Stage 3 mixed-precision sensitivity.
pub const DEFAULT_MOE_MIXED_ALPHA: f64 = 0.50;

/// Default number of top SuMoE super experts (`S_max`) pinned to `Q3_G32`.
pub const DEFAULT_MOE_MIXED_PIN_SUPER: usize = 20;

/// Relative weight `γ` applied to uniform-subsample supplement tokens for cold experts
/// (`n_routed < moe_inter`) when forming `H_{down,e}` (MoEQuant recipe).
pub const DOWN_SUPPLEMENT_GAMMA: f32 = 0.1;

// ---------------------------------------------------------------------------
// Calibration capture metadata & layer loader
// ---------------------------------------------------------------------------

/// Parsed `meta.txt` from a calibration capture directory.
#[derive(Debug, Clone)]
pub struct CalibMeta {
    pub version: u32,
    pub model: String,
    pub hidden: usize,
    pub layers: usize,
    pub topk: usize,
    pub experts: usize,
    pub tokens: usize,
    pub docs: usize,
    pub doc_lens: Vec<usize>,
}

/// Train/eval split over calibration tokens.
#[derive(Debug, Clone)]
pub struct CalibSplit {
    /// Tokens `[0..fit_tokens)` used to fit Hessians.
    pub fit_tokens: usize,
    /// Tokens `[eval_start..total_tokens)` used for RTN vs GPTQ error evaluation.
    pub eval_start: usize,
    pub total_tokens: usize,
    pub fit_docs: usize,
    pub eval_docs: usize,
    pub is_holdout: bool,
}

impl CalibMeta {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let meta_path = dir.join("meta.txt");
        let text = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("read {}: {e}", meta_path.display()))?;
        let mut version: Option<u32> = None;
        let mut model = String::new();
        let mut hidden: Option<usize> = None;
        let mut layers: Option<usize> = None;
        let mut topk: Option<usize> = None;
        let mut experts: Option<usize> = None;
        let mut tokens: Option<usize> = None;
        let mut docs: Option<usize> = None;
        let mut doc_lens: Vec<usize> = Vec::new();

        for (lineno, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(format!(
                    "{}:{}: expected key=value",
                    meta_path.display(),
                    lineno + 1
                ));
            };
            let k = k.trim();
            let v = v.trim();
            let parse_usize = |name: &str, s: &str| -> Result<usize, String> {
                s.parse::<usize>()
                    .map_err(|_| format!("{}: invalid {name}='{s}'", meta_path.display()))
            };
            match k {
                "version" => {
                    version = Some(
                        v.parse::<u32>()
                            .map_err(|_| format!("{}: invalid version='{v}'", meta_path.display()))?,
                    );
                }
                "model" => model = v.to_string(),
                "hidden" => hidden = Some(parse_usize("hidden", v)?),
                "layers" => layers = Some(parse_usize("layers", v)?),
                "topk" => topk = Some(parse_usize("topk", v)?),
                "experts" => experts = Some(parse_usize("experts", v)?),
                "tokens" => tokens = Some(parse_usize("tokens", v)?),
                "docs" => docs = Some(parse_usize("docs", v)?),
                "doc_lens" => {
                    doc_lens.clear();
                    if !v.is_empty() {
                        for part in v.split(',') {
                            let p = part.trim();
                            if !p.is_empty() {
                                doc_lens.push(parse_usize("doc_lens entry", p)?);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let version = version.ok_or_else(|| format!("{}: missing version", meta_path.display()))?;
        if version != 1 {
            return Err(format!(
                "{}: unsupported calib version {version} (expected 1)",
                meta_path.display()
            ));
        }
        let hidden = hidden.ok_or_else(|| format!("{}: missing hidden", meta_path.display()))?;
        let layers = layers.ok_or_else(|| format!("{}: missing layers", meta_path.display()))?;
        let topk = topk.ok_or_else(|| format!("{}: missing topk", meta_path.display()))?;
        let experts = experts.ok_or_else(|| format!("{}: missing experts", meta_path.display()))?;
        let tokens = tokens.ok_or_else(|| format!("{}: missing tokens", meta_path.display()))?;
        if hidden == 0 || layers == 0 || topk == 0 || experts == 0 || tokens == 0 {
            return Err(format!(
                "{}: dimensions and tokens must be > 0",
                meta_path.display()
            ));
        }
        if experts > 256 {
            return Err(format!(
                "{}: experts={experts} exceeds u8 eid capacity (256)",
                meta_path.display()
            ));
        }
        if !doc_lens.is_empty() {
            let sum: usize = doc_lens.iter().sum();
            if sum != tokens {
                return Err(format!(
                    "{}: doc_lens sum ({sum}) != tokens ({tokens})",
                    meta_path.display()
                ));
            }
        }
        let docs = docs.unwrap_or_else(|| if doc_lens.is_empty() { 1 } else { doc_lens.len() });
        if doc_lens.is_empty() {
            doc_lens.push(tokens);
        } else if docs != doc_lens.len() {
            return Err(format!(
                "{}: docs ({docs}) != doc_lens.len() ({})",
                meta_path.display(),
                doc_lens.len()
            ));
        }

        Ok(Self {
            version,
            model,
            hidden,
            layers,
            topk,
            experts,
            tokens,
            docs,
            doc_lens,
        })
    }

    pub fn validate_moe(
        &self,
        num_layers: usize,
        hidden: usize,
        num_experts: usize,
        topk: Option<usize>,
    ) -> Result<(), String> {
        if self.layers != num_layers {
            return Err(format!(
                "calib layers ({}) != model num_hidden_layers ({num_layers})",
                self.layers
            ));
        }
        if self.hidden != hidden {
            return Err(format!(
                "calib hidden ({}) != model hidden_size ({hidden})",
                self.hidden
            ));
        }
        if self.experts != num_experts {
            return Err(format!(
                "calib experts ({}) != model num_experts ({num_experts})",
                self.experts
            ));
        }
        if let Some(tk) = topk
            && self.topk != tk
        {
            return Err(format!(
                "calib topk ({}) != model num_experts_per_tok ({tk})",
                self.topk
            ));
        }
        Ok(())
    }

    pub fn validate_qwen4_moe(
        &self,
        num_layers: usize,
        hidden: usize,
        num_experts: usize,
    ) -> Result<(), String> {
        self.validate_moe(num_layers, hidden, num_experts, None)
    }

    /// Compute train/eval split. When `holdout == true`, reserves the final ~20% of documents
    /// (or final ~20% of tokens when there is only 1 document) for held-out evaluation.
    pub fn compute_split(&self, holdout: bool) -> CalibSplit {
        if !holdout || self.tokens < 2 {
            return CalibSplit {
                fit_tokens: self.tokens,
                eval_start: 0,
                total_tokens: self.tokens,
                fit_docs: self.doc_lens.len(),
                eval_docs: self.doc_lens.len(),
                is_holdout: false,
            };
        }
        if self.doc_lens.len() >= 2 {
            let n_docs = self.doc_lens.len();
            let eval_docs = ((n_docs as f64 * 0.2).round() as usize).clamp(1, n_docs - 1);
            let fit_docs = n_docs - eval_docs;
            let fit_tokens: usize = self.doc_lens[..fit_docs].iter().sum();
            if fit_tokens > 0 && fit_tokens < self.tokens {
                return CalibSplit {
                    fit_tokens,
                    eval_start: fit_tokens,
                    total_tokens: self.tokens,
                    fit_docs,
                    eval_docs,
                    is_holdout: true,
                };
            }
        }
        let eval_n = (self.tokens / 5).max(1).min(self.tokens - 1);
        let fit_tokens = self.tokens - eval_n;
        CalibSplit {
            fit_tokens,
            eval_start: fit_tokens,
            total_tokens: self.tokens,
            fit_docs: 1,
            eval_docs: 1,
            is_holdout: true,
        }
    }
}

/// One layer's loaded calibration activations (optionally Hadamard-rotated) and routing decisions.
pub struct CalibLayer {
    pub tokens: usize,
    pub hidden: usize,
    pub topk: usize,
    /// `[tokens, hidden]` f32 activations, already transformed by `fwht_inplace(_, had_log2)`.
    pub x_rot: Vec<f32>,
    /// `[tokens, topk]` expert IDs.
    pub eids: Vec<u8>,
    /// `[tokens, topk]` routing weights (f32).
    pub weights: Vec<f32>,
}

fn read_exact_file(path: &Path, expected_bytes: usize) -> Result<Vec<u8>, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let meta = f
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?;
    if meta.len() as usize != expected_bytes {
        return Err(format!(
            "{}: size {} bytes != expected {} bytes",
            path.display(),
            meta.len(),
            expected_bytes
        ));
    }
    let mut buf = vec![0u8; expected_bytes];
    f.read_exact(&mut buf)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(buf)
}

impl CalibLayer {
    pub fn load(
        dir: &Path,
        meta: &CalibMeta,
        layer: usize,
        had_log2: u32,
        num_threads: usize,
    ) -> Result<Self, String> {
        let prefix = format!("layer{layer:02}");
        let x_bytes = read_exact_file(
            &dir.join(format!("{prefix}.x.f16")),
            meta.tokens * meta.hidden * 2,
        )?;
        let eids = read_exact_file(
            &dir.join(format!("{prefix}.eid.u8")),
            meta.tokens * meta.topk,
        )?;
        let w_bytes = read_exact_file(
            &dir.join(format!("{prefix}.w.f16")),
            meta.tokens * meta.topk * 2,
        )?;

        for &eid in &eids {
            if (eid as usize) >= meta.experts {
                return Err(format!(
                    "{prefix}.eid.u8: expert id {eid} >= experts ({})",
                    meta.experts
                ));
            }
        }

        let mut weights = vec![0.0f32; meta.tokens * meta.topk];
        for (dst, chunk) in weights.iter_mut().zip(w_bytes.chunks_exact(2)) {
            *dst = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        }

        let mut x_rot = vec![0.0f32; meta.tokens * meta.hidden];
        let nt = num_threads.max(1).min(meta.tokens.max(1));
        let rows_per_t = meta.tokens.div_ceil(nt);
        let hidden = meta.hidden;
        std::thread::scope(|s| {
            let mut dst_rem = x_rot.as_mut_slice();
            let mut src_rem = x_bytes.as_slice();
            while !dst_rem.is_empty() {
                let take_rows = rows_per_t.min(dst_rem.len() / hidden);
                let (d_chunk, d_next) = dst_rem.split_at_mut(take_rows * hidden);
                let (s_chunk, s_next) = src_rem.split_at(take_rows * hidden * 2);
                dst_rem = d_next;
                src_rem = s_next;
                s.spawn(move || {
                    for r in 0..take_rows {
                        let row_dst = &mut d_chunk[r * hidden..(r + 1) * hidden];
                        let row_src = &s_chunk[r * hidden * 2..(r + 1) * hidden * 2];
                        for (d, c) in row_dst.iter_mut().zip(row_src.chunks_exact(2)) {
                            *d = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                        }
                        if had_log2 > 0 {
                            fwht_inplace(row_dst, had_log2);
                        }
                    }
                });
            }
        });

        Ok(Self {
            tokens: meta.tokens,
            hidden: meta.hidden,
            topk: meta.topk,
            x_rot,
            eids,
            weights,
        })
    }

    /// Build per-expert lists of `(token_idx, routing_weight)` for `token_range`.
    pub fn expert_routes(
        &self,
        token_start: usize,
        token_end: usize,
        num_experts: usize,
    ) -> Vec<Vec<(usize, f32)>> {
        let mut routes: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_experts];
        for t in token_start..token_end {
            let base = t * self.topk;
            for k in 0..self.topk {
                let eid = self.eids[base + k] as usize;
                let rw = self.weights[base + k];
                routes[eid].push((t, rw));
            }
        }
        routes
    }
}

// ---------------------------------------------------------------------------
// Fast zero-dependency linear algebra kernels (AVX2+FMA with portable fallback)
// ---------------------------------------------------------------------------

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
                    let c0_ptr = c.as_mut_ptr().add((i + 0) * ldc + j);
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

                    let a0_ptr = a.as_ptr().add((i + 0) * lda);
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

/// Computes `C[0..m, 0..n] -= A[0..m, 0..k] * B[0..k, 0..n]` with arbitrary row strides.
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
        let a0 = unsafe { a.as_ptr().add((i + 0) * k) };
        let a1 = unsafe { a.as_ptr().add((i + 1) * k) };
        let a2 = unsafe { a.as_ptr().add((i + 2) * k) };
        let mut j = 0usize;
        while j + 4 <= n {
            unsafe {
                let b0 = b.as_ptr().add((j + 0) * k);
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

/// Computes `C[m, n] = A[m, k] * B[n, k]^T` (all row-major).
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

/// Accumulate `H_upper += Y^T * Y` for `Y` of shape `[tb, cols]` (f32) into `h_strip`
/// representing rows `[i_start..i_end)` of symmetric `[cols, cols]` `f64` matrix `H`
/// (only upper triangle `j >= i` is populated in `h_strip`).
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
        // Compute j >= i in blocks of 16 starting at j0 = i & !15 (aligned to 16 so vector tail is minimal)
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
                    let a0 = _mm256_set1_ps(*y_row.add(i + 0));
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

/// Compute symmetric normalized Hessian `H = (1 / Z) X^T diag(w) X` (`[cols, cols]` f64).
/// If `row_weights` is `None`, uniform weight `1.0` per row (`Z = n_rows`).
/// Uses `num_threads` threads when `num_threads > 1` and `cols >= 256`.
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
        // Prepare weighted Y once only if row_weights is Some (for gate/up row_weights is None, zero copy!).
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

        // Balance upper-triangular work across threads by splitting `0..cols` into equal-area strips.
        // Upper triangle area from i_start to i_end is ~ (cols - i_mid) * (i_end - i_start).
        let mut bounds = Vec::with_capacity(nt + 1);
        bounds.push(0usize);
        for k in 1..nt {
            let frac = k as f64 / nt as f64;
            // Solve 1 - (1 - x)^2 = frac => x = 1 - sqrt(1 - frac)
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

// ---------------------------------------------------------------------------
// Reverse Cholesky + Upper Triangular Inverse -> U such that H^{-1} = U^T U
// ---------------------------------------------------------------------------

/// Attempt reverse Cholesky `A = R R^T` (upper triangular `R`, positive diagonal)
/// in-place on `r` (initialized to upper triangle of `A`).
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

/// Invert upper-triangular `R` (`[n, n]`) into upper-triangular `U = R^{-1}` (`[n, n]`).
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

/// Apply Ledoit-Wolf optimal linear shrinkage toward the isotropic target `μ I` (`μ = tr(H)/d`)
/// to a weighted empirical second-moment matrix `H = Σ_t p_t x_t x_t^T` (`Σ_t p_t = 1`).
///
/// Prevents finite-sample Wishart overfitting when effective sample size `n_eff = 1 / Σ p_t^2`
/// is comparable to or smaller than `cols` (e.g. per-expert `down` Hessians), while staying
/// near `α ≈ 0` whenever genuine activation correlations dominate sampling noise.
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
    let c2 = sum_w2 / (sum_w * sum_w); // 1 / n_eff
    if c2 >= 0.9999 {
        // Effectively <= 1 sample: shrink completely to isotropic target.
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

/// Compute upper-triangular Cholesky factor `U` (`[cols, cols]` f32) such that
/// `(H + λ I)^{-1} = U^T U`, where `λ = damp_ratio * mean(diag(H))`.
///
/// Falls back to higher damping multipliers if ill-conditioned, and to identity `I`
/// if `H` is identically zero or non-finite.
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

/// Blocked multi-threaded reverse Cholesky `A = R R^T` (`R` upper triangular, positive diagonal)
/// in-place on the upper triangle of `r` (`[n, n]`).
fn reverse_cholesky_upper_inplace_parallel(r: &mut [f64], n: usize, num_threads: usize) -> bool {
    const BLK: usize = 64;
    if num_threads <= 1 || n < 256 {
        return reverse_cholesky_upper_inplace(r, n);
    }

    let mut k1 = n;
    while k1 > 0 {
        let k0 = k1.saturating_sub(BLK);
        let b = k1 - k0;

        // 1. Factor diagonal block A[k0..k1, k0..k1] = R22 R22^T in-place (unblocked, b <= 64).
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

        // Snapshot R22 upper triangle [b, b] so Step 2 workers only read immutable R22.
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

        // 2. Solve R12 R22^T = A12 in-place on r[0..k0, k0..k1] (rows 0..k0 are independent)
        //    and copy contiguous R12 [k0, b] for cache-friendly Step 3 dot products.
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
            let rows_per = (k0 + thr_solve - 1) / thr_solve;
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

        // 3. Trailing upper-triangle rank-b update: A11[i, j] -= dot(R12[i], R12[j]) for 0 <= i <= j < k0.
        //    Balance triangular workload across threads using equal-area row splits.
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
            // Equal-area split of triangle 0 <= i <= j < k0: cumulative rows to reach fraction f
            // satisfies i = k0 * (1 - sqrt(1 - f)).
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

/// Multi-threaded column-block inversion of upper-triangular `R` (`[n, n]` f64) directly into
/// upper-triangular `U = R^{-1}` (`[n, n]` f32). Each column block `[j0..j1)` is independent,
/// spawning `num_threads` workers once total with zero unsafe code.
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
    let n_blks = (n + COL_BLK - 1) / COL_BLK;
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
                    // Process heavy trailing column blocks first for optimal work-stealing balance.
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

/// Strict multi-threaded Cholesky inverse factor `U` (`(H + λI)^{-1} = U^T U`) for trunk
/// Hessians. Returns `Ok((u_f32, damp_mult))` where `damp_mult >= 1.0` is the multiplier on
/// `damp_ratio` that succeeded, or `Err` if `h` has non-finite entries, a non-positive mean
/// diagonal, or fails Cholesky factorization at every damping level (never silently falls back
/// to identity).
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

/// Multi-threaded variant of [`compute_hinv_chol`] for large matrices (`cols` up to 8192).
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

// ---------------------------------------------------------------------------
// Trunk Calibration Hessian Format (`triu_f64_le`) + Float64 FWHT Rotation
// ---------------------------------------------------------------------------

/// Parsed `trunk_hess/meta.txt` describing on-disk symmetric `triu_f64_le` trunk Hessians.
#[derive(Debug, Clone)]
pub struct TrunkHessMeta {
    pub version: u32,
    pub format: String,
    pub model: String,
    pub tokens: usize,
    pub docs: usize,
    pub layers: usize,
    pub first_moe_layer: usize,
    pub hidden: usize,
    pub attn_o_cols: usize,
    pub dense_inter: usize,
    pub shared_inter: usize,
}

impl TrunkHessMeta {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let meta_path = dir.join("meta.txt");
        let text = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("read {}: {e}", meta_path.display()))?;
        let mut version: Option<u32> = None;
        let mut format = String::new();
        let mut model = String::new();
        let mut tokens: Option<usize> = None;
        let mut docs: Option<usize> = None;
        let mut layers: Option<usize> = None;
        let mut first_moe_layer: Option<usize> = None;
        let mut hidden: Option<usize> = None;
        let mut attn_o_cols: Option<usize> = None;
        let mut dense_inter: Option<usize> = None;
        let mut shared_inter: Option<usize> = None;

        for (lineno, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(format!(
                    "{}:{}: expected key=value",
                    meta_path.display(),
                    lineno + 1
                ));
            };
            let k = k.trim();
            let v = v.trim();
            let parse_u = |name: &str| -> Result<usize, String> {
                v.parse::<usize>().map_err(|_| {
                    format!("{}:{}: invalid {name}='{v}'", meta_path.display(), lineno + 1)
                })
            };
            match k {
                "version" => {
                    version = Some(v.parse::<u32>().map_err(|_| {
                        format!("{}:{}: invalid version='{v}'", meta_path.display(), lineno + 1)
                    })?);
                }
                "format" => format = v.to_string(),
                "model" => model = v.to_string(),
                "tokens" => tokens = Some(parse_u("tokens")?),
                "docs" => docs = Some(parse_u("docs")?),
                "layers" => layers = Some(parse_u("layers")?),
                "first_moe_layer" => first_moe_layer = Some(parse_u("first_moe_layer")?),
                "hidden" => hidden = Some(parse_u("hidden")?),
                "attn_o_cols" => attn_o_cols = Some(parse_u("attn_o_cols")?),
                "dense_inter" => dense_inter = Some(parse_u("dense_inter")?),
                "shared_inter" => shared_inter = Some(parse_u("shared_inter")?),
                _ => {}
            }
        }

        let version = version.ok_or_else(|| format!("{}: missing version", meta_path.display()))?;
        if version != 1 {
            return Err(format!(
                "{}: unsupported trunk_hess version {version} (expected 1)",
                meta_path.display()
            ));
        }
        if format != "triu_f64_le" {
            return Err(format!(
                "{}: unsupported trunk_hess format '{format}' (expected 'triu_f64_le')",
                meta_path.display()
            ));
        }
        let tokens = tokens.ok_or_else(|| format!("{}: missing tokens", meta_path.display()))?;
        let docs = docs.unwrap_or(0);
        let layers = layers.ok_or_else(|| format!("{}: missing layers", meta_path.display()))?;
        let first_moe_layer = first_moe_layer.unwrap_or(layers);
        let hidden = hidden.ok_or_else(|| format!("{}: missing hidden", meta_path.display()))?;
        let attn_o_cols =
            attn_o_cols.ok_or_else(|| format!("{}: missing attn_o_cols", meta_path.display()))?;
        let dense_inter = dense_inter.unwrap_or(0);
        let shared_inter = shared_inter.unwrap_or(0);
        if tokens == 0 || layers == 0 || hidden == 0 || attn_o_cols == 0 {
            return Err(format!("{}: zero dimension/tokens in trunk_hess meta", meta_path.display()));
        }
        Ok(Self {
            version,
            format,
            model,
            tokens,
            docs,
            layers,
            first_moe_layer,
            hidden,
            attn_o_cols,
            dense_inter,
            shared_inter,
        })
    }

    pub fn validate_gqa_dense(
        &self,
        num_layers: usize,
        first_moe_layer: usize,
        hidden: usize,
        attn_o_cols: usize,
        dense_inter: usize,
        shared_inter: usize,
    ) -> Result<(), String> {
        if self.layers != num_layers {
            return Err(format!(
                "trunk_hess layers {} != model layers {num_layers}",
                self.layers
            ));
        }
        if self.first_moe_layer != first_moe_layer {
            return Err(format!(
                "trunk_hess first_moe_layer {} != model first_moe_layer {first_moe_layer}",
                self.first_moe_layer
            ));
        }
        if self.hidden != hidden {
            return Err(format!(
                "trunk_hess hidden {} != model hidden {hidden}",
                self.hidden
            ));
        }
        if self.attn_o_cols != attn_o_cols {
            return Err(format!(
                "trunk_hess attn_o_cols {} != model attn_o_cols {attn_o_cols}",
                self.attn_o_cols
            ));
        }
        if first_moe_layer > 0 && self.dense_inter != dense_inter {
            return Err(format!(
                "trunk_hess dense_inter {} != model intermediate_size {dense_inter}",
                self.dense_inter
            ));
        }
        if shared_inter > 0 && self.shared_inter != shared_inter {
            return Err(format!(
                "trunk_hess shared_inter {} != model shared_intermediate {shared_inter}",
                self.shared_inter
            ));
        }
        Ok(())
    }
}

/// Directory handle for on-disk symmetric `triu_f64_le` trunk Hessians.
#[derive(Debug, Clone)]
pub struct TrunkHessDir {
    pub dir: PathBuf,
    pub meta: TrunkHessMeta,
}

impl TrunkHessDir {
    /// Open `calib_dir/trunk_hess` (or `calib_dir` directly if it already contains
    /// a `format=triu_f64_le` `meta.txt`).
    pub fn open(calib_or_hess_dir: &Path) -> Result<Self, String> {
        let sub = calib_or_hess_dir.join("trunk_hess");
        let dir = if sub.join("meta.txt").is_file() {
            sub
        } else {
            calib_or_hess_dir.to_path_buf()
        };
        let meta = TrunkHessMeta::load(&dir)?;
        Ok(Self { dir, meta })
    }

    pub fn attn_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.attn_in.triu.f64"))
    }
    pub fn attn_o_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.attn_o_in.triu.f64"))
    }
    pub fn mlp_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.mlp_in.triu.f64"))
    }
    pub fn mlp_down_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.mlp_down_in.triu.f64"))
    }
    pub fn shared_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.shared_in.triu.f64"))
    }
    pub fn shared_down_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.shared_down_in.triu.f64"))
    }
    pub fn lm_head_in_path(&self) -> PathBuf {
        self.dir.join("lm_head_in.triu.f64")
    }

    /// Load a `triu_f64_le` Hessian, rotate into `had_log2` basis in float64, and compute
    /// upper-triangular Cholesky inverse factor `U` (`(H_rot + damp*mean_diag*I)^{-1} = U^T U`).
    /// Returns `(u_f32, damp_mult)` or an error naming `path` if factorization fails.
    pub fn load_hinv_chol_with_mult(
        &self,
        path: &Path,
        cols: usize,
        had_log2: u32,
        damp_ratio: f64,
        num_threads: usize,
    ) -> Result<(Vec<f32>, f64), String> {
        let mut h = load_triu_f64_hessian(path, cols)?;
        if had_log2 > 0 {
            rotate_hessian_fwht_f64(&mut h, cols, had_log2)?;
        }
        try_compute_hinv_chol_parallel(&h, cols, damp_ratio, num_threads).map_err(|reason| {
            format!(
                "trunk Hessian '{}' cannot be factorized: {reason}",
                path.display()
            )
        })
    }

    /// Load a `triu_f64_le` Hessian, rotate into `had_log2` basis in float64, and compute
    /// upper-triangular Cholesky inverse factor `U` (`(H_rot + damp*mean_diag*I)^{-1} = U^T U`).
    /// Errors naming `path` if factorization fails, and warns on stderr if damping escalated
    /// beyond `damp_ratio`.
    pub fn load_hinv_chol(
        &self,
        path: &Path,
        cols: usize,
        had_log2: u32,
        damp_ratio: f64,
        num_threads: usize,
    ) -> Result<Vec<f32>, String> {
        let (u, mult) =
            self.load_hinv_chol_with_mult(path, cols, had_log2, damp_ratio, num_threads)?;
        if mult > 1.0 {
            eprintln!(
                "WARNING: trunk Hessian '{}' required escalated damping {:.4} ({:.0}x base {:.4})",
                path.display(),
                damp_ratio * mult,
                mult,
                damp_ratio
            );
        }
        Ok(u)
    }
}

/// Read an upper-triangular row-major little-endian `f64` Hessian (`cols * (cols + 1) / 2` f64s)
/// into a dense symmetric `[cols, cols]` `f64` matrix.
pub fn load_triu_f64_hessian(path: &Path, cols: usize) -> Result<Vec<f64>, String> {
    let expected_elems = cols
        .checked_mul(cols + 1)
        .map(|v| v / 2)
        .ok_or_else(|| format!("cols={cols} overflow"))?;
    let expected_bytes = expected_elems
        .checked_mul(8)
        .ok_or_else(|| format!("cols={cols} byte size overflow"))?;
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len() as usize;
    if file_len != expected_bytes {
        return Err(format!(
            "{}: size {} != expected {} bytes for triu_f64_le cols={cols}",
            path.display(),
            file_len,
            expected_bytes
        ));
    }

    let mut h = vec![0.0f64; cols * cols];
    let mut row_bytes = vec![0u8; cols * 8];
    for i in 0..cols {
        let count = cols - i;
        let rb = &mut row_bytes[..count * 8];
        file.read_exact(rb)
            .map_err(|e| format!("read {} row {i}: {e}", path.display()))?;
        for k in 0..count {
            let j = i + k;
            let v = f64::from_le_bytes(rb[k * 8..k * 8 + 8].try_into().unwrap());
            h[i * cols + j] = v;
            h[j * cols + i] = v;
        }
    }
    Ok(h)
}

/// Write a symmetric `[cols, cols]` `f64` matrix in `triu_f64_le` format (symmetrizing `(H + H^T)/2`).
pub fn write_triu_f64_hessian(path: &Path, h: &[f64], cols: usize) -> Result<(), String> {
    use std::io::Write as _;
    if h.len() != cols * cols {
        return Err(format!("h.len() {} != cols*cols {}", h.len(), cols * cols));
    }
    let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut row_bytes = vec![0u8; cols * 8];
    for i in 0..cols {
        let count = cols - i;
        let rb = &mut row_bytes[..count * 8];
        for k in 0..count {
            let j = i + k;
            let v = 0.5 * (h[i * cols + j] + h[j * cols + i]);
            rb[k * 8..k * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        f.write_all(rb)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(())
}

/// In-place normalized blockwise Sylvester FWHT in `f64` (exact double-precision counterpart
/// of [`crate::quant::fwht_inplace`]).
pub fn fwht_inplace_f64(x: &mut [f64], log2_block: u32) {
    if log2_block == 0 {
        return;
    }
    let blk = 1usize << log2_block;
    debug_assert_eq!(x.len() % blk, 0);
    let scale = 1.0 / (blk as f64).sqrt();
    for chunk in x.chunks_exact_mut(blk) {
        let mut h = 1usize;
        while h < blk {
            let step = h << 1;
            let mut i = 0usize;
            while i < blk {
                for j in i..i + h {
                    let a = chunk[j];
                    let b = chunk[j + h];
                    chunk[j] = a + b;
                    chunk[j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
}

/// Rotate symmetric `[cols, cols]` Hessian `H` into the blockwise Hadamard basis `R H R`
/// (`R = I_{cols/B} ⊗ H_B`, symmetric orthogonal) in float64, guaranteeing exact symmetry.
pub fn rotate_hessian_fwht_f64(h: &mut [f64], cols: usize, had_log2: u32) -> Result<(), String> {
    if had_log2 == 0 {
        return Ok(());
    }
    let blk = 1usize << had_log2;
    if cols % blk != 0 {
        return Err(format!(
            "rotate_hessian_fwht_f64: cols={cols} not divisible by block size {blk} (had_log2={had_log2})"
        ));
    }
    if h.len() != cols * cols {
        return Err(format!(
            "rotate_hessian_fwht_f64: h.len() {} != cols*cols {}",
            h.len(),
            cols * cols
        ));
    }
    // 1. Row-wise FWHT: H -> H R
    for i in 0..cols {
        fwht_inplace_f64(&mut h[i * cols..(i + 1) * cols], had_log2);
    }
    // 2. Transpose in-place: (H R)^T = R H
    for i in 0..cols {
        for j in (i + 1)..cols {
            h.swap(i * cols + j, j * cols + i);
        }
    }
    // 3. Row-wise FWHT: (R H) R = R H R
    for i in 0..cols {
        fwht_inplace_f64(&mut h[i * cols..(i + 1) * cols], had_log2);
    }
    // 4. Re-symmetrize to cancel 1-ULP floating-point asymmetry
    for i in 0..cols {
        for j in (i + 1)..cols {
            let v = 0.5 * (h[i * cols + j] + h[j * cols + i]);
            h[i * cols + j] = v;
            h[j * cols + i] = v;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Blockwise GPTQ Quantizer for Q2_G32 / Q2_G64
// ---------------------------------------------------------------------------

/// Quantize `[rows, cols]` row-major f32 matrix `w` (already Hadamard-rotated if applicable)
/// into exact `Q2_G32` (`use_g64 == false`) or `Q2_G64` (`use_g64 == true`) SoA byte layout
/// using blockwise GPTQ with upper-triangular `hinv_u` (`H^{-1} = U^T U`).
///
/// `w` is updated in place during GPTQ error propagation.
/// If `w_deq_out` is `Some`, it receives the exact dequantized `[rows, cols]` matrix `Ŵ`.
pub fn gptq_quantize_q2(
    w: &mut [f32],
    rows: usize,
    cols: usize,
    hinv_u: &[f32],
    use_g64: bool,
    dst: &mut [u8],
    sc_off: usize,
    mut w_deq_out: Option<&mut [f32]>,
) {
    let group_size = if use_g64 { 64 } else { 32 };
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(hinv_u.len(), cols * cols);
    debug_assert_eq!(cols % group_size, 0);
    if let Some(ref wd) = w_deq_out {
        debug_assert_eq!(wd.len(), rows * cols);
    }

    dst.fill(0);
    let n_groups = cols / group_size;
    let q_stride = cols / 4;
    let s_stride = n_groups * 2;
    let quarter = group_size / 4; // 8 for Q2_G32, 16 for Q2_G64
    let (qs_all, sc_rest) = dst.split_at_mut(sc_off);

    const _: () = assert!(
        GPTQ_BLOCK_SIZE > 0 && GPTQ_BLOCK_SIZE % 64 == 0,
        "GPTQ_BLOCK_SIZE must be a non-zero multiple of 64 for Q2_G64 and Q2_G32 column blocks"
    );
    let block_size = GPTQ_BLOCK_SIZE;
    debug_assert_eq!(block_size % group_size, 0);
    let mut err_buf = vec![0.0f32; rows * block_size];
    let mut cur_sc_f = vec![0.0f32; rows];
    let mut cur_inv_s = vec![0.0f32; rows];
    let mut u_panel = Vec::new();

    for i1 in (0..cols).step_by(block_size) {
        let i2 = (i1 + block_size).min(cols);
        let count = i2 - i1;

        for i in 0..count {
            let col = i1 + i;
            if col % group_size == 0 {
                let g = col / group_size;
                for r in 0..rows {
                    let blk = &w[r * cols + col..r * cols + col + group_size];
                    let (h, s) = find_q2_mse_scale(blk);
                    cur_sc_f[r] = s;
                    cur_inv_s[r] = if s > 0.0 { 1.0 / s } else { 0.0 };
                    let sd = &mut sc_rest[r * s_stride + g * 2..r * s_stride + g * 2 + 2];
                    sd.copy_from_slice(&h.to_le_bytes());
                }
            }

            let g = col / group_size;
            let within = col % group_size;
            let q_sub = within / quarter;
            let j = within % quarter;
            let byte_off = g * quarter + j;
            let shift = (q_sub * 2) as u8;

            let d = hinv_u[col * cols + col];
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let u_row_rem = &hinv_u[col * cols + (col + 1)..col * cols + i2];
            let rem_len = i2 - (col + 1);

            for r in 0..rows {
                let w_val = w[r * cols + col];
                let s = cur_sc_f[r];
                let (u2, q_val) = if s <= 0.0 {
                    (0u8, 0.0f32)
                } else {
                    let u = (w_val * cur_inv_s[r] + 1.5).round().clamp(0.0, 3.0) as u8;
                    (u, (u as f32 - 1.5) * s)
                };
                qs_all[r * q_stride + byte_off] |= u2 << shift;
                if let Some(ref mut wd) = w_deq_out {
                    wd[r * cols + col] = q_val;
                }
                let e = (w_val - q_val) * inv_d;
                err_buf[r * count + i] = e;
                let w_rem = &mut w[r * cols + (col + 1)..r * cols + i2];
                for k in 0..rem_len {
                    w_rem[k] -= e * u_row_rem[k];
                }
            }
        }

        let rem_cols = cols - i2;
        if rem_cols > 0 {
            u_panel.resize(count * rem_cols, 0.0);
            for i in 0..count {
                let src = &hinv_u[(i1 + i) * cols + i2..(i1 + i) * cols + cols];
                u_panel[i * rem_cols..(i + 1) * rem_cols].copy_from_slice(src);
            }
            sgemm_sub_strided(
                &mut w[i2..],
                cols,
                &err_buf[..rows * count],
                count,
                &u_panel[..count * rem_cols],
                rem_cols,
                rows,
                rem_cols,
                count,
            );
        }
    }
}

/// Quantize `[rows, cols]` row-major f32 matrix `w` (already Hadamard-rotated if applicable)
/// into the 3-plane 128B-aligned `Q3_G32` SoA byte layout (`lo2 | hi1 | scales`)
/// using blockwise GPTQ with upper-triangular `hinv_u` (`H^{-1} = U^T U`).
///
/// `w` is updated in place during GPTQ error propagation.
/// When `hinv_u == I`, output is byte-identical to [`crate::quant::quantize_matrix_q3_g32`].
pub fn gptq_quantize_q3_g32(
    w: &mut [f32],
    rows: usize,
    cols: usize,
    hinv_u: &[f32],
    dst: &mut [u8],
    hi1_off: usize,
    sc_off: usize,
    mut w_deq_out: Option<&mut [f32]>,
) {
    const GROUP_SIZE: usize = 32;
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(hinv_u.len(), cols * cols);
    debug_assert_eq!(cols % GROUP_SIZE, 0);
    if let Some(ref wd) = w_deq_out {
        debug_assert_eq!(wd.len(), rows * cols);
    }

    dst.fill(0);
    let n_groups = cols / GROUP_SIZE;
    let lo2_stride = cols / 4;
    let hi1_stride = cols / 8;
    let s_stride = n_groups * 2;
    let (lo2_all, rest1) = dst.split_at_mut(hi1_off);
    let (hi1_all, sc_rest) = rest1.split_at_mut(sc_off - hi1_off);

    let block_size = GPTQ_BLOCK_SIZE;
    debug_assert_eq!(block_size % GROUP_SIZE, 0);
    let mut err_buf = vec![0.0f32; rows * block_size];
    let mut cur_sc_f = vec![0.0f32; rows];
    let mut cur_inv_s = vec![0.0f32; rows];
    let mut u_panel = Vec::new();

    for i1 in (0..cols).step_by(block_size) {
        let i2 = (i1 + block_size).min(cols);
        let count = i2 - i1;

        for i in 0..count {
            let col = i1 + i;
            if col % GROUP_SIZE == 0 {
                let g = col / GROUP_SIZE;
                for r in 0..rows {
                    let blk = &w[r * cols + col..r * cols + col + GROUP_SIZE];
                    let (h, s) = find_q3_mse_scale(blk);
                    cur_sc_f[r] = s;
                    cur_inv_s[r] = if s > 0.0 { 1.0 / s } else { 0.0 };
                    let sd = &mut sc_rest[r * s_stride + g * 2..r * s_stride + g * 2 + 2];
                    sd.copy_from_slice(&h.to_le_bytes());
                }
            }

            let g = col / GROUP_SIZE;
            let within = col % GROUP_SIZE;
            let q_sub = within / 8; // 0..4
            let j = within % 8; // 0..8
            let lo2_byte_off = g * 8 + j;
            let lo2_shift = (q_sub * 2) as u8;
            let hi1_byte_off = g * 4 + (j / 2);
            let hi1_shift = ((j & 1) * 4 + q_sub) as u8;

            let d = hinv_u[col * cols + col];
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let u_row_rem = &hinv_u[col * cols + (col + 1)..col * cols + i2];
            let rem_len = i2 - (col + 1);

            for r in 0..rows {
                let w_val = w[r * cols + col];
                let s = cur_sc_f[r];
                let (u3, q_val) = if s <= 0.0 {
                    (0u8, 0.0f32)
                } else {
                    let u = (w_val * cur_inv_s[r] + 3.5).round().clamp(0.0, 7.0) as u8;
                    (u, (u as f32 - 3.5) * s)
                };
                lo2_all[r * lo2_stride + lo2_byte_off] |= (u3 & 3) << lo2_shift;
                if (u3 & 4) != 0 {
                    hi1_all[r * hi1_stride + hi1_byte_off] |= 1u8 << hi1_shift;
                }
                if let Some(ref mut wd) = w_deq_out {
                    wd[r * cols + col] = q_val;
                }
                let e = (w_val - q_val) * inv_d;
                err_buf[r * count + i] = e;
                let w_rem = &mut w[r * cols + (col + 1)..r * cols + i2];
                for k in 0..rem_len {
                    w_rem[k] -= e * u_row_rem[k];
                }
            }
        }

        let rem_cols = cols - i2;
        if rem_cols > 0 {
            u_panel.resize(count * rem_cols, 0.0);
            for i in 0..count {
                let src = &hinv_u[(i1 + i) * cols + i2..(i1 + i) * cols + cols];
                u_panel[i * rem_cols..(i + 1) * rem_cols].copy_from_slice(src);
            }
            sgemm_sub_strided(
                &mut w[i2..],
                cols,
                &err_buf[..rows * count],
                count,
                &u_panel[..count * rem_cols],
                rem_cols,
                rows,
                rem_cols,
                count,
            );
        }
    }
}

/// Find MSE-optimal `Q4_G32` f16 scale for a 32-element weight group using the exact same
/// `0.65..=1.05` (step `0.05`) search grid as [`crate::quant::quantize_row_q4_g32_mse`].
#[inline]
fn find_q4_mse_scale(blk: &[f32]) -> (u16, f32) {
    debug_assert_eq!(blk.len(), 32);
    let mut amax = 0.0f32;
    for &v in blk {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        return (0, 0.0);
    }
    let base_s = amax / 7.0;
    let mut best_h = f32_to_f16(base_s);
    let mut best_s = f16_to_f32(best_h);
    let mut best_err = f32::INFINITY;
    for cand in (13..=21).map(|k| (k as f32 * 0.05) * base_s).chain([amax / 8.0]) {
        let h = f32_to_f16(cand);
        let s = f16_to_f32(h);
        if s <= 0.0 {
            continue;
        }
        let inv_s = 1.0 / s;
        let mut err = 0.0f32;
        for &x in blk {
            let q = (x * inv_s).round().clamp(-8.0, 7.0);
            let d = x - q * s;
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_h = h;
            best_s = s;
        }
    }
    (best_h, best_s)
}

/// Core blockwise GPTQ quantizer for a row slice (`rows` rows × `cols` cols) writing directly
/// into contiguous `qs_all` (`[rows, cols/2]`) and `sc_all` (`[rows, cols/32 * 2]`).
///
/// When `hinv_u == I`, output is bit-identical to [`crate::quant::quantize_row_q4_g32_mse`].
pub fn gptq_quantize_q4_g32_mse_slice(
    w: &mut [f32],
    rows: usize,
    cols: usize,
    hinv_u: &[f32],
    qs_all: &mut [u8],
    sc_all: &mut [u8],
    mut w_deq_out: Option<&mut [f32]>,
) {
    const GROUP_SIZE: usize = 32;
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(hinv_u.len(), cols * cols);
    debug_assert_eq!(cols % GROUP_SIZE, 0);
    let q_stride = cols / 2;
    let n_groups = cols / GROUP_SIZE;
    let s_stride = n_groups * 2;
    debug_assert_eq!(qs_all.len(), rows * q_stride);
    debug_assert_eq!(sc_all.len(), rows * s_stride);
    if let Some(ref wd) = w_deq_out {
        debug_assert_eq!(wd.len(), rows * cols);
    }

    qs_all.fill(0);
    sc_all.fill(0);

    let block_size = GPTQ_BLOCK_SIZE;
    debug_assert_eq!(block_size % GROUP_SIZE, 0);
    let mut err_buf = vec![0.0f32; rows * block_size];
    let mut cur_sc_f = vec![0.0f32; rows];
    let mut cur_inv_s = vec![0.0f32; rows];
    let mut u_panel = Vec::new();

    for i1 in (0..cols).step_by(block_size) {
        let i2 = (i1 + block_size).min(cols);
        let count = i2 - i1;

        for i in 0..count {
            let col = i1 + i;
            if col % GROUP_SIZE == 0 {
                let g = col / GROUP_SIZE;
                for r in 0..rows {
                    let blk = &w[r * cols + col..r * cols + col + GROUP_SIZE];
                    let (h, s) = find_q4_mse_scale(blk);
                    cur_sc_f[r] = s;
                    cur_inv_s[r] = if s > 0.0 { 1.0 / s } else { 0.0 };
                    let sd = &mut sc_all[r * s_stride + g * 2..r * s_stride + g * 2 + 2];
                    sd.copy_from_slice(&h.to_le_bytes());
                }
            }

            let g = col / GROUP_SIZE;
            let within = col % GROUP_SIZE;
            let is_hi = within >= 16;
            let byte_off = g * 16 + (within & 15);
            let shift: u8 = if is_hi { 4 } else { 0 };

            let d = hinv_u[col * cols + col];
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let u_row_rem = &hinv_u[col * cols + (col + 1)..col * cols + i2];
            let rem_len = i2 - (col + 1);

            for r in 0..rows {
                let w_val = w[r * cols + col];
                let s = cur_sc_f[r];
                let (u4, q_val) = if s <= 0.0 {
                    // Matches quantize_row_q4_g32_mse zero-group encoding (0x88: q=0 -> nibble 8)
                    (8u8, 0.0f32)
                } else {
                    let qi = (w_val * cur_inv_s[r]).round().clamp(-8.0, 7.0) as i32;
                    let u = (qi + 8) as u8;
                    (u & 0x0f, (qi as f32) * s)
                };
                qs_all[r * q_stride + byte_off] |= u4 << shift;
                if let Some(ref mut wd) = w_deq_out {
                    wd[r * cols + col] = q_val;
                }
                let e = (w_val - q_val) * inv_d;
                err_buf[r * count + i] = e;
                let w_rem = &mut w[r * cols + (col + 1)..r * cols + i2];
                for k in 0..rem_len {
                    w_rem[k] -= e * u_row_rem[k];
                }
            }
        }

        let rem_cols = cols - i2;
        if rem_cols > 0 {
            u_panel.resize(count * rem_cols, 0.0);
            for i in 0..count {
                let src = &hinv_u[(i1 + i) * cols + i2..(i1 + i) * cols + cols];
                u_panel[i * rem_cols..(i + 1) * rem_cols].copy_from_slice(src);
            }
            sgemm_sub_strided(
                &mut w[i2..],
                cols,
                &err_buf[..rows * count],
                count,
                &u_panel[..count * rem_cols],
                rem_cols,
                rows,
                rem_cols,
                count,
            );
        }
    }
}

/// Quantize `[rows, cols]` row-major f32 matrix `w` (already Hadamard-rotated if applicable)
/// into the `Q4_G32` SoA byte layout (`[qs][scales]`) using blockwise GPTQ with upper-triangular
/// `hinv_u` (`H^{-1} = U^T U`).
///
/// `w` is updated in place during GPTQ error propagation.
/// When `hinv_u == I`, output is bit-identical to `quantize_row_q4_g32_mse` per row.
pub fn gptq_quantize_q4_g32_mse(
    w: &mut [f32],
    rows: usize,
    cols: usize,
    hinv_u: &[f32],
    dst: &mut [u8],
    sc_off: usize,
    w_deq_out: Option<&mut [f32]>,
) {
    dst.fill(0);
    let q_stride = cols / 2;
    let s_stride = (cols / 32) * 2;
    let (qs_part, sc_part) = dst.split_at_mut(sc_off);
    gptq_quantize_q4_g32_mse_slice(
        w,
        rows,
        cols,
        hinv_u,
        &mut qs_part[..rows * q_stride],
        &mut sc_part[..rows * s_stride],
        w_deq_out,
    );
}

/// Multi-threaded row-parallel `Q4_G32 MSE + GPTQ` quantizer writing into `Q4_G32` SoA `dst`.
/// Each row is mathematically independent, so output is bit-identical regardless of `num_threads`.
pub fn gptq_quantize_q4_g32_mse_parallel(
    w: &mut [f32],
    rows: usize,
    cols: usize,
    hinv_u: &[f32],
    dst: &mut [u8],
    sc_off: usize,
    num_threads: usize,
) {
    dst.fill(0);
    let q_stride = cols / 2;
    let s_stride = (cols / 32) * 2;
    let (qs_part, sc_part) = dst.split_at_mut(sc_off);
    let qs_all = &mut qs_part[..rows * q_stride];
    let sc_all = &mut sc_part[..rows * s_stride];
    let n_thr = num_threads.clamp(1, rows.max(1));
    if n_thr == 1 || rows < 64 {
        gptq_quantize_q4_g32_mse_slice(w, rows, cols, hinv_u, qs_all, sc_all, None);
        return;
    }
    let rows_per = (rows + n_thr - 1) / n_thr;
    std::thread::scope(|s| {
        let mut w_rem = w;
        let mut q_rem = qs_all;
        let mut s_rem = sc_all;
        let mut r0 = 0usize;
        while r0 < rows {
            let take = rows_per.min(rows - r0);
            let (wc, wn) = w_rem.split_at_mut(take * cols);
            let (qc, qn) = q_rem.split_at_mut(take * q_stride);
            let (sc, sn) = s_rem.split_at_mut(take * s_stride);
            w_rem = wn;
            q_rem = qn;
            s_rem = sn;
            r0 += take;
            s.spawn(move || {
                gptq_quantize_q4_g32_mse_slice(wc, take, cols, hinv_u, qc, sc, None);
            });
        }
    });
}

/// Quantize `[rows, cols]` with MSE RTN into `dst` for `fmt` (`Q2G64`, `Q2G32`, or `Q3G32`).
pub fn rtn_quantize_matrix_fmt(
    w: &[f32],
    rows: usize,
    cols: usize,
    fmt: ExpertDType,
    dst: &mut [u8],
) {
    dst.fill(0);
    match fmt {
        ExpertDType::Q2G64 => {
            let sc_off = q2_g64_scales_offset(rows, cols);
            let n_groups = cols / 64;
            let q_stride = cols / 4;
            let s_stride = n_groups * 2;
            let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                quantize_row_q2_g64(
                    &w[r * cols..(r + 1) * cols],
                    &mut qs_all[r * q_stride..(r + 1) * q_stride],
                    &mut sc_tmp,
                );
                let sd = &mut sc_rest[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        ExpertDType::Q2G32 => {
            let sc_off = q2_g32_scales_offset(rows, cols);
            let n_groups = cols / 32;
            let q_stride = cols / 4;
            let s_stride = n_groups * 2;
            let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                quantize_row_q2_g32_mse(
                    &w[r * cols..(r + 1) * cols],
                    &mut qs_all[r * q_stride..(r + 1) * q_stride],
                    &mut sc_tmp,
                );
                let sd = &mut sc_rest[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        ExpertDType::Q3G32 => {
            let hi1_off = q3_g32_hi1_offset(rows, cols);
            let sc_off = q3_g32_scales_offset(rows, cols);
            let n_groups = cols / 32;
            let lo2_stride = cols / 4;
            let hi1_stride = cols / 8;
            let s_stride = n_groups * 2;
            let (lo2_all, rest1) = dst.split_at_mut(hi1_off);
            let (hi1_all, sc_rest) = rest1.split_at_mut(sc_off - hi1_off);
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                quantize_row_q3_g32(
                    &w[r * cols..(r + 1) * cols],
                    &mut lo2_all[r * lo2_stride..(r + 1) * lo2_stride],
                    &mut hi1_all[r * hi1_stride..(r + 1) * hi1_stride],
                    &mut sc_tmp,
                );
                let sd = &mut sc_rest[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        ExpertDType::Q4G32 => {
            panic!("rtn_quantize_matrix_fmt does not support Q4G32 experts yet");
        }
    }
}

/// Quantize `[rows, cols]` with MSE RTN (`Q2G64`, `Q2G32`, or `Q3G32`) and immediately dequantize
/// into `w_deq`.
fn rtn_quantize_dequant_fmt(
    w: &[f32],
    rows: usize,
    cols: usize,
    fmt: ExpertDType,
    w_deq: &mut [f32],
) {
    match fmt {
        ExpertDType::Q2G64 | ExpertDType::Q2G32 => {
            rtn_quantize_dequant_q2(w, rows, cols, fmt == ExpertDType::Q2G64, w_deq);
        }
        ExpertDType::Q3G32 => {
            let n_groups = cols / 32;
            let mut lo2 = vec![0u8; cols / 4];
            let mut hi1 = vec![0u8; cols / 8];
            let mut sc = vec![0u16; n_groups];
            let mut sc_bytes = vec![0u8; n_groups * 2];
            for r in 0..rows {
                let row = &w[r * cols..(r + 1) * cols];
                quantize_row_q3_g32(row, &mut lo2, &mut hi1, &mut sc);
                for (g, &h) in sc.iter().enumerate() {
                    sc_bytes[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
                dequantize_row_q3_g32_bytes(
                    &lo2,
                    &hi1,
                    &sc_bytes,
                    &mut w_deq[r * cols..(r + 1) * cols],
                );
            }
        }
        ExpertDType::Q4G32 => {
            panic!("rtn_quantize_dequant_fmt does not support Q4G32 experts yet");
        }
    }
}

// ---------------------------------------------------------------------------
// Per-expert GPTQ + held-out RTN vs GPTQ evaluation helpers
// ---------------------------------------------------------------------------

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Quantize `[rows, cols]` with MSE RTN (`Q2_G32` or `Q2_G64`) and immediately dequantize
/// into `w_deq` (used only in `--calib-report` evaluation mode).
fn rtn_quantize_dequant_q2(w: &[f32], rows: usize, cols: usize, use_g64: bool, w_deq: &mut [f32]) {
    let n_groups = if use_g64 { cols / 64 } else { cols / 32 };
    let mut qs = vec![0u8; cols / 4];
    let mut sc = vec![0u16; n_groups];
    let mut sc_bytes = vec![0u8; n_groups * 2];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        if use_g64 {
            quantize_row_q2_g64(row, &mut qs, &mut sc);
        } else {
            quantize_row_q2_g32_mse(row, &mut qs, &mut sc);
        }
        for (g, &h) in sc.iter().enumerate() {
            sc_bytes[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
        let dst = &mut w_deq[r * cols..(r + 1) * cols];
        if use_g64 {
            dequantize_row_q2_g64(&qs, &sc_bytes, dst);
        } else {
            dequantize_row_q2_g32(&qs, &sc_bytes, dst);
        }
    }
}

/// Accumulator for weighted squared L2 output errors `sum(w^2 * ||y - y_hat||^2)` and
/// `sum(w^2 * ||y||^2)` across routed `(token, expert)` pairs.
#[derive(Debug, Default, Clone, Copy)]
pub struct ErrorAccum {
    pub err_rtn: f64,
    pub err_gptq: f64,
    pub ref_norm2: f64,
}

impl ErrorAccum {
    pub fn add(&mut self, other: &Self) {
        self.err_rtn += other.err_rtn;
        self.err_gptq += other.err_gptq;
        self.ref_norm2 += other.ref_norm2;
    }

    pub fn rtn_rel(&self) -> f64 {
        if self.ref_norm2 > 0.0 {
            self.err_rtn / self.ref_norm2
        } else {
            0.0
        }
    }

    pub fn gptq_rel(&self) -> f64 {
        if self.ref_norm2 > 0.0 {
            self.err_gptq / self.ref_norm2
        } else {
            0.0
        }
    }

    /// Percentage reduction in squared relative error: `100 * (rtn - gptq) / rtn`.
    pub fn gain_pct(&self) -> f64 {
        if self.err_rtn > 0.0 {
            100.0 * (self.err_rtn - self.err_gptq) / self.err_rtn
        } else {
            0.0
        }
    }
}

/// Per-layer RTN vs GPTQ held-out error metrics.
#[derive(Debug, Default, Clone)]
pub struct LayerCalibMetrics {
    pub layer: usize,
    pub cold_experts: usize,
    pub gate: ErrorAccum,
    pub up: ErrorAccum,
    pub down: ErrorAccum,
    pub ffn_e2e: ErrorAccum,
}

impl LayerCalibMetrics {
    pub fn accumulate(&mut self, other: &Self) {
        self.cold_experts += other.cold_experts;
        self.gate.add(&other.gate);
        self.up.add(&other.up);
        self.down.add(&other.down);
        self.ffn_e2e.add(&other.ffn_e2e);
    }
}

fn accum_weighted_output_error(
    acc: &mut ErrorAccum,
    y_true: &[f32],
    y_rtn: &[f32],
    y_gptq: &[f32],
    token_w2: &[f32],
    dim: usize,
) {
    let n_tok = token_w2.len();
    for t in 0..n_tok {
        let w2 = token_w2[t] as f64;
        let off = t * dim;
        let yt = &y_true[off..off + dim];
        let yr = &y_rtn[off..off + dim];
        let yg = &y_gptq[off..off + dim];
        let mut r2 = 0.0f64;
        let mut er = 0.0f64;
        let mut eg = 0.0f64;
        for j in 0..dim {
            let v = yt[j] as f64;
            let dr = v - (yr[j] as f64);
            let dg = v - (yg[j] as f64);
            r2 += v * v;
            er += dr * dr;
            eg += dg * dg;
        }
        acc.ref_norm2 += w2 * r2;
        acc.err_rtn += w2 * er;
        acc.err_gptq += w2 * eg;
    }
}

/// Pack one routed expert `(gate, up, down)` using GPTQ in `fmt` (`Q2G64`, `Q2G32`, or `Q3G32`)
/// into `(g_sl, u_sl, d_sl)`.
///
/// Expects `w_gate` (`[moe_inter, hs]`), `w_up` (`[moe_inter, hs]`), and `w_down`
/// (`[hs, moe_inter]`) to already be dequantized and Hadamard-rotated (`exp_had`).
#[allow(clippy::too_many_arguments)]
pub fn pack_expert_gptq_fmt(
    eid: usize,
    hs: usize,
    moe_inter: usize,
    exp_had: u32,
    fmt: ExpertDType,
    w_gate: &mut [f32],
    w_up: &mut [f32],
    w_down: &mut [f32],
    u_gu: &[f32],
    calib: &CalibLayer,
    fit_tokens: usize,
    fit_route: &[(usize, f32)],
    eval_route: Option<&[(usize, f32)]>,
    g_sl: &mut [u8],
    u_sl: &mut [u8],
    d_sl: &mut [u8],
) -> LayerCalibMetrics {
    let mut metrics = LayerCalibMetrics::default();
    let do_eval = eval_route.is_some_and(|r| !r.is_empty());

    let quantize_with_gptq = |w: &mut [f32],
                              rows: usize,
                              cols: usize,
                              u_inv: &[f32],
                              dst: &mut [u8],
                              w_deq_out: Option<&mut [f32]>| {
        match fmt {
            ExpertDType::Q2G64 => {
                let sc_off = q2_g64_scales_offset(rows, cols);
                gptq_quantize_q2(w, rows, cols, u_inv, true, dst, sc_off, w_deq_out);
            }
            ExpertDType::Q2G32 => {
                let sc_off = q2_g32_scales_offset(rows, cols);
                gptq_quantize_q2(w, rows, cols, u_inv, false, dst, sc_off, w_deq_out);
            }
            ExpertDType::Q3G32 => {
                let hi1_off = q3_g32_hi1_offset(rows, cols);
                let sc_off = q3_g32_scales_offset(rows, cols);
                gptq_quantize_q3_g32(w, rows, cols, u_inv, dst, hi1_off, sc_off, w_deq_out);
            }
            ExpertDType::Q4G32 => {
                panic!("pack_expert_gptq_fmt does not support Q4G32 experts yet");
            }
        }
    };

    // Gather held-out eval activations once if needed.
    let (x_eval, w2_eval) = if let Some(er) = eval_route.filter(|r| !r.is_empty()) {
        let n_ev = er.len();
        let mut xe = vec![0.0f32; n_ev * hs];
        let mut w2 = vec![0.0f32; n_ev];
        for (idx, &(t, rw)) in er.iter().enumerate() {
            xe[idx * hs..(idx + 1) * hs].copy_from_slice(&calib.x_rot[t * hs..(t + 1) * hs]);
            w2[idx] = rw * rw;
        }
        (xe, w2)
    } else {
        (Vec::new(), Vec::new())
    };
    let n_ev = w2_eval.len();

    // --- 1. gate ---
    let mut y_g_true = Vec::new();
    let mut y_g_rtn = Vec::new();
    let mut y_g_gptq = Vec::new();
    let mut w_tmp_rtn = Vec::new();
    if do_eval {
        y_g_true.resize(n_ev * moe_inter, 0.0);
        y_g_rtn.resize(n_ev * moe_inter, 0.0);
        y_g_gptq.resize(n_ev * moe_inter, 0.0);
        sgemm_nt(&mut y_g_true, &x_eval, w_gate, n_ev, moe_inter, hs);
        w_tmp_rtn.resize(moe_inter * hs, 0.0);
        rtn_quantize_dequant_fmt(w_gate, moe_inter, hs, fmt, &mut w_tmp_rtn);
        sgemm_nt(&mut y_g_rtn, &x_eval, &w_tmp_rtn, n_ev, moe_inter, hs);
    }
    let mut w_gate_deq = vec![0.0f32; moe_inter * hs];
    quantize_with_gptq(w_gate, moe_inter, hs, u_gu, g_sl, Some(&mut w_gate_deq));
    if do_eval {
        sgemm_nt(&mut y_g_gptq, &x_eval, &w_gate_deq, n_ev, moe_inter, hs);
        accum_weighted_output_error(
            &mut metrics.gate,
            &y_g_true,
            &y_g_rtn,
            &y_g_gptq,
            &w2_eval,
            moe_inter,
        );
    }

    // --- 2. up ---
    let mut y_u_true = Vec::new();
    let mut y_u_rtn = Vec::new();
    let mut y_u_gptq = Vec::new();
    if do_eval {
        y_u_true.resize(n_ev * moe_inter, 0.0);
        y_u_rtn.resize(n_ev * moe_inter, 0.0);
        y_u_gptq.resize(n_ev * moe_inter, 0.0);
        sgemm_nt(&mut y_u_true, &x_eval, w_up, n_ev, moe_inter, hs);
        rtn_quantize_dequant_fmt(w_up, moe_inter, hs, fmt, &mut w_tmp_rtn);
        sgemm_nt(&mut y_u_rtn, &x_eval, &w_tmp_rtn, n_ev, moe_inter, hs);
    }
    let mut w_up_deq = vec![0.0f32; moe_inter * hs];
    quantize_with_gptq(w_up, moe_inter, hs, u_gu, u_sl, Some(&mut w_up_deq));
    if do_eval {
        sgemm_nt(&mut y_u_gptq, &x_eval, &w_up_deq, n_ev, moe_inter, hs);
        accum_weighted_output_error(
            &mut metrics.up,
            &y_u_true,
            &y_u_rtn,
            &y_u_gptq,
            &w2_eval,
            moe_inter,
        );
    }

    // --- 3. down: build per-expert Hessian from â_e = silu(Ŵ_gate x) ⊙ (Ŵ_up x) ---
    let n_routed = fit_route.len();
    let target_n = moe_inter.min(fit_tokens);
    let is_cold = n_routed < target_n;
    if is_cold {
        metrics.cold_experts = 1;
    }
    let n_supp = target_n.saturating_sub(n_routed);
    let n_fit_down = n_routed + n_supp;

    let mut x_fit = vec![0.0f32; n_fit_down * hs];
    let mut w_fit = vec![0.0f32; n_fit_down];

    let mut sum_routed_w2 = 0.0f64;
    for (idx, &(t, rw)) in fit_route.iter().enumerate() {
        x_fit[idx * hs..(idx + 1) * hs].copy_from_slice(&calib.x_rot[t * hs..(t + 1) * hs]);
        let w2 = rw * rw;
        w_fit[idx] = w2;
        sum_routed_w2 += w2 as f64;
    }
    let mean_routed_w2 = if n_routed > 0 && sum_routed_w2 > 0.0 {
        (sum_routed_w2 / (n_routed as f64)) as f32
    } else {
        for wf in &mut w_fit[..n_routed] {
            *wf = 1.0;
        }
        1.0f32 / ((calib.topk as f32) * (calib.topk as f32))
    };
    if n_supp > 0 && fit_tokens > 0 {
        let supp_w = DOWN_SUPPLEMENT_GAMMA * mean_routed_w2;
        let step = fit_tokens as f64 / (n_supp as f64);
        let offset = ((eid * 997) % fit_tokens) as f64;
        for k in 0..n_supp {
            let t = ((offset + (k as f64) * step) as usize) % fit_tokens;
            let dst = n_routed + k;
            x_fit[dst * hs..(dst + 1) * hs].copy_from_slice(&calib.x_rot[t * hs..(t + 1) * hs]);
            w_fit[dst] = supp_w;
        }
    }

    let mut g_fit = vec![0.0f32; n_fit_down * moe_inter];
    let mut u_fit = vec![0.0f32; n_fit_down * moe_inter];
    sgemm_nt(&mut g_fit, &x_fit, &w_gate_deq, n_fit_down, moe_inter, hs);
    sgemm_nt(&mut u_fit, &x_fit, &w_up_deq, n_fit_down, moe_inter, hs);
    for idx in 0..g_fit.len() {
        g_fit[idx] = silu(g_fit[idx]) * u_fit[idx];
    }
    if exp_had > 0 {
        for t in 0..n_fit_down {
            fwht_inplace(&mut g_fit[t * moe_inter..(t + 1) * moe_inter], exp_had);
        }
    }

    let mut h_down = compute_hessian(&g_fit, n_fit_down, moe_inter, Some(&w_fit), 1);
    let _lw_alpha = ledoit_wolf_shrink_inplace(&mut h_down, moe_inter, &g_fit, n_fit_down, Some(&w_fit));
    let damp_down = if fmt == ExpertDType::Q3G32 {
        GPTQ_DAMP_Q3_DOWN
    } else {
        GPTQ_DAMP_DOWN
    };
    let u_down = compute_hinv_chol(&h_down, moe_inter, damp_down);

    let mut a_true_ev = Vec::new();
    let mut a_rtn_ev = Vec::new();
    let mut a_gptq_ev = Vec::new();
    let mut y_d_true = Vec::new();
    let mut y_d_rtn = Vec::new();
    let mut y_ffn_rtn = Vec::new();
    if do_eval {
        a_true_ev.resize(n_ev * moe_inter, 0.0);
        a_rtn_ev.resize(n_ev * moe_inter, 0.0);
        a_gptq_ev.resize(n_ev * moe_inter, 0.0);
        for idx in 0..(n_ev * moe_inter) {
            a_true_ev[idx] = silu(y_g_true[idx]) * y_u_true[idx];
            a_rtn_ev[idx] = silu(y_g_rtn[idx]) * y_u_rtn[idx];
            a_gptq_ev[idx] = silu(y_g_gptq[idx]) * y_u_gptq[idx];
        }
        if exp_had > 0 {
            for t in 0..n_ev {
                fwht_inplace(&mut a_true_ev[t * moe_inter..(t + 1) * moe_inter], exp_had);
                fwht_inplace(&mut a_rtn_ev[t * moe_inter..(t + 1) * moe_inter], exp_had);
                fwht_inplace(&mut a_gptq_ev[t * moe_inter..(t + 1) * moe_inter], exp_had);
            }
        }
        y_d_true.resize(n_ev * hs, 0.0);
        y_d_rtn.resize(n_ev * hs, 0.0);
        y_ffn_rtn.resize(n_ev * hs, 0.0);
        sgemm_nt(&mut y_d_true, &a_true_ev, w_down, n_ev, hs, moe_inter);
        w_tmp_rtn.resize(hs * moe_inter, 0.0);
        rtn_quantize_dequant_fmt(w_down, hs, moe_inter, fmt, &mut w_tmp_rtn);
        sgemm_nt(&mut y_d_rtn, &a_true_ev, &w_tmp_rtn, n_ev, hs, moe_inter);
        sgemm_nt(&mut y_ffn_rtn, &a_rtn_ev, &w_tmp_rtn, n_ev, hs, moe_inter);
    }

    let mut w_down_deq = if do_eval {
        vec![0.0f32; hs * moe_inter]
    } else {
        Vec::new()
    };
    quantize_with_gptq(
        w_down,
        hs,
        moe_inter,
        &u_down,
        d_sl,
        if do_eval { Some(&mut w_down_deq) } else { None },
    );

    if do_eval {
        let mut y_d_gptq = vec![0.0f32; n_ev * hs];
        let mut y_ffn_gptq = vec![0.0f32; n_ev * hs];
        sgemm_nt(&mut y_d_gptq, &a_true_ev, &w_down_deq, n_ev, hs, moe_inter);
        sgemm_nt(&mut y_ffn_gptq, &a_gptq_ev, &w_down_deq, n_ev, hs, moe_inter);
        accum_weighted_output_error(
            &mut metrics.down,
            &y_d_true,
            &y_d_rtn,
            &y_d_gptq,
            &w2_eval,
            hs,
        );
        accum_weighted_output_error(
            &mut metrics.ffn_e2e,
            &y_d_true,
            &y_ffn_rtn,
            &y_ffn_gptq,
            &w2_eval,
            hs,
        );
    }

    metrics
}

/// Pack one routed expert `(gate, up, down)` using GPTQ (`Q2_G32` or `Q2_G64`) into `(g_sl, u_sl, d_sl)`.
#[allow(clippy::too_many_arguments)]
pub fn pack_expert_gptq(
    eid: usize,
    hs: usize,
    moe_inter: usize,
    exp_had: u32,
    use_g64: bool,
    _g_sc_off: usize,
    _d_sc_off: usize,
    w_gate: &mut [f32],
    w_up: &mut [f32],
    w_down: &mut [f32],
    u_gu: &[f32],
    calib: &CalibLayer,
    fit_tokens: usize,
    fit_route: &[(usize, f32)],
    eval_route: Option<&[(usize, f32)]>,
    g_sl: &mut [u8],
    u_sl: &mut [u8],
    d_sl: &mut [u8],
) -> LayerCalibMetrics {
    let fmt = if use_g64 {
        ExpertDType::Q2G64
    } else {
        ExpertDType::Q2G32
    };
    pack_expert_gptq_fmt(
        eid, hs, moe_inter, exp_had, fmt, w_gate, w_up, w_down, u_gu, calib, fit_tokens, fit_route,
        eval_route, g_sl, u_sl, d_sl,
    )
}

// ---------------------------------------------------------------------------
// Stage 3: Per-expert sensitivity, SuMoE S_max, shrinkage & MCKP allocator
// ---------------------------------------------------------------------------

/// Per-(layer, expert) calibration sensitivity & SuMoE peak output statistics.
#[derive(Debug, Clone, Default)]
pub struct ExpertSensitivity {
    pub layer: usize,
    pub expert: usize,
    pub n_fit: usize,
    /// Usage-weighted reference output energy `Σ w^2 ||y_true||_2^2`.
    pub sig: f64,
    /// Usage-weighted FFN output squared error under `Q2_G64` RTN.
    pub err_q2g64: f64,
    /// Usage-weighted FFN output squared error under `Q3_G32` RTN.
    pub err_q3g32: f64,
    /// SuMoE peak output magnitude `max_{t ∈ routed} ||y_true(x_t)||_∞`.
    pub s_max: f32,
}

/// Configuration for Stage 3 per-expert mixed-precision allocation (`{Q2_G64, Q3_G32}`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixedAllocConfig {
    /// Target byte budget as a multiplier of uniform `Q2_G32` expert bytes (e.g. `1.00`).
    pub budget: f64,
    /// Empirical-Bayes shrinkage factor `α ∈ [0.0, 1.0]` toward each layer's mean error.
    pub alpha: f64,
    /// If `true`, normalize each layer's errors by its total signal energy `Σ_e sig(l, e)`.
    pub layer_normalized: bool,
    /// If `true`, allocate the same Q3 count to every MoE layer (largest that fits `budget`,
    /// handing out the remainder one per layer from `first_moe_layer`), ranking experts within
    /// each layer by sensitivity (ties by expert id). Mutually exclusive with `layer_normalized`
    /// and `pin_edge_layers > 0`.
    pub per_layer: bool,
    /// Number of top SuMoE super experts (by `s_max`) pinned to `Q3_G32` regardless of slope.
    pub pin_super: usize,
    /// Optional number of edge MoE layers at both ends (`first_moe_layer..first+N` and
    /// `num_layers-N..num_layers`) pinned to `Q3_G32` (default `0`, off).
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

/// Per-layer summary of a mixed-precision expert allocation.
#[derive(Debug, Clone, Default)]
pub struct LayerAllocSummary {
    pub layer: usize,
    pub q3_count: usize,
    pub q2g64_count: usize,
    pub pinned_super_count: usize,
    pub expert_bytes: u64,
}

/// Result of Stage 3 mixed-precision allocation across all layers and experts.
#[derive(Debug, Clone)]
pub struct MixedAllocPlan {
    pub config: MixedAllocConfig,
    pub first_moe_layer: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    /// Assigned format per `[layer][expert]` (`dtypes[l]` is empty for dense layers `l < first_moe_layer`).
    pub dtypes: Vec<Vec<ExpertDType>>,
    /// List of `(layer, expert, s_max)` pinned as SuMoE super experts.
    pub pinned_super: Vec<(usize, usize, f32)>,
    pub layers: Vec<LayerAllocSummary>,
    pub total_q3: usize,
    pub total_q2g64: usize,
    pub total_expert_bytes: u64,
    pub uniform_q2g32_bytes: u64,
    pub budget_bytes: u64,
}

impl MixedAllocPlan {
    /// Look up the allocation summary for model layer `layer`, or `None` for dense layers.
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

/// Transpose `src[n, k]` into `dst[k, n]` in 16x16 cache-friendly tiles.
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

/// Fast cache-blocked `6x16` AVX2+FMA `C[m, n] = A[m, k] * B_T[k, n]` (handles arbitrary `n`).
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
                        let c0p = c.as_mut_ptr().add((i + 0) * n + j);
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

                        let a0p = a.as_ptr().add((i + 0) * k);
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

/// Fast `C[m, n] = A[m, k] * B[n, k]^T` using reusable transpose scratch `bt[k * n]`.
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

/// Compute per-expert `Q2_G64` / `Q3_G32` usage-weighted FFN output error and SuMoE `S_max`
/// on the `fit` split (`[0..fit_tokens)`) for one MoE layer using a caller-provided rotated weight loader.
///
/// `load_expert(eid, wg, wu, wd)` must fill `wg[inter * hs]`, `wu[inter * hs]`, `wd[hs * inter]`
/// with `f32` weights already rotated by `had_log2`.
#[allow(clippy::too_many_arguments)]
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

/// Compute per-expert `Q2_G64` / `Q3_G32` usage-weighted FFN output error and SuMoE `S_max`
/// on the `fit` split (`[0..fit_tokens)`) for one Qwen4 MoE layer.
#[allow(clippy::too_many_arguments)]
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

/// Allocate per-expert `{Q2_G64, Q3_G32}` formats across MoE layers `first_moe_layer..num_layers`:
/// 1. Compute objective errors (raw or layer-normalized by `Σ_e sig(l, e)`).
/// 2. Shrink each expert's errors toward its layer mean with `alpha` (`(1 - α) e + α mean_l(e)`).
/// 3. Optionally pin `pin_edge_layers` edge MoE layers at both ends to `Q3_G32`, then pin the
///    top `pin_super` super experts by SuMoE `s_max` (> 0) to `Q3_G32` (never exceeding `budget_bytes`).
/// 4. Greedily upgrade remaining experts from `Q2_G64 -> Q3_G32` in descending order of
///    shrunk error reduction per byte `(shrunk_q2 - shrunk_q3) / Δbytes` until `budget_bytes`
///    (`round(budget * uniform_q2g32_bytes)`) is reached. Budgets at or above all-`Q3_G32` upgrade
///    every MoE expert to `Q3_G32`.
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

    // Index sensitivities cleanly by (li = layer - first_moe_layer, expert).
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

    // 1. Objective errors (raw or layer-normalized).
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

    // 2. Shrink each expert's errors toward its layer mean with α.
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

    // 3. Initialize all experts to Q2_G64, optionally pin edge layers, then pin top `pin_super`
    //    by SuMoE S_max (> 0) to Q3_G32.
    let mut assign = vec![ExpertDType::Q2G64; n_total];
    let mut is_pinned = vec![false; n_total];
    let mut is_pinned_super = vec![false; n_total];
    let mut used_bytes = min_bytes;
    let mut pinned_super = Vec::new();

    if config.per_layer {
        // Equal Q3 share per MoE layer: largest count that fits `budget_bytes`, handing out
        // the remainder one per layer from `first_moe_layer`.
        let total_q3_budget = (((budget_bytes - min_bytes) / delta_bytes) as usize).min(n_total);
        let base_q3 = total_q3_budget / moe_layers;
        let rem_q3 = total_q3_budget % moe_layers;
        let target_q3: Vec<usize> = (0..moe_layers)
            .map(|li| (base_q3 + usize::from(li < rem_q3)).min(num_experts))
            .collect();
        let mut layer_q3_used = vec![0usize; moe_layers];

        // Honor SuMoE super-expert pinning within each layer's equal Q3 quota so per-layer
        // counts and budget invariants are strictly preserved.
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

        // Fill remaining per-layer quota by existing within-layer sensitivity ranking
        // (shrunk_gain descending, ties by expert id ascending).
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

        // 4. Multi-choice knapsack greedy over {Q2_G64, Q3_G32} on remaining budget.
        // Every upgrade step has identical Δbytes = b_q3g32 - b_q2g64, so sorting by slope
        // `shrunk_gain / Δbytes` descending is equivalent to sorting by `shrunk_gain` descending.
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
        // When budget reaches all-Q3_G32, upgrade any remaining cold/zero-gain experts as well.
        if budget_bytes >= max_bytes {
            for idx in 0..n_total {
                if assign[idx] != ExpertDType::Q3G32 && used_bytes + delta_bytes <= budget_bytes {
                    assign[idx] = ExpertDType::Q3G32;
                    used_bytes += delta_bytes;
                }
            }
        }
    }

    // Build per-layer summaries.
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

/// Allocate per-expert `{Q2_G64, Q3_G32}` formats across all `num_layers × num_experts`
/// (starting at layer 0, e.g., Qwen4 MoE).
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

// ---------------------------------------------------------------------------
// Report formatting & JSON writer
// ---------------------------------------------------------------------------

pub struct CalibReport {
    pub calib_dir: String,
    pub model: String,
    pub profile: String,
    pub had_block: usize,
    pub moe_dtype: String,
    pub split: CalibSplit,
    pub pack_secs: f64,
    pub gptq_experts_secs: f64,
    pub layers: Vec<LayerCalibMetrics>,
    pub totals: LayerCalibMetrics,
    pub mixed_plan: Option<MixedAllocPlan>,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl CalibReport {
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        let split_name = if self.split.is_holdout {
            "holdout"
        } else {
            "all"
        };
        let eval_tokens = self.split.total_tokens - self.split.eval_start;
        let _ = writeln!(out, "{{");
        let _ = writeln!(out, "  \"version\": 1,");
        let _ = writeln!(out, "  \"calib_dir\": {},", json_escape(&self.calib_dir));
        let _ = writeln!(out, "  \"model\": {},", json_escape(&self.model));
        let _ = writeln!(out, "  \"profile\": {},", json_escape(&self.profile));
        let _ = writeln!(out, "  \"had_block\": {},", self.had_block);
        let _ = writeln!(out, "  \"moe_dtype\": {},", json_escape(&self.moe_dtype));
        let _ = writeln!(out, "  \"damp_gate_up\": {GPTQ_DAMP_GATE_UP},");
        let _ = writeln!(out, "  \"damp_down\": {GPTQ_DAMP_DOWN},");
        let _ = writeln!(out, "  \"down_supplement_gamma\": {DOWN_SUPPLEMENT_GAMMA},");
        let _ = writeln!(out, "  \"split\": {},", json_escape(split_name));
        let _ = writeln!(out, "  \"fit_tokens\": {},", self.split.fit_tokens);
        let _ = writeln!(out, "  \"eval_tokens\": {eval_tokens},");
        let _ = writeln!(out, "  \"fit_docs\": {},", self.split.fit_docs);
        let _ = writeln!(out, "  \"eval_docs\": {},", self.split.eval_docs);
        let _ = writeln!(out, "  \"pack_secs\": {:.3},", self.pack_secs);
        let _ = writeln!(out, "  \"gptq_experts_secs\": {:.3},", self.gptq_experts_secs);
        if let Some(ref mp) = self.mixed_plan {
            let obj = if mp.config.per_layer {
                "per_layer"
            } else if mp.config.layer_normalized {
                "layer_norm"
            } else {
                "raw"
            };
            let _ = writeln!(out, "  \"mixed_alloc\": {{");
            let _ = writeln!(out, "    \"budget\": {:.6},", mp.config.budget);
            let _ = writeln!(out, "    \"alpha\": {:.6},", mp.config.alpha);
            let _ = writeln!(out, "    \"objective\": {},", json_escape(obj));
            let _ = writeln!(out, "    \"pin_super\": {},", mp.config.pin_super);
            let _ = writeln!(out, "    \"pinned_count\": {},", mp.pinned_super.len());
            let _ = writeln!(out, "    \"total_q3_g32\": {},", mp.total_q3);
            let _ = writeln!(out, "    \"total_q2_g64\": {},", mp.total_q2g64);
            let _ = writeln!(out, "    \"total_expert_bytes\": {},", mp.total_expert_bytes);
            let _ = writeln!(out, "    \"uniform_q2_g32_bytes\": {},", mp.uniform_q2g32_bytes);
            let _ = writeln!(out, "    \"budget_bytes\": {},", mp.budget_bytes);
            let _ = writeln!(out, "    \"layers\": [");
            for (idx, ls) in mp.layers.iter().enumerate() {
                let comma = if idx + 1 < mp.layers.len() { "," } else { "" };
                let _ = writeln!(
                    out,
                    "      {{\"layer\": {}, \"q3_g32\": {}, \"q2_g64\": {}, \"pinned_super\": {}, \"expert_bytes\": {}}}{comma}",
                    ls.layer, ls.q3_count, ls.q2g64_count, ls.pinned_super_count, ls.expert_bytes
                );
            }
            let _ = writeln!(out, "    ]");
            let _ = writeln!(out, "  }},");
        }
        let t = &self.totals;
        let _ = writeln!(out, "  \"totals\": {{");
        let _ = writeln!(out, "    \"cold_experts\": {},", t.cold_experts);
        let _ = writeln!(out, "    \"gate_rtn\": {:.6},", t.gate.rtn_rel());
        let _ = writeln!(out, "    \"gate_gptq\": {:.6},", t.gate.gptq_rel());
        let _ = writeln!(out, "    \"gate_gain_pct\": {:.3},", t.gate.gain_pct());
        let _ = writeln!(out, "    \"up_rtn\": {:.6},", t.up.rtn_rel());
        let _ = writeln!(out, "    \"up_gptq\": {:.6},", t.up.gptq_rel());
        let _ = writeln!(out, "    \"up_gain_pct\": {:.3},", t.up.gain_pct());
        let _ = writeln!(out, "    \"down_rtn\": {:.6},", t.down.rtn_rel());
        let _ = writeln!(out, "    \"down_gptq\": {:.6},", t.down.gptq_rel());
        let _ = writeln!(out, "    \"down_gain_pct\": {:.3},", t.down.gain_pct());
        let _ = writeln!(out, "    \"ffn_e2e_rtn\": {:.6},", t.ffn_e2e.rtn_rel());
        let _ = writeln!(out, "    \"ffn_e2e_gptq\": {:.6},", t.ffn_e2e.gptq_rel());
        let _ = writeln!(out, "    \"ffn_e2e_gain_pct\": {:.3}", t.ffn_e2e.gain_pct());
        let _ = writeln!(out, "  }},");
        let _ = writeln!(out, "  \"layers\": [");
        for (idx, lm) in self.layers.iter().enumerate() {
            let comma = if idx + 1 < self.layers.len() { "," } else { "" };
            let _ = writeln!(
                out,
                "    {{\"layer\": {}, \"cold_experts\": {}, \"gate_rtn\": {:.6}, \"gate_gptq\": {:.6}, \"up_rtn\": {:.6}, \"up_gptq\": {:.6}, \"down_rtn\": {:.6}, \"down_gptq\": {:.6}, \"ffn_e2e_rtn\": {:.6}, \"ffn_e2e_gptq\": {:.6}}}{comma}",
                lm.layer,
                lm.cold_experts,
                lm.gate.rtn_rel(),
                lm.gate.gptq_rel(),
                lm.up.rtn_rel(),
                lm.up.gptq_rel(),
                lm.down.rtn_rel(),
                lm.down.gptq_rel(),
                lm.ffn_e2e.rtn_rel(),
                lm.ffn_e2e.gptq_rel(),
            );
        }
        let _ = writeln!(out, "  ]");
        let _ = writeln!(out, "}}");
        out
    }

    pub fn print_stderr(&self) {
        let eval_tokens = self.split.total_tokens - self.split.eval_start;
        let split_label = if self.split.is_holdout {
            format!(
                "holdout (fit={} tok / {} docs, eval={} tok / {} docs)",
                self.split.fit_tokens, self.split.fit_docs, eval_tokens, self.split.eval_docs
            )
        } else {
            format!("all-tokens ({} tok)", self.split.fit_tokens)
        };
        eprintln!(
            "GPTQ calibration report [{} | {} | had_block={} | experts={:.1}s]:",
            self.moe_dtype, split_label, self.had_block, self.gptq_experts_secs
        );
        eprintln!(
            "  {:>5} | {:>17} | {:>17} | {:>17} | {:>17} | {:>4}",
            "layer",
            "gate (RTN->GPTQ)",
            "up (RTN->GPTQ)",
            "down (RTN->GPTQ)",
            "e2e (RTN->GPTQ)",
            "cold"
        );
        for lm in &self.layers {
            eprintln!(
                "  L{:02}   | {:.5}->{:.5} | {:.5}->{:.5} | {:.5}->{:.5} | {:.5}->{:.5} | {:>4}",
                lm.layer,
                lm.gate.rtn_rel(),
                lm.gate.gptq_rel(),
                lm.up.rtn_rel(),
                lm.up.gptq_rel(),
                lm.down.rtn_rel(),
                lm.down.gptq_rel(),
                lm.ffn_e2e.rtn_rel(),
                lm.ffn_e2e.gptq_rel(),
                lm.cold_experts,
            );
        }
        let t = &self.totals;
        eprintln!(
            "  TOTAL | {:.5}->{:.5} ({:+.2}%) | {:.5}->{:.5} ({:+.2}%) | {:.5}->{:.5} ({:+.2}%) | {:.5}->{:.5} ({:+.2}%) | {:>4}",
            t.gate.rtn_rel(),
            t.gate.gptq_rel(),
            t.gate.gain_pct(),
            t.up.rtn_rel(),
            t.up.gptq_rel(),
            t.up.gain_pct(),
            t.down.rtn_rel(),
            t.down.gptq_rel(),
            t.down.gain_pct(),
            t.ffn_e2e.rtn_rel(),
            t.ffn_e2e.gptq_rel(),
            t.ffn_e2e.gain_pct(),
            t.cold_experts,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{
        q2_g32_scales_offset, q2_g32_total_bytes, q2_g64_scales_offset, q2_g64_total_bytes,
        quantize_matrix_q2_g32, quantize_matrix_q2_g64,
    };

    fn gen_normal(n: usize, seed: u64) -> Vec<f32> {
        let mut st = seed;
        let mut next_u01 = || -> f32 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (((st >> 40) as u32) as f32 + 1.0) / ((1u32 << 24) as f32 + 1.0)
        };
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let u1 = next_u01();
            let u2 = next_u01();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * std::f32::consts::PI * u2;
            out.push(r * th.cos());
            if out.len() < n {
                out.push(r * th.sin());
            }
        }
        out
    }

    #[test]
    fn kernels_match_scalar_reference() {
        let m = 19usize;
        let n = 37usize;
        let k = 29usize;
        let a = gen_normal(m * k, 0x1111_2222_3333_4444);
        let b = gen_normal(k * n, 0x5555_6666_7777_8888);
        let c_init = gen_normal(m * (n + 5), 0x9999_aaaa_bbbb_cccc);

        let mut c_fast = c_init.clone();
        let mut c_ref = c_init.clone();
        sgemm_sub_strided(&mut c_fast, n + 5, &a, k, &b, n, m, n, k);
        for i in 0..m {
            for j in 0..n {
                for p in 0..k {
                    c_ref[i * (n + 5) + j] -= a[i * k + p] * b[p * n + j];
                }
            }
        }
        for idx in 0..c_fast.len() {
            assert!(
                (c_fast[idx] - c_ref[idx]).abs() < 1e-4,
                "sgemm_sub mismatch at {idx}: {} vs {}",
                c_fast[idx],
                c_ref[idx]
            );
        }

        let b_nt = gen_normal(n * k, 0x1234_5678_9abc_def0);
        let mut d_fast = vec![0.0f32; m * n];
        let mut d_ref = vec![0.0f32; m * n];
        sgemm_nt(&mut d_fast, &a, &b_nt, m, n, k);
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for p in 0..k {
                    s += a[i * k + p] * b_nt[j * k + p];
                }
                d_ref[i * n + j] = s;
            }
        }
        for idx in 0..d_fast.len() {
            assert!(
                (d_fast[idx] - d_ref[idx]).abs() < 1e-4,
                "sgemm_nt mismatch at {idx}: {} vs {}",
                d_fast[idx],
                d_ref[idx]
            );
        }
    }

    #[test]
    fn hessian_and_reverse_cholesky_inverse_are_exact() {
        let n_rows = 300usize;
        let cols = 128usize;
        let x = gen_normal(n_rows * cols, 0xfeed_face_cafe_babe);
        let weights: Vec<f32> = (0..n_rows).map(|i| 0.25 + ((i % 7) as f32) * 0.1).collect();

        let h_fast = compute_hessian(&x, n_rows, cols, Some(&weights), 4);
        // Naive f64 reference
        let z: f64 = weights.iter().map(|&w| w as f64).sum();
        let mut h_ref = vec![0.0f64; cols * cols];
        for t in 0..n_rows {
            let wt = weights[t] as f64;
            for i in 0..cols {
                for j in 0..cols {
                    h_ref[i * cols + j] += wt * (x[t * cols + i] as f64) * (x[t * cols + j] as f64);
                }
            }
        }
        for v in &mut h_ref {
            *v /= z;
        }
        for i in 0..(cols * cols) {
            assert!(
                (h_fast[i] - h_ref[i]).abs() < 1e-5,
                "hessian mismatch at {i}: {} vs {}",
                h_fast[i],
                h_ref[i]
            );
        }

        // Verify H_damped * (U^T U) ≈ I
        let damp_ratio = 0.01f64;
        let u = compute_hinv_chol(&h_fast, cols, damp_ratio);
        let mean_diag: f64 = (0..cols).map(|i| h_fast[i * cols + i]).sum::<f64>() / cols as f64;
        let mut h_damped = h_fast.clone();
        for i in 0..cols {
            h_damped[i * cols + i] += damp_ratio * mean_diag;
        }
        // Compute P = U^T U and verify H_damped * P ≈ I
        let mut p = vec![0.0f64; cols * cols];
        for i in 0..cols {
            for j in 0..cols {
                let mut s = 0.0f64;
                for k in 0..=i.min(j) {
                    s += (u[k * cols + i] as f64) * (u[k * cols + j] as f64);
                }
                p[i * cols + j] = s;
            }
        }
        let mut max_err = 0.0f64;
        for i in 0..cols {
            for j in 0..cols {
                let mut s = 0.0f64;
                for k in 0..cols {
                    s += h_damped[i * cols + k] * p[k * cols + j];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                max_err = max_err.max((s - target).abs());
            }
        }
        assert!(max_err < 1e-4, "H_damped * U^T U max_err = {max_err}");
    }

    #[test]
    fn gptq_with_identity_hessian_matches_rtn_bytes() {
        for use_g64 in [false, true] {
            let rows = 32usize;
            let cols = 256usize;
            let w_orig = gen_normal(rows * cols, 0xabcd_ef01_2345_6789);
            let mut id_u = vec![0.0f32; cols * cols];
            for i in 0..cols {
                id_u[i * cols + i] = 1.0;
            }
            let (total, sc_off, rtn_bytes) = if use_g64 {
                (
                    q2_g64_total_bytes(rows, cols),
                    q2_g64_scales_offset(rows, cols),
                    quantize_matrix_q2_g64(&w_orig, rows, cols),
                )
            } else {
                (
                    q2_g32_total_bytes(rows, cols),
                    q2_g32_scales_offset(rows, cols),
                    quantize_matrix_q2_g32(&w_orig, rows, cols),
                )
            };

            let mut w_work = w_orig.clone();
            let mut gptq_bytes = vec![0xAAu8; total];
            let mut w_deq = vec![0.0f32; rows * cols];
            gptq_quantize_q2(
                &mut w_work,
                rows,
                cols,
                &id_u,
                use_g64,
                &mut gptq_bytes,
                sc_off,
                Some(&mut w_deq),
            );
            assert_eq!(
                gptq_bytes, rtn_bytes,
                "H=I GPTQ must match RTN byte-for-byte (use_g64={use_g64})"
            );

            // Also verify w_deq matches dequantize_row_q2_g{32,64} of gptq_bytes
            let n_groups = if use_g64 { cols / 64 } else { cols / 32 };
            let q_stride = cols / 4;
            let s_stride = n_groups * 2;
            let mut row_deq = vec![0.0f32; cols];
            for r in 0..rows {
                let qs = &gptq_bytes[r * q_stride..(r + 1) * q_stride];
                let sc = &gptq_bytes[sc_off + r * s_stride..sc_off + (r + 1) * s_stride];
                if use_g64 {
                    dequantize_row_q2_g64(qs, sc, &mut row_deq);
                } else {
                    dequantize_row_q2_g32(qs, sc, &mut row_deq);
                }
                assert_eq!(&w_deq[r * cols..(r + 1) * cols], &row_deq[..]);
            }
        }
    }

    #[test]
    fn gptq_beats_rtn_on_correlated_calibration_data() {
        for use_g64 in [false, true] {
            let rows = 64usize;
            let cols = 256usize;
            let n_tok = 512usize;
            let rank = 64usize;
            // Construct correlated activations X = Z * F + 0.1 * eps (realistic low-rank + noise spectrum)
            let z = gen_normal(n_tok * rank, 0x1010_2020_3030_4040);
            let f = gen_normal(rank * cols, 0x5050_6060_7070_8080);
            let eps = gen_normal(n_tok * cols, 0x9090_a0a0_b0b0_c0c0);
            let mut x = vec![0.0f32; n_tok * cols];
            for t in 0..n_tok {
                for c in 0..cols {
                    let mut s = 0.0f32;
                    for k in 0..rank {
                        s += z[t * rank + k] * f[k * cols + c];
                    }
                    x[t * cols + c] = s / (rank as f32).sqrt() + 0.1 * eps[t * cols + c];
                }
                fwht_inplace(&mut x[t * cols..(t + 1) * cols], 6);
            }

            let mut w_orig = gen_normal(rows * cols, 0xdead_beef_0123_4567);
            for r in 0..rows {
                fwht_inplace(&mut w_orig[r * cols..(r + 1) * cols], 6);
            }

            let h = compute_hessian(&x, n_tok, cols, None, 2);
            let u = compute_hinv_chol(&h, cols, GPTQ_DAMP_GATE_UP);

            let (total, sc_off) = if use_g64 {
                (q2_g64_total_bytes(rows, cols), q2_g64_scales_offset(rows, cols))
            } else {
                (q2_g32_total_bytes(rows, cols), q2_g32_scales_offset(rows, cols))
            };
            let mut w_work = w_orig.clone();
            let mut dst = vec![0u8; total];
            let mut w_gptq = vec![0.0f32; rows * cols];
            gptq_quantize_q2(
                &mut w_work,
                rows,
                cols,
                &u,
                use_g64,
                &mut dst,
                sc_off,
                Some(&mut w_gptq),
            );

            let mut w_rtn = vec![0.0f32; rows * cols];
            rtn_quantize_dequant_q2(&w_orig, rows, cols, use_g64, &mut w_rtn);

            // Evaluate ||(W - W_hat) X^T||_F^2
            let mut y_true = vec![0.0f32; n_tok * rows];
            let mut y_rtn = vec![0.0f32; n_tok * rows];
            let mut y_gptq = vec![0.0f32; n_tok * rows];
            sgemm_nt(&mut y_true, &x, &w_orig, n_tok, rows, cols);
            sgemm_nt(&mut y_rtn, &x, &w_rtn, n_tok, rows, cols);
            sgemm_nt(&mut y_gptq, &x, &w_gptq, n_tok, rows, cols);

            let mut acc = ErrorAccum::default();
            let ones = vec![1.0f32; n_tok];
            accum_weighted_output_error(&mut acc, &y_true, &y_rtn, &y_gptq, &ones, rows);
            assert!(
                acc.gptq_rel() < acc.rtn_rel() * 0.75,
                "expected substantial GPTQ gain (use_g64={use_g64}): rtn={:.5} gptq={:.5}",
                acc.rtn_rel(),
                acc.gptq_rel()
            );
        }
    }

    #[test]
    fn ledoit_wolf_shrinkage_adapts_to_spectrum_and_sample_size() {
        let cols = 64usize;
        let n_rows = 128usize;
        // 1. Isotropic Gaussian with modest n/d=2 -> strong shrinkage (alpha > 0.7)
        let x_iso = gen_normal(n_rows * cols, 0xaaaa_bbbb_cccc_dddd);
        let mut h_iso = compute_hessian(&x_iso, n_rows, cols, None, 1);
        let alpha_iso = ledoit_wolf_shrink_inplace(&mut h_iso, cols, &x_iso, n_rows, None);
        assert!(
            alpha_iso > 0.7,
            "expected strong shrinkage on finite isotropic sample, got alpha={alpha_iso}"
        );

        // 2. Strongly low-rank (rank 4) -> minimal shrinkage (alpha < 0.15)
        let rank = 4usize;
        let z = gen_normal(n_rows * rank, 0x1357_2468_aaaa_bbbb);
        let f = gen_normal(rank * cols, 0x2468_1357_cccc_dddd);
        let mut x_lr = vec![0.0f32; n_rows * cols];
        for t in 0..n_rows {
            for c in 0..cols {
                let mut s = 0.0f32;
                for k in 0..rank {
                    s += z[t * rank + k] * f[k * cols + c];
                }
                x_lr[t * cols + c] = s;
            }
        }
        let mut h_lr = compute_hessian(&x_lr, n_rows, cols, None, 1);
        let alpha_lr = ledoit_wolf_shrink_inplace(&mut h_lr, cols, &x_lr, n_rows, None);
        assert!(
            alpha_lr < 0.15,
            "expected minimal shrinkage on low-rank signal, got alpha={alpha_lr}"
        );
    }

    #[test]
    fn gptq_q3_g32_identity_matches_rtn_and_beats_rtn_on_correlated_data() {
        use crate::quant::{q3_g32_total_bytes, quantize_matrix_q3_g32};

        let rows = 64usize;
        let cols = 256usize;
        let w_orig = gen_normal(rows * cols, 0x3333_4444_5555_6666);

        // 1. Identity Hessian -> exact byte-for-byte match with RTN quantize_matrix_q3_g32
        let mut id_u = vec![0.0f32; cols * cols];
        for i in 0..cols {
            id_u[i * cols + i] = 1.0;
        }
        let hi1_off = q3_g32_hi1_offset(rows, cols);
        let sc_off = q3_g32_scales_offset(rows, cols);
        let total = q3_g32_total_bytes(rows, cols);
        let rtn_bytes = quantize_matrix_q3_g32(&w_orig, rows, cols);

        let mut w_work = w_orig.clone();
        let mut gptq_bytes = vec![0x55u8; total];
        let mut w_deq = vec![0.0f32; rows * cols];
        gptq_quantize_q3_g32(
            &mut w_work,
            rows,
            cols,
            &id_u,
            &mut gptq_bytes,
            hi1_off,
            sc_off,
            Some(&mut w_deq),
        );
        assert_eq!(
            gptq_bytes, rtn_bytes,
            "H=I Q3_G32 GPTQ must match quantize_matrix_q3_g32 byte-for-byte"
        );
        let mut row_deq = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_row_q3_g32_bytes(
                &gptq_bytes[r * (cols / 4)..(r + 1) * (cols / 4)],
                &gptq_bytes[hi1_off + r * (cols / 8)..hi1_off + (r + 1) * (cols / 8)],
                &gptq_bytes[sc_off + r * (cols / 32) * 2..sc_off + (r + 1) * (cols / 32) * 2],
                &mut row_deq,
            );
            assert_eq!(&w_deq[r * cols..(r + 1) * cols], &row_deq[..]);
        }

        // 2. Correlated activations -> Q3_G32 GPTQ strictly beats RTN error
        let n_tok = 512usize;
        let rank = 64usize;
        let z = gen_normal(n_tok * rank, 0x7777_8888_9999_aaaa);
        let f = gen_normal(rank * cols, 0xbbbb_cccc_dddd_eeee);
        let eps = gen_normal(n_tok * cols, 0x1122_3344_5566_7788);
        let mut x = vec![0.0f32; n_tok * cols];
        for t in 0..n_tok {
            for c in 0..cols {
                let mut s = 0.0f32;
                for k in 0..rank {
                    s += z[t * rank + k] * f[k * cols + c];
                }
                x[t * cols + c] = s / (rank as f32).sqrt() + 0.1 * eps[t * cols + c];
            }
            fwht_inplace(&mut x[t * cols..(t + 1) * cols], 6);
        }
        let mut w_rot = w_orig.clone();
        for r in 0..rows {
            fwht_inplace(&mut w_rot[r * cols..(r + 1) * cols], 6);
        }

        let h = compute_hessian(&x, n_tok, cols, None, 2);
        let u = compute_hinv_chol(&h, cols, GPTQ_DAMP_Q3_GATE_UP);
        let mut w_work2 = w_rot.clone();
        let mut dst2 = vec![0u8; total];
        let mut w_gptq = vec![0.0f32; rows * cols];
        gptq_quantize_q3_g32(
            &mut w_work2,
            rows,
            cols,
            &u,
            &mut dst2,
            hi1_off,
            sc_off,
            Some(&mut w_gptq),
        );
        let mut w_rtn = vec![0.0f32; rows * cols];
        rtn_quantize_dequant_fmt(&w_rot, rows, cols, ExpertDType::Q3G32, &mut w_rtn);

        let mut y_true = vec![0.0f32; n_tok * rows];
        let mut y_rtn = vec![0.0f32; n_tok * rows];
        let mut y_gptq = vec![0.0f32; n_tok * rows];
        sgemm_nt(&mut y_true, &x, &w_rot, n_tok, rows, cols);
        sgemm_nt(&mut y_rtn, &x, &w_rtn, n_tok, rows, cols);
        sgemm_nt(&mut y_gptq, &x, &w_gptq, n_tok, rows, cols);

        let mut acc = ErrorAccum::default();
        let ones = vec![1.0f32; n_tok];
        accum_weighted_output_error(&mut acc, &y_true, &y_rtn, &y_gptq, &ones, rows);
        assert!(
            acc.gptq_rel() < acc.rtn_rel() * 0.70,
            "expected substantial Q3_G32 GPTQ gain: rtn={:.5} gptq={:.5}",
            acc.rtn_rel(),
            acc.gptq_rel()
        );
    }

    #[test]
    fn mixed_allocator_respects_budget_pins_shrinkage_and_layer_norm() {
        let hs = 2048usize;
        let inter = 512usize;
        let num_layers = 2usize;
        let num_experts = 10usize;

        // Layer 0 has 100x lower raw signal than Layer 1, except (L0, E0) has huge S_max (super expert).
        let mut sens = Vec::new();
        for l in 0..num_layers {
            let scale = if l == 0 { 1.0 } else { 100.0 };
            for e in 0..num_experts {
                let mult = (e + 1) as f64;
                let sig = scale * mult * 10.0;
                let err_q2 = scale * mult * 4.0;
                let err_q3 = scale * mult * 1.0;
                let s_max = if l == 0 && e == 0 {
                    999.0f32 // low sensitivity, huge super expert
                } else if l == 0 && e == 1 {
                    500.0f32
                } else {
                    1.0f32
                };
                sens.push(ExpertSensitivity {
                    layer: l,
                    expert: e,
                    n_fit: 100,
                    sig,
                    err_q2g64: err_q2,
                    err_q3g32: err_q3,
                    s_max,
                });
            }
        }

        // 1. At budget=1.00 (for hs=2048, inter=512: Q2G64=0.90x, Q3G32=1.40x -> 20% = 4 experts get Q3)
        // Pin top 2 super experts -> (L0, E0) and (L0, E1) MUST be Q3_G32 regardless of low raw error;
        // remaining 2 Q3 slots must go to highest raw error experts: (L1, E9) and (L1, E8).
        let plan_raw = allocate_mixed_experts(
            &sens,
            num_layers,
            num_experts,
            hs,
            inter,
            MixedAllocConfig {
                budget: 1.00,
                alpha: 0.5,
                layer_normalized: false,
                per_layer: false,
                pin_super: 2,
                pin_edge_layers: 0,
            },
        )
        .unwrap();
        assert!(plan_raw.total_expert_bytes <= plan_raw.budget_bytes);
        assert_eq!(plan_raw.total_q3, 4);
        assert_eq!(plan_raw.total_q2g64, 16);
        assert_eq!(plan_raw.pinned_super.len(), 2);
        assert_eq!(plan_raw.dtypes[0][0], ExpertDType::Q3G32);
        assert_eq!(plan_raw.dtypes[0][1], ExpertDType::Q3G32);
        assert_eq!(plan_raw.dtypes[1][9], ExpertDType::Q3G32);
        assert_eq!(plan_raw.dtypes[1][8], ExpertDType::Q3G32);

        // 2. Layer-normalized objective with pin_super=0 -> both layers get equal Q3 counts (2 each)
        let plan_ln = allocate_mixed_experts(
            &sens,
            num_layers,
            num_experts,
            hs,
            inter,
            MixedAllocConfig {
                budget: 1.00,
                alpha: 0.5,
                layer_normalized: true,
                per_layer: false,
                pin_super: 0,
                pin_edge_layers: 0,
            },
        )
        .unwrap();
        assert!(plan_ln.total_expert_bytes <= plan_ln.budget_bytes);
        assert_eq!(plan_ln.layers[0].q3_count, 2);
        assert_eq!(plan_ln.layers[1].q3_count, 2);
        assert_eq!(plan_ln.dtypes[0][9], ExpertDType::Q3G32);
        assert_eq!(plan_ln.dtypes[1][9], ExpertDType::Q3G32);

        // 3. Infeasible budget (< 0.90x all-Q2_G64) is rejected
        assert!(allocate_mixed_experts(
            &sens,
            num_layers,
            num_experts,
            hs,
            inter,
            MixedAllocConfig {
                budget: 0.50,
                alpha: 0.5,
                layer_normalized: false,
                per_layer: false,
                pin_super: 0,
                pin_edge_layers: 0,
            },
        )
        .is_err());

        // 4. Tight budget near all-Q2_G64 floor: pin_super must never exceed budget_bytes.
        // For hs=2048, inter=512: each Q2->Q3 upgrade adds 0.50/20 = 0.025x of all-Q2G32 budget.
        // At budget=0.93x (floor 0.90x), only 1 expert upgrade fits even if pin_super=5.
        let plan_tight = allocate_mixed_experts(
            &sens,
            num_layers,
            num_experts,
            hs,
            inter,
            MixedAllocConfig {
                budget: 0.93,
                alpha: 0.5,
                layer_normalized: false,
                per_layer: false,
                pin_super: 5,
                pin_edge_layers: 0,
            },
        )
        .unwrap();
        assert!(
            plan_tight.total_expert_bytes <= plan_tight.budget_bytes,
            "pinned super experts exceeded budget: {} > {}",
            plan_tight.total_expert_bytes,
            plan_tight.budget_bytes
        );
        assert_eq!(plan_tight.total_q3, 1);
        assert_eq!(plan_tight.pinned_super.len(), 1);
        assert_eq!(plan_tight.dtypes[0][0], ExpertDType::Q3G32);

        // At exact all-Q2_G64 floor (0.90x), 0 upgrades fit so pin_super pins 0 experts.
        let plan_floor = allocate_mixed_experts(
            &sens,
            num_layers,
            num_experts,
            hs,
            inter,
            MixedAllocConfig {
                budget: 0.90,
                alpha: 0.5,
                layer_normalized: false,
                per_layer: false,
                pin_super: 5,
                pin_edge_layers: 0,
            },
        )
        .unwrap();
        assert!(plan_floor.total_expert_bytes <= plan_floor.budget_bytes);
        assert_eq!(plan_floor.total_q3, 0);
        assert_eq!(plan_floor.pinned_super.len(), 0);
    }

    #[test]
    fn mixed_allocator_first_moe_layer_high_budgets_and_pin_edge_layers() {
        let hs = 2048usize;
        let inter = 512usize;
        let first_moe_layer = 1usize;
        let num_layers = 4usize; // layer 0 dense, layers 1..4 MoE (3 MoE layers)
        let num_experts = 10usize;

        // Middle MoE layer (layer 2) has 50x higher error than edge MoE layers (1 and 3);
        // include one cold expert (n_fit=0, zero error) to verify all-Q3 upgrades cold experts too.
        let mut sens = Vec::new();
        for l in first_moe_layer..num_layers {
            let scale = if l == 2 { 50.0 } else { 1.0 };
            for e in 0..num_experts {
                let is_cold = l == 1 && e == 0;
                sens.push(ExpertSensitivity {
                    layer: l,
                    expert: e,
                    n_fit: if is_cold { 0 } else { 64 },
                    sig: if is_cold { 0.0 } else { scale * (e + 1) as f64 * 10.0 },
                    err_q2g64: if is_cold { 0.0 } else { scale * (e + 1) as f64 * 4.0 },
                    err_q3g32: if is_cold { 0.0 } else { scale * (e + 1) as f64 * 1.0 },
                    s_max: if is_cold { 0.0 } else { 1.0 },
                });
            }
        }

        // Budgets > 1.0 up to all-Q3 (1.40x): 1.15 -> 50% Q3 (15/30), 1.30 -> 80% Q3 (24/30), 1.40 -> 100% Q3 (30/30)
        for (budget, exp_q3) in [(1.00, 6usize), (1.15, 15), (1.30, 24), (1.40, 30)] {
            let plan = allocate_mixed_experts_from_layer(
                &sens,
                first_moe_layer,
                num_layers,
                num_experts,
                hs,
                inter,
                MixedAllocConfig {
                    budget,
                    alpha: 0.0,
                    layer_normalized: false,
                    per_layer: false,
                    pin_super: 0,
                    pin_edge_layers: 0,
                },
            )
            .unwrap();
            assert_eq!(plan.first_moe_layer, 1);
            assert!(plan.dtypes[0].is_empty());
            assert_eq!(plan.layers.len(), 3);
            assert_eq!(plan.layers.iter().map(|s| s.layer).collect::<Vec<_>>(), vec![1, 2, 3]);
            assert!(plan.layer_summary(0).is_none());
            assert_eq!(plan.layer_summary(2).unwrap().layer, 2);
            assert_eq!(plan.total_q3, exp_q3, "budget={budget}");
            assert_eq!(plan.total_q2g64, 30 - exp_q3, "budget={budget}");
            assert!(plan.total_expert_bytes <= plan.budget_bytes);
        }

        // Optional pin_edge_layers=1 pins layers 1 and 3 (20 experts) when budget fits (1.30 -> 24 Q3 total)
        let plan_edge = allocate_mixed_experts_from_layer(
            &sens,
            first_moe_layer,
            num_layers,
            num_experts,
            hs,
            inter,
            MixedAllocConfig {
                budget: 1.30,
                alpha: 0.5,
                layer_normalized: false,
                per_layer: false,
                pin_super: 0,
                pin_edge_layers: 1,
            },
        )
        .unwrap();
        assert_eq!(plan_edge.layer_summary(1).unwrap().q3_count, 10);
        assert_eq!(plan_edge.layer_summary(3).unwrap().q3_count, 10);
        assert_eq!(plan_edge.layer_summary(2).unwrap().q3_count, 4);
        assert_eq!(plan_edge.total_q3, 24);
    }

    #[test]
    fn trunk_hess_triu_f64_roundtrip_and_fwht_rotation_exact() {
        let cols = 128usize;
        let n_tok = 96usize;
        let mut state = 0x51a7_9921_f00d_beefu64;
        let mut next_f64 = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f64) / ((1u64 << 31) as f64);
            u * 2.0 - 1.0
        };

        // Synthetic activations with an outlier channel to stress symmetry and rotation.
        let mut x = vec![0.0f64; n_tok * cols];
        for t in 0..n_tok {
            for c in 0..cols {
                let scale = if c == 7 || c == 73 { 18.0 } else { 1.0 };
                x[t * cols + c] = next_f64() * scale;
            }
        }
        let mut h = vec![0.0f64; cols * cols];
        for t in 0..n_tok {
            let row = &x[t * cols..(t + 1) * cols];
            for i in 0..cols {
                for j in 0..cols {
                    h[i * cols + j] += row[i] * row[j];
                }
            }
        }
        for v in &mut h {
            *v /= n_tok as f64;
        }

        // 1. triu_f64_le write/read round-trip is bit-exact.
        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_triu_f64_test_{}.triu.f64",
            std::process::id()
        ));
        write_triu_f64_hessian(&tmp_path, &h, cols).unwrap();
        let h_loaded = load_triu_f64_hessian(&tmp_path, cols).unwrap();
        let _ = std::fs::remove_file(&tmp_path);
        for i in 0..cols * cols {
            assert_eq!(h_loaded[i].to_bits(), h[i].to_bits());
        }

        // 2. rotate_hessian_fwht_f64(H, 6) == (1/N) (X R)^T (X R) to machine precision.
        let mut h_rot = h_loaded;
        rotate_hessian_fwht_f64(&mut h_rot, cols, 6).unwrap();

        let mut x_rot = x.clone();
        for t in 0..n_tok {
            fwht_inplace_f64(&mut x_rot[t * cols..(t + 1) * cols], 6);
        }
        let mut h_ref = vec![0.0f64; cols * cols];
        for t in 0..n_tok {
            let row = &x_rot[t * cols..(t + 1) * cols];
            for i in 0..cols {
                for j in 0..cols {
                    h_ref[i * cols + j] += row[i] * row[j];
                }
            }
        }
        for v in &mut h_ref {
            *v /= n_tok as f64;
        }
        let max_diff = h_rot
            .iter()
            .zip(h_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-11,
            "rotate_hessian_fwht_f64 max_diff={max_diff:e} exceeds 1e-11"
        );
    }

    #[test]
    fn compute_hinv_chol_parallel_matches_scalar() {
        let cols = 320usize; // >= 256 so parallel path runs
        let mut state = 0x7712_4455_8899_aabb_u64;
        let mut next_f64 = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as f64) / ((1u64 << 31) as f64) - 0.5
        };
        let n_tok = 400usize;
        let mut x = vec![0.0f64; n_tok * cols];
        for v in &mut x {
            *v = next_f64();
        }
        let mut h = vec![0.0f64; cols * cols];
        for t in 0..n_tok {
            let row = &x[t * cols..(t + 1) * cols];
            for i in 0..cols {
                let ri = row[i];
                for j in i..cols {
                    h[i * cols + j] += ri * row[j];
                }
            }
        }
        for i in 0..cols {
            h[i * cols + i] /= n_tok as f64;
            for j in (i + 1)..cols {
                let v = h[i * cols + j] / (n_tok as f64);
                h[i * cols + j] = v;
                h[j * cols + i] = v;
            }
        }

        let u_scalar = compute_hinv_chol(&h, cols, GPTQ_DAMP_Q4_TRUNK);
        let u_par = compute_hinv_chol_parallel(&h, cols, GPTQ_DAMP_Q4_TRUNK, 4);
        assert_eq!(u_scalar.len(), u_par.len());
        let max_diff = u_scalar
            .iter()
            .zip(u_par.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "compute_hinv_chol_parallel vs scalar max_diff={max_diff:e}"
        );
    }

    #[test]
    fn gptq_q4_g32_mse_identity_matches_rtn_and_reduces_weighted_mse() {
        use crate::quant::{
            dequantize_row_q4_g32, q4_g32_scales_offset, q4_g32_total_bytes,
            quantize_row_q4_g32_mse,
        };
        let rows = 96usize;
        let cols = 256usize;
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next_f32 = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((state >> 33) as f32) / ((1u64 << 31) as f32)) - 0.5
        };

        let mut w_orig = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                // Include an all-zero group on row 0, group 0 to test zero-group parity (0x88)
                w_orig[r * cols + c] = if r == 0 && c < 32 { 0.0 } else { next_f32() * 0.4 };
            }
        }

        // 1. Identity Hinv -> bit-identical to quantize_row_q4_g32_mse
        let mut id = vec![0.0f32; cols * cols];
        for i in 0..cols {
            id[i * cols + i] = 1.0;
        }
        let sc_off = q4_g32_scales_offset(rows, cols);
        let tot = q4_g32_total_bytes(rows, cols);
        let mut dst_gptq = vec![0u8; tot];
        let mut w_work = w_orig.clone();
        gptq_quantize_q4_g32_mse(&mut w_work, rows, cols, &id, &mut dst_gptq, sc_off, None);

        let mut dst_par = vec![0u8; tot];
        let mut w_work_par = w_orig.clone();
        gptq_quantize_q4_g32_mse_parallel(
            &mut w_work_par,
            rows,
            cols,
            &id,
            &mut dst_par,
            sc_off,
            4,
        );
        assert_eq!(dst_gptq, dst_par, "parallel Q4 GPTQ must be bit-identical");

        let mut dst_rtn = vec![0u8; tot];
        let q_stride = cols / 2;
        let n_groups = cols / 32;
        let s_stride = n_groups * 2;
        {
            let (qs_p, sc_p) = dst_rtn.split_at_mut(sc_off);
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                quantize_row_q4_g32_mse(
                    &w_orig[r * cols..(r + 1) * cols],
                    &mut qs_p[r * q_stride..(r + 1) * q_stride],
                    &mut sc_tmp,
                );
                for (g, &h) in sc_tmp.iter().enumerate() {
                    sc_p[r * s_stride + g * 2..r * s_stride + g * 2 + 2]
                        .copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        assert_eq!(dst_gptq, dst_rtn, "Q4 GPTQ with U=I must match RTN bit-for-bit");

        // 2. Correlated activations -> GPTQ strictly beats RTN on activation-weighted output MSE
        let n_tok = 512usize;
        let mut x = vec![0.0f32; n_tok * cols];
        for t in 0..n_tok {
            let z0 = next_f32() * 6.0;
            let z1 = next_f32() * 4.0;
            for c in 0..cols {
                let corr = if c % 4 == 0 { z0 } else if c % 4 == 1 { z1 } else { 0.0 };
                x[t * cols + c] = corr + next_f32() * 0.5;
            }
        }
        let mut h = vec![0.0f64; cols * cols];
        for t in 0..n_tok {
            let xt = &x[t * cols..(t + 1) * cols];
            for i in 0..cols {
                let xi = xt[i] as f64;
                for j in i..cols {
                    h[i * cols + j] += xi * (xt[j] as f64);
                }
            }
        }
        for i in 0..cols {
            h[i * cols + i] /= n_tok as f64;
            for j in (i + 1)..cols {
                let v = h[i * cols + j] / (n_tok as f64);
                h[i * cols + j] = v;
                h[j * cols + i] = v;
            }
        }
        let u = compute_hinv_chol(&h, cols, GPTQ_DAMP_Q4_TRUNK);
        let mut w_g = w_orig.clone();
        let mut w_deq_g = vec![0.0f32; rows * cols];
        gptq_quantize_q4_g32_mse(
            &mut w_g,
            rows,
            cols,
            &u,
            &mut dst_gptq,
            sc_off,
            Some(&mut w_deq_g),
        );

        // Verify w_deq_g matches dequantizing dst_gptq
        let (qs_p, sc_p) = dst_gptq.split_at(sc_off);
        let mut row_deq = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_row_q4_g32(
                &qs_p[r * q_stride..(r + 1) * q_stride],
                &sc_p[r * s_stride..(r + 1) * s_stride],
                &mut row_deq,
            );
            for c in 0..cols {
                assert_eq!(row_deq[c].to_bits(), w_deq_g[r * cols + c].to_bits());
            }
        }

        // Compute RTN dequantized matrix and compare weighted MSE: tr((W-Ŵ) H (W-Ŵ)^T)
        let (qs_r, sc_r) = dst_rtn.split_at(sc_off);
        let mut mse_rtn = 0.0f64;
        let mut mse_gptq = 0.0f64;
        for r in 0..rows {
            dequantize_row_q4_g32(
                &qs_r[r * q_stride..(r + 1) * q_stride],
                &sc_r[r * s_stride..(r + 1) * s_stride],
                &mut row_deq,
            );
            for t in 0..n_tok {
                let xt = &x[t * cols..(t + 1) * cols];
                let mut er = 0.0f64;
                let mut eg = 0.0f64;
                for c in 0..cols {
                    let xv = xt[c] as f64;
                    let wv = w_orig[r * cols + c] as f64;
                    er += (wv - row_deq[c] as f64) * xv;
                    eg += (wv - w_deq_g[r * cols + c] as f64) * xv;
                }
                mse_rtn += er * er;
                mse_gptq += eg * eg;
            }
        }
        assert!(
            mse_gptq < mse_rtn * 0.75,
            "expected Q4 GPTQ ({mse_gptq:.3e}) << RTN ({mse_rtn:.3e})"
        );
    }

    #[test]
    fn trunk_hess_factorization_rejects_bad_and_reports_escalated_damping() {
        let cols = 64usize;
        let dir = std::env::temp_dir().join(format!(
            "aegon_trunk_hess_err_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("meta.txt"),
            "version=1\nformat=triu_f64_le\nmodel=test\ntokens=100\ndocs=1\nlayers=1\nfirst_moe_layer=1\nhidden=64\nattn_o_cols=64\ndense_inter=64\nshared_inter=0\n",
        )
        .unwrap();
        let th = TrunkHessDir::open(&dir).unwrap();

        // 1. All-zero Hessian -> error naming file
        let p_zero = dir.join("zero.triu.f64");
        write_triu_f64_hessian(&p_zero, &vec![0.0f64; cols * cols], cols).unwrap();
        let err_zero = th
            .load_hinv_chol(&p_zero, cols, 6, GPTQ_DAMP_Q4_TRUNK, 2)
            .unwrap_err();
        assert!(
            err_zero.contains("zero.triu.f64"),
            "error must name Hessian file: {err_zero}"
        );

        // 2. Non-finite (NaN) entry -> error naming file
        let p_nan = dir.join("nan.triu.f64");
        let mut h_nan = vec![0.0f64; cols * cols];
        for i in 0..cols {
            h_nan[i * cols + i] = 1.0;
        }
        h_nan[3 * cols + 5] = f64::NAN;
        h_nan[5 * cols + 3] = f64::NAN;
        write_triu_f64_hessian(&p_nan, &h_nan, cols).unwrap();
        let err_nan = th
            .load_hinv_chol(&p_nan, cols, 0, GPTQ_DAMP_Q4_TRUNK, 2)
            .unwrap_err();
        assert!(
            err_nan.contains("nan.triu.f64"),
            "error must name Hessian file: {err_nan}"
        );

        // 3. Unfactorizable indefinite Hessian (fails all damping levels up to 1000x) -> error naming file
        let p_fail = dir.join("indef_fail.triu.f64");
        let mut h_fail = vec![0.0f64; cols * cols];
        for i in 0..cols {
            h_fail[i * cols + i] = 1.0;
        }
        h_fail[0 * cols + 1] = 1000.0;
        h_fail[1 * cols + 0] = 1000.0;
        write_triu_f64_hessian(&p_fail, &h_fail, cols).unwrap();
        let err_fail = th
            .load_hinv_chol(&p_fail, cols, 0, GPTQ_DAMP_Q4_TRUNK, 2)
            .unwrap_err();
        assert!(
            err_fail.contains("indef_fail.triu.f64"),
            "error must name Hessian file: {err_fail}"
        );

        // 4. Mildly indefinite Hessian (min eigenvalue = -0.02, fails 1x damp=0.01, passes 5x damp=0.05)
        let p_esc = dir.join("escalated.triu.f64");
        let mut h_esc = vec![0.0f64; cols * cols];
        for i in 0..cols {
            h_esc[i * cols + i] = 1.0;
        }
        h_esc[0 * cols + 1] = 1.02;
        h_esc[1 * cols + 0] = 1.02;
        write_triu_f64_hessian(&p_esc, &h_esc, cols).unwrap();
        let (u_esc, mult) = th
            .load_hinv_chol_with_mult(&p_esc, cols, 0, GPTQ_DAMP_Q4_TRUNK, 2)
            .unwrap();
        assert_eq!(u_esc.len(), cols * cols);
        assert!(mult > 1.0, "expected escalated damping mult > 1.0, got {mult}");
        // Also exercise the warning-printing load_hinv_chol path
        let u_esc2 = th
            .load_hinv_chol(&p_esc, cols, 0, GPTQ_DAMP_Q4_TRUNK, 2)
            .unwrap();
        assert_eq!(u_esc, u_esc2);

        // 5. Expert path compute_hinv_chol still falls back to identity unchanged
        let u_id = compute_hinv_chol(&vec![0.0f64; cols * cols], cols, GPTQ_DAMP_GATE_UP);
        for i in 0..cols {
            for j in 0..cols {
                assert_eq!(u_id[i * cols + j], if i == j { 1.0 } else { 0.0 });
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mixed_allocator_per_layer_equal_counts_remainder_ties_and_conflicts() {
        let hs = 2048usize;
        let inter = 512usize;
        let first_moe_layer = 1usize;
        let num_layers = 4usize; // L0 dense, L1..L3 MoE (3 MoE layers)
        let num_experts = 10usize;

        // Layer 3 has 1000x higher sensitivity than layer 1 (raw mode would starve L1),
        // and inside each layer experts 4 and 5 share an exact sensitivity tie.
        let mut sens = Vec::new();
        for l in first_moe_layer..num_layers {
            let l_scale = match l {
                1 => 1.0,
                2 => 50.0,
                _ => 1000.0,
            };
            for e in 0..num_experts {
                let rank_val = match e {
                    4 | 5 => 50.0, // exact tie -> expert 4 must win over expert 5
                    9 => 100.0,
                    8 => 90.0,
                    7 => 80.0,
                    _ => (e + 1) as f64,
                };
                sens.push(ExpertSensitivity {
                    layer: l,
                    expert: e,
                    n_fit: 64,
                    sig: l_scale * 100.0,
                    err_q2g64: l_scale * rank_val * 2.0,
                    err_q3g32: l_scale * rank_val,
                    s_max: if l == 3 && e == 0 { 99.0 } else { 1.0 },
                });
            }
        }

        // 1. Exact equal counts (30 experts, budget=1.10x -> 12 Q3 total => 4 per layer, rem=0)
        //    Within each layer top-4 are: e=9 (100), e=8 (90), e=7 (80), and tie e=4 before e=5 (50).
        let cfg_eq = MixedAllocConfig {
            budget: 1.10,
            alpha: 0.5,
            layer_normalized: false,
            per_layer: true,
            pin_super: 0,
            pin_edge_layers: 0,
        };
        let p_eq = allocate_mixed_experts_from_layer(
            &sens,
            first_moe_layer,
            num_layers,
            num_experts,
            hs,
            inter,
            cfg_eq,
        )
        .unwrap();
        assert!(p_eq.total_expert_bytes <= p_eq.budget_bytes);
        assert_eq!(p_eq.total_q3, 12);
        for l in first_moe_layer..num_layers {
            assert_eq!(p_eq.layer_summary(l).unwrap().q3_count, 4);
            assert_eq!(p_eq.dtypes[l][9], ExpertDType::Q3G32);
            assert_eq!(p_eq.dtypes[l][8], ExpertDType::Q3G32);
            assert_eq!(p_eq.dtypes[l][7], ExpertDType::Q3G32);
            assert_eq!(p_eq.dtypes[l][4], ExpertDType::Q3G32, "tie must pick lower expert id 4");
            assert_eq!(p_eq.dtypes[l][5], ExpertDType::Q2G64, "tie loser 5 must stay Q2_G64");
        }

        // Determinism check: reversed input order gives bit-identical allocation
        let mut sens_rev = sens.clone();
        sens_rev.reverse();
        let p_eq_rev = allocate_mixed_experts_from_layer(
            &sens_rev,
            first_moe_layer,
            num_layers,
            num_experts,
            hs,
            inter,
            cfg_eq,
        )
        .unwrap();
        assert_eq!(p_eq.dtypes, p_eq_rev.dtypes);
        assert_eq!(p_eq.total_expert_bytes, p_eq_rev.total_expert_bytes);

        // 2. Remainder rule: 30 experts, each Q3 upgrade adds 0.5/30 = 1/60x.
        //    budget = 0.90 + 11/60 = 1.08334 -> 11 Q3 total across 3 MoE layers = 3 base + rem 2
        //    => L1 gets 4, L2 gets 4, L3 gets 3 (remainder handed out from first_moe_layer).
        let p_rem = allocate_mixed_experts_from_layer(
            &sens,
            first_moe_layer,
            num_layers,
            num_experts,
            hs,
            inter,
            MixedAllocConfig {
                budget: 0.90 + 11.0 / 60.0 + 1e-6,
                alpha: 0.5,
                layer_normalized: false,
                per_layer: true,
                pin_super: 0,
                pin_edge_layers: 0,
            },
        )
        .unwrap();
        assert!(p_rem.total_expert_bytes <= p_rem.budget_bytes);
        assert_eq!(p_rem.total_q3, 11);
        assert_eq!(p_rem.layer_summary(1).unwrap().q3_count, 4);
        assert_eq!(p_rem.layer_summary(2).unwrap().q3_count, 4);
        assert_eq!(p_rem.layer_summary(3).unwrap().q3_count, 3);

        // 3. MiniCPM5-15B shape (27 MoE layers × 160 experts, budget=1.215):
        //    2,721 Q3 total => L01..L21 get 101 Q3, L22..L27 get 100 Q3, total <= budget.
        let mut sens_15b = Vec::with_capacity(27 * 160);
        for l in 1..28usize {
            for e in 0..160usize {
                sens_15b.push(ExpertSensitivity {
                    layer: l,
                    expert: e,
                    n_fit: 32,
                    sig: (l as f64) * 10.0,
                    err_q2g64: (l as f64) * ((e + 1) as f64) * 2.0,
                    err_q3g32: (l as f64) * ((e + 1) as f64),
                    s_max: if l == 27 && e < 20 { 50.0 } else { 1.0 },
                });
            }
        }
        let p_15b = allocate_mixed_experts_from_layer(
            &sens_15b,
            1,
            28,
            160,
            2048,
            512,
            MixedAllocConfig {
                budget: 1.215,
                alpha: 0.5,
                layer_normalized: false,
                per_layer: true,
                pin_super: 20,
                pin_edge_layers: 0,
            },
        )
        .unwrap();
        assert!(p_15b.total_expert_bytes <= p_15b.budget_bytes);
        assert_eq!(p_15b.total_q3, 2721);
        for l in 1..=21 {
            assert_eq!(p_15b.layer_summary(l).unwrap().q3_count, 101, "layer {l}");
        }
        for l in 22..=27 {
            assert_eq!(p_15b.layer_summary(l).unwrap().q3_count, 100, "layer {l}");
        }
        // Even at tight budget (0.90x floor -> 0 Q3), pin_super never exceeds budget or layer quota
        let p_floor = allocate_mixed_experts_from_layer(
            &sens_15b,
            1,
            28,
            160,
            2048,
            512,
            MixedAllocConfig {
                budget: 0.90,
                alpha: 0.5,
                layer_normalized: false,
                per_layer: true,
                pin_super: 20,
                pin_edge_layers: 0,
            },
        )
        .unwrap();
        assert!(p_floor.total_expert_bytes <= p_floor.budget_bytes);
        assert_eq!(p_floor.total_q3, 0);

        // 4. Flag conflict errors: per_layer + layer_normalized, and per_layer + pin_edge_layers > 0
        assert!(allocate_mixed_experts_from_layer(
            &sens,
            first_moe_layer,
            num_layers,
            num_experts,
            hs,
            inter,
            MixedAllocConfig {
                budget: 1.10,
                alpha: 0.5,
                layer_normalized: true,
                per_layer: true,
                pin_super: 0,
                pin_edge_layers: 0,
            },
        )
        .is_err());
        assert!(allocate_mixed_experts_from_layer(
            &sens,
            first_moe_layer,
            num_layers,
            num_experts,
            hs,
            inter,
            MixedAllocConfig {
                budget: 1.10,
                alpha: 0.5,
                layer_normalized: false,
                per_layer: true,
                pin_super: 0,
                pin_edge_layers: 1,
            },
        )
        .is_err());
    }
}
