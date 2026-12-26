use super::*;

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

#[derive(Debug, Clone)]
pub struct CalibSplit {
    pub fit_tokens: usize,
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
        let docs = docs.unwrap_or(if doc_lens.is_empty() { 1 } else { doc_lens.len() });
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

pub struct CalibLayer {
    pub tokens: usize,
    pub hidden: usize,
    pub topk: usize,
    pub x_rot: Vec<f32>,
    pub eids: Vec<u8>,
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
