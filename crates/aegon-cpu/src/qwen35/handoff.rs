use super::*;

impl KvStateHandoff for Qwen35CpuSession {
    fn handoff_arch(&self) -> &'static str {
        "qwen35"
    }

    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let kv_dim = n_kv * hd;
        let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let sc_conv_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let pos = self.pos;

        out.arch.clear();
        out.arch.push_str("qwen35");
        out.pos = pos;
        out.rope_delta = self.rope_delta;
        out.layers.clear();
        out.layers.reserve(cfg.num_hidden_layers);

        for (l, st) in self.states.iter().enumerate() {
            match st {
                LayerState::FullAttn(kv) => {
                    let is_sliding = cfg.layer_kind(l) == DenseLayerKind::SlidingAttn;
                    let cap = if is_sliding { sw } else { self.max_ctx };
                    let mut layer = KvLayerF16::new(n_kv, hd, cap, is_sliding);
                    for p in layer.live_range(pos) {
                        let sbase = p * kv_dim;
                        let slot = layer.slot(p);
                        for h in 0..n_kv {
                            let dbase = layer.offset(h, slot);
                            let ks = &kv.k[sbase + h * hd..sbase + (h + 1) * hd];
                            let vs = &kv.v[sbase + h * hd..sbase + (h + 1) * hd];
                            for d in 0..hd {
                                layer.k[dbase + d] = f32_to_f16_fast(ks[d]);
                                layer.v[dbase + d] = f32_to_f16_fast(vs[d]);
                            }
                        }
                    }
                    out.layers.push(HandoffLayerState::Kv(layer));
                }
                LayerState::DeltaNet(dn) => {
                    debug_assert_eq!(dn.conv_hist.len(), conv_len);
                    debug_assert_eq!(dn.s_mat.len(), s_len);
                    out.layers.push(HandoffLayerState::Recurrent(RecurrentLayerState {
                        conv: dn.conv_hist.clone(),
                        s: dn.s_mat.clone(),
                    }));
                }
                LayerState::ShortConv(sc) => {
                    debug_assert_eq!(sc.hist.len(), sc_conv_len);
                    out.layers.push(HandoffLayerState::Recurrent(RecurrentLayerState {
                        conv: sc.hist.clone(),
                        s: Vec::new(),
                    }));
                }
            }
        }

        if self.logits_valid {
            out.logits.resize(self.logits.len(), 0.0);
            out.logits.copy_from_slice(&self.logits);
        } else {
            out.logits.clear();
        }
        Ok(())
    }

    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        let cfg = &self.model.cfg;
        if st.arch != "qwen35" {
            return Err(format!("handoff arch mismatch: expected \"qwen35\", got {:?}", st.arch));
        }
        if st.pos > self.max_ctx {
            return Err(format!("handoff pos {} exceeds CPU session max_ctx {}", st.pos, self.max_ctx));
        }
        if (st.pos as i64) + st.rope_delta < 0 {
            return Err(format!(
                "handoff pos {} + rope_delta {} is negative",
                st.pos, st.rope_delta
            ));
        }
        if st.layers.len() != cfg.num_hidden_layers {
            return Err(format!(
                "handoff layer count mismatch: expected {}, got {}",
                cfg.num_hidden_layers,
                st.layers.len()
            ));
        }
        if !st.logits.is_empty() && st.logits.len() != cfg.vocab_size {
            return Err(format!(
                "handoff logits len mismatch: expected 0 or {}, got {}",
                cfg.vocab_size,
                st.logits.len()
            ));
        }
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let kv_dim = n_kv * hd;
        let conv_len = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.ssm_qkv_dim();
        let s_len = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_v_head_dim();
        let sc_conv_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1) * cfg.hidden_size);
        let sw = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);

        for (l, ls) in st.layers.iter().enumerate() {
            match cfg.layer_kind(l) {
                DenseLayerKind::FullAttn => {
                    let HandoffLayerState::Kv(kv) = ls else {
                        return Err(format!("handoff layer {l}: expected LayerState::Kv"));
                    };
                    if kv.n_kv != n_kv || kv.head_dim != hd || kv.sliding || st.pos > kv.cap {
                        return Err(format!(
                            "handoff layer {l}: incompatible KV metadata (n_kv={} hd={} cap={} sliding={})",
                            kv.n_kv, kv.head_dim, kv.cap, kv.sliding
                        ));
                    }
                    let expected = kv.n_kv * kv.cap * kv.head_dim;
                    if kv.k.len() != expected || kv.v.len() != expected {
                        return Err(format!("handoff layer {l}: kv buffer len mismatch"));
                    }
                }
                DenseLayerKind::SlidingAttn => {
                    let HandoffLayerState::Kv(kv) = ls else {
                        return Err(format!("handoff layer {l}: expected LayerState::Kv (sliding)"));
                    };
                    let cap_ok = if kv.sliding {
                        kv.cap >= sw
                    } else {
                        st.pos <= kv.cap
                    };
                    if kv.n_kv != n_kv || kv.head_dim != hd || !cap_ok {
                        return Err(format!(
                            "handoff layer {l}: incompatible sliding KV metadata (n_kv={} hd={} cap={} sliding={} sw={sw})",
                            kv.n_kv, kv.head_dim, kv.cap, kv.sliding
                        ));
                    }
                    let expected = kv.n_kv * kv.cap * kv.head_dim;
                    if kv.k.len() != expected || kv.v.len() != expected {
                        return Err(format!("handoff layer {l}: sliding kv buffer len mismatch"));
                    }
                }
                DenseLayerKind::ShortConv => {
                    let HandoffLayerState::Recurrent(r) = ls else {
                        return Err(format!("handoff layer {l}: expected LayerState::Recurrent (ShortConv)"));
                    };
                    if r.conv.len() != sc_conv_len || !r.s.is_empty() {
                        return Err(format!(
                            "handoff layer {l}: ShortConv state mismatch (conv={} expected {sc_conv_len}, s={})",
                            r.conv.len(),
                            r.s.len()
                        ));
                    }
                }
                DenseLayerKind::DeltaNet => {
                    let HandoffLayerState::Recurrent(r) = ls else {
                        return Err(format!("handoff layer {l}: expected LayerState::Recurrent"));
                    };
                    if r.conv.len() != conv_len || r.s.len() != s_len {
                        return Err(format!("handoff layer {l}: DeltaNet len mismatch"));
                    }
                }
            }
        }

        for (dst_slot, src_slot) in self.states.iter_mut().zip(st.layers.iter()) {
            match (dst_slot, src_slot) {
                (LayerState::FullAttn(dst), HandoffLayerState::Kv(src)) => {
                    for p in src.live_range(st.pos) {
                        let dbase = p * kv_dim;
                        let slot = src.slot(p);
                        for h in 0..n_kv {
                            let sbase = src.offset(h, slot);
                            let kd = &mut dst.k[dbase + h * hd..dbase + (h + 1) * hd];
                            let vd = &mut dst.v[dbase + h * hd..dbase + (h + 1) * hd];
                            for d in 0..hd {
                                kd[d] = f16_to_f32(src.k[sbase + d]);
                                vd[d] = f16_to_f32(src.v[sbase + d]);
                            }
                        }
                    }
                }
                (LayerState::DeltaNet(dst), HandoffLayerState::Recurrent(src)) => {
                    dst.conv_hist.copy_from_slice(&src.conv);
                    dst.s_mat.copy_from_slice(&src.s);
                }
                (LayerState::ShortConv(dst), HandoffLayerState::Recurrent(src)) => {
                    dst.hist.copy_from_slice(&src.conv);
                }
                _ => unreachable!(),
            }
        }

        self.pos = st.pos;
        self.rope_delta = st.rope_delta;
        if st.logits.is_empty() {
            self.logits.fill(0.0);
            self.logits_valid = false;
        } else {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        }
        Ok(())
    }
}
