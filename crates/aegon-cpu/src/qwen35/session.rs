use super::*;

pub struct Qwen35CpuSession {
    pub model: Arc<Qwen35CpuModel>,
    pub max_ctx: usize,
    pub pos: usize,
    pub rope_delta: i64,
    pub(super) pool: CpuPool,
    pub(super) states: Vec<LayerState>,
    pub(super) h: Vec<f32>,
    pub(super) norm_buf: Vec<f32>,
    pub(super) qkv_buf: Vec<f32>,
    pub(super) conv_out: Vec<f32>,
    pub(super) z_buf: Vec<f32>,
    pub(super) alpha_buf: Vec<f32>,
    pub(super) beta_buf: Vec<f32>,
    pub(super) ssm_y: Vec<f32>,
    pub(super) q_gate_buf: Vec<f32>,
    pub(super) q_buf: Vec<f32>,
    pub(super) gate_attn_buf: Vec<f32>,
    pub(super) k_buf: Vec<f32>,
    pub(super) v_buf: Vec<f32>,
    pub(super) attn_out: Vec<f32>,
    pub(super) o_buf: Vec<f32>,
    pub(super) post_norm_buf: Vec<f32>,
    pub(super) head_gate_buf: Vec<f32>,
    pub(super) sc_bcx_buf: Vec<f32>,
    pub(super) sc_y_buf: Vec<f32>,
    pub(super) mlp_gate: Vec<f32>,
    pub(super) mlp_up: Vec<f32>,
    pub(super) mlp_down: Vec<f32>,
    pub(super) router_logits: Vec<f32>,
    pub(super) expert_outs: Vec<f32>,
    pub(super) moe_out: Vec<f32>,
    pub(super) selected: Vec<(usize, f32)>,
    pub(super) scores: Vec<f32>,
    pub(super) rot_buf: Vec<f32>,
    pub(super) act_q: Vec<i8>,
    pub(super) act_sc: Vec<f32>,
    pub(super) act_sum: Vec<i32>,
    pub(super) cos_buf: Vec<f32>,
    pub(super) sin_buf: Vec<f32>,
    pub(super) sliding_cos_buf: Vec<f32>,
    pub(super) sliding_sin_buf: Vec<f32>,
    pub(super) verify_hidden_buf: Vec<f32>,
    pub(super) verify_hidden_rows: usize,
    pub(super) prefill_hidden_window: usize,
    pub(super) prefill_hidden_first_pos: usize,
    pub(super) prefill_hidden_buf: Vec<f32>,
    pub(super) aux_hidden_layers: Vec<usize>,
    pub(super) aux_layer_slot: Vec<Option<usize>>,
    pub(super) verify_aux_hidden_buf: Vec<f32>,
    pub(super) verify_aux_hidden_rows: usize,
    pub(super) prefill_aux_buf: Vec<f32>,
    pub(super) verify_start_pos: usize,
    pub(super) verify_last_batch_len: usize,
    pub(super) verify_scratch: Option<Box<Qwen35VerifyScratch>>,
    pub(super) logits_valid: bool,
    pub logits: Vec<f32>,
}

impl Qwen35CpuSession {
    pub fn new(model: Arc<Qwen35CpuModel>, max_ctx: usize, num_threads: usize) -> Self {
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let moe_sh_inter = cfg.moe.as_ref().map_or(0, |m| m.shared_intermediate);
        let moe_exp_inter = cfg.moe.as_ref().map_or(0, |m| m.expert_intermediate);
        let moe_num_exp = cfg.moe.as_ref().map_or(0, |m| m.num_experts);
        let moe_top_k = cfg.moe.as_ref().map_or(0, |m| m.top_k);
        let max_inter = inter.max(moe_sh_inter);
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let sc_hist_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1));
        let has_sc = cfg
            .conv_mix
            .as_ref()
            .is_some_and(|m| m.layer_kinds.contains(&DenseLayerKind::ShortConv));
        let has_head_gate = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);
        let sliding_half = model.sliding_inv_freq.len();

        let mut states = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            match cfg.layer_kind(l) {
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    states.push(LayerState::FullAttn(FullKvCache {
                        kv_dim,
                        k: vec![0.0f32; max_ctx * kv_dim],
                        v: vec![0.0f32; max_ctx * kv_dim],
                    }));
                }
                DenseLayerKind::ShortConv => {
                    states.push(LayerState::ShortConv(ShortConvState {
                        hist: vec![0.0f32; sc_hist_len * hs],
                    }));
                }
                DenseLayerKind::DeltaNet => {
                    states.push(LayerState::DeltaNet(DeltaNetState {
                        conv_hist: vec![0.0f32; cfg.ssm_conv_kernel.saturating_sub(1) * qkv_dim],
                        s_mat: vec![0.0f32; cfg.ssm_num_v_heads * d_k * d_v],
                    }));
                }
            }
        }

        let max_act = hs.max(max_inter).max(moe_exp_inter).max(q_dim).max(cfg.ssm_inner_size);
        let n_thr = if num_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
        } else {
            num_threads
        };

        Self {
            max_ctx,
            pos: 0,
            rope_delta: 0,
            pool: CpuPool::new(n_thr),
            states,
            h: vec![0.0f32; hs],
            norm_buf: vec![0.0f32; hs],
            qkv_buf: vec![0.0f32; qkv_dim],
            conv_out: vec![0.0f32; qkv_dim],
            z_buf: vec![0.0f32; cfg.ssm_inner_size],
            alpha_buf: vec![0.0f32; cfg.ssm_num_v_heads],
            beta_buf: vec![0.0f32; cfg.ssm_num_v_heads],
            ssm_y: vec![0.0f32; cfg.ssm_inner_size],
            q_gate_buf: vec![0.0f32; cfg.attn_q_rows()],
            q_buf: vec![0.0f32; q_dim],
            gate_attn_buf: vec![0.0f32; if cfg.gated_attention { q_dim } else { 0 }],
            k_buf: vec![0.0f32; kv_dim],
            v_buf: vec![0.0f32; kv_dim],
            attn_out: vec![0.0f32; q_dim],
            o_buf: vec![0.0f32; hs],
            post_norm_buf: vec![0.0f32; hs],
            head_gate_buf: vec![0.0f32; if has_head_gate { cfg.num_attention_heads } else { 0 }],
            sc_bcx_buf: vec![0.0f32; if has_sc { 3 * hs } else { 0 }],
            sc_y_buf: vec![0.0f32; if has_sc { hs } else { 0 }],
            mlp_gate: vec![0.0f32; max_inter],
            mlp_up: vec![0.0f32; max_inter],
            mlp_down: vec![0.0f32; hs],
            router_logits: vec![0.0f32; moe_num_exp],
            expert_outs: vec![0.0f32; moe_top_k * hs],
            moe_out: vec![0.0f32; hs],
            selected: Vec::with_capacity(moe_top_k),
            scores: vec![0.0f32; max_ctx],
            rot_buf: vec![0.0f32; max_act],
            act_q: vec![0i8; max_act],
            act_sc: vec![0.0f32; max_act / 32],
            act_sum: vec![0i32; max_act / 32],
            cos_buf: vec![0.0f32; cfg.rotary_dim / 2],
            sin_buf: vec![0.0f32; cfg.rotary_dim / 2],
            sliding_cos_buf: vec![0.0f32; sliding_half],
            sliding_sin_buf: vec![0.0f32; sliding_half],
            verify_hidden_buf: vec![0.0f32; QWEN35_CPU_VERIFY_MAX_B * hs],
            verify_hidden_rows: 0,
            prefill_hidden_window: 0,
            prefill_hidden_first_pos: 0,
            prefill_hidden_buf: Vec::new(),
            aux_hidden_layers: Vec::new(),
            aux_layer_slot: vec![None; cfg.num_hidden_layers],
            verify_aux_hidden_buf: Vec::new(),
            verify_aux_hidden_rows: 0,
            prefill_aux_buf: Vec::new(),
            verify_start_pos: 0,
            verify_last_batch_len: 0,
            verify_scratch: None,
            logits_valid: false,
            logits: vec![0.0f32; cfg.vocab_size],
            model,
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.rope_delta = 0;
        self.logits_valid = false;
        self.logits.fill(0.0);
        self.verify_hidden_rows = 0;
        self.prefill_hidden_first_pos = 0;
        self.prefill_hidden_buf.clear();
        self.verify_aux_hidden_rows = 0;
        self.verify_last_batch_len = 0;
        for st in &mut self.states {
            match st {
                LayerState::DeltaNet(dn) => {
                    dn.conv_hist.fill(0.0);
                    dn.s_mat.fill(0.0);
                }
                LayerState::ShortConv(sc) => {
                    sc.hist.fill(0.0);
                }
                LayerState::FullAttn(_) => {}
            }
        }
    }

    pub fn verify_hidden(&self, row: usize) -> &[f32] {
        let hs = self.model.cfg.hidden_size;
        assert!(
            row < self.verify_hidden_rows,
            "Qwen35CpuSession::verify_hidden row {row} out of range (last step had {} rows)",
            self.verify_hidden_rows
        );
        &self.verify_hidden_buf[row * hs..(row + 1) * hs]
    }

    pub fn set_prefill_hidden_window(&mut self, n: usize) {
        self.prefill_hidden_window = n;
        if n == 0 {
            self.prefill_hidden_first_pos = 0;
            self.prefill_hidden_buf.clear();
        }
    }

    pub fn prefill_hidden(&self) -> (usize, &[f32]) {
        (self.prefill_hidden_first_pos, &self.prefill_hidden_buf)
    }

    pub fn supports_aux_hidden(&self) -> bool {
        true
    }

    pub fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        let n_layers = self.model.cfg.num_hidden_layers;
        let hs = self.model.cfg.hidden_size;
        self.aux_hidden_layers.clear();
        self.aux_layer_slot.fill(None);
        self.verify_aux_hidden_rows = 0;
        if layers.is_empty() {
            self.verify_aux_hidden_buf.clear();
            self.verify_aux_hidden_buf.shrink_to_fit();
            self.prefill_aux_buf.clear();
            self.prefill_aux_buf.shrink_to_fit();
            return Ok(());
        }
        for (slot, &l) in layers.iter().enumerate() {
            if l >= n_layers {
                self.aux_hidden_layers.clear();
                self.aux_layer_slot.fill(None);
                return Err(format!(
                    "set_aux_hidden_layers: layer {l} >= num_hidden_layers {n_layers}"
                ));
            }
            if self.aux_layer_slot[l].is_some() {
                self.aux_hidden_layers.clear();
                self.aux_layer_slot.fill(None);
                return Err(format!("set_aux_hidden_layers: duplicate layer {l}"));
            }
            self.aux_layer_slot[l] = Some(slot);
            self.aux_hidden_layers.push(l);
        }
        let aux_dim = self.aux_hidden_layers.len() * hs;
        self.verify_aux_hidden_buf
            .resize(QWEN35_CPU_VERIFY_MAX_B * aux_dim, 0.0);
        Ok(())
    }

    pub fn aux_hidden_layers(&self) -> &[usize] {
        &self.aux_hidden_layers
    }

    pub fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        if self.aux_hidden_layers.is_empty() || row >= self.verify_aux_hidden_rows {
            return &[];
        }
        let aux_dim = self.aux_hidden_layers.len() * self.model.cfg.hidden_size;
        &self.verify_aux_hidden_buf[row * aux_dim..(row + 1) * aux_dim]
    }

    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        (1..=QWEN35_CPU_VERIFY_MAX_B).contains(&batch_len)
            && self.pos + batch_len <= self.max_ctx
    }

    pub fn rollback_pos(&mut self, new_pos: usize) {
        assert!(
            new_pos <= self.pos,
            "rollback_pos({new_pos}) > current pos ({})",
            self.pos
        );
        self.pos = new_pos;
        self.logits_valid = false;
    }

    pub fn last_hidden(&self) -> &[f32] {
        &self.norm_buf
    }

    pub fn last_hidden_pre_norm(&self) -> &[f32] {
        &self.h
    }

    pub fn copy_last_hidden(&self, out: &mut [f32]) {
        rmsnorm(
            &self.h,
            &self.model.final_norm,
            self.model.cfg.rms_norm_eps,
            out,
        );
    }

    pub fn kv_layer_view(&self, layer_idx: usize) -> Option<KvCacheView<'_>> {
        match self.states.get(layer_idx)? {
            LayerState::FullAttn(kv) => Some(KvCacheView {
                is_sliding: false,
                capacity: self.max_ctx,
                kv_len: self.pos,
                n_kv_heads: self.model.cfg.num_key_value_heads,
                head_dim: self.model.cfg.head_dim,
                k: &kv.k,
                v: &kv.v,
            }),
            LayerState::DeltaNet(_) | LayerState::ShortConv(_) => None,
        }
    }

    pub fn compute_lm_head(
        &mut self,
        hidden: &[f32],
        out_logits: &mut [f32],
    ) -> Result<(), String> {
        let hs = self.model.cfg.hidden_size;
        if hidden.len() != hs {
            return Err(format!(
                "compute_lm_head: hidden len {} != hidden_size {hs}",
                hidden.len()
            ));
        }
        if out_logits.len() != self.model.cfg.vocab_size {
            return Err(format!(
                "compute_lm_head: out len {} != vocab_size {}",
                out_logits.len(),
                self.model.cfg.vocab_size
            ));
        }
        quantize_act_q8_g32(
            hidden,
            &mut self.act_q[..hs],
            &mut self.act_sc[..hs / 32],
            &mut self.act_sum[..hs / 32],
        );
        let lm_v = self.model.weights.matrix(&self.model.lm_head_name)?;
        gemv_view_pool(
            &self.pool,
            lm_v,
            hidden,
            &self.act_q[..hs],
            &self.act_sc[..hs / 32],
            &self.act_sum[..hs / 32],
            out_logits,
        );
        Ok(())
    }

    pub(super) fn quantize_act(&mut self, x: &[f32]) {
        let n = x.len();
        quantize_act_q8_g32(
            x,
            &mut self.act_q[..n],
            &mut self.act_sc[..n / 32],
            &mut self.act_sum[..n / 32],
        );
    }

    #[inline]
    pub(super) fn next_rope_pos(&self) -> Result<u32, String> {
        let p = self.pos as i64 + self.rope_delta;
        if p < 0 {
            return Err(format!("invalid negative rotary position {p}"));
        }
        Ok(p as u32)
    }

    pub fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        self.prefill_spans_with_aux(spans, None)
    }

    pub fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        mut aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        let hs = self.model.cfg.hidden_size;
        for span in spans {
            if let PrefillSpan::Image(embeds) = *span {
                embeds.validate(hs)?;
            }
        }
        let total = spans_len(spans);
        if total == 0 {
            self.prefill_hidden_first_pos = self.pos;
            self.prefill_hidden_buf.clear();
            return Ok(());
        }
        if self.pos.saturating_add(total) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let rope0 = self.next_rope_pos()?;
        let (rows, next_rope) = flatten_spans(spans, rope0, true);
        let eps = self.model.cfg.rms_norm_eps;
        let keep = self.prefill_hidden_window.min(rows.len());
        let capture_from = rows.len() - keep;
        if keep > 0 {
            self.prefill_hidden_first_pos = self.pos + capture_from;
            self.prefill_hidden_buf.resize(keep * hs, 0.0);
        } else {
            self.prefill_hidden_first_pos = 0;
            self.prefill_hidden_buf.clear();
        }

        let stream_aux = aux_sink.is_some() && !self.aux_hidden_layers.is_empty();
        let aux_dim = self.aux_hidden_layers.len() * hs;
        let chunk_cap = if stream_aux {
            QWEN35_AUX_PREFILL_CHUNK.min(rows.len())
        } else {
            0
        };
        let mut chunk_buf = if stream_aux {
            let mut b = std::mem::take(&mut self.prefill_aux_buf);
            b.resize(chunk_cap * aux_dim, 0.0);
            b
        } else {
            Vec::new()
        };
        let mut chunk_start_pos = self.pos;
        let mut in_chunk = 0usize;

        let loop_res: Result<(), String> = (|| {
            for (i, inp) in rows.iter().enumerate() {
                let is_last = i + 1 == rows.len();
                self.forward_row(inp.row, inp.rope, is_last)?;
                if i >= capture_from {
                    let slot = i - capture_from;
                    let dst = &mut self.prefill_hidden_buf[slot * hs..(slot + 1) * hs];
                    if is_last {
                        dst.copy_from_slice(&self.norm_buf);
                    } else {
                        rmsnorm(&self.h, &self.model.final_norm, eps, dst);
                    }
                }
                if stream_aux {
                    chunk_buf[in_chunk * aux_dim..(in_chunk + 1) * aux_dim]
                        .copy_from_slice(&self.verify_aux_hidden_buf[..aux_dim]);
                    in_chunk += 1;
                    if in_chunk == chunk_cap || is_last {
                        if let Some(sink) = aux_sink.as_deref_mut() {
                            sink.on_aux_chunk(
                                chunk_start_pos,
                                in_chunk,
                                AuxHiddenChunk::HostF32(&chunk_buf[..in_chunk * aux_dim]),
                            )?;
                        }
                        chunk_start_pos += in_chunk;
                        in_chunk = 0;
                    }
                }
            }
            Ok(())
        })();
        if stream_aux {
            self.prefill_aux_buf = chunk_buf;
        }
        loop_res?;
        self.rope_delta = next_rope as i64 - self.pos as i64;
        Ok(())
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans_with_aux(&[PrefillSpan::Tokens(tokens)], None)
    }

    pub fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        self.prefill_spans_with_aux(&[PrefillSpan::Tokens(tokens)], aux_sink)
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let rp = self.next_rope_pos()?;
        self.forward_row(PrefillRow::Token(token_id), [rp; 3], compute_logits)
    }
}
