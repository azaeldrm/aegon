use super::*;
use aegon_core::config::Qwen4MoeConfig;

#[allow(clippy::large_enum_variant)]
pub(super) enum SessionInner {
    Gemma4Cpu(Gemma4CpuSession),
    Gemma4Hexagon(Gemma4HexagonSession),
    Gemma4Vulkan(Gemma4VulkanSession),
    Qwen35Cpu(Qwen35CpuSession),
    Qwen35Hexagon(Qwen35HexagonSession),
    Qwen35Vulkan(Qwen35VulkanSession),
    Qwen4MoeCpu(Qwen4MoeCpuSession),
    Qwen4MoeHexagon(Qwen4MoeHexagonSession),
    Qwen4MoeVulkan(Qwen4MoeVulkanSession),
    Dory2Cpu(Dory2CpuSession),
    Dory2Hexagon(Dory2HexagonSession),
    Dory2Vulkan(Dory2VulkanSession),
}

impl SessionInner {
    pub(super) fn max_ctx(&self) -> usize {
        match self {
            SessionInner::Gemma4Cpu(s) => s.max_ctx,
            SessionInner::Gemma4Hexagon(s) => s.max_ctx,
            SessionInner::Gemma4Vulkan(s) => s.max_ctx,
            SessionInner::Qwen35Cpu(s) => s.max_ctx,
            SessionInner::Qwen35Hexagon(s) => s.max_ctx,
            SessionInner::Qwen35Vulkan(s) => s.max_ctx,
            SessionInner::Qwen4MoeCpu(s) => s.max_ctx,
            SessionInner::Qwen4MoeHexagon(s) => s.max_ctx,
            SessionInner::Qwen4MoeVulkan(s) => s.max_ctx,
            SessionInner::Dory2Cpu(s) => s.max_ctx,
            SessionInner::Dory2Hexagon(s) => s.max_ctx,
            SessionInner::Dory2Vulkan(s) => s.max_ctx,
        }
    }
    pub(super) fn pos(&self) -> usize {
        match self {
            SessionInner::Gemma4Cpu(s) => s.pos,
            SessionInner::Gemma4Hexagon(s) => s.pos,
            SessionInner::Gemma4Vulkan(s) => s.pos,
            SessionInner::Qwen35Cpu(s) => s.pos,
            SessionInner::Qwen35Hexagon(s) => s.pos,
            SessionInner::Qwen35Vulkan(s) => s.pos,
            SessionInner::Qwen4MoeCpu(s) => s.pos,
            SessionInner::Qwen4MoeHexagon(s) => s.pos,
            SessionInner::Qwen4MoeVulkan(s) => s.pos,
            SessionInner::Dory2Cpu(s) => s.pos,
            SessionInner::Dory2Hexagon(s) => s.pos,
            SessionInner::Dory2Vulkan(s) => s.pos,
        }
    }
    pub(super) fn reset(&mut self) {
        match self {
            SessionInner::Gemma4Cpu(s) => s.reset(),
            SessionInner::Gemma4Hexagon(s) => s.reset(),
            SessionInner::Gemma4Vulkan(s) => s.reset(),
            SessionInner::Qwen35Cpu(s) => s.reset(),
            SessionInner::Qwen35Hexagon(s) => s.reset(),
            SessionInner::Qwen35Vulkan(s) => s.reset(),
            SessionInner::Qwen4MoeCpu(s) => s.reset(),
            SessionInner::Qwen4MoeHexagon(s) => s.reset(),
            SessionInner::Qwen4MoeVulkan(s) => s.reset(),
            SessionInner::Dory2Cpu(s) => s.reset(),
            SessionInner::Dory2Hexagon(s) => s.reset(),
            SessionInner::Dory2Vulkan(s) => s.reset(),
        }
    }
    pub(super) fn yield_npu(&mut self) {
        match self {
            SessionInner::Gemma4Hexagon(s) => s.yield_dsp(),
            SessionInner::Qwen35Hexagon(s) => s.yield_dsp(),
            SessionInner::Qwen4MoeHexagon(s) => s.yield_dsp(),
            SessionInner::Dory2Hexagon(s) => s.model.yield_dsp(),
            _ => {}
        }
    }
    pub(super) fn force_yield_npu(&mut self) {
        match self {
            SessionInner::Gemma4Hexagon(s) => s.force_yield_dsp(),
            SessionInner::Qwen35Hexagon(s) => s.force_yield_dsp(),
            SessionInner::Qwen4MoeHexagon(s) => s.force_yield_dsp(),
            SessionInner::Dory2Hexagon(s) => s.model.force_yield_dsp(),
            _ => {}
        }
    }
    pub(super) fn pause_dsp_step_link(&mut self) -> Result<(), String> {
        if let SessionInner::Qwen4MoeHexagon(s) = self {
            s.pause_step_link()?;
        }
        Ok(())
    }
    pub(super) fn wait_prewarm_done(&mut self) -> Option<aegon_core::moe_ram_tier::PrewarmStats> {
        match self {
            SessionInner::Qwen4MoeHexagon(s) => Some(s.wait_prewarm_done()),
            SessionInner::Qwen4MoeVulkan(s) => Some(s.wait_prewarm_done()),
            SessionInner::Qwen35Vulkan(s) => s.wait_prewarm_done(),
            _ => None,
        }
    }
    pub(super) fn prewarm_wait_pending(&self) -> bool {
        match self {
            SessionInner::Qwen4MoeHexagon(s) => s.prewarm_wait_pending(),
            SessionInner::Qwen4MoeVulkan(s) => s.prewarm_wait_pending(),
            SessionInner::Qwen35Vulkan(s) => s.prewarm_wait_pending(),
            _ => false,
        }
    }
    pub(super) fn wait_prewarm_if_pending(&mut self) {
        match self {
            SessionInner::Qwen4MoeHexagon(s) => s.wait_prewarm_if_pending(),
            SessionInner::Qwen4MoeVulkan(s) => s.wait_prewarm_if_pending(),
            SessionInner::Qwen35Vulkan(s) => s.wait_prewarm_if_pending(),
            _ => {}
        }
    }
    pub(super) fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4Hexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Gemma4Vulkan(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Cpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Hexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen35Vulkan(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeCpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeHexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Qwen4MoeVulkan(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Dory2Cpu(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Dory2Hexagon(s) => s.forward_token(token_id, compute_logits),
            SessionInner::Dory2Vulkan(s) => s.forward_token(token_id, compute_logits),
        }
    }
    pub(super) fn supports_greedy_token_fast_path(&self) -> bool {
        matches!(
            self,
            SessionInner::Gemma4Vulkan(_)
                | SessionInner::Qwen35Vulkan(_)
                | SessionInner::Dory2Vulkan(_)
                | SessionInner::Gemma4Hexagon(_)
                | SessionInner::Qwen35Hexagon(_)
                | SessionInner::Qwen4MoeHexagon(_)
                | SessionInner::Dory2Hexagon(_)
        )
    }
    pub(super) fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        match self {
            SessionInner::Gemma4Vulkan(s) => s.forward_token_argmax(token_id),
            SessionInner::Qwen35Vulkan(s) => s.forward_token_argmax(token_id),
            SessionInner::Dory2Vulkan(s) => s.forward_token_argmax(token_id),
            SessionInner::Gemma4Hexagon(s) => s.forward_token_argmax(token_id),
            SessionInner::Qwen35Hexagon(s) => s.forward_token_argmax(token_id),
            SessionInner::Qwen4MoeHexagon(s) => s.forward_token_argmax(token_id),
            SessionInner::Dory2Hexagon(s) => s.forward_token_argmax(token_id),
            _ => unreachable!(),
        }
    }
    pub(super) fn supports_greedy_verify_fast_path(&self) -> bool {
        matches!(
            self,
            SessionInner::Gemma4Vulkan(_)
                | SessionInner::Qwen35Vulkan(_)
                | SessionInner::Gemma4Hexagon(_)
                | SessionInner::Qwen35Hexagon(_)
                | SessionInner::Qwen4MoeHexagon(_)
        )
    }
    pub(super) fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Vulkan(s) => s.forward_verify_argmax(tokens, out_ids),
            SessionInner::Qwen35Vulkan(s) => s.forward_verify_argmax(tokens, out_ids),
            SessionInner::Gemma4Hexagon(s) => s.forward_verify_batch_greedy(tokens, out_ids),
            SessionInner::Qwen35Hexagon(s) => s.forward_verify_batch_greedy(tokens, out_ids),
            SessionInner::Qwen4MoeHexagon(s) => s.forward_verify_batch_greedy(tokens, out_ids),
            _ => unreachable!(),
        }
    }
    pub(super) fn hint_draft_tokens(&self, tokens: &[u32]) {
        if let SessionInner::Gemma4Hexagon(s) = self {
            s.hint_ple_tokens(tokens);
        }
    }
    pub(super) fn speculative_room(&self, max_k: usize) -> usize {
        match self {
            SessionInner::Gemma4Cpu(s) => {
                speculative_room_step_down(s.max_ctx, s.pos, max_k, |b| s.can_speculative_verify(b))
            }
            SessionInner::Qwen35Cpu(s) => {
                speculative_room_step_down(s.max_ctx, s.pos, max_k, |b| s.can_speculative_verify(b))
            }
            SessionInner::Qwen35Vulkan(vs) => speculative_room_step_down(
                vs.max_ctx,
                vs.pos,
                max_k,
                |b| vs.can_speculative_verify(b),
            ),
            SessionInner::Gemma4Vulkan(gs) => speculative_room_step_down(
                gs.max_ctx,
                gs.pos,
                max_k,
                |b| gs.can_speculative_verify(b),
            ),
            SessionInner::Qwen35Hexagon(qs) => speculative_room_step_down(
                qs.max_ctx,
                qs.pos,
                max_k,
                |b| qs.can_speculative_verify(b),
            ),
            SessionInner::Qwen4MoeHexagon(qs) => speculative_room_step_down(
                qs.max_ctx,
                qs.pos,
                max_k,
                |b| qs.can_speculative_verify(b),
            ),
            SessionInner::Qwen4MoeVulkan(qs) => speculative_room_step_down(
                qs.max_ctx,
                qs.pos,
                max_k,
                |b| qs.can_speculative_verify(b),
            ),
            SessionInner::Gemma4Hexagon(gs) => speculative_room_step_down(
                gs.max_ctx,
                gs.pos,
                max_k,
                |b| gs.can_speculative_verify(b),
            ),
            SessionInner::Qwen4MoeCpu(_)
            | SessionInner::Dory2Cpu(_)
            | SessionInner::Dory2Hexagon(_)
            | SessionInner::Dory2Vulkan(_) => 0,
        }
    }
    pub(super) fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen35Cpu(s) => s.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen35Vulkan(vs) => vs.forward_verify_batch(tokens, out_logits),
            SessionInner::Gemma4Vulkan(gs) => gs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen35Hexagon(qs) => qs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen4MoeHexagon(qs) => qs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen4MoeVulkan(qs) => qs.forward_verify_batch(tokens, out_logits),
            SessionInner::Gemma4Hexagon(gs) => gs.forward_verify_batch(tokens, out_logits),
            SessionInner::Qwen4MoeCpu(_) => Err("speculative verify unsupported on Qwen4Moe CPU".into()),
            SessionInner::Dory2Cpu(_)
            | SessionInner::Dory2Hexagon(_)
            | SessionInner::Dory2Vulkan(_) => {
                Err("speculative verify unsupported on Dory2".into())
            }
        }
    }
    pub(super) fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen35Cpu(s) => s.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen35Vulkan(vs) => vs.commit_verify(batch_len, keep_tokens),
            SessionInner::Gemma4Vulkan(gs) => gs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen35Hexagon(qs) => qs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen4MoeHexagon(qs) => qs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen4MoeVulkan(qs) => qs.commit_verify(batch_len, keep_tokens),
            SessionInner::Gemma4Hexagon(gs) => gs.commit_verify(batch_len, keep_tokens),
            SessionInner::Qwen4MoeCpu(_) => Err("speculative verify unsupported on Qwen4Moe CPU".into()),
            SessionInner::Dory2Cpu(_)
            | SessionInner::Dory2Hexagon(_)
            | SessionInner::Dory2Vulkan(_) => {
                Err("speculative verify unsupported on Dory2".into())
            }
        }
    }
    pub(super) fn verify_hidden(&self, row: usize) -> &[f32] {
        match self {
            SessionInner::Gemma4Cpu(s) => s.verify_hidden(row),
            SessionInner::Gemma4Vulkan(s) => s.verify_hidden(row),
            SessionInner::Gemma4Hexagon(s) => s.verify_hidden(row),
            SessionInner::Qwen35Cpu(s) => s.verify_hidden(row),
            SessionInner::Qwen35Vulkan(s) => s.verify_hidden(row),
            SessionInner::Qwen35Hexagon(s) => s.verify_hidden(row),
            _ => &[],
        }
    }
    pub(super) fn set_prefill_hidden_window(&mut self, n: usize) {
        match self {
            SessionInner::Qwen35Cpu(s) => s.set_prefill_hidden_window(n),
            SessionInner::Qwen35Vulkan(s) => s.set_prefill_hidden_window(n),
            SessionInner::Qwen35Hexagon(s) => s.set_prefill_hidden_window(n),
            _ => {}
        }
    }
    pub(super) fn prefill_hidden(&self) -> (usize, &[f32]) {
        match self {
            SessionInner::Qwen35Cpu(s) => s.prefill_hidden(),
            SessionInner::Qwen35Vulkan(s) => s.prefill_hidden(),
            SessionInner::Qwen35Hexagon(s) => s.prefill_hidden(),
            _ => (0, &[]),
        }
    }
    pub(super) fn can_speculative_verify(&self, batch_len: usize) -> bool {
        match self {
            SessionInner::Gemma4Cpu(s) => s.can_speculative_verify(batch_len),
            SessionInner::Qwen35Cpu(s) => s.can_speculative_verify(batch_len),
            SessionInner::Qwen35Vulkan(s) => s.can_speculative_verify(batch_len),
            SessionInner::Gemma4Vulkan(s) => s.can_speculative_verify(batch_len),
            SessionInner::Qwen35Hexagon(s) => s.can_speculative_verify(batch_len),
            SessionInner::Qwen4MoeHexagon(s) => s.can_speculative_verify(batch_len),
            SessionInner::Qwen4MoeVulkan(s) => s.can_speculative_verify(batch_len),
            SessionInner::Gemma4Hexagon(s) => s.can_speculative_verify(batch_len),
            SessionInner::Qwen4MoeCpu(_)
            | SessionInner::Dory2Cpu(_)
            | SessionInner::Dory2Hexagon(_)
            | SessionInner::Dory2Vulkan(_) => false,
        }
    }
    pub(super) fn supports_aux_hidden(&self) -> bool {
        match self {
            SessionInner::Qwen35Cpu(s) => s.supports_aux_hidden(),
            SessionInner::Qwen35Vulkan(s) => s.supports_aux_hidden(),
            SessionInner::Qwen35Hexagon(s) => s.supports_aux_hidden(),
            SessionInner::Qwen4MoeCpu(s) => s.supports_aux_hidden(),
            SessionInner::Qwen4MoeVulkan(s) => s.supports_aux_hidden(),
            SessionInner::Qwen4MoeHexagon(s) => s.supports_aux_hidden(),
            _ => false,
        }
    }
    pub(super) fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        match self {
            SessionInner::Qwen35Cpu(s) => s.set_aux_hidden_layers(layers),
            SessionInner::Qwen35Vulkan(s) => s.set_aux_hidden_layers(layers),
            SessionInner::Qwen35Hexagon(s) => s.set_aux_hidden_layers(layers),
            SessionInner::Qwen4MoeCpu(s) => s.set_aux_hidden_layers(layers),
            SessionInner::Qwen4MoeVulkan(s) => s.set_aux_hidden_layers(layers),
            SessionInner::Qwen4MoeHexagon(s) => s.set_aux_hidden_layers(layers),
            _ => {
                if layers.is_empty() {
                    Ok(())
                } else {
                    Err("aux hidden tap not supported on this backend".into())
                }
            }
        }
    }
    pub(super) fn set_aux_host_readback(&mut self, enable: bool) {
        match self {
            SessionInner::Qwen35Vulkan(s) => s.set_aux_host_readback(enable),
            SessionInner::Qwen4MoeVulkan(s) => s.set_aux_host_readback(enable),
            _ => {}
        }
    }
    pub(super) fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        match self {
            SessionInner::Qwen35Cpu(s) => s.verify_aux_hidden(row),
            SessionInner::Qwen35Vulkan(s) => s.verify_aux_hidden(row),
            SessionInner::Qwen35Hexagon(s) => s.verify_aux_hidden(row),
            SessionInner::Qwen4MoeCpu(s) => s.verify_aux_hidden(row),
            SessionInner::Qwen4MoeVulkan(s) => s.verify_aux_hidden(row),
            SessionInner::Qwen4MoeHexagon(s) => s.verify_aux_hidden(row),
            _ => &[],
        }
    }
    pub(super) fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        match self {
            SessionInner::Qwen35Vulkan(s) => s.verify_aux_hidden_device(),
            SessionInner::Qwen35Hexagon(s) => s.verify_aux_hidden_device(),
            SessionInner::Qwen4MoeVulkan(s) => s.verify_aux_hidden_device(),
            SessionInner::Qwen4MoeHexagon(s) => s.verify_aux_hidden_device(),
            _ => None,
        }
    }
    pub(super) fn reserve_va_for_drafter(&mut self, drafter_va_bytes: usize) -> Result<(), String> {
        match self {
            SessionInner::Qwen35Hexagon(s) => s.reserve_va_for_drafter(drafter_va_bytes),
            SessionInner::Qwen4MoeHexagon(s) => s.reserve_va_for_drafter(drafter_va_bytes),
            _ => Ok(()),
        }
    }
    pub(super) fn restore_drafter_va(&mut self) {
        match self {
            SessionInner::Qwen35Hexagon(s) => s.restore_drafter_va(),
            SessionInner::Qwen4MoeHexagon(s) => s.restore_drafter_va(),
            _ => {}
        }
    }
    pub(super) fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        match self {
            SessionInner::Qwen35Cpu(s) => s.prefill_tokens_with_aux(tokens, aux_sink),
            SessionInner::Qwen35Vulkan(s) => s.prefill_tokens_with_aux(tokens, aux_sink),
            SessionInner::Qwen35Hexagon(s) => s.prefill_tokens_with_aux(tokens, aux_sink),
            SessionInner::Qwen4MoeCpu(s) => s.prefill_tokens_with_aux(tokens, aux_sink),
            SessionInner::Qwen4MoeVulkan(s) => s.prefill_tokens_with_aux(tokens, aux_sink),
            SessionInner::Qwen4MoeHexagon(s) => s.prefill_tokens_with_aux(tokens, aux_sink),
            _ => {
                if aux_sink.is_some() {
                    Err("aux hidden prefill tap not supported on this backend".into())
                } else {
                    self.prefill_tokens(tokens)
                }
            }
        }
    }
    pub(super) fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        match self {
            SessionInner::Qwen35Cpu(s) => s.prefill_spans_with_aux(spans, aux_sink),
            SessionInner::Qwen35Vulkan(s) => s.prefill_spans_with_aux(spans, aux_sink),
            SessionInner::Qwen35Hexagon(s) => s.prefill_spans_with_aux(spans, aux_sink),
            _ => {
                if aux_sink.is_some() {
                    Err("aux hidden prefill tap not supported on this backend".into())
                } else {
                    self.prefill_spans(spans)
                }
            }
        }
    }
    pub(super) fn read_mtp_kv(&mut self, from: usize, to: usize, out: &mut MtpKvSlots) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.read_mtp_kv(from, to, out),
            SessionInner::Gemma4Vulkan(s) => s.read_mtp_kv(from, to, out),
            SessionInner::Gemma4Hexagon(s) => s.read_mtp_kv(from, to, out),
            _ => Err("read_mtp_kv is only supported for Gemma 4 sessions".into()),
        }
    }
    pub(super) fn gemma4_cfg(&self) -> Option<&Gemma4Config> {
        match self {
            SessionInner::Gemma4Cpu(s) => Some(&s.model.cfg),
            SessionInner::Gemma4Vulkan(s) => Some(&s.model.cfg),
            SessionInner::Gemma4Hexagon(s) => Some(&s.model.cfg),
            _ => None,
        }
    }
    pub(super) fn qwen35_cfg(&self) -> Option<&Qwen35Config> {
        match self {
            SessionInner::Qwen35Cpu(s) => Some(&s.model.cfg),
            SessionInner::Qwen35Vulkan(s) => Some(&s.model.cfg),
            SessionInner::Qwen35Hexagon(s) => Some(&s.model.cfg),
            _ => None,
        }
    }
    pub(super) fn qwen4_moe_cfg(&self) -> Option<&Qwen4MoeConfig> {
        match self {
            SessionInner::Qwen4MoeCpu(s) => Some(&s.model.cfg),
            SessionInner::Qwen4MoeVulkan(s) => Some(&s.model.cfg),
            SessionInner::Qwen4MoeHexagon(s) => Some(&s.model.cfg),
            _ => None,
        }
    }
    pub(super) fn vocab_size(&self) -> usize {
        if let Some(c) = self.gemma4_cfg() {
            c.vocab_size
        } else if let Some(c) = self.qwen35_cfg() {
            c.vocab_size
        } else if let Some(c) = self.qwen4_moe_cfg() {
            c.vocab_size
        } else {
            self.logits().len().max(1)
        }
    }
    pub(super) fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => return s.prefill_tokens(tokens),
            SessionInner::Gemma4Vulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Gemma4Hexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Cpu(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Vulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen35Hexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeHexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeVulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Dory2Cpu(s) => return s.prefill_tokens(tokens),
            SessionInner::Dory2Hexagon(s) => return s.prefill_tokens(tokens),
            SessionInner::Dory2Vulkan(s) => return s.prefill_tokens(tokens),
            SessionInner::Qwen4MoeCpu(_) => {}
        }
        for (i, &tok) in tokens.iter().enumerate() {
            self.forward_token(tok, i + 1 == tokens.len())?;
        }
        Ok(())
    }
    pub(super) fn supports_prefill_spans(&self) -> bool {
        matches!(
            self,
            SessionInner::Gemma4Cpu(_)
                | SessionInner::Gemma4Hexagon(_)
                | SessionInner::Gemma4Vulkan(_)
                | SessionInner::Qwen35Cpu(_)
                | SessionInner::Qwen35Hexagon(_)
                | SessionInner::Qwen35Vulkan(_)
        )
    }
    pub(super) fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        match self {
            SessionInner::Gemma4Cpu(s) => s.prefill_spans(spans),
            SessionInner::Gemma4Hexagon(s) => s.prefill_spans(spans),
            SessionInner::Gemma4Vulkan(s) => s.prefill_spans(spans),
            SessionInner::Qwen35Cpu(s) => s.prefill_spans(spans),
            SessionInner::Qwen35Hexagon(s) => s.prefill_spans(spans),
            SessionInner::Qwen35Vulkan(s) => s.prefill_spans(spans),
            SessionInner::Qwen4MoeCpu(_)
            | SessionInner::Qwen4MoeHexagon(_)
            | SessionInner::Qwen4MoeVulkan(_)
            | SessionInner::Dory2Cpu(_)
            | SessionInner::Dory2Hexagon(_)
            | SessionInner::Dory2Vulkan(_) => Err("this model does not accept images".into()),
        }
    }
    pub(super) fn logits(&self) -> &[f32] {
        match self {
            SessionInner::Gemma4Cpu(s) => &s.logits,
            SessionInner::Gemma4Hexagon(s) => &s.logits,
            SessionInner::Gemma4Vulkan(s) => &s.logits,
            SessionInner::Qwen35Cpu(s) => &s.logits,
            SessionInner::Qwen35Hexagon(s) => &s.logits,
            SessionInner::Qwen35Vulkan(s) => &s.logits,
            SessionInner::Qwen4MoeCpu(s) => &s.logits,
            SessionInner::Qwen4MoeHexagon(s) => &s.logits,
            SessionInner::Qwen4MoeVulkan(s) => &s.logits,
            SessionInner::Dory2Cpu(s) => &s.logits,
            SessionInner::Dory2Hexagon(s) => &s.logits,
            SessionInner::Dory2Vulkan(s) => &s.logits,
        }
    }
    pub(super) fn sample_after_prefill(&mut self, sampler: &mut Sampler) -> Result<u32, String> {
        match self {
            SessionInner::Dory2Hexagon(s) => {
                if sampler.temperature <= 0.0 && s.model.has_dsp_lm_head() {
                    let top2 = s.last_top2();
                    if (top2.flags & 1) == 0 && top2.best_bits != 0xff80_0000 {
                        return Ok(top2.best_id);
                    }
                }
                let logits = s.read_logits()?;
                Ok(sampler.sample(logits))
            }
            _ => Ok(sampler.sample(self.logits())),
        }
    }
    pub(super) fn eos_token_ids(&self) -> &[u32] {
        match self {
            SessionInner::Gemma4Cpu(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Gemma4Hexagon(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Gemma4Vulkan(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Cpu(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Hexagon(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen35Vulkan(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen4MoeCpu(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen4MoeHexagon(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Qwen4MoeVulkan(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Dory2Cpu(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Dory2Hexagon(s) => &s.model.cfg.eos_token_ids,
            SessionInner::Dory2Vulkan(s) => &s.model.cfg.eos_token_ids,
        }
    }
    pub(super) fn tokenizer(&self) -> &AegonTokenizer {
        match self {
            SessionInner::Gemma4Cpu(s) => &s.model.tokenizer,
            SessionInner::Gemma4Hexagon(s) => &s.model.tokenizer,
            SessionInner::Gemma4Vulkan(s) => &s.model.tokenizer,
            SessionInner::Qwen35Cpu(s) => &s.model.tokenizer,
            SessionInner::Qwen35Hexagon(s) => &s.model.tokenizer,
            SessionInner::Qwen35Vulkan(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeCpu(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeHexagon(s) => &s.model.tokenizer,
            SessionInner::Qwen4MoeVulkan(s) => &s.model.tokenizer,
            SessionInner::Dory2Cpu(s) => &s.model.tokenizer,
            SessionInner::Dory2Hexagon(s) => &s.model.tokenizer,
            SessionInner::Dory2Vulkan(s) => &s.model.tokenizer,
        }
    }
    pub(super) fn loops_info(&self) -> (u32, u32) {
        match self {
            SessionInner::Dory2Cpu(s) => (s.loops() as u32, s.model.cfg.max_loops as u32),
            SessionInner::Dory2Hexagon(s) => (s.loops() as u32, s.model.cfg.max_loops as u32),
            SessionInner::Dory2Vulkan(s) => (s.loops() as u32, s.model.cfg.max_loops as u32),
            _ => (1, 1),
        }
    }
    pub(super) fn set_loops(
        &mut self,
        loops: usize,
        kv_mode: Dory2KvMode,
    ) -> Result<(), (AegonStatus, String)> {
        match self {
            SessionInner::Dory2Cpu(s) => {
                let max_loops = s.model.cfg.max_loops;
                if loops < 1 || loops > max_loops {
                    return Err((
                        AegonStatus::ErrInvalidUse,
                        format!("loops {loops} out of range 1..={max_loops}"),
                    ));
                }
                if s.pos > 0 {
                    return Err((
                        AegonStatus::ErrInvalidUse,
                        "cannot change loops with non-empty history; call aegon_session_reset first"
                            .into(),
                    ));
                }
                let prev_loops = s.loops();
                s.set_loops(loops)
                    .map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                if let Err(e) = s.set_kv_mode(kv_mode) {
                    let _ = s.set_loops(prev_loops);
                    return Err((AegonStatus::ErrHardwareFailed, e));
                }
                Ok(())
            }
            SessionInner::Dory2Hexagon(s) => {
                let max_loops = s.model.cfg.max_loops;
                if loops < 1 || loops > max_loops {
                    return Err((
                        AegonStatus::ErrInvalidUse,
                        format!("loops {loops} out of range 1..={max_loops}"),
                    ));
                }
                if s.pos > 0 {
                    return Err((
                        AegonStatus::ErrInvalidUse,
                        "cannot change loops with non-empty history; call aegon_session_reset first"
                            .into(),
                    ));
                }
                let prev_loops = s.loops();
                let prev_kv = s.kv_mode();
                if loops == prev_loops && kv_mode == prev_kv {
                    return Ok(());
                }
                let hint = if kv_mode == Dory2KvMode::PerLoop {
                    "try fewer loops, share_attention_cache=1, or a smaller max_context_len"
                } else {
                    "try fewer loops or a smaller max_context_len"
                };
                let cfg = &s.model.cfg;
                let fmt = s.model.kv_format;
                let old_layout =
                    Dory2HexStateLayout::from_config(cfg, s.max_ctx, prev_loops, prev_kv, fmt);
                let new_layout =
                    Dory2HexStateLayout::from_config(cfg, s.max_ctx, loops, kv_mode, fmt);
                let extra_bytes = new_layout
                    .total_bytes
                    .saturating_sub(old_layout.total_bytes) as u64;
                if extra_bytes > 0 {
                    aegon_core::mem_guard::check_pinned_memory(extra_bytes, Some(hint))
                        .map_err(|e| (AegonStatus::ErrOutOfMemory, e))?;
                }
                let map_err = |e: String| -> (AegonStatus, String) {
                    let is_oom = e.contains("exceeds 3084 MiB")
                        || e.contains("failed to allocate")
                        || e.contains("rpcmem")
                        || e.contains("out-of-range 32-bit DSP VA")
                        || e.contains("mapped memory");
                    if is_oom {
                        (AegonStatus::ErrOutOfMemory, format!("{e}; {hint}"))
                    } else {
                        (AegonStatus::ErrHardwareFailed, e)
                    }
                };
                if loops == prev_loops {
                    s.set_kv_mode(kv_mode).map_err(map_err)?;
                } else if kv_mode == prev_kv {
                    s.set_loops(loops).map_err(map_err)?;
                } else {
                    let mid_kv_bytes = Dory2HexStateLayout::from_config(
                        cfg, s.max_ctx, prev_loops, kv_mode, fmt,
                    )
                    .total_bytes;
                    let mid_loops_bytes = Dory2HexStateLayout::from_config(
                        cfg, s.max_ctx, loops, prev_kv, fmt,
                    )
                    .total_bytes;
                    if mid_kv_bytes <= mid_loops_bytes {
                        s.set_kv_mode(kv_mode).map_err(map_err)?;
                        if let Err(e) = s.set_loops(loops) {
                            let _ = s.set_kv_mode(prev_kv);
                            return Err(map_err(e));
                        }
                    } else {
                        s.set_loops(loops).map_err(map_err)?;
                        if let Err(e) = s.set_kv_mode(kv_mode) {
                            let _ = s.set_loops(prev_loops);
                            return Err(map_err(e));
                        }
                    }
                }
                Ok(())
            }
            SessionInner::Dory2Vulkan(s) => {
                let max_loops = s.model.cfg.max_loops;
                if loops < 1 || loops > max_loops {
                    return Err((
                        AegonStatus::ErrInvalidUse,
                        format!("loops {loops} out of range 1..={max_loops}"),
                    ));
                }
                if s.pos > 0 {
                    return Err((
                        AegonStatus::ErrInvalidUse,
                        "cannot change loops with non-empty history; call aegon_session_reset first"
                            .into(),
                    ));
                }
                let prev_loops = s.loops();
                let prev_kv = s.kv_mode();
                if loops == prev_loops && kv_mode == prev_kv {
                    return Ok(());
                }
                let shrink_kv_first =
                    kv_mode == Dory2KvMode::LastLoop && prev_kv == Dory2KvMode::PerLoop;
                if aegon_vulkan::vk_device_shares_system_ram() {
                    let cfg = &s.model.cfg;
                    let max_ctx = s.max_ctx;
                    let step_bytes = |k: usize, mode: Dory2KvMode| -> u64 {
                        let mut n_kv = 0u64;
                        let mut n_gdp = 0u64;
                        for l in 0..cfg.num_layers() {
                            let is_rec =
                                cfg.region(l) == aegon_core::dory2::Dory2Region::Recurrent;
                            match cfg.layer_kinds[l] {
                                aegon_core::dory2::Dory2LayerKind::Attention => {
                                    n_kv += if is_rec && mode == Dory2KvMode::PerLoop {
                                        k as u64
                                    } else {
                                        1
                                    };
                                }
                                aegon_core::dory2::Dory2LayerKind::Gdp => {
                                    n_gdp += if is_rec { k as u64 } else { 1 };
                                }
                                aegon_core::dory2::Dory2LayerKind::Mlp => {}
                            }
                        }
                        let kv_b = Dory2VulkanModel::kv_bytes_per_layer(cfg, max_ctx) as u64;
                        let gdp_b =
                            ((cfg.conv_state_len() + cfg.gdp_state_len()) as u64) * 4;
                        n_kv.saturating_mul(kv_b)
                            .saturating_add(n_gdp.saturating_mul(gdp_b))
                    };
                    let peak_bytes = if loops != prev_loops && kv_mode != prev_kv {
                        let mid_bytes = if shrink_kv_first {
                            step_bytes(prev_loops, kv_mode)
                        } else {
                            step_bytes(loops, prev_kv)
                        };
                        mid_bytes.max(step_bytes(loops, kv_mode))
                    } else {
                        step_bytes(loops, kv_mode)
                    };
                    let hint = if kv_mode == Dory2KvMode::PerLoop {
                        Some("try fewer loops or share_attention_cache=1")
                    } else {
                        Some("try fewer loops")
                    };
                    aegon_core::mem_guard::check_pinned_memory(peak_bytes, hint)
                        .map_err(|e| (AegonStatus::ErrOutOfMemory, e))?;
                }
                if shrink_kv_first {
                    s.set_kv_mode(kv_mode)
                        .map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                    if let Err(e) = s.set_loops(loops) {
                        let _ = s.set_kv_mode(prev_kv);
                        return Err((AegonStatus::ErrHardwareFailed, e));
                    }
                } else {
                    s.set_loops(loops)
                        .map_err(|e| (AegonStatus::ErrHardwareFailed, e))?;
                    if let Err(e) = s.set_kv_mode(kv_mode) {
                        let _ = s.set_loops(prev_loops);
                        return Err((AegonStatus::ErrHardwareFailed, e));
                    }
                }
                Ok(())
            }
            _ => Err((
                AegonStatus::ErrInvalidUse,
                "this model does not support loops".into(),
            )),
        }
    }
}
