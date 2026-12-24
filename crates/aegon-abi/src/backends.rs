//! `HybridBackendSession` for each engine session.

use super::*;

impl HybridBackendSession for Gemma4VulkanSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Gemma4VulkanSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Gemma4VulkanSession::prefill_tokens(self, tokens)
    }
    fn prefill_spans(&mut self, spans: &[aegon_core::vision::PrefillSpan<'_>]) -> Result<(), String> {
        Gemma4VulkanSession::prefill_spans(self, spans)
    }
    fn hidden_size(&self) -> Option<usize> {
        Some(self.model.cfg.hidden_size)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Gemma4VulkanSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Gemma4VulkanSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Gemma4VulkanSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Gemma4VulkanSession::commit_verify(self, batch_len, keep_tokens)
    }
    fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        Gemma4VulkanSession::forward_token_argmax(self, token_id)
    }
    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        Gemma4VulkanSession::forward_verify_argmax(self, tokens, out_ids)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Gemma4VulkanSession::verify_hidden(self, row)
    }
    fn read_mtp_kv(&mut self, from: usize, to: usize, out: &mut MtpKvSlots) -> Result<(), String> {
        Gemma4VulkanSession::read_mtp_kv(self, from, to, out)
    }
}

impl HybridBackendSession for Gemma4HexagonSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Gemma4HexagonSession::reset(self); }
    fn yield_npu(&mut self) { Gemma4HexagonSession::yield_dsp(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Gemma4HexagonSession::prefill_tokens(self, tokens)
    }
    fn prefill_spans(&mut self, spans: &[aegon_core::vision::PrefillSpan<'_>]) -> Result<(), String> {
        Gemma4HexagonSession::prefill_spans(self, spans)
    }
    fn hidden_size(&self) -> Option<usize> {
        Some(self.model.cfg.hidden_size)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Gemma4HexagonSession::forward_token(self, token_id, compute_logits)
    }
    fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        Gemma4HexagonSession::forward_token_argmax(self, token_id)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Gemma4HexagonSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Gemma4HexagonSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Gemma4HexagonSession::commit_verify(self, batch_len, keep_tokens)
    }
    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        Gemma4HexagonSession::forward_verify_batch_greedy(self, tokens, out_ids)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Gemma4HexagonSession::verify_hidden(self, row)
    }
    fn read_mtp_kv(&mut self, from: usize, to: usize, out: &mut MtpKvSlots) -> Result<(), String> {
        Gemma4HexagonSession::read_mtp_kv(self, from, to, out)
    }
    fn hint_draft_tokens(&self, tokens: &[u32]) {
        Gemma4HexagonSession::hint_ple_tokens(self, tokens);
    }
}

impl HybridBackendSession for Gemma4CpuSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Gemma4CpuSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Gemma4CpuSession::prefill_tokens(self, tokens)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Gemma4CpuSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Gemma4CpuSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Gemma4CpuSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Gemma4CpuSession::commit_verify(self, batch_len, keep_tokens)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Gemma4CpuSession::verify_hidden(self, row)
    }
    fn read_mtp_kv(&mut self, from: usize, to: usize, out: &mut MtpKvSlots) -> Result<(), String> {
        Gemma4CpuSession::read_mtp_kv(self, from, to, out)
    }
}

impl HybridBackendSession for Qwen35VulkanSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Qwen35VulkanSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Qwen35VulkanSession::prefill_tokens(self, tokens)
    }
    fn prefill_spans(&mut self, spans: &[aegon_core::vision::PrefillSpan<'_>]) -> Result<(), String> {
        Qwen35VulkanSession::prefill_spans(self, spans)
    }
    fn hidden_size(&self) -> Option<usize> {
        Some(self.model.cfg.hidden_size)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Qwen35VulkanSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Qwen35VulkanSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Qwen35VulkanSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Qwen35VulkanSession::commit_verify(self, batch_len, keep_tokens)
    }
    fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        Qwen35VulkanSession::forward_token_argmax(self, token_id)
    }
    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        Qwen35VulkanSession::forward_verify_argmax(self, tokens, out_ids)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Qwen35VulkanSession::verify_hidden(self, row)
    }
    fn set_prefill_hidden_window(&mut self, n: usize) {
        Qwen35VulkanSession::set_prefill_hidden_window(self, n)
    }
    fn prefill_hidden(&self) -> (usize, &[f32]) {
        Qwen35VulkanSession::prefill_hidden(self)
    }
    fn supports_aux_hidden(&self) -> bool {
        Qwen35VulkanSession::supports_aux_hidden(self)
    }
    fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        Qwen35VulkanSession::set_aux_hidden_layers(self, layers)
    }
    fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        Qwen35VulkanSession::verify_aux_hidden(self, row)
    }
    fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        Qwen35VulkanSession::verify_aux_hidden_device(self)
    }
    fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35VulkanSession::prefill_tokens_with_aux(self, tokens, aux_sink)
    }
    fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35VulkanSession::prefill_spans_with_aux(self, spans, aux_sink)
    }
}

impl HybridBackendSession for Qwen35HexagonSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Qwen35HexagonSession::reset(self); }
    fn yield_npu(&mut self) { Qwen35HexagonSession::yield_dsp(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Qwen35HexagonSession::prefill_tokens(self, tokens)
    }
    fn prefill_spans(&mut self, spans: &[aegon_core::vision::PrefillSpan<'_>]) -> Result<(), String> {
        Qwen35HexagonSession::prefill_spans(self, spans)
    }
    fn hidden_size(&self) -> Option<usize> {
        Some(self.model.cfg.hidden_size)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Qwen35HexagonSession::forward_token(self, token_id, compute_logits)
    }
    fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        Qwen35HexagonSession::forward_token_argmax(self, token_id)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Qwen35HexagonSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Qwen35HexagonSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Qwen35HexagonSession::commit_verify(self, batch_len, keep_tokens)
    }
    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        Qwen35HexagonSession::forward_verify_batch_greedy(self, tokens, out_ids)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Qwen35HexagonSession::verify_hidden(self, row)
    }
    fn set_prefill_hidden_window(&mut self, n: usize) {
        Qwen35HexagonSession::set_prefill_hidden_window(self, n)
    }
    fn prefill_hidden(&self) -> (usize, &[f32]) {
        Qwen35HexagonSession::prefill_hidden(self)
    }
    fn supports_aux_hidden(&self) -> bool {
        Qwen35HexagonSession::supports_aux_hidden(self)
    }
    fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        Qwen35HexagonSession::set_aux_hidden_layers(self, layers)
    }
    fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        Qwen35HexagonSession::verify_aux_hidden(self, row)
    }
    fn verify_aux_hidden_device(&self) -> Option<AuxHiddenDeviceView> {
        Qwen35HexagonSession::verify_aux_hidden_device(self)
    }
    fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35HexagonSession::prefill_tokens_with_aux(self, tokens, aux_sink)
    }
    fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35HexagonSession::prefill_spans_with_aux(self, spans, aux_sink)
    }
}

impl HybridBackendSession for Qwen35CpuSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Qwen35CpuSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Qwen35CpuSession::prefill_tokens(self, tokens)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Qwen35CpuSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Qwen35CpuSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Qwen35CpuSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Qwen35CpuSession::commit_verify(self, batch_len, keep_tokens)
    }
    fn verify_hidden(&self, row: usize) -> &[f32] {
        Qwen35CpuSession::verify_hidden(self, row)
    }
    fn set_prefill_hidden_window(&mut self, n: usize) {
        Qwen35CpuSession::set_prefill_hidden_window(self, n)
    }
    fn prefill_hidden(&self) -> (usize, &[f32]) {
        Qwen35CpuSession::prefill_hidden(self)
    }
    fn supports_aux_hidden(&self) -> bool {
        Qwen35CpuSession::supports_aux_hidden(self)
    }
    fn set_aux_hidden_layers(&mut self, layers: &[usize]) -> Result<(), String> {
        Qwen35CpuSession::set_aux_hidden_layers(self, layers)
    }
    fn verify_aux_hidden(&self, row: usize) -> &[f32] {
        Qwen35CpuSession::verify_aux_hidden(self, row)
    }
    fn prefill_tokens_with_aux(
        &mut self,
        tokens: &[u32],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35CpuSession::prefill_tokens_with_aux(self, tokens, aux_sink)
    }
    fn prefill_spans_with_aux(
        &mut self,
        spans: &[PrefillSpan<'_>],
        aux_sink: Option<&mut dyn AuxHiddenSink>,
    ) -> Result<(), String> {
        Qwen35CpuSession::prefill_spans_with_aux(self, spans, aux_sink)
    }
}

impl HybridBackendSession for Qwen4MoeVulkanSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Qwen4MoeVulkanSession::reset(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Qwen4MoeVulkanSession::prefill_tokens(self, tokens)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Qwen4MoeVulkanSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Qwen4MoeVulkanSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Qwen4MoeVulkanSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Qwen4MoeVulkanSession::commit_verify(self, batch_len, keep_tokens)
    }
}

impl HybridBackendSession for Qwen4MoeHexagonSession {
    fn max_ctx(&self) -> usize { self.max_ctx }
    fn pos(&self) -> usize { self.pos }
    fn reset(&mut self) { Qwen4MoeHexagonSession::reset(self); }
    fn yield_npu(&mut self) { Qwen4MoeHexagonSession::yield_dsp(self); }
    fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        Qwen4MoeHexagonSession::prefill_tokens(self, tokens)
    }
    fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        Qwen4MoeHexagonSession::forward_token(self, token_id, compute_logits)
    }
    fn logits(&self) -> &[f32] { &self.logits }
    fn can_speculative_verify(&self, batch_len: usize) -> bool {
        Qwen4MoeHexagonSession::can_speculative_verify(self, batch_len)
    }
    fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        Qwen4MoeHexagonSession::forward_verify_batch(self, tokens, out_logits)
    }
    fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        Qwen4MoeHexagonSession::commit_verify(self, batch_len, keep_tokens)
    }
}
