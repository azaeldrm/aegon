use super::*;
use aegon_hexagon::dflash_dsp::{DFLASH_MAX_INGEST, DFlashHexagonDrafter};

#[inline]
pub(super) fn backend_err_status(e: &str) -> AegonStatus {
    if e.contains("context full") || e.contains("context length exceeded") {
        AegonStatus::ErrInputTooLong
    } else if e.contains("out of memory") || e.contains("OOM") {
        AegonStatus::ErrOutOfMemory
    } else {
        match classify_npu_error(e) {
            NpuAcquireErrorKind::Busy => AegonStatus::ErrNpuBusy,
            NpuAcquireErrorKind::Timeout => AegonStatus::ErrTimeout,
            NpuAcquireErrorKind::Broken
            | NpuAcquireErrorKind::NotSupported
            | NpuAcquireErrorKind::Internal => AegonStatus::ErrHardwareFailed,
        }
    }
}

pub(super) fn flush_qwen_pending(s: &mut AegonSession) -> Result<f64, String> {
    if s.qwen_pending_tokens.is_empty() {
        return Ok(0.0);
    }
    let t0 = Instant::now();
    let res = match s.mtp_drafter.as_mut() {
        Some(MtpSessionDrafter::Qwen35(drafter)) => {
            let _fast = FastCoreGuard::new();
            drafter.commit(&s.qwen_pending_tokens, &s.qwen_pending_hiddens)
        }
        Some(MtpSessionDrafter::Qwen35Gpu(drafter)) => {
            drafter.commit(&s.qwen_pending_tokens, &s.qwen_pending_hiddens)
        }
        Some(MtpSessionDrafter::Qwen35Npu(drafter)) => {
            drafter.commit(&s.qwen_pending_tokens, &s.qwen_pending_hiddens)
        }
        _ => {
            s.qwen_pending_tokens.clear();
            s.qwen_pending_hiddens.clear();
            return Ok(0.0);
        }
    };
    s.qwen_pending_tokens.clear();
    s.qwen_pending_hiddens.clear();
    res?;
    Ok(t0.elapsed().as_secs_f64() * 1e3)
}

fn flush_dspark_cpu_aux(s: &mut AegonSession) -> Result<(usize, f64), String> {
    if s.dspark_cpu_aux_buf.is_empty() {
        return Ok((0, 0.0));
    }
    let start_pos = s.dspark_cpu_aux_start;
    let t0 = Instant::now();
    let (count, res) = match s.mtp_drafter.as_mut() {
        Some(MtpSessionDrafter::DSpark(d)) => {
            let aux_dim = d.cfg.aux_dim();
            let count = s.dspark_cpu_aux_buf.len().checked_div(aux_dim).unwrap_or(0);
            let res = if count > 0 {
                d.ingest_aux_context(start_pos, count, &s.dspark_cpu_aux_buf)
            } else {
                Ok(())
            };
            (count, res)
        }
        Some(MtpSessionDrafter::DFlash(d)) => {
            let aux_dim = d.cfg.aux_dim();
            let count = s.dspark_cpu_aux_buf.len().checked_div(aux_dim).unwrap_or(0);
            let res = if count > 0 {
                d.ingest_aux_context(start_pos, count, &s.dspark_cpu_aux_buf)
            } else {
                Ok(())
            };
            (count, res)
        }
        _ => {
            s.dspark_cpu_aux_buf.clear();
            s.dspark_cpu_aux_start = 0;
            return Ok((0, 0.0));
        }
    };
    s.dspark_cpu_aux_buf.clear();
    s.dspark_cpu_aux_start = 0;
    res?;
    Ok((count, t0.elapsed().as_secs_f64() * 1e3))
}

fn flush_dflash_npu_aux_parts(
    inner: &mut SessionInner,
    drafter: &mut DFlashHexagonDrafter,
    aux_start: &mut usize,
    aux_buf: &mut Vec<f32>,
) -> Result<(usize, f64), String> {
    if aux_buf.is_empty() {
        return Ok((0, 0.0));
    }
    let aux_dim = drafter.cfg.aux_dim();
    if aux_dim == 0 || !aux_buf.len().is_multiple_of(aux_dim) {
        aux_buf.clear();
        *aux_start = 0;
        return Err(format!(
            "DFlash NPU gathered aux buffer len {} is not a multiple of aux_dim {aux_dim}",
            aux_buf.len()
        ));
    }
    let total_rows = aux_buf.len() / aux_dim;
    inner.pause_dsp_step_link()?;
    let t0 = Instant::now();
    let mut flushed = 0usize;
    while flushed < total_rows {
        let rem_rows = total_rows - flushed;
        let chunk = rem_rows.min(DFLASH_MAX_INGEST);
        let chunk_elems = chunk * aux_dim;
        drafter.ingest_aux_context(*aux_start, chunk, &aux_buf[..chunk_elems])?;
        *aux_start += chunk;
        flushed += chunk;
        if chunk_elems == aux_buf.len() {
            aux_buf.clear();
            *aux_start = 0;
        } else {
            let tail = aux_buf.len() - chunk_elems;
            aux_buf.copy_within(chunk_elems.., 0);
            aux_buf.truncate(tail);
        }
    }
    Ok((flushed, t0.elapsed().as_secs_f64() * 1e3))
}

fn flush_dflash_npu_aux(s: &mut AegonSession) -> Result<(usize, f64), String> {
    if s.dflash_npu_aux_buf.is_empty() {
        return Ok((0, 0.0));
    }
    match s.mtp_drafter.as_mut() {
        Some(MtpSessionDrafter::DFlashNpu(d)) => flush_dflash_npu_aux_parts(
            &mut s.inner,
            d.as_mut(),
            &mut s.dflash_npu_aux_start,
            &mut s.dflash_npu_aux_buf,
        ),
        _ => {
            s.dflash_npu_aux_buf.clear();
            s.dflash_npu_aux_start = 0;
            Ok((0, 0.0))
        }
    }
}

fn gather_dflash_npu_aux_parts(
    inner: &mut SessionInner,
    drafter: &mut DFlashHexagonDrafter,
    aux_start: &mut usize,
    aux_buf: &mut Vec<f32>,
    start_pos: usize,
    keep: usize,
) -> Result<(), String> {
    if keep == 0 {
        return Ok(());
    }
    let aux_dim = drafter.cfg.aux_dim();
    if aux_dim == 0 || !aux_buf.len().is_multiple_of(aux_dim) {
        return Err(format!(
            "DFlash NPU gathered aux buffer len {} is invalid for aux_dim {aux_dim}",
            aux_buf.len()
        ));
    }
    let buffered_rows = aux_buf.len() / aux_dim;
    let expected_pos = if buffered_rows == 0 {
        drafter.ctx_len()
    } else {
        *aux_start + buffered_rows
    };
    if start_pos != expected_pos {
        return Err(format!(
            "DFlash NPU gathered aux pos mismatch: start_pos={start_pos} != expected={expected_pos} (ctx_len={}, buffered={buffered_rows})",
            drafter.ctx_len()
        ));
    }
    inner.pause_dsp_step_link()?;
    for j in 0..keep {
        let row = inner.verify_aux_hidden(j);
        if row.len() != aux_dim {
            return Err(format!(
                "DFlash NPU aux tap row {j} len {} != aux_dim {aux_dim}",
                row.len()
            ));
        }
    }
    if buffered_rows > 0 && buffered_rows + keep > DFLASH_MAX_INGEST {
        flush_dflash_npu_aux_parts(inner, drafter, aux_start, aux_buf)?;
    }
    if aux_buf.is_empty() {
        *aux_start = start_pos;
    }
    for j in 0..keep {
        aux_buf.extend_from_slice(inner.verify_aux_hidden(j));
    }
    if aux_buf.len() >= DFLASH_MAX_INGEST * aux_dim {
        flush_dflash_npu_aux_parts(inner, drafter, aux_start, aux_buf)?;
    }
    Ok(())
}

pub(super) fn pause_aux_drafter_for_session(s: &mut AegonSession) -> Result<(), String> {
    s.dspark_paused_for_session = true;
    s.dspark_cpu_aux_start = 0;
    s.dspark_cpu_aux_buf.clear();
    s.dflash_npu_aux_start = 0;
    s.dflash_npu_aux_buf.clear();
    s.inner.pause_dsp_step_link()?;
    let _ = s.inner.set_aux_hidden_layers(&[]);
    if let Some(d) = s.mtp_drafter.as_mut() {
        d.reset();
    }
    Ok(())
}

pub(super) fn run_prefill(s: &mut AegonSession, spans: &[PrefillSpan<'_>]) -> AegonStatus {
    let count = spans_len(spans);
    let prev_pos = s.inner.pos();
    if prev_pos > 0 && count > 0 {
        s.spec_policy.on_new_turn();
    }
    let prev_last_hidden = if s.mtp_drafter.is_some() && prev_pos > 0 && !s.last_hidden.is_empty() {
        Some(s.last_hidden.clone())
    } else {
        None
    };

    if matches!(
        s.mtp_drafter.as_ref(),
        Some(MtpSessionDrafter::DFlashNpu(d)) if d.needs_reingest()
    ) && let Err(e) = pause_aux_drafter_for_session(s)
    {
        set_last_error(format!("DFlash NPU prefill step-link pause failed: {e}"));
        return AegonStatus::ErrHardwareFailed;
    }
    s.inner.wait_prewarm_if_pending();
    let t0 = Instant::now();
    let dspark_active = !s.dspark_paused_for_session;
    if dspark_active && !s.dspark_cpu_aux_buf.is_empty()
        && let Err(e) = flush_dspark_cpu_aux(s)
    {
        set_last_error(format!("DSpark CPU prefill pending flush failed: {e}"));
        return AegonStatus::ErrHardwareFailed;
    }
    if dspark_active && count > 0 && !s.dflash_npu_aux_buf.is_empty()
        && let Err(e) = flush_dflash_npu_aux(s)
    {
        set_last_error(format!("DFlash NPU prefill pending flush failed: {e}"));
        return AegonStatus::ErrHardwareFailed;
    }
    let result = match s.mtp_drafter.as_mut() {
        Some(MtpSessionDrafter::DSpark(d)) if dspark_active => {
            let r = match spans {
                [] => Ok(()),
                [PrefillSpan::Tokens(tokens)] => {
                    s.inner.prefill_tokens_with_aux(tokens, Some(d.as_mut()))
                }
                _ => s.inner.prefill_spans_with_aux(spans, Some(d.as_mut())),
            };
            if r.is_err() {
                d.rollback(prev_pos);
            }
            r
        }
        Some(MtpSessionDrafter::DSparkGpu(d)) if dspark_active => {
            if let Err(e) = d.flush_pending_aux() {
                set_last_error(format!("DSpark GPU prefill pending flush failed: {e}"));
                return AegonStatus::ErrHardwareFailed;
            }
            let r = match spans {
                [] => Ok(()),
                [PrefillSpan::Tokens(tokens)] => {
                    s.inner.prefill_tokens_with_aux(tokens, Some(d.as_mut()))
                }
                _ => s.inner.prefill_spans_with_aux(spans, Some(d.as_mut())),
            };
            if r.is_err() {
                d.rollback(prev_pos);
            }
            r
        }
        Some(MtpSessionDrafter::DSparkNpu(d)) if dspark_active => {
            let r = match spans {
                [] => Ok(()),
                [PrefillSpan::Tokens(tokens)] => {
                    s.inner.prefill_tokens_with_aux(tokens, Some(d.as_mut()))
                }
                _ => s.inner.prefill_spans_with_aux(spans, Some(d.as_mut())),
            };
            if r.is_err() {
                d.rollback(prev_pos);
            }
            r
        }
        Some(MtpSessionDrafter::DFlash(d)) if dspark_active => {
            let r = match spans {
                [] => Ok(()),
                [PrefillSpan::Tokens(tokens)] => {
                    s.inner.prefill_tokens_with_aux(tokens, Some(d.as_mut()))
                }
                _ => s.inner.prefill_spans_with_aux(spans, Some(d.as_mut())),
            };
            if r.is_err() {
                d.rollback(prev_pos);
            }
            r
        }
        Some(MtpSessionDrafter::DFlashGpu(d)) if dspark_active => {
            if let Err(e) = d.flush_pending_aux() {
                set_last_error(format!("DFlash GPU prefill pending flush failed: {e}"));
                return AegonStatus::ErrHardwareFailed;
            }
            let r = match spans {
                [] => Ok(()),
                [PrefillSpan::Tokens(tokens)] => {
                    s.inner.prefill_tokens_with_aux(tokens, Some(d.as_mut()))
                }
                _ => s.inner.prefill_spans_with_aux(spans, Some(d.as_mut())),
            };
            if r.is_err() {
                d.rollback(prev_pos);
            }
            r
        }
        Some(MtpSessionDrafter::DFlashNpu(d)) if dspark_active => {
            if let Err(e) = s.inner.pause_dsp_step_link() {
                Err(format!("DFlash NPU prefill step-link pause failed: {e}"))
            } else {
                let r = match spans {
                    [] => Ok(()),
                    [PrefillSpan::Tokens(tokens)] => {
                        s.inner.prefill_tokens_with_aux(tokens, Some(d.as_mut()))
                    }
                    _ => s.inner.prefill_spans_with_aux(spans, Some(d.as_mut())),
                };
                match r {
                    Ok(()) => Ok(()),
                    Err(e) => {
                        d.rollback(prev_pos);
                        if d.needs_reingest()
                            && let Err(pe) = pause_aux_drafter_for_session(s)
                        {
                            return {
                                let status = backend_err_status(&e);
                                set_last_error(format!("{e}; DFlash NPU step-link pause failed: {pe}"));
                                status
                            };
                        }
                        Err(e)
                    }
                }
            }
        }
        _ => match spans {
            [] => Ok(()),
            [PrefillSpan::Tokens(tokens)] => s.inner.prefill_tokens(tokens),
            _ => s.inner.prefill_spans(spans),
        },
    };
    if let Err(e) = result {
        let status = backend_err_status(&e);
        set_last_error(e);
        return status;
    }
    s.pending_tokens.clear();
    if count > 0 {
        s.last_token = None;
        s.last_token_emitted = false;
        for span in spans {
            if let PrefillSpan::Tokens(tokens) = span {
                s.drafter.extend_tokens(tokens);
            }
        }
        let next = match s.inner.sample_after_prefill(&mut s.sampler) {
            Ok(tok) => tok,
            Err(e) => {
                let status = backend_err_status(&e);
                set_last_error(e);
                return status;
            }
        };
        s.last_token = Some(next);
        s.last_token_emitted = false;
        s.drafter.push_token(next);

        let skip_dspark_sync = s.dspark_paused_for_session
            && s.mtp_drafter.as_ref().is_some_and(|d| d.uses_aux_taps());
        if s.mtp_drafter.is_some() && !skip_dspark_sync {
            let new_pos = s.inner.pos();
            if !s.mtp_drafter.as_ref().unwrap().uses_aux_taps() {
                let vh0 = s.inner.verify_hidden(0);
                s.last_hidden.clear();
                s.last_hidden.extend_from_slice(vh0);
            }

            if prev_pos > 0 && !s.qwen_pending_tokens.is_empty() {
                if let Err(e) = flush_qwen_pending(s) {
                    set_last_error(format!("MTP prefill pending flush failed: {e}"));
                    return AegonStatus::ErrHardwareFailed;
                }
            } else if prev_pos == 0 {
                s.qwen_pending_tokens.clear();
                s.qwen_pending_hiddens.clear();
            }

            let sync_res: Result<(), String> = match s.mtp_drafter.as_mut().unwrap() {
                MtpSessionDrafter::Gemma4(drafter) => {
                    let sw = s
                        .inner
                        .gemma4_cfg()
                        .map(|c| c.sliding_window)
                        .unwrap_or(512);
                    let sync_from = prev_pos.max(new_pos.saturating_sub(sw));
                    if sync_from < new_pos {
                        s.inner
                            .read_mtp_kv(sync_from, new_pos, &mut s.mtp_kv_slots)
                            .and_then(|()| {
                                drafter.push_kv_range(
                                    sync_from,
                                    new_pos,
                                    &s.mtp_kv_slots.sliding_k,
                                    &s.mtp_kv_slots.sliding_v,
                                    &s.mtp_kv_slots.full_k,
                                    &s.mtp_kv_slots.full_v,
                                )
                            })
                    } else {
                        Ok(())
                    }
                }
                MtpSessionDrafter::Gemma4Gpu(drafter) => {
                    drafter.set_kv_len(new_pos);
                    Ok(())
                }
                MtpSessionDrafter::Gemma4Npu(drafter) => {
                    drafter.set_kv_len(new_pos);
                    Ok(())
                }
                MtpSessionDrafter::DSpark(drafter) => {
                    if drafter.ctx_len() != new_pos {
                        Err(format!(
                            "DSpark prefill aux sync mismatch: drafter ctx_len={} != target pos={new_pos}",
                            drafter.ctx_len()
                        ))
                    } else {
                        Ok(())
                    }
                }
                MtpSessionDrafter::DSparkGpu(drafter) => {
                    if drafter.ctx_len() != new_pos {
                        Err(format!(
                            "DSpark GPU prefill aux sync mismatch: drafter ctx_len={} != target pos={new_pos}",
                            drafter.ctx_len()
                        ))
                    } else {
                        Ok(())
                    }
                }
                MtpSessionDrafter::DSparkNpu(drafter) => {
                    if drafter.ctx_len() != new_pos {
                        Err(format!(
                            "DSpark NPU prefill aux sync mismatch: drafter ctx_len={} != target pos={new_pos}",
                            drafter.ctx_len()
                        ))
                    } else {
                        Ok(())
                    }
                }
                MtpSessionDrafter::DFlash(drafter) => {
                    if drafter.ctx_len() != new_pos {
                        Err(format!(
                            "DFlash prefill aux sync mismatch: drafter ctx_len={} != target pos={new_pos}",
                            drafter.ctx_len()
                        ))
                    } else {
                        Ok(())
                    }
                }
                MtpSessionDrafter::DFlashGpu(drafter) => {
                    if drafter.ctx_len() != new_pos {
                        Err(format!(
                            "DFlash GPU prefill aux sync mismatch: drafter ctx_len={} != target pos={new_pos}",
                            drafter.ctx_len()
                        ))
                    } else {
                        Ok(())
                    }
                }
                MtpSessionDrafter::DFlashNpu(drafter) => {
                    if drafter.ctx_len() != new_pos {
                        Err(format!(
                            "DFlash NPU prefill aux sync mismatch: drafter ctx_len={} != target pos={new_pos}",
                            drafter.ctx_len()
                        ))
                    } else {
                        Ok(())
                    }
                }
                MtpSessionDrafter::Qwen35(_)
                | MtpSessionDrafter::Qwen35Gpu(_)
                | MtpSessionDrafter::Qwen35Npu(_) => {
                    let hs = match s.mtp_drafter.as_ref().unwrap() {
                        MtpSessionDrafter::Qwen35(d) => d.cfg.hidden_size,
                        MtpSessionDrafter::Qwen35Gpu(d) => d.cfg.hidden_size,
                        MtpSessionDrafter::Qwen35Npu(d) => d.cfg.hidden_size,
                        _ => unreachable!(),
                    };
                    let (first_pos, prefill_h) = s.inner.prefill_hidden();
                    let captured = prefill_h.len().checked_div(hs).unwrap_or(0);
                    let has_image = spans.iter().any(|sp| matches!(sp, PrefillSpan::Image(_)));
                    let toks_u32: Vec<u32> = spans
                        .iter()
                        .filter_map(|sp| match sp {
                            PrefillSpan::Tokens(tokens) => Some(*tokens),
                            PrefillSpan::Image(_) => None,
                        })
                        .flatten()
                        .copied()
                        .collect();
                    let do_prefill_window = |d: &mut MtpSessionDrafter,
                                             all_toks: &[u32],
                                             fp: usize,
                                             win_t: &[u32],
                                             win_h: &[f32],
                                             reset_hist: bool|
                     -> Result<(), String> {
                        match d {
                            MtpSessionDrafter::Qwen35(cpu_d) => {
                                cpu_d.prefill_prompt_window(all_toks, fp, win_t, win_h, reset_hist)
                            }
                            MtpSessionDrafter::Qwen35Gpu(gpu_d) => {
                                gpu_d.prefill_prompt_window(all_toks, fp, win_t, win_h, reset_hist)
                            }
                            MtpSessionDrafter::Qwen35Npu(npu_d) => {
                                npu_d.prefill_prompt_window(all_toks, fp, win_t, win_h, reset_hist)
                            }
                            _ => unreachable!(),
                        }
                    };
                    let drafter = s.mtp_drafter.as_mut().unwrap();
                    if has_image {
                        let tail: &[u32] = match spans.last() {
                            Some(PrefillSpan::Tokens(tokens)) => tokens,
                            _ => &[],
                        };
                        let captured = if first_pos + captured == new_pos { captured } else { 0 };
                        let n = captured.min(tail.len());
                        do_prefill_window(
                            drafter,
                            &toks_u32,
                            new_pos - n,
                            &tail[tail.len() - n..],
                            &prefill_h[(captured - n) * hs..captured * hs],
                            prev_pos == 0,
                        )
                    } else if prev_pos == 0 {
                        let offset = first_pos.min(count);
                        let win_toks = &toks_u32[offset..count];
                        let win_h = if captured == win_toks.len() {
                            prefill_h
                        } else {
                            &[]
                        };
                        if win_h.len() == win_toks.len() * hs {
                            do_prefill_window(drafter, &toks_u32, first_pos, win_toks, win_h, true)
                        } else {
                            do_prefill_window(drafter, &toks_u32, new_pos, &[], &[], true)
                        }
                    } else if captured == count
                        && first_pos == prev_pos
                        && prev_last_hidden.as_ref().is_some_and(|h| h.len() == hs)
                    {
                        let prev_h = prev_last_hidden.as_deref().unwrap();
                        s.mtp_commit_tokens.clear();
                        s.mtp_commit_hiddens.clear();
                        s.mtp_commit_tokens.push(toks_u32[0]);
                        s.mtp_commit_hiddens.extend_from_slice(prev_h);
                        if count > 1 {
                            s.mtp_commit_tokens.extend_from_slice(&toks_u32[1..count]);
                            s.mtp_commit_hiddens
                                .extend_from_slice(&prefill_h[..(count - 1) * hs]);
                        }
                        match drafter {
                            MtpSessionDrafter::Qwen35(cpu_d) => {
                                cpu_d.commit(&s.mtp_commit_tokens, &s.mtp_commit_hiddens)
                            }
                            MtpSessionDrafter::Qwen35Gpu(gpu_d) => {
                                gpu_d.commit(&s.mtp_commit_tokens, &s.mtp_commit_hiddens)
                            }
                            MtpSessionDrafter::Qwen35Npu(npu_d) => {
                                npu_d.commit(&s.mtp_commit_tokens, &s.mtp_commit_hiddens)
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        let offset = first_pos.saturating_sub(prev_pos).min(count);
                        let win_toks = &toks_u32[offset..count];
                        if captured == win_toks.len() {
                            do_prefill_window(
                                drafter, &toks_u32, first_pos, win_toks, prefill_h, false,
                            )
                        } else {
                            do_prefill_window(drafter, &toks_u32, new_pos, &[], &[], false)
                        }
                    }
                }
            };
            if let Err(e) = sync_res {
                set_last_error(format!("MTP prefill sync failed: {e}"));
                return AegonStatus::ErrHardwareFailed;
            }
        }
    }
    s.prefill_tokens += count as u32;
    s.prefill_ms += t0.elapsed().as_secs_f64() * 1e3;
    AegonStatus::Ok
}

pub(super) enum DraftSource {
    None,
    Ngram,
    Mtp {
        drafted_k: usize,
        draft_ms: f64,
    },
}

pub(super) fn decode_step_inner(
    s: &mut AegonSession,
    out_next_token: &mut i32,
    max_emit_budget: usize,
) -> AegonStatus {
    if let Some(tok) = s.pending_tokens.pop_front() {
        s.decode_tokens += 1;
        s.last_token_emitted = false;
        *out_next_token = tok as i32;
        return AegonStatus::Ok;
    }

    let _fast = FastCoreGuard::new();

    let tok = match s.last_token {
        Some(t) => t,
        None => {
            set_last_error("aegon_decode_step called before prefill");
            return AegonStatus::ErrInvalidUse;
        }
    };

    let room = if s.speculative_enabled && max_emit_budget > 1 {
        s.inner
            .speculative_room(s.spec_max_k)
            .min(max_emit_budget.saturating_sub(1))
    } else {
        0
    };

    s.draft_buf.clear();
    s.draft_conf_buf.clear();
    let mut source = DraftSource::None;
    let mut qwen_step0_committed = false;
    let mut post_draft_plain: Option<(usize, f64)> = None;

    if room >= 1 {
        let disable_ngram = s
            .test_hooks
            .as_ref()
            .map(|h| h.disable_ngram)
            .unwrap_or(false);

        if !disable_ngram {
            s.drafter.draft_adaptive(&mut s.draft_buf);
            if !s.draft_buf.is_empty() {
                let ng_k = if s.mtp_drafter.is_some() {
                    s.spec_policy.select_ngram_k(s.draft_buf.len().min(room), true)
                } else {
                    s.draft_buf.len().min(room)
                };
                s.draft_buf.truncate(ng_k);
                if !s.draft_buf.is_empty() {
                    source = DraftSource::Ngram;
                }
            }
        }

        if matches!(
            s.mtp_drafter.as_ref(),
            Some(MtpSessionDrafter::DFlashNpu(d)) if d.needs_reingest()
        ) && let Err(e) = pause_aux_drafter_for_session(s)
        {
            set_last_error(format!("DFlash NPU step-link pause failed: {e}"));
            return AegonStatus::ErrHardwareFailed;
        }
        let mtp_active = s.mtp_drafter.is_some()
            && (!s.dspark_paused_for_session
                || s.test_hooks
                    .as_ref()
                    .is_some_and(|h| !h.forced_k_pattern.is_empty()));
        if s.draft_buf.is_empty() && mtp_active {
            let forced_k = s.test_hooks.as_ref().and_then(|h| {
                if h.forced_k_pattern.is_empty() {
                    None
                } else {
                    Some(h.forced_k_pattern[s.test_step_idx % h.forced_k_pattern.len()].min(room))
                }
            });
            let (plan, is_forced) = match forced_k {
                Some(k) => (DraftPlan { k, is_probe: true }, true),
                None => (s.spec_policy.choose_draft_k(room), false),
            };
            if !is_forced
                && s.spec_policy.is_paused()
                && !s.dspark_paused_for_session
                && matches!(s.mtp_drafter.as_ref(), Some(MtpSessionDrafter::DSparkNpu(_)))
                && let Err(e) = pause_aux_drafter_for_session(s)
            {
                set_last_error(format!("NPU drafter pause step-link failed: {e}"));
                return AegonStatus::ErrHardwareFailed;
            }
            if plan.k > 0 {
                let mut flush_ms = 0.0;
                if !s.qwen_pending_tokens.is_empty() {
                    match flush_qwen_pending(s) {
                        Ok(ms) => {
                            flush_ms = ms;
                            s.spec_stats.draft_ms += ms;
                            s.decode_ms += ms;
                        }
                        Err(e) => {
                            set_last_error(format!("MTP pending commit flush failed: {e}"));
                            return AegonStatus::ErrHardwareFailed;
                        }
                    }
                }
                if !s.dspark_cpu_aux_buf.is_empty() {
                    match flush_dspark_cpu_aux(s) {
                        Ok((rows, ms)) => {
                            s.spec_stats.draft_ms += ms;
                            s.decode_ms += ms;
                            if rows <= 8 {
                                flush_ms += ms;
                            }
                        }
                        Err(e) => {
                            set_last_error(format!("DSpark CPU gathered aux flush failed: {e}"));
                            return AegonStatus::ErrHardwareFailed;
                        }
                    }
                }
                if !s.dflash_npu_aux_buf.is_empty() {
                    match flush_dflash_npu_aux(s) {
                        Ok((rows, ms)) => {
                            s.spec_stats.draft_ms += ms;
                            s.decode_ms += ms;
                            if rows <= 8 {
                                flush_ms += ms;
                            }
                        }
                        Err(e) => {
                            set_last_error(format!("DFlash NPU gathered aux flush failed: {e}"));
                            return AegonStatus::ErrHardwareFailed;
                        }
                    }
                }
                match s.mtp_drafter.as_mut() {
                    Some(MtpSessionDrafter::DSparkGpu(d)) if d.gathered_aux_rows() > 8 => {
                        let t_fl = Instant::now();
                        if let Err(e) = d.flush_gathered_aux() {
                            set_last_error(format!("DSpark GPU gathered aux flush failed: {e}"));
                            return AegonStatus::ErrHardwareFailed;
                        }
                        let fl_ms = t_fl.elapsed().as_secs_f64() * 1e3;
                        s.spec_stats.draft_ms += fl_ms;
                        s.decode_ms += fl_ms;
                    }
                    Some(MtpSessionDrafter::DFlashGpu(d)) if d.gathered_aux_rows() > 8 => {
                        let t_fl = Instant::now();
                        if let Err(e) = d.flush_gathered_aux() {
                            set_last_error(format!("DFlash GPU gathered aux flush failed: {e}"));
                            return AegonStatus::ErrHardwareFailed;
                        }
                        let fl_ms = t_fl.elapsed().as_secs_f64() * 1e3;
                        s.spec_stats.draft_ms += fl_ms;
                        s.decode_ms += fl_ms;
                    }
                    _ => {}
                }
                if matches!(s.mtp_drafter.as_ref(), Some(MtpSessionDrafter::DFlashNpu(_)))
                    && let Err(e) = s.inner.pause_dsp_step_link()
                {
                    set_last_error(format!("DFlash NPU draft step-link pause failed: {e}"));
                    return AegonStatus::ErrHardwareFailed;
                }
                let t_draft = Instant::now();
                let draft_res = s.mtp_drafter.as_mut().unwrap().draft_with_session(
                    &s.inner,
                    tok,
                    &s.last_hidden,
                    plan.k,
                    &mut s.draft_buf,
                    &mut s.draft_conf_buf,
                );
                let draft_ms = t_draft.elapsed().as_secs_f64() * 1e3;
                if let Err(e) = draft_res {
                    set_last_error(format!("MTP draft failed: {e}"));
                    return AegonStatus::ErrHardwareFailed;
                }
                s.spec_stats.draft_ms += draft_ms;
                s.decode_ms += draft_ms;
                if s.mtp_drafter.as_ref().unwrap().is_qwen35() {
                    qwen_step0_committed = true;
                }
                let drafted_k = s.draft_buf.len();
                static MTP_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *MTP_TRACE.get_or_init(|| {
                    std::env::var("AEGON_MTP_TRACE").ok().as_deref() == Some("1")
                }) {
                    eprintln!(
                        "[mtp-trace] pos={} tok={} req={} k={} ms={:.2} flush={:.2} draft={:?}",
                        s.inner.pos(),
                        tok,
                        plan.k,
                        drafted_k,
                        draft_ms,
                        flush_ms,
                        &s.draft_buf[..drafted_k],
                    );
                }
                let vk = if is_forced {
                    drafted_k
                } else {
                    s.spec_policy.select_verify_k(plan, &s.draft_conf_buf)
                };
                s.draft_buf.truncate(vk);
                s.draft_conf_buf.truncate(vk);
                if vk > 0 {
                    source = DraftSource::Mtp {
                        drafted_k,
                        draft_ms: draft_ms + flush_ms,
                    };
                } else {
                    post_draft_plain = Some((drafted_k, draft_ms + flush_ms));
                }
            }
        }

        if !s.draft_buf.is_empty()
            && let Some(ref hooks) = s.test_hooks
            && !hooks.corrupt_pos_pattern.is_empty()
            && let Some(pos_c) =
                hooks.corrupt_pos_pattern[s.test_step_idx % hooks.corrupt_pos_pattern.len()]
            && pos_c < s.draft_buf.len()
        {
            let vocab = s.inner.vocab_size() as u32;
            s.draft_buf[pos_c] = (s.draft_buf[pos_c].wrapping_add(1)) % vocab;
        }
    }
    s.test_step_idx = s.test_step_idx.wrapping_add(1);

    if !s.draft_buf.is_empty() {
        let mut pre_verify_flush_ms = 0.0;
        if !s.dspark_paused_for_session {
            match s.mtp_drafter.as_mut() {
                Some(MtpSessionDrafter::DSparkGpu(d)) => {
                    let t_fl = Instant::now();
                    if let Err(e) = d.stash_pending_aux() {
                        set_last_error(format!("DSpark GPU pending stash failed: {e}"));
                        return AegonStatus::ErrHardwareFailed;
                    }
                    let fl_ms = t_fl.elapsed().as_secs_f64() * 1e3;
                    pre_verify_flush_ms = fl_ms;
                    s.spec_stats.draft_ms += fl_ms;
                    s.decode_ms += fl_ms;
                }
                Some(MtpSessionDrafter::DFlashGpu(d)) => {
                    let t_fl = Instant::now();
                    if let Err(e) = d.stash_pending_aux() {
                        set_last_error(format!("DFlash GPU pending stash failed: {e}"));
                        return AegonStatus::ErrHardwareFailed;
                    }
                    let fl_ms = t_fl.elapsed().as_secs_f64() * 1e3;
                    pre_verify_flush_ms = fl_ms;
                    s.spec_stats.draft_ms += fl_ms;
                    s.decode_ms += fl_ms;
                }
                _ => {}
            }
        }
        s.inner.hint_draft_tokens(&s.draft_buf);
        let pos_before = s.inner.pos();
        let k = s.draft_buf.len();
        s.verify_batch_buf.clear();
        s.verify_batch_buf.push(tok);
        s.verify_batch_buf.extend_from_slice(&s.draft_buf);

        let t_ver = Instant::now();
        let use_greedy_fast =
            s.sampler.temperature <= 0.0 && s.inner.supports_greedy_verify_fast_path();
        let outcome = if use_greedy_fast {
            if let Err(e) = s
                .inner
                .forward_verify_argmax(&s.verify_batch_buf, &mut s.verify_ids_buf)
            {
                let status = backend_err_status(&e);
                set_last_error(e);
                return status;
            }
            let eos_ids = s.inner.eos_token_ids();
            verify_draft_ids_eos(&s.draft_buf, &s.verify_ids_buf[..k + 1], eos_ids)
        } else {
            if let Err(e) = s
                .inner
                .forward_verify_batch(&s.verify_batch_buf, &mut s.verify_logits_buf)
            {
                let status = backend_err_status(&e);
                set_last_error(e);
                return status;
            }
            let eos_ids = s.inner.eos_token_ids().to_vec();
            let logit_refs: Vec<&[f32]> = s.verify_logits_buf[..k + 1]
                .iter()
                .map(|v| v.as_slice())
                .collect();
            verify_draft_with_sampler_eos(&s.draft_buf, &logit_refs, &mut s.sampler, &eos_ids)
        };

        if let Err(e) = s
            .inner
            .commit_verify(s.verify_batch_buf.len(), outcome.keep_tokens)
        {
            set_last_error(e);
            return AegonStatus::ErrHardwareFailed;
        }
        let verify_ms = t_ver.elapsed().as_secs_f64() * 1e3;
        s.spec_stats.verify_ms += verify_ms;
        s.decode_ms += verify_ms;

        let hit_eos = s
            .inner
            .eos_token_ids()
            .contains(outcome.emitted.last().unwrap());

        let mut verify_sync_ms = 0.0;
        if let Some(active) = s
            .mtp_drafter
            .as_mut()
            .filter(|d| !(s.dspark_paused_for_session && d.uses_aux_taps()))
        {
            let t_sync = Instant::now();
            let acc = outcome.accepted_drafts;
            let sync_res: Result<(), String> = match &mut *active {
                MtpSessionDrafter::Gemma4(drafter) => {
                    let pos_after = pos_before + 1 + acc;
                    s.inner
                        .read_mtp_kv(pos_before, pos_after, &mut s.mtp_kv_slots)
                        .and_then(|()| {
                            drafter.push_kv_range(
                                pos_before,
                                pos_after,
                                &s.mtp_kv_slots.sliding_k,
                                &s.mtp_kv_slots.sliding_v,
                                &s.mtp_kv_slots.full_k,
                                &s.mtp_kv_slots.full_v,
                            )
                        })
                }
                MtpSessionDrafter::Gemma4Gpu(drafter) => {
                    drafter.set_kv_len(pos_before + 1 + acc);
                    Ok(())
                }
                MtpSessionDrafter::Gemma4Npu(drafter) => {
                    drafter.set_kv_len(pos_before + 1 + acc);
                    Ok(())
                }
                MtpSessionDrafter::DSpark(drafter) => {
                    let keep = outcome.keep_tokens;
                    if s.spec_policy.is_paused() || matches!(source, DraftSource::Ngram) {
                        if s.dspark_cpu_aux_buf.is_empty() {
                            s.dspark_cpu_aux_start = pos_before;
                        }
                        for j in 0..keep {
                            s.dspark_cpu_aux_buf
                                .extend_from_slice(s.inner.verify_aux_hidden(j));
                        }
                        Ok(())
                    } else {
                        s.mtp_commit_hiddens.clear();
                        for j in 0..keep {
                            s.mtp_commit_hiddens
                                .extend_from_slice(s.inner.verify_aux_hidden(j));
                        }
                        drafter.ingest_aux_context(pos_before, keep, &s.mtp_commit_hiddens)
                    }
                }
                MtpSessionDrafter::DSparkGpu(drafter) => s
                    .inner
                    .verify_aux_hidden_device()
                    .ok_or_else(|| {
                        "DSpark GPU drafter requires verify_aux_hidden_device()".to_string()
                    })
                    .and_then(|view| {
                        drafter.defer_device_aux(pos_before, outcome.keep_tokens, view)
                    }),
                MtpSessionDrafter::DSparkNpu(drafter) => {
                    let keep = outcome.keep_tokens;
                    if let Some(view) = s.inner.verify_aux_hidden_device()
                        && view.dtype == AuxHiddenDtype::F32
                        && view.rows >= keep
                        && view.handle != 0
                        && view.handle.saturating_add(view.byte_offset) <= u32::MAX as u64
                    {
                        drafter.ingest_aux_device(
                            pos_before,
                            keep,
                            view.handle + view.byte_offset,
                        )
                    } else {
                        s.mtp_commit_hiddens.clear();
                        for j in 0..keep {
                            s.mtp_commit_hiddens
                                .extend_from_slice(s.inner.verify_aux_hidden(j));
                        }
                        drafter.ingest_aux_context(pos_before, keep, &s.mtp_commit_hiddens)
                    }
                }
                MtpSessionDrafter::DFlash(drafter) => {
                    let keep = outcome.keep_tokens;
                    if s.spec_policy.is_paused() || matches!(source, DraftSource::Ngram) {
                        if s.dspark_cpu_aux_buf.is_empty() {
                            s.dspark_cpu_aux_start = pos_before;
                        }
                        for j in 0..keep {
                            s.dspark_cpu_aux_buf
                                .extend_from_slice(s.inner.verify_aux_hidden(j));
                        }
                        Ok(())
                    } else {
                        s.mtp_commit_hiddens.clear();
                        for j in 0..keep {
                            s.mtp_commit_hiddens
                                .extend_from_slice(s.inner.verify_aux_hidden(j));
                        }
                        drafter.ingest_aux_context(pos_before, keep, &s.mtp_commit_hiddens)
                    }
                }
                MtpSessionDrafter::DFlashGpu(drafter) => s
                    .inner
                    .verify_aux_hidden_device()
                    .ok_or_else(|| {
                        "DFlash GPU drafter requires verify_aux_hidden_device()".to_string()
                    })
                    .and_then(|view| {
                        drafter.defer_device_aux(pos_before, outcome.keep_tokens, view)
                    }),
                MtpSessionDrafter::DFlashNpu(drafter) => {
                    let keep = outcome.keep_tokens;
                    if matches!(source, DraftSource::Ngram)
                        || s.spec_policy.is_paused()
                        || !s.dflash_npu_aux_buf.is_empty()
                    {
                        gather_dflash_npu_aux_parts(
                            &mut s.inner,
                            drafter.as_mut(),
                            &mut s.dflash_npu_aux_start,
                            &mut s.dflash_npu_aux_buf,
                            pos_before,
                            keep,
                        )
                    } else {
                        s.inner.pause_dsp_step_link().and_then(|()| {
                            if let Some(view) = s.inner.verify_aux_hidden_device()
                                && view.dtype == AuxHiddenDtype::F32
                                && view.rows >= keep
                                && view.handle != 0
                                && view.handle.saturating_add(view.byte_offset) <= u32::MAX as u64
                            {
                                drafter.ingest_aux_device(
                                    pos_before,
                                    keep,
                                    view.handle + view.byte_offset,
                                )
                            } else {
                                s.mtp_commit_hiddens.clear();
                                for j in 0..keep {
                                    s.mtp_commit_hiddens
                                        .extend_from_slice(s.inner.verify_aux_hidden(j));
                                }
                                drafter.ingest_aux_context(pos_before, keep, &s.mtp_commit_hiddens)
                            }
                        })
                    }
                }
                MtpSessionDrafter::Qwen35(_)
                | MtpSessionDrafter::Qwen35Gpu(_)
                | MtpSessionDrafter::Qwen35Npu(_) => {
                    if !qwen_step0_committed {
                        s.qwen_pending_tokens.push(tok);
                        s.qwen_pending_hiddens.extend_from_slice(&s.last_hidden);
                    }
                    for j in 0..acc {
                        s.qwen_pending_tokens.push(s.draft_buf[j]);
                        s.qwen_pending_hiddens
                            .extend_from_slice(s.inner.verify_hidden(j));
                    }
                    Ok(())
                }
            };
            if let Err(e) = sync_res {
                set_last_error(format!("MTP verify sync failed: {e}"));
                return AegonStatus::ErrHardwareFailed;
            }
            if !active.uses_aux_taps() {
                let vh_last = s.inner.verify_hidden(acc);
                s.last_hidden.clear();
                s.last_hidden.extend_from_slice(vh_last);
            }
            let sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
            verify_sync_ms = sync_ms;
            s.spec_stats.draft_ms += sync_ms;
            s.decode_ms += sync_ms;
        }

        match source {
            DraftSource::Ngram => {
                s.drafter.record_verify_outcome(k, outcome.accepted_drafts);
                s.spec_stats.ngram_rounds += 1;
                s.spec_stats.ngram_drafted += k as u64;
                s.spec_stats.ngram_accepted += outcome.accepted_drafts as u64;
                if s.mtp_drafter.is_some() {
                    s.spec_policy.record_ngram_verify(
                        k,
                        verify_ms,
                        outcome.accepted_drafts,
                        hit_eos,
                    );
                }
            }
            DraftSource::Mtp {
                drafted_k,
                draft_ms,
            } => {
                for _ in 0..outcome.emitted.len() {
                    s.drafter.on_normal_step();
                }
                s.spec_stats.mtp_rounds += 1;
                s.spec_stats.mtp_drafted += k as u64;
                s.spec_stats.mtp_accepted += outcome.accepted_drafts as u64;
                s.spec_policy.record_mtp_verify(
                    drafted_k,
                    draft_ms + pre_verify_flush_ms + verify_sync_ms,
                    k,
                    verify_ms,
                    outcome.accepted_drafts,
                    &s.draft_conf_buf[..k],
                    hit_eos,
                );
            }
            DraftSource::None => unreachable!(),
        }

        let first = outcome.emitted[0];
        let last_unfed = *outcome.emitted.last().unwrap();
        s.drafter.extend_tokens(&outcome.emitted);
        for &t in &outcome.emitted[1..] {
            s.pending_tokens.push_back(t);
        }
        s.last_token = Some(last_unfed);
        s.last_token_emitted = false;
        s.decode_tokens += 1;
        *out_next_token = first as i32;
        return AegonStatus::Ok;
    }

    let mut plain_flush_ms = 0.0;
    if !s.dspark_paused_for_session {
        match s.mtp_drafter.as_mut() {
            Some(MtpSessionDrafter::DSparkGpu(d)) => {
                let t_fl = Instant::now();
                if let Err(e) = d.stash_pending_aux() {
                    set_last_error(format!("DSpark GPU pending stash failed: {e}"));
                    return AegonStatus::ErrHardwareFailed;
                }
                let fl_ms = t_fl.elapsed().as_secs_f64() * 1e3;
                plain_flush_ms = fl_ms;
                s.spec_stats.draft_ms += fl_ms;
                s.decode_ms += fl_ms;
            }
            Some(MtpSessionDrafter::DFlashGpu(d)) => {
                let t_fl = Instant::now();
                if let Err(e) = d.stash_pending_aux() {
                    set_last_error(format!("DFlash GPU pending stash failed: {e}"));
                    return AegonStatus::ErrHardwareFailed;
                }
                let fl_ms = t_fl.elapsed().as_secs_f64() * 1e3;
                plain_flush_ms = fl_ms;
                s.spec_stats.draft_ms += fl_ms;
                s.decode_ms += fl_ms;
            }
            _ => {}
        }
    }
    let pos_before = s.inner.pos();
    let t_plain = Instant::now();
    let next = if s.sampler.temperature <= 0.0 && s.inner.supports_greedy_token_fast_path() {
        match s.inner.forward_token_argmax(tok) {
            Ok(id) => id,
            Err(e) => {
                let status = backend_err_status(&e);
                set_last_error(e);
                return status;
            }
        }
    } else {
        if let Err(e) = s.inner.forward_token(tok, true) {
            let status = backend_err_status(&e);
            set_last_error(e);
            return status;
        }
        s.sampler.sample(s.inner.logits())
    };
    let plain_ms = t_plain.elapsed().as_secs_f64() * 1e3;
    s.spec_stats.plain_steps += 1;
    s.spec_stats.plain_ms += plain_ms;
    s.decode_ms += plain_ms;

    if let Some(active) = s.mtp_drafter.as_mut() {
        let mut sync_ms = 0.0;
        let skip_dspark_sync = s.dspark_paused_for_session && active.uses_aux_taps();
        if !skip_dspark_sync {
            let t_sync = Instant::now();
            let sync_res: Result<(), String> = match &mut *active {
                MtpSessionDrafter::Gemma4(drafter) => s
                    .inner
                    .read_mtp_kv(pos_before, pos_before + 1, &mut s.mtp_kv_slots)
                    .and_then(|()| {
                        drafter.push_kv_range(
                            pos_before,
                            pos_before + 1,
                            &s.mtp_kv_slots.sliding_k,
                            &s.mtp_kv_slots.sliding_v,
                            &s.mtp_kv_slots.full_k,
                            &s.mtp_kv_slots.full_v,
                        )
                    }),
                MtpSessionDrafter::Gemma4Gpu(drafter) => {
                    drafter.set_kv_len(pos_before + 1);
                    Ok(())
                }
                MtpSessionDrafter::Gemma4Npu(drafter) => {
                    drafter.set_kv_len(pos_before + 1);
                    Ok(())
                }
                MtpSessionDrafter::DSpark(_) | MtpSessionDrafter::DFlash(_) => {
                    if s.dspark_cpu_aux_buf.is_empty() {
                        s.dspark_cpu_aux_start = pos_before;
                    }
                    s.dspark_cpu_aux_buf
                        .extend_from_slice(s.inner.verify_aux_hidden(0));
                    Ok(())
                }
                MtpSessionDrafter::DSparkGpu(drafter) => s
                    .inner
                    .verify_aux_hidden_device()
                    .ok_or_else(|| {
                        "DSpark GPU drafter requires verify_aux_hidden_device()".to_string()
                    })
                    .and_then(|view| drafter.defer_device_aux(pos_before, 1, view)),
                MtpSessionDrafter::DFlashGpu(drafter) => s
                    .inner
                    .verify_aux_hidden_device()
                    .ok_or_else(|| {
                        "DFlash GPU drafter requires verify_aux_hidden_device()".to_string()
                    })
                    .and_then(|view| drafter.defer_device_aux(pos_before, 1, view)),
                MtpSessionDrafter::DFlashNpu(drafter) => gather_dflash_npu_aux_parts(
                    &mut s.inner,
                    drafter.as_mut(),
                    &mut s.dflash_npu_aux_start,
                    &mut s.dflash_npu_aux_buf,
                    pos_before,
                    1,
                ),
                MtpSessionDrafter::DSparkNpu(drafter) => {
                    if let Some(view) = s.inner.verify_aux_hidden_device()
                        && view.dtype == AuxHiddenDtype::F32
                        && view.rows >= 1
                        && view.handle != 0
                        && view.handle.saturating_add(view.byte_offset) <= u32::MAX as u64
                    {
                        drafter.ingest_aux_device(pos_before, 1, view.handle + view.byte_offset)
                    } else {
                        let aux0 = s.inner.verify_aux_hidden(0);
                        drafter.ingest_aux_context(pos_before, 1, aux0)
                    }
                }
                MtpSessionDrafter::Qwen35(_)
                | MtpSessionDrafter::Qwen35Gpu(_)
                | MtpSessionDrafter::Qwen35Npu(_) => {
                    if !qwen_step0_committed {
                        s.qwen_pending_tokens.push(tok);
                        s.qwen_pending_hiddens.extend_from_slice(&s.last_hidden);
                    }
                    Ok(())
                }
            };
            if let Err(e) = sync_res {
                set_last_error(format!("MTP plain sync failed: {e}"));
                return AegonStatus::ErrHardwareFailed;
            }
            if !active.uses_aux_taps() {
                let vh0 = s.inner.verify_hidden(0);
                s.last_hidden.clear();
                s.last_hidden.extend_from_slice(vh0);
            }
            sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;
            s.spec_stats.draft_ms += sync_ms;
            s.decode_ms += sync_ms;
        }

        if let Some((drafted_k, draft_ms)) = post_draft_plain {
            s.spec_policy
                .record_draft_then_plain(drafted_k, draft_ms + plain_flush_ms + sync_ms, plain_ms);
        } else {
            s.spec_policy.record_plain(plain_ms);
        }
    }

    s.decode_tokens += 1;
    s.last_token = Some(next);
    s.last_token_emitted = false;
    s.drafter.on_normal_step();
    s.drafter.push_token(next);
    *out_next_token = next as i32;
    AegonStatus::Ok
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_prefill(
    session: *mut AegonSession,
    tokens: *const i32,
    count: usize,
) -> AegonStatus {
    ffi_status_guard("aegon_session_prefill", AegonStatus::ErrInternal, || {
        if session.is_null() || (count > 0 && tokens.is_null()) || !valid_slice_len::<i32>(count) {
            set_last_error("invalid argument to aegon_session_prefill");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `session` is non-null.
        let s = unsafe { &mut *session };
        let coord = Arc::clone(&s.coord);
        let job_id = coord.resolve_job_id(0);
        let _job_guard = match coord.begin_job(job_id) {
            Ok(g) => g,
            Err(st) => return st,
        };
        let npu_wait_ms = s.npu_wait_ms;
        let guard = NpuYieldGuard(s);
        let s = &mut *guard.0;
        let mut toks = Vec::new();
        if count > 0 {
            // SAFETY: `tokens` is non-null and `count` was validated above.
            let raw = unsafe { std::slice::from_raw_parts(tokens, count) };
            if toks.try_reserve_exact(count).is_err() {
                set_last_error("out of memory in aegon_session_prefill");
                return AegonStatus::ErrOutOfMemory;
            }
            for (i, &t) in raw.iter().enumerate() {
                if t < 0 {
                    set_last_error(format!(
                        "negative token id {t} at index {i} in aegon_session_prefill"
                    ));
                    return AegonStatus::ErrInput;
                }
                toks.push(t as u32);
            }
        }
        with_npu_wait_ms(npu_wait_ms, || {
            with_npu_lease_observer(
                |notice| match notice {
                    NpuLeaseNotice::Waiting => coord.emit_waiting(job_id),
                    NpuLeaseNotice::DroppedHang | NpuLeaseNotice::DroppedBroken => {
                        coord.mark_npu_dropped(job_id)
                    }
                    NpuLeaseNotice::WaitedMs(_) => {}
                },
                || {
                    if toks.is_empty() {
                        run_prefill(s, &[])
                    } else {
                        run_prefill(s, &[PrefillSpan::Tokens(&toks)])
                    }
                },
            )
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_decode_step(
    session: *mut AegonSession,
    out_next_token: *mut i32,
) -> AegonStatus {
    ffi_status_guard("aegon_session_decode_step", AegonStatus::ErrInternal, || {
        if session.is_null() || out_next_token.is_null() {
            set_last_error("invalid argument to aegon_session_decode_step");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `session` is non-null.
        let s = unsafe { &mut *session };
        let coord = Arc::clone(&s.coord);
        let job_id = coord.resolve_job_id(0);
        let _job_guard = match coord.begin_job(job_id) {
            Ok(g) => g,
            Err(st) => return st,
        };
        let npu_wait_ms = s.npu_wait_ms;
        s.inner.wait_prewarm_if_pending();
        let mut next = 0i32;
        let st = with_npu_wait_ms(npu_wait_ms, || {
            with_npu_lease_observer(
                |notice| match notice {
                    NpuLeaseNotice::Waiting => coord.emit_waiting(job_id),
                    NpuLeaseNotice::DroppedHang | NpuLeaseNotice::DroppedBroken => {
                        coord.mark_npu_dropped(job_id)
                    }
                    NpuLeaseNotice::WaitedMs(_) => {}
                },
                || decode_step_inner(s, &mut next, usize::MAX),
            )
        });
        if st == AegonStatus::Ok {
            // SAFETY: `out_next_token` is non-null.
            unsafe { *out_next_token = next };
            if s.inner.eos_token_ids().contains(&(next as u32)) {
                s.inner.yield_npu();
            }
        } else {
            s.inner.yield_npu();
        }
        st
    })
}
