use super::*;

pub(super) struct NpuYieldGuard<'a>(pub(super) &'a mut AegonSession);

impl Drop for NpuYieldGuard<'_> {
    fn drop(&mut self) {
        self.0.inner.yield_npu();
    }
}

pub(super) unsafe fn prefill_multimodal_inner(
    s: &mut AegonSession,
    prompt: *const c_char,
    prompt_len: usize,
    images: *const AegonImage,
    image_count: usize,
) -> AegonStatus {
    if (prompt_len > 0 && prompt.is_null())
        || (image_count > 0 && images.is_null())
        || !valid_slice_len::<u8>(prompt_len)
        || !valid_slice_len::<AegonImage>(image_count)
    {
        set_last_error("invalid argument to prefill");
        return AegonStatus::ErrInvalidUse;
    }
    let bytes = if prompt_len == 0 {
        &[][..]
    } else {
        // SAFETY: `prompt` is non-null and `prompt_len` was validated above.
        unsafe { std::slice::from_raw_parts(prompt.cast::<u8>(), prompt_len) }
    };
    let prompt = String::from_utf8_lossy(bytes);
    let add_bos = s.inner.pos() == 0;
    if image_count == 0 {
        let ids = s.inner.tokenizer().encode(&prompt, add_bos);
        return if ids.is_empty() {
            AegonStatus::Ok
        } else {
            run_prefill(s, &[PrefillSpan::Tokens(&ids)])
        };
    }
    if !s.inner.supports_prefill_spans() {
        set_last_error("this model does not accept images");
        return AegonStatus::ErrInput;
    }
    let Some(vision) = s.vision.clone() else {
        set_last_error("this model file has no vision encoder");
        return AegonStatus::ErrInput;
    };
    let text = match vision.tokenize_around_images(
        s.inner.tokenizer(),
        &prompt,
        image_count,
        add_bos,
    ) {
        Ok(t) => t,
        Err(e) => {
            set_last_error(e);
            return AegonStatus::ErrInput;
        }
    };
    let mut views = Vec::new();
    if views.try_reserve_exact(image_count).is_err() {
        set_last_error("out of memory in multimodal prefill");
        return AegonStatus::ErrOutOfMemory;
    }
    // SAFETY: `images` is non-null and `image_count` was validated above.
    for (i, img) in unsafe { std::slice::from_raw_parts(images, image_count) }
        .iter()
        .enumerate()
    {
        if img.struct_size != 0 && img.struct_size < std::mem::size_of::<AegonImage>() {
            set_last_error(format!("image {i} has invalid struct_size {}", img.struct_size));
            return AegonStatus::ErrInvalidUse;
        }
        let Some(row) = (img.width as usize).checked_mul(3) else {
            set_last_error(format!("image {i} width overflows row byte count"));
            return AegonStatus::ErrInput;
        };
        let stride = if img.stride == 0 { row } else { img.stride as usize };
        if stride < row {
            set_last_error(format!("image {i} stride {stride} is smaller than row {row}"));
            return AegonStatus::ErrInput;
        }
        let len = stride
            .checked_mul(img.height as usize)
            .filter(|&n| n <= isize::MAX as usize);
        let (Some(len), false) = (len, img.rgb.is_null()) else {
            set_last_error(format!("image {i} has no pixels or an invalid size"));
            return AegonStatus::ErrInput;
        };
        let len = len.saturating_sub(stride.saturating_sub(row));
        // SAFETY: caller guarantees `img.rgb` has at least `len` readable bytes.
        let rgb = unsafe { std::slice::from_raw_parts(img.rgb, len) };
        match RgbImage::new(rgb, img.width as usize, img.height as usize, stride) {
            Ok(v) => {
                views.push((v, (img.max_tokens > 0).then_some(img.max_tokens as usize)))
            }
            Err(e) => {
                set_last_error(e);
                return AegonStatus::ErrInput;
            }
        }
    }
    let mut delta = VisionTotals {
        route: s.vision_totals.route,
        ..VisionTotals::default()
    };
    let embeds = match vision.encode(&views, &mut delta) {
        Ok(e) => e,
        Err(e) => {
            s.vision_totals.load_ms += delta.load_ms;
            set_last_error(e);
            return AegonStatus::ErrHardwareFailed;
        }
    };
    s.vision_totals.load_ms += delta.load_ms;
    let st = run_prefill(s, &interleave(&text, &embeds));
    if st == AegonStatus::Ok {
        s.vision_totals.images += delta.images;
        s.vision_totals.image_tokens += delta.image_tokens;
        s.vision_totals.encode_ms += delta.encode_ms;
        s.vision_totals.route = delta.route;
    }
    st
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_prefill_multimodal(
    session: *mut AegonSession,
    prompt: *const c_char,
    prompt_len: usize,
    images: *const AegonImage,
    image_count: usize,
) -> AegonStatus {
    ffi_status_guard(
        "aegon_session_prefill_multimodal",
        AegonStatus::ErrInternal,
        || {
            if session.is_null() {
                set_last_error("null session argument to aegon_session_prefill_multimodal");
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
            with_npu_wait_ms(npu_wait_ms, || {
                with_npu_lease_observer(
                    |notice| match notice {
                        NpuLeaseNotice::Waiting => coord.emit_waiting(job_id),
                        NpuLeaseNotice::DroppedHang | NpuLeaseNotice::DroppedBroken => {
                            coord.mark_npu_dropped(job_id)
                        }
                        NpuLeaseNotice::WaitedMs(_) => {}
                    },
                    || unsafe {
                        prefill_multimodal_inner(guard.0, prompt, prompt_len, images, image_count)
                    },
                )
            })
        },
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_get_vision_stats(
    session: *const AegonSession,
    out_stats: *mut AegonVisionStats,
) -> AegonStatus {
    ffi_status_guard("aegon_session_get_vision_stats", AegonStatus::ErrInternal, || {
        if session.is_null() || out_stats.is_null() {
            set_last_error("null argument to aegon_session_get_vision_stats");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `session` and `out_stats` are non-null.
        let v = unsafe { &*session }.vision_totals;
        // SAFETY: `out_stats` starts with `struct_size`.
        let caller_size = unsafe { *out_stats.cast::<usize>() };
        let stats = AegonVisionStats {
            struct_size: std::mem::size_of::<AegonVisionStats>(),
            images: v.images,
            image_tokens: v.image_tokens,
            encode_ms: v.encode_ms,
            load_ms: v.load_ms,
            encoder_route: v.route,
        };
        // SAFETY: `out_stats` points to caller buffer.
        unsafe { write_versioned_struct(out_stats, caller_size, stats) };
        AegonStatus::Ok
    })
}

// SAFETY: caller holds the parent engine's `JobGuard` and passes valid pointers in `params` and `out`.
pub(super) unsafe fn run_generate_locked(
    s: &mut AegonSession,
    job_id: i64,
    params: &AegonGenerateParams,
    out: *mut AegonResult,
) -> AegonStatus {
    let job_start = Instant::now();
    let prefill_tokens_before = s.prefill_tokens;
    let prefill_ms_before = s.prefill_ms;
    let decode_tokens_before = s.decode_tokens;
    let decode_ms_before = s.decode_ms;

    let coord = Arc::clone(&s.coord);
    let npu_wait_ms = s.npu_wait_ms;
    let mut hardware_wait_ms = 0.0f64;
    let mut first_output_ms: Option<f64> = None;
    let mut emitted_tokens = 0u32;
    let mut stopped = false;

    let write_result = |s: &AegonSession,
                        hardware_wait_ms: f64,
                        first_output_ms: Option<f64>,
                        emitted_tokens: u32,
                        stopped: bool| {
        if !out.is_null() {
            let total_ms = job_start.elapsed().as_secs_f64() * 1e3;
            let effective_first_ms = if emitted_tokens <= 1 {
                total_ms
            } else {
                first_output_ms.unwrap_or(total_ms)
            };
            // SAFETY: `out` starts with `struct_size`.
            let caller_size = unsafe { *out.cast::<usize>() };
            let res = AegonResult {
                struct_size: std::mem::size_of::<AegonResult>(),
                job: job_id,
                route: s.active_route,
                fell_back: 0,
                fallback_reason: AegonHardwareReason::None,
                hardware_wait_ms,
                first_output_ms: effective_first_ms,
                total_ms,
                stopped: stopped as i32,
                prefill_tokens: s.prefill_tokens.saturating_sub(prefill_tokens_before),
                prefill_ms: (s.prefill_ms - prefill_ms_before).max(0.0),
                decode_tokens: s.decode_tokens.saturating_sub(decode_tokens_before),
                decode_ms: (s.decode_ms - decode_ms_before).max(0.0),
                vtcm_bytes: s.vtcm_bytes,
            };
            // SAFETY: `out` points to caller's `aegon_result` buffer.
            unsafe { write_versioned_struct(out, caller_size, res) };
        }
    };

    let guard = NpuYieldGuard(s);
    let s = &mut *guard.0;

    if let Err(st) = coord.safe_point(|| s.inner.force_yield_npu()) {
        return st;
    }

    let st = with_npu_wait_ms(npu_wait_ms, || {
        with_npu_lease_observer(
            |notice| match notice {
                NpuLeaseNotice::Waiting => coord.emit_waiting(job_id),
                NpuLeaseNotice::WaitedMs(ms) => hardware_wait_ms += ms,
                NpuLeaseNotice::DroppedHang | NpuLeaseNotice::DroppedBroken => {
                    coord.mark_npu_dropped(job_id)
                }
            },
            || unsafe {
                prefill_multimodal_inner(
                    s,
                    params.prompt,
                    params.prompt_len,
                    params.images,
                    params.image_count,
                )
            },
        )
    });
    if st != AegonStatus::Ok {
        return st;
    }
    if params.max_new_tokens == 0 {
        write_result(s, hardware_wait_ms, first_output_ms, emitted_tokens, false);
        return AegonStatus::Ok;
    }

    let eos_ids = s.inner.eos_token_ids().to_vec();
    let mut cur = match s.last_token {
        Some(t) => t,
        None => {
            write_result(s, hardware_wait_ms, first_output_ms, emitted_tokens, false);
            return AegonStatus::Ok;
        }
    };
    if params.prompt_len == 0 && params.image_count == 0 && s.inner.pos() > 0 && s.last_token_emitted {
        if s.pending_tokens.is_empty() && eos_ids.contains(&cur) {
            write_result(s, hardware_wait_ms, first_output_ms, emitted_tokens, false);
            return AegonStatus::Ok;
        }
        if let Err(st) = coord.safe_point(|| s.inner.force_yield_npu()) {
            return st;
        }
        let mut next_i32 = 0i32;
        let st = with_npu_wait_ms(npu_wait_ms, || {
            with_npu_lease_observer(
                |notice| match notice {
                    NpuLeaseNotice::Waiting => coord.emit_waiting(job_id),
                    NpuLeaseNotice::WaitedMs(ms) => hardware_wait_ms += ms,
                    NpuLeaseNotice::DroppedHang | NpuLeaseNotice::DroppedBroken => {
                        coord.mark_npu_dropped(job_id)
                    }
                },
                || decode_step_inner(s, &mut next_i32, params.max_new_tokens as usize),
            )
        });
        if st != AegonStatus::Ok {
            return st;
        }
        cur = next_i32 as u32;
    }

    for step in 0..params.max_new_tokens {
        if let Err(st) = coord.safe_point(|| s.inner.force_yield_npu()) {
            return st;
        }
        if eos_ids.contains(&cur) {
            s.last_token_emitted = true;
            break;
        }
        s.last_token_emitted = true;
        emitted_tokens = emitted_tokens.saturating_add(1);
        if first_output_ms.is_none() {
            first_output_ms = Some(job_start.elapsed().as_secs_f64() * 1e3);
        }
        if let Some(f) = params.listener {
            let piece = s.inner.tokenizer().decode_token(cur);
            let _listener_scope = ListenerScopeGuard::enter(coord.id());
            // SAFETY: `f` and `listener_user` were provided by the caller for this call.
            let cont = unsafe {
                f(
                    cur as i32,
                    piece.as_ptr().cast(),
                    piece.len(),
                    params.listener_user,
                )
            };
            drop(_listener_scope);
            if cont == 0 {
                stopped = true;
                break;
            }
        }
        if let Err(st) = coord.safe_point(|| s.inner.force_yield_npu()) {
            return st;
        }
        if step + 1 == params.max_new_tokens {
            break;
        }
        let remaining_calls = (params.max_new_tokens as usize - 1) - (step as usize);
        let mut next_i32 = 0i32;
        let st = with_npu_wait_ms(npu_wait_ms, || {
            with_npu_lease_observer(
                |notice| match notice {
                    NpuLeaseNotice::Waiting => coord.emit_waiting(job_id),
                    NpuLeaseNotice::WaitedMs(ms) => hardware_wait_ms += ms,
                    NpuLeaseNotice::DroppedHang | NpuLeaseNotice::DroppedBroken => {
                        coord.mark_npu_dropped(job_id)
                    }
                },
                || decode_step_inner(s, &mut next_i32, remaining_calls),
            )
        });
        if st != AegonStatus::Ok {
            return st;
        }
        cur = next_i32 as u32;
    }

    write_result(s, hardware_wait_ms, first_output_ms, emitted_tokens, stopped);
    AegonStatus::Ok
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_generate(
    session: *mut AegonSession,
    p: *const AegonGenerateParams,
    out: *mut AegonResult,
) -> AegonStatus {
    ffi_status_guard("aegon_session_generate", AegonStatus::ErrInternal, || {
        if session.is_null() || p.is_null() {
            set_last_error("null argument to aegon_session_generate");
            return AegonStatus::ErrInvalidUse;
        }
        // SAFETY: `p` is non-null and validated via `struct_size`.
        let params = match unsafe { read_versioned_struct(p) } {
            Ok(v) => v,
            Err(msg) => {
                set_last_error(format!("invalid aegon_generate_params: {msg}"));
                return AegonStatus::ErrInvalidUse;
            }
        };
        // SAFETY: `session` is non-null.
        let s = unsafe { &mut *session };
        let coord = Arc::clone(&s.coord);
        let job_id = coord.resolve_job_id(params.job);
        let _job_guard = match coord.begin_job(job_id) {
            Ok(g) => g,
            Err(st) => return st,
        };
        // SAFETY: caller holds `JobGuard` and `params`/`out` were validated.
        unsafe { run_generate_locked(s, job_id, &params, out) }
    })
}
