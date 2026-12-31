use super::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AegonImage {
    pub rgb: *const u8,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub max_tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AegonVisionStats {
    pub images: u32,
    pub image_tokens: u32,
    pub encode_ms: f64,
    pub load_ms: f64,
    pub encoder_backend: AegonBackend,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<AegonImage>() == 24, "aegon_image_t size must be 24 on LP64");
    assert!(std::mem::align_of::<AegonImage>() == 8, "aegon_image_t align must be 8 on LP64");
    assert!(std::mem::offset_of!(AegonImage, rgb) == 0, "aegon_image_t.rgb offset");
    assert!(std::mem::offset_of!(AegonImage, width) == 8, "aegon_image_t.width offset");
    assert!(std::mem::offset_of!(AegonImage, height) == 12, "aegon_image_t.height offset");
    assert!(std::mem::offset_of!(AegonImage, stride) == 16, "aegon_image_t.stride offset");
    assert!(std::mem::offset_of!(AegonImage, max_tokens) == 20, "aegon_image_t.max_tokens offset");

    assert!(std::mem::size_of::<AegonVisionStats>() == 32, "aegon_vision_stats_t size must be 32 on LP64");
    assert!(std::mem::align_of::<AegonVisionStats>() == 8, "aegon_vision_stats_t align must be 8 on LP64");
    assert!(std::mem::offset_of!(AegonVisionStats, images) == 0, "aegon_vision_stats_t.images offset");
    assert!(std::mem::offset_of!(AegonVisionStats, image_tokens) == 4, "aegon_vision_stats_t.image_tokens offset");
    assert!(std::mem::offset_of!(AegonVisionStats, encode_ms) == 8, "aegon_vision_stats_t.encode_ms offset");
    assert!(std::mem::offset_of!(AegonVisionStats, load_ms) == 16, "aegon_vision_stats_t.load_ms offset");
    assert!(std::mem::offset_of!(AegonVisionStats, encoder_backend) == 24, "aegon_vision_stats_t.encoder_backend offset");
};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_model_has_vision(model: *const AegonModel) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (!model.is_null() && unsafe { &*model }.vision.is_some()) as i32
    }))
    .unwrap_or(0)
}

pub(super) struct NpuYieldGuard<'a>(pub(super) &'a mut AegonSession);

impl Drop for NpuYieldGuard<'_> {
    fn drop(&mut self) {
        self.0.inner.yield_npu();
    }
}

unsafe fn prefill_multimodal_inner(
    s: &mut AegonSession,
    prompt: *const c_char,
    prompt_len: usize,
    images: *const AegonImage,
    image_count: usize,
) -> AegonStatus {
    if prompt.is_null()
        || (image_count > 0 && images.is_null())
        || !valid_slice_len::<u8>(prompt_len)
        || !valid_slice_len::<AegonImage>(image_count)
    {
        set_last_error("invalid argument to aegon_session_prefill_multimodal");
        return AegonStatus::ErrInvalidArg;
    }
    let bytes = unsafe { std::slice::from_raw_parts(prompt.cast::<u8>(), prompt_len) };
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
        return AegonStatus::ErrInvalidArg;
    }
    let Some(vision) = s.vision.clone() else {
        set_last_error("this model file has no vision encoder");
        return AegonStatus::ErrInvalidArg;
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
            return AegonStatus::ErrInvalidArg;
        }
    };
    let mut views = Vec::new();
    if views.try_reserve_exact(image_count).is_err() {
        set_last_error("out of memory in aegon_session_prefill_multimodal");
        return AegonStatus::ErrOom;
    }
    for (i, img) in unsafe { std::slice::from_raw_parts(images, image_count) }
        .iter()
        .enumerate()
    {
        let Some(row) = (img.width as usize).checked_mul(3) else {
            set_last_error(format!("image {i} width overflows row byte count"));
            return AegonStatus::ErrInvalidArg;
        };
        let stride = if img.stride == 0 { row } else { img.stride as usize };
        if stride < row {
            set_last_error(format!("image {i} stride {stride} is smaller than row {row}"));
            return AegonStatus::ErrInvalidArg;
        }
        let len = stride
            .checked_mul(img.height as usize)
            .filter(|&n| n <= isize::MAX as usize);
        let (Some(len), false) = (len, img.rgb.is_null()) else {
            set_last_error(format!("image {i} has no pixels or an invalid size"));
            return AegonStatus::ErrInvalidArg;
        };
        let len = len.saturating_sub(stride.saturating_sub(row));
        let rgb = unsafe { std::slice::from_raw_parts(img.rgb, len) };
        match RgbImage::new(rgb, img.width as usize, img.height as usize, stride) {
            Ok(v) => {
                views.push((v, (img.max_tokens > 0).then_some(img.max_tokens as usize)))
            }
            Err(e) => {
                set_last_error(e);
                return AegonStatus::ErrInvalidArg;
            }
        }
    }
    let mut delta = VisionTotals {
        backend: s.vision_totals.backend,
        ..VisionTotals::default()
    };
    let embeds = match vision.encode(&views, &mut delta) {
        Ok(e) => e,
        Err(e) => {
            s.vision_totals.load_ms += delta.load_ms;
            set_last_error(e);
            return AegonStatus::ErrBackend;
        }
    };
    s.vision_totals.load_ms += delta.load_ms;
    let st = run_prefill(s, &interleave(&text, &embeds));
    if st == AegonStatus::Ok {
        s.vision_totals.images += delta.images;
        s.vision_totals.image_tokens += delta.image_tokens;
        s.vision_totals.encode_ms += delta.encode_ms;
        s.vision_totals.backend = delta.backend;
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
        AegonStatus::ErrBackend,
        || {
            if session.is_null() {
                set_last_error("invalid argument to aegon_session_prefill_multimodal");
                return AegonStatus::ErrInvalidArg;
            }
            let guard = NpuYieldGuard(unsafe { &mut *session });
            unsafe { prefill_multimodal_inner(guard.0, prompt, prompt_len, images, image_count) }
        },
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_session_get_vision_stats(
    session: *const AegonSession,
    out_stats: *mut AegonVisionStats,
) -> AegonStatus {
    ffi_status_guard("aegon_session_get_vision_stats", AegonStatus::ErrBackend, || {
        if session.is_null() || out_stats.is_null() {
            return AegonStatus::ErrInvalidArg;
        }
        let v = unsafe { &*session }.vision_totals;
        unsafe {
            *out_stats = AegonVisionStats {
                images: v.images,
                image_tokens: v.image_tokens,
                encode_ms: v.encode_ms,
                load_ms: v.load_ms,
                encoder_backend: v.backend,
            }
        };
        AegonStatus::Ok
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn aegon_generate_multimodal(
    session: *mut AegonSession,
    prompt: *const c_char,
    prompt_len: usize,
    images: *const AegonImage,
    image_count: usize,
    max_new_tokens: u32,
    cb: AegonTokenCb,
    user_data: *mut c_void,
) -> AegonStatus {
    ffi_status_guard("aegon_generate_multimodal", AegonStatus::ErrBackend, || {
        if session.is_null() {
            set_last_error("invalid argument to aegon_generate_multimodal");
            return AegonStatus::ErrInvalidArg;
        }
        let guard = NpuYieldGuard(unsafe { &mut *session });
        let s = &mut *guard.0;
        let st = unsafe {
            prefill_multimodal_inner(s, prompt, prompt_len, images, image_count)
        };
        if st != AegonStatus::Ok {
            return st;
        }
        if max_new_tokens == 0 {
            return AegonStatus::Ok;
        }

        let eos_ids = s.inner.eos_token_ids().to_vec();
        let mut cur = match s.last_token {
            Some(t) => t,
            None => return AegonStatus::Ok,
        };
        if prompt_len == 0 && image_count == 0 && s.inner.pos() > 0 && s.last_token_emitted {
            if s.pending_tokens.is_empty() && eos_ids.contains(&cur) {
                return AegonStatus::Ok;
            }
            let mut next_i32 = 0i32;
            let st = decode_step_inner(s, &mut next_i32, max_new_tokens as usize);
            if st != AegonStatus::Ok {
                return st;
            }
            cur = next_i32 as u32;
        }

        for step in 0..max_new_tokens {
            if eos_ids.contains(&cur) {
                s.last_token_emitted = true;
                break;
            }
            s.last_token_emitted = true;
            if let Some(f) = cb {
                let piece = s.inner.tokenizer().decode_token(cur);
                let stop =
                    unsafe { f(cur as i32, piece.as_ptr().cast(), piece.len(), user_data) };
                if stop != 0 {
                    break;
                }
            }
            if step + 1 == max_new_tokens {
                break;
            }
            let remaining_calls = (max_new_tokens as usize - 1) - (step as usize);
            let mut next_i32 = 0i32;
            let st = decode_step_inner(s, &mut next_i32, remaining_calls);
            if st != AegonStatus::Ok {
                return st;
            }
            cur = next_i32 as u32;
        }
        if (s.spec_stats.ngram_drafted > 0 || s.spec_stats.mtp_drafted > 0)
            && std::env::var("AEGON_DEBUG_SPEC").is_ok()
        {
            eprintln!(
                "[aegon:spec] ngram={}/{} ({} r) mtp={}/{} ({} r) plain={} draft_ms={:.1} verify_ms={:.1}",
                s.spec_stats.ngram_accepted,
                s.spec_stats.ngram_drafted,
                s.spec_stats.ngram_rounds,
                s.spec_stats.mtp_accepted,
                s.spec_stats.mtp_drafted,
                s.spec_stats.mtp_rounds,
                s.spec_stats.plain_steps,
                s.spec_stats.draft_ms,
                s.spec_stats.verify_ms,
            );
        }
        AegonStatus::Ok
    })
}
