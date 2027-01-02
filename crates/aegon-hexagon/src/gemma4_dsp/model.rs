use super::*;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct LayerDesc {
    layer_idx: u32,
    is_sliding: u32,
    is_kv_shared: u32,
    kv_cache_idx: u32,
    head_dim: u32,
    q_dim: u32,
    kv_dim: u32,
    kv_capacity: u32,
    kv_k_off: u32,
    kv_v_off: u32,
    layer_scalar: f32,
    in_norm_off: u32,
    post_attn_norm_off: u32,
    pre_ffn_norm_off: u32,
    post_ffn_norm_off: u32,
    post_ple_norm_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    q_qs_off: u32,
    q_sc_off: u32,
    k_qs_off: u32,
    k_sc_off: u32,
    v_qs_off: u32,
    v_sc_off: u32,
    o_qs_off: u32,
    o_sc_off: u32,
    gate_qs_off: u32,
    gate_sc_off: u32,
    up_qs_off: u32,
    up_sc_off: u32,
    down_qs_off: u32,
    down_sc_off: u32,
    ple_gate_qs_off: u32,
    ple_gate_sc_off: u32,
    ple_proj_qs_off: u32,
    ple_proj_sc_off: u32,
    q3_mask: u32,
    q_hi_off: u32,
    k_hi_off: u32,
    v_hi_off: u32,
    o_hi_off: u32,
    gate_hi_off: u32,
    up_hi_off: u32,
    down_hi_off: u32,
    ple_gate_hi_off: u32,
    ple_proj_hi_off: u32,
    mat_dtypes: u32,
    had_log2_pack: u32,
    fitq_mask: u32,
}
const _: () = assert!(std::mem::size_of::<LayerDesc>() == 196);

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct SlabDesc {
    pub(super) num_layers: u32,
    pub(super) pos: u32,
    pub(super) hidden_size: u32,
    pub(super) intermediate_size: u32,
    pub(super) num_heads: u32,
    pub(super) num_kv_heads: u32,
    pub(super) ple_dim: u32,
    pub(super) rms_norm_eps: f32,
    pub(super) slab_dsp_va: u32,
    pub(super) kv_dsp_va: u32,
    pub(super) sliding_window: u32,
    pub(super) kv_format: u32,
    pub(super) layers: [LayerDesc; MAX_SLAB_LAYERS],
}
const _: () = assert!(std::mem::size_of::<SlabDesc>() == 48 + MAX_SLAB_LAYERS * 196);

pub(super) struct RpcSlab {
    pub(super) ptr: *mut u8,
    pub(super) size: usize,
    dsp_va: u64,
    pub(super) start_layer: usize,
    pub(super) end_layer: usize,
    pub(super) desc_template: SlabDesc,
}

unsafe impl Send for RpcSlab {}
unsafe impl Sync for RpcSlab {}

pub struct Gemma4HexagonModel {
    pub weights: WeightSource,
    pub cfg: Gemma4Config,
    pub tokenizer: AegonTokenizer,
    pub rpc: Arc<FastRpc>,
    pub dsp_handle: u64,
    pub vtcm_bytes: u64,
    pub dsp_threads: u32,
    pub power_vote_mask: u32,
    pub hmx_on: bool,
    pub(super) dsp_lease: DspResourceLease,
    pub(super) slabs: Vec<RpcSlab>,
    pub(super) lm_head_ptr: *mut u8,
    pub(super) lm_head_size: usize,
    pub(super) lm_head_dsp_va: u64,
    pub(super) lm_head_sc_off: u32,
    pub(super) lm_head_hi_off: u32,
    pub(super) lm_head_is_q3: bool,
    pub(crate) lm_head_striped: bool,
    pub(super) ple_mp_ptr: *mut u8,
    pub(super) ple_mp_size: usize,
    pub(super) ple_mp_dsp_va: u64,
    pub(super) ple_mp_sc_off: u32,
    pub(super) ple_mp_hi_off: u32,
    pub(super) ple_mp_is_q3: bool,
    pub(super) ple_mp_striped: bool,
    pub(super) meta_ptr: *mut u8,
    pub(super) meta_size: usize,
    pub(super) meta_dsp_va: u64,
    pub(super) meta_final_norm_off: u32,
    pub(super) meta_ple_norm_off: u32,
    pub(super) kv_layout: Vec<HexagonKvLayerDesc>,
    pub(super) kv_total_bytes: usize,
    pub(super) kv_format: KvFormat,
    pub(super) max_ctx: usize,
    pub(super) final_norm: Vec<f32>,
    pub(super) ple_proj_norm: Vec<f32>,
    pub(super) inv_freq_sliding: Vec<f32>,
    pub(super) inv_freq_full: Vec<f32>,
    pub(super) ple_random: bool,
}


unsafe impl Send for Gemma4HexagonModel {}
unsafe impl Sync for Gemma4HexagonModel {}

fn merge_fitq_group_had(
    group_label: &str,
    acc: &mut Option<(String, u32)>,
    name: &str,
    dt: u32,
    had: u32,
) -> Result<(), String> {
    if dt == crate::MAT_DTYPE_FITQ {
        return Ok(());
    }
    match acc {
        Some((first_name, first_had)) => {
            *first_had = merge_group_had(group_label, first_name, *first_had, name, had)?;
        }
        None => {
            *acc = Some((name.to_string(), had));
        }
    }
    Ok(())
}

fn record_gemma4_slot_dtype(
    mat_dtypes: &mut u32,
    q3_mask: &mut u32,
    fitq_mask: &mut u32,
    slot: u32,
    dt: u32,
    stripe_on: bool,
    rows: usize,
    cols: usize,
) {
    if dt == crate::MAT_DTYPE_FITQ {
        *fitq_mask |= 1u32 << slot;
        return;
    }
    if dt == MAT_DTYPE_Q3_G32 {
        *q3_mask |= 1u32 << slot;
    }
    pack_mat_dtype(mat_dtypes, slot, dt);
    pack_mat_striped(mat_dtypes, slot, stripe_on && should_stripe_mat(dt, rows, cols));
}

fn gemma4_static_weight_breakdown(
    weights: &WeightSource,
    cfg: &Gemma4Config,
) -> Result<(u64, u64, u64), String> {
    let first_shared = cfg.first_kv_shared_layer();
    let mut slabs_bytes = 0u64;
    let mut num_slabs = 0usize;
    let mut start = 0usize;
    while start < cfg.num_hidden_layers {
        let mut end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
        if start < first_shared && end > first_shared {
            end = first_shared;
        }
        let mut cursor = 0u64;
        let alloc_norm = |cur: &mut u64, name: &str| -> Result<(), String> {
            let len = weights.f32_vec_bytes(name)? as u64;
            *cur = align_up(*cur, DATA_ALIGN);
            *cur += len;
            Ok(())
        };
        for l in start..end {
            let p = format!("l{l}");
            let shared = cfg.is_kv_shared(l);
            let hd = cfg.layer_head_dim(l);
            let q_dim = cfg.num_attention_heads * hd;
            let kv_dim = cfg.num_key_value_heads * hd;
            let layer_inter = cfg.layer_intermediate_size(l);

            alloc_norm(&mut cursor, &format!("{p}.in_norm"))?;
            alloc_norm(&mut cursor, &format!("{p}.post_attn_norm"))?;
            alloc_norm(&mut cursor, &format!("{p}.pre_ffn_norm"))?;
            alloc_norm(&mut cursor, &format!("{p}.post_ffn_norm"))?;
            if cfg.hidden_size_per_layer_input > 0 {
                alloc_norm(&mut cursor, &format!("{p}.post_ple_norm"))?;
            }
            alloc_norm(&mut cursor, &format!("{p}.q_norm"))?;
            if !shared {
                alloc_norm(&mut cursor, &format!("{p}.k_norm"))?;
            }

            crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.q"), q_dim, cfg.hidden_size)?;
            if !shared {
                crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.k"), kv_dim, cfg.hidden_size)?;
                crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.v"), kv_dim, cfg.hidden_size)?;
            }
            crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.o"), cfg.hidden_size, q_dim)?;
            crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.gate"), layer_inter, cfg.hidden_size)?;
            crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.up"), layer_inter, cfg.hidden_size)?;
            crate::alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.down"), cfg.hidden_size, layer_inter)?;
            if cfg.hidden_size_per_layer_input > 0 {
                alloc_dsp_mat(
                    weights,
                    &mut cursor,
                    &format!("{p}.ple_gate"),
                    cfg.hidden_size_per_layer_input,
                    cfg.hidden_size,
                )?;
                alloc_dsp_mat(
                    weights,
                    &mut cursor,
                    &format!("{p}.ple_proj"),
                    cfg.hidden_size,
                    cfg.hidden_size_per_layer_input,
                )?;
            }
        }
        slabs_bytes = slabs_bytes.saturating_add(align_up(cursor, 4096));
        num_slabs += 1;
        start = end;
    }

    let mut lm_head_bytes = 0u64;
    if std::env::var_os("AEGON_CPU_LM_HEAD").is_none()
        && weights.hadamard_log2("embed") == 0
        && !weights.is_q2_g32("embed")
        && !weights.is_q2_g64("embed")
    {
        let lm_is_q3 =
            cfg.hidden_size >= 512 && cfg.hidden_size.is_multiple_of(512) && weights.is_q3_g32("embed");
        let sz_res = if lm_is_q3 {
            weights.q3_soa_size_bytes("embed")
        } else {
            weights.q4_soa_size_bytes("embed")
        };
        if let Ok(sz) = sz_res {
            lm_head_bytes = align_up(sz as u64, 4096);
        }
    }

    let mut aux_static_bytes = 0u64;
    let ple_total_rows = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
    if ple_total_rows > 0
        && weights.hadamard_log2("ple_model_proj") == 0
        && !weights.is_q2_g32("ple_model_proj")
        && !weights.is_q2_g64("ple_model_proj")
    {
        let ple_is_q3 = cfg.hidden_size >= 512
            && cfg.hidden_size.is_multiple_of(512)
            && weights.is_q3_g32("ple_model_proj");
        let sz_res = if ple_is_q3 {
            weights.q3_soa_size_bytes("ple_model_proj")
        } else {
            weights.q4_soa_size_bytes("ple_model_proj")
        };
        if let Ok(sz) = sz_res {
            aux_static_bytes = aux_static_bytes.saturating_add(align_up(sz as u64, 4096));
        }
    }

    let descs_bytes = num_slabs * std::mem::size_of::<SlabDesc>();
    let fn_off = align_up(descs_bytes as u64, 128);
    let fn_bytes = (cfg.hidden_size * std::mem::size_of::<f32>()) as u64;
    let pn_off = align_up(fn_off + fn_bytes, 128);
    let pn_bytes = (cfg.hidden_size_per_layer_input * std::mem::size_of::<f32>()) as u64;
    aux_static_bytes = aux_static_bytes.saturating_add(align_up(pn_off + pn_bytes, 4096));

    Ok((slabs_bytes, lm_head_bytes, aux_static_bytes))
}

pub fn check_gemma4_hexagon_memory_budget_with_window(
    weight_slab_bytes: u64,
    kv_total_bytes: u64,
    va_reserve_bytes: u64,
    window_bytes: u64,
) -> Result<(), String> {
    let required = weight_slab_bytes
        .saturating_add(kv_total_bytes)
        .saturating_add(va_reserve_bytes);
    if required > window_bytes {
        let gib = 1024.0 * 1024.0 * 1024.0;
        return Err(format!(
            "Gemma 4 requires {:.2} GiB of Hexagon mapped rpcmem ({:.2} GiB weights + {:.2} GiB KV + {:.2} GiB VA reserve), \
             exceeding the ~{:.2} GiB 32-bit CDSP address window; reduce max_ctx or use the Vulkan or CPU backend",
            required as f64 / gib,
            weight_slab_bytes as f64 / gib,
            kv_total_bytes as f64 / gib,
            va_reserve_bytes as f64 / gib,
            window_bytes as f64 / gib,
        ));
    }
    Ok(())
}

pub fn check_gemma4_hexagon_memory_budget_with_reserve(
    weight_slab_bytes: u64,
    kv_total_bytes: u64,
    va_reserve_bytes: u64,
) -> Result<(), String> {
    check_gemma4_hexagon_memory_budget_with_window(
        weight_slab_bytes,
        kv_total_bytes,
        va_reserve_bytes,
        HEXAGON_DENSE_MAPPED_RPCMEM_BYTES,
    )
}

pub fn check_gemma4_hexagon_memory_budget(
    weight_slab_bytes: u64,
    kv_total_bytes: u64,
) -> Result<(), String> {
    check_gemma4_hexagon_memory_budget_with_reserve(
        weight_slab_bytes,
        kv_total_bytes,
        64 * 1024 * 1024,
    )
}

pub fn max_hexagon_ctx(
    weights: &WeightSource,
    fmt: KvFormat,
    drafter_reserve_bytes: u64,
) -> Result<usize, String> {
    let cfg = weights.load_gemma4_config()?;
    let (slabs_bytes, _lm_head_bytes, aux_static_bytes) =
        gemma4_static_weight_breakdown(weights, &cfg)?;
    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        4,
        32,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let fixed_bytes = slabs_bytes
        .saturating_add(aux_static_bytes)
        .saturating_add(va_reserve)
        .saturating_add(drafter_reserve_bytes);
    let ceiling = max_ctx_ceiling(weights, fmt);
    Ok(binary_search_max_ctx(ceiling, |ctx| {
        let (_, kv_bytes) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, ctx, fmt);
        fixed_bytes.saturating_add(kv_bytes as u64) <= HEXAGON_DENSE_MAPPED_RPCMEM_BYTES
    }))
}

pub fn dsp_lm_head_max_ctx(weights: &WeightSource, fmt: KvFormat) -> Result<usize, String> {
    let cfg = weights.load_gemma4_config()?;
    let (slabs_bytes, lm_head_bytes, aux_static_bytes) =
        gemma4_static_weight_breakdown(weights, &cfg)?;
    let max_fit = max_hexagon_ctx(weights, fmt, 0)?;
    if max_fit == 0 || lm_head_bytes == 0 {
        return Ok(0);
    }
    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        4,
        32,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let (_, legacy_2k_fp_kv) = compute_gemma4_hexagon_kv_layout_with_format(
        &cfg,
        crate::HEXAGON_LEGACY_DEFAULT_CTX,
        KvFormat::F16,
    );
    Ok(binary_search_max_ctx(max_fit, |ctx| {
        let (_, kv_bytes) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, ctx, fmt);
        let mandatory = slabs_bytes
            .saturating_add(aux_static_bytes)
            .saturating_add(kv_bytes as u64);
        crate::should_try_dsp_lm_head(
            mandatory,
            lm_head_bytes,
            va_reserve,
            kv_bytes as u64,
            legacy_2k_fp_kv as u64,
        )
    }))
}

pub fn planned_gemma4_hexagon_bytes_with_format(
    weights: &WeightSource,
    max_ctx: usize,
    fmt: KvFormat,
) -> Result<u64, String> {
    let cfg = weights.load_gemma4_config()?;
    let (_, kv_total_bytes) = compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, fmt);
    let (_, legacy_2k_fp_kv) = compute_gemma4_hexagon_kv_layout_with_format(
        &cfg,
        crate::HEXAGON_LEGACY_DEFAULT_CTX,
        KvFormat::F16,
    );
    let (slabs_bytes, lm_head_bytes, aux_static_bytes) =
        gemma4_static_weight_breakdown(weights, &cfg)?;
    let va_reserve = compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        4,
        32,
        hex_speculative_enabled(),
        dsp_va_reserve_env_override_mb(),
    );
    let mandatory = slabs_bytes
        .saturating_add(aux_static_bytes)
        .saturating_add(kv_total_bytes as u64);
    let use_dsp_lm = crate::should_map_optional_dsp_lm_head(
        mandatory,
        lm_head_bytes,
        va_reserve,
        kv_total_bytes as u64,
        legacy_2k_fp_kv as u64,
        HEXAGON_DENSE_MAPPED_RPCMEM_BYTES,
        aegon_core::mem_guard::read_mem_available_bytes(),
        aegon_core::mem_guard::mem_margin_bytes(),
    );
    Ok(mandatory.saturating_add(if use_dsp_lm { lm_head_bytes } else { 0 }))
}

impl Gemma4HexagonModel {
    pub fn load(weights: WeightSource, dsp_dir: &str, max_ctx: usize) -> Result<Self, String> {
        let initial_mem_avail = aegon_core::mem_guard::read_mem_available_bytes();
        let initial_mem_margin = aegon_core::mem_guard::mem_margin_bytes();
        let kv_format = hex_kv_format_from_env()?;
        let cfg = weights.load_gemma4_config()?;
        if max_ctx == 0 {
            return Err("gemma4 hexagon: max_ctx must be > 0".into());
        }
        let max_fit = max_hexagon_ctx(&weights, kv_format, 0)?;
        if max_ctx > max_fit {
            let mode = match kv_format {
                KvFormat::Q8G32 => "q8",
                KvFormat::F16 => "fp",
            };
            return Err(format!(
                "gemma4 hexagon: requested max_ctx {max_ctx} exceeds 32-bit DSP VA / {mode} kernel limit (largest that fits: {max_fit})"
            ));
        }
        let (slabs_est, _, aux_est) = gemma4_static_weight_breakdown(&weights, &cfg)?;
        let (_, kv_total_bytes_est) =
            compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, kv_format);
        let va_reserve = compute_dsp_dynamic_va_reserve_generic(
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.hidden_size,
            4,
            32,
            hex_speculative_enabled(),
            dsp_va_reserve_env_override_mb(),
        );
        check_gemma4_hexagon_memory_budget_with_reserve(
            slabs_est.saturating_add(aux_est),
            kv_total_bytes_est as u64,
            va_reserve,
        )?;
        let planned = planned_gemma4_hexagon_bytes_with_format(&weights, max_ctx, kv_format)?;
        aegon_core::mem_guard::check_pinned_memory(planned, Some("try --backend cpu"))?;
        let tokenizer = weights.load_tokenizer()?;

        let rpc = Arc::new(FastRpc::load(Some(dsp_dir))?);
        let window_bytes = crate::hexagon_window_bytes_for_arch(false, rpc.dsp_arch());
        check_gemma4_hexagon_memory_budget_with_window(
            slabs_est.saturating_add(aux_est),
            kv_total_bytes_est as u64,
            va_reserve,
            window_bytes,
        )?;
        rpc.enable_unsigned_pd()?;
        let uri = rpc.dsp_skel_uri()?;
        let dsp_handle = rpc.open(uri)?;

        let mut load_guard = crate::fastrpc::LoadGuard::new(Arc::clone(&rpc), dsp_handle);

        let init_out = rpc.dsp_init_with_udma_watched(dsp_handle, 4, 8 * 1024 * 1024)?;
        let stripe_on = hvx_stripe_enabled(init_out[1]);
        let hmx_on = hmx_init_ok(init_out[5]);
        let dsp_lease = DspResourceLease::new(4, 8 * 1024 * 1024, stripe_on, hmx_on, true);
        dsp_lease.yield_resources(&rpc, dsp_handle);
        let mut stripe_rearrange_dur = std::time::Duration::ZERO;
        let mut stripe_mat_count = 0usize;

        let first_shared = cfg.first_kv_shared_layer();
        let (kv_layout, kv_total_bytes) =
            compute_gemma4_hexagon_kv_layout_with_format(&cfg, max_ctx, kv_format);
        let kv_fmt_u32 = hex_kv_format_to_dsp_u32(kv_format, false);
        let kv_offsets: Vec<(u32, u32, u32)> = kv_layout
            .iter()
            .map(|d| (d.k_off as u32, d.v_off as u32, d.cap as u32))
            .collect();

        let mut slabs = Vec::new();
        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let mut end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            if start < first_shared && end > first_shared {
                end = first_shared;
            }
            let mut cursor = 0u64;
            let mut descs = [LayerDesc::default(); MAX_SLAB_LAYERS];

            let alloc_norm = |cur: &mut u64, name: &str| -> Result<(u32, usize), String> {
                let v = weights.read_f32_vec(name)?;
                let len = v.len() * 4;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len as u64;
                Ok((off, len))
            };
            for (li, l) in (start..end).enumerate() {
                let p = format!("l{l}");
                let is_sliding = cfg.layer_types[l] == LayerType::Sliding;
                let shared = cfg.is_kv_shared(l);
                let kv_idx = cfg.kv_cache_layer(l);
                let hd = cfg.layer_head_dim(l);
                let q_dim = cfg.num_attention_heads * hd;
                let kv_dim = cfg.num_key_value_heads * hd;
                let (kv_k_off, kv_v_off, kv_cap) = kv_offsets[kv_idx];
                let scalar = weights.read_f32_vec(&format!("{p}.scalar"))?[0];

                let (in_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.in_norm"))?;
                let (post_attn_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.post_attn_norm"))?;
                let (pre_ffn_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.pre_ffn_norm"))?;
                let (post_ffn_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.post_ffn_norm"))?;
                let (post_ple_norm_off, _) = if cfg.hidden_size_per_layer_input > 0 {
                    alloc_norm(&mut cursor, &format!("{p}.post_ple_norm"))?
                } else {
                    (0, 0)
                };
                let (q_norm_off, _) = alloc_norm(&mut cursor, &format!("{p}.q_norm"))?;
                let (k_norm_off, _) = if !shared {
                    alloc_norm(&mut cursor, &format!("{p}.k_norm"))?
                } else {
                    (0, 0)
                };

                let mut q3_mask = 0u32;
                let mut fitq_mask = 0u32;
                let mut mat_dtypes = 0u32;
                let mut had_log2_pack = 0u32;

                let q_name = format!("{p}.q");
                let (q_qs_off, q_hi_off, q_sc_off, q_dt, q_had) =
                    crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &q_name, q_dim, cfg.hidden_size)?;
                record_gemma4_slot_dtype(&mut mat_dtypes, &mut q3_mask, &mut fitq_mask, 0, q_dt, stripe_on, q_dim, cfg.hidden_size);
                let mut qkv_had_acc: Option<(String, u32)> = None;
                merge_fitq_group_had(&format!("{p}.qkv"), &mut qkv_had_acc, &q_name, q_dt, q_had)?;

                let (k_qs_off, k_hi_off, k_sc_off, v_qs_off, v_hi_off, v_sc_off) = if !shared {
                    let k_name = format!("{p}.k");
                    let (ko, kh, ks, k_dt, k_had) =
                        crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &k_name, kv_dim, cfg.hidden_size)?;
                    record_gemma4_slot_dtype(&mut mat_dtypes, &mut q3_mask, &mut fitq_mask, 1, k_dt, stripe_on, kv_dim, cfg.hidden_size);
                    merge_fitq_group_had(&format!("{p}.qkv"), &mut qkv_had_acc, &k_name, k_dt, k_had)?;

                    let v_name = format!("{p}.v");
                    let (vo, vh, vs, v_dt, v_had) =
                        crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &v_name, kv_dim, cfg.hidden_size)?;
                    record_gemma4_slot_dtype(&mut mat_dtypes, &mut q3_mask, &mut fitq_mask, 2, v_dt, stripe_on, kv_dim, cfg.hidden_size);
                    merge_fitq_group_had(&format!("{p}.qkv"), &mut qkv_had_acc, &v_name, v_dt, v_had)?;
                    (ko, kh, ks, vo, vh, vs)
                } else {
                    (0, 0, 0, 0, 0, 0)
                };
                pack_had_log2(&mut had_log2_pack, 0, qkv_had_acc.map_or(0, |(_, h)| h));

                let (o_qs_off, o_hi_off, o_sc_off, o_dt, o_had) =
                    crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &format!("{p}.o"), cfg.hidden_size, q_dim)?;
                record_gemma4_slot_dtype(&mut mat_dtypes, &mut q3_mask, &mut fitq_mask, 3, o_dt, stripe_on, cfg.hidden_size, q_dim);
                pack_had_log2(&mut had_log2_pack, 1, o_had);

                let layer_inter = cfg.layer_intermediate_size(l);
                let gate_name = format!("{p}.gate");
                let (gate_qs_off, gate_hi_off, gate_sc_off, gate_dt, gate_had) =
                    crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &gate_name, layer_inter, cfg.hidden_size)?;
                record_gemma4_slot_dtype(&mut mat_dtypes, &mut q3_mask, &mut fitq_mask, 4, gate_dt, stripe_on, layer_inter, cfg.hidden_size);
                let mut gu_had_acc: Option<(String, u32)> = None;
                merge_fitq_group_had(&format!("{p}.gu"), &mut gu_had_acc, &gate_name, gate_dt, gate_had)?;

                let up_name = format!("{p}.up");
                let (up_qs_off, up_hi_off, up_sc_off, up_dt, up_had) =
                    crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &up_name, layer_inter, cfg.hidden_size)?;
                record_gemma4_slot_dtype(&mut mat_dtypes, &mut q3_mask, &mut fitq_mask, 5, up_dt, stripe_on, layer_inter, cfg.hidden_size);
                merge_fitq_group_had(&format!("{p}.gu"), &mut gu_had_acc, &up_name, up_dt, up_had)?;
                pack_had_log2(&mut had_log2_pack, 2, gu_had_acc.map_or(0, |(_, h)| h));

                let (down_qs_off, down_hi_off, down_sc_off, down_dt, down_had) =
                    crate::alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &format!("{p}.down"), cfg.hidden_size, layer_inter)?;
                record_gemma4_slot_dtype(&mut mat_dtypes, &mut q3_mask, &mut fitq_mask, 6, down_dt, stripe_on, cfg.hidden_size, layer_inter);
                pack_had_log2(&mut had_log2_pack, 3, down_had);

                let (ple_gate_qs_off, ple_gate_hi_off, ple_gate_sc_off, ple_proj_qs_off, ple_proj_hi_off, ple_proj_sc_off) =
                    if cfg.hidden_size_per_layer_input > 0 {
                        let (pgo, pgh, pgs, pg_dt, pg_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.ple_gate"),
                            cfg.hidden_size_per_layer_input,
                            cfg.hidden_size,
                        )?;
                        if pg_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 7; }
                        pack_mat_dtype(&mut mat_dtypes, 7, pg_dt);
                        pack_mat_striped(&mut mat_dtypes, 7, stripe_on && should_stripe_mat(pg_dt, cfg.hidden_size_per_layer_input, cfg.hidden_size));
                        pack_had_log2(&mut had_log2_pack, 4, pg_had);

                        let (ppo, pph, pps, pp_dt, pp_had) = alloc_dsp_mat(
                            &weights,
                            &mut cursor,
                            &format!("{p}.ple_proj"),
                            cfg.hidden_size,
                            cfg.hidden_size_per_layer_input,
                        )?;
                        if pp_dt == MAT_DTYPE_Q3_G32 { q3_mask |= 1u32 << 8; }
                        pack_mat_dtype(&mut mat_dtypes, 8, pp_dt);
                        pack_mat_striped(&mut mat_dtypes, 8, stripe_on && should_stripe_mat(pp_dt, cfg.hidden_size, cfg.hidden_size_per_layer_input));
                        pack_had_log2(&mut had_log2_pack, 5, pp_had);
                        (pgo, pgh, pgs, ppo, pph, pps)
                    } else {
                        (0, 0, 0, 0, 0, 0)
                    };

                descs[li] = LayerDesc {
                    layer_idx: l as u32,
                    is_sliding: is_sliding as u32,
                    is_kv_shared: shared as u32,
                    kv_cache_idx: kv_idx as u32,
                    head_dim: hd as u32,
                    q_dim: q_dim as u32,
                    kv_dim: kv_dim as u32,
                    kv_capacity: kv_cap,
                    kv_k_off,
                    kv_v_off,
                    layer_scalar: scalar,
                    in_norm_off,
                    post_attn_norm_off,
                    pre_ffn_norm_off,
                    post_ffn_norm_off,
                    post_ple_norm_off,
                    q_norm_off,
                    k_norm_off,
                    q_qs_off,
                    q_sc_off,
                    k_qs_off,
                    k_sc_off,
                    v_qs_off,
                    v_sc_off,
                    o_qs_off,
                    o_sc_off,
                    gate_qs_off,
                    gate_sc_off,
                    up_qs_off,
                    up_sc_off,
                    down_qs_off,
                    down_sc_off,
                    ple_gate_qs_off,
                    ple_gate_sc_off,
                    ple_proj_qs_off,
                    ple_proj_sc_off,
                    q3_mask,
                    q_hi_off,
                    k_hi_off,
                    v_hi_off,
                    o_hi_off,
                    gate_hi_off,
                    up_hi_off,
                    down_hi_off,
                    ple_gate_hi_off,
                    ple_proj_hi_off,
                    mat_dtypes,
                    had_log2_pack,
                    fitq_mask,
                };
            }

            let slab_size = align_up(cursor, 4096) as usize;
            let ptr = rpc.alloc_rpcmem(slab_size)?;
            let guard_idx = load_guard.track(ptr, 0, slab_size);

            let slab_slice = unsafe { std::slice::from_raw_parts_mut(ptr, slab_size) };
            let copy_norm = |buf: &mut [u8], name: &str, off: u32| -> Result<(), String> {
                let v = weights.read_f32_vec(name)?;
                let dst = &mut buf[off as usize..off as usize + v.len() * 4];
                for (i, &val) in v.iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            };
            for (li, l) in (start..end).enumerate() {
                let p = format!("l{l}");
                let d = &descs[li];
                let md = d.mat_dtypes;
                let layer_inter = cfg.layer_intermediate_size(l);
                let mut copy_slot = |buf: &mut [u8], name: &str, off: u32, slot: u32, rows: usize, cols: usize| -> Result<(), String> {
                    let dt = if (d.fitq_mask >> slot) & 1 != 0 {
                        crate::MAT_DTYPE_FITQ
                    } else {
                        mat_dtype_at(md, slot)
                    };
                    let st = dt != crate::MAT_DTYPE_FITQ && mat_is_striped(md, slot);
                    let dur = copy_dsp_mat_striped(&weights, buf, name, off, dt, rows, cols, st)?;
                    if st {
                        stripe_rearrange_dur += dur;
                        stripe_mat_count += 1;
                    }
                    Ok(())
                };
                copy_norm(slab_slice, &format!("{p}.in_norm"), d.in_norm_off)?;
                copy_norm(slab_slice, &format!("{p}.post_attn_norm"), d.post_attn_norm_off)?;
                copy_norm(slab_slice, &format!("{p}.pre_ffn_norm"), d.pre_ffn_norm_off)?;
                copy_norm(slab_slice, &format!("{p}.post_ffn_norm"), d.post_ffn_norm_off)?;
                if cfg.hidden_size_per_layer_input > 0 {
                    copy_norm(slab_slice, &format!("{p}.post_ple_norm"), d.post_ple_norm_off)?;
                    copy_slot(slab_slice, &format!("{p}.ple_gate"), d.ple_gate_qs_off, 7, cfg.hidden_size_per_layer_input, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.ple_proj"), d.ple_proj_qs_off, 8, cfg.hidden_size, cfg.hidden_size_per_layer_input)?;
                }
                copy_norm(slab_slice, &format!("{p}.q_norm"), d.q_norm_off)?;
                copy_slot(slab_slice, &format!("{p}.q"), d.q_qs_off, 0, d.q_dim as usize, cfg.hidden_size)?;
                if d.is_kv_shared == 0 {
                    copy_norm(slab_slice, &format!("{p}.k_norm"), d.k_norm_off)?;
                    copy_slot(slab_slice, &format!("{p}.k"), d.k_qs_off, 1, d.kv_dim as usize, cfg.hidden_size)?;
                    copy_slot(slab_slice, &format!("{p}.v"), d.v_qs_off, 2, d.kv_dim as usize, cfg.hidden_size)?;
                }
                copy_slot(slab_slice, &format!("{p}.o"), d.o_qs_off, 3, cfg.hidden_size, d.q_dim as usize)?;
                copy_slot(slab_slice, &format!("{p}.gate"), d.gate_qs_off, 4, layer_inter, cfg.hidden_size)?;
                copy_slot(slab_slice, &format!("{p}.up"), d.up_qs_off, 5, layer_inter, cfg.hidden_size)?;
                copy_slot(slab_slice, &format!("{p}.down"), d.down_qs_off, 6, cfg.hidden_size, layer_inter)?;
            }

            let dsp_va = crate::fastrpc::map_mandatory_rpcmem(
                &rpc,
                dsp_handle,
                ptr,
                slab_size,
                &format!("gemma4 slab {start}..{end}"),
            )?;
            load_guard.set_va(guard_idx, dsp_va);

            let desc_template = SlabDesc {
                num_layers: (end - start) as u32,
                pos: 0,
                hidden_size: cfg.hidden_size as u32,
                intermediate_size: cfg.layer_intermediate_size(start) as u32,
                num_heads: cfg.num_attention_heads as u32,
                num_kv_heads: cfg.num_key_value_heads as u32,
                ple_dim: cfg.hidden_size_per_layer_input as u32,
                rms_norm_eps: cfg.rms_norm_eps,
                slab_dsp_va: dsp_va as u32,
                kv_dsp_va: 0,
                sliding_window: cfg.sliding_window as u32,
                kv_format: kv_fmt_u32,
                layers: descs,
            };
            slabs.push(RpcSlab {
                ptr,
                size: slab_size,
                dsp_va,
                start_layer: start,
                end_layer: end,
                desc_template,
            });
            start = end;
        }

        let mut lm_head_ptr = std::ptr::null_mut();
        let mut lm_head_size = 0usize;
        let mut lm_head_dsp_va = 0u64;
        let mut lm_head_striped = false;
        let lm_head_is_q3 =
            cfg.hidden_size >= 512 && cfg.hidden_size % 512 == 0 && weights.is_q3_g32("embed");
        let lm_head_dt = if lm_head_is_q3 { MAT_DTYPE_Q3_G32 } else { MAT_DTYPE_Q4_G32 };
        let want_lm_head_stripe = stripe_on && should_stripe_mat(lm_head_dt, cfg.vocab_size, cfg.hidden_size);
        let (lm_head_hi_off, lm_head_sc_off) = if lm_head_is_q3 {
            (
                q3_g32_hi1_offset(cfg.vocab_size, cfg.hidden_size) as u32,
                q3_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32,
            )
        } else {
            (0u32, q4_g32_scales_offset(cfg.vocab_size, cfg.hidden_size) as u32)
        };
        if std::env::var_os("AEGON_CPU_LM_HEAD").is_none()
            && weights.hadamard_log2("embed") == 0
            && !weights.is_q2_g32("embed")
            && !weights.is_q2_g64("embed")
        {
            let sz_res = if lm_head_is_q3 {
                weights.q3_soa_size_bytes("embed")
            } else {
                weights.q4_soa_size_bytes("embed")
            };
            if let Ok(sz) = sz_res {
                let alloc_sz = align_up(sz as u64, 4096) as usize;
                let (_, legacy_2k_fp_kv) = compute_gemma4_hexagon_kv_layout_with_format(
                    &cfg,
                    crate::HEXAGON_LEGACY_DEFAULT_CTX,
                    KvFormat::F16,
                );
                let mandatory = slabs_est
                    .saturating_add(aux_est)
                    .saturating_add(kv_total_bytes as u64);
                let try_dsp_lm = crate::should_map_optional_dsp_lm_head(
                    mandatory,
                    alloc_sz as u64,
                    va_reserve,
                    kv_total_bytes as u64,
                    legacy_2k_fp_kv as u64,
                    window_bytes,
                    initial_mem_avail,
                    initial_mem_margin,
                );
                if try_dsp_lm
                && let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz)
            {
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr, sz) };
                let ok = if lm_head_is_q3 {
                    weights.write_matrix_as_q3_soa("embed", slice).is_ok()
                } else {
                    weights.write_matrix_as_q4_soa("embed", slice).is_ok()
                };
                if ok {
                    if want_lm_head_stripe {
                        let t0 = std::time::Instant::now();
                        if lm_head_is_q3 {
                            crate::q3_stripe_rearrange_in_place(slice, cfg.vocab_size, cfg.hidden_size);
                        } else {
                            crate::q4_stripe_rearrange_in_place(slice, cfg.vocab_size, cfg.hidden_size);
                        }
                        stripe_rearrange_dur += t0.elapsed();
                        stripe_mat_count += 1;
                    }
                    if let Ok(fd) = rpc.to_fd(ptr) {
                        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: alloc_sz } }];
                        let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                        if let Ok(rva) = rpc.map_static(fd, ptr as u64, alloc_sz) {
                            if rva != 0 && rva.saturating_add(alloc_sz as u64) <= u32::MAX as u64 {
                                lm_head_ptr = ptr;
                                lm_head_size = alloc_sz;
                                lm_head_dsp_va = rva;
                                lm_head_striped = want_lm_head_stripe;
                                load_guard.track(ptr, rva, alloc_sz);
                            } else if rva != 0 {
                                rpc.unmap_static(rva, alloc_sz);
                                rpc.free_rpcmem(ptr);
                            } else {
                                rpc.free_rpcmem(ptr);
                            }
                        } else {
                            rpc.free_rpcmem(ptr);
                        }
                    } else {
                        rpc.free_rpcmem(ptr);
                    }
                } else {
                    rpc.free_rpcmem(ptr);
                }
            }
            }
        }

        let mut ple_mp_ptr = std::ptr::null_mut();
        let mut ple_mp_size = 0usize;
        let mut ple_mp_dsp_va = 0u64;
        let mut ple_mp_striped = false;
        let ple_total_rows = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
        let ple_mp_is_q3 = ple_total_rows > 0
            && cfg.hidden_size >= 512
            && cfg.hidden_size % 512 == 0
            && weights.is_q3_g32("ple_model_proj");
        let ple_mp_dt = if ple_mp_is_q3 { MAT_DTYPE_Q3_G32 } else { MAT_DTYPE_Q4_G32 };
        let want_ple_mp_stripe =
            ple_total_rows > 0 && stripe_on && should_stripe_mat(ple_mp_dt, ple_total_rows, cfg.hidden_size);
        let (ple_mp_hi_off, ple_mp_sc_off) = if ple_total_rows > 0 {
            if ple_mp_is_q3 {
                (
                    q3_g32_hi1_offset(ple_total_rows, cfg.hidden_size) as u32,
                    q3_g32_scales_offset(ple_total_rows, cfg.hidden_size) as u32,
                )
            } else {
                (0u32, q4_g32_scales_offset(ple_total_rows, cfg.hidden_size) as u32)
            }
        } else {
            (0u32, 0u32)
        };
        if ple_total_rows > 0
            && weights.hadamard_log2("ple_model_proj") == 0
            && !weights.is_q2_g32("ple_model_proj")
            && !weights.is_q2_g64("ple_model_proj")
        {
            let sz_res = if ple_mp_is_q3 {
                weights.q3_soa_size_bytes("ple_model_proj")
            } else {
                weights.q4_soa_size_bytes("ple_model_proj")
            };
            if let Ok(sz) = sz_res {
                let alloc_sz = align_up(sz as u64, 4096) as usize;
                if let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz) {
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr, sz) };
                    let ok = if ple_mp_is_q3 {
                        weights.write_matrix_as_q3_soa("ple_model_proj", slice).is_ok()
                    } else {
                        weights.write_matrix_as_q4_soa("ple_model_proj", slice).is_ok()
                    };
                    if ok {
                        if want_ple_mp_stripe {
                            let t0 = std::time::Instant::now();
                            if ple_mp_is_q3 {
                                crate::q3_stripe_rearrange_in_place(slice, ple_total_rows, cfg.hidden_size);
                            } else {
                                crate::q4_stripe_rearrange_in_place(slice, ple_total_rows, cfg.hidden_size);
                            }
                            stripe_rearrange_dur += t0.elapsed();
                            stripe_mat_count += 1;
                        }
                        if let Ok(fd) = rpc.to_fd(ptr) {
                            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: alloc_sz } }];
                            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                            if let Ok(rva) = rpc.map_static(fd, ptr as u64, alloc_sz) {
                                if rva != 0 && rva.saturating_add(alloc_sz as u64) <= u32::MAX as u64 {
                                    ple_mp_ptr = ptr;
                                    ple_mp_size = alloc_sz;
                                    ple_mp_dsp_va = rva;
                                    ple_mp_striped = want_ple_mp_stripe;
                                    load_guard.track(ptr, rva, alloc_sz);
                                } else {
                                    if rva != 0 {
                                        rpc.unmap_static(rva, alloc_sz);
                                    }
                                    rpc.free_rpcmem(ptr);
                                }
                            } else {
                                rpc.free_rpcmem(ptr);
                            }
                        } else {
                            rpc.free_rpcmem(ptr);
                        }
                    } else {
                        rpc.free_rpcmem(ptr);
                    }
                }
            }
        }
        if crate::dense_profile_enabled() {
            eprintln!(
                "[gemma4-hex] stripe_on={stripe_on} striped_mats={stripe_mat_count} lm_head_striped={lm_head_striped} ple_mp_striped={ple_mp_striped} rearrange_ms={:.2}",
                stripe_rearrange_dur.as_secs_f64() * 1e3
            );
        }

        let final_norm = weights.read_f32_vec("final_norm")?;
        let ple_proj_norm = if cfg.hidden_size_per_layer_input > 0 {
            weights.read_f32_vec("ple_proj_norm")?
        } else {
            Vec::new()
        };

        let half_s = cfg.head_dim / 2;
        let inv_freq_sliding: Vec<f32> = (0..half_s)
            .map(|k| 1.0 / cfg.rope_theta_sliding.powf((2 * k) as f32 / cfg.head_dim as f32))
            .collect();
        let half_f = cfg.global_head_dim / 2;
        let rope_angles = ((cfg.partial_rotary_factor_full * cfg.global_head_dim as f32) / 2.0) as usize;
        let inv_freq_full: Vec<f32> = (0..half_f)
            .map(|k| {
                if k < rope_angles {
                    1.0 / cfg.rope_theta_full.powf((2 * k) as f32 / cfg.global_head_dim as f32)
                } else {
                    0.0
                }
            })
            .collect();

        let ple_random = cfg.hidden_size_per_layer_input > 0 && crate::ple_random_enabled();
        if ple_random {
            let _ = weights.advise_tensor_random("ple");
        }

        let mut meta_ptr: *mut u8 = std::ptr::null_mut();
        let mut meta_size: usize = 0;
        let mut meta_dsp_va: u64 = 0;
        let mut meta_final_norm_off: u32 = 0;
        let mut meta_ple_norm_off: u32 = 0;
        if !slabs.is_empty() && slabs.iter().all(|s| s.dsp_va != 0) {
            let descs_bytes = slabs.len() * std::mem::size_of::<SlabDesc>();
            let fn_off = align_up(descs_bytes as u64, 128) as usize;
            let fn_bytes = final_norm.len() * std::mem::size_of::<f32>();
            let pn_off = align_up((fn_off + fn_bytes) as u64, 128) as usize;
            let pn_bytes = ple_proj_norm.len() * std::mem::size_of::<f32>();
            let alloc_sz = align_up((pn_off + pn_bytes) as u64, 4096) as usize;
            if let Ok(ptr) = rpc.alloc_rpcmem(alloc_sz) {
                unsafe {
                    std::ptr::write_bytes(ptr, 0, alloc_sz);
                    let dst_slabs = ptr as *mut SlabDesc;
                    for (i, s) in slabs.iter().enumerate() {
                        std::ptr::write(dst_slabs.add(i), s.desc_template);
                    }
                    std::ptr::copy_nonoverlapping(
                        final_norm.as_ptr() as *const u8,
                        ptr.add(fn_off),
                        fn_bytes,
                    );
                    if pn_bytes > 0 {
                        std::ptr::copy_nonoverlapping(
                            ple_proj_norm.as_ptr() as *const u8,
                            ptr.add(pn_off),
                            pn_bytes,
                        );
                    }
                }
                let mut mapped_va = 0u64;
                if let Ok(fd) = rpc.to_fd(ptr) {
                    let mut sync_args = [RemoteArg {
                        buf: RemoteBuf { pv: ptr.cast(), n_len: alloc_sz },
                    }];
                    if rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args).is_ok()
                        && let Ok(rva) = rpc.map_static(fd, ptr as u64, alloc_sz)
                    {
                        if rva != 0 && rva.saturating_add(alloc_sz as u64) <= u32::MAX as u64 {
                            mapped_va = rva;
                        } else if rva != 0 {
                            rpc.unmap_static(rva, alloc_sz);
                        }
                    }
                }
                if mapped_va != 0 {
                    meta_ptr = ptr;
                    meta_size = alloc_sz;
                    meta_dsp_va = mapped_va;
                    meta_final_norm_off = fn_off as u32;
                    meta_ple_norm_off = if pn_bytes > 0 { pn_off as u32 } else { 0 };
                    load_guard.track(ptr, mapped_va, alloc_sz);
                } else {
                    rpc.free_rpcmem(ptr);
                }
            }
        }

        load_guard.disarm();
        Ok(Self {
            weights,
            cfg,
            tokenizer,
            rpc,
            dsp_handle,
            vtcm_bytes: init_out[1],
            dsp_threads: init_out[2] as u32,
            power_vote_mask: init_out[3] as u32,
            hmx_on,
            dsp_lease,
            slabs,
            lm_head_ptr,
            lm_head_size,
            lm_head_dsp_va,
            lm_head_sc_off,
            lm_head_hi_off,
            lm_head_is_q3,
            lm_head_striped,
            ple_mp_ptr,
            ple_mp_size,
            ple_mp_dsp_va,
            ple_mp_sc_off,
            ple_mp_hi_off,
            ple_mp_is_q3,
            ple_mp_striped,
            meta_ptr,
            meta_size,
            meta_dsp_va,
            meta_final_norm_off,
            meta_ple_norm_off,
            kv_layout,
            kv_total_bytes,
            kv_format,
            max_ctx,
            final_norm,
            ple_proj_norm,
            inv_freq_sliding,
            inv_freq_full,
            ple_random,
        })
    }

    #[inline]
    pub fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    #[inline]
    pub fn lm_head_striped(&self) -> bool {
        self.lm_head_striped
    }

    pub(super) fn invoke_dsp_mat_ex(
        &self,
        dsp_va: u64,
        is_q3: bool,
        striped: bool,
        hi_off: u32,
        sc_off: u32,
        rows: usize,
        cols: usize,
        batch: usize,
        x: &[f32],
        y: &mut [f32],
        allow_hmx: bool,
    ) -> Result<(u64, u64, u64), String> {
        let mut dummy_mat = 0u32;
        let mut stats = [0u64; 4];
        let stripe_flag = if striped { crate::AEGON_GEMV_FLAG_STRIPE } else { 0u32 };
        if is_q3 {
            let mut total_ticks = 0u64;
            let mut t0 = 0usize;
            while t0 < batch {
                let tb = (batch - t0).min(32);
                let params = [
                    rows as u32,
                    cols as u32,
                    hi_off,
                    sc_off,
                    tb as u32,
                    1u32,
                    dsp_va as u32,
                    u32::MAX,
                    0u32,
                    stripe_flag,
                ];
                let x_sub = &x[t0 * cols..(t0 + tb) * cols];
                let y_sub = &mut y[t0 * rows..(t0 + tb) * rows];
                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                    RemoteArg { buf: RemoteBuf { pv: x_sub.as_ptr() as *mut c_void, n_len: tb * cols * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                    RemoteArg { buf: RemoteBuf { pv: y_sub.as_mut_ptr().cast(), n_len: tb * rows * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                self.rpc.invoke(self.dsp_handle, 19, 3, 2, &mut args)?;
                total_ticks += stats[1];
                t0 += tb;
            }
            Ok((total_ticks, 0, 0))
        } else if batch == 1 {
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                1u32,
                dsp_va as u32,
                u32::MAX,
                0u32,
                stripe_flag,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 3, 3, 2, &mut args)?;
            Ok((stats[1], 0, 0))
        } else {
            let try_hmx = allow_hmx && self.hmx_on && batch >= 16;
            let flags = stripe_flag | if try_hmx { crate::AEGON_GEMV_FLAG_HMX } else { 0u32 };
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                batch as u32,
                dsp_va as u32,
                0u32,
                0u32,
                flags,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: batch * cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: y.as_mut_ptr().cast(), n_len: batch * rows * 4 } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 10, 3, 2, &mut args)?;
            let (hmx_ran, hmx_fb) = if try_hmx {
                if (stats[3] & 1) != 0 { (1, 0) } else { (0, 1) }
            } else {
                (0, 0)
            };
            Ok((stats[1], hmx_ran, hmx_fb))
        }
    }

    pub(super) fn invoke_dsp_mat(
        &self,
        dsp_va: u64,
        is_q3: bool,
        striped: bool,
        hi_off: u32,
        sc_off: u32,
        rows: usize,
        cols: usize,
        batch: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<u64, String> {
        let (ticks, _, _) = self.invoke_dsp_mat_ex(
            dsp_va, is_q3, striped, hi_off, sc_off, rows, cols, batch, x, y, false,
        )?;
        Ok(ticks)
    }

    pub(super) fn invoke_dsp_mat_top2(
        &self,
        dsp_va: u64,
        striped: bool,
        sc_off: u32,
        rows: usize,
        cols: usize,
        batch: usize,
        x: &[f32],
        out_top2: &mut [crate::DspTop2],
    ) -> Result<u64, String> {
        debug_assert!((1..=4).contains(&batch) && out_top2.len() >= batch);
        let mut dummy_mat = 0u32;
        let mut stats = [0u64; 4];
        let flags = crate::AEGON_GEMV_FLAG_TOP2
            | if striped { crate::AEGON_GEMV_FLAG_STRIPE } else { 0u32 };
        if batch == 1 {
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                1u32,
                dsp_va as u32,
                u32::MAX,
                0u32,
                flags,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: out_top2.as_mut_ptr().cast(), n_len: std::mem::size_of::<crate::DspTop2>() } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 3, 3, 2, &mut args)?;
            Ok(stats[1])
        } else {
            let params = [
                rows as u32,
                cols as u32,
                sc_off,
                batch as u32,
                dsp_va as u32,
                0u32,
                0u32,
                flags,
            ];
            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: (&mut dummy_mat as *mut u32).cast(), n_len: 4 } },
                RemoteArg { buf: RemoteBuf { pv: x.as_ptr() as *mut c_void, n_len: batch * cols * 4 } },
                RemoteArg { buf: RemoteBuf { pv: params.as_ptr() as *mut c_void, n_len: std::mem::size_of_val(&params) } },
                RemoteArg { buf: RemoteBuf { pv: out_top2.as_mut_ptr().cast(), n_len: batch * std::mem::size_of::<crate::DspTop2>() } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            self.rpc.invoke(self.dsp_handle, 10, 3, 2, &mut args)?;
            Ok(stats[1])
        }
    }
    pub(crate) fn lm_head_dsp_info(&self) -> Option<(u32, u32)> {
        if !self.lm_head_is_q3
            && self.lm_head_dsp_va != 0
            && self.lm_head_dsp_va <= u32::MAX as u64
        {
            Some((self.lm_head_dsp_va as u32, self.lm_head_sc_off))
        } else {
            None
        }
    }

    pub(crate) fn kv_layout(&self) -> &[HexagonKvLayerDesc] {
        &self.kv_layout
    }

    #[inline]
    pub fn ensure_dsp_active(&self) -> Result<(), String> {
        self.dsp_lease.ensure_active_watched(&self.rpc, self.dsp_handle)
    }

    #[inline]
    pub fn yield_dsp(&self) {
        self.dsp_lease.yield_resources(&self.rpc, self.dsp_handle);
    }

    #[inline]
    pub fn force_yield_dsp(&self) {
        self.dsp_lease.force_yield_resources(&self.rpc, self.dsp_handle);
    }

    #[inline]
    pub fn is_dsp_dropped(&self) -> bool {
        self.dsp_lease.is_dropped()
    }
}

impl Drop for Gemma4HexagonModel {
    fn drop(&mut self) {
        if self.meta_dsp_va != 0 {
            self.rpc.unmap_static(self.meta_dsp_va, self.meta_size);
        }
        if !self.meta_ptr.is_null() {
            self.rpc.free_rpcmem(self.meta_ptr);
        }
        if self.ple_mp_dsp_va != 0 {
            self.rpc.unmap_static(self.ple_mp_dsp_va, self.ple_mp_size);
        }
        if !self.ple_mp_ptr.is_null() {
            self.rpc.free_rpcmem(self.ple_mp_ptr);
        }
        if self.lm_head_dsp_va != 0 {
            self.rpc.unmap_static(self.lm_head_dsp_va, self.lm_head_size);
        }
        if !self.lm_head_ptr.is_null() {
            self.rpc.free_rpcmem(self.lm_head_ptr);
        }
        for slab in &self.slabs {
            if slab.dsp_va != 0 {
                self.rpc.unmap_static(slab.dsp_va, slab.size);
            }
            self.rpc.free_rpcmem(slab.ptr);
        }
        self.rpc.close(self.dsp_handle);
    }
}

