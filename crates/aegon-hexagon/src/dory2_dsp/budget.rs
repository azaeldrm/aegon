use aegon_core::dory2::{Dory2Config, Dory2KvMode, Dory2LayerKind, Dory2Region};
use aegon_core::format::{DATA_ALIGN, DType, align_up};
use aegon_core::handoff::KvFormat;
use aegon_core::quant::q4_g32_total_bytes;
use aegon_core::weights::WeightSource;

use crate::qwen35_dsp::HEXAGON_DENSE_MAPPED_RPCMEM_BYTES;
use crate::{
    HEXAGON_CTX_GRANULARITY, alloc_dsp_mat_allow_fitq, binary_search_max_ctx,
    compute_dsp_dynamic_va_reserve_generic, dsp_va_reserve_env_override_mb, hex_kv_format_from_env,
    hex_kv_max_ctx_cap,
};

use super::desc::{
    DORY2_HVX_PREFILL_B, DORY2_MAX_DK, DORY2_MAX_PREFILL_B, DORY2_MAX_WRITES, Dory2HexStateLayout,
    Dory2LayerDesc,
};

pub(crate) const DORY2_LAYERS_PER_SLAB: usize = 8;
pub(crate) const DORY2_L2_SCRATCH_BYTES: usize = 768 * 1024;
pub(crate) const DORY2_PREFILL_L2_BYTES: usize = 13824 * 1024;
const DORY2_MAX_WORKERS: usize = 4;

pub fn dory2_scratch_peak_bytes(cfg: &Dory2Config, batch: usize) -> usize {
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let rank = cfg.adapter_rank.max(32);
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let vd = cfg.gdp_value_total();
    let dk = cfg.gdp_key_dim;
    let m = cfg.gdp_writes;
    let gdp_in_rows = cfg.gdp_in_rows();

    let alloc_b = |n_f32: usize| -> usize { align_up((n_f32 * 4) as u64, 128) as usize };
    let perm = 3 * alloc_b(batch * hs);
    let ad = alloc_b(batch * hs) + alloc_b(batch * rank) + alloc_b(batch * hs);
    let gdp_slot0 = alloc_b(batch * hs.max(vd));
    let mut gdp = gdp_slot0 + alloc_b(batch * gdp_in_rows.max(hs));
    if batch == 1 {
        let kn_thr = align_up((batch * m * dk) as u64, 32) as usize;
        let qn_thr = align_up((batch * dk) as u64, 32) as usize;
        let gr_thr = align_up((batch * 16) as u64, 32) as usize;
        gdp += alloc_b(DORY2_MAX_WORKERS * kn_thr)
            + alloc_b(DORY2_MAX_WORKERS * qn_thr)
            + alloc_b(DORY2_MAX_WORKERS * gr_thr);
    }
    let mlp = alloc_b(batch * hs) + alloc_b(batch * inter.max(hs));
    let attn_slot0 = alloc_b(batch * hs.max(q_dim));
    let attn_tail = (alloc_b(batch * q_dim) + 2 * alloc_b(batch * kv_dim)).max(alloc_b(batch * hs));
    let mut attn = attn_slot0 + attn_tail;
    if batch == 1 {
        attn += alloc_b(DORY2_MAX_WORKERS * 16384);
    }
    let seam = 2 * alloc_b(batch * hs);
    perm + ad.max(gdp).max(mlp).max(attn).max(seam)
}

pub fn dory2_max_prefill_b(cfg: &Dory2Config) -> usize {
    let mut best = 1usize;
    for b in (1..=DORY2_MAX_PREFILL_B).rev() {
        if dory2_scratch_peak_bytes(cfg, b) <= DORY2_PREFILL_L2_BYTES {
            best = b;
            break;
        }
    }
    best
}

pub fn validate_dory2_hexagon_config(cfg: &Dory2Config) -> Result<(), String> {
    cfg.validate()?;
    if cfg.hidden_size == 0 || cfg.hidden_size > 4096 || !cfg.hidden_size.is_multiple_of(256) {
        return Err(format!(
            "Hexagon Dory2 requires hidden_size in 256..=4096 (multiple of 256), got {}",
            cfg.hidden_size
        ));
    }
    if cfg.intermediate_size == 0
        || cfg.intermediate_size > 16384
        || !cfg.intermediate_size.is_multiple_of(256)
    {
        return Err(format!(
            "Hexagon Dory2 requires intermediate_size in 256..=16384 (multiple of 256), got {}",
            cfg.intermediate_size
        ));
    }
    if cfg.head_dim < 64 || cfg.head_dim > 512 || !cfg.head_dim.is_multiple_of(64) {
        return Err(format!(
            "Hexagon Dory2 requires head_dim in 64..=512 (multiple of 64), got {}",
            cfg.head_dim
        ));
    }
    let q_dim = cfg.num_attention_heads.saturating_mul(cfg.head_dim);
    let kv_dim = cfg.num_key_value_heads.saturating_mul(cfg.head_dim);
    if q_dim == 0 || q_dim > 8192 || !q_dim.is_multiple_of(256) {
        return Err(format!(
            "Hexagon Dory2 requires q_dim=n_heads*head_dim in 256..=8192 (multiple of 256), got {q_dim}"
        ));
    }
    if kv_dim == 0 || kv_dim > 4096 {
        return Err(format!(
            "Hexagon Dory2 requires kv_dim=n_kv*head_dim in 1..=4096, got {kv_dim}"
        ));
    }
    if !cfg.gdp_value_dim.is_multiple_of(32) {
        return Err(format!(
            "Hexagon Dory2 requires gdp_value_dim multiple of 32, got {}",
            cfg.gdp_value_dim
        ));
    }
    if !cfg.gdp_key_dim.is_multiple_of(32) || cfg.gdp_key_dim > DORY2_MAX_DK {
        return Err(format!(
            "Hexagon Dory2 requires gdp_key_dim in 32..={DORY2_MAX_DK} (multiple of 32), got {}",
            cfg.gdp_key_dim
        ));
    }
    let vd = cfg.gdp_value_total();
    if vd == 0 || vd > 8192 || !vd.is_multiple_of(256) {
        return Err(format!(
            "Hexagon Dory2 requires gdp_value_total in 256..=8192 (multiple of 256), got {vd}"
        ));
    }
    if cfg.gdp_writes == 0 || cfg.gdp_writes > DORY2_MAX_WRITES {
        return Err(format!(
            "Hexagon Dory2 requires gdp_writes in 1..={DORY2_MAX_WRITES}, got {}",
            cfg.gdp_writes
        ));
    }
    if cfg.conv_kernel != 4 {
        return Err(format!(
            "Hexagon Dory2 requires conv_kernel == 4, got {}",
            cfg.conv_kernel
        ));
    }
    let conv_ch = cfg.conv_channels();
    if !conv_ch.is_multiple_of(32) {
        return Err(format!(
            "Hexagon Dory2 requires conv_channels multiple of 32, got {conv_ch}"
        ));
    }
    if (cfg.n_recurrent_layers > 0 || cfg.n_output_layers > 0)
        && (cfg.adapter_rank == 0
            || cfg.adapter_rank > 4096
            || !cfg.adapter_rank.is_multiple_of(256))
    {
        return Err(format!(
            "Hexagon Dory2 requires adapter_rank in 256..=4096 (multiple of 256), got {}",
            cfg.adapter_rank
        ));
    }
    let b1_peak = dory2_scratch_peak_bytes(cfg, 1);
    if b1_peak > DORY2_L2_SCRATCH_BYTES {
        return Err(format!(
            "Hexagon Dory2 decode scratch {b1_peak} B exceeds g_l2_scratch limit {DORY2_L2_SCRATCH_BYTES} B"
        ));
    }
    let bmin_peak = dory2_scratch_peak_bytes(cfg, DORY2_HVX_PREFILL_B);
    if bmin_peak > DORY2_PREFILL_L2_BYTES {
        return Err(format!(
            "Hexagon Dory2 prefill B={DORY2_HVX_PREFILL_B} scratch {bmin_peak} B exceeds g_prefill_l2 limit {DORY2_PREFILL_L2_BYTES} B"
        ));
    }
    Ok(())
}

pub fn validate_dory2_hexagon_weights(
    cfg: &Dory2Config,
    weights: &WeightSource,
) -> Result<(), String> {
    validate_dory2_hexagon_config(cfg)?;
    if let WeightSource::Aegon(f) = weights {
        for e in &f.tensors {
            if e.ndim < 2 || e.name == "token_embd.weight" {
                continue;
            }
            if e.name == "output.weight" && e.dtype == DType::Fitq {
                return Err(
                    "Hexagon Dory2 does not support FITQ on lm_head tensor 'output.weight'".into(),
                );
            }
            let cols = e.shape[1] as usize;
            if cols % 512 == 256 {
                let plain = matches!(
                    e.dtype,
                    DType::Q4G32 | DType::Fitq | DType::F32 | DType::F16 | DType::BF16 | DType::U16
                );
                if !plain || e.had_log2() != 0 {
                    return Err(format!(
                        "Hexagon Dory2 tensor '{}' has cols={cols} (cols % 512 == 256), which is legal only for unrotated Q4_G32/Fitq/F32/F16/BF16/U16 (got {:?}, had_log2={})",
                        e.name,
                        e.dtype,
                        e.had_log2()
                    ));
                }
            }
        }
    }
    Ok(())
}

pub(crate) struct Dory2WeightBudget {
    pub total_slab_bytes: u64,
    pub seam_size: usize,
    pub lm_head_size: usize,
    pub vlayers_max_bytes: usize,
}

pub(crate) fn dory2_weight_budget_from_weights(
    weights: &WeightSource,
    cfg: &Dory2Config,
) -> Result<Dory2WeightBudget, String> {
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let vd = cfg.gdp_value_total();
    let conv_ch = cfg.conv_channels();
    let gdp_in_rows = cfg.gdp_in_rows();
    let rank = cfg.adapter_rank;
    let cond_rows = cfg.cond_rows();

    let mut total_slab_bytes = 0u64;
    let n_layers = cfg.num_layers();
    let mut start = 0usize;
    while start < n_layers {
        let end = (start + DORY2_LAYERS_PER_SLAB).min(n_layers);
        let mut cursor = 0u64;
        for l in start..end {
            let p = format!("blk.{l}");
            cursor = align_up(cursor, DATA_ALIGN);
            cursor += (hs * 4) as u64;
            match cfg.region(l) {
                Dory2Region::Input => {}
                Dory2Region::Recurrent | Dory2Region::Output => {
                    let rows = if cfg.region(l) == Dory2Region::Recurrent {
                        cond_rows
                    } else {
                        cfg.max_loops
                    };
                    for _ in 0..3 {
                        cursor = align_up(cursor, DATA_ALIGN);
                        cursor += (rows * hs * 4) as u64;
                    }
                    cursor = align_up(cursor, DATA_ALIGN);
                    cursor += (rows * rank * 4) as u64;
                    alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.loop_down.weight"), rank, hs)?;
                    alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.loop_up.weight"), hs, rank)?;
                }
            }
            match cfg.layer_kinds[l] {
                Dory2LayerKind::Gdp => {
                    alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.gdp_in.weight"), gdp_in_rows, hs)?;
                    alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.gdp_out.weight"), hs, vd)?;
                    cursor = align_up(cursor, DATA_ALIGN);
                    cursor += (conv_ch * cfg.conv_kernel * 4) as u64;
                    cursor = align_up(cursor, DATA_ALIGN);
                    cursor += (cfg.gdp_value_heads * 4) as u64;
                    cursor = align_up(cursor, DATA_ALIGN);
                    cursor += (cfg.gdp_value_heads * 4) as u64;
                    cursor = align_up(cursor, DATA_ALIGN);
                    cursor += (vd * 4) as u64;
                }
                Dory2LayerKind::Attention => {
                    alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.attn_q.weight"), q_dim, hs)?;
                    alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.attn_k.weight"), kv_dim, hs)?;
                    alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.attn_v.weight"), kv_dim, hs)?;
                    alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.attn_output.weight"), hs, q_dim)?;
                }
                Dory2LayerKind::Mlp => {
                    alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.ffn_up.weight"), inter, hs)?;
                    alloc_dsp_mat_allow_fitq(weights, &mut cursor, &format!("{p}.ffn_down.weight"), hs, inter)?;
                }
            }
        }
        total_slab_bytes += align_up(cursor.max(4096), 4096);
        start = end;
    }

    let mut seam_cursor = 0u64;
    for len in [
        hs,
        hs,
        cond_rows * hs,
        cond_rows * hs,
        cond_rows * hs,
        cond_rows * hs,
        hs,
        hs,
    ] {
        seam_cursor = align_up(seam_cursor, DATA_ALIGN);
        seam_cursor += (len * 4) as u64;
    }
    alloc_dsp_mat_allow_fitq(weights, &mut seam_cursor, "loop.state_proj.weight", hs, hs)?;
    let seam_size = align_up(seam_cursor.max(4096), 4096) as usize;

    let lm_raw = weights.q4_soa_size_bytes("output.weight")?;
    let lm_head_size = align_up(lm_raw as u64, 4096) as usize;

    let max_vlayers = cfg.virtual_layers(cfg.max_loops);
    let vlayers_max_bytes = align_up(
        (max_vlayers * std::mem::size_of::<Dory2LayerDesc>()) as u64,
        4096,
    ) as usize;

    Ok(Dory2WeightBudget {
        total_slab_bytes,
        seam_size,
        lm_head_size,
        vlayers_max_bytes,
    })
}

fn dory2_weight_budget_from_config(cfg: &Dory2Config) -> Dory2WeightBudget {
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let vd = cfg.gdp_value_total();
    let conv_ch = cfg.conv_channels();
    let gdp_in_rows = cfg.gdp_in_rows();
    let rank = cfg.adapter_rank;
    let cond_rows = cfg.cond_rows();
    let q4 = |r: usize, c: usize| -> u64 { q4_g32_total_bytes(r, c) as u64 };

    let mut total_slab_bytes = 0u64;
    let n_layers = cfg.num_layers();
    let mut start = 0usize;
    while start < n_layers {
        let end = (start + DORY2_LAYERS_PER_SLAB).min(n_layers);
        let mut cursor = 0u64;
        for l in start..end {
            cursor = align_up(cursor, DATA_ALIGN) + (hs * 4) as u64;
            match cfg.region(l) {
                Dory2Region::Input => {}
                Dory2Region::Recurrent | Dory2Region::Output => {
                    let rows = if cfg.region(l) == Dory2Region::Recurrent {
                        cond_rows
                    } else {
                        cfg.max_loops
                    };
                    for _ in 0..3 {
                        cursor = align_up(cursor, DATA_ALIGN) + (rows * hs * 4) as u64;
                    }
                    cursor = align_up(cursor, DATA_ALIGN) + (rows * rank * 4) as u64;
                    cursor = align_up(cursor, DATA_ALIGN) + q4(rank, hs);
                    cursor = align_up(cursor, DATA_ALIGN) + q4(hs, rank);
                }
            }
            match cfg.layer_kinds[l] {
                Dory2LayerKind::Gdp => {
                    cursor = align_up(cursor, DATA_ALIGN) + q4(gdp_in_rows, hs);
                    cursor = align_up(cursor, DATA_ALIGN) + q4(hs, vd);
                    cursor = align_up(cursor, DATA_ALIGN) + (conv_ch * cfg.conv_kernel * 4) as u64;
                    cursor = align_up(cursor, DATA_ALIGN) + (cfg.gdp_value_heads * 4) as u64;
                    cursor = align_up(cursor, DATA_ALIGN) + (cfg.gdp_value_heads * 4) as u64;
                    cursor = align_up(cursor, DATA_ALIGN) + (vd * 4) as u64;
                }
                Dory2LayerKind::Attention => {
                    cursor = align_up(cursor, DATA_ALIGN) + q4(q_dim, hs);
                    cursor = align_up(cursor, DATA_ALIGN) + q4(kv_dim, hs);
                    cursor = align_up(cursor, DATA_ALIGN) + q4(kv_dim, hs);
                    cursor = align_up(cursor, DATA_ALIGN) + q4(hs, q_dim);
                }
                Dory2LayerKind::Mlp => {
                    cursor = align_up(cursor, DATA_ALIGN) + q4(inter, hs);
                    cursor = align_up(cursor, DATA_ALIGN) + q4(hs, inter);
                }
            }
        }
        total_slab_bytes += align_up(cursor.max(4096), 4096);
        start = end;
    }

    let mut seam_cursor = 0u64;
    for len in [
        hs,
        hs,
        cond_rows * hs,
        cond_rows * hs,
        cond_rows * hs,
        cond_rows * hs,
        hs,
        hs,
    ] {
        seam_cursor = align_up(seam_cursor, DATA_ALIGN) + (len * 4) as u64;
    }
    seam_cursor = align_up(seam_cursor, DATA_ALIGN) + q4(hs, hs);
    let seam_size = align_up(seam_cursor.max(4096), 4096) as usize;
    let lm_head_size = align_up(q4(cfg.vocab_size, hs), 4096) as usize;
    let max_vlayers = cfg.virtual_layers(cfg.max_loops);
    let vlayers_max_bytes = align_up(
        (max_vlayers * std::mem::size_of::<Dory2LayerDesc>()) as u64,
        4096,
    ) as usize;

    Dory2WeightBudget {
        total_slab_bytes,
        seam_size,
        lm_head_size,
        vlayers_max_bytes,
    }
}

pub(crate) fn dory2_va_reserve_bytes(cfg: &Dory2Config) -> u64 {
    compute_dsp_dynamic_va_reserve_generic(
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.hidden_size,
        1,
        dory2_max_prefill_b(cfg),
        false,
        dsp_va_reserve_env_override_mb(),
    )
}

pub(crate) fn dory2_mandatory_mapped_bytes(wb: &Dory2WeightBudget, state_bytes: usize) -> u64 {
    wb.total_slab_bytes
        .saturating_add(wb.seam_size as u64)
        .saturating_add(wb.vlayers_max_bytes as u64)
        .saturating_add(state_bytes as u64)
}

fn dory2_static_mapped_bytes(wb: &Dory2WeightBudget, state_bytes: usize) -> u64 {
    dory2_mandatory_mapped_bytes(wb, state_bytes).saturating_add(wb.lm_head_size as u64)
}

#[inline]
pub fn dory2_should_try_dsp_lm_head(
    mandatory_bytes: u64,
    lm_head_bytes: u64,
    va_reserve_bytes: u64,
    window_bytes: u64,
    mem_available_bytes: Option<u64>,
    margin_bytes: u64,
) -> bool {
    if lm_head_bytes == 0 {
        return false;
    }
    let fits_window = mandatory_bytes
        .saturating_add(lm_head_bytes)
        .saturating_add(va_reserve_bytes)
        <= window_bytes;
    if !fits_window {
        return false;
    }
    match mem_available_bytes {
        None => true,
        Some(avail) => {
            mandatory_bytes.saturating_add(lm_head_bytes) <= avail.saturating_sub(margin_bytes)
        }
    }
}

pub fn planned_dory2_hexagon_bytes_from_config(
    cfg: &Dory2Config,
    max_ctx: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
    fmt: KvFormat,
) -> Result<u64, String> {
    validate_dory2_hexagon_config(cfg)?;
    if loops < 1 || loops > cfg.max_loops {
        return Err(format!("dory2 loops {loops} out of range 1..={}", cfg.max_loops));
    }
    let wb = dory2_weight_budget_from_config(cfg);
    let st = Dory2HexStateLayout::from_config(cfg, max_ctx, loops, kv_mode, fmt);
    Ok(dory2_static_mapped_bytes(&wb, st.total_bytes))
}

pub fn planned_dory2_hexagon_bytes_with_format(
    weights: &WeightSource,
    max_ctx: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
    fmt: KvFormat,
) -> Result<u64, String> {
    let cfg = weights.load_dory2_config()?;
    validate_dory2_hexagon_weights(&cfg, weights)?;
    if loops < 1 || loops > cfg.max_loops {
        return Err(format!("dory2 loops {loops} out of range 1..={}", cfg.max_loops));
    }
    let wb = dory2_weight_budget_from_weights(weights, &cfg)?;
    let st = Dory2HexStateLayout::from_config(&cfg, max_ctx, loops, kv_mode, fmt);
    let mandatory = dory2_mandatory_mapped_bytes(&wb, st.total_bytes);
    let va_reserve = dory2_va_reserve_bytes(&cfg);
    let use_dsp_lm = dory2_should_try_dsp_lm_head(
        mandatory,
        wb.lm_head_size as u64,
        va_reserve,
        HEXAGON_DENSE_MAPPED_RPCMEM_BYTES,
        aegon_core::mem_guard::read_mem_available_bytes(),
        aegon_core::mem_guard::mem_margin_bytes(),
    );
    Ok(mandatory.saturating_add(if use_dsp_lm { wb.lm_head_size as u64 } else { 0 }))
}

pub fn planned_dory2_hexagon_bytes(
    weights: &WeightSource,
    max_ctx: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
) -> Result<u64, String> {
    let fmt = hex_kv_format_from_env()?;
    planned_dory2_hexagon_bytes_with_format(weights, max_ctx, loops, kv_mode, fmt)
}

pub fn dory2_max_hexagon_ctx_from_config(
    cfg: &Dory2Config,
    loops: usize,
    kv_mode: Dory2KvMode,
    fmt: KvFormat,
) -> Result<usize, String> {
    validate_dory2_hexagon_config(cfg)?;
    if loops < 1 || loops > cfg.max_loops {
        return Err(format!("dory2 loops {loops} out of range 1..={}", cfg.max_loops));
    }
    let wb = dory2_weight_budget_from_config(cfg);
    let va_reserve = dory2_va_reserve_bytes(cfg);
    let fixed = dory2_static_mapped_bytes(&wb, 0).saturating_add(va_reserve);
    let ceiling = hex_kv_max_ctx_cap(fmt).min(cfg.max_position_embeddings)
        & !(HEXAGON_CTX_GRANULARITY - 1);
    Ok(binary_search_max_ctx(ceiling, |ctx| {
        let st = Dory2HexStateLayout::from_config(cfg, ctx, loops, kv_mode, fmt);
        fixed.saturating_add(st.total_bytes as u64) <= HEXAGON_DENSE_MAPPED_RPCMEM_BYTES
    }))
}

pub fn dory2_max_hexagon_ctx(
    weights: &WeightSource,
    loops: usize,
    kv_mode: Dory2KvMode,
    fmt: KvFormat,
) -> Result<usize, String> {
    let cfg = weights.load_dory2_config()?;
    validate_dory2_hexagon_weights(&cfg, weights)?;
    if loops < 1 || loops > cfg.max_loops {
        return Err(format!("dory2 loops {loops} out of range 1..={}", cfg.max_loops));
    }
    let wb = dory2_weight_budget_from_weights(weights, &cfg)?;
    let va_reserve = dory2_va_reserve_bytes(&cfg);
    let fixed = dory2_static_mapped_bytes(&wb, 0).saturating_add(va_reserve);
    let ceiling = hex_kv_max_ctx_cap(fmt).min(cfg.max_position_embeddings)
        & !(HEXAGON_CTX_GRANULARITY - 1);
    Ok(binary_search_max_ctx(ceiling, |ctx| {
        let st = Dory2HexStateLayout::from_config(&cfg, ctx, loops, kv_mode, fmt);
        fixed.saturating_add(st.total_bytes as u64) <= HEXAGON_DENSE_MAPPED_RPCMEM_BYTES
    }))
}

pub(crate) fn check_dory2_hexagon_memory_fit(
    cfg: &Dory2Config,
    static_model_bytes: u64,
    vlayers_bytes: usize,
    state_bytes: usize,
    max_ctx: usize,
    loops: usize,
    kv_mode: Dory2KvMode,
    fmt: KvFormat,
) -> Result<(), String> {
    let fmt_cap = hex_kv_max_ctx_cap(fmt);
    if max_ctx == 0 || max_ctx > fmt_cap {
        return Err(format!(
            "Hexagon Dory2 max_ctx={max_ctx} out of range 1..={fmt_cap} for kv_format={fmt:?}"
        ));
    }
    let va_reserve = dory2_va_reserve_bytes(cfg);
    let needed = static_model_bytes
        .saturating_add(vlayers_bytes as u64)
        .saturating_add(state_bytes as u64)
        .saturating_add(va_reserve);
    if needed > HEXAGON_DENSE_MAPPED_RPCMEM_BYTES {
        let max_fit = dory2_max_hexagon_ctx_from_config(cfg, loops, kv_mode, fmt).unwrap_or(0);
        return Err(format!(
            "Hexagon Dory2 mapped memory {:.1} MiB (weights+lm+seam {:.1} MiB + state {:.1} MiB + reserve {:.1} MiB) exceeds 3084 MiB dense CDSP VA window for max_ctx={max_ctx}, loops={loops}, kv_mode={kv_mode:?} (max fitting ctx ≈ {max_fit})",
            needed as f64 / 1_048_576.0,
            static_model_bytes as f64 / 1_048_576.0,
            state_bytes as f64 / 1_048_576.0,
            va_reserve as f64 / 1_048_576.0,
        ));
    }
    Ok(())
}
