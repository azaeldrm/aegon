//! Routed experts: mixed-precision planning, quantizing and writing the expert records.

use super::*;

/// Validate that `src_path` is an existing `.aegon` archive of the exact same `GqaDense-MoE`
/// model whose routed-expert records (`blk.L.exps_*` and `blk.L.exps_map`) match shapes,
/// formats, alignment, and rotation rules so they can be copied byte-for-byte.
pub(super) fn validate_copy_experts_source(
    src_path: &Path,
    cfg: &Qwen35Config,
    align_experts_4k: bool,
) -> Result<AegonFile, PackError> {
    let moe = cfg.moe.as_ref().ok_or_else(|| {
        PackError::InvalidArg("--copy-experts-from is only supported for MoE models".into())
    })?;
    let af = AegonFile::open(src_path).map_err(|e| {
        PackError::Format(format!(
            "open --copy-experts-from '{}': {e}",
            src_path.display()
        ))
    })?;
    if af.header.arch_id != ArchId::GqaDense {
        return Err(PackError::Format(format!(
            "--copy-experts-from '{}' arch {:?} != GqaDense",
            src_path.display(),
            af.header.arch_id
        )));
    }
    let src_cfg = Qwen35Config::from_json_bytes(af.config_bytes()).map_err(|e| {
        PackError::Format(format!(
            "--copy-experts-from '{}' invalid Qwen35Config: {e}",
            src_path.display()
        ))
    })?;
    let src_moe = src_cfg.moe.as_ref().ok_or_else(|| {
        PackError::Format(format!(
            "--copy-experts-from '{}' is not a MoE archive",
            src_path.display()
        ))
    })?;
    if src_cfg.num_hidden_layers != cfg.num_hidden_layers
        || src_cfg.hidden_size != cfg.hidden_size
        || src_moe.num_experts != moe.num_experts
        || src_moe.top_k != moe.top_k
        || src_moe.expert_intermediate != moe.expert_intermediate
        || src_moe.first_moe_layer != moe.first_moe_layer
    {
        return Err(PackError::Format(format!(
            "--copy-experts-from '{}' model mismatch: src=(layers={}, hidden={}, experts={}, top_k={}, exp_inter={}, first_moe={}) vs dst=(layers={}, hidden={}, experts={}, top_k={}, exp_inter={}, first_moe={})",
            src_path.display(),
            src_cfg.num_hidden_layers,
            src_cfg.hidden_size,
            src_moe.num_experts,
            src_moe.top_k,
            src_moe.expert_intermediate,
            src_moe.first_moe_layer,
            cfg.num_hidden_layers,
            cfg.hidden_size,
            moe.num_experts,
            moe.top_k,
            moe.expert_intermediate,
            moe.first_moe_layer,
        )));
    }

    for l in 0..moe.first_moe_layer {
        if af.moe_experts.contains_key(&l) {
            return Err(PackError::Format(format!(
                "--copy-experts-from '{}' has unexpected expert records on dense layer {l}",
                src_path.display()
            )));
        }
    }

    for l in moe.first_moe_layer..cfg.num_hidden_layers {
        let tbl = af.moe_experts.get(&l).ok_or_else(|| {
            PackError::Format(format!(
                "--copy-experts-from '{}' missing .aegon 2D expert records for layer {l}",
                src_path.display()
            ))
        })?;
        if tbl.slots.len() != moe.num_experts {
            return Err(PackError::Format(format!(
                "--copy-experts-from '{}' layer {l} has {} experts != {}",
                src_path.display(),
                tbl.slots.len(),
                moe.num_experts
            )));
        }
        let had = tbl.had_log2;
        if had != 0 && had != 6 && had != 7 {
            return Err(PackError::Format(format!(
                "--copy-experts-from '{}' layer {l} unsupported expert had_log2={had}",
                src_path.display()
            )));
        }
        if had > 0 {
            let blk = 1usize << had;
            if cfg.hidden_size % blk != 0 || moe.expert_intermediate % blk != 0 {
                return Err(PackError::Format(format!(
                    "--copy-experts-from '{}' layer {l} expert had_log2={had} incompatible with hidden={} exp_inter={}",
                    src_path.display(),
                    cfg.hidden_size,
                    moe.expert_intermediate
                )));
            }
        }

        let mut total_rows = 0usize;
        let mut present_cnt = 0usize;
        for fmt in ExpertDType::ALL {
            let name = fmt.tensor_name(l);
            if let Ok((entry, bytes)) = af.tensor(&name) {
                present_cnt += 1;
                if entry.ndim != 2 {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' ndim {} != 2",
                        src_path.display(),
                        entry.ndim
                    )));
                }
                if entry.dtype != fmt.dtype() {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' dtype {:?} != {:?}",
                        src_path.display(),
                        entry.dtype,
                        fmt.dtype()
                    )));
                }
                if entry.is_expert_align_4k() != align_experts_4k {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' align_4k={} != requested align_experts_4k={align_experts_4k}",
                        src_path.display(),
                        entry.is_expert_align_4k()
                    )));
                }
                if entry.had_log2() != had {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' had_log2={} != layer had_log2={had}",
                        src_path.display(),
                        entry.had_log2()
                    )));
                }
                let raw_rec = fmt.record_bytes(cfg.hidden_size, moe.expert_intermediate) as u64;
                let exp_stride = if align_experts_4k {
                    align_up(raw_rec, EXPERT_ALIGN)
                } else {
                    raw_rec
                };
                if entry.shape[1] != exp_stride {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' stride {} != expected {exp_stride}",
                        src_path.display(),
                        entry.shape[1]
                    )));
                }
                let exp_bytes = entry
                    .shape[0]
                    .checked_mul(entry.shape[1])
                    .ok_or_else(|| PackError::Format(format!("'{name}' byte size overflow")))?;
                if entry.data_size != exp_bytes || bytes.len() as u64 != exp_bytes {
                    return Err(PackError::Format(format!(
                        "--copy-experts-from '{}' tensor '{name}' size {} != {}",
                        src_path.display(),
                        entry.data_size,
                        exp_bytes
                    )));
                }
                total_rows += entry.shape[0] as usize;
            }
        }
        if total_rows != moe.num_experts {
            return Err(PackError::Format(format!(
                "--copy-experts-from '{}' layer {l} total expert rows {total_rows} != {}",
                src_path.display(),
                moe.num_experts
            )));
        }
        let map_name = format!("blk.{l}.exps_map");
        if present_cnt > 1 {
            let (me, mb) = af.tensor(&map_name).map_err(|_| {
                PackError::Format(format!(
                    "--copy-experts-from '{}' layer {l} has {present_cnt} expert tensors but missing '{map_name}'",
                    src_path.display()
                ))
            })?;
            if me.dtype != DType::U16
                || me.ndim != 1
                || me.shape[0] as usize != moe.num_experts
                || mb.len() != moe.num_experts * 2
                || me.flags != 0
            {
                return Err(PackError::Format(format!(
                    "--copy-experts-from '{}' invalid '{map_name}' metadata",
                    src_path.display()
                )));
            }
        }
    }

    Ok(af)
}

/// Copy one MoE layer's routed-expert records (`blk.L.exps_*`) and optional `blk.L.exps_map`
/// byte-for-byte from a validated source `AegonFile` into `writer`.
pub(super) fn copy_moe_layer_aegon_records(
    src_af: &AegonFile,
    layer: usize,
    num_layers: usize,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<u64, PackError> {
    const CHUNK: usize = 16 * 1024 * 1024;
    let mut layer_bytes = 0u64;
    let stage = format!(
        "Copying layer {}/{} routed experts",
        layer + 1,
        num_layers
    );
    for fmt in ExpertDType::ALL {
        let name = fmt.tensor_name(layer);
        if let Ok((entry, bytes)) = src_af.tensor(&name) {
            let tidx = writer
                .begin_streaming_tensor_with_flags(
                    &name,
                    entry.dtype,
                    &entry.shape[..entry.ndim as usize],
                    entry.flags,
                )
                .map_err(PackError::Io)?;
            for chunk in bytes.chunks(CHUNK) {
                writer.write_tensor_chunk(tidx, chunk).map_err(PackError::Io)?;
            }
            let len = bytes.len() as u64;
            match fmt {
                ExpertDType::Q2G64 => {
                    stats.q2_g64_tensors += 1;
                    stats.q2_g64_bytes += len;
                }
                ExpertDType::Q2G32 => {
                    stats.q2_g32_tensors += 1;
                    stats.q2_g32_bytes += len;
                }
                ExpertDType::Q3G32 => {
                    stats.q3_tensors += 1;
                    stats.q3_bytes += len;
                }
                ExpertDType::Q4G32 => {
                    stats.q4_soa_tensors += 1;
                    stats.q4_soa_bytes += len;
                }
            }
            if entry.had_log2() > 0 {
                stats.rotated_tensors += 1;
            }
            layer_bytes += len;
            tracker.advance(len, stage.clone())?;
        }
    }
    let map_name = format!("blk.{layer}.exps_map");
    if let Ok((entry, bytes)) = src_af.tensor(&map_name) {
        writer
            .add_tensor_with_flags(
                &map_name,
                entry.dtype,
                &entry.shape[..entry.ndim as usize],
                entry.flags,
                bytes,
            )
            .map_err(PackError::Io)?;
        let len = bytes.len() as u64;
        layer_bytes += len;
        tracker.advance(len, stage)?;
    }
    Ok(layer_bytes)
}

// ---------------------------------------------------------------------------
// WeightSource (GGUF + HF Safetensors) shared packing helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(super) enum PackMatSrc<'a> {
    Gguf {
        ggml_type: crate::gguf::GgmlType,
        bytes: &'a [u8],
        row_in: usize,
    },
    HfVirtual {
        w: &'a WeightSource,
        name: &'a str,
    },
}

impl<'a> PackMatSrc<'a> {
    pub(super) fn open(w: &'a WeightSource, name: &'a str) -> Result<(Self, usize, usize), PackError> {
        match w.matrix(name) {
            Ok(TensorView::Gguf {
                ggml_type,
                bytes,
                rows,
                cols,
            }) => {
                let row_in = ggml_type.row_bytes(cols).map_err(PackError::Format)?;
                Ok((
                    Self::Gguf {
                        ggml_type,
                        bytes,
                        row_in,
                    },
                    rows,
                    cols,
                ))
            }
            Ok(_) => Err(PackError::Format(format!(
                "expected GGUF/HF matrix for {name}"
            ))),
            Err(_) if matches!(w, WeightSource::HfSafetensors(_)) => {
                let (rows, cols) = w.matrix_shape(name).map_err(PackError::Format)?;
                Ok((Self::HfVirtual { w, name }, rows, cols))
            }
            Err(e) => Err(PackError::Format(e)),
        }
    }

    #[inline]
    pub(super) fn read_row(&self, r: usize, dst: &mut [f32]) -> Result<(), String> {
        match *self {
            Self::Gguf {
                ggml_type,
                bytes,
                row_in,
            } => dequantize_gguf_row(ggml_type, &bytes[r * row_in..(r + 1) * row_in], dst),
            Self::HfVirtual { w, name } => w.read_matrix_row_f32(name, r, dst),
        }
    }
}

/// Optional test-only env hook `AEGON_PACK_TEST_MIXED_Q3_FRAC` (in `(0.0, 1.0)`) to emit a
/// data-free mixed `Q2_G64`/`Q3_G32` per-expert layout pack for format/runtime verification.
pub(super) fn parse_test_mixed_q3_frac_env() -> Result<Option<f64>, PackError> {
    let Ok(raw) = std::env::var("AEGON_PACK_TEST_MIXED_Q3_FRAC") else {
        return Ok(None);
    };
    let s = raw.trim();
    if s.is_empty() {
        return Ok(None);
    }
    let v = s.parse::<f64>().map_err(|_| {
        PackError::InvalidArg(format!(
            "invalid AEGON_PACK_TEST_MIXED_Q3_FRAC='{s}' (expected float in (0.0, 1.0))"
        ))
    })?;
    if !v.is_finite() || v <= 0.0 || v >= 1.0 {
        return Err(PackError::InvalidArg(format!(
            "invalid AEGON_PACK_TEST_MIXED_Q3_FRAC={v} (expected strictly inside (0.0, 1.0))"
        )));
    }
    Ok(Some(v))
}

/// Deterministic interleaved `{Q2_G64, Q3_G32}` assignment with `~q3_frac` of experts in `Q3_G32`.
pub(super) fn make_data_free_mixed_layer_dtypes(num_experts: usize, q3_frac: f64) -> Vec<ExpertDType> {
    if num_experts == 0 {
        return Vec::new();
    }
    let n_q3 = if num_experts == 1 {
        usize::from(q3_frac >= 0.5)
    } else {
        ((num_experts as f64) * q3_frac)
            .round()
            .clamp(1.0, (num_experts - 1) as f64) as usize
    };
    (0..num_experts)
        .map(|e| {
            if ((e + 1) * n_q3) / num_experts > (e * n_q3) / num_experts {
                ExpertDType::Q3G32
            } else {
                ExpertDType::Q2G64
            }
        })
        .collect()
}

/// Shared Stage 3 Pass 1: sensitivity scan + SuMoE `S_max` + shrunk MCKP mixed-precision planner
/// for any MoE architecture (`Qwen4Moe`, `GqaDense-MoE`, etc.).
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_moe_mixed_alloc<FL, FR>(
    first_moe_layer: usize,
    num_layers: usize,
    num_experts: usize,
    hs: usize,
    moe_inter: usize,
    exp_had: u32,
    opts: &PackOptions,
    calib_ctx: Option<(&Path, &CalibMeta, &CalibSplit)>,
    gptq_threads: usize,
    tracker: &mut ProgressTracker<'_>,
    load_expert: FL,
    release_layer: FR,
) -> Result<Option<MixedAllocPlan>, PackError>
where
    FL: Fn(usize, usize, &mut [f32], &mut [f32], &mut [f32]) -> Result<(), String> + Sync,
    FR: Fn(usize),
{
    let Some(budget) = opts.moe_mixed_budget else {
        return Ok(None);
    };
    if (hs % 64 != 0) || (moe_inter % 64 != 0) {
        return Err(PackError::Format(format!(
            "--moe-mixed requires hidden_size ({hs}) and moe_intermediate_size ({moe_inter}) divisible by 64"
        )));
    }
    if num_experts > EXPS_MAP_MAX_LOCAL_IDX + 1 {
        return Err(PackError::Format(format!(
            "--moe-mixed supports at most {} experts per layer (got {})",
            EXPS_MAP_MAX_LOCAL_IDX + 1,
            num_experts
        )));
    }
    let (calib_dir, calib_meta, calib_split) = calib_ctx
        .ok_or_else(|| PackError::InvalidArg("--moe-mixed requires --calib".into()))?;
    let moe_layers = num_layers.saturating_sub(first_moe_layer);
    let t_sens = Instant::now();
    let mut all_sens: Vec<ExpertSensitivity> = Vec::with_capacity(moe_layers * num_experts);
    for (li, l) in (first_moe_layer..num_layers).enumerate() {
        tracker.emit(
            format!(
                "Analyzing layer {}/{} expert sensitivity",
                l + 1,
                num_layers
            ),
            0.005 + 0.014 * (li as f32 / moe_layers.max(1) as f32),
        )?;
        let calib_layer = CalibLayer::load(calib_dir, calib_meta, l, exp_had, gptq_threads)
            .map_err(PackError::Format)?;
        let load_ref = &load_expert;
        let layer_sens = compute_layer_expert_sensitivities_with(
            &calib_layer,
            l,
            hs,
            moe_inter,
            num_experts,
            exp_had,
            calib_split.fit_tokens,
            gptq_threads,
            |eid, wg, wu, wd| load_ref(l, eid, wg, wu, wd),
        )
        .map_err(PackError::Format)?;
        release_layer(l);
        all_sens.extend(layer_sens);
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_layer_norm {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-layer-norm".into(),
        ));
    }
    if opts.moe_mixed_per_layer && opts.moe_mixed_pin_edge_layers > 0 {
        return Err(PackError::InvalidArg(
            "--moe-mixed-per-layer cannot be combined with --moe-mixed-pin-edge-layers".into(),
        ));
    }
    let mixed_cfg = MixedAllocConfig {
        budget,
        alpha: opts.moe_mixed_alpha,
        layer_normalized: opts.moe_mixed_layer_norm,
        per_layer: opts.moe_mixed_per_layer,
        pin_super: opts.moe_mixed_pin_super,
        pin_edge_layers: opts.moe_mixed_pin_edge_layers,
    };
    let plan = allocate_mixed_experts_from_layer(
        &all_sens,
        first_moe_layer,
        num_layers,
        num_experts,
        hs,
        moe_inter,
        mixed_cfg,
    )
    .map_err(PackError::InvalidArg)?;
    if opts.verbose_stderr {
        eprintln!(
            "Sensitivity scan completed in {:.1}s",
            t_sens.elapsed().as_secs_f64()
        );
        plan.print_stderr();
    }
    Ok(Some(plan))
}

pub(super) enum MoeLayerPackPlan<'a> {
    Mixed(&'a [ExpertDType]),
    Homogeneous { fmt: ExpertDType, use_mse: bool },
}

fn rtn_quantize_matrix_with_mse(
    w: &[f32],
    rows: usize,
    cols: usize,
    fmt: ExpertDType,
    use_mse: bool,
    dst: &mut [u8],
) {
    if fmt == ExpertDType::Q2G32 && !use_mse {
        dst.fill(0);
        let sc_off = q2_g32_scales_offset(rows, cols);
        let n_groups = cols / 32;
        let q_stride = cols / 4;
        let s_stride = n_groups * 2;
        let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
        let mut sc_tmp = vec![0u16; n_groups];
        for r in 0..rows {
            quantize_row_q2_g32(
                &w[r * cols..(r + 1) * cols],
                &mut qs_all[r * q_stride..(r + 1) * q_stride],
                &mut sc_tmp,
            );
            let sd = &mut sc_rest[r * s_stride..(r + 1) * s_stride];
            for (g, &h) in sc_tmp.iter().enumerate() {
                sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
    } else {
        rtn_quantize_matrix_fmt(w, rows, cols, fmt, dst);
    }
}

/// Shared per-expert record packer for one MoE layer (`blk.L.exps_*` + optional `blk.L.exps_map`),
/// supporting both homogeneous and mixed `{Q2_G64, Q3_G32}` formats, with or without GPTQ calibration.
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_moe_layer_aegon_records<FL>(
    layer: usize,
    num_layers: usize,
    num_experts: usize,
    hs: usize,
    moe_inter: usize,
    exp_had: u32,
    exp_flags: u32,
    align_experts_4k: bool,
    plan: MoeLayerPackPlan<'_>,
    calib_ctx: Option<(&Path, &CalibMeta, &CalibSplit)>,
    do_calib_eval: bool,
    gptq_threads: usize,
    verbose: bool,
    chunk_buf: &mut [u8],
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
    load_expert_f32_rot: FL,
) -> Result<(Option<LayerCalibMetrics>, f64), PackError>
where
    FL: Fn(usize, &mut [f32], &mut [f32], &mut [f32]) -> Result<(), String> + Sync,
{
    let p = format!("blk.{layer}");
    match plan {
        MoeLayerPackPlan::Mixed(layer_dtypes) => {
            if layer_dtypes.len() != num_experts {
                return Err(PackError::Format(format!(
                    "layer {layer} mixed plan len {} != num_experts {num_experts}",
                    layer_dtypes.len()
                )));
            }
            let mut q2g64_eids = Vec::new();
            let mut q3g32_eids = Vec::new();
            for (eid, &dt) in layer_dtypes.iter().enumerate() {
                match dt {
                    ExpertDType::Q2G64 => q2g64_eids.push(eid),
                    ExpertDType::Q3G32 => q3g32_eids.push(eid),
                    other => {
                        return Err(PackError::Format(format!(
                            "unexpected format {other:?} in mixed plan"
                        )));
                    }
                }
            }

            let t_exp = Instant::now();
            let calib_layer = match calib_ctx {
                Some((calib_dir, calib_meta, _)) => Some(
                    CalibLayer::load(calib_dir, calib_meta, layer, exp_had, gptq_threads)
                        .map_err(PackError::Format)?,
                ),
                None => None,
            };
            let fit_tokens = calib_ctx.map(|(_, _, s)| s.fit_tokens).unwrap_or(0);
            let use_gptq = calib_layer.is_some() && fit_tokens > 0;
            let (u_gu_q2, u_gu_q3, fit_routes, eval_routes) = if let (Some(cl), Some((_, _, split))) =
                (calib_layer.as_ref(), calib_ctx)
                && use_gptq
            {
                let h_layer = compute_hessian(
                    &cl.x_rot[..split.fit_tokens * hs],
                    split.fit_tokens,
                    hs,
                    None,
                    gptq_threads,
                );
                let u_q2 = if !q2g64_eids.is_empty() {
                    Some(compute_hinv_chol(&h_layer, hs, GPTQ_DAMP_GATE_UP))
                } else {
                    None
                };
                let u_q3 = if !q3g32_eids.is_empty() {
                    Some(compute_hinv_chol(&h_layer, hs, GPTQ_DAMP_Q3_GATE_UP))
                } else {
                    None
                };
                let fr = cl.expert_routes(0, split.fit_tokens, num_experts);
                let er = if do_calib_eval {
                    Some(cl.expert_routes(split.eval_start, split.total_tokens, num_experts))
                } else {
                    None
                };
                (u_q2, u_q3, Some(fr), er)
            } else {
                (None, None, None, None)
            };

            let mut layer_metrics = LayerCalibMetrics {
                layer,
                ..Default::default()
            };
            let mut packed_in_layer = 0usize;
            let mut layer_exp_bytes = 0u64;

            for (fmt, eids_list, u_gu_opt) in [
                (ExpertDType::Q2G64, &q2g64_eids, u_gu_q2.as_deref()),
                (ExpertDType::Q3G32, &q3g32_eids, u_gu_q3.as_deref()),
            ] {
                if eids_list.is_empty() {
                    continue;
                }
                let payload_bytes = fmt.record_bytes(hs, moe_inter);
                let stride = if align_experts_4k {
                    align_up(payload_bytes as u64, EXPERT_ALIGN) as usize
                } else {
                    payload_bytes
                };
                let fg_bytes = fmt.gate_bytes(hs, moe_inter);
                let fu_bytes = fg_bytes;
                let fd_bytes = fmt.down_bytes(hs, moe_inter);
                let tidx = writer
                    .begin_streaming_tensor_with_flags(
                        &fmt.tensor_name(layer),
                        fmt.dtype(),
                        &[eids_list.len() as u64, stride as u64],
                        exp_flags,
                    )
                    .map_err(PackError::Io)?;
                let max_slots = (chunk_buf.len() / stride).max(1);
                let chunk_n = gptq_threads.min(eids_list.len()).min(max_slots).max(1);
                let mut pos_i = 0usize;
                while pos_i < eids_list.len() {
                    let take = chunk_n.min(eids_list.len() - pos_i);
                    let slice = &mut chunk_buf[..take * stride];
                    slice.fill(0);
                    let calib_ref = calib_layer.as_ref();
                    let fr_ref = fit_routes.as_deref();
                    let er_ref = eval_routes.as_deref();
                    let load_ref = &load_expert_f32_rot;
                    let first_err: Mutex<Option<String>> = Mutex::new(None);
                    let mut slot_metrics = vec![LayerCalibMetrics::default(); take];
                    let sub_eids = &eids_list[pos_i..pos_i + take];
                    std::thread::scope(|s| {
                        let mut rem = slice;
                        for (k, slot_m) in slot_metrics.iter_mut().enumerate() {
                            let (esl, next) = rem.split_at_mut(stride);
                            rem = next;
                            let eid = sub_eids[k];
                            let err_ref = &first_err;
                            s.spawn(move || {
                                let (g_sl, rest) = esl.split_at_mut(fg_bytes);
                                let (u_sl, rest2) = rest.split_at_mut(fu_bytes);
                                let d_sl = &mut rest2[..fd_bytes];
                                let res = (|| -> Result<LayerCalibMetrics, String> {
                                    let mut wg = vec![0.0f32; moe_inter * hs];
                                    let mut wu = vec![0.0f32; moe_inter * hs];
                                    let mut wd = vec![0.0f32; hs * moe_inter];
                                    load_ref(eid, &mut wg, &mut wu, &mut wd)?;
                                    if let (Some(u_gu), Some(fr), Some(cl)) =
                                        (u_gu_opt, fr_ref, calib_ref)
                                    {
                                        let ev = er_ref.map(|er| er[eid].as_slice());
                                        Ok(pack_expert_gptq_fmt(
                                            eid,
                                            hs,
                                            moe_inter,
                                            exp_had,
                                            fmt,
                                            &mut wg,
                                            &mut wu,
                                            &mut wd,
                                            u_gu,
                                            cl,
                                            fit_tokens,
                                            &fr[eid],
                                            ev,
                                            g_sl,
                                            u_sl,
                                            d_sl,
                                        ))
                                    } else {
                                        rtn_quantize_matrix_fmt(&wg, moe_inter, hs, fmt, g_sl);
                                        rtn_quantize_matrix_fmt(&wu, moe_inter, hs, fmt, u_sl);
                                        rtn_quantize_matrix_fmt(&wd, hs, moe_inter, fmt, d_sl);
                                        Ok(LayerCalibMetrics::default())
                                    }
                                })();
                                match res {
                                    Ok(m) => *slot_m = m,
                                    Err(e) => {
                                        let mut guard = err_ref.lock().unwrap();
                                        if guard.is_none() {
                                            *guard = Some(e);
                                        }
                                    }
                                }
                            });
                        }
                    });
                    if let Some(e) = first_err.into_inner().unwrap() {
                        return Err(PackError::Format(e));
                    }
                    for m in &slot_metrics {
                        layer_metrics.accumulate(m);
                    }
                    let chunk_bytes = take * stride;
                    writer
                        .write_tensor_chunk(tidx, &chunk_buf[..chunk_bytes])
                        .map_err(PackError::Io)?;
                    pos_i += take;
                    packed_in_layer += take;
                    tracker.advance(
                        chunk_bytes as u64,
                        format!(
                            "Packing layer {}/{} mixed experts ({}/{})",
                            layer + 1,
                            num_layers,
                            packed_in_layer,
                            num_experts
                        ),
                    )?;
                }
                let fmt_bytes = (eids_list.len() as u64) * (stride as u64);
                layer_exp_bytes += fmt_bytes;
                match fmt {
                    ExpertDType::Q2G64 => {
                        stats.q2_g64_tensors += 1;
                        stats.q2_g64_bytes += fmt_bytes;
                    }
                    ExpertDType::Q3G32 => {
                        stats.q3_tensors += 1;
                        stats.q3_bytes += fmt_bytes;
                    }
                    _ => {}
                }
                if exp_had > 0 {
                    stats.rotated_tensors += 1;
                }
            }

            // Write blk.L.exps_map ONLY when the layer is mixed (omitted when homogeneous).
            if !q2g64_eids.is_empty() && !q3g32_eids.is_empty() {
                let mut map_bytes = vec![0u8; num_experts * 2];
                for (local_idx, &eid) in q2g64_eids.iter().enumerate() {
                    let entry = encode_expert_map_entry(ExpertDType::Q2G64, local_idx)
                        .map_err(PackError::Format)?;
                    map_bytes[eid * 2..eid * 2 + 2].copy_from_slice(&entry.to_le_bytes());
                }
                for (local_idx, &eid) in q3g32_eids.iter().enumerate() {
                    let entry = encode_expert_map_entry(ExpertDType::Q3G32, local_idx)
                        .map_err(PackError::Format)?;
                    map_bytes[eid * 2..eid * 2 + 2].copy_from_slice(&entry.to_le_bytes());
                }
                writer
                    .add_tensor(
                        &format!("{p}.exps_map"),
                        DType::U16,
                        &[num_experts as u64],
                        &map_bytes,
                    )
                    .map_err(PackError::Io)?;
            }

            let elapsed = if calib_ctx.is_some() {
                t_exp.elapsed().as_secs_f64()
            } else {
                0.0
            };
            if verbose && do_calib_eval && calib_ctx.is_some() {
                eprintln!(
                    "  [MIX L{:02} Q3={:>3}/Q2_64={:>3}] gate {:.5}->{:.5} | up {:.5}->{:.5} | down {:.5}->{:.5} | e2e {:.5}->{:.5} | cold={} ({:.1}s)",
                    layer,
                    q3g32_eids.len(),
                    q2g64_eids.len(),
                    layer_metrics.gate.rtn_rel(),
                    layer_metrics.gate.gptq_rel(),
                    layer_metrics.up.rtn_rel(),
                    layer_metrics.up.gptq_rel(),
                    layer_metrics.down.rtn_rel(),
                    layer_metrics.down.gptq_rel(),
                    layer_metrics.ffn_e2e.rtn_rel(),
                    layer_metrics.ffn_e2e.gptq_rel(),
                    layer_metrics.cold_experts,
                    elapsed
                );
            }
            let exps_total_elems = (num_experts as u64) * 3 * (hs as u64) * (moe_inter as u64);
            stats.trunk_elems += exps_total_elems;
            stats.trunk_bytes += layer_exp_bytes;
            Ok((calib_ctx.map(|_| layer_metrics), elapsed))
        }
        MoeLayerPackPlan::Homogeneous { fmt, use_mse } => {
            let payload_bytes = fmt.record_bytes(hs, moe_inter);
            let stride = if align_experts_4k {
                align_up(payload_bytes as u64, EXPERT_ALIGN) as usize
            } else {
                payload_bytes
            };
            let g_bytes = fmt.gate_bytes(hs, moe_inter);
            let u_bytes = g_bytes;
            let d_bytes = fmt.down_bytes(hs, moe_inter);
            let tidx = writer
                .begin_streaming_tensor_with_flags(
                    &fmt.tensor_name(layer),
                    fmt.dtype(),
                    &[num_experts as u64, stride as u64],
                    exp_flags,
                )
                .map_err(PackError::Io)?;
            let max_slots = (chunk_buf.len() / stride).max(1);
            let mut out_metrics: Option<LayerCalibMetrics> = None;
            let mut elapsed = 0.0f64;

            if let Some((calib_dir, calib_meta, calib_split)) = calib_ctx {
                let t_exp = Instant::now();
                let calib_layer =
                    CalibLayer::load(calib_dir, calib_meta, layer, exp_had, gptq_threads)
                        .map_err(PackError::Format)?;
                let h_layer = compute_hessian(
                    &calib_layer.x_rot[..calib_split.fit_tokens * hs],
                    calib_split.fit_tokens,
                    hs,
                    None,
                    gptq_threads,
                );
                let damp_gu = if fmt == ExpertDType::Q3G32 {
                    GPTQ_DAMP_Q3_GATE_UP
                } else {
                    GPTQ_DAMP_GATE_UP
                };
                let u_gu = compute_hinv_chol(&h_layer, hs, damp_gu);
                let fit_routes = calib_layer.expert_routes(0, calib_split.fit_tokens, num_experts);
                let eval_routes = if do_calib_eval {
                    Some(calib_layer.expert_routes(
                        calib_split.eval_start,
                        calib_split.total_tokens,
                        num_experts,
                    ))
                } else {
                    None
                };
                let mut layer_metrics = LayerCalibMetrics {
                    layer,
                    ..Default::default()
                };
                let chunk_n = gptq_threads.min(num_experts).min(max_slots).max(1);
                let mut e0 = 0usize;
                while e0 < num_experts {
                    let take = chunk_n.min(num_experts - e0);
                    let slice = &mut chunk_buf[..take * stride];
                    slice.fill(0);
                    let u_gu_ref = &u_gu;
                    let calib_ref = &calib_layer;
                    let fit_routes_ref = &fit_routes;
                    let eval_routes_ref = eval_routes.as_deref();
                    let fit_tokens = calib_split.fit_tokens;
                    let load_ref = &load_expert_f32_rot;
                    let first_err: Mutex<Option<String>> = Mutex::new(None);
                    let mut slot_metrics = vec![LayerCalibMetrics::default(); take];
                    std::thread::scope(|s| {
                        let mut rem = slice;
                        for (k, slot_m) in slot_metrics.iter_mut().enumerate() {
                            let (esl, next) = rem.split_at_mut(stride);
                            rem = next;
                            let eid = e0 + k;
                            let err_ref = &first_err;
                            s.spawn(move || {
                                let (g_sl, rest) = esl.split_at_mut(g_bytes);
                                let (u_sl, rest2) = rest.split_at_mut(u_bytes);
                                let d_sl = &mut rest2[..d_bytes];
                                let res = (|| -> Result<LayerCalibMetrics, String> {
                                    let mut wg = vec![0.0f32; moe_inter * hs];
                                    let mut wu = vec![0.0f32; moe_inter * hs];
                                    let mut wd = vec![0.0f32; hs * moe_inter];
                                    load_ref(eid, &mut wg, &mut wu, &mut wd)?;
                                    let ev = eval_routes_ref.map(|er| er[eid].as_slice());
                                    Ok(pack_expert_gptq_fmt(
                                        eid,
                                        hs,
                                        moe_inter,
                                        exp_had,
                                        fmt,
                                        &mut wg,
                                        &mut wu,
                                        &mut wd,
                                        u_gu_ref,
                                        calib_ref,
                                        fit_tokens,
                                        &fit_routes_ref[eid],
                                        ev,
                                        g_sl,
                                        u_sl,
                                        d_sl,
                                    ))
                                })();
                                match res {
                                    Ok(m) => *slot_m = m,
                                    Err(e) => {
                                        let mut guard = err_ref.lock().unwrap();
                                        if guard.is_none() {
                                            *guard = Some(e);
                                        }
                                    }
                                }
                            });
                        }
                    });
                    if let Some(e) = first_err.into_inner().unwrap() {
                        return Err(PackError::Format(e));
                    }
                    for m in &slot_metrics {
                        layer_metrics.accumulate(m);
                    }
                    let chunk_bytes = take * stride;
                    writer
                        .write_tensor_chunk(tidx, &chunk_buf[..chunk_bytes])
                        .map_err(PackError::Io)?;
                    e0 += take;
                    tracker.advance(
                        chunk_bytes as u64,
                        format!(
                            "Packing layer {}/{} GPTQ experts ({}/{})",
                            layer + 1,
                            num_layers,
                            e0,
                            num_experts
                        ),
                    )?;
                }
                elapsed = t_exp.elapsed().as_secs_f64();
                if verbose && do_calib_eval {
                    eprintln!(
                        "  [GPTQ L{:02}] gate {:.5}->{:.5} | up {:.5}->{:.5} | down {:.5}->{:.5} | e2e {:.5}->{:.5} | cold={} ({:.1}s)",
                        layer,
                        layer_metrics.gate.rtn_rel(),
                        layer_metrics.gate.gptq_rel(),
                        layer_metrics.up.rtn_rel(),
                        layer_metrics.up.gptq_rel(),
                        layer_metrics.down.rtn_rel(),
                        layer_metrics.down.gptq_rel(),
                        layer_metrics.ffn_e2e.rtn_rel(),
                        layer_metrics.ffn_e2e.gptq_rel(),
                        layer_metrics.cold_experts,
                        elapsed
                    );
                }
                out_metrics = Some(layer_metrics);
            } else {
                let chunk_n = 8.min(num_experts).min(max_slots).max(1);
                let mut e0 = 0usize;
                while e0 < num_experts {
                    let take = chunk_n.min(num_experts - e0);
                    let slice = &mut chunk_buf[..take * stride];
                    slice.fill(0);
                    let load_ref = &load_expert_f32_rot;
                    let first_err: Mutex<Option<String>> = Mutex::new(None);
                    std::thread::scope(|s| {
                        let mut rem = slice;
                        for k in 0..take {
                            let (esl, next) = rem.split_at_mut(stride);
                            rem = next;
                            let eid = e0 + k;
                            let err_ref = &first_err;
                            s.spawn(move || {
                                let (g_sl, rest) = esl.split_at_mut(g_bytes);
                                let (u_sl, rest2) = rest.split_at_mut(u_bytes);
                                let d_sl = &mut rest2[..d_bytes];
                                let res = (|| -> Result<(), String> {
                                    let mut wg = vec![0.0f32; moe_inter * hs];
                                    let mut wu = vec![0.0f32; moe_inter * hs];
                                    let mut wd = vec![0.0f32; hs * moe_inter];
                                    load_ref(eid, &mut wg, &mut wu, &mut wd)?;
                                    rtn_quantize_matrix_with_mse(
                                        &wg, moe_inter, hs, fmt, use_mse, g_sl,
                                    );
                                    rtn_quantize_matrix_with_mse(
                                        &wu, moe_inter, hs, fmt, use_mse, u_sl,
                                    );
                                    rtn_quantize_matrix_with_mse(
                                        &wd, hs, moe_inter, fmt, use_mse, d_sl,
                                    );
                                    Ok(())
                                })();
                                if let Err(e) = res {
                                    let mut guard = err_ref.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some(e);
                                    }
                                }
                            });
                        }
                    });
                    if let Some(e) = first_err.into_inner().unwrap() {
                        return Err(PackError::Format(e));
                    }
                    let chunk_bytes = take * stride;
                    writer
                        .write_tensor_chunk(tidx, &chunk_buf[..chunk_bytes])
                        .map_err(PackError::Io)?;
                    e0 += take;
                    tracker.advance(
                        chunk_bytes as u64,
                        format!(
                            "Packing layer {}/{} experts ({}/{})",
                            layer + 1,
                            num_layers,
                            e0,
                            num_experts
                        ),
                    )?;
                }
            }
            let exps_total_bytes = (num_experts as u64) * (stride as u64);
            let exps_total_elems = (num_experts as u64) * 3 * (hs as u64) * (moe_inter as u64);
            match fmt {
                ExpertDType::Q2G64 => {
                    stats.q2_g64_tensors += 1;
                    stats.q2_g64_bytes += exps_total_bytes;
                }
                ExpertDType::Q2G32 => {
                    stats.q2_g32_tensors += 1;
                    stats.q2_g32_bytes += exps_total_bytes;
                }
                ExpertDType::Q3G32 => {
                    stats.q3_tensors += 1;
                    stats.q3_bytes += exps_total_bytes;
                }
                ExpertDType::Q4G32 => {
                    stats.q4_soa_tensors += 1;
                    stats.q4_soa_bytes += exps_total_bytes;
                }
            }
            if exp_had > 0 {
                stats.rotated_tensors += 1;
            }
            stats.trunk_elems += exps_total_elems;
            stats.trunk_bytes += exps_total_bytes;
            Ok((out_metrics, elapsed))
        }
    }
}

/// Emit calibration JSON report / stderr summary shared by Qwen4MoE and GqaDense-MoE packers.
pub(super) fn emit_calib_report(
    calib_done_report: Option<CalibReport>,
    calib_applied_info: Option<(usize, f64)>,
    elapsed_secs: f64,
    opts: &PackOptions,
) -> Result<(), PackError> {
    if let Some(mut rep) = calib_done_report {
        rep.pack_secs = elapsed_secs;
        if opts.verbose_stderr || opts.calib_report.is_some() {
            rep.print_stderr();
        }
        if let Some(ref rep_path) = opts.calib_report {
            if let Some(parent) = rep_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    PackError::Io(format!("create_dir_all {}: {e}", parent.display()))
                })?;
            }
            std::fs::write(rep_path, rep.to_json())
                .map_err(|e| PackError::Io(format!("write {}: {e}", rep_path.display())))?;
            if opts.verbose_stderr {
                eprintln!("Wrote calibration report to {}", rep_path.display());
            }
        }
    } else if let Some((fit_tok, exp_secs)) = calib_applied_info
        && opts.verbose_stderr
    {
        eprintln!("GPTQ calibration applied (fit_tokens={fit_tok}, experts={exp_secs:.1}s)");
    }
    Ok(())
}
