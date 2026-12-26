use std::collections::HashSet;

use super::*;
use crate::dory2::{Dory2Config, Dory2LayerKind, Dory2Region};

fn parse_dory2_hf_dir(
    model_dir: &Path,
    cfg_root: &JsonValue,
) -> Result<(Dory2Config, usize, Option<u32>), PackError> {
    let gen_cfg: Option<JsonValue> = {
        let p = model_dir.join("generation_config.json");
        if p.exists() {
            let bytes = std::fs::read(&p)
                .map_err(|e| PackError::Io(format!("read {}: {e}", p.display())))?;
            Some(parse_json(&bytes).map_err(PackError::Format)?)
        } else {
            None
        }
    };
    let cfg = Dory2Config::from_hf_json(cfg_root, gen_cfg.as_ref()).map_err(PackError::Format)?;
    let cond_dim = cfg_root
        .get("loop_conditioning_hidden_size")
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| {
            PackError::Format("dory2 config.json missing 'loop_conditioning_hidden_size'".into())
        })?;
    if cond_dim == 0 || !cond_dim.is_multiple_of(2) {
        return Err(PackError::Format(format!(
            "invalid dory2 loop_conditioning_hidden_size {cond_dim}"
        )));
    }
    let bos_id = gen_cfg
        .as_ref()
        .and_then(|g| g.get("bos_token_id"))
        .and_then(JsonValue::as_u64)
        .or_else(|| cfg_root.get("bos_token_id").and_then(JsonValue::as_u64))
        .map(|v| v as u32);
    Ok((cfg, cond_dim, bos_id))
}

pub(super) fn validate_dory2_pack_opts(opts: &PackOptions, vision: Option<&VisionWeights>) -> Result<(), PackError> {
    if vision.is_some() {
        return Err(PackError::Format(
            "vision encoder packing is not supported for Dory2 models".into(),
        ));
    }
    if !matches!(opts.profile, PackProfile::Q4 | PackProfile::Bf16) {
        return Err(PackError::InvalidArg(format!(
            "Dory2 packing supports profiles 'q4' and 'bf16' (got '{}')",
            opts.profile.as_str()
        )));
    }
    if opts.trunk_gptq || opts.trunk_had_log2 > 0 || opts.calib_dir.is_some() {
        return Err(PackError::InvalidArg(
            "Dory2 packing does not support --calib, --trunk-gptq, or --trunk-hadamard-block (pack Q4 RTN first, then run scripts/calibrate-q4.py which uses scripts/calibrate_dory2.py)"
                .into(),
        ));
    }
    if opts.copy_experts_from.is_some() || opts.moe_mixed_budget.is_some() {
        return Err(PackError::InvalidArg(
            "Dory2 packing does not support --copy-experts-from or --moe-mixed".into(),
        ));
    }
    Ok(())
}

fn check_st_tensor(
    shards: &StShardSet,
    consumed: &mut HashSet<String>,
    name: &str,
    expected_shape: &[u64],
) -> Result<(), PackError> {
    let info = shards
        .info(name)
        .map_err(|_| PackError::Format(format!("missing Dory2 HF tensor '{name}'")))?;
    if info.shape.as_slice() != expected_shape {
        return Err(PackError::Format(format!(
            "Dory2 HF tensor '{name}' shape {:?} != expected {expected_shape:?}",
            info.shape
        )));
    }
    if !matches!(info.dtype.as_str(), "BF16" | "F16" | "F32") {
        return Err(PackError::Format(format!(
            "Dory2 HF tensor '{name}' has unsupported dtype '{}'",
            info.dtype
        )));
    }
    consumed.insert(name.to_string());
    Ok(())
}

fn check_st_conv_tensor(
    shards: &StShardSet,
    consumed: &mut HashSet<String>,
    name: &str,
    channels: u64,
    kernel: u64,
) -> Result<(), PackError> {
    let info = shards
        .info(name)
        .map_err(|_| PackError::Format(format!("missing Dory2 HF tensor '{name}'")))?;
    let valid = info.shape.as_slice() == [channels, 1, kernel]
        || info.shape.as_slice() == [channels, kernel];
    if !valid {
        return Err(PackError::Format(format!(
            "Dory2 HF tensor '{name}' shape {:?} != expected [{channels}, 1, {kernel}]",
            info.shape
        )));
    }
    if !matches!(info.dtype.as_str(), "BF16" | "F16" | "F32") {
        return Err(PackError::Format(format!(
            "Dory2 HF tensor '{name}' has unsupported dtype '{}'",
            info.dtype
        )));
    }
    consumed.insert(name.to_string());
    Ok(())
}

fn validate_all_hf_tensors(
    cfg: &Dory2Config,
    cond_dim: usize,
    shards: &StShardSet,
) -> Result<(), PackError> {
    let mut consumed: HashSet<String> = HashSet::with_capacity(shards.tensors.len());
    let vs = cfg.vocab_size as u64;
    let hs = cfg.hidden_size as u64;
    let inter = cfg.intermediate_size as u64;
    let cd = cond_dim as u64;
    let rank = cfg.adapter_rank as u64;
    let q_dim = (cfg.num_attention_heads * cfg.head_dim) as u64;
    let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u64;
    let v_tot = cfg.gdp_value_total() as u64;
    let k_tot = cfg.gdp_key_total() as u64;
    let writes = cfg.gdp_writes as u64;
    let v_heads = cfg.gdp_value_heads as u64;
    let conv_ch = cfg.conv_channels() as u64;
    let conv_k = cfg.conv_kernel as u64;

    check_st_tensor(shards, &mut consumed, "model.embed_tokens.weight", &[vs, hs])?;
    check_st_tensor(shards, &mut consumed, "lm_head.weight", &[vs, hs])?;
    check_st_tensor(shards, &mut consumed, "model.norm_f.weight", &[hs])?;

    check_st_tensor(shards, &mut consumed, "model.loop_conditioner.mlp.0.weight", &[cd, 2 * cd])?;
    check_st_tensor(shards, &mut consumed, "model.loop_conditioner.mlp.0.bias", &[cd])?;
    check_st_tensor(shards, &mut consumed, "model.loop_conditioner.mlp.2.weight", &[cd, cd])?;
    check_st_tensor(shards, &mut consumed, "model.loop_conditioner.mlp.2.bias", &[cd])?;

    check_st_tensor(shards, &mut consumed, "model.loop_seam.entry_norm.weight", &[hs])?;
    check_st_tensor(shards, &mut consumed, "model.state_update.base_alpha_raw", &[hs])?;
    check_st_tensor(shards, &mut consumed, "model.loop_seam.entry_gamma.weight", &[hs, cd])?;
    check_st_tensor(shards, &mut consumed, "model.loop_seam.entry_gamma.bias", &[hs])?;
    check_st_tensor(shards, &mut consumed, "model.loop_seam.entry_beta.weight", &[hs, cd])?;
    check_st_tensor(shards, &mut consumed, "model.loop_seam.entry_beta.bias", &[hs])?;
    check_st_tensor(shards, &mut consumed, "model.loop_seam.input_mix.weight", &[hs, cd])?;
    check_st_tensor(shards, &mut consumed, "model.loop_seam.input_mix.bias", &[hs])?;
    check_st_tensor(shards, &mut consumed, "model.loop_seam.exit_gate.weight", &[hs, cd])?;
    check_st_tensor(shards, &mut consumed, "model.loop_seam.exit_gate.bias", &[hs])?;
    check_st_tensor(shards, &mut consumed, "model.state_update.proj.weight", &[hs, hs])?;
    check_st_tensor(shards, &mut consumed, "model.state_update.proj.bias", &[hs])?;

    for l in 0..cfg.num_layers() {
        let pfx = format!("model.layers.{l}");
        check_st_tensor(shards, &mut consumed, &format!("{pfx}.norm.weight"), &[hs])?;
        match cfg.layer_kinds[l] {
            Dory2LayerKind::Gdp => {
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.v_proj.weight"), &[writes * v_tot, hs])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.k_proj.weight"), &[writes * k_tot, hs])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.q_proj.weight"), &[k_tot, hs])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.z_proj.weight"), &[v_tot, hs])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.b_proj.weight"), &[writes * v_heads, hs])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.a_proj.weight"), &[v_heads, hs])?;
                check_st_conv_tensor(shards, &mut consumed, &format!("{pfx}.mixer.conv1d.weight"), conv_ch, conv_k)?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.A_log"), &[v_heads])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.dt_bias"), &[v_heads])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.norm.weight"), &[v_tot])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.out_proj.weight"), &[hs, v_tot])?;
            }
            Dory2LayerKind::Attention => {
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.q_proj.weight"), &[q_dim, hs])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.k_proj.weight"), &[kv_dim, hs])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.v_proj.weight"), &[kv_dim, hs])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.o_proj.weight"), &[hs, q_dim])?;
            }
            Dory2LayerKind::Mlp => {
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.up_proj.weight"), &[inter, hs])?;
                check_st_tensor(shards, &mut consumed, &format!("{pfx}.mixer.down_proj.weight"), &[hs, inter])?;
            }
        }
        if matches!(cfg.region(l), Dory2Region::Recurrent | Dory2Region::Output) {
            let lc = format!("{pfx}.loop_conditioning");
            check_st_tensor(shards, &mut consumed, &format!("{lc}.down_proj.weight"), &[rank, hs])?;
            check_st_tensor(shards, &mut consumed, &format!("{lc}.up_proj.weight"), &[hs, rank])?;
            check_st_tensor(shards, &mut consumed, &format!("{lc}.gamma_head.weight"), &[hs, cd])?;
            check_st_tensor(shards, &mut consumed, &format!("{lc}.gamma_head.bias"), &[hs])?;
            check_st_tensor(shards, &mut consumed, &format!("{lc}.beta_head.weight"), &[hs, cd])?;
            check_st_tensor(shards, &mut consumed, &format!("{lc}.beta_head.bias"), &[hs])?;
            check_st_tensor(shards, &mut consumed, &format!("{lc}.gate_head.weight"), &[hs, cd])?;
            check_st_tensor(shards, &mut consumed, &format!("{lc}.gate_head.bias"), &[hs])?;
            check_st_tensor(shards, &mut consumed, &format!("{lc}.adapter_gate.weight"), &[rank, cd])?;
            check_st_tensor(shards, &mut consumed, &format!("{lc}.adapter_gate.bias"), &[rank])?;
        }
    }

    let mut unconsumed: Vec<&str> = shards
        .tensors
        .keys()
        .filter(|k| !consumed.contains(k.as_str()))
        .map(String::as_str)
        .collect();
    if !unconsumed.is_empty() {
        unconsumed.sort_unstable();
        return Err(PackError::Format(format!(
            "unconsumed Dory2 HF tensors ({}): {}",
            unconsumed.len(),
            unconsumed.join(", ")
        )));
    }
    Ok(())
}

fn read_tensor_f64(shards: &mut StShardSet, name: &str) -> Result<Vec<f64>, PackError> {
    let (file, info) = shards.file_and_info_mut(name)?;
    let vals = read_tensor_f32(file, info)?;
    Ok(vals.into_iter().map(f64::from).collect())
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn linear_f64(w: &[f64], b: &[f64], x: &[f64], out_dim: usize, in_dim: usize) -> Vec<f64> {
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(b.len(), out_dim);
    assert_eq!(x.len(), in_dim);
    let mut out = vec![0.0f64; out_dim];
    for o in 0..out_dim {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = b[o];
        for j in 0..in_dim {
            acc += row[j] * x[j];
        }
        out[o] = acc;
    }
    out
}

pub(crate) struct Dory2Conditioner {
    cond_dim: usize,
    mlp0_w: Vec<f64>,
    mlp0_b: Vec<f64>,
    mlp2_w: Vec<f64>,
    mlp2_b: Vec<f64>,
}

impl Dory2Conditioner {
    fn load(shards: &mut StShardSet, cond_dim: usize) -> Result<Self, PackError> {
        Ok(Self {
            cond_dim,
            mlp0_w: read_tensor_f64(shards, "model.loop_conditioner.mlp.0.weight")?,
            mlp0_b: read_tensor_f64(shards, "model.loop_conditioner.mlp.0.bias")?,
            mlp2_w: read_tensor_f64(shards, "model.loop_conditioner.mlp.2.weight")?,
            mlp2_b: read_tensor_f64(shards, "model.loop_conditioner.mlp.2.bias")?,
        })
    }

    pub(crate) fn cond_f64(&self, progress: f64, budget: f64) -> Vec<f64> {
        let d = self.cond_dim;
        let half = d / 2;
        let log100 = 100.0_f64.ln();
        let mut fr = Vec::with_capacity(half);
        for i in 0..half {
            fr.push((-log100 * (i as f64) / (half as f64)).exp());
        }
        let mut x = Vec::with_capacity(2 * d);
        for v in [progress, budget] {
            for &f in &fr {
                x.push((v * f * 100.0).cos());
            }
            for &f in &fr {
                x.push((v * f * 100.0).sin());
            }
        }
        let mut h = linear_f64(&self.mlp0_w, &self.mlp0_b, &x, d, 2 * d);
        for v in &mut h {
            *v = *v / (1.0 + (-*v).exp());
        }
        linear_f64(&self.mlp2_w, &self.mlp2_b, &h, d, d)
    }
}

fn pack_cond_table_tensor(
    shards: &mut StShardSet,
    w_name: &str,
    b_name: &str,
    out_dim: usize,
    cond_dim: usize,
    cvs: &[Vec<f64>],
    zero_rows: Option<&[bool]>,
    dst_name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let w = read_tensor_f64(shards, w_name)?;
    let b = read_tensor_f64(shards, b_name)?;
    let n_rows = cvs.len();
    let mut bytes = Vec::with_capacity(n_rows * out_dim * 4);
    for (r, cv) in cvs.iter().enumerate() {
        if zero_rows.is_some_and(|m| m[r]) {
            bytes.resize(bytes.len() + out_dim * 4, 0);
        } else {
            let row = linear_f64(&w, &b, cv, out_dim, cond_dim);
            for v in row {
                bytes.extend_from_slice(&(v as f32).to_le_bytes());
            }
        }
    }
    let len = bytes.len() as u64;
    stats.f32_tensors += 1;
    stats.f32_bytes += len;
    writer
        .add_tensor(dst_name, DType::F32, &[n_rows as u64, out_dim as u64], &bytes)
        .map_err(PackError::Io)?;
    Ok(len)
}

fn pack_f32_from_shards(
    shards: &mut StShardSet,
    src_name: &str,
    dst_name: &str,
    dst_shape: &[u64],
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<u64, PackError> {
    let (file, info) = shards.file_and_info_mut(src_name)?;
    let vals = read_tensor_f32(file, info)?;
    let expected_elems: u64 = dst_shape.iter().product();
    if vals.len() as u64 != expected_elems {
        return Err(PackError::Format(format!(
            "tensor '{src_name}' elems {} != expected {expected_elems} for '{dst_name}'",
            vals.len()
        )));
    }
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let len = bytes.len() as u64;
    stats.f32_tensors += 1;
    stats.f32_bytes += len;
    writer
        .add_tensor(dst_name, DType::F32, dst_shape, &bytes)
        .map_err(PackError::Io)?;
    Ok(len)
}

fn quantize_st_slice_into_q4_soa(
    file: &mut File,
    info: &StTensorInfo,
    cols: usize,
    use_mse: bool,
    qs_dst: &mut [u8],
    sc_dst: &mut [u8],
) -> Result<(), PackError> {
    let rows = info.shape[0] as usize;
    let q_stride = cols / 2;
    let n_groups = cols / 32;
    let s_stride = n_groups * 2;
    let row_in_bytes = cols * elem_size(&info.dtype);
    let dtype = info.dtype.as_str();
    let chunk_rows = (32 * 1024 * 1024 / row_in_bytes.max(1)).clamp(32, 4096).min(rows.max(1));
    let n_threads = pack_thread_count().min(chunk_rows.max(1));

    file.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;
    let mut raw_buf = vec![0u8; chunk_rows * row_in_bytes];
    let mut done = 0usize;
    while done < rows {
        let take = chunk_rows.min(rows - done);
        let raw_slice = &mut raw_buf[..take * row_in_bytes];
        file.read_exact(raw_slice)
            .map_err(|e| PackError::Io(e.to_string()))?;

        let qs_chunk_all = &mut qs_dst[done * q_stride..(done + take) * q_stride];
        let sc_chunk_all = &mut sc_dst[done * s_stride..(done + take) * s_stride];
        let per_thr = take.div_ceil(n_threads);
        let first_err: Mutex<Option<String>> = Mutex::new(None);

        std::thread::scope(|s| {
            let mut qs_rem = qs_chunk_all;
            let mut sc_rem = sc_chunk_all;
            let mut r0 = 0usize;
            while r0 < take {
                let cnt = per_thr.min(take - r0);
                let (qc, qn) = qs_rem.split_at_mut(cnt * q_stride);
                let (sc, sn) = sc_rem.split_at_mut(cnt * s_stride);
                let rc = &raw_slice[r0 * row_in_bytes..(r0 + cnt) * row_in_bytes];
                qs_rem = qn;
                sc_rem = sn;
                r0 += cnt;
                let err_ref = &first_err;

                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    let mut sc_tmp = vec![0u16; n_groups];
                    for r in 0..cnt {
                        if let Err(e) = decode_raw_to_f32(
                            &rc[r * row_in_bytes..(r + 1) * row_in_bytes],
                            dtype,
                            &mut f32_row,
                        ) {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                        let qr = &mut qc[r * q_stride..(r + 1) * q_stride];
                        if use_mse {
                            quantize_row_q4_g32_mse(&f32_row, qr, &mut sc_tmp);
                        } else {
                            quantize_row_q4_g32(&f32_row, qr, &mut sc_tmp);
                        }
                        let sr = &mut sc[r * s_stride..(r + 1) * s_stride];
                        for (g, &h) in sc_tmp.iter().enumerate() {
                            sr[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(PackError::Format(e));
        }
        done += take;
    }
    Ok(())
}

fn pack_dory2_matrix(
    shards: &mut StShardSet,
    src_name: &str,
    dst_name: &str,
    profile: PackProfile,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<u64, PackError> {
    let (file, info) = shards.file_and_info_mut(src_name)?;
    if info.shape.len() != 2 {
        return Err(PackError::Format(format!("expected 2D matrix for {src_name}")));
    }
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;

    if profile == PackProfile::Bf16 {
        let len = pack_bf16_streaming_info(file, src_name, info, dst_name, writer, stats, tracker)?;
        stats.record_trunk(rows, cols, len);
        return Ok(len);
    }

    if !cols.is_multiple_of(32) {
        return Err(PackError::Format(format!(
            "Q4_G32 requires cols % 32 == 0 for {src_name} (got {cols})"
        )));
    }
    let scales_off = q4_g32_scales_offset(rows, cols);
    let total_bytes = q4_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total_bytes];
    let n_groups = cols / 32;
    let (qs_part, sc_part_padded) = out.split_at_mut(scales_off);
    let qs_all = &mut qs_part[..rows * (cols / 2)];
    let sc_all = &mut sc_part_padded[..rows * n_groups * 2];

    quantize_st_slice_into_q4_soa(file, info, cols, use_mse_q4, qs_all, sc_all)?;

    let len = out.len() as u64;
    stats.q4_soa_tensors += 1;
    stats.q4_soa_bytes += len;
    stats.record_trunk(rows, cols, len);
    writer
        .add_tensor(dst_name, DType::Q4G32, &[rows as u64, cols as u64], &out)
        .map_err(PackError::Io)?;
    tracker.advance(len, format!("Packing {dst_name}"))?;
    Ok(len)
}

fn stream_st_bf16_chunks(
    file: &mut File,
    info: &StTensorInfo,
    tidx: usize,
    dst_name: &str,
    writer: &mut AegonWriter,
    tracker: &mut ProgressTracker<'_>,
) -> Result<u64, PackError> {
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;
    let out_bytes = (rows as u64) * (cols as u64) * 2;
    file.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| PackError::Io(e.to_string()))?;

    const CHUNK_BYTES: usize = 16 * 1024 * 1024;
    if info.dtype == "BF16" {
        let mut rem = out_bytes as usize;
        let mut buf = vec![0u8; rem.min(CHUNK_BYTES)];
        while rem > 0 {
            let take = rem.min(buf.len());
            file.read_exact(&mut buf[..take])
                .map_err(|e| PackError::Io(e.to_string()))?;
            writer
                .write_tensor_chunk(tidx, &buf[..take])
                .map_err(PackError::Io)?;
            rem -= take;
            tracker.advance(take as u64, format!("Packing {dst_name}"))?;
        }
    } else {
        let esz = elem_size(&info.dtype);
        let row_in_bytes = cols * esz;
        let row_out_bytes = cols * 2;
        let chunk_rows = (CHUNK_BYTES / row_in_bytes.max(1)).clamp(1, 4096).min(rows.max(1));
        let mut raw_buf = vec![0u8; chunk_rows * row_in_bytes];
        let mut f32_row = vec![0.0f32; cols];
        let mut out_buf = vec![0u8; chunk_rows * row_out_bytes];
        let mut done = 0usize;
        while done < rows {
            let take = chunk_rows.min(rows - done);
            file.read_exact(&mut raw_buf[..take * row_in_bytes])
                .map_err(|e| PackError::Io(e.to_string()))?;
            for r in 0..take {
                decode_raw_to_f32(
                    &raw_buf[r * row_in_bytes..(r + 1) * row_in_bytes],
                    &info.dtype,
                    &mut f32_row,
                )
                .map_err(PackError::Format)?;
                let dst = &mut out_buf[r * row_out_bytes..(r + 1) * row_out_bytes];
                for (c, &v) in f32_row.iter().enumerate() {
                    let b = f32_to_bf16(v).to_le_bytes();
                    dst[c * 2] = b[0];
                    dst[c * 2 + 1] = b[1];
                }
            }
            let chunk_out = take * row_out_bytes;
            writer
                .write_tensor_chunk(tidx, &out_buf[..chunk_out])
                .map_err(PackError::Io)?;
            done += take;
            tracker.advance(chunk_out as u64, format!("Packing {dst_name}"))?;
        }
    }
    Ok(out_bytes)
}

fn pack_dory2_gdp_in(
    shards: &mut StShardSet,
    src_names: &[String; 6],
    total_rows: usize,
    cols: usize,
    dst_name: &str,
    profile: PackProfile,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
    tracker: &mut ProgressTracker<'_>,
) -> Result<u64, PackError> {
    if profile == PackProfile::Bf16 {
        let tidx = writer
            .begin_streaming_tensor(dst_name, DType::BF16, &[total_rows as u64, cols as u64])
            .map_err(PackError::Io)?;
        let mut written = 0u64;
        for name in src_names {
            let (file, info) = shards.file_and_info_mut(name)?;
            written += stream_st_bf16_chunks(file, info, tidx, dst_name, writer, tracker)?;
        }
        stats.bf16_tensors += 1;
        stats.bf16_bytes += written;
        stats.record_trunk(total_rows, cols, written);
        return Ok(written);
    }

    if !cols.is_multiple_of(32) {
        return Err(PackError::Format(format!(
            "Q4_G32 requires cols % 32 == 0 for {dst_name} (got {cols})"
        )));
    }
    let scales_off = q4_g32_scales_offset(total_rows, cols);
    let total_bytes = q4_g32_total_bytes(total_rows, cols);
    let mut out = vec![0u8; total_bytes];
    let q_stride = cols / 2;
    let s_stride = (cols / 32) * 2;
    let (qs_part, sc_part_padded) = out.split_at_mut(scales_off);
    let qs_all = &mut qs_part[..total_rows * q_stride];
    let sc_all = &mut sc_part_padded[..total_rows * s_stride];

    let mut row_off = 0usize;
    for name in src_names {
        let (file, info) = shards.file_and_info_mut(name)?;
        let rows = info.shape[0] as usize;
        quantize_st_slice_into_q4_soa(
            file,
            info,
            cols,
            use_mse_q4,
            &mut qs_all[row_off * q_stride..(row_off + rows) * q_stride],
            &mut sc_all[row_off * s_stride..(row_off + rows) * s_stride],
        )?;
        row_off += rows;
    }
    assert_eq!(row_off, total_rows);

    let len = out.len() as u64;
    stats.q4_soa_tensors += 1;
    stats.q4_soa_bytes += len;
    stats.record_trunk(total_rows, cols, len);
    writer
        .add_tensor(dst_name, DType::Q4G32, &[total_rows as u64, cols as u64], &out)
        .map_err(PackError::Io)?;
    tracker.advance(len, format!("Packing {dst_name}"))?;
    Ok(len)
}

fn dory2_plan_totals(cfg: &Dory2Config, profile: PackProfile) -> (usize, u64) {
    let q = if profile == PackProfile::Bf16 {
        MatrixQuant::Bf16
    } else {
        MatrixQuant::Q4G32
    };
    let hs = cfg.hidden_size;
    let vs = cfg.vocab_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let v_tot = cfg.gdp_value_total();
    let v_heads = cfg.gdp_value_heads;
    let conv_ch = cfg.conv_channels();
    let conv_k = cfg.conv_kernel;
    let gdp_in_rows = cfg.gdp_in_rows();
    let rank = cfg.adapter_rank;
    let cond_rows = cfg.cond_rows();
    let max_loops = cfg.max_loops;

    let mut tensors = 0usize;
    let mut bytes = 0u64;

    if profile == PackProfile::Bf16 {
        bytes += (vs as u64) * (hs as u64) * 2;
    } else {
        bytes += (vs as u64) * (q4_row_stride_bytes(hs) as u64);
    }
    tensors += 1;

    bytes += quant_total_bytes(q, vs, hs);
    tensors += 1;

    bytes += (hs as u64) * 4;
    tensors += 1;

    bytes += (hs as u64) * 4 * 2;
    bytes += (cond_rows as u64) * (hs as u64) * 4 * 4;
    bytes += quant_total_bytes(q, hs, hs);
    bytes += (hs as u64) * 4;
    tensors += 8;

    for l in 0..cfg.num_layers() {
        bytes += (hs as u64) * 4;
        tensors += 1;
        match cfg.layer_kinds[l] {
            Dory2LayerKind::Gdp => {
                bytes += quant_total_bytes(q, gdp_in_rows, hs);
                bytes += (conv_ch as u64) * (conv_k as u64) * 4;
                bytes += (v_heads as u64) * 4 * 2;
                bytes += (v_tot as u64) * 4;
                bytes += quant_total_bytes(q, hs, v_tot);
                tensors += 6;
            }
            Dory2LayerKind::Attention => {
                bytes += quant_total_bytes(q, q_dim, hs);
                bytes += quant_total_bytes(q, kv_dim, hs) * 2;
                bytes += quant_total_bytes(q, hs, q_dim);
                tensors += 4;
            }
            Dory2LayerKind::Mlp => {
                bytes += quant_total_bytes(q, inter, hs);
                bytes += quant_total_bytes(q, hs, inter);
                tensors += 2;
            }
        }
        match cfg.region(l) {
            Dory2Region::Input => {}
            Dory2Region::Recurrent => {
                bytes += quant_total_bytes(q, rank, hs);
                bytes += quant_total_bytes(q, hs, rank);
                bytes += (cond_rows as u64) * (hs as u64) * 4 * 3;
                bytes += (cond_rows as u64) * (rank as u64) * 4;
                tensors += 6;
            }
            Dory2Region::Output => {
                bytes += quant_total_bytes(q, rank, hs);
                bytes += quant_total_bytes(q, hs, rank);
                bytes += (max_loops as u64) * (hs as u64) * 4 * 3;
                bytes += (max_loops as u64) * (rank as u64) * 4;
                tensors += 6;
            }
        }
    }

    (tensors, bytes)
}

pub(super) fn estimate_hf_dory2_plan(
    model_dir: &Path,
    cfg_root: &JsonValue,
    opts: &PackOptions,
) -> Result<PackPlanEstimate, PackError> {
    validate_dory2_pack_opts(opts, None)?;
    let (cfg, cond_dim, bos_id) = parse_dory2_hf_dir(model_dir, cfg_root)?;
    let shards = StShardSet::open(model_dir)?;
    validate_all_hf_tensors(&cfg, cond_dim, &shards)?;

    let tok_json = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| PackError::Io(format!("read tokenizer.json: {e}")))?;
    let tok_bin = AegonTokenizer::compile_hf_json_with_config(
        &tok_json,
        bos_id,
        cfg.eos_token_ids.first().copied(),
        Some(false),
    )
    .map_err(PackError::Format)?;

    let (planned_tensor_count, estimated_payload_bytes) = dory2_plan_totals(&cfg, opts.profile);
    Ok(PackPlanEstimate {
        arch: ModelArch::Dory2,
        arch_id: ArchId::Dory2,
        config_bytes: cfg.to_json_bytes(),
        tokenizer_bytes: tok_bin.len(),
        planned_tensor_count,
        estimated_payload_bytes,
        skipped: None,
    })
}

pub(super) fn pack_from_hf_dory2(
    model_dir: &Path,
    cfg_root: &JsonValue,
    vision: Option<&VisionWeights>,
    out_path: &Path,
    opts: &PackOptions,
    tracker: &mut ProgressTracker<'_>,
) -> Result<PackSummary, PackError> {
    let t0 = Instant::now();
    validate_dory2_pack_opts(opts, vision)?;
    let profile = opts.profile;
    let use_mse_q4 = opts.effective_mse_q4();
    let verbose = opts.verbose_stderr;
    let mut stats = PackStats::default();

    let (cfg, cond_dim, bos_id) = parse_dory2_hf_dir(model_dir, cfg_root)?;
    let mut shards = StShardSet::open(model_dir)?;
    validate_all_hf_tensors(&cfg, cond_dim, &shards)?;

    if verbose {
        eprintln!(
            "Loaded HF Dory2 config (profile={}, mse_q4={}): layers={} (in={} rec={} out={}) hidden={} inter={} heads={}/{} hd={} gdp_v={}x{} gdp_k={}x{} writes={} conv_k={} rank={} loops={} (default={}) vocab={} eos={:?}",
            profile.as_str(),
            use_mse_q4,
            cfg.num_layers(),
            cfg.n_input_layers,
            cfg.n_recurrent_layers,
            cfg.n_output_layers,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.gdp_value_heads,
            cfg.gdp_value_dim,
            cfg.gdp_key_heads,
            cfg.gdp_key_dim,
            cfg.gdp_writes,
            cfg.conv_kernel,
            cfg.adapter_rank,
            cfg.max_loops,
            cfg.default_loops,
            cfg.vocab_size,
            cfg.eos_token_ids,
        );
    }

    let tok_json = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| PackError::Io(format!("read tokenizer.json: {e}")))?;
    let tok_bin = AegonTokenizer::compile_hf_json_with_config(
        &tok_json,
        bos_id,
        cfg.eos_token_ids.first().copied(),
        Some(false),
    )
    .map_err(PackError::Format)?;

    let cfg_bytes = cfg.to_json_bytes();
    let (_, est_total) = dory2_plan_totals(&cfg, profile);
    tracker.set_total(est_total);
    tracker.emit("Preparing Dory2 archive", 0.02)?;

    let conditioner = Dory2Conditioner::load(&mut shards, cond_dim)?;
    let cond_rows = cfg.cond_rows();
    let mut rec_cvs: Vec<Vec<f64>> = vec![Vec::new(); cond_rows];
    let mut is_k0 = vec![false; cond_rows];
    for loops in 1..=cfg.max_loops {
        let budget = (loops as f64) / (cfg.max_loops as f64);
        for k in 0..loops {
            let idx = cfg.cond_index(loops, k);
            let progress = ((k + 1) as f64) / (loops as f64);
            rec_cvs[idx] = conditioner.cond_f64(progress, budget);
            is_k0[idx] = k == 0;
        }
    }
    let mut out_cvs: Vec<Vec<f64>> = Vec::with_capacity(cfg.max_loops);
    for loops in 1..=cfg.max_loops {
        let budget = (loops as f64) / (cfg.max_loops as f64);
        out_cvs.push(conditioner.cond_f64(1.0, budget));
    }

    let tmp_path = tmp_path_for(out_path);
    let mut guard = TmpFileGuard::new(tmp_path.clone());
    let mut writer = AegonWriter::create(&tmp_path, ArchId::Dory2, &cfg_bytes, &tok_bin)
        .map_err(PackError::Io)?;

    if profile == PackProfile::Bf16 {
        let (file, info) = shards.file_and_info_mut("model.embed_tokens.weight")?;
        pack_bf16_streaming_info(
            file,
            "model.embed_tokens.weight",
            info,
            "token_embd.weight",
            &mut writer,
            &mut stats,
            tracker,
        )?;
    } else {
        let (file, info) = shards.file_and_info_mut("model.embed_tokens.weight")?;
        pack_q4_rowpacked_streaming_info(
            file,
            "model.embed_tokens.weight",
            info,
            "token_embd.weight",
            use_mse_q4,
            verbose,
            &mut writer,
            &mut stats,
            tracker,
        )?;
    }

    pack_dory2_matrix(
        &mut shards,
        "lm_head.weight",
        "output.weight",
        profile,
        use_mse_q4,
        &mut writer,
        &mut stats,
        tracker,
    )?;

    let hs = cfg.hidden_size;
    let rank = cfg.adapter_rank;
    let conv_ch = cfg.conv_channels();
    let conv_k = cfg.conv_kernel;
    let gdp_in_rows = cfg.gdp_in_rows();

    pack_f32_from_shards(
        &mut shards,
        "model.norm_f.weight",
        "output_norm.weight",
        &[hs as u64],
        &mut writer,
        &mut stats,
    )?;

    pack_f32_from_shards(
        &mut shards,
        "model.loop_seam.entry_norm.weight",
        "loop.entry_norm.weight",
        &[hs as u64],
        &mut writer,
        &mut stats,
    )?;

    {
        let raw_alpha = read_tensor_f64(&mut shards, "model.state_update.base_alpha_raw")?;
        let mut bytes = Vec::with_capacity(hs * 4);
        for v in raw_alpha {
            bytes.extend_from_slice(&(softplus_f64(v) as f32).to_le_bytes());
        }
        let len = bytes.len() as u64;
        stats.f32_tensors += 1;
        stats.f32_bytes += len;
        writer
            .add_tensor("loop.base_alpha", DType::F32, &[hs as u64], &bytes)
            .map_err(PackError::Io)?;
    }

    pack_cond_table_tensor(
        &mut shards,
        "model.loop_seam.entry_gamma.weight",
        "model.loop_seam.entry_gamma.bias",
        hs,
        cond_dim,
        &rec_cvs,
        Some(&is_k0),
        "loop.entry_gamma",
        &mut writer,
        &mut stats,
    )?;
    pack_cond_table_tensor(
        &mut shards,
        "model.loop_seam.entry_beta.weight",
        "model.loop_seam.entry_beta.bias",
        hs,
        cond_dim,
        &rec_cvs,
        Some(&is_k0),
        "loop.entry_beta",
        &mut writer,
        &mut stats,
    )?;
    pack_cond_table_tensor(
        &mut shards,
        "model.loop_seam.input_mix.weight",
        "model.loop_seam.input_mix.bias",
        hs,
        cond_dim,
        &rec_cvs,
        Some(&is_k0),
        "loop.input_mix",
        &mut writer,
        &mut stats,
    )?;
    pack_cond_table_tensor(
        &mut shards,
        "model.loop_seam.exit_gate.weight",
        "model.loop_seam.exit_gate.bias",
        hs,
        cond_dim,
        &rec_cvs,
        None,
        "loop.exit_gate",
        &mut writer,
        &mut stats,
    )?;
    pack_dory2_matrix(
        &mut shards,
        "model.state_update.proj.weight",
        "loop.state_proj.weight",
        profile,
        use_mse_q4,
        &mut writer,
        &mut stats,
        tracker,
    )?;
    pack_f32_from_shards(
        &mut shards,
        "model.state_update.proj.bias",
        "loop.state_proj.bias",
        &[hs as u64],
        &mut writer,
        &mut stats,
    )?;

    for l in 0..cfg.num_layers() {
        let pfx = format!("model.layers.{l}");
        let dst = format!("blk.{l}");

        pack_f32_from_shards(
            &mut shards,
            &format!("{pfx}.norm.weight"),
            &format!("{dst}.norm.weight"),
            &[hs as u64],
            &mut writer,
            &mut stats,
        )?;

        match cfg.layer_kinds[l] {
            Dory2LayerKind::Gdp => {
                let srcs = [
                    format!("{pfx}.mixer.v_proj.weight"),
                    format!("{pfx}.mixer.k_proj.weight"),
                    format!("{pfx}.mixer.q_proj.weight"),
                    format!("{pfx}.mixer.z_proj.weight"),
                    format!("{pfx}.mixer.b_proj.weight"),
                    format!("{pfx}.mixer.a_proj.weight"),
                ];
                pack_dory2_gdp_in(
                    &mut shards,
                    &srcs,
                    gdp_in_rows,
                    hs,
                    &format!("{dst}.gdp_in.weight"),
                    profile,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_f32_from_shards(
                    &mut shards,
                    &format!("{pfx}.mixer.conv1d.weight"),
                    &format!("{dst}.gdp_conv.weight"),
                    &[conv_ch as u64, conv_k as u64],
                    &mut writer,
                    &mut stats,
                )?;
                pack_f32_from_shards(
                    &mut shards,
                    &format!("{pfx}.mixer.A_log"),
                    &format!("{dst}.gdp_a_log"),
                    &[cfg.gdp_value_heads as u64],
                    &mut writer,
                    &mut stats,
                )?;
                pack_f32_from_shards(
                    &mut shards,
                    &format!("{pfx}.mixer.dt_bias"),
                    &format!("{dst}.gdp_dt_bias"),
                    &[cfg.gdp_value_heads as u64],
                    &mut writer,
                    &mut stats,
                )?;
                pack_f32_from_shards(
                    &mut shards,
                    &format!("{pfx}.mixer.norm.weight"),
                    &format!("{dst}.gdp_norm.weight"),
                    &[cfg.gdp_value_total() as u64],
                    &mut writer,
                    &mut stats,
                )?;
                pack_dory2_matrix(
                    &mut shards,
                    &format!("{pfx}.mixer.out_proj.weight"),
                    &format!("{dst}.gdp_out.weight"),
                    profile,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }
            Dory2LayerKind::Attention => {
                pack_dory2_matrix(
                    &mut shards,
                    &format!("{pfx}.mixer.q_proj.weight"),
                    &format!("{dst}.attn_q.weight"),
                    profile,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_dory2_matrix(
                    &mut shards,
                    &format!("{pfx}.mixer.k_proj.weight"),
                    &format!("{dst}.attn_k.weight"),
                    profile,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_dory2_matrix(
                    &mut shards,
                    &format!("{pfx}.mixer.v_proj.weight"),
                    &format!("{dst}.attn_v.weight"),
                    profile,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_dory2_matrix(
                    &mut shards,
                    &format!("{pfx}.mixer.o_proj.weight"),
                    &format!("{dst}.attn_output.weight"),
                    profile,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }
            Dory2LayerKind::Mlp => {
                pack_dory2_matrix(
                    &mut shards,
                    &format!("{pfx}.mixer.up_proj.weight"),
                    &format!("{dst}.ffn_up.weight"),
                    profile,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
                pack_dory2_matrix(
                    &mut shards,
                    &format!("{pfx}.mixer.down_proj.weight"),
                    &format!("{dst}.ffn_down.weight"),
                    profile,
                    use_mse_q4,
                    &mut writer,
                    &mut stats,
                    tracker,
                )?;
            }
        }

        let region = cfg.region(l);
        if matches!(region, Dory2Region::Recurrent | Dory2Region::Output) {
            let lc = format!("{pfx}.loop_conditioning");
            pack_dory2_matrix(
                &mut shards,
                &format!("{lc}.down_proj.weight"),
                &format!("{dst}.loop_down.weight"),
                profile,
                use_mse_q4,
                &mut writer,
                &mut stats,
                tracker,
            )?;
            pack_dory2_matrix(
                &mut shards,
                &format!("{lc}.up_proj.weight"),
                &format!("{dst}.loop_up.weight"),
                profile,
                use_mse_q4,
                &mut writer,
                &mut stats,
                tracker,
            )?;
            let cvs = match region {
                Dory2Region::Recurrent => rec_cvs.as_slice(),
                Dory2Region::Output => out_cvs.as_slice(),
                Dory2Region::Input => unreachable!(),
            };
            pack_cond_table_tensor(
                &mut shards,
                &format!("{lc}.gamma_head.weight"),
                &format!("{lc}.gamma_head.bias"),
                hs,
                cond_dim,
                cvs,
                None,
                &format!("{dst}.loop_gamma"),
                &mut writer,
                &mut stats,
            )?;
            pack_cond_table_tensor(
                &mut shards,
                &format!("{lc}.beta_head.weight"),
                &format!("{lc}.beta_head.bias"),
                hs,
                cond_dim,
                cvs,
                None,
                &format!("{dst}.loop_beta"),
                &mut writer,
                &mut stats,
            )?;
            pack_cond_table_tensor(
                &mut shards,
                &format!("{lc}.gate_head.weight"),
                &format!("{lc}.gate_head.bias"),
                hs,
                cond_dim,
                cvs,
                None,
                &format!("{dst}.loop_gate"),
                &mut writer,
                &mut stats,
            )?;
            pack_cond_table_tensor(
                &mut shards,
                &format!("{lc}.adapter_gate.weight"),
                &format!("{lc}.adapter_gate.bias"),
                rank,
                cond_dim,
                cvs,
                None,
                &format!("{dst}.loop_adapter_gate"),
                &mut writer,
                &mut stats,
            )?;
        }

        if verbose && ((l + 1).is_multiple_of(8) || l + 1 == cfg.num_layers()) {
            eprintln!(
                "  Packed layer {}/{} ({:.1}s)",
                l + 1,
                cfg.num_layers(),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    tracker.emit("Finalizing archive", 0.99)?;
    writer.finish().map_err(PackError::Io)?;
    std::fs::rename(&tmp_path, out_path).map_err(|e| {
        PackError::Io(format!(
            "rename {} -> {}: {e}",
            tmp_path.display(),
            out_path.display()
        ))
    })?;
    guard.disarm();

    let output_bytes = std::fs::metadata(out_path)
        .map_err(|e| PackError::Io(e.to_string()))?
        .len();
    let elapsed_secs = t0.elapsed().as_secs_f64();
    tracker.finish();

    if verbose {
        stats.print(profile, use_mse_q4, 0);
        eprintln!(
            "DONE: wrote {} ({:.2} GB) in {:.1}s",
            out_path.display(),
            output_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            elapsed_secs
        );
    }

    Ok(PackSummary {
        arch: ModelArch::Dory2,
        profile,
        mse_q4: use_mse_q4,
        had_log2: 0,
        stats,
        output_bytes,
        elapsed_secs,
    })
}
