use super::*;

pub(super) const MAX_SLAB_LAYERS: usize = 16;
pub(super) const LAYERS_PER_SLAB: usize = 6;
pub const MAX_VERIFY_BATCH_DELTANET: usize = 4;
pub const MAX_VERIFY_BATCH_NO_DELTANET: usize = 8;
pub(super) const MAX_VERIFY_BATCH: usize = MAX_VERIFY_BATCH_NO_DELTANET;
pub(super) const AEGON_AUX_TAP_MAX_LAYERS: usize = 8;
pub const QWEN35_HMX_MAX_BATCH: usize = 128;
pub const QWEN35_SW_SLACK: usize = QWEN35_HMX_MAX_BATCH;
pub const QWEN35_PREFILL_L2_BYTES: usize = 13824 * 1024;

#[inline]
pub fn qwen35_sliding_kv_cap(sliding_window: usize, max_ctx: usize) -> usize {
    if sliding_window == 0 {
        return 0;
    }
    sliding_window.saturating_add(QWEN35_SW_SLACK).min(max_ctx)
}

#[inline]
fn align128_f32(n_f32: usize) -> usize {
    (n_f32.saturating_mul(4).saturating_add(127)) & !127
}

pub fn qwen35_hmx_prefill_l2_bytes(cfg: &Qwen35Config, batch: usize) -> usize {
    let hs = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.num_attention_heads.saturating_mul(cfg.head_dim);
    let kv_dim = cfg.num_key_value_heads.saturating_mul(cfg.head_dim);
    let inner = cfg.ssm_inner_size;
    let qkv_dim = cfg.ssm_qkv_dim();

    let mut has_dn = false;
    let mut has_sc = false;
    let mut has_attn = false;
    for l in 0..cfg.num_hidden_layers {
        match cfg.layer_kind(l) {
            DenseLayerKind::DeltaNet => has_dn = true,
            DenseLayerKind::ShortConv => has_sc = true,
            DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => has_attn = true,
        }
    }

    let off_phase = align128_f32(batch * hs).saturating_mul(2);
    let mut max_off = off_phase;

    if has_dn {
        let mut off = off_phase + align128_f32(batch * qkv_dim) + align128_f32(batch * inner);
        off = off.max(off_phase + align128_f32(batch * hs));
        off += align128_f32(batch * inner);
        max_off = max_off.max(off);
    }
    if has_sc {
        let off = off_phase + align128_f32(batch * 3 * hs) + align128_f32(batch * hs);
        max_off = max_off.max(off);
    }
    if has_attn {
        let off = if cfg.gated_attention {
            off_phase
                + align128_f32(batch * q_dim * 2)
                + align128_f32(batch * q_dim).max(align128_f32(batch * hs))
                + align128_f32(batch * q_dim)
                + align128_f32(batch * kv_dim)
                + align128_f32(batch * kv_dim)
        } else {
            let pre = (off_phase
                + align128_f32(batch * q_dim)
                + align128_f32(batch * kv_dim)
                + align128_f32(batch * kv_dim))
                .max(off_phase + align128_f32(batch * hs));
            pre + align128_f32(batch * q_dim)
        };
        max_off = max_off.max(off);
    }
    {
        let off = off_phase
            + align128_f32(batch * inter)
            + align128_f32(batch * inter).max(align128_f32(batch * hs));
        max_off = max_off.max(off);
    }
    max_off
}

pub fn qwen35_hmx_max_prefill_batch(cfg: &Qwen35Config) -> usize {
    for b in [128usize, 96, 64, 32] {
        if qwen35_hmx_prefill_l2_bytes(cfg, b) <= QWEN35_PREFILL_L2_BYTES {
            return b;
        }
    }
    for b in (1..32).rev() {
        if qwen35_hmx_prefill_l2_bytes(cfg, b) <= QWEN35_PREFILL_L2_BYTES {
            return b;
        }
    }
    1
}

pub fn qwen35_prefill_max_batch(cfg: &Qwen35Config, moe_max_prefill_batch: Option<usize>) -> usize {
    match moe_max_prefill_batch {
        Some(moe_b) => moe_b.max(1),
        None => qwen35_hmx_max_prefill_batch(cfg),
    }
}

pub fn qwen35_prefill_batch_size(
    cfg: &Qwen35Config,
    hmx_on: bool,
    moe_max_prefill_batch: Option<usize>,
    env_override: Option<usize>,
) -> usize {
    let max_b = qwen35_prefill_max_batch(cfg, moe_max_prefill_batch);
    let default_b = if hmx_on && moe_max_prefill_batch.is_none() {
        max_b
    } else {
        Q4_PREFILL_MAX_B.min(max_b)
    };
    env_override.unwrap_or(default_b).clamp(1, max_b)
}

pub fn qwen35_prefill_block_plan(total_rows: usize, prefill_b: usize) -> Vec<usize> {
    if total_rows == 0 {
        return Vec::new();
    }
    if total_rows == 1 {
        return vec![1];
    }
    let step = prefill_b.max(1);
    let mut plan = Vec::with_capacity(total_rows.div_ceil(step));
    let mut rem = total_rows;
    while rem > 0 {
        let b = rem.min(step);
        plan.push(b);
        rem -= b;
    }
    plan
}

#[inline]
pub fn max_verify_batch_for_config(cfg: &Qwen35Config) -> usize {
    let has_deltanet = (0..cfg.num_hidden_layers)
        .any(|l| cfg.layer_kind(l) == DenseLayerKind::DeltaNet);
    if has_deltanet {
        MAX_VERIFY_BATCH_DELTANET
    } else {
        MAX_VERIFY_BATCH_NO_DELTANET
    }
}

pub fn qwen35_snap_budget_bytes_with_format(
    cfg: &Qwen35Config,
    kv_capacity: usize,
    fmt: KvFormat,
) -> (usize, usize, u64) {
    let state_layout = Qwen35HexStateLayout::from_config_with_format(cfg, kv_capacity, fmt);
    let mut snap_cursor = 0u64;
    for off in &state_layout.layers {
        match *off {
            Qwen35HexLayerOff::FullAttn { .. } => {}
            Qwen35HexLayerOff::SlidingAttn { .. } => {
                let slot_kv_bytes =
                    hex_kv_snapshot_slot_bytes(fmt, cfg.num_key_value_heads, cfg.head_dim) as u64;
                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                snap_cursor += slot_kv_bytes;
                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                snap_cursor += slot_kv_bytes;
            }
            Qwen35HexLayerOff::DeltaNet { .. } => {
                let conv_bytes = (state_layout.conv_len * 4) as u64;
                let s_bytes = (state_layout.s_len * 4) as u64;
                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                snap_cursor += conv_bytes;
                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                snap_cursor += s_bytes;
            }
            Qwen35HexLayerOff::ShortConv { conv_len, .. } => {
                let conv_bytes = (conv_len * 4) as u64;
                snap_cursor = align_up(snap_cursor, DATA_ALIGN);
                snap_cursor += conv_bytes;
            }
        }
    }
    let max_b = max_verify_batch_for_config(cfg);
    let snap_step_stride = align_up(snap_cursor, DATA_ALIGN) as usize;
    let snap_total_bytes = if snap_step_stride > 0 {
        align_up(((max_b - 1) * snap_step_stride) as u64, 4096)
    } else {
        0
    };
    (max_b, snap_step_stride, snap_total_bytes)
}

pub fn qwen35_snap_budget_bytes(cfg: &Qwen35Config, kv_capacity: usize) -> (usize, usize, u64) {
    qwen35_snap_budget_bytes_with_format(cfg, kv_capacity, KvFormat::F16)
}

pub fn qwen35_static_mapped_bytes(
    total_slab_bytes: u64,
    lm_head_size: usize,
    meta_size: usize,
    state_total_bytes: usize,
    snap_total_bytes: u64,
    has_moe: bool,
) -> u64 {
    total_slab_bytes
        .saturating_add(lm_head_size as u64)
        .saturating_add(meta_size as u64)
        .saturating_add(state_total_bytes as u64)
        .saturating_add(snap_total_bytes)
        .saturating_add(if has_moe {
            align_up(std::mem::size_of::<StepLinkMem>() as u64, 4096)
        } else {
            0
        })
}

pub const HEXAGON_MAX_MAPPED_RPCMEM_BYTES: u64 = 2355 * 1024 * 1024;

pub const HEXAGON_DENSE_MAPPED_RPCMEM_BYTES: u64 = 3084 * 1024 * 1024;

pub const HEXAGON_LEGACY_MAPPED_RPCMEM_BYTES: u64 = 1536 * 1024 * 1024;

pub(crate) fn hexagon_window_bytes(has_moe: bool) -> u64 {
    if has_moe {
        HEXAGON_MAX_MAPPED_RPCMEM_BYTES
    } else {
        HEXAGON_DENSE_MAPPED_RPCMEM_BYTES
    }
}

pub fn hexagon_window_bytes_for_arch(has_moe: bool, dsp_arch: Option<u32>) -> u64 {
    let base = hexagon_window_bytes(has_moe);
    if dsp_arch.is_some_and(|a| a < 0x75) {
        base.min(HEXAGON_LEGACY_MAPPED_RPCMEM_BYTES)
    } else {
        base
    }
}

pub const QWEN35_LAYER_DELTANET: u32 = 0;
pub const QWEN35_LAYER_FULL_ATTN: u32 = 1;
pub const QWEN35_LAYER_SLIDING_ATTN: u32 = 2;
pub const QWEN35_LAYER_SHORTCONV: u32 = 3;

pub const QWEN35_SLAB_FLAG_QK_NORM: u32 = 1 << 0;
pub const QWEN35_SLAB_FLAG_GATED_ATTN: u32 = 1 << 1;
pub const QWEN35_SLAB_FLAG_SANDWICH_NORM: u32 = 1 << 2;
pub const QWEN35_SLAB_FLAG_HEAD_GATE: u32 = 1 << 3;
pub const QWEN35_SLAB_FLAG_DUAL_ROPE: u32 = 1 << 4;
pub const QWEN35_SLAB_FLAG_KV_Q8: u32 = 1 << 5;

pub fn validate_qwen35_hexagon_norm_quant_tails(
    cfg: &Qwen35Config,
    weights: &WeightSource,
) -> Result<(), String> {
    let q_dim = cfg.num_attention_heads.saturating_mul(cfg.head_dim);
    let dense_layers = cfg
        .moe
        .as_ref()
        .map(|m| m.first_moe_layer.min(cfg.num_hidden_layers))
        .unwrap_or(cfg.num_hidden_layers);
    let dense_inter = if dense_layers > 0 { cfg.intermediate_size } else { 0 };
    let dims = [
        ("hidden_size", cfg.hidden_size),
        ("intermediate_size", dense_inter),
        ("q_dim", q_dim),
    ];
    let odd: Vec<String> = dims
        .iter()
        .filter(|(_, v)| *v != 0 && v % 512 == 256)
        .map(|(n, v)| format!("{n}={v}"))
        .collect();
    if odd.is_empty() {
        return Ok(());
    }
    if cfg.moe.is_some() {
        return Err(format!(
            "Hexagon GqaDense+MoE requires activation widths that are multiples of 512 (striped expert quant), got {}",
            odd.join(", ")
        ));
    }
    if let WeightSource::Aegon(f) = weights {
        for e in &f.tensors {
            if e.ndim < 2 {
                continue;
            }
            let plain = matches!(e.dtype, DType::Q4G32 | DType::F32 | DType::F16 | DType::BF16 | DType::U16);
            if !plain || e.had_log2() != 0 {
                return Err(format!(
                    "Hexagon multi-format/FWHT norm-quant kernels require multiples of 512, got {} with tensor '{}' ({:?}, had_log2={})",
                    odd.join(", "),
                    e.name,
                    e.dtype,
                    e.had_log2()
                ));
            }
        }
    }
    Ok(())
}

pub fn validate_qwen35_hexagon_config(cfg: &Qwen35Config) -> Result<(), String> {
    if cfg.num_hidden_layers == 0 {
        return Err("Hexagon Qwen3.5/GqaDense requires num_hidden_layers > 0".into());
    }
    if cfg.full_attention_interval == 0 && cfg.conv_mix.is_none() {
        return Err("Hexagon Qwen3.5/GqaDense requires full_attention_interval > 0".into());
    }
    if cfg.hidden_size == 0 || cfg.hidden_size > 4096 || !cfg.hidden_size.is_multiple_of(256) {
        return Err(format!(
            "Hexagon Qwen3.5/GqaDense requires hidden_size in 256..=4096 (multiple of 256), got {}",
            cfg.hidden_size
        ));
    }
    let dense_layers = cfg
        .moe
        .as_ref()
        .map(|m| m.first_moe_layer.min(cfg.num_hidden_layers))
        .unwrap_or(cfg.num_hidden_layers);
    if dense_layers > 0
        && (cfg.intermediate_size == 0
            || cfg.intermediate_size > 16384
            || !cfg.intermediate_size.is_multiple_of(256))
    {
        return Err(format!(
            "Hexagon Qwen3.5/GqaDense requires intermediate_size in 256..=16384 (multiple of 256), got {}",
            cfg.intermediate_size
        ));
    }
    if cfg.head_dim == 0 || cfg.head_dim > 512 || !cfg.head_dim.is_multiple_of(64) {
        return Err(format!(
            "Hexagon Vhf KV requires head_dim in 64..=512 (multiple of 64), got {}",
            cfg.head_dim
        ));
    }
    if cfg.rotary_dim > cfg.head_dim || cfg.rotary_dim > 128 || !cfg.rotary_dim.is_multiple_of(2) {
        return Err(format!(
            "Hexagon Qwen3.5/GqaDense requires even rotary_dim <= min(head_dim, 128), got rotary_dim={} head_dim={}",
            cfg.rotary_dim, cfg.head_dim
        ));
    }
    if cfg.num_key_value_heads == 0
        || cfg.num_attention_heads < cfg.num_key_value_heads
        || !cfg.num_attention_heads.is_multiple_of(cfg.num_key_value_heads)
    {
        return Err(format!(
            "Hexagon GQA requires num_attention_heads ({}) divisible by num_key_value_heads ({}) > 0",
            cfg.num_attention_heads, cfg.num_key_value_heads
        ));
    }
    let q_dim = cfg.num_attention_heads.saturating_mul(cfg.head_dim);
    let kv_dim = cfg.num_key_value_heads.saturating_mul(cfg.head_dim);
    if q_dim == 0 || q_dim > 8192 || !q_dim.is_multiple_of(256) {
        return Err(format!(
            "Hexagon Qwen3.5/GqaDense requires q_dim=n_heads*head_dim in 256..=8192 (multiple of 256), got {q_dim}"
        ));
    }
    if kv_dim == 0 || kv_dim > 4096 {
        return Err(format!(
            "Hexagon Qwen3.5/GqaDense requires kv_dim=n_kv*head_dim in 1..=4096, got {kv_dim}"
        ));
    }
    let has_deltanet = (0..cfg.num_hidden_layers).any(|l| cfg.layer_kind(l) == DenseLayerKind::DeltaNet);
    if has_deltanet
        && (cfg.ssm_num_v_heads == 0 || cfg.ssm_num_k_heads == 0 || cfg.ssm_conv_kernel < 1)
    {
        return Err(format!(
            "Hexagon DeltaNet layers require ssm_num_v_heads>0, ssm_num_k_heads>0, ssm_conv_kernel>=1 (got v={} k={} conv={})",
            cfg.ssm_num_v_heads, cfg.ssm_num_k_heads, cfg.ssm_conv_kernel
        ));
    }
    if let Some(cm) = &cfg.conv_mix {
        if cm.layer_kinds.len() != cfg.num_hidden_layers {
            return Err(format!(
                "Hexagon conv_mix.layer_kinds len ({}) != num_hidden_layers ({})",
                cm.layer_kinds.len(),
                cfg.num_hidden_layers
            ));
        }
        let has_sc = cm.layer_kinds.contains(&DenseLayerKind::ShortConv);
        if has_sc && (cm.conv_kernel < 2 || cm.conv_kernel > 8) {
            return Err(format!(
                "Hexagon ShortConv requires conv_kernel in 2..=8, got {}",
                cm.conv_kernel
            ));
        }
        let has_sw = cm.layer_kinds.contains(&DenseLayerKind::SlidingAttn);
        if has_sw {
            if cm.sliding_window == 0 {
                return Err("Hexagon SlidingAttn requires sliding_window > 0".into());
            }
            if cfg.head_dim > 128 {
                return Err(format!(
                    "Hexagon SlidingAttn dual-RoPE requires head_dim <= 128, got {}",
                    cfg.head_dim
                ));
            }
        }
        if cm.head_gate && cfg.num_attention_heads > 64 {
            return Err(format!(
                "Hexagon head_gate requires num_attention_heads <= 64, got {}",
                cfg.num_attention_heads
            ));
        }
    }
    if let Some(moe) = &cfg.moe {
        if moe.first_moe_layer > cfg.num_hidden_layers {
            return Err(format!(
                "Hexagon MoE first_moe_layer ({}) exceeds num_hidden_layers ({})",
                moe.first_moe_layer, cfg.num_hidden_layers
            ));
        }
        if moe.first_moe_layer < cfg.num_hidden_layers {
            if cfg.hidden_size > 2048 {
                return Err(format!(
                    "Hexagon Q3/Q4 MoE requires hidden_size <= 2048, got {}",
                    cfg.hidden_size
                ));
            }
            if q_dim > 4096 {
                return Err(format!(
                    "Hexagon MoE trunk scratch requires q_dim=n_heads*head_dim <= 4096, got {q_dim}"
                ));
            }
            if kv_dim > 2048 {
                return Err(format!(
                    "Hexagon MoE trunk scratch requires kv_dim=n_kv*head_dim <= 2048, got {kv_dim}"
                ));
            }
            if moe.num_experts == 0 || moe.num_experts > 512 {
                return Err(format!(
                    "Hexagon MoE requires num_experts in 1..=512, got {}",
                    moe.num_experts
                ));
            }
            if moe.top_k == 0 || moe.top_k > 16 || moe.top_k > moe.num_experts {
                return Err(format!(
                    "Hexagon MoE requires top_k in 1..=min(16, num_experts={}), got {}",
                    moe.num_experts, moe.top_k
                ));
            }
            if moe.expert_intermediate < 256
                || moe.expert_intermediate > 2048
                || moe.expert_intermediate % 256 != 0
            {
                return Err(format!(
                    "Hexagon MoE requires expert_intermediate in 256..=2048 (multiple of 256), got {}",
                    moe.expert_intermediate
                ));
            }
            if moe.shared_intermediate != 0
                && (moe.shared_intermediate > 2048 || moe.shared_intermediate % 256 != 0)
            {
                return Err(format!(
                    "Hexagon MoE trunk scratch requires shared_intermediate == 0 or multiple of 256 <= 2048, got {}",
                    moe.shared_intermediate
                ));
            }
            for l in moe.first_moe_layer..cfg.num_hidden_layers {
                match cfg.layer_kind(l) {
                    DenseLayerKind::FullAttn | DenseLayerKind::ShortConv => {}
                    other => {
                        return Err(format!(
                            "Hexagon GqaDense+MoE supports FullAttn or ShortConv on MoE layer {l}, got {other:?}"
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn check_qwen35_hexagon_memory_budget_with_reserve(
    total_slab_bytes: u64,
    state_total_bytes: u64,
    snap_bytes: u64,
    va_reserve_bytes: u64,
    window_bytes: u64,
) -> Result<(), String> {
    let required = total_slab_bytes
        .saturating_add(state_total_bytes)
        .saturating_add(snap_bytes)
        .saturating_add(va_reserve_bytes);
    if required > window_bytes {
        let gib = 1024.0 * 1024.0 * 1024.0;
        return Err(format!(
            "model requires {:.2} GiB of Hexagon mapped rpcmem ({:.2} GiB weight slabs + {:.2} GiB state + {:.2} GiB VA reserve), \
             exceeding the ~{:.2} GiB 32-bit CDSP address window; use the Vulkan or CPU backend for this model",
            required as f64 / gib,
            total_slab_bytes as f64 / gib,
            state_total_bytes.saturating_add(snap_bytes) as f64 / gib,
            va_reserve_bytes as f64 / gib,
            window_bytes as f64 / gib,
        ));
    }
    Ok(())
}

pub fn check_qwen35_hexagon_memory_budget(
    total_slab_bytes: u64,
    state_total_bytes: u64,
    snap_bytes: u64,
) -> Result<(), String> {
    check_qwen35_hexagon_memory_budget_with_reserve(
        total_slab_bytes,
        state_total_bytes,
        snap_bytes,
        64 * 1024 * 1024,
        HEXAGON_MAX_MAPPED_RPCMEM_BYTES,
    )
}

