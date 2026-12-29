use super::*;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Qwen4LayerDesc {
    pub(crate) is_full_attn: u32,
    pub(crate) pos: u32,
    pub(crate) hidden_size: u32,
    pub(crate) hc_count: u32,
    pub(crate) hc_lowrank: u32,
    pub(crate) num_heads: u32,
    pub(crate) num_kv_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) rotary_dim: u32,
    pub(crate) ssm_num_k_heads: u32,
    pub(crate) ssm_num_v_heads: u32,
    pub(crate) ssm_state_size: u32,
    pub(crate) ssm_inner_size: u32,
    pub(crate) num_experts: u32,
    pub(crate) top_k: u32,
    pub(crate) shexp_inter: u32,
    pub(crate) kv_capacity: u32,
    pub(crate) rms_norm_eps: f32,
    pub(crate) slab_dsp_va: u32,
    pub(crate) state_dsp_va: u32,
    pub(crate) hc_attn_norm_off: u32,
    pub(crate) hc_attn_down_qs_off: u32,
    pub(crate) hc_attn_down_sc_off: u32,
    pub(crate) hc_attn_up_qs_off: u32,
    pub(crate) hc_attn_up_sc_off: u32,
    pub(crate) qkv_gate_qs_off: u32,
    pub(crate) qkv_gate_sc_off: u32,
    pub(crate) beta_alpha_f32_off: u32,
    pub(crate) ssm_out_qs_off: u32,
    pub(crate) ssm_out_sc_off: u32,
    pub(crate) ssm_conv1d_off: u32,
    pub(crate) ssm_a_off: u32,
    pub(crate) ssm_dt_bias_off: u32,
    pub(crate) ssm_norm_off: u32,
    pub(crate) state_conv_off: u32,
    pub(crate) state_s_off: u32,
    pub(crate) q_qs_off: u32,
    pub(crate) q_sc_off: u32,
    pub(crate) k_qs_off: u32,
    pub(crate) k_sc_off: u32,
    pub(crate) v_qs_off: u32,
    pub(crate) v_sc_off: u32,
    pub(crate) o_qs_off: u32,
    pub(crate) o_sc_off: u32,
    pub(crate) q_norm_off: u32,
    pub(crate) k_norm_off: u32,
    pub(crate) kv_k_off: u32,
    pub(crate) kv_v_off: u32,
    pub(crate) hc_ffn_norm_off: u32,
    pub(crate) hc_ffn_down_qs_off: u32,
    pub(crate) hc_ffn_down_sc_off: u32,
    pub(crate) hc_ffn_up_qs_off: u32,
    pub(crate) hc_ffn_up_sc_off: u32,
    pub(crate) router_f32_off: u32,
    pub(crate) shexp_gate_inp_off: u32,
    pub(crate) shexp_gate_qs_off: u32,
    pub(crate) shexp_gate_sc_off: u32,
    pub(crate) shexp_up_qs_off: u32,
    pub(crate) shexp_up_sc_off: u32,
    pub(crate) shexp_down_qs_off: u32,
    pub(crate) shexp_down_sc_off: u32,
    pub(crate) mat_dtypes: u32,
    pub(crate) had_log2_pack: u32,
    pub(crate) qkv_gate_hi_off: u32,
    pub(crate) ssm_out_hi_off: u32,
    pub(crate) q_hi_off: u32,
    pub(crate) k_hi_off: u32,
    pub(crate) v_hi_off: u32,
    pub(crate) o_hi_off: u32,
    pub(crate) shexp_gate_hi_off: u32,
    pub(crate) shexp_up_hi_off: u32,
    pub(crate) shexp_down_hi_off: u32,
    pub(crate) layer_flags: u32,
    pub(crate) attention_scale: f32,
    pub(crate) router_bias_f32_off: u32,
    pub(crate) routed_scaling: f32,
    pub(crate) router_norm_eps: f32,
    pub(crate) layer_idx: u32,
}
const _: () = assert!(std::mem::size_of::<Qwen4LayerDesc>() == 312);

impl Qwen4LayerDesc {
    pub(crate) fn as_bytes(&self) -> &[u8; 312] {
        // SAFETY: same size (checked above), `repr(C)`, no padding.
        unsafe { &*(self as *const Self).cast() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Qwen4RouteOut {
    pub(crate) top_idx: [u32; 16],
    pub(crate) top_w: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Qwen4MoeStepDesc {
    pub(crate) top_k: u32,
    pub(crate) hs: u32,
    pub(crate) hc: u32,
    pub(crate) inter: u32,
    pub(crate) gate_bytes: u32,
    pub(crate) up_bytes: u32,
    pub(crate) gate_is_q4k: u32,
    pub(crate) up_is_q4k: u32,
    pub(crate) down_is_q4k: u32,
    pub(crate) has_next_layer: u32,
    pub(crate) return_h_streams: u32,
    pub(crate) exps_had_log2: u32,
    pub(crate) total_top_k: u32,
    pub(crate) exp_dsp_va: [u32; 16],
    pub(crate) top_w: [f32; 16],
    pub(crate) exp_slot: [u8; 16],
    pub(crate) next_layer: Qwen4LayerDesc,
}
const _: () = assert!(std::mem::size_of::<Qwen4MoeStepDesc>() == STEP_BYTES);
const _: () = assert!(std::mem::size_of::<Qwen4RouteOut>() == ROUTE_BYTES);

impl Qwen4MoeStepDesc {
    pub(crate) fn as_bytes(&self) -> &[u8; STEP_BYTES] {
        // SAFETY: same size (checked above), `repr(C)`, no padding.
        unsafe { &*(self as *const Self).cast() }
    }
}

impl Qwen4RouteOut {
    pub(crate) fn as_bytes_mut(&mut self) -> &mut [u8; ROUTE_BYTES] {
        // SAFETY: as above; every bit pattern is a valid u32 or f32.
        unsafe { &mut *(self as *mut Self).cast() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Qwen4PrefillDesc {
    pub(crate) op_code: u32,
    pub(crate) batch: u32,
    pub(crate) flags: u32,
    pub(crate) hs: u32,
    pub(crate) hc: u32,
    pub(crate) inter: u32,
    pub(crate) gate_bytes: u32,
    pub(crate) up_bytes: u32,
    pub(crate) n_groups: u32,
    pub(crate) snap_dsp_va: u32,
    pub(crate) snap_step_stride: u32,
    pub(crate) snap_conv_off: u32,
    pub(crate) snap_s_off: u32,
    pub(crate) exps_had_log2: u32,
    pub(crate) top_k: u32,
    pub(crate) layer: Qwen4LayerDesc,
}
const _: () = assert!(std::mem::size_of::<Qwen4PrefillDesc>() == 372);

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Qwen4ExpGroup {
    pub(crate) exp_dsp_va: u32,
    pub(crate) n_toks: u32,
    pub(crate) tok_idx: [u8; Q4_PREFILL_MAX_B],
    pub(crate) tok_k: [u8; Q4_PREFILL_MAX_B],
    pub(crate) tok_w: [f32; Q4_PREFILL_MAX_B],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Qwen4DbgEntry {
    pub(super) hash: u64,
    pub(super) first_bits: u32,
    pub(super) count: u32,
}

pub(super) const Q4_DBG_MAX_LAYERS: usize = 64;
pub(super) const Q4_DBG_MAX_TOKS: usize = 4;
pub(super) const Q4_DBG_NUM_STAGES: usize = 8;
pub(super) const Q4_DBG_STAGE_NAMES: [&str; 7] = [
    "hc_attn_mixed",
    "sublayer_out",
    "post_attn_h",
    "hc_ffn_mixed",
    "router_out",
    "shexp_out",
    "post_moe_h",
];

pub(super) const Q4P_FLAG_SNAP_REPLAY: u32 = 1 << 11;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(super) struct Qwen4DnReplayHdr {
    pub(super) state_dsp_va: u32,
    pub(super) snap_dsp_va: u32,
    pub(super) keep_tokens: u32,
    pub(super) num_layers: u32,
    pub(super) n_kh: u32,
    pub(super) n_vh: u32,
    pub(super) d_k: u32,
    pub(super) inner: u32,
    pub(super) eps: f32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Qwen4DnReplayEntry {
    pub(super) slab_dsp_va: u32,
    pub(super) ssm_conv1d_off: u32,
    pub(super) ssm_a_off: u32,
    pub(super) ssm_dt_bias_off: u32,
    pub(super) ssm_norm_off: u32,
    pub(super) state_conv_off: u32,
    pub(super) state_s_off: u32,
    pub(super) snap_conv_off: u32,
    pub(super) snap_s_off: u32,
    pub(super) snap_inputs_off: u32,
}

const _: () = assert!(std::mem::size_of::<Qwen4DnReplayHdr>() == 40);
const _: () = assert!(std::mem::size_of::<Qwen4DnReplayEntry>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Qwen4RestoreEntry {
    pub(super) dst_off: u32,
    pub(super) src_off: u32,
    pub(super) n_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Qwen4RestoreDesc {
    pub(super) state_dsp_va: u32,
    pub(super) snap_slot_dsp_va: u32,
    pub(super) num_entries: u32,
    pub(super) _pad: u32,
    pub(super) entries: [Qwen4RestoreEntry; MAX_RESTORE_ENTRIES],
}

const _: () = assert!(std::mem::size_of::<Qwen4ExpGroup>() == 200);
const _: () = assert!(std::mem::size_of::<Qwen4DbgEntry>() == 16);
const _: () = assert!(std::mem::size_of::<Qwen4RestoreEntry>() == 12);
const _: () = assert!(std::mem::size_of::<Qwen4RestoreDesc>() == 16 + MAX_RESTORE_ENTRIES * 12);

#[inline]
pub(super) fn q4p_align128(x: usize) -> usize {
    (x + 127) & !127
}

pub(super) const Q4_TRUNK_STEPS: [&str; 16] = [
    "hc_norm", "hc_down", "hc_up", "hc_mix", "qkv", "beta", "conv", "deltanet", "ssm_out", "attn_qkv", "attn",
    "attn_out", "inject", "router", "topk", "shexp",
];

pub(super) const Q4PT_MOE_QUANT: usize = 18;
pub(super) const Q4PT_DSP_TOTAL: usize = 22;
pub(super) const Q4PT_DSP_LAYERS: usize = 23;
pub(super) const Q4PT_DSP_CALLS: usize = 25;
pub(super) const Q4PT_COUNT: usize = 26;

pub(super) const Q4P_PROF_TRUNK_NAMES: [&str; 18] = [
    "hc_norm",
    "hc_down",
    "hc_up",
    "hc_mix",
    "qkv",
    "beta",
    "conv",
    "deltanet",
    "ssm_out",
    "attn_qkv",
    "attn_rope",
    "attn",
    "attn_out",
    "inject",
    "router",
    "topk",
    "shexp",
    "trunk_other",
];

pub(super) const Q4P_PROF_MOE_NAMES: [&str; 4] = [
    "moe_quant",
    "moe_experts",
    "moe_reduce",
    "moe_other",
];

const _: () = {
    assert!(Q4P_PROF_TRUNK_NAMES.len() == Q4PT_MOE_QUANT);
    assert!(Q4PT_MOE_QUANT + Q4P_PROF_MOE_NAMES.len() == Q4PT_DSP_TOTAL);
    assert!(Q4PT_DSP_CALLS + 1 == Q4PT_COUNT);
};

pub(crate) fn utimer_ns(ticks: u64) -> u64 {
    ticks * 10_000 / 192
}

#[inline]
fn pack_step_expert_dtypes(items: &[StepExpertItem]) -> u32 {
    debug_assert!(items.len() <= 16);
    let mut packed = 0u32;
    for (i, item) in items.iter().enumerate() {
        let dt = item
            .dtype
            .expect("mixed .aegon step item must carry ExpertDType");
        debug_assert!(dt != ExpertDType::Q4G32);
        packed |= (dt.fmt_id() as u32) << (2 * i);
    }
    packed
}

#[inline]
fn pack_group_n_toks(n_toks: u32, dtype: ExpertDType) -> u32 {
    debug_assert!(n_toks <= Q4_PREFILL_MAX_B as u32);
    debug_assert!(dtype != ExpertDType::Q4G32);
    (n_toks & 0x3FFF_FFFF) | ((dtype.fmt_id() as u32) << 30)
}

#[inline]
pub(super) fn encode_group_n_toks(en: &ExpertNames, eid: u32, n_toks: u32) -> u32 {
    if en.is_fitq {
        return n_toks;
    }
    if en.is_aegon_mixed() {
        let dt = en
            .expert_dtype(eid)
            .expect("mixed .aegon layer expert must have ExpertDType");
        pack_group_n_toks(n_toks, dt)
    } else {
        n_toks
    }
}

pub(crate) fn build_moe_step_desc(
    en: &ExpertNames,
    hs: usize,
    hc: usize,
    inter: usize,
    total_top_k: usize,
    items: &[StepExpertItem],
) -> Qwen4MoeStepDesc {
    debug_assert!(items.len() <= 16);
    let (gate_bytes, up_bytes, gate_is_q4k, up_is_q4k, down_is_q4k) = if en.is_fitq {
        (0u32, 0u32, Q4_EXP_MODE_FITQ, 0u32, 0u32)
    } else if en.is_aegon_mixed() {
        (
            0u32,
            0u32,
            Q4_EXP_MODE_AEGON_MIXED,
            pack_step_expert_dtypes(items),
            0u32,
        )
    } else if let Some(dt) = en.aegon_homogeneous_dtype() {
        let mode_tag = match dt {
            ExpertDType::Q2G32 => Q4_EXP_MODE_AEGON_Q2G32,
            ExpertDType::Q2G64 => Q4_EXP_MODE_AEGON_Q2G64,
            ExpertDType::Q3G32 => Q4_EXP_MODE_AEGON_Q3G32,
            ExpertDType::Q4G32 => unreachable!("Q4_G32 rejected at model load"),
        };
        (en.gate_bytes as u32, en.up_bytes as u32, mode_tag, 0u32, 0u32)
    } else {
        (
            en.gate_bytes as u32,
            en.up_bytes as u32,
            en.gate_is_q4k as u32,
            en.up_is_q4k as u32,
            en.down_is_q4k as u32,
        )
    };
    let mut s = Qwen4MoeStepDesc {
        top_k: items.len() as u32,
        hs: hs as u32,
        hc: hc as u32,
        inter: inter as u32,
        gate_bytes,
        up_bytes,
        gate_is_q4k,
        up_is_q4k,
        down_is_q4k,
        has_next_layer: 0,
        return_h_streams: 0,
        exps_had_log2: en.exps_had_log2,
        total_top_k: total_top_k as u32,
        exp_dsp_va: [0; 16],
        top_w: [0.0; 16],
        exp_slot: [0; 16],
        next_layer: Qwen4LayerDesc::default(),
    };
    for (i, item) in items.iter().enumerate() {
        s.exp_dsp_va[i] = item.dsp_va;
        s.top_w[i] = item.weight;
        s.exp_slot[i] = item.slot_k;
    }
    s
}

pub(crate) fn build_prefill_moe_desc(
    en: &ExpertNames,
    batch: usize,
    hs: usize,
    hc: usize,
    inter: usize,
    top_k: usize,
    n_groups: usize,
    base_flags: u32,
) -> Qwen4PrefillDesc {
    let (dtype_flag, gate_bytes, up_bytes) = if en.is_fitq {
        let f = Q4P_FLAG_FITQ | if en.fitq_shared_gu_in { Q4P_FLAG_FITQ_SHARED_GU } else { 0u32 };
        (f, 0u32, 0u32)
    } else if en.is_aegon_mixed() {
        (Q4P_FLAG_MIXED_DTYPE, 0u32, 0u32)
    } else if let Some(dt) = en.aegon_homogeneous_dtype() {
        let flag = match dt {
            ExpertDType::Q2G32 => 0u32,
            ExpertDType::Q2G64 => Q4P_FLAG_IS_G64,
            ExpertDType::Q3G32 => Q4P_FLAG_IS_Q3G32,
            ExpertDType::Q4G32 => unreachable!("Q4_G32 rejected at model load"),
        };
        (flag, en.gate_bytes as u32, en.up_bytes as u32)
    } else {
        (0u32, en.gate_bytes as u32, en.up_bytes as u32)
    };
    Qwen4PrefillDesc {
        op_code: 1,
        batch: batch as u32,
        flags: base_flags | dtype_flag,
        hs: hs as u32,
        hc: hc as u32,
        inter: inter as u32,
        gate_bytes,
        up_bytes,
        n_groups: n_groups as u32,
        snap_dsp_va: 0,
        snap_step_stride: 0,
        snap_conv_off: 0,
        snap_s_off: 0,
        exps_had_log2: en.exps_had_log2,
        top_k: top_k as u32,
        layer: Qwen4LayerDesc::default(),
    }
}
