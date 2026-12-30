use aegon_core::dory2::{Dory2Config, Dory2KvMode, Dory2LayerKind, Dory2Region};
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::handoff::KvFormat;

use crate::hex_kv_tensor_bytes;

pub const DSP_METHOD_DORY2: u32 = 31;
pub const DORY2_SUBOP_STEP: u32 = 7;

pub const DORY2_LAYER_GDP: u32 = 0;
pub const DORY2_LAYER_ATTN: u32 = 1;
pub const DORY2_LAYER_MLP: u32 = 2;

pub const DORY2_VL_FLAG_HAS_COND: u32 = 1 << 0;

pub const DORY2_STEP_FLAG_KV_Q8: u32 = 1 << 0;
pub const DORY2_STEP_FLAG_LM_HEAD_STRIPED: u32 = 1 << 1;
pub const DORY2_STEP_FLAG_STATE_PROJ_STRIPED: u32 = 1 << 2;
pub const DORY2_STEP_FLAG_COMPUTE_HEAD: u32 = 1 << 3;
pub const DORY2_STEP_FLAG_ALL_NORM_OUT: u32 = 1 << 4;

pub const DORY2_MAX_WRITES: usize = 4;
pub const DORY2_MAX_DK: usize = 128;
pub const DORY2_MAX_PREFILL_B: usize = 128;
pub const DORY2_HVX_PREFILL_B: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dory2LayerDesc {
    pub kind: u32,
    pub flags: u32,
    pub slab_dsp_va: u32,
    pub norm_off: u32,
    pub cond_gamma_off: u32,
    pub cond_beta_off: u32,
    pub cond_gate_off: u32,
    pub cond_ag_off: u32,
    pub down_qs_off: u32,
    pub down_hi_off: u32,
    pub down_sc_off: u32,
    pub up_qs_off: u32,
    pub up_hi_off: u32,
    pub up_sc_off: u32,
    pub w0_qs_off: u32,
    pub w0_hi_off: u32,
    pub w0_sc_off: u32,
    pub w1_qs_off: u32,
    pub w1_hi_off: u32,
    pub w1_sc_off: u32,
    pub w2_qs_off: u32,
    pub w2_hi_off: u32,
    pub w2_sc_off: u32,
    pub w3_qs_off: u32,
    pub w3_hi_off: u32,
    pub w3_sc_off: u32,
    pub gdp_conv_off: u32,
    pub gdp_a_log_off: u32,
    pub gdp_dt_bias_off: u32,
    pub gdp_norm_off: u32,
    pub state0_off: u32,
    pub state1_off: u32,
    pub mat_dtypes: u32,
    pub had_log2_pack: u32,
    pub fitq_mask: u32,
}

const _: () = assert!(std::mem::size_of::<Dory2LayerDesc>() == 140);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dory2StepDesc {
    pub subop: u32,
    pub flags: u32,
    pub batch: u32,
    pub pos0: u32,
    pub loops: u32,
    pub n_input_layers: u32,
    pub n_recurrent_layers: u32,
    pub n_output_layers: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub vocab_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub kv_capacity: u32,
    pub gdp_value_heads: u32,
    pub gdp_value_dim: u32,
    pub gdp_key_heads: u32,
    pub gdp_key_dim: u32,
    pub gdp_writes: u32,
    pub conv_kernel: u32,
    pub adapter_rank: u32,
    pub max_loops: u32,
    pub rms_norm_eps: f32,
    pub vlayers_dsp_va: u32,
    pub state_dsp_va: u32,
    pub seam_dsp_va: u32,
    pub entry_norm_off: u32,
    pub base_alpha_off: u32,
    pub entry_gamma_off: u32,
    pub entry_beta_off: u32,
    pub input_mix_off: u32,
    pub exit_gate_off: u32,
    pub state_proj_qs_off: u32,
    pub state_proj_hi_off: u32,
    pub state_proj_sc_off: u32,
    pub state_proj_bias_off: u32,
    pub state_proj_dtype: u32,
    pub output_norm_off: u32,
    pub lm_head_dsp_va: u32,
    pub lm_head_sc_off: u32,
    pub lm_head_had_log2: u32,
}

const _: () = assert!(std::mem::size_of::<Dory2StepDesc>() == 168);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dory2HexLayerSlot {
    Gdp {
        conv_off: usize,
        s_off: usize,
    },
    Kv {
        k_off: usize,
        v_off: usize,
    },
    SharedKvAlias {
        base_vidx: usize,
        k_off: usize,
        v_off: usize,
    },
    Mlp,
}

#[derive(Clone, Debug)]
pub struct Dory2HexStateLayout {
    pub kv_capacity: usize,
    pub kv_format: KvFormat,
    pub loops: usize,
    pub kv_mode: Dory2KvMode,
    pub conv_len: usize,
    pub s_len: usize,
    pub kv_tensor_bytes: usize,
    pub slots: Vec<Dory2HexLayerSlot>,
    pub total_bytes: usize,
}

impl Dory2HexStateLayout {
    pub fn from_config(
        cfg: &Dory2Config,
        kv_capacity: usize,
        loops: usize,
        kv_mode: Dory2KvMode,
        kv_format: KvFormat,
    ) -> Self {
        let conv_len = cfg.conv_state_len();
        let s_len = cfg.gdp_state_len();
        let conv_bytes = (conv_len * 4) as u64;
        let s_bytes = (s_len * 4) as u64;
        let kv_tensor_bytes =
            hex_kv_tensor_bytes(kv_format, false, cfg.num_key_value_heads, kv_capacity, cfg.head_dim);
        let kv_bytes_u64 = kv_tensor_bytes as u64;
        let total_v = cfg.virtual_layers(loops);
        let mut slots = Vec::with_capacity(total_v);
        let mut cursor = 0u64;

        let mut push_slot = |layer: usize, k: usize| {
            debug_assert_eq!(slots.len(), cfg.virtual_index(layer, k, loops));
            match cfg.layer_kinds[layer] {
                Dory2LayerKind::Gdp => {
                    cursor = align_up(cursor, DATA_ALIGN);
                    let conv_off = cursor as usize;
                    cursor += conv_bytes;
                    cursor = align_up(cursor, DATA_ALIGN);
                    let s_off = cursor as usize;
                    cursor += s_bytes;
                    slots.push(Dory2HexLayerSlot::Gdp { conv_off, s_off });
                }
                Dory2LayerKind::Attention => {
                    if cfg.region(layer) == Dory2Region::Recurrent
                        && kv_mode == Dory2KvMode::LastLoop
                        && k > 0
                    {
                        let base_vidx = cfg.virtual_index(layer, 0, loops);
                        let (k_off, v_off) = match slots[base_vidx] {
                            Dory2HexLayerSlot::Kv { k_off, v_off } => (k_off, v_off),
                            _ => unreachable!("base recurrent attention slot must be Kv"),
                        };
                        slots.push(Dory2HexLayerSlot::SharedKvAlias {
                            base_vidx,
                            k_off,
                            v_off,
                        });
                    } else {
                        cursor = align_up(cursor, DATA_ALIGN);
                        let k_off = cursor as usize;
                        cursor += kv_bytes_u64;
                        cursor = align_up(cursor, DATA_ALIGN);
                        let v_off = cursor as usize;
                        cursor += kv_bytes_u64;
                        slots.push(Dory2HexLayerSlot::Kv { k_off, v_off });
                    }
                }
                Dory2LayerKind::Mlp => {
                    slots.push(Dory2HexLayerSlot::Mlp);
                }
            }
        };

        for l in 0..cfg.n_input_layers {
            push_slot(l, 0);
        }
        for k in 0..loops {
            for l in cfg.n_input_layers..cfg.n_input_layers + cfg.n_recurrent_layers {
                push_slot(l, k);
            }
        }
        for l in cfg.n_input_layers + cfg.n_recurrent_layers..cfg.num_layers() {
            push_slot(l, 0);
        }
        assert_eq!(slots.len(), total_v);

        let total_bytes = align_up(cursor.max(4096), 4096) as usize;
        Self {
            kv_capacity,
            kv_format,
            loops,
            kv_mode,
            conv_len,
            s_len,
            kv_tensor_bytes,
            slots,
            total_bytes,
        }
    }
}

pub fn transpose_gdp_s_dsp_to_host(
    dsp_s: &[f32],
    host_s: &mut [f32],
    hv: usize,
    dv: usize,
    dk: usize,
) {
    let head_len = dv * dk;
    assert_eq!(dsp_s.len(), hv * head_len);
    assert_eq!(host_s.len(), hv * head_len);
    for h in 0..hv {
        let src = &dsp_s[h * head_len..(h + 1) * head_len];
        let dst = &mut host_s[h * head_len..(h + 1) * head_len];
        for c in 0..dk {
            let src_row = &src[c * dv..(c + 1) * dv];
            for r in 0..dv {
                dst[r * dk + c] = src_row[r];
            }
        }
    }
}

pub fn transpose_gdp_s_host_to_dsp(
    host_s: &[f32],
    dsp_s: &mut [f32],
    hv: usize,
    dv: usize,
    dk: usize,
) {
    let head_len = dv * dk;
    assert_eq!(host_s.len(), hv * head_len);
    assert_eq!(dsp_s.len(), hv * head_len);
    for h in 0..hv {
        let src = &host_s[h * head_len..(h + 1) * head_len];
        let dst = &mut dsp_s[h * head_len..(h + 1) * head_len];
        for r in 0..dv {
            let src_row = &src[r * dk..(r + 1) * dk];
            for c in 0..dk {
                dst[c * dv + r] = src_row[c];
            }
        }
    }
}
