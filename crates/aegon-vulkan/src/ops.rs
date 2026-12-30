use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::quant::q4_g32_scales_offset;
use aegon_core::weights::WeightSource;

use crate::vk::{VkBuf, VkContext};

#[repr(C)]
pub struct Q4GemvPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub alpha: f32,
    pub add_to_y: u32,
}

#[repr(C)]
pub struct Q4GemvGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub mode: u32,
}

#[repr(C)]
pub struct Q4GemmPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
}

#[repr(C)]
pub struct QuantActPush {
    pub total_groups: u32,
    pub x_vec4_off: u32,
    pub q_word_off: u32,
    pub meta_vec2_off: u32,
}

#[repr(C)]
pub struct FwhtPush {
    pub total_blocks: u32,
    pub x_f32_off: u32,
    pub y_f32_off: u32,
    pub had_log2: u32,
}

#[repr(C)]
pub struct QuantActHadPush {
    pub total_blocks: u32,
    pub x_f32_off: u32,
    pub q_word_off: u32,
    pub meta_vec2_off: u32,
    pub had_log2: u32,
}

#[repr(C)]
pub struct Q2GemmDp4aPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub q_uvec4_off: u32,
    pub meta_vec2_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
}

#[repr(C)]
pub struct Q4GemmDp4aPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub q_uvec4_off: u32,
    pub meta_vec2_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
}

#[repr(C)]
pub struct Q2kGemvPush {
    pub rows: u32,
    pub cols: u32,
    pub w_word_off: u32,
    pub x_f32_off: u32,
    pub y_f32_off: u32,
    pub alpha: f32,
}

#[repr(C)]
pub struct Q2g32GemvPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub alpha: f32,
    pub add_to_y: u32,
}

#[repr(C)]
pub struct Q2g32GemvGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q2g32GemmPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q2g32GemmGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
    pub idx_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3g32GemmPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub hi1_word_off: u32,
    pub sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3g32GemmGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_hi1_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_hi1_word_off: u32,
    pub u_sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
    pub idx_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q2g32GemmDp4aPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub q_uvec4_off: u32,
    pub meta_vec2_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q2g32GemmDp4aGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_sc_word_off: u32,
    pub q_uvec4_off: u32,
    pub meta_vec2_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
}

#[repr(C)]
pub struct F32GemvPush {
    pub rows: u32,
    pub cols: u32,
    pub w_vec4_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
}

#[repr(C)]
pub struct RmsNormPush {
    pub group_size: u32,
    pub x_off: u32,
    pub w_off: u32,
    pub y_off: u32,
    pub eps: f32,
    pub w_broadcast: u32,
}

#[repr(C)]
pub struct RmsNormFusePush {
    pub group_size: u32,
    pub x_off: u32,
    pub h_off: u32,
    pub y_off: u32,
    pub w1_off: u32,
    pub w2_off: u32,
    pub eps: f32,
    pub x_scale: f32,
    pub h_scale: f32,
}

#[repr(C)]
pub struct ActMulPush {
    pub count: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub d_off: u32,
    pub mode: u32,
    pub alpha: f32,
    pub b_stride: u32,
}

#[repr(C)]
pub struct AttnPush {
    pub n_heads: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub kv_stride: u32,
    pub kv_cap: u32,
    pub is_sliding: u32,
    pub start_pos: u32,
    pub seq_len: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub gate_off: u32,
    pub out_off: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnQ8Push {
    pub n_heads: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub kv_stride: u32,
    pub kv_cap: u32,
    pub is_sliding: u32,
    pub start_pos: u32,
    pub seq_len: u32,
    pub q_off: u32,
    pub k_q8_off: u32,
    pub k_sc_off: u32,
    pub v_q8_off: u32,
    pub v_sc_off: u32,
    pub gate_off: u32,
    pub out_off: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnQ8NewPush {
    pub n_heads: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub kv_stride: u32,
    pub kv_cap: u32,
    pub is_sliding: u32,
    pub start_pos: u32,
    pub seq_len: u32,
    pub q_off: u32,
    pub k_q8_off: u32,
    pub k_sc_off: u32,
    pub v_q8_off: u32,
    pub v_sc_off: u32,
    pub gate_off: u32,
    pub out_off: u32,
    pub scale: f32,
    pub split_min: u32,
    pub max_split: u32,
    pub scratch_s_stride: u32,
    pub n_hg: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnQ8CombinePush {
    pub n_heads: u32,
    pub hd: u32,
    pub kv_cap: u32,
    pub is_sliding: u32,
    pub start_pos: u32,
    pub seq_len: u32,
    pub gate_off: u32,
    pub out_off: u32,
    pub split_min: u32,
    pub max_split: u32,
    pub scratch_s_stride: u32,
}

#[repr(C)]
pub struct DeltaNetPush {
    pub n_kh: u32,
    pub n_vh: u32,
    pub d_k: u32,
    pub d_v: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub z_off: u32,
    pub alpha_off: u32,
    pub beta_off: u32,
    pub ssm_a_off: u32,
    pub dt_bias_off: u32,
    pub ssm_norm_off: u32,
    pub state_s_off: u32,
    pub y_off: u32,
    pub use_sigmoid_gate: u32,
    pub eps: f32,
    pub batch: u32,
    pub qkv_stride: u32,
    pub z_stride: u32,
    pub ab_stride: u32,
}

#[repr(C)]
pub struct ConvSiluPush {
    pub qkv_dim: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub hist_off: u32,
    pub out_off: u32,
    pub batch: u32,
}

#[repr(C)]
pub struct QkNormRopePush {
    pub n_heads: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub rope_angles: u32,
    pub rope_pair_stride: u32,
    pub rope_denom: u32,
    pub q_in_off: u32,
    pub k_in_off: u32,
    pub v_in_off: u32,
    pub q_out_off: u32,
    pub gate_out_off: u32,
    pub q_norm_off: u32,
    pub k_norm_off: u32,
    pub kv_k_off: u32,
    pub kv_v_off: u32,
    pub kv_slot: u32,
    pub kv_stride: u32,
    pub pos: u32,
    pub rope_theta: f32,
    pub eps: f32,
    pub norm_v: u32,
    pub mrope_off: u32,
}

#[repr(C)]
pub struct QkNormRopeQ8Push {
    pub n_heads: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub rope_angles: u32,
    pub rope_pair_stride: u32,
    pub rope_denom: u32,
    pub q_in_off: u32,
    pub k_in_off: u32,
    pub v_in_off: u32,
    pub q_out_off: u32,
    pub gate_out_off: u32,
    pub q_norm_off: u32,
    pub k_norm_off: u32,
    pub kv_k_q8_off: u32,
    pub kv_k_sc_off: u32,
    pub kv_v_q8_off: u32,
    pub kv_v_sc_off: u32,
    pub kv_slot: u32,
    pub kv_stride: u32,
    pub pos: u32,
    pub rope_theta: f32,
    pub eps: f32,
    pub norm_v: u32,
    pub mrope_off: u32,
}

#[repr(C)]
pub struct HcOpsPush {
    pub mode: u32,
    pub hs: u32,
    pub hc: u32,
    pub lr: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub d_off: u32,
    pub alpha: f32,
}

#[repr(C)]
pub struct RmsNormBatchPush {
    pub group_size: u32,
    pub tok_stride: u32,
    pub x_off: u32,
    pub w_off: u32,
    pub y_off: u32,
    pub eps: f32,
}

#[repr(C)]
pub struct Qwen4ConvSiluPush {
    pub qkv_dim: u32,
    pub z_dim: u32,
    pub in_stride: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub hist_off: u32,
    pub out_off: u32,
    pub z_out_off: u32,
    pub batch: u32,
}

#[repr(C)]
pub struct HcOpsBatchPush {
    pub mode: u32,
    pub hs: u32,
    pub hc: u32,
    pub lr: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub d_off: u32,
    pub aux: u32,
    pub meta_sh_off: u32,
    pub meta_idx_off: u32,
    pub meta_w_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeGatherQ8Push {
    pub cols: u32,
    pub n_assigns: u32,
    pub src_q_off: u32,
    pub src_m_off: u32,
    pub idx_off: u32,
    pub dst_q_off: u32,
    pub dst_m_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeTopkPush {
    pub num_experts: u32,
    pub top_k: u32,
    pub logits_off: u32,
    pub bias_off: u32,
    pub ids_off: u32,
    pub weights_off: u32,
    pub routed_scaling: f32,
    pub norm_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeGroupPush {
    pub num_experts: u32,
    pub batch: u32,
    pub top_k: u32,
    pub ids_off: u32,
    pub counts_off: u32,
    pub slots_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeGluPush {
    pub rows: u32,
    pub cols: u32,
    pub e_start: u32,
    pub e_end: u32,
    pub expert_stride_words: u32,
    pub g_qs_rel: u32,
    pub g_hi1_rel: u32,
    pub g_sc_rel: u32,
    pub u_qs_rel: u32,
    pub u_hi1_rel: u32,
    pub u_sc_rel: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub route_ids_off: u32,
    pub counts_off: u32,
    pub slots_off: u32,
    pub batch: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeDownPush {
    pub rows: u32,
    pub cols: u32,
    pub e_start: u32,
    pub e_end: u32,
    pub expert_stride_words: u32,
    pub d_qs_rel: u32,
    pub d_hi1_rel: u32,
    pub d_sc_rel: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub route_ids_off: u32,
    pub route_w_off: u32,
    pub counts_off: u32,
    pub slots_off: u32,
    pub batch: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeReducePush {
    pub hs: u32,
    pub top_k: u32,
    pub moe_out_off: u32,
    pub shared_off: u32,
    pub dst_off: u32,
    pub batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShortConvPush {
    pub hs: u32,
    pub kernel: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub hist_off: u32,
    pub out_off: u32,
    pub u_save_off: u32,
    pub batch: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HeadGatePush {
    pub n_heads: u32,
    pub hd: u32,
    pub gate_off: u32,
    pub out_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AuxTapPush {
    pub hs_vec4: u32,
    pub n_aux: u32,
    pub slot: u32,
    pub src_vec4_off: u32,
    pub dst_vec4_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DSparkAttnPush {
    pub n_heads: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub kv_stride: u32,
    pub total_kv: u32,
    pub q_off: u32,
    pub k_q8_off: u32,
    pub k_sc_off: u32,
    pub v_q8_off: u32,
    pub v_sc_off: u32,
    pub out_off: u32,
    pub scale: f32,
    pub n_hg: u32,
    pub n_splits: u32,
    pub gh: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DSparkMarkovS1Push {
    pub vocab: u32,
    pub hs: u32,
    pub rank: u32,
    pub step: u32,
    pub anchor_tok: u32,
    pub base_off: u32,
    pub h_f32_off: u32,
    pub w1_qs_word_off: u32,
    pub w1_sc_word_off: u32,
    pub w2_qs_word_off: u32,
    pub w2_sc_word_off: u32,
    pub conf_w_f32_off: u32,
    pub conf_b_f32_off: u32,
    pub s1_val_off: u32,
    pub s1_idx_off: u32,
    pub tok_off: u32,
    pub conf_logit_off: u32,
    pub conf_prob_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DSparkMarkovS2Push {
    pub n_blocks: u32,
    pub s1_val_off: u32,
    pub s1_idx_off: u32,
    pub out_tok_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DFlashConvPush {
    pub hs: u32,
    pub group_size: u32,
    pub block_rows: u32,
    pub mode: u32,
    pub in_off: u32,
    pub d_off: u32,
    pub out_off: u32,
    pub base_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DFlashAttnPush {
    pub n_heads: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub kv_stride: u32,
    pub p_ctx: u32,
    pub run_b: u32,
    pub window: u32,
    pub block_causal: u32,
    pub ctx_ring_cap: u32,
    pub q_off: u32,
    pub k_q8_off: u32,
    pub k_sc_off: u32,
    pub v_q8_off: u32,
    pub v_sc_off: u32,
    pub out_off: u32,
    pub scale: f32,
    pub n_hg: u32,
    pub n_splits: u32,
    pub gh: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DFlashTopkS1Push {
    pub n_vocab: u32,
    pub row_stride: u32,
    pub top_k: u32,
    pub n_blocks: u32,
    pub logits_off: u32,
    pub s1_off: u32,
    pub use_d2t: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DFlashTopkS2Push {
    pub n_blocks: u32,
    pub top_k: u32,
    pub s1_off: u32,
    pub out_ids_off: u32,
    pub out_vals_off: u32,
    pub out_mass_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VerifyGemmPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
    pub alpha: f32,
    pub ple_off: u32,
    pub ple_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VerifyGemmGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3VerifyGemmPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub hi1_word_off: u32,
    pub sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
    pub alpha: f32,
    pub ple_off: u32,
    pub ple_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3VerifyGemmGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_hi1_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_hi1_word_off: u32,
    pub u_sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VerifyDp4aPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub q_uvec4_off: u32,
    pub meta_vec2_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
    pub alpha: f32,
    pub ple_off: u32,
    pub ple_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VerifyDp4aGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_sc_word_off: u32,
    pub q_uvec4_off: u32,
    pub meta_vec2_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3VerifyDp4aPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub hi1_word_off: u32,
    pub sc_word_off: u32,
    pub q_uvec4_off: u32,
    pub meta_vec2_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
    pub alpha: f32,
    pub ple_off: u32,
    pub ple_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3VerifyDp4aGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_hi1_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_hi1_word_off: u32,
    pub u_sc_word_off: u32,
    pub q_uvec4_off: u32,
    pub meta_vec2_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ConvSiluVerifyPush {
    pub qkv_dim: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub hist_off: u32,
    pub out_off: u32,
    pub batch: u32,
    pub save_snap: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeltaNetVerifyPush {
    pub n_kh: u32,
    pub n_vh: u32,
    pub d_k: u32,
    pub d_v: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub z_off: u32,
    pub alpha_off: u32,
    pub beta_off: u32,
    pub ssm_a_off: u32,
    pub dt_bias_off: u32,
    pub ssm_norm_off: u32,
    pub state_s_off: u32,
    pub y_off: u32,
    pub use_sigmoid_gate: u32,
    pub eps: f32,
    pub batch: u32,
    pub qkv_stride: u32,
    pub z_stride: u32,
    pub ab_stride: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SoftcapPush {
    pub count: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub cap: f32,
    pub inv_cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ArgmaxS1Push {
    pub vocab_size: u32,
    pub in_off: u32,
    pub row_stride: u32,
    pub num_blocks: u32,
    pub cap: f32,
    pub inv_cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ArgmaxS2Push {
    pub num_blocks: u32,
    pub out_u32_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpEmbedFetchPush {
    pub tok_idx: u32,
    pub row_start: u32,
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub hi1_word_off: u32,
    pub sc_word_off: u32,
    pub dst_off: u32,
    pub kind: u32,
    pub scale: f32,
    pub dst_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpQ8GemvPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpQ8GemmPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpExtraHeadPush {
    pub n_extra: u32,
    pub row_start: u32,
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub hi1_word_off: u32,
    pub sc_word_off: u32,
    pub extra_ids_off: u32,
    pub x_vec4_off: u32,
    pub out_logits_off: u32,
    pub kind: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpShortlistS1Push {
    pub prefix_n: u32,
    pub n_extra: u32,
    pub logits_off: u32,
    pub extra_ids_off: u32,
    pub part_max_off: u32,
    pub part_tok_off: u32,
    pub part_sum_off: u32,
    pub num_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpShortlistS2Push {
    pub num_blocks: u32,
    pub part_max_off: u32,
    pub part_tok_off: u32,
    pub part_sum_off: u32,
    pub tok_buf_off: u32,
    pub out_ids_off: u32,
    pub out_probs_off: u32,
    pub step: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpQ8GemvGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpTopkPush {
    pub n_items: u32,
    pub top_k: u32,
    pub scores_off: u32,
    pub out_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpCandHeadPush {
    pub n_cands: u32,
    pub per_centroid: u32,
    pub cols: u32,
    pub vocab_half: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub cent_off: u32,
    pub x_vec4_off: u32,
    pub out_scores_off: u32,
    pub out_ids_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtpArgmaxProbPush {
    pub n_cands: u32,
    pub scores_off: u32,
    pub ids_off: u32,
    pub tok_buf_off: u32,
    pub out_ids_off: u32,
    pub out_probs_off: u32,
    pub step: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dory2GdpPush {
    pub n_vh: u32,
    pub d_v: u32,
    pub n_kh: u32,
    pub d_k: u32,
    pub writes: u32,
    pub batch: u32,
    pub conv_off: u32,
    pub conv_stride: u32,
    pub in_off: u32,
    pub in_stride: u32,
    pub a_log_off: u32,
    pub dt_bias_off: u32,
    pub state_s_off: u32,
    pub y_off: u32,
    pub kq_prenormed: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dory2NormCondPush {
    pub mode: u32,
    pub hs: u32,
    pub in0_off: u32,
    pub in1_off: u32,
    pub out0_off: u32,
    pub out1_off: u32,
    pub w_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub mix_off: u32,
    pub prev_y_off: u32,
    pub prev_gate_off: u32,
    pub extra: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dory2ElemPush {
    pub mode: u32,
    pub count: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub d_off: u32,
    pub p0_off: u32,
    pub p1_off: u32,
    pub p2_off: u32,
    pub scalar: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dory2Bf16GemmPush {
    pub rows: u32,
    pub cols: u32,
    pub w_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dory2Q4AdapterUpPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub gate_off: u32,
    pub ad_off: u32,
    pub x_off: u32,
    pub batch: u32,
    pub x_row_stride: u32,
    pub mode: u32,
}

const _: () = {
    const fn check_push<T>(expected: usize) {
        let sz = std::mem::size_of::<T>();
        assert!(sz == expected, "Vulkan push-constant struct byte size mismatch with shader");
        assert!(sz <= 128, "Vulkan push-constant struct exceeds guaranteed 128-byte Vulkan 1.1 limit");
        assert!(sz.is_multiple_of(4), "Vulkan push-constant struct size must be a multiple of 4 bytes");
    }
    check_push::<Q4GemvPush>(32);
    check_push::<Q4GemvGluPush>(36);
    check_push::<Q4GemmPush>(32);
    check_push::<QuantActPush>(16);
    check_push::<FwhtPush>(16);
    check_push::<QuantActHadPush>(20);
    check_push::<Q2GemmDp4aPush>(36);
    check_push::<Q4GemmDp4aPush>(36);
    check_push::<Q2kGemvPush>(24);
    check_push::<Q2g32GemvPush>(32);
    check_push::<Q2g32GemvGluPush>(36);
    check_push::<Q2g32GemmPush>(32);
    check_push::<Q2g32GemmGluPush>(44);
    check_push::<Q3g32GemmPush>(36);
    check_push::<Q3g32GemmGluPush>(52);
    check_push::<Q2g32GemmDp4aPush>(36);
    check_push::<Q2g32GemmDp4aGluPush>(44);
    check_push::<F32GemvPush>(20);
    check_push::<RmsNormPush>(24);
    check_push::<RmsNormFusePush>(36);
    check_push::<ActMulPush>(28);
    check_push::<AttnPush>(56);
    check_push::<AttnQ8Push>(64);
    check_push::<AttnQ8NewPush>(80);
    check_push::<AttnQ8CombinePush>(44);
    check_push::<DeltaNetPush>(84);
    check_push::<ConvSiluPush>(24);
    check_push::<QkNormRopePush>(88);
    check_push::<QkNormRopeQ8Push>(96);
    check_push::<HcOpsPush>(36);
    check_push::<RmsNormBatchPush>(24);
    check_push::<Qwen4ConvSiluPush>(36);
    check_push::<HcOpsBatchPush>(48);
    check_push::<MoeGatherQ8Push>(28);
    check_push::<MoeTopkPush>(32);
    check_push::<MoeGroupPush>(24);
    check_push::<MoeGluPush>(72);
    check_push::<MoeDownPush>(64);
    check_push::<MoeReducePush>(24);
    check_push::<ShortConvPush>(36);
    check_push::<HeadGatePush>(16);
    check_push::<AuxTapPush>(20);
    check_push::<DSparkAttnPush>(60);
    check_push::<DSparkMarkovS1Push>(72);
    check_push::<DSparkMarkovS2Push>(16);
    check_push::<VerifyGemmPush>(44);
    check_push::<VerifyGemmGluPush>(44);
    check_push::<Q3VerifyGemmPush>(48);
    check_push::<Q3VerifyGemmGluPush>(52);
    check_push::<VerifyDp4aPush>(48);
    check_push::<VerifyDp4aGluPush>(48);
    check_push::<Q3VerifyDp4aPush>(52);
    check_push::<Q3VerifyDp4aGluPush>(56);
    check_push::<ConvSiluVerifyPush>(28);
    check_push::<DeltaNetVerifyPush>(88);
    check_push::<SoftcapPush>(20);
    check_push::<ArgmaxS1Push>(24);
    check_push::<ArgmaxS2Push>(8);
    check_push::<MtpEmbedFetchPush>(44);
    check_push::<MtpQ8GemvPush>(24);
    check_push::<MtpQ8GemmPush>(32);
    check_push::<MtpExtraHeadPush>(44);
    check_push::<MtpShortlistS1Push>(32);
    check_push::<MtpShortlistS2Push>(32);
    check_push::<MtpQ8GemvGluPush>(32);
    check_push::<MtpTopkPush>(16);
    check_push::<MtpCandHeadPush>(40);
    check_push::<MtpArgmaxProbPush>(28);
    check_push::<Dory2GdpPush>(60);
    check_push::<Dory2NormCondPush>(56);
    check_push::<Dory2ElemPush>(40);
    check_push::<Dory2Bf16GemmPush>(28);
    check_push::<Dory2Q4AdapterUpPush>(40);
};

#[derive(Clone, Copy, Default)]
pub struct Q8MatLoc {
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub rows: u32,
    pub cols: u32,
}

#[derive(Clone, Copy, Default)]
pub struct Q4MatLoc {
    pub qs_word_off: u32,
    pub sc_word_off: u32,
    pub rows: u32,
    pub cols: u32,
}

pub struct SlabBuilder {
    pub data: Vec<u8>,
}

impl SlabBuilder {
    pub fn new() -> Self {
        Self { data: Vec::new() }
    }

    fn align_cursor(&mut self) {
        let aligned = align_up(self.data.len() as u64, DATA_ALIGN) as usize;
        self.data.resize(aligned, 0);
    }

    pub fn push_q4_matrix(&mut self, weights: &WeightSource, name: &str) -> Result<Q4MatLoc, String> {
        if weights.is_q2_g32(name) || weights.is_q2_g64(name) {
            return Err(format!("push_q4_matrix called on Q2 tensor '{name}'; use push_matrix_auto"));
        }
        self.align_cursor();
        let start = self.data.len();
        let sz = weights.q4_soa_size_bytes(name)?;
        self.data.resize(start + sz, 0);
        let (rows, cols) = weights.write_matrix_as_q4_soa(name, &mut self.data[start..start + sz])?;
        let sc_off = start + q4_g32_scales_offset(rows, cols);
        Ok(Q4MatLoc {
            qs_word_off: (start / 4) as u32,
            sc_word_off: (sc_off / 4) as u32,
            rows: rows as u32,
            cols: cols as u32,
        })
    }

    pub fn push_q4_matrix_rows(
        &mut self,
        weights: &WeightSource,
        name: &str,
        row_start: usize,
        row_count: usize,
        cols: usize,
    ) -> Result<Q4MatLoc, String> {
        if weights.is_q2_g32(name) || weights.is_q2_g64(name) {
            return Err(format!("push_q4_matrix_rows called on Q2 tensor '{name}'; use build_lm_head_chunks_auto"));
        }
        self.align_cursor();
        let start = self.data.len();
        let sz = aegon_core::quant::q4_g32_total_bytes(row_count, cols);
        self.data.resize(start + sz, 0);
        let (rows, cols) = weights.write_matrix_rows_as_q4_soa(
            name,
            row_start,
            row_count,
            &mut self.data[start..start + sz],
        )?;
        let sc_off = start + q4_g32_scales_offset(rows, cols);
        Ok(Q4MatLoc {
            qs_word_off: (start / 4) as u32,
            sc_word_off: (sc_off / 4) as u32,
            rows: rows as u32,
            cols: cols as u32,
        })
    }

    pub fn push_f32_vec(&mut self, weights: &WeightSource, name: &str) -> Result<u32, String> {
        self.align_cursor();
        let start = self.data.len();
        let v = weights.read_f32_vec(name)?;
        self.data.reserve(v.len() * 4);
        for &x in &v {
            self.data.extend_from_slice(&x.to_le_bytes());
        }
        Ok((start / 4) as u32)
    }

    pub fn push_f32_slice(&mut self, slice: &[f32]) -> u32 {
        self.align_cursor();
        let start = self.data.len();
        self.data.reserve(slice.len() * 4);
        for &x in slice {
            self.data.extend_from_slice(&x.to_le_bytes());
        }
        (start / 4) as u32
    }

    pub fn push_q4_soa_bytes(&mut self, raw: &[u8], rows: usize, cols: usize) -> Q4MatLoc {
        self.align_cursor();
        let start = self.data.len();
        self.data.extend_from_slice(raw);
        let sc_off = start + q4_g32_scales_offset(rows, cols);
        Q4MatLoc {
            qs_word_off: (start / 4) as u32,
            sc_word_off: (sc_off / 4) as u32,
            rows: rows as u32,
            cols: cols as u32,
        }
    }

    pub fn push_q8_soa_bytes(&mut self, raw: &[u8], rows: usize, cols: usize) -> Q8MatLoc {
        self.align_cursor();
        let start = self.data.len();
        self.data.extend_from_slice(raw);
        let sc_off = start + aegon_core::mtp_weights::q8_g32_scales_offset(rows, cols);
        Q8MatLoc {
            qs_word_off: (start / 4) as u32,
            sc_word_off: (sc_off / 4) as u32,
            rows: rows as u32,
            cols: cols as u32,
        }
    }

    pub fn push_u32_slice(&mut self, slice: &[u32]) -> u32 {
        self.align_cursor();
        let start = self.data.len();
        self.data.reserve(slice.len() * 4);
        for &x in slice {
            self.data.extend_from_slice(&x.to_le_bytes());
        }
        (start / 4) as u32
    }

    pub fn upload(mut self, vk: &VkContext) -> Result<VkBuf, String> {
        let aligned = align_up(self.data.len() as u64, 256) as usize;
        self.data.resize(aligned.max(256), 0);
        vk.upload_device_buffer(&self.data)
    }
}

impl Default for SlabBuilder {
    fn default() -> Self {
        Self::new()
    }
}

pub struct LmHeadChunk {
    pub slab: VkBuf,
    pub mat: Q4MatLoc,
    pub row_start: u32,
}

pub fn build_lm_head_chunks(
    vk: &VkContext,
    weights: &WeightSource,
    name: &str,
) -> Result<Vec<LmHeadChunk>, String> {
    const MAX_CHUNK_BYTES: usize = 112 * 1024 * 1024;
    let (total_rows, cols) = weights.matrix_shape(name)?;
    let bytes_per_row = (cols / 2) + (cols / 32) * 2;
    let max_rows = ((MAX_CHUNK_BYTES / bytes_per_row.max(1)) & !15usize).max(16);
    let mut chunks = Vec::new();
    let mut row_start = 0usize;
    while row_start < total_rows {
        let row_count = max_rows.min(total_rows - row_start);
        let mut sb = SlabBuilder::new();
        let mat = sb.push_q4_matrix_rows(weights, name, row_start, row_count, cols)?;
        let slab = sb.upload(vk)?;
        chunks.push(LmHeadChunk {
            slab,
            mat,
            row_start: row_start as u32,
        });
        row_start += row_count;
    }
    Ok(chunks)
}
