mod budget;
mod desc;
mod model;
mod session;

pub use aegon_core::dory2::Dory2KvMode;
pub use budget::{
    dory2_max_hexagon_ctx, dory2_max_hexagon_ctx_from_config, dory2_max_prefill_b,
    dory2_scratch_peak_bytes, planned_dory2_hexagon_bytes,
    planned_dory2_hexagon_bytes_from_config, planned_dory2_hexagon_bytes_with_format,
    validate_dory2_hexagon_config, validate_dory2_hexagon_weights,
};
pub use desc::{
    DORY2_HVX_PREFILL_B, DORY2_LAYER_ATTN, DORY2_LAYER_GDP, DORY2_LAYER_MLP, DORY2_MAX_DK,
    DORY2_MAX_PREFILL_B, DORY2_MAX_WRITES, DORY2_STEP_FLAG_ALL_NORM_OUT,
    DORY2_STEP_FLAG_COMPUTE_HEAD, DORY2_STEP_FLAG_KV_Q8, DORY2_STEP_FLAG_LM_HEAD_STRIPED,
    DORY2_STEP_FLAG_STATE_PROJ_STRIPED, DORY2_SUBOP_STEP, DORY2_VL_FLAG_HAS_COND, DSP_METHOD_DORY2,
    Dory2HexLayerSlot, Dory2HexStateLayout, Dory2LayerDesc, Dory2StepDesc,
    transpose_gdp_s_dsp_to_host, transpose_gdp_s_host_to_dsp,
};
pub use model::{Dory2DspBackend, Dory2HexagonModel};
pub use session::{Dory2HexagonSession, Dory2HexagonSnapshot};
