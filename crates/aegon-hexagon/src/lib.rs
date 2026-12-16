//! Zero-SDK Qualcomm Hexagon v75 CDSP backend (`dlopen("libcdsprpc.so")`).
//! Full persistent 4-HVX + 8 MB VTCM Gemma 4 DSP kernel wired in `gemma4_dsp`.

pub mod fastrpc;
pub mod gemma4_dsp;
pub mod qwen35_dsp;
pub mod qwen4_moe_dsp;

pub use gemma4_dsp::{Gemma4HexagonModel, Gemma4HexagonSession};
