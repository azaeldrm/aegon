use aegon_core::dory2::{Dory2Config, Dory2LayerKind, Dory2Region};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{TensorView, WeightSource};

use crate::pool::CpuPool;

use super::{ActScratch, linear_view_pool, view_dims};

fn check_matrix(
    weights: &WeightSource,
    name: &str,
    exp_rows: usize,
    exp_cols: usize,
) -> Result<u32, String> {
    let view = weights.matrix(name)?;
    let (rows, cols) = view_dims(view);
    if rows != exp_rows || cols != exp_cols {
        return Err(format!(
            "dory2 tensor '{name}' shape [{rows}, {cols}] != expected [{exp_rows}, {exp_cols}]"
        ));
    }
    let had = weights.hadamard_log2(name);
    if matches!(view, TensorView::AegonFitq { .. }) && had != 0 {
        return Err(format!(
            "dory2 FITQ tensor '{name}' must have hadamard_log2 == 0, got {had}"
        ));
    }
    Ok(had)
}

fn read_f32_exact(weights: &WeightSource, name: &str, exp_len: usize) -> Result<Vec<f32>, String> {
    let v = weights.read_f32_vec(name)?;
    if v.len() != exp_len {
        return Err(format!(
            "dory2 tensor '{name}' len {} != expected {exp_len}",
            v.len()
        ));
    }
    Ok(v)
}

pub(crate) struct LoopCondWeights {
    pub down_name: String,
    pub down_had: u32,
    pub up_name: String,
    pub up_had: u32,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub gate: Vec<f32>,
    pub adapter_gate: Vec<f32>,
}

pub(crate) enum LayerMixer {
    Gdp {
        in_name: String,
        in_had: u32,
        out_name: String,
        out_had: u32,
        conv_w: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        norm_w: Vec<f32>,
    },
    Attention {
        q_name: String,
        q_had: u32,
        k_name: String,
        k_had: u32,
        v_name: String,
        v_had: u32,
        o_name: String,
        o_had: u32,
    },
    Mlp {
        up_name: String,
        up_had: u32,
        down_name: String,
        down_had: u32,
    },
}

pub(crate) struct Dory2LayerWeights {
    pub norm: Vec<f32>,
    pub cond: Option<LoopCondWeights>,
    pub mixer: LayerMixer,
}

pub struct Dory2CpuModel {
    pub weights: WeightSource,
    pub cfg: Dory2Config,
    pub tokenizer: AegonTokenizer,
    pub(crate) output_norm: Vec<f32>,
    pub(crate) output_had: u32,
    pub(crate) entry_norm: Vec<f32>,
    pub(crate) base_alpha: Vec<f32>,
    pub(crate) entry_gamma: Vec<f32>,
    pub(crate) entry_beta: Vec<f32>,
    pub(crate) input_mix: Vec<f32>,
    pub(crate) exit_gate: Vec<f32>,
    pub(crate) state_proj_had: u32,
    pub(crate) state_proj_bias: Vec<f32>,
    pub(crate) layers: Vec<Dory2LayerWeights>,
}

impl Dory2CpuModel {
    pub fn load(weights: WeightSource) -> Result<Self, String> {
        let cfg = weights.load_dory2_config()?;
        cfg.validate()?;
        let tokenizer = weights.load_tokenizer()?;

        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let vd = cfg.gdp_value_total();
        let conv_ch = cfg.conv_channels();
        let gdp_in_rows = cfg.gdp_in_rows();
        let rank = cfg.adapter_rank;
        let cond_rows = cfg.cond_rows();

        check_matrix(&weights, "token_embd.weight", vocab, hs)?;
        let output_had = check_matrix(&weights, "output.weight", vocab, hs)?;
        let output_norm = read_f32_exact(&weights, "output_norm.weight", hs)?;

        let entry_norm = read_f32_exact(&weights, "loop.entry_norm.weight", hs)?;
        let base_alpha = read_f32_exact(&weights, "loop.base_alpha", hs)?;
        let entry_gamma = read_f32_exact(&weights, "loop.entry_gamma", cond_rows * hs)?;
        let entry_beta = read_f32_exact(&weights, "loop.entry_beta", cond_rows * hs)?;
        let input_mix = read_f32_exact(&weights, "loop.input_mix", cond_rows * hs)?;
        let exit_gate = read_f32_exact(&weights, "loop.exit_gate", cond_rows * hs)?;
        let state_proj_had = check_matrix(&weights, "loop.state_proj.weight", hs, hs)?;
        let state_proj_bias = read_f32_exact(&weights, "loop.state_proj.bias", hs)?;

        let mut layers = Vec::with_capacity(cfg.num_layers());
        for l in 0..cfg.num_layers() {
            let p = format!("blk.{l}");
            let norm = read_f32_exact(&weights, &format!("{p}.norm.weight"), hs)?;
            let cond = match cfg.region(l) {
                Dory2Region::Input => None,
                Dory2Region::Recurrent | Dory2Region::Output => {
                    let rows = if cfg.region(l) == Dory2Region::Recurrent {
                        cond_rows
                    } else {
                        cfg.max_loops
                    };
                    let down_name = format!("{p}.loop_down.weight");
                    let up_name = format!("{p}.loop_up.weight");
                    let down_had = check_matrix(&weights, &down_name, rank, hs)?;
                    let up_had = check_matrix(&weights, &up_name, hs, rank)?;
                    Some(LoopCondWeights {
                        down_name,
                        down_had,
                        up_name,
                        up_had,
                        gamma: read_f32_exact(&weights, &format!("{p}.loop_gamma"), rows * hs)?,
                        beta: read_f32_exact(&weights, &format!("{p}.loop_beta"), rows * hs)?,
                        gate: read_f32_exact(&weights, &format!("{p}.loop_gate"), rows * hs)?,
                        adapter_gate: read_f32_exact(
                            &weights,
                            &format!("{p}.loop_adapter_gate"),
                            rows * rank,
                        )?,
                    })
                }
            };
            let mixer = match cfg.layer_kinds[l] {
                Dory2LayerKind::Gdp => {
                    let in_name = format!("{p}.gdp_in.weight");
                    let out_name = format!("{p}.gdp_out.weight");
                    let in_had = check_matrix(&weights, &in_name, gdp_in_rows, hs)?;
                    let out_had = check_matrix(&weights, &out_name, hs, vd)?;
                    LayerMixer::Gdp {
                        in_name,
                        in_had,
                        out_name,
                        out_had,
                        conv_w: read_f32_exact(
                            &weights,
                            &format!("{p}.gdp_conv.weight"),
                            conv_ch * cfg.conv_kernel,
                        )?,
                        a_log: read_f32_exact(
                            &weights,
                            &format!("{p}.gdp_a_log"),
                            cfg.gdp_value_heads,
                        )?,
                        dt_bias: read_f32_exact(
                            &weights,
                            &format!("{p}.gdp_dt_bias"),
                            cfg.gdp_value_heads,
                        )?,
                        norm_w: read_f32_exact(&weights, &format!("{p}.gdp_norm.weight"), vd)?,
                    }
                }
                Dory2LayerKind::Attention => {
                    let q_name = format!("{p}.attn_q.weight");
                    let k_name = format!("{p}.attn_k.weight");
                    let v_name = format!("{p}.attn_v.weight");
                    let o_name = format!("{p}.attn_output.weight");
                    let q_had = check_matrix(&weights, &q_name, q_dim, hs)?;
                    let k_had = check_matrix(&weights, &k_name, kv_dim, hs)?;
                    let v_had = check_matrix(&weights, &v_name, kv_dim, hs)?;
                    let o_had = check_matrix(&weights, &o_name, hs, q_dim)?;
                    LayerMixer::Attention {
                        q_name,
                        q_had,
                        k_name,
                        k_had,
                        v_name,
                        v_had,
                        o_name,
                        o_had,
                    }
                }
                Dory2LayerKind::Mlp => {
                    let up_name = format!("{p}.ffn_up.weight");
                    let down_name = format!("{p}.ffn_down.weight");
                    let up_had = check_matrix(&weights, &up_name, inter, hs)?;
                    let down_had = check_matrix(&weights, &down_name, hs, inter)?;
                    LayerMixer::Mlp {
                        up_name,
                        up_had,
                        down_name,
                        down_had,
                    }
                }
            };
            layers.push(Dory2LayerWeights { norm, cond, mixer });
        }

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            output_norm,
            output_had,
            entry_norm,
            base_alpha,
            entry_gamma,
            entry_beta,
            input_mix,
            exit_gate,
            state_proj_had,
            state_proj_bias,
            layers,
        })
    }

    pub fn embed_token(&self, token_id: u32, out: &mut [f32]) -> Result<(), String> {
        let hs = self.cfg.hidden_size;
        if out.len() != hs {
            return Err(format!(
                "dory2 embed_token: out len {} != hidden_size {hs}",
                out.len()
            ));
        }
        if (token_id as usize) >= self.cfg.vocab_size {
            return Err(format!(
                "dory2 embed_token: token_id {token_id} >= vocab_size {}",
                self.cfg.vocab_size
            ));
        }
        self.weights
            .lookup_row_f32("token_embd.weight", token_id as usize, out)
    }

    pub fn lm_head_logits(
        &self,
        pool: &CpuPool,
        hidden: &[f32],
        out_logits: &mut [f32],
    ) -> Result<(), String> {
        let hs = self.cfg.hidden_size;
        if hidden.len() != hs {
            return Err(format!(
                "dory2 lm_head_logits: hidden len {} != hidden_size {hs}",
                hidden.len()
            ));
        }
        if out_logits.len() != self.cfg.vocab_size {
            return Err(format!(
                "dory2 lm_head_logits: out len {} != vocab_size {}",
                out_logits.len(),
                self.cfg.vocab_size
            ));
        }
        let mut act = ActScratch::new(hs);
        let view = self.weights.matrix("output.weight")?;
        linear_view_pool(pool, view, self.output_had, hidden, &mut act, out_logits);
        Ok(())
    }
}
