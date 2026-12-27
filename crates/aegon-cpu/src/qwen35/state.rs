use super::*;

pub(super) struct DeltaNetState {
    pub(super) conv_hist: Vec<f32>,
    pub(super) s_mat: Vec<f32>,
}

pub(super) struct FullKvCache {
    pub(super) kv_dim: usize,
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
}

pub(super) struct ShortConvState {
    pub(super) hist: Vec<f32>,
}

pub(super) enum LayerState {
    DeltaNet(DeltaNetState),
    FullAttn(FullKvCache),
    ShortConv(ShortConvState),
}

pub(super) const QWEN35_CPU_VERIFY_MAX_B: usize = 8;
pub(super) const QWEN35_AUX_PREFILL_CHUNK: usize = 64;

const _: () = assert!(
    QWEN35_CPU_VERIFY_MAX_B == aegon_core::spec_policy::MAX_DRAFT_K + 1,
    "QWEN35_CPU_VERIFY_MAX_B must cover MAX_DRAFT_K + 1 verify rows"
);

pub(super) struct ShortConvVerifySnap {
    pub(super) hist_pre: Vec<f32>,
    pub(super) u_batch: Vec<f32>,
}

pub(super) struct DeltaNetVerifySnap {
    pub(super) conv_t0: Vec<f32>,
    pub(super) s_t0: Vec<f32>,
    pub(super) qkv_tail: Vec<f32>,
    pub(super) alpha_tail: Vec<f32>,
    pub(super) beta_tail: Vec<f32>,
}

pub(super) struct Qwen35VerifyScratch {
    pub(super) h: Vec<f32>,
    pub(super) norm: Vec<f32>,
    pub(super) qkv: Vec<f32>,
    pub(super) z: Vec<f32>,
    pub(super) alpha: Vec<f32>,
    pub(super) beta: Vec<f32>,
    pub(super) ssm_y: Vec<f32>,
    pub(super) q_gate: Vec<f32>,
    pub(super) q: Vec<f32>,
    pub(super) gate_attn: Vec<f32>,
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
    pub(super) attn_out: Vec<f32>,
    pub(super) o: Vec<f32>,
    pub(super) post_norm: Vec<f32>,
    pub(super) head_gate: Vec<f32>,
    pub(super) sc_bcx: Vec<f32>,
    pub(super) sc_y: Vec<f32>,
    pub(super) mlp_gate: Vec<f32>,
    pub(super) mlp_up: Vec<f32>,
    pub(super) mlp_down: Vec<f32>,
    pub(super) router_logits: Vec<f32>,
    pub(super) expert_outs: Vec<f32>,
    pub(super) moe_out: Vec<f32>,
    pub(super) selected: Vec<(usize, f32)>,
    pub(super) rot: Vec<f32>,
    pub(super) act_q: Vec<i8>,
    pub(super) act_sc: Vec<f32>,
    pub(super) act_sum: Vec<i32>,
    pub(super) logits: Vec<f32>,
    pub(super) dn_snaps: Vec<Option<DeltaNetVerifySnap>>,
    pub(super) sc_snaps: Vec<Option<ShortConvVerifySnap>>,
}

impl Qwen35VerifyScratch {
    pub(super) fn new(cfg: &Qwen35Config) -> Self {
        let bmax = QWEN35_CPU_VERIFY_MAX_B;
        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let moe_sh_inter = cfg.moe.as_ref().map_or(0, |m| m.shared_intermediate);
        let moe_exp_inter = cfg.moe.as_ref().map_or(0, |m| m.expert_intermediate);
        let moe_num_exp = cfg.moe.as_ref().map_or(0, |m| m.num_experts);
        let moe_top_k = cfg.moe.as_ref().map_or(0, |m| m.top_k);
        let max_inter = inter.max(moe_sh_inter);
        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let q_rows = cfg.attn_q_rows();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let max_act = hs.max(max_inter).max(moe_exp_inter).max(q_dim).max(cfg.ssm_inner_size);
        let hist_len = cfg.ssm_conv_kernel.saturating_sub(1);
        let s_len = cfg.ssm_num_v_heads * d_k * d_v;
        let sc_hist_len = cfg
            .conv_mix
            .as_ref()
            .map_or(0, |m| m.conv_kernel.saturating_sub(1));
        let has_sc = cfg
            .conv_mix
            .as_ref()
            .is_some_and(|m| m.layer_kinds.contains(&DenseLayerKind::ShortConv));
        let has_head_gate = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);

        let mut dn_snaps = Vec::with_capacity(cfg.num_hidden_layers);
        let mut sc_snaps = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            match cfg.layer_kind(l) {
                DenseLayerKind::DeltaNet => {
                    dn_snaps.push(Some(DeltaNetVerifySnap {
                        conv_t0: vec![0.0f32; hist_len * qkv_dim],
                        s_t0: vec![0.0f32; s_len],
                        qkv_tail: vec![0.0f32; (bmax - 1) * qkv_dim],
                        alpha_tail: vec![0.0f32; (bmax - 1) * cfg.ssm_num_v_heads],
                        beta_tail: vec![0.0f32; (bmax - 1) * cfg.ssm_num_v_heads],
                    }));
                    sc_snaps.push(None);
                }
                DenseLayerKind::ShortConv => {
                    dn_snaps.push(None);
                    sc_snaps.push(Some(ShortConvVerifySnap {
                        hist_pre: vec![0.0f32; sc_hist_len * hs],
                        u_batch: vec![0.0f32; bmax * hs],
                    }));
                }
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    dn_snaps.push(None);
                    sc_snaps.push(None);
                }
            }
        }

        Self {
            h: vec![0.0f32; bmax * hs],
            norm: vec![0.0f32; bmax * hs],
            qkv: vec![0.0f32; bmax * qkv_dim],
            z: vec![0.0f32; bmax * cfg.ssm_inner_size],
            alpha: vec![0.0f32; bmax * cfg.ssm_num_v_heads],
            beta: vec![0.0f32; bmax * cfg.ssm_num_v_heads],
            ssm_y: vec![0.0f32; bmax * cfg.ssm_inner_size],
            q_gate: vec![0.0f32; bmax * q_rows],
            q: vec![0.0f32; bmax * q_dim],
            gate_attn: vec![0.0f32; if cfg.gated_attention { bmax * q_dim } else { 0 }],
            k: vec![0.0f32; bmax * kv_dim],
            v: vec![0.0f32; bmax * kv_dim],
            attn_out: vec![0.0f32; bmax * q_dim],
            o: vec![0.0f32; bmax * hs],
            post_norm: vec![0.0f32; hs],
            head_gate: vec![0.0f32; if has_head_gate { cfg.num_attention_heads } else { 0 }],
            sc_bcx: vec![0.0f32; if has_sc { bmax * 3 * hs } else { 0 }],
            sc_y: vec![0.0f32; if has_sc { bmax * hs } else { 0 }],
            mlp_gate: vec![0.0f32; bmax * max_inter],
            mlp_up: vec![0.0f32; bmax * max_inter],
            mlp_down: vec![0.0f32; bmax * hs],
            router_logits: vec![0.0f32; moe_num_exp],
            expert_outs: vec![0.0f32; moe_top_k * hs],
            moe_out: vec![0.0f32; bmax * hs],
            selected: Vec::with_capacity(moe_top_k),
            rot: vec![0.0f32; bmax * max_act],
            act_q: vec![0i8; bmax * max_act],
            act_sc: vec![0.0f32; bmax * (max_act / 32)],
            act_sum: vec![0i32; bmax * (max_act / 32)],
            logits: vec![0.0f32; bmax * cfg.vocab_size],
            dn_snaps,
            sc_snaps,
        }
    }
}

pub(super) fn shortconv_step_cpu(
    hs: usize,
    kernel: usize,
    conv_w: &[f32],
    hist: &mut [f32],
    bcx: &[f32],
    y_out: &mut [f32],
    mut u_save: Option<&mut [f32]>,
) {
    let hist_len = kernel - 1;
    let b_sl = &bcx[0..hs];
    let c_sl = &bcx[hs..2 * hs];
    let x_sl = &bcx[2 * hs..3 * hs];

    for d in 0..hs {
        let u = b_sl[d] * x_sl[d];
        let w_row = &conv_w[d * kernel..(d + 1) * kernel];
        let mut acc = 0.0f32;
        for j in 0..hist_len {
            acc += w_row[j] * hist[j * hs + d];
        }
        acc += w_row[hist_len] * u;
        y_out[d] = c_sl[d] * acc;
        if let Some(us) = u_save.as_deref_mut() {
            us[d] = u;
        }
    }
    if hist_len > 1 {
        hist.copy_within(hs..hist_len * hs, 0);
    }
    if hist_len >= 1 {
        let last = &mut hist[(hist_len - 1) * hs..hist_len * hs];
        for d in 0..hs {
            last[d] = b_sl[d] * x_sl[d];
        }
    }
}

pub(super) fn deltanet_step_cpu(
    cfg: &Qwen35Config,
    dn: &mut DeltaNetState,
    ssm_conv1d: &[f32],
    ssm_a: &[f32],
    ssm_dt_bias: &[f32],
    ssm_norm: &[f32],
    qkv_in: &[f32],
    alpha_in: &[f32],
    beta_in: &[f32],
    z_in: Option<&[f32]>,
    conv_out: &mut [f32],
    out_ssm_y: Option<&mut [f32]>,
) {
    let qkv_dim = cfg.ssm_qkv_dim();
    let inner = cfg.ssm_inner_size;
    let k_sz = cfg.ssm_conv_kernel;
    let n_kh = cfg.ssm_num_k_heads;
    let n_vh = cfg.ssm_num_v_heads;
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    let eps = cfg.rms_norm_eps;
    let hist_len = k_sz - 1;

    for c in 0..qkv_dim {
        let w = &ssm_conv1d[c * k_sz..(c + 1) * k_sz];
        let mut sum = w[k_sz - 1] * qkv_in[c];
        for t in 0..hist_len {
            sum += w[t] * dn.conv_hist[t * qkv_dim + c];
        }
        conv_out[c] = silu(sum);
    }
    for t in 0..hist_len - 1 {
        let (dst_part, src_part) = dn.conv_hist.split_at_mut((t + 1) * qkv_dim);
        dst_part[t * qkv_dim..(t + 1) * qkv_dim].copy_from_slice(&src_part[..qkv_dim]);
    }
    dn.conv_hist[(hist_len - 1) * qkv_dim..hist_len * qkv_dim].copy_from_slice(qkv_in);

    let qk_dim = n_kh * d_k;
    let q_all = &conv_out[0..qk_dim];
    let k_all = &conv_out[qk_dim..2 * qk_dim];
    let v_all = &conv_out[2 * qk_dim..2 * qk_dim + inner];

    let q_scale = 1.0 / (d_k as f32).sqrt();
    let mut qn = vec![0.0f32; d_k];
    let mut kn = vec![0.0f32; d_k];
    let mut ret = vec![0.0f32; d_v];
    let mut out_h = vec![0.0f32; d_v];
    let mut norm_h = vec![0.0f32; d_v];

    let mut out_y = out_ssm_y;
    for h in 0..n_vh {
        let kh = h % n_kh;
        let q_src = &q_all[kh * d_k..(kh + 1) * d_k];
        let k_src = &k_all[kh * d_k..(kh + 1) * d_k];
        let v_src = &v_all[h * d_v..(h + 1) * d_v];

        let q_sq: f32 = q_src.iter().map(|&x| x * x).sum();
        let q_inv = q_scale / (q_sq + 1e-6).sqrt();
        for i in 0..d_k {
            qn[i] = q_src[i] * q_inv;
        }
        let k_sq: f32 = k_src.iter().map(|&x| x * x).sum();
        let k_inv = 1.0 / (k_sq + 1e-6).sqrt();
        for i in 0..d_k {
            kn[i] = k_src[i] * k_inv;
        }

        let g = ssm_a[h] * softplus(alpha_in[h] + ssm_dt_bias[h]);
        let decay = g.exp();
        let beta = sigmoid(beta_in[h]);

        let s_mat = &mut dn.s_mat[h * d_k * d_v..(h + 1) * d_k * d_v];
        ret.fill(0.0);
        for i in 0..d_k {
            let row = &mut s_mat[i * d_v..(i + 1) * d_v];
            let ki = kn[i];
            for j in 0..d_v {
                let sv = row[j] * decay;
                row[j] = sv;
                ret[j] += sv * ki;
            }
        }
        for j in 0..d_v {
            ret[j] = beta * (v_src[j] - ret[j]);
        }
        if let (Some(y_buf), Some(z_all)) = (out_y.as_deref_mut(), z_in) {
            out_h.fill(0.0);
            for i in 0..d_k {
                let row = &mut s_mat[i * d_v..(i + 1) * d_v];
                let ki = kn[i];
                let qi = qn[i];
                for j in 0..d_v {
                    let sv = row[j] + ki * ret[j];
                    row[j] = sv;
                    out_h[j] += sv * qi;
                }
            }
            rmsnorm(&out_h, ssm_norm, eps, &mut norm_h);
            let z_h = &z_all[h * d_v..(h + 1) * d_v];
            let y_dst = &mut y_buf[h * d_v..(h + 1) * d_v];
            for j in 0..d_v {
                y_dst[j] = norm_h[j] * silu(z_h[j]);
            }
        } else {
            for i in 0..d_k {
                let row = &mut s_mat[i * d_v..(i + 1) * d_v];
                let ki = kn[i];
                for j in 0..d_v {
                    row[j] += ki * ret[j];
                }
            }
        }
    }
}
