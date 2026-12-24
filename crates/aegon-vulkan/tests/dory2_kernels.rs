use aegon_cpu::dory2::gdp_key_head_for_value_head;
use aegon_vulkan::ops::{
    Dory2Bf16GemmPush, Dory2ElemPush, Dory2GdpPush, Dory2NormCondPush, Qwen4ConvSiluPush,
    RmsNormBatchPush,
};
use aegon_vulkan::vk::{VkBuf, VkContext};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn f32(&mut self, scale: f32) -> f32 {
        (((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 2.0 * scale
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(scale)).collect()
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn alloc_f32(vk: &VkContext, data: &[f32]) -> VkBuf {
    let b = vk.alloc_buffer(data.len() * 4, true).expect("alloc");
    // SAFETY: b.mapped is coherent host-visible memory of data.len() * 4 bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), b.mapped as *mut f32, data.len());
    }
    b
}

fn alloc_u32(vk: &VkContext, data: &[u32]) -> VkBuf {
    let b = vk.alloc_buffer(data.len() * 4, true).expect("alloc");
    // SAFETY: b.mapped is coherent host-visible memory of data.len() * 4 bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), b.mapped as *mut u32, data.len());
    }
    b
}

fn read_f32(b: &VkBuf, n: usize) -> Vec<f32> {
    // SAFETY: b.mapped is coherent host-visible memory of at least n f32s.
    unsafe { std::slice::from_raw_parts(b.mapped as *const f32, n) }.to_vec()
}

fn max_rel_err(reference: &[f32], got: &[f32]) -> (f32, f32) {
    assert_eq!(reference.len(), got.len());
    let mut max_abs = 0.0f32;
    let mut peak = 0.0f32;
    for (&a, &b) in reference.iter().zip(got.iter()) {
        assert!(b.is_finite(), "non-finite GPU value {b}");
        max_abs = max_abs.max((a - b).abs());
        peak = peak.max(a.abs());
    }
    (max_abs, max_abs / peak.max(1e-6))
}

#[allow(clippy::too_many_arguments)]
fn cpu_gdp_full<F>(
    gdp_in: &[f32],
    conv_w: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
    conv_hist: &mut [f32],
    s_mat: &mut [f32],
    hv: usize,
    dv: usize,
    hk: usize,
    dk: usize,
    writes: usize,
    batch: usize,
    eps: f32,
    key_head_fn: F,
) -> Vec<f32>
where
    F: Fn(usize) -> usize,
{
    let vd = hv * dv;
    let kd = hk * dk;
    let v_len = writes * vd;
    let k_len = writes * kd;
    let conv_ch = v_len + k_len + kd;
    let in_stride = conv_ch + vd + writes * hv + hv;
    let mut out = vec![0.0f32; batch * vd];
    let mut conv_out = vec![0.0f32; conv_ch];
    let mut gdp_y = vec![0.0f32; vd];

    for t in 0..batch {
        let row = &gdp_in[t * in_stride..(t + 1) * in_stride];
        let mix = &row[..conv_ch];
        let z_in = &row[conv_ch..conv_ch + vd];
        let b_in = &row[conv_ch + vd..conv_ch + vd + writes * hv];
        let a_in = &row[conv_ch + vd + writes * hv..in_stride];

        for c in 0..conv_ch {
            let w = &conv_w[c * 4..(c + 1) * 4];
            let acc = conv_hist[c] * w[0]
                + conv_hist[conv_ch + c] * w[1]
                + conv_hist[2 * conv_ch + c] * w[2]
                + mix[c] * w[3];
            conv_out[c] = silu(acc);
        }
        conv_hist.copy_within(conv_ch..3 * conv_ch, 0);
        conv_hist[2 * conv_ch..3 * conv_ch].copy_from_slice(mix);

        let (v_slice, rest) = conv_out.split_at_mut(v_len);
        let (k_slice, q_slice) = rest.split_at_mut(k_len);

        for s in 0..writes {
            for kh in 0..hk {
                let ks = &mut k_slice[s * kd + kh * dk..s * kd + (kh + 1) * dk];
                let ss: f32 = ks.iter().map(|&x| x * x).sum();
                let inv = 1.0 / (ss + 1e-6).sqrt();
                for x in ks.iter_mut() {
                    *x *= inv;
                }
            }
        }
        let q_scale = 1.0 / (dk as f32).sqrt();
        for kh in 0..hk {
            let qh = &mut q_slice[kh * dk..(kh + 1) * dk];
            let ss: f32 = qh.iter().map(|&x| x * x).sum();
            let inv = (1.0 / (ss + 1e-6).sqrt()) * q_scale;
            for x in qh.iter_mut() {
                *x *= inv;
            }
        }

        for h in 0..hv {
            let kh = key_head_fn(h);
            let s_head = &mut s_mat[h * dv * dk..(h + 1) * dv * dk];
            let decay = (-(a_log[h].exp()) * softplus(a_in[h] + dt_bias[h])).exp();
            for sv in s_head.iter_mut() {
                *sv *= decay;
            }
            for s in 0..writes {
                let ks = &k_slice[s * kd + kh * dk..s * kd + (kh + 1) * dk];
                let vs = &v_slice[s * vd + h * dv..s * vd + (h + 1) * dv];
                let beta = sigmoid(b_in[s * hv + h]);
                for r in 0..dv {
                    let s_row = &mut s_head[r * dk..(r + 1) * dk];
                    let mut pred = 0.0f32;
                    for c in 0..dk {
                        pred += s_row[c] * ks[c];
                    }
                    let d = (vs[r] - pred) * beta;
                    for c in 0..dk {
                        s_row[c] += d * ks[c];
                    }
                }
            }
            let qh = &q_slice[kh * dk..(kh + 1) * dk];
            for r in 0..dv {
                let s_row = &s_head[r * dk..(r + 1) * dk];
                let mut acc = 0.0f32;
                for c in 0..dk {
                    acc += s_row[c] * qh[c];
                }
                gdp_y[h * dv + r] = acc * silu(z_in[h * dv + r]);
            }
        }

        let grp_len = vd / hk;
        let out_t = &mut out[t * vd..(t + 1) * vd];
        for g in 0..hk {
            let src = &gdp_y[g * grp_len..(g + 1) * grp_len];
            let ss: f32 = src.iter().map(|&x| x * x).sum();
            let inv = 1.0 / (ss / (grp_len as f32) + eps).sqrt();
            for i in 0..grp_len {
                out_t[g * grp_len + i] = src[i] * inv * norm_w[g * grp_len + i];
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_gpu_gdp_chunks(
    vk: &VkContext,
    gdp_in: &[f32],
    conv_w: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
    init_conv_hist: &[f32],
    init_s_mat: &[f32],
    hv: usize,
    dv: usize,
    hk: usize,
    dk: usize,
    writes: usize,
    splits: &[usize],
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let total_b: usize = splits.iter().sum();
    let vd = hv * dv;
    let kd = hk * dk;
    let conv_ch = writes * (vd + kd) + kd;
    let in_stride = conv_ch + vd + writes * hv + hv;
    let grp_len = vd / hk;

    let mut params = Vec::new();
    let conv_w_off = 0u32;
    params.extend_from_slice(conv_w);
    let a_log_off = params.len() as u32;
    params.extend_from_slice(a_log);
    let dt_bias_off = params.len() as u32;
    params.extend_from_slice(dt_bias);
    let norm_w_off = params.len() as u32;
    params.extend_from_slice(norm_w);

    let mut state_init = Vec::with_capacity(init_conv_hist.len() + init_s_mat.len());
    let hist_off = 0u32;
    state_init.extend_from_slice(init_conv_hist);
    let s_off = state_init.len() as u32;
    state_init.extend_from_slice(init_s_mat);

    let max_b = *splits.iter().max().unwrap_or(&1);
    let in_off = 0u32;
    let conv_off = (max_b * in_stride) as u32;
    let gdp_out_off = conv_off + (max_b * conv_ch) as u32;
    let norm_out_off = gdp_out_off + (max_b * vd) as u32;
    let act_len = norm_out_off as usize + max_b * vd;

    let act_buf = alloc_f32(vk, &vec![0.0f32; act_len]);
    let param_buf = alloc_f32(vk, &params);
    let state_buf = alloc_f32(vk, &state_init);

    let mut all_out = vec![0.0f32; total_b * vd];
    let mut tok_off = 0usize;
    for &b in splits {
        // SAFETY: act_buf.mapped is host-visible coherent memory with space for b * in_stride f32s.
        unsafe {
            std::ptr::copy_nonoverlapping(
                gdp_in[tok_off * in_stride..].as_ptr(),
                act_buf.mapped as *mut f32,
                b * in_stride,
            );
        }
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_qwen4_conv_silu,
            &[&act_buf, &param_buf, &state_buf, &act_buf],
            &Qwen4ConvSiluPush {
                qkv_dim: conv_ch as u32,
                z_dim: 0,
                in_stride: in_stride as u32,
                in_off,
                w_off: conv_w_off,
                hist_off,
                out_off: conv_off,
                z_out_off: 0,
                batch: b as u32,
            },
            (conv_ch as u32).div_ceil(64),
            1,
            1,
        )
        .unwrap();
        vk.barrier();
        let kq_prenormed = if b > 1 {
            let v_len = (writes * vd) as u32;
            vk.dispatch(
                &vk.p_dory2_norm_cond,
                &[&act_buf, &param_buf, &param_buf],
                &Dory2NormCondPush {
                    mode: 3,
                    hs: dk as u32,
                    in0_off: conv_off,
                    in1_off: conv_ch as u32,
                    out0_off: v_len,
                    out1_off: hk as u32,
                    w_off: 0,
                    gamma_off: 0,
                    beta_off: 0,
                    mix_off: 0,
                    prev_y_off: u32::MAX,
                    prev_gate_off: u32::MAX,
                    extra: writes as u32,
                    eps: 1e-6,
                },
                hk as u32,
                b as u32,
                1,
            )
            .unwrap();
            vk.barrier();
            1u32
        } else {
            0u32
        };
        vk.dispatch(
            &vk.p_dory2_gdp,
            &[&act_buf, &act_buf, &param_buf, &state_buf, &act_buf],
            &Dory2GdpPush {
                n_vh: hv as u32,
                d_v: dv as u32,
                n_kh: hk as u32,
                d_k: dk as u32,
                writes: writes as u32,
                batch: b as u32,
                conv_off,
                conv_stride: conv_ch as u32,
                in_off,
                in_stride: in_stride as u32,
                a_log_off,
                dt_bias_off,
                state_s_off: s_off,
                y_off: gdp_out_off,
                kq_prenormed,
            },
            (hv * dv.div_ceil(8)) as u32,
            1,
            1,
        )
        .unwrap();
        vk.barrier();
        vk.dispatch(
            &vk.p_rmsnorm_batch,
            &[&act_buf, &param_buf, &act_buf],
            &RmsNormBatchPush {
                group_size: grp_len as u32,
                tok_stride: vd as u32,
                x_off: gdp_out_off,
                w_off: norm_w_off,
                y_off: norm_out_off,
                eps,
            },
            hk as u32,
            b as u32,
            1,
        )
        .unwrap();
        vk.submit_and_wait().unwrap();

        let full_act = read_f32(&act_buf, act_len);
        all_out[tok_off * vd..(tok_off + b) * vd]
            .copy_from_slice(&full_act[norm_out_off as usize..norm_out_off as usize + b * vd]);
        tok_off += b;
    }

    let final_state = read_f32(&state_buf, state_init.len());
    let final_conv = final_state[..init_conv_hist.len()].to_vec();
    let final_s = final_state[init_conv_hist.len()..].to_vec();

    vk.free_buffer(act_buf);
    vk.free_buffer(param_buf);
    vk.free_buffer(state_buf);

    (all_out, final_conv, final_s)
}

#[test]
fn dory2_gdp_kernel_matches_cpu_batches_and_splits() {
    let vk = VkContext::new().expect("VkContext::new");
    let mut rng = Rng(0x243F_6A88_85A3_08D3);
    let (hv, dv, hk, dk, writes) = (96usize, 32usize, 8usize, 64usize, 3usize);
    let vd = hv * dv;
    let kd = hk * dk;
    let conv_ch = writes * (vd + kd) + kd;
    let in_stride = conv_ch + vd + writes * hv + hv;
    let eps = 1e-5f32;

    let conv_w = rng.vec(conv_ch * 4, 0.35);
    let a_log: Vec<f32> = (0..hv).map(|_| -0.5 + rng.f32(0.5)).collect();
    let dt_bias = rng.vec(hv, 0.3);
    let norm_w: Vec<f32> = (0..vd).map(|_| 1.0 + rng.f32(0.2)).collect();
    let init_conv = rng.vec(3 * conv_ch, 0.5);
    let init_s = rng.vec(hv * dv * dk, 0.08);
    let gdp_in_32 = rng.vec(32 * in_stride, 0.7);

    for batch in [1usize, 7, 32] {
        let mut cpu_conv = init_conv.clone();
        let mut cpu_s = init_s.clone();
        let cpu_out = cpu_gdp_full(
            &gdp_in_32[..batch * in_stride],
            &conv_w,
            &a_log,
            &dt_bias,
            &norm_w,
            &mut cpu_conv,
            &mut cpu_s,
            hv,
            dv,
            hk,
            dk,
            writes,
            batch,
            eps,
            |h| gdp_key_head_for_value_head(h, hv, hk),
        );
        let (gpu_out, gpu_conv, gpu_s) = run_gpu_gdp_chunks(
            &vk,
            &gdp_in_32[..batch * in_stride],
            &conv_w,
            &a_log,
            &dt_bias,
            &norm_w,
            &init_conv,
            &init_s,
            hv,
            dv,
            hk,
            dk,
            writes,
            &[batch],
            eps,
        );
        let (o_abs, o_rel) = max_rel_err(&cpu_out, &gpu_out);
        let (c_abs, c_rel) = max_rel_err(&cpu_conv, &gpu_conv);
        let (s_abs, s_rel) = max_rel_err(&cpu_s, &gpu_s);
        assert!(
            o_rel < 2e-4 && c_rel < 1e-5 && s_rel < 2e-4,
            "GDP B={batch} mismatch: out=({o_abs:.3e},{o_rel:.3e}) conv=({c_abs:.3e},{c_rel:.3e}) s=({s_abs:.3e},{s_rel:.3e})"
        );
    }

    let (full_out, full_conv, full_s) = run_gpu_gdp_chunks(
        &vk,
        &gdp_in_32,
        &conv_w,
        &a_log,
        &dt_bias,
        &norm_w,
        &init_conv,
        &init_s,
        hv,
        dv,
        hk,
        dk,
        writes,
        &[32],
        eps,
    );
    let ones = [1usize; 32];
    for splits in [&ones[..], &[7, 13, 12][..], &[16, 16][..]] {
        let (sp_out, sp_conv, sp_s) = run_gpu_gdp_chunks(
            &vk,
            &gdp_in_32,
            &conv_w,
            &a_log,
            &dt_bias,
            &norm_w,
            &init_conv,
            &init_s,
            hv,
            dv,
            hk,
            dk,
            writes,
            splits,
            eps,
        );
        let (o_abs, o_rel) = max_rel_err(&full_out, &sp_out);
        let (c_abs, c_rel) = max_rel_err(&full_conv, &sp_conv);
        let (s_abs, s_rel) = max_rel_err(&full_s, &sp_s);
        assert!(
            o_rel < 1e-5 && c_abs < 1e-6 && s_rel < 1e-5,
            "GDP split {splits:?} invariance failed: out=({o_abs:.3e},{o_rel:.3e}) conv=({c_abs:.3e},{c_rel:.3e}) s=({s_abs:.3e},{s_rel:.3e})"
        );
    }
}

#[test]
fn dory2_gdp_kernel_uses_block_head_mapping_not_modulo() {
    let vk = VkContext::new().expect("VkContext::new");
    let mut rng = Rng(0x1319_8A2E_0370_7344);
    let (hv, dv, hk, dk, writes, batch) = (8usize, 32usize, 2usize, 64usize, 3usize, 5usize);
    let vd = hv * dv;
    let kd = hk * dk;
    let v_len = writes * vd;
    let k_len = writes * kd;
    let conv_ch = v_len + k_len + kd;
    let in_stride = conv_ch + vd + writes * hv + hv;
    let eps = 1e-5f32;

    let mut conv_w = vec![0.0f32; conv_ch * 4];
    for c in 0..conv_ch {
        conv_w[c * 4 + 3] = 1.0;
    }
    let a_log = vec![-1.0f32; hv];
    let dt_bias = vec![0.0f32; hv];
    let norm_w = vec![1.0f32; vd];
    let init_conv = vec![0.0f32; 3 * conv_ch];
    let init_s = vec![0.0f32; hv * dv * dk];

    let mut gdp_in = vec![0.0f32; batch * in_stride];
    for t in 0..batch {
        let row = &mut gdp_in[t * in_stride..(t + 1) * in_stride];
        for i in 0..v_len {
            row[i] = rng.f32(1.0);
        }
        for s in 0..writes {
            for c in 0..dk {
                row[v_len + s * kd + c] = rng.f32(1.0);
                row[v_len + s * kd + dk + c] = rng.f32(1.0);
            }
        }
        for c in 0..dk {
            row[v_len + k_len + c] = if c < 32 { 1.5 } else { -0.5 };
            row[v_len + k_len + dk + c] = if c >= 32 { -1.2 } else { 0.8 };
        }
        for i in 0..vd {
            row[conv_ch + i] = 1.0 + rng.f32(0.3);
        }
        for i in 0..writes * hv {
            row[conv_ch + vd + i] = 0.8;
        }
        for i in 0..hv {
            row[conv_ch + vd + writes * hv + i] = -0.5;
        }
    }

    let mut s_block = init_s.clone();
    let mut c_block = init_conv.clone();
    let cpu_block = cpu_gdp_full(
        &gdp_in,
        &conv_w,
        &a_log,
        &dt_bias,
        &norm_w,
        &mut c_block,
        &mut s_block,
        hv,
        dv,
        hk,
        dk,
        writes,
        batch,
        eps,
        |h| gdp_key_head_for_value_head(h, hv, hk),
    );

    let mut s_mod = init_s.clone();
    let mut c_mod = init_conv.clone();
    let cpu_mod = cpu_gdp_full(
        &gdp_in,
        &conv_w,
        &a_log,
        &dt_bias,
        &norm_w,
        &mut c_mod,
        &mut s_mod,
        hv,
        dv,
        hk,
        dk,
        writes,
        batch,
        eps,
        |h| h % hk,
    );

    let (gpu_out, _, gpu_s) = run_gpu_gdp_chunks(
        &vk,
        &gdp_in,
        &conv_w,
        &a_log,
        &dt_bias,
        &norm_w,
        &init_conv,
        &init_s,
        hv,
        dv,
        hk,
        dk,
        writes,
        &[batch],
        eps,
    );

    let (_, rel_block) = max_rel_err(&cpu_block, &gpu_out);
    let (_, rel_s_block) = max_rel_err(&s_block, &gpu_s);
    let (abs_mod, rel_mod) = max_rel_err(&cpu_mod, &gpu_out);
    assert!(
        rel_block < 1e-4 && rel_s_block < 1e-4,
        "GPU GDP did not match block mapping: out_rel={rel_block:.3e} s_rel={rel_s_block:.3e}"
    );
    assert!(
        abs_mod > 0.1 && rel_mod > 0.1,
        "test must reject h % key_heads mapping (abs={abs_mod:.3e} rel={rel_mod:.3e})"
    );
}

#[test]
fn dory2_norm_cond_elem_and_bf16_gemm_match_cpu() {
    let vk = VkContext::new().expect("VkContext::new");
    let mut rng = Rng(0xA409_3822_299F_31D0);
    let hs = 384usize;
    let batch = 7usize;
    let eps = 1e-5f32;

    let state = rng.vec(batch * hs, 1.0);
    let h_in = rng.vec(batch * hs, 1.0);
    let w = (0..hs).map(|_| 1.0 + rng.f32(0.1)).collect::<Vec<_>>();
    let gamma = rng.vec(hs, 0.2);
    let beta = rng.vec(hs, 0.2);
    let mix = rng.vec(hs, 0.2);
    let bias = rng.vec(hs, 0.2);
    let base_alpha = (0..hs).map(|_| 0.3 + rng.f32(0.2).abs()).collect::<Vec<_>>();
    let exit_gate = rng.vec(hs, 0.2);
    let sp = rng.vec(batch * hs, 1.0);

    let mut params = Vec::new();
    let w_off = 0u32;
    params.extend_from_slice(&w);
    let g_off = params.len() as u32;
    params.extend_from_slice(&gamma);
    let b_off = params.len() as u32;
    params.extend_from_slice(&beta);
    let m_off = params.len() as u32;
    params.extend_from_slice(&mix);
    let bias_off = params.len() as u32;
    params.extend_from_slice(&bias);
    let alpha_off = params.len() as u32;
    params.extend_from_slice(&base_alpha);
    let ex_off = params.len() as u32;
    params.extend_from_slice(&exit_gate);

    let mut act = vec![0.0f32; 4 * batch * hs];
    act[..batch * hs].copy_from_slice(&state);
    act[batch * hs..2 * batch * hs].copy_from_slice(&h_in);
    let li_off = (2 * batch * hs) as u32;
    let h_off = (3 * batch * hs) as u32;

    let act_buf = alloc_f32(&vk, &act);
    let param_buf = alloc_f32(&vk, &params);
    vk.begin_batch().unwrap();
    vk.dispatch(
        &vk.p_dory2_norm_cond,
        &[&act_buf, &param_buf, &param_buf],
        &Dory2NormCondPush {
            mode: 2,
            hs: hs as u32,
            in0_off: 0,
            in1_off: (batch * hs) as u32,
            out0_off: li_off,
            out1_off: h_off,
            w_off,
            gamma_off: g_off,
            beta_off: b_off,
            mix_off: m_off,
            prev_y_off: u32::MAX,
            prev_gate_off: u32::MAX,
            extra: 0,
            eps,
        },
        batch as u32,
        1,
        1,
    )
    .unwrap();
    vk.submit_and_wait().unwrap();
    let got_act = read_f32(&act_buf, act.len());
    let mut exp_h = vec![0.0f32; batch * hs];
    for t in 0..batch {
        let mut ss = 0.0f32;
        for j in 0..hs {
            let v = state[t * hs + j] + h_in[t * hs + j];
            ss += v * v;
        }
        let inv = 1.0 / (ss / hs as f32 + eps).sqrt();
        for j in 0..hs {
            let v = state[t * hs + j] + h_in[t * hs + j];
            exp_h[t * hs + j] = (v * inv * w[j]) * (1.0 + gamma[j]) + beta[j] + mix[j] * h_in[t * hs + j];
        }
    }
    let (_, rel_entry) = max_rel_err(&exp_h, &got_act[h_off as usize..]);
    assert!(rel_entry < 1e-5, "loop_entry mismatch rel={rel_entry:.3e}");

    // SAFETY: act_buf.mapped holds 4 * batch * hs writable f32s.
    unsafe {
        std::ptr::copy_nonoverlapping(
            sp.as_ptr(),
            (act_buf.mapped as *mut f32).add(li_off as usize),
            batch * hs,
        );
    }
    vk.begin_batch().unwrap();
    vk.dispatch(
        &vk.p_dory2_elem,
        &[&act_buf, &param_buf],
        &Dory2ElemPush {
            mode: 4,
            count: hs as u32,
            a_off: 0,
            b_off: h_off,
            c_off: li_off,
            d_off: 0,
            p0_off: bias_off,
            p1_off: alpha_off,
            p2_off: ex_off,
            scalar: 1.0,
        },
        (hs as u32).div_ceil(256),
        batch as u32,
        1,
    )
    .unwrap();
    vk.submit_and_wait().unwrap();
    let got_state = read_f32(&act_buf, batch * hs);
    let mut exp_state = state.clone();
    for t in 0..batch {
        for j in 0..hs {
            let bval = sigmoid(sp[t * hs + j] + bias[j]) * base_alpha[j];
            let new_val = exp_state[t * hs + j] + bval * (exp_h[t * hs + j] - exp_state[t * hs + j]);
            exp_state[t * hs + j] += (1.0 + exit_gate[j]) * (new_val - exp_state[t * hs + j]);
        }
    }
    let (_, rel_exit) = max_rel_err(&exp_state, &got_state);
    assert!(rel_exit < 1e-5, "loop_exit mismatch rel={rel_exit:.3e}");

    vk.free_buffer(act_buf);
    vk.free_buffer(param_buf);

    let (rows, cols) = (97usize, 256usize);
    let w_f32 = rng.vec(rows * cols, 0.5);
    let mut w_words = Vec::with_capacity(rows * cols / 2);
    let mut w_bf16 = Vec::with_capacity(rows * cols);
    for pair in w_f32.chunks_exact(2) {
        let h0 = f32_to_bf16_rne(pair[0]);
        let h1 = f32_to_bf16_rne(pair[1]);
        w_words.push((h0 as u32) | ((h1 as u32) << 16));
        w_bf16.push(bf16_to_f32(h0));
        w_bf16.push(bf16_to_f32(h1));
    }
    let w_buf = alloc_u32(&vk, &w_words);
    for b in [1usize, 7, 32] {
        let x = rng.vec(b * cols, 0.8);
        let x_buf = alloc_f32(&vk, &x);
        let y_buf = alloc_f32(&vk, &vec![0.0f32; b * rows]);
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_dory2_bf16_gemm,
            &[&w_buf, &x_buf, &y_buf],
            &Dory2Bf16GemmPush {
                rows: rows as u32,
                cols: cols as u32,
                w_word_off: 0,
                x_vec4_off: 0,
                y_f32_off: 0,
                batch: b as u32,
                y_row_stride: rows as u32,
            },
            (rows as u32).div_ceil(4),
            (b as u32).div_ceil(4),
            1,
        )
        .unwrap();
        vk.submit_and_wait().unwrap();
        let got_y = read_f32(&y_buf, b * rows);
        let mut exp_y = vec![0.0f32; b * rows];
        for t in 0..b {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += w_bf16[r * cols + c] * x[t * cols + c];
                }
                exp_y[t * rows + r] = acc;
            }
        }
        let (_, rel) = max_rel_err(&exp_y, &got_y);
        assert!(rel < 1e-5, "bf16_gemm B={b} mismatch rel={rel:.3e}");
        vk.free_buffer(x_buf);
        vk.free_buffer(y_buf);
    }
    vk.free_buffer(w_buf);
}
