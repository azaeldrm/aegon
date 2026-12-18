//! The batched recurrent kernels used for decode and draft checking must give the
//! same result as the prefill kernels, on every GPU (some drivers miscompile them).

use aegon_vulkan::ops::{ConvSiluPush, ConvSiluVerifyPush, DeltaNetPush, DeltaNetVerifyPush};
use aegon_vulkan::vk::{VkBuf, VkContext};

struct Rng(u64);
impl Rng {
    fn f32(&mut self, scale: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 2.0 * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(scale)).collect()
    }
}

fn buf(vk: &VkContext, data: &[f32]) -> VkBuf {
    let b = vk.alloc_buffer(data.len() * 4, true).expect("alloc");
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.mapped as *mut f32, data.len()) };
    b
}

fn read(b: &VkBuf, n: usize) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts(b.mapped as *const f32, n) }.to_vec()
}

/// Largest difference relative to the largest reference value.
fn rel_err(what: &str, reference: &[f32], got: &[f32]) -> f32 {
    let peak = reference.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let (mut worst, mut at) = (0.0f32, 0);
    for (i, (a, b)) in reference.iter().zip(got).enumerate() {
        let d = if b.is_finite() { (a - b).abs() } else { f32::INFINITY };
        if d > worst {
            (worst, at) = (d, i);
        }
    }
    println!("{what}: worst {:.3e} of peak at {at} ({} vs {})", worst / peak, reference[at], got[at]);
    worst / peak
}

const N_KH: usize = 16;
const N_VH: usize = 32;
const D: usize = 128;
const MAX_B: usize = 4;

#[test]
fn deltanet_decode_kernel_matches_prefill_kernel() {
    let vk = VkContext::new().expect("VkContext::new");
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (qk, v) = (N_KH * D, N_VH * D);
    let qkv = 2 * qk + v;
    let (z, alpha, beta) = (qkv * MAX_B, (qkv + v) * MAX_B, (qkv + v) * MAX_B + N_VH * MAX_B);
    let act = buf(&vk, &rng.vec(beta + N_VH * MAX_B, 1.0));
    let mut params: Vec<f32> = (0..N_VH).map(|_| -0.05 - rng.f32(0.04).abs()).collect();
    params.extend(rng.vec(N_VH, 1.0));
    params.extend((0..D).map(|_| 1.0 + rng.f32(0.2)));
    let params = buf(&vk, &params);
    let state0 = rng.vec(N_VH * D * D, 0.1);

    let mut bad = Vec::new();
    for b in 1..=MAX_B {
        let (s_ref, s_new) = (buf(&vk, &state0), buf(&vk, &state0));
        let zeros = vec![0.0f32; v * MAX_B];
        let (y_ref, y_new) = (buf(&vk, &zeros), buf(&vk, &zeros));
        let snap = buf(&vk, &state0);
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_deltanet,
            &[&act, &params, &s_ref, &y_ref],
            &DeltaNetPush {
                n_kh: N_KH as u32, n_vh: N_VH as u32, d_k: D as u32, d_v: D as u32,
                q_off: 0, k_off: qk as u32, v_off: 2 * qk as u32, z_off: z as u32,
                alpha_off: alpha as u32, beta_off: beta as u32,
                ssm_a_off: 0, dt_bias_off: N_VH as u32, ssm_norm_off: 2 * N_VH as u32,
                state_s_off: 0, y_off: 0, use_sigmoid_gate: 0, eps: 1e-6, batch: b as u32,
                qkv_stride: qkv as u32, z_stride: v as u32, ab_stride: N_VH as u32,
            },
            N_VH as u32, 1, 1,
        ).unwrap();
        vk.dispatch(
            &vk.p_deltanet_verify,
            &[&act, &params, &s_new, &y_new, &snap],
            &DeltaNetVerifyPush {
                n_kh: N_KH as u32, n_vh: N_VH as u32, d_k: D as u32, d_v: D as u32,
                q_off: 0, k_off: qk as u32, v_off: 2 * qk as u32, z_off: z as u32,
                alpha_off: alpha as u32, beta_off: beta as u32,
                ssm_a_off: 0, dt_bias_off: N_VH as u32, ssm_norm_off: 2 * N_VH as u32,
                state_s_off: 0, y_off: 0, use_sigmoid_gate: 0, eps: 1e-6, batch: b as u32,
                qkv_stride: qkv as u32, z_stride: v as u32, ab_stride: N_VH as u32,
                flags: (b > 1) as u32,
            },
            N_VH as u32, 1, 1,
        ).unwrap();
        vk.submit_and_wait().unwrap();
        for (what, a, g, n) in [("output", &y_ref, &y_new, v * b), ("state", &s_ref, &s_new, N_VH * D * D)] {
            let name = format!("deltanet B={b} {what}");
            if !(rel_err(&name, &read(a, n), &read(g, n)) < 1e-4) {
                bad.push(name);
            }
        }
        for x in [s_ref, s_new, y_ref, y_new, snap] {
            vk.free_buffer(x);
        }
    }
    vk.free_buffer(act);
    vk.free_buffer(params);
    assert!(bad.is_empty(), "differs from the prefill kernel: {bad:?}");
}

#[test]
fn conv_silu_decode_kernel_matches_prefill_kernel() {
    let vk = VkContext::new().expect("VkContext::new");
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let dim = 2 * N_KH * D + N_VH * D;
    let input = buf(&vk, &rng.vec(dim * MAX_B, 2.0));
    let weights = buf(&vk, &rng.vec(dim * 4, 1.0));
    let hist0 = rng.vec(dim * 3, 2.0);
    let mut bad = Vec::new();
    for b in 1..=MAX_B {
        let (h_ref, h_new, snap) = (buf(&vk, &hist0), buf(&vk, &hist0), buf(&vk, &hist0));
        let zeros = vec![0.0f32; dim * MAX_B];
        let (y_ref, y_new) = (buf(&vk, &zeros), buf(&vk, &zeros));
        let groups = dim.div_ceil(64) as u32;
        vk.begin_batch().unwrap();
        vk.dispatch(
            &vk.p_conv_silu,
            &[&input, &weights, &h_ref, &y_ref],
            &ConvSiluPush { qkv_dim: dim as u32, in_off: 0, w_off: 0, hist_off: 0, out_off: 0, batch: b as u32 },
            groups, 1, 1,
        ).unwrap();
        vk.dispatch(
            &vk.p_conv_silu_verify,
            &[&input, &weights, &h_new, &y_new, &snap],
            &ConvSiluVerifyPush {
                qkv_dim: dim as u32, in_off: 0, w_off: 0, hist_off: 0, out_off: 0,
                batch: b as u32, save_snap: (b > 1) as u32,
            },
            groups, 1, 1,
        ).unwrap();
        vk.submit_and_wait().unwrap();
        for (what, a, g, n) in [("output", &y_ref, &y_new, dim * b), ("history", &h_ref, &h_new, dim * 3)] {
            let name = format!("conv B={b} {what}");
            if !(rel_err(&name, &read(a, n), &read(g, n)) < 1e-4) {
                bad.push(name);
            }
        }
        for x in [h_ref, h_new, snap, y_ref, y_new] {
            vk.free_buffer(x);
        }
    }
    vk.free_buffer(input);
    vk.free_buffer(weights);
    assert!(bad.is_empty(), "differs from the prefill kernel: {bad:?}");
}
