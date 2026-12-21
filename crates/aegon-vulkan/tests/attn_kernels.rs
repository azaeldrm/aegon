use aegon_core::quant::{f16_to_f32, f32_to_f16};
use aegon_vulkan::ops::AttnQ8Push;
use aegon_vulkan::vk::{AttnQ8Config, VkContext};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

/// Exact Q8_G32 packing matching `vk_qknorm_rope_q8.comp` (packSnorm4x8 + f16 amax per 32 elems).
fn pack_q8_row(src: &[f32], dst_q8: &mut [u32], dst_sc: &mut [u32]) {
    let n = src.len();
    assert_eq!(n % 64, 0);
    let n_grp = n / 32;
    let mut scales = vec![0.0f32; n_grp];
    for g in 0..n_grp {
        let mut amax = 0.0f32;
        for i in 0..32 {
            amax = amax.max(src[g * 32 + i].abs());
        }
        scales[g] = amax;
    }
    for sw in 0..(n_grp / 2) {
        let h0 = f32_to_f16(scales[sw * 2]);
        let h1 = f32_to_f16(scales[sw * 2 + 1]);
        dst_sc[sw] = (h0 as u32) | ((h1 as u32) << 16);
    }
    for w in 0..(n / 4) {
        let amax = scales[w / 8];
        let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
        let mut word = 0u32;
        for b in 0..4 {
            let v = (src[w * 4 + b] * inv).clamp(-1.0, 1.0);
            let q = (v * 127.0).round().clamp(-127.0, 127.0) as i8;
            word |= ((q as u8) as u32) << (b * 8);
        }
        dst_q8[w] = word;
    }
}

/// Exact GLSL `unpackSnorm4x8` + `unpackHalf2x16` dequantization to f64.
fn dequant_q8_table(
    kv_u32: &[u32],
    q8_off: usize,
    sc_off: usize,
    kv_cap: usize,
    n_kv: usize,
    hd: usize,
) -> Vec<f64> {
    let kv_dim = n_kv * hd;
    let q8_stride = kv_dim / 4;
    let sc_stride = kv_dim / 64;
    let mut out = vec![0.0f64; kv_cap * kv_dim];
    for slot in 0..kv_cap {
        let q8_row = q8_off + slot * q8_stride;
        let sc_row = sc_off + slot * sc_stride;
        for w in 0..q8_stride {
            let grp = w / 8;
            let sw = grp / 2;
            let sh = grp & 1;
            let sc_word = kv_u32[sc_row + sw];
            let h = if sh == 0 {
                (sc_word & 0xFFFF) as u16
            } else {
                (sc_word >> 16) as u16
            };
            let sc = f16_to_f32(h) as f64;
            let qw = kv_u32[q8_row + w];
            let base = slot * kv_dim + w * 4;
            for b in 0..4 {
                let s = ((qw >> (b * 8)) & 0xFF) as u8 as i8;
                let snorm = ((s as f32) / 127.0).clamp(-1.0, 1.0) as f64;
                out[base + b] = snorm * sc;
            }
        }
    }
    out
}

fn cpu_attn_ref_f64(
    q: &[f32],
    k_deq: &[f64],
    v_deq: &[f64],
    gate: Option<&[f32]>,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    kv_cap: usize,
    is_sliding: u32,
    start_pos: u32,
    seq_len: u32,
    scale: f32,
    batch: usize,
) -> Vec<f32> {
    let g = n_heads / n_kv;
    let kv_dim = n_kv * hd;
    let q_tok = n_heads * hd;
    let win = if is_sliding == 1 { kv_cap as u32 } else { is_sliding };
    let mut out = vec![0.0f32; batch * q_tok];

    for tok in 0..batch {
        let p_cur = start_pos + seq_len - 1 + tok as u32;
        let cur_start = if win != 0 && (p_cur + 1) > win {
            (p_cur + 1) - win
        } else {
            start_pos
        };
        let cur_seq = ((p_cur + 1) - cur_start) as usize;
        let mut scores = vec![0.0f64; cur_seq];

        for head in 0..n_heads {
            let kvh = head / g;
            let q_base = tok * q_tok + head * hd;
            let mut m_max = f64::NEG_INFINITY;

            for t in 0..cur_seq {
                let abs_p = cur_start as usize + t;
                let slot = if is_sliding != 0 { abs_p % kv_cap } else { abs_p };
                let k_base = slot * kv_dim + kvh * hd;
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += (q[q_base + d] as f64) * k_deq[k_base + d];
                }
                let s = dot * (scale as f64);
                scores[t] = s;
                if s > m_max {
                    m_max = s;
                }
            }

            let mut l_sum = 0.0f64;
            for t in 0..cur_seq {
                let p = (scores[t] - m_max).exp();
                scores[t] = p;
                l_sum += p;
            }
            let inv_l = 1.0 / l_sum;

            let mut acc = vec![0.0f64; hd];
            for t in 0..cur_seq {
                let abs_p = cur_start as usize + t;
                let slot = if is_sliding != 0 { abs_p % kv_cap } else { abs_p };
                let v_base = slot * kv_dim + kvh * hd;
                let w = scores[t];
                for d in 0..hd {
                    acc[d] += w * v_deq[v_base + d];
                }
            }

            let out_base = tok * q_tok + head * hd;
            if let Some(gt) = gate {
                for d in 0..hd {
                    let gv = (gt[out_base + d] as f64).clamp(-20.0, 20.0);
                    let sig = 1.0 / (1.0 + (-gv).exp());
                    out[out_base + d] = (acc[d] * inv_l * sig) as f32;
                }
            } else {
                for d in 0..hd {
                    out[out_base + d] = (acc[d] * inv_l) as f32;
                }
            }
        }
    }
    out
}

fn rel_errors(got: &[f32], reference: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), reference.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut max_diff = 0.0f64;
    let mut max_ref = 0.0f64;
    for (&a, &b) in got.iter().zip(reference.iter()) {
        assert!(a.is_finite(), "non-finite GPU output: {a}");
        let d = (a as f64 - b as f64).abs();
        let r = (b as f64).abs();
        diff_sq += d * d;
        ref_sq += r * r;
        if d > max_diff {
            max_diff = d;
        }
        if r > max_ref {
            max_ref = r;
        }
    }
    let rel_l2 = diff_sq.sqrt() / ref_sq.sqrt().max(1e-12);
    let rel_max = max_diff / max_ref.max(1e-12);
    (rel_l2, rel_max)
}

fn build_kv_buffer(
    rng: &mut Rng,
    kv_cap: usize,
    n_kv: usize,
    hd: usize,
    peaked: bool,
    q_ref_dir: Option<&[f32]>,
) -> (Vec<u32>, u32, u32, u32, u32) {
    let kv_dim = n_kv * hd;
    let q8_stride = kv_dim / 4;
    let sc_stride = kv_dim / 64;
    let q8_words = kv_cap * q8_stride;
    let sc_words = kv_cap * sc_stride;
    let k_q8_off = 0u32;
    let k_sc_off = q8_words as u32;
    let v_q8_off = k_sc_off + sc_words as u32;
    let v_sc_off = v_q8_off + q8_words as u32;
    let total_words = (v_sc_off as usize) + sc_words;
    let mut kv_u32 = vec![0u32; total_words];

    let mut k_row = vec![0.0f32; kv_dim];
    let mut v_row = vec![0.0f32; kv_dim];
    let peak_slots = [0usize, 19, 63, 128, 311, 600, 1490, 4090];

    for slot in 0..kv_cap {
        let is_peak = peaked && peak_slots.contains(&slot);
        for h in 0..n_kv {
            let base = h * hd;
            if is_peak {
                if let Some(qdir) = q_ref_dir {
                    // Strongly align K with Q so scores span a large range (~40+) and one token dominates
                    for d in 0..hd {
                        k_row[base + d] = qdir[d] * 3.5 + rng.next_f32(0.05);
                        v_row[base + d] = rng.next_f32(2.0);
                    }
                } else {
                    for d in 0..hd {
                        k_row[base + d] = rng.next_f32(3.5);
                        v_row[base + d] = rng.next_f32(2.0);
                    }
                }
            } else {
                for d in 0..hd {
                    k_row[base + d] = rng.next_f32(0.45);
                    v_row[base + d] = rng.next_f32(1.0);
                }
            }
        }
        let (k_part, v_part) = kv_u32.split_at_mut(v_q8_off as usize);
        let (kq_all, ks_all) = k_part.split_at_mut(k_sc_off as usize);
        let (vq_all, vs_all) = v_part.split_at_mut(q8_words);
        let q8_pos = slot * q8_stride;
        let sc_pos = slot * sc_stride;
        pack_q8_row(
            &k_row,
            &mut kq_all[q8_pos..q8_pos + q8_stride],
            &mut ks_all[sc_pos..sc_pos + sc_stride],
        );
        pack_q8_row(
            &v_row,
            &mut vq_all[q8_pos..q8_pos + q8_stride],
            &mut vs_all[sc_pos..sc_pos + sc_stride],
        );
    }

    (kv_u32, k_q8_off, k_sc_off, v_q8_off, v_sc_off)
}

#[test]
fn attn_q8_accuracy_matrix() {
    let vk = VkContext::new().expect("VkContext::new");
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);

    let hds = [64usize, 128, 256, 512];
    let gs = [1usize, 2, 4, 5, 8];
    let seqs = [1u32, 31, 64, 65, 128, 129, 512, 607, 1500, 4096];

    let mut worst_old_l2 = 0.0f64;
    let mut worst_new_l2 = 0.0f64;
    let mut worst_old_max = 0.0f64;
    let mut worst_new_max = 0.0f64;
    let mut worst_new_desc = String::new();
    let mut worst_old_desc = String::new();
    let mut total_cases = 0usize;

    let cfg_old = AttnQ8Config {
        use_old: true,
        split_min: 64,
        max_split: 16,
        heads_per_wg: 4,
    };

    for &hd in &hds {
        for &g in &gs {
            let n_kv = if g == 8 && hd == 512 { 1usize } else if g == 5 && hd == 64 { 8usize } else { 2usize };
            let n_heads = n_kv * g;
            let kv_stride = (n_kv * hd) as u32;
            let q_dim = n_heads * hd;

            // Test both random and peaked distributions
            for &peaked in &[false, true] {
                let q_host: Vec<f32> = (0..q_dim).map(|_| rng.next_f32(if peaked { 1.8 } else { 0.8 })).collect();
                let gate_host: Vec<f32> = (0..q_dim).map(|_| rng.next_f32(3.0)).collect();

                // Full (non-wrapped) KV buffer up to 4096 tokens
                let full_cap = 4096usize;
                let (kv_u32, k_q8_off, k_sc_off, v_q8_off, v_sc_off) =
                    build_kv_buffer(&mut rng, full_cap, n_kv, hd, peaked, Some(&q_host[..hd]));
                let k_deq = dequant_q8_table(&kv_u32, k_q8_off as usize, k_sc_off as usize, full_cap, n_kv, hd);
                let v_deq = dequant_q8_table(&kv_u32, v_q8_off as usize, v_sc_off as usize, full_cap, n_kv, hd);

                let kv_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(kv_u32.as_ptr() as *const u8, kv_u32.len() * 4)
                };
                let kv_buf = vk.upload_device_buffer(kv_bytes).expect("upload kv_buf");
                let q_buf = vk.alloc_buffer(q_dim * 4, true).expect("q_buf");
                let gate_buf = vk.alloc_buffer(q_dim * 4, true).expect("gate_buf");
                let out_old_buf = vk.alloc_buffer(q_dim * 4, true).expect("out_old");
                let out_new_buf = vk.alloc_buffer(q_dim * 4, true).expect("out_new");
                unsafe {
                    std::ptr::copy_nonoverlapping(q_host.as_ptr(), q_buf.mapped as *mut f32, q_dim);
                    std::ptr::copy_nonoverlapping(gate_host.as_ptr(), gate_buf.mapped as *mut f32, q_dim);
                }

                // Also test ring-wrapped KV buffer (smaller cap, including odd cap=65 for hd=128 to hit unaligned fallback!)
                let wrap_cap = if hd == 128 && n_kv == 1 { 65usize } else { 288usize };
                let (kv_w_u32, wk_q8, wk_sc, wv_q8, wv_sc) =
                    build_kv_buffer(&mut rng, wrap_cap, n_kv, hd, peaked, Some(&q_host[..hd]));
                let kw_deq = dequant_q8_table(&kv_w_u32, wk_q8 as usize, wk_sc as usize, wrap_cap, n_kv, hd);
                let vw_deq = dequant_q8_table(&kv_w_u32, wv_q8 as usize, wv_sc as usize, wrap_cap, n_kv, hd);
                let kv_w_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(kv_w_u32.as_ptr() as *const u8, kv_w_u32.len() * 4)
                };
                let kv_w_buf = vk.upload_device_buffer(kv_w_bytes).expect("upload kv_w_buf");

                let hpw_list: &[u32] = &[4, 2];

                for &seq in &seqs {
                    for &wrapped in &[false, true] {
                        // For wrapped, test sliding window wrapped around ring buffer
                        let (use_kv_buf, use_k_deq, use_v_deq, cap_u, is_sliding, start_pos, seq_len) =
                            if !wrapped {
                                (&kv_buf, &k_deq, &v_deq, full_cap as u32, 0u32, 0u32, seq)
                            } else {
                                // Choose is_sliding = 1 (window = kv_cap) for odd seqs, or explicit window < kv_cap for even
                                let (isl, win) = if seq % 2 == 1 {
                                    (1u32, wrap_cap as u32)
                                } else {
                                    let w = (wrap_cap as u32).saturating_sub(32).max(16);
                                    (w, w)
                                };
                                // Position well past wrap_cap so ring definitely wraps
                                let p_cur = wrap_cap as u32 + seq + 17;
                                let sp = (p_cur + 1).saturating_sub(win);
                                let sl = (p_cur + 1) - sp;
                                (&kv_w_buf, &kw_deq, &vw_deq, wrap_cap as u32, isl, sp, sl)
                            };
                        let (kq, ks, vq, vs) = if !wrapped {
                            (k_q8_off, k_sc_off, v_q8_off, v_sc_off)
                        } else {
                            (wk_q8, wk_sc, wv_q8, wv_sc)
                        };

                        for &gate_on in &[false, true] {
                            let scale = if gate_on {
                                1.0f32 / (hd as f32).sqrt()
                            } else {
                                1.0f32
                            };
                            let gate_off = if gate_on { 0u32 } else { u32::MAX };
                            let pc = AttnQ8Push {
                                n_heads: n_heads as u32,
                                n_kv: n_kv as u32,
                                hd: hd as u32,
                                kv_stride,
                                kv_cap: cap_u,
                                is_sliding,
                                start_pos,
                                seq_len,
                                q_off: 0,
                                k_q8_off: kq,
                                k_sc_off: ks,
                                v_q8_off: vq,
                                v_sc_off: vs,
                                gate_off,
                                out_off: 0,
                                scale,
                            };

                            let cpu_ref = cpu_attn_ref_f64(
                                &q_host,
                                use_k_deq,
                                use_v_deq,
                                if gate_on { Some(&gate_host) } else { None },
                                n_heads,
                                n_kv,
                                hd,
                                cap_u as usize,
                                is_sliding,
                                start_pos,
                                seq_len,
                                scale,
                                1,
                            );

                            // Run OLD kernel
                            vk.begin_batch().unwrap();
                            vk.dispatch_attn_q8_with(&q_buf, use_kv_buf, &gate_buf, &out_old_buf, &pc, 1, cfg_old).unwrap();
                            vk.submit_and_wait().unwrap();
                            let got_old = unsafe { std::slice::from_raw_parts(out_old_buf.mapped as *const f32, q_dim) };
                            let (old_l2, old_max) = rel_errors(got_old, &cpu_ref);

                            if old_l2 > worst_old_l2 {
                                worst_old_l2 = old_l2;
                                worst_old_desc = format!(
                                    "hd={hd} g={g} seq={seq} wrap={wrapped} gate={gate_on} peak={peaked}"
                                );
                            }
                            if old_max > worst_old_max {
                                worst_old_max = old_max;
                            }

                            for &hpw in hpw_list {
                                let cfg_new = AttnQ8Config {
                                    use_old: false,
                                    split_min: 64,
                                    max_split: 16,
                                    heads_per_wg: hpw,
                                };
                                vk.begin_batch().unwrap();
                                vk.dispatch_attn_q8_with(&q_buf, use_kv_buf, &gate_buf, &out_new_buf, &pc, 1, cfg_new).unwrap();
                                vk.submit_and_wait().unwrap();
                                let got_new = unsafe { std::slice::from_raw_parts(out_new_buf.mapped as *const f32, q_dim) };
                                let (new_l2, new_max) = rel_errors(got_new, &cpu_ref);

                                if new_l2 > worst_new_l2 {
                                    worst_new_l2 = new_l2;
                                    worst_new_desc = format!(
                                        "hd={hd} g={g} hpw={hpw} seq={seq} wrap={wrapped} gate={gate_on} peak={peaked}"
                                    );
                                }
                                if new_max > worst_new_max {
                                    worst_new_max = new_max;
                                }

                                assert!(
                                    new_l2 < 5e-4 && new_max < 1e-3,
                                    "accuracy fail (hd={hd} g={g} hpw={hpw} seq={seq} wrap={wrapped} gate={gate_on} peak={peaked}): \
                                     new_l2={new_l2:.3e} old_l2={old_l2:.3e} new_max={new_max:.3e} old_max={old_max:.3e}"
                                );
                                total_cases += 1;
                            }
                        }
                    }
                }

                vk.free_buffer(kv_buf);
                vk.free_buffer(kv_w_buf);
                vk.free_buffer(q_buf);
                vk.free_buffer(gate_buf);
                vk.free_buffer(out_old_buf);
                vk.free_buffer(out_new_buf);
            }
        }
    }

    // Extra explicit unaligned offset check (hd=128, n_kv=1, kv_cap=65 -> k_sc_off=2080, v_q8_off=2210 not mult of 4)
    {
        let hd = 128usize;
        let n_kv = 1usize;
        let n_heads = 4usize;
        let kv_cap = 65usize;
        let q_dim = n_heads * hd;
        let q_host: Vec<f32> = (0..q_dim).map(|_| rng.next_f32(0.8)).collect();
        let (kv_u32, kq, ks, vq, vs) = build_kv_buffer(&mut rng, kv_cap, n_kv, hd, false, None);
        assert_ne!(vq % 4, 0, "expected unaligned v_q8_off for odd kv_cap with hd=128 n_kv=1");
        let k_deq = dequant_q8_table(&kv_u32, kq as usize, ks as usize, kv_cap, n_kv, hd);
        let v_deq = dequant_q8_table(&kv_u32, vq as usize, vs as usize, kv_cap, n_kv, hd);
        let kv_bytes: &[u8] = unsafe { std::slice::from_raw_parts(kv_u32.as_ptr() as *const u8, kv_u32.len() * 4) };
        let kv_buf = vk.upload_device_buffer(kv_bytes).unwrap();
        let q_buf = vk.alloc_buffer(q_dim * 4, true).unwrap();
        let out_buf = vk.alloc_buffer(q_dim * 4, true).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(q_host.as_ptr(), q_buf.mapped as *mut f32, q_dim); }
        let pc = AttnQ8Push {
            n_heads: n_heads as u32,
            n_kv: n_kv as u32,
            hd: hd as u32,
            kv_stride: (n_kv * hd) as u32,
            kv_cap: kv_cap as u32,
            is_sliding: 1,
            start_pos: 30,
            seq_len: 65,
            q_off: 0,
            k_q8_off: kq,
            k_sc_off: ks,
            v_q8_off: vq,
            v_sc_off: vs,
            gate_off: u32::MAX,
            out_off: 0,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        let cpu_ref = cpu_attn_ref_f64(&q_host, &k_deq, &v_deq, None, n_heads, n_kv, hd, kv_cap, 1, 30, 65, pc.scale, 1);
        let cfg_new = AttnQ8Config { use_old: false, split_min: 64, max_split: 16, heads_per_wg: 4 };
        vk.begin_batch().unwrap();
        vk.dispatch_attn_q8_with(&q_buf, &kv_buf, &q_buf, &out_buf, &pc, 1, cfg_new).unwrap();
        vk.submit_and_wait().unwrap();
        let got = unsafe { std::slice::from_raw_parts(out_buf.mapped as *const f32, q_dim) };
        let (l2, mx) = rel_errors(got, &cpu_ref);
        assert!(l2 < 1e-5 && mx < 2e-5, "unaligned hd=128 fail: l2={l2:.3e} mx={mx:.3e}");
        vk.free_buffer(kv_buf);
        vk.free_buffer(q_buf);
        vk.free_buffer(out_buf);
        total_cases += 1;
    }

    // Multi-block chunk coverage for split=1 (prefill path, including batch=32) and split=16 across batch=1, 4, 32.
    for &(n_heads, n_kv, hd, gate_on) in &[
        (8usize, 1usize, 256usize, false),
        (8, 1, 512, false),
        (8, 2, 256, false),
        (8, 2, 512, false),
        (16, 4, 256, true),
    ] {
        let cap = 1500usize;
        let kv_stride = (n_kv * hd) as u32;
        let q_tok = n_heads * hd;
        let (kv_u32, kq, ks, vq, vs) = build_kv_buffer(&mut rng, cap, n_kv, hd, false, None);
        let k_deq = dequant_q8_table(&kv_u32, kq as usize, ks as usize, cap, n_kv, hd);
        let v_deq = dequant_q8_table(&kv_u32, vq as usize, vs as usize, cap, n_kv, hd);
        let kv_bytes: &[u8] = unsafe { std::slice::from_raw_parts(kv_u32.as_ptr() as *const u8, kv_u32.len() * 4) };
        let kv_buf = vk.upload_device_buffer(kv_bytes).unwrap();
        let max_b = 32usize;
        let q_host: Vec<f32> = (0..max_b * q_tok).map(|_| rng.next_f32(0.8)).collect();
        let g_host: Vec<f32> = (0..max_b * q_tok).map(|_| rng.next_f32(2.5)).collect();
        let q_buf = vk.alloc_buffer(max_b * q_tok * 4, true).unwrap();
        let gate_buf = vk.alloc_buffer(max_b * q_tok * 4, true).unwrap();
        let out_buf = vk.alloc_buffer(max_b * q_tok * 4, true).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(q_host.as_ptr(), q_buf.mapped as *mut f32, q_host.len());
            std::ptr::copy_nonoverlapping(g_host.as_ptr(), gate_buf.mapped as *mut f32, g_host.len());
        }
        let scale = if gate_on { 1.0f32 / (hd as f32).sqrt() } else { 1.0f32 };
        for &batch in &[1usize, 4, 32] {
            for &seq in &[100u32, 128, 288, 607, 1440] {
                let pc = AttnQ8Push {
                    n_heads: n_heads as u32,
                    n_kv: n_kv as u32,
                    hd: hd as u32,
                    kv_stride,
                    kv_cap: cap as u32,
                    is_sliding: 0,
                    start_pos: 0,
                    seq_len: seq,
                    q_off: 0,
                    k_q8_off: kq,
                    k_sc_off: ks,
                    v_q8_off: vq,
                    v_sc_off: vs,
                    gate_off: if gate_on { 0 } else { u32::MAX },
                    out_off: 0,
                    scale,
                };
                let cpu_ref = cpu_attn_ref_f64(
                    &q_host[..batch * q_tok],
                    &k_deq,
                    &v_deq,
                    if gate_on { Some(&g_host[..batch * q_tok]) } else { None },
                    n_heads,
                    n_kv,
                    hd,
                    cap,
                    0,
                    0,
                    seq,
                    scale,
                    batch,
                );
                for &max_split in &[1u32, 16] {
                    for &hpw in &[4u32, 2] {
                        let cfg = AttnQ8Config {
                            use_old: false,
                            split_min: 64,
                            max_split,
                            heads_per_wg: hpw,
                        };
                        vk.begin_batch().unwrap();
                        vk.dispatch_attn_q8_with(&q_buf, &kv_buf, &gate_buf, &out_buf, &pc, batch as u32, cfg).unwrap();
                        vk.submit_and_wait().unwrap();
                        let got = unsafe { std::slice::from_raw_parts(out_buf.mapped as *const f32, batch * q_tok) };
                        let (l2, mx) = rel_errors(got, &cpu_ref);
                        if l2 > worst_new_l2 {
                            worst_new_l2 = l2;
                            worst_new_desc = format!(
                                "mb {n_heads}/{n_kv} hd={hd} B={batch} seq={seq} split={max_split} hpw={hpw}"
                            );
                        }
                        if mx > worst_new_max {
                            worst_new_max = mx;
                        }
                        assert!(
                            l2 < 5e-4 && mx < 1e-3,
                            "multiblock fail ({n_heads}/{n_kv} hd={hd} B={batch} seq={seq} split={max_split} hpw={hpw}): l2={l2:.3e} mx={mx:.3e}"
                        );
                        total_cases += 1;
                    }
                }
            }
        }
        vk.free_buffer(kv_buf);
        vk.free_buffer(q_buf);
        vk.free_buffer(gate_buf);
        vk.free_buffer(out_buf);
    }

    eprintln!(
        "attn_q8_accuracy_matrix PASS ({total_cases} cases): \
         worst_old_rel_l2={worst_old_l2:.3e} ({worst_old_desc}), \
         worst_new_rel_l2={worst_new_l2:.3e} ({worst_new_desc}), \
         worst_old_rel_max={worst_old_max:.3e}, worst_new_rel_max={worst_new_max:.3e}"
    );
    assert!(
        worst_new_l2 <= (worst_old_l2 * 2.0).max(1e-5),
        "global worst_new_l2 {worst_new_l2:.3e} > 2x worst_old_l2 {worst_old_l2:.3e}"
    );
    assert!(
        worst_new_max <= (worst_old_max * 2.0).max(2e-5),
        "global worst_new_max {worst_new_max:.3e} > 2x worst_old_max {worst_old_max:.3e}"
    );
}

#[test]
fn attn_q8_batch_bit_exact() {
    let vk = VkContext::new().expect("VkContext::new");
    let mut rng = Rng::new(0xBEEF_CAFE_2026_1219);

    let max_b = 8usize;
    let batches = [2usize, 3, 4, 8];

    // Border scenarios: (label, is_sliding, kv_cap, pos0)
    // pos0 is the absolute position of token 0 in the batch (so token t is at pos0 + t).
    let scenarios: &[(&str, u32, usize, u32)] = &[
        ("block64_border",     0,   1200,  61), // n = 62..69 (straddles 64)
        ("splitmin128_border", 0,   1200, 125), // n = 126..133 (straddles 128/129: S=1 -> S=3!)
        ("split_3to4_border",  0,   1200, 189), // n = 190..197 (straddles 192: S=3 -> S=4!)
        ("split_8to9_border",  0,   1200, 509), // n = 510..517 (straddles 512: S=8 -> S=9!)
        ("split16_blk_border", 0,   1200, 1021), // n = 1022..1029 (straddles 1024: S=16, 1->2 blocks/chunk!)
        ("ring_win_start",   512,    544, 509), // straddles sliding window onset (511->512->513..)
        ("ring_cap_wrap",    512,    544, 541), // straddles kv_cap wrap (slot 543 -> 0)
        ("ring_isslid1_wrap",  1,    192, 189), // is_sliding==1 (win=kv_cap=192), wraps cap & split border
        ("ring_128_border",    1,    160, 125), // sliding ring straddling 128/129 S=1->S=3!
    ];

    let shapes: &[(usize, usize, usize, u32)] = &[
        // (hd, n_kv, g, heads_per_wg)
        (128, 2, 1, 4),
        (128, 2, 4, 4),
        (256, 2, 2, 4),
        (256, 2, 4, 4),
        (256, 1, 8, 4),
        (256, 1, 8, 2),
        (512, 2, 4, 4),
        (512, 1, 8, 4),
        (512, 1, 8, 2),
    ];

    let mut total_checks = 0usize;

    for &(hd, n_kv, g, hpw) in shapes {
        let n_heads = n_kv * g;
        let q_tok = n_heads * hd;
        let kv_stride = (n_kv * hd) as u32;
        let q_host: Vec<f32> = (0..max_b * q_tok).map(|_| rng.next_f32(0.9)).collect();
        let gate_host: Vec<f32> = (0..max_b * q_tok).map(|_| rng.next_f32(2.5)).collect();

        let q_buf = vk.alloc_buffer(max_b * q_tok * 4, true).unwrap();
        let gate_buf = vk.alloc_buffer(max_b * q_tok * 4, true).unwrap();
        let out_b1_buf = vk.alloc_buffer(q_tok * 4, true).unwrap();
        let out_batch_buf = vk.alloc_buffer(max_b * q_tok * 4, true).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(q_host.as_ptr(), q_buf.mapped as *mut f32, q_host.len());
            std::ptr::copy_nonoverlapping(gate_host.as_ptr(), gate_buf.mapped as *mut f32, gate_host.len());
        }

        let cfg = AttnQ8Config {
            use_old: false,
            split_min: 64,
            max_split: 16,
            heads_per_wg: hpw,
        };

        for &(label, is_sliding, kv_cap, pos0) in scenarios {
            let (kv_u32, kq, ks, vq, vs) = build_kv_buffer(&mut rng, kv_cap, n_kv, hd, false, None);
            let kv_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(kv_u32.as_ptr() as *const u8, kv_u32.len() * 4)
            };
            let kv_buf = vk.upload_device_buffer(kv_bytes).unwrap();

            for &gate_on in &[false, true] {
                let scale = if gate_on { 1.0f32 / (hd as f32).sqrt() } else { 1.0f32 };
                let win = if is_sliding == 1 { kv_cap as u32 } else { is_sliding };

                // Compute B=1 ground truth for each token t = 0..max_b-1 independently
                let mut ref_b1 = vec![0.0f32; max_b * q_tok];
                for t in 0..max_b {
                    let p_t = pos0 + t as u32;
                    let sp_t = if win != 0 && (p_t + 1) > win { (p_t + 1) - win } else { 0 };
                    let sl_t = (p_t + 1) - sp_t;
                    let pc1 = AttnQ8Push {
                        n_heads: n_heads as u32,
                        n_kv: n_kv as u32,
                        hd: hd as u32,
                        kv_stride,
                        kv_cap: kv_cap as u32,
                        is_sliding,
                        start_pos: sp_t,
                        seq_len: sl_t,
                        q_off: (t * q_tok) as u32,
                        k_q8_off: kq,
                        k_sc_off: ks,
                        v_q8_off: vq,
                        v_sc_off: vs,
                        gate_off: if gate_on { (t * q_tok) as u32 } else { u32::MAX },
                        out_off: 0,
                        scale,
                    };
                    vk.begin_batch().unwrap();
                    vk.dispatch_attn_q8_with(&q_buf, &kv_buf, &gate_buf, &out_b1_buf, &pc1, 1, cfg).unwrap();
                    vk.submit_and_wait().unwrap();
                    let got1 = unsafe { std::slice::from_raw_parts(out_b1_buf.mapped as *const f32, q_tok) };
                    ref_b1[t * q_tok..(t + 1) * q_tok].copy_from_slice(got1);
                }

                // Compare B = 2, 3, 4, 8 against B=1 with exact to_bits() equality
                let sp0 = if win != 0 && (pos0 + 1) > win { (pos0 + 1) - win } else { 0 };
                let sl0 = (pos0 + 1) - sp0;
                for &b in &batches {
                    let pcb = AttnQ8Push {
                        n_heads: n_heads as u32,
                        n_kv: n_kv as u32,
                        hd: hd as u32,
                        kv_stride,
                        kv_cap: kv_cap as u32,
                        is_sliding,
                        start_pos: sp0,
                        seq_len: sl0,
                        q_off: 0,
                        k_q8_off: kq,
                        k_sc_off: ks,
                        v_q8_off: vq,
                        v_sc_off: vs,
                        gate_off: if gate_on { 0 } else { u32::MAX },
                        out_off: 0,
                        scale,
                    };
                    vk.begin_batch().unwrap();
                    vk.dispatch_attn_q8_with(&q_buf, &kv_buf, &gate_buf, &out_batch_buf, &pcb, b as u32, cfg).unwrap();
                    vk.submit_and_wait().unwrap();
                    let got_b = unsafe { std::slice::from_raw_parts(out_batch_buf.mapped as *const f32, b * q_tok) };
                    for t in 0..b {
                        let a = &ref_b1[t * q_tok..(t + 1) * q_tok];
                        let c = &got_b[t * q_tok..(t + 1) * q_tok];
                        for i in 0..q_tok {
                            if a[i].to_bits() != c[i].to_bits() {
                                panic!(
                                    "BIT MISMATCH ({label} hd={hd} g={g} hpw={hpw} gate={gate_on} B={b} tok={t} idx={i}): \
                                     B=1 {} (0x{:08x}) vs B={b} {} (0x{:08x})",
                                    a[i], a[i].to_bits(), c[i], c[i].to_bits()
                                );
                            }
                        }
                    }
                    total_checks += 1;
                }
            }

            vk.free_buffer(kv_buf);
        }

        vk.free_buffer(q_buf);
        vk.free_buffer(gate_buf);
        vk.free_buffer(out_b1_buf);
        vk.free_buffer(out_batch_buf);
    }

    // Also verify heads_per_wg=2 vs heads_per_wg=4 bit-exactness for G=8
    for &hd in &[256usize, 512] {
        let n_kv = 1usize;
        let n_heads = 8usize;
        let q_tok = n_heads * hd;
        let kv_cap = 700usize;
        let q_host: Vec<f32> = (0..q_tok).map(|_| rng.next_f32(0.8)).collect();
        let (kv_u32, kq, ks, vq, vs) = build_kv_buffer(&mut rng, kv_cap, n_kv, hd, false, None);
        let kv_bytes: &[u8] = unsafe { std::slice::from_raw_parts(kv_u32.as_ptr() as *const u8, kv_u32.len() * 4) };
        let kv_buf = vk.upload_device_buffer(kv_bytes).unwrap();
        let q_buf = vk.alloc_buffer(q_tok * 4, true).unwrap();
        let out2 = vk.alloc_buffer(q_tok * 4, true).unwrap();
        let out4 = vk.alloc_buffer(q_tok * 4, true).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(q_host.as_ptr(), q_buf.mapped as *mut f32, q_tok); }
        let pc = AttnQ8Push {
            n_heads: n_heads as u32,
            n_kv: n_kv as u32,
            hd: hd as u32,
            kv_stride: (n_kv * hd) as u32,
            kv_cap: kv_cap as u32,
            is_sliding: 0,
            start_pos: 0,
            seq_len: 607,
            q_off: 0,
            k_q8_off: kq,
            k_sc_off: ks,
            v_q8_off: vq,
            v_sc_off: vs,
            gate_off: u32::MAX,
            out_off: 0,
            scale: 1.0,
        };
        let cfg2 = AttnQ8Config { use_old: false, split_min: 64, max_split: 16, heads_per_wg: 2 };
        let cfg4 = AttnQ8Config { use_old: false, split_min: 64, max_split: 16, heads_per_wg: 4 };
        vk.begin_batch().unwrap();
        vk.dispatch_attn_q8_with(&q_buf, &kv_buf, &q_buf, &out2, &pc, 1, cfg2).unwrap();
        vk.barrier();
        vk.dispatch_attn_q8_with(&q_buf, &kv_buf, &q_buf, &out4, &pc, 1, cfg4).unwrap();
        vk.submit_and_wait().unwrap();
        let g2 = unsafe { std::slice::from_raw_parts(out2.mapped as *const f32, q_tok) };
        let g4 = unsafe { std::slice::from_raw_parts(out4.mapped as *const f32, q_tok) };
        for i in 0..q_tok {
            assert_eq!(g2[i].to_bits(), g4[i].to_bits(), "hpw=2 vs hpw=4 mismatch at hd={hd} i={i}");
        }
        vk.free_buffer(kv_buf);
        vk.free_buffer(q_buf);
        vk.free_buffer(out2);
        vk.free_buffer(out4);
        total_checks += 1;
    }

    eprintln!("attn_q8_batch_bit_exact PASS ({total_checks} batch/border checks, 0 bit mismatches)");
}

#[test]
fn attn_q8_hd64_granite3b_and_qknorm_rope_flags() {
    use aegon_vulkan::ops::QkNormRopeQ8Push;

    let vk = VkContext::new().expect("VkContext::new");
    let mut rng = Rng::new(0x6464_0040_0008_CAFE);

    // 1. Granite 3B exact attention shape: n_heads=40, n_kv=8 (G=5), hd=64, scale=1/64, batch=1..=8
    let n_heads = 40usize;
    let n_kv = 8usize;
    let hd = 64usize;
    let q_tok = n_heads * hd;
    let kv_cap = 256usize;
    let max_b = 8usize;
    let scale = 1.0f32 / 64.0f32;
    let q_host: Vec<f32> = (0..max_b * q_tok).map(|_| rng.next_f32(0.8)).collect();
    let (kv_u32, kq, ks, vq, vs) = build_kv_buffer(&mut rng, kv_cap, n_kv, hd, true, Some(&q_host[..hd]));
    let k_deq = dequant_q8_table(&kv_u32, kq as usize, ks as usize, kv_cap, n_kv, hd);
    let v_deq = dequant_q8_table(&kv_u32, vq as usize, vs as usize, kv_cap, n_kv, hd);
    let kv_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(kv_u32.as_ptr() as *const u8, kv_u32.len() * 4)
    };
    let kv_buf = vk.upload_device_buffer(kv_bytes).unwrap();
    let q_buf = vk.alloc_buffer(max_b * q_tok * 4, true).unwrap();
    let out_b1 = vk.alloc_buffer(max_b * q_tok * 4, true).unwrap();
    let out_bn = vk.alloc_buffer(max_b * q_tok * 4, true).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(q_host.as_ptr(), q_buf.mapped as *mut f32, max_b * q_tok);
    }

    let cfg_new = AttnQ8Config { use_old: false, split_min: 64, max_split: 16, heads_per_wg: 4 };
    for &seq_len in &[1u32, 15, 16, 31, 32, 64, 65, 130, 200] {
        // Sequential B=1
        let mut ref_b1 = vec![0.0f32; max_b * q_tok];
        for t in 0..max_b {
            let pc1 = AttnQ8Push {
                n_heads: n_heads as u32,
                n_kv: n_kv as u32,
                hd: hd as u32,
                kv_stride: (n_kv * hd) as u32,
                kv_cap: kv_cap as u32,
                is_sliding: 0,
                start_pos: 0,
                seq_len: seq_len + t as u32,
                q_off: (t * q_tok) as u32,
                k_q8_off: kq,
                k_sc_off: ks,
                v_q8_off: vq,
                v_sc_off: vs,
                gate_off: u32::MAX,
                out_off: (t * q_tok) as u32,
                scale,
            };
            vk.begin_batch().unwrap();
            vk.dispatch_attn_q8_with(&q_buf, &kv_buf, &q_buf, &out_b1, &pc1, 1, cfg_new).unwrap();
            vk.submit_and_wait().unwrap();
        }
        unsafe {
            std::ptr::copy_nonoverlapping(out_b1.mapped as *const f32, ref_b1.as_mut_ptr(), max_b * q_tok);
        }

        // Compare against f64 CPU oracle
        let cpu_ref = cpu_attn_ref_f64(
            &q_host, &k_deq, &v_deq, None, n_heads, n_kv, hd, kv_cap, 0, 0, seq_len, scale, max_b,
        );
        let (rel_l2, max_abs) = rel_errors(&ref_b1, &cpu_ref);
        assert!(
            rel_l2 < 2e-5 && max_abs < 5e-5,
            "hd=64 Granite 3B accuracy fail seq={seq_len}: rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}"
        );

        // Verify B=2, 4, 8 are bit-exact to sequential B=1
        for &b in &[2usize, 4, 8] {
            let pcb = AttnQ8Push {
                n_heads: n_heads as u32,
                n_kv: n_kv as u32,
                hd: hd as u32,
                kv_stride: (n_kv * hd) as u32,
                kv_cap: kv_cap as u32,
                is_sliding: 0,
                start_pos: 0,
                seq_len,
                q_off: 0,
                k_q8_off: kq,
                k_sc_off: ks,
                v_q8_off: vq,
                v_sc_off: vs,
                gate_off: u32::MAX,
                out_off: 0,
                scale,
            };
            vk.begin_batch().unwrap();
            vk.dispatch_attn_q8_with(&q_buf, &kv_buf, &q_buf, &out_bn, &pcb, b as u32, cfg_new).unwrap();
            vk.submit_and_wait().unwrap();
            let got = unsafe { std::slice::from_raw_parts(out_bn.mapped as *const f32, b * q_tok) };
            for i in 0..(b * q_tok) {
                assert_eq!(
                    ref_b1[i].to_bits(),
                    got[i].to_bits(),
                    "hd=64 B={b} seq={seq_len} bit mismatch at {i}"
                );
            }
        }
    }
    vk.free_buffer(kv_buf);
    vk.free_buffer(q_buf);
    vk.free_buffer(out_b1);
    vk.free_buffer(out_bn);

    // 2. Test vk_qknorm_rope_q8 with all 4 (qk_norm, gated) combinations at hd=64 and hd=128
    for &hd_t in &[64usize, 128] {
        let nh = 4usize;
        let nkv = 2usize;
        let qd = nh * hd_t;
        let kvd = nkv * hd_t;
        let batch = 3usize;
        let theta = 1_000_000.0f32;
        let eps = 1e-5f32;
        let pos0 = 7u32;

        let q_norm_w: Vec<f32> = (0..hd_t).map(|_| 0.8 + rng.next_f32(0.3)).collect();
        let k_norm_w: Vec<f32> = (0..hd_t).map(|_| 0.8 + rng.next_f32(0.3)).collect();
        let mut params = Vec::with_capacity(2 * hd_t);
        params.extend_from_slice(&q_norm_w);
        params.extend_from_slice(&k_norm_w);
        let p_bytes: &[u8] = unsafe { std::slice::from_raw_parts(params.as_ptr() as *const u8, params.len() * 4) };
        let param_buf = vk.upload_device_buffer(p_bytes).unwrap();

        for &qk_norm in &[false, true] {
            for &gated in &[false, true] {
                let q_in_len = batch * qd * if gated { 2 } else { 1 };
                let kv_in_len = batch * kvd;
                let q_in: Vec<f32> = (0..q_in_len).map(|_| rng.next_f32(1.5)).collect();
                let k_in: Vec<f32> = (0..kv_in_len).map(|_| rng.next_f32(1.5)).collect();
                let v_in: Vec<f32> = (0..kv_in_len).map(|_| rng.next_f32(1.5)).collect();

                let k_off = q_in_len;
                let v_off = k_off + kv_in_len;
                let in_total = v_off + kv_in_len;
                let in_buf = vk.alloc_buffer(in_total * 4, true).unwrap();
                let out_buf = vk.alloc_buffer(batch * qd * 2 * 4, true).unwrap();
                let cap = 16usize;
                let q8_w = cap * (kvd / 4);
                let sc_w = cap * (kvd / 64);
                let kv_u32_len = 2 * (q8_w + sc_w);
                let kv_out = vk.alloc_buffer(kv_u32_len * 4, true).unwrap();
                unsafe {
                    let p = in_buf.mapped as *mut f32;
                    std::ptr::copy_nonoverlapping(q_in.as_ptr(), p, q_in_len);
                    std::ptr::copy_nonoverlapping(k_in.as_ptr(), p.add(k_off), kv_in_len);
                    std::ptr::copy_nonoverlapping(v_in.as_ptr(), p.add(v_off), kv_in_len);
                    std::ptr::write_bytes(out_buf.mapped, 0, batch * qd * 2 * 4);
                    std::ptr::write_bytes(kv_out.mapped, 0, kv_u32_len * 4);
                }

                let gate_out_off = if gated { (batch * qd) as u32 } else { u32::MAX };
                vk.begin_batch().unwrap();
                vk.dispatch(
                    &vk.p_qknorm_rope_q8,
                    &[&in_buf, &param_buf, &out_buf, &kv_out],
                    &QkNormRopeQ8Push {
                        n_heads: nh as u32,
                        n_kv: nkv as u32,
                        hd: hd_t as u32,
                        rope_angles: (hd_t / 2) as u32,
                        rope_pair_stride: (hd_t / 2) as u32,
                        rope_denom: hd_t as u32,
                        q_in_off: 0,
                        k_in_off: k_off as u32,
                        v_in_off: v_off as u32,
                        q_out_off: 0,
                        gate_out_off,
                        q_norm_off: if qk_norm { 0 } else { u32::MAX },
                        k_norm_off: if qk_norm { hd_t as u32 } else { u32::MAX },
                        kv_k_q8_off: 0,
                        kv_k_sc_off: q8_w as u32,
                        kv_v_q8_off: (q8_w + sc_w) as u32,
                        kv_v_sc_off: (2 * q8_w + sc_w) as u32,
                        kv_slot: pos0,
                        kv_stride: kvd as u32,
                        pos: pos0,
                        rope_theta: theta,
                        eps,
                        norm_v: 0,
                    },
                    (nh + nkv) as u32,
                    batch as u32,
                    1,
                ).unwrap();
                vk.submit_and_wait().unwrap();

                let out_f32 = unsafe { std::slice::from_raw_parts(out_buf.mapped as *const f32, batch * qd * 2) };
                let kv_got = unsafe { std::slice::from_raw_parts(kv_out.mapped as *const u32, kv_u32_len) };
                let k_deq_got = dequant_q8_table(kv_got, 0, q8_w, cap, nkv, hd_t);

                // CPU reference
                for tok in 0..batch {
                    let cur_p = (pos0 + tok as u32) as f32;
                    for h in 0..nh {
                        let sb = if gated { tok * qd * 2 + h * hd_t * 2 } else { tok * qd + h * hd_t };
                        let mut vec = q_in[sb..sb + hd_t].to_vec();
                        if gated {
                            let gb = batch * qd + tok * qd + h * hd_t;
                            for d in 0..hd_t {
                                assert_eq!(out_f32[gb + d].to_bits(), q_in[sb + hd_t + d].to_bits());
                            }
                        }
                        if qk_norm {
                            let ss: f32 = vec.iter().map(|x| x * x).sum();
                            let inv = 1.0 / (ss / hd_t as f32 + eps).sqrt();
                            for d in 0..hd_t {
                                vec[d] = vec[d] * inv * q_norm_w[d];
                            }
                        }
                        let half = hd_t / 2;
                        for i in 0..half {
                            let ang = cur_p * theta.powf(-((2 * i) as f32) / hd_t as f32);
                            let (sn, cs) = ang.sin_cos();
                            let (x0, x1) = (vec[i], vec[i + half]);
                            vec[i] = x0 * cs - x1 * sn;
                            vec[i + half] = x1 * cs + x0 * sn;
                        }
                        let db = tok * qd + h * hd_t;
                        for d in 0..hd_t {
                            let diff = (out_f32[db + d] - vec[d]).abs();
                            assert!(
                                diff < 2e-5,
                                "qknorm_rope Q mismatch hd={hd_t} norm={qk_norm} gate={gated} tok={tok} h={h} d={d}: got={} ref={}",
                                out_f32[db + d], vec[d]
                            );
                        }
                    }
                    for kh in 0..nkv {
                        let sb = tok * kvd + kh * hd_t;
                        let mut vec = k_in[sb..sb + hd_t].to_vec();
                        if qk_norm {
                            let ss: f32 = vec.iter().map(|x| x * x).sum();
                            let inv = 1.0 / (ss / hd_t as f32 + eps).sqrt();
                            for d in 0..hd_t {
                                vec[d] = vec[d] * inv * k_norm_w[d];
                            }
                        }
                        let half = hd_t / 2;
                        for i in 0..half {
                            let ang = cur_p * theta.powf(-((2 * i) as f32) / hd_t as f32);
                            let (sn, cs) = ang.sin_cos();
                            let (x0, x1) = (vec[i], vec[i + half]);
                            vec[i] = x0 * cs - x1 * sn;
                            vec[i + half] = x1 * cs + x0 * sn;
                        }
                        let slot = pos0 as usize + tok;
                        let kb = slot * kvd + kh * hd_t;
                        let amax = vec.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                        for d in 0..hd_t {
                            let diff = (k_deq_got[kb + d] as f32 - vec[d]).abs();
                            assert!(
                                diff <= amax / 127.0 * 0.6 + 1e-3,
                                "qknorm_rope K mismatch hd={hd_t} norm={qk_norm} gate={gated} tok={tok} kh={kh} d={d}: diff={diff}"
                            );
                        }
                    }
                }

                vk.free_buffer(in_buf);
                vk.free_buffer(out_buf);
                vk.free_buffer(kv_out);
            }
        }
        vk.free_buffer(param_buf);
    }

    eprintln!("attn_q8_hd64_granite3b_and_qknorm_rope_flags PASS");
}
