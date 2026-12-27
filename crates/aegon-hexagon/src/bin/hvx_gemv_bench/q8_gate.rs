use super::*;

pub(super) struct MappedRpcBuf<'a> {
    rpc: &'a FastRpc,
    ptr: *mut u8,
    va: u64,
    size: usize,
}

impl<'a> MappedRpcBuf<'a> {
    fn alloc(rpc: &'a FastRpc, handle: u64, size: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let ptr = rpc.alloc_rpcmem(size)?;
        let fd = match rpc.to_fd(ptr) {
            Ok(fd) => fd,
            Err(e) => {
                rpc.free_rpcmem(ptr);
                return Err(e.into());
            }
        };
        let va = match rpc.map_static(fd, ptr as u64, size) {
            Ok(va) => va,
            Err(e) => {
                rpc.free_rpcmem(ptr);
                return Err(e.into());
            }
        };
        let mut me = Self { rpc, ptr, va, size };
        me.sync_to_dsp(handle)?;
        Ok(me)
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` was allocated with `self.size` bytes via rpcmem.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` was allocated with `self.size` bytes via rpcmem.
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }

    fn sync_to_dsp(&mut self, handle: u64) -> Result<(), Box<dyn std::error::Error>> {
        let mut sync = [RemoteArg {
            buf: RemoteBuf {
                pv: self.ptr.cast(),
                n_len: self.size,
            },
        }];
        self.rpc.invoke(handle, 6, 1, 0, &mut sync)?;
        Ok(())
    }

    fn va_u32(&self) -> u32 {
        self.va as u32
    }
}

impl Drop for MappedRpcBuf<'_> {
    fn drop(&mut self) {
        self.rpc.unmap_static(self.va, self.size);
        self.rpc.free_rpcmem(self.ptr);
    }
}

#[inline]
pub(super) fn q8_g32_layout(rows: usize, cols: usize) -> (usize, usize, usize, usize) {
    let qs_bytes = rows * cols;
    let sc_off = (qs_bytes + 127) & !127;
    let sc_bytes = rows * (cols / 32) * 2;
    let total_bytes = sc_off + sc_bytes;
    let stride_128 = (total_bytes + 127) & !127;
    let weight_bytes = qs_bytes + sc_bytes;
    (sc_off, total_bytes, stride_128, weight_bytes)
}

pub(super) fn fill_q8_matrix_blob(
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    seed: u64,
    scale_lut: &[u16; 256],
    extreme: bool,
) {
    let qs_bytes = rows * cols;
    let (sc_off, total_bytes, _, _) = q8_g32_layout(rows, cols);
    let n_sc = rows * (cols / 32);
    if extreme {
        for (i, b) in dst[..qs_bytes].iter_mut().enumerate() {
            *b = if (i & 3) == 0 {
                (-128i8) as u8
            } else if (i & 3) == 1 {
                127u8
            } else if (i & 3) == 2 {
                (-128i8) as u8
            } else {
                (-127i8) as u8
            };
        }
        dst[qs_bytes..sc_off].fill(0);
        let sc_bytes = &mut dst[sc_off..sc_off + n_sc * 2];
        let p_sc = f32_to_f16(0.0078125f32).to_le_bytes();
        let n_sc_b = f32_to_f16(-0.0078125f32).to_le_bytes();
        for g in 0..n_sc {
            let b = if (g & 3) == 0 { n_sc_b } else { p_sc };
            sc_bytes[g * 2..g * 2 + 2].copy_from_slice(&b);
        }
    } else {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || -> u64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut i = 0usize;
        while i + 8 <= qs_bytes {
            dst[i..i + 8].copy_from_slice(&next_u64().to_le_bytes());
            i += 8;
        }
        while i < qs_bytes {
            dst[i] = (next_u64() & 0xFF) as u8;
            i += 1;
        }
        dst[qs_bytes..sc_off].fill(0);
        let sc_bytes = &mut dst[sc_off..sc_off + n_sc * 2];
        for g in 0..n_sc {
            let h = scale_lut[(next_u64() & 0xFF) as usize];
            sc_bytes[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    dst[total_bytes..].fill(0);
}

pub(super) fn cpu_q8_g32_gemv_ref(
    mat: &[u8],
    sc_off: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let n_groups = cols / 32;
    let mut xq = vec![0i8; cols];
    let mut xsc = vec![0.0f32; n_groups];
    let mut xsum = vec![0i32; n_groups];
    quantize_act_q8_g32(x, &mut xq, &mut xsc, &mut xsum);

    let mut y = vec![0.0f32; rows];
    let mut l1 = vec![0.0f32; rows];
    let sc_bytes = &mat[sc_off..];
    for r in 0..rows {
        let wq = &mat[r * cols..(r + 1) * cols];
        let ws_off = r * n_groups * 2;
        let mut acc = 0.0f32;
        let mut norm1 = 0.0f32;
        for g in 0..n_groups {
            let mut dot = 0i32;
            let base = g * 32;
            for j in 0..32 {
                dot += (wq[base + j] as i8 as i32) * (xq[base + j] as i32);
            }
            let ws_bits = u16::from_le_bytes([sc_bytes[ws_off + g * 2], sc_bytes[ws_off + g * 2 + 1]]);
            let term = (dot as f32) * (f16_to_f32(ws_bits) * xsc[g]);
            acc += term;
            norm1 += term.abs();
        }
        y[r] = acc;
        l1[r] = norm1;
    }
    (y, l1)
}

pub(super) fn invoke_q8_bench_call(
    rpc: &FastRpc,
    handle: u64,
    mode: u32,
    rows: usize,
    cols: usize,
    pool_va: u32,
    sc_off: usize,
    mat_stride: usize,
    num_pool: usize,
    iters: u32,
    udma_mode: u32,
    n_clusters: usize,
    total_clusters: usize,
    slot0: usize,
    quant_each: u32,
    x: &[f32],
    cluster_ids: &[u32],
    y_out: &mut [f32],
) -> Result<[u64; 8], Box<dyn std::error::Error>> {
    let params: [u32; 14] = [
        3u32,
        mode,
        rows as u32,
        cols as u32,
        pool_va,
        sc_off as u32,
        mat_stride as u32,
        num_pool as u32,
        iters,
        udma_mode,
        n_clusters as u32,
        total_clusters as u32,
        slot0 as u32,
        quant_each,
    ];
    let dummy_cids = [0u32; 1];
    let cids = if cluster_ids.is_empty() { &dummy_cids[..] } else { cluster_ids };
    let mut stats = [0u64; 8];
    let mut args = [
        RemoteArg {
            buf: RemoteBuf {
                pv: params.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(&params),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: x.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(x),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: cids.as_ptr() as *mut c_void,
                n_len: std::mem::size_of_val(cids),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: y_out.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(y_out),
            },
        },
        RemoteArg {
            buf: RemoteBuf {
                pv: stats.as_mut_ptr().cast(),
                n_len: std::mem::size_of_val(&stats),
            },
        },
    ];
    rpc.invoke(handle, 31, 3, 2, &mut args)?;
    Ok(stats)
}

pub(super) fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if (n & 1) == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

pub(super) fn count_diff_bits(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

pub(super) fn run_q8_gate_bench_suite(
    rpc: &FastRpc,
    handle: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Method 31 Sub-op 3: Q8_G32 HVX Kernel Gate Verification & Interleaved DDR Benchmark (--q8-gate) ===");
    run_udma_probe_pair(rpc, handle)?;

    let mut scale_lut = [0u16; 256];
    for i in 0..256usize {
        let sign = if (i & 1) == 0 { 1.0f32 } else { -1.0f32 };
        let mag = 0.002f32 + ((i as f32) / 255.0) * 0.08f32;
        scale_lut[i] = f32_to_f16(sign * mag);
    }

    println!("\n--- Part 1: On-Device Odd-Row & Extreme (-128/127) Verification ---");
    let edge_cases: &[(&str, usize, usize, bool)] = &[
        ("odd_ext_259x256",  259,  256, true),
        ("odd_rnd_259x256",  259,  256, false),
        ("odd_ext_65x512",    65,  512, true),
        ("odd_rnd_65x1024",   65, 1024, false),
        ("odd_ext_39x2048",   39, 2048, true),
        ("odd_rnd_33x3072",   33, 3072, false),
        ("odd_rnd_33x5120",   33, 5120, false),
        ("odd_ext_35x6144",   35, 6144, true),
    ];
    let mut any_fail = false;
    for (ei, &(label, rows, cols, extreme)) in edge_cases.iter().enumerate() {
        let (sc_off, _total, stride, _wbytes) = q8_g32_layout(rows, cols);
        let mut buf = MappedRpcBuf::alloc(rpc, handle, stride)?;
        fill_q8_matrix_blob(buf.as_mut_slice(), rows, cols, 0xA100_0000 + ei as u64, &scale_lut, extreme);
        buf.sync_to_dsp(handle)?;

        let x: Vec<f32> = if extreme {
            (0..cols).map(|i| if (i & 1) == 0 { -1.0f32 } else { 1.0f32 }).collect()
        } else {
            (0..cols)
                .map(|i| (i as f32 * 0.13 + ei as f32).sin() * 0.75 + (i as f32 * 0.041).cos() * 0.35)
                .collect()
        };

        let mut y_ref = vec![0.0f32; rows];
        let mut y_l2 = vec![0.0f32; rows];
        let mut y_udma = vec![0.0f32; rows];
        let st_ref = invoke_q8_bench_call(rpc, handle, 2, rows, cols, buf.va_u32(), sc_off, stride, 1, 1, 0, 0, 0, 0, 0, &x, &[], &mut y_ref)?;
        let st_l2 = invoke_q8_bench_call(rpc, handle, 0, rows, cols, buf.va_u32(), sc_off, stride, 1, 1, 0, 0, 0, 0, 0, &x, &[], &mut y_l2)?;
        let st_udma = invoke_q8_bench_call(rpc, handle, 1, rows, cols, buf.va_u32(), sc_off, stride, 1, 1, 1, 0, 0, 0, 0, &x, &[], &mut y_udma)?;

        let diff_l2 = count_diff_bits(&y_l2, &y_ref);
        let diff_udma = count_diff_bits(&y_udma, &y_ref);
        let canary = st_ref[4] + st_l2[4] + st_udma[4];
        let uflags = (st_udma[3] >> 32) as u32;
        let (y_cpu, y_l1) = cpu_q8_g32_gemv_ref(buf.as_slice(), sc_off, rows, cols, &x);
        let max_cpu_rel = y_udma
            .iter()
            .zip(y_cpu.iter().zip(y_l1.iter()))
            .map(|(&h, (&c, &l1))| (h - c).abs() / (1.0f32 + l1))
            .fold(0.0f32, f32::max);

        println!(
            "  {:<18} [{:4}x{:<4}] diff_l2={} diff_udma={} canary={} uflags=0x{:x} cpu_rel_l1={:.6}",
            label, rows, cols, diff_l2, diff_udma, canary, uflags, max_cpu_rel
        );
        if diff_l2 != 0 || diff_udma != 0 || canary != 0 || (uflags & 0x7) != 0 || (uflags & 0x8) == 0 || max_cpu_rel > 0.00055 {
            println!("    FAIL on {label}!");
            any_fail = true;
        }
    }

    const SAMPLES: usize = 35;
    const MIN_POOL_BYTES: usize = 36 * 1024 * 1024;
    println!("\n--- Part 2: Interleaved DDR-Streaming Per-Shape Benchmark (median of {SAMPLES}, pool >= 36 MB) ---");

    struct ShapeDef {
        label: &'static str,
        rows: usize,
        cols: usize,
    }
    let shapes: &[ShapeDef] = &[
        ShapeDef { label: "g4_q_slid",     rows: 1024, cols:  256 },
        ShapeDef { label: "g4_e2b_post",   rows: 1536, cols:  256 },
        ShapeDef { label: "g4_gu_qfull",   rows: 2048, cols:  256 },
        ShapeDef { label: "g4_e4b_post",   rows: 2560, cols:  256 },
        ShapeDef { label: "g4_head_4096",  rows: 4096, cols:  256 },
        ShapeDef { label: "g4_o_slid",     rows:  256, cols: 1024 },
        ShapeDef { label: "g4_down_ofull", rows:  256, cols: 2048 },
        ShapeDef { label: "q2b_kv",        rows:  512, cols: 2048 },
        ShapeDef { label: "q2b_o",         rows: 2048, cols: 2048 },
        ShapeDef { label: "q2b_q",         rows: 4096, cols: 2048 },
        ShapeDef { label: "q2b_gu",        rows: 6144, cols: 2048 },
        ShapeDef { label: "g4_e2b_pre",    rows:  256, cols: 3072 },
        ShapeDef { label: "q2b_fc",        rows: 2048, cols: 4096 },
        ShapeDef { label: "g4_e4b_pre",    rows:  256, cols: 5120 },
        ShapeDef { label: "q2b_down",      rows: 2048, cols: 6144 },
    ];

    struct ShapeRes {
        udma_ms: f64,
        l2_ms: f64,
    }
    let mut res_map: std::collections::HashMap<(usize, usize), ShapeRes> = std::collections::HashMap::new();

    for (si, sh) in shapes.iter().enumerate() {
        let (sc_off, _total, stride, wbytes) = q8_g32_layout(sh.rows, sh.cols);
        let mut num_pool = MIN_POOL_BYTES.div_ceil(stride);
        if num_pool < 4 {
            num_pool = 4;
        }
        if (num_pool & 1) == 1 {
            num_pool += 1;
        }
        let pool_bytes = num_pool * stride;

        let mut pool = MappedRpcBuf::alloc(rpc, handle, pool_bytes)?;
        {
            let slice = pool.as_mut_slice();
            fill_q8_matrix_blob(&mut slice[0..stride], sh.rows, sh.cols, 0xB200_0000 + si as u64, &scale_lut, false);
            for s in 1..num_pool {
                let dst_off = s * stride;
                slice.copy_within(0..stride, dst_off);
                slice[dst_off] = slice[dst_off].wrapping_add(s as u8);
            }
        }
        pool.sync_to_dsp(handle)?;

        let x: Vec<f32> = (0..sh.cols)
            .map(|i| (i as f32 * 0.17 + si as f32).sin() * 0.65 + (i as f32 * 0.053).cos() * 0.35)
            .collect();

        let mut y_ref = vec![0.0f32; sh.rows];
        let mut y_l2 = vec![0.0f32; sh.rows];
        let mut y_udma = vec![0.0f32; sh.rows];
        let st_ref = invoke_q8_bench_call(rpc, handle, 2, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 0, 0, 0, 0, 0, &x, &[], &mut y_ref)?;
        let st_l2 = invoke_q8_bench_call(rpc, handle, 0, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 0, 0, 0, 0, 0, &x, &[], &mut y_l2)?;
        let st_udma = invoke_q8_bench_call(rpc, handle, 1, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, 0, 0, &x, &[], &mut y_udma)?;

        let diff_l2 = count_diff_bits(&y_l2, &y_ref);
        let diff_udma = count_diff_bits(&y_udma, &y_ref);
        let mut canary_bad = st_ref[4] + st_l2[4] + st_udma[4];
        let mut uflags = (st_udma[3] >> 32) as u32;
        let (y_cpu, y_l1) = cpu_q8_g32_gemv_ref(&pool.as_slice()[0..stride], sc_off, sh.rows, sh.cols, &x);
        let max_cpu_rel = y_udma
            .iter()
            .zip(y_cpu.iter().zip(y_l1.iter()))
            .map(|(&h, (&c, &l1))| (h - c).abs() / (1.0f32 + l1))
            .fold(0.0f32, f32::max);

        for w in 0..2usize {
            let su = (2 * w) % num_pool;
            let sl = (2 * w + 1) % num_pool;
            let _ = invoke_q8_bench_call(rpc, handle, 1, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, su, 0, &x, &[], &mut y_udma)?;
            let _ = invoke_q8_bench_call(rpc, handle, 0, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 0, 0, 0, sl, 0, &x, &[], &mut y_l2)?;
        }

        let mut udma_ms_samples = Vec::with_capacity(SAMPLES);
        let mut l2_ms_samples = Vec::with_capacity(SAMPLES);
        for k in 0..SAMPLES {
            let su = (2 * (k + 2)) % num_pool;
            let sl = (2 * (k + 2) + 1) % num_pool;
            let (st_u, st_l) = if (k & 1) == 0 {
                let u = invoke_q8_bench_call(rpc, handle, 1, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, su, 0, &x, &[], &mut y_udma)?;
                let l = invoke_q8_bench_call(rpc, handle, 0, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 0, 0, 0, sl, 0, &x, &[], &mut y_l2)?;
                (u, l)
            } else {
                let l = invoke_q8_bench_call(rpc, handle, 0, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 0, 0, 0, sl, 0, &x, &[], &mut y_l2)?;
                let u = invoke_q8_bench_call(rpc, handle, 1, sh.rows, sh.cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, su, 0, &x, &[], &mut y_udma)?;
                (u, l)
            };
            canary_bad += st_u[4] + st_l[4];
            uflags |= (st_u[3] >> 32) as u32;
            udma_ms_samples.push(st_u[1] as f64 / UTIMER_HZ * 1e3);
            l2_ms_samples.push(st_l[1] as f64 / UTIMER_HZ * 1e3);
        }

        let udma_med = median_f64(&mut udma_ms_samples);
        let l2_med = median_f64(&mut l2_ms_samples);
        let udma_gbps = (wbytes as f64) / (udma_med * 1e-3) / 1e9;
        let l2_gbps = (wbytes as f64) / (l2_med * 1e-3) / 1e9;
        res_map.insert((sh.rows, sh.cols), ShapeRes { udma_ms: udma_med, l2_ms: l2_med });

        println!(
            "  {:<14} [{:4}x{:<4}] {:6.1}KB pool={:4.0}MB | UDMA={:6.4}ms ({:5.2} GB/s) | l2={:6.4}ms ({:5.2} GB/s) | diff={}/{} can={} ufl=0x{:x} cpu={:.5}",
            sh.label,
            sh.rows,
            sh.cols,
            wbytes as f64 / 1024.0,
            pool_bytes as f64 / (1024.0 * 1024.0),
            udma_med,
            udma_gbps,
            l2_med,
            l2_gbps,
            diff_udma,
            diff_l2,
            canary_bad,
            uflags,
            max_cpu_rel
        );
        if diff_udma != 0 || diff_l2 != 0 || canary_bad != 0 || (uflags & 0x7) != 0 || (uflags & 0x8) == 0 || max_cpu_rel > 0.00055 {
            println!("    FAIL on {}!", sh.label);
            any_fail = true;
        }
    }

    let (cl_udma_med, cl_l2_med) = {
        let total_clusters = 2048usize;
        let rows_per_cl = 128usize;
        let n_clusters = 32usize;
        let total_rows = total_clusters * rows_per_cl;
        let cols = 256usize;
        let (sc_off, _total, stride, _full_wbytes) = q8_g32_layout(total_rows, cols);
        let active_wbytes = n_clusters * rows_per_cl * (cols + cols / 16);

        let mut emb = MappedRpcBuf::alloc(rpc, handle, stride)?;
        {
            let slice = emb.as_mut_slice();
            let block_rows = 16 * rows_per_cl;
            let block_q = block_rows * cols;
            let block_s = block_rows * (cols / 32) * 2;
            let mut s = 0xC300_1234_5678_9ABCu64;
            let mut next_u64 = || -> u64 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            };
            let mut i = 0usize;
            while i + 8 <= block_q {
                slice[i..i + 8].copy_from_slice(&next_u64().to_le_bytes());
                i += 8;
            }
            for g in 0..(block_s / 2) {
                let h = scale_lut[(next_u64() & 0xFF) as usize];
                slice[sc_off + g * 2..sc_off + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
            for b in 1..(total_clusters / 16) {
                let q_dst = b * block_q;
                slice.copy_within(0..block_q, q_dst);
                slice[q_dst] = slice[q_dst].wrapping_add(b as u8);
                let s_dst = sc_off + b * block_s;
                slice.copy_within(sc_off..sc_off + block_s, s_dst);
            }
        }
        emb.sync_to_dsp(handle)?;

        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.19).sin() * 0.72 + (i as f32 * 0.043).cos() * 0.31).collect();
        let make_cids = |seed: usize| -> Vec<u32> {
            (0..n_clusters)
                .map(|j| ((seed * 37 + j * 61 + 13) % total_clusters) as u32)
                .collect()
        };

        let cids0 = make_cids(0);
        let out_rows = n_clusters * rows_per_cl;
        let mut y_ref = vec![0.0f32; out_rows];
        let mut y_l2 = vec![0.0f32; out_rows];
        let mut y_udma = vec![0.0f32; out_rows];
        let st_ref = invoke_q8_bench_call(rpc, handle, 5, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 0, n_clusters, total_clusters, 0, 0, &x, &cids0, &mut y_ref)?;
        let st_l2 = invoke_q8_bench_call(rpc, handle, 3, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 0, n_clusters, total_clusters, 0, 0, &x, &cids0, &mut y_l2)?;
        let st_udma = invoke_q8_bench_call(rpc, handle, 4, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 1, n_clusters, total_clusters, 0, 0, &x, &cids0, &mut y_udma)?;

        let diff_l2 = count_diff_bits(&y_l2, &y_ref);
        let diff_udma = count_diff_bits(&y_udma, &y_ref);
        let mut canary_bad = st_ref[4] + st_l2[4] + st_udma[4];
        let mut uflags = (st_udma[3] >> 32) as u32;

        for w in 0..2usize {
            let cu = make_cids(100 + 2 * w);
            let cl = make_cids(100 + 2 * w + 1);
            let _ = invoke_q8_bench_call(rpc, handle, 4, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 1, n_clusters, total_clusters, 0, 0, &x, &cu, &mut y_udma)?;
            let _ = invoke_q8_bench_call(rpc, handle, 3, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 0, n_clusters, total_clusters, 0, 0, &x, &cl, &mut y_l2)?;
        }

        let mut udma_ms_samples = Vec::with_capacity(SAMPLES);
        let mut l2_ms_samples = Vec::with_capacity(SAMPLES);
        for k in 0..SAMPLES {
            let cu = make_cids(200 + 2 * k);
            let cl = make_cids(200 + 2 * k + 1);
            let (st_u, st_l) = if (k & 1) == 0 {
                let u = invoke_q8_bench_call(rpc, handle, 4, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 1, n_clusters, total_clusters, 0, 0, &x, &cu, &mut y_udma)?;
                let l = invoke_q8_bench_call(rpc, handle, 3, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 0, n_clusters, total_clusters, 0, 0, &x, &cl, &mut y_l2)?;
                (u, l)
            } else {
                let l = invoke_q8_bench_call(rpc, handle, 3, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 0, n_clusters, total_clusters, 0, 0, &x, &cl, &mut y_l2)?;
                let u = invoke_q8_bench_call(rpc, handle, 4, rows_per_cl, cols, emb.va_u32(), sc_off, stride, 1, 1, 1, n_clusters, total_clusters, 0, 0, &x, &cu, &mut y_udma)?;
                (u, l)
            };
            canary_bad += st_u[4] + st_l[4];
            uflags |= (st_u[3] >> 32) as u32;
            udma_ms_samples.push(st_u[1] as f64 / UTIMER_HZ * 1e3);
            l2_ms_samples.push(st_l[1] as f64 / UTIMER_HZ * 1e3);
        }

        let u_med = median_f64(&mut udma_ms_samples);
        let l_med = median_f64(&mut l2_ms_samples);
        let u_gbps = (active_wbytes as f64) / (u_med * 1e-3) / 1e9;
        let l_gbps = (active_wbytes as f64) / (l_med * 1e-3) / 1e9;
        println!(
            "  {:<14} [32x128x256] {:6.1}KB tbl={:4.0}MB | UDMA={:6.4}ms ({:5.2} GB/s) | l2={:6.4}ms ({:5.2} GB/s) | diff={}/{} can={} ufl=0x{:x}",
            "g4_clust_head",
            active_wbytes as f64 / 1024.0,
            stride as f64 / (1024.0 * 1024.0),
            u_med,
            u_gbps,
            l_med,
            l_gbps,
            diff_udma,
            diff_l2,
            canary_bad,
            uflags
        );
        if diff_udma != 0 || diff_l2 != 0 || canary_bad != 0 || (uflags & 0x7) != 0 || (uflags & 0x8) == 0 {
            println!("    FAIL on g4_clust_head!");
            any_fail = true;
        }
        (u_med, l_med)
    };

    println!("\n--- Part 2c: Activation Q8 Quantization Overhead Probe (quant_each=1 - quant_each=0) ---");
    for &(label, rows, cols) in &[("quant_256", 2048usize, 256usize), ("quant_2048", 2048usize, 2048usize)] {
        let (sc_off, _t, stride, _) = q8_g32_layout(rows, cols);
        let num_pool = MIN_POOL_BYTES.div_ceil(stride).max(4);
        let mut pool = MappedRpcBuf::alloc(rpc, handle, num_pool * stride)?;
        fill_q8_matrix_blob(&mut pool.as_mut_slice()[0..stride], rows, cols, 0xD400, &scale_lut, false);
        pool.sync_to_dsp(handle)?;
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).sin() * 0.7).collect();
        let mut y = vec![0.0f32; rows];
        let mut q0_ms = Vec::with_capacity(SAMPLES);
        let mut q1_ms = Vec::with_capacity(SAMPLES);
        for k in 0..SAMPLES {
            let s0 = (2 * k) % num_pool;
            let s1 = (2 * k + 1) % num_pool;
            let st0 = invoke_q8_bench_call(rpc, handle, 1, rows, cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, s0, 0, &x, &[], &mut y)?;
            let st1 = invoke_q8_bench_call(rpc, handle, 1, rows, cols, pool.va_u32(), sc_off, stride, num_pool, 1, 1, 0, 0, s1, 1, &x, &[], &mut y)?;
            q0_ms.push(st0[1] as f64 / UTIMER_HZ * 1e3);
            q1_ms.push(st1[1] as f64 / UTIMER_HZ * 1e3);
        }
        let m0 = median_f64(&mut q0_ms);
        let m1 = median_f64(&mut q1_ms);
        println!("  {:<14} [{:4}x{:<4}] q0={:.4}ms q1={:.4}ms -> quant_delta={:+.4}ms ({:+.1} us)", label, rows, cols, m0, m1, m1 - m0, (m1 - m0) * 1e3);
    }

    println!("\n--- Part 3: Summed 3-Token Draft Matrix Estimates (from measured medians) ---");
    let get = |r: usize, c: usize| -> (f64, f64, f64) {
        let v = &res_map[&(r, c)];
        (v.udma_ms, v.l2_ms, v.udma_ms.min(v.l2_ms))
    };

    let sum_g4 = |name: &str, pre_cols: usize, post_rows: usize| {
        let (pre_u, pre_l, pre_b) = get(256, pre_cols);
        let (qs_u, qs_l, qs_b) = get(1024, 256);
        let (os_u, os_l, os_b) = get(256, 1024);
        let (qf_u, qf_l, qf_b) = get(2048, 256);
        let (of_u, of_l, of_b) = get(256, 2048);
        let (post_u, post_l, post_b) = get(post_rows, 256);
        let (h4k_u, h4k_l, h4k_b) = get(4096, 256);
        let cl_b = cl_udma_med.min(cl_l2_med);

        let tok_u = pre_u + 3.0 * qs_u + 3.0 * os_u + 10.0 * qf_u + 5.0 * of_u + cl_udma_med;
        let tok_l = pre_l + 3.0 * qs_l + 3.0 * os_l + 10.0 * qf_l + 5.0 * of_l + cl_l2_med;
        let tok_b = pre_b + 3.0 * qs_b + 3.0 * os_b + 10.0 * qf_b + 5.0 * of_b + cl_b;

        let k3_exact_u = 3.0 * tok_u + 2.0 * post_u;
        let k3_exact_l = 3.0 * tok_l + 2.0 * post_l;
        let k3_exact_b = 3.0 * tok_b + 2.0 * post_b;

        let k3_full_u = 3.0 * (tok_u + post_u);
        let k3_full_l = 3.0 * (tok_l + post_l);
        let k3_full_b = 3.0 * (tok_b + post_b);

        let k3_contig_u = k3_exact_u + 3.0 * (h4k_u - cl_udma_med);
        let k3_contig_l = k3_exact_l + 3.0 * (h4k_l - cl_l2_med);
        let k3_contig_b = k3_exact_b + 3.0 * (h4k_b - cl_b);

        println!(
            "  {name:<16} 3-tok (2x post, clustered head): UDMA={k3_exact_u:.3}ms | l2={k3_exact_l:.3}ms | best={k3_exact_b:.3}ms"
        );
        println!(
            "  {name:<16} 3-tok (3x post, clustered head): UDMA={k3_full_u:.3}ms | l2={k3_full_l:.3}ms | best={k3_full_b:.3}ms"
        );
        println!(
            "  {name:<16} 3-tok (2x post, contig 4096 head): UDMA={k3_contig_u:.3}ms | l2={k3_contig_l:.3}ms | best={k3_contig_b:.3}ms"
        );
    };
    sum_g4("Gemma4-E2B", 3072, 1536);
    sum_g4("Gemma4-E4B", 5120, 2560);

    {
        let (fc_u, fc_l, fc_b) = get(2048, 4096);
        let (q_u, q_l, q_b) = get(4096, 2048);
        let (kv_u, kv_l, kv_b) = get(512, 2048);
        let (o_u, o_l, o_b) = get(2048, 2048);
        let (gu_u, gu_l, gu_b) = get(6144, 2048);
        let (dn_u, dn_l, dn_b) = get(2048, 6144);
        let tok_u = fc_u + q_u + 2.0 * kv_u + o_u + 2.0 * gu_u + dn_u;
        let tok_l = fc_l + q_l + 2.0 * kv_l + o_l + 2.0 * gu_l + dn_l;
        let tok_b = fc_b + q_b + 2.0 * kv_b + o_b + 2.0 * gu_b + dn_b;
        let cmt_u = fc_u + 2.0 * kv_u;
        let cmt_l = fc_l + 2.0 * kv_l;
        let cmt_b = fc_b + 2.0 * kv_b;
        println!(
            "  {:<16} 3-tok Q8 trunk (excl Q4 64K head): UDMA={:.3}ms | l2={:.3}ms | best={:.3}ms (1-tok={:.3}ms, 1-pair commit fc+kv={:.3}/{:.3}/{:.3}ms)",
            "Qwen3.5-2B",
            3.0 * tok_u,
            3.0 * tok_l,
            3.0 * tok_b,
            tok_b,
            cmt_u,
            cmt_l,
            cmt_b
        );
    }

    if any_fail {
        return Err("Q8_G32 gate verification FAILED".into());
    }
    println!("\nALL Q8_G32 gate checks passed (0 diff_bits, 0 canary errors, UDMA clean).");
    Ok(())
}

