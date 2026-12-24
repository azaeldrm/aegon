//! Reading missed experts from flash into cache slots, and flushing them for the DSP.

use super::*;

#[inline]
pub(crate) fn stripe_expert_slot_in_place(dst: &mut [u8], spec: ExpertStripeSpec) {
    if spec.exp_fmt != EXP_FMT_Q4_STRIPE && spec.exp_fmt != EXP_FMT_Q3_STRIPE {
        return;
    }
    let g_off = 0usize;
    let u_off = spec.gate_bytes;
    let d_off = u_off + spec.up_bytes;
    if spec.exp_fmt == EXP_FMT_Q3_STRIPE {
        crate::q3_stripe_rearrange_in_place(&mut dst[g_off..g_off + spec.gate_bytes], spec.inter, spec.hs);
        crate::q3_stripe_rearrange_in_place(&mut dst[u_off..u_off + spec.up_bytes], spec.inter, spec.hs);
    } else {
        crate::q4_stripe_rearrange_in_place(&mut dst[g_off..g_off + spec.gate_bytes], spec.inter, spec.hs);
        crate::q4_stripe_rearrange_in_place(&mut dst[u_off..u_off + spec.up_bytes], spec.inter, spec.hs);
    }
    let dn_fmt = if spec.down_fmt >= EXP_FMT_Q4_STRIPE { spec.down_fmt } else { spec.exp_fmt };
    if dn_fmt == EXP_FMT_Q3_STRIPE {
        crate::q3_stripe_rearrange_in_place(&mut dst[d_off..d_off + spec.down_bytes], spec.hs, spec.inter);
    } else if dn_fmt == EXP_FMT_Q4_STRIPE {
        crate::q4_stripe_rearrange_in_place(&mut dst[d_off..d_off + spec.down_bytes], spec.hs, spec.inter);
    }
}

/// Guard every load site against writing an oversized expert into a smaller size-class slot.
#[inline]
pub(super) fn validate_slot_payload_fits(
    payload_bytes: usize,
    slot_stride: usize,
    ctx: &str,
) -> Result<(), String> {
    debug_assert!(
        payload_bytes <= slot_stride,
        "{ctx}: expert payload ({payload_bytes} B) exceeds destination slot stride ({slot_stride} B)"
    );
    if payload_bytes > slot_stride {
        return Err(format!(
            "{ctx}: expert payload ({payload_bytes} B) exceeds destination slot stride ({slot_stride} B)"
        ));
    }
    Ok(())
}

/// Flush newly filled miss slots through FastRPC Method 6 in chunks of <= 16 buffers
/// (respecting the FastRPC `n_in + n_out <= 16` limit when `top_k == 16` overflows Method 9/15).
#[allow(dead_code)]
pub(crate) fn sync_miss_ptrs_fastrpc(
    rpc: &FastRpc,
    dsp_handle: u64,
    miss_ptrs: &[usize],
    sync_len: usize,
) -> Result<(), String> {
    for chunk in miss_ptrs.chunks(16) {
        let mut args: Vec<RemoteArg> = chunk
            .iter()
            .map(|&p| RemoteArg {
                buf: RemoteBuf {
                    pv: p as *mut c_void,
                    n_len: sync_len,
                },
            })
            .collect();
        rpc.invoke(dsp_handle, 6, args.len() as u32, 0, &mut args)?;
    }
    Ok(())
}

/// Per-slot variant of [`sync_miss_ptrs_fastrpc`] so Method 6 never passes an oversized
/// `n_len` for a small-pool slot when mixed with a large-pool miss in the same layer.
pub(crate) fn sync_miss_ptrs_fastrpc_per_slot(
    rpc: &FastRpc,
    dsp_handle: u64,
    miss_ptrs: &[usize],
    miss_sync_lens: &[usize],
) -> Result<(), String> {
    debug_assert_eq!(miss_ptrs.len(), miss_sync_lens.len());
    if miss_ptrs.len() != miss_sync_lens.len() {
        return Err(format!(
            "sync_miss_ptrs_fastrpc_per_slot length mismatch: {} ptrs vs {} lens",
            miss_ptrs.len(),
            miss_sync_lens.len()
        ));
    }
    let mut off = 0usize;
    while off < miss_ptrs.len() {
        let end = (off + 16).min(miss_ptrs.len());
        let mut args: Vec<RemoteArg> = miss_ptrs[off..end]
            .iter()
            .zip(&miss_sync_lens[off..end])
            .map(|(&p, &len)| RemoteArg {
                buf: RemoteBuf {
                    pv: p as *mut c_void,
                    n_len: len,
                },
            })
            .collect();
        rpc.invoke(dsp_handle, 6, args.len() as u32, 0, &mut args)?;
        off = end;
    }
    Ok(())
}

#[inline]
fn zero_hvx_tail_addr(dst_addr: usize, payload_bytes: usize, slot_stride: usize) {
    let tail_end = (payload_bytes + 128).min(slot_stride);
    if payload_bytes < tail_end {
        unsafe {
            let dst = std::slice::from_raw_parts_mut(dst_addr as *mut u8, slot_stride);
            dst[payload_bytes..tail_end].fill(0);
        }
    }
}

fn run_direct_miss_jobs(
    pool: &PrefetchPool,
    jobs: &[MissJob<'_>],
    stripe: ExpertStripeSpec,
    default_slot_stride: usize,
) -> Result<(), String> {
    let mut reqs = Vec::with_capacity(jobs.len());
    for job in jobs {
        if let MissSrc::AegonDirect {
            file,
            offset,
            payload_len,
            padded_len,
        } = &job.src
        {
            let stride = if job.slot_stride > 0 {
                job.slot_stride
            } else {
                default_slot_stride
            };
            validate_slot_payload_fits(*payload_len, stride, "direct demand miss")?;
            reqs.push(DirectReadReq {
                file: file.clone(),
                offset: *offset,
                payload_len: *payload_len,
                padded_len: *padded_len,
                dst: job.dst_addr as *mut u8,
                dst_cap: stride,
            });
        }
    }
    if !reqs.is_empty() {
        unsafe { pool.read_demand_batch(reqs) }
            .map_err(|e| format!("Hexagon direct demand miss read failed: {e}"))?;
        for job in jobs {
            if let MissSrc::AegonDirect { payload_len, .. } = &job.src {
                let stride = if job.slot_stride > 0 {
                    job.slot_stride
                } else {
                    default_slot_stride
                };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, stride)
                };
                stripe_expert_slot_in_place(dst, stripe);
                zero_hvx_tail_addr(job.dst_addr, *payload_len, stride);
            }
        }
    }
    Ok(())
}

fn run_direct_miss_jobs_opt(
    pool: &PrefetchPool,
    jobs: &[Option<MissJob<'_>>],
    stripe: ExpertStripeSpec,
    default_slot_stride: usize,
) -> Result<(), String> {
    let mut reqs = Vec::with_capacity(jobs.len());
    for job in jobs.iter().flatten() {
        if let MissSrc::AegonDirect {
            file,
            offset,
            payload_len,
            padded_len,
        } = &job.src
        {
            let stride = if job.slot_stride > 0 {
                job.slot_stride
            } else {
                default_slot_stride
            };
            validate_slot_payload_fits(*payload_len, stride, "direct batch miss")?;
            reqs.push(DirectReadReq {
                file: file.clone(),
                offset: *offset,
                payload_len: *payload_len,
                padded_len: *padded_len,
                dst: job.dst_addr as *mut u8,
                dst_cap: stride,
            });
        }
    }
    if !reqs.is_empty() {
        unsafe { pool.read_demand_batch(reqs) }
            .map_err(|e| format!("Hexagon direct batch miss read failed: {e}"))?;
        for job in jobs.iter().flatten() {
            if let MissSrc::AegonDirect { payload_len, .. } = &job.src {
                let stride = if job.slot_stride > 0 {
                    job.slot_stride
                } else {
                    default_slot_stride
                };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, stride)
                };
                stripe_expert_slot_in_place(dst, stripe);
                zero_hvx_tail_addr(job.dst_addr, *payload_len, stride);
            }
        }
    }
    Ok(())
}

#[inline]
fn run_miss_chunk(
    slice: &[MissJob<'_>],
    en: &ExpertNames,
    default_slot_stride: usize,
) -> Result<(), String> {
    let g_len = en.gate_bytes;
    let u_len = en.up_bytes;
    let d_len = en.down_bytes;
    let u_off = g_len;
    let d_off = u_off + u_len;
    let stripe = en.stripe_spec();

    // Bit i: was the i-th expert already in the file cache before we asked for it?
    let mut ram = 0u32;
    if moe_prof::on() {
        for (i, job) in slice.iter().enumerate() {
            if let MissSrc::Aegon(blob) = &job.src {
                ram |= (moe_prof::in_ram(blob.as_ptr(), blob.len()) as u32) << i;
            }
        }
    }
    for job in slice {
        match job.src {
            MissSrc::Aegon(blob) => madvise_willneed(blob.as_ptr(), blob.len()),
            MissSrc::AegonDirect { .. } => {}
            MissSrc::Gguf { gate, up, down } => {
                let gl = if g_len > 0 { gate.len().min(g_len) } else { gate.len() };
                let ul = if u_len > 0 { up.len().min(u_len) } else { up.len() };
                let dl = if d_len > 0 { down.len().min(d_len) } else { down.len() };
                madvise_willneed(gate.as_ptr(), gl);
                madvise_willneed(up.as_ptr(), ul);
                madvise_willneed(down.as_ptr(), dl);
            }
        }
    }
    for job in slice {
        let stride = if job.slot_stride > 0 {
            job.slot_stride
        } else {
            default_slot_stride
        };
        let dst = unsafe { std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, stride) };
        match job.src {
            MissSrc::Aegon(blob) => {
                let tot = blob.len();
                validate_slot_payload_fits(tot, stride, "mmap demand miss")?;
                let tail_end = (tot + 128).min(stride);
                let t = moe_prof::start();
                dst[0..tot].copy_from_slice(blob);
                stripe_expert_slot_in_place(dst, stripe);
                dst[tot..tail_end].fill(0);
                if let Some(t) = t {
                    if ram & 1 == 1 { &moe_prof::DEMAND_RAM } else { &moe_prof::DEMAND_FLASH }.add(t);
                    ram >>= 1;
                }
            }
            MissSrc::AegonDirect { .. } => {}
            MissSrc::Gguf { gate, up, down } => {
                let gl = if g_len > 0 { gate.len().min(g_len) } else { gate.len() };
                let ul = if u_len > 0 { up.len().min(u_len) } else { up.len() };
                let dl = if d_len > 0 { down.len().min(d_len) } else { down.len() };
                let eg = if g_len > 0 { g_len } else { gl };
                let eu = if u_len > 0 { u_len } else { ul };
                let ed = if d_len > 0 { d_len } else { dl };
                let u_o = if g_len > 0 { u_off } else { eg };
                let d_o = if g_len > 0 { d_off } else { eg + eu };
                let tot = d_o + ed;
                validate_slot_payload_fits(tot, stride, "gguf demand miss")?;
                let tail_end = (tot + 128).min(stride);
                dst[0..gl].copy_from_slice(&gate[..gl]);
                if gl < eg { dst[gl..eg].fill(0); }
                dst[u_o..u_o + ul].copy_from_slice(&up[..ul]);
                if ul < eu { dst[u_o + ul..u_o + eu].fill(0); }
                dst[d_o..d_o + dl].copy_from_slice(&down[..dl]);
                if dl < ed { dst[d_o + dl..d_o + ed].fill(0); }
                stripe_expert_slot_in_place(dst, stripe);
                dst[tot..tail_end].fill(0);
            }
        }
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn run_miss_jobs(jobs: &[MissJob<'_>], en: &ExpertNames, slot_stride: usize) {
    run_miss_jobs_dio(jobs, en, slot_stride, None)
        .expect("run_miss_jobs failed");
}

pub(crate) fn run_miss_jobs_dio(
    jobs: &[MissJob<'_>],
    en: &ExpertNames,
    slot_stride: usize,
    dio_pool: Option<&PrefetchPool>,
) -> Result<(), String> {
    let n_misses = jobs.len();
    if n_misses == 0 {
        return Ok(());
    }
    let direct_cnt = jobs
        .iter()
        .filter(|j| matches!(j.src, MissSrc::AegonDirect { .. }))
        .count();
    let non_direct_cnt = n_misses - direct_cnt;
    if direct_cnt > 0 {
        let Some(pool) = dio_pool else {
            return Err("AegonDirect miss job requires an active DirectIO PrefetchPool".into());
        };
        run_direct_miss_jobs(pool, jobs, en.stripe_spec(), slot_stride)?;
        if non_direct_cnt == 0 {
            return Ok(());
        }
    }
    if non_direct_cnt >= 2 {
        let n_thr = non_direct_cnt.min(4);
        let chunk = (n_misses + n_thr - 1) / n_thr;
        std::thread::scope(|s| -> Result<(), String> {
            let mut chunks = jobs.chunks(chunk);
            let first = chunks.next().unwrap();
            let handles: Vec<_> = chunks
                .map(|slice| s.spawn(move || run_miss_chunk(slice, en, slot_stride)))
                .collect();
            let mut res = run_miss_chunk(first, en, slot_stride);
            for h in handles {
                let r = h
                    .join()
                    .map_err(|_| "miss loader worker thread panicked".to_string())?;
                if res.is_ok() {
                    res = r;
                }
            }
            res
        })?;
    } else {
        run_miss_chunk(jobs, en, slot_stride)?;
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn run_miss_jobs_in_scope<'scope, 'a>(
    s: &'scope std::thread::Scope<'scope, 'a>,
    jobs: &'a [MissJob<'a>],
    en: &'a ExpertNames,
    slot_stride: usize,
) {
    run_miss_jobs_in_scope_dio(s, jobs, en, slot_stride, None)
        .expect("run_miss_jobs_in_scope failed");
}

pub(crate) fn run_miss_jobs_in_scope_dio<'scope, 'a>(
    s: &'scope std::thread::Scope<'scope, 'a>,
    jobs: &'a [MissJob<'a>],
    en: &'a ExpertNames,
    slot_stride: usize,
    dio_pool: Option<&PrefetchPool>,
) -> Result<(), String> {
    let n_misses = jobs.len();
    if n_misses == 0 {
        return Ok(());
    }
    let direct_cnt = jobs
        .iter()
        .filter(|j| matches!(j.src, MissSrc::AegonDirect { .. }))
        .count();
    let non_direct_cnt = n_misses - direct_cnt;
    if direct_cnt > 0 {
        let Some(pool) = dio_pool else {
            return Err("AegonDirect miss job requires an active DirectIO PrefetchPool".into());
        };
        run_direct_miss_jobs(pool, jobs, en.stripe_spec(), slot_stride)?;
        if non_direct_cnt == 0 {
            return Ok(());
        }
    }
    if non_direct_cnt >= 2 {
        let n_thr = non_direct_cnt.min(4);
        let chunk = (n_misses + n_thr - 1) / n_thr;
        let mut chunks = jobs.chunks(chunk);
        let first = chunks.next().unwrap();
        let handles: Vec<_> = chunks
            .map(|slice| s.spawn(move || run_miss_chunk(slice, en, slot_stride)))
            .collect();
        let mut res = run_miss_chunk(first, en, slot_stride);
        for h in handles {
            let r = h
                .join()
                .map_err(|_| "miss loader worker thread panicked".to_string())?;
            if res.is_ok() {
                res = r;
            }
        }
        res?;
    } else {
        run_miss_chunk(jobs, en, slot_stride)?;
    }
    Ok(())
}

fn run_miss_chunk_opt(
    slice: &[Option<MissJob<'_>>],
    en: &ExpertNames,
    default_slot_stride: usize,
) -> Result<(), String> {
    let g_len = en.gate_bytes;
    let u_len = en.up_bytes;
    let d_len = en.down_bytes;
    let u_off = g_len;
    let d_off = u_off + u_len;
    let stripe = en.stripe_spec();

    for job in slice.iter().flatten() {
        match job.src {
            MissSrc::Aegon(blob) => madvise_willneed(blob.as_ptr(), blob.len()),
            MissSrc::AegonDirect { .. } => {}
            MissSrc::Gguf { gate, up, down } => {
                let gl = if g_len > 0 { gate.len().min(g_len) } else { gate.len() };
                let ul = if u_len > 0 { up.len().min(u_len) } else { up.len() };
                let dl = if d_len > 0 { down.len().min(d_len) } else { down.len() };
                madvise_willneed(gate.as_ptr(), gl);
                madvise_willneed(up.as_ptr(), ul);
                madvise_willneed(down.as_ptr(), dl);
            }
        }
    }
    for job in slice.iter().flatten() {
        let stride = if job.slot_stride > 0 {
            job.slot_stride
        } else {
            default_slot_stride
        };
        let dst = unsafe { std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, stride) };
        match job.src {
            MissSrc::Aegon(blob) => {
                let tot = blob.len();
                validate_slot_payload_fits(tot, stride, "mmap batch miss")?;
                let tail_end = (tot + 128).min(stride);
                dst[0..tot].copy_from_slice(blob);
                stripe_expert_slot_in_place(dst, stripe);
                dst[tot..tail_end].fill(0);
            }
            MissSrc::AegonDirect { .. } => {}
            MissSrc::Gguf { gate, up, down } => {
                let gl = if g_len > 0 { gate.len().min(g_len) } else { gate.len() };
                let ul = if u_len > 0 { up.len().min(u_len) } else { up.len() };
                let dl = if d_len > 0 { down.len().min(d_len) } else { down.len() };
                let eg = if g_len > 0 { g_len } else { gl };
                let eu = if u_len > 0 { u_len } else { ul };
                let ed = if d_len > 0 { d_len } else { dl };
                let u_o = if g_len > 0 { u_off } else { eg };
                let d_o = if g_len > 0 { d_off } else { eg + eu };
                let tot = d_o + ed;
                validate_slot_payload_fits(tot, stride, "gguf batch miss")?;
                let tail_end = (tot + 128).min(stride);
                dst[0..gl].copy_from_slice(&gate[..gl]);
                if gl < eg { dst[gl..eg].fill(0); }
                dst[u_o..u_o + ul].copy_from_slice(&up[..ul]);
                if ul < eu { dst[u_o + ul..u_o + eu].fill(0); }
                dst[d_o..d_o + dl].copy_from_slice(&down[..dl]);
                if dl < ed { dst[d_o + dl..d_o + ed].fill(0); }
                stripe_expert_slot_in_place(dst, stripe);
                dst[tot..tail_end].fill(0);
            }
        }
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn run_miss_jobs_opt(jobs: &[Option<MissJob<'_>>], en: &ExpertNames, slot_stride: usize) {
    run_miss_jobs_opt_dio(jobs, en, slot_stride, None)
        .expect("run_miss_jobs_opt failed");
}

pub(crate) fn run_miss_jobs_opt_dio(
    jobs: &[Option<MissJob<'_>>],
    en: &ExpertNames,
    slot_stride: usize,
    dio_pool: Option<&PrefetchPool>,
) -> Result<(), String> {
    let active = jobs.iter().filter(|j| j.is_some()).count();
    if active == 0 {
        return Ok(());
    }
    let direct_cnt = jobs
        .iter()
        .flatten()
        .filter(|j| matches!(j.src, MissSrc::AegonDirect { .. }))
        .count();
    let non_direct_cnt = active - direct_cnt;
    if direct_cnt > 0 {
        let Some(pool) = dio_pool else {
            return Err("AegonDirect batch miss job requires an active DirectIO PrefetchPool".into());
        };
        run_direct_miss_jobs_opt(pool, jobs, en.stripe_spec(), slot_stride)?;
        if non_direct_cnt == 0 {
            return Ok(());
        }
    }
    if non_direct_cnt >= 2 {
        let n_thr = non_direct_cnt.min(4);
        let chunk = (jobs.len() + n_thr - 1) / n_thr;
        std::thread::scope(|s| -> Result<(), String> {
            let mut chunks = jobs.chunks(chunk);
            let first = chunks.next().unwrap();
            let handles: Vec<_> = chunks
                .map(|slice| s.spawn(move || run_miss_chunk_opt(slice, en, slot_stride)))
                .collect();
            let mut res = run_miss_chunk_opt(first, en, slot_stride);
            for h in handles {
                let r = h
                    .join()
                    .map_err(|_| "batch miss loader worker thread panicked".to_string())?;
                if res.is_ok() {
                    res = r;
                }
            }
            res
        })?;
    } else {
        run_miss_chunk_opt(jobs, en, slot_stride)?;
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn run_miss_jobs_opt_in_scope<'scope, 'a>(
    s: &'scope std::thread::Scope<'scope, 'a>,
    jobs: &'a [Option<MissJob<'a>>],
    en: &'a ExpertNames,
    slot_stride: usize,
) {
    run_miss_jobs_opt_in_scope_dio(s, jobs, en, slot_stride, None)
        .expect("run_miss_jobs_opt_in_scope failed");
}

pub(crate) fn run_miss_jobs_opt_in_scope_dio<'scope, 'a>(
    s: &'scope std::thread::Scope<'scope, 'a>,
    jobs: &'a [Option<MissJob<'a>>],
    en: &'a ExpertNames,
    slot_stride: usize,
    dio_pool: Option<&PrefetchPool>,
) -> Result<(), String> {
    let active = jobs.iter().filter(|j| j.is_some()).count();
    if active == 0 {
        return Ok(());
    }
    let direct_cnt = jobs
        .iter()
        .flatten()
        .filter(|j| matches!(j.src, MissSrc::AegonDirect { .. }))
        .count();
    let non_direct_cnt = active - direct_cnt;
    if direct_cnt > 0 {
        let Some(pool) = dio_pool else {
            return Err("AegonDirect batch miss job requires an active DirectIO PrefetchPool".into());
        };
        run_direct_miss_jobs_opt(pool, jobs, en.stripe_spec(), slot_stride)?;
        if non_direct_cnt == 0 {
            return Ok(());
        }
    }
    if non_direct_cnt >= 2 {
        let n_thr = non_direct_cnt.min(4);
        let chunk = (jobs.len() + n_thr - 1) / n_thr;
        let mut chunks = jobs.chunks(chunk);
        let first = chunks.next().unwrap();
        let handles: Vec<_> = chunks
            .map(|slice| s.spawn(move || run_miss_chunk_opt(slice, en, slot_stride)))
            .collect();
        let mut res = run_miss_chunk_opt(first, en, slot_stride);
        for h in handles {
            let r = h
                .join()
                .map_err(|_| "batch miss loader worker thread panicked".to_string())?;
            if res.is_ok() {
                res = r;
            }
        }
        res?;
    } else {
        run_miss_chunk_opt(jobs, en, slot_stride)?;
    }
    Ok(())
}
