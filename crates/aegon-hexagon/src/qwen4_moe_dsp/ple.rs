use super::*;

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4MoePleState {
    pub prev_tokens: [u32; 2],
    pub conv_hist: Vec<f32>,
    pub ring_pos: usize,
    pub state_len: usize,
    pub dilation: usize,
}

pub(super) fn ngram_rows(cfg: &Qwen4MoeConfig, token_id: u32, prev: [u32; 2]) -> impl Iterator<Item = usize> + '_ {
    let m = &cfg.ple_layer_multipliers;
    let bi = (token_id as u64).wrapping_mul(m[0]) ^ (prev[1] as u64).wrapping_mul(m[1]);
    let tri = bi ^ (prev[0] as u64).wrapping_mul(m[2]);
    let per = cfg.ple_heads_per_ngram;
    (0..2 * per).map(move |h| {
        let mix = if h < per { bi } else { tri };
        (mix % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h]) as usize
    })
}

pub(super) fn next_prev_tokens(cfg: &Qwen4MoeConfig, token_id: u32, prev: [u32; 2]) -> [u32; 2] {
    if token_id == cfg.ple_eos_token_id { [cfg.ple_eos_token_id; 2] } else { [prev[1], token_id] }
}

pub(super) type PleState = Qwen4MoePleState;

pub(super) struct NgramPrep {
    pub(super) key_n: Vec<f32>,
    pub(super) val: Vec<f32>,
    pub(super) emb: Vec<f32>,
}

fn lookup_ngram_emb_rows(
    weights: &WeightSource,
    pool: &CpuPool,
    rows: &[usize],
    head_dim: usize,
    emb_out: &mut [f32],
) -> Result<(), String> {
    let order: Vec<usize> = if rows.len() >= 16 {
        let mut o: Vec<usize> = (0..rows.len()).collect();
        o.sort_unstable_by_key(|&i| rows[i]);
        o
    } else {
        Vec::new()
    };
    if rows.len() >= 2 && pool.num_threads() > 1 {
        struct LookupCtx<'a> {
            weights: &'a WeightSource,
            rows: &'a [usize],
            order: &'a [usize],
            head_dim: usize,
            emb_ptr: *mut f32,
            err: Mutex<Option<String>>,
        }
        fn lookup_worker(tid: usize, nt: usize, ctx_ptr: usize) {
            // SAFETY: `ctx_ptr` points to `LookupCtx` on the caller stack for `dispatch`.
            let ctx = unsafe { &*(ctx_ptr as *const LookupCtx<'_>) };
            let n = ctx.rows.len();
            let (start, end, step) = if !ctx.order.is_empty() {
                let chunk = n.div_ceil(nt);
                let s = (tid * chunk).min(n);
                let e = (s + chunk).min(n);
                (s, e, 1)
            } else {
                (tid, n, nt)
            };
            let mut k = start;
            while k < end {
                let h = if !ctx.order.is_empty() { ctx.order[k] } else { k };
                // SAFETY: each `h` is handled by one worker, so slices in `emb_out` are disjoint.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(ctx.emb_ptr.add(h * ctx.head_dim), ctx.head_dim)
                };
                if let Err(e) =
                    ctx.weights
                        .lookup_row_f32("per_layer_token_embd.weight", ctx.rows[h], dst)
                {
                    let mut g = ctx.err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                    return;
                }
                k += step;
            }
        }
        let ctx = LookupCtx {
            weights,
            rows,
            order: &order,
            head_dim,
            emb_ptr: emb_out.as_mut_ptr(),
            err: Mutex::new(None),
        };
        pool.dispatch(&ctx, lookup_worker);
        if let Some(e) = ctx.err.into_inner().unwrap() {
            return Err(e);
        }
    } else if !order.is_empty() {
        for &h in &order {
            let dst = &mut emb_out[h * head_dim..(h + 1) * head_dim];
            weights.lookup_row_f32("per_layer_token_embd.weight", rows[h], dst)?;
        }
    } else {
        for (&row, e) in rows.iter().zip(emb_out.chunks_exact_mut(head_dim)) {
            weights.lookup_row_f32("per_layer_token_embd.weight", row, e)?;
        }
    }
    Ok(())
}

fn lookup_ngram_emb(
    model: &Qwen4MoeHexagonModel,
    pool: &CpuPool,
    token_id: u32,
    prev: [u32; 2],
) -> Result<Vec<f32>, String> {
    let cfg = &model.cfg;
    let rows: Vec<usize> = ngram_rows(cfg, token_id, prev).collect();
    let mut emb = vec![0.0f32; cfg.ple_embed_dim()];
    lookup_ngram_emb_rows(&model.weights, pool, &rows, cfg.ple_head_dim, &mut emb)?;
    Ok(emb)
}

fn quantize_batch_pool(
    pool: &CpuPool,
    embs: &[f32],
    batch: usize,
    emb_dim: usize,
    had: u32,
    rot_out: Option<&mut [f32]>,
    q_out: &mut [i8],
    sc_out: &mut [f32],
    sum_out: &mut [i32],
) {
    let n_groups = emb_dim / 32;
    if batch >= 2 && pool.num_threads() > 1 {
        struct QuantCtx {
            embs_ptr: *const f32,
            rot_ptr: *mut f32,
            q_ptr: *mut i8,
            sc_ptr: *mut f32,
            sum_ptr: *mut i32,
            batch: usize,
            emb_dim: usize,
            n_groups: usize,
            had: u32,
        }
        fn quant_worker(tid: usize, nt: usize, ctx_ptr: usize) {
            // SAFETY: `ctx_ptr` points to `QuantCtx` on the caller stack for `dispatch`.
            let ctx = unsafe { &*(ctx_ptr as *const QuantCtx) };
            let mut t = tid;
            while t < ctx.batch {
                // SAFETY: each `t` is handled by one worker, so per-token slices are disjoint.
                unsafe {
                    let src = std::slice::from_raw_parts(
                        ctx.embs_ptr.add(t * ctx.emb_dim),
                        ctx.emb_dim,
                    );
                    let q = std::slice::from_raw_parts_mut(
                        ctx.q_ptr.add(t * ctx.emb_dim),
                        ctx.emb_dim,
                    );
                    let sc = std::slice::from_raw_parts_mut(
                        ctx.sc_ptr.add(t * ctx.n_groups),
                        ctx.n_groups,
                    );
                    let sum = std::slice::from_raw_parts_mut(
                        ctx.sum_ptr.add(t * ctx.n_groups),
                        ctx.n_groups,
                    );
                    if ctx.had > 0 {
                        let rot = std::slice::from_raw_parts_mut(
                            ctx.rot_ptr.add(t * ctx.emb_dim),
                            ctx.emb_dim,
                        );
                        rot.copy_from_slice(src);
                        aegon_core::quant::fwht_inplace(rot, ctx.had);
                        quantize_act_q8_g32(rot, q, sc, sum);
                    } else {
                        quantize_act_q8_g32(src, q, sc, sum);
                    }
                }
                t += nt;
            }
        }
        let rot_ptr = rot_out.map_or(std::ptr::null_mut(), |r| r.as_mut_ptr());
        let ctx = QuantCtx {
            embs_ptr: embs.as_ptr(),
            rot_ptr,
            q_ptr: q_out.as_mut_ptr(),
            sc_ptr: sc_out.as_mut_ptr(),
            sum_ptr: sum_out.as_mut_ptr(),
            batch,
            emb_dim,
            n_groups,
            had,
        };
        pool.dispatch(&ctx, quant_worker);
    } else if let Some(rot_all) = rot_out {
        for t in 0..batch {
            let e_off = t * emb_dim;
            let g_off = t * n_groups;
            let rot = &mut rot_all[e_off..e_off + emb_dim];
            rot.copy_from_slice(&embs[e_off..e_off + emb_dim]);
            aegon_core::quant::fwht_inplace(rot, had);
            quantize_act_q8_g32(
                rot,
                &mut q_out[e_off..e_off + emb_dim],
                &mut sc_out[g_off..g_off + n_groups],
                &mut sum_out[g_off..g_off + n_groups],
            );
        }
    } else {
        for t in 0..batch {
            let e_off = t * emb_dim;
            let g_off = t * n_groups;
            quantize_act_q8_g32(
                &embs[e_off..e_off + emb_dim],
                &mut q_out[e_off..e_off + emb_dim],
                &mut sc_out[g_off..g_off + n_groups],
                &mut sum_out[g_off..g_off + n_groups],
            );
        }
    }
}

fn group_rmsnorm_batch_pool(
    pool: &CpuPool,
    keys: &[f32],
    norm_key: &[f32],
    batch: usize,
    hc_hs: usize,
    hs: usize,
    eps: f32,
    keys_n: &mut [f32],
) {
    if batch >= 2 && pool.num_threads() > 1 {
        struct NormCtx<'a> {
            keys_ptr: *const f32,
            norm_key: &'a [f32],
            keys_n_ptr: *mut f32,
            batch: usize,
            hc_hs: usize,
            hs: usize,
            eps: f32,
        }
        fn norm_worker(tid: usize, nt: usize, ctx_ptr: usize) {
            // SAFETY: `ctx_ptr` points to `NormCtx` on the caller stack for `dispatch`.
            let ctx = unsafe { &*(ctx_ptr as *const NormCtx<'_>) };
            let mut t = tid;
            while t < ctx.batch {
                // SAFETY: each `t` is handled by one worker, so slices are disjoint.
                let src = unsafe {
                    std::slice::from_raw_parts(ctx.keys_ptr.add(t * ctx.hc_hs), ctx.hc_hs)
                };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(ctx.keys_n_ptr.add(t * ctx.hc_hs), ctx.hc_hs)
                };
                group_rmsnorm(src, ctx.norm_key, ctx.hs, ctx.eps, dst);
                t += nt;
            }
        }
        let ctx = NormCtx {
            keys_ptr: keys.as_ptr(),
            norm_key,
            keys_n_ptr: keys_n.as_mut_ptr(),
            batch,
            hc_hs,
            hs,
            eps,
        };
        pool.dispatch(&ctx, norm_worker);
    } else {
        for t in 0..batch {
            let off = t * hc_hs;
            group_rmsnorm(
                &keys[off..off + hc_hs],
                norm_key,
                hs,
                eps,
                &mut keys_n[off..off + hc_hs],
            );
        }
    }
}

impl NgramPrep {
    pub(super) fn lookup_only(
        model: &Qwen4MoeHexagonModel,
        pool: &CpuPool,
        token_id: u32,
        prev: [u32; 2],
    ) -> Result<Self, String> {
        let emb = lookup_ngram_emb(model, pool, token_id, prev)?;
        Ok(Self { key_n: Vec::new(), val: Vec::new(), emb })
    }

    pub(super) fn lookup_only_batch(
        weights: &WeightSource,
        cfg: &Qwen4MoeConfig,
        pool: &CpuPool,
        tokens: &[u32],
        prev: [u32; 2],
    ) -> Result<Vec<Self>, String> {
        let batch = tokens.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        let emb_dim = cfg.ple_embed_dim();
        let n_heads = 2 * cfg.ple_heads_per_ngram;
        let mut p = prev;
        let mut rows = Vec::with_capacity(batch * n_heads);
        for &tok in tokens {
            rows.extend(ngram_rows(cfg, tok, p));
            p = next_prev_tokens(cfg, tok, p);
        }
        let mut embs = vec![0.0f32; batch * emb_dim];
        lookup_ngram_emb_rows(weights, pool, &rows, cfg.ple_head_dim, &mut embs)?;
        let mut out = Vec::with_capacity(batch);
        for chunk in embs.chunks_exact(emb_dim) {
            out.push(Self {
                key_n: Vec::new(),
                val: Vec::new(),
                emb: chunk.to_vec(),
            });
        }
        Ok(out)
    }

    pub(super) fn new_batch_core(
        weights: &WeightSource,
        cfg: &Qwen4MoeConfig,
        pool: &CpuPool,
        ple_w: &PleLayerWeights,
        tokens: &[u32],
        prev: [u32; 2],
    ) -> Result<Vec<Self>, String> {
        let batch = tokens.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let emb_dim = cfg.ple_embed_dim();
        let n_heads = 2 * cfg.ple_heads_per_ngram;
        let n_groups = emb_dim / 32;

        let key_had = validate_host_had_log2(
            &ple_w.key_proj,
            weights.hadamard_log2(&ple_w.key_proj),
            emb_dim,
        )?;
        let val_had = validate_host_had_log2(
            &ple_w.value_proj,
            weights.hadamard_log2(&ple_w.value_proj),
            emb_dim,
        )?;
        let key_view = weights.matrix(&ple_w.key_proj)?;
        let val_view = weights.matrix(&ple_w.value_proj)?;

        let mut p = prev;
        let mut rows = Vec::with_capacity(batch * n_heads);
        for &tok in tokens {
            rows.extend(ngram_rows(cfg, tok, p));
            p = next_prev_tokens(cfg, tok, p);
        }
        let mut embs = vec![0.0f32; batch * emb_dim];
        lookup_ngram_emb_rows(weights, pool, &rows, cfg.ple_head_dim, &mut embs)?;

        let mut q_plain = Vec::new();
        let mut sc_plain = Vec::new();
        let mut sum_plain = Vec::new();
        if key_had == 0 || val_had == 0 {
            q_plain.resize(batch * emb_dim, 0i8);
            sc_plain.resize(batch * n_groups, 0.0f32);
            sum_plain.resize(batch * n_groups, 0i32);
            quantize_batch_pool(
                pool,
                &embs,
                batch,
                emb_dim,
                0,
                None,
                &mut q_plain,
                &mut sc_plain,
                &mut sum_plain,
            );
        }

        let mut keys = vec![0.0f32; batch * hc_hs];
        let mut vals = vec![0.0f32; batch * hs];
        let mut rot_buf = Vec::new();
        let mut rot_q = Vec::new();
        let mut rot_sc = Vec::new();
        let mut rot_sum = Vec::new();
        let mut cached_had = 0u32;

        let mut run_proj = |view: TensorView<'_>, had: u32, dst: &mut [f32]| {
            if had == 0 {
                aegon_cpu::kernels::gemm_view_pool(
                    pool,
                    view,
                    batch,
                    &embs,
                    &q_plain,
                    &sc_plain,
                    &sum_plain,
                    dst,
                );
            } else {
                if cached_had != had {
                    rot_buf.resize(batch * emb_dim, 0.0f32);
                    rot_q.resize(batch * emb_dim, 0i8);
                    rot_sc.resize(batch * n_groups, 0.0f32);
                    rot_sum.resize(batch * n_groups, 0i32);
                    quantize_batch_pool(
                        pool,
                        &embs,
                        batch,
                        emb_dim,
                        had,
                        Some(&mut rot_buf),
                        &mut rot_q,
                        &mut rot_sc,
                        &mut rot_sum,
                    );
                    cached_had = had;
                }
                aegon_cpu::kernels::gemm_view_pool(
                    pool,
                    view,
                    batch,
                    &rot_buf,
                    &rot_q,
                    &rot_sc,
                    &rot_sum,
                    dst,
                );
            }
        };

        run_proj(key_view, key_had, &mut keys);
        run_proj(val_view, val_had, &mut vals);

        let mut keys_n = vec![0.0f32; batch * hc_hs];
        group_rmsnorm_batch_pool(
            pool,
            &keys,
            &ple_w.norm_key,
            batch,
            hc_hs,
            hs,
            cfg.rms_norm_eps,
            &mut keys_n,
        );

        let mut out = Vec::with_capacity(batch);
        for (kn, v) in keys_n.chunks_exact(hc_hs).zip(vals.chunks_exact(hs)) {
            out.push(Self {
                key_n: kn.to_vec(),
                val: v.to_vec(),
                emb: Vec::new(),
            });
        }
        Ok(out)
    }

    pub(super) fn new_batch(
        model: &Qwen4MoeHexagonModel,
        pool: &CpuPool,
        ple_w: &PleLayerWeights,
        tokens: &[u32],
        prev: [u32; 2],
    ) -> Result<Vec<Self>, String> {
        Self::new_batch_core(&model.weights, &model.cfg, pool, ple_w, tokens, prev)
    }

    pub(super) fn new(
        model: &Qwen4MoeHexagonModel,
        pool: &CpuPool,
        ple_w: &PleLayerWeights,
        token_id: u32,
        prev: [u32; 2],
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        let (hs, hc_hs) = (cfg.hidden_size, cfg.hc_hidden_size());
        let emb = lookup_ngram_emb(model, pool, token_id, prev)?;
        let n = emb.len();
        let (mut q, mut sc, mut sum) = (vec![0i8; n], vec![0.0f32; n / 32], vec![0i32; n / 32]);
        quantize_act_q8_g32(&emb, &mut q, &mut sc, &mut sum);
        let (mut key, mut key_n, mut val) = (vec![0.0f32; hc_hs], vec![0.0f32; hc_hs], vec![0.0f32; hs]);
        let key_had = validate_host_had_log2(
            &ple_w.key_proj,
            model.weights.hadamard_log2(&ple_w.key_proj),
            n,
        )?;
        let val_had = validate_host_had_log2(
            &ple_w.value_proj,
            model.weights.hadamard_log2(&ple_w.value_proj),
            n,
        )?;
        let mut rot_buf = Vec::new();
        let mut rot_q = Vec::new();
        let mut rot_sc = Vec::new();
        let mut rot_sum = Vec::new();
        let mut gemv_had = |name: &str, had: u32, dst: &mut [f32]| -> Result<(), String> {
            let v = model.weights.matrix(name)?;
            if had == 0 {
                gemv_view_pool(pool, v, &emb, &q, &sc, &sum, dst);
            } else {
                rot_buf.clear();
                rot_buf.extend_from_slice(&emb);
                aegon_core::quant::fwht_inplace(&mut rot_buf, had);
                rot_q.resize(n, 0);
                rot_sc.resize(n / 32, 0.0);
                rot_sum.resize(n / 32, 0);
                quantize_act_q8_g32(&rot_buf, &mut rot_q, &mut rot_sc, &mut rot_sum);
                gemv_view_pool(pool, v, &rot_buf, &rot_q, &rot_sc, &rot_sum, dst);
            }
            Ok(())
        };
        gemv_had(&ple_w.key_proj, key_had, &mut key)?;
        gemv_had(&ple_w.value_proj, val_had, &mut val)?;
        group_rmsnorm(&key, &ple_w.norm_key, hs, cfg.rms_norm_eps, &mut key_n);
        Ok(Self { key_n, val, emb: Vec::new() })
    }
}

struct NgramJob {
    seq: u64,
    layer: usize,
    tokens: Vec<u32>,
    prev: [u32; 2],
    lookup_only: bool,
}

pub(super) struct NgramWorkerState {
    next_seq: u64,
    pending: Option<NgramJob>,
    done: Option<(u64, Result<Vec<NgramPrep>, String>)>,
    quit: bool,
    dead: bool,
}

struct WorkerExitGuard(Arc<NgramSharedState>);

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        let (lock, _, done_cv) = &*self.0;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        g.dead = true;
        g.quit = true;
        g.pending = None;
        done_cv.notify_all();
    }
}

pub(super) struct NgramWorker {
    state: Arc<(Mutex<NgramWorkerState>, std::sync::Condvar, std::sync::Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl NgramWorker {
    pub(super) fn new(model: Arc<Qwen4MoeHexagonModel>, pool: Arc<CpuPool>) -> Result<Self, String> {
        let state = Arc::new((
            Mutex::new(NgramWorkerState {
                next_seq: 0,
                pending: None,
                done: None,
                quit: false,
                dead: false,
            }),
            std::sync::Condvar::new(),
            std::sync::Condvar::new(),
        ));
        let st = Arc::clone(&state);
        let thread = std::thread::Builder::new()
            .name("aegon-ngram".into())
            .spawn(move || {
                let _exit_guard = WorkerExitGuard(Arc::clone(&st));
                let (lock, wake, done_cv) = &*st;
                loop {
                    let job = {
                        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(j) = g.pending.take() {
                                break j;
                            }
                            if g.quit {
                                return;
                            }
                            g = wake.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let cfg = &model.cfg;
                        let ple_w = model.ple_weights[job.layer].as_ref().ok_or("missing PLE weights")?;
                        let mut p = job.prev;
                        let mut hint_rows =
                            Vec::with_capacity(job.tokens.len() * 2 * cfg.ple_heads_per_ngram);
                        for &tok in &job.tokens {
                            hint_rows.extend(ngram_rows(cfg, tok, p));
                            p = next_prev_tokens(cfg, tok, p);
                        }
                        if hint_rows.len() >= 16 {
                            hint_rows.sort_unstable();
                            hint_rows.dedup();
                        }
                        for row in hint_rows {
                            model.weights.hint_row("per_layer_token_embd.weight", row);
                        }
                        let out = if job.tokens.len() >= 2 {
                            if job.lookup_only {
                                NgramPrep::lookup_only_batch(
                                    &model.weights,
                                    cfg,
                                    &pool,
                                    &job.tokens,
                                    job.prev,
                                )?
                            } else {
                                NgramPrep::new_batch(&model, &pool, ple_w, &job.tokens, job.prev)?
                            }
                        } else {
                            let mut prev = job.prev;
                            let mut out = Vec::with_capacity(job.tokens.len());
                            for &tok in &job.tokens {
                                let item = if job.lookup_only {
                                    NgramPrep::lookup_only(&model, &pool, tok, prev)?
                                } else {
                                    NgramPrep::new(&model, &pool, ple_w, tok, prev)?
                                };
                                out.push(item);
                                prev = next_prev_tokens(cfg, tok, prev);
                            }
                            out
                        };
                        Ok(out)
                    }))
                    .unwrap_or_else(|_| Err("n-gram thread panicked".into()));
                    let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                    g.done = Some((job.seq, res));
                    done_cv.notify_all();
                }
            })
            .map_err(|e| format!("ngram worker thread: {e}"))?;
        Ok(Self { state, thread: Some(thread) })
    }

    pub(super) fn submit(
        &self,
        layer: usize,
        tokens: &[u32],
        prev: [u32; 2],
        lookup_only: bool,
    ) -> NgramAhead {
        let (lock, wake, _) = &*self.state;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        g.next_seq = g.next_seq.wrapping_add(1);
        let seq = g.next_seq;
        if g.dead || g.quit {
            return NgramAhead(Some((Arc::clone(&self.state), seq)));
        }
        g.pending = Some(NgramJob {
            seq,
            layer,
            tokens: tokens.to_vec(),
            prev,
            lookup_only,
        });
        wake.notify_one();
        NgramAhead(Some((Arc::clone(&self.state), seq)))
    }
}

impl Drop for NgramWorker {
    fn drop(&mut self) {
        let (lock, wake, _) = &*self.state;
        {
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            g.quit = true;
            g.pending = None;
            wake.notify_one();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

type NgramSharedState = (Mutex<NgramWorkerState>, std::sync::Condvar, std::sync::Condvar);

pub(super) struct NgramAhead(pub(super) Option<(Arc<NgramSharedState>, u64)>);

impl NgramAhead {
    pub(super) fn take(&mut self) -> Option<Result<Vec<NgramPrep>, String>> {
        let (st, seq) = self.0.take()?;
        let (lock, _, done_cv) = &*st;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some((dseq, _)) = &g.done
                && *dseq == seq
            {
                return g.done.take().map(|(_, r)| r);
            }
            if g.dead || g.quit {
                return Some(Err("ngram worker stopped".into()));
            }
            g = done_cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for NgramAhead {
    fn drop(&mut self) {
        let _ = self.take();
    }
}

impl Qwen4MoePleState {
    pub fn new(eos_token_id: u32, state_len: usize, dilation: usize, hc_hs: usize) -> Self {
        Self {
            prev_tokens: [eos_token_id; 2],
            conv_hist: vec![0.0f32; state_len * hc_hs],
            ring_pos: 0,
            state_len,
            dilation,
        }
    }

    pub fn reset(&mut self, eos_token_id: u32) {
        self.prev_tokens = [eos_token_id; 2];
        self.conv_hist.fill(0.0);
        self.ring_pos = 0;
    }

    fn copy_from(&mut self, src: &PleState) {
        self.prev_tokens = src.prev_tokens;
        self.ring_pos = src.ring_pos;
        self.state_len = src.state_len;
        self.dilation = src.dilation;
        if self.conv_hist.len() != src.conv_hist.len() {
            self.conv_hist.resize(src.conv_hist.len(), 0.0);
        }
        self.conv_hist.copy_from_slice(&src.conv_hist);
    }
}

pub(super) struct PleVerifySnapshots {
    pub(super) slots: Vec<PleState>,
}

impl PleVerifySnapshots {
    pub(super) fn new() -> Self {
        Self { slots: Vec::new() }
    }

    pub(super) fn ensure_for(&mut self, template: &PleState, batch_cap: usize) {
        let need = batch_cap
            .saturating_sub(1)
            .min(MAX_VERIFY_BATCH - 1);
        if self.slots.len() < need {
            self.slots.resize_with(need, || template.clone());
        }
    }

    pub(super) fn capture_step(&mut self, step_idx: usize, ple: &PleState) {
        debug_assert!(step_idx < MAX_VERIFY_BATCH - 1);
        self.ensure_for(ple, step_idx + 2);
        self.slots[step_idx].copy_from(ple);
    }

    pub(super) fn restore_kept(&self, keep_tokens: usize, ple: &mut PleState) -> Result<(), String> {
        let idx = keep_tokens
            .checked_sub(1)
            .ok_or_else(|| "invalid keep_tokens=0 for PLE restore".to_string())?;
        let snap = self
            .slots
            .get(idx)
            .ok_or_else(|| format!("missing PLE snapshot slot {idx}"))?;
        ple.copy_from(snap);
        Ok(())
    }
}

pub(super) fn try_alloc_snap_rpcmem_for_batch(
    rpc: &FastRpc,
    dsp_handle: u64,
    snap_base_bytes: usize,
    n_recurrent: usize,
    snap_input_row_bytes: usize,
    max_batch: usize,
) -> Result<(*mut u8, usize, u64), String> {
    let snap_size = snap_bytes_for_batch(snap_base_bytes, n_recurrent, snap_input_row_bytes, max_batch) as usize;
    if snap_size == 0 {
        return Ok((std::ptr::null_mut(), 0, 0));
    }
    let ptr = rpc.alloc_rpcmem(snap_size)?;
    // SAFETY: `alloc_rpcmem` returned a valid writable buffer of `snap_size` bytes.
    unsafe { std::ptr::write_bytes(ptr, 0, snap_size) };
    let fd = match rpc.to_fd(ptr) {
        Ok(fd) => fd,
        Err(e) => {
            rpc.free_rpcmem(ptr);
            return Err(e);
        }
    };
    let mut sync_args = [RemoteArg {
        buf: RemoteBuf {
            pv: ptr.cast(),
            n_len: snap_size,
        },
    }];
    let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
    match rpc.map_static(fd, ptr as u64, snap_size) {
        Ok(rva) if rva != 0 && rva.saturating_add(snap_size as u64) <= u32::MAX as u64 => {
            Ok((ptr, snap_size, rva))
        }
        Ok(rva) => {
            if rva != 0 {
                rpc.unmap_static(rva, snap_size);
            }
            rpc.free_rpcmem(ptr);
            Err("failed to map Qwen4 DeltaNet snapshot buffer into 32-bit DSP VA".into())
        }
        Err(e) => {
            rpc.free_rpcmem(ptr);
            Err(e)
        }
    }
}

#[cfg(test)]
mod ple_batch_tests {
    use super::*;
    use aegon_core::format::{AegonWriter, ArchId, DType};
    use aegon_core::quant::q4_g32_total_bytes;

    fn pack_q4_soa(mat: &[f32], rows: usize, cols: usize) -> Vec<u8> {
        let total = q4_g32_total_bytes(rows, cols);
        let sc_off = q4_g32_scales_offset(rows, cols);
        let mut out = vec![0u8; total];
        let (qs_all, sc_all) = out.split_at_mut(sc_off);
        for r in 0..rows {
            let row = &mat[r * cols..(r + 1) * cols];
            let qs = &mut qs_all[r * (cols / 2)..(r + 1) * (cols / 2)];
            let sc = &mut sc_all[r * (cols / 32) * 2..(r + 1) * (cols / 32) * 2];
            for g in 0..(cols / 32) {
                let grp = &row[g * 32..(g + 1) * 32];
                let max_abs = grp.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                sc[g * 2..g * 2 + 2].copy_from_slice(&f32_to_f16_fast(d).to_le_bytes());
                for j in 0..16 {
                    let q0 = ((grp[j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                    let q1 = ((grp[j + 16] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                    qs[g * 16 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
        }
        out
    }

    fn rand_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v.push(((x % 2001) as f32 - 1000.0) * scale);
        }
        v
    }

    #[test]
    fn new_batch_matches_single_token_exact() {
        let cfg = Qwen4MoeConfig {
            vocab_size: 32,
            hidden_size: 64,
            num_hidden_layers: 2,
            hc_count: 2,
            hc_lowrank: 16,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            recurrent_layers: vec![true, false],
            indexer_n_heads: 1,
            indexer_head_dim: 32,
            indexer_budget: 64,
            indexer_compress_ratio: 1,
            ssm_conv_kernel: 4,
            ssm_state_size: 16,
            ssm_num_k_heads: 2,
            ssm_num_v_heads: 2,
            ssm_inner_size: 64,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 32,
            shared_expert_intermediate_size: 32,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_head_dim: 32,
            ple_conv_kernel: 4,
            ple_eos_token_id: 0,
            ple_layer_multipliers: vec![17, 31, 47],
            ple_head_offsets: vec![0, 4, 8, 12],
            ple_head_vocab_sizes: vec![4, 4, 4, 4],
            tie_word_embeddings: false,
            eos_token_ids: vec![0],
        };
        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let emb_dim = cfg.ple_embed_dim();

        let emb_rows = 16usize;
        let emb_f32 = rand_f32(emb_rows * cfg.ple_head_dim, 0x1234_5678, 0.001);
        let key_f32 = rand_f32(hc_hs * emb_dim, 0x2345_6789, 0.0005);
        let val_f32 = rand_f32(hs * emb_dim, 0x3456_789a, 0.0005);
        let key_q4 = pack_q4_soa(&key_f32, hc_hs, emb_dim);
        let val_q4 = pack_q4_soa(&val_f32, hs, emb_dim);
        let emb_bytes: Vec<u8> = emb_f32.iter().flat_map(|v| v.to_le_bytes()).collect();

        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_q4_ple_batch_{}.aegon",
            std::process::id()
        ));
        {
            let cfg_json = cfg.to_json_bytes();
            let mut wr = AegonWriter::create(&tmp_path, ArchId::QwenMoE, &cfg_json, b"").unwrap();
            wr.add_tensor(
                "per_layer_token_embd.weight",
                DType::F32,
                &[emb_rows as u64, cfg.ple_head_dim as u64],
                &emb_bytes,
            )
            .unwrap();
            wr.add_tensor(
                "ple_key.weight",
                DType::Q4G32,
                &[hc_hs as u64, emb_dim as u64],
                &key_q4,
            )
            .unwrap();
            wr.add_tensor(
                "ple_value.weight",
                DType::Q4G32,
                &[hs as u64, emb_dim as u64],
                &val_q4,
            )
            .unwrap();
            wr.finish().unwrap();
        }
        let weights = WeightSource::open(&tmp_path).unwrap();
        let _ = std::fs::remove_file(&tmp_path);

        let ple_w = PleLayerWeights {
            key_proj: "ple_key.weight".to_string(),
            value_proj: "ple_value.weight".to_string(),
            norm_key: rand_f32(hc_hs, 0x4567_89ab, 0.001)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect(),
            norm_query: vec![1.0f32; hc_hs],
            norm_conv: vec![1.0f32; hc_hs],
            conv1d: vec![0.0f32; hc_hs * cfg.ple_conv_kernel],
        };
        let pool = CpuPool::new(4);
        let init_prev = [0u32, 3u32];

        for &batch in &[1usize, 7, 32] {
            let tokens: Vec<u32> = (0..batch).map(|i| (i % 11) as u32).collect();
            let got = NgramPrep::new_batch_core(&weights, &cfg, &pool, &ple_w, &tokens, init_prev)
                .unwrap();
            assert_eq!(got.len(), batch);

            let mut prev = init_prev;
            for (t, &tok) in tokens.iter().enumerate() {
                let rows: Vec<usize> = ngram_rows(&cfg, tok, prev).collect();
                let mut emb = vec![0.0f32; emb_dim];
                lookup_ngram_emb_rows(&weights, &pool, &rows, cfg.ple_head_dim, &mut emb).unwrap();
                let (mut q, mut sc, mut sum) =
                    (vec![0i8; emb_dim], vec![0.0f32; emb_dim / 32], vec![0i32; emb_dim / 32]);
                quantize_act_q8_g32(&emb, &mut q, &mut sc, &mut sum);
                let mut key = vec![0.0f32; hc_hs];
                let mut key_n = vec![0.0f32; hc_hs];
                let mut val = vec![0.0f32; hs];
                gemv_view_pool(
                    &pool,
                    weights.matrix(&ple_w.key_proj).unwrap(),
                    &emb,
                    &q,
                    &sc,
                    &sum,
                    &mut key,
                );
                gemv_view_pool(
                    &pool,
                    weights.matrix(&ple_w.value_proj).unwrap(),
                    &emb,
                    &q,
                    &sc,
                    &sum,
                    &mut val,
                );
                group_rmsnorm(&key, &ple_w.norm_key, hs, cfg.rms_norm_eps, &mut key_n);

                assert_eq!(got[t].key_n.len(), key_n.len());
                assert_eq!(got[t].val.len(), val.len());
                for (i, (&a, &b)) in got[t].key_n.iter().zip(&key_n).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "batch={batch} tok={t} key_n[{i}] mismatch");
                }
                for (i, (&a, &b)) in got[t].val.iter().zip(&val).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "batch={batch} tok={t} val[{i}] mismatch");
                }
                prev = next_prev_tokens(&cfg, tok, prev);
            }
        }
    }

    #[test]
    fn lookup_sorted_order_matches_sequential_exact() {
        let head_dim = 16usize;
        let vocab_rows = 64usize;
        let emb_f32 = rand_f32(vocab_rows * head_dim, 0x55aa_1234, 0.002);
        let emb_bytes: Vec<u8> = emb_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tmp_path = std::env::temp_dir().join(format!(
            "aegon_q4_ple_sort_{}.aegon",
            std::process::id()
        ));
        {
            let mut wr = AegonWriter::create(&tmp_path, ArchId::QwenMoE, b"{}", b"").unwrap();
            wr.add_tensor(
                "per_layer_token_embd.weight",
                DType::F32,
                &[vocab_rows as u64, head_dim as u64],
                &emb_bytes,
            )
            .unwrap();
            wr.finish().unwrap();
        }
        let weights = WeightSource::open(&tmp_path).unwrap();
        let _ = std::fs::remove_file(&tmp_path);

        let rows: Vec<usize> = (0..40).map(|i| (i * 19 + 53) % vocab_rows).collect();
        let mut got_mt = vec![0.0f32; rows.len() * head_dim];
        let mut got_st = vec![0.0f32; rows.len() * head_dim];
        let mut expected = vec![0.0f32; rows.len() * head_dim];
        let pool_mt = CpuPool::new(4);
        let pool_st = CpuPool::new(1);
        lookup_ngram_emb_rows(&weights, &pool_mt, &rows, head_dim, &mut got_mt).unwrap();
        lookup_ngram_emb_rows(&weights, &pool_st, &rows, head_dim, &mut got_st).unwrap();
        for (i, &r) in rows.iter().enumerate() {
            expected[i * head_dim..(i + 1) * head_dim]
                .copy_from_slice(&emb_f32[r * head_dim..(r + 1) * head_dim]);
        }
        assert_eq!(got_mt.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(got_st.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
}
