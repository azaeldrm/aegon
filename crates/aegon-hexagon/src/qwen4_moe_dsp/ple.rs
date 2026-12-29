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

fn lookup_ngram_emb(
    model: &Qwen4MoeHexagonModel,
    pool: &CpuPool,
    token_id: u32,
    prev: [u32; 2],
) -> Result<Vec<f32>, String> {
    let cfg = &model.cfg;
    let rows: Vec<usize> = ngram_rows(cfg, token_id, prev).collect();
    let head_dim = cfg.ple_head_dim;
    let mut emb = vec![0.0f32; cfg.ple_embed_dim()];
    if rows.len() >= 2 && pool.num_threads() > 1 {
        struct LookupCtx<'a> {
            weights: &'a WeightSource,
            rows: &'a [usize],
            head_dim: usize,
            emb_ptr: *mut f32,
            err: Mutex<Option<String>>,
        }
        fn lookup_worker(tid: usize, nt: usize, ctx_ptr: usize) {
            // SAFETY: `ctx_ptr` points to `LookupCtx` on the caller stack for `dispatch`.
            let ctx = unsafe { &*(ctx_ptr as *const LookupCtx<'_>) };
            let mut h = tid;
            while h < ctx.rows.len() {
                // SAFETY: each `h` is handled by one worker, so slices in `emb` are disjoint.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(ctx.emb_ptr.add(h * ctx.head_dim), ctx.head_dim)
                };
                if let Err(e) = ctx.weights.lookup_row_f32("per_layer_token_embd.weight", ctx.rows[h], dst) {
                    let mut g = ctx.err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                    return;
                }
                h += nt;
            }
        }
        let ctx = LookupCtx {
            weights: &model.weights,
            rows: &rows,
            head_dim,
            emb_ptr: emb.as_mut_ptr(),
            err: Mutex::new(None),
        };
        pool.dispatch(&ctx, lookup_worker);
        if let Some(e) = ctx.err.into_inner().unwrap() {
            return Err(e);
        }
    } else {
        for (&row, e) in rows.iter().zip(emb.chunks_exact_mut(head_dim)) {
            model.weights.lookup_row_f32("per_layer_token_embd.weight", row, e)?;
        }
    }
    Ok(emb)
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
                        for &tok in &job.tokens {
                            for row in ngram_rows(cfg, tok, p) {
                                model.weights.hint_row("per_layer_token_embd.weight", row);
                            }
                            p = next_prev_tokens(cfg, tok, p);
                        }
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
