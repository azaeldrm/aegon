//! Per-layer embeddings and the n-gram lookups that run ahead of a token.

use super::*;

/// Host-side per-session PLE / 20B Engram state (identical semantics on Vulkan and Hexagon).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4MoePleState {
    pub prev_tokens: [u32; 2],
    pub conv_hist: Vec<f32>,
    pub ring_pos: usize,
    pub state_len: usize,
    pub dilation: usize,
}

/// Rows of the n-gram embedding table for `token_id`: the bigram heads, then the trigram heads.
/// `prev` holds the two tokens before it, oldest first.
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

/// The part of the n-gram step that depends only on the tokens, not on the hidden state.
pub(super) struct NgramPrep {
    pub(super) key_n: Vec<f32>,
    pub(super) val: Vec<f32>,
}

impl NgramPrep {
    pub(super) fn new(
        model: &Qwen4MoeHexagonModel,
        pool: &CpuPool,
        ple_w: &PleLayerWeights,
        token_id: u32,
        prev: [u32; 2],
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        let (hs, hc_hs) = (cfg.hidden_size, cfg.hc_hidden_size());
        let mut emb = vec![0.0f32; cfg.ple_embed_dim()];
        for (row, e) in ngram_rows(cfg, token_id, prev).zip(emb.chunks_exact_mut(cfg.ple_head_dim)) {
            model.weights.lookup_row_f32("per_layer_token_embd.weight", row, e)?;
        }
        let n = emb.len();
        let (mut q, mut sc, mut sum) = (vec![0i8; n], vec![0.0f32; n / 32], vec![0i32; n / 32]);
        quantize_act_q8_g32(&emb, &mut q, &mut sc, &mut sum);
        let (mut key, mut key_n, mut val) = (vec![0.0f32; hc_hs], vec![0.0f32; hc_hs], vec![0.0f32; hs]);
        gemv_view_pool(pool, model.weights.matrix(&ple_w.key_proj)?, &emb, &q, &sc, &sum, &mut key);
        gemv_view_pool(pool, model.weights.matrix(&ple_w.value_proj)?, &emb, &q, &sc, &sum, &mut val);
        group_rmsnorm(&key, &ple_w.norm_key, hs, cfg.rms_norm_eps, &mut key_n);
        Ok(Self { key_n, val })
    }
}

/// A running `start_ngram_prep`; dropping it waits for the thread, which uses the CPU pool.
pub(super) struct NgramAhead(pub(super) Option<std::thread::JoinHandle<Result<Vec<NgramPrep>, String>>>);

impl NgramAhead {
    /// The results, once; `None` if there were none to compute or they were already taken.
    pub(super) fn take(&mut self) -> Option<Result<Vec<NgramPrep>, String>> {
        let t = self.0.take()?;
        Some(t.join().unwrap_or_else(|_| Err("n-gram thread panicked".into())))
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

/// Per-step PLE/Engram state snapshot bank (`MAX_VERIFY_BATCH - 1 = 3` slots) for
/// lossless rollback in `commit_verify(batch_len, keep_tokens)`.
pub(super) struct PleVerifySnapshots {
    pub(super) slots: Vec<PleState>,
}

impl PleVerifySnapshots {
    pub(super) fn new() -> Self {
        Self { slots: Vec::new() }
    }

    pub(super) fn ensure_for(&mut self, template: &PleState) {
        let need = MAX_VERIFY_BATCH - 1;
        if self.slots.len() < need {
            self.slots.resize_with(need, || template.clone());
        }
    }

    /// Capture live `ple` right after verify step `step_idx` (`0..batch-2`).
    pub(super) fn capture_step(&mut self, step_idx: usize, ple: &PleState) {
        debug_assert!(step_idx < MAX_VERIFY_BATCH - 1);
        self.ensure_for(ple);
        self.slots[step_idx].copy_from(ple);
    }

    /// Restore live `ple` to the exact state after `keep_tokens` (`1..batch_len`).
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

pub(super) fn try_alloc_snap_rpcmem(
    rpc: &FastRpc,
    dsp_handle: u64,
    snap_step_stride: usize,
) -> Result<(*mut u8, usize, u64), String> {
    let snap_size = align_up(((MAX_VERIFY_BATCH - 1) * snap_step_stride) as u64, 4096) as usize;
    let ptr = rpc.alloc_rpcmem(snap_size)?;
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
