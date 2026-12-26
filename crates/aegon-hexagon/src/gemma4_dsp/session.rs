use super::*;

pub struct Gemma4HexagonSession {
    pub model: Arc<Gemma4HexagonModel>,
    pub max_ctx: usize,
    pub pos: usize,
    kv_ptr: *mut u8,
    kv_size: usize,
    kv_dsp_va: u64,
    cpu_pool: CpuPool,
    h: Vec<f32>,
    h_out: Vec<f32>,
    norm_buf: Vec<f32>,
    ple_tok: Vec<f32>,
    ple_all: Vec<f32>,
    ple_tmp_norm: Vec<f32>,
    aux_buf: Vec<f32>,
    act_q: Vec<i8>,
    act_sc: Vec<f32>,
    act_sum: Vec<i32>,
    verify_h_in: Vec<f32>,
    verify_h_out: Vec<f32>,
    verify_norm: Vec<f32>,
    verify_ple_tok: Vec<f32>,
    verify_ple_all: Vec<f32>,
    verify_aux: Vec<f32>,
    onecall_aux: Vec<f32>,
    logits_batch: Vec<f32>,
    mtp_kv_raw: Vec<u8>,
    hex_argmax: bool,
    hex_onecall: bool,
    verify_top2: [crate::DspTop2; 4],
    profile: bool,
    logits_hash: u64,
    prof_steps: u64,
    prof_minflt: u64,
    prof_majflt: u64,
    pub logits: Vec<f32>,
    logits_valid: bool,
}

struct Gemma4VerifyProf {
    pos0: usize,
    b: usize,
    ple_ms: f64,
    ple_dsp_ms: f64,
    minflt: u64,
    majflt: u64,
    dsp_wall_ms: f64,
    dsp_ticks: u64,
    dsp_cycles: u64,
    sub_ticks: [u64; 7],
    lm_ms: f64,
    lm_dsp_ms: f64,
}

impl Gemma4VerifyProf {
    fn emit(&self, extra_lm_ms: f64, argmax_ms: f64) {
        let dsp_kern_ms = crate::ticks_to_ms(self.dsp_ticks);
        let dsp_mhz = if self.dsp_ticks > 0 {
            (self.dsp_cycles as f64 / (self.dsp_ticks as f64 / 19_200_000.0)) / 1e6
        } else {
            0.0
        };
        eprintln!(
            "[prof B={} pos={}] ple={:.1}(dsp={:.1} flt={}/{}) dsp={:.1}({:.0}MHz) [qkv={:.1} attn={:.1} o={:.1} gu={:.1} geglu={:.1} dn={:.1} ple_d={:.1}] rpc={:.1} lm={:.1}(dsp={:.1}) argmax={:.2}",
            self.b,
            self.pos0,
            self.ple_ms,
            self.ple_dsp_ms,
            self.minflt,
            self.majflt,
            dsp_kern_ms,
            dsp_mhz,
            crate::ticks_to_ms(self.sub_ticks[0]),
            crate::ticks_to_ms(self.sub_ticks[1]),
            crate::ticks_to_ms(self.sub_ticks[2]),
            crate::ticks_to_ms(self.sub_ticks[3]),
            crate::ticks_to_ms(self.sub_ticks[4]),
            crate::ticks_to_ms(self.sub_ticks[5]),
            crate::ticks_to_ms(self.sub_ticks[6]),
            self.dsp_wall_ms - dsp_kern_ms,
            self.lm_ms + extra_lm_ms,
            self.lm_dsp_ms,
            argmax_ms,
        );
    }
}

#[derive(Default)]
struct Gemma4PrefillProf {
    chunks: usize,
    embed: std::time::Duration,
    ple: std::time::Duration,
    rope: std::time::Duration,
    slabs: std::time::Duration,
    last: std::time::Duration,
    dsp_ticks: u64,
    sub_ticks: [u64; 7],
    attn_sub_ticks: [u64; 4],
    hmx_matmuls: u64,
    hmx_fallbacks: u64,
}

impl Gemma4PrefillProf {
    fn emit(&self, tokens: usize) {
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        let dsp = crate::ticks_to_ms(self.dsp_ticks);
        let [qkv, attn, o, gu, geglu, down, ple] = self.sub_ticks.map(crate::ticks_to_ms);
        let [a_exp, a_hmx, a_sm, a_rest] = self.attn_sub_ticks.map(crate::ticks_to_ms);
        let attn_detail = if self.attn_sub_ticks.iter().any(|&v| v > 0) {
            format!(" (exp={a_exp:.1} hmx={a_hmx:.1} sm={a_sm:.1} rest={a_rest:.1})")
        } else {
            String::new()
        };
        eprintln!(
            "[prefill n={tokens} chunks={}] embed={:.1} ple_proj={:.1} rope={:.1} slabs={:.1} (dsp={dsp:.1} rpc={:.1}) last_token={:.1} ms | dsp: qkv={qkv:.1} attn={attn:.1}{attn_detail} o={o:.1} gate_up={gu:.1} geglu={geglu:.1} down={down:.1} ple={ple:.1} | hmx: ran={} fallback={}",
            self.chunks,
            ms(self.embed),
            ms(self.ple),
            ms(self.rope),
            ms(self.slabs),
            ms(self.slabs) - dsp,
            ms(self.last),
            self.hmx_matmuls,
            self.hmx_fallbacks,
        );
    }
}

impl Gemma4HexagonSession {
    pub fn new(model: Arc<Gemma4HexagonModel>, max_ctx: usize, cpu_threads: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let kv_size = model.kv_total_bytes;
        let kv_ptr = model.rpc.alloc_rpcmem(kv_size)?;
        unsafe { std::ptr::write_bytes(kv_ptr, 0, kv_size) };

        let mut kv_dsp_va = 0u64;
        if let Ok(fd) = model.rpc.to_fd(kv_ptr) {
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: kv_ptr.cast(), n_len: kv_size } }];
            let _ = model.rpc.invoke(model.dsp_handle, 6, 1, 0, &mut sync_args);
            if let Ok(rva) = model.rpc.map_static(fd, kv_ptr as u64, kv_size) {
                if rva != 0 && rva <= u32::MAX as u64 {
                    kv_dsp_va = rva;
                } else if rva != 0 {
                    model.rpc.unmap_static(rva, kv_size);
                }
            }
        }

        let n_thr = if cpu_threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
        } else {
            cpu_threads
        };
        let hs = cfg.hidden_size;
        let ple_total = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;

        Ok(Self {
            max_ctx: max_ctx.min(model.max_ctx),
            pos: 0,
            kv_ptr,
            kv_size,
            kv_dsp_va,
            cpu_pool: CpuPool::new(n_thr),
            h: vec![0.0f32; hs],
            h_out: vec![0.0f32; hs],
            norm_buf: vec![0.0f32; hs],
            ple_tok: vec![0.0f32; ple_total],
            ple_all: vec![0.0f32; ple_total],
            ple_tmp_norm: vec![0.0f32; cfg.hidden_size_per_layer_input],
            aux_buf: vec![0.0f32; 768 + MAX_SLAB_LAYERS * cfg.hidden_size_per_layer_input],
            act_q: vec![0i8; hs],
            act_sc: vec![0.0f32; hs / 32],
            act_sum: vec![0i32; hs / 32],
            verify_h_in: Vec::new(),
            verify_h_out: Vec::new(),
            verify_norm: vec![0.0f32; 4 * hs],
            verify_ple_tok: Vec::new(),
            verify_ple_all: Vec::new(),
            verify_aux: Vec::new(),
            onecall_aux: Vec::new(),
            logits_batch: Vec::new(),
            mtp_kv_raw: Vec::new(),
            hex_argmax: crate::hex_argmax_enabled(),
            hex_onecall: crate::hex_onecall_enabled(),
            verify_top2: [crate::DspTop2::default(); 4],
            profile: crate::dense_profile_enabled(),
            logits_hash: crate::DENSE_LOGITS_HASH_INIT,
            prof_steps: 0,
            prof_minflt: 0,
            prof_majflt: 0,
            logits: vec![0.0f32; cfg.vocab_size],
            logits_valid: false,
            model,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.verify_norm.fill(0.0);
        self.logits_valid = false;
    }

    #[inline]
    pub fn kv_dsp_va(&self) -> Option<u32> {
        if self.kv_dsp_va != 0 && self.kv_dsp_va <= u32::MAX as u64 {
            Some(self.kv_dsp_va as u32)
        } else {
            None
        }
    }

    #[inline]
    pub fn verify_hidden(&self, row: usize) -> &[f32] {
        let hs = self.model.cfg.hidden_size;
        &self.verify_norm[row * hs..(row + 1) * hs]
    }

    pub fn read_mtp_kv(
        &mut self,
        from: usize,
        to: usize,
        out: &mut MtpKvSlots,
    ) -> Result<(), String> {
        let (sw_idx, fl_idx) = gemma4_mtp_kv_layer_indices(&self.model.kv_layout)?;
        let sw_desc = self.model.kv_layout[sw_idx];
        let fl_desc = self.model.kv_layout[fl_idx];
        let sliding_window = self.model.cfg.sliding_window;
        validate_mtp_kv_range(&sw_desc, &fl_desc, sliding_window, self.pos, from, to)?;

        let n_slots = to - from;
        if n_slots == 0 {
            out.sliding_k.clear();
            out.sliding_v.clear();
            out.full_k.clear();
            out.full_v.clear();
            return Ok(());
        }

        if self.kv_dsp_va != 0 && n_slots <= 256 {
            self.model.ensure_dsp_active()?;
            let fmt = self.model.kv_format;
            let sw_bytes =
                n_slots * sw_desc.n_kv * gemma4_mtp_kv_raw_row_bytes(fmt, sw_desc.head_dim);
            let fl_bytes =
                n_slots * fl_desc.n_kv * gemma4_mtp_kv_raw_row_bytes(fmt, fl_desc.head_dim);
            let need_bytes = 2 * (sw_bytes + fl_bytes);
            if self.mtp_kv_raw.len() < need_bytes {
                self.mtp_kv_raw.resize(need_bytes, 0u8);
            }
            let params = [
                self.kv_dsp_va as u32,
                sw_desc.k_off as u32,
                sw_desc.v_off as u32,
                sw_desc.n_kv as u32,
                sw_desc.head_dim as u32,
                sw_desc.cap as u32,
                fl_desc.k_off as u32,
                fl_desc.v_off as u32,
                fl_desc.n_kv as u32,
                fl_desc.head_dim as u32,
                fl_desc.cap as u32,
                from as u32,
                to as u32,
                (from % sw_desc.cap) as u32,
                crate::hex_kv_format_to_dsp_u32(fmt, false),
            ];
            let mut args = [
                RemoteArg {
                    buf: RemoteBuf {
                        pv: params.as_ptr() as *mut c_void,
                        n_len: std::mem::size_of_val(&params),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.mtp_kv_raw.as_mut_ptr().cast(),
                        n_len: need_bytes,
                    },
                },
            ];
            self.model.rpc.invoke(self.model.dsp_handle, 25, 1, 1, &mut args)?;
            return unpack_gemma4_mtp_kv_raw(
                &self.mtp_kv_raw[..need_bytes],
                &sw_desc,
                &fl_desc,
                n_slots,
                out,
            );
        }

        if self.kv_dsp_va != 0 {
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
        }
        let kv_slice = unsafe { std::slice::from_raw_parts(self.kv_ptr, self.kv_size) };
        read_gemma4_mtp_kv_from_buf(
            kv_slice,
            &self.model.kv_layout,
            sliding_window,
            self.pos,
            from,
            to,
            out,
        )
    }

    #[inline]
    pub fn can_speculative_verify(&self, batch_len: usize) -> bool {
        if !(1..=4).contains(&batch_len) || self.pos + batch_len > self.max_ctx {
            return false;
        }
        let sw = self.model.cfg.sliding_window;
        if sw == 0 {
            return true;
        }
        let cap = (sw + 32).min(self.max_ctx);
        self.pos + batch_len <= cap || cap >= sw + batch_len
    }

    #[inline]
    pub fn hint_ple_tokens(&self, tokens: &[u32]) {
        if self.model.ple_random && !tokens.is_empty() {
            self.model.weights.hint_rows("ple", tokens);
        }
    }

    #[inline]
    fn can_dsp_lm_top2(&self) -> bool {
        self.hex_argmax && !self.model.lm_head_is_q3 && self.model.lm_head_dsp_va != 0
    }

    #[inline]
    fn can_dsp_onecall(&self) -> bool {
        let m = &self.model;
        let ple_dim = m.cfg.hidden_size_per_layer_input;
        self.hex_onecall
            && self.can_dsp_lm_top2()
            && self.kv_dsp_va != 0
            && m.meta_dsp_va != 0
            && (ple_dim == 0
                || (m.ple_mp_dsp_va != 0
                    && m.meta_ple_norm_off != 0
                    && ple_dim <= 512
                    && 4 * m.cfg.num_hidden_layers * ple_dim <= 65536))
    }

    fn run_onecall_step(&mut self, tokens: &[u32], out_tokens: &mut [u32]) -> Result<(), String> {
        let b = tokens.len();
        debug_assert!((1..=4).contains(&b) && out_tokens.len() >= b);
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let prof = self.profile;
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_total = cfg.num_hidden_layers * ple_dim;

        if self.verify_h_in.len() < 4 * hs {
            self.verify_h_in.resize(4 * hs, 0.0f32);
        }
        let aux_f32_len = b * 768 + b * ple_total;
        if self.onecall_aux.len() < 4 * (768 + ple_total) {
            self.onecall_aux.resize(4 * (768 + ple_total), 0.0f32);
        }

        let t_ple0 = prof.then(std::time::Instant::now);
        let flt0 = if prof { crate::process_page_faults() } else { (0, 0) };
        if ple_dim > 0 && model.ple_random && b > 1 {
            model.weights.hint_rows("ple", tokens);
        }

        let embed_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt();
        let off_cos_s = 0usize;
        let off_sin_s = b * 128;
        let off_cos_f = b * 256;
        let off_sin_f = b * 512;
        let off_ple_tok = b * 768;

        for t in 0..b {
            let tok = tokens[t] as usize;
            let ht = &mut self.verify_h_in[t * hs..(t + 1) * hs];
            model.weights.lookup_row_f32("embed", tok, ht)?;
            for v in ht.iter_mut() {
                *v *= embed_scale;
            }
            if ple_dim > 0 {
                let pt = &mut self.onecall_aux[off_ple_tok + t * ple_total..off_ple_tok + (t + 1) * ple_total];
                model.weights.lookup_row_f32("ple", tok, pt)?;
                for v in pt.iter_mut() {
                    *v *= tok_scale;
                }
            }
            let pos_f = (pos0 + t) as f32;
            for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                let ang = pos_f * inv_f;
                self.onecall_aux[off_cos_s + t * 128 + i] = ang.cos();
                self.onecall_aux[off_sin_s + t * 128 + i] = ang.sin();
            }
            for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                let ang = pos_f * inv_f;
                self.onecall_aux[off_cos_f + t * 256 + i] = ang.cos();
                self.onecall_aux[off_sin_f + t * 256 + i] = ang.sin();
            }
        }
        let cpu_ple_ms = crate::elapsed_ms(t_ple0);
        let (dmin, dmaj) = if prof {
            let flt1 = crate::process_page_faults();
            let dmin = flt1.0.saturating_sub(flt0.0);
            let dmaj = flt1.1.saturating_sub(flt0.1);
            self.prof_minflt += dmin;
            self.prof_majflt += dmaj;
            (dmin, dmaj)
        } else {
            (0, 0)
        };

        let desc = crate::DenseStepDesc {
            arch: crate::DENSE_ARCH_GEMMA4,
            batch: b as u32,
            pos0: pos0 as u32,
            num_slabs: model.slabs.len() as u32,
            hidden_size: hs as u32,
            vocab_size: vocab as u32,
            num_layers: cfg.num_hidden_layers as u32,
            ple_dim: ple_dim as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            mp_scale: (hs as f32).powf(-0.5),
            inv_sqrt2: std::f32::consts::FRAC_1_SQRT_2,
            slab_descs_dsp_va: model.meta_dsp_va as u32,
            kv_state_dsp_va: self.kv_dsp_va as u32,
            snap_dsp_va: 0,
            snap_step_stride: 0,
            final_norm_dsp_va: (model.meta_dsp_va + model.meta_final_norm_off as u64) as u32,
            ple_norm_dsp_va: if ple_dim > 0 {
                (model.meta_dsp_va + model.meta_ple_norm_off as u64) as u32
            } else {
                0
            },
            ple_mp_dsp_va: model.ple_mp_dsp_va as u32,
            ple_mp_is_q3: u32::from(model.ple_mp_is_q3),
            ple_mp_hi_off: model.ple_mp_hi_off,
            ple_mp_sc_off: model.ple_mp_sc_off,
            lm_head_dsp_va: model.lm_head_dsp_va as u32,
            lm_head_sc_off: model.lm_head_sc_off,
            flags: (if model.lm_head_striped { crate::DENSE_STEP_FLAG_LM_HEAD_STRIPED } else { 0 })
                | (if model.ple_mp_striped { crate::DENSE_STEP_FLAG_PLE_MP_STRIPED } else { 0 }),
        };
        let mut stats = [0u64; 16];
        let mut args = [
            RemoteArg {
                buf: RemoteBuf {
                    pv: (&desc as *const crate::DenseStepDesc as *mut crate::DenseStepDesc).cast(),
                    n_len: std::mem::size_of::<crate::DenseStepDesc>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.onecall_aux.as_ptr() as *mut c_void,
                    n_len: aux_f32_len * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_h_in.as_ptr() as *mut c_void,
                    n_len: b * hs * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_norm.as_mut_ptr().cast(),
                    n_len: b * hs * 4,
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: self.verify_top2.as_mut_ptr().cast(),
                    n_len: b * std::mem::size_of::<crate::DspTop2>(),
                },
            },
            RemoteArg {
                buf: RemoteBuf {
                    pv: stats.as_mut_ptr().cast(),
                    n_len: std::mem::size_of_val(&stats),
                },
            },
        ];
        let t_call0 = prof.then(std::time::Instant::now);
        model.rpc.invoke(model.dsp_handle, 29, 3, 3, &mut args)?;
        let call_wall_ms = crate::elapsed_ms(t_call0);

        let t_am0 = prof.then(std::time::Instant::now);
        let cap = cfg.final_logit_softcapping;
        for t in 0..b {
            out_tokens[t] = match crate::resolve_top2_softcap(self.verify_top2[t], cap) {
                Some(id) => id,
                None => {
                    model.invoke_dsp_mat(
                        model.lm_head_dsp_va,
                        model.lm_head_is_q3,
                        model.lm_head_striped,
                        model.lm_head_hi_off,
                        model.lm_head_sc_off,
                        vocab,
                        hs,
                        1,
                        &self.verify_norm[t * hs..(t + 1) * hs],
                        &mut self.logits,
                    )?;
                    argmax_softcap_exact(&self.logits, cap)
                }
            };
        }
        let am_ms = crate::elapsed_ms(t_am0);

        self.pos += b;
        self.logits_valid = false;
        if prof {
            for t in 0..b {
                self.logits_hash =
                    crate::hash_top2_entry(self.logits_hash, out_tokens[t], self.verify_top2[t]);
            }
            self.prof_steps += 1;
            let total_dsp_ms = crate::ticks_to_ms(stats[1]);
            let ple_dsp_ms = crate::ticks_to_ms(stats[2]);
            let lm_dsp_ms = crate::ticks_to_ms(stats[3]);
            let slabs_dsp_ms = crate::ticks_to_ms(stats[11]);
            let dsp_mhz = if stats[1] > 0 {
                (stats[0] as f64 / (stats[1] as f64 / 19_200_000.0)) / 1e6
            } else {
                0.0
            };
            eprintln!(
                "[prof B={b} pos={pos0}] ple={:.1}(dsp={ple_dsp_ms:.1} flt={dmin}/{dmaj}) dsp={slabs_dsp_ms:.1}({dsp_mhz:.0}MHz) [qkv={:.1} attn={:.1} o={:.1} gu={:.1} geglu={:.1} dn={:.1} ple_d={:.1}] rpc={:.1} lm={lm_dsp_ms:.1}(dsp={lm_dsp_ms:.1}) argmax={am_ms:.2}",
                cpu_ple_ms + ple_dsp_ms,
                crate::ticks_to_ms(stats[4]),
                crate::ticks_to_ms(stats[5]),
                crate::ticks_to_ms(stats[6]),
                crate::ticks_to_ms(stats[7]),
                crate::ticks_to_ms(stats[8]),
                crate::ticks_to_ms(stats[9]),
                crate::ticks_to_ms(stats[10]),
                call_wall_ms - total_dsp_ms,
            );
        }
        Ok(())
    }

    fn forward_verify_batch_raw(&mut self, tokens: &[u32], want_full_logits: bool) -> Result<Option<Gemma4VerifyProf>, String> {
        let b = tokens.len();
        if !(1..=4).contains(&b) {
            return Err("Gemma4 forward_verify_batch expects 1..=4 tokens".into());
        }
        let pos0 = self.pos;
        if pos0 + b > self.max_ctx {
            return Err("context length exceeded".into());
        }

        let prof = self.profile;
        let use_top2 = !want_full_logits && self.can_dsp_lm_top2();
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_total = cfg.num_hidden_layers * ple_dim;

        grow_zeroed(&mut self.verify_h_in, 4 * hs);
        grow_zeroed(&mut self.verify_h_out, 4 * hs);
        grow_zeroed(&mut self.verify_norm, 4 * hs);
        grow_zeroed(&mut self.verify_aux, 4 * (768 + MAX_SLAB_LAYERS * ple_dim));
        grow_zeroed(&mut self.verify_ple_tok, 4 * ple_total);
        grow_zeroed(&mut self.verify_ple_all, 4 * ple_total);
        if !use_top2 && self.logits_batch.len() < 4 * vocab {
            self.logits_batch.resize(4 * vocab, 0.0f32);
        }

        let t_ple0 = prof.then(std::time::Instant::now);
        let flt0 = if prof { crate::process_page_faults() } else { (0, 0) };
        let mut ple_dsp_ticks = 0u64;
        let embed_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt();
        let mp_scale = (hs as f32).powf(-0.5);
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

        if ple_dim > 0 && model.ple_random && b > 1 {
            model.weights.hint_rows("ple", tokens);
        }

        for t in 0..b {
            let tok = tokens[t] as usize;
            let ht = &mut self.verify_h_in[t * hs..(t + 1) * hs];
            model.weights.lookup_row_f32("embed", tok, ht)?;
            for v in ht.iter_mut() {
                *v *= embed_scale;
            }
            if ple_dim > 0 {
                let pt = &mut self.verify_ple_tok[t * ple_total..(t + 1) * ple_total];
                model.weights.lookup_row_f32("ple", tok, pt)?;
                for v in pt.iter_mut() {
                    *v *= tok_scale;
                }
            }
        }

        if ple_dim > 0 {
            if model.ple_mp_dsp_va != 0 {
                ple_dsp_ticks = model.invoke_dsp_mat(
                    model.ple_mp_dsp_va,
                    model.ple_mp_is_q3,
                    model.ple_mp_striped,
                    model.ple_mp_hi_off,
                    model.ple_mp_sc_off,
                    ple_total,
                    hs,
                    b,
                    &self.verify_h_in,
                    &mut self.verify_ple_all,
                )?;
            } else {
                let ple_mp_view = model.weights.matrix("ple_model_proj")?;
                for t in 0..b {
                    let ht = &self.verify_h_in[t * hs..(t + 1) * hs];
                    quantize_act_q8_g32(ht, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                    gemv_view_pool(
                        &self.cpu_pool,
                        ple_mp_view,
                        ht,
                        &self.act_q,
                        &self.act_sc,
                        &self.act_sum,
                        &mut self.verify_ple_all[t * ple_total..(t + 1) * ple_total],
                    );
                }
            }
            for t in 0..b {
                let base = t * ple_total;
                for l in 0..cfg.num_hidden_layers {
                    let sl = &mut self.verify_ple_all[base + l * ple_dim..base + (l + 1) * ple_dim];
                    for v in sl.iter_mut() {
                        *v *= mp_scale;
                    }
                    rmsnorm(sl, &model.ple_proj_norm, cfg.rms_norm_eps, &mut self.ple_tmp_norm);
                    let tok_s = &self.verify_ple_tok[base + l * ple_dim..base + (l + 1) * ple_dim];
                    for i in 0..ple_dim {
                        sl[i] = (self.ple_tmp_norm[i] + tok_s[i]) * inv_sqrt2;
                    }
                }
            }
        }
        let ple_ms = crate::elapsed_ms(t_ple0);
        let (dmin, dmaj) = if prof {
            let flt1 = crate::process_page_faults();
            let dmin = flt1.0.saturating_sub(flt0.0);
            let dmaj = flt1.1.saturating_sub(flt0.1);
            self.prof_minflt += dmin;
            self.prof_majflt += dmaj;
            (dmin, dmaj)
        } else {
            (0, 0)
        };

        let off_cos_s = 0usize;
        let off_sin_s = b * 128;
        let off_cos_f = b * 256;
        let off_sin_f = b * 512;
        let off_ple_slab = b * 768;
        for t in 0..b {
            let pos_f = (pos0 + t) as f32;
            for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                let ang = pos_f * inv_f;
                self.verify_aux[off_cos_s + t * 128 + i] = ang.cos();
                self.verify_aux[off_sin_s + t * 128 + i] = ang.sin();
            }
            for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                let ang = pos_f * inv_f;
                self.verify_aux[off_cos_f + t * 256 + i] = ang.cos();
                self.verify_aux[off_sin_f + t * 256 + i] = ang.sin();
            }
        }

        let t_dsp0 = prof.then(std::time::Instant::now);
        let mut dsp_ticks = 0u64;
        let mut dsp_cycles = 0u64;
        let mut sub_ticks = [0u64; 7];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 11];
        for slab in &model.slabs {
            let mut sd = slab.desc_template;
            sd.pos = pos0 as u32;
            sd.kv_dsp_va = self.kv_dsp_va as u32;
            let n_l = slab.end_layer - slab.start_layer;
            sd.num_layers = n_l as u32;

            let mut aux_f32_len = off_ple_slab;
            if ple_dim > 0 {
                for li in 0..n_l {
                    let l = slab.start_layer + li;
                    for t in 0..b {
                        let src = &self.verify_ple_all[t * ple_total + l * ple_dim..t * ple_total + (l + 1) * ple_dim];
                        let dst_off = off_ple_slab + (li * b + t) * ple_dim;
                        self.verify_aux[dst_off..dst_off + ple_dim].copy_from_slice(src);
                    }
                }
                aux_f32_len += n_l * b * ple_dim;
            }

            let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                ((&mut dummy_in as *mut u32).cast(), 4usize)
            } else {
                (slab.ptr.cast(), slab.size)
            };
            let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                ((&mut dummy_out as *mut u32).cast(), 4usize)
            } else {
                (self.kv_ptr.cast(), self.kv_size)
            };

            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                RemoteArg { buf: RemoteBuf { pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(), n_len: std::mem::size_of::<SlabDesc>() } },
                RemoteArg { buf: RemoteBuf { pv: self.verify_aux.as_ptr() as *mut c_void, n_len: aux_f32_len * 4 } },
                RemoteArg { buf: RemoteBuf { pv: self.verify_h_in.as_ptr() as *mut c_void, n_len: b * hs * 4 } },
                RemoteArg { buf: RemoteBuf { pv: self.verify_h_out.as_mut_ptr().cast(), n_len: b * hs * 4 } },
                RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
            ];
            model.rpc.invoke(model.dsp_handle, 13, 4, 3, &mut args)?;
            if prof {
                dsp_cycles += stats[0];
                dsp_ticks += stats[1];
                for k in 0..7 {
                    sub_ticks[k] += stats[4 + k];
                }
            }
            self.verify_h_in[..b * hs].copy_from_slice(&self.verify_h_out[..b * hs]);
        }
        let dsp_wall_ms = crate::elapsed_ms(t_dsp0);

        let t_lm0 = prof.then(std::time::Instant::now);
        let mut lm_dsp_ticks = 0u64;
        for t in 0..b {
            rmsnorm(
                &self.verify_h_in[t * hs..(t + 1) * hs],
                &model.final_norm,
                cfg.rms_norm_eps,
                &mut self.verify_norm[t * hs..(t + 1) * hs],
            );
        }

        if use_top2 {
            lm_dsp_ticks = model.invoke_dsp_mat_top2(
                model.lm_head_dsp_va,
                model.lm_head_striped,
                model.lm_head_sc_off,
                vocab,
                hs,
                b,
                &self.verify_norm,
                &mut self.verify_top2[..b],
            )?;
        } else if model.lm_head_dsp_va != 0 {
            lm_dsp_ticks = model.invoke_dsp_mat(
                model.lm_head_dsp_va,
                model.lm_head_is_q3,
                model.lm_head_striped,
                model.lm_head_hi_off,
                model.lm_head_sc_off,
                vocab,
                hs,
                b,
                &self.verify_norm,
                &mut self.logits_batch,
            )?;
        } else {
            let embed_view = model.weights.matrix("embed")?;
            for t in 0..b {
                let nt = &self.verify_norm[t * hs..(t + 1) * hs];
                quantize_act_q8_g32(nt, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                gemv_view_pool(
                    &self.cpu_pool,
                    embed_view,
                    nt,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.logits_batch[t * vocab..(t + 1) * vocab],
                );
            }
        }
        let lm_ms = crate::elapsed_ms(t_lm0);

        self.pos += b;
        self.logits_valid = false;
        Ok(prof.then(|| Gemma4VerifyProf {
            pos0,
            b,
            ple_ms,
            ple_dsp_ms: crate::ticks_to_ms(ple_dsp_ticks),
            minflt: dmin,
            majflt: dmaj,
            dsp_wall_ms,
            dsp_ticks,
            dsp_cycles,
            sub_ticks,
            lm_ms,
            lm_dsp_ms: crate::ticks_to_ms(lm_dsp_ticks),
        }))
    }

    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        out_logits: &mut Vec<Vec<f32>>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let vp = self.forward_verify_batch_raw(tokens, true)?;
        let b = tokens.len();
        let vocab = self.model.cfg.vocab_size;
        let cap = self.model.cfg.final_logit_softcapping;

        let t_post0 = vp.as_ref().map(|_| std::time::Instant::now());
        if out_logits.len() < b {
            out_logits.resize_with(b, || vec![0.0f32; vocab]);
        }
        for t in 0..b {
            if out_logits[t].len() != vocab {
                out_logits[t].resize(vocab, 0.0f32);
            }
            out_logits[t].copy_from_slice(&self.logits_batch[t * vocab..(t + 1) * vocab]);
            if cap > 0.0 {
                let inv_cap = 1.0 / cap;
                for v in &mut out_logits[t] {
                    *v = softcap_logit(*v, cap, inv_cap);
                }
            }
        }
        if let Some(vp) = vp {
            let post_ms = crate::elapsed_ms(t_post0);
            for t in 0..b {
                self.logits_hash = crate::hash_logits_slice(self.logits_hash, &out_logits[t]);
            }
            self.prof_steps += 1;
            vp.emit(post_ms, 0.0);
        }
        Ok(())
    }

    pub fn forward_verify_batch_greedy(
        &mut self,
        tokens: &[u32],
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let b = tokens.len();
        if !(1..=4).contains(&b) {
            return Err("Gemma4 forward_verify_batch expects 1..=4 tokens".into());
        }
        if self.can_dsp_onecall() {
            out_tokens.resize(b, 0);
            return self.run_onecall_step(tokens, out_tokens);
        }
        let use_top2 = self.can_dsp_lm_top2();
        let vp = self.forward_verify_batch_raw(tokens, !use_top2)?;
        let hs = self.model.cfg.hidden_size;
        let vocab = self.model.cfg.vocab_size;
        let cap = self.model.cfg.final_logit_softcapping;
        let t_am0 = vp.as_ref().map(|_| std::time::Instant::now());
        out_tokens.clear();
        out_tokens.reserve(b);
        if use_top2 {
            for t in 0..b {
                let id = match crate::resolve_top2_softcap(self.verify_top2[t], cap) {
                    Some(id) => id,
                    None => {
                        let model = Arc::clone(&self.model);
                        model.invoke_dsp_mat(
                            model.lm_head_dsp_va,
                            model.lm_head_is_q3,
                            model.lm_head_striped,
                            model.lm_head_hi_off,
                            model.lm_head_sc_off,
                            vocab,
                            hs,
                            1,
                            &self.verify_norm[t * hs..(t + 1) * hs],
                            &mut self.logits,
                        )?;
                        argmax_softcap_exact(&self.logits, cap)
                    }
                };
                out_tokens.push(id);
            }
            if let Some(vp) = vp {
                let am_ms = crate::elapsed_ms(t_am0);
                for t in 0..b {
                    self.logits_hash =
                        crate::hash_top2_entry(self.logits_hash, out_tokens[t], self.verify_top2[t]);
                }
                self.prof_steps += 1;
                vp.emit(0.0, am_ms);
            }
        } else {
            for t in 0..b {
                let row = &self.logits_batch[t * vocab..(t + 1) * vocab];
                out_tokens.push(argmax_softcap_exact(row, cap));
            }
            if let Some(vp) = vp {
                let am_ms = crate::elapsed_ms(t_am0);
                self.logits_hash = crate::hash_logits_slice(self.logits_hash, &self.logits_batch[..b * vocab]);
                self.prof_steps += 1;
                vp.emit(0.0, am_ms);
            }
        }
        Ok(())
    }

    pub fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        out_tokens: &mut Vec<u32>,
    ) -> Result<(), String> {
        self.forward_verify_batch_greedy(tokens, out_tokens)
    }

    pub fn commit_verify(&mut self, batch_len: usize, keep_tokens: usize) -> Result<(), String> {
        debug_assert!(keep_tokens >= 1 && keep_tokens <= batch_len);
        self.pos = self.pos - batch_len + keep_tokens;
        self.logits_valid = false;
        Ok(())
    }

    pub fn prefill_spans(&mut self, spans: &[PrefillSpan<'_>]) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        let hs = self.model.cfg.hidden_size;
        for span in spans {
            if let PrefillSpan::Image(embeds) = *span {
                embeds.validate(hs)?;
            }
        }
        let total = spans_len(spans);
        if total == 0 {
            return Ok(());
        }
        if self.pos.saturating_add(total) > self.max_ctx {
            return Err("context length exceeded".into());
        }
        let (rows, _) = flatten_spans(spans, self.pos as u32, false);
        if rows.len() <= 1 {
            for (i, inp) in rows.iter().enumerate() {
                self.forward_row(inp.row, i + 1 == rows.len())?;
            }
            return Ok(());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let ple_total = cfg.num_hidden_layers * ple_dim;
        let first_shared = cfg.first_kv_shared_layer();
        let default_prefill_b = if model.hmx_on { 128usize } else { 32usize };
        let prefill_b: usize = std::env::var("AEGON_HEXAGON_PREFILL_B")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_prefill_b)
            .clamp(1, 128);

        let mut h_in_b = vec![0.0f32; prefill_b * hs];
        let mut h_out_b = vec![0.0f32; prefill_b * hs];
        let mut ple_tok_b = vec![0.0f32; if ple_dim > 0 { prefill_b * ple_total } else { 0 }];
        let mut ple_all_b = vec![0.0f32; if ple_dim > 0 { prefill_b * ple_total } else { 0 }];
        let mut aux_b = vec![0.0f32; prefill_b * (768 + MAX_SLAB_LAYERS * ple_dim)];
        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 17];

        let embed_scale = (hs as f32).sqrt();
        let tok_scale = (ple_dim as f32).sqrt();
        let mp_scale = (hs as f32).powf(-0.5);
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

        struct EmbedPleJob<'a> {
            weights: &'a WeightSource,
            rows: &'a [PrefillInput<'a>],
            h_in_ptr: *mut f32,
            ple_tok_ptr: *mut f32,
            hs: usize,
            ple_dim: usize,
            ple_total: usize,
            embed_scale: f32,
            tok_scale: f32,
            err: std::sync::Mutex<Option<String>>,
        }
        fn embed_ple_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
            let ctx = unsafe { &*(ctx_ptr as *const EmbedPleJob<'_>) };
            let b = ctx.rows.len();
            let chunk = b.div_ceil(n_thr);
            let t0 = tid * chunk;
            let t1 = (t0 + chunk).min(b);
            for t in t0..t1 {
                let ht = unsafe {
                    std::slice::from_raw_parts_mut(ctx.h_in_ptr.add(t * ctx.hs), ctx.hs)
                };
                let ple_tid = match ctx.rows[t].row {
                    PrefillRow::Token(tok) => {
                        if let Err(e) = ctx.weights.lookup_row_f32("embed", tok as usize, ht) {
                            let mut g = ctx.err.lock().unwrap();
                            if g.is_none() { *g = Some(e); }
                            return;
                        }
                        for v in ht.iter_mut() {
                            *v *= ctx.embed_scale;
                        }
                        tok as usize
                    }
                    PrefillRow::Embed(embed) => {
                        ht.copy_from_slice(embed);
                        0
                    }
                };
                if ctx.ple_dim > 0 {
                    let pt = unsafe {
                        std::slice::from_raw_parts_mut(
                            ctx.ple_tok_ptr.add(t * ctx.ple_total),
                            ctx.ple_total,
                        )
                    };
                    if let Err(e) = ctx.weights.lookup_row_f32("ple", ple_tid, pt) {
                        let mut g = ctx.err.lock().unwrap();
                        if g.is_none() { *g = Some(e); }
                        return;
                    }
                    for v in pt.iter_mut() {
                        *v *= ctx.tok_scale;
                    }
                }
            }
        }

        struct PleCombineJob<'a> {
            ple_all_ptr: *mut f32,
            ple_tok_ptr: *const f32,
            ple_proj_norm: &'a [f32],
            b: usize,
            num_layers: usize,
            ple_dim: usize,
            ple_total: usize,
            mp_scale: f32,
            eps: f32,
            inv_sqrt2: f32,
        }
        fn ple_combine_worker(tid: usize, n_thr: usize, ctx_ptr: usize) {
            let ctx = unsafe { &*(ctx_ptr as *const PleCombineJob<'_>) };
            let chunk = ctx.b.div_ceil(n_thr);
            let t0 = tid * chunk;
            let t1 = (t0 + chunk).min(ctx.b);
            if t0 >= t1 {
                return;
            }
            let mut tmp_norm = vec![0.0f32; ctx.ple_dim];
            for t in t0..t1 {
                let base = t * ctx.ple_total;
                for l in 0..ctx.num_layers {
                    let off = base + l * ctx.ple_dim;
                    let sl = unsafe {
                        std::slice::from_raw_parts_mut(ctx.ple_all_ptr.add(off), ctx.ple_dim)
                    };
                    for v in sl.iter_mut() {
                        *v *= ctx.mp_scale;
                    }
                    rmsnorm(sl, ctx.ple_proj_norm, ctx.eps, &mut tmp_norm);
                    let tok_s = unsafe {
                        std::slice::from_raw_parts(ctx.ple_tok_ptr.add(off), ctx.ple_dim)
                    };
                    for i in 0..ctx.ple_dim {
                        sl[i] = (tmp_norm[i] + tok_s[i]) * ctx.inv_sqrt2;
                    }
                }
            }
        }

        let mut prof = crate::dense_profile_enabled().then(Gemma4PrefillProf::default);
        let mut offset = 0usize;
        while offset < rows.len() {
            let t_chunk = std::time::Instant::now();
            let b = (rows.len() - offset).min(prefill_b);
            let pos0 = self.pos;
            if pos0 + b > self.max_ctx {
                return Err("context length exceeded".into());
            }
            let is_final = offset + b == rows.len();

            {
                let job = EmbedPleJob {
                    weights: &model.weights,
                    rows: &rows[offset..offset + b],
                    h_in_ptr: h_in_b.as_mut_ptr(),
                    ple_tok_ptr: ple_tok_b.as_mut_ptr(),
                    hs,
                    ple_dim,
                    ple_total,
                    embed_scale,
                    tok_scale,
                    err: std::sync::Mutex::new(None),
                };
                self.cpu_pool.dispatch(&job, embed_ple_worker);
                if let Some(e) = job.err.into_inner().unwrap() {
                    return Err(e);
                }
            }

            let t_ple = std::time::Instant::now();

            if ple_dim > 0 {
                if model.ple_mp_dsp_va != 0 {
                    let (_, hmx_ran, hmx_fb) = model.invoke_dsp_mat_ex(
                        model.ple_mp_dsp_va,
                        model.ple_mp_is_q3,
                        model.ple_mp_striped,
                        model.ple_mp_hi_off,
                        model.ple_mp_sc_off,
                        ple_total,
                        hs,
                        b,
                        &h_in_b,
                        &mut ple_all_b,
                        model.hmx_on,
                    )?;
                    if let Some(p) = prof.as_mut() {
                        p.hmx_matmuls += hmx_ran;
                        p.hmx_fallbacks += hmx_fb;
                    }
                } else {
                    let ple_mp_view = model.weights.matrix("ple_model_proj")?;
                    for t in 0..b {
                        let ht = &h_in_b[t * hs..(t + 1) * hs];
                        quantize_act_q8_g32(ht, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                        gemv_view_pool(
                            &self.cpu_pool,
                            ple_mp_view,
                            ht,
                            &self.act_q,
                            &self.act_sc,
                            &self.act_sum,
                            &mut ple_all_b[t * ple_total..(t + 1) * ple_total],
                        );
                    }
                }
                let combine_job = PleCombineJob {
                    ple_all_ptr: ple_all_b.as_mut_ptr(),
                    ple_tok_ptr: ple_tok_b.as_ptr(),
                    ple_proj_norm: &model.ple_proj_norm,
                    b,
                    num_layers: cfg.num_hidden_layers,
                    ple_dim,
                    ple_total,
                    mp_scale,
                    eps: cfg.rms_norm_eps,
                    inv_sqrt2,
                };
                self.cpu_pool.dispatch(&combine_job, ple_combine_worker);
            }

            let t_rope = std::time::Instant::now();

            let off_cos_s = 0usize;
            let off_sin_s = b * 128;
            let off_cos_f = b * 256;
            let off_sin_f = b * 512;
            let off_ple_slab = b * 768;
            for t in 0..b {
                let pos_f = (pos0 + t) as f32;
                for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    aux_b[off_cos_s + t * 128 + i] = ang.cos();
                    aux_b[off_sin_s + t * 128 + i] = ang.sin();
                }
                for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    aux_b[off_cos_f + t * 256 + i] = ang.cos();
                    aux_b[off_sin_f + t * 256 + i] = ang.sin();
                }
            }

            let t_slabs = std::time::Instant::now();

            for slab in &model.slabs {
                if slab.start_layer >= first_shared {
                    break;
                }
                let mut sd = slab.desc_template;
                sd.pos = pos0 as u32;
                sd.kv_dsp_va = self.kv_dsp_va as u32;
                let active_end = slab.end_layer.min(first_shared);
                let n_l = active_end - slab.start_layer;
                sd.num_layers = n_l as u32;

                let mut aux_f32_len = off_ple_slab;
                if ple_dim > 0 {
                    for li in 0..n_l {
                        let l = slab.start_layer + li;
                        for t in 0..b {
                            let src = &ple_all_b[t * ple_total + l * ple_dim..t * ple_total + (l + 1) * ple_dim];
                            let dst_off = off_ple_slab + (li * b + t) * ple_dim;
                            aux_b[dst_off..dst_off + ple_dim].copy_from_slice(src);
                        }
                    }
                    aux_f32_len += n_l * b * ple_dim;
                }

                let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                    ((&mut dummy_in as *mut u32).cast(), 4usize)
                } else {
                    (slab.ptr.cast(), slab.size)
                };
                let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                    ((&mut dummy_out as *mut u32).cast(), 4usize)
                } else {
                    (self.kv_ptr.cast(), self.kv_size)
                };

                let mut args = [
                    RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                    RemoteArg { buf: RemoteBuf { pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(), n_len: std::mem::size_of::<SlabDesc>() } },
                    RemoteArg { buf: RemoteBuf { pv: aux_b.as_ptr() as *mut c_void, n_len: aux_f32_len * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: h_in_b.as_ptr() as *mut c_void, n_len: b * hs * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: h_out_b.as_mut_ptr().cast(), n_len: b * hs * 4 } },
                    RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                    RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                ];
                model.rpc.invoke(model.dsp_handle, 13, 4, 3, &mut args)?;
                if let Some(p) = prof.as_mut() {
                    p.dsp_ticks += stats[1];
                    for (sum, v) in p.sub_ticks.iter_mut().zip(&stats[4..11]) {
                        *sum += v;
                    }
                    p.hmx_matmuls += stats[11];
                    p.hmx_fallbacks += stats[12];
                    for (sum, v) in p.attn_sub_ticks.iter_mut().zip(&stats[13..17]) {
                        *sum += v;
                    }
                }
                h_in_b[..b * hs].copy_from_slice(&h_out_b[..b * hs]);
            }

            if let Some(p) = prof.as_mut() {
                p.chunks += 1;
                p.embed += t_ple - t_chunk;
                p.ple += t_rope - t_ple;
                p.rope += t_slabs - t_rope;
                p.slabs += t_slabs.elapsed();
            }
            let t_final = std::time::Instant::now();

            if is_final {
                let last_t = b - 1;
                let last_pos = pos0 + last_t;
                self.h.copy_from_slice(&h_in_b[last_t * hs..b * hs]);

                let pos_f = last_pos as f32;
                for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    self.aux_buf[i] = ang.cos();
                    self.aux_buf[128 + i] = ang.sin();
                }
                for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
                    let ang = pos_f * inv_f;
                    self.aux_buf[256 + i] = ang.cos();
                    self.aux_buf[512 + i] = ang.sin();
                }

                for slab in &model.slabs {
                    if slab.start_layer < first_shared {
                        continue;
                    }
                    let mut sd = slab.desc_template;
                    sd.pos = last_pos as u32;
                    sd.kv_dsp_va = self.kv_dsp_va as u32;
                    let n_l = slab.end_layer - slab.start_layer;
                    sd.num_layers = n_l as u32;

                    if ple_dim > 0 {
                        let base = last_t * ple_total;
                        let src = &ple_all_b[base + slab.start_layer * ple_dim..base + (slab.start_layer + n_l) * ple_dim];
                        self.aux_buf[768..768 + n_l * ple_dim].copy_from_slice(src);
                    }

                    let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                        ((&mut dummy_in as *mut u32).cast(), 4usize)
                    } else {
                        (slab.ptr.cast(), slab.size)
                    };
                    let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                        ((&mut dummy_out as *mut u32).cast(), 4usize)
                    } else {
                        (self.kv_ptr.cast(), self.kv_size)
                    };

                    let mut args = [
                        RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                        RemoteArg { buf: RemoteBuf { pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(), n_len: std::mem::size_of::<SlabDesc>() } },
                        RemoteArg { buf: RemoteBuf { pv: self.aux_buf.as_ptr() as *mut c_void, n_len: self.aux_buf.len() * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: self.h.as_ptr() as *mut c_void, n_len: hs * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: self.h_out.as_mut_ptr().cast(), n_len: hs * 4 } },
                        RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                        RemoteArg { buf: RemoteBuf { pv: stats.as_mut_ptr().cast(), n_len: std::mem::size_of_val(&stats) } },
                    ];
                    model.rpc.invoke(model.dsp_handle, 4, 4, 3, &mut args)?;
                    self.h.copy_from_slice(&self.h_out);
                }

                rmsnorm(&self.h, &model.final_norm, cfg.rms_norm_eps, &mut self.norm_buf);
                self.verify_norm[..hs].copy_from_slice(&self.norm_buf);
                if model.lm_head_dsp_va != 0 {
                    model.invoke_dsp_mat(
                        model.lm_head_dsp_va,
                        model.lm_head_is_q3,
                        model.lm_head_striped,
                        model.lm_head_hi_off,
                        model.lm_head_sc_off,
                        cfg.vocab_size,
                        hs,
                        1,
                        &self.norm_buf,
                        &mut self.logits,
                    )?;
                } else {
                    quantize_act_q8_g32(&self.norm_buf, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                    let embed_view = model.weights.matrix("embed")?;
                    gemv_view_pool(
                        &self.cpu_pool,
                        embed_view,
                        &self.norm_buf,
                        &self.act_q,
                        &self.act_sc,
                        &self.act_sum,
                        &mut self.logits,
                    );
                }
                if cfg.final_logit_softcapping > 0.0 {
                    let cap = cfg.final_logit_softcapping;
                    let inv_cap = 1.0 / cap;
                    for v in &mut self.logits {
                        let x = *v * inv_cap;
                        let t = if x >= 4.97 {
                            1.0
                        } else if x <= -4.97 {
                            -1.0
                        } else {
                            let x2 = x * x;
                            x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))
                                / (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)))
                        };
                        *v = cap * t;
                    }
                }
                self.logits_valid = true;
            } else {
                self.logits_valid = false;
            }

            if let Some(p) = prof.as_mut() {
                p.last += t_final.elapsed();
            }
            self.pos += b;
            offset += b;
        }
        if let Some(p) = prof {
            p.emit(rows.len());
        }
        Ok(())
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_spans(&[PrefillSpan::Tokens(tokens)])
    }

    pub fn yield_dsp(&mut self) {
        self.model.yield_dsp();
    }

    pub fn forward_token(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        self.model.ensure_dsp_active()?;
        self.forward_row(PrefillRow::Token(token_id), compute_logits)
    }

    pub fn forward_token_argmax(&mut self, token_id: u32) -> Result<u32, String> {
        self.model.ensure_dsp_active()?;
        if self.can_dsp_onecall() {
            let mut out = [0u32; 1];
            self.run_onecall_step(&[token_id], &mut out)?;
            return Ok(out[0]);
        }
        if !self.can_dsp_lm_top2() {
            self.forward_row(PrefillRow::Token(token_id), true)?;
            return Ok(argmax_raw(&self.logits));
        }
        self.forward_row_impl(PrefillRow::Token(token_id), true, true)
    }

    fn forward_row(&mut self, row: PrefillRow<'_>, compute_logits: bool) -> Result<(), String> {
        let _ = self.forward_row_impl(row, compute_logits, false)?;
        Ok(())
    }

    fn forward_row_impl(&mut self, row: PrefillRow<'_>, compute_logits: bool, top2_only: bool) -> Result<u32, String> {
        let pos = self.pos;
        if pos >= self.max_ctx {
            return Err("context length exceeded".into());
        }
        let model = Arc::clone(&self.model);
        let cfg = &model.cfg;
        let hs = cfg.hidden_size;

        let prof = self.profile && compute_logits;
        let t_tok0 = prof.then(std::time::Instant::now);
        let flt0 = if prof { crate::process_page_faults() } else { (0, 0) };
        let mut ple_dsp_ticks = 0u64;
        let ple_tid = match row {
            PrefillRow::Token(token_id) => {
                model.weights.lookup_row_f32("embed", token_id as usize, &mut self.h)?;
                let embed_scale = (hs as f32).sqrt();
                for v in &mut self.h {
                    *v *= embed_scale;
                }
                token_id as usize
            }
            PrefillRow::Embed(embed) => {
                self.h.copy_from_slice(embed);
                0
            }
        };

        let ple_dim = cfg.hidden_size_per_layer_input;
        if ple_dim > 0 {
            let ple_total = cfg.num_hidden_layers * ple_dim;
            model.weights.lookup_row_f32("ple", ple_tid, &mut self.ple_tok)?;
            let tok_scale = (ple_dim as f32).sqrt();
            for v in &mut self.ple_tok {
                *v *= tok_scale;
            }

            if model.ple_mp_dsp_va != 0 {
                ple_dsp_ticks = model.invoke_dsp_mat(
                    model.ple_mp_dsp_va,
                    model.ple_mp_is_q3,
                    model.ple_mp_striped,
                    model.ple_mp_hi_off,
                    model.ple_mp_sc_off,
                    ple_total,
                    hs,
                    1,
                    &self.h,
                    &mut self.ple_all,
                )?;
            } else {
                quantize_act_q8_g32(&self.h, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                let ple_mp_view = model.weights.matrix("ple_model_proj")?;
                gemv_view_pool(
                    &self.cpu_pool,
                    ple_mp_view,
                    &self.h,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.ple_all,
                );
            }
            let mp_scale = (hs as f32).powf(-0.5);
            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            for l in 0..cfg.num_hidden_layers {
                let sl = &mut self.ple_all[l * ple_dim..(l + 1) * ple_dim];
                for v in sl.iter_mut() {
                    *v *= mp_scale;
                }
                rmsnorm(sl, &model.ple_proj_norm, cfg.rms_norm_eps, &mut self.ple_tmp_norm);
                let tok_s = &self.ple_tok[l * ple_dim..(l + 1) * ple_dim];
                for i in 0..ple_dim {
                    sl[i] = (self.ple_tmp_norm[i] + tok_s[i]) * inv_sqrt2;
                }
            }
        }
        let ple_ms = crate::elapsed_ms(t_tok0);
        let (dmin, dmaj) = if prof {
            let flt1 = crate::process_page_faults();
            let dmin = flt1.0.saturating_sub(flt0.0);
            let dmaj = flt1.1.saturating_sub(flt0.1);
            self.prof_minflt += dmin;
            self.prof_majflt += dmaj;
            (dmin, dmaj)
        } else {
            (0, 0)
        };

        let pos_f = pos as f32;
        for (i, &inv_f) in model.inv_freq_sliding.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.aux_buf[i] = ang.cos();
            self.aux_buf[128 + i] = ang.sin();
        }
        for (i, &inv_f) in model.inv_freq_full.iter().enumerate() {
            let ang = pos_f * inv_f;
            self.aux_buf[256 + i] = ang.cos();
            self.aux_buf[512 + i] = ang.sin();
        }

        let t_dsp0 = prof.then(std::time::Instant::now);
        let mut dsp_ticks = 0u64;
        let mut dsp_cycles = 0u64;
        let mut sub_ticks = [0u64; 7];
        let max_layer = if compute_logits {
            cfg.num_hidden_layers
        } else {
            cfg.first_kv_shared_layer()
        };

        let mut dummy_in = 0u32;
        let mut dummy_out = 0u32;
        let mut stats = [0u64; 11];
        for slab in &model.slabs {
            if slab.start_layer >= max_layer {
                break;
            }
            let mut sd = slab.desc_template;
            sd.pos = pos as u32;
            sd.kv_dsp_va = self.kv_dsp_va as u32;
            let active_end = slab.end_layer.min(max_layer);
            sd.num_layers = (active_end - slab.start_layer) as u32;

            if ple_dim > 0 {
                let n_l = sd.num_layers as usize;
                let src = &self.ple_all[slab.start_layer * ple_dim..(slab.start_layer + n_l) * ple_dim];
                self.aux_buf[768..768 + n_l * ple_dim].copy_from_slice(src);
            }

            let (slab_arg_ptr, slab_arg_len) = if sd.slab_dsp_va != 0 {
                ((&mut dummy_in as *mut u32).cast(), 4usize)
            } else {
                (slab.ptr.cast(), slab.size)
            };
            let (kv_arg_ptr, kv_arg_len) = if sd.kv_dsp_va != 0 {
                ((&mut dummy_out as *mut u32).cast(), 4usize)
            } else {
                (self.kv_ptr.cast(), self.kv_size)
            };

            let mut args = [
                RemoteArg { buf: RemoteBuf { pv: slab_arg_ptr, n_len: slab_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: (&sd as *const SlabDesc as *mut SlabDesc).cast(),
                        n_len: std::mem::size_of::<SlabDesc>(),
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.aux_buf.as_ptr() as *mut c_void,
                        n_len: self.aux_buf.len() * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h.as_ptr() as *mut c_void,
                        n_len: hs * 4,
                    },
                },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: self.h_out.as_mut_ptr().cast(),
                        n_len: hs * 4,
                    },
                },
                RemoteArg { buf: RemoteBuf { pv: kv_arg_ptr, n_len: kv_arg_len } },
                RemoteArg {
                    buf: RemoteBuf {
                        pv: stats.as_mut_ptr().cast(),
                        n_len: std::mem::size_of_val(&stats),
                    },
                },
            ];
            model.rpc.invoke(model.dsp_handle, 4, 4, 3, &mut args)?;
            if prof {
                dsp_cycles += stats[0];
                dsp_ticks += stats[1];
                for k in 0..7 {
                    sub_ticks[k] += stats[4 + k];
                }
            }
            self.h.copy_from_slice(&self.h_out);
        }
        let dsp_wall_ms = crate::elapsed_ms(t_dsp0);

        let t_lm0 = prof.then(std::time::Instant::now);
        let mut lm_dsp_ticks = 0u64;
        let mut argmax_id = 0u32;
        let mut argmax_ms = 0.0f64;
        let mut top2_res = crate::DspTop2::default();
        if compute_logits {
            rmsnorm(&self.h, &model.final_norm, cfg.rms_norm_eps, &mut self.norm_buf);
            self.verify_norm[..hs].copy_from_slice(&self.norm_buf);
            if top2_only && self.can_dsp_lm_top2() {
                let mut t2 = [crate::DspTop2::default(); 1];
                lm_dsp_ticks = model.invoke_dsp_mat_top2(
                    model.lm_head_dsp_va,
                    model.lm_head_striped,
                    model.lm_head_sc_off,
                    cfg.vocab_size,
                    hs,
                    1,
                    &self.norm_buf,
                    &mut t2,
                )?;
                top2_res = t2[0];
                let t_am0 = prof.then(std::time::Instant::now);
                let cap = cfg.final_logit_softcapping;
                argmax_id = match crate::resolve_top2_softcap(top2_res, cap) {
                    Some(id) => id,
                    None => {
                        model.invoke_dsp_mat(
                            model.lm_head_dsp_va,
                            model.lm_head_is_q3,
                            model.lm_head_striped,
                            model.lm_head_hi_off,
                            model.lm_head_sc_off,
                            cfg.vocab_size,
                            hs,
                            1,
                            &self.norm_buf,
                            &mut self.logits,
                        )?;
                        argmax_softcap_exact(&self.logits, cap)
                    }
                };
                argmax_ms = crate::elapsed_ms(t_am0);
            } else if model.lm_head_dsp_va != 0 {
                lm_dsp_ticks = model.invoke_dsp_mat(
                    model.lm_head_dsp_va,
                    model.lm_head_is_q3,
                    model.lm_head_striped,
                    model.lm_head_hi_off,
                    model.lm_head_sc_off,
                    cfg.vocab_size,
                    hs,
                    1,
                    &self.norm_buf,
                    &mut self.logits,
                )?;
            } else {
                quantize_act_q8_g32(&self.norm_buf, &mut self.act_q, &mut self.act_sc, &mut self.act_sum);
                let embed_view = model.weights.matrix("embed")?;
                gemv_view_pool(
                    &self.cpu_pool,
                    embed_view,
                    &self.norm_buf,
                    &self.act_q,
                    &self.act_sc,
                    &self.act_sum,
                    &mut self.logits,
                );
            }
            if !(top2_only && self.can_dsp_lm_top2()) && cfg.final_logit_softcapping > 0.0 {
                let cap = cfg.final_logit_softcapping;
                let inv_cap = 1.0 / cap;
                for v in &mut self.logits {
                    let x = *v * inv_cap;
                    let t = if x >= 4.97 {
                        1.0
                    } else if x <= -4.97 {
                        -1.0
                    } else {
                        let x2 = x * x;
                        x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))
                            / (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)))
                    };
                    *v = cap * t;
                }
            }
        }
        let lm_ms = crate::elapsed_ms(t_lm0);
        if prof {
            if top2_only && self.can_dsp_lm_top2() {
                self.logits_hash = crate::hash_top2_entry(self.logits_hash, argmax_id, top2_res);
            } else {
                self.logits_hash = crate::hash_logits_slice(self.logits_hash, &self.logits);
            }
            self.prof_steps += 1;
            let dsp_kern_ms = crate::ticks_to_ms(dsp_ticks);
            let dsp_mhz = if dsp_ticks > 0 {
                (dsp_cycles as f64 / (dsp_ticks as f64 / 19_200_000.0)) / 1e6
            } else {
                0.0
            };
            eprintln!(
                "[prof B=1 pos={pos}] ple={ple_ms:.1}(dsp={:.1} flt={dmin}/{dmaj}) dsp={dsp_kern_ms:.1}({dsp_mhz:.0}MHz) [qkv={:.1} attn={:.1} o={:.1} gu={:.1} geglu={:.1} dn={:.1} ple_d={:.1}] rpc={:.1} lm={lm_ms:.1}(dsp={:.1}) argmax={argmax_ms:.2}",
                crate::ticks_to_ms(ple_dsp_ticks),
                crate::ticks_to_ms(sub_ticks[0]), crate::ticks_to_ms(sub_ticks[1]), crate::ticks_to_ms(sub_ticks[2]),
                crate::ticks_to_ms(sub_ticks[3]), crate::ticks_to_ms(sub_ticks[4]), crate::ticks_to_ms(sub_ticks[5]), crate::ticks_to_ms(sub_ticks[6]),
                dsp_wall_ms - dsp_kern_ms,
                crate::ticks_to_ms(lm_dsp_ticks),
            );
        }

        self.pos += 1;
        self.logits_valid = compute_logits && !(top2_only && self.can_dsp_lm_top2());
        Ok(argmax_id)
    }
}

impl KvStateHandoff for Gemma4HexagonSession {
    fn handoff_arch(&self) -> &'static str {
        "gemma4"
    }

    fn export_state(&mut self, out: &mut HandoffState) -> Result<(), String> {
        if self.pos > 0 {
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut sync_args)?;
        }
        let kv_slice = unsafe { std::slice::from_raw_parts(self.kv_ptr, self.kv_size) };
        let logits = if self.logits_valid { &self.logits[..] } else { &[] };
        export_gemma4_kv_from_hexagon_buf(
            kv_slice,
            &self.model.kv_layout,
            self.pos,
            logits,
            out,
        )
    }

    fn import_state(&mut self, st: &HandoffState) -> Result<(), String> {
        if self.pos > 0 {
            let mut drain_args = [RemoteArg {
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            let _ = self.model.rpc.invoke(self.model.dsp_handle, 6, 0, 1, &mut drain_args);
        }
        let kv_slice = unsafe { std::slice::from_raw_parts_mut(self.kv_ptr, self.kv_size) };
        import_gemma4_kv_to_hexagon_buf(
            st,
            &self.model.kv_layout,
            self.max_ctx,
            self.model.cfg.sliding_window,
            self.model.cfg.vocab_size,
            kv_slice,
        )?;
        if st.pos > 0 {
            let mut sync_args = [RemoteArg {
                buf: RemoteBuf { pv: self.kv_ptr.cast(), n_len: self.kv_size },
            }];
            if let Err(e) = self.model.rpc.invoke(self.model.dsp_handle, 6, 1, 0, &mut sync_args) {
                self.reset();
                return Err(format!("gemma4 hexagon cache sync failed during import_state: {e}"));
            }
        }
        self.pos = st.pos;
        if !st.logits.is_empty() {
            self.logits.copy_from_slice(&st.logits);
            self.logits_valid = true;
        } else {
            self.logits.fill(0.0);
            self.logits_valid = false;
        }
        Ok(())
    }
}

impl Drop for Gemma4HexagonSession {
    fn drop(&mut self) {
        if self.profile && self.prof_steps > 0 {
            eprintln!("[dense-prof] logits hash {:016x}", self.logits_hash);
            eprintln!("[dense-prof] faults min={} maj={}", self.prof_minflt, self.prof_majflt);
        }
        if self.kv_dsp_va != 0 {
            self.model.rpc.unmap_static(self.kv_dsp_va, self.kv_size);
        }
        self.model.rpc.free_rpcmem(self.kv_ptr);
    }
}

