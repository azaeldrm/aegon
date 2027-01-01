use super::*;

pub(super) struct PleLayerWeights {
    pub(super) key_proj: String,
    pub(super) value_proj: String,
    pub(super) norm_key: Vec<f32>,
    pub(super) norm_query: Vec<f32>,
    pub(super) norm_conv: Vec<f32>,
    pub(super) conv1d: Vec<f32>,
}

pub(crate) struct ExpertNames {
    pub(crate) is_aegon_q2g32: bool,
    pub(crate) is_aegon_q2g64: bool,
    pub(crate) is_aegon_3d: bool,
    pub(crate) is_fitq: bool,
    pub(crate) fitq_shared_gu_in: bool,
    pub(crate) fitq_payload_bytes: Option<Vec<usize>>,
    pub(crate) aegon_homo_dtype: Option<ExpertDType>,
    pub(crate) aegon_mixed_dtypes: Option<Vec<ExpertDType>>,
    pub(crate) exp_fmt: u32,
    pub(crate) down_fmt: u32,
    pub(crate) hs: usize,
    pub(crate) inter: usize,
    pub(crate) exps_had_log2: u32,
    pub(crate) gate: String,
    pub(crate) up: String,
    pub(crate) down: String,
    pub(crate) gate_is_q4k: bool,
    pub(crate) up_is_q4k: bool,
    pub(crate) down_is_q4k: bool,
    pub(crate) gate_bytes: usize,
    pub(crate) up_bytes: usize,
    pub(crate) down_bytes: usize,
}

impl ExpertNames {
    #[inline]
    pub(crate) fn is_aegon(&self) -> bool {
        self.aegon_homo_dtype.is_some()
            || self.aegon_mixed_dtypes.is_some()
            || self.is_aegon_q2g32
            || self.is_aegon_q2g64
    }

    #[inline]
    pub(crate) fn is_aegon_mixed(&self) -> bool {
        self.aegon_mixed_dtypes.is_some()
    }

    #[inline]
    pub(crate) fn aegon_homogeneous_dtype(&self) -> Option<ExpertDType> {
        if let Some(dt) = self.aegon_homo_dtype {
            Some(dt)
        } else if self.aegon_mixed_dtypes.is_some() {
            None
        } else if self.is_aegon_q2g64 {
            Some(ExpertDType::Q2G64)
        } else if self.is_aegon_q2g32 {
            Some(ExpertDType::Q2G32)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn expert_dtype(&self, eid: u32) -> Option<ExpertDType> {
        if let Some(dt) = self.aegon_homo_dtype {
            Some(dt)
        } else if let Some(ref dts) = self.aegon_mixed_dtypes {
            dts.get(eid as usize).copied()
        } else if self.is_aegon_q2g64 {
            Some(ExpertDType::Q2G64)
        } else if self.is_aegon_q2g32 {
            Some(ExpertDType::Q2G32)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn max_payload_bytes(&self) -> usize {
        if let Some(ref fb) = self.fitq_payload_bytes {
            fb.iter().copied().max().unwrap_or(0)
        } else if let Some(ref dts) = self.aegon_mixed_dtypes {
            dts.iter()
                .map(|dt| dt.record_bytes(self.hs, self.inter))
                .max()
                .unwrap_or(0)
        } else {
            self.gate_bytes + self.up_bytes + self.down_bytes
        }
    }

    #[inline]
    pub(crate) fn stripe_spec(&self) -> ExpertStripeSpec {
        ExpertStripeSpec {
            exp_fmt: self.exp_fmt,
            down_fmt: self.down_fmt,
            hs: self.hs,
            inter: self.inter,
            gate_bytes: self.gate_bytes,
            up_bytes: self.up_bytes,
            down_bytes: self.down_bytes,
        }
    }
}

pub(super) fn inspect_layer_experts(
    weights: &WeightSource,
    cfg: &Qwen4MoeConfig,
    layer: usize,
) -> Result<ExpertNames, String> {
    let p = format!("blk.{layer}");
    let g_name = format!("{p}.ffn_gate_exps.weight");
    let u_name = format!("{p}.ffn_up_exps.weight");
    let d_name = format!("{p}.ffn_down_exps.weight");
    if weights.has_fitq_experts(layer) {
        let count = weights.fitq_expert_count(layer)?;
        if count == 0 {
            return Err(format!("layer {layer} has empty FITQ expert table"));
        }
        if count != cfg.num_experts {
            return Err(format!(
                "layer {layer} FITQ expert count {count} != config num_experts {}",
                cfg.num_experts
            ));
        }
        let mut payload_bytes = Vec::with_capacity(count);
        for eid in 0..count {
            let loc = weights.fitq_expert_location(layer, eid)?;
            payload_bytes.push(loc.payload_len);
        }
        let shared_gu_in = weights.fitq_layer_shared_gu_in(layer);
        return Ok(ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: false,
            is_aegon_3d: false,
            is_fitq: true,
            fitq_shared_gu_in: shared_gu_in,
            fitq_payload_bytes: Some(payload_bytes),
            aegon_homo_dtype: None,
            aegon_mixed_dtypes: None,
            exp_fmt: Q4_EXP_MODE_FITQ,
            down_fmt: Q4_EXP_MODE_FITQ,
            hs: cfg.hidden_size,
            inter: cfg.moe_intermediate_size,
            exps_had_log2: 0,
            gate: g_name,
            up: u_name,
            down: d_name,
            gate_is_q4k: false,
            up_is_q4k: false,
            down_is_q4k: false,
            gate_bytes: 0,
            up_bytes: 0,
            down_bytes: 0,
        });
    }
    if weights.has_aegon_experts(layer) {
        let dtypes = weights.layer_expert_dtypes(layer)?;
        if dtypes.is_empty() {
            return Err(format!("layer {layer} has empty .aegon expert table"));
        }
        if dtypes.len() != cfg.num_experts {
            return Err(format!(
                "layer {layer} expert count {} != config num_experts {}",
                dtypes.len(),
                cfg.num_experts
            ));
        }
        for (eid, &dt) in dtypes.iter().enumerate() {
            if dt == ExpertDType::Q4G32 {
                return Err(format!(
                    "Hexagon Qwen4 MoE does not support Q4_G32 routed expert ({layer}, {eid})"
                ));
            }
        }
        let raw_had = weights.layer_expert_had_log2(layer);
        let first_dt = dtypes[0];
        let homogeneous = dtypes.iter().all(|&dt| dt == first_dt);
        let exp_key = if homogeneous {
            first_dt.tensor_name(layer)
        } else {
            format!("{p}.exps_map")
        };
        let exps_had_log2 = validate_had_log2(&exp_key, raw_had, cfg.hidden_size)?;
        validate_had_log2(&exp_key, exps_had_log2, cfg.moe_intermediate_size)?;

        if homogeneous {
            let g_bytes = first_dt.gate_bytes(cfg.hidden_size, cfg.moe_intermediate_size);
            let d_bytes = first_dt.down_bytes(cfg.hidden_size, cfg.moe_intermediate_size);
            let fmt = match first_dt {
                ExpertDType::Q2G32 => 2,
                ExpertDType::Q2G64 => 3,
                ExpertDType::Q3G32 => 4,
                ExpertDType::Q4G32 => unreachable!(),
            };
            Ok(ExpertNames {
                is_aegon_q2g32: first_dt == ExpertDType::Q2G32,
                is_aegon_q2g64: first_dt == ExpertDType::Q2G64,
                is_aegon_3d: false,
                is_fitq: false,
                fitq_shared_gu_in: false,
                fitq_payload_bytes: None,
                aegon_homo_dtype: Some(first_dt),
                aegon_mixed_dtypes: None,
                exp_fmt: fmt,
                down_fmt: fmt,
                hs: cfg.hidden_size,
                inter: cfg.moe_intermediate_size,
                exps_had_log2,
                gate: g_name,
                up: u_name,
                down: d_name,
                gate_is_q4k: false,
                up_is_q4k: false,
                down_is_q4k: false,
                gate_bytes: g_bytes,
                up_bytes: g_bytes,
                down_bytes: d_bytes,
            })
        } else {
            Ok(ExpertNames {
                is_aegon_q2g32: false,
                is_aegon_q2g64: false,
                is_aegon_3d: false,
                is_fitq: false,
                fitq_shared_gu_in: false,
                fitq_payload_bytes: None,
                aegon_homo_dtype: None,
                aegon_mixed_dtypes: Some(dtypes),
                exp_fmt: 5,
                down_fmt: 5,
                hs: cfg.hidden_size,
                inter: cfg.moe_intermediate_size,
                exps_had_log2,
                gate: g_name,
                up: u_name,
                down: d_name,
                gate_is_q4k: false,
                up_is_q4k: false,
                down_is_q4k: false,
                gate_bytes: 0,
                up_bytes: 0,
                down_bytes: 0,
            })
        }
    } else {
        let inspect_exp = |name: &str| -> Result<(bool, usize), String> {
            match weights.expert_matrix(name, 0)? {
                TensorView::Gguf {
                    ggml_type: aegon_core::gguf::GgmlType::Q2K,
                    bytes,
                    ..
                } => Ok((false, bytes.len())),
                TensorView::Gguf {
                    ggml_type: aegon_core::gguf::GgmlType::Q4K,
                    bytes,
                    ..
                } => Ok((true, bytes.len())),
                TensorView::Gguf { ggml_type, .. } => Err(format!(
                    "Hexagon Qwen4 MoE unsupported expert quant {ggml_type:?} in {name}"
                )),
                _ => Err(format!("expected GGUF tensor for {name}")),
            }
        };
        let (gate_is_q4k, gate_bytes) = inspect_exp(&g_name)?;
        let (up_is_q4k, up_bytes) = inspect_exp(&u_name)?;
        let (down_is_q4k, down_bytes) = inspect_exp(&d_name)?;
        Ok(ExpertNames {
            is_aegon_q2g32: false,
            is_aegon_q2g64: false,
            is_aegon_3d: false,
            is_fitq: false,
            fitq_shared_gu_in: false,
            fitq_payload_bytes: None,
            aegon_homo_dtype: None,
            aegon_mixed_dtypes: None,
            exp_fmt: 0,
            down_fmt: 0,
            hs: cfg.hidden_size,
            inter: cfg.moe_intermediate_size,
            exps_had_log2: 0,
            gate: g_name,
            up: u_name,
            down: d_name,
            gate_is_q4k,
            up_is_q4k,
            down_is_q4k,
            gate_bytes,
            up_bytes,
            down_bytes,
        })
    }
}

pub struct Qwen4MoeHexagonModel {
    pub weights: WeightSource,
    pub cfg: Qwen4MoeConfig,
    pub tokenizer: AegonTokenizer,
    pub rpc: Arc<FastRpc>,
    pub dsp_handle: u64,
    pub vtcm_bytes: u64,
    pub(super) va_window_bytes: u64,
    pub(super) dsp_lease: DspResourceLease,
    pub(super) slabs: Vec<Qwen4RpcSlab>,
    pub(super) layer_descs: Vec<Qwen4LayerDesc>,
    pub(super) expert_names: Vec<ExpertNames>,
    pub(super) max_expert_bytes: usize,
    pub(super) ple_weights: Vec<Option<PleLayerWeights>>,
    pub(super) output_hc_norm: Vec<f32>,
    pub(super) output_hc_down: String,
    pub(super) output_hc_up: String,
    pub(super) output_hc_ptr: *mut u8,
    pub(super) output_hc_size: usize,
    pub(super) output_hc_dsp_va: u64,
    pub(super) output_hc_norm_off: u32,
    pub(super) output_hc_down_qs_off: u32,
    pub(super) output_hc_down_sc_off: u32,
    pub(super) output_hc_up_qs_off: u32,
    pub(super) output_hc_up_sc_off: u32,
    pub(super) ple_dsp_ptr: *mut u8,
    pub(super) ple_dsp_size: usize,
    pub(super) ple_dsp_va: u64,
    pub(super) ple_norm_key_off: u32,
    pub(super) ple_key_qs_off: u32,
    pub(super) ple_key_sc_off: u32,
    pub(super) ple_val_qs_off: u32,
    pub(super) ple_val_sc_off: u32,
    pub(super) ple_val_out_off: u32,
    pub(super) lm_head_name: String,
    pub(super) lm_head_ptr: *mut u8,
    pub(super) lm_head_size: usize,
    pub(super) lm_head_dsp_va: u64,
    pub(super) lm_head_sc_off: u32,
    pub(super) kv_format: KvFormat,
    pub state_layout: Qwen4MoeHexStateLayout,
    pub(super) state_total_bytes: usize,
    pub(super) layer_snap_offs: Vec<(u32, u32)>,
    pub(super) layer_dn_idx: Vec<Option<usize>>,
    pub(super) snap_step_stride: usize,
    pub(super) n_recurrent: usize,
    pub(super) snap_input_row_bytes: usize,
    pub(super) restore_entries: Vec<Qwen4RestoreEntry>,
    pub(super) can_batch_method16: bool,
    pub(super) inv_freq: Vec<f32>,
    pub(super) mem_at_load: Option<(u64, u64)>,
    pub(super) aux_tap_tracker: AuxTapOwnerTracker,
}

unsafe impl Send for Qwen4MoeHexagonModel {}
unsafe impl Sync for Qwen4MoeHexagonModel {}

impl Qwen4MoeHexagonModel {
    #[inline]
    pub fn pinned_trunk_bytes(&self) -> u64 {
        let slabs: u64 = self.slabs.iter().map(|s| s.size as u64).sum();
        slabs
            .saturating_add(self.lm_head_size as u64)
            .saturating_add(self.output_hc_size as u64)
            .saturating_add(self.ple_dsp_size as u64)
    }

    #[inline]
    pub fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    pub fn load(weights: WeightSource, dsp_dir: &str, max_ctx: usize) -> Result<Self, String> {
        let kv_format = hex_kv_format_from_env()?;
        let mem_at_load = read_system_memory();
        let cfg = weights.load_qwen4_moe_config()?;
        validate_qwen4_moe_hexagon_config(&cfg)?;
        if !cfg.ple_layers.is_empty() && crate::ple_random_enabled() {
            let _ = weights.advise_tensor_random("per_layer_token_embd.weight");
        }
        if max_ctx == 0 {
            return Err("qwen4 moe hexagon: max_ctx must be > 0".into());
        }
        let max_fit = max_hexagon_ctx(&weights, kv_format, 0)?;
        if max_ctx > max_fit {
            let mode = match kv_format {
                KvFormat::Q8G32 => "q8",
                KvFormat::F16 => "fp",
            };
            return Err(format!(
                "qwen4 moe hexagon: requested max_ctx {max_ctx} exceeds 32-bit DSP VA / {mode} kernel limit (largest that fits: {max_fit})"
            ));
        }
        let planned = planned_qwen4_moe_hexagon_bytes_with_format(&weights, max_ctx, kv_format)?;
        aegon_core::mem_guard::check_pinned_memory(planned, Some("try --backend cpu"))?;
        let tokenizer = weights.load_tokenizer()?;
        let output_hc_norm = weights.read_f32_vec("output_hc_norm.weight")?;
        let lm_head_name = if cfg.tie_word_embeddings {
            "token_embd.weight".to_string()
        } else {
            "output.weight".to_string()
        };
        let ohc_down_name = "output_hc_down.weight";
        let ohc_up_name = "output_hc_up.weight";
        validate_host_had_log2(&lm_head_name, weights.hadamard_log2(&lm_head_name), cfg.hidden_size)?;
        validate_host_had_log2(ohc_down_name, weights.hadamard_log2(ohc_down_name), cfg.hc_hidden_size())?;
        validate_host_had_log2(ohc_up_name, weights.hadamard_log2(ohc_up_name), cfg.hc_lowrank)?;
        let ple_dim = cfg.ple_embed_dim();
        for l in 0..cfg.num_hidden_layers {
            if cfg.has_ple(l) {
                let kp = format!("blk.{l}.ple_key.weight");
                let vp = format!("blk.{l}.ple_value.weight");
                validate_host_had_log2(&kp, weights.hadamard_log2(&kp), ple_dim)?;
                validate_host_had_log2(&vp, weights.hadamard_log2(&vp), ple_dim)?;
            }
        }
        let mut max_expert_bytes = weights.max_expert_bytes();

        let state_snap_layout = build_state_and_snap_layout(&cfg, max_ctx, kv_format);
        let state_layout = Qwen4MoeHexStateLayout::from_config_with_format(&cfg, max_ctx, kv_format);
        debug_assert_eq!(state_layout.total_bytes, state_snap_layout.state_total_bytes);
        let layer_state_offs = state_snap_layout.layer_state_offs;
        let layer_snap_offs = state_snap_layout.layer_snap_offs;
        let layer_dn_idx = state_snap_layout.layer_dn_idx;
        let restore_entries = state_snap_layout.restore_entries;
        let state_total_bytes = state_snap_layout.state_total_bytes;
        let snap_step_stride = state_snap_layout.snap_step_stride;
        let n_recurrent = state_snap_layout.n_recurrent;
        let snap_input_row_bytes = state_snap_layout.snap_input_row_bytes;

        check_mandatory_pinned_for_mem(0, state_total_bytes as u64, 0, mem_at_load)
            .map_err(|e| e.to_string())?;

        let rpc = Arc::new(FastRpc::load(Some(dsp_dir))?);
        let va_window_bytes = crate::hexagon_window_bytes_for_arch(true, rpc.dsp_arch());
        let verify_batch = if hex_speculative_enabled() {
            DEFAULT_VERIFY_BATCH
        } else {
            1
        };
        check_qwen4_moe_va_window(&weights, max_ctx, kv_format, verify_batch, va_window_bytes)?;
        rpc.enable_unsigned_pd()?;
        let uri = rpc.dsp_skel_uri()?;
        let dsp_handle = rpc.open(uri)?;

        let init_out = match rpc.dsp_init_with_udma_watched(dsp_handle, 4, 8 * 1024 * 1024) {
            Ok(out) => out,
            Err(e) => {
                rpc.close(dsp_handle);
                return Err(e);
            }
        };
        let hmx_on = hmx_init_ok(init_out[5]);
        let dsp_lease = DspResourceLease::new(4, 8 * 1024 * 1024, false, hmx_on, true);
        dsp_lease.yield_resources(&rpc, dsp_handle);

        let hs = cfg.hidden_size;
        let hc_hs = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;
        let qkv_dim = cfg.ssm_qkv_dim();
        let inner = cfg.ssm_inner_size;
        let d_k = cfg.ssm_state_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let sh_inter = cfg.shared_expert_intermediate_size;

        let mut slabs: Vec<Qwen4RpcSlab> = Vec::new();
        let mut trunk_pinned_so_far = 0u64;
        let mut layer_descs = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_names = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_weights = Vec::with_capacity(cfg.num_hidden_layers);

        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            let mut cursor = 0u64;
            let mut slab_descs = Vec::with_capacity(end - start);

            let alloc_f32 = |cur: &mut u64, name: &str| -> Result<u32, String> {
                let v = weights.read_f32_vec(name)?;
                let len = (v.len() * 4) as u64;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len;
                Ok(off)
            };
            let alloc_q4_hc = |cur: &mut u64, name: &str| -> Result<u32, String> {
                let had = weights.hadamard_log2(name);
                if had != 0 {
                    let (_rows, cols) = weights.matrix_shape(name)?;
                    if cols == 0 || !cols.is_multiple_of(32) {
                        return Err(format!(
                            "invalid cols={cols} for Hadamard HC adapter '{name}'"
                        ));
                    }
                    if had >= usize::BITS || !cols.is_multiple_of(1usize << had) {
                        return Err(format!(
                            "HC adapter '{name}' cols={cols} incompatible with hadamard_log2={had}"
                        ));
                    }
                }
                let len = weights.q4_soa_size_bytes(name)? as u64;
                *cur = align_up(*cur, DATA_ALIGN);
                let off = *cur as u32;
                *cur += len;
                Ok(off)
            };

            for l in start..end {
                let p = format!("blk.{l}");
                let is_full = !cfg.is_recurrent(l);
                let mut d = Qwen4LayerDesc {
                    is_full_attn: is_full as u32,
                    pos: 0,
                    hidden_size: hs as u32,
                    hc_count: cfg.hc_count as u32,
                    hc_lowrank: lr as u32,
                    num_heads: cfg.num_attention_heads as u32,
                    num_kv_heads: cfg.num_key_value_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    rotary_dim: cfg.rotary_dim as u32,
                    ssm_num_k_heads: cfg.ssm_num_k_heads as u32,
                    ssm_num_v_heads: cfg.ssm_num_v_heads as u32,
                    ssm_state_size: d_k as u32,
                    ssm_inner_size: inner as u32,
                    num_experts: cfg.num_experts as u32,
                    top_k: cfg.num_experts_per_tok as u32,
                    shexp_inter: sh_inter as u32,
                    kv_capacity: max_ctx as u32,
                    rms_norm_eps: cfg.rms_norm_eps,
                    layer_idx: l as u32,
                    ..Default::default()
                };

                d.hc_attn_norm_off = alloc_f32(&mut cursor, &format!("{p}.hc_attn_norm.weight"))?;
                d.hc_attn_down_qs_off = alloc_q4_hc(&mut cursor, &format!("{p}.hc_attn_down_inject.weight"))?;
                d.hc_attn_down_sc_off = d.hc_attn_down_qs_off + q4_g32_scales_offset(lr + cfg.hc_count, hc_hs) as u32;
                d.hc_attn_up_qs_off = alloc_q4_hc(&mut cursor, &format!("{p}.hc_attn_up.weight"))?;
                d.hc_attn_up_sc_off = d.hc_attn_up_qs_off + q4_g32_scales_offset(hc_hs, lr) as u32;

                if !is_full {
                    let (conv_off, s_off) = layer_state_offs[l];
                    d.state_conv_off = conv_off;
                    d.state_s_off = s_off;
                    let (o, h, s, dt, in_had) = alloc_dsp_mat(
                        &weights,
                        &mut cursor,
                        &format!("{p}.attn_qkv_gate.weight"),
                        qkv_dim + inner,
                        hs,
                    )?;
                    d.qkv_gate_qs_off = o; d.qkv_gate_hi_off = h; d.qkv_gate_sc_off = s;
                    pack_mat_dtype(&mut d.mat_dtypes, 0, dt);
                    pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                    d.beta_alpha_f32_off = alloc_f32(&mut cursor, &format!("{p}.ssm_beta_alpha.weight"))?;

                    let (o, h, s, dt, out_had) = alloc_dsp_mat(
                        &weights,
                        &mut cursor,
                        &format!("{p}.ssm_out.weight"),
                        hs,
                        inner,
                    )?;
                    d.ssm_out_qs_off = o; d.ssm_out_hi_off = h; d.ssm_out_sc_off = s;
                    pack_mat_dtype(&mut d.mat_dtypes, 3, dt);
                    pack_had_log2(&mut d.had_log2_pack, 1, out_had);

                    d.ssm_conv1d_off = alloc_f32(&mut cursor, &format!("{p}.ssm_conv1d.weight"))?;
                    d.ssm_a_off = alloc_f32(&mut cursor, &format!("{p}.ssm_a"))?;
                    d.ssm_dt_bias_off = alloc_f32(&mut cursor, &format!("{p}.ssm_dt.bias"))?;
                    d.ssm_norm_off = alloc_f32(&mut cursor, &format!("{p}.ssm_norm.weight"))?;
                } else {
                    let (k_off, v_off) = layer_state_offs[l];
                    d.kv_k_off = k_off;
                    d.kv_v_off = v_off;
                    if kv_format == KvFormat::Q8G32 {
                        d.layer_flags |= Q4_LAYER_FLAG_KV_Q8;
                    }
                    d.q_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_q_norm.weight"))?;
                    d.k_norm_off = alloc_f32(&mut cursor, &format!("{p}.attn_k_norm.weight"))?;

                    let q_name = format!("{p}.attn_q.weight");
                    let (o, h, s, dt, q_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &q_name, q_dim * 2, hs)?;
                    d.q_qs_off = o; d.q_hi_off = h; d.q_sc_off = s;
                    pack_mat_dtype(&mut d.mat_dtypes, 0, dt);

                    let k_name = format!("{p}.attn_k.weight");
                    let (o, h, s, dt, k_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &k_name, kv_dim, hs)?;
                    d.k_qs_off = o; d.k_hi_off = h; d.k_sc_off = s;
                    pack_mat_dtype(&mut d.mat_dtypes, 1, dt);
                    let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, q_had, &k_name, k_had)?;

                    let v_name = format!("{p}.attn_v.weight");
                    let (o, h, s, dt, v_had) =
                        alloc_dsp_mat(&weights, &mut cursor, &v_name, kv_dim, hs)?;
                    d.v_qs_off = o; d.v_hi_off = h; d.v_sc_off = s;
                    pack_mat_dtype(&mut d.mat_dtypes, 2, dt);
                    let in_had = merge_group_had(&format!("{p}.qkv"), &q_name, in_had, &v_name, v_had)?;
                    pack_had_log2(&mut d.had_log2_pack, 0, in_had);

                    let (o, h, s, dt, out_had) = alloc_dsp_mat(
                        &weights,
                        &mut cursor,
                        &format!("{p}.attn_output.weight"),
                        hs,
                        q_dim,
                    )?;
                    d.o_qs_off = o; d.o_hi_off = h; d.o_sc_off = s;
                    pack_mat_dtype(&mut d.mat_dtypes, 3, dt);
                    pack_had_log2(&mut d.had_log2_pack, 1, out_had);
                }

                d.hc_ffn_norm_off = alloc_f32(&mut cursor, &format!("{p}.hc_ffn_norm.weight"))?;
                d.hc_ffn_down_qs_off = alloc_q4_hc(&mut cursor, &format!("{p}.hc_ffn_down_inject.weight"))?;
                d.hc_ffn_down_sc_off = d.hc_ffn_down_qs_off + q4_g32_scales_offset(lr + cfg.hc_count, hc_hs) as u32;
                d.hc_ffn_up_qs_off = alloc_q4_hc(&mut cursor, &format!("{p}.hc_ffn_up.weight"))?;
                d.hc_ffn_up_sc_off = d.hc_ffn_up_qs_off + q4_g32_scales_offset(hc_hs, lr) as u32;

                d.router_f32_off = alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp.weight"))?;
                d.shexp_gate_inp_off = alloc_f32(&mut cursor, &format!("{p}.ffn_gate_inp_shexp.weight"))?;

                let sg_name = format!("{p}.ffn_gate_shexp.weight");
                let (o, h, s, dt, sg_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &sg_name, sh_inter, hs)?;
                d.shexp_gate_qs_off = o; d.shexp_gate_hi_off = h; d.shexp_gate_sc_off = s;
                pack_mat_dtype(&mut d.mat_dtypes, 4, dt);

                let su_name = format!("{p}.ffn_up_shexp.weight");
                let (o, h, s, dt, su_had) =
                    alloc_dsp_mat(&weights, &mut cursor, &su_name, sh_inter, hs)?;
                d.shexp_up_qs_off = o; d.shexp_up_hi_off = h; d.shexp_up_sc_off = s;
                pack_mat_dtype(&mut d.mat_dtypes, 5, dt);
                let sh_in_had = merge_group_had(&format!("{p}.shexp_gu"), &sg_name, sg_had, &su_name, su_had)?;
                pack_had_log2(&mut d.had_log2_pack, 2, sh_in_had);

                let (o, h, s, dt, sd_had) = alloc_dsp_mat(
                    &weights,
                    &mut cursor,
                    &format!("{p}.ffn_down_shexp.weight"),
                    hs,
                    sh_inter,
                )?;
                d.shexp_down_qs_off = o; d.shexp_down_hi_off = h; d.shexp_down_sc_off = s;
                pack_mat_dtype(&mut d.mat_dtypes, 6, dt);
                pack_had_log2(&mut d.had_log2_pack, 3, sd_had);

                slab_descs.push(d);
                let en = inspect_layer_experts(&weights, &cfg, l)?;
                max_expert_bytes = max_expert_bytes.max(en.max_payload_bytes());
                if !en.is_fitq {
                    max_expert_bytes = max_expert_bytes.max(weights.max_expert_padded_bytes());
                }
                expert_names.push(en);
                if cfg.has_ple(l) {
                    ple_weights.push(Some(PleLayerWeights {
                        key_proj: format!("{p}.ple_key.weight"),
                        value_proj: format!("{p}.ple_value.weight"),
                        norm_key: weights.read_f32_vec(&format!("{p}.ple_norm_key.weight"))?,
                        norm_query: weights.read_f32_vec(&format!("{p}.ple_norm_query.weight"))?,
                        norm_conv: weights.read_f32_vec(&format!("{p}.ple_norm_conv.weight"))?,
                        conv1d: weights.read_f32_vec(&format!("{p}.ple_conv1d.weight"))?,
                    }));
                } else {
                    ple_weights.push(None);
                }
            }

            let slab_size = align_up(cursor, 4096) as usize;
            let next_trunk = trunk_pinned_so_far.saturating_add(slab_size as u64);
            if let Err(e) = check_mandatory_pinned_for_mem(
                next_trunk,
                state_total_bytes as u64,
                0,
                mem_at_load,
            ) {
                for s in slabs.drain(..) {
                    if s.dsp_va != 0 {
                        rpc.unmap_static(s.dsp_va, s.size);
                    }
                    rpc.free_rpcmem(s.ptr);
                }
                let mut dummy = [0u64; 1];
                let mut args = [RemoteArg {
                    buf: RemoteBuf { pv: dummy.as_mut_ptr().cast(), n_len: 8 },
                }];
                let _ = rpc.invoke(dsp_handle, 5, 0, 1, &mut args);
                rpc.close(dsp_handle);
                return Err(e.to_string());
            }
            let ptr = rpc.alloc_rpcmem(slab_size)?;
            let slab_slice = unsafe { std::slice::from_raw_parts_mut(ptr, slab_size) };

            let copy_f32 = |buf: &mut [u8], name: &str, off: u32| -> Result<(), String> {
                let v = weights.read_f32_vec(name)?;
                let dst = &mut buf[off as usize..off as usize + v.len() * 4];
                for (i, &val) in v.iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
                Ok(())
            };
            let copy_hc_q4 = |buf: &mut [u8], name: &str, off: u32| -> Result<(), String> {
                let sz = weights.q4_soa_size_bytes(name)?;
                weights.write_matrix_as_unrotated_q4_soa(
                    name,
                    &mut buf[off as usize..off as usize + sz],
                )?;
                Ok(())
            };
            for (li, l) in (start..end).enumerate() {
                let p = format!("blk.{l}");
                let d = &slab_descs[li];
                let md = d.mat_dtypes;
                copy_f32(slab_slice, &format!("{p}.hc_attn_norm.weight"), d.hc_attn_norm_off)?;
                copy_hc_q4(slab_slice, &format!("{p}.hc_attn_down_inject.weight"), d.hc_attn_down_qs_off)?;
                copy_hc_q4(slab_slice, &format!("{p}.hc_attn_up.weight"), d.hc_attn_up_qs_off)?;
                if d.is_full_attn == 0 {
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_qkv_gate.weight"), d.qkv_gate_qs_off, mat_dtype_at(md, 0))?;
                    copy_f32(slab_slice, &format!("{p}.ssm_beta_alpha.weight"), d.beta_alpha_f32_off)?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.ssm_out.weight"), d.ssm_out_qs_off, mat_dtype_at(md, 3))?;
                    copy_f32(slab_slice, &format!("{p}.ssm_conv1d.weight"), d.ssm_conv1d_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_a"), d.ssm_a_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_dt.bias"), d.ssm_dt_bias_off)?;
                    copy_f32(slab_slice, &format!("{p}.ssm_norm.weight"), d.ssm_norm_off)?;
                } else {
                    copy_f32(slab_slice, &format!("{p}.attn_q_norm.weight"), d.q_norm_off)?;
                    copy_f32(slab_slice, &format!("{p}.attn_k_norm.weight"), d.k_norm_off)?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_q.weight"), d.q_qs_off, mat_dtype_at(md, 0))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_k.weight"), d.k_qs_off, mat_dtype_at(md, 1))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_v.weight"), d.v_qs_off, mat_dtype_at(md, 2))?;
                    copy_dsp_mat(&weights, slab_slice, &format!("{p}.attn_output.weight"), d.o_qs_off, mat_dtype_at(md, 3))?;
                }
                copy_f32(slab_slice, &format!("{p}.hc_ffn_norm.weight"), d.hc_ffn_norm_off)?;
                copy_hc_q4(slab_slice, &format!("{p}.hc_ffn_down_inject.weight"), d.hc_ffn_down_qs_off)?;
                copy_hc_q4(slab_slice, &format!("{p}.hc_ffn_up.weight"), d.hc_ffn_up_qs_off)?;
                copy_f32(slab_slice, &format!("{p}.ffn_gate_inp.weight"), d.router_f32_off)?;
                copy_f32(slab_slice, &format!("{p}.ffn_gate_inp_shexp.weight"), d.shexp_gate_inp_off)?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.ffn_gate_shexp.weight"), d.shexp_gate_qs_off, mat_dtype_at(md, 4))?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.ffn_up_shexp.weight"), d.shexp_up_qs_off, mat_dtype_at(md, 5))?;
                copy_dsp_mat(&weights, slab_slice, &format!("{p}.ffn_down_shexp.weight"), d.shexp_down_qs_off, mat_dtype_at(md, 6))?;
            }

            let fd = rpc.to_fd(ptr)?;
            let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: ptr.cast(), n_len: slab_size } }];
            let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
            let dsp_va = rpc.map_static(fd, ptr as u64, slab_size)?;
            if dsp_va == 0 || dsp_va > u32::MAX as u64 {
                if dsp_va != 0 {
                    rpc.unmap_static(dsp_va, slab_size);
                }
                rpc.free_rpcmem(ptr);
                return Err(format!("map_static failed for Qwen4 slab {start}..{end}"));
            }

            for d in &mut slab_descs {
                d.slab_dsp_va = dsp_va as u32;
                layer_descs.push(*d);
            }
            trunk_pinned_so_far = trunk_pinned_so_far.saturating_add(slab_size as u64);
            slabs.push(Qwen4RpcSlab { ptr, size: slab_size, dsp_va });
            start = end;
        }

        let mut lm_head_ptr = std::ptr::null_mut();
        let mut lm_head_size = 0usize;
        let mut lm_head_dsp_va = 0u64;
        let mut lm_head_sc_off = 0u32;
        let lm_had = validate_host_had_log2(&lm_head_name, weights.hadamard_log2(&lm_head_name), hs)?;
        let lm_had_ok = lm_had == 0 || hs.is_multiple_of(32);
        let lm_head_dsp_ok = lm_had_ok
            && !weights.is_q2_g32(&lm_head_name)
            && !weights.is_q2_g64(&lm_head_name);
        if lm_head_dsp_ok && let Ok(sz) = weights.q4_soa_size_bytes(&lm_head_name) {
            let alloc_sz = align_up(sz as u64, 4096) as usize;
            let lm_fits_ceiling = check_mandatory_pinned_for_mem(
                trunk_pinned_so_far.saturating_add(alloc_sz as u64),
                state_total_bytes as u64,
                0,
                mem_at_load,
            )
            .is_ok();
            if lm_fits_ceiling && let Ok(p) = rpc.alloc_rpcmem(alloc_sz) {
                let dst = unsafe { std::slice::from_raw_parts_mut(p, alloc_sz) };
                if weights.write_matrix_as_unrotated_q4_soa(&lm_head_name, dst).is_ok() {
                    if let Ok(fd) = rpc.to_fd(p) {
                        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: p.cast(), n_len: alloc_sz } }];
                        let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                        if let Ok(rva) = rpc.map_static(fd, p as u64, alloc_sz) {
                            if rva != 0 && rva <= u32::MAX as u64 {
                                lm_head_ptr = p;
                                lm_head_size = alloc_sz;
                                lm_head_dsp_va = rva;
                                lm_head_sc_off = q4_g32_scales_offset(cfg.vocab_size, hs) as u32;
                            } else if rva != 0 {
                                rpc.unmap_static(rva, alloc_sz);
                                rpc.free_rpcmem(p);
                            } else {
                                rpc.free_rpcmem(p);
                            }
                        } else {
                            rpc.free_rpcmem(p);
                        }
                    } else {
                        rpc.free_rpcmem(p);
                    }
                } else {
                    rpc.free_rpcmem(p);
                }
            }
        }

        let mut output_hc_ptr = std::ptr::null_mut();
        let mut output_hc_size = 0usize;
        let mut output_hc_dsp_va = 0u64;
        let mut output_hc_norm_off = 0u32;
        let mut output_hc_down_qs_off = 0u32;
        let mut output_hc_down_sc_off = 0u32;
        let mut output_hc_up_qs_off = 0u32;
        let mut output_hc_up_sc_off = 0u32;
        let ohc_down_had =
            validate_host_had_log2(ohc_down_name, weights.hadamard_log2(ohc_down_name), hc_hs)?;
        let ohc_up_had =
            validate_host_had_log2(ohc_up_name, weights.hadamard_log2(ohc_up_name), lr)?;
        let ohc_dsp_ok = cfg.hidden_size.is_multiple_of(256)
            && cfg.hc_lowrank.is_multiple_of(256)
            && cfg.hc_count <= 4
            && hc_hs <= 8192
            && (ohc_down_had == 0 || hc_hs.is_multiple_of(32))
            && (ohc_up_had == 0 || lr.is_multiple_of(32))
            && !weights.is_q2_g32(ohc_down_name)
            && !weights.is_q2_g64(ohc_down_name)
            && !weights.is_q2_g32(ohc_up_name)
            && !weights.is_q2_g64(ohc_up_name);
        if ohc_dsp_ok
            && let (Ok(down_sz), Ok(up_sz)) = (
                weights.q4_soa_size_bytes(ohc_down_name),
                weights.q4_soa_size_bytes(ohc_up_name),
            )
        {
            let mut cur = 0u64;
            let n_off = cur as u32;
            cur += (output_hc_norm.len() * 4) as u64;
            cur = align_up(cur, DATA_ALIGN);
            let d_qs_off = cur as u32;
            cur += down_sz as u64;
            cur = align_up(cur, DATA_ALIGN);
            let u_qs_off = cur as u32;
            cur += up_sz as u64;
            let alloc_sz = align_up(cur, 4096) as usize;
            let ohc_fits = check_mandatory_pinned_for_mem(
                trunk_pinned_so_far.saturating_add(alloc_sz as u64),
                state_total_bytes as u64,
                0,
                mem_at_load,
            )
            .is_ok();
            if ohc_fits && let Ok(p) = rpc.alloc_rpcmem(alloc_sz) {
                let dst = unsafe { std::slice::from_raw_parts_mut(p, alloc_sz) };
                dst.fill(0);
                for (i, &val) in output_hc_norm.iter().enumerate() {
                    let off = n_off as usize + i * 4;
                    dst[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                let wrote_ok = weights
                    .write_matrix_as_unrotated_q4_soa(ohc_down_name, &mut dst[d_qs_off as usize..d_qs_off as usize + down_sz])
                    .is_ok()
                    && weights
                        .write_matrix_as_unrotated_q4_soa(ohc_up_name, &mut dst[u_qs_off as usize..u_qs_off as usize + up_sz])
                        .is_ok();
                if wrote_ok {
                    if let Ok(fd) = rpc.to_fd(p) {
                        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: p.cast(), n_len: alloc_sz } }];
                        let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                        if let Ok(rva) = rpc.map_static(fd, p as u64, alloc_sz) {
                            if rva != 0 && rva <= u32::MAX as u64 {
                                output_hc_ptr = p;
                                output_hc_size = alloc_sz;
                                output_hc_dsp_va = rva;
                                output_hc_norm_off = n_off;
                                output_hc_down_qs_off = d_qs_off;
                                output_hc_down_sc_off = d_qs_off + q4_g32_scales_offset(lr, hc_hs) as u32;
                                output_hc_up_qs_off = u_qs_off;
                                output_hc_up_sc_off = u_qs_off + q4_g32_scales_offset(hc_hs, lr) as u32;
                            } else {
                                if rva != 0 {
                                    rpc.unmap_static(rva, alloc_sz);
                                }
                                rpc.free_rpcmem(p);
                            }
                        } else {
                            rpc.free_rpcmem(p);
                        }
                    } else {
                        rpc.free_rpcmem(p);
                    }
                } else {
                    rpc.free_rpcmem(p);
                }
            }
        }

        let mut ple_dsp_ptr = std::ptr::null_mut();
        let mut ple_dsp_size = 0usize;
        let mut ple_dsp_va = 0u64;
        let mut ple_norm_key_off = 0u32;
        let mut ple_key_qs_off = 0u32;
        let mut ple_key_sc_off = 0u32;
        let mut ple_val_qs_off = 0u32;
        let mut ple_val_sc_off = 0u32;
        let mut ple_val_out_off = 0u32;
        if let Some(ple_l) = ple_weights.iter().position(|w| w.is_some())
            && let Some(ref pw) = ple_weights[ple_l]
            && cfg.hidden_size.is_multiple_of(256)
            && cfg.hc_count <= 4
            && cfg.hc_hidden_size() <= 8192
            && cfg.ple_embed_dim().is_multiple_of(256)
            && cfg.ple_embed_dim() <= 2048
            && weights.hadamard_log2(&pw.key_proj) == 0
            && weights.hadamard_log2(&pw.value_proj) == 0
            && !weights.is_q2_g32(&pw.key_proj)
            && !weights.is_q2_g64(&pw.key_proj)
            && !weights.is_q3_g32(&pw.key_proj)
            && !weights.is_q2_g32(&pw.value_proj)
            && !weights.is_q2_g64(&pw.value_proj)
            && !weights.is_q3_g32(&pw.value_proj)
            && let (Ok(ksz), Ok(vsz)) = (
                weights.q4_soa_size_bytes(&pw.key_proj),
                weights.q4_soa_size_bytes(&pw.value_proj),
            )
        {
            let emb_dim = cfg.ple_embed_dim();
            let mut cur = 0u64;
            let nk_off = cur as u32;
            cur += (pw.norm_key.len() * 4) as u64;
            cur = align_up(cur, DATA_ALIGN);
            let k_qs_off = cur as u32;
            cur += ksz as u64;
            cur = align_up(cur, DATA_ALIGN);
            let v_qs_off = cur as u32;
            cur += vsz as u64;
            cur = align_up(cur, DATA_ALIGN);
            let vo_off = cur as u32;
            cur += (hs * 4) as u64;
            let alloc_sz = align_up(cur, 4096) as usize;
            let ple_fits = check_mandatory_pinned_for_mem(
                trunk_pinned_so_far
                    .saturating_add(output_hc_size as u64)
                    .saturating_add(alloc_sz as u64),
                state_total_bytes as u64,
                0,
                mem_at_load,
            )
            .is_ok();
            if ple_fits && let Ok(p) = rpc.alloc_rpcmem(alloc_sz) {
                let dst = unsafe { std::slice::from_raw_parts_mut(p, alloc_sz) };
                dst.fill(0);
                for (i, &val) in pw.norm_key.iter().enumerate() {
                    let off = nk_off as usize + i * 4;
                    dst[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                let wrote_ok = weights
                    .write_matrix_as_q4_soa(&pw.key_proj, &mut dst[k_qs_off as usize..k_qs_off as usize + ksz])
                    .is_ok()
                    && weights
                        .write_matrix_as_q4_soa(&pw.value_proj, &mut dst[v_qs_off as usize..v_qs_off as usize + vsz])
                        .is_ok();
                if wrote_ok {
                    if let Ok(fd) = rpc.to_fd(p) {
                        let mut sync_args = [RemoteArg { buf: RemoteBuf { pv: p.cast(), n_len: alloc_sz } }];
                        let _ = rpc.invoke(dsp_handle, 6, 1, 0, &mut sync_args);
                        if let Ok(rva) = rpc.map_static(fd, p as u64, alloc_sz) {
                            if rva != 0 && rva <= u32::MAX as u64 {
                                ple_dsp_ptr = p;
                                ple_dsp_size = alloc_sz;
                                ple_dsp_va = rva;
                                ple_norm_key_off = nk_off;
                                ple_key_qs_off = k_qs_off;
                                ple_key_sc_off = k_qs_off + q4_g32_scales_offset(hc_hs, emb_dim) as u32;
                                ple_val_qs_off = v_qs_off;
                                ple_val_sc_off = v_qs_off + q4_g32_scales_offset(hs, emb_dim) as u32;
                                ple_val_out_off = vo_off;
                            } else {
                                if rva != 0 {
                                    rpc.unmap_static(rva, alloc_sz);
                                }
                                rpc.free_rpcmem(p);
                            }
                        } else {
                            rpc.free_rpcmem(p);
                        }
                    } else {
                        rpc.free_rpcmem(p);
                    }
                } else {
                    rpc.free_rpcmem(p);
                }
            }
        }

        let half_r = cfg.rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half_r)
            .map(|k| 1.0 / cfg.rope_theta.powf((2 * k) as f32 / cfg.rotary_dim as f32))
            .collect();
        let all_aegon_experts = expert_names.iter().all(|e| e.is_aegon() || e.is_fitq);
        let can_batch_method16 = supports_method16_batch(&cfg, all_aegon_experts);

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            rpc,
            dsp_handle,
            vtcm_bytes: init_out[1],
            va_window_bytes,
            dsp_lease,
            slabs,
            layer_descs,
            expert_names,
            max_expert_bytes,
            ple_weights,
            output_hc_norm,
            output_hc_down: "output_hc_down.weight".to_string(),
            output_hc_up: "output_hc_up.weight".to_string(),
            output_hc_ptr,
            output_hc_size,
            output_hc_dsp_va,
            output_hc_norm_off,
            output_hc_down_qs_off,
            output_hc_down_sc_off,
            output_hc_up_qs_off,
            output_hc_up_sc_off,
            ple_dsp_ptr,
            ple_dsp_size,
            ple_dsp_va,
            ple_norm_key_off,
            ple_key_qs_off,
            ple_key_sc_off,
            ple_val_qs_off,
            ple_val_sc_off,
            ple_val_out_off,
            lm_head_name,
            lm_head_ptr,
            lm_head_size,
            lm_head_dsp_va,
            lm_head_sc_off,
            kv_format,
            state_layout,
            state_total_bytes,
            layer_snap_offs,
            layer_dn_idx,
            snap_step_stride,
            n_recurrent,
            snap_input_row_bytes,
            restore_entries,
            can_batch_method16,
            inv_freq,
            mem_at_load,
            aux_tap_tracker: AuxTapOwnerTracker::new(),
        })
    }

    #[inline]
    pub fn ensure_dsp_active(&self) -> Result<(), String> {
        self.dsp_lease.ensure_active_watched(&self.rpc, self.dsp_handle)
    }

    #[inline]
    pub fn yield_dsp(&self) {
        self.dsp_lease.yield_resources(&self.rpc, self.dsp_handle);
    }

    #[inline]
    pub fn force_yield_dsp(&self) {
        self.dsp_lease.force_yield_resources(&self.rpc, self.dsp_handle);
    }

    #[inline]
    pub fn is_dsp_dropped(&self) -> bool {
        self.dsp_lease.is_dropped()
    }

    #[inline]
    pub fn lm_head_dsp_info_any(&self) -> Option<(u32, u32, bool)> {
        let hs = self.cfg.hidden_size;
        let had = self.weights.hadamard_log2(&self.lm_head_name);
        let had_ok = had == 0
            || (hs > 0
                && hs.is_multiple_of(32)
                && had < usize::BITS
                && hs.is_multiple_of(1usize << had));
        if self.lm_head_dsp_va == 0
            || self.lm_head_dsp_va > u32::MAX as u64
            || (self.lm_head_dsp_va & 127) != 0
            || !had_ok
            || self.weights.is_q2_g32(&self.lm_head_name)
            || self.weights.is_q2_g64(&self.lm_head_name)
        {
            return None;
        }
        let expected_sc_off = q4_g32_scales_offset(self.cfg.vocab_size, hs) as u32;
        if self.lm_head_sc_off != expected_sc_off
            || self.weights.q4_soa_size_bytes(&self.lm_head_name).is_err()
        {
            return None;
        }
        Some((self.lm_head_dsp_va as u32, self.lm_head_sc_off, false))
    }

    #[inline]
    pub(super) fn ple_proj_desc(&self) -> Option<Qwen4PleProjDesc> {
        if self.ple_dsp_va == 0
            || self.ple_dsp_va > u32::MAX as u64
            || (self.ple_dsp_va & 127) != 0
        {
            return None;
        }
        Some(Qwen4PleProjDesc {
            hs: self.cfg.hidden_size as u32,
            hc: self.cfg.hc_count as u32,
            emb_dim: self.cfg.ple_embed_dim() as u32,
            eps: self.cfg.rms_norm_eps,
            ple_slab_va: self.ple_dsp_va as u32,
            norm_key_off: self.ple_norm_key_off,
            key_qs_off: self.ple_key_qs_off,
            key_sc_off: self.ple_key_sc_off,
            val_qs_off: self.ple_val_qs_off,
            val_sc_off: self.ple_val_sc_off,
            val_out_off: self.ple_val_out_off,
            _pad: 0u32,
        })
    }

    #[inline]
    pub(super) fn output_head_desc(&self, flags: u32) -> Option<Qwen4OutputHeadDesc> {
        if self.output_hc_dsp_va == 0
            || self.output_hc_dsp_va > u32::MAX as u64
            || (self.output_hc_dsp_va & 127) != 0
        {
            return None;
        }
        let (lm_va, lm_sc_off) = if (flags & Q4_OUT_HEAD_FLAG_TOP2) != 0 {
            let (va, sc, _) = self.lm_head_dsp_info_any()?;
            (va, sc)
        } else {
            (0u32, 0u32)
        };
        Some(Qwen4OutputHeadDesc {
            flags,
            hs: self.cfg.hidden_size as u32,
            hc: self.cfg.hc_count as u32,
            lr: self.cfg.hc_lowrank as u32,
            vocab: self.cfg.vocab_size as u32,
            eps: self.cfg.rms_norm_eps,
            hc_slab_va: self.output_hc_dsp_va as u32,
            norm_off: self.output_hc_norm_off,
            down_qs_off: self.output_hc_down_qs_off,
            down_sc_off: self.output_hc_down_sc_off,
            up_qs_off: self.output_hc_up_qs_off,
            up_sc_off: self.output_hc_up_sc_off,
            lm_head_va: lm_va,
            lm_head_sc_off: lm_sc_off,
            _pad: [0u32; 2],
        })
    }

    #[inline]
    pub(super) fn layer_router_f32(&self, layer: usize) -> &[f32] {
        let slab_idx = layer / LAYERS_PER_SLAB;
        let off = self.layer_descs[layer].router_f32_off as usize;
        let len = self.cfg.num_experts * self.cfg.hidden_size;
        unsafe {
            let ptr = self.slabs[slab_idx].ptr.add(off) as *const f32;
            std::slice::from_raw_parts(ptr, len)
        }
    }
}

impl Drop for Qwen4MoeHexagonModel {
    fn drop(&mut self) {
        for s in &self.slabs {
            if s.dsp_va != 0 {
                self.rpc.unmap_static(s.dsp_va, s.size);
            }
            self.rpc.free_rpcmem(s.ptr);
        }
        if !self.ple_dsp_ptr.is_null() {
            if self.ple_dsp_va != 0 {
                self.rpc.unmap_static(self.ple_dsp_va, self.ple_dsp_size);
            }
            self.rpc.free_rpcmem(self.ple_dsp_ptr);
        }
        if !self.output_hc_ptr.is_null() {
            if self.output_hc_dsp_va != 0 {
                self.rpc.unmap_static(self.output_hc_dsp_va, self.output_hc_size);
            }
            self.rpc.free_rpcmem(self.output_hc_ptr);
        }
        if !self.lm_head_ptr.is_null() {
            if self.lm_head_dsp_va != 0 {
                self.rpc.unmap_static(self.lm_head_dsp_va, self.lm_head_size);
            }
            self.rpc.free_rpcmem(self.lm_head_ptr);
        }
        let mut dummy = [0u64; 1];
        let mut args = [RemoteArg {
            buf: RemoteBuf { pv: dummy.as_mut_ptr().cast(), n_len: 8 },
        }];
        let _ = self.rpc.invoke(self.dsp_handle, 5, 0, 1, &mut args);
        self.rpc.close(self.dsp_handle);
    }
}
