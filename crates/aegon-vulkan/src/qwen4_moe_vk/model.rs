use super::*;

pub(super) enum VkQwen4Spec {
    DeltaNet {
        qkv_gate: MatSlice,
        beta_alpha_vec4: u32,
        ssm_out: MatSlice,
        ssm_conv1d_f32: u32,
        ssm_a_f32: u32,
        ssm_dt_bias_f32: u32,
        ssm_norm_f32: u32,
        state_conv_f32: u32,
        state_s_f32: u32,
    },
    FullAttn {
        q: MatSlice,
        k: MatSlice,
        v: MatSlice,
        o: MatSlice,
        q_norm_f32: u32,
        k_norm_f32: u32,
        kv_buf_idx: usize,
        kv_k_q8: u32,
        kv_k_sc: u32,
        kv_v_q8: u32,
        kv_v_sc: u32,
    },
}

pub(super) struct VkQwen4Layer {
    pub(super) slab_idx: usize,
    pub(super) hc_attn_norm_f32: u32,
    pub(super) hc_attn_down: MatSlice,
    pub(super) hc_attn_up: MatSlice,
    pub(super) spec: VkQwen4Spec,
    pub(super) hc_ffn_norm_f32: u32,
    pub(super) hc_ffn_down: MatSlice,
    pub(super) hc_ffn_up: MatSlice,
    pub(super) router_vec4: u32,
    pub(super) shexp_gate_inp_vec4: u32,
    pub(super) shexp_gate: MatSlice,
    pub(super) shexp_up: MatSlice,
    pub(super) shexp_down: MatSlice,
}

pub(super) struct PleLayerWeights {
    pub(super) key_proj: String,
    pub(super) value_proj: String,
    pub(super) norm_key: Vec<f32>,
    pub(super) norm_query: Vec<f32>,
    pub(super) norm_conv: Vec<f32>,
    pub(super) conv1d: Vec<f32>,
}

pub struct Qwen4MoeVulkanModel {
    pub weights: WeightSource,
    pub cfg: Qwen4MoeConfig,
    pub tokenizer: AegonTokenizer,
    pub vk: Arc<VkContext>,
    pub(super) slabs: Vec<VkBuf>,
    pub(super) layers: Vec<VkQwen4Layer>,
    pub(super) routers_f32: Vec<Vec<f32>>,
    pub(super) expert_names: Vec<ExpertNames>,
    pub(super) expert_layouts: [ExpertFormatLayout; 4],
    pub(super) max_expert_bytes: usize,
    pub(super) ple_weights: Vec<Option<PleLayerWeights>>,
    pub(super) lm_slab: VkBuf,
    pub(super) output_hc_norm_f32: u32,
    pub(super) output_hc_down: MatSlice,
    pub(super) output_hc_up: MatSlice,
    pub(super) lm_chunks: Vec<MixedLmHeadChunk>,
    pub(super) state_total_f32: usize,
    pub(super) num_full_attn: usize,
    pub(super) max_ctx: usize,
    pub(super) mem_at_load: Option<(u64, u64)>,
}

unsafe impl Send for Qwen4MoeVulkanModel {}
unsafe impl Sync for Qwen4MoeVulkanModel {}

pub fn planned_qwen4_moe_vulkan_bytes(weights: &WeightSource, max_ctx: usize) -> Result<u64, String> {
    let cfg = weights.load_qwen4_moe_config()?;
    let hs = cfg.hidden_size;
    let hc_hs = cfg.hc_hidden_size();
    let lr = cfg.hc_lowrank;
    let qkv_dim = cfg.ssm_qkv_dim();
    let inner = cfg.ssm_inner_size;
    let d_k = cfg.ssm_state_size;
    let d_v = cfg.ssm_v_head_dim();
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let sh_inter = cfg.shared_expert_intermediate_size;
    let moe_inter = cfg.moe_intermediate_size;
    let top_k = cfg.num_experts_per_tok;

    let mut total = VK_CONTEXT_SCRATCH_BYTES;
    let mut st_f32 = 0u64;
    let mut num_full_attn = 0u64;
    let mut max_expert_bytes = 0usize;

    for l in 0..cfg.num_hidden_layers {
        let p = format!("blk.{l}");
        total = total
            .saturating_add(packed_f32_bytes_u64(weights.f32_vec_bytes(&format!("{p}.hc_attn_norm.weight"))? / 4))
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.hc_attn_down_inject.weight"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.hc_attn_up.weight"))?);

        if cfg.is_recurrent(l) {
            st_f32 = st_f32
                .saturating_add(((cfg.ssm_conv_kernel.saturating_sub(1)) * qkv_dim) as u64)
                .saturating_add((cfg.ssm_num_v_heads * d_k * d_v) as u64);
            total = total
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.attn_qkv_gate.weight"))?)
                .saturating_add(packed_f32_bytes_u64(2 * cfg.ssm_num_v_heads * hs))
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.ssm_out.weight"))?)
                .saturating_add(packed_f32_bytes_u64(cfg.ssm_conv_kernel * qkv_dim))
                .saturating_add(2 * packed_f32_bytes_u64(cfg.ssm_num_v_heads))
                .saturating_add(packed_f32_bytes_u64(d_v));
        } else {
            num_full_attn += 1;
            total = total
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.attn_q.weight"))?)
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.attn_k.weight"))?)
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.attn_v.weight"))?)
                .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.attn_output.weight"))?)
                .saturating_add(2 * packed_f32_bytes_u64(cfg.head_dim));
        }

        total = total
            .saturating_add(packed_f32_bytes_u64(weights.f32_vec_bytes(&format!("{p}.hc_ffn_norm.weight"))? / 4))
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.hc_ffn_down_inject.weight"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.hc_ffn_up.weight"))?)
            .saturating_add(packed_f32_bytes_u64(cfg.num_experts * hs))
            .saturating_add(packed_f32_bytes_u64(hs))
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.ffn_gate_shexp.weight"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.ffn_up_shexp.weight"))?)
            .saturating_add(packed_matrix_bytes_u64(weights, &format!("{p}.ffn_down_shexp.weight"))?);

        if weights.has_aegon_experts(l) || weights.has_fitq_experts(l) {
            max_expert_bytes = max_expert_bytes
                .max(weights.max_expert_bytes())
                .max(weights.max_expert_padded_bytes());
        } else {
            let gb = match weights.expert_matrix(&format!("{p}.ffn_gate_exps.weight"), 0)? {
                TensorView::Gguf { bytes, .. } => bytes.len(),
                _ => 0,
            };
            let ub = match weights.expert_matrix(&format!("{p}.ffn_up_exps.weight"), 0)? {
                TensorView::Gguf { bytes, .. } => bytes.len(),
                _ => 0,
            };
            let db = match weights.expert_matrix(&format!("{p}.ffn_down_exps.weight"), 0)? {
                TensorView::Gguf { bytes, .. } => bytes.len(),
                _ => 0,
            };
            max_expert_bytes = max_expert_bytes.max(gb + ub + db);
        }
    }

    let lm_name = if cfg.tie_word_embeddings {
        "token_embd.weight"
    } else {
        "output.weight"
    };
    total = total
        .saturating_add(packed_f32_bytes_u64(weights.f32_vec_bytes("output_hc_norm.weight")? / 4))
        .saturating_add(packed_matrix_bytes_u64(weights, "output_hc_down.weight")?)
        .saturating_add(packed_matrix_bytes_u64(weights, "output_hc_up.weight")?)
        .saturating_add(packed_matrix_bytes_u64(weights, lm_name)?);

    let kv_layer_bytes = 2u64
        .saturating_mul(
            (max_ctx as u64)
                .saturating_mul((kv_dim / 4) as u64)
                .saturating_add((max_ctx as u64).saturating_mul((kv_dim / 64) as u64)),
        )
        .saturating_mul(4);
    let bmax = 64u64;
    let max_trunk_cols = hc_hs.max(inner).max(q_dim).max(hs).max(sh_inter).max(32);
    let batch_f32 = bmax.saturating_mul(
        (4 * hc_hs
            + 2 * lr
            + 2 * cfg.hc_count
            + 3 * hs
            + (qkv_dim + inner).max(q_dim * 2)
            + 2 * cfg.ssm_num_v_heads
            + qkv_dim.max(q_dim)
            + inner.max(q_dim)
            + 2 * kv_dim
            + q_dim.max(inner)
            + 3 * sh_inter
            + 3 * top_k * moe_inter
            + top_k * hs
            + max_trunk_cols
            + cfg.num_experts) as u64,
    );
    let batch_qm = bmax.saturating_mul(((max_trunk_cols + top_k * (hs + moe_inter)) * 5 / 4) as u64);
    total = total
        .saturating_add(st_f32.saturating_mul(4))
        .saturating_add(num_full_attn.saturating_mul(kv_layer_bytes))
        .saturating_add((cfg.vocab_size as u64).saturating_mul(4))
        .saturating_add(batch_f32.saturating_mul(4))
        .saturating_add(batch_qm);

    if max_expert_bytes > 0 {
        let slot_stride = align_up(max_expert_bytes as u64, 4096);
        let total_model_experts = cfg.num_hidden_layers.saturating_mul(cfg.num_experts);
        let floor_slots = (cfg.num_experts_per_tok * 2)
            .max(64)
            .min(total_model_experts.max(1));
        let floor_bytes = (floor_slots as u64).saturating_mul(slot_stride);
        let mem_avail = aegon_core::mem_guard::read_mem_available_bytes();
        let margin = aegon_core::mem_guard::mem_margin_bytes();
        let explicit = aegon_core::mem_guard::explicit_moe_cache_bytes();
        let desired = if let Some(req) = explicit {
            req.max(slot_stride)
        } else {
            let sys_mem = mem_avail.map(|avail| {
                let total = read_system_memory()
                    .map(|(t, _)| t.max(avail))
                    .unwrap_or(avail);
                (total, avail)
            });
            (cache_budget_bytes_with(slot_stride as usize, None, None, sys_mem) as u64)
                .max(slot_stride)
        };
        let clamped = aegon_core::mem_guard::clamp_moe_cache_budget(
            desired,
            explicit,
            total,
            floor_bytes,
            mem_avail,
            margin,
        );
        let planned_slots = (clamped.budget_bytes / slot_stride).max(1);
        total = total.saturating_add(planned_slots.saturating_mul(slot_stride));
    }

    Ok(total)
}

impl Qwen4MoeVulkanModel {
    #[inline]
    pub fn pinned_trunk_bytes(&self) -> u64 {
        let slabs: u64 = self.slabs.iter().map(|s| s.size as u64).sum();
        let lm_chunks: u64 = self.lm_chunks.iter().map(|c| c.slab.size as u64).sum();
        slabs
            .saturating_add(self.lm_slab.size as u64)
            .saturating_add(lm_chunks)
    }

    pub fn load(weights: WeightSource, max_ctx: usize) -> Result<Self, String> {
        let mem_at_load = read_system_memory();
        let cfg = weights.load_qwen4_moe_config()?;
        if !cfg.ple_layers.is_empty() && aegon_core::mem_guard::ple_random_enabled() {
            let _ = weights.advise_tensor_random("per_layer_token_embd.weight");
        }
        if cfg.num_experts == 0 || cfg.num_experts > 256 {
            return Err(format!(
                "unsupported Qwen4 MoE num_experts={} (expected 1..=256)",
                cfg.num_experts
            ));
        }
        if cfg.num_experts_per_tok == 0
            || cfg.num_experts_per_tok > 16
            || cfg.num_experts_per_tok > cfg.num_experts
        {
            return Err(format!(
                "unsupported Qwen4 MoE num_experts_per_tok={} for num_experts={} (expected 1..=16 and <= num_experts)",
                cfg.num_experts_per_tok, cfg.num_experts
            ));
        }
        if vk_device_shares_system_ram() {
            let planned = planned_qwen4_moe_vulkan_bytes(&weights, max_ctx)?;
            aegon_core::mem_guard::check_pinned_memory(planned, Some("try --backend hexagon"))?;
        }
        let tokenizer = weights.load_tokenizer()?;
        let mut max_expert_bytes = 0usize;

        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let mut st_f32 = 0usize;
        let mut num_full_attn = 0usize;
        let kv_q8_words = max_ctx * (kv_dim / 4);
        let kv_sc_words = max_ctx * (kv_dim / 64);
        let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_recurrent(l) {
                let conv_off = st_f32 as u32;
                st_f32 += (cfg.ssm_conv_kernel - 1) * qkv_dim;
                let s_off = st_f32 as u32;
                st_f32 += cfg.ssm_num_v_heads * d_k * d_v;
                layer_state_offs.push((0usize, conv_off, s_off));
            } else {
                let kv_idx = num_full_attn;
                num_full_attn += 1;
                layer_state_offs.push((kv_idx, 0u32, 0u32));
            }
        }
        let kv_layer_bytes = 2 * (kv_q8_words + kv_sc_words) * 4;
        let kv_pinned_est = (st_f32 * 4).max(256) as u64
            + (num_full_attn as u64).saturating_mul(kv_layer_bytes.max(256) as u64);
        check_mandatory_pinned_for_mem(0, kv_pinned_est, 0, mem_at_load)
            .map_err(|e| e.to_string())?;

        let vk = Arc::new(VkContext::new()?);

        let mut slabs: Vec<VkBuf> = Vec::new();
        let mut trunk_pinned_so_far = 0u64;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut routers_f32 = Vec::with_capacity(cfg.num_hidden_layers);
        let mut expert_names = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_weights = Vec::with_capacity(cfg.num_hidden_layers);

        let mut start = 0usize;
        while start < cfg.num_hidden_layers {
            let end = (start + LAYERS_PER_SLAB).min(cfg.num_hidden_layers);
            let slab_idx = slabs.len();
            let mut sb = SlabBuilder::new();
            for l in start..end {
                let p = format!("blk.{l}");
                let hc_attn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.hc_attn_norm.weight"))?;
                let hc_attn_down = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_attn_down_inject.weight"))?;
                let hc_attn_up = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_attn_up.weight"))?;

                let spec = if cfg.is_recurrent(l) {
                    let (_, state_conv_f32, state_s_f32) = layer_state_offs[l];
                    let ba_f32 = sb.push_f32_vec(&weights, &format!("{p}.ssm_beta_alpha.weight"))?;
                    VkQwen4Spec::DeltaNet {
                        qkv_gate: push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_qkv_gate.weight"))?,
                        beta_alpha_vec4: ba_f32 / 4,
                        ssm_out: push_matrix_auto(&mut sb, &weights, &format!("{p}.ssm_out.weight"))?,
                        ssm_conv1d_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_conv1d.weight"))?,
                        ssm_a_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_a"))?,
                        ssm_dt_bias_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_dt.bias"))?,
                        ssm_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_norm.weight"))?,
                        state_conv_f32,
                        state_s_f32,
                    }
                } else {
                    let (kv_buf_idx, _, _) = layer_state_offs[l];
                    let kv_k_q8 = 0u32;
                    let kv_k_sc = kv_q8_words as u32;
                    let kv_v_q8 = kv_k_sc + kv_sc_words as u32;
                    let kv_v_sc = kv_v_q8 + kv_q8_words as u32;
                    let q = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_q.weight"))?;
                    let k = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_k.weight"))?;
                    let v = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_v.weight"))?;
                    if k.had_log2 != q.had_log2 || v.had_log2 != q.had_log2 {
                        return Err(format!("mismatched had_log2 among {p}.attn_q/k/v.weight"));
                    }
                    let o = push_matrix_auto(&mut sb, &weights, &format!("{p}.attn_output.weight"))?;
                    VkQwen4Spec::FullAttn {
                        q,
                        k,
                        v,
                        o,
                        q_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.attn_q_norm.weight"))?,
                        k_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.attn_k_norm.weight"))?,
                        kv_buf_idx,
                        kv_k_q8,
                        kv_k_sc,
                        kv_v_q8,
                        kv_v_sc,
                    }
                };

                let hc_ffn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.hc_ffn_norm.weight"))?;
                let hc_ffn_down = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_ffn_down_inject.weight"))?;
                let hc_ffn_up = push_matrix_auto(&mut sb, &weights, &format!("{p}.hc_ffn_up.weight"))?;
                let router_vec = weights.read_f32_vec(&format!("{p}.ffn_gate_inp.weight"))?;
                let router_f32 = sb.push_f32_slice(&router_vec);
                routers_f32.push(router_vec);
                let sh_inp_f32 = sb.push_f32_vec(&weights, &format!("{p}.ffn_gate_inp_shexp.weight"))?;
                let shexp_gate = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_gate_shexp.weight"))?;
                let shexp_up = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_up_shexp.weight"))?;
                if shexp_up.had_log2 != shexp_gate.had_log2 {
                    return Err(format!("mismatched had_log2 between {p}.ffn_gate_shexp.weight and {p}.ffn_up_shexp.weight"));
                }
                let shexp_down = push_matrix_auto(&mut sb, &weights, &format!("{p}.ffn_down_shexp.weight"))?;

                layers.push(VkQwen4Layer {
                    slab_idx,
                    hc_attn_norm_f32,
                    hc_attn_down,
                    hc_attn_up,
                    spec,
                    hc_ffn_norm_f32,
                    hc_ffn_down,
                    hc_ffn_up,
                    router_vec4: router_f32 / 4,
                    shexp_gate_inp_vec4: sh_inp_f32 / 4,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                });
                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                if weights.has_fitq_experts(l) {
                    if !cfg.hidden_size.is_multiple_of(16) || !cfg.moe_intermediate_size.is_multiple_of(16) {
                        return Err(format!(
                            "layer {l} FITQ experts require hs/moe_inter multiples of 16 (got hs={} moe_inter={})",
                            cfg.hidden_size, cfg.moe_intermediate_size
                        ));
                    }
                    let exp_cnt = weights.fitq_expert_count(l)?;
                    if exp_cnt != cfg.num_experts {
                        return Err(format!(
                            "layer {l} FITQ expert count {exp_cnt} != num_experts {}",
                            cfg.num_experts
                        ));
                    }
                    let mut fitq_payload_bytes = Vec::with_capacity(exp_cnt);
                    for eid in 0..exp_cnt {
                        fitq_payload_bytes.push(weights.fitq_expert_location(l, eid)?.payload_len);
                    }
                    max_expert_bytes = max_expert_bytes
                        .max(weights.max_expert_bytes())
                        .max(weights.max_expert_padded_bytes());
                    expert_names.push(ExpertNames::fitq(fitq_payload_bytes, g_name, u_name, d_name));
                } else if weights.has_aegon_experts(l) {
                    let exps_had = weights.layer_expert_had_log2(l);
                    if exps_had != 0 && exps_had != 6 && exps_had != 7 {
                        return Err(format!(
                            "unsupported had_log2={exps_had} on layer {l} .aegon experts"
                        ));
                    }
                    if exps_had > 0 {
                        let blk = 1usize << exps_had;
                        if cfg.hidden_size % blk != 0 || cfg.moe_intermediate_size % blk != 0 {
                            return Err(format!(
                                "layer {l} .aegon experts had_log2={exps_had} incompatible with hs={} moe_inter={}",
                                cfg.hidden_size, cfg.moe_intermediate_size
                            ));
                        }
                    }
                    let expert_dtypes = weights.layer_expert_dtypes(l)?;
                    if expert_dtypes.len() != cfg.num_experts {
                        return Err(format!(
                            "layer {l} .aegon expert_dtypes len {} != num_experts {}",
                            expert_dtypes.len(),
                            cfg.num_experts
                        ));
                    }
                    let mut dtype_mask = 0u8;
                    for &dt in &expert_dtypes {
                        dtype_mask |= 1u8 << dt.fmt_id();
                    }
                    if cfg.hidden_size % 32 != 0 || cfg.moe_intermediate_size % 32 != 0 {
                        return Err(format!(
                            "layer {l} .aegon experts require hs/moe_inter multiples of 32 (got hs={} moe_inter={})",
                            cfg.hidden_size, cfg.moe_intermediate_size
                        ));
                    }
                    if (dtype_mask & (1u8 << ExpertDType::Q2G64.fmt_id())) != 0
                        && (cfg.hidden_size % 64 != 0 || cfg.moe_intermediate_size % 64 != 0)
                    {
                        return Err(format!(
                            "layer {l} Q2_G64 experts require hs/moe_inter multiples of 64 (got hs={} moe_inter={})",
                            cfg.hidden_size, cfg.moe_intermediate_size
                        ));
                    }
                    max_expert_bytes = max_expert_bytes
                        .max(weights.max_expert_bytes())
                        .max(weights.max_expert_padded_bytes());
                    expert_names.push(ExpertNames::aegon(
                        exps_had,
                        expert_dtypes,
                        dtype_mask,
                        g_name,
                        u_name,
                        d_name,
                    ));
                } else {
                    let inspect_exp = |name: &str| -> Result<(GgmlType, usize), String> {
                        match weights.expert_matrix(name, 0)? {
                            TensorView::Gguf { ggml_type, bytes, .. }
                                if ggml_type == GgmlType::Q2K || ggml_type == GgmlType::Q4K =>
                            {
                                Ok((ggml_type, bytes.len()))
                            }
                            TensorView::Gguf { ggml_type, .. } => {
                                Err(format!("Vulkan Qwen4 MoE unsupported expert quant {ggml_type:?} in {name}"))
                            }
                            _ => Err(format!("expected GGUF tensor for {name}")),
                        }
                    };
                    let (gate_ty, gate_bytes) = inspect_exp(&g_name)?;
                    let (up_ty, up_bytes) = inspect_exp(&u_name)?;
                    let (down_ty, down_bytes) = inspect_exp(&d_name)?;
                    max_expert_bytes = max_expert_bytes.max(gate_bytes + up_bytes + down_bytes);
                    expert_names.push(ExpertNames {
                        has_experts: true,
                        is_aegon: false,
                        is_fitq: false,
                        exps_had: 0,
                        expert_dtypes: Vec::new(),
                        fitq_payload_bytes: Vec::new(),
                        dtype_mask: 0,
                        gate: g_name,
                        up: u_name,
                        down: d_name,
                        gate_ty,
                        up_ty,
                        down_ty,
                        gate_bytes,
                        up_bytes,
                        down_bytes,
                    });
                }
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
            let next_trunk = trunk_pinned_so_far.saturating_add(sb.data.len() as u64);
            if let Err(e) = check_mandatory_pinned_for_mem(next_trunk, kv_pinned_est, 0, mem_at_load) {
                for s in slabs.drain(..) {
                    vk.free_buffer(s);
                }
                return Err(e.to_string());
            }
            let uploaded = match sb.upload(&vk) {
                Ok(b) => b,
                Err(e) => {
                    for s in slabs.drain(..) {
                        vk.free_buffer(s);
                    }
                    return Err(e);
                }
            };
            trunk_pinned_so_far = trunk_pinned_so_far.saturating_add(uploaded.size as u64);
            slabs.push(uploaded);
            start = end;
        }

        let mut lm_sb = SlabBuilder::new();
        let output_hc_norm_f32 = lm_sb.push_f32_vec(&weights, "output_hc_norm.weight")?;
        let output_hc_down = push_matrix_auto(&mut lm_sb, &weights, "output_hc_down.weight")?;
        let output_hc_up = push_matrix_auto(&mut lm_sb, &weights, "output_hc_up.weight")?;
        let next_trunk = trunk_pinned_so_far.saturating_add(lm_sb.data.len() as u64);
        if let Err(e) = check_mandatory_pinned_for_mem(next_trunk, kv_pinned_est, 0, mem_at_load) {
            for s in slabs.drain(..) {
                vk.free_buffer(s);
            }
            return Err(e.to_string());
        }
        let lm_slab = match lm_sb.upload(&vk) {
            Ok(b) => b,
            Err(e) => {
                for s in slabs.drain(..) {
                    vk.free_buffer(s);
                }
                return Err(e);
            }
        };
        trunk_pinned_so_far = trunk_pinned_so_far.saturating_add(lm_slab.size as u64);
        let lm_name = if cfg.tie_word_embeddings { "token_embd.weight" } else { "output.weight" };
        let lm_chunks = match build_lm_head_chunks_auto(&vk, &weights, lm_name) {
            Ok(c) => c,
            Err(e) => {
                vk.free_buffer(lm_slab);
                for s in slabs.drain(..) {
                    vk.free_buffer(s);
                }
                return Err(e);
            }
        };
        let lm_chunks_bytes: u64 = lm_chunks.iter().map(|c| c.slab.size as u64).sum();
        if let Err(e) = check_mandatory_pinned_for_mem(
            trunk_pinned_so_far.saturating_add(lm_chunks_bytes),
            kv_pinned_est,
            0,
            mem_at_load,
        ) {
            for c in lm_chunks {
                vk.free_buffer(c.slab);
            }
            vk.free_buffer(lm_slab);
            for s in slabs.drain(..) {
                vk.free_buffer(s);
            }
            return Err(e.to_string());
        }

        let expert_layouts = [
            ExpertFormatLayout::for_dtype(
                ExpertDType::Q2G64,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
            ),
            ExpertFormatLayout::for_dtype(
                ExpertDType::Q2G32,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
            ),
            ExpertFormatLayout::for_dtype(
                ExpertDType::Q3G32,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
            ),
            ExpertFormatLayout::for_dtype(
                ExpertDType::Q4G32,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
            ),
        ];

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            vk,
            slabs,
            layers,
            routers_f32,
            expert_names,
            expert_layouts,
            max_expert_bytes,
            ple_weights,
            lm_slab,
            output_hc_norm_f32,
            output_hc_down,
            output_hc_up,
            lm_chunks,
            state_total_f32: st_f32,
            num_full_attn,
            max_ctx,
            mem_at_load,
        })
    }

    pub fn lm_chunks(&self) -> &[MixedLmHeadChunk] {
        &self.lm_chunks
    }
}

impl Drop for Qwen4MoeVulkanModel {
    fn drop(&mut self) {
        for s in self.slabs.drain(..) {
            self.vk.free_buffer(s);
        }
        for c in self.lm_chunks.drain(..) {
            self.vk.free_buffer(c.slab);
        }
        let lm = std::mem::replace(
            &mut self.lm_slab,
            VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() },
        );
        if lm.buffer != 0 {
            self.vk.free_buffer(lm);
        }
    }
}
