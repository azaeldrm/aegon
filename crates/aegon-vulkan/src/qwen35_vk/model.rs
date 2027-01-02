use super::*;

pub(super) enum VkLayerSpec {
    DeltaNet {
        qkv: MatSlice,
        gate: MatSlice,
        ssm_out: MatSlice,
        ssm_alpha_vec4: u32,
        ssm_beta_vec4: u32,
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
        head_gate_vec4: u32,
        sliding_window: u32,
        rotary_dim: u32,
        rope_theta: f32,
        kv_buf_idx: usize,
    },
    ShortConv {
        in_proj: MatSlice,
        out_proj: MatSlice,
        conv_w_f32: u32,
        kernel: u32,
        state_conv_f32: u32,
    },
}

pub(super) struct VkExpertSlabRange {
    pub(super) moe_slab_idx: usize,
    pub(super) e_start: u32,
    pub(super) e_end: u32,
}

pub(super) struct VkSharedExpert {
    pub(super) gu_slab_idx: usize,
    pub(super) down_slab_idx: usize,
    pub(super) gate: MatSlice,
    pub(super) up: MatSlice,
    pub(super) down: MatSlice,
}

pub(super) enum VkFfnSpec {
    Dense {
        gu_slab_idx: usize,
        down_slab_idx: usize,
        gate: MatSlice,
        up: MatSlice,
        down: MatSlice,
    },
    Moe {
        router_slab_idx: usize,
        router_vec4: u32,
        bias_f32: u32,
        gu_kind: MatKind,
        down_kind: MatKind,
        gu_had_log2: u32,
        down_had_log2: u32,
        expert_stride_words: u32,
        g_qs_rel: u32,
        g_hi1_rel: u32,
        g_sc_rel: u32,
        u_qs_rel: u32,
        u_hi1_rel: u32,
        u_sc_rel: u32,
        d_qs_rel: u32,
        d_hi1_rel: u32,
        d_sc_rel: u32,
        expert_slabs: Vec<VkExpertSlabRange>,
        shared: Option<VkSharedExpert>,
    },
    AegonMoeResident {
        router_slab_idx: usize,
        router_vec4: u32,
        bias_f32: u32,
        res: VkAegonResidentLayer,
        shared: Option<VkSharedExpert>,
    },
    AegonMoeBounded {
        router_slab_idx: usize,
        router_vec4: u32,
        bias_f32: u32,
        had_log2: u32,
        shared: Option<VkSharedExpert>,
    },
    FitqMoeResident {
        router_slab_idx: usize,
        router_vec4: u32,
        bias_f32: u32,
        res: VkFitqResidentLayer,
        shared: Option<VkSharedExpert>,
    },
    FitqMoeBounded {
        router_slab_idx: usize,
        router_vec4: u32,
        bias_f32: u32,
        shared_gu_in: bool,
        shared: Option<VkSharedExpert>,
    },
}

pub(super) struct VkQwen35Layer {
    pub(super) attn_slab_idx: usize,
    pub(super) post_op_norm_slab_idx: usize,
    pub(super) post_attn_norm_slab_idx: usize,
    pub(super) post_ffn_norm_slab_idx: usize,
    pub(super) attn_norm_f32: u32,
    pub(super) post_op_norm_f32: u32,
    pub(super) post_attn_norm_f32: u32,
    pub(super) post_ffn_norm_f32: u32,
    pub(super) spec: VkLayerSpec,
    pub(super) ffn: VkFfnSpec,
}

pub struct Qwen35VulkanModel {
    pub weights: WeightSource,
    pub cfg: Qwen35Config,
    pub tokenizer: AegonTokenizer,
    pub vk: Arc<VkContext>,
    pub(super) slabs: Vec<VkBuf>,
    pub(super) moe_slabs: Vec<VkBuf>,
    pub(super) layers: Vec<VkQwen35Layer>,
    pub(super) final_norm_slab: VkBuf,
    pub(super) final_norm_f32: u32,
    pub(super) lm_chunks: Vec<MixedLmHeadChunk>,
    pub(super) state_total_f32: usize,
    pub(super) num_kv_bufs: usize,
    pub(super) any_moe_down_had: bool,
    pub(super) max_ctx: usize,
    pub(super) moe_mode: Qwen35MoeMode,
    pub(super) is_fitq_moe: bool,
    pub(super) moe_slot_pipes: Option<MoeSlotPipelines>,
    pub(super) moe_expert_layouts: [ExpertFormatLayout; 4],
    pub(super) moe_lut_buf: Option<VkBuf>,
    pub(super) bounded_moe: Option<Qwen35BoundedModelData>,
}

unsafe impl Send for Qwen35VulkanModel {}
unsafe impl Sync for Qwen35VulkanModel {}

impl Qwen35VulkanModel {
    pub fn kv_bytes_per_layer(cfg: &Qwen35Config, ctx: usize) -> usize {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q8_words = ctx * (kv_dim / 4);
        let sc_words = ctx * (kv_dim / 64);
        2 * (q8_words + sc_words) * 4
    }

    pub fn kv_total_bytes(&self, ctx: usize) -> usize {
        self.num_kv_bufs * Self::kv_bytes_per_layer(&self.cfg, ctx)
    }

    #[inline]
    pub fn moe_mode(&self) -> Qwen35MoeMode {
        self.moe_mode
    }
}

impl Qwen35VulkanModel {
    pub fn device_bytes(&self) -> usize {
        self.slabs.iter().map(|s| s.size).sum::<usize>()
            + self.moe_slabs.iter().map(|s| s.size).sum::<usize>()
            + self.lm_chunks.iter().map(|c| c.slab.size).sum::<usize>()
            + self.final_norm_slab.size
            + self.moe_lut_buf.as_ref().map_or(0, |b| b.size)
    }

    pub fn max_slab_bytes(&self) -> usize {
        self.slabs
            .iter()
            .map(|s| s.size)
            .chain(self.moe_slabs.iter().map(|s| s.size))
            .chain(self.lm_chunks.iter().map(|c| c.slab.size))
            .chain(std::iter::once(self.final_norm_slab.size))
            .max()
            .unwrap_or(0)
    }

    pub fn load(weights: WeightSource, max_ctx: usize) -> Result<Self, String> {
        let cfg = weights.load_qwen35_runtime_config()?;
        if cfg.full_attention_interval == 0 && cfg.conv_mix.is_none() {
            return Err("invalid full_attention_interval=0".into());
        }
        if cfg.head_dim < 64 || cfg.head_dim % 64 != 0 || cfg.head_dim > 512 {
            return Err(format!("unsupported head_dim={} (expected multiple of 64 in 64..=512)", cfg.head_dim));
        }
        if let Some(moe) = &cfg.moe {
            if moe.num_experts == 0 || moe.num_experts > 512 {
                return Err(format!("unsupported moe.num_experts={} (expected 1..=512)", moe.num_experts));
            }
            if moe.top_k == 0 || moe.top_k > moe.num_experts || moe.top_k > 64 {
                return Err(format!("unsupported moe.top_k={} for num_experts={}", moe.top_k, moe.num_experts));
            }
            if moe.expert_intermediate == 0 || moe.expert_intermediate % 32 != 0 {
                return Err(format!("unsupported moe.expert_intermediate={} (expected positive multiple of 32)", moe.expert_intermediate));
            }
            if moe.shared_intermediate % 32 != 0 {
                return Err(format!("unsupported moe.shared_intermediate={} (expected multiple of 32)", moe.shared_intermediate));
            }
        }
        if let Some(cm) = &cfg.conv_mix {
            if cm.layer_kinds.len() != cfg.num_hidden_layers {
                return Err(format!(
                    "conv_mix.layer_kinds len {} != num_hidden_layers {}",
                    cm.layer_kinds.len(),
                    cfg.num_hidden_layers
                ));
            }
            if cm.layer_kinds.contains(&DenseLayerKind::ShortConv) && !(2..=8).contains(&cm.conv_kernel) {
                return Err(format!(
                    "unsupported conv_mix.conv_kernel={} (expected 2..=8)",
                    cm.conv_kernel
                ));
            }
            if cm.layer_kinds.contains(&DenseLayerKind::SlidingAttn) && cm.sliding_window < 2 {
                return Err(format!(
                    "unsupported conv_mix.sliding_window={} (expected >= 2)",
                    cm.sliding_window
                ));
            }
            if cm.head_gate && cfg.gated_attention {
                return Err("conv_mix.head_gate and gated_attention cannot both be true".into());
            }
        }
        let lm_name = if cfg.tie_word_embeddings {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        if weights.is_fitq(lm_name) {
            return Err(format!("FITQ lm_head is not supported on Vulkan for '{lm_name}'"));
        }
        let budget_plan = plan_qwen35_vulkan_budget(&weights, max_ctx)?;
        if vk_device_shares_system_ram() {
            aegon_core::mem_guard::check_pinned_memory(
                budget_plan.total_planned_bytes,
                Some("try --backend hexagon"),
            )?;
            if let Some(refusal) = &budget_plan.refusal {
                return Err(refusal.clone());
            }
        }
        let mem_at_load = read_system_memory_effective();
        let moe_mode = budget_plan.mode;
        let is_fitq_moe = weights_has_fitq_moe(&weights, &cfg);
        let sandwich_norm = cfg.conv_mix.as_ref().is_some_and(|m| m.sandwich_norm);
        let head_gate_enabled = cfg.conv_mix.as_ref().is_some_and(|m| m.head_gate);
        let sc_kernel = cfg.conv_mix.as_ref().map_or(0, |m| m.conv_kernel);
        let sw_window = cfg.conv_mix.as_ref().map_or(0, |m| m.sliding_window);
        let tokenizer = weights.load_tokenizer()?;
        let vk = Arc::new(VkContext::new()?);

        let qkv_dim = cfg.ssm_qkv_dim();
        let d_k = cfg.ssm_state_size;
        let d_v = cfg.ssm_v_head_dim();
        let mut st_f32 = 0usize;
        let mut num_kv_bufs = 0usize;
        let mut layer_state_offs = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            match cfg.layer_kind(l) {
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    let idx = num_kv_bufs;
                    num_kv_bufs += 1;
                    layer_state_offs.push((idx, 0u32, 0u32));
                }
                DenseLayerKind::DeltaNet => {
                    let conv_off = st_f32 as u32;
                    st_f32 += cfg.ssm_conv_kernel.saturating_sub(1) * qkv_dim;
                    let s_off = st_f32 as u32;
                    st_f32 += cfg.ssm_num_v_heads * d_k * d_v;
                    layer_state_offs.push((0, conv_off, s_off));
                }
                DenseLayerKind::ShortConv => {
                    let conv_off = st_f32 as u32;
                    st_f32 += sc_kernel.saturating_sub(1) * cfg.hidden_size;
                    layer_state_offs.push((0, conv_off, 0u32));
                }
            }
        }

        let max_slab_bytes = (vk.max_storage_buffer_range as usize).min(112 * 1024 * 1024);
        let align_slack = DATA_ALIGN as usize;
        let mut slabs: Vec<VkBuf> = Vec::new();
        let mut moe_slabs: Vec<VkBuf> = Vec::new();
        let mut moe_lut_words: Vec<u32> = Vec::new();
        let mut bounded_expert_names: Vec<ExpertNames> = if moe_mode == Qwen35MoeMode::AegonBounded {
            Vec::with_capacity(cfg.num_hidden_layers)
        } else {
            Vec::new()
        };
        let mut bounded_routers: Vec<Vec<f32>> = if moe_mode == Qwen35MoeMode::AegonBounded {
            Vec::with_capacity(cfg.num_hidden_layers)
        } else {
            Vec::new()
        };
        let mut bounded_biases: Vec<Vec<f32>> = if moe_mode == Qwen35MoeMode::AegonBounded {
            Vec::with_capacity(cfg.num_hidden_layers)
        } else {
            Vec::new()
        };
        let mut bounded_post_norms: Vec<Vec<f32>> = if moe_mode == Qwen35MoeMode::AegonBounded {
            Vec::with_capacity(cfg.num_hidden_layers)
        } else {
            Vec::new()
        };
        let mut bounded_max_expert_bytes = 0usize;
        let mut exp_stage: Vec<u8> = Vec::new();
        let mut sb = SlabBuilder::new();
        let mut pending_release: Vec<String> = Vec::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut any_moe_down_had = false;

        let flush_if_needed = |slabs: &mut Vec<VkBuf>,
                               sb: &mut SlabBuilder,
                               pending_release: &mut Vec<String>,
                               needed: usize|
         -> Result<usize, String> {
            let projected = align_up((sb.data.len() + needed + align_slack) as u64, 256) as usize;
            if !sb.data.is_empty() && projected > max_slab_bytes {
                let finished = std::mem::take(sb);
                slabs.push(finished.upload(&vk)?);
                for name in pending_release.drain(..) {
                    release_matrix_pages(&weights, &name);
                }
            }
            Ok(slabs.len())
        };

        for l in 0..cfg.num_hidden_layers {
            let p = format!("blk.{l}");
            let kind = cfg.layer_kind(l);
            let attn_group_bytes = match kind {
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    let mut sz = packed_f32_bytes(cfg.hidden_size)
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_q.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_k.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_v.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_output.weight"))?;
                    if cfg.qk_norm {
                        sz += 2 * packed_f32_bytes(cfg.head_dim);
                    }
                    if head_gate_enabled {
                        sz += packed_f32_bytes(cfg.num_attention_heads * cfg.hidden_size);
                    }
                    if sandwich_norm {
                        sz += packed_f32_bytes(cfg.hidden_size);
                    }
                    sz
                }
                DenseLayerKind::DeltaNet => {
                    let mut sz = packed_f32_bytes(cfg.hidden_size)
                        + 2 * packed_f32_bytes(cfg.ssm_num_v_heads * cfg.hidden_size)
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_qkv.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.attn_gate.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.ssm_out.weight"))?
                        + packed_f32_bytes(cfg.ssm_conv_kernel * qkv_dim)
                        + 2 * packed_f32_bytes(cfg.ssm_num_v_heads)
                        + packed_f32_bytes(d_v);
                    if sandwich_norm {
                        sz += packed_f32_bytes(cfg.hidden_size);
                    }
                    sz
                }
                DenseLayerKind::ShortConv => {
                    let mut sz = packed_f32_bytes(cfg.hidden_size)
                        + packed_matrix_bytes(&weights, &format!("{p}.shortconv.in_proj.weight"))?
                        + packed_matrix_bytes(&weights, &format!("{p}.shortconv.out_proj.weight"))?
                        + packed_f32_bytes(cfg.hidden_size * sc_kernel);
                    if sandwich_norm {
                        sz += packed_f32_bytes(cfg.hidden_size);
                    }
                    sz
                }
            };
            let attn_slab_idx = flush_if_needed(&mut slabs, &mut sb, &mut pending_release, attn_group_bytes)?;
            let attn_norm_f32 = sb.push_f32_vec(&weights, &format!("{p}.attn_norm.weight"))?;
            let spec = match kind {
                DenseLayerKind::FullAttn | DenseLayerKind::SlidingAttn => {
                    let (kv_buf_idx, _, _) = layer_state_offs[l];
                    let q_name = format!("{p}.attn_q.weight");
                    let k_name = format!("{p}.attn_k.weight");
                    let v_name = format!("{p}.attn_v.weight");
                    let o_name = format!("{p}.attn_output.weight");
                    let q = push_matrix_auto_allow_fitq(&mut sb, &weights, &q_name)?;
                    if q.rows as usize != cfg.attn_q_rows() {
                        return Err(format!(
                            "{q_name} rows={} != expected attn_q_rows={}",
                            q.rows,
                            cfg.attn_q_rows()
                        ));
                    }
                    let k = push_matrix_auto_allow_fitq(&mut sb, &weights, &k_name)?;
                    let v = push_matrix_auto_allow_fitq(&mut sb, &weights, &v_name)?;
                    if k.had_log2 != q.had_log2 || v.had_log2 != q.had_log2 {
                        return Err(format!("mismatched had_log2 among {p}.attn_q/k/v.weight"));
                    }
                    let o = push_matrix_auto_allow_fitq(&mut sb, &weights, &o_name)?;
                    pending_release.extend([q_name, k_name, v_name, o_name]);
                    let (q_norm_f32, k_norm_f32) = if cfg.qk_norm {
                        (
                            sb.push_f32_vec(&weights, &format!("{p}.attn_q_norm.weight"))?,
                            sb.push_f32_vec(&weights, &format!("{p}.attn_k_norm.weight"))?,
                        )
                    } else {
                        (u32::MAX, u32::MAX)
                    };
                    let head_gate_vec4 = if head_gate_enabled {
                        let hg_name = format!("{p}.attn_head_gate.weight");
                        let hg_f32 = sb.push_f32_vec(&weights, &hg_name)?;
                        pending_release.push(hg_name);
                        hg_f32 / 4
                    } else {
                        u32::MAX
                    };
                    let (rotary_dim, rope_theta) = cfg.rope_for_layer(l);
                    let sliding_window = if kind == DenseLayerKind::SlidingAttn {
                        sw_window as u32
                    } else {
                        0
                    };
                    VkLayerSpec::FullAttn {
                        q,
                        k,
                        v,
                        o,
                        q_norm_f32,
                        k_norm_f32,
                        head_gate_vec4,
                        sliding_window,
                        rotary_dim: rotary_dim as u32,
                        rope_theta,
                        kv_buf_idx,
                    }
                }
                DenseLayerKind::DeltaNet => {
                    let (_, state_conv_f32, state_s_f32) = layer_state_offs[l];
                    let alpha_f32 = sb.push_f32_vec(&weights, &format!("{p}.ssm_alpha.weight"))?;
                    let beta_f32 = sb.push_f32_vec(&weights, &format!("{p}.ssm_beta.weight"))?;
                    let qkv_name = format!("{p}.attn_qkv.weight");
                    let gate_name = format!("{p}.attn_gate.weight");
                    let out_name = format!("{p}.ssm_out.weight");
                    let qkv = push_matrix_auto_allow_fitq(&mut sb, &weights, &qkv_name)?;
                    let gate = push_matrix_auto_allow_fitq(&mut sb, &weights, &gate_name)?;
                    if gate.had_log2 != qkv.had_log2 {
                        return Err(format!("mismatched had_log2 between {qkv_name} and {gate_name}"));
                    }
                    let ssm_out = push_matrix_auto_allow_fitq(&mut sb, &weights, &out_name)?;
                    pending_release.extend([qkv_name, gate_name, out_name]);
                    VkLayerSpec::DeltaNet {
                        qkv,
                        gate,
                        ssm_out,
                        ssm_alpha_vec4: alpha_f32 / 4,
                        ssm_beta_vec4: beta_f32 / 4,
                        ssm_conv1d_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_conv1d.weight"))?,
                        ssm_a_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_a"))?,
                        ssm_dt_bias_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_dt.bias"))?,
                        ssm_norm_f32: sb.push_f32_vec(&weights, &format!("{p}.ssm_norm.weight"))?,
                        state_conv_f32,
                        state_s_f32,
                    }
                }
                DenseLayerKind::ShortConv => {
                    let (_, state_conv_f32, _) = layer_state_offs[l];
                    let in_name = format!("{p}.shortconv.in_proj.weight");
                    let out_name = format!("{p}.shortconv.out_proj.weight");
                    let conv_name = format!("{p}.shortconv.conv.weight");
                    let in_proj = push_matrix_auto_allow_fitq(&mut sb, &weights, &in_name)?;
                    if in_proj.rows as usize != 3 * cfg.hidden_size || in_proj.cols as usize != cfg.hidden_size {
                        return Err(format!(
                            "{in_name} shape {}x{} != expected {}x{}",
                            in_proj.rows, in_proj.cols, 3 * cfg.hidden_size, cfg.hidden_size
                        ));
                    }
                    let out_proj = push_matrix_auto_allow_fitq(&mut sb, &weights, &out_name)?;
                    if out_proj.rows as usize != cfg.hidden_size || out_proj.cols as usize != cfg.hidden_size {
                        return Err(format!(
                            "{out_name} shape {}x{} != expected {}x{}",
                            out_proj.rows, out_proj.cols, cfg.hidden_size, cfg.hidden_size
                        ));
                    }
                    let conv_w_f32 = sb.push_f32_vec(&weights, &conv_name)?;
                    pending_release.extend([in_name, out_name, conv_name]);
                    VkLayerSpec::ShortConv {
                        in_proj,
                        out_proj,
                        conv_w_f32,
                        kernel: sc_kernel as u32,
                        state_conv_f32,
                    }
                }
            };
            let post_op_norm_slab_idx = attn_slab_idx;
            let post_op_norm_f32 = if sandwich_norm {
                sb.push_f32_vec(&weights, &format!("{p}.post_op_norm.weight"))?
            } else {
                u32::MAX
            };

            let (post_attn_norm_slab_idx, post_attn_norm_f32, post_ffn_norm_slab_idx, post_ffn_norm_f32, ffn) = if cfg.is_moe_layer(l) {
                let moe = cfg.moe.as_ref().unwrap();
                let bias_name = format!("{p}.exp_probs_b.bias");
                let has_bias = weights.has_tensor(&bias_name);
                let router_group_bytes = packed_f32_bytes(cfg.hidden_size)
                    + packed_f32_bytes(moe.num_experts * cfg.hidden_size)
                    + if has_bias { packed_f32_bytes(moe.num_experts) } else { 0 }
                    + if sandwich_norm { packed_f32_bytes(cfg.hidden_size) } else { 0 };
                let router_slab_idx =
                    flush_if_needed(&mut slabs, &mut sb, &mut pending_release, router_group_bytes)?;
                let post_attn_norm_name = format!("{p}.post_attention_norm.weight");
                let post_attn_norm_f32 = if moe_mode == Qwen35MoeMode::AegonBounded {
                    let v = weights.read_f32_vec(&post_attn_norm_name)?;
                    let off = sb.push_f32_slice(&v);
                    bounded_post_norms.push(v);
                    off
                } else {
                    sb.push_f32_vec(&weights, &post_attn_norm_name)?
                };
                let post_ffn_norm_f32 = if sandwich_norm {
                    sb.push_f32_vec(&weights, &format!("{p}.post_ffn_norm.weight"))?
                } else {
                    u32::MAX
                };
                let router_name = format!("{p}.ffn_gate_inp.weight");
                let router_f32 = if moe_mode == Qwen35MoeMode::AegonBounded {
                    let v = weights.read_f32_vec(&router_name)?;
                    let off = sb.push_f32_slice(&v);
                    bounded_routers.push(v);
                    off
                } else {
                    sb.push_f32_vec(&weights, &router_name)?
                };
                pending_release.push(router_name);
                let bias_f32 = if has_bias {
                    let b = if moe_mode == Qwen35MoeMode::AegonBounded {
                        let v = weights.read_f32_vec(&bias_name)?;
                        let off = sb.push_f32_slice(&v);
                        bounded_biases.push(v);
                        off
                    } else {
                        sb.push_f32_vec(&weights, &bias_name)?
                    };
                    pending_release.push(bias_name);
                    b
                } else {
                    if moe_mode == Qwen35MoeMode::AegonBounded {
                        bounded_biases.push(Vec::new());
                    }
                    u32::MAX
                };

                let shared = if moe.shared_intermediate > 0 {
                    let sg_name = format!("{p}.ffn_gate_shexp.weight");
                    let su_name = format!("{p}.ffn_up_shexp.weight");
                    let sd_name = format!("{p}.ffn_down_shexp.weight");
                    let sh_gu_bytes = packed_matrix_bytes(&weights, &sg_name)?
                        + packed_matrix_bytes(&weights, &su_name)?;
                    let gu_slab_idx =
                        flush_if_needed(&mut slabs, &mut sb, &mut pending_release, sh_gu_bytes)?;
                    let gate = push_matrix_auto_allow_fitq(&mut sb, &weights, &sg_name)?;
                    let up = push_matrix_auto_allow_fitq(&mut sb, &weights, &su_name)?;
                    if up.had_log2 != gate.had_log2 {
                        return Err(format!("mismatched had_log2 between {sg_name} and {su_name}"));
                    }
                    let sh_down_bytes = packed_matrix_bytes(&weights, &sd_name)?;
                    let down_slab_idx =
                        flush_if_needed(&mut slabs, &mut sb, &mut pending_release, sh_down_bytes)?;
                    let down = push_matrix_auto_allow_fitq(&mut sb, &weights, &sd_name)?;
                    pending_release.extend([sg_name, su_name, sd_name]);
                    Some(VkSharedExpert {
                        gu_slab_idx,
                        down_slab_idx,
                        gate,
                        up,
                        down,
                    })
                } else {
                    None
                };

                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                match moe_mode {
                    Qwen35MoeMode::AegonResident if is_fitq_moe => {
                        if !weights.has_fitq_experts(l) {
                            return Err(format!("{p} expected FITQ experts in FITQ MoE model"));
                        }
                        let res = upload_fitq_resident_layer(
                            &vk,
                            &weights,
                            l,
                            cfg.hidden_size,
                            moe.expert_intermediate,
                            moe.num_experts,
                            max_slab_bytes,
                            &mut moe_slabs,
                            &mut exp_stage,
                        )?;
                        (
                            router_slab_idx,
                            post_attn_norm_f32,
                            router_slab_idx,
                            post_ffn_norm_f32,
                            VkFfnSpec::FitqMoeResident {
                                router_slab_idx,
                                router_vec4: router_f32 / 4,
                                bias_f32,
                                res,
                                shared,
                            },
                        )
                    }
                    Qwen35MoeMode::AegonResident => {
                        if weights.has_fitq_experts(l) {
                            return Err(format!("{p} unexpected FITQ experts in non-FITQ MoE model"));
                        }
                        let (res, had_log2) = upload_aegon_resident_layer(
                            &vk,
                            &weights,
                            l,
                            cfg.hidden_size,
                            moe.expert_intermediate,
                            moe.num_experts,
                            max_slab_bytes,
                            &mut moe_slabs,
                            &mut moe_lut_words,
                            &mut exp_stage,
                        )?;
                        if had_log2 > 0 {
                            any_moe_down_had = true;
                        }
                        (
                            router_slab_idx,
                            post_attn_norm_f32,
                            router_slab_idx,
                            post_ffn_norm_f32,
                            VkFfnSpec::AegonMoeResident {
                                router_slab_idx,
                                router_vec4: router_f32 / 4,
                                bias_f32,
                                res,
                                shared,
                            },
                        )
                    }
                    Qwen35MoeMode::AegonBounded if is_fitq_moe => {
                        if !weights.has_fitq_experts(l) {
                            return Err(format!("{p} expected FITQ experts in FITQ MoE model"));
                        }
                        let exp_cnt = weights.fitq_expert_count(l)?;
                        if exp_cnt != moe.num_experts {
                            return Err(format!(
                                "{p} FITQ expert count {exp_cnt} != moe.num_experts {}",
                                moe.num_experts
                            ));
                        }
                        let mut fitq_payload_bytes = Vec::with_capacity(exp_cnt);
                        for eid in 0..exp_cnt {
                            let hdr = weights.fitq_expert_header(l, eid)?;
                            validate_fitq_expert_header(
                                l,
                                eid,
                                &hdr,
                                cfg.hidden_size,
                                moe.expert_intermediate,
                            )?;
                            let loc = weights.fitq_expert_location(l, eid)?;
                            fitq_payload_bytes.push(loc.payload_len);
                            bounded_max_expert_bytes = bounded_max_expert_bytes.max(loc.payload_len);
                        }
                        bounded_max_expert_bytes = bounded_max_expert_bytes
                            .max(weights.max_expert_bytes())
                            .max(weights.max_expert_padded_bytes());
                        let shared_gu_in = weights.fitq_layer_shared_gu_in(l);
                        bounded_expert_names.push(ExpertNames::fitq(
                            fitq_payload_bytes,
                            g_name,
                            u_name,
                            d_name,
                        ));
                        (
                            router_slab_idx,
                            post_attn_norm_f32,
                            router_slab_idx,
                            post_ffn_norm_f32,
                            VkFfnSpec::FitqMoeBounded {
                                router_slab_idx,
                                router_vec4: router_f32 / 4,
                                bias_f32,
                                shared_gu_in,
                                shared,
                            },
                        )
                    }
                    Qwen35MoeMode::AegonBounded => {
                        if weights.has_fitq_experts(l) {
                            return Err(format!("{p} unexpected FITQ experts in non-FITQ MoE model"));
                        }
                        let had_log2 = weights.layer_expert_had_log2(l);
                        validate_aegon_layer_had(
                            l,
                            had_log2,
                            cfg.hidden_size,
                            moe.expert_intermediate,
                        )?;
                        if had_log2 > 0 {
                            any_moe_down_had = true;
                        }
                        let expert_dtypes = weights.layer_expert_dtypes(l)?;
                        if expert_dtypes.len() != moe.num_experts {
                            return Err(format!(
                                "{p} .aegon expert_dtypes len {} != moe.num_experts {}",
                                expert_dtypes.len(),
                                moe.num_experts
                            ));
                        }
                        let mut dtype_mask = 0u8;
                        for &dt in &expert_dtypes {
                            validate_aegon_dtype_dims(
                                l,
                                dt,
                                cfg.hidden_size,
                                moe.expert_intermediate,
                            )?;
                            dtype_mask |= 1u8 << dt.fmt_id();
                            bounded_max_expert_bytes = bounded_max_expert_bytes
                                .max(dt.record_bytes(cfg.hidden_size, moe.expert_intermediate));
                        }
                        bounded_max_expert_bytes = bounded_max_expert_bytes
                            .max(weights.max_expert_bytes())
                            .max(weights.max_expert_padded_bytes());
                        bounded_expert_names.push(ExpertNames::aegon(
                            had_log2,
                            expert_dtypes,
                            dtype_mask,
                            g_name,
                            u_name,
                            d_name,
                        ));
                        (
                            router_slab_idx,
                            post_attn_norm_f32,
                            router_slab_idx,
                            post_ffn_norm_f32,
                            VkFfnSpec::AegonMoeBounded {
                                router_slab_idx,
                                router_vec4: router_f32 / 4,
                                bias_f32,
                                had_log2,
                                shared,
                            },
                        )
                    }
                    Qwen35MoeMode::LegacyResident => {
                        let gt = weights.aegon_expert_tensor(&g_name)?;
                        let ut = weights.aegon_expert_tensor(&u_name)?;
                        let dt = weights.aegon_expert_tensor(&d_name)?;
                        if gt.num_experts != moe.num_experts
                            || ut.num_experts != moe.num_experts
                            || dt.num_experts != moe.num_experts
                        {
                            return Err(format!(
                                "{p} expert count mismatch (gate={}, up={}, down={}, cfg={})",
                                gt.num_experts, ut.num_experts, dt.num_experts, moe.num_experts
                            ));
                        }
                        if gt.rows != moe.expert_intermediate
                            || gt.cols != cfg.hidden_size
                            || ut.rows != moe.expert_intermediate
                            || ut.cols != cfg.hidden_size
                            || dt.rows != cfg.hidden_size
                            || dt.cols != moe.expert_intermediate
                        {
                            return Err(format!(
                                "{p} expert shape mismatch: gate={}x{} up={}x{} down={}x{} expected inter={} hs={}",
                                gt.rows, gt.cols, ut.rows, ut.cols, dt.rows, dt.cols, moe.expert_intermediate, cfg.hidden_size
                            ));
                        }
                        if gt.dtype != ut.dtype {
                            return Err(format!("{p} gate/up expert dtype mismatch: {:?} vs {:?}", gt.dtype, ut.dtype));
                        }
                        if gt.had_log2 != ut.had_log2 {
                            return Err(format!("{p} gate/up expert had_log2 mismatch: {} vs {}", gt.had_log2, ut.had_log2));
                        }
                        validate_moe_had(&g_name, gt.had_log2, cfg.hidden_size)?;
                        validate_moe_had(&d_name, dt.had_log2, moe.expert_intermediate)?;
                        if dt.had_log2 > 0 {
                            any_moe_down_had = true;
                        }

                        let (gu_kind, g_bytes, g_hi1_off, g_sc_off) =
                            expert_mat_layout(gt.dtype, gt.rows, gt.cols)?;
                        let (_, u_bytes, u_hi1_off, u_sc_off) =
                            expert_mat_layout(ut.dtype, ut.rows, ut.cols)?;
                        let (down_kind, d_bytes, d_hi1_off, d_sc_off) =
                            expert_mat_layout(dt.dtype, dt.rows, dt.cols)?;

                        let g_base = 0usize;
                        let u_base = align_up(g_bytes as u64, DATA_ALIGN) as usize;
                        let d_base = align_up((u_base + u_bytes) as u64, DATA_ALIGN) as usize;
                        let expert_stride_bytes = align_up((d_base + d_bytes) as u64, DATA_ALIGN) as usize;
                        let max_per_slab = max_slab_bytes / expert_stride_bytes;
                        if max_per_slab == 0 {
                            return Err(format!(
                                "{p} single expert size {expert_stride_bytes}B exceeds max slab {max_slab_bytes}B"
                            ));
                        }
                        let n_slabs = moe.num_experts.div_ceil(max_per_slab);
                        let per_slab = moe.num_experts.div_ceil(n_slabs);

                        let mut expert_slabs = Vec::with_capacity(n_slabs);
                        let mut e_start = 0usize;
                        while e_start < moe.num_experts {
                            let e_end = (e_start + per_slab).min(moe.num_experts);
                            let cnt = e_end - e_start;
                            let raw_bytes = cnt * expert_stride_bytes;
                            let upload_bytes = align_up(raw_bytes as u64, 256).max(256) as usize;
                            exp_stage.resize(upload_bytes, 0);
                            if upload_bytes > raw_bytes {
                                exp_stage[raw_bytes..upload_bytes].fill(0);
                            }
                            for local_e in 0..cnt {
                                let eid = e_start + local_e;
                                let dst = &mut exp_stage[local_e * expert_stride_bytes..(local_e + 1) * expert_stride_bytes];
                                let g_src = &gt.bytes[eid * gt.expert_stride..eid * gt.expert_stride + g_bytes];
                                let u_src = &ut.bytes[eid * ut.expert_stride..eid * ut.expert_stride + u_bytes];
                                let d_src = &dt.bytes[eid * dt.expert_stride..eid * dt.expert_stride + d_bytes];
                                dst[g_base..g_base + g_bytes].copy_from_slice(g_src);
                                dst[u_base..u_base + u_bytes].copy_from_slice(u_src);
                                dst[d_base..d_base + d_bytes].copy_from_slice(d_src);
                            }
                            let buf = vk.upload_device_buffer(&exp_stage[..upload_bytes])?;
                            let moe_slab_idx = moe_slabs.len();
                            moe_slabs.push(buf);
                            expert_slabs.push(VkExpertSlabRange {
                                moe_slab_idx,
                                e_start: e_start as u32,
                                e_end: e_end as u32,
                            });
                            madvise_dontneed_slice(&gt.bytes[e_start * gt.expert_stride..e_end * gt.expert_stride]);
                            madvise_dontneed_slice(&ut.bytes[e_start * ut.expert_stride..e_end * ut.expert_stride]);
                            madvise_dontneed_slice(&dt.bytes[e_start * dt.expert_stride..e_end * dt.expert_stride]);
                            e_start = e_end;
                        }

                        (
                            router_slab_idx,
                            post_attn_norm_f32,
                            router_slab_idx,
                            post_ffn_norm_f32,
                            VkFfnSpec::Moe {
                                router_slab_idx,
                                router_vec4: router_f32 / 4,
                                bias_f32,
                                gu_kind,
                                down_kind,
                                gu_had_log2: gt.had_log2,
                                down_had_log2: dt.had_log2,
                                expert_stride_words: (expert_stride_bytes / 4) as u32,
                                g_qs_rel: (g_base / 4) as u32,
                                g_hi1_rel: ((g_base + g_hi1_off) / 4) as u32,
                                g_sc_rel: ((g_base + g_sc_off) / 4) as u32,
                                u_qs_rel: (u_base / 4) as u32,
                                u_hi1_rel: ((u_base + u_hi1_off) / 4) as u32,
                                u_sc_rel: ((u_base + u_sc_off) / 4) as u32,
                                d_qs_rel: (d_base / 4) as u32,
                                d_hi1_rel: ((d_base + d_hi1_off) / 4) as u32,
                                d_sc_rel: ((d_base + d_sc_off) / 4) as u32,
                                expert_slabs,
                                shared,
                            },
                        )
                    }
                }
            } else {
                if moe_mode == Qwen35MoeMode::AegonBounded {
                    bounded_expert_names.push(ExpertNames::dense_placeholder());
                    bounded_routers.push(Vec::new());
                    bounded_biases.push(Vec::new());
                    bounded_post_norms.push(Vec::new());
                }
                let g_name = format!("{p}.ffn_gate.weight");
                let u_name = format!("{p}.ffn_up.weight");
                let d_name = format!("{p}.ffn_down.weight");
                let ffn_gu_bytes = packed_f32_bytes(cfg.hidden_size)
                    + packed_matrix_bytes(&weights, &g_name)?
                    + packed_matrix_bytes(&weights, &u_name)?;
                let gu_slab_idx =
                    flush_if_needed(&mut slabs, &mut sb, &mut pending_release, ffn_gu_bytes)?;
                let post_attn_norm_f32 =
                    sb.push_f32_vec(&weights, &format!("{p}.post_attention_norm.weight"))?;
                let gate = push_matrix_auto_allow_fitq(&mut sb, &weights, &g_name)?;
                let up = push_matrix_auto_allow_fitq(&mut sb, &weights, &u_name)?;
                if up.had_log2 != gate.had_log2 {
                    return Err(format!("mismatched had_log2 between {g_name} and {u_name}"));
                }

                let ffn_down_bytes = packed_matrix_bytes(&weights, &d_name)?
                    + if sandwich_norm { packed_f32_bytes(cfg.hidden_size) } else { 0 };
                let down_slab_idx =
                    flush_if_needed(&mut slabs, &mut sb, &mut pending_release, ffn_down_bytes)?;
                let down = push_matrix_auto_allow_fitq(&mut sb, &weights, &d_name)?;
                let post_ffn_norm_f32 = if sandwich_norm {
                    sb.push_f32_vec(&weights, &format!("{p}.post_ffn_norm.weight"))?
                } else {
                    u32::MAX
                };
                pending_release.extend([g_name, u_name, d_name]);
                (
                    gu_slab_idx,
                    post_attn_norm_f32,
                    down_slab_idx,
                    post_ffn_norm_f32,
                    VkFfnSpec::Dense {
                        gu_slab_idx,
                        down_slab_idx,
                        gate,
                        up,
                        down,
                    },
                )
            };

            layers.push(VkQwen35Layer {
                attn_slab_idx,
                post_op_norm_slab_idx,
                post_attn_norm_slab_idx,
                post_ffn_norm_slab_idx,
                attn_norm_f32,
                post_op_norm_f32,
                post_attn_norm_f32,
                post_ffn_norm_f32,
                spec,
                ffn,
            });
        }
        drop(exp_stage);
        if !sb.data.is_empty() {
            slabs.push(sb.upload(&vk)?);
            for name in pending_release.drain(..) {
                release_matrix_pages(&weights, &name);
            }
        }
        for (i, s) in slabs.iter().chain(moe_slabs.iter()).enumerate() {
            if s.size > vk.max_storage_buffer_range as usize {
                return Err(format!(
                    "weight slab {i} size {} exceeds maxStorageBufferRange {}",
                    s.size, vk.max_storage_buffer_range
                ));
            }
        }

        let mut norm_sb = SlabBuilder::new();
        let final_norm_f32 = norm_sb.push_f32_vec(&weights, "output_norm.weight")?;
        let final_norm_slab = norm_sb.upload(&vk)?;
        let lm_chunks = build_lm_head_chunks_auto(&vk, &weights, lm_name)?;
        release_matrix_pages(&weights, lm_name);

        let (moe_slot_pipes, moe_expert_layouts, moe_lut_buf, bounded_moe) =
            if moe_mode != Qwen35MoeMode::LegacyResident {
                let moe = cfg.moe.as_ref().unwrap();
                let (pipes, layouts, lut_buf) = if is_fitq_moe {
                    let zero = ExpertFormatLayout {
                        gate_words: 0,
                        up_words: 0,
                        gate_hi1_words: 0,
                        gate_sc_words: 0,
                        down_hi1_words: 0,
                        down_sc_words: 0,
                    };
                    (None, [zero; 4], None)
                } else {
                    let pipes = MoeSlotPipelines::new(&vk)?;
                    let layouts = [
                        ExpertFormatLayout::for_dtype(
                            ExpertDType::Q2G64,
                            cfg.hidden_size,
                            moe.expert_intermediate,
                        ),
                        ExpertFormatLayout::for_dtype(
                            ExpertDType::Q2G32,
                            cfg.hidden_size,
                            moe.expert_intermediate,
                        ),
                        ExpertFormatLayout::for_dtype(
                            ExpertDType::Q3G32,
                            cfg.hidden_size,
                            moe.expert_intermediate,
                        ),
                        ExpertFormatLayout::for_dtype(
                            ExpertDType::Q4G32,
                            cfg.hidden_size,
                            moe.expert_intermediate,
                        ),
                    ];
                    let lut_buf = if moe_mode == Qwen35MoeMode::AegonResident {
                        Some(upload_lut_words(&vk, &moe_lut_words)?)
                    } else {
                        None
                    };
                    (Some(pipes), layouts, lut_buf)
                };
                let bdata = if moe_mode == Qwen35MoeMode::AegonBounded {
                    Some(Qwen35BoundedModelData {
                        expert_names: bounded_expert_names,
                        routers_f32: bounded_routers,
                        biases_f32: bounded_biases,
                        post_attn_norms_f32: bounded_post_norms,
                        max_expert_bytes: bounded_max_expert_bytes,
                        min_cache_slots: budget_plan.min_cache_slots,
                        mem_at_load,
                    })
                } else {
                    None
                };
                (pipes, layouts, lut_buf, bdata)
            } else {
                let zero = ExpertFormatLayout {
                    gate_words: 0,
                    up_words: 0,
                    gate_hi1_words: 0,
                    gate_sc_words: 0,
                    down_hi1_words: 0,
                    down_sc_words: 0,
                };
                (None, [zero; 4], None, None)
            };

        Ok(Self {
            weights,
            cfg,
            tokenizer,
            vk,
            slabs,
            moe_slabs,
            layers,
            final_norm_slab,
            final_norm_f32,
            lm_chunks,
            state_total_f32: st_f32,
            num_kv_bufs,
            any_moe_down_had,
            max_ctx,
            moe_mode,
            is_fitq_moe,
            moe_slot_pipes,
            moe_expert_layouts,
            moe_lut_buf,
            bounded_moe,
        })
    }
}

impl Qwen35VulkanModel {
    pub fn lm_chunks(&self) -> &[MixedLmHeadChunk] {
        &self.lm_chunks
    }
}

impl Drop for Qwen35VulkanModel {
    fn drop(&mut self) {
        if let Some(pipes) = self.moe_slot_pipes.take() {
            pipes.destroy(&self.vk);
        }
        if let Some(lut) = self.moe_lut_buf.take() {
            self.vk.free_buffer(lut);
        }
        for s in self.slabs.drain(..) {
            self.vk.free_buffer(s);
        }
        for s in self.moe_slabs.drain(..) {
            self.vk.free_buffer(s);
        }
        for c in self.lm_chunks.drain(..) {
            self.vk.free_buffer(c.slab);
        }
        let fn_slab = std::mem::replace(
            &mut self.final_norm_slab,
            VkBuf { buffer: 0, memory: 0, size: 0, mapped: ptr::null_mut() },
        );
        if fn_slab.buffer != 0 {
            self.vk.free_buffer(fn_slab);
        }
    }
}
