use std::sync::Arc;

use aegon_core::dory2::{Dory2Config, Dory2KvMode, Dory2LayerKind, Dory2Region};
use aegon_core::format::{DATA_ALIGN, align_up};
use aegon_core::handoff::KvFormat;
use aegon_core::quant::{fwht_inplace, q4_g32_scales_offset, quantize_act_q8_g32};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::WeightSource;
use aegon_cpu::kernels::gemv_view_pool;
use aegon_cpu::pool::CpuPool;

use crate::fastrpc::{DspResourceLease, FastRpc, RemoteArg, RemoteBuf, hmx_init_ok};
use crate::{
    MAT_DTYPE_FITQ, MAT_DTYPE_Q4_G32, alloc_dsp_mat_allow_fitq, copy_dsp_mat_striped,
    hex_kv_format_from_env, hvx_stripe_enabled, mat_dtype_at, mat_is_striped, merge_group_had,
    pack_had_log2, pack_mat_dtype, pack_mat_striped, q4_stripe_rearrange_in_place,
    should_stripe_mat,
};

use super::budget::{
    DORY2_LAYERS_PER_SLAB, check_dory2_hexagon_memory_fit, dory2_max_hexagon_ctx,
    validate_dory2_hexagon_weights,
};
use super::desc::{
    DORY2_LAYER_ATTN, DORY2_LAYER_GDP, DORY2_LAYER_MLP, DORY2_VL_FLAG_HAS_COND, DSP_METHOD_DORY2,
    Dory2HexStateLayout, Dory2LayerDesc,
};

pub trait Dory2DspBackend: Send + Sync {
    fn alloc_mapped(&self, size: usize) -> Result<(*mut u8, u64), String>;
    fn free_mapped(&self, ptr: *mut u8, dsp_va: u64, size: usize);
    fn sync_to_device(&self, ptr: *mut u8, size: usize) -> Result<(), String>;
    fn sync_from_device(&self, ptr: *mut u8, size: usize) -> Result<(), String>;
    fn invoke_dory2_step(&self, args: &mut [RemoteArg]) -> Result<(), String>;
    fn ensure_active(&self) -> Result<(), String>;
    fn yield_resources(&self);
    fn force_yield_resources(&self) {
        self.yield_resources();
    }
    fn is_dropped(&self) -> bool {
        false
    }
    fn vtcm_bytes(&self) -> u64;
    fn hmx_enabled(&self) -> bool {
        false
    }
    fn dsp_arch(&self) -> Option<u32> {
        None
    }
}

struct FastRpcDory2Backend {
    rpc: Arc<FastRpc>,
    handle: u64,
    lease: DspResourceLease,
    vtcm_bytes: u64,
    hmx_on: bool,
}

impl FastRpcDory2Backend {
    fn open(dsp_dir: &str) -> Result<Self, String> {
        let rpc = Arc::new(FastRpc::load(Some(dsp_dir))?);
        rpc.enable_unsigned_pd()?;
        let uri = rpc.dsp_skel_uri()?;
        let handle = rpc.open(uri)?;
        let init_out = match rpc.dsp_init_with_udma_watched(handle, 4, 8 * 1024 * 1024) {
            Ok(out) => out,
            Err(e) => {
                rpc.close(handle);
                return Err(e);
            }
        };
        let vtcm_bytes = init_out[1];
        let hmx_on = hmx_init_ok(init_out[5]);
        let stripe_on = hvx_stripe_enabled(vtcm_bytes);
        let lease = DspResourceLease::new(4, 8 * 1024 * 1024, stripe_on, hmx_on, true);
        lease.yield_resources(&rpc, handle);
        Ok(Self {
            rpc,
            handle,
            lease,
            vtcm_bytes,
            hmx_on,
        })
    }
}

impl Dory2DspBackend for FastRpcDory2Backend {
    fn alloc_mapped(&self, size: usize) -> Result<(*mut u8, u64), String> {
        let ptr = self.rpc.alloc_rpcmem(size)?;
        let fd = match self.rpc.to_fd(ptr) {
            Ok(fd) => fd,
            Err(e) => {
                self.rpc.free_rpcmem(ptr);
                return Err(e);
            }
        };
        match self.rpc.map_static(fd, ptr as u64, size) {
            Ok(rva) if rva != 0 && rva.saturating_add(size as u64) <= u32::MAX as u64 => {
                Ok((ptr, rva))
            }
            Ok(rva) => {
                if rva != 0 {
                    self.rpc.unmap_static(rva, size);
                }
                self.rpc.free_rpcmem(ptr);
                Err(format!(
                    "Hexagon Dory2 map_static returned out-of-range 32-bit DSP VA 0x{rva:x} (size={size})"
                ))
            }
            Err(e) => {
                self.rpc.free_rpcmem(ptr);
                Err(e)
            }
        }
    }

    fn free_mapped(&self, ptr: *mut u8, dsp_va: u64, size: usize) {
        if dsp_va != 0 {
            self.rpc.unmap_static(dsp_va, size);
        }
        if !ptr.is_null() {
            self.rpc.free_rpcmem(ptr);
        }
    }

    fn sync_to_device(&self, ptr: *mut u8, size: usize) -> Result<(), String> {
        let mut args = [RemoteArg {
            buf: RemoteBuf {
                pv: ptr.cast(),
                n_len: size,
            },
        }];
        self.rpc.invoke(self.handle, 6, 1, 0, &mut args)
    }

    fn sync_from_device(&self, ptr: *mut u8, size: usize) -> Result<(), String> {
        let mut args = [RemoteArg {
            buf: RemoteBuf {
                pv: ptr.cast(),
                n_len: size,
            },
        }];
        self.rpc.invoke(self.handle, 6, 0, 1, &mut args)
    }

    fn invoke_dory2_step(&self, args: &mut [RemoteArg]) -> Result<(), String> {
        self.rpc.invoke(self.handle, DSP_METHOD_DORY2, 2, 3, args)
    }

    fn ensure_active(&self) -> Result<(), String> {
        self.lease.ensure_active_watched(&self.rpc, self.handle)
    }

    fn yield_resources(&self) {
        self.lease.yield_resources(&self.rpc, self.handle);
    }

    fn force_yield_resources(&self) {
        self.lease.force_yield_resources(&self.rpc, self.handle);
    }

    fn is_dropped(&self) -> bool {
        self.lease.is_dropped()
    }

    fn vtcm_bytes(&self) -> u64 {
        self.vtcm_bytes
    }

    fn hmx_enabled(&self) -> bool {
        self.hmx_on
    }

    fn dsp_arch(&self) -> Option<u32> {
        self.rpc.dsp_arch()
    }
}

impl Drop for FastRpcDory2Backend {
    fn drop(&mut self) {
        self.lease.yield_resources(&self.rpc, self.handle);
        self.rpc.close(self.handle);
    }
}

pub(crate) struct MappedBuf {
    pub ptr: *mut u8,
    pub size: usize,
    pub dsp_va: u64,
}

// SAFETY: `MappedBuf` owns a unique DSP-mapped rpcmem or low32 host allocation freed on drop.
unsafe impl Send for MappedBuf {}
// SAFETY: `MappedBuf` is read-only across threads for model weights and synchronized for sessions.
unsafe impl Sync for MappedBuf {}

#[derive(Clone)]
pub(crate) struct PhysicalLayerTemplate {
    pub desc: Dory2LayerDesc,
    pub gamma_base_off: u32,
    pub beta_base_off: u32,
    pub gate_base_off: u32,
    pub ag_base_off: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct SeamOffsets {
    pub entry_norm_off: u32,
    pub base_alpha_off: u32,
    pub entry_gamma_off: u32,
    pub entry_beta_off: u32,
    pub input_mix_off: u32,
    pub exit_gate_off: u32,
    pub state_proj_qs_off: u32,
    pub state_proj_hi_off: u32,
    pub state_proj_sc_off: u32,
    pub state_proj_bias_off: u32,
    pub state_proj_dtype_pack: u32,
    pub state_proj_striped: bool,
    pub output_norm_off: u32,
}

pub struct Dory2HexagonModel {
    pub weights: WeightSource,
    pub cfg: Dory2Config,
    pub tokenizer: AegonTokenizer,
    pub kv_format: KvFormat,
    pub max_ctx: usize,
    pub hmx_on: bool,
    pub(crate) backend: Arc<dyn Dory2DspBackend>,
    pub(crate) slabs: Vec<MappedBuf>,
    pub(crate) seam: MappedBuf,
    pub(crate) seam_offs: SeamOffsets,
    pub(crate) lm_head: Option<MappedBuf>,
    pub(crate) lm_head_sc_off: u32,
    pub(crate) lm_head_had_log2: u32,
    pub(crate) lm_head_striped: bool,
    pub(crate) layers: Vec<PhysicalLayerTemplate>,
    pub(crate) static_model_bytes: u64,
    pub(crate) vlayers_max_bytes: usize,
    pub(crate) output_had: u32,
}

fn copy_f32_tensor(
    weights: &WeightSource,
    buf: &mut [u8],
    name: &str,
    off: u32,
    expected_len: usize,
) -> Result<(), String> {
    let v = weights.read_f32_vec(name)?;
    if v.len() != expected_len {
        return Err(format!(
            "dory2 tensor '{name}' len {} != expected {expected_len}",
            v.len()
        ));
    }
    let dst = &mut buf[off as usize..off as usize + expected_len * 4];
    for (i, &val) in v.iter().enumerate() {
        dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    Ok(())
}

fn record_dory2_slot_dtype(
    md: &mut u32,
    fitq_mask: &mut u32,
    slot: u32,
    dt: u32,
    stripe_on: bool,
    rows: usize,
    cols: usize,
) {
    if dt == MAT_DTYPE_FITQ {
        *fitq_mask |= 1u32 << slot;
        return;
    }
    pack_mat_dtype(md, slot, dt);
    pack_mat_striped(md, slot, stripe_on && should_stripe_mat(dt, rows, cols));
}

#[inline]
fn dory2_slot_dtype_and_stripe(d: &Dory2LayerDesc, slot: u32) -> (u32, bool) {
    if (d.fitq_mask >> slot) & 1 != 0 {
        (MAT_DTYPE_FITQ, false)
    } else {
        (mat_dtype_at(d.mat_dtypes, slot), mat_is_striped(d.mat_dtypes, slot))
    }
}

fn merge_dory2_qkv_had(
    acc: &mut Option<(String, u32)>,
    name: &str,
    dt: u32,
    had: u32,
) -> Result<(), String> {
    if dt == MAT_DTYPE_FITQ {
        return Ok(());
    }
    match acc {
        Some((first_name, first_had)) => {
            *first_had = merge_group_had("attn_qkv", first_name, *first_had, name, had)?;
        }
        None => {
            *acc = Some((name.to_string(), had));
        }
    }
    Ok(())
}

impl Dory2HexagonModel {
    pub fn load(weights: WeightSource, dsp_dir: &str, max_ctx: usize) -> Result<Self, String> {
        let initial_mem_avail = aegon_core::mem_guard::read_mem_available_bytes();
        let initial_mem_margin = aegon_core::mem_guard::mem_margin_bytes();
        let kv_format = hex_kv_format_from_env()?;
        let cfg = weights.load_dory2_config()?;
        validate_dory2_hexagon_weights(&cfg, &weights)?;
        let default_loops = cfg.default_loops;
        let max_fit = dory2_max_hexagon_ctx(&weights, default_loops, Dory2KvMode::PerLoop, kv_format)?;
        if max_ctx == 0 || max_ctx > max_fit {
            return Err(format!(
                "dory2 hexagon: requested max_ctx={max_ctx} exceeds limit {max_fit} for default loops={default_loops}, PerLoop, kv_format={kv_format:?}"
            ));
        }
        let wb = super::budget::dory2_weight_budget_from_weights(&weights, &cfg)?;
        let st = Dory2HexStateLayout::from_config(
            &cfg,
            max_ctx,
            default_loops,
            Dory2KvMode::PerLoop,
            kv_format,
        );
        let mandatory = super::budget::dory2_mandatory_mapped_bytes(&wb, st.total_bytes);
        let va_reserve = super::budget::dory2_va_reserve_bytes(&cfg);
        let pre_try_dsp_lm = super::budget::dory2_should_try_dsp_lm_head(
            mandatory,
            wb.lm_head_size as u64,
            va_reserve,
            crate::HEXAGON_DENSE_MAPPED_RPCMEM_BYTES,
            initial_mem_avail,
            initial_mem_margin,
        );
        let planned =
            mandatory.saturating_add(if pre_try_dsp_lm { wb.lm_head_size as u64 } else { 0 });
        aegon_core::mem_guard::check_pinned_memory_decision(
            planned,
            initial_mem_avail,
            initial_mem_margin,
            Some("try --backend cpu"),
        )?;
        let backend: Arc<dyn Dory2DspBackend> = Arc::new(FastRpcDory2Backend::open(dsp_dir)?);
        let window_bytes = crate::hexagon_window_bytes_for_arch(false, backend.dsp_arch());
        let try_dsp_lm = super::budget::dory2_should_try_dsp_lm_head(
            mandatory,
            wb.lm_head_size as u64,
            va_reserve,
            window_bytes,
            initial_mem_avail,
            initial_mem_margin,
        );
        let planned_for_window =
            mandatory.saturating_add(if try_dsp_lm { wb.lm_head_size as u64 } else { 0 });
        let required = planned_for_window.saturating_add(va_reserve);
        if required > window_bytes {
            let gib = 1024.0 * 1024.0 * 1024.0;
            return Err(format!(
                "dory2 hexagon: model requires {:.2} GiB of mapped rpcmem ({:.2} GiB weights+state + {:.2} GiB VA reserve), \
                 exceeding the ~{:.2} GiB 32-bit CDSP address window; use the Vulkan or CPU backend for this model",
                required as f64 / gib,
                planned_for_window as f64 / gib,
                va_reserve as f64 / gib,
                window_bytes as f64 / gib,
            ));
        }
        Self::load_with_backend_opts(weights, max_ctx, kv_format, backend, try_dsp_lm)
    }

    pub fn load_with_backend(
        weights: WeightSource,
        max_ctx: usize,
        kv_format: KvFormat,
        backend: Arc<dyn Dory2DspBackend>,
    ) -> Result<Self, String> {
        Self::load_with_backend_opts(weights, max_ctx, kv_format, backend, true)
    }

    fn load_with_backend_opts(
        weights: WeightSource,
        max_ctx: usize,
        kv_format: KvFormat,
        backend: Arc<dyn Dory2DspBackend>,
        try_dsp_lm: bool,
    ) -> Result<Self, String> {
        let cfg = weights.load_dory2_config()?;
        validate_dory2_hexagon_weights(&cfg, &weights)?;
        let tokenizer = weights.load_tokenizer()?;

        let hs = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let vd = cfg.gdp_value_total();
        let conv_ch = cfg.conv_channels();
        let gdp_in_rows = cfg.gdp_in_rows();
        let rank = cfg.adapter_rank;
        let cond_rows = cfg.cond_rows();
        let stripe_on = hvx_stripe_enabled(backend.vtcm_bytes());

        let mut slabs: Vec<MappedBuf> = Vec::new();
        let mut layers: Vec<PhysicalLayerTemplate> = Vec::with_capacity(cfg.num_layers());
        let mut total_slab_bytes = 0u64;

        let n_layers = cfg.num_layers();
        let mut start = 0usize;
        while start < n_layers {
            let end = (start + DORY2_LAYERS_PER_SLAB).min(n_layers);
            let mut cursor = 0u64;
            let mut batch_templates = Vec::with_capacity(end - start);

            for l in start..end {
                let p = format!("blk.{l}");
                let mut desc = Dory2LayerDesc::default();
                let mut md = 0u32;
                let mut hp = 0u32;
                let mut fitq_mask = 0u32;
                cursor = align_up(cursor, DATA_ALIGN);
                desc.norm_off = cursor as u32;
                cursor += (hs * 4) as u64;

                let (mut gamma_base_off, mut beta_base_off, mut gate_base_off, mut ag_base_off) =
                    (0u32, 0u32, 0u32, 0u32);
                match cfg.region(l) {
                    Dory2Region::Input => {}
                    Dory2Region::Recurrent | Dory2Region::Output => {
                        desc.flags |= DORY2_VL_FLAG_HAS_COND;
                        let rows = if cfg.region(l) == Dory2Region::Recurrent {
                            cond_rows
                        } else {
                            cfg.max_loops
                        };
                        cursor = align_up(cursor, DATA_ALIGN);
                        gamma_base_off = cursor as u32;
                        cursor += (rows * hs * 4) as u64;
                        cursor = align_up(cursor, DATA_ALIGN);
                        beta_base_off = cursor as u32;
                        cursor += (rows * hs * 4) as u64;
                        cursor = align_up(cursor, DATA_ALIGN);
                        gate_base_off = cursor as u32;
                        cursor += (rows * hs * 4) as u64;
                        cursor = align_up(cursor, DATA_ALIGN);
                        ag_base_off = cursor as u32;
                        cursor += (rows * rank * 4) as u64;

                        let (d_qs, d_hi, d_sc, d_dt, d_had) =
                            alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &format!("{p}.loop_down.weight"), rank, hs)?;
                        let (u_qs, u_hi, u_sc, u_dt, u_had) =
                            alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &format!("{p}.loop_up.weight"), hs, rank)?;
                        desc.down_qs_off = d_qs;
                        desc.down_hi_off = d_hi;
                        desc.down_sc_off = d_sc;
                        desc.up_qs_off = u_qs;
                        desc.up_hi_off = u_hi;
                        desc.up_sc_off = u_sc;
                        record_dory2_slot_dtype(&mut md, &mut fitq_mask, 4, d_dt, stripe_on, rank, hs);
                        record_dory2_slot_dtype(&mut md, &mut fitq_mask, 5, u_dt, stripe_on, hs, rank);
                        pack_had_log2(&mut hp, 2, d_had);
                        pack_had_log2(&mut hp, 3, u_had);
                    }
                }

                match cfg.layer_kinds[l] {
                    Dory2LayerKind::Gdp => {
                        desc.kind = DORY2_LAYER_GDP;
                        let (in_qs, in_hi, in_sc, in_dt, in_had) = alloc_dsp_mat_allow_fitq(
                            &weights,
                            &mut cursor,
                            &format!("{p}.gdp_in.weight"),
                            gdp_in_rows,
                            hs,
                        )?;
                        let (o_qs, o_hi, o_sc, o_dt, o_had) = alloc_dsp_mat_allow_fitq(
                            &weights,
                            &mut cursor,
                            &format!("{p}.gdp_out.weight"),
                            hs,
                            vd,
                        )?;
                        desc.w0_qs_off = in_qs;
                        desc.w0_hi_off = in_hi;
                        desc.w0_sc_off = in_sc;
                        desc.w1_qs_off = o_qs;
                        desc.w1_hi_off = o_hi;
                        desc.w1_sc_off = o_sc;
                        record_dory2_slot_dtype(&mut md, &mut fitq_mask, 0, in_dt, stripe_on, gdp_in_rows, hs);
                        record_dory2_slot_dtype(&mut md, &mut fitq_mask, 1, o_dt, stripe_on, hs, vd);
                        pack_had_log2(&mut hp, 0, in_had);
                        pack_had_log2(&mut hp, 1, o_had);

                        cursor = align_up(cursor, DATA_ALIGN);
                        desc.gdp_conv_off = cursor as u32;
                        cursor += (conv_ch * cfg.conv_kernel * 4) as u64;
                        cursor = align_up(cursor, DATA_ALIGN);
                        desc.gdp_a_log_off = cursor as u32;
                        cursor += (cfg.gdp_value_heads * 4) as u64;
                        cursor = align_up(cursor, DATA_ALIGN);
                        desc.gdp_dt_bias_off = cursor as u32;
                        cursor += (cfg.gdp_value_heads * 4) as u64;
                        cursor = align_up(cursor, DATA_ALIGN);
                        desc.gdp_norm_off = cursor as u32;
                        cursor += (vd * 4) as u64;
                    }
                    Dory2LayerKind::Attention => {
                        desc.kind = DORY2_LAYER_ATTN;
                        let q_name = format!("{p}.attn_q.weight");
                        let k_name = format!("{p}.attn_k.weight");
                        let v_name = format!("{p}.attn_v.weight");
                        let o_name = format!("{p}.attn_output.weight");
                        let (q_qs, q_hi, q_sc, q_dt, q_had) =
                            alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &q_name, q_dim, hs)?;
                        let (k_qs, k_hi, k_sc, k_dt, k_had) =
                            alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &k_name, kv_dim, hs)?;
                        let (v_qs, v_hi, v_sc, v_dt, v_had) =
                            alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &v_name, kv_dim, hs)?;
                        let (o_qs, o_hi, o_sc, o_dt, o_had) =
                            alloc_dsp_mat_allow_fitq(&weights, &mut cursor, &o_name, hs, q_dim)?;
                        let mut qkv_had_acc: Option<(String, u32)> = None;
                        merge_dory2_qkv_had(&mut qkv_had_acc, &q_name, q_dt, q_had)?;
                        merge_dory2_qkv_had(&mut qkv_had_acc, &k_name, k_dt, k_had)?;
                        merge_dory2_qkv_had(&mut qkv_had_acc, &v_name, v_dt, v_had)?;
                        desc.w0_qs_off = q_qs;
                        desc.w0_hi_off = q_hi;
                        desc.w0_sc_off = q_sc;
                        desc.w1_qs_off = k_qs;
                        desc.w1_hi_off = k_hi;
                        desc.w1_sc_off = k_sc;
                        desc.w2_qs_off = v_qs;
                        desc.w2_hi_off = v_hi;
                        desc.w2_sc_off = v_sc;
                        desc.w3_qs_off = o_qs;
                        desc.w3_hi_off = o_hi;
                        desc.w3_sc_off = o_sc;
                        record_dory2_slot_dtype(&mut md, &mut fitq_mask, 0, q_dt, stripe_on, q_dim, hs);
                        record_dory2_slot_dtype(&mut md, &mut fitq_mask, 1, k_dt, stripe_on, kv_dim, hs);
                        record_dory2_slot_dtype(&mut md, &mut fitq_mask, 2, v_dt, stripe_on, kv_dim, hs);
                        record_dory2_slot_dtype(&mut md, &mut fitq_mask, 3, o_dt, stripe_on, hs, q_dim);
                        pack_had_log2(&mut hp, 0, qkv_had_acc.map_or(0, |(_, h)| h));
                        pack_had_log2(&mut hp, 1, o_had);
                    }
                    Dory2LayerKind::Mlp => {
                        desc.kind = DORY2_LAYER_MLP;
                        let (u_qs, u_hi, u_sc, u_dt, u_had) = alloc_dsp_mat_allow_fitq(
                            &weights,
                            &mut cursor,
                            &format!("{p}.ffn_up.weight"),
                            inter,
                            hs,
                        )?;
                        let (d_qs, d_hi, d_sc, d_dt, d_had) = alloc_dsp_mat_allow_fitq(
                            &weights,
                            &mut cursor,
                            &format!("{p}.ffn_down.weight"),
                            hs,
                            inter,
                        )?;
                        desc.w0_qs_off = u_qs;
                        desc.w0_hi_off = u_hi;
                        desc.w0_sc_off = u_sc;
                        desc.w1_qs_off = d_qs;
                        desc.w1_hi_off = d_hi;
                        desc.w1_sc_off = d_sc;
                        record_dory2_slot_dtype(&mut md, &mut fitq_mask, 0, u_dt, stripe_on, inter, hs);
                        record_dory2_slot_dtype(&mut md, &mut fitq_mask, 1, d_dt, stripe_on, hs, inter);
                        pack_had_log2(&mut hp, 0, u_had);
                        pack_had_log2(&mut hp, 1, d_had);
                    }
                }
                desc.mat_dtypes = md;
                desc.had_log2_pack = hp;
                desc.fitq_mask = fitq_mask;
                batch_templates.push(PhysicalLayerTemplate {
                    desc,
                    gamma_base_off,
                    beta_base_off,
                    gate_base_off,
                    ag_base_off,
                });
            }

            let slab_size = align_up(cursor.max(4096), 4096) as usize;
            let (ptr, dsp_va) = match backend.alloc_mapped(slab_size) {
                Ok(v) => v,
                Err(e) => {
                    for s in slabs {
                        backend.free_mapped(s.ptr, s.dsp_va, s.size);
                    }
                    return Err(e);
                }
            };
            // SAFETY: `ptr` points to a uniquely owned writable mapping of `slab_size` bytes.
            let slab_buf = unsafe { std::slice::from_raw_parts_mut(ptr, slab_size) };
            slab_buf.fill(0);

            let fill_res = (|| -> Result<(), String> {
                for (offset_i, tmpl) in batch_templates.iter_mut().enumerate() {
                    let l = start + offset_i;
                    let p = format!("blk.{l}");
                    tmpl.desc.slab_dsp_va = dsp_va as u32;
                    let d = &tmpl.desc;
                    copy_f32_tensor(&weights, slab_buf, &format!("{p}.norm.weight"), d.norm_off, hs)?;
                    match cfg.region(l) {
                        Dory2Region::Input => {}
                        Dory2Region::Recurrent | Dory2Region::Output => {
                            let rows = if cfg.region(l) == Dory2Region::Recurrent {
                                cond_rows
                            } else {
                                cfg.max_loops
                            };
                            copy_f32_tensor(
                                &weights,
                                slab_buf,
                                &format!("{p}.loop_gamma"),
                                tmpl.gamma_base_off,
                                rows * hs,
                            )?;
                            copy_f32_tensor(
                                &weights,
                                slab_buf,
                                &format!("{p}.loop_beta"),
                                tmpl.beta_base_off,
                                rows * hs,
                            )?;
                            copy_f32_tensor(
                                &weights,
                                slab_buf,
                                &format!("{p}.loop_gate"),
                                tmpl.gate_base_off,
                                rows * hs,
                            )?;
                            copy_f32_tensor(
                                &weights,
                                slab_buf,
                                &format!("{p}.loop_adapter_gate"),
                                tmpl.ag_base_off,
                                rows * rank,
                            )?;
                            let (d4_dt, d4_st) = dory2_slot_dtype_and_stripe(d, 4);
                            copy_dsp_mat_striped(
                                &weights,
                                slab_buf,
                                &format!("{p}.loop_down.weight"),
                                d.down_qs_off,
                                d4_dt,
                                rank,
                                hs,
                                d4_st,
                            )?;
                            let (d5_dt, d5_st) = dory2_slot_dtype_and_stripe(d, 5);
                            copy_dsp_mat_striped(
                                &weights,
                                slab_buf,
                                &format!("{p}.loop_up.weight"),
                                d.up_qs_off,
                                d5_dt,
                                hs,
                                rank,
                                d5_st,
                            )?;
                        }
                    }
                    match cfg.layer_kinds[l] {
                        Dory2LayerKind::Gdp => {
                            let (s0_dt, s0_st) = dory2_slot_dtype_and_stripe(d, 0);
                            copy_dsp_mat_striped(
                                &weights,
                                slab_buf,
                                &format!("{p}.gdp_in.weight"),
                                d.w0_qs_off,
                                s0_dt,
                                gdp_in_rows,
                                hs,
                                s0_st,
                            )?;
                            let (s1_dt, s1_st) = dory2_slot_dtype_and_stripe(d, 1);
                            copy_dsp_mat_striped(
                                &weights,
                                slab_buf,
                                &format!("{p}.gdp_out.weight"),
                                d.w1_qs_off,
                                s1_dt,
                                hs,
                                vd,
                                s1_st,
                            )?;
                            copy_f32_tensor(
                                &weights,
                                slab_buf,
                                &format!("{p}.gdp_conv.weight"),
                                d.gdp_conv_off,
                                conv_ch * cfg.conv_kernel,
                            )?;
                            copy_f32_tensor(
                                &weights,
                                slab_buf,
                                &format!("{p}.gdp_a_log"),
                                d.gdp_a_log_off,
                                cfg.gdp_value_heads,
                            )?;
                            copy_f32_tensor(
                                &weights,
                                slab_buf,
                                &format!("{p}.gdp_dt_bias"),
                                d.gdp_dt_bias_off,
                                cfg.gdp_value_heads,
                            )?;
                            copy_f32_tensor(
                                &weights,
                                slab_buf,
                                &format!("{p}.gdp_norm.weight"),
                                d.gdp_norm_off,
                                vd,
                            )?;
                        }
                        Dory2LayerKind::Attention => {
                            let (s0_dt, s0_st) = dory2_slot_dtype_and_stripe(d, 0);
                            copy_dsp_mat_striped(
                                &weights,
                                slab_buf,
                                &format!("{p}.attn_q.weight"),
                                d.w0_qs_off,
                                s0_dt,
                                q_dim,
                                hs,
                                s0_st,
                            )?;
                            let (s1_dt, s1_st) = dory2_slot_dtype_and_stripe(d, 1);
                            copy_dsp_mat_striped(
                                &weights,
                                slab_buf,
                                &format!("{p}.attn_k.weight"),
                                d.w1_qs_off,
                                s1_dt,
                                kv_dim,
                                hs,
                                s1_st,
                            )?;
                            let (s2_dt, s2_st) = dory2_slot_dtype_and_stripe(d, 2);
                            copy_dsp_mat_striped(
                                &weights,
                                slab_buf,
                                &format!("{p}.attn_v.weight"),
                                d.w2_qs_off,
                                s2_dt,
                                kv_dim,
                                hs,
                                s2_st,
                            )?;
                            let (s3_dt, s3_st) = dory2_slot_dtype_and_stripe(d, 3);
                            copy_dsp_mat_striped(
                                &weights,
                                slab_buf,
                                &format!("{p}.attn_output.weight"),
                                d.w3_qs_off,
                                s3_dt,
                                hs,
                                q_dim,
                                s3_st,
                            )?;
                        }
                        Dory2LayerKind::Mlp => {
                            let (s0_dt, s0_st) = dory2_slot_dtype_and_stripe(d, 0);
                            copy_dsp_mat_striped(
                                &weights,
                                slab_buf,
                                &format!("{p}.ffn_up.weight"),
                                d.w0_qs_off,
                                s0_dt,
                                inter,
                                hs,
                                s0_st,
                            )?;
                            let (s1_dt, s1_st) = dory2_slot_dtype_and_stripe(d, 1);
                            copy_dsp_mat_striped(
                                &weights,
                                slab_buf,
                                &format!("{p}.ffn_down.weight"),
                                d.w1_qs_off,
                                s1_dt,
                                hs,
                                inter,
                                s1_st,
                            )?;
                        }
                    }
                }
                backend.sync_to_device(ptr, slab_size)
            })();
            if let Err(e) = fill_res {
                backend.free_mapped(ptr, dsp_va, slab_size);
                for s in slabs {
                    backend.free_mapped(s.ptr, s.dsp_va, s.size);
                }
                return Err(e);
            }
            slabs.push(MappedBuf {
                ptr,
                size: slab_size,
                dsp_va,
            });
            total_slab_bytes += slab_size as u64;
            layers.extend(batch_templates);
            start = end;
        }

        let mut seam_cursor = 0u64;
        let alloc_f32 = |cur: &mut u64, len: usize| -> u32 {
            *cur = align_up(*cur, DATA_ALIGN);
            let off = *cur as u32;
            *cur += (len * 4) as u64;
            off
        };
        let entry_norm_off = alloc_f32(&mut seam_cursor, hs);
        let base_alpha_off = alloc_f32(&mut seam_cursor, hs);
        let entry_gamma_off = alloc_f32(&mut seam_cursor, cond_rows * hs);
        let entry_beta_off = alloc_f32(&mut seam_cursor, cond_rows * hs);
        let input_mix_off = alloc_f32(&mut seam_cursor, cond_rows * hs);
        let exit_gate_off = alloc_f32(&mut seam_cursor, cond_rows * hs);
        let state_proj_bias_off = alloc_f32(&mut seam_cursor, hs);
        let output_norm_off = alloc_f32(&mut seam_cursor, hs);
        let (sp_qs, sp_hi, sp_sc, sp_dt, sp_had) =
            alloc_dsp_mat_allow_fitq(&weights, &mut seam_cursor, "loop.state_proj.weight", hs, hs)?;
        let sp_striped = sp_dt != MAT_DTYPE_FITQ && stripe_on && should_stripe_mat(sp_dt, hs, hs);
        let seam_size = align_up(seam_cursor.max(4096), 4096) as usize;
        let (seam_ptr, seam_va) = match backend.alloc_mapped(seam_size) {
            Ok(v) => v,
            Err(e) => {
                for s in slabs {
                    backend.free_mapped(s.ptr, s.dsp_va, s.size);
                }
                return Err(e);
            }
        };
        // SAFETY: `seam_ptr` points to a uniquely owned writable mapping of `seam_size` bytes.
        let seam_buf = unsafe { std::slice::from_raw_parts_mut(seam_ptr, seam_size) };
        seam_buf.fill(0);
        let seam_fill = (|| -> Result<(), String> {
            copy_f32_tensor(&weights, seam_buf, "loop.entry_norm.weight", entry_norm_off, hs)?;
            copy_f32_tensor(&weights, seam_buf, "loop.base_alpha", base_alpha_off, hs)?;
            copy_f32_tensor(&weights, seam_buf, "loop.entry_gamma", entry_gamma_off, cond_rows * hs)?;
            copy_f32_tensor(&weights, seam_buf, "loop.entry_beta", entry_beta_off, cond_rows * hs)?;
            copy_f32_tensor(&weights, seam_buf, "loop.input_mix", input_mix_off, cond_rows * hs)?;
            copy_f32_tensor(&weights, seam_buf, "loop.exit_gate", exit_gate_off, cond_rows * hs)?;
            copy_f32_tensor(&weights, seam_buf, "loop.state_proj.bias", state_proj_bias_off, hs)?;
            copy_f32_tensor(&weights, seam_buf, "output_norm.weight", output_norm_off, hs)?;
            copy_dsp_mat_striped(
                &weights,
                seam_buf,
                "loop.state_proj.weight",
                sp_qs,
                sp_dt,
                hs,
                hs,
                sp_striped,
            )?;
            backend.sync_to_device(seam_ptr, seam_size)
        })();
        if let Err(e) = seam_fill {
            backend.free_mapped(seam_ptr, seam_va, seam_size);
            for s in slabs {
                backend.free_mapped(s.ptr, s.dsp_va, s.size);
            }
            return Err(e);
        }
        let seam = MappedBuf {
            ptr: seam_ptr,
            size: seam_size,
            dsp_va: seam_va,
        };
        let seam_offs = SeamOffsets {
            entry_norm_off,
            base_alpha_off,
            entry_gamma_off,
            entry_beta_off,
            input_mix_off,
            exit_gate_off,
            state_proj_qs_off: sp_qs,
            state_proj_hi_off: sp_hi,
            state_proj_sc_off: sp_sc,
            state_proj_bias_off,
            state_proj_dtype_pack: (sp_dt & 0x0f) | ((sp_had & 0xf) << 4),
            state_proj_striped: sp_striped,
            output_norm_off,
        };

        let output_had = weights.hadamard_log2("output.weight");
        let lm_raw = weights.q4_soa_size_bytes("output.weight")?;
        let lm_alloc = align_up(lm_raw as u64, 4096) as usize;
        let lm_striped = stripe_on && should_stripe_mat(MAT_DTYPE_Q4_G32, vocab, hs);
        let lm_sc_off = q4_g32_scales_offset(vocab, hs) as u32;
        let lm_head = if try_dsp_lm {
            match backend.alloc_mapped(lm_alloc) {
                Ok((lm_ptr, lm_va)) => {
                    // SAFETY: `lm_ptr` points to a uniquely owned writable mapping of `lm_alloc` bytes.
                    let lm_buf = unsafe { std::slice::from_raw_parts_mut(lm_ptr, lm_raw) };
                    if lm_alloc > lm_raw {
                        // SAFETY: `lm_ptr` owns `lm_alloc` bytes and `lm_raw < lm_alloc`.
                        unsafe { std::ptr::write_bytes(lm_ptr.add(lm_raw), 0, lm_alloc - lm_raw) };
                    }
                    let res = (|| -> Result<(), String> {
                        weights.write_matrix_as_q4_soa("output.weight", lm_buf)?;
                        if lm_striped {
                            q4_stripe_rearrange_in_place(lm_buf, vocab, hs);
                        }
                        backend.sync_to_device(lm_ptr, lm_alloc)
                    })();
                    match res {
                        Ok(()) => Some(MappedBuf {
                            ptr: lm_ptr,
                            size: lm_alloc,
                            dsp_va: lm_va,
                        }),
                        Err(e) => {
                            backend.free_mapped(lm_ptr, lm_va, lm_alloc);
                            backend.free_mapped(seam.ptr, seam.dsp_va, seam.size);
                            for s in slabs {
                                backend.free_mapped(s.ptr, s.dsp_va, s.size);
                            }
                            return Err(e);
                        }
                    }
                }
                Err(_) => None,
            }
        } else {
            None
        };

        let lm_bytes = lm_head.as_ref().map_or(0u64, |b| b.size as u64);
        let static_model_bytes = total_slab_bytes
            .saturating_add(seam.size as u64)
            .saturating_add(lm_bytes);
        let max_vlayers = cfg.virtual_layers(cfg.max_loops);
        let vlayers_max_bytes = align_up(
            (max_vlayers * std::mem::size_of::<Dory2LayerDesc>()) as u64,
            4096,
        ) as usize;

        let default_state = Dory2HexStateLayout::from_config(
            &cfg,
            max_ctx,
            cfg.default_loops,
            Dory2KvMode::PerLoop,
            kv_format,
        );
        if let Err(e) = check_dory2_hexagon_memory_fit(
            &cfg,
            static_model_bytes,
            vlayers_max_bytes,
            default_state.total_bytes,
            max_ctx,
            cfg.default_loops,
            Dory2KvMode::PerLoop,
            kv_format,
        ) {
            if let Some(lm) = lm_head {
                backend.free_mapped(lm.ptr, lm.dsp_va, lm.size);
            }
            backend.free_mapped(seam.ptr, seam.dsp_va, seam.size);
            for s in slabs {
                backend.free_mapped(s.ptr, s.dsp_va, s.size);
            }
            return Err(e);
        }

        let hmx_on = backend.hmx_enabled();
        Ok(Self {
            weights,
            cfg,
            tokenizer,
            kv_format,
            max_ctx,
            hmx_on,
            backend,
            slabs,
            seam,
            seam_offs,
            lm_head,
            lm_head_sc_off: lm_sc_off,
            lm_head_had_log2: output_had,
            lm_head_striped: lm_striped,
            layers,
            static_model_bytes,
            vlayers_max_bytes,
            output_had,
        })
    }

    pub fn static_weight_bytes(&self) -> u64 {
        self.static_model_bytes
    }

    pub fn vtcm_bytes(&self) -> u64 {
        self.backend.vtcm_bytes()
    }

    pub fn has_dsp_lm_head(&self) -> bool {
        self.lm_head.is_some()
    }

    pub fn embed_token(&self, token_id: u32, out: &mut [f32]) -> Result<(), String> {
        let hs = self.cfg.hidden_size;
        if out.len() != hs {
            return Err(format!(
                "dory2 embed_token: out len {} != hidden_size {hs}",
                out.len()
            ));
        }
        if (token_id as usize) >= self.cfg.vocab_size {
            return Err(format!(
                "dory2 embed_token: token_id {token_id} >= vocab_size {}",
                self.cfg.vocab_size
            ));
        }
        self.weights
            .lookup_row_f32("token_embd.weight", token_id as usize, out)
    }

    pub fn lm_head_logits(
        &self,
        pool: &CpuPool,
        hidden: &[f32],
        out_logits: &mut [f32],
    ) -> Result<(), String> {
        let hs = self.cfg.hidden_size;
        if hidden.len() != hs {
            return Err(format!(
                "dory2 lm_head_logits: hidden len {} != hidden_size {hs}",
                hidden.len()
            ));
        }
        if out_logits.len() != self.cfg.vocab_size {
            return Err(format!(
                "dory2 lm_head_logits: out len {} != vocab_size {}",
                out_logits.len(),
                self.cfg.vocab_size
            ));
        }
        let mut rot_buf;
        let x_use = if self.output_had > 0 {
            rot_buf = hidden.to_vec();
            fwht_inplace(&mut rot_buf, self.output_had);
            rot_buf.as_slice()
        } else {
            hidden
        };
        let ng = hs / 32;
        let mut act_q = vec![0i8; hs];
        let mut act_sc = vec![0.0f32; ng];
        let mut act_sum = vec![0i32; ng];
        quantize_act_q8_g32(x_use, &mut act_q, &mut act_sc, &mut act_sum);
        let view = self.weights.matrix("output.weight")?;
        gemv_view_pool(pool, view, x_use, &act_q, &act_sc, &act_sum, out_logits);
        Ok(())
    }

    pub fn ensure_dsp_active(&self) -> Result<(), String> {
        self.backend.ensure_active()
    }

    pub fn yield_dsp(&self) {
        self.backend.yield_resources();
    }

    pub fn force_yield_dsp(&self) {
        self.backend.force_yield_resources();
    }

    pub fn is_dsp_dropped(&self) -> bool {
        self.backend.is_dropped()
    }
}

impl Drop for Dory2HexagonModel {
    fn drop(&mut self) {
        if let Some(lm) = self.lm_head.take() {
            self.backend.free_mapped(lm.ptr, lm.dsp_va, lm.size);
        }
        self.backend
            .free_mapped(self.seam.ptr, self.seam.dsp_va, self.seam.size);
        for s in self.slabs.drain(..) {
            self.backend.free_mapped(s.ptr, s.dsp_va, s.size);
        }
    }
}
