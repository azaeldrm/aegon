//! `aegon-pack`: Streaming Safetensors or GGUF -> `.aegon` v1 quantizer & packer.
//! Usage: aegon-pack [--profile <q4|q3_m|q3_s>] [--mse] <hf_model_dir | model.gguf> <output.aegon>

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use aegon_core::config::{Gemma4Config, ModelArch};
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::gguf_quant::dequantize_gguf_row;
use aegon_core::json::{JsonValue, parse_json};
use aegon_core::quant::{
    bf16_to_f32, f16_to_f32, q2_g32_scales_offset, q2_g32_total_bytes, q3_g32_hi1_offset,
    q3_g32_scales_offset, q3_g32_total_bytes, q4_g32_scales_offset, q4_g32_total_bytes,
    q4_row_stride_bytes, quantize_row_packed_q4_g32, quantize_row_q2_g32, quantize_row_q3_g32,
    quantize_row_q4_g32, quantize_row_q4_g32_mse,
};
use aegon_core::tokenizer::AegonTokenizer;
use aegon_core::weights::{TensorView, WeightSource};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackProfile {
    /// All trunk linear projections at Q4_G32 (default, 100% backward compatible).
    Q4,
    /// Zero-quality-loss mixed-precision: middle-layer (`1..num_layers-2`) MLP gate/up/down at Q3_G32,
    /// keeping Layer 0, final 2 layers, all Attention/DeltaNet, PLE, embed/lm_head at Q4_G32.
    Q3M,
    /// Speed-focused mixed-precision: middle-layer (`1..num_layers-2`) MLP + Attn/DeltaNet
    /// projections with `cols >= 512 && cols % 512 == 0` at Q3_G32, keeping Layer 0, final 2 layers,
    /// PLE, embed/lm_head at Q4_G32.
    Q3S,
}

impl PackProfile {
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "q4" => Ok(Self::Q4),
            "q3_m" => Ok(Self::Q3M),
            "q3_s" => Ok(Self::Q3S),
            other => Err(format!("unknown --profile '{other}' (expected q4, q3_m, or q3_s)")),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Q4 => "q4",
            Self::Q3M => "q3_m",
            Self::Q3S => "q3_s",
        }
    }

    #[inline]
    fn is_middle_layer(layer: usize, num_layers: usize) -> bool {
        layer >= 1 && layer + 2 < num_layers
    }

    #[inline]
    fn want_q3_mlp(self, layer: usize, num_layers: usize) -> bool {
        matches!(self, Self::Q3M | Self::Q3S) && Self::is_middle_layer(layer, num_layers)
    }

    #[inline]
    fn want_q3_attn(self, layer: usize, num_layers: usize) -> bool {
        matches!(self, Self::Q3S) && Self::is_middle_layer(layer, num_layers)
    }

    #[inline]
    fn eligible_q3_cols(cols: usize) -> bool {
        cols >= 512 && cols % 512 == 0
    }
}

#[derive(Default)]
struct PackStats {
    q3_tensors: usize,
    q3_bytes: u64,
    q4_soa_tensors: usize,
    q4_soa_bytes: u64,
    q4_row_tensors: usize,
    q4_row_bytes: u64,
    q2_tensors: usize,
    q2_bytes: u64,
    f32_tensors: usize,
    f32_bytes: u64,
}

impl PackStats {
    fn print(&self, profile: PackProfile, use_mse_q4: bool) {
        let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
        let q4_total_t = self.q4_soa_tensors + self.q4_row_tensors;
        let q4_total_b = self.q4_soa_bytes + self.q4_row_bytes;
        eprintln!(
            "Tensor breakdown (profile={}, mse_q4={}):",
            profile.as_str(),
            use_mse_q4
        );
        eprintln!(
            "  Q3_G32 (SoA):        {:>4} tensors, {:>8.2} MB ({} bytes)",
            self.q3_tensors,
            mb(self.q3_bytes),
            self.q3_bytes
        );
        eprintln!(
            "  Q4_G32 (SoA):        {:>4} tensors, {:>8.2} MB ({} bytes)",
            self.q4_soa_tensors,
            mb(self.q4_soa_bytes),
            self.q4_soa_bytes
        );
        eprintln!(
            "  Q4_G32 (row-packed): {:>4} tensors, {:>8.2} MB ({} bytes)",
            self.q4_row_tensors,
            mb(self.q4_row_bytes),
            self.q4_row_bytes
        );
        eprintln!(
            "  Q4_G32 (total):      {:>4} tensors, {:>8.2} MB ({} bytes)",
            q4_total_t,
            mb(q4_total_b),
            q4_total_b
        );
        if self.q2_tensors > 0 {
            eprintln!(
                "  Q2_G32 (MoE):        {:>4} tensors, {:>8.2} MB ({} bytes)",
                self.q2_tensors,
                mb(self.q2_bytes),
                self.q2_bytes
            );
        }
        eprintln!(
            "  F32:                 {:>4} tensors, {:>8.2} MB ({} bytes)",
            self.f32_tensors,
            mb(self.f32_bytes),
            self.f32_bytes
        );
    }
}

struct StTensorInfo {
    dtype: String,
    shape: Vec<u64>,
    data_start: u64,
    data_end: u64,
}

fn parse_safetensors_header(file: &mut File) -> Result<(u64, std::collections::HashMap<String, StTensorInfo>), String> {
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
    let hdr_len = u64::from_le_bytes(len_buf);
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    file.read_exact(&mut hdr_bytes).map_err(|e| e.to_string())?;
    let data_base = 8 + hdr_len;

    let root = parse_json(&hdr_bytes)?;
    let obj = root.as_obj().ok_or("safetensors header is not a JSON object")?;
    let mut map = std::collections::HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("missing dtype for {k}"))?
            .to_string();
        let shape: Vec<u64> = v
            .get("shape")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| format!("missing shape for {k}"))?
            .iter()
            .filter_map(JsonValue::as_u64)
            .collect();
        let offs = v
            .get("data_offsets")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| format!("missing data_offsets for {k}"))?;
        let s = offs[0].as_u64().ok_or("bad offset[0]")?;
        let e = offs[1].as_u64().ok_or("bad offset[1]")?;
        map.insert(
            k.clone(),
            StTensorInfo {
                dtype,
                shape,
                data_start: data_base + s,
                data_end: data_base + e,
            },
        );
    }
    Ok((data_base, map))
}

fn decode_raw_to_f32(raw: &[u8], dtype: &str, out: &mut [f32]) -> Result<(), String> {
    match dtype {
        "BF16" => {
            for (i, ch) in raw.chunks_exact(2).enumerate() {
                out[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        "F16" => {
            for (i, ch) in raw.chunks_exact(2).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        "F32" => {
            for (i, ch) in raw.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        other => return Err(format!("unsupported safetensors dtype {other}")),
    }
    Ok(())
}

fn elem_size(dtype: &str) -> usize {
    match dtype {
        "BF16" | "F16" => 2,
        "F32" => 4,
        _ => 2,
    }
}

fn read_tensor_f32(file: &mut File, info: &StTensorInfo) -> Result<Vec<f32>, String> {
    let n_bytes = (info.data_end - info.data_start) as usize;
    let mut raw = vec![0u8; n_bytes];
    file.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| e.to_string())?;
    file.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let n_elems: usize = info.shape.iter().map(|&x| x as usize).product();
    let mut out = vec![0.0f32; n_elems];
    decode_raw_to_f32(&raw, &info.dtype, &mut out)?;
    Ok(out)
}

fn pack_f32_tensor(
    st: &mut File,
    map: &std::collections::HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<(), String> {
    let info = map
        .get(src_name)
        .ok_or_else(|| format!("missing tensor {src_name}"))?;
    let vals = read_tensor_f32(st, info)?;
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    stats.f32_tensors += 1;
    stats.f32_bytes += bytes.len() as u64;
    writer.add_tensor(dst_name, DType::F32, &info.shape, &bytes)
}

fn pack_q4_soa_tensor(
    st: &mut File,
    map: &std::collections::HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    use_mse: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<(), String> {
    let info = map
        .get(src_name)
        .ok_or_else(|| format!("missing tensor {src_name}"))?;
    assert_eq!(info.shape.len(), 2, "expected 2D matrix for {src_name}");
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;
    assert_eq!(cols % 32, 0, "cols={cols} not multiple of 32 for {src_name}");

    let n_bytes = (info.data_end - info.data_start) as usize;
    let mut raw = vec![0u8; n_bytes];
    st.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| e.to_string())?;
    st.read_exact(&mut raw).map_err(|e| e.to_string())?;

    let scales_off = q4_g32_scales_offset(rows, cols);
    let total_bytes = q4_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total_bytes];
    let n_groups = cols / 32;
    let row_raw_bytes = cols * elem_size(&info.dtype);

    // Parallelize quantization across CPU cores
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));
    let (qs_all, sc_all_padded) = out.split_at_mut(scales_off);
    let sc_all = &mut sc_all_padded[..rows * n_groups * 2];

    let rows_per_thr = (rows + n_threads - 1) / n_threads;
    let dtype = info.dtype.as_str();

    std::thread::scope(|s| {
        let mut qs_rem = qs_all;
        let mut sc_rem = sc_all;
        let mut row_start = 0usize;
        while row_start < rows {
            let take = rows_per_thr.min(rows - row_start);
            let (qs_chunk, qs_next) = qs_rem.split_at_mut(take * (cols / 2));
            let (sc_chunk, sc_next) = sc_rem.split_at_mut(take * n_groups * 2);
            let raw_chunk = &raw[row_start * row_raw_bytes..(row_start + take) * row_raw_bytes];
            qs_rem = qs_next;
            sc_rem = sc_next;
            row_start += take;

            s.spawn(move || {
                let mut f32_row = vec![0.0f32; cols];
                let mut sc_tmp = vec![0u16; n_groups];
                for r in 0..take {
                    let rr = &raw_chunk[r * row_raw_bytes..(r + 1) * row_raw_bytes];
                    decode_raw_to_f32(rr, dtype, &mut f32_row).unwrap();
                    let qr = &mut qs_chunk[r * (cols / 2)..(r + 1) * (cols / 2)];
                    if use_mse {
                        quantize_row_q4_g32_mse(&f32_row, qr, &mut sc_tmp);
                    } else {
                        quantize_row_q4_g32(&f32_row, qr, &mut sc_tmp);
                    }
                    let sr = &mut sc_chunk[r * n_groups * 2..(r + 1) * n_groups * 2];
                    for (g, &h) in sc_tmp.iter().enumerate() {
                        let b = h.to_le_bytes();
                        sr[g * 2] = b[0];
                        sr[g * 2 + 1] = b[1];
                    }
                }
            });
        }
    });

    stats.q4_soa_tensors += 1;
    stats.q4_soa_bytes += out.len() as u64;
    writer.add_tensor(dst_name, DType::Q4G32, &info.shape, &out)
}

fn pack_q3_soa_tensor(
    st: &mut File,
    map: &std::collections::HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<(), String> {
    let info = map
        .get(src_name)
        .ok_or_else(|| format!("missing tensor {src_name}"))?;
    assert_eq!(info.shape.len(), 2, "expected 2D matrix for {src_name}");
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;
    assert_eq!(cols % 32, 0, "cols={cols} not multiple of 32 for {src_name}");

    let n_bytes = (info.data_end - info.data_start) as usize;
    let mut raw = vec![0u8; n_bytes];
    st.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| e.to_string())?;
    st.read_exact(&mut raw).map_err(|e| e.to_string())?;

    let hi1_off = q3_g32_hi1_offset(rows, cols);
    let sc_off = q3_g32_scales_offset(rows, cols);
    let total_bytes = q3_g32_total_bytes(rows, cols);
    let mut out = vec![0u8; total_bytes];
    let n_groups = cols / 32;
    let lo2_stride = cols / 4;
    let hi1_stride = cols / 8;
    let sc_stride = n_groups * 2;
    let row_raw_bytes = cols * elem_size(&info.dtype);

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));
    let (lo2_part, rest1) = out.split_at_mut(hi1_off);
    let (hi1_part, rest2) = rest1.split_at_mut(sc_off - hi1_off);
    let lo2_all = &mut lo2_part[..rows * lo2_stride];
    let hi1_all = &mut hi1_part[..rows * hi1_stride];
    let sc_all = &mut rest2[..rows * sc_stride];

    let rows_per_thr = (rows + n_threads - 1) / n_threads;
    let dtype = info.dtype.as_str();

    std::thread::scope(|s| {
        let mut lo2_rem = lo2_all;
        let mut hi1_rem = hi1_all;
        let mut sc_rem = sc_all;
        let mut row_start = 0usize;
        while row_start < rows {
            let take = rows_per_thr.min(rows - row_start);
            let (lo2_c, lo2_n) = lo2_rem.split_at_mut(take * lo2_stride);
            let (hi1_c, hi1_n) = hi1_rem.split_at_mut(take * hi1_stride);
            let (sc_c, sc_n) = sc_rem.split_at_mut(take * sc_stride);
            let raw_chunk = &raw[row_start * row_raw_bytes..(row_start + take) * row_raw_bytes];
            lo2_rem = lo2_n;
            hi1_rem = hi1_n;
            sc_rem = sc_n;
            row_start += take;

            s.spawn(move || {
                let mut f32_row = vec![0.0f32; cols];
                let mut sc_tmp = vec![0u16; n_groups];
                for r in 0..take {
                    let rr = &raw_chunk[r * row_raw_bytes..(r + 1) * row_raw_bytes];
                    decode_raw_to_f32(rr, dtype, &mut f32_row).unwrap();
                    quantize_row_q3_g32(
                        &f32_row,
                        &mut lo2_c[r * lo2_stride..(r + 1) * lo2_stride],
                        &mut hi1_c[r * hi1_stride..(r + 1) * hi1_stride],
                        &mut sc_tmp,
                    );
                    let sr = &mut sc_c[r * sc_stride..(r + 1) * sc_stride];
                    for (g, &h) in sc_tmp.iter().enumerate() {
                        let b = h.to_le_bytes();
                        sr[g * 2] = b[0];
                        sr[g * 2 + 1] = b[1];
                    }
                }
            });
        }
    });

    stats.q3_tensors += 1;
    stats.q3_bytes += out.len() as u64;
    writer.add_tensor(dst_name, DType::Q3G32, &info.shape, &out)
}

fn pack_st_matrix(
    st: &mut File,
    map: &std::collections::HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    want_q3: bool,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<(), String> {
    let info = map
        .get(src_name)
        .ok_or_else(|| format!("missing tensor {src_name}"))?;
    let cols = *info.shape.get(1).ok_or_else(|| format!("expected 2D matrix for {src_name}"))? as usize;
    if want_q3 && PackProfile::eligible_q3_cols(cols) {
        pack_q3_soa_tensor(st, map, src_name, dst_name, writer, stats)
    } else {
        pack_q4_soa_tensor(st, map, src_name, dst_name, use_mse_q4, writer, stats)
    }
}

/// Stream-quantize giant embedding tables (`embed_tokens`, `embed_tokens_per_layer`) in row-packed Q4_G32
/// so each row is contiguous for O(1) lookup and peak RAM stays tiny.
fn pack_q4_rowpacked_streaming(
    st: &mut File,
    map: &std::collections::HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<(), String> {
    let info = map
        .get(src_name)
        .ok_or_else(|| format!("missing tensor {src_name}"))?;
    let rows = info.shape[0] as usize;
    let cols = info.shape[1] as usize;
    let esz = elem_size(&info.dtype);
    let row_in_bytes = cols * esz;
    let row_out_bytes = q4_row_stride_bytes(cols);
    let chunk_rows = (64 * 1024 * 1024 / row_in_bytes).clamp(64, 4096);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let tidx = writer.begin_streaming_tensor(dst_name, DType::Q4G32, &info.shape)?;
    st.seek(SeekFrom::Start(info.data_start))
        .map_err(|e| e.to_string())?;

    let mut raw_buf = vec![0u8; chunk_rows * row_in_bytes];
    let mut out_buf = vec![0u8; chunk_rows * row_out_bytes];
    let dtype = info.dtype.as_str();

    let mut done = 0usize;
    while done < rows {
        let take = chunk_rows.min(rows - done);
        let raw_slice = &mut raw_buf[..take * row_in_bytes];
        st.read_exact(raw_slice).map_err(|e| e.to_string())?;
        let out_slice = &mut out_buf[..take * row_out_bytes];

        let per_thr = (take + n_threads - 1) / n_threads;
        std::thread::scope(|s| {
            let mut out_rem = out_slice;
            let mut r0 = 0usize;
            while r0 < take {
                let cnt = per_thr.min(take - r0);
                let (o_ch, o_next) = out_rem.split_at_mut(cnt * row_out_bytes);
                let r_ch = &raw_slice[r0 * row_in_bytes..(r0 + cnt) * row_in_bytes];
                out_rem = o_next;
                r0 += cnt;
                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    for r in 0..cnt {
                        decode_raw_to_f32(
                            &r_ch[r * row_in_bytes..(r + 1) * row_in_bytes],
                            dtype,
                            &mut f32_row,
                        )
                        .unwrap();
                        quantize_row_packed_q4_g32(
                            &f32_row,
                            &mut o_ch[r * row_out_bytes..(r + 1) * row_out_bytes],
                        );
                    }
                });
            }
        });

        writer.write_tensor_chunk(tidx, &out_buf[..take * row_out_bytes])?;
        done += take;
        if done % (chunk_rows * 16) == 0 || done == rows {
            eprintln!("  [{dst_name}] {done}/{rows} rows quantized");
        }
    }
    stats.q4_row_tensors += 1;
    stats.q4_row_bytes += (rows as u64) * (row_out_bytes as u64);
    Ok(())
}

fn pack_gguf_f32(
    w: &WeightSource,
    name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<(), String> {
    let vals = w.read_f32_vec(name)?;
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    stats.f32_tensors += 1;
    stats.f32_bytes += bytes.len() as u64;
    writer.add_tensor(name, DType::F32, &[vals.len() as u64], &bytes)
}

fn pack_gguf_q4_soa(
    w: &WeightSource,
    name: &str,
    use_mse: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<(), String> {
    let (rows, cols) = w.matrix_shape(name)?;
    let total = w.q4_soa_size_bytes(name)?;
    let mut out = vec![0u8; total];
    if use_mse {
        w.write_matrix_as_q4_soa_mse(name, &mut out)?;
    } else {
        w.write_matrix_as_q4_soa(name, &mut out)?;
    }
    stats.q4_soa_tensors += 1;
    stats.q4_soa_bytes += out.len() as u64;
    writer.add_tensor(name, DType::Q4G32, &[rows as u64, cols as u64], &out)
}

fn pack_gguf_q3_soa(
    w: &WeightSource,
    name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<(), String> {
    let (rows, cols) = w.matrix_shape(name)?;
    let total = w.q3_soa_size_bytes(name)?;
    let mut out = vec![0u8; total];
    w.write_matrix_as_q3_soa(name, &mut out)?;
    stats.q3_tensors += 1;
    stats.q3_bytes += out.len() as u64;
    writer.add_tensor(name, DType::Q3G32, &[rows as u64, cols as u64], &out)
}

fn pack_gguf_matrix(
    w: &WeightSource,
    name: &str,
    want_q3: bool,
    use_mse_q4: bool,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<(), String> {
    let (_, cols) = w.matrix_shape(name)?;
    if want_q3 && PackProfile::eligible_q3_cols(cols) {
        pack_gguf_q3_soa(w, name, writer, stats)
    } else {
        pack_gguf_q4_soa(w, name, use_mse_q4, writer, stats)
    }
}

fn pack_gguf_q4_rowpacked_streaming(
    w: &WeightSource,
    name: &str,
    writer: &mut AegonWriter,
    stats: &mut PackStats,
) -> Result<(), String> {
    let view = w.matrix(name)?;
    let (ggml_type, raw_bytes, rows, cols) = match view {
        TensorView::Gguf { ggml_type, bytes, rows, cols } => (ggml_type, bytes, rows, cols),
        _ => return Err(format!("expected GGUF matrix for {name}")),
    };
    let row_in_bytes = ggml_type.row_bytes(cols)?;
    let row_out_bytes = q4_row_stride_bytes(cols);
    let chunk_rows = (32 * 1024 * 1024 / row_out_bytes).clamp(64, 131072);
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    let tidx = writer.begin_streaming_tensor(name, DType::Q4G32, &[rows as u64, cols as u64])?;
    let mut out_buf = vec![0u8; chunk_rows * row_out_bytes];
    let mut done = 0usize;
    while done < rows {
        let take = chunk_rows.min(rows - done);
        let out_slice = &mut out_buf[..take * row_out_bytes];
        let in_slice = &raw_bytes[done * row_in_bytes..(done + take) * row_in_bytes];
        let per_thr = (take + n_threads - 1) / n_threads;
        std::thread::scope(|s| {
            let mut out_rem = out_slice;
            let mut r0 = 0usize;
            while r0 < take {
                let cnt = per_thr.min(take - r0);
                let (o_ch, o_next) = out_rem.split_at_mut(cnt * row_out_bytes);
                let r_ch = &in_slice[r0 * row_in_bytes..(r0 + cnt) * row_in_bytes];
                out_rem = o_next;
                r0 += cnt;
                s.spawn(move || {
                    let mut f32_row = vec![0.0f32; cols];
                    for r in 0..cnt {
                        dequantize_gguf_row(
                            ggml_type,
                            &r_ch[r * row_in_bytes..(r + 1) * row_in_bytes],
                            &mut f32_row,
                        )
                        .unwrap();
                        quantize_row_packed_q4_g32(
                            &f32_row,
                            &mut o_ch[r * row_out_bytes..(r + 1) * row_out_bytes],
                        );
                    }
                });
            }
        });
        writer.write_tensor_chunk(tidx, &out_buf[..take * row_out_bytes])?;
        done += take;
    }
    stats.q4_row_tensors += 1;
    stats.q4_row_bytes += (rows as u64) * (row_out_bytes as u64);
    eprintln!("  [{name}] {rows}x{cols} row-packed Q4_G32 done");
    Ok(())
}

fn pack_from_gguf(
    gguf_path: &Path,
    out_path: &Path,
    profile: PackProfile,
    use_mse_q4: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let w = WeightSource::open(gguf_path)?;
    let arch = w.arch();
    let tok = w.load_tokenizer()?;
    let tok_bin = tok.to_bytes();
    let mut stats = PackStats::default();
    eprintln!(
        "Opened GGUF {:?} (arch={:?}, profile={}, mse_q4={}, tokenizer={:.2} MB)",
        gguf_path.file_name().unwrap_or_default(),
        arch,
        profile.as_str(),
        use_mse_q4,
        tok_bin.len() as f64 / (1024.0 * 1024.0)
    );

    match arch {
        ModelArch::Gemma4 => {
            let cfg = w.load_gemma4_config()?;
            let cfg_bytes = cfg.to_json_bytes();
            let mut writer = AegonWriter::create(out_path, ArchId::Gemma4Text, &cfg_bytes, &tok_bin)?;
            pack_gguf_q4_rowpacked_streaming(&w, "embed", &mut writer, &mut stats)?;
            if cfg.hidden_size_per_layer_input > 0 {
                pack_gguf_q4_rowpacked_streaming(&w, "ple", &mut writer, &mut stats)?;
                pack_gguf_q4_soa(&w, "ple_model_proj", use_mse_q4, &mut writer, &mut stats)?;
                pack_gguf_f32(&w, "ple_proj_norm", &mut writer, &mut stats)?;
            }
            pack_gguf_f32(&w, "final_norm", &mut writer, &mut stats)?;
            for l in 0..cfg.num_hidden_layers {
                let p = format!("l{l}");
                let q3_attn = profile.want_q3_attn(l, cfg.num_hidden_layers);
                let q3_mlp = profile.want_q3_mlp(l, cfg.num_hidden_layers);
                pack_gguf_f32(&w, &format!("{p}.in_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.post_attn_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.pre_ffn_norm"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.post_ffn_norm"), &mut writer, &mut stats)?;
                if w.has_tensor(&format!("{p}.scalar")) {
                    pack_gguf_f32(&w, &format!("{p}.scalar"), &mut writer, &mut stats)?;
                }
                pack_gguf_f32(&w, &format!("{p}.q_norm"), &mut writer, &mut stats)?;
                pack_gguf_matrix(&w, &format!("{p}.q"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                pack_gguf_matrix(&w, &format!("{p}.o"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                if !cfg.is_kv_shared(l) {
                    pack_gguf_f32(&w, &format!("{p}.k_norm"), &mut writer, &mut stats)?;
                    pack_gguf_matrix(&w, &format!("{p}.k"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    if w.has_tensor(&format!("{p}.v")) {
                        pack_gguf_matrix(&w, &format!("{p}.v"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    }
                }
                pack_gguf_matrix(&w, &format!("{p}.gate"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
                pack_gguf_matrix(&w, &format!("{p}.up"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
                pack_gguf_matrix(&w, &format!("{p}.down"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
                if cfg.hidden_size_per_layer_input > 0 {
                    pack_gguf_q4_soa(&w, &format!("{p}.ple_gate"), use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_q4_soa(&w, &format!("{p}.ple_proj"), use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.post_ple_norm"), &mut writer, &mut stats)?;
                }
                if (l + 1) % 6 == 0 || l + 1 == cfg.num_hidden_layers {
                    eprintln!("  Packed layer {}/{} ({:.1}s)", l + 1, cfg.num_hidden_layers, t0.elapsed().as_secs_f64());
                }
            }
            writer.finish()?;
        }
        ModelArch::Qwen35 => {
            let cfg = w.load_qwen35_config()?;
            let cfg_bytes = cfg.to_json_bytes();
            let mut writer = AegonWriter::create(out_path, ArchId::QwenDense, &cfg_bytes, &tok_bin)?;
            pack_gguf_q4_rowpacked_streaming(&w, "token_embd.weight", &mut writer, &mut stats)?;
            if !cfg.tie_word_embeddings {
                pack_gguf_q4_soa(&w, "output.weight", use_mse_q4, &mut writer, &mut stats)?;
            }
            pack_gguf_f32(&w, "output_norm.weight", &mut writer, &mut stats)?;
            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                let q3_attn = profile.want_q3_attn(l, cfg.num_hidden_layers);
                let q3_mlp = profile.want_q3_mlp(l, cfg.num_hidden_layers);
                pack_gguf_f32(&w, &format!("{p}.attn_norm.weight"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.post_attention_norm.weight"), &mut writer, &mut stats)?;
                if cfg.is_full_attention(l) {
                    pack_gguf_matrix(&w, &format!("{p}.attn_q.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_matrix(&w, &format!("{p}.attn_k.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_matrix(&w, &format!("{p}.attn_v.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_matrix(&w, &format!("{p}.attn_output.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.attn_q_norm.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.attn_k_norm.weight"), &mut writer, &mut stats)?;
                } else {
                    pack_gguf_matrix(&w, &format!("{p}.attn_qkv.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_matrix(&w, &format!("{p}.attn_gate.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_matrix(&w, &format!("{p}.ssm_out.weight"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_alpha.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_beta.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_conv1d.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_a"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_dt.bias"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_norm.weight"), &mut writer, &mut stats)?;
                }
                pack_gguf_matrix(&w, &format!("{p}.ffn_gate.weight"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
                pack_gguf_matrix(&w, &format!("{p}.ffn_up.weight"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
                pack_gguf_matrix(&w, &format!("{p}.ffn_down.weight"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
                if (l + 1) % 6 == 0 || l + 1 == cfg.num_hidden_layers {
                    eprintln!("  Packed layer {}/{} ({:.1}s)", l + 1, cfg.num_hidden_layers, t0.elapsed().as_secs_f64());
                }
            }
            writer.finish()?;
        }
        ModelArch::Qwen4Moe => {
            let cfg = w.load_qwen4_moe_config()?;
            let cfg_bytes = cfg.to_json_bytes();
            let mut writer = AegonWriter::create(out_path, ArchId::QwenMoE, &cfg_bytes, &tok_bin)?;
            pack_gguf_q4_rowpacked_streaming(&w, "token_embd.weight", &mut writer, &mut stats)?;
            if !cfg.tie_word_embeddings {
                pack_gguf_q4_soa(&w, "output.weight", use_mse_q4, &mut writer, &mut stats)?;
            }
            pack_gguf_f32(&w, "output_hc_norm.weight", &mut writer, &mut stats)?;
            pack_gguf_q4_soa(&w, "output_hc_down.weight", use_mse_q4, &mut writer, &mut stats)?;
            pack_gguf_q4_soa(&w, "output_hc_up.weight", use_mse_q4, &mut writer, &mut stats)?;
            if !cfg.ple_layers.is_empty() {
                pack_gguf_q4_rowpacked_streaming(&w, "per_layer_token_embd.weight", &mut writer, &mut stats)?;
            }
            let hs = cfg.hidden_size;
            let moe_inter = cfg.moe_intermediate_size;
            let g_bytes = q2_g32_total_bytes(moe_inter, hs);
            let u_bytes = q2_g32_total_bytes(moe_inter, hs);
            let d_bytes = q2_g32_total_bytes(hs, moe_inter);
            let g_sc_off = q2_g32_scales_offset(moe_inter, hs);
            let d_sc_off = q2_g32_scales_offset(hs, moe_inter);
            let exp_stride = g_bytes + u_bytes + d_bytes;
            let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
            let pack_mat_q2g32 = |view: TensorView<'_>, sc_off: usize, dst: &mut [u8]| -> Result<(), String> {
                let (ggml_type, bytes, rows, cols) = match view {
                    TensorView::Gguf { ggml_type, bytes, rows, cols } => (ggml_type, bytes, rows, cols),
                    _ => return Err("expected GGUF expert matrix".into()),
                };
                let row_in = ggml_type.row_bytes(cols)?;
                let n_groups = cols / 32;
                let (qs_all, sc_rest) = dst.split_at_mut(sc_off);
                let mut f32_row = vec![0.0f32; cols];
                let mut sc_tmp = vec![0u16; n_groups];
                for r in 0..rows {
                    dequantize_gguf_row(ggml_type, &bytes[r * row_in..(r + 1) * row_in], &mut f32_row)?;
                    quantize_row_q2_g32(&f32_row, &mut qs_all[r * (cols / 4)..(r + 1) * (cols / 4)], &mut sc_tmp);
                    let sd = &mut sc_rest[r * n_groups * 2..(r + 1) * n_groups * 2];
                    for (g, &h) in sc_tmp.iter().enumerate() {
                        sd[g * 2..g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                Ok(())
            };
            let mut chunk_buf = vec![0u8; 8 * exp_stride];

            for l in 0..cfg.num_hidden_layers {
                let p = format!("blk.{l}");
                pack_gguf_f32(&w, &format!("{p}.hc_attn_norm.weight"), &mut writer, &mut stats)?;
                pack_gguf_q4_soa(&w, &format!("{p}.hc_attn_down_inject.weight"), use_mse_q4, &mut writer, &mut stats)?;
                pack_gguf_q4_soa(&w, &format!("{p}.hc_attn_up.weight"), use_mse_q4, &mut writer, &mut stats)?;
                if cfg.is_recurrent(l) {
                    pack_gguf_q4_soa(&w, &format!("{p}.attn_qkv_gate.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_beta_alpha.weight"), &mut writer, &mut stats)?;
                    pack_gguf_q4_soa(&w, &format!("{p}.ssm_out.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_conv1d.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_a"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_dt.bias"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ssm_norm.weight"), &mut writer, &mut stats)?;
                } else {
                    pack_gguf_q4_soa(&w, &format!("{p}.attn_q.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_q4_soa(&w, &format!("{p}.attn_k.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_q4_soa(&w, &format!("{p}.attn_v.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_q4_soa(&w, &format!("{p}.attn_output.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.attn_q_norm.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.attn_k_norm.weight"), &mut writer, &mut stats)?;
                }
                pack_gguf_f32(&w, &format!("{p}.hc_ffn_norm.weight"), &mut writer, &mut stats)?;
                pack_gguf_q4_soa(&w, &format!("{p}.hc_ffn_down_inject.weight"), use_mse_q4, &mut writer, &mut stats)?;
                pack_gguf_q4_soa(&w, &format!("{p}.hc_ffn_up.weight"), use_mse_q4, &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.ffn_gate_inp.weight"), &mut writer, &mut stats)?;
                pack_gguf_f32(&w, &format!("{p}.ffn_gate_inp_shexp.weight"), &mut writer, &mut stats)?;
                pack_gguf_q4_soa(&w, &format!("{p}.ffn_gate_shexp.weight"), use_mse_q4, &mut writer, &mut stats)?;
                pack_gguf_q4_soa(&w, &format!("{p}.ffn_up_shexp.weight"), use_mse_q4, &mut writer, &mut stats)?;
                pack_gguf_q4_soa(&w, &format!("{p}.ffn_down_shexp.weight"), use_mse_q4, &mut writer, &mut stats)?;
                if cfg.has_ple(l) {
                    pack_gguf_q4_soa(&w, &format!("{p}.ple_key.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_q4_soa(&w, &format!("{p}.ple_value.weight"), use_mse_q4, &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ple_norm_key.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ple_norm_query.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ple_norm_conv.weight"), &mut writer, &mut stats)?;
                    pack_gguf_f32(&w, &format!("{p}.ple_conv1d.weight"), &mut writer, &mut stats)?;
                }

                // Stream-pack all 256 MoE experts contiguously (gate+up+down) into Q2_G32 (2.5 bpw)!
                let tidx = writer.begin_streaming_tensor(
                    &format!("{p}.exps_q2g32"),
                    DType::Q2G32,
                    &[cfg.num_experts as u64, exp_stride as u64],
                )?;
                let g_name = format!("{p}.ffn_gate_exps.weight");
                let u_name = format!("{p}.ffn_up_exps.weight");
                let d_name = format!("{p}.ffn_down_exps.weight");
                let mut e0 = 0usize;
                while e0 < cfg.num_experts {
                    let take = 8.min(cfg.num_experts - e0);
                    let slice = &mut chunk_buf[..take * exp_stride];
                    slice.fill(0);
                    let w_ref = &w;
                    let g_ref = g_name.as_str();
                    let u_ref = u_name.as_str();
                    let d_ref = d_name.as_str();
                    let _ = n_threads;
                    std::thread::scope(|s| {
                        let mut rem = slice;
                        for k in 0..take {
                            let (esl, next) = rem.split_at_mut(exp_stride);
                            rem = next;
                            let eid = e0 + k;
                            s.spawn(move || {
                                let (g_sl, rest) = esl.split_at_mut(g_bytes);
                                let (u_sl, d_sl) = rest.split_at_mut(u_bytes);
                                pack_mat_q2g32(w_ref.expert_matrix(g_ref, eid).unwrap(), g_sc_off, g_sl).unwrap();
                                pack_mat_q2g32(w_ref.expert_matrix(u_ref, eid).unwrap(), g_sc_off, u_sl).unwrap();
                                pack_mat_q2g32(w_ref.expert_matrix(d_ref, eid).unwrap(), d_sc_off, d_sl).unwrap();
                            });
                        }
                    });
                    writer.write_tensor_chunk(tidx, &chunk_buf[..take * exp_stride])?;
                    e0 += take;
                }
                stats.q2_tensors += 1;
                stats.q2_bytes += (cfg.num_experts as u64) * (exp_stride as u64);
                if (l + 1) % 4 == 0 || l + 1 == cfg.num_hidden_layers {
                    eprintln!("  Packed Qwen4 MoE layer {}/{} ({:.1}s)", l + 1, cfg.num_hidden_layers, t0.elapsed().as_secs_f64());
                }
            }
            writer.finish()?;
        }
    }

    stats.print(profile, use_mse_q4);
    let sz = std::fs::metadata(out_path)?.len();
    eprintln!(
        "DONE: packed {} -> {} ({:.2} GB) in {:.1}s",
        gguf_path.display(),
        out_path.display(),
        sz as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn parse_cli() -> Result<(PathBuf, PathBuf, PackProfile, bool), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut profile = PackProfile::Q4;
    let mut explicit_mse = false;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--profile" {
            i += 1;
            if i >= args.len() {
                return Err("--profile requires a value (q4 | q3_m | q3_s)".into());
            }
            profile = PackProfile::from_str(&args[i])?;
        } else if let Some(val) = a.strip_prefix("--profile=") {
            profile = PackProfile::from_str(val)?;
        } else if a == "--mse" {
            explicit_mse = true;
        } else if a == "-h" || a == "--help" {
            return Err("Usage: aegon-pack [--profile <q4|q3_m|q3_s>] [--mse] <hf_model_dir | model.gguf> <output.aegon>".into());
        } else if a.starts_with('-') {
            return Err(format!("unknown option '{a}'"));
        } else {
            positional.push(args[i].clone());
        }
        i += 1;
    }
    if positional.len() != 2 {
        return Err("Usage: aegon-pack [--profile <q4|q3_m|q3_s>] [--mse] <hf_model_dir | model.gguf> <output.aegon>".into());
    }
    // Enable MSE-optimal clipping on Q4_G32 tensors whenever --mse or a q3_* profile is selected.
    let use_mse_q4 = explicit_mse || profile != PackProfile::Q4;
    Ok((
        PathBuf::from(&positional[0]),
        PathBuf::from(&positional[1]),
        profile,
        use_mse_q4,
    ))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (src_path, out_path, profile, use_mse_q4) = match parse_cli() {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    };
    if src_path.is_file() {
        return pack_from_gguf(&src_path, &out_path, profile, use_mse_q4);
    }
    let model_dir = &src_path;
    let t0 = Instant::now();
    let mut stats = PackStats::default();

    let cfg_bytes = std::fs::read(model_dir.join("config.json"))?;
    let cfg = Gemma4Config::from_json_bytes(&cfg_bytes)?;
    eprintln!(
        "Loaded Gemma4 config (profile={}, mse_q4={}): layers={} hidden={} inter={} heads={}/{} head_dim={}/{} kv_shared={} ple_dim={}",
        profile.as_str(),
        use_mse_q4,
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.global_head_dim,
        cfg.num_kv_shared_layers,
        cfg.hidden_size_per_layer_input
    );

    eprintln!("Compiling tokenizer.json -> AEGTOK1 binary...");
    let tok_json = std::fs::read(model_dir.join("tokenizer.json"))?;
    let tok_bin = AegonTokenizer::compile_hf_json(&tok_json)?;
    eprintln!("  Compiled tokenizer: {:.2} MB", tok_bin.len() as f64 / (1024.0 * 1024.0));

    let mut st = File::open(model_dir.join("model.safetensors"))?;
    let (_, map) = parse_safetensors_header(&mut st)?;
    eprintln!("Parsed safetensors header: {} tensors", map.len());

    let mut writer = AegonWriter::create(&out_path, ArchId::Gemma4Text, &cfg_bytes, &tok_bin)?;

    // Global embeddings & norms
    eprintln!("Packing embed_tokens (row-packed Q4_G32)...");
    pack_q4_rowpacked_streaming(
        &mut st,
        &map,
        "model.language_model.embed_tokens.weight",
        "embed",
        &mut writer,
        &mut stats,
    )?;

    if cfg.hidden_size_per_layer_input > 0 {
        eprintln!("Packing embed_tokens_per_layer (row-packed Q4_G32, mmap'd at runtime)...");
        pack_q4_rowpacked_streaming(
            &mut st,
            &map,
            "model.language_model.embed_tokens_per_layer.weight",
            "ple",
            &mut writer,
            &mut stats,
        )?;
        pack_q4_soa_tensor(
            &mut st,
            &map,
            "model.language_model.per_layer_model_projection.weight",
            "ple_model_proj",
            use_mse_q4,
            &mut writer,
            &mut stats,
        )?;
        pack_f32_tensor(
            &mut st,
            &map,
            "model.language_model.per_layer_projection_norm.weight",
            "ple_proj_norm",
            &mut writer,
            &mut stats,
        )?;
    }

    pack_f32_tensor(
        &mut st,
        &map,
        "model.language_model.norm.weight",
        "final_norm",
        &mut writer,
        &mut stats,
    )?;

    // Transformer layers
    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.language_model.layers.{l}");
        let dst = format!("l{l}");
        let q3_attn = profile.want_q3_attn(l, cfg.num_hidden_layers);
        let q3_mlp = profile.want_q3_mlp(l, cfg.num_hidden_layers);

        pack_f32_tensor(&mut st, &map, &format!("{pfx}.input_layernorm.weight"), &format!("{dst}.in_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_attention_layernorm.weight"), &format!("{dst}.post_attn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.pre_feedforward_layernorm.weight"), &format!("{dst}.pre_ffn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_feedforward_layernorm.weight"), &format!("{dst}.post_ffn_norm"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.layer_scalar"), &format!("{dst}.scalar"), &mut writer, &mut stats)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.self_attn.q_norm.weight"), &format!("{dst}.q_norm"), &mut writer, &mut stats)?;

        pack_st_matrix(&mut st, &map, &format!("{pfx}.self_attn.q_proj.weight"), &format!("{dst}.q"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
        pack_st_matrix(&mut st, &map, &format!("{pfx}.self_attn.o_proj.weight"), &format!("{dst}.o"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;

        if !cfg.is_kv_shared(l) {
            pack_f32_tensor(&mut st, &map, &format!("{pfx}.self_attn.k_norm.weight"), &format!("{dst}.k_norm"), &mut writer, &mut stats)?;
            pack_st_matrix(&mut st, &map, &format!("{pfx}.self_attn.k_proj.weight"), &format!("{dst}.k"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
            pack_st_matrix(&mut st, &map, &format!("{pfx}.self_attn.v_proj.weight"), &format!("{dst}.v"), q3_attn, use_mse_q4, &mut writer, &mut stats)?;
        }

        pack_st_matrix(&mut st, &map, &format!("{pfx}.mlp.gate_proj.weight"), &format!("{dst}.gate"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
        pack_st_matrix(&mut st, &map, &format!("{pfx}.mlp.up_proj.weight"), &format!("{dst}.up"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;
        pack_st_matrix(&mut st, &map, &format!("{pfx}.mlp.down_proj.weight"), &format!("{dst}.down"), q3_mlp, use_mse_q4, &mut writer, &mut stats)?;

        if cfg.hidden_size_per_layer_input > 0 {
            pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.per_layer_input_gate.weight"), &format!("{dst}.ple_gate"), use_mse_q4, &mut writer, &mut stats)?;
            pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.per_layer_projection.weight"), &format!("{dst}.ple_proj"), use_mse_q4, &mut writer, &mut stats)?;
            pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_per_layer_input_norm.weight"), &format!("{dst}.post_ple_norm"), &mut writer, &mut stats)?;
        }

        if (l + 1) % 6 == 0 || l + 1 == cfg.num_hidden_layers {
            eprintln!("  Packed layer {}/{} ({:.1}s)", l + 1, cfg.num_hidden_layers, t0.elapsed().as_secs_f64());
        }
    }

    writer.finish()?;
    stats.print(profile, use_mse_q4);
    let sz = std::fs::metadata(&out_path)?.len();
    eprintln!(
        "DONE: wrote {} ({:.2} GB) in {:.1}s",
        out_path.display(),
        sz as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_profile_layer_and_col_policy() {
        let n_layers = 42usize;
        // q4: never Q3
        for l in 0..n_layers {
            assert!(!PackProfile::Q4.want_q3_mlp(l, n_layers));
            assert!(!PackProfile::Q4.want_q3_attn(l, n_layers));
        }
        // q3_m: middle layers 1..40 MLP only, never attn
        for l in 0..n_layers {
            let expected_mid = l >= 1 && l < n_layers - 2;
            assert_eq!(PackProfile::Q3M.want_q3_mlp(l, n_layers), expected_mid);
            assert!(!PackProfile::Q3M.want_q3_attn(l, n_layers));
        }
        // q3_s: middle layers 1..40 both MLP and attn
        for l in 0..n_layers {
            let expected_mid = l >= 1 && l < n_layers - 2;
            assert_eq!(PackProfile::Q3S.want_q3_mlp(l, n_layers), expected_mid);
            assert_eq!(PackProfile::Q3S.want_q3_attn(l, n_layers), expected_mid);
        }
        // Layer 0 and final 2 layers always Q4
        assert!(!PackProfile::Q3S.want_q3_mlp(0, 42));
        assert!(!PackProfile::Q3S.want_q3_mlp(40, 42));
        assert!(!PackProfile::Q3S.want_q3_mlp(41, 42));
        assert!(PackProfile::Q3S.want_q3_mlp(1, 42));
        assert!(PackProfile::Q3S.want_q3_mlp(39, 42));

        // Column alignment eligibility (keeps ple_proj cols=256 in Q4_G32)
        assert!(!PackProfile::eligible_q3_cols(256));
        assert!(!PackProfile::eligible_q3_cols(384));
        assert!(PackProfile::eligible_q3_cols(512));
        assert!(PackProfile::eligible_q3_cols(1536));
        assert!(PackProfile::eligible_q3_cols(2560));
        assert!(PackProfile::eligible_q3_cols(10240));
    }
}
