//! `aegon-pack`: Streaming Safetensors -> `.aegon` v1 quantizer & packer.
//! Usage: aegon-pack <model_dir> <output.aegon>

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use aegon_core::config::Gemma4Config;
use aegon_core::format::{AegonWriter, ArchId, DType};
use aegon_core::json::{JsonValue, parse_json};
use aegon_core::quant::{
    bf16_to_f32, f16_to_f32, q4_g32_scales_offset, q4_g32_total_bytes, q4_row_stride_bytes,
    quantize_row_packed_q4_g32, quantize_row_q4_g32,
};
use aegon_core::tokenizer::AegonTokenizer;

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
) -> Result<(), String> {
    let info = map
        .get(src_name)
        .ok_or_else(|| format!("missing tensor {src_name}"))?;
    let vals = read_tensor_f32(st, info)?;
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    writer.add_tensor(dst_name, DType::F32, &info.shape, &bytes)
}

fn pack_q4_soa_tensor(
    st: &mut File,
    map: &std::collections::HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    writer: &mut AegonWriter,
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
        .min(rows);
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
                    quantize_row_q4_g32(&f32_row, qr, &mut sc_tmp);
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

    writer.add_tensor(dst_name, DType::Q4G32, &info.shape, &out)
}

/// Stream-quantize giant embedding tables (`embed_tokens`, `embed_tokens_per_layer`) in row-packed Q4_G32
/// so each row is contiguous for O(1) lookup and peak RAM stays tiny.
fn pack_q4_rowpacked_streaming(
    st: &mut File,
    map: &std::collections::HashMap<String, StTensorInfo>,
    src_name: &str,
    dst_name: &str,
    writer: &mut AegonWriter,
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
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: aegon-pack <hf_model_dir> <output.aegon>");
        std::process::exit(1);
    }
    let model_dir = Path::new(&args[1]);
    let out_path = Path::new(&args[2]);
    let t0 = Instant::now();

    let cfg_bytes = std::fs::read(model_dir.join("config.json"))?;
    let cfg = Gemma4Config::from_json_bytes(&cfg_bytes)?;
    eprintln!(
        "Loaded Gemma4 config: layers={} hidden={} inter={} heads={}/{} head_dim={}/{} kv_shared={} ple_dim={}",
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

    let mut writer = AegonWriter::create(out_path, ArchId::Gemma4Text, &cfg_bytes, &tok_bin)?;

    // Global embeddings & norms
    eprintln!("Packing embed_tokens (row-packed Q4_G32)...");
    pack_q4_rowpacked_streaming(
        &mut st,
        &map,
        "model.language_model.embed_tokens.weight",
        "embed",
        &mut writer,
    )?;

    if cfg.hidden_size_per_layer_input > 0 {
        eprintln!("Packing embed_tokens_per_layer (row-packed Q4_G32, mmap'd at runtime)...");
        pack_q4_rowpacked_streaming(
            &mut st,
            &map,
            "model.language_model.embed_tokens_per_layer.weight",
            "ple",
            &mut writer,
        )?;
        pack_q4_soa_tensor(
            &mut st,
            &map,
            "model.language_model.per_layer_model_projection.weight",
            "ple_model_proj",
            &mut writer,
        )?;
        pack_f32_tensor(
            &mut st,
            &map,
            "model.language_model.per_layer_projection_norm.weight",
            "ple_proj_norm",
            &mut writer,
        )?;
    }

    pack_f32_tensor(
        &mut st,
        &map,
        "model.language_model.norm.weight",
        "final_norm",
        &mut writer,
    )?;

    // 42 Transformer layers
    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.language_model.layers.{l}");
        let dst = format!("l{l}");

        pack_f32_tensor(&mut st, &map, &format!("{pfx}.input_layernorm.weight"), &format!("{dst}.in_norm"), &mut writer)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_attention_layernorm.weight"), &format!("{dst}.post_attn_norm"), &mut writer)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.pre_feedforward_layernorm.weight"), &format!("{dst}.pre_ffn_norm"), &mut writer)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_feedforward_layernorm.weight"), &format!("{dst}.post_ffn_norm"), &mut writer)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.layer_scalar"), &format!("{dst}.scalar"), &mut writer)?;
        pack_f32_tensor(&mut st, &map, &format!("{pfx}.self_attn.q_norm.weight"), &format!("{dst}.q_norm"), &mut writer)?;

        pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.self_attn.q_proj.weight"), &format!("{dst}.q"), &mut writer)?;
        pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.self_attn.o_proj.weight"), &format!("{dst}.o"), &mut writer)?;

        if !cfg.is_kv_shared(l) {
            pack_f32_tensor(&mut st, &map, &format!("{pfx}.self_attn.k_norm.weight"), &format!("{dst}.k_norm"), &mut writer)?;
            pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.self_attn.k_proj.weight"), &format!("{dst}.k"), &mut writer)?;
            pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.self_attn.v_proj.weight"), &format!("{dst}.v"), &mut writer)?;
        }

        pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.mlp.gate_proj.weight"), &format!("{dst}.gate"), &mut writer)?;
        pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.mlp.up_proj.weight"), &format!("{dst}.up"), &mut writer)?;
        pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.mlp.down_proj.weight"), &format!("{dst}.down"), &mut writer)?;

        if cfg.hidden_size_per_layer_input > 0 {
            pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.per_layer_input_gate.weight"), &format!("{dst}.ple_gate"), &mut writer)?;
            pack_q4_soa_tensor(&mut st, &map, &format!("{pfx}.per_layer_projection.weight"), &format!("{dst}.ple_proj"), &mut writer)?;
            pack_f32_tensor(&mut st, &map, &format!("{pfx}.post_per_layer_input_norm.weight"), &format!("{dst}.post_ple_norm"), &mut writer)?;
        }

        if (l + 1) % 6 == 0 || l + 1 == cfg.num_hidden_layers {
            eprintln!("  Packed layer {}/{} ({:.1}s)", l + 1, cfg.num_hidden_layers, t0.elapsed().as_secs_f64());
        }
    }

    writer.finish()?;
    let sz = std::fs::metadata(out_path)?.len();
    eprintln!(
        "DONE: wrote {} ({:.2} GB) in {:.1}s",
        out_path.display(),
        sz as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
