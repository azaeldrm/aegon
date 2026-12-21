//! Minimal zero-dependency safetensors reader for native MTP drafter weights.
//!
//! Supports zero-copy POSIX `mmap` backing (for sparse reads of Gemma 4's 134 MB embedding table
//! and low-RAM streaming quantization to `Q4_G32` / `Q8_G32`) as well as in-memory byte buffers
//! for synthetic unit tests.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::format::{DATA_ALIGN, MmapFile, align_up};
use crate::json::parse_json;
use crate::quant::{
    bf16_to_f32, f16_to_f32, f32_to_f16, q4_g32_scales_offset, q4_g32_total_bytes,
    quantize_row_q4_g32, quantize_row_q4_g32_mse,
};

/// Supported tensor element dtypes in safetensors files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetensorDtype {
    F32,
    BF16,
    F16,
    I64,
    I32,
    U8,
}

impl SafetensorDtype {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            "I64" => Ok(Self::I64),
            "I32" => Ok(Self::I32),
            "U8" => Ok(Self::U8),
            other => Err(format!("unsupported safetensors dtype: {other}")),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::BF16 => "BF16",
            Self::F16 => "F16",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::U8 => "U8",
        }
    }

    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::BF16 | Self::F16 => 2,
            Self::I64 => 8,
            Self::U8 => 1,
        }
    }
}

/// Metadata for a single tensor in a safetensors file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorInfo {
    pub dtype: SafetensorDtype,
    pub shape: Vec<usize>,
    /// Byte range relative to the start of the raw data section (`8 + header_len`).
    pub start: u64,
    pub end: u64,
}

impl SafetensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product::<usize>()
    }

    pub fn byte_len(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }
}

/// Byte offset of the `f16` scale plane inside a `Q8_G32` SoA matrix buffer (`[rows, cols]` i8 + `[rows, cols/32]` f16).
#[inline]
pub fn q8_g32_scales_offset(rows: usize, cols: usize) -> usize {
    align_up((rows * cols) as u64, DATA_ALIGN) as usize
}

/// Total byte size of a `Q8_G32` SoA matrix buffer (`cols` must be a multiple of 32).
#[inline]
pub fn q8_g32_total_bytes(rows: usize, cols: usize) -> usize {
    q8_g32_scales_offset(rows, cols) + rows * (cols / 32) * 2
}

/// Quantize a single row of `cols` f32 values into symmetric `Q8_G32` (`qs_row`: `cols` i8, `scales_row`: `cols/32` f16 LE).
#[inline]
pub fn quantize_row_q8_g32(src: &[f32], qs_row: &mut [u8], scales_row: &mut [u8]) {
    let cols = src.len();
    debug_assert_eq!(cols % 32, 0);
    debug_assert_eq!(qs_row.len(), cols);
    debug_assert_eq!(scales_row.len(), (cols / 32) * 2);
    let n_groups = cols / 32;
    for g in 0..n_groups {
        let blk = &src[g * 32..(g + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = if amax > 0.0 { amax * (1.0 / 127.0) } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let h = f32_to_f16(scale).to_le_bytes();
        scales_row[g * 2] = h[0];
        scales_row[g * 2 + 1] = h[1];
        let qd = &mut qs_row[g * 32..(g + 1) * 32];
        for j in 0..32 {
            let q = (blk[j] * inv).round().clamp(-127.0, 127.0) as i8;
            qd[j] = q as u8;
        }
    }
}

/// Decode one row of raw safetensors bytes (`BF16`, `F16`, or `F32`) into `dst[0..cols]`.
#[inline]
pub fn decode_raw_f32_row(dtype: SafetensorDtype, raw: &[u8], dst: &mut [f32]) -> Result<(), String> {
    let n = dst.len();
    match dtype {
        SafetensorDtype::BF16 => {
            if raw.len() != n * 2 {
                return Err(format!("BF16 row len {} != {}", raw.len(), n * 2));
            }
            for (i, ch) in raw.chunks_exact(2).enumerate() {
                dst[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
            Ok(())
        }
        SafetensorDtype::F16 => {
            if raw.len() != n * 2 {
                return Err(format!("F16 row len {} != {}", raw.len(), n * 2));
            }
            for (i, ch) in raw.chunks_exact(2).enumerate() {
                dst[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
            Ok(())
        }
        SafetensorDtype::F32 => {
            if raw.len() != n * 4 {
                return Err(format!("F32 row len {} != {}", raw.len(), n * 4));
            }
            for (i, ch) in raw.chunks_exact(4).enumerate() {
                dst[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            Ok(())
        }
        other => Err(format!("unsupported float dtype {:?} for row decode", other)),
    }
}

#[cfg(unix)]
mod unix_madvise {
    use std::ffi::{c_int, c_void};
    pub const MADV_DONTNEED: c_int = 4;
    unsafe extern "C" {
        pub fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    }
}

enum Backing {
    Mmap(MmapFile),
    #[allow(dead_code)]
    File(File),
    Bytes(Vec<u8>),
}

/// Reader for a single `.safetensors` file (zero-copy `mmap` on Unix, or in-memory bytes).
pub struct SafetensorsFile {
    backing: Backing,
    file_size: u64,
    data_offset: u64,
    tensors: HashMap<String, SafetensorInfo>,
}

impl SafetensorsFile {
    /// Open a `.safetensors` file from disk using zero-copy `mmap` (on Unix) and parse its JSON header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        #[cfg(unix)]
        {
            let mmap = MmapFile::open(path.as_ref())?;
            let bytes = mmap.as_bytes();
            let file_size = bytes.len() as u64;
            if file_size < 8 {
                return Err("safetensors file truncated (< 8 bytes)".into());
            }
            let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let data_offset = 8u64
                .checked_add(header_len)
                .ok_or("safetensors header_len overflow")?;
            if data_offset > file_size {
                return Err(format!(
                    "safetensors header_len ({header_len}) exceeds file size ({file_size})"
                ));
            }
            let tensors = parse_header(
                &bytes[8..data_offset as usize],
                file_size - data_offset,
            )?;
            return Ok(Self {
                backing: Backing::Mmap(mmap),
                file_size,
                data_offset,
                tensors,
            });
        }

        #[cfg(not(unix))]
        {
            let mut file = File::open(path.as_ref())
                .map_err(|e| format!("open safetensors {}: {e}", path.as_ref().display()))?;
            let file_size = file
                .metadata()
                .map_err(|e| format!("stat safetensors: {e}"))?
                .len();
            if file_size < 8 {
                return Err("safetensors file truncated (< 8 bytes)".into());
            }
            let mut len_buf = [0u8; 8];
            file.read_exact(&mut len_buf)
                .map_err(|e| format!("read safetensors header len: {e}"))?;
            let header_len = u64::from_le_bytes(len_buf);
            let data_offset = 8u64
                .checked_add(header_len)
                .ok_or("safetensors header_len overflow")?;
            if data_offset > file_size {
                return Err(format!(
                    "safetensors header_len ({header_len}) exceeds file size ({file_size})"
                ));
            }
            let mut header_bytes = vec![0u8; header_len as usize];
            file.read_exact(&mut header_bytes)
                .map_err(|e| format!("read safetensors header: {e}"))?;
            let tensors = parse_header(&header_bytes, file_size - data_offset)?;
            Ok(Self {
                backing: Backing::File(file),
                file_size,
                data_offset,
                tensors,
            })
        }
    }

    /// Parse a `.safetensors` buffer already in memory (useful for tests).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let file_size = bytes.len() as u64;
        if file_size < 8 {
            return Err("safetensors buffer truncated (< 8 bytes)".into());
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let data_offset = 8u64
            .checked_add(header_len)
            .ok_or("safetensors header_len overflow")?;
        if data_offset > file_size {
            return Err(format!(
                "safetensors header_len ({header_len}) exceeds buffer size ({file_size})"
            ));
        }
        let tensors = parse_header(
            &bytes[8..data_offset as usize],
            file_size - data_offset,
        )?;
        Ok(Self {
            backing: Backing::Bytes(bytes),
            file_size,
            data_offset,
            tensors,
        })
    }

    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.byte_len()).sum()
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor_info(&self, name: &str) -> Option<&SafetensorInfo> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    /// Zero-copy slice of raw tensor payload bytes (available when backed by `mmap` or in-memory bytes).
    pub fn tensor_bytes(&self, name: &str) -> Result<(&SafetensorInfo, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}' in safetensors"))?;
        let s = (self.data_offset + info.start) as usize;
        let e = (self.data_offset + info.end) as usize;
        match &self.backing {
            Backing::Mmap(m) => Ok((info, &m.as_bytes()[s..e])),
            Backing::Bytes(b) => Ok((info, &b[s..e])),
            Backing::File(_) => Err(format!(
                "tensor_bytes('{name}') requires mmap or in-memory backing"
            )),
        }
    }

    /// Zero-copy slice of raw tensor payload bytes with exact shape validation.
    pub fn tensor_bytes_checked(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<(&SafetensorInfo, &[u8]), String> {
        let (info, raw) = self.tensor_bytes(name)?;
        if info.shape.as_slice() != expected_shape {
            return Err(format!(
                "tensor '{name}' shape mismatch: got {:?}, expected {:?}",
                info.shape, expected_shape
            ));
        }
        Ok((info, raw))
    }

    fn read_raw(&mut self, name: &str) -> Result<(SafetensorInfo, Vec<u8>), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}' in safetensors"))?
            .clone();
        let nbytes = info.byte_len() as usize;
        let abs_start = self.data_offset + info.start;
        let mut raw = vec![0u8; nbytes];
        match &mut self.backing {
            Backing::Mmap(m) => {
                let s = abs_start as usize;
                raw.copy_from_slice(&m.as_bytes()[s..s + nbytes]);
            }
            Backing::File(f) => {
                f.seek(SeekFrom::Start(abs_start))
                    .map_err(|e| format!("seek tensor '{name}': {e}"))?;
                f.read_exact(&mut raw)
                    .map_err(|e| format!("read tensor '{name}': {e}"))?;
            }
            Backing::Bytes(b) => {
                let s = abs_start as usize;
                raw.copy_from_slice(&b[s..s + nbytes]);
            }
        }
        Ok((info, raw))
    }

    /// Read a floating-point tensor (`F32`, `BF16`, or `F16`) and convert it to `Vec<f32>`.
    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let (info, raw) = self.read_raw(name)?;
        let numel = info.numel();
        let mut out = vec![0.0f32; numel];
        decode_raw_f32_row(info.dtype, &raw, &mut out)
            .map_err(|e| format!("tensor '{name}': {e}"))?;
        Ok(out)
    }

    /// Read a floating-point tensor and verify its exact shape.
    pub fn read_f32_checked(
        &mut self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f32>, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}' in safetensors"))?;
        if info.shape.as_slice() != expected_shape {
            return Err(format!(
                "tensor '{name}' shape mismatch: got {:?}, expected {:?}",
                info.shape, expected_shape
            ));
        }
        self.read_f32(name)
    }

    /// Read a floating-point tensor directly via `&self` (when backed by `mmap` or bytes).
    pub fn read_f32_checked_ref(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f32>, String> {
        let (info, raw) = self.tensor_bytes_checked(name, expected_shape)?;
        let mut out = vec![0.0f32; info.numel()];
        decode_raw_f32_row(info.dtype, raw, &mut out)
            .map_err(|e| format!("tensor '{name}': {e}"))?;
        Ok(out)
    }

    /// Read an integer index tensor (`I64` or `I32`) as `Vec<u32>`.
    pub fn read_u32_indices(&mut self, name: &str) -> Result<Vec<u32>, String> {
        let (info, raw) = self.read_raw(name)?;
        parse_u32_indices(name, info.dtype, info.numel(), &raw)
    }

    /// Read an integer index tensor (`I64` or `I32`) via `&self` (when backed by `mmap` or bytes).
    pub fn read_u32_indices_ref(&self, name: &str) -> Result<Vec<u32>, String> {
        let (info, raw) = self.tensor_bytes(name)?;
        parse_u32_indices(name, info.dtype, info.numel(), raw)
    }

    /// Stream-quantize a 2D `[rows, cols]` floating-point tensor directly from zero-copy mmap/bytes
    /// into a `Q4_G32` SoA byte buffer without ever allocating a full `[rows, cols]` `f32` matrix.
    ///
    /// Uses up to `num_threads` worker threads when `rows >= 256` for fast load-time quantization.
    pub fn quantize_tensor_q4_g32(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        mse: bool,
        num_threads: usize,
    ) -> Result<Vec<u8>, String> {
        if cols % 32 != 0 {
            return Err(format!("Q4_G32 tensor '{name}' cols ({cols}) not multiple of 32"));
        }
        let (info, raw) = self.tensor_bytes_checked(name, &[rows, cols])?;
        let dtype = info.dtype;
        if !matches!(
            dtype,
            SafetensorDtype::F32 | SafetensorDtype::BF16 | SafetensorDtype::F16
        ) {
            return Err(format!(
                "Q4_G32 tensor '{name}': unsupported float dtype {dtype:?}"
            ));
        }
        let raw_row_bytes = cols * dtype.elem_bytes();
        let scales_off = q4_g32_scales_offset(rows, cols);
        let total = q4_g32_total_bytes(rows, cols);
        let mut out = vec![0u8; total];

        let q_stride = cols / 2;
        let n_groups = cols / 32;
        let s_stride = n_groups * 2;
        let (qs_all, rest) = out.split_at_mut(scales_off);
        let sc_all = &mut rest[..rows * s_stride];

        let mmap_base: Option<&[u8]> = match &self.backing {
            Backing::Mmap(m) => Some(m.as_bytes()),
            _ => None,
        };
        let slab_rows = ((2 * 1024 * 1024) / raw_row_bytes.max(1)).max(64);
        let n_thr = num_threads.max(1).min(rows.max(1));
        if n_thr == 1 || rows < 256 {
            let mut row_f32 = vec![0.0f32; cols];
            let mut sc_tmp = vec![0u16; n_groups];
            for r in 0..rows {
                decode_raw_f32_row(dtype, &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes], &mut row_f32)?;
                let qs_row = &mut qs_all[r * q_stride..(r + 1) * q_stride];
                if mse {
                    quantize_row_q4_g32_mse(&row_f32, qs_row, &mut sc_tmp);
                } else {
                    quantize_row_q4_g32(&row_f32, qs_row, &mut sc_tmp);
                }
                let sc_dst = &mut sc_all[r * s_stride..(r + 1) * s_stride];
                for (g, &h) in sc_tmp.iter().enumerate() {
                    let b = h.to_le_bytes();
                    sc_dst[g * 2] = b[0];
                    sc_dst[g * 2 + 1] = b[1];
                }
                if let Some(base) = mmap_base {
                    if (r + 1) % slab_rows == 0 {
                        let s0 = (r + 1 - slab_rows) * raw_row_bytes;
                        let s1 = (r + 1) * raw_row_bytes;
                        advise_dontneed_slice(base, &raw[s0..s1]);
                    }
                }
            }
        } else {
            let chunk_rows = (rows + n_thr - 1) / n_thr;
            let qs_chunks = qs_all[..rows * q_stride].chunks_mut(chunk_rows * q_stride);
            let sc_chunks = sc_all.chunks_mut(chunk_rows * s_stride);
            let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            std::thread::scope(|s| {
                for (t, (qs_c, sc_c)) in qs_chunks.zip(sc_chunks).enumerate() {
                    let r0 = t * chunk_rows;
                    let r_count = qs_c.len() / q_stride;
                    let first_err_ref = &first_err;
                    s.spawn(move || {
                        let mut row_f32 = vec![0.0f32; cols];
                        let mut sc_tmp = vec![0u16; n_groups];
                        for lr in 0..r_count {
                            let r = r0 + lr;
                            if let Err(e) = decode_raw_f32_row(
                                dtype,
                                &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes],
                                &mut row_f32,
                            ) {
                                let mut guard = first_err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            let qs_row = &mut qs_c[lr * q_stride..(lr + 1) * q_stride];
                            if mse {
                                quantize_row_q4_g32_mse(&row_f32, qs_row, &mut sc_tmp);
                            } else {
                                quantize_row_q4_g32(&row_f32, qs_row, &mut sc_tmp);
                            }
                            let sc_dst = &mut sc_c[lr * s_stride..(lr + 1) * s_stride];
                            for (g, &h) in sc_tmp.iter().enumerate() {
                                let b = h.to_le_bytes();
                                sc_dst[g * 2] = b[0];
                                sc_dst[g * 2 + 1] = b[1];
                            }
                            if let Some(base) = mmap_base {
                                if (lr + 1) % slab_rows == 0 {
                                    let s0 = (r + 1 - slab_rows) * raw_row_bytes;
                                    let s1 = (r + 1) * raw_row_bytes;
                                    advise_dontneed_slice(base, &raw[s0..s1]);
                                }
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
        }
        if let Some(base) = mmap_base {
            advise_dontneed_slice(base, raw);
        }
        Ok(out)
    }

    /// Stream-quantize a 2D `[rows, cols]` floating-point tensor directly from zero-copy mmap/bytes
    /// into a `Q8_G32` SoA byte buffer (`[rows, cols]` i8 + aligned `[rows, cols/32]` f16) without
    /// allocating a full `[rows, cols]` `f32` matrix.
    pub fn quantize_tensor_q8_g32(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        num_threads: usize,
    ) -> Result<Vec<u8>, String> {
        if cols % 32 != 0 {
            return Err(format!("Q8_G32 tensor '{name}' cols ({cols}) not multiple of 32"));
        }
        let (info, raw) = self.tensor_bytes_checked(name, &[rows, cols])?;
        let dtype = info.dtype;
        if !matches!(
            dtype,
            SafetensorDtype::F32 | SafetensorDtype::BF16 | SafetensorDtype::F16
        ) {
            return Err(format!(
                "Q8_G32 tensor '{name}': unsupported float dtype {dtype:?}"
            ));
        }
        let raw_row_bytes = cols * dtype.elem_bytes();
        let scales_off = q8_g32_scales_offset(rows, cols);
        let total = q8_g32_total_bytes(rows, cols);
        let mut out = vec![0u8; total];

        let q_stride = cols;
        let s_stride = (cols / 32) * 2;
        let (qs_all, rest) = out.split_at_mut(scales_off);
        let sc_all = &mut rest[..rows * s_stride];

        let mmap_base: Option<&[u8]> = match &self.backing {
            Backing::Mmap(m) => Some(m.as_bytes()),
            _ => None,
        };
        let slab_rows = ((2 * 1024 * 1024) / raw_row_bytes.max(1)).max(64);
        let n_thr = num_threads.max(1).min(rows.max(1));
        if n_thr == 1 || rows < 256 {
            let mut row_f32 = vec![0.0f32; cols];
            for r in 0..rows {
                decode_raw_f32_row(dtype, &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes], &mut row_f32)?;
                quantize_row_q8_g32(
                    &row_f32,
                    &mut qs_all[r * q_stride..(r + 1) * q_stride],
                    &mut sc_all[r * s_stride..(r + 1) * s_stride],
                );
                if let Some(base) = mmap_base {
                    if (r + 1) % slab_rows == 0 {
                        let s0 = (r + 1 - slab_rows) * raw_row_bytes;
                        let s1 = (r + 1) * raw_row_bytes;
                        advise_dontneed_slice(base, &raw[s0..s1]);
                    }
                }
            }
        } else {
            let chunk_rows = (rows + n_thr - 1) / n_thr;
            let qs_chunks = qs_all[..rows * q_stride].chunks_mut(chunk_rows * q_stride);
            let sc_chunks = sc_all.chunks_mut(chunk_rows * s_stride);
            let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            std::thread::scope(|s| {
                for (t, (qs_c, sc_c)) in qs_chunks.zip(sc_chunks).enumerate() {
                    let r0 = t * chunk_rows;
                    let r_count = qs_c.len() / q_stride;
                    let first_err_ref = &first_err;
                    s.spawn(move || {
                        let mut row_f32 = vec![0.0f32; cols];
                        for lr in 0..r_count {
                            let r = r0 + lr;
                            if let Err(e) = decode_raw_f32_row(
                                dtype,
                                &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes],
                                &mut row_f32,
                            ) {
                                let mut guard = first_err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            quantize_row_q8_g32(
                                &row_f32,
                                &mut qs_c[lr * q_stride..(lr + 1) * q_stride],
                                &mut sc_c[lr * s_stride..(lr + 1) * s_stride],
                            );
                            if let Some(base) = mmap_base {
                                if (lr + 1) % slab_rows == 0 {
                                    let s0 = (r + 1 - slab_rows) * raw_row_bytes;
                                    let s1 = (r + 1) * raw_row_bytes;
                                    advise_dontneed_slice(base, &raw[s0..s1]);
                                }
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
        }
        if let Some(base) = mmap_base {
            advise_dontneed_slice(base, raw);
        }
        Ok(out)
    }
}

#[cfg(unix)]
fn advise_dontneed_slice(base: &[u8], sub: &[u8]) {
    let base_addr = base.as_ptr() as usize;
    let base_end = base_addr + base.len();
    let sub_addr = sub.as_ptr() as usize;
    let sub_end = sub_addr + sub.len();
    // Only advise pages completely inside `sub` (round start UP, end DOWN to 4KB page boundary)
    // so we never drop an adjacent tensor sharing a partial page.
    let page = 4096usize;
    let p_start = (sub_addr + page - 1) & !(page - 1);
    let p_end = sub_end & !(page - 1);
    if p_start >= base_addr && p_end <= base_end && p_end > p_start {
        unsafe {
            let _ = unix_madvise::madvise(
                p_start as *mut std::ffi::c_void,
                p_end - p_start,
                unix_madvise::MADV_DONTNEED,
            );
        }
    }
}

#[cfg(not(unix))]
fn advise_dontneed_slice(_base: &[u8], _sub: &[u8]) {}

fn parse_u32_indices(
    name: &str,
    dtype: SafetensorDtype,
    numel: usize,
    raw: &[u8],
) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(numel);
    match dtype {
        SafetensorDtype::I64 => {
            if raw.len() != numel * 8 {
                return Err(format!("tensor '{name}' I64 size mismatch"));
            }
            for ch in raw.chunks_exact(8) {
                let v = i64::from_le_bytes(ch.try_into().unwrap());
                if v < 0 || v > u32::MAX as i64 {
                    return Err(format!("tensor '{name}' index {v} out of u32 range"));
                }
                out.push(v as u32);
            }
        }
        SafetensorDtype::I32 => {
            if raw.len() != numel * 4 {
                return Err(format!("tensor '{name}' I32 size mismatch"));
            }
            for ch in raw.chunks_exact(4) {
                let v = i32::from_le_bytes(ch.try_into().unwrap());
                if v < 0 {
                    return Err(format!("tensor '{name}' index {v} < 0"));
                }
                out.push(v as u32);
            }
        }
        other => {
            return Err(format!(
                "tensor '{name}' has dtype {:?}, expected I64/I32",
                other
            ));
        }
    }
    Ok(out)
}

fn parse_header(
    header_bytes: &[u8],
    data_len: u64,
) -> Result<HashMap<String, SafetensorInfo>, String> {
    let root = parse_json(header_bytes)?;
    let obj = root
        .as_obj()
        .ok_or("safetensors header root is not a JSON object")?;
    let mut map = HashMap::with_capacity(obj.len());
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = val
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("tensor '{name}' missing dtype"))?;
        let dtype = SafetensorDtype::from_str_name(dtype_str)?;
        let shape_arr = val
            .get("shape")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| format!("tensor '{name}' missing shape"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            shape.push(
                dim.as_usize()
                    .ok_or_else(|| format!("tensor '{name}' invalid shape dim"))?,
            );
        }
        let offsets = val
            .get("data_offsets")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| format!("tensor '{name}' missing data_offsets"))?;
        if offsets.len() != 2 {
            return Err(format!("tensor '{name}' data_offsets len != 2"));
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| format!("tensor '{name}' invalid start offset"))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| format!("tensor '{name}' invalid end offset"))?;
        if start > end || end > data_len {
            return Err(format!(
                "tensor '{name}' offsets [{start}, {end}] out of data bounds {data_len}"
            ));
        }
        let expected_bytes = shape
            .iter()
            .try_fold(dtype.elem_bytes() as u64, |acc, &d| {
                acc.checked_mul(d as u64)
            })
            .ok_or_else(|| format!("tensor '{name}' byte size overflow"))?;
        if end - start != expected_bytes {
            return Err(format!(
                "tensor '{name}' byte len {} != expected {}",
                end - start,
                expected_bytes
            ));
        }
        map.insert(
            name.clone(),
            SafetensorInfo {
                dtype,
                shape,
                start,
                end,
            },
        );
    }
    Ok(map)
}

/// Serialize a list of tensors into a valid safetensors byte buffer (for unit tests).
pub fn encode_safetensors(tensors: &[(&str, SafetensorDtype, &[usize], &[u8])]) -> Vec<u8> {
    let mut data = Vec::new();
    let mut entries = Vec::with_capacity(tensors.len());
    for &(name, dtype, shape, raw) in tensors {
        let start = data.len();
        data.extend_from_slice(raw);
        let end = data.len();
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            dtype.as_str(),
            shape_s.join(",")
        ));
    }
    let header = format!("{{{}}}", entries.join(","));
    let header_bytes = header.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&data);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16;

    #[test]
    fn roundtrip_f32_bf16_f16_i64_and_streaming_quant() {
        let f32_vals = [1.5f32, -2.25, 0.0, 3.75];
        let mut f32_raw = Vec::new();
        for &v in &f32_vals {
            f32_raw.extend_from_slice(&v.to_le_bytes());
        }

        let bf16_vals = [1.0f32, -0.5, 42.0, 0.125];
        let mut bf16_raw = Vec::new();
        for &v in &bf16_vals {
            let bits = (v.to_bits() >> 16) as u16;
            bf16_raw.extend_from_slice(&bits.to_le_bytes());
        }

        let f16_vals = [0.25f32, -1.5, 8.0, 0.0];
        let mut f16_raw = Vec::new();
        for &v in &f16_vals {
            f16_raw.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }

        let i64_vals = [0i64, 17, 262143];
        let mut i64_raw = Vec::new();
        for &v in &i64_vals {
            i64_raw.extend_from_slice(&v.to_le_bytes());
        }

        // 4x64 matrix in BF16 for streaming Q4_G32 / Q8_G32 test
        let mat_f32: Vec<f32> = (0..4 * 64)
            .map(|i| ((i as f32) * 0.13).sin() * 1.5)
            .collect();
        let mut mat_bf16_raw = Vec::with_capacity(mat_f32.len() * 2);
        for &v in &mat_f32 {
            mat_bf16_raw.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }

        let buf = encode_safetensors(&[
            ("a_f32", SafetensorDtype::F32, &[2, 2], &f32_raw),
            ("b_bf16", SafetensorDtype::BF16, &[4], &bf16_raw),
            ("c_f16", SafetensorDtype::F16, &[1, 4], &f16_raw),
            ("d_i64", SafetensorDtype::I64, &[3], &i64_raw),
            ("m_bf16", SafetensorDtype::BF16, &[4, 64], &mat_bf16_raw),
        ]);

        let mut st = SafetensorsFile::from_bytes(buf).expect("parse synthetic safetensors");
        assert_eq!(st.tensor_count(), 5);
        assert_eq!(st.read_f32_checked("a_f32", &[2, 2]).unwrap(), f32_vals);
        assert_eq!(st.read_f32_checked("b_bf16", &[4]).unwrap(), bf16_vals);
        assert_eq!(st.read_f32_checked("c_f16", &[1, 4]).unwrap(), f16_vals);
        assert_eq!(st.read_u32_indices("d_i64").unwrap(), vec![0, 17, 262143]);

        let q4 = st.quantize_tensor_q4_g32("m_bf16", 4, 64, false, 2).unwrap();
        assert_eq!(q4.len(), q4_g32_total_bytes(4, 64));
        let q8 = st.quantize_tensor_q8_g32("m_bf16", 4, 64, 2).unwrap();
        assert_eq!(q8.len(), q8_g32_total_bytes(4, 64));
    }

    #[test]
    fn mt_quantize_rejects_non_float_dtype() {
        let rows = 256usize;
        let cols = 32usize;
        let raw_i32 = vec![0u8; rows * cols * 4];
        let raw_u8 = vec![0u8; rows * cols];
        let buf = encode_safetensors(&[
            ("bad_i32", SafetensorDtype::I32, &[rows, cols], &raw_i32),
            ("bad_u8", SafetensorDtype::U8, &[rows, cols], &raw_u8),
        ]);
        let st = SafetensorsFile::from_bytes(buf).unwrap();
        assert!(st.quantize_tensor_q4_g32("bad_i32", rows, cols, false, 2).is_err());
        assert!(st.quantize_tensor_q4_g32("bad_u8", rows, cols, true, 2).is_err());
        assert!(st.quantize_tensor_q8_g32("bad_i32", rows, cols, 2).is_err());
        assert!(st.quantize_tensor_q8_g32("bad_u8", rows, cols, 2).is_err());
    }
}
