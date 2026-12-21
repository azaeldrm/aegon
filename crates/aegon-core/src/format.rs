//! `.aegon` v1 zero-copy mmap container format.
//!
//! Layout:
//! - Bytes [0..4096): FileHeader (little-endian, 4KB aligned)
//! - Tensor table: `tensor_count` * 128-byte `TensorEntry`
//! - Config JSON + Tokenizer JSON blobs (128-byte aligned)
//! - Tensor payload region: every tensor starts on a 128-byte boundary for direct HVX/NEON/Vulkan loads
//!   (4096-byte boundary when `TENSOR_FLAG_EXPERT_ALIGN_4K` is set).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const AEGON_MAGIC: [u8; 8] = *b"AEGON\0\x01\0";
pub const AEGON_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 4096;
pub const TENSOR_ENTRY_SIZE: usize = 128;
pub const DATA_ALIGN: u64 = 128;
/// 4 KiB alignment used for MoE expert tensors and per-expert strides so each expert
/// can be fetched with a single `O_DIRECT` pread.
pub const EXPERT_ALIGN: u64 = 4096;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchId {
    Gemma4Text = 1,
    QwenDense = 2,
    QwenMoE = 3,
    /// Generic GQA + SwiGLU decoder (Llama, Granite); config is a `Qwen35Config` JSON.
    GqaDense = 4,
}

impl ArchId {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            1 => Ok(Self::Gemma4Text),
            2 => Ok(Self::QwenDense),
            3 => Ok(Self::QwenMoE),
            4 => Ok(Self::GqaDense),
            _ => Err(format!("unknown ArchId {v}")),
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    /// Group-32 symmetric 8-bit SoA: qs [rows, cols] i8 (128B aligned) + scales [rows, cols/32] f16
    Q8G32 = 3,
    /// Group-32 symmetric 4-bit SoA: qs [rows, cols/2] u8 (low=el 0..15, high=el 16..31, u4=q+8)
    /// followed by 128B-aligned scales [rows, cols/32] f16.
    Q4G32 = 4,
    /// Group-32 symmetric 2.5 bpw SoA: qs [rows, cols/4] u8 followed by 128B-aligned scales f16.
    Q2G32 = 5,
    /// Group-32 symmetric 3.5 bpw 3-plane SoA:
    /// - lo2 [rows, cols/4] u8 (128B aligned)
    /// - hi1 [rows, cols/8] u8 nibble-paired (128B aligned)
    /// - scales [rows, cols/32] f16 LE (128B aligned)
    Q3G32 = 6,
    /// Group-64 symmetric 2.25 bpw SoA: qs [rows, cols/4] u8 followed by 128B-aligned scales [rows, cols/64] f16 LE.
    Q2G64 = 7,
}

impl DType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::BF16),
            3 => Ok(Self::Q8G32),
            4 => Ok(Self::Q4G32),
            5 => Ok(Self::Q2G32),
            6 => Ok(Self::Q3G32),
            7 => Ok(Self::Q2G64),
            _ => Err(format!("unknown DType {v}")),
        }
    }
}

/// Low 4 bits of `TensorEntry::flags` encode the Hadamard rotation `log2(block_size)` (0, 6, or 7).
pub const TENSOR_FLAG_HAD_MASK: u32 = 0x0f;
/// Bit 4 of `TensorEntry::flags`: tensor starts on a 4 KiB (`EXPERT_ALIGN`) file offset and
/// per-expert stride (`shape[1]` for 2D `exps_q2g*`, or `data_size / shape[0]` for 3D `*_exps.weight`)
/// is padded up to a 4 KiB multiple with trailing zero bytes so each expert is `O_DIRECT`-ready.
pub const TENSOR_FLAG_EXPERT_ALIGN_4K: u32 = 1 << 4;
/// Mask of all currently defined `TensorEntry::flags` bits.
pub const TENSOR_FLAG_VALID_MASK: u32 = TENSOR_FLAG_HAD_MASK | TENSOR_FLAG_EXPERT_ALIGN_4K;

/// Validate `TensorEntry::flags`:
/// - bits `[3:0]` = `had_log2` must be `0` (none), `6` (B=64), or `7` (B=128)
/// - bit `4` = `TENSOR_FLAG_EXPERT_ALIGN_4K`
/// - bits `[31:5]` are reserved and must be `0`.
#[inline]
pub fn validate_tensor_flags(flags: u32) -> Result<(), String> {
    if (flags & !TENSOR_FLAG_VALID_MASK) != 0 {
        return Err(format!("invalid reserved TensorEntry flags 0x{flags:08x}"));
    }
    let had_log2 = flags & TENSOR_FLAG_HAD_MASK;
    match had_log2 {
        0 | 6 | 7 => Ok(()),
        _ => Err(format!("unsupported Hadamard log2 block size {had_log2} in TensorEntry flags 0x{flags:08x}")),
    }
}

#[derive(Debug, Clone)]
pub struct FileHeader {
    pub version: u32,
    pub arch_id: ArchId,
    pub config_offset: u64,
    pub config_len: u64,
    pub tokenizer_offset: u64,
    pub tokenizer_len: u64,
    pub tensor_table_offset: u64,
    pub tensor_count: u32,
}

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: DType,
    pub ndim: u32,
    pub shape: [u64; 4],
    pub data_offset: u64,
    pub data_size: u64,
    pub flags: u32,
}

impl TensorEntry {
    /// Returns the Hadamard rotation `log2(block_size)` encoded in `flags[3:0]` (0 = unrotated, 6 = B64, 7 = B128).
    #[inline]
    pub fn had_log2(&self) -> u32 {
        self.flags & TENSOR_FLAG_HAD_MASK
    }

    /// Returns true when this tensor uses 4 KiB-aligned file offsets and per-expert strides.
    #[inline]
    pub fn is_expert_align_4k(&self) -> bool {
        (self.flags & TENSOR_FLAG_EXPERT_ALIGN_4K) != 0
    }

    pub fn encode(&self) -> [u8; TENSOR_ENTRY_SIZE] {
        let mut buf = [0u8; TENSOR_ENTRY_SIZE];
        let nb = self.name.as_bytes();
        let copy_len = nb.len().min(63);
        buf[..copy_len].copy_from_slice(&nb[..copy_len]);
        buf[64..68].copy_from_slice(&(self.dtype as u32).to_le_bytes());
        buf[68..72].copy_from_slice(&self.ndim.to_le_bytes());
        for i in 0..4 {
            let off = 72 + i * 8;
            buf[off..off + 8].copy_from_slice(&self.shape[i].to_le_bytes());
        }
        buf[104..112].copy_from_slice(&self.data_offset.to_le_bytes());
        buf[112..120].copy_from_slice(&self.data_size.to_le_bytes());
        buf[120..124].copy_from_slice(&self.flags.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8; TENSOR_ENTRY_SIZE]) -> Result<Self, String> {
        let end = buf[..64].iter().position(|&b| b == 0).unwrap_or(64);
        let name = std::str::from_utf8(&buf[..end])
            .map_err(|e| format!("invalid tensor name utf8: {e}"))?
            .to_string();
        let dtype = DType::from_u32(u32::from_le_bytes(buf[64..68].try_into().unwrap()))?;
        let ndim = u32::from_le_bytes(buf[68..72].try_into().unwrap());
        let mut shape = [0u64; 4];
        for i in 0..4 {
            let off = 72 + i * 8;
            shape[i] = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
        }
        let data_offset = u64::from_le_bytes(buf[104..112].try_into().unwrap());
        let data_size = u64::from_le_bytes(buf[112..120].try_into().unwrap());
        let flags = u32::from_le_bytes(buf[120..124].try_into().unwrap());
        validate_tensor_flags(flags)
            .map_err(|e| format!("tensor '{name}': {e}"))?;
        if (flags & TENSOR_FLAG_EXPERT_ALIGN_4K) != 0 {
            if data_offset % EXPERT_ALIGN != 0 {
                return Err(format!(
                    "tensor '{name}': EXPERT_ALIGN_4K set but data_offset {data_offset} is not 4096-aligned"
                ));
            }
            if data_size % EXPERT_ALIGN != 0 {
                return Err(format!(
                    "tensor '{name}': EXPERT_ALIGN_4K set but data_size {data_size} is not a 4096-multiple"
                ));
            }
            if ndim == 2 && (name.ends_with(".exps_q2g64") || name.ends_with(".exps_q2g32")) {
                if shape[1] % EXPERT_ALIGN != 0 {
                    return Err(format!(
                        "tensor '{name}': EXPERT_ALIGN_4K set but expert stride {} is not a 4096-multiple",
                        shape[1]
                    ));
                }
                if shape[0].checked_mul(shape[1]) != Some(data_size) {
                    return Err(format!(
                        "tensor '{name}': data_size {data_size} != n_experts ({}) * stride ({})",
                        shape[0], shape[1]
                    ));
                }
            }
        }
        Ok(Self {
            name,
            dtype,
            ndim,
            shape,
            data_offset,
            data_size,
            flags,
        })
    }
}

#[inline]
pub const fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

/// Parsed header with raw `arch_id` (used by container-level tools like the repacker so
/// archives from newer branches with additional `ArchId`s can still be streamed safely).
#[derive(Debug, Clone, Copy)]
pub struct RawFileHeader {
    pub version: u32,
    pub arch_id_raw: u32,
    pub config_offset: u64,
    pub config_len: u64,
    pub tokenizer_offset: u64,
    pub tokenizer_len: u64,
    pub tensor_table_offset: u64,
    pub tensor_count: u32,
}

impl RawFileHeader {
    pub fn encode(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..8].copy_from_slice(&AEGON_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.arch_id_raw.to_le_bytes());
        buf[16..24].copy_from_slice(&self.config_offset.to_le_bytes());
        buf[24..32].copy_from_slice(&self.config_len.to_le_bytes());
        buf[32..40].copy_from_slice(&self.tokenizer_offset.to_le_bytes());
        buf[40..48].copy_from_slice(&self.tokenizer_len.to_le_bytes());
        buf[48..56].copy_from_slice(&self.tensor_table_offset.to_le_bytes());
        buf[56..60].copy_from_slice(&self.tensor_count.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < HEADER_SIZE {
            return Err("file smaller than 4096-byte header".into());
        }
        if buf[0..8] != AEGON_MAGIC {
            return Err("invalid AEGON magic bytes".into());
        }
        let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if version != AEGON_VERSION {
            return Err(format!("unsupported .aegon version {version}"));
        }
        let arch_id_raw = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        let config_offset = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let config_len = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let tokenizer_offset = u64::from_le_bytes(buf[32..40].try_into().unwrap());
        let tokenizer_len = u64::from_le_bytes(buf[40..48].try_into().unwrap());
        let tensor_table_offset = u64::from_le_bytes(buf[48..56].try_into().unwrap());
        let tensor_count = u32::from_le_bytes(buf[56..60].try_into().unwrap());
        Ok(Self {
            version,
            arch_id_raw,
            config_offset,
            config_len,
            tokenizer_offset,
            tokenizer_len,
            tensor_table_offset,
            tensor_count,
        })
    }
}

impl FileHeader {
    pub fn encode(&self) -> [u8; HEADER_SIZE] {
        RawFileHeader {
            version: self.version,
            arch_id_raw: self.arch_id as u32,
            config_offset: self.config_offset,
            config_len: self.config_len,
            tokenizer_offset: self.tokenizer_offset,
            tokenizer_len: self.tokenizer_len,
            tensor_table_offset: self.tensor_table_offset,
            tensor_count: self.tensor_count,
        }
        .encode()
    }

    pub fn decode(buf: &[u8]) -> Result<Self, String> {
        let raw = RawFileHeader::decode(buf)?;
        let arch_id = ArchId::from_u32(raw.arch_id_raw)?;
        Ok(Self {
            version: raw.version,
            arch_id,
            config_offset: raw.config_offset,
            config_len: raw.config_len,
            tokenizer_offset: raw.tokenizer_offset,
            tokenizer_len: raw.tokenizer_len,
            tensor_table_offset: raw.tensor_table_offset,
            tensor_count: raw.tensor_count,
        })
    }
}

/// Zero-dependency POSIX `mmap` wrapper for zero-copy `.aegon` weight access.
pub struct MmapFile {
    ptr: *mut u8,
    len: usize,
    _file: File,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

#[cfg(unix)]
mod unix_mmap {
    use std::ffi::{c_int, c_void};
    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    unsafe extern "C" {
        pub fn mmap(addr: *mut c_void, length: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }
}

impl MmapFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        use std::os::fd::AsRawFd;
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len() as usize;
        if len == 0 {
            return Err("empty file".into());
        }
        #[cfg(unix)]
        {
            let ptr = unsafe {
                unix_mmap::mmap(
                    std::ptr::null_mut(),
                    len,
                    unix_mmap::PROT_READ,
                    unix_mmap::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == unix_mmap::MAP_FAILED {
                return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
            }
            Ok(Self {
                ptr: ptr.cast(),
                len,
                _file: file,
            })
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            let _ = unix_mmap::munmap(self.ptr.cast(), self.len);
        }
    }
}

/// Parsed zero-copy `.aegon` archive backed by `mmap`.
pub struct AegonFile {
    pub mmap: MmapFile,
    pub header: FileHeader,
    pub tensors: Vec<TensorEntry>,
    tensor_map: std::collections::HashMap<String, usize>,
    path: PathBuf,
    /// Precomputed `(q2g32_payload_bytes, q2g64_payload_bytes)` for `ArchId::QwenMoE`
    /// (`gate + up + down` unpadded payload size per expert), parsed once at open time.
    moe_expert_payload: Option<(usize, usize)>,
}

impl AegonFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let data = mmap.as_bytes();
        let header = FileHeader::decode(data)?;
        let tbl_start = header.tensor_table_offset as usize;
        let tbl_end = tbl_start + (header.tensor_count as usize) * TENSOR_ENTRY_SIZE;
        if tbl_end > data.len() {
            return Err("tensor table out of bounds".into());
        }
        let mut tensors = Vec::with_capacity(header.tensor_count as usize);
        let mut tensor_map = std::collections::HashMap::with_capacity(header.tensor_count as usize);
        for i in 0..header.tensor_count as usize {
            let off = tbl_start + i * TENSOR_ENTRY_SIZE;
            let arr: &[u8; TENSOR_ENTRY_SIZE] = data[off..off + TENSOR_ENTRY_SIZE].try_into().unwrap();
            let entry = TensorEntry::decode(arr)?;
            tensor_map.insert(entry.name.clone(), i);
            tensors.push(entry);
        }
        let cfg_start = header.config_offset as usize;
        let cfg_end = cfg_start.saturating_add(header.config_len as usize);
        let moe_expert_payload = if header.arch_id == ArchId::QwenMoE && cfg_end <= data.len() {
            crate::config::Qwen4MoeConfig::from_json_bytes(&data[cfg_start..cfg_end])
                .ok()
                .map(|cfg| {
                    let hs = cfg.hidden_size;
                    let inter = cfg.moe_intermediate_size;
                    let g32 = 2 * crate::quant::q2_g32_total_bytes(inter, hs)
                        + crate::quant::q2_g32_total_bytes(hs, inter);
                    let g64 = 2 * crate::quant::q2_g64_total_bytes(inter, hs)
                        + crate::quant::q2_g64_total_bytes(hs, inter);
                    (g32, g64)
                })
        } else {
            None
        };
        Ok(Self {
            mmap,
            header,
            tensors,
            tensor_map,
            path: path.to_path_buf(),
            moe_expert_payload,
        })
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Unpadded `gate + up + down` byte length for one Qwen4 MoE expert of `dtype`,
    /// derived once from the archive's `Qwen4MoeConfig`.
    #[inline]
    pub fn moe_expert_payload_bytes(&self, dtype: DType) -> Option<usize> {
        let (g32, g64) = self.moe_expert_payload?;
        match dtype {
            DType::Q2G32 => Some(g32),
            DType::Q2G64 => Some(g64),
            _ => None,
        }
    }

    /// Returns true if any tensor in the archive carries `TENSOR_FLAG_EXPERT_ALIGN_4K`.
    pub fn has_aligned_4k_experts(&self) -> bool {
        self.tensors.iter().any(|t| t.is_expert_align_4k())
    }

    pub fn config_bytes(&self) -> &[u8] {
        let s = self.header.config_offset as usize;
        let e = s + self.header.config_len as usize;
        &self.mmap.as_bytes()[s..e]
    }

    pub fn tokenizer_bytes(&self) -> &[u8] {
        let s = self.header.tokenizer_offset as usize;
        let e = s + self.header.tokenizer_len as usize;
        &self.mmap.as_bytes()[s..e]
    }

    pub fn tensor(&self, name: &str) -> Result<(&TensorEntry, &[u8]), String> {
        let idx = *self
            .tensor_map
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        let entry = &self.tensors[idx];
        let s = entry.data_offset as usize;
        let e = s + entry.data_size as usize;
        let bytes = self.mmap.as_bytes();
        if e > bytes.len() {
            return Err(format!("tensor '{name}' out of bounds"));
        }
        Ok((entry, &bytes[s..e]))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensor_map.contains_key(name)
    }
}

/// Streaming writer for creating `.aegon` v1 files without holding the full model in RAM.
pub struct AegonWriter {
    file: File,
    arch_id: ArchId,
    config_offset: u64,
    config_len: u64,
    tokenizer_offset: u64,
    tokenizer_len: u64,
    entries: Vec<TensorEntry>,
    cursor: u64,
}

impl AegonWriter {
    pub fn create(path: &Path, arch_id: ArchId, config_json: &[u8], tokenizer_json: &[u8]) -> Result<Self, String> {
        let mut file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        // Reserve 4 KB header
        let zeros = [0u8; HEADER_SIZE];
        file.write_all(&zeros).map_err(|e| e.to_string())?;
        let mut cursor = HEADER_SIZE as u64;

        let config_offset = cursor;
        file.write_all(config_json).map_err(|e| e.to_string())?;
        cursor += config_json.len() as u64;
        cursor = Self::pad_to(&mut file, cursor, DATA_ALIGN)?;

        let tokenizer_offset = cursor;
        file.write_all(tokenizer_json).map_err(|e| e.to_string())?;
        cursor += tokenizer_json.len() as u64;
        cursor = Self::pad_to(&mut file, cursor, DATA_ALIGN)?;

        Ok(Self {
            file,
            arch_id,
            config_offset,
            config_len: config_json.len() as u64,
            tokenizer_offset,
            tokenizer_len: tokenizer_json.len() as u64,
            entries: Vec::new(),
            cursor,
        })
    }

    fn pad_to(file: &mut File, cursor: u64, align: u64) -> Result<u64, String> {
        let target = align_up(cursor, align);
        if target > cursor {
            let pad = vec![0u8; (target - cursor) as usize];
            file.write_all(&pad).map_err(|e| e.to_string())?;
        }
        Ok(target)
    }

    pub fn add_tensor(&mut self, name: &str, dtype: DType, shape: &[u64], data: &[u8]) -> Result<(), String> {
        self.add_tensor_with_flags(name, dtype, shape, 0, data)
    }

    pub fn add_tensor_with_flags(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[u64],
        flags: u32,
        data: &[u8],
    ) -> Result<(), String> {
        validate_tensor_flags(flags)?;
        let align = if (flags & TENSOR_FLAG_EXPERT_ALIGN_4K) != 0 {
            EXPERT_ALIGN
        } else {
            DATA_ALIGN
        };
        self.cursor = Self::pad_to(&mut self.file, self.cursor, align)?;
        let data_offset = self.cursor;
        self.file.write_all(data).map_err(|e| e.to_string())?;
        self.cursor += data.len() as u64;

        let mut sh = [0u64; 4];
        for (i, &d) in shape.iter().take(4).enumerate() {
            sh[i] = d;
        }
        self.entries.push(TensorEntry {
            name: name.to_string(),
            dtype,
            ndim: shape.len() as u32,
            shape: sh,
            data_offset,
            data_size: data.len() as u64,
            flags,
        });
        Ok(())
    }

    /// Stream a large tensor (like 2.8B PLE table) row-by-row without allocating the whole tensor in RAM.
    pub fn begin_streaming_tensor(&mut self, name: &str, dtype: DType, shape: &[u64]) -> Result<usize, String> {
        self.begin_streaming_tensor_with_flags(name, dtype, shape, 0)
    }

    pub fn begin_streaming_tensor_with_flags(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[u64],
        flags: u32,
    ) -> Result<usize, String> {
        validate_tensor_flags(flags)?;
        let align = if (flags & TENSOR_FLAG_EXPERT_ALIGN_4K) != 0 {
            EXPERT_ALIGN
        } else {
            DATA_ALIGN
        };
        self.cursor = Self::pad_to(&mut self.file, self.cursor, align)?;
        let data_offset = self.cursor;
        let mut sh = [0u64; 4];
        for (i, &d) in shape.iter().take(4).enumerate() {
            sh[i] = d;
        }
        let idx = self.entries.len();
        self.entries.push(TensorEntry {
            name: name.to_string(),
            dtype,
            ndim: shape.len() as u32,
            shape: sh,
            data_offset,
            data_size: 0,
            flags,
        });
        Ok(idx)
    }

    pub fn write_tensor_chunk(&mut self, idx: usize, chunk: &[u8]) -> Result<(), String> {
        self.file.write_all(chunk).map_err(|e| e.to_string())?;
        self.cursor += chunk.len() as u64;
        self.entries[idx].data_size += chunk.len() as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), String> {
        self.cursor = Self::pad_to(&mut self.file, self.cursor, DATA_ALIGN)?;
        let tensor_table_offset = self.cursor;
        for entry in &self.entries {
            let encoded = entry.encode();
            self.file.write_all(&encoded).map_err(|e| e.to_string())?;
        }
        let header = FileHeader {
            version: AEGON_VERSION,
            arch_id: self.arch_id,
            config_offset: self.config_offset,
            config_len: self.config_len,
            tokenizer_offset: self.tokenizer_offset,
            tokenizer_len: self.tokenizer_len,
            tensor_table_offset,
            tensor_count: self.entries.len() as u32,
        };
        self.file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        self.file.write_all(&header.encode()).map_err(|e| e.to_string())?;
        self.file.flush().map_err(|e| e.to_string())?;
        Ok(())
    }
}

/// Helper to read a slice of bytes from a file at offset.
pub fn read_exact_at(file: &mut File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    file.read_exact(buf).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_entry_legacy_zero_flags_and_roundtrip() {
        // Legacy entry with bytes [120..128) all zero decodes with flags == 0 and had_log2() == 0
        let mut raw = [0u8; TENSOR_ENTRY_SIZE];
        raw[..7].copy_from_slice(b"l0.gate");
        raw[64..68].copy_from_slice(&(DType::Q4G32 as u32).to_le_bytes());
        raw[68..72].copy_from_slice(&2u32.to_le_bytes());
        raw[72..80].copy_from_slice(&1024u64.to_le_bytes());
        raw[80..88].copy_from_slice(&2560u64.to_le_bytes());
        raw[104..112].copy_from_slice(&4096u64.to_le_bytes());
        raw[112..120].copy_from_slice(&128u64.to_le_bytes());
        assert_eq!(&raw[120..128], &[0u8; 8]);

        let decoded = TensorEntry::decode(&raw).unwrap();
        assert_eq!(decoded.name, "l0.gate");
        assert_eq!(decoded.dtype, DType::Q4G32);
        assert_eq!(decoded.flags, 0);
        assert_eq!(decoded.had_log2(), 0);
        assert_eq!(decoded.encode(), raw);

        // Round-trip valid flags (0, 6, 7, and combinations with EXPERT_ALIGN_4K) and DType::Q2G64 = 7
        assert_eq!(DType::Q2G64 as u32, 7);
        assert_eq!(DType::from_u32(7).unwrap(), DType::Q2G64);
        for &fl in &[
            0u32,
            6u32,
            7u32,
            TENSOR_FLAG_EXPERT_ALIGN_4K,
            TENSOR_FLAG_EXPERT_ALIGN_4K | 6,
            TENSOR_FLAG_EXPERT_ALIGN_4K | 7,
        ] {
            let entry = TensorEntry {
                name: format!("l1.down_{fl}"),
                dtype: DType::Q2G64,
                ndim: 2,
                shape: [2560, 10240, 0, 0],
                data_offset: 8192,
                data_size: 4096,
                flags: fl,
            };
            let enc = entry.encode();
            assert_eq!(u32::from_le_bytes(enc[120..124].try_into().unwrap()), fl);
            assert_eq!(&enc[124..128], &[0u8; 4]);
            let dec = TensorEntry::decode(&enc).unwrap();
            assert_eq!(dec.flags, fl);
            assert_eq!(dec.had_log2(), fl & TENSOR_FLAG_HAD_MASK);
            assert_eq!(dec.is_expert_align_4k(), (fl & TENSOR_FLAG_EXPERT_ALIGN_4K) != 0);
            assert_eq!(dec.dtype, DType::Q2G64);
        }

        // Reject invalid had_log2 and nonzero reserved bits (bit 5+)
        for &bad in &[1u32, 2, 5, 8, 15, 1 << 5, (1 << 5) | 6, 0x8000_0000] {
            let mut bad_raw = raw;
            bad_raw[120..124].copy_from_slice(&bad.to_le_bytes());
            assert!(
                TensorEntry::decode(&bad_raw).is_err(),
                "expected decode failure for flags=0x{bad:08x}"
            );
        }

        // Reject EXPERT_ALIGN_4K with unaligned data_offset or unaligned expert stride
        {
            let bad_off = TensorEntry {
                name: "blk.0.exps_q2g64".into(),
                dtype: DType::Q2G64,
                ndim: 2,
                shape: [2, 4096, 0, 0],
                data_offset: 4096 + 128,
                data_size: 8192,
                flags: TENSOR_FLAG_EXPERT_ALIGN_4K,
            };
            assert!(TensorEntry::decode(&bad_off.encode()).is_err());

            let bad_stride = TensorEntry {
                name: "blk.0.exps_q2g64".into(),
                dtype: DType::Q2G64,
                ndim: 2,
                shape: [2, 2048, 0, 0],
                data_offset: 8192,
                data_size: 4096,
                flags: TENSOR_FLAG_EXPERT_ALIGN_4K,
            };
            assert!(TensorEntry::decode(&bad_stride.encode()).is_err());
        }
    }

    #[test]
    fn aegon_writer_flags_roundtrip() {
        let path = std::env::temp_dir().join(format!(
            "aegon_format_flags_test_{}.aegon",
            std::process::id()
        ));
        let payload = vec![0xABu8; 128];
        let aligned_exp = vec![0xCDu8; 4096];
        {
            let mut wr = AegonWriter::create(&path, ArchId::QwenDense, b"{}", b"").unwrap();
            wr.add_tensor("unrot", DType::Q4G32, &[4, 64], &payload).unwrap();
            wr.add_tensor_with_flags("rot64", DType::Q2G64, &[4, 64], 6, &payload).unwrap();
            let tidx = wr
                .begin_streaming_tensor_with_flags("rot128", DType::Q2G32, &[4, 128], 7)
                .unwrap();
            wr.write_tensor_chunk(tidx, &payload).unwrap();
            let aidx = wr
                .begin_streaming_tensor_with_flags(
                    "blk.0.exps_q2g64",
                    DType::Q2G64,
                    &[2, 4096],
                    TENSOR_FLAG_EXPERT_ALIGN_4K | 6,
                )
                .unwrap();
            wr.write_tensor_chunk(aidx, &aligned_exp).unwrap();
            wr.write_tensor_chunk(aidx, &aligned_exp).unwrap();
            assert!(wr.add_tensor_with_flags("bad", DType::Q2G64, &[4, 64], 5, &payload).is_err());
            wr.finish().unwrap();
        }
        let af = AegonFile::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(af.has_aligned_4k_experts());
        let (e0, b0) = af.tensor("unrot").unwrap();
        assert_eq!(e0.flags, 0);
        assert_eq!(e0.had_log2(), 0);
        assert!(!e0.is_expert_align_4k());
        assert_eq!(b0, payload.as_slice());

        let (e1, b1) = af.tensor("rot64").unwrap();
        assert_eq!(e1.dtype, DType::Q2G64);
        assert_eq!(e1.flags, 6);
        assert_eq!(e1.had_log2(), 6);
        assert_eq!(b1, payload.as_slice());

        let (e2, b2) = af.tensor("rot128").unwrap();
        assert_eq!(e2.dtype, DType::Q2G32);
        assert_eq!(e2.flags, 7);
        assert_eq!(e2.had_log2(), 7);
        assert_eq!(b2, payload.as_slice());

        let (e3, b3) = af.tensor("blk.0.exps_q2g64").unwrap();
        assert_eq!(e3.dtype, DType::Q2G64);
        assert_eq!(e3.had_log2(), 6);
        assert!(e3.is_expert_align_4k());
        assert_eq!(e3.data_offset % EXPERT_ALIGN, 0);
        assert_eq!(e3.data_size, 8192);
        assert_eq!(b3.len(), 8192);
    }
}
