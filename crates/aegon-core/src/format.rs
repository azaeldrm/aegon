//! `.aegon` v1 zero-copy mmap container format.
//!
//! Layout:
//! - Bytes [0..4096): FileHeader (little-endian, 4KB aligned)
//! - Tensor table: `tensor_count` * 128-byte `TensorEntry`
//! - Config JSON + Tokenizer JSON blobs (128-byte aligned)
//! - Tensor payload region: every tensor starts on a 128-byte boundary for direct HVX/NEON/Vulkan loads.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const AEGON_MAGIC: [u8; 8] = *b"AEGON\0\x01\0";
pub const AEGON_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 4096;
pub const TENSOR_ENTRY_SIZE: usize = 128;
pub const DATA_ALIGN: u64 = 128;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchId {
    Gemma4Text = 1,
    QwenDense = 2,
    QwenMoE = 3,
}

impl ArchId {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            1 => Ok(Self::Gemma4Text),
            2 => Ok(Self::QwenDense),
            3 => Ok(Self::QwenMoE),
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
            _ => Err(format!("unknown DType {v}")),
        }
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
}

impl TensorEntry {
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
        Ok(Self {
            name,
            dtype,
            ndim,
            shape,
            data_offset,
            data_size,
        })
    }
}

#[inline]
pub const fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

impl FileHeader {
    pub fn encode(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..8].copy_from_slice(&AEGON_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&(self.arch_id as u32).to_le_bytes());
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
        let arch_id = ArchId::from_u32(u32::from_le_bytes(buf[12..16].try_into().unwrap()))?;
        let config_offset = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let config_len = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let tokenizer_offset = u64::from_le_bytes(buf[32..40].try_into().unwrap());
        let tokenizer_len = u64::from_le_bytes(buf[40..48].try_into().unwrap());
        let tensor_table_offset = u64::from_le_bytes(buf[48..56].try_into().unwrap());
        let tensor_count = u32::from_le_bytes(buf[56..60].try_into().unwrap());
        Ok(Self {
            version,
            arch_id,
            config_offset,
            config_len,
            tokenizer_offset,
            tokenizer_len,
            tensor_table_offset,
            tensor_count,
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
        Ok(Self {
            mmap,
            header,
            tensors,
            tensor_map,
        })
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
        self.cursor = Self::pad_to(&mut self.file, self.cursor, DATA_ALIGN)?;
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
        });
        Ok(())
    }

    /// Stream a large tensor (like 2.8B PLE table) row-by-row without allocating the whole tensor in RAM.
    pub fn begin_streaming_tensor(&mut self, name: &str, dtype: DType, shape: &[u64]) -> Result<usize, String> {
        self.cursor = Self::pad_to(&mut self.file, self.cursor, DATA_ALIGN)?;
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
