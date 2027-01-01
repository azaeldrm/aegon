use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const AEGON_MAGIC: [u8; 8] = *b"AEGON\0\x01\0";
pub const AEGON_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 4096;
pub const TENSOR_ENTRY_SIZE: usize = 128;
pub const DATA_ALIGN: u64 = 128;
pub const EXPERT_ALIGN: u64 = 4096;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchId {
    Gemma4Text = 1,
    QwenDense = 2,
    QwenMoE = 3,
    GqaDense = 4,
    Dory2 = 5,
}

impl ArchId {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            1 => Ok(Self::Gemma4Text),
            2 => Ok(Self::QwenDense),
            3 => Ok(Self::QwenMoE),
            4 => Ok(Self::GqaDense),
            5 => Ok(Self::Dory2),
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
    Q8G32 = 3,
    Q4G32 = 4,
    Q2G32 = 5,
    Q3G32 = 6,
    Q2G64 = 7,
    U16 = 8,
    Fitq = 9,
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
            8 => Ok(Self::U16),
            9 => Ok(Self::Fitq),
            _ => Err(format!("unknown DType {v}")),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertDType {
    Q2G64 = 0,
    Q2G32 = 1,
    Q3G32 = 2,
    Q4G32 = 3,
}

impl ExpertDType {
    pub const ALL: [Self; 4] = [Self::Q2G64, Self::Q2G32, Self::Q3G32, Self::Q4G32];

    #[inline]
    pub const fn from_fmt_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::Q2G64),
            1 => Some(Self::Q2G32),
            2 => Some(Self::Q3G32),
            3 => Some(Self::Q4G32),
            _ => None,
        }
    }

    #[inline]
    pub const fn fmt_id(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn dtype(self) -> DType {
        match self {
            Self::Q2G64 => DType::Q2G64,
            Self::Q2G32 => DType::Q2G32,
            Self::Q3G32 => DType::Q3G32,
            Self::Q4G32 => DType::Q4G32,
        }
    }

    #[inline]
    pub const fn tensor_suffix(self) -> &'static str {
        match self {
            Self::Q2G64 => "exps_q2g64",
            Self::Q2G32 => "exps_q2g32",
            Self::Q3G32 => "exps_q3g32",
            Self::Q4G32 => "exps_q4g32",
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Q2G64 => "Q2_G64",
            Self::Q2G32 => "Q2_G32",
            Self::Q3G32 => "Q3_G32",
            Self::Q4G32 => "Q4_G32",
        }
    }

    #[inline]
    pub fn tensor_name(self, layer: usize) -> String {
        format!("blk.{layer}.{}", self.tensor_suffix())
    }

    #[inline]
    pub fn matrix_bytes(self, rows: usize, cols: usize) -> usize {
        match self {
            Self::Q2G64 => crate::quant::q2_g64_total_bytes(rows, cols),
            Self::Q2G32 => crate::quant::q2_g32_total_bytes(rows, cols),
            Self::Q3G32 => crate::quant::q3_g32_total_bytes(rows, cols),
            Self::Q4G32 => crate::quant::q4_g32_total_bytes(rows, cols),
        }
    }

    #[inline]
    pub fn gate_bytes(self, hs: usize, inter: usize) -> usize {
        self.matrix_bytes(inter, hs)
    }

    #[inline]
    pub fn down_bytes(self, hs: usize, inter: usize) -> usize {
        self.matrix_bytes(hs, inter)
    }

    #[inline]
    pub fn record_bytes(self, hs: usize, inter: usize) -> usize {
        2 * self.matrix_bytes(inter, hs) + self.matrix_bytes(hs, inter)
    }
}

pub const EXPS_MAP_MAX_LOCAL_IDX: usize = 0x3FFF;

#[inline]
pub fn encode_expert_map_entry(dtype: ExpertDType, local_idx: usize) -> Result<u16, String> {
    if local_idx > EXPS_MAP_MAX_LOCAL_IDX {
        return Err(format!(
            "expert map local_idx {local_idx} exceeds 14-bit limit {EXPS_MAP_MAX_LOCAL_IDX}"
        ));
    }
    Ok(((dtype.fmt_id() as u16) << 14) | (local_idx as u16))
}

#[inline]
pub fn decode_expert_map_entry(entry: u16) -> (ExpertDType, usize) {
    let fmt_id = (entry >> 14) as u8;
    let local_idx = (entry & 0x3FFF) as usize;
    let dtype = ExpertDType::from_fmt_id(fmt_id).expect("2-bit fmt_id is always 0..=3");
    (dtype, local_idx)
}

pub const TENSOR_FLAG_HAD_MASK: u32 = 0x0f;
pub const TENSOR_FLAG_EXPERT_ALIGN_4K: u32 = 1 << 4;
pub const TENSOR_FLAG_VALID_MASK: u32 = TENSOR_FLAG_HAD_MASK | TENSOR_FLAG_EXPERT_ALIGN_4K;

pub const FITQ_LAYER_DIR_MAGIC: u32 = 0x4649_5444;
pub const FITQ_LAYER_DIR_VERSION: u32 = 1;
pub const FITQ_LAYER_DIR_HEADER_BYTES: usize = 16;
pub const FITQ_LAYER_DIR_ENTRY_BYTES: usize = 16;

pub fn encode_fitq_layer_dir(entries: &[(u64, u32, u32)]) -> Vec<u8> {
    let raw_bytes = FITQ_LAYER_DIR_HEADER_BYTES + entries.len() * FITQ_LAYER_DIR_ENTRY_BYTES;
    let total_bytes = align_up(raw_bytes as u64, EXPERT_ALIGN) as usize;
    let mut out = vec![0u8; total_bytes];
    out[0..4].copy_from_slice(&FITQ_LAYER_DIR_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&FITQ_LAYER_DIR_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    out[12..16].copy_from_slice(&0u32.to_le_bytes());
    for (i, &(rel_offset, payload_len, padded_len)) in entries.iter().enumerate() {
        let off = FITQ_LAYER_DIR_HEADER_BYTES + i * FITQ_LAYER_DIR_ENTRY_BYTES;
        out[off..off + 8].copy_from_slice(&rel_offset.to_le_bytes());
        out[off + 8..off + 12].copy_from_slice(&payload_len.to_le_bytes());
        out[off + 12..off + 16].copy_from_slice(&padded_len.to_le_bytes());
    }
    out
}

const _: () = {
    assert!(DATA_ALIGN.is_power_of_two(), "DATA_ALIGN must be a power of two for align_up");
    assert!(EXPERT_ALIGN.is_power_of_two(), "EXPERT_ALIGN must be a power of two for align_up");
    assert!(EXPERT_ALIGN.is_multiple_of(DATA_ALIGN), "EXPERT_ALIGN must be a multiple of DATA_ALIGN");
    assert!(
        (HEADER_SIZE as u64).is_multiple_of(EXPERT_ALIGN),
        "HEADER_SIZE must be 4 KiB aligned so payload offsets start aligned"
    );
    assert!(
        (TENSOR_ENTRY_SIZE as u64).is_multiple_of(DATA_ALIGN),
        "TENSOR_ENTRY_SIZE must be 128-byte aligned"
    );
    assert!(
        (TENSOR_FLAG_HAD_MASK & TENSOR_FLAG_EXPERT_ALIGN_4K) == 0,
        "TensorEntry flag bitfields must not overlap"
    );
    assert!(
        ((3u16 << 14) | (EXPS_MAP_MAX_LOCAL_IDX as u16)) == u16::MAX
            && ((3u16 << 14) & (EXPS_MAP_MAX_LOCAL_IDX as u16)) == 0,
        "blk.L.exps_map must partition u16 into disjoint 2-bit fmt_id and 14-bit local_idx"
    );
    let mut i = 0;
    while i < ExpertDType::ALL.len() {
        let dt = ExpertDType::ALL[i];
        assert!(dt.fmt_id() <= 3, "ExpertDType fmt_id must fit in 2 bits");
        assert!(
            matches!(ExpertDType::from_fmt_id(dt.fmt_id()), Some(d) if d as u8 == dt as u8),
            "ExpertDType::from_fmt_id must invert fmt_id"
        );
        i += 1;
    }
};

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
    #[inline]
    pub fn had_log2(&self) -> u32 {
        self.flags & TENSOR_FLAG_HAD_MASK
    }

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
        if ndim > 4 {
            return Err(format!("tensor '{name}': invalid ndim {ndim} (max 4)"));
        }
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
            if ndim == 2
                && (name.ends_with(".exps_q2g64")
                    || name.ends_with(".exps_q2g32")
                    || name.ends_with(".exps_q3g32")
                    || name.ends_with(".exps_q4g32")
                    || name.ends_with(".exps_fitq"))
            {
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
            if ndim == 1 && name.ends_with(".exps_fitq") && shape[0] != data_size {
                return Err(format!(
                    "tensor '{name}': 1D data_size {data_size} != shape[0] ({})",
                    shape[0]
                ));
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

#[derive(Debug, Clone, Copy)]
pub(crate) struct ExpertSlot {
    pub dtype: ExpertDType,
    pub file_offset: u64,
    pub payload_len: usize,
    pub padded_len: usize,
    pub aligned_4k: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct LayerExpertTable {
    pub had_log2: u32,
    pub slots: Vec<ExpertSlot>,
}

#[derive(Debug, Clone)]
pub(crate) struct FitqExpertSlot {
    pub header: crate::fitq::FitqExpertHeader,
    pub file_offset: u64,
    pub payload_len: usize,
    pub padded_len: usize,
    pub aligned_4k: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct LayerFitqTable {
    pub slots: Vec<FitqExpertSlot>,
    pub shared_gu_in: bool,
}

pub struct AegonFile {
    pub mmap: MmapFile,
    pub header: FileHeader,
    pub tensors: Vec<TensorEntry>,
    tensor_map: std::collections::HashMap<String, usize>,
    path: PathBuf,
    moe_expert_dims: Option<(usize, usize)>,
    pub(crate) moe_experts: std::collections::HashMap<usize, LayerExpertTable>,
    pub(crate) fitq_experts: std::collections::HashMap<usize, LayerFitqTable>,
    pub(crate) max_expert_bytes: usize,
    pub(crate) max_expert_padded_bytes: usize,
}

fn parse_blk_fitq_name(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    if suffix != "exps_fitq" {
        return None;
    }
    layer_str.parse::<usize>().ok()
}

struct MoeCfgCheck {
    num_experts: usize,
    hidden_size: usize,
    expert_inter: usize,
    first_moe_layer: usize,
    num_hidden_layers: usize,
}

fn build_fitq_expert_index(
    cfg_check: Option<&MoeCfgCheck>,
    non_moe_model: bool,
    data: &[u8],
    tensors: &[TensorEntry],
    legacy_experts: &std::collections::HashMap<usize, LayerExpertTable>,
) -> Result<(std::collections::HashMap<usize, LayerFitqTable>, usize, usize), String> {
    let moe_expert_dims = cfg_check.map(|c| (c.hidden_size, c.expert_inter));
    let moe_num_experts = cfg_check.map(|c| c.num_experts);
    let file_len = data.len() as u64;
    let mut out = std::collections::HashMap::new();
    let mut max_bytes = 0usize;
    let mut max_padded = 0usize;
    for entry in tensors {
        let Some(layer) = parse_blk_fitq_name(&entry.name) else {
            continue;
        };
        if non_moe_model {
            return Err(format!(
                "non-MoE archive cannot contain blk.{layer}.exps_fitq"
            ));
        }
        if let Some(cc) = cfg_check
            && (layer < cc.first_moe_layer || layer >= cc.num_hidden_layers)
        {
            return Err(format!(
                "layer {layer} has blk.{layer}.exps_fitq outside MoE layer range {}..{}",
                cc.first_moe_layer, cc.num_hidden_layers
            ));
        }
        if legacy_experts.contains_key(&layer) {
            return Err(format!(
                "layer {layer} has both legacy blk.{layer}.exps_* and blk.{layer}.exps_fitq"
            ));
        }
        if entry.dtype != DType::Fitq {
            return Err(format!(
                "tensor '{}' has dtype {:?}, expected Fitq",
                entry.name, entry.dtype
            ));
        }
        let end = entry
            .data_offset
            .checked_add(entry.data_size)
            .ok_or_else(|| format!("tensor '{}': offset overflow", entry.name))?;
        if end > file_len {
            return Err(format!("tensor '{}' out of bounds", entry.name));
        }
        let slots = if entry.ndim == 1 {
            if !entry.is_expert_align_4k() {
                return Err(format!(
                    "tensor '{}' 1D layout requires TENSOR_FLAG_EXPERT_ALIGN_4K",
                    entry.name
                ));
            }
            if entry.shape[0] != entry.data_size {
                return Err(format!(
                    "tensor '{}' 1D shape[0] {} != data_size {}",
                    entry.name, entry.shape[0], entry.data_size
                ));
            }
            if entry.data_size < FITQ_LAYER_DIR_HEADER_BYTES as u64 {
                return Err(format!(
                    "tensor '{}' too small for FITQ layer directory header",
                    entry.name
                ));
            }
            let base = entry.data_offset as usize;
            let magic = u32::from_le_bytes(data[base..base + 4].try_into().unwrap());
            let version = u32::from_le_bytes(data[base + 4..base + 8].try_into().unwrap());
            let num_experts = u32::from_le_bytes(data[base + 8..base + 12].try_into().unwrap()) as usize;
            let flags = u32::from_le_bytes(data[base + 12..base + 16].try_into().unwrap());
            if magic != FITQ_LAYER_DIR_MAGIC {
                return Err(format!(
                    "tensor '{}': bad FITQ layer dir magic 0x{magic:08x}",
                    entry.name
                ));
            }
            if version != FITQ_LAYER_DIR_VERSION {
                return Err(format!(
                    "tensor '{}': unsupported FITQ layer dir version {version}",
                    entry.name
                ));
            }
            if num_experts == 0 {
                return Err(format!(
                    "tensor '{}': FITQ layer directory has 0 experts",
                    entry.name
                ));
            }
            if flags != 0 {
                return Err(format!(
                    "tensor '{}': unsupported FITQ layer dir flags 0x{flags:x}",
                    entry.name
                ));
            }
            if let Some(exp_n) = moe_num_experts
                && num_experts != exp_n
            {
                return Err(format!(
                    "tensor '{}': num_experts {num_experts} != config {exp_n}",
                    entry.name
                ));
            }
            let dir_raw = FITQ_LAYER_DIR_HEADER_BYTES
                .checked_add(
                    num_experts
                        .checked_mul(FITQ_LAYER_DIR_ENTRY_BYTES)
                        .ok_or_else(|| format!("tensor '{}': dir size overflow", entry.name))?,
                )
                .ok_or_else(|| format!("tensor '{}': dir size overflow", entry.name))?;
            let dir_bytes = align_up(dir_raw as u64, EXPERT_ALIGN);
            if dir_bytes > entry.data_size {
                return Err(format!(
                    "tensor '{}': FITQ dir size {dir_bytes} exceeds data_size {}",
                    entry.name, entry.data_size
                ));
            }
            let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(num_experts);
            let mut slots = Vec::with_capacity(num_experts);
            for eid in 0..num_experts {
                let eo = base + FITQ_LAYER_DIR_HEADER_BYTES + eid * FITQ_LAYER_DIR_ENTRY_BYTES;
                let rel_offset = u64::from_le_bytes(data[eo..eo + 8].try_into().unwrap());
                let payload_len = u32::from_le_bytes(data[eo + 8..eo + 12].try_into().unwrap()) as usize;
                let padded_len = u32::from_le_bytes(data[eo + 12..eo + 16].try_into().unwrap()) as usize;
                if rel_offset < dir_bytes || !rel_offset.is_multiple_of(EXPERT_ALIGN) {
                    return Err(format!(
                        "tensor '{}': expert {eid} rel_offset {rel_offset} invalid (dir_bytes={dir_bytes})",
                        entry.name
                    ));
                }
                if payload_len < crate::fitq::FITQ_EXPERT_HEADER_BYTES || payload_len > padded_len {
                    return Err(format!(
                        "tensor '{}': expert {eid} invalid len payload={payload_len} padded={padded_len}",
                        entry.name
                    ));
                }
                if !(padded_len as u64).is_multiple_of(EXPERT_ALIGN) {
                    return Err(format!(
                        "tensor '{}': expert {eid} padded_len {padded_len} not 4096-aligned",
                        entry.name
                    ));
                }
                let rel_end = rel_offset
                    .checked_add(padded_len as u64)
                    .ok_or_else(|| format!("tensor '{}': expert {eid} offset overflow", entry.name))?;
                if rel_end > entry.data_size {
                    return Err(format!(
                        "tensor '{}': expert {eid} [{rel_offset}..{rel_end}) out of bounds (data_size={})",
                        entry.name, entry.data_size
                    ));
                }
                intervals.push((rel_offset, rel_end));
                let file_offset = entry.data_offset + rel_offset;
                let abs_start = file_offset as usize;
                let hdr = crate::fitq::FitqExpertHeader::from_bytes(
                    &data[abs_start..abs_start + payload_len],
                )?;
                if let Some((hs, inter)) = moe_expert_dims {
                    hdr.validate_against_dims(hs, inter)?;
                }
                max_bytes = max_bytes.max(payload_len);
                max_padded = max_padded.max(padded_len);
                let aligned_4k =
                    file_offset.is_multiple_of(EXPERT_ALIGN) && (padded_len as u64).is_multiple_of(EXPERT_ALIGN);
                slots.push(FitqExpertSlot {
                    header: hdr,
                    file_offset,
                    payload_len,
                    padded_len,
                    aligned_4k,
                });
            }
            intervals.sort_unstable();
            for pair in intervals.windows(2) {
                if pair[0].1 > pair[1].0 {
                    return Err(format!(
                        "tensor '{}': overlapping FITQ expert regions [{}, {}) and [{}, {})",
                        entry.name, pair[0].0, pair[0].1, pair[1].0, pair[1].1
                    ));
                }
            }
            slots
        } else if entry.ndim == 2 {
            let n_rows = usize::try_from(entry.shape[0])
                .map_err(|_| format!("tensor '{}': row count overflow", entry.name))?;
            let stride = usize::try_from(entry.shape[1])
                .map_err(|_| format!("tensor '{}': stride overflow", entry.name))?;
            if n_rows == 0 || stride < crate::fitq::FITQ_EXPERT_HEADER_BYTES {
                return Err(format!(
                    "tensor '{}' invalid shape [{n_rows}, {stride}]",
                    entry.name
                ));
            }
            if let Some(exp_n) = moe_num_experts
                && n_rows != exp_n
            {
                return Err(format!(
                    "tensor '{}': num_experts {n_rows} != config {exp_n}",
                    entry.name
                ));
            }
            let expected_bytes = (n_rows as u64)
                .checked_mul(stride as u64)
                .ok_or_else(|| format!("tensor '{}': size overflow", entry.name))?;
            if entry.data_size != expected_bytes {
                return Err(format!(
                    "tensor '{}' data_size {} != shape product {}",
                    entry.name, entry.data_size, expected_bytes
                ));
            }
            let mut slots = Vec::with_capacity(n_rows);
            for eid in 0..n_rows {
                let file_offset = entry.data_offset + (eid as u64) * (stride as u64);
                let s = file_offset as usize;
                let hdr = crate::fitq::FitqExpertHeader::from_bytes(&data[s..s + stride])?;
                if let Some((hs, inter)) = moe_expert_dims {
                    hdr.validate_against_dims(hs, inter)?;
                }
                let aligned_4k =
                    file_offset.is_multiple_of(EXPERT_ALIGN) && (stride as u64).is_multiple_of(EXPERT_ALIGN);
                max_bytes = max_bytes.max(stride);
                max_padded = max_padded.max(stride);
                slots.push(FitqExpertSlot {
                    header: hdr,
                    file_offset,
                    payload_len: stride,
                    padded_len: stride,
                    aligned_4k,
                });
            }
            slots
        } else {
            return Err(format!(
                "tensor '{}' must be 1D or 2D, got ndim={}",
                entry.name, entry.ndim
            ));
        };

        let shared_gu_in = if let Some(first) = slots.first() {
            let ri = first.header.gu_rot_in;
            if ri <= 1 {
                false
            } else {
                let sign_bytes_len = (first.header.hs as usize).div_ceil(32) * 4;
                let f_off = first.file_offset as usize + first.header.gu_in_signs_off_w as usize * 4;
                let ref_signs = &data[f_off..f_off + sign_bytes_len];
                slots.iter().skip(1).all(|sl| {
                    if sl.header.gu_rot_in != ri {
                        return false;
                    }
                    let off = sl.file_offset as usize + sl.header.gu_in_signs_off_w as usize * 4;
                    &data[off..off + sign_bytes_len] == ref_signs
                })
            }
        } else {
            false
        };
        if out.insert(layer, LayerFitqTable { slots, shared_gu_in }).is_some() {
            return Err(format!("duplicate FITQ expert tensor for layer {layer}"));
        }
    }
    Ok((out, max_bytes, max_padded))
}

fn parse_blk_exps_name(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let layer = layer_str.parse::<usize>().ok()?;
    match suffix {
        "exps_q2g64" | "exps_q2g32" | "exps_q3g32" | "exps_q4g32" | "exps_map" => Some((layer, suffix)),
        _ => None,
    }
}

fn build_moe_expert_index(
    header: &FileHeader,
    data: &[u8],
    tensors: &[TensorEntry],
) -> Result<
    (
        Option<MoeCfgCheck>,
        bool,
        std::collections::HashMap<usize, LayerExpertTable>,
        usize,
        usize,
    ),
    String,
> {
    let mut dense_gqa_without_moe = false;
    let cfg_check: Option<MoeCfgCheck> = if header.config_len > 2
        && (header.config_offset as usize).saturating_add(header.config_len as usize) <= data.len()
    {
        let s = header.config_offset as usize;
        let e = s + header.config_len as usize;
        match header.arch_id {
            ArchId::QwenMoE => crate::config::Qwen4MoeConfig::from_json_bytes(&data[s..e])
                .ok()
                .map(|c| MoeCfgCheck {
                    num_experts: c.num_experts,
                    hidden_size: c.hidden_size,
                    expert_inter: c.moe_intermediate_size,
                    first_moe_layer: 0,
                    num_hidden_layers: c.num_hidden_layers,
                }),
            ArchId::GqaDense => match crate::config::Qwen35Config::from_json_bytes(&data[s..e]) {
                Ok(c) => match c.moe {
                    Some(m) => Some(MoeCfgCheck {
                        num_experts: m.num_experts,
                        hidden_size: c.hidden_size,
                        expert_inter: m.expert_intermediate,
                        first_moe_layer: m.first_moe_layer,
                        num_hidden_layers: c.num_hidden_layers,
                    }),
                    None => {
                        dense_gqa_without_moe = true;
                        None
                    }
                },
                Err(_) => None,
            },
            _ => None,
        }
    } else {
        None
    };

    #[derive(Default)]
    struct RawLayer {
        fmts: [Option<usize>; 4],
        map_idx: Option<usize>,
    }
    let mut raw_layers: std::collections::BTreeMap<usize, RawLayer> = std::collections::BTreeMap::new();
    for (idx, entry) in tensors.iter().enumerate() {
        let Some((layer, suffix)) = parse_blk_exps_name(&entry.name) else {
            continue;
        };
        let rl = raw_layers.entry(layer).or_default();
        match suffix {
            "exps_q2g64" => rl.fmts[ExpertDType::Q2G64 as usize] = Some(idx),
            "exps_q2g32" => rl.fmts[ExpertDType::Q2G32 as usize] = Some(idx),
            "exps_q3g32" => rl.fmts[ExpertDType::Q3G32 as usize] = Some(idx),
            "exps_q4g32" => rl.fmts[ExpertDType::Q4G32 as usize] = Some(idx),
            "exps_map" => rl.map_idx = Some(idx),
            _ => {}
        }
    }
    if raw_layers.is_empty() {
        return Ok((
            cfg_check,
            dense_gqa_without_moe,
            std::collections::HashMap::new(),
            0,
            0,
        ));
    }
    if dense_gqa_without_moe {
        return Err("GqaDense archive without cfg.moe cannot contain blk.L.exps_* tensors".into());
    }

    let file_len = data.len() as u64;
    let mut result = std::collections::HashMap::with_capacity(raw_layers.len());
    let mut max_expert_bytes = 0usize;
    let mut max_expert_padded_bytes = 0usize;

    for (layer, rl) in raw_layers {
        if let Some(ref cc) = cfg_check
            && (layer < cc.first_moe_layer || layer >= cc.num_hidden_layers)
        {
            return Err(format!(
                "layer {layer} has blk.{layer}.exps_* tensors outside MoE layer range {}..{}",
                cc.first_moe_layer, cc.num_hidden_layers
            ));
        }
        let mut present: [Option<(usize, usize, usize, u64)>; 4] = [None; 4];
        let mut present_count = 0usize;
        let mut total_rows = 0usize;
        let mut layer_had: Option<u32> = None;

        for fmt in ExpertDType::ALL {
            let Some(tidx) = rl.fmts[fmt as usize] else {
                continue;
            };
            let entry = &tensors[tidx];
            if entry.dtype != fmt.dtype() {
                return Err(format!(
                    "tensor '{}' has dtype {:?}, expected {:?}",
                    entry.name,
                    entry.dtype,
                    fmt.dtype()
                ));
            }
            if entry.ndim != 2 {
                return Err(format!(
                    "tensor '{}' must be 2D [n_experts, stride], got ndim={}",
                    entry.name, entry.ndim
                ));
            }
            let n_rows = usize::try_from(entry.shape[0])
                .map_err(|_| format!("tensor '{}': row count overflow", entry.name))?;
            let stride = usize::try_from(entry.shape[1])
                .map_err(|_| format!("tensor '{}': stride overflow", entry.name))?;
            if n_rows == 0 || stride == 0 {
                return Err(format!(
                    "tensor '{}' has empty shape [{n_rows}, {stride}]",
                    entry.name
                ));
            }
            let expected_bytes = (n_rows as u64)
                .checked_mul(stride as u64)
                .ok_or_else(|| format!("tensor '{}': size overflow", entry.name))?;
            if entry.data_size != expected_bytes {
                return Err(format!(
                    "tensor '{}' data_size {} != shape product {}",
                    entry.name, entry.data_size, expected_bytes
                ));
            }
            let end = entry
                .data_offset
                .checked_add(entry.data_size)
                .ok_or_else(|| format!("tensor '{}': offset overflow", entry.name))?;
            if end > file_len {
                return Err(format!("tensor '{}' out of bounds", entry.name));
            }
            let payload_len = if let Some(ref cc) = cfg_check {
                let (hs, inter) = (cc.hidden_size, cc.expert_inter);
                let exact = fmt.record_bytes(hs, inter);
                if stride < exact {
                    return Err(format!(
                        "tensor '{}' stride {stride} < required {exact} for hs={hs}, inter={inter}",
                        entry.name
                    ));
                }
                if entry.is_expert_align_4k() {
                    exact
                } else {
                    stride
                }
            } else {
                stride
            };
            let h = entry.had_log2();
            if let Some(prev_h) = layer_had {
                if h != prev_h {
                    return Err(format!(
                        "layer {layer} expert tensor '{}' had_log2={h} mismatches layer had_log2={prev_h}",
                        entry.name
                    ));
                }
            } else {
                layer_had = Some(h);
            }
            max_expert_bytes = max_expert_bytes.max(payload_len);
            max_expert_padded_bytes = max_expert_padded_bytes.max(stride);
            present[fmt as usize] = Some((n_rows, payload_len, stride, entry.data_offset));
            present_count += 1;
            total_rows = total_rows
                .checked_add(n_rows)
                .ok_or_else(|| format!("layer {layer}: expert row count overflow"))?;
        }

        if present_count == 0 {
            return Err(format!(
                "layer {layer} has blk.{layer}.exps_map but no expert weight tensors"
            ));
        }
        let had_log2 = layer_had.unwrap_or(0);

        let slots = if let Some(map_tidx) = rl.map_idx {
            let map_entry = &tensors[map_tidx];
            if map_entry.dtype != DType::U16 {
                return Err(format!(
                    "tensor '{}' must have dtype U16, got {:?}",
                    map_entry.name, map_entry.dtype
                ));
            }
            if map_entry.flags != 0 {
                return Err(format!(
                    "tensor '{}' must have flags == 0, got 0x{:x}",
                    map_entry.name, map_entry.flags
                ));
            }
            if map_entry.ndim != 1 {
                return Err(format!(
                    "tensor '{}' must be 1D [num_experts], got ndim={}",
                    map_entry.name, map_entry.ndim
                ));
            }
            let map_len = usize::try_from(map_entry.shape[0])
                .map_err(|_| format!("tensor '{}': length overflow", map_entry.name))?;
            if map_len == 0 {
                return Err(format!("tensor '{}' is empty", map_entry.name));
            }
            let expected_map_bytes = (map_len as u64)
                .checked_mul(2)
                .ok_or_else(|| format!("tensor '{}': byte size overflow", map_entry.name))?;
            if map_entry.data_size != expected_map_bytes {
                return Err(format!(
                    "tensor '{}' data_size {} != expected {}",
                    map_entry.name, map_entry.data_size, expected_map_bytes
                ));
            }
            let map_end = map_entry
                .data_offset
                .checked_add(map_entry.data_size)
                .ok_or_else(|| format!("tensor '{}': offset overflow", map_entry.name))?;
            if map_end > file_len {
                return Err(format!("tensor '{}' out of bounds", map_entry.name));
            }
            if let Some(ref cc) = cfg_check
                && map_len != cc.num_experts
            {
                return Err(format!(
                    "tensor '{}' length {map_len} != config num_experts {}",
                    map_entry.name, cc.num_experts
                ));
            }
            if total_rows != map_len {
                return Err(format!(
                    "layer {layer}: blk.{layer}.exps_map length {map_len} != sum of expert tensor rows {total_rows}"
                ));
            }

            let map_bytes = &data[map_entry.data_offset as usize..map_end as usize];
            let mut seen: [Vec<bool>; 4] = std::array::from_fn(|fi| {
                present[fi].map(|(n, _, _, _)| vec![false; n]).unwrap_or_default()
            });
            let mut slots = Vec::with_capacity(map_len);
            for eid in 0..map_len {
                let raw = u16::from_le_bytes([map_bytes[eid * 2], map_bytes[eid * 2 + 1]]);
                let (fmt, local_idx) = decode_expert_map_entry(raw);
                let Some((n_rows, payload_len, stride, base_off)) = present[fmt as usize] else {
                    return Err(format!(
                        "blk.{layer}.exps_map[{eid}] references absent format {:?}",
                        fmt
                    ));
                };
                if local_idx >= n_rows {
                    return Err(format!(
                        "blk.{layer}.exps_map[{eid}] local_idx {local_idx} out of range for {:?} ({n_rows} rows)",
                        fmt
                    ));
                }
                if seen[fmt as usize][local_idx] {
                    return Err(format!(
                        "blk.{layer}.exps_map[{eid}] duplicates ({:?}, local_idx={local_idx})",
                        fmt
                    ));
                }
                seen[fmt as usize][local_idx] = true;
                let file_offset = base_off + (local_idx as u64) * (stride as u64);
                let aligned_4k =
                    file_offset.is_multiple_of(EXPERT_ALIGN) && (stride as u64).is_multiple_of(EXPERT_ALIGN);
                slots.push(ExpertSlot {
                    dtype: fmt,
                    file_offset,
                    payload_len,
                    padded_len: stride,
                    aligned_4k,
                });
            }
            slots
        } else {
            if present_count != 1 {
                return Err(format!(
                    "layer {layer} has {present_count} expert tensors but is missing blk.{layer}.exps_map"
                ));
            }
            let (fmt, (n_rows, payload_len, stride, base_off)) = ExpertDType::ALL
                .into_iter()
                .find_map(|f| present[f as usize].map(|info| (f, info)))
                .unwrap();
            if let Some(ref cc) = cfg_check
                && n_rows != cc.num_experts
            {
                return Err(format!(
                    "layer {layer} homogeneous expert tensor '{}' has {n_rows} rows != config num_experts {}",
                    fmt.tensor_name(layer), cc.num_experts
                ));
            }
            (0..n_rows)
                .map(|eid| {
                    let file_offset = base_off + (eid as u64) * (stride as u64);
                    let aligned_4k =
                        file_offset.is_multiple_of(EXPERT_ALIGN) && (stride as u64).is_multiple_of(EXPERT_ALIGN);
                    ExpertSlot {
                        dtype: fmt,
                        file_offset,
                        payload_len,
                        padded_len: stride,
                        aligned_4k,
                    }
                })
                .collect()
        };

        result.insert(layer, LayerExpertTable { had_log2, slots });
    }

    Ok((
        cfg_check,
        dense_gqa_without_moe,
        result,
        max_expert_bytes,
        max_expert_padded_bytes,
    ))
}

impl AegonFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let data = mmap.as_bytes();
        let header = FileHeader::decode(data)?;
        let check_range = |label: &str, offset: u64, len: u64| -> Result<(usize, usize), String> {
            let s = usize::try_from(offset).map_err(|_| format!("{label} offset overflow"))?;
            let l = usize::try_from(len).map_err(|_| format!("{label} length overflow"))?;
            let e = s
                .checked_add(l)
                .ok_or_else(|| format!("{label} range overflow"))?;
            if e > data.len() {
                return Err(format!("{label} out of bounds"));
            }
            Ok((s, e))
        };
        check_range("config", header.config_offset, header.config_len)?;
        check_range("tokenizer", header.tokenizer_offset, header.tokenizer_len)?;
        let tbl_bytes = (header.tensor_count as u64)
            .checked_mul(TENSOR_ENTRY_SIZE as u64)
            .ok_or_else(|| "tensor table size overflow".to_string())?;
        let (tbl_start, _) = check_range("tensor table", header.tensor_table_offset, tbl_bytes)?;
        let mut tensors = Vec::with_capacity(header.tensor_count as usize);
        let mut tensor_map = std::collections::HashMap::with_capacity(header.tensor_count as usize);
        for i in 0..header.tensor_count as usize {
            let off = tbl_start + i * TENSOR_ENTRY_SIZE;
            let arr: &[u8; TENSOR_ENTRY_SIZE] = data[off..off + TENSOR_ENTRY_SIZE].try_into().unwrap();
            let entry = TensorEntry::decode(arr)?;
            tensor_map.insert(entry.name.clone(), i);
            tensors.push(entry);
        }
        let (moe_cfg_check, dense_gqa_without_moe, moe_experts, max_expert_bytes, max_expert_padded_bytes) =
            build_moe_expert_index(&header, data, &tensors)?;
        let moe_expert_dims = moe_cfg_check.as_ref().map(|c| (c.hidden_size, c.expert_inter));
        let non_moe_model = dense_gqa_without_moe
            || !matches!(header.arch_id, ArchId::QwenMoE | ArchId::GqaDense);
        let (fitq_experts, max_fitq_bytes, max_fitq_padded) = build_fitq_expert_index(
            moe_cfg_check.as_ref(),
            non_moe_model,
            data,
            &tensors,
            &moe_experts,
        )?;
        Ok(Self {
            mmap,
            header,
            tensors,
            tensor_map,
            path: path.to_path_buf(),
            moe_expert_dims,
            moe_experts,
            fitq_experts,
            max_expert_bytes: max_expert_bytes.max(max_fitq_bytes),
            max_expert_padded_bytes: max_expert_padded_bytes.max(max_fitq_padded),
        })
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn moe_expert_payload_bytes(&self, dtype: DType) -> Option<usize> {
        let (hs, inter) = self.moe_expert_dims?;
        match dtype {
            DType::Q2G64 => Some(ExpertDType::Q2G64.record_bytes(hs, inter)),
            DType::Q2G32 => Some(ExpertDType::Q2G32.record_bytes(hs, inter)),
            DType::Q3G32 => Some(ExpertDType::Q3G32.record_bytes(hs, inter)),
            DType::Q4G32 => Some(ExpertDType::Q4G32.record_bytes(hs, inter)),
            _ => None,
        }
    }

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
        let s = usize::try_from(entry.data_offset)
            .map_err(|_| format!("tensor '{name}' out of bounds"))?;
        let l = usize::try_from(entry.data_size)
            .map_err(|_| format!("tensor '{name}' out of bounds"))?;
        let e = s
            .checked_add(l)
            .ok_or_else(|| format!("tensor '{name}' out of bounds"))?;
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
        if name.len() > 63 {
            return Err(format!(
                "tensor name '{name}' length {} exceeds 63-byte limit",
                name.len()
            ));
        }
        if shape.len() > 4 {
            return Err(format!(
                "tensor '{name}' ndim {} exceeds maximum 4",
                shape.len()
            ));
        }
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
        if name.len() > 63 {
            return Err(format!(
                "tensor name '{name}' length {} exceeds 63-byte limit",
                name.len()
            ));
        }
        if shape.len() > 4 {
            return Err(format!(
                "tensor '{name}' ndim {} exceeds maximum 4",
                shape.len()
            ));
        }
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

pub fn read_exact_at(file: &mut File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    file.read_exact(buf).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_entry_legacy_zero_flags_and_roundtrip() {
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

        for &bad in &[1u32, 2, 5, 8, 15, 1 << 5, (1 << 5) | 6, 0x8000_0000] {
            let mut bad_raw = raw;
            bad_raw[120..124].copy_from_slice(&bad.to_le_bytes());
            assert!(
                TensorEntry::decode(&bad_raw).is_err(),
                "expected decode failure for flags=0x{bad:08x}"
            );
        }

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

    #[test]
    fn writer_rejects_long_tensor_names_and_decoder_rejects_corrupt_archives() {
        let base = std::env::temp_dir().join(format!(
            "aegon_format_corrupt_test_{}",
            std::process::id()
        ));
        let payload = vec![0u8; 16];

        let p_ok = base.with_extension("ok.aegon");
        {
            let mut wr = AegonWriter::create(&p_ok, ArchId::QwenDense, b"{}", b"").unwrap();
            let name63 = "a".repeat(63);
            let name64 = "b".repeat(64);
            wr.add_tensor(&name63, DType::F32, &[4], &payload).unwrap();
            assert!(wr.add_tensor(&name64, DType::F32, &[4], &payload).is_err());
            assert!(wr.begin_streaming_tensor(&name64, DType::F32, &[4]).is_err());
            assert!(wr.add_tensor("too_many_dims", DType::F32, &[1, 1, 1, 1, 1], &payload).is_err());
            wr.finish().unwrap();
        }
        let ok_bytes = std::fs::read(&p_ok).unwrap();
        let _ = std::fs::remove_file(&p_ok);

        let bad_ndim = TensorEntry {
            name: "x".into(),
            dtype: DType::F32,
            ndim: 5,
            shape: [1, 1, 1, 1],
            data_offset: 4096,
            data_size: 4,
            flags: 0,
        };
        assert!(TensorEntry::decode(&bad_ndim.encode()).is_err());

        let check_open_err = |tag: &str, bytes: &[u8]| {
            let p = base.with_extension(format!("{tag}.aegon"));
            std::fs::write(&p, bytes).unwrap();
            let res = AegonFile::open(&p);
            let _ = std::fs::remove_file(&p);
            assert!(res.is_err(), "expected AegonFile::open error for {tag}");
        };

        let mut mut_tbl = ok_bytes.clone();
        mut_tbl[48..56].copy_from_slice(&u64::MAX.to_le_bytes());
        mut_tbl[56..60].copy_from_slice(&1u32.to_le_bytes());
        check_open_err("tbl_overflow", &mut_tbl);

        let mut mut_cfg = ok_bytes.clone();
        mut_cfg[16..24].copy_from_slice(&(ok_bytes.len() as u64).to_le_bytes());
        mut_cfg[24..32].copy_from_slice(&16u64.to_le_bytes());
        check_open_err("cfg_oob", &mut_cfg);

        let mut mut_cfg_ovf = ok_bytes.clone();
        mut_cfg_ovf[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        mut_cfg_ovf[24..32].copy_from_slice(&4u64.to_le_bytes());
        check_open_err("cfg_overflow", &mut_cfg_ovf);

        let mut mut_tok = ok_bytes.clone();
        mut_tok[32..40].copy_from_slice(&(ok_bytes.len() as u64 - 4).to_le_bytes());
        mut_tok[40..48].copy_from_slice(&16u64.to_le_bytes());
        check_open_err("tok_oob", &mut_tok);

        let mut mut_tsize = ok_bytes.clone();
        let tbl_off = u64::from_le_bytes(mut_tsize[48..56].try_into().unwrap()) as usize;
        mut_tsize[tbl_off + 112..tbl_off + 120].copy_from_slice(&u64::MAX.to_le_bytes());
        let p_tsize = base.with_extension("tsize_ovf.aegon");
        std::fs::write(&p_tsize, &mut_tsize).unwrap();
        let af = AegonFile::open(&p_tsize).unwrap();
        let _ = std::fs::remove_file(&p_tsize);
        let name63 = "a".repeat(63);
        assert!(af.tensor(&name63).is_err());
    }

    #[test]
    fn file_header_wire_layout_and_enum_roundtrips() {
        let hdr = FileHeader {
            version: AEGON_VERSION,
            arch_id: ArchId::GqaDense,
            config_offset: 0x1122_3344_5566_7788,
            config_len: 0x0102_0304_0506_0708,
            tokenizer_offset: 0x2233_4455_6677_8899,
            tokenizer_len: 0x090a_0b0c_0d0e_0f10,
            tensor_table_offset: 0x3344_5566_7788_99aa,
            tensor_count: 0x1234_5678,
        };
        let buf = hdr.encode();
        assert_eq!(buf.len(), HEADER_SIZE);
        assert_eq!(&buf[0..8], &AEGON_MAGIC);
        assert_eq!(u32::from_le_bytes(buf[8..12].try_into().unwrap()), AEGON_VERSION);
        assert_eq!(u32::from_le_bytes(buf[12..16].try_into().unwrap()), ArchId::GqaDense as u32);
        assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), hdr.config_offset);
        assert_eq!(u64::from_le_bytes(buf[24..32].try_into().unwrap()), hdr.config_len);
        assert_eq!(u64::from_le_bytes(buf[32..40].try_into().unwrap()), hdr.tokenizer_offset);
        assert_eq!(u64::from_le_bytes(buf[40..48].try_into().unwrap()), hdr.tokenizer_len);
        assert_eq!(u64::from_le_bytes(buf[48..56].try_into().unwrap()), hdr.tensor_table_offset);
        assert_eq!(u32::from_le_bytes(buf[56..60].try_into().unwrap()), hdr.tensor_count);
        assert!(buf[60..].iter().all(|&b| b == 0));

        let dec = FileHeader::decode(&buf).unwrap();
        assert_eq!(dec.version, hdr.version);
        assert_eq!(dec.arch_id, hdr.arch_id);
        assert_eq!(dec.config_offset, hdr.config_offset);
        assert_eq!(dec.config_len, hdr.config_len);
        assert_eq!(dec.tokenizer_offset, hdr.tokenizer_offset);
        assert_eq!(dec.tokenizer_len, hdr.tokenizer_len);
        assert_eq!(dec.tensor_table_offset, hdr.tensor_table_offset);
        assert_eq!(dec.tensor_count, hdr.tensor_count);

        for a in [
            ArchId::Gemma4Text,
            ArchId::QwenDense,
            ArchId::QwenMoE,
            ArchId::GqaDense,
            ArchId::Dory2,
        ] {
            let expected = match a {
                ArchId::Gemma4Text => 1,
                ArchId::QwenDense => 2,
                ArchId::QwenMoE => 3,
                ArchId::GqaDense => 4,
                ArchId::Dory2 => 5,
            };
            assert_eq!(a as u32, expected);
            assert_eq!(ArchId::from_u32(expected).unwrap(), a);
        }
        assert!(ArchId::from_u32(0).is_err());
        assert!(ArchId::from_u32(6).is_err());

        for d in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Q8G32,
            DType::Q4G32,
            DType::Q2G32,
            DType::Q3G32,
            DType::Q2G64,
            DType::U16,
            DType::Fitq,
        ] {
            let expected = match d {
                DType::F32 => 0,
                DType::F16 => 1,
                DType::BF16 => 2,
                DType::Q8G32 => 3,
                DType::Q4G32 => 4,
                DType::Q2G32 => 5,
                DType::Q3G32 => 6,
                DType::Q2G64 => 7,
                DType::U16 => 8,
                DType::Fitq => 9,
            };
            assert_eq!(d as u32, expected);
            assert_eq!(DType::from_u32(expected).unwrap(), d);
        }
        assert!(DType::from_u32(10).is_err());

        for dt in ExpertDType::ALL {
            for local_idx in [0usize, 1, EXPS_MAP_MAX_LOCAL_IDX] {
                let encoded = encode_expert_map_entry(dt, local_idx).unwrap();
                assert_eq!(encoded, ((dt.fmt_id() as u16) << 14) | (local_idx as u16));
                assert_eq!(decode_expert_map_entry(encoded), (dt, local_idx));
            }
            assert!(encode_expert_map_entry(dt, EXPS_MAP_MAX_LOCAL_IDX + 1).is_err());
        }
    }

    fn build_test_fitq_layer_blob(hs: usize, inter: usize, n_experts: usize) -> Vec<u8> {
        let gu_bytes = vec![128u8; 2 * inter * hs];
        let dn_bytes = vec![128u8; hs * inter];
        let gu_srow = vec![0.25f32; 2 * inter];
        let dn_srow = vec![0.25f32; hs];
        let gu_in = crate::fitq::FitqMatrixPackInput {
            code_id: crate::fitq::FITQ_PLAIN8_CODE_ID,
            rot_in: 1,
            rot_out: 1,
            unit: 1.0,
            streams_or_u8: &gu_bytes,
            s_row: &gu_srow,
            out_signs_words: None,
            in_signs_words: None,
        };
        let dn_in = crate::fitq::FitqMatrixPackInput {
            code_id: crate::fitq::FITQ_PLAIN8_CODE_ID,
            rot_in: 1,
            rot_out: 1,
            unit: 1.0,
            streams_or_u8: &dn_bytes,
            s_row: &dn_srow,
            out_signs_words: None,
            in_signs_words: None,
        };
        let (rec, _) = crate::fitq::pack_fitq_expert_record_from_parts(hs, inter, &gu_in, &dn_in).unwrap();
        let padded_len = align_up(rec.len() as u64, EXPERT_ALIGN) as usize;
        let dir_bytes = align_up(
            (FITQ_LAYER_DIR_HEADER_BYTES + n_experts * FITQ_LAYER_DIR_ENTRY_BYTES) as u64,
            EXPERT_ALIGN,
        ) as usize;
        let mut entries = Vec::with_capacity(n_experts);
        let mut cur = dir_bytes as u64;
        for _ in 0..n_experts {
            entries.push((cur, rec.len() as u32, padded_len as u32));
            cur += padded_len as u64;
        }
        let mut blob = encode_fitq_layer_dir(&entries);
        blob.reserve(n_experts * padded_len);
        for _ in 0..n_experts {
            blob.extend_from_slice(&rec);
            blob.resize(blob.len() + (padded_len - rec.len()), 0);
        }
        blob
    }

    fn test_gqa_fitq_cfg(num_layers: usize, moe: Option<(usize, usize)>) -> crate::config::Qwen35Config {
        crate::config::Qwen35Config {
            vocab_size: 8,
            hidden_size: 32,
            intermediate_size: 16,
            num_hidden_layers: num_layers,
            full_attention_interval: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 16,
            rotary_dim: 16,
            mrope_sections: crate::config::Qwen35Config::default_mrope_sections(16),
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_num_k_heads: 0,
            ssm_num_v_heads: 0,
            ssm_inner_size: 0,
            tie_word_embeddings: false,
            eos_token_ids: vec![1],
            qk_norm: false,
            gated_attention: true,
            attention_scale: crate::config::Qwen35Config::default_attention_scale(16),
            moe: moe.map(|(first_moe_layer, num_experts)| crate::config::MoeFfnConfig {
                num_experts,
                top_k: 1,
                expert_intermediate: 16,
                shared_intermediate: 16,
                first_moe_layer,
                routed_scaling: 1.0,
                norm_eps: 1e-6,
            }),
            conv_mix: None,
        }
    }

    #[test]
    fn open_validates_fitq_layer_range_arch_and_expert_count() {
        let pid = std::process::id();
        let write_and_open = |tag: &str, arch: ArchId, cfg_json: &[u8], layer: usize, n_exp: usize| -> Result<AegonFile, String> {
            let p = std::env::temp_dir().join(format!("aegon_fitq_val_{tag}_{pid}.aegon"));
            let blob = build_test_fitq_layer_blob(32, 16, n_exp);
            let mut wr = AegonWriter::create(&p, arch, cfg_json, b"").unwrap();
            wr.add_tensor_with_flags(
                &format!("blk.{layer}.exps_fitq"),
                DType::Fitq,
                &[blob.len() as u64],
                TENSOR_FLAG_EXPERT_ALIGN_4K,
                &blob,
            )
            .unwrap();
            wr.finish().unwrap();
            let res = AegonFile::open(&p);
            let _ = std::fs::remove_file(&p);
            res
        };

        let moe_cfg = test_gqa_fitq_cfg(2, Some((1, 2))).to_json_bytes();
        let ok = write_and_open("ok", ArchId::GqaDense, &moe_cfg, 1, 2);
        assert!(ok.is_ok(), "expected valid MoE layer 1 to open, got: {:?}", ok.err());

        let err_dense_l0 = write_and_open("dense_l0", ArchId::GqaDense, &moe_cfg, 0, 2)
            .err()
            .expect("blk.0.exps_fitq on first_moe_layer=1 must be rejected");
        assert!(err_dense_l0.contains("outside MoE layer range"), "unexpected: {err_dense_l0}");

        let err_oob = write_and_open("oob", ArchId::GqaDense, &moe_cfg, 2, 2)
            .err()
            .expect("blk.2.exps_fitq on num_hidden_layers=2 must be rejected");
        assert!(err_oob.contains("outside MoE layer range"), "unexpected: {err_oob}");

        let err_cnt = write_and_open("bad_cnt", ArchId::GqaDense, &moe_cfg, 1, 3)
            .err()
            .expect("mismatched num_experts must be rejected");
        assert!(err_cnt.contains("num_experts 3 != config 2"), "unexpected: {err_cnt}");

        let dense_cfg = test_gqa_fitq_cfg(2, None).to_json_bytes();
        let err_non_moe = write_and_open("non_moe_gqa", ArchId::GqaDense, &dense_cfg, 0, 2)
            .err()
            .expect("non-MoE GqaDense with exps_fitq must be rejected");
        assert!(err_non_moe.contains("non-MoE"), "unexpected: {err_non_moe}");

        let err_qwen_dense = write_and_open("qwen_dense", ArchId::QwenDense, b"{}", 0, 2)
            .err()
            .expect("QwenDense with exps_fitq must be rejected");
        assert!(err_qwen_dense.contains("non-MoE"), "unexpected: {err_qwen_dense}");
    }
}
