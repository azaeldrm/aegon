//! Clean-room zero-dependency GGUF v2/v3 binary container parser backed by `MmapFile`.
//! Directly loads HuggingFace / Unsloth `.gguf` files with zero external dependencies.

use std::collections::HashMap;
use std::path::Path;

use crate::format::{MmapFile, align_up};
use crate::tokenizer::{AegonTokenizer, PreTokenizer};

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ4NL = 20,
    IQ4XS = 23,
    BF16 = 30,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::IQ4NL,
            23 => Self::IQ4XS,
            30 => Self::BF16,
            other => Self::Unknown(other),
        }
    }

    /// (block_elements, block_bytes)
    pub fn block_layout(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::IQ4NL => Some((32, 18)),
            Self::IQ4XS => Some((256, 136)),
            Self::Unknown(_) => None,
        }
    }

    pub fn row_bytes(self, cols: usize) -> Result<usize, String> {
        let (be, bb) = self
            .block_layout()
            .ok_or_else(|| format!("unsupported GgmlType {self:?}"))?;
        if cols % be != 0 {
            return Err(format!("cols={cols} not divisible by block size {be} for {self:?}"));
        }
        Ok((cols / be) * bb)
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    /// Lazy array slice inside the mmap: (elem_type, count, data_byte_offset)
    Array { elem_type: u32, count: usize, offset: usize },
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::I8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::I16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::I32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I64(v) => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => self.as_u64().map(|v| v as f32),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>, // GGUF order: dims[0] = innermost (cols), dims[1] = rows, dims[2] = experts
    pub ggml_type: GgmlType,
    pub shard_idx: usize,
    pub data_offset: usize, // absolute byte offset in shard mmap
    pub data_size: usize,
}

pub struct GgufFile {
    pub mmap: MmapFile,            // shard 0 (holds metadata & tokenizer)
    pub extra_shards: Vec<MmapFile>, // shards 1..N-1 for split GGUFs
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    tensor_map: HashMap<String, usize>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn ensure(&self, n: usize) -> Result<(), String> {
        if self.pos + n > self.buf.len() {
            Err(format!("unexpected EOF at {} (need {n} bytes)", self.pos))
        } else {
            Ok(())
        }
    }
    fn u8(&mut self) -> Result<u8, String> {
        self.ensure(1)?;
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }
    fn u16(&mut self) -> Result<u16, String> {
        self.ensure(2)?;
        let v = u16::from_le_bytes(self.buf[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32, String> {
        self.ensure(4)?;
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn u64(&mut self) -> Result<u64, String> {
        self.ensure(8)?;
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn str_slice(&mut self) -> Result<&'a str, String> {
        let len = self.u64()? as usize;
        self.ensure(len)?;
        let s = std::str::from_utf8(&self.buf[self.pos..self.pos + len])
            .map_err(|e| format!("invalid gguf utf8 string: {e}"))?;
        self.pos += len;
        Ok(s)
    }
    fn skip_scalar(&mut self, ty: u32) -> Result<(), String> {
        let n = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4 | 5 | 6 => 4,
            10 | 11 | 12 => 8,
            8 => {
                let len = self.u64()? as usize;
                len
            }
            _ => return Err(format!("unsupported gguf array elem type {ty}")),
        };
        self.ensure(n)?;
        self.pos += n;
        Ok(())
    }
    fn read_value(&mut self, ty: u32) -> Result<GgufValue, String> {
        Ok(match ty {
            0 => GgufValue::U8(self.u8()?),
            1 => GgufValue::I8(self.u8()? as i8),
            2 => GgufValue::U16(self.u16()?),
            3 => GgufValue::I16(self.u16()? as i16),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.u32()? as i32),
            6 => GgufValue::F32(self.f32()?),
            7 => GgufValue::Bool(self.u8()? != 0),
            8 => GgufValue::Str(self.str_slice()?.to_string()),
            9 => {
                let elem_type = self.u32()?;
                let count = self.u64()? as usize;
                let offset = self.pos;
                match elem_type {
                    0 | 1 | 7 => {
                        self.ensure(count)?;
                        self.pos += count;
                    }
                    2 | 3 => {
                        self.ensure(count * 2)?;
                        self.pos += count * 2;
                    }
                    4 | 5 | 6 => {
                        self.ensure(count * 4)?;
                        self.pos += count * 4;
                    }
                    10 | 11 | 12 => {
                        self.ensure(count * 8)?;
                        self.pos += count * 8;
                    }
                    8 => {
                        for _ in 0..count {
                            self.skip_scalar(8)?;
                        }
                    }
                    _ => return Err(format!("unsupported gguf array elem_type {elem_type}")),
                }
                GgufValue::Array {
                    elem_type,
                    count,
                    offset,
                }
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.u64()? as i64),
            12 => GgufValue::F64(self.f64()?),
            other => return Err(format!("unknown gguf metadata type {other}")),
        })
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_bytes();
        if bytes.len() < 24 || bytes[0..4] != GGUF_MAGIC {
            return Err("not a GGUF file".into());
        }
        let mut cur = Cursor { buf: bytes, pos: 4 };
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let tensor_count = cur.u64()? as usize;
        let kv_count = cur.u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cur.str_slice()?.to_string();
            let ty = cur.u32()?;
            let val = cur.read_value(ty)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .unwrap_or(32)
            .max(1);

        struct RawTensor {
            name: String,
            dims: Vec<u64>,
            ggml_type: GgmlType,
            rel_offset: u64,
        }
        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.str_slice()?.to_string();
            let ndims = cur.u32()? as usize;
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(cur.u64()?);
            }
            let ggml_type = GgmlType::from_u32(cur.u32()?);
            let rel_offset = cur.u64()?;
            raw_tensors.push(RawTensor {
                name,
                dims,
                ggml_type,
                rel_offset,
            });
        }

        let data_start = align_up(cur.pos as u64, alignment) as usize;
        let mut tensors = Vec::with_capacity(tensor_count);
        let mut tensor_map = HashMap::with_capacity(tensor_count);

        for rt in raw_tensors {
            let data_offset = data_start + rt.rel_offset as usize;
            let n_elems: usize = rt.dims.iter().map(|&d| d as usize).product();
            let data_size = if let Some((be, bb)) = rt.ggml_type.block_layout() {
                (n_elems / be) * bb
            } else {
                0
            };
            let idx = tensors.len();
            tensor_map.insert(rt.name.clone(), idx);
            tensors.push(GgufTensorInfo {
                name: rt.name,
                dims: rt.dims,
                ggml_type: rt.ggml_type,
                shard_idx: 0,
                data_offset,
                data_size,
            });
        }

        // Transparently load sibling shards for split GGUFs (`*-00001-of-0000N.gguf`)
        let split_count = metadata
            .get("split.count")
            .and_then(GgufValue::as_u64)
            .unwrap_or(1) as usize;
        let mut extra_shards = Vec::new();
        if split_count > 1 {
            let path_str = path.to_string_lossy();
            let needle = format!("-00001-of-{split_count:05}.gguf");
            if let Some(prefix) = path_str.strip_suffix(&needle) {
                for s in 2..=split_count {
                    let shard_path = format!("{prefix}-{s:05}-of-{split_count:05}.gguf");
                    let smmap = MmapFile::open(Path::new(&shard_path))?;
                    let sbytes = smmap.as_bytes();
                    if sbytes.len() < 24 || sbytes[0..4] != GGUF_MAGIC {
                        return Err(format!("invalid GGUF split shard {shard_path}"));
                    }
                    let mut scur = Cursor { buf: sbytes, pos: 4 };
                    let _sver = scur.u32()?;
                    let stc = scur.u64()? as usize;
                    let skvc = scur.u64()? as usize;
                    let mut salign = alignment;
                    for _ in 0..skvc {
                        let sk = scur.str_slice()?;
                        let sty = scur.u32()?;
                        let sv = scur.read_value(sty)?;
                        if sk == "general.alignment" {
                            if let Some(a) = sv.as_u64() {
                                salign = a.max(1);
                            }
                        }
                    }
                    let mut srt_list = Vec::with_capacity(stc);
                    for _ in 0..stc {
                        let sname = scur.str_slice()?.to_string();
                        let sndims = scur.u32()? as usize;
                        let mut sdims = Vec::with_capacity(sndims);
                        for _ in 0..sndims {
                            sdims.push(scur.u64()?);
                        }
                        let sggml = GgmlType::from_u32(scur.u32()?);
                        let srel = scur.u64()?;
                        srt_list.push((sname, sdims, sggml, srel));
                    }
                    let sdata_start = align_up(scur.pos as u64, salign) as usize;
                    let shard_idx = s - 1;
                    for (sname, sdims, sggml, srel) in srt_list {
                        let data_offset = sdata_start + srel as usize;
                        let n_elems: usize = sdims.iter().map(|&d| d as usize).product();
                        let data_size = if let Some((be, bb)) = sggml.block_layout() {
                            (n_elems / be) * bb
                        } else {
                            0
                        };
                        let idx = tensors.len();
                        tensor_map.insert(sname.clone(), idx);
                        tensors.push(GgufTensorInfo {
                            name: sname,
                            dims: sdims,
                            ggml_type: sggml,
                            shard_idx,
                            data_offset,
                            data_size,
                        });
                    }
                    extra_shards.push(smmap);
                }
            }
        }

        Ok(Self {
            mmap,
            extra_shards,
            version,
            metadata,
            tensors,
            tensor_map,
        })
    }

    pub fn arch(&self) -> Option<&str> {
        self.metadata.get("general.architecture").and_then(GgufValue::as_str)
    }

    pub fn meta(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn meta_u32_array(&self, key: &str) -> Option<Vec<u32>> {
        let GgufValue::Array { elem_type, count, offset } = self.metadata.get(key)? else {
            return None;
        };
        let mut cur = Cursor {
            buf: self.mmap.as_bytes(),
            pos: *offset,
        };
        let mut out = Vec::with_capacity(*count);
        for _ in 0..*count {
            let v = match *elem_type {
                4 => cur.u32().ok()?,
                5 => cur.u32().ok()?,
                _ => return None,
            };
            out.push(v);
        }
        Some(out)
    }

    pub fn meta_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        let GgufValue::Array { elem_type, count, offset } = self.metadata.get(key)? else {
            return None;
        };
        let mut cur = Cursor {
            buf: self.mmap.as_bytes(),
            pos: *offset,
        };
        let mut out = Vec::with_capacity(*count);
        for _ in 0..*count {
            let v = match *elem_type {
                4 | 5 => cur.u32().ok()? as u64,
                10 | 11 => cur.u64().ok()?,
                _ => return None,
            };
            out.push(v);
        }
        Some(out)
    }

    pub fn meta_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        let GgufValue::Array { elem_type, count, offset } = self.metadata.get(key)? else {
            return None;
        };
        if *elem_type != 7 {
            return None;
        }
        let mut cur = Cursor {
            buf: self.mmap.as_bytes(),
            pos: *offset,
        };
        let mut out = Vec::with_capacity(*count);
        for _ in 0..*count {
            out.push(cur.u8().ok()? != 0);
        }
        Some(out)
    }

    pub fn meta_string_array(&self, key: &str) -> Option<Vec<String>> {
        let GgufValue::Array { elem_type, count, offset } = self.metadata.get(key)? else {
            return None;
        };
        if *elem_type != 8 {
            return None;
        }
        let mut cur = Cursor {
            buf: self.mmap.as_bytes(),
            pos: *offset,
        };
        let mut out = Vec::with_capacity(*count);
        for _ in 0..*count {
            out.push(cur.str_slice().ok()?.to_string());
        }
        Some(out)
    }

    pub fn tensor(&self, name: &str) -> Result<(&GgufTensorInfo, &[u8]), String> {
        let idx = *self
            .tensor_map
            .get(name)
            .ok_or_else(|| format!("missing GGUF tensor '{name}'"))?;
        let info = &self.tensors[idx];
        let end = info.data_offset + info.data_size;
        let bytes = if info.shard_idx == 0 {
            self.mmap.as_bytes()
        } else {
            self.extra_shards[info.shard_idx - 1].as_bytes()
        };
        if end > bytes.len() {
            return Err(format!("GGUF tensor '{name}' out of bounds"));
        }
        Ok((info, &bytes[info.data_offset..end]))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensor_map.contains_key(name)
    }

    /// Build `AegonTokenizer` directly from GGUF embedded `tokenizer.ggml.*` metadata!
    pub fn build_tokenizer(&self) -> Result<AegonTokenizer, String> {
        let vocab = self
            .meta_string_array("tokenizer.ggml.tokens")
            .ok_or("missing tokenizer.ggml.tokens in GGUF")?;
        let token_types = self.meta_u32_array("tokenizer.ggml.token_type");

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut byte_tokens = [0u32; 256];
        let mut special_tokens = Vec::new();

        for (id, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), id as u32);
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    byte_tokens[b as usize] = id as u32;
                }
            }
            // GGML token_type: 3 = CONTROL, 4 = USER_DEFINED
            if let Some(ref tt) = token_types {
                if id < tt.len() && (tt[id] == 3 || tt[id] == 4) && !tok.is_empty() {
                    special_tokens.push((tok.clone(), id as u32));
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::new();
        if let Some(merge_strs) = self.meta_string_array("tokenizer.ggml.merges") {
            merges.reserve(merge_strs.len());
            let mut concat = String::new();
            for (rank, m) in merge_strs.iter().enumerate() {
                if let Some((a, b)) = m.split_once(' ') {
                    if let (Some(&la), Some(&rb)) = (token_to_id.get(a), token_to_id.get(b)) {
                        concat.clear();
                        concat.push_str(a);
                        concat.push_str(b);
                        if let Some(&mid) = token_to_id.get(&concat) {
                            merges.entry((la, rb)).or_insert((rank as u32, mid));
                        }
                    }
                }
            }
        }

        let tok_model = self
            .meta("tokenizer.ggml.model")
            .and_then(GgufValue::as_str)
            .unwrap_or("");
        let is_gpt2_byte_bpe = tok_model == "gpt2";
        let add_bos_default = self
            .meta("tokenizer.ggml.add_bos_token")
            .and_then(|v| match v {
                GgufValue::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(!is_gpt2_byte_bpe);

        let bos_id = self
            .meta("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_u64)
            .unwrap_or(2) as u32;
        let eos_id = self
            .meta("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u64)
            .unwrap_or(1) as u32;

        let pre_tokenizer = if is_gpt2_byte_bpe {
            PreTokenizer::LegacyQwenGpt2
        } else {
            PreTokenizer::SentencePiece
        };

        Ok(AegonTokenizer {
            vocab,
            token_to_id,
            merges,
            special_tokens,
            byte_tokens,
            bos_id,
            eos_id,
            is_gpt2_byte_bpe,
            add_bos_default,
            pre_tokenizer,
        })
    }
}
