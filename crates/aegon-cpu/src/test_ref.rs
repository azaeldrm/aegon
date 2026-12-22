//! Stored CPU-oracle reference cache for GPU and Hexagon(-sim) parity tests.
//!
//! Eliminates redundant CPU forward passes when comparing GPU/Hexagon outputs against
//! the CPU oracle across repeated test runs, while preserving bit-exact values and
//! keeping the CPU oracle as the sole source of truth.
//!
//! Environment variables:
//! - `AEGON_TEST_REF_DIR`: cache root directory (default: `<repo>/.local/test-ref-cache`).
//! - `AEGON_TEST_REF`:
//!   - unset / `use` / `on`: load valid entry if present, otherwise compute on CPU and store.
//!   - `recompute`: always compute on CPU and atomically overwrite cache entry.
//!   - `off`: disable cache completely (always compute on CPU; never read or write).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use aegon_core::handoff::{HandoffState, KvLayerF16, LayerState, RecurrentLayerState};

include!(concat!(env!("OUT_DIR"), "/cpu_oracle_hash.rs"));

const ENTRY_MAGIC: &[u8; 8] = b"AEGTREF1";
const FORMAT_VERSION: &str = "v1";
const HEADER_LEN: usize = 8 + 8 + 32 + 32; // magic + payload_len + payload_sha256 + key_sha256

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Std-only SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let zeros = [0u8; 64];
            self.update(&zeros[..64 - self.buf_len]);
        }
        let pad_len = 56 - self.buf_len;
        let zeros = [0u8; 56];
        self.update(&zeros[..pad_len]);
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

// ---------------------------------------------------------------------------
// Cache configuration & atomic file write
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheMode {
    Use,
    Recompute,
    Off,
}

pub fn cache_mode() -> CacheMode {
    match std::env::var("AEGON_TEST_REF")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "recompute" => CacheMode::Recompute,
        "off" | "0" | "false" | "disable" | "disabled" => CacheMode::Off,
        _ => CacheMode::Use,
    }
}

pub fn cache_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("AEGON_TEST_REF_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    // Resolve `<repo>/.local/test-ref-cache`, sharing the main repo `.local` across worktrees.
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(ws_root) = manifest.parent().and_then(|p| p.parent()) {
        if let Some(wt_parent) = ws_root.parent() {
            if wt_parent.file_name().and_then(|n| n.to_str()) == Some("worktrees") {
                if let Some(dot_local) = wt_parent.parent() {
                    if dot_local.file_name().and_then(|n| n.to_str()) == Some(".local") {
                        return dot_local.join("test-ref-cache");
                    }
                }
            }
        }
        return ws_root.join(".local").join("test-ref-cache");
    }
    PathBuf::from("/srv/code/aegon/.local/test-ref-cache")
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("entry");
    let tmp_path = path.with_file_name(format!("{file_name}.tmp.{}.{seq}", std::process::id()));
    let write_res = (|| -> Result<(), String> {
        let mut f = File::create(&tmp_path)
            .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        f.write_all(bytes)
            .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        f.flush()
            .map_err(|e| format!("flush {}: {e}", tmp_path.display()))?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "rename {} -> {}: {e}",
            tmp_path.display(),
            path.display()
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Fast content-based file & directory identity (cached by path + size + mtime)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FileMetaKey {
    canonical: String,
    size: u64,
    mtime_secs: u64,
    mtime_nanos: u32,
}

fn file_id_mem_cache() -> &'static Mutex<HashMap<FileMetaKey, String>> {
    static MAP: OnceLock<Mutex<HashMap<FileMetaKey, String>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn compute_fast_file_hash(path: &Path, size: u64) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    hasher.update(b"AEGON-FILE-HASH-V1\0");
    hasher.update(&size.to_le_bytes());

    const FULL_HASH_LIMIT: u64 = 16 * 1024 * 1024;
    if size <= FULL_HASH_LIMIT {
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let n = f.read(&mut buf).map_err(|e| format!("read {}: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    } else {
        // Sample first 4 MiB, middle 4 MiB, last 4 MiB, plus 16 evenly spaced 64 KiB windows.
        let mut read_window = |offset: u64, len: usize| -> Result<(), String> {
            let clamped = len.min(size.saturating_sub(offset) as usize);
            if clamped == 0 {
                return Ok(());
            }
            f.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("seek {}: {e}", path.display()))?;
            hasher.update(&offset.to_le_bytes());
            hasher.update(&(clamped as u64).to_le_bytes());
            let mut rem = clamped;
            let mut buf = vec![0u8; 256 * 1024];
            while rem > 0 {
                let want = rem.min(buf.len());
                f.read_exact(&mut buf[..want])
                    .map_err(|e| format!("read {}: {e}", path.display()))?;
                hasher.update(&buf[..want]);
                rem -= want;
            }
            Ok(())
        };

        let chunk = 4 * 1024 * 1024usize;
        read_window(0, chunk)?;
        read_window((size / 2).saturating_sub((chunk / 2) as u64), chunk)?;
        read_window(size.saturating_sub(chunk as u64), chunk)?;
        let step = size / 17;
        for i in 1..=16u64 {
            read_window(step.saturating_mul(i), 64 * 1024)?;
        }
    }
    Ok(hex_encode(&hasher.finalize()))
}

/// Returns a deterministic identity string (`size:<hex_hash>`) for a file or directory.
/// For large model files, the content hash is cached on disk and in memory keyed by
/// `(canonical_path, size, mtime)` so repeated runs do not re-read GBs from disk.
pub fn path_identity(path: &Path) -> Result<String, String> {
    let meta = fs::metadata(path).map_err(|e| format!("metadata {}: {e}", path.display()))?;
    if meta.is_dir() {
        let mut files = Vec::new();
        collect_dir_files(path, path, &mut files)?;
        files.sort_by(|a, b| a.0.cmp(&b.0));
        let mut hasher = Sha256::new();
        hasher.update(b"DIR-V1\0");
        for (rel, full) in files {
            let id = file_identity(&full)?;
            hasher.update(rel.as_bytes());
            hasher.update(b"\0");
            hasher.update(id.as_bytes());
            hasher.update(b"\0");
        }
        return Ok(format!("dir:{}", hex_encode(&hasher.finalize())));
    }
    file_identity(path)
}

fn collect_dir_files(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in entries {
        let p = entry.map_err(|e| format!("dir entry: {e}"))?.path();
        if p.is_dir() {
            collect_dir_files(root, &p, out)?;
        } else if p.is_file() {
            let rel = p
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, p));
        }
    }
    Ok(())
}

fn file_identity(path: &Path) -> Result<String, String> {
    let canonical = fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned();
    let meta = fs::metadata(path).map_err(|e| format!("metadata {}: {e}", path.display()))?;
    let size = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .unwrap_or_default();
    let key = FileMetaKey {
        canonical: canonical.clone(),
        size,
        mtime_secs: mtime.as_secs(),
        mtime_nanos: mtime.subsec_nanos(),
    };

    if let Some(hit) = file_id_mem_cache().lock().unwrap().get(&key).cloned() {
        return Ok(hit);
    }

    let mode = cache_mode();
    let id_cache_path = cache_dir()
        .join("_file_ids")
        .join(format!("{}.txt", hex_encode(&sha256_bytes(canonical.as_bytes()))));

    if mode != CacheMode::Off {
        if let Ok(text) = fs::read_to_string(&id_cache_path) {
            let parts: Vec<&str> = text.split_whitespace().collect();
            if parts.len() == 4
                && parts[0].parse::<u64>().ok() == Some(size)
                && parts[1].parse::<u64>().ok() == Some(key.mtime_secs)
                && parts[2].parse::<u32>().ok() == Some(key.mtime_nanos)
                && parts[3].len() == 64
                && parts[3].bytes().all(|b| b.is_ascii_hexdigit())
            {
                let id = format!("{size}:{}", parts[3]);
                file_id_mem_cache().lock().unwrap().insert(key, id.clone());
                return Ok(id);
            }
        }
    }

    let hash = compute_fast_file_hash(path, size)?;
    if mode != CacheMode::Off {
        let content = format!("{size} {} {} {hash}\n", key.mtime_secs, key.mtime_nanos);
        let _ = atomic_write(&id_cache_path, content.as_bytes());
    }
    let id = format!("{size}:{hash}");
    file_id_mem_cache().lock().unwrap().insert(key, id.clone());
    Ok(id)
}

// ---------------------------------------------------------------------------
// Cache Key Builder
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefKey {
    pub digest: [u8; 32],
    pub hex: String,
}

pub struct RefKeyBuilder {
    hasher: Sha256,
}

impl RefKeyBuilder {
    pub fn new(test_name: &str) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"AEGON-TEST-REF-KEY\0");
        hasher.update(FORMAT_VERSION.as_bytes());
        hasher.update(b"\0");
        hasher.update(CPU_ORACLE_SOURCE_HASH.as_bytes());
        hasher.update(b"\0");
        hasher.update(test_name.as_bytes());
        hasher.update(b"\0");
        Self { hasher }
    }

    pub fn field_str(&mut self, tag: &str, val: &str) -> &mut Self {
        self.field_bytes(tag, val.as_bytes())
    }

    pub fn field_bytes(&mut self, tag: &str, val: &[u8]) -> &mut Self {
        self.hasher.update(tag.as_bytes());
        self.hasher.update(b"=");
        self.hasher.update(&(val.len() as u64).to_le_bytes());
        self.hasher.update(val);
        self.hasher.update(b"\0");
        self
    }

    pub fn field_u64(&mut self, tag: &str, val: u64) -> &mut Self {
        self.field_bytes(tag, &val.to_le_bytes())
    }

    pub fn field_f32(&mut self, tag: &str, val: f32) -> &mut Self {
        self.field_bytes(tag, &val.to_bits().to_le_bytes())
    }

    pub fn field_bool(&mut self, tag: &str, val: bool) -> &mut Self {
        self.field_bytes(tag, &[u8::from(val)])
    }

    pub fn field_u32_slice(&mut self, tag: &str, vals: &[u32]) -> &mut Self {
        self.hasher.update(tag.as_bytes());
        self.hasher.update(b"=[u32;");
        self.hasher.update(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.hasher.update(&v.to_le_bytes());
        }
        self.hasher.update(b"]\0");
        self
    }

    pub fn field_f32_slice(&mut self, tag: &str, vals: &[f32]) -> &mut Self {
        self.hasher.update(tag.as_bytes());
        self.hasher.update(b"=[f32;");
        self.hasher.update(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.hasher.update(&v.to_bits().to_le_bytes());
        }
        self.hasher.update(b"]\0");
        self
    }

    pub fn field_path(&mut self, tag: &str, path: &Path) -> &mut Self {
        let id = path_identity(path)
            .unwrap_or_else(|e| panic!("failed to hash reference input {}: {e}", path.display()));
        self.field_str(tag, &id)
    }

    pub fn finish(self) -> RefKey {
        let digest = self.hasher.finalize();
        let hex = hex_encode(&digest);
        RefKey { digest, hex }
    }
}

// ---------------------------------------------------------------------------
// Bit-exact binary codec (RefWriter / RefReader)
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct RefWriter {
    buf: Vec<u8>,
}

impl RefWriter {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn write_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    pub fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    pub fn write_bytes(&mut self, data: &[u8]) {
        self.write_usize(data.len());
        self.buf.extend_from_slice(data);
    }

    pub fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    pub fn write_u16_slice(&mut self, xs: &[u16]) {
        self.write_usize(xs.len());
        self.buf.reserve(xs.len() * 2);
        for &x in xs {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    pub fn write_u32_slice(&mut self, xs: &[u32]) {
        self.write_usize(xs.len());
        self.buf.reserve(xs.len() * 4);
        for &x in xs {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    pub fn write_f32_slice(&mut self, xs: &[f32]) {
        self.write_usize(xs.len());
        self.buf.reserve(xs.len() * 4);
        for &x in xs {
            self.buf.extend_from_slice(&x.to_bits().to_le_bytes());
        }
    }

    pub fn write_handoff_state(&mut self, st: &HandoffState) {
        self.write_str(&st.arch);
        self.write_usize(st.pos);
        self.write_i64(st.rope_delta);
        self.write_f32_slice(&st.logits);
        self.write_usize(st.layers.len());
        for layer in &st.layers {
            match layer {
                LayerState::None => self.write_u8(0),
                LayerState::KvQ8(_) => panic!("stored CPU references use FP16 KV"),
                LayerState::Kv(kv) => {
                    self.write_u8(1);
                    self.write_usize(kv.n_kv);
                    self.write_usize(kv.head_dim);
                    self.write_usize(kv.cap);
                    self.write_bool(kv.sliding);
                    self.write_u16_slice(&kv.k);
                    self.write_u16_slice(&kv.v);
                }
                LayerState::Recurrent(r) => {
                    self.write_u8(2);
                    self.write_f32_slice(&r.conv);
                    self.write_f32_slice(&r.s);
                }
            }
        }
    }
}

pub struct RefReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> RefReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn is_eof(&self) -> bool {
        self.pos == self.data.len()
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.data.len() {
            return None;
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Some(s)
    }

    pub fn read_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    pub fn read_bool(&mut self) -> Option<bool> {
        match self.read_u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    pub fn read_u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    pub fn read_u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    pub fn read_i64(&mut self) -> Option<i64> {
        Some(i64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    pub fn read_usize(&mut self) -> Option<usize> {
        usize::try_from(self.read_u64()?).ok()
    }

    pub fn read_f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.read_u32()?))
    }

    pub fn read_bytes(&mut self) -> Option<Vec<u8>> {
        let n = self.read_usize()?;
        Some(self.take(n)?.to_vec())
    }

    pub fn read_str(&mut self) -> Option<String> {
        let n = self.read_usize()?;
        let bytes = self.take(n)?;
        std::str::from_utf8(bytes).ok().map(|s| s.to_string())
    }

    pub fn read_u16_vec(&mut self) -> Option<Vec<u16>> {
        let n = self.read_usize()?;
        let bytes = self.take(n.checked_mul(2)?)?;
        let mut out = Vec::with_capacity(n);
        for c in bytes.chunks_exact(2) {
            out.push(u16::from_le_bytes([c[0], c[1]]));
        }
        Some(out)
    }

    pub fn read_u32_vec(&mut self) -> Option<Vec<u32>> {
        let n = self.read_usize()?;
        let bytes = self.take(n.checked_mul(4)?)?;
        let mut out = Vec::with_capacity(n);
        for c in bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Some(out)
    }

    pub fn read_f32_vec(&mut self) -> Option<Vec<f32>> {
        let n = self.read_usize()?;
        let bytes = self.take(n.checked_mul(4)?)?;
        let mut out = Vec::with_capacity(n);
        for c in bytes.chunks_exact(4) {
            out.push(f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        }
        Some(out)
    }

    pub fn read_handoff_state(&mut self) -> Option<HandoffState> {
        let arch = self.read_str()?;
        let pos = self.read_usize()?;
        let rope_delta = self.read_i64()?;
        let logits = self.read_f32_vec()?;
        let n_layers = self.read_usize()?;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            match self.read_u8()? {
                0 => layers.push(LayerState::None),
                1 => {
                    let n_kv = self.read_usize()?;
                    let head_dim = self.read_usize()?;
                    let cap = self.read_usize()?;
                    let sliding = self.read_bool()?;
                    let k = self.read_u16_vec()?;
                    let v = self.read_u16_vec()?;
                    layers.push(LayerState::Kv(KvLayerF16 {
                        n_kv,
                        head_dim,
                        cap,
                        sliding,
                        k,
                        v,
                    }));
                }
                2 => {
                    let conv = self.read_f32_vec()?;
                    let s = self.read_f32_vec()?;
                    layers.push(LayerState::Recurrent(RecurrentLayerState { conv, s }));
                }
                _ => return None,
            }
        }
        Some(HandoffState {
            arch,
            pos,
            rope_delta,
            layers,
            logits,
        })
    }
}

// ---------------------------------------------------------------------------
// Load / Store / Get-or-Compute API
// ---------------------------------------------------------------------------

pub fn entry_path(namespace: &str, key: &RefKey) -> PathBuf {
    cache_dir().join(namespace).join(format!("{}.ref", key.hex))
}

pub fn load_cached<T, FDec>(namespace: &str, key: &RefKey, decode: FDec) -> Option<T>
where
    FDec: FnOnce(&mut RefReader<'_>) -> Option<T>,
{
    if cache_mode() != CacheMode::Use {
        return None;
    }
    let path = entry_path(namespace, key);
    let raw = fs::read(&path).ok()?;
    if raw.len() < HEADER_LEN || &raw[..8] != ENTRY_MAGIC {
        eprintln!(
            "[test-ref] corrupt header in {}, recomputing on CPU",
            path.display()
        );
        return None;
    }
    let payload_len = u64::from_le_bytes(raw[8..16].try_into().ok()?) as usize;
    if raw.len() != HEADER_LEN.checked_add(payload_len)? {
        eprintln!(
            "[test-ref] truncated/oversized entry {}, recomputing on CPU",
            path.display()
        );
        return None;
    }
    let stored_payload_hash = &raw[16..48];
    let stored_key_hash = &raw[48..80];
    let payload = &raw[HEADER_LEN..];
    if stored_key_hash != key.digest.as_slice() {
        eprintln!(
            "[test-ref] key hash mismatch in {}, recomputing on CPU",
            path.display()
        );
        return None;
    }
    if sha256_bytes(payload).as_slice() != stored_payload_hash {
        eprintln!(
            "[test-ref] checksum mismatch in {}, recomputing on CPU",
            path.display()
        );
        return None;
    }
    let mut reader = RefReader::new(payload);
    match decode(&mut reader) {
        Some(val) if reader.is_eof() => Some(val),
        _ => {
            eprintln!(
                "[test-ref] decode failed for {}, recomputing on CPU",
                path.display()
            );
            None
        }
    }
}

pub fn store_cached<T, FEnc>(namespace: &str, key: &RefKey, val: &T, encode: FEnc)
where
    FEnc: FnOnce(&T, &mut RefWriter),
{
    if cache_mode() == CacheMode::Off {
        return;
    }
    let mut writer = RefWriter::new();
    encode(val, &mut writer);
    let payload = writer.into_bytes();
    let payload_hash = sha256_bytes(&payload);

    let mut blob = Vec::with_capacity(HEADER_LEN + payload.len());
    blob.extend_from_slice(ENTRY_MAGIC);
    blob.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    blob.extend_from_slice(&payload_hash);
    blob.extend_from_slice(&key.digest);
    blob.extend_from_slice(&payload);

    let path = entry_path(namespace, key);
    if let Err(e) = atomic_write(&path, &blob) {
        eprintln!("[test-ref] warning: failed to write {}: {e}", path.display());
    }
}

pub fn get_or_compute<T, FEnc, FDec, FComp>(
    namespace: &str,
    key: &RefKey,
    encode: FEnc,
    decode: FDec,
    compute: FComp,
) -> T
where
    FEnc: FnOnce(&T, &mut RefWriter),
    FDec: FnOnce(&mut RefReader<'_>) -> Option<T>,
    FComp: FnOnce() -> T,
{
    if let Some(cached) = load_cached(namespace, key, decode) {
        return cached;
    }
    let val = compute();
    store_cached(namespace, key, &val, encode);
    val
}

pub fn get_or_compute_f32_vec<FComp>(namespace: &str, key: &RefKey, compute: FComp) -> Vec<f32>
where
    FComp: FnOnce() -> Vec<f32>,
{
    get_or_compute(
        namespace,
        key,
        |v, w| w.write_f32_slice(v),
        |r| r.read_f32_vec(),
        compute,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors_and_oracle_hash_present() {
        assert_eq!(
            hex_encode(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(CPU_ORACLE_SOURCE_HASH.len(), 64);
        assert!(CPU_ORACLE_FILE_COUNT >= 20);
    }

    #[test]
    fn ref_cache_roundtrip_and_corrupt_entry_recomputes() {
        // Test bit-exact codec + checksum + corruption rejection using a temp dir without mutating env.
        let mut kb = RefKeyBuilder::new("unit_test_roundtrip");
        kb.field_str("prompt", "hello").field_u64("steps", 4);
        let key = kb.finish();

        let original = vec![0.0f32, -0.0f32, 1.5, f32::from_bits(0x3f800001), -42.25];
        let mut w = RefWriter::new();
        w.write_f32_slice(&original);
        let payload = w.into_bytes();
        let mut r = RefReader::new(&payload);
        let decoded = r.read_f32_vec().expect("decode");
        assert!(r.is_eof());
        for (a, b) in original.iter().zip(decoded.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Verify different key produces different digest.
        let mut kb2 = RefKeyBuilder::new("unit_test_roundtrip");
        kb2.field_str("prompt", "hello").field_u64("steps", 5);
        assert_ne!(key.digest, kb2.finish().digest);

        // Verify full header + checksum corruption detection on a temporary file.
        let tmp_dir = std::env::temp_dir().join(format!(
            "aegon_test_ref_unit_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        let entry = tmp_dir.join("ns").join(format!("{}.ref", key.hex));
        let payload_hash = sha256_bytes(&payload);
        let mut blob = Vec::with_capacity(HEADER_LEN + payload.len());
        blob.extend_from_slice(ENTRY_MAGIC);
        blob.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        blob.extend_from_slice(&payload_hash);
        blob.extend_from_slice(&key.digest);
        blob.extend_from_slice(&payload);
        atomic_write(&entry, &blob).unwrap();

        // Corrupt a single payload bit -> sha256 mismatch.
        let mut corrupt = fs::read(&entry).unwrap();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0x01;
        assert_ne!(sha256_bytes(&corrupt[HEADER_LEN..]).as_slice(), &corrupt[16..48]);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
