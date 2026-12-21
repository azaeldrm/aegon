//! Compact binary BPE tokenizer (`AEGTOK1`) compiled from HuggingFace `tokenizer.json`.
//! Loads in ~5 ms on mobile with zero JSON parsing overhead.

use std::collections::HashMap;
use crate::json::parse_json;

const TOK_MAGIC: [u8; 8] = *b"AEGTOK1\0";

pub struct AegonTokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    /// (left_id, right_id) -> (rank, merged_id)
    pub merges: HashMap<(u32, u32), (u32, u32)>,
    pub special_tokens: Vec<(String, u32)>,
    pub byte_tokens: [u32; 256],
    pub bos_id: u32,
    pub eos_id: u32,
    /// True for GPT-2 / Qwen byte-level BPE (`Ġ` = space, `Ċ` = newline); false for SentencePiece (`▁`).
    pub is_gpt2_byte_bpe: bool,
    /// Whether BOS should be prepended by default for this model family.
    pub add_bos_default: bool,
}

/// Standard GPT-2 `bytes_to_unicode()` bijective mapping (256 bytes -> printable Unicode chars).
fn gpt2_byte_to_char(b: u8) -> char {
    match b {
        b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => b as char,
        _ => {
            let mut n = 0u32;
            for x in 0..b {
                if !matches!(x, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                    n += 1;
                }
            }
            char::from_u32(256 + n).unwrap()
        }
    }
}

fn gpt2_char_to_byte(c: char) -> Option<u8> {
    let cp = c as u32;
    if cp < 256 {
        let b = cp as u8;
        if matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
            return Some(b);
        }
        return None;
    }
    if (256..256 + 68).contains(&cp) {
        let target = cp - 256;
        let mut n = 0u32;
        for x in 0u8..=255 {
            if !matches!(x, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                if n == target {
                    return Some(x);
                }
                n += 1;
            }
        }
    }
    None
}

impl AegonTokenizer {
    /// Compile a HuggingFace `tokenizer.json` into our compact `AEGTOK1` binary blob.
    pub fn compile_hf_json(json_bytes: &[u8]) -> Result<Vec<u8>, String> {
        let root = parse_json(json_bytes)?;
        let model = root.get("model").ok_or("missing model in tokenizer.json")?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_obj())
            .ok_or("missing model.vocab")?;

        let vocab_size = vocab_obj.len();
        let mut vocab = vec![String::new(); vocab_size];
        let mut tok_to_id: HashMap<&str, u32> = HashMap::with_capacity(vocab_size);
        for (tok, id_val) in vocab_obj {
            let id = id_val.as_usize().ok_or("bad vocab id")?;
            if id < vocab_size {
                vocab[id] = tok.clone();
                tok_to_id.insert(tok.as_str(), id as u32);
            }
        }

        // Byte fallback tokens <0x00>..<0xFF>
        let mut byte_tokens = [0u32; 256];
        for b in 0..256usize {
            let name = format!("<0x{b:02X}>");
            if let Some(&id) = tok_to_id.get(name.as_str()) {
                byte_tokens[b] = id;
            }
        }

        // Special / added tokens
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_arr()) {
            for item in arr {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(|v| v.as_str()),
                    item.get("id").and_then(|v| v.as_u64()),
                ) {
                    special_tokens.push((content.to_string(), id as u32));
                }
            }
        }
        // Longest-first for greedy matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        // BPE merges
        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_arr())
            .ok_or("missing model.merges")?;
        let mut merges: Vec<(u32, u32, u32)> = Vec::with_capacity(merges_arr.len());
        let mut concat_buf = String::new();
        for m in merges_arr {
            let (a, b) = if let Some(pair) = m.as_arr() {
                if pair.len() != 2 {
                    continue;
                }
                match (pair[0].as_str(), pair[1].as_str()) {
                    (Some(x), Some(y)) => (x, y),
                    _ => continue,
                }
            } else if let Some(s) = m.as_str() {
                match s.split_once(' ') {
                    Some((x, y)) => (x, y),
                    None => continue,
                }
            } else {
                continue;
            };
            if let (Some(&la), Some(&rb)) = (tok_to_id.get(a), tok_to_id.get(b)) {
                concat_buf.clear();
                concat_buf.push_str(a);
                concat_buf.push_str(b);
                if let Some(&mid) = tok_to_id.get(concat_buf.as_str()) {
                    merges.push((la, rb, mid));
                }
            }
        }

        // Serialize AEGTOK1 binary
        let mut out = Vec::with_capacity(10 * 1024 * 1024);
        out.extend_from_slice(&TOK_MAGIC);
        out.extend_from_slice(&(vocab.len() as u32).to_le_bytes());
        out.extend_from_slice(&(merges.len() as u32).to_le_bytes());
        out.extend_from_slice(&(special_tokens.len() as u32).to_le_bytes());
        let bos_id = tok_to_id.get("<bos>").copied().unwrap_or(2);
        let eos_id = tok_to_id.get("<eos>").copied().unwrap_or(1);
        out.extend_from_slice(&bos_id.to_le_bytes());
        out.extend_from_slice(&eos_id.to_le_bytes());
        for &bt in &byte_tokens {
            out.extend_from_slice(&bt.to_le_bytes());
        }
        for tok in &vocab {
            let b = tok.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }
        for &(l, r, m) in &merges {
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&r.to_le_bytes());
            out.extend_from_slice(&m.to_le_bytes());
        }
        for (s, id) in &special_tokens {
            let b = s.as_bytes();
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }
        Ok(out)
    }

    /// Serialize an already-loaded tokenizer (e.g. from GGUF) into compact `AEGTOK1` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut merges_sorted: Vec<(u32, u32, u32, u32)> = self
            .merges
            .iter()
            .map(|(&(l, r), &(rank, m))| (rank, l, r, m))
            .collect();
        merges_sorted.sort_unstable_by_key(|x| x.0);

        let mut out = Vec::with_capacity(self.vocab.len() * 12 + merges_sorted.len() * 12 + 4096);
        out.extend_from_slice(&TOK_MAGIC);
        out.extend_from_slice(&(self.vocab.len() as u32).to_le_bytes());
        out.extend_from_slice(&(merges_sorted.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.special_tokens.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.bos_id.to_le_bytes());
        out.extend_from_slice(&self.eos_id.to_le_bytes());
        for &bt in &self.byte_tokens {
            out.extend_from_slice(&bt.to_le_bytes());
        }
        for tok in &self.vocab {
            let b = tok.as_bytes();
            let len = b.len().min(u16::MAX as usize);
            out.extend_from_slice(&(len as u16).to_le_bytes());
            out.extend_from_slice(&b[..len]);
        }
        for &(_, l, r, m) in &merges_sorted {
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&r.to_le_bytes());
            out.extend_from_slice(&m.to_le_bytes());
        }
        for (s, id) in &self.special_tokens {
            let b = s.as_bytes();
            let len = b.len().min(u16::MAX as usize);
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&(len as u16).to_le_bytes());
            out.extend_from_slice(&b[..len]);
        }
        let flags: u8 = (self.is_gpt2_byte_bpe as u8) | ((self.add_bos_default as u8) << 1);
        out.push(flags);
        out
    }

    /// Deserialize `AEGTOK1` binary blob (fast startup on mobile).
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 28 + 256 * 4 || buf[0..8] != TOK_MAGIC {
            return Err("invalid AEGTOK1 magic".into());
        }
        let mut p = 8usize;
        let read_u32 = |buf: &[u8], p: &mut usize| -> u32 {
            let v = u32::from_le_bytes(buf[*p..*p + 4].try_into().unwrap());
            *p += 4;
            v
        };
        let read_u16 = |buf: &[u8], p: &mut usize| -> u16 {
            let v = u16::from_le_bytes(buf[*p..*p + 2].try_into().unwrap());
            *p += 2;
            v
        };

        let vocab_len = read_u32(buf, &mut p) as usize;
        let merges_len = read_u32(buf, &mut p) as usize;
        let special_len = read_u32(buf, &mut p) as usize;
        let bos_id = read_u32(buf, &mut p);
        let eos_id = read_u32(buf, &mut p);
        let mut byte_tokens = [0u32; 256];
        for bt in &mut byte_tokens {
            *bt = read_u32(buf, &mut p);
        }

        let mut vocab = Vec::with_capacity(vocab_len);
        let mut token_to_id = HashMap::with_capacity(vocab_len);
        for id in 0..vocab_len {
            let len = read_u16(buf, &mut p) as usize;
            let s = std::str::from_utf8(&buf[p..p + len])
                .map_err(|e| format!("bad vocab utf8: {e}"))?
                .to_string();
            p += len;
            token_to_id.insert(s.clone(), id as u32);
            vocab.push(s);
        }

        let mut merges = HashMap::with_capacity(merges_len);
        for rank in 0..merges_len {
            let l = read_u32(buf, &mut p);
            let r = read_u32(buf, &mut p);
            let m = read_u32(buf, &mut p);
            merges.entry((l, r)).or_insert((rank as u32, m));
        }

        let mut special_tokens = Vec::with_capacity(special_len);
        for _ in 0..special_len {
            let id = read_u32(buf, &mut p);
            let len = read_u16(buf, &mut p) as usize;
            let s = std::str::from_utf8(&buf[p..p + len])
                .map_err(|e| format!("bad special utf8: {e}"))?
                .to_string();
            p += len;
            special_tokens.push((s, id));
        }

        let (is_gpt2_byte_bpe, add_bos_default) = if p < buf.len() {
            let f = buf[p];
            ((f & 1) != 0, (f & 2) != 0)
        } else {
            (false, true)
        };

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            special_tokens,
            byte_tokens,
            bos_id,
            eos_id,
            is_gpt2_byte_bpe,
            add_bos_default,
        })
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && self.add_bos_default {
            out.push(self.bos_id);
        }
        // Split around special tokens verbatim
        let mut rest = text;
        while !rest.is_empty() {
            let mut best_pos: Option<(usize, usize, u32)> = None;
            for (sp, id) in &self.special_tokens {
                if let Some(idx) = rest.find(sp.as_str()) {
                    let take = match best_pos {
                        None => true,
                        Some((bp, blen, _)) => idx < bp || (idx == bp && sp.len() > blen),
                    };
                    if take {
                        best_pos = Some((idx, sp.len(), *id));
                    }
                }
            }
            if let Some((idx, len, id)) = best_pos {
                if idx > 0 {
                    self.encode_bpe_segment(&rest[..idx], &mut out);
                }
                out.push(id);
                rest = &rest[idx + len..];
            } else {
                self.encode_bpe_segment(rest, &mut out);
                break;
            }
        }
        out
    }

    fn run_bpe_merges(&self, ids: &mut Vec<u32>) {
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                        best_merged = merged;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            ids[best_idx] = best_merged;
            ids.remove(best_idx + 1);
        }
    }

    fn encode_gpt2_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        let mut ids: Vec<u32> = Vec::with_capacity(chunk.len());
        let mut char_buf = [0u8; 4];
        for &b in chunk.as_bytes() {
            let ch = gpt2_byte_to_char(b);
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                ids.push(id);
            }
        }
        self.run_bpe_merges(&mut ids);
        out.extend_from_slice(&ids);
    }

    fn encode_bpe_segment(&self, seg: &str, out: &mut Vec<u32>) {
        if self.is_gpt2_byte_bpe {
            // Qwen/GPT-2 pre-tokenization: split into word/number/punct/newline chunks (leading space attaches to word)
            let bytes = seg.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                let start = i;
                let ch = seg[i..].chars().next().unwrap();
                if ch == '\n' || ch == '\r' {
                    i += ch.len_utf8();
                    while i < bytes.len() && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                        i += 1;
                    }
                } else if ch == ' ' {
                    i += 1;
                    if i < bytes.len() {
                        let next = seg[i..].chars().next().unwrap();
                        if next.is_alphabetic() {
                            while i < bytes.len() {
                                let c = seg[i..].chars().next().unwrap();
                                if c.is_alphabetic() { i += c.len_utf8(); } else { break; }
                            }
                        } else if next.is_ascii_digit() {
                            i += 1; // Qwen splits digits individually!
                        } else if !next.is_whitespace() {
                            while i < bytes.len() {
                                let c = seg[i..].chars().next().unwrap();
                                if !c.is_whitespace() && !c.is_alphanumeric() { i += c.len_utf8(); } else { break; }
                            }
                        }
                    }
                } else if ch.is_alphabetic() {
                    while i < bytes.len() {
                        let c = seg[i..].chars().next().unwrap();
                        if c.is_alphabetic() { i += c.len_utf8(); } else { break; }
                    }
                } else if ch.is_ascii_digit() {
                    i += 1;
                } else if ch.is_whitespace() {
                    i += ch.len_utf8();
                } else {
                    while i < bytes.len() {
                        let c = seg[i..].chars().next().unwrap();
                        if !c.is_whitespace() && !c.is_alphanumeric() { i += c.len_utf8(); } else { break; }
                    }
                }
                if i == start {
                    // Numeric but not an ASCII digit or letter (e.g. '²', '½', '٣'): its own chunk,
                    // like Qwen's single-character \p{N} split. Without this the loop never advances.
                    i += ch.len_utf8();
                }
                self.encode_gpt2_chunk(&seg[start..i], out);
            }
            return;
        }
        // Gemma 4 normalizer: replace ' ' with '▁' (U+2581)
        let norm = seg.replace(' ', "▁");
        if norm.is_empty() {
            return;
        }
        let mut ids: Vec<u32> = Vec::with_capacity(norm.len());
        let mut char_buf = [0u8; 4];
        for ch in norm.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                ids.push(id);
            } else {
                for &b in s.as_bytes() {
                    ids.push(self.byte_tokens[b as usize]);
                }
            }
        }
        self.run_bpe_merges(&mut ids);
        out.extend_from_slice(&ids);
    }

    pub fn decode_token(&self, id: u32) -> String {
        let Some(piece) = self.vocab.get(id as usize) else {
            return String::new();
        };
        if self.is_gpt2_byte_bpe {
            if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
                return piece.clone();
            }
            let mut raw = Vec::with_capacity(piece.len());
            for ch in piece.chars() {
                if let Some(b) = gpt2_char_to_byte(ch) {
                    raw.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            return String::from_utf8_lossy(&raw).into_owned();
        }
        // Byte fallback token <0xXX>
        if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                return String::from_utf8_lossy(&[b]).into_owned();
            }
        }
        piece.replace('▁', " ")
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw_bytes = Vec::new();
        for &id in ids {
            let Some(piece) = self.vocab.get(id as usize) else {
                continue;
            };
            if self.is_gpt2_byte_bpe {
                if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
                    raw_bytes.extend_from_slice(piece.as_bytes());
                    continue;
                }
                for ch in piece.chars() {
                    if let Some(b) = gpt2_char_to_byte(ch) {
                        raw_bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                continue;
            }
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    raw_bytes.push(b);
                    continue;
                }
            }
            let replaced = piece.replace('▁', " ");
            raw_bytes.extend_from_slice(replaced.as_bytes());
        }
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Byte-level BPE tokenizer with only the 256 byte tokens and no merges.
    fn byte_only_gpt2() -> AegonTokenizer {
        let mut vocab = Vec::with_capacity(256);
        let mut token_to_id = HashMap::new();
        let mut byte_tokens = [0u32; 256];
        for b in 0..256u32 {
            let s = gpt2_byte_to_char(b as u8).to_string();
            token_to_id.insert(s.clone(), b);
            vocab.push(s);
            byte_tokens[b as usize] = b;
        }
        AegonTokenizer {
            vocab,
            token_to_id,
            merges: HashMap::new(),
            special_tokens: Vec::new(),
            byte_tokens,
            bos_id: 0,
            eos_id: 0,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
        }
    }

    #[test]
    fn gpt2_encode_terminates_on_non_ascii_numerics() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let tok = byte_only_gpt2();
            let mut out = Vec::new();
            for text in ["9\u{b2} + 12\u{b2}", "\u{b2}", "x\u{bd}y", " \u{663}\u{664}", "a\u{b2}\n"] {
                let ids = tok.encode(text, false);
                out.push((text, tok.decode(&ids)));
            }
            tx.send(out).unwrap();
        });
        let out = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("encode hung on non-ASCII numeric characters");
        for (text, decoded) in out {
            assert_eq!(decoded, text);
        }
    }
}
