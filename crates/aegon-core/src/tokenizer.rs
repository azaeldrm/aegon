use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::dory2_unicode::{Dory2CharCat, dory2_char_cat};
use crate::json::{JsonValue, parse_json};

const TOK_MAGIC: [u8; 8] = *b"AEGTOK1\0";

const REGEX_NUM_1_3: &str = r"\p{N}{1,3}";
const REGEX_CL100K_QWEN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const REGEX_CL100K_BASE: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const REGEX_QWEN35_4: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const REGEX_DORY2: &str =
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    SentencePiece = 0,
    LegacyQwenGpt2 = 0x10,
    ByteLevelGpt2 = 1,
    ByteLevelCl100kNum3 = 2,
    ByteLevelCl100k = 3,
    ByteLevelCl100kBase = 4,
    ByteLevelDory2 = 5,
}

impl PreTokenizer {
    #[inline]
    const fn flag_bits(self) -> u8 {
        match self {
            Self::SentencePiece | Self::LegacyQwenGpt2 => 0,
            Self::ByteLevelGpt2 => 1,
            Self::ByteLevelCl100kNum3 => 2,
            Self::ByteLevelCl100k => 3,
            Self::ByteLevelCl100kBase => 4,
            Self::ByteLevelDory2 => 5,
        }
    }

    #[inline]
    const fn from_flag_bits(is_gpt2: bool, bits: u8) -> Self {
        if !is_gpt2 {
            return Self::SentencePiece;
        }
        match bits {
            1 => Self::ByteLevelGpt2,
            2 => Self::ByteLevelCl100kNum3,
            3 => Self::ByteLevelCl100k,
            4 => Self::ByteLevelCl100kBase,
            5 => Self::ByteLevelDory2,
            _ => Self::LegacyQwenGpt2,
        }
    }
}

const _: () = {
    assert!(
        PreTokenizer::LegacyQwenGpt2.flag_bits() == 0,
        "LegacyQwenGpt2 must use flag bits 0 for existing AEGTOK1 compatibility"
    );
    let byte_level = [
        PreTokenizer::LegacyQwenGpt2,
        PreTokenizer::ByteLevelGpt2,
        PreTokenizer::ByteLevelCl100kNum3,
        PreTokenizer::ByteLevelCl100k,
        PreTokenizer::ByteLevelCl100kBase,
        PreTokenizer::ByteLevelDory2,
    ];
    let mut i = 0;
    while i < byte_level.len() {
        let bits = byte_level[i].flag_bits();
        assert!(bits <= 7, "PreTokenizer flag bits must fit in bits [4:2]");
        let rt = PreTokenizer::from_flag_bits(true, bits);
        assert!(
            rt as u8 == byte_level[i] as u8,
            "PreTokenizer::from_flag_bits must round-trip every byte-level variant"
        );
        i += 1;
    }
    assert!(
        PreTokenizer::from_flag_bits(false, PreTokenizer::SentencePiece.flag_bits()) as u8
            == PreTokenizer::SentencePiece as u8,
        "PreTokenizer::from_flag_bits(false, _) must decode SentencePiece"
    );
};

pub struct AegonTokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<(u32, u32), (u32, u32)>,
    pub special_tokens: Vec<(String, u32)>,
    pub byte_tokens: [u32; 256],
    pub bos_id: u32,
    pub eos_id: u32,
    pub is_gpt2_byte_bpe: bool,
    pub add_bos_default: bool,
    pub pre_tokenizer: PreTokenizer,
}

const GPT2_BYTE_TO_CHAR: [char; 256] = {
    let mut table = ['\0'; 256];
    let mut extra = 0u32;
    let mut b = 0usize;
    while b < 256 {
        let printable = (b >= b'!' as usize && b <= b'~' as usize)
            || (b >= 0xA1 && b <= 0xAC)
            || (b >= 0xAE && b <= 0xFF);
        if printable {
            table[b] = b as u8 as char;
        } else {
            table[b] = match char::from_u32(256 + extra) {
                Some(c) => c,
                None => '\0',
            };
            extra += 1;
        }
        b += 1;
    }
    table
};

const GPT2_EXTRA_TO_BYTE: [u8; 68] = {
    let mut table = [0u8; 68];
    let mut extra = 0usize;
    let mut b = 0usize;
    while b < 256 {
        let printable = (b >= b'!' as usize && b <= b'~' as usize)
            || (b >= 0xA1 && b <= 0xAC)
            || (b >= 0xAE && b <= 0xFF);
        if !printable {
            table[extra] = b as u8;
            extra += 1;
        }
        b += 1;
    }
    table
};

#[inline]
fn gpt2_byte_to_char(b: u8) -> char {
    GPT2_BYTE_TO_CHAR[b as usize]
}

#[inline]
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
        return Some(GPT2_EXTRA_TO_BYTE[(cp - 256) as usize]);
    }
    None
}

const NON_LETTER_ALPHABETIC: &[(u32, u32)] = &[
    (0x0345, 0x0345), (0x0363, 0x036F), (0x05B0, 0x05BD), (0x05BF, 0x05BF), (0x05C1, 0x05C2), (0x05C4, 0x05C5), (0x05C7, 0x05C9), (0x0610, 0x061A),
    (0x064B, 0x0657), (0x0659, 0x065F), (0x0670, 0x0670), (0x06D6, 0x06DC), (0x06E1, 0x06E4), (0x06E7, 0x06E8), (0x06ED, 0x06ED), (0x0711, 0x0711),
    (0x0730, 0x073F), (0x07A6, 0x07B0), (0x0816, 0x0817), (0x081B, 0x0823), (0x0825, 0x0827), (0x0829, 0x082C), (0x0897, 0x0897), (0x08D4, 0x08DF),
    (0x08E3, 0x08E9), (0x08F0, 0x0903), (0x093A, 0x093B), (0x093E, 0x094C), (0x094E, 0x094F), (0x0955, 0x0957), (0x0962, 0x0963), (0x0981, 0x0983),
    (0x09BE, 0x09C4), (0x09C7, 0x09C8), (0x09CB, 0x09CC), (0x09D7, 0x09D7), (0x09E2, 0x09E3), (0x0A01, 0x0A03), (0x0A3E, 0x0A42), (0x0A47, 0x0A48),
    (0x0A4B, 0x0A4C), (0x0A51, 0x0A51), (0x0A70, 0x0A71), (0x0A75, 0x0A75), (0x0A81, 0x0A83), (0x0ABE, 0x0AC5), (0x0AC7, 0x0AC9), (0x0ACB, 0x0ACC),
    (0x0AE2, 0x0AE3), (0x0AFA, 0x0AFC), (0x0B01, 0x0B03), (0x0B3E, 0x0B44), (0x0B47, 0x0B48), (0x0B4B, 0x0B4C), (0x0B56, 0x0B57), (0x0B62, 0x0B63),
    (0x0B82, 0x0B82), (0x0BBE, 0x0BC2), (0x0BC6, 0x0BC8), (0x0BCA, 0x0BCC), (0x0BD7, 0x0BD7), (0x0C00, 0x0C04), (0x0C3E, 0x0C44), (0x0C46, 0x0C48),
    (0x0C4A, 0x0C4C), (0x0C55, 0x0C56), (0x0C62, 0x0C63), (0x0C81, 0x0C83), (0x0CBE, 0x0CC4), (0x0CC6, 0x0CC8), (0x0CCA, 0x0CCC), (0x0CD5, 0x0CD6),
    (0x0CE2, 0x0CE3), (0x0CF3, 0x0CF3), (0x0D00, 0x0D03), (0x0D3E, 0x0D44), (0x0D46, 0x0D48), (0x0D4A, 0x0D4C), (0x0D57, 0x0D57), (0x0D62, 0x0D63),
    (0x0D81, 0x0D83), (0x0DCF, 0x0DD4), (0x0DD6, 0x0DD6), (0x0DD8, 0x0DDF), (0x0DF2, 0x0DF3), (0x0E31, 0x0E31), (0x0E34, 0x0E3A), (0x0E4D, 0x0E4D),
    (0x0EB1, 0x0EB1), (0x0EB4, 0x0EB9), (0x0EBB, 0x0EBC), (0x0ECD, 0x0ECD), (0x0F71, 0x0F83), (0x0F8D, 0x0F97), (0x0F99, 0x0FBC), (0x102B, 0x1036),
    (0x1038, 0x1038), (0x103B, 0x103E), (0x1056, 0x1059), (0x105E, 0x1060), (0x1062, 0x1064), (0x1067, 0x106D), (0x1071, 0x1074), (0x1082, 0x108D),
    (0x108F, 0x108F), (0x109A, 0x109D), (0x1712, 0x1713), (0x1732, 0x1733), (0x1752, 0x1753), (0x1772, 0x1773), (0x17B6, 0x17C8), (0x1885, 0x1886),
    (0x18A9, 0x18A9), (0x1920, 0x192B), (0x1930, 0x1938), (0x1A17, 0x1A1B), (0x1A55, 0x1A5E), (0x1A61, 0x1A74), (0x1ABF, 0x1AC0), (0x1ACC, 0x1ACE),
    (0x1B00, 0x1B04), (0x1B35, 0x1B43), (0x1B80, 0x1B82), (0x1BA1, 0x1BA9), (0x1BAC, 0x1BAD), (0x1BE7, 0x1BF1), (0x1C24, 0x1C36), (0x1DD3, 0x1DF4),
    (0x24B6, 0x24E9), (0x2DE0, 0x2DFF), (0xA674, 0xA67B), (0xA69E, 0xA69F), (0xA802, 0xA802), (0xA80B, 0xA80B), (0xA823, 0xA827), (0xA880, 0xA881),
    (0xA8B4, 0xA8C3), (0xA8C5, 0xA8C5), (0xA8FF, 0xA8FF), (0xA926, 0xA92A), (0xA947, 0xA952), (0xA980, 0xA983), (0xA9B4, 0xA9BF), (0xA9E5, 0xA9E5),
    (0xAA29, 0xAA36), (0xAA43, 0xAA43), (0xAA4C, 0xAA4D), (0xAA7B, 0xAA7D), (0xAAB0, 0xAAB0), (0xAAB2, 0xAAB4), (0xAAB7, 0xAAB8), (0xAABE, 0xAABE),
    (0xAAEB, 0xAAEF), (0xAAF5, 0xAAF5), (0xABE3, 0xABEA), (0xFB1E, 0xFB1E), (0x10376, 0x1037A), (0x10A01, 0x10A03), (0x10A05, 0x10A06), (0x10A0C, 0x10A0F),
    (0x10D24, 0x10D27), (0x10D69, 0x10D69), (0x10EAB, 0x10EAC), (0x10ECB, 0x10ECD), (0x10EF3, 0x10EF3), (0x10EF5, 0x10EF5), (0x10EF7, 0x10EF8), (0x10EFA, 0x10EFC),
    (0x11000, 0x11002), (0x11038, 0x11045), (0x11073, 0x11074), (0x11080, 0x11082), (0x110B0, 0x110B8), (0x110C2, 0x110C2), (0x11100, 0x11102), (0x11127, 0x11132),
    (0x11145, 0x11146), (0x11180, 0x11182), (0x111B3, 0x111BF), (0x111CE, 0x111CF), (0x1122C, 0x11234), (0x11237, 0x11237), (0x1123E, 0x1123E), (0x11241, 0x11241),
    (0x112DF, 0x112E8), (0x11300, 0x11303), (0x1133E, 0x11344), (0x11347, 0x11348), (0x1134B, 0x1134C), (0x11357, 0x11357), (0x11362, 0x11363), (0x113B8, 0x113C0),
    (0x113C2, 0x113C2), (0x113C5, 0x113C5), (0x113C7, 0x113CA), (0x113CC, 0x113CD), (0x11435, 0x11441), (0x11443, 0x11445), (0x114B0, 0x114C1), (0x115AF, 0x115B5),
    (0x115B8, 0x115BE), (0x115DC, 0x115DD), (0x11630, 0x1163E), (0x11640, 0x11640), (0x116AB, 0x116B5), (0x1171D, 0x1172A), (0x1182C, 0x11838), (0x11930, 0x11935),
    (0x11937, 0x11938), (0x1193B, 0x1193C), (0x11940, 0x11940), (0x11942, 0x11942), (0x119D1, 0x119D7), (0x119DA, 0x119DF), (0x119E4, 0x119E4), (0x11A01, 0x11A0A),
    (0x11A35, 0x11A39), (0x11A3B, 0x11A3E), (0x11A51, 0x11A5B), (0x11A8A, 0x11A97), (0x11B60, 0x11B67), (0x11C2F, 0x11C36), (0x11C38, 0x11C3E), (0x11C92, 0x11CA7),
    (0x11CA9, 0x11CB6), (0x11D31, 0x11D36), (0x11D3A, 0x11D3A), (0x11D3C, 0x11D3D), (0x11D3F, 0x11D41), (0x11D43, 0x11D43), (0x11D47, 0x11D47), (0x11D8A, 0x11D8E),
    (0x11D90, 0x11D91), (0x11D93, 0x11D96), (0x11DF0, 0x11DF0), (0x11EF3, 0x11EF6), (0x11F00, 0x11F01), (0x11F03, 0x11F03), (0x11F34, 0x11F3A), (0x11F3E, 0x11F40),
    (0x1611E, 0x1612E), (0x16F4F, 0x16F4F), (0x16F51, 0x16F87), (0x16F8F, 0x16F92), (0x16FF0, 0x16FF1), (0x1BC9E, 0x1BC9E), (0x1E000, 0x1E006), (0x1E008, 0x1E018),
    (0x1E01B, 0x1E021), (0x1E023, 0x1E024), (0x1E026, 0x1E02A), (0x1E08F, 0x1E08F), (0x1E6E3, 0x1E6E3), (0x1E6E6, 0x1E6E6), (0x1E6EE, 0x1E6EF), (0x1E6F5, 0x1E6F5),
    (0x1E947, 0x1E947), (0x1F130, 0x1F149), (0x1F150, 0x1F169), (0x1F170, 0x1F189),
];

#[inline]
fn is_unicode_letter(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x80 {
        return c.is_ascii_alphabetic();
    }
    if !c.is_alphabetic() || c.is_numeric() {
        return false;
    }
    if cp < 0x0345 {
        return true;
    }
    NON_LETTER_ALPHABETIC
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_err()
}

const MARK_RANGES: &[(u32, u32)] = &[
    (0x0300, 0x036F), (0x0483, 0x0489), (0x0591, 0x05BD), (0x05BF, 0x05BF), (0x05C1, 0x05C2),
    (0x05C4, 0x05C5), (0x05C7, 0x05C7), (0x0610, 0x061A), (0x064B, 0x065F), (0x0670, 0x0670),
    (0x06D6, 0x06DC), (0x06DF, 0x06E4), (0x06E7, 0x06E8), (0x06EA, 0x06ED), (0x0711, 0x0711),
    (0x0730, 0x074A), (0x07A6, 0x07B0), (0x07EB, 0x07F3), (0x07FD, 0x07FD), (0x0816, 0x0819),
    (0x081B, 0x0823), (0x0825, 0x0827), (0x0829, 0x082D), (0x0859, 0x085B), (0x0898, 0x089F),
    (0x08CA, 0x08E1), (0x08E3, 0x0903), (0x093A, 0x093C), (0x093E, 0x094F), (0x0951, 0x0957),
    (0x0962, 0x0963), (0x0981, 0x0983), (0x09BC, 0x09BC), (0x09BE, 0x09C4), (0x09C7, 0x09C8),
    (0x09CB, 0x09CD), (0x09D7, 0x09D7), (0x09E2, 0x09E3), (0x09FE, 0x09FE), (0x0A01, 0x0A03),
    (0x0A3C, 0x0A3C), (0x0A3E, 0x0A42), (0x0A47, 0x0A48), (0x0A4B, 0x0A4D), (0x0A51, 0x0A51),
    (0x0A70, 0x0A71), (0x0A75, 0x0A75), (0x0A81, 0x0A83), (0x0ABC, 0x0ABC), (0x0ABE, 0x0AC5),
    (0x0AC7, 0x0AC9), (0x0ACB, 0x0ACD), (0x0AE2, 0x0AE3), (0x0AFA, 0x0AFF), (0x0B01, 0x0B03),
    (0x0B3C, 0x0B3C), (0x0B3E, 0x0B44), (0x0B47, 0x0B48), (0x0B4B, 0x0B4D), (0x0B55, 0x0B57),
    (0x0B62, 0x0B63), (0x0B82, 0x0B82), (0x0BBE, 0x0BC2), (0x0BC6, 0x0BC8), (0x0BCA, 0x0BCD),
    (0x0BD7, 0x0BD7), (0x0C00, 0x0C04), (0x0C3C, 0x0C3C), (0x0C3E, 0x0C44), (0x0C46, 0x0C48),
    (0x0C4A, 0x0C4D), (0x0C55, 0x0C56), (0x0C62, 0x0C63), (0x0C81, 0x0C83), (0x0CBC, 0x0CBC),
    (0x0CBE, 0x0CC4), (0x0CC6, 0x0CC8), (0x0CCA, 0x0CCD), (0x0CD5, 0x0CD6), (0x0CE2, 0x0CE3),
    (0x0CF3, 0x0CF3), (0x0D00, 0x0D03), (0x0D3B, 0x0D3C), (0x0D3E, 0x0D44), (0x0D46, 0x0D48),
    (0x0D4A, 0x0D4D), (0x0D57, 0x0D57), (0x0D62, 0x0D63), (0x0D81, 0x0D83), (0x0DCA, 0x0DCA),
    (0x0DCF, 0x0DD4), (0x0DD6, 0x0DD6), (0x0DD8, 0x0DDF), (0x0DF2, 0x0DF3), (0x0E31, 0x0E31),
    (0x0E34, 0x0E3A), (0x0E47, 0x0E4E), (0x0EB1, 0x0EB1), (0x0EB4, 0x0EBC), (0x0EC8, 0x0ECE),
    (0x0F18, 0x0F19), (0x0F35, 0x0F35), (0x0F37, 0x0F37), (0x0F39, 0x0F39), (0x0F3E, 0x0F3F),
    (0x0F71, 0x0F84), (0x0F86, 0x0F87), (0x0F8D, 0x0F97), (0x0F99, 0x0FBC), (0x0FC6, 0x0FC6),
    (0x102B, 0x103E), (0x1056, 0x1059), (0x105E, 0x1060), (0x1062, 0x1064), (0x1067, 0x106D),
    (0x1071, 0x1074), (0x1082, 0x108D), (0x108F, 0x108F), (0x109A, 0x109D), (0x135D, 0x135F),
    (0x1712, 0x1715), (0x1732, 0x1734), (0x1752, 0x1753), (0x1772, 0x1773), (0x17B4, 0x17D3),
    (0x17DD, 0x17DD), (0x180B, 0x180D), (0x180F, 0x180F), (0x1885, 0x1886), (0x18A9, 0x18A9),
    (0x1920, 0x192B), (0x1930, 0x193B), (0x1A17, 0x1A1B), (0x1A55, 0x1A5E), (0x1A60, 0x1A7C),
    (0x1A7F, 0x1A7F), (0x1AB0, 0x1ACE), (0x1B00, 0x1B04), (0x1B34, 0x1B44), (0x1B6B, 0x1B73),
    (0x1B80, 0x1B82), (0x1BA1, 0x1BAD), (0x1BE6, 0x1BF3), (0x1C24, 0x1C37), (0x1CD0, 0x1CD2),
    (0x1CD4, 0x1CE8), (0x1CED, 0x1CED), (0x1CF4, 0x1CF4), (0x1CF7, 0x1CF9), (0x1DC0, 0x1DFF),
    (0x20D0, 0x20F0), (0x2CEF, 0x2CF1), (0x2D7F, 0x2D7F), (0x2DE0, 0x2DFF), (0x302A, 0x302F),
    (0x3099, 0x309A), (0xA66F, 0xA672), (0xA674, 0xA67D), (0xA69E, 0xA69F), (0xA6F0, 0xA6F1),
    (0xA802, 0xA802), (0xA806, 0xA806), (0xA80B, 0xA80B), (0xA823, 0xA827), (0xA82C, 0xA82C),
    (0xA880, 0xA881), (0xA8B4, 0xA8C5), (0xA8E0, 0xA8F1), (0xA8FF, 0xA8FF), (0xA926, 0xA92D),
    (0xA947, 0xA953), (0xA980, 0xA983), (0xA9B3, 0xA9C0), (0xA9E5, 0xA9E5), (0xAA29, 0xAA36),
    (0xAA43, 0xAA43), (0xAA4C, 0xAA4D), (0xAA7B, 0xAA7D), (0xAAB0, 0xAAB0), (0xAAB2, 0xAAB4),
    (0xAAB7, 0xAAB8), (0xAABE, 0xAABF), (0xAAC1, 0xAAC1), (0xAAEB, 0xAAEF), (0xAAF5, 0xAAF6),
    (0xABE3, 0xABEA), (0xABEC, 0xABED), (0xFB1E, 0xFB1E), (0xFE00, 0xFE0F), (0xFE20, 0xFE2F),
    (0x101FD, 0x101FD), (0x102E0, 0x102E0), (0x10376, 0x1037A), (0x10A01, 0x10A03), (0x10A05, 0x10A06),
    (0x10A0C, 0x10A0F), (0x10A38, 0x10A3A), (0x10A3F, 0x10A3F), (0x10AE5, 0x10AE6), (0x10D24, 0x10D27),
    (0x10EAB, 0x10EAC), (0x10EFD, 0x10EFF), (0x10F46, 0x10F50), (0x10F82, 0x10F85), (0x11000, 0x11002),
    (0x11038, 0x11046), (0x11070, 0x11070), (0x11073, 0x11074), (0x1107F, 0x11082), (0x110B0, 0x110BA),
    (0x110C2, 0x110C2), (0x11100, 0x11102), (0x11127, 0x11134), (0x11145, 0x11146), (0x11173, 0x11173),
    (0x11180, 0x11182), (0x111B3, 0x111C0), (0x111C9, 0x111CC), (0x111CE, 0x111CF), (0x1122C, 0x11237),
    (0x1123E, 0x1123E), (0x11241, 0x11241), (0x112DF, 0x112EA), (0x11300, 0x11303), (0x1133B, 0x1133C),
    (0x1133E, 0x11344), (0x11347, 0x11348), (0x1134B, 0x1134D), (0x11357, 0x11357), (0x11362, 0x11363),
    (0x11366, 0x1136C), (0x11370, 0x11374), (0x11435, 0x11446), (0x1145E, 0x1145E), (0x114B0, 0x114C3),
    (0x115AF, 0x115B5), (0x115B8, 0x115C0), (0x115DC, 0x115DD), (0x11630, 0x11640), (0x116AB, 0x116B7),
    (0x1171D, 0x1172B), (0x1182C, 0x1183A), (0x11930, 0x11935), (0x11937, 0x11938), (0x1193B, 0x1193E),
    (0x11940, 0x11940), (0x11942, 0x11943), (0x119D1, 0x119D7), (0x119DA, 0x119E0), (0x119E4, 0x119E4),
    (0x11A01, 0x11A0A), (0x11A33, 0x11A39), (0x11A3B, 0x11A3E), (0x11A47, 0x11A47), (0x11A51, 0x11A5B),
    (0x11A8A, 0x11A99), (0x11C2F, 0x11C36), (0x11C38, 0x11C3F), (0x11C92, 0x11CA7), (0x11CA9, 0x11CB6),
    (0x11D31, 0x11D36), (0x11D3A, 0x11D3A), (0x11D3C, 0x11D3D), (0x11D3F, 0x11D45), (0x11D47, 0x11D47),
    (0x11D8A, 0x11D8E), (0x11D90, 0x11D91), (0x11D93, 0x11D97), (0x11EF3, 0x11EF6), (0x11F00, 0x11F01),
    (0x11F03, 0x11F03), (0x11F34, 0x11F3A), (0x11F3E, 0x11F42), (0x13440, 0x13440), (0x13447, 0x13455),
    (0x16AF0, 0x16AF4), (0x16B30, 0x16B36), (0x16F4F, 0x16F4F), (0x16F51, 0x16F87), (0x16F8F, 0x16F92),
    (0x16FE4, 0x16FE4), (0x16FF0, 0x16FF1), (0x1BC9D, 0x1BC9E), (0x1CF00, 0x1CF2D), (0x1CF30, 0x1CF46),
    (0x1D165, 0x1D169), (0x1D16D, 0x1D172), (0x1D17B, 0x1D182), (0x1D185, 0x1D18B), (0x1D1AA, 0x1D1AD),
    (0x1D242, 0x1D244), (0x1DA00, 0x1DA36), (0x1DA3B, 0x1DA6C), (0x1DA75, 0x1DA75), (0x1DA84, 0x1DA84),
    (0x1DA9B, 0x1DA9F), (0x1DAA1, 0x1DAAF), (0x1E000, 0x1E006), (0x1E008, 0x1E018), (0x1E01B, 0x1E021),
    (0x1E023, 0x1E024), (0x1E026, 0x1E02A), (0x1E08F, 0x1E08F), (0x1E130, 0x1E136), (0x1E2AE, 0x1E2AE),
    (0x1E2EC, 0x1E2EF), (0x1E4EC, 0x1E4EF), (0x1E8D0, 0x1E8D6), (0x1E944, 0x1E94A), (0xE0100, 0xE01EF),
];

const _: () = {
    assert!(!NON_LETTER_ALPHABETIC.is_empty(), "NON_LETTER_ALPHABETIC must be non-empty");
    assert!(
        NON_LETTER_ALPHABETIC[0].0 >= 0x0345,
        "NON_LETTER_ALPHABETIC must start at or above the 0x0345 fast-path guard"
    );
    let mut i = 0;
    while i < NON_LETTER_ALPHABETIC.len() {
        let (lo, hi) = NON_LETTER_ALPHABETIC[i];
        assert!(lo <= hi, "NON_LETTER_ALPHABETIC range inverted");
        if i > 0 {
            assert!(
                NON_LETTER_ALPHABETIC[i - 1].1 < lo,
                "NON_LETTER_ALPHABETIC must be strictly sorted and non-overlapping for binary search"
            );
        }
        i += 1;
    }

    assert!(!MARK_RANGES.is_empty(), "MARK_RANGES must be non-empty");
    assert!(
        MARK_RANGES[0].0 >= 0x0300,
        "MARK_RANGES must start at or above the 0x0300 fast-path guard"
    );
    let mut j = 0;
    while j < MARK_RANGES.len() {
        let (lo, hi) = MARK_RANGES[j];
        assert!(lo <= hi, "MARK_RANGES range inverted");
        if j > 0 {
            assert!(
                MARK_RANGES[j - 1].1 < lo,
                "MARK_RANGES must be strictly sorted and non-overlapping for binary search"
            );
        }
        j += 1;
    }
};

#[inline]
fn is_unicode_letter_or_mark(c: char) -> bool {
    let cp = c as u32;
    is_unicode_letter(c)
        || (cp >= 0x0300
            && MARK_RANGES
                .binary_search_by(|&(lo, hi)| {
                    if cp < lo {
                        std::cmp::Ordering::Greater
                    } else if cp > hi {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .is_ok())
}

#[inline]
fn is_unicode_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_unicode_ws(c: char) -> bool {
    c.is_whitespace()
}

fn check_byte_level_node(v: &JsonValue, expect_use_regex: bool) -> Result<(), String> {
    if v.get("type").and_then(JsonValue::as_str) != Some("ByteLevel") {
        return Err("expected ByteLevel pre_tokenizer node".into());
    }
    if v.get("add_prefix_space").and_then(JsonValue::as_bool).unwrap_or(false) {
        return Err("unsupported ByteLevel pre_tokenizer with add_prefix_space=true".into());
    }
    let use_regex = v.get("use_regex").and_then(JsonValue::as_bool).unwrap_or(true);
    if use_regex != expect_use_regex {
        return Err(format!(
            "unsupported ByteLevel pre_tokenizer with use_regex={use_regex}"
        ));
    }
    Ok(())
}

fn extract_isolated_split_regex(v: &JsonValue) -> Result<&str, String> {
    if v.get("type").and_then(JsonValue::as_str) != Some("Split") {
        return Err("expected Split pre_tokenizer node".into());
    }
    let behavior = v.get("behavior").and_then(JsonValue::as_str).unwrap_or("");
    if behavior != "Isolated" {
        return Err(format!("unsupported Split pre_tokenizer behavior '{behavior}'"));
    }
    if v.get("invert").and_then(JsonValue::as_bool).unwrap_or(false) {
        return Err("unsupported Split pre_tokenizer with invert=true".into());
    }
    v.get("pattern")
        .and_then(|p| p.get("Regex"))
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "unsupported Split pre_tokenizer pattern (expected Regex)".into())
}

fn detect_hf_pre_tokenizer(root: &JsonValue) -> Result<PreTokenizer, String> {
    let pre = match root.get("pre_tokenizer") {
        None | Some(JsonValue::Null) => return Ok(PreTokenizer::SentencePiece),
        Some(v) => v,
    };
    let ptype = pre
        .get("type")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "pre_tokenizer missing 'type'".to_string())?;

    match ptype {
        "ByteLevel" => {
            check_byte_level_node(pre, true)?;
            if !matches!(root.get("normalizer"), None | Some(JsonValue::Null)) {
                return Err("unsupported non-null normalizer with ByteLevel pre_tokenizer".into());
            }
            Ok(PreTokenizer::ByteLevelGpt2)
        }
        "Sequence" => {
            let items = pre
                .get("pretokenizers")
                .and_then(JsonValue::as_arr)
                .ok_or_else(|| "Sequence pre_tokenizer missing 'pretokenizers'".to_string())?;
            if items.len() == 3 {
                let r0 = extract_isolated_split_regex(&items[0])?;
                let r1 = extract_isolated_split_regex(&items[1])?;
                check_byte_level_node(&items[2], false)?;
                if r0 == REGEX_NUM_1_3 && r1 == REGEX_CL100K_QWEN {
                    if !matches!(root.get("normalizer"), None | Some(JsonValue::Null)) {
                        return Err(
                            "unsupported non-null normalizer with ByteLevel pre_tokenizer".into(),
                        );
                    }
                    return Ok(PreTokenizer::ByteLevelCl100kNum3);
                }
                return Err(format!(
                    "unsupported Sequence Split regexes: [{r0:?}, {r1:?}]"
                ));
            }
            if items.len() == 2 {
                let r0 = extract_isolated_split_regex(&items[0])?;
                check_byte_level_node(&items[1], false)?;
                if r0 == REGEX_QWEN35_4 {
                    let norm_ok = match root.get("normalizer") {
                        None | Some(JsonValue::Null) => true,
                        Some(n) => n.get("type").and_then(JsonValue::as_str) == Some("NFC"),
                    };
                    if !norm_ok {
                        return Err(
                            "unsupported normalizer with Qwen3.5/Qwen4 ByteLevel pre_tokenizer (expected null or NFC)"
                                .into(),
                        );
                    }
                    return Ok(PreTokenizer::LegacyQwenGpt2);
                }
                if r0 == REGEX_CL100K_QWEN || r0 == REGEX_CL100K_BASE {
                    if !matches!(root.get("normalizer"), None | Some(JsonValue::Null)) {
                        return Err(
                            "unsupported non-null normalizer with ByteLevel pre_tokenizer".into(),
                        );
                    }
                    return Ok(if r0 == REGEX_CL100K_BASE {
                        PreTokenizer::ByteLevelCl100kBase
                    } else {
                        PreTokenizer::ByteLevelCl100k
                    });
                }
                if r0 == REGEX_DORY2 {
                    if !matches!(root.get("normalizer"), None | Some(JsonValue::Null)) {
                        return Err(
                            "unsupported non-null normalizer with Dory2 ByteLevel pre_tokenizer"
                                .into(),
                        );
                    }
                    return Ok(PreTokenizer::ByteLevelDory2);
                }
                return Err(format!("unsupported Sequence Split regex: {r0:?}"));
            }
            Err(format!(
                "unsupported Sequence pre_tokenizer with {} stages",
                items.len()
            ))
        }
        "Split" => {
            let is_space_split = pre
                .get("pattern")
                .and_then(|p| p.get("String"))
                .and_then(JsonValue::as_str)
                == Some(" ");
            if is_space_split {
                Ok(PreTokenizer::SentencePiece)
            } else {
                Err("unsupported Split pre_tokenizer in tokenizer.json".into())
            }
        }
        other => Err(format!("unsupported tokenizer pre_tokenizer type '{other}'")),
    }
}

#[inline]
fn match_contraction(bytes: &[u8], i: usize, ci: bool) -> Option<usize> {
    if bytes.get(i) != Some(&b'\'') {
        return None;
    }
    let b1 = *bytes.get(i + 1)?;
    let l1 = if ci { b1.to_ascii_lowercase() } else { b1 };
    if matches!(l1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    if let Some(&b2) = bytes.get(i + 2) {
        let l2 = if ci { b2.to_ascii_lowercase() } else { b2 };
        if matches!((l1, l2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    None
}

fn split_gpt2_regex<'a>(seg: &'a str, mut emit: impl FnMut(&'a str)) {
    let bytes = seg.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        if let Some(m) = match_contraction(bytes, i, false) {
            emit(&seg[i..i + m]);
            i += m;
            continue;
        }
        let start = i;
        let ch = seg[i..].chars().next().unwrap();
        let after_first = i + ch.len_utf8();

        if is_unicode_letter(ch) {
            let mut j = after_first;
            while j < len {
                let c = seg[j..].chars().next().unwrap();
                if is_unicode_letter(c) {
                    j += c.len_utf8();
                } else {
                    break;
                }
            }
            emit(&seg[start..j]);
            i = j;
            continue;
        }
        if ch == ' ' && after_first < len {
            let next_c = seg[after_first..].chars().next().unwrap();
            if is_unicode_letter(next_c) {
                let mut j = after_first + next_c.len_utf8();
                while j < len {
                    let c = seg[j..].chars().next().unwrap();
                    if is_unicode_letter(c) {
                        j += c.len_utf8();
                    } else {
                        break;
                    }
                }
                emit(&seg[start..j]);
                i = j;
                continue;
            }
            if is_unicode_number(next_c) {
                let mut j = after_first + next_c.len_utf8();
                while j < len {
                    let c = seg[j..].chars().next().unwrap();
                    if is_unicode_number(c) {
                        j += c.len_utf8();
                    } else {
                        break;
                    }
                }
                emit(&seg[start..j]);
                i = j;
                continue;
            }
            if !is_unicode_ws(next_c) {
                let mut j = after_first + next_c.len_utf8();
                while j < len {
                    let c = seg[j..].chars().next().unwrap();
                    if !is_unicode_ws(c) && !is_unicode_letter(c) && !is_unicode_number(c) {
                        j += c.len_utf8();
                    } else {
                        break;
                    }
                }
                emit(&seg[start..j]);
                i = j;
                continue;
            }
        }

        if is_unicode_number(ch) {
            let mut j = after_first;
            while j < len {
                let c = seg[j..].chars().next().unwrap();
                if is_unicode_number(c) {
                    j += c.len_utf8();
                } else {
                    break;
                }
            }
            emit(&seg[start..j]);
            i = j;
            continue;
        }

        if !is_unicode_ws(ch) {
            let mut j = after_first;
            while j < len {
                let c = seg[j..].chars().next().unwrap();
                if !is_unicode_ws(c) && !is_unicode_letter(c) && !is_unicode_number(c) {
                    j += c.len_utf8();
                } else {
                    break;
                }
            }
            emit(&seg[start..j]);
            i = j;
            continue;
        }

        let mut j = after_first;
        let mut prev_j = start;
        while j < len {
            let c = seg[j..].chars().next().unwrap();
            if is_unicode_ws(c) {
                prev_j = j;
                j += c.len_utf8();
            } else {
                break;
            }
        }
        let end = if j == len {
            j
        } else if prev_j > start {
            prev_j
        } else {
            j
        };
        emit(&seg[start..end]);
        i = end;
    }
}

fn split_cl100k_regex<'a>(seg: &'a str, max_digits: usize, emit: impl FnMut(&'a str)) {
    split_cl100k_with(seg, max_digits, is_unicode_letter, emit);
}

fn split_qwen35_regex<'a>(seg: &'a str, emit: impl FnMut(&'a str)) {
    split_cl100k_with(seg, 1, is_unicode_letter_or_mark, emit);
}

#[inline]
fn is_dory2_l(cat: Dory2CharCat) -> bool {
    matches!(cat, Dory2CharCat::LuLt | Dory2CharCat::Ll | Dory2CharCat::LmLo)
}

#[inline]
fn is_dory2_u(cat: Dory2CharCat) -> bool {
    matches!(cat, Dory2CharCat::LuLt | Dory2CharCat::LmLo | Dory2CharCat::Mark)
}

#[inline]
fn is_dory2_w(cat: Dory2CharCat) -> bool {
    matches!(cat, Dory2CharCat::Ll | Dory2CharCat::LmLo | Dory2CharCat::Mark)
}

#[inline]
fn is_dory2_prefix(c: char, cat: Dory2CharCat) -> bool {
    c != '\r' && c != '\n' && !is_dory2_l(cat) && cat != Dory2CharCat::Number
}

#[inline]
fn is_dory2_punct(c: char, cat: Dory2CharCat) -> bool {
    !is_unicode_ws(c) && !is_dory2_l(cat) && cat != Dory2CharCat::Number
}

fn dory2_match_u_star_w_plus(seg: &str, start: usize) -> Option<usize> {
    let len = seg.len();
    let mut j = start;
    let mut last_w_end: Option<usize> = None;
    while j < len {
        let c = seg[j..].chars().next().unwrap();
        let cat = dory2_char_cat(c);
        if is_dory2_u(cat) {
            j += c.len_utf8();
            if is_dory2_w(cat) {
                last_w_end = Some(j);
            }
        } else {
            break;
        }
    }
    if j < len {
        let c = seg[j..].chars().next().unwrap();
        let cat = dory2_char_cat(c);
        if is_dory2_w(cat) {
            j += c.len_utf8();
            while j < len {
                let c2 = seg[j..].chars().next().unwrap();
                if is_dory2_w(dory2_char_cat(c2)) {
                    j += c2.len_utf8();
                } else {
                    break;
                }
            }
            return Some(j);
        }
    }
    last_w_end
}

fn dory2_match_u_plus_w_star(seg: &str, start: usize) -> Option<usize> {
    let len = seg.len();
    if start >= len {
        return None;
    }
    let c0 = seg[start..].chars().next().unwrap();
    if !is_dory2_u(dory2_char_cat(c0)) {
        return None;
    }
    let mut j = start + c0.len_utf8();
    while j < len {
        let c = seg[j..].chars().next().unwrap();
        if is_dory2_u(dory2_char_cat(c)) {
            j += c.len_utf8();
        } else {
            break;
        }
    }
    while j < len {
        let c = seg[j..].chars().next().unwrap();
        if is_dory2_w(dory2_char_cat(c)) {
            j += c.len_utf8();
        } else {
            break;
        }
    }
    Some(j)
}

fn split_dory2_regex<'a>(seg: &'a str, mut emit: impl FnMut(&'a str)) {
    let bytes = seg.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        let start = i;
        let ch = seg[i..].chars().next().unwrap();
        let cat = dory2_char_cat(ch);
        let after_first = i + ch.len_utf8();
        let pref = is_dory2_prefix(ch, cat);

        let b1 = if pref {
            dory2_match_u_star_w_plus(seg, after_first)
                .or_else(|| dory2_match_u_star_w_plus(seg, start))
        } else {
            dory2_match_u_star_w_plus(seg, start)
        };
        if let Some(end) = b1 {
            emit(&seg[start..end]);
            i = end;
            continue;
        }

        let b2 = if pref {
            dory2_match_u_plus_w_star(seg, after_first)
                .or_else(|| dory2_match_u_plus_w_star(seg, start))
        } else {
            dory2_match_u_plus_w_star(seg, start)
        };
        if let Some(end) = b2 {
            emit(&seg[start..end]);
            i = end;
            continue;
        }

        if cat == Dory2CharCat::Number {
            emit(&seg[start..after_first]);
            i = after_first;
            continue;
        }

        let match_punct = if is_dory2_punct(ch, cat) {
            Some(after_first)
        } else if ch == ' ' && after_first < len {
            let nc = seg[after_first..].chars().next().unwrap();
            if is_dory2_punct(nc, dory2_char_cat(nc)) {
                Some(after_first + nc.len_utf8())
            } else {
                None
            }
        } else {
            None
        };
        if let Some(mut j) = match_punct {
            while j < len {
                let c = seg[j..].chars().next().unwrap();
                if is_dory2_punct(c, dory2_char_cat(c)) {
                    j += c.len_utf8();
                } else {
                    break;
                }
            }
            while j < len && matches!(bytes[j], b'\r' | b'\n' | b'/') {
                j += 1;
            }
            emit(&seg[start..j]);
            i = j;
            continue;
        }

        let mut j = after_first;
        let mut prev_j = start;
        let mut last_nl_end = if ch == '\r' || ch == '\n' {
            Some(after_first)
        } else {
            None
        };
        while j < len {
            let c = seg[j..].chars().next().unwrap();
            if is_unicode_ws(c) {
                prev_j = j;
                let nj = j + c.len_utf8();
                if c == '\r' || c == '\n' {
                    last_nl_end = Some(nj);
                }
                j = nj;
            } else {
                break;
            }
        }
        let end = if let Some(nl_end) = last_nl_end {
            nl_end
        } else if j == len {
            j
        } else if prev_j > start {
            prev_j
        } else {
            j
        };
        emit(&seg[start..end]);
        i = end;
    }
}

fn split_cl100k_with<'a>(
    seg: &'a str,
    max_digits: usize,
    is_word: impl Fn(char) -> bool,
    mut emit: impl FnMut(&'a str),
) {
    let bytes = seg.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        if let Some(m) = match_contraction(bytes, i, true) {
            emit(&seg[i..i + m]);
            i += m;
            continue;
        }
        let start = i;
        let ch = seg[i..].chars().next().unwrap();
        let after_first = i + ch.len_utf8();

        if is_word(ch) {
            let mut j = after_first;
            while j < len {
                let c = seg[j..].chars().next().unwrap();
                if is_word(c) {
                    j += c.len_utf8();
                } else {
                    break;
                }
            }
            emit(&seg[start..j]);
            i = j;
            continue;
        }
        if ch != '\r' && ch != '\n' && !is_unicode_number(ch) && after_first < len {
            let next_c = seg[after_first..].chars().next().unwrap();
            if is_word(next_c) {
                let mut j = after_first + next_c.len_utf8();
                while j < len {
                    let c = seg[j..].chars().next().unwrap();
                    if is_word(c) {
                        j += c.len_utf8();
                    } else {
                        break;
                    }
                }
                emit(&seg[start..j]);
                i = j;
                continue;
            }
        }

        if is_unicode_number(ch) {
            let mut j = after_first;
            let mut count = 1usize;
            while j < len && count < max_digits {
                let c = seg[j..].chars().next().unwrap();
                if is_unicode_number(c) {
                    j += c.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            emit(&seg[start..j]);
            i = j;
            continue;
        }

        let match_punct = if !is_unicode_ws(ch) {
            Some(after_first)
        } else if ch == ' ' && after_first < len {
            let nc = seg[after_first..].chars().next().unwrap();
            if !is_unicode_ws(nc) && !is_word(nc) && !is_unicode_number(nc) {
                Some(after_first + nc.len_utf8())
            } else {
                None
            }
        } else {
            None
        };
        if let Some(mut j) = match_punct {
            while j < len {
                let c = seg[j..].chars().next().unwrap();
                if !is_unicode_ws(c) && !is_word(c) && !is_unicode_number(c) {
                    j += c.len_utf8();
                } else {
                    break;
                }
            }
            while j < len && (bytes[j] == b'\r' || bytes[j] == b'\n') {
                j += 1;
            }
            emit(&seg[start..j]);
            i = j;
            continue;
        }

        let mut j = after_first;
        let mut prev_j = start;
        let mut last_nl_end = if ch == '\r' || ch == '\n' {
            Some(after_first)
        } else {
            None
        };
        while j < len {
            let c = seg[j..].chars().next().unwrap();
            if is_unicode_ws(c) {
                prev_j = j;
                let nj = j + c.len_utf8();
                if c == '\r' || c == '\n' {
                    last_nl_end = Some(nj);
                }
                j = nj;
            } else {
                break;
            }
        }
        let end = if let Some(nl_end) = last_nl_end {
            nl_end
        } else if j == len {
            j
        } else if prev_j > start {
            prev_j
        } else {
            j
        };
        emit(&seg[start..end]);
        i = end;
    }
}

fn split_num3_then_cl100k<'a>(seg: &'a str, mut emit: impl FnMut(&'a str)) {
    let len = seg.len();
    let mut i = 0usize;
    let mut non_num_start = 0usize;
    while i < len {
        let ch = seg[i..].chars().next().unwrap();
        if is_unicode_number(ch) {
            if i > non_num_start {
                split_cl100k_regex(&seg[non_num_start..i], usize::MAX, &mut emit);
            }
            let num_start = i;
            let mut count = 0usize;
            while i < len && count < 3 {
                let c = seg[i..].chars().next().unwrap();
                if is_unicode_number(c) {
                    i += c.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            emit(&seg[num_start..i]);
            non_num_start = i;
        } else {
            i += ch.len_utf8();
        }
    }
    if non_num_start < len {
        split_cl100k_regex(&seg[non_num_start..], usize::MAX, &mut emit);
    }
}

impl AegonTokenizer {
    pub fn compile_hf_json(json_bytes: &[u8]) -> Result<Vec<u8>, String> {
        Self::compile_hf_json_with_config(json_bytes, None, None, None)
    }

    pub fn compile_hf_json_with_config(
        json_bytes: &[u8],
        bos_override: Option<u32>,
        eos_override: Option<u32>,
        add_bos_override: Option<bool>,
    ) -> Result<Vec<u8>, String> {
        let root = parse_json(json_bytes)?;
        let pretok = detect_hf_pre_tokenizer(&root)?;
        let is_byte_level = pretok != PreTokenizer::SentencePiece;

        let model = root.get("model").ok_or("missing model in tokenizer.json")?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_obj())
            .ok_or("missing model.vocab")?;

        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        let mut max_added_id = 0usize;
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_arr()) {
            for item in arr {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(|v| v.as_str()),
                    item.get("id").and_then(|v| v.as_u64()),
                ) {
                    if !content.is_empty() {
                        special_tokens.push((content.to_string(), id as u32));
                    }
                    let idu = id as usize;
                    if idu + 1 > max_added_id {
                        max_added_id = idu + 1;
                    }
                }
            }
        }
        special_tokens.sort_by_key(|t| std::cmp::Reverse(t.0.len()));

        let mut max_vocab_id = vocab_obj.len();
        for id_val in vocab_obj.values() {
            let id = id_val.as_usize().ok_or("bad vocab id")?;
            if id + 1 > max_vocab_id {
                max_vocab_id = id + 1;
            }
        }
        let vocab_size = max_vocab_id.max(max_added_id);
        let mut vocab = vec![String::new(); vocab_size];
        let mut tok_to_id: HashMap<&str, u32> = HashMap::with_capacity(vocab_size);
        for (tok, id_val) in vocab_obj {
            let id = id_val.as_usize().ok_or("bad vocab id")?;
            if id < vocab_size {
                vocab[id] = tok.clone();
                tok_to_id.insert(tok.as_str(), id as u32);
            }
        }
        for (content, id) in &special_tokens {
            let idu = *id as usize;
            if idu < vocab_size && vocab[idu].is_empty() {
                vocab[idu] = content.clone();
            }
        }

        let mut byte_tokens = [0u32; 256];
        if !is_byte_level {
            for b in 0..256usize {
                let name = format!("<0x{b:02X}>");
                if let Some(&id) = tok_to_id.get(name.as_str()) {
                    byte_tokens[b] = id;
                }
            }
        }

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

        let lookup_special = |name: &str| -> Option<u32> {
            tok_to_id
                .get(name)
                .copied()
                .or_else(|| special_tokens.iter().find(|(s, _)| s == name).map(|(_, id)| *id))
        };
        let bos_id = bos_override
            .or_else(|| lookup_special("<bos>"))
            .or_else(|| lookup_special("<s>"))
            .unwrap_or(2);
        let eos_id = eos_override
            .or_else(|| lookup_special("<eos>"))
            .or_else(|| lookup_special("</s>"))
            .or_else(|| lookup_special("<|im_end|>"))
            .unwrap_or(1);

        let mut out = Vec::with_capacity(10 * 1024 * 1024);
        out.extend_from_slice(&TOK_MAGIC);
        out.extend_from_slice(&(vocab.len() as u32).to_le_bytes());
        out.extend_from_slice(&(merges.len() as u32).to_le_bytes());
        out.extend_from_slice(&(special_tokens.len() as u32).to_le_bytes());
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
        if is_byte_level || add_bos_override.is_some() {
            let add_bos_def = add_bos_override.unwrap_or(!is_byte_level);
            let flags: u8 = (is_byte_level as u8)
                | ((add_bos_def as u8) << 1)
                | ((pretok.flag_bits() & 0x07) << 2);
            out.push(flags);
        }
        Ok(out)
    }

    pub fn from_hf_qwen_dir(
        model_dir: &std::path::Path,
        pad_vocab_size: usize,
    ) -> Result<Self, String> {
        let tok_json_path = if model_dir.join("tokenizer.json").exists() {
            model_dir.join("tokenizer.json")
        } else if model_dir.join("tokenizer-compat").join("tokenizer.json").exists() {
            model_dir.join("tokenizer-compat").join("tokenizer.json")
        } else {
            return Err(format!(
                "missing tokenizer.json (and tokenizer-compat/tokenizer.json) in {}",
                model_dir.display()
            ));
        };
        let json_bytes = std::fs::read(&tok_json_path)
            .map_err(|e| format!("read {}: {e}", tok_json_path.display()))?;
        let root = parse_json(&json_bytes)?;
        let pre_tokenizer = detect_hf_pre_tokenizer(&root)?;
        let is_gpt2_byte_bpe = pre_tokenizer != PreTokenizer::SentencePiece;

        let tok_cfg_path = if model_dir.join("tokenizer_config.json").exists() {
            Some(model_dir.join("tokenizer_config.json"))
        } else if model_dir
            .join("tokenizer-compat")
            .join("tokenizer_config.json")
            .exists()
        {
            Some(model_dir.join("tokenizer-compat").join("tokenizer_config.json"))
        } else {
            None
        };
        let tok_cfg: Option<JsonValue> = match tok_cfg_path {
            Some(p) => {
                let bytes =
                    std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
                Some(parse_json(&bytes)?)
            }
            None => None,
        };

        let model = root.get("model").ok_or("missing model in tokenizer.json")?;
        let vocab_obj = model
            .get("vocab")
            .and_then(JsonValue::as_obj)
            .ok_or("missing model.vocab")?;

        let mut added_by_id: HashMap<u32, String> = HashMap::new();
        if let Some(arr) = root.get("added_tokens").and_then(JsonValue::as_arr) {
            for item in arr {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(JsonValue::as_str),
                    item.get("id").and_then(JsonValue::as_u64),
                )
                    && !content.is_empty()
                {
                    added_by_id.insert(id as u32, content.to_string());
                }
            }
        }
        if let Some(dec) = tok_cfg
            .as_ref()
            .and_then(|c| c.get("added_tokens_decoder"))
            .and_then(JsonValue::as_obj)
        {
            for (id_str, item) in dec {
                if let (Ok(id), Some(content)) = (
                    id_str.parse::<u32>(),
                    item.get("content").and_then(JsonValue::as_str),
                )
                    && !content.is_empty()
                {
                    added_by_id.entry(id).or_insert_with(|| content.to_string());
                }
            }
        }

        let mut special_tokens: Vec<(String, u32)> =
            added_by_id.iter().map(|(&id, s)| (s.clone(), id)).collect();
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut max_id = vocab_obj.len();
        for id_val in vocab_obj.values() {
            let id = id_val.as_usize().ok_or("bad vocab id")?;
            if id + 1 > max_id {
                max_id = id + 1;
            }
        }
        for &id in added_by_id.keys() {
            if (id as usize) + 1 > max_id {
                max_id = (id as usize) + 1;
            }
        }
        let vocab_size = max_id.max(pad_vocab_size);
        let mut vocab = vec![String::new(); vocab_size];
        let mut token_to_id: HashMap<String, u32> = HashMap::with_capacity(vocab_size);
        for (tok, id_val) in vocab_obj {
            let id = id_val.as_usize().ok_or("bad vocab id")?;
            if id < vocab_size {
                vocab[id] = tok.clone();
            }
        }
        for (&id, content) in &added_by_id {
            let idu = id as usize;
            if idu < vocab_size && vocab[idu].is_empty() {
                vocab[idu] = content.clone();
            }
        }
        for (id, slot) in vocab.iter_mut().enumerate() {
            if slot.is_empty() && id >= max_id {
                *slot = format!("[PAD{id}]");
            }
            token_to_id.insert(slot.clone(), id as u32);
        }

        let mut byte_tokens = [0u32; 256];
        if !is_gpt2_byte_bpe {
            for b in 0..256usize {
                let name = format!("<0x{b:02X}>");
                if let Some(&id) = token_to_id.get(&name) {
                    byte_tokens[b] = id;
                }
            }
        }

        let merges_arr = model
            .get("merges")
            .and_then(JsonValue::as_arr)
            .ok_or("missing model.merges")?;
        let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(merges_arr.len());
        let mut concat_buf = String::new();
        for (rank, m) in merges_arr.iter().enumerate() {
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
            if let (Some(&la), Some(&rb)) = (token_to_id.get(a), token_to_id.get(b)) {
                concat_buf.clear();
                concat_buf.push_str(a);
                concat_buf.push_str(b);
                if let Some(&mid) = token_to_id.get(&concat_buf) {
                    merges.entry((la, rb)).or_insert((rank as u32, mid));
                }
            }
        }

        let cfg_tok_str = |key: &str| -> Option<&str> {
            let v = tok_cfg.as_ref()?.get(key)?;
            v.as_str()
                .or_else(|| v.get("content").and_then(JsonValue::as_str))
        };
        let bos_id = cfg_tok_str("bos_token")
            .and_then(|s| token_to_id.get(s).copied())
            .unwrap_or(2);
        let eos_id = cfg_tok_str("eos_token")
            .and_then(|s| token_to_id.get(s).copied())
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("<|endoftext|>").copied())
            .unwrap_or(1);
        let add_bos_default = tok_cfg
            .as_ref()
            .and_then(|c| c.get("add_bos_token"))
            .and_then(JsonValue::as_bool)
            .unwrap_or(!is_gpt2_byte_bpe);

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
            pre_tokenizer,
        })
    }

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
        let flags: u8 = (self.is_gpt2_byte_bpe as u8)
            | ((self.add_bos_default as u8) << 1)
            | ((self.pre_tokenizer.flag_bits() & 0x07) << 2);
        out.push(flags);
        out
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 28 + 256 * 4 || buf[0..8] != TOK_MAGIC {
            return Err("invalid AEGTOK1 magic".into());
        }
        let mut p = 8usize;
        let read_u32 = |buf: &[u8], p: &mut usize| -> Result<u32, String> {
            let end = p
                .checked_add(4)
                .filter(|&e| e <= buf.len())
                .ok_or_else(|| "truncated AEGTOK1 buffer".to_string())?;
            let v = u32::from_le_bytes(buf[*p..end].try_into().unwrap());
            *p = end;
            Ok(v)
        };
        let read_u16 = |buf: &[u8], p: &mut usize| -> Result<u16, String> {
            let end = p
                .checked_add(2)
                .filter(|&e| e <= buf.len())
                .ok_or_else(|| "truncated AEGTOK1 buffer".to_string())?;
            let v = u16::from_le_bytes(buf[*p..end].try_into().unwrap());
            *p = end;
            Ok(v)
        };

        let vocab_len = read_u32(buf, &mut p)? as usize;
        let merges_len = read_u32(buf, &mut p)? as usize;
        let special_len = read_u32(buf, &mut p)? as usize;
        let bos_id = read_u32(buf, &mut p)?;
        let eos_id = read_u32(buf, &mut p)?;
        let mut byte_tokens = [0u32; 256];
        for bt in &mut byte_tokens {
            *bt = read_u32(buf, &mut p)?;
        }

        let min_vocab_bytes = vocab_len
            .checked_mul(2)
            .ok_or_else(|| "AEGTOK1 vocab_len overflow".to_string())?;
        let min_merges_bytes = merges_len
            .checked_mul(12)
            .ok_or_else(|| "AEGTOK1 merges_len overflow".to_string())?;
        let min_special_bytes = special_len
            .checked_mul(6)
            .ok_or_else(|| "AEGTOK1 special_len overflow".to_string())?;
        let min_total = min_vocab_bytes
            .checked_add(min_merges_bytes)
            .and_then(|v| v.checked_add(min_special_bytes))
            .ok_or_else(|| "AEGTOK1 section size overflow".to_string())?;
        if min_total > buf.len().saturating_sub(p) {
            return Err("truncated AEGTOK1 buffer: section counts exceed payload".into());
        }

        let cap_bound = 1usize << 20;
        let mut vocab = Vec::with_capacity(vocab_len.min(cap_bound));
        let mut token_to_id = HashMap::with_capacity(vocab_len.min(cap_bound));
        for id in 0..vocab_len {
            let len = read_u16(buf, &mut p)? as usize;
            let end = p
                .checked_add(len)
                .filter(|&e| e <= buf.len())
                .ok_or_else(|| "truncated AEGTOK1 vocab entry".to_string())?;
            let s = std::str::from_utf8(&buf[p..end])
                .map_err(|e| format!("bad vocab utf8: {e}"))?
                .to_string();
            p = end;
            token_to_id.insert(s.clone(), id as u32);
            vocab.push(s);
        }

        if merges_len
            .checked_mul(12)
            .is_none_or(|need| need > buf.len().saturating_sub(p))
        {
            return Err("truncated AEGTOK1 merges section".into());
        }
        let mut merges = HashMap::with_capacity(merges_len.min(cap_bound));
        for rank in 0..merges_len {
            let l = read_u32(buf, &mut p)?;
            let r = read_u32(buf, &mut p)?;
            let m = read_u32(buf, &mut p)?;
            merges.entry((l, r)).or_insert((rank as u32, m));
        }

        if special_len
            .checked_mul(6)
            .is_none_or(|need| need > buf.len().saturating_sub(p))
        {
            return Err("truncated AEGTOK1 special_tokens section".into());
        }
        let mut special_tokens = Vec::with_capacity(special_len.min(cap_bound));
        for _ in 0..special_len {
            let id = read_u32(buf, &mut p)?;
            let len = read_u16(buf, &mut p)? as usize;
            let end = p
                .checked_add(len)
                .filter(|&e| e <= buf.len())
                .ok_or_else(|| "truncated AEGTOK1 special token entry".to_string())?;
            let s = std::str::from_utf8(&buf[p..end])
                .map_err(|e| format!("bad special utf8: {e}"))?
                .to_string();
            p = end;
            special_tokens.push((s, id));
        }

        let (is_gpt2_byte_bpe, add_bos_default, pretok_bits) = if p < buf.len() {
            let f = buf[p];
            ((f & 1) != 0, (f & 2) != 0, (f >> 2) & 0x07)
        } else {
            (false, true, 0)
        };
        let pre_tokenizer = PreTokenizer::from_flag_bits(is_gpt2_byte_bpe, pretok_bits);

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
            pre_tokenizer,
        })
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        let template_bos = self.pre_tokenizer == PreTokenizer::ByteLevelCl100kNum3
            && text.starts_with("<|im_start|>");
        if add_bos && (self.add_bos_default || template_bos) {
            out.push(self.bos_id);
        }
        if text.is_empty() {
            return out;
        }
        if self.special_tokens.is_empty() {
            self.encode_bpe_segment(text, &mut out);
            return out;
        }

        let mut first_byte = [false; 256];
        let mut has_len1 = false;
        let mut prefix2: Vec<(u16, u32)> = Vec::new();
        let mut len1_tokens: Vec<(u8, u32)> = Vec::new();
        let use_prefix2 = self.special_tokens.len() > 16;

        for (idx, (sp, id)) in self.special_tokens.iter().enumerate() {
            let b = sp.as_bytes();
            if b.is_empty() {
                continue;
            }
            first_byte[b[0] as usize] = true;
            if b.len() == 1 {
                has_len1 = true;
                len1_tokens.push((b[0], *id));
            } else if use_prefix2 {
                let key = u16::from_le_bytes([b[0], b[1]]);
                prefix2.push((key, idx as u32));
            }
        }
        if use_prefix2 {
            prefix2.sort_unstable_by(|&(k1, i1), &(k2, i2)| {
                k1.cmp(&k2)
                    .then_with(|| {
                        self.special_tokens[i2 as usize]
                            .0
                            .len()
                            .cmp(&self.special_tokens[i1 as usize].0.len())
                    })
                    .then_with(|| i1.cmp(&i2))
            });
        }

        let bytes = text.as_bytes();
        let mut seg_start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            let b0 = bytes[i];
            if !first_byte[b0 as usize] {
                i += 1;
                continue;
            }
            let rem = &bytes[i..];
            let mut matched: Option<(usize, u32)> = None;

            if use_prefix2 {
                if rem.len() >= 2 {
                    let key = u16::from_le_bytes([b0, rem[1]]);
                    let pos = prefix2.partition_point(|&(k, _)| k < key);
                    for &(k, idx) in &prefix2[pos..] {
                        if k != key {
                            break;
                        }
                        let (ref sp, id) = self.special_tokens[idx as usize];
                        let sb = sp.as_bytes();
                        if sb.len() <= rem.len() && rem.starts_with(sb) {
                            matched = Some((sb.len(), id));
                            break;
                        }
                    }
                }
                if matched.is_none() && has_len1 {
                    for &(b, id) in &len1_tokens {
                        if b == b0 {
                            matched = Some((1, id));
                            break;
                        }
                    }
                }
            } else {
                for (sp, id) in &self.special_tokens {
                    let sb = sp.as_bytes();
                    if !sb.is_empty() && sb[0] == b0 && sb.len() <= rem.len() && rem.starts_with(sb)
                        && matched.is_none_or(|(mlen, _)| sb.len() > mlen)
                    {
                        matched = Some((sb.len(), *id));
                    }
                }
            }

            if let Some((mlen, id)) = matched {
                if i > seg_start {
                    self.encode_bpe_segment(&text[seg_start..i], &mut out);
                }
                out.push(id);
                i += mlen;
                seg_start = i;
            } else {
                i += 1;
            }
        }
        if seg_start < bytes.len() {
            self.encode_bpe_segment(&text[seg_start..], &mut out);
        }
        out
    }

    fn run_bpe_merges(&self, ids: &mut Vec<u32>) {
        if ids.len() < 2 {
            return;
        }
        if ids.len() <= 32 {
            while ids.len() >= 2 {
                let mut best_rank = u32::MAX;
                let mut best_idx = usize::MAX;
                let mut best_merged = 0u32;
                for i in 0..ids.len() - 1 {
                    if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1]))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_idx = i;
                        best_merged = merged;
                    }
                }
                if best_idx == usize::MAX {
                    break;
                }
                ids[best_idx] = best_merged;
                ids.remove(best_idx + 1);
            }
            return;
        }

        let n = ids.len();
        let mut tok = std::mem::take(ids);
        let mut prev: Vec<usize> = (0..n)
            .map(|i| if i == 0 { usize::MAX } else { i - 1 })
            .collect();
        let mut next: Vec<usize> = (0..n)
            .map(|i| if i + 1 == n { usize::MAX } else { i + 1 })
            .collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(n);

        for i in 0..n - 1 {
            if let Some(&(rank, _)) = self.merges.get(&(tok[i], tok[i + 1])) {
                heap.push(Reverse((rank, i)));
            }
        }

        while let Some(Reverse((rank, i))) = heap.pop() {
            if !alive[i] {
                continue;
            }
            let j = next[i];
            if j == usize::MAX || !alive[j] {
                continue;
            }
            let Some(&(cur_rank, merged)) = self.merges.get(&(tok[i], tok[j])) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }
            tok[i] = merged;
            alive[j] = false;
            let nj = next[j];
            next[i] = nj;
            if nj != usize::MAX {
                prev[nj] = i;
            }
            let pi = prev[i];
            if pi != usize::MAX
                && let Some(&(pr, _)) = self.merges.get(&(tok[pi], tok[i]))
            {
                heap.push(Reverse((pr, pi)));
            }
            if nj != usize::MAX
                && let Some(&(nr, _)) = self.merges.get(&(tok[i], tok[nj]))
            {
                heap.push(Reverse((nr, i)));
            }
        }

        ids.clear();
        let mut cur = 0usize;
        while cur != usize::MAX {
            ids.push(tok[cur]);
            cur = next[cur];
        }
    }

    fn encode_gpt2_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        if self.pre_tokenizer == PreTokenizer::ByteLevelDory2 {
            let mut mapped = String::with_capacity(chunk.len() * 2);
            for &b in chunk.as_bytes() {
                mapped.push(gpt2_byte_to_char(b));
            }
            if let Some(&id) = self.token_to_id.get(&mapped) {
                out.push(id);
                return;
            }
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
        match self.pre_tokenizer {
            PreTokenizer::ByteLevelGpt2 => {
                split_gpt2_regex(seg, |chunk| self.encode_gpt2_chunk(chunk, out));
                return;
            }
            PreTokenizer::ByteLevelCl100kNum3 => {
                split_num3_then_cl100k(seg, |chunk| self.encode_gpt2_chunk(chunk, out));
                return;
            }
            PreTokenizer::ByteLevelCl100k => {
                split_cl100k_regex(seg, usize::MAX, |chunk| self.encode_gpt2_chunk(chunk, out));
                return;
            }
            PreTokenizer::ByteLevelCl100kBase => {
                split_cl100k_regex(seg, 3, |chunk| self.encode_gpt2_chunk(chunk, out));
                return;
            }
            PreTokenizer::LegacyQwenGpt2 => {
                split_qwen35_regex(seg, |chunk| self.encode_gpt2_chunk(chunk, out));
                return;
            }
            PreTokenizer::ByteLevelDory2 => {
                split_dory2_regex(seg, |chunk| self.encode_gpt2_chunk(chunk, out));
                return;
            }
            PreTokenizer::SentencePiece => {}
        }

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
        if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>')
            && let Ok(b) = u8::from_str_radix(&piece[3..5], 16)
        {
            return String::from_utf8_lossy(&[b]).into_owned();
        }
        piece.replace('▁', " ")
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw_bytes = Vec::new();
        let special_set: Option<HashSet<u32>> =
            if self.is_gpt2_byte_bpe && ids.len() > 16 && self.special_tokens.len() > 16 {
                Some(self.special_tokens.iter().map(|(_, id)| *id).collect())
            } else {
                None
            };
        for &id in ids {
            let Some(piece) = self.vocab.get(id as usize) else {
                continue;
            };
            if self.is_gpt2_byte_bpe {
                let is_special = match &special_set {
                    Some(set) => set.contains(&id),
                    None => self.special_tokens.iter().any(|(_, sid)| *sid == id),
                };
                if is_special {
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
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>')
                && let Ok(b) = u8::from_str_radix(&piece[3..5], 16)
            {
                raw_bytes.push(b);
                continue;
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
            pre_tokenizer: PreTokenizer::LegacyQwenGpt2,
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

    fn build_byte_vocab_json(extra: &[(&str, u32)]) -> String {
        let mut entries = Vec::new();
        for b in 0u8..=255 {
            let ch = gpt2_byte_to_char(b);
            let mut s = String::new();
            match ch {
                '"' => s.push_str("\\\""),
                '\\' => s.push_str("\\\\"),
                c => s.push(c),
            }
            entries.push(format!("\"{s}\":{b}"));
        }
        for (tok, id) in extra {
            entries.push(format!("\"{tok}\":{id}"));
        }
        format!("{{{}}}", entries.join(","))
    }

    #[test]
    fn gpt2_byte_table_bijection() {
        for b in 0u8..=255 {
            let c = gpt2_byte_to_char(b);
            assert_eq!(gpt2_char_to_byte(c), Some(b));
        }
    }

    #[test]
    fn split_patterns_edge_cases() {
        fn collect_gpt2(s: &str) -> Vec<&str> {
            let mut v = Vec::new();
            split_gpt2_regex(s, |p| v.push(p));
            v
        }
        fn collect_minicpm(s: &str) -> Vec<&str> {
            let mut v = Vec::new();
            split_num3_then_cl100k(s, |p| v.push(p));
            v
        }

        assert_eq!(
            collect_gpt2("I'm you'RE they'll"),
            vec!["I", "'m", " you", "'", "RE", " they", "'ll"]
        );
        assert_eq!(
            collect_minicpm("I'm you'RE they'll"),
            vec!["I", "'m", " you", "'RE", " they", "'ll"]
        );
        assert_eq!(
            collect_minicpm("1234567 12"),
            vec!["123", "456", "7", " ", "12"]
        );
        assert_eq!(collect_gpt2("1234567 12"), vec!["1234567", " 12"]);
        assert_eq!(
            collect_minicpm("tabs\t\tand\n\nnew\r\nlines \n x"),
            vec!["tabs", "\t", "\tand", "\n\n", "new", "\r\n", "lines", " \n", " x"]
        );
        assert_eq!(
            collect_gpt2("tabs\t\tand\n\nnew\r\nlines \n x"),
            vec!["tabs", "\t", "\t", "and", "\n", "\n", "new", "\r", "\n", "lines", " \n", " x"]
        );
        assert_eq!(collect_minicpm("x²+½=Ⅷ"), vec!["x", "²", "+", "½", "=", "Ⅷ"]);
        assert_eq!(collect_gpt2("x²+½=Ⅷ"), vec!["x", "²", "+", "½", "=", "Ⅷ"]);
        assert_eq!(
            collect_minicpm("हिन्दी"),
            vec!["ह", "िन", "्द", "ी"]
        );
        assert_eq!(
            collect_gpt2("हिन्दी"),
            vec!["ह", "ि", "न", "्", "द", "ी"]
        );
    }

    #[test]
    fn compile_and_roundtrip_byte_level_with_added_tokens() {
        let vocab_json = build_byte_vocab_json(&[("hi", 256), ("Ġhi", 257), ("12", 258)]);
        let tok_json = format!(
            r#"{{
                "normalizer": null,
                "pre_tokenizer": {{
                    "type": "Sequence",
                    "pretokenizers": [
                        {{"type": "Split", "pattern": {{"Regex": "\\p{{N}}{{1,3}}"}}, "behavior": "Isolated", "invert": false}},
                        {{"type": "Split", "pattern": {{"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{{L}}\\p{{N}}]?\\p{{L}}+|\\p{{N}}+| ?[^\\s\\p{{L}}\\p{{N}}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}, "behavior": "Isolated", "invert": false}},
                        {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}}
                    ]
                }},
                "added_tokens": [
                    {{"id": 300, "content": "<|im_start|>", "special": true}},
                    {{"id": 301, "content": "<|im_end|>", "special": true}}
                ],
                "model": {{
                    "type": "BPE",
                    "vocab": {vocab_json},
                    "merges": ["h i", "Ġ hi", "1 2"]
                }}
            }}"#
        );

        let bin = AegonTokenizer::compile_hf_json_with_config(
            tok_json.as_bytes(),
            Some(0),
            Some(301),
            Some(false),
        )
        .unwrap();
        let tok = AegonTokenizer::from_bytes(&bin).unwrap();
        assert_eq!(tok.pre_tokenizer, PreTokenizer::ByteLevelCl100kNum3);
        assert_eq!(tok.vocab.len(), 302);
        assert_eq!(tok.vocab[300], "<|im_start|>");
        assert_eq!(tok.bos_id, 0);
        assert_eq!(tok.eos_id, 301);
        assert!(!tok.add_bos_default);

        let ids = tok.encode("<|im_start|>hi hi 1234<|im_end|>", false);
        assert_eq!(ids, vec![300, 256, 257, 242_u32.min(b' ' as u32), 258, b'3' as u32, b'4' as u32, 301]);
        assert_eq!(tok.decode(&ids), "<|im_start|>hi hi 1234<|im_end|>");

        let bin2 = tok.to_bytes();
        let tok2 = AegonTokenizer::from_bytes(&bin2).unwrap();
        assert_eq!(tok2.pre_tokenizer, PreTokenizer::ByteLevelCl100kNum3);
        assert_eq!(tok2.encode("<|im_start|>hi hi 1234<|im_end|>", false), ids);

        let mut with_bos = vec![0];
        with_bos.extend_from_slice(&ids);
        assert_eq!(tok2.encode("<|im_start|>hi hi 1234<|im_end|>", true), with_bos);
        assert_eq!(tok2.encode("hi hi", true), tok2.encode("hi hi", false));
        let mut lfm = AegonTokenizer::from_bytes(&bin2).unwrap();
        lfm.pre_tokenizer = PreTokenizer::ByteLevelCl100kBase;
        assert_ne!(lfm.encode("<|im_start|>hi", true).first(), Some(&0));
    }

    #[test]
    fn qwen35_split_matches_official_regex() {
        let split = |s: &str| {
            let mut v = Vec::new();
            split_qwen35_regex(s, |c| v.push(c.to_string()));
            v
        };
        assert_eq!(
            split("{\"name\": \"search_passages\", \"chapter_from\": 12}"),
            ["{\"", "name", "\":", " \"", "search", "_passages", "\",", " \"", "chapter", "_from", "\":", " ", "1", "2", "}"]
        );
        assert_eq!(
            split("self.kv_cache[i]\n\n  return x_y;\n"),
            ["self", ".kv", "_cache", "[i", "]\n\n", " ", " return", " x", "_y", ";\n"]
        );
        assert_eq!(
            split("\"she is kind\", it's DON'T"),
            ["\"she", " is", " kind", "\",", " it", "'s", " DON", "'T"]
        );
        assert_eq!(
            split("<function=find_words>\n<parameter=text>"),
            ["<function", "=find", "_words", ">\n", "<parameter", "=text", ">"]
        );
        assert_eq!(
            split("a  b\t\tc   "),
            ["a", " ", " b", "\t", "\tc", "   "]
        );
        assert_eq!(
            split("x² ½ 2026"),
            ["x", "²", " ", "½", " ", "2", "0", "2", "6"]
        );
        assert_eq!(
            split("हिन्दी में ข้อความ"),
            ["हिन्दी", " में", " ข้อความ"]
        );
        assert_eq!(
            split("e⃝x _́a"),
            ["e⃝x", " _", "́a"]
        );
    }

    #[test]
    fn reject_unknown_pre_tokenizer_pattern() {
        let vocab_json = build_byte_vocab_json(&[]);
        let bad_json = format!(
            r#"{{
                "normalizer": null,
                "pre_tokenizer": {{
                    "type": "Sequence",
                    "pretokenizers": [
                        {{"type": "Split", "pattern": {{"Regex": "[a-z]+"}}, "behavior": "Isolated", "invert": false}},
                        {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}}
                    ]
                }},
                "model": {{"type": "BPE", "vocab": {vocab_json}, "merges": []}}
            }}"#
        );
        assert!(AegonTokenizer::compile_hf_json(bad_json.as_bytes()).is_err());
    }

    #[test]
    fn heap_bpe_merges_match_quadratic_exactly() {
        let vocab_json = build_byte_vocab_json(&[("aa", 256), ("aaaa", 257), ("ab", 258)]);
        let tok_json = format!(
            r#"{{
                "normalizer": null,
                "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
                "model": {{"type": "BPE", "vocab": {vocab_json}, "merges": ["a a", "aa aa", "a b"]}}
            }}"#
        );
        let bin = AegonTokenizer::compile_hf_json(tok_json.as_bytes()).unwrap();
        let tok = AegonTokenizer::from_bytes(&bin).unwrap();
        let mut s = "a".repeat(65);
        s.push('b');
        let ids = tok.encode(&s, false);
        let mut expected = vec![257u32; 16];
        expected.push(258);
        assert_eq!(ids, expected);
        assert_eq!(tok.decode(&ids), s);
    }

    #[test]
    fn compile_and_roundtrip_cl100k_base_inline_num3() {
        let vocab_json = build_byte_vocab_json(&[
            ("12", 256),
            ("123", 257),
            ("45", 258),
            ("1234", 259),
            ("Ġhi", 260),
        ]);
        let tok_json = format!(
            r#"{{
                "normalizer": null,
                "pre_tokenizer": {{
                    "type": "Sequence",
                    "pretokenizers": [
                        {{"type": "Split", "pattern": {{"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{{L}}\\p{{N}}]?\\p{{L}}+|\\p{{N}}{{1,3}}| ?[^\\s\\p{{L}}\\p{{N}}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}, "behavior": "Isolated", "invert": false}},
                        {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}}
                    ]
                }},
                "added_tokens": [
                    {{"id": 300, "content": "<|startoftext|>", "special": true}},
                    {{"id": 301, "content": "<think>", "special": false}},
                    {{"id": 302, "content": "</think>", "special": false}}
                ],
                "model": {{
                    "type": "BPE",
                    "vocab": {vocab_json},
                    "merges": ["1 2", "12 3", "4 5", "123 4", "Ġ h", "Ġh i"]
                }}
            }}"#
        );
        let bin = AegonTokenizer::compile_hf_json_with_config(
            tok_json.as_bytes(),
            Some(300),
            Some(302),
            Some(false),
        )
        .unwrap();
        let tok = AegonTokenizer::from_bytes(&bin).unwrap();
        assert_eq!(tok.pre_tokenizer, PreTokenizer::ByteLevelCl100kBase);
        let ids = tok.encode("<|startoftext|><think></think>12345", false);
        assert_eq!(ids, vec![300, 301, 302, 257, 258]);
        assert_eq!(tok.decode(&ids), "<|startoftext|><think></think>12345");
        let rt = AegonTokenizer::from_bytes(&tok.to_bytes()).unwrap();
        assert_eq!(rt.pre_tokenizer, PreTokenizer::ByteLevelCl100kBase);
        assert_eq!(rt.encode("<|startoftext|><think></think>12345", false), ids);
    }

    #[test]
    fn hf_fixture_exact_match_if_configured() {
        let Ok(tok_path) = std::env::var("AEGON_TEST_HF_TOKENIZER") else {
            return;
        };
        let raw = std::fs::read(&tok_path).expect("read tokenizer.json");
        let bin = AegonTokenizer::compile_hf_json(&raw).expect("compile_hf_json");
        let tok = AegonTokenizer::from_bytes(&bin).expect("from_bytes");

        if let Ok(fix_path) = std::env::var("AEGON_TEST_TOK_FIXTURE") {
            let root = parse_json(&std::fs::read(&fix_path).expect("read fixture")).unwrap();
            let arr = root.as_arr().expect("fixture array");
            for (idx, item) in arr.iter().enumerate() {
                let text = item.get("text").and_then(JsonValue::as_str).unwrap();
                let want: Vec<u32> = item
                    .get("ids")
                    .and_then(JsonValue::as_arr)
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                let got = tok.encode(text, false);
                assert_eq!(got, want, "fixture case {idx} mismatch for {text:?}");
                assert_eq!(tok.decode(&got), text, "decode mismatch for case {idx}");
            }
        }
        if let Ok(ref_path) = std::env::var("AEGON_TEST_REF_JSON") {
            let root = parse_json(&std::fs::read(&ref_path).expect("read ref json")).unwrap();
            for (name, item) in root.as_obj().expect("ref object") {
                let text = item.get("text").and_then(JsonValue::as_str).unwrap();
                let want: Vec<u32> = item
                    .get("ids")
                    .and_then(JsonValue::as_arr)
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                let got = tok.encode(text, false);
                assert_eq!(got, want, "ref case '{name}' mismatch");
                let got_bos = tok.encode(text, true);
                assert_eq!(got_bos, want, "ref case '{name}' add_bos=true should not prepend BOS");
            }
        }

        let big = "The quick brown fox jumps over 12345 lazy dogs in 2026! <not_special> foo_bar(x) \n".repeat(450);
        let t0 = std::time::Instant::now();
        let ids = tok.encode(&big, false);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(ids.len() >= 8000, "expected >= 8000 tokens, got {}", ids.len());
        eprintln!("8K-token encode ({} tokens): {:.2} ms", ids.len(), elapsed_ms);
    }

    #[test]
    fn from_bytes_rejects_truncated_and_corrupt_buffers() {
        let mut tok = AegonTokenizer {
            vocab: vec!["a".into(), "b".into(), "ab".into()],
            token_to_id: HashMap::new(),
            merges: HashMap::new(),
            special_tokens: vec![("<eos>".into(), 2)],
            byte_tokens: [0; 256],
            bos_id: 0,
            eos_id: 2,
            is_gpt2_byte_bpe: false,
            add_bos_default: false,
            pre_tokenizer: PreTokenizer::ByteLevelCl100kBase,
        };
        tok.merges.insert((0, 1), (0, 2));
        let valid = tok.to_bytes();
        assert!(AegonTokenizer::from_bytes(&valid).is_ok());

        for cut in 0..valid.len() - 1 {
            assert!(
                AegonTokenizer::from_bytes(&valid[..cut]).is_err(),
                "expected Err for truncation at {cut}/{}",
                valid.len()
            );
        }

        for field_off in [8usize, 12, 16] {
            let mut corrupt = valid.clone();
            corrupt[field_off..field_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(
                AegonTokenizer::from_bytes(&corrupt).is_err(),
                "expected Err for u32::MAX at offset {field_off}"
            );
        }

        let mut bad_str = valid.clone();
        let vocab_start = 28 + 256 * 4;
        bad_str[vocab_start..vocab_start + 2].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(AegonTokenizer::from_bytes(&bad_str).is_err());
    }

    #[test]
    fn dory2_split_hard_cases_match_tokenizers() {
        fn split(s: &str) -> Vec<&str> {
            let mut v = Vec::new();
            split_dory2_regex(s, |c| v.push(c));
            v
        }
        let cases: &[(&str, &[&str])] = &[
            ("", &[]),
            (" ", &[" "]),
            ("   ", &["   "]),
            ("\n", &["\n"]),
            ("\r\n\r\n", &["\r\n\r\n"]),
            ("   \n   ", &["   \n", "   "]),
            ("a  b\t\tc   ", &["a", " ", " b", "\t", "\tc", "   "]),
            ("hello world", &["hello", " world"]),
            ("Hello World", &["Hello", " World"]),
            ("HELLO WORLD", &["HELLO", " WORLD"]),
            ("camelCaseIdentifier", &["camel", "Case", "Identifier"]),
            ("PascalCaseWord", &["Pascal", "Case", "Word"]),
            ("HTMLParser2026", &["HTMLParser", "2", "0", "2", "6"]),
            (
                "I'm you'RE they'll don't",
                &["I", "'m", " you", "'RE", " they", "'ll", " don", "'t"],
            ),
            ("1234567890", &["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]),
            (
                "x² + ½ = Ⅷ + ٠١٢٣ + ०१२३",
                &[
                    "x", "²", " +", " ", "½", " =", " ", "Ⅷ", " +", " ", "٠", "١", "٢", "٣",
                    " +", " ", "०", "१", "२", "३",
                ],
            ),
            (
                "foo_bar(x, y) -> Result<Vec<u32>, String>",
                &[
                    "foo", "_bar", "(x", ",", " y", ")", " ->", " Result", "<Vec", "<u", "3",
                    "2", ">,", " String", ">",
                ],
            ),
            (":\n///\r\n//a", &[":\n///\r\n//", "a"]),
            (" /path/to/file\n/next", &[" /", "path", "/to", "/file", "\n", "/next"]),
            (
                "http://example.com/a/b\n/",
                &["http", "://", "example", ".com", "/a", "/b", "\n", "/"],
            ),
            ("\u{0301}A", &["\u{0301}", "A"]),
            ("\u{0301}a", &["\u{0301}a"]),
            ("\u{0301}", &["\u{0301}"]),
            (" \u{0301}A", &[" \u{0301}", "A"]),
            (" \u{0301}a", &[" \u{0301}a"]),
            ("!\u{0301}!", &["!\u{0301}", "!"]),
            ("!!\u{0301}!", &["!!\u{0301}!"]),
            ("一A", &["一", "A"]),
            ("一Ab", &["一Ab"]),
            ("A一B", &["A一", "B"]),
            ("A一b", &["A一b"]),
            ("一\u{0301}A", &["一\u{0301}", "A"]),
            ("ǅa", &["ǅa"]),
            ("ǅA", &["ǅA"]),
            ("ǅǅa", &["ǅǅa"]),
            ("AǅB", &["AǅB"]),
            ("ʰA", &["ʰ", "A"]),
            ("ʰa", &["ʰa"]),
            ("AʰB", &["Aʰ", "B"]),
            (
                "हिन्दी में पाठ 2026",
                &["हिन्दी", " में", " पाठ", " ", "2", "0", "2", "6"],
            ),
            ("e\u{0301} e\u{20dd}x _\u{0301}a", &["e\u{0301}", " e\u{20dd}x", " _\u{0301}", "a"]),
            (
                "日本語とEnglishと한국어とالعربيةとΕλληνικάとКириллица",
                &[
                    "日本語とEnglishと한국어とالعربيةと",
                    "Ελληνικάと",
                    "Кириллица",
                ],
            ),
            ("😀👍🏽👨‍👩‍👧‍👦🇺🇸❤️\u{fe0f}", &["😀👍🏽👨‍👩‍👧‍👦🇺🇸❤️\u{fe0f}"]),
            ("garay \u{10D50}\u{10D70} cyr \u{1C89}\u{1C8A}", &["garay", " \u{10D50}\u{10D70}", " cyr", " \u{1C89}\u{1C8A}"]),
        ];
        for &(text, expected) in cases {
            assert_eq!(split(text), expected, "dory2 split mismatch for {text:?}");
        }
    }

    #[test]
    fn dory2_compile_roundtrip_and_no_auto_bos() {
        let vocab_json = build_byte_vocab_json(&[
            ("hello", 256),
            ("Ġworld", 257),
            ("Ġdirectvocab", 258),
        ]);
        let pat_escaped = REGEX_DORY2.replace('\\', "\\\\").replace('"', "\\\"");
        let tok_json = format!(
            r#"{{
                "normalizer": null,
                "pre_tokenizer": {{
                    "type": "Sequence",
                    "pretokenizers": [
                        {{"type": "Split", "pattern": {{"Regex": "{pat_escaped}"}}, "behavior": "Isolated", "invert": false}},
                        {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}}
                    ]
                }},
                "added_tokens": [
                    {{"id": 300, "content": "<s>", "special": true}},
                    {{"id": 301, "content": "</s>", "special": true}},
                    {{"id": 302, "content": "<|im_start|>", "special": true}},
                    {{"id": 303, "content": "<|im_end|>", "special": true}},
                    {{"id": 304, "content": "<think>", "special": false}},
                    {{"id": 305, "content": "</think>", "special": false}}
                ],
                "model": {{
                    "type": "BPE",
                    "ignore_merges": true,
                    "vocab": {vocab_json},
                    "merges": ["h e", "he l", "hel l", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d"]
                }}
            }}"#
        );
        let bin = AegonTokenizer::compile_hf_json_with_config(
            tok_json.as_bytes(),
            Some(300),
            Some(303),
            Some(false),
        )
        .unwrap();
        let tok = AegonTokenizer::from_bytes(&bin).unwrap();
        assert_eq!(tok.pre_tokenizer, PreTokenizer::ByteLevelDory2);
        assert!(!tok.add_bos_default);

        let prompt = "<|im_start|>hello world directvocab<think></think><|im_end|>";
        let ids_no_bos = tok.encode(prompt, false);
        let ids_add_bos = tok.encode(prompt, true);
        assert_eq!(ids_no_bos, ids_add_bos);
        assert_eq!(ids_no_bos, vec![302, 256, 257, 258, 304, 305, 303]);
        assert_eq!(tok.decode(&ids_no_bos), prompt);

        let rt = AegonTokenizer::from_bytes(&tok.to_bytes()).unwrap();
        assert_eq!(rt.pre_tokenizer, PreTokenizer::ByteLevelDory2);
        assert_eq!(rt.encode(prompt, true), ids_no_bos);
    }

    #[test]
    fn dory2_hard_cases_expected_ids_if_configured() {
        let Ok(tok_path) = std::env::var("AEGON_TEST_HF_TOKENIZER") else {
            return;
        };
        let raw = std::fs::read(&tok_path).expect("read tokenizer.json");
        let bin = AegonTokenizer::compile_hf_json(&raw).expect("compile_hf_json");
        let tok = AegonTokenizer::from_bytes(&bin).expect("from_bytes");
        if tok.pre_tokenizer != PreTokenizer::ByteLevelDory2 {
            return;
        }
        let cases: &[(&str, &[u32])] = &[
            ("", &[]),
            (" ", &[1032]),
            ("   ", &[1293]),
            ("\n", &[1010]),
            ("\r\n\r\n", &[1013, 1010, 1013, 1010]),
            ("   \n   ", &[1293, 1010, 1293]),
            ("a  b\t\tc   ", &[1097, 1032, 1289, 1009, 6622, 1293]),
            ("hello world", &[29706, 4304]),
            ("Hello World", &[22177, 5325]),
            ("HELLO WORLD", &[7626, 1076, 7618, 88164]),
            ("camelCaseIdentifier", &[32587, 1299, 11139, 27162]),
            ("PascalCaseWord", &[52775, 4526, 11139, 24469]),
            ("HTMLParser2026", &[14546, 18067, 1050, 1048, 1050, 1054]),
            ("I'm you'RE they'll don't", &[1073, 4525, 1636, 1039, 3609, 2127, 7534, 2607, 2405]),
            ("1234567890", &[1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 1048]),
            (
                "x² + ½ = Ⅷ + ٠١٢٣ + ०१२३",
                &[
                    1120, 16077, 1867, 1032, 28504, 1376, 1032, 23056, 1167, 1867, 1032, 60940,
                    39812, 60407, 77729, 1867, 1032, 21383, 18118, 22734, 35462,
                ],
            ),
            (
                "foo_bar(x, y) -> Result<Vec<u32>, String>",
                &[
                    20182, 50442, 4790, 1044, 1404, 1041, 4906, 7908, 1060, 29899, 115633, 1051,
                    1050, 24482, 3000, 1062,
                ],
            ),
            (":\n///\r\n//a", &[1877, 13833, 1013, 1010, 1555, 1097]),
            (" /path/to/file\n/next", &[1987, 7368, 35466, 55998, 1010, 1047, 6651]),
            ("http://example.com/a/b\n/", &[3809, 2345, 16609, 2354, 22139, 15836, 1010, 1047]),
            ("\u{0301}A", &[1204, 1129, 1065]),
            ("\u{0301}a", &[1204, 1129, 1097]),
            ("\u{0301}", &[1204, 1129]),
            (" \u{0301}A", &[1032, 1204, 1129, 1065]),
            (" \u{0301}a", &[1032, 1204, 1129, 1097]),
            ("!\u{0301}!", &[1033, 1204, 1129, 1033]),
            ("!!\u{0301}!", &[7290, 1204, 1129, 1033]),
            ("一A", &[3087, 1065]),
            ("一Ab", &[3087, 10746]),
            ("A一B", &[1065, 3087, 1066]),
            ("A一b", &[1065, 3087, 1098]),
            ("一\u{0301}A", &[3087, 1204, 1129, 1065]),
            ("ǅa", &[1199, 1133, 1097]),
            ("ǅA", &[1199, 1133, 1065]),
            ("ǅǅa", &[1199, 1133, 1199, 1133, 1097]),
            ("AǅB", &[1065, 1199, 1133, 1066]),
            ("ʰA", &[1202, 1176, 1065]),
            ("ʰa", &[1202, 1176, 1097]),
            ("AʰB", &[1065, 1202, 1176, 1066]),
            ("हिन्दी में पाठ 2026", &[3086, 75790, 2063, 5210, 3211, 54078, 1032, 1050, 1048, 1050, 1054]),
            ("e\u{0301} e\u{20dd}x _\u{0301}a", &[1101, 1204, 1129, 1324, 1226, 1131, 1157, 1120, 1957, 1204, 1129, 1097]),
            (
                "日本語とEnglishと한국어とالعربيةとΕλληνικάとКириллица",
                &[
                    10008, 15199, 2407, 32376, 2407, 2316, 6430, 2897, 2407, 50553, 46797, 2407,
                    36742, 53660, 13865, 2407, 108548, 1964, 45515, 6205,
                ],
            ),
            (
                "garay \u{10D50}\u{10D70} cyr \u{1C89}\u{1C8A}",
                &[
                    8374, 1417, 95750, 1144, 1181, 1144, 1240, 1144, 1181, 1176, 5112, 1114,
                    71881, 1178, 1137, 1225, 1178, 1138,
                ],
            ),
            (
                "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n",
                &[10, 25708, 1010, 4568, 1584, 20351, 1046, 11, 1010, 10, 3263, 1010, 37133, 1033, 11, 1010, 10, 1503, 19464, 1010, 12, 1010],
            ),
            (
                "<|im_start|>assistant\n<think></think>Answer<|im_end|>\n",
                &[10, 1503, 19464, 1010, 12, 13, 31106, 11, 1010],
            ),
            (
                "<s></s><unk>[INST][/INST]<tool_call></tool_call><tool_response></tool_response><SPECIAL_18>",
                &[1, 2, 0, 3, 4, 14, 15, 16, 17, 18],
            ),
            (
                "<|im_start <think><|im_end|> </think",
                &[1060, 1124, 1329, 18993, 1032, 12, 11, 2259, 74045],
            ),
        ];
        for &(text, want) in cases {
            assert_eq!(tok.encode(text, false), want, "id mismatch for {text:?}");
            assert_eq!(tok.encode(text, true), want, "add_bos mismatch for {text:?}");
            assert_eq!(tok.decode(want), text, "decode mismatch for {text:?}");
        }
    }
}
