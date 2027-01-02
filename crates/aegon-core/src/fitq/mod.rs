use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::config::{DenseLayerKind, Qwen35Config, Qwen4MoeConfig, ssm_v_head_perm};
use crate::format::{AegonFile, AegonWriter, ArchId, DType, MmapFile};
use crate::json::{JsonValue, parse_json};
use crate::quant::f16_to_f32;

pub const FITQ_HASH_K0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
pub const FITQ_HASH_K1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];
pub const FITQ_PLAIN8_CODE_ID: u8 = 15;
pub const FITQ_MAX_ROT_IN: usize = 2048;
pub const FITQ_MAX_ROT_OUT: usize = 2048;
pub const FITQ_EXPERT_MAGIC: u32 = 0x4649_5451;
pub const FITQ_EXPERT_HEADER_WORDS: usize = 20;
pub const FITQ_EXPERT_HEADER_BYTES: usize = FITQ_EXPERT_HEADER_WORDS * 4;
pub const FITQ_MATRIX_MAGIC: u32 = 0x4649_544D;
pub const FITQ_MATRIX_HEADER_WORDS: usize = 16;
pub const FITQ_MATRIX_HEADER_BYTES: usize = FITQ_MATRIX_HEADER_WORDS * 4;
pub const FITQ_EXPERT_FLAG_HVX_INTERLEAVED: u32 = 1;
pub const FITQ_HVX_TILE_GROUP: usize = 32;
pub const FITQ_SECTION_ALIGN_WORDS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitqFamily {
    V16Lin,
    V16Tern,
    U4V8,
    Q2,
    Q3,
    Q4,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitqCodeSpec {
    pub id: u8,
    pub name: &'static str,
    pub family: FitqFamily,
    pub vec_len: usize,
    pub window_l: usize,
    pub ks_c: usize,
    pub f_bits: usize,
    pub sc: u32,
    pub delta: u32,
    pub words_per_tile: usize,
    pub q_max: u8,
    pub centre: f32,
    pub default_unit: f32,
}

pub const FITQ_CODES: [FitqCodeSpec; 15] = [
    FitqCodeSpec {
        id: 0,
        name: "fq0p5",
        family: FitqFamily::V16Lin,
        vec_len: 16,
        window_l: 32,
        ks_c: 8,
        f_bits: 0,
        sc: 1,
        delta: 0,
        words_per_tile: 4,
        q_max: 3,
        centre: 1.5,
        default_unit: f32::from_bits(0x3F40_BFF2),
    },
    FitqCodeSpec {
        id: 1,
        name: "fq0p75",
        family: FitqFamily::V16Tern,
        vec_len: 16,
        window_l: 32,
        ks_c: 12,
        f_bits: 0,
        sc: 1,
        delta: 0,
        words_per_tile: 6,
        q_max: 2,
        centre: 1.0,
        default_unit: f32::from_bits(0x3FA4_3882),
    },
    FitqCodeSpec {
        id: 2,
        name: "fq1",
        family: FitqFamily::U4V8,
        vec_len: 8,
        window_l: 32,
        ks_c: 8,
        f_bits: 0,
        sc: 1,
        delta: 0,
        words_per_tile: 8,
        q_max: 15,
        centre: 7.5,
        default_unit: f32::from_bits(0x3E56_958A),
    },
    FitqCodeSpec {
        id: 3,
        name: "fq1p25",
        family: FitqFamily::Q2,
        vec_len: 8,
        window_l: 32,
        ks_c: 10,
        f_bits: 0,
        sc: 1,
        delta: 0,
        words_per_tile: 10,
        q_max: 30,
        centre: 15.0,
        default_unit: f32::from_bits(0x3E18_AD25),
    },
    FitqCodeSpec {
        id: 4,
        name: "fq1p5",
        family: FitqFamily::Q2,
        vec_len: 8,
        window_l: 32,
        ks_c: 12,
        f_bits: 0,
        sc: 1,
        delta: 0,
        words_per_tile: 12,
        q_max: 30,
        centre: 15.0,
        default_unit: f32::from_bits(0x3E19_EED5),
    },
    FitqCodeSpec {
        id: 5,
        name: "fq1p75",
        family: FitqFamily::Q2,
        vec_len: 4,
        window_l: 32,
        ks_c: 7,
        f_bits: 0,
        sc: 1,
        delta: 0,
        words_per_tile: 14,
        q_max: 30,
        centre: 15.0,
        default_unit: f32::from_bits(0x3E24_ED9B),
    },
    FitqCodeSpec {
        id: 6,
        name: "fq2",
        family: FitqFamily::Q3,
        vec_len: 4,
        window_l: 32,
        ks_c: 8,
        f_bits: 0,
        sc: 1,
        delta: 0,
        words_per_tile: 16,
        q_max: 45,
        centre: 22.5,
        default_unit: f32::from_bits(0x3E00_4030),
    },
    FitqCodeSpec {
        id: 7,
        name: "fq2p5",
        family: FitqFamily::Q3,
        vec_len: 4,
        window_l: 32,
        ks_c: 10,
        f_bits: 0,
        sc: 1,
        delta: 0,
        words_per_tile: 20,
        q_max: 45,
        centre: 22.5,
        default_unit: f32::from_bits(0x3E05_617A),
    },
    FitqCodeSpec {
        id: 8,
        name: "fq3",
        family: FitqFamily::Q2,
        vec_len: 4,
        window_l: 32,
        ks_c: 8,
        f_bits: 1,
        sc: 1,
        delta: 8,
        words_per_tile: 24,
        q_max: 38,
        centre: 19.0,
        default_unit: f32::from_bits(0x3E18_A01C),
    },
    FitqCodeSpec {
        id: 9,
        name: "fq3p5",
        family: FitqFamily::Q2,
        vec_len: 4,
        window_l: 24,
        ks_c: 6,
        f_bits: 2,
        sc: 1,
        delta: 4,
        words_per_tile: 28,
        q_max: 42,
        centre: 21.0,
        default_unit: f32::from_bits(0x3E14_F4B8),
    },
    FitqCodeSpec {
        id: 10,
        name: "fq4",
        family: FitqFamily::Q3,
        vec_len: 4,
        window_l: 32,
        ks_c: 8,
        f_bits: 2,
        sc: 1,
        delta: 4,
        words_per_tile: 32,
        q_max: 57,
        centre: 28.5,
        default_unit: f32::from_bits(0x3DF6_2ACF),
    },
    FitqCodeSpec {
        id: 11,
        name: "fq4p5",
        family: FitqFamily::Q3,
        vec_len: 4,
        window_l: 32,
        ks_c: 10,
        f_bits: 2,
        sc: 1,
        delta: 4,
        words_per_tile: 36,
        q_max: 57,
        centre: 28.5,
        default_unit: f32::from_bits(0x3DFC_E181),
    },
    FitqCodeSpec {
        id: 12,
        name: "fq5",
        family: FitqFamily::Q3,
        vec_len: 4,
        window_l: 32,
        ks_c: 8,
        f_bits: 3,
        sc: 4,
        delta: 7,
        words_per_tile: 40,
        q_max: 229,
        centre: 114.5,
        default_unit: f32::from_bits(0x3D07_3D59),
    },
    FitqCodeSpec {
        id: 13,
        name: "fq5p5",
        family: FitqFamily::Q3,
        vec_len: 4,
        window_l: 24,
        ks_c: 6,
        f_bits: 4,
        sc: 3,
        delta: 4,
        words_per_tile: 44,
        q_max: 195,
        centre: 97.5,
        default_unit: f32::from_bits(0x3D1D_DC2B),
    },
    FitqCodeSpec {
        id: 14,
        name: "fq6",
        family: FitqFamily::Q4,
        vec_len: 4,
        window_l: 32,
        ks_c: 8,
        f_bits: 4,
        sc: 3,
        delta: 4,
        words_per_tile: 48,
        q_max: 240,
        centre: 120.0,
        default_unit: f32::from_bits(0x3D11_6618),
    },
];

const _: () = {
    let mut i = 0;
    while i < FITQ_CODES.len() {
        let c = FITQ_CODES[i];
        assert!(c.id as usize == i);
        assert!(256usize.is_multiple_of(c.vec_len));
        let n_steps = 256 / c.vec_len;
        assert!(n_steps <= 64);
        assert!((n_steps * c.ks_c).is_multiple_of(32));
        let wc = (n_steps * c.ks_c) / 32;
        let wf = match c.f_bits {
            0 => 0,
            1 => {
                assert!(n_steps.is_multiple_of(8));
                n_steps / 8
            }
            2 => {
                assert!(n_steps.is_multiple_of(4));
                n_steps / 4
            }
            3 => {
                assert!(n_steps.is_multiple_of(8));
                (n_steps / 8) * 3
            }
            4 => {
                assert!(n_steps.is_multiple_of(2));
                n_steps / 2
            }
            _ => panic!("unsupported f_bits"),
        };
        assert!(wc + wf == c.words_per_tile);
        let max_cv: u32 = match c.family {
            FitqFamily::V16Lin => 3,
            FitqFamily::V16Tern => 2,
            FitqFamily::U4V8 => 15,
            FitqFamily::Q2 => 30,
            FitqFamily::Q3 => 45,
            FitqFamily::Q4 => 60,
        };
        let max_fv: u32 = if c.f_bits == 0 {
            0
        } else {
            (1u32 << c.f_bits) - 1
        };
        assert!(c.sc * max_cv + c.delta * max_fv <= c.q_max as u32);
        i += 1;
    }
};

pub fn fitq_code_by_name(name: &str) -> Result<FitqCodeSpec, String> {
    if matches!(name, "t2" | "t2p5" | "t3" | "t3p5" | "t4" | "t5" | "t6") {
        return Err(format!("legacy FITQ 1.0 code '{name}' is illegal in container version 2"));
    }
    FITQ_CODES
        .iter()
        .copied()
        .find(|c| c.name == name)
        .ok_or_else(|| format!("unknown FITQ code '{name}'"))
}

pub fn fitq_code_by_id(id: u8) -> Result<FitqCodeSpec, String> {
    FITQ_CODES
        .get(id as usize)
        .copied()
        .ok_or_else(|| format!("unknown FITQ code id {id}"))
}

pub fn fitq_code_name(id: u8) -> Result<&'static str, String> {
    if id == FITQ_PLAIN8_CODE_ID {
        return Ok("plain8");
    }
    Ok(fitq_code_by_id(id)?.name)
}

pub fn interleave_streams_hvx(
    src: &[u32],
    rows: usize,
    cols: usize,
    w_words: usize,
) -> Result<Vec<u32>, String> {
    if rows == 0 || cols == 0 || !rows.is_multiple_of(16) || !cols.is_multiple_of(16) {
        return Err(format!(
            "FITQ HVX interleave shape [{rows}, {cols}] must be positive multiples of 16"
        ));
    }
    if w_words == 0 {
        return Err("FITQ HVX interleave w_words must be > 0".into());
    }
    let nt_n = rows / 16;
    let nt_k = cols / 16;
    let total = nt_k
        .checked_mul(nt_n)
        .and_then(|v| v.checked_mul(w_words))
        .ok_or_else(|| "FITQ HVX interleave size overflow".to_string())?;
    if src.len() != total {
        return Err(format!(
            "FITQ HVX interleave src len {} != expected {total}",
            src.len()
        ));
    }
    let mut dst = vec![0u32; total];
    let n_grp = nt_n.div_ceil(FITQ_HVX_TILE_GROUP);
    for grp in 0..n_grp {
        let t0 = grp * FITQ_HVX_TILE_GROUP;
        let g_tiles = (nt_n - t0).min(FITQ_HVX_TILE_GROUP);
        let grp_word_off = t0 * nt_k * w_words;
        for kt in 0..nt_k {
            for w in 0..w_words {
                let dst_base = grp_word_off + (kt * w_words + w) * g_tiles;
                for lane in 0..g_tiles {
                    dst[dst_base + lane] = src[(kt * nt_n + (t0 + lane)) * w_words + w];
                }
            }
        }
    }
    Ok(dst)
}

pub fn deinterleave_streams_hvx(
    src: &[u32],
    rows: usize,
    cols: usize,
    w_words: usize,
) -> Result<Vec<u32>, String> {
    if rows == 0 || cols == 0 || !rows.is_multiple_of(16) || !cols.is_multiple_of(16) {
        return Err(format!(
            "FITQ HVX deinterleave shape [{rows}, {cols}] must be positive multiples of 16"
        ));
    }
    if w_words == 0 {
        return Err("FITQ HVX deinterleave w_words must be > 0".into());
    }
    let nt_n = rows / 16;
    let nt_k = cols / 16;
    let total = nt_k
        .checked_mul(nt_n)
        .and_then(|v| v.checked_mul(w_words))
        .ok_or_else(|| "FITQ HVX deinterleave size overflow".to_string())?;
    if src.len() != total {
        return Err(format!(
            "FITQ HVX deinterleave src len {} != expected {total}",
            src.len()
        ));
    }
    let mut dst = vec![0u32; total];
    let n_grp = nt_n.div_ceil(FITQ_HVX_TILE_GROUP);
    for grp in 0..n_grp {
        let t0 = grp * FITQ_HVX_TILE_GROUP;
        let g_tiles = (nt_n - t0).min(FITQ_HVX_TILE_GROUP);
        let grp_word_off = t0 * nt_k * w_words;
        for kt in 0..nt_k {
            for w in 0..w_words {
                let src_base = grp_word_off + (kt * w_words + w) * g_tiles;
                for lane in 0..g_tiles {
                    dst[(kt * nt_n + (t0 + lane)) * w_words + w] = src[src_base + lane];
                }
            }
        }
    }
    Ok(dst)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitqExpertHeader {
    pub magic: u32,
    pub gu_code_id: u32,
    pub dn_code_id: u32,
    pub gu_rot_in: u32,
    pub gu_rot_out: u32,
    pub dn_rot_in: u32,
    pub dn_rot_out: u32,
    pub gu_unit_bits: u32,
    pub dn_unit_bits: u32,
    pub gu_streams_off_w: u32,
    pub gu_srow_off_w: u32,
    pub gu_out_signs_off_w: u32,
    pub dn_streams_off_w: u32,
    pub dn_srow_off_w: u32,
    pub dn_out_signs_off_w: u32,
    pub dn_in_signs_off_w: u32,
    pub gu_in_signs_off_w: u32,
    pub hs: u32,
    pub inter: u32,
    pub flags: u32,
}

impl FitqExpertHeader {
    pub fn to_bytes(&self) -> [u8; FITQ_EXPERT_HEADER_BYTES] {
        let words: [u32; FITQ_EXPERT_HEADER_WORDS] = [
            self.magic,
            self.gu_code_id,
            self.dn_code_id,
            self.gu_rot_in,
            self.gu_rot_out,
            self.dn_rot_in,
            self.dn_rot_out,
            self.gu_unit_bits,
            self.dn_unit_bits,
            self.gu_streams_off_w,
            self.gu_srow_off_w,
            self.gu_out_signs_off_w,
            self.dn_streams_off_w,
            self.dn_srow_off_w,
            self.dn_out_signs_off_w,
            self.dn_in_signs_off_w,
            self.gu_in_signs_off_w,
            self.hs,
            self.inter,
            self.flags,
        ];
        let mut out = [0u8; FITQ_EXPERT_HEADER_BYTES];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < FITQ_EXPERT_HEADER_BYTES {
            return Err(format!(
                "FITQ expert header too short: {} < {FITQ_EXPERT_HEADER_BYTES}",
                bytes.len()
            ));
        }
        if !bytes.len().is_multiple_of(FITQ_SECTION_ALIGN_WORDS * 4) {
            return Err(format!(
                "FITQ expert record length {} is not a multiple of {} bytes",
                bytes.len(),
                FITQ_SECTION_ALIGN_WORDS * 4
            ));
        }
        let rw = |i: usize| -> u32 {
            u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])
        };
        let hdr = Self {
            magic: rw(0),
            gu_code_id: rw(1),
            dn_code_id: rw(2),
            gu_rot_in: rw(3),
            gu_rot_out: rw(4),
            dn_rot_in: rw(5),
            dn_rot_out: rw(6),
            gu_unit_bits: rw(7),
            dn_unit_bits: rw(8),
            gu_streams_off_w: rw(9),
            gu_srow_off_w: rw(10),
            gu_out_signs_off_w: rw(11),
            dn_streams_off_w: rw(12),
            dn_srow_off_w: rw(13),
            dn_out_signs_off_w: rw(14),
            dn_in_signs_off_w: rw(15),
            gu_in_signs_off_w: rw(16),
            hs: rw(17),
            inter: rw(18),
            flags: rw(19),
        };
        if hdr.magic != FITQ_EXPERT_MAGIC {
            return Err(format!("bad FITQ expert header magic 0x{:08x}", hdr.magic));
        }
        if hdr.gu_code_id > FITQ_PLAIN8_CODE_ID as u32 || hdr.dn_code_id > FITQ_PLAIN8_CODE_ID as u32
        {
            return Err(format!(
                "invalid FITQ expert code ids gu={} dn={}",
                hdr.gu_code_id, hdr.dn_code_id
            ));
        }
        if !hdr.gu_rot_in.is_power_of_two() || hdr.gu_rot_in as usize > FITQ_MAX_ROT_IN {
            return Err(format!("unsupported FITQ gu_rot_in={}", hdr.gu_rot_in));
        }
        if !hdr.dn_rot_in.is_power_of_two() || hdr.dn_rot_in as usize > FITQ_MAX_ROT_IN {
            return Err(format!("unsupported FITQ dn_rot_in={}", hdr.dn_rot_in));
        }
        if !hdr.gu_rot_out.is_power_of_two() || hdr.gu_rot_out as usize > FITQ_MAX_ROT_OUT {
            return Err(format!("unsupported FITQ gu_rot_out={}", hdr.gu_rot_out));
        }
        if !hdr.dn_rot_out.is_power_of_two() || hdr.dn_rot_out as usize > FITQ_MAX_ROT_OUT {
            return Err(format!("unsupported FITQ dn_rot_out={}", hdr.dn_rot_out));
        }
        if hdr.flags != FITQ_EXPERT_FLAG_HVX_INTERLEAVED {
            return Err(format!(
                "unsupported FITQ expert flags=0x{:x} (expected 0x{:x})",
                hdr.flags, FITQ_EXPERT_FLAG_HVX_INTERLEAVED
            ));
        }
        let hs = hdr.hs as usize;
        let inter = hdr.inter as usize;
        if hs == 0 || inter == 0 || !hs.is_multiple_of(16) || !inter.is_multiple_of(16) {
            return Err(format!("invalid FITQ expert dims hs={hs} inter={inter}"));
        }
        let gu_n = 2usize
            .checked_mul(inter)
            .ok_or_else(|| "FITQ expert gu_n overflow".to_string())?;
        if !hs.is_multiple_of(hdr.gu_rot_in as usize)
            || !inter.is_multiple_of(hdr.gu_rot_out as usize)
            || !inter.is_multiple_of(hdr.dn_rot_in as usize)
            || !hs.is_multiple_of(hdr.dn_rot_out as usize)
        {
            return Err(format!(
                "FITQ expert rot blocks do not divide dims hs={hs} inter={inter} gu=({},{}) dn=({},{})",
                hdr.gu_rot_in, hdr.gu_rot_out, hdr.dn_rot_in, hdr.dn_rot_out
            ));
        }
        let gu_unit = f32::from_bits(hdr.gu_unit_bits);
        let dn_unit = f32::from_bits(hdr.dn_unit_bits);
        validate_unit(gu_unit).map_err(|e| format!("FITQ expert header gu_unit invalid: {e}"))?;
        validate_unit(dn_unit).map_err(|e| format!("FITQ expert header dn_unit invalid: {e}"))?;
        let total_w = bytes.len() / 4;
        let gu_stream_w = fitq_matrix_payload_words(hdr.gu_code_id as u8, gu_n, hs)?;
        let dn_stream_w = fitq_matrix_payload_words(hdr.dn_code_id as u8, hs, inter)?;
        let check_span = |off: u32, len: usize, align_128: bool, label: &str| -> Result<(), String> {
            let start = off as usize;
            if align_128 && !start.is_multiple_of(FITQ_SECTION_ALIGN_WORDS) {
                return Err(format!(
                    "FITQ expert {label} word offset {start} is not 128-byte aligned"
                ));
            }
            let end = start
                .checked_add(len)
                .ok_or_else(|| format!("FITQ expert {label} offset overflow"))?;
            if start < FITQ_EXPERT_HEADER_WORDS || end > total_w {
                return Err(format!(
                    "FITQ expert {label} span [{start}..{end}) out of bounds (record {total_w} words)"
                ));
            }
            Ok(())
        };
        check_span(hdr.gu_streams_off_w, gu_stream_w, true, "gu_streams")?;
        check_span(hdr.gu_srow_off_w, gu_n, true, "gu_srow")?;
        if hdr.gu_rot_out > 1 {
            check_span(hdr.gu_out_signs_off_w, gu_n.div_ceil(32), false, "gu_out_signs")?;
        }
        if hdr.gu_rot_in > 1 {
            check_span(hdr.gu_in_signs_off_w, hs.div_ceil(32), false, "gu_in_signs")?;
        }
        check_span(hdr.dn_streams_off_w, dn_stream_w, true, "dn_streams")?;
        check_span(hdr.dn_srow_off_w, hs, true, "dn_srow")?;
        if hdr.dn_rot_out > 1 {
            check_span(hdr.dn_out_signs_off_w, hs.div_ceil(32), false, "dn_out_signs")?;
        }
        if hdr.dn_rot_in > 1 {
            check_span(hdr.dn_in_signs_off_w, inter.div_ceil(32), false, "dn_in_signs")?;
        }
        let check_srow = |off_w: u32, len: usize, label: &str| -> Result<(), String> {
            let start = off_w as usize;
            for i in 0..len {
                let s = f32::from_bits(rw(start + i));
                if !s.is_finite() || s.abs() < f32::MIN_POSITIVE {
                    return Err(format!(
                        "FITQ expert {label}[{i}]={s} is not finite normal"
                    ));
                }
            }
            Ok(())
        };
        check_srow(hdr.gu_srow_off_w, gu_n, "gu_srow")?;
        check_srow(hdr.dn_srow_off_w, hs, "dn_srow")?;
        Ok(hdr)
    }

    pub fn validate_against_dims(&self, hs: usize, inter: usize) -> Result<(), String> {
        if self.hs as usize != hs || self.inter as usize != inter {
            return Err(format!(
                "FITQ expert dims ({}, {}) != model dims ({hs}, {inter})",
                self.hs, self.inter
            ));
        }
        Ok(())
    }
}

pub struct FitqMatrixPackInput<'a> {
    pub code_id: u8,
    pub rot_in: usize,
    pub rot_out: usize,
    pub unit: f32,
    pub streams_or_u8: &'a [u8],
    pub s_row: &'a [f32],
    pub out_signs_words: Option<&'a [u32]>,
    pub in_signs_words: Option<&'a [u32]>,
}

pub fn pack_fitq_expert_record_from_parts(
    hs: usize,
    inter: usize,
    gu: &FitqMatrixPackInput<'_>,
    dn: &FitqMatrixPackInput<'_>,
) -> Result<(Vec<u8>, FitqExpertHeader), String> {
    if hs == 0 || inter == 0 || !hs.is_multiple_of(16) || !inter.is_multiple_of(16) {
        return Err(format!("invalid FITQ expert dims hs={hs} inter={inter}"));
    }
    let mut out_words = vec![0u32; FITQ_EXPERT_HEADER_WORDS];
    let push_aligned = |dst: &mut Vec<u32>, src: &[u32], align_w: usize| -> u32 {
        while !dst.len().is_multiple_of(align_w) {
            dst.push(0);
        }
        let off = dst.len() as u32;
        dst.extend_from_slice(src);
        off
    };
    let push_raw_bytes = |dst: &mut Vec<u32>, raw: &[u8], align_w: usize| -> u32 {
        while !dst.len().is_multiple_of(align_w) {
            dst.push(0);
        }
        let off = dst.len() as u32;
        let nw = raw.len().div_ceil(4);
        for i in 0..nw {
            let mut b = [0u8; 4];
            let s = i * 4;
            let take = (raw.len() - s).min(4);
            b[..take].copy_from_slice(&raw[s..s + take]);
            dst.push(u32::from_le_bytes(b));
        }
        off
    };

    let mut pack_one = |m: &FitqMatrixPackInput<'_>, n: usize, k: usize, is_down: bool| -> Result<(u32, u32, u32, u32, u32, u32, u32, u32), String> {
        let label = if is_down { "down" } else { "gate_up" };
        if m.code_id > FITQ_PLAIN8_CODE_ID {
            return Err(format!("FITQ expert {label}: invalid code_id {}", m.code_id));
        }
        if !m.rot_in.is_power_of_two() || m.rot_in > FITQ_MAX_ROT_IN || !k.is_multiple_of(m.rot_in) {
            return Err(format!(
                "FITQ expert {label}: invalid rot_in={} for K={k}",
                m.rot_in
            ));
        }
        if !m.rot_out.is_power_of_two() || m.rot_out > FITQ_MAX_ROT_OUT {
            return Err(format!(
                "FITQ expert {label}: invalid rot_out={}",
                m.rot_out
            ));
        }
        if is_down {
            if !n.is_multiple_of(m.rot_out) {
                return Err(format!(
                    "FITQ expert down: rot_out={} does not divide N={n}",
                    m.rot_out
                ));
            }
        } else if !inter.is_multiple_of(m.rot_out) {
            return Err(format!(
                "FITQ expert gate_up: rot_out={} does not divide inter={inter}",
                m.rot_out
            ));
        }
        validate_linear_s_row(m.s_row, n)?;

        let (unit, streams_off) = if m.code_id == FITQ_PLAIN8_CODE_ID {
            let need_b = n
                .checked_mul(k)
                .ok_or_else(|| format!("FITQ expert {label}: plain8 size overflow"))?;
            if m.streams_or_u8.len() != need_b {
                return Err(format!(
                    "FITQ expert {label}: plain8 len {} != {need_b}",
                    m.streams_or_u8.len()
                ));
            }
            let off = push_raw_bytes(&mut out_words, m.streams_or_u8, FITQ_SECTION_ALIGN_WORDS);
            (1.0f32, off)
        } else {
            let spec = fitq_code_by_id(m.code_id)?;
            validate_unit(m.unit)?;
            let raw_words = read_u32_le_vec(m.streams_or_u8)?;
            let hvx_words = interleave_streams_hvx(&raw_words, n, k, spec.words_per_tile)?;
            let off = push_aligned(&mut out_words, &hvx_words, FITQ_SECTION_ALIGN_WORDS);
            (m.unit, off)
        };

        let mut srow_words = Vec::with_capacity(m.s_row.len());
        for &s in m.s_row {
            srow_words.push(s.to_bits());
        }
        let srow_off = push_aligned(&mut out_words, &srow_words, FITQ_SECTION_ALIGN_WORDS);

        let out_signs_off = if m.rot_out > 1 {
            let ow = m
                .out_signs_words
                .ok_or_else(|| format!("FITQ expert {label}: missing out_signs"))?;
            validate_signs_words(ow, n, m.rot_out)?;
            push_aligned(&mut out_words, ow, 4)
        } else {
            0
        };
        let in_signs_off = if m.rot_in > 1 {
            let iw = m
                .in_signs_words
                .ok_or_else(|| format!("FITQ expert {label}: missing in_signs"))?;
            validate_signs_words(iw, k, m.rot_in)?;
            push_aligned(&mut out_words, iw, 4)
        } else {
            0
        };
        Ok((
            m.code_id as u32,
            m.rot_in as u32,
            m.rot_out as u32,
            unit.to_bits(),
            streams_off,
            srow_off,
            out_signs_off,
            in_signs_off,
        ))
    };

    let (gu_cid, gu_ri, gu_ro, gu_ub, gu_st, gu_sr, gu_os, gu_is) =
        pack_one(gu, 2 * inter, hs, false)?;
    let (dn_cid, dn_ri, dn_ro, dn_ub, dn_st, dn_sr, dn_os, dn_is) =
        pack_one(dn, hs, inter, true)?;
    while !out_words.len().is_multiple_of(FITQ_SECTION_ALIGN_WORDS) {
        out_words.push(0);
    }
    let hdr = FitqExpertHeader {
        magic: FITQ_EXPERT_MAGIC,
        gu_code_id: gu_cid,
        dn_code_id: dn_cid,
        gu_rot_in: gu_ri,
        gu_rot_out: gu_ro,
        dn_rot_in: dn_ri,
        dn_rot_out: dn_ro,
        gu_unit_bits: gu_ub,
        dn_unit_bits: dn_ub,
        gu_streams_off_w: gu_st,
        gu_srow_off_w: gu_sr,
        gu_out_signs_off_w: gu_os,
        dn_streams_off_w: dn_st,
        dn_srow_off_w: dn_sr,
        dn_out_signs_off_w: dn_os,
        dn_in_signs_off_w: dn_is,
        gu_in_signs_off_w: gu_is,
        hs: hs as u32,
        inter: inter as u32,
        flags: FITQ_EXPERT_FLAG_HVX_INTERLEAVED,
    };
    let hdr_bytes = hdr.to_bytes();
    let mut bytes = vec![0u8; out_words.len() * 4];
    for (i, w) in out_words.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    bytes[..FITQ_EXPERT_HEADER_BYTES].copy_from_slice(&hdr_bytes);
    FitqExpertHeader::from_bytes(&bytes)?;
    Ok((bytes, hdr))
}

pub fn fitq_matrix_payload_words(code_id: u8, rows: usize, cols: usize) -> Result<usize, String> {
    if rows == 0 || cols == 0 || !rows.is_multiple_of(16) || !cols.is_multiple_of(16) {
        return Err(format!(
            "FITQ matrix shape [{rows}, {cols}] must be positive multiples of 16"
        ));
    }
    if code_id == FITQ_PLAIN8_CODE_ID {
        let bytes = rows
            .checked_mul(cols)
            .ok_or_else(|| "FITQ plain8 size overflow".to_string())?;
        return Ok(bytes.div_ceil(4));
    }
    let spec = fitq_code_by_id(code_id)?;
    let n_tiles = (rows / 16)
        .checked_mul(cols / 16)
        .ok_or_else(|| "FITQ tile count overflow".to_string())?;
    n_tiles
        .checked_mul(spec.words_per_tile)
        .ok_or_else(|| "FITQ stream word count overflow".to_string())
}

pub fn ring_word_counts(code: FitqCodeSpec, n_steps: usize) -> Result<(usize, usize), String> {
    if n_steps == 0 || !n_steps.is_multiple_of(4) {
        return Err(format!("FITQ ring n_steps={n_steps} must be a positive multiple of 4"));
    }
    let total_bits = n_steps
        .checked_mul(code.ks_c)
        .ok_or_else(|| "FITQ ring bit count overflow".to_string())?;
    if total_bits < code.window_l {
        return Err(format!(
            "FITQ code {} ring n_steps={n_steps} too short for L={}",
            code.name, code.window_l
        ));
    }
    let wc = total_bits.div_ceil(32);
    let wf = match code.f_bits {
        0 => 0,
        1 => n_steps.div_ceil(8),
        2 => n_steps / 4,
        3 => n_steps
            .checked_mul(3)
            .ok_or_else(|| "FITQ ring fine word count overflow".to_string())?
            .div_ceil(8),
        4 => n_steps / 2,
        other => return Err(format!("unsupported FITQ f_bits={other}")),
    };
    Ok((wc, wf))
}

#[inline]
fn get_bit_msb(words: &[u32], bit_pos: usize) -> u32 {
    (words[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1
}

pub fn decode_ring_q(
    code: FitqCodeSpec,
    n_steps: usize,
    words: &[u32],
    out_q: &mut [u8],
) -> Result<(), String> {
    let (wc, wf) = ring_word_counts(code, n_steps)?;
    let need_words = wc
        .checked_add(wf)
        .ok_or_else(|| "FITQ ring word count overflow".to_string())?;
    if words.len() < need_words {
        return Err(format!(
            "FITQ {} ring stream too short: {} < {need_words} words",
            code.name,
            words.len()
        ));
    }
    let need_vals = n_steps
        .checked_mul(code.vec_len)
        .ok_or_else(|| "FITQ ring output size overflow".to_string())?;
    if out_q.len() < need_vals {
        return Err(format!(
            "FITQ {} ring output too short: {} < {need_vals}",
            code.name,
            out_q.len()
        ));
    }
    let total_bits = n_steps
        .checked_mul(code.ks_c)
        .ok_or_else(|| "FITQ ring bit count overflow".to_string())?;
    let cpad = 32usize
        .checked_mul(wc)
        .ok_or_else(|| "FITQ ring padded bit count overflow".to_string())?
        - total_bits;
    if cpad > 0 {
        let mask = (1u32 << cpad) - 1;
        if (words[wc - 1] & mask) != 0 {
            return Err(format!(
                "FITQ {} ring has non-zero coarse pad bits 0x{:x}",
                code.name,
                words[wc - 1] & mask
            ));
        }
    }

    let mut fw = [0u32; 64];
    if n_steps > 64 {
        return Err(format!("FITQ ring n_steps={n_steps} exceeds 64"));
    }
    if code.f_bits > 0 {
        let pw = &words[wc..wc + wf];
        match code.f_bits {
            1 => {
                let ng = n_steps / 8;
                let rem = n_steps % 8;
                for g in 0..ng {
                    let u = pw[g];
                    for s in 0..8 {
                        fw[8 * g + s] = (u >> s) & 0x0101_0101;
                    }
                }
                if rem == 4 {
                    let u = pw[ng];
                    if (u & 0xF0F0_F0F0) != 0 {
                        return Err(format!(
                            "FITQ {} half-group f_bits=1 tail has non-zero pad bits 0x{:08x}",
                            code.name,
                            u & 0xF0F0_F0F0
                        ));
                    }
                    for s in 0..4 {
                        fw[8 * ng + s] = (u >> s) & 0x0101_0101;
                    }
                }
            }
            2 => {
                for g in 0..(n_steps / 4) {
                    let u = pw[g];
                    for s in 0..4 {
                        fw[4 * g + s] = (u >> (2 * s)) & 0x0303_0303;
                    }
                }
            }
            3 => {
                let ng = n_steps / 8;
                let rem = n_steps % 8;
                for g in 0..ng {
                    let u0 = pw[3 * g];
                    let u1 = pw[3 * g + 1];
                    let u2 = pw[3 * g + 2];
                    fw[8 * g] = u0 & 0x0707_0707;
                    fw[8 * g + 1] = (u0 >> 3) & 0x0707_0707;
                    fw[8 * g + 2] = u1 & 0x0707_0707;
                    fw[8 * g + 3] = (u1 >> 3) & 0x0707_0707;
                    fw[8 * g + 4] = u2 & 0x0707_0707;
                    fw[8 * g + 5] = (u2 >> 3) & 0x0707_0707;
                    fw[8 * g + 6] = ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404);
                    fw[8 * g + 7] = ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606);
                }
                if rem == 4 {
                    let u0 = pw[3 * ng];
                    let u1 = pw[3 * ng + 1];
                    if ((u0 | u1) & 0xC0C0_C0C0) != 0 {
                        return Err(format!(
                            "FITQ {} half-group f_bits=3 tail has non-zero pad bits",
                            code.name
                        ));
                    }
                    fw[8 * ng] = u0 & 0x0707_0707;
                    fw[8 * ng + 1] = (u0 >> 3) & 0x0707_0707;
                    fw[8 * ng + 2] = u1 & 0x0707_0707;
                    fw[8 * ng + 3] = (u1 >> 3) & 0x0707_0707;
                }
            }
            4 => {
                for g in 0..(n_steps / 2) {
                    let u = pw[g];
                    fw[2 * g] = u & 0x0F0F_0F0F;
                    fw[2 * g + 1] = (u >> 4) & 0x0F0F_0F0F;
                }
            }
            other => return Err(format!("unsupported FITQ f_bits={other}")),
        }
    }

    let nq = code.vec_len / 4;
    let b_i = total_bits as isize;
    let l_i = code.window_l as isize;
    for t in 0..n_steps {
        let end_bit = ((t + 1) * code.ks_c) as isize;
        let mut st = 0u32;
        for i in 0..l_i {
            let pos = (end_bit - l_i + i).rem_euclid(b_i) as usize;
            st = (st << 1) | get_bit_msb(words, pos);
        }
        let ph = t & 3;
        let a = st.wrapping_mul(FITQ_HASH_K0[ph]);
        let b = st.wrapping_mul(FITQ_HASH_K1[ph]);
        let f_word = fw[t];
        for q in 0..nq {
            let cw = match code.family {
                FitqFamily::V16Lin => (a >> (2 * q)) & 0x0303_0303,
                FitqFamily::V16Tern => {
                    let s = a.wrapping_sub((a >> 1) & 0x5555_5555);
                    (s >> (2 * q)) & 0x0303_0303
                }
                FitqFamily::U4V8 => {
                    if q == 0 {
                        a & 0x0F0F_0F0F
                    } else {
                        (a >> 4) & 0x0F0F_0F0F
                    }
                }
                FitqFamily::Q2 => {
                    let x = if q == 0 { a } else { b };
                    x.wrapping_sub(15u32.wrapping_mul((x >> 4) & 0x0F0F_0F0F))
                }
                FitqFamily::Q3 => a
                    .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                    .wrapping_add(b & 0x0F0F_0F0F),
                FitqFamily::Q4 => a
                    .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                    .wrapping_add(b.wrapping_sub(15u32.wrapping_mul((b >> 4) & 0x0F0F_0F0F))),
            };
            for e in 0..4 {
                let cv = (cw >> (8 * e)) & 0xFF;
                let fv = if code.f_bits > 0 {
                    (f_word >> (8 * e)) & 0xFF
                } else {
                    0
                };
                let qv = code.sc * cv + code.delta * fv;
                if qv > code.q_max as u32 {
                    return Err(format!(
                        "FITQ {} decoded q={qv} exceeds max {}",
                        code.name, code.q_max
                    ));
                }
                out_q[t * code.vec_len + 4 * q + e] = qv as u8;
            }
        }
    }
    Ok(())
}

pub fn decode_tile_q(
    code: FitqCodeSpec,
    words: &[u32],
    out_q: &mut [u8; 256],
) -> Result<(), String> {
    if words.len() < code.words_per_tile {
        return Err(format!(
            "FITQ {} tile too short: {} < {}",
            code.name,
            words.len(),
            code.words_per_tile
        ));
    }
    decode_ring_q(code, 256 / code.vec_len, &words[..code.words_per_tile], out_q)
}

pub fn validate_linear_s_row(s_row: &[f32], expected_n: usize) -> Result<(), String> {
    if s_row.len() != expected_n {
        return Err(format!(
            "FITQ s_row length {} != expected {expected_n}",
            s_row.len()
        ));
    }
    for (i, &s) in s_row.iter().enumerate() {
        if !s.is_finite() || s.abs() < f32::MIN_POSITIVE {
            return Err(format!("FITQ s_row[{i}]={s} is not finite normal"));
        }
    }
    Ok(())
}

pub fn validate_unit(unit: f32) -> Result<(), String> {
    if !unit.is_finite() || unit <= 0.0 {
        return Err(format!("FITQ unit={unit} is not finite positive"));
    }
    Ok(())
}

pub fn validate_signs_words(words: &[u32], n: usize, block: usize) -> Result<(), String> {
    if n == 0 || !block.is_power_of_two() || !n.is_multiple_of(block) {
        return Err(format!("invalid FITQ signs n={n} block={block}"));
    }
    let need = n.div_ceil(32);
    if words.len() != need {
        return Err(format!("FITQ signs words {} != {need}", words.len()));
    }
    let rem = n & 31;
    if rem != 0 {
        let pad_mask = !((1u32 << rem) - 1);
        if (words[need - 1] & pad_mask) != 0 {
            return Err(format!(
                "FITQ signs tail word has non-zero unused high bits 0x{:08x}",
                words[need - 1] & pad_mask
            ));
        }
    }
    Ok(())
}

#[inline]
fn read_u32_at(bytes: &[u8], word_idx: usize) -> u32 {
    let o = word_idx * 4;
    u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

fn validate_signs_words_at(
    bytes: &[u8],
    word_off: usize,
    n: usize,
    block: usize,
) -> Result<(), String> {
    if n == 0 || !block.is_power_of_two() || !n.is_multiple_of(block) {
        return Err(format!("invalid FITQ signs n={n} block={block}"));
    }
    let need = n.div_ceil(32);
    let end_b = word_off
        .checked_add(need)
        .and_then(|w| w.checked_mul(4))
        .ok_or_else(|| "FITQ signs offset overflow".to_string())?;
    if end_b > bytes.len() {
        return Err(format!("FITQ signs span ends at byte {end_b} > {}", bytes.len()));
    }
    let rem = n & 31;
    if rem != 0 {
        let pad_mask = !((1u32 << rem) - 1);
        let tail = read_u32_at(bytes, word_off + need - 1);
        if (tail & pad_mask) != 0 {
            return Err(format!(
                "FITQ signs tail word has non-zero unused high bits 0x{:08x}",
                tail & pad_mask
            ));
        }
    }
    Ok(())
}

fn apply_signs_and_fwht_in_f32_bytes(
    src: &[f32],
    rot_in: usize,
    bytes: &[u8],
    in_signs_off_w: usize,
    dst: &mut [f32],
) -> Result<(), String> {
    let n = src.len();
    if dst.len() != n {
        return Err(format!("FITQ dst len {} != src len {n}", dst.len()));
    }
    if rot_in <= 1 {
        dst.copy_from_slice(src);
        return Ok(());
    }
    validate_signs_words_at(bytes, in_signs_off_w, n, rot_in)?;
    for i in 0..n {
        let w = read_u32_at(bytes, in_signs_off_w + (i >> 5));
        let neg = (w >> (i & 31)) & 1;
        dst[i] = if neg != 0 { -src[i] } else { src[i] };
    }
    fwht_inplace_f32(dst, rot_in)
}

fn apply_fwht_and_signs_out_f32_bytes(
    buf: &mut [f32],
    rot_out: usize,
    bytes: &[u8],
    out_signs_off_w: usize,
) -> Result<(), String> {
    if rot_out <= 1 {
        return Ok(());
    }
    let n = buf.len();
    validate_signs_words_at(bytes, out_signs_off_w, n, rot_out)?;
    fwht_inplace_f32(buf, rot_out)?;
    for (i, v) in buf.iter_mut().enumerate() {
        let w = read_u32_at(bytes, out_signs_off_w + (i >> 5));
        let neg = (w >> (i & 31)) & 1;
        if neg != 0 {
            *v = -*v;
        }
    }
    Ok(())
}

pub fn decode_signs(words: &[u32], n: usize, block: usize) -> Result<Vec<u8>, String> {
    validate_signs_words(words, n, block)?;
    let mut neg = Vec::with_capacity(n);
    for i in 0..n {
        let bit = (words[i >> 5] >> (i & 31)) & 1;
        neg.push(bit as u8);
    }
    Ok(neg)
}

pub fn fwht_inplace_f64(data: &mut [f64], block: usize) -> Result<(), String> {
    if block == 0 || !block.is_power_of_two() || !data.len().is_multiple_of(block) {
        return Err(format!(
            "invalid FWHT block={block} for len={}",
            data.len()
        ));
    }
    if block == 1 {
        return Ok(());
    }
    let inv_sqrt = 1.0 / (block as f64).sqrt();
    for chunk in data.chunks_exact_mut(block) {
        let mut h = 1usize;
        while h < block {
            for base in (0..block).step_by(h * 2) {
                for j in 0..h {
                    let a = chunk[base + j];
                    let b = chunk[base + j + h];
                    chunk[base + j] = a + b;
                    chunk[base + j + h] = a - b;
                }
            }
            h *= 2;
        }
        for v in chunk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
    Ok(())
}

pub fn fwht_inplace_f32(data: &mut [f32], block: usize) -> Result<(), String> {
    if block == 0 || !block.is_power_of_two() || !data.len().is_multiple_of(block) {
        return Err(format!(
            "invalid FWHT block={block} for len={}",
            data.len()
        ));
    }
    if block == 1 {
        return Ok(());
    }
    let inv_sqrt = 1.0 / (block as f32).sqrt();
    for chunk in data.chunks_exact_mut(block) {
        let mut h = 1usize;
        while h < block {
            for base in (0..block).step_by(h * 2) {
                for j in 0..h {
                    let a = chunk[base + j];
                    let b = chunk[base + j + h];
                    chunk[base + j] = a + b;
                    chunk[base + j + h] = a - b;
                }
            }
            h *= 2;
        }
        for v in chunk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
    Ok(())
}

pub fn apply_signs_and_fwht_in_f32(
    src: &[f32],
    rot_in: usize,
    in_signs_words: Option<&[u32]>,
    dst: &mut [f32],
) {
    let n = src.len();
    assert_eq!(dst.len(), n);
    if rot_in <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    let sw = in_signs_words.expect("missing in_signs_words for rot_in > 1");
    assert!(sw.len() >= n.div_ceil(32));
    for i in 0..n {
        let neg = (sw[i >> 5] >> (i & 31)) & 1;
        dst[i] = if neg != 0 { -src[i] } else { src[i] };
    }
    fwht_inplace_f32(dst, rot_in).expect("invalid FWHT block in apply_signs_and_fwht_in_f32");
}

fn apply_fwht_and_signs_out_f32_bit_off(
    buf: &mut [f32],
    rot_out: usize,
    out_signs_words: Option<&[u32]>,
    bit_offset: usize,
) {
    if rot_out <= 1 {
        return;
    }
    let sw = out_signs_words.expect("missing out_signs_words for rot_out > 1");
    let end_bit = bit_offset + buf.len();
    assert!(sw.len() >= end_bit.div_ceil(32));
    fwht_inplace_f32(buf, rot_out).expect("invalid FWHT block in apply_fwht_and_signs_out_f32");
    for (i, v) in buf.iter_mut().enumerate() {
        let bi = bit_offset + i;
        let neg = (sw[bi >> 5] >> (bi & 31)) & 1;
        if neg != 0 {
            *v = -*v;
        }
    }
}

pub fn apply_fwht_and_signs_out_f32(
    buf: &mut [f32],
    rot_out: usize,
    out_signs_words: Option<&[u32]>,
) {
    apply_fwht_and_signs_out_f32_bit_off(buf, rot_out, out_signs_words, 0);
}

pub fn quantize_a8_blk128(
    x_rot: &[f32],
    q_out: &mut [i8],
    scale_out: &mut [f32],
    sum_out: &mut [i32],
) {
    let k = x_rot.len();
    if k == 0 {
        return;
    }
    let b = 128usize.min(k.isolate_lowest_one());
    let n_blocks = k / b;
    assert!(q_out.len() >= k);
    assert!(scale_out.len() >= n_blocks);
    assert!(sum_out.len() >= n_blocks);
    for j in 0..n_blocks {
        let sl = &x_rot[j * b..(j + 1) * b];
        let mut amax = 1e-8f32;
        for &v in sl {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let s_inv = 127.0f32 / amax;
        let sc = amax / 127.0f32;
        scale_out[j] = sc;
        let mut acc = 0i32;
        for (i, &v) in sl.iter().enumerate() {
            let r = (v * s_inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            q_out[j * b + i] = r;
            acc += r as i32;
        }
        sum_out[j] = acc;
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn matvec_fitq_hvx_core<R: Fn(usize) -> u32, S: Fn(usize) -> f32>(
    code_id: u8,
    rows: usize,
    cols: usize,
    stream_word_len: usize,
    read_stream_word: R,
    read_srow: S,
    unit: f32,
    x_rot: &[f32],
    use_a8: bool,
    validate_srow: bool,
    out: &mut [f32],
) -> Result<(), String> {
    if rows == 0 || cols == 0 || !rows.is_multiple_of(16) || !cols.is_multiple_of(16) {
        return Err(format!("FITQ matvec shape [{rows}, {cols}] must be multiples of 16"));
    }
    if x_rot.len() != cols || out.len() != rows {
        return Err(format!(
            "FITQ matvec len mismatch: shape=[{rows},{cols}] x={} out={}",
            x_rot.len(),
            out.len()
        ));
    }
    let need_w = fitq_matrix_payload_words(code_id, rows, cols)?;
    if stream_word_len < need_w {
        return Err(format!(
            "FITQ matvec streams too short: {stream_word_len} < {need_w}"
        ));
    }
    if validate_srow {
        for r in 0..rows {
            let s = read_srow(r);
            if !s.is_finite() || s.abs() < f32::MIN_POSITIVE {
                return Err(format!("FITQ s_row[{r}]={s} is not finite normal"));
            }
        }
    }

    let b_a8 = 128usize.min(cols.isolate_lowest_one());
    let n_blocks = cols / b_a8;
    let mut a_q = Vec::new();
    let mut a_sc = Vec::new();
    let mut a_sum = Vec::new();
    let mut sc_sum_a = 0.0f32;
    if use_a8 {
        a_q.resize(cols, 0i8);
        a_sc.resize(n_blocks, 0.0f32);
        a_sum.resize(n_blocks, 0i32);
        quantize_a8_blk128(x_rot, &mut a_q, &mut a_sc, &mut a_sum);
        for b in 0..n_blocks {
            sc_sum_a += a_sc[b] * (a_sum[b] as f32);
        }
    }

    if code_id == FITQ_PLAIN8_CODE_ID {
        let centre = 128.0f32;
        if use_a8 {
            for r in 0..rows {
                let row_byte_off = r * cols;
                let mut acc_f = 0.0f32;
                for blk in 0..n_blocks {
                    let mut d = 0i32;
                    let c0 = blk * b_a8;
                    for c in 0..b_a8 {
                        let bi = row_byte_off + c0 + c;
                        let u = (read_stream_word(bi >> 2) >> ((bi & 3) * 8)) & 0xFF;
                        d += (u as i32) * (a_q[c0 + c] as i32);
                    }
                    acc_f += a_sc[blk] * (d as f32);
                }
                out[r] = read_srow(r) * (acc_f - centre * sc_sum_a);
            }
        } else {
            for r in 0..rows {
                let row_byte_off = r * cols;
                let mut sum = 0.0f32;
                for c in 0..cols {
                    let bi = row_byte_off + c;
                    let u = (read_stream_word(bi >> 2) >> ((bi & 3) * 8)) & 0xFF;
                    sum += ((u as f32) - centre) * x_rot[c];
                }
                out[r] = read_srow(r) * sum;
            }
        }
        return Ok(());
    }

    let spec = fitq_code_by_id(code_id)?;
    validate_unit(unit)?;
    let nt_n = rows / 16;
    let nt_k = cols / 16;
    let w_words = spec.words_per_tile;
    let n_grp = nt_n.div_ceil(FITQ_HVX_TILE_GROUP);
    let mut tile_words = [0u32; 48];
    let mut tile_q = [0u8; 256];
    let mut acc_blk = if use_a8 {
        vec![0i32; FITQ_HVX_TILE_GROUP * 16 * n_blocks]
    } else {
        Vec::new()
    };
    let mut acc_f32 = [0.0f32; FITQ_HVX_TILE_GROUP * 16];

    for grp in 0..n_grp {
        let t0 = grp * FITQ_HVX_TILE_GROUP;
        let g_tiles = (nt_n - t0).min(FITQ_HVX_TILE_GROUP);
        let grp_rows = g_tiles * 16;
        let grp_word_off = t0 * nt_k * w_words;
        if use_a8 {
            acc_blk[..grp_rows * n_blocks].fill(0);
        } else {
            acc_f32[..grp_rows].fill(0.0);
        }
        for kt in 0..nt_k {
            let c0 = kt * 16;
            let blk = c0 / b_a8;
            for lane in 0..g_tiles {
                for w in 0..w_words {
                    tile_words[w] =
                        read_stream_word(grp_word_off + (kt * w_words + w) * g_tiles + lane);
                }
                decode_tile_q(spec, &tile_words[..w_words], &mut tile_q)?;
                let r_base = lane * 16;
                if use_a8 {
                    for tr in 0..16 {
                        let mut d = 0i32;
                        let qrow = &tile_q[tr * 16..tr * 16 + 16];
                        let xrow = &a_q[c0..c0 + 16];
                        for tc in 0..16 {
                            d += (qrow[tc] as i32) * (xrow[tc] as i32);
                        }
                        acc_blk[(r_base + tr) * n_blocks + blk] += d;
                    }
                } else {
                    for tr in 0..16 {
                        let mut s = 0.0f32;
                        let qrow = &tile_q[tr * 16..tr * 16 + 16];
                        let xrow = &x_rot[c0..c0 + 16];
                        for tc in 0..16 {
                            s += ((qrow[tc] as f32) - spec.centre) * xrow[tc];
                        }
                        acc_f32[r_base + tr] += s;
                    }
                }
            }
        }
        let row_global_base = t0 * 16;
        if use_a8 {
            for r in 0..grp_rows {
                let mut acc_f = 0.0f32;
                let row_acc = &acc_blk[r * n_blocks..(r + 1) * n_blocks];
                for b in 0..n_blocks {
                    acc_f += a_sc[b] * (row_acc[b] as f32);
                }
                let rg = row_global_base + r;
                out[rg] = read_srow(rg) * unit * (acc_f - spec.centre * sc_sum_a);
            }
        } else {
            for r in 0..grp_rows {
                let rg = row_global_base + r;
                out[rg] = read_srow(rg) * unit * acc_f32[r];
            }
        }
    }
    Ok(())
}

pub fn matvec_fitq_hvx_a8(
    code_id: u8,
    rows: usize,
    cols: usize,
    streams_hvx: &[u32],
    s_row: &[f32],
    unit: f32,
    x_rot: &[f32],
    use_a8: bool,
    out: &mut [f32],
) -> Result<(), String> {
    if s_row.len() != rows {
        return Err(format!(
            "FITQ matvec len mismatch: shape=[{rows},{cols}] x={} out={} s_row={}",
            x_rot.len(),
            out.len(),
            s_row.len()
        ));
    }
    matvec_fitq_hvx_core(
        code_id,
        rows,
        cols,
        streams_hvx.len(),
        |i| streams_hvx[i],
        |r| s_row[r],
        unit,
        x_rot,
        use_a8,
        false,
        out,
    )
}

pub fn matvec_fitq_hvx_f32(
    code_id: u8,
    rows: usize,
    cols: usize,
    streams_hvx: &[u32],
    s_row: &[f32],
    unit: f32,
    x_rot: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    matvec_fitq_hvx_a8(code_id, rows, cols, streams_hvx, s_row, unit, x_rot, false, out)
}

pub fn run_fitq_expert_record_a8(
    rec_bytes: &[u8],
    x_in: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let hdr = FitqExpertHeader::from_bytes(rec_bytes)?;
    let hs = hdr.hs as usize;
    let inter = hdr.inter as usize;
    if x_in.len() != hs || out.len() != hs {
        return Err(format!(
            "FITQ expert run len mismatch: hs={hs} x={} out={}",
            x_in.len(),
            out.len()
        ));
    }
    let words = read_u32_le_vec(rec_bytes)?;
    let gu_n = 2 * inter;
    let gu_sw = fitq_matrix_payload_words(hdr.gu_code_id as u8, gu_n, hs)?;
    let dn_sw = fitq_matrix_payload_words(hdr.dn_code_id as u8, hs, inter)?;
    let slice_f32 = |off_w: u32, len: usize| -> Vec<f32> {
        let s = off_w as usize;
        words[s..s + len].iter().map(|&w| f32::from_bits(w)).collect()
    };

    let gu_streams = &words[hdr.gu_streams_off_w as usize..hdr.gu_streams_off_w as usize + gu_sw];
    let gu_srow = slice_f32(hdr.gu_srow_off_w, gu_n);
    let gu_in_signs = if hdr.gu_rot_in > 1 {
        let s = hdr.gu_in_signs_off_w as usize;
        Some(&words[s..s + hs.div_ceil(32)])
    } else {
        None
    };
    let gu_out_signs = if hdr.gu_rot_out > 1 {
        let s = hdr.gu_out_signs_off_w as usize;
        Some(&words[s..s + gu_n.div_ceil(32)])
    } else {
        None
    };

    let dn_streams = &words[hdr.dn_streams_off_w as usize..hdr.dn_streams_off_w as usize + dn_sw];
    let dn_srow = slice_f32(hdr.dn_srow_off_w, hs);
    let dn_in_signs = if hdr.dn_rot_in > 1 {
        let s = hdr.dn_in_signs_off_w as usize;
        Some(&words[s..s + inter.div_ceil(32)])
    } else {
        None
    };
    let dn_out_signs = if hdr.dn_rot_out > 1 {
        let s = hdr.dn_out_signs_off_w as usize;
        Some(&words[s..s + hs.div_ceil(32)])
    } else {
        None
    };

    let mut x_rot = vec![0.0f32; hs];
    apply_signs_and_fwht_in_f32(x_in, hdr.gu_rot_in as usize, gu_in_signs, &mut x_rot);

    let mut gu_out = vec![0.0f32; gu_n];
    matvec_fitq_hvx_a8(
        hdr.gu_code_id as u8,
        gu_n,
        hs,
        gu_streams,
        &gu_srow,
        f32::from_bits(hdr.gu_unit_bits),
        &x_rot,
        hdr.gu_rot_in > 1,
        &mut gu_out,
    )?;
    apply_fwht_and_signs_out_f32_bit_off(&mut gu_out[..inter], hdr.gu_rot_out as usize, gu_out_signs, 0);
    apply_fwht_and_signs_out_f32_bit_off(
        &mut gu_out[inter..gu_n],
        hdr.gu_rot_out as usize,
        gu_out_signs,
        inter,
    );

    let mut mid = vec![0.0f32; inter];
    for i in 0..inter {
        mid[i] = silu_f32(gu_out[i]) * gu_out[inter + i];
    }
    let mut mid_rot = vec![0.0f32; inter];
    apply_signs_and_fwht_in_f32(&mid, hdr.dn_rot_in as usize, dn_in_signs, &mut mid_rot);

    matvec_fitq_hvx_a8(
        hdr.dn_code_id as u8,
        hs,
        inter,
        dn_streams,
        &dn_srow,
        f32::from_bits(hdr.dn_unit_bits),
        &mid_rot,
        hdr.dn_rot_in > 1,
        out,
    )?;
    apply_fwht_and_signs_out_f32(out, hdr.dn_rot_out as usize, dn_out_signs);
    Ok(())
}

pub fn apply_rht_in_f32(x: &[f32], sign_neg: Option<&[u8]>, block: usize) -> Result<Vec<f32>, String> {
    if block == 1 {
        return Ok(x.to_vec());
    }
    let neg = sign_neg.ok_or_else(|| "missing input signs for rot_in > 1".to_string())?;
    if neg.len() != x.len() {
        return Err(format!("input signs len {} != x len {}", neg.len(), x.len()));
    }
    let mut out = Vec::with_capacity(x.len());
    for (&v, &n) in x.iter().zip(neg.iter()) {
        out.push(if n != 0 { -v } else { v });
    }
    fwht_inplace_f32(&mut out, block)?;
    Ok(out)
}

pub fn apply_rht_out_inv_f32(
    y_rot: &[f32],
    sign_neg: Option<&[u8]>,
    block: usize,
) -> Result<Vec<f32>, String> {
    if block == 1 {
        return Ok(y_rot.to_vec());
    }
    let neg = sign_neg.ok_or_else(|| "missing output signs for rot_out > 1".to_string())?;
    if neg.len() != y_rot.len() {
        return Err(format!(
            "output signs len {} != y len {}",
            neg.len(),
            y_rot.len()
        ));
    }
    let mut out = y_rot.to_vec();
    fwht_inplace_f32(&mut out, block)?;
    for (v, &n) in out.iter_mut().zip(neg.iter()) {
        if n != 0 {
            *v = -*v;
        }
    }
    Ok(out)
}

pub fn decode_packed_q_matrix(
    code: FitqCodeSpec,
    n: usize,
    k: usize,
    streams: &[u32],
) -> Result<Vec<u8>, String> {
    if n == 0 || k == 0 || !n.is_multiple_of(16) || !k.is_multiple_of(16) {
        return Err(format!("FITQ packed shape [{n}, {k}] must be multiples of 16"));
    }
    let nt_n = n / 16;
    let nt_k = k / 16;
    let need = nt_k
        .checked_mul(nt_n)
        .and_then(|v| v.checked_mul(code.words_per_tile))
        .ok_or_else(|| "FITQ packed streams size overflow".to_string())?;
    let total_elems = n
        .checked_mul(k)
        .ok_or_else(|| "FITQ packed matrix size overflow".to_string())?;
    if streams.len() != need {
        return Err(format!(
            "FITQ {} streams words {} != expected {need}",
            code.name,
            streams.len()
        ));
    }
    let mut out_q = vec![0u8; total_elems];
    let mut tile_q = [0u8; 256];
    for tk in 0..nt_k {
        for tn in 0..nt_n {
            let off = (tk * nt_n + tn) * code.words_per_tile;
            decode_tile_q(code, &streams[off..off + code.words_per_tile], &mut tile_q)?;
            for r in 0..16 {
                let dst = (tn * 16 + r) * k + tk * 16;
                out_q[dst..dst + 16].copy_from_slice(&tile_q[r * 16..r * 16 + 16]);
            }
        }
    }
    Ok(out_q)
}

pub fn decode_packed_rotated_f32(
    code: FitqCodeSpec,
    n: usize,
    k: usize,
    streams: &[u32],
    unit: f32,
    s_row: &[f32],
) -> Result<Vec<f32>, String> {
    validate_unit(unit)?;
    validate_linear_s_row(s_row, n)?;
    let q = decode_packed_q_matrix(code, n, k, streams)?;
    let mut w = Vec::with_capacity(n * k);
    for r in 0..n {
        let sr = s_row[r];
        let row = &q[r * k..(r + 1) * k];
        for &qv in row {
            w.push((((qv as f32) - code.centre) * unit) * sr);
        }
    }
    Ok(w)
}

pub fn decode_plain8_rotated_f32(
    n: usize,
    k: usize,
    u8_data: &[u8],
    s_row: &[f32],
) -> Result<Vec<f32>, String> {
    if n == 0 || k == 0 || !n.is_multiple_of(16) || !k.is_multiple_of(16) {
        return Err(format!("FITQ plain8 shape [{n}, {k}] must be multiples of 16"));
    }
    let total_elems = n
        .checked_mul(k)
        .ok_or_else(|| "FITQ plain8 matrix size overflow".to_string())?;
    if u8_data.len() != total_elems {
        return Err(format!("FITQ plain8 u8 len {} != {total_elems}", u8_data.len()));
    }
    validate_linear_s_row(s_row, n)?;
    let mut w = Vec::with_capacity(total_elems);
    for r in 0..n {
        let sr = s_row[r];
        let row = &u8_data[r * k..(r + 1) * k];
        for &uv in row {
            w.push(sr * ((uv as i32 - 128) as f32));
        }
    }
    Ok(w)
}

pub fn unrotate_weight_f64_to_f32(
    w_tilde: &[f32],
    n: usize,
    k: usize,
    rot_in: usize,
    in_signs_neg: Option<&[u8]>,
    rot_out: usize,
    out_signs_neg: Option<&[u8]>,
) -> Result<Vec<f32>, String> {
    let total_elems = n
        .checked_mul(k)
        .ok_or_else(|| "unrotate matrix size overflow".to_string())?;
    if w_tilde.len() != total_elems {
        return Err(format!("unrotate weight len {} != {total_elems}", w_tilde.len()));
    }
    if !rot_in.is_power_of_two() || !k.is_multiple_of(rot_in) {
        return Err(format!("invalid rot_in={rot_in} for K={k}"));
    }
    if !rot_out.is_power_of_two() || !n.is_multiple_of(rot_out) {
        return Err(format!("invalid rot_out={rot_out} for N={n}"));
    }
    if rot_in > 1 && in_signs_neg.map(|s| s.len()) != Some(k) {
        return Err(format!("missing or wrong-length input signs for rot_in={rot_in}, K={k}"));
    }
    if rot_out > 1 && out_signs_neg.map(|s| s.len()) != Some(n) {
        return Err(format!("missing or wrong-length output signs for rot_out={rot_out}, N={n}"));
    }
    let mut buf: Vec<f64> = w_tilde.iter().map(|&v| v as f64).collect();
    if rot_in > 1 {
        let s_in = in_signs_neg.unwrap();
        for r in 0..n {
            let row = &mut buf[r * k..(r + 1) * k];
            fwht_inplace_f64(row, rot_in)?;
            for c in 0..k {
                if s_in[c] != 0 {
                    row[c] = -row[c];
                }
            }
        }
    }
    if rot_out > 1 {
        let s_out = out_signs_neg.unwrap();
        let mut col = vec![0.0f64; n];
        for c in 0..k {
            for r in 0..n {
                col[r] = buf[r * k + c];
            }
            fwht_inplace_f64(&mut col, rot_out)?;
            for r in 0..n {
                buf[r * k + c] = if s_out[r] != 0 { -col[r] } else { col[r] };
            }
        }
    }
    Ok(buf.into_iter().map(|v| v as f32).collect())
}

pub fn decode_int8row_f32(
    rows: usize,
    d: usize,
    scales_f16: &[u16],
    u8_data: &[u8],
) -> Result<Vec<f32>, String> {
    if rows == 0 || d == 0 {
        return Err(format!("FITQ int8row empty shape [{rows}, {d}]"));
    }
    if scales_f16.len() != rows {
        return Err(format!("FITQ int8row scales len {} != {rows}", scales_f16.len()));
    }
    let total_elems = rows
        .checked_mul(d)
        .ok_or_else(|| "FITQ int8row matrix size overflow".to_string())?;
    if u8_data.len() != total_elems {
        return Err(format!("FITQ int8row u8 len {} != {total_elems}", u8_data.len()));
    }
    let mut out = Vec::with_capacity(total_elems);
    for r in 0..rows {
        let s = f16_to_f32(scales_f16[r]);
        if !s.is_finite() || s == 0.0 {
            return Err(format!("FITQ int8row scale[{r}]={s} is not finite non-zero"));
        }
        for &u in &u8_data[r * d..(r + 1) * d] {
            out.push(s * ((u as i32 - 128) as f32));
        }
    }
    Ok(out)
}

pub fn packedrow_row_words(code: FitqCodeSpec, d: usize) -> Result<usize, String> {
    if d == 0 || !d.is_multiple_of(32) {
        return Err(format!("FITQ packedrow d={d} must be a positive multiple of 32"));
    }
    if code.vec_len == 16 && !d.is_multiple_of(64) {
        return Err(format!(
            "FITQ packedrow {} requires d % 64 == 0, got {d}",
            code.name
        ));
    }
    let full = d / 256;
    let rem = d % 256;
    let mut words = full
        .checked_mul(code.words_per_tile)
        .ok_or_else(|| "FITQ packedrow word count overflow".to_string())?;
    if rem > 0 {
        let (wc, wf) = ring_word_counts(code, rem / code.vec_len)?;
        words = words
            .checked_add(wc)
            .and_then(|v| v.checked_add(wf))
            .ok_or_else(|| "FITQ packedrow word count overflow".to_string())?;
    }
    Ok(words)
}

pub fn decode_packedrow_f32(
    code: FitqCodeSpec,
    rows: usize,
    d: usize,
    unit: f32,
    scales_f16: &[u16],
    streams: &[u32],
) -> Result<Vec<f32>, String> {
    validate_unit(unit)?;
    if rows == 0 {
        return Err("FITQ packedrow rows must be >= 1".into());
    }
    let row_words = packedrow_row_words(code, d)?;
    if scales_f16.len() != rows {
        return Err(format!("FITQ packedrow scales len {} != {rows}", scales_f16.len()));
    }
    let need_streams = rows
        .checked_mul(row_words)
        .ok_or_else(|| "FITQ packedrow streams size overflow".to_string())?;
    if streams.len() != need_streams {
        return Err(format!(
            "FITQ packedrow streams words {} != {need_streams}",
            streams.len()
        ));
    }
    let total_elems = rows
        .checked_mul(d)
        .ok_or_else(|| "FITQ packedrow output size overflow".to_string())?;
    let full = d / 256;
    let rem = d % 256;
    let mut out = Vec::with_capacity(total_elems);
    let mut row_q = vec![0u8; d];
    for r in 0..rows {
        let s = f16_to_f32(scales_f16[r]);
        if !s.is_finite() || s == 0.0 {
            return Err(format!("FITQ packedrow scale[{r}]={s} is not finite non-zero"));
        }
        let mut woff = r * row_words;
        let mut qoff = 0usize;
        for _ in 0..full {
            let chunk: &mut [u8; 256] = (&mut row_q[qoff..qoff + 256]).try_into().unwrap();
            decode_tile_q(code, &streams[woff..woff + code.words_per_tile], chunk)?;
            woff += code.words_per_tile;
            qoff += 256;
        }
        if rem > 0 {
            let n_steps = rem / code.vec_len;
            let (wc, wf) = ring_word_counts(code, n_steps)?;
            decode_ring_q(code, n_steps, &streams[woff..woff + wc + wf], &mut row_q[qoff..])?;
        }
        for &qv in &row_q {
            out.push((((qv as f32) - code.centre) * unit) * s);
        }
    }
    Ok(out)
}

pub fn a8_block_quantize(x_rot: &[f32], block_size: Option<usize>) -> (Vec<i8>, Vec<f32>, Vec<i32>) {
    let k = x_rot.len();
    if k == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let lpow2 = k.isolate_lowest_one();
    let b = match block_size {
        Some(0) | None => k,
        Some(bs) => bs.min(lpow2),
    };
    let n_blocks = k / b;
    let mut q = vec![0i8; k];
    let mut scale = vec![0.0f32; n_blocks];
    let mut bsum = vec![0i32; n_blocks];
    if b == 128 && k.is_multiple_of(128) {
        quantize_a8_blk128(x_rot, &mut q, &mut scale, &mut bsum);
        return (q, scale, bsum);
    }
    for j in 0..n_blocks {
        let sl = &x_rot[j * b..(j + 1) * b];
        let mut amax = 1e-8f32;
        for &v in sl {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let s_inv = 127.0f32 / amax;
        let sc = amax / 127.0f32;
        scale[j] = sc;
        let mut acc = 0i32;
        for (i, &v) in sl.iter().enumerate() {
            let r = (v * s_inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            q[j * b + i] = r;
            acc += r as i32;
        }
        bsum[j] = acc;
    }
    (q, scale, bsum)
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    sha256_chunks(&[data])
}

pub fn sha256_chunks(chunks: &[&[u8]]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut total_len = 0u64;
    let mut buf = [0u8; 64];
    let mut buf_len = 0usize;
    let compress = |h: &mut [u32; 8], block: &[u8; 64]| {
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
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    };
    for &ch in chunks {
        total_len += ch.len() as u64;
        let mut pos = 0usize;
        if buf_len > 0 {
            let take = (64 - buf_len).min(ch.len());
            buf[buf_len..buf_len + take].copy_from_slice(&ch[..take]);
            buf_len += take;
            pos += take;
            if buf_len == 64 {
                compress(&mut h, &buf);
                buf_len = 0;
            }
        }
        while pos + 64 <= ch.len() {
            let blk: &[u8; 64] = ch[pos..pos + 64].try_into().unwrap();
            compress(&mut h, blk);
            pos += 64;
        }
        if pos < ch.len() {
            let rem = ch.len() - pos;
            buf[..rem].copy_from_slice(&ch[pos..]);
            buf_len = rem;
        }
    }
    let bit_len = total_len.wrapping_mul(8);
    buf[buf_len] = 0x80;
    buf_len += 1;
    if buf_len > 56 {
        buf[buf_len..64].fill(0);
        compress(&mut h, &buf);
        buf_len = 0;
    }
    buf[buf_len..56].fill(0);
    buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &buf);
    let mut out = [0u8; 32];
    for (i, w) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    bytes_to_hex(&sha256_bytes(data))
}

pub fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn json_escape_ascii(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if c.is_ascii() => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
        }
    }
    out.push('"');
}

fn write_canonical_json(val: &JsonValue, out: &mut String) -> Result<(), String> {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::String(s) => json_escape_ascii(s, out),
        JsonValue::Number(n) => {
            if !n.is_finite() || n.fract() != 0.0 {
                return Err(format!("non-integer float {n} in canonical float-free JSON"));
            }
            out.push_str(&format!("{}", *n as i64));
        }
        JsonValue::Array(arr) => {
            out.push('[');
            for (i, v) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(v, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_escape_ascii(k, out);
                out.push(':');
                write_canonical_json(&map[*k], out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

pub fn compute_weights_sha256_v2(
    tensors: &JsonValue,
    tensor_sha256: &JsonValue,
) -> Result<String, String> {
    let t_obj = tensors
        .as_obj()
        .ok_or_else(|| "tensors must be a JSON object".to_string())?;
    let mut logical = std::collections::HashMap::with_capacity(t_obj.len());
    for (name, rec) in t_obj {
        let rec_obj = rec
            .as_obj()
            .ok_or_else(|| format!("tensor '{name}' record must be an object"))?;
        let mut copy = std::collections::HashMap::with_capacity(rec_obj.len());
        for (k, v) in rec_obj {
            if k == "parts" || k == "shard" {
                continue;
            }
            if k == "unit" {
                let u = v
                    .as_f64()
                    .ok_or_else(|| format!("tensor '{name}'.unit must be a number"))?
                    as f32;
                if !u.is_finite() {
                    return Err(format!("tensor '{name}'.unit is non-finite"));
                }
                copy.insert(k.clone(), JsonValue::String(format!("{:08x}", u.to_bits())));
            } else {
                copy.insert(k.clone(), v.clone());
            }
        }
        logical.insert(name.clone(), JsonValue::Object(copy));
    }
    let mut root = std::collections::HashMap::new();
    root.insert("tensor_sha256".to_string(), tensor_sha256.clone());
    root.insert("tensors".to_string(), JsonValue::Object(logical));
    let mut s = String::new();
    write_canonical_json(&JsonValue::Object(root), &mut s)?;
    Ok(sha256_hex(s.as_bytes()))
}

#[derive(Debug, Clone)]
pub struct FitqShardTensor {
    pub shard_idx: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offset: usize,
    pub data_len: usize,
}

#[derive(Debug, Clone)]
pub enum FitqRecordKind {
    Packed {
        code: FitqCodeSpec,
        unit: f32,
        rot_in: usize,
        rot_out: usize,
        sign_in: Option<String>,
        streams_key: String,
        s_row_key: String,
        out_signs_key: Option<String>,
    },
    Plain8 {
        rot_in: usize,
        rot_out: usize,
        sign_in: Option<String>,
        u8_key: String,
        s_row_key: String,
        out_signs_key: Option<String>,
    },
    Int8Row {
        scale_key: String,
        u8_key: String,
    },
    PackedRow {
        code: FitqCodeSpec,
        unit: f32,
        scale_key: String,
        streams_key: String,
    },
    Exact {
        dtype: String,
        data_key: String,
    },
    Signs {
        n: usize,
        block: usize,
        bits_key: String,
    },
}

#[derive(Debug, Clone)]
pub struct FitqTensorRecord {
    pub name: String,
    pub layer: i64,
    pub role: String,
    pub shape: Vec<usize>,
    pub shard_idx: usize,
    pub parts: BTreeMap<String, String>,
    pub kind: FitqRecordKind,
}

#[derive(Debug, Clone)]
pub struct FitqNames {
    pub embedding: String,
    pub experts: String,
    pub head: String,
    pub layers: String,
}

pub(crate) fn format_expert_tensor_name(
    names: &FitqNames,
    layer: usize,
    eid: usize,
    part: &str,
) -> String {
    let layers_trim = names.layers.trim_matches('.');
    let prefix = if names.experts.contains("{l}") {
        let expanded = names.experts.replace("{l}", &layer.to_string());
        let trimmed = expanded.trim_matches('.');
        if !layers_trim.is_empty()
            && trimmed != layers_trim
            && !trimmed.starts_with(&format!("{layers_trim}."))
        {
            format!("{layers_trim}.{trimmed}")
        } else {
            trimmed.to_string()
        }
    } else {
        let exp_trim = names.experts.trim_matches('.');
        if layers_trim.is_empty() {
            format!("{layer}.{exp_trim}")
        } else {
            format!("{layers_trim}.{layer}.{exp_trim}")
        }
    };
    format!("{prefix}.{eid}.{part}")
}

pub struct FitqCheckpoint {
    pub names: FitqNames,
    pub a8_block_size: Option<usize>,
    pub weights_sha256: String,
    pub tensor_sha256: BTreeMap<String, String>,
    pub records: BTreeMap<String, FitqTensorRecord>,
    shards: Vec<MmapFile>,
    st_tensors: BTreeMap<String, FitqShardTensor>,
}

fn verify_manifest_signature(raw: &[u8], expected_sig: &str) -> Result<(), String> {
    if expected_sig.len() != 64 || !expected_sig.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid meta.signature '{expected_sig}'"));
    }
    let needle = format!("\"signature\":\"{expected_sig}\"");
    let raw_str = std::str::from_utf8(raw).map_err(|e| format!("manifest utf8: {e}"))?;
    let pos = raw_str
        .find(&needle)
        .ok_or_else(|| "meta.signature literal not found in canonical manifest".to_string())?;
    if raw_str[pos + needle.len()..].contains(&needle) {
        return Err("ambiguous duplicate meta.signature literal in manifest".into());
    }
    let zeros = "0".repeat(64);
    let sig_start = pos + "\"signature\":\"".len();
    let replaced = [
        &raw[..sig_start],
        zeros.as_bytes(),
        &raw[sig_start + 64..],
    ];
    let got = bytes_to_hex(&sha256_chunks(&replaced));
    if got != expected_sig {
        return Err(format!(
            "FITQ manifest signature mismatch: expected {expected_sig}, got {got}"
        ));
    }
    Ok(())
}

fn parse_safetensors_index(shard_idx: usize, data: &[u8]) -> Result<(usize, BTreeMap<String, FitqShardTensor>), String> {
    if data.len() < 8 {
        return Err(format!("safetensors shard {shard_idx} too short"));
    }
    let header_len = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    let data_offset = 8usize
        .checked_add(header_len)
        .ok_or_else(|| format!("safetensors shard {shard_idx} header overflow"))?;
    if data_offset > data.len() {
        return Err(format!("safetensors shard {shard_idx} header exceeds file length"));
    }
    let header_val = parse_json(&data[8..data_offset])?;
    let obj = header_val
        .as_obj()
        .ok_or_else(|| format!("safetensors shard {shard_idx} header is not an object"))?;
    let mut out = BTreeMap::new();
    let payload_len = data.len() - data_offset;
    for (name, v) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("shard {shard_idx} tensor '{name}' missing dtype"))?
            .to_string();
        let shape_arr = v
            .get("shape")
            .and_then(|x| x.as_arr())
            .ok_or_else(|| format!("shard {shard_idx} tensor '{name}' missing shape"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for s in shape_arr {
            shape.push(
                s.as_usize()
                    .ok_or_else(|| format!("shard {shard_idx} tensor '{name}' bad shape"))?,
            );
        }
        let offs = v
            .get("data_offsets")
            .and_then(|x| x.as_arr())
            .ok_or_else(|| format!("shard {shard_idx} tensor '{name}' missing data_offsets"))?;
        if offs.len() != 2 {
            return Err(format!("shard {shard_idx} tensor '{name}' bad data_offsets"));
        }
        let start = offs[0]
            .as_usize()
            .ok_or_else(|| format!("shard {shard_idx} tensor '{name}' bad start offset"))?;
        let end = offs[1]
            .as_usize()
            .ok_or_else(|| format!("shard {shard_idx} tensor '{name}' bad end offset"))?;
        if end < start || end > payload_len {
            return Err(format!(
                "shard {shard_idx} tensor '{name}' offsets [{start}..{end}) out of bounds (payload {payload_len})"
            ));
        }
        out.insert(
            name.clone(),
            FitqShardTensor {
                shard_idx,
                dtype,
                shape,
                data_offset: data_offset + start,
                data_len: end - start,
            },
        );
    }
    Ok((data_offset, out))
}

fn req_str<'a>(obj: &'a JsonValue, key: &str, ctx: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("{ctx}: missing string key '{key}'"))
}

fn req_usize(obj: &JsonValue, key: &str, ctx: &str) -> Result<usize, String> {
    let v = obj
        .get(key)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| format!("{ctx}: missing integer key '{key}'"))?;
    if !v.is_finite() || v < 0.0 || v.fract() != 0.0 {
        return Err(format!("{ctx}: key '{key}' must be a non-negative integer, got {v}"));
    }
    Ok(v as usize)
}

fn req_i64(obj: &JsonValue, key: &str, ctx: &str) -> Result<i64, String> {
    let v = obj
        .get(key)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| format!("{ctx}: missing integer key '{key}'"))?;
    if !v.is_finite() || v.fract() != 0.0 {
        return Err(format!("{ctx}: key '{key}' must be an integer, got {v}"));
    }
    Ok(v as i64)
}

fn req_shape(obj: &JsonValue, ctx: &str) -> Result<Vec<usize>, String> {
    let arr = obj
        .get("shape")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| format!("{ctx}: missing shape"))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let f = v
            .as_f64()
            .ok_or_else(|| format!("{ctx}: shape entry not numeric"))?;
        if !f.is_finite() || f < 0.0 || f.fract() != 0.0 {
            return Err(format!("{ctx}: bad shape entry {f}"));
        }
        out.push(f as usize);
    }
    Ok(out)
}

fn read_u32_le_vec(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("u32 byte slice len {} not multiple of 4", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_u16_le_vec(bytes: &[u8]) -> Result<Vec<u16>, String> {
    if !bytes.len().is_multiple_of(2) {
        return Err(format!("u16 byte slice len {} not multiple of 2", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn read_f32_le_vec(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("f32 byte slice len {} not multiple of 4", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

impl FitqCheckpoint {
    pub fn open(dir: &Path) -> Result<Self, String> {
        Self::open_with_options(dir, false, false, true)
    }

    pub fn open_with_options(
        dir: &Path,
        allow_partial: bool,
        allow_trim: bool,
        verify_digests: bool,
    ) -> Result<Self, String> {
        let manifest_path = dir.join("fitq_manifest.json");
        let raw_manifest = fs::read(&manifest_path)
            .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
        let manifest = parse_json(&raw_manifest)?;
        let format = req_str(&manifest, "format", "manifest")?;
        if format != "FITQ" {
            return Err(format!("unsupported manifest format '{format}'"));
        }
        let version = req_usize(&manifest, "version", "manifest")?;
        if version != 2 {
            return Err(format!("unsupported FITQ container version {version} (expected 2)"));
        }
        let tile_order = req_str(&manifest, "tile_order", "manifest")?;
        if tile_order != "input_major" {
            return Err(format!("unsupported FITQ tile_order '{tile_order}'"));
        }

        let meta = manifest
            .get("meta")
            .ok_or_else(|| "manifest missing meta".to_string())?;
        if meta.get("sizes").is_some() || meta.get("stats").is_some() {
            return Err("forbidden meta.sizes or meta.stats in FITQ v2 manifest".into());
        }
        if let Some(req_feat) = meta.get("required_features") {
            let arr = req_feat
                .as_arr()
                .ok_or_else(|| "meta.required_features must be an array".to_string())?;
            if !arr.is_empty() {
                return Err(format!(
                    "unsupported FITQ required_features: {:?}",
                    arr.iter().map(|v| v.as_str()).collect::<Vec<_>>()
                ));
            }
        }
        let partial = meta
            .get("partial")
            .ok_or_else(|| "manifest meta missing required key 'partial'".to_string())?;
        if !matches!(partial, JsonValue::Null) && !allow_partial {
            return Err("refusing partial FITQ checkpoint without allow_partial".into());
        }
        if let Some(trim) = meta.get("trim")
            && !matches!(trim, JsonValue::Null)
            && !allow_trim
        {
            return Err("refusing trimmed FITQ checkpoint without allow_trim".into());
        }
        let a8_block_size = match meta.get("a8_block_size") {
            None => Some(128usize),
            Some(JsonValue::Null) => None,
            Some(v) => {
                let f = v
                    .as_f64()
                    .ok_or_else(|| "meta.a8_block_size must be null or integer".to_string())?;
                if !f.is_finite() || f < 16.0 || f.fract() != 0.0 || !(f as usize).is_power_of_two()
                {
                    return Err(format!("invalid meta.a8_block_size={f}"));
                }
                Some(f as usize)
            }
        };
        let names_obj = meta
            .get("names")
            .ok_or_else(|| "manifest meta missing required key 'names'".to_string())?;
        let names = FitqNames {
            embedding: req_str(names_obj, "embedding", "meta.names")?.to_string(),
            experts: req_str(names_obj, "experts", "meta.names")?.to_string(),
            head: req_str(names_obj, "head", "meta.names")?.to_string(),
            layers: req_str(names_obj, "layers", "meta.names")?.to_string(),
        };
        if names.embedding.is_empty()
            || names.experts.is_empty()
            || names.head.is_empty()
            || names.layers.is_empty()
        {
            return Err("meta.names entries must be non-empty".into());
        }

        if let Some(src_files) = meta.get("source_files") {
            let sf_obj = src_files
                .as_obj()
                .ok_or_else(|| "meta.source_files must be an object".to_string())?;
            for (fname, desc) in sf_obj {
                if fname.is_empty()
                    || fname == "."
                    || fname == ".."
                    || fname == "fitq_manifest.json"
                    || fname.ends_with(".safetensors")
                    || fname.ends_with(".safetensors.index.json")
                    || fname.ends_with(".fitq")
                    || fname.ends_with(".fitq.shard")
                    || !fname
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
                {
                    return Err(format!("invalid meta.source_files key '{fname}'"));
                }
                if verify_digests {
                    let fpath = dir.join(fname);
                    let fbytes = fs::read(&fpath)
                        .map_err(|e| format!("read source_file {}: {e}", fpath.display()))?;
                    let exp_bytes = req_usize(desc, "bytes", fname)?;
                    let exp_sha = req_str(desc, "sha256", fname)?;
                    if fbytes.len() != exp_bytes {
                        return Err(format!(
                            "source_file '{fname}' bytes {} != {exp_bytes}",
                            fbytes.len()
                        ));
                    }
                    let got_sha = sha256_hex(&fbytes);
                    if got_sha != exp_sha {
                        return Err(format!(
                            "source_file '{fname}' sha256 mismatch: {got_sha} != {exp_sha}"
                        ));
                    }
                }
            }
        }

        let sig = req_str(meta, "signature", "meta")?;
        verify_manifest_signature(&raw_manifest, sig)?;

        let tensors_val = manifest
            .get("tensors")
            .ok_or_else(|| "manifest missing tensors".to_string())?;
        let tensor_sha_val = meta
            .get("tensor_sha256")
            .ok_or_else(|| "manifest meta missing tensor_sha256".to_string())?;
        let exp_weights_sha = req_str(meta, "weights_sha256", "meta")?;
        let got_weights_sha = compute_weights_sha256_v2(tensors_val, tensor_sha_val)?;
        if got_weights_sha != exp_weights_sha {
            return Err(format!(
                "FITQ weights_sha256 mismatch: expected {exp_weights_sha}, got {got_weights_sha}"
            ));
        }

        let mut tensor_sha256 = BTreeMap::new();
        for (k, v) in tensor_sha_val
            .as_obj()
            .ok_or_else(|| "meta.tensor_sha256 must be an object".to_string())?
        {
            tensor_sha256.insert(
                k.clone(),
                v.as_str()
                    .ok_or_else(|| format!("tensor_sha256['{k}'] not a string"))?
                    .to_string(),
            );
        }

        let shards_arr = meta
            .get("shards")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| "meta.shards missing or not array".to_string())?;
        let mut shards = Vec::with_capacity(shards_arr.len());
        let mut st_tensors = BTreeMap::new();
        for (sidx, sdesc) in shards_arr.iter().enumerate() {
            let fname = req_str(sdesc, "file", "meta.shards")?;
            if fname.is_empty()
                || fname == "."
                || fname == ".."
                || fname.contains("..")
                || !fname
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
            {
                return Err(format!("invalid meta.shards[{sidx}].file '{fname}'"));
            }
            let exp_bytes = req_usize(sdesc, "bytes", "meta.shards")?;
            let exp_doff = req_usize(sdesc, "data_offset", "meta.shards")?;
            let exp_sha = req_str(sdesc, "sha256", "meta.shards")?;
            let path = dir.join(fname);
            let mmap = MmapFile::open(&path)?;
            if mmap.as_bytes().len() != exp_bytes {
                return Err(format!(
                    "shard '{fname}' bytes {} != {exp_bytes}",
                    mmap.as_bytes().len()
                ));
            }
            if verify_digests {
                let got_sha = sha256_hex(mmap.as_bytes());
                if got_sha != exp_sha {
                    return Err(format!(
                        "shard '{fname}' sha256 mismatch: {got_sha} != {exp_sha}"
                    ));
                }
            }
            let (doff, map) = parse_safetensors_index(sidx, mmap.as_bytes())?;
            if doff != exp_doff {
                return Err(format!(
                    "shard '{fname}' data_offset {doff} != {exp_doff}"
                ));
            }
            for (tname, info) in map {
                if tname == "__fitq_shard_pad" || tname.starts_with("__fitq_pad_") {
                    continue;
                }
                if st_tensors.insert(tname.clone(), info).is_some() {
                    return Err(format!("duplicate safetensors tensor '{tname}' across shards"));
                }
            }
            shards.push(mmap);
        }

        let mut records = BTreeMap::new();
        let t_obj = tensors_val
            .as_obj()
            .ok_or_else(|| "tensors must be an object".to_string())?;
        for (name, rec) in t_obj {
            let kind_str = req_str(rec, "kind", name)?;
            if matches!(
                kind_str,
                "plain6" | "int6row" | "packed4row" | "nvfp4" | "mxfp8"
            ) {
                return Err(format!("retired FITQ storage kind '{kind_str}' in '{name}'"));
            }
            let layer = req_i64(rec, "layer", name)?;
            let role = req_str(rec, "role", name)?.to_string();
            let shape = req_shape(rec, name)?;
            let shard_idx = req_usize(rec, "shard", name)?;
            if shard_idx >= shards.len() {
                return Err(format!("tensor '{name}' shard {shard_idx} out of range"));
            }
            let parts_obj = rec
                .get("parts")
                .and_then(|v| v.as_obj())
                .ok_or_else(|| format!("tensor '{name}' missing parts"))?;
            let mut parts = BTreeMap::new();
            for (pk, pv) in parts_obj {
                parts.insert(
                    pk.clone(),
                    pv.as_str()
                        .ok_or_else(|| format!("tensor '{name}' part '{pk}' not string"))?
                        .to_string(),
                );
            }
            if verify_digests {
                let exp_tsha = tensor_sha256
                    .get(name)
                    .ok_or_else(|| format!("meta.tensor_sha256 missing '{name}'"))?;
                let mut chunks: Vec<&[u8]> = Vec::with_capacity(parts.len());
                for st_name in parts.values() {
                    let info = st_tensors
                        .get(st_name)
                        .ok_or_else(|| format!("tensor '{name}' missing shard part '{st_name}'"))?;
                    chunks.push(
                        &shards[info.shard_idx].as_bytes()
                            [info.data_offset..info.data_offset + info.data_len],
                    );
                }
                let got_tsha = bytes_to_hex(&sha256_chunks(&chunks));
                if got_tsha != *exp_tsha {
                    return Err(format!(
                        "tensor '{name}' sha256 mismatch: {got_tsha} != {exp_tsha}"
                    ));
                }
            }
            let get_part = |logical: &str| -> Result<String, String> {
                let st_name = parts
                    .get(logical)
                    .ok_or_else(|| format!("tensor '{name}' missing part '{logical}'"))?;
                if !st_tensors.contains_key(st_name) {
                    return Err(format!("tensor '{name}' part '{st_name}' absent from shards"));
                }
                Ok(st_name.clone())
            };
            let kind = match kind_str {
                "packed" => {
                    for forbidden in ["L", "kS", "V", "centre", "s_row_dtype"] {
                        if rec.get(forbidden).is_some() {
                            return Err(format!(
                                "compact v2 tensor '{name}' must omit '{forbidden}'"
                            ));
                        }
                    }
                    let code_str = req_str(rec, "code", name)?;
                    let code = fitq_code_by_name(code_str)?;
                    let tile_order = req_str(rec, "tile_order", name)?;
                    if tile_order != "input_major" {
                        return Err(format!("tensor '{name}' tile_order '{tile_order}' != input_major"));
                    }
                    let unit = rec
                        .get("unit")
                        .and_then(|v| v.as_f64())
                        .ok_or_else(|| format!("tensor '{name}' missing numeric unit"))?
                        as f32;
                    validate_unit(unit)?;
                    let rot_in = req_usize(rec, "rot_in", name)?;
                    let rot_out = req_usize(rec, "rot_out", name)?;
                    if shape.len() != 2 {
                        return Err(format!("packed tensor '{name}' must be 2D"));
                    }
                    if !rot_in.is_power_of_two() || !shape[1].is_multiple_of(rot_in) {
                        return Err(format!("tensor '{name}' invalid rot_in={rot_in}"));
                    }
                    if !rot_out.is_power_of_two() || !shape[0].is_multiple_of(rot_out) {
                        return Err(format!("tensor '{name}' invalid rot_out={rot_out}"));
                    }
                    let sign_in = match rec.get("sign_in") {
                        Some(JsonValue::String(s)) => Some(s.clone()),
                        Some(JsonValue::Null) => None,
                        _ => return Err(format!("tensor '{name}' invalid sign_in")),
                    };
                    if (rot_in > 1) != sign_in.is_some() {
                        return Err(format!("tensor '{name}' sign_in presence mismatch with rot_in={rot_in}"));
                    }
                    let streams_key = get_part("streams")?;
                    let s_row_key = get_part("s_row")?;
                    let out_signs_key = if rot_out > 1 {
                        Some(get_part("out_signs")?)
                    } else {
                        if parts.contains_key("out_signs") {
                            return Err(format!("tensor '{name}' has out_signs with rot_out=1"));
                        }
                        None
                    };
                    FitqRecordKind::Packed {
                        code,
                        unit,
                        rot_in,
                        rot_out,
                        sign_in,
                        streams_key,
                        s_row_key,
                        out_signs_key,
                    }
                }
                "plain8" => {
                    if shape.len() != 2 {
                        return Err(format!("plain8 tensor '{name}' must be 2D"));
                    }
                    let rot_in = req_usize(rec, "rot_in", name)?;
                    let rot_out = req_usize(rec, "rot_out", name)?;
                    if !rot_in.is_power_of_two() || !shape[1].is_multiple_of(rot_in) {
                        return Err(format!("tensor '{name}' invalid rot_in={rot_in}"));
                    }
                    if !rot_out.is_power_of_two() || !shape[0].is_multiple_of(rot_out) {
                        return Err(format!("tensor '{name}' invalid rot_out={rot_out}"));
                    }
                    let sign_in = match rec.get("sign_in") {
                        Some(JsonValue::String(s)) => Some(s.clone()),
                        Some(JsonValue::Null) => None,
                        _ => return Err(format!("tensor '{name}' invalid sign_in")),
                    };
                    if (rot_in > 1) != sign_in.is_some() {
                        return Err(format!("tensor '{name}' sign_in presence mismatch with rot_in={rot_in}"));
                    }
                    let u8_key = get_part("u8")?;
                    let s_row_key = get_part("s_row")?;
                    let out_signs_key = if rot_out > 1 {
                        Some(get_part("out_signs")?)
                    } else {
                        None
                    };
                    FitqRecordKind::Plain8 {
                        rot_in,
                        rot_out,
                        sign_in,
                        u8_key,
                        s_row_key,
                        out_signs_key,
                    }
                }
                "int8row" => {
                    if shape.len() != 2 {
                        return Err(format!("int8row tensor '{name}' must be 2D"));
                    }
                    FitqRecordKind::Int8Row {
                        scale_key: get_part("scale")?,
                        u8_key: get_part("u8")?,
                    }
                }
                "packedrow" => {
                    if shape.len() != 2 {
                        return Err(format!("packedrow tensor '{name}' must be 2D"));
                    }
                    let code_str = req_str(rec, "code", name)?;
                    let code = fitq_code_by_name(code_str)?;
                    let unit = rec
                        .get("unit")
                        .and_then(|v| v.as_f64())
                        .ok_or_else(|| format!("tensor '{name}' missing numeric unit"))?
                        as f32;
                    validate_unit(unit)?;
                    FitqRecordKind::PackedRow {
                        code,
                        unit,
                        scale_key: get_part("scale")?,
                        streams_key: get_part("streams")?,
                    }
                }
                "exact" => FitqRecordKind::Exact {
                    dtype: req_str(rec, "dtype", name)?.to_string(),
                    data_key: get_part("data")?,
                },
                "signs" => FitqRecordKind::Signs {
                    n: req_usize(rec, "n", name)?,
                    block: req_usize(rec, "block", name)?,
                    bits_key: get_part("bits")?,
                },
                other => return Err(format!("unknown FITQ storage kind '{other}' in '{name}'")),
            };
            records.insert(
                name.clone(),
                FitqTensorRecord {
                    name: name.clone(),
                    layer,
                    role,
                    shape,
                    shard_idx,
                    parts,
                    kind,
                },
            );
        }

        Ok(Self {
            names,
            a8_block_size,
            weights_sha256: exp_weights_sha.to_string(),
            tensor_sha256,
            records,
            shards,
            st_tensors,
        })
    }

    pub fn raw_part(&self, st_name: &str) -> Result<&[u8], String> {
        let info = self
            .st_tensors
            .get(st_name)
            .ok_or_else(|| format!("missing safetensors part '{st_name}'"))?;
        Ok(&self.shards[info.shard_idx].as_bytes()
            [info.data_offset..info.data_offset + info.data_len])
    }

    pub fn read_signs_words(&self, key: &str) -> Result<(usize, usize, Vec<u32>), String> {
        let rec = self
            .records
            .get(key)
            .ok_or_else(|| format!("missing signs record '{key}'"))?;
        let FitqRecordKind::Signs { n, block, bits_key } = &rec.kind else {
            return Err(format!("record '{key}' is not signs"));
        };
        let words = read_u32_le_vec(self.raw_part(bits_key)?)?;
        validate_signs_words(&words, *n, *block)?;
        Ok((*n, *block, words))
    }

    pub fn read_signs_neg(&self, key: &str) -> Result<(usize, Vec<u8>), String> {
        let (n, block, words) = self.read_signs_words(key)?;
        let neg = decode_signs(&words, n, block)?;
        Ok((block, neg))
    }

    pub fn read_part_u32(&self, st_name: &str) -> Result<Vec<u32>, String> {
        read_u32_le_vec(self.raw_part(st_name)?)
    }

    pub fn read_part_f32(&self, st_name: &str) -> Result<Vec<f32>, String> {
        read_f32_le_vec(self.raw_part(st_name)?)
    }

    pub fn read_part_u16(&self, st_name: &str) -> Result<Vec<u16>, String> {
        read_u16_le_vec(self.raw_part(st_name)?)
    }

    pub fn decode_rotated_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let rec = self
            .records
            .get(name)
            .ok_or_else(|| format!("missing FITQ tensor '{name}'"))?;
        match &rec.kind {
            FitqRecordKind::Packed {
                code,
                unit,
                streams_key,
                s_row_key,
                ..
            } => {
                let streams = self.read_part_u32(streams_key)?;
                let s_row = self.read_part_f32(s_row_key)?;
                decode_packed_rotated_f32(*code, rec.shape[0], rec.shape[1], &streams, *unit, &s_row)
            }
            FitqRecordKind::Plain8 {
                u8_key, s_row_key, ..
            } => {
                let u8_data = self.raw_part(u8_key)?;
                let s_row = self.read_part_f32(s_row_key)?;
                decode_plain8_rotated_f32(rec.shape[0], rec.shape[1], u8_data, &s_row)
            }
            FitqRecordKind::Int8Row { scale_key, u8_key } => {
                let sc = self.read_part_u16(scale_key)?;
                let u8_data = self.raw_part(u8_key)?;
                decode_int8row_f32(rec.shape[0], rec.shape[1], &sc, u8_data)
            }
            FitqRecordKind::PackedRow {
                code,
                unit,
                scale_key,
                streams_key,
            } => {
                let sc = self.read_part_u16(scale_key)?;
                let streams = self.read_part_u32(streams_key)?;
                decode_packedrow_f32(*code, rec.shape[0], rec.shape[1], *unit, &sc, &streams)
            }
            _ => Err(format!("tensor '{name}' is not a quantized weight matrix")),
        }
    }

    pub fn decode_unrotated_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let rec = self
            .records
            .get(name)
            .ok_or_else(|| format!("missing FITQ tensor '{name}'"))?;
        let w_tilde = self.decode_rotated_f32(name)?;
        match &rec.kind {
            FitqRecordKind::Packed {
                rot_in,
                rot_out,
                sign_in,
                out_signs_key,
                ..
            }
            | FitqRecordKind::Plain8 {
                rot_in,
                rot_out,
                sign_in,
                out_signs_key,
                ..
            } => {
                let in_neg = if *rot_in > 1 {
                    let sk = sign_in
                        .as_deref()
                        .ok_or_else(|| format!("tensor '{name}' missing sign_in"))?;
                    let (blk, neg) = self.read_signs_neg(sk)?;
                    if blk != *rot_in {
                        return Err(format!(
                            "tensor '{name}' sign_in block {blk} != rot_in {rot_in}"
                        ));
                    }
                    Some(neg)
                } else {
                    None
                };
                let out_neg = if *rot_out > 1 {
                    let ok = out_signs_key
                        .as_deref()
                        .ok_or_else(|| format!("tensor '{name}' missing out_signs"))?;
                    let ow = self.read_part_u32(ok)?;
                    Some(decode_signs(&ow, rec.shape[0], *rot_out)?)
                } else {
                    None
                };
                unrotate_weight_f64_to_f32(
                    &w_tilde,
                    rec.shape[0],
                    rec.shape[1],
                    *rot_in,
                    in_neg.as_deref(),
                    *rot_out,
                    out_neg.as_deref(),
                )
            }
            _ => Ok(w_tilde),
        }
    }

    pub fn expert_tensor_name(&self, layer: usize, eid: usize, part: &str) -> String {
        format_expert_tensor_name(&self.names, layer, eid, part)
    }

    pub fn pack_expert_record(
        &self,
        layer: usize,
        eid: usize,
        hs: usize,
        inter: usize,
    ) -> Result<(Vec<u8>, FitqExpertHeader, usize, usize), String> {
        let gu_name = self.expert_tensor_name(layer, eid, "gate_up");
        let dn_name = self.expert_tensor_name(layer, eid, "down");
        let gu_rec = self
            .records
            .get(&gu_name)
            .ok_or_else(|| format!("missing FITQ expert tensor '{gu_name}'"))?;
        let dn_rec = self
            .records
            .get(&dn_name)
            .ok_or_else(|| format!("missing FITQ expert tensor '{dn_name}'"))?;
        if gu_rec.shape != vec![2 * inter, hs] {
            return Err(format!(
                "FITQ '{gu_name}' shape {:?} != [{}, {hs}]",
                gu_rec.shape,
                2 * inter
            ));
        }
        if dn_rec.shape != vec![hs, inter] {
            return Err(format!(
                "FITQ '{dn_name}' shape {:?} != [{hs}, {inter}]",
                dn_rec.shape
            ));
        }
        let mut real_bytes_no_gu_in_signs = 0usize;
        let mut read_mat = |rec: &FitqTensorRecord, n: usize, k: usize, is_down: bool| -> Result<(u8, usize, usize, f32, &[u8], Vec<f32>, Option<Vec<u32>>, Option<Vec<u32>>), String> {
            let (code_id, rot_in, rot_out, unit, s_row_key, out_signs_key, sign_in, streams_raw) = match &rec.kind {
                FitqRecordKind::Packed {
                    code,
                    unit,
                    rot_in,
                    rot_out,
                    sign_in,
                    streams_key,
                    s_row_key,
                    out_signs_key,
                } => {
                    let s = self.raw_part(streams_key)?;
                    (code.id, *rot_in, *rot_out, *unit, s_row_key, out_signs_key, sign_in, s)
                }
                FitqRecordKind::Plain8 {
                    rot_in,
                    rot_out,
                    sign_in,
                    u8_key,
                    s_row_key,
                    out_signs_key,
                } => {
                    let s = self.raw_part(u8_key)?;
                    (FITQ_PLAIN8_CODE_ID, *rot_in, *rot_out, 1.0f32, s_row_key, out_signs_key, sign_in, s)
                }
                _ => return Err(format!("expert tensor '{}' must be packed or plain8", rec.name)),
            };
            let s_row = self.read_part_f32(s_row_key)?;
            validate_linear_s_row(&s_row, n)?;
            real_bytes_no_gu_in_signs += streams_raw.len() + s_row.len() * 4;
            let out_signs = if rot_out > 1 {
                let ok = out_signs_key.as_deref().ok_or_else(|| format!("expert '{}' missing out_signs", rec.name))?;
                let ow = self.read_part_u32(ok)?;
                validate_signs_words(&ow, n, rot_out)?;
                real_bytes_no_gu_in_signs += ow.len() * 4;
                Some(ow)
            } else {
                None
            };
            let in_signs = if rot_in > 1 {
                let sk = sign_in.as_deref().ok_or_else(|| format!("expert '{}' missing sign_in", rec.name))?;
                let (sn, sblk, sw) = self.read_signs_words(sk)?;
                if sn != k || sblk != rot_in {
                    return Err(format!("expert '{}' sign_in '{sk}' ({sn}, {sblk}) != ({k}, {rot_in})", rec.name));
                }
                if is_down {
                    real_bytes_no_gu_in_signs += sw.len() * 4;
                }
                Some(sw)
            } else {
                None
            };
            Ok((code_id, rot_in, rot_out, unit, streams_raw, s_row, out_signs, in_signs))
        };

        let (gu_cid, gu_ri, gu_ro, gu_u, gu_raw, gu_sr, gu_os, gu_is) =
            read_mat(gu_rec, 2 * inter, hs, false)?;
        let (dn_cid, dn_ri, dn_ro, dn_u, dn_raw, dn_sr, dn_os, dn_is) =
            read_mat(dn_rec, hs, inter, true)?;
        let gu_in = FitqMatrixPackInput {
            code_id: gu_cid,
            rot_in: gu_ri,
            rot_out: gu_ro,
            unit: gu_u,
            streams_or_u8: gu_raw,
            s_row: &gu_sr,
            out_signs_words: gu_os.as_deref(),
            in_signs_words: gu_is.as_deref(),
        };
        let dn_in = FitqMatrixPackInput {
            code_id: dn_cid,
            rot_in: dn_ri,
            rot_out: dn_ro,
            unit: dn_u,
            streams_or_u8: dn_raw,
            s_row: &dn_sr,
            out_signs_words: dn_os.as_deref(),
            in_signs_words: dn_is.as_deref(),
        };
        let (bytes, hdr) = pack_fitq_expert_record_from_parts(hs, inter, &gu_in, &dn_in)?;
        let gu_in_sign_bytes = if gu_ri > 1 { hs.div_ceil(32) * 4 } else { 0 };
        Ok((bytes, hdr, real_bytes_no_gu_in_signs, gu_in_sign_bytes))
    }

    pub fn records(&self) -> &BTreeMap<String, FitqTensorRecord> {
        &self.records
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitqMatrixHeader {
    pub magic: u32,
    pub code_id: u32,
    pub rows: u32,
    pub cols: u32,
    pub rot_in: u32,
    pub rot_out: u32,
    pub unit_bits: u32,
    pub flags: u32,
    pub streams_off_w: u32,
    pub srow_off_w: u32,
    pub in_signs_off_w: u32,
    pub out_signs_off_w: u32,
}

impl FitqMatrixHeader {
    pub fn to_bytes(&self) -> [u8; FITQ_MATRIX_HEADER_BYTES] {
        let words: [u32; FITQ_MATRIX_HEADER_WORDS] = [
            self.magic,
            self.code_id,
            self.rows,
            self.cols,
            self.rot_in,
            self.rot_out,
            self.unit_bits,
            self.flags,
            self.streams_off_w,
            self.srow_off_w,
            self.in_signs_off_w,
            self.out_signs_off_w,
            0,
            0,
            0,
            0,
        ];
        let mut out = [0u8; FITQ_MATRIX_HEADER_BYTES];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < FITQ_MATRIX_HEADER_BYTES {
            return Err(format!(
                "FITQ matrix header too short: {} < {FITQ_MATRIX_HEADER_BYTES}",
                bytes.len()
            ));
        }
        if !bytes.len().is_multiple_of(FITQ_SECTION_ALIGN_WORDS * 4) {
            return Err(format!(
                "FITQ matrix record length {} is not a multiple of {} bytes",
                bytes.len(),
                FITQ_SECTION_ALIGN_WORDS * 4
            ));
        }
        let rw = |i: usize| -> u32 {
            u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])
        };
        for i in 12..FITQ_MATRIX_HEADER_WORDS {
            let v = rw(i);
            if v != 0 {
                return Err(format!(
                    "FITQ matrix header reserved word {i} must be 0, got 0x{v:08x}"
                ));
            }
        }
        let hdr = Self {
            magic: rw(0),
            code_id: rw(1),
            rows: rw(2),
            cols: rw(3),
            rot_in: rw(4),
            rot_out: rw(5),
            unit_bits: rw(6),
            flags: rw(7),
            streams_off_w: rw(8),
            srow_off_w: rw(9),
            in_signs_off_w: rw(10),
            out_signs_off_w: rw(11),
        };
        if hdr.magic != FITQ_MATRIX_MAGIC {
            return Err(format!("bad FITQ matrix header magic 0x{:08x}", hdr.magic));
        }
        if hdr.code_id > FITQ_PLAIN8_CODE_ID as u32 {
            return Err(format!("invalid FITQ matrix code_id={}", hdr.code_id));
        }
        let rows = hdr.rows as usize;
        let cols = hdr.cols as usize;
        if rows == 0 || cols == 0 || !rows.is_multiple_of(16) || !cols.is_multiple_of(16) {
            return Err(format!(
                "invalid FITQ matrix dims rows={rows} cols={cols} (must be positive multiples of 16)"
            ));
        }
        if !hdr.rot_in.is_power_of_two()
            || hdr.rot_in as usize > FITQ_MAX_ROT_IN
            || !cols.is_multiple_of(hdr.rot_in as usize)
        {
            return Err(format!(
                "invalid FITQ matrix rot_in={} for cols={cols}",
                hdr.rot_in
            ));
        }
        if !hdr.rot_out.is_power_of_two()
            || hdr.rot_out as usize > FITQ_MAX_ROT_OUT
            || !rows.is_multiple_of(hdr.rot_out as usize)
        {
            return Err(format!(
                "invalid FITQ matrix rot_out={} for rows={rows}",
                hdr.rot_out
            ));
        }
        let unit = f32::from_bits(hdr.unit_bits);
        if !unit.is_finite() {
            return Err("FITQ matrix header contains non-finite unit".into());
        }
        if hdr.code_id == FITQ_PLAIN8_CODE_ID as u32 {
            if hdr.unit_bits != 1.0f32.to_bits() {
                return Err(format!(
                    "FITQ plain8 matrix unit must be 1.0, got {unit}"
                ));
            }
        } else if unit <= 0.0 {
            return Err(format!(
                "FITQ matrix unit must be finite positive, got {unit}"
            ));
        }
        if hdr.flags != FITQ_EXPERT_FLAG_HVX_INTERLEAVED {
            return Err(format!(
                "unsupported FITQ matrix flags=0x{:x} (expected 0x{:x})",
                hdr.flags, FITQ_EXPERT_FLAG_HVX_INTERLEAVED
            ));
        }
        let total_w = bytes.len() / 4;
        let stream_w = fitq_matrix_payload_words(hdr.code_id as u8, rows, cols)?;
        let mut prev_end = FITQ_SECTION_ALIGN_WORDS;
        let mut check_span =
            |off: u32, len: usize, align_w: usize, min_off: usize, label: &str| -> Result<(), String> {
                let start = off as usize;
                if !start.is_multiple_of(align_w) {
                    return Err(format!(
                        "FITQ matrix {label} word offset {start} is not {align_w}-word aligned"
                    ));
                }
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| format!("FITQ matrix {label} offset overflow"))?;
                if start < min_off || end > total_w {
                    return Err(format!(
                        "FITQ matrix {label} span [{start}..{end}) out of bounds (min {min_off}, record {total_w} words)"
                    ));
                }
                if start < prev_end {
                    return Err(format!(
                        "FITQ matrix {label} span [{start}..{end}) overlaps or precedes previous section ending at word {prev_end}"
                    ));
                }
                prev_end = end;
                Ok(())
            };
        check_span(
            hdr.streams_off_w,
            stream_w,
            FITQ_SECTION_ALIGN_WORDS,
            FITQ_SECTION_ALIGN_WORDS,
            "streams",
        )?;
        check_span(
            hdr.srow_off_w,
            rows,
            FITQ_SECTION_ALIGN_WORDS,
            FITQ_SECTION_ALIGN_WORDS,
            "srow",
        )?;
        if hdr.rot_in == 1 {
            if hdr.in_signs_off_w != 0 {
                return Err(format!(
                    "FITQ matrix in_signs_off_w must be 0 when rot_in=1, got {}",
                    hdr.in_signs_off_w
                ));
            }
        } else {
            check_span(
                hdr.in_signs_off_w,
                cols.div_ceil(32),
                4,
                FITQ_MATRIX_HEADER_WORDS,
                "in_signs",
            )?;
        }
        if hdr.rot_out == 1 {
            if hdr.out_signs_off_w != 0 {
                return Err(format!(
                    "FITQ matrix out_signs_off_w must be 0 when rot_out=1, got {}",
                    hdr.out_signs_off_w
                ));
            }
        } else {
            check_span(
                hdr.out_signs_off_w,
                rows.div_ceil(32),
                4,
                FITQ_MATRIX_HEADER_WORDS,
                "out_signs",
            )?;
        }
        Ok(hdr)
    }

    pub fn validate_against_dims(&self, rows: usize, cols: usize) -> Result<(), String> {
        if self.rows as usize != rows || self.cols as usize != cols {
            return Err(format!(
                "FITQ matrix dims ({}, {}) != tensor dims ({rows}, {cols})",
                self.rows, self.cols
            ));
        }
        Ok(())
    }
}

pub fn validate_fitq_matrix_record(rec: &[u8]) -> Result<FitqMatrixHeader, String> {
    let hdr = FitqMatrixHeader::from_bytes(rec)?;
    let rows = hdr.rows as usize;
    let cols = hdr.cols as usize;
    let srow_off = hdr.srow_off_w as usize;
    for r in 0..rows {
        let s = f32::from_bits(read_u32_at(rec, srow_off + r));
        if !s.is_finite() || s.abs() < f32::MIN_POSITIVE {
            return Err(format!("FITQ matrix s_row[{r}]={s} is not finite normal"));
        }
    }
    if hdr.rot_in > 1 {
        validate_signs_words_at(rec, hdr.in_signs_off_w as usize, cols, hdr.rot_in as usize)?;
    }
    if hdr.rot_out > 1 {
        validate_signs_words_at(rec, hdr.out_signs_off_w as usize, rows, hdr.rot_out as usize)?;
    }
    Ok(hdr)
}

pub fn validate_fitq_matrix_record_full(rec: &[u8]) -> Result<FitqMatrixHeader, String> {
    let hdr = validate_fitq_matrix_record(rec)?;
    let rows = hdr.rows as usize;
    let cols = hdr.cols as usize;
    if hdr.code_id != FITQ_PLAIN8_CODE_ID as u32 {
        let spec = fitq_code_by_id(hdr.code_id as u8)?;
        let nt_n = rows / 16;
        let nt_k = cols / 16;
        let w_words = spec.words_per_tile;
        let streams_off = hdr.streams_off_w as usize;
        let n_grp = nt_n.div_ceil(FITQ_HVX_TILE_GROUP);
        let mut tile_words = [0u32; 48];
        let mut tile_q = [0u8; 256];
        for grp in 0..n_grp {
            let t0 = grp * FITQ_HVX_TILE_GROUP;
            let g_tiles = (nt_n - t0).min(FITQ_HVX_TILE_GROUP);
            let grp_word_off = streams_off + t0 * nt_k * w_words;
            for kt in 0..nt_k {
                for lane in 0..g_tiles {
                    for w in 0..w_words {
                        tile_words[w] =
                            read_u32_at(rec, grp_word_off + (kt * w_words + w) * g_tiles + lane);
                    }
                    decode_tile_q(spec, &tile_words[..w_words], &mut tile_q)?;
                }
            }
        }
    }
    Ok(hdr)
}

pub fn pack_fitq_matrix_record(
    rows: usize,
    cols: usize,
    m: &FitqMatrixPackInput<'_>,
) -> Result<(Vec<u8>, FitqMatrixHeader), String> {
    if rows == 0 || cols == 0 || !rows.is_multiple_of(16) || !cols.is_multiple_of(16) {
        return Err(format!(
            "invalid FITQ matrix dims rows={rows} cols={cols} (must be positive multiples of 16)"
        ));
    }
    if m.code_id > FITQ_PLAIN8_CODE_ID {
        return Err(format!("FITQ matrix: invalid code_id {}", m.code_id));
    }
    if !m.rot_in.is_power_of_two() || m.rot_in > FITQ_MAX_ROT_IN || !cols.is_multiple_of(m.rot_in) {
        return Err(format!(
            "FITQ matrix: invalid rot_in={} for cols={cols}",
            m.rot_in
        ));
    }
    if !m.rot_out.is_power_of_two()
        || m.rot_out > FITQ_MAX_ROT_OUT
        || !rows.is_multiple_of(m.rot_out)
    {
        return Err(format!(
            "FITQ matrix: invalid rot_out={} for rows={rows}",
            m.rot_out
        ));
    }
    validate_linear_s_row(m.s_row, rows)?;

    let mut out_words = vec![0u32; FITQ_MATRIX_HEADER_WORDS];
    let push_aligned = |dst: &mut Vec<u32>, src: &[u32], align_w: usize| -> u32 {
        while !dst.len().is_multiple_of(align_w) {
            dst.push(0);
        }
        let off = dst.len() as u32;
        dst.extend_from_slice(src);
        off
    };
    let push_raw_bytes = |dst: &mut Vec<u32>, raw: &[u8], align_w: usize| -> u32 {
        while !dst.len().is_multiple_of(align_w) {
            dst.push(0);
        }
        let off = dst.len() as u32;
        let nw = raw.len().div_ceil(4);
        for i in 0..nw {
            let mut b = [0u8; 4];
            let s = i * 4;
            let take = (raw.len() - s).min(4);
            b[..take].copy_from_slice(&raw[s..s + take]);
            dst.push(u32::from_le_bytes(b));
        }
        off
    };

    let (unit, streams_off_w) = if m.code_id == FITQ_PLAIN8_CODE_ID {
        let need_b = rows
            .checked_mul(cols)
            .ok_or_else(|| "FITQ matrix: plain8 size overflow".to_string())?;
        if m.streams_or_u8.len() != need_b {
            return Err(format!(
                "FITQ matrix: plain8 len {} != {need_b}",
                m.streams_or_u8.len()
            ));
        }
        let off = push_raw_bytes(&mut out_words, m.streams_or_u8, FITQ_SECTION_ALIGN_WORDS);
        (1.0f32, off)
    } else {
        let spec = fitq_code_by_id(m.code_id)?;
        validate_unit(m.unit)?;
        let raw_words = read_u32_le_vec(m.streams_or_u8)?;
        let hvx_words = interleave_streams_hvx(&raw_words, rows, cols, spec.words_per_tile)?;
        let off = push_aligned(&mut out_words, &hvx_words, FITQ_SECTION_ALIGN_WORDS);
        (m.unit, off)
    };

    let mut srow_words = Vec::with_capacity(m.s_row.len());
    for &s in m.s_row {
        srow_words.push(s.to_bits());
    }
    let srow_off_w = push_aligned(&mut out_words, &srow_words, FITQ_SECTION_ALIGN_WORDS);

    let in_signs_off_w = if m.rot_in > 1 {
        let iw = m
            .in_signs_words
            .ok_or_else(|| "FITQ matrix: missing in_signs".to_string())?;
        validate_signs_words(iw, cols, m.rot_in)?;
        push_aligned(&mut out_words, iw, 4)
    } else {
        0
    };
    let out_signs_off_w = if m.rot_out > 1 {
        let ow = m
            .out_signs_words
            .ok_or_else(|| "FITQ matrix: missing out_signs".to_string())?;
        validate_signs_words(ow, rows, m.rot_out)?;
        push_aligned(&mut out_words, ow, 4)
    } else {
        0
    };
    while !out_words.len().is_multiple_of(FITQ_SECTION_ALIGN_WORDS) {
        out_words.push(0);
    }

    let hdr = FitqMatrixHeader {
        magic: FITQ_MATRIX_MAGIC,
        code_id: m.code_id as u32,
        rows: rows as u32,
        cols: cols as u32,
        rot_in: m.rot_in as u32,
        rot_out: m.rot_out as u32,
        unit_bits: unit.to_bits(),
        flags: FITQ_EXPERT_FLAG_HVX_INTERLEAVED,
        streams_off_w,
        srow_off_w,
        in_signs_off_w,
        out_signs_off_w,
    };
    let hdr_bytes = hdr.to_bytes();
    let mut bytes = vec![0u8; out_words.len() * 4];
    for (i, w) in out_words.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    bytes[..FITQ_MATRIX_HEADER_BYTES].copy_from_slice(&hdr_bytes);
    validate_fitq_matrix_record(&bytes)?;
    Ok((bytes, hdr))
}

pub fn matvec_fitq_matrix_with_header_f32(
    hdr: &FitqMatrixHeader,
    rec: &[u8],
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    matvec_fitq_matrix_with_header_impl(hdr, rec, x, out, false)
}

fn matvec_fitq_matrix_with_header_impl(
    hdr: &FitqMatrixHeader,
    rec: &[u8],
    x: &[f32],
    out: &mut [f32],
    use_a8_if_rotated: bool,
) -> Result<(), String> {
    let rows = hdr.rows as usize;
    let cols = hdr.cols as usize;
    if x.len() != cols || out.len() != rows {
        return Err(format!(
            "FITQ matrix matvec len mismatch: shape=[{rows},{cols}] x={} out={}",
            x.len(),
            out.len()
        ));
    }
    let stream_w = fitq_matrix_payload_words(hdr.code_id as u8, rows, cols)?;
    let streams_off_b = (hdr.streams_off_w as usize)
        .checked_mul(4)
        .ok_or_else(|| "FITQ matrix streams offset overflow".to_string())?;
    let streams_len_b = stream_w
        .checked_mul(4)
        .ok_or_else(|| "FITQ matrix streams length overflow".to_string())?;
    let streams_bytes = rec
        .get(streams_off_b..streams_off_b.checked_add(streams_len_b).ok_or_else(|| "FITQ matrix streams end overflow".to_string())?)
        .ok_or_else(|| "FITQ matrix streams span out of bounds".to_string())?;
    let srow_off_b = (hdr.srow_off_w as usize)
        .checked_mul(4)
        .ok_or_else(|| "FITQ matrix srow offset overflow".to_string())?;
    let srow_len_b = rows
        .checked_mul(4)
        .ok_or_else(|| "FITQ matrix srow length overflow".to_string())?;
    let srow_bytes = rec
        .get(srow_off_b..srow_off_b.checked_add(srow_len_b).ok_or_else(|| "FITQ matrix srow end overflow".to_string())?)
        .ok_or_else(|| "FITQ matrix srow span out of bounds".to_string())?;

    let mut x_rot = vec![0.0f32; cols];
    apply_signs_and_fwht_in_f32_bytes(
        x,
        hdr.rot_in as usize,
        rec,
        hdr.in_signs_off_w as usize,
        &mut x_rot,
    )?;
    let use_a8 = use_a8_if_rotated && hdr.rot_in > 1;
    matvec_fitq_hvx_core(
        hdr.code_id as u8,
        rows,
        cols,
        stream_w,
        |i| read_u32_at(streams_bytes, i),
        |r| f32::from_bits(read_u32_at(srow_bytes, r)),
        f32::from_bits(hdr.unit_bits),
        &x_rot,
        use_a8,
        true,
        out,
    )?;
    apply_fwht_and_signs_out_f32_bytes(out, hdr.rot_out as usize, rec, hdr.out_signs_off_w as usize)?;
    Ok(())
}

fn matvec_fitq_matrix_impl(
    rec: &[u8],
    x: &[f32],
    out: &mut [f32],
    use_a8_if_rotated: bool,
) -> Result<(), String> {
    let hdr = FitqMatrixHeader::from_bytes(rec)?;
    matvec_fitq_matrix_with_header_impl(&hdr, rec, x, out, use_a8_if_rotated)
}

pub fn matvec_fitq_matrix_f32(rec: &[u8], x: &[f32], out: &mut [f32]) -> Result<(), String> {
    matvec_fitq_matrix_impl(rec, x, out, false)
}

pub fn matvec_fitq_matrix_a8(rec: &[u8], x: &[f32], out: &mut [f32]) -> Result<(), String> {
    matvec_fitq_matrix_impl(rec, x, out, true)
}

pub fn dequantize_fitq_matrix_f32(rec: &[u8]) -> Result<Vec<f32>, String> {
    let hdr = FitqMatrixHeader::from_bytes(rec)?;
    let rows = hdr.rows as usize;
    let cols = hdr.cols as usize;
    let words = read_u32_le_vec(rec)?;
    let s_row: Vec<f32> = words[hdr.srow_off_w as usize..hdr.srow_off_w as usize + rows]
        .iter()
        .map(|&w| f32::from_bits(w))
        .collect();
    validate_linear_s_row(&s_row, rows)?;
    let w_tilde = if hdr.code_id == FITQ_PLAIN8_CODE_ID as u32 {
        let start_b = (hdr.streams_off_w as usize) * 4;
        let len_b = rows * cols;
        decode_plain8_rotated_f32(rows, cols, &rec[start_b..start_b + len_b], &s_row)?
    } else {
        let spec = fitq_code_by_id(hdr.code_id as u8)?;
        let stream_w = fitq_matrix_payload_words(hdr.code_id as u8, rows, cols)?;
        let hvx = &words[hdr.streams_off_w as usize..hdr.streams_off_w as usize + stream_w];
        let raw = deinterleave_streams_hvx(hvx, rows, cols, spec.words_per_tile)?;
        decode_packed_rotated_f32(
            spec,
            rows,
            cols,
            &raw,
            f32::from_bits(hdr.unit_bits),
            &s_row,
        )?
    };
    let in_neg = if hdr.rot_in > 1 {
        let s = hdr.in_signs_off_w as usize;
        Some(decode_signs(&words[s..s + cols.div_ceil(32)], cols, hdr.rot_in as usize)?)
    } else {
        None
    };
    let out_neg = if hdr.rot_out > 1 {
        let s = hdr.out_signs_off_w as usize;
        Some(decode_signs(&words[s..s + rows.div_ceil(32)], rows, hdr.rot_out as usize)?)
    } else {
        None
    };
    unrotate_weight_f64_to_f32(
        &w_tilde,
        rows,
        cols,
        hdr.rot_in as usize,
        in_neg.as_deref(),
        hdr.rot_out as usize,
        out_neg.as_deref(),
    )
}

fn validate_perm(perm: &[usize]) -> Result<(), String> {
    if perm.is_empty() {
        return Err("FITQ permutation must not be empty".to_string());
    }
    let mut seen = vec![false; perm.len()];
    for &src in perm {
        if src >= perm.len() {
            return Err(format!(
                "FITQ permutation index {src} out of range for len {}",
                perm.len()
            ));
        }
        if seen[src] {
            return Err(format!("FITQ permutation contains duplicate index {src}"));
        }
        seen[src] = true;
    }
    Ok(())
}

fn permute_sign_bits(
    words: &[u32],
    total_bits: usize,
    prefix: usize,
    block: usize,
    perm: &[usize],
) -> Result<Vec<u32>, String> {
    let end = perm
        .len()
        .checked_mul(block)
        .and_then(|v| prefix.checked_add(v))
        .ok_or_else(|| "FITQ sign permutation size overflow".to_string())?;
    if end != total_bits {
        return Err(format!(
            "FITQ sign permutation span {end} != total_bits {total_bits}"
        ));
    }
    let need_words = total_bits.div_ceil(32);
    if words.len() != need_words {
        return Err(format!(
            "FITQ sign words len {} != expected {need_words}",
            words.len()
        ));
    }
    let mut out = words.to_vec();
    for (dst_h, &src_h) in perm.iter().enumerate() {
        let s0 = prefix + src_h * block;
        let d0 = prefix + dst_h * block;
        for i in 0..block {
            let s_bit = s0 + i;
            let d_bit = d0 + i;
            let val = (words[s_bit >> 5] >> (s_bit & 31)) & 1;
            let mask = 1u32 << (d_bit & 31);
            if val != 0 {
                out[d_bit >> 5] |= mask;
            } else {
                out[d_bit >> 5] &= !mask;
            }
        }
    }
    Ok(out)
}

enum MatrixPerm<'a> {
    Rows {
        prefix_rows: usize,
        block_rows: usize,
        perm: &'a [usize],
    },
    Cols {
        block_cols: usize,
        perm: &'a [usize],
    },
}

struct DeltaNetVPermPlan {
    qk_rows: usize,
    v_head_dim: usize,
    perm: Vec<usize>,
    deltanet_layers: Vec<bool>,
    fused_qkv_gate: bool,
}

impl DeltaNetVPermPlan {
    fn build(
        ssm_num_k_heads: usize,
        ssm_num_v_heads: usize,
        ssm_state_size: usize,
        ssm_inner_size: usize,
        deltanet_layers: Vec<bool>,
        fused_qkv_gate: bool,
    ) -> Result<Option<Self>, String> {
        if !deltanet_layers.iter().any(|&d| d) {
            return Ok(None);
        }
        let Some(perm) = ssm_v_head_perm(ssm_num_k_heads, ssm_num_v_heads)? else {
            return Ok(None);
        };
        let qk_rows = 2usize
            .checked_mul(ssm_num_k_heads)
            .and_then(|v| v.checked_mul(ssm_state_size))
            .ok_or_else(|| "DeltaNet qk_rows overflow".to_string())?;
        if !ssm_inner_size.is_multiple_of(ssm_num_v_heads) {
            return Err(format!(
                "DeltaNet ssm_inner_size={ssm_inner_size} not divisible by ssm_num_v_heads={ssm_num_v_heads}"
            ));
        }
        let v_head_dim = ssm_inner_size / ssm_num_v_heads;
        if v_head_dim == 0 {
            return Err("DeltaNet v_head_dim must be > 0".to_string());
        }
        Ok(Some(Self {
            qk_rows,
            v_head_dim,
            perm,
            deltanet_layers,
            fused_qkv_gate,
        }))
    }

    fn from_base(arch_id: ArchId, config_bytes: &[u8]) -> Result<Option<Self>, String> {
        match arch_id {
            ArchId::QwenDense => {
                let cfg = Qwen35Config::from_json_bytes(config_bytes)?;
                let deltanet_layers: Vec<bool> = (0..cfg.num_hidden_layers)
                    .map(|l| cfg.layer_kind(l) == DenseLayerKind::DeltaNet)
                    .collect();
                Self::build(
                    cfg.ssm_num_k_heads,
                    cfg.ssm_num_v_heads,
                    cfg.ssm_state_size,
                    cfg.ssm_inner_size,
                    deltanet_layers,
                    false,
                )
            }
            ArchId::QwenMoE => {
                let cfg = Qwen4MoeConfig::from_json_bytes(config_bytes)?;
                let deltanet_layers: Vec<bool> = (0..cfg.num_hidden_layers)
                    .map(|l| cfg.is_recurrent(l))
                    .collect();
                Self::build(
                    cfg.ssm_num_k_heads,
                    cfg.ssm_num_v_heads,
                    cfg.ssm_state_size,
                    cfg.ssm_inner_size,
                    deltanet_layers,
                    true,
                )
            }
            _ => Ok(None),
        }
    }

    fn perm_for_tensor(&self, aegon_name: &str) -> Option<MatrixPerm<'_>> {
        let rest = aegon_name.strip_prefix("blk.")?;
        let (layer_str, suffix) = rest.split_once('.')?;
        if layer_str.is_empty() || !layer_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let layer: usize = layer_str.parse().ok()?;
        if !self.deltanet_layers.get(layer).copied().unwrap_or(false) {
            return None;
        }
        match suffix {
            "attn_qkv.weight" if !self.fused_qkv_gate => Some(MatrixPerm::Rows {
                prefix_rows: self.qk_rows,
                block_rows: self.v_head_dim,
                perm: &self.perm,
            }),
            "attn_gate.weight" if !self.fused_qkv_gate => Some(MatrixPerm::Rows {
                prefix_rows: 0,
                block_rows: self.v_head_dim,
                perm: &self.perm,
            }),
            "ssm_out.weight" => Some(MatrixPerm::Cols {
                block_cols: self.v_head_dim,
                perm: &self.perm,
            }),
            _ => None,
        }
    }
}

fn pack_fitq_matrix_from_record_permuted(
    ckpt: &FitqCheckpoint,
    rec_name: &str,
    expected_rows: usize,
    expected_cols: usize,
    mat_perm: Option<MatrixPerm<'_>>,
) -> Result<(Vec<u8>, FitqMatrixHeader), String> {
    let rec = ckpt
        .records
        .get(rec_name)
        .ok_or_else(|| format!("missing FITQ matrix tensor '{rec_name}'"))?;
    if rec.shape != vec![expected_rows, expected_cols] {
        return Err(format!(
            "FITQ '{rec_name}' shape {:?} != [{expected_rows}, {expected_cols}]",
            rec.shape
        ));
    }
    if expected_rows == 0
        || expected_cols == 0
        || !expected_rows.is_multiple_of(16)
        || !expected_cols.is_multiple_of(16)
    {
        return Err(format!(
            "invalid FITQ matrix dims rows={expected_rows} cols={expected_cols} (must be positive multiples of 16)"
        ));
    }
    let (code_id, rot_in, rot_out, unit, s_row_key, out_signs_key, sign_in, streams_raw) =
        match &rec.kind {
            FitqRecordKind::Packed {
                code,
                unit,
                rot_in,
                rot_out,
                sign_in,
                streams_key,
                s_row_key,
                out_signs_key,
            } => (
                code.id,
                *rot_in,
                *rot_out,
                *unit,
                s_row_key,
                out_signs_key,
                sign_in,
                ckpt.raw_part(streams_key)?,
            ),
            FitqRecordKind::Plain8 {
                rot_in,
                rot_out,
                sign_in,
                u8_key,
                s_row_key,
                out_signs_key,
            } => (
                FITQ_PLAIN8_CODE_ID,
                *rot_in,
                *rot_out,
                1.0f32,
                s_row_key,
                out_signs_key,
                sign_in,
                ckpt.raw_part(u8_key)?,
            ),
            _ => return Err(format!("FITQ matrix '{rec_name}' must be packed or plain8")),
        };
    let mut s_row = ckpt.read_part_f32(s_row_key)?;
    validate_linear_s_row(&s_row, expected_rows)?;
    let mut out_signs = if rot_out > 1 {
        let ok = out_signs_key
            .as_deref()
            .ok_or_else(|| format!("FITQ matrix '{rec_name}' missing out_signs"))?;
        let ow = ckpt.read_part_u32(ok)?;
        validate_signs_words(&ow, expected_rows, rot_out)?;
        Some(ow)
    } else {
        None
    };
    let mut in_signs = if rot_in > 1 {
        let sk = sign_in
            .as_deref()
            .ok_or_else(|| format!("FITQ matrix '{rec_name}' missing sign_in"))?;
        let (sn, sblk, sw) = ckpt.read_signs_words(sk)?;
        if sn != expected_cols || sblk != rot_in {
            return Err(format!(
                "FITQ matrix '{rec_name}' sign_in '{sk}' ({sn}, {sblk}) != ({expected_cols}, {rot_in})"
            ));
        }
        Some(sw)
    } else {
        None
    };

    let streams_bytes: Cow<'_, [u8]> = match mat_perm {
        None => Cow::Borrowed(streams_raw),
        Some(MatrixPerm::Rows {
            prefix_rows,
            block_rows,
            perm,
        }) => {
            validate_perm(perm)?;
            if !rot_out.is_power_of_two() || rot_out > FITQ_MAX_ROT_OUT {
                return Err(format!(
                    "FITQ matrix '{rec_name}': invalid rot_out={rot_out}"
                ));
            }
            if block_rows == 0 {
                return Err(format!(
                    "FITQ matrix '{rec_name}': row permutation block_rows must be > 0"
                ));
            }
            let span = perm
                .len()
                .checked_mul(block_rows)
                .and_then(|v| prefix_rows.checked_add(v));
            if span != Some(expected_rows) {
                return Err(format!(
                    "FITQ matrix '{rec_name}': row permutation span {span:?} != rows {expected_rows}"
                ));
            }
            if !prefix_rows.is_multiple_of(rot_out) || !block_rows.is_multiple_of(rot_out) {
                return Err(format!(
                    "FITQ matrix '{rec_name}': row permutation prefix={prefix_rows} block={block_rows} not aligned to rot_out={rot_out}"
                ));
            }
            if code_id != FITQ_PLAIN8_CODE_ID
                && (!prefix_rows.is_multiple_of(16) || !block_rows.is_multiple_of(16))
            {
                return Err(format!(
                    "FITQ matrix '{rec_name}': packed row permutation prefix={prefix_rows} block={block_rows} not aligned to 16"
                ));
            }

            let permuted_streams = if code_id == FITQ_PLAIN8_CODE_ID {
                let need_b = expected_rows
                    .checked_mul(expected_cols)
                    .ok_or_else(|| format!("FITQ matrix '{rec_name}': plain8 size overflow"))?;
                if streams_raw.len() != need_b {
                    return Err(format!(
                        "FITQ matrix '{rec_name}': plain8 len {} != {need_b}",
                        streams_raw.len()
                    ));
                }
                let mut new_bytes = streams_raw.to_vec();
                let chunk_b = block_rows * expected_cols;
                for (dst_h, &src_h) in perm.iter().enumerate() {
                    let s0 = (prefix_rows + src_h * block_rows) * expected_cols;
                    let d0 = (prefix_rows + dst_h * block_rows) * expected_cols;
                    new_bytes[d0..d0 + chunk_b].copy_from_slice(&streams_raw[s0..s0 + chunk_b]);
                }
                new_bytes
            } else {
                let spec = fitq_code_by_id(code_id)?;
                let w_words = spec.words_per_tile;
                let need_w = fitq_matrix_payload_words(code_id, expected_rows, expected_cols)?;
                let raw_words = read_u32_le_vec(streams_raw)?;
                if raw_words.len() != need_w {
                    return Err(format!(
                        "FITQ matrix '{rec_name}': stream word len {} != expected {need_w}",
                        raw_words.len()
                    ));
                }
                let nt_n = expected_rows / 16;
                let nt_k = expected_cols / 16;
                let pt = prefix_rows / 16;
                let bt = block_rows / 16;
                let mut new_raw = raw_words.clone();
                for kt in 0..nt_k {
                    for (dst_h, &src_h) in perm.iter().enumerate() {
                        for dt in 0..bt {
                            let st = pt + src_h * bt + dt;
                            let d_t = pt + dst_h * bt + dt;
                            let s_off = (kt * nt_n + st) * w_words;
                            let d_off = (kt * nt_n + d_t) * w_words;
                            new_raw[d_off..d_off + w_words]
                                .copy_from_slice(&raw_words[s_off..s_off + w_words]);
                        }
                    }
                }
                let mut out_bytes = Vec::with_capacity(new_raw.len() * 4);
                for w in &new_raw {
                    out_bytes.extend_from_slice(&w.to_le_bytes());
                }
                out_bytes
            };

            let mut new_s_row = s_row.clone();
            for (dst_h, &src_h) in perm.iter().enumerate() {
                let s0 = prefix_rows + src_h * block_rows;
                let d0 = prefix_rows + dst_h * block_rows;
                new_s_row[d0..d0 + block_rows].copy_from_slice(&s_row[s0..s0 + block_rows]);
            }
            s_row = new_s_row;

            if let Some(os) = out_signs {
                out_signs = Some(permute_sign_bits(
                    &os,
                    expected_rows,
                    prefix_rows,
                    block_rows,
                    perm,
                )?);
            }

            Cow::Owned(permuted_streams)
        }
        Some(MatrixPerm::Cols { block_cols, perm }) => {
            validate_perm(perm)?;
            if !rot_in.is_power_of_two() || rot_in > FITQ_MAX_ROT_IN {
                return Err(format!(
                    "FITQ matrix '{rec_name}': invalid rot_in={rot_in}"
                ));
            }
            if block_cols == 0 {
                return Err(format!(
                    "FITQ matrix '{rec_name}': col permutation block_cols must be > 0"
                ));
            }
            let span = perm.len().checked_mul(block_cols);
            if span != Some(expected_cols) {
                return Err(format!(
                    "FITQ matrix '{rec_name}': col permutation span {span:?} != cols {expected_cols}"
                ));
            }
            if !block_cols.is_multiple_of(rot_in) {
                return Err(format!(
                    "FITQ matrix '{rec_name}': col permutation block={block_cols} not aligned to rot_in={rot_in}"
                ));
            }
            if code_id != FITQ_PLAIN8_CODE_ID && !block_cols.is_multiple_of(16) {
                return Err(format!(
                    "FITQ matrix '{rec_name}': packed col permutation block={block_cols} not aligned to 16"
                ));
            }

            let permuted_streams = if code_id == FITQ_PLAIN8_CODE_ID {
                let need_b = expected_rows
                    .checked_mul(expected_cols)
                    .ok_or_else(|| format!("FITQ matrix '{rec_name}': plain8 size overflow"))?;
                if streams_raw.len() != need_b {
                    return Err(format!(
                        "FITQ matrix '{rec_name}': plain8 len {} != {need_b}",
                        streams_raw.len()
                    ));
                }
                let mut new_bytes = streams_raw.to_vec();
                for r in 0..expected_rows {
                    let row_off = r * expected_cols;
                    for (dst_h, &src_h) in perm.iter().enumerate() {
                        let s0 = row_off + src_h * block_cols;
                        let d0 = row_off + dst_h * block_cols;
                        new_bytes[d0..d0 + block_cols]
                            .copy_from_slice(&streams_raw[s0..s0 + block_cols]);
                    }
                }
                new_bytes
            } else {
                let spec = fitq_code_by_id(code_id)?;
                let w_words = spec.words_per_tile;
                let need_w = fitq_matrix_payload_words(code_id, expected_rows, expected_cols)?;
                let raw_words = read_u32_le_vec(streams_raw)?;
                if raw_words.len() != need_w {
                    return Err(format!(
                        "FITQ matrix '{rec_name}': stream word len {} != expected {need_w}",
                        raw_words.len()
                    ));
                }
                let nt_n = expected_rows / 16;
                let bt = block_cols / 16;
                let col_tile_words = nt_n * w_words;
                let mut new_raw = raw_words.clone();
                for (dst_h, &src_h) in perm.iter().enumerate() {
                    for dt in 0..bt {
                        let skt = src_h * bt + dt;
                        let dkt = dst_h * bt + dt;
                        let s_off = skt * col_tile_words;
                        let d_off = dkt * col_tile_words;
                        new_raw[d_off..d_off + col_tile_words]
                            .copy_from_slice(&raw_words[s_off..s_off + col_tile_words]);
                    }
                }
                let mut out_bytes = Vec::with_capacity(new_raw.len() * 4);
                for w in &new_raw {
                    out_bytes.extend_from_slice(&w.to_le_bytes());
                }
                out_bytes
            };

            if let Some(is) = in_signs {
                in_signs = Some(permute_sign_bits(&is, expected_cols, 0, block_cols, perm)?);
            }

            Cow::Owned(permuted_streams)
        }
    };

    let input = FitqMatrixPackInput {
        code_id,
        rot_in,
        rot_out,
        unit,
        streams_or_u8: streams_bytes.as_ref(),
        s_row: &s_row,
        out_signs_words: out_signs.as_deref(),
        in_signs_words: in_signs.as_deref(),
    };
    pack_fitq_matrix_record(expected_rows, expected_cols, &input)
}

pub fn pack_fitq_matrix_from_record(
    ckpt: &FitqCheckpoint,
    rec_name: &str,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<(Vec<u8>, FitqMatrixHeader), String> {
    pack_fitq_matrix_from_record_permuted(ckpt, rec_name, expected_rows, expected_cols, None)
}

#[derive(Debug, Clone, Default)]
pub struct DenseFitqPackReport {
    pub fitq_tensors: usize,
    pub kept_tensors: usize,
    pub fitq_bytes: u64,
    pub kept_bytes: u64,
    pub code_counts: BTreeMap<String, usize>,
    pub unmatched_records: Vec<String>,
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = &self.path {
            let _ = fs::remove_file(p);
        }
    }
}

fn unique_sibling_temp_path(target: &Path, tag: &str) -> PathBuf {
    static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let fname = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output.aegon");
    let tmp_name = format!(".{fname}.{tag}-{}-{nanos}-{seq}.tmp", std::process::id());
    target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join(tmp_name)
}

fn resolved_abs_path(path: &Path) -> Result<PathBuf, String> {
    if path.exists() {
        return fs::canonicalize(path)
            .map_err(|e| format!("canonicalize {}: {e}", path.display()));
    }
    let file_name = path
        .file_name()
        .ok_or_else(|| format!("output path {} has no file name", path.display()))?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let canon_parent = fs::canonicalize(parent)
        .map_err(|e| format!("canonicalize parent {}: {e}", parent.display()))?;
    Ok(canon_parent.join(file_name))
}

fn dense_fitq_candidate_names(aegon_name: &str, layers_pfx: &str) -> Option<Vec<String>> {
    let norm_pfx = if layers_pfx.is_empty() || layers_pfx.ends_with('.') {
        layers_pfx.to_string()
    } else {
        format!("{layers_pfx}.")
    };
    if aegon_name == "loop.state_proj.weight" {
        let mut out = Vec::new();
        if let Some(lm_pfx) = norm_pfx.strip_suffix(".layers.")
            && !lm_pfx.is_empty()
        {
            out.push(format!("{lm_pfx}.state_update.proj.weight"));
        }
        for cand in [
            "model.state_update.proj.weight",
            "model.language_model.state_update.proj.weight",
            aegon_name,
        ] {
            let s = cand.to_string();
            if !out.contains(&s) {
                out.push(s);
            }
        }
        return Some(out);
    }
    let (layer, hf_suffixes): (usize, &[&str]) = if let Some(rest) = aegon_name.strip_prefix("blk.") {
        let (layer_str, suffix) = rest.split_once('.')?;
        if layer_str.is_empty() || !layer_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let layer: usize = layer_str.parse().ok()?;
        let hf_suffixes: &[&str] = match suffix {
            "attn_q.weight" => &["self_attn.q_proj.weight", "mixer.q_proj.weight"],
            "attn_k.weight" => &["self_attn.k_proj.weight", "mixer.k_proj.weight"],
            "attn_v.weight" => &["self_attn.v_proj.weight", "mixer.v_proj.weight"],
            "attn_output.weight" => &["self_attn.o_proj.weight", "mixer.o_proj.weight"],
            "ffn_gate.weight" => &["mlp.gate_proj.weight"],
            "ffn_up.weight" => &["mlp.up_proj.weight", "mixer.up_proj.weight"],
            "ffn_down.weight" => &["mlp.down_proj.weight", "mixer.down_proj.weight"],
            "gdp_out.weight" => &["mixer.out_proj.weight"],
            "gdp_in.weight" => &["mixer.gdp_in.weight", "mixer.in_proj.weight"],
            "loop_down.weight" => &["loop_conditioning.down_proj.weight"],
            "loop_up.weight" => &["loop_conditioning.up_proj.weight"],
            "attn_qkv.weight" => &["linear_attn.in_proj_qkv.weight", "self_attn.qkv_proj.weight"],
            "attn_gate.weight" => &["linear_attn.in_proj_z.weight"],
            "ssm_out.weight" => &["linear_attn.out_proj.weight"],
            "shortconv.in_proj.weight" => &["conv.in_proj.weight", "shortconv.in_proj.weight"],
            "shortconv.out_proj.weight" => &["conv.out_proj.weight", "shortconv.out_proj.weight"],
            _ => return None,
        };
        (layer, hf_suffixes)
    } else {
        let rest = aegon_name.strip_prefix('l')?;
        let (layer_str, suffix) = rest.split_once('.')?;
        if layer_str.is_empty() || !layer_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let layer: usize = layer_str.parse().ok()?;
        let hf_suffixes: &[&str] = match suffix {
            "q" => &["self_attn.q_proj.weight"],
            "k" => &["self_attn.k_proj.weight"],
            "v" => &["self_attn.v_proj.weight"],
            "o" => &["self_attn.o_proj.weight"],
            "gate" => &["mlp.gate_proj.weight"],
            "up" => &["mlp.up_proj.weight"],
            "down" => &["mlp.down_proj.weight"],
            _ => return None,
        };
        (layer, hf_suffixes)
    };
    let prefixes = [
        norm_pfx.as_str(),
        "model.layers.",
        "model.language_model.layers.",
    ];
    let mut out = Vec::new();
    for pfx in prefixes {
        if pfx.is_empty() {
            continue;
        }
        for hf_s in hf_suffixes {
            let cand = format!("{pfx}{layer}.{hf_s}");
            if !out.contains(&cand) {
                out.push(cand);
            }
        }
    }
    let direct = aegon_name.to_string();
    if !out.contains(&direct) {
        out.push(direct);
    }
    Some(out)
}

pub fn pack_dense_fitq_from_base(
    base_path: &Path,
    fitq_dir: &Path,
    out_path: &Path,
    allow_partial: bool,
    allow_trim: bool,
    verify_digests: bool,
) -> Result<DenseFitqPackReport, String> {
    let base_abs = resolved_abs_path(base_path)?;
    let out_abs = resolved_abs_path(out_path)?;
    if base_abs == out_abs {
        return Err(format!(
            "output path {} must not alias base path {}",
            out_path.display(),
            base_path.display()
        ));
    }
    let base = AegonFile::open(base_path)?;
    let vperm_plan = DeltaNetVPermPlan::from_base(base.header.arch_id, base.config_bytes())?;
    let ckpt = FitqCheckpoint::open_with_options(fitq_dir, allow_partial, allow_trim, verify_digests)?;
    let tmp_path = unique_sibling_temp_path(out_path, "dense-fitq");
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());
    let mut writer = AegonWriter::create(
        &tmp_path,
        base.header.arch_id,
        base.config_bytes(),
        base.tokenizer_bytes(),
    )?;
    let mut report = DenseFitqPackReport::default();
    let mut matched_records = BTreeSet::new();

    for t in &base.tensors {
        let ndim = t.ndim as usize;
        let shape = &t.shape[..ndim];
        let matched = if ndim == 2 {
            dense_fitq_candidate_names(&t.name, &ckpt.names.layers)
                .and_then(|cands| cands.into_iter().find(|c| ckpt.records().contains_key(c)))
        } else {
            None
        };
        if let Some(rec_name) = matched {
            let rows = shape[0] as usize;
            let cols = shape[1] as usize;
            let mat_perm = vperm_plan.as_ref().and_then(|p| p.perm_for_tensor(&t.name));
            let (blob, hdr) =
                pack_fitq_matrix_from_record_permuted(&ckpt, &rec_name, rows, cols, mat_perm)?;
            let cname = fitq_code_name(hdr.code_id as u8)?.to_string();
            writer.add_tensor_with_flags(&t.name, DType::Fitq, &[rows as u64, cols as u64], 0, &blob)?;
            matched_records.insert(rec_name);
            report.fitq_tensors += 1;
            report.fitq_bytes += blob.len() as u64;
            *report.code_counts.entry(cname).or_insert(0) += 1;
        } else {
            let (_, data) = base.tensor(&t.name)?;
            writer.add_tensor_with_flags(&t.name, t.dtype, shape, t.flags, data)?;
            report.kept_tensors += 1;
            report.kept_bytes += data.len() as u64;
        }
    }

    if report.fitq_tensors == 0 {
        return Err(format!(
            "no dense FITQ linear weights in {} matched {}",
            fitq_dir.display(),
            base_path.display()
        ));
    }
    report.unmatched_records = ckpt
        .records()
        .keys()
        .filter(|name| !matched_records.contains(*name))
        .cloned()
        .collect();
    writer.finish()?;
    fs::rename(&tmp_path, out_path).map_err(|e| {
        format!(
            "rename {} -> {}: {e}",
            tmp_path.display(),
            out_path.display()
        )
    })?;
    tmp_guard.disarm();
    Ok(report)
}

pub fn pack_dense_fitq_from_hf(
    hf_dir: &Path,
    fitq_dir: &Path,
    out_path: &Path,
    allow_partial: bool,
    allow_trim: bool,
    verify_digests: bool,
) -> Result<DenseFitqPackReport, String> {
    let tmp_base = unique_sibling_temp_path(out_path, "dense-fitq-base");
    let _tmp_base_guard = TempFileGuard::new(tmp_base.clone());
    let opts = crate::pack::PackOptions::new(crate::pack::PackProfile::Q4);
    crate::pack::pack_file(hf_dir, &tmp_base, &opts, &mut |_| true)
        .map_err(|e| format!("pack HF base {}: {e}", hf_dir.display()))?;
    pack_dense_fitq_from_base(
        &tmp_base,
        fitq_dir,
        out_path,
        allow_partial,
        allow_trim,
        verify_digests,
    )
}

#[cfg(test)]
mod tests;
