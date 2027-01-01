//! Bit-exact lossless row-granular codecs for `SUPLE002` compressed `.ple` sidecar shards.
//!
//! Pure-Rust encoders, decoders, and fail-closed LUT validators matching the 8 production
//! GPU decode kernels (`ple_decode_{bf16,fp8}_{tans,pairhuff}_*`):
//! - BF16 tANS (`NL in {4, 8}`, `L = 1024`, top-31 + escape, 4 KiB LUT)
//! - BF16 ExpPairHuff (`NL in {4, 32}`, `L <= 11`, top-15x15 + escape, 8 KiB LUT)
//! - FP8 E4M3 tANS (`NL = 4`, `L = 1024`, all 16 exponents, 0 escapes, 4 KiB LUT)
//! - FP8 E4M3 PairHuff (`NL in {1, 4, 32}`, `L <= 11`, all 256 pairs, 0 escapes, 4 KiB `u16` LUT)

use crate::error::IngotError;

pub const PLE_TANS_LOG_L: u32 = 10;
pub const PLE_TANS_L: usize = 1024;
pub const PLE_TANS_MASK: u32 = 1023;
const BF16_TANS_TOP_EXPS: usize = 31;
const BF16_TANS_ESC_SYM: usize = 31;
const BF16_TANS_NUM_SYMS: usize = 32;

pub const PLE_PAIRHUFF_MAX_LEN: u32 = 11;
pub const PLE_PAIRHUFF_LUT_SIZE: usize = 2048;
pub const PLE_PAIRHUFF_LUT_MASK: u32 = 2047;
const BF16_PH_TOP_EXPS: usize = 15;
const BF16_PH_ESC_SYM: usize = 225;
const BF16_PH_NUM_SYMS: usize = 226;

const FP8_NUM_EXPS: usize = 16;
const FP8_PH_NUM_SYMS: usize = 256;

/// Trailing zero-byte guard appended after compressed payloads for zero-overread GPU/CPU decoding.
pub const SUPLE002_GUARD_BYTES: usize = 64;

/// Supported `SUPLE002` block codec identifiers (explicit wire values in header bytes `12..16`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Suple002Codec {
    Raw = 0,
    Bf16Tans4L = 1,
    Bf16Tans8L = 2,
    Bf16PairHuff4L = 3,
    Bf16PairHuff32L = 4,
    Fp8Tans4L = 5,
    Fp8PairHuff1L = 6,
    Fp8PairHuff4L = 7,
    Fp8PairHuff32L = 8,
}

impl Suple002Codec {
    pub const ALL: [Self; 9] = [
        Self::Raw,
        Self::Bf16Tans4L,
        Self::Bf16Tans8L,
        Self::Bf16PairHuff4L,
        Self::Bf16PairHuff32L,
        Self::Fp8Tans4L,
        Self::Fp8PairHuff1L,
        Self::Fp8PairHuff4L,
        Self::Fp8PairHuff32L,
    ];

    pub const ALL_COMPRESSED: [Self; 8] = [
        Self::Bf16Tans4L,
        Self::Bf16Tans8L,
        Self::Bf16PairHuff4L,
        Self::Bf16PairHuff32L,
        Self::Fp8Tans4L,
        Self::Fp8PairHuff1L,
        Self::Fp8PairHuff4L,
        Self::Fp8PairHuff32L,
    ];

    pub fn from_u32(raw: u32) -> Result<Self, IngotError> {
        match raw {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Bf16Tans4L),
            2 => Ok(Self::Bf16Tans8L),
            3 => Ok(Self::Bf16PairHuff4L),
            4 => Ok(Self::Bf16PairHuff32L),
            5 => Ok(Self::Fp8Tans4L),
            6 => Ok(Self::Fp8PairHuff1L),
            7 => Ok(Self::Fp8PairHuff4L),
            8 => Ok(Self::Fp8PairHuff32L),
            _ => Err(IngotError::ContractValidation(format!(
                "unknown SUPLE002 codec_id {raw}"
            ))),
        }
    }

    pub fn from_name(name: &str) -> Result<Self, IngotError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "raw" => Ok(Self::Raw),
            "bf16_tans_4l" => Ok(Self::Bf16Tans4L),
            "bf16_tans_8l" => Ok(Self::Bf16Tans8L),
            "bf16_pairhuff_4l" => Ok(Self::Bf16PairHuff4L),
            "bf16_pairhuff_32l" => Ok(Self::Bf16PairHuff32L),
            "fp8_tans_4l" => Ok(Self::Fp8Tans4L),
            "fp8_pairhuff_1l" => Ok(Self::Fp8PairHuff1L),
            "fp8_pairhuff_4l" => Ok(Self::Fp8PairHuff4L),
            "fp8_pairhuff_32l" => Ok(Self::Fp8PairHuff32L),
            _ => Err(IngotError::ContractValidation(format!(
                "unknown SUPLE002 codec name `{name}`"
            ))),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Bf16Tans4L => "bf16_tans_4l",
            Self::Bf16Tans8L => "bf16_tans_8l",
            Self::Bf16PairHuff4L => "bf16_pairhuff_4l",
            Self::Bf16PairHuff32L => "bf16_pairhuff_32l",
            Self::Fp8Tans4L => "fp8_tans_4l",
            Self::Fp8PairHuff1L => "fp8_pairhuff_1l",
            Self::Fp8PairHuff4L => "fp8_pairhuff_4l",
            Self::Fp8PairHuff32L => "fp8_pairhuff_32l",
        }
    }

    #[inline]
    pub const fn is_compressed(self) -> bool {
        !matches!(self, Self::Raw)
    }

    /// Number of parallel entropy lanes per block (`0` for `Raw`).
    #[inline]
    pub const fn num_lanes(self) -> u32 {
        match self {
            Self::Raw => 0,
            Self::Bf16Tans4L | Self::Bf16PairHuff4L | Self::Fp8Tans4L | Self::Fp8PairHuff4L => 4,
            Self::Bf16Tans8L => 8,
            Self::Fp8PairHuff1L => 1,
            Self::Bf16PairHuff32L | Self::Fp8PairHuff32L => 32,
        }
    }

    /// Fixed element width in bytes (`Some(2)` for BF16, `Some(1)` for FP8, `None` for `Raw`).
    #[inline]
    pub const fn elem_bytes(self) -> Option<u32> {
        match self {
            Self::Raw => None,
            Self::Bf16Tans4L | Self::Bf16Tans8L | Self::Bf16PairHuff4L | Self::Bf16PairHuff32L => {
                Some(2)
            }
            Self::Fp8Tans4L | Self::Fp8PairHuff1L | Self::Fp8PairHuff4L | Self::Fp8PairHuff32L => {
                Some(1)
            }
        }
    }

    /// Required byte length of the per-table shared decode LUT.
    #[inline]
    pub const fn lut_bytes(self) -> u64 {
        match self {
            Self::Raw => 0,
            Self::Bf16Tans4L | Self::Bf16Tans8L | Self::Fp8Tans4L => (PLE_TANS_L * 4) as u64,
            Self::Bf16PairHuff4L | Self::Bf16PairHuff32L => (PLE_PAIRHUFF_LUT_SIZE * 4) as u64,
            Self::Fp8PairHuff1L | Self::Fp8PairHuff4L | Self::Fp8PairHuff32L => {
                (PLE_PAIRHUFF_LUT_SIZE * 2) as u64
            }
        }
    }

    /// Required byte alignment of each compressed block within the payload slab.
    #[inline]
    pub const fn block_align(self) -> u32 {
        match self {
            Self::Bf16Tans4L | Self::Bf16Tans8L | Self::Bf16PairHuff4L | Self::Bf16PairHuff32L => {
                4
            }
            Self::Raw
            | Self::Fp8Tans4L
            | Self::Fp8PairHuff1L
            | Self::Fp8PairHuff4L
            | Self::Fp8PairHuff32L => 1,
        }
    }

    /// Registered Metal 4 GPU decode kernel entry point name, if compressed.
    #[inline]
    pub const fn gpu_kernel_name(self) -> Option<&'static str> {
        match self {
            Self::Raw => None,
            Self::Bf16Tans4L => Some("ple_decode_bf16_tans_4l"),
            Self::Bf16Tans8L => Some("ple_decode_bf16_tans_8l"),
            Self::Bf16PairHuff4L => Some("ple_decode_bf16_pairhuff_4l"),
            Self::Bf16PairHuff32L => Some("ple_decode_bf16_pairhuff_32l"),
            Self::Fp8Tans4L => Some("ple_decode_fp8_tans_4l"),
            Self::Fp8PairHuff1L => Some("ple_decode_fp8_pairhuff_1l"),
            Self::Fp8PairHuff4L => Some("ple_decode_fp8_pairhuff_4l"),
            Self::Fp8PairHuff32L => Some("ple_decode_fp8_pairhuff_32l"),
        }
    }

    /// Minimum valid byte length for a single compressed block of `block_elems` elements.
    #[inline]
    pub const fn min_block_bytes(self, block_elems: u32, block_uncompressed_bytes: u64) -> u64 {
        let nl = self.num_lanes() as u64;
        let hdr_bytes = (nl * 10 + 7) >> 3;
        match self {
            Self::Raw => block_uncompressed_bytes,
            Self::Bf16Tans4L | Self::Bf16Tans8L => align_up_u64(block_elems as u64, 4) + hdr_bytes + nl,
            Self::Bf16PairHuff4L | Self::Bf16PairHuff32L => align_up_u64(block_elems as u64, 4) + 1,
            Self::Fp8Tans4L => (block_elems as u64).div_ceil(2) + hdr_bytes + nl,
            Self::Fp8PairHuff1L | Self::Fp8PairHuff4L | Self::Fp8PairHuff32L => {
                (block_elems as u64).div_ceil(2) + 1
            }
        }
    }
}

/// Decoded and validated per-table LUT in native word form for fast CPU decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Suple002Lut {
    None,
    TansU32(Vec<u32>),
    Bf16PairHuffU32(Vec<u32>),
    Fp8PairHuffU16(Vec<u16>),
}

impl Suple002Lut {
    /// Parse and fail-closed validate raw little-endian LUT bytes for `codec`.
    pub fn from_bytes(codec: Suple002Codec, raw: &[u8]) -> Result<Self, IngotError> {
        let expected = codec.lut_bytes() as usize;
        if raw.len() != expected {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 {} LUT byte length {} != expected {expected}",
                codec.as_str(),
                raw.len()
            )));
        }
        match codec {
            Suple002Codec::Raw => Ok(Self::None),
            Suple002Codec::Bf16Tans4L | Suple002Codec::Bf16Tans8L | Suple002Codec::Fp8Tans4L => {
                let mut lut = Vec::with_capacity(PLE_TANS_L);
                for (slot, chunk) in raw.chunks_exact(4).enumerate() {
                    let e = u32::from_le_bytes(chunk.try_into().unwrap());
                    let nb = (e >> 10) & 0x3F;
                    if nb > PLE_TANS_LOG_L {
                        return Err(IngotError::ContractValidation(format!(
                            "SUPLE002 tANS LUT slot {slot} invalid nb={nb} (> {PLE_TANS_LOG_L})"
                        )));
                    }
                    let base = e & PLE_TANS_MASK;
                    let max_bits = if nb == 0 { 0 } else { (1u32 << nb) - 1 };
                    if (base + max_bits) as usize >= PLE_TANS_L {
                        return Err(IngotError::ContractValidation(format!(
                            "SUPLE002 tANS LUT slot {slot} state transition out of bounds (base={base}, nb={nb})"
                        )));
                    }
                    if matches!(codec, Suple002Codec::Fp8Tans4L) && (e & 0x8000_0000) != 0 {
                        return Err(IngotError::ContractValidation(format!(
                            "SUPLE002 FP8 tANS LUT slot {slot} has forbidden escape bit set"
                        )));
                    }
                    lut.push(e);
                }
                Ok(Self::TansU32(lut))
            }
            Suple002Codec::Bf16PairHuff4L | Suple002Codec::Bf16PairHuff32L => {
                let mut lut = Vec::with_capacity(PLE_PAIRHUFF_LUT_SIZE);
                for (idx, chunk) in raw.chunks_exact(4).enumerate() {
                    let e = u32::from_le_bytes(chunk.try_into().unwrap());
                    let clen = e & 0xF;
                    if clen == 0 || clen > PLE_PAIRHUFF_MAX_LEN {
                        return Err(IngotError::ContractValidation(format!(
                            "SUPLE002 BF16 PairHuff LUT[{idx}] invalid clen={clen} (expected 1..={PLE_PAIRHUFF_MAX_LEN})"
                        )));
                    }
                    lut.push(e);
                }
                Ok(Self::Bf16PairHuffU32(lut))
            }
            Suple002Codec::Fp8PairHuff1L
            | Suple002Codec::Fp8PairHuff4L
            | Suple002Codec::Fp8PairHuff32L => {
                let mut lut = Vec::with_capacity(PLE_PAIRHUFF_LUT_SIZE);
                for (idx, chunk) in raw.chunks_exact(2).enumerate() {
                    let e = u16::from_le_bytes(chunk.try_into().unwrap());
                    let clen = u32::from((e >> 7) & 0xF);
                    if clen == 0 || clen > PLE_PAIRHUFF_MAX_LEN {
                        return Err(IngotError::ContractValidation(format!(
                            "SUPLE002 FP8 PairHuff LUT[{idx}] invalid clen={clen} (expected 1..={PLE_PAIRHUFF_MAX_LEN})"
                        )));
                    }
                    lut.push(e);
                }
                Ok(Self::Fp8PairHuffU16(lut))
            }
        }
    }

    pub fn to_le_bytes(&self) -> Vec<u8> {
        match self {
            Self::None => Vec::new(),
            Self::TansU32(v) | Self::Bf16PairHuffU32(v) => {
                let mut out = Vec::with_capacity(v.len() * 4);
                for &w in v {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                out
            }
            Self::Fp8PairHuffU16(v) => {
                let mut out = Vec::with_capacity(v.len() * 2);
                for &w in v {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                out
            }
        }
    }
}

/// Output of encoding a full table of logical blocks with a [`Suple002Codec`].
#[derive(Debug, Clone)]
pub struct EncodedSuple002Blocks {
    pub codec: Suple002Codec,
    pub num_blocks: u64,
    pub block_elems: u32,
    pub lut_bytes: Vec<u8>,
    pub block_offsets: Vec<u64>,
    pub payload: Vec<u8>,
    pub max_block_bytes: u32,
}

#[inline]
const fn align_up_u64(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn align_up_u32_to_usize(v: u32, align: u64) -> Result<usize, IngotError> {
    let aligned = align_up_u64(u64::from(v), align);
    usize::try_from(aligned)
        .map_err(|_| IngotError::ContractValidation("SUPLE002 aligned size overflow".to_string()))
}

#[inline]
fn floor_log2_u32(x: u32) -> u32 {
    debug_assert!(x > 0);
    31 - x.leading_zeros()
}

#[inline]
fn bit_reverse_u16(code: u16, nbits: u8) -> u16 {
    let mut r = 0u16;
    for i in 0..nbits {
        r = (r << 1) | ((code >> i) & 1);
    }
    r
}

#[inline]
fn lane_elem_count_blk4(k: u32, nl: u32, lane: u32) -> u32 {
    let blk_span = nl * 4;
    let full_blks = k / blk_span;
    let rem = k % blk_span;
    let base = lane * 4;
    let tail = if rem > base { (rem - base).min(4) } else { 0 };
    full_blks * 4 + tail
}

#[inline]
fn lane_pair_count_blk4(k: u32, nl: u32, lane: u32) -> u32 {
    let blk_span = nl * 4;
    let full_blks = k / blk_span;
    let rem = k % blk_span;
    let base = lane * 4;
    let tail_elems = if rem > base { (rem - base).min(4) } else { 0 };
    let tail_pairs = (tail_elems + 1) >> 1;
    full_blks * 2 + tail_pairs
}

#[inline]
fn pack_10bit_states(states: &[u16], nl: usize, dst: &mut [u8]) {
    let hdr_bytes = (nl * 10 + 7) >> 3;
    dst[..hdr_bytes].fill(0);
    for (s, &st) in states.iter().take(nl).enumerate() {
        let bit_off = s * 10;
        let byte_off = bit_off >> 3;
        let sh = bit_off & 7;
        let val = u32::from(st & 1023) << sh;
        dst[byte_off] |= (val & 0xFF) as u8;
        dst[byte_off + 1] |= ((val >> 8) & 0xFF) as u8;
        if sh > 6 {
            dst[byte_off + 2] |= ((val >> 16) & 0xFF) as u8;
        }
    }
}

#[inline]
fn unpack_10bit_state(hdr: &[u8], s: usize) -> Result<usize, IngotError> {
    let bit_off = s * 10;
    let byte_off = bit_off >> 3;
    let sh = bit_off & 7;
    let need = if sh > 6 { byte_off + 3 } else { byte_off + 2 };
    if need > hdr.len() {
        return Err(IngotError::ContractValidation(
            "SUPLE002 tANS state header truncated".to_string(),
        ));
    }
    let mut v = u32::from(hdr[byte_off]) | (u32::from(hdr[byte_off + 1]) << 8);
    if sh > 6 {
        v |= u32::from(hdr[byte_off + 2]) << 16;
    }
    Ok(((v >> sh) & PLE_TANS_MASK) as usize)
}

#[inline]
fn read_stream_byte(stream: &[u8], cursor: &mut usize) -> Result<u8, IngotError> {
    let idx = *cursor;
    *cursor += 1;
    if idx < stream.len() {
        Ok(stream[idx])
    } else if idx < stream.len() + SUPLE002_GUARD_BYTES {
        Ok(0)
    } else {
        Err(IngotError::ContractValidation(
            "SUPLE002 compressed block stream truncated".to_string(),
        ))
    }
}

/// LSB-first byte `BitWriter` matching `ple_lossless_encode.h`.
#[derive(Default)]
struct BitWriter8 {
    buf: u64,
    cnt: u32,
    bytes: Vec<u8>,
}

impl BitWriter8 {
    fn reset(&mut self) {
        self.buf = 0;
        self.cnt = 0;
        self.bytes.clear();
    }

    fn put(&mut self, val: u32, nbits: u32) {
        if nbits == 0 {
            return;
        }
        let mask = (1u64 << nbits) - 1;
        self.buf |= (u64::from(val) & mask) << self.cnt;
        self.cnt += nbits;
        while self.cnt >= 8 {
            self.bytes.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.cnt -= 8;
        }
    }

    fn finish(&mut self) {
        if self.cnt > 0 {
            self.bytes.push((self.buf & 0xFF) as u8);
            self.buf = 0;
            self.cnt = 0;
        }
    }
}

/// Exact Larmore-Hirschberg Package-Merge length-limited canonical Huffman (`max_len = 11`).
#[derive(Debug, Clone)]
struct CanonicalCode {
    len: Vec<u8>,
    rev_code: Vec<u16>,
}

fn build_length_limited_huffman(raw_freqs: &[u64], max_len: u32) -> CanonicalCode {
    let num_syms = raw_freqs.len();
    #[derive(Clone)]
    struct Item {
        weight: u64,
        syms: Vec<u16>,
    }

    let mut base: Vec<Item> = (0..num_syms)
        .map(|i| Item {
            weight: raw_freqs[i].max(1),
            syms: vec![i as u16],
        })
        .collect();
    base.sort_by(|a, b| {
        a.weight
            .cmp(&b.weight)
            .then_with(|| a.syms[0].cmp(&b.syms[0]))
    });

    let mut cur = base.clone();
    for _lvl in 1..max_len {
        let mut pkgs = Vec::with_capacity(cur.len() / 2);
        let mut i = 0;
        while i + 1 < cur.len() {
            let mut syms = Vec::with_capacity(cur[i].syms.len() + cur[i + 1].syms.len());
            syms.extend_from_slice(&cur[i].syms);
            syms.extend_from_slice(&cur[i + 1].syms);
            pkgs.push(Item {
                weight: cur[i].weight + cur[i + 1].weight,
                syms,
            });
            i += 2;
        }
        let mut next = Vec::with_capacity(base.len() + pkgs.len());
        let (mut ib, mut ip) = (0usize, 0usize);
        while ib < base.len() && ip < pkgs.len() {
            if base[ib].weight <= pkgs[ip].weight {
                next.push(base[ib].clone());
                ib += 1;
            } else {
                next.push(pkgs[ip].clone());
                ip += 1;
            }
        }
        while ib < base.len() {
            next.push(base[ib].clone());
            ib += 1;
        }
        while ip < pkgs.len() {
            next.push(pkgs[ip].clone());
            ip += 1;
        }
        cur = next;
    }

    let mut len = vec![0u8; num_syms];
    let take = 2 * num_syms - 2;
    for item in cur.iter().take(take) {
        for &s in &item.syms {
            len[s as usize] += 1;
        }
    }

    let mut order: Vec<u16> = (0..num_syms as u16).collect();
    order.sort_by(|&a, &b| len[a as usize].cmp(&len[b as usize]).then_with(|| a.cmp(&b)));

    let mut rev_code = vec![0u16; num_syms];
    let mut code = 0u32;
    let mut prev_len = 0u8;
    for s in order {
        let l = len[s as usize];
        if prev_len > 0 {
            code <<= l - prev_len;
        }
        rev_code[s as usize] = bit_reverse_u16(code as u16, l);
        code += 1;
        prev_len = l;
    }
    CanonicalCode { len, rev_code }
}

/// Generic `L = 1024` tANS model matching `grain::ple_lossless::detail::TansModel`.
#[derive(Debug, Clone)]
struct TansModel {
    freq: Vec<u32>,
    sub_start: Vec<u32>,
    k_hi: Vec<u32>,
    threshold: Vec<u32>,
    first_slot: Vec<u16>,
    enc_table: [u16; PLE_TANS_L],
    dec_lut: [u32; PLE_TANS_L],
    exp_to_sym: [u8; 256],
}

impl TansModel {
    fn build(counts: &[u64], sym_exp_map: &[u8], esc_sym: usize) -> Self {
        let num_syms = counts.len();
        let mut eff_counts = counts.to_vec();
        if esc_sym < num_syms && eff_counts[esc_sym] == 0 {
            eff_counts[esc_sym] = 1;
        }
        let mut total: u64 = eff_counts.iter().sum();
        if total == 0 {
            eff_counts[0] = 1;
            total = 1;
        }

        let mut freq = vec![0u32; num_syms];
        let mut sum_f = 0u32;
        for s in 0..num_syms {
            if eff_counts[s] > 0 {
                let f = ((eff_counts[s] as f64) * (PLE_TANS_L as f64) / (total as f64)) as u32;
                let f = f.max(1);
                freq[s] = f;
                sum_f += f;
            }
        }

        while sum_f < PLE_TANS_L as u32 {
            let mut best_s = 0usize;
            let mut best_gain = -1.0f64;
            for s in 0..num_syms {
                if eff_counts[s] == 0 {
                    continue;
                }
                let gain =
                    (eff_counts[s] as f64) * (((freq[s] + 1) as f64) / (freq[s] as f64)).log2();
                if gain > best_gain {
                    best_gain = gain;
                    best_s = s;
                }
            }
            freq[best_s] += 1;
            sum_f += 1;
        }
        while sum_f > PLE_TANS_L as u32 {
            let mut best_s = 0usize;
            let mut best_loss = 1e300f64;
            for s in 0..num_syms {
                if freq[s] <= 1 {
                    continue;
                }
                let loss =
                    (eff_counts[s] as f64) * ((freq[s] as f64) / ((freq[s] - 1) as f64)).log2();
                if loss < best_loss {
                    best_loss = loss;
                    best_s = s;
                }
            }
            freq[best_s] -= 1;
            sum_f -= 1;
        }

        const STEP: usize = (PLE_TANS_L >> 1) + (PLE_TANS_L >> 3) + 3; // 643
        let mut spread = [0u8; PLE_TANS_L];
        let mut pos = 0usize;
        for (s, &f) in freq.iter().enumerate() {
            for _ in 0..f {
                spread[pos] = s as u8;
                pos = (pos + STEP) & (PLE_TANS_MASK as usize);
            }
        }

        let mut sub_start = vec![0u32; num_syms];
        let mut k_hi = vec![0u32; num_syms];
        let mut threshold = vec![0u32; num_syms];
        let mut first_slot = vec![0xFFFFu16; num_syms];
        let mut cum = 0u32;
        for s in 0..num_syms {
            sub_start[s] = cum;
            cum += freq[s];
            if freq[s] > 0 {
                k_hi[s] = PLE_TANS_LOG_L - floor_log2_u32(freq[s]);
                threshold[s] = freq[s] << k_hi[s];
            } else {
                k_hi[s] = 0;
                threshold[s] = PLE_TANS_L as u32;
            }
        }

        let mut next_x = freq.clone();
        let mut enc_table = [0u16; PLE_TANS_L];
        let mut dec_lut = [0u32; PLE_TANS_L];
        for (slot, &s_u8) in spread.iter().enumerate() {
            let s = s_u8 as usize;
            if first_slot[s] == 0xFFFF {
                first_slot[s] = slot as u16;
            }
            let x = next_x[s];
            next_x[s] += 1;
            let nb = PLE_TANS_LOG_L - floor_log2_u32(x);
            let new_state_base = (x << nb) - (PLE_TANS_L as u32);
            let is_esc_bit = if s == esc_sym { 0x8000_0000u32 } else { 0u32 };
            dec_lut[slot] = is_esc_bit | (u32::from(sym_exp_map[s]) << 16) | (nb << 10) | new_state_base;
            enc_table[(sub_start[s] + (x - freq[s])) as usize] = slot as u16;
        }

        Self {
            freq,
            sub_start,
            k_hi,
            threshold,
            first_slot,
            enc_table,
            dec_lut,
            exp_to_sym: [0u8; 256],
        }
    }

    #[inline]
    fn encode_step(&self, state_off: u32, s: usize) -> (u32, u32, u32) {
        let state = (PLE_TANS_L as u32) + state_off;
        let nb = if state >= self.threshold[s] {
            self.k_hi[s]
        } else {
            self.k_hi[s] - 1
        };
        let x = state >> nb;
        let bits = state & ((1u32 << nb) - 1);
        let next_state = u32::from(self.enc_table[(self.sub_start[s] + (x - self.freq[s])) as usize]);
        (next_state, bits, nb)
    }
}

/// Streaming Pass-1 frequency histogram for building a single shared `SUPLE002` codec LUT
/// across arbitrarily large tables without materializing the entire table in RAM.
#[derive(Debug, Clone)]
pub struct Suple002Histogram {
    codec: Suple002Codec,
    block_elems: u32,
    block_uncomp_bytes: usize,
    blocks_observed: u64,
    state: HistogramState,
}

#[derive(Debug, Clone)]
enum HistogramState {
    Raw,
    Bf16Tans {
        exp_hist: [u64; 256],
    },
    Bf16PairHuff {
        exp_hist: Box<[u64; 256]>,
        pair_hist: Vec<u64>,
        odd_last_hist: Box<[u64; 256]>,
    },
    Fp8Tans {
        exp_hist: [u64; FP8_NUM_EXPS],
    },
    Fp8PairHuff {
        pair_freq: [u64; FP8_PH_NUM_SYMS],
    },
}

/// Pre-built immutable `SUPLE002` encoder model (shared LUT + encoding tables) that encodes
/// arbitrary chunks of blocks in parallel with bit-exact determinism across thread counts.
#[derive(Debug, Clone)]
pub struct Suple002EncoderModel {
    codec: Suple002Codec,
    block_elems: u32,
    block_uncomp_bytes: usize,
    lut_bytes: Vec<u8>,
    inner: EncoderModelInner,
}

#[derive(Debug, Clone)]
enum EncoderModelInner {
    Raw,
    Bf16Tans {
        model: TansModel,
    },
    Bf16PairHuff {
        exp_to_sym: [u8; 256],
        pad_exp: u8,
        cc: CanonicalCode,
    },
    Fp8Tans {
        model: TansModel,
    },
    Fp8PairHuff {
        pad_exp: u8,
        cc: CanonicalCode,
    },
}

fn resolve_suple002_threads(num_threads: usize) -> usize {
    if num_threads == 0 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    } else {
        num_threads
    }
}

fn validate_block_uncomp_bytes(
    codec: Suple002Codec,
    block_elems: u32,
    block_uncompressed_bytes: usize,
) -> Result<(), IngotError> {
    if block_elems == 0 || block_uncompressed_bytes == 0 {
        return Err(IngotError::ContractValidation(
            "SUPLE002 requires block_elems > 0 and block_uncompressed_bytes > 0".to_string(),
        ));
    }
    if let Some(eb) = codec.elem_bytes() {
        let want = (block_elems as usize)
            .checked_mul(eb as usize)
            .ok_or_else(|| {
                IngotError::ContractValidation("SUPLE002 block byte size overflow".to_string())
            })?;
        if block_uncompressed_bytes != want {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 {} expects block_uncompressed_bytes={want} (got {block_uncompressed_bytes})",
                codec.as_str()
            )));
        }
    }
    Ok(())
}

impl Suple002Histogram {
    /// Create a new streaming Pass-1 histogram for `(codec, block_elems, block_uncompressed_bytes)`.
    pub fn new(
        codec: Suple002Codec,
        block_elems: u32,
        block_uncompressed_bytes: usize,
    ) -> Result<Self, IngotError> {
        validate_block_uncomp_bytes(codec, block_elems, block_uncompressed_bytes)?;
        let state = match codec {
            Suple002Codec::Raw => HistogramState::Raw,
            Suple002Codec::Bf16Tans4L | Suple002Codec::Bf16Tans8L => HistogramState::Bf16Tans {
                exp_hist: [0u64; 256],
            },
            Suple002Codec::Bf16PairHuff4L | Suple002Codec::Bf16PairHuff32L => {
                HistogramState::Bf16PairHuff {
                    exp_hist: Box::new([0u64; 256]),
                    pair_hist: vec![0u64; 256 * 256],
                    odd_last_hist: Box::new([0u64; 256]),
                }
            }
            Suple002Codec::Fp8Tans4L => HistogramState::Fp8Tans {
                exp_hist: [0u64; FP8_NUM_EXPS],
            },
            Suple002Codec::Fp8PairHuff1L
            | Suple002Codec::Fp8PairHuff4L
            | Suple002Codec::Fp8PairHuff32L => HistogramState::Fp8PairHuff {
                pair_freq: [0u64; FP8_PH_NUM_SYMS],
            },
        };
        Ok(Self {
            codec,
            block_elems,
            block_uncomp_bytes: block_uncompressed_bytes,
            blocks_observed: 0,
            state,
        })
    }

    #[inline]
    pub fn codec(&self) -> Suple002Codec {
        self.codec
    }

    #[inline]
    pub fn block_elems(&self) -> u32 {
        self.block_elems
    }

    #[inline]
    pub fn block_uncompressed_bytes(&self) -> usize {
        self.block_uncomp_bytes
    }

    #[inline]
    pub fn blocks_observed(&self) -> u64 {
        self.blocks_observed
    }

    /// Observe a contiguous slice of whole raw blocks (single-threaded).
    pub fn observe_blocks(&mut self, blocks_raw: &[u8]) -> Result<u64, IngotError> {
        if blocks_raw.is_empty() {
            return Ok(0);
        }
        if blocks_raw.len() % self.block_uncomp_bytes != 0 {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 observe_blocks len {} is not a multiple of block_uncompressed_bytes {}",
                blocks_raw.len(),
                self.block_uncomp_bytes
            )));
        }
        let n_blocks = (blocks_raw.len() / self.block_uncomp_bytes) as u64;
        let k = self.block_elems as usize;
        match &mut self.state {
            HistogramState::Raw => {}
            HistogramState::Bf16Tans { exp_hist } => {
                for c in blocks_raw.chunks_exact(2) {
                    let w = u16::from_le_bytes([c[0], c[1]]);
                    exp_hist[((w >> 7) & 0xFF) as usize] += 1;
                }
            }
            HistogramState::Bf16PairHuff {
                exp_hist,
                pair_hist,
                odd_last_hist,
            } => {
                let even_elems = k & !1;
                for blk in blocks_raw.chunks_exact(self.block_uncomp_bytes) {
                    let mut ki = 0usize;
                    while ki < even_elems {
                        let o = ki * 2;
                        let w0 = u16::from_le_bytes([blk[o], blk[o + 1]]);
                        let w1 = u16::from_le_bytes([blk[o + 2], blk[o + 3]]);
                        let e0 = ((w0 >> 7) & 0xFF) as usize;
                        let e1 = ((w1 >> 7) & 0xFF) as usize;
                        exp_hist[e0] += 1;
                        exp_hist[e1] += 1;
                        pair_hist[(e0 << 8) | e1] += 1;
                        ki += 2;
                    }
                    if even_elems < k {
                        let o = even_elems * 2;
                        let w0 = u16::from_le_bytes([blk[o], blk[o + 1]]);
                        let e0 = ((w0 >> 7) & 0xFF) as usize;
                        exp_hist[e0] += 1;
                        odd_last_hist[e0] += 1;
                    }
                }
            }
            HistogramState::Fp8Tans { exp_hist } => {
                for &b in blocks_raw {
                    exp_hist[((b >> 3) & 0x0F) as usize] += 1;
                }
            }
            HistogramState::Fp8PairHuff { pair_freq } => {
                for blk in blocks_raw.chunks_exact(self.block_uncomp_bytes) {
                    let mut ki = 0usize;
                    while ki < k {
                        let e0 = ((blk[ki] >> 3) & 0x0F) as usize;
                        let e1 = if ki + 1 < k {
                            ((blk[ki + 1] >> 3) & 0x0F) as usize
                        } else {
                            7usize
                        };
                        pair_freq[(e0 << 4) | e1] += 1;
                        ki += 2;
                    }
                }
            }
        }
        self.blocks_observed = self.blocks_observed.checked_add(n_blocks).ok_or_else(|| {
            IngotError::ContractValidation("SUPLE002 blocks_observed overflow".to_string())
        })?;
        Ok(n_blocks)
    }

    /// Observe a contiguous slice of whole raw blocks across up to `num_threads` worker threads
    /// (`0` = available CPU parallelism).
    pub fn observe_blocks_parallel(
        &mut self,
        blocks_raw: &[u8],
        num_threads: usize,
    ) -> Result<u64, IngotError> {
        if blocks_raw.is_empty() {
            return Ok(0);
        }
        if blocks_raw.len() % self.block_uncomp_bytes != 0 {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 observe_blocks len {} is not a multiple of block_uncompressed_bytes {}",
                blocks_raw.len(),
                self.block_uncomp_bytes
            )));
        }
        let n_blocks = blocks_raw.len() / self.block_uncomp_bytes;
        let threads = resolve_suple002_threads(num_threads).min(n_blocks);
        if threads <= 1 || n_blocks < 64 || matches!(self.state, HistogramState::Raw) {
            return self.observe_blocks(blocks_raw);
        }
        let codec = self.codec;
        let block_elems = self.block_elems;
        let block_uncomp = self.block_uncomp_bytes;
        let per_worker = n_blocks.div_ceil(threads);

        let locals: Result<Vec<Suple002Histogram>, IngotError> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for t in 0..threads {
                let b0 = t * per_worker;
                if b0 >= n_blocks {
                    break;
                }
                let b1 = (b0 + per_worker).min(n_blocks);
                let slice = &blocks_raw[b0 * block_uncomp..b1 * block_uncomp];
                handles.push(scope.spawn(move || {
                    let mut local = Suple002Histogram::new(codec, block_elems, block_uncomp)?;
                    local.observe_blocks(slice)?;
                    Ok::<Suple002Histogram, IngotError>(local)
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                let local = h.join().map_err(|_| {
                    IngotError::ContractValidation(
                        "SUPLE002 histogram worker thread panicked".to_string(),
                    )
                })??;
                out.push(local);
            }
            Ok(out)
        });
        for local in locals? {
            self.merge(&local)?;
        }
        Ok(n_blocks as u64)
    }

    /// Merge another compatible histogram into `self`.
    pub fn merge(&mut self, other: &Self) -> Result<(), IngotError> {
        if self.codec != other.codec
            || self.block_elems != other.block_elems
            || self.block_uncomp_bytes != other.block_uncomp_bytes
        {
            return Err(IngotError::ContractValidation(
                "cannot merge incompatible SUPLE002 histograms".to_string(),
            ));
        }
        match (&mut self.state, &other.state) {
            (HistogramState::Raw, HistogramState::Raw) => {}
            (
                HistogramState::Bf16Tans { exp_hist: a },
                HistogramState::Bf16Tans { exp_hist: b },
            ) => {
                for (dst, &src) in a.iter_mut().zip(b.iter()) {
                    *dst += src;
                }
            }
            (
                HistogramState::Bf16PairHuff {
                    exp_hist: ea,
                    pair_hist: pa,
                    odd_last_hist: oa,
                },
                HistogramState::Bf16PairHuff {
                    exp_hist: eb,
                    pair_hist: pb,
                    odd_last_hist: ob,
                },
            ) => {
                for (dst, &src) in ea.iter_mut().zip(eb.iter()) {
                    *dst += src;
                }
                for (dst, &src) in pa.iter_mut().zip(pb.iter()) {
                    *dst += src;
                }
                for (dst, &src) in oa.iter_mut().zip(ob.iter()) {
                    *dst += src;
                }
            }
            (
                HistogramState::Fp8Tans { exp_hist: a },
                HistogramState::Fp8Tans { exp_hist: b },
            ) => {
                for (dst, &src) in a.iter_mut().zip(b.iter()) {
                    *dst += src;
                }
            }
            (
                HistogramState::Fp8PairHuff { pair_freq: a },
                HistogramState::Fp8PairHuff { pair_freq: b },
            ) => {
                for (dst, &src) in a.iter_mut().zip(b.iter()) {
                    *dst += src;
                }
            }
            _ => unreachable!("matching codecs have matching histogram states"),
        }
        self.blocks_observed = self
            .blocks_observed
            .checked_add(other.blocks_observed)
            .ok_or_else(|| {
                IngotError::ContractValidation("SUPLE002 blocks_observed overflow".to_string())
            })?;
        Ok(())
    }

    /// Finalize the observed statistics into an immutable [`Suple002EncoderModel`].
    pub fn build_model(&self) -> Result<Suple002EncoderModel, IngotError> {
        if self.blocks_observed == 0 && self.codec.is_compressed() {
            return Err(IngotError::ContractValidation(
                "SUPLE002 build_model requires at least 1 observed block".to_string(),
            ));
        }
        let (lut_bytes, inner) = match &self.state {
            HistogramState::Raw => (Vec::new(), EncoderModelInner::Raw),
            HistogramState::Bf16Tans { exp_hist } => {
                let mut ranked: Vec<(u64, u8)> =
                    (0..256u32).map(|e| (exp_hist[e as usize], e as u8)).collect();
                ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

                let total_elems: u64 = exp_hist.iter().sum();
                let min_promote_p = 1.0 / (8.0 * (PLE_TANS_L as f64) * std::f64::consts::LN_2);
                let min_promote_cnt = ((total_elems as f64) * min_promote_p).ceil() as u64;

                let mut exp_to_sym = [BF16_TANS_ESC_SYM as u8; 256];
                let mut sym_counts = [0u64; BF16_TANS_NUM_SYMS];
                let mut sym_exp = [0u8; BF16_TANS_NUM_SYMS];
                let mut esc_cnt = 0u64;

                for i in 0..BF16_TANS_TOP_EXPS {
                    let (cnt, exp_v) = ranked[i];
                    if cnt > 0 && (i == 0 || cnt >= min_promote_cnt) {
                        exp_to_sym[exp_v as usize] = i as u8;
                        sym_counts[i] = cnt;
                        sym_exp[i] = exp_v;
                    } else {
                        esc_cnt += cnt;
                    }
                }
                for &(cnt, _) in &ranked[BF16_TANS_TOP_EXPS..] {
                    esc_cnt += cnt;
                }
                sym_counts[BF16_TANS_ESC_SYM] = esc_cnt.max(1);
                sym_exp[BF16_TANS_ESC_SYM] = 0;

                let mut model = TansModel::build(&sym_counts, &sym_exp, BF16_TANS_ESC_SYM);
                model.exp_to_sym = exp_to_sym;
                let lut_bytes = Suple002Lut::TansU32(model.dec_lut.to_vec()).to_le_bytes();
                (lut_bytes, EncoderModelInner::Bf16Tans { model })
            }
            HistogramState::Bf16PairHuff {
                exp_hist,
                pair_hist,
                odd_last_hist,
            } => {
                let mut ranked: Vec<(u64, u8)> =
                    (0..256u32).map(|e| (exp_hist[e as usize], e as u8)).collect();
                ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

                let mut top15_exp = [0u8; BF16_PH_TOP_EXPS];
                let mut exp_to_sym = [BF16_PH_TOP_EXPS as u8; 256];
                for i in 0..BF16_PH_TOP_EXPS {
                    top15_exp[i] = ranked[i].1;
                    exp_to_sym[ranked[i].1 as usize] = i as u8;
                }
                let pad_exp = top15_exp[0];

                let mut pair_freq = [0u64; BF16_PH_NUM_SYMS];
                for e0 in 0..256usize {
                    let s0 = exp_to_sym[e0] as usize;
                    let row_off = e0 << 8;
                    for e1 in 0..256usize {
                        let cnt = pair_hist[row_off | e1];
                        if cnt == 0 {
                            continue;
                        }
                        let s1 = exp_to_sym[e1] as usize;
                        let psym = if s0 < BF16_PH_TOP_EXPS && s1 < BF16_PH_TOP_EXPS {
                            s0 * BF16_PH_TOP_EXPS + s1
                        } else {
                            BF16_PH_ESC_SYM
                        };
                        pair_freq[psym] += cnt;
                    }
                    let odd_cnt = odd_last_hist[e0];
                    if odd_cnt > 0 {
                        // pad_exp == top15_exp[0] -> s1 == 0 < BF16_PH_TOP_EXPS
                        let psym = if s0 < BF16_PH_TOP_EXPS {
                            s0 * BF16_PH_TOP_EXPS
                        } else {
                            BF16_PH_ESC_SYM
                        };
                        pair_freq[psym] += odd_cnt;
                    }
                }

                let cc = build_length_limited_huffman(pair_freq.as_slice(), PLE_PAIRHUFF_MAX_LEN);
                let mut lut = vec![0u32; PLE_PAIRHUFF_LUT_SIZE];
                for psym in 0..BF16_PH_NUM_SYMS {
                    let l = cc.len[psym];
                    let rc = cc.rev_code[psym] as usize;
                    let entry = if psym < BF16_PH_ESC_SYM {
                        let e0 = top15_exp[psym / BF16_PH_TOP_EXPS];
                        let e1 = top15_exp[psym % BF16_PH_TOP_EXPS];
                        (u32::from(e1) << 23) | (u32::from(e0) << 7) | u32::from(l)
                    } else {
                        0x8000_0000u32 | u32::from(l)
                    };
                    let step = 1usize << l;
                    let mut idx = rc;
                    while idx < PLE_PAIRHUFF_LUT_SIZE {
                        lut[idx] = entry;
                        idx += step;
                    }
                }
                let lut_bytes = Suple002Lut::Bf16PairHuffU32(lut).to_le_bytes();
                (
                    lut_bytes,
                    EncoderModelInner::Bf16PairHuff {
                        exp_to_sym,
                        pad_exp,
                        cc,
                    },
                )
            }
            HistogramState::Fp8Tans { exp_hist } => {
                let mut exp_hist = *exp_hist;
                for c in &mut exp_hist {
                    if *c == 0 {
                        *c = 1;
                    }
                }
                let sym_exp: [u8; FP8_NUM_EXPS] = std::array::from_fn(|e| e as u8);
                let model = TansModel::build(&exp_hist, &sym_exp, FP8_NUM_EXPS);
                let lut_bytes = Suple002Lut::TansU32(model.dec_lut.to_vec()).to_le_bytes();
                (lut_bytes, EncoderModelInner::Fp8Tans { model })
            }
            HistogramState::Fp8PairHuff { pair_freq } => {
                let mut pad_exp = 7u8;
                let mut best_c = 0u64;
                for e0 in 0..16usize {
                    let c: u64 = (0..16usize).map(|e1| pair_freq[(e0 << 4) | e1]).sum();
                    if c > best_c {
                        best_c = c;
                        pad_exp = e0 as u8;
                    }
                }

                let cc = build_length_limited_huffman(pair_freq.as_slice(), PLE_PAIRHUFF_MAX_LEN);
                let mut lut = vec![0u16; PLE_PAIRHUFF_LUT_SIZE];
                for psym in 0..FP8_PH_NUM_SYMS {
                    let l = cc.len[psym];
                    let rc = cc.rev_code[psym] as usize;
                    let e0 = (psym >> 4) & 0x0F;
                    let e1 = psym & 0x0F;
                    let entry = ((e1 as u16) << 11) | (u16::from(l) << 7) | ((e0 as u16) << 3);
                    let step = 1usize << l;
                    let mut idx = rc;
                    while idx < PLE_PAIRHUFF_LUT_SIZE {
                        lut[idx] = entry;
                        idx += step;
                    }
                }
                let lut_bytes = Suple002Lut::Fp8PairHuffU16(lut).to_le_bytes();
                (
                    lut_bytes,
                    EncoderModelInner::Fp8PairHuff { pad_exp, cc },
                )
            }
        };
        Ok(Suple002EncoderModel {
            codec: self.codec,
            block_elems: self.block_elems,
            block_uncomp_bytes: self.block_uncomp_bytes,
            lut_bytes,
            inner,
        })
    }
}

impl Suple002EncoderModel {
    #[inline]
    pub fn codec(&self) -> Suple002Codec {
        self.codec
    }

    #[inline]
    pub fn block_elems(&self) -> u32 {
        self.block_elems
    }

    #[inline]
    pub fn block_uncompressed_bytes(&self) -> usize {
        self.block_uncomp_bytes
    }

    #[inline]
    pub fn lut_bytes(&self) -> &[u8] {
        &self.lut_bytes
    }

    /// Encode a contiguous slice of whole raw blocks using this shared LUT across up to
    /// `num_threads` worker threads (`0` = available CPU parallelism).
    ///
    /// Output bytes and `block_offsets` are bit-for-bit identical regardless of `num_threads`.
    pub fn encode_blocks(
        &self,
        blocks_raw: &[u8],
        num_threads: usize,
    ) -> Result<EncodedSuple002Blocks, IngotError> {
        if blocks_raw.is_empty() {
            return Err(IngotError::ContractValidation(
                "SUPLE002 encode_blocks requires non-empty input".to_string(),
            ));
        }
        if blocks_raw.len() % self.block_uncomp_bytes != 0 {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 encode_blocks len {} is not a multiple of block_uncompressed_bytes {}",
                blocks_raw.len(),
                self.block_uncomp_bytes
            )));
        }
        let num_blocks = blocks_raw.len() / self.block_uncomp_bytes;
        let threads = resolve_suple002_threads(num_threads).min(num_blocks);

        if threads <= 1 || num_blocks < 16 || matches!(self.inner, EncoderModelInner::Raw) {
            let (payload, block_offsets, max_block_bytes) =
                self.encode_blocks_single_thread(num_blocks, blocks_raw)?;
            return Ok(EncodedSuple002Blocks {
                codec: self.codec,
                num_blocks: num_blocks as u64,
                block_elems: self.block_elems,
                lut_bytes: self.lut_bytes.clone(),
                block_offsets,
                payload,
                max_block_bytes,
            });
        }

        let per_worker = num_blocks.div_ceil(threads);
        let block_uncomp = self.block_uncomp_bytes;
        type EncodedBlockSlice = (Vec<u8>, Vec<u64>, u32);
        let parts: Result<Vec<EncodedBlockSlice>, IngotError> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for t in 0..threads {
                let b0 = t * per_worker;
                if b0 >= num_blocks {
                    break;
                }
                let b1 = (b0 + per_worker).min(num_blocks);
                let slice = &blocks_raw[b0 * block_uncomp..b1 * block_uncomp];
                let count = b1 - b0;
                handles.push(scope.spawn(move || self.encode_blocks_single_thread(count, slice)));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                let part = h.join().map_err(|_| {
                    IngotError::ContractValidation(
                        "SUPLE002 encode worker thread panicked".to_string(),
                    )
                })??;
                out.push(part);
            }
            Ok(out)
        });
        let parts = parts?;
        let total_payload: usize = parts.iter().map(|(p, _, _)| p.len()).sum();
        let mut payload = Vec::with_capacity(total_payload);
        let mut block_offsets = Vec::with_capacity(num_blocks + 1);
        let mut max_block_bytes = 0u32;
        for (part_payload, part_offsets, part_max) in parts {
            let base = payload.len() as u64;
            for &off in &part_offsets[..part_offsets.len() - 1] {
                block_offsets.push(base + off);
            }
            payload.extend_from_slice(&part_payload);
            max_block_bytes = max_block_bytes.max(part_max);
        }
        block_offsets.push(payload.len() as u64);

        Ok(EncodedSuple002Blocks {
            codec: self.codec,
            num_blocks: num_blocks as u64,
            block_elems: self.block_elems,
            lut_bytes: self.lut_bytes.clone(),
            block_offsets,
            payload,
            max_block_bytes,
        })
    }

    fn encode_blocks_single_thread(
        &self,
        num_blocks: usize,
        blocks_raw: &[u8],
    ) -> Result<(Vec<u8>, Vec<u64>, u32), IngotError> {
        match &self.inner {
            EncoderModelInner::Raw => {
                let mut offsets = Vec::with_capacity(num_blocks + 1);
                let mut cur = 0u64;
                for _ in 0..num_blocks {
                    offsets.push(cur);
                    cur += self.block_uncomp_bytes as u64;
                }
                offsets.push(cur);
                let max_block_bytes = u32::try_from(self.block_uncomp_bytes).map_err(|_| {
                    IngotError::ContractValidation("SUPLE002 Raw block exceeds u32::MAX".to_string())
                })?;
                Ok((blocks_raw.to_vec(), offsets, max_block_bytes))
            }
            EncoderModelInner::Bf16Tans { model } => encode_bf16_tans_blocks_with_model(
                self.codec,
                model,
                num_blocks,
                self.block_elems,
                blocks_raw,
            ),
            EncoderModelInner::Bf16PairHuff {
                exp_to_sym,
                pad_exp,
                cc,
            } => encode_bf16_pairhuff_blocks_with_model(
                self.codec,
                exp_to_sym,
                *pad_exp,
                cc,
                num_blocks,
                self.block_elems,
                blocks_raw,
            ),
            EncoderModelInner::Fp8Tans { model } => encode_fp8_tans_blocks_with_model(
                self.codec,
                model,
                num_blocks,
                self.block_elems,
                blocks_raw,
            ),
            EncoderModelInner::Fp8PairHuff { pad_exp, cc } => encode_fp8_pairhuff_blocks_with_model(
                self.codec,
                *pad_exp,
                cc,
                num_blocks,
                self.block_elems,
                blocks_raw,
            ),
        }
    }
}

/// Encode `num_blocks` uniform logical blocks of `block_elems` elements each into `SUPLE002` format.
///
/// `blocks_raw` must have exact length `num_blocks * block_uncompressed_bytes`.
pub fn encode_suple002_blocks(
    codec: Suple002Codec,
    num_blocks: u64,
    block_elems: u32,
    block_uncompressed_bytes: usize,
    blocks_raw: &[u8],
) -> Result<EncodedSuple002Blocks, IngotError> {
    if num_blocks == 0 || block_elems == 0 || block_uncompressed_bytes == 0 {
        return Err(IngotError::ContractValidation(
            "SUPLE002 encode requires num_blocks > 0, block_elems > 0, block_uncompressed_bytes > 0"
                .to_string(),
        ));
    }
    let expected_len = (num_blocks as usize)
        .checked_mul(block_uncompressed_bytes)
        .ok_or_else(|| IngotError::ContractValidation("SUPLE002 encode size overflow".to_string()))?;
    if blocks_raw.len() != expected_len {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 encode input length {} != expected {expected_len}",
            blocks_raw.len()
        )));
    }
    let mut hist = Suple002Histogram::new(codec, block_elems, block_uncompressed_bytes)?;
    hist.observe_blocks(blocks_raw)?;
    let model = hist.build_model()?;
    model.encode_blocks(blocks_raw, 1)
}

fn encode_bf16_tans_blocks_with_model(
    codec: Suple002Codec,
    model: &TansModel,
    num_blocks: usize,
    k: u32,
    blocks_raw: &[u8],
) -> Result<(Vec<u8>, Vec<u64>, u32), IngotError> {
    let nl = codec.num_lanes() as usize;

    let w_sm_bytes = align_up_u32_to_usize(k, 4)?;
    let hdr_bytes = (nl * 10 + 7) >> 3;
    let blk_span = (nl as u32) * 4;
    let num_blks = k.div_ceil(blk_span);
    let row_align = codec.block_align() as usize;

    let mut lane_counts = [0u32; 32];
    let mut max_lc = 0usize;
    for (s, lc_slot) in lane_counts.iter_mut().take(nl).enumerate() {
        *lc_slot = lane_elem_count_blk4(k, nl as u32, s as u32);
        max_lc = max_lc.max(*lc_slot as usize);
    }

    let mut payload = Vec::with_capacity(num_blocks * (w_sm_bytes + hdr_bytes + (k as usize) / 2 + 32));
    let mut block_offsets = Vec::with_capacity(num_blocks + 1);
    let mut max_block_bytes = 0u32;

    let mut bws: Vec<BitWriter8> = (0..nl).map(|_| BitWriter8::default()).collect();
    let mut init_states = [0u16; 32];
    let mut lane_sym_nb = vec![0u8; nl * max_lc];
    let mut lane_sym_esc = vec![0u8; nl * max_lc];
    let mut row_u16 = vec![0u16; k as usize];

    for b in 0..num_blocks {
        block_offsets.push(payload.len() as u64);
        let raw_slice = &blocks_raw[b * (k as usize) * 2..(b + 1) * (k as usize) * 2];
        for (dst, c) in row_u16.iter_mut().zip(raw_slice.chunks_exact(2)) {
            *dst = u16::from_le_bytes([c[0], c[1]]);
        }

        let row_start = payload.len();
        payload.resize(row_start + w_sm_bytes + hdr_bytes, 0);

        // 1. Pack pre-spaced W_sm ([sm0, sm2, sm1, sm3] for full 4-elem blocks, linear for tail)
        let sm_dst = &mut payload[row_start..row_start + w_sm_bytes];
        let full4 = (k as usize) & !3;
        let mut idx = 0;
        while idx < full4 {
            let b0 = row_u16[idx];
            let b1 = row_u16[idx + 1];
            let b2 = row_u16[idx + 2];
            let b3 = row_u16[idx + 3];
            sm_dst[idx] = (((b0 >> 8) & 0x80) | (b0 & 0x7F)) as u8;
            sm_dst[idx + 1] = (((b2 >> 8) & 0x80) | (b2 & 0x7F)) as u8;
            sm_dst[idx + 2] = (((b1 >> 8) & 0x80) | (b1 & 0x7F)) as u8;
            sm_dst[idx + 3] = (((b3 >> 8) & 0x80) | (b3 & 0x7F)) as u8;
            idx += 4;
        }
        for i in full4..(k as usize) {
            let b0 = row_u16[i];
            sm_dst[i] = (((b0 >> 8) & 0x80) | (b0 & 0x7F)) as u8;
        }

        // 2. Backward tANS encode per lane
        for s in 0..nl {
            let bw = &mut bws[s];
            bw.reset();
            let lc = lane_counts[s] as usize;
            if lc == 0 {
                init_states[s] = 0;
                bw.put(1, 1);
                bw.finish();
                continue;
            }
            let last_blk = (lc - 1) >> 2;
            let last_j = (lc - 1) & 3;
            let last_k = last_blk * (blk_span as usize) + s * 4 + last_j;
            let last_exp = ((row_u16[last_k] >> 7) & 0xFF) as u8;
            let last_sym = model.exp_to_sym[last_exp as usize] as usize;
            let mut state_off = u32::from(model.first_slot[last_sym]);
            let last_esc = last_sym == BF16_TANS_ESC_SYM;
            if last_esc {
                bw.put(u32::from(last_exp), 8);
            }
            lane_sym_nb[s * max_lc + (lc - 1)] = 0;
            lane_sym_esc[s * max_lc + (lc - 1)] = u8::from(last_esc);

            for uidx in (0..lc - 1).rev() {
                let blk = uidx >> 2;
                let j = uidx & 3;
                let ki = blk * (blk_span as usize) + s * 4 + j;
                let exp_val = ((row_u16[ki] >> 7) & 0xFF) as u8;
                let sym = model.exp_to_sym[exp_val as usize] as usize;
                let (next_st, bits, nb) = model.encode_step(state_off, sym);
                state_off = next_st;
                let is_esc = sym == BF16_TANS_ESC_SYM;
                if is_esc {
                    bw.put(u32::from(exp_val), 8);
                }
                bw.put(bits, nb);
                lane_sym_nb[s * max_lc + uidx] = nb as u8;
                lane_sym_esc[s * max_lc + uidx] = u8::from(is_esc);
            }
            init_states[s] = state_off as u16;
            bw.put(1, 1);
            bw.finish();
            bw.bytes.reverse();
        }

        pack_10bit_states(
            &init_states,
            nl,
            &mut payload[row_start + w_sm_bytes..row_start + w_sm_bytes + hdr_bytes],
        );

        // 3. Forward refill schedule into shared byte stream
        let mut pos = [0usize; 32];
        let mut avail = [0u32; 32];
        let mut last_real_len = payload.len();

        let push_byte = |s: usize,
                         pos: &mut [usize; 32],
                         bws: &[BitWriter8],
                         payload: &mut Vec<u8>,
                         last_real_len: &mut usize| {
            if pos[s] < bws[s].bytes.len() {
                payload.push(bws[s].bytes[pos[s]]);
                pos[s] += 1;
                *last_real_len = payload.len();
            } else {
                payload.push(0);
            }
        };

        for s in 0..nl {
            let w0 = if pos[s] < bws[s].bytes.len() {
                let v = bws[s].bytes[pos[s]];
                pos[s] += 1;
                v
            } else {
                1u8
            };
            payload.push(w0);
            last_real_len = payload.len();
            let lead = w0.leading_zeros();
            avail[s] = 7 - lead;
        }
        for (s, av) in avail.iter_mut().enumerate().take(nl) {
            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
            *av += 8;
        }
        for (s, av) in avail.iter_mut().enumerate().take(nl) {
            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
            *av += 8;
        }

        for blk in 0..num_blks {
            for j in 0..4u32 {
                let uidx = (blk * 4 + j) as usize;
                let mut any_esc = false;
                for s in 0..nl {
                    let lc = lane_counts[s] as usize;
                    if uidx < lc {
                        if uidx + 1 < lc {
                            let nb = u32::from(lane_sym_nb[s * max_lc + uidx]);
                            avail[s] -= nb;
                        }
                        if lane_sym_esc[s * max_lc + uidx] != 0 {
                            any_esc = true;
                        }
                    }
                }
                if any_esc {
                    for s in 0..nl {
                        if uidx < (lane_counts[s] as usize) && lane_sym_esc[s * max_lc + uidx] != 0 {
                            if avail[s] < 8 {
                                push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
                                avail[s] += 8;
                            }
                            avail[s] -= 8;
                        }
                    }
                }
                let mut any_need1 = false;
                for s in 0..nl {
                    if uidx + 1 < (lane_counts[s] as usize) && avail[s] < 16 {
                        any_need1 = true;
                    }
                }
                if any_need1 {
                    let mut any_need2 = false;
                    for s in 0..nl {
                        if uidx + 1 < (lane_counts[s] as usize) && avail[s] < 16 {
                            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
                            avail[s] += 8;
                            if avail[s] < 16 {
                                any_need2 = true;
                            }
                        }
                    }
                    if any_need2 {
                        for s in 0..nl {
                            if uidx + 1 < (lane_counts[s] as usize) && avail[s] < 16 {
                                push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
                                avail[s] += 8;
                            }
                        }
                    }
                }
            }
        }

        let raw_sz = last_real_len - row_start;
        let aligned_sz = align_up_u64(raw_sz as u64, row_align as u64) as usize;
        payload.resize(row_start + aligned_sz, 0);
        max_block_bytes = max_block_bytes.max(aligned_sz as u32);
    }
    block_offsets.push(payload.len() as u64);
    Ok((payload, block_offsets, max_block_bytes))
}

fn encode_bf16_pairhuff_blocks_with_model(
    codec: Suple002Codec,
    exp_to_sym: &[u8; 256],
    pad_exp: u8,
    cc: &CanonicalCode,
    num_blocks: usize,
    k: u32,
    blocks_raw: &[u8],
) -> Result<(Vec<u8>, Vec<u64>, u32), IngotError> {
    let nl = codec.num_lanes() as usize;
    let mut row_u16 = vec![0u16; k as usize];

    let w_sm_bytes = align_up_u32_to_usize(k, 4)?;
    let blk_span = (nl as u32) * 4;
    let num_blks = k.div_ceil(blk_span);
    let row_align = codec.block_align() as usize;

    let mut lane_pairs = [0u32; 32];
    let mut max_lp = 0usize;
    for (s, lp_slot) in lane_pairs.iter_mut().take(nl).enumerate() {
        *lp_slot = lane_pair_count_blk4(k, nl as u32, s as u32);
        max_lp = max_lp.max(*lp_slot as usize);
    }

    let mut payload = Vec::with_capacity(num_blocks * (w_sm_bytes + (k as usize) / 2 + 32));
    let mut block_offsets = Vec::with_capacity(num_blocks + 1);
    let mut max_block_bytes = 0u32;

    let mut bws: Vec<BitWriter8> = (0..nl).map(|_| BitWriter8::default()).collect();
    let mut pair_clen = vec![0u8; nl * max_lp];
    let mut pair_esc = vec![0u8; nl * max_lp];

    for b in 0..num_blocks {
        block_offsets.push(payload.len() as u64);
        let raw_slice = &blocks_raw[b * (k as usize) * 2..(b + 1) * (k as usize) * 2];
        for (dst, c) in row_u16.iter_mut().zip(raw_slice.chunks_exact(2)) {
            *dst = u16::from_le_bytes([c[0], c[1]]);
        }

        let row_start = payload.len();
        payload.resize(row_start + w_sm_bytes, 0);

        let sm_dst = &mut payload[row_start..row_start + w_sm_bytes];
        let full4 = (k as usize) & !3;
        let mut idx = 0;
        while idx < full4 {
            let b0 = row_u16[idx];
            let b1 = row_u16[idx + 1];
            let b2 = row_u16[idx + 2];
            let b3 = row_u16[idx + 3];
            sm_dst[idx] = (((b0 >> 8) & 0x80) | (b0 & 0x7F)) as u8;
            sm_dst[idx + 1] = (((b2 >> 8) & 0x80) | (b2 & 0x7F)) as u8;
            sm_dst[idx + 2] = (((b1 >> 8) & 0x80) | (b1 & 0x7F)) as u8;
            sm_dst[idx + 3] = (((b3 >> 8) & 0x80) | (b3 & 0x7F)) as u8;
            idx += 4;
        }
        for i in full4..(k as usize) {
            let b0 = row_u16[i];
            sm_dst[i] = (((b0 >> 8) & 0x80) | (b0 & 0x7F)) as u8;
        }

        for s in 0..nl {
            let bw = &mut bws[s];
            bw.reset();
            let lp = lane_pairs[s] as usize;
            for pidx in 0..lp {
                let blk = pidx >> 1;
                let p_in_blk = pidx & 1;
                let k0 = blk * (blk_span as usize) + s * 4 + p_in_blk * 2;
                let e0 = ((row_u16[k0] >> 7) & 0xFF) as u8;
                let e1 = if k0 + 1 < k as usize {
                    ((row_u16[k0 + 1] >> 7) & 0xFF) as u8
                } else {
                    pad_exp
                };
                let s0 = exp_to_sym[e0 as usize] as usize;
                let s1 = exp_to_sym[e1 as usize] as usize;
                let psym = if s0 < BF16_PH_TOP_EXPS && s1 < BF16_PH_TOP_EXPS {
                    s0 * BF16_PH_TOP_EXPS + s1
                } else {
                    BF16_PH_ESC_SYM
                };
                let l = cc.len[psym];
                bw.put(u32::from(cc.rev_code[psym]), u32::from(l));
                pair_clen[s * max_lp + pidx] = l;
                if psym == BF16_PH_ESC_SYM {
                    bw.put(u32::from(e0) | (u32::from(e1) << 8), 16);
                    pair_esc[s * max_lp + pidx] = 1;
                } else {
                    pair_esc[s * max_lp + pidx] = 0;
                }
            }
            bw.finish();
        }

        let mut pos = [0usize; 32];
        let mut avail = [0u32; 32];
        let mut last_real_len = payload.len();
        let push_byte = |s: usize,
                         pos: &mut [usize; 32],
                         bws: &[BitWriter8],
                         payload: &mut Vec<u8>,
                         last_real_len: &mut usize| {
            if pos[s] < bws[s].bytes.len() {
                payload.push(bws[s].bytes[pos[s]]);
                pos[s] += 1;
                *last_real_len = payload.len();
            } else {
                payload.push(0);
            }
        };

        for (s, av) in avail.iter_mut().enumerate().take(nl) {
            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
            *av = 8;
        }
        for (s, av) in avail.iter_mut().enumerate().take(nl) {
            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
            *av = 16;
        }

        for blk in 0..num_blks {
            for p_in_blk in 0..2u32 {
                let pidx = (blk * 2 + p_in_blk) as usize;
                let mut any_esc = false;
                for s in 0..nl {
                    if pidx < (lane_pairs[s] as usize) {
                        avail[s] -= u32::from(pair_clen[s * max_lp + pidx]);
                        if pair_esc[s * max_lp + pidx] != 0 {
                            any_esc = true;
                        }
                    }
                }
                if any_esc {
                    for _pass in 0..2 {
                        let mut any_need = false;
                        for s in 0..nl {
                            if pidx < (lane_pairs[s] as usize)
                                && pair_esc[s * max_lp + pidx] != 0
                                && avail[s] < 16
                            {
                                any_need = true;
                            }
                        }
                        if !any_need {
                            break;
                        }
                        for s in 0..nl {
                            if pidx < (lane_pairs[s] as usize)
                                && pair_esc[s * max_lp + pidx] != 0
                                && avail[s] < 16
                            {
                                push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
                                avail[s] += 8;
                            }
                        }
                    }
                    for s in 0..nl {
                        if pidx < (lane_pairs[s] as usize) && pair_esc[s * max_lp + pidx] != 0 {
                            avail[s] -= 16;
                        }
                    }
                }
                let mut any_need1 = false;
                for s in 0..nl {
                    if pidx + 1 < (lane_pairs[s] as usize) && avail[s] < 16 {
                        any_need1 = true;
                    }
                }
                if any_need1 {
                    let mut any_need2 = false;
                    for s in 0..nl {
                        if pidx + 1 < (lane_pairs[s] as usize) && avail[s] < 16 {
                            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
                            avail[s] += 8;
                            if avail[s] < 16 {
                                any_need2 = true;
                            }
                        }
                    }
                    if any_need2 {
                        for s in 0..nl {
                            if pidx + 1 < (lane_pairs[s] as usize) && avail[s] < 16 {
                                push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
                                avail[s] += 8;
                            }
                        }
                    }
                }
            }
        }

        let raw_sz = last_real_len - row_start;
        let aligned_sz = align_up_u64(raw_sz as u64, row_align as u64) as usize;
        payload.resize(row_start + aligned_sz, 0);
        max_block_bytes = max_block_bytes.max(aligned_sz as u32);
    }
    block_offsets.push(payload.len() as u64);
    Ok((payload, block_offsets, max_block_bytes))
}

fn encode_fp8_tans_blocks_with_model(
    codec: Suple002Codec,
    model: &TansModel,
    num_blocks: usize,
    k: u32,
    blocks_raw: &[u8],
) -> Result<(Vec<u8>, Vec<u64>, u32), IngotError> {
    let nl = codec.num_lanes() as usize;

    let w_sm_bytes = ((k as usize) + 1) >> 1;
    let hdr_bytes = (nl * 10 + 7) >> 3;
    let blk_span = (nl as u32) * 4;
    let num_blks = k.div_ceil(blk_span);

    let mut lane_counts = [0u32; 32];
    let mut max_lc = 0usize;
    for (s, lc_slot) in lane_counts.iter_mut().take(nl).enumerate() {
        *lc_slot = lane_elem_count_blk4(k, nl as u32, s as u32);
        max_lc = max_lc.max(*lc_slot as usize);
    }

    let mut payload = Vec::with_capacity(num_blocks * (w_sm_bytes + hdr_bytes + (k as usize) / 3 + 16));
    let mut block_offsets = Vec::with_capacity(num_blocks + 1);
    let mut max_block_bytes = 0u32;

    let mut bws: Vec<BitWriter8> = (0..nl).map(|_| BitWriter8::default()).collect();
    let mut init_states = [0u16; 32];
    let mut lane_sym_nb = vec![0u8; nl * max_lc];

    for b in 0..num_blocks {
        block_offsets.push(payload.len() as u64);
        let w_row = &blocks_raw[b * (k as usize)..(b + 1) * (k as usize)];
        let row_start = payload.len();
        payload.resize(row_start + w_sm_bytes + hdr_bytes, 0);

        let sm_dst = &mut payload[row_start..row_start + w_sm_bytes];
        let mut ki = 0usize;
        while ki < k as usize {
            let b0 = w_row[ki];
            let sm0 = ((b0 >> 4) & 0x08) | (b0 & 0x07);
            let sm1 = if ki + 1 < k as usize {
                let b1 = w_row[ki + 1];
                ((b1 >> 4) & 0x08) | (b1 & 0x07)
            } else {
                0
            };
            sm_dst[ki >> 1] = sm0 | (sm1 << 4);
            ki += 2;
        }

        for s in 0..nl {
            let bw = &mut bws[s];
            bw.reset();
            let lc = lane_counts[s] as usize;
            if lc == 0 {
                init_states[s] = 0;
                bw.put(1, 1);
                bw.finish();
                continue;
            }
            let last_blk = (lc - 1) >> 2;
            let last_j = (lc - 1) & 3;
            let last_k = last_blk * (blk_span as usize) + s * 4 + last_j;
            let last_exp = ((w_row[last_k] >> 3) & 0x0F) as usize;
            let mut state_off = u32::from(model.first_slot[last_exp]);
            lane_sym_nb[s * max_lc + (lc - 1)] = 0;

            for uidx in (0..lc - 1).rev() {
                let blk = uidx >> 2;
                let j = uidx & 3;
                let ki = blk * (blk_span as usize) + s * 4 + j;
                let exp_val = ((w_row[ki] >> 3) & 0x0F) as usize;
                let (next_st, bits, nb) = model.encode_step(state_off, exp_val);
                state_off = next_st;
                bw.put(bits, nb);
                lane_sym_nb[s * max_lc + uidx] = nb as u8;
            }
            init_states[s] = state_off as u16;
            bw.put(1, 1);
            bw.finish();
            bw.bytes.reverse();
        }

        pack_10bit_states(
            &init_states,
            nl,
            &mut payload[row_start + w_sm_bytes..row_start + w_sm_bytes + hdr_bytes],
        );

        let mut pos = [0usize; 32];
        let mut avail = [0u32; 32];
        let mut last_real_len = payload.len();
        let push_byte = |s: usize,
                         pos: &mut [usize; 32],
                         bws: &[BitWriter8],
                         payload: &mut Vec<u8>,
                         last_real_len: &mut usize| {
            if pos[s] < bws[s].bytes.len() {
                payload.push(bws[s].bytes[pos[s]]);
                pos[s] += 1;
                *last_real_len = payload.len();
            } else {
                payload.push(0);
            }
        };

        for s in 0..nl {
            let w0 = if pos[s] < bws[s].bytes.len() {
                let v = bws[s].bytes[pos[s]];
                pos[s] += 1;
                v
            } else {
                1u8
            };
            payload.push(w0);
            last_real_len = payload.len();
            let lead = w0.leading_zeros();
            avail[s] = 7 - lead;
        }
        for (s, av) in avail.iter_mut().enumerate().take(nl) {
            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
            *av += 8;
        }
        for (s, av) in avail.iter_mut().enumerate().take(nl) {
            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
            *av += 8;
        }

        for blk in 0..num_blks {
            for j in 0..4u32 {
                let uidx = (blk * 4 + j) as usize;
                let mut any_need1 = false;
                for s in 0..nl {
                    if uidx + 1 < (lane_counts[s] as usize) {
                        avail[s] -= u32::from(lane_sym_nb[s * max_lc + uidx]);
                        if avail[s] < 16 {
                            any_need1 = true;
                        }
                    }
                }
                if any_need1 {
                    let mut any_need2 = false;
                    for s in 0..nl {
                        if uidx + 1 < (lane_counts[s] as usize) && avail[s] < 16 {
                            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
                            avail[s] += 8;
                            if avail[s] < 16 {
                                any_need2 = true;
                            }
                        }
                    }
                    if any_need2 {
                        for s in 0..nl {
                            if uidx + 1 < (lane_counts[s] as usize) && avail[s] < 16 {
                                push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
                                avail[s] += 8;
                            }
                        }
                    }
                }
            }
        }

        let raw_sz = last_real_len - row_start;
        payload.truncate(last_real_len);
        max_block_bytes = max_block_bytes.max(raw_sz as u32);
    }
    block_offsets.push(payload.len() as u64);
    Ok((payload, block_offsets, max_block_bytes))
}

fn encode_fp8_pairhuff_blocks_with_model(
    codec: Suple002Codec,
    pad_exp: u8,
    cc: &CanonicalCode,
    num_blocks: usize,
    k: u32,
    blocks_raw: &[u8],
) -> Result<(Vec<u8>, Vec<u64>, u32), IngotError> {
    let nl = codec.num_lanes() as usize;

    let w_sm_bytes = ((k as usize) + 1) >> 1;
    let blk_span = (nl as u32) * 4;
    let num_blks = k.div_ceil(blk_span);

    let mut lane_pairs = [0u32; 32];
    let mut max_lp = 0usize;
    for (s, lp_slot) in lane_pairs.iter_mut().take(nl).enumerate() {
        *lp_slot = lane_pair_count_blk4(k, nl as u32, s as u32);
        max_lp = max_lp.max(*lp_slot as usize);
    }

    let mut payload = Vec::with_capacity(num_blocks * (w_sm_bytes + (k as usize) / 3 + 16));
    let mut block_offsets = Vec::with_capacity(num_blocks + 1);
    let mut max_block_bytes = 0u32;

    let mut bws: Vec<BitWriter8> = (0..nl).map(|_| BitWriter8::default()).collect();
    let mut pair_clen = vec![0u8; nl * max_lp];

    for b in 0..num_blocks {
        block_offsets.push(payload.len() as u64);
        let w_row = &blocks_raw[b * (k as usize)..(b + 1) * (k as usize)];
        let row_start = payload.len();
        payload.resize(row_start + w_sm_bytes, 0);

        let sm_dst = &mut payload[row_start..row_start + w_sm_bytes];
        let mut ki = 0usize;
        while ki < k as usize {
            let b0 = w_row[ki];
            let sm0 = ((b0 >> 4) & 0x08) | (b0 & 0x07);
            let sm1 = if ki + 1 < k as usize {
                let b1 = w_row[ki + 1];
                ((b1 >> 4) & 0x08) | (b1 & 0x07)
            } else {
                0
            };
            sm_dst[ki >> 1] = sm0 | (sm1 << 4);
            ki += 2;
        }

        for s in 0..nl {
            let bw = &mut bws[s];
            bw.reset();
            let lp = lane_pairs[s] as usize;
            for pidx in 0..lp {
                let blk = pidx >> 1;
                let p_in_blk = pidx & 1;
                let k0 = blk * (blk_span as usize) + s * 4 + p_in_blk * 2;
                let e0 = ((w_row[k0] >> 3) & 0x0F) as usize;
                let e1 = if k0 + 1 < k as usize {
                    ((w_row[k0 + 1] >> 3) & 0x0F) as usize
                } else {
                    pad_exp as usize
                };
                let psym = (e0 << 4) | e1;
                let l = cc.len[psym];
                bw.put(u32::from(cc.rev_code[psym]), u32::from(l));
                pair_clen[s * max_lp + pidx] = l;
            }
            bw.finish();
        }

        let mut pos = [0usize; 32];
        let mut avail = [0u32; 32];
        let mut last_real_len = payload.len();
        let push_byte = |s: usize,
                         pos: &mut [usize; 32],
                         bws: &[BitWriter8],
                         payload: &mut Vec<u8>,
                         last_real_len: &mut usize| {
            if pos[s] < bws[s].bytes.len() {
                payload.push(bws[s].bytes[pos[s]]);
                pos[s] += 1;
                *last_real_len = payload.len();
            } else {
                payload.push(0);
            }
        };

        for (s, av) in avail.iter_mut().enumerate().take(nl) {
            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
            *av = 8;
        }
        for (s, av) in avail.iter_mut().enumerate().take(nl) {
            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
            *av = 16;
        }

        for blk in 0..num_blks {
            for p_in_blk in 0..2u32 {
                let pidx = (blk * 2 + p_in_blk) as usize;
                let mut any_need1 = false;
                for s in 0..nl {
                    if pidx < (lane_pairs[s] as usize) {
                        avail[s] -= u32::from(pair_clen[s * max_lp + pidx]);
                        if pidx + 1 < (lane_pairs[s] as usize) && avail[s] < 16 {
                            any_need1 = true;
                        }
                    }
                }
                if any_need1 {
                    let mut any_need2 = false;
                    for s in 0..nl {
                        if pidx + 1 < (lane_pairs[s] as usize) && avail[s] < 16 {
                            push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
                            avail[s] += 8;
                            if avail[s] < 16 {
                                any_need2 = true;
                            }
                        }
                    }
                    if any_need2 {
                        for s in 0..nl {
                            if pidx + 1 < (lane_pairs[s] as usize) && avail[s] < 16 {
                                push_byte(s, &mut pos, &bws, &mut payload, &mut last_real_len);
                                avail[s] += 8;
                            }
                        }
                    }
                }
            }
        }

        let raw_sz = last_real_len - row_start;
        payload.truncate(last_real_len);
        max_block_bytes = max_block_bytes.max(raw_sz as u32);
    }
    block_offsets.push(payload.len() as u64);
    Ok((payload, block_offsets, max_block_bytes))
}

/// Bit-exact CPU decoder for a single `SUPLE002` block into `dst`.
///
/// - For `Raw`: copies exact `dst.len()` bytes.
/// - For BF16 codecs: `dst.len()` must equal `block_elems * 2`.
/// - For FP8 codecs: `dst.len()` must equal `block_elems`.
pub fn decode_suple002_block(
    codec: Suple002Codec,
    lut: &Suple002Lut,
    block_elems: u32,
    compressed: &[u8],
    dst: &mut [u8],
) -> Result<(), IngotError> {
    if block_elems == 0 {
        return Err(IngotError::ContractValidation(
            "SUPLE002 decode block_elems must be > 0".to_string(),
        ));
    }
    match codec {
        Suple002Codec::Raw => {
            if compressed.len() < dst.len() {
                return Err(IngotError::ContractValidation(format!(
                    "SUPLE002 Raw block truncated ({} < {} bytes)",
                    compressed.len(),
                    dst.len()
                )));
            }
            dst.copy_from_slice(&compressed[..dst.len()]);
            Ok(())
        }
        Suple002Codec::Bf16Tans4L | Suple002Codec::Bf16Tans8L => {
            let Suple002Lut::TansU32(tans_lut) = lut else {
                return Err(IngotError::ContractValidation(
                    "SUPLE002 BF16 tANS requires TansU32 LUT".to_string(),
                ));
            };
            decode_bf16_tans_block(codec.num_lanes() as usize, tans_lut, block_elems, compressed, dst)
        }
        Suple002Codec::Bf16PairHuff4L | Suple002Codec::Bf16PairHuff32L => {
            let Suple002Lut::Bf16PairHuffU32(ph_lut) = lut else {
                return Err(IngotError::ContractValidation(
                    "SUPLE002 BF16 PairHuff requires Bf16PairHuffU32 LUT".to_string(),
                ));
            };
            decode_bf16_pairhuff_block(
                codec.num_lanes() as usize,
                ph_lut,
                block_elems,
                compressed,
                dst,
            )
        }
        Suple002Codec::Fp8Tans4L => {
            let Suple002Lut::TansU32(tans_lut) = lut else {
                return Err(IngotError::ContractValidation(
                    "SUPLE002 FP8 tANS requires TansU32 LUT".to_string(),
                ));
            };
            decode_fp8_tans_block(codec.num_lanes() as usize, tans_lut, block_elems, compressed, dst)
        }
        Suple002Codec::Fp8PairHuff1L
        | Suple002Codec::Fp8PairHuff4L
        | Suple002Codec::Fp8PairHuff32L => {
            let Suple002Lut::Fp8PairHuffU16(ph_lut) = lut else {
                return Err(IngotError::ContractValidation(
                    "SUPLE002 FP8 PairHuff requires Fp8PairHuffU16 LUT".to_string(),
                ));
            };
            decode_fp8_pairhuff_block(
                codec.num_lanes() as usize,
                ph_lut,
                block_elems,
                compressed,
                dst,
            )
        }
    }
}

#[inline]
fn read_bf16_sm(sm_ptr: &[u8], full4: usize, k: usize) -> u8 {
    if k < full4 {
        let grp = k & !3;
        let rem = k & 3;
        let src_rem = match rem {
            1 => 2,
            2 => 1,
            _ => rem,
        };
        sm_ptr[grp + src_rem]
    } else {
        sm_ptr[k]
    }
}

#[inline]
fn write_bf16_le(dst: &mut [u8], k: usize, sm: u8, exp_v: u32) {
    let bf16: u16 = (((u16::from(sm)) & 0x80) << 8) | ((exp_v as u16) << 7) | u16::from(sm & 0x7F);
    let bytes = bf16.to_le_bytes();
    dst[k * 2] = bytes[0];
    dst[k * 2 + 1] = bytes[1];
}

fn decode_bf16_tans_block(
    nl: usize,
    tans_lut: &[u32],
    k: u32,
    compressed: &[u8],
    dst: &mut [u8],
) -> Result<(), IngotError> {
    let k_usize = k as usize;
    let expected_dst = k_usize.checked_mul(2).ok_or_else(|| {
        IngotError::ContractValidation("SUPLE002 BF16 decode dst size overflow".to_string())
    })?;
    if dst.len() != expected_dst {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 BF16 decode dst len {} != {expected_dst}",
            dst.len()
        )));
    }
    let w_sm_bytes = align_up_u32_to_usize(k, 4)?;
    let hdr_bytes = (nl * 10 + 7) >> 3;
    if compressed.len() < w_sm_bytes + hdr_bytes + nl {
        return Err(IngotError::ContractValidation(
            "SUPLE002 BF16 tANS block truncated".to_string(),
        ));
    }
    let sm_ptr = &compressed[..w_sm_bytes];
    let hdr = &compressed[w_sm_bytes..w_sm_bytes + hdr_bytes];
    let stream = &compressed[w_sm_bytes + hdr_bytes..];

    let blk_span = nl * 4;
    let num_blks = k_usize.div_ceil(blk_span);
    let full4 = k_usize & !3;

    let mut st = [0usize; 32];
    let mut b = [0u32; 32];
    let mut avail = [0u32; 32];
    let mut lc = [0usize; 32];

    for s in 0..nl {
        st[s] = unpack_10bit_state(hdr, s)?;
        lc[s] = lane_elem_count_blk4(k, nl as u32, s as u32) as usize;
        let w0 = stream[s];
        if w0 == 0 {
            return Err(IngotError::ContractValidation(
                "SUPLE002 BF16 tANS corrupt sentinel byte (w0 == 0)".to_string(),
            ));
        }
        let mut c1 = nl + s;
        let w1 = u32::from(read_stream_byte(stream, &mut c1)?);
        let mut c2 = 2 * nl + s;
        let w2 = u32::from(read_stream_byte(stream, &mut c2)?);
        let lead = w0.leading_zeros();
        avail[s] = 7 - lead;
        b[s] = (u32::from(w0) << (24 + lead)) << 1;
        b[s] |= w1 << (24 - avail[s]);
        avail[s] += 8;
        b[s] |= w2 << (24 - avail[s]);
        avail[s] += 8;
    }
    let mut cursor = 3 * nl;

    for blk in 0..num_blks {
        for j in 0..4usize {
            let uidx = blk * 4 + j;
            let mut exp_v = [0u32; 32];
            let mut is_esc = [false; 32];
            let mut any_esc = false;

            for s in 0..nl {
                if uidx < lc[s] {
                    let e = tans_lut[st[s]];
                    exp_v[s] = (e >> 16) & 0xFF;
                    is_esc[s] = (e & 0x8000_0000) != 0;
                    if is_esc[s] {
                        any_esc = true;
                    }
                    if uidx + 1 < lc[s] {
                        let nb = (e >> 10) & 0x3F;
                        if avail[s] < nb {
                            return Err(IngotError::ContractValidation(
                                "SUPLE002 BF16 tANS bit-buffer underflow".to_string(),
                            ));
                        }
                        let bits = if nb == 0 { 0 } else { b[s] >> (32 - nb) };
                        b[s] = b[s].wrapping_shl(nb);
                        avail[s] -= nb;
                        st[s] = ((e & PLE_TANS_MASK) + bits) as usize;
                    }
                }
            }
            if any_esc {
                for s in 0..nl {
                    if uidx < lc[s] && is_esc[s] {
                        if avail[s] < 8 {
                            let byte = u32::from(read_stream_byte(stream, &mut cursor)?);
                            b[s] |= byte << (24 - avail[s]);
                            avail[s] += 8;
                        }
                        exp_v[s] = b[s] >> 24;
                        b[s] <<= 8;
                        avail[s] -= 8;
                    }
                }
            }
            for s in 0..nl {
                if uidx < lc[s] {
                    let ki = blk * blk_span + s * 4 + j;
                    let sm = read_bf16_sm(sm_ptr, full4, ki);
                    write_bf16_le(dst, ki, sm, exp_v[s]);
                }
            }
            let mut any_need1 = false;
            for s in 0..nl {
                if uidx + 1 < lc[s] && avail[s] < 16 {
                    any_need1 = true;
                }
            }
            if any_need1 {
                let mut any_need2 = false;
                for s in 0..nl {
                    if uidx + 1 < lc[s] && avail[s] < 16 {
                        let byte = u32::from(read_stream_byte(stream, &mut cursor)?);
                        b[s] |= byte << (24 - avail[s]);
                        avail[s] += 8;
                        if avail[s] < 16 {
                            any_need2 = true;
                        }
                    }
                }
                if any_need2 {
                    for s in 0..nl {
                        if uidx + 1 < lc[s] && avail[s] < 16 {
                            let byte = u32::from(read_stream_byte(stream, &mut cursor)?);
                            b[s] |= byte << (24 - avail[s]);
                            avail[s] += 8;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn decode_bf16_pairhuff_block(
    nl: usize,
    ph_lut: &[u32],
    k: u32,
    compressed: &[u8],
    dst: &mut [u8],
) -> Result<(), IngotError> {
    let k_usize = k as usize;
    let expected_dst = k_usize.checked_mul(2).ok_or_else(|| {
        IngotError::ContractValidation(
            "SUPLE002 BF16 PairHuff decode dst size overflow".to_string(),
        )
    })?;
    if dst.len() != expected_dst {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 BF16 PairHuff decode dst len {} != {expected_dst}",
            dst.len()
        )));
    }
    let w_sm_bytes = align_up_u32_to_usize(k, 4)?;
    if compressed.len() < w_sm_bytes + 1 {
        return Err(IngotError::ContractValidation(
            "SUPLE002 BF16 PairHuff block truncated".to_string(),
        ));
    }
    let sm_ptr = &compressed[..w_sm_bytes];
    let stream = &compressed[w_sm_bytes..];
    let blk_span = nl * 4;
    let num_blks = k_usize.div_ceil(blk_span);
    let full4 = k_usize & !3;

    let mut b = [0u32; 32];
    let mut avail = [0u32; 32];
    let mut lp = [0usize; 32];
    for s in 0..nl {
        lp[s] = lane_pair_count_blk4(k, nl as u32, s as u32) as usize;
        let mut c0 = s;
        let mut c1 = nl + s;
        let lo = u32::from(read_stream_byte(stream, &mut c0)?);
        let hi = u32::from(read_stream_byte(stream, &mut c1)?);
        b[s] = lo | (hi << 8);
        avail[s] = 16;
    }
    let mut cursor = 2 * nl;

    for blk in 0..num_blks {
        for p_in_blk in 0..2usize {
            let pidx = blk * 2 + p_in_blk;
            let mut entry = [0u32; 32];
            let mut is_esc = [false; 32];
            let mut any_esc = false;

            for s in 0..nl {
                if pidx < lp[s] {
                    entry[s] = ph_lut[(b[s] & PLE_PAIRHUFF_LUT_MASK) as usize];
                    let clen = entry[s] & 0xF;
                    if avail[s] < clen {
                        return Err(IngotError::ContractValidation(
                            "SUPLE002 BF16 PairHuff bit-buffer underflow".to_string(),
                        ));
                    }
                    b[s] >>= clen;
                    avail[s] -= clen;
                    is_esc[s] = (entry[s] & 0x8000_0000) != 0;
                    if is_esc[s] {
                        any_esc = true;
                    }
                }
            }
            if any_esc {
                for _pass in 0..2 {
                    let mut any_need = false;
                    for s in 0..nl {
                        if pidx < lp[s] && is_esc[s] && avail[s] < 16 {
                            any_need = true;
                        }
                    }
                    if !any_need {
                        break;
                    }
                    for s in 0..nl {
                        if pidx < lp[s] && is_esc[s] && avail[s] < 16 {
                            let byte = u32::from(read_stream_byte(stream, &mut cursor)?);
                            b[s] |= byte << avail[s];
                            avail[s] += 8;
                        }
                    }
                }
                for s in 0..nl {
                    if pidx < lp[s] && is_esc[s] {
                        if avail[s] < 16 {
                            return Err(IngotError::ContractValidation(
                                "SUPLE002 BF16 PairHuff escape underflow".to_string(),
                            ));
                        }
                        let raw16 = b[s] & 0xFFFF;
                        b[s] >>= 16;
                        avail[s] -= 16;
                        entry[s] = ((raw16 & 0xFF) << 7) | ((raw16 & 0xFF00) << 15);
                    }
                }
            }
            for s in 0..nl {
                if pidx < lp[s] {
                    let k0 = blk * blk_span + s * 4 + p_in_blk * 2;
                    let e0 = (entry[s] >> 7) & 0xFF;
                    let e1 = (entry[s] >> 23) & 0xFF;
                    let sm0 = read_bf16_sm(sm_ptr, full4, k0);
                    write_bf16_le(dst, k0, sm0, e0);
                    if k0 + 1 < k_usize {
                        let sm1 = read_bf16_sm(sm_ptr, full4, k0 + 1);
                        write_bf16_le(dst, k0 + 1, sm1, e1);
                    }
                }
            }
            let mut any_need1 = false;
            for s in 0..nl {
                if pidx + 1 < lp[s] && avail[s] < 16 {
                    any_need1 = true;
                }
            }
            if any_need1 {
                let mut any_need2 = false;
                for s in 0..nl {
                    if pidx + 1 < lp[s] && avail[s] < 16 {
                        let byte = u32::from(read_stream_byte(stream, &mut cursor)?);
                        b[s] |= byte << avail[s];
                        avail[s] += 8;
                        if avail[s] < 16 {
                            any_need2 = true;
                        }
                    }
                }
                if any_need2 {
                    for s in 0..nl {
                        if pidx + 1 < lp[s] && avail[s] < 16 {
                            let byte = u32::from(read_stream_byte(stream, &mut cursor)?);
                            b[s] |= byte << avail[s];
                            avail[s] += 8;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn decode_fp8_tans_block(
    nl: usize,
    tans_lut: &[u32],
    k: u32,
    compressed: &[u8],
    dst: &mut [u8],
) -> Result<(), IngotError> {
    let k_usize = k as usize;
    if dst.len() != k_usize {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 FP8 tANS decode dst len {} != {k_usize}",
            dst.len()
        )));
    }
    let w_sm_bytes = (k_usize + 1) >> 1;
    let hdr_bytes = (nl * 10 + 7) >> 3;
    if compressed.len() < w_sm_bytes + hdr_bytes + nl {
        return Err(IngotError::ContractValidation(
            "SUPLE002 FP8 tANS block truncated".to_string(),
        ));
    }
    let sm_ptr = &compressed[..w_sm_bytes];
    let hdr = &compressed[w_sm_bytes..w_sm_bytes + hdr_bytes];
    let stream = &compressed[w_sm_bytes + hdr_bytes..];
    let blk_span = nl * 4;
    let num_blks = k_usize.div_ceil(blk_span);

    let mut st = [0usize; 32];
    let mut b = [0u32; 32];
    let mut avail = [0u32; 32];
    let mut lc = [0usize; 32];

    for s in 0..nl {
        st[s] = unpack_10bit_state(hdr, s)?;
        lc[s] = lane_elem_count_blk4(k, nl as u32, s as u32) as usize;
        let w0 = stream[s];
        if w0 == 0 {
            return Err(IngotError::ContractValidation(
                "SUPLE002 FP8 tANS corrupt sentinel byte (w0 == 0)".to_string(),
            ));
        }
        let mut c1 = nl + s;
        let w1 = u32::from(read_stream_byte(stream, &mut c1)?);
        let mut c2 = 2 * nl + s;
        let w2 = u32::from(read_stream_byte(stream, &mut c2)?);
        let lead = w0.leading_zeros();
        avail[s] = 7 - lead;
        b[s] = (u32::from(w0) << (24 + lead)) << 1;
        b[s] |= w1 << (24 - avail[s]);
        avail[s] += 8;
        b[s] |= w2 << (24 - avail[s]);
        avail[s] += 8;
    }
    let mut cursor = 3 * nl;

    for blk in 0..num_blks {
        for j in 0..4usize {
            let uidx = blk * 4 + j;
            let mut any_need1 = false;
            for s in 0..nl {
                if uidx < lc[s] {
                    let e = tans_lut[st[s]];
                    let exp_v = ((e >> 16) & 0x0F) as u8;
                    let ki = blk * blk_span + s * 4 + j;
                    let sm_byte = sm_ptr[ki >> 1];
                    let sm4 = if (ki & 1) != 0 {
                        (sm_byte >> 4) & 0x0F
                    } else {
                        sm_byte & 0x0F
                    };
                    dst[ki] = ((sm4 & 0x08) << 4) | (exp_v << 3) | (sm4 & 0x07);
                    if uidx + 1 < lc[s] {
                        let nb = (e >> 10) & 0x3F;
                        if avail[s] < nb {
                            return Err(IngotError::ContractValidation(
                                "SUPLE002 FP8 tANS bit-buffer underflow".to_string(),
                            ));
                        }
                        let bits = if nb == 0 { 0 } else { b[s] >> (32 - nb) };
                        b[s] = b[s].wrapping_shl(nb);
                        avail[s] -= nb;
                        st[s] = ((e & PLE_TANS_MASK) + bits) as usize;
                        if avail[s] < 16 {
                            any_need1 = true;
                        }
                    }
                }
            }
            if any_need1 {
                let mut any_need2 = false;
                for s in 0..nl {
                    if uidx + 1 < lc[s] && avail[s] < 16 {
                        let byte = u32::from(read_stream_byte(stream, &mut cursor)?);
                        b[s] |= byte << (24 - avail[s]);
                        avail[s] += 8;
                        if avail[s] < 16 {
                            any_need2 = true;
                        }
                    }
                }
                if any_need2 {
                    for s in 0..nl {
                        if uidx + 1 < lc[s] && avail[s] < 16 {
                            let byte = u32::from(read_stream_byte(stream, &mut cursor)?);
                            b[s] |= byte << (24 - avail[s]);
                            avail[s] += 8;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn decode_fp8_pairhuff_block(
    nl: usize,
    ph_lut: &[u16],
    k: u32,
    compressed: &[u8],
    dst: &mut [u8],
) -> Result<(), IngotError> {
    let k_usize = k as usize;
    if dst.len() != k_usize {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 FP8 PairHuff decode dst len {} != {k_usize}",
            dst.len()
        )));
    }
    let w_sm_bytes = (k_usize + 1) >> 1;
    if compressed.len() < w_sm_bytes + 1 {
        return Err(IngotError::ContractValidation(
            "SUPLE002 FP8 PairHuff block truncated".to_string(),
        ));
    }
    let sm_ptr = &compressed[..w_sm_bytes];
    let stream = &compressed[w_sm_bytes..];
    let blk_span = nl * 4;
    let num_blks = k_usize.div_ceil(blk_span);

    let mut b = [0u32; 32];
    let mut avail = [0u32; 32];
    let mut lp = [0usize; 32];
    for s in 0..nl {
        lp[s] = lane_pair_count_blk4(k, nl as u32, s as u32) as usize;
        let mut c0 = s;
        let mut c1 = nl + s;
        let lo = u32::from(read_stream_byte(stream, &mut c0)?);
        let hi = u32::from(read_stream_byte(stream, &mut c1)?);
        b[s] = lo | (hi << 8);
        avail[s] = 16;
    }
    let mut cursor = 2 * nl;

    for blk in 0..num_blks {
        for p_in_blk in 0..2usize {
            let pidx = blk * 2 + p_in_blk;
            let mut any_need1 = false;
            for s in 0..nl {
                if pidx < lp[s] {
                    let entry = u32::from(ph_lut[(b[s] & PLE_PAIRHUFF_LUT_MASK) as usize]);
                    let clen = (entry >> 7) & 0x0F;
                    if avail[s] < clen {
                        return Err(IngotError::ContractValidation(
                            "SUPLE002 FP8 PairHuff bit-buffer underflow".to_string(),
                        ));
                    }
                    b[s] >>= clen;
                    avail[s] -= clen;

                    let k0 = blk * blk_span + s * 4 + p_in_blk * 2;
                    let sm_w = u32::from(sm_ptr[k0 >> 1]);
                    let sm_exp0 = ((sm_w & 0x08) << 4) | (sm_w & 0x07);
                    let sm_exp1 = ((sm_w & 0x80) << 8) | ((sm_w & 0x70) << 4);
                    let fp8_pair = sm_exp0 | sm_exp1 | (entry & 0x7878);
                    dst[k0] = (fp8_pair & 0xFF) as u8;
                    if k0 + 1 < k_usize {
                        dst[k0 + 1] = ((fp8_pair >> 8) & 0xFF) as u8;
                    }
                    if pidx + 1 < lp[s] && avail[s] < 16 {
                        any_need1 = true;
                    }
                }
            }
            if any_need1 {
                let mut any_need2 = false;
                for s in 0..nl {
                    if pidx + 1 < lp[s] && avail[s] < 16 {
                        let byte = u32::from(read_stream_byte(stream, &mut cursor)?);
                        b[s] |= byte << avail[s];
                        avail[s] += 8;
                        if avail[s] < 16 {
                            any_need2 = true;
                        }
                    }
                }
                if any_need2 {
                    for s in 0..nl {
                        if pidx + 1 < lp[s] && avail[s] < 16 {
                            let byte = u32::from(read_stream_byte(stream, &mut cursor)?);
                            b[s] |= byte << avail[s];
                            avail[s] += 8;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
