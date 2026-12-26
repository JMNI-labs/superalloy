//! Asset digest-verified pure-Rust tokenizer loader (HuggingFace `tokenizer.json` + byte-exact
//! fallback table) with zero Python or C++ dependencies.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use serde::Deserialize;
use superalloy_ingot::{sha256_bytes, AuthorizedCore};

use crate::error::ForgeError;

/// Normalizer operation parsed from HuggingFace `tokenizer.json` (H10).
#[derive(Debug, Clone)]
enum NormalizerOp {
    Replace { pattern: String, content: String },
    Prepend(String),
}

/// Metaspace / SentencePiece configuration parsed from `tokenizer.json` (H10).
#[derive(Debug, Clone)]
struct MetaspaceConfig {
    replacement: char,
    prepend_first: bool,
    prepend_always: bool,
}

/// Compact integer-indexed BPE merge table built once at tokenizer load time so `encode_bpe`
/// runs with zero per-pair `String` allocations and O(1) byte-level symbol lookup.
#[derive(Debug, Clone)]
struct BpeFastTable {
    sym_to_token: Vec<Option<u32>>,
    sym_is_added: Vec<bool>,
    /// Populated only for symbols that cannot be emitted directly (missing token ID or added token).
    sym_fallback_bytes: Vec<Vec<u8>>,
    char_to_sym: HashMap<char, u32>,
    byte_level_sym: [Option<u32>; 256],
    /// Packed `((sym_a as u64) << 32) | (sym_b as u64)` -> `(rank, merged_sym)`.
    merges: HashMap<u64, (u32, u32)>,
}

impl Default for BpeFastTable {
    fn default() -> Self {
        Self {
            sym_to_token: Vec::new(),
            sym_is_added: Vec::new(),
            sym_fallback_bytes: Vec::new(),
            char_to_sym: HashMap::new(),
            byte_level_sym: [None; 256],
            merges: HashMap::new(),
        }
    }
}

/// Verified native tokenizer used by `forge`'s frontend and grammar engine.
#[derive(Debug, Clone)]
pub struct NativeTokenizer {
    vocab_size: usize,
    token_to_id: HashMap<String, u32>,
    id_to_bytes: Vec<Vec<u8>>,
    /// Ordered BPE merge pairs `(a, b) -> rank` when loaded from a BPE `tokenizer.json`.
    bpe_ranks: HashMap<(String, String), usize>,
    /// Pre-indexed integer BPE table matching `bpe_ranks` 1:1.
    bpe_fast: BpeFastTable,
    /// Non-empty `added_tokens` sorted by descending byte length for longest-match-first splitting.
    added_tokens_sorted: Vec<(String, u32)>,
    /// Set of token IDs declared in `added_tokens` (excluded during ordinary non-special encoding).
    added_token_ids: HashSet<u32>,
    /// Fast O(1) first-byte filter indicating whether any entry in `added_tokens_sorted` starts with `b`.
    added_first_byte: [bool; 256],
    byte_level: bool,
    ignore_merges: bool,
    case_aware_split: bool,
    use_contractions: bool,
    punct_trailing_slash: bool,
    metaspace: Option<MetaspaceConfig>,
    normalizers: Vec<NormalizerOp>,
    max_digit_run: usize,
    eos_token_ids: Vec<u32>,
    unk_token_id: Option<u32>,
    /// Lookup from single byte `0..=255` to token ID for lossless byte fallback (`<0xNN>` or ByteLevel).
    byte_fallback_ids: [Option<u32>; 256],
}

#[derive(Debug, Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    #[serde(default)]
    model: Option<HfModel>,
    #[serde(default)]
    normalizer: Option<serde_json::Value>,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
    #[serde(default)]
    decoder: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
}

#[derive(Debug, Deserialize)]
struct HfModel {
    #[serde(default)]
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<serde_json::Value>,
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    ignore_merges: bool,
}

impl NativeTokenizer {
    /// Load and SHA-256 verify the tokenizer asset from an [`AuthorizedCore`], falling back to
    /// a deterministic byte-level vocabulary matching `VocabContract.vocabulary` if no
    /// `tokenizer.json` asset is bundled (e.g., synthetic minimal cores).
    pub fn from_authorized_core(
        authorized: &AuthorizedCore,
        vocab_size: usize,
        eos_token_ids: Vec<u32>,
    ) -> Result<Self, ForgeError> {
        let asset = authorized
            .core_body()
            .assets
            .iter()
            .find(|a| a.name == "tokenizer.json" || a.name.ends_with("/tokenizer.json"));

        if let Some(a) = asset {
            let bytes = read_verified_asset(authorized, a)?;
            return Self::from_tokenizer_json(&bytes, vocab_size, eos_token_ids);
        }

        Ok(Self::byte_fallback(vocab_size.max(260), eos_token_ids))
    }

    /// Construct a deterministic byte-level tokenizer (`id 0..255` = raw bytes, `256+` = specials).
    pub fn byte_fallback(vocab_size: usize, eos_token_ids: Vec<u32>) -> Self {
        let size = vocab_size.max(260);
        let mut id_to_bytes = vec![Vec::new(); size];
        let mut token_to_id = HashMap::new();
        let mut byte_fallback_ids = [None; 256];
        for b in 0..=255u8 {
            id_to_bytes[b as usize] = vec![b];
            byte_fallback_ids[b as usize] = Some(u32::from(b));
            if b.is_ascii() {
                token_to_id.insert((b as char).to_string(), u32::from(b));
            }
        }
        Self {
            vocab_size: size,
            token_to_id,
            id_to_bytes,
            bpe_ranks: HashMap::new(),
            bpe_fast: BpeFastTable::default(),
            added_tokens_sorted: Vec::new(),
            added_token_ids: HashSet::new(),
            added_first_byte: [false; 256],
            byte_level: false,
            ignore_merges: false,
            case_aware_split: false,
            use_contractions: true,
            punct_trailing_slash: false,
            metaspace: None,
            normalizers: Vec::new(),
            max_digit_run: 1,
            eos_token_ids,
            unk_token_id: None,
            byte_fallback_ids,
        }
    }

    /// Construct a tokenizer with explicit `(id, bytes)` entries (ideal for tests & custom vocabs).
    pub fn from_byte_table(
        vocab_size: usize,
        entries: &[(u32, &[u8])],
        eos_token_ids: Vec<u32>,
    ) -> Self {
        let mut tok = Self::byte_fallback(vocab_size, eos_token_ids);
        for &(id, bytes) in entries {
            let idx = id as usize;
            if idx < tok.id_to_bytes.len() {
                tok.id_to_bytes[idx] = bytes.to_vec();
                if let Ok(s) = std::str::from_utf8(bytes) {
                    tok.token_to_id.insert(s.to_string(), id);
                }
                if bytes.len() == 1 {
                    tok.byte_fallback_ids[bytes[0] as usize] = Some(id);
                }
            }
        }
        tok
    }

    /// Parse a HuggingFace `tokenizer.json` document into a native byte-exact tokenizer.
    pub fn from_tokenizer_json(
        json_bytes: &[u8],
        contract_vocab_size: usize,
        eos_token_ids: Vec<u32>,
    ) -> Result<Self, ForgeError> {
        let parsed: HfTokenizerJson = serde_json::from_slice(json_bytes).map_err(|e| {
            ForgeError::Frontend(format!("failed to parse tokenizer.json: {e}"))
        })?;

        let pre_tok_str = parsed
            .pre_tokenizer
            .as_ref()
            .map(|v| v.to_string())
            .unwrap_or_default();
        let byte_level = pre_tok_str.contains("ByteLevel");
        let split_regexes = parse_split_regexes(parsed.pre_tokenizer.as_ref());
        let max_digit_run = if split_regexes.iter().any(|r| r.contains("{1,3}"))
            || pre_tok_str.contains("{1,3}")
        {
            3
        } else {
            1
        };
        let case_aware_split = split_regexes
            .iter()
            .any(|r| r.contains(r"\p{Lu}") && r.contains(r"\p{Ll}"));
        let use_contractions = if case_aware_split {
            split_regexes
                .iter()
                .any(|r| r.contains("'s|") || r.contains("(?i:'s"))
        } else {
            true
        };
        let punct_trailing_slash = split_regexes.iter().any(|r| r.contains(r"[\r\n/]*"));
        let ignore_merges = parsed.model.as_ref().is_some_and(|m| m.ignore_merges);
        let normalizers = parse_normalizers(parsed.normalizer.as_ref());
        let metaspace = parse_metaspace(
            parsed.pre_tokenizer.as_ref(),
            parsed.decoder.as_ref(),
            &normalizers,
        );
        let metaspace_char = metaspace.as_ref().map(|m| m.replacement);

        let mut max_id = contract_vocab_size;
        if let Some(m) = &parsed.model {
            for &id in m.vocab.values() {
                max_id = max_id.max(id as usize + 1);
            }
        }
        for at in &parsed.added_tokens {
            max_id = max_id.max(at.id as usize + 1);
        }

        let mut id_to_bytes = vec![Vec::new(); max_id];
        let mut token_to_id = HashMap::new();
        let mut byte_fallback_ids = [None; 256];
        let byte_encode = byte_level_encode_map();
        let byte_decode = byte_level_decode_map();
        let added_token_ids: HashSet<u32> = parsed.added_tokens.iter().map(|at| at.id).collect();

        if let Some(m) = &parsed.model {
            for (tok_str, &id) in &m.vocab {
                let raw = if let Some(b) = parse_hex_byte_token(tok_str) {
                    // SentencePiece `<0xNN>` ByteFallback token (H10).
                    byte_fallback_ids[b as usize] = Some(id);
                    vec![b]
                } else if byte_level {
                    decode_byte_level(tok_str, &byte_decode)
                } else if let Some(rep) = metaspace_char {
                    tok_str.replace(rep, " ").into_bytes()
                } else {
                    tok_str.as_bytes().to_vec()
                };
                if raw.len() == 1
                    && !added_token_ids.contains(&id)
                    && byte_fallback_ids[raw[0] as usize].is_none()
                {
                    byte_fallback_ids[raw[0] as usize] = Some(id);
                }
                id_to_bytes[id as usize] = raw;
                token_to_id.insert(tok_str.clone(), id);
            }
        }
        let mut added_tokens_sorted: Vec<(String, u32)> = Vec::new();
        let mut added_first_byte = [false; 256];
        for at in &parsed.added_tokens {
            id_to_bytes[at.id as usize] = at.content.as_bytes().to_vec();
            token_to_id.insert(at.content.clone(), at.id);
            if !at.content.is_empty() {
                added_first_byte[at.content.as_bytes()[0] as usize] = true;
                added_tokens_sorted.push((at.content.clone(), at.id));
            }
        }
        added_tokens_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let unk_token_id = parsed
            .model
            .as_ref()
            .and_then(|m| m.unk_token.as_deref())
            .and_then(|u| token_to_id.get(u).copied())
            .or_else(|| token_to_id.get("<unk>").copied())
            .or_else(|| token_to_id.get("[UNK]").copied());

        let mut bpe_ranks = HashMap::new();
        if let Some(m) = &parsed.model {
            for (rank, entry) in m.merges.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(arr) = entry.as_array() {
                    if arr.len() == 2 {
                        if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                            bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        let bpe_fast = if !bpe_ranks.is_empty() {
            build_bpe_fast_table(
                &token_to_id,
                &added_token_ids,
                &bpe_ranks,
                byte_level,
                byte_encode,
                byte_decode,
            )
        } else {
            BpeFastTable::default()
        };

        Ok(Self {
            vocab_size: max_id,
            token_to_id,
            id_to_bytes,
            bpe_ranks,
            bpe_fast,
            added_tokens_sorted,
            added_token_ids,
            added_first_byte,
            byte_level,
            ignore_merges,
            case_aware_split,
            use_contractions,
            punct_trailing_slash,
            metaspace,
            normalizers,
            max_digit_run,
            eos_token_ids,
            unk_token_id,
            byte_fallback_ids,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Return the unique token ID if `marker` encodes to a single token that decodes back
    /// identically to `marker` (used to gate single-token reasoning and TML control delimiters).
    pub fn single_token_id(&self, marker: &str) -> Option<u32> {
        if marker.is_empty() {
            return None;
        }
        let ids = self.encode(marker);
        if ids.len() == 1 && self.decode_token_bytes(ids[0]) == marker.as_bytes() {
            return Some(ids[0]);
        }
        if let Some(&id) = self.token_to_id.get(marker) {
            if self.decode_token_bytes(id) == marker.as_bytes() {
                return Some(id);
            }
        }
        None
    }

    /// Byte representation of `token_id`, empty if out of range.
    #[inline]
    pub fn decode_token_bytes(&self, token_id: u32) -> &[u8] {
        self.id_to_bytes
            .get(token_id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Decode a sequence of token IDs into a UTF-8 string (lossy only on invalid final bytes).
    pub fn decode_tokens(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in tokens {
            bytes.extend_from_slice(self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Encode UTF-8 text into token IDs (added-token splitting, ByteLevel pre-tokenization,
    /// BPE merges, and lossless byte fallback).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_first_flag(text, true)
    }

    /// Encode UTF-8 text recognizing all declared added/special tokens (alias for [`Self::encode`]).
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        self.encode_with_first_flag(text, true)
    }

    /// Encode UTF-8 text strictly as ordinary text without matching added/special tokens,
    /// preventing special-token injection from untrusted user content.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        self.encode_ordinary_with_first_flag(text, true)
    }

    /// Encode UTF-8 text strictly as ordinary text with explicit first-segment flag for
    /// segmented template rendering.
    pub fn encode_ordinary_with_first_flag(&self, text: &str, is_first_seg: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        self.encode_segment(text, is_first_seg, false, &mut out);
        out
    }

    /// Encode a continuation suffix after an already-encoded prefix (`is_first_segment = false`),
    /// preventing `Prepend` / `Metaspace(prepend_scheme="first")` normalizers from injecting a
    /// duplicate leading marker mid-prompt.
    pub fn encode_continuation(&self, suffix: &str) -> Vec<u32> {
        self.encode_with_first_flag(suffix, false)
    }

    /// True when splitting `full_text` into `(prefix, suffix)` sits on a guaranteed non-merging
    /// added/special-token boundary such that `prefix_tokens + encode_continuation(suffix)` is
    /// guaranteed bit-identical to `encode(full_text)`.
    pub fn is_non_merging_boundary(
        &self,
        prefix: &str,
        prefix_tokens: &[u32],
        suffix: &str,
    ) -> bool {
        if prefix.is_empty() || self.added_tokens_sorted.is_empty() {
            return false;
        }
        if self.added_token_straddles(prefix, suffix) {
            return false;
        }
        let ends_on_added = prefix_tokens.last().is_some_and(|&last_id| {
            self.added_tokens_sorted
                .iter()
                .any(|(tok, id)| *id == last_id && prefix.ends_with(tok.as_str()))
        });
        if ends_on_added {
            return true;
        }
        self.starts_with_added_token(suffix)
    }

    fn starts_with_added_token(&self, text: &str) -> bool {
        let Some(&first) = text.as_bytes().first() else {
            return false;
        };
        if !self.added_first_byte[first as usize] {
            return false;
        }
        self.added_tokens_sorted
            .iter()
            .any(|(tok, _)| text.starts_with(tok.as_str()))
    }

    fn added_token_straddles(&self, prefix: &str, suffix: &str) -> bool {
        let Some(&first_suffix) = suffix.as_bytes().first() else {
            return false;
        };
        for (tok, _) in &self.added_tokens_sorted {
            let tb = tok.as_bytes();
            if tb.len() < 2 {
                continue;
            }
            for k in 1..tb.len() {
                if tb[k] == first_suffix
                    && tok.is_char_boundary(k)
                    && prefix.ends_with(&tok[..k])
                    && suffix.starts_with(&tok[k..])
                {
                    return true;
                }
            }
        }
        false
    }

    /// Compute the cumulative source byte offset in `text` after each token in `tokens`,
    /// accounting for synthetic leading bytes injected by `Prepend` / `Metaspace` normalizers
    /// so message-cut alignment matches `prefix_text.len()` cleanly.
    pub fn token_byte_ends(&self, text: &str, tokens: &[u32]) -> Vec<usize> {
        let text_bytes = text.as_bytes();
        let mut ends = Vec::with_capacity(tokens.len() + 1);
        ends.push(0usize);

        let may_prepend_space = self.metaspace.is_some()
            || self.normalizers.iter().any(|op| {
                matches!(op, NormalizerOp::Prepend(p) if p == "▁" || p == " ")
            });
        let custom_prepends: Vec<&[u8]> = self
            .normalizers
            .iter()
            .filter_map(|op| match op {
                NormalizerOp::Prepend(p) if !p.is_empty() && p != "▁" && p != " " => {
                    Some(p.as_bytes())
                }
                _ => None,
            })
            .collect();

        let mut src_pos = 0usize;
        for &tid in tokens {
            let tb = self.decode_token_bytes(tid);
            let rem = text_bytes.get(src_pos..).unwrap_or(&[]);
            if rem.starts_with(tb) {
                src_pos += tb.len();
            } else if may_prepend_space && tb.starts_with(b" ") && rem.starts_with(&tb[1..]) {
                src_pos += tb.len() - 1;
            } else if let Some(rest) = custom_prepends
                .iter()
                .find_map(|p| tb.strip_prefix(*p))
                .filter(|rest| rem.starts_with(rest))
            {
                src_pos += rest.len();
            } else {
                src_pos = src_pos.saturating_add(tb.len());
            }
            ends.push(src_pos);
        }
        ends
    }

    fn encode_with_first_flag(&self, text: &str, mut is_first_seg: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }

        let mut out = Vec::new();
        if self.added_tokens_sorted.is_empty() {
            self.encode_segment(text, is_first_seg, true, &mut out);
            return out;
        }

        let bytes = text.as_bytes();
        let mut seg_start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched = None;
            if self.added_first_byte[bytes[i] as usize] {
                let rest = &text[i..];
                for (tok, id) in &self.added_tokens_sorted {
                    if rest.starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if i > seg_start {
                    self.encode_segment(&text[seg_start..i], is_first_seg, true, &mut out);
                }
                out.push(id);
                is_first_seg = false;
                i += len;
                seg_start = i;
            } else {
                let ch = text[i..].chars().next().expect("valid UTF-8 char boundary");
                i += ch.len_utf8();
            }
        }
        if seg_start < bytes.len() {
            self.encode_segment(&text[seg_start..], is_first_seg, true, &mut out);
        }
        out
    }

    #[inline]
    fn fallback_byte_id(&self, b: u8) -> Option<u32> {
        if let Some(id) = self.byte_fallback_ids[b as usize] {
            return Some(id);
        }
        let hex_key = format!("<0x{b:02X}>");
        if let Some(&id) = self.token_to_id.get(&hex_key) {
            return Some(id);
        }
        self.unk_token_id
    }

    fn apply_normalizer(&self, segment: &str, is_first_segment: bool) -> String {
        let mut s = segment.to_string();
        for op in &self.normalizers {
            match op {
                NormalizerOp::Replace { pattern, content } => {
                    if !pattern.is_empty() {
                        s = s.replace(pattern.as_str(), content.as_str());
                    }
                }
                NormalizerOp::Prepend(prefix) => {
                    if is_first_segment && !s.is_empty() && !s.starts_with(prefix.as_str()) {
                        s = format!("{prefix}{s}");
                    }
                }
            }
        }
        if let Some(ms) = &self.metaspace {
            let rep_str = ms.replacement.to_string();
            s = s.replace(' ', &rep_str);
            let should_prepend = (ms.prepend_always || (ms.prepend_first && is_first_segment))
                && !s.is_empty()
                && !s.starts_with(ms.replacement);
            if should_prepend {
                s.insert(0, ms.replacement);
            }
        }
        s
    }

    fn encode_segment(
        &self,
        segment: &str,
        is_first_segment: bool,
        allow_added: bool,
        out: &mut Vec<u32>,
    ) {
        if segment.is_empty() {
            return;
        }

        let normalized_owned;
        let seg = if !self.normalizers.is_empty() || self.metaspace.is_some() {
            normalized_owned = self.apply_normalizer(segment, is_first_segment);
            normalized_owned.as_str()
        } else {
            segment
        };

        if !self.bpe_ranks.is_empty() || (self.byte_level && self.ignore_merges) {
            self.encode_bpe(seg, allow_added, out);
            return;
        }

        // Greedy match on vocabulary strings, falling back to `<0xNN>` / `byte_fallback_ids` / `unk_id`
        // (NEVER raw `u32::from(b)` which corrupts into `<bos>`/`<eos>`!, H10).
        let bytes = seg.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched = None;
            // Probe multi-byte UTF-8 substrings up to 48 bytes when starting on a char boundary.
            if seg.is_char_boundary(i) {
                let max_end = (i + 48).min(bytes.len());
                let mut end = max_end;
                while end > i {
                    if seg.is_char_boundary(end) {
                        let sub = &seg[i..end];
                        if let Some(&id) = self.token_to_id.get(sub) {
                            if allow_added || !self.added_token_ids.contains(&id) {
                                matched = Some((id, end - i));
                                break;
                            }
                        }
                    }
                    end -= 1;
                }
            }
            if let Some((id, len)) = matched {
                out.push(id);
                i += len;
            } else {
                let b = bytes[i];
                if let Some(id) = self.fallback_byte_id(b) {
                    out.push(id);
                }
                i += 1;
            }
        }
    }

    fn encode_bpe(&self, text: &str, allow_added: bool, out: &mut Vec<u32>) {
        let byte_encode = byte_level_encode_map();
        let byte_decode = if self.byte_level {
            Some(byte_level_decode_map())
        } else {
            None
        };

        let chunks: Vec<&str> = if self.metaspace.is_some() && !self.byte_level {
            let rep = self.metaspace.as_ref().unwrap().replacement;
            split_metaspace_chunks(text, rep)
        } else {
            pretokenize_byte_level_with_options(
                text,
                self.max_digit_run,
                self.case_aware_split,
                self.use_contractions,
                self.punct_trailing_slash,
            )
        };

        out.reserve(chunks.len());
        let use_fast = !self.bpe_fast.merges.is_empty();
        // Per-call chunk memoization: repeated words/punctuation in 8K-128K prompts copy
        // directly from `out` in O(1) without re-running BPE or allocating.
        let mut chunk_cache: HashMap<&str, (usize, usize)> = if chunks.len() >= 16 {
            HashMap::with_capacity((chunks.len() / 2).min(4096))
        } else {
            HashMap::new()
        };
        let mut mapped_buf = String::with_capacity(64);
        let mut syms: Vec<u32> = Vec::with_capacity(64);

        for chunk in chunks {
            if !chunk_cache.is_empty() || chunks_cacheable(chunk) {
                if let Some(&(start, len)) = chunk_cache.get(chunk) {
                    out.extend_from_within(start..start + len);
                    continue;
                }
            }
            let out_start = out.len();

            if self.ignore_merges {
                let direct_id = if self.byte_level {
                    mapped_buf.clear();
                    for &b in chunk.as_bytes() {
                        mapped_buf.push(byte_encode[b as usize]);
                    }
                    self.token_to_id.get(mapped_buf.as_str()).copied()
                } else {
                    self.token_to_id.get(chunk).copied()
                };
                if let Some(id) = direct_id {
                    if allow_added || !self.added_token_ids.contains(&id) {
                        out.push(id);
                        if chunks_cacheable(chunk) {
                            chunk_cache.insert(chunk, (out_start, 1));
                        }
                        continue;
                    }
                }
            }

            if use_fast {
                syms.clear();
                let mut all_mapped = true;
                if self.byte_level {
                    for &b in chunk.as_bytes() {
                        if let Some(sym) = self.bpe_fast.byte_level_sym[b as usize] {
                            syms.push(sym);
                        } else {
                            all_mapped = false;
                            break;
                        }
                    }
                } else {
                    for ch in chunk.chars() {
                        if let Some(&sym) = self.bpe_fast.char_to_sym.get(&ch) {
                            syms.push(sym);
                        } else {
                            all_mapped = false;
                            break;
                        }
                    }
                }
                if all_mapped {
                    let merges = &self.bpe_fast.merges;
                    loop {
                        let n = syms.len();
                        if n < 2 {
                            break;
                        }
                        let mut best_rank = u32::MAX;
                        let mut best_a = 0u32;
                        let mut best_b = 0u32;
                        let mut best_merged = 0u32;
                        for i in 0..(n - 1) {
                            let a = syms[i];
                            let b = syms[i + 1];
                            let key = (u64::from(a) << 32) | u64::from(b);
                            if let Some(&(rank, merged)) = merges.get(&key) {
                                if rank < best_rank {
                                    best_rank = rank;
                                    best_a = a;
                                    best_b = b;
                                    best_merged = merged;
                                }
                            }
                        }
                        if best_rank == u32::MAX {
                            break;
                        }
                        // Merge all non-overlapping occurrences of `(best_a, best_b)` in-place.
                        let mut read = 0usize;
                        let mut write = 0usize;
                        while read < n {
                            if read + 1 < n && syms[read] == best_a && syms[read + 1] == best_b {
                                syms[write] = best_merged;
                                read += 2;
                            } else {
                                syms[write] = syms[read];
                                read += 1;
                            }
                            write += 1;
                        }
                        syms.truncate(write);
                    }

                    for &sym in &syms {
                        let s = sym as usize;
                        if let Some(id) = self.bpe_fast.sym_to_token[s] {
                            if allow_added || !self.bpe_fast.sym_is_added[s] {
                                out.push(id);
                                continue;
                            }
                        }
                        for &b in &self.bpe_fast.sym_fallback_bytes[s] {
                            if let Some(id) = self.fallback_byte_id(b) {
                                out.push(id);
                            }
                        }
                    }
                    if chunks_cacheable(chunk) {
                        chunk_cache.insert(chunk, (out_start, out.len() - out_start));
                    }
                    continue;
                }
            }

            // Fallback path for chunks containing characters absent from the BPE symbol table
            // or tokenizers with `ignore_merges && bpe_ranks.is_empty()`.
            let mut pieces: Vec<String> = if self.byte_level {
                chunk
                    .as_bytes()
                    .iter()
                    .map(|&b| byte_encode[b as usize].to_string())
                    .collect()
            } else {
                chunk.chars().map(|c| c.to_string()).collect()
            };

            loop {
                if pieces.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_pair: Option<(String, String)> = None;
                for i in 0..(pieces.len() - 1) {
                    if let Some(&r) = self
                        .bpe_ranks
                        .get(&(pieces[i].clone(), pieces[i + 1].clone()))
                    {
                        if r < best_rank {
                            best_rank = r;
                            best_pair = Some((pieces[i].clone(), pieces[i + 1].clone()));
                        }
                    }
                }
                let Some((first, second)) = best_pair else {
                    break;
                };
                let mut merged = Vec::with_capacity(pieces.len());
                let mut idx = 0usize;
                while idx < pieces.len() {
                    if idx + 1 < pieces.len() && pieces[idx] == first && pieces[idx + 1] == second {
                        let mut combined = String::with_capacity(first.len() + second.len());
                        combined.push_str(&first);
                        combined.push_str(&second);
                        merged.push(combined);
                        idx += 2;
                    } else {
                        merged.push(std::mem::take(&mut pieces[idx]));
                        idx += 1;
                    }
                }
                pieces = merged;
            }

            for p in pieces {
                if let Some(&id) = self.token_to_id.get(&p) {
                    if allow_added || !self.added_token_ids.contains(&id) {
                        out.push(id);
                        continue;
                    }
                }
                if let Some(rev) = byte_decode {
                    for b in decode_byte_level(&p, rev) {
                        if let Some(id) = self.fallback_byte_id(b) {
                            out.push(id);
                        }
                    }
                } else {
                    for &b in p.as_bytes() {
                        if let Some(id) = self.fallback_byte_id(b) {
                            out.push(id);
                        }
                    }
                }
            }
            if chunks_cacheable(chunk) {
                chunk_cache.insert(chunk, (out_start, out.len() - out_start));
            }
        }
    }
}

/// Parse `<0xNN>` SentencePiece ByteFallback token names into a raw byte value.
fn parse_hex_byte_token(tok: &str) -> Option<u8> {
    let inner = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if inner.len() != 2 {
        return None;
    }
    u8::from_str_radix(inner, 16).ok()
}

fn parse_normalizers(val: Option<&serde_json::Value>) -> Vec<NormalizerOp> {
    let mut out = Vec::new();
    let Some(v) = val else {
        return out;
    };
    collect_normalizers(v, &mut out);
    out
}

fn collect_normalizers(v: &serde_json::Value, out: &mut Vec<NormalizerOp>) {
    let Some(ty) = v.get("type").and_then(|t| t.as_str()) else {
        return;
    };
    match ty {
        "Sequence" => {
            if let Some(arr) = v.get("normalizers").and_then(|a| a.as_array()) {
                for item in arr {
                    collect_normalizers(item, out);
                }
            }
        }
        "Replace" => {
            let pat = v
                .get("pattern")
                .and_then(|p| p.get("String").and_then(|s| s.as_str()).or_else(|| p.as_str()));
            let content = v.get("content").and_then(|c| c.as_str());
            if let (Some(p), Some(c)) = (pat, content) {
                out.push(NormalizerOp::Replace {
                    pattern: p.to_string(),
                    content: c.to_string(),
                });
            }
        }
        "Prepend" => {
            if let Some(p) = v.get("prepend").and_then(|p| p.as_str()) {
                out.push(NormalizerOp::Prepend(p.to_string()));
            }
        }
        _ => {}
    }
}

fn find_metaspace_in_json(v: &serde_json::Value) -> Option<MetaspaceConfig> {
    let ty = v.get("type").and_then(|t| t.as_str())?;
    if ty == "Metaspace" {
        let replacement = v
            .get("replacement")
            .and_then(|r| r.as_str())
            .and_then(|s| s.chars().next())
            .unwrap_or('▁');
        let scheme = v
            .get("prepend_scheme")
            .and_then(|s| s.as_str());
        let add_prefix = v
            .get("add_prefix_space")
            .and_then(|b| b.as_bool())
            .unwrap_or(false);
        let (prepend_first, prepend_always) = match scheme {
            Some("always") => (true, true),
            Some("first") => (true, false),
            Some("never") => (false, false),
            _ => (add_prefix, add_prefix),
        };
        return Some(MetaspaceConfig {
            replacement,
            prepend_first,
            prepend_always,
        });
    }
    if ty == "Sequence" {
        for key in ["pretokenizers", "decoders"] {
            if let Some(arr) = v.get(key).and_then(|a| a.as_array()) {
                for item in arr {
                    if let Some(ms) = find_metaspace_in_json(item) {
                        return Some(ms);
                    }
                }
            }
        }
    }
    None
}

fn parse_metaspace(
    pre_tok: Option<&serde_json::Value>,
    decoder: Option<&serde_json::Value>,
    normalizers: &[NormalizerOp],
) -> Option<MetaspaceConfig> {
    if let Some(ms) = pre_tok.and_then(find_metaspace_in_json) {
        return Some(ms);
    }
    if let Some(mut ms) = decoder.and_then(find_metaspace_in_json) {
        // Decoder-only Metaspace only controls space-marker decoding; never leak decoder
        // prepend/strip flags into encoder normalization!
        ms.prepend_first = false;
        ms.prepend_always = false;
        return Some(ms);
    }
    // SentencePiece-style Replace(" ", "▁") normalizer without explicit Metaspace pre_tokenizer.
    for op in normalizers {
        if let NormalizerOp::Replace { pattern, content } = op {
            if pattern == " " {
                if let Some(rep) = content.chars().next() {
                    if rep == '▁' {
                        return Some(MetaspaceConfig {
                            replacement: rep,
                            prepend_first: false,
                            prepend_always: false,
                        });
                    }
                }
            }
        }
    }
    None
}

fn split_metaspace_chunks(text: &str, rep: char) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut iter = text.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        if ch == rep && idx > start {
            chunks.push(&text[start..idx]);
            start = idx;
        }
    }
    if start < text.len() {
        chunks.push(&text[start..]);
    }
    chunks
}

/// Read and strictly verify the SHA-256 digest of a [`superalloy_ingot::proto::FrontendAsset`].
pub fn read_verified_asset(
    authorized: &AuthorizedCore,
    asset: &superalloy_ingot::proto::FrontendAsset,
) -> Result<Vec<u8>, ForgeError> {
    let slice = asset
        .payload
        .as_ref()
        .and_then(|u| u.slice.as_ref())
        .ok_or_else(|| {
            ForgeError::Frontend(format!("FrontendAsset `{}` missing payload slice", asset.name))
        })?;
    let pid: [u8; 32] = slice.payload_id.as_slice().try_into().map_err(|_| {
        ForgeError::Frontend(format!(
            "FrontendAsset `{}` has invalid payload_id length",
            asset.name
        ))
    })?;
    let bytes = authorized
        .container()
        .read_payload_slice(&pid, slice.offset, slice.nbytes)?;
    if asset.sha256.len() != 32 {
        return Err(ForgeError::Frontend(format!(
            "FrontendAsset `{}` missing 32-byte SHA-256 digest",
            asset.name
        )));
    }
    let actual = sha256_bytes(&bytes);
    if actual.as_slice() != asset.sha256.as_slice() {
        return Err(ForgeError::Frontend(format!(
            "FrontendAsset `{}` SHA-256 digest mismatch",
            asset.name
        )));
    }
    Ok(bytes)
}

fn match_contraction(b: &[u8]) -> Option<usize> {
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    let c1 = b[1].to_ascii_lowercase();
    if b.len() >= 3 {
        let c2 = b[2].to_ascii_lowercase();
        if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

fn parse_split_regexes(val: Option<&serde_json::Value>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(v) = val {
        collect_split_regexes(v, &mut out);
    }
    out
}

fn collect_split_regexes(v: &serde_json::Value, out: &mut Vec<String>) {
    let Some(ty) = v.get("type").and_then(|t| t.as_str()) else {
        return;
    };
    match ty {
        "Split" => {
            if let Some(regex) = v
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(|r| r.as_str())
            {
                out.push(regex.to_string());
            }
        }
        "Sequence" => {
            if let Some(arr) = v.get("pretokenizers").and_then(|a| a.as_array()) {
                for item in arr {
                    collect_split_regexes(item, out);
                }
            }
        }
        _ => {}
    }
}

/// True for Unicode combining marks (`\p{M}`) in common diacritic/combining blocks.
#[inline]
fn is_unicode_combining_mark(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

/// True for `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` (uppercase, titlecase, caseless letters, or marks).
#[inline]
fn is_upper_or_caseless_letter(ch: char) -> bool {
    (ch.is_alphabetic() && !ch.is_lowercase()) || is_unicode_combining_mark(ch)
}

/// True for `[\p{Ll}\p{Lm}\p{Lo}\p{M}]` (lowercase, caseless letters, or marks).
#[inline]
fn is_lower_or_caseless_letter(ch: char) -> bool {
    (ch.is_alphabetic() && !ch.is_uppercase()) || is_unicode_combining_mark(ch)
}

/// Match a case-aware Unicode word span corresponding to
/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`
/// or `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*`
/// (equivalently: greedy upper/caseless run followed by greedy lower/caseless run, non-empty).
fn match_case_aware_word_len(s: &str) -> usize {
    let mut end = 0usize;
    let mut iter = s.char_indices().peekable();
    while let Some(&(off, ch)) = iter.peek() {
        if is_upper_or_caseless_letter(ch) {
            end = off + ch.len_utf8();
            iter.next();
        } else {
            break;
        }
    }
    while let Some(&(off, ch)) = iter.peek() {
        if is_lower_or_caseless_letter(ch) {
            end = off + ch.len_utf8();
            iter.next();
        } else {
            break;
        }
    }
    end
}

/// Pure-Rust ByteLevel BPE pre-tokenizer matching the standard 6-branch regex split
/// (contractions, optional-prefix letters, single digits, optional-space punctuation + CR/LF,
/// whitespace ending in CR/LF, and remaining whitespace runs).
#[cfg(test)]
fn pretokenize_byte_level(text: &str) -> Vec<&str> {
    pretokenize_byte_level_with_options(text, 1, false, true, false)
}

fn pretokenize_byte_level_with_options(
    text: &str,
    max_digit_run: usize,
    case_aware_split: bool,
    use_contractions: bool,
    punct_trailing_slash: bool,
) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let rest = &text[i..];

        // 1. English contractions ('s, 't, 're, 've, 'm, 'll, 'd, case-insensitive).
        if use_contractions && bytes[i] == b'\'' {
            if let Some(clen) = match_contraction(&bytes[i..]) {
                chunks.push(&text[i..i + clen]);
                i += clen;
                continue;
            }
        }

        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().expect("non-empty rest");
        let c0_len = c0.len_utf8();

        // 2. Optional non-CR/LF non-letter/non-digit char followed by 1+ Unicode letters
        //    (with optional case-transition splitting for `[\p{Lu}...]*[\p{Ll}...]+` regexes).
        if case_aware_split {
            let direct_len = match_case_aware_word_len(rest);
            if direct_len > 0 {
                chunks.push(&text[i..i + direct_len]);
                i += direct_len;
                continue;
            }
            if c0 != '\r' && c0 != '\n' && !c0.is_alphabetic() && !c0.is_numeric() {
                let tail_len = match_case_aware_word_len(&rest[c0_len..]);
                if tail_len > 0 {
                    let end = c0_len + tail_len;
                    chunks.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
            }
        } else {
            if c0.is_alphabetic() {
                let mut end = c0_len;
                for (off, ch) in chars {
                    if ch.is_alphabetic() {
                        end = off + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                chunks.push(&text[i..i + end]);
                i += end;
                continue;
            }
            if c0 != '\r' && c0 != '\n' && !c0.is_numeric() {
                let mut look = rest[c0_len..].char_indices();
                if let Some((_, c1)) = look.next() {
                    if c1.is_alphabetic() {
                        let mut end = c0_len + c1.len_utf8();
                        for (off, ch) in look {
                            if ch.is_alphabetic() {
                                end = c0_len + off + ch.len_utf8();
                            } else {
                                break;
                            }
                        }
                        chunks.push(&text[i..i + end]);
                        i += end;
                        continue;
                    }
                }
            }
        }

        // 3. Numeric digit run (1 digit for single-digit \p{N}, up to 3 digits for \p{N}{1,3}).
        if c0.is_numeric() {
            let mut end = c0_len;
            let mut count = 1usize;
            for (off, ch) in rest[c0_len..].char_indices() {
                if count >= max_digit_run || !ch.is_numeric() {
                    break;
                }
                end = c0_len + off + ch.len_utf8();
                count += 1;
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 4. Optional leading ASCII space + 1+ punctuation chars + trailing \r/\n (and optional /).
        let punct_start = if c0 == ' ' {
            Some(c0_len)
        } else if !c0.is_whitespace() {
            Some(0)
        } else {
            None
        };
        if let Some(pstart) = punct_start {
            let mut end = pstart;
            let mut matched_punct = false;
            for (off, ch) in rest[pstart..].char_indices() {
                if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                    matched_punct = true;
                    end = pstart + off + ch.len_utf8();
                } else {
                    break;
                }
            }
            if matched_punct {
                let tail_start = end;
                for (off, ch) in rest[tail_start..].char_indices() {
                    if ch == '\r' || ch == '\n' || (punct_trailing_slash && ch == '/') {
                        end = tail_start + off + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                chunks.push(&text[i..i + end]);
                i += end;
                continue;
            }
        }

        // 5 & 6. Whitespace ending in \r/\n, or remaining whitespace runs (splitting off
        // a single trailing space before non-space so " word" keeps its leading space).
        if c0.is_whitespace() {
            let mut ws_end = c0_len;
            let mut last_nl_end = if c0 == '\r' || c0 == '\n' {
                Some(c0_len)
            } else {
                None
            };
            let mut last_ws_start = 0usize;
            for (off, ch) in rest[c0_len..].char_indices() {
                if ch.is_whitespace() {
                    let abs_start = c0_len + off;
                    let abs_end = abs_start + ch.len_utf8();
                    last_ws_start = abs_start;
                    ws_end = abs_end;
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(abs_end);
                    }
                } else {
                    break;
                }
            }
            if let Some(nl_end) = last_nl_end {
                chunks.push(&text[i..i + nl_end]);
                i += nl_end;
            } else if ws_end < rest.len() && last_ws_start > 0 {
                chunks.push(&text[i..i + last_ws_start]);
                i += last_ws_start;
            } else {
                chunks.push(&text[i..i + ws_end]);
                i += ws_end;
            }
            continue;
        }

        chunks.push(&text[i..i + c0_len]);
        i += c0_len;
    }

    chunks
}

#[inline]
fn chunks_cacheable(chunk: &str) -> bool {
    !chunk.is_empty() && chunk.len() <= 64
}

fn build_bpe_fast_table(
    token_to_id: &HashMap<String, u32>,
    added_token_ids: &HashSet<u32>,
    bpe_ranks: &HashMap<(String, String), usize>,
    byte_level: bool,
    byte_encode: &[char; 256],
    byte_decode: &HashMap<char, u8>,
) -> BpeFastTable {
    let mut str_to_sym: HashMap<String, u32> =
        HashMap::with_capacity(token_to_id.len() + bpe_ranks.len() / 2);
    let mut sym_to_token: Vec<Option<u32>> = Vec::with_capacity(token_to_id.len());
    let mut sym_is_added: Vec<bool> = Vec::with_capacity(token_to_id.len());
    let mut sym_fallback_bytes: Vec<Vec<u8>> = Vec::with_capacity(token_to_id.len());
    let mut char_to_sym: HashMap<char, u32> = HashMap::new();

    let mut intern = |s: &str| -> u32 {
        if let Some(&sym) = str_to_sym.get(s) {
            return sym;
        }
        let sym = sym_to_token.len() as u32;
        let tid = token_to_id.get(s).copied();
        let is_added = tid.is_some_and(|id| added_token_ids.contains(&id));
        let fb = if tid.is_none() || is_added {
            if byte_level {
                decode_byte_level(s, byte_decode)
            } else {
                s.as_bytes().to_vec()
            }
        } else {
            Vec::new()
        };
        sym_to_token.push(tid);
        sym_is_added.push(is_added);
        sym_fallback_bytes.push(fb);
        let mut chars = s.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            char_to_sym.insert(ch, sym);
        }
        str_to_sym.insert(s.to_string(), sym);
        sym
    };

    // Pre-intern all 256 byte-level single-char symbols so O(1) array lookup always hits.
    let mut byte_level_sym = [None; 256];
    if byte_level {
        let mut ch_buf = [0u8; 4];
        for b in 0..=255u8 {
            let s = byte_encode[b as usize].encode_utf8(&mut ch_buf);
            byte_level_sym[b as usize] = Some(intern(s));
        }
    }

    // Intern all single-char vocab tokens for non-byte-level BPE.
    if !byte_level {
        for tok in token_to_id.keys() {
            let mut chars = tok.chars();
            if chars.next().is_some() && chars.next().is_none() {
                intern(tok);
            }
        }
    }

    // Intern all merge operands and merged results.
    let mut merges: HashMap<u64, (u32, u32)> = HashMap::with_capacity(bpe_ranks.len());
    let mut combined = String::with_capacity(64);
    for ((a, b), &rank) in bpe_ranks {
        let sa = intern(a);
        let sb = intern(b);
        combined.clear();
        combined.push_str(a);
        combined.push_str(b);
        let sab = intern(&combined);
        let key = (u64::from(sa) << 32) | u64::from(sb);
        merges.insert(key, (rank.min(u32::MAX as usize - 1) as u32, sab));
    }

    BpeFastTable {
        sym_to_token,
        sym_is_added,
        sym_fallback_bytes,
        char_to_sym,
        byte_level_sym,
        merges,
    }
}

fn byte_level_encode_map() -> &'static [char; 256] {
    static ENCODE: OnceLock<[char; 256]> = OnceLock::new();
    ENCODE.get_or_init(|| {
        let mut bs: Vec<u8> = Vec::new();
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1u8..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAEu8..=0xFFu8 {
            bs.push(b);
        }
        let mut map = ['\0'; 256];
        let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
        let mut n = 0u32;
        for b in 0..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        for (b, c) in bs.into_iter().zip(cs.into_iter()) {
            map[b as usize] = char::from_u32(c).unwrap_or('?');
        }
        map
    })
}

fn byte_level_decode_map() -> &'static HashMap<char, u8> {
    static DECODE: OnceLock<HashMap<char, u8>> = OnceLock::new();
    DECODE.get_or_init(|| {
        let fwd = byte_level_encode_map();
        let mut rev = HashMap::with_capacity(256);
        for (b, &ch) in fwd.iter().enumerate() {
            rev.insert(ch, b as u8);
        }
        rev
    })
}

fn decode_byte_level(token: &str, rev: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(token.len());
    for ch in token.chars() {
        if let Some(&b) = rev.get(&ch) {
            out.push(b);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a complete ByteLevel BPE `tokenizer.json` with all 256 byte base tokens,
    /// multi-byte BPE merges, and special added tokens.
    fn build_byte_level_bpe_tokenizer() -> NativeTokenizer {
        let enc = byte_level_encode_map();
        let mut vocab = serde_json::Map::new();
        for b in 0..=255u8 {
            vocab.insert(enc[b as usize].to_string(), serde_json::json!(b as u32));
        }
        // Merged subwords / words using ByteLevel 'Ġ' (space) prefix.
        let space = enc[b' ' as usize];
        let g_h = format!("{space}h");
        let g_he = format!("{space}he");
        let g_hel = format!("{space}hel");
        let g_hell = format!("{space}hell");
        let g_hello = format!("{space}hello");
        vocab.insert(g_h.clone(), serde_json::json!(256));
        vocab.insert(g_he.clone(), serde_json::json!(257));
        vocab.insert(g_hel.clone(), serde_json::json!(258));
        vocab.insert(g_hell.clone(), serde_json::json!(259));
        vocab.insert(g_hello.clone(), serde_json::json!(260));
        vocab.insert("he".to_string(), serde_json::json!(261));
        vocab.insert("hel".to_string(), serde_json::json!(262));
        vocab.insert("hell".to_string(), serde_json::json!(263));
        vocab.insert("hello".to_string(), serde_json::json!(264));
        vocab.insert("wo".to_string(), serde_json::json!(265));
        vocab.insert("wor".to_string(), serde_json::json!(266));
        vocab.insert("worl".to_string(), serde_json::json!(267));
        vocab.insert("world".to_string(), serde_json::json!(268));
        vocab.insert(format!("{space}wo"), serde_json::json!(269));
        vocab.insert(format!("{space}world"), serde_json::json!(270));
        // Deliberately include a cross-boundary merge candidate ("oĠ") to verify
        // pre-tokenization prevents merges from crossing chunk boundaries.
        vocab.insert(format!("o{space}"), serde_json::json!(271));

        let merges = serde_json::json!([
            [format!("{space}"), "h"],
            [g_h, "e"],
            [g_he, "l"],
            [g_hel, "l"],
            [g_hell, "o"],
            ["h", "e"],
            ["he", "l"],
            ["hel", "l"],
            ["hell", "o"],
            ["w", "o"],
            ["wo", "r"],
            ["wor", "l"],
            ["worl", "d"],
            [format!("{space}"), "wo"],
            [format!("{space}wo"), "rld"],
            ["o", format!("{space}")],
        ]);

        let json = serde_json::json!({
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false },
            "added_tokens": [
                { "id": 300, "content": "<|im_start|>", "special": true },
                { "id": 301, "content": "<|im_end|>", "special": true },
                { "id": 302, "content": "<think>", "special": false },
                { "id": 303, "content": "</think>", "special": false },
                { "id": 304, "content": "<|im_", "special": true }
            ],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": merges
            }
        });
        let bytes = serde_json::to_vec(&json).unwrap();
        NativeTokenizer::from_tokenizer_json(&bytes, 305, vec![301]).unwrap()
    }

    #[test]
    fn special_added_tokens_emit_exact_single_ids_without_bpe_splitting() {
        let tok = build_byte_level_bpe_tokenizer();
        let prompt = "<|im_start|>user\n hello<|im_end|><think>world</think>";
        let ids = tok.encode(prompt);

        // Longest-match-first ensures `<|im_start|>` (300) wins over shorter `<|im_` (304).
        assert_eq!(ids[0], 300, "leading <|im_start|> must be single exact ID");
        assert!(ids.contains(&301), "<|im_end|> must be emitted verbatim");
        assert!(ids.contains(&302), "<think> must be emitted verbatim");
        assert!(ids.contains(&303), "</think> must be emitted verbatim");
        assert!(!ids.contains(&304), "shorter prefix <|im_ must not shadow <|im_start|>");

        // Verify adjacent special tokens and exact positioning.
        let end_pos = ids.iter().position(|&x| x == 301).unwrap();
        assert_eq!(ids[end_pos + 1], 302);
        assert_eq!(ids[end_pos + 2], 268, "'world' merges inside its chunk");
        assert_eq!(ids[end_pos + 3], 303);

        // Leading space stays attached to "hello" -> single token 260 (`Ġhello`).
        assert_eq!(ids[end_pos - 1], 260);
        assert_eq!(tok.decode_tokens(&ids), prompt);
    }

    #[test]
    fn pretokenization_attaches_leading_space_and_splits_digits_newlines_contractions() {
        assert_eq!(
            pretokenize_byte_level("Hello, world!"),
            vec!["Hello", ",", " world", "!"]
        );
        assert_eq!(
            pretokenize_byte_level("I'm don't won't I'VE we'LL they'D it'S"),
            vec![
                "I", "'m", " don", "'t", " won", "'t", " I", "'VE", " we", "'LL", " they", "'D",
                " it", "'S"
            ]
        );
        assert_eq!(
            pretokenize_byte_level("def foo():\n    return 42\n"),
            vec!["def", " foo", "():\n", "   ", " return", " ", "4", "2", "\n"]
        );
        assert_eq!(
            pretokenize_byte_level("a\n  b\r\n   "),
            vec!["a", "\n", " ", " b", "\r\n", "   "]
        );
        assert_eq!(
            pretokenize_byte_level(" hello world"),
            vec![" hello", " world"]
        );

        let tok = build_byte_level_bpe_tokenizer();
        // `"hello hello"` splits as `["hello", " hello"]` -> `[264, 260]`, never merging `"oĠ"`.
        assert_eq!(tok.encode("hello hello"), vec![264, 260]);
    }

    #[test]
    fn byte_level_bpe_round_trips_mixed_english_code_punctuation_numbers_and_utf8() {
        let tok = build_byte_level_bpe_tokenizer();
        let samples = [
            "Hello, world! It's 2026: price = $19.95 (42% off).",
            "fn main() {\n    let x = 12345;\n    println!(\"ok: {}\", x);\n}\n",
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\n你好世界 🚀 café naïve — 3.14159<|im_end|>",
            "   \t\r\n  leading   and   trailing   spaces   ",
            "<think>\nStep 1: 9 + 10 = 19.\nStep 2: check 're/'ve/'ll/'d/'m/'s/'t.\n</think>",
        ];
        for sample in samples {
            let ids = tok.encode(sample);
            assert!(!ids.is_empty());
            assert_eq!(
                tok.decode_tokens(&ids),
                sample,
                "round-trip mismatch for sample: {sample:?}"
            );
        }
    }

    #[test]
    fn metaspace_sentencepiece_byte_fallback_and_no_raw_byte_id_corruption() {
        // Build a SentencePiece-style tokenizer with Metaspace (`▁`),
        // Normalizer (`Replace(" ", "▁")`), `<0xNN>` ByteFallback tokens, `<pad>=0`, `<eos>=1`, `<bos>=2`, `<unk>=3`.
        let mut vocab = serde_json::Map::new();
        vocab.insert("<pad>".into(), serde_json::json!(0));
        vocab.insert("<eos>".into(), serde_json::json!(1));
        vocab.insert("<bos>".into(), serde_json::json!(2));
        vocab.insert("<unk>".into(), serde_json::json!(3));
        // Put `<0x0A>` (newline) at id 100 and `<0xF0>..<0x9F>` bytes at 200+ (deliberately NOT raw byte IDs!).
        for b in 0u8..=255u8 {
            if b != 0x7F {
                // Intentionally omit `<0x7F>` to test `<unk>` fallback without raw byte ID!
                vocab.insert(format!("<0x{b:02X}>"), serde_json::json!(100 + u32::from(b)));
            }
        }
        vocab.insert("▁Hello".into(), serde_json::json!(400));
        vocab.insert("▁world".into(), serde_json::json!(401));
        vocab.insert("!".into(), serde_json::json!(402));
        vocab.insert("▁".into(), serde_json::json!(403));

        let json = serde_json::json!({
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    { "type": "Prepend", "prepend": "▁" },
                    { "type": "Replace", "pattern": { "String": " " }, "content": "▁" }
                ]
            },
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "never"
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    { "type": "ByteFallback" },
                    { "type": "Metaspace", "replacement": "▁" }
                ]
            },
            "added_tokens": [
                { "id": 500, "content": "[TOOL_CALLS]", "special": true },
                { "id": 501, "content": "[THINK]", "special": true }
            ],
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": vocab,
                "merges": []
            }
        });
        let tok = NativeTokenizer::from_tokenizer_json(
            &serde_json::to_vec(&json).unwrap(),
            510,
            vec![1],
        )
        .unwrap();

        let ids = tok.encode("Hello world!\n");
        assert_eq!(ids, vec![400, 401, 402, 110]); // 110 == <0x0A>
        assert_eq!(tok.decode_tokens(&ids), " Hello world!\n");

        // Added special tokens work cleanly alongside Metaspace segments.
        let ids_special = tok.encode("[THINK]Hello world[TOOL_CALLS]");
        assert_eq!(ids_special[0], 501);
        assert_eq!(*ids_special.last().unwrap(), 500);

        // Byte 0x7F has no `<0x7F>` in vocab: MUST fall back to `<unk>` (3), NEVER raw `0x7F` (127)!
        // Normalizer prepends `▁` (403) before `\x7F`, then `\x7F` maps cleanly to `<unk>` (3).
        let unk_ids = tok.encode("\x7F");
        assert_eq!(unk_ids, vec![403, 3], "missing byte fallback must map to <unk>, never raw byte value");
        assert!(!unk_ids.contains(&127) && !unk_ids.contains(&1) && !unk_ids.contains(&2));
    }

    #[test]
    fn decoder_only_metaspace_never_leaks_prepend_into_encoder() {
        let mut vocab = serde_json::Map::new();
        vocab.insert("Hello".into(), serde_json::json!(10));
        vocab.insert("▁Hello".into(), serde_json::json!(11));
        vocab.insert("▁world".into(), serde_json::json!(12));
        let json = serde_json::json!({
            "normalizer": {
                "type": "Replace",
                "pattern": { "String": " " },
                "content": "▁"
            },
            "decoder": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "always"
            },
            "added_tokens": [
                { "id": 50, "content": "<|turn|>", "special": true }
            ],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            }
        });
        let tok = NativeTokenizer::from_tokenizer_json(
            &serde_json::to_vec(&json).unwrap(),
            64,
            vec![],
        )
        .unwrap();
        // Because `Metaspace` came from `decoder` (not `pre_tokenizer`), no leading `▁` is
        // injected before `Hello` or after `<|turn|>`.
        assert_eq!(tok.encode("Hello world"), vec![10, 12]);
        assert_eq!(tok.encode("<|turn|>Hello world"), vec![50, 10, 12]);
        assert_eq!(tok.encode_continuation("Hello world"), vec![10, 12]);
    }

    #[test]
    fn ignore_merges_direct_chunk_hit_and_special_token_guard() {
        let enc = byte_level_encode_map();
        let mut vocab = serde_json::Map::new();
        for b in 0..=255u8 {
            vocab.insert(enc[b as usize].to_string(), serde_json::json!(100 + u32::from(b)));
        }
        // Whole-chunk vocabulary entries that have NO BPE merge chain constructing them!
        let space = enc[b' ' as usize];
        vocab.insert("direct".to_string(), serde_json::json!(400));
        vocab.insert(format!("{space}chunk"), serde_json::json!(401));
        // Added/special token that is a single punctuation chunk (`<|>`), to verify
        // `ignore_merges: true` NEVER bypasses `!allow_added` during `encode_ordinary`!
        vocab.insert("<|>".to_string(), serde_json::json!(5));
        // Regular merge pair to verify BPE fallback still works on direct-lookup miss.
        vocab.insert("ab".to_string(), serde_json::json!(402));

        let json = serde_json::json!({
            "version": "1.0",
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {
                            "Regex": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                        },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }
                ]
            },
            "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false },
            "added_tokens": [
                { "id": 5, "content": "<|>", "special": true }
            ],
            "model": {
                "type": "BPE",
                "ignore_merges": true,
                "vocab": vocab,
                "merges": [["a", "b"]]
            }
        });
        let tok = NativeTokenizer::from_tokenizer_json(
            &serde_json::to_vec(&json).unwrap(),
            512,
            vec![],
        )
        .unwrap();

        // Direct whole-chunk hits succeed without merge entries, and misses fall back to BPE merges.
        assert_eq!(tok.encode("direct chunk"), vec![400, 401]);
        assert_eq!(tok.encode("abc"), vec![402, 100 + u32::from(b'c')]);
        assert_eq!(tok.decode_tokens(&tok.encode("direct chunk abc")), "direct chunk abc");

        // Trusted encode recognizes added token `<|>` (5).
        assert_eq!(tok.encode_with_special("<|>"), vec![5]);
        // Untrusted ordinary encode MUST NOT hit added token 5 via `ignore_merges` direct lookup!
        let ordinary_ids = tok.encode_ordinary("<|>");
        assert!(!ordinary_ids.contains(&5), "encode_ordinary leaked special token ID 5");
        assert_eq!(
            ordinary_ids,
            vec![
                100 + u32::from(b'<'),
                100 + u32::from(b'|'),
                100 + u32::from(b'>'),
            ]
        );
        assert_eq!(tok.decode_tokens(&ordinary_ids), "<|>");
    }

    #[test]
    fn case_aware_split_pretokenizer_splits_camel_case_transitions() {
        let enc = byte_level_encode_map();
        let mut vocab = serde_json::Map::new();
        for b in 0..=255u8 {
            vocab.insert(enc[b as usize].to_string(), serde_json::json!(100 + u32::from(b)));
        }
        let space = enc[b' ' as usize];
        vocab.insert("Camel".to_string(), serde_json::json!(500));
        vocab.insert("Case".to_string(), serde_json::json!(501));
        vocab.insert(format!("{space}Hello"), serde_json::json!(502));
        vocab.insert("World".to_string(), serde_json::json!(503));
        vocab.insert("parse".to_string(), serde_json::json!(504));
        vocab.insert("HTML".to_string(), serde_json::json!(505));

        // Direct pre-tokenizer split check matching Unicode case-transition regex.
        assert_eq!(
            pretokenize_byte_level_with_options("CamelCase", 1, true, false, true),
            vec!["Camel", "Case"]
        );
        assert_eq!(
            pretokenize_byte_level_with_options("camelCase parseHTML HelloWorld", 1, true, false, true),
            vec!["camel", "Case", " parse", "HTML", " Hello", "World"]
        );

        let json = serde_json::json!({
            "version": "1.0",
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {
                            "Regex": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                        },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }
                ]
            },
            "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false },
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "ignore_merges": true,
                "vocab": vocab,
                "merges": []
            }
        });
        let tok = NativeTokenizer::from_tokenizer_json(
            &serde_json::to_vec(&json).unwrap(),
            520,
            vec![],
        )
        .unwrap();

        assert_eq!(tok.encode("CamelCase"), vec![500, 501]);
        assert_eq!(tok.encode(" HelloWorld"), vec![502, 503]);
        assert_eq!(tok.encode("parseHTML"), vec![504, 505]);
        assert_eq!(tok.decode_tokens(&tok.encode("CamelCase parseHTML HelloWorld")), "CamelCase parseHTML HelloWorld");
    }

    #[test]
    fn fast_integer_bpe_matches_string_reference_and_scales_on_8k_prompt() {
        let tok = build_byte_level_bpe_tokenizer();
        // Construct a ~32 KB prompt (~8K+ tokens) with repeated prose, code, UTF-8, and special tokens.
        let unit = "<|im_start|>user\nHello, world! hello world It's 2026: fn main() { hello_world(42); } café 🚀<|im_end|>\n";
        let mut big = String::with_capacity(unit.len() * 350);
        for _ in 0..350 {
            big.push_str(unit);
        }
        let ids_fast = tok.encode(&big);
        assert!(ids_fast.len() > 8_000, "expected >8K tokens, got {}", ids_fast.len());
        assert_eq!(tok.decode_tokens(&ids_fast), big);

        // Compare bit-for-bit against the string fallback path by clearing `bpe_fast` on a clone.
        let mut tok_slow = tok.clone();
        tok_slow.bpe_fast = BpeFastTable::default();
        let ids_slow = tok_slow.encode(&big);
        assert_eq!(
            ids_fast, ids_slow,
            "fast integer BPE + chunk memoization must be 100% bit-identical to string reference"
        );
    }
}
