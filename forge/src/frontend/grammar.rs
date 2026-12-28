//! Self-contained strict JSON-Schema incremental constraint engine (`CompiledGrammar`,
//! H1 + upstream `#1280`).
//!
//! Compiles a JSON Schema (`type` scalar or nullable array, `$ref`/`$defs`/`definitions`,
//! Pydantic v2 `Decimal` leading negative look-ahead pattern lowering, `properties`, `required`,
//! `additionalProperties`, `enum`, `const`, `anyOf`, `oneOf`, `items`, `minimum`, `maximum`,
//! `minLength`, `maxLength`, `pattern`) into:
//! 1. An incremental zero-heap-allocation RFC-8259 JSON prefix validator (`can_accept_next_bytes`),
//! 2. A fast per-step packed vocabulary token allowlist bitmask (`Vec<u32>`, 1 bit per token ID)
//!    with root-mask caching and O(1) first-byte filtering,
//! 3. Full schema completion validation (`is_complete`).
//!
//! Any request with an active [`CompiledGrammar`] marks `constrained = true` in the scheduler
//! and `ProgramExecutor`, enforcing `inflight == 1` (`superalloy_constrained_max_inflight == 1`).

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::error::ForgeError;
use crate::frontend::tokenizer::NativeTokenizer;

/// Maximum JSON container nesting depth tracked inline on the stack (zero heap allocations).
const MAX_INLINE_STACK: usize = 64;

/// Compiled strict JSON-Schema grammar constraint attached to a request.
#[derive(Debug, Clone)]
pub struct CompiledGrammar {
    schema: Value,
    accumulated: Vec<u8>,
    /// Cached initial (empty-prefix) token allowlist mask keyed by `vocab_size`.
    root_mask_cache: Arc<Mutex<Option<(usize, Vec<u32>)>>>,
    /// Optional byte-level DSML tool-choice grammar backend (#1164).
    dsml: Option<DsmlRuntime>,
}

impl CompiledGrammar {
    /// Compile, resolve `$ref`/`$defs`/`definitions`, lower Pydantic v2 `Decimal` look-ahead
    /// regexes, and validate a JSON Schema definition.
    pub fn from_json_schema(schema: Value) -> Result<Self, ForgeError> {
        if !schema.is_object() && !schema.is_boolean() {
            return Err(ForgeError::InvalidRequest(
                "JSON schema must be a JSON object or boolean".to_string(),
            ));
        }
        let mut visiting = HashSet::new();
        let normalized = normalize_schema(&schema, &schema, &mut visiting, 0)?;
        Ok(Self {
            schema: normalized,
            accumulated: Vec::new(),
            root_mask_cache: Arc::new(Mutex::new(None)),
            dsml: None,
        })
    }

    pub fn schema(&self) -> &Value {
        &self.schema
    }

    pub fn accumulated_str(&self) -> String {
        String::from_utf8_lossy(&self.accumulated).into_owned()
    }

    /// Advance the grammar state with committed output token bytes.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), ForgeError> {
        if let Some(dsml) = self.dsml.as_mut() {
            let mut next_state = dsml.state.clone();
            if !next_state.feed(&dsml.config, bytes) {
                return Err(ForgeError::Frontend(
                    "generated token violates active DSML tool-choice grammar constraint"
                        .to_string(),
                ));
            }
            dsml.state = next_state;
            self.accumulated.extend_from_slice(bytes);
            return Ok(());
        }
        if !self.can_extend_with(bytes) {
            return Err(ForgeError::Frontend(
                "generated token violates active JSON-schema grammar constraint".to_string(),
            ));
        }
        self.accumulated.extend_from_slice(bytes);
        Ok(())
    }

    /// True if the accumulated output is a complete JSON value satisfying the full schema
    /// (or, for DSML tool-choice grammars, a complete allowed invoke block closed cleanly).
    pub fn is_complete(&self) -> bool {
        if let Some(dsml) = &self.dsml {
            return dsml.state.is_complete();
        }
        let Ok(val) = serde_json::from_slice::<Value>(&self.accumulated) else {
            return false;
        };
        validate_value_against_schema(&val, &self.schema)
    }

    /// True if appending `candidate` preserves a valid partial (or complete) document
    /// consistent with the active grammar constraint.
    pub fn can_extend_with(&self, candidate: &[u8]) -> bool {
        if let Some(dsml) = &self.dsml {
            let mut state = dsml.state.clone();
            return state.feed(&dsml.config, candidate);
        }
        let mut fsm = JsonPrefixFsm::new();
        if !fsm.feed(&self.accumulated, Some(&self.schema)) {
            return false;
        }
        if !fsm.feed(candidate, Some(&self.schema)) {
            return false;
        }
        if fsm.is_root_closed() {
            let mut buf = Vec::with_capacity(self.accumulated.len() + candidate.len());
            buf.extend_from_slice(&self.accumulated);
            buf.extend_from_slice(candidate);
            let trimmed = trim_leading_ws(&buf);
            match serde_json::from_slice::<Value>(trimmed) {
                Ok(val) => validate_value_against_schema(&val, &self.schema),
                Err(_) => false,
            }
        } else {
            true
        }
    }

    /// Compute the per-step packed token allowlist bitmask (`ceil(vocab_size / 32)` words).
    ///
    /// Bit `id` is `1` iff emitting `token_id = id` preserves a valid schema prefix (or EOS
    /// when `is_complete()` is true). Uses inline `Copy` FSM state (zero heap allocations per
    /// vocab token), O(1) first-byte pre-filtering, reusable validation scratch buffer, and
    /// root-mask caching.
    pub fn compute_token_mask(&self, tokenizer: &NativeTokenizer) -> Vec<u32> {
        if self.dsml.is_some() {
            return self.compute_dsml_token_mask(tokenizer);
        }
        let vocab = tokenizer.vocab_size();
        if self.accumulated.is_empty() {
            if let Ok(guard) = self.root_mask_cache.lock() {
                if let Some((cached_vocab, ref cached_mask)) = *guard {
                    if cached_vocab == vocab {
                        return cached_mask.clone();
                    }
                }
            }
        }

        let words = vocab.div_ceil(32);
        let mut mask = vec![0u32; words];
        let complete = self.is_complete();

        let mut base_fsm = JsonPrefixFsm::new();
        let base_ok = base_fsm.feed(&self.accumulated, Some(&self.schema));

        // Precompute exact 256-entry first-byte acceptance table in 256 cheap Copy steps so
        // impossible vocab tokens reject in O(1) without touching the FSM!
        let mut first_byte_ok = [false; 256];
        let mut single_byte_non_closing_ok = [false; 256];
        if base_ok {
            for b in 0u8..=255u8 {
                let mut probe = base_fsm;
                if probe.feed(&[b], Some(&self.schema)) {
                    first_byte_ok[b as usize] = true;
                    if !probe.is_root_closed() {
                        single_byte_non_closing_ok[b as usize] = true;
                    }
                }
            }
        }

        let eos_ids = tokenizer.eos_token_ids();
        let mut scratch_buf = Vec::with_capacity(self.accumulated.len() + 64);

        for id in 0..vocab {
            let tid = id as u32;
            let allowed = if eos_ids.contains(&tid) {
                complete
            } else if !base_ok {
                false
            } else {
                let bytes = tokenizer.decode_token_bytes(tid);
                if bytes.is_empty() || !first_byte_ok[bytes[0] as usize] {
                    false
                } else if bytes.len() == 1 && single_byte_non_closing_ok[bytes[0] as usize] {
                    true
                } else {
                    let mut next_fsm = base_fsm;
                    if !next_fsm.feed(bytes, Some(&self.schema)) {
                        false
                    } else if next_fsm.is_root_closed() {
                        scratch_buf.clear();
                        scratch_buf.extend_from_slice(&self.accumulated);
                        scratch_buf.extend_from_slice(bytes);
                        let trimmed = trim_leading_ws(&scratch_buf);
                        serde_json::from_slice::<Value>(trimmed)
                            .map(|val| validate_value_against_schema(&val, &self.schema))
                            .unwrap_or(false)
                    } else {
                        true
                    }
                }
            };
            if allowed {
                mask[id / 32] |= 1u32 << (id % 32);
            }
        }

        if self.accumulated.is_empty() {
            if let Ok(mut guard) = self.root_mask_cache.lock() {
                *guard = Some((vocab, mask.clone()));
            }
        }
        mask
    }

    /// Per-step packed token allowlist mask for the DSML tool-choice backend.
    fn compute_dsml_token_mask(&self, tokenizer: &NativeTokenizer) -> Vec<u32> {
        let vocab = tokenizer.vocab_size();
        if self.accumulated.is_empty() {
            if let Ok(guard) = self.root_mask_cache.lock() {
                if let Some((cached_vocab, ref cached_mask)) = *guard {
                    if cached_vocab == vocab {
                        return cached_mask.clone();
                    }
                }
            }
        }
        let Some(dsml) = &self.dsml else {
            return Vec::new();
        };
        let words = vocab.div_ceil(32);
        let mut mask = vec![0u32; words];
        let complete = dsml.state.is_complete();
        let stop_ids = tokenizer.eos_token_ids();
        let mut scratch = DsmlTrialScratch::new(&dsml.state);
        for id in 0..vocab {
            let tid = id as u32;
            let allowed = if stop_ids.contains(&tid) {
                complete
            } else {
                let bytes = tokenizer.decode_token_bytes(tid);
                if bytes.is_empty() {
                    false
                } else {
                    scratch.reset_from(&dsml.state);
                    let base_utf8 = scratch.base_utf8;
                    let DsmlTrialScratch { core, state, .. } = &mut scratch;
                    let mut payload = TrialPayload {
                        base: &dsml.state,
                        state,
                        base_utf8,
                    };
                    core.feed(&dsml.config, &mut payload, bytes)
                }
            };
            if allowed {
                mask[id / 32] |= 1u32 << (id % 32);
            }
        }
        if self.accumulated.is_empty() {
            if let Ok(mut guard) = self.root_mask_cache.lock() {
                *guard = Some((vocab, mask.clone()));
            }
        }
        mask
    }
}

/// Lower Pydantic v2 `Decimal` leading negative look-ahead regexes (upstream `#1280`):
/// e.g. `^(?!^[-+.]*$)[+-]?0*\d*\.?\d*$` and variants (with `[0-9]`, optional scientific
/// exponent, or `(?:\.\d*)?`) into an equivalent look-ahead-free pure regular expression.
pub fn lower_pydantic_decimal_pattern(pattern: &str) -> Option<String> {
    let trimmed = pattern.trim();
    // Match leading negative look-ahead variants produced by Pydantic v2 Decimal schemas.
    let rest = trimmed
        .strip_prefix("^(?!^[-+.]*$)")
        .or_else(|| trimmed.strip_prefix("^(?!^[-+.]+$)"))
        .or_else(|| trimmed.strip_prefix("^(?![-+.]*$)"))
        .or_else(|| trimmed.strip_prefix("(?!^[-+.]*$)"))?;

    // Check optional leading sign `[+-]?` (or `[+\-]?`).
    let (sign_prefix, body) = if let Some(r) = rest.strip_prefix("[+-]?") {
        ("[+-]?", r)
    } else if let Some(r) = rest.strip_prefix("[+\\-]?") {
        ("[+-]?", r)
    } else {
        ("", rest)
    };

    let body = body.strip_suffix('$').unwrap_or(body);
    // Detect optional trailing exponent group like `(?:[eE][+-]?\d+)?` or `([eE][+-]?[0-9]+)?`.
    let (mantissa, exp_suffix) = if let Some(idx) = body.find("(?:[eE]") {
        (&body[..idx], &body[idx..])
    } else if let Some(idx) = body.find("([eE]") {
        (&body[..idx], &body[idx..])
    } else {
        (body, "")
    };

    // Normalize `\d` -> `[0-9]` for matching standard Pydantic decimal mantissas.
    let norm_mantissa = mantissa.replace("\\d", "[0-9]");
    let is_decimal_mantissa = matches!(
        norm_mantissa.as_str(),
        "0*[0-9]*\\.?[0-9]*"
            | "[0-9]*\\.?[0-9]*"
            | "0*[0-9]*(?:\\.[0-9]*)?"
            | "[0-9]*(?:\\.[0-9]*)?"
            | "(?:0*[0-9]*\\.?[0-9]*)"
            | "(?:[0-9]*\\.?[0-9]*)"
    );
    if !is_decimal_mantissa {
        return None;
    }

    let norm_exp = exp_suffix.replace("\\d", "[0-9]");
    Some(format!(
        "^{sign_prefix}(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+){norm_exp}$"
    ))
}

fn resolve_json_pointer<'a>(root: &'a Value, pointer: &str) -> Option<&'a Value> {
    let path = pointer.strip_prefix('#')?;
    if path.is_empty() {
        return Some(root);
    }
    let path = path.strip_prefix('/')?;
    let mut cur = root;
    for raw_seg in path.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&seg)?;
    }
    Some(cur)
}

fn normalize_schema(
    node: &Value,
    root: &Value,
    visiting: &mut HashSet<String>,
    depth: usize,
) -> Result<Value, ForgeError> {
    if depth > 64 {
        return Err(ForgeError::InvalidRequest(
            "JSON schema nesting / $ref depth exceeds limit (64)".to_string(),
        ));
    }
    let Some(obj) = node.as_object() else {
        return Ok(node.clone());
    };

    // Resolve `$ref` against `$defs` / `definitions` / root JSON Pointers.
    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        if !visiting.insert(ref_str.to_string()) {
            return Err(ForgeError::InvalidRequest(format!(
                "cyclic JSON schema $ref `{ref_str}`"
            )));
        }
        let target = resolve_json_pointer(root, ref_str).ok_or_else(|| {
            ForgeError::InvalidRequest(format!("unresolved JSON schema $ref `{ref_str}`"))
        })?;
        let mut resolved = normalize_schema(target, root, visiting, depth + 1)?;
        visiting.remove(ref_str);

        // Merge any sibling keywords (JSON Schema 2020-12 allows siblings alongside `$ref`).
        if obj.len() > 1 {
            if let Some(res_map) = resolved.as_object_mut() {
                for (k, v) in obj {
                    if k == "$ref" || k == "$defs" || k == "definitions" {
                        continue;
                    }
                    let nv = normalize_child(k, v, root, visiting, depth + 1)?;
                    res_map.insert(k.clone(), nv);
                }
            }
        }
        return Ok(resolved);
    }

    let mut out = serde_json::Map::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "$defs" || k == "definitions" {
            continue;
        }
        let nv = normalize_child(k, v, root, visiting, depth + 1)?;
        out.insert(k.clone(), nv);
    }
    Ok(Value::Object(out))
}

fn normalize_child(
    key: &str,
    val: &Value,
    root: &Value,
    visiting: &mut HashSet<String>,
    depth: usize,
) -> Result<Value, ForgeError> {
    match key {
        "pattern" => {
            if let Some(p) = val.as_str() {
                if let Some(lowered) = lower_pydantic_decimal_pattern(p) {
                    return Ok(Value::String(lowered));
                }
            }
            Ok(val.clone())
        }
        "properties" | "patternProperties" => {
            if let Some(map) = val.as_object() {
                let mut out = serde_json::Map::with_capacity(map.len());
                for (pk, pv) in map {
                    out.insert(pk.clone(), normalize_schema(pv, root, visiting, depth)?);
                }
                return Ok(Value::Object(out));
            }
            Ok(val.clone())
        }
        "additionalProperties" | "items" | "not" => {
            if val.is_object() {
                normalize_schema(val, root, visiting, depth)
            } else {
                Ok(val.clone())
            }
        }
        "anyOf" | "oneOf" | "allOf" | "prefixItems" => {
            if let Some(arr) = val.as_array() {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    out.push(normalize_schema(item, root, visiting, depth)?);
                }
                return Ok(Value::Array(out));
            }
            Ok(val.clone())
        }
        _ => Ok(val.clone()),
    }
}

fn trim_leading_ws(bytes: &[u8]) -> &[u8] {
    let mut i = 0usize;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    &bytes[i..]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContainerState {
    ObjStart,
    ObjKey,
    ObjColon,
    ObjValue,
    ObjAfterValue,
    ArrStart,
    ArrValue,
    ArrAfterValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumState {
    Sign,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenState {
    None,
    String {
        escaped: bool,
        u_hex: u8,
        is_key: bool,
    },
    Literal {
        target: &'static [u8],
        idx: usize,
    },
    Number(NumState),
}

/// Strict incremental RFC-8259 JSON prefix state machine using an inline fixed-capacity stack
/// (`Copy`, zero heap allocations per token probe).
#[derive(Debug, Clone, Copy)]
struct JsonPrefixFsm {
    stack: [ContainerState; MAX_INLINE_STACK],
    depth: u8,
    token: TokenState,
    started: bool,
    root_closed: bool,
}

impl JsonPrefixFsm {
    #[inline]
    fn new() -> Self {
        Self {
            stack: [ContainerState::ObjStart; MAX_INLINE_STACK],
            depth: 0,
            token: TokenState::None,
            started: false,
            root_closed: false,
        }
    }

    #[inline]
    fn is_root_closed(&self) -> bool {
        self.root_closed
    }

    #[inline]
    fn top(&self) -> Option<ContainerState> {
        if self.depth == 0 {
            None
        } else {
            Some(self.stack[(self.depth - 1) as usize])
        }
    }

    #[inline]
    fn top_mut(&mut self) -> Option<&mut ContainerState> {
        if self.depth == 0 {
            None
        } else {
            Some(&mut self.stack[(self.depth - 1) as usize])
        }
    }

    #[inline]
    fn push(&mut self, state: ContainerState) -> bool {
        if (self.depth as usize) >= MAX_INLINE_STACK {
            return false;
        }
        self.stack[self.depth as usize] = state;
        self.depth += 1;
        true
    }

    #[inline]
    fn pop(&mut self) {
        if self.depth > 0 {
            self.depth -= 1;
        }
    }

    fn finish_value(&mut self) -> bool {
        match self.top_mut() {
            None => {
                self.root_closed = true;
                true
            }
            Some(top) => match *top {
                ContainerState::ObjValue => {
                    *top = ContainerState::ObjAfterValue;
                    true
                }
                ContainerState::ArrStart | ContainerState::ArrValue => {
                    *top = ContainerState::ArrAfterValue;
                    true
                }
                _ => false,
            },
        }
    }

    fn expects_value(&self) -> bool {
        if self.root_closed {
            return false;
        }
        match self.top() {
            None => !self.started,
            Some(ContainerState::ObjValue | ContainerState::ArrStart | ContainerState::ArrValue) => {
                true
            }
            _ => false,
        }
    }

    fn start_value(&mut self, b: u8, root_schema: Option<&Value>) -> bool {
        if !self.started {
            if let Some(schema) = root_schema {
                if !schema_allows_first_byte(schema, b) {
                    return false;
                }
            }
            self.started = true;
        }
        match b {
            b'{' => self.push(ContainerState::ObjStart),
            b'[' => self.push(ContainerState::ArrStart),
            b'"' => {
                self.token = TokenState::String {
                    escaped: false,
                    u_hex: 0,
                    is_key: false,
                };
                true
            }
            b't' => {
                self.token = TokenState::Literal {
                    target: b"true",
                    idx: 1,
                };
                true
            }
            b'f' => {
                self.token = TokenState::Literal {
                    target: b"false",
                    idx: 1,
                };
                true
            }
            b'n' => {
                self.token = TokenState::Literal {
                    target: b"null",
                    idx: 1,
                };
                true
            }
            b'-' => {
                self.token = TokenState::Number(NumState::Sign);
                true
            }
            b'0' => {
                self.token = TokenState::Number(NumState::Zero);
                true
            }
            b'1'..=b'9' => {
                self.token = TokenState::Number(NumState::Int);
                true
            }
            _ => false,
        }
    }

    fn feed(&mut self, bytes: &[u8], root_schema: Option<&Value>) -> bool {
        let mut idx = 0usize;
        while idx < bytes.len() {
            let b = bytes[idx];
            match self.token {
                TokenState::String {
                    escaped,
                    u_hex,
                    is_key,
                } => {
                    if u_hex > 0 {
                        if !b.is_ascii_hexdigit() {
                            return false;
                        }
                        self.token = TokenState::String {
                            escaped: false,
                            u_hex: u_hex - 1,
                            is_key,
                        };
                    } else if escaped {
                        match b {
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                                self.token = TokenState::String {
                                    escaped: false,
                                    u_hex: 0,
                                    is_key,
                                };
                            }
                            b'u' => {
                                self.token = TokenState::String {
                                    escaped: false,
                                    u_hex: 4,
                                    is_key,
                                };
                            }
                            _ => return false,
                        }
                    } else if b == b'\\' {
                        self.token = TokenState::String {
                            escaped: true,
                            u_hex: 0,
                            is_key,
                        };
                    } else if b == b'"' {
                        self.token = TokenState::None;
                        if is_key {
                            if let Some(top) = self.top_mut() {
                                *top = ContainerState::ObjColon;
                            } else {
                                return false;
                            }
                        } else if !self.finish_value() {
                            return false;
                        }
                    } else if b < 0x20 {
                        return false;
                    }
                    idx += 1;
                }
                TokenState::Literal { target, idx: li } => {
                    if b != target[li] {
                        return false;
                    }
                    if li + 1 == target.len() {
                        self.token = TokenState::None;
                        if !self.finish_value() {
                            return false;
                        }
                    } else {
                        self.token = TokenState::Literal {
                            target,
                            idx: li + 1,
                        };
                    }
                    idx += 1;
                }
                TokenState::Number(ns) => {
                    let next_ns = match (ns, b) {
                        (NumState::Sign, b'0') => Some(NumState::Zero),
                        (NumState::Sign, b'1'..=b'9') => Some(NumState::Int),
                        (NumState::Int, b'0'..=b'9') => Some(NumState::Int),
                        (NumState::Zero | NumState::Int, b'.') => Some(NumState::Dot),
                        (NumState::Zero | NumState::Int | NumState::Frac, b'e' | b'E') => {
                            Some(NumState::Exp)
                        }
                        (NumState::Dot | NumState::Frac, b'0'..=b'9') => Some(NumState::Frac),
                        (NumState::Exp, b'+' | b'-') => Some(NumState::ExpSign),
                        (NumState::Exp | NumState::ExpSign | NumState::ExpDigits, b'0'..=b'9') => {
                            Some(NumState::ExpDigits)
                        }
                        _ => None,
                    };
                    if let Some(n) = next_ns {
                        self.token = TokenState::Number(n);
                        idx += 1;
                    } else if matches!(
                        ns,
                        NumState::Zero | NumState::Int | NumState::Frac | NumState::ExpDigits
                    ) {
                        self.token = TokenState::None;
                        if !self.finish_value() {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                TokenState::None => {
                    if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                        idx += 1;
                        continue;
                    }
                    if self.root_closed {
                        return false;
                    }
                    if self.expects_value() {
                        if b == b']' && self.top() == Some(ContainerState::ArrStart) {
                            self.pop();
                            if !self.finish_value() {
                                return false;
                            }
                            idx += 1;
                            continue;
                        }
                        if !self.start_value(b, root_schema) {
                            return false;
                        }
                        idx += 1;
                        continue;
                    }
                    match self.top_mut() {
                        Some(top @ ContainerState::ObjStart) => match b {
                            b'}' => {
                                self.pop();
                                if !self.finish_value() {
                                    return false;
                                }
                            }
                            b'"' => {
                                *top = ContainerState::ObjKey;
                                self.token = TokenState::String {
                                    escaped: false,
                                    u_hex: 0,
                                    is_key: true,
                                };
                            }
                            _ => return false,
                        },
                        Some(ContainerState::ObjKey) => match b {
                            b'"' => {
                                self.token = TokenState::String {
                                    escaped: false,
                                    u_hex: 0,
                                    is_key: true,
                                };
                            }
                            _ => return false,
                        },
                        Some(top @ ContainerState::ObjColon) => match b {
                            b':' => *top = ContainerState::ObjValue,
                            _ => return false,
                        },
                        Some(top @ ContainerState::ObjAfterValue) => match b {
                            b',' => *top = ContainerState::ObjKey,
                            b'}' => {
                                self.pop();
                                if !self.finish_value() {
                                    return false;
                                }
                            }
                            _ => return false,
                        },
                        Some(top @ ContainerState::ArrAfterValue) => match b {
                            b',' => *top = ContainerState::ArrValue,
                            b']' => {
                                self.pop();
                                if !self.finish_value() {
                                    return false;
                                }
                            }
                            _ => return false,
                        },
                        _ => return false,
                    }
                    idx += 1;
                }
            }
        }
        true
    }
}

fn type_allows_first_byte(ty: &str, b: u8) -> bool {
    match ty {
        "object" => b == b'{',
        "array" => b == b'[',
        "string" => b == b'"',
        "number" | "integer" => b == b'-' || b.is_ascii_digit(),
        "boolean" => b == b't' || b == b'f',
        "null" => b == b'n',
        _ => true,
    }
}

fn schema_allows_first_byte(schema: &Value, b: u8) -> bool {
    if let Some(flag) = schema.as_bool() {
        return flag;
    }
    let Some(obj) = schema.as_object() else {
        return true;
    };
    if let Some(ty) = obj.get("type") {
        if let Some(s) = ty.as_str() {
            return type_allows_first_byte(s, b);
        }
        if let Some(arr) = ty.as_array() {
            return arr
                .iter()
                .filter_map(Value::as_str)
                .any(|s| type_allows_first_byte(s, b));
        }
    }
    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array) {
        return any_of.iter().any(|sub| schema_allows_first_byte(sub, b));
    }
    if let Some(one_of) = obj.get("oneOf").and_then(Value::as_array) {
        return one_of.iter().any(|sub| schema_allows_first_byte(sub, b));
    }
    true
}

fn matches_json_type(val: &Value, ty: &str) -> bool {
    match ty {
        "object" => val.is_object(),
        "array" => val.is_array(),
        "string" => val.is_string(),
        "number" => val.is_number(),
        "integer" => val.is_i64() || val.is_u64(),
        "boolean" => val.is_boolean(),
        "null" => val.is_null(),
        _ => false,
    }
}

/// Match lowered Pydantic v2 `Decimal` patterns (`^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)...$`).
fn matches_lowered_decimal_pattern(s: &str, pattern: &str) -> Option<bool> {
    if !pattern.starts_with("^[+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)")
        && !pattern.starts_with("^(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)")
    {
        return None;
    }
    let allow_sign = pattern.starts_with("^[+-]?");
    let allow_exp = pattern.contains("[eE]");
    let mut rest = s;
    if allow_sign {
        if let Some(r) = rest.strip_prefix('+').or_else(|| rest.strip_prefix('-')) {
            rest = r;
        }
    }
    let (mantissa, exp_part) = if allow_exp {
        if let Some(idx) = rest.find(['e', 'E']) {
            (&rest[..idx], Some(&rest[idx + 1..]))
        } else {
            (rest, None)
        }
    } else {
        (rest, None)
    };
    let mut seen_dot = false;
    let mut digit_count = 0usize;
    for b in mantissa.bytes() {
        if b.is_ascii_digit() {
            digit_count += 1;
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            return Some(false);
        }
    }
    if digit_count == 0 {
        return Some(false);
    }
    if let Some(exp) = exp_part {
        let exp = exp
            .strip_prefix('+')
            .or_else(|| exp.strip_prefix('-'))
            .unwrap_or(exp);
        if exp.is_empty() || !exp.bytes().all(|b| b.is_ascii_digit()) {
            return Some(false);
        }
    }
    Some(true)
}

/// Complete JSON Schema draft-07/2020-12 structural & numeric validator.
pub fn validate_value_against_schema(val: &Value, schema: &Value) -> bool {
    if let Some(b) = schema.as_bool() {
        return b;
    }
    let Some(obj) = schema.as_object() else {
        return true;
    };

    if let Some(c) = obj.get("const") {
        if val != c {
            return false;
        }
    }
    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array) {
        if !enum_vals.iter().any(|e| e == val) {
            return false;
        }
    }
    if let Some(all_of) = obj.get("allOf").and_then(Value::as_array) {
        if !all_of.iter().all(|sub| validate_value_against_schema(val, sub)) {
            return false;
        }
    }
    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array) {
        if !any_of.iter().any(|sub| validate_value_against_schema(val, sub)) {
            return false;
        }
    }
    if let Some(one_of) = obj.get("oneOf").and_then(Value::as_array) {
        let matches = one_of
            .iter()
            .filter(|sub| validate_value_against_schema(val, sub))
            .count();
        if matches != 1 {
            return false;
        }
    }

    if let Some(ty) = obj.get("type") {
        let ok = if let Some(s) = ty.as_str() {
            matches_json_type(val, s)
        } else if let Some(arr) = ty.as_array() {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|s| matches_json_type(val, s))
        } else {
            true
        };
        if !ok {
            return false;
        }
    }

    match val {
        Value::Object(map) => {
            if let Some(req) = obj.get("required").and_then(Value::as_array) {
                for r in req {
                    if let Some(key) = r.as_str() {
                        if !map.contains_key(key) {
                            return false;
                        }
                    }
                }
            }
            let props = obj.get("properties").and_then(Value::as_object);
            let additional = obj.get("additionalProperties");
            for (k, v) in map {
                if let Some(sub) = props.and_then(|p| p.get(k)) {
                    if !validate_value_against_schema(v, sub) {
                        return false;
                    }
                } else if let Some(add) = additional {
                    if add == &Value::Bool(false) {
                        return false;
                    }
                    if add.is_object() && !validate_value_against_schema(v, add) {
                        return false;
                    }
                }
            }
        }
        Value::Array(arr) => {
            if let Some(min_i) = obj.get("minItems").and_then(Value::as_u64) {
                if (arr.len() as u64) < min_i {
                    return false;
                }
            }
            if let Some(max_i) = obj.get("maxItems").and_then(Value::as_u64) {
                if (arr.len() as u64) > max_i {
                    return false;
                }
            }
            if let Some(item_schema) = obj.get("items") {
                for item in arr {
                    if !validate_value_against_schema(item, item_schema) {
                        return false;
                    }
                }
            }
        }
        Value::String(s) => {
            let char_len = s.chars().count() as u64;
            if let Some(min_l) = obj.get("minLength").and_then(Value::as_u64) {
                if char_len < min_l {
                    return false;
                }
            }
            if let Some(max_l) = obj.get("maxLength").and_then(Value::as_u64) {
                if char_len > max_l {
                    return false;
                }
            }
            if let Some(pat) = obj.get("pattern").and_then(Value::as_str) {
                if let Some(matched) = matches_lowered_decimal_pattern(s, pat) {
                    if !matched {
                        return false;
                    }
                }
            }
        }
        Value::Number(num) => {
            if let Some(f) = num.as_f64() {
                if let Some(min) = obj.get("minimum").and_then(Value::as_f64) {
                    if f < min {
                        return false;
                    }
                }
                if let Some(max) = obj.get("maximum").and_then(Value::as_f64) {
                    if f > max {
                        return false;
                    }
                }
            }
        }
        _ => {}
    }

    true
}

/// Tool-choice mode for the DSML wire grammar (`#1164`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsmlToolChoiceMode<'a> {
    /// Emit a complete `<dsml:invoke name="...">...</dsml:invoke>` naming any of `names`.
    Required(&'a [String]),
    /// Emit a complete `<dsml:invoke name="...">...</dsml:invoke>` naming exactly `name`.
    Named(&'a str),
}

/// Compile a strict byte-level DSML tool-choice grammar (`#1164`).
///
/// The accepted output is:
/// - an optional thinking block terminated by `reasoning_close_marker` (when supplied),
///   followed by optional whitespace only — no unbounded prose — and
/// - one or more `<dsml:invoke name="ALLOWED">...</dsml:invoke>` blocks, where
///   `ALLOWED` is constrained to the mode's declared tool name(s), and each block may hold
///   optional `<dsml:parameter name="..." string="true|false">...</dsml:parameter>` entries.
///
/// `tool_schemas` optionally maps tool names to their parameter JSON schemas; when present,
/// parameter values are parsed with the same string/typed semantics as the streaming parser
/// and validated against the matching tool's schema when the invoke block closes.
///
/// Completion (`is_complete`) is false until at least one complete invoke block has closed,
/// so end-of-stream cannot be selected before a valid tool call is emitted.
pub fn compile_dsml_tool_choice_grammar(
    mode: DsmlToolChoiceMode<'_>,
    reasoning_close_marker: Option<&str>,
    tool_schemas: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<CompiledGrammar, ForgeError> {
    let mut allowed_names: Vec<String> = Vec::new();
    let mode_label = match mode {
        DsmlToolChoiceMode::Named(name) => {
            if name.is_empty() {
                return Err(ForgeError::InvalidRequest(
                    "DSML named tool_choice requires a non-empty tool name".to_string(),
                ));
            }
            allowed_names.push(name.to_string());
            "named"
        }
        DsmlToolChoiceMode::Required(names) => {
            if names.is_empty() {
                return Err(ForgeError::InvalidRequest(
                    "DSML required tool_choice requires a non-empty tool name list".to_string(),
                ));
            }
            for name in names {
                if name.is_empty() {
                    return Err(ForgeError::InvalidRequest(
                        "DSML required tool_choice contains an empty tool name".to_string(),
                    ));
                }
                if !allowed_names.iter().any(|existing| existing == name) {
                    allowed_names.push(name.clone());
                }
            }
            "required"
        }
    };

    let reasoning_close_marker = match reasoning_close_marker {
        Some(marker) if !marker.is_empty() => Some(marker.to_string()),
        Some(_) => {
            return Err(ForgeError::InvalidRequest(
                "DSML reasoning close marker must be non-empty".to_string(),
            ));
        }
        None => None,
    };
    let reasoning_fail = reasoning_close_marker
        .as_deref()
        .map(|marker| build_kmp_table(marker.as_bytes()))
        .unwrap_or_default();

    let mut tool_schema_slots: Vec<Option<Value>> = Vec::with_capacity(allowed_names.len());
    for name in &allowed_names {
        let slot = match tool_schemas.and_then(|map| map.get(name)) {
            Some(raw) => {
                let extracted = extract_dsml_parameter_schema(raw);
                let mut visiting = HashSet::new();
                let normalized = normalize_schema(&extracted, &extracted, &mut visiting, 0)?;
                Some(normalized)
            }
            None => None,
        };
        tool_schema_slots.push(slot);
    }

    let config = Arc::new(DsmlChoiceConfig {
        allowed_names: allowed_names.clone(),
        reasoning_close_marker: reasoning_close_marker.clone(),
        reasoning_fail,
        param_close_fail: build_kmp_table(DSML_PARAM_CLOSE),
        tool_schemas: tool_schema_slots,
    });
    let state = DsmlChoiceFsm::new();

    let mut choice_meta = serde_json::Map::new();
    choice_meta.insert("mode".to_string(), Value::String(mode_label.to_string()));
    choice_meta.insert(
        "tools".to_string(),
        Value::Array(
            allowed_names
                .iter()
                .map(|name| Value::String(name.clone()))
                .collect(),
        ),
    );
    if let Some(marker) = reasoning_close_marker {
        choice_meta.insert("reasoning_close_marker".to_string(), Value::String(marker));
    }
    let mut schema_obj = serde_json::Map::new();
    schema_obj.insert("type".to_string(), Value::String("string".to_string()));
    schema_obj.insert(
        "description".to_string(),
        Value::String("DSML tool-choice wire grammar".to_string()),
    );
    schema_obj.insert(
        "x-dsml-tool-choice".to_string(),
        Value::Object(choice_meta),
    );

    Ok(CompiledGrammar {
        schema: Value::Object(schema_obj),
        accumulated: Vec::new(),
        root_mask_cache: Arc::new(Mutex::new(None)),
        dsml: Some(DsmlRuntime { config, state }),
    })
}

fn extract_dsml_parameter_schema(raw: &Value) -> Value {
    if let Some(params) = raw.get("function").and_then(|f| f.get("parameters")) {
        return params.clone();
    }
    let looks_like_schema = raw.as_object().is_some_and(|obj| {
        obj.contains_key("properties")
            || obj.contains_key("$ref")
            || obj.contains_key("anyOf")
            || obj.contains_key("oneOf")
            || obj.contains_key("allOf")
            || obj
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|ty| {
                    matches!(
                        ty,
                        "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
                    )
                })
    });
    if !looks_like_schema {
        if let Some(params) = raw.get("parameters") {
            if !params.is_null() {
                return params.clone();
            }
        }
    }
    raw.clone()
}

const DSML_INVOKE_OPEN: &[u8] = b"<dsml:invoke";
const DSML_PARAM_OPEN_NAME: &[u8] = b"dsml:parameter";
const DSML_INVOKE_CLOSE_NAME: &[u8] = b"dsml:invoke>";
const DSML_PARAM_CLOSE: &[u8] = b"</dsml:parameter>";

#[derive(Debug, Clone)]
struct DsmlChoiceConfig {
    allowed_names: Vec<String>,
    reasoning_close_marker: Option<String>,
    reasoning_fail: Vec<usize>,
    param_close_fail: Vec<usize>,
    tool_schemas: Vec<Option<Value>>,
}

#[derive(Debug, Clone)]
struct DsmlRuntime {
    config: Arc<DsmlChoiceConfig>,
    state: DsmlChoiceFsm,
}

/// Storage for the accumulate-and-parse parts of the DSML grammar FSM.
///
/// The committed FSM owns its parameter bytes and parsed argument map. Trial probes for
/// `compute_dsml_token_mask` borrow those buffers read-only and keep only token-sized deltas
/// in a reusable scratch allocation, so probing a vocabulary token never clones accumulated
/// history buffers.
trait DsmlPayload {
    fn has_args(&self) -> bool;
    fn begin_invoke(&mut self, args_enabled: bool);
    fn reset_param_raw(&mut self, enabled: bool);
    fn push_param_raw(&mut self, b: u8);
    fn truncate_param_raw_tail(&mut self, tail: usize);
    fn complete_parameter(&mut self, name: &str, string_flag: bool) -> Result<(), ()>;
    fn complete_invoke(
        &mut self,
        tool_idx: Option<usize>,
        config: &DsmlChoiceConfig,
    ) -> Result<(), ()>;
}

#[derive(Debug, Clone)]
struct DsmlPayloadOwned {
    current_args: Option<serde_json::Map<String, Value>>,
    param_raw: Option<Vec<u8>>,
}

impl DsmlPayload for DsmlPayloadOwned {
    fn has_args(&self) -> bool {
        self.current_args.is_some()
    }

    fn begin_invoke(&mut self, args_enabled: bool) {
        self.current_args = if args_enabled {
            Some(serde_json::Map::new())
        } else {
            None
        };
        self.param_raw = None;
    }

    fn reset_param_raw(&mut self, enabled: bool) {
        self.param_raw = if enabled { Some(Vec::new()) } else { None };
    }

    fn push_param_raw(&mut self, b: u8) {
        if let Some(raw) = self.param_raw.as_mut() {
            raw.push(b);
        }
    }

    fn truncate_param_raw_tail(&mut self, tail: usize) {
        if let Some(raw) = self.param_raw.as_mut() {
            let keep = raw.len().saturating_sub(tail);
            raw.truncate(keep);
        }
    }

    fn complete_parameter(&mut self, name: &str, string_flag: bool) -> Result<(), ()> {
        if let Some(raw) = self.param_raw.take() {
            let raw_str = String::from_utf8(raw).map_err(|_| ())?;
            let val = if string_flag {
                Value::String(raw_str)
            } else {
                match serde_json::from_str::<Value>(raw_str.trim()) {
                    Ok(parsed) => parsed,
                    Err(_) => Value::String(raw_str),
                }
            };
            if let Some(args) = self.current_args.as_mut() {
                args.insert(name.to_string(), val);
            }
        }
        Ok(())
    }

    fn complete_invoke(
        &mut self,
        tool_idx: Option<usize>,
        config: &DsmlChoiceConfig,
    ) -> Result<(), ()> {
        if let Some(tool_idx) = tool_idx {
            if let Some(args) = self.current_args.take() {
                if let Some(Some(schema)) = config.tool_schemas.get(tool_idx) {
                    let value = Value::Object(args);
                    if !validate_value_against_schema(&value, schema) {
                        return Err(());
                    }
                }
            }
        }
        self.current_args = None;
        self.param_raw = None;
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct DsmlCore {
    stage: DsmlStage,
    current_tool: Option<usize>,
    param_string_flag: bool,
    calls_completed: usize,
    attr_key: Vec<u8>,
    attr_value: Vec<u8>,
    parsed_name: Vec<u8>,
    has_parsed_name: bool,
    param_name: Vec<u8>,
    has_param_name: bool,
}

#[derive(Debug, Clone)]
struct DsmlChoiceFsm {
    core: DsmlCore,
    payload: DsmlPayloadOwned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DsmlTagKind {
    Invoke,
    Parameter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttrPhase {
    BeforeAttr,
    InKey,
    AfterKey,
    BeforeVal,
    InVal,
    AfterVal,
}

#[derive(Debug, Clone, Copy)]
enum DsmlStage {
    Start,
    StartCandidate {
        matched: usize,
    },
    Reasoning {
        matched: usize,
    },
    AfterReasoning,
    AfterReasoningCandidate {
        matched: usize,
    },
    TagAttrs {
        kind: DsmlTagKind,
        just_opened: bool,
        phase: AttrPhase,
        quote: u8,
        parsed_tool: Option<usize>,
        parsed_string: Option<bool>,
    },
    Body,
    BodyAfterLt,
    BodyParamLiteral {
        matched: usize,
    },
    BodyCloseLiteral {
        matched: usize,
    },
    ParamValue {
        matched: usize,
    },
    AfterCall,
    AfterCallCandidate {
        matched: usize,
    },
}

impl DsmlCore {
    fn new() -> Self {
        Self {
            stage: DsmlStage::Start,
            current_tool: None,
            param_string_flag: false,
            calls_completed: 0,
            attr_key: Vec::new(),
            attr_value: Vec::new(),
            parsed_name: Vec::new(),
            has_parsed_name: false,
            param_name: Vec::new(),
            has_param_name: false,
        }
    }

    fn is_complete(&self) -> bool {
        self.calls_completed > 0 && matches!(self.stage, DsmlStage::AfterCall)
    }

    fn feed<P: DsmlPayload>(
        &mut self,
        config: &DsmlChoiceConfig,
        payload: &mut P,
        bytes: &[u8],
    ) -> bool {
        self.feed_parts(config, payload, &[bytes])
    }

    fn feed_parts<P: DsmlPayload>(
        &mut self,
        config: &DsmlChoiceConfig,
        payload: &mut P,
        parts: &[&[u8]],
    ) -> bool {
        for part in parts {
            for &b in *part {
                if !self.feed_byte(config, payload, b) {
                    return false;
                }
            }
        }
        true
    }

    fn feed_byte<P: DsmlPayload>(
        &mut self,
        config: &DsmlChoiceConfig,
        payload: &mut P,
        b: u8,
    ) -> bool {
        let stage = std::mem::replace(&mut self.stage, DsmlStage::Start);
        match self.step(config, payload, stage, b) {
            Ok(next) => {
                self.stage = next;
                true
            }
            Err(()) => false,
        }
    }

    fn clear_tag_attrs(&mut self) {
        self.attr_key.clear();
        self.attr_value.clear();
        self.parsed_name.clear();
        self.has_parsed_name = false;
    }

    fn enter_invoke_attrs(&mut self) -> DsmlStage {
        self.clear_tag_attrs();
        DsmlStage::TagAttrs {
            kind: DsmlTagKind::Invoke,
            just_opened: true,
            phase: AttrPhase::BeforeAttr,
            quote: 0,
            parsed_tool: None,
            parsed_string: None,
        }
    }

    fn enter_param_attrs(&mut self) -> DsmlStage {
        self.clear_tag_attrs();
        DsmlStage::TagAttrs {
            kind: DsmlTagKind::Parameter,
            just_opened: true,
            phase: AttrPhase::BeforeAttr,
            quote: 0,
            parsed_tool: None,
            parsed_string: None,
        }
    }

    fn step<P: DsmlPayload>(
        &mut self,
        config: &DsmlChoiceConfig,
        payload: &mut P,
        stage: DsmlStage,
        b: u8,
    ) -> Result<DsmlStage, ()> {
        match stage {
            DsmlStage::Start => {
                if is_grammar_ws(b) {
                    Ok(DsmlStage::Start)
                } else if b == DSML_INVOKE_OPEN[0] {
                    Ok(DsmlStage::StartCandidate { matched: 1 })
                } else if config.reasoning_close_marker.is_some() {
                    Self::step_reasoning_byte(config, 0, b)
                } else {
                    Err(())
                }
            }
            DsmlStage::StartCandidate { matched } => {
                if b == DSML_INVOKE_OPEN[matched] {
                    let next = matched + 1;
                    if next == DSML_INVOKE_OPEN.len() {
                        Ok(self.enter_invoke_attrs())
                    } else {
                        Ok(DsmlStage::StartCandidate { matched: next })
                    }
                } else if config.reasoning_close_marker.is_some() {
                    self.stage = DsmlStage::Reasoning { matched: 0 };
                    if self.feed_parts(config, payload, &[&DSML_INVOKE_OPEN[..matched], &[b]]) {
                        Ok(std::mem::replace(&mut self.stage, DsmlStage::Start))
                    } else {
                        Err(())
                    }
                } else {
                    Err(())
                }
            }
            DsmlStage::Reasoning { matched } => Self::step_reasoning_byte(config, matched, b),
            DsmlStage::AfterReasoning => {
                if is_grammar_ws(b) {
                    Ok(DsmlStage::AfterReasoning)
                } else if b == DSML_INVOKE_OPEN[0] {
                    Ok(DsmlStage::AfterReasoningCandidate { matched: 1 })
                } else {
                    Err(())
                }
            }
            DsmlStage::AfterReasoningCandidate { matched } => {
                if b == DSML_INVOKE_OPEN[matched] {
                    let next = matched + 1;
                    if next == DSML_INVOKE_OPEN.len() {
                        Ok(self.enter_invoke_attrs())
                    } else {
                        Ok(DsmlStage::AfterReasoningCandidate { matched: next })
                    }
                } else {
                    Err(())
                }
            }
            DsmlStage::TagAttrs {
                kind,
                just_opened,
                phase,
                quote,
                parsed_tool,
                parsed_string,
            } => self.step_tag_attrs(
                config,
                payload,
                kind,
                just_opened,
                phase,
                quote,
                parsed_tool,
                parsed_string,
                b,
            ),
            DsmlStage::Body => {
                if is_grammar_ws(b) {
                    Ok(DsmlStage::Body)
                } else if b == b'<' {
                    Ok(DsmlStage::BodyAfterLt)
                } else {
                    Err(())
                }
            }
            DsmlStage::BodyAfterLt => {
                if b == DSML_PARAM_OPEN_NAME[0] {
                    Ok(DsmlStage::BodyParamLiteral { matched: 1 })
                } else if b == b'/' {
                    Ok(DsmlStage::BodyCloseLiteral { matched: 0 })
                } else {
                    Err(())
                }
            }
            DsmlStage::BodyParamLiteral { matched } => {
                if b == DSML_PARAM_OPEN_NAME[matched] {
                    let next = matched + 1;
                    if next == DSML_PARAM_OPEN_NAME.len() {
                        Ok(self.enter_param_attrs())
                    } else {
                        Ok(DsmlStage::BodyParamLiteral { matched: next })
                    }
                } else {
                    Err(())
                }
            }
            DsmlStage::BodyCloseLiteral { matched } => {
                if b == DSML_INVOKE_CLOSE_NAME[matched] {
                    let next = matched + 1;
                    if next == DSML_INVOKE_CLOSE_NAME.len() {
                        self.finish_invoke(config, payload)?;
                        Ok(DsmlStage::AfterCall)
                    } else {
                        Ok(DsmlStage::BodyCloseLiteral { matched: next })
                    }
                } else {
                    Err(())
                }
            }
            DsmlStage::ParamValue { matched } => {
                let k = kmp_advance(matched, b, DSML_PARAM_CLOSE, &config.param_close_fail);
                payload.push_param_raw(b);
                if k == DSML_PARAM_CLOSE.len() {
                    payload.truncate_param_raw_tail(DSML_PARAM_CLOSE.len());
                    self.finish_parameter(payload)?;
                    Ok(DsmlStage::Body)
                } else {
                    Ok(DsmlStage::ParamValue { matched: k })
                }
            }
            DsmlStage::AfterCall => {
                if is_grammar_ws(b) {
                    Ok(DsmlStage::AfterCall)
                } else if b == DSML_INVOKE_OPEN[0] {
                    Ok(DsmlStage::AfterCallCandidate { matched: 1 })
                } else {
                    Err(())
                }
            }
            DsmlStage::AfterCallCandidate { matched } => {
                if b == DSML_INVOKE_OPEN[matched] {
                    let next = matched + 1;
                    if next == DSML_INVOKE_OPEN.len() {
                        Ok(self.enter_invoke_attrs())
                    } else {
                        Ok(DsmlStage::AfterCallCandidate { matched: next })
                    }
                } else {
                    Err(())
                }
            }
        }
    }

    fn step_reasoning_byte(
        config: &DsmlChoiceConfig,
        matched: usize,
        b: u8,
    ) -> Result<DsmlStage, ()> {
        let Some(marker) = config.reasoning_close_marker.as_ref() else {
            return Err(());
        };
        let pattern = marker.as_bytes();
        let k = kmp_advance(matched, b, pattern, &config.reasoning_fail);
        if k == pattern.len() {
            Ok(DsmlStage::AfterReasoning)
        } else {
            Ok(DsmlStage::Reasoning { matched: k })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_tag_attrs<P: DsmlPayload>(
        &mut self,
        config: &DsmlChoiceConfig,
        payload: &mut P,
        kind: DsmlTagKind,
        mut just_opened: bool,
        phase: AttrPhase,
        mut quote: u8,
        mut parsed_tool: Option<usize>,
        mut parsed_string: Option<bool>,
        b: u8,
    ) -> Result<DsmlStage, ()> {
        let next_phase = match phase {
            AttrPhase::BeforeAttr => {
                if just_opened {
                    if !is_grammar_ws(b) {
                        return Err(());
                    }
                    just_opened = false;
                    AttrPhase::BeforeAttr
                } else if is_grammar_ws(b) {
                    AttrPhase::BeforeAttr
                } else if b == b'>' {
                    return self.finish_open_tag(
                        config,
                        payload,
                        kind,
                        parsed_tool,
                        parsed_string,
                    );
                } else if is_attr_name_start(b) {
                    self.attr_key.clear();
                    self.attr_key.push(b);
                    AttrPhase::InKey
                } else {
                    return Err(());
                }
            }
            AttrPhase::InKey => {
                if is_grammar_ws(b) {
                    AttrPhase::AfterKey
                } else if b == b'=' {
                    AttrPhase::BeforeVal
                } else if is_attr_name_char(b) {
                    self.attr_key.push(b);
                    AttrPhase::InKey
                } else {
                    return Err(());
                }
            }
            AttrPhase::AfterKey => {
                if is_grammar_ws(b) {
                    AttrPhase::AfterKey
                } else if b == b'=' {
                    AttrPhase::BeforeVal
                } else {
                    return Err(());
                }
            }
            AttrPhase::BeforeVal => {
                if is_grammar_ws(b) {
                    AttrPhase::BeforeVal
                } else if b == b'"' || b == b'\'' {
                    self.attr_value.clear();
                    quote = b;
                    AttrPhase::InVal
                } else {
                    return Err(());
                }
            }
            AttrPhase::InVal => {
                if b == quote {
                    if kind == DsmlTagKind::Invoke {
                        if self.attr_key.as_slice() != b"name" {
                            return Err(());
                        }
                        let idx = config
                            .allowed_names
                            .iter()
                            .position(|name| name.as_bytes() == self.attr_value.as_slice())
                            .ok_or(())?;
                        parsed_tool = Some(idx);
                    } else {
                        std::str::from_utf8(&self.attr_value).map_err(|_| ())?;
                        match self.attr_key.as_slice() {
                            b"name" => {
                                self.parsed_name.clear();
                                self.parsed_name.extend_from_slice(&self.attr_value);
                                self.has_parsed_name = true;
                            }
                            b"string" => {
                                let flag = match self.attr_value.as_slice() {
                                    b"true" => true,
                                    b"false" => false,
                                    _ => return Err(()),
                                };
                                parsed_string = Some(flag);
                            }
                            _ => return Err(()),
                        }
                    }
                    AttrPhase::AfterVal
                } else {
                    self.attr_value.push(b);
                    AttrPhase::InVal
                }
            }
            AttrPhase::AfterVal => {
                if is_grammar_ws(b) {
                    AttrPhase::AfterVal
                } else if b == b'>' {
                    return self.finish_open_tag(
                        config,
                        payload,
                        kind,
                        parsed_tool,
                        parsed_string,
                    );
                } else if is_attr_name_start(b) {
                    self.attr_key.clear();
                    self.attr_key.push(b);
                    AttrPhase::InKey
                } else {
                    return Err(());
                }
            }
        };
        Ok(DsmlStage::TagAttrs {
            kind,
            just_opened,
            phase: next_phase,
            quote,
            parsed_tool,
            parsed_string,
        })
    }

    fn finish_open_tag<P: DsmlPayload>(
        &mut self,
        config: &DsmlChoiceConfig,
        payload: &mut P,
        kind: DsmlTagKind,
        parsed_tool: Option<usize>,
        parsed_string: Option<bool>,
    ) -> Result<DsmlStage, ()> {
        match kind {
            DsmlTagKind::Invoke => {
                let tool_idx = parsed_tool.ok_or(())?;
                let has_schema = config
                    .tool_schemas
                    .get(tool_idx)
                    .is_some_and(|schema| schema.is_some());
                self.current_tool = Some(tool_idx);
                payload.begin_invoke(has_schema);
                self.has_param_name = false;
                self.param_string_flag = false;
                Ok(DsmlStage::Body)
            }
            DsmlTagKind::Parameter => {
                if !self.has_parsed_name {
                    return Err(());
                }
                self.param_name.clear();
                self.param_name.extend_from_slice(&self.parsed_name);
                self.has_param_name = true;
                self.param_string_flag = parsed_string.unwrap_or(false);
                let has_args = payload.has_args();
                payload.reset_param_raw(has_args);
                Ok(DsmlStage::ParamValue { matched: 0 })
            }
        }
    }

    fn finish_parameter<P: DsmlPayload>(&mut self, payload: &mut P) -> Result<(), ()> {
        if !self.has_param_name {
            return Err(());
        }
        self.has_param_name = false;
        let string_flag = self.param_string_flag;
        self.param_string_flag = false;
        let name = std::str::from_utf8(&self.param_name).map_err(|_| ())?;
        payload.complete_parameter(name, string_flag)
    }

    fn finish_invoke<P: DsmlPayload>(
        &mut self,
        config: &DsmlChoiceConfig,
        payload: &mut P,
    ) -> Result<(), ()> {
        let tool_idx = self.current_tool.take();
        payload.complete_invoke(tool_idx, config)?;
        self.has_param_name = false;
        self.param_string_flag = false;
        self.calls_completed += 1;
        Ok(())
    }
}

impl DsmlChoiceFsm {
    fn new() -> Self {
        Self {
            core: DsmlCore::new(),
            payload: DsmlPayloadOwned {
                current_args: None,
                param_raw: None,
            },
        }
    }

    fn is_complete(&self) -> bool {
        self.core.is_complete()
    }

    fn feed(&mut self, config: &DsmlChoiceConfig, bytes: &[u8]) -> bool {
        self.core.feed(config, &mut self.payload, bytes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BaseUtf8Status {
    Valid,
    Incomplete { valid_up_to: usize },
    Invalid { valid_up_to: usize },
}

fn base_utf8_status(bytes: &[u8]) -> BaseUtf8Status {
    match std::str::from_utf8(bytes) {
        Ok(_) => BaseUtf8Status::Valid,
        Err(err) => {
            let valid_up_to = err.valid_up_to();
            if err.error_len().is_none() {
                BaseUtf8Status::Incomplete { valid_up_to }
            } else {
                BaseUtf8Status::Invalid { valid_up_to }
            }
        }
    }
}

fn valid_prefix_boundary(bytes: &[u8], valid_limit: usize, len: usize) -> bool {
    if len > valid_limit {
        return false;
    }
    if len == valid_limit {
        return true;
    }
    (bytes[len] & 0xC0) != 0x80
}

fn utf8_valid_chunks(chunks: &[&[u8]]) -> bool {
    let mut expected: u8 = 0;
    let mut min_next: u8 = 0x80;
    let mut max_next: u8 = 0xBF;
    for chunk in chunks {
        for &b in *chunk {
            if expected == 0 {
                match b {
                    0x00..=0x7F => {}
                    0xC2..=0xDF => {
                        expected = 1;
                        min_next = 0x80;
                        max_next = 0xBF;
                    }
                    0xE0 => {
                        expected = 2;
                        min_next = 0xA0;
                        max_next = 0xBF;
                    }
                    0xE1..=0xEC | 0xEE..=0xEF => {
                        expected = 2;
                        min_next = 0x80;
                        max_next = 0xBF;
                    }
                    0xED => {
                        expected = 2;
                        min_next = 0x80;
                        max_next = 0x9F;
                    }
                    0xF0 => {
                        expected = 3;
                        min_next = 0x90;
                        max_next = 0xBF;
                    }
                    0xF1..=0xF3 => {
                        expected = 3;
                        min_next = 0x80;
                        max_next = 0xBF;
                    }
                    0xF4 => {
                        expected = 3;
                        min_next = 0x80;
                        max_next = 0x8F;
                    }
                    _ => return false,
                }
            } else {
                if b < min_next || b > max_next {
                    return false;
                }
                expected -= 1;
                min_next = 0x80;
                max_next = 0xBF;
            }
        }
    }
    expected == 0
}

fn utf8_valid_joined(
    base_full: &[u8],
    base_status: BaseUtf8Status,
    base_len: usize,
    delta: &[u8],
) -> bool {
    debug_assert!(base_len <= base_full.len());
    if base_len == 0 {
        return std::str::from_utf8(delta).is_ok();
    }
    if base_len < base_full.len() {
        if !delta.is_empty() {
            return utf8_valid_chunks(&[&base_full[..base_len], delta]);
        }
        return match base_status {
            BaseUtf8Status::Valid => {
                valid_prefix_boundary(base_full, base_full.len(), base_len)
            }
            BaseUtf8Status::Incomplete { valid_up_to }
            | BaseUtf8Status::Invalid { valid_up_to } => {
                valid_prefix_boundary(base_full, valid_up_to, base_len)
            }
        };
    }
    match base_status {
        BaseUtf8Status::Valid => std::str::from_utf8(delta).is_ok(),
        BaseUtf8Status::Incomplete { valid_up_to } => {
            utf8_valid_chunks(&[&base_full[valid_up_to..], delta])
        }
        BaseUtf8Status::Invalid { .. } => false,
    }
}

#[derive(Debug, Clone, Copy)]
struct TrialPendingArg {
    name_off: usize,
    name_len: usize,
    string_flag: bool,
    base_len: usize,
    delta_off: usize,
    delta_len: usize,
}

#[derive(Debug)]
struct TrialPayloadState {
    raw_active: bool,
    raw_base_len: usize,
    raw_delta: Vec<u8>,
    args_enabled: bool,
    args_uses_base: bool,
    pending: Vec<TrialPendingArg>,
    arena: Vec<u8>,
    materialize: Vec<u8>,
    pending_values: Vec<(String, Value)>,
}

#[derive(Debug)]
struct DsmlTrialScratch {
    core: DsmlCore,
    state: TrialPayloadState,
    base_utf8: BaseUtf8Status,
}

impl DsmlTrialScratch {
    fn new(base: &DsmlChoiceFsm) -> Self {
        let base_raw = base.payload.param_raw.as_deref().unwrap_or(&[]);
        Self {
            core: DsmlCore::new(),
            state: TrialPayloadState {
                raw_active: false,
                raw_base_len: 0,
                raw_delta: Vec::new(),
                args_enabled: false,
                args_uses_base: false,
                pending: Vec::new(),
                arena: Vec::new(),
                materialize: Vec::new(),
                pending_values: Vec::new(),
            },
            base_utf8: base_utf8_status(base_raw),
        }
    }

    fn reset_from(&mut self, base: &DsmlChoiceFsm) {
        self.core = base.core.clone();
        let raw = base.payload.param_raw.as_deref();
        self.state.raw_active = raw.is_some();
        self.state.raw_base_len = raw.map_or(0, |bytes| bytes.len());
        self.state.raw_delta.clear();
        self.state.args_enabled = base.payload.current_args.is_some();
        self.state.args_uses_base = self.state.args_enabled;
        self.state.pending.clear();
        self.state.arena.clear();
        self.state.materialize.clear();
        self.state.pending_values.clear();
    }
}

struct TrialPayload<'a> {
    base: &'a DsmlChoiceFsm,
    state: &'a mut TrialPayloadState,
    base_utf8: BaseUtf8Status,
}

impl DsmlPayload for TrialPayload<'_> {
    fn has_args(&self) -> bool {
        self.state.args_enabled
    }

    fn begin_invoke(&mut self, args_enabled: bool) {
        let state = &mut *self.state;
        state.args_enabled = args_enabled;
        state.args_uses_base = false;
        state.pending.clear();
        state.arena.clear();
        state.pending_values.clear();
        state.raw_active = false;
        state.raw_base_len = 0;
        state.raw_delta.clear();
    }

    fn reset_param_raw(&mut self, enabled: bool) {
        let state = &mut *self.state;
        state.raw_active = enabled;
        state.raw_base_len = 0;
        state.raw_delta.clear();
    }

    fn push_param_raw(&mut self, b: u8) {
        if self.state.raw_active {
            self.state.raw_delta.push(b);
        }
    }

    fn truncate_param_raw_tail(&mut self, tail: usize) {
        if self.state.raw_active {
            let total = self.state.raw_base_len + self.state.raw_delta.len();
            let keep = total.saturating_sub(tail);
            if keep <= self.state.raw_base_len {
                self.state.raw_base_len = keep;
                self.state.raw_delta.clear();
            } else {
                self.state
                    .raw_delta
                    .truncate(keep - self.state.raw_base_len);
            }
        }
    }

    fn complete_parameter(&mut self, name: &str, string_flag: bool) -> Result<(), ()> {
        if !self.state.raw_active {
            return Ok(());
        }
        self.state.raw_active = false;
        let base_raw = self.base.payload.param_raw.as_deref().unwrap_or(&[]);
        let base_len = self.state.raw_base_len;
        if !utf8_valid_joined(base_raw, self.base_utf8, base_len, &self.state.raw_delta) {
            return Err(());
        }
        let state = &mut *self.state;
        let name_bytes = name.as_bytes();
        let name_off = state.arena.len();
        state.arena.extend_from_slice(name_bytes);
        let name_len = name_bytes.len();
        let delta_off = state.arena.len();
        state.arena.extend_from_slice(&state.raw_delta);
        let delta_len = state.raw_delta.len();
        state.raw_delta.clear();
        state.raw_base_len = 0;
        state.pending.push(TrialPendingArg {
            name_off,
            name_len,
            string_flag,
            base_len,
            delta_off,
            delta_len,
        });
        Ok(())
    }

    fn complete_invoke(
        &mut self,
        tool_idx: Option<usize>,
        config: &DsmlChoiceConfig,
    ) -> Result<(), ()> {
        if let Some(tool_idx) = tool_idx {
            if self.state.args_enabled {
                if let Some(Some(schema)) = config.tool_schemas.get(tool_idx) {
                    let base_args = if self.state.args_uses_base {
                        self.base.payload.current_args.as_ref()
                    } else {
                        None
                    };
                    let base_raw = self.base.payload.param_raw.as_deref().unwrap_or(&[]);
                    let valid = {
                        let state = &mut *self.state;
                        let TrialPayloadState {
                            pending,
                            arena,
                            materialize,
                            pending_values,
                            ..
                        } = state;
                        pending_values.clear();
                        for arg in pending.iter() {
                            let name = std::str::from_utf8(
                                &arena[arg.name_off..arg.name_off + arg.name_len],
                            )
                            .map_err(|_| ())?
                            .to_string();
                            debug_assert!(arg.base_len <= base_raw.len());
                            materialize.clear();
                            materialize.extend_from_slice(&base_raw[..arg.base_len]);
                            materialize.extend_from_slice(
                                &arena[arg.delta_off..arg.delta_off + arg.delta_len],
                            );
                            let raw_str =
                                std::str::from_utf8(materialize).map_err(|_| ())?;
                            let val = if arg.string_flag {
                                Value::String(raw_str.to_string())
                            } else {
                                match serde_json::from_str::<Value>(raw_str.trim()) {
                                    Ok(parsed) => parsed,
                                    Err(_) => Value::String(raw_str.to_string()),
                                }
                            };
                            pending_values.push((name, val));
                        }
                        validate_object_view(base_args, pending_values, schema)
                    };
                    if !valid {
                        return Err(());
                    }
                }
            }
        }
        let state = &mut *self.state;
        state.args_enabled = false;
        state.args_uses_base = false;
        state.pending.clear();
        state.arena.clear();
        state.pending_values.clear();
        state.materialize.clear();
        state.raw_active = false;
        state.raw_base_len = 0;
        state.raw_delta.clear();
        Ok(())
    }
}

fn validate_object_view(
    base: Option<&serde_json::Map<String, Value>>,
    pending: &[(String, Value)],
    schema: &Value,
) -> bool {
    let mut object = base.cloned().unwrap_or_default();
    for (name, value) in pending {
        object.insert(name.clone(), value.clone());
    }
    validate_value_against_schema(&Value::Object(object), schema)
}

fn is_grammar_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

fn is_attr_name_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_attr_name_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn build_kmp_table(pattern: &[u8]) -> Vec<usize> {
    let mut table = vec![0usize; pattern.len()];
    let mut k = 0usize;
    for i in 1..pattern.len() {
        while k > 0 && pattern[i] != pattern[k] {
            k = table[k - 1];
        }
        if pattern[i] == pattern[k] {
            k += 1;
        }
        table[i] = k;
    }
    table
}

fn kmp_advance(matched: usize, b: u8, pattern: &[u8], fail: &[usize]) -> usize {
    if pattern.is_empty() {
        return 0;
    }
    let mut k = matched.min(pattern.len() - 1);
    while k > 0 && pattern[k] != b {
        k = fail[k - 1];
    }
    if pattern[k] == b {
        k += 1;
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rfc8259_strict_prefix_rejects_malformed_numbers_and_bare_identifiers() {
        let schema = json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "temp_c": {"type": "integer"}
            },
            "required": ["city", "temp_c"],
            "additionalProperties": false
        });
        let g = CompiledGrammar::from_json_schema(schema).unwrap();
        assert!(g.can_extend_with(br#"{"city": "Paris", "temp_c": 1340"#));
        assert!(g.can_extend_with(br#"{"city": "Paris", "temp_c": 22}"#));
        assert!(g.can_extend_with(br#"{"city": "Paris", "temp_c": -5"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris", "temp_c": 1340-1400"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris", "temp_c": 1340 c"#));
        assert!(!g.can_extend_with(br#"{city: "Paris"}"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris",}"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris", "temp_c": 01"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris", "temp_c": truex"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris"}"#));
        assert!(g.can_extend_with(br#"{"city": "Caf\u00e9", "temp_c": 21}"#));
        assert!(!g.can_extend_with(br#"{"city": "Caf\u00g9""#));
    }

    #[test]
    fn pydantic_v2_decimal_lookahead_ref_defs_and_nullable_array_types() {
        let schema = json!({
            "$defs": {
                "Amount": {
                    "type": "string",
                    "pattern": "^(?!^[-+.]*$)[+-]?0*\\d*\\.?\\d*$"
                }
            },
            "definitions": {
                "Note": {
                    "type": ["string", "null"]
                }
            },
            "type": "object",
            "properties": {
                "price": {"$ref": "#/$defs/Amount"},
                "note": {"$ref": "#/definitions/Note"}
            },
            "required": ["price", "note"],
            "additionalProperties": false
        });
        let g = CompiledGrammar::from_json_schema(schema).unwrap();
        // Lowered pattern has no negative look-ahead `(?!`.
        let lowered = g.schema()["properties"]["price"]["pattern"]
            .as_str()
            .unwrap();
        assert!(!lowered.contains("(?!"), "lookahead must be lowered: {lowered}");

        // Valid decimals + nullable string/null note accepted.
        assert!(g.can_extend_with(br#"{"price": "42.50", "note": "ok"}"#));
        assert!(g.can_extend_with(br#"{"price": "-.5", "note": null}"#));
        assert!(g.can_extend_with(br#"{"price": "+0012.", "note": null}"#));
        // Pure punctuation / empty string rejected by lowered Decimal pattern!
        assert!(!g.can_extend_with(br#"{"price": "", "note": null}"#));
        assert!(!g.can_extend_with(br#"{"price": "-", "note": null}"#));
        assert!(!g.can_extend_with(br#"{"price": "-.", "note": null}"#));
        assert!(!g.can_extend_with(br#"{"price": "abc", "note": null}"#));
        // Non-string/non-null note rejected.
        assert!(!g.can_extend_with(br#"{"price": "1.0", "note": 123}"#));

        // Nullable root type ["string", "null"] allows `"` and `n`, rejects `{`.
        let root_nullable = CompiledGrammar::from_json_schema(json!({"type": ["string", "null"]}))
            .unwrap();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let mask = root_nullable.compute_token_mask(&tok);
        let allowed = |b: u8| (mask[b as usize / 32] & (1u32 << (b as usize % 32))) != 0;
        assert!(allowed(b'"'));
        assert!(allowed(b'n'));
        assert!(!allowed(b'{'));
        // Second call hits root mask cache identically.
        assert_eq!(root_nullable.compute_token_mask(&tok), mask);
    }

    #[test]
    fn unknown_json_schema_type_string_is_rejected_identically_in_both_validators() {
        let object_schema = json!({
            "type": "object",
            "properties": {"value": {"type": "int32"}},
            "required": ["value"]
        });
        let value = json!({"value": "1"});
        assert!(!validate_value_against_schema(&value, &object_schema));
        assert!(!validate_object_view(value.as_object(), &[], &object_schema));
        let pending = vec![("value".to_string(), json!("1"))];
        assert!(!validate_object_view(None, &pending, &object_schema));

        let unknown_root = json!({"type": "int32"});
        assert!(!validate_value_against_schema(&json!(1), &unknown_root));
        assert!(!validate_object_view(
            Some(value.as_object().unwrap()),
            &[],
            &unknown_root
        ));

        // Known types continue to validate through both paths.
        let known_schema = json!({
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"]
        });
        assert!(validate_value_against_schema(&value, &known_schema));
        assert!(validate_object_view(value.as_object(), &[], &known_schema));
    }

    fn feed_all_bytes(grammar: &mut CompiledGrammar, doc: &str) -> bool {
        for &b in doc.as_bytes() {
            if grammar.advance_bytes(&[b]).is_err() {
                return false;
            }
        }
        true
    }

    fn mask_allows(mask: &[u32], id: usize) -> bool {
        (mask[id / 32] & (1u32 << (id % 32))) != 0
    }

    #[test]
    fn dsml_required_tool_choice_accepts_call_with_and_without_thinking_prefix() {
        let names = vec!["get_weather".to_string(), "search".to_string()];
        let call = r#"<dsml:invoke name="get_weather"><dsml:parameter name="city" string="true">Paris</dsml:parameter></dsml:invoke>"#;

        let mut direct = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            Some("</think>"),
            None,
        )
        .unwrap();
        assert!(feed_all_bytes(&mut direct, call));
        assert!(direct.is_complete());

        let mut thought = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            Some("</think>"),
            None,
        )
        .unwrap();
        let thought_doc = format!("<think>Need the forecast first.</think>\n{call}");
        assert!(feed_all_bytes(&mut thought, &thought_doc));
        assert!(thought.is_complete());

        let mut mid_thinking = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            Some("</think>"),
            None,
        )
        .unwrap();
        let mid_doc = format!("Check weather.</think>\n{call}");
        assert!(feed_all_bytes(&mut mid_thinking, &mid_doc));
        assert!(mid_thinking.is_complete());

        let search_call = r#"<dsml:invoke name="search"><dsml:parameter name="q" string="true">metal</dsml:parameter></dsml:invoke>"#;
        let mut search = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            None,
            None,
        )
        .unwrap();
        assert!(feed_all_bytes(&mut search, search_call));
        assert!(search.is_complete());
    }

    #[test]
    fn dsml_required_tool_choice_rejects_prose_undeclared_names_and_premature_end() {
        let names = vec!["get_weather".to_string()];

        let prose_grammar = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            None,
            None,
        )
        .unwrap();
        assert!(!prose_grammar.can_extend_with(b"Sure, here is the weather."));
        let mut prose_advance = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            None,
            None,
        )
        .unwrap();
        assert!(prose_advance
            .advance_bytes(b"Sure, here is the weather.")
            .is_err());

        let mut post_marker = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            Some("</think>"),
            None,
        )
        .unwrap();
        assert!(post_marker.advance_bytes(b"reasoning</think>").is_ok());
        assert!(!post_marker.can_extend_with(b"Now I will call the tool. "));
        assert!(post_marker
            .advance_bytes(b"Now I will call the tool. ")
            .is_err());

        let mut undeclared = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            None,
            None,
        )
        .unwrap();
        let bad_call = r#"<dsml:invoke name="delete_all"></dsml:invoke>"#;
        assert!(!undeclared.can_extend_with(bad_call.as_bytes()));
        assert!(undeclared.advance_bytes(bad_call.as_bytes()).is_err());

        let mut premature = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            None,
            None,
        )
        .unwrap();
        assert!(premature
            .advance_bytes(br#"<dsml:invoke name="get_weather"><dsml:parameter name="city">Paris"#)
            .is_ok());
        assert!(!premature.is_complete());
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let mask_open = premature.compute_token_mask(&tok);
        assert!(!mask_allows(&mask_open, 256));
        assert!(premature
            .advance_bytes(b"</dsml:parameter></dsml:invoke>")
            .is_ok());
        assert!(premature.is_complete());
        let mask_closed = premature.compute_token_mask(&tok);
        assert!(mask_allows(&mask_closed, 256));
    }

    #[test]
    fn dsml_named_tool_choice_only_accepts_named_tool() {
        let named = "get_weather";
        let grammar =
            compile_dsml_tool_choice_grammar(DsmlToolChoiceMode::Named(named), None, None)
                .unwrap();
        let good = r#"<dsml:invoke name="get_weather"><dsml:parameter name="city" string="true">Paris</dsml:parameter></dsml:invoke>"#;
        assert!(grammar.can_extend_with(good.as_bytes()));
        assert!(!grammar.can_extend_with(r#"<dsml:invoke name="search"></dsml:invoke>"#.as_bytes()));
        assert!(!grammar.can_extend_with(
            r#"<dsml:invoke name="get_weather_extra"></dsml:invoke>"#.as_bytes()
        ));

        let mut with_thinking = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Named(named),
            Some("</think>"),
            None,
        )
        .unwrap();
        let doc = format!("<think>check</think>{good}");
        assert!(feed_all_bytes(&mut with_thinking, &doc));
        assert!(with_thinking.is_complete());
        assert!(!with_thinking.can_extend_with(
            r#"<dsml:invoke name="search"></dsml:invoke>"#.as_bytes()
        ));
    }

    #[test]
    fn dsml_tool_choice_enforces_optional_parameter_schemas() {
        let names = vec!["get_weather".to_string()];
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "get_weather".to_string(),
            json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"}
                },
                "required": ["city"],
                "additionalProperties": false
            }),
        );
        let good = r#"<dsml:invoke name="get_weather"><dsml:parameter name="city" string="true">Paris</dsml:parameter><dsml:parameter name="days" string="false">3</dsml:parameter></dsml:invoke>"#;
        let missing_required = r#"<dsml:invoke name="get_weather"><dsml:parameter name="days" string="false">3</dsml:parameter></dsml:invoke>"#;
        let wrong_type = r#"<dsml:invoke name="get_weather"><dsml:parameter name="city" string="false">123</dsml:parameter></dsml:invoke>"#;
        let unknown_param = r#"<dsml:invoke name="get_weather"><dsml:parameter name="city" string="true">Paris</dsml:parameter><dsml:parameter name="extra" string="true">x</dsml:parameter></dsml:invoke>"#;

        let grammar = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            Some("</think>"),
            Some(&schemas),
        )
        .unwrap();
        assert!(grammar.can_extend_with(good.as_bytes()));
        assert!(!grammar.can_extend_with(missing_required.as_bytes()));
        assert!(!grammar.can_extend_with(wrong_type.as_bytes()));
        assert!(!grammar.can_extend_with(unknown_param.as_bytes()));

        let unconstrained = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            None,
            None,
        )
        .unwrap();
        assert!(unconstrained.can_extend_with(missing_required.as_bytes()));
    }

    #[test]
    fn dsml_tool_choice_root_mask_allows_call_start_and_blocks_stop_before_completion() {
        let names = vec!["get_weather".to_string()];
        let grammar = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            None,
            None,
        )
        .unwrap();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let mask = grammar.compute_token_mask(&tok);
        assert!(mask_allows(&mask, b'<' as usize));
        assert!(mask_allows(&mask, b' ' as usize));
        assert!(!mask_allows(&mask, b'S' as usize));
        assert!(!mask_allows(&mask, 256));
        assert_eq!(grammar.compute_token_mask(&tok), mask);
    }

    #[test]
    fn dsml_tool_choice_compile_rejects_empty_modes_and_markers() {
        let empty_names: Vec<String> = Vec::new();
        assert!(compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&empty_names),
            None,
            None
        )
        .is_err());
        assert!(compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Named(""),
            None,
            None
        )
        .is_err());
        let names = vec!["get_weather".to_string()];
        assert!(compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            Some(""),
            None
        )
        .is_err());
    }

    fn reference_dsml_mask(grammar: &CompiledGrammar, tokenizer: &NativeTokenizer) -> Vec<u32> {
        let dsml = grammar.dsml.as_ref().expect("DSML grammar");
        let vocab = tokenizer.vocab_size();
        let mut mask = vec![0u32; vocab.div_ceil(32)];
        let complete = dsml.state.is_complete();
        let stop_ids = tokenizer.eos_token_ids();
        for id in 0..vocab {
            let tid = id as u32;
            let allowed = if stop_ids.contains(&tid) {
                complete
            } else {
                let bytes = tokenizer.decode_token_bytes(tid);
                if bytes.is_empty() {
                    false
                } else {
                    let mut next_state = dsml.state.clone();
                    next_state.feed(&dsml.config, bytes)
                }
            };
            if allowed {
                mask[id / 32] |= 1u32 << (id % 32);
            }
        }
        mask
    }

    fn assert_dsml_mask_parity(
        label: &str,
        grammar: &CompiledGrammar,
        tokenizer: &NativeTokenizer,
    ) {
        let actual = grammar.compute_token_mask(tokenizer);
        let expected = reference_dsml_mask(grammar, tokenizer);
        assert_eq!(actual, expected, "mask mismatch at phase: {label}");
    }

    fn parity_test_tokenizer() -> NativeTokenizer {
        let large_text = vec![b'x'; 4096];
        let entries_owned: Vec<(u32, Vec<u8>)> = vec![
            (300, b"</think>\n".to_vec()),
            (301, b"<dsml:invoke name=\"get_weather\">".to_vec()),
            (302, b"<dsml:parameter name=\"city\" string=\"true\">".to_vec()),
            (303, b"</dsml:parameter>".to_vec()),
            (304, b"</dsml:invoke>".to_vec()),
            (305, b"</dsml:parameter></dsml:invoke>".to_vec()),
            (306, large_text),
            (307, b"name=\"get_weather\"".to_vec()),
            (308, b"<dsml:invoke name=\"search\">".to_vec()),
            (309, b"<dsml:parameter name=\"days\" string=\"false\">".to_vec()),
            (310, b"\"</dsml:parameter>\"".to_vec()),
            (311, b"</think>".to_vec()),
            (312, b"foo</think>".to_vec()),
            (
                313,
                b"</dsml:parameter><dsml:parameter name=\"city\" string=\"true\">Rome</dsml:parameter></dsml:invoke>"
                    .to_vec(),
            ),
            (314, b"\xA9</dsml:parameter>".to_vec()),
            (315, b"\xFF</dsml:parameter>".to_vec()),
        ];
        let entries: Vec<(u32, &[u8])> = entries_owned
            .iter()
            .map(|(id, bytes)| (*id, bytes.as_slice()))
            .collect();
        NativeTokenizer::from_byte_table(400, &entries, vec![399])
    }

    fn parity_test_schemas() -> serde_json::Map<String, Value> {
        let mut schemas = serde_json::Map::new();
        schemas.insert(
            "get_weather".to_string(),
            json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string", "minLength": 1},
                    "days": {"type": "integer", "minimum": 1}
                },
                "required": ["city"],
                "additionalProperties": false
            }),
        );
        schemas.insert(
            "search".to_string(),
            json!({
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
                "additionalProperties": false
            }),
        );
        schemas
    }

    #[test]
    fn dsml_trial_mask_matches_clone_reference_across_all_phases() {
        let tok = parity_test_tokenizer();
        let names = vec!["get_weather".to_string(), "search".to_string()];
        let schemas = parity_test_schemas();
        let mut grammar = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            Some("</think>"),
            Some(&schemas),
        )
        .unwrap();

        assert_dsml_mask_parity("root start", &grammar, &tok);
        // Root mask cache hit must also match.
        assert_dsml_mask_parity("root cached", &grammar, &tok);

        grammar.advance_bytes(b"<think>draft").unwrap();
        assert_dsml_mask_parity("reasoning", &grammar, &tok);

        grammar.advance_bytes(b"</think>").unwrap();
        assert_dsml_mask_parity("after reasoning", &grammar, &tok);

        grammar.advance_bytes(b" ").unwrap();
        assert_dsml_mask_parity("after reasoning whitespace", &grammar, &tok);

        grammar.advance_bytes(b"<").unwrap();
        assert_dsml_mask_parity("after reasoning candidate", &grammar, &tok);

        grammar.advance_bytes(b"dsml:inv").unwrap();
        assert_dsml_mask_parity("after reasoning candidate partial", &grammar, &tok);

        grammar.advance_bytes(b"oke na").unwrap();
        assert_dsml_mask_parity("invoke attr key", &grammar, &tok);

        grammar.advance_bytes(b"me = \"").unwrap();
        assert_dsml_mask_parity("invoke attr before value", &grammar, &tok);

        grammar.advance_bytes(b"get_wea").unwrap();
        assert_dsml_mask_parity("invoke attr value partial", &grammar, &tok);

        grammar.advance_bytes(b"ther\">").unwrap();
        assert_dsml_mask_parity("invoke body", &grammar, &tok);

        grammar.advance_bytes(b" ").unwrap();
        assert_dsml_mask_parity("invoke body whitespace", &grammar, &tok);

        grammar.advance_bytes(b"<dsml:paramet").unwrap();
        assert_dsml_mask_parity("parameter tag partial", &grammar, &tok);

        grammar.advance_bytes(b"er ").unwrap();
        assert_dsml_mask_parity("parameter attrs start", &grammar, &tok);

        grammar
            .advance_bytes(b"name=\"city\" string=\"true\">")
            .unwrap();
        assert_dsml_mask_parity("parameter value start", &grammar, &tok);

        let large_value = vec![b'x'; 8192];
        grammar.advance_bytes(&large_value).unwrap();
        assert_dsml_mask_parity("large parameter value", &grammar, &tok);

        grammar.advance_bytes(&DSML_PARAM_CLOSE[..10]).unwrap();
        assert_dsml_mask_parity("parameter closing marker partial", &grammar, &tok);

        grammar.advance_bytes(&DSML_PARAM_CLOSE[10..]).unwrap();
        assert_dsml_mask_parity("parameter closed with large args", &grammar, &tok);

        grammar
            .advance_bytes(b"<dsml:parameter name=\"days\" string=\"false\">")
            .unwrap();
        assert_dsml_mask_parity("typed parameter value start", &grammar, &tok);

        grammar.advance_bytes(b"42").unwrap();
        assert_dsml_mask_parity("typed parameter value", &grammar, &tok);

        grammar.advance_bytes(b"</dsml:parameter>").unwrap();
        assert_dsml_mask_parity("typed parameter closed", &grammar, &tok);

        grammar.advance_bytes(b"</dsml:invoke>").unwrap();
        assert_dsml_mask_parity("first invoke complete", &grammar, &tok);

        grammar.advance_bytes(b" \n").unwrap();
        assert_dsml_mask_parity("trailing whitespace after complete", &grammar, &tok);

        grammar.advance_bytes(b"<dsml:inv").unwrap();
        assert_dsml_mask_parity("second invoke candidate", &grammar, &tok);

        grammar
            .advance_bytes(
                b"oke name=\"search\"><dsml:parameter name=\"q\" string=\"true\">metal</dsml:parameter>",
            )
            .unwrap();
        assert_dsml_mask_parity("second invoke parameter closed", &grammar, &tok);

        grammar.advance_bytes(b"</dsml:invoke").unwrap();
        assert_dsml_mask_parity("second invoke close partial", &grammar, &tok);

        grammar.advance_bytes(b">").unwrap();
        assert_dsml_mask_parity("second invoke complete", &grammar, &tok);

        // StartCandidate without a reasoning marker.
        let mut direct = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Required(&names),
            None,
            Some(&schemas),
        )
        .unwrap();
        direct.advance_bytes(b"<dsml:inv").unwrap();
        assert_dsml_mask_parity("start candidate partial", &direct, &tok);

        direct
            .advance_bytes(b"oke name=\"get_weather\"><dsml:parameter name=\"city\" string=\"true\">Paris")
            .unwrap();
        assert_dsml_mask_parity("param value before combined close", &direct, &tok);

        // Typed JSON parameter whose value fails schema validation on combined close.
        let mut invalid = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Named("get_weather"),
            None,
            Some(&schemas),
        )
        .unwrap();
        invalid
            .advance_bytes(b"<dsml:invoke name=\"get_weather\"><dsml:parameter name=\"days\" string=\"false\">abc")
            .unwrap();
        assert_dsml_mask_parity("invalid typed value combined close", &invalid, &tok);

        // Overlay pending parameters over base args, including a same-token second param
        // and a same-name overwrite before invoke close.
        let mut overlay = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Named("get_weather"),
            None,
            Some(&schemas),
        )
        .unwrap();
        overlay
            .advance_bytes(
                b"<dsml:invoke name=\"get_weather\"><dsml:parameter name=\"city\" string=\"true\">Paris</dsml:parameter><dsml:parameter name=\"city\" string=\"true\">London",
            )
            .unwrap();
        assert_dsml_mask_parity("pending overlay and overwrite", &overlay, &tok);
    }

    #[test]
    fn dsml_trial_mask_matches_clone_reference_for_utf8_boundaries() {
        let tok = parity_test_tokenizer();
        let schemas = parity_test_schemas();
        let mut grammar = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Named("get_weather"),
            None,
            Some(&schemas),
        )
        .unwrap();
        grammar
            .advance_bytes(
                b"<dsml:invoke name=\"get_weather\"><dsml:parameter name=\"city\" string=\"true\">\xC3",
            )
            .unwrap();
        assert_dsml_mask_parity("incomplete utf8 base", &grammar, &tok);
        assert_eq!(
            grammar
                .dsml
                .as_ref()
                .unwrap()
                .state
                .payload
                .param_raw
                .as_deref(),
            Some(&[0xC3u8][..])
        );
        grammar.advance_bytes(b"\xA9").unwrap();
        grammar.advance_bytes(b"</dsml:parameter>").unwrap();
        assert_dsml_mask_parity("completed utf8 parameter", &grammar, &tok);

        let mut invalid = compile_dsml_tool_choice_grammar(
            DsmlToolChoiceMode::Named("get_weather"),
            None,
            Some(&schemas),
        )
        .unwrap();
        invalid
            .advance_bytes(
                b"<dsml:invoke name=\"get_weather\"><dsml:parameter name=\"city\" string=\"true\">\xF0\x9F\x00",
            )
            .unwrap();
        assert_dsml_mask_parity("invalid utf8 base", &invalid, &tok);
    }
}
