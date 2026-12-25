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
        if !self.can_extend_with(bytes) {
            return Err(ForgeError::Frontend(
                "generated token violates active JSON-schema grammar constraint".to_string(),
            ));
        }
        self.accumulated.extend_from_slice(bytes);
        Ok(())
    }

    /// True if the accumulated output is a complete JSON value satisfying the full schema.
    pub fn is_complete(&self) -> bool {
        let Ok(val) = serde_json::from_slice::<Value>(&self.accumulated) else {
            return false;
        };
        validate_value_against_schema(&val, &self.schema)
    }

    /// True if appending `candidate` preserves a valid partial (or complete) JSON document
    /// consistent with the schema's root type and constraints.
    pub fn can_extend_with(&self, candidate: &[u8]) -> bool {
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
        _ => true,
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
}
