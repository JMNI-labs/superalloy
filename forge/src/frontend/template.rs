//! Digest-verified `minijinja` chat-template renderer with pre-compiled Jinja environment,
//! real UTC `strftime_now`, O(N) token-boundary cut alignment, and bounded LRU `ChatPrefixCache`
//! (H9 + upstream `#1242`).

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};
use minijinja::value::{from_args, Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, State, Value};
use serde::{Deserialize, Serialize};
use superalloy_ingot::AuthorizedCore;
use superalloy_temper::RetentionRole;

use crate::error::ForgeError;
use crate::frontend::tokenizer::{read_verified_asset, NativeTokenizer};

/// Maximum cached entries in [`ChatPrefixCache`] (`<= 16`, upstream `#1242`).
pub const CHAT_PREFIX_CACHE_MAX_ENTRIES: usize = 16;
/// Maximum total memory retained by [`ChatPrefixCache`] (`<= 32 MiB`, upstream `#1242`).
pub const CHAT_PREFIX_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;
/// Maximum message-boundary probes in `render_with_cuts_and_kwargs` to avoid O(M^2) work (H9).
const MAX_MESSAGE_BOUNDARY_PROBES: usize = 16;

const DEFAULT_CHAT_TEMPLATE: &str = r#"{% for message in messages %}<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"#;

fn pycompat_unknown_method(
    _state: &State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, Error> {
    if let Some(s) = value.as_str() {
        return match method {
            "startswith" => {
                let (prefix,): (Value,) = from_args(args)?;
                if let Some(p) = prefix.as_str() {
                    Ok(Value::from(s.starts_with(p)))
                } else if prefix.kind() == ValueKind::Seq {
                    let mut matched = false;
                    for item in prefix.try_iter()? {
                        if let Some(p) = item.as_str() {
                            if s.starts_with(p) {
                                matched = true;
                                break;
                            }
                        }
                    }
                    Ok(Value::from(matched))
                } else {
                    Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "startswith() argument must be str or sequence of str",
                    ))
                }
            }
            "endswith" => {
                let (suffix,): (Value,) = from_args(args)?;
                if let Some(p) = suffix.as_str() {
                    Ok(Value::from(s.ends_with(p)))
                } else if suffix.kind() == ValueKind::Seq {
                    let mut matched = false;
                    for item in suffix.try_iter()? {
                        if let Some(p) = item.as_str() {
                            if s.ends_with(p) {
                                matched = true;
                                break;
                            }
                        }
                    }
                    Ok(Value::from(matched))
                } else {
                    Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "endswith() argument must be str or sequence of str",
                    ))
                }
            }
            "strip" => {
                let (chars,): (Option<&str>,) = from_args(args)?;
                let out = match chars {
                    Some(c) => s.trim_matches(|ch| c.contains(ch)),
                    None => s.trim(),
                };
                Ok(Value::from(out))
            }
            "lstrip" => {
                let (chars,): (Option<&str>,) = from_args(args)?;
                let out = match chars {
                    Some(c) => s.trim_start_matches(|ch| c.contains(ch)),
                    None => s.trim_start(),
                };
                Ok(Value::from(out))
            }
            "rstrip" => {
                let (chars,): (Option<&str>,) = from_args(args)?;
                let out = match chars {
                    Some(c) => s.trim_end_matches(|ch| c.contains(ch)),
                    None => s.trim_end(),
                };
                Ok(Value::from(out))
            }
            "split" => {
                let (sep, maxsplit): (Option<&str>, Option<isize>) = from_args(args)?;
                let parts: Vec<Value> = match (sep, maxsplit) {
                    (None, None) | (None, Some(-1)) => {
                        s.split_whitespace().map(Value::from).collect()
                    }
                    (None, Some(n)) if n >= 0 => {
                        let mut res = Vec::new();
                        let mut rest = s.trim_start();
                        for _ in 0..n {
                            if let Some(idx) = rest.find(char::is_whitespace) {
                                res.push(Value::from(&rest[..idx]));
                                rest = rest[idx..].trim_start();
                            } else {
                                break;
                            }
                        }
                        if !rest.is_empty() {
                            res.push(Value::from(rest));
                        }
                        res
                    }
                    (Some(sep), None) | (Some(sep), Some(-1)) => {
                        s.split(sep).map(Value::from).collect()
                    }
                    (Some(sep), Some(n)) if n >= 0 => {
                        s.splitn((n as usize) + 1, sep).map(Value::from).collect()
                    }
                    _ => s.split_whitespace().map(Value::from).collect(),
                };
                Ok(Value::from(parts))
            }
            "rsplit" => {
                let (sep, maxsplit): (Option<&str>, Option<isize>) = from_args(args)?;
                let mut parts: Vec<Value> = match (sep, maxsplit) {
                    (None, None) | (None, Some(-1)) => {
                        s.split_whitespace().map(Value::from).collect()
                    }
                    (Some(sep), None) | (Some(sep), Some(-1)) => {
                        s.split(sep).map(Value::from).collect()
                    }
                    (Some(sep), Some(n)) if n >= 0 => {
                        let mut v: Vec<Value> =
                            s.rsplitn((n as usize) + 1, sep).map(Value::from).collect();
                        v.reverse();
                        v
                    }
                    _ => s.split_whitespace().map(Value::from).collect(),
                };
                if sep.is_none() {
                    if let Some(n) = maxsplit {
                        if n >= 0 && parts.len() > (n as usize) + 1 {
                            let head_count = parts.len() - (n as usize);
                            let head: String = parts[..head_count]
                                .iter()
                                .filter_map(|v| v.as_str())
                                .collect::<Vec<_>>()
                                .join(" ");
                            let mut combined = vec![Value::from(head)];
                            combined.extend(parts.drain(head_count..));
                            parts = combined;
                        }
                    }
                }
                Ok(Value::from(parts))
            }
            "replace" => {
                let (old, new, count): (&str, &str, Option<usize>) = from_args(args)?;
                let out = match count {
                    Some(n) => s.replacen(old, new, n),
                    None => s.replace(old, new),
                };
                Ok(Value::from(out))
            }
            "lower" => {
                let (): () = from_args(args)?;
                Ok(Value::from(s.to_lowercase()))
            }
            "upper" => {
                let (): () = from_args(args)?;
                Ok(Value::from(s.to_uppercase()))
            }
            "title" => {
                let (): () = from_args(args)?;
                let mut out = String::with_capacity(s.len());
                let mut cap = true;
                for ch in s.chars() {
                    if ch.is_alphabetic() {
                        if cap {
                            for u in ch.to_uppercase() {
                                out.push(u);
                            }
                            cap = false;
                        } else {
                            for l in ch.to_lowercase() {
                                out.push(l);
                            }
                        }
                    } else {
                        out.push(ch);
                        cap = true;
                    }
                }
                Ok(Value::from(out))
            }
            "find" => {
                let (sub,): (&str,) = from_args(args)?;
                let pos = s.find(sub).map(|i| i as isize).unwrap_or(-1);
                Ok(Value::from(pos))
            }
            "count" => {
                let (sub,): (&str,) = from_args(args)?;
                Ok(Value::from(s.matches(sub).count()))
            }
            "join" => {
                let (iter,): (Value,) = from_args(args)?;
                let mut parts = Vec::new();
                for item in iter.try_iter()? {
                    parts.push(item.to_string());
                }
                Ok(Value::from(parts.join(s)))
            }
            _ => Err(Error::from(ErrorKind::UnknownMethod)),
        };
    }

    if value.kind() == ValueKind::Map {
        return match method {
            "get" => {
                let (key, default): (Value, Option<Value>) = from_args(args)?;
                match value.get_item(&key) {
                    Ok(v) if !v.is_undefined() => Ok(v),
                    _ => Ok(default.unwrap_or(Value::from(()))),
                }
            }
            "keys" => {
                let (): () = from_args(args)?;
                let keys: Vec<Value> = value.try_iter()?.collect();
                Ok(Value::from(keys))
            }
            "values" => {
                let (): () = from_args(args)?;
                let mut vals = Vec::new();
                for k in value.try_iter()? {
                    vals.push(value.get_item(&k)?);
                }
                Ok(Value::from(vals))
            }
            "items" => {
                let (): () = from_args(args)?;
                let mut pairs = Vec::new();
                for k in value.try_iter()? {
                    let v = value.get_item(&k)?;
                    pairs.push(Value::from(vec![k, v]));
                }
                Ok(Value::from(pairs))
            }
            _ => Err(Error::from(ErrorKind::UnknownMethod)),
        };
    }

    Err(Error::from(ErrorKind::UnknownMethod))
}

/// Strip HuggingFace Transformers training-mask tags (`{% generation %}` / `{% endgeneration %}`,
/// with optional `-` whitespace-control markers) which are no-ops during inference rendering.
fn strip_hf_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(open_idx) = rest.find("{%") {
        out.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + 2..];
        if let Some(close_rel) = after_open.find("%}") {
            let inner = after_open[..close_rel]
                .trim_matches(|c: char| c.is_whitespace() || c == '-');
            if inner == "generation" || inner == "endgeneration" {
                rest = &after_open[close_rel + 2..];
                continue;
            }
            out.push_str("{%");
            out.push_str(&after_open[..close_rel + 2]);
            rest = &after_open[close_rel + 2..];
        } else {
            out.push_str(&rest[open_idx..]);
            rest = "";
        }
    }
    out.push_str(rest);
    out
}

/// Format current UTC wall-clock time using standard `strftime` specifiers (H9).
pub fn format_utc_strftime(fmt: &str, unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    // Howard Hinnant civil-from-days algorithm (exact proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let mut year = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    if month <= 2 {
        year += 1;
    }

    let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    const MONTH_DAYS: [u64; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut yearday = day;
    for m in 0..(month as usize - 1) {
        yearday += MONTH_DAYS[m];
        if m == 1 && is_leap {
            yearday += 1;
        }
    }
    // 1970-01-01 was Thursday (4); Sunday = 0 .. Saturday = 6.
    let weekday = ((days + 4).rem_euclid(7)) as usize;
    const WEEKDAYS_FULL: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    const WEEKDAYS_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS_FULL: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const MONTHS_SHORT: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];

    let mut out = String::with_capacity(fmt.len() + 16);
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&format!("{year:04}")),
            Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('e') => out.push_str(&format!("{day:2}")),
            Some('H') => out.push_str(&format!("{hour:02}")),
            Some('M') => out.push_str(&format!("{minute:02}")),
            Some('S') => out.push_str(&format!("{second:02}")),
            Some('B') => out.push_str(MONTHS_FULL[(month - 1) as usize]),
            Some('b') | Some('h') => out.push_str(MONTHS_SHORT[(month - 1) as usize]),
            Some('A') => out.push_str(WEEKDAYS_FULL[weekday]),
            Some('a') => out.push_str(WEEKDAYS_SHORT[weekday]),
            Some('F') => out.push_str(&format!("{year:04}-{month:02}-{day:02}")),
            Some('T') => out.push_str(&format!("{hour:02}:{minute:02}:{second:02}")),
            Some('j') => out.push_str(&format!("{yearday:03}")),
            Some('Z') => out.push_str("UTC"),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

fn build_jinja_env() -> Environment<'static> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(pycompat_unknown_method);
    env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, msg))
    });
    env.add_function("strftime_now", |fmt: String| -> String {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        format_utc_strftime(&fmt, secs)
    });
    env.add_filter("tojson", |v: Value, kwargs: Kwargs| -> Result<String, Error> {
        let indent: Option<usize> = kwargs.get("indent")?;
        let _sort_keys: Option<bool> = kwargs.get("sort_keys")?;
        let _separators: Option<Value> = kwargs.get("separators")?;
        let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
        kwargs.assert_all_used()?;
        let jv: serde_json::Value = serde_json::to_value(&v).map_err(|e| {
            Error::new(ErrorKind::InvalidOperation, format!("tojson failed: {e}"))
        })?;
        match indent {
            Some(n) if n > 0 => serde_json::to_string_pretty(&jv),
            _ => serde_json::to_string(&jv),
        }
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson failed: {e}")))
    });
    env.add_filter("dictsort", |v: Value, kwargs: Kwargs| -> Result<Value, Error> {
        let case_sensitive: bool = kwargs.get::<Option<bool>>("case_sensitive")?.unwrap_or(false);
        let by: String = kwargs
            .get::<Option<String>>("by")?
            .unwrap_or_else(|| "key".to_string());
        let reverse: bool = kwargs.get::<Option<bool>>("reverse")?.unwrap_or(false);
        kwargs.assert_all_used()?;
        if v.kind() != ValueKind::Map {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "dictsort expects a mapping",
            ));
        }
        let mut pairs: Vec<(Value, Value)> = Vec::new();
        for k in v.try_iter()? {
            let val = v.get_item(&k)?;
            pairs.push((k, val));
        }
        pairs.sort_by(|a, b| {
            let (lhs, rhs) = if by == "value" {
                (a.1.to_string(), b.1.to_string())
            } else {
                (a.0.to_string(), b.0.to_string())
            };
            let ord = if case_sensitive {
                lhs.cmp(&rhs)
            } else {
                lhs.to_lowercase().cmp(&rhs.to_lowercase())
            };
            if reverse { ord.reverse() } else { ord }
        });
        let out: Vec<Value> = pairs.into_iter().map(|(k, val)| Value::from(vec![k, val])).collect();
        Ok(Value::from(out))
    });
    env
}

/// Normalized chat message consumed by [`ChatTemplate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default, alias = "reasoning", skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
}

/// Exact token cut marking a completed message or prompt endpoint for prefix checkpoint retention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MessageCut {
    pub token_offset: usize,
    pub role: RetentionRole,
}

/// Rendered prompt string, exact token sequence, and exact checkpoint endpoint cuts.
#[derive(Debug, Clone)]
pub struct RenderedPrompt {
    pub text: String,
    pub tokens: Vec<u32>,
    pub message_cuts: Vec<MessageCut>,
}

/// Bounded LRU cache of rendered & tokenized chat prompt prefixes (`<= 16` entries / `<= 32 MiB`,
/// upstream `#1242`) so multi-turn conversations avoid re-tokenizing long history prefixes.
#[derive(Debug)]
pub struct ChatPrefixCache {
    entries: Mutex<ChatPrefixCacheInner>,
    max_entries: usize,
    max_bytes: usize,
}

#[derive(Debug, Default)]
struct ChatPrefixCacheInner {
    lru: VecDeque<ChatPrefixCacheEntry>,
    total_bytes: usize,
}

#[derive(Debug, Clone)]
struct ChatPrefixCacheEntry {
    key: [u8; 16],
    text: String,
    tokens: Vec<u32>,
    cuts: Vec<MessageCut>,
    approx_bytes: usize,
}

impl Default for ChatPrefixCache {
    fn default() -> Self {
        Self::new(CHAT_PREFIX_CACHE_MAX_ENTRIES, CHAT_PREFIX_CACHE_MAX_BYTES)
    }
}

impl ChatPrefixCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: Mutex::new(ChatPrefixCacheInner::default()),
            max_entries: max_entries.min(CHAT_PREFIX_CACHE_MAX_ENTRIES).max(1),
            max_bytes: max_bytes.min(CHAT_PREFIX_CACHE_MAX_BYTES).max(1024),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.lock().map(|g| g.lru.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn total_bytes(&self) -> usize {
        self.entries.lock().map(|g| g.total_bytes).unwrap_or(0)
    }

    fn compute_key(
        prefix_text: &str,
        tools: Option<&serde_json::Value>,
        extra_kwargs: Option<&BTreeMap<String, serde_json::Value>>,
    ) -> [u8; 16] {
        type Blake2b128 = Blake2b<U16>;
        let mut h = Blake2b128::new();
        h.update((prefix_text.len() as u64).to_le_bytes());
        h.update(prefix_text.as_bytes());
        if let Some(t) = tools {
            if let Ok(s) = serde_json::to_string(t) {
                h.update(b"\x01");
                h.update(s.as_bytes());
            }
        }
        if let Some(kw) = extra_kwargs {
            if let Ok(s) = serde_json::to_string(kw) {
                h.update(b"\x02");
                h.update(s.as_bytes());
            }
        }
        let digest = h.finalize();
        let mut out = [0u8; 16];
        out.copy_from_slice(&digest);
        out
    }

    /// Look up the longest cached entry whose rendered text is a strict prefix of `full_text`
    /// (with matching tools & kwargs context), promoting it to MRU.
    fn lookup_prefix(&self, full_text: &str) -> Option<(String, Vec<u32>, Vec<MessageCut>)> {
        let mut guard = self.entries.lock().ok()?;
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, entry) in guard.lru.iter().enumerate() {
            if entry.text.len() <= full_text.len()
                && entry.text.len() > best_len
                && full_text.starts_with(entry.text.as_str())
            {
                best_len = entry.text.len();
                best_idx = Some(i);
            }
        }
        let idx = best_idx?;
        let entry = guard.lru.remove(idx)?;
        let res = (entry.text.clone(), entry.tokens.clone(), entry.cuts.clone());
        guard.lru.push_back(entry);
        Some(res)
    }

    fn insert(
        &self,
        text: String,
        tokens: Vec<u32>,
        cuts: Vec<MessageCut>,
        tools: Option<&serde_json::Value>,
        extra_kwargs: Option<&BTreeMap<String, serde_json::Value>>,
    ) {
        let approx_bytes = text
            .len()
            .saturating_add(tokens.len().saturating_mul(4))
            .saturating_add(cuts.len().saturating_mul(std::mem::size_of::<MessageCut>()));
        if approx_bytes > self.max_bytes {
            return;
        }
        let key = Self::compute_key(&text, tools, extra_kwargs);
        let Ok(mut guard) = self.entries.lock() else {
            return;
        };
        if let Some(pos) = guard.lru.iter().position(|e| e.key == key) {
            if let Some(old) = guard.lru.remove(pos) {
                guard.total_bytes = guard.total_bytes.saturating_sub(old.approx_bytes);
            }
        }
        while guard.lru.len() >= self.max_entries
            || guard.total_bytes.saturating_add(approx_bytes) > self.max_bytes
        {
            let Some(evicted) = guard.lru.pop_front() else {
                break;
            };
            guard.total_bytes = guard.total_bytes.saturating_sub(evicted.approx_bytes);
        }
        guard.total_bytes = guard.total_bytes.saturating_add(approx_bytes);
        guard.lru.push_back(ChatPrefixCacheEntry {
            key,
            text,
            tokens,
            cuts,
            approx_bytes,
        });
    }
}

/// Verified chat-template renderer backed by a pre-compiled `minijinja` environment
/// and bounded HTTP [`ChatPrefixCache`] LRU (H9 + `#1242`).
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    source: String,
    env: Arc<Environment<'static>>,
    prefix_cache: Arc<ChatPrefixCache>,
}

impl ChatTemplate {
    /// Load and SHA-256 verify `chat_template.jinja` from an [`AuthorizedCore`], falling back
    /// to the default ChatML template if no template asset is shipped.
    pub fn from_authorized_core(authorized: &AuthorizedCore) -> Result<Self, ForgeError> {
        let asset = authorized.core_body().assets.iter().find(|a| {
            a.name == "chat_template.jinja" || a.name.ends_with("/chat_template.jinja")
        });
        if let Some(a) = asset {
            let bytes = read_verified_asset(authorized, a)?;
            let src = String::from_utf8(bytes).map_err(|e| {
                ForgeError::Frontend(format!("chat_template.jinja is not valid UTF-8: {e}"))
            })?;
            return Self::new(src);
        }
        Self::new(DEFAULT_CHAT_TEMPLATE.to_string())
    }

    pub fn new(source: String) -> Result<Self, ForgeError> {
        let normalized = strip_hf_generation_tags(&source);
        // Compile template ONCE upfront (avoiding per-turn Jinja env recompilation, H9).
        let mut env = build_jinja_env();
        env.add_template_owned("chat", normalized.clone()).map_err(|e| {
            ForgeError::Frontend(format!("invalid chat template: {e}"))
        })?;
        Ok(Self {
            source: normalized,
            env: Arc::new(env),
            prefix_cache: Arc::new(ChatPrefixCache::default()),
        })
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn prefix_cache(&self) -> &ChatPrefixCache {
        &self.prefix_cache
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
    ) -> Result<String, ForgeError> {
        self.render_with_kwargs(messages, tools, add_generation_prompt, None)
    }

    pub fn render_with_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
        extra_kwargs: Option<&BTreeMap<String, serde_json::Value>>,
    ) -> Result<String, ForgeError> {
        let tmpl = self.env.get_template("chat").map_err(|e| {
            ForgeError::Frontend(format!("chat template lookup error: {e}"))
        })?;
        let mut ctx_map: BTreeMap<String, Value> = BTreeMap::new();
        if let Some(kwargs) = extra_kwargs {
            for (k, v) in kwargs {
                ctx_map.insert(k.clone(), Value::from_serialize(v));
            }
        }
        ctx_map.insert("messages".to_string(), Value::from_serialize(messages));
        if tools.is_some() || !ctx_map.contains_key("tools") {
            ctx_map.insert("tools".to_string(), Value::from_serialize(tools));
        }
        ctx_map.insert(
            "add_generation_prompt".to_string(),
            Value::from(add_generation_prompt),
        );
        let rendered = tmpl
            .render(Value::from_iter(ctx_map))
            .map_err(|e| ForgeError::Frontend(format!("chat template render error: {e}")))?;
        Ok(rendered)
    }

    /// Render messages and compute exact message/prompt endpoint token cuts without partial-BPE
    /// splits (`scheduling-runtime-design.md`).
    pub fn render_with_cuts(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
        tokenizer: &NativeTokenizer,
    ) -> Result<RenderedPrompt, ForgeError> {
        self.render_with_cuts_and_kwargs(messages, tools, add_generation_prompt, None, tokenizer)
    }

    /// Render messages with extra template keyword arguments (`enable_thinking`, `reasoning_effort`,
    /// `preserve_thinking`, `tool_choice`, `chat_template_kwargs`, etc.) and compute exact token
    /// cuts in O(N) time without O(M^2) full BPE re-tokenization (H9 + `#1242`).
    pub fn render_with_cuts_and_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
        extra_kwargs: Option<&BTreeMap<String, serde_json::Value>>,
        tokenizer: &NativeTokenizer,
    ) -> Result<RenderedPrompt, ForgeError> {
        let full_text =
            self.render_with_kwargs(messages, tools, add_generation_prompt, extra_kwargs)?;

        // `#1242`: reuse cached tokenized prefix ONLY when `cached_text` ends (or `suffix`
        // begins) on a guaranteed non-merging added/special-token boundary, encoding the suffix
        // via `encode_continuation` so `full_tokens == tokenizer.encode(&full_text)` ALWAYS holds
        // bit-identically!
        let full_tokens = if let Some((cached_text, mut cached_toks, _cached_cuts)) =
            self.prefix_cache.lookup_prefix(&full_text)
        {
            if cached_text.len() == full_text.len() {
                cached_toks
            } else {
                let suffix = &full_text[cached_text.len()..];
                if tokenizer.is_non_merging_boundary(&cached_text, &cached_toks, suffix) {
                    let suffix_toks = tokenizer.encode_continuation(suffix);
                    cached_toks.extend_from_slice(&suffix_toks);
                    cached_toks
                } else {
                    tokenizer.encode(&full_text)
                }
            }
        } else {
            tokenizer.encode(&full_text)
        };

        // Precompute exact cumulative source byte end offset of every token in `full_tokens` in
        // O(N) (accounting for synthetic leading bytes from `Prepend("▁")` / `Metaspace`) so
        // message boundary probes align in O(log N) instead of O(M^2) BPE!
        let tok_byte_ends = tokenizer.token_byte_ends(&full_text, &full_tokens);

        // Cap boundary probes cleanly (always include message 1 [system], final anchor `messages.len()`,
        // and the most recent message turns).
        let probe_indices: Vec<usize> = if messages.len() <= MAX_MESSAGE_BOUNDARY_PROBES {
            (1..=messages.len()).collect()
        } else {
            let mut idxs = Vec::with_capacity(MAX_MESSAGE_BOUNDARY_PROBES);
            idxs.push(1);
            let recent_start = messages.len() - (MAX_MESSAGE_BOUNDARY_PROBES - 2);
            for p in recent_start..=messages.len() {
                if p > 1 {
                    idxs.push(p);
                }
            }
            idxs
        };

        let mut cuts: Vec<MessageCut> = Vec::new();
        let mut last_cut = 0usize;
        let mut anchor_text_and_tok_len: Option<(String, usize)> = None;

        for prefix_len in probe_indices {
            let prefix_text =
                self.render_with_kwargs(&messages[..prefix_len], tools, false, extra_kwargs)?;
            if !prefix_text.is_empty() && full_text.starts_with(&prefix_text) {
                let tok_count = tok_byte_ends.partition_point(|&b| b < prefix_text.len());
                if tok_byte_ends.get(tok_count) == Some(&prefix_text.len())
                    && tok_count > last_cut
                {
                    let role = if prefix_len == messages.len() {
                        RetentionRole::Anchor
                    } else {
                        RetentionRole::Message
                    };
                    cuts.push(MessageCut {
                        token_offset: tok_count,
                        role,
                    });
                    last_cut = tok_count;
                    if prefix_len == messages.len() {
                        anchor_text_and_tok_len = Some((prefix_text, tok_count));
                    }
                }
            }
        }

        if full_tokens.len() > last_cut {
            cuts.push(MessageCut {
                token_offset: full_tokens.len(),
                role: RetentionRole::Endpoint,
            });
        }

        // Populate bounded LRU ChatPrefixCache with the clean message anchor (or full prompt).
        if let Some((anchor_text, anchor_tok_len)) = anchor_text_and_tok_len {
            if !anchor_text.is_empty() && anchor_tok_len <= full_tokens.len() {
                self.prefix_cache.insert(
                    anchor_text,
                    full_tokens[..anchor_tok_len].to_vec(),
                    cuts.clone(),
                    tools,
                    extra_kwargs,
                );
            }
        }

        Ok(RenderedPrompt {
            text: full_text,
            tokens: full_tokens,
            message_cuts: cuts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_chat_template_pycompat_methods() {
        let chatml_template = r#"{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if message.role == "user" %}
        {{- '<|im_start|>user\n' + message.content.strip() + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {%- set content = message.content %}
        {%- if '</think>' in content %}
            {%- set reasoning = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
            {%- set answer = content.split('</think>')[-1].lstrip('\n') %}
            {{- '<|im_start|>assistant\n<think>\n' + reasoning.strip('\n') + '\n</think>\n\n' + answer + '<|im_end|>\n' }}
        {%- else %}
            {{- '<|im_start|>assistant\n' + content + '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"#;

        let tmpl = ChatTemplate::new(chatml_template.to_string()).expect("compile hf template");
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "  Explain 2+2  ".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: "<think>\n2+2 is 4\n</think>\n\nIt equals 4.".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "And 3+3?".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];
        let rendered = tmpl.render(&msgs, None, true).expect("render hf template");
        assert!(rendered.contains("<|im_start|>user\nExplain 2+2<|im_end|>\n"));
        assert!(rendered.contains("<think>\n2+2 is 4\n</think>\n\nIt equals 4.<|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn hf_chat_template_tojson_kwargs_dictsort_and_generation_tags() {
        let tmpl_src = r#"{%- if tools -%}
TOOLS={{ tools | tojson(sort_keys=true, separators=(",", ":")) }}
{%- endif -%}
{%- for m in messages -%}
{%- generation -%}{{ m.role }}:{{ m.content }}{%- if m.tool_calls -%}[{%- for tc in m.tool_calls -%}{% for k, v in tc.function.arguments | dictsort(case_sensitive=true) %}{{ k }}={{ v | tojson(separators=(",", ":")) }};{% endfor %}{%- endfor -%}]{%- endif -%}{%- endgeneration -%}
{%- endfor -%}"#;
        let tmpl = ChatTemplate::new(tmpl_src.to_string()).expect("compile template");
        let tools = serde_json::json!([{
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        }]);
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "weather?".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: Some(serde_json::json!([{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"unit": "c", "city": "Paris"}}
                }])),
            },
        ];
        let out = tmpl.render(&msgs, Some(&tools), true).expect("render with tools");
        assert!(out.contains(r#"TOOLS=[{"function":{"name":"get_weather","parameters":{"type":"object"}},"type":"function"}]"#));
        assert!(out.contains(r#"assistant:[city="Paris";unit="c";]"#));
    }

    #[test]
    fn template_forwards_reasoning_content_and_thinking_kwargs() {
        let tmpl_src = r#"{%- for m in messages -%}
<|im_start|>{{ m.role }}
{%- if m.role == "assistant" and m.reasoning_content -%}
<think>{{ m.reasoning_content }}</think>{%- endif -%}
{{ m.content }}<|im_end|>
{%- endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant
{% if enable_thinking is defined and not enable_thinking %}<think></think>{% else %}<think>{% endif -%}
{%- if reasoning_effort is defined %}[effort={{ reasoning_effort }}]{% endif -%}
{%- endif -%}"#;
        let tmpl = ChatTemplate::new(tmpl_src.to_string()).expect("compile template");
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hello!".into(),
                reasoning_content: Some("greet user".into()),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "Next?".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];
        let mut kwargs = BTreeMap::new();
        kwargs.insert("enable_thinking".to_string(), serde_json::json!(true));
        kwargs.insert("reasoning_effort".to_string(), serde_json::json!("high"));
        let out = tmpl
            .render_with_kwargs(&msgs, None, true, Some(&kwargs))
            .expect("render with kwargs");
        assert!(out.contains("<think>greet user</think>Hello!"));
        assert!(out.ends_with("<|im_start|>assistant\n<think>[effort=high]"));
    }

    #[test]
    fn strftime_now_formats_real_utc_and_prefix_cache_enforces_lru_bounds() {
        // 2026-07-04 15:30:45 UTC (Saturday) -> unix timestamp = 1783179045
        assert_eq!(
            format_utc_strftime("%Y-%m-%d %H:%M:%S %A %B %Z", 1_783_179_045),
            "2026-07-04 15:30:45 Saturday July UTC"
        );
        // Verify live template `strftime_now` returns real current year (>= 2026) and valid YYYY-MM-DD.
        let tmpl = ChatTemplate::new("Date={{ strftime_now('%Y-%m-%d') }}".to_string()).unwrap();
        let rendered = tmpl.render(&[], None, false).unwrap();
        assert!(rendered.starts_with("Date=20"), "got {rendered}");
        assert_eq!(rendered.len(), "Date=2026-01-01".len());

        // Verify ChatPrefixCache enforces <= 16 entries and <= 32 MiB bounds.
        let cache = ChatPrefixCache::new(CHAT_PREFIX_CACHE_MAX_ENTRIES, CHAT_PREFIX_CACHE_MAX_BYTES);
        for i in 0..32usize {
            cache.insert(format!("prefix_{i}_text"), vec![i as u32; 16], vec![], None, None);
        }
        assert!(cache.len() <= CHAT_PREFIX_CACHE_MAX_ENTRIES);
        assert!(cache.total_bytes() <= CHAT_PREFIX_CACHE_MAX_BYTES);

        // Multi-turn ChatTemplate prefix reuse yields identical tokens to cold encode.
        let chat_tmpl = ChatTemplate::new(DEFAULT_CHAT_TEMPLATE.to_string()).unwrap();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let mut msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "You are helpful.".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "Turn 1".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];
        let r1 = chat_tmpl.render_with_cuts(&msgs, None, true, &tok).unwrap();
        assert_eq!(r1.tokens, tok.encode(&r1.text));
        assert!(chat_tmpl.prefix_cache().len() >= 1);

        msgs.push(ChatMessage {
            role: "assistant".into(),
            content: "Reply 1".into(),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
        msgs.push(ChatMessage {
            role: "user".into(),
            content: "Turn 2".into(),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
        let r2 = chat_tmpl.render_with_cuts(&msgs, None, true, &tok).unwrap();
        assert_eq!(r2.tokens, tok.encode(&r2.text));
    }

    #[test]
    fn prepend_metaspace_bpe_preserves_cuts_prefix_cache_parity_and_no_spurious_marker() {
        // Build a Prepend("▁") + Replace(" ", "▁") + Metaspace BPE tokenizer with special tokens.
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255u8 {
            vocab.insert(format!("<0x{b:02X}>"), serde_json::json!(10 + u32::from(b)));
        }
        let extra = [
            "▁", "a", "b", "c", "d", "e", "f", "g", "h", "i", "l", "m", "n", "o", "p", "r", "s",
            "t", "u", "v", "w", "y", "1", "2", ":", "\n", "H", "R", "S", "T", "U", "Y", "▁s",
            "▁sy", "▁sys", "▁syst", "▁syste", "▁system", "▁u", "▁us", "▁use", "▁user", "us",
            "use", "user", "as", "ass", "assi", "assis", "assist", "assista", "assistan",
            "assistant", "Hi", "▁Hi", "Tu", "Tur", "Turn", "▁Turn", "Re", "Rep", "Repl", "Reply",
            "▁Reply", "▁1", "▁2",
        ];
        for (i, sym) in extra.iter().enumerate() {
            vocab.insert((*sym).to_string(), serde_json::json!(300 + i as u32));
        }
        let merges = serde_json::json!([
            ["▁", "s"], ["▁s", "y"], ["▁sy", "s"], ["▁sys", "t"], ["▁syst", "e"], ["▁syste", "m"],
            ["▁", "u"], ["▁u", "s"], ["▁us", "e"], ["▁use", "r"],
            ["u", "s"], ["us", "e"], ["use", "r"],
            ["a", "s"], ["as", "s"], ["ass", "i"], ["assi", "s"], ["assis", "t"], ["assist", "a"], ["assista", "n"], ["assistan", "t"],
            ["H", "i"], ["▁", "H"], ["▁H", "i"],
            ["T", "u"], ["Tu", "r"], ["Tur", "n"], ["▁", "T"], ["▁T", "u"], ["▁Tu", "r"], ["▁Tur", "n"],
            ["R", "e"], ["Re", "p"], ["Rep", "l"], ["Repl", "y"],
            ["▁", "1"], ["▁", "2"]
        ]);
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
                    { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always" }
                ]
            },
            "added_tokens": [
                { "id": 500, "content": "<|im_start|>", "special": true },
                { "id": 501, "content": "<|im_end|>", "special": true }
            ],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": merges
            }
        });
        let tok = NativeTokenizer::from_tokenizer_json(
            &serde_json::to_vec(&json).unwrap(),
            512,
            vec![501],
        )
        .unwrap();
        let metaspace_id = tok.encode("▁")[0];

        // Case 1: Template starting with plain text (so Prepend("▁") injects a synthetic leading
        // space byte on token 0) and ending each turn with `<|im_end|>`.
        let tmpl_src = r#"{% for message in messages %}{{ message.role }}: {{ message.content }}<|im_end|>{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"#;
        let tmpl = ChatTemplate::new(tmpl_src.to_string()).unwrap();

        let mut msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "Hi".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "Turn 1".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];
        let r1 = tmpl.render_with_cuts(&msgs, None, true, &tok).unwrap();
        assert_eq!(r1.tokens, tok.encode(&r1.text));
        assert!(
            r1.message_cuts.iter().any(|c| c.role == RetentionRole::Message),
            "Prepend(▁) tokenizer must preserve Message cuts: {:?}",
            r1.message_cuts
        );
        assert!(
            r1.message_cuts.iter().any(|c| c.role == RetentionRole::Anchor),
            "Prepend(▁) tokenizer must preserve Anchor cuts: {:?}",
            r1.message_cuts
        );
        assert_eq!(tmpl.prefix_cache().len(), 1);

        // Turn 2 hits ChatPrefixCache at `<|im_end|>` boundary and encodes suffix with
        // `encode_continuation` -> MUST match cold `tok.encode(&r2.text)` bit-identically with
        // NO spurious `▁` injected after `<|im_end|>`!
        msgs.push(ChatMessage {
            role: "assistant".into(),
            content: "Reply 1".into(),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
        msgs.push(ChatMessage {
            role: "user".into(),
            content: "Turn 2".into(),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
        let r2 = tmpl.render_with_cuts(&msgs, None, true, &tok).unwrap();
        assert_eq!(
            r2.tokens,
            tok.encode(&r2.text),
            "cached prefix + encode_continuation must match cold encode bit-identically"
        );
        // Verify no spurious `▁` token immediately follows `<|im_end|>` (501).
        for win in r2.tokens.windows(2) {
            if win[0] == 501 {
                assert_ne!(
                    win[1], metaspace_id,
                    "no spurious ▁ token may follow special token <|im_end|>"
                );
                assert!(
                    !tok.decode_token_bytes(win[1]).starts_with(b" "),
                    "no spurious leading space may follow special token <|im_end|>"
                );
            }
        }
        assert!(r2.message_cuts.iter().any(|c| c.role == RetentionRole::Message));
        assert!(r2.message_cuts.iter().any(|c| c.role == RetentionRole::Anchor));

        // Case 2: Template WITHOUT special tokens at boundary (prefix ends in plain text)
        // must safely fall back to cold `tok.encode(&full_text)` so BPE never diverges.
        let plain_tmpl = ChatTemplate::new(
            r#"{% for m in messages %}{{ m.role }}: {{ m.content }}
{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"#
                .to_string(),
        )
        .unwrap();
        let p1 = plain_tmpl.render_with_cuts(&msgs[..2], None, true, &tok).unwrap();
        assert_eq!(p1.tokens, tok.encode(&p1.text));
        let p2 = plain_tmpl.render_with_cuts(&msgs, None, true, &tok).unwrap();
        assert_eq!(p2.tokens, tok.encode(&p2.text));
        assert!(p2.message_cuts.iter().any(|c| c.role == RetentionRole::Message));
        assert!(p2.message_cuts.iter().any(|c| c.role == RetentionRole::Anchor));
    }
}
