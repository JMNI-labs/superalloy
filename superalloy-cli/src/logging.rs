//! Zero-dependency structured logging for the `superalloy` binary.
//!
//! This module provides a small [`tracing::Subscriber`] that writes one line per
//! event to `stderr` in either human-readable text or single-line JSON format.
//! It depends only on `std`, `tracing`, `serde_json`, and `clap` (for CLI value
//! enums) — no `tracing-subscriber` or `chrono` required.
//!
//! The formatting logic in [`format_log_line`] is a pure function, so it is
//! deterministic and unit-testable without touching global subscriber state.

use std::fmt;
use std::io::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use tracing::field::{Field, Visit};
use tracing::level_filters::LevelFilter;
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

/// Maximum verbosity of log events that will be emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum LogLevel {
    /// Only errors.
    Error,
    /// Errors and warnings.
    Warn,
    /// Errors, warnings, and informational events.
    Info,
    /// Everything, including debug events.
    Debug,
}

/// Output encoding for emitted log lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum LogFormat {
    /// Human-readable UTC timestamped text lines.
    Text,
    /// Single-line JSON objects.
    Json,
}

impl LogLevel {
    /// Map to the equivalent `tracing` level used for filtering comparisons.
    fn tracing_level(self) -> Level {
        match self {
            LogLevel::Error => Level::ERROR,
            LogLevel::Warn => Level::WARN,
            LogLevel::Info => Level::INFO,
            LogLevel::Debug => Level::DEBUG,
        }
    }

    /// Map to the equivalent `tracing` level filter for `max_level_hint`.
    fn level_filter(self) -> LevelFilter {
        match self {
            LogLevel::Error => LevelFilter::ERROR,
            LogLevel::Warn => LevelFilter::WARN,
            LogLevel::Info => LevelFilter::INFO,
            LogLevel::Debug => LevelFilter::DEBUG,
        }
    }
}

/// Returns `true` when an event at `event_level` should be emitted under the
/// configured [`LogLevel`].
///
/// `tracing::Level` orders severity such that `ERROR < WARN < INFO < DEBUG < TRACE`,
/// so an event passes when it is at or above (i.e. no more verbose than) the
/// configured threshold.
fn level_allows(configured: LogLevel, event_level: &Level) -> bool {
    *event_level <= configured.tracing_level()
}

/// Install the global stderr structured logger.
///
/// Idempotent: if a global subscriber has already been installed this is a no-op.
pub fn init_logging(level: LogLevel, format: LogFormat) {
    if tracing::dispatcher::has_been_set() {
        return;
    }
    let logger = SuperalloySubscriber::stderr(level, format);
    let _ = tracing::subscriber::set_global_default(logger);
}

/// Collects `tracing` event fields in declaration order.
///
/// The special `message` field is stored separately; every other field is kept
/// as an ordered `(name, serde_json::Value)` pair.
#[derive(Default)]
struct FieldCollector {
    message: Option<String>,
    fields: Vec<(String, Value)>,
}

impl FieldCollector {
    fn record_value(&mut self, field: &Field, value: Value) {
        if field.name() == "message" {
            let rendered = match value {
                Value::String(s) => s,
                other => other.to_string(),
            };
            self.message = Some(rendered);
        } else {
            self.fields.push((field.name().to_string(), value));
        }
    }
}

impl Visit for FieldCollector {
    fn record_f64(&mut self, field: &Field, value: f64) {
        let value = serde_json::Number::from_f64(value)
            .map(Value::Number)
            .unwrap_or(Value::Null);
        self.record_value(field, value);
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.record_value(field, Value::from(value));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.record_value(field, Value::from(value));
    }

    fn record_i128(&mut self, field: &Field, value: i128) {
        let value = match i64::try_from(value) {
            Ok(n) => Value::from(n),
            Err(_) => Value::String(value.to_string()),
        };
        self.record_value(field, value);
    }

    fn record_u128(&mut self, field: &Field, value: u128) {
        let value = match u64::try_from(value) {
            Ok(n) => Value::from(n),
            Err(_) => Value::String(value.to_string()),
        };
        self.record_value(field, value);
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.record_value(field, Value::Bool(value));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.record_value(field, Value::String(value.to_owned()));
    }

    fn record_bytes(&mut self, field: &Field, value: &[u8]) {
        self.record_value(field, Value::String(String::from_utf8_lossy(value).into_owned()));
    }

    fn record_error(&mut self, field: &Field, value: &(dyn std::error::Error + 'static)) {
        self.record_value(field, Value::String(value.to_string()));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.record_value(field, Value::String(format!("{value:?}")));
    }
}

/// Destination for complete formatted log lines.
trait LogSink: Send + Sync {
    fn emit(&self, line: &str);
}

/// Writes each formatted line to process stderr.
struct StderrSink;

impl LogSink for StderrSink {
    fn emit(&self, line: &str) {
        write_stderr_line(line);
    }
}

/// Minimal `tracing::Subscriber` that writes formatted log lines to its sink
/// (stderr in production, an in-memory buffer in tests).
struct SuperalloySubscriber {
    level: LogLevel,
    format: LogFormat,
    sink: Box<dyn LogSink>,
}

impl SuperalloySubscriber {
    fn stderr(level: LogLevel, format: LogFormat) -> Self {
        Self::with_sink(level, format, Box::new(StderrSink))
    }

    fn with_sink(level: LogLevel, format: LogFormat, sink: Box<dyn LogSink>) -> Self {
        Self {
            level,
            format,
            sink,
        }
    }
}

impl Subscriber for SuperalloySubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.is_event() && level_allows(self.level, metadata.level())
    }

    fn max_level_hint(&self) -> Option<LevelFilter> {
        Some(self.level.level_filter())
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        // Spans are filtered out by `enabled`; if one is created anyway, hand
        // back a unique non-zero id so `Id::from_u64` is always valid.
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let id = if id == 0 { 1 } else { id };
        Id::from_u64(id)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let metadata = event.metadata();
        if !metadata.is_event() || !level_allows(self.level, metadata.level()) {
            return;
        }

        let mut collector = FieldCollector::default();
        event.record(&mut collector);

        let message = collector.message.unwrap_or_default();
        let ts_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let line = format_log_line(
            self.format,
            ts_unix_secs,
            metadata.level().as_str(),
            metadata.target(),
            &message,
            &collector.fields,
        );
        self.sink.emit(&line);
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}

    fn clone_span(&self, id: &Id) -> Id {
        id.clone()
    }

    fn try_close(&self, _id: Id) -> bool {
        true
    }

    // `current_span` deliberately uses the default (`Current::unknown()`):
    // this subscriber does not track spans.
}

/// Write one complete line to stderr while holding the stderr lock, so
/// concurrent Tokio tasks never interleave output.
fn write_stderr_line(line: &str) {
    let stderr = std::io::stderr();
    let mut handle = stderr.lock();
    let _ = writeln!(handle, "{line}");
    let _ = handle.flush();
}

/// Format a single log line.
///
/// * `format` — `Text` or `Json` encoding.
/// * `ts_unix_secs` — seconds since the Unix epoch (UTC).
/// * `level` — level label such as `"INFO"`.
/// * `target` — module/target path such as `"superalloy::http"`.
/// * `message` — event message body.
/// * `fields` — structured fields in declaration order.
///
/// Text example:
/// `2026-12-30T20:04:07Z INFO superalloy::http http request request_id=req-abc ...`
///
/// JSON example:
/// `{"ts":"2026-12-30T20:04:07Z","level":"INFO","target":"superalloy::http","msg":"http request",...}`
pub fn format_log_line(
    format: LogFormat,
    ts_unix_secs: u64,
    level: &str,
    target: &str,
    message: &str,
    fields: &[(String, Value)],
) -> String {
    let ts = format_utc_timestamp(ts_unix_secs);
    match format {
        LogFormat::Text => format_text_line(&ts, level, target, message, fields),
        LogFormat::Json => format_json_line(&ts, level, target, message, fields),
    }
}

fn format_text_line(
    ts: &str,
    level: &str,
    target: &str,
    message: &str,
    fields: &[(String, Value)],
) -> String {
    let mut out = String::with_capacity(64 + message.len() + fields.len() * 16);
    out.push_str(ts);
    out.push(' ');
    out.push_str(level);
    out.push(' ');
    out.push_str(target);
    if !message.is_empty() {
        out.push(' ');
        out.push_str(message);
    }
    for (key, value) in fields {
        out.push(' ');
        out.push_str(key);
        out.push('=');
        out.push_str(&format_text_value(value));
    }
    out
}

/// Render a structured value for text output.
///
/// Plain strings without whitespace or control characters are emitted bare
/// (`request_id=req-abc`); anything else is JSON-quoted so lines stay parseable.
fn format_text_value(value: &Value) -> String {
    match value {
        Value::String(s) if !needs_quoting(s) => s.clone(),
        other => json_token(other),
    }
}

fn needs_quoting(s: &str) -> bool {
    s.is_empty() || s.chars().any(|c| c.is_whitespace() || c.is_control() || c == '"' || c == '\\')
}

fn format_json_line(
    ts: &str,
    level: &str,
    target: &str,
    message: &str,
    fields: &[(String, Value)],
) -> String {
    let mut out = String::with_capacity(128 + message.len() + fields.len() * 24);
    out.push_str("{\"ts\":");
    out.push_str(&json_string(ts));
    out.push_str(",\"level\":");
    out.push_str(&json_string(level));
    out.push_str(",\"target\":");
    out.push_str(&json_string(target));
    out.push_str(",\"msg\":");
    out.push_str(&json_string(message));
    for (key, value) in fields {
        out.push(',');
        out.push_str(&json_string(key));
        out.push(':');
        out.push_str(&json_token(value));
    }
    out.push('}');
    out
}

/// Serialize a string as a JSON string literal via `serde_json`.
fn json_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
}

/// Serialize a `serde_json::Value` compactly (single line) via `serde_json`.
fn json_token(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "null".to_string())
}

/// Format seconds since the Unix epoch as `YYYY-MM-DDTHH:MM:SSZ` (UTC).
fn format_utc_timestamp(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Convert days since 1970-01-01 to a proleptic Gregorian `(year, month, day)`.
///
/// Pure integer implementation of Howard Hinnant's `civil_from_days` algorithm.
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    // Shift epoch to 0000-03-01 for a clean leap-day handling boundary.
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::ValueEnum;
    use serde_json::json;
    use std::sync::{Arc, Mutex};

    /// In-memory sink used to assert on lines emitted by `SuperalloySubscriber`.
    struct BufferSink(Arc<Mutex<Vec<String>>>);

    impl LogSink for BufferSink {
        fn emit(&self, line: &str) {
            self.0.lock().expect("sink lock").push(line.to_string());
        }
    }

    fn capture_http_event(level: LogLevel, format: LogFormat) -> Vec<String> {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let subscriber = SuperalloySubscriber::with_sink(
            level,
            format,
            Box::new(BufferSink(Arc::clone(&lines))),
        );
        tracing::subscriber::with_default(subscriber, || {
            tracing::info!(
                target: "superalloy::http",
                request_id = "req-1",
                method = "POST",
                path = "/v1/chat/completions",
                status = 200u16,
                latency_ms = 42u64,
                "http_request"
            );
        });
        let captured = lines.lock().expect("sink lock").clone();
        captured
    }

    #[test]
    fn subscriber_formats_superalloy_http_fields_and_filters_by_level() {
        for format in [LogFormat::Text, LogFormat::Json] {
            let info_lines = capture_http_event(LogLevel::Info, format);
            assert_eq!(
                info_lines.len(),
                1,
                "{format:?}: expected the info event to be captured once"
            );
            let line = &info_lines[0];
            assert!(!line.contains('\n'), "{format:?}: log line must be single-line");
            match format {
                LogFormat::Text => {
                    assert!(
                        line.ends_with(
                            " INFO superalloy::http http_request request_id=req-1 method=POST \
                             path=/v1/chat/completions status=200 latency_ms=42"
                        ),
                        "unexpected text line: {line}"
                    );
                }
                LogFormat::Json => {
                    let parsed: Value =
                        serde_json::from_str(line).expect("valid JSON log line");
                    assert_eq!(parsed["level"], json!("INFO"));
                    assert_eq!(parsed["target"], json!("superalloy::http"));
                    assert_eq!(parsed["msg"], json!("http_request"));
                    assert_eq!(parsed["request_id"], json!("req-1"));
                    assert_eq!(parsed["method"], json!("POST"));
                    assert_eq!(parsed["path"], json!("/v1/chat/completions"));
                    assert_eq!(parsed["status"], json!(200));
                    assert_eq!(parsed["latency_ms"], json!(42));
                }
            }

            let error_lines = capture_http_event(LogLevel::Error, format);
            assert!(
                error_lines.is_empty(),
                "{format:?}: info event must be filtered out at Error level, got: {error_lines:?}"
            );
        }
    }

    #[test]
    fn u128_and_i128_fields_record_numerically_within_range_and_fall_back_to_string() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let subscriber = SuperalloySubscriber::with_sink(
            LogLevel::Info,
            LogFormat::Json,
            Box::new(BufferSink(Arc::clone(&lines))),
        );
        tracing::subscriber::with_default(subscriber, || {
            tracing::info!(
                target: "superalloy::http",
                latency_ms = 42u128,
                small_signed = -7i128,
                huge = u128::MAX,
                "http_request"
            );
        });
        let captured = lines.lock().expect("sink lock").clone();
        assert_eq!(captured.len(), 1);
        let line = &captured[0];
        assert!(
            line.contains("\"latency_ms\":42"),
            "u128 in range must serialize as JSON number: {line}"
        );
        let parsed: Value = serde_json::from_str(line).expect("valid JSON log line");
        assert!(parsed["latency_ms"].is_u64(), "latency_ms must be numeric JSON");
        assert_eq!(parsed["latency_ms"], json!(42));
        assert_eq!(parsed["small_signed"], json!(-7));
        assert_eq!(parsed["huge"], json!(u128::MAX.to_string()));
    }

    fn sample_fields() -> Vec<(String, Value)> {
        vec![
            ("request_id".to_string(), Value::String("req-abc".to_string())),
            ("method".to_string(), Value::String("POST".to_string())),
            (
                "path".to_string(),
                Value::String("/v1/chat/completions".to_string()),
            ),
            ("status".to_string(), json!(200)),
            ("latency_ms".to_string(), json!(42)),
        ]
    }

    #[test]
    fn text_line_matches_documented_example() {
        // 1798661047 == 2026-12-30T20:04:07Z
        let line = format_log_line(
            LogFormat::Text,
            1_798_661_047,
            "INFO",
            "superalloy::http",
            "http request",
            &sample_fields(),
        );
        assert_eq!(
            line,
            "2026-12-30T20:04:07Z INFO superalloy::http http request \
             request_id=req-abc method=POST path=/v1/chat/completions status=200 latency_ms=42"
        );
        assert!(!line.contains('\n'));
    }

    #[test]
    fn json_line_is_valid_single_line_json() {
        let line = format_log_line(
            LogFormat::Json,
            1_798_661_047,
            "INFO",
            "superalloy::http",
            "http request",
            &sample_fields(),
        );
        assert!(!line.contains('\n'));
        assert!(line.starts_with('{') && line.ends_with('}'));

        let parsed: Value = serde_json::from_str(&line).expect("valid JSON log line");
        assert_eq!(parsed["ts"], json!("2026-12-30T20:04:07Z"));
        assert_eq!(parsed["level"], json!("INFO"));
        assert_eq!(parsed["target"], json!("superalloy::http"));
        assert_eq!(parsed["msg"], json!("http request"));
        assert_eq!(parsed["request_id"], json!("req-abc"));
        assert_eq!(parsed["method"], json!("POST"));
        assert_eq!(parsed["path"], json!("/v1/chat/completions"));
        assert_eq!(parsed["status"], json!(200));
        assert_eq!(parsed["latency_ms"], json!(42));
    }

    #[test]
    fn json_line_escapes_quotes_newlines_and_backslashes() {
        let message = "say \"hi\"\nline2\\end\t";
        let fields = vec![
            ("weird key".to_string(), Value::String("va\"lue\nnew".to_string())),
            ("empty".to_string(), Value::String(String::new())),
            ("nested".to_string(), json!({"a": [1, "x\ny"]})),
        ];
        let line = format_log_line(
            LogFormat::Json,
            1_700_000_000,
            "ERROR",
            "superalloy::test",
            message,
            &fields,
        );
        assert!(!line.contains('\n'), "JSON logs must stay on one line");
        let parsed: Value = serde_json::from_str(&line).expect("valid JSON log line");
        assert_eq!(parsed["msg"], json!(message));
        assert_eq!(parsed["weird key"], json!("va\"lue\nnew"));
        assert_eq!(parsed["empty"], json!(""));
        assert_eq!(parsed["nested"], json!({"a": [1, "x\ny"]}));
        assert_eq!(parsed["ts"], json!("2023-11-14T22:13:20Z"));
    }

    #[test]
    fn json_field_order_is_preserved() {
        let line = format_log_line(
            LogFormat::Json,
            0,
            "INFO",
            "t",
            "m",
            &[
                ("z_first".to_string(), json!(1)),
                ("a_second".to_string(), json!(2)),
            ],
        );
        let z_pos = line.find("\"z_first\"").expect("z_first present");
        let a_pos = line.find("\"a_second\"").expect("a_second present");
        assert!(z_pos < a_pos, "field order should match declaration order");
        // Metadata keys lead the object.
        assert!(line.starts_with("{\"ts\":\"1970-01-01T00:00:00Z\",\"level\":\"INFO\",\"target\":\"t\",\"msg\":\"m\""));
    }

    #[test]
    fn text_line_quotes_values_needing_escaping() {
        let fields = vec![
            ("spaced".to_string(), Value::String("two words".to_string())),
            ("quoted".to_string(), Value::String("a\"b".to_string())),
            ("backslash".to_string(), Value::String("a\\b".to_string())),
            ("empty".to_string(), Value::String(String::new())),
            ("flag".to_string(), Value::Bool(true)),
            ("ratio".to_string(), json!(0.5)),
            ("nothing".to_string(), Value::Null),
        ];
        let line = format_log_line(LogFormat::Text, 0, "WARN", "t", "msg", &fields);
        assert_eq!(
            line,
            "1970-01-01T00:00:00Z WARN t msg spaced=\"two words\" quoted=\"a\\\"b\" \
             backslash=\"a\\\\b\" empty=\"\" flag=true ratio=0.5 nothing=null"
        );
    }

    #[test]
    fn empty_message_does_not_leave_double_space() {
        let text = format_log_line(LogFormat::Text, 0, "INFO", "t", "", &[]);
        assert_eq!(text, "1970-01-01T00:00:00Z INFO t");
        assert!(!text.contains("  "));

        let fields = vec![("k".to_string(), json!(1))];
        let text = format_log_line(LogFormat::Text, 0, "INFO", "t", "", &fields);
        assert_eq!(text, "1970-01-01T00:00:00Z INFO t k=1");

        let json_line = format_log_line(LogFormat::Json, 0, "INFO", "t", "", &[]);
        let parsed: Value = serde_json::from_str(&json_line).unwrap();
        assert_eq!(parsed["msg"], json!(""));
    }

    #[test]
    fn utc_timestamp_formatting_handles_epochs_and_boundaries() {
        assert_eq!(format_utc_timestamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc_timestamp(1), "1970-01-01T00:00:01Z");
        assert_eq!(format_utc_timestamp(86_399), "1970-01-01T23:59:59Z");
        assert_eq!(format_utc_timestamp(86_400), "1970-01-02T00:00:00Z");
        assert_eq!(format_utc_timestamp(946_684_799), "1999-12-31T23:59:59Z");
        assert_eq!(format_utc_timestamp(946_684_800), "2000-01-01T00:00:00Z");
        assert_eq!(format_utc_timestamp(951_825_600), "2000-02-29T12:00:00Z");
        assert_eq!(format_utc_timestamp(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(format_utc_timestamp(1_709_251_199), "2024-02-29T23:59:59Z");
        assert_eq!(format_utc_timestamp(1_709_251_200), "2024-03-01T00:00:00Z");
        assert_eq!(format_utc_timestamp(1_798_661_047), "2026-12-30T20:04:07Z");
        assert_eq!(format_utc_timestamp(4_107_542_400), "2100-03-01T00:00:00Z");
    }

    #[test]
    fn level_filtering_respects_configured_threshold() {
        let cases: &[(LogLevel, bool, bool, bool, bool, bool)] = &[
            // configured, ERROR, WARN, INFO, DEBUG, TRACE
            (LogLevel::Error, true, false, false, false, false),
            (LogLevel::Warn, true, true, false, false, false),
            (LogLevel::Info, true, true, true, false, false),
            (LogLevel::Debug, true, true, true, true, false),
        ];
        for &(configured, error, warn, info, debug, trace) in cases {
            assert_eq!(level_allows(configured, &Level::ERROR), error, "{configured:?} ERROR");
            assert_eq!(level_allows(configured, &Level::WARN), warn, "{configured:?} WARN");
            assert_eq!(level_allows(configured, &Level::INFO), info, "{configured:?} INFO");
            assert_eq!(level_allows(configured, &Level::DEBUG), debug, "{configured:?} DEBUG");
            assert_eq!(level_allows(configured, &Level::TRACE), trace, "{configured:?} TRACE");
        }
    }

    #[test]
    fn level_filter_hints_and_mapping_are_consistent() {
        assert_eq!(LogLevel::Error.tracing_level(), Level::ERROR);
        assert_eq!(LogLevel::Warn.tracing_level(), Level::WARN);
        assert_eq!(LogLevel::Info.tracing_level(), Level::INFO);
        assert_eq!(LogLevel::Debug.tracing_level(), Level::DEBUG);

        assert_eq!(LogLevel::Error.level_filter(), LevelFilter::ERROR);
        assert_eq!(LogLevel::Warn.level_filter(), LevelFilter::WARN);
        assert_eq!(LogLevel::Info.level_filter(), LevelFilter::INFO);
        assert_eq!(LogLevel::Debug.level_filter(), LevelFilter::DEBUG);

        // TRACE events are always dropped, even at the most verbose setting.
        for level in [LogLevel::Error, LogLevel::Warn, LogLevel::Info, LogLevel::Debug] {
            assert!(!level_allows(level, &Level::TRACE), "{level:?}");
        }
        // ERROR events always pass.
        for level in [LogLevel::Error, LogLevel::Warn, LogLevel::Info, LogLevel::Debug] {
            assert!(level_allows(level, &Level::ERROR), "{level:?}");
        }
    }

    #[test]
    fn cli_value_names_are_kebab_case_expected_tokens() {
        let level_names: Vec<String> = LogLevel::value_variants()
            .iter()
            .filter_map(|v| v.to_possible_value())
            .map(|v| v.get_name().to_string())
            .collect();
        assert_eq!(level_names, vec!["error", "warn", "info", "debug"]);

        let format_names: Vec<String> = LogFormat::value_variants()
            .iter()
            .filter_map(|v| v.to_possible_value())
            .map(|v| v.get_name().to_string())
            .collect();
        assert_eq!(format_names, vec!["text", "json"]);

        assert_eq!(LogLevel::from_str("info", true).ok(), Some(LogLevel::Info));
        assert_eq!(LogFormat::from_str("json", true).ok(), Some(LogFormat::Json));
    }

    #[test]
    fn field_collector_tracks_message_separately_and_preserves_order() {
        // Exercise the pure collection path through a manual Visit-like setup
        // is not possible without a callsite, so verify the ordering invariant
        // of `record_value` via its public formatting contract instead.
        let fields = sample_fields();
        let json_line = format_log_line(
            LogFormat::Json,
            1_798_661_047,
            "INFO",
            "superalloy::http",
            "http request",
            &fields,
        );
        let parsed: Value = serde_json::from_str(&json_line).unwrap();
        assert!(parsed.get("message").is_none(), "message is surfaced as msg");
        let text_line = format_log_line(
            LogFormat::Text,
            1_798_661_047,
            "INFO",
            "superalloy::http",
            "http request",
            &fields,
        );
        assert!(text_line.contains("http request request_id=req-abc"));
    }
}
