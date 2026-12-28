//! User-specified serving limits and CLI/config parsers.

use std::fmt;
use std::net::Ipv6Addr;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

/// Default shutdown drain duration when `--prefix-cache-drain-on-shutdown=on` (or bare flag) is used.
pub const DEFAULT_DRAIN_ON_SHUTDOWN: Duration = Duration::from_secs(60);

/// The history capacity to retain in the shared physical KV page pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCacheLimit {
    #[default]
    Memory,
    Context,
    Concurrency,
}

impl FromStr for KvCacheLimit {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "memory" => Ok(Self::Memory),
            "context" => Ok(Self::Context),
            "concurrency" => Ok(Self::Concurrency),
            _ => Err("KV cache limit must be memory, context, or concurrency".into()),
        }
    }
}

impl fmt::Display for KvCacheLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Memory => "memory",
            Self::Context => "context",
            Self::Concurrency => "concurrency",
        })
    }
}

/// Storage tier for auxiliary embedding tables (PLE / Engram).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmbeddingTableStorage {
    #[default]
    Disk,
    Ram,
}

impl FromStr for EmbeddingTableStorage {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "disk" => Ok(Self::Disk),
            "ram" => Ok(Self::Ram),
            _ => Err("embedding table storage must be disk or ram".into()),
        }
    }
}

impl fmt::Display for EmbeddingTableStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Disk => "disk",
            Self::Ram => "ram",
        })
    }
}

/// A per-device serving budget, or the memory to leave available at startup.
///
/// Per-device memory limit semantics:
/// - `Bytes(b)` (`30G`, `1.5GiB`): cap total occupied Metal memory at `b` bytes.
/// - `Reserve(r)` (`-12G`, `-0KiB`): leave `r` bytes (plus runtime headroom) free below working set.
/// - `Fraction(f)` (`0.8`, `1.0`): cap total occupied Metal memory at `floor(total * f)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MemoryLimit {
    Bytes(u64),
    Reserve(u64),
    Fraction(f64),
}

impl MemoryLimit {
    pub fn validate(self) -> Result<(), String> {
        match self {
            Self::Bytes(0) => Err("occupied memory limit must be positive".into()),
            Self::Fraction(f) if !f.is_finite() || !(0.0 < f && f <= 1.0) => {
                Err("memory fraction must be greater than zero and at most one".into())
            }
            _ => Ok(()),
        }
    }

    /// Resolve this limit against `total_bytes` using exact integer arithmetic.
    ///
    /// - `Bytes(b)` resolves to `b`.
    /// - `Reserve(r)` resolves to `total_bytes.saturating_sub(r)`.
    /// - `Fraction(f)` resolves to `floor(total_bytes * f)` computed from the exact decimal
    ///   rational represented by the shortest decimal form of `f` (for example `0.7` -> `7/10`,
    ///   so `resolve_bytes(100) == 70`), clamped to `<= total_bytes`.
    pub fn resolve_bytes(&self, total_bytes: u64) -> u64 {
        match *self {
            Self::Bytes(bytes) => bytes,
            Self::Reserve(reserve) => total_bytes.saturating_sub(reserve),
            Self::Fraction(fraction) => resolve_fraction(fraction, total_bytes),
        }
    }

    /// Occupied-memory cap in bytes, or `None` for reserve limits.
    pub fn occupied_bytes(self, total: u64) -> Option<u64> {
        match self {
            Self::Reserve(_) => None,
            _ => Some(self.resolve_bytes(total)),
        }
    }
}

/// Exact integer floor of `total_bytes * fraction`, using decimal rational math.
fn resolve_fraction(fraction: f64, total_bytes: u64) -> u64 {
    if !fraction.is_finite() || fraction <= 0.0 {
        return 0;
    }
    if fraction >= 1.0 {
        return total_bytes;
    }
    if let Some((numerator, denominator)) = decimal_fraction_ratio(fraction) {
        if let Some(product) = u128::from(total_bytes).checked_mul(numerator) {
            let resolved = product / denominator;
            return resolved.min(u128::from(total_bytes)) as u64;
        }
    }
    resolve_fraction_binary(fraction, total_bytes)
}

/// Convert the shortest decimal display form of `fraction` (`0.7`, `0.85`, `0.125`)
/// into an exact `numerator / denominator` rational when both fit in `u128`.
fn decimal_fraction_ratio(fraction: f64) -> Option<(u128, u128)> {
    let text = format!("{fraction}");
    let (integer_digits, fractional_digits) = match text.split_once('.') {
        Some((integer, fractional)) => (integer, fractional),
        None => (text.as_str(), ""),
    };
    if integer_digits.is_empty() && fractional_digits.is_empty() {
        return None;
    }
    if !integer_digits.bytes().all(|b| b.is_ascii_digit())
        || !fractional_digits.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let mut numerator: u128 = 0;
    for byte in integer_digits.bytes().chain(fractional_digits.bytes()) {
        numerator = numerator
            .checked_mul(10)?
            .checked_add(u128::from(byte - b'0'))?;
    }
    let mut denominator: u128 = 1;
    for _ in 0..fractional_digits.len() {
        denominator = denominator.checked_mul(10)?;
    }
    if denominator == 0 {
        return None;
    }
    Some((numerator, denominator))
}

/// Fallback exact binary floor for fractions whose decimal form exceeds `u128`, such as
/// very small subnormal values. `fraction` is finite and strictly between `0` and `1`.
fn resolve_fraction_binary(fraction: f64, total_bytes: u64) -> u64 {
    let bits = fraction.to_bits();
    let exponent_bits = ((bits >> 52) & 0x7ff) as i32;
    let mantissa_bits = bits & ((1u64 << 52) - 1);
    let (mantissa, exponent) = if exponent_bits == 0 {
        (mantissa_bits, 1 - 1023 - 52)
    } else {
        (mantissa_bits | (1u64 << 52), exponent_bits - 1023 - 52)
    };
    if mantissa == 0 {
        return 0;
    }
    let product = u128::from(total_bytes) * u128::from(mantissa);
    if exponent >= 0 {
        total_bytes
    } else {
        let shift = (-exponent) as u32;
        if shift >= 128 {
            0
        } else {
            (product >> shift) as u64
        }
    }
}

impl FromStr for MemoryLimit {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim();
        let invalid = || {
            "memory limit must be a positive size (30G), a reserve (-30G), or a fraction greater than zero and at most one (0.8)".to_owned()
        };
        let (reserve, number) = match value.strip_prefix('-') {
            Some(number) => (true, number),
            None => (false, value),
        };
        // Bare numbers are fractions. Byte sizes require a unit to avoid ambiguity at 1.
        if number.chars().any(|c| c.is_ascii_alphabetic()) {
            let bytes = parse_size(number).map_err(|_| invalid())?;
            if bytes == 0 && !reserve {
                // Explicit `0B` exists so `MemoryLimit::Bytes(0)` Display round-trips;
                // `validate()` still rejects it as a serving cap.
                if !number.trim().eq_ignore_ascii_case("0b") {
                    return Err(invalid());
                }
            }
            Ok(if reserve {
                Self::Reserve(bytes)
            } else {
                Self::Bytes(bytes)
            })
        } else {
            let fraction = number.parse::<f64>().map_err(|_| invalid())?;
            if reserve
                || !number.chars().all(|c| c.is_ascii_digit() || c == '.')
                || !fraction.is_finite()
                || !(0.0 < fraction && fraction <= 1.0)
            {
                return Err(invalid());
            }
            Ok(Self::Fraction(fraction))
        }
    }
}

impl fmt::Display for MemoryLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bytes(bytes) | Self::Reserve(bytes) => {
                if matches!(self, Self::Reserve(_)) {
                    f.write_str("-")?;
                }
                if *bytes > 0 {
                    for (unit, suffix) in [
                        (1u64 << 40, "TiB"),
                        (1u64 << 30, "GiB"),
                        (1u64 << 20, "MiB"),
                        (1u64 << 10, "KiB"),
                    ] {
                        if *bytes >= unit && *bytes % unit == 0 {
                            write!(f, "{}{suffix}", *bytes / unit)?;
                            return Ok(());
                        }
                    }
                }
                write!(f, "{bytes}B")
            }
            Self::Fraction(fraction) => write!(f, "{fraction}"),
        }
    }
}

/// Parse a byte count with an optional binary `B`, `K`/`KB`/`KiB`, `M`/`MB`/`MiB`,
/// `G`/`GB`/`GiB`, or `T`/`TB`/`TiB` suffix (case-insensitive, fractional supported).
///
/// Uses exact `u128` decimal arithmetic (`integer_part * unit + floor(frac_part * unit)`)
/// so values up to `u64::MAX` round-trip without `f64` precision loss or rounding overshoot.
pub fn parse_size(text: &str) -> Result<u64, String> {
    let text = text.trim();
    let digits = text
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(text.len());
    let (number, suffix) = text.split_at(digits);
    let suffix = suffix.trim().to_ascii_uppercase();
    let shift: u32 = match suffix.as_str() {
        "" | "B" => 0,
        "K" | "KB" | "KIB" => 10,
        "M" | "MB" | "MIB" => 20,
        "G" | "GB" | "GIB" => 30,
        "T" | "TB" | "TIB" => 40,
        _ => return Err(invalid_size(text)),
    };
    if number.is_empty() || number.bytes().filter(|b| *b == b'.').count() > 1 {
        return Err(invalid_size(text));
    }
    let (integer_digits, fractional_digits) = match number.split_once('.') {
        Some((integer, fractional)) => (integer, fractional),
        None => (number, ""),
    };
    if integer_digits.is_empty() && fractional_digits.is_empty() {
        return Err(invalid_size(text));
    }
    if !integer_digits.bytes().all(|b| b.is_ascii_digit())
        || !fractional_digits.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(invalid_size(text));
    }
    let unit = 1u128 << shift;
    let mut integer_value: u128 = 0;
    for byte in integer_digits.bytes() {
        integer_value = integer_value
            .checked_mul(10)
            .and_then(|v| v.checked_add(u128::from(byte - b'0')))
            .ok_or_else(|| invalid_size(text))?;
        if integer_value > u128::from(u64::MAX) {
            return Err(invalid_size(text));
        }
    }
    let integer_bytes = integer_value
        .checked_mul(unit)
        .ok_or_else(|| invalid_size(text))?;
    if integer_bytes > u128::from(u64::MAX) {
        return Err(invalid_size(text));
    }
    let fractional_bytes = fractional_digits_to_units(fractional_digits, unit)
        .ok_or_else(|| invalid_size(text))?;
    let total = integer_bytes
        .checked_add(fractional_bytes)
        .ok_or_else(|| invalid_size(text))?;
    if total > u128::from(u64::MAX) {
        return Err(invalid_size(text));
    }
    Ok(total as u64)
}

/// Compute `floor(decimal_fraction * unit)` exactly, where `digits` is the digit string
/// after the decimal point and `unit` is a binary power-of-two byte multiplier.
fn fractional_digits_to_units(digits: &str, unit: u128) -> Option<u128> {
    let trimmed = digits.trim_start_matches('0');
    if trimmed.is_empty() {
        return Some(0);
    }
    let fractional_digits = digits.len();
    let mut product: Vec<u8> = Vec::with_capacity(trimmed.len() + 16);
    let mut carry: u128 = 0;
    for byte in trimmed.bytes().rev() {
        let value = u128::from(byte - b'0') * unit + carry;
        product.push((value % 10) as u8);
        carry = value / 10;
    }
    while carry > 0 {
        product.push((carry % 10) as u8);
        carry /= 10;
    }
    if fractional_digits >= product.len() {
        return Some(0);
    }
    let mut result: u128 = 0;
    for &digit in product[fractional_digits..].iter().rev() {
        result = result
            .checked_mul(10)?
            .checked_add(u128::from(digit))?;
    }
    Some(result)
}

fn invalid_size(text: &str) -> String {
    format!(
        "size {text:?} must be a number with an optional B, K, M, G, or T suffix, such as \"16G\""
    )
}

/// Device memory topology classification used to decide how aggressively serving capacity
/// should shed concurrency before shrinking per-request context.
///
/// All supported hosts are Apple Silicon unified-memory machines; there is no discrete-VRAM
/// topology in the serving model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMemoryTopology {
    /// Unified memory reserved primarily for inference with substantial OS headroom.
    DedicatedUnified,
    /// Unified memory shared with interactive desktop/laptop applications.
    InteractiveUnified,
}

/// Default minimum cached tokens required per active request slot when shedding concurrency.
pub const DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE: u64 = 8_192;

/// Classify an Apple Silicon unified-memory host from physical RAM, Metal recommended
/// working-set size, and whether the machine is an interactive workstation.
///
/// Desktop/laptop workstations (for example 64 GB or 96 GB machines shared with macOS apps)
/// are `InteractiveUnified`. Headless inference boxes with at least 64 GiB physical memory
/// and at least 20% headroom beyond the recommended working set are `DedicatedUnified`.
/// Unknown or zero telemetry defaults conservatively to `InteractiveUnified`.
pub fn classify_apple_silicon_topology(
    physical_memory_bytes: u64,
    recommended_working_set_bytes: u64,
    interactive_workstation: bool,
) -> DeviceMemoryTopology {
    const MIN_DEDICATED_PHYSICAL_BYTES: u64 = 64 << 30;
    if physical_memory_bytes == 0 || recommended_working_set_bytes == 0 {
        return DeviceMemoryTopology::InteractiveUnified;
    }
    if interactive_workstation {
        return DeviceMemoryTopology::InteractiveUnified;
    }
    let working_set = recommended_working_set_bytes.min(physical_memory_bytes);
    let headroom = physical_memory_bytes - working_set;
    if physical_memory_bytes >= MIN_DEDICATED_PHYSICAL_BYTES
        && headroom >= physical_memory_bytes / 5
    {
        DeviceMemoryTopology::DedicatedUnified
    } else {
        DeviceMemoryTopology::InteractiveUnified
    }
}

/// Resolved concurrency and per-request context plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConcurrencyContextPlan {
    /// Effective active request concurrency after shedding (`>= 1`).
    pub effective_max_active: u32,
    /// Total KV pages retained in the pool.
    pub effective_kv_pages: u32,
    /// Effective per-request context in tokens after sizing.
    pub effective_context_tokens: u64,
    /// Original requested concurrency when it was shed (`None` when unchanged).
    pub shed_concurrency_from: Option<u32>,
    /// Device memory topology used for planning.
    pub topology: DeviceMemoryTopology,
}

/// Plan active concurrency and per-request context from a fixed KV page budget.
///
/// Concurrency is deterministically shed downward to preserve at least
/// `min_request_tokens` (defaults to [`DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE`] when zero) of
/// per-request context before any per-request context reduction below that floor is considered.
/// Planning fails only when even a single active request cannot fit the minimum page requirement.
///
/// `topology` controls how the per-request token floor is enforced:
/// - `InteractiveUnified` enforces the full `min_request_tokens` floor strictly and fails when
///   even one active request cannot fit it, because memory is shared with interactive apps.
/// - `DedicatedUnified` preserves the full floor whenever at least one request fits it, but
///   clamps the single-request floor down to the available KV pool instead of failing when the
///   dedicated budget cannot hold the requested floor.
pub fn plan_concurrency_and_context(
    requested_max_active: u32,
    available_kv_pages: u32,
    page_tokens: u64,
    max_sequence_tokens: u64,
    min_request_tokens: u64,
    topology: DeviceMemoryTopology,
) -> Result<ConcurrencyContextPlan, String> {
    if page_tokens == 0 {
        return Err("page_tokens must be positive".to_string());
    }
    if max_sequence_tokens == 0 {
        return Err("max_sequence_tokens must be positive".to_string());
    }
    let requested = requested_max_active.max(1);
    let min_tokens = if min_request_tokens == 0 {
        DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE
    } else {
        min_request_tokens
    };
    let min_pages_per_req = min_tokens.div_ceil(page_tokens).max(1);
    let available_pages = u64::from(available_kv_pages);
    if available_pages < min_pages_per_req {
        let shortfall = || {
            format!(
                "available KV capacity {available_kv_pages} pages is below the minimum {min_pages_per_req} pages required to preserve {min_tokens} tokens per request at {page_tokens} tokens per page"
            )
        };
        match topology {
            DeviceMemoryTopology::InteractiveUnified => return Err(shortfall()),
            DeviceMemoryTopology::DedicatedUnified => {
                if available_pages == 0 {
                    return Err(shortfall());
                }
            }
        }
    }
    // On dedicated unified memory a single request may use the full pool even when it cannot
    // meet the nominal floor; interactive unified memory keeps the strict floor above.
    let pages_per_req_floor = min_pages_per_req.min(available_pages);
    let affordable_active = (available_pages / pages_per_req_floor).max(1);
    let effective_max_active = u64::from(requested).min(affordable_active).max(1) as u32;
    let shed_concurrency_from = if effective_max_active < requested {
        Some(requested)
    } else {
        None
    };
    let pages_per_request = available_kv_pages / effective_max_active.max(1);
    let effective_context_tokens = u64::from(pages_per_request)
        .saturating_mul(page_tokens)
        .min(max_sequence_tokens);
    Ok(ConcurrencyContextPlan {
        effective_max_active,
        effective_kv_pages: available_kv_pages,
        effective_context_tokens,
        shed_concurrency_from,
        topology,
    })
}

/// Parse a positive duration (`ms`, `s`, `m`, `h`, `d`, or bare seconds).
fn parse_positive_duration(text: &str) -> Option<Duration> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    let (number, scale) = [
        ("ms", 0.001),
        ("s", 1.0),
        ("m", 60.0),
        ("h", 3600.0),
        ("d", 86_400.0),
    ]
    .into_iter()
    .find_map(|(suffix, scale)| lower.strip_suffix(suffix).map(|n| (n, scale)))
    .unwrap_or((lower.as_str(), 1.0));
    let number = number.trim();
    if number.is_empty() || !number.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return None;
    }
    let seconds = number.parse::<f64>().ok()? * scale;
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|d| !d.is_zero() && d.as_secs() < (1u64 << 63))
}

/// Parse `off` (`Ok(None)`) or a positive duration such as `90s`, `2m`, `1h`, `1d` (`Ok(Some(d))`).
pub fn parse_duration(text: &str) -> Result<Option<Duration>, String> {
    let trimmed = text.trim();
    if trimmed.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    parse_positive_duration(trimmed)
        .map(Some)
        .ok_or_else(|| "duration must be off or a positive duration such as 90s, 2m, 1h, or 1d".into())
}

/// Parse `--prefix-cache-drain-on-shutdown`: `on` -> `Some(60s)`, `off` / `0` -> `None`,
/// or a positive duration (`90s`, `2m`, `1h`, `1d`) -> `Some(d)`.
pub fn parse_drain_on_shutdown(text: &str) -> Result<Option<Duration>, String> {
    let trimmed = text.trim();
    if trimmed.eq_ignore_ascii_case("on") {
        return Ok(Some(DEFAULT_DRAIN_ON_SHUTDOWN));
    }
    if trimmed.eq_ignore_ascii_case("off") || trimmed == "0" {
        return Ok(None);
    }
    parse_positive_duration(trimmed).map(Some).ok_or_else(|| {
        "shutdown drain must be on, off, or a positive duration such as 90s or 2m".into()
    })
}

/// Parsed prefix-cache pool transport endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolAddress {
    Unix(PathBuf),
    TcpPlaintext(String),
    TcpTls(String),
}

/// Validate a prefix-cache pool address (`unix:PATH`, `HOST:PORT`, or `tls:HOST:PORT`).
pub fn parse_pool_address(text: &str) -> Result<String, String> {
    parse_pool_address_kind(text).map(|_| text.trim().to_owned())
}

/// Parse and classify a prefix-cache pool address (`unix:PATH`, `HOST:PORT`, or `tls:HOST:PORT`).
pub fn parse_pool_address_kind(text: &str) -> Result<PoolAddress, String> {
    let text = text.trim();
    let invalid =
        || format!("invalid pool address '{text}': use unix:PATH, HOST:PORT or tls:HOST:PORT");
    if let Some(path) = text.strip_prefix("unix:") {
        return if path.is_empty() || path.chars().any(char::is_control) {
            Err(invalid())
        } else {
            Ok(PoolAddress::Unix(PathBuf::from(path)))
        };
    }
    let is_tls = text.starts_with("tls:");
    let address = text.strip_prefix("tls:").unwrap_or(text);
    let host_valid = |host: &str| {
        if let Some(ip) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            return ip.parse::<Ipv6Addr>().is_ok();
        }
        !host.is_empty()
            && host
                .strip_suffix('.')
                .unwrap_or(host)
                .split('.')
                .all(|label| {
                    !label.is_empty()
                        && !label.starts_with('-')
                        && !label.ends_with('-')
                        && label
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || c == b'-')
                })
    };
    match address.rsplit_once(':') {
        Some((host, port))
            if host_valid(host)
                && !port.is_empty()
                && port.bytes().all(|c| c.is_ascii_digit())
                && port.parse::<u16>().is_ok_and(|p| p != 0) =>
        {
            Ok(if is_tls {
                PoolAddress::TcpTls(address.to_owned())
            } else {
                PoolAddress::TcpPlaintext(address.to_owned())
            })
        }
        _ => Err(invalid()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_limits_parse_validate_and_round_trip() {
        for (text, expected) in [
            ("30g", MemoryLimit::Bytes(30 << 30)),
            ("-30g", MemoryLimit::Reserve(30 << 30)),
            ("-0KiB", MemoryLimit::Reserve(0)),
            ("1.5GiB", MemoryLimit::Bytes(3 << 29)),
            ("0.8", MemoryLimit::Fraction(0.8)),
            ("1", MemoryLimit::Fraction(1.0)),
            ("1.0", MemoryLimit::Fraction(1.0)),
            ("0.001K", MemoryLimit::Bytes(1)),
            ("512B", MemoryLimit::Bytes(512)),
        ] {
            let parsed: MemoryLimit = text.parse().unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(parsed, expected, "{text}");
            parsed.validate().unwrap();
            assert_eq!(parsed.to_string().parse::<MemoryLimit>().unwrap(), parsed);
        }

        assert_eq!(
            MemoryLimit::Bytes(10 << 30).occupied_bytes(64 << 30),
            Some(10 << 30)
        );
        assert_eq!(
            MemoryLimit::Fraction(0.5).occupied_bytes(64 << 30),
            Some(32 << 30)
        );
        assert_eq!(MemoryLimit::Reserve(8 << 30).occupied_bytes(64 << 30), None);
        assert!(MemoryLimit::Bytes(0).validate().is_err());
        assert!(MemoryLimit::Fraction(0.0).validate().is_err());
        assert!(MemoryLimit::Fraction(1.1).validate().is_err());
        assert!(MemoryLimit::Fraction(f64::NAN).validate().is_err());

        for text in [
            "",
            "0",
            "0G",
            "-0.8",
            "1.1",
            "30",
            "NaN",
            "inf",
            "1e-1",
            "--2G",
            "2P",
            "18446744073709551616T",
        ] {
            assert!(text.parse::<MemoryLimit>().is_err(), "{text}");
        }
    }

    #[test]
    fn kv_cache_limit_and_embedding_storage_round_trip() {
        for (s, v) in [
            ("memory", KvCacheLimit::Memory),
            ("context", KvCacheLimit::Context),
            ("concurrency", KvCacheLimit::Concurrency),
        ] {
            assert_eq!(s.parse::<KvCacheLimit>().unwrap(), v);
            assert_eq!(v.to_string(), s);
        }
        assert!("bogus".parse::<KvCacheLimit>().is_err());

        for (s, v) in [
            ("disk", EmbeddingTableStorage::Disk),
            ("ram", EmbeddingTableStorage::Ram),
        ] {
            assert_eq!(s.parse::<EmbeddingTableStorage>().unwrap(), v);
            assert_eq!(v.to_string(), s);
        }
        assert!("ssd".parse::<EmbeddingTableStorage>().is_err());
    }

    #[test]
    fn parse_size_variants() {
        assert_eq!(parse_size("0").unwrap(), 0);
        assert_eq!(parse_size("512B").unwrap(), 512);
        assert_eq!(parse_size("4K").unwrap(), 4 << 10);
        assert_eq!(parse_size("4kb").unwrap(), 4 << 10);
        assert_eq!(parse_size("4KiB").unwrap(), 4 << 10);
        assert_eq!(parse_size("1.5G").unwrap(), 3 << 29);
        assert_eq!(parse_size("0.5GiB").unwrap(), 512 << 20);
        assert_eq!(parse_size("2TiB").unwrap(), 2 << 40);
        assert!(parse_size("").is_err());
        assert!(parse_size("-4G").is_err());
        assert!(parse_size("1.2.3G").is_err());
        assert!(parse_size("99999999T").is_err());
    }

    #[test]
    fn memory_limit_display_from_str_round_trips_bit_exact() {
        for bytes in [
            0u64,
            1,
            512,
            1023,
            1024,
            3 << 29,
            5 << 30,
            1 << 40,
            (1u64 << 53) + 1,
            (1u64 << 53) + 7,
            u64::MAX,
        ] {
            for limit in [MemoryLimit::Bytes(bytes), MemoryLimit::Reserve(bytes)] {
                let text = limit.to_string();
                let parsed: MemoryLimit = text
                    .parse()
                    .unwrap_or_else(|e| panic!("{text}: {e}"));
                assert_eq!(parsed, limit, "display {text:?} must round-trip");
            }
        }
        assert_eq!(MemoryLimit::Bytes(0).to_string(), "0B");
        assert_eq!(MemoryLimit::Bytes(512).to_string(), "512B");
        assert_eq!(MemoryLimit::Bytes(1023).to_string(), "1023B");
        assert_eq!(MemoryLimit::Bytes(1024).to_string(), "1KiB");
        assert_eq!(
            MemoryLimit::Bytes(u64::MAX).to_string(),
            "18446744073709551615B"
        );
        for fraction in [0.5, 0.7, 0.85, 0.125, 1.0, 0.333_333_333_333_333_3] {
            let limit = MemoryLimit::Fraction(fraction);
            let text = limit.to_string();
            assert_eq!(text.parse::<MemoryLimit>().unwrap(), limit, "{text}");
        }
    }

    #[test]
    fn parse_size_is_exact_across_u64_range_and_fractions() {
        assert_eq!(parse_size("18446744073709551615B").unwrap(), u64::MAX);
        assert_eq!(parse_size("18446744073709551615").unwrap(), u64::MAX);
        assert_eq!(parse_size("1.5GiB").unwrap(), 3 << 29);
        assert_eq!(parse_size("0.5KiB").unwrap(), 512);
        assert_eq!(parse_size("0.7").unwrap(), 0);
        assert_eq!(parse_size("1.9999999999999999B").unwrap(), 1);
        assert!(parse_size("18446744073709551616B").is_err());
        assert!(parse_size("+1G").is_err());
        assert!(parse_size(".").is_err());
        assert!(parse_size("NaN").is_err());
        assert!(parse_size("inf").is_err());
        assert!(parse_size("-1G").is_err());
        assert!(parse_size("0.5.5G").is_err());
        assert!(parse_size("16E").is_err());
    }

    #[test]
    fn memory_limit_fraction_resolution_is_exact() {
        assert_eq!(MemoryLimit::Fraction(0.7).resolve_bytes(100), 70);
        assert_eq!(MemoryLimit::Fraction(0.85).resolve_bytes(100), 85);
        assert_eq!(MemoryLimit::Fraction(0.125).resolve_bytes(1024), 128);
        let large = (1u64 << 60) + 100;
        assert_eq!(MemoryLimit::Fraction(0.5).resolve_bytes(large), large / 2);
        assert_eq!(MemoryLimit::Fraction(1.0).resolve_bytes(large), large);
        assert_eq!(MemoryLimit::Fraction(0.5).resolve_bytes(u64::MAX), u64::MAX / 2);
        assert_eq!(MemoryLimit::Fraction(1.0).resolve_bytes(u64::MAX), u64::MAX);
        for total in [0u64, 1, 7, 100, (1u64 << 53) + 1, u64::MAX] {
            let resolved = MemoryLimit::Fraction(0.999_999_999_999_999_9).resolve_bytes(total);
            assert!(resolved <= total);
        }
    }

    #[test]
    fn topology_classification_distinguishes_interactive_and_dedicated_unified() {
        assert_eq!(
            classify_apple_silicon_topology(64 << 30, 48 << 30, true),
            DeviceMemoryTopology::InteractiveUnified
        );
        assert_eq!(
            classify_apple_silicon_topology(96 << 30, 72 << 30, true),
            DeviceMemoryTopology::InteractiveUnified
        );
        assert_eq!(
            classify_apple_silicon_topology(256 << 30, 192 << 30, false),
            DeviceMemoryTopology::DedicatedUnified
        );
        assert_eq!(
            classify_apple_silicon_topology(64 << 30, 60 << 30, false),
            DeviceMemoryTopology::InteractiveUnified
        );
    }

    #[test]
    fn concurrency_plan_sheds_active_before_shrinking_context_floor() {
        // 64 tokens/page, 8192-token floor => 128 pages per active request.
        // 512 pages afford exactly 4 active requests (shed from 16).
        let plan = plan_concurrency_and_context(
            16,
            512,
            64,
            131_072,
            8_192,
            DeviceMemoryTopology::DedicatedUnified,
        )
        .unwrap();
        assert_eq!(plan.effective_max_active, 4);
        assert_eq!(plan.effective_kv_pages, 512);
        assert_eq!(plan.effective_context_tokens, 8_192);
        assert_eq!(plan.shed_concurrency_from, Some(16));
        assert_eq!(plan.topology, DeviceMemoryTopology::DedicatedUnified);

        // Zero min_request_tokens uses the 8192 default.
        let defaulted = plan_concurrency_and_context(
            16,
            512,
            64,
            131_072,
            0,
            DeviceMemoryTopology::DedicatedUnified,
        )
        .unwrap();
        assert_eq!(defaulted.effective_max_active, 4);
        assert_eq!(defaulted.effective_context_tokens, 8_192);

        // 511 pages shed to 3 active and retain > floor context.
        let tighter = plan_concurrency_and_context(
            16,
            511,
            64,
            131_072,
            8_192,
            DeviceMemoryTopology::InteractiveUnified,
        )
        .unwrap();
        assert_eq!(tighter.effective_max_active, 3);
        assert_eq!(tighter.effective_context_tokens, 10_880);
        assert!(tighter.effective_context_tokens >= 8_192);

        // Interactive unified memory enforces the floor strictly (127 pages errors), while
        // dedicated unified memory clamps the single-request floor to the available pool.
        let interactive_short = plan_concurrency_and_context(
            4,
            127,
            64,
            131_072,
            8_192,
            DeviceMemoryTopology::InteractiveUnified,
        )
        .unwrap_err();
        assert!(
            interactive_short.contains("below the minimum 128 pages"),
            "{interactive_short}"
        );
        let dedicated_short = plan_concurrency_and_context(
            4,
            127,
            64,
            131_072,
            8_192,
            DeviceMemoryTopology::DedicatedUnified,
        )
        .unwrap();
        assert_eq!(dedicated_short.effective_max_active, 1);
        assert_eq!(dedicated_short.effective_context_tokens, 8_128);

        // Full requested concurrency fits without shedding.
        let unshaken = plan_concurrency_and_context(
            4,
            1024,
            64,
            131_072,
            8_192,
            DeviceMemoryTopology::InteractiveUnified,
        )
        .unwrap();
        assert_eq!(unshaken.effective_max_active, 4);
        assert_eq!(unshaken.shed_concurrency_from, None);
        assert!(unshaken.effective_context_tokens >= 16_384);

        // Fails cleanly when even one active request cannot fit the floor.
        let err = plan_concurrency_and_context(
            4,
            127,
            64,
            131_072,
            8_192,
            DeviceMemoryTopology::InteractiveUnified,
        )
        .unwrap_err();
        assert!(err.contains("below the minimum 128 pages"), "{err}");
    }

    #[test]
    fn parse_durations_and_drain() {
        assert_eq!(parse_duration("off").unwrap(), None);
        assert_eq!(parse_duration("OFF").unwrap(), None);
        assert_eq!(parse_duration("90s").unwrap(), Some(Duration::from_secs(90)));
        assert_eq!(parse_duration("2m").unwrap(), Some(Duration::from_secs(120)));
        assert_eq!(parse_duration("1h").unwrap(), Some(Duration::from_secs(3600)));
        assert_eq!(parse_duration("1d").unwrap(), Some(Duration::from_secs(86400)));
        assert_eq!(
            parse_duration("250ms").unwrap(),
            Some(Duration::from_millis(250))
        );
        assert!(parse_duration("0").is_err());
        assert!(parse_duration("0s").is_err());
        assert!(parse_duration("on").is_err());
        assert!(parse_duration("-5s").is_err());

        assert_eq!(
            parse_drain_on_shutdown("on").unwrap(),
            Some(DEFAULT_DRAIN_ON_SHUTDOWN)
        );
        assert_eq!(parse_drain_on_shutdown("off").unwrap(), None);
        assert_eq!(parse_drain_on_shutdown("0").unwrap(), None);
        assert_eq!(
            parse_drain_on_shutdown("90s").unwrap(),
            Some(Duration::from_secs(90))
        );
        assert_eq!(
            parse_drain_on_shutdown("2m").unwrap(),
            Some(Duration::from_secs(120))
        );
        assert!(parse_drain_on_shutdown("-10s").is_err());
    }

    #[test]
    fn parse_pool_addresses() {
        assert_eq!(
            parse_pool_address_kind("unix:/tmp/temper.sock").unwrap(),
            PoolAddress::Unix(PathBuf::from("/tmp/temper.sock"))
        );
        assert_eq!(
            parse_pool_address_kind("127.0.0.1:9000").unwrap(),
            PoolAddress::TcpPlaintext("127.0.0.1:9000".to_string())
        );
        assert_eq!(
            parse_pool_address_kind("tls:pool.internal:9443").unwrap(),
            PoolAddress::TcpTls("pool.internal:9443".to_string())
        );
        assert_eq!(
            parse_pool_address_kind("tls:[::1]:9443").unwrap(),
            PoolAddress::TcpTls("[::1]:9443".to_string())
        );
        assert_eq!(
            parse_pool_address("unix:/var/run/temper.sock").unwrap(),
            "unix:/var/run/temper.sock"
        );
        for bad in [
            "",
            "unix:",
            "unix:/tmp/bad\npath",
            "localhost",
            "localhost:0",
            "localhost:99999",
            ":8080",
            "tls:",
            "-badhost:8080",
            "[::1]",
        ] {
            assert!(parse_pool_address(bad).is_err(), "{bad}");
        }
    }
}
