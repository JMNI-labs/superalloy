//! Hub HTTP/2 core downloader configuration, shard download planner, cross-commit Hugging Face
//! cache blob reuse with APFS `clonefile(2)` CoW adoption, and published core search (`v0.3.1`).
//!
//! Resolves repository/revision references into authenticated download plans targeting
//! `VerifiedBlobCache`. Actual remote transport is intentionally decoupled so offline
//! local-ingot serving and tests never require network connectivity.

use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::SuperalloyError;

/// Default result cap for [`ModelSearchQuery`] / Hub searches.
pub const DEFAULT_SEARCH_LIMIT: usize = 25;

/// Tracked Hugging Face repository config filename (increments repository `downloads`).
pub const HUB_CONFIG_FILENAME: &str = "config.json";

/// Streaming SHA-256 hash chunk size (4 MiB) for zero-RAM-blowup blob verification.
const SHA256_STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Configuration for the Hub HTTP/2 core downloader.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubConfig {
    pub base_url: String,
    pub max_parallel_streams: usize,
    pub auth_token: Option<String>,
}

impl Default for HubConfig {
    fn default() -> Self {
        Self {
            base_url: "https://huggingface.co".to_string(),
            max_parallel_streams: 8,
            auth_token: None,
        }
    }
}

/// Reference to a remote ingot repository and pinned revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubCoreRef {
    pub repo_id: String,
    pub revision: String,
    pub filename: String,
}

/// Planned download target into the local `.verified` blob cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadPlan {
    pub url: String,
    pub cache_model_key: String,
    pub cache_entry_id: String,
    pub staging_path: PathBuf,
}

/// Aggregated local-cache reuse vs. network download accounting for a shard set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubReuseProgress {
    pub reused_bytes: u64,
    pub cloned_files: usize,
    pub copied_files: usize,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

impl HubReuseProgress {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a shard adopted from a local cache via CoW clone or atomic copy.
    pub fn record_adopted(&mut self, bytes: u64, cow_cloned: bool) {
        self.reused_bytes = self.reused_bytes.saturating_add(bytes);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        if cow_cloned {
            self.cloned_files += 1;
        } else {
            self.copied_files += 1;
        }
    }

    /// Record a shard fetched over the network.
    pub fn record_downloaded(&mut self, bytes: u64) {
        self.downloaded_bytes = self.downloaded_bytes.saturating_add(bytes);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
    }

    /// Fraction of processed bytes served by local-cache reuse (0.0 when nothing processed).
    pub fn reused_fraction(&self) -> f64 {
        if self.total_bytes == 0 {
            0.0
        } else {
            self.reused_bytes as f64 / self.total_bytes as f64
        }
    }

    /// Human-readable summary; identical to [`Display`](fmt::Display).
    pub fn summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for HubReuseProgress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "reused {} ({} bytes) from local cache [{} CoW clone{}, {} copy{}; {:.1}% local]; \
             downloaded {} ({} bytes); total {} ({} bytes)",
            format_byte_count(self.reused_bytes),
            self.reused_bytes,
            self.cloned_files,
            plural_s(self.cloned_files),
            self.copied_files,
            plural_s(self.copied_files),
            self.reused_fraction() * 100.0,
            format_byte_count(self.downloaded_bytes),
            self.downloaded_bytes,
            format_byte_count(self.total_bytes),
            self.total_bytes,
        )
    }
}

fn plural_s(count: usize) -> &'static str {
    if count == 1 { "" } else { "s" }
}

/// Format a byte count using binary units (`B`, `KiB`, `MiB`, `GiB`, `TiB`) with two decimals.
pub fn format_byte_count(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut value = bytes as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.2} {}", UNITS[unit])
}

/// Report produced by [`adopt_cached_blob`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdoptedBlobReport {
    pub bytes: u64,
    pub cow_cloned: bool,
}

static ADOPT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Normalize a strict 64-character hexadecimal SHA-256 digest to lowercase.
pub(crate) fn normalize_sha256_hex(sha256_hex: &str) -> Option<String> {
    if sha256_hex.len() != 64 || !sha256_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(sha256_hex.to_ascii_lowercase())
}

fn valid_hf_repo_component(part: &str) -> bool {
    !part.is_empty()
        && part != "."
        && part != ".."
        && part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Compute the standard Hugging Face cache directory name (`models--<org>--<repo>`),
/// rejecting path traversal and invalid repo IDs.
fn hf_cache_repo_dir_name(repo_id: &str) -> Option<String> {
    let (namespace, name) = repo_id.split_once('/')?;
    if name.contains('/') {
        return None;
    }
    if !valid_hf_repo_component(namespace) || !valid_hf_repo_component(name) {
        return None;
    }
    Some(format!("models--{namespace}--{name}"))
}

/// Locate an existing Hugging Face cache blob for `repo_id` content-addressed by `sha256_hex`.
///
/// Checks both `<hf_cache_root>/hub/models--<org>--<repo>/blobs/<sha256_hex>` and
/// `<hf_cache_root>/models--<org>--<repo>/blobs/<sha256_hex>` (covering callers that pass the
/// cache root or its `hub/` directory directly). The candidate must resolve to a regular file
/// inside `hf_cache_root`; symlinks escaping the cache root are rejected. Returns the
/// canonicalized regular-file path so downstream adoption sees a real file even when the cache
/// entry is an internal symlink.
pub fn find_hf_cache_blob(
    hf_cache_root: &Path,
    repo_id: &str,
    sha256_hex: &str,
) -> Option<PathBuf> {
    let repo_dir = hf_cache_repo_dir_name(repo_id)?;
    let sha = normalize_sha256_hex(sha256_hex)?;
    let canonical_root = fs::canonicalize(hf_cache_root).ok()?;
    if !canonical_root.is_dir() {
        return None;
    }
    let candidates = [
        hf_cache_root.join("hub").join(&repo_dir).join("blobs").join(&sha),
        hf_cache_root.join(&repo_dir).join("blobs").join(&sha),
    ];
    for candidate in candidates {
        let Ok(meta) = fs::symlink_metadata(&candidate) else {
            continue;
        };
        if !meta.file_type().is_file() && !meta.file_type().is_symlink() {
            continue;
        }
        let Ok(canonical) = fs::canonicalize(&candidate) else {
            continue;
        };
        if !canonical.starts_with(&canonical_root) {
            continue;
        }
        let Ok(target_meta) = fs::metadata(&canonical) else {
            continue;
        };
        if !target_meta.is_file() {
            continue;
        }
        return Some(canonical);
    }
    None
}

/// Adopt a cached Hugging Face blob into `dest_path` using APFS CoW `clonefile(2)` with an
/// atomic-copy fallback, then stream-verify its SHA-256 in 4 MiB chunks before atomically
/// renaming into place.
///
/// On digest mismatch or any failure the staged temporary file is removed and `dest_path` is
/// never created or overwritten.
pub fn adopt_cached_blob(
    blob_path: &Path,
    dest_path: &Path,
    expected_sha256_hex: &str,
) -> Result<AdoptedBlobReport, SuperalloyError> {
    let expected = normalize_sha256_hex(expected_sha256_hex).ok_or_else(|| {
        SuperalloyError::Hub(format!(
            "expected SHA-256 `{expected_sha256_hex}` must be exactly 64 hexadecimal characters"
        ))
    })?;

    let meta = fs::symlink_metadata(blob_path).map_err(|e| {
        SuperalloyError::Hub(format!(
            "cached blob {} is not accessible: {e}",
            blob_path.display()
        ))
    })?;
    if !meta.file_type().is_file() {
        return Err(SuperalloyError::Hub(format!(
            "cached blob {} is not a regular file",
            blob_path.display()
        )));
    }

    let dest_name = dest_path.file_name().ok_or_else(|| {
        SuperalloyError::Hub(format!(
            "destination path {} has no file name",
            dest_path.display()
        ))
    })?;
    let parent = dest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let staged_tmp = parent.join(format!(
        ".{}.adopt.{}.{}.tmp",
        dest_name.to_string_lossy(),
        std::process::id(),
        ADOPT_SEQ.fetch_add(1, Ordering::Relaxed),
    ));

    let cow_cloned = match superalloy_flux::adopt_file_cow_or_copy(blob_path, &staged_tmp) {
        Ok(cloned) => cloned,
        Err(e) => {
            let _ = fs::remove_file(&staged_tmp);
            return Err(SuperalloyError::Hub(format!(
                "failed to adopt cached blob {} into {}: {e}",
                blob_path.display(),
                staged_tmp.display()
            )));
        }
    };

    let verified_bytes = match stream_verify_sha256(&staged_tmp, &expected) {
        Ok(bytes) => bytes,
        Err(e) => {
            let _ = fs::remove_file(&staged_tmp);
            return Err(e);
        }
    };

    if let Err(e) = fs::rename(&staged_tmp, dest_path) {
        let _ = fs::remove_file(&staged_tmp);
        return Err(SuperalloyError::Hub(format!(
            "failed to publish adopted blob to {}: {e}",
            dest_path.display()
        )));
    }

    Ok(AdoptedBlobReport {
        bytes: verified_bytes,
        cow_cloned,
    })
}

fn stream_verify_sha256(path: &Path, expected_hex: &str) -> Result<u64, SuperalloyError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; SHA256_STREAM_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    let actual = hex::encode(hasher.finalize());
    if actual != expected_hex {
        return Err(SuperalloyError::Hub(format!(
            "adopted blob {} failed SHA-256 verification: expected {expected_hex}, got {actual}",
            path.display()
        )));
    }
    Ok(total)
}

/// A discovered published core repository in the Hub search results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublishedCoreEntry {
    pub repo_id: String,
    pub tags: Vec<String>,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: Option<String>,
    pub supported_platforms: Vec<String>,
    pub available_tp_sizes: Vec<u32>,
}

/// Search query for published `superalloy`-tagged cores.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSearchQuery {
    pub query: Option<String>,
    pub platform: Option<String>,
    pub limit: usize,
}

impl Default for ModelSearchQuery {
    fn default() -> Self {
        Self {
            query: None,
            platform: None,
            limit: DEFAULT_SEARCH_LIMIT,
        }
    }
}

/// Parallel HTTP/2 Hub core downloader client.
#[derive(Debug, Clone)]
pub struct HubClient {
    config: HubConfig,
}

impl HubClient {
    pub fn new(config: HubConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &HubConfig {
        &self.config
    }

    /// Resolve a [`HubCoreRef`] into its canonical HTTPS download URL and cache coordinates.
    pub fn plan_download(
        &self,
        core_ref: &HubCoreRef,
        staging_root: impl Into<PathBuf>,
    ) -> Result<DownloadPlan, SuperalloyError> {
        if core_ref.repo_id.is_empty() || !core_ref.repo_id.contains('/') {
            return Err(SuperalloyError::Hub(format!(
                "repo_id `{}` must have `namespace/name` format",
                core_ref.repo_id
            )));
        }
        if core_ref.revision.is_empty() {
            return Err(SuperalloyError::Hub(
                "revision must be non-empty".to_string(),
            ));
        }
        let filename = if core_ref.filename.is_empty() {
            "model.safetensors"
        } else {
            core_ref.filename.as_str()
        };
        let base = self.config.base_url.trim_end_matches('/');
        let url = format!(
            "{base}/{}/resolve/{}/{filename}",
            core_ref.repo_id, core_ref.revision
        );
        let cache_model_key = core_ref.repo_id.replace('/', "--");
        let cache_entry_id = core_ref.revision.clone();
        let staging_path = staging_root
            .into()
            .join(format!("{cache_model_key}_{cache_entry_id}_{filename}"));
        Ok(DownloadPlan {
            url,
            cache_model_key,
            cache_entry_id,
            staging_path,
        })
    }

    /// Resolve a [`HubCoreRef`] into its canonical HTTPS `config.json` download URL and cache
    /// coordinates.
    pub fn plan_config_download(
        &self,
        core_ref: &HubCoreRef,
        staging_root: impl Into<PathBuf>,
    ) -> Result<DownloadPlan, SuperalloyError> {
        if hf_cache_repo_dir_name(&core_ref.repo_id).is_none() {
            return Err(SuperalloyError::Hub(format!(
                "repo_id `{}` must have valid `namespace/name` format",
                core_ref.repo_id
            )));
        }
        if core_ref.revision.is_empty()
            || core_ref
                .revision
                .chars()
                .any(|c| c.is_whitespace() || c.is_control())
            || core_ref.revision.contains('/')
        {
            return Err(SuperalloyError::Hub(format!(
                "revision `{}` must be a non-empty single path segment",
                core_ref.revision
            )));
        }
        let base = validate_https_base_url(&self.config.base_url)?;
        let url = format!(
            "{base}/{}/resolve/{}/{}",
            core_ref.repo_id, core_ref.revision, HUB_CONFIG_FILENAME
        );
        let cache_model_key = core_ref.repo_id.replace('/', "--");
        let cache_entry_id = core_ref.revision.clone();
        let staging_path = staging_root.into().join(format!(
            "{cache_model_key}_{cache_entry_id}_config.json"
        ));
        Ok(DownloadPlan {
            url,
            cache_model_key,
            cache_entry_id,
            staging_path,
        })
    }

    /// Fetch the tracked `config.json` for a repository, returning `Ok(None)` on HTTP 404.
    pub fn fetch_config_json(
        &self,
        core_ref: &HubCoreRef,
    ) -> Result<Option<Vec<u8>>, SuperalloyError> {
        validate_https_base_url(&self.config.base_url)?;
        let plan = self.plan_config_download(core_ref, PathBuf::new())?;
        validate_https_request_url(&plan.url)?;
        let auth_config = self
            .config
            .auth_token
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(curl_auth_config)
            .transpose()?;

        let mut cmd = Command::new("/usr/bin/curl");
        cmd.args([
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-sS",
            "-L",
            "--max-time",
            "15",
            "-w",
            "\n%{http_code}",
        ]);
        if auth_config.is_some() {
            cmd.arg("--config").arg("-");
        }
        cmd.arg("--url").arg(&plan.url);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            SuperalloyError::Hub(format!("failed to invoke /usr/bin/curl for Hub config: {e}"))
        })?;
        if let Some(config) = auth_config {
            let mut stdin = child.stdin.take().ok_or_else(|| {
                SuperalloyError::Hub("failed to open curl stdin for Hub auth config".to_string())
            })?;
            stdin.write_all(config.as_bytes()).map_err(|e| {
                SuperalloyError::Hub(format!("failed to write Hub auth config to curl: {e}"))
            })?;
            drop(stdin);
        }
        let output = child.wait_with_output().map_err(|e| {
            SuperalloyError::Hub(format!("failed to invoke /usr/bin/curl for Hub config: {e}"))
        })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(SuperalloyError::Hub(format!(
                "Hub config request failed (curl status {}): {}",
                output.status,
                stderr.trim()
            )));
        }
        let (status, body) = parse_curl_status_response(&output.stdout)?;
        match status {
            200 => Ok(Some(body)),
            404 => Ok(None),
            other => Err(SuperalloyError::Hub(format!(
                "Hub config request for {} failed with HTTP status {other}",
                core_ref.repo_id
            ))),
        }
    }

    /// Build the Hugging Face `/api/models` search URL for `superalloy`-tagged core repos.
    pub fn build_search_url(&self, query: &ModelSearchQuery) -> Result<String, SuperalloyError> {
        let base = validate_https_base_url(&self.config.base_url)?;
        let limit = effective_search_limit(query);
        // Platform filtering happens client-side after the Hub response arrives; over-fetch so
        // filtering cannot silently truncate results below the caller's requested limit.
        let fetch_limit = if platform_filter_active(query.platform.as_deref()) {
            limit.saturating_mul(4).max(limit).min(1_000)
        } else {
            limit
        };
        let mut url = format!(
            "{base}/api/models?filter=superalloy&sort=downloads&direction=-1&limit={fetch_limit}"
        );
        if let Some(search) = query
            .query
            .as_deref()
            .map(str::trim)
            .filter(|q| !q.is_empty())
        {
            url.push_str("&search=");
            url.push_str(&percent_encode_query_value(search));
        }
        Ok(url)
    }

    /// Search the Hub for published `superalloy`-tagged cores using `/usr/bin/curl`.
    pub fn search_published_cores(
        &self,
        query: &ModelSearchQuery,
    ) -> Result<Vec<PublishedCoreEntry>, SuperalloyError> {
        let url = self.build_search_url(query)?;
        let body = match self.config.auth_token.as_deref() {
            Some(token) => curl_fetch_json(&url, Some(token))?,
            None => fetch_search_results(&url)?,
        };
        parse_hub_search_response(&body, query)
    }
}

/// Fetch a Hub JSON search response body with `/usr/bin/curl` over strict HTTPS.
fn fetch_search_results(url: &str) -> Result<String, SuperalloyError> {
    curl_fetch_json(url, None)
}

fn effective_search_limit(query: &ModelSearchQuery) -> usize {
    if query.limit == 0 {
        DEFAULT_SEARCH_LIMIT
    } else {
        query.limit
    }
}

fn platform_filter_active(platform: Option<&str>) -> bool {
    platform
        .map(str::trim)
        .filter(|p| !p.is_empty() && !p.eq_ignore_ascii_case("all"))
        .is_some()
}

fn validate_https_base_url(base_url: &str) -> Result<&str, SuperalloyError> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let Some(rest) = trimmed.strip_prefix("https://") else {
        return Err(SuperalloyError::Hub(format!(
            "Hub base_url `{base_url}` must use https://"
        )));
    };
    let host = rest.split('/').next().unwrap_or_default();
    if host.is_empty()
        || rest
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '?' | '#' | '@'))
    {
        return Err(SuperalloyError::Hub(format!(
            "Hub base_url `{base_url}` is not a valid HTTPS URL"
        )));
    }
    Ok(trimmed)
}

fn validate_https_request_url(url: &str) -> Result<(), SuperalloyError> {
    let Some(rest) = url.strip_prefix("https://") else {
        return Err(SuperalloyError::Hub(format!(
            "Hub request URL `{url}` must use https://"
        )));
    };
    let host = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if host.is_empty()
        || host.contains('@')
        || url
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(SuperalloyError::Hub(format!(
            "Hub request URL `{url}` is not a valid HTTPS URL"
        )));
    }
    Ok(())
}

/// Split curl's `-w "\n%{http_code}"` output into `(status_code, body_bytes)`.
fn parse_curl_status_response(raw: &[u8]) -> Result<(u16, Vec<u8>), SuperalloyError> {
    let Some(pos) = raw.iter().rposition(|&b| b == b'\n') else {
        return Err(SuperalloyError::Hub(
            "Hub config response is missing the trailing HTTP status line".to_string(),
        ));
    };
    let body = raw[..pos].to_vec();
    let status_bytes = &raw[pos + 1..];
    if status_bytes.len() != 3 || !status_bytes.iter().all(|b| b.is_ascii_digit()) {
        return Err(SuperalloyError::Hub(format!(
            "Hub config response has a malformed HTTP status `{}`",
            String::from_utf8_lossy(status_bytes)
        )));
    }
    let status_str = std::str::from_utf8(status_bytes).map_err(|e| {
        SuperalloyError::Hub(format!("Hub config response status is not valid UTF-8: {e}"))
    })?;
    let status = status_str.parse::<u16>().map_err(|e| {
        SuperalloyError::Hub(format!("Hub config response status is not numeric: {e}"))
    })?;
    Ok((status, body))
}

/// Build a curl `--config` line carrying the Authorization header so the bearer token is passed
/// via stdin instead of process argv (where it would be visible in `ps`).
fn curl_auth_config(token: &str) -> Result<String, SuperalloyError> {
    let token = token.trim();
    if token.is_empty() {
        return Err(SuperalloyError::Hub(
            "Hub auth token must not be empty".to_string(),
        ));
    }
    if token
        .chars()
        .any(|c| c.is_control() || matches!(c, '"' | '\\'))
    {
        return Err(SuperalloyError::Hub(
            "Hub auth token contains invalid control characters, quotes, or backslashes"
                .to_string(),
        ));
    }
    Ok(format!("header = \"Authorization: Bearer {token}\"\n"))
}

fn curl_fetch_json(url: &str, auth_token: Option<&str>) -> Result<String, SuperalloyError> {
    validate_https_request_url(url)?;
    let auth_config = auth_token
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(curl_auth_config)
        .transpose()?;

    let mut cmd = Command::new("/usr/bin/curl");
    cmd.args([
        "--fail",
        "--silent",
        "--show-error",
        "--max-time",
        "15",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
    ]);
    if auth_config.is_some() {
        cmd.arg("--config").arg("-");
    }
    cmd.arg("--header")
        .arg("Accept: application/json")
        .arg("--url")
        .arg(url);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        SuperalloyError::Hub(format!("failed to invoke /usr/bin/curl for Hub search: {e}"))
    })?;
    if let Some(config) = auth_config {
        let mut stdin = child.stdin.take().ok_or_else(|| {
            SuperalloyError::Hub("failed to open curl stdin for Hub auth config".to_string())
        })?;
        stdin.write_all(config.as_bytes()).map_err(|e| {
            SuperalloyError::Hub(format!("failed to write Hub auth config to curl: {e}"))
        })?;
        drop(stdin);
    }
    let output = child.wait_with_output().map_err(|e| {
        SuperalloyError::Hub(format!("failed to invoke /usr/bin/curl for Hub search: {e}"))
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(SuperalloyError::Hub(format!(
            "Hub search request failed (curl status {}): {}",
            output.status,
            stderr.trim()
        )));
    }
    String::from_utf8(output.stdout).map_err(|e| {
        SuperalloyError::Hub(format!("Hub search response is not valid UTF-8: {e}"))
    })
}

fn percent_encode_query_value(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push('%');
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0F) as usize] as char);
        }
    }
    out
}

fn normalize_platform_token(value: &str) -> String {
    value
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

const KNOWN_PLATFORM_TOKENS: [&str; 4] = ["applesilicon", "metal4", "macos", "metal"];

fn extract_core_capability_tags(tags: &[String]) -> (Vec<String>, Vec<u32>) {
    let mut platforms: Vec<String> = Vec::new();
    let mut tp_sizes: Vec<u32> = Vec::new();

    for raw in tags {
        let tag = raw.trim();
        if tag.is_empty() {
            continue;
        }
        let lower = tag.to_ascii_lowercase();

        let mut platform: Option<String> = None;
        for prefix in ["platform:", "platform/", "platform=", "platform-"] {
            if let Some(rest) = lower.strip_prefix(prefix) {
                let original_rest = tag.get(prefix.len()..).unwrap_or(rest).trim();
                if !original_rest.is_empty() {
                    platform = Some(original_rest.to_string());
                }
                break;
            }
        }
        if platform.is_none()
            && KNOWN_PLATFORM_TOKENS.contains(&normalize_platform_token(&lower).as_str())
        {
            platform = Some(tag.to_string());
        }
        if let Some(platform) = platform {
            platforms.push(platform);
        }

        if let Some(tp) = parse_tp_tag(&lower) {
            tp_sizes.push(tp);
        }
    }

    platforms.sort();
    platforms.dedup();
    tp_sizes.sort_unstable();
    tp_sizes.dedup();
    (platforms, tp_sizes)
}

fn parse_tp_tag(tag_lower: &str) -> Option<u32> {
    const PREFIXES: [&str; 8] = [
        "tensor_parallel:",
        "tensor-parallel:",
        "tensorparallel:",
        "tp:",
        "tp-",
        "tp_",
        "tp=",
        "tp/",
    ];
    for prefix in PREFIXES {
        if let Some(rest) = tag_lower.strip_prefix(prefix) {
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                return rest.parse::<u32>().ok().filter(|&n| n > 0);
            }
        }
    }
    if let Some(rest) = tag_lower.strip_prefix("tp") {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            return rest.parse::<u32>().ok().filter(|&n| n > 0);
        }
    }
    None
}

fn json_u64(value: Option<&serde_json::Value>) -> u64 {
    match value {
        Some(serde_json::Value::Number(n)) => n.as_u64().unwrap_or(0),
        Some(serde_json::Value::String(s)) => s.trim().parse::<u64>().unwrap_or(0),
        _ => 0,
    }
}

/// Parse a Hugging Face `/api/models` JSON response into filtered, deterministically sorted
/// [`PublishedCoreEntry`] values.
pub fn parse_hub_search_response(
    json_body: &str,
    filter: &ModelSearchQuery,
) -> Result<Vec<PublishedCoreEntry>, SuperalloyError> {
    let value: serde_json::Value = serde_json::from_str(json_body).map_err(|e| {
        SuperalloyError::Hub(format!("failed to parse Hub search JSON response: {e}"))
    })?;
    let items: &[serde_json::Value] = match &value {
        serde_json::Value::Array(items) => items.as_slice(),
        serde_json::Value::Object(map) => map
            .get("models")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                SuperalloyError::Hub(
                    "Hub search JSON object must contain a `models` array".to_string(),
                )
            })?
            .as_slice(),
        _ => {
            return Err(SuperalloyError::Hub(
                "Hub search JSON response must be an array of model objects".to_string(),
            ));
        }
    };

    let query_norm = filter
        .query
        .as_deref()
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(str::to_ascii_lowercase);
    let platform_filter = filter
        .platform
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty() && !p.eq_ignore_ascii_case("all"))
        .map(normalize_platform_token)
        .filter(|p| !p.is_empty());
    let limit = effective_search_limit(filter);

    let mut entries = Vec::new();
    let mut seen_repo_ids = std::collections::HashSet::new();
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let repo_id = obj
            .get("id")
            .and_then(serde_json::Value::as_str)
            .or_else(|| obj.get("modelId").and_then(serde_json::Value::as_str))
            .map(str::trim)
            .filter(|id| !id.is_empty());
        let Some(repo_id) = repo_id else {
            continue;
        };
        if let Some(query) = &query_norm {
            if !repo_id.to_ascii_lowercase().contains(query) {
                continue;
            }
        }

        let tags: Vec<String> = obj
            .get("tags")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                let mut seen = std::collections::HashSet::new();
                arr.iter()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .filter(|t| seen.insert(t.to_string()))
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();

        let (supported_platforms, available_tp_sizes) = extract_core_capability_tags(&tags);
        if let Some(requested_platform) = &platform_filter {
            let matches = supported_platforms
                .iter()
                .any(|p| normalize_platform_token(p) == *requested_platform);
            if !matches {
                continue;
            }
        }

        if !seen_repo_ids.insert(repo_id.to_string()) {
            continue;
        }

        let downloads = json_u64(obj.get("downloads"));
        let likes = json_u64(obj.get("likes"));
        let last_modified = obj
            .get("lastModified")
            .or_else(|| obj.get("last_modified"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);

        entries.push(PublishedCoreEntry {
            repo_id: repo_id.to_string(),
            tags,
            downloads,
            likes,
            last_modified,
            supported_platforms,
            available_tp_sizes,
        });
    }

    entries.sort_by(|a, b| {
        b.downloads
            .cmp(&a.downloads)
            .then_with(|| b.likes.cmp(&a.likes))
            .then_with(|| a.repo_id.cmp(&b.repo_id))
    });
    entries.truncate(limit);
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_hub_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sha_hex(bytes: &[u8]) -> String {
        hex::encode(superalloy_ingot::sha256_bytes(bytes))
    }

    #[test]
    fn find_hf_cache_blob_resolves_both_layouts_and_rejects_traversal() {
        let root = temp_dir("hf_find");
        let _c = Cleanup(root.clone());
        let sha = sha_hex(b"cached blob contents");

        // 1. <root>/hub/models--org--repo/blobs/<sha>
        let hub_blob = root
            .join("hub")
            .join("models--my-org--my_model.v1")
            .join("blobs")
            .join(&sha);
        fs::create_dir_all(hub_blob.parent().unwrap()).unwrap();
        fs::write(&hub_blob, b"cached blob contents").unwrap();
        let canonical_hub_blob = fs::canonicalize(&hub_blob).unwrap();
        let found = find_hf_cache_blob(&root, "my-org/my_model.v1", &sha).expect("hub layout");
        assert_eq!(found, canonical_hub_blob);
        // Uppercase digest input normalizes to the same lowercase blob.
        let found_upper =
            find_hf_cache_blob(&root, "my-org/my_model.v1", &sha.to_uppercase()).expect("upper");
        assert_eq!(found_upper, canonical_hub_blob);
        // Passing the hub/ directory directly works via <root>/models--...
        let found_direct =
            find_hf_cache_blob(&root.join("hub"), "my-org/my_model.v1", &sha).expect("direct hub");
        assert_eq!(found_direct, canonical_hub_blob);

        // 2. <root>/models--org--repo/blobs/<sha>
        let root2 = temp_dir("hf_find_flat");
        let _c2 = Cleanup(root2.clone());
        let flat_blob = root2
            .join("models--org--repo")
            .join("blobs")
            .join(&sha);
        fs::create_dir_all(flat_blob.parent().unwrap()).unwrap();
        fs::write(&flat_blob, b"cached blob contents").unwrap();
        assert_eq!(
            find_hf_cache_blob(&root2, "org/repo", &sha).expect("flat layout"),
            fs::canonicalize(&flat_blob).unwrap()
        );

        // 3. Invalid repo IDs / traversal / malformed digests are rejected.
        for bad_repo in [
            "",
            "org",
            "/repo",
            "org/",
            "../repo",
            "org/..",
            "org/../repo",
            "org/repo/extra",
            "org\\repo",
            "org/re po",
            "org/.",
            "./repo",
        ] {
            assert!(
                find_hf_cache_blob(&root, bad_repo, &sha).is_none(),
                "repo `{bad_repo}` must be rejected"
            );
        }
        let short_sha = "a".repeat(63);
        let long_sha = "a".repeat(65);
        let non_hex_sha = format!("{}g", "a".repeat(63));
        for bad_sha in [
            "",
            "abc",
            short_sha.as_str(),
            long_sha.as_str(),
            non_hex_sha.as_str(),
            "../blobs/escape",
        ] {
            assert!(
                find_hf_cache_blob(&root, "my-org/my_model.v1", bad_sha).is_none(),
                "sha `{bad_sha}` must be rejected"
            );
        }

        // 4. Directory candidate is not a regular file.
        let dir_root = temp_dir("hf_find_dir");
        let _c3 = Cleanup(dir_root.clone());
        let bad_dir = dir_root
            .join("hub")
            .join("models--org--repo")
            .join("blobs")
            .join(&sha);
        fs::create_dir_all(&bad_dir).unwrap();
        assert!(find_hf_cache_blob(&dir_root, "org/repo", &sha).is_none());

        // 5. Symlink escaping the cache root is rejected; internal symlink resolves.
        let link_root = temp_dir("hf_find_link");
        let _c4 = Cleanup(link_root.clone());
        let outside = temp_dir("hf_find_outside");
        let _c5 = Cleanup(outside.clone());
        let outside_file = outside.join("secret.bin");
        fs::write(&outside_file, b"cached blob contents").unwrap();
        let link_path = link_root
            .join("hub")
            .join("models--org--repo")
            .join("blobs")
            .join(&sha);
        fs::create_dir_all(link_path.parent().unwrap()).unwrap();
        symlink(&outside_file, &link_path).unwrap();
        assert!(
            find_hf_cache_blob(&link_root, "org/repo", &sha).is_none(),
            "escaping symlink must be rejected"
        );

        let internal_target = link_root.join("hub").join("blobs").join("real.bin");
        fs::create_dir_all(internal_target.parent().unwrap()).unwrap();
        fs::write(&internal_target, b"cached blob contents").unwrap();
        let _ = fs::remove_file(&link_path);
        symlink(&internal_target, &link_path).unwrap();
        assert_eq!(
            find_hf_cache_blob(&link_root, "org/repo", &sha).expect("internal symlink"),
            fs::canonicalize(&internal_target).unwrap()
        );
    }

    #[test]
    fn find_hf_cache_blob_then_adopt_succeeds_for_internal_symlink() {
        let root = temp_dir("hf_find_adopt");
        let _c = Cleanup(root.clone());
        let dst = temp_dir("hf_find_adopt_dst");
        let _c2 = Cleanup(dst.clone());
        let data = b"symlinked hf cache blob payload".to_vec();
        let sha = sha_hex(&data);

        // Hugging Face snapshots typically symlink into hub/blobs/<sha>.
        let real_blob = root.join("hub").join("blobs").join(&sha);
        fs::create_dir_all(real_blob.parent().unwrap()).unwrap();
        fs::write(&real_blob, &data).unwrap();
        let snapshot_link = root
            .join("hub")
            .join("models--org--repo")
            .join("snapshots")
            .join("rev1")
            .join("model.safetensors");
        fs::create_dir_all(snapshot_link.parent().unwrap()).unwrap();
        symlink(&real_blob, &snapshot_link).unwrap();
        // The content-addressed cache entry itself is an internal symlink.
        let content_link = root
            .join("hub")
            .join("models--org--repo")
            .join("blobs")
            .join(&sha);
        fs::create_dir_all(content_link.parent().unwrap()).unwrap();
        symlink(&real_blob, &content_link).unwrap();

        let found = find_hf_cache_blob(&root, "org/repo", &sha).expect("internal symlink found");
        assert_eq!(found, fs::canonicalize(&real_blob).unwrap());
        assert!(fs::symlink_metadata(&found).unwrap().file_type().is_file());

        let dest = dst.join("adopted.safetensors");
        let report = adopt_cached_blob(&found, &dest, &sha).expect("adopt through internal link");
        assert_eq!(report.bytes, data.len() as u64);
        assert_eq!(fs::read(&dest).unwrap(), data);

        // Escaping symlinks are still rejected before adoption.
        let outside = temp_dir("hf_find_adopt_outside");
        let _c3 = Cleanup(outside.clone());
        let outside_blob = outside.join("escape.bin");
        fs::write(&outside_blob, &data).unwrap();
        let escape_link = root
            .join("hub")
            .join("models--org--escape")
            .join("blobs")
            .join(&sha);
        fs::create_dir_all(escape_link.parent().unwrap()).unwrap();
        symlink(&outside_blob, &escape_link).unwrap();
        assert!(find_hf_cache_blob(&root, "org/escape", &sha).is_none());
    }

    #[test]
    fn adopt_cached_blob_uses_cow_verifies_streaming_and_isolates_mutation() {
        let root = temp_dir("adopt");
        let _c = Cleanup(root.clone());
        let src_dir = root.join("src");
        let dst_dir = root.join("dst");
        fs::create_dir_all(&src_dir).unwrap();
        fs::create_dir_all(&dst_dir).unwrap();

        // Cross a 4 MiB streaming chunk boundary to exercise multi-read hashing.
        let data: Vec<u8> = (0..(SHA256_STREAM_CHUNK_BYTES + 257))
            .map(|i| ((i * 197 + 31) & 0xFF) as u8)
            .collect();
        let sha = sha_hex(&data);
        let blob = src_dir.join(&sha);
        fs::write(&blob, &data).unwrap();
        let dest = dst_dir.join(format!("{sha}.safetensors"));

        let report = adopt_cached_blob(&blob, &dest, &sha).expect("adopt cached blob");
        assert_eq!(report.bytes, data.len() as u64);
        assert_eq!(
            report.cow_cloned,
            cfg!(target_os = "macos"),
            "APFS clonefile should produce a CoW clone on macOS"
        );

        // No leftover staging temp files remain.
        let leftovers: Vec<_> = fs::read_dir(&dst_dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path() != dest)
            .collect();
        assert!(leftovers.is_empty(), "unexpected leftover temp files: {leftovers:?}");
        assert_eq!(fs::read(&dest).unwrap(), data);

        // Mutating the adopted dest must not mutate the source blob.
        {
            use std::io::Write;
            let mut f = fs::OpenOptions::new().write(true).open(&dest).unwrap();
            f.write_all(&[0xA5u8; 32]).unwrap();
            f.sync_all().unwrap();
        }
        assert_eq!(fs::read(&blob).unwrap(), data, "source blob must be unchanged");
        let dest_after = fs::read(&dest).unwrap();
        assert_eq!(&dest_after[..32], &[0xA5u8; 32]);
        assert_eq!(&dest_after[32..], &data[32..]);
    }

    #[test]
    fn adopt_cached_blob_rejects_tampered_and_malformed_digests_without_leftovers() {
        let root = temp_dir("adopt_bad");
        let _c = Cleanup(root.clone());
        let src_dir = root.join("src");
        let dst_dir = root.join("dst");
        fs::create_dir_all(&src_dir).unwrap();
        fs::create_dir_all(&dst_dir).unwrap();

        let data = b"original cached shard bytes".to_vec();
        let blob = src_dir.join("blob.bin");
        fs::write(&blob, &data).unwrap();
        let dest = dst_dir.join("shard.safetensors");

        // Wrong digest -> error, no dest, no temp files.
        let wrong_sha = sha_hex(b"different bytes");
        let err = adopt_cached_blob(&blob, &dest, &wrong_sha).expect_err("mismatch must fail");
        assert!(err.to_string().contains("SHA-256"), "unexpected error: {err}");
        assert!(!dest.exists(), "dest must not be created on digest mismatch");
        let leftovers: Vec<_> = fs::read_dir(&dst_dir)
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");

        // Malformed expected digest -> error without creating any staging file.
        let non_hex = "z".repeat(64);
        let short = "a".repeat(63);
        for bad in ["", "short", non_hex.as_str(), short.as_str()] {
            let err = adopt_cached_blob(&blob, &dest, bad).expect_err("malformed digest must fail");
            assert!(err.to_string().contains("64 hexadecimal"), "bad={bad}: {err}");
        }
        assert!(!dest.exists());
        assert_eq!(fs::read_dir(&dst_dir).unwrap().count(), 0);

        // Non-regular source (symlink) is rejected.
        let link = src_dir.join("link.bin");
        symlink(&blob, &link).unwrap();
        let err = adopt_cached_blob(&link, &dest, &sha_hex(&data)).expect_err("symlink rejected");
        assert!(err.to_string().contains("regular file"), "unexpected error: {err}");
        assert!(!dest.exists());

        // Existing destination is preserved when verification fails.
        fs::write(&dest, b"previous good shard").unwrap();
        assert!(adopt_cached_blob(&blob, &dest, &wrong_sha).is_err());
        assert_eq!(fs::read(&dest).unwrap(), b"previous good shard");
    }

    #[test]
    fn reuse_progress_display_reports_zero_network_reuse() {
        let mut progress = HubReuseProgress::new();
        progress.record_adopted(64 * 1024 * 1024, true);
        progress.record_adopted(1024 * 1024, false);
        progress.record_downloaded(0);

        assert_eq!(progress.reused_bytes, 65 * 1024 * 1024);
        assert_eq!(progress.downloaded_bytes, 0);
        assert_eq!(progress.total_bytes, 65 * 1024 * 1024);
        assert_eq!(progress.cloned_files, 1);
        assert_eq!(progress.copied_files, 1);
        assert_eq!(progress.reused_fraction(), 1.0);

        let text = progress.summary();
        assert_eq!(text, progress.to_string());
        assert!(text.contains("reused 65.00 MiB"), "text={text}");
        assert!(text.contains("from local cache"), "text={text}");
        assert!(text.contains("downloaded 0 B"), "text={text}");
        assert!(text.contains("1 CoW clone,"), "text={text}");
        assert!(text.contains("1 copy;"), "text={text}");
        assert!(text.contains("68157440 bytes"), "text={text}");
    }

    fn sample_search_json() -> String {
        serde_json::json!([
            {
                "id": "Org/SuperAlloy-Core-A",
                "tags": ["superalloy", "apple_silicon", "tp:2", "tp-4", "tp:2"],
                "downloads": 500,
                "likes": 10,
                "lastModified": "2026-01-15T10:00:00.000Z"
            },
            {
                "id": "other/core-b",
                "tags": ["superalloy", "metal4", "tp4", "tensor_parallel:8"],
                "downloads": 900,
                "likes": 3,
                "lastModified": "2026-02-01T12:30:00.000Z"
            },
            {
                "id": "org/core-c",
                "tags": ["superalloy"],
                "downloads": 100,
                "likes": 99,
                "lastModified": null
            },
            {
                "modelId": "org/apple-hyphen",
                "tags": ["superalloy", "apple-silicon", "platform:metal4", "tp_2"],
                "downloads": 500,
                "likes": 20
            },
            {
                "id": "org/bad-entry"
            }
        ])
        .to_string()
    }

    #[test]
    fn build_search_url_validates_https_and_encodes_query() {
        let client = HubClient::new(HubConfig::default());
        let url = client
            .build_search_url(&ModelSearchQuery::default())
            .expect("default search url");
        assert_eq!(
            url,
            "https://huggingface.co/api/models?filter=superalloy&sort=downloads&direction=-1&limit=25"
        );

        let query = ModelSearchQuery {
            query: Some("Super Alloy/Core".to_string()),
            platform: Some("apple_silicon".to_string()),
            limit: 10,
        };
        let url = client.build_search_url(&query).expect("custom search url");
        assert!(url.starts_with("https://huggingface.co/api/models?"), "{url}");
        assert!(url.contains("filter=superalloy"), "{url}");
        assert!(
            url.contains("limit=40"),
            "platform filter must over-fetch 4x: {url}"
        );
        assert!(url.contains("search=Super%20Alloy%2FCore"), "{url}");
        assert!(!url.contains(' '), "URL must not contain raw spaces: {url}");

        // Platform-filtered searches over-fetch 4x (capped at 1000) before client-side filtering;
        // absent, empty, or "all" platform does not over-fetch.
        let overfetched = client
            .build_search_url(&ModelSearchQuery {
                query: None,
                platform: Some("metal4".to_string()),
                limit: 40,
            })
            .expect("overfetched platform url");
        assert!(overfetched.contains("limit=160"), "{overfetched}");
        let limit_100 = client
            .build_search_url(&ModelSearchQuery {
                query: None,
                platform: Some("metal4".to_string()),
                limit: 100,
            })
            .expect("limit 100 platform url");
        assert!(
            limit_100.contains("limit=400"),
            "limit=100 must over-fetch 4x: {limit_100}"
        );
        let capped = client
            .build_search_url(&ModelSearchQuery {
                query: None,
                platform: Some("metal4".to_string()),
                limit: 400,
            })
            .expect("capped platform url");
        assert!(capped.contains("limit=1000"), "{capped}");
        for platform in [None, Some("".to_string()), Some("all".to_string())] {
            let unfiltered = client
                .build_search_url(&ModelSearchQuery {
                    query: None,
                    platform,
                    limit: 10,
                })
                .expect("unfiltered url");
            assert!(unfiltered.contains("limit=10"), "{unfiltered}");
        }

        // Trimming trailing slash and configurable HTTPS base_url.
        let mirror = HubClient::new(HubConfig {
            base_url: "https://hub.example.invalid/prefix/".to_string(),
            ..HubConfig::default()
        });
        let url = mirror
            .build_search_url(&ModelSearchQuery {
                query: None,
                platform: None,
                limit: 0,
            })
            .expect("mirror url");
        assert!(
            url.starts_with("https://hub.example.invalid/prefix/api/models?"),
            "{url}"
        );
        assert!(url.contains("limit=25"), "{url}");

        // Non-HTTPS or malformed base URLs fail closed.
        for bad_base in [
            "http://huggingface.co",
            "ftp://huggingface.co",
            "https://",
            "https://?x=1",
            "https://bad host",
            "huggingface.co",
            "",
        ] {
            let bad = HubClient::new(HubConfig {
                base_url: bad_base.to_string(),
                ..HubConfig::default()
            });
            assert!(
                bad.build_search_url(&ModelSearchQuery::default()).is_err(),
                "base_url `{bad_base}` must be rejected"
            );
        }

        // Direct transport helper also refuses non-HTTPS URLs before spawning curl.
        assert!(fetch_search_results("http://example.invalid/api/models").is_err());
        assert!(fetch_search_results("file:///etc/passwd").is_err());
    }

    #[test]
    fn parse_hub_search_response_filters_sorts_and_extracts_capabilities() {
        let body = sample_search_json();

        // Default ordering: downloads desc, then likes desc, then repo_id asc.
        let entries = parse_hub_search_response(&body, &ModelSearchQuery::default())
            .expect("parse search response");
        let ids: Vec<&str> = entries.iter().map(|e| e.repo_id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "other/core-b",
                "org/apple-hyphen",
                "Org/SuperAlloy-Core-A",
                "org/core-c",
                "org/bad-entry",
            ]
        );

        let core_b = &entries[0];
        assert_eq!(core_b.downloads, 900);
        assert_eq!(core_b.likes, 3);
        assert_eq!(
            core_b.last_modified.as_deref(),
            Some("2026-02-01T12:30:00.000Z")
        );
        assert_eq!(core_b.supported_platforms, vec!["metal4"]);
        assert_eq!(core_b.available_tp_sizes, vec![4, 8]);

        let core_a = entries
            .iter()
            .find(|e| e.repo_id == "Org/SuperAlloy-Core-A")
            .unwrap();
        assert_eq!(core_a.supported_platforms, vec!["apple_silicon"]);
        assert_eq!(core_a.available_tp_sizes, vec![2, 4]);
        assert_eq!(core_a.tags.len(), 4, "duplicate tags must be deduplicated");

        let hyphen = entries
            .iter()
            .find(|e| e.repo_id == "org/apple-hyphen")
            .unwrap();
        assert_eq!(hyphen.supported_platforms, vec!["apple-silicon", "metal4"]);
        assert_eq!(hyphen.available_tp_sizes, vec![2]);
        assert!(hyphen.last_modified.is_none());

        let bare = entries
            .iter()
            .find(|e| e.repo_id == "org/bad-entry")
            .unwrap();
        assert_eq!(bare.downloads, 0);
        assert!(bare.tags.is_empty());
        assert!(bare.supported_platforms.is_empty());
        assert!(bare.available_tp_sizes.is_empty());

        // Case-insensitive substring match on repo_id.
        let filtered = parse_hub_search_response(
            &body,
            &ModelSearchQuery {
                query: Some("CORE-A".to_string()),
                platform: None,
                limit: 25,
            },
        )
        .expect("query filter");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].repo_id, "Org/SuperAlloy-Core-A");

        // Platform filter normalizes hyphen/underscore and matches extracted tags.
        let apple = parse_hub_search_response(
            &body,
            &ModelSearchQuery {
                query: None,
                platform: Some("apple_silicon".to_string()),
                limit: 25,
            },
        )
        .expect("platform filter");
        let apple_ids: Vec<&str> = apple.iter().map(|e| e.repo_id.as_str()).collect();
        assert_eq!(apple_ids, vec!["org/apple-hyphen", "Org/SuperAlloy-Core-A"]);

        let metal = parse_hub_search_response(
            &body,
            &ModelSearchQuery {
                query: Some("CORE".to_string()),
                platform: Some("metal4".to_string()),
                limit: 25,
            },
        )
        .expect("combined filter");
        let metal_ids: Vec<&str> = metal.iter().map(|e| e.repo_id.as_str()).collect();
        assert_eq!(metal_ids, vec!["other/core-b"]);

        // Limit is applied after deterministic sorting.
        let limited = parse_hub_search_response(
            &body,
            &ModelSearchQuery {
                query: None,
                platform: None,
                limit: 2,
            },
        )
        .expect("limited");
        assert_eq!(limited.len(), 2);
        assert_eq!(limited[0].repo_id, "other/core-b");
        assert_eq!(limited[1].repo_id, "org/apple-hyphen");

        // Platform-filtered results also respect the caller's limit after filtering.
        let limited_platform = parse_hub_search_response(
            &body,
            &ModelSearchQuery {
                query: None,
                platform: Some("apple_silicon".to_string()),
                limit: 1,
            },
        )
        .expect("limited platform filter");
        assert_eq!(limited_platform.len(), 1);
        assert_eq!(limited_platform[0].repo_id, "org/apple-hyphen");

        // Object wrapper form is accepted.
        let wrapped = serde_json::json!({ "models": serde_json::from_str::<serde_json::Value>(&body).unwrap() }).to_string();
        let wrapped_entries =
            parse_hub_search_response(&wrapped, &ModelSearchQuery::default()).expect("wrapped");
        assert_eq!(wrapped_entries.len(), entries.len());
    }

    #[test]
    fn curl_auth_config_formats_header_and_rejects_injection() {
        assert_eq!(
            curl_auth_config("hf_test-token_123").expect("valid token"),
            "header = \"Authorization: Bearer hf_test-token_123\"\n"
        );
        for bad in [
            "",
            "   ",
            "token\nheader = \"X: y\"",
            "token\rheader = \"X: y\"",
            "tok\0en",
            "tok\"en",
            "tok\\en",
            "tok\ten",
        ] {
            assert!(
                curl_auth_config(bad).is_err(),
                "token `{bad:?}` must be rejected"
            );
        }
    }

    #[test]
    fn plan_config_download_builds_canonical_config_json_url() {
        let client = HubClient::new(HubConfig::default());
        let core_ref = HubCoreRef {
            repo_id: "org/model-core".to_string(),
            revision: "abc1234".to_string(),
            filename: "model.safetensors".to_string(),
        };
        let plan = client
            .plan_config_download(&core_ref, "/tmp/staging")
            .expect("plan config download");
        assert_eq!(
            plan.url,
            "https://huggingface.co/org/model-core/resolve/abc1234/config.json"
        );
        assert_eq!(plan.cache_model_key, "org--model-core");
        assert_eq!(plan.cache_entry_id, "abc1234");
        assert_eq!(
            plan.staging_path,
            PathBuf::from("/tmp/staging/org--model-core_abc1234_config.json")
        );
        assert!(plan.url.ends_with(HUB_CONFIG_FILENAME));

        // Invalid repo ids, revisions, and non-HTTPS base URLs fail closed.
        for bad_ref in [
            HubCoreRef {
                repo_id: "org".to_string(),
                revision: "abc1234".to_string(),
                filename: String::new(),
            },
            HubCoreRef {
                repo_id: "org/bad name".to_string(),
                revision: "abc1234".to_string(),
                filename: String::new(),
            },
            HubCoreRef {
                repo_id: "org/model\u{0007}".to_string(),
                revision: "abc1234".to_string(),
                filename: String::new(),
            },
            HubCoreRef {
                repo_id: "org/../escape".to_string(),
                revision: "abc1234".to_string(),
                filename: String::new(),
            },
            HubCoreRef {
                repo_id: "org/model-core".to_string(),
                revision: String::new(),
                filename: String::new(),
            },
            HubCoreRef {
                repo_id: "org/model-core".to_string(),
                revision: "bad rev".to_string(),
                filename: String::new(),
            },
            HubCoreRef {
                repo_id: "org/model-core".to_string(),
                revision: "a/b".to_string(),
                filename: String::new(),
            },
        ] {
            assert!(
                client.plan_config_download(&bad_ref, "/tmp/staging").is_err(),
                "invalid ref must be rejected: {bad_ref:?}"
            );
        }
        let insecure = HubClient::new(HubConfig {
            base_url: "http://huggingface.co".to_string(),
            ..HubConfig::default()
        });
        assert!(insecure
            .plan_config_download(&core_ref, "/tmp/staging")
            .is_err());
    }

    #[test]
    fn parse_curl_status_response_handles_200_404_and_errors() {
        let (status, body) =
            parse_curl_status_response(b"{\"ok\":true}\n200").expect("200 response");
        assert_eq!(status, 200);
        assert_eq!(body, b"{\"ok\":true}");

        let (status, body) = parse_curl_status_response(b"\n404").expect("empty 404 body");
        assert_eq!(status, 404);
        assert!(body.is_empty());

        let (status, body) = parse_curl_status_response(b"a\nb\n500").expect("multiline body");
        assert_eq!(status, 500);
        assert_eq!(body, b"a\nb");

        for bad in [
            &b""[..],
            &b"200"[..],
            &b"body\n"[..],
            &b"body\nabc"[..],
            &b"body\n20"[..],
            &b"body\n2000"[..],
            &b"body\n-01"[..],
            &b"body\n200\n"[..],
        ] {
            let err = parse_curl_status_response(bad).expect_err("malformed response must fail");
            assert!(
                err.to_string().contains("Hub config response"),
                "unexpected error for {bad:?}: {err}"
            );
        }
    }

    #[test]
    fn parse_hub_search_response_handles_malformed_json_cleanly() {
        for bad in [
            "",
            "{not json",
            "[{\"id\": ",
            "null",
            "42",
            "\"string\"",
            "{}",
            "{\"models\": 7}",
        ] {
            let err = parse_hub_search_response(bad, &ModelSearchQuery::default())
                .expect_err("malformed JSON must fail");
            let msg = err.to_string();
            assert!(
                msg.contains("Hub") || msg.contains("JSON"),
                "unexpected error for `{bad}`: {msg}"
            );
        }

        // Empty array is valid and returns no entries.
        assert!(
            parse_hub_search_response("[]", &ModelSearchQuery::default())
                .expect("empty array")
                .is_empty()
        );
        // Entries with non-object shapes are skipped instead of panicking.
        assert!(
            parse_hub_search_response("[null, 1, \"x\", {\"tags\": [\"superalloy\"]}]", &ModelSearchQuery::default())
                .expect("skip invalid entries")
                .is_empty()
        );
        // String-encoded numbers are tolerated.
        let coerced = parse_hub_search_response(
            "[{\"id\":\"org/r\",\"downloads\":\"123\",\"likes\":\"7\",\"tags\":[\"superalloy\"]}]",
            &ModelSearchQuery::default(),
        )
        .expect("coerced numbers");
        assert_eq!(coerced[0].downloads, 123);
        assert_eq!(coerced[0].likes, 7);
    }
}
