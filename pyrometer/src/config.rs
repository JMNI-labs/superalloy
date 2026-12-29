//! Configuration for `superalloy pyro` (`superalloy-pyrometer`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow, bail};
use serde::{Deserialize, Serialize};

/// Theme names accepted by the terminal UI.
pub const THEMES: &[&str] = &["gruvbox", "catppuccin", "tokyonight", "nord", "dracula"];

/// Minimum accepted poll interval in seconds.
pub const MIN_INTERVAL_SECS: f64 = 0.5;
/// Maximum accepted poll interval in seconds.
pub const MAX_INTERVAL_SECS: f64 = 10.0;
/// Default poll interval in seconds.
pub const DEFAULT_INTERVAL_SECS: f64 = 1.0;
/// Project-local config file name checked relative to the current directory.
pub const LOCAL_PYRO_CONFIG_FILE_NAME: &str = "superalloy-pyro.toml";
/// Legacy project-local config file name checked as a fallback.
pub const LOCAL_CONFIG_FILE_NAME: &str = "superalloy-top.toml";
/// Default cluster name when a node omits its `cluster` field.
pub const DEFAULT_CLUSTER: &str = "local";

/// Thresholds that turn dashboard values warn/crit.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct AlertThresholds {
    /// Unified-memory warn fraction (`0.0..=1.0`).
    pub uma_warn: f64,
    /// Unified-memory critical fraction (`0.0..=1.0`).
    pub uma_crit: f64,
    /// GPU utilization warn percentage (`0.0..=100.0`).
    pub gpu_warn: f64,
    /// Swap usage warn threshold in GiB.
    pub swap_warn_gib: f64,
}

impl Default for AlertThresholds {
    fn default() -> Self {
        Self {
            uma_warn: 0.85,
            uma_crit: 0.95,
            gpu_warn: 90.0,
            swap_warn_gib: 2.0,
        }
    }
}

impl AlertThresholds {
    /// Validates threshold ordering and ranges.
    pub fn validate(&self) -> anyhow::Result<()> {
        if !self.uma_warn.is_finite() || !self.uma_crit.is_finite() {
            bail!("UMA alert thresholds must be finite");
        }
        if !(0.0..=1.0).contains(&self.uma_warn) || !(0.0..=1.0).contains(&self.uma_crit) {
            bail!("UMA alert thresholds must be within 0.0..=1.0");
        }
        if self.uma_warn > self.uma_crit {
            bail!("alerts.uma_warn must not exceed alerts.uma_crit");
        }
        if !self.gpu_warn.is_finite() || !(0.0..=100.0).contains(&self.gpu_warn) {
            bail!("alerts.gpu_warn must be within 0.0..=100.0");
        }
        if !self.swap_warn_gib.is_finite() || self.swap_warn_gib < 0.0 {
            bail!("alerts.swap_warn_gib must be a finite non-negative number");
        }
        Ok(())
    }
}

/// One monitored node: the local Mac or a remote Mac over agentless SSH.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NodeConfig {
    /// Unique node name, for example `"local"` or `"studio-r0"`.
    pub name: String,
    /// `None` means the local Mac; `Some(host)` means remote over SSH.
    #[serde(default)]
    pub host: Option<String>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub port: Option<u16>,
    #[serde(default)]
    pub identity: Option<PathBuf>,
    /// Serving group / lattice rank group; defaults to `"local"` when omitted.
    #[serde(default)]
    pub cluster: Option<String>,
    /// Serving metrics base URL, for example `"http://127.0.0.1:8080"`.
    #[serde(default)]
    pub metrics_url: Option<String>,
}

impl NodeConfig {
    /// Effective cluster/group name, defaulting to `"local"`.
    pub fn cluster_name(&self) -> &str {
        self.cluster
            .as_deref()
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .unwrap_or(DEFAULT_CLUSTER)
    }

    /// Whether this node is the local Mac.
    pub fn is_local(&self) -> bool {
        self.host.is_none()
    }
}

/// Top-level configuration for `superalloy pyro`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TopConfig {
    /// Poll interval in seconds, clamped to `0.5..=10.0`.
    pub interval: f64,
    /// Optional starting theme name.
    pub theme: Option<String>,
    /// Alert thresholds.
    pub alerts: AlertThresholds,
    /// Monitored nodes.
    pub nodes: Vec<NodeConfig>,
}

impl Default for TopConfig {
    fn default() -> Self {
        Self {
            interval: DEFAULT_INTERVAL_SECS,
            theme: None,
            alerts: AlertThresholds::default(),
            nodes: Vec::new(),
        }
    }
}

impl TopConfig {
    /// Zero-config local Mac configuration used when no config file exists.
    pub fn local_default(metrics_url: String, interval: f64) -> Self {
        Self {
            interval: clamp_interval(interval),
            theme: None,
            alerts: AlertThresholds::default(),
            nodes: vec![NodeConfig {
                name: "local".to_string(),
                host: None,
                user: None,
                port: None,
                identity: None,
                cluster: None,
                metrics_url: Some(metrics_url),
            }],
        }
    }

    /// Loads config from `path` when given, otherwise probes
    /// `./superalloy-pyro.toml` then `~/.config/superalloy/pyro.toml`, then falls
    /// back to `./superalloy-top.toml` then `~/.config/superalloy/top.toml`, and
    /// otherwise returns a zero-config local default.
    ///
    /// Returns the parsed config and the file path it came from, if any.
    pub fn load(
        path: Option<&Path>,
        fallback_url: &str,
        interval: Option<f64>,
    ) -> anyhow::Result<(Self, Option<PathBuf>)> {
        if let Some(path) = path {
            let cfg = Self::load_from(path)?;
            return Ok((cfg, Some(path.to_path_buf())));
        }
        for candidate in default_config_candidates() {
            if candidate.is_file() {
                let cfg = Self::load_from(&candidate)?;
                return Ok((cfg, Some(candidate)));
            }
        }
        let fallback_interval = interval.unwrap_or(DEFAULT_INTERVAL_SECS);
        Ok((
            Self::local_default(fallback_url.to_string(), fallback_interval),
            None,
        ))
    }

    /// Reads and validates a config file from disk.
    pub fn load_from(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| anyhow!("cannot read {}: {e}", path.display()))?;
        Self::parse(&text).with_context(|| format!("invalid config {}", path.display()))
    }

    /// Parses and validates TOML config text.
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let mut cfg: TopConfig =
            toml::from_str(text).context("failed to parse TOML config")?;
        if !cfg.interval.is_finite() {
            bail!("interval must be a finite number of seconds");
        }
        cfg.interval = cfg.interval.clamp(MIN_INTERVAL_SECS, MAX_INTERVAL_SECS);
        cfg.validate()?;
        Ok(cfg)
    }

    /// Strictly validates all config fields.
    pub fn validate(&self) -> anyhow::Result<()> {
        if !self.interval.is_finite() {
            bail!("interval must be a finite number of seconds");
        }
        if let Some(theme) = &self.theme {
            if crate::theme::ThemeName::from_name(theme).is_none() {
                bail!(
                    "unknown theme {theme:?}; expected one of {}",
                    THEMES.join(", ")
                );
            }
        }
        self.alerts.validate()?;
        if self.nodes.is_empty() {
            bail!("config has no nodes");
        }
        let mut seen: HashSet<&str> = HashSet::new();
        for node in &self.nodes {
            let name = node.name.trim();
            if name.is_empty() {
                bail!("node name must not be empty");
            }
            if node.name.chars().any(char::is_control) {
                bail!("node name {:?} contains control characters", node.name);
            }
            if name != node.name {
                bail!("node name {:?} has leading or trailing whitespace", node.name);
            }
            if !seen.insert(node.name.as_str()) {
                bail!("duplicate node name {:?}", node.name);
            }
            if let Some(host) = &node.host {
                validate_ssh_host(host)
                    .with_context(|| format!("invalid host for node {:?}", node.name))?;
            }
            if let Some(user) = &node.user {
                validate_ssh_user(user)
                    .with_context(|| format!("invalid user for node {:?}", node.name))?;
            }
            if node.port == Some(0) {
                bail!("invalid port 0 for node {:?}", node.name);
            }
            if let Some(identity) = &node.identity {
                validate_identity(identity)
                    .with_context(|| format!("invalid identity for node {:?}", node.name))?;
            }
            if let Some(cluster) = &node.cluster {
                validate_cluster(cluster)
                    .with_context(|| format!("invalid cluster for node {:?}", node.name))?;
            }
            if let Some(url) = &node.metrics_url {
                validate_metrics_url(url)
                    .with_context(|| format!("invalid metrics_url for node {:?}", node.name))?;
            }
        }
        Ok(())
    }

    /// Distinct cluster names in config order.
    pub fn clusters(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for node in &self.nodes {
            let cluster = node.cluster_name().to_string();
            if !out.iter().any(|c| *c == cluster) {
                out.push(cluster);
            }
        }
        out
    }
}

fn clamp_interval(interval: f64) -> f64 {
    if interval.is_finite() {
        interval.clamp(MIN_INTERVAL_SECS, MAX_INTERVAL_SECS)
    } else {
        DEFAULT_INTERVAL_SECS
    }
}

fn default_config_candidates() -> Vec<PathBuf> {
    let mut candidates = vec![PathBuf::from(LOCAL_PYRO_CONFIG_FILE_NAME)];
    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(
            PathBuf::from(&home)
                .join(".config")
                .join("superalloy")
                .join("pyro.toml"),
        );
    }
    candidates.push(PathBuf::from(LOCAL_CONFIG_FILE_NAME));
    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(
            PathBuf::from(home)
                .join(".config")
                .join("superalloy")
                .join("top.toml"),
        );
    }
    candidates
}

fn validate_ssh_host(host: &str) -> anyhow::Result<()> {
    if host.is_empty() {
        bail!("host must not be empty");
    }
    if host.starts_with('-') {
        bail!("host must not start with '-'");
    }
    if host.chars().any(|c| c.is_control() || c.is_whitespace()) {
        bail!("host must not contain whitespace or control characters");
    }
    if !host
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ':'))
    {
        bail!("host contains unsafe characters");
    }
    if host.len() > 253 {
        bail!("host is too long");
    }
    Ok(())
}

fn validate_ssh_user(user: &str) -> anyhow::Result<()> {
    if user.is_empty() {
        bail!("user must not be empty");
    }
    if user.starts_with('-') {
        bail!("user must not start with '-'");
    }
    if user.chars().any(|c| c.is_control() || c.is_whitespace()) {
        bail!("user must not contain whitespace or control characters");
    }
    if !user
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '+'))
    {
        bail!("user contains unsafe characters");
    }
    if user.len() > 64 {
        bail!("user is too long");
    }
    Ok(())
}

fn validate_identity(identity: &Path) -> anyhow::Result<()> {
    if identity.as_os_str().is_empty() {
        bail!("identity path must not be empty");
    }
    let text = identity
        .to_str()
        .ok_or_else(|| anyhow!("identity path must be valid UTF-8"))?;
    if text.chars().any(|c| c.is_control() || c == '\0') {
        bail!("identity path must not contain control characters");
    }
    Ok(())
}

fn validate_cluster(cluster: &str) -> anyhow::Result<()> {
    if cluster.trim().is_empty() {
        bail!("cluster must not be empty");
    }
    if cluster.chars().any(|c| c.is_control() || c.is_whitespace()) {
        bail!("cluster must not contain whitespace or control characters");
    }
    Ok(())
}

fn validate_metrics_url(url: &str) -> anyhow::Result<()> {
    if url.is_empty() {
        bail!("metrics_url must not be empty");
    }
    if url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        bail!("metrics_url must not contain whitespace or control characters");
    }
    if url.chars().any(|c| {
        matches!(
            c,
            '\'' | '"' | '`' | '\\' | '$' | ';' | '&' | '|' | '<' | '>' | '(' | ')' | '{' | '}'
                | '!' | '*' | '?' | '#' | '%'
        )
    }) {
        bail!("metrics_url contains shell metacharacters");
    }
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .ok_or_else(|| anyhow!("metrics_url must start with http:// or https://"))?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        bail!("metrics_url must include a host");
    }
    if authority.starts_with(':') {
        bail!("metrics_url must include a host before the port");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_default_is_zero_config_and_clamps_interval() {
        let cfg = TopConfig::local_default("http://127.0.0.1:8080".to_string(), 25.0);
        assert_eq!(cfg.interval, MAX_INTERVAL_SECS);
        assert_eq!(cfg.nodes.len(), 1);
        let node = &cfg.nodes[0];
        assert_eq!(node.name, "local");
        assert!(node.is_local());
        assert_eq!(node.cluster_name(), "local");
        assert_eq!(node.metrics_url.as_deref(), Some("http://127.0.0.1:8080"));
        assert_eq!(cfg.alerts, AlertThresholds::default());
        cfg.validate().expect("local default must validate");

        let fast = TopConfig::local_default("http://127.0.0.1:8080".to_string(), 0.1);
        assert_eq!(fast.interval, MIN_INTERVAL_SECS);

        let nan = TopConfig::local_default("http://127.0.0.1:8080".to_string(), f64::NAN);
        assert_eq!(nan.interval, DEFAULT_INTERVAL_SECS);
    }

    #[test]
    fn load_missing_explicit_path_errors() {
        let missing = std::env::temp_dir().join("pyrometer-does-not-exist-config.toml");
        assert!(!missing.exists());
        let err = TopConfig::load(Some(&missing), "http://127.0.0.1:8080", None)
            .expect_err("explicit missing path must fail");
        assert!(err.to_string().contains("cannot read"));
    }

    #[test]
    fn load_explicit_path_parses_valid_config() {
        let path = std::env::temp_dir().join(format!(
            "pyrometer-config-test-{}.toml",
            std::process::id()
        ));
        let text = r#"
interval = 2.5
theme = "gruvbox"

[alerts]
uma_warn = 0.8
uma_crit = 0.9
gpu_warn = 80.0
swap_warn_gib = 1.5

[[nodes]]
name = "local"
metrics_url = "http://127.0.0.1:8080"

[[nodes]]
name = "studio-r0"
host = "192.168.1.50"
user = "builder"
port = 2222
identity = "/Users/builder/.ssh/id_ed25519"
cluster = "studio"
metrics_url = "https://studio-r0.local:8080"
"#;
        std::fs::write(&path, text).unwrap();
        let (cfg, loaded) = TopConfig::load(Some(&path), "http://127.0.0.1:8080", Some(5.0)).unwrap();
        assert_eq!(loaded.as_deref(), Some(path.as_path()));
        assert_eq!(cfg.interval, 2.5);
        assert_eq!(cfg.theme.as_deref(), Some("gruvbox"));
        assert_eq!(cfg.nodes.len(), 2);
        assert_eq!(cfg.nodes[0].cluster_name(), "local");
        assert_eq!(cfg.nodes[1].cluster_name(), "studio");
        assert_eq!(cfg.nodes[1].port, Some(2222));
        assert_eq!(cfg.clusters(), vec!["local", "studio"]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn parse_rejects_bad_ssh_hosts() {
        for host in [
            "-oProxyCommand=evil",
            "host name",
            "host\tname",
            "host\nname",
            "host;rm",
            "host$(id)",
            "host`id`",
            "host|cat",
            "host&background",
            "host\"quote",
            "host'squote",
            "user@host",
            "",
        ] {
            let text = format!(
                "[[nodes]]\nname = \"bad\"\nhost = {host:?}\n"
            );
            assert!(
                TopConfig::parse(&text).is_err(),
                "host {host:?} must be rejected"
            );
        }
    }

    #[test]
    fn parse_rejects_bad_ssh_users() {
        for user in ["-oProxyCommand=x", "user name", "user;id", "us$er", "", "u@host"] {
            let text = format!(
                "[[nodes]]\nname = \"bad\"\nhost = \"example.com\"\nuser = {user:?}\n"
            );
            assert!(
                TopConfig::parse(&text).is_err(),
                "user {user:?} must be rejected"
            );
        }
    }

    #[test]
    fn parse_rejects_bad_metrics_urls() {
        for url in [
            "ftp://127.0.0.1:8080",
            "file:///etc/passwd",
            "http://",
            "http://host;rm -rf /",
            "http://host/$(id)",
            "http://host/'quoted'",
            "http://host/\"quoted\"",
            "http://host/with space",
            "http://host\n",
            " http://host",
            "http://host/path?a=b",
        ] {
            let text = format!(
                "[[nodes]]\nname = \"bad\"\nmetrics_url = {url:?}\n"
            );
            assert!(
                TopConfig::parse(&text).is_err(),
                "url {url:?} must be rejected"
            );
        }
    }

    #[test]
    fn parse_accepts_good_urls_hosts_and_rejects_duplicates() {
        let good = r#"
interval = 100.0
theme = "nord"

[[nodes]]
name = "local"
metrics_url = "http://127.0.0.1:8080"

[[nodes]]
name = "studio-r0"
host = "studio-r0.local"
user = "builder_1"
port = 22
cluster = "studio"
metrics_url = "https://127.0.0.1:8443/metrics"
"#;
        let cfg = TopConfig::parse(good).expect("valid config");
        assert_eq!(cfg.interval, MAX_INTERVAL_SECS);
        assert_eq!(cfg.nodes.len(), 2);

        let dup = r#"
[[nodes]]
name = "same"
[[nodes]]
name = "same"
"#;
        assert!(TopConfig::parse(dup).is_err());

        let empty_name = "[[nodes]]\nname = \"\"\n";
        assert!(TopConfig::parse(empty_name).is_err());

        let no_nodes = "interval = 1.0\n";
        assert!(TopConfig::parse(no_nodes).is_err());

        let bad_theme = "theme = \"unknown\"\n[[nodes]]\nname = \"local\"\n";
        assert!(TopConfig::parse(bad_theme).is_err());
    }

    #[test]
    fn parse_rejects_bad_alert_thresholds() {
        let cases = [
            "uma_warn = 0.9\numa_crit = 0.8\n",
            "uma_warn = 1.5\n",
            "gpu_warn = 120.0\n",
            "swap_warn_gib = -1.0\n",
        ];
        for alerts in cases {
            let text = format!(
                "[alerts]\n{alerts}\n[[nodes]]\nname = \"local\"\n"
            );
            assert!(
                TopConfig::parse(&text).is_err(),
                "alerts {alerts:?} must be rejected"
            );
        }
    }

    #[test]
    fn parse_accepts_canonical_and_normalized_theme_names() {
        for theme in ["tokyo-night", "tokyonight", "tokyo_night", "TokyoNight"] {
            let text = format!(
                "theme = {theme:?}\n[[nodes]]\nname = \"local\"\n"
            );
            let cfg = TopConfig::parse(&text)
                .unwrap_or_else(|e| panic!("theme {theme:?} must parse: {e}"));
            assert_eq!(cfg.theme.as_deref(), Some(theme));
            cfg.validate()
                .unwrap_or_else(|e| panic!("theme {theme:?} must validate: {e}"));
        }

        let bad = "theme = \"solarized\"\n[[nodes]]\nname = \"local\"\n";
        assert!(TopConfig::parse(bad).is_err());
    }

    #[test]
    fn parse_defaults() {
        let cfg = TopConfig::parse("[[nodes]]\nname = \"local\"\n").unwrap();
        assert_eq!(cfg.interval, 1.0);
        assert!(cfg.theme.is_none());
        assert_eq!(cfg.alerts.uma_warn, 0.85);
        assert_eq!(cfg.alerts.uma_crit, 0.95);
        assert_eq!(cfg.alerts.gpu_warn, 90.0);
        assert_eq!(cfg.alerts.swap_warn_gib, 2.0);
    }
}
