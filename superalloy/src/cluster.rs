//! Turnkey multi-Mac cluster orchestration: host & binary resolution, TB5 `/30`-aware
//! ingot staging (`--stage-only` & pre-launch sync), ephemeral/keyed `SignedGrant` session
//! authentication, and RAII remote follower lifecycle management ([`FollowerProcessGuard`]).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ed25519_dalek::SigningKey;
use sha2::{Digest, Sha256};
use superalloy_forge::{KvCacheLimit, MemoryLimit, DEFAULT_OPS_PER_CB_SPLIT};
use superalloy_lattice::{
    detect_routable_local_ip, GrantClaims, GrantPolicy, GrantScope, RankId, SignedGrant,
};

use crate::error::SuperalloyError;
use crate::trust::{generate_signing_key, load_signing_key, set_private_file_perms};

/// Default TCP port used when `--rendezvous` is auto-selected in turnkey `--hosts` mode.
pub const DEFAULT_RENDEZVOUS_PORT: u16 = 29500;

/// Default lifetime (in seconds) of ephemeral per-session [`SignedGrant`] capabilities.
pub const DEFAULT_GRANT_TTL_SECS: u64 = 300;

/// Connect timeout (in seconds) passed to `ssh` / `rsync` transport commands.
pub const SSH_CONNECT_TIMEOUT_SECS: u64 = 10;

/// Default relative path under remote `$HOME` checked first when resolving remote `superalloy`.
pub const DEFAULT_REMOTE_BIN_REL: &str = ".local/bin/superalloy";

/// Maximum serialized [`SignedGrant`] payload accepted over stdin or `--grant-file` (64 KiB).
const MAX_GRANT_BYTES: usize = 64 * 1024;

/// Default graceful termination window in [`FollowerProcessGuard`] before escalating to `SIGKILL`.
const DEFAULT_FOLLOWER_GRACE: Duration = Duration::from_millis(500);

/// Validated `[user@]host` cluster peer specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostSpec {
    pub user: Option<String>,
    pub host: String,
}

impl HostSpec {
    /// Parse and strictly validate a `[user@]host` specification.
    ///
    /// Rejects empty values, whitespace, newlines, control characters, leading `-` (SSH option
    /// injection), path traversal (`..`), and all shell metacharacters.
    pub fn parse(raw: &str) -> Result<Self, SuperalloyError> {
        if raw.is_empty() {
            return Err(SuperalloyError::Config(
                "host specification must not be empty".to_string(),
            ));
        }
        reject_unsafe_chars(raw, "host specification", true)?;

        let mut parts = raw.split('@');
        let first = parts.next().unwrap_or("");
        let (user, host) = match (parts.next(), parts.next()) {
            (None, None) => (None, first),
            (Some(h), None) => (Some(first), h),
            (Some(_), Some(_)) => {
                return Err(SuperalloyError::Config(format!(
                    "invalid host specification `{raw}`: multiple `@` separators"
                )));
            }
            (None, Some(_)) => unreachable!(),
        };

        if let Some(u) = user {
            validate_username(u)?;
        }
        validate_hostname(host, user.is_none())?;

        Ok(Self {
            user: user.map(ToOwned::to_owned),
            host: host.to_owned(),
        })
    }

    /// Format as `[user@]host` suitable as an explicit SSH / rsync target (always preceded by `--`).
    pub fn ssh_target(&self) -> String {
        match &self.user {
            Some(u) => format!("{u}@{}", self.host),
            None => self.host.clone(),
        }
    }

    /// Returns `true` if this host spec targets the local machine without an explicit remote user.
    pub fn is_local(&self) -> bool {
        self.user.is_none() && is_local_host_name(&self.host)
    }
}

/// Parse and validate an ordered list of `--hosts` entries.
pub fn parse_hosts(hosts: &[String]) -> Result<Vec<HostSpec>, SuperalloyError> {
    if hosts.is_empty() {
        return Err(SuperalloyError::Config(
            "--hosts must contain at least one host".to_string(),
        ));
    }
    hosts.iter().map(|h| HostSpec::parse(h)).collect()
}

fn reject_unsafe_chars(value: &str, label: &str, reject_space: bool) -> Result<(), SuperalloyError> {
    for ch in value.chars() {
        if ch.is_control()
            || matches!(
                ch,
                '\0' | '\r'
                    | '\n'
                    | '\t'
                    | ';'
                    | '|'
                    | '&'
                    | '$'
                    | '`'
                    | '('
                    | ')'
                    | '<'
                    | '>'
                    | '*'
                    | '?'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '\\'
                    | '\''
                    | '"'
                    | '!'
                    | '#'
                    | '~'
                    | ','
            )
            || (reject_space && ch.is_whitespace())
        {
            return Err(SuperalloyError::Config(format!(
                "invalid {label} `{value}`: disallowed character `{}`",
                ch.escape_default()
            )));
        }
    }
    Ok(())
}

fn validate_username(user: &str) -> Result<(), SuperalloyError> {
    if user.is_empty() {
        return Err(SuperalloyError::Config(
            "SSH username before `@` must not be empty".to_string(),
        ));
    }
    if user.starts_with('-') || user.starts_with('.') {
        return Err(SuperalloyError::Config(format!(
            "invalid SSH username `{user}`: must not start with `-` or `.`"
        )));
    }
    if !user
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err(SuperalloyError::Config(format!(
            "invalid SSH username `{user}`: only ASCII alphanumerics, `.`, `_`, and `-` are allowed"
        )));
    }
    Ok(())
}

fn validate_hostname(host: &str, allow_dot_local: bool) -> Result<(), SuperalloyError> {
    if host.is_empty() {
        return Err(SuperalloyError::Config(
            "hostname must not be empty".to_string(),
        ));
    }
    if allow_dot_local && host == "." {
        return Ok(());
    }
    if host.starts_with('-') || host.starts_with('.') || host.ends_with('.') {
        return Err(SuperalloyError::Config(format!(
            "invalid hostname `{host}`: must not start with `-` or `.` or end with `.`"
        )));
    }
    if host.contains("..") {
        return Err(SuperalloyError::Config(format!(
            "invalid hostname `{host}`: path/label traversal `..` is disallowed"
        )));
    }
    if host.parse::<IpAddr>().is_ok() {
        return Ok(());
    }
    if !host
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err(SuperalloyError::Config(format!(
            "invalid hostname `{host}`: only IP literals or ASCII `[A-Za-z0-9._-]` are allowed"
        )));
    }
    Ok(())
}

fn is_local_host_name(host: &str) -> bool {
    if matches!(host, "localhost" | "127.0.0.1" | "::1" | ".") {
        return true;
    }
    if let Some(local_name) = current_hostname() {
        let h_lower = host.to_ascii_lowercase();
        let local_lower = local_name.to_ascii_lowercase();
        let local_short = local_lower
            .strip_suffix(".local")
            .unwrap_or(local_lower.as_str());
        let h_short = h_lower.strip_suffix(".local").unwrap_or(h_lower.as_str());
        if h_lower == local_lower || h_short == local_short {
            return true;
        }
    }
    false
}

fn current_hostname() -> Option<String> {
    let out = Command::new("hostname").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

/// Strictly validate a filesystem path before passing it to `rsync`, `ssh`, or remote `superalloy`.
///
/// Rejects non-UTF-8 paths, empty paths, `..` traversal components, leading `-`, NUL/newlines,
/// and shell metacharacters.
pub fn validate_safe_path(path: &Path) -> Result<String, SuperalloyError> {
    let raw = path.to_str().ok_or_else(|| {
        SuperalloyError::Config(format!(
            "path `{}` is not valid UTF-8",
            path.display()
        ))
    })?;
    if raw.is_empty() {
        return Err(SuperalloyError::Config(
            "path must not be empty".to_string(),
        ));
    }
    if raw.starts_with('-') {
        return Err(SuperalloyError::Config(format!(
            "unsafe path `{raw}`: must not start with `-`"
        )));
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(SuperalloyError::Config(format!(
                "unsafe path `{raw}`: parent directory traversal (`..`) is disallowed"
            )));
        }
    }
    reject_unsafe_chars(raw, "path", false)?;
    Ok(raw.to_string())
}

/// POSIX single-quote escaping for remote SSH shell arguments.
pub fn shell_quote(arg: &str) -> String {
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('\'');
    for ch in arg.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

// ============================================================================
// TB5 /30 Discovery, Staging Address & Rendezvous Resolution
// ============================================================================

/// Active point-to-point `/30` Thunderbolt 5 link discovered from `ifconfig -a`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tb5Slash30Link {
    pub iface: String,
    pub local_ip: Ipv4Addr,
    pub peer_ip: Ipv4Addr,
}

/// Resolved staging and control reachability details for one cluster peer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedPeerAddress {
    pub spec: HostSpec,
    /// When `Some(ip)`, route SSH/rsync traffic over this direct TB5 `/30` peer IP via
    /// `-o HostName=<ip>` while preserving `~/.ssh/config` user/identity settings for `spec`.
    pub staging_ip_override: Option<Ipv4Addr>,
    /// Rank 0's local TB5 `/30` IP directly wired to this peer (if discovered).
    pub local_tb5_ip: Option<Ipv4Addr>,
}

impl ResolvedPeerAddress {
    /// Human-readable description of the effective staging transport address.
    pub fn display_staging_addr(&self) -> String {
        match self.staging_ip_override {
            Some(ip) => format!("{} (TB5 {ip})", self.spec.ssh_target()),
            None => self.spec.ssh_target(),
        }
    }
}

/// Parse active non-bridge `/30` point-to-point IPv4 links from macOS `ifconfig -a` output.
pub fn parse_tb5_slash30_links(ifconfig_text: &str) -> Vec<Tb5Slash30Link> {
    let mut bridge_members: Vec<String> = Vec::new();
    let mut raw_ifaces: Vec<(String, bool, Vec<Ipv4Addr>)> = Vec::new();

    let mut cur_name: Option<String> = None;
    let mut cur_active = false;
    let mut cur_slash30_ips: Vec<Ipv4Addr> = Vec::new();
    let mut cur_members: Vec<String> = Vec::new();

    let flush = |name: Option<String>,
                 active: bool,
                 ips: Vec<Ipv4Addr>,
                 members: Vec<String>,
                 bridge_members: &mut Vec<String>,
                 raw_ifaces: &mut Vec<(String, bool, Vec<Ipv4Addr>)>| {
        let Some(name) = name else { return };
        if name == "bridge0" {
            bridge_members.extend(members);
            return;
        }
        if name.starts_with("en") {
            raw_ifaces.push((name, active, ips));
        }
    };

    for line in ifconfig_text.lines() {
        if !line.starts_with('\t') && !line.starts_with(' ') {
            flush(
                cur_name.take(),
                cur_active,
                std::mem::take(&mut cur_slash30_ips),
                std::mem::take(&mut cur_members),
                &mut bridge_members,
                &mut raw_ifaces,
            );
            if let Some((iface, _)) = line.split_once(':') {
                cur_name = Some(iface.trim().to_string());
                cur_active = false;
            }
            continue;
        }
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("status:") {
            cur_active = rest.trim() == "active";
        } else if let Some(rest) = trimmed.strip_prefix("member:") {
            if let Some(m) = rest.split_whitespace().next() {
                cur_members.push(m.to_string());
            }
        } else if let Some(rest) = trimmed.strip_prefix("inet ") {
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            if let Some(ip_str) = tokens.first()
                && let Ok(ip) = ip_str.parse::<Ipv4Addr>()
            {
                let is_slash30 = tokens
                    .windows(2)
                    .any(|w| w[0] == "netmask" && is_slash30_netmask(w[1]));
                if is_slash30 {
                    let host_bits = u32::from(ip) & 0x3;
                    if host_bits == 1 || host_bits == 2 {
                        cur_slash30_ips.push(ip);
                    }
                }
            }
        }
    }
    flush(
        cur_name,
        cur_active,
        cur_slash30_ips,
        cur_members,
        &mut bridge_members,
        &mut raw_ifaces,
    );

    let mut links = Vec::new();
    for (name, active, ips) in raw_ifaces {
        if !active || bridge_members.iter().any(|m| m == &name) {
            continue;
        }
        for local_ip in ips {
            let peer_ip = Ipv4Addr::from(u32::from(local_ip) ^ 0x3);
            links.push(Tb5Slash30Link {
                iface: name.clone(),
                local_ip,
                peer_ip,
            });
        }
    }
    links.sort_by(|a, b| a.local_ip.cmp(&b.local_ip).then(a.iface.cmp(&b.iface)));
    links
}

fn is_slash30_netmask(raw: &str) -> bool {
    raw.eq_ignore_ascii_case("0xfffffffc") || raw == "255.255.255.252"
}

/// Match a local `/30` TB5 link against a remote peer's `ifconfig -a` output.
pub fn match_tb5_peer_link(
    local_links: &[Tb5Slash30Link],
    remote_ifconfig: &str,
) -> Option<Tb5Slash30Link> {
    let remote_links = parse_tb5_slash30_links(remote_ifconfig);
    for local in local_links {
        if remote_links
            .iter()
            .any(|rem| rem.local_ip == local.peer_ip && rem.peer_ip == local.local_ip)
        {
            return Some(local.clone());
        }
    }
    None
}

/// Discover local active `/30` TB5 links via `ifconfig -a`.
pub fn discover_local_tb5_links() -> Vec<Tb5Slash30Link> {
    let Ok(out) = Command::new("ifconfig").arg("-a").output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_tb5_slash30_links(&String::from_utf8_lossy(&out.stdout))
}

/// Resolve the best staging & reachability address for `spec`, preferring a directly attached
/// TB5 `/30` peer IP when discoverable and SSH-reachable, and falling back cleanly to `spec`.
pub fn resolve_peer_staging_address(
    spec: &HostSpec,
    local_tb5_links: &[Tb5Slash30Link],
) -> ResolvedPeerAddress {
    if spec.is_local() || local_tb5_links.is_empty() {
        return ResolvedPeerAddress {
            spec: spec.clone(),
            staging_ip_override: None,
            local_tb5_ip: None,
        };
    }

    // Fast path: user already supplied a TB5 /30 peer IP directly in `--hosts`.
    if let Ok(ip) = spec.host.parse::<Ipv4Addr>()
        && let Some(link) = local_tb5_links.iter().find(|l| l.peer_ip == ip)
    {
        return ResolvedPeerAddress {
            spec: spec.clone(),
            staging_ip_override: Some(link.peer_ip),
            local_tb5_ip: Some(link.local_ip),
        };
    }

    // Query remote `ifconfig -a` over SSH to intersect active /30 subnets with this exact peer.
    if let Ok(remote_ifcfg) = ssh_capture_stdout(spec, None, "ifconfig -a", 5)
        && let Some(matched) = match_tb5_peer_link(local_tb5_links, &remote_ifcfg)
    {
        let probe_sa = SocketAddr::new(IpAddr::V4(matched.peer_ip), 22);
        if TcpStream::connect_timeout(&probe_sa, Duration::from_secs(1)).is_ok() {
            return ResolvedPeerAddress {
                spec: spec.clone(),
                staging_ip_override: Some(matched.peer_ip),
                local_tb5_ip: Some(matched.local_ip),
            };
        }
    }

    ResolvedPeerAddress {
        spec: spec.clone(),
        staging_ip_override: None,
        local_tb5_ip: None,
    }
}

/// Resolve rank 0's rendezvous `IP:PORT` for turnkey `--hosts` launches.
///
/// - Uses `explicit` directly if provided.
/// - Uses `127.0.0.1:29500` when all follower peers are local.
/// - For 2-rank clusters with a matched TB5 `/30` link, prefers rank 0's TB5 `/30` local IP.
/// - Otherwise probes the OS routing table (`detect_routable_local_ip`) toward rank 1 (checking
///   both DNS/IP resolution and `ssh -G` alias expansion).
pub fn resolve_rendezvous_addr(
    explicit: Option<&str>,
    peers: &[ResolvedPeerAddress],
    world_size: u32,
) -> Result<SocketAddr, SuperalloyError> {
    if let Some(raw) = explicit {
        return raw.parse::<SocketAddr>().map_err(|e| {
            SuperalloyError::Config(format!(
                "invalid --rendezvous address `{raw}` (expected IP:PORT): {e}"
            ))
        });
    }
    if peers.len() < 2 {
        return Err(SuperalloyError::Config(
            "cannot auto-select --rendezvous with fewer than 2 hosts".to_string(),
        ));
    }
    if peers.iter().skip(1).all(|p| p.spec.is_local()) {
        return Ok(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            DEFAULT_RENDEZVOUS_PORT,
        ));
    }
    if world_size == 2
        && let Some(tb5_ip) = peers[1].local_tb5_ip
    {
        return Ok(SocketAddr::new(
            IpAddr::V4(tb5_ip),
            DEFAULT_RENDEZVOUS_PORT,
        ));
    }

    // Probe local routable IP toward rank 1's effective hostname (or `ssh -G` resolved hostname).
    let target_host = &peers[1].spec.host;
    let mut candidate_hosts = vec![target_host.clone()];
    if let Some(ssh_hostname) = resolve_ssh_config_hostname(&peers[1].spec)
        && ssh_hostname != *target_host
    {
        candidate_hosts.push(ssh_hostname);
    }
    for cand in candidate_hosts {
        if let Ok(mut addrs) = (cand.as_str(), 22u16).to_socket_addrs()
            && let Some(peer_sa) = addrs.next()
            && let Ok(local_ip) = detect_routable_local_ip(peer_sa)
        {
            return Ok(SocketAddr::new(local_ip, DEFAULT_RENDEZVOUS_PORT));
        }
    }

    // Fallback: if rank 0 in `--hosts` was given as a concrete non-loopback IP, use it.
    if let Ok(ip) = peers[0].spec.host.parse::<IpAddr>()
        && !ip.is_unspecified()
    {
        return Ok(SocketAddr::new(ip, DEFAULT_RENDEZVOUS_PORT));
    }

    Err(SuperalloyError::Config(format!(
        "could not auto-detect a routable rank-0 IP toward `{}`; specify --rendezvous <IP:PORT> explicitly",
        peers[1].spec.host
    )))
}

fn resolve_ssh_config_hostname(spec: &HostSpec) -> Option<String> {
    let out = Command::new("ssh")
        .args(["-G", "--", &spec.ssh_target()])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("hostname ") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

// ============================================================================
// Binary & Remote Path Resolution
// ============================================================================

/// Detect the local `superalloy` executable path.
pub fn detect_local_binary() -> Result<PathBuf, SuperalloyError> {
    std::env::current_exe().map_err(|e| {
        SuperalloyError::Config(format!("failed to detect local superalloy binary path: {e}"))
    })
}

/// Validate the remote binary path returned by an SSH probe.
pub fn select_remote_binary_from_probe(stdout: &str) -> Result<String, SuperalloyError> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Err(SuperalloyError::Config(format!(
            "remote `superalloy` binary not found at ~/{DEFAULT_REMOTE_BIN_REL} or on PATH"
        )));
    }
    validate_safe_path(Path::new(trimmed))
}

/// Resolve the `superalloy` executable path on `peer` (`~/.local/bin/superalloy` preferred,
/// falling back to `superalloy` on `PATH`; local `current_exe()` for localhost peers).
pub fn resolve_remote_binary(peer: &ResolvedPeerAddress) -> Result<String, SuperalloyError> {
    if peer.spec.is_local() {
        let exe = detect_local_binary()?;
        return validate_safe_path(&exe);
    }
    let probe = format!(
        "if [ -x \"$HOME/{DEFAULT_REMOTE_BIN_REL}\" ]; then \
            printf '%s' \"$HOME/{DEFAULT_REMOTE_BIN_REL}\"; \
         elif command -v superalloy >/dev/null 2>&1; then \
            command -v superalloy; \
         fi"
    );
    let out = ssh_capture_stdout(
        &peer.spec,
        peer.staging_ip_override,
        &probe,
        SSH_CONNECT_TIMEOUT_SECS,
    )?;
    select_remote_binary_from_probe(&out).map_err(|e| {
        SuperalloyError::Config(format!("on peer `{}`: {e}", peer.spec.ssh_target()))
    })
}

/// Map a local filesystem path to its remote equivalent.
///
/// If `local_path` resides under `local_home` and `remote_home` is known, preserves the
/// relative path under `remote_home` (so differing usernames across Macs still stage cleanly).
/// Otherwise uses `local_path` verbatim after strict path validation.
pub fn compute_remote_path(
    local_path: &Path,
    local_home: Option<&Path>,
    remote_home: Option<&str>,
) -> Result<String, SuperalloyError> {
    let validated_local = validate_safe_path(local_path)?;
    if let (Some(l_home), Some(r_home)) = (local_home, remote_home)
        && let Ok(rel) = local_path.strip_prefix(l_home)
    {
        let r_home_clean = validate_safe_path(Path::new(r_home.trim_end_matches('/')))?;
        if rel.as_os_str().is_empty() {
            return Ok(r_home_clean);
        }
        let rel_str = validate_safe_path(rel)?;
        return Ok(format!("{r_home_clean}/{rel_str}"));
    }
    Ok(validated_local)
}

fn local_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

/// Parse `HOME=<path>\nBIN=<path>` output from a single combined remote SSH probe.
fn parse_remote_env_probe(stdout: &str) -> (Option<String>, Option<String>) {
    let mut home = None;
    let mut bin = None;
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("HOME=") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() && validate_safe_path(Path::new(trimmed)).is_ok() {
                home = Some(trimmed.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("BIN=") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() && validate_safe_path(Path::new(trimmed)).is_ok() {
                bin = Some(trimmed.to_string());
            }
        }
    }
    (home, bin)
}

/// Probe remote `$HOME` and `superalloy` binary path in a single SSH round-trip so staging
/// and follower launch never re-probe the same peer.
fn probe_remote_env(peer: &ResolvedPeerAddress) -> (Option<String>, Option<String>) {
    if peer.spec.is_local() {
        let home = local_home_dir().and_then(|p| p.to_str().map(ToOwned::to_owned));
        let bin = detect_local_binary()
            .ok()
            .and_then(|p| validate_safe_path(&p).ok());
        return (home, bin);
    }
    let script = format!(
        "printf 'HOME=%s\\n' \"$HOME\"; \
         if [ -x \"$HOME/{DEFAULT_REMOTE_BIN_REL}\" ]; then \
            printf 'BIN=%s\\n' \"$HOME/{DEFAULT_REMOTE_BIN_REL}\"; \
         elif command -v superalloy >/dev/null 2>&1; then \
            printf 'BIN=%s\\n' \"$(command -v superalloy)\"; \
         fi"
    );
    match ssh_capture_stdout(
        &peer.spec,
        peer.staging_ip_override,
        &script,
        SSH_CONNECT_TIMEOUT_SECS,
    ) {
        Ok(stdout) => parse_remote_env_probe(&stdout),
        Err(_) => (None, None),
    }
}

// ============================================================================
// SSH & Rsync Helpers (Strict Validation, BatchMode=yes, ConnectTimeout=10)
// ============================================================================

fn build_ssh_base_args(
    ip_override: Option<Ipv4Addr>,
    connect_timeout_secs: u64,
) -> Vec<String> {
    let mut args = vec![
        "-o".to_string(),
        "BatchMode=yes".to_string(),
        "-o".to_string(),
        format!("ConnectTimeout={connect_timeout_secs}"),
    ];
    if let Some(ip) = ip_override {
        args.push("-o".to_string());
        args.push(format!("HostName={ip}"));
    }
    args
}

fn build_rsync_ssh_transport(ip_override: Option<Ipv4Addr>, connect_timeout_secs: u64) -> String {
    let mut parts = vec![
        "ssh".to_string(),
        "-o".to_string(),
        "BatchMode=yes".to_string(),
        "-o".to_string(),
        format!("ConnectTimeout={connect_timeout_secs}"),
    ];
    if let Some(ip) = ip_override {
        parts.push("-o".to_string());
        parts.push(format!("HostName={ip}"));
    }
    parts.join(" ")
}

fn ssh_capture_stdout_stdin(
    spec: &HostSpec,
    ip_override: Option<Ipv4Addr>,
    remote_cmd: &str,
    stdin_payload: &[u8],
    connect_timeout_secs: u64,
) -> Result<String, SuperalloyError> {
    let mut cmd = Command::new("ssh");
    cmd.args(build_ssh_base_args(ip_override, connect_timeout_secs));
    cmd.arg("--");
    cmd.arg(spec.ssh_target());
    cmd.arg(remote_cmd);
    cmd.stdin(Stdio::piped());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        SuperalloyError::Config(format!(
            "failed executing ssh to `{}`: {e}",
            spec.ssh_target()
        ))
    })?;

    let mut stdin = child.stdin.take().ok_or_else(|| {
        SuperalloyError::Config(format!(
            "failed opening stdin pipe to ssh `{}`",
            spec.ssh_target()
        ))
    })?;
    let payload = stdin_payload.to_vec();
    let writer = std::thread::spawn(move || {
        use std::io::Write;
        let _ = stdin.write_all(&payload);
        let _ = stdin.flush();
        drop(stdin);
    });

    let out = child.wait_with_output().map_err(|e| {
        SuperalloyError::Config(format!(
            "failed waiting for ssh to `{}`: {e}",
            spec.ssh_target()
        ))
    })?;
    let _ = writer.join();

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(SuperalloyError::Config(format!(
            "ssh to `{}` failed ({}): {}",
            spec.ssh_target(),
            out.status,
            stderr.trim()
        )));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn ssh_capture_stdout(
    spec: &HostSpec,
    ip_override: Option<Ipv4Addr>,
    remote_cmd: &str,
    connect_timeout_secs: u64,
) -> Result<String, SuperalloyError> {
    let mut cmd = Command::new("ssh");
    cmd.args(build_ssh_base_args(ip_override, connect_timeout_secs));
    cmd.arg("--");
    cmd.arg(spec.ssh_target());
    cmd.arg(remote_cmd);
    let out = cmd.output().map_err(|e| {
        SuperalloyError::Config(format!(
            "failed executing ssh to `{}`: {e}",
            spec.ssh_target()
        ))
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(SuperalloyError::Config(format!(
            "ssh to `{}` failed ({}): {}",
            spec.ssh_target(),
            out.status,
            stderr.trim()
        )));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

// ============================================================================
// Ingot Staging (`--stage-only` & Pre-Launch Sync)
// ============================================================================

/// Outcome of staging the ingot (and trust file) onto one remote peer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PeerStagingStatus {
    LocalSkipped,
    AlreadyUpToDate,
    Synced,
}

/// Per-peer staging result reported by [`stage_ingot_to_peers`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerStagingReport {
    pub rank: u32,
    pub host: String,
    pub staging_addr: String,
    pub remote_ingot_path: String,
    pub remote_trust_file: Option<String>,
    /// Cached remote `$HOME` discovered during staging (reused during follower spawn).
    pub remote_home: Option<String>,
    /// Cached remote `superalloy` binary path discovered during staging (reused during launch).
    pub remote_bin: Option<String>,
    pub status: PeerStagingStatus,
}

/// Summary of staging across all remote ranks (`1..world_size`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagingReport {
    pub world_size: u32,
    pub peers: Vec<PeerStagingReport>,
}

/// Local digest and file-size inventory used to verify whether a remote peer already holds an
/// identical copy of the ingot and trust store.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LocalIngotInventory {
    is_dir: bool,
    primary_rel: String,
    primary_sha256: String,
    /// Relative paths (sorted) -> exact byte length for all files in a directory ingot (or the
    /// single packed file).
    file_sizes: BTreeMap<String, u64>,
    trust_sha256: Option<String>,
}

fn sha256_file_hex(path: &Path) -> Result<String, SuperalloyError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn collect_dir_file_sizes(
    root: &Path,
    cur: &Path,
    out: &mut BTreeMap<String, u64>,
) -> Result<(), SuperalloyError> {
    for entry in fs::read_dir(cur)? {
        let entry = entry?;
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            collect_dir_file_sizes(root, &path, out)?;
        } else if ft.is_file() {
            let rel = path.strip_prefix(root).map_err(|_| {
                SuperalloyError::Config(format!(
                    "failed stripping ingot root `{}` from `{}`",
                    root.display(),
                    path.display()
                ))
            })?;
            let rel_str = validate_safe_path(rel)?;
            out.insert(rel_str, entry.metadata()?.len());
        }
    }
    Ok(())
}

fn build_local_inventory(
    ingot_path: &Path,
    trust_file: Option<&Path>,
) -> Result<LocalIngotInventory, SuperalloyError> {
    let is_dir = ingot_path.is_dir();
    let mut file_sizes = BTreeMap::new();
    let (primary_rel, primary_sha256) = if is_dir {
        let primary = ingot_path.join("model.safetensors");
        if !primary.is_file() {
            return Err(SuperalloyError::Config(format!(
                "directory ingot `{}` is missing `model.safetensors`",
                ingot_path.display()
            )));
        }
        collect_dir_file_sizes(ingot_path, ingot_path, &mut file_sizes)?;
        ("model.safetensors".to_string(), sha256_file_hex(&primary)?)
    } else {
        if !ingot_path.is_file() {
            return Err(SuperalloyError::Config(format!(
                "ingot path `{}` does not exist",
                ingot_path.display()
            )));
        }
        let fname = ingot_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                SuperalloyError::Config(format!(
                    "invalid ingot filename `{}`",
                    ingot_path.display()
                ))
            })?;
        file_sizes.insert(fname.to_string(), fs::metadata(ingot_path)?.len());
        (fname.to_string(), sha256_file_hex(ingot_path)?)
    };

    let trust_sha256 = match trust_file {
        Some(tp) if tp.is_file() => Some(sha256_file_hex(tp)?),
        _ => None,
    };

    Ok(LocalIngotInventory {
        is_dir,
        primary_rel,
        primary_sha256,
        file_sizes,
        trust_sha256,
    })
}

/// Build the remote verification script (streamed via `sh -s` stdin) that checks:
/// 1. `model.safetensors` (or packed ingot) exact SHA-256 digest,
/// 2. `publisher.json` exact SHA-256 digest (when staged),
/// 3. every required companion & rank shard file's existence and exact byte size in batched
///    `stat` chunks (avoiding both OS `ARG_MAX` / `E2BIG` and per-file fork overhead).
fn build_remote_verify_script(
    remote_ingot_path: &str,
    remote_trust_path: Option<&str>,
    inv: &LocalIngotInventory,
) -> Result<String, SuperalloyError> {
    let primary_path = if inv.is_dir {
        format!("{}/{}", remote_ingot_path.trim_end_matches('/'), inv.primary_rel)
    } else {
        remote_ingot_path.to_string()
    };
    let primary_q = shell_quote(&primary_path);
    let mut script = String::new();
    script.push_str(&format!(
        "if [ ! -f {primary_q} ]; then printf 'MISSING_PRIMARY\\n'; exit 0; fi\n\
         p_sha=$(shasum -a 256 {primary_q} | awk '{{print $1}}')\n\
         if [ \"$p_sha\" != {} ]; then printf 'SHA_MISMATCH\\n'; exit 0; fi\n",
        shell_quote(&inv.primary_sha256)
    ));

    if let (Some(tp), Some(expected_trust_sha)) = (remote_trust_path, inv.trust_sha256.as_deref()) {
        let tp_q = shell_quote(tp);
        script.push_str(&format!(
            "if [ ! -f {tp_q} ]; then printf 'MISSING_TRUST\\n'; exit 0; fi\n\
             t_sha=$(shasum -a 256 {tp_q} | awk '{{print $1}}')\n\
             if [ \"$t_sha\" != {} ]; then printf 'TRUST_MISMATCH\\n'; exit 0; fi\n",
            shell_quote(expected_trust_sha)
        ));
    }

    if inv.is_dir {
        let companions: Vec<(&String, u64)> = inv
            .file_sizes
            .iter()
            .filter(|(rel, _)| rel.as_str() != inv.primary_rel.as_str())
            .map(|(rel, &sz)| (rel, sz))
            .collect();
        if !companions.is_empty() {
            script.push_str(
                "check_chunk() {\n\
                 expected=\"$1\"; shift\n\
                 actual=$(stat -f '%z' \"$@\" 2>/dev/null || stat -c '%s' \"$@\" 2>/dev/null) || { printf 'MISSING_FILE\\n'; exit 0; }\n\
                 if [ \"$actual\" != \"$expected\" ]; then printf 'SIZE_MISMATCH\\n'; exit 0; fi\n\
                 }\n",
            );
            let root = remote_ingot_path.trim_end_matches('/');
            for chunk in companions.chunks(128) {
                let expected = chunk
                    .iter()
                    .map(|(_, sz)| sz.to_string())
                    .collect::<Vec<_>>()
                    .join("\n");
                script.push_str("check_chunk ");
                script.push_str(&shell_quote(&expected));
                for (rel, _) in chunk {
                    let full = format!("{root}/{rel}");
                    script.push(' ');
                    script.push_str(&shell_quote(&full));
                }
                script.push('\n');
            }
        }
    }

    script.push_str("printf 'MATCH\\n'\n");
    Ok(script)
}

fn check_remote_ingot_matches(
    peer: &ResolvedPeerAddress,
    remote_ingot_path: &str,
    remote_trust_path: Option<&str>,
    inv: &LocalIngotInventory,
) -> Result<bool, SuperalloyError> {
    let script = build_remote_verify_script(remote_ingot_path, remote_trust_path, inv)?;
    // Stream the verification script over stdin (`sh -s`) rather than argv so large
    // multi-thousand-shard directory ingots never hit OS `ARG_MAX` (`E2BIG`).
    let out = ssh_capture_stdout_stdin(
        &peer.spec,
        peer.staging_ip_override,
        "sh -s",
        script.as_bytes(),
        SSH_CONNECT_TIMEOUT_SECS,
    )?;
    Ok(out.trim() == "MATCH")
}

fn rsync_path_to_peer(
    peer: &ResolvedPeerAddress,
    local_path: &Path,
    remote_path: &str,
    is_dir: bool,
    private_file_mode: bool,
) -> Result<(), SuperalloyError> {
    let local_str = validate_safe_path(local_path)?;
    let remote_str = validate_safe_path(Path::new(remote_path))?;

    // Ensure parent directory exists on remote before rsync.
    let mkdir_target = if is_dir {
        remote_str.clone()
    } else {
        Path::new(&remote_str)
            .parent()
            .and_then(|p| p.to_str())
            .filter(|p| !p.is_empty())
            .unwrap_or(".")
            .to_string()
    };
    let mkdir_cmd = if private_file_mode {
        // Only apply restrictive `umask 077` when creating a new directory; never `chmod 700` an
        // already-existing directory such as `~/.config/superalloy`. Pre-create the destination
        // file with mode `0600` (portable across macOS openrsync and GNU rsync, which reject
        // GNU-only `--chmod=F600`).
        let dir_q = shell_quote(&mkdir_target);
        let file_q = shell_quote(&remote_str);
        format!(
            "if [ ! -d {dir_q} ]; then umask 077 && mkdir -p {dir_q}; fi; \
             umask 077 && touch {file_q} && chmod 600 {file_q}"
        )
    } else {
        format!("mkdir -p {}", shell_quote(&mkdir_target))
    };
    ssh_capture_stdout(
        &peer.spec,
        peer.staging_ip_override,
        &mkdir_cmd,
        SSH_CONNECT_TIMEOUT_SECS,
    )?;

    let ssh_rsh = build_rsync_ssh_transport(peer.staging_ip_override, SSH_CONNECT_TIMEOUT_SECS);
    let src_arg = if is_dir {
        format!("{}/", local_str.trim_end_matches('/'))
    } else {
        local_str
    };
    let dst_arg = if is_dir {
        format!(
            "{}:{}/",
            peer.spec.ssh_target(),
            remote_str.trim_end_matches('/')
        )
    } else {
        format!("{}:{remote_str}", peer.spec.ssh_target())
    };

    let mut cmd = Command::new("rsync");
    cmd.arg("-a");
    if is_dir {
        cmd.arg("--delete");
    }
    if private_file_mode {
        // Preserve remote 0600 permissions rather than copying local perms (compatible with
        // macOS stock openrsync, which rejects GNU `--chmod=F600`).
        cmd.arg("--no-p");
    }
    cmd.args(["-e", &ssh_rsh, "--", &src_arg, &dst_arg]);

    let out = cmd.output().map_err(|e| {
        SuperalloyError::Config(format!(
            "failed executing rsync to `{}`: {e}",
            peer.display_staging_addr()
        ))
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(SuperalloyError::Config(format!(
            "rsync to `{}` failed ({}): {}",
            peer.display_staging_addr(),
            out.status,
            stderr.trim()
        )));
    }
    if private_file_mode {
        let chmod_cmd = format!("chmod 600 {}", shell_quote(&remote_str));
        ssh_capture_stdout(
            &peer.spec,
            peer.staging_ip_override,
            &chmod_cmd,
            SSH_CONNECT_TIMEOUT_SECS,
        )?;
    }
    Ok(())
}

/// Check and stage the ingot (including `model.safetensors`, rank shards, and `publisher.json`)
/// onto every remote peer in `peers` (ranks `1..world_size`).
///
/// Uses `rsync -a` over SSH (`BatchMode=yes`, `ConnectTimeout=10`) routed over direct TB5 `/30`
/// peer IPs when discovered, with strict path validation rejecting shell metacharacters and
/// path traversal.
pub fn stage_ingot_to_peers(
    local_ingot_path: &Path,
    local_trust_file: Option<&Path>,
    peers: &[ResolvedPeerAddress],
    world_size: u32,
) -> Result<StagingReport, SuperalloyError> {
    if peers.len() != world_size as usize {
        return Err(SuperalloyError::Config(format!(
            "--hosts count ({}) must match deployment world_size ({world_size})",
            peers.len()
        )));
    }
    let canonical_ingot = fs::canonicalize(local_ingot_path).map_err(|e| {
        SuperalloyError::Config(format!(
            "failed resolving local ingot path `{}`: {e}",
            local_ingot_path.display()
        ))
    })?;
    let validated_local_ingot = validate_safe_path(&canonical_ingot)?;
    let trust_path_buf = local_trust_file.and_then(|p| {
        if p.is_file() {
            fs::canonicalize(p).ok().or_else(|| Some(p.to_path_buf()))
        } else {
            None
        }
    });
    if let Some(ref tp) = trust_path_buf {
        let _ = validate_safe_path(tp)?;
    }

    let inv = build_local_inventory(&canonical_ingot, trust_path_buf.as_deref())?;
    let l_home = local_home_dir();
    let mut reports = Vec::with_capacity(peers.len().saturating_sub(1));

    for (rank_idx, peer) in peers.iter().enumerate().skip(1) {
        let rank = rank_idx as u32;
        if peer.spec.is_local() {
            let (r_home, r_bin) = probe_remote_env(peer);
            reports.push(PeerStagingReport {
                rank,
                host: peer.spec.ssh_target(),
                staging_addr: "localhost".to_string(),
                remote_ingot_path: validated_local_ingot.clone(),
                remote_trust_file: trust_path_buf
                    .as_ref()
                    .and_then(|p| p.to_str().map(ToOwned::to_owned)),
                remote_home: r_home,
                remote_bin: r_bin,
                status: PeerStagingStatus::LocalSkipped,
            });
            continue;
        }

        let (r_home, r_bin) = probe_remote_env(peer);
        let remote_ingot_path =
            compute_remote_path(&canonical_ingot, l_home.as_deref(), r_home.as_deref())?;
        let remote_trust_path = match &trust_path_buf {
            Some(tp) => Some(compute_remote_path(tp, l_home.as_deref(), r_home.as_deref())?),
            None => None,
        };

        let already_matches = check_remote_ingot_matches(
            peer,
            &remote_ingot_path,
            remote_trust_path.as_deref(),
            &inv,
        )?;
        let status = if already_matches {
            PeerStagingStatus::AlreadyUpToDate
        } else {
            rsync_path_to_peer(peer, &canonical_ingot, &remote_ingot_path, inv.is_dir, false)?;
            if let (Some(local_tp), Some(remote_tp)) = (&trust_path_buf, &remote_trust_path) {
                rsync_path_to_peer(peer, local_tp, remote_tp, false, true)?;
            }
            // Post-transfer integrity verification.
            let verified = check_remote_ingot_matches(
                peer,
                &remote_ingot_path,
                remote_trust_path.as_deref(),
                &inv,
            )?;
            if !verified {
                return Err(SuperalloyError::Config(format!(
                    "post-staging verification failed on peer `{}` at `{remote_ingot_path}`",
                    peer.spec.ssh_target()
                )));
            }
            PeerStagingStatus::Synced
        };

        reports.push(PeerStagingReport {
            rank,
            host: peer.spec.ssh_target(),
            staging_addr: peer.display_staging_addr(),
            remote_ingot_path,
            remote_trust_file: remote_trust_path,
            remote_home: r_home,
            remote_bin: r_bin,
            status,
        });
    }

    Ok(StagingReport {
        world_size,
        peers: reports,
    })
}

// ============================================================================
// Ephemeral & Keyed `SignedGrant` Session Authentication
// ============================================================================

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Issue a short-lived [`SignedGrant`] with `GrantScope::Serve` for exact `world_size` and
/// `allowed_ranks`.
pub fn issue_session_grant(
    signing_key: &SigningKey,
    issuer_namespace: &str,
    core_id_hex: &str,
    world_size: u32,
    allowed_ranks: Vec<RankId>,
    ttl_secs: u64,
    now_s: u64,
) -> Result<SignedGrant, SuperalloyError> {
    if ttl_secs == 0 {
        return Err(SuperalloyError::Config(
            "session grant TTL must be > 0 seconds".to_string(),
        ));
    }
    let mut nonce = [0u8; 16];
    getrandom::getrandom(&mut nonce)
        .map_err(|e| SuperalloyError::SigningKey(format!("CSPRNG failed: {e}")))?;
    let ns = if issuer_namespace.is_empty() {
        "superalloy-ephemeral"
    } else {
        issuer_namespace
    };
    let claims = GrantClaims {
        grant_id: format!("sa-session-{}", hex::encode(nonce)),
        issuer_namespace: ns.to_string(),
        core_id_hex: core_id_hex.to_string(),
        world_size,
        allowed_ranks,
        scopes: vec![GrantScope::Serve],
        issued_at_unix_s: now_s,
        expires_at_unix_s: now_s.saturating_add(ttl_secs),
    };
    SignedGrant::sign(signing_key, &claims).map_err(|e| {
        SuperalloyError::SigningKey(format!("failed to sign session grant: {e}"))
    })
}

/// Load `--controller-key` if provided, or generate an ephemeral per-session Ed25519 keypair,
/// returning `(GrantPolicy::VerifyingKey, per_rank_grants)` where `per_rank_grants[r]` is
/// scoped exclusively to `RankId(r)` with `GrantScope::Serve`.
pub fn build_session_grants(
    controller_key_path: Option<&Path>,
    issuer_namespace: &str,
    core_id_hex: &str,
    world_size: u32,
    ttl_secs: u64,
) -> Result<(GrantPolicy, Vec<SignedGrant>), SuperalloyError> {
    let signing_key = match controller_key_path {
        Some(path) => load_signing_key(path)?,
        None => generate_signing_key()?,
    };
    let now = now_unix_s();
    let mut grants = Vec::with_capacity(world_size as usize);
    for rank in 0..world_size {
        let g = issue_session_grant(
            &signing_key,
            issuer_namespace,
            core_id_hex,
            world_size,
            vec![RankId(rank)],
            ttl_secs,
            now,
        )?;
        grants.push(g);
    }
    let policy = GrantPolicy::VerifyingKey {
        key: signing_key.verifying_key(),
        required_scope: GrantScope::Serve,
    };
    Ok((policy, grants))
}

/// Write a [`SignedGrant`] JSON document to `path` with strict `0600` POSIX permissions.
pub fn write_private_grant_file(path: &Path, grant: &SignedGrant) -> Result<(), SuperalloyError> {
    let data = serde_json::to_vec(grant)?;
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    f.write_all(&data)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    drop(f);
    set_private_file_perms(path)?;
    Ok(())
}

/// Load a [`SignedGrant`] from a `0600` file path or from stdin when `path == "-"`.
pub fn load_grant_from_path_or_stdin(path: &Path) -> Result<SignedGrant, SuperalloyError> {
    if path == Path::new("-") {
        let stdin = std::io::stdin();
        let mut reader = BufReader::new(stdin.lock()).take(MAX_GRANT_BYTES as u64 + 1);
        let mut line = String::new();
        reader.read_line(&mut line).map_err(|e| {
            SuperalloyError::Config(format!("failed reading SignedGrant from stdin: {e}"))
        })?;
        if line.len() > MAX_GRANT_BYTES {
            return Err(SuperalloyError::Config(
                "SignedGrant from stdin exceeds 64 KiB limit".to_string(),
            ));
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Err(SuperalloyError::Config(
                "expected SignedGrant JSON on stdin (`--grant-file -`), got EOF".to_string(),
            ));
        }
        return serde_json::from_str(trimmed).map_err(|e| {
            SuperalloyError::Config(format!("invalid SignedGrant JSON on stdin: {e}"))
        });
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let meta = fs::metadata(path).map_err(|e| {
            SuperalloyError::Config(format!(
                "failed reading --grant-file `{}`: {e}",
                path.display()
            ))
        })?;
        let mode = meta.permissions().mode() & 0o777;
        if (mode & 0o077) != 0 {
            return Err(SuperalloyError::Config(format!(
                "refusing to load --grant-file `{}` with insecure permissions {mode:04o} (must be 0600 or 0400)",
                path.display()
            )));
        }
        if meta.len() > MAX_GRANT_BYTES as u64 {
            return Err(SuperalloyError::Config(format!(
                "--grant-file `{}` exceeds 64 KiB limit",
                path.display()
            )));
        }
    }

    let raw = fs::read_to_string(path).map_err(|e| {
        SuperalloyError::Config(format!(
            "failed reading --grant-file `{}`: {e}",
            path.display()
        ))
    })?;
    serde_json::from_str(raw.trim()).map_err(|e| {
        SuperalloyError::Config(format!(
            "invalid SignedGrant JSON in `{}`: {e}",
            path.display()
        ))
    })
}

// ============================================================================
// Deterministic Remote Follower Command Builder & RAII FollowerProcessGuard
// ============================================================================

/// Runtime options forwarded from rank 0 to every spawned follower in turnkey `--hosts` mode.
#[derive(Debug, Clone, PartialEq)]
pub struct FollowerForwardOptions {
    pub memory_limit: Option<MemoryLimit>,
    pub kv_cache_limit: KvCacheLimit,
    pub max_concurrency: Option<u32>,
    pub trust_file: Option<String>,
    pub dedicated_host: bool,
    pub verify_weights: bool,
    pub max_context_override: Option<u64>,
    pub ops_per_cb_split: u32,
    pub poison_scratch: bool,
    pub device_ordinal: u32,
    /// Contract core parameter overrides forwarded in deterministic sorted key order.
    pub core_parameters: BTreeMap<String, f32>,
}

impl Default for FollowerForwardOptions {
    fn default() -> Self {
        Self {
            memory_limit: None,
            kv_cache_limit: KvCacheLimit::Memory,
            max_concurrency: None,
            trust_file: None,
            dedicated_host: false,
            verify_weights: false,
            max_context_override: None,
            ops_per_cb_split: DEFAULT_OPS_PER_CB_SPLIT,
            poison_scratch: false,
            device_ordinal: 0,
            core_parameters: BTreeMap::new(),
        }
    }
}

/// Build the deterministic argument vector (`[bin, "run", ...]`) for a follower rank.
///
/// Strictly validates every path, host, and rendezvous address before building arguments.
/// Never places grants or key material on the command line (always uses `--grant-file -`).
pub fn build_remote_follower_args(
    remote_bin: &str,
    remote_ingot: &str,
    rank: u32,
    hosts: &[String],
    rendezvous: &str,
    opts: &FollowerForwardOptions,
) -> Result<Vec<String>, SuperalloyError> {
    let bin = validate_safe_path(Path::new(remote_bin))?;
    let ingot = validate_safe_path(Path::new(remote_ingot))?;
    let parsed_hosts = parse_hosts(hosts)?;
    let rdv: SocketAddr = rendezvous.parse().map_err(|e| {
        SuperalloyError::Config(format!(
            "invalid rendezvous address `{rendezvous}` for follower rank {rank}: {e}"
        ))
    })?;
    let hosts_joined = parsed_hosts
        .iter()
        .map(HostSpec::ssh_target)
        .collect::<Vec<_>>()
        .join(",");

    let mut argv = vec![
        bin,
        "run".to_string(),
        ingot,
        "--rank".to_string(),
        rank.to_string(),
        "--hosts".to_string(),
        hosts_joined,
        "--rendezvous".to_string(),
        rdv.to_string(),
        "--grant-file".to_string(),
        "-".to_string(),
    ];

    if let Some(mem) = opts.memory_limit {
        argv.push("--memory-limit".to_string());
        argv.push(mem.to_string());
    }
    argv.push("--kv-cache-limit".to_string());
    argv.push(opts.kv_cache_limit.to_string());
    if let Some(mc) = opts.max_concurrency {
        argv.push("--max-concurrency".to_string());
        argv.push(mc.to_string());
    }
    if let Some(ref tf) = opts.trust_file {
        let validated_tf = validate_safe_path(Path::new(tf))?;
        argv.push("--trust-file".to_string());
        argv.push(validated_tf);
    }
    if opts.dedicated_host {
        argv.push("--dedicated-host".to_string());
    }
    if opts.verify_weights {
        argv.push("--verify-weights".to_string());
    }
    if let Some(ctx) = opts.max_context_override {
        argv.push("--max-context".to_string());
        argv.push(ctx.to_string());
    }
    if opts.ops_per_cb_split != DEFAULT_OPS_PER_CB_SPLIT {
        argv.push("--cb-split".to_string());
        argv.push(opts.ops_per_cb_split.to_string());
    }
    if opts.poison_scratch {
        argv.push("--poison-scratch".to_string());
    }
    if opts.device_ordinal != 0 {
        argv.push("--device".to_string());
        argv.push(opts.device_ordinal.to_string());
    }
    for (key, val) in &opts.core_parameters {
        if key.is_empty() || key.contains('=') {
            return Err(SuperalloyError::Config(format!(
                "invalid core parameter name `{key}` for follower forwarding"
            )));
        }
        reject_unsafe_chars(key, "core parameter name", true)?;
        if !val.is_finite() {
            return Err(SuperalloyError::Config(format!(
                "core parameter `{key}` value must be finite"
            )));
        }
        argv.push("--core-parameter".to_string());
        argv.push(format!("{key}={val}"));
    }

    Ok(argv)
}

/// Format a validated follower `argv` into a POSIX-safe remote shell command string, optionally
/// recording the exact `exec`'d PID in a `0600` PID file so teardown leaves zero orphans.
pub fn build_remote_follower_shell_command(
    argv: &[String],
    pid_file: Option<&str>,
) -> Result<String, SuperalloyError> {
    if argv.is_empty() {
        return Err(SuperalloyError::Config(
            "follower command argv must not be empty".to_string(),
        ));
    }
    let quoted_argv = argv
        .iter()
        .map(|a| shell_quote(a))
        .collect::<Vec<_>>()
        .join(" ");

    match pid_file {
        Some(pf) => {
            let validated_pf = validate_safe_path(Path::new(pf))?;
            let pf_q = shell_quote(&validated_pf);
            let parent = Path::new(&validated_pf)
                .parent()
                .and_then(|p| p.to_str())
                .filter(|p| !p.is_empty())
                .unwrap_or(".");
            let parent_q = shell_quote(parent);
            Ok(format!(
                "umask 077 && mkdir -p {parent_q} && printf '%s\\n' \"$$\" > {pf_q} && exec {quoted_argv}"
            ))
        }
        None => Ok(format!("exec {quoted_argv}")),
    }
}

#[derive(Debug, Clone)]
struct RemoteCleanupTarget {
    spec: HostSpec,
    ip_override: Option<Ipv4Addr>,
    pid_file: String,
}

struct ManagedFollower {
    rank: u32,
    host: String,
    child: Child,
    /// Kept open after writing the grant JSON line so dropping delivers immediate EOF to ssh.
    stdin: Option<ChildStdin>,
    remote_cleanup: Option<RemoteCleanupTarget>,
}

/// RAII process guard owning every spawned follower process (local or remote SSH).
///
/// On [`Drop`] (normal exit, `Ctrl-C`, `SIGTERM`, or rank-0 startup error), terminates every
/// live follower cleanly (`SIGTERM`, bounded grace wait, then `SIGKILL` + `wait`) and issues a
/// targeted remote PID cleanup for any remote SSH follower that has not already exited — ensuring
/// zero orphan GPU processes on remote Mac Studios.
pub struct FollowerProcessGuard {
    followers: Vec<ManagedFollower>,
    grace_period: Duration,
}

impl Default for FollowerProcessGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl FollowerProcessGuard {
    pub fn new() -> Self {
        Self {
            followers: Vec::new(),
            grace_period: DEFAULT_FOLLOWER_GRACE,
        }
    }

    pub fn with_grace_period(grace_period: Duration) -> Self {
        Self {
            followers: Vec::new(),
            grace_period,
        }
    }

    pub fn len(&self) -> usize {
        self.followers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.followers.is_empty()
    }

    /// Register an already-spawned local child process under RAII management.
    pub fn add_local_child(&mut self, rank: u32, host: impl Into<String>, child: Child) {
        self.followers.push(ManagedFollower {
            rank,
            host: host.into(),
            child,
            stdin: None,
            remote_cleanup: None,
        });
    }

    /// Non-blocking health check verifying no spawned follower crashed immediately after launch.
    pub fn check_followers_alive(&mut self) -> Result<(), SuperalloyError> {
        for f in &mut self.followers {
            if let Ok(Some(status)) = f.child.try_wait() {
                return Err(SuperalloyError::Config(format!(
                    "follower rank {} on `{}` exited prematurely with {status}",
                    f.rank, f.host
                )));
            }
        }
        Ok(())
    }

    /// Briefly poll spawned followers over `window` (e.g. 80 ms) to catch immediate spawn,
    /// bad-host, or SSH-invocation failures before entering rendezvous; slower remote startup
    /// failures surface via rendezvous timeout.
    pub fn check_followers_alive_within(&mut self, window: Duration) -> Result<(), SuperalloyError> {
        let deadline = Instant::now() + window;
        loop {
            self.check_followers_alive()?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(());
            }
            std::thread::sleep(remaining.min(Duration::from_millis(10)));
        }
    }

    /// Spawn a follower process (either locally for loopback/local hosts or via SSH) and pipe its
    /// [`SignedGrant`] JSON over stdin (never via CLI arg or env var).
    ///
    /// Pass `cached_remote_home` from [`PeerStagingReport::remote_home`] to avoid a redundant SSH
    /// round-trip when constructing the remote PID file path.
    pub fn spawn_follower(
        &mut self,
        rank: u32,
        peer: &ResolvedPeerAddress,
        argv: &[String],
        grant: &SignedGrant,
        cached_remote_home: Option<&str>,
    ) -> Result<(), SuperalloyError> {
        let grant_json = serde_json::to_string(grant)?;
        if peer.spec.is_local() {
            let (bin, rest) = argv.split_first().ok_or_else(|| {
                SuperalloyError::Config("empty follower argv".to_string())
            })?;
            let mut child = Command::new(bin)
                .args(rest)
                .stdin(Stdio::piped())
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .spawn()
                .map_err(|e| {
                    SuperalloyError::Config(format!(
                        "failed spawning local follower rank {rank}: {e}"
                    ))
                })?;
            let mut stdin = child.stdin.take();
            if let Some(ref mut sin) = stdin {
                writeln!(sin, "{grant_json}").map_err(|e| {
                    SuperalloyError::Config(format!(
                        "failed piping SignedGrant to local follower rank {rank}: {e}"
                    ))
                })?;
                let _ = sin.flush();
            }
            self.followers.push(ManagedFollower {
                rank,
                host: peer.spec.ssh_target(),
                child,
                stdin,
                remote_cleanup: None,
            });
            return Ok(());
        }

        let mut tag = [0u8; 8];
        getrandom::getrandom(&mut tag)
            .map_err(|e| SuperalloyError::SigningKey(format!("CSPRNG failed: {e}")))?;
        let r_home = match cached_remote_home {
            Some(h) if !h.is_empty() => h.to_string(),
            _ => probe_remote_env(peer).0.unwrap_or_else(|| "/tmp".to_string()),
        };
        let pid_file = format!(
            "{}/.superalloy/run/follower-r{rank}-{}.pid",
            r_home.trim_end_matches('/'),
            hex::encode(tag)
        );
        let remote_cmd = build_remote_follower_shell_command(argv, Some(&pid_file))?;

        let mut cmd = Command::new("ssh");
        cmd.arg("-T");
        cmd.args(build_ssh_base_args(
            peer.staging_ip_override,
            SSH_CONNECT_TIMEOUT_SECS,
        ));
        cmd.arg("--");
        cmd.arg(peer.spec.ssh_target());
        cmd.arg(&remote_cmd);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());

        let mut child = cmd.spawn().map_err(|e| {
            SuperalloyError::Config(format!(
                "failed spawning SSH follower rank {rank} on `{}`: {e}",
                peer.spec.ssh_target()
            ))
        })?;
        let mut stdin = child.stdin.take();
        if let Some(ref mut sin) = stdin {
            writeln!(sin, "{grant_json}").map_err(|e| {
                SuperalloyError::Config(format!(
                    "failed piping SignedGrant over SSH to rank {rank} on `{}`: {e}",
                    peer.spec.ssh_target()
                ))
            })?;
            let _ = sin.flush();
        }
        self.followers.push(ManagedFollower {
            rank,
            host: peer.spec.ssh_target(),
            child,
            stdin,
            remote_cleanup: Some(RemoteCleanupTarget {
                spec: peer.spec.clone(),
                ip_override: peer.staging_ip_override,
                pid_file,
            }),
        });
        Ok(())
    }

    /// Cleanly terminate and reap every managed follower process.
    pub fn terminate_all(&mut self) {
        if self.followers.is_empty() {
            return;
        }
        let mut followers = std::mem::take(&mut self.followers);

        // 1. Close stdin pipes first so remote SSH channels see immediate EOF.
        for f in &mut followers {
            let _ = f.stdin.take();
        }

        // 2. For any still-running follower, trigger targeted remote PID termination and local SIGTERM.
        let mut cleanup_helpers: Vec<Child> = Vec::new();
        for f in &mut followers {
            let already_exited = matches!(f.child.try_wait(), Ok(Some(_)));
            if let Some(ref rc) = f.remote_cleanup {
                let pf_q = shell_quote(&rc.pid_file);
                let cleanup_script = if already_exited {
                    format!("rm -f {pf_q}")
                } else {
                    format!(
                        "if [ -f {pf_q} ]; then \
                            pid=$(cat {pf_q} 2>/dev/null); \
                            if [ -n \"$pid\" ]; then kill -TERM \"$pid\" 2>/dev/null || true; fi; \
                            rm -f {pf_q}; \
                         fi"
                    )
                };
                let mut ssh = Command::new("ssh");
                ssh.args(build_ssh_base_args(rc.ip_override, 3));
                ssh.arg("--")
                    .arg(rc.spec.ssh_target())
                    .arg(&cleanup_script)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                if let Ok(helper) = ssh.spawn() {
                    cleanup_helpers.push(helper);
                }
            }
            if !already_exited {
                send_sigterm(&f.child);
            }
        }

        // 3. Wait up to `grace_period` for clean exit, then escalate to SIGKILL + wait().
        let deadline = Instant::now() + self.grace_period;
        loop {
            let mut any_running = false;
            for f in &mut followers {
                if matches!(f.child.try_wait(), Ok(None)) {
                    any_running = true;
                }
            }
            if !any_running || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        for f in &mut followers {
            if matches!(f.child.try_wait(), Ok(None)) {
                let _ = f.child.kill();
            }
            let _ = f.child.wait();
        }

        // 4. Reap best-effort remote cleanup SSH helpers (bounded wait so Drop never hangs).
        let helper_deadline = Instant::now() + Duration::from_secs(2);
        for mut helper in cleanup_helpers {
            while Instant::now() < helper_deadline {
                if !matches!(helper.try_wait(), Ok(None)) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            if matches!(helper.try_wait(), Ok(None)) {
                let _ = helper.kill();
            }
            let _ = helper.wait();
        }
    }
}

impl Drop for FollowerProcessGuard {
    fn drop(&mut self) {
        self.terminate_all();
    }
}

#[cfg(unix)]
fn send_sigterm(child: &Child) {
    let pid = child.id() as libc::pid_t;
    if pid > 0 {
        unsafe {
            let _ = libc::kill(pid, libc::SIGTERM);
        }
    }
}

#[cfg(not(unix))]
fn send_sigterm(child: &Child) {
    let _ = child;
}

/// Prepared turnkey cluster launch state handed from [`prepare_turnkey_cluster_launch`] into
/// rank 0's distributed rendezvous bootstrap.
pub struct TurnkeyLaunchContext {
    pub rendezvous_addr: SocketAddr,
    pub grant_policy: GrantPolicy,
    pub rank0_grant: SignedGrant,
    pub staging_report: StagingReport,
    pub followers: FollowerProcessGuard,
}

/// Execute the full rank-0 turnkey pre-launch sequence:
/// 1. Validate `--hosts` & resolve TB5 `/30`-aware peer staging addresses.
/// 2. Auto-select `--rendezvous` if omitted (`<rank0_routable_ip>:29500`).
/// 3. Stage & verify the ingot (+ `publisher.json`) on remote peers (`1..world_size`).
/// 4. Issue per-rank short-lived [`SignedGrant`]s (`GrantScope::Serve`, TTL 300 s) using either
///    `--controller-key` or an ephemeral per-session Ed25519 keypair.
/// 5. Spawn remote follower processes under [`FollowerProcessGuard`] piping each rank's grant
///    over stdin (`--grant-file -`).
#[allow(clippy::too_many_arguments)]
pub fn prepare_turnkey_cluster_launch(
    local_ingot_path: &Path,
    local_trust_file: Option<&Path>,
    hosts: &[String],
    explicit_rendezvous: Option<&str>,
    controller_key_path: Option<&Path>,
    issuer_namespace: &str,
    core_id_hex: &str,
    world_size: u32,
    base_forward_opts: &FollowerForwardOptions,
) -> Result<TurnkeyLaunchContext, SuperalloyError> {
    let parsed_hosts = parse_hosts(hosts)?;
    if parsed_hosts.len() != world_size as usize {
        return Err(SuperalloyError::Config(format!(
            "--hosts count ({}) must match deployment world_size ({world_size})",
            parsed_hosts.len()
        )));
    }
    let local_tb5 = discover_local_tb5_links();
    let resolved_peers: Vec<ResolvedPeerAddress> = parsed_hosts
        .iter()
        .enumerate()
        .map(|(idx, spec)| {
            if idx == 0 {
                ResolvedPeerAddress {
                    spec: spec.clone(),
                    staging_ip_override: None,
                    local_tb5_ip: None,
                }
            } else {
                resolve_peer_staging_address(spec, &local_tb5)
            }
        })
        .collect();

    let rendezvous_addr =
        resolve_rendezvous_addr(explicit_rendezvous, &resolved_peers, world_size)?;
    let staging_report =
        stage_ingot_to_peers(local_ingot_path, local_trust_file, &resolved_peers, world_size)?;

    let (grant_policy, mut grants) = build_session_grants(
        controller_key_path,
        issuer_namespace,
        core_id_hex,
        world_size,
        DEFAULT_GRANT_TTL_SECS,
    )?;

    let mut guard = FollowerProcessGuard::new();
    let rdv_str = rendezvous_addr.to_string();
    for peer_rep in &staging_report.peers {
        let rank = peer_rep.rank;
        let peer = &resolved_peers[rank as usize];
        let remote_bin = match peer_rep.remote_bin.as_deref() {
            Some(b) => b.to_string(),
            None => resolve_remote_binary(peer)?,
        };
        let mut opts = base_forward_opts.clone();
        opts.trust_file = peer_rep.remote_trust_file.clone();
        let argv = build_remote_follower_args(
            &remote_bin,
            &peer_rep.remote_ingot_path,
            rank,
            hosts,
            &rdv_str,
            &opts,
        )?;
        guard.spawn_follower(
            rank,
            peer,
            &argv,
            &grants[rank as usize],
            peer_rep.remote_home.as_deref(),
        )?;
    }

    let rank0_grant = grants.swap_remove(0);
    guard.check_followers_alive_within(Duration::from_millis(80))?;

    Ok(TurnkeyLaunchContext {
        rendezvous_addr,
        grant_policy,
        rank0_grant,
        staging_report,
        followers: guard,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use superalloy_lattice::{
        RendezvousConfig, RendezvousHello, TcpRankCoordinator, WorldTopology,
    };

    #[test]
    fn host_parsing_accepts_valid_and_rejects_shell_injection() {
        let h1 = HostSpec::parse("studio-1.local").expect("plain hostname");
        assert_eq!(h1.user, None);
        assert_eq!(h1.host, "studio-1.local");
        assert_eq!(h1.ssh_target(), "studio-1.local");

        let h2 = HostSpec::parse("ops@10.200.1.2").expect("user@ipv4");
        assert_eq!(h2.user.as_deref(), Some("ops"));
        assert_eq!(h2.host, "10.200.1.2");
        assert_eq!(h2.ssh_target(), "ops@10.200.1.2");

        let h3 = HostSpec::parse("localhost").expect("localhost");
        assert!(h3.is_local());

        let h4 = HostSpec::parse("::1").expect("ipv6 loopback");
        assert!(h4.is_local());

        // Strict shell-injection, option-injection, whitespace, newline, and traversal rejection.
        let bad_inputs = [
            "",
            "host;rm -rf /",
            "host$(whoami)",
            "host`id`",
            "host|cat /etc/passwd",
            "host&echo hi",
            "host with space",
            "host\nnewline",
            "host\r\ncrlf",
            "host\ttab",
            "-oProxyCommand=sh",
            "user@-oProxyCommand=sh",
            "-user@host",
            "@host",
            "user@",
            "a@b@c",
            "../etc/passwd",
            "host..bad",
            "host'quote",
            "host\"dquote",
            "host$HOME",
            "host>out",
        ];
        for bad in bad_inputs {
            assert!(
                HostSpec::parse(bad).is_err(),
                "expected malicious/invalid host `{bad}` to be rejected"
            );
        }

        // Strict path traversal & metacharacter rejection in validate_safe_path.
        assert!(validate_safe_path(Path::new("/Users/ops/models/core")).is_ok());
        for bad_path in [
            "../escape",
            "/tmp/a/../../etc/passwd",
            "/tmp/bad;cmd",
            "/tmp/$(id)",
            "/tmp/a\nb",
            "-leading-dash",
        ] {
            assert!(
                validate_safe_path(Path::new(bad_path)).is_err(),
                "expected unsafe path `{bad_path}` to be rejected"
            );
        }
    }

    #[test]
    fn tb5_slash30_ifconfig_parsing_and_peer_matching() {
        let local_ifcfg = "\
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 192.168.1.10 netmask 0xffffff00 broadcast 192.168.1.255
\tstatus: active
en1: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 10.200.1.1 netmask 0xfffffffc broadcast 10.200.1.3
\tstatus: active
en2: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 10.200.2.1 netmask 0xfffffffc broadcast 10.200.2.3
\tstatus: active
en3: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 10.200.3.1 netmask 0xfffffffc broadcast 10.200.3.3
\tstatus: inactive
en4: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 10.200.4.1 netmask 0xfffffffc broadcast 10.200.4.3
\tstatus: active
bridge0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tmember: en4 flags=3<LEARNING,DISCOVER>
\tstatus: active
";
        let local_links = parse_tb5_slash30_links(local_ifcfg);
        assert_eq!(local_links.len(), 2, "must exclude inactive en3 and bridged en4");
        assert_eq!(local_links[0].iface, "en1");
        assert_eq!(local_links[0].local_ip, Ipv4Addr::new(10, 200, 1, 1));
        assert_eq!(local_links[0].peer_ip, Ipv4Addr::new(10, 200, 1, 2));
        assert_eq!(local_links[1].iface, "en2");
        assert_eq!(local_links[1].local_ip, Ipv4Addr::new(10, 200, 2, 1));
        assert_eq!(local_links[1].peer_ip, Ipv4Addr::new(10, 200, 2, 2));

        let remote_ifcfg = "\
en2: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 10.200.2.2 netmask 0xfffffffc broadcast 10.200.2.3
\tstatus: active
";
        let matched = match_tb5_peer_link(&local_links, remote_ifcfg).expect("match cable #2");
        assert_eq!(matched.local_ip, Ipv4Addr::new(10, 200, 2, 1));
        assert_eq!(matched.peer_ip, Ipv4Addr::new(10, 200, 2, 2));

        // Direct /30 peer IP in --hosts resolves immediately without SSH.
        let direct = resolve_peer_staging_address(
            &HostSpec::parse("ops@10.200.1.2").unwrap(),
            &local_links,
        );
        assert_eq!(direct.staging_ip_override, Some(Ipv4Addr::new(10, 200, 1, 2)));
        assert_eq!(direct.local_tb5_ip, Some(Ipv4Addr::new(10, 200, 1, 1)));

        // Auto-rendezvous selects rank 0's TB5 /30 local IP on port 29500 for TP2.
        let peers = vec![
            ResolvedPeerAddress {
                spec: HostSpec::parse("localhost").unwrap(),
                staging_ip_override: None,
                local_tb5_ip: None,
            },
            direct,
        ];
        let rdv = resolve_rendezvous_addr(None, &peers, 2).expect("auto rendezvous");
        assert_eq!(rdv, "10.200.1.1:29500".parse::<SocketAddr>().unwrap());
    }

    #[test]
    fn deterministic_remote_follower_command_construction_and_path_mapping() {
        let mut core_parameters = BTreeMap::new();
        core_parameters.insert("steering_scale".to_string(), 1.0);
        core_parameters.insert("alpha".to_string(), -0.5);
        let opts = FollowerForwardOptions {
            memory_limit: Some(MemoryLimit::Reserve(12 << 30)),
            kv_cache_limit: KvCacheLimit::Context,
            max_concurrency: Some(8),
            trust_file: Some("/Users/studio/.superalloy/publisher.json".to_string()),
            dedicated_host: true,
            verify_weights: true,
            max_context_override: Some(16_384),
            ops_per_cb_split: 128,
            poison_scratch: true,
            device_ordinal: 1,
            core_parameters,
        };
        let hosts = vec!["localhost".to_string(), "ops@studio-1.local".to_string()];
        let argv = build_remote_follower_args(
            "/Users/studio/.local/bin/superalloy",
            "/Users/studio/models/tp2-core",
            1,
            &hosts,
            "10.200.1.1:29500",
            &opts,
        )
        .expect("build follower args");

        assert_eq!(
            argv,
            vec![
                "/Users/studio/.local/bin/superalloy",
                "run",
                "/Users/studio/models/tp2-core",
                "--rank",
                "1",
                "--hosts",
                "localhost,ops@studio-1.local",
                "--rendezvous",
                "10.200.1.1:29500",
                "--grant-file",
                "-",
                "--memory-limit",
                "-12GiB",
                "--kv-cache-limit",
                "context",
                "--max-concurrency",
                "8",
                "--trust-file",
                "/Users/studio/.superalloy/publisher.json",
                "--dedicated-host",
                "--verify-weights",
                "--max-context",
                "16384",
                "--cb-split",
                "128",
                "--poison-scratch",
                "--device",
                "1",
                "--core-parameter",
                "alpha=-0.5",
                "--core-parameter",
                "steering_scale=1",
            ]
        );

        // Reject unsafe or non-finite core parameters before spawning remote followers.
        let mut bad_opts = FollowerForwardOptions::default();
        bad_opts.core_parameters.insert("bad;cmd".to_string(), 1.0);
        assert!(build_remote_follower_args(
            "/Users/studio/.local/bin/superalloy",
            "/Users/studio/models/tp2-core",
            1,
            &hosts,
            "10.200.1.1:29500",
            &bad_opts,
        )
        .is_err());

        let mut nan_opts = FollowerForwardOptions::default();
        nan_opts.core_parameters.insert("alpha".to_string(), f32::NAN);
        assert!(build_remote_follower_args(
            "/Users/studio/.local/bin/superalloy",
            "/Users/studio/models/tp2-core",
            1,
            &hosts,
            "10.200.1.1:29500",
            &nan_opts,
        )
        .is_err());

        // Single-shot combined remote HOME + binary probe parser.
        let (parsed_home, parsed_bin) = parse_remote_env_probe(
            "HOME=/Users/studio\nBIN=/Users/studio/.local/bin/superalloy\n",
        );
        assert_eq!(parsed_home.as_deref(), Some("/Users/studio"));
        assert_eq!(parsed_bin.as_deref(), Some("/Users/studio/.local/bin/superalloy"));

        let shell_cmd = build_remote_follower_shell_command(
            &argv,
            Some("/Users/studio/.superalloy/run/follower-r1.pid"),
        )
        .expect("build shell cmd");
        assert!(shell_cmd.contains("umask 077"));
        assert!(shell_cmd.contains("printf '%s\\n' \"$$\" > '/Users/studio/.superalloy/run/follower-r1.pid'"));
        assert!(shell_cmd.contains("exec '/Users/studio/.local/bin/superalloy' 'run'"));
        assert!(shell_cmd.contains("'--grant-file' '-'"));

        // Home-relative remote path mapping works across differing usernames.
        let mapped = compute_remote_path(
            Path::new("/Users/alice/models/tp2-core"),
            Some(Path::new("/Users/alice")),
            Some("/Users/studio"),
        )
        .expect("map home-relative path");
        assert_eq!(mapped, "/Users/studio/models/tp2-core");

        // Paths outside local home stay verbatim.
        let external = compute_remote_path(
            Path::new("/Volumes/FastSSD/tp2-core"),
            Some(Path::new("/Users/alice")),
            Some("/Users/studio"),
        )
        .expect("keep external volume path");
        assert_eq!(external, "/Volumes/FastSSD/tp2-core");

        // Remote binary selection validates probe stdout and fails closed on empty output.
        assert_eq!(
            select_remote_binary_from_probe("/Users/studio/.local/bin/superalloy\n").unwrap(),
            "/Users/studio/.local/bin/superalloy"
        );
        assert!(select_remote_binary_from_probe("   \n").is_err());
        assert!(select_remote_binary_from_probe("/bin/sh;rm -rf /").is_err());
    }

    #[test]
    fn ephemeral_signed_grant_verification_and_wrong_rank_or_expired_rejection() {
        let (policy, grants) = build_session_grants(
            None,
            "org-test",
            &"ab".repeat(32),
            2,
            DEFAULT_GRANT_TTL_SECS,
        )
        .expect("build ephemeral session grants");
        assert_eq!(grants.len(), 2);

        let GrantPolicy::VerifyingKey { key: vk, .. } = &policy else {
            panic!("expected GrantPolicy::VerifyingKey");
        };
        let now = now_unix_s();

        // Rank 0 grant verifies and authorizes ONLY rank 0.
        let c0 = grants[0].verify(vk, now).expect("verify rank 0 grant");
        assert_eq!(c0.world_size, 2);
        assert!(c0.allows_rank(RankId(0)));
        assert!(!c0.allows_rank(RankId(1)));
        assert!(c0.allows_scope(GrantScope::Serve));

        // Rank 1 grant verifies and authorizes ONLY rank 1.
        let c1 = grants[1].verify(vk, now).expect("verify rank 1 grant");
        assert!(c1.allows_rank(RankId(1)));
        assert!(!c1.allows_rank(RankId(0)));

        // Expired grant fails closed.
        let expired_err = grants[1]
            .verify(vk, now + DEFAULT_GRANT_TTL_SECS + 1)
            .expect_err("expired grant must fail");
        assert!(expired_err.to_string().contains("expired"), "got: {expired_err}");

        // Wrong verifying key fails closed.
        let other_key = generate_signing_key().unwrap();
        assert!(grants[1].verify(&other_key.verifying_key(), now).is_err());

        // Private 0600 file roundtrip & insecure permission rejection.
        let tmp_dir = std::env::temp_dir().join(format!(
            "superalloy_cluster_grant_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        // Explicit `--controller-key` signing path uses the loaded Ed25519 keypair.
        let ctrl_key = SigningKey::from_bytes(&[0x5Bu8; 32]);
        let ctrl_key_path = tmp_dir.join("controller.pem");
        fs::write(&ctrl_key_path, crate::trust::encode_signing_key_pem(&ctrl_key)).unwrap();
        let (keyed_policy, keyed_grants) = build_session_grants(
            Some(&ctrl_key_path),
            "org-test",
            &"cd".repeat(32),
            2,
            DEFAULT_GRANT_TTL_SECS,
        )
        .expect("build keyed session grants");
        let GrantPolicy::VerifyingKey { key: keyed_vk, .. } = &keyed_policy else {
            panic!("expected GrantPolicy::VerifyingKey");
        };
        assert_eq!(keyed_vk.to_bytes(), ctrl_key.verifying_key().to_bytes());
        assert!(keyed_grants[1].verify(keyed_vk, now).is_ok());

        let grant_path = tmp_dir.join("rank1.grant.json");
        write_private_grant_file(&grant_path, &grants[1]).expect("write 0600 grant file");
        let loaded = load_grant_from_path_or_stdin(&grant_path).expect("load 0600 grant file");
        assert_eq!(loaded, grants[1]);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&grant_path, fs::Permissions::from_mode(0o644)).unwrap();
            let perm_err = load_grant_from_path_or_stdin(&grant_path)
                .expect_err("world-readable grant file must be rejected");
            assert!(perm_err.to_string().contains("insecure permissions"));
        }
        let _ = fs::remove_dir_all(&tmp_dir);

        // Live loopback TCP rendezvous verifies GrantPolicy::VerifyingKey end-to-end:
        // Pick ports outside macOS's ephemeral range (49152..65535) so parallel tests binding `:0`
        // never race on the same port after probe drop.
        let pick_port = |offset: u16| -> SocketAddr {
            let base = 31_000u16 + ((std::process::id() as u16) % 5_000) * 2 + offset;
            for delta in 0..200u16 {
                let candidate = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), base + delta);
                if let Ok(l) = TcpListener::bind(candidate) {
                    drop(l);
                    return candidate;
                }
            }
            let probe = TcpListener::bind("127.0.0.1:0").unwrap();
            let a = probe.local_addr().unwrap();
            drop(probe);
            a
        };

        // 1) Valid per-rank grants succeed.
        let addr = pick_port(0);
        let endpoints = vec![
            superalloy_lattice::RankEndpoint {
                rank: RankId(0),
                host: "127.0.0.1".to_string(),
                port: addr.port(),
                device_ordinal: 0,
            },
            superalloy_lattice::RankEndpoint {
                rank: RankId(1),
                host: "127.0.0.1".to_string(),
                port: addr.port() + 1,
                device_ordinal: 0,
            },
        ];
        let g0 = grants[0].clone();
        let g1 = grants[1].clone();
        let p0 = policy.clone();
        let ep0 = endpoints.clone();
        let ep1 = endpoints.clone();

        let t0 = std::thread::spawn(move || {
            let topo = WorldTopology::new(2, RankId(0), ep0).unwrap();
            let hello = RendezvousHello {
                rank: 0,
                world_size: 2,
                topology_fingerprint: topo.fingerprint(),
                proposed_capacity_bytes: 1024,
                grant: Some(g0),
                rail_addrs: vec![],
                rdma_destinations: vec![],
            };
            let cfg = RendezvousConfig {
                bind_or_connect: addr,
                timeout: Duration::from_secs(5),
                grant_policy: p0,
            };
            TcpRankCoordinator::bootstrap(topo, &cfg, hello)
        });
        let t1 = std::thread::spawn(move || {
            let topo = WorldTopology::new(2, RankId(1), ep1).unwrap();
            let hello = RendezvousHello {
                rank: 1,
                world_size: 2,
                topology_fingerprint: topo.fingerprint(),
                proposed_capacity_bytes: 2048,
                grant: Some(g1),
                rail_addrs: vec![],
                rdma_destinations: vec![],
            };
            let cfg = RendezvousConfig {
                bind_or_connect: addr,
                timeout: Duration::from_secs(5),
                grant_policy: GrantPolicy::Disabled,
            };
            TcpRankCoordinator::bootstrap(topo, &cfg, hello)
        });
        assert!(t0.join().unwrap().is_ok(), "rank 0 valid grant rendezvous");
        assert!(t1.join().unwrap().is_ok(), "rank 1 valid grant rendezvous");

        // 2) Follower presenting rank 0's grant (wrong rank!) is rejected by rank 0.
        let addr2 = pick_port(1);
        let endpoints2 = vec![
            superalloy_lattice::RankEndpoint {
                rank: RankId(0),
                host: "127.0.0.1".to_string(),
                port: addr2.port(),
                device_ordinal: 0,
            },
            superalloy_lattice::RankEndpoint {
                rank: RankId(1),
                host: "127.0.0.1".to_string(),
                port: addr2.port() + 1,
                device_ordinal: 0,
            },
        ];
        let g0_for_r0 = grants[0].clone();
        let g0_wrong_for_r1 = grants[0].clone();
        let p0_2 = policy;
        let ep0_2 = endpoints2.clone();
        let ep1_2 = endpoints2;

        let t0_bad = std::thread::spawn(move || {
            let topo = WorldTopology::new(2, RankId(0), ep0_2).unwrap();
            let hello = RendezvousHello {
                rank: 0,
                world_size: 2,
                topology_fingerprint: topo.fingerprint(),
                proposed_capacity_bytes: 1024,
                grant: Some(g0_for_r0),
                rail_addrs: vec![],
                rdma_destinations: vec![],
            };
            let cfg = RendezvousConfig {
                bind_or_connect: addr2,
                timeout: Duration::from_secs(5),
                grant_policy: p0_2,
            };
            TcpRankCoordinator::bootstrap(topo, &cfg, hello)
        });
        let t1_bad = std::thread::spawn(move || {
            let topo = WorldTopology::new(2, RankId(1), ep1_2).unwrap();
            let hello = RendezvousHello {
                rank: 1,
                world_size: 2,
                topology_fingerprint: topo.fingerprint(),
                proposed_capacity_bytes: 2048,
                grant: Some(g0_wrong_for_r1),
                rail_addrs: vec![],
                rdma_destinations: vec![],
            };
            let cfg = RendezvousConfig {
                bind_or_connect: addr2,
                timeout: Duration::from_secs(5),
                grant_policy: GrantPolicy::Disabled,
            };
            TcpRankCoordinator::bootstrap(topo, &cfg, hello)
        });
        let r0_err = t0_bad
            .join()
            .unwrap()
            .err()
            .expect("wrong-rank grant must be rejected by rank 0");
        assert!(
            r0_err.to_string().contains("does not authorize rank 1"),
            "unexpected rank 0 rejection: {r0_err}"
        );
        let _ = t1_bad.join().unwrap();
    }

    #[test]
    fn follower_process_guard_terminates_and_reaps_children_on_drop() {
        let child = Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn benign local sleep child");
        let pid = child.id();

        {
            let mut guard = FollowerProcessGuard::with_grace_period(Duration::from_millis(250));
            guard.add_local_child(1, "localhost", child);
            assert_eq!(guard.len(), 1);
            assert!(guard.check_followers_alive().is_ok());
            // Guard drops here and must SIGTERM/SIGKILL + wait() the child process.
        }

        // Verify the OS process no longer exists (and was reaped, not a zombie).
        #[cfg(unix)]
        {
            let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
            assert_eq!(
                rc, -1,
                "sleep child pid {pid} must be terminated and reaped after FollowerProcessGuard::drop"
            );
            let err = std::io::Error::last_os_error();
            assert_eq!(
                err.raw_os_error(),
                Some(libc::ESRCH),
                "expected ESRCH after child reap, got {err}"
            );
        }

        // Verify `check_followers_alive_within` catches an immediately-failing child fast.
        let failing = Command::new("false")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn benign `false` child");
        let mut fail_guard = FollowerProcessGuard::with_grace_period(Duration::from_millis(100));
        fail_guard.add_local_child(1, "localhost", failing);
        let err = fail_guard
            .check_followers_alive_within(Duration::from_millis(200))
            .expect_err("immediately exiting follower must be caught within bounded check");
        assert!(err.to_string().contains("exited prematurely"), "got: {err}");
    }

    #[test]
    fn remote_verify_script_streams_over_stdin_for_large_dir_ingots() {
        let dir = std::env::temp_dir().join(format!(
            "superalloy-cluster-verify-stdin-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("weights/rank-0")).unwrap();
        fs::write(dir.join("model.safetensors"), b"primary-ingot-bytes").unwrap();
        fs::write(dir.join("publisher.json"), b"{\"namespace\":\"test\"}").unwrap();
        // Create 300 companion files (> 2 batches of 128) to exercise chunked `stat` over `sh -s` stdin.
        for i in 0..300u32 {
            fs::write(
                dir.join(format!("weights/rank-0/shard_{i:04}.safetensors")),
                vec![b'x'; (i as usize % 37) + 1],
            )
            .unwrap();
        }
        let trust_path = dir.join("publisher.json");
        let inv = build_local_inventory(&dir, Some(&trust_path)).unwrap();
        assert_eq!(inv.file_sizes.len(), 302);

        let run_sh_stdin = |script: &str| -> String {
            let mut child = Command::new("sh")
                .arg("-s")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn sh -s");
            {
                use std::io::Write;
                let mut stdin = child.stdin.take().unwrap();
                stdin.write_all(script.as_bytes()).unwrap();
            }
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "sh -s failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        };

        let dir_str = dir.to_str().unwrap();
        let trust_str = trust_path.to_str().unwrap();
        let script = build_remote_verify_script(dir_str, Some(trust_str), &inv).unwrap();
        assert_eq!(run_sh_stdin(&script), "MATCH");

        // Mutate one shard's size -> must detect SIZE_MISMATCH.
        let sample_shard = dir.join("weights/rank-0/shard_0200.safetensors");
        fs::write(&sample_shard, b"changed-size-payload-much-longer-than-original").unwrap();
        assert_eq!(run_sh_stdin(&script), "SIZE_MISMATCH");

        // Delete one shard -> must detect MISSING_FILE.
        fs::remove_file(&sample_shard).unwrap();
        assert_eq!(run_sh_stdin(&script), "MISSING_FILE");

        let _ = fs::remove_dir_all(&dir);
    }
}
