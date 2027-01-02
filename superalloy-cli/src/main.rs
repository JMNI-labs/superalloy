//! `superalloy` zero-Python Metal 4 inference CLI (`run`, `plan`, `inspect`, `sign`, `doctor`,
//! `models`, `trust`, `temper`).
//!
//! Strictly ZERO environment-variable behavior toggles — all configuration comes from explicit
//! CLI arguments or on-disk config/trust files (`~/.config/superalloy/config.toml`).

mod adapter_cmd;
mod lattice_cmd;
mod logging;
#[cfg(feature = "media-io")]
mod media_cmd;

use logging::{init_logging, LogFormat, LogLevel};

use std::fs;
use std::io::IsTerminal;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use superalloy::{
    build_ingot_inspect_report, default_cache_dir, default_trust_path, format_byte_count,
    generate_signing_key, inspect_ingot_json_with_options, inspect_unverified_claim,
    is_encrypted_signing_key_file, load_signing_key_with_passphrase, parse_public_key,
    publisher_json_entry, read_passphrase_from_file, read_passphrase_interactive, run_doctor,
    save_encrypted_signing_key_file, sign_ingot_file_with_passphrase, stage_cluster_ingot,
    validate_passphrase, DoctorReport, HubClient, HubConfig, ModelCacheManager, ModelSearchQuery,
    PeerStagingStatus, PublishedCoreEntry, SessionConfig, ServingSession, SuperalloyConfig,
    SuperalloyError, TrustManager, DEFAULT_SEARCH_LIMIT,
};
use superalloy_flux::{align_up, HostInfo, PAGE_SIZE_BYTES};
use superalloy_forge::limits::DeviceMemoryTopology;
use superalloy_forge::model::{plan_serving_capacity, ModelLoadConfig, ServingCapacityPlan};
use superalloy_forge::{
    parse_drain_on_shutdown, parse_duration, parse_pool_address, parse_size,
    EmbeddingTableRuntimeConfig, EmbeddingTableStorage, KvCacheLimit, MemoryLimit, ModelInfo,
    PolicyPreset, DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE, DEFAULT_OPS_PER_CB_SPLIT,
};
use superalloy_ingot::proto::{Allocation, ServingContract, StorageClass};
use superalloy_ingot::{InspectOptions, PublisherProfile, PublisherTrustStore, VerifiedCore};
use superalloy_temper_mgr::{BrokerConfig, TemperBroker};

const DEFAULT_DISK_CACHE_LIMIT_BYTES: u64 = 16 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CliOptionalDuration(Option<Duration>);

fn parse_cli_duration(text: &str) -> Result<CliOptionalDuration, String> {
    parse_duration(text).map(CliOptionalDuration)
}

fn parse_cli_drain_on_shutdown(text: &str) -> Result<CliOptionalDuration, String> {
    parse_drain_on_shutdown(text).map(CliOptionalDuration)
}

fn parse_served_model_name(value: &str) -> Result<String, String> {
    if value.trim().is_empty() {
        Err("served model name must not be empty".into())
    } else {
        Ok(value.to_owned())
    }
}

fn parse_scheduler_coefficient(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| "scheduler coefficient must be finite and nonnegative".into())
}

fn parse_checkpoint_extra_work_fraction(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(value_ref(v)))
        .ok_or_else(|| {
            "checkpoint extra work fraction must be finite and between zero and one".into()
        })
}

#[inline]
fn value_ref(v: &f64) -> &f64 {
    v
}

fn parse_verification_alpha(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| "adaptive verification alpha must be finite and greater than zero".into())
}

fn parse_embedding_workers(value: &str) -> Result<usize, String> {
    match value.trim() {
        "1" => Ok(1),
        "2" => Ok(2),
        "4" => Ok(4),
        "8" => Ok(8),
        "16" => Ok(16),
        "32" => Ok(32),
        "64" => Ok(64),
        _ => Err("embedding table workers must be 1, 2, 4, 8, 16, 32, or 64".into()),
    }
}

fn parse_core_parameter_arg(raw: &str) -> Result<(String, f32), String> {
    let Some((key, val_str)) = raw.split_once('=') else {
        return Err(format!(
            "expected KEY=VALUE for --core-parameter, got `{raw}`"
        ));
    };
    let key = key.trim();
    if key.is_empty() {
        return Err("core parameter name must not be empty".into());
    }
    let val_trimmed = val_str.trim();
    let val = val_trimmed.parse::<f32>().map_err(|_| {
        format!("invalid float value `{val_trimmed}` for core parameter `{key}`")
    })?;
    if !val.is_finite() {
        return Err(format!("core parameter `{key}` value must be finite"));
    }
    Ok((key.to_owned(), val))
}

#[derive(Debug, Parser)]
#[command(
    name = "superalloy",
    version = env!("SUPERALLOY_FULL_VERSION"),
    about = "Native Metal 4 inference engine for Apple Silicon (zero-Python runtime)"
)]
struct Cli {
    /// Path to TOML configuration file [default: ~/.config/superalloy/config.toml if present].
    #[arg(long, global = true, value_name = "PATH")]
    config: Option<PathBuf>,

    /// Maximum verbosity of structured log events written to stderr (`error`, `warn`, `info`, `debug`).
    #[arg(
        long,
        global = true,
        value_enum,
        value_name = "LEVEL",
        default_value = "info"
    )]
    log_level: LogLevel,

    /// Encoding for structured log lines written to stderr (`text`, `json`).
    #[arg(
        long,
        global = true,
        value_enum,
        value_name = "FORMAT",
        default_value = "text"
    )]
    log_format: LogFormat,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Serve a verified signed ingot core over HTTP / SSE / WebSocket.
    Run(RunArgs),
    /// Preview serving capacity, topology classification, and KV/concurrency sizing without booting a server.
    Plan(PlanArgs),
    /// Verify and inspect a signed ingot core's contract, deployments, and allocations.
    Inspect(InspectArgs),
    /// Sign or re-sign an ingot core with an Ed25519 private key (encrypted PEM or legacy dev key).
    Sign(SignArgs),
    /// Generate a passphrase-encrypted Ed25519 publisher signing key and print its `publisher.json` entry.
    Keygen(KeygenArgs),
    /// Encrypt a legacy plaintext key or rotate the passphrase on an encrypted Ed25519 signing key.
    KeyPassword(KeyPasswordArgs),
    /// Run Apple Silicon OS (`flux`) and Metal 4 GPU (`quench`) readiness diagnostics.
    Doctor(DoctorArgs),
    /// Inspect, verify, or garbage-collect the local `.verified` core blob cache.
    Models(ModelsArgs),
    /// Manage trusted publisher keys and revocations in `publisher.json`.
    Trust(TrustArgs),
    /// Run the shared `F_NOCACHE` NVMe prefix-cache record broker.
    #[command(visible_alias = "cache-server")]
    Temper(TemperArgs),
    /// Live Apple Silicon and serving telemetry dashboard (local Mac zero-config or multi-Mac SSH fleet).
    Pyro(PyroArgs),
    /// Multi-Mac Thunderbolt 5 fabric diagnostics and collective microbenchmarks.
    Lattice(lattice_cmd::LatticeArgs),
    /// Encode raw RGB8 frames (and optional stereo f32 PCM audio) into an H.264 + AAC MP4 via native AVAssetWriter.
    #[cfg(feature = "media-io")]
    MuxMedia(media_cmd::MuxMediaArgs),
    /// Inspect a signed dynamic weight-patching adapter core (target base identity, dirty spans, patch targets, graphs).
    InspectAdapter(adapter_cmd::InspectAdapterArgs),
}

#[derive(Debug, Args)]
struct PyroArgs {
    /// Serving metrics base URL when running zero-config on the local Mac (`"auto"` probes :8080, :8000, and listening `superalloy` ports).
    #[arg(long, default_value = superalloy_pyrometer::AUTO_METRICS_URL, value_name = "URL")]
    url: String,

    /// Optional multi-Mac fleet TOML config (`./superalloy-pyro.toml` or `~/.config/superalloy/pyro.toml` checked automatically when omitted).
    #[arg(long, value_name = "PATH")]
    config: Option<PathBuf>,

    /// Poll interval in seconds (`0.5..=10.0`).
    #[arg(long, value_name = "SECS")]
    interval: Option<f64>,

    /// Initial cluster/serving group filter.
    #[arg(long, value_name = "GROUP")]
    cluster: Option<String>,

    /// Color theme (`gruvbox`, `catppuccin`, `tokyonight`, `nord`, `dracula`).
    #[arg(long, value_name = "THEME")]
    theme: Option<String>,

    /// Starting page (`serve`, `node`, `cluster`).
    #[arg(long, value_enum)]
    page: Option<CliPyroPage>,

    /// Poll once, print snapshot, and exit.
    #[arg(long, default_value_t = false)]
    once: bool,

    /// Emit JSON snapshot (implies `--once`).
    #[arg(long, default_value_t = false)]
    json: bool,

    /// Ignore saved UI preferences.
    #[arg(long, default_value_t = false)]
    fresh: bool,

    /// Disable terminal mouse capture (preserves native text selection).
    #[arg(long, default_value_t = false)]
    no_mouse: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliPyroPage {
    Serve,
    Node,
    Cluster,
}

impl From<CliPyroPage> for superalloy_pyrometer::Page {
    fn from(page: CliPyroPage) -> Self {
        match page {
            CliPyroPage::Serve => superalloy_pyrometer::Page::Serve,
            CliPyroPage::Node => superalloy_pyrometer::Page::Node,
            CliPyroPage::Cluster => superalloy_pyrometer::Page::Cluster,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliSchedulerPolicy {
    Balanced,
    Throughput,
}

impl From<CliSchedulerPolicy> for PolicyPreset {
    fn from(v: CliSchedulerPolicy) -> Self {
        match v {
            CliSchedulerPolicy::Balanced => PolicyPreset::Balanced,
            CliSchedulerPolicy::Throughput => PolicyPreset::Throughput,
        }
    }
}

#[derive(Debug, Args)]
struct RunArgs {
    /// Path to a packed `.safetensors` ingot file or directory ingot.
    ingot_path: PathBuf,

    /// Bind host address [default: server.host, else 127.0.0.1].
    #[arg(long, value_name = "ADDR", help_heading = "Serving options")]
    host: Option<IpAddr>,

    /// Bind TCP port [default: server.port, else 8080].
    #[arg(long, value_name = "N", help_heading = "Serving options")]
    port: Option<u16>,

    /// Replace the core's serving alias advertised in `/v1/models`; the canonical model ID remains accepted.
    #[arg(
        long,
        value_name = "ALIAS",
        value_parser = parse_served_model_name,
        help_heading = "Serving options"
    )]
    served_model_name: Option<String>,

    /// Per-device UMA serving memory: occupied size (`36G`), free reserve (`-8G`), or working-set fraction (`0.8`).
    #[arg(
        long,
        allow_hyphen_values = true,
        value_name = "LIMIT",
        help_heading = "Serving options"
    )]
    memory_limit: Option<MemoryLimit>,

    /// Limit KV capacity by available memory, one context, or context times concurrency [default: memory].
    #[arg(long, value_name = "MODE", help_heading = "Serving options")]
    kv_cache_limit: Option<KvCacheLimit>,

    /// Maximum simultaneous active requests (`1..=contract.max_active`).
    #[arg(long, value_name = "N", help_heading = "Serving options")]
    max_concurrency: Option<NonZeroU32>,

    /// Verify streaming SHA-256 of every stored payload before loading GPU resources.
    #[arg(long, default_value_t = false, help_heading = "Serving options")]
    verify_weights: bool,

    /// Optional Bearer / `x-api-key` authentication token required on API routes.
    #[arg(long, value_name = "TOKEN", help_heading = "Serving options")]
    api_key: Option<String>,

    /// File containing the serving API key; overrides `[server].api_key`, including with an empty file.
    #[arg(long, value_name = "PATH", help_heading = "Serving options")]
    api_key_file: Option<PathBuf>,

    /// Additional browser Origin allowed on API routes (repeatable; e.g. `https://app.example`).
    #[arg(
        long = "allow-origin",
        action = ArgAction::Append,
        value_name = "ORIGIN",
        help_heading = "Serving options"
    )]
    allowed_origins: Vec<String>,

    /// Path to offline `publisher.json` trust store.
    #[arg(long, value_name = "PATH", help_heading = "Serving options")]
    trust_file: Option<PathBuf>,

    /// Path to `.verified` content-addressed blob & archive cache directory.
    #[arg(long, value_name = "PATH", help_heading = "Serving options")]
    cache_dir: Option<PathBuf>,

    /// Ops per Metal 4 command buffer split (`250` default from M0.4; `0` = single CB).
    #[arg(long, default_value_t = DEFAULT_OPS_PER_CB_SPLIT, help_heading = "Serving options")]
    cb_split: u32,

    /// Qualification mode: overwrite all `ScratchArena` bytes with `0x7FC0_DEAD` before every step.
    #[arg(long, default_value_t = false, help_heading = "Serving options")]
    poison_scratch: bool,

    /// Override maximum sequence context length (bounded by contract `max_sequence_tokens` and live KV pages).
    #[arg(long, value_name = "N", help_heading = "Serving options")]
    max_context: Option<u64>,

    /// Minimum cached KV tokens required per active request slot in default memory mode.
    #[arg(long, default_value_t = DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE, help_heading = "Serving options")]
    min_cached_tokens_per_active: u64,

    /// Treat this machine as a dedicated inference host (allows clamping the single-request KV floor instead of failing closed under tight UMA budgets).
    #[arg(long, default_value_t = false, help_heading = "Serving options")]
    dedicated_host: bool,

    /// Metal device ordinal (`0` = system default GPU).
    #[arg(long, value_name = "N", help_heading = "Serving options")]
    device: Option<u32>,

    /// Override a contract-declared core parameter server default (`KEY=VALUE`, repeatable; e.g. `--core-parameter steering_scale=1.0`).
    #[arg(
        long = "core-parameter",
        action = ArgAction::Append,
        value_name = "KEY=VALUE",
        value_parser = parse_core_parameter_arg,
        help_heading = "Serving options"
    )]
    core_parameter: Vec<(String, f32)>,

    /// Maximum wall-clock duration for a single HTTP request (e.g. `10m`, `300s`).
    #[arg(
        long,
        value_name = "DURATION",
        value_parser = parse_cli_duration,
        help_heading = "Serving options"
    )]
    request_timeout: Option<CliOptionalDuration>,

    /// Maximum time a request may wait in queue / for first token before returning HTTP 504 (e.g. `60s`).
    #[arg(
        long,
        value_name = "DURATION",
        value_parser = parse_cli_duration,
        help_heading = "Serving options"
    )]
    queue_timeout: Option<CliOptionalDuration>,

    /// Favor token throughput or balance it with output cadence [default: balanced].
    #[arg(long, value_enum, help_heading = "Scheduler options")]
    scheduler_policy: Option<CliSchedulerPolicy>,

    /// Value per terminal retirement in prompt-token units [default: 256].
    #[arg(
        long,
        value_name = "VALUE",
        value_parser = parse_scheduler_coefficient,
        help_heading = "Scheduler options"
    )]
    scheduler_terminal_value: Option<f64>,

    /// Terminal waiting cost in value/ms², independent of output cadence [default: 1].
    #[arg(
        long,
        value_name = "PRICE",
        value_parser = parse_scheduler_coefficient,
        help_heading = "Scheduler options"
    )]
    scheduler_terminal_age_price: Option<f64>,

    /// Extra checkpoint work as a fraction of prefill work (`0.0..=1.0`, default `0.05`; `0` disables).
    #[arg(
        long,
        value_name = "FRACTION",
        value_parser = parse_checkpoint_extra_work_fraction,
        help_heading = "Scheduler options"
    )]
    scheduler_checkpoint_extra_work_fraction: Option<f64>,

    /// Limit maximum prefill graph capacity in tokens while preserving full context window
    #[arg(long, value_name = "N", help_heading = "Scheduler options")]
    max_prefill_chunk: Option<usize>,

    /// Maximum drafts per round; `0` disables speculation at runtime [default: core setting].
    #[arg(long, value_name = "N", help_heading = "Speculation options")]
    mtp_draft_tokens: Option<usize>,

    /// Adapt verification width to acceptance estimates and execution cost [default: enabled].
    #[arg(
        long,
        overrides_with = "no_mtp_adaptive_verification",
        help_heading = "Speculation options"
    )]
    mtp_adaptive_verification: bool,

    /// Disable adaptive speculative fallback; always execute compiled speculative program when active.
    #[arg(
        long,
        overrides_with = "mtp_adaptive_verification",
        help_heading = "Speculation options"
    )]
    no_mtp_adaptive_verification: bool,

    /// Exponent on completed prefix-survival scores; `< 1.0` favors longer speculative prefixes [default: 1.0].
    #[arg(
        long,
        value_name = "ALPHA",
        value_parser = parse_verification_alpha,
        help_heading = "Speculation options"
    )]
    mtp_adaptive_verification_alpha: Option<f64>,

    /// Warm host memory for prefix checkpoints, e.g. `16G`; `0` disables [default: 0 on Apple Silicon UMA].
    #[arg(
        long,
        value_name = "SIZE",
        value_parser = parse_size,
        help_heading = "Prefix cache options"
    )]
    prefix_cache_memory: Option<u64>,

    /// Optional `F_NOCACHE` NVMe prefix-cache directory (`superalloy-temper`).
    #[arg(long, value_name = "DIR", help_heading = "Prefix cache options")]
    prefix_cache_disk: Option<PathBuf>,

    /// Disk retention limit for `--prefix-cache-disk`, e.g. `100G`; `0` disables [default: 16GiB].
    #[arg(
        long,
        value_name = "SIZE",
        value_parser = parse_size,
        help_heading = "Prefix cache options"
    )]
    prefix_cache_disk_limit: Option<u64>,

    /// Backward-compatible GiB disk budget for `--prefix-cache-disk` (prefer `--prefix-cache-disk-limit`).
    #[arg(long, value_name = "GIB", help_heading = "Prefix cache options")]
    prefix_cache_disk_limit_gib: Option<u64>,

    /// Expire host prefix-cache records since last use (`off`, `90s`, `2m`, `1h`, `1d`).
    #[arg(
        long,
        value_name = "DURATION|off",
        value_parser = parse_cli_duration,
        help_heading = "Prefix cache options"
    )]
    prefix_cache_max_age: Option<CliOptionalDuration>,

    /// Drain prefix cache on shutdown (`on` = 60s, `off`, or duration like `90s`/`2m`).
    #[arg(
        long,
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "on",
        value_name = "DURATION|on|off",
        value_parser = parse_cli_drain_on_shutdown,
        help_heading = "Prefix cache options"
    )]
    prefix_cache_drain_on_shutdown: Option<CliOptionalDuration>,

    /// Share prefix checkpoints at `unix:PATH`, plain TCP `HOST:PORT`, or TLS `tls:HOST:PORT`.
    #[arg(
        long,
        value_name = "ADDRESS",
        value_parser = parse_pool_address,
        help_heading = "Prefix cache options"
    )]
    prefix_cache_pool: Option<String>,

    /// Storage tier for auxiliary embedding tables (PLE/Engram): `disk` or `ram`.
    #[arg(long, value_name = "MODE", help_heading = "Embedding table options")]
    embedding_table_storage: Option<EmbeddingTableStorage>,

    /// Per-host RAM budget for disk-backed embedding rows, e.g. `1GiB`; `0` disables.
    #[arg(
        long,
        value_name = "SIZE",
        value_parser = parse_size,
        help_heading = "Embedding table options"
    )]
    embedding_table_cache_size: Option<u64>,

    /// Retain embedding scales in host RAM while weights remain on disk.
    #[arg(
        long,
        overrides_with = "no_embedding_table_resident_scales",
        help_heading = "Embedding table options"
    )]
    embedding_table_resident_scales: bool,

    /// Read embedding scales from disk instead of retaining them in host RAM.
    #[arg(
        long,
        overrides_with = "embedding_table_resident_scales",
        help_heading = "Embedding table options"
    )]
    no_embedding_table_resident_scales: bool,

    /// Disk gather workers per embedding table (`1`, `2`, `4`, `8`, `16`, `32`, or `64`).
    #[arg(
        long,
        value_name = "N",
        value_parser = parse_embedding_workers,
        help_heading = "Embedding table options"
    )]
    embedding_table_workers: Option<usize>,

    /// Peer hosts for multi-Mac `lattice` execution in rank order (rank 0 runs locally).
    #[arg(
        long,
        value_name = "HOST[,HOST...]",
        value_delimiter = ',',
        help_heading = "Multi-host options"
    )]
    hosts: Vec<String>,

    /// Rank zero's rendezvous address (`HOST:PORT`).
    #[arg(long, value_name = "HOST:PORT", help_heading = "Multi-host options")]
    rendezvous: Option<String>,

    /// This host's rank of a multi-host core.
    #[arg(long, value_name = "N", help_heading = "Multi-host options")]
    rank: Option<usize>,

    /// Paired `lattice` agent registry file (requires `--hosts`).
    #[arg(
        long,
        value_name = "PATH",
        requires = "hosts",
        help_heading = "Multi-host options"
    )]
    agents_file: Option<PathBuf>,

    /// Paired `lattice` controller key file (requires `--hosts`).
    #[arg(
        long,
        value_name = "PATH",
        requires = "hosts",
        help_heading = "Multi-host options"
    )]
    controller_key: Option<PathBuf>,

    /// Distribute and verify multi-host rank cores, then exit before GPU initialization.
    #[arg(long, default_value_t = false, help_heading = "Multi-host options")]
    stage_only: bool,

    /// Path to a `0600` JSON `SignedGrant` file (or `-` to read from stdin) authenticating this rank at rendezvous.
    #[arg(long, value_name = "PATH|-", help_heading = "Multi-host options")]
    grant_file: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct PlanArgs {
    /// Local ingot path (packed `.safetensors` or directory) or cached core reference.
    core: PathBuf,

    /// Per-device UMA serving memory: occupied size (`36G`), free reserve (`-8G`), or working-set fraction (`0.8`).
    #[arg(long, allow_hyphen_values = true, value_name = "LIMIT")]
    memory_limit: Option<MemoryLimit>,

    /// Limit KV capacity by available memory, one context, or context times concurrency [default: memory].
    #[arg(long, value_name = "MODE")]
    kv_cache_limit: Option<KvCacheLimit>,

    /// Maximum simultaneous active requests to plan for (`1..=contract.max_active`).
    #[arg(long, alias = "max-concurrency", value_name = "N")]
    max_active: Option<NonZeroU32>,

    /// Treat this host as an interactive workstation (shared unified memory).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "dedicated_host"
    )]
    interactive_workstation: bool,

    /// Treat this host as a dedicated inference host (unified memory reserved for serving).
    #[arg(long, default_value_t = false)]
    dedicated_host: bool,

    /// Path to offline `publisher.json` trust store.
    #[arg(long = "trust-store", alias = "trust-file", value_name = "PATH")]
    trust_store: Option<PathBuf>,

    /// Allow a development-marked core whose publisher profile is not bound to the claimed namespace.
    #[arg(long, default_value_t = false)]
    allow_untrusted_dev: bool,

    /// Emit machine-readable JSON plan output.
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct TemperArgs {
    /// Address pool name advertised in the broker handshake.
    #[arg(long, default_value = "default", value_name = "POOL")]
    name: String,

    /// NVMe disk directory backing the broker's `F_NOCACHE` prefix-cache namespaces.
    #[arg(long = "root", alias = "disk-dir", value_name = "DIR")]
    root_dir: PathBuf,

    /// Unix-domain socket path the broker listens on.
    #[arg(long, value_name = "PATH")]
    socket: PathBuf,

    /// Maximum NVMe bytes retained across broker namespaces (`16GiB`, `100G`, or bytes).
    #[arg(
        long = "disk-limit-bytes",
        alias = "max-disk-bytes",
        alias = "disk-limit",
        default_value = "16GiB",
        value_name = "SIZE",
        value_parser = parse_size
    )]
    disk_limit_bytes: u64,

    /// Graceful shutdown drain timeout in seconds.
    #[arg(long = "drain-timeout-secs", default_value_t = 30, value_name = "S")]
    drain_timeout_secs: u64,
}

#[derive(Debug, Args)]
struct InspectArgs {
    /// Path to a packed `.safetensors` ingot file or directory ingot.
    ingot_path: PathBuf,
    /// Emit machine-readable JSON inspection output.
    #[arg(long, default_value_t = false)]
    json: bool,
    /// Disable terminal styling in human-readable output.
    #[arg(long, default_value_t = false, conflicts_with = "json")]
    plain: bool,
    /// Include allocation addresses, dynamic sizing groups, and tensor descriptors.
    #[arg(long, default_value_t = false)]
    memory_map: bool,
    /// Include graph capacities, speculative widths, and binding counts.
    #[arg(long, default_value_t = false)]
    graphs: bool,
    /// Include vocab, sampling defaults, parser, vision, assets, and auxiliary table details.
    #[arg(long, default_value_t = false)]
    frontend: bool,
    /// Include every detail section (`--memory-map`, `--graphs`, `--frontend`).
    #[arg(long, default_value_t = false)]
    all: bool,
    /// Path to offline `publisher.json` trust store.
    #[arg(long)]
    trust_file: Option<PathBuf>,
    /// Read unverified claims only (skips Ed25519 signature verification).
    #[arg(long, alias = "unverified", default_value_t = false)]
    unverified_claim: bool,
}

#[derive(Debug, Args)]
struct SignArgs {
    /// Input ingot path (packed `.safetensors` or directory ingot).
    ingot_path: PathBuf,
    /// Path to Ed25519 private signing key (encrypted PEM, legacy plaintext PEM, or 64-char hex seed).
    #[arg(long)]
    key: PathBuf,
    /// File containing the passphrase for an encrypted signing key PEM.
    #[arg(long, value_name = "PATH")]
    passphrase_file: Option<PathBuf>,
    /// Output path for signed ingot (defaults to overwriting `ingot_path` atomically).
    #[arg(long)]
    output: Option<PathBuf>,
    /// Optional publisher namespace override.
    #[arg(long)]
    namespace: Option<String>,
    /// Mark signed core as a development build.
    #[arg(long)]
    development: Option<bool>,
}

#[derive(Debug, Args)]
struct KeygenArgs {
    /// Destination path for the encrypted Ed25519 private key PEM (written with mode `0600`).
    #[arg(long, value_name = "PATH")]
    output: PathBuf,
    /// Human-readable publisher display name for `publisher.json`.
    #[arg(long, value_name = "NAME")]
    publisher_name: String,
    /// Publisher namespace bound to this signing key.
    #[arg(long, value_name = "NS")]
    namespace: String,
    /// Mark the generated publisher profile as a development key.
    #[arg(long, default_value_t = false)]
    development: bool,
    /// File containing the encryption passphrase (>= 16 UTF-8 bytes); omits interactive prompt.
    #[arg(long, value_name = "PATH")]
    passphrase_file: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct KeyPasswordArgs {
    /// Path to the Ed25519 private key PEM (or legacy 64-char hex seed) to encrypt or re-key.
    #[arg(long, value_name = "PATH")]
    key: PathBuf,
    /// File containing the current passphrase when `--key` is already encrypted.
    #[arg(long, value_name = "PATH")]
    old_passphrase_file: Option<PathBuf>,
    /// File containing the new encryption passphrase (>= 16 UTF-8 bytes); omits interactive prompt.
    #[arg(long, value_name = "PATH")]
    passphrase_file: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct DoctorArgs {
    /// Emit JSON hardware report.
    #[arg(long, default_value_t = false)]
    json: bool,
    /// Metal device ordinal to probe.
    #[arg(long, default_value_t = 0)]
    device: u32,
}

#[derive(Debug, Args)]
struct ModelsArgs {
    #[command(subcommand)]
    action: ModelsAction,
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    /// List cached `.verified` model entries.
    List {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Cryptographically re-verify every cached entry against `publisher.json`.
    Verify {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        trust_file: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Garbage-collect unreferenced blobs and stale staging entries.
    Gc {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Search the Hub for published `superalloy`-tagged cores.
    #[command(visible_alias = "discover")]
    Search(ModelsSearchArgs),
    /// Download a published Superalloy ingot from Hugging Face (reuses local HF cache via APFS clonefile).
    Pull {
        /// Repository ID in `namespace/name` format (e.g. `JMNI-Labs/Model-Superalloy`).
        repo_id: String,
        /// Git revision, tag, or commit SHA.
        #[arg(long, default_value = "main", value_name = "REV")]
        revision: String,
        /// Destination directory [default: ~/.cache/superalloy/ingots/<namespace>--<name>].
        #[arg(long, short = 'o', value_name = "DIR")]
        output_dir: Option<PathBuf>,
        /// Optional Hugging Face cache root to scan for APFS CoW blob reuse [default: ~/.cache/huggingface].
        #[arg(long, value_name = "DIR")]
        hf_cache: Option<PathBuf>,
        /// Hub base URL [default: https://huggingface.co].
        #[arg(long, value_name = "URL")]
        hub_url: Option<String>,
        /// Path to a file containing a Hugging Face bearer token for private/gated repositories (never passed on curl argv)
        #[arg(long, value_name = "PATH")]
        token_file: Option<PathBuf>,
        /// Emit machine-readable JSON pull summary.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Args)]
struct ModelsSearchArgs {
    /// Case-insensitive substring filter on repository ID.
    query: Option<String>,
    /// Platform tag filter (`apple_silicon` default; `all` disables platform filtering).
    #[arg(long, default_value = "apple_silicon", value_name = "PLATFORM")]
    platform: String,
    /// Maximum number of results to return.
    #[arg(long, default_value_t = DEFAULT_SEARCH_LIMIT, value_name = "N")]
    limit: usize,
    /// Override Hub base URL.
    #[arg(long, value_name = "URL")]
    hub_url: Option<String>,
    /// Emit machine-readable JSON search results.
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct TrustArgs {
    #[command(subcommand)]
    action: TrustAction,
}

#[derive(Debug, Subcommand)]
enum TrustAction {
    /// List trusted publishers and revoked key fingerprints.
    List {
        #[arg(long)]
        trust_file: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Add a trusted Ed25519 publisher key to `publisher.json`.
    Add {
        #[arg(long)]
        name: String,
        #[arg(long)]
        namespace: String,
        /// 64-char hex Ed25519 public key or PEM string.
        #[arg(long)]
        public_key: String,
        #[arg(long, default_value_t = false)]
        development: bool,
        #[arg(long)]
        trust_file: Option<PathBuf>,
    },
    /// Revoke a 64-char SHA-256 key fingerprint in `publisher.json`.
    Revoke {
        fingerprint_hex: String,
        #[arg(long)]
        trust_file: Option<PathBuf>,
    },
}

fn load_config(path: Option<&PathBuf>) -> Result<SuperalloyConfig, SuperalloyError> {
    match path {
        Some(p) => SuperalloyConfig::load_file(p),
        None => SuperalloyConfig::load_optional_default(),
    }
}

fn resolve_api_key(
    cli_api_key: Option<&String>,
    cli_api_key_file: Option<&PathBuf>,
    file_cfg: &SuperalloyConfig,
) -> Result<Option<String>, SuperalloyError> {
    if let Some(key) = cli_api_key {
        return Ok(if key.is_empty() {
            None
        } else {
            Some(key.clone())
        });
    }
    if let Some(path) = cli_api_key_file.or(file_cfg.api_key_file.as_ref()) {
        let raw = fs::read_to_string(path).map_err(|e| {
            SuperalloyError::Config(format!(
                "failed to read --api-key-file `{}`: {e}",
                path.display()
            ))
        })?;
        let trimmed = raw.trim_end_matches(&['\r', '\n'][..]);
        return Ok(if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        });
    }
    Ok(file_cfg.api_key.clone())
}

fn resolve_run_config(
    args: &RunArgs,
    file_cfg: &SuperalloyConfig,
    trust_store: superalloy_ingot::PublisherTrustStore,
) -> Result<(SessionConfig, SocketAddr), SuperalloyError> {
    let cache_dir = args
        .cache_dir
        .clone()
        .or_else(|| file_cfg.cache_dir.clone())
        .unwrap_or_else(default_cache_dir);

    let mut cfg = SessionConfig::new(args.ingot_path.clone(), trust_store, cache_dir);
    cfg.device_ordinal = args.device.or(file_cfg.device).unwrap_or(0);
    cfg.memory_limit = args.memory_limit.or(file_cfg.memory_limit);
    cfg.kv_cache_limit = args
        .kv_cache_limit
        .or(file_cfg.kv_cache_limit)
        .unwrap_or(KvCacheLimit::Memory);
    cfg.served_model_name = args
        .served_model_name
        .clone()
        .or_else(|| file_cfg.served_model_name.clone());
    cfg.max_concurrency = args
        .max_concurrency
        .map(NonZeroU32::get)
        .or(file_cfg.max_concurrency);
    cfg.verify_weights = args.verify_weights;
    cfg.ops_per_cb_split = args.cb_split;
    cfg.poison_scratch = args.poison_scratch;
    cfg.max_context_override = args.max_context.or(file_cfg.max_context);
    cfg.min_cached_tokens_per_active = args.min_cached_tokens_per_active;
    cfg.dedicated_host = args.dedicated_host;
    cfg.request_timeout = args.request_timeout.and_then(|d| d.0);
    cfg.queue_timeout = args.queue_timeout.and_then(|d| d.0);

    cfg.scheduler_policy = args
        .scheduler_policy
        .map(PolicyPreset::from)
        .or(file_cfg.scheduler_policy)
        .unwrap_or(PolicyPreset::Balanced);
    cfg.scheduler_terminal_value = args
        .scheduler_terminal_value
        .or(file_cfg.scheduler_terminal_value);
    cfg.scheduler_terminal_age_price = args
        .scheduler_terminal_age_price
        .or(file_cfg.scheduler_terminal_age_price);
    cfg.scheduler_checkpoint_extra_work_fraction = args
        .scheduler_checkpoint_extra_work_fraction
        .or(file_cfg.scheduler_checkpoint_extra_work_fraction);
    cfg.max_prefill_chunk = args.max_prefill_chunk.or(file_cfg.max_prefill_chunk);

    cfg.mtp_draft_tokens = args.mtp_draft_tokens.or(file_cfg.mtp_draft_tokens);
    cfg.mtp_adaptive_verification = if args.mtp_adaptive_verification {
        Some(true)
    } else if args.no_mtp_adaptive_verification {
        Some(false)
    } else {
        file_cfg.mtp_adaptive_verification
    };
    cfg.mtp_adaptive_verification_alpha = args
        .mtp_adaptive_verification_alpha
        .or(file_cfg.mtp_adaptive_verification_alpha);

    cfg.prefix_cache_memory_bytes = args
        .prefix_cache_memory
        .or(file_cfg.prefix_cache_memory)
        .unwrap_or(0);
    cfg.prefix_cache_disk = args
        .prefix_cache_disk
        .clone()
        .or_else(|| file_cfg.prefix_cache_disk.clone())
        .or_else(|| file_cfg.prefix_cache_path.clone());
    cfg.prefix_cache_disk_limit_bytes = args
        .prefix_cache_disk_limit
        .or_else(|| {
            args.prefix_cache_disk_limit_gib
                .map(|g| g.saturating_mul(1024 * 1024 * 1024))
        })
        .or(file_cfg.prefix_cache_disk_limit)
        .unwrap_or(DEFAULT_DISK_CACHE_LIMIT_BYTES);
    cfg.prefix_cache_max_age = match args.prefix_cache_max_age {
        Some(CliOptionalDuration(d)) => d,
        None => file_cfg.prefix_cache_max_age.flatten(),
    };
    cfg.prefix_cache_drain_on_shutdown = match args.prefix_cache_drain_on_shutdown {
        Some(CliOptionalDuration(d)) => d,
        None => file_cfg.prefix_cache_drain_on_shutdown.flatten(),
    };
    cfg.prefix_cache_pool = args
        .prefix_cache_pool
        .clone()
        .or_else(|| file_cfg.prefix_cache_pool.clone());

    cfg.embedding_table_storage = args
        .embedding_table_storage
        .or(file_cfg.embedding_table_storage);
    cfg.embedding_table_cache_size = args
        .embedding_table_cache_size
        .or(file_cfg.embedding_table_cache_size);
    cfg.embedding_table_resident_scales = if args.embedding_table_resident_scales {
        Some(true)
    } else if args.no_embedding_table_resident_scales {
        Some(false)
    } else {
        file_cfg.embedding_table_resident_scales
    };
    cfg.embedding_table_workers = args
        .embedding_table_workers
        .or(file_cfg.embedding_table_workers);

    cfg.hosts = args.hosts.clone();
    cfg.rendezvous = args.rendezvous.clone();
    cfg.rank = args.rank;
    cfg.agents_file = args.agents_file.clone();
    cfg.controller_key = args.controller_key.clone();
    cfg.stage_only = args.stage_only;
    cfg.trust_file = Some(
        args.trust_file
            .clone()
            .or_else(|| file_cfg.trust_file.clone())
            .unwrap_or_else(default_trust_path),
    );
    cfg.grant_file = args.grant_file.clone();

    cfg.api_key = resolve_api_key(args.api_key.as_ref(), args.api_key_file.as_ref(), file_cfg)?;
    cfg.allowed_origins = args.allowed_origins.clone();

    cfg.core_parameters = file_cfg.core_parameters.clone();
    for (name, val) in &args.core_parameter {
        cfg.core_parameters.insert(name.clone(), *val);
    }

    let host = args
        .host
        .or(file_cfg.host)
        .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));
    let port = args.port.or(file_cfg.port).unwrap_or(8080);
    Ok((cfg, SocketAddr::new(host, port)))
}

fn format_startup_summary(info: &ModelInfo, addr: SocketAddr) -> String {
    let alias_display = info
        .served_model_name
        .as_deref()
        .unwrap_or("(none)");
    let mem_display = info
        .memory_limit
        .map(|m| m.to_string())
        .unwrap_or_else(|| "default".to_string());
    let total_kv_tokens = (info.total_kv_pages as u64).saturating_mul(info.page_tokens as u64);
    let adaptive_str = if info.mtp_adaptive_verification {
        "adaptive"
    } else {
        "fixed"
    };
    let cp_suffix = if info.default_core_parameters.is_empty() {
        String::new()
    } else {
        let pairs: Vec<String> = info
            .default_core_parameters
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        format!(" | core_parameters={}", pairs.join(","))
    };
    format!(
        "superalloy serving `{}` (model={}, alias={}) on http://{addr} | max_ctx={} | kv={} pages x {} tok = {} tokens (mode={}, mem={}) | spec={} (draft_tokens={}, {}) | max_concurrency={}{cp_suffix}",
        info.primary_model_id(),
        info.model_id,
        alias_display,
        info.effective_max_context,
        info.total_kv_pages,
        info.page_tokens,
        total_kv_tokens,
        info.kv_cache_limit,
        mem_display,
        info.speculative_method,
        info.draft_tokens,
        adaptive_str,
        info.max_active,
    )
}

fn heading(title: &str, plain: bool) -> String {
    if plain {
        format!("{title}:")
    } else {
        format!("=== {title} ===")
    }
}

#[derive(Debug, Clone)]
struct PlanMetadata {
    core: String,
    deployment_id: String,
    model_id: String,
    identity: String,
    device_name: String,
    topology_source: &'static str,
    physical_memory_bytes: u64,
    working_set_bytes: u64,
    memory_limit: Option<MemoryLimit>,
    memory_limit_source: &'static str,
    kv_cache_limit: KvCacheLimit,
    kv_cache_limit_source: &'static str,
    requested_max_active: u32,
    max_active_source: &'static str,
    max_sequence_tokens: u64,
    min_cached_tokens_per_active: u64,
    fixed_bytes: u64,
    embedding_host_ram_bytes: u64,
}

#[derive(Debug, Clone)]
struct PlanPreview {
    meta: PlanMetadata,
    plan: ServingCapacityPlan,
}

fn allocation_metal_bytes(alloc: &Allocation) -> u64 {
    let align = (alloc.alignment as usize).max(256);
    let len = align_up(alloc.nbytes.max(1) as usize, align);
    align_up(len, PAGE_SIZE_BYTES) as u64
}

fn embedding_runtime_config_from_file(file_cfg: &SuperalloyConfig) -> EmbeddingTableRuntimeConfig {
    let mut cfg = EmbeddingTableRuntimeConfig::default();
    if let Some(storage) = file_cfg.embedding_table_storage {
        cfg.storage = storage;
    }
    if let Some(size) = file_cfg.embedding_table_cache_size {
        cfg.cache_size_bytes = size;
    }
    if let Some(resident) = file_cfg.embedding_table_resident_scales {
        cfg.resident_scales = resident;
    }
    if let Some(workers) = file_cfg.embedding_table_workers {
        cfg.worker_threads = workers;
    }
    cfg
}

fn resolve_plan_core_path(
    core: &std::path::Path,
    file_cfg: &SuperalloyConfig,
) -> Result<PathBuf, SuperalloyError> {
    if core.exists() {
        return Ok(core.to_path_buf());
    }
    let cache_dir = file_cfg
        .cache_dir
        .clone()
        .unwrap_or_else(default_cache_dir);
    let mgr = ModelCacheManager::open(&cache_dir)?;
    let entries = mgr.list_models()?;
    let raw = core.to_string_lossy();
    let raw = raw.trim();
    let matches: Vec<_> = entries
        .into_iter()
        .filter(|entry| {
            entry.model_key == raw
                || entry.entry_id == raw
                || format!("{}/{}", entry.model_key, entry.entry_id) == raw
                || format!("{}@{}", entry.model_key, entry.entry_id) == raw
        })
        .collect();
    match matches.as_slice() {
        [one] => Ok(one.entry_dir.clone()),
        [] => Err(SuperalloyError::Config(format!(
            "core `{raw}` is neither a local ingot path nor a cached core under `{}`",
            cache_dir.display()
        ))),
        many => Err(SuperalloyError::Config(format!(
            "cached core `{raw}` is ambiguous ({} matches); pass `model_key/entry_id`",
            many.len()
        ))),
    }
}

fn open_verified_for_plan(
    core_path: &std::path::Path,
    trust_path: &std::path::Path,
    allow_untrusted_dev: bool,
) -> Result<VerifiedCore, SuperalloyError> {
    let trust_store = TrustManager::new(trust_path).load_store()?;
    match VerifiedCore::open(core_path, &trust_store) {
        Ok(verified) => Ok(verified),
        Err(first_err) if allow_untrusted_dev => {
            let claim = inspect_unverified_claim(core_path)?;
            if !claim.development {
                return Err(SuperalloyError::Config(
                    "--allow-untrusted-dev requires a core whose publisher development flag is true"
                        .to_string(),
                ));
            }
            let doc = TrustManager::new(trust_path).load_file()?;
            let mut relaxed = PublisherTrustStore::new();
            for fp_hex in &doc.revoked_fingerprints {
                let decoded = hex::decode(fp_hex).map_err(|e| {
                    SuperalloyError::Config(format!(
                        "--allow-untrusted-dev could not parse revoked fingerprint `{fp_hex}`: {e}"
                    ))
                })?;
                let fp: [u8; 32] = decoded.as_slice().try_into().map_err(|_| {
                    SuperalloyError::Config(format!(
                        "--allow-untrusted-dev revoked fingerprint `{fp_hex}` must be 32 bytes"
                    ))
                })?;
                relaxed.revoke_fingerprint(fp);
            }
            if doc
                .revoked_fingerprints
                .iter()
                .any(|fp| fp.trim().eq_ignore_ascii_case(claim.signer_fingerprint_hex.trim()))
            {
                return Err(SuperalloyError::Config(format!(
                    "--allow-untrusted-dev cannot bypass revoked publisher key {}",
                    claim.signer_fingerprint_hex
                )));
            }
            for profile in doc.publishers {
                if hex::encode(profile.fingerprint()) == claim.signer_fingerprint_hex {
                    relaxed.add_profile(PublisherProfile {
                        name: profile.name,
                        namespace: claim.namespace.clone(),
                        public_key: profile.public_key,
                        development: claim.development,
                    })?;
                }
            }
            VerifiedCore::open(core_path, &relaxed).map_err(|relaxed_err| {
                SuperalloyError::Config(format!(
                    "--allow-untrusted-dev could not verify the development core against `{}` (first error: {first_err}): {relaxed_err}",
                    trust_path.display()
                ))
            })
        }
        Err(err) => Err(err.into()),
    }
}

fn resolve_plan_topology(
    dedicated_host: bool,
    interactive_workstation: bool,
) -> DeviceMemoryTopology {
    if dedicated_host && !interactive_workstation {
        DeviceMemoryTopology::DedicatedUnified
    } else {
        DeviceMemoryTopology::InteractiveUnified
    }
}

fn build_plan_preview(
    args: &PlanArgs,
    file_cfg: &SuperalloyConfig,
    core_label: &str,
    deployment_id: &str,
    serving: &ServingContract,
    allocations: &[Allocation],
    host: &HostInfo,
    doctor: &DoctorReport,
) -> Result<PlanPreview, SuperalloyError> {
    let slab_staging_ids: std::collections::HashSet<u32> = if !serving.tiered_slabs.is_empty() {
        serving.slab_staging_allocation_ids.iter().copied().collect()
    } else {
        std::collections::HashSet::new()
    };
    let mut dynamic_specs: Vec<&Allocation> = Vec::new();
    let mut fixed_bytes: u64 = 0;
    let mut max_declared_slab_staging_bytes: u64 = 0;
    for alloc in allocations {
        if slab_staging_ids.contains(&alloc.id) {
            max_declared_slab_staging_bytes =
                max_declared_slab_staging_bytes.max(alloc.nbytes.max(1));
            continue;
        }
        if let Ok(StorageClass::Transient) = StorageClass::try_from(alloc.storage_class) {
            continue;
        }
        if alloc.sizing.is_some() {
            dynamic_specs.push(alloc);
            continue;
        }
        fixed_bytes = fixed_bytes.saturating_add(allocation_metal_bytes(alloc));
    }
    if !serving.tiered_slabs.is_empty() {
        fixed_bytes = fixed_bytes.saturating_add(
            superalloy_forge::estimate_tiered_slab_gpu_bytes(
                &serving.tiered_slabs,
                &superalloy_forge::TieredSlabConfig::default(),
                max_declared_slab_staging_bytes,
            ),
        );
    }

    let memory_limit = args.memory_limit.or(file_cfg.memory_limit);
    let kv_cache_limit = args
        .kv_cache_limit
        .or(file_cfg.kv_cache_limit)
        .unwrap_or(KvCacheLimit::Memory);
    let max_active_override = args
        .max_active
        .map(NonZeroU32::get)
        .or(file_cfg.max_concurrency);

    let memory_limit_source = if args.memory_limit.is_some() {
        "cli"
    } else if file_cfg.memory_limit.is_some() {
        "config"
    } else if serving.reserve_bytes.is_some() {
        "contract"
    } else {
        "default"
    };
    let kv_cache_limit_source = if args.kv_cache_limit.is_some() {
        "cli"
    } else if file_cfg.kv_cache_limit.is_some() {
        "config"
    } else {
        "default"
    };
    let max_active_source = if args.max_active.is_some() {
        "cli"
    } else if file_cfg.max_concurrency.is_some() {
        "config"
    } else {
        "contract"
    };
    let topology_source = if args.interactive_workstation {
        "cli-interactive"
    } else if args.dedicated_host {
        "cli-dedicated"
    } else {
        "default"
    };

    let working_set_bytes = doctor.metal_device.recommended_max_working_set_bytes;
    let topology = resolve_plan_topology(args.dedicated_host, args.interactive_workstation);
    let embedding_cfg = embedding_runtime_config_from_file(file_cfg);
    let embedding_host_ram_bytes =
        superalloy_forge::estimate_embedding_host_ram_bytes(serving, allocations, &embedding_cfg);

    let loader_cfg = ModelLoadConfig {
        device_ordinal: 0,
        memory_limit,
        kv_cache_limit,
        max_concurrency_override: max_active_override,
        max_context_override: file_cfg.max_context,
        min_cached_tokens_per_active: DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE,
        embedding_table_config: embedding_cfg,
        ..ModelLoadConfig::default()
    };

    let plan = plan_serving_capacity(
        serving,
        &dynamic_specs,
        &doctor.metal_device,
        fixed_bytes,
        embedding_host_ram_bytes,
        &loader_cfg,
        topology,
    )?;

    let requested_max_active = max_active_override.unwrap_or_else(|| {
        u32::try_from(serving.max_active.max(1)).unwrap_or(u32::MAX)
    });

    Ok(PlanPreview {
        meta: PlanMetadata {
            core: core_label.to_string(),
            deployment_id: deployment_id.to_string(),
            model_id: serving.model_id.clone(),
            identity: serving.identity.clone(),
            device_name: doctor.metal_device.name.clone(),
            topology_source,
            physical_memory_bytes: host.physical_memory_bytes,
            working_set_bytes,
            memory_limit,
            memory_limit_source,
            kv_cache_limit,
            kv_cache_limit_source,
            requested_max_active,
            max_active_source,
            max_sequence_tokens: serving.max_sequence_tokens,
            min_cached_tokens_per_active: DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE,
            fixed_bytes,
            embedding_host_ram_bytes,
        },
        plan,
    })
}

fn topology_label(topology: DeviceMemoryTopology) -> &'static str {
    match topology {
        DeviceMemoryTopology::InteractiveUnified => "interactive_unified",
        DeviceMemoryTopology::DedicatedUnified => "dedicated_unified",
    }
}

fn format_plan_text(preview: &PlanPreview) -> String {
    use std::fmt::Write as _;
    let meta = &preview.meta;
    let plan = &preview.plan;
    let sizing = &plan.sizing;
    let concurrency = &plan.concurrency;
    let state_bytes = u64::from(sizing.total_state_rows).saturating_mul(sizing.state_row_bytes);
    let total_kv_tokens = u64::from(sizing.total_kv_pages).saturating_mul(sizing.page_tokens);
    let mut out = String::new();
    let _ = writeln!(out, "Core:              {}", meta.core);
    let _ = writeln!(out, "Deployment:        {}", meta.deployment_id);
    let _ = writeln!(out, "Model ID:          {}", meta.model_id);
    let _ = writeln!(out, "Identity:          {}", meta.identity);
    let _ = writeln!(out, "Device:            {}", meta.device_name);
    let _ = writeln!(
        out,
        "Host RAM:          {} ({} bytes)",
        format_byte_count(meta.physical_memory_bytes),
        meta.physical_memory_bytes
    );
    let _ = writeln!(
        out,
        "Working set:       {} ({} bytes)",
        format_byte_count(meta.working_set_bytes),
        meta.working_set_bytes
    );
    let _ = writeln!(
        out,
        "Topology:          {} [source: {}]",
        topology_label(plan.topology),
        meta.topology_source
    );
    let memory_limit = meta
        .memory_limit
        .map(|m| m.to_string())
        .unwrap_or_else(|| "none".to_string());
    let _ = writeln!(
        out,
        "Memory limit:      {} [source: {}]",
        memory_limit, meta.memory_limit_source
    );
    let _ = writeln!(
        out,
        "KV cache limit:    {} [source: {}]",
        meta.kv_cache_limit, meta.kv_cache_limit_source
    );
    let _ = writeln!(
        out,
        "Fixed bytes:       {} ({} bytes)",
        format_byte_count(meta.fixed_bytes),
        meta.fixed_bytes
    );
    let _ = writeln!(
        out,
        "Embedding RAM:     {} ({} bytes)",
        format_byte_count(meta.embedding_host_ram_bytes),
        meta.embedding_host_ram_bytes
    );
    let _ = writeln!(
        out,
        "Available memory:  {} ({} bytes)",
        format_byte_count(plan.available_memory_bytes),
        plan.available_memory_bytes
    );
    let _ = writeln!(
        out,
        "KV budget:         {} ({} bytes)",
        format_byte_count(plan.kv_budget_bytes),
        plan.kv_budget_bytes
    );
    let _ = writeln!(
        out,
        "State rows:        {} x {} B = {} ({} bytes)",
        sizing.total_state_rows,
        sizing.state_row_bytes,
        format_byte_count(state_bytes),
        state_bytes
    );
    let _ = writeln!(
        out,
        "KV pages:          {} pages x {} tokens = {} tokens ({} B/page)",
        sizing.total_kv_pages,
        sizing.page_tokens,
        total_kv_tokens,
        sizing.page_bytes_total
    );
    let shedding = match concurrency.shed_concurrency_from {
        Some(from) => format!(
            "shed concurrency from {from} to {} to preserve the {} token context floor",
            sizing.effective_max_active, meta.min_cached_tokens_per_active
        ),
        None => format!(
            "no concurrency shedding (requested {})",
            meta.requested_max_active
        ),
    };
    let _ = writeln!(
        out,
        "Max active:        {} [source: {}; {}]",
        sizing.effective_max_active, meta.max_active_source, shedding
    );
    let _ = writeln!(
        out,
        "Effective context: {} tokens (max sequence: {})",
        sizing.effective_max_context, meta.max_sequence_tokens
    );
    out
}

fn plan_to_json(preview: &PlanPreview) -> serde_json::Value {
    let meta = &preview.meta;
    let plan = &preview.plan;
    let sizing = &plan.sizing;
    serde_json::json!({
        "core": meta.core,
        "deployment_id": meta.deployment_id,
        "model_id": meta.model_id,
        "identity": meta.identity,
        "device_name": meta.device_name,
        "topology": topology_label(plan.topology),
        "topology_source": meta.topology_source,
        "physical_memory_bytes": meta.physical_memory_bytes,
        "working_set_bytes": meta.working_set_bytes,
        "memory_limit": meta.memory_limit.map(|m| m.to_string()),
        "memory_limit_source": meta.memory_limit_source,
        "kv_cache_limit": meta.kv_cache_limit.to_string(),
        "kv_cache_limit_source": meta.kv_cache_limit_source,
        "requested_max_active": meta.requested_max_active,
        "effective_max_active": sizing.effective_max_active,
        "max_active_source": meta.max_active_source,
        "shed_concurrency_from": plan.concurrency.shed_concurrency_from,
        "state_row_bytes": sizing.state_row_bytes,
        "total_state_rows": sizing.total_state_rows,
        "kv_pages": sizing.total_kv_pages,
        "page_tokens": sizing.page_tokens,
        "effective_context_tokens": sizing.effective_max_context,
        "concurrency_context_tokens": plan.concurrency.effective_context_tokens,
        "max_sequence_tokens": meta.max_sequence_tokens,
        "min_cached_tokens_per_active": meta.min_cached_tokens_per_active,
        "fixed_bytes": meta.fixed_bytes,
        "embedding_host_ram_bytes": meta.embedding_host_ram_bytes,
        "available_memory_bytes": plan.available_memory_bytes,
        "kv_budget_bytes": plan.kv_budget_bytes,
    })
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn default_ingot_output_dir(repo_id: &str) -> PathBuf {
    home_dir()
        .join(".cache")
        .join("superalloy")
        .join("ingots")
        .join(repo_id.replace('/', "--"))
}

fn default_hf_cache_root() -> PathBuf {
    home_dir().join(".cache").join("huggingface")
}

fn format_models_search_table(entries: &[PublishedCoreEntry]) -> String {
    let headers = ["REPO ID", "PLATFORMS", "TP", "DOWNLOADS", "LIKES"];
    let rows: Vec<[String; 5]> = entries
        .iter()
        .map(|entry| {
            let platforms = if entry.supported_platforms.is_empty() {
                "-".to_string()
            } else {
                entry.supported_platforms.join(",")
            };
            let tp = if entry.available_tp_sizes.is_empty() {
                "-".to_string()
            } else {
                entry
                    .available_tp_sizes
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            };
            [
                entry.repo_id.clone(),
                platforms,
                tp,
                entry.downloads.to_string(),
                entry.likes.to_string(),
            ]
        })
        .collect();
    let mut widths = headers.map(|h| h.len());
    for row in &rows {
        for (idx, cell) in row.iter().enumerate() {
            widths[idx] = widths[idx].max(cell.len());
        }
    }
    let mut out = String::new();
    let header_cells: Vec<String> = headers
        .iter()
        .enumerate()
        .map(|(idx, h)| format!("{h:<width$}", width = widths[idx]))
        .collect();
    out.push_str(header_cells.join("  ").trim_end());
    out.push('\n');
    for row in &rows {
        let cells: Vec<String> = row
            .iter()
            .enumerate()
            .map(|(idx, cell)| format!("{cell:<width$}", width = widths[idx]))
            .collect();
        out.push_str(cells.join("  ").trim_end());
        out.push('\n');
    }
    out
}

fn format_temper_banner(config: &BrokerConfig) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out, "superalloy temper cache broker");
    let _ = writeln!(out, "  pool:          {}", config.pool_name);
    let _ = writeln!(out, "  socket:        {}", config.socket_path.display());
    let _ = writeln!(out, "  NVMe disk dir: {}", config.root_dir.display());
    let _ = writeln!(
        out,
        "  disk cap:      {} bytes ({})",
        config.disk_limit_bytes,
        format_byte_count(config.disk_limit_bytes)
    );
    let _ = writeln!(
        out,
        "  drain timeout: {}s",
        config.shutdown_drain_timeout.as_secs()
    );
    let _ = writeln!(out, "  F_NOCACHE:     enabled (direct NVMe I/O)");
    out
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    // Raise macOS soft RLIMIT_NOFILE (default 256 in Terminal) so directory ingots with
    // 1,500+ companion safetensors files open cleanly even when launched via llama-swap.
    let _ = superalloy::raise_nofile_limit(65_536);
    let cli = Cli::parse();
    // Interactive Pyro TUI owns the full screen; skip stderr logging so log
    // lines never corrupt the Ratatui terminal.
    let is_interactive_pyro = match &cli.command {
        Command::Pyro(args) => !args.once && !args.json,
        _ => false,
    };
    if !is_interactive_pyro {
        init_logging(cli.log_level, cli.log_format);
    }
    match dispatch(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

async fn dispatch(cli: Cli) -> Result<(), SuperalloyError> {
    if let Command::Pyro(args) = cli.command {
        let opts = superalloy_pyrometer::TopOptions {
            config_path: args.config.or(cli.config),
            metrics_url: args.url,
            interval: args.interval,
            cluster: args.cluster,
            theme: args.theme,
            initial_page: args.page.map(Into::into),
            once: args.once,
            json: args.json,
            fresh: args.fresh,
            no_mouse: args.no_mouse,
        };
        if opts.once || opts.json {
            let out = superalloy_pyrometer::run_once(opts)
                .map_err(|err| SuperalloyError::Config(err.to_string()))?;
            print!("{out}");
        } else {
            superalloy_pyrometer::run_tui(opts)
                .map_err(|err| SuperalloyError::Config(err.to_string()))?;
        }
        return Ok(());
    }
    let file_cfg = load_config(cli.config.as_ref())?;
    match cli.command {
        Command::Run(args) => {
            let trust_path = args
                .trust_file
                .clone()
                .or_else(|| file_cfg.trust_file.clone())
                .unwrap_or_else(default_trust_path);
            let trust_store = TrustManager::new(trust_path).load_store()?;
            let (cfg, addr) = resolve_run_config(&args, &file_cfg, trust_store)?;

            if cfg.stage_only {
                let report = stage_cluster_ingot(&cfg)?;
                for peer in &report.peers {
                    let status_label = match peer.status {
                        PeerStagingStatus::LocalSkipped => "local",
                        PeerStagingStatus::AlreadyUpToDate => "up-to-date",
                        PeerStagingStatus::Synced => "synced",
                    };
                    eprintln!(
                        "superalloy stage rank {}/{}: {} via {} -> {} [{}]",
                        peer.rank,
                        report.world_size,
                        peer.host,
                        peer.staging_addr,
                        peer.remote_ingot_path,
                        status_label
                    );
                }
                return Ok(());
            }

            let session = ServingSession::start(cfg)?;
            if session.engine().is_follower() {
                eprintln!(
                    "superalloy follower rank {}/{} ready for `{}` (waiting on rank 0 control stream)",
                    session.engine().local_rank(),
                    session.engine().world_size(),
                    session.engine().info.primary_model_id(),
                );
            } else {
                eprintln!("{}", format_startup_summary(&session.engine().info, addr));
            }
            session.serve(addr).await?;
            Ok(())
        }
        Command::Plan(args) => {
            let core_path = resolve_plan_core_path(&args.core, &file_cfg)?;
            let trust_path = args
                .trust_store
                .clone()
                .or_else(|| file_cfg.trust_file.clone())
                .unwrap_or_else(default_trust_path);
            let verified =
                open_verified_for_plan(&core_path, &trust_path, args.allow_untrusted_dev)?;
            let dep = verified.deployments.first().ok_or_else(|| {
                SuperalloyError::Config("ingot contains zero deployments".to_string())
            })?;
            let serving = dep.deployment.contract.as_ref().ok_or_else(|| {
                SuperalloyError::Config(format!(
                    "deployment `{}` missing ServingContract",
                    dep.deployment.deployment_id
                ))
            })?;
            let rank = dep
                .ranks
                .iter()
                .find(|rank| rank.rank == 0)
                .or_else(|| dep.ranks.first())
                .ok_or_else(|| {
                    SuperalloyError::Config("deployment contains zero rank bodies".to_string())
                })?;
            let host = HostInfo::probe()?;
            let doctor = run_doctor(0)?;
            let core_label = core_path.display().to_string();
            let preview = build_plan_preview(
                &args,
                &file_cfg,
                &core_label,
                &dep.deployment.deployment_id,
                serving,
                &rank.allocations,
                &host,
                &doctor,
            )?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&plan_to_json(&preview))?);
            } else {
                print!("{}", format_plan_text(&preview));
            }
            Ok(())
        }
        Command::Inspect(args) => {
            if args.unverified_claim {
                let claim = inspect_unverified_claim(&args.ingot_path)?;
                if args.json {
                    println!("{}", serde_json::to_string_pretty(&claim)?);
                } else {
                    println!("Model:      {}", claim.model_identity);
                    println!("Namespace:  {}", claim.namespace);
                    println!("Hardware:   {}", claim.hardware_identity);
                    println!("Core ID:    {}", claim.core_id_hex);
                    println!("Signer FP:  {}", claim.signer_fingerprint_hex);
                    println!("Verified:   false (unverified claim only)");
                }
                return Ok(());
            }

            let options = InspectOptions {
                memory_map: args.memory_map,
                graphs: args.graphs,
                frontend: args.frontend,
                all: args.all,
            };
            let trust_path = args
                .trust_file
                .or_else(|| file_cfg.trust_file.clone())
                .unwrap_or_else(default_trust_path);
            let trust_store = TrustManager::new(trust_path).load_store()?;
            if args.json {
                let json_out =
                    inspect_ingot_json_with_options(&args.ingot_path, &trust_store, options)?;
                println!("{json_out}");
                return Ok(());
            }

            let report = build_ingot_inspect_report(&args.ingot_path, &trust_store, options)?;
            let plain = args.plain;
            println!("Verified:   {}", report.verified);
            println!("Form:       {}", report.container_form);
            println!("Model:      {}", report.claim.model_identity);
            println!("Namespace:  {}", report.claim.namespace);
            println!("Hardware:   {}", report.claim.hardware_identity);
            println!("Core ID:    {}", report.claim.core_id_hex);
            println!("Deployments ({}):", report.deployments.len());
            for d in &report.deployments {
                println!(
                    "  - {} (tp={}, max_active={}, max_seq={}, page_tokens={}, T={}, spec={}/{})",
                    d.deployment_id,
                    d.tensor_parallel,
                    d.max_active,
                    d.max_sequence_tokens,
                    d.page_tokens,
                    d.resolved_completion_token_capacity,
                    d.speculative.method,
                    d.speculative.draft_tokens,
                );

                if options.include_memory_map() {
                    println!("  {}", heading("Memory Map", plain));
                    for r in &d.ranks {
                        println!(
                            "    Rank {}: {} allocations, {} initializers, {} executables",
                            r.rank,
                            r.allocation_count,
                            r.initializer_count,
                            r.executable_resource_count
                        );
                        for (cls, bytes) in &r.bytes_by_storage_class {
                            println!("      class {cls}: {bytes} B");
                        }
                        if let Some(allocs) = &r.allocations {
                            for a in allocs {
                                if let Some(dg) = &a.dynamic_group {
                                    println!(
                                        "      [id={}] {} ({}, dynamic={} unit={}B max={})",
                                        a.id,
                                        a.name,
                                        a.storage_class,
                                        dg,
                                        a.dynamic_unit_bytes.unwrap_or(0),
                                        a.dynamic_maximum.unwrap_or(0)
                                    );
                                } else {
                                    println!(
                                        "      [id={}] {} ({}, {} B, align={}, relocs={}, inits={})",
                                        a.id,
                                        a.name,
                                        a.storage_class,
                                        a.nbytes,
                                        a.alignment,
                                        a.relocation_count,
                                        a.initializer_count
                                    );
                                }
                            }
                        }
                    }
                    if let Some(tensors) = &d.tensors {
                        println!("    Tensors ({}):", tensors.len());
                        for t in tensors {
                            println!(
                                "      [id={}] {} dtype={} dims={:?} alloc={} off={} scales={}",
                                t.id,
                                t.name,
                                t.dtype,
                                t.dimensions,
                                t.data_allocation_id,
                                t.data_byte_offset,
                                t.has_scale_plane
                            );
                        }
                    }
                }

                if options.include_graphs() {
                    if let Some(graphs) = &d.graphs {
                        println!("  {}", heading("Graphs", plain));
                        for g in graphs {
                            println!(
                                "    - {} kind={} batch={} tok={} prefill={} packed={} draft={:?} verify={:?} inputs={} bindings={}",
                                g.name,
                                g.kind,
                                g.batch_capacity,
                                g.token_capacity,
                                g.prefill_capacity,
                                g.packed_token_capacity,
                                g.draft_tokens,
                                g.verify_tokens,
                                g.input_count,
                                g.arg_binding_count
                            );
                        }
                    }
                }

                if options.include_frontend() {
                    if let Some(fe) = &d.frontend {
                        println!("  {}", heading("Frontend", plain));
                        if let Some(v) = &fe.vocab {
                            println!(
                                "    Vocab:      {} (input={}, eos={:?})",
                                v.vocabulary, v.input_vocabulary, v.eos_token_ids
                            );
                        }
                        if let Some(s) = &fe.sampling_defaults {
                            println!(
                                "    Sampling:   temp={} top_k={} top_p={} min_p={} rep={}",
                                s.temperature, s.top_k, s.top_p, s.min_p, s.repetition_penalty
                            );
                        }
                        if let Some(vis) = &fe.vision {
                            println!(
                                "    Vision:     enabled={} max_images={} slots={}",
                                vis.is_vision_enabled(),
                                vis.max_images,
                                vis.feature_slots
                            );
                        }
                        if let Some(fc) = &fe.frontend_contract {
                            println!(
                                "    Parsers:    tools={} reasoning={} assistant_marker={:?}",
                                fc.tools.is_some(),
                                fc.reasoning.is_some(),
                                fc.assistant_marker
                            );
                        }
                        if !fe.embedding_tables.is_empty() {
                            println!("    Embedding tables ({}):", fe.embedding_tables.len());
                            for et in &fe.embedding_tables {
                                let shard = if et.shard_filename.is_empty() {
                                    "-"
                                } else {
                                    et.shard_filename.as_str()
                                };
                                println!(
                                    "      [id={}] {} rows={} width={} row_bytes={} scale_row_bytes={} scale_block={} ngram_order={} heads={} shard={}",
                                    et.id,
                                    et.name,
                                    et.rows,
                                    et.embedding_width,
                                    et.row_bytes,
                                    et.scale_row_bytes,
                                    et.scale_block,
                                    et.ngram_max_order,
                                    et.head_vocab_sizes.len(),
                                    shard
                                );
                            }
                        }
                        if !fe.asset_names.is_empty() {
                            println!("    Assets:     {}", fe.asset_names.join(", "));
                        }
                    }
                }
            }
            Ok(())
        }
        Command::Sign(args) => {
            let output = args.output.unwrap_or_else(|| args.ingot_path.clone());
            let pass_buf = if let Some(ref pf) = args.passphrase_file {
                Some(read_passphrase_from_file(pf)?)
            } else if is_encrypted_signing_key_file(&args.key)? {
                Some(read_passphrase_interactive("Passphrase for signing key: ")?)
            } else {
                None
            };
            let (fp, is_legacy) = sign_ingot_file_with_passphrase(
                &args.ingot_path,
                &args.key,
                pass_buf.as_deref().map(String::as_str),
                &output,
                args.namespace.as_deref(),
                args.development,
            )?;
            if is_legacy {
                eprintln!(
                    "warning: signed with an unencrypted legacy plaintext key; encrypt it with `superalloy key-password --key {}`",
                    args.key.display()
                );
            }
            println!(
                "Signed `{}` -> `{}` (signer fingerprint: {fp})",
                args.ingot_path.display(),
                output.display()
            );
            Ok(())
        }
        Command::Keygen(args) => {
            if args.publisher_name.trim().is_empty() {
                return Err(SuperalloyError::Config(
                    "--publisher-name must not be empty".to_string(),
                ));
            }
            if args.namespace.trim().is_empty() {
                return Err(SuperalloyError::Config(
                    "--namespace must not be empty".to_string(),
                ));
            }
            let pass = if let Some(ref pf) = args.passphrase_file {
                read_passphrase_from_file(pf)?
            } else {
                let p1 = read_passphrase_interactive("Enter new passphrase (>= 16 bytes): ")?;
                if std::io::stdin().is_terminal() {
                    let p2 = read_passphrase_interactive("Confirm passphrase: ")?;
                    if p1.as_str() != p2.as_str() {
                        return Err(SuperalloyError::SigningKey(
                            "passphrases do not match".to_string(),
                        ));
                    }
                }
                p1
            };
            validate_passphrase(pass.as_str())?;
            let key = generate_signing_key()?;
            save_encrypted_signing_key_file(&args.output, &key, pass.as_str())?;
            let vk = key.verifying_key();
            let pub_hex = hex::encode(vk.to_bytes());
            let fp_hex = hex::encode(superalloy_ingot::key_fingerprint(&vk));
            let entry = publisher_json_entry(
                &args.publisher_name,
                &args.namespace,
                &vk,
                args.development,
            );
            println!("Encrypted signing key saved to `{}` (mode 0600)", args.output.display());
            println!("Public key (hex):   {pub_hex}");
            println!("SHA-256 fingerprint: {fp_hex}");
            println!("publisher.json entry:");
            println!("{}", serde_json::to_string_pretty(&entry)?);
            Ok(())
        }
        Command::KeyPassword(args) => {
            let encrypted = is_encrypted_signing_key_file(&args.key)?;
            let old_pass = if let Some(ref opf) = args.old_passphrase_file {
                Some(read_passphrase_from_file(opf)?)
            } else if encrypted {
                Some(read_passphrase_interactive("Current passphrase: ")?)
            } else {
                None
            };
            let (key, was_legacy) = load_signing_key_with_passphrase(
                &args.key,
                old_pass.as_deref().map(String::as_str),
            )?;
            let new_pass = if let Some(ref npf) = args.passphrase_file {
                read_passphrase_from_file(npf)?
            } else {
                let p1 = read_passphrase_interactive("Enter new passphrase (>= 16 bytes): ")?;
                if std::io::stdin().is_terminal() {
                    let p2 = read_passphrase_interactive("Confirm new passphrase: ")?;
                    if p1.as_str() != p2.as_str() {
                        return Err(SuperalloyError::SigningKey(
                            "passphrases do not match".to_string(),
                        ));
                    }
                }
                p1
            };
            validate_passphrase(new_pass.as_str())?;
            save_encrypted_signing_key_file(&args.key, &key, new_pass.as_str())?;
            let fp_hex = hex::encode(superalloy_ingot::key_fingerprint(&key.verifying_key()));
            if was_legacy {
                println!(
                    "Encrypted legacy plaintext key `{}` (mode 0600, fingerprint: {fp_hex})",
                    args.key.display()
                );
            } else {
                println!(
                    "Updated passphrase for `{}` (mode 0600, fingerprint: {fp_hex})",
                    args.key.display()
                );
            }
            Ok(())
        }
        Command::Doctor(args) => {
            let report = run_doctor(args.device)?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("Superalloy Hardware Doctor");
                println!("  Ready:              {}", report.ready);
                println!("  macOS Build:        {}", report.host.macos_build);
                println!("  CPU Logical Cores:  {}", report.host.cpu_logical_cores);
                println!(
                    "  Physical Memory:    {:.2} GiB",
                    (report.host.physical_memory_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
                );
                println!("  16 KiB Page Size:   {}", report.page_size_16k_verified);
                println!(
                    "  Metal Device [{}]:   {}",
                    report.device_ordinal, report.metal_device.name
                );
                println!("  Metal 4 Supported:  {}", report.metal_device.supports_metal4);
                println!(
                    "  Apple10 NAX:        {}",
                    report.metal_device.supports_apple10_nax
                );
                println!(
                    "  Working Set Max:    {:.2} GiB",
                    (report.metal_device.recommended_max_working_set_bytes as f64)
                        / (1024.0 * 1024.0 * 1024.0)
                );
                println!(
                    "  Timestamp Freq:     {} Hz",
                    report.metal_device.timestamp_frequency_hz
                );
                for note in &report.notes {
                    println!("  Note:               {note}");
                }
            }
            Ok(())
        }
        Command::Models(args) => match args.action {
            ModelsAction::List { cache_dir, json } => {
                let dir = cache_dir
                    .or_else(|| file_cfg.cache_dir.clone())
                    .unwrap_or_else(default_cache_dir);
                let mgr = ModelCacheManager::open(dir)?;
                let entries = mgr.list_models()?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&entries)?);
                } else if entries.is_empty() {
                    println!("No cached models.");
                } else {
                    for e in entries {
                        println!(
                            "{}/{}  verified={}  core_id={}",
                            e.model_key,
                            e.entry_id,
                            e.verified_marker_present,
                            e.core_id_hex.as_deref().unwrap_or("-")
                        );
                    }
                }
                Ok(())
            }
            ModelsAction::Verify {
                cache_dir,
                trust_file,
                json,
            } => {
                let dir = cache_dir
                    .or_else(|| file_cfg.cache_dir.clone())
                    .unwrap_or_else(default_cache_dir);
                let trust_path = trust_file
                    .or_else(|| file_cfg.trust_file.clone())
                    .unwrap_or_else(default_trust_path);
                let trust = TrustManager::new(trust_path).load_store()?;
                let mgr = ModelCacheManager::open(dir)?;
                let results = mgr.verify_all(&trust)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&results)?);
                } else {
                    for r in &results {
                        if r.ok {
                            println!("OK   {}/{}", r.model_key, r.entry_id);
                        } else {
                            println!(
                                "FAIL {}/{}: {}",
                                r.model_key,
                                r.entry_id,
                                r.error.as_deref().unwrap_or("unknown error")
                            );
                        }
                    }
                }
                Ok(())
            }
            ModelsAction::Gc { cache_dir, json } => {
                let dir = cache_dir
                    .or_else(|| file_cfg.cache_dir.clone())
                    .unwrap_or_else(default_cache_dir);
                let mgr = ModelCacheManager::open(dir)?;
                let report = mgr.gc()?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else {
                    println!(
                        "GC complete: removed {} blobs, {} staging entries, reclaimed {} bytes",
                        report.removed_blobs,
                        report.removed_staging_entries,
                        report.reclaimed_bytes
                    );
                }
                Ok(())
            }
            ModelsAction::Search(args) => {
                let mut hub_cfg = HubConfig::default();
                if let Some(url) = args.hub_url {
                    hub_cfg.base_url = url;
                }
                let client = HubClient::new(hub_cfg);
                let platform = args.platform.trim();
                let platform = if platform.eq_ignore_ascii_case("all") {
                    None
                } else {
                    Some(platform.to_ascii_lowercase())
                };
                let query = ModelSearchQuery {
                    query: args
                        .query
                        .map(|q| q.trim().to_string())
                        .filter(|q| !q.is_empty()),
                    platform,
                    limit: args.limit,
                };
                let entries = client.search_published_cores(&query)?;
                if args.json {
                    println!("{}", serde_json::to_string_pretty(&entries)?);
                } else if entries.is_empty() {
                    println!("No published cores matched.");
                } else {
                    print!("{}", format_models_search_table(&entries));
                }
                Ok(())
            }
            ModelsAction::Pull {
                repo_id,
                revision,
                output_dir,
                hf_cache,
                hub_url,
                token_file,
                json,
            } => {
                let mut hub_cfg = HubConfig::default();
                if let Some(url) = hub_url {
                    hub_cfg.base_url = url;
                }
                if let Some(path) = token_file {
                    let raw = std::fs::read_to_string(&path).map_err(|e| {
                        SuperalloyError::Config(format!(
                            "failed to read token file {}: {e}",
                            path.display()
                        ))
                    })?;
                    let token = raw.trim();
                    if token.is_empty() {
                        return Err(SuperalloyError::Config(format!(
                            "token file {} is empty or whitespace-only",
                            path.display()
                        )));
                    }
                    hub_cfg.auth_token = Some(token.to_string());
                }
                let client = HubClient::new(hub_cfg);
                let output_dir =
                    output_dir.unwrap_or_else(|| default_ingot_output_dir(&repo_id));
                let hf_cache_root = hf_cache.unwrap_or_else(default_hf_cache_root);
                let report = client.pull_core(
                    &repo_id,
                    &revision,
                    &output_dir,
                    Some(hf_cache_root.as_path()),
                )?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else {
                    println!(
                        "Pulled {}@{} -> {} ({} reused from cache ({} CoW, {} copied), {} downloaded; {})",
                        report.repo_id,
                        report.revision,
                        report.output_dir.display(),
                        report.files_reused,
                        report.progress.cloned_files,
                        report.progress.copied_files,
                        report.files_downloaded,
                        report.progress
                    );
                }
                Ok(())
            }
        },
        Command::Trust(args) => match args.action {
            TrustAction::List { trust_file, json } => {
                let path = trust_file
                    .or_else(|| file_cfg.trust_file.clone())
                    .unwrap_or_else(default_trust_path);
                let doc = TrustManager::new(path).list_publishers()?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&doc)?);
                } else {
                    println!("Trusted publishers ({}):", doc.publishers.len());
                    for p in &doc.publishers {
                        println!(
                            "  - {} (namespace={}, dev={}, fp={})",
                            p.name,
                            p.namespace,
                            p.development,
                            hex::encode(p.fingerprint())
                        );
                    }
                    if !doc.revoked_fingerprints.is_empty() {
                        println!("Revoked fingerprints ({}):", doc.revoked_fingerprints.len());
                        for fp in &doc.revoked_fingerprints {
                            println!("  - {fp}");
                        }
                    }
                }
                Ok(())
            }
            TrustAction::Add {
                name,
                namespace,
                public_key,
                development,
                trust_file,
            } => {
                let path = trust_file
                    .or_else(|| file_cfg.trust_file.clone())
                    .unwrap_or_else(default_trust_path);
                let pk = parse_public_key(&public_key)?;
                let fp = TrustManager::new(path).add_publisher(PublisherProfile {
                    name,
                    namespace,
                    public_key: pk,
                    development,
                })?;
                println!("Added trusted publisher key (fingerprint: {fp})");
                Ok(())
            }
            TrustAction::Revoke {
                fingerprint_hex,
                trust_file,
            } => {
                let path = trust_file
                    .or_else(|| file_cfg.trust_file.clone())
                    .unwrap_or_else(default_trust_path);
                TrustManager::new(path).revoke_fingerprint(&fingerprint_hex)?;
                println!("Revoked fingerprint {fingerprint_hex}");
                Ok(())
            }
        },
        Command::Temper(args) => {
            let config = BrokerConfig {
                pool_name: args.name,
                root_dir: args.root_dir,
                socket_path: args.socket,
                disk_limit_bytes: args.disk_limit_bytes,
                shutdown_drain_timeout: Duration::from_secs(args.drain_timeout_secs),
            };
            eprintln!("{}", format_temper_banner(&config));
            let mut broker = TemperBroker::start(config).map_err(|e| {
                SuperalloyError::Config(format!("temper broker failed to start: {e}"))
            })?;
            eprintln!("temper broker listening on {}", broker.socket_path().display());
            wait_for_shutdown_signal().await;
            broker.shutdown().map_err(|e| {
                SuperalloyError::Config(format!("temper broker shutdown drain error: {e}"))
            })?;
            eprintln!("temper broker stopped cleanly");
            Ok(())
        }
        Command::Pyro(_) => unreachable!("handled before server config load"),
        Command::Lattice(args) => lattice_cmd::run_lattice(args),
        #[cfg(feature = "media-io")]
        Command::MuxMedia(args) => media_cmd::run_mux_media(&args),
        Command::InspectAdapter(args) => adapter_cmd::run_inspect_adapter(&args, &file_cfg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use superalloy_ingot::PublisherTrustStore;

    #[test]
    fn dedicated_host_flag_forces_dedicated_unified_topology_on_small_hosts() {
        use superalloy_forge::limits::classify_apple_silicon_topology;

        let cli = Cli::try_parse_from([
            "superalloy",
            "plan",
            "/tmp/core.safetensors",
            "--dedicated-host",
        ])
        .expect("parse dedicated plan");
        let Command::Plan(args) = cli.command else {
            panic!("expected Plan");
        };
        assert!(args.dedicated_host);

        // 16 GiB physical memory would auto-classify as InteractiveUnified, but the explicit
        // --dedicated-host flag must override topology to DedicatedUnified.
        let physical = 16u64 << 30;
        let working_set = 12u64 << 30;
        assert_eq!(
            classify_apple_silicon_topology(physical, working_set, false),
            DeviceMemoryTopology::InteractiveUnified
        );
        assert_eq!(
            resolve_plan_topology(args.dedicated_host, args.interactive_workstation),
            DeviceMemoryTopology::DedicatedUnified
        );
        assert_eq!(
            resolve_plan_topology(false, true),
            DeviceMemoryTopology::InteractiveUnified
        );
    }

    #[test]
    fn plan_default_topology_matches_run_even_on_large_hosts() {
        use superalloy_forge::limits::classify_apple_silicon_topology;

        // 64/96/256 GiB hosts with >=20% working-set headroom auto-classify as dedicated
        // under the raw classifier, but `plan` with no topology flags must stay
        // fail-closed (InteractiveUnified) to match `superalloy run`.
        for physical_gib in [64u64, 96, 256] {
            let physical = physical_gib << 30;
            // recommendedMaxWorkingSetBytes for unified memory is roughly 75% of RAM,
            // leaving 25% headroom.
            let working_set = physical * 3 / 4;
            assert_eq!(
                classify_apple_silicon_topology(physical, working_set, false),
                DeviceMemoryTopology::DedicatedUnified,
                "expected classifier to treat {physical_gib} GiB host as dedicated"
            );
            assert_eq!(
                resolve_plan_topology(false, false),
                DeviceMemoryTopology::InteractiveUnified
            );
            assert_eq!(
                resolve_plan_topology(false, true),
                DeviceMemoryTopology::InteractiveUnified
            );
            assert_eq!(
                resolve_plan_topology(true, false),
                DeviceMemoryTopology::DedicatedUnified
            );
        }
    }

    #[test]
    fn cli_parses_repeatable_allow_origin_flags() {
        let cli = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
            "--allow-origin",
            "https://app.example",
            "--allow-origin",
            "https://admin.example",
        ])
        .expect("parse repeatable allow-origin");
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        assert_eq!(
            run.allowed_origins,
            vec!["https://app.example".to_string(), "https://admin.example".to_string()]
        );

        let (cfg, _addr) = resolve_run_config(
            &run,
            &SuperalloyConfig::default(),
            PublisherTrustStore::default(),
        )
        .expect("resolve run config");
        assert_eq!(cfg.allowed_origins, run.allowed_origins);
    }

    #[test]
    fn run_dedicated_host_flag_defaults_false_and_parses_true() {
        let cli = Cli::try_parse_from(["superalloy", "run", "model.safetensors"])
            .expect("parse run without dedicated host");
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        assert!(!run.dedicated_host);
        let (cfg, _addr) = resolve_run_config(
            &run,
            &SuperalloyConfig::default(),
            PublisherTrustStore::default(),
        )
        .expect("resolve run config");
        assert!(!cfg.dedicated_host);

        let cli = Cli::try_parse_from([
            "superalloy",
            "run",
            "--dedicated-host",
            "model.safetensors",
        ])
        .expect("parse run with dedicated host");
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        assert!(run.dedicated_host);
        let (cfg, _addr) = resolve_run_config(
            &run,
            &SuperalloyConfig::default(),
            PublisherTrustStore::default(),
        )
        .expect("resolve run config");
        assert!(cfg.dedicated_host);
    }

    #[test]
    fn cli_parses_all_tier1_and_tier2_flags_cleanly() {
        let cli = Cli::try_parse_from([
            "superalloy",
            "--config",
            "/tmp/superalloy.toml",
            "run",
            "/tmp/core.safetensors",
            "--host",
            "127.0.0.1",
            "--port",
            "8090",
            "--served-model-name",
            "model-prod",
            "--memory-limit",
            "-12G",
            "--kv-cache-limit",
            "concurrency",
            "--max-concurrency",
            "4",
            "--verify-weights",
            "--api-key-file",
            "/tmp/api.key",
            "--mtp-draft-tokens",
            "3",
            "--no-mtp-adaptive-verification",
            "--mtp-adaptive-verification-alpha",
            "0.75",
            "--prefix-cache-memory",
            "0",
            "--prefix-cache-disk",
            "/tmp/temper",
            "--prefix-cache-disk-limit",
            "100G",
            "--prefix-cache-max-age",
            "2h",
            "--prefix-cache-drain-on-shutdown=90s",
            "--prefix-cache-pool",
            "unix:/tmp/temper.sock",
            "--scheduler-policy",
            "throughput",
            "--scheduler-terminal-value",
            "512",
            "--scheduler-terminal-age-price",
            "2.5",
            "--scheduler-checkpoint-extra-work-fraction",
            "0.1",
            "--embedding-table-storage",
            "ram",
            "--embedding-table-cache-size",
            "2GiB",
            "--embedding-table-resident-scales",
            "--embedding-table-workers",
            "4",
            "--hosts",
            "mac1,mac2",
            "--rendezvous",
            "10.0.0.1:9500",
            "--rank",
            "0",
            "--agents-file",
            "/tmp/lattice.toml",
            "--controller-key",
            "/tmp/ctrl.key",
            "--stage-only",
            "--cb-split",
            "250",
            "--poison-scratch",
            "--max-context",
            "8192",
            "--core-parameter",
            "steering_scale=1.0",
            "--core-parameter",
            "alpha=-0.5",
        ])
        .expect("parse full run command");

        assert_eq!(cli.config, Some(PathBuf::from("/tmp/superalloy.toml")));
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        assert_eq!(run.memory_limit, Some(MemoryLimit::Reserve(12 << 30)));
        assert_eq!(run.kv_cache_limit, Some(KvCacheLimit::Concurrency));
        assert_eq!(run.served_model_name.as_deref(), Some("model-prod"));
        assert_eq!(run.max_concurrency.map(NonZeroU32::get), Some(4));
        assert!(run.verify_weights);
        assert_eq!(run.mtp_draft_tokens, Some(3));
        assert!(run.no_mtp_adaptive_verification);
        assert_eq!(run.mtp_adaptive_verification_alpha, Some(0.75));
        assert_eq!(run.prefix_cache_disk_limit, Some(100 << 30));
        assert_eq!(
            run.prefix_cache_max_age,
            Some(CliOptionalDuration(Some(Duration::from_secs(7200))))
        );
        assert_eq!(
            run.prefix_cache_drain_on_shutdown,
            Some(CliOptionalDuration(Some(Duration::from_secs(90))))
        );
        assert_eq!(run.embedding_table_storage, Some(EmbeddingTableStorage::Ram));
        assert_eq!(run.embedding_table_cache_size, Some(2 << 30));
        assert!(run.embedding_table_resident_scales);
        assert_eq!(run.embedding_table_workers, Some(4));

        // Verify `--embedding-table-workers 16`, `32`, and `64` are accepted and invalid counts fail closed.
        let cli_w16 = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
            "--embedding-table-workers",
            "16",
            "--embedding-table-cache-size",
            "256M",
        ])
        .expect("parse 16 embedding table workers");
        let Command::Run(run_w16) = cli_w16.command else {
            panic!("expected Run");
        };
        assert_eq!(run_w16.embedding_table_workers, Some(16));
        assert_eq!(run_w16.embedding_table_cache_size, Some(256 << 20));
        let cli_w64 = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
            "--embedding-table-workers",
            "64",
        ])
        .expect("parse 64 embedding table workers");
        let Command::Run(run_w64) = cli_w64.command else {
            panic!("expected Run");
        };
        assert_eq!(run_w64.embedding_table_workers, Some(64));
        assert!(Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
            "--embedding-table-workers",
            "128",
        ])
        .is_err());
        assert_eq!(run.hosts, vec!["mac1", "mac2"]);
        assert!(run.stage_only);
        assert_eq!(
            run.core_parameter,
            vec![
                ("steering_scale".to_string(), 1.0),
                ("alpha".to_string(), -0.5),
            ]
        );

        // Turnkey `--hosts` launch omits `--rank` and `--rendezvous`, and `--grant-file -` parses cleanly.
        let cli_turnkey = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/tp2-core",
            "--hosts",
            "localhost,ops@studio-1.local",
            "--grant-file",
            "-",
            "--trust-file",
            "/tmp/publisher.json",
        ])
        .expect("parse turnkey run flags");
        let Command::Run(run_turnkey) = cli_turnkey.command else {
            panic!("expected Run");
        };
        assert_eq!(run_turnkey.hosts, vec!["localhost", "ops@studio-1.local"]);
        assert_eq!(run_turnkey.rank, None);
        assert_eq!(run_turnkey.rendezvous, None);
        assert_eq!(run_turnkey.grant_file, Some(PathBuf::from("-")));
        let (cfg_turnkey, _) = resolve_run_config(
            &run_turnkey,
            &SuperalloyConfig::default(),
            PublisherTrustStore::new(),
        )
        .expect("resolve turnkey config");
        assert_eq!(cfg_turnkey.grant_file, Some(PathBuf::from("-")));
        assert_eq!(
            cfg_turnkey.trust_file,
            Some(PathBuf::from("/tmp/publisher.json"))
        );

        // Inspect Tier 2 flags + plain/json conflict.
        let cli_insp = Cli::try_parse_from([
            "superalloy",
            "inspect",
            "/tmp/core.safetensors",
            "--memory-map",
            "--graphs",
            "--frontend",
            "--all",
            "--plain",
        ])
        .expect("parse inspect tier2");
        assert!(matches!(cli_insp.command, Command::Inspect(_)));
        assert!(Cli::try_parse_from([
            "superalloy",
            "inspect",
            "/tmp/core.safetensors",
            "--json",
            "--plain",
        ])
        .is_err());

        // Sign, keygen, key-password, doctor, models, trust still parse cleanly.
        assert!(Cli::try_parse_from([
            "superalloy",
            "sign",
            "/tmp/core.safetensors",
            "--key",
            "/tmp/key.pem",
            "--passphrase-file",
            "/tmp/pass.txt",
        ])
        .is_ok());
        assert!(Cli::try_parse_from([
            "superalloy",
            "keygen",
            "--output",
            "/tmp/publisher.pem",
            "--publisher-name",
            "Example Org",
            "--namespace",
            "example-org",
            "--development",
            "--passphrase-file",
            "/tmp/pass.txt",
        ])
        .is_ok());
        assert!(Cli::try_parse_from([
            "superalloy",
            "key-password",
            "--key",
            "/tmp/publisher.pem",
            "--old-passphrase-file",
            "/tmp/old.txt",
            "--passphrase-file",
            "/tmp/new.txt",
        ])
        .is_ok());
        assert!(Cli::try_parse_from(["superalloy", "doctor", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["superalloy", "models", "gc"]).is_ok());
        assert!(Cli::try_parse_from(["superalloy", "trust", "list"]).is_ok());
    }

    #[test]
    fn cli_pyro_parses_zero_config_defaults() {
        let cli = Cli::try_parse_from(["superalloy", "pyro"]).expect("parse pyro defaults");
        let Command::Pyro(args) = cli.command else {
            panic!("expected Pyro");
        };
        assert_eq!(args.url, superalloy_pyrometer::AUTO_METRICS_URL);
        assert!(args.config.is_none());
        assert!(args.interval.is_none());
        assert!(args.cluster.is_none());
        assert!(args.theme.is_none());
        assert!(args.page.is_none());
        assert!(!args.once);
        assert!(!args.json);
        assert!(!args.fresh);
        assert!(!args.no_mouse);
    }

    #[test]
    fn cli_pyro_parses_every_flag_and_rejects_removed_aliases() {
        let cli = Cli::try_parse_from([
            "superalloy",
            "pyro",
            "--url",
            "http://127.0.0.1:9000",
            "--config",
            "/tmp/fleet.toml",
            "--interval",
            "0.5",
            "--cluster",
            "studio",
            "--theme",
            "nord",
            "--page",
            "serve",
            "--once",
            "--json",
            "--fresh",
            "--no-mouse",
        ])
        .expect("parse pyro");
        let Command::Pyro(args) = cli.command else {
            panic!("expected Pyro");
        };
        assert_eq!(args.url, "http://127.0.0.1:9000");
        assert_eq!(
            args.config.as_deref(),
            Some(std::path::Path::new("/tmp/fleet.toml"))
        );
        assert_eq!(args.interval, Some(0.5));
        assert_eq!(args.cluster.as_deref(), Some("studio"));
        assert_eq!(args.theme.as_deref(), Some("nord"));
        assert_eq!(args.page, Some(CliPyroPage::Serve));
        assert!(args.once);
        assert!(args.json);
        assert!(args.fresh);
        assert!(args.no_mouse);

        for removed in ["top", "monitor"] {
            assert!(
                Cli::try_parse_from(["superalloy", removed]).is_err(),
                "{removed} alias should be removed"
            );
        }
    }

    #[tokio::test]
    async fn pyro_dispatch_accepts_fleet_config_without_server_config_conflict() {
        let dir = std::env::temp_dir().join(format!(
            "superalloy-pyro-dispatch-test-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let cfg_path = dir.join("pyro.toml");
        std::fs::write(
            &cfg_path,
            "[[nodes]]\nname = \"local\"\nmetrics_url = \"auto\"\n",
        )
        .expect("write pyro.toml");

        let cli = Cli::try_parse_from([
            "superalloy",
            "pyro",
            "--config",
            cfg_path.to_str().unwrap(),
            "--once",
            "--json",
        ])
        .expect("parse pyro --config");
        dispatch(cli)
            .await
            .expect("pyro dispatch must load fleet TOML without tripping server config parser");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_overrides_toml_and_empty_api_key_file_clears_toml_key() {
        let toml = r#"
            [server]
            host = "0.0.0.0"
            port = 9000
            api_key = "from-toml"
            served_model_name = "toml-alias"
            max_concurrency = 8

            [memory]
            limit = "0.75"
            kv_cache_limit = "context"

            [speculation]
            mtp_draft_tokens = 5
            mtp_adaptive_verification = false

            [prefix_cache]
            disk_limit = "50G"
            max_age = "1h"
            drain_on_shutdown = "on"
        "#;
        let file_cfg = SuperalloyConfig::parse_toml(toml).unwrap();

        let empty_key_path = std::env::temp_dir().join(format!(
            "superalloy_cli_empty_key_{}.txt",
            std::process::id()
        ));
        fs::write(&empty_key_path, "\n").unwrap();

        let cli = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
            "--port",
            "8123",
            "--memory-limit",
            "36G",
            "--mtp-draft-tokens",
            "0",
            "--mtp-adaptive-verification",
            "--prefix-cache-max-age",
            "off",
            "--prefix-cache-drain-on-shutdown=off",
            "--api-key-file",
            empty_key_path.to_str().unwrap(),
        ])
        .unwrap();
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        let (cfg, addr) = resolve_run_config(&run, &file_cfg, PublisherTrustStore::new()).unwrap();
        let _ = fs::remove_file(&empty_key_path);

        // From TOML when omitted on CLI:
        assert_eq!(addr.ip(), "0.0.0.0".parse::<IpAddr>().unwrap());
        assert_eq!(cfg.served_model_name.as_deref(), Some("toml-alias"));
        assert_eq!(cfg.max_concurrency, Some(8));
        assert_eq!(cfg.kv_cache_limit, KvCacheLimit::Context);
        assert_eq!(cfg.prefix_cache_disk_limit_bytes, 50 << 30);

        // Overridden by explicit CLI flags:
        assert_eq!(addr.port(), 8123);
        assert_eq!(cfg.memory_limit, Some(MemoryLimit::Bytes(36 << 30)));
        assert_eq!(cfg.mtp_draft_tokens, Some(0));
        assert_eq!(cfg.mtp_adaptive_verification, Some(true));
        assert_eq!(cfg.prefix_cache_max_age, None);
        assert_eq!(cfg.prefix_cache_drain_on_shutdown, None);
        // Empty --api-key-file overrides [server].api_key to None!
        assert_eq!(cfg.api_key, None);
    }

    #[test]
    fn cli_core_parameter_repeatable_merges_over_toml_and_rejects_malformed() {
        let toml = r#"
            [core_parameters]
            steering_scale = 0.25
            alpha = 0.5
        "#;
        let file_cfg = SuperalloyConfig::parse_toml(toml).unwrap();

        // Repeated CLI flags: later `--core-parameter` overrides earlier & TOML per key,
        // while preserving untouched TOML keys (`alpha`).
        let cli = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
            "--core-parameter",
            "steering_scale=0.5",
            "--core-parameter",
            "steering_scale=1.0",
            "--core-parameter",
            "beta=0.75",
        ])
        .expect("parse repeatable --core-parameter");
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        let (cfg, _) = resolve_run_config(&run, &file_cfg, PublisherTrustStore::new()).unwrap();
        assert_eq!(cfg.core_parameters.get("steering_scale").copied(), Some(1.0));
        assert_eq!(cfg.core_parameters.get("alpha").copied(), Some(0.5));
        assert_eq!(cfg.core_parameters.get("beta").copied(), Some(0.75));

        // Malformed `--core-parameter` arguments are rejected at CLI parse time.
        for bad in [
            "steering_scale",
            "=1.0",
            "steering_scale=not_a_float",
            "steering_scale=NaN",
            "steering_scale=inf",
            "steering_scale=-inf",
        ] {
            assert!(
                Cli::try_parse_from([
                    "superalloy",
                    "run",
                    "/tmp/core.safetensors",
                    "--core-parameter",
                    bad,
                ])
                .is_err(),
                "expected `{bad}` to be rejected"
            );
        }
    }

    #[test]
    fn cli_parses_plan_models_search_discover_and_temper_aliases() {
        let cli = Cli::try_parse_from([
            "superalloy",
            "plan",
            "/tmp/core.safetensors",
            "--memory-limit",
            "-12G",
            "--kv-cache-limit",
            "context",
            "--max-active",
            "4",
            "--dedicated-host",
            "--trust-store",
            "/tmp/publisher.json",
            "--allow-untrusted-dev",
            "--json",
        ])
        .expect("parse plan command");
        let Command::Plan(plan) = cli.command else {
            panic!("expected Plan");
        };
        assert_eq!(plan.core, PathBuf::from("/tmp/core.safetensors"));
        assert_eq!(plan.memory_limit, Some(MemoryLimit::Reserve(12 << 30)));
        assert_eq!(plan.kv_cache_limit, Some(KvCacheLimit::Context));
        assert_eq!(plan.max_active.map(NonZeroU32::get), Some(4));
        assert!(plan.dedicated_host);
        assert!(!plan.interactive_workstation);
        assert_eq!(plan.trust_store, Some(PathBuf::from("/tmp/publisher.json")));
        assert!(plan.allow_untrusted_dev);
        assert!(plan.json);
        assert!(Cli::try_parse_from([
            "superalloy",
            "plan",
            "/tmp/core.safetensors",
            "--interactive-workstation",
            "--dedicated-host",
        ])
        .is_err());

        let cli_search = Cli::try_parse_from([
            "superalloy",
            "models",
            "search",
            "demo",
            "--platform",
            "all",
            "--limit",
            "7",
            "--hub-url",
            "https://example.invalid",
            "--json",
        ])
        .expect("parse models search");
        let Command::Models(models) = cli_search.command else {
            panic!("expected Models");
        };
        let ModelsAction::Search(search) = models.action else {
            panic!("expected Search");
        };
        assert_eq!(search.query.as_deref(), Some("demo"));
        assert_eq!(search.platform, "all");
        assert_eq!(search.limit, 7);
        assert_eq!(search.hub_url.as_deref(), Some("https://example.invalid"));
        assert!(search.json);

        let cli_discover = Cli::try_parse_from(["superalloy", "models", "discover", "demo"])
            .expect("parse models discover alias");
        let Command::Models(models) = cli_discover.command else {
            panic!("expected Models");
        };
        let ModelsAction::Search(search) = models.action else {
            panic!("expected Search");
        };
        assert_eq!(search.query.as_deref(), Some("demo"));
        assert_eq!(search.platform, "apple_silicon");
        assert_eq!(search.limit, DEFAULT_SEARCH_LIMIT);
        assert!(!search.json);

        let cli_temper = Cli::try_parse_from([
            "superalloy",
            "temper",
            "--name",
            "studio-pool",
            "--socket",
            "/tmp/temper.sock",
            "--disk-dir",
            "/tmp/temper-disk",
            "--max-disk-bytes",
            "32G",
            "--drain-timeout-secs",
            "45",
        ])
        .expect("parse temper command");
        let Command::Temper(temper) = cli_temper.command else {
            panic!("expected Temper");
        };
        assert_eq!(temper.name, "studio-pool");
        assert_eq!(temper.socket, PathBuf::from("/tmp/temper.sock"));
        assert_eq!(temper.root_dir, PathBuf::from("/tmp/temper-disk"));
        assert_eq!(temper.disk_limit_bytes, 32 << 30);
        assert_eq!(temper.drain_timeout_secs, 45);

        let cli_cache_server = Cli::try_parse_from([
            "superalloy",
            "cache-server",
            "--root",
            "/tmp/temper-root",
            "--socket",
            "/tmp/cache.sock",
            "--disk-limit",
            "8GiB",
        ])
        .expect("parse cache-server alias");
        let Command::Temper(temper) = cli_cache_server.command else {
            panic!("expected Temper");
        };
        assert_eq!(temper.name, "default");
        assert_eq!(temper.root_dir, PathBuf::from("/tmp/temper-root"));
        assert_eq!(temper.disk_limit_bytes, 8 << 30);
        assert_eq!(temper.drain_timeout_secs, 30);

        // The unsupported `--max-age` flag is no longer accepted on `temper`.
        assert!(
            Cli::try_parse_from([
                "superalloy",
                "temper",
                "--root",
                "/tmp/temper-root",
                "--socket",
                "/tmp/cache.sock",
                "--max-age",
                "1h",
            ])
            .is_err()
        );
    }

    #[test]
    fn plan_formatting_outputs_topology_shedding_and_exact_json_keys() {
        let plan = ServingCapacityPlan {
            sizing: superalloy_forge::model::DynamicCacheSizing {
                effective_max_active: 4,
                total_state_rows: 128,
                execution_state_rows: 48,
                first_snapshot_row: 49,
                snapshot_rows: 79,
                state_row_bytes: 1 << 20,
                total_kv_pages: 512,
                page_tokens: 64,
                page_bytes_total: 4 << 20,
                effective_max_context: 8_192,
                kv_cache_limit: KvCacheLimit::Memory,
            },
            concurrency: superalloy_forge::limits::ConcurrencyContextPlan {
                effective_max_active: 4,
                effective_kv_pages: 512,
                effective_context_tokens: 8_192,
                shed_concurrency_from: Some(16),
                topology: DeviceMemoryTopology::DedicatedUnified,
            },
            available_memory_bytes: 6 << 30,
            kv_budget_bytes: 5 << 30,
            topology: DeviceMemoryTopology::DedicatedUnified,
        };
        let preview = PlanPreview {
            meta: PlanMetadata {
                core: "/tmp/core.safetensors".to_string(),
                deployment_id: "dep-0".to_string(),
                model_id: "org/test".to_string(),
                identity: "test".to_string(),
                device_name: "Apple M5 Pro".to_string(),
                topology_source: "cli-dedicated",
                physical_memory_bytes: 96 << 30,
                working_set_bytes: 72 << 30,
                memory_limit: Some(MemoryLimit::Bytes(48 << 30)),
                memory_limit_source: "cli",
                kv_cache_limit: KvCacheLimit::Memory,
                kv_cache_limit_source: "default",
                requested_max_active: 16,
                max_active_source: "cli",
                max_sequence_tokens: 131_072,
                min_cached_tokens_per_active: 8_192,
                fixed_bytes: 40 << 30,
                embedding_host_ram_bytes: 0,
            },
            plan,
        };

        let text = format_plan_text(&preview);
        assert!(text.contains("Topology:          dedicated_unified [source: cli-dedicated]"));
        assert!(text.contains(
            "Max active:        4 [source: cli; shed concurrency from 16 to 4 to preserve the 8192 token context floor]"
        ));
        assert!(text.contains("KV pages:          512 pages x 64 tokens = 32768 tokens (4194304 B/page)"));
        assert!(text.contains("Effective context: 8192 tokens (max sequence: 131072)"));
        assert!(!text.contains("Fit:"));

        let json = plan_to_json(&preview);
        let object = json.as_object().expect("JSON object");
        let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
        keys.sort_unstable();
        let expected_keys = [
            "available_memory_bytes",
            "concurrency_context_tokens",
            "core",
            "deployment_id",
            "device_name",
            "effective_context_tokens",
            "effective_max_active",
            "embedding_host_ram_bytes",
            "fixed_bytes",
            "identity",
            "kv_budget_bytes",
            "kv_cache_limit",
            "kv_cache_limit_source",
            "kv_pages",
            "max_active_source",
            "max_sequence_tokens",
            "memory_limit",
            "memory_limit_source",
            "min_cached_tokens_per_active",
            "model_id",
            "page_tokens",
            "physical_memory_bytes",
            "requested_max_active",
            "shed_concurrency_from",
            "state_row_bytes",
            "topology",
            "topology_source",
            "total_state_rows",
            "working_set_bytes",
        ];
        assert_eq!(keys, expected_keys);
        assert_eq!(json["core"], "/tmp/core.safetensors");
        assert_eq!(json["deployment_id"], "dep-0");
        assert_eq!(json["model_id"], "org/test");
        assert_eq!(json["topology"], "dedicated_unified");
        assert_eq!(json["topology_source"], "cli-dedicated");
        assert_eq!(json["memory_limit"], "48GiB");
        assert_eq!(json["memory_limit_source"], "cli");
        assert_eq!(json["kv_cache_limit"], "memory");
        assert_eq!(json["kv_cache_limit_source"], "default");
        assert_eq!(json["requested_max_active"], 16);
        assert_eq!(json["effective_max_active"], 4);
        assert_eq!(json["max_active_source"], "cli");
        assert_eq!(json["shed_concurrency_from"], 16);
        assert_eq!(json["kv_pages"], 512);
        assert_eq!(json["page_tokens"], 64);
        assert_eq!(json["effective_context_tokens"], 8_192);
        assert_eq!(json["concurrency_context_tokens"], 8_192);
        assert_eq!(json["fixed_bytes"], 40u64 << 30);
        assert_eq!(json["available_memory_bytes"], 6u64 << 30);
        assert_eq!(json["kv_budget_bytes"], 5u64 << 30);
    }

    #[test]
    fn plan_capacity_calculation_and_formatting_shed_when_budget_is_tight() {
        let cli = Cli::try_parse_from([
            "superalloy",
            "plan",
            "/tmp/core.safetensors",
            "--memory-limit",
            "2G",
            "--max-active",
            "16",
            "--interactive-workstation",
            "--json",
        ])
        .expect("parse plan command");
        let Command::Plan(args) = cli.command else {
            panic!("expected Plan");
        };
        use superalloy_ingot::proto::{ContinuationLayout, DynamicCapacityGroup, DynamicSizing};
        let serving = ServingContract {
            model_id: "org/test".to_string(),
            identity: "test".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: 2,
            vocab: None,
            sampling_defaults: None,
            vision: None,
            frontend: None,
            cache_geometry: None,
            continuation: Some(ContinuationLayout {
                row_bytes: 1 << 20,
                state_rows_per_request: 1,
                regions: vec![],
            }),
            max_active: 16,
            max_sequence_tokens: 131_072,
            prefill_chunk_size: 512,
            page_tokens: 64,
            completion_token_capacity: 8,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs: vec![],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
            diffusion: None,
            adapter: None,
            adapter_base_spans: Vec::new(),
            tiered_slabs: vec![],
            slab_staging_allocation_ids: vec![],
        };
        let kv_alloc = Allocation {
            id: 1,
            name: "dyn_kv".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4 << 20,
                maximum: 0,
            }),
            relocations: vec![],
        };
        let state_alloc = Allocation {
            id: 2,
            name: "dyn_state".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::StateRows as i32,
                unit_bytes: 1 << 20,
                maximum: 0,
            }),
            relocations: vec![],
        };
        let host = HostInfo::probe().expect("host probe");
        let doctor = run_doctor(0).expect("Metal 4 device probe");
        let allocations = [kv_alloc, state_alloc];
        let preview = build_plan_preview(
            &args,
            &SuperalloyConfig::default(),
            "/tmp/core.safetensors",
            "dep-0",
            &serving,
            &allocations,
            &host,
            &doctor,
        )
        .expect("capacity plan");

        assert_eq!(preview.plan.topology, DeviceMemoryTopology::InteractiveUnified);
        assert_eq!(preview.meta.topology_source, "cli-interactive");
        assert_eq!(preview.plan.available_memory_bytes, 1 << 30);
        assert_eq!(preview.plan.sizing.effective_max_active, 1);
        assert_eq!(preview.plan.concurrency.shed_concurrency_from, Some(16));
        assert_eq!(preview.plan.sizing.total_kv_pages, 253);
        assert_eq!(preview.plan.concurrency.effective_context_tokens, 16_192);
        assert_eq!(preview.plan.sizing.effective_max_context, 16_128);
        assert_eq!(preview.plan.sizing.total_state_rows, 12);

        let text = format_plan_text(&preview);
        assert!(text.contains("Topology:          interactive_unified [source: cli-interactive]"));
        assert!(text.contains(
            "Max active:        1 [source: cli; shed concurrency from 16 to 1 to preserve the 8192 token context floor]"
        ));
        assert!(text.contains("KV pages:          253 pages x 64 tokens"));

        let json = plan_to_json(&preview);
        assert_eq!(json["effective_max_active"], 1);
        assert_eq!(json["shed_concurrency_from"], 16);
        assert_eq!(json["kv_pages"], 253);
        assert_eq!(json["effective_context_tokens"], 16_128);
        assert_eq!(json["concurrency_context_tokens"], 16_192);
        assert_eq!(json["topology"], "interactive_unified");

        let default_cli = Cli::try_parse_from([
            "superalloy",
            "plan",
            "/tmp/core.safetensors",
            "--memory-limit",
            "2G",
            "--max-active",
            "16",
            "--json",
        ])
        .expect("parse default plan command");
        let Command::Plan(default_args) = default_cli.command else {
            panic!("expected Plan");
        };
        assert!(!default_args.dedicated_host);
        assert!(!default_args.interactive_workstation);
        let default_preview = build_plan_preview(
            &default_args,
            &SuperalloyConfig::default(),
            "/tmp/core.safetensors",
            "dep-0",
            &serving,
            &allocations,
            &host,
            &doctor,
        )
        .expect("default capacity plan");
        assert_eq!(
            default_preview.plan.topology,
            DeviceMemoryTopology::InteractiveUnified
        );
        assert_eq!(default_preview.meta.topology_source, "default");

        let dedicated_cli = Cli::try_parse_from([
            "superalloy",
            "plan",
            "/tmp/core.safetensors",
            "--memory-limit",
            "2G",
            "--max-active",
            "16",
            "--dedicated-host",
            "--json",
        ])
        .expect("parse dedicated plan command");
        let Command::Plan(dedicated_args) = dedicated_cli.command else {
            panic!("expected Plan");
        };
        let dedicated_preview = build_plan_preview(
            &dedicated_args,
            &SuperalloyConfig::default(),
            "/tmp/core.safetensors",
            "dep-0",
            &serving,
            &allocations,
            &host,
            &doctor,
        )
        .expect("dedicated capacity plan");
        assert_eq!(
            dedicated_preview.plan.topology,
            DeviceMemoryTopology::DedicatedUnified
        );
        assert_eq!(dedicated_preview.meta.topology_source, "cli-dedicated");
    }

    #[test]
    fn allow_untrusted_dev_rejects_revoked_publisher() {
        use superalloy_ingot::proto::*;
        use superalloy_ingot::{
            sign_protected_core, sha256_bytes, write_packed_ingot, NamedPayload,
            SUPPORTED_PAYLOAD_FORMAT_VERSION,
        };

        let dir = std::env::temp_dir().join(format!(
            "superalloy_cli_revoked_dev_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let key = ed25519_dalek::SigningKey::from_bytes(&[0x5Au8; 32]);
        let weights: Vec<u8> = (0..65_536).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        let weight_id = sha256_bytes(&weights);
        let serving = ServingContract {
            model_id: "org/revoked-dev".to_string(),
            identity: "revoked-dev-v1".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
            vocab: Some(VocabContract {
                vocabulary: 32_768,
                input_vocabulary: 32_768,
                eos_token_ids: vec![2],
                rejected_tokens: vec![],
            }),
            sampling_defaults: Some(DefaultSamplingParameters {
                seed: None,
                temperature: 0.7,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.05,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                ranges: None,
            }),
            vision: Some(VisionCapacity::text_only()),
            frontend: None,
            cache_geometry: Some(CacheGeometry {
                page_tokens: 64,
                planes: vec![PagePlane {
                    name: "kv.0.k".to_string(),
                    unit_bytes: 4096,
                }],
                row_plane_name: "rows".to_string(),
                row_bytes: 256,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 256,
                regions: vec![StateRegion {
                    name: "r0".to_string(),
                    offset_bytes: 0,
                    size_bytes: 256,
                }],
                state_rows_per_request: 1,
            }),
            max_active: 1,
            max_sequence_tokens: 1024,
            prefill_chunk_size: 128,
            page_tokens: 64,
            completion_token_capacity: 8,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs: vec![],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
            diffusion: None,
            adapter: None,
            adapter_base_spans: Vec::new(),
            tiered_slabs: vec![],
            slab_staging_allocation_ids: vec![],
        };
        let allocations = vec![
            Allocation {
                id: 1,
                name: "weights.layer0".to_string(),
                storage_class: StorageClass::PersistentWeights as i32,
                nbytes: 65_536,
                alignment: 16_384,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 2,
                name: "retained.inputs".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 4096,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 3,
                name: "scratch.arena".to_string(),
                storage_class: StorageClass::ScratchArena as i32,
                nbytes: 65_536,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
        ];
        let rank_body = RankBody {
            rank: 0,
            deployment_id: "dep0".to_string(),
            allocations,
            initializers: vec![],
            payloads: vec![PayloadDescriptor {
                id: weight_id.to_vec(),
                nbytes: weights.len() as u64,
            }],
            resources: vec![],
        };
        let dep_body = DeploymentBody {
            deployment_id: "dep0".to_string(),
            tensor_parallel: 1,
            contract: Some(serving),
            payloads: vec![],
            ranks: vec![],
        };
        let core_body = CoreBody {
            format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
            core_id: vec![0x44; 32],
            model_identity: "revoked-dev-v1".to_string(),
            hardware_identity: "apple10".to_string(),
            publisher: Some(PublisherMetadata {
                namespace: "claimed-ns".to_string(),
                official_source: "https://example.invalid/revoked".to_string(),
                development: true,
                license_name: "Apache-2.0".to_string(),
                license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
                ranks: 1,
            }),
            payloads: vec![],
            assets: vec![],
            deployments: vec![],
        };
        let protected = sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])])
            .expect("sign development core");
        let named = [NamedPayload {
            payload_id: weight_id,
            directory_rel_path: "weights/layer-000.safetensors".to_string(),
            packed_tensor_name: "weights.layer-000".to_string(),
            bytes: &weights,
        }];
        let core_path = dir.join("dev-core.safetensors");
        write_packed_ingot(&core_path, &protected, vec!["dep0".to_string()], &named).unwrap();

        // Publisher profile is bound to a different namespace, so strict verification fails.
        let trust_path = dir.join("publisher.json");
        let trust = TrustManager::new(&trust_path);
        let fp = trust
            .add_publisher(PublisherProfile {
                name: "Mismatched Publisher".to_string(),
                namespace: "other-ns".to_string(),
                public_key: key.verifying_key().to_bytes(),
                development: false,
            })
            .expect("add publisher");
        assert!(open_verified_for_plan(&core_path, &trust_path, false).is_err());

        // Relaxed dev verification succeeds before revocation.
        assert!(open_verified_for_plan(&core_path, &trust_path, true).is_ok());

        // Revocation must still fail closed even with --allow-untrusted-dev.
        trust.revoke_fingerprint(&fp).expect("revoke publisher");
        let err = open_verified_for_plan(&core_path, &trust_path, true)
            .err()
            .expect("revoked publisher must be rejected even with allow_untrusted_dev");
        let msg = err.to_string();
        assert!(
            msg.contains("revoked"),
            "expected revocation error, got: {msg}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn cli_key_password_reencodes_openssl_pbes2_to_native_format_preserving_identity() {
        // Deterministic throwaway test-only OpenSSL PBES2 (PBKDF2-HMAC-SHA256 + AES-256-CBC)
        // Ed25519 key (seed = [0x42; 32], passphrase = "test-openssl-pbes2-passphrase-42").
        const PBES2_PEM: &str = "\
-----BEGIN ENCRYPTED PRIVATE KEY-----
MIGjMF8GCSqGSIb3DQEFDTBSMDEGCSqGSIb3DQEFDDAkBBAoGzi9uH+MdkGnYIbr
2AWmAgIIADAMBggqhkiG9w0CCQUAMB0GCWCGSAFlAwQBKgQQnG7TzbQWTRr9Q9eU
Qjw0PwRAYLW6XOnNTW9hPdhC623twIRQaTgNjTz4IkLJnqCsw4Zh3AgK6HcpWxyc
mKWh3zQg9EjZZ4j+WC61fNr/h7UEeA==
-----END ENCRYPTED PRIVATE KEY-----
";
        let old_pass = "test-openssl-pbes2-passphrase-42";
        let new_pass = "rotated-native-superalloy-passphrase-99";
        let expected_key = ed25519_dalek::SigningKey::from_bytes(&[0x42u8; 32]);
        let expected_pub = expected_key.verifying_key().to_bytes();
        let expected_fp = superalloy_ingot::key_fingerprint(&expected_key.verifying_key());

        let dir = std::env::temp_dir().join(format!(
            "superalloy_cli_pbes2_key_password_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let key_path = dir.join("publisher.pem");
        let old_pass_path = dir.join("old_pass.txt");
        let new_pass_path = dir.join("new_pass.txt");
        fs::write(&key_path, PBES2_PEM).unwrap();
        fs::write(&old_pass_path, format!("{old_pass}\n")).unwrap();
        fs::write(&new_pass_path, format!("{new_pass}\n")).unwrap();

        assert!(is_encrypted_signing_key_file(&key_path).unwrap());

        let cli = Cli::try_parse_from([
            "superalloy",
            "key-password",
            "--key",
            key_path.to_str().unwrap(),
            "--old-passphrase-file",
            old_pass_path.to_str().unwrap(),
            "--passphrase-file",
            new_pass_path.to_str().unwrap(),
        ])
        .expect("parse key-password");
        dispatch(cli)
            .await
            .expect("key-password must re-encrypt OpenSSL PBES2 key");

        // Re-encoded file must be encrypted, native SA-ENCKEY-V1 format, and 0600 on Unix.
        assert!(is_encrypted_signing_key_file(&key_path).unwrap());
        let reencoded = fs::read_to_string(&key_path).unwrap();
        assert_ne!(reencoded, PBES2_PEM);
        assert!(reencoded.contains("BEGIN ENCRYPTED PRIVATE KEY"));
        // Native SA-ENCKEY-V1 base64 starts with "U0EtRU5DS0VZL", whereas DER starts with "MI".
        let first_body_line = reencoded.lines().nth(1).unwrap();
        assert!(
            first_body_line.starts_with("U0EtRU5DS0VZL"),
            "expected native SA-ENCKEY-V1 envelope, got: {first_body_line}"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&key_path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }

        // Old passphrase no longer decrypts; new passphrase recovers identical key & fingerprint.
        assert!(load_signing_key_with_passphrase(&key_path, Some(old_pass)).is_err());
        let (reloaded, is_legacy) =
            load_signing_key_with_passphrase(&key_path, Some(new_pass)).expect("reload native key");
        assert!(!is_legacy);
        assert_eq!(reloaded.as_bytes(), expected_key.as_bytes());
        assert_eq!(reloaded.verifying_key().to_bytes(), expected_pub);
        assert_eq!(
            superalloy_ingot::key_fingerprint(&reloaded.verifying_key()),
            expected_fp
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn logging_flags_parse_on_run() {
        let cli = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
            "--log-level",
            "debug",
            "--log-format",
            "json",
        ])
        .expect("parse logging flags");
        assert_eq!(cli.log_level, LogLevel::Debug);
        assert_eq!(cli.log_format, LogFormat::Json);
        assert!(matches!(cli.command, Command::Run(_)));

        let default_cli = Cli::try_parse_from(["superalloy", "run", "/tmp/core.safetensors"])
            .expect("parse defaults");
        assert_eq!(default_cli.log_level, LogLevel::Info);
        assert_eq!(default_cli.log_format, LogFormat::Text);
    }

    #[test]
    fn timeout_flags_populate_session_config() {
        let cli = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
            "--request-timeout",
            "10m",
            "--queue-timeout",
            "45s",
        ])
        .expect("parse timeout flags");
        let Command::Run(args) = cli.command else {
            panic!("expected Run");
        };
        let (cfg, _) = resolve_run_config(
            &args,
            &SuperalloyConfig::default(),
            PublisherTrustStore::new(),
        )
        .expect("resolve timeout config");
        assert_eq!(cfg.request_timeout, Some(Duration::from_secs(600)));
        assert_eq!(cfg.queue_timeout, Some(Duration::from_secs(45)));
    }

    #[test]
    fn full_version_embeds_package_version_and_short_sha() {
        let version = env!("SUPERALLOY_FULL_VERSION");
        assert!(
            version.contains(env!("CARGO_PKG_VERSION")),
            "SUPERALLOY_FULL_VERSION `{version}` must contain package version"
        );
        let open = version.find('(').expect("version must contain `(`");
        let close = version.find(')').expect("version must contain `)`");
        assert!(open < close, "malformed SUPERALLOY_FULL_VERSION `{version}`");
        let sha = &version[open + 1..close];
        assert!(
            sha == "unknown" || (sha.len() == 7 && sha.bytes().all(|b| b.is_ascii_hexdigit())),
            "expected 7-char git SHA in `{version}`, got `{sha}`"
        );
        assert_eq!(
            <Cli as clap::CommandFactory>::command()
                .get_version()
                .map(str::to_owned),
            Some(version.to_string())
        );
    }

    #[test]
    fn cli_parses_models_pull_flags() {
        let cli = Cli::try_parse_from([
            "superalloy",
            "models",
            "pull",
            "JMNI-Labs/Model-Superalloy",
            "--revision",
            "main",
            "--output-dir",
            "/tmp/out",
            "--token-file",
            "/tmp/token.txt",
            "--json",
        ])
        .expect("parse models pull");
        let Command::Models(models) = cli.command else {
            panic!("expected Models");
        };
        let ModelsAction::Pull {
            repo_id,
            revision,
            output_dir,
            hf_cache,
            hub_url,
            token_file,
            json,
        } = models.action
        else {
            panic!("expected Pull");
        };
        assert_eq!(repo_id, "JMNI-Labs/Model-Superalloy");
        assert_eq!(revision, "main");
        assert_eq!(output_dir, Some(PathBuf::from("/tmp/out")));
        assert!(hf_cache.is_none());
        assert!(hub_url.is_none());
        assert_eq!(token_file, Some(PathBuf::from("/tmp/token.txt")));
        assert!(json);

        // Defaults parse cleanly: revision=main, optional dirs/url omitted, json=false.
        let defaults = Cli::try_parse_from([
            "superalloy",
            "models",
            "pull",
            "JMNI-Labs/Model-Superalloy",
        ])
        .expect("parse models pull defaults");
        let Command::Models(models) = defaults.command else {
            panic!("expected Models");
        };
        let ModelsAction::Pull {
            revision,
            output_dir,
            hf_cache,
            hub_url,
            token_file,
            json,
            ..
        } = models.action
        else {
            panic!("expected Pull");
        };
        assert_eq!(revision, "main");
        assert!(output_dir.is_none());
        assert!(hf_cache.is_none());
        assert!(hub_url.is_none());
        assert!(token_file.is_none());
        assert!(!json);
    }

    #[test]
    fn max_prefill_chunk_parses_from_cli_and_toml() {
        let toml = "[scheduler]\nmax_prefill_chunk = 4096\n";
        let file_cfg = SuperalloyConfig::parse_toml(toml).expect("parse TOML max_prefill_chunk");
        assert_eq!(file_cfg.max_prefill_chunk, Some(4096));
        assert!(
            SuperalloyConfig::parse_toml("[scheduler]\nmax_prefill_chunk = 0\n").is_err(),
            "TOML max_prefill_chunk = 0 must be rejected"
        );

        // TOML value is used when the CLI flag is omitted.
        let cli = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
        ])
        .expect("parse run command");
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        let (cfg, _) = resolve_run_config(&run, &file_cfg, PublisherTrustStore::new()).unwrap();
        assert_eq!(cfg.max_prefill_chunk, Some(4096));

        // Explicit CLI flag overrides TOML.
        let cli = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
            "--max-prefill-chunk",
            "2048",
        ])
        .expect("parse run command with --max-prefill-chunk");
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        assert_eq!(run.max_prefill_chunk, Some(2048));
        let (cfg, _) = resolve_run_config(&run, &file_cfg, PublisherTrustStore::new()).unwrap();
        assert_eq!(cfg.max_prefill_chunk, Some(2048));
    }
}
