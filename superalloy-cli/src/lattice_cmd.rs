//! `superalloy lattice` CLI subcommands (`probe` and `bench`) for multi-Mac TB5 bring-up.

use std::net::{IpAddr, SocketAddr};
use std::process::Command;
use std::time::{Duration, Instant};

use clap::{Args, Subcommand, ValueEnum};
use serde::Serialize;
use sha2::{Digest, Sha256};

use superalloy::SuperalloyError;
use superalloy_lattice::{
    detect_routable_local_ip, CollectiveDtype, CollectiveTransport, DEFAULT_MULTI_RAIL_MIN_BYTES,
    FabricDiagnostics, GrantPolicy, HostTbSnapshot, LiveRdma, MAX_RAILS, RankConsensus,
    RankCoordinator, RankEndpoint, RankId, RdmaBackend, RendezvousConfig, RendezvousHello,
    TcpRailListeners, TcpRailTransport, TcpRankCoordinator, UcCollectiveTransport, UcLink,
    WorldTopology, parse_hardware_ports, parse_thunderbolt_ports, plan_cluster_tb5_links,
};

#[derive(Debug, Args)]
pub struct LatticeArgs {
    #[command(subcommand)]
    pub command: LatticeCommand,
}

#[derive(Debug, Subcommand)]
pub enum LatticeCommand {
    /// Inspect local Thunderbolt 5 interfaces, bridge0 loop hazards, and RDMA verbs readiness.
    Probe(LatticeProbeArgs),
    /// Auto-discover Thunderbolt 5 cable wiring across hosts and plan (or apply) /30 point-to-point rails.
    Setup(LatticeSetupArgs),
    /// Run a multi-rank collective latency & bandwidth benchmark across 1..=6 parallel TB5 rails.
    Bench(LatticeBenchArgs),
}

#[derive(Debug, Args)]
pub struct LatticeSetupArgs {
    /// Ordered comma-separated list of cluster hosts (`localhost` for this Mac, SSH aliases for peers).
    #[arg(long, value_delimiter = ',', required = true, value_name = "HOST,...")]
    pub hosts: Vec<String>,

    /// Two-octet private IPv4 prefix for /30 point-to-point TB5 subnets (default: `10.200`).
    #[arg(long, default_value = "10.200", value_name = "A.B")]
    pub subnet_prefix: String,

    /// Execute the generated `bridge0` teardown and `/30` `ifconfig` commands over SSH / locally (requires passwordless sudo).
    #[arg(long, default_value_t = false)]
    pub apply: bool,

    /// Install `/Library/LaunchDaemons/com.superalloy.disable-tb-bridge.plist` (`RunAtLoad` +
    /// `WatchPaths` on `preferences.plist`) so macOS never leaves `bridge0` active after reboots
    /// or cable hot-plugs (printed unless combined with `--apply`).
    #[arg(long, default_value_t = false)]
    pub persist: bool,

    /// Emit machine-readable JSON topology and IP plan.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct LatticeProbeArgs {
    /// Emit machine-readable JSON diagnostics.
    #[arg(long, default_value_t = false)]
    pub json: bool,

    /// Fail with non-zero exit if an active `bridge0` L2 loop hazard is detected.
    #[arg(long, default_value_t = false)]
    pub strict: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliTransportKind {
    /// Automatically choose native TB5 RDMA when `rdma_ctl` is enabled and devices exist, else multi-rail TCP.
    Auto,
    Tcp,
    Rdma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliCollectiveDtype {
    Bf16,
    F16,
    F32,
    U8,
}

impl From<CliCollectiveDtype> for CollectiveDtype {
    fn from(v: CliCollectiveDtype) -> Self {
        match v {
            CliCollectiveDtype::Bf16 => CollectiveDtype::Bf16,
            CliCollectiveDtype::F16 => CollectiveDtype::F16,
            CliCollectiveDtype::F32 => CollectiveDtype::F32,
            CliCollectiveDtype::U8 => CollectiveDtype::U8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliBenchOp {
    Allreduce,
    Allgather,
    Reducescatter,
    Alltoall,
    Broadcast,
    All,
}

#[derive(Debug, Args)]
pub struct LatticeBenchArgs {
    /// Zero-based rank of this host (`0..world`).
    #[arg(long)]
    pub rank: u32,

    /// Power-of-two world size (`2..=16`).
    #[arg(long, default_value_t = 2)]
    pub world: u32,

    /// Rendezvous TCP address (`IP:PORT`; rank 0 binds, follower ranks connect).
    #[arg(long, value_name = "IP:PORT")]
    pub rendezvous: SocketAddr,

    /// Comma-separated data rails: for `--transport tcp`, local bind `IP[:PORT]` per cable
    /// (e.g. `169.254.187.189:0,169.254.81.127:0,169.254.2.187:0`); for `--transport rdma`,
    /// local `rdma_en*` device names per peer rail.
    #[arg(long, value_delimiter = ',', value_name = "RAIL,...")]
    pub rails: Vec<String>,

    /// Data-plane transport (`auto` picks RDMA when enabled else TCP; `tcp` works with zero Recovery; `rdma` forces `librdma.dylib` UC verbs).
    #[arg(long, value_enum, default_value_t = CliTransportKind::Auto)]
    pub transport: CliTransportKind,

    /// Element dtype for reductions.
    #[arg(long, value_enum, default_value_t = CliCollectiveDtype::Bf16)]
    pub dtype: CliCollectiveDtype,

    /// Collective operation(s) to benchmark.
    #[arg(long, value_enum, default_value_t = CliBenchOp::Allreduce)]
    pub op: CliBenchOp,

    /// Comma-separated payload byte sizes to sweep.
    #[arg(
        long,
        value_delimiter = ',',
        default_values_t = vec![4096, 16384, 65536, 262144, 1048576, 4194304]
    )]
    pub sizes: Vec<usize>,

    /// Warmup iterations per size bucket.
    #[arg(long, default_value_t = 10)]
    pub warmup: usize,

    /// Timed iterations per size bucket.
    #[arg(long, default_value_t = 50)]
    pub iters: usize,

    /// Parallel sockets (TCP) or UC QPs (RDMA) per physical cable (`1..=4`; defaults to `2` for
    /// RDMA when `cables * 2 <= 10`, else `1`).
    #[arg(long)]
    pub streams_per_rail: Option<usize>,

    /// Minimum payload bytes to stripe across all parallel rails.
    #[arg(long, default_value_t = DEFAULT_MULTI_RAIL_MIN_BYTES)]
    pub multi_rail_min_bytes: usize,

    /// Control and collective timeout in seconds.
    #[arg(long, default_value_t = 30)]
    pub timeout_secs: u64,

    /// Use explicitly pre-registered 16 KiB-aligned zero-copy RDMA buffers (`RegisteredUcBuffer`),
    /// matching Phase-2 Metal `MTLStorageModeShared` direct-DMA collectives (`--transport rdma|auto`).
    #[arg(long, default_value_t = false)]
    pub zero_copy: bool,

    /// Allocate real Metal 4 `MTLStorageModeShared` GPU buffers via `superalloy-quench`, pin them
    /// directly onto the TB5 RDMA HCA via `register_external`, verify end-to-end GPU ->
    /// `MTLSharedEvent` -> zero-copy RDMA -> GPU coherence, and benchmark directly on Metal memory
    /// (implies `--zero-copy`, requires `--transport rdma|auto`).
    #[arg(long, default_value_t = false)]
    pub metal: bool,

    /// Emit machine-readable JSON benchmark report on rank 0.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
struct BenchRow {
    op: String,
    bytes: usize,
    iters: usize,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    algbw_gbps: f64,
    busbw_gbps: f64,
    busbw_gbits: f64,
    est_122_collectives_ms: f64,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    rank: u32,
    world: u32,
    transport: String,
    dtype: String,
    rails_per_peer: usize,
    multi_rail_min_bytes: usize,
    fabric_check_passed: bool,
    consensus_digest_hex: String,
    rows: Vec<BenchRow>,
}

pub fn run_lattice(args: LatticeArgs) -> Result<(), SuperalloyError> {
    match args.command {
        LatticeCommand::Probe(p) => run_probe(p),
        LatticeCommand::Setup(s) => run_setup(s),
        LatticeCommand::Bench(b) => run_bench(b),
    }
}

fn is_local_host(host: &str) -> bool {
    matches!(host, "localhost" | "127.0.0.1" | "::1" | ".")
}

fn run_host_command(host: &str, cmd: &str, args: &[&str]) -> Result<String, SuperalloyError> {
    let out = if is_local_host(host) {
        Command::new(cmd).args(args).output()
    } else {
        let mut ssh = Command::new("ssh");
        ssh.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, cmd]);
        ssh.args(args);
        ssh.output()
    }
    .map_err(|e| SuperalloyError::Config(format!("failed running `{cmd}` on {host}: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(SuperalloyError::Config(format!(
            "`{cmd}` on {host} exited with {}: {}",
            out.status,
            stderr.trim()
        )));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn collect_host_tb_snapshot(host: &str) -> Result<HostTbSnapshot, SuperalloyError> {
    let sp_json = run_host_command(host, "system_profiler", &["SPThunderboltDataType", "-json"])?;
    let hw_text = run_host_command(host, "networksetup", &["-listallhardwareports"])?;
    let hw_ports = parse_hardware_ports(&hw_text);
    let ports = parse_thunderbolt_ports(&sp_json, &hw_ports)
        .map_err(|e| SuperalloyError::Config(format!("parse TB5 ports on {host}: {e}")))?;

    let rdma_ctl_status = run_host_command(host, "rdma_ctl", &["status"])
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unavailable".to_string());
    let rdma_devices = run_host_command(host, "ibv_devices", &[])
        .map(|s| {
            s.lines()
                .filter_map(|line| {
                    let tok = line.split_whitespace().next()?;
                    if tok.starts_with("rdma_") {
                        Some(tok.to_string())
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let bridge0_members = run_host_command(host, "ifconfig", &["bridge0"])
        .map(|s| {
            s.lines()
                .filter_map(|line| {
                    let t = line.trim();
                    let rest = t.strip_prefix("member:")?;
                    rest.split_whitespace().next().map(|m| m.to_string())
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    Ok(HostTbSnapshot {
        host: host.to_string(),
        rdma_ctl_status,
        rdma_devices,
        bridge0_members,
        ports,
    })
}

const BRIDGE0_DAEMON_PLIST_PATH: &str = "/Library/LaunchDaemons/com.superalloy.disable-tb-bridge.plist";

fn bridge0_persist_install_command() -> String {
    let plist = concat!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
        "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n",
        "<plist version=\"1.0\">\n",
        "<dict>\n",
        "  <key>Label</key><string>com.superalloy.disable-tb-bridge</string>\n",
        "  <key>ProgramArguments</key>\n",
        "  <array>\n",
        "    <string>/bin/sh</string>\n",
        "    <string>-c</string>\n",
        "    <string>for m in $(/sbin/ifconfig bridge0 2&gt;/dev/null | /usr/bin/awk '/member:/{print $2}'); do /sbin/ifconfig bridge0 deletem \"$m\"; done; /sbin/ifconfig bridge0 down 2&gt;/dev/null; /sbin/ifconfig bridge0 destroy 2&gt;/dev/null; exit 0</string>\n",
        "  </array>\n",
        "  <key>RunAtLoad</key><true/>\n",
        "  <key>WatchPaths</key>\n",
        "  <array>\n",
        "    <string>/Library/Preferences/SystemConfiguration/preferences.plist</string>\n",
        "  </array>\n",
        "</dict>\n",
        "</plist>\n"
    );
    format!(
        "printf '%s' '{}' | sudo tee {BRIDGE0_DAEMON_PLIST_PATH} >/dev/null && \
         sudo chmod 644 {BRIDGE0_DAEMON_PLIST_PATH} && \
         (sudo launchctl bootout system {BRIDGE0_DAEMON_PLIST_PATH} 2>/dev/null || true) && \
         sudo launchctl bootstrap system {BRIDGE0_DAEMON_PLIST_PATH}",
        plist.replace('\'', "'\\''")
    )
}

fn run_setup(args: LatticeSetupArgs) -> Result<(), SuperalloyError> {
    if args.hosts.len() < 2 {
        return Err(SuperalloyError::Config(
            "--hosts requires at least 2 hosts (e.g. --hosts localhost,superalloy0)".to_string(),
        ));
    }
    let mut snapshots = Vec::with_capacity(args.hosts.len());
    for host in &args.hosts {
        snapshots.push(collect_host_tb_snapshot(host)?);
    }
    let mut plan = plan_cluster_tb5_links(&snapshots, &args.subnet_prefix)
        .map_err(|e| SuperalloyError::Config(e.to_string()))?;

    if args.persist {
        let persist_cmd = bridge0_persist_install_command();
        for host_plan in &mut plan.hosts {
            host_plan.commands.push(persist_cmd.clone());
        }
    }

    if args.apply {
        for host_plan in &plan.hosts {
            let joined = host_plan.commands.join(" && ");
            let status = if is_local_host(&host_plan.host) {
                Command::new("sh").args(["-c", &joined]).status()
            } else {
                Command::new("ssh")
                    .args(["-o", "BatchMode=yes", &host_plan.host, &joined])
                    .status()
            }
            .map_err(|e| {
                SuperalloyError::Config(format!("apply setup on {} failed: {e}", host_plan.host))
            })?;
            if !status.success() {
                return Err(SuperalloyError::Config(format!(
                    "apply setup on {} exited with {status} (passwordless sudo required for --apply; omit --apply to print commands)",
                    host_plan.host
                )));
            }
        }
    }

    if args.json {
        let out = serde_json::to_string_pretty(&plan)
            .map_err(|e| SuperalloyError::Config(format!("serialize setup plan: {e}")))?;
        println!("{out}");
        return Ok(());
    }

    println!(
        "=== superalloy lattice setup ({} hosts, {} matched TB5 cables, prefix {}.x.y/30) ===",
        plan.hosts.len(),
        plan.links.len(),
        plan.subnet_prefix
    );
    if plan.links.is_empty() {
        println!("No inter-host Thunderbolt 5 cables matched between the supplied hosts.");
    } else {
        println!("Discovered 80 Gb/s AppleThunderboltIP cable wiring:");
        for link in &plan.links {
            println!(
                "  cable #{}: rank {} ({}:{} {}) <==[{}]==> rank {} ({}:{} {})",
                link.link_index,
                link.rank_a,
                link.host_a,
                link.iface_a,
                link.ip_a,
                link.speed,
                link.rank_b,
                link.host_b,
                link.iface_b,
                link.ip_b
            );
        }
    }

    let mut needs_rdma = Vec::new();
    println!("\nHost readiness & {} commands:", if args.apply { "applied" } else { "recommended" });
    for h in &plan.hosts {
        let rdma_summary = if h.rdma_ctl_status == "enabled" {
            format!("enabled ({})", h.rdma_devices.join(", "))
        } else {
            needs_rdma.push(h.host.clone());
            format!("{} (TCP works now; Recovery `rdma_ctl enable` unlocks <50us RDMA)", h.rdma_ctl_status)
        };
        println!("  [rank {}] {} | rdma_ctl: {}", h.rank, h.host, rdma_summary);
        for cmd in &h.commands {
            println!("    {cmd}");
        }
    }

    if plan.hosts.len() == 2 && !plan.hosts[0].links.is_empty() {
        let r0_rails: Vec<String> = plan.hosts[0]
            .links
            .iter()
            .map(|l| format!("{}:0", l.local_ip))
            .collect();
        let r1_rails: Vec<String> = plan.hosts[1]
            .links
            .iter()
            .map(|l| format!("{}:0", l.local_ip))
            .collect();
        let r0_rdma: Vec<String> = plan.hosts[0]
            .links
            .iter()
            .map(|l| l.rdma_device.clone())
            .collect();
        let r1_rdma: Vec<String> = plan.hosts[1]
            .links
            .iter()
            .map(|l| l.rdma_device.clone())
            .collect();
        println!("\nNext: run 3x/Nx 80 Gb/s multi-rail benchmark:");
        println!(
            "  # TCP (works immediately, zero Recovery needed):\n  \
             rank 0: superalloy lattice bench --rank 0 --world 2 --rendezvous <RANK0_LAN_IP>:29800 --transport tcp --rails {} --op all\n  \
             rank 1: superalloy lattice bench --rank 1 --world 2 --rendezvous <RANK0_LAN_IP>:29800 --transport tcp --rails {} --op all",
            r0_rails.join(","),
            r1_rails.join(",")
        );
        println!(
            "  # RDMA (once `rdma_ctl enable` is active on both Macs):\n  \
             rank 0: superalloy lattice bench --rank 0 --world 2 --rendezvous <RANK0_LAN_IP>:29800 --transport rdma --rails {} --op all\n  \
             rank 1: superalloy lattice bench --rank 1 --world 2 --rendezvous <RANK0_LAN_IP>:29800 --transport rdma --rails {} --op all",
            r0_rdma.join(","),
            r1_rdma.join(",")
        );
    }
    if !needs_rdma.is_empty() {
        println!(
            "\nOptional RDMA turbo mode: {} still have rdma_ctl disabled. Reboot each into macOS Recovery -> Utilities -> Terminal -> `rdma_ctl enable && reboot` (one-time per Mac).",
            needs_rdma.join(", ")
        );
    }
    Ok(())
}

fn run_probe(args: LatticeProbeArgs) -> Result<(), SuperalloyError> {
    let diag = FabricDiagnostics::probe();
    if args.json {
        let out = serde_json::to_string_pretty(&diag)
            .map_err(|e| SuperalloyError::Config(format!("failed to serialize probe: {e}")))?;
        println!("{out}");
    } else {
        println!("=== superalloy lattice probe ({}) ===", diag.hostname);
        println!(
            "RDMA control : {} (librdma.dylib loadable: {})",
            diag.rdma_ctl_status, diag.librdma_loadable
        );
        if diag.rdma_devices.is_empty() {
            println!("RDMA devices : (none)");
        } else {
            println!("RDMA devices : {}", diag.rdma_devices.join(", "));
        }
        println!(
            "bridge0      : present={} up={} members=[{}] loop_hazard={}",
            diag.bridge0.present,
            diag.bridge0.up,
            diag.bridge0.members.join(", "),
            diag.bridge0.loop_hazard
        );
        println!("Active interfaces:");
        for iface in diag.interfaces.iter().filter(|i| i.active) {
            let ip = iface
                .ipv4
                .map(|ip| ip.to_string())
                .unwrap_or_else(|| "-".to_string());
            let role = if iface.is_rdma_netif {
                "rdma-netif"
            } else if iface.is_bridge_member {
                "bridge-member"
            } else {
                "ethernet/usb4"
            };
            println!("  {:<8} {:<16} ({role})", iface.name, ip);
        }
        if !diag.warnings.is_empty() {
            println!("Warnings:");
            for w in &diag.warnings {
                println!("  [WARN] {w}");
            }
        }
    }
    if args.strict && diag.bridge0.loop_hazard {
        return Err(SuperalloyError::Config(
            "active bridge0 L2 loop hazard detected under --strict".to_string(),
        ));
    }
    Ok(())
}

fn parse_rail_bind_addrs(args: &LatticeBenchArgs) -> Result<Vec<SocketAddr>, SuperalloyError> {
    let streams_per_rail = args.streams_per_rail.unwrap_or(1);
    if !(1..=4).contains(&streams_per_rail) {
        return Err(SuperalloyError::Config(format!(
            "--streams-per-rail must be in 1..=4, got {streams_per_rail}"
        )));
    }
    let base_addrs = if args.rails.is_empty() {
        let ip = if args.rank == 0 && !args.rendezvous.ip().is_unspecified() {
            args.rendezvous.ip()
        } else {
            detect_routable_local_ip(args.rendezvous).map_err(|e| {
                SuperalloyError::Config(format!(
                    "{e}; pass --rails <IP:PORT,...>"
                ))
            })?
        };
        vec![SocketAddr::new(ip, 0)]
    } else {
        if args.rails.len() > MAX_RAILS {
            return Err(SuperalloyError::Config(format!(
                "requested {} rails, max supported is {MAX_RAILS}",
                args.rails.len()
            )));
        }
        let mut parsed = Vec::with_capacity(args.rails.len());
        for raw in &args.rails {
            let addr = if let Ok(sa) = raw.parse::<SocketAddr>() {
                sa
            } else if let Ok(ip) = raw.parse::<IpAddr>() {
                SocketAddr::new(ip, 0)
            } else {
                return Err(SuperalloyError::Config(format!(
                    "invalid TCP rail bind address '{raw}' (expected IP or IP:PORT)"
                )));
            };
            if addr.ip().is_unspecified() {
                return Err(SuperalloyError::Config(format!(
                    "rail address '{raw}' must specify a concrete interface IP, not 0.0.0.0"
                )));
            }
            parsed.push(addr);
        }
        parsed
    };
    let mut expanded = Vec::with_capacity(base_addrs.len() * streams_per_rail);
    for s in 0..streams_per_rail {
        for &addr in &base_addrs {
            if s > 0 && addr.port() != 0 {
                return Err(SuperalloyError::Config(
                    "--streams-per-rail > 1 requires ephemeral `:0` rail ports".to_string(),
                ));
            }
            expanded.push(addr);
        }
    }
    Ok(expanded)
}

fn percentile_us(sorted_us: &[f64], p: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_us.len() - 1) as f64 * p).round() as usize;
    sorted_us[idx.min(sorted_us.len() - 1)]
}

enum BenchTransport {
    Tcp(TcpRailTransport),
    Rdma(UcCollectiveTransport<LiveRdma>),
}

impl BenchTransport {
    fn as_collective(&self) -> &dyn CollectiveTransport {
        match self {
            Self::Tcp(t) => t,
            Self::Rdma(r) => r,
        }
    }
}

fn fill_bench_input(dtype: CollectiveDtype, rank: u32, buf: &mut [u8]) {
    match dtype {
        CollectiveDtype::Bf16 => {
            // Realistic normal BF16 activations in ~[0.25, 2.0) (avoiding synthetic
            // denormal bit patterns that never appear in real transformer hidden states).
            for (idx, chunk) in buf.chunks_exact_mut(2).enumerate() {
                let bits: u16 = 0x3e80 + (((idx as u32 + rank * 17) & 0x7f) as u16);
                chunk.copy_from_slice(&bits.to_le_bytes());
            }
        }
        CollectiveDtype::F32 => {
            for (idx, chunk) in buf.chunks_exact_mut(4).enumerate() {
                let val = 0.25 + (((idx as u32 + rank * 17) & 0x7f) as f32) * 0.01;
                chunk.copy_from_slice(&val.to_le_bytes());
            }
        }
        CollectiveDtype::F16 | CollectiveDtype::U8 => {
            for (i, b) in buf.iter_mut().enumerate() {
                *b = ((i as u32 + rank * 17) & 0x3f) as u8;
            }
        }
    }
}

fn run_bench(args: LatticeBenchArgs) -> Result<(), SuperalloyError> {
    if args.world < 2 || !args.world.is_power_of_two() || args.world > 16 {
        return Err(SuperalloyError::Config(format!(
            "--world must be a power of two in 2..=16, got {}",
            args.world
        )));
    }
    if args.rank >= args.world {
        return Err(SuperalloyError::Config(format!(
            "--rank {} out of bounds for --world {}",
            args.rank, args.world
        )));
    }
    if args.iters == 0 {
        return Err(SuperalloyError::Config("--iters must be >= 1".to_string()));
    }
    let timeout = Duration::from_secs(args.timeout_secs.max(1));
    let dtype: CollectiveDtype = args.dtype.into();

    // Canonical deterministic topology shared by all ranks (control rendezvous is rank 0's addr).
    let endpoints: Vec<RankEndpoint> = (0..args.world)
        .map(|r| RankEndpoint {
            rank: RankId(r),
            host: if r == 0 {
                args.rendezvous.ip().to_string()
            } else {
                format!("rank-{r}")
            },
            port: args.rendezvous.port(),
            device_ordinal: 0,
        })
        .collect();
    let topology = WorldTopology::new(args.world, RankId(args.rank), endpoints)
        .map_err(|e| SuperalloyError::Config(e.to_string()))?;
    let fp = topology.fingerprint();

    let rdv_cfg = RendezvousConfig {
        bind_or_connect: args.rendezvous,
        timeout,
        grant_policy: GrantPolicy::Disabled,
    };

    let resolved_transport = match args.transport {
        CliTransportKind::Auto => {
            let live_rdma = superalloy_lattice::list_live_rdma_devices().unwrap_or_default();
            if args.world == 2 && !live_rdma.is_empty() && args.rails.iter().all(|r| r.starts_with("rdma_")) {
                CliTransportKind::Rdma
            } else {
                if args.rank == 0 && !args.json {
                    eprintln!(
                        "[lattice] --transport auto selected TCP (RDMA devices: {}; enable via Recovery `rdma_ctl enable` for <50us UC RDMA)",
                        if live_rdma.is_empty() { "none".to_string() } else { live_rdma.join(",") }
                    );
                }
                CliTransportKind::Tcp
            }
        }
        other => other,
    };

    let use_zero_copy = args.zero_copy || args.metal;
    if use_zero_copy && matches!(resolved_transport, CliTransportKind::Tcp) {
        return Err(SuperalloyError::Config(
            "--zero-copy / --metal requires native TB5 RDMA (`--transport rdma` or `--transport auto` with rdma_ctl enabled)"
                .to_string(),
        ));
    }

    let (coordinator, bench_transport): (TcpRankCoordinator, BenchTransport) =
        match resolved_transport {
            CliTransportKind::Tcp | CliTransportKind::Auto => {
                let bind_addrs = parse_rail_bind_addrs(&args)?;
                let listeners = TcpRailListeners::bind(&bind_addrs)
                    .map_err(|e| SuperalloyError::Config(format!("bind TCP rails: {e}")))?;
                let hello = RendezvousHello {
                    rank: args.rank,
                    world_size: args.world,
                    topology_fingerprint: fp,
                    proposed_capacity_bytes: 0,
                    grant: None,
                    rail_addrs: listeners.advertised_addrs().to_vec(),
                    rdma_destinations: vec![],
                };
                let coord = TcpRankCoordinator::bootstrap(topology, &rdv_cfg, hello)
                    .map_err(|e| SuperalloyError::Config(format!("rendezvous failed: {e}")))?;
                let tcp = TcpRailTransport::connect_mesh(
                    args.world,
                    args.rank,
                    listeners,
                    &coord.welcome().all_rail_addrs,
                    args.multi_rail_min_bytes,
                    timeout,
                )
                .map_err(|e| SuperalloyError::Config(format!("TCP rail connect failed: {e}")))?;
                (coord, BenchTransport::Tcp(tcp))
            }
            CliTransportKind::Rdma => {
                if args.world != 2 {
                    return Err(SuperalloyError::Config(
                        "RDMA bench currently supports --world 2 point-to-point rails; \
                         multi-node mesh/ring RDMA lands in Phase 2"
                            .to_string(),
                    ));
                }
                let auto_discovered = args.rails.is_empty();
                let devs = if auto_discovered {
                    superalloy_lattice::list_live_rdma_devices().map_err(|e| {
                        SuperalloyError::Config(format!("failed to list RDMA devices: {e}"))
                    })?
                } else {
                    args.rails.clone()
                };
                if devs.is_empty() {
                    return Err(SuperalloyError::Config(
                        "no RDMA devices available (check `rdma_ctl status` and `ibv_devices`)"
                            .to_string(),
                    ));
                }
                // In auto-discovery mode, probe devices and keep only active ports that have an
                // IPv4-mapped GID (unconnected TB5 ports on a 6-port Mac Studio have no GID).
                let active_devs: Vec<String> = if auto_discovered {
                    let mut active = Vec::new();
                    for dev_name in &devs {
                        if let Ok((dev, _)) = LiveRdma.open_device(dev_name) {
                            LiveRdma.close_device(dev);
                            active.push(dev_name.clone());
                        }
                    }
                    active
                } else {
                    devs
                };
                if active_devs.is_empty() {
                    return Err(SuperalloyError::Config(
                        "no active RDMA devices with IPv4-mapped GIDs found; run \
                         `superalloy lattice setup` to assign /30 TB5 subnets"
                            .to_string(),
                    ));
                }
                if active_devs.len() > MAX_RAILS {
                    return Err(SuperalloyError::Config(format!(
                        "too many RDMA devices ({} > {MAX_RAILS})",
                        active_devs.len()
                    )));
                }
                let streams_per_rail = args.streams_per_rail.unwrap_or_else(|| {
                    if active_devs.len() * 2 <= superalloy_lattice::MAX_UC_QPS_PER_HOST {
                        2
                    } else {
                        1
                    }
                });
                if !(1..=4).contains(&streams_per_rail) {
                    return Err(SuperalloyError::Config(format!(
                        "--streams-per-rail must be in 1..=4, got {streams_per_rail}"
                    )));
                }
                let total_qps = active_devs.len() * streams_per_rail;
                if total_qps > superalloy_lattice::MAX_UC_QPS_PER_HOST {
                    return Err(SuperalloyError::Config(format!(
                        "requested {} RDMA devices × {} streams/rail = {} UC QPs, exceeding \
                         hardware limit {}",
                        active_devs.len(),
                        streams_per_rail,
                        total_qps,
                        superalloy_lattice::MAX_UC_QPS_PER_HOST
                    )));
                }
                // Open links and sort canonically by (stream_idx, /30 subnet) when all ports carry
                // IPv4 /30 subnets so both ranks assign identical physical cables to stripe `r`.
                let mut opened: Vec<(Option<[u8; 4]>, usize, UcLink<LiveRdma>)> =
                    Vec::with_capacity(total_qps);
                for stream_idx in 0..streams_per_rail {
                    for (rail_idx, dev_name) in active_devs.iter().enumerate() {
                        let chan_idx = stream_idx * active_devs.len() + rail_idx;
                        let psn = 1000 + args.rank * 64 + chan_idx as u32;
                        let link = UcLink::open(LiveRdma, dev_name, psn).map_err(|e| {
                            SuperalloyError::Config(format!("open RDMA device '{dev_name}': {e}"))
                        })?;
                        let sub = link.local_destination().ipv4_slash30_subnet();
                        opened.push((sub, stream_idx, link));
                    }
                }
                if opened.iter().all(|(sub, _, _)| sub.is_some()) {
                    // Canonical stripe order: stream_idx outer, /30 subnet inner (round-robin across cables).
                    opened.sort_by_key(|(sub, stream_idx, _)| (*stream_idx, *sub));
                }
                let mut links: Vec<UcLink<LiveRdma>> = Vec::with_capacity(opened.len());
                let mut dests = Vec::with_capacity(opened.len());
                for (_, _, link) in opened {
                    dests.push(link.local_destination());
                    links.push(link);
                }
                let hello = RendezvousHello {
                    rank: args.rank,
                    world_size: args.world,
                    topology_fingerprint: fp,
                    proposed_capacity_bytes: 0,
                    grant: None,
                    rail_addrs: vec![],
                    rdma_destinations: dests,
                };
                let coord = TcpRankCoordinator::bootstrap(topology, &rdv_cfg, hello)
                    .map_err(|e| SuperalloyError::Config(format!("rendezvous failed: {e}")))?;
                let peer = (1 - args.rank) as usize;
                let peer_dests = &coord.welcome().all_rdma_destinations[peer];
                if peer_dests.len() != links.len() {
                    return Err(SuperalloyError::Config(format!(
                        "RDMA rail count mismatch: local={} peer={}",
                        links.len(),
                        peer_dests.len()
                    )));
                }
                let mut used_peer = vec![false; peer_dests.len()];
                for (rail_idx, link) in links.iter().enumerate() {
                    let local_dst = link.local_destination();
                    let local_subnet = local_dst.ipv4_slash30_subnet();
                    let matched_idx = if let Some(sub) = local_subnet {
                        peer_dests.iter().enumerate().find_map(|(i, pd)| {
                            (!used_peer[i] && pd.ipv4_slash30_subnet() == Some(sub)).then_some(i)
                        })
                    } else {
                        None
                    };
                    let peer_idx = match matched_idx {
                        Some(idx) => idx,
                        None if !auto_discovered && !used_peer[rail_idx] => rail_idx,
                        None => {
                            return Err(SuperalloyError::Config(format!(
                                "cannot match RDMA device '{}' to a peer destination on the same \
                                 /30 IPv4 subnet; run `superalloy lattice setup` to assign \
                                 point-to-point /30 subnets or pass explicit ordered --rails",
                                local_dst.device_name
                            )));
                        }
                    };
                    used_peer[peer_idx] = true;
                    link.connect(&peer_dests[peer_idx]).map_err(|e| {
                        SuperalloyError::Config(format!(
                            "UC QP connect ({} <-> {}) failed: {e}",
                            local_dst.device_name, peer_dests[peer_idx].device_name
                        ))
                    })?;
                }
                // Barrier ensures both ranks have transitioned QPs to RTS before posting sends.
                coord
                    .barrier(1)
                    .map_err(|e| SuperalloyError::Config(format!("post-RTS barrier: {e}")))?;
                let peer_links = if args.rank == 0 {
                    vec![vec![], links]
                } else {
                    vec![links, vec![]]
                };
                let uc = UcCollectiveTransport::new(
                    args.world,
                    args.rank,
                    peer_links,
                    args.multi_rail_min_bytes,
                    timeout,
                )
                .map_err(|e| SuperalloyError::Config(format!("UC transport init: {e}")))?
                .with_streams_per_rail(streams_per_rail);
                (coord, BenchTransport::Rdma(uc))
            }
        };

    let transport = bench_transport.as_collective();
    // Authenticated FABRIC_CHECK across every physical rail before timing.
    transport
        .fabric_check()
        .map_err(|e| SuperalloyError::Config(format!("FABRIC_CHECK failed: {e}")))?;

    // Optional `--metal`: open real Metal 4 device, prove GPU -> MTLSharedEvent -> zero-copy
    // TB5 RDMA -> MTLSharedEvent -> GPU coherence live, and allocate ONE persistent pair of
    // `MTLStorageModeShared` Metal buffers pinned ONCE for the entire sweep (matching
    // `ProgramExecutor`'s persistent allocation lifecycle!).
    let world_usize = args.world as usize;
    let elem = dtype.element_bytes();
    let align = elem * world_usize;
    let max_bench_bytes = args
        .sizes
        .iter()
        .copied()
        .map(|s| s.max(align).div_ceil(align) * align)
        .max()
        .unwrap_or(64 * 1024);
    let _metal_device_and_bufs = if args.metal {
        let BenchTransport::Rdma(uc) = &bench_transport else {
            unreachable!("--metal validated for RDMA");
        };
        let dev = superalloy_quench::Device::open(0)
            .map_err(|e| SuperalloyError::Config(format!("open Metal 4 device 0: {e}")))?;
        verify_metal4_gpu_to_tb5_dma(&dev, uc, args.rank, args.world)?;
        let src_alloc = max_bench_bytes.max(64 * 1024);
        let dst_alloc = (max_bench_bytes * world_usize).max(64 * 1024);
        let src_mtl = dev
            .alloc_buffer(src_alloc)
            .map_err(|e| SuperalloyError::Config(format!("Metal alloc persistent src: {e}")))?;
        let dst_mtl = dev
            .alloc_buffer(dst_alloc)
            .map_err(|e| SuperalloyError::Config(format!("Metal alloc persistent dst: {e}")))?;
        Some((dev, src_mtl, dst_mtl))
    } else {
        None
    };
    // Declared AFTER `_metal_device_and_bufs` so RDMA MRs strictly deregister BEFORE Metal drops!
    let mut metal_pinned = if let Some((_, src_mtl, dst_mtl)) = &_metal_device_and_bufs {
        let BenchTransport::Rdma(uc) = &bench_transport else {
            unreachable!("--metal validated for RDMA");
        };
        let s = unsafe { uc.register_external(src_mtl.contents_ptr(), src_mtl.len()) }.map_err(
            |e| SuperalloyError::Config(format!("pin persistent Metal src buffer: {e}")),
        )?;
        let d = unsafe { uc.register_external(dst_mtl.contents_ptr(), dst_mtl.len()) }.map_err(
            |e| SuperalloyError::Config(format!("pin persistent Metal dst buffer: {e}")),
        )?;
        Some((s, d))
    } else {
        None
    };

    let ops: Vec<(&'static str, CliBenchOp)> = match args.op {
        CliBenchOp::Allreduce => vec![("allreduce", CliBenchOp::Allreduce)],
        CliBenchOp::Allgather => vec![("allgather", CliBenchOp::Allgather)],
        CliBenchOp::Reducescatter => vec![("reducescatter", CliBenchOp::Reducescatter)],
        CliBenchOp::Alltoall => vec![("alltoall", CliBenchOp::Alltoall)],
        CliBenchOp::Broadcast => vec![("broadcast", CliBenchOp::Broadcast)],
        CliBenchOp::All => vec![
            ("allreduce", CliBenchOp::Allreduce),
            ("allgather", CliBenchOp::Allgather),
            ("reducescatter", CliBenchOp::Reducescatter),
            ("alltoall", CliBenchOp::Alltoall),
            ("broadcast", CliBenchOp::Broadcast),
        ],
    };

    let mut rows = Vec::new();
    let mut seq = 10u64;
    let mut final_hasher = Sha256::new();

    for (op_name, op_kind) in ops {
        for &raw_size in &args.sizes {
            let bytes = raw_size.max(align).div_ceil(align) * align;

            let dst_bytes = match op_kind {
                CliBenchOp::Allreduce | CliBenchOp::Alltoall | CliBenchOp::Broadcast => bytes,
                CliBenchOp::Allgather => bytes * world_usize,
                CliBenchOp::Reducescatter => bytes / world_usize,
                CliBenchOp::All => unreachable!(),
            };

            let mut samples_us = Vec::with_capacity(args.iters);
            if use_zero_copy {
                let BenchTransport::Rdma(uc) = &bench_transport else {
                    unreachable!("--zero-copy validated for RDMA");
                };
                let mut owned_pair = if metal_pinned.is_none() {
                    let s = uc.alloc_registered(bytes).map_err(|e| {
                        SuperalloyError::Config(format!("alloc registered src: {e}"))
                    })?;
                    let d = uc.alloc_registered(dst_bytes).map_err(|e| {
                        SuperalloyError::Config(format!("alloc registered dst: {e}"))
                    })?;
                    Some((s, d))
                } else {
                    None
                };
                let (src, dst) = if let Some((s, d)) = metal_pinned.as_mut() {
                    (s, d)
                } else {
                    let (s, d) = owned_pair.as_mut().unwrap();
                    (s, d)
                };
                fill_bench_input(dtype, args.rank, &mut src.as_mut_slice()[..bytes]);
                if op_kind == CliBenchOp::Broadcast && args.rank == 0 {
                    fill_bench_input(dtype, 0, &mut dst.as_mut_slice()[..dst_bytes]);
                }

                let run_zc = |s: &superalloy_lattice::RegisteredUcBuffer<'_, LiveRdma>,
                              d: &mut superalloy_lattice::RegisteredUcBuffer<'_, LiveRdma>|
                 -> Result<(), SuperalloyError> {
                    let s_id = s.region_id();
                    let d_id = d.region_id();
                    let s_sl = &s.as_slice()[..bytes];
                    let d_sl = &mut d.as_mut_slice()[..dst_bytes];
                    unsafe {
                        match op_kind {
                            CliBenchOp::Allreduce => {
                                uc.all_reduce_sum_registered_slices(dtype, s_id, s_sl, d_sl)
                            }
                            CliBenchOp::Allgather => {
                                uc.all_gather_registered_slices(s_id, s_sl, d_id, d_sl)
                            }
                            CliBenchOp::Reducescatter => {
                                uc.reduce_scatter_sum_registered_slices(dtype, s_id, s_sl, d_sl)
                            }
                            CliBenchOp::Alltoall => {
                                uc.all_to_all_registered_slices(s_id, s_sl, d_id, d_sl)
                            }
                            CliBenchOp::Broadcast => {
                                uc.broadcast_registered_slices(0, d_id, d_sl)
                            }
                            CliBenchOp::All => unreachable!(),
                        }
                    }
                    .map_err(|e| {
                        SuperalloyError::Config(format!("{op_name} zero-copy ({bytes} B) failed: {e}"))
                    })
                };

                coordinator
                    .barrier(seq)
                    .map_err(|e| SuperalloyError::Config(format!("pre-warmup barrier: {e}")))?;
                seq += 1;
                for _ in 0..args.warmup {
                    run_zc(src, dst)?;
                }
                coordinator
                    .barrier(seq)
                    .map_err(|e| SuperalloyError::Config(format!("pre-bench barrier: {e}")))?;
                seq += 1;
                transport
                    .barrier(seq)
                    .map_err(|e| SuperalloyError::Config(format!("pre-bench fabric barrier: {e}")))?;
                seq += 1;
                for _ in 0..args.iters {
                    let t0 = Instant::now();
                    run_zc(src, dst)?;
                    samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                let out_slice = &dst.as_slice()[..dst_bytes];
                if op_kind == CliBenchOp::Alltoall {
                    let shard = bytes / world_usize;
                    let check_len = shard.min(4096);
                    let mut exp = vec![0u8; bytes];
                    for src_r in 0..world_usize {
                        fill_bench_input(dtype, src_r as u32, &mut exp);
                        let off = (args.rank as usize) * shard;
                        if out_slice[src_r * shard..src_r * shard + check_len]
                            != exp[off..off + check_len]
                        {
                            return Err(SuperalloyError::Config(format!(
                                "alltoall zero-copy data mismatch from rank {src_r} ({bytes} B)"
                            )));
                        }
                    }
                    final_hasher.update(b"alltoall-verified");
                    final_hasher.update((bytes as u64).to_le_bytes());
                } else {
                    final_hasher.update(&out_slice[..out_slice.len().min(4096)]);
                }
            } else {
                let mut src = vec![0u8; bytes];
                fill_bench_input(dtype, args.rank, &mut src);
                let mut dst = vec![0u8; dst_bytes];
                if op_kind == CliBenchOp::Broadcast && args.rank == 0 {
                    fill_bench_input(dtype, 0, &mut dst);
                }

                let run_once = |s: &[u8], d: &mut [u8]| -> Result<(), SuperalloyError> {
                    match op_kind {
                        CliBenchOp::Allreduce => transport.all_reduce_sum(dtype, s, d),
                        CliBenchOp::Allgather => transport.all_gather(s, d),
                        CliBenchOp::Reducescatter => transport.reduce_scatter_sum(dtype, s, d),
                        CliBenchOp::Alltoall => transport.all_to_all(s, d),
                        CliBenchOp::Broadcast => transport.broadcast(0, d),
                        CliBenchOp::All => unreachable!(),
                    }
                    .map_err(|e| {
                        SuperalloyError::Config(format!("{op_name} ({bytes} B) failed: {e}"))
                    })
                };

                coordinator
                    .barrier(seq)
                    .map_err(|e| SuperalloyError::Config(format!("pre-warmup barrier: {e}")))?;
                seq += 1;
                for _ in 0..args.warmup {
                    run_once(&src, &mut dst)?;
                }
                coordinator
                    .barrier(seq)
                    .map_err(|e| SuperalloyError::Config(format!("pre-bench barrier: {e}")))?;
                seq += 1;
                // Tight data-plane barrier eliminates LAN/Wi-Fi TCP barrier skew (~4 ms) on iter 0!
                transport
                    .barrier(seq)
                    .map_err(|e| SuperalloyError::Config(format!("pre-bench fabric barrier: {e}")))?;
                seq += 1;
                for _ in 0..args.iters {
                    let t0 = Instant::now();
                    run_once(&src, &mut dst)?;
                    samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                if op_kind == CliBenchOp::Alltoall {
                    let shard = bytes / world_usize;
                    let check_len = shard.min(4096);
                    let mut exp = vec![0u8; bytes];
                    for src_r in 0..world_usize {
                        fill_bench_input(dtype, src_r as u32, &mut exp);
                        let off = (args.rank as usize) * shard;
                        if dst[src_r * shard..src_r * shard + check_len]
                            != exp[off..off + check_len]
                        {
                            return Err(SuperalloyError::Config(format!(
                                "alltoall data mismatch from rank {src_r} ({bytes} B)"
                            )));
                        }
                    }
                    final_hasher.update(b"alltoall-verified");
                    final_hasher.update((bytes as u64).to_le_bytes());
                } else {
                    final_hasher.update(&dst[..dst.len().min(4096)]);
                }
            }

            samples_us.sort_by(|a, b| a.total_cmp(b));
            let p50 = percentile_us(&samples_us, 0.50);
            let p95 = percentile_us(&samples_us, 0.95);
            let p99 = percentile_us(&samples_us, 0.99);
            let sec = (p50 * 1e-6).max(1e-12);
            let wf = args.world as f64;
            let (alg_bytes, bus_factor) = match op_kind {
                CliBenchOp::Allreduce => (bytes as f64, 2.0 * (wf - 1.0) / wf),
                CliBenchOp::Allgather => ((bytes * world_usize) as f64, (wf - 1.0) / wf),
                CliBenchOp::Reducescatter | CliBenchOp::Alltoall => (bytes as f64, (wf - 1.0) / wf),
                CliBenchOp::Broadcast => (bytes as f64, 1.0),
                CliBenchOp::All => unreachable!(),
            };
            let algbw_gbps = (alg_bytes / sec) / 1e9;
            let busbw_gbps = algbw_gbps * bus_factor;
            rows.push(BenchRow {
                op: op_name.to_string(),
                bytes,
                iters: args.iters,
                p50_us: p50,
                p95_us: p95,
                p99_us: p99,
                algbw_gbps,
                busbw_gbps,
                busbw_gbits: busbw_gbps * 8.0,
                est_122_collectives_ms: (p50 * 122.0) / 1000.0,
            });
        }
    }

    // Verify bit-exact cross-rank consensus over the output digest.
    let digest: [u8; 32] = final_hasher.finalize().into();
    let vote = RankConsensus {
        sequence: seq,
        status_code: 0,
        completion_digest: digest,
    };
    let agreed = coordinator
        .exchange_consensus(vote)
        .map_err(|e| SuperalloyError::Config(format!("final consensus failed: {e}")))?;

    if args.rank == 0 {
        let report = BenchReport {
            rank: args.rank,
            world: args.world,
            transport: format!("{resolved_transport:?}").to_lowercase(),
            dtype: format!("{:?}", args.dtype).to_lowercase(),
            rails_per_peer: transport.rail_count(),
            multi_rail_min_bytes: args.multi_rail_min_bytes,
            fabric_check_passed: true,
            consensus_digest_hex: hex::encode(agreed.completion_digest),
            rows,
        };
        if args.json {
            let out = serde_json::to_string_pretty(&report)
                .map_err(|e| SuperalloyError::Config(format!("serialize report: {e}")))?;
            println!("{out}");
        } else {
            println!(
                "=== superalloy lattice bench (world={}, transport={}, rails={}, dtype={}, stripe>={}B) ===",
                report.world,
                report.transport,
                report.rails_per_peer,
                report.dtype,
                report.multi_rail_min_bytes
            );
            println!(
                "FABRIC_CHECK: PASS | {}cross-rank consensus: PASS ({})",
                if args.metal {
                    "METAL4_ZERO_COPY_DMA: PASS | "
                } else {
                    ""
                },
                &report.consensus_digest_hex[..16]
            );
            println!(
                "{:<14} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12}",
                "op", "bytes", "p50 (us)", "p95 (us)", "p99 (us)", "bus GB/s", "bus Gb/s", "122x (ms)"
            );
            for r in &report.rows {
                println!(
                    "{:<14} {:>10} {:>10.1} {:>10.1} {:>10.1} {:>10.2} {:>10.2} {:>12.2}",
                    r.op,
                    r.bytes,
                    r.p50_us,
                    r.p95_us,
                    r.p99_us,
                    r.busbw_gbps,
                    r.busbw_gbits,
                    r.est_122_collectives_ms
                );
            }
        }
    }
    coordinator.shutdown();
    Ok(())
}

/// Live Metal 4 GPU <-> TB5 RDMA direct zero-copy coherence test:
/// 1. Allocates real `MTLStorageModeShared` GPU buffers (`src`, `dst`, `verify`, 64 KiB each).
/// 2. Pins `src` and `dst` directly with the TB5 RDMA HCA via `register_external`.
/// 3. Runs Metal 4 GPU `BufferFill` (`src` = `0x11 + rank * 0x11`) -> `MTLSharedEvent` wait ->
///    Zero-Copy TB5 RDMA `AllReduceSum(U8)` directly out of `src` into `dst` -> Release fence ->
///    Metal 4 GPU `BufferCopy` (`dst` -> `verify`) -> `MTLSharedEvent` wait -> verifies every byte!
fn verify_metal4_gpu_to_tb5_dma(
    device: &superalloy_quench::Device,
    uc: &UcCollectiveTransport<LiveRdma>,
    rank: u32,
    world: u32,
) -> Result<(), SuperalloyError> {
    use superalloy_quench::{BarrierMode, Program};

    const LEN: usize = 64 * 1024;
    let queue = device
        .create_queue("superalloy.lattice.metal_verify")
        .map_err(|e| SuperalloyError::Config(format!("Metal create_queue: {e}")))?;
    let alloc = device
        .create_allocator("superalloy.lattice.metal_verify.alloc")
        .map_err(|e| SuperalloyError::Config(format!("Metal create_allocator: {e}")))?;
    let cb0 = device
        .create_command_buffer("superalloy.lattice.metal_verify.cb0")
        .map_err(|e| SuperalloyError::Config(format!("Metal create_command_buffer: {e}")))?;
    let cb1 = device
        .create_command_buffer("superalloy.lattice.metal_verify.cb1")
        .map_err(|e| SuperalloyError::Config(format!("Metal create_command_buffer: {e}")))?;
    let gpu_ev = device
        .create_shared_event(0)
        .map_err(|e| SuperalloyError::Config(format!("Metal create_shared_event: {e}")))?;

    let src_mtl = device
        .alloc_buffer(LEN)
        .map_err(|e| SuperalloyError::Config(format!("Metal alloc src: {e}")))?;
    let dst_mtl = device
        .alloc_buffer(LEN)
        .map_err(|e| SuperalloyError::Config(format!("Metal alloc dst: {e}")))?;
    let verify_mtl = device
        .alloc_buffer(LEN)
        .map_err(|e| SuperalloyError::Config(format!("Metal alloc verify: {e}")))?;

    let res_set = device
        .create_residency_set(8, "superalloy.lattice.metal_verify.res")
        .map_err(|e| SuperalloyError::Config(format!("Metal residency set: {e}")))?;
    res_set
        .add_buffers(&[&src_mtl, &dst_mtl, &verify_mtl])
        .and_then(|()| res_set.commit())
        .and_then(|()| res_set.request_residency())
        .and_then(|()| queue.add_residency_set(&res_set))
        .map_err(|e| SuperalloyError::Config(format!("Metal residency commit: {e}")))?;

    let fill_byte = ((rank + 1) * 0x11) as u8;
    let mut seg0 = Program::with_capacity(1, 0);
    seg0.push_buffer_fill(&src_mtl, 0, LEN as u32, fill_byte, BarrierMode::DeviceFlush);

    let mut seg1 = Program::with_capacity(1, 0);
    seg1.push_buffer_copy(&dst_mtl, 0, &verify_mtl, 0, LEN as u32, BarrierMode::DeviceFlush);

    // Pin Metal `MTLStorageModeShared` GPU buffers directly onto the TB5 RDMA HCA.
    let src_reg = unsafe { uc.register_external(src_mtl.contents_ptr(), LEN) }.map_err(|e| {
        SuperalloyError::Config(format!("TB5 RDMA pin on Metal src buffer failed: {e}"))
    })?;
    let mut dst_reg = unsafe { uc.register_external(dst_mtl.contents_ptr(), LEN) }.map_err(|e| {
        SuperalloyError::Config(format!("TB5 RDMA pin on Metal dst buffer failed: {e}"))
    })?;

    // GPU Segment 0: fill `src_mtl` on Metal GPU and signal `gpu_ev = 1`.
    queue
        .submit_program_raw(
            &alloc,
            &[cb0.raw_ptr()],
            0,
            &[],
            &seg0,
            None,
            Some((&gpu_ev, 1)),
            None,
        )
        .map_err(|e| SuperalloyError::Config(format!("Metal seg0 submit: {e}")))?;
    gpu_ev
        .wait(1, 10_000)
        .map_err(|e| SuperalloyError::Config(format!("Metal seg0 wait: {e}")))?;

    // Zero-Copy TB5 RDMA AllReduceSum(U8) directly out of `src_mtl` into `dst_mtl`.
    uc.all_reduce_sum_registered(CollectiveDtype::U8, &src_reg, &mut dst_reg)
        .map_err(|e| SuperalloyError::Config(format!("Metal zero-copy RDMA AllReduce failed: {e}")))?;
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

    // GPU Segment 1: copy RDMA output `dst_mtl` -> `verify_mtl` on Metal GPU and signal `gpu_ev = 2`.
    queue
        .submit_program_raw(
            &alloc,
            &[cb1.raw_ptr()],
            0,
            &[],
            &seg1,
            None,
            Some((&gpu_ev, 2)),
            None,
        )
        .map_err(|e| SuperalloyError::Config(format!("Metal seg1 submit: {e}")))?;
    gpu_ev
        .wait(2, 10_000)
        .map_err(|e| SuperalloyError::Config(format!("Metal seg1 wait: {e}")))?;

    // Explicitly deregister RDMA MRs BEFORE Metal buffers drop.
    drop(src_reg);
    drop(dst_reg);

    let expected: u8 = (0..world).map(|r| ((r + 1) * 0x11) as u8).fold(0u8, u8::wrapping_add);
    if !verify_mtl.as_bytes().iter().all(|&b| b == expected) {
        return Err(SuperalloyError::Config(format!(
            "Metal 4 GPU <-> TB5 RDMA zero-copy coherence mismatch (expected 0x{expected:02x}, got 0x{:02x})",
            verify_mtl.as_bytes()[0]
        )));
    }
    Ok(())
}
