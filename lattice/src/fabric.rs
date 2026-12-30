//! Thunderbolt 5 fabric discovery, multi-rail QP budgeting, and L2 bridge-loop preflight checks.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::net::Ipv4Addr;
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::error::LatticeError;

/// Maximum parallel point-to-point rails supported per peer pair.
///
/// Sized for 3-cable M5 Pro <-> M5 Ultra links and up to 6-cable M5 Ultra <-> M5 Ultra links.
pub const MAX_RAILS: usize = 6;

/// Hardware ceiling of unreliable-connection (UC) queue pairs per host on macOS TB5 RDMA.
pub const MAX_UC_QPS_PER_HOST: usize = 10;

/// Physical fabric wiring shape across cluster ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FabricShape {
    /// Direct point-to-point cables between 2 ranks (`1..=6` parallel rails).
    PointToPoint,
    /// Full mesh where every rank has direct cable(s) to every other rank (`2..=4` ranks).
    FullMesh,
    /// Closed bidirectional ring where every rank connects to its left/right neighbors (`3..=16` ranks).
    Ring,
}

/// Validated per-rank rail and UC QP budget plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RailPlan {
    pub world_size: u32,
    pub rails_per_peer: usize,
    pub shape: FabricShape,
    pub qps_per_rank: usize,
}

impl RailPlan {
    /// Validate that `world_size`, `rails_per_peer`, and `shape` fit within macOS TB5 UC QP limits.
    pub fn plan(
        world_size: u32,
        rails_per_peer: usize,
        shape: FabricShape,
    ) -> Result<Self, LatticeError> {
        if world_size < 2 || world_size > 16 || !world_size.is_power_of_two() {
            return Err(LatticeError::InvalidTopology(format!(
                "multi-rank fabric requires power-of-two world_size in 2..=16, got {world_size}"
            )));
        }
        if rails_per_peer == 0 || rails_per_peer > MAX_RAILS {
            return Err(LatticeError::InvalidTopology(format!(
                "rails_per_peer {rails_per_peer} must be in 1..={MAX_RAILS}"
            )));
        }
        let direct_peers: usize = match shape {
            FabricShape::PointToPoint => {
                if world_size != 2 {
                    return Err(LatticeError::InvalidTopology(format!(
                        "point_to_point fabric requires world_size == 2, got {world_size}"
                    )));
                }
                1
            }
            FabricShape::FullMesh => (world_size - 1) as usize,
            FabricShape::Ring => {
                if world_size == 2 {
                    1
                } else {
                    2
                }
            }
        };
        let qps_per_rank = direct_peers * rails_per_peer;
        if qps_per_rank > MAX_UC_QPS_PER_HOST {
            return Err(LatticeError::InvalidTopology(format!(
                "{shape:?} with world_size={world_size} and {rails_per_peer} rails/peer requires \
                 {qps_per_rank} UC QPs per rank, exceeding macOS TB5 RDMA limit of {MAX_UC_QPS_PER_HOST}"
            )));
        }
        Ok(Self {
            world_size,
            rails_per_peer,
            shape,
            qps_per_rank,
        })
    }
}

/// Active local network interface discovered on the host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalInterface {
    pub name: String,
    pub ipv4: Option<Ipv4Addr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ipv4_netmask: Option<Ipv4Addr>,
    pub active: bool,
    pub is_rdma_netif: bool,
    pub is_bridge_member: bool,
}

/// Status of macOS's default Thunderbolt Bridge (`bridge0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeStatus {
    pub present: bool,
    pub up: bool,
    pub members: Vec<String>,
    pub loop_hazard: bool,
}

/// Local TB5 and RDMA fabric diagnostics snapshot produced by `superalloy lattice probe`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FabricDiagnostics {
    pub hostname: String,
    pub rdma_ctl_status: String,
    pub librdma_loadable: bool,
    pub rdma_devices: Vec<String>,
    pub bridge0: BridgeStatus,
    pub interfaces: Vec<LocalInterface>,
    pub warnings: Vec<String>,
}

impl FabricDiagnostics {
    /// Collect a read-only local diagnostic snapshot without mutating OS or network state.
    pub fn probe() -> Self {
        let hostname = run_stdout("hostname", &[])
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unknown".to_string());

        let rdma_ctl_status = run_stdout("rdma_ctl", &["status"])
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unavailable".to_string());

        let librdma_loadable = crate::rdma::ensure_librdma().is_ok();
        let rdma_devices = crate::rdma::list_live_rdma_devices().unwrap_or_default();

        let ifconfig_out = run_stdout("ifconfig", &["-a"]).unwrap_or_default();
        let (bridge0, interfaces) = parse_ifconfig_snapshot(&ifconfig_out);

        let mut warnings = Vec::new();
        if bridge0.loop_hazard {
            let member_flags = bridge0
                .members
                .iter()
                .map(|m| format!("deletem {m}"))
                .collect::<Vec<_>>()
                .join(" ");
            warnings.push(format!(
                "L2 LOOP HAZARD: bridge0 is UP with {} active members ({}). This causes a \
                 high-rate broadcast storm across parallel Thunderbolt 5 cables. Fix immediately: \
                 `sudo ifconfig bridge0 {member_flags} && sudo ifconfig bridge0 down && sudo ifconfig bridge0 destroy`",
                bridge0.members.len(),
                bridge0.members.join(", ")
            ));
        }
        if rdma_ctl_status != "enabled" {
            warnings.push(format!(
                "RDMA over Thunderbolt is `{rdma_ctl_status}` (`ibv_devices` empty). Multi-rail \
                 TCP transport works immediately; for native TB5 RDMA reboot into macOS Recovery \
                 and run `rdma_ctl enable`."
            ));
        } else if rdma_devices.is_empty() {
            warnings.push(
                "rdma_ctl is enabled but no `rdma_*` devices were enumerated; verify TB5 cables \
                 are connected and interfaces carry IPv4 addresses."
                    .to_string(),
            );
        }

        Self {
            hostname,
            rdma_ctl_status,
            librdma_loadable,
            rdma_devices,
            bridge0,
            interfaces,
            warnings,
        }
    }

    /// Return candidate active point-to-point link-local or private IPv4 interfaces suitable as rails.
    pub fn active_ipv4_interfaces(&self) -> Vec<&LocalInterface> {
        self.interfaces
            .iter()
            .filter(|iface| iface.active && iface.ipv4.is_some())
            .collect()
    }
}

fn run_stdout(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn parse_ifconfig_netmask(token: &str) -> Option<Ipv4Addr> {
    if let Some(hex_str) = token.strip_prefix("0x").or_else(|| token.strip_prefix("0X")) {
        u32::from_str_radix(hex_str, 16).ok().map(Ipv4Addr::from)
    } else {
        token.parse::<Ipv4Addr>().ok()
    }
}

/// Parse `ifconfig -a` output into `bridge0` loop-hazard status and active interface metadata.
pub fn parse_ifconfig_snapshot(text: &str) -> (BridgeStatus, Vec<LocalInterface>) {
    let mut bridge0 = BridgeStatus {
        present: false,
        up: false,
        members: Vec::new(),
        loop_hazard: false,
    };
    let mut interfaces = Vec::new();
    let mut current_name: Option<String> = None;
    let mut current_up = false;
    let mut current_active = false;
    let mut current_ipv4: Option<Ipv4Addr> = None;
    let mut current_netmask: Option<Ipv4Addr> = None;
    let mut current_members: Vec<String> = Vec::new();

    let flush = |name: Option<String>,
                 up: bool,
                 active: bool,
                 ipv4: Option<Ipv4Addr>,
                 ipv4_netmask: Option<Ipv4Addr>,
                 members: Vec<String>,
                 bridge0: &mut BridgeStatus,
                 interfaces: &mut Vec<LocalInterface>| {
        let Some(name) = name else {
            return;
        };
        if name == "bridge0" {
            bridge0.present = true;
            bridge0.up = up;
            bridge0.members = members;
            return;
        }
        if name.starts_with("en") || name.starts_with("anri") {
            interfaces.push(LocalInterface {
                is_rdma_netif: name.starts_with("anri"),
                is_bridge_member: false,
                name,
                ipv4,
                ipv4_netmask,
                active,
            });
        }
    };

    for line in text.lines() {
        if !line.starts_with('\t') && !line.starts_with(' ') {
            flush(
                current_name.take(),
                current_up,
                current_active,
                current_ipv4.take(),
                current_netmask.take(),
                std::mem::take(&mut current_members),
                &mut bridge0,
                &mut interfaces,
            );
            if let Some((iface, rest)) = line.split_once(':') {
                current_name = Some(iface.trim().to_string());
                current_up = rest.contains("<UP") || rest.contains(",UP,") || rest.contains(",UP>");
                current_active = false;
                current_ipv4 = None;
                current_netmask = None;
            }
            continue;
        }
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("status:") {
            current_active = rest.trim() == "active";
        } else if let Some(rest) = trimmed.strip_prefix("inet ") {
            let mut tokens = rest.split_whitespace();
            if let Some(ip_str) = tokens.next()
                && let Ok(ip) = ip_str.parse::<Ipv4Addr>()
            {
                current_ipv4 = Some(ip);
                current_netmask = None;
                while let Some(tok) = tokens.next() {
                    if tok == "netmask" {
                        current_netmask = tokens.next().and_then(parse_ifconfig_netmask);
                        break;
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("member:")
            && let Some(member) = rest.split_whitespace().next()
        {
            current_members.push(member.to_string());
        }
    }
    flush(
        current_name,
        current_up,
        current_active,
        current_ipv4,
        current_netmask,
        current_members,
        &mut bridge0,
        &mut interfaces,
    );

    let mut active_bridge_members = 0usize;
    for iface in &mut interfaces {
        if bridge0.members.iter().any(|m| m == &iface.name) {
            iface.is_bridge_member = true;
            if iface.active {
                active_bridge_members += 1;
            }
        }
    }
    bridge0.loop_hazard = bridge0.present && bridge0.up && active_bridge_members >= 2;
    (bridge0, interfaces)
}

// ============================================================================
// Multi-Mac Thunderbolt 5 Cable Auto-Discovery & Point-to-Point /30 Planner
// ============================================================================

/// One physical Thunderbolt 5 port discovered from `system_profiler SPThunderboltDataType -json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThunderboltPort {
    pub receptacle: String,
    pub iface: String,
    pub speed: String,
    pub local_uuid: String,
    pub peer_uuid: Option<String>,
    pub peer_device: Option<String>,
}

/// Raw discovery snapshot collected from one Mac in a cluster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostTbSnapshot {
    pub host: String,
    pub rdma_ctl_status: String,
    pub rdma_devices: Vec<String>,
    pub bridge0_members: Vec<String>,
    pub ports: Vec<ThunderboltPort>,
}

/// One matched physical Thunderbolt 5 cable between two cluster ranks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CableLink {
    pub link_index: usize,
    pub rank_a: usize,
    pub host_a: String,
    pub iface_a: String,
    pub ip_a: Ipv4Addr,
    pub rank_b: usize,
    pub host_b: String,
    pub iface_b: String,
    pub ip_b: Ipv4Addr,
    pub speed: String,
}

/// Per-interface IP assignment on one host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostLinkAssignment {
    pub iface: String,
    pub rdma_device: String,
    pub local_ip: Ipv4Addr,
    pub peer_rank: usize,
    pub peer_host: String,
    pub peer_iface: String,
    pub peer_ip: Ipv4Addr,
    pub speed: String,
}

/// Deterministic setup plan generated for one host in the cluster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostSetupPlan {
    pub rank: usize,
    pub host: String,
    pub rdma_ctl_status: String,
    pub rdma_devices: Vec<String>,
    pub bridge0_members: Vec<String>,
    pub links: Vec<HostLinkAssignment>,
    pub commands: Vec<String>,
}

/// Full multi-Mac Thunderbolt 5 cable map and per-host setup plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterSetupPlan {
    pub subnet_prefix: String,
    pub links: Vec<CableLink>,
    pub hosts: Vec<HostSetupPlan>,
}

/// Desired physical link topology for multi-host Thunderbolt 5 fleet planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FleetTopology {
    /// Automatically pick point-to-point/full-mesh for `2..=4` hosts (or infer from live UUID
    /// cable wiring), falling back to a closed ring for larger fleets.
    Auto,
    /// Point-to-point (`2` hosts) or full mesh (`3..=4` hosts) connecting every unordered host pair
    /// `(src_rank < dst_rank)` with `cables_per_pair` disjoint `/30` subnets.
    Mesh,
    /// Closed ring connecting adjacent neighbors `(r, (r + 1) % N)` with `cables_per_pair`
    /// disjoint `/30` subnets per edge.
    Ring,
}

/// One deterministic `/30` point-to-point subnet slot between two fleet ranks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetSubnetLink {
    /// 1-based third IPv4 octet (`<prefix>.<subnet_id>.{1,2}/30`).
    pub subnet_id: u8,
    /// Lower-numbered rank (always receives `.1`).
    pub src_rank: usize,
    /// Higher-numbered rank (always receives `.2`).
    pub dst_rank: usize,
    /// Zero-based cable index within this `(src_rank, dst_rank)` pair.
    pub cable_idx: usize,
    /// IPv4 address assigned to `src_rank` (`<prefix>.<subnet_id>.1`).
    pub src_ip: Ipv4Addr,
    /// IPv4 address assigned to `dst_rank` (`<prefix>.<subnet_id>.2`).
    pub dst_ip: Ipv4Addr,
    /// Deterministic local port slot index on `src_rank` (`0..required_ports_per_host`).
    pub src_port_slot: usize,
    /// Deterministic local port slot index on `dst_rank` (`0..required_ports_per_host`).
    pub dst_port_slot: usize,
}

/// Pure deterministic multi-host `/30` subnet allocation plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetSubnetPlan {
    pub host_count: usize,
    pub topology: FleetTopology,
    pub cables_per_pair: usize,
    pub required_ports_per_host: usize,
    pub subnet_prefix: String,
    pub links: Vec<FleetSubnetLink>,
}

/// Full multi-host fleet Thunderbolt 5 setup plan with topology resolution and preflight hazards.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetSetupPlan {
    pub topology: FleetTopology,
    pub cables_per_pair: usize,
    pub required_ports_per_host: usize,
    pub subnet_prefix: String,
    /// True when no inter-host Thunderbolt `domain_uuid_key` cables matched and local ports were
    /// assigned in deterministic receptacle order instead. Callers must refuse `--apply` when true.
    pub used_receptacle_fallback: bool,
    pub bridge0_hazard_hosts: Vec<String>,
    pub warnings: Vec<String>,
    pub links: Vec<CableLink>,
    pub hosts: Vec<HostSetupPlan>,
}

fn parse_subnet_prefix(subnet_prefix: &str) -> Result<(u8, u8), LatticeError> {
    let parts: Vec<&str> = subnet_prefix.split('.').collect();
    if parts.len() != 2 {
        return Err(LatticeError::InvalidTopology(format!(
            "subnet_prefix '{subnet_prefix}' must be two IPv4 octets (e.g. '10.200')"
        )));
    }
    let oct0: u8 = parts[0].parse().map_err(|_| {
        LatticeError::InvalidTopology(format!("invalid first octet in '{subnet_prefix}'"))
    })?;
    let oct1: u8 = parts[1].parse().map_err(|_| {
        LatticeError::InvalidTopology(format!("invalid second octet in '{subnet_prefix}'"))
    })?;
    Ok((oct0, oct1))
}

fn build_bridge0_teardown_command() -> String {
    "for m in $(ifconfig bridge0 2>/dev/null | awk '/member:/{print $2}'); do \
     sudo ifconfig bridge0 deletem \"$m\"; done; \
     sudo ifconfig bridge0 down 2>/dev/null || true; \
     sudo ifconfig bridge0 destroy 2>/dev/null || true"
        .to_string()
}

fn topology_edges(host_count: usize, topology: FleetTopology) -> Vec<(usize, usize)> {
    match topology {
        FleetTopology::Mesh | FleetTopology::Auto => {
            let mut pairs = Vec::with_capacity(host_count * (host_count - 1) / 2);
            for src in 0..host_count {
                for dst in (src + 1)..host_count {
                    pairs.push((src, dst));
                }
            }
            pairs
        }
        FleetTopology::Ring => {
            if host_count == 2 {
                vec![(0, 1)]
            } else {
                (0..host_count)
                    .map(|r| {
                        let next = (r + 1) % host_count;
                        (r.min(next), r.max(next))
                    })
                    .collect()
            }
        }
    }
}

/// Plan deterministic non-overlapping `/30` full-mesh subnets under `10.200.<subnet_id>.{1,2}/30`.
///
/// - **2-node (`host_count == 2`, `1..=6` cables):** assigns `10.200.{1..=K}.{1,2}/30`, preserving
///   exact 2-node behavior.
/// - **3-node & 4-node Full-Mesh (`host_count` in `3..=4`):** assigns a unique `/30` subnet to
///   every `(src_rank < dst_rank, cable_idx)` pair with lower rank = `.1` and higher rank = `.2`.
pub fn plan_fleet_mesh_subnets(
    host_count: usize,
    cables_per_pair: usize,
) -> Result<FleetSubnetPlan, LatticeError> {
    plan_fleet_subnets(host_count, cables_per_pair, FleetTopology::Mesh, "10.200")
}

/// Plan deterministic non-overlapping `/30` point-to-point subnets for a multi-host fleet in
/// `Mesh` (2..=4 hosts) or `Ring` (`2..=16` hosts) topology.
pub fn plan_fleet_subnets(
    host_count: usize,
    cables_per_pair: usize,
    topology: FleetTopology,
    subnet_prefix: &str,
) -> Result<FleetSubnetPlan, LatticeError> {
    if host_count < 2 {
        return Err(LatticeError::InvalidTopology(format!(
            "fleet subnet planning requires at least 2 hosts, got {host_count}"
        )));
    }
    if cables_per_pair == 0 || cables_per_pair > MAX_RAILS {
        return Err(LatticeError::InvalidTopology(format!(
            "cables_per_pair {cables_per_pair} must be in 1..={MAX_RAILS}"
        )));
    }
    let (oct0, oct1) = parse_subnet_prefix(subnet_prefix)?;

    let resolved = match topology {
        FleetTopology::Auto => {
            if host_count <= 4 {
                FleetTopology::Mesh
            } else {
                FleetTopology::Ring
            }
        }
        other => other,
    };

    let direct_peers = match resolved {
        FleetTopology::Mesh => {
            if host_count > 4 {
                return Err(LatticeError::InvalidTopology(format!(
                    "full-mesh TB5 topology supports 2..=4 hosts (got {host_count}); use --topology ring for larger fleets"
                )));
            }
            host_count - 1
        }
        FleetTopology::Ring => {
            if host_count > crate::topology::MAX_WORLD_SIZE as usize {
                return Err(LatticeError::InvalidTopology(format!(
                    "ring TB5 topology supports 2..={} hosts, got {host_count}",
                    crate::topology::MAX_WORLD_SIZE
                )));
            }
            if host_count == 2 { 1 } else { 2 }
        }
        FleetTopology::Auto => unreachable!(),
    };

    let required_ports_per_host = direct_peers * cables_per_pair;
    if required_ports_per_host > MAX_UC_QPS_PER_HOST {
        return Err(LatticeError::InvalidTopology(format!(
            "{resolved:?} topology with {host_count} hosts and {cables_per_pair} cable(s)/pair \
             requires {required_ports_per_host} ports/QPs per host, exceeding macOS TB5 RDMA limit of {MAX_UC_QPS_PER_HOST}"
        )));
    }

    let pairs = topology_edges(host_count, resolved);
    let total_links = pairs.len() * cables_per_pair;
    if total_links > 250 {
        return Err(LatticeError::InvalidTopology(format!(
            "exceeded maximum /30 subnet count (250 cables), requested {total_links}"
        )));
    }

    let mut next_slot = vec![0usize; host_count];
    let mut links = Vec::with_capacity(total_links);
    let mut subnet_id = 1u8;
    for (src_rank, dst_rank) in pairs {
        for cable_idx in 0..cables_per_pair {
            let src_port_slot = next_slot[src_rank];
            let dst_port_slot = next_slot[dst_rank];
            next_slot[src_rank] += 1;
            next_slot[dst_rank] += 1;

            links.push(FleetSubnetLink {
                subnet_id,
                src_rank,
                dst_rank,
                cable_idx,
                src_ip: Ipv4Addr::new(oct0, oct1, subnet_id, 1),
                dst_ip: Ipv4Addr::new(oct0, oct1, subnet_id, 2),
                src_port_slot,
                dst_port_slot,
            });
            subnet_id += 1;
        }
    }

    Ok(FleetSubnetPlan {
        host_count,
        topology: resolved,
        cables_per_pair,
        required_ports_per_host,
        subnet_prefix: subnet_prefix.to_string(),
        links,
    })
}

/// Parse `networksetup -listallhardwareports` into `Hardware Port -> Device` (e.g. `"Thunderbolt 1" -> "en1"`).
pub fn parse_hardware_ports(text: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let mut current_port: Option<String> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Hardware Port:") {
            current_port = Some(rest.trim().to_string());
        } else if let Some(rest) = trimmed.strip_prefix("Device:")
            && let Some(port) = current_port.take()
        {
            map.insert(port, rest.trim().to_string());
        }
    }
    map
}

/// Parse `system_profiler SPThunderboltDataType -json` paired with `parse_hardware_ports`.
pub fn parse_thunderbolt_ports(
    sp_json: &str,
    hw_ports: &BTreeMap<String, String>,
) -> Result<Vec<ThunderboltPort>, LatticeError> {
    let root: serde_json::Value = serde_json::from_str(sp_json)?;
    let Some(buses) = root
        .get("SPThunderboltDataType")
        .and_then(|v| v.as_array())
    else {
        return Ok(Vec::new());
    };
    let mut ports = Vec::new();
    for bus in buses {
        let Some(local_uuid) = bus.get("domain_uuid_key").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(tag) = bus.get("receptacle_1_tag") else {
            continue;
        };
        let Some(receptacle) = tag.get("receptacle_id_key").and_then(|v| v.as_str()) else {
            continue;
        };
        let speed = tag
            .get("current_speed_key")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let hw_key = format!("Thunderbolt {receptacle}");
        let Some(iface) = hw_ports.get(&hw_key) else {
            continue;
        };
        let mut peer_uuid = None;
        let mut peer_device = None;
        if let Some(items) = bus.get("_items").and_then(|v| v.as_array()) {
            for item in items {
                if let Some(pu) = item.get("domain_uuid_key").and_then(|v| v.as_str()) {
                    peer_uuid = Some(pu.to_string());
                    peer_device = item
                        .get("device_name_key")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                    break;
                }
            }
        }
        ports.push(ThunderboltPort {
            receptacle: receptacle.to_string(),
            iface: iface.clone(),
            speed,
            local_uuid: local_uuid.to_string(),
            peer_uuid,
            peer_device,
        });
    }
    ports.sort_by(|a, b| a.receptacle.cmp(&b.receptacle).then(a.iface.cmp(&b.iface)));
    Ok(ports)
}

/// Match Thunderbolt 5 cables across `snapshots` by `domain_uuid_key` and plan disjoint `/30`
/// subnets (`<a.b>.<cable>.1/30 <-> <a.b>.<cable>.2/30`) plus `bridge0` teardown commands.
pub fn plan_cluster_tb5_links(
    snapshots: &[HostTbSnapshot],
    subnet_prefix: &str,
) -> Result<ClusterSetupPlan, LatticeError> {
    if snapshots.len() < 2 {
        return Err(LatticeError::InvalidTopology(
            "cluster TB5 setup requires at least 2 hosts".to_string(),
        ));
    }
    let (oct0, oct1) = parse_subnet_prefix(subnet_prefix)?;

    // Reverse index: port domain_uuid_key -> (rank_idx, port_idx).
    let mut uuid_index: HashMap<&str, (usize, usize)> = HashMap::new();
    for (rank, snap) in snapshots.iter().enumerate() {
        for (p_idx, port) in snap.ports.iter().enumerate() {
            uuid_index.insert(port.local_uuid.as_str(), (rank, p_idx));
        }
    }

    let mut matched_ports: HashSet<(usize, usize)> = HashSet::new();
    let mut links = Vec::new();
    let mut per_host_links: Vec<Vec<HostLinkAssignment>> = vec![Vec::new(); snapshots.len()];

    for (rank_a, snap_a) in snapshots.iter().enumerate() {
        for (p_a, port_a) in snap_a.ports.iter().enumerate() {
            if matched_ports.contains(&(rank_a, p_a)) {
                continue;
            }
            let Some(peer_uuid) = port_a.peer_uuid.as_deref() else {
                continue;
            };
            let Some(&(rank_b, p_b)) = uuid_index.get(peer_uuid) else {
                continue;
            };
            if rank_a == rank_b || matched_ports.contains(&(rank_b, p_b)) {
                continue;
            }
            let port_b = &snapshots[rank_b].ports[p_b];
            let link_idx = links.len() + 1;
            if link_idx > 250 {
                return Err(LatticeError::InvalidTopology(
                    "exceeded maximum /30 subnet count (250 cables)".to_string(),
                ));
            }
            let ip_a = Ipv4Addr::new(oct0, oct1, link_idx as u8, 1);
            let ip_b = Ipv4Addr::new(oct0, oct1, link_idx as u8, 2);
            let speed = port_a.speed.clone();

            matched_ports.insert((rank_a, p_a));
            matched_ports.insert((rank_b, p_b));

            links.push(CableLink {
                link_index: link_idx,
                rank_a,
                host_a: snap_a.host.clone(),
                iface_a: port_a.iface.clone(),
                ip_a,
                rank_b,
                host_b: snapshots[rank_b].host.clone(),
                iface_b: port_b.iface.clone(),
                ip_b,
                speed: speed.clone(),
            });

            per_host_links[rank_a].push(HostLinkAssignment {
                iface: port_a.iface.clone(),
                rdma_device: format!("rdma_{}", port_a.iface),
                local_ip: ip_a,
                peer_rank: rank_b,
                peer_host: snapshots[rank_b].host.clone(),
                peer_iface: port_b.iface.clone(),
                peer_ip: ip_b,
                speed: speed.clone(),
            });
            per_host_links[rank_b].push(HostLinkAssignment {
                iface: port_b.iface.clone(),
                rdma_device: format!("rdma_{}", port_b.iface),
                local_ip: ip_b,
                peer_rank: rank_a,
                peer_host: snap_a.host.clone(),
                peer_iface: port_a.iface.clone(),
                peer_ip: ip_a,
                speed,
            });
        }
    }

    let mut hosts = Vec::with_capacity(snapshots.len());
    let teardown_cmd = build_bridge0_teardown_command();
    for (rank, snap) in snapshots.iter().enumerate() {
        let mut cmds = Vec::new();
        cmds.push(teardown_cmd.clone());
        for assign in &per_host_links[rank] {
            cmds.push(format!(
                "sudo ifconfig {} inet {} netmask 255.255.255.252 up",
                assign.iface, assign.local_ip
            ));
        }
        hosts.push(HostSetupPlan {
            rank,
            host: snap.host.clone(),
            rdma_ctl_status: snap.rdma_ctl_status.clone(),
            rdma_devices: snap.rdma_devices.clone(),
            bridge0_members: snap.bridge0_members.clone(),
            links: per_host_links[rank].clone(),
            commands: cmds,
        });
    }

    Ok(ClusterSetupPlan {
        subnet_prefix: subnet_prefix.to_string(),
        links,
        hosts,
    })
}

/// Plan a deterministic multi-host TB5 Mesh or Ring `/30` setup across `snapshots`, mapping each
/// host's local TB5 ports in deterministic order while detecting port-count mismatches and
/// `bridge0` L2 loop hazards before applying.
///
/// When inter-host `domain_uuid_key` cables are discovered across `snapshots`, physical cables are
/// matched strictly by UUID and validated against the resolved topology and `cables_per_pair`.
/// When no peer UUIDs are present (for example during offline planning or before cables are
/// bridged), local TB5 ports are mapped in deterministic `(receptacle, iface)` order after
/// verifying every host has enough TB5 ports.
pub fn plan_fleet_tb5_setup(
    snapshots: &[HostTbSnapshot],
    topology: FleetTopology,
    cables_per_pair: Option<usize>,
    subnet_prefix: &str,
) -> Result<FleetSetupPlan, LatticeError> {
    let host_count = snapshots.len();
    if host_count < 2 {
        return Err(LatticeError::InvalidTopology(
            "fleet TB5 setup requires at least 2 hosts".to_string(),
        ));
    }
    let _ = parse_subnet_prefix(subnet_prefix)?;

    // Canonicalize each host's port ordering deterministically by `(receptacle, iface)`.
    let sorted_ports: Vec<Vec<ThunderboltPort>> = snapshots
        .iter()
        .map(|snap| {
            let mut ports = snap.ports.clone();
            ports.sort_by(|a, b| a.receptacle.cmp(&b.receptacle).then(a.iface.cmp(&b.iface)));
            ports
        })
        .collect();

    // Preflight `bridge0` loop hazard detection across all hosts.
    let mut bridge0_hazard_hosts = Vec::new();
    let mut warnings = Vec::new();
    for snap in snapshots {
        if snap.bridge0_members.len() >= 2 {
            bridge0_hazard_hosts.push(snap.host.clone());
            warnings.push(format!(
                "L2 LOOP HAZARD on '{}': bridge0 has {} members ({}); bridge0 teardown will run before bringing up /30 TB5 links",
                snap.host,
                snap.bridge0_members.len(),
                snap.bridge0_members.join(", ")
            ));
        }
    }

    // Reverse index: local port domain_uuid_key -> (rank, sorted_port_idx).
    let mut uuid_index: HashMap<&str, (usize, usize)> = HashMap::new();
    for (rank, ports) in sorted_ports.iter().enumerate() {
        for (p_idx, port) in ports.iter().enumerate() {
            if !port.local_uuid.is_empty() {
                uuid_index.insert(port.local_uuid.as_str(), (rank, p_idx));
            }
        }
    }

    // Discover physical inter-host cables grouped by canonical `(src_rank < dst_rank)`.
    let mut matched_ports: HashSet<(usize, usize)> = HashSet::new();
    let mut pair_cables: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    for (rank_a, ports_a) in sorted_ports.iter().enumerate() {
        for (p_a, port_a) in ports_a.iter().enumerate() {
            if matched_ports.contains(&(rank_a, p_a)) {
                continue;
            }
            let Some(peer_uuid) = port_a.peer_uuid.as_deref() else {
                continue;
            };
            let Some(&(rank_b, p_b)) = uuid_index.get(peer_uuid) else {
                continue;
            };
            if rank_a == rank_b || matched_ports.contains(&(rank_b, p_b)) {
                continue;
            }
            matched_ports.insert((rank_a, p_a));
            matched_ports.insert((rank_b, p_b));
            if rank_a < rank_b {
                pair_cables.entry((rank_a, rank_b)).or_default().push((p_a, p_b));
            } else {
                pair_cables.entry((rank_b, rank_a)).or_default().push((p_b, p_a));
            }
        }
    }
    for cables in pair_cables.values_mut() {
        cables.sort_unstable();
    }

    let using_uuid_matches = !pair_cables.is_empty();
    let resolved_topology = match topology {
        FleetTopology::Auto => {
            if host_count == 2 {
                FleetTopology::Mesh
            } else if using_uuid_matches {
                let mesh_edges = if host_count <= 4 {
                    Some(topology_edges(host_count, FleetTopology::Mesh))
                } else {
                    None
                };
                let ring_edges = topology_edges(host_count, FleetTopology::Ring);
                if let Some(ref me) = mesh_edges
                    && me.iter().all(|e| pair_cables.contains_key(e))
                {
                    FleetTopology::Mesh
                } else if ring_edges.iter().all(|e| pair_cables.contains_key(e)) {
                    FleetTopology::Ring
                } else if host_count <= 4 {
                    FleetTopology::Mesh
                } else {
                    FleetTopology::Ring
                }
            } else if host_count <= 4 {
                FleetTopology::Mesh
            } else {
                FleetTopology::Ring
            }
        }
        other => other,
    };

    let resolved_cables = match cables_per_pair {
        Some(k) => k,
        None if using_uuid_matches => {
            let expected_edges = topology_edges(host_count, resolved_topology);
            let max_on_expected = expected_edges
                .iter()
                .filter_map(|e| pair_cables.get(e).map(Vec::len))
                .max()
                .unwrap_or(0);
            if max_on_expected > 0 {
                max_on_expected
            } else {
                pair_cables.values().map(Vec::len).max().unwrap_or(1).max(1)
            }
        }
        None => {
            return Err(LatticeError::InvalidTopology(
                "no inter-host Thunderbolt domain_uuid_key cables matched between hosts; connect \
                 TB5 cables for automatic discovery, or pass explicit `--cables-per-pair <N>` for \
                 dry-run receptacle-order planning (note: `--apply` requires UUID-matched cables)"
                    .to_string(),
            ));
        }
    };

    let subnet_plan = plan_fleet_subnets(
        host_count,
        resolved_cables,
        resolved_topology,
        subnet_prefix,
    )?;

    let used_receptacle_fallback = !using_uuid_matches;
    let resolved_port_pairs: Vec<(usize, usize)> = if using_uuid_matches {
        subnet_plan
            .links
            .iter()
            .map(|slot| {
                let matched = pair_cables.get(&(slot.src_rank, slot.dst_rank));
                matched
                    .and_then(|v| v.get(slot.cable_idx))
                    .copied()
                    .ok_or_else(|| {
                        let found = matched.map_or(0, Vec::len);
                        LatticeError::InvalidTopology(format!(
                            "port-count mismatch between rank {} ({}) and rank {} ({}): {:?} topology \
                             with {} cable(s)/pair requires cable #{}, but only {} physical TB5 cable(s) matched",
                            slot.src_rank,
                            snapshots[slot.src_rank].host,
                            slot.dst_rank,
                            snapshots[slot.dst_rank].host,
                            subnet_plan.topology,
                            subnet_plan.cables_per_pair,
                            slot.cable_idx + 1,
                            found
                        ))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        for (rank, ports) in sorted_ports.iter().enumerate() {
            if ports.len() < subnet_plan.required_ports_per_host {
                return Err(LatticeError::InvalidTopology(format!(
                    "port-count mismatch on rank {} ({}): {:?} topology with {} cable(s)/pair \
                     requires {} TB5 port(s), found {}",
                    rank,
                    snapshots[rank].host,
                    subnet_plan.topology,
                    subnet_plan.cables_per_pair,
                    subnet_plan.required_ports_per_host,
                    ports.len()
                )));
            }
        }
        warnings.push(
            "no inter-host Thunderbolt domain UUID peers matched; mapping local TB5 ports in \
             deterministic receptacle order (dry-run only; --apply requires UUID-matched cables)"
                .to_string(),
        );
        subnet_plan
            .links
            .iter()
            .map(|slot| (slot.src_port_slot, slot.dst_port_slot))
            .collect()
    };

    let mut links = Vec::with_capacity(subnet_plan.links.len());
    let mut per_host_links: Vec<Vec<HostLinkAssignment>> = vec![Vec::new(); host_count];
    for (slot, (p_src, p_dst)) in subnet_plan.links.iter().zip(resolved_port_pairs) {
        let port_a = &sorted_ports[slot.src_rank][p_src];
        let port_b = &sorted_ports[slot.dst_rank][p_dst];
        let speed = port_a.speed.clone();
        links.push(CableLink {
            link_index: slot.subnet_id as usize,
            rank_a: slot.src_rank,
            host_a: snapshots[slot.src_rank].host.clone(),
            iface_a: port_a.iface.clone(),
            ip_a: slot.src_ip,
            rank_b: slot.dst_rank,
            host_b: snapshots[slot.dst_rank].host.clone(),
            iface_b: port_b.iface.clone(),
            ip_b: slot.dst_ip,
            speed: speed.clone(),
        });
        per_host_links[slot.src_rank].push(HostLinkAssignment {
            iface: port_a.iface.clone(),
            rdma_device: format!("rdma_{}", port_a.iface),
            local_ip: slot.src_ip,
            peer_rank: slot.dst_rank,
            peer_host: snapshots[slot.dst_rank].host.clone(),
            peer_iface: port_b.iface.clone(),
            peer_ip: slot.dst_ip,
            speed: speed.clone(),
        });
        per_host_links[slot.dst_rank].push(HostLinkAssignment {
            iface: port_b.iface.clone(),
            rdma_device: format!("rdma_{}", port_b.iface),
            local_ip: slot.dst_ip,
            peer_rank: slot.src_rank,
            peer_host: snapshots[slot.src_rank].host.clone(),
            peer_iface: port_a.iface.clone(),
            peer_ip: slot.src_ip,
            speed,
        });
    }

    let teardown_cmd = build_bridge0_teardown_command();
    let mut hosts = Vec::with_capacity(host_count);
    for (rank, snap) in snapshots.iter().enumerate() {
        let mut cmds = Vec::with_capacity(1 + per_host_links[rank].len());
        cmds.push(teardown_cmd.clone());
        for assign in &per_host_links[rank] {
            cmds.push(format!(
                "sudo ifconfig {} inet {} netmask 255.255.255.252 up",
                assign.iface, assign.local_ip
            ));
        }
        hosts.push(HostSetupPlan {
            rank,
            host: snap.host.clone(),
            rdma_ctl_status: snap.rdma_ctl_status.clone(),
            rdma_devices: snap.rdma_devices.clone(),
            bridge0_members: snap.bridge0_members.clone(),
            links: per_host_links[rank].clone(),
            commands: cmds,
        });
    }

    Ok(FleetSetupPlan {
        topology: subnet_plan.topology,
        cables_per_pair: subnet_plan.cables_per_pair,
        required_ports_per_host: subnet_plan.required_ports_per_host,
        subnet_prefix: subnet_prefix.to_string(),
        used_receptacle_fallback,
        bridge0_hazard_hosts,
        warnings,
        links,
        hosts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn make_local_ports(host_id: usize, count: usize) -> Vec<ThunderboltPort> {
        (1..=count)
            .map(|i| ThunderboltPort {
                receptacle: i.to_string(),
                iface: format!("en{i}"),
                speed: "80 Gb/s".to_string(),
                local_uuid: format!("UUID-H{host_id}-P{i}"),
                peer_uuid: None,
                peer_device: None,
            })
            .collect()
    }

    fn make_wired_snapshots(
        host_count: usize,
        edges: &[(usize, usize)],
        cables_per_edge: usize,
    ) -> Vec<HostTbSnapshot> {
        let mut ports: Vec<Vec<ThunderboltPort>> = (0..host_count).map(|_| Vec::new()).collect();
        for &(a, b) in edges {
            for c in 0..cables_per_edge {
                let pa = ports[a].len() + 1;
                let pb = ports[b].len() + 1;
                let ua = format!("UUID-H{a}-P{pa}-E{a}_{b}_{c}");
                let ub = format!("UUID-H{b}-P{pb}-E{a}_{b}_{c}");
                ports[a].push(ThunderboltPort {
                    receptacle: pa.to_string(),
                    iface: format!("en{pa}"),
                    speed: "80 Gb/s".to_string(),
                    local_uuid: ua.clone(),
                    peer_uuid: Some(ub.clone()),
                    peer_device: Some(format!("host-{b}")),
                });
                ports[b].push(ThunderboltPort {
                    receptacle: pb.to_string(),
                    iface: format!("en{pb}"),
                    speed: "80 Gb/s".to_string(),
                    local_uuid: ub,
                    peer_uuid: Some(ua),
                    peer_device: Some(format!("host-{a}")),
                });
            }
        }
        ports
            .into_iter()
            .enumerate()
            .map(|(r, p)| HostTbSnapshot {
                host: format!("studio{r}"),
                rdma_ctl_status: "enabled".to_string(),
                rdma_devices: p.iter().map(|tp| format!("rdma_{}", tp.iface)).collect(),
                bridge0_members: vec![],
                ports: p,
            })
            .collect()
    }

    #[test]
    fn two_node_three_cable_slash30_plan_preserves_backwards_compatible_ips() {
        let plan = plan_fleet_mesh_subnets(2, 3).expect("2-node 3-cable mesh plan");
        assert_eq!(plan.topology, FleetTopology::Mesh);
        assert_eq!(plan.host_count, 2);
        assert_eq!(plan.cables_per_pair, 3);
        assert_eq!(plan.required_ports_per_host, 3);
        assert_eq!(plan.links.len(), 3);

        for k in 0..3usize {
            let l = &plan.links[k];
            assert_eq!(l.subnet_id, (k + 1) as u8);
            assert_eq!(l.src_rank, 0);
            assert_eq!(l.dst_rank, 1);
            assert_eq!(l.cable_idx, k);
            assert_eq!(l.src_ip, Ipv4Addr::new(10, 200, (k + 1) as u8, 1));
            assert_eq!(l.dst_ip, Ipv4Addr::new(10, 200, (k + 1) as u8, 2));
            assert_eq!(l.src_port_slot, k);
            assert_eq!(l.dst_port_slot, k);
        }

        // Also supports 1..=4 cables on 2 nodes.
        let plan4 = plan_fleet_mesh_subnets(2, 4).expect("2-node 4-cable mesh plan");
        assert_eq!(plan4.links.len(), 4);
        assert_eq!(plan4.links[3].src_ip, Ipv4Addr::new(10, 200, 4, 1));
        assert_eq!(plan4.links[3].dst_ip, Ipv4Addr::new(10, 200, 4, 2));
    }

    #[test]
    fn four_node_full_mesh_6_and_12_cable_plans_have_zero_collisions_and_exact_symmetry() {
        for (cables_per_pair, expected_links, expected_ports_per_host) in
            [(1usize, 6usize, 3usize), (2usize, 12usize, 6usize)]
        {
            let plan =
                plan_fleet_mesh_subnets(4, cables_per_pair).expect("4-node full-mesh subnet plan");
            assert_eq!(plan.topology, FleetTopology::Mesh);
            assert_eq!(plan.links.len(), expected_links);
            assert_eq!(plan.required_ports_per_host, expected_ports_per_host);

            let mut seen_ips = HashSet::new();
            let mut seen_subnets = HashSet::new();
            let mut per_host_counts = vec![0usize; 4];
            let mut pair_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();

            for link in &plan.links {
                assert!(
                    link.src_rank < link.dst_rank,
                    "lower rank must be src_rank (.1)"
                );
                assert_eq!(link.src_ip.octets()[3], 1);
                assert_eq!(link.dst_ip.octets()[3], 2);
                assert_eq!(link.src_ip.octets()[2], link.subnet_id);
                assert_eq!(link.dst_ip.octets()[2], link.subnet_id);
                assert!(
                    seen_subnets.insert(link.subnet_id),
                    "duplicate /30 subnet {}",
                    link.subnet_id
                );
                assert!(seen_ips.insert(link.src_ip), "duplicate IP {}", link.src_ip);
                assert!(seen_ips.insert(link.dst_ip), "duplicate IP {}", link.dst_ip);
                per_host_counts[link.src_rank] += 1;
                per_host_counts[link.dst_rank] += 1;
                *pair_counts.entry((link.src_rank, link.dst_rank)).or_default() += 1;
            }

            assert_eq!(seen_ips.len(), expected_links * 2);
            assert_eq!(per_host_counts, vec![expected_ports_per_host; 4]);
            assert_eq!(pair_counts.len(), 6);
            assert!(pair_counts.values().all(|&c| c == cables_per_pair));
        }

        // 3-node full mesh (1 & 2 cables/pair) also succeeds cleanly.
        let mesh3_1 = plan_fleet_mesh_subnets(3, 1).expect("3-node 3-cable mesh");
        assert_eq!(mesh3_1.links.len(), 3);
        assert_eq!(mesh3_1.required_ports_per_host, 2);
        let mesh3_2 = plan_fleet_mesh_subnets(3, 2).expect("3-node 6-cable mesh");
        assert_eq!(mesh3_2.links.len(), 6);
        assert_eq!(mesh3_2.required_ports_per_host, 4);

        // 4-node 4-cable full mesh needs 12 UC QPs/host > 10 -> rejected.
        assert!(plan_fleet_mesh_subnets(4, 4).is_err());
        // 5-node full mesh -> rejected in favor of ring.
        assert!(plan_fleet_mesh_subnets(5, 1).is_err());
    }

    #[test]
    fn four_node_ring_slash30_plan_covers_neighbor_edges_without_collisions() {
        let plan = plan_fleet_subnets(4, 1, FleetTopology::Ring, "10.200")
            .expect("4-node 1-cable ring plan");
        assert_eq!(plan.topology, FleetTopology::Ring);
        assert_eq!(plan.required_ports_per_host, 2);
        assert_eq!(plan.links.len(), 4);

        let pairs: Vec<(usize, usize)> = plan
            .links
            .iter()
            .map(|l| (l.src_rank, l.dst_rank))
            .collect();
        assert_eq!(pairs, vec![(0, 1), (1, 2), (2, 3), (0, 3)]);

        let mut seen_ips = HashSet::new();
        let mut degree = vec![0usize; 4];
        for (idx, link) in plan.links.iter().enumerate() {
            assert_eq!(link.subnet_id, (idx + 1) as u8);
            assert_eq!(link.src_ip, Ipv4Addr::new(10, 200, (idx + 1) as u8, 1));
            assert_eq!(link.dst_ip, Ipv4Addr::new(10, 200, (idx + 1) as u8, 2));
            assert!(seen_ips.insert(link.src_ip));
            assert!(seen_ips.insert(link.dst_ip));
            degree[link.src_rank] += 1;
            degree[link.dst_rank] += 1;
        }
        assert_eq!(degree, vec![2, 2, 2, 2]);

        // 4-node 2-cable ring -> 8 links, 4 ports/host.
        let ring2 = plan_fleet_subnets(4, 2, FleetTopology::Ring, "10.200")
            .expect("4-node 2-cable ring plan");
        assert_eq!(ring2.links.len(), 8);
        assert_eq!(ring2.required_ports_per_host, 4);
    }

    #[test]
    fn fleet_setup_detects_port_mismatch_and_bridge0_hazard_before_apply() {
        // 1. 4-node 6-cable wired Full-Mesh with one host carrying a bridge0 loop hazard.
        let mesh_edges = vec![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let mut snaps = make_wired_snapshots(4, &mesh_edges, 1);
        snaps[2].bridge0_members = vec!["en1".into(), "en2".into(), "en3".into()];

        let plan = plan_fleet_tb5_setup(&snaps, FleetTopology::Auto, None, "10.200")
            .expect("4-node full-mesh setup");
        assert_eq!(plan.topology, FleetTopology::Mesh);
        assert_eq!(plan.cables_per_pair, 1);
        assert!(!plan.used_receptacle_fallback);
        assert_eq!(plan.links.len(), 6);
        assert_eq!(plan.bridge0_hazard_hosts, vec!["studio2".to_string()]);
        assert!(!plan.warnings.is_empty());
        for host in &plan.hosts {
            assert_eq!(host.links.len(), 3);
            assert!(
                host.commands[0].contains("bridge0"),
                "bridge0 teardown must execute first on {}",
                host.host
            );
            assert_eq!(host.commands.len(), 4);
        }

        // 2. Drop one physical cable between rank 1 and rank 3 -> must fail with port-count mismatch!
        let partial_edges = vec![(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)];
        let bad_snaps = make_wired_snapshots(4, &partial_edges, 1);
        let err = plan_fleet_tb5_setup(&bad_snaps, FleetTopology::Mesh, Some(1), "10.200")
            .expect_err("missing mesh cable must fail");
        assert!(
            err.to_string().contains("port-count mismatch"),
            "unexpected error: {err}"
        );

        // 3. Offline local-port planning without explicit `--cables-per-pair` fails closed,
        //    while explicit `Some(1)` marks `used_receptacle_fallback = true` (dry-run only).
        let offline_ok: Vec<HostTbSnapshot> = (0..4)
            .map(|r| HostTbSnapshot {
                host: format!("h{r}"),
                rdma_ctl_status: "enabled".into(),
                rdma_devices: vec![],
                bridge0_members: vec![],
                ports: make_local_ports(r, 3),
            })
            .collect();
        let err_implicit = plan_fleet_tb5_setup(&offline_ok, FleetTopology::Mesh, None, "10.200")
            .expect_err("UUID-less fallback without explicit cables_per_pair must fail closed");
        assert!(
            err_implicit.to_string().contains("cables-per-pair"),
            "unexpected error: {err_implicit}"
        );
        let fallback_plan =
            plan_fleet_tb5_setup(&offline_ok, FleetTopology::Mesh, Some(1), "10.200")
                .expect("explicit cables_per_pair allows dry-run receptacle fallback");
        assert!(fallback_plan.used_receptacle_fallback);
        assert_eq!(fallback_plan.links.len(), 6);

        // 4. Offline local-port planning rejects a host with fewer ports than required.
        let mut offline_bad = offline_ok;
        offline_bad[2].ports = make_local_ports(2, 2); // needs 3 for 4-node mesh!
        let err2 = plan_fleet_tb5_setup(&offline_bad, FleetTopology::Mesh, Some(1), "10.200")
            .expect_err("host with 2 ports cannot satisfy 4-node mesh");
        assert!(err2.to_string().contains("h2"), "unexpected error: {err2}");
    }
}
