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
    let mut current_members: Vec<String> = Vec::new();

    let flush = |name: Option<String>,
                 up: bool,
                 active: bool,
                 ipv4: Option<Ipv4Addr>,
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
                std::mem::take(&mut current_members),
                &mut bridge0,
                &mut interfaces,
            );
            if let Some((iface, rest)) = line.split_once(':') {
                current_name = Some(iface.trim().to_string());
                current_up = rest.contains("<UP") || rest.contains(",UP,") || rest.contains(",UP>");
                current_active = false;
                current_ipv4 = None;
            }
            continue;
        }
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("status:") {
            current_active = rest.trim() == "active";
        } else if let Some(rest) = trimmed.strip_prefix("inet ") {
            if let Some(ip_str) = rest.split_whitespace().next()
                && let Ok(ip) = ip_str.parse::<Ipv4Addr>()
            {
                current_ipv4 = Some(ip);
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
    for (rank, snap) in snapshots.iter().enumerate() {
        let mut cmds = Vec::new();
        cmds.push(
            "for m in $(ifconfig bridge0 2>/dev/null | awk '/member:/{print $2}'); do \
             sudo ifconfig bridge0 deletem \"$m\"; done; \
             sudo ifconfig bridge0 down 2>/dev/null || true; \
             sudo ifconfig bridge0 destroy 2>/dev/null || true"
                .to_string(),
        );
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
