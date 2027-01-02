//! Serving group aggregation: ranks, GPUs, rates, and JSON snapshots.
//!
//! Nodes sharing a `cluster` tag form one serving group. Config order is rank
//! order, and any rank that answers `/metrics` publishes a serving document
//! that the group view aggregates.

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::config::NodeConfig;
use crate::history::{ClusterHistory, Derived, Health, LatticeTelemetry};
use crate::sample::Sample;

/// One GPU and who currently holds it.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct GpuCell {
    pub index: u32,
    pub name: String,
    pub core_count: u32,
    pub util_pct: f64,
    pub uma_used_bytes: u64,
    pub uma_total_bytes: u64,
    pub gpu_in_use_bytes: u64,
    pub thermal_state: String,
    pub throttled: bool,
    pub held_by: Option<String>,
}

/// One node of a serving group, in rank order.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RankRow {
    pub name: String,
    pub rank: usize,
    pub health: Health,
    pub serving: bool,
    pub stack: String,
    pub model: Option<String>,
    /// A serve process visible in the process table when `/metrics` is silent.
    pub standalone_proc: Option<String>,
    pub gpus: Vec<GpuCell>,
    pub active: u64,
    pub queued: u64,
    pub kv_pct: Option<f64>,
    pub prefill_raw: f64,
    pub prefill_smooth: f64,
    pub prefill_avg30: f64,
    pub decode_raw: f64,
    pub decode_smooth: f64,
    pub decode_avg30: f64,
    pub spec_accept_per_step: Option<f64>,
    pub prefix_hit_pct: Option<f64>,
    pub temper_restores_ps: f64,
    pub temper_spills_ps: f64,
    pub ttft_p50_ms: Option<f64>,
    pub ttft_p95_ms: Option<f64>,
    pub tpot_p50_ms: Option<f64>,
    pub tpot_p95_ms: Option<f64>,
    pub finished_rps: f64,
    pub preemptions: f64,
    pub poisoned: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lattice: Option<LatticeTelemetry>,
}

/// Aggregate liveness of a serving group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum GroupState {
    Live,
    Partial(usize, usize),
    Down,
}

impl GroupState {
    /// Short label for dashboards: `live`, `live/total`, or `down`.
    pub fn text(&self) -> String {
        match self {
            GroupState::Live => "live".to_string(),
            GroupState::Partial(live, total) => format!("{live}/{total}"),
            GroupState::Down => "down".to_string(),
        }
    }
}

/// A serving group: its ranks plus the totals its serving ranks contribute.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct GroupSummary {
    pub name: String,
    pub ranks: Vec<RankRow>,
    pub model: Option<String>,
    pub stack: String,
    pub prefill_raw: f64,
    pub prefill_smooth: f64,
    pub prefill_avg30: f64,
    pub decode_raw: f64,
    pub decode_smooth: f64,
    pub decode_avg30: f64,
    pub active: u64,
    pub queued: u64,
    pub kv_pct: Option<f64>,
    pub spec_accept_per_step: Option<f64>,
    pub prefix_hit_pct: Option<f64>,
    pub temper_restores_ps: f64,
    pub temper_spills_ps: f64,
    pub ttft_p50_ms: Option<f64>,
    pub ttft_p95_ms: Option<f64>,
    pub tpot_p50_ms: Option<f64>,
    pub tpot_p95_ms: Option<f64>,
    pub finished_rps: f64,
    pub preemptions: f64,
    pub poisoned: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lattice: Option<LatticeTelemetry>,
}

impl GroupSummary {
    /// Number of configured ranks in the group.
    pub fn total_ranks(&self) -> usize {
        self.ranks.len()
    }

    /// Ranks whose latest poll produced fresh or merely stale data.
    pub fn live_ranks(&self) -> usize {
        self.ranks
            .iter()
            .filter(|r| matches!(r.health, Health::Ok | Health::Stale(_)))
            .count()
    }

    /// Ranks exposing a serving document.
    pub fn serving_ranks(&self) -> usize {
        self.ranks.iter().filter(|r| r.serving).count()
    }

    /// The busiest serving rank, which charts follow.
    pub fn rank_zero(&self) -> Option<&RankRow> {
        let mut best: Option<&RankRow> = None;
        for row in self.ranks.iter().filter(|r| r.serving) {
            match best {
                Some(current) if current.decode_raw >= row.decode_raw => {}
                _ => best = Some(row),
            }
        }
        best
    }

    /// Group liveness derived from the live rank count.
    pub fn state(&self) -> GroupState {
        let total = self.total_ranks();
        let live = self.live_ranks();
        if total == 0 || live == 0 {
            GroupState::Down
        } else if live < total {
            GroupState::Partial(live, total)
        } else {
            GroupState::Live
        }
    }

    /// Every GPU of the group in rank order, paired with its rank.
    pub fn gpus(&self) -> impl Iterator<Item = (&RankRow, &GpuCell)> {
        self.ranks
            .iter()
            .flat_map(|rank| rank.gpus.iter().map(move |gpu| (rank, gpu)))
    }
}

/// Builds one summary per group in config order of first appearance.
pub fn summaries(
    cluster: &ClusterHistory,
    nodes: &[NodeConfig],
    interval: f64,
    now_unix: u64,
    paused: bool,
) -> Vec<GroupSummary> {
    let mut names: Vec<&str> = Vec::new();
    for node in nodes {
        let group = node.cluster_name();
        if !names.iter().any(|existing| *existing == group) {
            names.push(group);
        }
    }
    names
        .into_iter()
        .map(|name| {
            let ranks: Vec<RankRow> = nodes
                .iter()
                .filter(|node| node.cluster_name() == name)
                .enumerate()
                .map(|(rank, node)| rank_row(cluster, node, rank, interval, now_unix, paused))
                .collect();
            finish(name, ranks)
        })
        .collect()
}

fn rank_row(
    cluster: &ClusterHistory,
    node: &NodeConfig,
    rank: usize,
    interval: f64,
    now_unix: u64,
    paused: bool,
) -> RankRow {
    let history = cluster.node(&node.name);
    let health = history
        .map(|h| h.health(now_unix, interval, paused))
        .unwrap_or(Health::Connecting);
    let mut row = RankRow {
        name: node.name.clone(),
        rank,
        health,
        ..RankRow::default()
    };
    let Some((sample, derived)) = history.and_then(|h| h.latest()) else {
        return row;
    };
    row.gpus = gpu_cells(sample);
    if derived.serving {
        row.serving = true;
        row.stack = derived.stack.clone();
        row.model = derived.model.clone();
        row.active = derived.active_requests;
        row.queued = derived.queued_requests;
        row.kv_pct = derived.kv_pct;
        row.prefill_raw = derived.prefill_raw;
        row.prefill_smooth = derived.prefill_smooth_5s;
        row.prefill_avg30 = derived.prefill_avg_30s;
        row.decode_raw = derived.decode_raw;
        row.decode_smooth = derived.decode_smooth_5s;
        row.decode_avg30 = derived.decode_avg_30s;
        row.spec_accept_per_step = derived.spec_accept_per_step;
        row.prefix_hit_pct = derived.prefix_hit_pct_30s;
        row.temper_restores_ps = derived.temper_restores_ps;
        row.temper_spills_ps = derived.temper_spills_ps;
        row.ttft_p50_ms = derived.ttft_p50_ms;
        row.ttft_p95_ms = derived.ttft_p95_ms;
        row.tpot_p50_ms = derived.tpot_p50_ms;
        row.tpot_p95_ms = derived.tpot_p95_ms;
        row.finished_rps = derived.finished_rps_30s;
        row.preemptions = derived.preemptions_30s;
        row.poisoned = derived.poisoned;
        row.lattice = derived.lattice.clone();
    } else {
        row.standalone_proc = standalone_proc(sample);
    }
    row
}

fn gpu_cells(sample: &Sample) -> Vec<GpuCell> {
    let uma_total = if sample.memory.total_bytes > 0 {
        sample.memory.total_bytes
    } else {
        sample
            .gpus
            .iter()
            .map(|g| g.total_uma_bytes)
            .max()
            .unwrap_or(0)
    };
    sample
        .gpus
        .iter()
        .map(|gpu| GpuCell {
            index: gpu.index,
            name: gpu.name.clone(),
            core_count: gpu.core_count,
            util_pct: gpu.util_pct,
            uma_used_bytes: sample.memory.used_bytes,
            uma_total_bytes: if uma_total > 0 {
                uma_total
            } else {
                gpu.total_uma_bytes
            },
            gpu_in_use_bytes: gpu.in_use_bytes,
            thermal_state: gpu.thermal_state.clone(),
            throttled: gpu.throttled,
            held_by: None,
        })
        .collect()
}

fn standalone_proc(sample: &Sample) -> Option<String> {
    for process in &sample.processes {
        let base = process.name.rsplit('/').next().unwrap_or(&process.name);
        let exe = base
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches(':');
        let lower = exe.to_ascii_lowercase();
        if matches!(lower.as_str(), "superalloy" | "superalloy-server" | "vllm")
            || lower.starts_with("superalloy-")
            || lower.starts_with("vllm-")
        {
            return Some(exe.to_string());
        }
    }
    None
}

fn finish(name: &str, mut ranks: Vec<RankRow>) -> GroupSummary {
    let group_serves = ranks.iter().any(|r| r.serving);
    for row in &mut ranks {
        let label = if row.serving || (group_serves && row.standalone_proc.is_some()) {
            Some(format!("{name} r{}", row.rank))
        } else {
            row.standalone_proc.clone()
        };
        for gpu in &mut row.gpus {
            gpu.held_by = label.clone();
        }
    }

    let mut group = GroupSummary {
        name: name.to_string(),
        ..GroupSummary::default()
    };
    let serving: Vec<&RankRow> = ranks.iter().filter(|r| r.serving).collect();
    if serving.is_empty() {
        group.model = ranks.iter().find_map(|r| r.standalone_proc.clone());
        group.stack = ranks
            .iter()
            .map(|r| r.stack.as_str())
            .find(|stack| !stack.is_empty())
            .unwrap_or("")
            .to_string();
        group.ranks = ranks;
        return group;
    }

    group.model = serving.iter().find_map(|r| r.model.clone());
    group.stack = serving
        .iter()
        .map(|r| r.stack.as_str())
        .find(|stack| !stack.is_empty())
        .unwrap_or("")
        .to_string();
    group.active = serving.iter().map(|r| r.active).sum();
    group.queued = serving.iter().map(|r| r.queued).sum();
    group.prefill_raw = sum_finite(serving.iter().map(|r| r.prefill_raw));
    group.prefill_smooth = sum_finite(serving.iter().map(|r| r.prefill_smooth));
    group.prefill_avg30 = sum_finite(serving.iter().map(|r| r.prefill_avg30));
    group.decode_raw = sum_finite(serving.iter().map(|r| r.decode_raw));
    group.decode_smooth = sum_finite(serving.iter().map(|r| r.decode_smooth));
    group.decode_avg30 = sum_finite(serving.iter().map(|r| r.decode_avg30));
    group.finished_rps = sum_finite(serving.iter().map(|r| r.finished_rps));
    group.preemptions = sum_finite(serving.iter().map(|r| r.preemptions));
    group.temper_restores_ps = sum_finite(serving.iter().map(|r| r.temper_restores_ps));
    group.temper_spills_ps = sum_finite(serving.iter().map(|r| r.temper_spills_ps));
    group.poisoned = serving.iter().any(|r| r.poisoned);

    let busiest = serving
        .iter()
        .fold(serving[0], |best, row| {
            if row.decode_raw > best.decode_raw {
                row
            } else {
                best
            }
        });
    group.kv_pct = busiest
        .kv_pct
        .or_else(|| serving.iter().find_map(|r| r.kv_pct));
    group.spec_accept_per_step = busiest
        .spec_accept_per_step
        .or_else(|| serving.iter().find_map(|r| r.spec_accept_per_step));
    group.prefix_hit_pct = busiest
        .prefix_hit_pct
        .or_else(|| serving.iter().find_map(|r| r.prefix_hit_pct));
    group.ttft_p50_ms = busiest
        .ttft_p50_ms
        .or_else(|| serving.iter().find_map(|r| r.ttft_p50_ms));
    group.ttft_p95_ms = busiest
        .ttft_p95_ms
        .or_else(|| serving.iter().find_map(|r| r.ttft_p95_ms));
    group.tpot_p50_ms = busiest
        .tpot_p50_ms
        .or_else(|| serving.iter().find_map(|r| r.tpot_p50_ms));
    group.tpot_p95_ms = busiest
        .tpot_p95_ms
        .or_else(|| serving.iter().find_map(|r| r.tpot_p95_ms));
    group.lattice = busiest
        .lattice
        .clone()
        .or_else(|| serving.iter().find_map(|r| r.lattice.clone()));
    group.ranks = ranks;
    group
}

fn sum_finite(values: impl Iterator<Item = f64>) -> f64 {
    values.filter(|v| v.is_finite()).sum()
}

fn health_fields(health: &Health) -> (&'static str, Option<u64>, Option<&str>) {
    match health {
        Health::Connecting => ("connecting", None, None),
        Health::Ok => ("ok", None, None),
        Health::Stale(age) => ("stale", Some(*age), None),
        Health::Down(err) => ("down", None, Some(err.as_str())),
    }
}

#[derive(Serialize)]
struct GroupSnapshot<'a> {
    state: String,
    total_ranks: usize,
    live_ranks: usize,
    serving_ranks: usize,
    #[serde(flatten)]
    summary: &'a GroupSummary,
}

/// Serializes a clean `{"nodes": [...], "groups": [...]}` snapshot for
/// `superalloy top --once --json`.
pub fn snapshot_json(
    cluster: &ClusterHistory,
    nodes: &[NodeConfig],
    interval: f64,
    now_unix: u64,
) -> Value {
    let fallback = Derived::default();
    let node_values: Vec<Value> = nodes
        .iter()
        .map(|node| {
            let history = cluster.node(&node.name);
            let health = history
                .map(|h| h.health(now_unix, interval, false))
                .unwrap_or(Health::Connecting);
            let derived = history
                .and_then(|h| h.latest().map(|(_, d)| d))
                .unwrap_or(&fallback);
            let (state, stale_secs, error) = health_fields(&health);

            let mut object = Map::new();
            object.insert("name".to_string(), json!(node.name));
            object.insert("cluster".to_string(), json!(node.cluster_name()));
            object.insert("local".to_string(), json!(node.is_local()));
            object.insert("host".to_string(), json!(node.host));
            object.insert("health".to_string(), json!(state));
            object.insert(
                "paused".to_string(),
                json!(history.map(|h| h.paused).unwrap_or(false)),
            );
            object.insert(
                "has_data".to_string(),
                json!(history.and_then(|h| h.latest()).is_some()),
            );
            if let Some(secs) = stale_secs {
                object.insert("stale_secs".to_string(), json!(secs));
            }
            if let Some(err) = error {
                object.insert("error".to_string(), json!(err));
            }
            if let Ok(Value::Object(telemetry)) = serde_json::to_value(derived) {
                for (key, value) in telemetry {
                    object.entry(key).or_insert(value);
                }
            }
            Value::Object(object)
        })
        .collect();

    let group_summaries = summaries(cluster, nodes, interval, now_unix, false);
    let group_values: Vec<Value> = group_summaries
        .iter()
        .map(|summary| {
            let snapshot = GroupSnapshot {
                state: summary.state().text(),
                total_ranks: summary.total_ranks(),
                live_ranks: summary.live_ranks(),
                serving_ranks: summary.serving_ranks(),
                summary,
            };
            serde_json::to_value(snapshot).unwrap_or(Value::Null)
        })
        .collect();

    json!({
        "nodes": node_values,
        "groups": group_values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::NodeHistory;
    use crate::sample::{GpuProcess, GpuSample, ServeSample, UmaMemory};

    fn node(name: &str, group: Option<&str>, host: Option<&str>) -> NodeConfig {
        NodeConfig {
            name: name.to_string(),
            host: host.map(str::to_string),
            user: None,
            port: None,
            identity: None,
            cluster: group.map(str::to_string),
            metrics_url: None,
        }
    }

    fn gpu_sample(index: u32, util_pct: f64, in_use_bytes: u64) -> GpuSample {
        GpuSample {
            index,
            name: "Apple GPU".to_string(),
            core_count: 40,
            util_pct,
            in_use_bytes,
            total_uma_bytes: 64 * 1024 * 1024,
            thermal_state: "nominal".to_string(),
            throttled: false,
            ..GpuSample::default()
        }
    }

    fn stateful_sample(
        unix: u64,
        mono_ms: u64,
        active: u64,
        prefill: u64,
        decode: u64,
        kv_pct: Option<f64>,
    ) -> Sample {
        let mut sample = Sample {
            timestamp_unix: unix,
            monotonic_ms: mono_ms,
            memory: UmaMemory {
                total_bytes: 64 * 1024 * 1024,
                used_bytes: 32 * 1024 * 1024,
                ..UmaMemory::default()
            },
            gpus: vec![gpu_sample(0, 55.0, 8 * 1024 * 1024)],
            ..Sample::default()
        };
        sample.serve = Some(ServeSample {
            stack: "superalloy".to_string(),
            model: Some("demo-model".to_string()),
            active_requests: active,
            queued_requests: active / 2,
            prefill_tokens_total: prefill,
            decode_tokens_total: decode,
            kv_occupancy_pct: kv_pct,
            ..ServeSample::default()
        });
        sample
    }

    #[test]
    fn groups_aggregate_ranks_rates_and_holders() {
        let mut cluster = ClusterHistory::new();
        let n0 = node("r0", Some("alpha"), Some("10.0.0.1"));
        let n1 = node("r1", Some("alpha"), Some("10.0.0.2"));

        // r0: two samples one second apart, 100 prefill tok/s, 20 decode tok/s.
        cluster.push_sample("r0", stateful_sample(100, 0, 2, 0, 0, Some(0.25)));
        cluster.push_sample("r0", stateful_sample(101, 1000, 2, 100, 20, Some(0.5)));
        // r1: one sample, currently idle.
        cluster.push_sample("r1", stateful_sample(101, 0, 1, 0, 0, Some(0.1)));

        let nodes = vec![n0, n1];
        let groups = summaries(&cluster, &nodes, 1.0, 101, false);
        assert_eq!(groups.len(), 1);
        let group = &groups[0];
        assert_eq!(group.name, "alpha");
        assert_eq!(group.model.as_deref(), Some("demo-model"));
        assert_eq!(group.stack, "superalloy");
        assert_eq!(group.total_ranks(), 2);
        assert_eq!(group.live_ranks(), 2);
        assert_eq!(group.serving_ranks(), 2);
        assert_eq!(group.state(), GroupState::Live);
        assert_eq!(group.state().text(), "live");
        assert_eq!(group.active, 3);
        assert_eq!(group.queued, 1);
        assert_eq!(group.prefill_raw, 100.0);
        assert_eq!(group.decode_raw, 20.0);
        assert_eq!(group.prefill_smooth, 100.0);
        assert_eq!(group.decode_avg30, 20.0);

        // Rank order follows config order; r0 is busiest and carries ratios.
        assert_eq!(group.ranks[0].name, "r0");
        assert_eq!(group.ranks[0].rank, 0);
        assert_eq!(group.ranks[1].rank, 1);
        assert_eq!(group.rank_zero().map(|r| r.name.as_str()), Some("r0"));
        assert_eq!(group.kv_pct, Some(0.5));
        assert_eq!(group.ranks[0].gpus[0].held_by.as_deref(), Some("alpha r0"));
        assert_eq!(group.ranks[1].gpus[0].held_by.as_deref(), Some("alpha r1"));
        assert_eq!(group.gpus().count(), 2);

        let cell = &group.ranks[0].gpus[0];
        assert_eq!(cell.index, 0);
        assert_eq!(cell.core_count, 40);
        assert_eq!(cell.util_pct, 55.0);
        assert_eq!(cell.uma_used_bytes, 32 * 1024 * 1024);
        assert_eq!(cell.uma_total_bytes, 64 * 1024 * 1024);
        assert_eq!(cell.gpu_in_use_bytes, 8 * 1024 * 1024);
        assert_eq!(cell.thermal_state, "nominal");
        assert!(!cell.throttled);
    }

    #[test]
    fn partial_and_down_group_states() {
        let mut cluster = ClusterHistory::new();
        let n0 = node("b0", Some("beta"), None);
        let n1 = node("b1", Some("beta"), None);
        cluster.push_sample("b0", stateful_sample(100, 0, 1, 0, 0, None));
        cluster.push_error("b1", "ssh timeout");

        let nodes = vec![n0, n1];
        let groups = summaries(&cluster, &nodes, 1.0, 100, false);
        let group = &groups[0];
        assert_eq!(group.live_ranks(), 1);
        assert_eq!(group.state(), GroupState::Partial(1, 2));
        assert_eq!(group.state().text(), "1/2");
        assert_eq!(group.ranks[0].health, Health::Ok);
        assert_eq!(
            group.ranks[1].health,
            Health::Down("ssh timeout".to_string())
        );

        // A group whose ranks were never polled is down, not live.
        let n2 = node("c0", Some("gamma"), None);
        let groups = summaries(&cluster, &[n2], 1.0, 100, false);
        assert_eq!(groups[0].state(), GroupState::Down);
        assert_eq!(groups[0].state().text(), "down");
        assert_eq!(groups[0].ranks[0].health, Health::Connecting);

        // Pausing keeps previously okay ranks live even past staleness.
        let groups = summaries(&cluster, &nodes, 1.0, 10_000, true);
        assert_eq!(groups[0].ranks[0].health, Health::Ok);
        assert_eq!(groups[0].state(), GroupState::Partial(1, 2));
    }

    #[test]
    fn standalone_process_names_and_holder_inference() {
        let mut cluster = ClusterHistory::new();
        let n0 = node("s0", Some("solo"), None);
        let n1 = node("s1", Some("solo"), None);

        let mut quiet = Sample {
            timestamp_unix: 100,
            monotonic_ms: 0,
            gpus: vec![gpu_sample(0, 0.0, 0)],
            processes: vec![
                GpuProcess {
                    pid: 12,
                    name: "sshd-session: superalloy0 [postauth]".to_string(),
                    rss_bytes: 512,
                    cpu_pct: 0.1,
                },
                GpuProcess {
                    pid: 42,
                    name: "/opt/bin/superalloy".to_string(),
                    rss_bytes: 1024,
                    cpu_pct: 1.0,
                },
            ],
            ..Sample::default()
        };
        quiet.serve = None;
        cluster.push_sample("s0", quiet.clone());
        cluster.push_sample("s1", quiet);

        let nodes = [n0, n1];
        let groups = summaries(&cluster, &nodes, 1.0, 100, false);
        let group = &groups[0];
        assert_eq!(group.serving_ranks(), 0);
        assert_eq!(group.model.as_deref(), Some("superalloy"));
        assert_eq!(group.ranks[0].standalone_proc.as_deref(), Some("superalloy"));
        // No rank serves, so a standalone process holds its own GPUs.
        assert_eq!(group.ranks[0].gpus[0].held_by.as_deref(), Some("superalloy"));
        assert_eq!(group.ranks[1].gpus[0].held_by.as_deref(), Some("superalloy"));

        // Once any rank serves, standalone siblings are attributed to the group.
        cluster.push_sample("s1", stateful_sample(101, 1000, 1, 0, 0, None));
        let groups = summaries(&cluster, &nodes, 1.0, 101, false);
        let group = &groups[0];
        assert_eq!(group.ranks[0].serving, false);
        assert_eq!(group.ranks[1].serving, true);
        assert_eq!(group.ranks[0].gpus[0].held_by.as_deref(), Some("solo r0"));
        assert_eq!(group.ranks[1].gpus[0].held_by.as_deref(), Some("solo r1"));
    }

    #[test]
    fn snapshot_json_has_nodes_and_groups() {
        let mut cluster = ClusterHistory::new();
        let n0 = node("r0", Some("alpha"), Some("10.0.0.1"));
        let n1 = node("local", None, None);
        cluster.ensure_nodes(&["r0".to_string(), "local".to_string()]);

        cluster.push_sample("r0", stateful_sample(100, 0, 2, 0, 0, Some(0.25)));
        cluster.push_sample("r0", stateful_sample(101, 1000, 2, 100, 20, Some(0.5)));
        cluster.push_error("local", "probe failed");

        let nodes = vec![n0, n1];
        let snapshot = snapshot_json(&cluster, &nodes, 1.0, 101);

        let nodes_json = snapshot["nodes"].as_array().expect("nodes array");
        assert_eq!(nodes_json.len(), 2);
        assert_eq!(nodes_json[0]["name"], "r0");
        assert_eq!(nodes_json[0]["cluster"], "alpha");
        assert_eq!(nodes_json[0]["health"], "ok");
        assert_eq!(nodes_json[0]["has_data"], true);
        assert_eq!(nodes_json[0]["serving"], true);
        assert_eq!(nodes_json[0]["prefill_raw"], 100.0);
        assert_eq!(nodes_json[0]["decode_raw"], 20.0);
        assert_eq!(nodes_json[1]["name"], "local");
        assert_eq!(nodes_json[1]["health"], "down");
        assert_eq!(nodes_json[1]["error"], "probe failed");
        assert_eq!(nodes_json[1]["has_data"], false);
        assert_eq!(nodes_json[1]["cluster"], "local");

        let groups_json = snapshot["groups"].as_array().expect("groups array");
        assert_eq!(groups_json.len(), 2);
        let alpha = &groups_json[0];
        assert_eq!(alpha["name"], "alpha");
        assert_eq!(alpha["state"], "live");
        assert_eq!(alpha["total_ranks"], 1);
        assert_eq!(alpha["live_ranks"], 1);
        assert_eq!(alpha["serving_ranks"], 1);
        assert_eq!(alpha["model"], "demo-model");
        assert_eq!(alpha["prefill_raw"], 100.0);
        assert_eq!(alpha["ranks"][0]["name"], "r0");
        assert_eq!(alpha["ranks"][0]["gpus"][0]["held_by"], "alpha r0");

        let local = &groups_json[1];
        assert_eq!(local["name"], "local");
        assert_eq!(local["state"], "down");
        assert_eq!(local["serving_ranks"], 0);
    }

    #[test]
    fn node_without_history_serializes_cleanly() {
        let cluster = ClusterHistory::new();
        let nodes = vec![node("fresh", Some("alpha"), None)];
        let snapshot = snapshot_json(&cluster, &nodes, 1.0, 123);
        assert_eq!(snapshot["nodes"][0]["health"], "connecting");
        assert_eq!(snapshot["nodes"][0]["has_data"], false);
        assert_eq!(snapshot["groups"][0]["state"], "down");
        assert_eq!(snapshot["groups"][0]["total_ranks"], 1);

        let _ = NodeHistory::new();
        let _ = Derived::default();
    }

    #[test]
    fn group_summary_and_snapshot_propagate_lattice_only_when_world_gt_one() {
        let mut cluster = ClusterHistory::new();
        let n0 = node("r0", Some("tp2"), Some("10.0.0.1"));
        let n1 = node("r1", Some("tp2"), Some("10.0.0.2"));

        let mut s0a = stateful_sample(100, 0, 1, 0, 0, Some(25.0));
        let mut s0b = stateful_sample(101, 1000, 1, 100, 50, Some(30.0));
        for (s, ops, bytes, secs) in [
            (&mut s0a, 10u64, 10_000_000u64, 0.002),
            (&mut s0b, 110u64, 260_000_000u64, 0.022),
        ] {
            let sv = s.serve.as_mut().unwrap();
            sv.lattice_world_size = 2;
            sv.lattice_rank = 0;
            sv.lattice_rails_active = 3;
            sv.lattice_qps_active = 6;
            sv.lattice_pinned_metal_regions = 4;
            sv.lattice_collectives_total = ops;
            sv.lattice_collective_bytes_total = bytes;
            sv.lattice_collective_seconds_total = secs;
            sv.lattice_collective_max_seconds = 0.000350;
        }
        cluster.push_sample("r0", s0a);
        cluster.push_sample("r0", s0b);
        cluster.push_sample("r1", stateful_sample(101, 1000, 0, 0, 0, None));

        let nodes = vec![n0, n1];
        let groups = summaries(&cluster, &nodes, 1.0, 101, false);
        let lat = groups[0].lattice.as_ref().expect("tp2 group has lattice");
        assert_eq!(lat.world_size, 2);
        assert_eq!(lat.rails_active, 3);
        assert_eq!(lat.qps_active, 6);
        assert_eq!(lat.pinned_metal_regions, 4);
        // 250_000_000 B/s * 8 / 1e9 = 2.0 Gb/s; 0.020 s / 100 ops = 200 µs/op.
        assert!((lat.collective_gbps - 2.0).abs() < 1e-9);
        assert!((lat.collective_avg_us.unwrap() - 200.0).abs() < 1e-6);

        let snap = snapshot_json(&cluster, &nodes, 1.0, 101);
        assert_eq!(snap["groups"][0]["lattice"]["world_size"], 2);
        assert_eq!(snap["groups"][0]["lattice"]["qps_active"], 6);
        assert!(snap["nodes"][1].get("lattice").is_none());
    }
}
