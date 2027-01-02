//! Monotonic-time rate derivation, rolling windows, delta histograms, and
//! per-node health tracking for `superalloy top`.

use std::collections::{HashMap, VecDeque};

use serde::Serialize;

use crate::sample::{Sample, ServeSample};

/// Maximum retained per-node history window (15 minutes) in seconds.
pub const MAX_HISTORY_SECS: u64 = 900;

/// Rolling window used for smoothed serving counters in seconds.
const ROLLING_WINDOW_SECS: f64 = 30.0;
/// Short rolling window used for the smoothed token rates in seconds.
const SHORT_WINDOW_SECS: f64 = 5.0;

/// Per-node liveness derived from the poll bookkeeping and data age.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Health {
    /// No poll has completed yet and none has failed.
    Connecting,
    /// The latest poll succeeded and the data is fresh (or polling is paused).
    Ok,
    /// The latest poll succeeded but the sample is older than allowed.
    Stale(u64),
    /// The latest poll failed with the given error.
    Down(String),
}

impl Default for Health {
    fn default() -> Self {
        Health::Connecting
    }
}

/// Derived live Lattice collective telemetry for a multi-rank serving node (`world_size > 1`).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct LatticeTelemetry {
    pub world_size: u32,
    pub rank: u32,
    pub rails_active: u32,
    pub qps_active: u32,
    pub pinned_metal_regions: u64,
    pub collectives_total: u64,
    pub collective_bytes_total: u64,
    /// Instantaneous collective throughput in gigabits per second (`Gb/s`).
    pub collective_gbps: f64,
    /// Instantaneous collective operation rate (`ops/s`).
    pub collective_ops_per_sec: f64,
    /// Average collective wall latency (`µs/op`), instantaneous when ops advanced else cumulative.
    pub collective_avg_us: Option<f64>,
    /// Maximum observed single collective wall latency (`µs`).
    pub collective_max_us: Option<f64>,
}

/// Point-in-time rates and rolling metrics computed for one [`Sample`].
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Derived {
    pub timestamp_unix: u64,
    pub monotonic_ms: u64,

    pub cpu_pct: f64,
    pub uma_pct: f64,
    pub uma_used_bytes: u64,
    pub uma_total_bytes: u64,
    pub swap_used_bytes: u64,

    pub gpu_util_pct: f64,
    pub gpu_in_use_bytes: u64,

    pub net_rx_bps: f64,
    pub net_tx_bps: f64,
    /// Per-interface `(name, rx_bps, tx_bps)`, busiest first.
    pub net_ifaces: Vec<(String, f64, f64)>,

    pub disk_read_bps: f64,
    pub disk_write_bps: f64,

    pub serving: bool,
    pub stack: String,
    pub model: Option<String>,
    pub poisoned: bool,

    pub prefill_raw: f64,
    pub prefill_smooth_5s: f64,
    pub prefill_avg_30s: f64,
    pub decode_raw: f64,
    pub decode_smooth_5s: f64,
    pub decode_avg_30s: f64,

    pub active_requests: u64,
    pub queued_requests: u64,
    pub finished_rps_30s: f64,
    pub preemptions_30s: f64,

    pub kv_pct: Option<f64>,
    pub kv_pages_used: u64,
    pub kv_pages_total: u64,
    pub kv_used_bytes: u64,

    pub prefix_hit_pct_30s: Option<f64>,
    pub prefix_reused_tok_ps: f64,

    pub temper_restores_ps: f64,
    pub temper_spills_ps: f64,

    pub spec_accept_per_step: Option<f64>,
    pub spec_accept_ratio: Option<f64>,

    pub ttft_p50_ms: Option<f64>,
    pub ttft_p95_ms: Option<f64>,
    pub tpot_p50_ms: Option<f64>,
    pub tpot_p95_ms: Option<f64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub lattice: Option<LatticeTelemetry>,
}

/// History and polling state for one node.
#[derive(Debug, Clone, Default)]
pub struct NodeHistory {
    /// Ring buffer of `(sample, derived)` pairs, oldest first.
    points: VecDeque<(Sample, Derived)>,
    pub last_error: Option<String>,
    pub last_ok_unix: Option<u64>,
    pub paused: bool,
}

impl NodeHistory {
    /// Creates an empty node history.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of retained samples.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether no sample has been retained yet.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Marks polling as paused or resumed; a paused node never goes stale.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    /// Records a failed poll without discarding previously good history.
    pub fn push_error(&mut self, err: String) {
        self.last_error = Some(err);
    }

    /// Derives rates for `sample`, appends it, prunes past [`MAX_HISTORY_SECS`],
    /// and refreshes the window-dependent rolling metrics.
    pub fn push_sample(&mut self, mut sample: Sample) {
        let mut derived = Derived {
            timestamp_unix: sample.timestamp_unix,
            monotonic_ms: sample.monotonic_ms,
            cpu_pct: sample.cpu.aggregate_pct.clamp(0.0, 100.0),
            uma_pct: sample.memory.used_fraction() * 100.0,
            uma_used_bytes: sample.memory.used_bytes,
            uma_total_bytes: sample.memory.total_bytes,
            swap_used_bytes: sample.memory.swap_used_bytes,
            gpu_util_pct: sample.gpus.first().map(|g| g.util_pct).unwrap_or(0.0),
            gpu_in_use_bytes: sample.gpus.first().map(|g| g.in_use_bytes).unwrap_or(0),
            ..Derived::default()
        };

        let prev_dt = self.points.back().and_then(|(prev, _)| {
            let delta_ms = sample.monotonic_ms.checked_sub(prev.monotonic_ms)?;
            (delta_ms > 0).then_some(delta_ms as f64 / 1000.0)
        });

        if let (Some((prev, _)), Some(dt)) = (self.points.back(), prev_dt) {
            derive_host_rates(prev, &sample, dt, &mut derived);
        }

        if let Some(serve) = sample.serve.as_ref() {
            derived.serving = true;
            derived.stack = serve.stack.clone();
            derived.model = serve.model.clone();
            derived.poisoned = serve.poisoned;
            derived.active_requests = serve.active_requests;
            derived.queued_requests = serve.queued_requests;
            derived.kv_pct = serve.kv_occupancy_pct;
            derived.kv_pages_used = serve.kv_pages_used;
            derived.kv_pages_total = serve.kv_pages_total;
            derived.kv_used_bytes = serve.kv_used_bytes;

            if serve.lattice_world_size > 1 {
                let cumulative_avg_us = if serve.lattice_collectives_total > 0 {
                    Some(
                        (serve.lattice_collective_seconds_total
                            / serve.lattice_collectives_total as f64)
                            * 1_000_000.0,
                    )
                } else {
                    None
                };
                let max_us = (serve.lattice_collective_max_seconds > 0.0)
                    .then_some(serve.lattice_collective_max_seconds * 1_000_000.0);
                derived.lattice = Some(LatticeTelemetry {
                    world_size: serve.lattice_world_size,
                    rank: serve.lattice_rank,
                    rails_active: serve.lattice_rails_active,
                    qps_active: serve.lattice_qps_active,
                    pinned_metal_regions: serve.lattice_pinned_metal_regions,
                    collectives_total: serve.lattice_collectives_total,
                    collective_bytes_total: serve.lattice_collective_bytes_total,
                    collective_gbps: 0.0,
                    collective_ops_per_sec: 0.0,
                    collective_avg_us: cumulative_avg_us,
                    collective_max_us: max_us,
                });
            }

            let mut carried_model: Option<String> = None;
            if let (Some((prev, prev_derived)), Some(dt)) = (self.points.back(), prev_dt) {
                if let Some(prev_serve) = prev.serve.as_ref() {
                    if !rate_segment_break(prev, &sample) {
                        if derived.model.is_none() {
                            carried_model = prev_derived.model.clone();
                            derived.model = carried_model.clone();
                        }
                        derive_serve_rates(prev_serve, serve, dt, &mut derived);
                    }
                }
            }
            if let (Some(model), Some(serve_mut)) = (carried_model, sample.serve.as_mut()) {
                serve_mut.model = Some(model);
            }
        }

        self.points.push_back((sample, derived));

        // Prune strictly older than the 15-minute retention window.
        let latest_ms = self
            .points
            .back()
            .map(|(s, _)| s.monotonic_ms)
            .unwrap_or_default();
        let max_ms = MAX_HISTORY_SECS.saturating_mul(1000);
        while self.points.len() > 1 {
            let front_ms = self
                .points
                .front()
                .map(|(s, _)| s.monotonic_ms)
                .unwrap_or(latest_ms);
            if latest_ms.saturating_sub(front_ms) > max_ms {
                self.points.pop_front();
            } else {
                break;
            }
        }

        let prefill_smooth_5s = self.time_weighted_mean(SHORT_WINDOW_SECS, |d| d.prefill_raw);
        let decode_smooth_5s = self.time_weighted_mean(SHORT_WINDOW_SECS, |d| d.decode_raw);
        let prefill_avg_30s = self.time_weighted_mean(ROLLING_WINDOW_SECS, |d| d.prefill_raw);
        let decode_avg_30s = self.time_weighted_mean(ROLLING_WINDOW_SECS, |d| d.decode_raw);
        let finished_rps_30s = self
            .window_counter_rate(ROLLING_WINDOW_SECS, |s| Some(s.completed_requests_total))
            .unwrap_or(0.0);
        let preemptions_30s = self
            .window_counter_delta(ROLLING_WINDOW_SECS, |s| Some(s.preemptions_total))
            .map(|d| d as f64)
            .unwrap_or(0.0);
        let prefix_hit_pct_30s = self.prefix_hit_pct();
        let (ttft_p50_ms, ttft_p95_ms, tpot_p50_ms, tpot_p95_ms) =
            self.window_histogram_quantiles_ms(ROLLING_WINDOW_SECS);

        if let Some((_, d)) = self.points.back_mut() {
            d.prefill_smooth_5s = prefill_smooth_5s;
            d.decode_smooth_5s = decode_smooth_5s;
            d.prefill_avg_30s = prefill_avg_30s;
            d.decode_avg_30s = decode_avg_30s;
            d.finished_rps_30s = finished_rps_30s;
            d.preemptions_30s = preemptions_30s;
            d.prefix_hit_pct_30s = prefix_hit_pct_30s;
            d.ttft_p50_ms = ttft_p50_ms;
            d.ttft_p95_ms = ttft_p95_ms;
            d.tpot_p50_ms = tpot_p50_ms;
            d.tpot_p95_ms = tpot_p95_ms;
        }

        self.last_error = None;
        self.last_ok_unix = Some(self.points.back().map(|(s, _)| s.timestamp_unix).unwrap_or(0));
    }

    /// Current health of the node at `now_unix` for the given poll interval.
    pub fn health(&self, now_unix: u64, interval_secs: f64, paused: bool) -> Health {
        if let Some(err) = &self.last_error {
            return Health::Down(err.clone());
        }
        let Some(last_ok) = self.last_ok_unix else {
            return Health::Connecting;
        };
        if paused || self.paused {
            return Health::Ok;
        }
        let age = now_unix.saturating_sub(last_ok);
        let stale_after = (interval_secs * 3.0).max(5.0);
        if age as f64 > stale_after {
            Health::Stale(age)
        } else {
            Health::Ok
        }
    }

    /// Newest retained `(sample, derived)` pair.
    pub fn latest(&self) -> Option<(&Sample, &Derived)> {
        self.points.back().map(|(s, d)| (s, d))
    }

    /// Extracted series of points within `window_secs` of the newest sample.
    pub fn window_series(&self, window_secs: u64, extract: impl Fn(&Derived) -> f64) -> Vec<f64> {
        let Some((last, _)) = self.points.back() else {
            return Vec::new();
        };
        let cutoff = last
            .monotonic_ms
            .saturating_sub(window_secs.saturating_mul(1000));
        self.points
            .iter()
            .filter(|(s, _)| s.monotonic_ms >= cutoff)
            .map(|(_, d)| extract(d))
            .collect()
    }

    /// Peak extracted value within `window_secs` of the newest sample.
    pub fn window_peak(&self, window_secs: u64, extract: impl Fn(&Derived) -> f64) -> f64 {
        let mut peak: Option<f64> = None;
        for value in self
            .window_series(window_secs, extract)
            .into_iter()
            .filter(|v| v.is_finite())
        {
            peak = Some(match peak {
                Some(current) => current.max(value),
                None => value,
            });
        }
        peak.unwrap_or(0.0)
    }

    /// Time-weighted mean of a per-sample rate over the trailing window.
    fn time_weighted_mean(&self, window_secs: f64, extract: impl Fn(&Derived) -> f64) -> f64 {
        let Some((last, _)) = self.points.back() else {
            return 0.0;
        };
        let end = last.monotonic_ms as f64 / 1000.0;
        let start = end - window_secs;
        let mut weighted = 0.0;
        let mut total = 0.0;
        for i in (1..self.points.len()).rev() {
            let (prev_s, _) = &self.points[i - 1];
            let (curr_s, curr_d) = &self.points[i];
            if rate_segment_break(prev_s, curr_s) {
                break;
            }
            let t1 = curr_s.monotonic_ms as f64 / 1000.0;
            let t0 = prev_s.monotonic_ms as f64 / 1000.0;
            if t1 <= start {
                break;
            }
            let overlap = (t1 - t0.max(start)).max(0.0);
            if overlap <= 0.0 {
                continue;
            }
            let rate = extract(curr_d);
            if rate.is_finite() {
                weighted += rate * overlap;
                total += overlap;
            }
        }
        if total > 0.0 { weighted / total } else { 0.0 }
    }

    /// Index of the oldest sample inside (or just at) the trailing counter
    /// window without crossing a reset or serving-segment boundary.
    fn window_base_index(&self, window_secs: f64) -> Option<usize> {
        let len = self.points.len();
        if len < 2 {
            return None;
        }
        let last_ms = self.points[len - 1].0.monotonic_ms;
        let window_ms = (window_secs * 1000.0).max(0.0) as u64;
        let mut base = None;
        for j in (0..len - 1).rev() {
            let (prev_s, _) = &self.points[j];
            let (curr_s, _) = &self.points[j + 1];
            if rate_segment_break(prev_s, curr_s) {
                break;
            }
            base = Some(j);
            if last_ms.saturating_sub(prev_s.monotonic_ms) >= window_ms {
                break;
            }
        }
        base
    }

    /// Delta of a cumulative serving counter across the trailing window.
    fn window_counter_delta(
        &self,
        window_secs: f64,
        extract: impl Fn(&ServeSample) -> Option<u64>,
    ) -> Option<u64> {
        let (last, _) = self.points.back()?;
        let curr = extract(last.serve.as_ref()?)?;
        let base_idx = self.window_base_index(window_secs)?;
        let (base_sample, _) = self.points.get(base_idx)?;
        let base = extract(base_sample.serve.as_ref()?)?;
        curr.checked_sub(base)
    }

    /// Per-second rate of a cumulative serving counter across the trailing window.
    fn window_counter_rate(
        &self,
        window_secs: f64,
        extract: impl Fn(&ServeSample) -> Option<u64>,
    ) -> Option<f64> {
        let (last, _) = self.points.back()?;
        let base_idx = self.window_base_index(window_secs)?;
        let (base_sample, _) = self.points.get(base_idx)?;
        let elapsed_ms = last.monotonic_ms.checked_sub(base_sample.monotonic_ms)?;
        if elapsed_ms == 0 {
            return None;
        }
        let delta = self.window_counter_delta(window_secs, extract)?;
        Some(delta as f64 / (elapsed_ms as f64 / 1000.0))
    }

    /// Ratio of two cumulative counter deltas across the trailing window.
    fn window_ratio(
        &self,
        window_secs: f64,
        num: impl Fn(&ServeSample) -> u64,
        den: impl Fn(&ServeSample) -> u64,
    ) -> Option<f64> {
        let (last, _) = self.points.back()?;
        let curr = last.serve.as_ref()?;
        let base_idx = self.window_base_index(window_secs)?;
        let (base_sample, _) = self.points.get(base_idx)?;
        let base = base_sample.serve.as_ref()?;
        let den_delta = den(curr).checked_sub(den(base))?;
        if den_delta == 0 {
            return None;
        }
        let num_delta = num(curr).checked_sub(num(base))?;
        Some(num_delta as f64 / den_delta as f64)
    }

    fn prefix_hit_pct(&self) -> Option<f64> {
        let ratio = self.window_ratio(
            ROLLING_WINDOW_SECS,
            |s| s.prefix_hits_total,
            |s| s.prefix_hits_total.saturating_add(s.prefix_misses_total),
        );
        if let Some(ratio) = ratio {
            return Some(ratio * 100.0);
        }
        self.points
            .back()
            .and_then(|(s, _)| s.serve.as_ref())
            .and_then(|s| s.prefix_hit_rate())
            .map(|r| r * 100.0)
    }

    fn window_histogram_quantiles_ms(
        &self,
        window_secs: f64,
    ) -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
        let Some((last_sample, _)) = self.points.back() else {
            return (None, None, None, None);
        };
        let Some(base_idx) = self.window_base_index(window_secs) else {
            return (None, None, None, None);
        };
        let Some((base_sample, _)) = self.points.get(base_idx) else {
            return (None, None, None, None);
        };
        let (Some(base_serve), Some(curr_serve)) =
            (base_sample.serve.as_ref(), last_sample.serve.as_ref())
        else {
            return (None, None, None, None);
        };
        let (ttft_p50_ms, ttft_p95_ms) =
            delta_histogram_quantiles_ms(&base_serve.ttft_buckets, &curr_serve.ttft_buckets);
        let (tpot_p50_ms, tpot_p95_ms) =
            delta_histogram_quantiles_ms(&base_serve.tpot_buckets, &curr_serve.tpot_buckets);
        (ttft_p50_ms, ttft_p95_ms, tpot_p50_ms, tpot_p95_ms)
    }
}

/// Cluster-wide history keyed by node name.
#[derive(Debug, Clone, Default)]
pub struct ClusterHistory {
    pub nodes: HashMap<String, NodeHistory>,
}

impl ClusterHistory {
    /// Creates an empty cluster history.
    pub fn new() -> Self {
        Self::default()
    }

    /// Ensures a history entry exists for every named node.
    pub fn ensure_nodes(&mut self, names: &[String]) {
        for name in names {
            self.nodes.entry(name.clone()).or_default();
        }
    }

    /// Borrows one node's history.
    pub fn node(&self, name: &str) -> Option<&NodeHistory> {
        self.nodes.get(name)
    }

    /// Mutably borrows one node's history.
    pub fn node_mut(&mut self, name: &str) -> Option<&mut NodeHistory> {
        self.nodes.get_mut(name)
    }

    /// Records a successful sample for `node`.
    pub fn push_sample(&mut self, node: impl Into<String>, sample: Sample) {
        self.nodes
            .entry(node.into())
            .or_default()
            .push_sample(sample);
    }

    /// Records a failed poll for `node`.
    pub fn push_error(&mut self, node: impl Into<String>, err: impl Into<String>) {
        self.nodes
            .entry(node.into())
            .or_default()
            .push_error(err.into());
    }

    /// Iterates over all node histories.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &NodeHistory)> {
        self.nodes.iter()
    }
}

fn derive_host_rates(prev: &Sample, curr: &Sample, dt: f64, derived: &mut Derived) {
    let prev_net: HashMap<&str, (u64, u64)> = prev
        .net
        .iter()
        .map(|iface| (iface.name.as_str(), (iface.rx_bytes, iface.tx_bytes)))
        .collect();
    let mut ifaces: Vec<(String, f64, f64)> = Vec::new();
    let mut rx_total = 0.0;
    let mut tx_total = 0.0;
    for iface in &curr.net {
        if iface.name == "lo" || iface.name == "lo0" {
            continue;
        }
        let Some(&(prev_rx, prev_tx)) = prev_net.get(iface.name.as_str()) else {
            continue;
        };
        let rx = iface.rx_bytes.checked_sub(prev_rx).unwrap_or(0) as f64 / dt;
        let tx = iface.tx_bytes.checked_sub(prev_tx).unwrap_or(0) as f64 / dt;
        rx_total += rx;
        tx_total += tx;
        ifaces.push((iface.name.clone(), rx, tx));
    }
    ifaces.sort_by(|a, b| {
        (b.1 + b.2)
            .total_cmp(&(a.1 + a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    derived.net_rx_bps = rx_total;
    derived.net_tx_bps = tx_total;
    derived.net_ifaces = ifaces;
    derived.disk_read_bps =
        curr.disk.read_bytes.checked_sub(prev.disk.read_bytes).unwrap_or(0) as f64 / dt;
    derived.disk_write_bps =
        curr.disk.write_bytes.checked_sub(prev.disk.write_bytes).unwrap_or(0) as f64 / dt;
}

fn derive_serve_rates(prev: &ServeSample, curr: &ServeSample, dt: f64, derived: &mut Derived) {
    derived.prefill_raw =
        curr.prefill_tokens_total.saturating_sub(prev.prefill_tokens_total) as f64 / dt;
    derived.decode_raw =
        curr.decode_tokens_total.saturating_sub(prev.decode_tokens_total) as f64 / dt;
    derived.prefix_reused_tok_ps = curr
        .prefix_reused_tokens_total
        .saturating_sub(prev.prefix_reused_tokens_total) as f64
        / dt;
    derived.temper_restores_ps =
        curr.temper_restores_total.saturating_sub(prev.temper_restores_total) as f64 / dt;
    derived.temper_spills_ps =
        curr.temper_spills_total.saturating_sub(prev.temper_spills_total) as f64 / dt;

    let steps = curr
        .speculative_steps_total
        .saturating_sub(prev.speculative_steps_total);
    let accepted = curr
        .speculative_accepted_total
        .saturating_sub(prev.speculative_accepted_total);
    let drafted = curr
        .speculative_drafted_total
        .saturating_sub(prev.speculative_drafted_total);
    if steps > 0 {
        derived.spec_accept_per_step = Some(accepted as f64 / steps as f64);
    }
    if drafted > 0 {
        derived.spec_accept_ratio = Some(accepted as f64 / drafted as f64);
    }

    if let Some(lattice) = derived.lattice.as_mut() {
        if prev.lattice_world_size == curr.lattice_world_size {
            let d_ops = curr
                .lattice_collectives_total
                .saturating_sub(prev.lattice_collectives_total);
            let d_bytes = curr
                .lattice_collective_bytes_total
                .saturating_sub(prev.lattice_collective_bytes_total);
            let d_secs = (curr.lattice_collective_seconds_total
                - prev.lattice_collective_seconds_total)
                .max(0.0);
            lattice.collective_gbps = (d_bytes as f64 * 8.0) / (dt * 1_000_000_000.0);
            lattice.collective_ops_per_sec = d_ops as f64 / dt;
            if d_ops > 0 {
                lattice.collective_avg_us = Some((d_secs / d_ops as f64) * 1_000_000.0);
            }
        }
    }
}

/// True when cumulative serving counters went backwards.
fn serve_counter_reset(prev: &ServeSample, curr: &ServeSample) -> bool {
    curr.completed_requests_total < prev.completed_requests_total
        || curr.failed_requests_total < prev.failed_requests_total
        || curr.preemptions_total < prev.preemptions_total
        || curr.prefill_tokens_total < prev.prefill_tokens_total
        || curr.decode_tokens_total < prev.decode_tokens_total
        || curr.prefix_hits_total < prev.prefix_hits_total
        || curr.prefix_misses_total < prev.prefix_misses_total
        || curr.prefix_reused_tokens_total < prev.prefix_reused_tokens_total
        || curr.temper_restores_total < prev.temper_restores_total
        || curr.temper_spills_total < prev.temper_spills_total
        || curr.speculative_steps_total < prev.speculative_steps_total
        || curr.speculative_drafted_total < prev.speculative_drafted_total
        || curr.speculative_accepted_total < prev.speculative_accepted_total
        || curr.pipelined_frames_total < prev.pipelined_frames_total
        || curr.lattice_collectives_total < prev.lattice_collectives_total
        || curr.lattice_collective_bytes_total < prev.lattice_collective_bytes_total
        || curr.lattice_collective_seconds_total + 1e-9 < prev.lattice_collective_seconds_total
}

/// True when two consecutive samples cannot share a continuous rate segment:
/// time went backwards, serving appeared/disappeared, the stack or model
/// changed, or a cumulative counter reset.
fn rate_segment_break(prev: &Sample, curr: &Sample) -> bool {
    if curr.monotonic_ms <= prev.monotonic_ms {
        return true;
    }
    match (prev.serve.as_ref(), curr.serve.as_ref()) {
        (None, None) => false,
        (Some(p), Some(c)) => {
            let model_changed = matches!(
                (p.model.as_deref(), c.model.as_deref()),
                (Some(pm), Some(cm)) if pm != cm
            );
            p.stack != c.stack || model_changed || serve_counter_reset(p, c)
        }
        _ => true,
    }
}

/// Interpolates a quantile from cumulative histogram buckets `(upper_bound,
/// cumulative_count)` using linear interpolation between bucket bounds.
///
/// Bounds are expected in the same unit as the desired output (seconds for
/// Prometheus latency histograms). An `+Inf` bucket is honored as the catch-all
/// upper tail, which resolves to the last finite bound.
pub fn interpolate_histogram_quantile(buckets: &[(f64, u64)], q: f64) -> Option<f64> {
    if buckets.is_empty() || !q.is_finite() || q <= 0.0 || q > 1.0 {
        return None;
    }
    if buckets.iter().any(|(bound, _)| bound.is_nan()) {
        return None;
    }
    let mut sorted = buckets.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    if sorted.windows(2).any(|w| w[1].1 < w[0].1) {
        return None;
    }
    let total = sorted.last().map(|(_, count)| *count)?;
    if total == 0 {
        return None;
    }
    let target = total as f64 * q;
    let (mut last_bound, mut last_count) = (0.0_f64, 0_u64);
    for &(bound, count) in &sorted {
        if count as f64 >= target {
            if bound.is_infinite() {
                return (last_bound > 0.0).then_some(last_bound);
            }
            if count <= last_count {
                return Some(bound);
            }
            let span = (count - last_count) as f64;
            let fraction = (target - last_count as f64) / span;
            return Some(last_bound + (bound - last_bound) * fraction);
        }
        last_bound = bound;
        last_count = count;
    }
    None
}

/// Subtracts cumulative buckets `base` from `curr` by upper bound.
fn delta_histogram_buckets(base: &[(f64, u64)], curr: &[(f64, u64)]) -> Option<Vec<(f64, u64)>> {
    if base.is_empty() || curr.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(curr.len());
    for &(bound, count) in curr {
        let (_, base_count) = base.iter().find(|(b, _)| *b == bound)?;
        if count < *base_count {
            return None;
        }
        out.push((bound, count - *base_count));
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Some(out)
}

/// Delta-histogram p50/p95 in milliseconds over a time window.
fn delta_histogram_quantiles_ms(
    base: &[(f64, u64)],
    curr: &[(f64, u64)],
) -> (Option<f64>, Option<f64>) {
    let Some(delta) = delta_histogram_buckets(base, curr) else {
        return (None, None);
    };
    let p50 = interpolate_histogram_quantile(&delta, 0.5).map(|seconds| seconds * 1000.0);
    let p95 = interpolate_histogram_quantile(&delta, 0.95).map(|seconds| seconds * 1000.0);
    (p50, p95)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::{
        CpuSample, DiskCounters, NetIface, ServeSample, UmaMemory,
    };

    fn sample_at(unix: u64, mono_ms: u64) -> Sample {
        Sample {
            timestamp_unix: unix,
            monotonic_ms: mono_ms,
            ..Sample::default()
        }
    }

    fn serve_base(stack: &str, model: Option<&str>) -> ServeSample {
        ServeSample {
            stack: stack.to_string(),
            model: model.map(str::to_string),
            ..ServeSample::default()
        }
    }

    fn serving_sample(
        unix: u64,
        mono_ms: u64,
        prefill: u64,
        decode: u64,
    ) -> Sample {
        let mut s = sample_at(unix, mono_ms);
        let mut serve = serve_base("superalloy", Some("demo-model"));
        serve.prefill_tokens_total = prefill;
        serve.decode_tokens_total = decode;
        s.serve = Some(serve);
        s
    }

    #[test]
    fn monotonic_rate_math_from_counters() {
        let mut h = NodeHistory::new();

        let mut first = sample_at(100, 0);
        first.cpu = CpuSample {
            aggregate_pct: 42.5,
            ..CpuSample::default()
        };
        first.memory = UmaMemory {
            total_bytes: 1000,
            used_bytes: 500,
            swap_used_bytes: 250,
            ..UmaMemory::default()
        };
        first.net = vec![
            NetIface {
                name: "en0".into(),
                rx_bytes: 1000,
                tx_bytes: 2000,
            },
            NetIface {
                name: "lo0".into(),
                rx_bytes: 0,
                tx_bytes: 0,
            },
        ];
        first.disk = DiskCounters {
            read_bytes: 100,
            write_bytes: 200,
        };
        let mut serve = serve_base("superalloy", Some("demo-model"));
        serve.active_requests = 2;
        serve.queued_requests = 1;
        serve.kv_occupancy_pct = Some(37.5);
        serve.kv_pages_used = 4;
        serve.kv_pages_total = 8;
        serve.kv_used_bytes = 4096;
        first.serve = Some(serve);
        h.push_sample(first);

        let first_d = h.latest().expect("latest").1;
        assert_eq!(first_d.cpu_pct, 42.5);
        assert_eq!(first_d.uma_pct, 50.0);
        assert_eq!(first_d.uma_used_bytes, 500);
        assert_eq!(first_d.uma_total_bytes, 1000);
        assert_eq!(first_d.swap_used_bytes, 250);
        assert_eq!(first_d.prefill_raw, 0.0);
        assert_eq!(first_d.decode_raw, 0.0);
        assert_eq!(first_d.net_rx_bps, 0.0);
        assert_eq!(first_d.kv_pct, Some(37.5));
        assert_eq!(first_d.active_requests, 2);
        assert_eq!(first_d.queued_requests, 1);

        let mut second = sample_at(102, 2000);
        second.memory = UmaMemory {
            total_bytes: 1000,
            used_bytes: 600,
            ..UmaMemory::default()
        };
        second.net = vec![
            NetIface {
                name: "en0".into(),
                rx_bytes: 5000,
                tx_bytes: 8000,
            },
            NetIface {
                name: "lo0".into(),
                rx_bytes: 9999,
                tx_bytes: 9999,
            },
        ];
        second.disk = DiskCounters {
            read_bytes: 1100,
            write_bytes: 2200,
        };
        let mut serve2 = serve_base("superalloy", Some("demo-model"));
        serve2.prefill_tokens_total = 1000;
        serve2.decode_tokens_total = 400;
        serve2.completed_requests_total = 6;
        serve2.preemptions_total = 3;
        serve2.prefix_hits_total = 75;
        serve2.prefix_misses_total = 25;
        serve2.prefix_reused_tokens_total = 500;
        serve2.temper_restores_total = 4;
        serve2.temper_spills_total = 2;
        serve2.speculative_steps_total = 10;
        serve2.speculative_drafted_total = 12;
        serve2.speculative_accepted_total = 8;
        second.serve = Some(serve2);
        h.push_sample(second);

        let d = h.latest().expect("latest").1;
        // 2 second interval: 1000 prefill tok/s, 200 decode tok/s.
        assert_eq!(d.prefill_raw, 500.0);
        assert_eq!(d.decode_raw, 200.0);
        assert_eq!(d.prefill_smooth_5s, 500.0);
        assert_eq!(d.decode_smooth_5s, 200.0);
        assert_eq!(d.prefill_avg_30s, 500.0);
        assert_eq!(d.decode_avg_30s, 200.0);
        assert_eq!(d.finished_rps_30s, 3.0);
        assert_eq!(d.preemptions_30s, 3.0);
        assert_eq!(d.prefix_hit_pct_30s, Some(75.0));
        assert_eq!(d.prefix_reused_tok_ps, 250.0);
        assert_eq!(d.temper_restores_ps, 2.0);
        assert_eq!(d.temper_spills_ps, 1.0);
        assert_eq!(d.spec_accept_per_step, Some(0.8));
        assert_eq!(d.spec_accept_ratio, Some(8.0 / 12.0));
        // net: en0 rx 4000/2 = 2000, tx 6000/2 = 3000; loopback excluded.
        assert_eq!(d.net_rx_bps, 2000.0);
        assert_eq!(d.net_tx_bps, 3000.0);
        assert_eq!(d.net_ifaces, vec![("en0".to_string(), 2000.0, 3000.0)]);
        assert_eq!(d.disk_read_bps, 500.0);
        assert_eq!(d.disk_write_bps, 1000.0);
    }

    #[test]
    fn counter_reset_absorbs_spike_and_starts_fresh_segment() {
        let mut h = NodeHistory::new();
        h.push_sample(serving_sample(1, 0, 0, 0));
        h.push_sample(serving_sample(2, 1000, 1000, 500));

        let before = h.latest().unwrap().1.clone();
        assert_eq!(before.prefill_raw, 1000.0);
        assert_eq!(before.decode_raw, 500.0);
        assert_eq!(before.prefill_smooth_5s, 1000.0);

        // Server restarted: counters are now tiny instead of huge.
        h.push_sample(serving_sample(3, 2000, 50, 20));
        let reset = h.latest().unwrap().1.clone();
        assert_eq!(reset.prefill_raw, 0.0);
        assert_eq!(reset.decode_raw, 0.0);
        assert_eq!(reset.prefill_smooth_5s, 0.0);
        assert_eq!(reset.decode_avg_30s, 0.0);

        // New segment measures deltas from the reset baseline only.
        h.push_sample(serving_sample(4, 3000, 150, 70));
        let after = h.latest().unwrap().1.clone();
        assert_eq!(after.prefill_raw, 100.0);
        assert_eq!(after.decode_raw, 50.0);
        assert_eq!(after.prefill_smooth_5s, 100.0);
        assert_eq!(after.decode_avg_30s, 50.0);
    }

    #[test]
    fn stack_or_model_change_breaks_rate_segment() {
        let mut h = NodeHistory::new();
        h.push_sample(serving_sample(1, 0, 0, 0));
        h.push_sample(serving_sample(2, 1000, 100, 50));
        assert_eq!(h.latest().unwrap().1.prefill_raw, 100.0);

        let mut changed_stack = serving_sample(3, 2000, 500, 400);
        if let Some(serve) = changed_stack.serve.as_mut() {
            serve.stack = "vllm".to_string();
        }
        h.push_sample(changed_stack);
        let d = h.latest().unwrap().1;
        assert_eq!(d.prefill_raw, 0.0);
        assert_eq!(d.decode_raw, 0.0);
        assert_eq!(d.stack, "vllm");

        let mut changed_model = serving_sample(4, 3000, 900, 800);
        if let Some(serve) = changed_model.serve.as_mut() {
            serve.stack = "vllm".to_string();
            serve.model = Some("other-model".to_string());
        }
        h.push_sample(changed_model);
        let d = h.latest().unwrap().1;
        assert_eq!(d.prefill_raw, 0.0);
        assert_eq!(d.decode_raw, 0.0);
        assert_eq!(d.model.as_deref(), Some("other-model"));

        // Transient /v1/models timeout (model = None) must NOT break rates or drop model name.
        let mut missing_model = serving_sample(5, 4000, 1200, 950);
        if let Some(serve) = missing_model.serve.as_mut() {
            serve.stack = "vllm".to_string();
            serve.model = None;
        }
        h.push_sample(missing_model);
        let d = h.latest().unwrap().1;
        assert_eq!(d.prefill_raw, 300.0);
        assert_eq!(d.decode_raw, 150.0);
        assert_eq!(d.model.as_deref(), Some("other-model"));
    }

    #[test]
    fn five_second_and_thirty_second_rolling_averages() {
        let mut h = NodeHistory::new();
        // t=0..5: +100 prefill per second => rate 100 tok/s.
        // t=6..8: no new tokens => rate 0 tok/s.
        for t in 0..=8u64 {
            let prefill = if t <= 5 { t * 100 } else { 500 };
            h.push_sample(serving_sample(t, t * 1000, prefill, 0));
        }
        let d = h.latest().unwrap().1;
        // Last 5s (t=3..8) covers rates 100,100,0,0,0 => mean 40.
        assert!((d.prefill_smooth_5s - 40.0).abs() < 1e-9);
        // Last 30s covers 5 intervals at 100 + 3 at 0 => 500/8 = 62.5.
        assert!((d.prefill_avg_30s - 62.5).abs() < 1e-9);
        assert!((d.decode_avg_30s - 0.0).abs() < 1e-9);
    }

    #[test]
    fn interpolate_histogram_quantile_linear_between_bounds() {
        let buckets = [(0.1, 4), (0.5, 8), (1.0, 10), (f64::INFINITY, 10)];
        let p50 = interpolate_histogram_quantile(&buckets, 0.5).unwrap();
        assert!((p50 - 0.2).abs() < 1e-12);
        let p95 = interpolate_histogram_quantile(&buckets, 0.95).unwrap();
        assert!((p95 - 0.875).abs() < 1e-12);

        // Target landing in the +Inf bucket clamps to the last finite bound.
        let tail = [(0.05, 5), (f64::INFINITY, 10)];
        let tail_p95 = interpolate_histogram_quantile(&tail, 0.95).unwrap();
        assert!((tail_p95 - 0.05).abs() < 1e-12);

        // Unsorted input is sorted before interpolation.
        let unsorted = [(0.5, 8), (0.1, 4), (f64::INFINITY, 10)];
        let unsorted_p50 = interpolate_histogram_quantile(&unsorted, 0.5).unwrap();
        assert!((unsorted_p50 - 0.2).abs() < 1e-12);

        // Missing +Inf still interpolates over the finite total.
        let finite = [(0.1, 5), (0.5, 10)];
        assert!(interpolate_histogram_quantile(&finite, 0.5).is_some());

        assert!(interpolate_histogram_quantile(&[], 0.5).is_none());
        assert!(interpolate_histogram_quantile(&buckets, 0.0).is_none());
        assert!(interpolate_histogram_quantile(&[(0.1, 0), (f64::INFINITY, 0)], 0.5).is_none());
        // Non-monotonic cumulative counts are rejected.
        assert!(
            interpolate_histogram_quantile(&[(0.1, 5), (0.2, 3), (f64::INFINITY, 5)], 0.5)
                .is_none()
        );
    }

    #[test]
    fn delta_histogram_percentiles_over_window_in_ms() {
        let mut h = NodeHistory::new();

        let mut first = serve_base("superalloy", Some("demo-model"));
        first.ttft_buckets = vec![
            (0.1, 0),
            (0.5, 0),
            (1.0, 0),
            (f64::INFINITY, 0),
        ];
        first.tpot_buckets = vec![(0.01, 0), (0.05, 0), (f64::INFINITY, 0)];
        let mut s1 = sample_at(1, 0);
        s1.serve = Some(first);
        h.push_sample(s1);

        let mut second = serve_base("superalloy", Some("demo-model"));
        // Deltas: 4, 8, 10, 10 => p50 = 0.2s, p95 = 0.875s.
        second.ttft_buckets = vec![
            (0.1, 4),
            (0.5, 8),
            (1.0, 10),
            (f64::INFINITY, 10),
        ];
        // Deltas: 5, 9, 10 => p50 = 0.01s, p95 lands in +Inf => 0.05s.
        second.tpot_buckets = vec![(0.01, 5), (0.05, 9), (f64::INFINITY, 10)];
        let mut s2 = sample_at(2, 1000);
        s2.serve = Some(second);
        h.push_sample(s2);

        let d = h.latest().unwrap().1;
        assert!((d.ttft_p50_ms.unwrap() - 200.0).abs() < 1e-9);
        assert!((d.ttft_p95_ms.unwrap() - 875.0).abs() < 1e-9);
        assert!((d.tpot_p50_ms.unwrap() - 10.0).abs() < 1e-9);
        assert!((d.tpot_p95_ms.unwrap() - 50.0).abs() < 1e-9);

        // With no new histogram observations the deltas are empty.
        let mut third = serve_base("superalloy", Some("demo-model"));
        third.ttft_buckets = vec![
            (0.1, 4),
            (0.5, 8),
            (1.0, 10),
            (f64::INFINITY, 10),
        ];
        third.tpot_buckets = vec![(0.01, 5), (0.05, 9), (f64::INFINITY, 10)];
        let mut s3 = sample_at(34, 34_000);
        s3.serve = Some(third);
        h.push_sample(s3);
        let d = h.latest().unwrap().1;
        assert!(d.ttft_p50_ms.is_none());
        assert!(d.ttft_p95_ms.is_none());
        assert!(d.tpot_p50_ms.is_none());
        assert!(d.tpot_p95_ms.is_none());
    }

    #[test]
    fn health_staleness_pause_and_error_transitions() {
        let mut h = NodeHistory::new();
        assert_eq!(h.health(100, 1.0, false), Health::Connecting);

        h.push_sample(sample_at(100, 0));
        assert_eq!(h.health(100, 1.0, false), Health::Ok);
        // Threshold is max(5.0, interval*3.0) = 5.0.
        assert_eq!(h.health(105, 1.0, false), Health::Ok);
        assert_eq!(h.health(106, 1.0, false), Health::Stale(6));

        // Pausing suppresses staleness.
        assert_eq!(h.health(10_000, 1.0, true), Health::Ok);
        h.set_paused(true);
        assert_eq!(h.health(10_000, 1.0, false), Health::Ok);
        h.set_paused(false);
        assert_eq!(h.health(10_000, 1.0, false), Health::Stale(9900));

        // Longer intervals widen the staleness threshold to interval * 3.
        h.push_sample(sample_at(200, 2000));
        assert_eq!(h.health(208, 3.0, false), Health::Ok);
        assert_eq!(h.health(210, 3.0, false), Health::Stale(10));

        // Errors surface immediately as Down; a fresh sample clears them.
        h.push_error("connection refused".to_string());
        assert_eq!(
            h.health(200, 1.0, false),
            Health::Down("connection refused".to_string())
        );
        h.push_sample(sample_at(201, 3000));
        assert_eq!(h.health(201, 1.0, false), Health::Ok);
        assert!(h.last_error.is_none());
        assert_eq!(h.last_ok_unix, Some(201));
    }

    #[test]
    fn window_series_peak_and_retention_pruning() {
        let mut h = NodeHistory::new();
        for t in 0..=1200u64 {
            let mut s = sample_at(t, t * 1000);
            s.memory = UmaMemory {
                total_bytes: 100,
                used_bytes: t % 100,
                ..UmaMemory::default()
            };
            h.push_sample(s);
        }
        assert_eq!(h.len(), MAX_HISTORY_SECS as usize + 1);
        let series = h.window_series(10, |d| d.uma_used_bytes as f64);
        assert_eq!(series.len(), 11);
        let peak = h.window_peak(10, |d| d.uma_used_bytes as f64);
        assert!(peak >= 0.0 && peak <= 99.0);
        // Nothing older than 15 minutes remains.
        let earliest = h.window_series(MAX_HISTORY_SECS + 1, |d| d.timestamp_unix as f64);
        assert!(earliest.iter().all(|t| *t >= 300.0));

        let empty = NodeHistory::new();
        assert!(empty.window_series(10, |d| d.cpu_pct).is_empty());
        assert_eq!(empty.window_peak(10, |d| d.cpu_pct), 0.0);
    }

    #[test]
    fn cluster_history_tracks_nodes_independently() {
        let mut cluster = ClusterHistory::new();
        cluster.ensure_nodes(&["a".to_string(), "b".to_string()]);
        assert!(cluster.node("a").is_some());
        assert!(cluster.node("missing").is_none());

        cluster.push_sample("a", sample_at(10, 1000));
        cluster.push_error("b", "no route");
        assert_eq!(cluster.node("a").unwrap().health(10, 1.0, false), Health::Ok);
        assert_eq!(
            cluster.node("b").unwrap().health(10, 1.0, false),
            Health::Down("no route".to_string())
        );
        assert_eq!(cluster.iter().count(), 2);
    }

    #[test]
    fn lattice_collective_rates_gbps_and_latency_us() {
        let mut h = NodeHistory::new();

        // Single-Mac sample (`lattice_world_size == 0` or `1`) yields `None`.
        let single = serving_sample(100, 0, 10, 5);
        h.push_sample(single);
        assert!(h.latest().unwrap().1.lattice.is_none());

        // Multi-rank TP2 sample 1: 100 ops, 100 MB, 0.020 s (cumulative 200 µs/op).
        let mut s1 = serving_sample(101, 1000, 20, 10);
        let sv1 = s1.serve.as_mut().unwrap();
        sv1.lattice_world_size = 2;
        sv1.lattice_rank = 0;
        sv1.lattice_rails_active = 3;
        sv1.lattice_qps_active = 6;
        sv1.lattice_pinned_metal_regions = 4;
        sv1.lattice_collectives_total = 100;
        sv1.lattice_collective_bytes_total = 100_000_000;
        sv1.lattice_collective_seconds_total = 0.020;
        sv1.lattice_collective_max_seconds = 0.000400;
        h.push_sample(s1);

        let l1 = h.latest().unwrap().1.lattice.as_ref().expect("tp2 lattice");
        assert_eq!(l1.world_size, 2);
        assert_eq!(l1.rails_active, 3);
        assert_eq!(l1.qps_active, 6);
        assert_eq!(l1.pinned_metal_regions, 4);
        assert_eq!(l1.collective_gbps, 0.0);
        assert!((l1.collective_avg_us.unwrap() - 200.0).abs() < 1e-6);
        assert!((l1.collective_max_us.unwrap() - 400.0).abs() < 1e-6);

        // Multi-rank TP2 sample 2 (2 seconds later): +200 ops, +500_000_000 bytes (2.0 Gb/s), +0.030 s (150 µs/op).
        let mut s2 = serving_sample(103, 3000, 40, 20);
        let sv2 = s2.serve.as_mut().unwrap();
        sv2.lattice_world_size = 2;
        sv2.lattice_rank = 0;
        sv2.lattice_rails_active = 3;
        sv2.lattice_qps_active = 6;
        sv2.lattice_pinned_metal_regions = 4;
        sv2.lattice_collectives_total = 300;
        sv2.lattice_collective_bytes_total = 600_000_000;
        sv2.lattice_collective_seconds_total = 0.050;
        sv2.lattice_collective_max_seconds = 0.000450;
        h.push_sample(s2);

        let l2 = h.latest().unwrap().1.lattice.as_ref().expect("tp2 lattice 2");
        // 500_000_000 bytes * 8 bits / (2.0 s * 1e9) = 2.0 Gb/s.
        assert!((l2.collective_gbps - 2.0).abs() < 1e-9);
        assert!((l2.collective_ops_per_sec - 100.0).abs() < 1e-9);
        // 0.030 s / 200 ops = 150 µs/op.
        assert!((l2.collective_avg_us.unwrap() - 150.0).abs() < 1e-6);
        assert!((l2.collective_max_us.unwrap() - 450.0).abs() < 1e-6);

        // Counter reset (server restart): rate drops cleanly to 0 rather than underflowing.
        let mut s3 = serving_sample(104, 4000, 0, 0);
        let sv3 = s3.serve.as_mut().unwrap();
        sv3.lattice_world_size = 2;
        sv3.lattice_collectives_total = 10;
        sv3.lattice_collective_bytes_total = 1_000_000;
        sv3.lattice_collective_seconds_total = 0.001;
        h.push_sample(s3);
        let l3 = h.latest().unwrap().1.lattice.as_ref().expect("tp2 reset");
        assert_eq!(l3.collective_gbps, 0.0);
        assert!((l3.collective_avg_us.unwrap() - 100.0).abs() < 1e-6);
    }
}
