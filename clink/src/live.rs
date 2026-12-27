//! Rolling instantaneous telemetry engine (`LiveTelemetryRing`) for live `clink tui`
//! and `clink web` observability.
//!
//! Computes instantaneous prefill/decode/reuse throughput, prefix-cache hit ratio,
//! speculative acceptance length (`alpha`) & step rate, KV cache occupancy, concurrency,
//! and Apple Silicon GPU/UMA/swap/thermal telemetry from consecutive `ForgeMetrics` and
//! `HostTelemetry` snapshots while safely absorbing server restarts / counter resets.

use std::collections::VecDeque;

use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::models::{ClusterTopology, ForgeMetrics};

/// Default ring capacity (180 samples = 90s at 500ms cadence or 3m at 1s cadence).
pub const DEFAULT_LIVE_CAPACITY: usize = 180;

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

/// Point-in-time Apple Silicon / host hardware telemetry summary extracted from `ClusterTopology`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HostTelemetry {
    pub host: String,
    pub chip_name: String,
    pub hardware_model: String,
    pub gpu_core_count: Option<u32>,
    pub gpu_util_pct: Option<f64>,
    pub renderer_util_pct: Option<f64>,
    pub tiler_util_pct: Option<f64>,
    pub uma_used_gib: Option<f64>,
    pub uma_total_gib: Option<f64>,
    pub uma_used_pct: Option<f64>,
    pub gpu_in_use_gib: Option<f64>,
    pub swap_used_mib: Option<f64>,
    pub swap_total_mib: Option<f64>,
    pub thermal_state: String,
    pub throttled: bool,
    pub host_count: usize,
}

impl HostTelemetry {
    /// Aggregates live Apple Silicon GPU/UMA/swap/thermal metrics from a `ClusterTopology`.
    pub fn from_topology(topo: &ClusterTopology) -> Option<Self> {
        let mut gpus: Vec<_> = topo
            .hosts
            .iter()
            .flat_map(|h| h.gpus.iter().map(move |g| (h.host.as_str(), g)))
            .collect();
        if gpus.is_empty() {
            return None;
        }
        let active_only: Vec<_> = gpus.iter().copied().filter(|(_, g)| g.used_by_forge).collect();
        if !active_only.is_empty() {
            gpus = active_only;
        }

        let (primary_host, primary) = gpus[0];
        let host_label = if topo.hosts.len() > 1 {
            format!("{} (+{} nodes)", primary_host, topo.hosts.len() - 1)
        } else {
            primary_host.to_string()
        };

        let mut total_mem_bytes = 0u64;
        let mut total_free_bytes = 0u64;
        let mut total_gpu_in_use = 0u64;
        let mut saw_gpu_in_use = false;
        let mut total_cores = 0u32;
        let mut saw_cores = false;
        let mut util_sum = 0.0f64;
        let mut util_cnt = 0usize;
        let mut rend_sum = 0.0f64;
        let mut rend_cnt = 0usize;
        let mut tiler_sum = 0.0f64;
        let mut tiler_cnt = 0usize;
        let mut swap_used_bytes = 0u64;
        let mut saw_swap_used = false;
        let mut swap_total_bytes = 0u64;
        let mut saw_swap_total = false;
        let mut throttle_reasons: Vec<String> = Vec::new();

        for (_, g) in &gpus {
            total_mem_bytes = total_mem_bytes.saturating_add(g.memory_total_bytes);
            total_free_bytes = total_free_bytes.saturating_add(g.memory_free_bytes);
            if let Some(b) = g.gpu_in_use_bytes {
                total_gpu_in_use = total_gpu_in_use.saturating_add(b);
                saw_gpu_in_use = true;
            }
            if let Some(c) = g.gpu_core_count {
                total_cores = total_cores.saturating_add(c);
                saw_cores = true;
            }
            if let Some(u) = g.utilization_pct {
                util_sum += f64::from(u);
                util_cnt += 1;
            }
            if let Some(u) = g.renderer_utilization_pct {
                rend_sum += f64::from(u);
                rend_cnt += 1;
            }
            if let Some(u) = g.tiler_utilization_pct {
                tiler_sum += f64::from(u);
                tiler_cnt += 1;
            }
            if let Some(s) = g.swap_used_bytes {
                swap_used_bytes = swap_used_bytes.saturating_add(s);
                saw_swap_used = true;
            }
            if let Some(s) = g.swap_total_bytes {
                swap_total_bytes = swap_total_bytes.saturating_add(s);
                saw_swap_total = true;
            }
            for reason in &g.throttle_reasons {
                if !throttle_reasons.contains(reason) {
                    throttle_reasons.push(reason.clone());
                }
            }
        }

        let (uma_used_gib, uma_total_gib, uma_used_pct) = if total_mem_bytes > 0 {
            let used_bytes = total_mem_bytes.saturating_sub(total_free_bytes);
            let used_g = used_bytes as f64 / BYTES_PER_GIB;
            let tot_g = total_mem_bytes as f64 / BYTES_PER_GIB;
            let pct = (used_bytes as f64 / total_mem_bytes as f64 * 100.0).clamp(0.0, 100.0);
            (Some(used_g), Some(tot_g), Some(pct))
        } else {
            (None, None, None)
        };

        let throttled = !throttle_reasons.is_empty();
        let thermal_state = if throttled {
            throttle_reasons.join(", ")
        } else {
            "NOMINAL".to_string()
        };

        Some(Self {
            host: host_label,
            chip_name: primary.name.clone(),
            hardware_model: primary.hardware_model.clone(),
            gpu_core_count: saw_cores.then_some(total_cores),
            gpu_util_pct: (util_cnt > 0).then(|| util_sum / util_cnt as f64),
            renderer_util_pct: (rend_cnt > 0).then(|| rend_sum / rend_cnt as f64),
            tiler_util_pct: (tiler_cnt > 0).then(|| tiler_sum / tiler_cnt as f64),
            uma_used_gib,
            uma_total_gib,
            uma_used_pct,
            gpu_in_use_gib: saw_gpu_in_use.then(|| total_gpu_in_use as f64 / BYTES_PER_GIB),
            swap_used_mib: saw_swap_used.then(|| swap_used_bytes as f64 / BYTES_PER_MIB),
            swap_total_mib: saw_swap_total.then(|| swap_total_bytes as f64 / BYTES_PER_MIB),
            thermal_state,
            throttled,
            host_count: topo.hosts.len(),
        })
    }
}

/// One time-series sample in [`LiveTelemetryRing`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LiveSample {
    /// Unix epoch timestamp in milliseconds.
    pub ts_ms: i64,
    /// Seconds elapsed since the first sample pushed into this ring.
    pub elapsed_s: f64,
    /// Interval in seconds since the prior metrics snapshot (`0.0` on first sample or reset).
    pub dt_s: f64,
    /// True when `/metrics` scrape succeeded on this tick.
    pub connected: bool,
    /// True when any monotonic `forge` counter decreased (server restart detected).
    pub counter_reset: bool,

    // Instantaneous throughput & speculative rates
    pub inst_prefill_tok_s: f64,
    pub inst_decode_tok_s: f64,
    pub inst_reused_tok_s: f64,
    pub prefix_cache_hit_pct: Option<f64>,
    pub inst_spec_steps_s: f64,
    pub inst_gpu_steps_s: f64,
    /// Instantaneous speculative acceptance length `alpha` (`Δaccepted / Δsteps`, since `forge`
    /// counts total emitted tokens per speculative step including the bonus token).
    pub inst_spec_alpha: Option<f64>,
    /// Draft-token acceptance percentage `((Δaccepted - Δsteps) / Δdrafted) * 100`.
    pub spec_accept_pct: Option<f64>,
    /// Instantaneous mean TTFT (ms) over requests completed during this interval.
    pub inst_ttft_ms: Option<f64>,
    /// Instantaneous mean ITL (ms) over tokens emitted during this interval.
    pub inst_itl_ms: Option<f64>,

    // Point-in-time `forge` serving gauges & cumulative totals
    pub kv_used_pct: Option<f64>,
    pub kv_pages_used: u64,
    pub kv_pages_total: u64,
    pub kv_used_bytes: u64,
    pub kv_page_tokens: u64,
    pub active_requests: u64,
    pub waiting_requests: u64,
    pub max_inflight: u64,
    pub constrained_max_inflight: u64,
    pub pipelined_frames_total: u64,
    pub inst_pipelined_frames_s: f64,
    pub executor_poisoned: bool,
    pub total_prefill_tokens: u64,
    pub total_decode_tokens: u64,
    pub total_reused_tokens: u64,
    pub total_completed_requests: u64,
    pub total_failed_requests: u64,

    // Apple Silicon / host hardware telemetry
    pub gpu_util_pct: Option<f64>,
    pub uma_used_gib: Option<f64>,
    pub uma_total_gib: Option<f64>,
    pub uma_used_pct: Option<f64>,
    pub swap_used_mib: Option<f64>,
    pub thermal_state: String,
    pub throttled: bool,
}

/// Rolling and peak summary statistics computed across [`LiveTelemetryRing`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LiveSummary {
    pub sample_count: usize,
    pub capacity: usize,
    pub counter_resets: u64,
    pub peak_decode_tok_s: f64,
    pub peak_prefill_tok_s: f64,
    /// Mean decode tok/s across active decode samples (`> 0.1 tok/s`) in the rolling ring.
    pub avg_decode_tok_s: f64,
    /// Mean prefill tok/s across active prefill samples (`> 0.1 tok/s`) in the rolling ring.
    pub avg_prefill_tok_s: f64,
    /// Recent rolling decode tok/s averaged over the last ~10 seconds (including idle ticks).
    pub rolling_decode_tok_s: f64,
    /// Recent rolling prefill tok/s averaged over the last ~10 seconds (including idle ticks).
    pub rolling_prefill_tok_s: f64,
    pub last_spec_alpha: Option<f64>,
    pub rolling_spec_alpha: Option<f64>,
    pub peak_spec_alpha: Option<f64>,
    pub peak_active_requests: u64,
    pub peak_kv_used_pct: Option<f64>,
    pub peak_gpu_util_pct: Option<f64>,
}

/// Bounded rolling ring buffer computing safe instantaneous rates from consecutive `forge`
/// `/metrics` snapshots and Apple Silicon host telemetry.
#[derive(Clone, Debug)]
pub struct LiveTelemetryRing {
    capacity: usize,
    samples: VecDeque<LiveSample>,
    start_ts_ms: Option<i64>,
    last_ts_ms: Option<i64>,
    prev_metrics: Option<(i64, ForgeMetrics)>,
    counter_resets: u64,
    peak_decode_tok_s: f64,
    peak_prefill_tok_s: f64,
    peak_spec_alpha: Option<f64>,
    last_spec_alpha: Option<f64>,
    peak_active_requests: u64,
    peak_kv_used_pct: Option<f64>,
    peak_gpu_util_pct: Option<f64>,
}

impl Default for LiveTelemetryRing {
    fn default() -> Self {
        Self::new(DEFAULT_LIVE_CAPACITY)
    }
}

impl LiveTelemetryRing {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(8);
        Self {
            capacity: cap,
            samples: VecDeque::with_capacity(cap),
            start_ts_ms: None,
            last_ts_ms: None,
            prev_metrics: None,
            counter_resets: 0,
            peak_decode_tok_s: 0.0,
            peak_prefill_tok_s: 0.0,
            peak_spec_alpha: None,
            last_spec_alpha: None,
            peak_active_requests: 0,
            peak_kv_used_pct: None,
            peak_gpu_util_pct: None,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn latest(&self) -> Option<&LiveSample> {
        self.samples.back()
    }

    pub fn samples(&self) -> &VecDeque<LiveSample> {
        &self.samples
    }

    /// Records a sample using the current UTC wall-clock timestamp (monotonically clamped).
    pub fn push_now(
        &mut self,
        metrics: Option<&ForgeMetrics>,
        host: Option<&HostTelemetry>,
    ) -> LiveSample {
        let now_ms = Utc::now().timestamp_millis();
        let ts_ms = match self.last_ts_ms {
            Some(prev) if now_ms <= prev => prev + 1,
            _ => now_ms,
        };
        self.push_at(ts_ms, metrics, host)
    }

    /// Deterministically records a sample at timestamp `ts_ms` (milliseconds).
    /// Safe against non-increasing timestamps, missing metrics, and server counter resets.
    pub fn push_at(
        &mut self,
        ts_ms: i64,
        metrics: Option<&ForgeMetrics>,
        host: Option<&HostTelemetry>,
    ) -> LiveSample {
        let start = *self.start_ts_ms.get_or_insert(ts_ms);
        self.last_ts_ms = Some(ts_ms);
        let elapsed_s = ((ts_ms - start).max(0) as f64) / 1000.0;

        let mut sample = LiveSample {
            ts_ms,
            elapsed_s,
            connected: metrics.is_some(),
            thermal_state: host
                .map(|h| h.thermal_state.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "UNKNOWN".to_string()),
            throttled: host.is_some_and(|h| h.throttled),
            gpu_util_pct: host.and_then(|h| h.gpu_util_pct),
            uma_used_gib: host.and_then(|h| h.uma_used_gib),
            uma_total_gib: host.and_then(|h| h.uma_total_gib),
            uma_used_pct: host.and_then(|h| h.uma_used_pct),
            swap_used_mib: host.and_then(|h| h.swap_used_mib),
            ..Default::default()
        };

        if let Some(g) = sample.gpu_util_pct {
            self.peak_gpu_util_pct = Some(self.peak_gpu_util_pct.map_or(g, |p| p.max(g)));
        }

        if let Some(curr) = metrics {
            sample.kv_pages_used = curr.kv_pages_used;
            sample.kv_pages_total = curr.total_pages;
            sample.kv_used_bytes = curr.kv_used_bytes;
            sample.kv_page_tokens = curr.page_tokens;
            sample.kv_used_pct = if curr.total_pages > 0 {
                Some(((curr.kv_pages_used as f64 / curr.total_pages as f64) * 100.0).clamp(0.0, 100.0))
            } else {
                None
            };
            sample.active_requests = curr.active;
            sample.waiting_requests = curr.pending;
            sample.max_inflight = curr.max_inflight.max(curr.constrained_max_inflight);
            sample.constrained_max_inflight = curr.constrained_max_inflight;
            sample.pipelined_frames_total = curr.pipelined_frames_total;
            sample.executor_poisoned = curr.executor_poisoned;
            sample.total_prefill_tokens = curr.prefill_tokens;
            sample.total_decode_tokens = curr.generated_tokens;
            sample.total_reused_tokens = curr.reused_tokens;
            sample.total_completed_requests = curr.completed;
            sample.total_failed_requests = curr.failed;

            self.peak_active_requests = self.peak_active_requests.max(curr.active);
            if let Some(kv) = sample.kv_used_pct {
                self.peak_kv_used_pct = Some(self.peak_kv_used_pct.map_or(kv, |p| p.max(kv)));
            }

            if let Some((prev_ts, ref prev)) = self.prev_metrics {
                let dt_ms = ts_ms - prev_ts;
                let reset = detect_counter_reset(prev, curr);
                if reset {
                    sample.counter_reset = true;
                    self.counter_resets = self.counter_resets.saturating_add(1);
                } else if dt_ms > 0 {
                    let dt_s = (dt_ms as f64) / 1000.0;
                    sample.dt_s = dt_s;

                    let d_prefill = curr.prefill_tokens.saturating_sub(prev.prefill_tokens);
                    let d_decode = curr.generated_tokens.saturating_sub(prev.generated_tokens);
                    let d_reused = curr.reused_tokens.saturating_sub(prev.reused_tokens);
                    let d_spec_steps = curr.speculative_steps.saturating_sub(prev.speculative_steps);
                    let d_spec_accepted = curr
                        .speculative_accepted_tokens
                        .saturating_sub(prev.speculative_accepted_tokens);
                    let d_spec_drafted = curr
                        .speculative_drafted_tokens
                        .saturating_sub(prev.speculative_drafted_tokens);
                    let d_gpu_steps = curr
                        .effective_steps_counter()
                        .saturating_sub(prev.effective_steps_counter());
                    let d_pipelined = curr
                        .pipelined_frames_total
                        .saturating_sub(prev.pipelined_frames_total);

                    sample.inst_prefill_tok_s = safe_rate(d_prefill as f64, dt_s);
                    sample.inst_decode_tok_s = safe_rate(d_decode as f64, dt_s);
                    sample.inst_reused_tok_s = safe_rate(d_reused as f64, dt_s);
                    sample.inst_spec_steps_s = safe_rate(d_spec_steps as f64, dt_s);
                    sample.inst_gpu_steps_s = safe_rate(d_gpu_steps as f64, dt_s);
                    sample.inst_pipelined_frames_s = safe_rate(d_pipelined as f64, dt_s);

                    let prompt_work = d_prefill.saturating_add(d_reused);
                    if prompt_work > 0 {
                        sample.prefix_cache_hit_pct = Some(
                            ((d_reused as f64 / prompt_work as f64) * 100.0).clamp(0.0, 100.0),
                        );
                    }

                    // In `forge` (`forge/src/scheduler/mod.rs`), `speculative_accepted_tokens_total`
                    // accumulates `emitted.len() + hit_eos` per speculative step (already including
                    // the guaranteed bonus token), so `alpha = Δaccepted / Δsteps` (>= 1.0).
                    if d_spec_steps > 0 {
                        let alpha = if d_spec_accepted > 0 {
                            (d_spec_accepted as f64 / d_spec_steps as f64).max(1.0)
                        } else {
                            1.0
                        };
                        if alpha.is_finite() {
                            sample.inst_spec_alpha = Some(alpha);
                            self.last_spec_alpha = Some(alpha);
                            self.peak_spec_alpha =
                                Some(self.peak_spec_alpha.map_or(alpha, |p| p.max(alpha)));
                        }
                        if d_spec_drafted > 0 {
                            let accepted_drafts = d_spec_accepted.saturating_sub(d_spec_steps);
                            sample.spec_accept_pct = Some(
                                ((accepted_drafts as f64 / d_spec_drafted as f64) * 100.0)
                                    .clamp(0.0, 100.0),
                            );
                        }
                    }

                    let d_ttft_cnt = curr.ttft_seconds_count.saturating_sub(prev.ttft_seconds_count);
                    let d_ttft_sum = curr.ttft_seconds_sum - prev.ttft_seconds_sum;
                    if d_ttft_cnt > 0 && d_ttft_sum.is_finite() && d_ttft_sum >= 0.0 {
                        sample.inst_ttft_ms = Some((d_ttft_sum / d_ttft_cnt as f64) * 1000.0);
                    }

                    let d_itl_cnt = curr.itl_seconds_count.saturating_sub(prev.itl_seconds_count);
                    let d_itl_sum = curr.itl_seconds_sum - prev.itl_seconds_sum;
                    if d_itl_cnt > 0 && d_itl_sum.is_finite() && d_itl_sum >= 0.0 {
                        sample.inst_itl_ms = Some((d_itl_sum / d_itl_cnt as f64) * 1000.0);
                    }

                    if sample.inst_decode_tok_s > self.peak_decode_tok_s {
                        self.peak_decode_tok_s = sample.inst_decode_tok_s;
                    }
                    if sample.inst_prefill_tok_s > self.peak_prefill_tok_s {
                        self.peak_prefill_tok_s = sample.inst_prefill_tok_s;
                    }
                }
            }

            self.prev_metrics = Some((ts_ms, curr.clone()));
        }

        if self.samples.len() >= self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(sample.clone());
        sample
    }

    /// Computes peak & recent rolling averages across the current ring buffer.
    pub fn summary(&self) -> LiveSummary {
        let mut active_dec_sum = 0.0;
        let mut active_dec_cnt = 0usize;
        let mut active_pre_sum = 0.0;
        let mut active_pre_cnt = 0usize;
        let mut alpha_sum = 0.0;
        let mut alpha_cnt = 0usize;

        let latest_ts = self.samples.back().map(|s| s.ts_ms).unwrap_or(0);
        let cutoff_10s = latest_ts.saturating_sub(10_000);
        let mut roll_dec_sum = 0.0;
        let mut roll_pre_sum = 0.0;
        let mut roll_cnt = 0usize;

        for s in &self.samples {
            if s.inst_decode_tok_s > 0.1 {
                active_dec_sum += s.inst_decode_tok_s;
                active_dec_cnt += 1;
            }
            if s.inst_prefill_tok_s > 0.1 {
                active_pre_sum += s.inst_prefill_tok_s;
                active_pre_cnt += 1;
            }
            if let Some(a) = s.inst_spec_alpha {
                alpha_sum += a;
                alpha_cnt += 1;
            }
            if s.ts_ms >= cutoff_10s && s.dt_s > 0.0 {
                roll_dec_sum += s.inst_decode_tok_s;
                roll_pre_sum += s.inst_prefill_tok_s;
                roll_cnt += 1;
            }
        }

        LiveSummary {
            sample_count: self.samples.len(),
            capacity: self.capacity,
            counter_resets: self.counter_resets,
            peak_decode_tok_s: self.peak_decode_tok_s,
            peak_prefill_tok_s: self.peak_prefill_tok_s,
            avg_decode_tok_s: if active_dec_cnt > 0 {
                active_dec_sum / active_dec_cnt as f64
            } else {
                0.0
            },
            avg_prefill_tok_s: if active_pre_cnt > 0 {
                active_pre_sum / active_pre_cnt as f64
            } else {
                0.0
            },
            rolling_decode_tok_s: if roll_cnt > 0 {
                roll_dec_sum / roll_cnt as f64
            } else {
                0.0
            },
            rolling_prefill_tok_s: if roll_cnt > 0 {
                roll_pre_sum / roll_cnt as f64
            } else {
                0.0
            },
            last_spec_alpha: self.last_spec_alpha,
            rolling_spec_alpha: (alpha_cnt > 0).then(|| alpha_sum / alpha_cnt as f64),
            peak_spec_alpha: self.peak_spec_alpha,
            peak_active_requests: self.peak_active_requests,
            peak_kv_used_pct: self.peak_kv_used_pct,
            peak_gpu_util_pct: self.peak_gpu_util_pct,
        }
    }

    pub fn decode_sparkline(&self, max_points: usize) -> Vec<u64> {
        self.tail_map(max_points, |s| s.inst_decode_tok_s.max(0.0).round() as u64)
    }

    pub fn prefill_sparkline(&self, max_points: usize) -> Vec<u64> {
        self.tail_map(max_points, |s| s.inst_prefill_tok_s.max(0.0).round() as u64)
    }

    /// Speculative `alpha` scaled by 100 (e.g. `2.84 -> 284`) for fine-grained TUI sparklines.
    pub fn alpha_sparkline_x100(&self, max_points: usize) -> Vec<u64> {
        self.tail_map(max_points, |s| {
            (s.inst_spec_alpha.unwrap_or(0.0).max(0.0) * 100.0).round() as u64
        })
    }

    pub fn active_sparkline(&self, max_points: usize) -> Vec<u64> {
        self.tail_map(max_points, |s| s.active_requests)
    }

    pub fn gpu_util_sparkline(&self, max_points: usize) -> Vec<u64> {
        self.tail_map(max_points, |s| {
            s.gpu_util_pct
                .or(s.kv_used_pct)
                .unwrap_or(0.0)
                .clamp(0.0, 100.0)
                .round() as u64
        })
    }

    pub fn kv_pct_sparkline(&self, max_points: usize) -> Vec<u64> {
        self.tail_map(max_points, |s| {
            s.kv_used_pct.unwrap_or(0.0).clamp(0.0, 100.0).round() as u64
        })
    }

    fn tail_map<F>(&self, max_points: usize, f: F) -> Vec<u64>
    where
        F: Fn(&LiveSample) -> u64,
    {
        if max_points == 0 {
            return Vec::new();
        }
        let skip = self.samples.len().saturating_sub(max_points);
        self.samples.iter().skip(skip).map(f).collect()
    }
}

fn detect_counter_reset(prev: &ForgeMetrics, curr: &ForgeMetrics) -> bool {
    curr.prefill_tokens < prev.prefill_tokens
        || curr.generated_tokens < prev.generated_tokens
        || curr.reused_tokens < prev.reused_tokens
        || curr.speculative_steps < prev.speculative_steps
        || curr.speculative_accepted_tokens < prev.speculative_accepted_tokens
        || curr.speculative_drafted_tokens < prev.speculative_drafted_tokens
        || curr.pipelined_frames_total < prev.pipelined_frames_total
        || curr.scheduler_executions_total < prev.scheduler_executions_total
        || curr.ttft_seconds_count < prev.ttft_seconds_count
        || curr.itl_seconds_count < prev.itl_seconds_count
}

fn safe_rate(delta: f64, dt_s: f64) -> f64 {
    if !delta.is_finite() || !dt_s.is_finite() || delta <= 0.0 || dt_s <= 1e-6 {
        0.0
    } else {
        let r = delta / dt_s;
        if r.is_finite() && r >= 0.0 { r } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{GpuTelemetry, HostTopology};

    fn sample_host(gpu_util: f64, uma_used: f64, swap_mib: f64, throttled: bool) -> HostTelemetry {
        HostTelemetry {
            host: "m5-pro".into(),
            chip_name: "Apple M5 Pro".into(),
            hardware_model: "Mac17,9".into(),
            gpu_core_count: Some(20),
            gpu_util_pct: Some(gpu_util),
            renderer_util_pct: Some(gpu_util * 0.9),
            tiler_util_pct: Some(12.0),
            uma_used_gib: Some(uma_used),
            uma_total_gib: Some(64.0),
            uma_used_pct: Some((uma_used / 64.0) * 100.0),
            gpu_in_use_gib: Some(28.0),
            swap_used_mib: Some(swap_mib),
            swap_total_mib: Some(1024.0),
            thermal_state: if throttled {
                "THERMAL(CPU_Speed_Limit=80%)".into()
            } else {
                "NOMINAL".into()
            },
            throttled,
            host_count: 1,
        }
    }

    #[test]
    fn computes_instantaneous_rates_alpha_prefix_hit_and_peaks() {
        let mut ring = LiveTelemetryRing::new(16);
        let h1 = sample_host(70.0, 40.0, 0.0, false);

        let m0 = ForgeMetrics {
            prefill_tokens: 1000,
            generated_tokens: 500,
            reused_tokens: 2000,
            speculative_steps: 100,
            speculative_drafted_tokens: 300,
            speculative_accepted_tokens: 260,
            kv_pages_used: 16,
            total_pages: 128,
            active: 2,
            pending: 1,
            max_inflight: 2,
            pipelined_frames_total: 100,
            ttft_seconds_sum: 1.0,
            ttft_seconds_count: 10,
            itl_seconds_sum: 0.5,
            itl_seconds_count: 100,
            ..Default::default()
        };

        let s0 = ring.push_at(10_000, Some(&m0), Some(&h1));
        assert!(s0.connected);
        assert!(!s0.counter_reset);
        assert_eq!(s0.inst_decode_tok_s, 0.0);
        assert_eq!(s0.inst_prefill_tok_s, 0.0);
        assert!((s0.kv_used_pct.unwrap() - 12.5).abs() < 1e-6);

        // 500ms later: +2000 prefill, +6000 reused (75% hit), +100 decode, +40 spec steps,
        // +120 drafted, +112 accepted (alpha = 2.80, draft accept = 72/120 = 60.0%)
        let m1 = ForgeMetrics {
            prefill_tokens: 3000,
            generated_tokens: 600,
            reused_tokens: 8000,
            speculative_steps: 140,
            speculative_drafted_tokens: 420,
            speculative_accepted_tokens: 372,
            kv_pages_used: 32,
            total_pages: 128,
            active: 4,
            pending: 0,
            max_inflight: 2,
            pipelined_frames_total: 130,
            ttft_seconds_sum: 1.4,
            ttft_seconds_count: 12,
            itl_seconds_sum: 0.9,
            itl_seconds_count: 200,
            ..Default::default()
        };
        let h2 = sample_host(88.0, 44.0, 12.5, false);
        let s1 = ring.push_at(10_500, Some(&m1), Some(&h2));

        assert!((s1.dt_s - 0.5).abs() < 1e-9);
        assert!((s1.inst_prefill_tok_s - 4000.0).abs() < 1e-6);
        assert!((s1.inst_decode_tok_s - 200.0).abs() < 1e-6);
        assert!((s1.inst_reused_tok_s - 12000.0).abs() < 1e-6);
        assert!((s1.prefix_cache_hit_pct.unwrap() - 75.0).abs() < 1e-6);
        assert!((s1.inst_spec_steps_s - 80.0).abs() < 1e-6);
        assert!((s1.inst_spec_alpha.unwrap() - 2.8).abs() < 1e-6);
        assert!((s1.spec_accept_pct.unwrap() - 60.0).abs() < 1e-6);
        assert!((s1.inst_pipelined_frames_s - 60.0).abs() < 1e-6);
        assert!((s1.kv_used_pct.unwrap() - 25.0).abs() < 1e-6);
        assert!((s1.inst_ttft_ms.unwrap() - 200.0).abs() < 1e-6);
        assert!((s1.inst_itl_ms.unwrap() - 4.0).abs() < 1e-6);
        assert_eq!(s1.active_requests, 4);
        assert_eq!(s1.swap_used_mib, Some(12.5));

        let sum = ring.summary();
        assert_eq!(sum.sample_count, 2);
        assert_eq!(sum.counter_resets, 0);
        assert!((sum.peak_decode_tok_s - 200.0).abs() < 1e-6);
        assert!((sum.peak_prefill_tok_s - 4000.0).abs() < 1e-6);
        assert!((sum.last_spec_alpha.unwrap() - 2.8).abs() < 1e-6);
        assert_eq!(sum.peak_active_requests, 4);
        assert!((sum.peak_gpu_util_pct.unwrap() - 88.0).abs() < 1e-6);
    }

    #[test]
    fn handles_server_restart_counter_reset_without_underflow_or_nan() {
        let mut ring = LiveTelemetryRing::new(16);
        let m0 = ForgeMetrics {
            prefill_tokens: 50_000,
            generated_tokens: 20_000,
            reused_tokens: 10_000,
            speculative_steps: 5_000,
            speculative_accepted_tokens: 12_500,
            kv_pages_used: 40,
            total_pages: 100,
            active: 2,
            ..Default::default()
        };
        ring.push_at(1_000, Some(&m0), None);

        // Forge restarted — all counters dropped to near zero
        let m_restarted = ForgeMetrics {
            prefill_tokens: 256,
            generated_tokens: 64,
            reused_tokens: 0,
            speculative_steps: 20,
            speculative_accepted_tokens: 50,
            kv_pages_used: 2,
            total_pages: 100,
            active: 1,
            ..Default::default()
        };
        let s_reset = ring.push_at(2_000, Some(&m_restarted), None);
        assert!(s_reset.counter_reset);
        assert_eq!(s_reset.inst_prefill_tok_s, 0.0);
        assert_eq!(s_reset.inst_decode_tok_s, 0.0);
        assert_eq!(s_reset.inst_reused_tok_s, 0.0);
        assert!(s_reset.inst_spec_alpha.is_none());
        assert!(s_reset.inst_decode_tok_s.is_finite());
        assert_eq!(s_reset.active_requests, 1);

        // Next tick after reset resumes clean delta calculations
        let m_next = ForgeMetrics {
            prefill_tokens: 1256,
            generated_tokens: 264,
            reused_tokens: 0,
            speculative_steps: 120,
            speculative_accepted_tokens: 300,
            kv_pages_used: 4,
            total_pages: 100,
            active: 1,
            ..Default::default()
        };
        let s_next = ring.push_at(3_000, Some(&m_next), None);
        assert!(!s_next.counter_reset);
        assert!((s_next.inst_prefill_tok_s - 1000.0).abs() < 1e-6);
        assert!((s_next.inst_decode_tok_s - 200.0).abs() < 1e-6);
        assert!((s_next.inst_spec_alpha.unwrap() - 2.5).abs() < 1e-6);
        assert_eq!(ring.summary().counter_resets, 1);
    }

    #[test]
    fn ring_evicts_oldest_samples_and_handles_zero_dt() {
        let mut ring = LiveTelemetryRing::new(8);
        let mut m = ForgeMetrics::default();
        for i in 0..20 {
            m.generated_tokens = i * 50;
            ring.push_at((i as i64) * 1000, Some(&m), None);
        }
        assert_eq!(ring.len(), 8);
        assert_eq!(ring.decode_sparkline(5).len(), 5);

        // Duplicate timestamp must not produce NaN or Inf
        m.generated_tokens += 100;
        let dup = ring.push_at(19_000, Some(&m), None);
        assert_eq!(dup.inst_decode_tok_s, 0.0);
        assert!(dup.inst_decode_tok_s.is_finite());
    }

    #[test]
    fn extracts_host_telemetry_from_cluster_topology() {
        let topo = ClusterTopology {
            mode: "apple-silicon".into(),
            hosts: vec![HostTopology {
                host: "studio".into(),
                address: Some("127.0.0.1".into()),
                source: "apple-silicon".into(),
                reachable: true,
                error: None,
                gpus: vec![GpuTelemetry {
                    host: "studio".into(),
                    name: "Apple M5 Ultra".into(),
                    hardware_model: "Mac16,10".into(),
                    gpu_core_count: Some(80),
                    memory_total_bytes: 256 * 1024 * 1024 * 1024,
                    memory_free_bytes: 64 * 1024 * 1024 * 1024,
                    swap_used_bytes: Some(256 * 1024 * 1024),
                    swap_total_bytes: Some(2048 * 1024 * 1024),
                    utilization_pct: Some(74),
                    used_by_forge: true,
                    ..Default::default()
                }],
            }],
            ..Default::default()
        };
        let host = HostTelemetry::from_topology(&topo).expect("host telemetry");
        assert_eq!(host.chip_name, "Apple M5 Ultra");
        assert_eq!(host.gpu_core_count, Some(80));
        assert_eq!(host.gpu_util_pct, Some(74.0));
        assert!((host.uma_used_gib.unwrap() - 192.0).abs() < 1e-6);
        assert!((host.uma_total_gib.unwrap() - 256.0).abs() < 1e-6);
        assert!((host.uma_used_pct.unwrap() - 75.0).abs() < 1e-6);
        assert!((host.swap_used_mib.unwrap() - 256.0).abs() < 1e-6);
        assert_eq!(host.thermal_state, "NOMINAL");
        assert!(!host.throttled);
    }
}
