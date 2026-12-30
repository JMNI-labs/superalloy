//! Serde-serializable Apple Silicon + serving telemetry sample model.

use serde::{Deserialize, Serialize};

/// CPU counters and utilization for one polled sample.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuSample {
    /// Aggregate CPU utilization percentage (0..=100).
    pub aggregate_pct: f64,
    /// One, five, and fifteen minute load averages.
    pub load_avg: (f64, f64, f64),
    /// Performance-core count (for example `hw.perflevel0.physicalcpu`).
    pub perf_cores: u32,
    /// Efficiency-core count (for example `hw.perflevel1.physicalcpu`).
    pub eff_cores: u32,
    /// Logical CPU count (`hw.ncpu`).
    pub logical_cpus: u32,
    /// Per-core utilization percentages when the probe exposes them.
    pub per_core_pct: Vec<f64>,
    /// Cumulative user ticks when the probe exposes them.
    pub user_ticks: u64,
    /// Cumulative system ticks when the probe exposes them.
    pub sys_ticks: u64,
    /// Cumulative idle ticks when the probe exposes them.
    pub idle_ticks: u64,
    /// Cumulative nice ticks when the probe exposes them.
    pub nice_ticks: u64,
}

impl CpuSample {
    /// Total cumulative CPU ticks across all states.
    pub fn total_ticks(&self) -> u64 {
        self.user_ticks
            .saturating_add(self.sys_ticks)
            .saturating_add(self.idle_ticks)
            .saturating_add(self.nice_ticks)
    }
}

/// Unified memory accounting for an Apple Silicon host.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UmaMemory {
    /// Total physical unified memory bytes (`hw.memsize`).
    pub total_bytes: u64,
    /// Estimated used bytes (total minus free/reclaimable pages).
    pub used_bytes: u64,
    /// Active pages in bytes.
    pub active_bytes: u64,
    /// Wired (unpageable) pages in bytes.
    pub wired_bytes: u64,
    /// Compressor-occupied pages in bytes.
    pub compressed_bytes: u64,
    /// Cached/reclaimable file-backed pages in bytes.
    pub cached_bytes: u64,
    /// Swap currently in use, in bytes.
    pub swap_used_bytes: u64,
    /// Total configured swap, in bytes.
    pub swap_total_bytes: u64,
}

impl UmaMemory {
    /// Fraction of unified memory currently used, in `0.0..=1.0`.
    pub fn used_fraction(&self) -> f64 {
        if self.total_bytes == 0 {
            0.0
        } else {
            (self.used_bytes as f64 / self.total_bytes as f64).clamp(0.0, 1.0)
        }
    }
}

/// Per-GPU telemetry for one Apple Silicon GPU.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuSample {
    pub index: u32,
    pub name: String,
    pub core_count: u32,
    /// Device utilization percentage (0..=100).
    pub util_pct: f64,
    /// Renderer utilization percentage (0..=100).
    pub renderer_pct: f64,
    /// Tiler utilization percentage (0..=100).
    pub tiler_pct: f64,
    /// Memory currently in use by the GPU, in bytes.
    pub in_use_bytes: u64,
    /// Memory allocated by the GPU driver, in bytes.
    pub alloc_bytes: u64,
    /// Total unified memory visible to the GPU, in bytes.
    pub total_uma_bytes: u64,
    /// Thermal state label, `nominal` or `throttled`.
    pub thermal_state: String,
    /// Whether `pmset -g therm` reports a speed limit below 100%.
    pub throttled: bool,
    /// CPU speed limit percentage reported by `pmset -g therm`.
    pub cpu_speed_limit_pct: Option<u32>,
}

/// Network interface cumulative byte counters.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NetIface {
    pub name: String,
    pub rx_bytes: u64,
    pub tx_bytes: u64,
}

/// Aggregate disk cumulative byte counters.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiskCounters {
    pub read_bytes: u64,
    pub write_bytes: u64,
}

/// One process from the host process table.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuProcess {
    pub pid: u32,
    pub name: String,
    pub rss_bytes: u64,
    pub cpu_pct: f64,
}

/// Serving-stack metrics scraped from a Prometheus endpoint.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServeSample {
    /// `"superalloy"` or `"vllm"`.
    pub stack: String,
    /// Served model alias from `/v1/models` or a metric label.
    pub model: Option<String>,
    pub active_requests: u64,
    pub queued_requests: u64,
    pub completed_requests_total: u64,
    pub failed_requests_total: u64,
    pub preemptions_total: u64,
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub kv_pages_used: u64,
    pub kv_pages_total: u64,
    pub kv_used_bytes: u64,
    /// KV occupancy percentage (0..=100), from pages or a vLLM gauge.
    pub kv_occupancy_pct: Option<f64>,
    pub prefix_hits_total: u64,
    pub prefix_misses_total: u64,
    pub prefix_reused_tokens_total: u64,
    pub temper_restores_total: u64,
    pub temper_spills_total: u64,
    pub speculative_steps_total: u64,
    pub speculative_drafted_total: u64,
    pub speculative_accepted_total: u64,
    pub pipelined_frames_total: u64,
    pub residency_allocated_bytes: u64,
    pub poisoned: bool,
    /// TTFT histogram buckets: `(upper bound seconds, cumulative count)`.
    pub ttft_buckets: Vec<(f64, u64)>,
    /// TPOT/ITL histogram buckets: `(upper bound seconds, cumulative count)`.
    pub tpot_buckets: Vec<(f64, u64)>,
    /// Multi-rank Lattice collective telemetry scraped from `superalloy_lattice_*` metrics.
    pub lattice_world_size: u32,
    pub lattice_rank: u32,
    pub lattice_rails_active: u32,
    pub lattice_qps_active: u32,
    pub lattice_pinned_metal_regions: u64,
    pub lattice_collectives_total: u64,
    pub lattice_collective_bytes_total: u64,
    pub lattice_collective_seconds_total: f64,
    pub lattice_collective_max_seconds: f64,
}

impl ServeSample {
    /// Prefix cache hit ratio in `0.0..=1.0` when both hits and misses exist.
    pub fn prefix_hit_rate(&self) -> Option<f64> {
        let total = self.prefix_hits_total.saturating_add(self.prefix_misses_total);
        if total == 0 {
            None
        } else {
            Some(self.prefix_hits_total as f64 / total as f64)
        }
    }
}

/// One polled sample from a node: wall time, monotonic receipt time, and telemetry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Sample {
    pub timestamp_unix: u64,
    pub monotonic_ms: u64,
    pub chip_name: String,
    pub hardware_model: String,
    pub cpu: CpuSample,
    pub memory: UmaMemory,
    pub gpus: Vec<GpuSample>,
    pub net: Vec<NetIface>,
    pub disk: DiskCounters,
    pub processes: Vec<GpuProcess>,
    pub serve: Option<ServeSample>,
}
