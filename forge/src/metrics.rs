//! Cardinal-safe Prometheus metrics registry for `superalloy-forge` (`GET /metrics`),
//! including vLLM-parity request latency & token histograms (`#548`).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::executor::PoisonState;
use crate::scheduler::policy::SelectionReason;
use crate::scheduler::SchedulerMetricsSnapshot;

/// vLLM-parity latency buckets for TTFT / prefill / decode seconds (`#548`).
const LATENCY_BUCKETS_SEC: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];
/// vLLM-parity fine-grained per-token latency buckets for TPOT / ITL seconds (`#548`).
const TOKEN_LATENCY_BUCKETS_SEC: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5,
    10.0, 20.0, 40.0, 80.0,
];
/// vLLM-parity token count buckets for prompt & generation lengths (`#548`).
const TOKEN_COUNT_BUCKETS: &[f64] = &[
    1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0,
    20000.0, 50000.0, 100000.0,
];

/// Lock-free fixed-bucket Prometheus histogram (`_bucket`, `_sum`, `_count`).
#[derive(Debug)]
pub struct AtomicHistogram {
    bounds: &'static [f64],
    buckets: Vec<AtomicU64>,
    count: AtomicU64,
    sum_bits: AtomicU64,
}

impl AtomicHistogram {
    pub fn new(bounds: &'static [f64]) -> Self {
        let mut buckets = Vec::with_capacity(bounds.len());
        for _ in bounds {
            buckets.push(AtomicU64::new(0));
        }
        Self {
            bounds,
            buckets,
            count: AtomicU64::new(0),
            sum_bits: AtomicU64::new(0.0f64.to_bits()),
        }
    }

    pub fn observe(&self, value: f64) {
        if !value.is_finite() || value < 0.0 {
            return;
        }
        for (i, &bound) in self.bounds.iter().enumerate() {
            if value <= bound {
                self.buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        // Lock-free CAS addition on f64 sum.
        let mut cur = self.sum_bits.load(Ordering::Relaxed);
        loop {
            let next = (f64::from_bits(cur) + value).to_bits();
            match self.sum_bits.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    pub fn sum(&self) -> f64 {
        f64::from_bits(self.sum_bits.load(Ordering::Relaxed))
    }

    pub fn render_prometheus(&self, name: &str, help: &str, out: &mut String) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} histogram");
        for (i, &bound) in self.bounds.iter().enumerate() {
            let c = self.buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {c}");
        }
        let total = self.count.load(Ordering::Relaxed);
        let sum = self.sum();
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {total}");
        let _ = writeln!(out, "{name}_sum {sum}");
        let _ = writeln!(out, "{name}_count {total}");
    }
}

/// Atomic, lock-free Prometheus counters, gauges, and vLLM-parity request histograms
/// shared across the worker and Axum routes.
#[derive(Debug)]
pub struct ForgeMetrics {
    pub constrained_max_inflight: Arc<AtomicU64>,
    pub max_inflight_observed: Arc<AtomicU64>,
    pub pipelined_frames_total: Arc<AtomicU64>,
    pub kv_pages_total: AtomicU64,
    pub kv_pages_used: AtomicU64,
    pub kv_used_bytes: AtomicU64,
    pub prefix_hits_total: AtomicU64,
    pub prefix_misses_total: AtomicU64,
    pub prefix_cache_reused_tokens_total: AtomicU64,
    pub temper_restores_total: AtomicU64,
    pub temper_spills_total: AtomicU64,
    pub preemptions_total: AtomicU64,
    pub requests_active: AtomicU64,
    pub requests_queued: AtomicU64,
    pub requests_completed_total: AtomicU64,
    pub requests_failed_total: AtomicU64,
    pub tokens_prompt_total: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub prefill_tokens_total: AtomicU64,
    pub decode_tokens_total: AtomicU64,
    pub speculative_steps_total: AtomicU64,
    pub speculative_drafted_tokens_total: AtomicU64,
    pub speculative_accepted_tokens_total: AtomicU64,
    pub residency_allocated_bytes: AtomicU64,
    pub sched_exec_ordinary_total: AtomicU64,
    pub sched_exec_discovery_total: AtomicU64,
    pub sched_exec_timing_refresh_total: AtomicU64,
    pub sched_exec_acceptance_learning_total: AtomicU64,
    pub sched_ns_ordinary_total: AtomicU64,
    pub sched_ns_discovery_total: AtomicU64,
    pub sched_ns_timing_refresh_total: AtomicU64,
    pub sched_ns_acceptance_learning_total: AtomicU64,
    // vLLM-parity request histograms (`#548`).
    pub hist_ttft_seconds: AtomicHistogram,
    pub hist_tpot_seconds: AtomicHistogram,
    pub hist_itl_seconds: AtomicHistogram,
    pub hist_prefill_time_seconds: AtomicHistogram,
    pub hist_decode_time_seconds: AtomicHistogram,
    pub hist_prompt_tokens: AtomicHistogram,
    pub hist_output_tokens: AtomicHistogram,
    // Multi-rank Lattice collective telemetry (exported only when `world_size > 1`).
    pub lattice_world_size: AtomicU64,
    pub lattice_rank: AtomicU64,
    pub lattice_rails_active: AtomicU64,
    pub lattice_qps_active: AtomicU64,
    pub lattice_pinned_metal_regions: AtomicU64,
    pub lattice_collectives_total: AtomicU64,
    pub lattice_collective_bytes_total: AtomicU64,
    pub lattice_collective_time_us_total: AtomicU64,
    pub lattice_collective_max_us: AtomicU64,
}

impl ForgeMetrics {
    pub fn new(
        constrained_max_inflight: Arc<AtomicU64>,
        kv_pages_total: u32,
        residency_allocated_bytes: u64,
    ) -> Arc<Self> {
        Arc::new(Self {
            constrained_max_inflight,
            max_inflight_observed: Arc::new(AtomicU64::new(0)),
            pipelined_frames_total: Arc::new(AtomicU64::new(0)),
            kv_pages_total: AtomicU64::new(u64::from(kv_pages_total)),
            kv_pages_used: AtomicU64::new(0),
            kv_used_bytes: AtomicU64::new(0),
            prefix_hits_total: AtomicU64::new(0),
            prefix_misses_total: AtomicU64::new(0),
            prefix_cache_reused_tokens_total: AtomicU64::new(0),
            temper_restores_total: AtomicU64::new(0),
            temper_spills_total: AtomicU64::new(0),
            preemptions_total: AtomicU64::new(0),
            requests_active: AtomicU64::new(0),
            requests_queued: AtomicU64::new(0),
            requests_completed_total: AtomicU64::new(0),
            requests_failed_total: AtomicU64::new(0),
            tokens_prompt_total: AtomicU64::new(0),
            tokens_generated_total: AtomicU64::new(0),
            prefill_tokens_total: AtomicU64::new(0),
            decode_tokens_total: AtomicU64::new(0),
            speculative_steps_total: AtomicU64::new(0),
            speculative_drafted_tokens_total: AtomicU64::new(0),
            speculative_accepted_tokens_total: AtomicU64::new(0),
            residency_allocated_bytes: AtomicU64::new(residency_allocated_bytes),
            sched_exec_ordinary_total: AtomicU64::new(0),
            sched_exec_discovery_total: AtomicU64::new(0),
            sched_exec_timing_refresh_total: AtomicU64::new(0),
            sched_exec_acceptance_learning_total: AtomicU64::new(0),
            sched_ns_ordinary_total: AtomicU64::new(0),
            sched_ns_discovery_total: AtomicU64::new(0),
            sched_ns_timing_refresh_total: AtomicU64::new(0),
            sched_ns_acceptance_learning_total: AtomicU64::new(0),
            hist_ttft_seconds: AtomicHistogram::new(LATENCY_BUCKETS_SEC),
            hist_tpot_seconds: AtomicHistogram::new(TOKEN_LATENCY_BUCKETS_SEC),
            hist_itl_seconds: AtomicHistogram::new(TOKEN_LATENCY_BUCKETS_SEC),
            hist_prefill_time_seconds: AtomicHistogram::new(LATENCY_BUCKETS_SEC),
            hist_decode_time_seconds: AtomicHistogram::new(LATENCY_BUCKETS_SEC),
            hist_prompt_tokens: AtomicHistogram::new(TOKEN_COUNT_BUCKETS),
            hist_output_tokens: AtomicHistogram::new(TOKEN_COUNT_BUCKETS),
            lattice_world_size: AtomicU64::new(1),
            lattice_rank: AtomicU64::new(0),
            lattice_rails_active: AtomicU64::new(0),
            lattice_qps_active: AtomicU64::new(0),
            lattice_pinned_metal_regions: AtomicU64::new(0),
            lattice_collectives_total: AtomicU64::new(0),
            lattice_collective_bytes_total: AtomicU64::new(0),
            lattice_collective_time_us_total: AtomicU64::new(0),
            lattice_collective_max_us: AtomicU64::new(0),
        })
    }

    /// Refresh multi-rank Lattice RDMA/TCP collective telemetry atomics.
    pub fn update_lattice_telemetry(
        &self,
        snap: superalloy_lattice::CollectiveTelemetrySnapshot,
        pinned_metal_regions: usize,
    ) {
        self.lattice_world_size
            .store(u64::from(snap.world_size), Ordering::Relaxed);
        self.lattice_rank
            .store(u64::from(snap.rank), Ordering::Relaxed);
        self.lattice_rails_active
            .store(u64::from(snap.active_rails), Ordering::Relaxed);
        self.lattice_qps_active
            .store(u64::from(snap.active_qps), Ordering::Relaxed);
        self.lattice_pinned_metal_regions.store(
            snap.registered_external_regions
                .max(pinned_metal_regions as u64),
            Ordering::Relaxed,
        );
        self.lattice_collectives_total
            .store(snap.ops_completed, Ordering::Relaxed);
        self.lattice_collective_bytes_total
            .store(snap.bytes_transferred, Ordering::Relaxed);
        self.lattice_collective_time_us_total
            .store(snap.collective_time_us_total, Ordering::Relaxed);
        self.lattice_collective_max_us
            .store(snap.max_op_us, Ordering::Relaxed);
    }

    /// Refresh multi-rank Lattice collective telemetry from an active [`crate::executor::ProgramExecutor`].
    pub fn update_lattice_from_executor(&self, executor: &crate::executor::ProgramExecutor) {
        if let Some(transport) = executor.collective_transport() {
            self.update_lattice_telemetry(
                transport.telemetry(),
                executor.registered_collective_region_count(),
            );
        }
    }

    pub fn update_scheduler_snapshot(&self, snap: SchedulerMetricsSnapshot) {
        self.requests_active
            .store(snap.active_requests as u64, Ordering::Relaxed);
        self.requests_queued
            .store(snap.queued_requests as u64, Ordering::Relaxed);
        self.kv_pages_total
            .store(u64::from(snap.kv_pages_total), Ordering::Relaxed);
        self.kv_pages_used
            .store(u64::from(snap.kv_pages_used), Ordering::Relaxed);
        self.kv_used_bytes
            .store(snap.kv_used_bytes, Ordering::Relaxed);
        self.prefix_hits_total
            .store(snap.prefix_hits_total, Ordering::Relaxed);
        self.prefix_misses_total
            .store(snap.prefix_misses_total, Ordering::Relaxed);
        self.prefix_cache_reused_tokens_total
            .store(snap.prefix_cache_reused_tokens_total, Ordering::Relaxed);
        self.prefill_tokens_total
            .store(snap.prefill_tokens_total, Ordering::Relaxed);
        self.decode_tokens_total
            .store(snap.decode_tokens_total, Ordering::Relaxed);
        self.speculative_steps_total
            .store(snap.speculative_steps_total, Ordering::Relaxed);
        self.speculative_drafted_tokens_total
            .store(snap.speculative_drafted_tokens_total, Ordering::Relaxed);
        self.speculative_accepted_tokens_total
            .store(snap.speculative_accepted_tokens_total, Ordering::Relaxed);
        self.temper_restores_total
            .store(snap.temper_restores_total, Ordering::Relaxed);
        self.temper_spills_total
            .store(snap.temper_spills_total, Ordering::Relaxed);
        self.preemptions_total
            .store(snap.preemptions_total, Ordering::Relaxed);
    }

    pub fn record_execution(&self, reason: SelectionReason, duration_ns: u64) {
        match reason {
            SelectionReason::Ordinary => {
                self.sched_exec_ordinary_total
                    .fetch_add(1, Ordering::Relaxed);
                self.sched_ns_ordinary_total
                    .fetch_add(duration_ns, Ordering::Relaxed);
            }
            SelectionReason::Discovery => {
                self.sched_exec_discovery_total
                    .fetch_add(1, Ordering::Relaxed);
                self.sched_ns_discovery_total
                    .fetch_add(duration_ns, Ordering::Relaxed);
            }
            SelectionReason::TimingRefresh => {
                self.sched_exec_timing_refresh_total
                    .fetch_add(1, Ordering::Relaxed);
                self.sched_ns_timing_refresh_total
                    .fetch_add(duration_ns, Ordering::Relaxed);
            }
            SelectionReason::AcceptanceLearning => {
                self.sched_exec_acceptance_learning_total
                    .fetch_add(1, Ordering::Relaxed);
                self.sched_ns_acceptance_learning_total
                    .fetch_add(duration_ns, Ordering::Relaxed);
            }
        }
    }

    /// Format all cardinal-safe Prometheus metrics in exposition format 0.0.4.
    pub fn render_prometheus(&self, poison: &PoisonState) -> String {
        let poisoned_val = u64::from(poison.is_poisoned());
        let active_reqs = self.requests_active.load(Ordering::Relaxed);
        let mut out = format!(
            "# HELP superalloy_constrained_max_inflight Maximum in-flight frames observed during constrained execution (must be <= 1)\n\
             # TYPE superalloy_constrained_max_inflight gauge\n\
             superalloy_constrained_max_inflight {}\n\
             # HELP superalloy_max_inflight Maximum in-flight GPU frames observed (up to 2 under 2-frame pipelining)\n\
             # TYPE superalloy_max_inflight gauge\n\
             superalloy_max_inflight {}\n\
             # HELP superalloy_pipelined_frames_total Total GPU frames submitted with inflight == 2 overlap\n\
             # TYPE superalloy_pipelined_frames_total counter\n\
             superalloy_pipelined_frames_total {}\n\
             # HELP superalloy_kv_pages_used Currently allocated logical KV pages\n\
             # TYPE superalloy_kv_pages_used gauge\n\
             superalloy_kv_pages_used {}\n\
             # HELP superalloy_kv_pages_total Total dynamic KV pages in the pool\n\
             # TYPE superalloy_kv_pages_total gauge\n\
             superalloy_kv_pages_total {}\n\
             # HELP superalloy_kv_used_bytes Currently allocated KV cache bytes\n\
             # TYPE superalloy_kv_used_bytes gauge\n\
             superalloy_kv_used_bytes {}\n\
             # HELP superalloy_prefix_hits_total Total prefix cache hits\n\
             # TYPE superalloy_prefix_hits_total counter\n\
             superalloy_prefix_hits_total {}\n\
             # HELP superalloy_prefix_misses_total Total prefix cache misses\n\
             # TYPE superalloy_prefix_misses_total counter\n\
             superalloy_prefix_misses_total {}\n\
             # HELP superalloy_prefix_cache_reused_tokens_total Total prompt tokens satisfied from prefix cache\n\
             # TYPE superalloy_prefix_cache_reused_tokens_total counter\n\
             superalloy_prefix_cache_reused_tokens_total {}\n\
             # HELP superalloy_temper_restores_total Total NVMe temper prefix restores completed\n\
             # TYPE superalloy_temper_restores_total counter\n\
             superalloy_temper_restores_total {}\n\
             # HELP superalloy_temper_spills_total Total NVMe temper prefix spills committed\n\
             # TYPE superalloy_temper_spills_total counter\n\
             superalloy_temper_spills_total {}\n\
             # HELP superalloy_preemptions_total Total scheduler request preemptions\n\
             # TYPE superalloy_preemptions_total counter\n\
             superalloy_preemptions_total {}\n\
             # HELP superalloy_executor_poisoned 1 if the GPU executor is permanently poisoned\n\
             # TYPE superalloy_executor_poisoned gauge\n\
             superalloy_executor_poisoned {}\n\
             # HELP superalloy_active_requests Currently active resident requests\n\
             # TYPE superalloy_active_requests gauge\n\
             superalloy_active_requests {}\n\
             # HELP superalloy_requests_active Currently active resident requests\n\
             # TYPE superalloy_requests_active gauge\n\
             superalloy_requests_active {}\n\
             # HELP superalloy_requests_queued Currently queued waiting requests\n\
             # TYPE superalloy_requests_queued gauge\n\
             superalloy_requests_queued {}\n\
             # HELP superalloy_requests_completed_total Total completed requests\n\
             # TYPE superalloy_requests_completed_total counter\n\
             superalloy_requests_completed_total {}\n\
             # HELP superalloy_requests_failed_total Total failed requests\n\
             # TYPE superalloy_requests_failed_total counter\n\
             superalloy_requests_failed_total {}\n\
             # HELP superalloy_tokens_prompt_total Total prompt tokens processed\n\
             # TYPE superalloy_tokens_prompt_total counter\n\
             superalloy_tokens_prompt_total {}\n\
             # HELP superalloy_tokens_generated_total Total output tokens generated\n\
             # TYPE superalloy_tokens_generated_total counter\n\
             superalloy_tokens_generated_total {}\n\
             # HELP superalloy_prefill_tokens_total Total prefill prompt tokens executed on GPU\n\
             # TYPE superalloy_prefill_tokens_total counter\n\
             superalloy_prefill_tokens_total {}\n\
             # HELP superalloy_decode_tokens_total Total decode and speculative output tokens emitted\n\
             # TYPE superalloy_decode_tokens_total counter\n\
             superalloy_decode_tokens_total {}\n\
             # HELP superalloy_speculative_steps_total Total speculative verification steps executed\n\
             # TYPE superalloy_speculative_steps_total counter\n\
             superalloy_speculative_steps_total {}\n\
             # HELP superalloy_speculative_drafted_tokens_total Total speculative draft tokens proposed\n\
             # TYPE superalloy_speculative_drafted_tokens_total counter\n\
             superalloy_speculative_drafted_tokens_total {}\n\
             # HELP superalloy_speculative_accepted_tokens_total Total tokens accepted in speculative steps\n\
             # TYPE superalloy_speculative_accepted_tokens_total counter\n\
             superalloy_speculative_accepted_tokens_total {}\n\
             # HELP superalloy_residency_allocated_bytes Total bytes pinned in Metal 4 MTLResidencySet\n\
             # TYPE superalloy_residency_allocated_bytes gauge\n\
             superalloy_residency_allocated_bytes {}\n\
             # HELP superalloy_scheduler_executions_total Total scheduled program executions by reason\n\
             # TYPE superalloy_scheduler_executions_total counter\n\
             superalloy_scheduler_executions_total{{reason=\"ordinary\"}} {}\n\
             superalloy_scheduler_executions_total{{reason=\"discovery\"}} {}\n\
             superalloy_scheduler_executions_total{{reason=\"timing_refresh\"}} {}\n\
             superalloy_scheduler_executions_total{{reason=\"acceptance_learning\"}} {}\n\
             # HELP superalloy_scheduler_execution_nanoseconds_total Total scheduled GPU execution nanoseconds by reason\n\
             # TYPE superalloy_scheduler_execution_nanoseconds_total counter\n\
             superalloy_scheduler_execution_nanoseconds_total{{reason=\"ordinary\"}} {}\n\
             superalloy_scheduler_execution_nanoseconds_total{{reason=\"discovery\"}} {}\n\
             superalloy_scheduler_execution_nanoseconds_total{{reason=\"timing_refresh\"}} {}\n\
             superalloy_scheduler_execution_nanoseconds_total{{reason=\"acceptance_learning\"}} {}\n",
            self.constrained_max_inflight.load(Ordering::Acquire),
            self.max_inflight_observed.load(Ordering::Acquire),
            self.pipelined_frames_total.load(Ordering::Relaxed),
            self.kv_pages_used.load(Ordering::Relaxed),
            self.kv_pages_total.load(Ordering::Relaxed),
            self.kv_used_bytes.load(Ordering::Relaxed),
            self.prefix_hits_total.load(Ordering::Relaxed),
            self.prefix_misses_total.load(Ordering::Relaxed),
            self.prefix_cache_reused_tokens_total.load(Ordering::Relaxed),
            self.temper_restores_total.load(Ordering::Relaxed),
            self.temper_spills_total.load(Ordering::Relaxed),
            self.preemptions_total.load(Ordering::Relaxed),
            poisoned_val,
            active_reqs,
            active_reqs,
            self.requests_queued.load(Ordering::Relaxed),
            self.requests_completed_total.load(Ordering::Relaxed),
            self.requests_failed_total.load(Ordering::Relaxed),
            self.tokens_prompt_total.load(Ordering::Relaxed),
            self.tokens_generated_total.load(Ordering::Relaxed),
            self.prefill_tokens_total.load(Ordering::Relaxed),
            self.decode_tokens_total.load(Ordering::Relaxed),
            self.speculative_steps_total.load(Ordering::Relaxed),
            self.speculative_drafted_tokens_total.load(Ordering::Relaxed),
            self.speculative_accepted_tokens_total.load(Ordering::Relaxed),
            self.residency_allocated_bytes.load(Ordering::Relaxed),
            self.sched_exec_ordinary_total.load(Ordering::Relaxed),
            self.sched_exec_discovery_total.load(Ordering::Relaxed),
            self.sched_exec_timing_refresh_total.load(Ordering::Relaxed),
            self.sched_exec_acceptance_learning_total.load(Ordering::Relaxed),
            self.sched_ns_ordinary_total.load(Ordering::Relaxed),
            self.sched_ns_discovery_total.load(Ordering::Relaxed),
            self.sched_ns_timing_refresh_total.load(Ordering::Relaxed),
            self.sched_ns_acceptance_learning_total.load(Ordering::Relaxed),
        );

        self.hist_ttft_seconds.render_prometheus(
            "superalloy_time_to_first_token_seconds",
            "Histogram of time to first token in seconds",
            &mut out,
        );
        self.hist_tpot_seconds.render_prometheus(
            "superalloy_time_per_output_token_seconds",
            "Histogram of time per output token in seconds",
            &mut out,
        );
        self.hist_itl_seconds.render_prometheus(
            "superalloy_inter_token_latency_seconds",
            "Histogram of inter-token latency in seconds",
            &mut out,
        );
        self.hist_prefill_time_seconds.render_prometheus(
            "superalloy_request_prefill_time_seconds",
            "Histogram of request prefill phase duration in seconds",
            &mut out,
        );
        self.hist_decode_time_seconds.render_prometheus(
            "superalloy_request_decode_time_seconds",
            "Histogram of request decode phase duration in seconds",
            &mut out,
        );
        self.hist_prompt_tokens.render_prometheus(
            "superalloy_request_prompt_tokens",
            "Histogram of prompt token counts per request",
            &mut out,
        );
        self.hist_output_tokens.render_prometheus(
            "superalloy_request_generation_tokens",
            "Histogram of generated output token counts per request",
            &mut out,
        );

        let world_size = self.lattice_world_size.load(Ordering::Relaxed);
        if world_size > 1 {
            let collective_secs =
                self.lattice_collective_time_us_total.load(Ordering::Relaxed) as f64 / 1_000_000.0;
            let collective_max_secs =
                self.lattice_collective_max_us.load(Ordering::Relaxed) as f64 / 1_000_000.0;
            let _ = write!(
                out,
                "# HELP superalloy_lattice_world_size Active Lattice distributed world size\n\
                 # TYPE superalloy_lattice_world_size gauge\n\
                 superalloy_lattice_world_size {}\n\
                 # HELP superalloy_lattice_rank Local Lattice rank index\n\
                 # TYPE superalloy_lattice_rank gauge\n\
                 superalloy_lattice_rank {}\n\
                 # HELP superalloy_lattice_rails_active Active physical Lattice transport rails\n\
                 # TYPE superalloy_lattice_rails_active gauge\n\
                 superalloy_lattice_rails_active {}\n\
                 # HELP superalloy_lattice_qps_active Active RDMA queue pairs on this host\n\
                 # TYPE superalloy_lattice_qps_active gauge\n\
                 superalloy_lattice_qps_active {}\n\
                 # HELP superalloy_lattice_pinned_metal_regions Persistent Metal 4 MTLStorageModeShared buffers pinned for zero-copy RDMA\n\
                 # TYPE superalloy_lattice_pinned_metal_regions gauge\n\
                 superalloy_lattice_pinned_metal_regions {}\n\
                 # HELP superalloy_lattice_collectives_total Total Lattice collective operations completed\n\
                 # TYPE superalloy_lattice_collectives_total counter\n\
                 superalloy_lattice_collectives_total {}\n\
                 # HELP superalloy_lattice_collective_bytes_total Total bytes transferred by Lattice collectives\n\
                 # TYPE superalloy_lattice_collective_bytes_total counter\n\
                 superalloy_lattice_collective_bytes_total {}\n\
                 # HELP superalloy_lattice_collective_seconds_total Cumulative wall seconds spent inside Lattice collectives\n\
                 # TYPE superalloy_lattice_collective_seconds_total counter\n\
                 superalloy_lattice_collective_seconds_total {:.6}\n\
                 # HELP superalloy_lattice_collective_max_seconds Maximum observed single Lattice collective wall duration in seconds\n\
                 # TYPE superalloy_lattice_collective_max_seconds gauge\n\
                 superalloy_lattice_collective_max_seconds {:.6}\n",
                world_size,
                self.lattice_rank.load(Ordering::Relaxed),
                self.lattice_rails_active.load(Ordering::Relaxed),
                self.lattice_qps_active.load(Ordering::Relaxed),
                self.lattice_pinned_metal_regions.load(Ordering::Relaxed),
                self.lattice_collectives_total.load(Ordering::Relaxed),
                self.lattice_collective_bytes_total.load(Ordering::Relaxed),
                collective_secs,
                collective_max_secs,
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use superalloy_lattice::CollectiveTelemetrySnapshot;

    #[test]
    fn single_rank_prometheus_omits_lattice_series() {
        let metrics = ForgeMetrics::new(Arc::new(AtomicU64::new(1)), 64, 1024);
        let poison = PoisonState::new();
        let body = metrics.render_prometheus(&poison);
        assert!(body.contains("superalloy_kv_pages_total 64"));
        assert!(body.contains("superalloy_preemptions_total 0\n"));
        assert!(!body.contains("superalloy_lattice_"));
    }

    #[test]
    fn multi_rank_prometheus_exports_all_lattice_series() {
        let metrics = ForgeMetrics::new(Arc::new(AtomicU64::new(1)), 128, 4096);
        let poison = PoisonState::new();
        metrics.update_lattice_telemetry(
            CollectiveTelemetrySnapshot {
                backend_name: "tb5-rdma-uc",
                world_size: 2,
                rank: 0,
                active_rails: 3,
                active_qps: 6,
                ops_completed: 256,
                bytes_transferred: 8_388_608,
                collective_time_us_total: 42_500,
                last_op_us: 140,
                max_op_us: 450,
                registered_external_regions: 4,
                poisoned: false,
            },
            4,
        );
        let body = metrics.render_prometheus(&poison);
        assert!(body.contains("superalloy_lattice_world_size 2\n"));
        assert!(body.contains("superalloy_lattice_rank 0\n"));
        assert!(body.contains("superalloy_lattice_rails_active 3\n"));
        assert!(body.contains("superalloy_lattice_qps_active 6\n"));
        assert!(body.contains("superalloy_lattice_pinned_metal_regions 4\n"));
        assert!(body.contains("superalloy_lattice_collectives_total 256\n"));
        assert!(body.contains("superalloy_lattice_collective_bytes_total 8388608\n"));
        assert!(body.contains("superalloy_lattice_collective_seconds_total 0.042500\n"));
        assert!(body.contains("superalloy_lattice_collective_max_seconds 0.000450\n"));
    }
}
