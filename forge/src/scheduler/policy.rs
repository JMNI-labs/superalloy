//! Useful-work-per-second policy selection, dominance pruning, and plan freezing.

use superalloy_ingot::proto::{GraphContract, ProgramKind, ValueSource};

/// Returns `true` when a `Decode` or `Speculative` program requires host-staged per-step inputs
/// whose values depend on the previous GPU frame's unknown output and therefore cannot safely
/// overlap two frames (`inflight == 2`):
/// - For `Decode` (`width == 1`): binding `PromptToken`, `PendingToken`, `EmbeddingRows`, or
///   `EmbeddingScales` requires reading the in-flight frame's sampled token on CPU before staging
///   the next step. (`PromptPosition` and `ConsumedTokens` advance deterministically by `+1` per
///   `Decode` frame and are projected in `ActiveRequestStageView`.)
/// - For `Speculative` (`width >= 1`, variable `emit_n in 1..=K+1`): binding `PromptToken`,
///   `PendingToken`, `PromptPosition`, `ConsumedTokens`, `EmbeddingRows`, or `EmbeddingScales`
///   depends on the in-flight frame's stochastic accepted count and sampled anchor token.
///   (`SpeculativePrefixLimit` is a deterministic host budget upper bound capped to projected
///   `remaining_output_budget` and does NOT require host sync.)
pub fn program_binds_host_decode_sync(contract: &GraphContract) -> bool {
    let kind = ProgramKind::try_from(contract.kind).unwrap_or(ProgramKind::Unspecified);
    match kind {
        ProgramKind::Decode => contract.inputs.iter().any(|b| {
            matches!(
                ValueSource::try_from(b.source).unwrap_or(ValueSource::Unspecified),
                ValueSource::PromptToken
                    | ValueSource::PendingToken
                    | ValueSource::EmbeddingRows
                    | ValueSource::EmbeddingScales
            )
        }),
        ProgramKind::Speculative => contract.inputs.iter().any(|b| {
            matches!(
                ValueSource::try_from(b.source).unwrap_or(ValueSource::Unspecified),
                ValueSource::PromptToken
                    | ValueSource::PendingToken
                    | ValueSource::PromptPosition
                    | ValueSource::ConsumedTokens
                    | ValueSource::EmbeddingRows
                    | ValueSource::EmbeddingScales
            )
        }),
        _ => false,
    }
}

use crate::scheduler::cost::{CostCatalog, EstimateFreshness, GraphCostKey, DEFAULT_ESTIMATE_TTL_NS};
use crate::scheduler::learning::{
    incremental_optimistic_expected_output, optimistic_expected_output, AcceptanceProbeScore,
};
use crate::scheduler::refresh::RefreshLedgers;
use crate::scheduler::rounds::{
    select_fixed_speculative_cohort, select_speculative_cohort, SpeculativeLaneInput,
};
use crate::scheduler::service::RequestServiceState;
use crate::scheduler::speculation::AcceptanceProfile;
use crate::scheduler::utility::{normalize_value_scale, reference_interval_ms, useful_value_rate};

/// High-level scheduling policy preset (`--scheduler-policy balanced|throughput`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyPreset {
    Balanced,
    Throughput,
}

/// Complete scheduler policy configuration with default weights.
#[derive(Debug, Clone, Copy)]
pub struct PolicyConfig {
    pub output_token_value: f64,
    pub token_fairness: f64,
    pub delivery_fairness: f64,
    pub decode_age_price: f64,
    pub terminal_value: f64,
    pub terminal_age_price: f64,
    pub adaptation_ms: f64,
    pub estimate_ttl_ns: u64,
    pub adaptive_verification_alpha: f64,
    pub checkpoint_extra_work_fraction: f64,
    /// Optional runtime draft-token cap (`Some(0)` disables speculative program selection;
    /// `Some(k)` caps active draft width to `k.min(contract_draft_tokens)`).
    pub mtp_draft_tokens: Option<usize>,
    /// When `false` (`--no-mtp-adaptive-verification`), disables adaptive speculative fallback
    /// and always executes compiled speculative programs at full (or capped) width when active.
    pub mtp_adaptive_verification: bool,
    /// Soft balanced-mode prefill ITL guard (`ms`): under Balanced with actively streaming
    /// decoders, a smaller `Prefill` bucket completing within this duration may guard out a
    /// larger/slower bucket when it is also efficiency-competitive.
    pub balanced_prefill_itl_guard_ms: f64,
    /// Hard ceiling (`ms`) for balanced-mode prefill guards: larger buckets above this duration
    /// may still be guarded out by a competitive smaller bucket completing within the ceiling.
    /// `Balanced` intentionally admits up to `600 ms` prefill chunks alongside streaming
    /// decoders when no smaller, efficiency-competitive bucket is available.
    pub balanced_prefill_hard_ceiling_ms: f64,
    /// Minimum efficiency ratio (`smaller_tok_per_ms >= ratio * candidate_tok_per_ms`) required
    /// for a smaller bucket to guard out a larger candidate. Prevents an inefficient tiny bucket
    /// from collapsing large-MoE prefill into repeated full-weight reads: `Balanced`
    /// intentionally admits up to `600 ms` prefill chunks alongside streaming decoders when
    /// smaller `<= 200 ms` buckets achieve less than `65%` of the larger bucket's `tok/ms`
    /// efficiency.
    pub balanced_prefill_min_efficiency_ratio: f64,
    /// Optional hard cap on prefill/terminal-prefill/scored-prefill graph token capacity (`None` preserves the full catalog).
    pub max_prefill_chunk: Option<usize>,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

impl PolicyConfig {
    pub fn balanced() -> Self {
        Self {
            output_token_value: 64.0,
            token_fairness: 16.0,
            delivery_fairness: 4.0,
            decode_age_price: 0.1,
            terminal_value: 256.0,
            terminal_age_price: 1.0,
            adaptation_ms: 100.0,
            estimate_ttl_ns: DEFAULT_ESTIMATE_TTL_NS,
            adaptive_verification_alpha: 1.0,
            checkpoint_extra_work_fraction: 0.05,
            mtp_draft_tokens: None,
            mtp_adaptive_verification: true,
            balanced_prefill_itl_guard_ms: 200.0,
            balanced_prefill_hard_ceiling_ms: 600.0,
            balanced_prefill_min_efficiency_ratio: 0.65,
            max_prefill_chunk: None,
        }
    }

    pub fn throughput() -> Self {
        let mut cfg = Self::balanced();
        cfg.delivery_fairness = 0.0;
        cfg.decode_age_price = 0.0;
        cfg
    }

    pub fn for_preset(preset: PolicyPreset) -> Self {
        match preset {
            PolicyPreset::Balanced => Self::balanced(),
            PolicyPreset::Throughput => Self::throughput(),
        }
    }

    /// Apply optional runtime overrides from CLI / config files.
    pub fn with_overrides(
        mut self,
        terminal_value: Option<f64>,
        terminal_age_price: Option<f64>,
        checkpoint_extra_work_fraction: Option<f64>,
        mtp_draft_tokens: Option<usize>,
        mtp_adaptive_verification: Option<bool>,
        mtp_adaptive_verification_alpha: Option<f64>,
        max_prefill_chunk: Option<usize>,
    ) -> Self {
        if let Some(v) = terminal_value {
            self.terminal_value = v;
        }
        if let Some(v) = terminal_age_price {
            self.terminal_age_price = v;
        }
        if let Some(v) = checkpoint_extra_work_fraction {
            self.checkpoint_extra_work_fraction = v;
        }
        if let Some(v) = mtp_draft_tokens {
            self.mtp_draft_tokens = Some(v);
        }
        if let Some(v) = mtp_adaptive_verification {
            self.mtp_adaptive_verification = v;
        }
        if let Some(v) = mtp_adaptive_verification_alpha {
            self.adaptive_verification_alpha = v;
        }
        if let Some(v) = max_prefill_chunk {
            self.max_prefill_chunk = Some(v);
        }
        self
    }
}

/// Reason a [`ScheduledPlan`] was selected (exposed in Prometheus metrics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionReason {
    Ordinary,
    Discovery,
    TimingRefresh,
    AcceptanceLearning,
}

impl SelectionReason {
    pub fn as_metric_label(self) -> &'static str {
        match self {
            SelectionReason::Ordinary => "ordinary",
            SelectionReason::Discovery => "discovery",
            SelectionReason::TimingRefresh => "timing_refresh",
            SelectionReason::AcceptanceLearning => "acceptance_learning",
        }
    }
}

/// Role assigned to an active lane inside a [`ScheduledPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannedPhase {
    Init,
    Restore,
    Snapshot,
    Prefill { tokens: usize, terminal: bool },
    Decode { width: usize },
    Resume,
}

/// Frozen per-lane work entry inside a [`ScheduledPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedLane {
    pub request_id: u64,
    pub slot: usize,
    pub generation: u64,
    pub phase: PlannedPhase,
    pub expected_tokens: u32,
}

/// Immutable, frozen execution plan returned by `UsefulWorkScheduler::plan()`.
#[derive(Debug, Clone)]
pub struct ScheduledPlan {
    pub program_index: usize,
    pub program_name: String,
    pub kind: ProgramKind,
    pub cost_key: GraphCostKey,
    pub lanes: Vec<PlannedLane>,
    /// Index into `lanes` for `Mixed` prefill row, or `-1` when absent.
    pub prefill_row: i32,
    pub estimated_duration_ns: u64,
    pub reason: SelectionReason,
    pub requires_empty_window: bool,
    pub constrained: bool,
    pub has_host_stops: bool,
    pub has_host_pending_tokens: bool,
    selection_value_rate: f64,
    selection_log_scale: f64,
    pub total_padding: u64,
    /// Expected tokens/ns of the ordinary winner displaced by an `AcceptanceLearning` probe
    /// (`0.0` for non-probe plans), so counterfactual probe charging accounts for faster
    /// speculative baselines (e.g. `spec_b8_d3` probing over `spec_b8_d2`).
    pub displaced_tokens_per_ns: f64,
}

impl ScheduledPlan {
    #[inline]
    pub fn selection_value_rate(&self) -> f64 {
        self.selection_value_rate
    }

    #[inline]
    pub fn selection_log_scale(&self) -> f64 {
        self.selection_log_scale
    }

    #[cfg(test)]
    pub(crate) fn test_stub(
        kind: ProgramKind,
        prefill_row: i32,
        lanes: Vec<PlannedLane>,
    ) -> Self {
        Self {
            program_index: 0,
            program_name: "test".to_string(),
            kind,
            cost_key: GraphCostKey {
                kind,
                batch_capacity: lanes.len().max(1) as u64,
                token_capacity: 1,
                draft_tokens: 0,
                prefill_capacity: 0,
                packed_token_capacity: 0,
            },
            lanes,
            prefill_row,
            estimated_duration_ns: 1_000,
            reason: SelectionReason::Ordinary,
            requires_empty_window: false,
            constrained: false,
            has_host_stops: false,
            has_host_pending_tokens: false,
            selection_value_rate: 0.0,
            selection_log_scale: 0.0,
            total_padding: 0,
            displaced_tokens_per_ns: 0.0,
        }
    }
}

/// Snapshot of one active request's runnable state fed into policy selection.
#[derive(Debug, Clone)]
pub struct RunnableRequestView {
    pub index: usize,
    pub request_id: u64,
    pub slot: usize,
    pub generation: u64,
    pub needs_init: bool,
    pub needs_restore: bool,
    pub needs_resume: bool,
    pub needs_terminal_snapshot: bool,
    pub terminal_since_ns: u64,
    pub consumed_tokens: usize,
    pub remaining_prompt_tokens: usize,
    pub next_checkpoint_target: Option<usize>,
    pub remaining_output_budget: usize,
    pub constrained: bool,
    pub has_host_stops: bool,
    pub has_host_pending_tokens: bool,
    pub service: RequestServiceState,
    pub acceptance: AcceptanceProfile,
}

/// Descriptor of one loaded prepared program available for selection.
#[derive(Debug, Clone)]
pub struct CatalogProgram {
    pub program_index: usize,
    pub name: String,
    pub kind: ProgramKind,
    pub contract: GraphContract,
    pub cost_key: GraphCostKey,
}

#[derive(Debug, Clone)]
struct Candidate {
    plan: ScheduledPlan,
    freshness: EstimateFreshness,
    raw_value: f64,
    raw_rate: f64,
    last_activity_ns: u64,
}

/// Automatic macOS GPU watchdog safety ceiling (ms) for single prefill frames.
const WATCHDOG_PREFILL_CEILING_MS: f64 = 3_200.0;
/// Safe cold-start prefill chunk cap (tokens) used until one prefill bucket has been observed.
const WATCHDOG_COLD_START_CAP: usize = 2048;

/// Automatic macOS GPU watchdog safety ceiling for prefill buckets.
///
/// Returns the largest prefill capacity that is safe to schedule given observed prefill timings,
/// or the conservative cold-start cap when no prefill timing has been observed yet. Returns `None`
/// when the full catalog is safe.
fn watchdog_max_prefill_cap(
    catalog: &[CatalogProgram],
    costs: &CostCatalog,
    now_ns: u64,
) -> Option<usize> {
    let mut prefill_caps: Vec<usize> = Vec::new();
    let mut min_chunkable_prefill_cap: Option<usize> = None;
    let mut observed_max_ms: std::collections::BTreeMap<usize, f64> =
        std::collections::BTreeMap::new();
    for c in catalog {
        if !matches!(
            c.kind,
            ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill
        ) {
            continue;
        }
        let cap = (c.contract.token_capacity as usize).max(1);
        prefill_caps.push(cap);
        if matches!(c.kind, ProgramKind::Prefill | ProgramKind::ScoredPrefill) {
            min_chunkable_prefill_cap = Some(match min_chunkable_prefill_cap {
                Some(cur) => cur.min(cap),
                None => cap,
            });
        }
        // Only trust fresh entries so post-TTL stale entries (which return unscaled `base_ms`
        // without `max_observed_fill` scaling) cannot under-extrapolate large buckets.
        if costs.freshness(&c.cost_key, now_ns) != EstimateFreshness::Fresh {
            continue;
        }
        // Scale partial-fill observations up to the full bucket capacity (`cap`) via
        // `max_observed_fill` so a 2048 bucket observed only on a 500-token fill is not
        // mistaken for a fast full-bucket timing.
        if let Some(ms) = costs.estimated_prefill_ms(&c.cost_key, cap as u64, now_ns) {
            if ms > 0.0 {
                observed_max_ms
                    .entry(cap)
                    .and_modify(|cur| *cur = (*cur).max(ms))
                    .or_insert(ms);
            }
        }
    }
    prefill_caps.sort_unstable();
    prefill_caps.dedup();
    if prefill_caps.len() <= 1 {
        return None;
    }
    let min_floor = min_chunkable_prefill_cap.unwrap_or(prefill_caps[0]);
    let max_catalog_cap = *prefill_caps.last().unwrap();

    if observed_max_ms.is_empty() {
        let cold = WATCHDOG_COLD_START_CAP;
        // Require a chunkable Prefill/ScoredPrefill bucket <= cold so a small TerminalPrefill
        // alone cannot eliminate all large-prompt Prefill buckets.
        let has_small_prefill = min_chunkable_prefill_cap.is_some_and(|cap| cap <= cold);
        let has_large_prefill = prefill_caps.iter().any(|&cap| cap > cold);
        return (has_small_prefill && has_large_prefill).then_some(cold);
    }

    let ceiling = WATCHDOG_PREFILL_CEILING_MS;
    let (&ref_cap, &ref_ms) = observed_max_ms.iter().next_back().unwrap();
    let ref_ms_per_tok = ref_ms / (ref_cap as f64);

    let mut max_safe_cap: Option<usize> = None;
    for &cap in &prefill_caps {
        let obs_ms = observed_max_ms.get(&cap).copied();
        let safe = match obs_ms {
            Some(ms) => ms <= ceiling,
            // Conservative 1.15x extrapolation for unobserved larger buckets.
            None if cap > ref_cap => ref_ms_per_tok * (cap as f64) * 1.15 <= ceiling,
            None => true,
        };
        if safe {
            max_safe_cap = Some(cap);
        }
    }
    // Never eliminate all large-prompt Prefill/ScoredPrefill buckets.
    let max_safe_cap = max_safe_cap.unwrap_or(min_floor).max(min_floor);
    (max_safe_cap < max_catalog_cap).then_some(max_safe_cap)
}

/// Select the highest-useful-work-per-second [`ScheduledPlan`] across all loaded prepared
/// programs, honoring discovery, funded timing refresh, funded acceptance learning, dominance
/// pruning, and feedback-window gating.
#[allow(clippy::too_many_arguments)]
pub fn select_plan(
    catalog: &[CatalogProgram],
    requests: &[RunnableRequestView],
    costs: &CostCatalog,
    ledgers: &RefreshLedgers,
    policy: &PolicyConfig,
    now_ns: u64,
    inflight_count: usize,
) -> Option<ScheduledPlan> {
    if catalog.is_empty() || requests.is_empty() {
        return None;
    }

    // Partition requests by runnable role.
    let decoders: Vec<&RunnableRequestView> = requests
        .iter()
        .filter(|r| {
            !r.needs_init
                && !r.needs_restore
                && !r.needs_resume
                && !r.needs_terminal_snapshot
                && r.remaining_prompt_tokens == 0
                && r.remaining_output_budget > 0
        })
        .collect();
    let prefillers: Vec<&RunnableRequestView> = requests
        .iter()
        .filter(|r| {
            !r.needs_init
                && !r.needs_restore
                && !r.needs_resume
                && !r.needs_terminal_snapshot
                && r.remaining_prompt_tokens > 0
        })
        .collect();
    let resumers: Vec<&RunnableRequestView> = requests
        .iter()
        .filter(|r| !r.needs_init && !r.needs_restore && r.needs_resume && !r.needs_terminal_snapshot)
        .collect();
    let init_reqs: Vec<&RunnableRequestView> = requests.iter().filter(|r| r.needs_init).collect();
    let restore_reqs: Vec<&RunnableRequestView> =
        requests.iter().filter(|r| !r.needs_init && r.needs_restore).collect();
    let terminal_reqs: Vec<&RunnableRequestView> =
        requests.iter().filter(|r| r.needs_terminal_snapshot).collect();

    let sigma_decode = reference_interval_ms(
        decoders.len(),
        costs.fastest_delivery_ms_per_stream(decoders.len()),
    );
    // Duration-invariant per-stream delivery scale: dividing by `est_ms` inside
    // `useful_value_rate` yields `delivery_price / sigma_decode` per served stream regardless
    // of whether a step emits 1 token (`Decode`) or a multi-token burst (`Speculative`),
    // eliminating the speculative burst penalty while preserving fair multi-stream preference.
    let delivery_scale = |est_ms: f64| -> f64 {
        if sigma_decode > 0.0 && est_ms > 0.0 {
            est_ms / sigma_decode
        } else {
            1.0
        }
    };
    let sigma_terminal = reference_interval_ms(
        terminal_reqs.len(),
        costs.fastest_snapshot_ms_per_stream(terminal_reqs.len()),
    );
    let total_active_age_coeff: f64 =
        (decoders.len() as f64) * policy.decode_age_price
            + (terminal_reqs.len() as f64) * policy.terminal_age_price;

    let speculation_enabled = policy.mtp_draft_tokens != Some(0)
        && catalog.iter().any(|c| c.kind == ProgramKind::Speculative);
    let max_spec_batch_cap = catalog
        .iter()
        .filter(|c| c.kind == ProgramKind::Speculative)
        .map(|c| (c.contract.batch_capacity as usize).max(1))
        .max()
        .unwrap_or(0);
    let exact_forced_draft = if !policy.mtp_adaptive_verification {
        policy.mtp_draft_tokens.filter(|&cap| {
            cap > 0
                && catalog.iter().any(|c| {
                    if c.kind != ProgramKind::Speculative {
                        return false;
                    }
                    let cd = c
                        .contract
                        .draft_tokens
                        .unwrap_or_else(|| c.contract.verify_tokens.unwrap_or(1).saturating_sub(1))
                        as usize;
                    cd == cap
                })
        })
    } else {
        None
    };
    let force_speculative_decode = speculation_enabled
        && !policy.mtp_adaptive_verification
        && decoders.len() <= max_spec_batch_cap
        && decoders
            .iter()
            .any(|r| !r.constrained && !r.has_host_stops && r.remaining_output_budget > 1);

    let watchdog_max_cap = watchdog_max_prefill_cap(catalog, costs, now_ns);
    let best_fit_prefill_cap = |kind: ProgramKind, tokens_needed: usize| -> Option<usize> {
        let mut max_cap = 0usize;
        let mut min_ge: Option<usize> = None;
        for c in catalog {
            if c.kind != kind {
                continue;
            }
            let cap = (c.contract.token_capacity as usize).max(1);
            if watchdog_max_cap.is_some_and(|max_safe| cap > max_safe) {
                continue;
            }
            max_cap = max_cap.max(cap);
            if cap >= tokens_needed {
                min_ge = Some(min_ge.map_or(cap, |cur| cur.min(cap)));
            }
        }
        if max_cap == 0 {
            None
        } else if tokens_needed <= max_cap {
            min_ge
        } else {
            Some(max_cap)
        }
    };
    let max_terminal_prefill_cap: usize = catalog
        .iter()
        .filter(|c| c.kind == ProgramKind::TerminalPrefill)
        .map(|c| (c.contract.token_capacity as usize).max(1))
        .filter(|&cap| watchdog_max_cap.is_none_or(|max_safe| cap <= max_safe))
        .max()
        .unwrap_or(0);
    let active_balanced_decoders = !decoders.is_empty() && policy.decode_age_price > 0.0;

    let mut candidates: Vec<Candidate> = Vec::new();

    for prog in catalog {
        let freshness = costs.freshness(&prog.cost_key, now_ns);
        let est_ns = costs
            .get(&prog.cost_key)
            .map(|e| e.estimated_duration_ns)
            .unwrap_or(0);
        let est_ms = (est_ns as f64) / 1_000_000.0;
        let last_activity_ns = costs
            .get(&prog.cost_key)
            .map(|e| e.last_activity_ns())
            .unwrap_or(0);

        match prog.kind {
            ProgramKind::Init => {
                if init_reqs.is_empty() {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let served = init_reqs.len().min(b);
                let lanes: Vec<PlannedLane> = init_reqs[..served]
                    .iter()
                    .map(|r| PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Init,
                        expected_tokens: 0,
                    })
                    .collect();
                // Prerequisite continuation value: unlock prompt/decode value.
                let value: f64 = init_reqs[..served]
                    .iter()
                    .map(|r| {
                        let prompt_val = (r.remaining_prompt_tokens.min(512) as f64)
                            * r.service.prefill_token_price(policy.token_fairness);
                        prompt_val.max(policy.output_token_value)
                    })
                    .sum();
                let rate = useful_value_rate(value, 0.0, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    -1,
                    est_ns,
                    freshness,
                    value,
                    rate,
                    last_activity_ns,
                    true,
                    false,
                    false,
                    false,
                    (b - served) as u64,
                ));
            }
            ProgramKind::Restore => {
                if restore_reqs.is_empty() {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let served = restore_reqs.len().min(b);
                let lanes: Vec<PlannedLane> = restore_reqs[..served]
                    .iter()
                    .map(|r| PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Restore,
                        expected_tokens: 0,
                    })
                    .collect();
                let value: f64 = restore_reqs[..served]
                    .iter()
                    .map(|r| {
                        r.service
                            .output_token_price(policy.output_token_value, policy.token_fairness)
                            * 2.0
                    })
                    .sum();
                let rate = useful_value_rate(value, 0.0, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    -1,
                    est_ns,
                    freshness,
                    value,
                    rate,
                    last_activity_ns,
                    true,
                    false,
                    false,
                    false,
                    (b - served) as u64,
                ));
            }
            ProgramKind::Snapshot => {
                if terminal_reqs.is_empty() {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let mut scored: Vec<(&RunnableRequestView, f64)> = terminal_reqs
                    .iter()
                    .map(|&r| {
                        let age_ms =
                            (now_ns.saturating_sub(r.terminal_since_ns) as f64) / 1_000_000.0;
                        let val = policy.terminal_value
                            + policy.terminal_age_price * sigma_terminal * (age_ms + est_ms);
                        (r, val)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let served = scored.len().min(b);
                let lanes: Vec<PlannedLane> = scored[..served]
                    .iter()
                    .map(|(r, _)| PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Snapshot,
                        expected_tokens: 0,
                    })
                    .collect();
                let value: f64 = scored[..served].iter().map(|(_, v)| *v).sum();
                let rate = useful_value_rate(value, 0.0, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    -1,
                    est_ns,
                    freshness,
                    value,
                    rate,
                    last_activity_ns,
                    true,
                    false,
                    false,
                    false,
                    (b - served) as u64,
                ));
            }
            ProgramKind::Resume => {
                if resumers.is_empty() {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let mut unconstrained_scored: Vec<(&RunnableRequestView, f64)> = Vec::new();
                let mut constrained_scored: Vec<(&RunnableRequestView, f64)> = Vec::new();
                for &r in &resumers {
                    let v = r.service.output_token_price(
                        policy.output_token_value,
                        policy.token_fairness,
                    ) + r.service.delivery_price(policy.delivery_fairness);
                    if r.constrained {
                        constrained_scored.push((r, v));
                    } else {
                        unconstrained_scored.push((r, v));
                    }
                }
                unconstrained_scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                constrained_scored.sort_by(|a, b| b.1.total_cmp(&a.1));

                if !unconstrained_scored.is_empty() {
                    let served = unconstrained_scored.len().min(b);
                    let has_stops = unconstrained_scored[..served]
                        .iter()
                        .any(|(r, _)| r.has_host_stops);
                    let lanes: Vec<PlannedLane> = unconstrained_scored[..served]
                        .iter()
                        .map(|(r, _)| PlannedLane {
                            request_id: r.request_id,
                            slot: r.slot,
                            generation: r.generation,
                            phase: PlannedPhase::Resume,
                            expected_tokens: 1,
                        })
                        .collect();
                    let value: f64 = unconstrained_scored[..served].iter().map(|(_, v)| *v).sum();
                    let rate = useful_value_rate(value, 0.0, est_ms, total_active_age_coeff);
                    candidates.push(make_candidate(
                        prog,
                        lanes,
                        -1,
                        est_ns,
                        freshness,
                        value,
                        rate,
                        last_activity_ns,
                        true,
                        false,
                        has_stops,
                        false,
                        (b - served) as u64,
                    ));
                }
                if let Some(&(r, value)) = constrained_scored.first() {
                    // C3: grammar-constrained requests always run in single-lane batches.
                    let lanes = vec![PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Resume,
                        expected_tokens: 1,
                    }];
                    let rate = useful_value_rate(value, 0.0, est_ms, total_active_age_coeff);
                    candidates.push(make_candidate(
                        prog,
                        lanes,
                        -1,
                        est_ns,
                        freshness,
                        value,
                        rate,
                        last_activity_ns,
                        true,
                        true,
                        r.has_host_stops,
                        false,
                        (b - 1) as u64,
                    ));
                }
            }
            ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill => {
                if prefillers.is_empty() {
                    continue;
                }
                let cap = (prog.contract.token_capacity as usize).max(1);
                if watchdog_max_cap.is_some_and(|max_safe| cap > max_safe) {
                    continue;
                }
                let is_terminal_prog = prog.kind == ProgramKind::TerminalPrefill;

                // Evaluate best prefiller for this capacity with checkpoint-target pausing and
                // best-fit multi-bucket selection (smallest bucket >= tokens_needed when
                // tokens_needed <= max_bucket_cap, largest bucket otherwise).
                let mut best_req: Option<(&RunnableRequestView, usize, f64)> = None;
                for &r in &prefillers {
                    let pending_target = r
                        .next_checkpoint_target
                        .filter(|&target| target > r.consumed_tokens);

                    let tokens_needed = if is_terminal_prog {
                        // Never pick TerminalPrefill while an earlier page-aligned checkpoint
                        // target must be paused & snapshotted first.
                        if pending_target.is_some() {
                            continue;
                        }
                        let tokens_needed = r.remaining_prompt_tokens;
                        if cap < tokens_needed {
                            continue;
                        }
                        if best_fit_prefill_cap(ProgramKind::TerminalPrefill, tokens_needed)
                            != Some(cap)
                        {
                            continue;
                        }
                        tokens_needed
                    } else {
                        let tokens_needed = if let Some(target) = pending_target {
                            target.saturating_sub(r.consumed_tokens).min(r.remaining_prompt_tokens)
                        } else if max_terminal_prefill_cap > 0 {
                            if !active_balanced_decoders
                                && r.remaining_prompt_tokens <= max_terminal_prefill_cap
                            {
                                // When idle or in Throughput mode, let TerminalPrefill handle the
                                // final chunk directly in a single pass.
                                continue;
                            }
                            if cap >= r.remaining_prompt_tokens {
                                // Always leave >= 1 token for TerminalPrefill so hidden state &
                                // first sampled token are produced.
                                continue;
                            }
                            r.remaining_prompt_tokens.saturating_sub(1)
                        } else {
                            r.remaining_prompt_tokens
                        };
                        if tokens_needed == 0 {
                            continue;
                        }
                        let Some(best_cap) = best_fit_prefill_cap(prog.kind, tokens_needed) else {
                            continue;
                        };
                        if active_balanced_decoders {
                            // Under Balanced with active decoders, allow ALL smaller Prefill
                            // buckets (`cap <= best_cap`) to compete via quadratic ITL penalty!
                            if cap > best_cap {
                                continue;
                            }
                        } else if cap != best_cap {
                            continue;
                        }
                        tokens_needed
                    };
                    let take = if is_terminal_prog {
                        tokens_needed
                    } else {
                        tokens_needed.min(cap)
                    };

                    if take == 0 {
                        continue;
                    }
                    // Under Balanced with actively streaming decoders, prevent chunk-1 cold
                    // `token_rate_per_ms = 0.05` from selecting a >200 ms Prefill/TerminalPrefill
                    // bucket when a smaller, efficiency-competitive Prefill chunk bucket exists.
                    // Larger buckets above the hard ceiling can be guarded by a competitive
                    // smaller bucket within the ceiling, but an inefficient tiny bucket (e.g.
                    // 128-token buckets on a large MoE) must never collapse chunk size.
                    if active_balanced_decoders && freshness != EstimateFreshness::Unknown {
                        let req_est_ms = costs
                            .estimated_prefill_ms(&prog.cost_key, take as u64, now_ns)
                            .unwrap_or(est_ms);
                        let req_tok_per_ms = if req_est_ms > 0.0 {
                            (take as f64) / req_est_ms
                        } else {
                            0.0
                        };
                        if req_est_ms > policy.balanced_prefill_itl_guard_ms {
                            let guard_ms =
                                if req_est_ms > policy.balanced_prefill_hard_ceiling_ms {
                                    policy.balanced_prefill_hard_ceiling_ms
                                } else {
                                    policy.balanced_prefill_itl_guard_ms
                                };
                            let max_smaller = if let Some(target) = pending_target {
                                target.saturating_sub(r.consumed_tokens).min(r.remaining_prompt_tokens)
                            } else if max_terminal_prefill_cap > 0 {
                                r.remaining_prompt_tokens.saturating_sub(1)
                            } else {
                                r.remaining_prompt_tokens
                            };
                            let has_efficient_smaller_prefill = catalog.iter().any(|c| {
                                if c.kind != ProgramKind::Prefill {
                                    return false;
                                }
                                let c_cap = (c.contract.token_capacity as usize).max(1);
                                if c_cap >= cap || c_cap > max_smaller {
                                    return false;
                                }
                                if watchdog_max_cap.is_some_and(|max_safe| c_cap > max_safe) {
                                    return false;
                                }
                                let c_est_ms = costs
                                    .estimated_prefill_ms(&c.cost_key, c_cap as u64, now_ns)
                                    .unwrap_or(0.0);
                                if c_est_ms <= 0.0 || c_est_ms > guard_ms {
                                    return false;
                                }
                                let c_tok_per_ms = (c_cap as f64) / c_est_ms;
                                c_tok_per_ms
                                    >= policy.balanced_prefill_min_efficiency_ratio
                                        * req_tok_per_ms
                            });
                            if has_efficient_smaller_prefill {
                                continue;
                            }
                        }
                    }
                    // #1113: normalize prefill token rate only from the smallest padding-dominant
                    // capacity doing identical work `tokens_needed`, preventing a tiny bucket from
                    // subsidizing large buckets' throughput advantage.
                    let prefill_norm = costs.prefill_token_rate_normalizer(tokens_needed, now_ns);
                    let mut val = (take as f64)
                        * r.service
                            .prefill_token_price_normalized(policy.token_fairness, prefill_norm);
                    if is_terminal_prog && r.remaining_output_budget > 0 {
                        val += r.service.output_token_price(
                            policy.output_token_value,
                            policy.token_fairness,
                        );
                    }
                    if best_req.map(|(_, _, bv)| val > bv).unwrap_or(true) {
                        best_req = Some((r, take, val));
                    }
                }
                if let Some((r, take, val)) = best_req {
                    // #1240: cap post-TTL partial-prefill extrapolation above largest observed fill.
                    let eff_est_ms = costs
                        .estimated_prefill_ms(&prog.cost_key, take as u64, now_ns)
                        .unwrap_or(est_ms);
                    let eff_est_ns = if eff_est_ms > 0.0 {
                        (eff_est_ms * 1_000_000.0).round() as u64
                    } else {
                        est_ns
                    };
                    let rate = useful_value_rate(val, 0.0, eff_est_ms, total_active_age_coeff);
                    // Heavy prefill chunks stay at inflight == 1 (matching `ProgramExecutor::max_inflight`)
                    // so multi-second 2048-token prefill chunks never overlap in macOS's GPU watchdog.
                    let req_empty = true;
                    let lane = PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Prefill {
                            tokens: take,
                            terminal: is_terminal_prog,
                        },
                        expected_tokens: take as u32 + u32::from(is_terminal_prog),
                    };
                    candidates.push(make_candidate(
                        prog,
                        vec![lane],
                        0,
                        eff_est_ns,
                        freshness,
                        val,
                        rate,
                        last_activity_ns,
                        req_empty,
                        r.constrained,
                        r.has_host_stops,
                        r.has_host_pending_tokens,
                        (cap - take) as u64,
                    ));
                }
            }
            ProgramKind::Decode => {
                if decoders.is_empty() {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let del_scale = delivery_scale(est_ms);
                let mut unconstrained: Vec<(&RunnableRequestView, f64, f64)> = Vec::new();
                let mut constrained_only: Vec<(&RunnableRequestView, f64, f64)> = Vec::new();
                for &r in &decoders {
                    let age_ms =
                        (now_ns.saturating_sub(r.service.last_published_ns) as f64) / 1_000_000.0;
                    let svc = r.service.output_token_price(
                        policy.output_token_value,
                        policy.token_fairness,
                    ) + r.service.delivery_price(policy.delivery_fairness) * del_scale;
                    let age_cont = policy.decode_age_price * sigma_decode * (age_ms + est_ms);
                    if r.constrained {
                        constrained_only.push((r, svc, age_cont));
                    } else {
                        unconstrained.push((r, svc, age_cont));
                    }
                }
                unconstrained.sort_by(|a, b| (b.1 + b.2).total_cmp(&(a.1 + a.2)));
                constrained_only.sort_by(|a, b| (b.1 + b.2).total_cmp(&(a.1 + a.2)));

                // Unconstrained cohort up to `b` lanes (gated by `!force_speculative_decode`,
                // while constrained single-lane decoders remain eligible so they never starve!).
                let prog_host_sync = program_binds_host_decode_sync(&prog.contract);
                if !force_speculative_decode && !unconstrained.is_empty() {
                    let served = unconstrained.len().min(b);
                    let has_stops = unconstrained[..served]
                        .iter()
                        .any(|(r, _, _)| r.has_host_stops);
                    let has_pending = prog_host_sync
                        || unconstrained[..served]
                            .iter()
                            .any(|(r, _, _)| r.has_host_pending_tokens);
                    let req_empty =
                        has_stops || has_pending || freshness != EstimateFreshness::Fresh;

                    let lanes: Vec<PlannedLane> = unconstrained[..served]
                        .iter()
                        .map(|(r, _, _)| PlannedLane {
                            request_id: r.request_id,
                            slot: r.slot,
                            generation: r.generation,
                            phase: PlannedPhase::Decode { width: 1 },
                            expected_tokens: 1,
                        })
                        .collect();
                    let svc_sum: f64 = unconstrained[..served].iter().map(|(_, s, _)| *s).sum();
                    let age_sum: f64 = unconstrained[..served].iter().map(|(_, _, a)| *a).sum();
                    let rate = useful_value_rate(svc_sum, age_sum, est_ms, total_active_age_coeff);
                    candidates.push(make_candidate(
                        prog,
                        lanes,
                        -1,
                        est_ns,
                        freshness,
                        svc_sum + age_sum,
                        rate,
                        last_activity_ns,
                        req_empty,
                        false,
                        has_stops,
                        has_pending,
                        (b - served) as u64,
                    ));
                }

                // C3: grammar-constrained decoders are strictly isolated into single-lane batches
                // so a single-lane GrammarMask never corrupts or bypasses peer lanes.
                if let Some(&(r, svc, age_cont)) = constrained_only.first() {
                    let lanes = vec![PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Decode { width: 1 },
                        expected_tokens: 1,
                    }];
                    let rate = useful_value_rate(svc, age_cont, est_ms, total_active_age_coeff);
                    candidates.push(make_candidate(
                        prog,
                        lanes,
                        -1,
                        est_ns,
                        freshness,
                        svc + age_cont,
                        rate,
                        last_activity_ns,
                        true,
                        true,
                        r.has_host_stops,
                        r.has_host_pending_tokens,
                        (b - 1) as u64,
                    ));
                }
            }
            ProgramKind::Speculative => {
                if decoders.is_empty() || policy.mtp_draft_tokens == Some(0) {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let w = (prog.contract.token_capacity as usize).max(1);
                let contract_d = prog
                    .contract
                    .draft_tokens
                    .unwrap_or_else(|| {
                        prog.contract
                            .verify_tokens
                            .unwrap_or(1)
                            .saturating_sub(1)
                    }) as usize;
                if let Some(exact_d) = exact_forced_draft {
                    if contract_d != exact_d {
                        continue;
                    }
                }
                let d = match policy.mtp_draft_tokens {
                    Some(cap) => contract_d.min(cap),
                    None => contract_d,
                };
                let verify_cap = prog
                    .contract
                    .verify_tokens
                    .map(|v| v as usize)
                    .unwrap_or(contract_d + 1)
                    .max(1);
                let p = if prog.contract.packed_token_capacity > 0 {
                    prog.contract.packed_token_capacity as usize
                } else {
                    b * w.max(verify_cap)
                };
                let max_w = (d + 1).min(w.max(verify_cap));
                let has_decode_prog = catalog.iter().any(|c| c.kind == ProgramKind::Decode);

                // C3: exclude grammar-constrained requests from multi-lane speculative cohorts;
                // if no unconstrained decoders exist and no Decode program exists, isolate 1 lane.
                let has_unconstrained = decoders.iter().any(|r| !r.constrained);
                let (spec_decoders, eff_b): (Vec<&RunnableRequestView>, usize) =
                    if has_unconstrained {
                        (
                            decoders
                                .iter()
                                .copied()
                                .filter(|r| !r.constrained)
                                .collect(),
                            b,
                        )
                    } else if has_decode_prog {
                        continue;
                    } else {
                        (decoders.clone(), 1)
                    };

                let del_scale = delivery_scale(est_ms);
                let inputs: Vec<SpeculativeLaneInput> = spec_decoders
                    .iter()
                    .map(|r| {
                        let age_ms =
                            (now_ns.saturating_sub(r.service.last_published_ns) as f64) / 1_000_000.0;
                        let ceiling = if r.constrained || r.has_host_stops {
                            1
                        } else {
                            max_w.min(r.remaining_output_budget.max(1))
                        };
                        SpeculativeLaneInput {
                            request_index: r.index,
                            slot: r.slot,
                            ceiling,
                            output_token_price: r.service.output_token_price(
                                policy.output_token_value,
                                policy.token_fairness,
                            ),
                            delivery_and_age_value: r
                                .service
                                .delivery_price(policy.delivery_fairness)
                                * del_scale
                                + policy.decode_age_price * sigma_decode * (age_ms + est_ms),
                            profile: r.acceptance.clone(),
                        }
                    })
                    .collect();
                if has_decode_prog && inputs.iter().all(|inp| inp.ceiling <= 1) {
                    continue;
                }

                let alloc = if policy.mtp_adaptive_verification {
                    select_speculative_cohort(&inputs, eff_b, p, policy.adaptive_verification_alpha)
                } else {
                    select_fixed_speculative_cohort(
                        &inputs,
                        eff_b,
                        p,
                        policy.adaptive_verification_alpha,
                    )
                };
                if alloc.lanes.is_empty() {
                    continue;
                }
                let mut lanes = Vec::with_capacity(alloc.lanes.len());
                let mut constrained = false;
                let mut has_stops = false;
                let mut has_pending = program_binds_host_decode_sync(&prog.contract);
                for (req_idx, width) in alloc.lanes {
                    let r = &requests[req_idx];
                    constrained |= r.constrained;
                    has_stops |= r.has_host_stops;
                    has_pending |= r.has_host_pending_tokens;
                    lanes.push(PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Decode { width },
                        expected_tokens: width as u32,
                    });
                }
                let req_empty = constrained
                    || has_stops
                    || has_pending
                    || freshness != EstimateFreshness::Fresh;
                let rate = useful_value_rate(alloc.total_value, 0.0, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    -1,
                    est_ns,
                    freshness,
                    alloc.total_value,
                    rate,
                    last_activity_ns,
                    req_empty,
                    constrained,
                    has_stops,
                    has_pending,
                    p.saturating_sub(alloc.total_target_rows) as u64,
                ));
            }
            ProgramKind::Mixed => {
                if prefillers.is_empty() && decoders.is_empty() {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(2);
                let raw_w = (prog.contract.token_capacity as usize).max(1);
                let w = match policy.mtp_draft_tokens {
                    Some(0) => 1,
                    Some(k) => raw_w.min(k.saturating_add(1)),
                    None => raw_w,
                };
                let pcap = (prog.contract.prefill_capacity as usize).max(1);

                // C3: exclude grammar-constrained requests from multi-lane Mixed batches so
                // single-lane GrammarMask never corrupts/bypasses peer lanes.
                let mixed_decoders: Vec<&RunnableRequestView> =
                    decoders.iter().copied().filter(|r| !r.constrained).collect();
                let mixed_prefillers: Vec<&RunnableRequestView> = prefillers
                    .iter()
                    .copied()
                    .filter(|r| !r.constrained)
                    .collect();

                let del_scale = delivery_scale(est_ms);
                // Compare best decode-only cohort vs best (1 prefiller + B-1 decoders) cohort.
                // H4: store `eff_w` alongside score so Option A and Option B construct the exact
                // decode widths they scored!
                let mut scored_decoders: Vec<(&RunnableRequestView, usize, f64, f64)> =
                    mixed_decoders
                        .iter()
                        .map(|&r| {
                            let age_ms =
                                (now_ns.saturating_sub(r.service.last_published_ns) as f64)
                                    / 1_000_000.0;
                            let eff_w = if r.constrained || r.has_host_stops {
                                1
                            } else {
                                w.min(r.remaining_output_budget.max(1))
                            };
                            let exp_toks = r.acceptance.expected_output(
                                eff_w,
                                policy.adaptive_verification_alpha,
                                eff_w,
                            );
                            let svc = exp_toks
                                * r.service.output_token_price(
                                    policy.output_token_value,
                                    policy.token_fairness,
                                )
                                + r.service.delivery_price(policy.delivery_fairness) * del_scale;
                            let age_cont =
                                policy.decode_age_price * sigma_decode * (age_ms + est_ms);
                            (r, eff_w, svc, age_cont)
                        })
                        .collect();
                scored_decoders.sort_by(|a, b| (b.2 + b.3).total_cmp(&(a.2 + a.3)));

                // Option A: decode-only
                let dec_only_n = scored_decoders.len().min(b);
                let dec_only_val: f64 = scored_decoders[..dec_only_n]
                    .iter()
                    .map(|(_, _, s, a)| s + a)
                    .sum();

                // Option B: 1 prefiller + up to B - 1 decoders
                let best_prefill = mixed_prefillers
                    .iter()
                    .map(|&r| {
                        let pending_target = r
                            .next_checkpoint_target
                            .filter(|&target| target > r.consumed_tokens);
                        let tokens_needed = pending_target
                            .map(|t| t.saturating_sub(r.consumed_tokens))
                            .unwrap_or(r.remaining_prompt_tokens);
                        let take = tokens_needed.min(pcap);
                        let terminal = pending_target.is_none() && take == r.remaining_prompt_tokens;
                        let prefill_norm =
                            costs.prefill_token_rate_normalizer(tokens_needed, now_ns);
                        let mut val = (take as f64)
                            * r.service
                                .prefill_token_price_normalized(policy.token_fairness, prefill_norm);
                        if terminal && r.remaining_output_budget > 0 {
                            val += r.service.output_token_price(
                                policy.output_token_value,
                                policy.token_fairness,
                            );
                        }
                        (r, take, terminal, val)
                    })
                    .max_by(|a, b| a.3.total_cmp(&b.3));

                let (lanes, prefill_row, total_val, padding) =
                    if let Some((pr, take, terminal, pval)) = best_prefill {
                        let dec_n = scored_decoders.len().min(b - 1);
                        let with_prefill_val = pval
                            + scored_decoders[..dec_n]
                                .iter()
                                .map(|(_, _, s, a)| s + a)
                                .sum::<f64>();
                        if with_prefill_val >= dec_only_val || dec_only_n == 0 {
                            let mut ls = Vec::with_capacity(1 + dec_n);
                            ls.push(PlannedLane {
                                request_id: pr.request_id,
                                slot: pr.slot,
                                generation: pr.generation,
                                phase: PlannedPhase::Prefill {
                                    tokens: take,
                                    terminal,
                                },
                                expected_tokens: take as u32 + u32::from(terminal),
                            });
                            for &(dr, eff_w, _, _) in &scored_decoders[..dec_n] {
                                ls.push(PlannedLane {
                                    request_id: dr.request_id,
                                    slot: dr.slot,
                                    generation: dr.generation,
                                    phase: PlannedPhase::Decode { width: eff_w },
                                    expected_tokens: eff_w as u32,
                                });
                            }
                            let pad = ((b - 1 - dec_n) * w + (pcap - take)) as u64;
                            (ls, 0i32, with_prefill_val, pad)
                        } else {
                            let ls: Vec<PlannedLane> = scored_decoders[..dec_only_n]
                                .iter()
                                .map(|&(dr, eff_w, _, _)| PlannedLane {
                                    request_id: dr.request_id,
                                    slot: dr.slot,
                                    generation: dr.generation,
                                    phase: PlannedPhase::Decode { width: eff_w },
                                    expected_tokens: eff_w as u32,
                                })
                                .collect();
                            let pad = ((b - dec_only_n) * w + pcap) as u64;
                            (ls, -1i32, dec_only_val, pad)
                        }
                    } else {
                        let ls: Vec<PlannedLane> = scored_decoders[..dec_only_n]
                            .iter()
                            .map(|&(dr, eff_w, _, _)| PlannedLane {
                                request_id: dr.request_id,
                                slot: dr.slot,
                                generation: dr.generation,
                                phase: PlannedPhase::Decode { width: eff_w },
                                expected_tokens: eff_w as u32,
                            })
                            .collect();
                        let pad = ((b - dec_only_n) * w + pcap) as u64;
                        (ls, -1i32, dec_only_val, pad)
                    };

                if lanes.is_empty() {
                    continue;
                }
                let constrained = lanes
                    .iter()
                    .any(|l| requests.iter().any(|r| r.request_id == l.request_id && r.constrained));
                let has_stops = lanes.iter().any(|l| {
                    requests
                        .iter()
                        .any(|r| r.request_id == l.request_id && r.has_host_stops)
                });
                let rate = useful_value_rate(total_val, 0.0, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    prefill_row,
                    est_ns,
                    freshness,
                    total_val,
                    rate,
                    last_activity_ns,
                    true, // Mixed always drains outstanding frames.
                    constrained,
                    has_stops,
                    false,
                    padding,
                ));
            }
            ProgramKind::Vision
            | ProgramKind::StartupTuning
            | ProgramKind::SpeculativeDraft
            // `Encode` and `Diffusion*` are non-autoregressive programs handled outside the
            // autoregressive decode/prefill scheduler.
            | ProgramKind::Encode
            | ProgramKind::DiffusionEncode
            | ProgramKind::DiffusionDenoise
            | ProgramKind::DiffusionDecode
            | ProgramKind::PatchBegin
            | ProgramKind::PatchAccumulate
            | ProgramKind::PatchCommit
            | ProgramKind::Unspecified => {}
        }
    }

    if candidates.is_empty() {
        return None;
    }

    // 1. Dominance pruning: discard physical shapes strictly dominated by smaller capacities
    //    for the exact same kind, cohort, and logical work.
    prune_dominated_candidates(&mut candidates);

    // 2. Discovery candidates (unknown duration) win over determinate candidates;
    //    tie-break by highest expected useful value, more served requests, smaller padding.
    let mut discovery: Vec<&Candidate> = candidates
        .iter()
        .filter(|c| c.freshness == EstimateFreshness::Unknown)
        .collect();
    if !discovery.is_empty() {
        discovery.sort_by(|a, b| {
            b.raw_value
                .total_cmp(&a.raw_value)
                .then_with(|| b.plan.lanes.len().cmp(&a.plan.lanes.len()))
                .then_with(|| a.plan.total_padding.cmp(&b.plan.total_padding))
        });
        let mut winner = discovery[0].plan.clone();
        winner.reason = SelectionReason::Discovery;
        winner.requires_empty_window = true;
        return gate_on_inflight(winner, inflight_count);
    }

    // 3. Ordinary measured winner by useful-work-per-second rate.
    candidates.sort_by(|a, b| {
        b.raw_rate
            .total_cmp(&a.raw_rate)
            .then_with(|| a.plan.estimated_duration_ns.cmp(&b.plan.estimated_duration_ns))
            .then_with(|| b.plan.lanes.len().cmp(&a.plan.lanes.len()))
            .then_with(|| a.plan.total_padding.cmp(&b.plan.total_padding))
    });
    let ordinary_winner = &candidates[0];

    let unconstrained_decoder_count = decoders.iter().filter(|r| !r.constrained).count();

    // 4. Funded timing refresh (takes precedence over acceptance learning when full credit exists).
    // - Under Balanced with actively streaming decoders, never force a TimingRefresh on a huge
    //   Prefill bucket (> 100 ms) that would inject an ITL spike.
    // - When concurrency >= 4 and a full-width Decode/Speculative program is available and Fresh,
    //   defer stale low-batch programs (`lanes < max_fresh_decode_lanes`) until concurrency drops
    //   so TimingRefresh never drains `inflight == 2` to probe undersized buckets.
    if ledgers.can_refresh_timing() {
        let max_fresh_decode_lanes = candidates
            .iter()
            .filter(|c| {
                c.freshness == EstimateFreshness::Fresh
                    && !c.plan.constrained
                    && matches!(c.plan.kind, ProgramKind::Decode | ProgramKind::Speculative)
            })
            .map(|c| c.plan.lanes.len())
            .max()
            .unwrap_or(0);
        let defer_low_batch_refresh =
            unconstrained_decoder_count >= 4 && max_fresh_decode_lanes >= 4;

        let mut stale_alts: Vec<&Candidate> = candidates
            .iter()
            .skip(1)
            .filter(|c| {
                c.freshness == EstimateFreshness::Stale
                    && !(active_balanced_decoders
                        && matches!(
                            c.plan.kind,
                            ProgramKind::Prefill
                                | ProgramKind::TerminalPrefill
                                | ProgramKind::ScoredPrefill
                        )
                        && c.plan.estimated_duration_ns > 100_000_000)
                    && !(defer_low_batch_refresh
                        && !c.plan.constrained
                        && matches!(c.plan.kind, ProgramKind::Decode | ProgramKind::Speculative)
                        && c.plan.lanes.len() < max_fresh_decode_lanes)
            })
            .collect();
        if !stale_alts.is_empty() {
            stale_alts.sort_by(|a, b| {
                a.last_activity_ns
                    .cmp(&b.last_activity_ns)
                    .then_with(|| b.raw_rate.total_cmp(&a.raw_rate))
            });
            let mut probe = stale_alts[0].plan.clone();
            probe.reason = SelectionReason::TimingRefresh;
            probe.requires_empty_window = true;
            return gate_on_inflight(probe, inflight_count);
        }
    }

    // 5. Funded acceptance learning UCB probe (`#1241`).
    if policy.mtp_adaptive_verification
        && policy.mtp_draft_tokens != Some(0)
        && ledgers.can_probe_acceptance()
    {
        let ord_width_map: std::collections::HashMap<u64, usize> = ordinary_winner
            .plan
            .lanes
            .iter()
            .filter_map(|l| match l.phase {
                PlannedPhase::Decode { width } => Some((l.request_id, width)),
                _ => None,
            })
            .collect();
        let is_wakeup_probe = !ord_width_map.is_empty() && ord_width_map.values().all(|&w| w <= 1);

        // At C >= 8, prevent undersized speculative wakeup probes (`served < full_lanes`) from
        // interrupting full-batch `decode_b8/b16` unless expected system throughput strictly
        // exceeds full-batch decode throughput.
        let full_decode_gate = if is_wakeup_probe
            && unconstrained_decoder_count >= 8
            && ordinary_winner.plan.kind == ProgramKind::Decode
            && ordinary_winner.plan.lanes.len() >= 8
            && ordinary_winner.plan.estimated_duration_ns > 0
        {
            let full_lanes = ordinary_winner.plan.lanes.len();
            let full_ms = (ordinary_winner.plan.estimated_duration_ns as f64) / 1_000_000.0;
            Some((full_lanes, (full_lanes as f64) / full_ms))
        } else {
            None
        };
        let blocks_undersized = |served: usize, emp_toks: f64, est_ms: f64| -> bool {
            full_decode_gate.is_some_and(|(full_lanes, decode_tps)| {
                served < full_lanes && (emp_toks / est_ms) <= decode_tps
            })
        };

        let mut best_probe: Option<(ScheduledPlan, AcceptanceProbeScore)> = None;

        // 5a. Score existing measured speculative candidates beyond the ordinary winner.
        for cand in candidates.iter().skip(1) {
            if cand.plan.kind != ProgramKind::Speculative || cand.plan.estimated_duration_ns == 0 {
                continue;
            }
            let est_ms = (cand.plan.estimated_duration_ns as f64) / 1_000_000.0;
            let del_scale = delivery_scale(est_ms);
            let mut offers_deeper = false;
            let mut min_added_weight = f64::INFINITY;
            let mut optimistic_val = 0.0;
            let mut emp_total_toks = 0.0;

            for lane in &cand.plan.lanes {
                let PlannedPhase::Decode { width } = lane.phase else {
                    continue;
                };
                let Some(r) = requests.iter().find(|r| r.request_id == lane.request_id) else {
                    continue;
                };
                let ord_w = ord_width_map.get(&r.request_id).copied().unwrap_or(1);
                if width > ord_w && r.remaining_output_budget >= width {
                    offers_deeper = true;
                    for d in (ord_w.saturating_sub(1))..(width - 1) {
                        min_added_weight = min_added_weight.min(r.acceptance.weight(d));
                    }
                }
                emp_total_toks += r.acceptance.expected_output(
                    width,
                    policy.adaptive_verification_alpha,
                    r.remaining_output_budget.max(1),
                );
                let opt_toks = incremental_optimistic_expected_output(
                    &r.acceptance,
                    ord_w,
                    width,
                    policy.adaptive_verification_alpha,
                    r.remaining_output_budget.max(1),
                );
                let age_ms =
                    (now_ns.saturating_sub(r.service.last_published_ns) as f64) / 1_000_000.0;
                optimistic_val += opt_toks
                    * r.service
                        .output_token_price(policy.output_token_value, policy.token_fairness)
                    + r.service.delivery_price(policy.delivery_fairness) * del_scale
                    + policy.decode_age_price * sigma_decode * (age_ms + est_ms);
            }

            if !offers_deeper {
                continue;
            }
            if blocks_undersized(cand.plan.lanes.len(), emp_total_toks, est_ms) {
                continue;
            }
            let opt_rate =
                useful_value_rate(optimistic_val, 0.0, est_ms, total_active_age_coeff);
            if opt_rate <= ordinary_winner.raw_rate {
                continue;
            }
            let score = AcceptanceProbeScore {
                optimistic_value_rate: opt_rate,
                is_wakeup_probe,
                improvement_per_ms: (opt_rate - ordinary_winner.raw_rate) / est_ms.max(1e-6),
                min_added_weight,
                duration_ms: est_ms,
                packed_tokens: cand.plan.cost_key.packed_token_capacity,
            };
            if best_probe
                .as_ref()
                .map(|(_, bs)| score.is_better_than(bs))
                .unwrap_or(true)
            {
                best_probe = Some((cand.plan.clone(), score));
            }
        }

        // 5b. Width-1 wakeup probes (`#1241`): also evaluate measured speculative catalog shapes
        //     at optimistic probe widths so requests whose empirical mean dropped to 0 can wake up,
        //     ranking candidates by optimistic `ValueRate` instead of picking min capacity, and
        //     selecting the highest-value / highest-acceptance decoders rather than slot order.
        if is_wakeup_probe {
            let eligible_decoders: Vec<&RunnableRequestView> = decoders
                .iter()
                .copied()
                .filter(|r| !r.constrained && !r.has_host_stops && r.remaining_output_budget > 1)
                .collect();
            if !eligible_decoders.is_empty() {
                for prog in catalog {
                    if prog.kind != ProgramKind::Speculative {
                        continue;
                    }
                    let est_ns = costs
                        .get(&prog.cost_key)
                        .map(|e| e.estimated_duration_ns)
                        .unwrap_or(0);
                    if est_ns == 0 {
                        continue;
                    }
                    let est_ms = (est_ns as f64) / 1_000_000.0;
                    let del_scale = delivery_scale(est_ms);
                    let b = (prog.contract.batch_capacity as usize).max(1);
                    let w = (prog.contract.token_capacity as usize).max(1);
                    let contract_d = prog
                        .contract
                        .draft_tokens
                        .unwrap_or_else(|| {
                            prog.contract
                                .verify_tokens
                                .unwrap_or(1)
                                .saturating_sub(1)
                        }) as usize;
                    let d = match policy.mtp_draft_tokens {
                        Some(cap) => contract_d.min(cap),
                        None => contract_d,
                    };
                    let verify_cap = prog
                        .contract
                        .verify_tokens
                        .map(|v| v as usize)
                        .unwrap_or(contract_d + 1)
                        .max(1);
                    let max_w = (d + 1).min(w.max(verify_cap));
                    if max_w <= 1 {
                        continue;
                    }
                    let p = if prog.contract.packed_token_capacity > 0 {
                        prog.contract.packed_token_capacity as usize
                    } else {
                        b * max_w
                    };
                    let served = eligible_decoders.len().min(b).min(p);
                    if served == 0 {
                        continue;
                    }
                    // Rank eligible decoders by highest empirical expected value & acceptance
                    // (tie-breaking by optimistic expected output, then deterministic slot order)
                    // rather than arbitrary `BTreeMap` slot iteration order.
                    let mut ranked_decoders: Vec<(&RunnableRequestView, f64, f64, f64)> =
                        eligible_decoders
                            .iter()
                            .map(|&r| {
                                let target_w = max_w.min(r.remaining_output_budget.max(1));
                                let emp_toks = r.acceptance.expected_output(
                                    target_w,
                                    policy.adaptive_verification_alpha,
                                    r.remaining_output_budget.max(1),
                                );
                                let opt_toks = optimistic_expected_output(
                                    &r.acceptance,
                                    target_w,
                                    policy.adaptive_verification_alpha,
                                    r.remaining_output_budget.max(1),
                                );
                                let age_ms =
                                    (now_ns.saturating_sub(r.service.last_published_ns) as f64)
                                        / 1_000_000.0;
                                let emp_val = emp_toks
                                    * r.service.output_token_price(
                                        policy.output_token_value,
                                        policy.token_fairness,
                                    )
                                    + r.service.delivery_price(policy.delivery_fairness) * del_scale
                                    + policy.decode_age_price * sigma_decode * (age_ms + est_ms);
                                (r, emp_val, emp_toks, opt_toks)
                            })
                            .collect();
                    ranked_decoders.sort_by(|a, b| {
                        b.1.total_cmp(&a.1)
                            .then_with(|| b.2.total_cmp(&a.2))
                            .then_with(|| b.3.total_cmp(&a.3))
                            .then_with(|| a.0.slot.cmp(&b.0.slot))
                    });

                    let mut used_rows = served;
                    let mut widths = vec![1usize; served];
                    for i in 0..served {
                        let r = ranked_decoders[i].0;
                        let target_w = max_w.min(r.remaining_output_budget);
                        let extra = target_w.saturating_sub(1).min(p.saturating_sub(used_rows));
                        widths[i] += extra;
                        used_rows += extra;
                    }
                    let mut offers_deeper = false;
                    let mut min_added_weight = f64::INFINITY;
                    let mut optimistic_val = 0.0;
                    let mut emp_total_toks = 0.0;
                    let mut lanes = Vec::with_capacity(served);
                    for i in 0..served {
                        let r = ranked_decoders[i].0;
                        let width = widths[i];
                        if width > 1 {
                            offers_deeper = true;
                            for depth in 0..(width - 1) {
                                min_added_weight = min_added_weight.min(r.acceptance.weight(depth));
                            }
                        }
                        emp_total_toks += r.acceptance.expected_output(
                            width,
                            policy.adaptive_verification_alpha,
                            r.remaining_output_budget.max(1),
                        );
                        let opt_toks = optimistic_expected_output(
                            &r.acceptance,
                            width,
                            policy.adaptive_verification_alpha,
                            r.remaining_output_budget.max(1),
                        );
                        let age_ms = (now_ns.saturating_sub(r.service.last_published_ns) as f64)
                            / 1_000_000.0;
                        optimistic_val += opt_toks
                            * r.service.output_token_price(
                                policy.output_token_value,
                                policy.token_fairness,
                            )
                            + r.service.delivery_price(policy.delivery_fairness) * del_scale
                            + policy.decode_age_price * sigma_decode * (age_ms + est_ms);
                        lanes.push(PlannedLane {
                            request_id: r.request_id,
                            slot: r.slot,
                            generation: r.generation,
                            phase: PlannedPhase::Decode { width },
                            expected_tokens: width as u32,
                        });
                    }
                    if !offers_deeper {
                        continue;
                    }
                    if blocks_undersized(served, emp_total_toks, est_ms) {
                        continue;
                    }
                    let opt_rate =
                        useful_value_rate(optimistic_val, 0.0, est_ms, total_active_age_coeff);
                    if opt_rate <= ordinary_winner.raw_rate {
                        continue;
                    }
                    let score = AcceptanceProbeScore {
                        optimistic_value_rate: opt_rate,
                        is_wakeup_probe: true,
                        improvement_per_ms: (opt_rate - ordinary_winner.raw_rate)
                            / est_ms.max(1e-6),
                        min_added_weight,
                        duration_ms: est_ms,
                        packed_tokens: prog.cost_key.packed_token_capacity,
                    };
                    if best_probe
                        .as_ref()
                        .map(|(_, bs)| score.is_better_than(bs))
                        .unwrap_or(true)
                    {
                        let freshness = costs.freshness(&prog.cost_key, now_ns);
                        let last_activity = costs
                            .get(&prog.cost_key)
                            .map(|e| e.last_activity_ns())
                            .unwrap_or(0);
                        let cand = make_candidate(
                            prog,
                            lanes,
                            -1,
                            est_ns,
                            freshness,
                            optimistic_val,
                            opt_rate,
                            last_activity,
                            true,
                            false,
                            false,
                            false,
                            p.saturating_sub(used_rows) as u64,
                        );
                        best_probe = Some((cand.plan, score));
                    }
                }
            }
        }

        if let Some((mut probe, _)) = best_probe {
            let ord_est_ns = ordinary_winner.plan.estimated_duration_ns;
            let ord_emp_toks: f64 = ordinary_winner
                .plan
                .lanes
                .iter()
                .map(|l| match l.phase {
                    PlannedPhase::Decode { width } => requests
                        .iter()
                        .find(|r| r.request_id == l.request_id)
                        .map(|r| {
                            r.acceptance.expected_output(
                                width,
                                policy.adaptive_verification_alpha,
                                r.remaining_output_budget.max(1),
                            )
                        })
                        .unwrap_or(1.0),
                    _ => 0.0,
                })
                .sum();
            probe.displaced_tokens_per_ns = if ord_est_ns > 0 && ord_emp_toks > 0.0 {
                ord_emp_toks / (ord_est_ns as f64)
            } else {
                0.0
            };
            probe.reason = SelectionReason::AcceptanceLearning;
            probe.requires_empty_window = true;
            return gate_on_inflight(probe, inflight_count);
        }
    }

    gate_on_inflight(ordinary_winner.plan.clone(), inflight_count)
}

/// Feedback-dependent winners suspend queueing until outstanding frames drain, rather than
/// letting lower-value queueable work displace them (`scheduling-runtime-design.md`).
fn gate_on_inflight(plan: ScheduledPlan, inflight_count: usize) -> Option<ScheduledPlan> {
    if plan.requires_empty_window && inflight_count > 0 {
        None
    } else if inflight_count >= 2 {
        None
    } else {
        Some(plan)
    }
}

#[allow(clippy::too_many_arguments)]
fn make_candidate(
    prog: &CatalogProgram,
    lanes: Vec<PlannedLane>,
    prefill_row: i32,
    estimated_duration_ns: u64,
    freshness: EstimateFreshness,
    raw_value: f64,
    raw_rate: f64,
    last_activity_ns: u64,
    requires_empty_window: bool,
    constrained: bool,
    has_host_stops: bool,
    has_host_pending_tokens: bool,
    total_padding: u64,
) -> Candidate {
    let (scaled, log_scale) = normalize_value_scale(raw_rate);
    Candidate {
        plan: ScheduledPlan {
            program_index: prog.program_index,
            program_name: prog.name.clone(),
            kind: prog.kind,
            cost_key: prog.cost_key,
            lanes,
            prefill_row,
            estimated_duration_ns,
            reason: SelectionReason::Ordinary,
            requires_empty_window: requires_empty_window
                || freshness != EstimateFreshness::Fresh,
            constrained,
            has_host_stops,
            has_host_pending_tokens,
            selection_value_rate: scaled,
            selection_log_scale: log_scale,
            total_padding,
            displaced_tokens_per_ns: 0.0,
        },
        freshness,
        raw_value,
        raw_rate,
        last_activity_ns,
    }
}

/// Remove candidates strictly dominated by a smaller physical shape executing the identical
/// kind, request cohort, logical per-lane work, and proposal depth.
fn prune_dominated_candidates(candidates: &mut Vec<Candidate>) {
    let mut keep = vec![true; candidates.len()];
    for i in 0..candidates.len() {
        for j in 0..candidates.len() {
            if i == j || !keep[j] {
                continue;
            }
            let a = &candidates[i].plan;
            let b = &candidates[j].plan;
            if a.kind != b.kind
                || a.prefill_row != b.prefill_row
                || a.lanes != b.lanes
            {
                continue;
            }
            let ka = &a.cost_key;
            let kb = &b.cost_key;
            let all_ge = ka.batch_capacity >= kb.batch_capacity
                && ka.token_capacity >= kb.token_capacity
                && ka.prefill_capacity >= kb.prefill_capacity
                && ka.packed_token_capacity >= kb.packed_token_capacity
                && ka.draft_tokens >= kb.draft_tokens;
            let any_gt = ka.batch_capacity > kb.batch_capacity
                || ka.token_capacity > kb.token_capacity
                || ka.prefill_capacity > kb.prefill_capacity
                || ka.packed_token_capacity > kb.packed_token_capacity
                || ka.draft_tokens > kb.draft_tokens;
            if all_ge && any_gt {
                keep[i] = false;
                break;
            }
        }
    }
    let mut idx = 0usize;
    candidates.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::speculation::PopulationPrior;

    fn make_prog(
        idx: usize,
        name: &str,
        kind: ProgramKind,
        draft: Option<u32>,
        verify: Option<u32>,
    ) -> CatalogProgram {
        let contract = GraphContract {
            name: name.to_string(),
            kind: kind as i32,
            batch_capacity: 1,
            token_capacity: verify.unwrap_or(1) as u64,
            prefill_capacity: 0,
            draft_tokens: draft,
            verify_tokens: verify,
            packed_token_capacity: verify.unwrap_or(1) as u64,
            state_rows_per_request: 1,
            inputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: String::new(),
        };
        let cost_key = GraphCostKey::from_contract(&contract);
        CatalogProgram {
            program_index: idx,
            name: name.to_string(),
            kind,
            contract,
            cost_key,
        }
    }

    fn make_decoder(acceptance: AcceptanceProfile) -> RunnableRequestView {
        RunnableRequestView {
            index: 0,
            request_id: 1,
            slot: 1,
            generation: 1,
            needs_init: false,
            needs_restore: false,
            needs_resume: false,
            needs_terminal_snapshot: false,
            terminal_since_ns: 0,
            consumed_tokens: 0,
            remaining_prompt_tokens: 0,
            next_checkpoint_target: None,
            remaining_output_budget: 64,
            constrained: false,
            has_host_stops: false,
            has_host_pending_tokens: false,
            service: RequestServiceState::new(0),
            acceptance,
        }
    }

    #[test]
    fn speculative_runtime_controls_disable_cap_and_disable_adaptive_fallback() {
        let decode_p = make_prog(0, "decode_b1", ProgramKind::Decode, None, None);
        let spec_p = make_prog(1, "spec_dflash2", ProgramKind::Speculative, Some(7), Some(8));
        let catalog = vec![decode_p.clone(), spec_p.clone()];

        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        costs.register(decode_p.cost_key);
        costs.register(spec_p.cost_key);
        // Decode = 10 ms, Spec = 15 ms (so spec wins if expected_output > 1.5, loses if ~1.0).
        costs.observe(decode_p.cost_key, 10_000_000, 0, 1_000);
        costs.observe(spec_p.cost_key, 15_000_000, 0, 1_000);
        let ledgers = RefreshLedgers::new();

        // Strong acceptance profile (all 7 drafts accepted).
        let mut pop_good = PopulationPrior::new();
        for _ in 0..32 {
            for d in 0..7 {
                pop_good.observe(d, 1.0);
            }
        }
        let req_good = vec![make_decoder(AcceptanceProfile::from_population(&pop_good))];

        // 1. Default policy picks speculative at full width 8 (1 + 7 drafts).
        let plan_default = select_plan(
            &catalog,
            &req_good,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_default.kind, ProgramKind::Speculative);
        assert_eq!(plan_default.lanes[0].phase, PlannedPhase::Decode { width: 8 });

        // 2. mtp_draft_tokens = Some(0) completely disables speculation -> forces decode_b1!
        let policy_off = PolicyConfig::balanced().with_overrides(None, None, None, Some(0), None, None, None);
        let plan_off = select_plan(&catalog, &req_good, &costs, &ledgers, &policy_off, 2_000, 0)
            .unwrap();
        assert_eq!(plan_off.kind, ProgramKind::Decode);
        assert_eq!(plan_off.program_name, "decode_b1");

        // 3. mtp_draft_tokens = Some(2) caps active draft width to 2 (width = 3).
        let policy_cap = PolicyConfig::balanced().with_overrides(None, None, None, Some(2), None, None, None);
        let plan_cap = select_plan(&catalog, &req_good, &costs, &ledgers, &policy_cap, 2_000, 0)
            .unwrap();
        assert_eq!(plan_cap.kind, ProgramKind::Speculative);
        assert_eq!(plan_cap.lanes[0].phase, PlannedPhase::Decode { width: 3 });

        // 4. Poor acceptance profile (~0.0) on an active request: adaptive mode falls back to
        //    decode_b1, while `--no-mtp-adaptive-verification` keeps the speculative program active!
        //    Meanwhile, a fresh request initialized from a poisoned population prior still probes
        //    speculation first via the optimistic probe floor (`0.75^(d+1)`).
        let mut pop_bad = PopulationPrior::new();
        let mut req_profile_bad = AcceptanceProfile::from_population(&pop_bad);
        for _ in 0..16 {
            req_profile_bad.observe_binary(7, 0, false, &mut pop_bad);
        }
        let fresh_from_bad_pop = vec![make_decoder(AcceptanceProfile::from_population(&pop_bad))];
        let plan_fresh_probe = select_plan(
            &catalog,
            &fresh_from_bad_pop,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_fresh_probe.kind, ProgramKind::Speculative);

        let req_bad = vec![make_decoder(req_profile_bad)];
        let plan_adaptive_fallback = select_plan(
            &catalog,
            &req_bad,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_adaptive_fallback.kind, ProgramKind::Decode);

        let policy_no_adapt =
            PolicyConfig::balanced().with_overrides(None, None, None, None, Some(false), None, None);
        let plan_forced = select_plan(
            &catalog,
            &req_bad,
            &costs,
            &ledgers,
            &policy_no_adapt,
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_forced.kind, ProgramKind::Speculative);
        assert_eq!(plan_forced.lanes[0].phase, PlannedPhase::Decode { width: 8 });
    }

    fn make_prefill_prog(idx: usize, name: &str, kind: ProgramKind, cap: u64) -> CatalogProgram {
        let contract = GraphContract {
            name: name.to_string(),
            kind: kind as i32,
            batch_capacity: 1,
            token_capacity: cap,
            prefill_capacity: cap,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: cap,
            state_rows_per_request: 1,
            inputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: String::new(),
        };
        let cost_key = GraphCostKey::from_contract(&contract);
        CatalogProgram {
            program_index: idx,
            name: name.to_string(),
            kind,
            contract,
            cost_key,
        }
    }

    #[test]
    fn best_fit_multi_bucket_prefill_and_checkpoint_target_pausing() {
        let catalog = vec![
            make_prefill_prog(0, "prefill_32", ProgramKind::Prefill, 32),
            make_prefill_prog(1, "prefill_128", ProgramKind::Prefill, 128),
            make_prefill_prog(2, "prefill_512", ProgramKind::Prefill, 512),
            make_prefill_prog(3, "prefill_2048", ProgramKind::Prefill, 2048),
            make_prefill_prog(4, "terminal_32", ProgramKind::TerminalPrefill, 32),
            make_prefill_prog(5, "terminal_128", ProgramKind::TerminalPrefill, 128),
            make_prefill_prog(6, "terminal_512", ProgramKind::TerminalPrefill, 512),
            make_prefill_prog(7, "terminal_2048", ProgramKind::TerminalPrefill, 2048),
        ];
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for (i, p) in catalog.iter().enumerate() {
            costs.register(p.cost_key);
            costs.observe(p.cost_key, ((i + 1) as u64) * 1_000_000, 0, 1_000);
        }
        let ledgers = RefreshLedgers::new();
        let pop = PopulationPrior::new();
        let make_prefiller = |consumed: usize, remaining: usize, target: Option<usize>| {
            vec![RunnableRequestView {
                index: 0,
                request_id: 1,
                slot: 1,
                generation: 1,
                needs_init: false,
                needs_restore: false,
                needs_resume: false,
                needs_terminal_snapshot: false,
                terminal_since_ns: 0,
                consumed_tokens: consumed,
                remaining_prompt_tokens: remaining,
                next_checkpoint_target: target,
                remaining_output_budget: 64,
                constrained: false,
                has_host_stops: false,
                has_host_pending_tokens: false,
                service: RequestServiceState::new(0),
                acceptance: AcceptanceProfile::from_population(&pop),
            }]
        };

        // 1. TerminalPrefill best-fit buckets (no pending checkpoint target):
        //    20 -> terminal_32, 100 -> terminal_128, 400 -> terminal_512, 1500 -> terminal_2048.
        for (rem, expected_name) in [
            (20, "terminal_32"),
            (32, "terminal_32"),
            (33, "terminal_128"),
            (100, "terminal_128"),
            (400, "terminal_512"),
            (1500, "terminal_2048"),
        ] {
            let plan = select_plan(
                &catalog,
                &make_prefiller(0, rem, None),
                &costs,
                &ledgers,
                &PolicyConfig::balanced(),
                2_000,
                0,
            )
            .unwrap();
            assert_eq!(plan.kind, ProgramKind::TerminalPrefill);
            assert_eq!(plan.program_name, expected_name, "rem={rem}");
            assert_eq!(
                plan.lanes[0].phase,
                PlannedPhase::Prefill {
                    tokens: rem,
                    terminal: true
                }
            );
        }

        // 2. Prompt larger than max bucket (3000 > 2048) -> picks largest Prefill bucket (2048).
        let plan_big = select_plan(
            &catalog,
            &make_prefiller(0, 3000, Some(2944)),
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_big.kind, ProgramKind::Prefill);
        assert_eq!(plan_big.program_name, "prefill_2048");
        assert_eq!(
            plan_big.lanes[0].phase,
            PlannedPhase::Prefill {
                tokens: 2048,
                terminal: false
            }
        );

        // 3. Checkpoint target pause: 80 tokens remaining, target at 64 (consumed=0) ->
        //    MUST pick Prefill (prefill_128 with take=64), NOT TerminalPrefill!
        let plan_pause = select_plan(
            &catalog,
            &make_prefiller(0, 80, Some(64)),
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_pause.kind, ProgramKind::Prefill);
        assert_eq!(plan_pause.program_name, "prefill_128");
        assert_eq!(
            plan_pause.lanes[0].phase,
            PlannedPhase::Prefill {
                tokens: 64,
                terminal: false
            }
        );
        // All Prefill chunks stay at inflight == 1 (macOS GPU watchdog safety).
        assert!(plan_pause.requires_empty_window);
    }

    #[test]
    fn watchdog_cold_start_ramps_via_2048_then_unlocks_8192_on_fast_gpu_and_blocks_8192_on_slow_gpu() {
        let catalog = vec![
            make_prefill_prog(0, "prefill_512", ProgramKind::Prefill, 512),
            make_prefill_prog(1, "prefill_2048", ProgramKind::Prefill, 2048),
            make_prefill_prog(2, "prefill_4096", ProgramKind::Prefill, 4096),
            make_prefill_prog(3, "prefill_8192", ProgramKind::Prefill, 8192),
        ];
        let ledgers = RefreshLedgers::new();
        let pop = PopulationPrior::new();
        let req = vec![RunnableRequestView {
            index: 0,
            request_id: 1,
            slot: 1,
            generation: 1,
            needs_init: false,
            needs_restore: false,
            needs_resume: false,
            needs_terminal_snapshot: false,
            terminal_since_ns: 0,
            consumed_tokens: 0,
            remaining_prompt_tokens: 8252,
            next_checkpoint_target: None,
            remaining_output_budget: 64,
            constrained: false,
            has_host_stops: false,
            has_host_pending_tokens: false,
            service: RequestServiceState::new(0),
            acceptance: AcceptanceProfile::from_population(&pop),
        }];
        let key_2048 = catalog[1].cost_key;
        let key_4096 = catalog[2].cost_key;
        let now_ns = 2_000;
        let select = |costs: &CostCatalog, policy: PolicyConfig| {
            select_plan(&catalog, &req, costs, &ledgers, &policy, now_ns, 0).unwrap()
        };

        // Cold start: no prefill timings observed yet -> ramp through the 2048 cold-start cap.
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for p in &catalog {
            costs.register(p.cost_key);
        }
        for preset in [PolicyPreset::Balanced, PolicyPreset::Throughput] {
            let plan = select(&costs, PolicyConfig::for_preset(preset));
            assert_eq!(plan.program_name, "prefill_2048", "preset={preset:?}");
            assert_eq!(
                plan.lanes[0].phase,
                PlannedPhase::Prefill {
                    tokens: 2048,
                    terminal: false
                }
            );
        }

        // Fast GPU: prefill_2048 observed at 550 ms (0.27 ms/tok) -> 8192 extrap ~2,525 ms <= 3,200 ms.
        let mut fast = costs.clone();
        fast.seed_estimate(key_2048, 550_000_000, now_ns);
        for preset in [PolicyPreset::Balanced, PolicyPreset::Throughput] {
            let plan = select(&fast, PolicyConfig::for_preset(preset));
            assert_eq!(plan.program_name, "prefill_8192", "preset={preset:?}");
            assert_eq!(
                plan.lanes[0].phase,
                PlannedPhase::Prefill {
                    tokens: 8192,
                    terminal: false
                }
            );
        }

        // Slower GPU: prefill_2048 observed at 1,450 ms (0.71 ms/tok) -> 4096 extrap ~3,335 ms > 3,200 ms.
        let mut slow = costs.clone();
        slow.seed_estimate(key_2048, 1_450_000_000, now_ns);
        for preset in [PolicyPreset::Balanced, PolicyPreset::Throughput] {
            let plan = select(&slow, PolicyConfig::for_preset(preset));
            assert_eq!(plan.program_name, "prefill_2048", "preset={preset:?}");
            assert_eq!(
                plan.lanes[0].phase,
                PlannedPhase::Prefill {
                    tokens: 2048,
                    terminal: false
                }
            );
        }

        // Deep-context step-down: prefill_4096 observed at 3,600 ms > 3,200 ms -> steps back to 2048.
        let mut deep = fast.clone();
        deep.seed_estimate(key_4096, 3_600_000_000, now_ns);
        for preset in [PolicyPreset::Balanced, PolicyPreset::Throughput] {
            let plan = select(&deep, PolicyConfig::for_preset(preset));
            assert_eq!(plan.program_name, "prefill_2048", "preset={preset:?}");
        }
    }

    #[test]
    fn watchdog_estimate_scales_partial_fill_to_full_bucket_capacity() {
        let catalog = vec![
            make_prefill_prog(0, "prefill_512", ProgramKind::Prefill, 512),
            make_prefill_prog(1, "prefill_2048", ProgramKind::Prefill, 2048),
            make_prefill_prog(2, "prefill_8192", ProgramKind::Prefill, 8192),
        ];
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for p in &catalog {
            costs.register(p.cost_key);
        }
        let now_ns = 2_000;
        // Observe the 2048 bucket only on a partial 500-token fill taking 400 ms.
        costs.observe_with_fill(catalog[1].cost_key, 400_000_000, 0, 500, now_ns);
        let scaled_ms = costs
            .estimated_prefill_ms(&catalog[1].cost_key, 2048, now_ns)
            .unwrap();
        assert!(
            (scaled_ms - 1_638.4).abs() < 1.0,
            "partial 500-tok/400ms fill must scale to 2048 full-bucket ms, got {scaled_ms}"
        );
        // 0.80 ms/tok * 8192 * 1.15 = ~7,537 ms > 3,200 ms ceiling -> 8192 must be blocked.
        assert_eq!(
            watchdog_max_prefill_cap(&catalog, &costs, now_ns),
            Some(2048)
        );
        // Sanity: raw unscaled 400 ms / 2048 tok would have extrapolated 8192 to ~1,840 ms <= 3,200 ms.
        let raw_unscaled_8192_ms = (400.0 / 2048.0) * 8192.0 * 1.15;
        assert!(raw_unscaled_8192_ms <= WATCHDOG_PREFILL_CEILING_MS);
    }

    #[test]
    fn watchdog_guards_scored_prefill_bucket_in_catalog() {
        let catalog = vec![
            make_prefill_prog(0, "prefill_512", ProgramKind::Prefill, 512),
            make_prefill_prog(1, "scored_prefill_8192", ProgramKind::ScoredPrefill, 8192),
        ];
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for p in &catalog {
            costs.register(p.cost_key);
        }
        let now_ns = 2_000;
        // Cold start: ScoredPrefill participates in watchdog accounting, capping 8192 at 2048.
        assert_eq!(
            watchdog_max_prefill_cap(&catalog, &costs, now_ns),
            Some(2048)
        );

        let ledgers = RefreshLedgers::new();
        let pop = PopulationPrior::new();
        let req = vec![RunnableRequestView {
            index: 0,
            request_id: 1,
            slot: 1,
            generation: 1,
            needs_init: false,
            needs_restore: false,
            needs_resume: false,
            needs_terminal_snapshot: false,
            terminal_since_ns: 0,
            consumed_tokens: 0,
            remaining_prompt_tokens: 9000,
            next_checkpoint_target: None,
            remaining_output_budget: 64,
            constrained: false,
            has_host_stops: false,
            has_host_pending_tokens: false,
            service: RequestServiceState::new(0),
            acceptance: AcceptanceProfile::from_population(&pop),
        }];
        let plan = select_plan(
            &catalog,
            &req,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            now_ns,
            0,
        )
        .unwrap();
        // 8192 ScoredPrefill must be skipped; only the 512 Prefill bucket may run.
        assert_eq!(plan.kind, ProgramKind::Prefill);
        assert_eq!(plan.program_name, "prefill_512");
    }

    #[test]
    fn constrained_decoders_are_strictly_isolated_into_single_lane_batches() {
        let mut decode_b4 = make_prog(0, "decode_b4", ProgramKind::Decode, None, None);
        decode_b4.contract.batch_capacity = 4;
        decode_b4.cost_key = GraphCostKey::from_contract(&decode_b4.contract);
        let catalog = vec![decode_b4.clone()];
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        costs.register(decode_b4.cost_key);
        costs.observe(decode_b4.cost_key, 10_000_000, 0, 1_000);
        let ledgers = RefreshLedgers::new();
        let pop = PopulationPrior::new();

        // 1 constrained decoder with higher urgency + 2 unconstrained decoders.
        let mut r_const = make_decoder(AcceptanceProfile::from_population(&pop));
        r_const.index = 0;
        r_const.request_id = 10;
        r_const.slot = 1;
        r_const.constrained = true;

        let mut r_free1 = make_decoder(AcceptanceProfile::from_population(&pop));
        r_free1.index = 1;
        r_free1.request_id = 11;
        r_free1.slot = 2;

        let mut r_free2 = make_decoder(AcceptanceProfile::from_population(&pop));
        r_free2.index = 2;
        r_free2.request_id = 12;
        r_free2.slot = 3;

        // With 2 unconstrained vs 1 constrained: unconstrained batch wins and NEVER contains r_const.
        let plan_u = select_plan(
            &catalog,
            &[r_const.clone(), r_free1.clone(), r_free2.clone()],
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert!(!plan_u.constrained);
        assert_eq!(plan_u.lanes.len(), 2);
        assert!(plan_u.lanes.iter().all(|l| l.request_id != 10));

        // With 2 constrained decoders only: MUST pick exactly 1 constrained lane (never mix!).
        let mut r_const2 = r_const.clone();
        r_const2.index = 1;
        r_const2.request_id = 20;
        r_const2.slot = 2;
        let plan_c = select_plan(
            &catalog,
            &[r_const, r_const2],
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert!(plan_c.constrained);
        assert_eq!(plan_c.lanes.len(), 1);
        assert!(plan_c.requires_empty_window);
    }

    #[test]
    fn mixed_option_a_constructs_identical_decode_widths_to_scored_widths() {
        let contract = GraphContract {
            name: "mixed_b2_w4".to_string(),
            kind: ProgramKind::Mixed as i32,
            batch_capacity: 2,
            token_capacity: 4,
            prefill_capacity: 16,
            draft_tokens: Some(3),
            verify_tokens: Some(4),
            packed_token_capacity: 8,
            state_rows_per_request: 1,
            inputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: String::new(),
        };
        let mixed_p = CatalogProgram {
            program_index: 0,
            name: contract.name.clone(),
            kind: ProgramKind::Mixed,
            cost_key: GraphCostKey::from_contract(&contract),
            contract,
        };
        let catalog = vec![mixed_p.clone()];
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        costs.register(mixed_p.cost_key);
        costs.observe(mixed_p.cost_key, 10_000_000, 0, 1_000);
        let ledgers = RefreshLedgers::new();
        let pop = PopulationPrior::new();
        let req = vec![make_decoder(AcceptanceProfile::from_population(&pop))];
        let plan = select_plan(
            &catalog,
            &req,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan.kind, ProgramKind::Mixed);
        assert_eq!(plan.prefill_row, -1);
        assert_eq!(plan.lanes[0].phase, PlannedPhase::Decode { width: 4 });
        assert_eq!(plan.lanes[0].expected_tokens, 4);
    }

    #[test]
    fn width1_wakeup_probe_ranks_by_optimistic_value_rate_not_min_capacity() {
        let decode_p = make_prog(0, "decode_b1", ProgramKind::Decode, None, None);
        let spec_d1 = make_prog(1, "spec_d1", ProgramKind::Speculative, Some(1), Some(2));
        let spec_d5 = make_prog(2, "spec_d5", ProgramKind::Speculative, Some(5), Some(6));
        let catalog = vec![decode_p.clone(), spec_d1.clone(), spec_d5.clone()];

        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        costs.register(decode_p.cost_key);
        costs.register(spec_d1.cost_key);
        costs.register(spec_d5.cost_key);
        // decode=10ms, spec_d1=13ms, spec_d5=15ms.
        // With 10 rejections at depth 0, empirical mean ~0.12 so decode_b1 wins Ordinary (0.100 vs 0.086),
        // while optimistic UCB at depth 0 is ~0.48 -> opt_exp(d5) ~= 1 + 5*0.48 = 3.4 / 15ms = 0.227
        // >> opt_exp(d1) ~= 1.48 / 13ms = 0.114 > 0.100!
        costs.observe(decode_p.cost_key, 10_000_000, 0, 1_000);
        costs.observe(spec_d1.cost_key, 13_000_000, 0, 1_000);
        costs.observe(spec_d5.cost_key, 15_000_000, 0, 1_000);

        // Give acceptance ledger full credit (and timing ledger full credit too -> H3!).
        let mut ledgers = RefreshLedgers::new();
        ledgers.record_ordinary(3_000_000_000, 3_000_000_000);

        let mut pop = PopulationPrior::new();
        let mut prof = AcceptanceProfile::from_population(&pop);
        for _ in 0..10 {
            prof.observe_binary(5, 0, false, &mut pop);
        }
        let req = vec![make_decoder(prof)];

        let plan = select_plan(
            &catalog,
            &req,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan.reason, SelectionReason::AcceptanceLearning);
        assert_eq!(
            plan.program_name, "spec_d5",
            "wakeup probe must select higher optimistic ValueRate spec_d5 over min-capacity spec_d1"
        );
    }

    #[test]
    fn program_binds_host_decode_sync_distinguishes_gpu_propagated_vs_host_token_contracts() {
        use superalloy_ingot::proto::{InputIndexing, ValueBinding};

        let binding = |source: ValueSource| ValueBinding {
            allocation_id: 1,
            byte_offset: 0,
            source: source as i32,
            indexing: InputIndexing::SubmissionRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        };

        // 1. Decode with PromptPosition + ConsumedTokens (GPU-propagated next token): pipelineable!
        let mut dec_gpu_tok = make_prog(0, "decode_b1", ProgramKind::Decode, None, None);
        dec_gpu_tok.contract.inputs = vec![
            binding(ValueSource::RequestSlot),
            binding(ValueSource::PromptPosition),
            binding(ValueSource::ConsumedTokens),
        ];
        assert!(!program_binds_host_decode_sync(&dec_gpu_tok.contract));

        // 2. Decode with PendingToken, PromptToken, EmbeddingRows, or EmbeddingScales: requires host sync!
        let mut dec_host_pending = dec_gpu_tok.clone();
        dec_host_pending
            .contract
            .inputs
            .push(binding(ValueSource::PendingToken));
        assert!(program_binds_host_decode_sync(&dec_host_pending.contract));

        for src in [
            ValueSource::PromptToken,
            ValueSource::EmbeddingRows,
            ValueSource::EmbeddingScales,
        ] {
            let mut dec_host = dec_gpu_tok.clone();
            dec_host.contract.inputs.push(binding(src));
            assert!(
                program_binds_host_decode_sync(&dec_host.contract),
                "Decode binding {src:?} must force inflight == 1"
            );
        }

        // 3. Speculative with SpeculativePrefixLimit only (GPU-propagated token+pos): pipelineable!
        let mut spec_gpu = make_prog(1, "spec_d3", ProgramKind::Speculative, Some(3), Some(4));
        spec_gpu.contract.inputs = vec![
            binding(ValueSource::RequestSlot),
            binding(ValueSource::SpeculativePrefixLimit),
        ];
        assert!(!program_binds_host_decode_sync(&spec_gpu.contract));

        // 4. Speculative with PendingToken, PromptPosition, ConsumedTokens, or Embedding*: requires host sync!
        for src in [
            ValueSource::PendingToken,
            ValueSource::PromptToken,
            ValueSource::PromptPosition,
            ValueSource::ConsumedTokens,
            ValueSource::EmbeddingRows,
            ValueSource::EmbeddingScales,
        ] {
            let mut spec_host = spec_gpu.clone();
            spec_host.contract.inputs.push(binding(src));
            assert!(
                program_binds_host_decode_sync(&spec_host.contract),
                "Speculative binding {src:?} must force inflight == 1"
            );
        }

        // 5. Verify select_plan honors inflight_count == 1 accordingly.
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        costs.register(dec_gpu_tok.cost_key);
        costs.observe(dec_gpu_tok.cost_key, 5_000_000, 0, 1_000);
        let ledgers = RefreshLedgers::new();
        let pop = PopulationPrior::new();
        let req = vec![make_decoder(AcceptanceProfile::from_population(&pop))];

        let p_gpu = select_plan(
            &[dec_gpu_tok],
            &req,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            1, // already 1 frame in flight!
        );
        assert!(p_gpu.is_some(), "GPU-propagated Decode must allow inflight == 2");
        assert!(!p_gpu.unwrap().requires_empty_window);

        let p_host = select_plan(
            &[dec_host_pending],
            &req,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            1,
        );
        assert!(
            p_host.is_none(),
            "Host PendingToken Decode must refuse 2nd in-flight frame"
        );
    }

    #[test]
    fn mixed_c16_balanced_chunks_small_prefill_instead_of_4096_itl_stall() {
        let mut decode_b16 = make_prog(0, "decode_b16", ProgramKind::Decode, None, None);
        decode_b16.contract.batch_capacity = 16;
        decode_b16.cost_key = GraphCostKey::from_contract(&decode_b16.contract);

        let catalog = vec![
            decode_b16.clone(),
            make_prefill_prog(1, "prefill_128", ProgramKind::Prefill, 128),
            make_prefill_prog(2, "prefill_512", ProgramKind::Prefill, 512),
            make_prefill_prog(3, "prefill_2048", ProgramKind::Prefill, 2048),
            make_prefill_prog(4, "prefill_4096", ProgramKind::Prefill, 4096),
            make_prefill_prog(5, "terminal_512", ProgramKind::TerminalPrefill, 512),
            make_prefill_prog(6, "terminal_4096", ProgramKind::TerminalPrefill, 4096),
        ];
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for p in &catalog {
            costs.register(p.cost_key);
        }
        // Realistic M5 Ultra timings: decode_b16=15ms, prefill_128=25ms, prefill_512=90ms,
        // prefill_2048=380ms, prefill_4096=772ms, terminal_512=95ms, terminal_4096=780ms.
        costs.observe(catalog[0].cost_key, 15_000_000, 0, 1_000);
        costs.observe(catalog[1].cost_key, 25_000_000, 0, 1_000);
        costs.observe(catalog[2].cost_key, 90_000_000, 0, 1_000);
        costs.observe(catalog[3].cost_key, 380_000_000, 0, 1_000);
        costs.observe(catalog[4].cost_key, 772_000_000, 0, 1_000);
        costs.observe(catalog[5].cost_key, 95_000_000, 0, 1_000);
        costs.observe(catalog[6].cost_key, 780_000_000, 0, 1_000);

        let ledgers = RefreshLedgers::new();
        let pop = PopulationPrior::new();

        // 16 actively streaming decoders + 1 brand-new cold prefiller (token_rate_per_ms=0.05).
        let mut reqs: Vec<RunnableRequestView> = (0..16)
            .map(|i| {
                let mut d = make_decoder(AcceptanceProfile::from_population(&pop));
                d.index = i;
                d.request_id = (i + 1) as u64;
                d.slot = i + 1;
                d.service.record_interval(1, 15.0, 1.0, true, 100.0);
                d
            })
            .collect();
        let cold_prefiller = |rem: usize| RunnableRequestView {
            index: 16,
            request_id: 100,
            slot: 17,
            generation: 100,
            needs_init: false,
            needs_restore: false,
            needs_resume: false,
            needs_terminal_snapshot: false,
            terminal_since_ns: 0,
            consumed_tokens: 0,
            remaining_prompt_tokens: rem,
            next_checkpoint_target: None,
            remaining_output_budget: 64,
            constrained: false,
            has_host_stops: false,
            has_host_pending_tokens: false,
            service: RequestServiceState::new(0),
            acceptance: AcceptanceProfile::from_population(&pop),
        };

        // Case 1: 4096-token prompt alongside 16 streaming decoders under Balanced MUST pick a
        // small Prefill chunk (<= 512 tok, <= 200 ms), NEVER prefill_4096 (772 ms) or terminal_4096!
        reqs.push(cold_prefiller(4096));
        let plan_4k = select_plan(
            &catalog,
            &reqs,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_4k.kind, ProgramKind::Prefill);
        assert!(
            matches!(plan_4k.program_name.as_str(), "prefill_128" | "prefill_512"),
            "expected small prefill chunk under Balanced C=16, got {} ({} ms)",
            plan_4k.program_name,
            plan_4k.estimated_duration_ns / 1_000_000
        );
        assert!(plan_4k.estimated_duration_ns <= 200_000_000);

        // Case 2: 2500-token prompt (<= max_terminal_prefill_cap=4096) alongside 16 decoders under
        // Balanced MUST still chunk via small Prefill (not 780 ms terminal_4096)!
        reqs[16] = cold_prefiller(2500);
        let plan_2500_bal = select_plan(
            &catalog,
            &reqs,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_2500_bal.kind, ProgramKind::Prefill);
        assert!(matches!(
            plan_2500_bal.program_name.as_str(),
            "prefill_128" | "prefill_512"
        ));

        // Case 3: Same 2500-token prompt with NO active decoders (or Throughput) uses terminal_4096 in 1 shot!
        let plan_2500_idle = select_plan(
            &catalog,
            &[cold_prefiller(2500)],
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_2500_idle.kind, ProgramKind::TerminalPrefill);
        assert_eq!(plan_2500_idle.program_name, "terminal_4096");

        // Case 4: Even when TimingRefresh has full credit and prefill_4096 is Stale (>100 ms),
        // Balanced with active decoders must NOT force a TimingRefresh on the huge 772 ms bucket!
        let mut stale_ledgers = RefreshLedgers::new();
        stale_ledgers.record_ordinary(3_000_000_000, 3_000_000_000);
        // Refresh decode_b16 and prefill_128/512 at t = 40s so only prefill_4096/2048 are Stale.
        let t_late = DEFAULT_ESTIMATE_TTL_NS + 10_000_000_000;
        costs.observe(catalog[0].cost_key, 15_000_000, 0, t_late);
        costs.observe(catalog[1].cost_key, 25_000_000, 0, t_late);
        costs.observe(catalog[2].cost_key, 90_000_000, 0, t_late);
        let plan_no_refresh = select_plan(
            &catalog,
            &reqs,
            &costs,
            &stale_ledgers,
            &PolicyConfig::balanced(),
            t_late + 1_000,
            0,
        )
        .unwrap();
        assert!(
            plan_no_refresh.estimated_duration_ns <= 100_000_000,
            "TimingRefresh must not select >100 ms stale Prefill while decoders stream: got {} ({} ms, {:?})",
            plan_no_refresh.program_name,
            plan_no_refresh.estimated_duration_ns / 1_000_000,
            plan_no_refresh.reason
        );
    }

    #[test]
    fn constrained_decoder_not_starved_when_force_speculative_decode_is_true() {
        let decode_p = make_prog(0, "decode_b1", ProgramKind::Decode, None, None);
        let spec_p = make_prog(1, "spec_d3", ProgramKind::Speculative, Some(3), Some(4));
        let catalog = vec![decode_p.clone(), spec_p.clone()];

        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        costs.register(decode_p.cost_key);
        costs.register(spec_p.cost_key);
        costs.observe(decode_p.cost_key, 10_000_000, 0, 1_000);
        costs.observe(spec_p.cost_key, 15_000_000, 0, 1_000);
        let ledgers = RefreshLedgers::new();
        let pop = PopulationPrior::new();

        // Unconstrained decoder that already received fast service vs a starved constrained decoder.
        let mut r_free = make_decoder(AcceptanceProfile::from_population(&pop));
        r_free.index = 0;
        r_free.request_id = 1;
        r_free.slot = 1;
        for f in 1..=20u64 {
            r_free.service.record_interval(f, 10.0, 4.0, true, 100.0);
        }

        let mut r_const = make_decoder(AcceptanceProfile::from_population(&pop));
        r_const.index = 1;
        r_const.request_id = 2;
        r_const.slot = 2;
        r_const.constrained = true;

        // `--no-mtp-adaptive-verification` sets `force_speculative_decode == true` because
        // `r_free` is an eligible unconstrained decoder — yet `r_const` MUST NOT be starved!
        let policy_no_adapt =
            PolicyConfig::balanced().with_overrides(None, None, None, None, Some(false), None, None);
        let plan = select_plan(
            &catalog,
            &[r_free, r_const],
            &costs,
            &ledgers,
            &policy_no_adapt,
            5_000_000_000, // 5 s elapsed so starved constrained decoder has high age urgency
            0,
        )
        .unwrap();
        assert_eq!(plan.kind, ProgramKind::Decode);
        assert!(plan.constrained);
        assert_eq!(plan.lanes.len(), 1);
        assert_eq!(plan.lanes[0].request_id, 2);
    }

    fn make_batched_prog(
        idx: usize,
        name: &str,
        kind: ProgramKind,
        batch: u64,
        draft: Option<u32>,
        verify: Option<u32>,
    ) -> CatalogProgram {
        let w = verify.unwrap_or(1) as u64;
        let contract = GraphContract {
            name: name.to_string(),
            kind: kind as i32,
            batch_capacity: batch,
            token_capacity: w,
            prefill_capacity: 0,
            draft_tokens: draft,
            verify_tokens: verify,
            packed_token_capacity: batch * w,
            state_rows_per_request: 1,
            inputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: String::new(),
        };
        let cost_key = GraphCostKey::from_contract(&contract);
        CatalogProgram {
            program_index: idx,
            name: name.to_string(),
            kind,
            contract,
            cost_key,
        }
    }

    /// Build an `AcceptanceProfile` whose `expected_output(4, 1.0, 4)` equals `target_alpha`
    /// (`1.0 <= target_alpha <= 4.0`) with high weight so means are clean and monotonic.
    fn profile_with_expected_alpha(target_alpha: f64) -> AcceptanceProfile {
        let drafts_sum = (target_alpha - 1.0).clamp(0.0, 3.0);
        // Pick monotonic survivals s0 >= s1 >= s2 summing to drafts_sum:
        // constant p = drafts_sum / 3.0 is always monotonic in [0, 1].
        let p = (drafts_sum / 3.0).clamp(0.0, 1.0);
        let mut pop = PopulationPrior::new();
        for _ in 0..256 {
            for d in 0..3 {
                pop.observe(d, p);
            }
        }
        let mut prof = AcceptanceProfile::from_population(&pop);
        // Push per-request means directly to `p` with high weight.
        for _ in 0..200 {
            prof.observe_survival(&[p, p, p], &mut pop);
        }
        prof
    }

    #[test]
    fn speculative_delivery_price_breakeven_matches_throughput_at_c1_and_c2() {
        // 1. C=1: decode_b1 = 8.5 ms vs spec_b1_d3 = 15.4 ms (true break-even = 15.4 / 8.5 = 1.8118).
        let decode_b1 = make_batched_prog(0, "decode_b1", ProgramKind::Decode, 1, None, None);
        let spec_b1 =
            make_batched_prog(1, "spec_b1_d3", ProgramKind::Speculative, 1, Some(3), Some(4));
        let catalog_c1 = vec![decode_b1.clone(), spec_b1.clone()];
        let mut costs_c1 = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        costs_c1.register(decode_b1.cost_key);
        costs_c1.register(spec_b1.cost_key);
        costs_c1.observe(decode_b1.cost_key, 8_500_000, 0, 1_000);
        costs_c1.observe(spec_b1.cost_key, 15_400_000, 0, 1_000);
        let ledgers = RefreshLedgers::new();

        // Simulate steady-state speculative service history (x = 2.5/15.4, z = 1/15.4 -> high P_del!),
        // which previously inflated Balanced break-even from 1.81 -> 2.15!
        let make_steady_spec_req = |alpha: f64| {
            let mut r = make_decoder(profile_with_expected_alpha(alpha));
            for f in 1..=40u64 {
                let t = f * 15_400_000;
                r.service.record_interval(f, 15.4, 2.5, true, 100.0);
                r.service.published_output(f, t, 100.0);
            }
            r
        };
        let now_c1 = 40 * 15_400_000;

        // Binary-search exact Balanced break-even alpha at C=1.
        let mut lo = 1.0f64;
        let mut hi = 3.0f64;
        for _ in 0..32 {
            let mid = 0.5 * (lo + hi);
            let plan = select_plan(
                &catalog_c1,
                &[make_steady_spec_req(mid)],
                &costs_c1,
                &ledgers,
                &PolicyConfig::balanced(),
                now_c1,
                0,
            )
            .unwrap();
            if plan.kind == ProgramKind::Speculative {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let breakeven_c1 = 0.5 * (lo + hi);
        assert!(
            (1.80..=1.88).contains(&breakeven_c1),
            "C=1 Balanced break-even alpha must be near true throughput 1.81 (NOT 2.12!): got {breakeven_c1:.4}"
        );

        // Throughput mode must match exact 15.4 / 8.5 = 1.8118.
        let mut tlo = 1.0f64;
        let mut thi = 3.0f64;
        for _ in 0..32 {
            let mid = 0.5 * (tlo + thi);
            let plan = select_plan(
                &catalog_c1,
                &[make_steady_spec_req(mid)],
                &costs_c1,
                &ledgers,
                &PolicyConfig::throughput(),
                now_c1,
                0,
            )
            .unwrap();
            if plan.kind == ProgramKind::Speculative {
                thi = mid;
            } else {
                tlo = mid;
            }
        }
        let breakeven_tp = 0.5 * (tlo + thi);
        assert!(
            (breakeven_tp - (15.4 / 8.5)).abs() < 0.01,
            "Throughput break-even must equal 15.4/8.5=1.8118, got {breakeven_tp:.4}"
        );

        // 2. C=2: decode_b2 = 10.0 ms vs spec_b2_d3 = 20.0 ms (true break-even = 2.00, previously 2.42!).
        let decode_b2 = make_batched_prog(0, "decode_b2", ProgramKind::Decode, 2, None, None);
        let spec_b2 =
            make_batched_prog(1, "spec_b2_d3", ProgramKind::Speculative, 2, Some(3), Some(4));
        let catalog_c2 = vec![decode_b2.clone(), spec_b2.clone()];
        let mut costs_c2 = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        costs_c2.register(decode_b2.cost_key);
        costs_c2.register(spec_b2.cost_key);
        costs_c2.observe(decode_b2.cost_key, 10_000_000, 0, 1_000);
        costs_c2.observe(spec_b2.cost_key, 20_000_000, 0, 1_000);

        let make_c2_reqs = |alpha: f64| -> Vec<RunnableRequestView> {
            (0..2)
                .map(|i| {
                    let mut r = make_decoder(profile_with_expected_alpha(alpha));
                    r.index = i;
                    r.request_id = (i + 1) as u64;
                    r.slot = i + 1;
                    for f in 1..=40u64 {
                        let t = f * 20_000_000;
                        r.service.record_interval(f, 20.0, 2.5, true, 100.0);
                        r.service.published_output(f, t, 100.0);
                    }
                    r
                })
                .collect()
        };
        let now_c2 = 40 * 20_000_000;
        let plan_c2_above = select_plan(
            &catalog_c2,
            &make_c2_reqs(2.10),
            &costs_c2,
            &ledgers,
            &PolicyConfig::balanced(),
            now_c2,
            0,
        )
        .unwrap();
        assert_eq!(
            plan_c2_above.kind,
            ProgramKind::Speculative,
            "C=2 alpha=2.10 must stay on spec_b2_d3 (not evicted up to 2.40!)"
        );
        let plan_c2_below = select_plan(
            &catalog_c2,
            &make_c2_reqs(1.95),
            &costs_c2,
            &ledgers,
            &PolicyConfig::balanced(),
            now_c2,
            0,
        )
        .unwrap();
        assert_eq!(plan_c2_below.kind, ProgramKind::Decode);

        // 3. Anti-thrash regression check: at C=2 with decode_b2 (9.8 ms, 2 lanes) vs spec_b1 (15.4 ms, 1 lane)
        //    and alpha = 2.8 (182 tok/s < 204 tok/s), decode_b2 must STILL win even if req 1 missed a step!
        let catalog_thrash = vec![decode_b2.clone(), spec_b1.clone()];
        let mut costs_thrash = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        costs_thrash.register(decode_b2.cost_key);
        costs_thrash.register(spec_b1.cost_key);
        costs_thrash.observe(decode_b2.cost_key, 9_800_000, 0, 1_000);
        costs_thrash.observe(spec_b1.cost_key, 15_400_000, 0, 1_000);

        let mut r0 = make_decoder(profile_with_expected_alpha(2.8));
        r0.index = 0;
        r0.request_id = 1;
        r0.slot = 1;
        let mut r1 = make_decoder(profile_with_expected_alpha(2.8));
        r1.index = 1;
        r1.request_id = 2;
        r1.slot = 2;
        for f in 1..=10u64 {
            r0.service.record_interval(f, 9.8, 1.0, true, 100.0);
            r0.service.published_output(f, f * 9_800_000, 100.0);
            r1.service.record_interval(f, 9.8, 1.0, true, 100.0);
            r1.service.published_output(f, f * 9_800_000, 100.0);
        }
        // r1 misses one 15.4 ms step while r0 gets served -> r1 has elevated P_del & age.
        r0.service.record_interval(11, 15.4, 2.8, true, 100.0);
        r0.service.published_output(11, 120_000_000, 100.0);
        r1.service.record_interval(11, 15.4, 0.0, true, 100.0);
        let plan_no_thrash = select_plan(
            &catalog_thrash,
            &[r0, r1],
            &costs_thrash,
            &ledgers,
            &PolicyConfig::balanced(),
            120_000_000,
            0,
        )
        .unwrap();
        assert_eq!(
            plan_no_thrash.kind,
            ProgramKind::Decode,
            "decode_b2 must beat undersized spec_b1 at C=2 (no ITL ping-pong thrash)"
        );
        assert_eq!(plan_no_thrash.lanes.len(), 2);
    }

    #[test]
    fn timing_refresh_defers_stale_low_batch_programs_at_c4_c8_c16_preserving_inflight2() {
        let decode_b1 = make_batched_prog(0, "decode_b1", ProgramKind::Decode, 1, None, None);
        let decode_b2 = make_batched_prog(1, "decode_b2", ProgramKind::Decode, 2, None, None);
        let decode_b4 = make_batched_prog(2, "decode_b4", ProgramKind::Decode, 4, None, None);
        let decode_b8 = make_batched_prog(3, "decode_b8", ProgramKind::Decode, 8, None, None);
        let decode_b16 = make_batched_prog(4, "decode_b16", ProgramKind::Decode, 16, None, None);
        let spec_b1 =
            make_batched_prog(5, "spec_b1_d3", ProgramKind::Speculative, 1, Some(3), Some(4));
        let spec_b2 =
            make_batched_prog(6, "spec_b2_d3", ProgramKind::Speculative, 2, Some(3), Some(4));
        let spec_b4 =
            make_batched_prog(7, "spec_b4_d3", ProgramKind::Speculative, 4, Some(3), Some(4));
        let catalog = vec![
            decode_b1.clone(),
            decode_b2.clone(),
            decode_b4.clone(),
            decode_b8.clone(),
            decode_b16.clone(),
            spec_b1.clone(),
            spec_b2.clone(),
            spec_b4.clone(),
        ];

        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for p in &catalog {
            costs.register(p.cost_key);
        }
        // Initial measurements at t = 1_000 ns.
        costs.observe(decode_b1.cost_key, 8_500_000, 0, 1_000);
        costs.observe(decode_b2.cost_key, 9_800_000, 0, 1_000);
        costs.observe(decode_b4.cost_key, 12_800_000, 0, 1_000);
        costs.observe(decode_b8.cost_key, 20_700_000, 0, 1_000);
        costs.observe(decode_b16.cost_key, 28_000_000, 0, 1_000);
        costs.observe(spec_b1.cost_key, 15_400_000, 0, 1_000);
        costs.observe(spec_b2.cost_key, 19_600_000, 0, 1_000);
        costs.observe(spec_b4.cost_key, 30_100_000, 0, 1_000);

        // Advance past TTL (40 s): only decode_b8 & decode_b16 are Fresh; all low-batch are Stale!
        let t_late = DEFAULT_ESTIMATE_TTL_NS + 10_000_000_000;
        costs.observe(decode_b8.cost_key, 20_700_000, 0, t_late);
        costs.observe(decode_b16.cost_key, 28_000_000, 0, t_late);

        let mut ledgers = RefreshLedgers::new();
        ledgers.record_ordinary(3_000_000_000, 3_000_000_000);
        assert!(ledgers.can_refresh_timing());

        let make_n_decoders = |n: usize| -> Vec<RunnableRequestView> {
            (0..n)
                .map(|i| {
                    let mut r = make_decoder(profile_with_expected_alpha(1.8));
                    r.index = i;
                    r.request_id = (i + 1) as u64;
                    r.slot = i + 1;
                    r
                })
                .collect()
        };

        // 1. C=8 with inflight=1: MUST NOT drain pipeline to refresh stale decode_b1/b2/b4 or spec_b1/b2/b4!
        let p_c8 = select_plan(
            &catalog,
            &make_n_decoders(8),
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            t_late + 1_000,
            1, // pipelined inflight == 2!
        )
        .expect("C=8 must stay pipelined on decode_b8 without draining for stale low-batch refresh");
        assert_eq!(p_c8.reason, SelectionReason::Ordinary);
        assert_eq!(p_c8.program_name, "decode_b8");

        // 2. C=16 with inflight=1: MUST stay pipelined on decode_b16!
        let p_c16 = select_plan(
            &catalog,
            &make_n_decoders(16),
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            t_late + 1_000,
            1,
        )
        .expect("C=16 must stay pipelined on decode_b16 without draining for stale low-batch refresh");
        assert_eq!(p_c16.reason, SelectionReason::Ordinary);
        assert_eq!(p_c16.program_name, "decode_b16");

        // 3. C=4 with decode_b4 & spec_b4 Fresh and b1/b2 Stale: defers b1/b2 and stays pipelined!
        costs.observe(decode_b4.cost_key, 12_800_000, 0, t_late);
        costs.observe(spec_b4.cost_key, 30_100_000, 0, t_late);
        let p_c4_fresh = select_plan(
            &catalog,
            &make_n_decoders(4),
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            t_late + 1_000,
            1,
        )
        .expect("C=4 must defer stale b1/b2 refresh while decode_b4 is fresh");
        assert_eq!(p_c4_fresh.reason, SelectionReason::Ordinary);
        assert_eq!(p_c4_fresh.program_name, "decode_b4");

        // 4. When concurrency drops to C=2 (inflight=0): stale b2 programs refresh normally!
        let p_c2_refresh = select_plan(
            &catalog,
            &make_n_decoders(2),
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            t_late + 1_000,
            0,
        )
        .unwrap();
        assert_eq!(p_c2_refresh.reason, SelectionReason::TimingRefresh);
    }

    #[test]
    fn c8_c16_wakeup_probe_blocks_undersized_spec_b4_and_ranks_top_acceptance_decoders() {
        let decode_b8 = make_batched_prog(0, "decode_b8", ProgramKind::Decode, 8, None, None);
        let decode_b16 = make_batched_prog(1, "decode_b16", ProgramKind::Decode, 16, None, None);
        let spec_b4 =
            make_batched_prog(2, "spec_b4_d3", ProgramKind::Speculative, 4, Some(3), Some(4));
        let catalog = vec![decode_b8.clone(), decode_b16.clone(), spec_b4.clone()];

        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for p in &catalog {
            costs.register(p.cost_key);
        }
        costs.observe(decode_b8.cost_key, 20_700_000, 0, 1_000);
        costs.observe(decode_b16.cost_key, 28_000_000, 0, 1_000);
        costs.observe(spec_b4.cost_key, 30_100_000, 0, 1_000);

        // Full acceptance credit (no stale timing refresh).
        let mut ledgers = RefreshLedgers::new();
        ledgers.record_ordinary(400_000_000, 400_000_000);
        assert!(ledgers.can_probe_acceptance());
        assert!(!ledgers.can_refresh_timing());

        // 1. C=8 with moderate/low empirical acceptance (alpha ~ 2.0) and heavily aged weights
        //    so optimistic UCB saturates toward 4.0:
        //    spec_b4 empirical tps = 4*2.0/30.1 = 0.266 <= decode_b8 8/20.7 = 0.386 -> MUST NOT probe!
        let c8_moderate: Vec<RunnableRequestView> = (0..8)
            .map(|i| {
                let mut prof = profile_with_expected_alpha(2.0);
                prof.age(256); // heavy aging makes UCB saturate to ~4.0!
                let mut r = make_decoder(prof);
                r.index = i;
                r.request_id = (i + 1) as u64;
                r.slot = i + 1;
                r
            })
            .collect();
        let p_c8 = select_plan(
            &catalog,
            &c8_moderate,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            1, // pipelined inflight == 2!
        )
        .expect("C=8 decode_b8 must stay pipelined and block undersized spec_b4 wakeup probe");
        assert_eq!(p_c8.reason, SelectionReason::Ordinary);
        assert_eq!(p_c8.program_name, "decode_b8");

        // 2. C=16 even with near-perfect alpha = 3.9:
        //    spec_b4 max tps = 4*3.9/30.1 = 0.518 <= decode_b16 16/28.0 = 0.571 -> MUST NOT probe!
        let c16_high: Vec<RunnableRequestView> = (0..16)
            .map(|i| {
                let mut prof = profile_with_expected_alpha(3.9);
                prof.age(256);
                let mut r = make_decoder(prof);
                r.index = i;
                r.request_id = (i + 1) as u64;
                r.slot = i + 1;
                r
            })
            .collect();
        let p_c16 = select_plan(
            &catalog,
            &c16_high,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            1,
        )
        .expect("C=16 decode_b16 must never be interrupted by undersized spec_b4 wakeup probe");
        assert_eq!(p_c16.reason, SelectionReason::Ordinary);
        assert_eq!(p_c16.program_name, "decode_b16");

        // 3. Highest-acceptance decoder selection in 5b wakeup probe:
        //    8 decoders where slots 1..=4 have poor acceptance (alpha=1.05) while slots 5..=8
        //    have strong acceptance (alpha=3.20, 4*3.20/30.1 = 0.425 > 8/20.7 = 0.386),
        //    and all 8 have steady decode_b8 service history so decode_b8 wins Ordinary on
        //    delivery fairness (8*P_del vs 4*P_del), triggering 5b wakeup probe!
        let c8_mixed: Vec<RunnableRequestView> = (0..8)
            .map(|i| {
                let alpha = if i < 4 { 1.05 } else { 3.20 };
                let mut prof = profile_with_expected_alpha(alpha);
                prof.age(192);
                let mut r = make_decoder(prof);
                r.index = i;
                r.request_id = (i + 1) as u64;
                r.slot = i + 1;
                for f in 1..=30u64 {
                    r.service.record_interval(f, 20.7, 1.0, true, 100.0);
                    r.service.published_output(f, f * 20_700_000, 100.0);
                }
                r
            })
            .collect();
        // Ensure decode_b8 wins Ordinary while spec_b4's top-4 empirical tps (0.425) > decode_b8 (0.386).
        let now_mixed = 30 * 20_700_000;
        let ord_plan = select_plan(
            &catalog,
            &c8_mixed,
            &costs,
            &RefreshLedgers::new(),
            &PolicyConfig::balanced(),
            now_mixed,
            0,
        )
        .unwrap();
        assert_eq!(ord_plan.program_name, "decode_b8");

        let probe_plan = select_plan(
            &catalog,
            &c8_mixed,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            now_mixed,
            0,
        )
        .unwrap();
        assert_eq!(probe_plan.reason, SelectionReason::AcceptanceLearning);
        assert_eq!(probe_plan.program_name, "spec_b4_d3");
        let mut chosen_slots: Vec<usize> = probe_plan.lanes.iter().map(|l| l.slot).collect();
        chosen_slots.sort_unstable();
        assert_eq!(
            chosen_slots,
            vec![5, 6, 7, 8],
            "wakeup probe must select highest-acceptance slots [5,6,7,8], not arbitrary BTreeMap order [1,2,3,4]"
        );
    }

    #[test]
    fn prefill_1024_selected_smoothly_under_balanced_200ms_itl_guard() {
        let decode_b8 = make_batched_prog(0, "decode_b8", ProgramKind::Decode, 8, None, None);
        let catalog = vec![
            decode_b8.clone(),
            make_prefill_prog(1, "prefill_128", ProgramKind::Prefill, 128),
            make_prefill_prog(2, "prefill_512", ProgramKind::Prefill, 512),
            make_prefill_prog(3, "prefill_1024", ProgramKind::Prefill, 1024),
            make_prefill_prog(4, "prefill_2048", ProgramKind::Prefill, 2048),
            make_prefill_prog(5, "prefill_4096", ProgramKind::Prefill, 4096),
            make_prefill_prog(6, "terminal_512", ProgramKind::TerminalPrefill, 512),
            make_prefill_prog(7, "terminal_1024", ProgramKind::TerminalPrefill, 1024),
            make_prefill_prog(8, "terminal_2048", ProgramKind::TerminalPrefill, 2048),
        ];
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for p in &catalog {
            costs.register(p.cost_key);
        }
        // prefill_1024 = 165 ms (<= 200 ms, 6.21 tok/ms) beats prefill_512 = 90 ms (5.69 tok/ms),
        // while prefill_2048 = 360 ms (> 200 ms) is guarded out under Balanced with active decoders.
        costs.observe(catalog[0].cost_key, 20_000_000, 0, 1_000);
        costs.observe(catalog[1].cost_key, 25_000_000, 0, 1_000);
        costs.observe(catalog[2].cost_key, 90_000_000, 0, 1_000);
        costs.observe(catalog[3].cost_key, 165_000_000, 0, 1_000);
        costs.observe(catalog[4].cost_key, 360_000_000, 0, 1_000);
        costs.observe(catalog[5].cost_key, 740_000_000, 0, 1_000);
        costs.observe(catalog[6].cost_key, 95_000_000, 0, 1_000);
        costs.observe(catalog[7].cost_key, 170_000_000, 0, 1_000);
        costs.observe(catalog[8].cost_key, 365_000_000, 0, 1_000);

        let ledgers = RefreshLedgers::new();
        let pop = PopulationPrior::new();
        let make_reqs = |rem_prompt: usize| -> Vec<RunnableRequestView> {
            let mut reqs: Vec<RunnableRequestView> = (0..4)
                .map(|i| {
                    let mut d = make_decoder(AcceptanceProfile::from_population(&pop));
                    d.index = i;
                    d.request_id = (i + 1) as u64;
                    d.slot = i + 1;
                    d.service.record_interval(1, 20.0, 1.0, true, 100.0);
                    d
                })
                .collect();
            reqs.push(RunnableRequestView {
                index: 4,
                request_id: 100,
                slot: 5,
                generation: 100,
                needs_init: false,
                needs_restore: false,
                needs_resume: false,
                needs_terminal_snapshot: false,
                terminal_since_ns: 0,
                consumed_tokens: 0,
                remaining_prompt_tokens: rem_prompt,
                next_checkpoint_target: None,
                remaining_output_budget: 64,
                constrained: false,
                has_host_stops: false,
                has_host_pending_tokens: false,
                service: RequestServiceState::new(0),
                acceptance: AcceptanceProfile::from_population(&pop),
            });
            reqs
        };

        // 1. 3000-token prompt under Balanced with active decoders -> smoothly picks prefill_1024!
        let plan_3k = select_plan(
            &catalog,
            &make_reqs(3000),
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_3k.kind, ProgramKind::Prefill);
        assert_eq!(plan_3k.program_name, "prefill_1024");
        assert_eq!(
            plan_3k.lanes[0].phase,
            PlannedPhase::Prefill {
                tokens: 1024,
                terminal: false
            }
        );

        // 2. 1500-token prompt -> skips terminal_2048 (365 ms > 200 ms), picks prefill_1024!
        let plan_1500 = select_plan(
            &catalog,
            &make_reqs(1500),
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_1500.kind, ProgramKind::Prefill);
        assert_eq!(plan_1500.program_name, "prefill_1024");

        // 3. 1000-token prompt -> terminal_1024 (170 ms <= 200 ms, 5.88 tok/ms > 5.69 tok/ms) runs in one shot!
        let plan_1000 = select_plan(
            &catalog,
            &make_reqs(1000),
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_1000.kind, ProgramKind::TerminalPrefill);
        assert_eq!(plan_1000.program_name, "terminal_1024");
        assert_eq!(
            plan_1000.lanes[0].phase,
            PlannedPhase::Prefill {
                tokens: 1000,
                terminal: true
            }
        );

        // 4. If prefill_1024 exceeds 200 ms (e.g. 220 ms), guard falls back cleanly to prefill_512!
        let mut slow_costs = costs.clone();
        slow_costs.observe(catalog[3].cost_key, 220_000_000, 0, 2_000);
        let plan_slow = select_plan(
            &catalog,
            &make_reqs(3000),
            &slow_costs,
            &ledgers,
            &PolicyConfig::balanced(),
            3_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_slow.kind, ProgramKind::Prefill);
        assert_eq!(plan_slow.program_name, "prefill_512");
    }

    #[test]
    fn large_moe_balanced_avoids_inefficient_128_collapse_and_caps_4096() {
        let decode_b16 = make_batched_prog(0, "decode_b16", ProgramKind::Decode, 16, None, None);
        let catalog = vec![
            decode_b16.clone(),
            make_prefill_prog(1, "prefill_32", ProgramKind::Prefill, 32),
            make_prefill_prog(2, "prefill_128", ProgramKind::Prefill, 128),
            make_prefill_prog(3, "prefill_512", ProgramKind::Prefill, 512),
            make_prefill_prog(4, "prefill_2048", ProgramKind::Prefill, 2048),
            make_prefill_prog(5, "prefill_4096", ProgramKind::Prefill, 4096),
        ];
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for p in &catalog {
            costs.register(p.cost_key);
        }
        // Large-MoE bucket timings: prefill_128 = 115 ms (1.11 tok/ms) is only 28% of
        // prefill_2048 (4.02 tok/ms), while prefill_4096 (980 ms, 4.18 tok/ms) exceeds the
        // hard ceiling and must be guarded by prefill_2048.
        costs.observe(catalog[0].cost_key, 15_000_000, 0, 1_000);
        costs.observe(catalog[1].cost_key, 90_000_000, 0, 1_000);
        costs.observe(catalog[2].cost_key, 115_000_000, 0, 1_000);
        costs.observe(catalog[3].cost_key, 220_000_000, 0, 1_000);
        costs.observe(catalog[4].cost_key, 510_000_000, 0, 1_000);
        costs.observe(catalog[5].cost_key, 980_000_000, 0, 1_000);

        let ledgers = RefreshLedgers::new();
        let pop = PopulationPrior::new();
        let mut reqs: Vec<RunnableRequestView> = (0..4)
            .map(|i| {
                let mut d = make_decoder(AcceptanceProfile::from_population(&pop));
                d.index = i;
                d.request_id = (i + 1) as u64;
                d.slot = i + 1;
                d.service.record_interval(1, 15.0, 1.0, true, 100.0);
                d
            })
            .collect();
        reqs.push(RunnableRequestView {
            index: 4,
            request_id: 100,
            slot: 5,
            generation: 100,
            needs_init: false,
            needs_restore: false,
            needs_resume: false,
            needs_terminal_snapshot: false,
            terminal_since_ns: 0,
            consumed_tokens: 0,
            remaining_prompt_tokens: 30_000,
            next_checkpoint_target: None,
            remaining_output_budget: 64,
            constrained: false,
            has_host_stops: false,
            has_host_pending_tokens: false,
            service: RequestServiceState::new(0),
            acceptance: AcceptanceProfile::from_population(&pop),
        });

        let plan = select_plan(
            &catalog,
            &reqs,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan.kind, ProgramKind::Prefill);
        assert!(
            matches!(plan.program_name.as_str(), "prefill_512" | "prefill_2048"),
            "large MoE 30k prompt under Balanced must avoid inefficient prefill_128 collapse and \
             capped prefill_4096, got {} ({} ms)",
            plan.program_name,
            plan.estimated_duration_ns / 1_000_000
        );
    }

    /// Build an `AcceptanceProfile` with explicit per-depth survivals `[s0, s1, s2]` and
    /// controlled observation count (`obs_per_depth`) so weight/UCB behavior is exact.
    fn profile_with_depth_survivals(survivals: [f64; 3], obs_per_depth: usize) -> AcceptanceProfile {
        let mut pop = PopulationPrior::new();
        for _ in 0..256 {
            for (d, &s) in survivals.iter().enumerate() {
                pop.observe(d, s);
            }
        }
        let mut prof = AcceptanceProfile::from_population(&pop);
        for _ in 0..obs_per_depth {
            prof.observe_survival(&survivals, &mut pop);
        }
        prof
    }

    #[test]
    fn c8_spec_b8_d2_and_b8_d3_wakeup_refresh_depth_selection_and_inflight2() {
        let decode_b8 = make_batched_prog(0, "decode_b8", ProgramKind::Decode, 8, None, None);
        let spec_b4_d3 = make_batched_prog(
            1,
            "speculative_mtp_b4_d3",
            ProgramKind::Speculative,
            4,
            Some(3),
            Some(4),
        );
        let spec_b8_d2 = make_batched_prog(
            2,
            "speculative_mtp_b8_d2",
            ProgramKind::Speculative,
            8,
            Some(2),
            Some(3),
        );
        let spec_b8_d3 = make_batched_prog(
            3,
            "speculative_mtp_b8_d3",
            ProgramKind::Speculative,
            8,
            Some(3),
            Some(4),
        );
        let catalog = vec![
            decode_b8.clone(),
            spec_b4_d3.clone(),
            spec_b8_d2.clone(),
            spec_b8_d3.clone(),
        ];

        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for p in &catalog {
            costs.register(p.cost_key);
        }
        // Realistic M5 Ultra C=8 timings:
        // decode_b8 = 20 ms (0.400 tok/ms), spec_b4_d3 = 30 ms,
        // spec_b8_d2 = 28 ms (max 24 tok = 0.857 tok/ms),
        // spec_b8_d3 = 33 ms (max 32 tok = 0.970 tok/ms).
        costs.observe(decode_b8.cost_key, 20_000_000, 0, 1_000);
        costs.observe(spec_b4_d3.cost_key, 30_000_000, 0, 1_000);
        costs.observe(spec_b8_d2.cost_key, 28_000_000, 0, 1_000);
        costs.observe(spec_b8_d3.cost_key, 33_000_000, 0, 1_000);

        let make_c8_reqs = |prof_fn: &dyn Fn(usize) -> AcceptanceProfile| -> Vec<RunnableRequestView> {
            (0..8)
                .map(|i| {
                    let mut r = make_decoder(prof_fn(i));
                    r.index = i;
                    r.request_id = (i + 1) as u64;
                    r.slot = i + 1;
                    r
                })
                .collect()
        };

        // 1. C=8 wakeup probe: when decode_b8 wins Ordinary on low empirical acceptance (alpha ~ 1.15)
        //    with aged weights, full-width b8_d2/b8_d3 MUST NOT be blocked by the C>=8 undersized gate!
        let mut acc_ledgers = RefreshLedgers::new();
        acc_ledgers.record_ordinary(400_000_000, 400_000_000);
        assert!(acc_ledgers.can_probe_acceptance());
        assert!(!acc_ledgers.can_refresh_timing());

        let c8_low_aged = make_c8_reqs(&|_| {
            let mut p = profile_with_depth_survivals([0.10, 0.05, 0.0], 64);
            p.age(128);
            p
        });
        let wakeup = select_plan(
            &catalog,
            &c8_low_aged,
            &costs,
            &acc_ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .expect("full-width b8 speculative wakeup probe must not be blocked at C=8");
        assert_eq!(wakeup.reason, SelectionReason::AcceptanceLearning);
        assert!(
            matches!(
                wakeup.program_name.as_str(),
                "speculative_mtp_b8_d2" | "speculative_mtp_b8_d3"
            ),
            "expected full-width b8_d2/b8_d3 wakeup probe, got {}",
            wakeup.program_name
        );
        assert_eq!(wakeup.lanes.len(), 8);

        // 2. TimingRefresh at C=8: stale full-width b8_d2/b8_d3 MUST refresh while stale undersized
        //    spec_b4_d3 is deferred!
        let t_late = DEFAULT_ESTIMATE_TTL_NS + 10_000_000_000;
        let mut stale_costs = costs.clone();
        stale_costs.observe(decode_b8.cost_key, 20_000_000, 0, t_late);
        // spec_b4_d3, spec_b8_d2, spec_b8_d3 are all Stale at t_late.
        let mut refresh_ledgers = RefreshLedgers::new();
        refresh_ledgers.record_ordinary(3_000_000_000, 3_000_000_000);
        let refresh = select_plan(
            &catalog,
            &c8_low_aged,
            &stale_costs,
            &refresh_ledgers,
            &PolicyConfig::balanced(),
            t_late + 1_000,
            0,
        )
        .expect("full-width b8 speculative program must be eligible for TimingRefresh at C=8");
        assert_eq!(refresh.reason, SelectionReason::TimingRefresh);
        assert!(
            matches!(
                refresh.program_name.as_str(),
                "speculative_mtp_b8_d2" | "speculative_mtp_b8_d3"
            ),
            "TimingRefresh at C=8 must pick full-width b8_d2/b8_d3 (not undersized b4_d3), got {}",
            refresh.program_name
        );
        assert_eq!(refresh.lanes.len(), 8);

        // 3. Cost-model depth selection + inflight == 2 pipelining:
        //    (a) Strong d0/d1, weak d2 (0.85, 0.65, 0.15) with well-learned weight:
        //        b8_d2 = 8 * 2.50 / 28ms = 0.714 tok/ms > b8_d3 = 8 * 2.65 / 36ms = 0.589 tok/ms.
        //        Even with full acceptance credit & inflight == 1, MUST stay on b8_d2 (inflight == 2)!
        let c8_d2_wins = make_c8_reqs(&|_| profile_with_depth_survivals([0.85, 0.65, 0.15], 128));
        let p_d2 = select_plan(
            &catalog,
            &c8_d2_wins,
            &costs,
            &acc_ledgers,
            &PolicyConfig::balanced(),
            2_000,
            1, // pipelined inflight == 2!
        )
        .expect("b8_d2 must stay pipelined (inflight==2) without thrashing into b8_d3");
        assert_eq!(p_d2.reason, SelectionReason::Ordinary);
        assert_eq!(p_d2.program_name, "speculative_mtp_b8_d2");
        assert_eq!(p_d2.lanes.len(), 8);
        assert!(p_d2
            .lanes
            .iter()
            .all(|l| l.phase == PlannedPhase::Decode { width: 3 }));
        assert!(!p_d2.requires_empty_window);

        //    (b) Strong across all 3 drafts (0.95, 0.90, 0.85):
        //        b8_d3 = 8 * 3.70 / 36ms = 0.822 tok/ms > b8_d2 = 8 * 2.85 / 28ms = 0.814 tok/ms.
        //        Automatically switches to b8_d3 and maintains inflight == 2 pipelining!
        let c8_d3_wins = make_c8_reqs(&|_| profile_with_depth_survivals([0.95, 0.90, 0.85], 128));
        let p_d3 = select_plan(
            &catalog,
            &c8_d3_wins,
            &costs,
            &acc_ledgers,
            &PolicyConfig::balanced(),
            2_000,
            1, // pipelined inflight == 2!
        )
        .expect("b8_d3 must win on high depth-2 survival and stay pipelined (inflight==2)");
        assert_eq!(p_d3.reason, SelectionReason::Ordinary);
        assert_eq!(p_d3.program_name, "speculative_mtp_b8_d3");
        assert_eq!(p_d3.lanes.len(), 8);
        assert!(p_d3
            .lanes
            .iter()
            .all(|l| l.phase == PlannedPhase::Decode { width: 4 }));
        assert!(!p_d3.requires_empty_window);

        //    (c) When b8_d2 is faster empirically (0.90, 0.85, 0.50 -> b8_d2=0.786 vs b8_d3=0.722)
        //        but depth-2 weight is still tiny (uncertain -> UCB(d2) bounded by s1=0.85 -> 3.60/36=0.800 > 0.786),
        //        AcceptanceLearning probes b8_d3 cleanly and records displaced_tokens_per_ns!
        let c8_d2_uncertain_d3 = make_c8_reqs(&|_| {
            let mut pop = PopulationPrior::new();
            for _ in 0..128 {
                pop.observe(0, 0.90);
                pop.observe(1, 0.85);
                pop.observe(2, 0.50);
            }
            let mut prof = AcceptanceProfile::from_population(&pop);
            for _ in 0..32 {
                // Observe depths 0 and 1 via b8_d2 (offered=2), leaving depth 2 at low weight!
                prof.observe_survival(&[0.90, 0.85], &mut pop);
            }
            prof
        });
        let p_probe_d3 = select_plan(
            &catalog,
            &c8_d2_uncertain_d3,
            &costs,
            &acc_ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .expect("uncertain depth-2 should probe b8_d3");
        assert_eq!(p_probe_d3.reason, SelectionReason::AcceptanceLearning);
        assert_eq!(p_probe_d3.program_name, "speculative_mtp_b8_d3");
        assert_eq!(p_probe_d3.lanes.len(), 8);
        // Displaced ordinary winner was b8_d2 (~0.786 tok/ms >> decode_b8 0.400 tok/ms).
        assert!(
            p_probe_d3.displaced_tokens_per_ns * 1_000_000.0 > 0.75,
            "expected displaced_tokens_per_ns from b8_d2 (>0.75 tok/ms), got {}",
            p_probe_d3.displaced_tokens_per_ns * 1_000_000.0
        );
    }

    #[test]
    fn watchdog_ignores_stale_partial_fill_and_falls_back_to_cold_start_cap() {
        let catalog = vec![
            make_prefill_prog(0, "prefill_512", ProgramKind::Prefill, 512),
            make_prefill_prog(1, "prefill_2048", ProgramKind::Prefill, 2048),
            make_prefill_prog(2, "prefill_8192", ProgramKind::Prefill, 8192),
        ];
        let mut costs = CostCatalog::new(1_000);
        for p in &catalog {
            costs.register(p.cost_key);
        }
        // Partial 500-token fill taking 400 ms on the 2048 bucket at t=100 (scales to 1638 ms fresh).
        costs.observe_with_fill(catalog[1].cost_key, 400_000_000, 0, 500, 100);
        assert_eq!(
            watchdog_max_prefill_cap(&catalog, &costs, 500),
            Some(2048),
            "fresh partial fill must block 8192"
        );
        // Past TTL (t=5_000 > 100 + 1_000), stale entry must be ignored rather than returning
        // unscaled 400 ms / 2048 and wrongly unlocking 8192.
        assert_eq!(
            watchdog_max_prefill_cap(&catalog, &costs, 5_000),
            Some(2048),
            "stale partial fill must fall back to cold-start cap instead of unlocking 8192"
        );
    }

    #[test]
    fn watchdog_never_eliminates_all_prefill_buckets_when_only_terminal_prefill_is_small() {
        let catalog = vec![
            make_prefill_prog(0, "terminal_256", ProgramKind::TerminalPrefill, 256),
            make_prefill_prog(1, "prefill_4096", ProgramKind::Prefill, 4096),
            make_prefill_prog(2, "prefill_8192", ProgramKind::Prefill, 8192),
        ];
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for p in &catalog {
            costs.register(p.cost_key);
        }
        // Cold start: TerminalPrefill(256) alone must NOT cap Prefill to 2048 (which would wipe out 4096 & 8192).
        assert_eq!(watchdog_max_prefill_cap(&catalog, &costs, 1_000), None);

        // Even if TerminalPrefill(256) is fast (200 ms) and Prefill(4096) exceeds 3200 ms (4000 ms),
        // watchdog cap must floor at the smallest chunkable Prefill bucket (4096), never 256!
        costs.observe_with_fill(catalog[0].cost_key, 200_000_000, 0, 256, 1_000);
        costs.observe_with_fill(catalog[1].cost_key, 4_000_000_000, 0, 4096, 1_000);
        assert_eq!(watchdog_max_prefill_cap(&catalog, &costs, 2_000), Some(4096));
    }
}
