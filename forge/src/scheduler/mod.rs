//! `UsefulWorkScheduler`: Complete request lifecycle, head-of-line-nonblocking KV-byte +
//! `SnapshotId` admission, 1-page-ahead growth, memory-repair preemption, GDSF-clock prefix
//! checkpoints (`superalloy-temper`), coalesced NVMe `RestoreTicket`s, and useful-work-per-second
//! plan selection.

pub mod cost;
pub mod learning;
pub mod policy;
pub mod refresh;
pub mod rounds;
pub mod service;
pub mod speculation;
pub mod utility;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::time::Duration;

use superalloy_ingot::proto::{CoreParameterSpec, GraphContract, ProgramKind};
use superalloy_ingot::ResolvedSamplingRequest;
use superalloy_temper::{
    CheckpointId, CheckpointPayload, CompactedBranchMatch, Fence, HostHit, HostStore,
    OffloadIdentity, PageId, PrefixCheckpointTree, PrefixHistory, PrefixKey,
    RequestId as TemperRequestId, RestoreTicketPool, RetentionRole, SnapshotId, StateMode,
    StoreEvent, StoreOffer, TicketAttach, TicketId, WaitBudgetPolicy,
};

use crate::error::ForgeError;
use crate::executor::{CompletionRecord, CompletionStatus, FrameTiming};
use crate::frontend::MessageCut;
use crate::scheduler::cost::{CostCatalog, GraphCostKey};
use crate::scheduler::policy::{
    select_plan, CatalogProgram, PlannedPhase, PolicyConfig, RunnableRequestView, ScheduledPlan,
    SelectionReason,
};
use crate::scheduler::refresh::{ACCEPTANCE_PROBE_MIN_CHARGE_NS, RefreshLedgers};
use crate::scheduler::service::RequestServiceState;
use crate::scheduler::speculation::{AcceptanceProfile, PopulationPrior};

/// Unique handle identifying one admitted request generation inside the scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestHandle {
    pub id: u64,
    pub slot: usize,
    pub generation: u64,
}

/// Incoming request submitted to [`UsefulWorkScheduler::enqueue_request`].
#[derive(Debug, Clone)]
pub struct SchedulerRequest {
    pub id: u64,
    pub prompt_tokens: Vec<u32>,
    pub message_cuts: Vec<MessageCut>,
    pub max_output_tokens: usize,
    pub seed: u64,
    pub sampling: Option<ResolvedSamplingRequest>,
    pub core_parameters: Vec<(String, f32)>,
    pub cache_salt: Option<String>,
    pub skip_prefix_cache_write: bool,
    pub constrained: bool,
    pub has_host_stops: bool,
    pub arrival_ns: u64,
}

/// Pending zero-copy compacted-ancestor split tied to an in-flight row-only restore ticket.
#[derive(Debug, Clone, Copy)]
struct CompactedSplitPlan {
    key: PrefixKey,
    heir_id: CheckpointId,
    consumed_tokens: u64,
    retention_role: RetentionRole,
}

/// Fetched NVMe `temper` restore payload awaiting UMA buffer writes (`write_kv_page_bytes` /
/// `write_state_row_bytes`) BEFORE publication into `prefix_tree` and waiter admission (C7).
#[derive(Debug)]
pub struct PendingTemperRestore {
    pub ticket_id: TicketId,
    pub key: superalloy_temper::PrefixKey,
    pub bucket_digest: Option<[u8; 16]>,
    pub ancestor: Option<CheckpointId>,
    pub payload: CheckpointPayload,
    pub pages: Vec<PageId>,
    pub snapshot: SnapshotId,
}

/// Pending UMA state-row snapshot queued when a non-terminal `Prefill` reaches a page-aligned
/// checkpoint target. Executed on the P-core worker immediately after frame completion before
/// any subsequent step mutates `src_slot`.
#[derive(Debug, Clone)]
pub struct PendingUmaSnapshot {
    pub dst_snapshot: SnapshotId,
    pub src_slot: usize,
    pub checkpoint_id: CheckpointId,
    pub tokens: Vec<u32>,
    pub core_parameters: Vec<(String, f32)>,
    pub full_pages: Vec<PageId>,
}

/// Zero-copy borrowed staging view of an active resident request fetched in O(log C) by slot.
#[derive(Debug, Clone, Copy)]
pub struct ActiveRequestStageRef<'a> {
    pub prompt_tokens: &'a [u32],
    pub consumed_tokens: usize,
    pub generated_tokens: &'a [u32],
    pub generated_len: usize,
    pub last_token: Option<u32>,
    /// Total decode token width currently in-flight on GPU for this request generation.
    pub inflight_decode_tokens: usize,
    pub pinned_pages: &'a [u32],
    pub owned_pages: &'a [PageId],
    pub max_output_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
    /// Pre-resolved per-request core parameter values indexed by `CoreParameterSpec.parameter_index`.
    pub core_parameters: &'a [f32],
    /// Maximum n-gram order declared by the core (`max_ngram_order - 1` trailing tokens needed).
    pub max_ngram_order: usize,
    /// Prefix snapshot state row (`SnapshotId.0`) to restore from on `ProgramKind::Restore` (`0` if none).
    pub prefix_state_row: u32,
    /// Target snapshot state row (`SnapshotId.0`) to write on `ProgramKind::Snapshot` (`0` if none).
    pub snapshot_state_row: u32,
}

impl<'a> ActiveRequestStageRef<'a> {
    /// Populate `out` with up to `max_ngram_order - 1` tokens strictly preceding the current
    /// step's input token(s) for host-side multi-head n-gram embedding indexing.
    #[inline]
    pub fn fill_trailing_tokens(&self, out: &mut Vec<u32>) {
        collect_trailing_tokens(
            self.prompt_tokens,
            self.consumed_tokens,
            self.generated_tokens,
            self.max_ngram_order,
            out,
        );
    }

    /// Populate `out` with up to `min(max_ngram_order - 1, out.len())` tokens strictly preceding
    /// the current step's input token(s) without heap allocation, returning the count written.
    #[inline]
    pub fn fill_trailing_tokens_slice(&self, out: &mut [u32]) -> usize {
        let need = self.max_ngram_order.saturating_sub(1).min(out.len());
        if need == 0 {
            return 0;
        }
        if !self.generated_tokens.is_empty() {
            let prev_gen_len = self.generated_tokens.len().saturating_sub(1);
            let take_gen = prev_gen_len.min(need);
            let take_prompt = (need - take_gen).min(self.prompt_tokens.len());
            let mut written = 0usize;
            if take_prompt > 0 {
                let src = &self.prompt_tokens[self.prompt_tokens.len() - take_prompt..];
                out[..take_prompt].copy_from_slice(src);
                written = take_prompt;
            }
            if take_gen > 0 {
                let src = &self.generated_tokens[prev_gen_len - take_gen..prev_gen_len];
                out[written..written + take_gen].copy_from_slice(src);
                written += take_gen;
            }
            written
        } else {
            let start = self.consumed_tokens.saturating_sub(need);
            let end = self.consumed_tokens.min(self.prompt_tokens.len());
            let written = end.saturating_sub(start).min(out.len());
            if written > 0 {
                out[..written].copy_from_slice(&self.prompt_tokens[start..start + written]);
            }
            written
        }
    }
}

fn collect_trailing_tokens(
    prompt_tokens: &[u32],
    consumed_tokens: usize,
    generated_tokens: &[u32],
    max_ngram_order: usize,
    out: &mut Vec<u32>,
) {
    out.clear();
    let need = max_ngram_order.saturating_sub(1);
    if need == 0 {
        return;
    }
    if !generated_tokens.is_empty() {
        // Decode / speculative step: current pending token is `generated_tokens.last()`.
        // Collect up to `need` tokens strictly preceding it without cloning all prompt_tokens.
        let prev_gen_len = generated_tokens.len().saturating_sub(1);
        let take_gen = prev_gen_len.min(need);
        let take_prompt = (need - take_gen).min(prompt_tokens.len());
        out.reserve(take_prompt + take_gen);
        if take_prompt > 0 {
            out.extend_from_slice(&prompt_tokens[prompt_tokens.len() - take_prompt..]);
        }
        if take_gen > 0 {
            out.extend_from_slice(&generated_tokens[prev_gen_len - take_gen..prev_gen_len]);
        }
    } else {
        // Prefill step starting at `consumed_tokens`.
        let start = consumed_tokens.saturating_sub(need);
        let end = consumed_tokens.min(prompt_tokens.len());
        if start < end {
            out.extend_from_slice(&prompt_tokens[start..end]);
        }
    }
}

/// Read-only owned snapshot of an active resident request used by host-to-GPU input staging & tests.
#[derive(Debug, Clone)]
pub struct ActiveRequestStageView {
    pub prompt_tokens: Vec<u32>,
    pub consumed_tokens: usize,
    pub generated_tokens: Vec<u32>,
    /// Total decode token width currently in-flight on GPU for this request generation
    /// (used to project deterministic `+1` position / `consumed_tokens` across pipelined `Decode` frames
    /// and cap `SpeculativePrefixLimit`).
    pub inflight_decode_tokens: usize,
    pub physical_pages: Vec<u32>,
    pub max_output_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
    /// Resolved per-request core parameter values indexed by `CoreParameterSpec.parameter_index`.
    pub core_parameters: Vec<f32>,
    /// Up to `max_ngram_order - 1` tokens immediately preceding the current step's input token(s)
    /// for host-side multi-head n-gram embedding indexing (empty when `max_ngram_order <= 1`).
    pub trailing_tokens: Vec<u32>,
}

/// Per-request completed token burst emitted by [`UsefulWorkScheduler::complete`].
#[derive(Debug, Clone)]
pub struct GeneratedBurst {
    pub handle: RequestHandle,
    pub fence: u64,
    pub tokens: Vec<u32>,
    pub finished: bool,
    pub finish_reason: Option<FinishReason>,
    pub prompt_tokens_consumed: usize,
    pub cached_prompt_tokens: usize,
    pub total_generated: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

/// Active resident request occupying one execution slot (`1..=max_active`).
#[derive(Debug, Clone)]
struct ResidentRequest {
    handle: RequestHandle,
    prompt_tokens: Vec<u32>,
    #[allow(dead_code)]
    message_cuts: Vec<MessageCut>,
    generated_tokens: Vec<u32>,
    max_output_tokens: usize,
    seed: u64,
    sampling: Option<ResolvedSamplingRequest>,
    core_parameters: Vec<(String, f32)>,
    core_parameters_staged: Vec<f32>,
    cache_salt: Option<String>,
    skip_prefix_cache_write: bool,
    consumed_tokens: usize,
    cached_prompt_tokens: usize,
    checkpoint_targets: Vec<(usize, RetentionRole)>,
    constrained: bool,
    has_host_stops: bool,
    needs_init: bool,
    needs_restore: bool,
    restore_snapshot: Option<SnapshotId>,
    needs_uma_restore: Option<SnapshotId>,
    needs_resume: bool,
    needs_terminal_snapshot: bool,
    terminal_snapshot: Option<SnapshotId>,
    preempting: bool,
    terminal_since_ns: u64,
    pinned_checkpoint: Option<CheckpointId>,
    /// Cached physical page IDs for `pinned_checkpoint` (updated only on admit & checkpoint publish;
    /// eliminates per-step `prefix_tree.full_page_chain()` Vec allocations!).
    pinned_pages: Vec<u32>,
    owned_pages: Vec<PageId>,
    service: RequestServiceState,
    acceptance: AcceptanceProfile,
    last_submitted_fence: u64,
    cancelled: bool,
}

#[derive(Debug, Clone)]
struct WaitingRequest {
    req: SchedulerRequest,
    waiting_ticket: Option<TicketId>,
    /// Cached prefix history (computed once lazily when `prefix_cache_enabled == true`,
    /// avoiding repeated BLAKE2b hashing on every `try_admit_waiting()` tick).
    prefix_history: Option<PrefixHistory>,
}

#[derive(Debug, Clone)]
struct CommittedExecution {
    plan: ScheduledPlan,
    fence: u64,
    participant_handles: Vec<RequestHandle>,
}

/// Summary counters exported to Prometheus metrics.
#[derive(Debug, Clone, Copy, Default)]
pub struct SchedulerMetricsSnapshot {
    pub active_requests: usize,
    pub queued_requests: usize,
    pub kv_pages_total: u32,
    pub kv_pages_used: u32,
    pub kv_used_bytes: u64,
    pub prefix_hits_total: u64,
    pub prefix_misses_total: u64,
    pub prefix_cache_reused_tokens_total: u64,
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub speculative_steps_total: u64,
    pub speculative_drafted_tokens_total: u64,
    pub speculative_accepted_tokens_total: u64,
    pub temper_restores_total: u64,
    pub temper_spills_total: u64,
    pub preemptions_total: u64,
    pub zero_copy_prefix_splits: u64,
}

/// Complete useful-work-per-second scheduler integrating `superalloy-temper` prefix cache,
/// GDSF-clock eviction, NVMe `HostStore`, and coalesced `RestoreTicketPool`.
pub struct UsefulWorkScheduler {
    pub policy: PolicyConfig,
    pub costs: CostCatalog,
    pub ledgers: RefreshLedgers,
    pub population_prior: PopulationPrior,
    pub prefix_tree: PrefixCheckpointTree,
    pub restore_tickets: RestoreTicketPool,
    pub wait_budget: WaitBudgetPolicy,
    host_store: Option<Box<dyn HostStore>>,
    offload_identity: OffloadIdentity,
    core_parameter_specs: Vec<CoreParameterSpec>,
    eos_token_ids: Vec<u32>,
    max_ngram_order: usize,
    catalog: Vec<CatalogProgram>,
    max_active: usize,
    max_sequence_tokens: usize,
    page_tokens: usize,
    page_bytes: u64,
    row_bytes: u64,
    max_decode_step_tokens: usize,
    queue_capacity: usize,
    next_generation: u64,
    now_ns: u64,
    free_slots: VecDeque<usize>,
    resident: BTreeMap<usize, ResidentRequest>,
    waiting: VecDeque<WaitingRequest>,
    inflight: VecDeque<CommittedExecution>,
    last_completed_fence: u64,
    last_completed_reason: SelectionReason,
    released_requests: u64,
    /// Fetched NVMe restore payloads awaiting UMA buffer writes before publication (C7).
    pending_temper_restores: Vec<PendingTemperRestore>,
    /// Pending UMA state-row snapshots to execute right after `complete()` before next step.
    pending_uma_snapshots: Vec<PendingUmaSnapshot>,
    /// Whether prefix caching (lookup, page-aligned checkpoint pauses, UMA snapshot/restore) is enabled.
    prefix_cache_enabled: bool,
    prefix_hits_total: u64,
    prefix_misses_total: u64,
    prefix_cache_reused_tokens_total: u64,
    prefill_tokens_total: u64,
    decode_tokens_total: u64,
    speculative_steps_total: u64,
    speculative_drafted_tokens_total: u64,
    speculative_accepted_tokens_total: u64,
    temper_restores_total: u64,
    temper_spills_total: u64,
    preemptions_total: u64,
    zero_copy_prefix_splits: u64,
    /// Map of pending restore ticket -> prefix history metadata needed to publish on completion.
    ticket_meta: HashMap<TicketId, ([u8; 16], Option<CheckpointId>)>,
    /// Map of pending row-only restore ticket -> compacted-ancestor split to execute once the
    /// runtime has materialized the continuation row into UMA `ContinuationPool`.
    pending_split_restores: HashMap<TicketId, CompactedSplitPlan>,
}

impl UsefulWorkScheduler {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_id: &str,
        graphs: &[GraphContract],
        max_active: usize,
        max_sequence_tokens: usize,
        page_tokens: usize,
        page_bytes: u64,
        row_bytes: u64,
        total_kv_pages: u32,
        first_snapshot_row: u32,
        total_snapshot_rows: u32,
        queue_capacity: usize,
        policy: PolicyConfig,
        host_store: Option<Box<dyn HostStore>>,
    ) -> Result<Self, ForgeError> {
        let max_prefill_chunk = match policy.max_prefill_chunk {
            Some(0) => {
                return Err(ForgeError::InvalidRequest(
                    "max_prefill_chunk must be >= 1".to_string(),
                ));
            }
            other => other,
        };
        let original_has_prefill = graphs
            .iter()
            .any(|g| ProgramKind::try_from(g.kind) == Ok(ProgramKind::Prefill));
        let original_has_terminal_prefill = graphs
            .iter()
            .any(|g| ProgramKind::try_from(g.kind) == Ok(ProgramKind::TerminalPrefill));
        let smallest_bucket_cap = |wanted: ProgramKind| -> Option<u64> {
            graphs
                .iter()
                .filter(|g| ProgramKind::try_from(g.kind) == Ok(wanted))
                .map(|g| g.token_capacity)
                .min()
        };
        let mut costs = CostCatalog::new(policy.estimate_ttl_ns);
        let mut catalog = Vec::with_capacity(graphs.len());
        let mut has_spec = false;
        let mut max_decode_step_tokens = 1usize;
        for (idx, g) in graphs.iter().enumerate() {
            let kind = ProgramKind::try_from(g.kind).unwrap_or(ProgramKind::Unspecified);
            if matches!(
                kind,
                ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill
            ) {
                if let Some(cap) = max_prefill_chunk {
                    if g.token_capacity as usize > cap {
                        continue;
                    }
                }
            }
            if kind == ProgramKind::Speculative && policy.mtp_draft_tokens != Some(0) {
                has_spec = true;
                let mut step_w = g
                    .verify_tokens
                    .map(|v| v as usize)
                    .or_else(|| g.draft_tokens.map(|d| (d as usize) + 1))
                    .unwrap_or(g.token_capacity as usize)
                    .max(1);
                if let Some(cap) = policy.mtp_draft_tokens {
                    step_w = step_w.min(cap.saturating_add(1));
                }
                max_decode_step_tokens = max_decode_step_tokens.max(step_w);
            }
            let key = GraphCostKey::from_contract(g);
            costs.register(key);
            catalog.push(CatalogProgram {
                program_index: idx,
                name: g.name.clone(),
                kind,
                contract: g.clone(),
                cost_key: key,
            });
        }

        if let Some(cap) = max_prefill_chunk {
            if original_has_prefill && !catalog.iter().any(|c| c.kind == ProgramKind::Prefill) {
                let smallest = smallest_bucket_cap(ProgramKind::Prefill).unwrap_or(0);
                return Err(ForgeError::Contract(format!(
                    "max_prefill_chunk={cap} eliminates all Prefill programs; smallest available Prefill bucket is {smallest} tokens"
                )));
            }
            if original_has_terminal_prefill
                && !catalog.iter().any(|c| c.kind == ProgramKind::TerminalPrefill)
            {
                let smallest = smallest_bucket_cap(ProgramKind::TerminalPrefill).unwrap_or(0);
                return Err(ForgeError::Contract(format!(
                    "max_prefill_chunk={cap} eliminates all TerminalPrefill programs; smallest available TerminalPrefill bucket is {smallest} tokens"
                )));
            }
        }

        let state_mode = if has_spec {
            StateMode::LearnedSpeculation
        } else {
            StateMode::Ordinary
        };
        let offload_identity = OffloadIdentity::derive(model_id, state_mode);
        let prefix_tree = PrefixCheckpointTree::new(
            if page_tokens == 0 {
                // Zero-KV diffusion cores (`total_kv_pages == 0`) never populate the prefix tree;
                // supply a non-zero nominal page size solely to satisfy the constructor invariant.
                64
            } else {
                page_tokens as u64
            },
            page_bytes.max(1),
            row_bytes.max(1),
            total_kv_pages,
            first_snapshot_row,
            total_snapshot_rows,
        )?;

        let free_slots: VecDeque<usize> = (1..=max_active).collect();

        Ok(Self {
            policy,
            costs,
            ledgers: RefreshLedgers::new(),
            population_prior: PopulationPrior::new(),
            prefix_tree,
            restore_tickets: RestoreTicketPool::new(),
            wait_budget: WaitBudgetPolicy::default(),
            host_store,
            offload_identity,
            core_parameter_specs: Vec::new(),
            eos_token_ids: Vec::new(),
            max_ngram_order: 1,
            catalog,
            max_active,
            max_sequence_tokens,
            page_tokens: page_tokens.max(1),
            page_bytes,
            row_bytes: row_bytes.max(1),
            max_decode_step_tokens,
            queue_capacity,
            next_generation: 1,
            now_ns: 0,
            free_slots,
            resident: BTreeMap::new(),
            waiting: VecDeque::new(),
            inflight: VecDeque::new(),
            last_completed_fence: 0,
            last_completed_reason: SelectionReason::Ordinary,
            released_requests: 0,
            pending_temper_restores: Vec::new(),
            pending_uma_snapshots: Vec::new(),
            prefix_cache_enabled: total_snapshot_rows > 0,
            prefix_hits_total: 0,
            prefix_misses_total: 0,
            prefix_cache_reused_tokens_total: 0,
            prefill_tokens_total: 0,
            decode_tokens_total: 0,
            speculative_steps_total: 0,
            speculative_drafted_tokens_total: 0,
            speculative_accepted_tokens_total: 0,
            temper_restores_total: 0,
            temper_spills_total: 0,
            preemptions_total: 0,
            zero_copy_prefix_splits: 0,
            ticket_meta: HashMap::new(),
            pending_split_restores: HashMap::new(),
        })
    }

    pub fn offload_identity(&self) -> OffloadIdentity {
        self.offload_identity
    }

    /// Enable or disable prefix caching (disabled automatically for models with un-paged local KV).
    pub fn with_prefix_cache_enabled(mut self, enabled: bool) -> Self {
        self.prefix_cache_enabled = enabled && self.prefix_tree.snapshots.total_count() > 0;
        self
    }

    pub fn prefix_cache_enabled(&self) -> bool {
        self.prefix_cache_enabled
    }

    /// True when one or more resident requests require a UMA state-row restore before execution.
    pub fn has_pending_uma_restores(&self) -> bool {
        self.resident
            .values()
            .any(|r| !r.cancelled && r.needs_uma_restore.is_some())
    }

    /// Drain all pending `(slot, snapshot_id)` UMA restore copies, marking each resident ready.
    pub fn take_pending_uma_restores(&mut self) -> Vec<(usize, SnapshotId)> {
        let mut out = Vec::new();
        for (&slot, r) in &mut self.resident {
            if !r.cancelled {
                if let Some(snap) = r.needs_uma_restore.take() {
                    out.push((slot, snap));
                }
            }
        }
        out
    }

    /// Drain all pending UMA snapshot copies queued by [`Self::complete`].
    pub fn drain_pending_uma_snapshots(&mut self) -> Vec<PendingUmaSnapshot> {
        std::mem::take(&mut self.pending_uma_snapshots)
    }

    /// Evict unpinned GDSF-clock checkpoints until at least one `SnapshotId` row is free.
    pub fn ensure_free_snapshot(&mut self, fence: u64) -> bool {
        let fence = Fence(fence);
        self.prefix_tree.advance_completed(fence);
        while self.prefix_tree.snapshots.free_count() == 0 {
            match self.prefix_tree.evict_one(fence) {
                Ok(Some(_)) => {
                    self.prefix_tree.advance_completed(fence);
                }
                _ => break,
            }
        }
        self.prefix_tree.snapshots.free_count() > 0
    }

    /// Attach declared [`CoreParameterSpec`] metadata from `ServingContract` so prefix hashing
    /// honors `affects_prefix_cache` and stage views index values by `parameter_index`.
    pub fn with_core_parameter_specs(mut self, specs: Vec<CoreParameterSpec>) -> Self {
        self.core_parameter_specs = specs;
        self
    }

    /// Attach EOS token IDs from `VocabContract.eos_token_ids` so multi-token speculative
    /// bursts trim any tokens at/after the first EOS cleanly.
    pub fn with_eos_token_ids(mut self, eos_token_ids: Vec<u32>) -> Self {
        self.eos_token_ids = eos_token_ids;
        self
    }

    /// Configure the maximum n-gram order (`max_ngram_order - 1` trailing tokens carried on
    /// [`ActiveRequestStageView::trailing_tokens`] and checkpoint nodes).
    pub fn with_max_ngram_order(mut self, max_ngram_order: usize) -> Self {
        self.max_ngram_order = max_ngram_order.max(1);
        self
    }

    pub fn set_core_parameter_specs(&mut self, specs: Vec<CoreParameterSpec>) {
        self.core_parameter_specs = specs;
    }

    pub fn core_parameter_specs(&self) -> &[CoreParameterSpec] {
        &self.core_parameter_specs
    }

    /// Compute the [`PrefixHistory`] for `(tokens, core_parameters)`, salting only by
    /// parameters where `affects_prefix_cache == true` (or all provided parameters when no
    /// specs are registered).
    pub fn prefix_history_for(
        &self,
        tokens: &[u32],
        core_parameters: &[(String, f32)],
    ) -> PrefixHistory {
        self.prefix_history_for_salt(tokens, core_parameters, None)
    }

    /// Compute the [`PrefixHistory`] with optional request-scoped `cache_salt` (`#1141`).
    pub fn prefix_history_for_salt(
        &self,
        tokens: &[u32],
        core_parameters: &[(String, f32)],
        cache_salt: Option<&str>,
    ) -> PrefixHistory {
        let prefix_params = self.prefix_cache_core_params(core_parameters);
        PrefixHistory::with_core_parameters_and_salt(
            self.offload_identity,
            tokens,
            &prefix_params,
            cache_salt,
        )
    }

    /// Reason of the most recently completed frame (for Prometheus `record_execution`, M3).
    #[inline]
    pub fn last_completed_reason(&self) -> SelectionReason {
        self.last_completed_reason
    }

    /// Drain the number of tracked requests actually retired/removed from the scheduler since
    /// the last call (ensures exact `tracked_ingress` accounting across in-flight cancels, M3).
    #[inline]
    pub fn take_released_count(&mut self) -> u64 {
        std::mem::take(&mut self.released_requests)
    }

    fn prefix_cache_core_params<'a>(
        &'a self,
        req_params: &'a [(String, f32)],
    ) -> Vec<(&'a str, f32)> {
        if self.core_parameter_specs.is_empty() {
            return req_params
                .iter()
                .map(|(name, val)| (name.as_str(), *val))
                .collect();
        }
        let mut out = Vec::new();
        for spec in &self.core_parameter_specs {
            if !spec.affects_prefix_cache {
                continue;
            }
            let val = req_params
                .iter()
                .find(|(n, _)| n == &spec.name)
                .map(|(_, v)| *v)
                .unwrap_or(spec.default_value);
            out.push((spec.name.as_str(), val));
        }
        out
    }

    fn stage_core_parameters(&self, req_params: &[(String, f32)]) -> Vec<f32> {
        if self.core_parameter_specs.is_empty() {
            return req_params.iter().map(|(_, v)| *v).collect();
        }
        let len = self
            .core_parameter_specs
            .iter()
            .map(|s| s.parameter_index as usize + 1)
            .max()
            .unwrap_or(0);
        let mut values = vec![0.0f32; len];
        for spec in &self.core_parameter_specs {
            let val = req_params
                .iter()
                .find(|(n, _)| n == &spec.name)
                .map(|(_, v)| *v)
                .unwrap_or(spec.default_value);
            values[spec.parameter_index as usize] = val;
        }
        values
    }

    pub fn active_count(&self) -> usize {
        self.resident.len()
    }

    pub fn queued_count(&self) -> usize {
        self.waiting.len()
    }

    pub fn inflight_count(&self) -> usize {
        self.inflight.len()
    }

    pub fn total_tracked_requests(&self) -> usize {
        self.resident.len() + self.waiting.len()
    }

    pub fn ingress_limit(&self) -> usize {
        self.queue_capacity + self.max_active
    }

    pub fn has_program_kind(&self, kind: ProgramKind) -> bool {
        self.catalog.iter().any(|p| p.kind == kind)
    }

    pub fn metrics_snapshot(&self) -> SchedulerMetricsSnapshot {
        let total = self.prefix_tree.pages.total_pages();
        let free = self.prefix_tree.pages.free_count() as u32;
        let used = total.saturating_sub(free);
        SchedulerMetricsSnapshot {
            active_requests: self.resident.len(),
            queued_requests: self.waiting.len(),
            kv_pages_total: total,
            kv_pages_used: used,
            kv_used_bytes: u64::from(used).saturating_mul(self.page_bytes),
            prefix_hits_total: self.prefix_hits_total,
            prefix_misses_total: self.prefix_misses_total,
            prefix_cache_reused_tokens_total: self.prefix_cache_reused_tokens_total,
            prefill_tokens_total: self.prefill_tokens_total,
            decode_tokens_total: self.decode_tokens_total,
            speculative_steps_total: self.speculative_steps_total,
            speculative_drafted_tokens_total: self.speculative_drafted_tokens_total,
            speculative_accepted_tokens_total: self.speculative_accepted_tokens_total,
            temper_restores_total: self.temper_restores_total,
            temper_spills_total: self.temper_spills_total,
            preemptions_total: self.preemptions_total,
            zero_copy_prefix_splits: self.zero_copy_prefix_splits,
        }
    }

    /// Total zero-copy compacted-ancestor prefix splits completed in place.
    pub fn zero_copy_prefix_splits(&self) -> u64 {
        self.zero_copy_prefix_splits
    }

    /// Enqueue a new incoming request, validating capacity bounds upfront.
    pub fn enqueue_request(&mut self, req: SchedulerRequest) -> Result<(), ForgeError> {
        if self.total_tracked_requests() >= self.ingress_limit() {
            return Err(ForgeError::Overloaded);
        }
        if req.prompt_tokens.is_empty() {
            return Err(ForgeError::InvalidRequest(
                "prompt must contain at least 1 token".to_string(),
            ));
        }
        let max_len = req.prompt_tokens.len() + req.max_output_tokens;
        if req.prompt_tokens.len() > self.max_sequence_tokens {
            return Err(ForgeError::Admission(format!(
                "prompt length {} exceeds max_sequence_tokens {}",
                req.prompt_tokens.len(),
                self.max_sequence_tokens
            )));
        }
        // Check initial reservation (prompt + 1 output page) cannot exceed entire pool!
        let required_pages = self.pages_for_tokens(req.prompt_tokens.len()) + 1;
        if required_pages > self.prefix_tree.pages.total_pages() as usize {
            return Err(ForgeError::Admission(format!(
                "request requires {required_pages} KV pages (prompt={} + 1 output page), exceeding total pool {}",
                req.prompt_tokens.len(),
                self.prefix_tree.pages.total_pages()
            )));
        }
        let _ = max_len;
        self.waiting.push_back(WaitingRequest {
            req,
            waiting_ticket: None,
            prefix_history: None,
        });
        Ok(())
    }

    /// Advance scheduler wall clock, poll `temper` NVMe restores, and run head-of-line-nonblocking
    /// admission into free slots.
    pub fn advance_to(&mut self, now_ns: u64) -> Result<(), ForgeError> {
        self.now_ns = self.now_ns.max(now_ns);
        self.poll_temper()?;
        self.try_admit_waiting()?;
        if self.resident.is_empty() && self.waiting.is_empty() && self.inflight.is_empty() {
            self.ledgers.on_idle();
        }
        Ok(())
    }

    /// Take fetched NVMe-restored checkpoint payloads so the runtime can write them into GPU UMA
    /// `KV_PAGES` + `ContinuationPool` buffers BEFORE calling [`Self::finish_temper_restore`] (C7).
    pub fn drain_pending_temper_restores(&mut self) -> Vec<PendingTemperRestore> {
        std::mem::take(&mut self.pending_temper_restores)
    }

    /// Finalize a fetched NVMe restore AFTER the runtime has written its KV/state bytes into UMA
    /// buffers (`write_ok == true`). Publishes into `prefix_tree` only on `write_ok`; retires
    /// pages and snapshot with zero leaks on any write or publish failure; unblocks waiters.
    pub fn finish_temper_restore(
        &mut self,
        restore: PendingTemperRestore,
        write_ok: bool,
    ) -> bool {
        let fence = Fence(self.last_completed_fence);
        let split_plan = self.pending_split_restores.remove(&restore.ticket_id);
        let mut published = false;
        if let Some(plan) = split_plan {
            // Zero-copy compacted-ancestor split: pages were conserved on the heir; only the
            // continuation row was restored into UMA `ContinuationPool`. Split in place once the
            // row write succeeded, or retire the allocated `SnapshotId` with zero leaks on any
            // write / heir-eviction / split error so the waiter falls back to normal restore/prefill.
            if write_ok && restore.pages.is_empty() {
                if self
                    .prefix_tree
                    .split_compacted_ancestor(
                        plan.key,
                        plan.heir_id,
                        plan.consumed_tokens,
                        restore.snapshot,
                        plan.retention_role,
                    )
                    .is_ok()
                {
                    self.zero_copy_prefix_splits += 1;
                    self.temper_restores_total += 1;
                    published = true;
                }
            }
        } else if write_ok {
            if let Some(bucket_digest) = restore.bucket_digest {
                // Only publish if not concurrently published and ancestor (if any) is still live.
                let already_present = self.prefix_tree.id_for_key(&restore.key).is_some();
                let ancestor_live = restore
                    .ancestor
                    .map(|aid| self.prefix_tree.get(aid).is_some())
                    .unwrap_or(true);
                if !already_present && ancestor_live {
                    if self
                        .prefix_tree
                        .publish(
                            restore.ancestor,
                            restore.key,
                            bucket_digest,
                            restore.pages.clone(),
                            restore.snapshot,
                            RetentionRole::Message,
                            fence,
                        )
                        .is_ok()
                    {
                        self.temper_restores_total += 1;
                        published = true;
                    }
                }
            }
        }
        if !published {
            // Retire pages + snapshot cleanly with zero leaks on write error, missing metadata,
            // duplicate key, mid-fetch ancestor eviction, or failed zero-copy split.
            self.prefix_tree
                .enqueue_retired(superalloy_temper::RetiredResources {
                    pages: restore.pages,
                    snapshot: Some(restore.snapshot),
                    retire_after: fence,
                });
            self.prefix_tree.advance_completed(fence);
        }
        // Unblock any waiting requests attached to this ticket so `try_admit_waiting()` can
        // immediately admit them against the newly populated UMA checkpoint (or fallback prefill).
        for w in &mut self.waiting {
            if w.waiting_ticket == Some(restore.ticket_id) {
                w.waiting_ticket = None;
            }
        }
        published
    }

    /// Poll `superalloy-temper` async `HostStore` events (`Stored`, `Fetched`, `FetchFailed`).
    pub fn poll_temper(&mut self) -> Result<(), ForgeError> {
        let Some(store) = self.host_store.as_mut() else {
            return Ok(());
        };
        let mut events = Vec::new();
        store.poll(&mut events)?;
        for ev in events {
            match ev {
                StoreEvent::Stored { .. } => {
                    self.temper_spills_total += 1;
                }
                StoreEvent::Deferred { .. } => {}
                StoreEvent::Fetched {
                    ticket_id,
                    key,
                    payload,
                } => {
                    if let Ok(completed) = self.restore_tickets.complete(ticket_id, Ok(payload)) {
                        let meta = self.ticket_meta.remove(&ticket_id);
                        match completed.result {
                            Ok(payload) => {
                                let (bucket_digest, ancestor) = match meta {
                                    Some((bd, anc)) => (Some(bd), anc),
                                    None => (None, None),
                                };
                                // C7: Do NOT publish into `prefix_tree` or unblock waiters until
                                // the runtime writes KV/state bytes into UMA buffers and calls
                                // `finish_temper_restore()`!
                                self.pending_temper_restores.push(PendingTemperRestore {
                                    ticket_id,
                                    key,
                                    bucket_digest,
                                    ancestor,
                                    payload,
                                    pages: completed.ticket.destination_pages,
                                    snapshot: completed.ticket.destination_snapshot,
                                });
                            }
                            Err(_) => {
                                let fence = Fence(self.last_completed_fence);
                                self.pending_split_restores.remove(&ticket_id);
                                self.prefix_tree.enqueue_retired(
                                    superalloy_temper::RetiredResources {
                                        pages: completed.ticket.destination_pages,
                                        snapshot: Some(completed.ticket.destination_snapshot),
                                        retire_after: fence,
                                    },
                                );
                                self.prefix_tree.advance_completed(fence);
                                for w in &mut self.waiting {
                                    if w.waiting_ticket == Some(ticket_id) {
                                        w.waiting_ticket = None;
                                    }
                                }
                            }
                        }
                    }
                }
                StoreEvent::FetchFailed {
                    ticket_id, error, ..
                } => {
                    let _ = self.ticket_meta.remove(&ticket_id);
                    self.pending_split_restores.remove(&ticket_id);
                    if let Ok(completed) = self.restore_tickets.complete(ticket_id, Err(error)) {
                        let fence = Fence(self.last_completed_fence);
                        self.prefix_tree.enqueue_retired(
                            superalloy_temper::RetiredResources {
                                pages: completed.ticket.destination_pages,
                                snapshot: Some(completed.ticket.destination_snapshot),
                                retire_after: fence,
                            },
                        );
                        self.prefix_tree.advance_completed(fence);
                    }
                    for w in &mut self.waiting {
                        if w.waiting_ticket == Some(ticket_id) {
                            w.waiting_ticket = None;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Head-of-line-nonblocking KV-byte + `SnapshotId` admission (`PLAN.md §4.C`).
    ///
    /// A blocked large prompt never stalls smaller queued requests behind it!
    pub fn try_admit_waiting(&mut self) -> Result<(), ForgeError> {
        let mut idx = 0usize;
        while idx < self.waiting.len() && !self.free_slots.is_empty() {
            if self.waiting[idx].waiting_ticket.is_some() {
                idx += 1;
                continue;
            }
            if !self.try_admit_waiting_at(idx)? {
                idx += 1;
            }
        }
        Ok(())
    }

    /// Attempt to admit `self.waiting[idx]`. Returns `Ok(true)` if the waiter was removed and
    /// admitted into `self.resident`, or `Ok(false)` if it remains queued (e.g. parked on a host
    /// restore ticket or waiting for free KV pages).
    ///
    /// Pins any matched GPU prefix checkpoint immediately after lookup so that eviction during
    /// host-store restore initiation or page reservation can never evict or compact the matched
    /// checkpoint out from under admission. Unpins cleanly on every non-admission exit path.
    fn try_admit_waiting_at(&mut self, idx: usize) -> Result<bool, ForgeError> {
        let prompt_len = self.waiting[idx].req.prompt_tokens.len();
        let max_lookup = if self.has_program_kind(ProgramKind::Resume) {
            prompt_len
        } else {
            prompt_len.saturating_sub(1)
        };

        // 1. Check UMA GPU prefix checkpoint tree first (capped to `prompt_len - 1` when no
        //    `Resume` program exists so `TerminalPrefill` always populates hidden state).
        //    Lazily hash & cache `PrefixHistory` ONCE per waiting request only when prefix
        //    caching is enabled (prevents BLAKE2b re-hashing storm for queued waiters!).
        let gpu_match = if self.prefix_cache_enabled && max_lookup > 0 {
            if self.waiting[idx].prefix_history.is_none() {
                let hist = self.prefix_history_for_salt(
                    &self.waiting[idx].req.prompt_tokens,
                    &self.waiting[idx].req.core_parameters,
                    self.waiting[idx].req.cache_salt.as_deref(),
                );
                self.waiting[idx].prefix_history = Some(hist);
            }
            let history = self.waiting[idx].prefix_history.as_ref().expect("cached");
            self.prefix_tree.lookup_up_to(history, max_lookup)
        } else {
            None
        };

        // Pin the matched GPU checkpoint BEFORE any eviction (`initiate_temper_restore` or
        // `ensure_free_pages`) so GDSF leaf removal / single-child ancestor compaction cannot
        // invalidate `gpu_match` before admission commits.
        let mut tentative_pin = if let Some(m) = gpu_match.as_ref() {
            self.prefix_tree.pin(m.id)?;
            Some(m.id)
        } else {
            None
        };

        let result = self.try_admit_waiting_with_pin(
            idx,
            prompt_len,
            max_lookup,
            gpu_match,
            &mut tentative_pin,
        );
        if let Some(cp_id) = tentative_pin {
            let _ = self.prefix_tree.unpin(cp_id);
        }
        result
    }

    fn try_admit_waiting_with_pin(
        &mut self,
        idx: usize,
        prompt_len: usize,
        max_lookup: usize,
        gpu_match: Option<superalloy_temper::CheckpointMatch>,
        tentative_pin: &mut Option<CheckpointId>,
    ) -> Result<bool, ForgeError> {
        let resident_consumed = gpu_match
            .as_ref()
            .map(|m| m.key.consumed_tokens)
            .unwrap_or(0);

        // 2. If `temper` NVMe store has a deeper prefix that passes WaitBudgetPolicy,
        //    attach/create a coalesced RestoreTicket instead of recomputing!
        //    Before paying KV page I/O, check whether a deeper compacted ancestor's KV pages
        //    are already resident inside a live heir: then restore ONLY the continuation row
        //    (zero KV page allocation, zero KV page I/O) and split the ancestor in place!
        if self.prefix_cache_enabled && max_lookup > 0 {
            // 2a. Find deepest compacted ancestor matching this prompt prefix, capped to
            //     `max_lookup` and strictly deeper than any direct GPU checkpoint hit.
            let split_match = if self.host_store.is_some() {
                if let Some(history) = self.waiting[idx].prefix_history.as_ref() {
                    self.lookup_compacted_for_prefix(history, max_lookup, resident_consumed)
                } else {
                    None
                }
            } else {
                None
            };
            // 2b. Raw host-store lookup (deepest record > resident_consumed, <= max_lookup).
            let raw_host_hit = if let (Some(store), Some(history)) = (
                self.host_store.as_mut(),
                self.waiting[idx].prefix_history.as_ref(),
            ) {
                store
                    .lookup(history, resident_consumed)
                    .filter(|hit| (hit.consumed_tokens as usize) <= max_lookup)
            } else {
                None
            };

            // 2c. Zero-copy compacted-ancestor split path.
            //
            // Cost tradeoff: a strictly deeper host record (`split_hit.consumed_tokens >
            // m.consumed_tokens`) recovers more prefix tokens than the compacted ancestor,
            // avoiding prefill of `m.consumed_tokens..split_hit.consumed_tokens`; that saved
            // compute outweighs the KV page I/O of a full host restore, so we fall through to
            // 2d. When the deepest host record IS the compacted ancestor (same key/depth),
            // restore only its continuation row and split it in place with zero KV page
            // allocation/I/O. A shallower host record cannot supply the ancestor's row, so it
            // also falls through to the normal restore path.
            if let (Some(m), Some(mut split_hit)) = (split_match, raw_host_hit.clone()) {
                let host_is_strictly_deeper =
                    split_hit.consumed_tokens > m.consumed_tokens;
                let host_is_the_compacted_ancestor =
                    split_hit.key == m.key && split_hit.consumed_tokens == m.consumed_tokens;
                if m.consumed_tokens > resident_consumed
                    && !host_is_strictly_deeper
                    && host_is_the_compacted_ancestor
                {
                    split_hit.restore_pages = 0;
                    split_hit.transfer_bytes = self.row_bytes;
                    let allowed = self
                        .wait_budget
                        .evaluate(
                            split_hit.transfer_bytes,
                            split_hit.consumed_tokens.saturating_sub(resident_consumed),
                        )
                        .allowed;
                    if allowed {
                        let req_id = self.waiting[idx].req.id;
                        let history = self
                            .waiting[idx]
                            .prefix_history
                            .clone()
                            .expect("cached prefix history");
                        let plan = CompactedSplitPlan {
                            key: m.key,
                            heir_id: m.heir_id,
                            consumed_tokens: m.consumed_tokens,
                            retention_role: m.retention_role,
                        };
                        if let Some(tid) = self.initiate_temper_restore(
                            req_id,
                            &history,
                            &split_hit,
                            gpu_match.as_ref().map(|m| m.id),
                            Some(plan),
                        )? {
                            self.waiting[idx].waiting_ticket = Some(tid);
                            return Ok(false);
                        }
                    }
                }
            }

            // 2d. Normal restore path (or transparent fallback after split failure).
            let host_hit = raw_host_hit.filter(|hit| {
                self.wait_budget
                    .evaluate(
                        hit.transfer_bytes,
                        hit.consumed_tokens.saturating_sub(resident_consumed),
                    )
                    .allowed
            });
            if let Some(hit) = host_hit {
                let req_id = self.waiting[idx].req.id;
                let history = self
                    .waiting[idx]
                    .prefix_history
                    .clone()
                    .expect("cached prefix history");
                if let Some(tid) = self.initiate_temper_restore(
                    req_id,
                    &history,
                    &hit,
                    gpu_match.as_ref().map(|m| m.id),
                    None,
                )? {
                    self.waiting[idx].waiting_ticket = Some(tid);
                    return Ok(false);
                }
            }
        }

        // 3. Reserve uncached prompt pages + 1 output page, evicting unpinned GDSF victims as needed.
        let pinned_pages = gpu_match
            .as_ref()
            .map(|m| m.full_page_chain.len())
            .unwrap_or(0);
        let needed_pages = (self.pages_for_tokens(prompt_len) + 1)
            .saturating_sub(pinned_pages)
            .max(1);
        if !self.ensure_free_pages(needed_pages)? {
            // Non-blocking: skip this request and inspect smaller requests behind it!
            return Ok(false);
        }

        let Some(owned_pages) = self.prefix_tree.pages.alloc(needed_pages) else {
            return Ok(false);
        };

        let waiting_item = self.waiting.remove(idx).expect("valid index");
        let slot = self.free_slots.pop_front().expect("checked non-empty");
        let generation = self.next_generation;
        self.next_generation += 1;

        let handle = RequestHandle {
            id: waiting_item.req.id,
            slot,
            generation,
        };

        let mut pinned_cp = None;
        let mut pinned_pages_cache = Vec::new();
        let mut needs_restore = false;
        let mut restore_snapshot = None;
        let mut needs_uma_restore = None;
        let mut needs_resume = false;
        if let Some(m) = gpu_match {
            // Transfer ownership of the tentative pin acquired before eviction.
            let cp_id = tentative_pin.take().expect("gpu_match was tentatively pinned");
            debug_assert_eq!(cp_id, m.id);
            let _ = self.prefix_tree.touch(cp_id);
            pinned_cp = Some(cp_id);
            pinned_pages_cache = m.full_page_chain.iter().map(|p| p.0).collect();
            self.prefix_hits_total += 1;
            self.prefix_cache_reused_tokens_total = self
                .prefix_cache_reused_tokens_total
                .saturating_add(resident_consumed);
            if self.has_program_kind(ProgramKind::Restore) {
                needs_restore = true;
                restore_snapshot = Some(m.snapshot);
            } else {
                needs_uma_restore = Some(m.snapshot);
            }
            if m.key.consumed_tokens as usize == prompt_len
                && self.has_program_kind(ProgramKind::Resume)
            {
                needs_resume = true;
            }
        } else {
            self.prefix_misses_total += 1;
        }

        let needs_init =
            !needs_restore && needs_uma_restore.is_none() && self.has_program_kind(ProgramKind::Init);
        let checkpoint_targets = if waiting_item.req.skip_prefix_cache_write {
            Vec::new()
        } else {
            self.compute_checkpoint_targets(
                prompt_len,
                resident_consumed as usize,
                &waiting_item.req.message_cuts,
            )
        };
        let core_parameters_staged =
            self.stage_core_parameters(&waiting_item.req.core_parameters);
        let resident = ResidentRequest {
            handle,
            prompt_tokens: waiting_item.req.prompt_tokens,
            message_cuts: waiting_item.req.message_cuts,
            generated_tokens: Vec::new(),
            max_output_tokens: waiting_item.req.max_output_tokens,
            seed: waiting_item.req.seed,
            sampling: waiting_item.req.sampling,
            core_parameters: waiting_item.req.core_parameters,
            core_parameters_staged,
            cache_salt: waiting_item.req.cache_salt,
            skip_prefix_cache_write: waiting_item.req.skip_prefix_cache_write,
            consumed_tokens: resident_consumed as usize,
            cached_prompt_tokens: resident_consumed as usize,
            checkpoint_targets,
            constrained: waiting_item.req.constrained,
            has_host_stops: waiting_item.req.has_host_stops,
            needs_init,
            needs_restore,
            restore_snapshot,
            needs_uma_restore,
            needs_resume,
            needs_terminal_snapshot: false,
            terminal_snapshot: None,
            preempting: false,
            terminal_since_ns: 0,
            pinned_checkpoint: pinned_cp,
            pinned_pages: pinned_pages_cache,
            owned_pages,
            service: RequestServiceState::new(self.now_ns),
            acceptance: AcceptanceProfile::from_population(&self.population_prior),
            last_submitted_fence: 0,
            cancelled: false,
        };
        self.resident.insert(slot, resident);
        Ok(true)
    }

    /// Find the deepest compacted ancestor for `history` up to `max_lookup` tokens that is
    /// strictly deeper than `deeper_than` and whose KV pages remain resident on a live heir.
    fn lookup_compacted_for_prefix(
        &self,
        history: &PrefixHistory,
        max_lookup: usize,
        deeper_than: u64,
    ) -> Option<CompactedBranchMatch> {
        if max_lookup < self.page_tokens {
            return None;
        }
        let max_tokens = max_lookup as u64;
        let mut boundary =
            ((max_lookup / self.page_tokens) * self.page_tokens) as u64;
        while boundary > 0 && boundary > deeper_than {
            if boundary <= max_tokens {
                if let Some(key) = history.key_at(boundary) {
                    if let Some(m) = self.prefix_tree.lookup_compacted_ancestor(&[key]) {
                        if m.consumed_tokens <= max_tokens {
                            return Some(m);
                        }
                    }
                }
            }
            boundary = boundary.saturating_sub(self.page_tokens as u64);
        }
        None
    }

    fn initiate_temper_restore(
        &mut self,
        request_id: u64,
        history: &PrefixHistory,
        hit: &HostHit,
        gpu_ancestor: Option<CheckpointId>,
        split: Option<CompactedSplitPlan>,
    ) -> Result<Option<TicketId>, ForgeError> {
        let req_id = TemperRequestId(request_id);
        let needed_pages = hit.restore_pages;
        if self.restore_tickets.get_by_key(&hit.key).is_none() {
            if !self.ensure_free_pages(needed_pages)?
                || self.prefix_tree.snapshots.free_count() == 0
            {
                return Ok(None);
            }
        }
        let tree = &mut self.prefix_tree;
        let attach = self.restore_tickets.attach_or_create(
            req_id,
            hit.key,
            gpu_ancestor,
            hit.transfer_bytes,
            || {
                let pages = tree.pages.alloc(needed_pages).ok_or_else(|| {
                    superalloy_temper::TemperError::Checkpoint(
                        "insufficient pages for restore".to_string(),
                    )
                })?;
                let snap = match tree.snapshots.alloc() {
                    Some(s) => s,
                    None => {
                        tree.pages.free_pages(pages);
                        return Err(superalloy_temper::TemperError::Checkpoint(
                            "insufficient snapshots for restore".to_string(),
                        ));
                    }
                };
                Ok((pages, snap))
            },
        );
        match attach {
            Ok(TicketAttach::Created(tid)) => {
                if let Some(bucket) = history.bucket_digest_at(hit.consumed_tokens) {
                    self.ticket_meta.insert(tid, (bucket, gpu_ancestor));
                }
                if let Some(plan) = split {
                    self.pending_split_restores.insert(tid, plan);
                }
                let fetch_result = match self.host_store.as_mut() {
                    Some(store) => store.fetch(hit, tid),
                    None => Ok(()),
                };
                if fetch_result.is_err() {
                    // Roll back the freshly created ticket's resources with zero leaks.
                    self.pending_split_restores.remove(&tid);
                    let _ = self.ticket_meta.remove(&tid);
                    if let Ok(completed) = self
                        .restore_tickets
                        .complete(tid, Err("host store fetch submission failed".to_string()))
                    {
                        let fence = Fence(self.last_completed_fence);
                        self.prefix_tree.enqueue_retired(
                            superalloy_temper::RetiredResources {
                                pages: completed.ticket.destination_pages,
                                snapshot: Some(completed.ticket.destination_snapshot),
                                retire_after: fence,
                            },
                        );
                        self.prefix_tree.advance_completed(fence);
                    }
                    return Ok(None);
                }
                Ok(Some(tid))
            }
            Ok(TicketAttach::JoinedExisting(tid)) => {
                if let Some(plan) = split {
                    let has_pages = self
                        .restore_tickets
                        .get_by_id(tid)
                        .map(|t| !t.destination_pages.is_empty())
                        .unwrap_or(true);
                    if !has_pages && !self.pending_split_restores.contains_key(&tid) {
                        self.pending_split_restores.insert(tid, plan);
                    }
                }
                Ok(Some(tid))
            }
            Err(_) => Ok(None),
        }
    }

    /// Grow KV pages ahead of decode rounds (including any currently in-flight pipelined decode
    /// frames); if memory is exhausted after GDSF eviction, preempt the newest eligible idle
    /// decoder via terminal checkpoint and re-enqueue at head.
    pub fn ensure_decode_page_growth(&mut self) -> Result<bool, ForgeError> {
        let mut need_growth: Vec<(usize, usize)> = Vec::new();
        for (&slot, req) in &self.resident {
            if req.cancelled || req.needs_terminal_snapshot || req.remaining_prompt() > 0 {
                continue;
            }
            let inflight_decode_tokens: usize = self
                .inflight
                .iter()
                .flat_map(|c| c.plan.lanes.iter())
                .filter(|l| l.request_id == req.handle.id && l.generation == req.handle.generation)
                .map(|l| match l.phase {
                    PlannedPhase::Decode { width } => width,
                    _ => 0,
                })
                .sum();
            let total_tokens = req.consumed_tokens
                + req.generated_tokens.len()
                + inflight_decode_tokens
                + self.max_decode_step_tokens;
            let needed = self.pages_for_tokens(total_tokens);
            let have = req.pinned_pages.len() + req.owned_pages.len();
            if have < needed {
                need_growth.push((slot, needed - have));
            }
        }

        let mut preempted_any = false;
        for (slot, missing) in need_growth {
            for _ in 0..missing {
                if !self.ensure_free_pages(1)? {
                    // Memory-repair preemption: pick newest idle decoder other than `slot`.
                    if self.preempt_newest_decoder(Some(slot)) {
                        preempted_any = true;
                    }
                    break;
                }
                if let Some(pages) = self.prefix_tree.pages.alloc(1) {
                    if let Some(req) = self.resident.get_mut(&slot) {
                        req.owned_pages.extend(pages);
                    } else {
                        self.prefix_tree.pages.free_pages(pages);
                    }
                }
            }
        }
        Ok(preempted_any)
    }

    /// Preempt the newest eligible idle decoder so its execution pages can be reclaimed via
    /// terminal checkpoint and readmitted at queue head with its full generated history.
    ///
    /// C2: NEVER removes or frees a resident whose `last_submitted_fence > last_completed_fence`!
    pub fn preempt_newest_decoder(&mut self, exclude_slot: Option<usize>) -> bool {
        let completed_fence = self.last_completed_fence;
        let victim_slot = self
            .resident
            .values()
            .filter(|r| {
                Some(r.handle.slot) != exclude_slot
                    && !r.cancelled
                    && !r.preempting
                    && !r.needs_terminal_snapshot
                    && r.remaining_prompt() == 0
                    && r.last_submitted_fence <= completed_fence
            })
            .max_by_key(|r| r.handle.generation)
            .map(|r| r.handle.slot);

        let Some(slot) = victim_slot else {
            return false;
        };

        if self.has_program_kind(ProgramKind::Snapshot)
            && self.arm_terminal_snapshot(slot, self.last_completed_fence)
        {
            if let Some(r) = self.resident.get_mut(&slot) {
                r.preempting = true;
            }
            self.preemptions_total += 1;
            return true;
        }

        // If the loaded core has no Snapshot program (or all snapshot rows are pinned/exhausted),
        // immediately release and re-enqueue at head (safe because victim selection guaranteed
        // `r.last_submitted_fence <= last_completed_fence`).
        if let Some(r) = self.resident.remove(&slot) {
            debug_assert!(r.last_submitted_fence <= self.last_completed_fence);
            self.release_resident_resources(&r, Fence(self.last_completed_fence));
            self.free_slots.push_back(slot);
            self.requeue_preempted(r);
            self.preemptions_total += 1;
            return true;
        }
        false
    }

    fn requeue_preempted(&mut self, r: ResidentRequest) {
        let mut full_prompt = r.prompt_tokens;
        full_prompt.extend_from_slice(&r.generated_tokens);
        let remaining_budget = r.max_output_tokens.saturating_sub(r.generated_tokens.len());
        // Derive deterministic continuation seed from `(seed, generated_count)`.
        let derived_seed = r
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(r.generated_tokens.len() as u64);
        self.waiting.push_front(WaitingRequest {
            req: SchedulerRequest {
                id: r.handle.id,
                prompt_tokens: full_prompt,
                message_cuts: Vec::new(),
                max_output_tokens: remaining_budget.max(1),
                seed: derived_seed,
                sampling: r.sampling,
                core_parameters: r.core_parameters,
                cache_salt: r.cache_salt,
                skip_prefix_cache_write: r.skip_prefix_cache_write,
                constrained: r.constrained,
                has_host_stops: r.has_host_stops,
                arrival_ns: self.now_ns,
            },
            waiting_ticket: None,
            prefix_history: None,
        });
    }

    /// Evict unpinned GDSF-clock checkpoints until at least `needed_pages` are free
    /// (subject to fence retirement).
    fn ensure_free_pages(&mut self, needed_pages: usize) -> Result<bool, ForgeError> {
        let fence = Fence(self.last_completed_fence);
        while self.prefix_tree.pages.free_count() < needed_pages {
            let Some(_action) = self.prefix_tree.evict_one(fence)? else {
                break;
            };
            self.prefix_tree.advance_completed(fence);
        }
        Ok(self.prefix_tree.pages.free_count() >= needed_pages)
    }

    /// Select the next [`ScheduledPlan`] using useful-work-per-second scoring, projected
    /// service states across any in-flight frame, and feedback gating.
    pub fn plan(&self) -> Option<ScheduledPlan> {
        if self.resident.is_empty() || self.inflight.len() >= 2 {
            return None;
        }
        // Never overlap any new frame behind an exclusive (`requires_empty_window`) in-flight frame
        // (such as Discovery, TimingRefresh, AcceptanceLearning, Prefill, constrained, or host-synced decode).
        if self.inflight.iter().any(|f| f.plan.requires_empty_window) {
            return None;
        }

        // H2: compute projected wall clock ONCE across in-flight frames (never N× across residents).
        let total_inflight_ns: u64 = self
            .inflight
            .iter()
            .fold(0u64, |acc, f| acc.saturating_add(f.plan.estimated_duration_ns));
        let base_proj_now_ns = self.now_ns.saturating_add(total_inflight_ns);
        let mut views: Vec<RunnableRequestView> = Vec::with_capacity(self.resident.len());

        for r in self.resident.values() {
            if r.cancelled || r.needs_uma_restore.is_some() {
                continue;
            }
            let mut svc = r.service.clone();
            let mut rem_output = r.remaining_output();
            let mut inflight_decode_tokens = 0usize;
            let mut inflight_prefill_tokens = 0usize;
            let mut inflight_terminal_prefill = false;
            let mut step_now_ns = self.now_ns;
            for inflight in &self.inflight {
                let dt_ms = (inflight.plan.estimated_duration_ns as f64) / 1_000_000.0;
                step_now_ns = step_now_ns.saturating_add(inflight.plan.estimated_duration_ns);
                if let Some(lane) = inflight
                    .plan
                    .lanes
                    .iter()
                    .find(|l| l.request_id == r.handle.id && l.generation == r.handle.generation)
                {
                    svc = svc.projected(
                        dt_ms,
                        lane.expected_tokens as f64,
                        matches!(lane.phase, PlannedPhase::Decode { .. }),
                        step_now_ns,
                        self.policy.adaptation_ms,
                    );
                    match lane.phase {
                        PlannedPhase::Decode { width } => {
                            rem_output = rem_output.saturating_sub(width);
                            inflight_decode_tokens = inflight_decode_tokens.saturating_add(width);
                        }
                        PlannedPhase::Prefill { tokens, terminal } => {
                            inflight_prefill_tokens = inflight_prefill_tokens.saturating_add(tokens);
                            if terminal {
                                inflight_terminal_prefill = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if inflight_terminal_prefill {
                continue;
            }

            let proj_consumed = (r.consumed_tokens + inflight_prefill_tokens).min(r.prompt_tokens.len());
            // If an in-flight Prefill frame will land on a checkpoint target, pause planning for
            // this slot until that frame completes and its UMA state row is safely snapshotted!
            let inflight_hits_checkpoint = inflight_prefill_tokens > 0
                && r.checkpoint_targets
                    .iter()
                    .any(|&(off, _)| off > r.consumed_tokens && off <= proj_consumed);
            if inflight_hits_checkpoint {
                continue;
            }

            let proj_remaining_prompt = r.prompt_tokens.len().saturating_sub(proj_consumed);
            let next_checkpoint_target = r
                .checkpoint_targets
                .iter()
                .map(|&(off, _)| off)
                .find(|&off| off > proj_consumed);

            // Safety guards for 2-frame pipelining:
            // 1. If a decoder has not yet emitted its first token (`generated_tokens.is_empty()`),
            //    keep that single bootstrap step at `inflight == 1` so KV position projection stays exact.
            // 2. If KV memory is exhausted and this decoder still lacks physical pages for the next
            //    step (because C2 preemption waits for GPU idle), require empty window so the
            //    pipeline drains and `preempt_newest_decoder` can reclaim pages cleanly.
            let kv_needed_for_next = r.consumed_tokens
                + r.generated_tokens.len().saturating_sub(1)
                + inflight_decode_tokens
                + self.max_decode_step_tokens;
            let lacks_kv_pages = proj_remaining_prompt == 0
                && (r.pinned_pages.len() + r.owned_pages.len())
                    < self.pages_for_tokens(kv_needed_for_next);
            let bootstrap_first_token = proj_remaining_prompt == 0 && r.generated_tokens.is_empty();

            let view_idx = views.len();
            views.push(RunnableRequestView {
                index: view_idx,
                request_id: r.handle.id,
                slot: r.handle.slot,
                generation: r.handle.generation,
                needs_init: r.needs_init,
                needs_restore: r.needs_restore,
                needs_resume: r.needs_resume,
                needs_terminal_snapshot: r.needs_terminal_snapshot,
                terminal_since_ns: r.terminal_since_ns,
                consumed_tokens: proj_consumed,
                remaining_prompt_tokens: proj_remaining_prompt,
                next_checkpoint_target,
                remaining_output_budget: rem_output,
                constrained: r.constrained,
                has_host_stops: r.has_host_stops,
                has_host_pending_tokens: lacks_kv_pages || bootstrap_first_token,
                service: svc,
                acceptance: r.acceptance.clone(),
            });
        }

        let plan = select_plan(
            &self.catalog,
            &views,
            &self.costs,
            &self.ledgers,
            &self.policy,
            base_proj_now_ns,
            self.inflight.len(),
        )?;
        // Phase transitions require draining outstanding frames first (matching executor guard).
        if let Some(last) = self.inflight.back() {
            if last.plan.kind != plan.kind {
                return None;
            }
        }
        Some(plan)
    }

    /// Commit an immutable [`ScheduledPlan`] at GPU fence `fence` without re-running selection.
    pub fn commit(&mut self, plan: &ScheduledPlan, fence: u64) -> Result<(), ForgeError> {
        if plan.requires_empty_window && !self.inflight.is_empty() {
            return Err(ForgeError::Contract(
                "cannot commit feedback-dependent plan with in-flight work".to_string(),
            ));
        }

        // Validate lane ownership and generations.
        for lane in &plan.lanes {
            let res = self.resident.get(&lane.slot).ok_or_else(|| {
                ForgeError::Contract(format!(
                    "committed lane slot {} is not resident",
                    lane.slot
                ))
            })?;
            if res.handle.id != lane.request_id || res.handle.generation != lane.generation {
                return Err(ForgeError::Contract(format!(
                    "committed lane generation mismatch on slot {}",
                    lane.slot
                )));
            }
        }

        for lane in &plan.lanes {
            if let Some(res) = self.resident.get_mut(&lane.slot) {
                res.last_submitted_fence = fence;
            }
        }

        self.costs.record_attempt(plan.cost_key, self.now_ns);
        match plan.reason {
            SelectionReason::TimingRefresh => self.ledgers.timing.start_episode(),
            SelectionReason::AcceptanceLearning => self.ledgers.acceptance.start_episode(),
            SelectionReason::Ordinary | SelectionReason::Discovery => {}
        }

        let participant_handles: Vec<RequestHandle> =
            self.resident.values().map(|r| r.handle).collect();
        self.inflight.push_back(CommittedExecution {
            plan: plan.clone(),
            fence,
            participant_handles,
        });
        Ok(())
    }

    /// Process validated GPU completion records for `fence`, updating cost estimates,
    /// acceptance profiles, exploration ledgers, service history, and returning generated bursts.
    pub fn complete(
        &mut self,
        fence: u64,
        records: &[CompletionRecord],
        timing: FrameTiming,
        now_ns: u64,
    ) -> Result<Vec<GeneratedBurst>, ForgeError> {
        self.now_ns = self.now_ns.max(now_ns);
        let committed = self.inflight.pop_front().ok_or_else(|| {
            ForgeError::Contract(format!("completion for fence {fence} with empty inflight queue"))
        })?;
        if committed.fence != fence {
            return Err(ForgeError::Contract(format!(
                "out-of-order completion: got fence {fence}, expected {}",
                committed.fence
            )));
        }

        self.last_completed_fence = self.last_completed_fence.max(fence);
        self.last_completed_reason = committed.plan.reason;
        self.prefix_tree
            .advance_completed(Fence(self.last_completed_fence));

        // 1. Update duration estimator. (Exploration ledgers update right after Step 2 so
        //    AcceptanceLearning probes can be charged strictly on net excess GPU cost over
        //    counterfactual ordinary decode using actual emitted tokens.)
        let raw_gpu_ns = timing.gpu_duration_ns;
        let credited_ns = if timing.was_isolated {
            raw_gpu_ns.max(timing.wall_duration_ns)
        } else {
            raw_gpu_ns
        };
        if raw_gpu_ns > 0 {
            let prefill_fill: u64 = committed
                .plan
                .lanes
                .iter()
                .map(|l| match l.phase {
                    PlannedPhase::Prefill { tokens, .. } => tokens as u64,
                    _ => 0,
                })
                .sum();
            let fill = if prefill_fill > 0 {
                prefill_fill
            } else {
                committed.plan.cost_key.token_capacity
            };
            self.costs
                .observe_with_fill(committed.plan.cost_key, raw_gpu_ns, 0, fill, self.now_ns);
        }

        // 2. Apply lane transitions & collect committed token deltas per request.
        let mut committed_tokens_by_id: HashMap<u64, f64> = HashMap::new();
        let mut probe_emitted_tokens: u64 = 0;
        let mut bursts = Vec::new();
        let mut slots_to_retire: Vec<(usize, bool)> = Vec::new();
        let mut slots_needing_terminal_snapshot: Vec<usize> = Vec::new();
        let mut checkpoints_to_publish: Vec<(usize, usize, RetentionRole)> = Vec::new();

        let has_snapshot_prog = self.has_program_kind(ProgramKind::Snapshot);
        let prefix_cache_enabled = self.prefix_cache_enabled;
        for (lane_idx, lane) in committed.plan.lanes.iter().enumerate() {
            let Some(res) = self.resident.get_mut(&lane.slot) else {
                continue;
            };
            if res.handle.generation != lane.generation {
                continue;
            }
            // Under 2-frame pipelining, if an earlier frame already finished (EOS/length) or
            // cancelled this request while a subsequent frame was in-flight, ignore the trailing
            // frame's tokens so we never emit post-EOS/post-cancel bursts or double-retire.
            if res.cancelled {
                continue;
            }
            if res.needs_terminal_snapshot && !matches!(lane.phase, PlannedPhase::Snapshot) {
                continue;
            }
            let rec = records
                .iter()
                .find(|r| r.lane == lane_idx && r.status != CompletionStatus::Inactive)
                .or_else(|| records.get(lane_idx));

            match lane.phase {
                PlannedPhase::Init => {
                    res.needs_init = false;
                }
                PlannedPhase::Restore => {
                    res.needs_restore = false;
                    res.restore_snapshot = None;
                }
                PlannedPhase::Snapshot => {
                    let was_preempt = res.preempting;
                    res.needs_terminal_snapshot = false;
                    // Keep `res.terminal_snapshot` populated until `release_resident_resources`
                    // retires it behind `Fence(fence)`.
                    slots_to_retire.push((lane.slot, was_preempt));
                }
                PlannedPhase::Prefill { tokens, terminal } => {
                    res.consumed_tokens = (res.consumed_tokens + tokens).min(res.prompt_tokens.len());
                    self.prefill_tokens_total =
                        self.prefill_tokens_total.saturating_add(tokens as u64);
                    if !terminal && prefix_cache_enabled && !res.cancelled {
                        if let Some(pos) = res
                            .checkpoint_targets
                            .iter()
                            .position(|&(off, _)| off == res.consumed_tokens)
                        {
                            let (off, role) = res.checkpoint_targets[pos];
                            res.checkpoint_targets.retain(|&(t, _)| t > off);
                            checkpoints_to_publish.push((lane.slot, off, role));
                        }
                    }
                    let mut emitted = Vec::new();
                    let mut finished = false;
                    let mut finish_reason = None;
                    if terminal {
                        if let Some(r) = rec {
                            if r.status != CompletionStatus::Inactive && !r.tokens.is_empty() {
                                emitted = r.tokens.clone();
                                let rem = res.remaining_output();
                                if emitted.len() > rem {
                                    emitted.truncate(rem);
                                }
                                if !self.eos_token_ids.is_empty() {
                                    if let Some(eos_pos) =
                                        emitted.iter().position(|t| self.eos_token_ids.contains(t))
                                    {
                                        emitted.truncate(eos_pos);
                                        finished = true;
                                        finish_reason = Some(FinishReason::Stop);
                                    }
                                }
                                res.generated_tokens.extend_from_slice(&emitted);
                                self.decode_tokens_total = self
                                    .decode_tokens_total
                                    .saturating_add(emitted.len() as u64);
                            }
                            match r.status {
                                CompletionStatus::StoppedEos => {
                                    finished = true;
                                    finish_reason = Some(FinishReason::Stop);
                                }
                                CompletionStatus::StoppedLength => {
                                    finished = true;
                                    finish_reason = Some(FinishReason::Length);
                                }
                                _ => {}
                            }
                        }
                        if res.generated_tokens.len() >= res.max_output_tokens {
                            finished = true;
                            finish_reason.get_or_insert(FinishReason::Length);
                        }
                    }
                    committed_tokens_by_id
                        .insert(res.handle.id, (tokens + emitted.len()) as f64);

                    if !emitted.is_empty() || finished {
                        bursts.push(GeneratedBurst {
                            handle: res.handle,
                            fence,
                            tokens: emitted,
                            finished,
                            finish_reason,
                            prompt_tokens_consumed: res.consumed_tokens,
                            cached_prompt_tokens: res.cached_prompt_tokens,
                            total_generated: res.generated_tokens.len(),
                        });
                    }
                    if finished {
                        if has_snapshot_prog {
                            slots_needing_terminal_snapshot.push(lane.slot);
                        } else {
                            slots_to_retire.push((lane.slot, false));
                        }
                    }
                }
                PlannedPhase::Decode { .. } | PlannedPhase::Resume => {
                    let planned_width = match lane.phase {
                        PlannedPhase::Decode { width } => width,
                        _ => 1,
                    };
                    res.needs_resume = false;
                    let mut emitted = Vec::new();
                    let mut finished = false;
                    let mut finish_reason = None;
                    let mut hit_eos = false;
                    let mut offered_drafts_in_step = 0u64;

                    if let Some(r) = rec {
                        if r.status != CompletionStatus::Inactive {
                            emitted = r.tokens.clone();
                            // Cap emitted tokens to remaining output budget.
                            let rem = res.remaining_output();
                            if emitted.len() > rem {
                                emitted.truncate(rem);
                            }
                            // Trim any tokens at/after the first EOS token in the burst.
                            if !self.eos_token_ids.is_empty() {
                                if let Some(eos_pos) =
                                    emitted.iter().position(|t| self.eos_token_ids.contains(t))
                                {
                                    emitted.truncate(eos_pos);
                                    hit_eos = true;
                                    finished = true;
                                    finish_reason = Some(FinishReason::Stop);
                                }
                            }
                            res.generated_tokens.extend_from_slice(&emitted);
                            self.decode_tokens_total = self
                                .decode_tokens_total
                                .saturating_add(emitted.len() as u64);

                            let (eff_offered, eff_accepted) = if r.offered_drafts > 0 {
                                (r.offered_drafts as usize, r.accepted_drafts as usize)
                            } else if committed.plan.kind == ProgramKind::Speculative
                                && planned_width > 1
                            {
                                let drafted = planned_width - 1;
                                let total_valid = emitted.len() + usize::from(hit_eos);
                                let accepted = total_valid.saturating_sub(1).min(drafted);
                                (drafted, accepted)
                            } else {
                                (0, 0)
                            };
                            if !emitted.is_empty() {
                                // Age acceptance weights on EVERY decode step (including ordinary
                                // Decode fallback) so stale rejections decay (half-life 32) and
                                // requests can recover back to Speculative!
                                res.acceptance.age(emitted.len() as u64);
                            }
                            if eff_offered > 0 {
                                offered_drafts_in_step = eff_offered as u64;
                                res.acceptance.observe_binary(
                                    eff_offered,
                                    eff_accepted,
                                    hit_eos
                                        || matches!(
                                            r.status,
                                            CompletionStatus::StoppedEos
                                                | CompletionStatus::StoppedLength
                                        ),
                                    &mut self.population_prior,
                                );
                            }
                            match r.status {
                                CompletionStatus::StoppedEos => {
                                    finished = true;
                                    finish_reason = Some(FinishReason::Stop);
                                }
                                CompletionStatus::StoppedLength => {
                                    finished = true;
                                    finish_reason = Some(FinishReason::Length);
                                }
                                _ => {}
                            }
                        }
                    }
                    if committed.plan.kind == ProgramKind::Speculative {
                        self.speculative_steps_total =
                            self.speculative_steps_total.saturating_add(1);
                        let drafted = if offered_drafts_in_step > 0 {
                            offered_drafts_in_step
                        } else {
                            planned_width.saturating_sub(1) as u64
                        };
                        let accepted = (emitted.len() + usize::from(hit_eos)) as u64;
                        self.speculative_drafted_tokens_total = self
                            .speculative_drafted_tokens_total
                            .saturating_add(drafted);
                        self.speculative_accepted_tokens_total = self
                            .speculative_accepted_tokens_total
                            .saturating_add(accepted);
                    }
                    probe_emitted_tokens = probe_emitted_tokens
                        .saturating_add((emitted.len() + usize::from(hit_eos)) as u64);
                    if res.generated_tokens.len() >= res.max_output_tokens {
                        finished = true;
                        finish_reason.get_or_insert(FinishReason::Length);
                    }
                    committed_tokens_by_id.insert(res.handle.id, emitted.len() as f64);
                    bursts.push(GeneratedBurst {
                        handle: res.handle,
                        fence,
                        tokens: emitted,
                        finished,
                        finish_reason,
                        prompt_tokens_consumed: res.consumed_tokens,
                        cached_prompt_tokens: res.cached_prompt_tokens,
                        total_generated: res.generated_tokens.len(),
                    });
                    if finished {
                        if has_snapshot_prog {
                            slots_needing_terminal_snapshot.push(lane.slot);
                        } else {
                            slots_to_retire.push((lane.slot, false));
                        }
                    }
                }
            }
        }

        // Allocate real destination `SnapshotId`s for slots entering `ProgramKind::Snapshot`.
        // If all snapshot rows are pinned/exhausted, fall back to direct retirement instead of
        // dispatching a GPU `Snapshot` into immutable null row 0.
        for slot in slots_needing_terminal_snapshot {
            if !self.arm_terminal_snapshot(slot, fence) {
                slots_to_retire.push((slot, false));
            }
        }

        // 2a. Update exploration ledgers (using measured counterfactual decode excess for
        //     AcceptanceLearning probes, floored at `ACCEPTANCE_PROBE_MIN_CHARGE_NS` capped by
        //     `spec_ns` so profitable probes stay gently rate-limited while re-arming in ~3-4 steps).
        match committed.plan.reason {
            SelectionReason::Ordinary => {
                self.ledgers.record_ordinary(credited_ns, raw_gpu_ns.max(1));
            }
            SelectionReason::TimingRefresh => {
                self.ledgers.timing.finish_episode(credited_ns);
            }
            SelectionReason::AcceptanceLearning => {
                let active_decoders = self
                    .resident
                    .values()
                    .filter(|r| !r.cancelled && r.remaining_prompt() == 0)
                    .count()
                    .max(committed.plan.lanes.len());
                let decode_tps_per_ns = self
                    .best_counterfactual_decode_throughput(active_decoders)
                    .and_then(|(dec_lanes, dec_ns)| {
                        if dec_lanes > 0 && dec_ns > 0 {
                            Some((dec_lanes as f64) / (dec_ns as f64))
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0.0);
                // Compare probe throughput against the better of ordinary Decode and the actual
                // displaced ordinary winner (e.g., `spec_b8_d2` displaced by a `spec_b8_d3` probe).
                let baseline_tps_per_ns =
                    decode_tps_per_ns.max(committed.plan.displaced_tokens_per_ns);
                let charge_ns = if baseline_tps_per_ns > 0.0 {
                    let spec_ns = raw_gpu_ns as f64;
                    let equiv_ns = (probe_emitted_tokens as f64) / baseline_tps_per_ns;
                    let excess_ns = if equiv_ns >= spec_ns {
                        0u64
                    } else {
                        (spec_ns - equiv_ns).round() as u64
                    };
                    let floor_ns = ACCEPTANCE_PROBE_MIN_CHARGE_NS.min(raw_gpu_ns.max(1));
                    excess_ns.max(floor_ns)
                } else {
                    raw_gpu_ns.max(1)
                };
                self.ledgers.acceptance.finish_episode(charge_ns);
            }
            SelectionReason::Discovery => {}
        }

        // 2b. Publish page-aligned prefill checkpoints reached in this frame and queue UMA snapshots.
        for (slot, consumed, role) in checkpoints_to_publish {
            self.publish_resident_prefill_checkpoint(slot, consumed, role, fence)?;
        }

        // 3. Update service history across all participants of this interval.
        let interval_ms = (credited_ns.max(1) as f64) / 1_000_000.0;
        for h in committed.participant_handles {
            if let Some(res) = self.resident.get_mut(&h.slot) {
                if res.handle.generation == h.generation && !res.cancelled {
                    let toks = committed_tokens_by_id
                        .get(&h.id)
                        .copied()
                        .unwrap_or(0.0);
                    let is_decode_step = matches!(
                        committed.plan.kind,
                        ProgramKind::Decode
                            | ProgramKind::Speculative
                            | ProgramKind::Mixed
                            | ProgramKind::Resume
                    );
                    res.service.record_interval(
                        fence,
                        interval_ms,
                        toks,
                        is_decode_step,
                        self.policy.adaptation_ms,
                    );
                }
            }
        }

        // 4. Retire finished/preempted slots behind `fence`.
        // Under 2-frame pipelining, if a later frame (`last_submitted_fence > fence`) is still
        // executing on GPU for this slot (e.g., Frame 0 hit EOS while Frame 1 was already queued),
        // defer slot & KV page reclamation until that later fence completes (`cancelled_ready`).
        for (slot, requeue) in slots_to_retire {
            let still_inflight = self
                .resident
                .get(&slot)
                .map(|r| r.last_submitted_fence > fence)
                .unwrap_or(false);
            if still_inflight {
                if let Some(r) = self.resident.get_mut(&slot) {
                    r.cancelled = true;
                }
                continue;
            }
            if let Some(r) = self.resident.remove(&slot) {
                self.release_resident_resources(&r, Fence(fence));
                self.free_slots.push_back(slot);
                if requeue && !r.cancelled {
                    self.requeue_preempted(r);
                } else {
                    self.released_requests += 1;
                }
            }
        }

        // 5. Also release any cancelled requests whose last submitted fence has now completed.
        let cancelled_ready: Vec<usize> = self
            .resident
            .iter()
            .filter(|(_, r)| r.cancelled && r.last_submitted_fence <= fence)
            .map(|(&s, _)| s)
            .collect();
        for slot in cancelled_ready {
            if let Some(r) = self.resident.remove(&slot) {
                self.release_resident_resources(&r, Fence(fence));
                self.free_slots.push_back(slot);
                self.released_requests += 1;
            }
        }

        Ok(bursts)
    }

    /// Report visible output publication for `(handle, fence)` to correct the delivery rate
    /// and reset host output age (`scheduling-runtime-design.md`).
    pub fn published_output(&mut self, handle: RequestHandle, fence: u64, now_ns: u64) {
        if let Some(res) = self.resident.get_mut(&handle.slot) {
            if res.handle == handle {
                res.service
                    .published_output(fence, now_ns, self.policy.adaptation_ms);
            }
        }
    }

    /// Cancel a queued, restoring, or active resident request cleanly.
    ///
    /// Waiter-safe: cancelling a waiter on a coalesced `RestoreTicket` detaches it without
    /// aborting the transfer or disturbing peer waiters!
    pub fn cancel_request(&mut self, request_id: u64) -> bool {
        // 1. Check waiting queue.
        if let Some(pos) = self.waiting.iter().position(|w| w.req.id == request_id) {
            let item = self.waiting.remove(pos).unwrap();
            if item.waiting_ticket.is_some() {
                let _ = self.restore_tickets.cancel_waiter(TemperRequestId(request_id));
            }
            self.released_requests += 1;
            return true;
        }
        // 2. Check resident requests.
        let slot_opt = self
            .resident
            .values()
            .find(|r| r.handle.id == request_id)
            .map(|r| r.handle.slot);
        if let Some(slot) = slot_opt {
            let can_release_now = self
                .resident
                .get(&slot)
                .map(|r| r.last_submitted_fence <= self.last_completed_fence)
                .unwrap_or(false);
            if can_release_now {
                if let Some(r) = self.resident.remove(&slot) {
                    self.release_resident_resources(&r, Fence(self.last_completed_fence));
                    self.free_slots.push_back(slot);
                    self.released_requests += 1;
                }
            } else if let Some(r) = self.resident.get_mut(&slot) {
                r.cancelled = true;
            }
            return true;
        }
        false
    }

    /// Publish a resident GPU prefix checkpoint into `prefix_tree` keyed by
    /// `PrefixHistory::with_core_parameters` (salted by `affects_prefix_cache` parameters).
    pub fn publish_checkpoint(
        &mut self,
        parent: Option<CheckpointId>,
        tokens: &[u32],
        core_parameters: &[(String, f32)],
        tail_pages: Vec<PageId>,
        snapshot: SnapshotId,
        role: RetentionRole,
    ) -> Result<CheckpointId, ForgeError> {
        let hist = self.prefix_history_for(tokens, core_parameters);
        let consumed = tokens.len() as u64;
        let key = hist.key_at(consumed).ok_or_else(|| {
            ForgeError::Contract("prefix history key out of bounds".to_string())
        })?;
        let bucket_digest = hist.bucket_digest_at(consumed).ok_or_else(|| {
            ForgeError::Contract("prefix history bucket digest out of bounds".to_string())
        })?;
        let cid = self.prefix_tree.publish(
            parent,
            key,
            bucket_digest,
            tail_pages,
            snapshot,
            role,
            Fence(self.last_completed_fence),
        )?;
        Ok(cid)
    }

    /// Offer an immutable GPU prefix checkpoint to `temper`'s NVMe `HostStore` (background spill).
    pub fn offer_checkpoint_to_host(
        &mut self,
        tokens: &[u32],
        full_pages: Vec<Vec<u8>>,
        row: Vec<u8>,
    ) -> Result<bool, ForgeError> {
        self.offer_checkpoint_to_host_with_core_parameters(tokens, &[], full_pages, row)
    }

    /// Offer an immutable GPU prefix checkpoint with explicit `core_parameters` salting to
    /// `temper`'s NVMe `HostStore`.
    pub fn offer_checkpoint_to_host_with_core_parameters(
        &mut self,
        tokens: &[u32],
        core_parameters: &[(String, f32)],
        full_pages: Vec<Vec<u8>>,
        row: Vec<u8>,
    ) -> Result<bool, ForgeError> {
        if self.host_store.is_none() {
            return Ok(false);
        }
        let hist = self.prefix_history_for(tokens, core_parameters);
        let consumed = (tokens.len() / self.page_tokens) * self.page_tokens;
        if consumed == 0 {
            return Ok(false);
        }
        let Some(key) = hist.key_at(consumed as u64) else {
            return Ok(false);
        };
        let Some(bucket_digest) = hist.bucket_digest_at(consumed as u64) else {
            return Ok(false);
        };
        let Some(store) = self.host_store.as_mut() else {
            return Ok(false);
        };
        let outcome = store.store(StoreOffer {
            key,
            offered_ancestors: Vec::new(),
            bucket_digest,
            full_pages,
            row,
        })?;
        Ok(matches!(outcome, superalloy_temper::StoreOutcome::Queued))
    }

    /// Drain `temper` disk writes cleanly during shutdown (Gate G7).
    pub fn drain_temper(&mut self, timeout: Duration) -> Result<(), ForgeError> {
        if let Some(store) = self.host_store.as_mut() {
            store.close_with_drain(timeout)?;
        }
        Ok(())
    }

    /// Read prompt + generated tokens for an active resident slot.
    pub fn resident_tokens(&self, slot: usize) -> Option<(&[u32], &[u32])> {
        self.resident
            .get(&slot)
            .map(|r| (r.prompt_tokens.as_slice(), r.generated_tokens.as_slice()))
    }

    /// Read the active handle on `slot`.
    pub fn resident_handle(&self, slot: usize) -> Option<RequestHandle> {
        self.resident.get(&slot).map(|r| r.handle)
    }

    /// Read a zero-copy borrowed staging view of an active resident request in O(log C) by slot.
    pub fn active_request_stage_ref(
        &self,
        slot: usize,
        request_id: u64,
        generation: u64,
    ) -> Option<ActiveRequestStageRef<'_>> {
        let r = self.resident.get(&slot)?;
        if r.handle.id != request_id || r.handle.generation != generation {
            return None;
        }
        let mut inflight_prefill = 0usize;
        let mut inflight_decode_tokens = 0usize;
        for c in &self.inflight {
            for l in &c.plan.lanes {
                if l.request_id == request_id && l.generation == generation {
                    match l.phase {
                        PlannedPhase::Prefill { tokens, .. } => inflight_prefill += tokens,
                        PlannedPhase::Decode { width } => inflight_decode_tokens += width,
                        _ => {}
                    }
                }
            }
        }
        let staged_consumed = (r.consumed_tokens + inflight_prefill).min(r.prompt_tokens.len());
        let (temperature, top_p, top_k) = r
            .sampling
            .map(|s| (s.temperature, s.top_p, s.top_k.max(0) as u32))
            .unwrap_or((1.0, 1.0, 0));
        let last_token = r
            .generated_tokens
            .last()
            .copied()
            .or_else(|| r.prompt_tokens.last().copied());
        let prefix_state_row = r.restore_snapshot.map(|s| s.0).unwrap_or(0);
        let snapshot_state_row = r.terminal_snapshot.map(|s| s.0).unwrap_or(0);
        Some(ActiveRequestStageRef {
            prompt_tokens: &r.prompt_tokens,
            consumed_tokens: staged_consumed,
            generated_tokens: &r.generated_tokens,
            generated_len: r.generated_tokens.len(),
            last_token,
            inflight_decode_tokens,
            pinned_pages: &r.pinned_pages,
            owned_pages: &r.owned_pages,
            max_output_tokens: r.max_output_tokens,
            temperature,
            top_p,
            top_k,
            seed: r.seed,
            core_parameters: &r.core_parameters_staged,
            max_ngram_order: self.max_ngram_order,
            prefix_state_row,
            snapshot_state_row,
        })
    }

    /// Read a lightweight staging snapshot of an active resident request by `request_id`.
    ///
    /// `physical_pages` are returned in logical page order (pinned prefix checkpoint chain
    /// followed by the request's owned execution pages).
    pub fn active_request_stage_view(&self, request_id: u64) -> Option<ActiveRequestStageView> {
        let r = self
            .resident
            .values()
            .find(|r| r.handle.id == request_id)?;
        let inflight_prefill: usize = self
            .inflight
            .iter()
            .flat_map(|c| c.plan.lanes.iter())
            .filter(|l| l.request_id == r.handle.id && l.generation == r.handle.generation)
            .map(|l| match l.phase {
                PlannedPhase::Prefill { tokens, .. } => tokens,
                _ => 0,
            })
            .sum();
        let inflight_decode_tokens: usize = self
            .inflight
            .iter()
            .flat_map(|c| c.plan.lanes.iter())
            .filter(|l| l.request_id == r.handle.id && l.generation == r.handle.generation)
            .map(|l| match l.phase {
                PlannedPhase::Decode { width } => width,
                _ => 0,
            })
            .sum();
        let staged_consumed = (r.consumed_tokens + inflight_prefill).min(r.prompt_tokens.len());
        let mut physical_pages = Vec::with_capacity(r.pinned_pages.len() + r.owned_pages.len());
        physical_pages.extend_from_slice(&r.pinned_pages);
        physical_pages.extend(r.owned_pages.iter().map(|p| p.0));
        let (temperature, top_p, top_k) = r
            .sampling
            .map(|s| (s.temperature, s.top_p, s.top_k.max(0) as u32))
            .unwrap_or((1.0, 1.0, 0));
        let mut trailing_tokens = Vec::new();
        collect_trailing_tokens(
            &r.prompt_tokens,
            staged_consumed,
            &r.generated_tokens,
            self.max_ngram_order,
            &mut trailing_tokens,
        );
        Some(ActiveRequestStageView {
            prompt_tokens: r.prompt_tokens.clone(),
            consumed_tokens: staged_consumed,
            generated_tokens: r.generated_tokens.clone(),
            inflight_decode_tokens,
            physical_pages,
            max_output_tokens: r.max_output_tokens,
            temperature,
            top_p,
            top_k,
            seed: r.seed,
            core_parameters: r.core_parameters_staged.clone(),
            trailing_tokens,
        })
    }

    fn best_fit_bucket_cap(caps: &[usize], needed: usize) -> usize {
        let mut max_cap = 0usize;
        let mut min_ge: Option<usize> = None;
        for &cap in caps {
            max_cap = max_cap.max(cap);
            if cap >= needed {
                min_ge = Some(min_ge.map_or(cap, |cur| cur.min(cap)));
            }
        }
        if max_cap == 0 {
            needed
        } else if needed <= max_cap {
            min_ge.unwrap_or(max_cap)
        } else {
            max_cap
        }
    }

    fn padded_prefill_segment_work(
        len: usize,
        prefill_caps: &[usize],
        terminal_caps: &[usize],
        is_final_segment: bool,
    ) -> usize {
        if len == 0 {
            return 0;
        }
        let max_term = terminal_caps.iter().copied().max().unwrap_or(0);
        let mut rem = len;
        let mut work = 0usize;
        if is_final_segment && max_term > 0 {
            while rem > max_term {
                let needed = rem.saturating_sub(1);
                let cap = Self::best_fit_bucket_cap(prefill_caps, needed);
                let take = cap.min(needed).max(1);
                work = work.saturating_add(cap);
                rem = rem.saturating_sub(take);
            }
            if rem > 0 {
                work = work.saturating_add(Self::best_fit_bucket_cap(terminal_caps, rem));
            }
        } else {
            while rem > 0 {
                let cap = Self::best_fit_bucket_cap(prefill_caps, rem);
                let take = cap.min(rem).max(1);
                work = work.saturating_add(cap);
                rem = rem.saturating_sub(take);
            }
        }
        work
    }

    fn compute_checkpoint_targets(
        &self,
        prompt_len: usize,
        resident_consumed: usize,
        cuts: &[MessageCut],
    ) -> Vec<(usize, RetentionRole)> {
        if !self.prefix_cache_enabled || !self.has_program_kind(ProgramKind::Prefill) {
            return Vec::new();
        }
        let mut by_offset: BTreeMap<usize, RetentionRole> = BTreeMap::new();
        for cut in cuts {
            if cut.token_offset >= self.page_tokens {
                let aligned = (cut.token_offset / self.page_tokens) * self.page_tokens;
                if aligned > resident_consumed && aligned < prompt_len {
                    by_offset
                        .entry(aligned)
                        .and_modify(|existing| {
                            if cut.role > *existing {
                                *existing = cut.role;
                            }
                        })
                        .or_insert(cut.role);
                }
            }
        }
        let final_boundary = (prompt_len.saturating_sub(1) / self.page_tokens) * self.page_tokens;
        if final_boundary > resident_consumed && final_boundary < prompt_len {
            by_offset
                .entry(final_boundary)
                .or_insert(RetentionRole::Endpoint);
        }
        if by_offset.is_empty() {
            return Vec::new();
        }

        // Enforce `policy.checkpoint_extra_work_fraction`: drop candidate checkpoint pauses whose
        // extra padded bucket work exceeds the allowed fraction of unsplit prefill work (so short
        // prompts like 100 tokens do not double TTFT by splitting `128 -> 64 + 36`!).
        let prefill_caps: Vec<usize> = self
            .catalog
            .iter()
            .filter(|c| c.kind == ProgramKind::Prefill)
            .map(|c| (c.contract.token_capacity as usize).max(1))
            .collect();
        let terminal_caps: Vec<usize> = self
            .catalog
            .iter()
            .filter(|c| c.kind == ProgramKind::TerminalPrefill)
            .map(|c| (c.contract.token_capacity as usize).max(1))
            .collect();
        let unsplit_work = Self::padded_prefill_segment_work(
            prompt_len.saturating_sub(resident_consumed),
            &prefill_caps,
            &terminal_caps,
            true,
        );
        let max_total_work = (unsplit_work as f64)
            * (1.0 + self.policy.checkpoint_extra_work_fraction.max(0.0))
            + 1e-9;

        // Prioritize higher-retention roles (System > Tool > Message > Endpoint), then deeper cuts.
        let mut prioritized: Vec<(usize, RetentionRole)> = by_offset.into_iter().collect();
        prioritized.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));

        let mut kept: BTreeMap<usize, RetentionRole> = BTreeMap::new();
        for (cand_off, cand_role) in prioritized {
            kept.insert(cand_off, cand_role);
            let total_work = Self::checkpoint_plan_total_work(
                resident_consumed,
                prompt_len,
                &kept,
                &prefill_caps,
                &terminal_caps,
            );
            if (total_work as f64) > max_total_work {
                kept.remove(&cand_off);
            }
        }

        // If the final page-aligned boundary exceeded the padding budget, fall back to the
        // deepest earlier page-aligned boundary above the last kept checkpoint (or
        // `resident_consumed`) that fits within `max_total_work`. The prefix work up to `floor`
        // is invariant across all candidates in `(floor, final_boundary)`, so each probe is O(1).
        if final_boundary > resident_consumed
            && final_boundary < prompt_len
            && !kept.contains_key(&final_boundary)
        {
            let floor = kept.keys().next_back().copied().unwrap_or(resident_consumed);
            let mut prefix_work = 0usize;
            let mut cursor = resident_consumed;
            for &off in kept.keys() {
                prefix_work = prefix_work.saturating_add(Self::padded_prefill_segment_work(
                    off.saturating_sub(cursor),
                    &prefill_caps,
                    &terminal_caps,
                    false,
                ));
                cursor = off;
            }

            let mut cand = final_boundary.saturating_sub(self.page_tokens);
            while cand > floor {
                let seg_a = Self::padded_prefill_segment_work(
                    cand.saturating_sub(floor),
                    &prefill_caps,
                    &terminal_caps,
                    false,
                );
                let seg_b = Self::padded_prefill_segment_work(
                    prompt_len.saturating_sub(cand),
                    &prefill_caps,
                    &terminal_caps,
                    true,
                );
                let total_work = prefix_work.saturating_add(seg_a).saturating_add(seg_b);
                if (total_work as f64) <= max_total_work {
                    kept.insert(cand, RetentionRole::Endpoint);
                    break;
                }
                cand = cand.saturating_sub(self.page_tokens);
            }
        }

        kept.into_iter().collect()
    }

    fn checkpoint_plan_total_work(
        resident_consumed: usize,
        prompt_len: usize,
        kept: &BTreeMap<usize, RetentionRole>,
        prefill_caps: &[usize],
        terminal_caps: &[usize],
    ) -> usize {
        let mut cursor = resident_consumed;
        let mut total_work = 0usize;
        for &off in kept.keys() {
            total_work = total_work.saturating_add(Self::padded_prefill_segment_work(
                off.saturating_sub(cursor),
                prefill_caps,
                terminal_caps,
                false,
            ));
            cursor = off;
        }
        total_work.saturating_add(Self::padded_prefill_segment_work(
            prompt_len.saturating_sub(cursor),
            prefill_caps,
            terminal_caps,
            true,
        ))
    }

    fn publish_resident_prefill_checkpoint(
        &mut self,
        slot: usize,
        consumed: usize,
        role: RetentionRole,
        fence: u64,
    ) -> Result<(), ForgeError> {
        if consumed == 0 || consumed % self.page_tokens != 0 {
            return Ok(());
        }
        let (old_pinned, pinned_consumed, tokens_prefix, core_params, cache_salt, owned_len) = {
            let Some(res) = self.resident.get(&slot) else {
                return Ok(());
            };
            if res.cancelled || res.skip_prefix_cache_write || res.consumed_tokens < consumed {
                return Ok(());
            }
            let pinned_consumed = res
                .pinned_checkpoint
                .and_then(|cid| self.prefix_tree.get(cid))
                .map(|n| n.key.consumed_tokens as usize)
                .unwrap_or(0);
            (
                res.pinned_checkpoint,
                pinned_consumed,
                res.prompt_tokens[..consumed].to_vec(),
                res.core_parameters.clone(),
                res.cache_salt.clone(),
                res.owned_pages.len(),
            )
        };
        if consumed <= pinned_consumed {
            return Ok(());
        }
        let delta_pages = (consumed - pinned_consumed) / self.page_tokens;
        if delta_pages == 0 || owned_len < delta_pages {
            return Ok(());
        }

        let hist = self.prefix_history_for_salt(&tokens_prefix, &core_params, cache_salt.as_deref());
        let Some(key) = hist.key_at(consumed as u64) else {
            return Ok(());
        };
        let Some(bucket_digest) = hist.bucket_digest_at(consumed as u64) else {
            return Ok(());
        };

        // Handle concurrent duplicate prefix cleanly: adopt the existing node and retire our
        // duplicate pages without allocating another snapshot row.
        if let Some(existing_id) = self.prefix_tree.id_for_key(&key) {
            self.prefix_tree.pin(existing_id)?;
            let _ = self.prefix_tree.touch(existing_id);
            if let Some(old_cid) = old_pinned {
                let _ = self.prefix_tree.unpin(old_cid);
            }
            let new_pinned_pages: Vec<u32> = self
                .prefix_tree
                .full_page_chain(existing_id)
                .unwrap_or_default()
                .into_iter()
                .map(|p| p.0)
                .collect();
            let dup_pages: Vec<PageId> = {
                let res = self.resident.get_mut(&slot).expect("slot present");
                res.pinned_checkpoint = Some(existing_id);
                res.pinned_pages = new_pinned_pages;
                res.owned_pages.drain(..delta_pages).collect()
            };
            if !dup_pages.is_empty() {
                self.prefix_tree
                    .enqueue_retired(superalloy_temper::RetiredResources {
                        pages: dup_pages,
                        snapshot: None,
                        retire_after: Fence(fence),
                    });
            }
            return Ok(());
        }

        if !self.ensure_free_snapshot(fence) {
            return Ok(());
        }
        let Some(snap) = self.prefix_tree.snapshots.alloc() else {
            return Ok(());
        };

        let tail_pages: Vec<PageId> = {
            let res = self.resident.get_mut(&slot).expect("slot present");
            res.owned_pages.drain(..delta_pages).collect()
        };

        match self.prefix_tree.publish(
            old_pinned,
            key,
            bucket_digest,
            tail_pages.clone(),
            snap,
            role,
            Fence(fence),
        ) {
            Ok(new_cid) => {
                if self.max_ngram_order > 1 {
                    let keep = self.max_ngram_order - 1;
                    let start = tokens_prefix.len().saturating_sub(keep);
                    let _ = self
                        .prefix_tree
                        .set_trailing_tokens(new_cid, tokens_prefix[start..].to_vec());
                }
                self.prefix_tree.pin(new_cid)?;
                if let Some(old_cid) = old_pinned {
                    let _ = self.prefix_tree.unpin(old_cid);
                }
                if let Some(res) = self.resident.get_mut(&slot) {
                    res.pinned_checkpoint = Some(new_cid);
                    res.pinned_pages.extend(tail_pages.iter().map(|p| p.0));
                }
                let has_host_store = self.host_store.is_some();
                let full_pages = if has_host_store {
                    self.prefix_tree.full_page_chain(new_cid).unwrap_or_default()
                } else {
                    Vec::new()
                };
                self.pending_uma_snapshots.push(PendingUmaSnapshot {
                    dst_snapshot: snap,
                    src_slot: slot,
                    checkpoint_id: new_cid,
                    tokens: if has_host_store {
                        tokens_prefix
                    } else {
                        Vec::new()
                    },
                    core_parameters: if has_host_store {
                        core_params
                    } else {
                        Vec::new()
                    },
                    full_pages,
                });
            }
            Err(_) => {
                // Rollback cleanly so neither pages nor snapshot row are leaked.
                self.prefix_tree.snapshots.free(snap);
                if let Some(res) = self.resident.get_mut(&slot) {
                    let mut restored = tail_pages;
                    restored.append(&mut res.owned_pages);
                    res.owned_pages = restored;
                }
            }
        }
        Ok(())
    }

    fn arm_terminal_snapshot(&mut self, slot: usize, fence: u64) -> bool {
        let Some(existing_snap) = self.resident.get(&slot).map(|r| r.terminal_snapshot) else {
            return false;
        };
        let snap = if existing_snap.is_some() {
            existing_snap
        } else {
            self.ensure_free_snapshot(fence);
            self.prefix_tree.snapshots.alloc()
        };
        let Some(snap_id) = snap else {
            return false;
        };
        if let Some(r) = self.resident.get_mut(&slot) {
            r.needs_terminal_snapshot = true;
            r.terminal_since_ns = self.now_ns;
            if r.terminal_snapshot.is_none() {
                r.terminal_snapshot = Some(snap_id);
            }
            true
        } else {
            if existing_snap.is_none() {
                self.prefix_tree.snapshots.free(snap_id);
            }
            false
        }
    }

    fn release_resident_resources(&mut self, r: &ResidentRequest, fence: Fence) {
        if let Some(cid) = r.pinned_checkpoint {
            let _ = self.prefix_tree.unpin(cid);
        }
        if !r.owned_pages.is_empty() || r.terminal_snapshot.is_some() {
            self.prefix_tree
                .enqueue_retired(superalloy_temper::RetiredResources {
                    pages: r.owned_pages.clone(),
                    snapshot: r.terminal_snapshot,
                    retire_after: fence,
                });
        }
    }

    /// Returns `(served_lanes, estimated_duration_ns)` for the highest-throughput measured
    /// ordinary `Decode` program at `active_decoders` concurrency.
    fn best_counterfactual_decode_throughput(&self, active_decoders: usize) -> Option<(usize, u64)> {
        if active_decoders == 0 {
            return None;
        }
        let mut best: Option<(usize, u64)> = None;
        for prog in &self.catalog {
            if prog.kind != ProgramKind::Decode {
                continue;
            }
            let est_ns = self
                .costs
                .get(&prog.cost_key)
                .map(|e| e.estimated_duration_ns)
                .unwrap_or(0);
            if est_ns == 0 {
                continue;
            }
            let served = active_decoders.min((prog.contract.batch_capacity as usize).max(1));
            let is_better = match best {
                None => true,
                Some((b_served, b_ns)) => {
                    let lhs = (served as u128).saturating_mul(b_ns as u128);
                    let rhs = (b_served as u128).saturating_mul(est_ns as u128);
                    lhs > rhs || (lhs == rhs && est_ns < b_ns)
                }
            };
            if is_better {
                best = Some((served, est_ns));
            }
        }
        best
    }

    #[inline]
    fn pages_for_tokens(&self, tokens: usize) -> usize {
        if tokens == 0 {
            0
        } else {
            tokens.div_ceil(self.page_tokens)
        }
    }
}

impl ResidentRequest {
    #[inline]
    fn remaining_prompt(&self) -> usize {
        self.prompt_tokens.len().saturating_sub(self.consumed_tokens)
    }

    #[inline]
    fn remaining_output(&self) -> usize {
        self.max_output_tokens
            .saturating_sub(self.generated_tokens.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    use superalloy_temper::{StoreOutcome, TemperError};

    fn simple_graphs() -> Vec<GraphContract> {
        vec![
            GraphContract {
                name: "terminal_prefill_64".to_string(),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: 64,
                prefill_capacity: 64,
                packed_token_capacity: 64,
                state_rows_per_request: 1,
                ..GraphContract::default()
            },
            GraphContract {
                name: "decode_b2".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 2,
                token_capacity: 1,
                packed_token_capacity: 2,
                state_rows_per_request: 1,
                ..GraphContract::default()
            },
        ]
    }

    fn make_req(id: u64, tokens: Vec<u32>) -> SchedulerRequest {
        SchedulerRequest {
            id,
            prompt_tokens: tokens,
            message_cuts: Vec::new(),
            max_output_tokens: 16,
            seed: id,
            sampling: None,
            core_parameters: Vec::new(),
            cache_salt: None,
            skip_prefix_cache_write: false,
            constrained: false,
            has_host_stops: false,
            arrival_ns: 0,
        }
    }

    fn dummy_rec(lane: usize, generation: u64, seq: u64, tok: u32) -> CompletionRecord {
        CompletionRecord {
            lane,
            generation: generation as i64,
            submission_sequence: seq as i64,
            consumed_tokens: 8,
            generated_tokens: 1,
            token_id: tok as i64,
            status: CompletionStatus::Running,
            error_code: 0,
            emitted_count: 1,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            draft_cache_consumed: -1,
            verification_width: 1,
            tokens: vec![tok],
        }
    }

    #[test]
    fn max_prefill_chunk_caps_catalog_and_rejects_impossible_cap() {
        let mk = |name: &str, kind: ProgramKind, cap: u64| GraphContract {
            name: name.to_string(),
            kind: kind as i32,
            batch_capacity: 1,
            token_capacity: cap,
            prefill_capacity: if matches!(
                kind,
                ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill
            ) {
                cap
            } else {
                0
            },
            packed_token_capacity: cap,
            state_rows_per_request: 1,
            ..GraphContract::default()
        };
        let graphs = vec![
            mk("prefill_512", ProgramKind::Prefill, 512),
            mk("prefill_2048", ProgramKind::Prefill, 2048),
            mk("prefill_8192", ProgramKind::Prefill, 8192),
            mk("decode_b1", ProgramKind::Decode, 1),
        ];
        let build = |max_prefill_chunk: Option<usize>| {
            let mut policy = PolicyConfig::balanced();
            policy.max_prefill_chunk = max_prefill_chunk;
            UsefulWorkScheduler::new(
                "test-max-prefill-chunk",
                &graphs,
                1,
                16_384,
                64,
                1024,
                256,
                256,
                1,
                1,
                8,
                policy,
                None,
            )
            .map(|sched| sched.with_prefix_cache_enabled(false))
        };
        let ready = |sched: &mut UsefulWorkScheduler| {
            // Seed fast observed prefill timings so the watchdog ceiling allows 8192.
            for prog in &sched.catalog {
                if matches!(
                    prog.kind,
                    ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill
                ) {
                    let key = prog.cost_key;
                    sched.costs.observe(key, 10_000_000, 0, 1_000);
                }
            }
            sched
                .enqueue_request(make_req(1, vec![7; 8252]))
                .unwrap();
            sched.advance_to(1_000).unwrap();
            sched.plan().unwrap()
        };

        // Default (`None`) preserves full catalog and picks the 8192 bucket.
        let mut full = build(None).unwrap();
        assert_eq!(full.catalog.len(), 4);
        let plan = ready(&mut full);
        assert_eq!(plan.program_name, "prefill_8192");
        assert_eq!(plan.program_index, 2);

        // `Some(2048)` filters larger prefill buckets while preserving original program_index.
        let mut capped = build(Some(2048)).unwrap();
        assert_eq!(capped.catalog.len(), 3);
        let plan = ready(&mut capped);
        assert_eq!(plan.program_name, "prefill_2048");
        assert_eq!(plan.program_index, 1);

        // `Some(128)` leaves zero Prefill buckets -> contract error naming smallest bucket (512).
        let err = build(Some(128)).err().expect("cap 128 must error");
        match err {
            ForgeError::Contract(msg) => {
                assert!(
                    msg.contains("512"),
                    "contract error must name smallest available bucket: {msg}"
                );
            }
            other => panic!("expected ForgeError::Contract, got {other:?}"),
        }

        // `Some(0)` is rejected up front.
        let err = build(Some(0)).err().expect("cap 0 must error");
        assert!(matches!(err, ForgeError::InvalidRequest(_)));
    }

    #[test]
    fn c2_preempt_never_frees_inflight_decoder_before_fence_completes() {
        let mut sched = UsefulWorkScheduler::new(
            "test-c2",
            &simple_graphs(),
            2,
            256,
            64,
            1024,
            256,
            8,
            3,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        // Pre-seed costs so discovery doesn't interleave Decode(1) between the two TerminalPrefills.
        let tp_key = sched.catalog[0].cost_key;
        let dec_key = sched.catalog[1].cost_key;
        sched.costs.observe(tp_key, 1_000_000, 0, 10);
        sched.costs.observe(dec_key, 1_000_000, 0, 10);

        sched.enqueue_request(make_req(1, vec![10; 8])).unwrap();
        sched.enqueue_request(make_req(2, vec![20; 8])).unwrap();
        sched.advance_to(100).unwrap();
        assert_eq!(sched.active_count(), 2);

        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 1_000_000,
            wall_duration_ns: 1_000_000,
            was_isolated: true,
        };
        // Complete TerminalPrefill for both requests so both become decoders.
        for fence in 1..=2u64 {
            let p = sched.plan().unwrap();
            sched.commit(&p, fence).unwrap();
            let rec = dummy_rec(0, p.lanes[0].generation, fence, 42);
            sched.complete(fence, &[rec], timing, fence * 1_000).unwrap();
        }

        // Submit a Decode plan on fence 3 (now BOTH decoders are in-flight with last_submitted_fence == 3 > 2).
        let dec_plan = sched.plan().unwrap();
        assert_eq!(dec_plan.kind, ProgramKind::Decode);
        sched.commit(&dec_plan, 3).unwrap();
        let free_before = sched.prefix_tree.pages.free_count();
        let slot_a = dec_plan.lanes[0].slot;

        // C2: attempting to preempt while decoder B is in-flight MUST return false and NOT free pages/slot!
        assert!(!sched.preempt_newest_decoder(Some(slot_a)));
        assert_eq!(sched.active_count(), 2);
        assert_eq!(sched.prefix_tree.pages.free_count(), free_before);

        // Once fence 3 completes, decoder B is idle and preemption succeeds cleanly.
        let recs: Vec<CompletionRecord> = dec_plan
            .lanes
            .iter()
            .enumerate()
            .map(|(i, l)| dummy_rec(i, l.generation, 3, 43))
            .collect();
        sched.complete(3, &recs, timing, 4_000).unwrap();

        assert!(sched.preempt_newest_decoder(Some(slot_a)));
        assert_eq!(sched.active_count(), 1);
        assert_eq!(sched.queued_count(), 1);
        sched.prefix_tree.advance_completed(Fence(3));
        assert!(sched.prefix_tree.pages.free_count() > free_before);
    }

    struct MockHostStore {
        hit: Option<HostHit>,
        pending_events: Vec<StoreEvent>,
    }

    impl HostStore for MockHostStore {
        fn lookup(&mut self, history: &PrefixHistory, resident_consumed: u64) -> Option<HostHit> {
            self.hit.clone().filter(|h| {
                h.consumed_tokens > resident_consumed
                    && history.key_at(h.consumed_tokens) == Some(h.key)
            })
        }
        fn fetch(&mut self, hit: &HostHit, ticket_id: TicketId) -> Result<(), TemperError> {
            self.pending_events.push(StoreEvent::Fetched {
                ticket_id,
                key: hit.key,
                payload: CheckpointPayload {
                    pages: vec![vec![0xAB; 1024]; hit.restore_pages],
                    row: Some(vec![0xCD; 256]),
                },
            });
            Ok(())
        }
        fn store(&mut self, _offer: StoreOffer) -> Result<StoreOutcome, TemperError> {
            Ok(StoreOutcome::Present)
        }
        fn poll(&mut self, out: &mut Vec<StoreEvent>) -> Result<(), TemperError> {
            out.append(&mut self.pending_events);
            Ok(())
        }
        fn stats(&self) -> superalloy_temper::StoreStats {
            superalloy_temper::StoreStats::default()
        }
        fn close_with_drain(&mut self, _timeout: Duration) -> Result<(), TemperError> {
            Ok(())
        }
    }

    #[test]
    fn c7_temper_restore_no_publish_before_uma_write_and_zero_leak_on_ancestor_eviction() {
        let graphs = simple_graphs();
        let prompt: Vec<u32> = (1..=130).collect(); // 2 full 64-tok pages + 2 tail tokens
        let offload = OffloadIdentity::derive("test-c7", StateMode::Ordinary);
        let hist = PrefixHistory::new(offload, &prompt);
        let key_128 = hist.key_at(128).unwrap();

        // Case 1: Mid-fetch ancestor eviction -> zero page/snapshot leak when restore finishes!
        let mock = MockHostStore {
            hit: Some(HostHit {
                key: key_128,
                consumed_tokens: 128,
                restore_pages: 1, // delta page after 64-token ancestor
                transfer_bytes: 1024 + 256,
                disk_hit: None,
            }),
            pending_events: Vec::new(),
        };
        let mut sched = UsefulWorkScheduler::new(
            "test-c7",
            &graphs,
            2,
            256,
            64,
            1024,
            256,
            6, // tight KV pool
            3,
            3,
            8,
            PolicyConfig::balanced(),
            Some(Box::new(mock)),
        )
        .unwrap();

        // Publish 64-token ancestor in GPU prefix_tree.
        let anc_pages = sched.prefix_tree.pages.alloc(1).unwrap();
        let anc_snap = sched.prefix_tree.snapshots.alloc().unwrap();
        let anc_cid = sched
            .publish_checkpoint(
                None,
                &prompt[..64],
                &[],
                anc_pages,
                anc_snap,
                RetentionRole::Message,
            )
            .unwrap();
        assert_eq!(sched.prefix_tree.pages.free_count(), 5);
        assert_eq!(sched.prefix_tree.snapshots.free_count(), 2);

        // Enqueue request: initiates NVMe restore with ancestor = Some(anc_cid), allocating 1 page + 1 snap.
        sched.enqueue_request(make_req(1, prompt.clone())).unwrap();
        sched.advance_to(1_000).unwrap();
        assert_eq!(sched.active_count(), 0, "waiter must stay queued while fetch runs");
        assert_eq!(sched.prefix_tree.pages.free_count(), 4);
        assert_eq!(sched.prefix_tree.snapshots.free_count(), 1);

        // Evict the ancestor mid-fetch!
        let evicted = sched.prefix_tree.evict_one(Fence(0)).unwrap();
        assert!(evicted.is_some());
        sched.prefix_tree.advance_completed(Fence(0));
        assert!(sched.prefix_tree.get(anc_cid).is_none());

        // Poll temper: restore arrives in pending_temper_restores, NOT yet published or admitted!
        sched.poll_temper().unwrap();
        assert!(sched.prefix_tree.id_for_key(&key_128).is_none());
        let pending = sched.drain_pending_temper_restores();
        assert_eq!(pending.len(), 1);

        // Finish restore: ancestor was evicted, so publish fails and MUST retire pages+snap with ZERO leak!
        let published = sched.finish_temper_restore(pending.into_iter().next().unwrap(), true);
        assert!(!published);
        assert_eq!(
            sched.prefix_tree.pages.free_count(),
            6,
            "all 6 KV pages must be free (zero leak after mid-fetch ancestor eviction)"
        );
        assert_eq!(
            sched.prefix_tree.snapshots.free_count(),
            3,
            "all 3 snapshots must be free (zero leak)"
        );

        // Case 2: Tight KV pool — fetched restore is NOT prematurely evicted before UMA write!
        let key_64 = hist.key_at(64).unwrap();
        let mock2 = MockHostStore {
            hit: Some(HostHit {
                key: key_64,
                consumed_tokens: 64,
                restore_pages: 1,
                transfer_bytes: 1024 + 256,
                disk_hit: None,
            }),
            pending_events: Vec::new(),
        };
        let mut sched2 = UsefulWorkScheduler::new(
            "test-c7",
            &graphs,
            2,
            256,
            64,
            1024,
            256,
            3, // Only 3 pages total!
            3,
            2,
            8,
            PolicyConfig::balanced(),
            Some(Box::new(mock2)),
        )
        .unwrap();
        // Req 1 triggers fetch (reserves 1 page + 1 snap -> 2 pages free).
        sched2.enqueue_request(make_req(10, prompt[..70].to_vec())).unwrap();
        sched2.advance_to(1_000).unwrap();
        // Poll brings Fetched into pending_temper_restores (NOT published yet).
        // Even if Req 2 arrives wanting 3 pages, try_admit_waiting CANNOT evict Req 1's in-flight restore!
        sched2.enqueue_request(make_req(11, vec![9; 128])).unwrap(); // wants 3 pages
        sched2.advance_to(2_000).unwrap();
        assert!(
            sched2.prefix_tree.id_for_key(&key_64).is_none(),
            "checkpoint must not be published before UMA write"
        );
        let pending2 = sched2.drain_pending_temper_restores();
        assert_eq!(pending2.len(), 1);
        assert_eq!(sched2.prefix_tree.pages.free_count(), 2);

        // Simulate UMA write failure -> zero leak!
        let ok_fail = sched2.finish_temper_restore(pending2.into_iter().next().unwrap(), false);
        assert!(!ok_fail);
        assert_eq!(sched2.prefix_tree.pages.free_count(), 3);
        assert_eq!(sched2.prefix_tree.snapshots.free_count(), 2);
    }

    struct RowOnlyStoreState {
        records: HashMap<PrefixKey, (Vec<u8>, usize)>,
        fetch_restore_pages: Vec<usize>,
        lookup_calls: usize,
        page_tokens: u64,
        page_bytes: u64,
        row_bytes: u64,
    }

    struct RowOnlyMockHostStore {
        state: Arc<Mutex<RowOnlyStoreState>>,
        pending_events: Vec<StoreEvent>,
    }

    impl HostStore for RowOnlyMockHostStore {
        fn lookup(&mut self, history: &PrefixHistory, resident_consumed: u64) -> Option<HostHit> {
            let mut st = self.state.lock().unwrap();
            st.lookup_calls += 1;
            let mut best_key: Option<PrefixKey> = None;
            for &key in st.records.keys() {
                if key.consumed_tokens <= resident_consumed
                    || key.consumed_tokens > history.len()
                    || history.key_at(key.consumed_tokens) != Some(key)
                {
                    continue;
                }
                if best_key.map_or(true, |b| key.consumed_tokens > b.consumed_tokens) {
                    best_key = Some(key);
                }
            }
            let key = best_key?;
            let pages =
                ((key.consumed_tokens - resident_consumed) / st.page_tokens.max(1)) as usize;
            let transfer_bytes = (pages as u64) * st.page_bytes + st.row_bytes;
            Some(HostHit {
                key,
                consumed_tokens: key.consumed_tokens,
                restore_pages: pages,
                transfer_bytes,
                disk_hit: None,
            })
        }
        fn store(&mut self, offer: StoreOffer) -> Result<StoreOutcome, TemperError> {
            let mut st = self.state.lock().unwrap();
            st.records
                .insert(offer.key, (offer.row, offer.full_pages.len()));
            self.pending_events.push(StoreEvent::Stored {
                key: offer.key,
                file_len: st.row_bytes,
            });
            Ok(StoreOutcome::Queued)
        }
        fn fetch(&mut self, hit: &HostHit, ticket_id: TicketId) -> Result<(), TemperError> {
            let mut st = self.state.lock().unwrap();
            st.fetch_restore_pages.push(hit.restore_pages);
            let row = st
                .records
                .get(&hit.key)
                .map(|(r, _)| r.clone())
                .ok_or_else(|| TemperError::DiskStore("missing mock host record".to_string()))?;
            let pages = if hit.restore_pages == 0 {
                Vec::new()
            } else {
                vec![vec![0xABu8; st.page_bytes as usize]; hit.restore_pages]
            };
            self.pending_events.push(StoreEvent::Fetched {
                ticket_id,
                key: hit.key,
                payload: CheckpointPayload {
                    pages,
                    row: Some(row),
                },
            });
            Ok(())
        }
        fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<(), TemperError> {
            events.append(&mut self.pending_events);
            Ok(())
        }
        fn stats(&self) -> superalloy_temper::StoreStats {
            superalloy_temper::StoreStats::default()
        }
        fn close_with_drain(&mut self, _timeout: Duration) -> Result<(), TemperError> {
            Ok(())
        }
    }

    struct SplitFixture {
        sched: UsefulWorkScheduler,
        state: Arc<Mutex<RowOnlyStoreState>>,
        tokens_a: Vec<u32>,
        key_a: PrefixKey,
        cid_b: CheckpointId,
        pages_a: Vec<PageId>,
        pages_b: Vec<PageId>,
    }

    fn make_split_fixture(
        model_id: &str,
        total_pages: u32,
        total_snaps: u32,
    ) -> SplitFixture {
        let graphs = simple_graphs();
        let state = Arc::new(Mutex::new(RowOnlyStoreState {
            records: HashMap::new(),
            fetch_restore_pages: Vec::new(),
            lookup_calls: 0,
            page_tokens: 64,
            page_bytes: 1024,
            row_bytes: 256,
        }));
        let store = Box::new(RowOnlyMockHostStore {
            state: Arc::clone(&state),
            pending_events: Vec::new(),
        });
        let mut sched = UsefulWorkScheduler::new(
            model_id,
            &graphs,
            2,
            512,
            64,
            1024,
            256,
            total_pages,
            5,
            total_snaps,
            8,
            PolicyConfig::balanced(),
            Some(store),
        )
        .unwrap();

        let tokens_b: Vec<u32> = (1..=256).collect();
        let tokens_a = tokens_b[..128].to_vec();
        let hist_a = PrefixHistory::new(sched.offload_identity(), &tokens_a);
        let key_a = hist_a.key_at(128).unwrap();

        // 1. Publish checkpoint A (128 tokens, 2 KV pages).
        let pages_a = sched.prefix_tree.pages.alloc(2).unwrap();
        let snap_a = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_a = sched
            .publish_checkpoint(
                None,
                &tokens_a,
                &[],
                pages_a.clone(),
                snap_a,
                RetentionRole::Endpoint,
            )
            .unwrap();

        // 2. Spill A to the HostStore.
        assert!(sched
            .offer_checkpoint_to_host(
                &tokens_a,
                vec![vec![0xAAu8; 1024]; 2],
                vec![0xCDu8; 256],
            )
            .unwrap());
        sched.poll_temper().unwrap();
        assert_eq!(sched.temper_spills_total, 1);
        assert!(state.lock().unwrap().records.contains_key(&key_a));

        // 3. Publish child B (256 tokens, +2 KV pages) and compact A into B.
        let pages_b = sched.prefix_tree.pages.alloc(2).unwrap();
        let snap_b = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_b = sched
            .publish_checkpoint(
                Some(cid_a),
                &tokens_b,
                &[],
                pages_b.clone(),
                snap_b,
                RetentionRole::Message,
            )
            .unwrap();
        let action = sched.prefix_tree.compact_ancestor(cid_a, Fence(0)).unwrap();
        assert!(matches!(
            action,
            superalloy_temper::EvictionAction::AncestorCompacted {
                transferred_pages: 2,
                ..
            }
        ));
        assert!(sched.prefix_tree.id_for_key(&key_a).is_none());
        assert_eq!(
            sched.prefix_tree.get(cid_b).unwrap().tail_pages,
            [pages_a.clone(), pages_b.clone()].concat()
        );

        SplitFixture {
            sched,
            state,
            tokens_a,
            key_a,
            cid_b,
            pages_a,
            pages_b,
        }
    }

    #[test]
    fn zero_copy_compacted_ancestor_split_full_lifecycle() {
        let SplitFixture {
            mut sched,
            state,
            tokens_a,
            key_a,
            cid_b,
            pages_a,
            pages_b,
        } = make_split_fixture("test-split-lifecycle", 8, 4);
        let free_pages_before = sched.prefix_tree.pages.free_count();
        let free_snaps_before = sched.prefix_tree.snapshots.free_count();
        assert_eq!(free_pages_before, 4);
        assert_eq!(free_snaps_before, 3);

        // 4. Admit new request C sharing A's 128-token prefix, diverging at token 128.
        let mut c_tokens = tokens_a.clone();
        c_tokens.extend(5000..5064);
        sched.enqueue_request(make_req(3, c_tokens)).unwrap();
        sched.advance_to(1_000).unwrap();

        assert_eq!(sched.active_count(), 0);
        assert_eq!(sched.queued_count(), 1);
        assert!(sched.waiting[0].waiting_ticket.is_some());
        assert_eq!(
            sched.prefix_tree.pages.free_count(),
            free_pages_before,
            "zero-copy split must allocate zero KV pages"
        );
        assert_eq!(
            sched.prefix_tree.snapshots.free_count(),
            free_snaps_before - 1,
            "zero-copy split must allocate exactly one SnapshotId"
        );
        assert_eq!(sched.zero_copy_prefix_splits(), 0);
        assert!(sched.prefix_tree.id_for_key(&key_a).is_none());
        {
            let st = state.lock().unwrap();
            assert_eq!(
                st.fetch_restore_pages,
                vec![0],
                "row-only restore must request restore_pages == 0"
            );
            assert_eq!(st.lookup_calls, 1);
        }

        // Fetch completes: payload carries ONLY continuation row bytes (zero page bytes read).
        sched.poll_temper().unwrap();
        assert!(sched.prefix_tree.id_for_key(&key_a).is_none());
        let pending = sched.drain_pending_temper_restores();
        assert_eq!(pending.len(), 1);
        let restore = pending.into_iter().next().unwrap();
        assert!(restore.pages.is_empty());
        assert!(restore.payload.pages.is_empty());
        let expected_row = vec![0xCDu8; 256];
        assert_eq!(restore.payload.row.as_deref(), Some(expected_row.as_slice()));
        let restored_snapshot = restore.snapshot;

        // Runtime UMA row write completed -> scheduler splits A out of B in place.
        assert!(sched.finish_temper_restore(restore, true));
        assert_eq!(sched.zero_copy_prefix_splits(), 1);
        let metrics = sched.metrics_snapshot();
        assert_eq!(metrics.zero_copy_prefix_splits, 1);
        assert_eq!(metrics.temper_restores_total, 1);

        let restored_id = sched
            .prefix_tree
            .id_for_key(&key_a)
            .expect("A must be restored into the prefix tree");
        let node_a = sched.prefix_tree.get(restored_id).unwrap();
        assert_eq!(node_a.tail_pages, pages_a);
        assert_eq!(node_a.snapshot, restored_snapshot);
        assert!(node_a.parent.is_none());
        let node_b = sched.prefix_tree.get(cid_b).unwrap();
        assert_eq!(node_b.tail_pages, pages_b);
        assert_eq!(node_b.parent, Some(restored_id));
        assert_eq!(
            sched.prefix_tree.pages.free_count(),
            free_pages_before,
            "split conserves all KV pages in place"
        );
        assert_eq!(
            sched.prefix_tree.snapshots.free_count(),
            free_snaps_before - 1,
            "no snapshot leak after split"
        );

        // C attaches to restored A with prefix_hit == 128.
        sched.try_admit_waiting().unwrap();
        assert_eq!(sched.active_count(), 1);
        assert_eq!(sched.queued_count(), 0);
        let c_req = sched.resident.values().next().unwrap();
        assert_eq!(c_req.handle.id, 3);
        assert_eq!(c_req.cached_prompt_tokens, 128);
        assert_eq!(c_req.pinned_checkpoint, Some(restored_id));
        assert_eq!(
            c_req.pinned_pages,
            pages_a.iter().map(|p| p.0).collect::<Vec<_>>()
        );
        assert_eq!(sched.prefix_hits_total, 1);
        assert_eq!(sched.prefix_cache_reused_tokens_total, 128);
        assert_eq!(
            &state.lock().unwrap().fetch_restore_pages,
            &vec![0],
            "split must not trigger any additional page restore"
        );
    }

    #[test]
    fn zero_copy_split_defers_to_strictly_deeper_host_record() {
        let SplitFixture {
            mut sched,
            state,
            key_a,
            ..
        } = make_split_fixture("test-split-deeper-host", 8, 4);
        let tokens_b: Vec<u32> = (1..=256).collect();
        let hist_b = PrefixHistory::new(sched.offload_identity(), &tokens_b);
        let key_192 = hist_b.key_at(192).unwrap();

        // Host store holds a strictly deeper record (192 tokens) than compacted ancestor A (128).
        state
            .lock()
            .unwrap()
            .records
            .insert(key_192, (vec![0xEEu8; 256], 3));

        // Prompt shares 192 tokens with the host record and is 200 tokens long, so
        // `max_lookup == 199`: GPU heir B (256) is out of range and A (128) is the compacted match.
        let prompt = tokens_b[..200].to_vec();
        sched.enqueue_request(make_req(3, prompt)).unwrap();
        sched.advance_to(1_000).unwrap();

        assert_eq!(sched.active_count(), 0);
        assert_eq!(sched.queued_count(), 1);
        assert!(sched.waiting[0].waiting_ticket.is_some());
        // Full host restore of the deeper 192-token record wins over a zero-copy 128-token split.
        assert_eq!(
            state.lock().unwrap().fetch_restore_pages,
            vec![3],
            "deeper host record must take full page restore, not row-only split"
        );

        sched.poll_temper().unwrap();
        let pending = sched.drain_pending_temper_restores();
        assert_eq!(pending.len(), 1);
        let restore = pending.into_iter().next().unwrap();
        assert_eq!(restore.key, key_192);
        assert_eq!(restore.pages.len(), 3);
        assert_eq!(restore.payload.pages.len(), 3);
        assert!(
            sched.finish_temper_restore(restore, true),
            "full host restore must publish the deeper checkpoint"
        );
        assert_eq!(sched.zero_copy_prefix_splits(), 0);
        assert!(sched.prefix_tree.id_for_key(&key_192).is_some());
        assert!(sched.prefix_tree.id_for_key(&key_a).is_none());
    }

    #[test]
    fn zero_copy_split_heir_evicted_releases_snapshot_and_falls_back() {
        let SplitFixture {
            mut sched,
            state,
            tokens_a,
            key_a,
            cid_b,
            ..
        } = make_split_fixture("test-split-race", 8, 4);
        let total_pages = sched.prefix_tree.pages.total_pages() as usize;
        let total_snaps = sched.prefix_tree.snapshots.total_count() as usize;

        let mut c_tokens = tokens_a.clone();
        c_tokens.extend(6000..6064);
        sched.enqueue_request(make_req(3, c_tokens)).unwrap();
        sched.advance_to(1_000).unwrap();
        assert!(sched.waiting[0].waiting_ticket.is_some());
        assert_eq!(sched.prefix_tree.pages.free_count(), total_pages - 4);
        assert_eq!(sched.prefix_tree.snapshots.free_count(), total_snaps - 2);

        // Evict heir B BEFORE the row-only restore completes.
        let ev = sched.prefix_tree.evict_one(Fence(0)).unwrap();
        assert!(matches!(
            ev,
            Some(superalloy_temper::EvictionAction::LeafRemoved { evicted, .. }) if evicted == cid_b
        ));
        sched.prefix_tree.advance_completed(Fence(0));
        assert!(sched.prefix_tree.get(cid_b).is_none());
        assert_eq!(sched.prefix_tree.pages.free_count(), total_pages);
        assert_eq!(
            sched.prefix_tree.snapshots.free_count(),
            total_snaps - 1,
            "only the in-flight split ticket SnapshotId remains allocated"
        );

        sched.poll_temper().unwrap();
        let pending = sched.drain_pending_temper_restores();
        assert_eq!(pending.len(), 1);
        let restore = pending.into_iter().next().unwrap();
        assert!(restore.pages.is_empty());
        assert!(restore.payload.pages.is_empty());
        assert!(
            !sched.finish_temper_restore(restore, true),
            "split must fail cleanly when heir was evicted"
        );
        assert_eq!(sched.zero_copy_prefix_splits(), 0);
        assert_eq!(
            sched.prefix_tree.snapshots.free_count(),
            total_snaps,
            "split SnapshotId must be released with zero leaks"
        );
        assert_eq!(sched.prefix_tree.pages.free_count(), total_pages);
        assert_eq!(sched.queued_count(), 1);
        assert!(sched.waiting[0].waiting_ticket.is_none());

        // Transparent fallback to normal restore: host still has A's record.
        sched.advance_to(2_000).unwrap();
        assert!(sched.waiting[0].waiting_ticket.is_some());
        assert_eq!(&state.lock().unwrap().fetch_restore_pages, &vec![0, 2]);
        assert_eq!(sched.prefix_tree.pages.free_count(), total_pages - 2);
        assert_eq!(sched.prefix_tree.snapshots.free_count(), total_snaps - 1);

        sched.poll_temper().unwrap();
        let pending = sched.drain_pending_temper_restores();
        assert_eq!(pending.len(), 1);
        let restore = pending.into_iter().next().unwrap();
        assert_eq!(restore.pages.len(), 2);
        assert_eq!(restore.payload.pages.len(), 2);
        assert!(sched.finish_temper_restore(restore, true));
        assert_eq!(sched.zero_copy_prefix_splits(), 0);
        assert_eq!(sched.temper_restores_total, 1);
        let restored_id = sched
            .prefix_tree
            .id_for_key(&key_a)
            .expect("normal restore must publish A");
        assert_eq!(sched.prefix_tree.get(restored_id).unwrap().tail_pages.len(), 2);
        assert_eq!(sched.prefix_tree.pages.free_count(), total_pages - 2);
        assert_eq!(sched.prefix_tree.snapshots.free_count(), total_snaps - 1);

        sched.try_admit_waiting().unwrap();
        assert_eq!(sched.active_count(), 1);
        let c_req = sched.resident.values().next().unwrap();
        assert_eq!(c_req.handle.id, 3);
        assert_eq!(c_req.cached_prompt_tokens, 128);
        assert_eq!(c_req.pinned_pages.len(), 2);
        assert_eq!(sched.prefix_hits_total, 1);
    }

    #[test]
    fn h2_plan_projected_time_does_not_multiply_by_resident_count() {
        let mut sched = UsefulWorkScheduler::new(
            "test-h2",
            &simple_graphs(),
            4,
            256,
            64,
            1024,
            256,
            16,
            5,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();
        let decode_key = sched.catalog[1].cost_key;
        sched.costs.observe(decode_key, 10_000_000, 0, 1_000); // 10 ms decode
        let tp_key = sched.catalog[0].cost_key;
        sched.costs.observe(tp_key, 10_000_000, 0, 1_000);

        for id in 1..=4 {
            sched.enqueue_request(make_req(id, vec![id as u32; 4])).unwrap();
        }
        sched.advance_to(10_000).unwrap();
        // Complete TerminalPrefill for all 4 residents so all 4 are decoders.
        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 10_000_000,
            wall_duration_ns: 10_000_000,
            was_isolated: true,
        };
        for fence in 1..=4u64 {
            let p = sched.plan().unwrap();
            sched.commit(&p, fence).unwrap();
            let rec = dummy_rec(0, p.lanes[0].generation, fence, 7);
            sched.complete(fence, &[rec], timing, 10_000 + fence * 1_000).unwrap();
        }
        // Commit 1 in-flight 10 ms decode frame.
        let p1 = sched.plan().unwrap();
        sched.commit(&p1, 5).unwrap();
        // Second pipelined plan must still see valid Fresh cost (not stale from 4× inflated proj_now_ns!).
        let p2 = sched.plan();
        assert!(p2.is_some());
    }

    #[test]
    fn pipelined_inflight2_early_eos_defers_slot_and_page_reclamation_until_later_fence_completes()
    {
        let mut sched = UsefulWorkScheduler::new(
            "test-pipelined-eos",
            &simple_graphs(),
            2,
            256,
            64,
            1024,
            256,
            8,
            3,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        let tp_key = sched.catalog[0].cost_key;
        let dec_key = sched.catalog[1].cost_key;
        sched.costs.observe(tp_key, 1_000_000, 0, 10);
        sched.costs.observe(dec_key, 1_000_000, 0, 10);

        sched.enqueue_request(make_req(1, vec![10; 8])).unwrap();
        sched.advance_to(100).unwrap();
        let initial_free_pages = sched.prefix_tree.pages.free_count();
        assert_eq!(initial_free_pages, 6); // 2 pages allocated to req 1

        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 1_000_000,
            wall_duration_ns: 1_000_000,
            was_isolated: true,
        };

        // Finish TerminalPrefill (fence 1).
        let p_tp = sched.plan().unwrap();
        sched.commit(&p_tp, 1).unwrap();
        sched
            .complete(1, &[dummy_rec(0, p_tp.lanes[0].generation, 1, 50)], timing, 1_000)
            .unwrap();

        // Pipeline TWO Decode frames back-to-back (fences 2 & 3 -> inflight == 2!).
        let p_d1 = sched.plan().expect("frame 0 decode");
        sched.commit(&p_d1, 2).unwrap();
        let p_d2 = sched.plan().expect("frame 1 pipelined decode");
        sched.commit(&p_d2, 3).unwrap();
        assert_eq!(sched.inflight_count(), 2);

        // Frame 0 (fence 2) hits EOS early while Frame 1 (fence 3) is STILL running on GPU!
        let mut eos_rec = dummy_rec(0, p_d1.lanes[0].generation, 2, 51);
        eos_rec.status = CompletionStatus::StoppedEos;
        let bursts_f2 = sched.complete(2, &[eos_rec], timing, 2_000).unwrap();
        assert_eq!(bursts_f2.len(), 1);
        assert!(bursts_f2[0].finished);
        assert_eq!(bursts_f2[0].finish_reason, Some(FinishReason::Stop));

        // CRITICAL INVARIANT: slot & KV pages MUST NOT be released at fence 2 while fence 3 is
        // still executing on GPU!
        assert_eq!(sched.active_count(), 1, "slot must remain pinned until fence 3 completes");
        assert_eq!(
            sched.prefix_tree.pages.free_count(),
            initial_free_pages,
            "KV pages must not be freed while fence 3 is in flight"
        );
        assert_eq!(sched.take_released_count(), 0);
        // And `plan()` must NOT schedule another frame for the already-finished slot!
        assert!(sched.plan().is_none());

        // Frame 1 (fence 3) finishes with a trailing token -> MUST emit ZERO ghost bursts and
        // NOW release slot + KV pages cleanly behind Fence(3)!
        let trailing_rec = dummy_rec(0, p_d2.lanes[0].generation, 3, 99);
        let bursts_f3 = sched.complete(3, &[trailing_rec], timing, 3_000).unwrap();
        assert!(
            bursts_f3.is_empty(),
            "trailing pipelined frame after EOS must emit zero ghost bursts"
        );
        assert_eq!(sched.active_count(), 0);
        assert_eq!(sched.take_released_count(), 1);
        sched.prefix_tree.advance_completed(Fence(3));
        assert_eq!(
            sched.prefix_tree.pages.free_count(),
            8,
            "all 8 KV pages must be cleanly reclaimed once fence 3 completes"
        );
    }

    #[test]
    fn pipelined_inflight2_decode_page_growth_and_oom_drain_for_preemption() {
        let mut sched = UsefulWorkScheduler::new(
            "test-pipelined-kv-growth",
            &simple_graphs(),
            2,
            256,
            64, // standard 64-token KV pages
            1024,
            256,
            4, // tight 4-page pool: 2 requests x 2 pages = full (128 tokens capacity each)!
            3,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        let tp_key = sched.catalog[0].cost_key;
        let dec_key = sched.catalog[1].cost_key;
        sched.costs.observe(tp_key, 1_000_000, 0, 10);
        sched.costs.observe(dec_key, 1_000_000, 0, 10);

        // Two requests, each with 64-token prompt -> each takes 2 pages (1 prompt + 1 output = 128 tok cap).
        let mut req1 = make_req(1, vec![1; 64]);
        req1.max_output_tokens = 128;
        let mut req2 = make_req(2, vec![2; 64]);
        req2.max_output_tokens = 128;
        sched.enqueue_request(req1).unwrap();
        sched.enqueue_request(req2).unwrap();
        sched.advance_to(100).unwrap();
        assert_eq!(sched.active_count(), 2);
        assert_eq!(sched.prefix_tree.pages.free_count(), 0);

        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 1_000_000,
            wall_duration_ns: 1_000_000,
            was_isolated: true,
        };
        // Complete TerminalPrefill for both (each now has consumed=64, generated=1 -> 65 tokens).
        let mut fence = 0u64;
        for _ in 0..2 {
            fence += 1;
            let p = sched.plan().unwrap();
            sched.commit(&p, fence).unwrap();
            sched
                .complete(fence, &[dummy_rec(0, p.lanes[0].generation, fence, 10)], timing, fence * 1_000)
                .unwrap();
        }

        // Advance 63 decode steps so each request reaches consumed=64, generated=64
        // (kv_consumed=127: 2 pages cover Frame 0 [pos 127], while Frame 1 [pos 128] needs page 3!).
        for _ in 0..63 {
            fence += 1;
            let p = sched.plan().unwrap();
            sched.commit(&p, fence).unwrap();
            let recs: Vec<CompletionRecord> = p
                .lanes
                .iter()
                .enumerate()
                .map(|(i, l)| dummy_rec(i, l.generation, fence, 11))
                .collect();
            sched.complete(fence, &recs, timing, fence * 1_000).unwrap();
        }

        // Commit Frame 0 -> inflight == 1 (Frame 0 fits in page 1 [pos 127]; Frame 1 needs page 2 [pos 128]!).
        fence += 1;
        let p_f0 = sched.plan().unwrap();
        sched.commit(&p_f0, fence).unwrap();

        // While Frame 0 is in flight, KV pool is full (0 free pages) and C2 forbids preempting in-flight
        // decoders, so `ensure_decode_page_growth()` cannot grow page 3 yet -> `plan()` MUST return None
        // to drain the pipeline cleanly before preemption!
        assert!(!sched.ensure_decode_page_growth().unwrap());
        assert!(
            sched.plan().is_none(),
            "must drain inflight pipeline when a decoder lacks KV pages for the 2nd pipelined frame"
        );

        // Once Frame 0 completes (inflight == 0), `ensure_decode_page_growth` cleanly preempts the
        // newest idle decoder and allocates page 3 for the surviving decoder!
        let recs_f0: Vec<CompletionRecord> = p_f0
            .lanes
            .iter()
            .enumerate()
            .map(|(i, l)| dummy_rec(i, l.generation, fence, 13))
            .collect();
        sched.complete(fence, &recs_f0, timing, fence * 1_000).unwrap();
        assert!(sched.ensure_decode_page_growth().unwrap());
        assert_eq!(sched.active_count(), 1);
        assert_eq!(sched.queued_count(), 1);
    }

    #[test]
    fn acceptance_profile_ages_during_ordinary_decode_fallback_and_recovers() {
        let graphs = vec![
            GraphContract {
                name: "terminal_prefill_64".to_string(),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: 64,
                prefill_capacity: 64,
                packed_token_capacity: 64,
                state_rows_per_request: 1,
                ..GraphContract::default()
            },
            GraphContract {
                name: "decode_b1".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 1,
                state_rows_per_request: 1,
                ..GraphContract::default()
            },
            GraphContract {
                name: "spec_d3".to_string(),
                kind: ProgramKind::Speculative as i32,
                batch_capacity: 1,
                token_capacity: 4,
                draft_tokens: Some(3),
                verify_tokens: Some(4),
                packed_token_capacity: 4,
                state_rows_per_request: 1,
                ..GraphContract::default()
            },
        ];
        let mut sched = UsefulWorkScheduler::new(
            "test-spec-recovery",
            &graphs,
            2,
            256,
            64,
            1024,
            256,
            16,
            3,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();
        let tp_k = sched.catalog[0].cost_key;
        let dec_k = sched.catalog[1].cost_key;
        let spec_k = sched.catalog[2].cost_key;
        sched.costs.observe(tp_k, 10_000_000, 0, 10);
        sched.costs.observe(dec_k, 10_000_000, 0, 10);
        sched.costs.observe(spec_k, 15_000_000, 0, 10);

        let mut req = make_req(1, vec![5; 8]);
        req.max_output_tokens = 256;
        sched.enqueue_request(req).unwrap();
        sched.advance_to(100).unwrap();

        let dec_timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 10_000_000,
            wall_duration_ns: 10_000_000,
            was_isolated: true,
        };
        let spec_timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 15_000_000,
            wall_duration_ns: 15_000_000,
            was_isolated: true,
        };
        let mut fence = 1u64;
        let p_tp = sched.plan().unwrap();
        sched.commit(&p_tp, fence).unwrap();
        sched
            .complete(fence, &[dummy_rec(0, p_tp.lanes[0].generation, fence, 10)], dec_timing, 1_000)
            .unwrap();

        // Simulate consecutive speculative rejections (offered=3, accepted=0) so it falls back to Decode!
        let mut fell_back_to_decode = false;
        for _ in 0..16 {
            fence += 1;
            let p = sched.plan().unwrap();
            if p.kind == ProgramKind::Decode {
                fell_back_to_decode = true;
                break;
            }
            sched.commit(&p, fence).unwrap();
            let mut rec = dummy_rec(0, p.lanes[0].generation, fence, 11);
            rec.offered_drafts = 3;
            rec.accepted_drafts = 0;
            rec.verification_width = 4;
            sched.complete(fence, &[rec], spec_timing, fence * 1_000).unwrap();
        }
        assert!(fell_back_to_decode, "request should fall back to Decode after rejections");

        let slot = *sched.resident.keys().next().unwrap();
        let weight_before = sched.resident[&slot].acceptance.weight(0);
        assert!(weight_before > 1.0);

        // Run ordinary Decode steps (eff_offered == 0) and confirm acceptance weight decays (half-life 32)
        // and the request recovers back to Speculative!
        let mut recovered_spec = false;
        for _ in 0..80 {
            fence += 1;
            let p = sched.plan().unwrap();
            if p.kind == ProgramKind::Speculative {
                recovered_spec = true;
                break;
            }
            sched.commit(&p, fence).unwrap();
            let rec = dummy_rec(0, p.lanes[0].generation, fence, 12);
            sched
                .complete(fence, &[rec], dec_timing, fence * 10_000_000)
                .unwrap();
        }
        let weight_after = sched.resident[&slot].acceptance.weight(0);
        assert!(
            weight_after < weight_before,
            "ordinary Decode steps must age acceptance weights (before={weight_before}, after={weight_after})"
        );
        assert!(
            recovered_spec,
            "request must recover back to Speculative after ordinary Decode fallback ages stale rejections"
        );
    }

    #[test]
    fn checkpoint_extra_work_fraction_drops_short_prompt_split_and_keeps_cheap_split() {
        let mk = |name: &str, kind: ProgramKind, cap: u64| GraphContract {
            name: name.to_string(),
            kind: kind as i32,
            batch_capacity: 1,
            token_capacity: cap,
            prefill_capacity: cap,
            packed_token_capacity: cap,
            state_rows_per_request: 1,
            ..GraphContract::default()
        };
        let graphs = vec![
            mk("prefill_128", ProgramKind::Prefill, 128),
            mk("prefill_512", ProgramKind::Prefill, 512),
            mk("prefill_2048", ProgramKind::Prefill, 2048),
            mk("terminal_128", ProgramKind::TerminalPrefill, 128),
            mk("terminal_512", ProgramKind::TerminalPrefill, 512),
            mk("terminal_2048", ProgramKind::TerminalPrefill, 2048),
            mk("decode_b1", ProgramKind::Decode, 1),
        ];
        let sched = UsefulWorkScheduler::new(
            "test-cp-extra-work",
            &graphs,
            2,
            4096,
            64,
            1024,
            256,
            128,
            3,
            8,
            8,
            PolicyConfig::balanced(), // default checkpoint_extra_work_fraction = 0.05
            None,
        )
        .unwrap();

        // 1. Short 100-token prompt with cut at 64:
        //    unsplit = terminal_128 (128); split = prefill_128 (128) + terminal_128 (128) = 256 (+100% >> 5%).
        //    MUST be dropped so short prompts do not double TTFT!
        let short_targets = sched.compute_checkpoint_targets(
            100,
            0,
            &[MessageCut {
                token_offset: 64,
                role: RetentionRole::Message,
            }],
        );
        assert!(
            short_targets.is_empty(),
            "short 100-token prompt must not split 128 -> 64+36 under 5% extra-work budget: {short_targets:?}"
        );

        // 2. Large 2500-token prompt with cut at 2048:
        //    unsplit = prefill_2048 (2048) + terminal_512 (512) = 2560;
        //    split at 2048 = prefill_2048 (2048) + terminal_512 (512) = 2560 (+0% <= 5%)!
        let large_targets = sched.compute_checkpoint_targets(
            2500,
            0,
            &[MessageCut {
                token_offset: 2048,
                role: RetentionRole::Message,
            }],
        );
        assert!(
            large_targets.iter().any(|&(off, _)| off == 2048),
            "zero-overhead 2048 checkpoint cut must be preserved: {large_targets:?}"
        );
    }

    #[test]
    fn prefix_history_not_hashed_when_prefix_cache_disabled_and_cached_when_blocked() {
        // Pool has 2 pages, max_active = 2: first request (64 tok -> 2 pages) fills the pool,
        // leaving second request blocked in `waiting` across multiple `try_admit_waiting()` ticks!
        let mut sched_off = UsefulWorkScheduler::new(
            "test-no-hash",
            &simple_graphs(),
            2,
            256,
            64,
            1024,
            256,
            2,
            3,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap()
        .with_prefix_cache_enabled(false);
        sched_off.enqueue_request(make_req(1, vec![1; 64])).unwrap();
        sched_off.enqueue_request(make_req(2, vec![2; 64])).unwrap();
        for tick in 1..=5u64 {
            sched_off.advance_to(tick * 1_000).unwrap();
        }
        assert_eq!(sched_off.queued_count(), 1);
        assert!(
            sched_off.waiting[0].prefix_history.is_none(),
            "disabled prefix cache must NEVER compute BLAKE2b PrefixHistory"
        );

        let mut sched_on = UsefulWorkScheduler::new(
            "test-cached-hash",
            &simple_graphs(),
            2,
            256,
            64,
            1024,
            256,
            2,
            3,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();
        sched_on.enqueue_request(make_req(1, vec![1; 64])).unwrap();
        sched_on.enqueue_request(make_req(2, vec![2; 64])).unwrap();
        sched_on.advance_to(1_000).unwrap();
        assert_eq!(sched_on.queued_count(), 1);
        let first_key = sched_on.waiting[0]
            .prefix_history
            .as_ref()
            .expect("cached once when prefix cache enabled")
            .key_at(64);
        sched_on.advance_to(2_000).unwrap();
        assert_eq!(
            sched_on.waiting[0].prefix_history.as_ref().unwrap().key_at(64),
            first_key
        );
    }

    #[test]
    fn acceptance_probe_charges_floor_when_profitable_and_net_excess_when_unprofitable_and_clears_on_idle(
    ) {
        let graphs = vec![
            GraphContract {
                name: "terminal_prefill_64".to_string(),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: 64,
                prefill_capacity: 64,
                packed_token_capacity: 64,
                state_rows_per_request: 1,
                ..GraphContract::default()
            },
            GraphContract {
                name: "decode_b1".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 1,
                state_rows_per_request: 1,
                ..GraphContract::default()
            },
            GraphContract {
                name: "spec_b1_d3".to_string(),
                kind: ProgramKind::Speculative as i32,
                batch_capacity: 1,
                token_capacity: 4,
                draft_tokens: Some(3),
                verify_tokens: Some(4),
                packed_token_capacity: 4,
                state_rows_per_request: 1,
                ..GraphContract::default()
            },
        ];
        let mut sched = UsefulWorkScheduler::new(
            "test-probe-debt",
            &graphs,
            2,
            256,
            64,
            1024,
            256,
            16,
            3,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();
        let tp_k = sched.catalog[0].cost_key;
        let dec_k = sched.catalog[1].cost_key;
        let spec_k = sched.catalog[2].cost_key;
        sched.costs.observe(tp_k, 10_000_000, 0, 10);
        sched.costs.observe(dec_k, 8_500_000, 0, 10); // 8.5 ms
        sched.costs.observe(spec_k, 15_400_000, 0, 10); // 15.4 ms

        let mut req = make_req(1, vec![5; 8]);
        req.max_output_tokens = 256;
        sched.enqueue_request(req).unwrap();
        sched.advance_to(100).unwrap();

        let dec_timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 8_500_000,
            wall_duration_ns: 8_500_000,
            was_isolated: true,
        };
        let spec_timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 15_400_000,
            wall_duration_ns: 15_400_000,
            was_isolated: true,
        };

        let mut fence = 1u64;
        let mut now_ns = 1_000u64;
        let p_tp = sched.plan().unwrap();
        sched.commit(&p_tp, fence).unwrap();
        let bursts = sched
            .complete(fence, &[dummy_rec(0, p_tp.lanes[0].generation, fence, 10)], dec_timing, now_ns)
            .unwrap();
        for b in &bursts {
            sched.published_output(b.handle, fence, now_ns);
        }

        // Drive Request 1 into ordinary Decode fallback via speculative rejections.
        loop {
            fence += 1;
            now_ns += 15_400_000;
            let p = sched.plan().unwrap();
            if p.kind == ProgramKind::Decode {
                break;
            }
            sched.commit(&p, fence).unwrap();
            let mut rec = dummy_rec(0, p.lanes[0].generation, fence, 11);
            rec.offered_drafts = 3;
            rec.accepted_drafts = 0;
            rec.verification_width = 4;
            let bursts = sched.complete(fence, &[rec], spec_timing, now_ns).unwrap();
            for b in &bursts {
                sched.published_output(b.handle, fence, now_ns);
            }
        }

        // Run ordinary Decode steps until an AcceptanceLearning wakeup probe fires.
        let mut probe_plan = None;
        for _ in 0..80 {
            fence += 1;
            now_ns += 8_500_000;
            let p = sched.plan().unwrap();
            if p.reason == SelectionReason::AcceptanceLearning {
                probe_plan = Some(p);
                break;
            }
            sched.commit(&p, fence).unwrap();
            let rec = dummy_rec(0, p.lanes[0].generation, fence, 12);
            let bursts = sched.complete(fence, &[rec], dec_timing, now_ns).unwrap();
            for b in &bursts {
                sched.published_output(b.handle, fence, now_ns);
            }
        }
        let p_prof = probe_plan.expect("wakeup probe must fire after decode fallback");
        let credit_before_profitable = sched.ledgers.acceptance.credit_ns();

        // 1. Profitable probe: emits 3 tokens in 15.4 ms (3/15.4 = 0.195 > 1/8.5 = 0.118) ->
        //    charges only the 1 ms floor (capped by spec_ns) so probes stay gently rate-limited
        //    while re-arming in ~3-4 ordinary steps (~30 ms, zero lockout!).
        sched.commit(&p_prof, fence).unwrap();
        let mut rec_good = dummy_rec(0, p_prof.lanes[0].generation, fence, 20);
        rec_good.tokens = vec![20, 21, 22];
        rec_good.emitted_count = 3;
        rec_good.offered_drafts = 3;
        rec_good.accepted_drafts = 2;
        rec_good.verification_width = 4;
        now_ns += 15_400_000;
        let bursts = sched.complete(fence, &[rec_good], spec_timing, now_ns).unwrap();
        for b in &bursts {
            sched.published_output(b.handle, fence, now_ns);
        }
        let charged_prof = credit_before_profitable - sched.ledgers.acceptance.credit_ns();
        assert!(
            (charged_prof - (ACCEPTANCE_PROBE_MIN_CHARGE_NS as f64)).abs() < 1e-6,
            "profitable probe must charge 1 ms floor (got {:.3} ms)",
            charged_prof / 1_000_000.0
        );
        assert!(
            !sched.ledgers.can_probe_acceptance(),
            "profitable probe must drop slightly below cap so probing stays gently rate-limited"
        );
        // Fast re-arming check: ~3-4 ordinary steps (~30 ms) fully re-arm the ledger (zero lockout).
        let mut rearm_steps = 0usize;
        while !sched.ledgers.can_probe_acceptance() {
            fence += 1;
            let p = sched.plan().unwrap();
            assert_eq!(p.reason, SelectionReason::Ordinary);
            let step_timing = if p.kind == ProgramKind::Speculative {
                spec_timing
            } else {
                dec_timing
            };
            now_ns += step_timing.gpu_duration_ns;
            sched.commit(&p, fence).unwrap();
            let rec = dummy_rec(0, p.lanes[0].generation, fence, 25);
            let bursts = sched.complete(fence, &[rec], step_timing, now_ns).unwrap();
            for b in &bursts {
                sched.published_output(b.handle, fence, now_ns);
            }
            rearm_steps += 1;
            assert!(
                rearm_steps <= 4,
                "profitable probe floor must re-arm within 4 ordinary steps (zero lockout)"
            );
        }
        assert!(
            (3..=4).contains(&rearm_steps),
            "expected 3-4 ordinary steps (~30 ms) to re-arm after 1 ms floor, got {rearm_steps}"
        );
        assert!(sched.ledgers.can_probe_acceptance());

        // 2. Unprofitable probe: drive back into Decode fallback, wait for next AcceptanceLearning
        //    probe, and reject all drafts (1 token emitted in 15.4 ms) -> charges ONLY 6.9 ms excess!
        let slot = *sched.resident.keys().next().unwrap();
        for _ in 0..10 {
            sched
                .resident
                .get_mut(&slot)
                .unwrap()
                .acceptance
                .observe_binary(3, 0, false, &mut sched.population_prior);
        }
        let mut probe_fail = None;
        for _ in 0..80 {
            fence += 1;
            now_ns += 8_500_000;
            let p = sched.plan().unwrap();
            if p.reason == SelectionReason::AcceptanceLearning {
                probe_fail = Some(p);
                break;
            }
            sched.commit(&p, fence).unwrap();
            let rec = dummy_rec(0, p.lanes[0].generation, fence, 13);
            let bursts = sched.complete(fence, &[rec], dec_timing, now_ns).unwrap();
            for b in &bursts {
                sched.published_output(b.handle, fence, now_ns);
            }
        }
        let p_unprof = probe_fail.expect("second wakeup probe must fire");
        let credit_before_unprof = sched.ledgers.acceptance.credit_ns();
        sched.commit(&p_unprof, fence).unwrap();
        let mut rec_bad = dummy_rec(0, p_unprof.lanes[0].generation, fence, 30);
        rec_bad.offered_drafts = 3;
        rec_bad.accepted_drafts = 0;
        rec_bad.verification_width = 4;
        now_ns += 15_400_000;
        let bursts = sched.complete(fence, &[rec_bad], spec_timing, now_ns).unwrap();
        for b in &bursts {
            sched.published_output(b.handle, fence, now_ns);
        }
        let charged = credit_before_unprof - sched.ledgers.acceptance.credit_ns();
        assert!(
            (charged - 6_900_000.0).abs() < 1e-3,
            "unprofitable probe must charge only net excess 6.9 ms (15.4 - 8.5), got {:.3} ms",
            charged / 1_000_000.0
        );
        assert!(
            sched.ledgers.acceptance.credit_ns() > 0.0,
            "with 10 ms cap and 6.9 ms excess charge, credit remains positive (no lockout!)"
        );

        // 3. Even if acceptance ledger enters negative debt, finishing Request 1 and going idle
        //    clears negative debt so Request 2 starts completely fresh!
        sched.ledgers.acceptance.start_episode();
        sched.ledgers.acceptance.finish_episode(20_000_000);
        assert!(sched.ledgers.acceptance.credit_ns() < 0.0);
        assert!(sched.cancel_request(1));
        assert_eq!(sched.active_count(), 0);
        sched.advance_to(now_ns + 1_000).unwrap();
        assert_eq!(
            sched.ledgers.acceptance.credit_ns(),
            0.0,
            "on_idle() must clear negative acceptance debt between requests"
        );
    }

    #[test]
    fn c8_spec_b8_d3_unprofitable_probe_over_b8_d2_pays_true_excess_and_stays_pipelined() {
        let mk = |name: &str, kind: ProgramKind, batch: u64, draft: Option<u32>, verify: Option<u32>| {
            let w = verify.unwrap_or(1) as u64;
            GraphContract {
                name: name.to_string(),
                kind: kind as i32,
                batch_capacity: batch,
                token_capacity: w,
                prefill_capacity: if kind == ProgramKind::TerminalPrefill { w } else { 0 },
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
            }
        };
        let graphs = vec![
            mk("terminal_prefill_64", ProgramKind::TerminalPrefill, 1, None, Some(64)),
            mk("decode_b8", ProgramKind::Decode, 8, None, None),
            mk("speculative_mtp_b4_d3", ProgramKind::Speculative, 4, Some(3), Some(4)),
            mk("speculative_mtp_b8_d2", ProgramKind::Speculative, 8, Some(2), Some(3)),
            mk("speculative_mtp_b8_d3", ProgramKind::Speculative, 8, Some(3), Some(4)),
        ];
        let mut sched = UsefulWorkScheduler::new(
            "c8-b8-spec-test",
            &graphs,
            8,
            4096,
            64,
            1024,
            256,
            256,
            9,
            16,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        let mut now_ns = 1_000_000u64;
        // Seed measured timings:
        // decode_b8 = 20ms (0.400 tok/ms), b4_d3 = 30ms, b8_d2 = 28ms, b8_d3 = 33ms.
        sched.costs.observe(GraphCostKey::from_contract(&graphs[0]), 10_000_000, 0, now_ns);
        sched.costs.observe(GraphCostKey::from_contract(&graphs[1]), 20_000_000, 0, now_ns);
        sched.costs.observe(GraphCostKey::from_contract(&graphs[2]), 30_000_000, 0, now_ns);
        sched.costs.observe(GraphCostKey::from_contract(&graphs[3]), 28_000_000, 0, now_ns);
        sched.costs.observe(GraphCostKey::from_contract(&graphs[4]), 33_000_000, 0, now_ns);

        // Admit 8 requests and complete their terminal prefill so all 8 are active decoders.
        for id in 1..=8u64 {
            sched
                .enqueue_request(SchedulerRequest {
                    id,
                    prompt_tokens: vec![1, 2, 3, 4],
                    message_cuts: Vec::new(),
                    max_output_tokens: 256,
                    seed: id,
                    sampling: None,
                    core_parameters: Vec::new(),
                    cache_salt: None,
                    skip_prefix_cache_write: true,
                    constrained: false,
                    has_host_stops: false,
                    arrival_ns: now_ns,
                })
                .unwrap();
        }
        sched.advance_to(now_ns).unwrap();
        assert_eq!(sched.active_count(), 8);

        let mut fence = 0u64;
        for _ in 0..8 {
            fence += 1;
            let p = sched.plan().unwrap();
            assert_eq!(p.kind, ProgramKind::TerminalPrefill);
            sched.commit(&p, fence).unwrap();
            now_ns += 10_000_000;
            let rec = CompletionRecord {
                lane: 0,
                generation: p.lanes[0].generation as i64,
                submission_sequence: fence as i64,
                consumed_tokens: 4,
                generated_tokens: 1,
                token_id: 10,
                status: CompletionStatus::Running,
                error_code: 0,
                emitted_count: 1,
                offered_drafts: 0,
                accepted_drafts: 0,
                copy_offered_mask: 0,
                draft_cache_consumed: -1,
                verification_width: 1,
                tokens: vec![10],
            };
            let timing = FrameTiming {
                fence,
                frame_index: 0,
                gpu_duration_ns: 10_000_000,
                wall_duration_ns: 10_000_000,
                was_isolated: true,
            };
            let bursts = sched.complete(fence, &[rec], timing, now_ns).unwrap();
            for b in bursts {
                sched.published_output(b.handle, fence, now_ns);
            }
        }

        // Prime all 8 decoders so d0=0.90, d1=0.85 are well-learned (making b8_d2 win Ordinary at
        // ~0.786 tok/ms), while d2=0.50 has low weight so b8_d3 triggers an AcceptanceLearning probe!
        for r in sched.resident.values_mut() {
            let mut pop = PopulationPrior::new();
            for _ in 0..128 {
                pop.observe(0, 0.90);
                pop.observe(1, 0.85);
                pop.observe(2, 0.50);
            }
            let mut prof = AcceptanceProfile::from_population(&pop);
            for _ in 0..32 {
                prof.observe_survival(&[0.90, 0.85], &mut pop);
            }
            r.acceptance = prof;
        }
        // Fill acceptance ledger to full 10 ms cap (without filling timing refresh cap).
        sched.ledgers.record_ordinary(400_000_000, 400_000_000);
        assert!(sched.ledgers.can_probe_acceptance());

        // Plan should select b8_d3 as AcceptanceLearning displacing b8_d2!
        let probe = sched.plan().expect("b8_d3 probe");
        assert_eq!(probe.reason, SelectionReason::AcceptanceLearning);
        assert_eq!(probe.program_name, "speculative_mtp_b8_d3");
        assert_eq!(probe.lanes.len(), 8);

        // Execute probe where all 8 lanes accept only 1 draft (2 tokens/lane = 16 tokens in 33ms = 0.485 tok/ms).
        // Even though 0.485 > decode_b8 (0.400), it is MUCH slower than displaced b8_d2 (~0.786)!
        // Therefore counterfactual excess charge MUST exceed the 1 ms floor (~12.6 ms excess)!
        let credit_before = sched.ledgers.acceptance.credit_ns();
        fence += 1;
        sched.commit(&probe, fence).unwrap();
        now_ns += 33_000_000;
        let recs: Vec<CompletionRecord> = probe
            .lanes
            .iter()
            .enumerate()
            .map(|(idx, l)| CompletionRecord {
                lane: idx,
                generation: l.generation as i64,
                submission_sequence: fence as i64,
                consumed_tokens: 6,
                generated_tokens: 3,
                token_id: 21,
                status: CompletionStatus::Running,
                error_code: 0,
                emitted_count: 2,
                offered_drafts: 3,
                accepted_drafts: 1,
                copy_offered_mask: 0,
                draft_cache_consumed: -1,
                verification_width: 4,
                tokens: vec![20, 21],
            })
            .collect();
        let timing_d3 = FrameTiming {
            fence,
            frame_index: 0,
            gpu_duration_ns: 33_000_000,
            wall_duration_ns: 33_000_000,
            was_isolated: true,
        };
        let bursts = sched.complete(fence, &recs, timing_d3, now_ns).unwrap();
        for b in bursts {
            sched.published_output(b.handle, fence, now_ns);
        }
        let charged_ms = (credit_before - sched.ledgers.acceptance.credit_ns()) / 1_000_000.0;
        assert!(
            charged_ms > 10.0,
            "unprofitable b8_d3 probe over faster b8_d2 must charge true excess (>10 ms), not 1 ms decode floor; got {charged_ms:.3} ms"
        );

        // Immediately after, scheduler settles on b8_d2 AND pipelines 2 frames in flight (inflight == 2)!
        let f1 = sched.plan().expect("frame 1 b8_d2");
        assert_eq!(f1.reason, SelectionReason::Ordinary);
        assert_eq!(f1.program_name, "speculative_mtp_b8_d2");
        assert!(!f1.requires_empty_window);
        fence += 1;
        sched.commit(&f1, fence).unwrap();
        assert_eq!(sched.inflight_count(), 1);

        let f2 = sched
            .plan()
            .expect("frame 2 b8_d2 must pipeline with inflight == 2!");
        assert_eq!(f2.reason, SelectionReason::Ordinary);
        assert_eq!(f2.program_name, "speculative_mtp_b8_d2");
        fence += 1;
        sched.commit(&f2, fence).unwrap();
        assert_eq!(sched.inflight_count(), 2);
    }

    #[test]
    fn terminal_snapshot_exhausted_falls_back_without_arming_row_zero() {
        let mut graphs = simple_graphs();
        graphs.push(GraphContract {
            name: "snapshot_b1".to_string(),
            kind: ProgramKind::Snapshot as i32,
            batch_capacity: 1,
            token_capacity: 1,
            packed_token_capacity: 1,
            state_rows_per_request: 1,
            ..GraphContract::default()
        });
        let mut sched = UsefulWorkScheduler::new(
            "test-exhausted-snap",
            &graphs,
            2,
            256,
            16,
            1024,
            256,
            8,
            3,
            1,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        // Exhaust the sole snapshot row so `snapshots.alloc()` returns `None`.
        let held = sched
            .prefix_tree
            .snapshots
            .alloc()
            .expect("sole snapshot row");
        assert!(sched.prefix_tree.snapshots.alloc().is_none());

        // 1. Finish path: when no snapshot row is free, request retires directly instead of
        //    arming a GPU `ProgramKind::Snapshot` with null row 0.
        let mut req1 = make_req(1, vec![1, 2, 3, 4]);
        req1.max_output_tokens = 1;
        sched.enqueue_request(req1).unwrap();
        sched.advance_to(1_000).unwrap();
        let plan = sched.plan().expect("terminal prefill plan");
        assert_eq!(plan.kind, ProgramKind::TerminalPrefill);
        sched.commit(&plan, 1).unwrap();
        let rec = CompletionRecord {
            lane: 0,
            generation: plan.lanes[0].generation as i64,
            submission_sequence: 1,
            consumed_tokens: 4,
            generated_tokens: 1,
            token_id: 99,
            status: CompletionStatus::StoppedLength,
            error_code: 0,
            emitted_count: 1,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            draft_cache_consumed: -1,
            verification_width: 1,
            tokens: vec![99],
        };
        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 100_000,
            wall_duration_ns: 100_000,
            was_isolated: true,
        };
        let bursts = sched.complete(1, &[rec], timing, 2_000).unwrap();
        assert_eq!(bursts.len(), 1);
        assert!(bursts[0].finished);
        assert_eq!(
            sched.active_count(),
            0,
            "finished request must retire directly when snapshot rows are exhausted"
        );
        assert!(
            sched.plan().is_none(),
            "must never schedule ProgramKind::Snapshot with row 0"
        );

        // 2. Preempt path: when no snapshot row is free, preemption falls back to immediate
        //    release + requeue instead of arming a row-0 Snapshot.
        let req2 = make_req(2, vec![5, 6, 7, 8]);
        sched.enqueue_request(req2).unwrap();
        sched.advance_to(3_000).unwrap();
        let plan2 = sched.plan().expect("req2 terminal prefill");
        sched.commit(&plan2, 2).unwrap();
        let rec2 = CompletionRecord {
            lane: 0,
            generation: plan2.lanes[0].generation as i64,
            submission_sequence: 2,
            consumed_tokens: 4,
            generated_tokens: 1,
            token_id: 42,
            status: CompletionStatus::Running,
            error_code: 0,
            emitted_count: 1,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            draft_cache_consumed: -1,
            verification_width: 1,
            tokens: vec![42],
        };
        sched.complete(2, &[rec2], timing, 4_000).unwrap();
        assert_eq!(sched.active_count(), 1);
        assert!(sched.preempt_newest_decoder(None));
        assert_eq!(
            sched.active_count(),
            0,
            "preempted request must be released immediately when snapshot rows are exhausted"
        );
        assert_eq!(
            sched.waiting.len(),
            1,
            "preempted request must be re-enqueued for recompute"
        );
        assert!(
            sched
                .resident
                .values()
                .all(|r| !r.needs_terminal_snapshot || r.terminal_snapshot.is_some()),
            "no resident request may arm needs_terminal_snapshot without a SnapshotId"
        );

        // Release held row so Drop/sanity is clean.
        sched.prefix_tree.snapshots.free(held);
    }

    struct RejectingFetchHostStore {
        hit: Option<HostHit>,
    }

    impl HostStore for RejectingFetchHostStore {
        fn lookup(&mut self, history: &PrefixHistory, resident_consumed: u64) -> Option<HostHit> {
            self.hit.clone().filter(|h| {
                h.consumed_tokens > resident_consumed
                    && history.key_at(h.consumed_tokens) == Some(h.key)
            })
        }
        fn fetch(&mut self, _hit: &HostHit, _ticket_id: TicketId) -> Result<(), TemperError> {
            Err(TemperError::Checkpoint("simulated fetch failure".to_string()))
        }
        fn store(&mut self, _offer: StoreOffer) -> Result<StoreOutcome, TemperError> {
            Ok(StoreOutcome::Present)
        }
        fn poll(&mut self, _out: &mut Vec<StoreEvent>) -> Result<(), TemperError> {
            Ok(())
        }
        fn stats(&self) -> superalloy_temper::StoreStats {
            superalloy_temper::StoreStats::default()
        }
        fn close_with_drain(&mut self, _timeout: Duration) -> Result<(), TemperError> {
            Ok(())
        }
    }

    #[test]
    fn admit_pins_matched_prefix_before_evicting_other_victim() {
        let graphs = simple_graphs();
        let mut sched = UsefulWorkScheduler::new(
            "test-pin-evict-other",
            &graphs,
            2,
            256,
            64,
            1024,
            256,
            4, // tight 4-page KV pool
            4,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        // Publish a 2-page matched checkpoint (larger -> lower GDSF priority than 1-page victims)
        // and two 1-page unrelated checkpoints so free_count == 0.
        let matched_prefix: Vec<u32> = (1..=128).collect();
        let p_match = sched.prefix_tree.pages.alloc(2).unwrap();
        let s_match = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_match = sched
            .publish_checkpoint(
                None,
                &matched_prefix,
                &[],
                p_match,
                s_match,
                RetentionRole::Message,
            )
            .unwrap();

        let other_a: Vec<u32> = (1000..1064).collect();
        let p_a = sched.prefix_tree.pages.alloc(1).unwrap();
        let s_a = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_a = sched
            .publish_checkpoint(None, &other_a, &[], p_a, s_a, RetentionRole::Message)
            .unwrap();

        let other_b: Vec<u32> = (2000..2064).collect();
        let p_b = sched.prefix_tree.pages.alloc(1).unwrap();
        let s_b = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_b = sched
            .publish_checkpoint(None, &other_b, &[], p_b, s_b, RetentionRole::Message)
            .unwrap();

        // Touch unrelated checkpoints so matched_prefix strictly ranks lowest for GDSF eviction.
        sched.prefix_tree.touch(cid_a).unwrap();
        sched.prefix_tree.touch(cid_b).unwrap();
        assert_eq!(sched.prefix_tree.pages.free_count(), 0);

        // Request extends matched_prefix by 10 tokens -> needs 3 prompt pages + 1 output = 4 total
        // (2 pinned from cid_match + 2 newly allocated by evicting cid_a and cid_b).
        let mut req_tokens = matched_prefix.clone();
        req_tokens.extend(5000..5010);
        sched.enqueue_request(make_req(1, req_tokens)).unwrap();

        sched.try_admit_waiting().unwrap();
        assert_eq!(sched.active_count(), 1);
        assert_eq!(sched.prefix_hits_total, 1);
        let r = sched.resident.values().next().unwrap();
        assert_eq!(r.pinned_checkpoint, Some(cid_match));
        assert_eq!(r.cached_prompt_tokens, 128);
        assert_eq!(sched.prefix_tree.get(cid_match).unwrap().direct_pins, 1);
        assert!(sched.prefix_tree.get(cid_a).is_none());
        assert!(sched.prefix_tree.get(cid_b).is_none());
    }

    #[test]
    fn admit_pins_matched_prefix_preventing_ancestor_compaction() {
        let graphs = simple_graphs();
        // 4-page pool with parent(1 page) -> single child(2 pages) + pinned_other(1 page) = 4.
        let mut sched = UsefulWorkScheduler::new(
            "test-pin-no-compact",
            &graphs,
            2,
            256,
            64,
            1024,
            256,
            4,
            4,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        let parent_tokens: Vec<u32> = (1..=64).collect();
        let p_parent = sched.prefix_tree.pages.alloc(1).unwrap();
        let s_parent = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_parent = sched
            .publish_checkpoint(
                None,
                &parent_tokens,
                &[],
                p_parent,
                s_parent,
                RetentionRole::Message,
            )
            .unwrap();
        let mut child2_tokens = parent_tokens.clone();
        child2_tokens.extend(65..=192);
        let p_child = sched.prefix_tree.pages.alloc(2).unwrap();
        let s_child = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_child = sched
            .publish_checkpoint(
                Some(cid_parent),
                &child2_tokens,
                &[],
                p_child,
                s_child,
                RetentionRole::Message,
            )
            .unwrap();
        // Give child higher GDSF priority than parent so parent would be compacted first if unpinned.
        for _ in 0..4 {
            sched.prefix_tree.touch(cid_child).unwrap();
        }
        let other_tokens: Vec<u32> = (9000..9064).collect();
        let p_other = sched.prefix_tree.pages.alloc(1).unwrap();
        let s_other = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_other = sched
            .publish_checkpoint(
                None,
                &other_tokens,
                &[],
                p_other,
                s_other,
                RetentionRole::Message,
            )
            .unwrap();
        sched.prefix_tree.pin(cid_other).unwrap();
        assert_eq!(sched.prefix_tree.pages.free_count(), 0);

        // Request matches parent (64 tok) + 10 divergent tokens -> needs 2 prompt + 1 output = 3
        // pages total (1 pinned from parent + 2 newly allocated from evicting child).
        let mut req_tokens = parent_tokens.clone();
        req_tokens.extend(7000..7010);
        sched.enqueue_request(make_req(2, req_tokens)).unwrap();

        sched.try_admit_waiting().unwrap();
        assert_eq!(sched.active_count(), 1);
        assert_eq!(sched.prefix_hits_total, 1);
        let r = sched.resident.values().next().unwrap();
        assert_eq!(r.pinned_checkpoint, Some(cid_parent));
        assert!(sched.prefix_tree.get(cid_parent).is_some());
        assert_eq!(sched.prefix_tree.get(cid_parent).unwrap().direct_pins, 1);
        assert!(sched.prefix_tree.get(cid_child).is_none());
        sched.prefix_tree.unpin(cid_other).unwrap();
    }

    #[test]
    fn admit_unpins_matched_prefix_when_only_matched_pages_exist_and_waits() {
        let graphs = simple_graphs();
        let mut sched = UsefulWorkScheduler::new(
            "test-pin-wait-no-leak",
            &graphs,
            2,
            256,
            64,
            1024,
            256,
            4,
            4,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        // Matched checkpoint holds 2 pages (unpinned), pinned unrelated checkpoint holds 1 page,
        // leaving 1 free page.
        let matched_prefix: Vec<u32> = (1..=128).collect();
        let p_match = sched.prefix_tree.pages.alloc(2).unwrap();
        let s_match = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_match = sched
            .publish_checkpoint(
                None,
                &matched_prefix,
                &[],
                p_match,
                s_match,
                RetentionRole::Message,
            )
            .unwrap();

        let held_tokens: Vec<u32> = (8000..8064).collect();
        let p_held = sched.prefix_tree.pages.alloc(1).unwrap();
        let s_held = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_held = sched
            .publish_checkpoint(
                None,
                &held_tokens,
                &[],
                p_held,
                s_held,
                RetentionRole::Message,
            )
            .unwrap();
        sched.prefix_tree.pin(cid_held).unwrap();
        assert_eq!(sched.prefix_tree.pages.free_count(), 1);

        // Request needs 3 prompt + 1 output = 4 pages (2 pinned from cid_match + 2 owned).
        // Only 1 page is free and cid_match is the only unpinned node -> must wait, not crash or leak pin.
        let mut req_tokens = matched_prefix.clone();
        req_tokens.extend(5000..5010);
        sched.enqueue_request(make_req(3, req_tokens)).unwrap();

        sched.try_admit_waiting().unwrap();
        assert_eq!(sched.active_count(), 0);
        assert_eq!(sched.queued_count(), 1);
        assert_eq!(
            sched.prefix_tree.get(cid_match).unwrap().direct_pins,
            0,
            "tentative pin must be released when admission defers"
        );

        // Release cid_held so its page becomes evictable -> waiting request now admits and reuses cid_match.
        sched.prefix_tree.unpin(cid_held).unwrap();
        sched.try_admit_waiting().unwrap();
        assert_eq!(sched.active_count(), 1);
        assert_eq!(sched.queued_count(), 0);
        assert_eq!(sched.prefix_hits_total, 1);
        let r = sched.resident.values().next().unwrap();
        assert_eq!(r.pinned_checkpoint, Some(cid_match));
        assert_eq!(sched.prefix_tree.get(cid_match).unwrap().direct_pins, 1);
    }

    #[test]
    fn admit_preserves_matched_prefix_when_host_restore_fetch_fails_after_eviction() {
        let graphs = simple_graphs();
        let prompt: Vec<u32> = (1..=135).collect(); // 2 full 64-tok pages + 7 tail tokens
        let offload = OffloadIdentity::derive("test-host-fail-pin", StateMode::Ordinary);
        let hist = PrefixHistory::new(offload, &prompt);
        let key_128 = hist.key_at(128).unwrap();

        let store = RejectingFetchHostStore {
            hit: Some(HostHit {
                key: key_128,
                consumed_tokens: 128,
                restore_pages: 1,
                transfer_bytes: 1024 + 256,
                disk_hit: None,
            }),
        };
        let mut sched = UsefulWorkScheduler::new(
            "test-host-fail-pin",
            &graphs,
            2,
            256,
            64,
            1024,
            256,
            4,
            4,
            4,
            8,
            PolicyConfig::balanced(),
            Some(Box::new(store)),
        )
        .unwrap();

        // Publish 1-page GPU prefix (64 tokens) plus a 3-page unrelated checkpoint so free_count == 0.
        // Touch the unrelated checkpoint so the 1-page GPU prefix would rank lowest if unpinned.
        let p_anc = sched.prefix_tree.pages.alloc(1).unwrap();
        let s_anc = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_anc = sched
            .publish_checkpoint(
                None,
                &prompt[..64],
                &[],
                p_anc,
                s_anc,
                RetentionRole::Message,
            )
            .unwrap();

        let other_tokens: Vec<u32> = (4000..4192).collect();
        let p_other = sched.prefix_tree.pages.alloc(3).unwrap();
        let s_other = sched.prefix_tree.snapshots.alloc().unwrap();
        let cid_other = sched
            .publish_checkpoint(
                None,
                &other_tokens,
                &[],
                p_other,
                s_other,
                RetentionRole::Message,
            )
            .unwrap();
        for _ in 0..8 {
            sched.prefix_tree.touch(cid_other).unwrap();
        }
        assert_eq!(sched.prefix_tree.pages.free_count(), 0);

        // Request matches cid_anc (64 tok) on GPU and sees deeper 128-tok host hit.
        // Host restore calls ensure_free_pages(1), then fetch() fails and rolls back ->
        // fallback admission must still find cid_anc intact and reuse it without error!
        sched.enqueue_request(make_req(4, prompt)).unwrap();
        sched.try_admit_waiting().unwrap();

        assert_eq!(sched.active_count(), 1);
        assert_eq!(sched.prefix_hits_total, 1);
        let r = sched.resident.values().next().unwrap();
        assert_eq!(r.pinned_checkpoint, Some(cid_anc));
        assert_eq!(r.cached_prompt_tokens, 64);
        assert_eq!(sched.prefix_tree.get(cid_anc).unwrap().direct_pins, 1);
        assert!(sched.prefix_tree.get(cid_other).is_none());
    }

    fn make_bucketed_prefill_graphs() -> Vec<GraphContract> {
        let mut graphs = Vec::new();
        for &cap in &[32u64, 128, 512, 1024] {
            graphs.push(GraphContract {
                name: format!("prefill_{cap}"),
                kind: ProgramKind::Prefill as i32,
                batch_capacity: 1,
                token_capacity: cap,
                prefill_capacity: cap,
                packed_token_capacity: cap,
                state_rows_per_request: 1,
                ..GraphContract::default()
            });
        }
        for &cap in &[32u64, 128, 512, 1024] {
            graphs.push(GraphContract {
                name: format!("term_prefill_{cap}"),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: cap,
                prefill_capacity: cap,
                packed_token_capacity: cap,
                state_rows_per_request: 1,
                ..GraphContract::default()
            });
        }
        graphs.push(GraphContract {
            name: "decode_b1".to_string(),
            kind: ProgramKind::Decode as i32,
            batch_capacity: 1,
            token_capacity: 1,
            packed_token_capacity: 1,
            state_rows_per_request: 1,
            ..GraphContract::default()
        });
        graphs
    }

    #[test]
    fn checkpoint_targets_fallback_to_earlier_in_budget_boundary_when_final_exceeds_budget() {
        let graphs = make_bucketed_prefill_graphs();
        let sched = UsefulWorkScheduler::new(
            "test-ckpt-fallback",
            &graphs,
            2,
            4096,
            64,
            1024,
            256,
            128,
            32,
            32,
            8,
            PolicyConfig::balanced(), // default checkpoint_extra_work_fraction = 0.05
            None,
        )
        .unwrap();

        // At 1952 tokens with 1024 resident: final boundary 1920 splits 928 into 896(->1024) + 32(->32)
        // = 1056 <= 1024 * 1.05 (1075.2), so 1920 is kept directly.
        assert_eq!(
            sched.compute_checkpoint_targets(1952, 1024, &[]),
            vec![(1920, RetentionRole::Endpoint)]
        );

        // At 1953 tokens with 1024 resident: final boundary 1920 splits 929 into 896(->1024) + 33(->128)
        // = 1152 > 1075.2 (rejected). Fallback finds 1536: 512(->512) + 417(->512) = 1024 <= 1075.2!
        assert_eq!(
            sched.compute_checkpoint_targets(1953, 1024, &[]),
            vec![(1536, RetentionRole::Endpoint)]
        );
    }

    #[test]
    fn checkpoint_targets_fallback_respects_kept_message_cut_floor_and_short_prompt_guard() {
        let graphs = make_bucketed_prefill_graphs();
        let sched = UsefulWorkScheduler::new(
            "test-ckpt-fallback-floor",
            &graphs,
            2,
            4096,
            64,
            1024,
            256,
            128,
            32,
            32,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        // Short prompt (100 tokens, resident=0): unsplit=128, max=134.4; final boundary 64 costs
        // 128 + 128 = 256 > 134.4 and no earlier page boundary exists -> stays empty!
        assert_eq!(sched.compute_checkpoint_targets(100, 0, &[]), Vec::new());

        // Kept Message cut at 512 (resident=0, prompt_len=1953):
        // Unsplit work for 1953 = 1024 + 1024 = 2048, max = 2150.4.
        // With cut at 512: remaining 1441 -> final boundary 1920 costs 512 + (1024+512) + 128 = 2176 > 2150.4 (rejected).
        // Fallback above floor=512 finds 1536: 512 + 1024 + 512 = 2048 <= 2150.4!
        let cuts = vec![MessageCut {
            token_offset: 512,
            role: RetentionRole::Message,
        }];
        assert_eq!(
            sched.compute_checkpoint_targets(1953, 0, &cuts),
            vec![(512, RetentionRole::Message), (1536, RetentionRole::Endpoint)]
        );
    }
}
