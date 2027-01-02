//! `ProgramExecutor`: Double-buffered 2-frame Metal 4 replay executor, strict pipelining
//! guard (`inflight == 1` for constrained / non-pipelineable ops), ABI 6 `(16 + T)` completion
//! record validator, GPU timestamping, permanent `Poisoned` fail-stop, and unconfirmed-drain
//! resource retention (`std::mem::forget`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use superalloy_ingot::proto::{ProgramKind, ValueSource};
use superalloy_lattice::{CollectiveTransport, RegisteredRegionId};
use superalloy_quench::ffi::QuenchStatus;
use superalloy_quench::{
    ticks_to_us, Buffer, CommandAllocator, CommandBuffer, CounterHeap, Program, QuenchError,
    ResidencySet, SharedEvent,
};

use crate::error::ForgeError;
use crate::model::{CollectiveStage, NativeModel};
use crate::program_format::CollectiveOpKind;
use crate::slab_store::{
    resolve_tiered_slab_slot_bindings, OwnedSlabLease, ResolvedSlabSlotBinding,
};

/// Execution ABI 6 double-buffer frame count.
pub const COMPLETION_FRAMES: usize = 2;
/// Fixed ABI 6 metadata words per completion record lane before `tokens[0..T]`.
pub const COMPLETION_HEADER_WORDS: usize = 16;

/// Execution ABI 6 lane completion status (`int64` field index 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i64)]
pub enum CompletionStatus {
    Inactive = 0,
    Running = 1,
    StoppedEos = 2,
    StoppedLength = 3,
    Error = 4,
}

impl CompletionStatus {
    pub fn from_i64(raw: i64) -> Option<Self> {
        match raw {
            0 => Some(Self::Inactive),
            1 => Some(Self::Running),
            2 => Some(Self::StoppedEos),
            3 => Some(Self::StoppedLength),
            4 => Some(Self::Error),
            _ => None,
        }
    }
}

/// Validated Execution ABI 6 completion record for one request lane (`int64[16 + T]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionRecord {
    pub lane: usize,
    pub generation: i64,
    pub submission_sequence: i64,
    pub consumed_tokens: i64,
    pub generated_tokens: i64,
    pub token_id: i64,
    pub status: CompletionStatus,
    pub error_code: i64,
    pub emitted_count: usize,
    pub offered_drafts: i64,
    pub accepted_drafts: i64,
    pub copy_offered_mask: i64,
    pub draft_cache_consumed: i64,
    pub verification_width: i64,
    pub tokens: Vec<u32>,
}

impl CompletionRecord {
    /// Encode this record into an ABI 6 `int64[16 + T]` slice (used by tests & diagnostics).
    pub fn encode_into(&self, token_capacity: usize, out: &mut [i64]) {
        assert!(out.len() >= COMPLETION_HEADER_WORDS + token_capacity);
        out[0] = self.generation;
        out[1] = self.submission_sequence;
        out[2] = self.consumed_tokens;
        out[3] = self.generated_tokens;
        out[4] = self.token_id;
        out[5] = self.status as i64;
        out[6] = self.error_code;
        out[7] = 0; // reserved_7
        out[8] = self.emitted_count as i64;
        out[9] = self.offered_drafts;
        out[10] = self.accepted_drafts;
        out[11] = self.copy_offered_mask;
        out[12] = -1; // contract_reserved
        out[13] = self.draft_cache_consumed;
        out[14] = 0; // reserved_14
        out[15] = self.verification_width;
        for i in 0..token_capacity {
            out[COMPLETION_HEADER_WORDS + i] = self.tokens.get(i).copied().map(i64::from).unwrap_or(-1);
        }
    }
}

/// Parse and strictly validate all `C` lanes from an ABI 6 completion record frame (`int64[C, 16 + T]`).
pub fn validate_completion_frame(
    raw_words: &[i64],
    lane_capacity: usize,
    token_capacity: usize,
    expected_sequence: u64,
    vocabulary: u64,
) -> Result<Vec<CompletionRecord>, ForgeError> {
    let stride = COMPLETION_HEADER_WORDS + token_capacity;
    let required = lane_capacity * stride;
    if raw_words.len() < required {
        return Err(ForgeError::Poisoned(format!(
            "ABI 6 completion buffer too short: {} words < required {required}",
            raw_words.len()
        )));
    }

    let mut out = Vec::with_capacity(lane_capacity);
    for lane in 0..lane_capacity {
        let row = &raw_words[lane * stride..(lane + 1) * stride];
        let generation = row[0];
        let submission_sequence = row[1];
        let consumed_tokens = row[2];
        let generated_tokens = row[3];
        let token_id = row[4];
        let status_raw = row[5];
        let error_code = row[6];
        let reserved_7 = row[7];
        let emitted_raw = row[8];
        let offered_drafts = row[9];
        let accepted_drafts = row[10];
        let copy_offered_mask = row[11];
        let contract_reserved = row[12];
        let draft_cache_consumed = row[13];
        let reserved_14 = row[14];
        let verification_width = row[15];

        let status = CompletionStatus::from_i64(status_raw).ok_or_else(|| {
            ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} invalid status {status_raw} at seq {expected_sequence}"
            ))
        })?;

        if status == CompletionStatus::Inactive {
            out.push(CompletionRecord {
                lane,
                generation,
                submission_sequence,
                consumed_tokens,
                generated_tokens,
                token_id,
                status,
                error_code,
                emitted_count: 0,
                offered_drafts: 0,
                accepted_drafts: 0,
                copy_offered_mask: 0,
                draft_cache_consumed: -1,
                verification_width: 0,
                tokens: Vec::new(),
            });
            continue;
        }

        if submission_sequence != expected_sequence as i64 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} submission_sequence mismatch: got {submission_sequence}, expected {expected_sequence}"
            )));
        }
        if reserved_7 != 0 || reserved_14 != 0 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} non-zero reserved words ({reserved_7}, {reserved_14})"
            )));
        }
        if contract_reserved != -1 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} contract_reserved={contract_reserved} (expected -1)"
            )));
        }
        if status == CompletionStatus::Error || error_code != 0 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} reported GPU error status={status:?} error_code={error_code}"
            )));
        }
        if consumed_tokens < 0 || generated_tokens < 0 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} negative token counters (consumed={consumed_tokens}, generated={generated_tokens})"
            )));
        }
        if draft_cache_consumed < -1 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} invalid draft_cache_consumed={draft_cache_consumed} (< -1)"
            )));
        }
        if verification_width < 0 || verification_width as usize > token_capacity {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} invalid verification_width={verification_width} (T={token_capacity})"
            )));
        }
        if emitted_raw < 0 || emitted_raw as usize > token_capacity {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} emitted_count={emitted_raw} out of bounds 0..={token_capacity}"
            )));
        }
        let emitted_count = emitted_raw as usize;
        if verification_width > 0 && emitted_count > verification_width as usize {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} emitted_count={emitted_count} > verification_width={verification_width}"
            )));
        }
        if accepted_drafts < 0 || offered_drafts < 0 || accepted_drafts > offered_drafts {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} invalid draft counts (accepted={accepted_drafts}, offered={offered_drafts})"
            )));
        }

        let mut tokens = Vec::with_capacity(emitted_count);
        for t in 0..emitted_count {
            let tok = row[COMPLETION_HEADER_WORDS + t];
            if tok < 0 || (tok as u64) >= vocabulary {
                return Err(ForgeError::Poisoned(format!(
                    "ABI 6 lane {lane} emitted token[{t}]={tok} out of vocabulary [0, {vocabulary})"
                )));
            }
            tokens.push(tok as u32);
        }

        out.push(CompletionRecord {
            lane,
            generation,
            submission_sequence,
            consumed_tokens,
            generated_tokens,
            token_id,
            status,
            error_code,
            emitted_count,
            offered_drafts,
            accepted_drafts,
            copy_offered_mask,
            draft_cache_consumed,
            verification_width,
            tokens,
        });
    }
    Ok(out)
}

/// Shared permanent poison flag readable by the HTTP health check, metrics, and worker loop.
#[derive(Debug, Default)]
pub struct PoisonState {
    poisoned: AtomicBool,
    reason: Mutex<Option<String>>,
}

impl PoisonState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub fn reason(&self) -> Option<String> {
        self.reason.lock().ok().and_then(|g| g.clone())
    }

    /// Permanently transition the executor into `Poisoned`. Idempotent; preserves first cause.
    pub fn poison(&self, detail: impl Into<String>) {
        let msg = detail.into();
        if !self.poisoned.swap(true, Ordering::AcqRel) {
            if let Ok(mut guard) = self.reason.lock() {
                *guard = Some(msg);
            }
        }
    }
}

/// Pipelining constraint flags checked before every submission (`PLAN.md §4.A`).
#[derive(Debug, Clone, Copy, Default)]
pub struct PipeliningContext {
    pub program_kind: Option<ProgramKind>,
    pub has_active_grammar: bool,
    pub has_host_stops: bool,
    pub has_host_pending_tokens: bool,
    pub cost_unknown_or_stale: bool,
    pub is_phase_transition: bool,
}

impl PipeliningContext {
    /// Strict two-frame pipelining rule:
    /// `inflight = 2` is allowed ONLY for unconstrained `Decode` and `Speculative` steps.
    /// Heavy `Prefill` chunks (up to 2048 tokens) stay at `inflight == 1` so two multi-second
    /// chunks never overlap inside macOS's desktop Metal GPU watchdog timer.
    pub fn max_inflight(&self) -> usize {
        let kind_allows_two = matches!(
            self.program_kind,
            Some(ProgramKind::Decode | ProgramKind::Speculative)
        );
        if kind_allows_two
            && !self.has_active_grammar
            && !self.has_host_stops
            && !self.has_host_pending_tokens
            && !self.cost_unknown_or_stale
            && !self.is_phase_transition
        {
            2
        } else {
            1
        }
    }

    /// Whether outstanding in-flight work MUST drain to 0 before submitting this step.
    pub fn requires_empty_window(&self) -> bool {
        self.max_inflight() == 1
    }
}

/// GPU & host timing captured for one completed execution frame.
#[derive(Debug, Clone, Copy)]
pub struct FrameTiming {
    pub fence: u64,
    pub frame_index: usize,
    pub gpu_duration_ns: u64,
    pub wall_duration_ns: u64,
    pub was_isolated: bool,
}

/// Completed frame returned by [`ProgramExecutor::wait_next_completion`].
#[derive(Debug, Clone)]
pub struct CompletedFrame {
    pub fence: u64,
    pub program_index: usize,
    pub records: Vec<CompletionRecord>,
    pub timing: FrameTiming,
}

#[derive(Debug)]
struct InflightFrame {
    frame_index: usize,
    fence: u64,
    program_index: usize,
    submitted_at: Instant,
    was_isolated: bool,
    was_constrained: bool,
    was_exclusive: bool,
    extra_gpu_ns: u64,
    extra_wall_ns: u64,
    /// RAII tiered slab slot leases held until this frame's GPU fence completes.
    #[allow(dead_code)]
    slab_leases: Vec<OwnedSlabLease>,
}

/// Staged host-to-GPU copy queued into a frame's command buffer so 2-frame pipelining
/// never races on shared UMA input buffers (`frame_index`, `submission_sequence`, slots, masks).
#[derive(Debug, Clone, Copy)]
struct StagedCopy {
    src_offset: u64,
    dst_alloc_id: u32,
    dst_offset: u64,
    size: u64,
}

/// Hybrid spin budget (us) for Decode/Speculative GPU->CPU collective shared-event waits.
/// Decode/speculative layer segments on Apple Silicon run ~200-450 us; spinning up to 500 us
/// on the dedicated P-core worker avoids 104x Mach kernel wakeup jitter per step while falling
/// back to kernel wait on stalls.
const COLLECTIVE_DECODE_EVENT_SPIN_US: u32 = 500;

/// Shorter hybrid spin budget (us) for Prefill/TerminalPrefill GPU->CPU collective waits so
/// multi-millisecond prefill segments yield the P-core cleanly to kernel wait.
const COLLECTIVE_PREFILL_EVENT_SPIN_US: u32 = 100;

const FRAME_STAGING_BYTES: usize = 1024 * 1024;
/// Hard ceiling on dynamic frame staging growth (128 MiB) for large multimodal / pipelined inputs (C5).
pub const MAX_FRAME_STAGING_BYTES: usize = 128 * 1024 * 1024;

/// Handle for an in-flight synchronous auxiliary GPU submission (e.g. `ProgramKind::SpeculativeDraft`
/// or `ProgramKind::Vision`) allowing CPU work (such as anchor-token SSD embedding prefetch)
/// to overlap with auxiliary GPU execution before calling [`ProgramExecutor::wait_auxiliary_program`].
#[derive(Debug, Clone, Copy)]
pub struct AuxiliarySubmission {
    frame_index: usize,
    aux_fence: u64,
    started_at: Instant,
    ran_gpu_ops: bool,
}

/// RAII guard guaranteeing every pending CPU->GPU `MTLSharedEvent` stage value is signaled
/// even if an error or panic interrupts host-side embedding gathering, preventing Metal
/// command-queue deadlock.
pub struct EventStageGuard<'a> {
    event: &'a SharedEvent,
    next_stage: u64,
    final_stage: u64,
}

impl<'a> EventStageGuard<'a> {
    fn new(event: &'a SharedEvent, first_stage: u64, final_stage: u64) -> Self {
        Self {
            event,
            next_stage: first_stage,
            final_stage,
        }
    }

    /// Issue an ARM64 Release memory barrier so prior CPU UMA writes are globally visible before
    /// signaling the next stage on `MTLSharedEvent` to unblock the queued GPU segment.
    pub fn signal_next(&mut self) -> Result<(), ForgeError> {
        if self.next_stage <= self.final_stage {
            std::sync::atomic::fence(Ordering::Release);
            let val = self.next_stage;
            self.next_stage += 1;
            self.event.signal(val)?;
        }
        Ok(())
    }

    #[inline]
    pub fn remaining_stages(&self) -> u64 {
        if self.next_stage <= self.final_stage {
            self.final_stage - self.next_stage + 1
        } else {
            0
        }
    }
}

impl Drop for EventStageGuard<'_> {
    fn drop(&mut self) {
        if self.next_stage <= self.final_stage {
            std::sync::atomic::fence(Ordering::Release);
            // Signaling `final_stage` unblocks every queued `[queue waitForEvent:ev value:v]`
            // for `v <= final_stage`, guaranteeing the Metal queue can never hang on error/panic.
            let _ = self.event.signal(self.final_stage);
            self.next_stage = self.final_stage + 1;
        }
    }
}

/// RAII guard deregistering an externally pinned Metal `MTLStorageModeShared` buffer from the
/// RDMA transport's protection domains on drop.
///
/// Stored BEFORE `model: Option<NativeModel>` on [`ProgramExecutor`] so Rust's strict
/// top-to-bottom drop order guarantees every RDMA MR is deregistered before any Metal buffer is
/// freed.
struct ExternalRegionGuard {
    transport: Arc<dyn CollectiveTransport>,
    region: RegisteredRegionId,
}

impl Drop for ExternalRegionGuard {
    fn drop(&mut self) {
        self.transport.deregister_external_region(self.region);
    }
}

/// Double-buffered Metal 4 program replay executor owning `NativeModel` and all Metal 4 sync objects.
pub struct ProgramExecutor {
    /// SAFETY (drop order): MUST remain declared BEFORE `model` so every externally pinned RDMA
    /// memory region (`MTLStorageModeShared`) is deregistered before `NativeModel` drops its
    /// underlying `MTLBuffer`s.
    registered_collective_regions: HashMap<u32, ExternalRegionGuard>,
    model: Option<NativeModel>,
    allocators: [CommandAllocator; COMPLETION_FRAMES],
    cmd_bufs: [Vec<CommandBuffer>; COMPLETION_FRAMES],
    cmd_buf_ptrs: [Vec<*mut superalloy_quench::ffi::QuenchCmdBuf>; COMPLETION_FRAMES],
    /// Per-frame host-to-GPU staging buffers (grown dynamically up to `MAX_FRAME_STAGING_BYTES`).
    staging_bufs: [Buffer; COMPLETION_FRAMES],
    /// Dedicated residency set for executor-owned staging & timestamp buffers.
    exec_residency: ResidencySet,
    /// Pending staged copies for the next frame submission.
    pending_copies: Vec<StagedCopy>,
    /// Pending RAII tiered slab slot leases acquired for the next submission.
    pending_slab_leases: Vec<OwnedSlabLease>,
    /// Pending zero-copy `(staging_gpu_addr, staging_slot_bytes, resident_gpu_addr)` remaps for
    /// pinned resident tiered slabs bound to the next submission.
    pending_slab_rebinds: Vec<(u64, u64, u64)>,
    /// Active RAII tiered slab slot leases pinned for an in-flight auxiliary submission.
    aux_slab_leases: Vec<OwnedSlabLease>,
    staging_cursor: usize,
    /// Pre-allocated reusable command list scratch buffer for staged-copy + prepared-program
    /// submission (eliminates per-step `Program` / per-op `Vec` allocations).
    staged_program: Program,
    shared_event: SharedEvent,
    /// Dedicated CPU->GPU `MTLSharedEvent` for recipe-free layer-pipelined multi-table embedding
    /// gather (orthogonal to GPU-signaled frame completion `shared_event`).
    pipelined_embed_event: SharedEvent,
    pipelined_embed_seq: u64,
    /// Dedicated GPU->CPU `MTLSharedEvent` signaled at the end of Segment 0 (Phase 1 Draft)
    /// in a fused single-submission Draft<->Verify program so CPU can read drafted token IDs
    /// from UMA and gather multi-table embeddings while GPU executes Layer 0 immediately.
    draft_done_event: SharedEvent,
    draft_done_seq: u64,
    /// Bidirectional `MTLSharedEvent` mailbox pair for multi-rank `SymbolicOp::Collective`
    /// segments: GPU signals `collective_gpu_done_event` when `src` is ready in shared UMA,
    /// CPU/TB5 RDMA executes the collective and signals `collective_cpu_done_event` to unblock
    /// the next Metal segment.
    collective_gpu_done_event: SharedEvent,
    collective_cpu_done_event: SharedEvent,
    collective_gpu_seq: u64,
    collective_cpu_seq: u64,
    collective_transport: Option<Arc<dyn CollectiveTransport>>,
    /// Reusable bounce buffer used only when a `SymbolicOp::Collective` operates in-place on
    /// overlapping `(src, dst)` UMA ranges (zero steady-state heap allocation).
    collective_bounce: Vec<u8>,
    counter_heap: CounterHeap,
    timestamp_buf: Buffer,
    next_fence: u64,
    completed_fence: u64,
    next_frame: usize,
    inflight: VecDeque<InflightFrame>,
    poison: Arc<PoisonState>,
    /// Shared atomic error callback pointer (boxed & kept alive across commits).
    async_err_ctx: Box<AsyncErrorContext>,
    /// High-water mark of in-flight depth observed during any constrained submission
    /// (must NEVER exceed `1`; exported as `superalloy_constrained_max_inflight`).
    constrained_max_inflight: Arc<AtomicU64>,
    /// High-water mark of in-flight depth observed across all submissions (`1` or `2`).
    max_inflight_observed: Arc<AtomicU64>,
    /// Count of frames submitted while another frame was already in flight (`inflight == 2`).
    pipelined_frames_total: Arc<AtomicU64>,
    last_program_kind: Option<ProgramKind>,
    /// Accumulated auxiliary GPU/wall time (e.g. Phase 1 split-speculative draft + Phase 1.5 host gather)
    /// to attach to the next submitted frame so cost accounting reflects the true full step time.
    pending_aux_gpu_ns: u64,
    pending_aux_wall_ns: u64,
    /// True while an auxiliary GPU submission from `submit_auxiliary_program` is awaiting completion.
    aux_inflight: bool,
}

struct AsyncErrorContext {
    poison: Arc<PoisonState>,
}

extern "C" fn metal_commit_error_cb(status: QuenchStatus, msg: *const c_char, ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let detail = if msg.is_null() {
        format!("Metal 4 async commit error: {status:?}")
    } else {
        // SAFETY: `quench` guarantees a valid NUL-terminated string during callback invocation.
        let s = unsafe { CStr::from_ptr(msg) }.to_string_lossy();
        format!("Metal 4 async commit error ({status:?}): {s}")
    };
    // SAFETY: `async_err_ctx` outlives all committed command buffers (or is leaked on failed drain).
    let ctx_ref = unsafe { &*(ctx as *const AsyncErrorContext) };
    ctx_ref.poison.poison(detail);
    // NOTE: deliberately NEVER signals `shared_event` so `shutdown_drain`'s
    // `signaled_value() >= target` confirmed-drain invariant stays strictly GPU-signaled.
    // Blocked fence waits observe the poison via sliced `wait_fence_or_poison` polling.
}

#[inline]
fn poison_error(poison: &PoisonState) -> ForgeError {
    ForgeError::Poisoned(
        poison
            .reason()
            .unwrap_or_else(|| "executor poisoned".to_string()),
    )
}

/// Outcome of a sliced GPU fence wait that distinguishes a host deadline expiry (with no Metal
/// error) from GPU completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FenceWaitOutcome {
    Signaled,
    TimedOut,
}

/// Wait for `event` to reach `fence`, polling in `<= 100 ms` slices so a Metal 4 async commit
/// error poisoning `poison` surfaces promptly without ever mutating `event`'s GPU-signaled value.
///
/// Unlike [`wait_fence_or_poison`], a host-side `QuenchError::Timeout` when `poison` is NOT set
/// returns `Ok(FenceWaitOutcome::TimedOut)` WITHOUT permanently poisoning `poison`. Any real
/// Metal error (async commit callback or non-timeout `QuenchError`) still poisons immediately.
fn wait_fence_recoverable(
    event: &SharedEvent,
    poison: &PoisonState,
    fence: u64,
    timeout_ms: u64,
) -> Result<FenceWaitOutcome, ForgeError> {
    if poison.is_poisoned() {
        return Err(poison_error(poison));
    }
    let started = Instant::now();
    let mut remaining_ms = timeout_ms;
    loop {
        let slice_ms = remaining_ms.min(100);
        match event.wait(fence, slice_ms) {
            Ok(()) => {
                if poison.is_poisoned() {
                    return Err(poison_error(poison));
                }
                return Ok(FenceWaitOutcome::Signaled);
            }
            Err(QuenchError::Timeout(_)) => {
                if poison.is_poisoned() {
                    return Err(poison_error(poison));
                }
                let elapsed_ms = started.elapsed().as_millis() as u64;
                if elapsed_ms >= timeout_ms {
                    return Ok(FenceWaitOutcome::TimedOut);
                }
                remaining_ms = timeout_ms.saturating_sub(elapsed_ms);
            }
            Err(e) => {
                let msg = format!("GPU fence {fence} wait failed: {e}");
                poison.poison(&msg);
                return Err(ForgeError::Poisoned(msg));
            }
        }
    }
}

/// Wait for `event` to reach `fence`, poisoning `poison` if `timeout_ms` elapses without signaling.
fn wait_fence_or_poison(
    event: &SharedEvent,
    poison: &PoisonState,
    fence: u64,
    timeout_ms: u64,
) -> Result<(), ForgeError> {
    match wait_fence_recoverable(event, poison, fence, timeout_ms)? {
        FenceWaitOutcome::Signaled => Ok(()),
        FenceWaitOutcome::TimedOut => {
            let msg = format!(
                "GPU fence {fence} wait failed: GPU timeout: timed out after {timeout_ms} ms"
            );
            poison.poison(&msg);
            Err(ForgeError::Poisoned(msg))
        }
    }
}

// SAFETY: ProgramExecutor is moved once onto the dedicated P-core model thread.
unsafe impl Send for ProgramExecutor {}

impl ProgramExecutor {
    /// Construct a double-buffered `ProgramExecutor` around a loaded [`NativeModel`].
    ///
    /// Performs all Metal sync-object allocations upfront here; zero allocations occur after return!
    pub fn new(
        model: NativeModel,
        poison: Arc<PoisonState>,
        constrained_max_inflight: Arc<AtomicU64>,
    ) -> Result<Self, ForgeError> {
        let alloc0 = model.device.create_allocator("superalloy.forge.alloc.f0")?;
        let alloc1 = model.device.create_allocator("superalloy.forge.alloc.f1")?;

        let max_ops = model
            .programs()
            .iter()
            .map(|p| p.quench_program.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let max_bindings = model
            .programs()
            .iter()
            .map(|p| p.quench_program.bindings().len())
            .max()
            .unwrap_or(1)
            .max(1);
        let split = model.config.ops_per_cb_split;
        let cbs_per_frame = model
            .programs()
            .iter()
            .map(|p| {
                let n_ops = p.quench_program.len().max(1);
                let stage_extra = p.embedding_pipeline_stages.len()
                    + p.collective_stages.len()
                    + 1
                    + usize::from(p.fused_draft_ready_op.is_some());
                if split == 0 {
                    stage_extra
                } else {
                    n_ops.div_ceil(split as usize).saturating_add(stage_extra)
                }
            })
            .max()
            .unwrap_or(1)
            .clamp(1, 256);

        let mut cbs0 = Vec::with_capacity(cbs_per_frame);
        let mut cbs1 = Vec::with_capacity(cbs_per_frame);
        for i in 0..cbs_per_frame {
            cbs0.push(
                model
                    .device
                    .create_command_buffer(&format!("superalloy.forge.cb.f0.{i}"))?,
            );
            cbs1.push(
                model
                    .device
                    .create_command_buffer(&format!("superalloy.forge.cb.f1.{i}"))?,
            );
        }
        let ptrs0: Vec<*mut superalloy_quench::ffi::QuenchCmdBuf> =
            cbs0.iter().map(CommandBuffer::raw_ptr).collect();
        let ptrs1: Vec<*mut superalloy_quench::ffi::QuenchCmdBuf> =
            cbs1.iter().map(CommandBuffer::raw_ptr).collect();

        let shared_event = model.device.create_shared_event(0)?;
        let pipelined_embed_event = model.device.create_shared_event(0)?;
        let draft_done_event = model.device.create_shared_event(0)?;
        let collective_gpu_done_event = model.device.create_shared_event(0)?;
        let collective_cpu_done_event = model.device.create_shared_event(0)?;
        // 4 timestamp slots: [0, 1] for frame 0 start/end, [2, 3] for frame 1 start/end.
        let counter_heap = model
            .device
            .create_counter_heap(4, "superalloy.forge.timestamps")?;
        let mut timestamp_buf = model.device.alloc_buffer(64)?;
        timestamp_buf.as_bytes_mut().fill(0);

        // Keep per-frame staging lean at `FRAME_STAGING_BYTES` (1 MiB): `EmbeddingRows` and
        // `EmbeddingScales` write directly into their target shared UMA `MTLBuffer` whenever
        // `inflight_count() == 0`, avoiding up to 256 MiB of duplicate staging allocation and
        // GPU blit traffic. Dynamic growth up to `MAX_FRAME_STAGING_BYTES` (128 MiB) remains
        // available for large multimodal / pipelined fallback writes.
        let mut staging0 = model.device.alloc_buffer(FRAME_STAGING_BYTES)?;
        staging0.as_bytes_mut().fill(0);
        let mut staging1 = model.device.alloc_buffer(FRAME_STAGING_BYTES)?;
        staging1.as_bytes_mut().fill(0);

        let exec_residency =
            model
                .device
                .create_residency_set(8, "superalloy.forge.exec_residency")?;
        exec_residency.add_buffers(&[&timestamp_buf, &staging0, &staging1])?;
        exec_residency.commit()?;
        exec_residency.request_residency()?;
        model.queue.add_residency_set(&exec_residency)?;

        let async_err_ctx = Box::new(AsyncErrorContext {
            poison: Arc::clone(&poison),
        });

        Ok(Self {
            registered_collective_regions: HashMap::new(),
            model: Some(model),
            allocators: [alloc0, alloc1],
            cmd_bufs: [cbs0, cbs1],
            cmd_buf_ptrs: [ptrs0, ptrs1],
            staging_bufs: [staging0, staging1],
            exec_residency,
            pending_copies: Vec::with_capacity(16),
            pending_slab_leases: Vec::new(),
            pending_slab_rebinds: Vec::new(),
            aux_slab_leases: Vec::new(),
            staging_cursor: 0,
            staged_program: Program::with_capacity(max_ops + 32, max_bindings + 64),
            shared_event,
            pipelined_embed_event,
            pipelined_embed_seq: 0,
            draft_done_event,
            draft_done_seq: 0,
            collective_gpu_done_event,
            collective_cpu_done_event,
            collective_gpu_seq: 0,
            collective_cpu_seq: 0,
            collective_transport: None,
            collective_bounce: Vec::new(),
            counter_heap,
            timestamp_buf,
            next_fence: 0,
            completed_fence: 0,
            next_frame: 0,
            inflight: VecDeque::with_capacity(COMPLETION_FRAMES),
            poison,
            async_err_ctx,
            constrained_max_inflight,
            max_inflight_observed: Arc::new(AtomicU64::new(0)),
            pipelined_frames_total: Arc::new(AtomicU64::new(0)),
            last_program_kind: None,
            pending_aux_gpu_ns: 0,
            pending_aux_wall_ns: 0,
            aux_inflight: false,
        })
    }

    /// Attach shared atomic pipelining counters (exported to Prometheus `/metrics`).
    pub fn with_pipelining_metrics(
        mut self,
        max_inflight_observed: Arc<AtomicU64>,
        pipelined_frames_total: Arc<AtomicU64>,
    ) -> Self {
        self.max_inflight_observed = max_inflight_observed;
        self.pipelined_frames_total = pipelined_frames_total;
        self
    }

    /// Attach a multi-rank [`CollectiveTransport`] (TB5 RDMA or multi-rail TCP) for programs
    /// containing [`crate::program_format::SymbolicOp::Collective`] stages or auxiliary embedding
    /// bindings, and automatically pin referenced `MTLStorageModeShared` Metal allocations for
    /// zero-copy NIC DMA when supported by the transport.
    pub fn with_collective_transport(
        mut self,
        transport: Arc<dyn CollectiveTransport>,
    ) -> Self {
        self.registered_collective_regions.clear();
        let mut alloc_ids = HashSet::new();
        for prog in self.model().programs() {
            for st in &prog.collective_stages {
                alloc_ids.insert(st.src_allocation_id);
                alloc_ids.insert(st.dst_allocation_id);
            }
            for binding in &prog.contract.inputs {
                let src = ValueSource::try_from(binding.source).unwrap_or(ValueSource::Unspecified);
                if matches!(
                    src,
                    ValueSource::EmbeddingRows | ValueSource::EmbeddingScales
                ) {
                    alloc_ids.insert(binding.allocation_id);
                }
            }
        }
        for alloc_id in alloc_ids {
            if let Some(alloc) = self.model().allocation(alloc_id) {
                let ptr = alloc.buffer.contents_ptr();
                let len = alloc.buffer.len();
                if !ptr.is_null() && len > 0 && (ptr as usize).is_multiple_of(4096) {
                    // SAFETY: `alloc.buffer` is owned by `self.model` (dropped AFTER
                    // `self.registered_collective_regions`) and never resized or relocated.
                    match unsafe { transport.register_external_region(ptr, len) } {
                        Ok(Some(region)) => {
                            self.registered_collective_regions.insert(
                                alloc_id,
                                ExternalRegionGuard {
                                    transport: Arc::clone(&transport),
                                    region,
                                },
                            );
                        }
                        Ok(None) => {}
                        Err(e) => {
                            eprintln!(
                                "superalloy-forge: warning: skipping zero-copy RDMA MR pin for \
                                 allocation {alloc_id} ({len} B): {e}; falling back to staged RDMA"
                            );
                        }
                    }
                }
            }
        }
        self.collective_transport = Some(transport);
        self
    }

    /// Broadcast `[offset .. offset + len)` of a shared UMA Metal allocation from rank 0 to every
    /// follower rank over the attached [`CollectiveTransport`].
    ///
    /// Uses zero-copy NIC-to-UMA [`CollectiveTransport::broadcast_registered_raw`] whenever
    /// `alloc_id` was pinned in `registered_collective_regions`, falling back cleanly to
    /// [`CollectiveTransport::broadcast`] otherwise.
    pub fn broadcast_allocation_slice(
        &mut self,
        alloc_id: u32,
        offset: usize,
        len: usize,
    ) -> Result<(), ForgeError> {
        self.check_not_poisoned()?;
        if len == 0 {
            return Ok(());
        }
        let transport = self.collective_transport.clone().ok_or_else(|| {
            ForgeError::Contract(
                "broadcast_allocation_slice called without an attached CollectiveTransport"
                    .to_string(),
            )
        })?;
        if self.next_fence > self.completed_fence {
            wait_fence_or_poison(&self.shared_event, &self.poison, self.next_fence, 60_000)?;
            self.completed_fence = self.next_fence;
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            ForgeError::Contract("broadcast_allocation_slice range overflow".to_string())
        })?;
        let region = self
            .registered_collective_regions
            .get(&alloc_id)
            .map(|g| g.region);
        let model = self.model.as_mut().expect("NativeModel present");
        let alloc = model.allocation_mut(alloc_id).ok_or_else(|| {
            ForgeError::Contract(format!(
                "broadcast_allocation_slice allocation {alloc_id} missing"
            ))
        })?;
        let bytes = alloc.buffer.as_bytes_mut();
        if end > bytes.len() {
            return Err(ForgeError::Contract(format!(
                "broadcast_allocation_slice [{offset}..{end}) exceeds allocation `{}` len {}",
                alloc.name,
                bytes.len()
            )));
        }
        let slice = &mut bytes[offset..end];
        let res = match region {
            Some(reg) => unsafe { transport.broadcast_registered_raw(0, reg, slice) },
            None => transport.broadcast(0, slice),
        };
        res.map_err(|e| {
            let msg = format!(
                "lattice broadcast_allocation_slice(alloc={alloc_id}, off={offset}, len={len}) failed: {e}"
            );
            self.poison.poison(&msg);
            ForgeError::Poisoned(msg)
        })
    }

    /// Number of persistent Metal `MTLStorageModeShared` allocations currently pinned with the
    /// RDMA transport for zero-copy NIC-to-UMA collective DMA.
    #[inline]
    pub fn registered_collective_region_count(&self) -> usize {
        self.registered_collective_regions.len()
    }

    /// Attached multi-rank [`CollectiveTransport`], if running in distributed mode.
    #[inline]
    pub fn collective_transport(&self) -> Option<&Arc<dyn CollectiveTransport>> {
        self.collective_transport.as_ref()
    }

    pub fn model(&self) -> &NativeModel {
        self.model.as_ref().expect("NativeModel present while active")
    }

    pub fn model_mut(&mut self) -> &mut NativeModel {
        self.model.as_mut().expect("NativeModel present while active")
    }

    #[inline]
    pub fn frame_staging_capacity(&self) -> usize {
        self.staging_bufs[0].len()
    }

    #[inline]
    pub fn staging_cursor(&self) -> usize {
        self.staging_cursor
    }

    pub fn poison_state(&self) -> &Arc<PoisonState> {
        &self.poison
    }

    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poison.is_poisoned()
    }

    /// Explicitly inject a fault (used by Gate G7 fail-stop tests).
    pub fn inject_fault(&self, reason: impl Into<String>) {
        self.poison.poison(reason);
    }

    #[inline]
    pub fn inflight_count(&self) -> usize {
        self.inflight.len()
    }

    /// True when the GPU pipeline has zero in-flight main or auxiliary frames and every prior
    /// fence has completed (safe for zero-copy direct-UMA embedding writes and layer-pipelined
    /// `MTLSharedEvent` multi-table gathers).
    #[inline]
    pub fn is_strictly_idle(&self) -> bool {
        self.inflight.is_empty() && !self.aux_inflight && self.completed_fence == self.next_fence
    }

    /// Exclusively apply a dynamic weight-patching adapter cohort (or unload all adapters when
    /// `cohort` is empty) on the executor's owned [`NativeModel`].
    ///
    /// Enforces BOTH static `&mut self` exclusivity AND dynamic GPU quiescence
    /// (`self.is_strictly_idle()`), rejecting any call if inference or auxiliary frames are
    /// still in flight or if the executor is poisoned. Propagates any adapter GPU fence fault
    /// into the executor's permanent [`PoisonState`].
    pub fn apply_adapter_cohort(
        &mut self,
        controller: &mut crate::adapter::AdapterController,
        base_container: &superalloy_ingot::IngotContainer,
        cohort: &[crate::adapter::LoadedAdapterInput<'_>],
    ) -> Result<crate::adapter::AdapterSwitchReport, ForgeError> {
        if self.poison.is_poisoned() {
            return Err(poison_error(&self.poison));
        }
        if !self.is_strictly_idle() {
            return Err(ForgeError::InvalidRequest(format!(
                "cannot patch or restore adapter weights while GPU frames are in flight (inflight={}, aux_inflight={}, completed_fence={}, next_fence={})",
                self.inflight.len(),
                self.aux_inflight,
                self.completed_fence,
                self.next_fence
            )));
        }
        let res = self
            .model_mut()
            .apply_adapter_cohort(controller, base_container, cohort);
        if controller.is_poisoned() {
            self.poison.poison(
                controller
                    .poison_reason()
                    .unwrap_or("adapter patch GPU fault poisoned executor"),
            );
        }
        res
    }

    /// Exclusively restore all adapter-mutated base weight spans once the executor is strictly idle.
    pub fn restore_all_adapters(
        &mut self,
        controller: &mut crate::adapter::AdapterController,
        base_container: &superalloy_ingot::IngotContainer,
    ) -> Result<crate::adapter::AdapterSwitchReport, ForgeError> {
        self.apply_adapter_cohort(controller, base_container, &[])
    }

    #[inline]
    pub fn pipelined_embed_signaled_value(&self) -> u64 {
        self.pipelined_embed_event.signaled_value()
    }

    #[inline]
    pub fn draft_done_signaled_value(&self) -> u64 {
        self.draft_done_event.signaled_value()
    }

    #[inline]
    pub fn completed_fence(&self) -> u64 {
        self.completed_fence
    }

    #[inline]
    pub fn last_submitted_fence(&self) -> u64 {
        self.next_fence
    }

    pub fn constrained_max_inflight_observed(&self) -> u64 {
        self.constrained_max_inflight.load(Ordering::Acquire)
    }

    pub fn max_inflight_observed(&self) -> u64 {
        self.max_inflight_observed.load(Ordering::Acquire)
    }

    pub fn pipelined_frames_total(&self) -> u64 {
        self.pipelined_frames_total.load(Ordering::Acquire)
    }

    fn check_not_poisoned(&self) -> Result<(), ForgeError> {
        if self.poison.is_poisoned() {
            return Err(ForgeError::Poisoned(
                self.poison
                    .reason()
                    .unwrap_or_else(|| "executor poisoned".to_string()),
            ));
        }
        Ok(())
    }

    #[inline]
    fn clear_pending_submission_state(&mut self) {
        self.pending_copies.clear();
        self.staging_cursor = 0;
        self.pending_slab_leases.clear();
        self.pending_slab_rebinds.clear();
    }

    /// Resolve and acquire RAII [`OwnedSlabLease`]s for every `ValueSource::TieredSlabSlot`
    /// input binding declared on `programs[program_index]`.
    ///
    /// - Returns `Ok(0)` immediately for programs with zero `TieredSlabSlot` bindings.
    /// - Fails closed with `ForgeError::Contract` if `TieredSlabStore` is not open, an
    ///   `allocation_id` is not in `slab_staging_allocation_ids`, `byte_offset != 0`,
    ///   `value_offset` is negative or out of bounds, a slab exceeds staging slot capacity,
    ///   two bindings specify conflicting slabs for the same staging slot, or an auxiliary
    ///   submission is still in flight.
    /// - If any in-flight frame still holds an `OwnedSlabLease` on a staging slot requested by
    ///   this program, waits for that frame's GPU fence via `wait_fence_or_poison` and releases
    ///   confirmed-complete leases (without popping `InflightFrame` or discarding ABI 6 records)
    ///   before prefetching/acquiring the next slab into that slot.
    /// - Overlaps `prefetch_slab` across all non-resident bindings before acquiring leases.
    /// - Records zero-copy GPU address remaps for pinned resident slabs whenever the staging
    ///   allocation is referenced purely via `ArgKind::GpuAddress`; otherwise materializes into
    ///   the staging slot via [`crate::TieredSlabStore::acquire_slab_in_staging_slot`].
    /// - Holds acquired leases until the subsequent GPU submission completes (or immediately
    ///   drops them on any error).
    pub fn bind_tiered_slab_slots(&mut self, program_index: usize) -> Result<usize, ForgeError> {
        self.pending_slab_leases.clear();
        self.pending_slab_rebinds.clear();
        let (resolved, needs_copy_flags) = {
            let model = self.model();
            let prog = model.programs().get(program_index).ok_or_else(|| {
                ForgeError::Contract(format!("invalid program_index {program_index}"))
            })?;
            let serving = model.serving_contract();
            let staging_slot_bytes = model
                .tiered_slab_store()
                .map(|s| s.staging_slot_bytes())
                .unwrap_or(0);
            let resolved = resolve_tiered_slab_slot_bindings(
                &prog.contract.inputs,
                &serving.slab_staging_allocation_ids,
                &serving.tiered_slabs,
                staging_slot_bytes,
            )?;
            let needs_copy: Vec<bool> = resolved
                .iter()
                .map(|r| model.slab_staging_requires_copy(r.allocation_id))
                .collect();
            (resolved, needs_copy)
        };

        if resolved.is_empty() {
            return Ok(0);
        }

        if self.aux_inflight {
            return Err(ForgeError::Contract(
                "cannot bind tiered slab slots while an auxiliary submission is still in flight"
                    .to_string(),
            ));
        }

        // Wait for any in-flight frame whose leased staging slot conflicts with this binding,
        // then release confirmed-complete slab leases while preserving `InflightFrame` records
        // for `wait_next_completion()`. Non-conflicting ping-pong slots still overlap freely.
        if let Some(wait_fence) = conflicting_slab_lease_fence(&self.inflight, &resolved) {
            if wait_fence > self.completed_fence {
                wait_fence_or_poison(&self.shared_event, &self.poison, wait_fence, 60_000)?;
                self.completed_fence = self.completed_fence.max(wait_fence);
            }
            for frame in &mut self.inflight {
                if frame.fence <= self.completed_fence {
                    frame.slab_leases.clear();
                }
            }
        }

        let (leases, rebinds) = {
            let model = self.model();
            let store = model.tiered_slab_store().ok_or_else(|| {
                ForgeError::Contract(
                    "program binds ValueSource::TieredSlabSlot but TieredSlabStore is not open on NativeModel"
                        .to_string(),
                )
            })?;

            // Kick off overlapped F_NOCACHE prefetch for all non-resident bound slabs first.
            for r in &resolved {
                if !store.is_resident(r.slab_idx) {
                    store.prefetch_slab(r.slab_idx, r.slot)?;
                }
            }

            let mut leases = Vec::with_capacity(resolved.len());
            let mut rebinds = Vec::new();
            for (r, requires_copy) in resolved.iter().zip(needs_copy_flags.into_iter()) {
                let lease = if requires_copy {
                    store.acquire_slab_in_staging_slot(r.slab_idx, r.slot)?
                } else {
                    store.acquire_slab_lease(r.slab_idx, r.slot)?
                };
                if let Some(remap) = lease.needs_address_remap() {
                    rebinds.push(remap);
                }
                leases.push(lease);
            }
            (leases, rebinds)
        };

        let count = leases.len();
        self.pending_slab_leases = leases;
        self.pending_slab_rebinds = rebinds;
        Ok(count)
    }

    /// Snapshot all currently staged `(dst_alloc_id, dst_offset, bytes)` input writes from the
    /// upcoming frame's staging buffer (used by rank 0 in multi-rank deployments to replicate
    /// exact step inputs to follower ranks before calling `submit`).
    pub fn snapshot_pending_writes(&self) -> Result<Vec<(u32, u64, Vec<u8>)>, ForgeError> {
        if self.pending_copies.is_empty() {
            return Ok(Vec::new());
        }
        let staging_bytes = self.staging_bufs[self.next_frame].as_bytes();
        let mut out = Vec::with_capacity(self.pending_copies.len());
        for c in &self.pending_copies {
            let start = usize::try_from(c.src_offset).map_err(|_| {
                ForgeError::Capacity(format!("staged copy src_offset {} overflow", c.src_offset))
            })?;
            let len = usize::try_from(c.size).map_err(|_| {
                ForgeError::Capacity(format!("staged copy size {} overflow", c.size))
            })?;
            let end = start.checked_add(len).ok_or_else(|| {
                ForgeError::Capacity("staged copy src offset overflow".to_string())
            })?;
            if end > staging_bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "staged copy src [{start}..{end}) exceeds staging buffer len {}",
                    staging_bytes.len()
                )));
            }
            out.push((c.dst_alloc_id, c.dst_offset, staging_bytes[start..end].to_vec()));
        }
        Ok(out)
    }

    /// Stage a host-to-GPU input write into the upcoming frame's disjoint staging buffer.
    ///
    /// Copies are executed in-order at the start of the frame's `MTL4ComputeCommandEncoder`
    /// after any previous frame's GPU fence completes, making 2-frame pipelining 100% race-free!
    /// Dynamically grows the idle frame's staging buffer up to `MAX_FRAME_STAGING_BYTES` (C5).
    pub fn stage_input_write(
        &mut self,
        allocation_id: u32,
        byte_offset: u64,
        data: &[u8],
    ) -> Result<(), ForgeError> {
        self.stage_input_write_with(allocation_id, byte_offset, data.len(), |dst| {
            dst.copy_from_slice(data);
        })
    }

    /// Stage a host-to-GPU input write of `len` bytes by writing directly into the upcoming
    /// frame's disjoint UMA staging buffer via `fill` (zero intermediate scratch copies).
    pub fn stage_input_write_with<F>(
        &mut self,
        allocation_id: u32,
        byte_offset: u64,
        len: usize,
        fill: F,
    ) -> Result<(), ForgeError>
    where
        F: FnOnce(&mut [u8]),
    {
        if len == 0 {
            return Ok(());
        }
        let aligned_start = (self.staging_cursor + 15) & !15;
        let end = aligned_start
            .checked_add(len)
            .ok_or_else(|| ForgeError::Capacity("frame staging buffer size overflow".to_string()))?;
        if end > MAX_FRAME_STAGING_BYTES {
            return Err(ForgeError::Capacity(format!(
                "frame staging buffer overflow ({end} > {MAX_FRAME_STAGING_BYTES})"
            )));
        }
        let frame_idx = self.next_frame;
        if end > self.staging_bufs[frame_idx].len() {
            self.grow_frame_staging(frame_idx, end)?;
        }
        fill(&mut self.staging_bufs[frame_idx].as_bytes_mut()[aligned_start..end]);
        self.staging_cursor = end;
        self.pending_copies.push(StagedCopy {
            src_offset: aligned_start as u64,
            dst_alloc_id: allocation_id,
            dst_offset: byte_offset,
            size: len as u64,
        });
        Ok(())
    }

    fn grow_frame_staging(&mut self, frame_idx: usize, min_bytes: usize) -> Result<(), ForgeError> {
        let cur_len = self.staging_bufs[frame_idx].len().max(FRAME_STAGING_BYTES);
        let mut new_len = cur_len;
        while new_len < min_bytes {
            new_len = new_len.saturating_mul(2).min(MAX_FRAME_STAGING_BYTES);
            if new_len == MAX_FRAME_STAGING_BYTES {
                break;
            }
        }
        let new_len = new_len.max(min_bytes).min(MAX_FRAME_STAGING_BYTES);
        let aligned_len = superalloy_flux::align_up(new_len, superalloy_flux::PAGE_SIZE_BYTES)
            .min(MAX_FRAME_STAGING_BYTES);
        let model = self.model.as_ref().expect("NativeModel present");
        let mut new_buf = model.device.alloc_buffer(aligned_len)?;
        let copy_n = self.staging_cursor.min(self.staging_bufs[frame_idx].len());
        if copy_n > 0 {
            new_buf.as_bytes_mut()[..copy_n]
                .copy_from_slice(&self.staging_bufs[frame_idx].as_bytes()[..copy_n]);
        }
        self.staging_bufs[frame_idx] = new_buf;

        let new_residency = model
            .device
            .create_residency_set(8, "superalloy.forge.exec_residency")?;
        new_residency.add_buffers(&[
            &self.timestamp_buf,
            &self.staging_bufs[0],
            &self.staging_bufs[1],
        ])?;
        new_residency.commit()?;
        new_residency.request_residency()?;
        model.queue.add_residency_set(&new_residency)?;
        let old = std::mem::replace(&mut self.exec_residency, new_residency);
        let _ = model.queue.remove_residency_set(&old);
        Ok(())
    }

    /// Accumulate auxiliary GPU and wall-clock time (such as Phase 1 split-speculative GPU draft
    /// + Phase 1.5 host embedding gather) to attach to the next submitted frame's [`FrameTiming`].
    #[inline]
    pub fn add_pending_auxiliary_timing(&mut self, extra_gpu_ns: u64, extra_wall_ns: u64) {
        self.pending_aux_gpu_ns = self.pending_aux_gpu_ns.saturating_add(extra_gpu_ns);
        self.pending_aux_wall_ns = self.pending_aux_wall_ns.saturating_add(extra_wall_ns);
    }

    /// Flush `self.pending_copies` directly from `self.staging_bufs[frame_index]` into their
    /// shared UMA destination allocations on CPU while the GPU pipeline is strictly idle
    /// (`inflight.is_empty() && completed_fence == next_fence`).
    ///
    /// Eliminates per-step `build_staged_program_into` op-list cloning, GPU `BufferCopy` blits,
    /// and the leading `DeviceFlush` barrier on isolated decode/speculative/auxiliary steps while
    /// preserving identical bounds validation and `--poison-scratch` ordering.
    fn flush_pending_copies_direct_uma(&mut self, frame_index: usize) -> Result<(), ForgeError> {
        if self.pending_copies.is_empty() {
            return Ok(());
        }
        let staging_bytes = self.staging_bufs[frame_index].as_bytes();
        let model = self.model.as_mut().expect("NativeModel present");
        for c in &self.pending_copies {
            let src_start = usize::try_from(c.src_offset).map_err(|_| {
                ForgeError::Capacity(format!("staged copy src_offset {} overflow", c.src_offset))
            })?;
            let size = usize::try_from(c.size).map_err(|_| {
                ForgeError::Capacity(format!("staged copy size {} overflow", c.size))
            })?;
            let src_end = src_start.checked_add(size).ok_or_else(|| {
                ForgeError::Capacity("staged copy src offset overflow".to_string())
            })?;
            if src_end > staging_bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "staged copy src [{src_start}..{src_end}) exceeds staging buffer len {}",
                    staging_bytes.len()
                )));
            }
            let dst_alloc = model.allocation_mut(c.dst_alloc_id).ok_or_else(|| {
                ForgeError::Contract(format!(
                    "staged copy target allocation {} missing",
                    c.dst_alloc_id
                ))
            })?;
            let dst_start = usize::try_from(c.dst_offset).map_err(|_| {
                ForgeError::Capacity(format!("staged copy dst_offset {} overflow", c.dst_offset))
            })?;
            let dst_end = dst_start.checked_add(size).ok_or_else(|| {
                ForgeError::Capacity("staged copy dst offset overflow".to_string())
            })?;
            let dst_bytes = dst_alloc.buffer.as_bytes_mut();
            if dst_end > dst_bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "staged copy dst [{dst_start}..{dst_end}) exceeds allocation `{}` len {}",
                    dst_alloc.name,
                    dst_bytes.len()
                )));
            }
            dst_bytes[dst_start..dst_end].copy_from_slice(&staging_bytes[src_start..src_end]);
        }
        self.pending_copies.clear();
        Ok(())
    }

    /// Submit an auxiliary GPU program (such as `ProgramKind::SpeculativeDraft` or
    /// `ProgramKind::Vision`) while the main pipeline is idle (`inflight.is_empty()`), returning
    /// an [`AuxiliarySubmission`] handle to wait on via [`Self::wait_auxiliary_program`].
    ///
    /// Stages ABI 6 `frame_index` and `submission_sequence` identically to `submit()`, flushes
    /// pending host inputs directly into shared UMA buffers on the idle GPU, and submits without
    /// advancing `next_frame`, touching `inflight`, or modifying `last_program_kind`.
    pub fn submit_auxiliary_program(
        &mut self,
        program_index: usize,
    ) -> Result<AuxiliarySubmission, ForgeError> {
        if let Err(e) = self.check_not_poisoned() {
            self.clear_pending_submission_state();
            return Err(e);
        }
        if !self.inflight.is_empty() || self.aux_inflight {
            self.clear_pending_submission_state();
            return Err(ForgeError::Contract(format!(
                "execute_auxiliary_program requires empty inflight window (currently {} in flight, aux_inflight={})",
                self.inflight.len(),
                self.aux_inflight
            )));
        }
        if program_index >= self.model().programs().len() {
            self.clear_pending_submission_state();
            return Err(ForgeError::Contract(format!(
                "invalid auxiliary program_index {program_index}"
            )));
        }
        if !self.model().programs()[program_index]
            .collective_stages
            .is_empty()
        {
            self.clear_pending_submission_state();
            return Err(ForgeError::Contract(
                "auxiliary programs must not contain SymbolicOp::Collective stages".to_string(),
            ));
        }

        let frame_index = self.next_frame;
        if let Err(e) = self.allocators[frame_index].reset() {
            self.clear_pending_submission_state();
            self.poison
                .poison(format!("auxiliary allocator reset failed: {e}"));
            return Err(ForgeError::Poisoned(e.to_string()));
        }

        let aux_fence = self.next_fence + 1;
        let (frame_alloc, seq_alloc, poison_scratch) = {
            let m = self.model();
            (
                m.transport.frame_index_alloc,
                m.transport.submission_seq_alloc,
                m.config.poison_scratch,
            )
        };
        if let Some((alloc_id, off)) = frame_alloc {
            if let Err(e) =
                self.stage_input_write(alloc_id, off, &(frame_index as i32).to_le_bytes())
            {
                self.clear_pending_submission_state();
                return Err(e);
            }
        }
        if let Some((alloc_id, off)) = seq_alloc {
            if let Err(e) =
                self.stage_input_write(alloc_id, off, &(aux_fence as i64).to_le_bytes())
            {
                self.clear_pending_submission_state();
                return Err(e);
            }
        }

        if poison_scratch {
            self.model_mut().poison_scratch_arenas();
        }

        // GPU pipeline is strictly idle: flush staged inputs directly into shared UMA buffers
        // after scratch poisoning to avoid cloning `base_prog` and issuing GPU copy/barrier ops.
        if self.completed_fence == self.next_fence {
            if let Err(e) = self.flush_pending_copies_direct_uma(frame_index) {
                self.clear_pending_submission_state();
                return Err(e);
            }
        }

        self.staging_cursor = 0;

        let ts_start_idx = (frame_index as u32) * 2;
        let ts_resolve_addr = self.timestamp_buf.gpu_address() + (frame_index as u64) * 16;
        let err_ctx_ptr = (&*self.async_err_ctx as *const AsyncErrorContext) as *mut c_void;
        let started_at = Instant::now();
        let ran_gpu_ops = !self.model().programs()[program_index]
            .quench_program
            .is_empty();

        let submit_res = {
            let model = self.model.as_ref().unwrap();
            let base_prog = &model.programs()[program_index].quench_program;
            if base_prog.is_empty() {
                model.queue.signal_event(&self.shared_event, aux_fence)
            } else if self.pending_copies.is_empty() && self.pending_slab_rebinds.is_empty() {
                model.queue.submit_program_raw(
                    &self.allocators[frame_index],
                    &self.cmd_buf_ptrs[frame_index],
                    0,
                    model.pipeline_ptrs(),
                    base_prog,
                    Some((&self.counter_heap, ts_start_idx, ts_resolve_addr)),
                    Some((&self.shared_event, aux_fence)),
                    Some((metal_commit_error_cb, err_ctx_ptr)),
                )
            } else {
                if self.pending_copies.is_empty() {
                    self.staged_program.copy_from(base_prog);
                } else if let Err(e) = build_staged_program_into(
                    &mut self.staged_program,
                    &self.staging_bufs[frame_index],
                    &self.pending_copies,
                    model,
                    base_prog,
                ) {
                    self.clear_pending_submission_state();
                    return Err(e);
                }
                for &(old_base, old_len, new_base) in &self.pending_slab_rebinds {
                    self.staged_program
                        .remap_gpu_address_range(old_base, old_len, new_base);
                }
                model.queue.submit_program_raw(
                    &self.allocators[frame_index],
                    &self.cmd_buf_ptrs[frame_index],
                    0,
                    model.pipeline_ptrs(),
                    &self.staged_program,
                    Some((&self.counter_heap, ts_start_idx, ts_resolve_addr)),
                    Some((&self.shared_event, aux_fence)),
                    Some((metal_commit_error_cb, err_ctx_ptr)),
                )
            }
        };
        self.pending_copies.clear();
        self.pending_slab_rebinds.clear();

        if let Err(e) = submit_res {
            self.pending_slab_leases.clear();
            self.poison
                .poison(format!("Metal 4 auxiliary submit failed: {e}"));
            return Err(ForgeError::Poisoned(e.to_string()));
        }
        self.aux_slab_leases = std::mem::take(&mut self.pending_slab_leases);
        self.next_fence = aux_fence;
        self.aux_inflight = true;

        Ok(AuxiliarySubmission {
            frame_index,
            aux_fence,
            started_at,
            ran_gpu_ops,
        })
    }

    /// Wait for a previously submitted [`AuxiliarySubmission`] to complete on GPU, resolve its
    /// GPU timestamp duration in nanoseconds, and verify null-row immutability under
    /// `--poison-scratch`.
    pub fn wait_auxiliary_program(
        &mut self,
        submission: AuxiliarySubmission,
        timeout_ms: u64,
    ) -> Result<u64, ForgeError> {
        self.aux_inflight = false;
        wait_fence_or_poison(
            &self.shared_event,
            &self.poison,
            submission.aux_fence,
            timeout_ms,
        )?;

        // Check if Metal async commit feedback handler observed a GPU error.
        self.check_not_poisoned()?;
        self.completed_fence = self.completed_fence.max(submission.aux_fence);
        // GPU fence confirmed complete: release any pinned tiered slab slot leases.
        self.aux_slab_leases.clear();

        if self.model().config.poison_scratch {
            if let Err(e) = self.model().verify_null_state_row_zero() {
                self.poison.poison(e.to_string());
                return Err(e);
            }
        }

        let wall_ns = submission.started_at.elapsed().as_nanos() as u64;
        let ts_start_idx = (submission.frame_index as u32) * 2;
        let gpu_duration_ns = if submission.ran_gpu_ops {
            let freq_hz = self.model().device_info.timestamp_frequency_hz;
            match self.counter_heap.resolve_cpu(ts_start_idx, 2) {
                Ok(ts) if ts.len() == 2 && ts[1] > ts[0] => {
                    let us = ticks_to_us(ts[1] - ts[0], freq_hz);
                    let ns = (us * 1_000.0) as u64;
                    if ns > 0 {
                        ns
                    } else {
                        wall_ns.max(1)
                    }
                }
                _ => wall_ns.max(1),
            }
        } else {
            wall_ns.max(1)
        };
        Ok(gpu_duration_ns)
    }

    /// Execute an auxiliary GPU program (such as `ProgramKind::SpeculativeDraft` or
    /// `ProgramKind::Vision`) synchronously while the main pipeline is idle (`inflight.is_empty()`).
    ///
    /// Reuses the current idle frame's allocator, command buffers, staging buffer, shared event,
    /// and timestamp counter heap WITHOUT advancing `next_frame`, touching `inflight`, modifying
    /// `last_program_kind`, or reading ABI 6 completion records. Returns the measured GPU duration
    /// in nanoseconds; poisons the executor on timeout or Metal error identically to `submit`.
    pub fn execute_auxiliary_program(
        &mut self,
        program_index: usize,
        timeout_ms: u64,
    ) -> Result<u64, ForgeError> {
        let sub = self.submit_auxiliary_program(program_index)?;
        self.wait_auxiliary_program(sub, timeout_ms)
    }

    /// Submit one prepared `Program` split into non-blocking `MTLSharedEvent`-gated sub-command
    /// buffers right before each embedding table's `first_use_op`, then invoke `gather_stages` on
    /// CPU while GPU immediately begins executing earlier segments (e.g. Layer 0)!
    ///
    /// Guarantees:
    /// - Strictly requires an idle GPU window (`self.is_strictly_idle()`);
    /// - Preserves per-segment `ops_per_cb_split` watchdog splitting and exact completion fencing;
    /// - Installs an RAII [`EventStageGuard`] before queuing any `wait_event` so every pending
    ///   stage is signaled even on error or panic (zero possibility of Metal queue deadlock!).
    pub fn submit_with_pipelined_embeddings<F>(
        &mut self,
        program_index: usize,
        ctx: PipeliningContext,
        stage_split_ops: &[usize],
        gather_stages: F,
    ) -> Result<u64, ForgeError>
    where
        F: FnOnce(&mut NativeModel, &mut EventStageGuard<'_>) -> Result<(), ForgeError>,
    {
        self.submit_pipelined_segments(
            program_index,
            ctx,
            None,
            stage_split_ops,
            |model, _draft_ev, _draft_seq, stage_guard| gather_stages(model, stage_guard),
        )
    }

    /// Submit a fused single-submission Draft<->Verify `Program` using a bidirectional
    /// `MTLSharedEvent` mailbox:
    /// - Segment 0 (`[0..draft_ready_op)`): runs Phase 1 Draft + Verify-Prepare and signals
    ///   `draft_done_event = draft_seq` on GPU (`wait_stage = None`).
    /// - Optional Segment 1 (`[draft_ready_op..stage_split_ops[0])`): runs Layer 0 IMMEDIATELY
    ///   on GPU with ZERO wait and ZERO CPU roundtrip!
    /// - Segments `2..N+1` (`[stage_split_ops[k]..next)`): wait on CPU-signaled
    ///   `pipelined_embed_event = base_stage + k + 1`; the final segment signals
    ///   `shared_event = fence`.
    ///
    /// All segments are committed non-blockingly under an RAII [`EventStageGuard`] BEFORE invoking
    /// `on_draft_submitted(model, &draft_done_event, draft_seq, &mut stage_guard)` on CPU.
    pub fn submit_with_fused_draft_and_pipelined_embeddings<F>(
        &mut self,
        program_index: usize,
        ctx: PipeliningContext,
        draft_ready_op: usize,
        stage_split_ops: &[usize],
        on_draft_submitted: F,
    ) -> Result<u64, ForgeError>
    where
        F: FnOnce(
            &mut NativeModel,
            &SharedEvent,
            u64,
            &mut EventStageGuard<'_>,
        ) -> Result<(), ForgeError>,
    {
        self.submit_pipelined_segments(
            program_index,
            ctx,
            Some(draft_ready_op),
            stage_split_ops,
            on_draft_submitted,
        )
    }

    fn submit_pipelined_segments<F>(
        &mut self,
        program_index: usize,
        mut ctx: PipeliningContext,
        fused_draft_ready_op: Option<usize>,
        stage_split_ops: &[usize],
        on_submitted: F,
    ) -> Result<u64, ForgeError>
    where
        F: FnOnce(
            &mut NativeModel,
            &SharedEvent,
            u64,
            &mut EventStageGuard<'_>,
        ) -> Result<(), ForgeError>,
    {
        let extra_gpu_ns = std::mem::take(&mut self.pending_aux_gpu_ns);
        let extra_wall_ns = std::mem::take(&mut self.pending_aux_wall_ns);
        if let Err(e) = self.check_not_poisoned() {
            self.clear_pending_submission_state();
            return Err(e);
        }
        if !self.is_strictly_idle() {
            self.clear_pending_submission_state();
            return Err(ForgeError::Contract(format!(
                "submit_with_pipelined_embeddings requires idle GPU (inflight={}, aux_inflight={}, completed={}, next={})",
                self.inflight.len(),
                self.aux_inflight,
                self.completed_fence,
                self.next_fence
            )));
        }
        if program_index < self.model().programs().len()
            && !self.model().programs()[program_index]
                .collective_stages
                .is_empty()
        {
            self.clear_pending_submission_state();
            return Err(ForgeError::Contract(
                "pipelined embedding/draft segment submission does not support SymbolicOp::Collective stages"
                    .to_string(),
            ));
        }
        let min_stages = if fused_draft_ready_op.is_some() { 1 } else { 2 };
        if stage_split_ops.len() < min_stages
            || stage_split_ops.windows(2).any(|w| w[1] <= w[0])
        {
            self.clear_pending_submission_state();
            return Err(ForgeError::Contract(format!(
                "submit_with_pipelined_embeddings requires >= {min_stages} strictly increasing stage_split_ops"
            )));
        }
        if let Some(draft_ready_op) = fused_draft_ready_op {
            if draft_ready_op == 0 || draft_ready_op > stage_split_ops[0] {
                self.clear_pending_submission_state();
                return Err(ForgeError::Contract(format!(
                    "invalid fused_draft_ready_op {draft_ready_op} for stage_split_ops[0] {}",
                    stage_split_ops[0]
                )));
            }
        }

        let (kind, total_ops) = match self.model().programs().get(program_index) {
            Some(prog) => (prog.kind, prog.quench_program.len()),
            None => {
                self.clear_pending_submission_state();
                return Err(ForgeError::Contract(format!(
                    "invalid program_index {program_index}"
                )));
            }
        };
        if total_ops == 0 || *stage_split_ops.last().unwrap() >= total_ops {
            self.clear_pending_submission_state();
            return Err(ForgeError::Contract(format!(
                "invalid stage_split_ops {:?} for program len {total_ops}",
                stage_split_ops
            )));
        }

        ctx.program_kind = Some(kind);
        if let Some(prev) = self.last_program_kind {
            if prev != kind {
                ctx.is_phase_transition = true;
            }
        }
        let was_constrained = ctx.has_active_grammar || ctx.has_host_stops;
        let mut intrinsic_ctx = ctx;
        intrinsic_ctx.is_phase_transition = false;
        let was_exclusive = intrinsic_ctx.max_inflight() == 1;

        let frame_index = self.next_frame;
        if let Err(e) = self.allocators[frame_index].reset() {
            self.clear_pending_submission_state();
            self.poison.poison(format!("allocator reset failed: {e}"));
            return Err(ForgeError::Poisoned(e.to_string()));
        }

        let fence = self.next_fence + 1;
        let (frame_alloc, seq_alloc, poison_scratch, ops_split) = {
            let m = self.model();
            let raw_split = m.config.ops_per_cb_split;
            let effective_split = if matches!(kind, ProgramKind::Decode | ProgramKind::Speculative)
            {
                0
            } else {
                raw_split
            };
            (
                m.transport.frame_index_alloc,
                m.transport.submission_seq_alloc,
                m.config.poison_scratch,
                effective_split,
            )
        };
        if let Some((alloc_id, off)) = frame_alloc {
            if let Err(e) =
                self.stage_input_write(alloc_id, off, &(frame_index as i32).to_le_bytes())
            {
                self.clear_pending_submission_state();
                return Err(e);
            }
        }
        if let Some((alloc_id, off)) = seq_alloc {
            if let Err(e) = self.stage_input_write(alloc_id, off, &(fence as i64).to_le_bytes()) {
                self.clear_pending_submission_state();
                return Err(e);
            }
        }

        if poison_scratch {
            self.model_mut().poison_scratch_arenas();
        }
        // Flush all non-embedding inputs directly into UMA while GPU is strictly idle.
        if let Err(e) = self.flush_pending_copies_direct_uma(frame_index) {
            self.clear_pending_submission_state();
            return Err(e);
        }
        self.staging_cursor = 0;

        // Build contiguous op segments:
        // - Fused mode: Segment 0 `[0..draft_ready_op)` signals `draft_done_event = draft_seq`,
        //   optional Segment 1 `[draft_ready_op..split[0])` runs Layer 0 immediately without wait;
        // - Non-fused mode: optional pre-segment `[0..split[0])` runs immediately without wait;
        // - Followed by one `pipelined_embed_event`-gated segment per embedding table stage.
        let draft_seq = if fused_draft_ready_op.is_some() {
            let next = self.draft_done_seq + 1;
            self.draft_done_seq = next;
            next
        } else {
            0
        };
        let base_stage = self.pipelined_embed_seq;
        let num_stages = stage_split_ops.len();
        let final_stage = base_stage + num_stages as u64;
        self.pipelined_embed_seq = final_stage;

        struct PipeSegment {
            start: usize,
            end: usize,
            wait_stage: Option<u64>,
            signal_draft: Option<u64>,
            cbs_needed: usize,
        }
        let mut segments: Vec<PipeSegment> = Vec::with_capacity(num_stages + 2);
        let cbs_for = |len: usize| -> usize {
            if ops_split == 0 {
                1
            } else {
                len.div_ceil(ops_split as usize).max(1)
            }
        };
        if let Some(draft_ready_op) = fused_draft_ready_op {
            segments.push(PipeSegment {
                start: 0,
                end: draft_ready_op,
                wait_stage: None,
                signal_draft: Some(draft_seq),
                cbs_needed: cbs_for(draft_ready_op),
            });
            if draft_ready_op < stage_split_ops[0] {
                let len = stage_split_ops[0] - draft_ready_op;
                segments.push(PipeSegment {
                    start: draft_ready_op,
                    end: stage_split_ops[0],
                    wait_stage: None,
                    signal_draft: None,
                    cbs_needed: cbs_for(len),
                });
            }
        } else if stage_split_ops[0] > 0 {
            let end = stage_split_ops[0];
            segments.push(PipeSegment {
                start: 0,
                end,
                wait_stage: None,
                signal_draft: None,
                cbs_needed: cbs_for(end),
            });
        }
        for k in 0..num_stages {
            let start = stage_split_ops[k];
            let end = if k + 1 < num_stages {
                stage_split_ops[k + 1]
            } else {
                total_ops
            };
            segments.push(PipeSegment {
                start,
                end,
                wait_stage: Some(base_stage + (k as u64) + 1),
                signal_draft: None,
                cbs_needed: cbs_for(end - start),
            });
        }

        let total_cbs_needed: usize = segments.iter().map(|s| s.cbs_needed).sum();
        if total_cbs_needed > self.cmd_bufs[frame_index].len() {
            let cur = self.cmd_bufs[frame_index].len();
            for i in cur..total_cbs_needed {
                let cb = match self
                    .model
                    .as_ref()
                    .unwrap()
                    .device
                    .create_command_buffer(&format!("superalloy.forge.cb.f{frame_index}.{i}"))
                {
                    Ok(cb) => cb,
                    Err(e) => {
                        self.clear_pending_submission_state();
                        return Err(ForgeError::Quench(e));
                    }
                };
                self.cmd_buf_ptrs[frame_index].push(cb.raw_ptr());
                self.cmd_bufs[frame_index].push(cb);
            }
        }

        let ts_start_idx = (frame_index as u32) * 2;
        let ts_resolve_addr = self.timestamp_buf.gpu_address() + (frame_index as u64) * 16;
        let err_ctx_ptr = (&*self.async_err_ctx as *const AsyncErrorContext) as *mut c_void;
        let submitted_at = Instant::now();

        // Take ownership of staged slab leases BEFORE committing segment 0 so any mid-loop
        // submission failure can safely drain already-committed segments (or retain leases via
        // `std::mem::forget` if drain is unconfirmed, preventing GPU UAF).
        let slab_leases = std::mem::take(&mut self.pending_slab_leases);
        let mut submitted_any_seg = false;
        let mut final_fence_submitted = false;

        // Install RAII EventStageGuard BEFORE queuing any `wait_event` so error or panic can
        // NEVER leave the Metal command queue deadlocked waiting on an unsignaled stage.
        let mut stage_guard =
            EventStageGuard::new(&self.pipelined_embed_event, base_stage + 1, final_stage);

        let submit_res: Result<(), superalloy_quench::QuenchError> = {
            let model = self.model.as_ref().unwrap();
            let base_prog = &model.programs()[program_index].quench_program;
            let exec_prog = if self.pending_slab_rebinds.is_empty() {
                base_prog
            } else {
                self.staged_program.copy_from(base_prog);
                for &(old_base, old_len, new_base) in &self.pending_slab_rebinds {
                    self.staged_program
                        .remap_gpu_address_range(old_base, old_len, new_base);
                }
                &self.staged_program
            };
            let mut cb_cursor = 0usize;
            let mut res = Ok(());
            for (seg_idx, seg) in segments.iter().enumerate() {
                if let Some(wait_val) = seg.wait_stage {
                    if let Err(e) = model.queue.wait_event(&self.pipelined_embed_event, wait_val) {
                        res = Err(e);
                        break;
                    }
                }
                let is_first = seg_idx == 0;
                let is_last = seg_idx + 1 == segments.len();
                let ts_flags = (u32::from(is_first)) | (u32::from(is_last) << 1);
                let force_leading_device_barrier = !is_first || seg.wait_stage.is_some();
                let seg_cb_ptrs =
                    &self.cmd_buf_ptrs[frame_index][cb_cursor..cb_cursor + seg.cbs_needed];
                cb_cursor += seg.cbs_needed;
                let seg_fence = if let Some(d_seq) = seg.signal_draft {
                    debug_assert!(
                        !is_last,
                        "fused draft segment must precede >= 1 embedding stage"
                    );
                    Some((&self.draft_done_event, d_seq))
                } else if is_last {
                    Some((&self.shared_event, fence))
                } else {
                    None
                };
                if let Err(e) = model.queue.submit_program_segment_raw(
                    &self.allocators[frame_index],
                    seg_cb_ptrs,
                    ops_split,
                    model.pipeline_ptrs(),
                    exec_prog,
                    seg.start..seg.end,
                    Some((&self.counter_heap, ts_start_idx, ts_resolve_addr)),
                    ts_flags,
                    force_leading_device_barrier,
                    seg_fence,
                    Some((metal_commit_error_cb, err_ctx_ptr)),
                ) {
                    res = Err(e);
                    break;
                }
                submitted_any_seg = true;
                if is_last {
                    final_fence_submitted = true;
                }
            }
            res
        };
        self.pending_slab_rebinds.clear();

        if let Err(e) = submit_res {
            drop(stage_guard);
            if submitted_any_seg {
                let mut drained = false;
                if final_fence_submitted {
                    self.next_fence = fence;
                    if self.shared_event.wait(fence, 5_000).is_ok() {
                        drained = self.shared_event.signaled_value() >= fence;
                    }
                    self.completed_fence = self
                        .completed_fence
                        .max(self.shared_event.signaled_value());
                } else if self
                    .model
                    .as_ref()
                    .unwrap()
                    .queue
                    .signal_event(&self.shared_event, fence)
                    .is_ok()
                {
                    self.next_fence = fence;
                    if self.shared_event.wait(fence, 5_000).is_ok() {
                        drained = self.shared_event.signaled_value() >= fence;
                    }
                    self.completed_fence = self
                        .completed_fence
                        .max(self.shared_event.signaled_value());
                }
                if !drained {
                    std::mem::forget(slab_leases);
                }
            }
            self.poison
                .poison(format!("Metal 4 pipelined embedding submit failed: {e}"));
            return Err(ForgeError::Poisoned(e.to_string()));
        }

        // All GPU sub-CBs are now committed non-blockingly! Run CPU mailbox / embedding gathers
        // per table stage, signaling each stage immediately upon completion while GPU executes.
        let gather_res = {
            let model = self.model.as_mut().expect("NativeModel present");
            on_submitted(model, &self.draft_done_event, draft_seq, &mut stage_guard)
        };
        // Ensure all stages are signaled (no-op if on_submitted signaled every stage; unblocks
        // GPU immediately if on_submitted returned an error or timeout).
        drop(stage_guard);

        self.next_fence = fence;
        if let Err(e) = gather_res {
            // Drain the now-unblocked GPU submission before returning so no GPU work outlives error.
            let _ = self.shared_event.wait(fence, 5_000);
            self.completed_fence = self
                .completed_fence
                .max(self.shared_event.signaled_value());
            if self.completed_fence < fence {
                std::mem::forget(slab_leases);
            }
            self.poison
                .poison(format!("pipelined embedding gather failed: {e}"));
            return Err(e);
        }

        self.next_frame = (frame_index + 1) % COMPLETION_FRAMES;
        self.last_program_kind = Some(kind);
        self.inflight.push_back(InflightFrame {
            frame_index,
            fence,
            program_index,
            submitted_at,
            was_isolated: true,
            was_constrained,
            was_exclusive,
            extra_gpu_ns,
            extra_wall_ns,
            slab_leases,
        });

        let depth = self.inflight.len() as u64;
        self.max_inflight_observed
            .fetch_max(depth, Ordering::AcqRel);
        if was_constrained {
            debug_assert!(depth <= 1, "constrained inflight depth exceeded 1");
            self.constrained_max_inflight
                .fetch_max(depth, Ordering::AcqRel);
        }

        Ok(fence)
    }

    /// Submit one prepared `Program` by index, enforcing two-frame pipelining rules,
    /// `--poison-scratch`, ABI 6 `frame_index`/`submission_sequence` binding, and Metal 4 fencing.
    ///
    /// Returns the monotonic fence value assigned to this submission.
    pub fn submit(
        &mut self,
        program_index: usize,
        mut ctx: PipeliningContext,
    ) -> Result<u64, ForgeError> {
        let extra_gpu_ns = std::mem::take(&mut self.pending_aux_gpu_ns);
        let extra_wall_ns = std::mem::take(&mut self.pending_aux_wall_ns);
        if let Err(e) = self.check_not_poisoned() {
            self.clear_pending_submission_state();
            return Err(e);
        }
        if self.aux_inflight {
            self.clear_pending_submission_state();
            return Err(ForgeError::Contract(
                "pipelining violation: auxiliary submission is still in flight".to_string(),
            ));
        }

        let kind = match self.model().programs().get(program_index) {
            Some(prog) => prog.kind,
            None => {
                self.clear_pending_submission_state();
                return Err(ForgeError::Contract(format!(
                    "invalid program_index {program_index}"
                )));
            }
        };
        ctx.program_kind = Some(kind);
        if let Some(prev) = self.last_program_kind {
            if prev != kind {
                ctx.is_phase_transition = true;
            }
        }

        let max_inflight = ctx.max_inflight();
        let was_constrained = ctx.has_active_grammar || ctx.has_host_stops;
        // `is_phase_transition` requires draining *prior* frames of a different kind, but once the
        // pipeline is empty this frame itself is pipelineable for subsequent frames of the same kind
        // unless its own intrinsic properties require exclusive execution (`was_exclusive`).
        let mut intrinsic_ctx = ctx;
        intrinsic_ctx.is_phase_transition = false;
        let was_exclusive = intrinsic_ctx.max_inflight() == 1;

        // Enforce strict pipelining rules:
        // - If requires_empty_window (max_inflight == 1) OR an in-flight frame is constrained or
        //   exclusive (`was_exclusive`), caller MUST drain outstanding frames first so neither
        //   constrained nor exclusive/probe frames ever overlap a second frame.
        if (max_inflight == 1
            || self
                .inflight
                .iter()
                .any(|f| f.was_constrained || f.was_exclusive))
            && !self.inflight.is_empty()
        {
            self.clear_pending_submission_state();
            return Err(ForgeError::Contract(format!(
                "pipelining violation: program kind {kind:?} (grammar={}, stops={}, host_pending={}, cost_unknown_or_stale={}) requires empty window, but {} frames are in flight",
                ctx.has_active_grammar,
                ctx.has_host_stops,
                ctx.has_host_pending_tokens,
                ctx.cost_unknown_or_stale,
                self.inflight.len()
            )));
        }
        if self.inflight.len() >= COMPLETION_FRAMES {
            self.clear_pending_submission_state();
            return Err(ForgeError::Contract(
                "pipelining violation: both execution frames already occupied".to_string(),
            ));
        }

        if !self.model().programs()[program_index]
            .collective_stages
            .is_empty()
        {
            return self.submit_with_collectives(
                program_index,
                kind,
                was_constrained,
                was_exclusive,
                extra_gpu_ns,
                extra_wall_ns,
            );
        }

        let frame_index = self.next_frame;

        // Safe allocator reset ONLY when no in-flight frame is using `frame_index`.
        if let Err(e) = self.allocators[frame_index].reset() {
            self.clear_pending_submission_state();
            self.poison.poison(format!("allocator reset failed: {e}"));
            return Err(ForgeError::Poisoned(e.to_string()));
        }

        let prev_fence = self.next_fence;
        let fence = prev_fence + 1;
        let was_isolated = self.inflight.is_empty();

        // Stage ABI 6 `frame_index: int32[1]` and `submission_sequence: int64[1]` into this frame's
        // disjoint staging buffer so they are copied on GPU strictly after `prev_fence`!
        // C5: fail explicitly if frame_index or submission_sequence cannot be staged!
        let (frame_alloc, seq_alloc, poison_scratch, ops_split) = {
            let m = self.model();
            let raw_split = m.config.ops_per_cb_split;
            // Single-CB submission for Decode & Speculative avoids cross-CB queue drains and
            // extra encoder teardowns on every token round (< 20 ms, far below GPU watchdog).
            let effective_split = if matches!(kind, ProgramKind::Decode | ProgramKind::Speculative)
            {
                0
            } else {
                raw_split
            };
            (
                m.transport.frame_index_alloc,
                m.transport.submission_seq_alloc,
                m.config.poison_scratch,
                effective_split,
            )
        };
        if let Some((alloc_id, off)) = frame_alloc {
            if let Err(e) =
                self.stage_input_write(alloc_id, off, &(frame_index as i32).to_le_bytes())
            {
                self.clear_pending_submission_state();
                return Err(e);
            }
        }
        if let Some((alloc_id, off)) = seq_alloc {
            if let Err(e) = self.stage_input_write(alloc_id, off, &(fence as i64).to_le_bytes()) {
                self.clear_pending_submission_state();
                return Err(e);
            }
        }

        // Gate G4: overwrite every byte of every ScratchArena buffer with 0x7FC0_DEAD before replay
        // (wait for GPU idle first if an earlier frame is still in flight so CPU fill never races).
        if poison_scratch {
            if !was_isolated && prev_fence > 0 {
                if let Err(e) =
                    wait_fence_or_poison(&self.shared_event, &self.poison, prev_fence, 60_000)
                {
                    self.clear_pending_submission_state();
                    return Err(e);
                }
            }
            self.model_mut().poison_scratch_arenas();
        }

        // When the GPU pipeline is strictly idle (`was_isolated`), flush staged host inputs
        // directly into shared UMA allocations on CPU (after any scratch poison fill) so `submit`
        // dispatches `&base_prog` directly with zero op-list copy, zero GPU blits, and zero
        // leading `DeviceFlush` barrier! When pipelined (`!was_isolated`), keep `pending_copies`
        // so GPU blits execute strictly after `queue.wait_event(prev_fence)`.
        if was_isolated && self.completed_fence == prev_fence {
            if let Err(e) = self.flush_pending_copies_direct_uma(frame_index) {
                self.clear_pending_submission_state();
                return Err(e);
            }
        }

        // Order pipelined GPU frames strictly via SharedEvent wait on the queue (zero CPU stall!).
        if !was_isolated && prev_fence > 0 {
            let model = self.model.as_ref().unwrap();
            if let Err(e) = model.queue.wait_event(&self.shared_event, prev_fence) {
                self.clear_pending_submission_state();
                self.poison
                    .poison(format!("Metal 4 queue wait_event failed: {e}"));
                return Err(ForgeError::Poisoned(e.to_string()));
            }
        }

        self.staging_cursor = 0;

        let ts_start_idx = (frame_index as u32) * 2;
        let ts_resolve_addr = self.timestamp_buf.gpu_address() + (frame_index as u64) * 16;
        let err_ctx_ptr = (&*self.async_err_ctx as *const AsyncErrorContext) as *mut c_void;

        let submit_res = {
            let model = self.model.as_ref().unwrap();
            let base_prog = &model.programs()[program_index].quench_program;
            if base_prog.is_empty() {
                // Empty synthetic program (no GPU ops): signal event directly on queue.
                model.queue.signal_event(&self.shared_event, fence)
            } else if self.pending_copies.is_empty() && self.pending_slab_rebinds.is_empty() {
                let n_cbs = self.cmd_buf_ptrs[frame_index].len().max(1);
                let eff_split = if ops_split == 0 {
                    0
                } else {
                    ops_split.max(base_prog.len().div_ceil(n_cbs) as u32)
                };
                model.queue.submit_program_raw(
                    &self.allocators[frame_index],
                    &self.cmd_buf_ptrs[frame_index],
                    eff_split,
                    model.pipeline_ptrs(),
                    base_prog,
                    Some((&self.counter_heap, ts_start_idx, ts_resolve_addr)),
                    Some((&self.shared_event, fence)),
                    Some((metal_commit_error_cb, err_ctx_ptr)),
                )
            } else {
                // Assemble staged BufferCopies + DeviceFlush barrier + prepared model ops into
                // the pre-allocated reusable `staged_program` scratch buffer (zero per-step allocs!),
                // and apply any zero-copy resident tiered slab GPU-address remaps.
                if self.pending_copies.is_empty() {
                    self.staged_program.copy_from(base_prog);
                } else if let Err(e) = build_staged_program_into(
                    &mut self.staged_program,
                    &self.staging_bufs[frame_index],
                    &self.pending_copies,
                    model,
                    base_prog,
                ) {
                    self.clear_pending_submission_state();
                    return Err(e);
                }
                for &(old_base, old_len, new_base) in &self.pending_slab_rebinds {
                    self.staged_program
                        .remap_gpu_address_range(old_base, old_len, new_base);
                }
                let n_cbs = self.cmd_buf_ptrs[frame_index].len().max(1);
                let eff_split = if ops_split == 0 {
                    0
                } else {
                    ops_split.max(self.staged_program.len().div_ceil(n_cbs) as u32)
                };
                model.queue.submit_program_raw(
                    &self.allocators[frame_index],
                    &self.cmd_buf_ptrs[frame_index],
                    eff_split,
                    model.pipeline_ptrs(),
                    &self.staged_program,
                    Some((&self.counter_heap, ts_start_idx, ts_resolve_addr)),
                    Some((&self.shared_event, fence)),
                    Some((metal_commit_error_cb, err_ctx_ptr)),
                )
            }
        };
        self.pending_copies.clear();
        self.pending_slab_rebinds.clear();

        if let Err(e) = submit_res {
            self.pending_slab_leases.clear();
            self.poison.poison(format!("Metal 4 submit failed: {e}"));
            return Err(ForgeError::Poisoned(e.to_string()));
        }
        let slab_leases = std::mem::take(&mut self.pending_slab_leases);

        self.next_fence = fence;
        self.next_frame = (frame_index + 1) % COMPLETION_FRAMES;
        self.last_program_kind = Some(kind);
        self.inflight.push_back(InflightFrame {
            frame_index,
            fence,
            program_index,
            submitted_at: Instant::now(),
            was_isolated,
            was_constrained,
            was_exclusive,
            extra_gpu_ns,
            extra_wall_ns,
            slab_leases,
        });

        let depth = self.inflight.len() as u64;
        self.max_inflight_observed
            .fetch_max(depth, Ordering::AcqRel);
        if depth >= 2 {
            self.pipelined_frames_total
                .fetch_add(1, Ordering::Relaxed);
        }
        if was_constrained {
            debug_assert!(depth <= 1, "constrained inflight depth exceeded 1");
            self.constrained_max_inflight
                .fetch_max(depth, Ordering::AcqRel);
        }

        Ok(fence)
    }

    /// Execute a prepared `Program` containing one or more [`CollectiveStage`]s by splitting
    /// GPU execution at each collective boundary with bidirectional `MTLSharedEvent`s:
    /// - GPU segment `k` runs up to `stage.before_gpu_op`, then signals `collective_gpu_done_event`.
    /// - CPU/TB5 RDMA waits on `collective_gpu_done_event`, executes the collective directly on
    ///   `MTLStorageModeShared` UMA buffers, and signals `collective_cpu_done_event` via RAII
    ///   [`EventStageGuard`] to unblock GPU segment `k + 1`.
    fn submit_with_collectives(
        &mut self,
        program_index: usize,
        kind: ProgramKind,
        was_constrained: bool,
        was_exclusive: bool,
        extra_gpu_ns: u64,
        extra_wall_ns: u64,
    ) -> Result<u64, ForgeError> {
        let transport = self.collective_transport.clone().ok_or_else(|| {
            self.clear_pending_submission_state();
            ForgeError::Contract(
                "program contains SymbolicOp::Collective stages but no CollectiveTransport is attached"
                    .to_string(),
            )
        })?;

        // Multi-rank collectives operate on shared UMA activation buffers; wait for any prior
        // frame to finish before mutating shared buffers so frames never alias.
        let was_isolated = self.inflight.is_empty();
        if !was_isolated && self.next_fence > self.completed_fence {
            if let Err(e) =
                wait_fence_or_poison(&self.shared_event, &self.poison, self.next_fence, 60_000)
            {
                self.clear_pending_submission_state();
                return Err(e);
            }
            self.completed_fence = self.next_fence;
        }

        let frame_index = self.next_frame;
        if let Err(e) = self.allocators[frame_index].reset() {
            self.clear_pending_submission_state();
            self.poison.poison(format!("allocator reset failed: {e}"));
            return Err(ForgeError::Poisoned(e.to_string()));
        }

        let fence = self.next_fence + 1;
        let (frame_alloc, seq_alloc, poison_scratch, ops_split, total_ops, stages) = {
            let m = self.model();
            let prog = &m.programs()[program_index];
            let eff_split = if matches!(kind, ProgramKind::Decode | ProgramKind::Speculative) {
                0
            } else {
                m.config.ops_per_cb_split
            };
            (
                m.transport.frame_index_alloc,
                m.transport.submission_seq_alloc,
                m.config.poison_scratch,
                eff_split,
                prog.quench_program.len(),
                prog.collective_stages.clone(),
            )
        };

        if let Some((alloc_id, off)) = frame_alloc {
            if let Err(e) =
                self.stage_input_write(alloc_id, off, &(frame_index as i32).to_le_bytes())
            {
                self.clear_pending_submission_state();
                return Err(e);
            }
        }
        if let Some((alloc_id, off)) = seq_alloc {
            if let Err(e) = self.stage_input_write(alloc_id, off, &(fence as i64).to_le_bytes()) {
                self.clear_pending_submission_state();
                return Err(e);
            }
        }
        if poison_scratch {
            self.model_mut().poison_scratch_arenas();
        }
        if let Err(e) = self.flush_pending_copies_direct_uma(frame_index) {
            self.clear_pending_submission_state();
            return Err(e);
        }
        self.staging_cursor = 0;

        // Build alternating GPU segments around every collective boundary.
        struct CollGpuSeg {
            start: usize,
            end: usize,
            wait_cpu_val: Option<u64>,
            signal_gpu_val: Option<u64>,
            signal_final_fence: bool,
            cbs_needed: usize,
        }
        let cbs_for = |len: usize| -> usize {
            if len == 0 {
                0
            } else if ops_split == 0 {
                1
            } else {
                len.div_ceil(ops_split as usize).max(1)
            }
        };

        let base_cpu_seq = self.collective_cpu_seq;
        let mut cur_gpu_seq = self.collective_gpu_seq;
        let mut cur_cpu_seq = base_cpu_seq;
        let mut gpu_segs: Vec<CollGpuSeg> = Vec::with_capacity(stages.len() + 1);
        let mut stage_sync: Vec<(Option<u64>, bool)> = Vec::with_capacity(stages.len());

        let mut op_cursor = 0usize;
        let mut pending_cpu_wait: Option<u64> = None;
        for (idx, st) in stages.iter().enumerate() {
            let gpu_wait_val = if st.before_gpu_op > op_cursor {
                cur_gpu_seq += 1;
                let sig = cur_gpu_seq;
                gpu_segs.push(CollGpuSeg {
                    start: op_cursor,
                    end: st.before_gpu_op,
                    wait_cpu_val: pending_cpu_wait.take(),
                    signal_gpu_val: Some(sig),
                    signal_final_fence: false,
                    cbs_needed: cbs_for(st.before_gpu_op - op_cursor),
                });
                op_cursor = st.before_gpu_op;
                Some(sig)
            } else {
                None
            };
            let has_more_gpu = op_cursor < total_ops;
            let next_is_same_op = stages
                .get(idx + 1)
                .is_some_and(|nxt| nxt.before_gpu_op == op_cursor);
            let signals_cpu = has_more_gpu && !next_is_same_op;
            if signals_cpu {
                cur_cpu_seq += 1;
                pending_cpu_wait = Some(cur_cpu_seq);
            }
            stage_sync.push((gpu_wait_val, signals_cpu));
        }

        let has_trailing_gpu = op_cursor < total_ops;
        if has_trailing_gpu {
            gpu_segs.push(CollGpuSeg {
                start: op_cursor,
                end: total_ops,
                wait_cpu_val: pending_cpu_wait.take(),
                signal_gpu_val: None,
                signal_final_fence: true,
                cbs_needed: cbs_for(total_ops - op_cursor),
            });
        }
        self.collective_gpu_seq = cur_gpu_seq;
        self.collective_cpu_seq = cur_cpu_seq;

        let total_cbs_needed: usize = gpu_segs.iter().map(|s| s.cbs_needed).sum();
        if total_cbs_needed > self.cmd_bufs[frame_index].len() {
            let cur = self.cmd_bufs[frame_index].len();
            for i in cur..total_cbs_needed {
                let cb = match self
                    .model
                    .as_ref()
                    .unwrap()
                    .device
                    .create_command_buffer(&format!("superalloy.forge.cb.f{frame_index}.{i}"))
                {
                    Ok(cb) => cb,
                    Err(e) => {
                        self.clear_pending_submission_state();
                        return Err(ForgeError::Quench(e));
                    }
                };
                self.cmd_buf_ptrs[frame_index].push(cb.raw_ptr());
                self.cmd_bufs[frame_index].push(cb);
            }
        }

        let ts_start_idx = (frame_index as u32) * 2;
        let ts_resolve_addr = self.timestamp_buf.gpu_address() + (frame_index as u64) * 16;
        let err_ctx_ptr = (&*self.async_err_ctx as *const AsyncErrorContext) as *mut c_void;
        let submitted_at = Instant::now();

        // Install RAII guard covering contiguous CPU->GPU stages `(base_cpu_seq+1..=cur_cpu_seq)`
        // so any error or panic unconditionally unblocks the Metal command queue, while happy-path
        // `signal_next()` issues an ARM64 Release fence before signaling each GPU segment.
        let mut stage_guard = EventStageGuard::new(
            &self.collective_cpu_done_event,
            base_cpu_seq + 1,
            cur_cpu_seq,
        );

        // Interleaved 1-ahead Metal 4 segment submission:
        // Submit Segment 0 + Segment 1 up front so GPU starts Segment 0 immediately (and has
        // Segment 1 queued behind `cpu_done = 1`), then encode & commit Segment `k + 2` while
        // GPU executes Segment `k + 1`. Hides steady-state CB encoding behind GPU compute
        // and eliminates the post-Segment-0 GPU idle bubble.
        let use_staged_rebind = !self.pending_slab_rebinds.is_empty();
        if use_staged_rebind {
            let base_prog = &self.model.as_ref().unwrap().programs()[program_index].quench_program;
            self.staged_program.copy_from(base_prog);
            for &(old_base, old_len, new_base) in &self.pending_slab_rebinds {
                self.staged_program
                    .remap_gpu_address_range(old_base, old_len, new_base);
            }
        }
        self.pending_slab_rebinds.clear();
        let slab_leases = std::mem::take(&mut self.pending_slab_leases);

        let mut next_seg_to_submit = 0usize;
        let mut cb_cursor = 0usize;
        let mut last_submitted_gpu_sig: Option<u64> = None;
        let mut final_fence_submitted = false;

        let mut submit_next_seg = |model: &NativeModel,
                                   staged_prog: &Program,
                                   allocator: &CommandAllocator,
                                   cmd_buf_ptrs: &[*mut superalloy_quench::ffi::QuenchCmdBuf],
                                   counter_heap: &CounterHeap,
                                   shared_event: &SharedEvent,
                                   gpu_done_ev: &SharedEvent,
                                   cpu_done_ev: &SharedEvent|
         -> Result<bool, superalloy_quench::QuenchError> {
            if next_seg_to_submit >= gpu_segs.len() {
                return Ok(false);
            }
            let seg_idx = next_seg_to_submit;
            let seg = &gpu_segs[seg_idx];
            let base_prog = if use_staged_rebind {
                staged_prog
            } else {
                &model.programs()[program_index].quench_program
            };
            if let Some(wait_val) = seg.wait_cpu_val {
                model.queue.wait_event(cpu_done_ev, wait_val)?;
            }
            let is_first = seg_idx == 0;
            let is_last = seg_idx + 1 == gpu_segs.len();
            let ts_flags = (u32::from(is_first)) | (u32::from(is_last) << 1);
            let force_leading_device_barrier = !is_first || seg.wait_cpu_val.is_some();
            let seg_cb_ptrs = &cmd_buf_ptrs[cb_cursor..cb_cursor + seg.cbs_needed];
            cb_cursor += seg.cbs_needed;
            let seg_fence = if let Some(gpu_sig) = seg.signal_gpu_val {
                Some((gpu_done_ev, gpu_sig))
            } else if seg.signal_final_fence {
                Some((shared_event, fence))
            } else {
                None
            };
            model.queue.submit_program_segment_raw(
                allocator,
                seg_cb_ptrs,
                ops_split,
                model.pipeline_ptrs(),
                base_prog,
                seg.start..seg.end,
                Some((counter_heap, ts_start_idx, ts_resolve_addr)),
                ts_flags,
                force_leading_device_barrier,
                seg_fence,
                Some((metal_commit_error_cb, err_ctx_ptr)),
            )?;
            if let Some(gpu_sig) = seg.signal_gpu_val {
                last_submitted_gpu_sig = Some(gpu_sig);
            } else if seg.signal_final_fence {
                final_fence_submitted = true;
            }
            next_seg_to_submit += 1;
            Ok(true)
        };

        let mut submit_err: Option<superalloy_quench::QuenchError> = None;
        let initial_segs = gpu_segs.len().min(2);
        {
            let model = self.model.as_ref().unwrap();
            for _ in 0..initial_segs {
                if let Err(e) = submit_next_seg(
                    model,
                    &self.staged_program,
                    &self.allocators[frame_index],
                    &self.cmd_buf_ptrs[frame_index],
                    &self.counter_heap,
                    &self.shared_event,
                    &self.collective_gpu_done_event,
                    &self.collective_cpu_done_event,
                ) {
                    submit_err = Some(e);
                    break;
                }
            }
        }

        if let Some(e) = submit_err {
            drop(stage_guard);
            drop(submit_next_seg);
            let mut drained = true;
            if let Some(sig) = last_submitted_gpu_sig {
                if self.collective_gpu_done_event.wait(sig, 5_000).is_err() {
                    drained = false;
                }
            }
            if !drained {
                std::mem::forget(slab_leases);
            }
            self.poison
                .poison(format!("Metal 4 segmented collective submit failed: {e}"));
            return Err(ForgeError::Poisoned(e.to_string()));
        }

        // Execute each collective stage synchronously against shared UMA buffers as each GPU
        // producer segment signals `collective_gpu_done_event`, then unblock the next GPU segment
        // and encode the following segment while GPU computes.
        let event_spin_us: u32 = if matches!(kind, ProgramKind::Decode | ProgramKind::Speculative) {
            COLLECTIVE_DECODE_EVENT_SPIN_US
        } else {
            COLLECTIVE_PREFILL_EVENT_SPIN_US
        };
        let mut coll_res: Result<(), ForgeError> = Ok(());
        for (st, &(gpu_wait_val, signals_cpu)) in stages.iter().zip(stage_sync.iter()) {
            if let Some(wait_val) = gpu_wait_val {
                if let Err(e) = self
                    .collective_gpu_done_event
                    .wait_spin(wait_val, event_spin_us, 30_000)
                {
                    coll_res = Err(ForgeError::Poisoned(format!(
                        "collective GPU wait(seq={wait_val}) failed: {e}"
                    )));
                    break;
                }
            }
            let step_res = {
                let model = self.model.as_mut().expect("NativeModel present");
                execute_collective_stage(
                    model,
                    st,
                    transport.as_ref(),
                    &self.registered_collective_regions,
                    &mut self.collective_bounce,
                )
            };
            if let Err(e) = step_res {
                coll_res = Err(e);
                break;
            }
            if signals_cpu {
                if let Err(e) = stage_guard.signal_next() {
                    coll_res = Err(ForgeError::Poisoned(format!(
                        "collective CPU->GPU event signal failed: {e}"
                    )));
                    break;
                }

                let model = self.model.as_ref().unwrap();
                if let Err(e) = submit_next_seg(
                    model,
                    &self.staged_program,
                    &self.allocators[frame_index],
                    &self.cmd_buf_ptrs[frame_index],
                    &self.counter_heap,
                    &self.shared_event,
                    &self.collective_gpu_done_event,
                    &self.collective_cpu_done_event,
                ) {
                    coll_res = Err(ForgeError::Poisoned(format!(
                        "Metal 4 interleaved collective segment submit failed: {e}"
                    )));
                    break;
                }
            }
        }
        if coll_res.is_ok() {
            let model = self.model.as_ref().unwrap();
            loop {
                match submit_next_seg(
                    model,
                    &self.staged_program,
                    &self.allocators[frame_index],
                    &self.cmd_buf_ptrs[frame_index],
                    &self.counter_heap,
                    &self.shared_event,
                    &self.collective_gpu_done_event,
                    &self.collective_cpu_done_event,
                ) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(e) => {
                        coll_res = Err(ForgeError::Poisoned(format!(
                            "Metal 4 trailing collective segment submit failed: {e}"
                        )));
                        break;
                    }
                }
            }
        }
        drop(stage_guard);
        drop(submit_next_seg);

        if let Err(e) = coll_res {
            let mut drained = true;
            if final_fence_submitted {
                if self.shared_event.wait(fence, 5_000).is_err() {
                    drained = false;
                }
                self.completed_fence = self
                    .completed_fence
                    .max(self.shared_event.signaled_value());
            } else if let Some(sig) = last_submitted_gpu_sig {
                if self.collective_gpu_done_event.wait(sig, 5_000).is_err() {
                    drained = false;
                }
            }
            if !drained {
                std::mem::forget(slab_leases);
            }
            self.poison.poison(format!("collective execution failed: {e}"));
            return Err(ForgeError::Poisoned(e.to_string()));
        }

        if !has_trailing_gpu {
            let model = self.model.as_ref().unwrap();
            if let Err(e) = model.queue.signal_event(&self.shared_event, fence) {
                self.poison
                    .poison(format!("Metal 4 post-collective fence signal failed: {e}"));
                return Err(ForgeError::Poisoned(e.to_string()));
            }
        }

        self.next_fence = fence;
        self.next_frame = (frame_index + 1) % COMPLETION_FRAMES;
        self.last_program_kind = Some(kind);
        self.inflight.push_back(InflightFrame {
            frame_index,
            fence,
            program_index,
            submitted_at,
            was_isolated,
            was_constrained,
            was_exclusive,
            extra_gpu_ns,
            extra_wall_ns,
            slab_leases,
        });
        let depth = self.inflight.len() as u64;
        self.max_inflight_observed
            .fetch_max(depth, Ordering::AcqRel);
        if depth >= 2 {
            self.pipelined_frames_total
                .fetch_add(1, Ordering::Relaxed);
        }
        if was_constrained {
            debug_assert!(depth <= 1, "constrained inflight depth exceeded 1");
            self.constrained_max_inflight
                .fetch_max(depth, Ordering::AcqRel);
        }
        Ok(fence)
    }

    /// Wait for the oldest in-flight frame to finish on GPU, resolve its GPU timestamp interval,
    /// verify null-row immutability (in poisoned-scratch mode), and strictly validate all ABI 6
    /// completion records.
    ///
    /// If `timeout_ms` elapses without any Metal async commit error (`!self.poison.is_poisoned()`),
    /// leaves the in-flight entry intact at the front of `self.inflight` and returns
    /// `Err(ForgeError::GpuFenceTimeout { .. })` WITHOUT permanently poisoning the executor so the
    /// caller can continue polling until the delayed frame completes (or drain safely on shutdown).
    pub fn wait_next_completion(&mut self, timeout_ms: u64) -> Result<Option<CompletedFrame>, ForgeError> {
        self.check_not_poisoned()?;
        let Some(fence) = self.inflight.front().map(|e| e.fence) else {
            return Ok(None);
        };

        if matches!(
            wait_fence_recoverable(&self.shared_event, &self.poison, fence, timeout_ms)?,
            FenceWaitOutcome::TimedOut
        ) {
            return Err(ForgeError::GpuFenceTimeout { fence, timeout_ms });
        }

        let entry = self
            .inflight
            .pop_front()
            .expect("front inflight entry verified present");

        // Check if Metal async commit feedback handler observed a GPU error.
        self.check_not_poisoned()?;
        self.completed_fence = self.completed_fence.max(entry.fence);

        let verify_wall_ns = entry.submitted_at.elapsed().as_nanos() as u64;
        let wall_duration_ns = verify_wall_ns.saturating_add(entry.extra_wall_ns);

        // Resolve GPU duration from counter heap / timestamp buffer, falling back to
        // `verify_wall_ns.max(1)` when counters return 0/Err so programs never stick in Discovery (M3).
        let freq_hz = self.model().device_info.timestamp_frequency_hz;
        let ts_start_idx = (entry.frame_index as u32) * 2;
        let verify_gpu_ns = match self.counter_heap.resolve_cpu(ts_start_idx, 2) {
            Ok(ts) if ts.len() == 2 && ts[1] > ts[0] => {
                let us = ticks_to_us(ts[1] - ts[0], freq_hz);
                let ns = (us * 1_000.0) as u64;
                if ns > 0 {
                    ns
                } else {
                    verify_wall_ns.max(1)
                }
            }
            _ => verify_wall_ns.max(1),
        };
        let gpu_duration_ns = verify_gpu_ns.saturating_add(entry.extra_gpu_ns);

        // Gate G4: verify ContinuationPool null row 0 is still all zeros.
        if self.model().config.poison_scratch {
            if let Err(e) = self.model().verify_null_state_row_zero() {
                self.poison.poison(e.to_string());
                return Err(e);
            }
        }

        // Read & strictly validate ABI 6 completion records for `entry.frame_index`.
        let records = self.read_and_validate_frame(entry.frame_index, entry.fence)?;

        Ok(Some(CompletedFrame {
            fence: entry.fence,
            program_index: entry.program_index,
            records,
            timing: FrameTiming {
                fence: entry.fence,
                frame_index: entry.frame_index,
                gpu_duration_ns,
                wall_duration_ns,
                was_isolated: entry.was_isolated,
            },
        }))
    }

    /// Non-blocking poll: returns `Ok(Some(..))` only if the oldest in-flight frame's GPU fence
    /// has already been signaled.
    pub fn try_poll_completion(&mut self) -> Result<Option<CompletedFrame>, ForgeError> {
        self.check_not_poisoned()?;
        let Some(front) = self.inflight.front() else {
            return Ok(None);
        };
        if self.shared_event.signaled_value() < front.fence {
            return Ok(None);
        }
        self.wait_next_completion(1_000)
    }

    /// Drain all in-flight frames in order.
    pub fn drain_all(&mut self, timeout_ms: u64) -> Result<Vec<CompletedFrame>, ForgeError> {
        let mut completed = Vec::with_capacity(self.inflight.len());
        while !self.inflight.is_empty() {
            if let Some(frame) = self.wait_next_completion(timeout_ms)? {
                completed.push(frame);
            }
        }
        Ok(completed)
    }

    /// Read and validate ABI 6 completion records for `frame_index` (`int64[2, C, 16 + T]`).
    fn read_and_validate_frame(
        &self,
        frame_index: usize,
        expected_sequence: u64,
    ) -> Result<Vec<CompletionRecord>, ForgeError> {
        let model = self.model();
        let c = model.transport.lane_capacity;
        let t = model.transport.completion_token_capacity;
        let frame_words = c * (COMPLETION_HEADER_WORDS + t);
        let vocab = model
            .serving_contract()
            .vocab
            .as_ref()
            .map(|v| v.vocabulary)
            .unwrap_or(1);

        let buf = model.completion_records_buffer();
        let bytes = buf.as_bytes();
        let word_size = std::mem::size_of::<i64>();
        let byte_start = frame_index * frame_words * word_size;
        let byte_end = byte_start + frame_words * word_size;
        if byte_end > bytes.len() {
            let err = ForgeError::Poisoned(format!(
                "ABI 6 completion buffer too short: {} bytes < required {byte_end}",
                bytes.len()
            ));
            self.poison.poison(err.to_string());
            return Err(err);
        }
        let frame_bytes = &bytes[byte_start..byte_end];
        let res = if (frame_bytes.as_ptr() as usize) % std::mem::align_of::<i64>() == 0 {
            // Zero-copy direct UMA read of only the active completion frame (no Vec alloc).
            // SAFETY: length & 8-byte alignment verified above; GPU fence completed before read.
            let slice =
                unsafe { std::slice::from_raw_parts(frame_bytes.as_ptr() as *const i64, frame_words) };
            validate_completion_frame(slice, c, t, expected_sequence, vocab)
        } else {
            let mut words = Vec::with_capacity(frame_words);
            for chunk in frame_bytes.chunks_exact(word_size) {
                words.push(i64::from_le_bytes(chunk.try_into().unwrap()));
            }
            validate_completion_frame(&words, c, t, expected_sequence, vocab)
        };

        match res {
            Ok(recs) => Ok(recs),
            Err(e) => {
                self.poison.poison(e.to_string());
                Err(e)
            }
        }
    }

    /// Clean shutdown drain (Gate G7): waits for the last submitted GPU fence up to `timeout`.
    ///
    /// **Unconfirmed-drain safety rule (`PLAN.md §2`):** If GPU completion cannot be confirmed
    /// within `timeout`, intentionally retains (`std::mem::forget`) the `NativeModel` and Metal
    /// handles until OS process exit so no in-flight GPU work can ever touch freed buffers.
    pub fn shutdown_drain(mut self, timeout: Duration) -> bool {
        let target_fence = self.next_fence;
        let confirmed = if target_fence == 0
            || self.shared_event.signaled_value() >= target_fence
        {
            true
        } else if self.poison.is_poisoned() {
            // Poisoned with an un-signaled GPU fence: `metal_commit_error_cb` never signals
            // `shared_event`, so drain MUST remain unconfirmed to retain Metal resources.
            false
        } else {
            self.shared_event
                .wait(target_fence, timeout.as_millis().max(1) as u64)
                .is_ok()
        };

        if confirmed {
            self.inflight.clear();
            self.aux_slab_leases.clear();
            self.pending_slab_leases.clear();
            // Safe to drop NativeModel + Metal handles cleanly.
            drop(self);
            true
        } else {
            self.poison.poison(format!(
                "unconfirmed GPU drain for fence {target_fence} within {} ms; retaining Metal resources until process exit",
                timeout.as_millis()
            ));
            // Keep all Metal buffers, residency sets, allocators, cmd_bufs, and device alive
            // until process exit so in-flight GPU work never dereferences freed memory!
            std::mem::forget(self);
            false
        }
    }
}

/// Return the highest in-flight frame fence holding an `OwnedSlabLease` on any staging slot
/// requested by `resolved` (or `None` when no in-flight lease conflicts).
fn conflicting_slab_lease_fence(
    inflight: &VecDeque<InflightFrame>,
    resolved: &[ResolvedSlabSlotBinding],
) -> Option<u64> {
    inflight
        .iter()
        .filter(|frame| {
            frame.slab_leases.iter().any(|lease| {
                lease
                    .slot
                    .is_some_and(|held_slot| resolved.iter().any(|r| r.slot == held_slot))
            })
        })
        .map(|frame| frame.fence)
        .max()
}

/// Keep `_cmd_bufs` field read to prevent dead_code warnings while preserving handle lifetime.
impl ProgramExecutor {
    pub fn command_buffers_per_frame(&self) -> usize {
        self.cmd_bufs[0].len()
    }
}

fn build_staged_program_into(
    out: &mut Program,
    staging_buf: &Buffer,
    copies: &[StagedCopy],
    model: &NativeModel,
    base_prog: &Program,
) -> Result<(), ForgeError> {
    use superalloy_quench::BarrierMode;

    out.clear();
    for c in copies {
        let dst = model.allocation(c.dst_alloc_id).ok_or_else(|| {
            ForgeError::Contract(format!("staged copy target allocation {} missing", c.dst_alloc_id))
        })?;
        let src_end = c.src_offset.checked_add(c.size).ok_or_else(|| {
            ForgeError::Capacity("staged copy src offset overflow".to_string())
        })?;
        if src_end > staging_buf.len() as u64 {
            return Err(ForgeError::Capacity(format!(
                "staged copy src [{}..{src_end}) exceeds staging buffer len {}",
                c.src_offset,
                staging_buf.len()
            )));
        }
        let dst_end = c.dst_offset.checked_add(c.size).ok_or_else(|| {
            ForgeError::Capacity("staged copy dst offset overflow".to_string())
        })?;
        if dst_end > dst.buffer.len() as u64 {
            return Err(ForgeError::Capacity(format!(
                "staged copy dst [{}..{dst_end}) exceeds allocation `{}` len {}",
                c.dst_offset,
                dst.name,
                dst.buffer.len()
            )));
        }
        let src_off_u32 = u32::try_from(c.src_offset).map_err(|_| {
            ForgeError::Capacity(format!("staged copy src_offset {} exceeds u32", c.src_offset))
        })?;
        let dst_off_u32 = u32::try_from(c.dst_offset).map_err(|_| {
            ForgeError::Capacity(format!("staged copy dst_offset {} exceeds u32", c.dst_offset))
        })?;
        let size_u32 = u32::try_from(c.size).map_err(|_| {
            ForgeError::Capacity(format!("staged copy size {} exceeds u32", c.size))
        })?;
        out.push_buffer_copy(
            staging_buf,
            src_off_u32,
            &dst.buffer,
            dst_off_u32,
            size_u32,
            BarrierMode::None,
        );
    }
    out.append_program_with_first_barrier(base_prog, BarrierMode::DeviceFlush);
    Ok(())
}

/// Execute one [`CollectiveStage`] directly against `MTLStorageModeShared` UMA buffers.
///
/// Uses zero-copy NIC-to-UMA RDMA transfers whenever `(src, dst)` are disjoint and their
/// underlying Metal buffers were pinned in `registered_regions`; falls back cleanly to staged
/// zero-copy UMA slices or the pre-allocated `bounce` buffer for in-place overlapping ranges.
fn execute_collective_stage(
    model: &mut NativeModel,
    stage: &CollectiveStage,
    transport: &dyn CollectiveTransport,
    registered_regions: &HashMap<u32, ExternalRegionGuard>,
    bounce: &mut Vec<u8>,
) -> Result<(), ForgeError> {
    let src_end = stage
        .src_offset
        .checked_add(stage.src_bytes)
        .ok_or_else(|| ForgeError::Contract("collective src range overflow".to_string()))?;
    let dst_end = stage
        .dst_offset
        .checked_add(stage.dst_bytes)
        .ok_or_else(|| ForgeError::Contract("collective dst range overflow".to_string()))?;

    let overlaps = stage.src_allocation_id == stage.dst_allocation_id
        && stage.src_offset < dst_end
        && stage.dst_offset < src_end;

    let dtype = stage.dtype.to_lattice();
    let run_staged = |src: &[u8], dst: &mut [u8]| -> Result<(), ForgeError> {
        let res = match stage.kind {
            CollectiveOpKind::AllReduceSum => transport.all_reduce_sum(dtype, src, dst),
            CollectiveOpKind::ReduceScatterSum => transport.reduce_scatter_sum(dtype, src, dst),
            CollectiveOpKind::AllGather => transport.all_gather(src, dst),
            CollectiveOpKind::AllToAll => transport.all_to_all(src, dst),
        };
        res.map_err(|e| ForgeError::Poisoned(format!("lattice collective {:?} failed: {e}", stage.kind)))
    };

    if overlaps {
        let src_alloc = model.allocation(stage.src_allocation_id).ok_or_else(|| {
            ForgeError::Contract(format!(
                "collective src allocation {} missing",
                stage.src_allocation_id
            ))
        })?;
        let src_all = src_alloc.buffer.as_bytes();
        if src_end > src_all.len() {
            return Err(ForgeError::Contract(format!(
                "collective src [{}..{src_end}) exceeds allocation len {}",
                stage.src_offset,
                src_all.len()
            )));
        }
        bounce.clear();
        bounce.extend_from_slice(&src_all[stage.src_offset..src_end]);

        let dst_alloc = model.allocation_mut(stage.dst_allocation_id).ok_or_else(|| {
            ForgeError::Contract(format!(
                "collective dst allocation {} missing",
                stage.dst_allocation_id
            ))
        })?;
        let dst_all = dst_alloc.buffer.as_bytes_mut();
        if dst_end > dst_all.len() {
            return Err(ForgeError::Contract(format!(
                "collective dst [{}..{dst_end}) exceeds allocation len {}",
                stage.dst_offset,
                dst_all.len()
            )));
        }
        run_staged(bounce.as_slice(), &mut dst_all[stage.dst_offset..dst_end])
    } else {
        // Proven disjoint: either different Metal allocations or non-overlapping ranges within one.
        let (src_ptr, src_len) = {
            let src_alloc = model.allocation(stage.src_allocation_id).ok_or_else(|| {
                ForgeError::Contract(format!(
                    "collective src allocation {} missing",
                    stage.src_allocation_id
                ))
            })?;
            let bytes = src_alloc.buffer.as_bytes();
            if src_end > bytes.len() {
                return Err(ForgeError::Contract(format!(
                    "collective src [{}..{src_end}) exceeds allocation len {}",
                    stage.src_offset,
                    bytes.len()
                )));
            }
            (bytes.as_ptr(), stage.src_bytes)
        };
        let dst_alloc = model.allocation_mut(stage.dst_allocation_id).ok_or_else(|| {
            ForgeError::Contract(format!(
                "collective dst allocation {} missing",
                stage.dst_allocation_id
            ))
        })?;
        let dst_all = dst_alloc.buffer.as_bytes_mut();
        if dst_end > dst_all.len() {
            return Err(ForgeError::Contract(format!(
                "collective dst [{}..{dst_end}) exceeds allocation len {}",
                stage.dst_offset,
                dst_all.len()
            )));
        }
        // SAFETY: `overlaps == false` above guarantees `[src_offset..src_end)` and
        // `[dst_offset..dst_end)` are strictly disjoint UMA byte slices backed by live Metal
        // `MTLStorageModeShared` buffers owned by `model` for the duration of this call.
        let src_slice = unsafe { std::slice::from_raw_parts(src_ptr.add(stage.src_offset), src_len) };
        let dst_slice = &mut dst_all[stage.dst_offset..dst_end];
        let src_reg = registered_regions.get(&stage.src_allocation_id).map(|g| g.region);
        let dst_reg = registered_regions.get(&stage.dst_allocation_id).map(|g| g.region);

        let res = match (stage.kind, src_reg, dst_reg) {
            (CollectiveOpKind::AllReduceSum, Some(sr), _) => unsafe {
                transport.all_reduce_sum_registered_raw(dtype, sr, src_slice, dst_slice)
            },
            (CollectiveOpKind::ReduceScatterSum, Some(sr), _) => unsafe {
                transport.reduce_scatter_sum_registered_raw(dtype, sr, src_slice, dst_slice)
            },
            (CollectiveOpKind::AllGather, Some(sr), Some(dr)) => unsafe {
                transport.all_gather_registered_raw(sr, src_slice, dr, dst_slice)
            },
            (CollectiveOpKind::AllToAll, Some(sr), Some(dr)) => unsafe {
                transport.all_to_all_registered_raw(sr, src_slice, dr, dst_slice)
            },
            _ => return run_staged(src_slice, dst_slice),
        };
        res.map_err(|e| ForgeError::Poisoned(format!("lattice collective {:?} failed: {e}", stage.kind)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conflicting_slab_lease_fence_detects_slot_reuse_while_allowing_ping_pong_and_resident_overlap() {
        let mk_lease = |slab_id: u32, is_resident: bool, slot: Option<usize>| OwnedSlabLease::for_test(
            slab_id,
            slab_id,
            65_536,
            is_resident,
            slot,
            0x8000_0000,
            Some(0x8000_0000),
            65_536,
        );
        let mk_frame = |fence: u64, leases: Vec<OwnedSlabLease>| InflightFrame {
            frame_index: (fence as usize) % COMPLETION_FRAMES,
            fence,
            program_index: 0,
            submitted_at: Instant::now(),
            was_isolated: true,
            was_constrained: false,
            was_exclusive: false,
            extra_gpu_ns: 0,
            extra_wall_ns: 0,
            slab_leases: leases,
        };
        let bind_slot = |slot: usize, slab_idx: usize| ResolvedSlabSlotBinding {
            allocation_id: 20 + slot as u32,
            slot,
            slab_idx,
            byte_length: 65_536,
        };

        let mut inflight = VecDeque::new();
        inflight.push_back(mk_frame(10, vec![mk_lease(2, false, Some(0))]));
        inflight.push_back(mk_frame(11, vec![mk_lease(0, true, None)]));

        // Next frame binds slot 1 -> zero conflict with slot 0 or resident lease.
        assert_eq!(
            conflicting_slab_lease_fence(&inflight, &[bind_slot(1, 3)]),
            None
        );
        // Next frame binds slot 0 (different slab 4) -> must wait on fence 10 before releasing!
        assert_eq!(
            conflicting_slab_lease_fence(&inflight, &[bind_slot(0, 4)]),
            Some(10)
        );
        // Second frame also pinning slot 0 -> returns the maximum conflicting fence.
        inflight.push_back(mk_frame(12, vec![mk_lease(3, false, Some(0))]));
        assert_eq!(
            conflicting_slab_lease_fence(&inflight, &[bind_slot(0, 5)]),
            Some(12)
        );
    }

    #[test]
    fn metal_commit_error_cb_wakes_wait_fence_or_poison_fast_without_signaling_shared_event() {
        let device = superalloy_quench::Device::open(0).expect("Metal 4 device required");
        let event = device.create_shared_event(0).expect("create shared event");
        let poison = PoisonState::new();
        let ctx = Box::new(AsyncErrorContext {
            poison: Arc::clone(&poison),
        });
        let ctx_ptr = (&*ctx as *const AsyncErrorContext) as *mut c_void;
        let ctx_addr = ctx_ptr as usize;
        let waiter = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            metal_commit_error_cb(
                QuenchStatus::Timeout,
                b"MTL4CommandQueueErrorTimeout\0".as_ptr() as *const c_char,
                ctx_addr as *mut c_void,
            );
        });

        let started = Instant::now();
        let err = wait_fence_or_poison(&event, &poison, 1, 10_000)
            .expect_err("poisoned wait must return the Metal async commit error");
        let elapsed = started.elapsed();
        waiter.join().expect("callback thread");

        match err {
            ForgeError::Poisoned(msg) => {
                assert!(
                    msg.contains("MTL4CommandQueueErrorTimeout"),
                    "expected real Metal error in poison message, got {msg:?}"
                );
            }
            other => panic!("expected ForgeError::Poisoned, got {other:?}"),
        }
        assert!(
            elapsed < Duration::from_millis(1_000),
            "wait must wake fast on Metal commit error, took {elapsed:?}"
        );
        assert!(
            event.signaled_value() < 1,
            "metal_commit_error_cb must NEVER signal shared_event, signaled_value={}",
            event.signaled_value()
        );
        assert_eq!(event.signaled_value(), 0);
    }

    #[test]
    fn wait_fence_recoverable_timeout_does_not_poison_and_recovers_after_late_signal() {
        let device = superalloy_quench::Device::open(0).expect("Metal 4 device required");
        let event = device.create_shared_event(0).expect("create shared event");
        let poison = PoisonState::new();

        // Host deadline expires before the GPU signals fence 1 -> recoverable TimedOut, NOT poisoned.
        let first = wait_fence_recoverable(&event, &poison, 1, 50)
            .expect("host deadline expiry without Metal error must not error/poison");
        assert_eq!(first, FenceWaitOutcome::TimedOut);
        assert!(
            !poison.is_poisoned(),
            "pure host timeout must NOT permanently poison the executor"
        );

        // GPU completes shortly afterward and signals fence 1 -> subsequent wait succeeds cleanly.
        event.signal(1).expect("signal shared event");
        let second = wait_fence_recoverable(&event, &poison, 1, 500)
            .expect("late-signaled fence must complete cleanly");
        assert_eq!(second, FenceWaitOutcome::Signaled);
        assert!(!poison.is_poisoned());
    }

    #[test]
    fn wait_fence_recoverable_still_poisons_fast_on_metal_commit_error() {
        let device = superalloy_quench::Device::open(0).expect("Metal 4 device required");
        let event = device.create_shared_event(0).expect("create shared event");
        let poison = PoisonState::new();
        let ctx = Box::new(AsyncErrorContext {
            poison: Arc::clone(&poison),
        });
        let ctx_addr = ((&*ctx as *const AsyncErrorContext) as *mut c_void) as usize;
        let waiter = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            metal_commit_error_cb(
                QuenchStatus::Timeout,
                b"MTL4CommandQueueErrorTimeout\0".as_ptr() as *const c_char,
                ctx_addr as *mut c_void,
            );
        });

        let err = wait_fence_recoverable(&event, &poison, 1, 5_000)
            .expect_err("real Metal async commit error must still poison and return Err");
        waiter.join().expect("callback thread");
        assert!(poison.is_poisoned());
        assert!(matches!(err, ForgeError::Poisoned(_)));
        assert_eq!(event.signaled_value(), 0);
    }

    #[test]
    fn wait_fence_or_poison_still_poisons_on_host_timeout() {
        let device = superalloy_quench::Device::open(0).expect("Metal 4 device required");
        let event = device.create_shared_event(0).expect("create shared event");
        let poison = PoisonState::new();

        let err = wait_fence_or_poison(&event, &poison, 1, 50)
            .expect_err("wait_fence_or_poison must still fail closed on timeout");
        assert!(poison.is_poisoned());
        assert!(matches!(err, ForgeError::Poisoned(_)));
        assert_eq!(event.signaled_value(), 0);
    }
}
