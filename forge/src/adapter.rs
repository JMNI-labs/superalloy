//! Recipe-free Metal 4 dynamic weight-patching adapter controller (`AdapterController`).
//!
//! Dynamic weight-patching adapter core design (`AdapterInfo`, `AdapterBaseSpan`,
//! `PatchBegin` / `PatchAccumulate` / `PatchCommit`, selective dirty-span restore, and
//! zero-idle-VRAM transient staging) inspired by Luke Alonso (`@lukealonso`) and NVIDIA
//! Hyperflare (`NVIDIA/hyperflare-inference#1676`, `#1695`, Apache-2.0), adapted natively for
//! Apple Silicon Metal 4 symbolic `(AllocationId, byte_offset)` rebasing and `F_NOCACHE`
//! direct-I/O restore.
//!
//! Strictly ZERO Python, ZERO `MTL4Compiler`, ZERO model-family names, ZERO env-var toggles,
//! ZERO `unsafe` blocks, and **`0 B` idle adapter VRAM** between switches.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use superalloy_flux::align_up;
use superalloy_ingot::proto::{Allocation, Initializer, ProgramKind, StorageClass, ValueSource};
use superalloy_ingot::{compute_base_span_metadata_commitment, IngotContainer, PreparedContract};
use superalloy_quench::{Archive, ArgBinding, BarrierMode, Buffer, Device, Pipeline, Program};

use crate::error::ForgeError;
use crate::model::{NativeModel, DEFAULT_OPS_PER_CB_SPLIT};
use crate::program_format::{SerializedProgram, SerializedProgramBundle, SymbolicArg, SymbolicOp};

/// One contiguous byte span inside a base model allocation that has been mutated by an adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DirtySpan {
    pub base_allocation_id: u32,
    pub byte_offset: u64,
    pub byte_length: u64,
}

/// Merge overlapping or contiguous [`DirtySpan`]s per `base_allocation_id` into minimal sorted
/// disjoint spans so selective restore touches each mutated byte at most once.
pub fn merge_dirty_spans(spans: impl IntoIterator<Item = DirtySpan>) -> Vec<DirtySpan> {
    let mut raw: Vec<DirtySpan> = spans.into_iter().filter(|s| s.byte_length > 0).collect();
    raw.sort_unstable_by(|a, b| {
        a.base_allocation_id
            .cmp(&b.base_allocation_id)
            .then_with(|| a.byte_offset.cmp(&b.byte_offset))
            .then_with(|| a.byte_length.cmp(&b.byte_length))
    });

    let mut merged: Vec<DirtySpan> = Vec::with_capacity(raw.len());
    for span in raw {
        let span_end = span.byte_offset.saturating_add(span.byte_length);
        if let Some(last) = merged.last_mut() {
            let last_end = last.byte_offset.saturating_add(last.byte_length);
            if last.base_allocation_id == span.base_allocation_id && span.byte_offset <= last_end {
                let new_end = last_end.max(span_end);
                last.byte_length = new_end.saturating_sub(last.byte_offset);
                continue;
            }
        }
        merged.push(span);
    }
    merged
}

/// Restore only `[byte_offset, byte_offset + dst.len())` of `alloc` from an authenticated
/// [`IngotContainer`] via `F_NOCACHE` direct `pread`, zeroing any uncovered gaps without
/// reading untouched weight spans or allocating intermediate copies.
pub fn restore_span_from_ingot_container(
    alloc: &Allocation,
    initializers: &[Initializer],
    container: &IngotContainer,
    byte_offset: u64,
    dst: &mut [u8],
) -> Result<(), ForgeError> {
    let len = dst.len() as u64;
    let span_end = byte_offset.checked_add(len).ok_or_else(|| {
        ForgeError::InvalidRequest("adapter restore span offset + length overflows u64".to_string())
    })?;
    if span_end > alloc.nbytes {
        return Err(ForgeError::InvalidRequest(format!(
            "adapter restore span [{byte_offset}, {span_end}) exceeds allocation `{}` (id={}) size {}",
            alloc.name, alloc.id, alloc.nbytes
        )));
    }
    // Zero-fill first so omitted initializer regions stay deterministically zeroed.
    dst.fill(0);
    if dst.is_empty() {
        return Ok(());
    }

    let mut matching: Vec<&Initializer> = initializers
        .iter()
        .filter(|i| i.allocation_id == alloc.id)
        .collect();
    matching.sort_unstable_by_key(|i| i.destination_offset);

    for init in matching {
        let slice = init
            .source
            .as_ref()
            .and_then(|u| u.slice.as_ref())
            .ok_or_else(|| {
                ForgeError::Contract(format!(
                    "base initializer on allocation `{}` missing PayloadSlice",
                    alloc.name
                ))
            })?;
        let pid: [u8; 32] = slice.payload_id.as_slice().try_into().map_err(|_| {
            ForgeError::Contract(format!(
                "base initializer on allocation `{}` has invalid payload_id length {}",
                alloc.name,
                slice.payload_id.len()
            ))
        })?;
        let init_start = init.destination_offset;
        let init_end = init_start.checked_add(slice.nbytes).ok_or_else(|| {
            ForgeError::Contract(format!(
                "base initializer on allocation `{}` destination overflow",
                alloc.name
            ))
        })?;
        let ov_start = init_start.max(byte_offset);
        let ov_end = init_end.min(span_end);
        if ov_start < ov_end {
            let dst_off = usize::try_from(ov_start - byte_offset).map_err(|_| {
                ForgeError::InvalidRequest("adapter restore dst offset overflow".to_string())
            })?;
            let ov_len = usize::try_from(ov_end - ov_start).map_err(|_| {
                ForgeError::InvalidRequest("adapter restore overlap len overflow".to_string())
            })?;
            let src_off = slice
                .offset
                .checked_add(ov_start - init_start)
                .ok_or_else(|| {
                    ForgeError::Contract("base initializer source offset overflow".to_string())
                })?;
            container.read_payload_slice_into(
                &pid,
                src_off,
                &mut dst[dst_off..dst_off + ov_len],
            )?;
        }
    }
    Ok(())
}

/// Zero-copy streaming payload source for populating an adapter core's transient local
/// Metal 4 UMA buffers without requiring callers to heap-duplicate adapter weights.
///
/// Production callers pass `&IngotContainer`, which streams weights directly from disk via
/// `F_NOCACHE` direct `pread` straight into the transient UMA buffer. Tests and synthetic
/// callers can pass `&HashMap<u32, Vec<u8>>` or `&HashMap<u32, &[u8]>`.
pub trait AdapterPayloadSource {
    /// Populate `dst` (already zero-initialized, length `>= alloc.nbytes`) for adapter local
    /// allocation `alloc`, using `initializers` when reading from an authenticated container.
    fn populate_allocation(
        &self,
        alloc: &Allocation,
        initializers: &[Initializer],
        dst: &mut [u8],
    ) -> Result<(), ForgeError>;
}

impl AdapterPayloadSource for IngotContainer {
    fn populate_allocation(
        &self,
        alloc: &Allocation,
        initializers: &[Initializer],
        dst: &mut [u8],
    ) -> Result<(), ForgeError> {
        let nbytes = usize::try_from(alloc.nbytes).map_err(|_| {
            ForgeError::Capacity(format!(
                "adapter allocation `{}` (id={}) nbytes {} exceeds usize",
                alloc.name, alloc.id, alloc.nbytes
            ))
        })?;
        if nbytes > dst.len() {
            return Err(ForgeError::Contract(format!(
                "adapter allocation `{}` (id={}) nbytes {} exceeds destination buffer len {}",
                alloc.name,
                alloc.id,
                nbytes,
                dst.len()
            )));
        }
        restore_span_from_ingot_container(alloc, initializers, self, 0, &mut dst[..nbytes])
    }
}

impl AdapterPayloadSource for HashMap<u32, Vec<u8>> {
    fn populate_allocation(
        &self,
        alloc: &Allocation,
        _initializers: &[Initializer],
        dst: &mut [u8],
    ) -> Result<(), ForgeError> {
        if let Some(weights) = self.get(&alloc.id) {
            if weights.len() > dst.len() {
                return Err(ForgeError::Contract(format!(
                    "adapter weights for alloc `{}` (id={}, {} B) exceed buffer len {} B",
                    alloc.name,
                    alloc.id,
                    weights.len(),
                    dst.len()
                )));
            }
            dst[..weights.len()].copy_from_slice(weights);
        }
        Ok(())
    }
}

impl AdapterPayloadSource for HashMap<u32, &[u8]> {
    fn populate_allocation(
        &self,
        alloc: &Allocation,
        _initializers: &[Initializer],
        dst: &mut [u8],
    ) -> Result<(), ForgeError> {
        if let Some(weights) = self.get(&alloc.id) {
            if weights.len() > dst.len() {
                return Err(ForgeError::Contract(format!(
                    "adapter weights for alloc `{}` (id={}, {} B) exceed buffer len {} B",
                    alloc.name,
                    alloc.id,
                    weights.len(),
                    dst.len()
                )));
            }
            dst[..weights.len()].copy_from_slice(weights);
        }
        Ok(())
    }
}

/// Exclusive mutable base-model host trait enabling the recipe-free [`AdapterController`] to
/// patch and restore live base weight buffers with static `&mut` quiescence guarantees.
///
/// Implementors MUST ensure that holding `&mut self` proves no concurrent GPU inference
/// command buffers or CPU readers are accessing the base weight buffers.
pub trait AdapterTargetHost {
    /// Metal 4 device owning the live base weight buffers.
    fn device(&self) -> &Device;
    /// Validated base model contract (identity, allocations, initializers, relocations).
    fn base_contract(&self) -> &PreparedContract;
    /// Shared view of live base Metal 4 buffer for signed `Allocation.id` (used when encoding
    /// GPU patch commands and residency sets under an exclusive `&mut self` borrow).
    fn base_buffer(&self, alloc_id: u32) -> Option<&Buffer>;
    /// Exclusive mutable view of live base Metal 4 buffer for signed `Allocation.id`.
    fn base_buffer_mut(&mut self, alloc_id: u32) -> Option<&mut Buffer>;
    /// Verify that live base allocation `alloc_id` is backed by a writable Metal shared buffer
    /// (NOT a read-only `PROT_READ | MAP_SHARED` `zero_copy_mmap`) before any CPU restore or GPU
    /// patch dispatch runs.
    ///
    /// `PROT_READ | MAP_SHARED` zero-copy mmaps cannot be CPU-restored or GPU-patched without
    /// SIGSEGV or corrupting the signed ingot file.
    fn ensure_base_buffer_writable(&self, alloc_id: u32) -> Result<(), ForgeError> {
        let _ = alloc_id;
        Ok(())
    }
    /// Restore `[byte_offset, byte_offset + byte_length)` of `alloc_id` directly into the
    /// host's exclusive base weight buffer from the authenticated base weight source
    /// (e.g., `F_NOCACHE` `IngotContainer`).
    fn restore_base_span(
        &mut self,
        alloc_id: u32,
        byte_offset: u64,
        byte_length: u64,
    ) -> Result<(), ForgeError>;
}

fn validate_adapter_buffer_range(
    base_spans_by_alloc: &HashMap<u32, Vec<(u64, u64)>>,
    alloc_id: u32,
    byte_offset: u64,
    access_len: u64,
    buf_len: u64,
    context: &str,
) -> Result<(), ForgeError> {
    if access_len == 0 {
        if byte_offset > buf_len {
            return Err(ForgeError::Contract(format!(
                "{context}: offset {byte_offset} exceeds buffer len {buf_len} for alloc {alloc_id}"
            )));
        }
    } else {
        let end = byte_offset.checked_add(access_len).ok_or_else(|| {
            ForgeError::Contract(format!(
                "{context}: range overflow for alloc {alloc_id} at offset {byte_offset} len {access_len}"
            ))
        })?;
        if byte_offset >= buf_len || end > buf_len {
            return Err(ForgeError::Contract(format!(
                "{context}: range [{byte_offset}, {end}) exceeds buffer len {buf_len} for alloc {alloc_id}"
            )));
        }
    }
    if let Some(spans) = base_spans_by_alloc.get(&alloc_id) {
        let check_len = access_len.max(1);
        let end = byte_offset.checked_add(check_len).ok_or_else(|| {
            ForgeError::Contract(format!(
                "{context}: base span range overflow for alloc {alloc_id}"
            ))
        })?;
        let confined = spans
            .iter()
            .any(|&(s_start, s_end)| byte_offset >= s_start && end <= s_end);
        if !confined {
            return Err(ForgeError::Contract(format!(
                "{context}: base allocation {alloc_id} access [{byte_offset}, {end}) falls outside declared adapter_base_spans"
            )));
        }
    }
    Ok(())
}

fn validate_indirect_dispatch_offset(
    base_spans_by_alloc: &HashMap<u32, Vec<(u64, u64)>>,
    alloc_id: u32,
    indirect_offset: u64,
    buf_len: u64,
    context: &str,
) -> Result<(), ForgeError> {
    if (indirect_offset % 4) != 0 {
        return Err(ForgeError::Contract(format!(
            "{context}: indirect_offset {indirect_offset} must be 4-byte aligned"
        )));
    }
    // Metal MTLDispatchThreadgroupsIndirectArguments = 3 x u32 = 12 bytes.
    validate_adapter_buffer_range(
        base_spans_by_alloc,
        alloc_id,
        indirect_offset,
        12,
        buf_len,
        context,
    )
}

/// Ready-to-use [`AdapterTargetHost`] wrapping an exclusive `&mut NativeModel` and its
/// authenticated base [`IngotContainer`] for `F_NOCACHE` selective dirty-span restore.
///
/// Requiring `&'a mut NativeModel` statically guarantees via Rust's borrow checker that no
/// concurrent inference command buffers or shared readers can access `model` while its base
/// weight buffers are being restored or patched. When serving via [`crate::ProgramExecutor`],
/// prefer [`crate::ProgramExecutor::apply_adapter_cohort`] which additionally verifies
/// `is_strictly_idle()` before mutating base weights.
pub struct NativeModelAdapterHost<'a> {
    model: &'a mut NativeModel,
    container: &'a IngotContainer,
}

impl<'a> NativeModelAdapterHost<'a> {
    pub fn new(model: &'a mut NativeModel, container: &'a IngotContainer) -> Self {
        Self { model, container }
    }
}

impl AdapterTargetHost for NativeModelAdapterHost<'_> {
    fn device(&self) -> &Device {
        &self.model.device
    }

    fn base_contract(&self) -> &PreparedContract {
        self.model.contract()
    }

    fn base_buffer(&self, alloc_id: u32) -> Option<&Buffer> {
        self.model.buffer(alloc_id)
    }

    fn base_buffer_mut(&mut self, alloc_id: u32) -> Option<&mut Buffer> {
        self.model.buffer_mut(alloc_id)
    }

    fn ensure_base_buffer_writable(&self, alloc_id: u32) -> Result<(), ForgeError> {
        self.model.ensure_buffer_writable(alloc_id)
    }

    fn restore_base_span(
        &mut self,
        alloc_id: u32,
        byte_offset: u64,
        byte_length: u64,
    ) -> Result<(), ForgeError> {
        self.model
            .restore_base_span_from_container(self.container, alloc_id, byte_offset, byte_length)
    }
}

/// Verify that `adapter` is cryptographically and structurally compatible with `base` with
/// **zero base-weight disk I/O**.
///
/// Checks:
/// 1. `adapter.validate()` passes all adapter-core structural invariants.
/// 2. `adapter.base_model_identity == base.serving.identity`.
/// 3. Every `AdapterBaseSpan` fits inside its base allocation, does NOT overlap any 8-byte
///    `TypedRelocation` slot, and matches `compute_base_span_metadata_commitment(base, ...)`
///    byte-for-byte.
pub fn verify_adapter_compatibility(
    base: &PreparedContract,
    adapter: &PreparedContract,
) -> Result<(), ForgeError> {
    adapter.validate()?;
    let info = adapter.serving.adapter.as_ref().ok_or_else(|| {
        ForgeError::Contract(format!(
            "contract `{}` is not a dynamic weight-patching adapter core",
            adapter.serving.identity
        ))
    })?;
    if info.base_model_identity != base.serving.identity {
        return Err(ForgeError::Contract(format!(
            "adapter `{}` targets base_model_identity `{}` which does not match loaded base `{}`",
            info.adapter_name, info.base_model_identity, base.serving.identity
        )));
    }
    for (idx, span) in adapter.serving.adapter_base_spans.iter().enumerate() {
        let expected = compute_base_span_metadata_commitment(
            base,
            span.base_allocation_id,
            span.byte_offset,
            span.byte_length,
        )?;
        if span.base_payload_sha256.as_slice() != expected.as_slice() {
            return Err(ForgeError::Contract(format!(
                "adapter `{}` span[{idx}] on base_allocation_id {} [{}, {}) commitment mismatch: adapter expects {}, base has {}",
                info.adapter_name,
                span.base_allocation_id,
                span.byte_offset,
                span.byte_offset + span.byte_length,
                hex::encode(&span.base_payload_sha256),
                hex::encode(expected)
            )));
        }
    }
    Ok(())
}

/// One scheduled graph invocation produced by [`plan_cohort_execution`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedPatchStep {
    pub adapter_index: usize,
    pub graph_name: String,
    pub kind: ProgramKind,
    pub patch_target: String,
}

/// Plan the deterministic **inverted per-target staged execution** sequence across a cohort of
/// adapters:
///
/// - For each unique non-empty `patch_target` (in first-seen order across `contracts`):
///   1. Run `PatchBegin` **once** (using the first touching adapter declaring it).
///   2. Run `PatchAccumulate` for **every** adapter in the cohort targeting `patch_target`.
///   3. Run `PatchCommit` **once** (using the first touching adapter declaring it).
/// - For ungrouped graphs (`patch_target.is_empty()`), run each adapter's ungrouped
///   `PatchBegin`, `PatchAccumulate`, and `PatchCommit` graphs in cohort order.
///
/// Returns `(ordered_steps, targets_patched)`.
pub fn plan_cohort_execution(
    contracts: &[&PreparedContract],
) -> Result<(Vec<PlannedPatchStep>, usize), ForgeError> {
    let mut target_order: Vec<String> = Vec::new();
    let mut seen_targets: HashSet<String> = HashSet::new();

    for c in contracts {
        for g in &c.serving.graphs {
            if !g.patch_target.is_empty() && seen_targets.insert(g.patch_target.clone()) {
                target_order.push(g.patch_target.clone());
            }
        }
    }

    let mut steps: Vec<PlannedPatchStep> = Vec::new();
    let mut targets_patched: usize = 0;

    // 1. Grouped staged targets: Begin ONCE -> Accumulate ALL -> Commit ONCE per target.
    for target in &target_order {
        let mut begin_scheduled = false;
        for (adapter_idx, c) in contracts.iter().enumerate() {
            if begin_scheduled {
                break;
            }
            for g in &c.serving.graphs {
                if g.patch_target == *target
                    && ProgramKind::try_from(g.kind) == Ok(ProgramKind::PatchBegin)
                {
                    steps.push(PlannedPatchStep {
                        adapter_index: adapter_idx,
                        graph_name: g.name.clone(),
                        kind: ProgramKind::PatchBegin,
                        patch_target: target.clone(),
                    });
                    begin_scheduled = true;
                    break;
                }
            }
        }

        for (adapter_idx, c) in contracts.iter().enumerate() {
            for g in &c.serving.graphs {
                if g.patch_target == *target
                    && ProgramKind::try_from(g.kind) == Ok(ProgramKind::PatchAccumulate)
                {
                    steps.push(PlannedPatchStep {
                        adapter_index: adapter_idx,
                        graph_name: g.name.clone(),
                        kind: ProgramKind::PatchAccumulate,
                        patch_target: target.clone(),
                    });
                }
            }
        }

        let mut commit_scheduled = false;
        for (adapter_idx, c) in contracts.iter().enumerate() {
            if commit_scheduled {
                break;
            }
            for g in &c.serving.graphs {
                if g.patch_target == *target
                    && ProgramKind::try_from(g.kind) == Ok(ProgramKind::PatchCommit)
                {
                    steps.push(PlannedPatchStep {
                        adapter_index: adapter_idx,
                        graph_name: g.name.clone(),
                        kind: ProgramKind::PatchCommit,
                        patch_target: target.clone(),
                    });
                    commit_scheduled = true;
                    break;
                }
            }
        }

        targets_patched += 1;
    }

    // 2. Ungrouped (`patch_target.is_empty()`) graphs per adapter in Begin -> Accumulate -> Commit order.
    for (adapter_idx, c) in contracts.iter().enumerate() {
        let mut had_ungrouped = false;
        for want_kind in [
            ProgramKind::PatchBegin,
            ProgramKind::PatchAccumulate,
            ProgramKind::PatchCommit,
        ] {
            for g in &c.serving.graphs {
                if g.patch_target.is_empty() && ProgramKind::try_from(g.kind) == Ok(want_kind) {
                    steps.push(PlannedPatchStep {
                        adapter_index: adapter_idx,
                        graph_name: g.name.clone(),
                        kind: want_kind,
                        patch_target: String::new(),
                    });
                    had_ungrouped = true;
                }
            }
        }
        if had_ungrouped {
            targets_patched += 1;
        }
    }

    Ok((steps, targets_patched))
}

/// Borrowed verified adapter input for one member of a cohort passed to
/// [`AdapterController::apply_cohort`].
pub struct LoadedAdapterInput<'a> {
    pub contract: &'a PreparedContract,
    pub archive_path: &'a Path,
    pub program_bundle: &'a SerializedProgramBundle,
    /// Streaming payload source (`&IngotContainer` for zero-copy `F_NOCACHE` disk streaming,
    /// or `&HashMap<u32, Vec<u8>>` / `&HashMap<u32, &[u8]>` for in-memory fixtures).
    pub payload_source: &'a dyn AdapterPayloadSource,
    pub scale_override: Option<f32>,
}

/// Telemetry returned by [`AdapterController::apply_cohort`] and [`AdapterController::restore_all`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AdapterSwitchReport {
    pub adapters_applied: usize,
    pub dirty_spans_restored: usize,
    pub dirty_bytes_restored: u64,
    pub targets_patched: usize,
    pub peak_transient_bytes: u64,
    pub elapsed_ms: f64,
}

/// Recipe-free dynamic weight-patching controller maintaining only the minimal list of
/// currently-mutated base weight [`DirtySpan`]s (`0 B` idle GPU VRAM!) and a permanent
/// fail-closed poison latch if an in-flight GPU patch fence ever fails or times out.
#[derive(Debug, Default)]
pub struct AdapterController {
    dirty_spans: Vec<DirtySpan>,
    active_adapter_names: Vec<String>,
    poisoned: bool,
    poison_reason: Option<String>,
}

impl AdapterController {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn dirty_spans(&self) -> &[DirtySpan] {
        &self.dirty_spans
    }

    #[inline]
    pub fn active_adapter_names(&self) -> &[String] {
        &self.active_adapter_names
    }

    #[inline]
    pub fn has_active_adapters(&self) -> bool {
        !self.dirty_spans.is_empty()
    }

    /// Returns `true` if a prior GPU patch submission/fence failed or timed out, permanently
    /// poisoning this controller against further patching or restore calls.
    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Diagnostic reason for a permanent poison state, if poisoned.
    #[inline]
    pub fn poison_reason(&self) -> Option<&str> {
        self.poison_reason.as_deref()
    }

    /// Permanently poison this controller (mirrors [`crate::ProgramExecutor::inject_fault`]).
    pub fn inject_fault(&mut self, reason: impl Into<String>) {
        self.poisoned = true;
        if self.poison_reason.is_none() {
            self.poison_reason = Some(reason.into());
        }
    }

    fn ensure_not_poisoned(&self) -> Result<(), ForgeError> {
        if self.poisoned {
            return Err(ForgeError::Poisoned(format!(
                "AdapterController is permanently poisoned and cannot patch or restore base weights: {}",
                self.poison_reason
                    .as_deref()
                    .unwrap_or("unconfirmed GPU patch fence")
            )));
        }
        Ok(())
    }

    /// Restore every dirty base weight span and unload all active adapters (`0 B` transient VRAM).
    pub fn restore_all<H: AdapterTargetHost + ?Sized>(
        &mut self,
        host: &mut H,
    ) -> Result<AdapterSwitchReport, ForgeError> {
        self.apply_cohort(host, &[])
    }

    /// Switch the base model hosted by `host` to `cohort` (or unload all adapters when
    /// `cohort` is empty):
    ///
    /// 0. **Fail-closed poison check:** rejects any call immediately if a prior GPU patch
    ///    submission/fence timed out or faulted.
    /// 1. **Fail-closed pre-validation:** validates every adapter in `cohort` against
    ///    `host.base_contract()` and `host.base_buffer(...)` BEFORE mutating any base weight.
    /// 2. **Selective dirty-span restore:** restores ONLY `self.dirty_spans` via
    ///    `host.restore_base_span(...)` under exclusive `&mut H` access and clears
    ///    `self.dirty_spans`. If `cohort.is_empty()`, returns immediately with `0 B` transient
    ///    VRAM and bit-exact base weights.
    /// 3. **Transient ephemeral patch execution (`0 B` idle VRAM):** allocates one cohort-shared
    ///    staging buffer (`max(staging_nbytes)`), streams each adapter's local weight allocations
    ///    directly via [`AdapterPayloadSource`], loads transient `Archive`/`Pipeline`s and
    ///    `ADAPTER_SCALE` uniforms, runs inverted per-target staged `PatchBegin` -> N x
    ///    `PatchAccumulate` -> `PatchCommit`, waits on `MTLSharedEvent`, records the new merged
    ///    `self.dirty_spans`, and drops every transient GPU object before returning.
    ///    If GPU submission or fence wait fails/times out, marks the controller permanently
    ///    poisoned and intentionally retains (`std::mem::forget`) all in-flight GPU resources so
    ///    Metal can never suffer a use-after-free while the command buffer may still be running.
    pub fn apply_cohort<H: AdapterTargetHost + ?Sized>(
        &mut self,
        host: &mut H,
        cohort: &[LoadedAdapterInput<'_>],
    ) -> Result<AdapterSwitchReport, ForgeError> {
        self.ensure_not_poisoned()?;
        let t0 = Instant::now();

        // 0. Fail-closed validation of the entire cohort BEFORE mutating any base weight!
        let mut resolved_scales: Vec<f32> = Vec::with_capacity(cohort.len());
        let mut adapter_names: Vec<String> = Vec::with_capacity(cohort.len());
        let mut contract_refs: Vec<&PreparedContract> = Vec::with_capacity(cohort.len());
        let mut max_staging_nbytes: u64 = 0;

        {
            let base_contract = host.base_contract();
            for input in cohort {
                verify_adapter_compatibility(base_contract, input.contract)?;
                input.program_bundle.validate().map_err(ForgeError::Contract)?;
                let info = input
                    .contract
                    .serving
                    .adapter
                    .as_ref()
                    .expect("verified adapter info");
                let scale = input.scale_override.unwrap_or_else(|| {
                    if info.default_scale == 0.0 {
                        1.0
                    } else {
                        info.default_scale
                    }
                });
                if !scale.is_finite() {
                    return Err(ForgeError::InvalidRequest(format!(
                        "adapter `{}` scale must be finite (got {scale})",
                        info.adapter_name
                    )));
                }
                for span in &input.contract.serving.adapter_base_spans {
                    // Fail closed BEFORE any restore or GPU dispatch if the target base buffer is
                    // backed by a read-only `PROT_READ | MAP_SHARED` zero_copy_mmap.
                    host.ensure_base_buffer_writable(span.base_allocation_id)?;
                    let base_buf = host.base_buffer(span.base_allocation_id).ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "adapter `{}` references base_allocation_id {} not resident in host",
                            info.adapter_name, span.base_allocation_id
                        ))
                    })?;
                    let span_end = span.byte_offset.checked_add(span.byte_length).ok_or_else(|| {
                        ForgeError::Contract("adapter span overflow".to_string())
                    })?;
                    if span_end > base_buf.len() as u64 {
                        return Err(ForgeError::Contract(format!(
                            "adapter `{}` span [{}, {span_end}) exceeds live base buffer len {}",
                            info.adapter_name,
                            span.byte_offset,
                            base_buf.len()
                        )));
                    }
                }
                let prog_names: HashSet<&str> = input
                    .program_bundle
                    .programs
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect();
                for g in &input.contract.serving.graphs {
                    if !prog_names.contains(g.name.as_str()) {
                        return Err(ForgeError::Contract(format!(
                            "adapter `{}` graph `{}` missing from SerializedProgramBundle",
                            info.adapter_name, g.name
                        )));
                    }
                }
                max_staging_nbytes = max_staging_nbytes.max(info.staging_nbytes);
                resolved_scales.push(scale);
                adapter_names.push(info.adapter_name.clone());
                contract_refs.push(input.contract);
            }
        }

        let (planned_steps, targets_patched) = plan_cohort_execution(&contract_refs)?;

        // 1. Selective dirty-span restore of ONLY previously mutated base spans under `&mut H`.
        let mut dirty_spans_restored = 0usize;
        let mut dirty_bytes_restored = 0u64;
        for span in &self.dirty_spans {
            host.ensure_base_buffer_writable(span.base_allocation_id)?;
            {
                let base_buf = host.base_buffer_mut(span.base_allocation_id).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "cannot restore dirty span on missing base allocation {}",
                        span.base_allocation_id
                    ))
                })?;
                let start = usize::try_from(span.byte_offset).map_err(|_| {
                    ForgeError::InvalidRequest("dirty span byte_offset exceeds usize".to_string())
                })?;
                let len = usize::try_from(span.byte_length).map_err(|_| {
                    ForgeError::InvalidRequest("dirty span byte_length exceeds usize".to_string())
                })?;
                let end = start.checked_add(len).ok_or_else(|| {
                    ForgeError::InvalidRequest("dirty span range overflow".to_string())
                })?;
                if end > base_buf.len() {
                    return Err(ForgeError::Contract(format!(
                        "dirty span [{start}, {end}) exceeds live base buffer len {}",
                        base_buf.len()
                    )));
                }
            }
            host.restore_base_span(span.base_allocation_id, span.byte_offset, span.byte_length)?;
            dirty_spans_restored += 1;
            dirty_bytes_restored = dirty_bytes_restored.saturating_add(span.byte_length);
        }
        self.dirty_spans.clear();
        self.active_adapter_names.clear();

        if cohort.is_empty() {
            return Ok(AdapterSwitchReport {
                adapters_applied: 0,
                dirty_spans_restored,
                dirty_bytes_restored,
                targets_patched: 0,
                peak_transient_bytes: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            });
        }

        // 2. Transient ephemeral patch execution (EVERY Metal resource allocated inside this
        //    scope is deterministically dropped on success -> 0 B idle VRAM; on unconfirmed GPU
        //    completion/fence error, all in-flight Metal resources are intentionally retained and
        //    the controller is permanently poisoned to prevent Metal use-after-free!).
        let new_dirty_spans = merge_dirty_spans(cohort.iter().flat_map(|input| {
            input
                .contract
                .serving
                .adapter_base_spans
                .iter()
                .map(|s| DirtySpan {
                    base_allocation_id: s.base_allocation_id,
                    byte_offset: s.byte_offset,
                    byte_length: s.byte_length,
                })
        }));

        let peak_transient_bytes = {
            let device = host.device();
            let mut peak_bytes = 0u64;

            let staging_buf: Option<Buffer> = if max_staging_nbytes > 0 {
                let len = align_up(
                    usize::try_from(max_staging_nbytes).map_err(|_| {
                        ForgeError::Capacity("adapter staging_nbytes exceeds usize".to_string())
                    })?,
                    256,
                );
                let mut buf = device.alloc_buffer(len)?;
                buf.as_bytes_mut().fill(0);
                peak_bytes = peak_bytes.saturating_add(buf.allocated_size());
                Some(buf)
            } else {
                None
            };

            struct TransientAdapterState {
                _archive: Option<Archive>,
                pipelines: Vec<Pipeline>,
                pipeline_base_idx: u32,
                local_buffers: HashMap<u32, Buffer>,
                base_spans_by_alloc: HashMap<u32, Vec<(u64, u64)>>,
                staging_alloc_id: u32,
            }

            let mut states: Vec<TransientAdapterState> = Vec::with_capacity(cohort.len());
            let mut next_pipeline_idx = 0u32;

            for (idx, input) in cohort.iter().enumerate() {
                let info = input
                    .contract
                    .serving
                    .adapter
                    .as_ref()
                    .expect("verified adapter info");
                let mut base_spans_by_alloc: HashMap<u32, Vec<(u64, u64)>> = HashMap::new();
                for s in &input.contract.serving.adapter_base_spans {
                    let end = s.byte_offset.checked_add(s.byte_length).ok_or_else(|| {
                        ForgeError::Contract("adapter_base_span range overflow".to_string())
                    })?;
                    base_spans_by_alloc
                        .entry(s.base_allocation_id)
                        .or_default()
                        .push((s.byte_offset, end));
                }

                let (archive_opt, pipelines) = if input.program_bundle.pipelines.is_empty() {
                    (None, Vec::new())
                } else {
                    let archive = device.open_archive(input.archive_path)?;
                    let mut psos = Vec::with_capacity(input.program_bundle.pipelines.len());
                    for spec in &input.program_bundle.pipelines {
                        psos.push(archive.load_pipeline(
                            &spec.fn_name,
                            &spec.archive_label,
                            spec.req_threads_x,
                            spec.support_icb,
                        )?);
                    }
                    (Some(archive), psos)
                };

                let pipeline_base_idx = next_pipeline_idx;
                next_pipeline_idx = next_pipeline_idx
                    .checked_add(pipelines.len() as u32)
                    .ok_or_else(|| {
                        ForgeError::Capacity("adapter cohort pipeline count overflow".to_string())
                    })?;

                let mut local_buffers: HashMap<u32, Buffer> = HashMap::new();
                for alloc in &input.contract.allocations {
                    let class = StorageClass::try_from(alloc.storage_class).map_err(|_| {
                        ForgeError::Contract(format!(
                            "adapter `{}` unknown storage_class {}",
                            info.adapter_name, alloc.storage_class
                        ))
                    })?;
                    if class == StorageClass::Transient {
                        continue;
                    }
                    if base_spans_by_alloc.contains_key(&alloc.id)
                        || (info.staging_allocation_id != 0
                            && alloc.id == info.staging_allocation_id)
                    {
                        continue;
                    }
                    let align = (alloc.alignment as usize).max(256);
                    let alloc_len = align_up(alloc.nbytes.max(1) as usize, align);
                    let mut buf = device.alloc_buffer(alloc_len)?;
                    buf.as_bytes_mut().fill(0);
                    input.payload_source.populate_allocation(
                        alloc,
                        &input.contract.initializers,
                        buf.as_bytes_mut(),
                    )?;
                    peak_bytes = peak_bytes.saturating_add(buf.allocated_size());
                    local_buffers.insert(alloc.id, buf);
                }

                // Populate scalar f32 ValueSource::AdapterScale uniforms and fail closed on any
                // unsupported input ValueSource declared in an adapter patch graph.
                let scale_bytes = resolved_scales[idx].to_le_bytes();
                for g in &input.contract.serving.graphs {
                    for inp in &g.inputs {
                        match ValueSource::try_from(inp.source) {
                            Ok(ValueSource::AdapterScale) => {}
                            other => {
                                return Err(ForgeError::Contract(format!(
                                    "adapter `{}` graph `{}` unsupported input ValueSource `{other:?}` (only AdapterScale is valid)",
                                    info.adapter_name, g.name
                                )));
                            }
                        }
                        let buf = local_buffers.get_mut(&inp.allocation_id).ok_or_else(|| {
                            ForgeError::Contract(format!(
                                "adapter `{}` graph `{}` AdapterScale references missing local alloc {}",
                                info.adapter_name, g.name, inp.allocation_id
                            ))
                        })?;
                        let off = usize::try_from(inp.byte_offset).map_err(|_| {
                            ForgeError::Contract(
                                "AdapterScale byte_offset exceeds usize".to_string(),
                            )
                        })?;
                        let end = off.checked_add(4).ok_or_else(|| {
                            ForgeError::Contract("AdapterScale range overflow".to_string())
                        })?;
                        if end > buf.len() {
                            return Err(ForgeError::Contract(format!(
                                "adapter `{}` AdapterScale write [{off}, {end}) exceeds alloc {} len {}",
                                info.adapter_name,
                                inp.allocation_id,
                                buf.len()
                            )));
                        }
                        buf.as_bytes_mut()[off..end].copy_from_slice(&scale_bytes);
                    }
                }

                states.push(TransientAdapterState {
                    _archive: archive_opt,
                    pipelines,
                    pipeline_base_idx,
                    local_buffers,
                    base_spans_by_alloc,
                    staging_alloc_id: info.staging_allocation_id,
                });
            }

            // Collect all pipelines & build unified Metal 4 Program across the planned steps.
            let all_pipelines: Vec<&Pipeline> =
                states.iter().flat_map(|s| s.pipelines.iter()).collect();
            let mut program = Program::new();

            let resolve_buffer =
                |adapter_idx: usize, alloc_id: u32| -> Result<&Buffer, ForgeError> {
                    let st = &states[adapter_idx];
                    if st.base_spans_by_alloc.contains_key(&alloc_id) {
                        host.base_buffer(alloc_id).ok_or_else(|| {
                            ForgeError::Contract(format!(
                                "missing base buffer for allocation_id {alloc_id}"
                            ))
                        })
                    } else if st.staging_alloc_id != 0 && alloc_id == st.staging_alloc_id {
                        staging_buf.as_ref().ok_or_else(|| {
                            ForgeError::Contract(format!(
                                "missing cohort staging buffer for allocation_id {alloc_id}"
                            ))
                        })
                    } else {
                        st.local_buffers.get(&alloc_id).ok_or_else(|| {
                            ForgeError::Contract(format!(
                                "adapter[{adapter_idx}] missing local buffer for allocation_id {alloc_id}"
                            ))
                        })
                    }
                };

            let coerce_bindings = |adapter_idx: usize,
                                   graph_name: &str,
                                   bindings: &[SymbolicArg]|
             -> Result<Vec<ArgBinding>, ForgeError> {
                let st = &states[adapter_idx];
                let mut args = Vec::with_capacity(bindings.len());
                for b in bindings {
                    match *b {
                        SymbolicArg::BufferOffset {
                            slot,
                            allocation_id,
                            byte_offset,
                        } => {
                            if slot > 30 {
                                return Err(ForgeError::Contract(format!(
                                    "adapter[{adapter_idx}] program `{graph_name}` arg slot {slot} exceeds Metal 31-slot cap"
                                )));
                            }
                            let buf = resolve_buffer(adapter_idx, allocation_id)?;
                            validate_adapter_buffer_range(
                                &st.base_spans_by_alloc,
                                allocation_id,
                                byte_offset,
                                1,
                                buf.len() as u64,
                                &format!("adapter[{adapter_idx}] program `{graph_name}` binding"),
                            )?;
                            args.push(ArgBinding::buffer(slot, buf, byte_offset));
                        }
                        SymbolicArg::TensorDesc { .. } => {
                            return Err(ForgeError::Contract(
                                "TensorDesc bindings in adapter patch graphs are not supported"
                                    .to_string(),
                            ));
                        }
                    }
                }
                Ok(args)
            };

            for step in &planned_steps {
                let input = &cohort[step.adapter_index];
                let st = &states[step.adapter_index];
                let sym_prog: &SerializedProgram = input
                    .program_bundle
                    .programs
                    .iter()
                    .find(|p| p.name == step.graph_name)
                    .ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "adapter[{}] program `{}` missing from bundle",
                            step.adapter_index, step.graph_name
                        ))
                    })?;

                for (op_idx, op) in sym_prog.ops.iter().enumerate() {
                    // Enforce DeviceFlush barrier between distinct scheduled steps so staging and
                    // base buffer writes are strictly visible to subsequent stages.
                    let force_flush = op_idx == 0 && !program.is_empty();
                    let barrier = |raw: u16| -> BarrierMode {
                        if force_flush {
                            BarrierMode::DeviceFlush
                        } else {
                            match raw {
                                1 => BarrierMode::ExecOnly,
                                2 => BarrierMode::DeviceFlush,
                                _ => BarrierMode::None,
                            }
                        }
                    };
                    match op {
                        SymbolicOp::ComputeDispatch {
                            pipeline_idx,
                            grid,
                            tg,
                            tg_mem_bytes,
                            barrier_before,
                            bindings,
                        } => {
                            if (*pipeline_idx as usize) >= st.pipelines.len() {
                                return Err(ForgeError::Contract(format!(
                                    "adapter[{}] program `{}` pipeline_idx {pipeline_idx} out of bounds ({})",
                                    step.adapter_index,
                                    step.graph_name,
                                    st.pipelines.len()
                                )));
                            }
                            let args =
                                coerce_bindings(step.adapter_index, &step.graph_name, bindings)?;
                            program.push_dispatch(
                                st.pipeline_base_idx + *pipeline_idx,
                                *grid,
                                *tg,
                                *tg_mem_bytes,
                                barrier(*barrier_before),
                                &args,
                            );
                        }
                        SymbolicOp::ComputeDispatchIndirect {
                            pipeline_idx,
                            indirect_allocation_id,
                            indirect_offset,
                            tg,
                            tg_mem_bytes,
                            barrier_before,
                            bindings,
                        } => {
                            if (*pipeline_idx as usize) >= st.pipelines.len() {
                                return Err(ForgeError::Contract(format!(
                                    "adapter[{}] program `{}` pipeline_idx {pipeline_idx} out of bounds ({})",
                                    step.adapter_index,
                                    step.graph_name,
                                    st.pipelines.len()
                                )));
                            }
                            let ind_buf =
                                resolve_buffer(step.adapter_index, *indirect_allocation_id)?;
                            validate_indirect_dispatch_offset(
                                &st.base_spans_by_alloc,
                                *indirect_allocation_id,
                                *indirect_offset,
                                ind_buf.len() as u64,
                                &format!(
                                    "adapter[{}] program `{}` indirect args",
                                    step.adapter_index, step.graph_name
                                ),
                            )?;
                            let args =
                                coerce_bindings(step.adapter_index, &step.graph_name, bindings)?;
                            program.push_compute_dispatch_indirect(
                                st.pipeline_base_idx + *pipeline_idx,
                                ind_buf,
                                *indirect_offset,
                                *tg,
                                *tg_mem_bytes,
                                barrier(*barrier_before),
                                &args,
                            );
                        }
                        SymbolicOp::BufferCopy {
                            src_allocation_id,
                            src_offset,
                            dst_allocation_id,
                            dst_offset,
                            size,
                            barrier_before,
                        } => {
                            let src = resolve_buffer(step.adapter_index, *src_allocation_id)?;
                            let dst = resolve_buffer(step.adapter_index, *dst_allocation_id)?;
                            let ctx_src = format!(
                                "adapter[{}] program `{}` BufferCopy src",
                                step.adapter_index, step.graph_name
                            );
                            let ctx_dst = format!(
                                "adapter[{}] program `{}` BufferCopy dst",
                                step.adapter_index, step.graph_name
                            );
                            validate_adapter_buffer_range(
                                &st.base_spans_by_alloc,
                                *src_allocation_id,
                                u64::from(*src_offset),
                                u64::from(*size),
                                src.len() as u64,
                                &ctx_src,
                            )?;
                            validate_adapter_buffer_range(
                                &st.base_spans_by_alloc,
                                *dst_allocation_id,
                                u64::from(*dst_offset),
                                u64::from(*size),
                                dst.len() as u64,
                                &ctx_dst,
                            )?;
                            program.push_buffer_copy(
                                src,
                                *src_offset,
                                dst,
                                *dst_offset,
                                *size,
                                barrier(*barrier_before),
                            );
                        }
                        SymbolicOp::BufferFill {
                            dst_allocation_id,
                            dst_offset,
                            size,
                            byte_value,
                            barrier_before,
                        } => {
                            let dst = resolve_buffer(step.adapter_index, *dst_allocation_id)?;
                            let ctx_dst = format!(
                                "adapter[{}] program `{}` BufferFill dst",
                                step.adapter_index, step.graph_name
                            );
                            validate_adapter_buffer_range(
                                &st.base_spans_by_alloc,
                                *dst_allocation_id,
                                u64::from(*dst_offset),
                                u64::from(*size),
                                dst.len() as u64,
                                &ctx_dst,
                            )?;
                            program.push_buffer_fill(
                                dst,
                                *dst_offset,
                                *size,
                                *byte_value,
                                barrier(*barrier_before),
                            );
                        }
                        SymbolicOp::Collective { .. } => {
                            return Err(ForgeError::Contract(
                                "Collective ops are forbidden in adapter patch programs".to_string(),
                            ));
                        }
                    }
                }
            }

            if !program.is_empty() {
                let queue = device.create_queue("superalloy.forge.adapter_patch")?;
                let allocator = device.create_allocator("superalloy.forge.adapter_patch.alloc")?;
                let cmd_buf = device.create_command_buffer("superalloy.forge.adapter_patch.cb")?;
                let fence = device.create_shared_event(0)?;

                // Pin all touched base buffers, staging buffer, adapter local buffers, and pipelines
                // in a transient queue residency set (dropped immediately after confirmed fence wait).
                let mut touched_base_ids: HashSet<u32> = HashSet::new();
                for span in &new_dirty_spans {
                    touched_base_ids.insert(span.base_allocation_id);
                }
                let mut res_bufs: Vec<&Buffer> = Vec::new();
                for &bid in &touched_base_ids {
                    if let Some(b) = host.base_buffer(bid) {
                        res_bufs.push(b);
                    }
                }
                if let Some(sb) = staging_buf.as_ref() {
                    res_bufs.push(sb);
                }
                for st in &states {
                    res_bufs.extend(st.local_buffers.values());
                }

                let res_cap = (res_bufs.len() + all_pipelines.len() + 8).max(16) as u32;
                let residency = device
                    .create_residency_set(res_cap, "superalloy.forge.adapter_patch.residency")?;
                if !res_bufs.is_empty() {
                    residency.add_buffers(&res_bufs)?;
                }
                if !all_pipelines.is_empty() {
                    residency.add_pipelines(&all_pipelines)?;
                }
                residency.commit()?;
                residency.request_residency()?;
                queue.add_residency_set(&residency)?;

                // Conservatively record dirty spans BEFORE submit.
                self.dirty_spans = new_dirty_spans.clone();

                let submit_res = {
                    let cbs = [&cmd_buf];
                    queue.submit_program(
                        &allocator,
                        &cbs,
                        DEFAULT_OPS_PER_CB_SPLIT,
                        &all_pipelines,
                        &program,
                        None,
                        Some((&fence, 1)),
                        None,
                    )
                };
                if let Err(err) = submit_res {
                    let msg = format!(
                        "adapter patch GPU submission failed ({err}); poisoning AdapterController and retaining Metal resources until process exit"
                    );
                    self.poisoned = true;
                    self.poison_reason = Some(msg.clone());
                    // Drop borrows into `states` / `staging_buf` before intentionally leaking
                    // every GPU object so any partially submitted command buffer cannot UAF.
                    drop(all_pipelines);
                    drop(res_bufs);
                    std::mem::forget(residency);
                    std::mem::forget(fence);
                    std::mem::forget(cmd_buf);
                    std::mem::forget(allocator);
                    std::mem::forget(queue);
                    std::mem::forget(staging_buf);
                    std::mem::forget(states);
                    return Err(ForgeError::Poisoned(msg));
                }

                if let Err(err) = fence.wait_spin(1, 200, 600_000) {
                    let msg = format!(
                        "adapter patch GPU fence failed or timed out ({err}); poisoning AdapterController and retaining in-flight Metal resources until process exit"
                    );
                    self.poisoned = true;
                    self.poison_reason = Some(msg.clone());
                    // Intentionally leak all in-flight Metal resources until OS process exit
                    // (mirrors ProgramExecutor::shutdown_drain) so the GPU never dereferences
                    // freed buffers, pipelines, archives, residency sets, allocators, command
                    // buffers, queues, or events while the command buffer may still be executing.
                    drop(all_pipelines);
                    drop(res_bufs);
                    std::mem::forget(residency);
                    std::mem::forget(fence);
                    std::mem::forget(cmd_buf);
                    std::mem::forget(allocator);
                    std::mem::forget(queue);
                    std::mem::forget(staging_buf);
                    std::mem::forget(states);
                    return Err(ForgeError::Poisoned(msg));
                }

                queue.remove_residency_set(&residency)?;
            } else {
                self.dirty_spans = new_dirty_spans;
            }

            peak_bytes
            // All transient buffers, staging_buf, archives, pipelines, residency set, queue,
            // allocator, cmd_buf, and shared event drop cleanly here after confirmed GPU fence
            // completion -> 0 B idle VRAM!
        };

        self.active_adapter_names = adapter_names;

        Ok(AdapterSwitchReport {
            adapters_applied: cohort.len(),
            dirty_spans_restored,
            dirty_bytes_restored,
            targets_patched,
            peak_transient_bytes,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::SigningKey;
    use std::fs;
    use superalloy_ingot::proto::{
        AdapterBaseSpan, AdapterInfo, CacheGeometry, ContinuationLayout, CoreBody, DeploymentBody,
        GraphContract, InputIndexing, PayloadDescriptor, PayloadRole, PayloadSlice, PayloadUse,
        PublisherMetadata, RankBody, RelocationKind, ServingContract, TypedRelocation,
        ValueBinding, VisionCapacity,
    };
    use superalloy_ingot::{sha256_bytes, sign_protected_core, write_packed_ingot, NamedPayload};

    fn make_base_contract(with_relocation_at: Option<u64>) -> PreparedContract {
        let serving = ServingContract {
            model_id: "org/test-base".to_string(),
            identity: "test-base-v1".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: 2,
            vocab: None,
            sampling_defaults: None,
            vision: Some(VisionCapacity::text_only()),
            frontend: None,
            cache_geometry: Some(CacheGeometry {
                page_tokens: 0,
                planes: vec![],
                row_plane_name: String::new(),
                row_bytes: 0,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 0,
                regions: vec![],
                state_rows_per_request: 0,
            }),
            max_active: 1,
            max_sequence_tokens: 256,
            prefill_chunk_size: 0,
            page_tokens: 0,
            completion_token_capacity: 0,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs: vec![GraphContract {
                name: "encode_b1".to_string(),
                kind: ProgramKind::Encode as i32,
                batch_capacity: 1,
                token_capacity: 1,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 1,
                state_rows_per_request: 0,
                inputs: vec![ValueBinding {
                    allocation_id: 2,
                    byte_offset: 0,
                    source: ValueSource::EmbeddingF32 as i32,
                    indexing: InputIndexing::Scalar as i32,
                    value_offset: 0,
                    padding: 0,
                    core_parameter_index: 0,
                    embedding_table_id: 0,
                }],
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
                media_bucket_index: None,
                patch_target: String::new(),
            }],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
            diffusion: None,
            adapter: None,
            adapter_base_spans: vec![],
            tiered_slabs: vec![],
            slab_staging_allocation_ids: vec![],
        };
        let relocations = with_relocation_at
            .map(|off| {
                vec![TypedRelocation {
                    offset: off,
                    target_allocation_id: 2,
                    target_offset: 0,
                    kind: RelocationKind::GpuAddress64 as i32,
                }]
            })
            .unwrap_or_default();
        let allocs = vec![
            Allocation {
                id: 1,
                name: "weights.base".to_string(),
                storage_class: StorageClass::PersistentWeights as i32,
                nbytes: 16_384,
                alignment: 16_384,
                sizing: None,
                relocations,
            },
            Allocation {
                id: 2,
                name: "encode.out".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 4_096,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
        ];
        let inits = vec![Initializer {
            allocation_id: 1,
            destination_offset: 0,
            source: Some(PayloadUse {
                slice: Some(PayloadSlice {
                    payload_id: vec![0x55; 32],
                    offset: 0,
                    nbytes: 16_384,
                }),
                role: PayloadRole::Weights as i32,
            }),
        }];
        let p = PreparedContract::new(serving, allocs, inits);
        p.validate().expect("valid base");
        p
    }

    fn make_adapter_contract(
        name: &str,
        base_identity: &str,
        span_offset: u64,
        span_len: u64,
        commitment: [u8; 32],
        targets: &[(&str, ProgramKind)],
    ) -> PreparedContract {
        let graphs = targets
            .iter()
            .enumerate()
            .map(|(idx, (tgt, kind))| GraphContract {
                name: format!("{name}_{kind:?}_{idx}"),
                kind: *kind as i32,
                batch_capacity: 1,
                token_capacity: 0,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 0,
                inputs: vec![],
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
                media_bucket_index: None,
                patch_target: (*tgt).to_string(),
            })
            .collect();
        let serving = ServingContract {
            model_id: format!("org/{name}"),
            identity: format!("{name}-v1"),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: 2,
            vocab: None,
            sampling_defaults: None,
            vision: Some(VisionCapacity::text_only()),
            frontend: None,
            cache_geometry: Some(CacheGeometry {
                page_tokens: 0,
                planes: vec![],
                row_plane_name: String::new(),
                row_bytes: 0,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 0,
                regions: vec![],
                state_rows_per_request: 0,
            }),
            max_active: 1,
            max_sequence_tokens: 1,
            prefill_chunk_size: 0,
            page_tokens: 0,
            completion_token_capacity: 0,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs,
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
            diffusion: None,
            adapter: Some(AdapterInfo {
                base_model_identity: base_identity.to_string(),
                adapter_name: name.to_string(),
                source_base_core_id: vec![],
                default_scale: 1.0,
                staging_allocation_id: 900,
                staging_nbytes: 8_192,
            }),
            adapter_base_spans: vec![AdapterBaseSpan {
                base_allocation_id: 1,
                byte_offset: span_offset,
                byte_length: span_len,
                base_payload_sha256: commitment.to_vec(),
            }],
            tiered_slabs: vec![],
            slab_staging_allocation_ids: vec![],
        };
        let allocs = vec![Allocation {
            id: 100,
            name: "adapter.delta".to_string(),
            storage_class: StorageClass::PersistentWeights as i32,
            nbytes: 4_096,
            alignment: 16_384,
            sizing: None,
            relocations: vec![],
        }];
        PreparedContract::new(serving, allocs, vec![])
    }

    /// Pure CPU stub host (never touches Metal) for testing fail-closed poisoned controller checks.
    struct CpuDummyHost {
        contract: PreparedContract,
    }

    impl AdapterTargetHost for CpuDummyHost {
        fn device(&self) -> &Device {
            unreachable!("poisoned controller must fail before touching Metal device")
        }

        fn base_contract(&self) -> &PreparedContract {
            &self.contract
        }

        fn base_buffer(&self, _alloc_id: u32) -> Option<&Buffer> {
            None
        }

        fn base_buffer_mut(&mut self, _alloc_id: u32) -> Option<&mut Buffer> {
            None
        }

        fn restore_base_span(
            &mut self,
            _alloc_id: u32,
            _byte_offset: u64,
            _byte_length: u64,
        ) -> Result<(), ForgeError> {
            unreachable!("poisoned controller must fail before restoring spans")
        }
    }

    #[test]
    fn poisoned_controller_rejects_apply_and_restore_fail_closed() {
        let mut host = CpuDummyHost {
            contract: make_base_contract(None),
        };
        let mut ctrl = AdapterController::new();
        assert!(!ctrl.is_poisoned());
        assert_eq!(ctrl.poison_reason(), None);

        ctrl.inject_fault("simulated GPU fence timeout");
        assert!(ctrl.is_poisoned());
        assert_eq!(ctrl.poison_reason(), Some("simulated GPU fence timeout"));

        let err = ctrl
            .apply_cohort(&mut host, &[])
            .expect_err("poisoned apply_cohort must fail closed");
        assert!(
            matches!(err, ForgeError::Poisoned(_))
                && err.to_string().contains("simulated GPU fence timeout"),
            "unexpected error: {err}"
        );

        let err = ctrl
            .restore_all(&mut host)
            .expect_err("poisoned restore_all must fail closed");
        assert!(
            matches!(err, ForgeError::Poisoned(_))
                && err.to_string().contains("simulated GPU fence timeout"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn ingot_container_payload_source_streams_without_heap_map() {
        let dir = std::env::temp_dir().join(format!(
            "superalloy_forge_adapter_stream_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let payload_bytes: Vec<u8> = (0..4_096).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let pid = sha256_bytes(&payload_bytes);
        let base = make_base_contract(None);
        let commit = compute_base_span_metadata_commitment(&base, 1, 0, 4_096).unwrap();
        let mut adapter = make_adapter_contract(
            "stream-adapter",
            "test-base-v1",
            0,
            4_096,
            commit,
            &[
                ("layer0.qkv", ProgramKind::PatchBegin),
                ("layer0.qkv", ProgramKind::PatchAccumulate),
                ("layer0.qkv", ProgramKind::PatchCommit),
            ],
        );
        adapter.initializers = vec![Initializer {
            allocation_id: 100,
            destination_offset: 0,
            source: Some(PayloadUse {
                slice: Some(PayloadSlice {
                    payload_id: pid.to_vec(),
                    offset: 0,
                    nbytes: payload_bytes.len() as u64,
                }),
                role: PayloadRole::Weights as i32,
            }),
        }];

        let signing_key = SigningKey::from_bytes(&[0x33u8; 32]);
        let deployment_id = "apple10-metal4-tp1".to_string();
        let rank_body = RankBody {
            rank: 0,
            deployment_id: deployment_id.clone(),
            allocations: adapter.allocations.clone(),
            initializers: adapter.initializers.clone(),
            payloads: vec![PayloadDescriptor {
                id: pid.to_vec(),
                nbytes: payload_bytes.len() as u64,
            }],
            resources: vec![],
        };
        let dep_body = DeploymentBody {
            deployment_id: deployment_id.clone(),
            tensor_parallel: 1,
            contract: Some(adapter.serving.clone()),
            payloads: vec![],
            ranks: vec![],
        };
        let core_body = CoreBody {
            format_version: 2,
            core_id: sha256_bytes(b"stream-adapter-test").to_vec(),
            model_identity: "stream-adapter-v1".to_string(),
            hardware_identity: "apple10-metal4".to_string(),
            publisher: Some(PublisherMetadata {
                namespace: "adapter-test".to_string(),
                official_source: String::new(),
                development: true,
                license_name: "Apache-2.0".to_string(),
                license_link: String::new(),
                ranks: 1,
            }),
            payloads: vec![],
            assets: vec![],
            deployments: vec![],
        };
        let protected = sign_protected_core(
            &signing_key,
            core_body,
            vec![(dep_body, vec![rank_body])],
        )
        .expect("sign adapter ingot");
        let ingot_path = dir.join("stream_adapter.safetensors");
        write_packed_ingot(
            &ingot_path,
            &protected,
            vec![deployment_id],
            &[NamedPayload {
                directory_rel_path: "adapter.delta".to_string(),
                packed_tensor_name: "adapter.delta".to_string(),
                payload_id: pid,
                bytes: &payload_bytes,
            }],
        )
        .expect("write packed ingot");

        let container = IngotContainer::open(&ingot_path).expect("open ingot");
        let mut dst = vec![0xEEu8; 4_096 + 256];
        dst.fill(0);
        container
            .populate_allocation(&adapter.allocations[0], &adapter.initializers, &mut dst)
            .expect("stream adapter weights directly from IngotContainer");
        assert_eq!(&dst[..4_096], payload_bytes.as_slice());
        assert!(dst[4_096..].iter().all(|&b| b == 0));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn compatibility_checks_and_relocation_overlap_rejection() {
        let base = make_base_contract(Some(8_192));
        let good_commit =
            compute_base_span_metadata_commitment(&base, 1, 0, 8_192).expect("valid span");

        let adapter = make_adapter_contract(
            "adapter_a",
            "test-base-v1",
            0,
            8_192,
            good_commit,
            &[
                ("layer0.qkv", ProgramKind::PatchBegin),
                ("layer0.qkv", ProgramKind::PatchAccumulate),
                ("layer0.qkv", ProgramKind::PatchCommit),
            ],
        );
        verify_adapter_compatibility(&base, &adapter).expect("matching adapter must verify");

        // Wrong base_model_identity rejected.
        let wrong_id = make_adapter_contract(
            "adapter_bad_id",
            "other-base-v2",
            0,
            8_192,
            good_commit,
            &[
                ("layer0.qkv", ProgramKind::PatchBegin),
                ("layer0.qkv", ProgramKind::PatchAccumulate),
                ("layer0.qkv", ProgramKind::PatchCommit),
            ],
        );
        let err = verify_adapter_compatibility(&base, &wrong_id).unwrap_err();
        assert!(err.to_string().contains("base_model_identity"));

        // Tampered commitment digest rejected.
        let mut bad_commit = good_commit;
        bad_commit[0] ^= 0xFF;
        let wrong_sha = make_adapter_contract(
            "adapter_bad_sha",
            "test-base-v1",
            0,
            8_192,
            bad_commit,
            &[
                ("layer0.qkv", ProgramKind::PatchBegin),
                ("layer0.qkv", ProgramKind::PatchAccumulate),
                ("layer0.qkv", ProgramKind::PatchCommit),
            ],
        );
        let err = verify_adapter_compatibility(&base, &wrong_sha).unwrap_err();
        assert!(err.to_string().contains("commitment mismatch"));

        // Span overlapping 8-byte relocation at offset 8192 rejected.
        let overlap_reloc = make_adapter_contract(
            "adapter_reloc_overlap",
            "test-base-v1",
            4_096,
            8_192,
            good_commit,
            &[
                ("layer0.qkv", ProgramKind::PatchBegin),
                ("layer0.qkv", ProgramKind::PatchAccumulate),
                ("layer0.qkv", ProgramKind::PatchCommit),
            ],
        );
        let err = verify_adapter_compatibility(&base, &overlap_reloc).unwrap_err();
        assert!(err.to_string().contains("relocation"));

        // Non-adapter core rejected.
        assert!(verify_adapter_compatibility(&base, &base).is_err());
    }

    #[test]
    fn dirty_span_union_dedup_and_adjacent_merging() {
        let merged = merge_dirty_spans([
            DirtySpan {
                base_allocation_id: 2,
                byte_offset: 1_024,
                byte_length: 1_024,
            },
            DirtySpan {
                base_allocation_id: 1,
                byte_offset: 4_096,
                byte_length: 4_096,
            },
            DirtySpan {
                base_allocation_id: 1,
                byte_offset: 0,
                byte_length: 4_096, // contiguous with [4096, 8192)
            },
            DirtySpan {
                base_allocation_id: 1,
                byte_offset: 2_048,
                byte_length: 4_096, // fully inside merged [0, 8192)
            },
            DirtySpan {
                base_allocation_id: 1,
                byte_offset: 12_288,
                byte_length: 2_048, // disjoint gap
            },
            DirtySpan {
                base_allocation_id: 2,
                byte_offset: 1_024,
                byte_length: 1_024, // exact duplicate
            },
        ]);

        assert_eq!(
            merged,
            vec![
                DirtySpan {
                    base_allocation_id: 1,
                    byte_offset: 0,
                    byte_length: 8_192,
                },
                DirtySpan {
                    base_allocation_id: 1,
                    byte_offset: 12_288,
                    byte_length: 2_048,
                },
                DirtySpan {
                    base_allocation_id: 2,
                    byte_offset: 1_024,
                    byte_length: 1_024,
                },
            ]
        );
    }

    #[test]
    fn inverted_per_target_staged_cohort_execution_ordering() {
        let base = make_base_contract(None);
        let commit = compute_base_span_metadata_commitment(&base, 1, 0, 4_096).unwrap();

        let adapter_a = make_adapter_contract(
            "a",
            "test-base-v1",
            0,
            4_096,
            commit,
            &[
                ("shared.qkv", ProgramKind::PatchBegin),
                ("shared.qkv", ProgramKind::PatchAccumulate),
                ("shared.qkv", ProgramKind::PatchCommit),
                ("only_a.mlp", ProgramKind::PatchBegin),
                ("only_a.mlp", ProgramKind::PatchAccumulate),
                ("only_a.mlp", ProgramKind::PatchCommit),
            ],
        );
        let adapter_b = make_adapter_contract(
            "b",
            "test-base-v1",
            0,
            4_096,
            commit,
            &[
                ("shared.qkv", ProgramKind::PatchBegin),
                ("shared.qkv", ProgramKind::PatchAccumulate),
                ("shared.qkv", ProgramKind::PatchCommit),
                ("", ProgramKind::PatchBegin),
                ("", ProgramKind::PatchAccumulate),
                ("", ProgramKind::PatchCommit),
            ],
        );

        let (steps, targets_patched) =
            plan_cohort_execution(&[&adapter_a, &adapter_b]).expect("plan cohort");

        // 3 targets: shared.qkv (grouped), only_a.mlp (grouped), and adapter_b's ungrouped graphs.
        assert_eq!(targets_patched, 3);
        let summary: Vec<(usize, ProgramKind, &str)> = steps
            .iter()
            .map(|s| (s.adapter_index, s.kind, s.patch_target.as_str()))
            .collect();
        assert_eq!(
            summary,
            vec![
                // shared.qkv: Begin ONCE (from A) -> Accumulate A -> Accumulate B -> Commit ONCE (from A)
                (0, ProgramKind::PatchBegin, "shared.qkv"),
                (0, ProgramKind::PatchAccumulate, "shared.qkv"),
                (1, ProgramKind::PatchAccumulate, "shared.qkv"),
                (0, ProgramKind::PatchCommit, "shared.qkv"),
                // only_a.mlp: Begin -> Accumulate -> Commit
                (0, ProgramKind::PatchBegin, "only_a.mlp"),
                (0, ProgramKind::PatchAccumulate, "only_a.mlp"),
                (0, ProgramKind::PatchCommit, "only_a.mlp"),
                // ungrouped: adapter B's Begin -> Accumulate -> Commit
                (1, ProgramKind::PatchBegin, ""),
                (1, ProgramKind::PatchAccumulate, ""),
                (1, ProgramKind::PatchCommit, ""),
            ]
        );
    }

    #[test]
    fn base_span_confinement_and_strict_offset_bounds() {
        let mut base_spans: HashMap<u32, Vec<(u64, u64)>> = HashMap::new();
        base_spans.insert(1, vec![(4_096, 8_192)]);

        // In-span base binding and copy/fill succeed.
        validate_adapter_buffer_range(&base_spans, 1, 4_096, 1, 16_384, "test").unwrap();
        validate_adapter_buffer_range(&base_spans, 1, 4_096, 4_096, 16_384, "test").unwrap();

        // Out-of-span base binding (before or at/after declared span end) MUST fail.
        assert!(validate_adapter_buffer_range(&base_spans, 1, 0, 1, 16_384, "test").is_err());
        assert!(validate_adapter_buffer_range(&base_spans, 1, 8_192, 1, 16_384, "test").is_err());
        // Range crossing past declared span end MUST fail even though within base buffer len.
        assert!(
            validate_adapter_buffer_range(&base_spans, 1, 6_144, 4_096, 16_384, "test").is_err()
        );

        // Non-base (local/staging) buffer checks strict offset < buf_len and checked range.
        validate_adapter_buffer_range(&base_spans, 99, 0, 1, 256, "local").unwrap();
        assert!(validate_adapter_buffer_range(&base_spans, 99, 256, 1, 256, "local").is_err());
        assert!(validate_adapter_buffer_range(&base_spans, 99, 250, 16, 256, "local").is_err());

        // Indirect dispatch requires 4-byte alignment and 12 bytes (3 x u32) inside buffer.
        validate_indirect_dispatch_offset(&base_spans, 99, 0, 12, "ind").unwrap();
        assert!(validate_indirect_dispatch_offset(&base_spans, 99, 2, 16, "ind").is_err());
        assert!(validate_indirect_dispatch_offset(&base_spans, 99, 4, 12, "ind").is_err());
        assert!(validate_indirect_dispatch_offset(&base_spans, 99, 12, 12, "ind").is_err());
    }

    /// Pure CPU stub host simulating a read-only `zero_copy_mmap` base allocation.
    struct ReadOnlyMmapCpuHost {
        contract: PreparedContract,
    }

    impl AdapterTargetHost for ReadOnlyMmapCpuHost {
        fn device(&self) -> &Device {
            unreachable!("read-only zero_copy_mmap rejection must fail before touching Metal device")
        }

        fn base_contract(&self) -> &PreparedContract {
            &self.contract
        }

        fn base_buffer(&self, _alloc_id: u32) -> Option<&Buffer> {
            unreachable!("ensure_base_buffer_writable must reject read-only mmap first")
        }

        fn base_buffer_mut(&mut self, _alloc_id: u32) -> Option<&mut Buffer> {
            None
        }

        fn ensure_base_buffer_writable(&self, alloc_id: u32) -> Result<(), ForgeError> {
            Err(ForgeError::Contract(format!(
                "allocation (id={alloc_id}) is backed by a read-only zero_copy_mmap"
            )))
        }

        fn restore_base_span(
            &mut self,
            _alloc_id: u32,
            _byte_offset: u64,
            _byte_length: u64,
        ) -> Result<(), ForgeError> {
            unreachable!("read-only zero_copy_mmap rejection must fail before restoring spans")
        }
    }

    #[test]
    fn apply_cohort_rejects_readonly_zero_copy_mmap_target_fail_closed() {
        let base = make_base_contract(None);
        let commit = compute_base_span_metadata_commitment(&base, 1, 0, 4_096).unwrap();
        let adapter = make_adapter_contract(
            "ro_guard",
            "test-base-v1",
            0,
            4_096,
            commit,
            &[
                ("layer0.qkv", ProgramKind::PatchBegin),
                ("layer0.qkv", ProgramKind::PatchAccumulate),
                ("layer0.qkv", ProgramKind::PatchCommit),
            ],
        );
        let bundle = SerializedProgramBundle {
            version: crate::program_format::PROGRAM_BUNDLE_VERSION,
            pipelines: vec![],
            programs: adapter
                .serving
                .graphs
                .iter()
                .map(|g| SerializedProgram {
                    name: g.name.clone(),
                    ops: vec![],
                })
                .collect(),
        };
        let empty_weights: HashMap<u32, Vec<u8>> = HashMap::new();
        let mut host = ReadOnlyMmapCpuHost { contract: base };
        let mut ctrl = AdapterController::new();

        let err = ctrl
            .apply_cohort(
                &mut host,
                &[LoadedAdapterInput {
                    contract: &adapter,
                    archive_path: Path::new("/nonexistent.mtl4archive"),
                    program_bundle: &bundle,
                    payload_source: &empty_weights,
                    scale_override: None,
                }],
            )
            .expect_err("read-only zero_copy_mmap target must fail closed");
        assert!(
            matches!(err, ForgeError::Contract(_)) && err.to_string().contains("zero_copy_mmap"),
            "unexpected error: {err}"
        );
        assert!(!ctrl.has_active_adapters());
        assert!(!ctrl.is_poisoned());
    }
}
