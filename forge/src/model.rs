//! `NativeModel`: Zero-JIT Metal 4 loader, 4-class `CoreStorage` allocator, dynamic
//! `STATE_ROWS` / `KV_PAGES` sizer, symbolic `(AllocationId, offset)` & `TensorDescId` relocator,
//! `TypedRelocation` patcher, queue-level `MTLResidencySet` owner, and zero-recapture sleep/wake.
//!
//! Strictly ZERO `QuenchCompiler` and ZERO shader source strings!

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use superalloy_flux::{align_up, PAGE_SIZE_BYTES};
use superalloy_ingot::proto::{
    Allocation, CoreParameterSpec, DynamicCapacityGroup, ExecutableKind, GraphContract,
    ProgramKind, RelocationKind, ServingContract, StorageClass, TensorDType, TensorDescriptor,
    ValueSource,
};
use superalloy_ingot::{
    materialize_allocation_into, AuthorizedCore, PreparedContract, VerifiedBlobCache, INGOT_ALIGNMENT,
};
use superalloy_quench::{
    Archive, ArgBinding, BarrierMode, Buffer, Device, DeviceInfo, Pipeline, Program, Queue,
    ResidencySet, Tensor, TensorDataType, TensorDesc,
};

use crate::error::ForgeError;
use crate::frontend::tokenizer::read_verified_asset;
use crate::limits::{
    plan_concurrency_and_context, ConcurrencyContextPlan, DeviceMemoryTopology, KvCacheLimit,
    MemoryLimit, DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE,
};
use crate::ple_store::{EmbeddingTableRuntimeConfig, EmbeddingTableStore, MAX_PLE_STAGING_BYTES};
use crate::program_format::{
    CollectiveOpDtype, CollectiveOpKind, SerializedProgram, SerializedProgramBundle, SymbolicArg,
    SymbolicOp,
};
use crate::slab_store::{TieredSlabConfig, TieredSlabStore, SLAB_PING_PONG_SLOTS};

/// Metal driver safety margin preserved when sizing dynamic `STATE_ROWS` and `KV_PAGES` (64 MiB).
pub const METAL_DRIVER_MARGIN_BYTES: u64 = 64 * 1024 * 1024;
/// Minimum Apple Silicon UMA runtime headroom (1 GiB) preserved so macOS never swaps.
pub const UMA_RUNTIME_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;
/// Default M0.4 winning command-buffer split cadence (`direct_cb_split_250`).
pub const DEFAULT_OPS_PER_CB_SPLIT: u32 = 250;

/// Well-known allocation names for executor ABI 6 transport buffers.
pub const ALLOC_FRAME_INDEX: &str = "executor.frame_index";
pub const ALLOC_SUBMISSION_SEQUENCE: &str = "executor.submission_sequence";
pub const ALLOC_COMPLETION_RECORDS: &str = "executor.completion_records";

/// Load-time configuration for [`NativeModel::load`].
///
/// Every parameter comes from explicit CLI flags, config structs, or tests — zero env vars.
#[derive(Debug, Clone)]
pub struct ModelLoadConfig {
    pub device_ordinal: u32,
    pub deployment_id: Option<String>,
    pub rank: u32,
    pub cache_dir: PathBuf,
    pub reserve_bytes_override: Option<u64>,
    /// Per-device serving budget (`30G`), free reserve (`-8G`), or working-set fraction (`0.8`).
    pub memory_limit: Option<MemoryLimit>,
    /// KV pool sizing strategy: fill remaining memory, 1x context, or concurrency x context.
    pub kv_cache_limit: KvCacheLimit,
    /// Optional runtime concurrency cap (`1..=contract.max_active`).
    pub max_concurrency_override: Option<u32>,
    /// Run full streaming SHA-256 verification of every payload via `container.hash_payload`.
    pub verify_weights: bool,
    pub max_context_override: Option<u64>,
    /// Minimum cached tokens per active request (defaults to `8_192`; explicit test override allowed).
    pub min_cached_tokens_per_active: u64,
    /// Opt into `DedicatedUnified` memory topology when running on a dedicated headless
    /// inference host; defaults to `false`, which uses fail-closed `InteractiveUnified`
    /// semantics.
    pub dedicated_host: bool,
    /// Explicit override for `KV_PAGES` count (for deterministic bounded tests).
    pub kv_pages_override: Option<u32>,
    /// Explicit override for `STATE_ROWS` count (for deterministic bounded tests).
    pub state_rows_override: Option<u32>,
    /// Number of ops per command buffer split (`250` default from M0.4).
    pub ops_per_cb_split: u32,
    /// When true, `ProgramExecutor` fills all `ScratchArena` buffers with `0x7FC0_DEAD` before every step.
    pub poison_scratch: bool,
    /// Tier 2 runtime configuration for auxiliary embedding tables (storage mode, row cache,
    /// resident scales, worker threads).
    pub embedding_table_config: EmbeddingTableRuntimeConfig,
    /// Optional directory containing `.ple` / `.safetensors` embedding table sidecar shards
    /// (defaults to the ingot container's root directory when omitted).
    pub embedding_shard_dir: Option<PathBuf>,
    /// Skip opening `EmbeddingTableStore` on distributed follower ranks (`rank > 0`) that receive
    /// gathered auxiliary embedding rows via data-plane broadcast from rank 0 instead of reading
    /// local embedding shards.
    pub skip_embedding_store: bool,
    /// Runtime configuration for orthogonal `F_NOCACHE` tiered per-layer weight slabs.
    pub tiered_slab_config: TieredSlabConfig,
    /// Optional directory containing external tiered slab shard files
    /// (defaults to the ingot container's root directory when omitted).
    pub tiered_slab_dir: Option<PathBuf>,
    /// When true, allocate ALL `PersistentWeights` into writable Metal shared buffers
    /// (`zero_copy_mmap == false`) instead of read-only `PROT_READ | MAP_SHARED` zero-copy mmaps.
    /// Required when dynamically patching arbitrary base weights via [`crate::AdapterController`].
    pub writable_persistent_weights: bool,
    /// Specific base weight `Allocation.id`s that must skip the read-only `zero_copy_mmap` fast
    /// path and allocate writable Metal shared buffers (`zero_copy_mmap == false`) so dynamic
    /// adapters can safely GPU-patch and CPU-restore them while leaving untouched weights
    /// zero-copy mmap'd.
    pub patchable_weight_alloc_ids: HashSet<u32>,
}

impl Default for ModelLoadConfig {
    fn default() -> Self {
        Self {
            device_ordinal: 0,
            deployment_id: None,
            rank: 0,
            cache_dir: std::env::temp_dir().join("superalloy_verified_cache"),
            reserve_bytes_override: None,
            memory_limit: None,
            kv_cache_limit: KvCacheLimit::Memory,
            max_concurrency_override: None,
            verify_weights: false,
            max_context_override: None,
            min_cached_tokens_per_active: DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE,
            dedicated_host: false,
            kv_pages_override: None,
            state_rows_override: None,
            ops_per_cb_split: DEFAULT_OPS_PER_CB_SPLIT,
            poison_scratch: false,
            embedding_table_config: EmbeddingTableRuntimeConfig::default(),
            embedding_shard_dir: None,
            skip_embedding_store: false,
            tiered_slab_config: TieredSlabConfig::default(),
            tiered_slab_dir: None,
            writable_persistent_weights: false,
            patchable_weight_alloc_ids: HashSet::new(),
        }
    }
}

/// Live Metal 4 allocation backing one `Allocation` descriptor from the signed `ingot`.
pub struct LiveAllocation {
    pub id: u32,
    pub name: String,
    pub storage_class: StorageClass,
    pub dynamic_group: Option<DynamicCapacityGroup>,
    pub unit_bytes: u64,
    pub logical_bytes: u64,
    pub zero_copy_mmap: bool,
    pub buffer: Buffer,
}

/// One recipe-free layer-pipelined embedding table stage discovered by inspecting a prepared
/// program's op list (`first_use_op` = earliest op index referencing any `EmbeddingRows` or
/// companion `EmbeddingScales` allocation for `table_id`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingTableStage {
    pub table_id: u32,
    pub first_use_op: usize,
}

/// One validated multi-rank collective boundary extracted from [`SymbolicOp::Collective`] during
/// `NativeModel::load`. Executed on UMA `MTLStorageModeShared` buffers between `MTLSharedEvent`-
/// gated Metal GPU segments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollectiveStage {
    /// Index in `quench_program` immediately after which this collective runs (`0..=quench_program.len()`).
    pub before_gpu_op: usize,
    pub kind: CollectiveOpKind,
    pub dtype: CollectiveOpDtype,
    pub src_allocation_id: u32,
    pub src_offset: usize,
    pub dst_allocation_id: u32,
    pub dst_offset: usize,
    pub src_bytes: usize,
    pub dst_bytes: usize,
}

/// Rebased, zero-allocation prepared serving program ready for direct replay on `MTL4CommandQueue`.
pub struct PreparedProgram {
    pub contract: GraphContract,
    pub kind: ProgramKind,
    pub quench_program: Program,
    /// Strictly non-decreasing multi-rank collective boundaries (`before_gpu_op` in `0..=quench_program.len()`).
    pub collective_stages: Vec<CollectiveStage>,
    /// Strictly ascending `(table_id, first_use_op)` stages for recipe-free layer-pipelined
    /// `MTLSharedEvent` multi-table SSD gather (empty unless `>= 2` distinct embedding tables
    /// have strictly increasing `first_use_op`s).
    pub embedding_pipeline_stages: Vec<EmbeddingTableStage>,
    /// Op index immediately after the last op referencing `ValueSource::DraftTokens` in a fused
    /// single-submission `ProgramKind::Speculative` program (only when no paired `<name>__draft`
    /// auxiliary program exists and `draft_ready_op <= embedding_pipeline_stages[0].first_use_op`).
    pub fused_draft_ready_op: Option<usize>,
    /// `(allocation_id, byte_offset)` of the `ValueSource::DraftTokens` UMA mailbox buffer
    /// written by Segment 0 (`[0..fused_draft_ready_op)`) before GPU signals `draft_done_event`.
    pub fused_draft_tokens_binding: Option<(u32, u64)>,
}

/// Resolved dynamic cache capacities sized once at `NativeModel::load`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicCacheSizing {
    /// Effective active request concurrency (`1..=contract.max_active`).
    pub effective_max_active: u32,
    /// Total rows in `ContinuationPool` (row `0` = immutable zeroed null row,
    /// `1..=execution_rows` = live request slots, rest = snapshot rows).
    pub total_state_rows: u32,
    pub execution_state_rows: u32,
    pub first_snapshot_row: u32,
    pub snapshot_rows: u32,
    pub state_row_bytes: u64,
    /// Total logical `PageId`s across every `KV_PAGES` plane.
    pub total_kv_pages: u32,
    pub page_tokens: u64,
    pub page_bytes_total: u64,
    pub effective_max_context: u64,
    pub kv_cache_limit: KvCacheLimit,
}

/// Complete serving capacity plan produced by [`plan_serving_capacity`] for runtime load and
/// offline capacity previews.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServingCapacityPlan {
    pub sizing: DynamicCacheSizing,
    pub concurrency: ConcurrencyContextPlan,
    pub available_memory_bytes: u64,
    pub kv_budget_bytes: u64,
    pub topology: DeviceMemoryTopology,
}

/// Resolved ABI 6 transport buffer locations (`frame_index`, `submission_sequence`, `completion_records`).
#[derive(Debug, Clone, Copy)]
pub struct TransportLayout {
    pub frame_index_alloc: Option<(u32, u64)>,
    pub submission_seq_alloc: Option<(u32, u64)>,
    pub completion_records_alloc: Option<u32>,
    pub lane_capacity: usize,
    pub completion_token_capacity: usize,
}

/// Loaded, relocated, and resident Metal 4 model owned exclusively by the serving thread.
///
/// Zero `MTLBuffer`/`MTLHeap` allocations occur after [`NativeModel::load`] returns.
pub struct NativeModel {
    pub device: Arc<Device>,
    pub device_info: DeviceInfo,
    pub queue: Queue,
    pub contract: PreparedContract,
    pub deployment_id: String,
    pub rank: u32,
    pub sizing: DynamicCacheSizing,
    pub transport: TransportLayout,
    pub config: ModelLoadConfig,
    /// Keep archive alive for the lifetime of loaded pipelines.
    _archive: Option<Archive>,
    pub pipelines: Vec<Pipeline>,
    pipeline_ptrs: Vec<*mut superalloy_quench::ffi::QuenchPipeline>,
    /// All live buffers indexed by `AllocationId`.
    allocations: HashMap<u32, LiveAllocation>,
    /// Deterministic allocation ID lists by class/group.
    scratch_alloc_ids: Vec<u32>,
    state_row_alloc_ids: Vec<u32>,
    kv_page_alloc_ids: Vec<u32>,
    /// Optional fixed draft KV ring allocations (`state.draft_kv_ring_{k,v}`) and verified layout.
    draft_kv_ring_alloc_ids: Vec<u32>,
    draft_kv_ring_layers: usize,
    draft_kv_ring_state_rows: u32,
    /// Live `MTLTensor` handles indexed by `TensorDescriptor.id`.
    tensors: HashMap<u32, Tensor>,
    /// Queue-level residency set pinning all weights, state, KV planes, tensors, and pipelines.
    residency_set: ResidencySet,
    /// Rebased serving programs indexed by `GraphContract.name`.
    programs: Vec<PreparedProgram>,
    program_index_by_name: HashMap<String, usize>,
    /// Precomputed `Speculative` -> paired `SpeculativeDraft` (`<name>__draft`) program index map.
    speculative_draft_pair: Vec<Option<usize>>,
    /// Precomputed `(program_index, token_capacity)` pairs for all declared `ProgramKind::Vision`
    /// auxiliary programs, sorted ascending by `(token_capacity, program_index)`.
    vision_programs: Vec<(usize, u64)>,
    /// Fallback executor-owned completion buffer if the core did not declare one in allocations.
    fallback_completion_buf: Option<Buffer>,
    /// Optional `F_NOCACHE` / RAM auxiliary embedding table store (PLE / n-gram lookup tables).
    embedding_store: Option<EmbeddingTableStore>,
    /// Optional orthogonal `F_NOCACHE` tiered per-layer weight slab store owning pinned resident
    /// slabs and 2 ping-pong staging buffers (backing `ServingContract.slab_staging_allocation_ids`).
    tiered_slab_store: Option<TieredSlabStore>,
    /// Subset of `slab_staging_allocation_ids` referenced by `TensorDescriptor`,
    /// `TypedRelocation`, or `BufferCopy`/`BufferFill` ops, requiring resident slabs to be
    /// materialized into the staging buffer rather than zero-copy GPU-address-remapped.
    slab_staging_requires_copy: HashSet<u32>,
    /// Snapshot of `device.info().current_allocated_bytes` & `residency_set.allocated_bytes()`
    /// captured immediately after load completes (proves 0 B steady-state drift).
    pub post_load_residency_bytes: u64,
    pub post_load_device_allocated_bytes: u64,
    /// Non-fatal warning recorded if persisting the local `air64` fallback cache failed.
    pub fallback_cache_warning: Option<String>,
    sleeping: bool,
}

// SAFETY: NativeModel is moved once onto the dedicated P-core model worker thread and owned
// exclusively there. All inner Metal handles are `Send`.
unsafe impl Send for NativeModel {}

impl NativeModel {
    /// Load, verify, allocate, tune, relocate, and make resident a signed `ingot` core.
    ///
    /// **Zero `QuenchCompiler` / Zero shader JIT:** opens the authenticated `.mtl4archive`
    /// materialized in `VerifiedBlobCache` via `Device::open_archive`.
    pub fn load(authorized: &AuthorizedCore, config: ModelLoadConfig) -> Result<Self, ForgeError> {
        // 1. Select deployment & rank and validate PreparedContract.
        let dep = match &config.deployment_id {
            Some(id) => authorized
                .deployments()
                .iter()
                .find(|d| d.deployment.deployment_id == *id)
                .ok_or_else(|| ForgeError::Contract(format!("deployment `{id}` not found")))?,
            None => authorized
                .deployments()
                .first()
                .ok_or_else(|| ForgeError::Contract("core contains zero deployments".to_string()))?,
        };
        let deployment_id = dep.deployment.deployment_id.clone();
        let rank_body = dep
            .ranks
            .iter()
            .find(|r| r.rank == config.rank)
            .ok_or_else(|| {
                ForgeError::Contract(format!(
                    "rank {} not found in deployment `{deployment_id}`",
                    config.rank
                ))
            })?;
        let serving = dep
            .deployment
            .contract
            .clone()
            .ok_or_else(|| ForgeError::Contract("deployment missing ServingContract".to_string()))?;
        if serving.is_encode_only() {
            return Err(ForgeError::Contract(
                "stateless Encode-only cores are not yet supported by the autoregressive runtime"
                    .to_string(),
            ));
        }
        if serving.is_adapter_core() {
            return Err(ForgeError::Contract(
                "dynamic weight-patching adapter cores must be applied via superalloy_forge::AdapterController"
                    .to_string(),
            ));
        }
        let prepared = PreparedContract::new(
            serving.clone(),
            rank_body.allocations.clone(),
            rank_body.initializers.clone(),
        );
        prepared.validate()?;

        // 1b. When `--verify-weights` is requested, stream-verify SHA-256 of every payload
        //     via `container.hash_payload(&pid)` (4 MiB chunks) even if `.verified` cache exists.
        if config.verify_weights {
            verify_all_payload_hashes(authorized)?;
        }

        // 2. Open Metal 4 device & command queue.
        let device = Arc::new(Device::open(config.device_ordinal)?);
        let device_info = device.info()?;
        if !device_info.supports_metal4 {
            return Err(ForgeError::Capacity(format!(
                "device `{}` does not support Metal 4",
                device_info.name
            )));
        }
        let hw_id = superalloy_ingot::contract::validate_hardware_identity(
            &authorized.core_body().hardware_identity,
        )?;
        if hw_id.requires_apple10_nax() && !device_info.supports_apple10_nax {
            return Err(ForgeError::Capacity(format!(
                "device `{}` does not support Apple10 NAX required by hardware_identity `{}`",
                device_info.name,
                authorized.core_body().hardware_identity
            )));
        }
        let queue = device.create_queue("superalloy.forge.queue")?;

        // 3. Materialize & open authenticated `.mtl4archive` (ZERO QuenchCompiler on fast path;
        //    transparent air64 fallback + local disk cache on cross-Mac/OS mismatch).
        let blob_cache = VerifiedBlobCache::open(&config.cache_dir)?;
        let program_bundle = decode_program_bundle(authorized, rank_body)?;

        let mut archive_opt: Option<Archive> = None;
        let mut pipelines: Vec<Pipeline> = Vec::new();
        let mut fallback_cache_warning: Option<String> = None;
        if let Some(bundle) = &program_bundle {
            if !bundle.pipelines.is_empty() {
                let archive_path =
                    blob_cache.materialize_verified_archive(authorized, &deployment_id, config.rank)?;
                let archive = device.open_archive(&archive_path)?;
                for spec in &bundle.pipelines {
                    let pso = archive.load_pipeline(
                        &spec.fn_name,
                        &spec.archive_label,
                        spec.req_threads_x,
                        spec.support_icb,
                    )?;
                    pipelines.push(pso);
                }
                if let Err(err) = archive.flush_fallback_cache() {
                    fallback_cache_warning = Some(format!(
                        "failed to persist air64 fallback cache (continuing with in-memory pipelines): {err}"
                    ));
                }
                archive_opt = Some(archive);
            }
        }
        let pipeline_ptrs: Vec<*mut superalloy_quench::ffi::QuenchPipeline> =
            pipelines.iter().map(Pipeline::raw_ptr).collect();

        // 4. Allocate fixed 4-class CoreStorage (PersistentWeights, RetainedStorage, ScratchArena;
        //    skip Transient and any `slab_staging_allocation_ids` owned directly by `TieredSlabStore`
        //    when `tiered_slabs` is non-empty, preventing UMA double-allocation). Also collect any
        //    patchable weight allocation IDs upfront so they skip the read-only
        //    `PROT_READ | MAP_SHARED` `zero_copy_mmap` fast path and allocate writable Metal shared
        //    buffers (`zero_copy_mmap == false`).
        let slab_staging_ids = skipped_slab_staging_ids(&serving);
        let mut max_declared_slab_staging_bytes: usize = 0;
        let patchable_alloc_ids = collect_patchable_weight_alloc_ids(&config, &serving);
        let mut allocations: HashMap<u32, LiveAllocation> = HashMap::new();
        let mut scratch_alloc_ids: Vec<u32> = Vec::new();
        let mut draft_kv_ring_alloc_ids: Vec<u32> = Vec::new();
        let mut dflash_knorm_layers: usize = 0;
        let mut dynamic_specs: Vec<&Allocation> = Vec::new();
        let mut fixed_bytes: u64 = 0;

        for alloc in &rank_body.allocations {
            if slab_staging_ids.contains(&alloc.id) {
                // Backed directly by `TieredSlabStore`'s ping-pong staging slots; do NOT
                // allocate a separate GPU `MTLBuffer` here. Floor at 1 byte so any declared
                // staging ID guarantees dedicated 16 KiB-aligned staging buffers (never aliasing
                // pinned resident weight buffers even if all slabs are pinned).
                let nbytes = usize::try_from(alloc.nbytes.max(1)).map_err(|_| {
                    ForgeError::Capacity(format!(
                        "slab staging allocation `{}` size ({}) overflows usize",
                        alloc.name, alloc.nbytes
                    ))
                })?;
                max_declared_slab_staging_bytes = max_declared_slab_staging_bytes.max(nbytes);
                continue;
            }
            let class = StorageClass::try_from(alloc.storage_class).map_err(|_| {
                ForgeError::Contract(format!("unknown storage_class {}", alloc.storage_class))
            })?;
            if class == StorageClass::Transient {
                // Transient preparation pools are never resident during serving.
                continue;
            }
            if alloc.sizing.is_some() {
                dynamic_specs.push(alloc);
                continue;
            }
            let allow_zero_copy_mmap =
                allow_zero_copy_mmap_for_alloc(&config, &patchable_alloc_ids, alloc.id);
            let live = allocate_fixed_buffer(
                &device,
                alloc,
                class,
                &rank_body.initializers,
                authorized,
                allow_zero_copy_mmap,
            )?;
            fixed_bytes = fixed_bytes.saturating_add(live.buffer.allocated_size());
            if class == StorageClass::ScratchArena {
                scratch_alloc_ids.push(alloc.id);
            }
            if alloc.name == "state.draft_kv_ring_k" || alloc.name == "state.draft_kv_ring_v" {
                draft_kv_ring_alloc_ids.push(alloc.id);
            }
            if alloc.name.starts_with("draft.dflash2.L") && alloc.name.ends_with(".k_norm") {
                dflash_knorm_layers += 1;
            }
            allocations.insert(alloc.id, live);
        }

        // 4b. Open auxiliary EmbeddingTableStore (PLE / n-gram tables) BEFORE dynamic KV sizing so
        //     its exact committed host RAM (row_cache + resident_scales + staging + Ram tables) is
        //     subtracted inside `plan_dynamic_sizing()` and KV cache never over-commits UMA!
        //     Distributed follower ranks (`skip_embedding_store == true`) receive gathered rows via
        //     data-plane broadcast from rank 0 and skip opening local shards (`0 B` embedding RAM).
        let embedding_store = if config.skip_embedding_store {
            None
        } else {
            open_embedding_store_if_configured(
                &serving,
                &allocations,
                authorized,
                &config,
                &device,
                archive_opt.as_ref(),
            )?
        };
        if embedding_store
            .as_ref()
            .is_some_and(|s| s.suple002_gpu_decoder().is_some())
        {
            if let Some(archive) = archive_opt.as_ref() {
                if let Err(err) = archive.flush_fallback_cache() {
                    if fallback_cache_warning.is_none() {
                        fallback_cache_warning = Some(format!(
                            "failed to persist air64 fallback cache (continuing with in-memory pipelines): {err}"
                        ));
                    }
                }
            }
        }
        let embedding_host_ram_bytes = embedding_store
            .as_ref()
            .map(EmbeddingTableStore::host_ram_bytes)
            .unwrap_or(0);

        // 4c. Open orthogonal `TieredSlabStore` BEFORE dynamic KV sizing so resident slab buffers
        //     and the 2 ping-pong staging buffers are accurately counted in `fixed_bytes` (with
        //     ZERO duplicate allocation for `slab_staging_allocation_ids`).
        let tiered_slab_store = if !serving.tiered_slabs.is_empty() {
            let slab_dir = config
                .tiered_slab_dir
                .clone()
                .unwrap_or_else(|| authorized.container().root_dir().to_path_buf());
            let mut slab_cfg = config.tiered_slab_config;
            if config.verify_weights {
                slab_cfg.verify_on_open = true;
            }
            let store = TieredSlabStore::open_with_min_staging(
                &device,
                &slab_dir,
                &serving.tiered_slabs,
                slab_cfg,
                max_declared_slab_staging_bytes,
            )?;
            fixed_bytes = fixed_bytes.saturating_add(store.total_gpu_bytes());
            Some(store)
        } else {
            None
        };

        // 5. Compute dynamic STATE_ROWS & KV_PAGES sizing respecting `--memory-limit`,
        //    `--kv-cache-limit`, `--max-concurrency`, auxiliary embedding host RAM, and Apple Silicon UMA headroom.
        let mut sizing = plan_dynamic_sizing(
            &serving,
            &dynamic_specs,
            &device_info,
            fixed_bytes,
            embedding_host_ram_bytes,
            &config,
        )?;

        // 6. Allocate dynamic STATE_ROWS (ContinuationPool, row 0 explicitly zeroed) & KV_PAGES planes.
        let mut state_row_alloc_ids: Vec<u32> = Vec::new();
        let mut kv_page_alloc_ids: Vec<u32> = Vec::new();

        for alloc in &dynamic_specs {
            let dyn_sizing = alloc.sizing.expect("checked is_some");
            let group = DynamicCapacityGroup::try_from(dyn_sizing.group).map_err(|_| {
                ForgeError::Contract(format!("unknown dynamic group {}", dyn_sizing.group))
            })?;
            let (count, is_state) = match group {
                DynamicCapacityGroup::StateRows => (u64::from(sizing.total_state_rows), true),
                DynamicCapacityGroup::KvPages => (u64::from(sizing.total_kv_pages), false),
                DynamicCapacityGroup::Unspecified => {
                    return Err(ForgeError::Contract(
                        "DynamicCapacityGroup::Unspecified".to_string(),
                    ));
                }
            };
            let logical_bytes = count
                .checked_mul(dyn_sizing.unit_bytes)
                .ok_or_else(|| ForgeError::Capacity("dynamic allocation byte overflow".to_string()))?;
            let alloc_len = align_up(logical_bytes.max(256) as usize, PAGE_SIZE_BYTES);
            let mut buffer = device.alloc_buffer(alloc_len)?;
            // Zero-initialize ContinuationPool (row 0 = immutable zeroed null row) & KV planes.
            buffer.as_bytes_mut().fill(0);

            if is_state {
                state_row_alloc_ids.push(alloc.id);
            } else {
                kv_page_alloc_ids.push(alloc.id);
            }
            allocations.insert(
                alloc.id,
                LiveAllocation {
                    id: alloc.id,
                    name: alloc.name.clone(),
                    storage_class: StorageClass::RetainedStorage,
                    dynamic_group: Some(group),
                    unit_bytes: dyn_sizing.unit_bytes,
                    logical_bytes,
                    zero_copy_mmap: false,
                    buffer,
                },
            );
        }

        // 7. Create all declared `MTLTensor` handles (single-plane & multi-plane UE8M0).
        let slab_staging_bufs =
            build_slab_staging_buffer_map(&serving, tiered_slab_store.as_ref())?;
        let mut tensors: HashMap<u32, Tensor> = HashMap::new();
        for td in &serving.tensors {
            let tensor = build_live_tensor(&device, td, &allocations, &slab_staging_bufs)?;
            tensors.insert(td.id, tensor);
        }

        // 8. Apply all TypedRelocation patches (`GpuAddress64` / `TensorResourceId64`) into live buffers.
        apply_typed_relocations(
            &rank_body.allocations,
            &mut allocations,
            &slab_staging_bufs,
            &tensors,
        )?;

        // 9. Resolve ABI 6 transport buffer locations & allocate fallback completion buffer if needed.
        let transport = resolve_transport_layout(&serving, &allocations);
        let fallback_completion_buf = if transport.completion_records_alloc.is_none() {
            let words = 2 * transport.lane_capacity * (16 + transport.completion_token_capacity);
            let byte_len = align_up(words * 8, 256);
            let mut buf = device.alloc_buffer(byte_len)?;
            buf.as_bytes_mut().fill(0);
            Some(buf)
        } else {
            None
        };

        // 10. Register EVERY buffer, tensor, and pipeline on a queue-level `MTLResidencySet`.
        let slab_bufs: Vec<&Buffer> = tiered_slab_store
            .as_ref()
            .map(TieredSlabStore::all_buffers)
            .unwrap_or_default();
        let total_res_items =
            (allocations.len() + slab_bufs.len() + tensors.len() + pipelines.len() + 2) as u32;
        let residency_set =
            device.create_residency_set(total_res_items.max(16), "superalloy.forge.residency")?;
        {
            let mut buf_refs: Vec<&Buffer> = allocations.values().map(|a| &a.buffer).collect();
            buf_refs.extend(slab_bufs.iter().copied());
            if let Some(fb) = &fallback_completion_buf {
                buf_refs.push(fb);
            }
            if !buf_refs.is_empty() {
                residency_set.add_buffers(&buf_refs)?;
            }
            let tensor_refs: Vec<&Tensor> = tensors.values().collect();
            if !tensor_refs.is_empty() {
                residency_set.add_tensors(&tensor_refs)?;
            }
            let pso_refs: Vec<&Pipeline> = pipelines.iter().collect();
            if !pso_refs.is_empty() {
                residency_set.add_pipelines(&pso_refs)?;
            }
            residency_set.commit()?;
            residency_set.request_residency()?;
            queue.add_residency_set(&residency_set)?;
        }

        // 11. Rebase symbolic programs onto live GPU addresses / MTLResourceIDs.
        let serialized_by_name: HashMap<&str, &SerializedProgram> = program_bundle
            .as_ref()
            .map(|b| b.programs.iter().map(|p| (p.name.as_str(), p)).collect())
            .unwrap_or_default();

        // 12. Execute any `StartupTuningProgram`s once at load time and validate status == 0.
        if !serving.startup_tuning.is_empty() {
            let tune_alloc = device.create_allocator("superalloy.forge.startup_tune.alloc")?;
            let tune_cb = device.create_command_buffer("superalloy.forge.startup_tune.cb")?;
            let tune_ev = device.create_shared_event(0)?;
            let mut tune_seq = 0u64;

            for tp in &serving.startup_tuning {
                if let Some(sym_prog) = serialized_by_name.get(tp.name.as_str()) {
                    let (live_prog, startup_collectives) = rebase_symbolic_program(
                        sym_prog,
                        &allocations,
                        &slab_staging_bufs,
                        &tensors,
                        pipelines.len(),
                    )?;
                    if !startup_collectives.is_empty() {
                        return Err(ForgeError::Contract(format!(
                            "StartupTuning `{}` cannot contain SymbolicOp::Collective ops",
                            tp.name
                        )));
                    }
                    tune_seq += 1;
                    queue.submit_program_raw(
                        &tune_alloc,
                        &[tune_cb.raw_ptr()],
                        config.ops_per_cb_split,
                        &pipeline_ptrs,
                        &live_prog,
                        None,
                        Some((&tune_ev, tune_seq)),
                        None,
                    )?;
                    tune_ev.wait(tune_seq, 30_000)?;
                    tune_alloc.reset()?;
                }
                // Validate int32[1] status == 0.
                let status_alloc = allocations.get(&tp.status_allocation_id).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "StartupTuning `{}` missing status allocation {}",
                        tp.name, tp.status_allocation_id
                    ))
                })?;
                let off = tp.status_offset as usize;
                let bytes = status_alloc.buffer.as_bytes();
                if off + 4 > bytes.len() {
                    return Err(ForgeError::Contract(format!(
                        "StartupTuning `{}` status offset {off} out of bounds",
                        tp.name
                    )));
                }
                let status = i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                if status != 0 {
                    return Err(ForgeError::Contract(format!(
                        "StartupTuning `{}` failed with non-zero status {status}",
                        tp.name
                    )));
                }
            }
        }

        // 13. Build the rebased serving Program catalog matching every `GraphContract`.
        let mut programs = Vec::with_capacity(serving.graphs.len());
        let mut program_index_by_name = HashMap::with_capacity(serving.graphs.len());
        for graph in &serving.graphs {
            let kind = ProgramKind::try_from(graph.kind).map_err(|_| {
                ForgeError::Contract(format!(
                    "graph `{}` has unknown ProgramKind {}",
                    graph.name, graph.kind
                ))
            })?;
            let (
                quench_program,
                collective_stages,
                embedding_pipeline_stages,
                fused_draft_ready_op,
                fused_draft_tokens_binding,
            ) = if let Some(sym_prog) = serialized_by_name.get(graph.name.as_str()) {
                let (qp, coll_stages) = rebase_symbolic_program(
                    sym_prog,
                    &allocations,
                    &slab_staging_bufs,
                    &tensors,
                    pipelines.len(),
                )?;
                let (stages, ready_op, dt_binding) = if coll_stages.is_empty() {
                    let stages =
                        compute_embedding_pipeline_stages(graph, sym_prog, &serving.tensors);
                    let fused = compute_fused_draft_ready_op(
                        graph,
                        sym_prog,
                        &serving.tensors,
                        &stages,
                    );
                    let (ready_op, dt_binding) = match fused {
                        Some((op, binding)) => (Some(op), Some(binding)),
                        None => (None, None),
                    };
                    (stages, ready_op, dt_binding)
                } else {
                    (Vec::new(), None, None)
                };
                (qp, coll_stages, stages, ready_op, dt_binding)
            } else {
                // Rebase any graph-level symbolic arg bindings (validated contract metadata).
                validate_graph_arg_bindings(graph, &allocations, &slab_staging_bufs, &tensors)?;
                (Program::new(), Vec::new(), Vec::new(), None, None)
            };
            let idx = programs.len();
            program_index_by_name.insert(graph.name.clone(), idx);
            programs.push(PreparedProgram {
                contract: graph.clone(),
                kind,
                quench_program,
                collective_stages,
                embedding_pipeline_stages,
                fused_draft_ready_op,
                fused_draft_tokens_binding,
            });
        }
        let speculative_draft_pair =
            pair_speculative_draft_programs(&programs, &program_index_by_name)?;
        // Paired Wave-5 `<name>__draft` + `<name>` programs keep 2-phase auxiliary draft execution;
        // clear fused mailbox metadata if a paired verify program also declared DraftTokens.
        for (prog, paired_draft) in programs.iter_mut().zip(speculative_draft_pair.iter()) {
            if paired_draft.is_some() {
                prog.fused_draft_ready_op = None;
                prog.fused_draft_tokens_binding = None;
            }
        }
        let mut vision_programs: Vec<(usize, u64)> = programs
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == ProgramKind::Vision)
            .map(|(i, p)| (i, p.contract.token_capacity))
            .collect();
        vision_programs.sort_by_key(|&(i, cap)| (cap, i));

        let mut draft_kv_ring_state_rows: u32 = sizing.total_state_rows;
        for alloc in &dynamic_specs {
            let dyn_s = alloc.sizing.expect("checked is_some");
            if DynamicCapacityGroup::try_from(dyn_s.group) == Ok(DynamicCapacityGroup::StateRows)
                && dyn_s.maximum > 0
            {
                draft_kv_ring_state_rows = dyn_s.maximum.min(u64::from(u32::MAX)) as u32;
                break;
            }
        }
        let draft_kv_ring_layers: usize = if dflash_knorm_layers > 0 {
            dflash_knorm_layers
        } else {
            match serving.speculative.as_ref().map(|s| s.normalized_method()) {
                Some("mtp") => 1,
                Some("dflash2") => serving
                    .speculative
                    .as_ref()
                    .map(|s| s.target_layer_ids.len())
                    .unwrap_or(0),
                _ => 0,
            }
        };

        // H6: include per-row `state.draft_kv_ring_{k,v}` bytes in `sizing.state_row_bytes` so
        // `CacheGeometry.row_bytes`, `read_state_row_bytes`, and `write_state_row_bytes` agree.
        let mut draft_ring_row_bytes: u64 = 0;
        if !draft_kv_ring_alloc_ids.is_empty()
            && draft_kv_ring_layers > 0
            && draft_kv_ring_state_rows > 0
        {
            let divisor = draft_kv_ring_layers.saturating_mul(draft_kv_ring_state_rows as usize);
            if divisor > 0 {
                for &id in &draft_kv_ring_alloc_ids {
                    if let Some(alloc) = allocations.get(&id) {
                        let logical = alloc.logical_bytes as usize;
                        if logical > 0 && logical % divisor == 0 && logical <= alloc.buffer.len() {
                            let row_stride = logical / divisor;
                            draft_ring_row_bytes = draft_ring_row_bytes
                                .saturating_add((draft_kv_ring_layers * row_stride) as u64);
                        }
                    }
                }
            }
        }
        sizing.state_row_bytes = sizing.state_row_bytes.saturating_add(draft_ring_row_bytes);

        let post_load_residency_bytes = residency_set.allocated_bytes();
        let post_load_device_allocated_bytes = device.info()?.current_allocated_bytes;
        let slab_staging_requires_copy = compute_slab_staging_copy_required_ids(
            &serving,
            &rank_body.allocations,
            program_bundle.as_ref(),
        );
        drop(slab_bufs);
        drop(slab_staging_bufs);

        Ok(Self {
            device,
            device_info,
            queue,
            contract: prepared,
            deployment_id,
            rank: config.rank,
            sizing,
            transport,
            config,
            _archive: archive_opt,
            pipelines,
            pipeline_ptrs,
            allocations,
            scratch_alloc_ids,
            state_row_alloc_ids,
            kv_page_alloc_ids,
            draft_kv_ring_alloc_ids,
            draft_kv_ring_layers,
            draft_kv_ring_state_rows,
            tensors,
            residency_set,
            programs,
            program_index_by_name,
            speculative_draft_pair,
            vision_programs,
            fallback_completion_buf,
            embedding_store,
            tiered_slab_store,
            slab_staging_requires_copy,
            post_load_residency_bytes,
            post_load_device_allocated_bytes,
            fallback_cache_warning,
            sleeping: false,
        })
    }

    pub fn tiered_slab_store(&self) -> Option<&TieredSlabStore> {
        self.tiered_slab_store.as_ref()
    }

    #[inline]
    pub fn slab_staging_allocation_ids(&self) -> &[u32] {
        &self.contract.serving.slab_staging_allocation_ids
    }

    #[inline]
    pub fn slab_staging_requires_copy(&self, alloc_id: u32) -> bool {
        self.slab_staging_requires_copy.contains(&alloc_id)
    }

    pub fn tiered_slab_gpu_bytes(&self) -> u64 {
        self.tiered_slab_store
            .as_ref()
            .map(TieredSlabStore::total_gpu_bytes)
            .unwrap_or(0)
    }

    pub fn embedding_store(&self) -> Option<&EmbeddingTableStore> {
        self.embedding_store.as_ref()
    }

    pub fn embedding_store_mut(&mut self) -> Option<&mut EmbeddingTableStore> {
        self.embedding_store.as_mut()
    }

    pub fn embedding_host_ram_bytes(&self) -> u64 {
        self.embedding_store
            .as_ref()
            .map(EmbeddingTableStore::host_ram_bytes)
            .unwrap_or(0)
    }

    pub fn max_ngram_order(&self) -> usize {
        self.embedding_store
            .as_ref()
            .map(EmbeddingTableStore::max_ngram_order)
            .unwrap_or_else(|| {
                self.contract
                    .serving
                    .embedding_tables
                    .iter()
                    .map(|t| t.ngram_max_order.max(1) as usize)
                    .max()
                    .unwrap_or(1)
            })
    }

    pub fn contract(&self) -> &PreparedContract {
        &self.contract
    }

    /// Look up a live Metal 4 buffer by signed `Allocation.id`.
    #[inline]
    pub fn buffer(&self, alloc_id: u32) -> Option<&Buffer> {
        self.allocations.get(&alloc_id).map(|a| &a.buffer)
    }

    /// Verify that live allocation `alloc_id` exists and is backed by a writable Metal shared
    /// buffer (`zero_copy_mmap == false`).
    ///
    /// `PROT_READ | MAP_SHARED` zero-copy mmaps cannot be CPU-restored or GPU-patched without
    /// SIGSEGV or corrupting the signed ingot file.
    pub fn ensure_buffer_writable(&self, alloc_id: u32) -> Result<(), ForgeError> {
        let live = self.allocations.get(&alloc_id).ok_or_else(|| {
            ForgeError::Contract(format!(
                "NativeModel missing live Metal 4 buffer for allocation id {alloc_id}"
            ))
        })?;
        if live.zero_copy_mmap {
            return Err(ForgeError::Contract(format!(
                "allocation `{}` (id={alloc_id}) is backed by a read-only zero_copy_mmap (`PROT_READ | MAP_SHARED` mappings cannot be CPU-restored or GPU-patched without SIGSEGV or corrupting the signed ingot file; reload NativeModel with writable_persistent_weights or patchable_weight_alloc_ids)",
                live.name
            )));
        }
        Ok(())
    }

    /// Exclusive mutable lookup of a live writable Metal 4 buffer by signed `Allocation.id`.
    ///
    /// Requiring `&mut self` statically guarantees via Rust's borrow checker that no
    /// concurrent inference readers exist while the buffer is mutated. Returns `None` for
    /// read-only `zero_copy_mmap` buffers (`PROT_READ | MAP_SHARED` zero-copy mmaps cannot be
    /// CPU-restored or GPU-patched without SIGSEGV or corrupting the signed ingot file).
    #[inline]
    pub fn buffer_mut(&mut self, alloc_id: u32) -> Option<&mut Buffer> {
        self.allocations
            .get_mut(&alloc_id)
            .filter(|a| !a.zero_copy_mmap)
            .map(|a| &mut a.buffer)
    }

    /// Restore `[byte_offset, byte_offset + byte_length)` of base weight allocation `alloc_id`
    /// directly from an authenticated [`superalloy_ingot::IngotContainer`] via `F_NOCACHE`
    /// direct `pread` using safe exclusive `&mut [u8]` buffer access.
    ///
    /// Fails closed with [`ForgeError::Contract`] if the live buffer is backed by a read-only
    /// `zero_copy_mmap` (`PROT_READ | MAP_SHARED` zero-copy mmaps cannot be CPU-restored or
    /// GPU-patched without SIGSEGV or corrupting the signed ingot file).
    pub fn restore_base_span_from_container(
        &mut self,
        container: &superalloy_ingot::IngotContainer,
        alloc_id: u32,
        byte_offset: u64,
        byte_length: u64,
    ) -> Result<(), ForgeError> {
        let alloc = self
            .contract
            .allocations
            .iter()
            .find(|a| a.id == alloc_id)
            .ok_or_else(|| {
                ForgeError::Contract(format!(
                    "NativeModel unknown base allocation id {alloc_id}"
                ))
            })?;
        self.ensure_buffer_writable(alloc_id)?;
        let live = self.allocations.get_mut(&alloc_id).ok_or_else(|| {
            ForgeError::Contract(format!(
                "NativeModel missing live Metal 4 buffer for allocation id {alloc_id}"
            ))
        })?;
        let start = usize::try_from(byte_offset).map_err(|_| {
            ForgeError::InvalidRequest("base restore byte_offset exceeds usize".to_string())
        })?;
        let len = usize::try_from(byte_length).map_err(|_| {
            ForgeError::InvalidRequest("base restore byte_length exceeds usize".to_string())
        })?;
        let end = start.checked_add(len).ok_or_else(|| {
            ForgeError::InvalidRequest("base restore range overflow".to_string())
        })?;
        if end > live.buffer.len() {
            return Err(ForgeError::Contract(format!(
                "base restore span [{start}, {end}) exceeds live buffer len {} for alloc {alloc_id}",
                live.buffer.len()
            )));
        }
        crate::adapter::restore_span_from_ingot_container(
            alloc,
            &self.contract.initializers,
            container,
            byte_offset,
            &mut live.buffer.as_bytes_mut()[start..end],
        )
    }

    /// Exclusively apply a cohort of dynamic weight-patching adapters (or unload all adapters
    /// when `cohort` is empty) on this quiescent [`NativeModel`].
    ///
    /// Taking `&mut self` statically enforces via Rust's borrow checker that NO concurrent
    /// inference command buffers can be encoding or reading `self` while base weights are
    /// restored or patched. When owned by a [`crate::ProgramExecutor`], call
    /// [`crate::ProgramExecutor::apply_adapter_cohort`] instead so in-flight GPU quiescence
    /// (`is_strictly_idle()`) is also verified dynamically.
    pub fn apply_adapter_cohort(
        &mut self,
        controller: &mut crate::adapter::AdapterController,
        base_container: &superalloy_ingot::IngotContainer,
        cohort: &[crate::adapter::LoadedAdapterInput<'_>],
    ) -> Result<crate::adapter::AdapterSwitchReport, ForgeError> {
        let mut host = crate::adapter::NativeModelAdapterHost::new(self, base_container);
        controller.apply_cohort(&mut host, cohort)
    }

    /// Exclusively restore all adapter-mutated base weight spans on this quiescent [`NativeModel`].
    pub fn restore_all_adapters(
        &mut self,
        controller: &mut crate::adapter::AdapterController,
        base_container: &superalloy_ingot::IngotContainer,
    ) -> Result<crate::adapter::AdapterSwitchReport, ForgeError> {
        let mut host = crate::adapter::NativeModelAdapterHost::new(self, base_container);
        controller.restore_all(&mut host)
    }

    pub fn serving_contract(&self) -> &ServingContract {
        &self.contract.serving
    }

    pub fn core_parameters(&self) -> &[CoreParameterSpec] {
        &self.contract.serving.core_parameters
    }

    pub fn programs(&self) -> &[PreparedProgram] {
        &self.programs
    }

    pub fn program_by_name(&self, name: &str) -> Option<&PreparedProgram> {
        self.program_index_by_name
            .get(name)
            .and_then(|&i| self.programs.get(i))
    }

    pub fn program_index(&self, name: &str) -> Option<usize> {
        self.program_index_by_name.get(name).copied()
    }

    /// Return the paired `ProgramKind::SpeculativeDraft` (`<name>__draft`) program index
    /// for a `ProgramKind::Speculative` verify program, if one is declared in this core.
    #[inline]
    pub fn speculative_draft_program(&self, verify_program_index: usize) -> Option<usize> {
        self.speculative_draft_pair
            .get(verify_program_index)
            .copied()
            .flatten()
    }

    /// Return whether any `ProgramKind::Vision` auxiliary program is declared in this core.
    #[inline]
    pub fn has_vision_program(&self) -> bool {
        !self.vision_programs.is_empty()
    }

    /// Return the index of the largest-capacity declared `ProgramKind::Vision` auxiliary program, if any.
    #[inline]
    pub fn vision_program_index(&self) -> Option<usize> {
        self.vision_programs.last().map(|&(idx, _)| idx)
    }

    /// Select the smallest declared `ProgramKind::Vision` auxiliary program whose `token_capacity`
    /// accommodates `total_patches`, falling back to the largest declared vision program when
    /// `total_patches` is absent/zero or exceeds all declared buckets.
    #[inline]
    pub fn vision_program_index_for_patches(&self, total_patches: Option<u64>) -> Option<usize> {
        select_vision_program_index(&self.vision_programs, total_patches)
    }

    /// Resolve a prepared diffusion program (`DiffusionEncode`, `DiffusionDenoise`, or
    /// `DiffusionDecode`) covering `bucket_index`. Prefers a static bucket-pinned program
    /// (`media_bucket_index == Some(bucket_index)`), falling back to a dynamic-bucket program
    /// (`media_bucket_index == None`).
    pub fn diffusion_program_index(&self, kind: ProgramKind, bucket_index: u32) -> Option<usize> {
        if let Some((idx, _)) = self
            .programs
            .iter()
            .enumerate()
            .find(|(_, p)| p.kind == kind && p.contract.media_bucket_index == Some(bucket_index))
        {
            return Some(idx);
        }
        self.programs
            .iter()
            .enumerate()
            .find(|(_, p)| p.kind == kind && p.contract.media_bucket_index.is_none())
            .map(|(idx, _)| idx)
    }

    /// Resolve `(alloc_id, feature_slots, feature_row_bytes)` for `state.vision_features` when
    /// the core declares vision feature staging with a positive, evenly divisible slot count.
    pub fn vision_features_layout(&self) -> Option<(u32, usize, usize)> {
        let vis = self.contract.serving.vision.as_ref()?;
        let slots = usize::try_from(vis.feature_slots).ok()?;
        if slots == 0 {
            return None;
        }
        let alloc = self.allocation_by_name("state.vision_features")?;
        let logical = usize::try_from(alloc.logical_bytes).ok()?;
        if logical == 0 || logical > alloc.buffer.len() || logical % slots != 0 {
            return None;
        }
        Some((alloc.id, slots, logical / slots))
    }

    /// Append the first `num_features` rows from `state.vision_features` (UMA shared memory) into
    /// `dst` after an auxiliary `ProgramKind::Vision` micro-batch completes.
    pub fn read_vision_features_prefix(
        &self,
        num_features: usize,
        dst: &mut Vec<u8>,
    ) -> Result<(), ForgeError> {
        if num_features == 0 {
            return Ok(());
        }
        let (alloc_id, slots, row_bytes) = self.vision_features_layout().ok_or_else(|| {
            ForgeError::Contract(
                "state.vision_features layout unavailable for micro-batched Vision stitching"
                    .to_string(),
            )
        })?;
        if num_features > slots {
            return Err(ForgeError::Capacity(format!(
                "vision micro-batch feature count {num_features} exceeds feature_slots {slots}"
            )));
        }
        let nbytes = num_features.checked_mul(row_bytes).ok_or_else(|| {
            ForgeError::Capacity("vision feature byte size overflow".to_string())
        })?;
        let alloc = self.allocations.get(&alloc_id).ok_or_else(|| {
            ForgeError::Contract(format!("state.vision_features allocation {alloc_id} missing"))
        })?;
        let src = alloc.buffer.as_bytes();
        if nbytes > src.len() {
            return Err(ForgeError::Capacity(format!(
                "vision feature read ({nbytes} B) exceeds buffer size ({} B)",
                src.len()
            )));
        }
        dst.extend_from_slice(&src[..nbytes]);
        Ok(())
    }

    /// Write concatenated micro-batched vision features back into `state.vision_features[0..]`
    /// on Apple Silicon UMA before text prefill chunks scatter them.
    pub fn write_vision_features_prefix(&mut self, bytes: &[u8]) -> Result<(), ForgeError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let (alloc_id, slots, row_bytes) = self.vision_features_layout().ok_or_else(|| {
            ForgeError::Contract(
                "state.vision_features layout unavailable for micro-batched Vision commit"
                    .to_string(),
            )
        })?;
        let max_bytes = slots.checked_mul(row_bytes).ok_or_else(|| {
            ForgeError::Capacity("vision feature capacity overflow".to_string())
        })?;
        if bytes.len() > max_bytes {
            return Err(ForgeError::Capacity(format!(
                "assembled vision features ({} B) exceed state.vision_features capacity ({max_bytes} B)",
                bytes.len()
            )));
        }
        let alloc = self.allocations.get_mut(&alloc_id).ok_or_else(|| {
            ForgeError::Contract(format!("state.vision_features allocation {alloc_id} missing"))
        })?;
        let dst = alloc.buffer.as_bytes_mut();
        if bytes.len() > dst.len() {
            return Err(ForgeError::Capacity(format!(
                "assembled vision features ({} B) exceed buffer size ({} B)",
                bytes.len(),
                dst.len()
            )));
        }
        dst[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    /// Borrow `&EmbeddingTableStore` together with pairwise-disjoint writable UMA byte slices
    /// into live `MTLBuffer` allocations (zero intermediate staging buffer growth or double-copy).
    ///
    /// Validates every `(allocation_id, byte_offset, len)` span for existence, bounds, and
    /// strict pairwise non-overlap before invoking `f`. Caller must guarantee no GPU work is
    /// concurrently reading or writing the targeted spans.
    pub fn with_embedding_store_and_disjoint_alloc_slices_mut<F, R>(
        &mut self,
        spans: &[(u32, u64, usize)],
        f: F,
    ) -> Result<R, ForgeError>
    where
        F: FnOnce(&EmbeddingTableStore, &mut [&mut [u8]]) -> Result<R, ForgeError>,
    {
        let store = self.embedding_store.as_ref().ok_or_else(|| {
            ForgeError::Contract("EmbeddingTableStore is not open on NativeModel".to_string())
        })?;

        // Validate every span and collect resolved `(alloc_id, start, end, raw_ptr)` entries.
        let mut resolved: Vec<(u32, usize, usize, *mut u8)> = Vec::with_capacity(spans.len());
        for &(alloc_id, byte_offset, len) in spans {
            if len == 0 {
                resolved.push((alloc_id, 0, 0, std::ptr::NonNull::dangling().as_ptr()));
                continue;
            }
            let alloc = self.allocations.get(&alloc_id).ok_or_else(|| {
                ForgeError::Contract(format!("allocation {alloc_id} not found"))
            })?;
            let start = usize::try_from(byte_offset).map_err(|_| {
                ForgeError::Capacity(format!(
                    "allocation `{}` (id={alloc_id}) byte_offset {byte_offset} overflow",
                    alloc.name
                ))
            })?;
            let end = start.checked_add(len).ok_or_else(|| {
                ForgeError::Capacity(format!(
                    "allocation `{}` (id={alloc_id}) write range overflow",
                    alloc.name
                ))
            })?;
            if end > alloc.buffer.len() {
                return Err(ForgeError::Contract(format!(
                    "direct UMA span [{start}, {end}) exceeds allocation `{}` length {}",
                    alloc.name,
                    alloc.buffer.len()
                )));
            }
            // Verify strict pairwise disjointness against all prior non-empty spans on same alloc.
            for &(prev_id, prev_start, prev_end, _) in &resolved {
                if prev_id == alloc_id && prev_start < prev_end && start < prev_end && prev_start < end
                {
                    return Err(ForgeError::Contract(format!(
                        "overlapping direct UMA embedding spans on allocation {alloc_id}: [{prev_start}..{prev_end}) vs [{start}..{end})"
                    )));
                }
            }
            let base = alloc.buffer.contents_ptr();
            if base.is_null() {
                return Err(ForgeError::Contract(format!(
                    "allocation `{}` (id={alloc_id}) has null UMA contents pointer",
                    alloc.name
                )));
            }
            // SAFETY: `start < end <= alloc.buffer.len()`, so `base.add(start)` is in-bounds.
            let ptr = unsafe { base.add(start) };
            resolved.push((alloc_id, start, end, ptr));
        }

        // SAFETY: `&mut self` grants exclusive access to `self.allocations` (disjoint from
        // `&self.embedding_store`), every span is verified in-bounds and pairwise non-overlapping,
        // and the mutable slices live strictly inside this call.
        let mut slices: Vec<&mut [u8]> = resolved
            .iter()
            .map(|&(_id, start, end, ptr)| {
                let len = end - start;
                if len == 0 {
                    &mut [][..]
                } else {
                    unsafe { std::slice::from_raw_parts_mut(ptr, len) }
                }
            })
            .collect();
        f(store, &mut slices)
    }

    /// Copy `src` directly into a live shared UMA allocation at `byte_offset` (zero staging copy).
    pub fn write_allocation_bytes(
        &mut self,
        allocation_id: u32,
        byte_offset: u64,
        src: &[u8],
    ) -> Result<(), ForgeError> {
        let alloc = self.allocations.get_mut(&allocation_id).ok_or_else(|| {
            ForgeError::Contract(format!("allocation {allocation_id} not found"))
        })?;
        let start = usize::try_from(byte_offset).map_err(|_| {
            ForgeError::Capacity(format!(
                "allocation `{}` (id={allocation_id}) byte_offset {byte_offset} overflow",
                alloc.name
            ))
        })?;
        let end = start.checked_add(src.len()).ok_or_else(|| {
            ForgeError::Capacity(format!(
                "allocation `{}` (id={allocation_id}) write range overflow",
                alloc.name
            ))
        })?;
        let dst = alloc.buffer.as_bytes_mut();
        if end > dst.len() {
            return Err(ForgeError::Contract(format!(
                "write [{start}, {end}) exceeds allocation `{}` length {}",
                alloc.name,
                dst.len()
            )));
        }
        dst[start..end].copy_from_slice(src);
        Ok(())
    }

    /// Copy `dst.len()` bytes from a live UMA allocation at `byte_offset` into `dst` (zero heap alloc).
    pub fn read_allocation_into(
        &self,
        allocation_id: u32,
        byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), ForgeError> {
        let alloc = self.allocations.get(&allocation_id).ok_or_else(|| {
            ForgeError::Contract(format!("allocation {allocation_id} missing"))
        })?;
        let start = usize::try_from(byte_offset).map_err(|_| {
            ForgeError::Capacity(format!(
                "allocation `{}` (id={allocation_id}) byte_offset {byte_offset} overflow",
                alloc.name
            ))
        })?;
        let end = start.checked_add(dst.len()).ok_or_else(|| {
            ForgeError::Capacity(format!(
                "allocation `{}` (id={allocation_id}) read range overflow",
                alloc.name
            ))
        })?;
        let bytes = alloc.buffer.as_bytes();
        if end > bytes.len() {
            return Err(ForgeError::Capacity(format!(
                "allocation `{}` (id={allocation_id}) read [{start}..{end}) exceeds len {}",
                alloc.name,
                bytes.len()
            )));
        }
        dst.copy_from_slice(&bytes[start..end]);
        Ok(())
    }

    /// Read `len` bytes from a live UMA allocation at `byte_offset`.
    pub fn read_allocation_bytes(
        &self,
        allocation_id: u32,
        byte_offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, ForgeError> {
        let mut out = vec![0u8; len];
        self.read_allocation_into(allocation_id, byte_offset, &mut out)?;
        Ok(out)
    }

    pub fn pipeline_ptrs(&self) -> &[*mut superalloy_quench::ffi::QuenchPipeline] {
        &self.pipeline_ptrs
    }

    pub fn allocation(&self, id: u32) -> Option<&LiveAllocation> {
        self.allocations.get(&id)
    }

    pub fn allocation_mut(&mut self, id: u32) -> Option<&mut LiveAllocation> {
        self.allocations.get_mut(&id)
    }

    pub fn allocation_by_name(&self, name: &str) -> Option<&LiveAllocation> {
        self.allocations.values().find(|a| a.name == name)
    }

    pub fn allocation_by_name_mut(&mut self, name: &str) -> Option<&mut LiveAllocation> {
        self.allocations.values_mut().find(|a| a.name == name)
    }

    pub fn tensor(&self, id: u32) -> Option<&Tensor> {
        self.tensors.get(&id)
    }

    pub fn tensor_by_resource_id(&self, resource_id: u64) -> Option<&Tensor> {
        self.tensors.values().find(|t| t.resource_id() == resource_id)
    }

    pub fn scratch_alloc_ids(&self) -> &[u32] {
        &self.scratch_alloc_ids
    }

    pub fn state_row_alloc_ids(&self) -> &[u32] {
        &self.state_row_alloc_ids
    }

    pub fn kv_page_alloc_ids(&self) -> &[u32] {
        &self.kv_page_alloc_ids
    }

    pub fn residency_allocated_bytes(&self) -> u64 {
        self.residency_set.allocated_bytes()
    }

    pub fn is_sleeping(&self) -> bool {
        self.sleeping
    }

    /// True if any fixed (non-`KvPages`) allocation has name starting with `"kv.V"` (such as
    /// single-slot un-paged local SWA circular rings), which cannot safely share paged prefix
    /// checkpoints without dedicated ring snapshots.
    pub fn has_unpaged_local_kv(&self) -> bool {
        self.allocations.values().any(|a| {
            a.dynamic_group != Some(DynamicCapacityGroup::KvPages) && a.name.starts_with("kv.V")
        })
    }

    /// Zero-allocation Apple Silicon UMA copy of a `ContinuationPool` state row from `src_row`
    /// to `dst_row` (refusing `dst_row == 0`), plus matching `[layer, src_row, ..] -> [layer, dst_row, ..]`
    /// slices in `state.draft_kv_ring_{k,v}` when their layout divides cleanly.
    pub fn copy_state_row(&mut self, dst_row: u32, src_row: u32) -> Result<(), ForgeError> {
        if dst_row == 0 {
            return Err(ForgeError::Contract(
                "cannot overwrite immutable null row 0".to_string(),
            ));
        }
        if dst_row == src_row {
            return Ok(());
        }
        for &id in &self.state_row_alloc_ids {
            let alloc = self.allocations.get_mut(&id).ok_or_else(|| {
                ForgeError::Contract(format!("state row allocation {id} missing"))
            })?;
            let unit = alloc.unit_bytes as usize;
            let src_off = (src_row as usize)
                .checked_mul(unit)
                .ok_or_else(|| ForgeError::Capacity("state row src offset overflow".to_string()))?;
            let dst_off = (dst_row as usize)
                .checked_mul(unit)
                .ok_or_else(|| ForgeError::Capacity("state row dst offset overflow".to_string()))?;
            let bytes = alloc.buffer.as_bytes_mut();
            if src_off + unit > bytes.len() || dst_off + unit > bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "state row copy ({src_row} -> {dst_row}) out of bounds for `{}`",
                    alloc.name
                )));
            }
            bytes.copy_within(src_off..src_off + unit, dst_off);
        }

        // Also copy speculative `state.draft_kv_ring_{k,v}` slices `[dl, src_row, ..] -> [dl, dst_row, ..]`
        // when the layer/state-row dimensions divide the buffer cleanly and both rows are in range.
        if !self.draft_kv_ring_alloc_ids.is_empty()
            && self.draft_kv_ring_layers > 0
            && self.draft_kv_ring_state_rows > 0
            && src_row < self.draft_kv_ring_state_rows
            && dst_row < self.draft_kv_ring_state_rows
        {
            let layers = self.draft_kv_ring_layers;
            let total_rows = self.draft_kv_ring_state_rows as usize;
            let divisor = layers.saturating_mul(total_rows);
            if divisor > 0 {
                for &id in &self.draft_kv_ring_alloc_ids {
                    if let Some(alloc) = self.allocations.get_mut(&id) {
                        let logical = alloc.logical_bytes as usize;
                        if logical > 0 && logical % divisor == 0 {
                            let row_stride = logical / divisor;
                            let layer_stride = total_rows * row_stride;
                            let bytes = alloc.buffer.as_bytes_mut();
                            if logical <= bytes.len() {
                                for dl in 0..layers {
                                    let base = dl * layer_stride;
                                    let src_off = base + (src_row as usize) * row_stride;
                                    let dst_off = base + (dst_row as usize) * row_stride;
                                    bytes.copy_within(src_off..src_off + row_stride, dst_off);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Mutable access to the ABI 6 completion records buffer (`int64[2, C, 16 + T]`).
    pub fn completion_records_buffer(&self) -> &Buffer {
        if let Some(id) = self.transport.completion_records_alloc {
            &self.allocations[&id].buffer
        } else {
            self.fallback_completion_buf
                .as_ref()
                .expect("fallback completion buffer exists when not declared in allocations")
        }
    }

    pub fn completion_records_buffer_mut(&mut self) -> &mut Buffer {
        if let Some(id) = self.transport.completion_records_alloc {
            &mut self.allocations.get_mut(&id).unwrap().buffer
        } else {
            self.fallback_completion_buf
                .as_mut()
                .expect("fallback completion buffer exists when not declared in allocations")
        }
    }

    /// Fill every byte of every `ScratchArena` buffer with repeating `0x7FC0_DEAD` (`NaN` / poison)
    /// for Gate G4 qualification.
    pub fn poison_scratch_arenas(&mut self) {
        const PATTERN: [u8; 4] = 0x7FC0_DEADu32.to_le_bytes();
        for &id in &self.scratch_alloc_ids {
            if let Some(alloc) = self.allocations.get_mut(&id) {
                let bytes = alloc.buffer.as_bytes_mut();
                for chunk in bytes.chunks_mut(4) {
                    let n = chunk.len();
                    chunk.copy_from_slice(&PATTERN[..n]);
                }
            }
        }
    }

    /// Effective per-row serialized byte count for `ContinuationPool` + `state.draft_kv_ring_{k,v}`
    /// (matches `read_state_row_bytes` / `write_state_row_bytes` and `CacheGeometry.row_bytes`, H6).
    pub fn effective_cache_row_bytes(&self) -> u64 {
        self.sizing.state_row_bytes
    }

    fn draft_kv_ring_row_layout(&self, alloc: &LiveAllocation) -> Option<(usize, usize, usize)> {
        if self.draft_kv_ring_layers == 0 || self.draft_kv_ring_state_rows == 0 {
            return None;
        }
        let layers = self.draft_kv_ring_layers;
        let total_rows = self.draft_kv_ring_state_rows as usize;
        let divisor = layers.checked_mul(total_rows)?;
        let logical = alloc.logical_bytes as usize;
        if logical == 0 || divisor == 0 || logical % divisor != 0 || logical > alloc.buffer.len() {
            return None;
        }
        let row_stride = logical / divisor;
        let layer_stride = total_rows * row_stride;
        Some((layers, row_stride, layer_stride))
    }

    /// Verify `ContinuationPool` row `0` (immutable zeroed null row) has not been mutated by any kernel.
    pub fn verify_null_state_row_zero(&self) -> Result<(), ForgeError> {
        for &id in &self.state_row_alloc_ids {
            if let Some(alloc) = self.allocations.get(&id) {
                let bytes = alloc.buffer.as_bytes();
                let check_len = (alloc.unit_bytes as usize).min(bytes.len());
                if bytes[..check_len].iter().any(|&b| b != 0) {
                    return Err(ForgeError::Poisoned(format!(
                        "ContinuationPool null row 0 corrupted in allocation `{}` (id={id})",
                        alloc.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Zero-recapture sleep (`#905`): release GPU residency commitment without destroying
    /// weights, buffers, or prepared programs.
    pub fn sleep(&mut self) -> Result<(), ForgeError> {
        if !self.sleeping {
            self.residency_set.end_residency()?;
            self.sleeping = true;
        }
        Ok(())
    }

    /// Zero-recapture wake (`#905`): re-acquire residency commitment for the existing buffers
    /// and programs without recompiling or recapturing.
    pub fn wake(&mut self) -> Result<(), ForgeError> {
        if self.sleeping {
            self.residency_set.request_residency()?;
            self.sleeping = false;
        }
        Ok(())
    }

    /// Zero-recapture cache reset (`#935`, H6): clear dynamic `KV_PAGES`, `ContinuationPool`
    /// state rows, and `state.draft_kv_ring_{k,v}` while preserving weights, null-row invariant,
    /// and all prepared programs.
    pub fn reset_cache(&mut self) {
        for &id in &self.state_row_alloc_ids {
            if let Some(alloc) = self.allocations.get_mut(&id) {
                alloc.buffer.as_bytes_mut().fill(0);
            }
        }
        for &id in &self.kv_page_alloc_ids {
            if let Some(alloc) = self.allocations.get_mut(&id) {
                alloc.buffer.as_bytes_mut().fill(0);
            }
        }
        for &id in &self.draft_kv_ring_alloc_ids {
            if let Some(alloc) = self.allocations.get_mut(&id) {
                alloc.buffer.as_bytes_mut().fill(0);
            }
        }
    }

    /// Copy one logical `PageId` out of all `KV_PAGES` planes into contiguous page bytes
    /// (for spilling an immutable checkpoint to `superalloy-temper` NVMe `DiskStore`).
    pub fn read_kv_page_bytes(&self, page_id: u32) -> Result<Vec<u8>, ForgeError> {
        let mut out = Vec::with_capacity(self.sizing.page_bytes_total as usize);
        for &id in &self.kv_page_alloc_ids {
            let alloc = &self.allocations[&id];
            let unit = alloc.unit_bytes as usize;
            let off = (page_id as usize)
                .checked_mul(unit)
                .ok_or_else(|| ForgeError::Capacity("kv page offset overflow".to_string()))?;
            let bytes = alloc.buffer.as_bytes();
            if off + unit > bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "kv page {page_id} out of bounds for plane `{}`",
                    alloc.name
                )));
            }
            out.extend_from_slice(&bytes[off..off + unit]);
        }
        Ok(out)
    }

    /// Write contiguous page bytes back into all `KV_PAGES` planes at `page_id`
    /// (on `superalloy-temper` NVMe restore).
    pub fn write_kv_page_bytes(&mut self, page_id: u32, page_bytes: &[u8]) -> Result<(), ForgeError> {
        let mut cursor = 0usize;
        for &id in &self.kv_page_alloc_ids {
            let alloc = self.allocations.get_mut(&id).unwrap();
            let unit = alloc.unit_bytes as usize;
            if cursor + unit > page_bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "restored page bytes too short ({} < {})",
                    page_bytes.len(),
                    cursor + unit
                )));
            }
            let off = (page_id as usize) * unit;
            let dst = alloc.buffer.as_bytes_mut();
            if off + unit > dst.len() {
                return Err(ForgeError::Capacity(format!(
                    "kv page {page_id} out of bounds for plane `{}`",
                    alloc.name
                )));
            }
            dst[off..off + unit].copy_from_slice(&page_bytes[cursor..cursor + unit]);
            cursor += unit;
        }
        Ok(())
    }

    /// Read a `ContinuationPool` snapshot row (`row_idx >= 1`), including `state.draft_kv_ring_{k,v}`
    /// row slices when present (H6).
    pub fn read_state_row_bytes(&self, row_idx: u32) -> Result<Vec<u8>, ForgeError> {
        if row_idx == 0 {
            return Err(ForgeError::Contract(
                "cannot snapshot immutable null row 0".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(self.sizing.state_row_bytes as usize);
        for &id in &self.state_row_alloc_ids {
            let alloc = &self.allocations[&id];
            let unit = alloc.unit_bytes as usize;
            let off = (row_idx as usize)
                .checked_mul(unit)
                .ok_or_else(|| ForgeError::Capacity("state row offset overflow".to_string()))?;
            let bytes = alloc.buffer.as_bytes();
            if off + unit > bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "state row {row_idx} out of bounds for `{}`",
                    alloc.name
                )));
            }
            out.extend_from_slice(&bytes[off..off + unit]);
        }
        if !self.draft_kv_ring_alloc_ids.is_empty() && row_idx < self.draft_kv_ring_state_rows {
            for &id in &self.draft_kv_ring_alloc_ids {
                if let Some(alloc) = self.allocations.get(&id) {
                    if let Some((layers, row_stride, layer_stride)) =
                        self.draft_kv_ring_row_layout(alloc)
                    {
                        let bytes = alloc.buffer.as_bytes();
                        for dl in 0..layers {
                            let off = dl * layer_stride + (row_idx as usize) * row_stride;
                            out.extend_from_slice(&bytes[off..off + row_stride]);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Write a `ContinuationPool` snapshot row (`row_idx >= 1`; refuses row 0), including
    /// `state.draft_kv_ring_{k,v}` row slices when present (H6).
    pub fn write_state_row_bytes(&mut self, row_idx: u32, row_bytes: &[u8]) -> Result<(), ForgeError> {
        if row_idx == 0 {
            return Err(ForgeError::Contract(
                "cannot overwrite immutable null row 0".to_string(),
            ));
        }
        let mut cursor = 0usize;
        for &id in &self.state_row_alloc_ids {
            let alloc = self.allocations.get_mut(&id).unwrap();
            let unit = alloc.unit_bytes as usize;
            if cursor + unit > row_bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "restored state row too short ({} < {})",
                    row_bytes.len(),
                    cursor + unit
                )));
            }
            let off = (row_idx as usize)
                .checked_mul(unit)
                .ok_or_else(|| ForgeError::Capacity("state row offset overflow".to_string()))?;
            let dst = alloc.buffer.as_bytes_mut();
            if off + unit > dst.len() {
                return Err(ForgeError::Capacity(format!(
                    "state row {row_idx} out of bounds for `{}`",
                    alloc.name
                )));
            }
            dst[off..off + unit].copy_from_slice(&row_bytes[cursor..cursor + unit]);
            cursor += unit;
        }
        if !self.draft_kv_ring_alloc_ids.is_empty() && row_idx < self.draft_kv_ring_state_rows {
            let layouts: Vec<(u32, usize, usize, usize)> = self
                .draft_kv_ring_alloc_ids
                .iter()
                .filter_map(|&id| {
                    let alloc = self.allocations.get(&id)?;
                    let (layers, row_stride, layer_stride) =
                        self.draft_kv_ring_row_layout(alloc)?;
                    Some((id, layers, row_stride, layer_stride))
                })
                .collect();
            for (id, layers, row_stride, layer_stride) in layouts {
                let needed = layers * row_stride;
                if cursor + needed > row_bytes.len() {
                    return Err(ForgeError::Capacity(format!(
                        "restored draft KV ring state row too short ({} < {})",
                        row_bytes.len(),
                        cursor + needed
                    )));
                }
                let alloc = self.allocations.get_mut(&id).unwrap();
                let dst = alloc.buffer.as_bytes_mut();
                for dl in 0..layers {
                    let off = dl * layer_stride + (row_idx as usize) * row_stride;
                    dst[off..off + row_stride]
                        .copy_from_slice(&row_bytes[cursor..cursor + row_stride]);
                    cursor += row_stride;
                }
            }
        }
        Ok(())
    }
}

fn decode_program_bundle(
    authorized: &AuthorizedCore,
    rank_body: &superalloy_ingot::proto::RankBody,
) -> Result<Option<SerializedProgramBundle>, ForgeError> {
    let prog_res = rank_body
        .resources
        .iter()
        .find(|r| ExecutableKind::try_from(r.kind) == Ok(ExecutableKind::Program));
    let Some(res) = prog_res else {
        return Ok(None);
    };
    let decoded = authorized.decode_executable(res)?;
    let bundle = SerializedProgramBundle::from_bytes(&decoded)?;
    bundle.validate().map_err(ForgeError::Contract)?;
    Ok(Some(bundle))
}

fn collect_patchable_weight_alloc_ids(
    config: &ModelLoadConfig,
    serving: &ServingContract,
) -> HashSet<u32> {
    let mut ids = config.patchable_weight_alloc_ids.clone();
    for span in &serving.adapter_base_spans {
        ids.insert(span.base_allocation_id);
    }
    ids
}

#[inline]
fn allow_zero_copy_mmap_for_alloc(
    config: &ModelLoadConfig,
    patchable_alloc_ids: &HashSet<u32>,
    alloc_id: u32,
) -> bool {
    !config.writable_persistent_weights && !patchable_alloc_ids.contains(&alloc_id)
}

fn allocate_fixed_buffer(
    device: &Device,
    alloc: &Allocation,
    class: StorageClass,
    initializers: &[superalloy_ingot::proto::Initializer],
    authorized: &AuthorizedCore,
    allow_zero_copy_mmap: bool,
) -> Result<LiveAllocation, ForgeError> {
    let matching: Vec<&superalloy_ingot::proto::Initializer> = initializers
        .iter()
        .filter(|i| i.allocation_id == alloc.id)
        .collect();

    // Fast path for PersistentWeights with zero relocations and a single full-tensor 16 KiB-aligned
    // primary payload: zero-copy `mmap` + `wrap_mapped_region` (no duplicate RAM copy!).
    // Skipped whenever `allow_zero_copy_mmap == false` (patchable base weight allocations),
    // because `PROT_READ | MAP_SHARED` zero-copy mmaps cannot be CPU-restored or GPU-patched
    // without SIGSEGV or corrupting the signed ingot file.
    if allow_zero_copy_mmap
        && class == StorageClass::PersistentWeights
        && alloc.relocations.is_empty()
        && matching.len() == 1
    {
        let init = matching[0];
        if init.destination_offset == 0 {
            if let Some(slice) = init.source.as_ref().and_then(|u| u.slice.as_ref()) {
                if slice.offset == 0 && slice.nbytes == alloc.nbytes {
                    if let Ok(pid) = <[u8; 32]>::try_from(slice.payload_id.as_slice()) {
                        if let Some(buf) =
                            try_zero_copy_mmap_payload(device, authorized, &pid, alloc.nbytes)?
                        {
                            return Ok(LiveAllocation {
                                id: alloc.id,
                                name: alloc.name.clone(),
                                storage_class: class,
                                dynamic_group: None,
                                unit_bytes: alloc.nbytes,
                                logical_bytes: alloc.nbytes,
                                zero_copy_mmap: true,
                                buffer: buf,
                            });
                        }
                    }
                }
            }
        }
    }

    // Standard initializer-authoritative path: stream directly into the Metal shared buffer
    // via F_NOCACHE pread without allocating an intermediate multi-GiB Vec<u8> copy.
    let alloc_len = align_up(
        alloc.nbytes.max(1) as usize,
        (alloc.alignment as usize).max(256),
    );
    let mut buffer = device.alloc_buffer(alloc_len)?;
    if matching.is_empty() {
        buffer.as_bytes_mut().fill(0);
    } else {
        materialize_allocation_into(
            alloc,
            initializers,
            authorized.container(),
            buffer.as_bytes_mut(),
        )?;
    }

    Ok(LiveAllocation {
        id: alloc.id,
        name: alloc.name.clone(),
        storage_class: class,
        dynamic_group: None,
        unit_bytes: alloc.nbytes,
        logical_bytes: alloc.nbytes,
        zero_copy_mmap: false,
        buffer,
    })
}

fn try_zero_copy_mmap_payload(
    device: &Device,
    authorized: &AuthorizedCore,
    payload_id: &[u8; 32],
    expected_len: u64,
) -> Result<Option<Buffer>, ForgeError> {
    let container = authorized.container();
    let loc = container
        .location_set()
        .locations
        .iter()
        .find(|l| l.payload_id.as_slice() == payload_id.as_slice());
    let Some(loc) = loc else {
        return Ok(None);
    };
    // Only zero-copy map tensors directly inside the primary safetensors when aligned to 16 KiB.
    if !loc.file.is_empty() {
        return Ok(None);
    }
    let (mapped, logical_len) = container.primary().mmap_tensor_readonly(&loc.tensor)?;
    if logical_len as u64 != expected_len || (mapped.as_ptr() as usize) % INGOT_ALIGNMENT != 0 {
        // Release page cache cleanly if we decline the mapping.
        let _ = mapped.release_page_cache();
        return Ok(None);
    }
    let buf = device.wrap_mapped_region(mapped)?;
    Ok(Some(buf))
}

/// Stream-verify SHA-256 digests of every payload referenced by an [`AuthorizedCore`]
/// using `container.hash_payload(&pid)` (4 MiB chunked `F_NOCACHE` streaming).
fn verify_all_payload_hashes(authorized: &AuthorizedCore) -> Result<(), ForgeError> {
    let mut checked = HashSet::new();
    let all_descs = authorized
        .core_body()
        .payloads
        .iter()
        .chain(authorized.deployments().iter().flat_map(|d| {
            d.deployment
                .payloads
                .iter()
                .chain(d.ranks.iter().flat_map(|r| r.payloads.iter()))
        }));
    for desc in all_descs {
        let pid: [u8; 32] = desc.id.as_slice().try_into().map_err(|_| {
            ForgeError::Contract("PayloadDescriptor.id must be 32 bytes".to_string())
        })?;
        if checked.insert(pid) {
            let actual = authorized.container().hash_payload(&pid)?;
            if actual != pid {
                return Err(ForgeError::Contract(format!(
                    "weight verification failed: payload {} SHA-256 mismatch",
                    hex::encode(pid)
                )));
            }
        }
    }
    Ok(())
}

/// Plan dynamic `STATE_ROWS` and `KV_PAGES` capacities under Apple Silicon UMA working-set
/// limits, `--memory-limit`, `--kv-cache-limit`, `--max-concurrency`, and auxiliary embedding
/// table host RAM (`embedding_host_ram_bytes`).
///
/// On Apple Silicon UMA, `total_uma = device_info.recommended_max_working_set_bytes`:
/// - `embedding_host_ram_bytes` (committed `RowCache` + `resident_scales` + `Ram` tables + staging)
///   shares unified physical memory with Metal buffers and is subtracted upfront alongside
///   `fixed_bytes` so KV cache never over-commits UMA.
/// - `MemoryLimit::Reserve(r)` leaves `r + 1 GiB` runtime headroom below `total_uma`.
/// - `MemoryLimit::Bytes(b)` and `MemoryLimit::Fraction(f)` cap total occupied memory
///   (fixed weights + embedding host RAM + scratch + runtime headroom + state + KV) at `cap`,
///   resolving fractions exactly via [`MemoryLimit::resolve_bytes`] and returning
///   [`ForgeError::Capacity`] if fixed resources + embedding RAM + headroom alone exceed `cap`.
/// - `DynamicSizing.maximum == 0` is treated as uncapped (`u64::MAX`), never `0` pages.
/// - Active concurrency is shed before reducing per-request context below
///   `min_cached_tokens_per_active` via [`plan_concurrency_and_context`], including when a
///   tighter concurrency count frees state-row bytes for additional KV pages.
/// - `effective_max_context` reflects the full admissible single-request context
///   (`min(requested_max_context, (total_kv_pages - 1) * page_tokens)` when KV planes exist):
///   one request can consume the entire shared KV pool up to `max_sequence_tokens`.
/// - Under `KvCacheLimit::Context`, the intentional 1x-context pool cap preserves the
///   requested concurrency instead of acting as a memory-pressure shedding trigger.
/// - Stateless `Encode`-only contracts are rejected with [`ForgeError::Contract`] because the
///   autoregressive runtime cannot serve them.
///
/// Runtime load defaults conservatively to [`DeviceMemoryTopology::InteractiveUnified`],
/// failing closed when a single request cannot meet `min_cached_tokens_per_active` unless
/// `config.dedicated_host` is explicitly set to `true`, which selects
/// [`DeviceMemoryTopology::DedicatedUnified`]. Offline previews pass an explicit
/// classification to [`plan_serving_capacity`].
pub fn plan_dynamic_sizing(
    serving: &ServingContract,
    dynamic_specs: &[&Allocation],
    device_info: &DeviceInfo,
    fixed_bytes: u64,
    embedding_host_ram_bytes: u64,
    config: &ModelLoadConfig,
) -> Result<DynamicCacheSizing, ForgeError> {
    let topology = if config.dedicated_host {
        DeviceMemoryTopology::DedicatedUnified
    } else {
        DeviceMemoryTopology::InteractiveUnified
    };
    plan_serving_capacity(
        serving,
        dynamic_specs,
        device_info,
        fixed_bytes,
        embedding_host_ram_bytes,
        config,
        topology,
    )
    .map(|plan| plan.sizing)
}

/// Plan complete serving capacity (dynamic `STATE_ROWS`, `KV_PAGES`, concurrency, and
/// per-request context) without loading weights onto the GPU.
///
/// This is the shared dynamic capacity planner for runtime load and offline capacity previews.
/// Pass the classified [`DeviceMemoryTopology`] so plans reflect whether unified memory is
/// dedicated to inference or shared with interactive applications.
pub fn plan_serving_capacity(
    serving: &ServingContract,
    dynamic_specs: &[&Allocation],
    device_info: &DeviceInfo,
    fixed_bytes: u64,
    embedding_host_ram_bytes: u64,
    config: &ModelLoadConfig,
    topology: DeviceMemoryTopology,
) -> Result<ServingCapacityPlan, ForgeError> {
    if serving.is_encode_only() {
        return Err(ForgeError::Contract(
            "stateless Encode-only cores are not yet supported by the autoregressive runtime"
                .to_string(),
        ));
    }
    if serving.is_adapter_core() {
        return Err(ForgeError::Contract(
            "dynamic weight-patching adapter cores must be applied via superalloy_forge::AdapterController"
                .to_string(),
        ));
    }
    if let Some(limit) = config.memory_limit {
        limit.validate().map_err(ForgeError::Capacity)?;
    }

    let total_fixed_bytes = fixed_bytes
        .checked_add(embedding_host_ram_bytes)
        .ok_or_else(|| {
            ForgeError::Capacity(
                "fixed model bytes + embedding host RAM overflows u64".to_string(),
            )
        })?;

    let continuation = serving
        .continuation
        .as_ref()
        .ok_or_else(|| ForgeError::Contract("missing ContinuationLayout".to_string()))?;

    let contract_max_active = serving.max_active.max(1);
    let requested_max_active: u32 = match config.max_concurrency_override {
        Some(n) => {
            let n64 = u64::from(n);
            if n64 == 0 || n64 > contract_max_active {
                return Err(ForgeError::Capacity(format!(
                    "runtime concurrency {n64} must be 1 through the captured maximum {contract_max_active}"
                )));
            }
            n
        }
        None => u32::try_from(contract_max_active).unwrap_or(u32::MAX),
    };

    let state_rows_per_req = continuation.state_rows_per_request.max(1);

    let mut state_row_bytes: u64 = 0;
    let mut state_row_max: u64 = u64::MAX;
    let mut page_bytes_total: u64 = 0;
    let mut kv_pages_max: u64 = u64::MAX;

    for alloc in dynamic_specs {
        let dyn_s = alloc.sizing.expect("dynamic_specs only contains Some(sizing)");
        match DynamicCapacityGroup::try_from(dyn_s.group) {
            Ok(DynamicCapacityGroup::StateRows) => {
                state_row_bytes = state_row_bytes.saturating_add(dyn_s.unit_bytes);
                // DynamicSizing.maximum == 0 means uncapped (u64::MAX), NOT 0 rows!
                if dyn_s.maximum > 0 {
                    state_row_max = state_row_max.min(dyn_s.maximum);
                }
            }
            Ok(DynamicCapacityGroup::KvPages) => {
                page_bytes_total = page_bytes_total.saturating_add(dyn_s.unit_bytes);
                // DynamicSizing.maximum == 0 means uncapped (u64::MAX), NOT 0 pages!
                if dyn_s.maximum > 0 {
                    kv_pages_max = kv_pages_max.min(dyn_s.maximum);
                }
            }
            _ => {}
        }
    }
    if state_row_bytes == 0 {
        state_row_bytes = continuation.row_bytes;
    }

    let total_uma = device_info.recommended_max_working_set_bytes;
    let headroom = UMA_RUNTIME_HEADROOM_BYTES.max(METAL_DRIVER_MARGIN_BYTES);

    let available = match config.memory_limit {
        Some(MemoryLimit::Reserve(reserve)) => {
            let reserve_plus_headroom = reserve.checked_add(headroom).ok_or_else(|| {
                ForgeError::Capacity("memory reserve overflows the device budget".to_string())
            })?;
            total_uma
                .saturating_sub(total_fixed_bytes)
                .saturating_sub(reserve_plus_headroom)
        }
        Some(limit @ (MemoryLimit::Bytes(_) | MemoryLimit::Fraction(_))) => {
            let cap = limit.resolve_bytes(total_uma);
            let required = total_fixed_bytes.checked_add(headroom).ok_or_else(|| {
                ForgeError::Capacity("loaded memory footprint overflows the device budget".to_string())
            })?;
            let cap_remaining = cap.checked_sub(required).ok_or_else(|| {
                ForgeError::Capacity(format!(
                    "memory limit is {cap} bytes, but loaded model resources ({fixed_bytes} B), embedding host RAM ({embedding_host_ram_bytes} B), and UMA runtime headroom ({headroom} B) require {required} bytes"
                ))
            })?;
            let working_set_remaining = total_uma
                .saturating_sub(total_fixed_bytes)
                .saturating_sub(headroom);
            working_set_remaining.min(cap_remaining)
        }
        None => {
            let default_reserve = config
                .reserve_bytes_override
                .or(serving.reserve_bytes)
                .unwrap_or(0);
            let total_reserve = default_reserve.saturating_add(headroom);
            total_uma
                .saturating_sub(total_fixed_bytes)
                .saturating_sub(total_reserve)
        }
    };

    let requested_max_context = config
        .max_context_override
        .unwrap_or(serving.max_sequence_tokens)
        .min(serving.max_sequence_tokens);

    // Pure diffusion cores operate with zero KV pages (`page_bytes_total == 0`,
    // `total_kv_pages == 0`), sizing ONLY `STATE_ROWS` capped at `DynamicSizing.maximum`
    // while strictly honoring `--memory-limit` (`0.00 MB` swap invariant).
    if serving.is_diffusion_only() {
        let state_row_cap = state_row_max.min(u64::from(u32::MAX)) as u32;
        let mut active = requested_max_active.max(1);
        loop {
            let execution_state_rows = u32::try_from(
                u64::from(active).saturating_mul(state_rows_per_req),
            )
            .map_err(|_| {
                ForgeError::Capacity(format!(
                    "diffusion execution state rows ({active} * {state_rows_per_req}) overflows u32"
                ))
            })?;
            let first_snapshot_row = execution_state_rows.checked_add(1).ok_or_else(|| {
                ForgeError::Capacity(format!(
                    "diffusion first_snapshot_row ({execution_state_rows} + 1) overflows u32"
                ))
            })?;
            let desired_rows = first_snapshot_row.max(2);
            let total_state_rows = match config.state_rows_override {
                Some(ov) if ov > state_row_cap => {
                    return Err(ForgeError::Capacity(format!(
                        "state_rows_override ({ov}) exceeds ingot STATE_ROWS maximum ({state_row_cap})"
                    )));
                }
                Some(ov) => ov,
                None => desired_rows.min(state_row_cap),
            };
            if total_state_rows < 2 || total_state_rows <= execution_state_rows {
                if active > 1 {
                    active -= 1;
                    continue;
                }
                return Err(ForgeError::Capacity(format!(
                    "diffusion STATE_ROWS capacity {total_state_rows} must exceed null + {execution_state_rows} execution rows"
                )));
            }
            let state_bytes_needed = u64::from(total_state_rows).saturating_mul(state_row_bytes);
            if config.state_rows_override.is_none() && state_bytes_needed > available {
                if active > 1 {
                    active -= 1;
                    continue;
                }
                return Err(ForgeError::Capacity(format!(
                    "available UMA budget ({available} B) is insufficient for {total_state_rows} diffusion state rows ({state_bytes_needed} B)"
                )));
            }
            let snapshot_rows = total_state_rows.saturating_sub(first_snapshot_row);
            let sizing = DynamicCacheSizing {
                effective_max_active: active,
                total_state_rows,
                execution_state_rows,
                first_snapshot_row,
                snapshot_rows,
                state_row_bytes,
                total_kv_pages: 0,
                page_tokens: 0,
                page_bytes_total: 0,
                effective_max_context: requested_max_context,
                kv_cache_limit: config.kv_cache_limit,
            };
            let concurrency = ConcurrencyContextPlan {
                effective_max_active: active,
                effective_kv_pages: 0,
                effective_context_tokens: requested_max_context,
                shed_concurrency_from: if active < requested_max_active {
                    Some(requested_max_active)
                } else {
                    None
                },
                topology,
            };
            return Ok(ServingCapacityPlan {
                sizing,
                concurrency,
                available_memory_bytes: available,
                kv_budget_bytes: 0,
                topology,
            });
        }
    }

    // Minimum per-request context floor used when shedding concurrency (both Memory/Concurrency
    // modes and the Context-mode physical-memory floor check).
    let floor_tokens = config
        .min_cached_tokens_per_active
        .min(requested_max_context)
        .max(1);
    let min_pages_per_active = if serving.page_tokens > 0 {
        floor_tokens.div_ceil(serving.page_tokens).max(1)
    } else {
        1
    };
    let is_context_mode = config.kv_cache_limit == KvCacheLimit::Context;
    let one_context_pages = if requested_max_context > 0 && serving.page_tokens > 0 {
        Some(
            requested_max_context
                .div_ceil(serving.page_tokens)
                .saturating_add(1),
        )
    } else {
        None
    };

    let mut active = requested_max_active.max(1);
    let mut resolved: Option<(DynamicCacheSizing, ConcurrencyContextPlan, u64)> = None;
    // Each iteration holds or sheds concurrency; bound by requested concurrency so even a
    // one-step-at-a-time shed from large active counts converges (or errors at active == 1).
    let max_iterations = requested_max_active.max(1) as usize;
    for _iteration in 0..=max_iterations {
        let execution_state_rows = (u64::from(active) * state_rows_per_req) as u32;
        let first_snapshot_row = 1 + execution_state_rows;
        let state_row_cap = state_row_max.min(u64::from(u32::MAX)) as u32;
        let hard_min_state_rows = first_snapshot_row.saturating_add(1).max(2);
        let desired_min_state_rows = (1 + execution_state_rows + active).max(2);
        let effective_min_state_rows = desired_min_state_rows
            .min(state_row_cap)
            .max(hard_min_state_rows);
        let max_state_rows_by_budget = if state_row_bytes > 0 {
            (available / state_row_bytes).min(u64::from(u32::MAX)) as u32
        } else {
            u32::MAX
        };
        let default_state_rows = (desired_min_state_rows.saturating_mul(4))
            .min(state_row_cap)
            .min(max_state_rows_by_budget.max(effective_min_state_rows))
            .max(effective_min_state_rows)
            .min(state_row_cap);
        let total_state_rows = match config.state_rows_override {
            Some(ov) if ov > state_row_cap => {
                return Err(ForgeError::Capacity(format!(
                    "state_rows_override ({ov}) exceeds ingot STATE_ROWS maximum ({state_row_cap})"
                )));
            }
            Some(ov) => ov,
            None => default_state_rows,
        };
        if total_state_rows < 2 || total_state_rows <= execution_state_rows {
            if active > 1 {
                active -= 1;
                continue;
            }
            return Err(ForgeError::Capacity(format!(
                "STATE_ROWS capacity {total_state_rows} must exceed null + {execution_state_rows} execution rows"
            )));
        }
        let state_bytes_needed = u64::from(total_state_rows).saturating_mul(state_row_bytes);
        if config.state_rows_override.is_none()
            && config.kv_pages_override.is_none()
            && state_bytes_needed > available
        {
            if active > 1 {
                active -= 1;
                continue;
            }
            return Err(ForgeError::Capacity(format!(
                "available UMA budget ({available} B) is insufficient for {total_state_rows} state rows ({state_bytes_needed} B)"
            )));
        }

        let kv_budget = available.saturating_sub(state_bytes_needed);
        let total_kv_pages = if let Some(explicit_pages) = config.kv_pages_override {
            explicit_pages
        } else if page_bytes_total == 0 {
            0
        } else {
            let mode_cap_pages = match config.kv_cache_limit {
                KvCacheLimit::Memory => u64::MAX,
                KvCacheLimit::Context => {
                    let Some(one_ctx) = one_context_pages else {
                        return Err(ForgeError::Capacity(
                            "KV cache limit requires positive context and page_tokens".to_string(),
                        ));
                    };
                    // H5: +1 output page headroom so prompts up to `requested_max_context`
                    // satisfy `enqueue_request`'s `pages_for_tokens(prompt) + 1 <= total_kv_pages`.
                    one_ctx
                }
                KvCacheLimit::Concurrency => {
                    let Some(one_ctx) = one_context_pages else {
                        return Err(ForgeError::Capacity(
                            "KV cache limit requires positive context and page_tokens".to_string(),
                        ));
                    };
                    u64::from(active).checked_mul(one_ctx).ok_or_else(|| {
                        ForgeError::Capacity("KV cache limit overflows page capacity".to_string())
                    })?
                }
            };
            let budget_pages = kv_budget / page_bytes_total;
            let capped = budget_pages
                .min(kv_pages_max)
                .min(mode_cap_pages)
                .min(u64::from(u32::MAX));
            capped as u32
        };

        let concurrency_plan = if page_bytes_total == 0 {
            ConcurrencyContextPlan {
                effective_max_active: active,
                effective_kv_pages: total_kv_pages,
                effective_context_tokens: requested_max_context,
                shed_concurrency_from: if active < requested_max_active {
                    Some(requested_max_active)
                } else {
                    None
                },
                topology,
            }
        } else if requested_max_context == 0 || serving.page_tokens == 0 {
            ConcurrencyContextPlan {
                effective_max_active: active,
                effective_kv_pages: total_kv_pages,
                effective_context_tokens: 0,
                shed_concurrency_from: if active < requested_max_active {
                    Some(requested_max_active)
                } else {
                    None
                },
                topology,
            }
        } else if is_context_mode {
            // Under explicit `KvCacheLimit::Context`, the 1x-context pool cap is intentional and
            // is NOT a memory-pressure signal: preserve requested concurrency and only require
            // the pool to cover one full requested context and the per-active token floor.
            let required_pages = one_context_pages.unwrap_or(0).max(min_pages_per_active);
            if u64::from(total_kv_pages) < required_pages {
                if active > 1 {
                    active -= 1;
                    continue;
                }
                return Err(ForgeError::Capacity(format!(
                    "KV_PAGES budget yields {total_kv_pages} pages, below the minimum {required_pages} pages (1x context and {min_pages_per_active} pages per active request floor)"
                )));
            }
            ConcurrencyContextPlan {
                effective_max_active: active,
                effective_kv_pages: total_kv_pages,
                effective_context_tokens: u64::from(total_kv_pages / active.max(1))
                    .saturating_mul(serving.page_tokens)
                    .min(requested_max_context),
                shed_concurrency_from: if active < requested_max_active {
                    Some(requested_max_active)
                } else {
                    None
                },
                topology,
            }
        } else {
            let plan = match plan_concurrency_and_context(
                requested_max_active,
                total_kv_pages,
                serving.page_tokens,
                requested_max_context,
                floor_tokens,
                topology,
            ) {
                Ok(plan) => {
                    // Dedicated unified memory clamps the floor only for a single active
                    // request; while multiple requests are still requested, step concurrency
                    // down to try to restore the full floor with the freed state-row bytes.
                    if active > 1 && plan.effective_context_tokens < floor_tokens {
                        active -= 1;
                        continue;
                    }
                    plan
                }
                Err(err) => {
                    // Insufficient KV pages is a concurrency-shedding signal while active > 1:
                    // reducing active frees STATE_ROWS bytes for additional KV pages. Only a
                    // single active request below the floor is a hard capacity failure.
                    if active > 1 {
                        active -= 1;
                        continue;
                    }
                    return Err(ForgeError::Capacity(err));
                }
            };
            let next_active = active.min(plan.effective_max_active.max(1));
            if next_active < active {
                active = next_active;
                continue;
            }
            let mut plan = plan;
            if plan.effective_max_active != active {
                // Pages grew after an earlier shed step; keep the deterministic monotonic
                // active count and recompute its per-request context share.
                plan.effective_max_active = active;
                plan.effective_context_tokens = u64::from(total_kv_pages / active.max(1))
                    .saturating_mul(serving.page_tokens)
                    .min(requested_max_context);
                plan.shed_concurrency_from = if active < requested_max_active {
                    Some(requested_max_active)
                } else {
                    None
                };
            }
            plan
        };

        let effective_max_context = if page_bytes_total > 0 && serving.page_tokens > 0 {
            // R1-B1/H5: a single request can consume the entire shared KV pool up to
            // `requested_max_context`, while reserving >= 1 output page for admission
            // (`pages_for_tokens(prompt) + 1 <= total_kv_pages`). Per-active guaranteed context
            // lives in `concurrency_plan.effective_context_tokens` for the shedding floor check.
            let admissible_pages = u64::from(total_kv_pages.saturating_sub(1));
            requested_max_context.min(admissible_pages.saturating_mul(serving.page_tokens))
        } else if page_bytes_total > 0 {
            0
        } else {
            requested_max_context
        };

        let snapshot_rows = total_state_rows - first_snapshot_row;
        let sizing = DynamicCacheSizing {
            effective_max_active: concurrency_plan.effective_max_active,
            total_state_rows,
            execution_state_rows,
            first_snapshot_row,
            snapshot_rows,
            state_row_bytes,
            total_kv_pages,
            page_tokens: serving.page_tokens,
            page_bytes_total,
            effective_max_context,
            kv_cache_limit: config.kv_cache_limit,
        };
        resolved = Some((sizing, concurrency_plan, kv_budget));
        break;
    }

    let (sizing, concurrency, kv_budget_bytes) = resolved.ok_or_else(|| {
        ForgeError::Capacity("failed to converge serving capacity sizing".to_string())
    })?;
    Ok(ServingCapacityPlan {
        sizing,
        concurrency,
        available_memory_bytes: available,
        kv_budget_bytes,
        topology,
    })
}

fn open_embedding_store_if_configured(
    serving: &ServingContract,
    allocations: &HashMap<u32, LiveAllocation>,
    authorized: &AuthorizedCore,
    config: &ModelLoadConfig,
    device: &Arc<Device>,
    archive: Option<&Archive>,
) -> Result<Option<EmbeddingTableStore>, ForgeError> {
    if serving.embedding_tables.is_empty() {
        return Ok(None);
    }
    let graph_binds_embedding = serving.graphs.iter().any(|g| {
        g.inputs.iter().any(|b| {
            matches!(
                ValueSource::try_from(b.source).unwrap_or(ValueSource::Unspecified),
                ValueSource::EmbeddingRows | ValueSource::EmbeddingScales
            )
        })
    });
    let explicit_dir = config.embedding_shard_dir.clone();
    let shard_dir = explicit_dir
        .clone()
        .unwrap_or_else(|| authorized.container().root_dir().to_path_buf());

    // Size per-gather staging upfront to cover the largest declared EmbeddingRows/EmbeddingScales
    // binding (clamped to [64 KiB, MAX_PLE_STAGING_BYTES]).
    let mut staging_bytes = 64 * 1024usize;
    for g in &serving.graphs {
        for b in &g.inputs {
            if matches!(
                ValueSource::try_from(b.source).unwrap_or(ValueSource::Unspecified),
                ValueSource::EmbeddingRows | ValueSource::EmbeddingScales
            ) {
                if let Some(alloc) = allocations.get(&b.allocation_id) {
                    let avail = alloc.buffer.len().saturating_sub(b.byte_offset as usize);
                    staging_bytes = staging_bytes.max(avail);
                }
            }
        }
    }
    staging_bytes = align_up(staging_bytes, PAGE_SIZE_BYTES).min(MAX_PLE_STAGING_BYTES);

    let store_res = EmbeddingTableStore::open_from_dir(
        &serving.embedding_tables,
        &shard_dir,
        staging_bytes,
        config.verify_weights,
    );
    let mut store = match store_res {
        Ok(s) => s.with_runtime_config(config.embedding_table_config)?,
        Err(e) => {
            if explicit_dir.is_some() || graph_binds_embedding {
                return Err(e);
            }
            return Ok(None);
        }
    };

    // Load any signed `canonical_map_asset` blobs declared on embedding tables.
    for desc in &serving.embedding_tables {
        if desc.canonical_map_asset.is_empty() {
            continue;
        }
        let asset = authorized
            .core_body()
            .assets
            .iter()
            .find(|a| a.name == desc.canonical_map_asset)
            .ok_or_else(|| {
                ForgeError::Contract(format!(
                    "embedding table `{}` references missing FrontendAsset `{}`",
                    desc.name, desc.canonical_map_asset
                ))
            })?;
        let bytes = read_verified_asset(authorized, asset)?;
        store.set_canonical_lut_from_bytes(desc.id, &bytes)?;
    }

    // Wire zero-JIT Metal 4 `Suple002GpuDecoder` whenever at least one opened table uses
    // `SUPLE002` and the model archive embeds precompiled `ple_decode_*` PSO(s).
    // Leaves `gpu_decoder = None` gracefully with zero Metal allocation if absent.
    if store.has_suple002_tables() {
        if let Some(archive) = archive {
            store = store.with_suple002_gpu_archive(Arc::clone(device), archive)?;
        }
    }

    Ok(Some(store))
}

fn map_tensor_dtype(dtype: TensorDType) -> Result<TensorDataType, ForgeError> {
    match dtype {
        TensorDType::Bf16 => Ok(TensorDataType::BFloat16),
        TensorDType::Fp16 => Ok(TensorDataType::Float16),
        TensorDType::Fp32 => Ok(TensorDataType::Float32),
        TensorDType::Fp8E4m3 => Ok(TensorDataType::MetalFp8E4M3),
        TensorDType::Fp4E2m1 => Ok(TensorDataType::MetalFp4E2M1),
        TensorDType::Int8 => Ok(TensorDataType::Int8),
        TensorDType::Int4 => Ok(TensorDataType::Int4),
        TensorDType::Int2 => Ok(TensorDataType::Int2),
        TensorDType::Ue8m0 => Ok(TensorDataType::MetalFp8UE8M0),
        TensorDType::Int32 => Ok(TensorDataType::Int32),
        TensorDType::Uint32 => Ok(TensorDataType::UInt32),
        TensorDType::Uint8 => Ok(TensorDataType::UInt8),
        TensorDType::Int16 => Ok(TensorDataType::Int16),
        TensorDType::Int64 | TensorDType::Unspecified => Err(ForgeError::Contract(format!(
            "TensorDType {dtype:?} is not supported as an MTLTensor"
        ))),
    }
}

/// Return the set of allocation IDs skipped by `NativeModel::load` because they are backed
/// directly by `TieredSlabStore`'s ping-pong staging slots (preventing UMA double-allocation).
pub(crate) fn skipped_slab_staging_ids(serving: &ServingContract) -> HashSet<u32> {
    if serving.tiered_slabs.is_empty() {
        HashSet::new()
    } else {
        serving.slab_staging_allocation_ids.iter().copied().collect()
    }
}

/// Determine which `slab_staging_allocation_ids` are referenced by `TensorDescriptor`s,
/// `TypedRelocation`s, or `BufferCopy`/`BufferFill` ops (`BufferHandle` bindings).
///
/// Any staging allocation ID NOT in this set is referenced solely via `ArgKind::GpuAddress`
/// compute bindings and can bind pinned resident slabs zero-copy via GPU address remapping.
pub(crate) fn compute_slab_staging_copy_required_ids(
    serving: &ServingContract,
    allocs: &[Allocation],
    bundle: Option<&SerializedProgramBundle>,
) -> HashSet<u32> {
    let staging_ids = skipped_slab_staging_ids(serving);
    if staging_ids.is_empty() {
        return HashSet::new();
    }
    let mut requires_copy = HashSet::new();
    for td in &serving.tensors {
        if staging_ids.contains(&td.data_allocation_id) {
            requires_copy.insert(td.data_allocation_id);
        }
        if let Some(ref sp) = td.scale_plane {
            if staging_ids.contains(&sp.scale_allocation_id) {
                requires_copy.insert(sp.scale_allocation_id);
            }
        }
    }
    for alloc in allocs {
        for reloc in &alloc.relocations {
            if staging_ids.contains(&reloc.target_allocation_id) {
                requires_copy.insert(reloc.target_allocation_id);
            }
        }
    }
    if let Some(bundle) = bundle {
        for prog in &bundle.programs {
            for op in &prog.ops {
                match op {
                    SymbolicOp::BufferCopy {
                        src_allocation_id,
                        dst_allocation_id,
                        ..
                    } => {
                        if staging_ids.contains(src_allocation_id) {
                            requires_copy.insert(*src_allocation_id);
                        }
                        if staging_ids.contains(dst_allocation_id) {
                            requires_copy.insert(*dst_allocation_id);
                        }
                    }
                    SymbolicOp::BufferFill {
                        dst_allocation_id, ..
                    } => {
                        if staging_ids.contains(dst_allocation_id) {
                            requires_copy.insert(*dst_allocation_id);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    requires_copy
}

fn build_slab_staging_buffer_map<'a>(
    serving: &ServingContract,
    store: Option<&'a TieredSlabStore>,
) -> Result<HashMap<u32, &'a Buffer>, ForgeError> {
    let mut map = HashMap::new();
    if serving.slab_staging_allocation_ids.is_empty() {
        return Ok(map);
    }
    if serving.slab_staging_allocation_ids.len() > SLAB_PING_PONG_SLOTS {
        return Err(ForgeError::Contract(format!(
            "slab_staging_allocation_ids has {} entries, exceeding ping-pong slot count {SLAB_PING_PONG_SLOTS}",
            serving.slab_staging_allocation_ids.len()
        )));
    }
    let store = store.ok_or_else(|| {
        ForgeError::Contract(
            "slab_staging_allocation_ids declared without an open TieredSlabStore".to_string(),
        )
    })?;
    let pair = store.staging_buffers().ok_or_else(|| {
        ForgeError::Contract(
            "slab_staging_allocation_ids declared but TieredSlabStore has no dedicated staging buffers"
                .to_string(),
        )
    })?;
    for (idx, &alloc_id) in serving.slab_staging_allocation_ids.iter().enumerate() {
        map.insert(alloc_id, &pair[idx]);
    }
    Ok(map)
}

#[inline]
fn lookup_live_buffer<'a>(
    allocation_id: u32,
    allocations: &'a HashMap<u32, LiveAllocation>,
    slab_staging_bufs: &'a HashMap<u32, &'a Buffer>,
) -> Option<&'a Buffer> {
    if let Some(live) = allocations.get(&allocation_id) {
        Some(&live.buffer)
    } else {
        slab_staging_bufs.get(&allocation_id).copied()
    }
}

fn build_live_tensor(
    device: &Device,
    td: &TensorDescriptor,
    allocations: &HashMap<u32, LiveAllocation>,
    slab_staging_bufs: &HashMap<u32, &Buffer>,
) -> Result<Tensor, ForgeError> {
    let dtype = TensorDType::try_from(td.dtype)
        .map_err(|_| ForgeError::Contract(format!("unknown TensorDType {}", td.dtype)))?;
    let q_dtype = map_tensor_dtype(dtype)?;
    let data_buf = lookup_live_buffer(td.data_allocation_id, allocations, slab_staging_bufs)
        .ok_or_else(|| {
            ForgeError::Contract(format!(
                "tensor `{}` references unknown data allocation {}",
                td.name, td.data_allocation_id
            ))
        })?;
    let dims: Vec<i64> = td.dimensions.iter().map(|&d| d as i64).collect();
    let strides: Vec<i64> = td.strides.iter().map(|&s| s as i64).collect();
    let scales_plane = match &td.scale_plane {
        Some(sp) => {
            let scale_buf =
                lookup_live_buffer(sp.scale_allocation_id, allocations, slab_staging_bufs)
                    .ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "tensor `{}` references unknown scale allocation {}",
                            td.name, sp.scale_allocation_id
                        ))
                    })?;
            Some((scale_buf, sp.scale_byte_offset))
        }
        None => None,
    };

    let tensor = device.create_tensor(&TensorDesc {
        data_type: q_dtype,
        dimensions: &dims,
        strides: &strides,
        data_buffer: data_buf,
        data_offset: td.data_byte_offset,
        scales_plane,
    })?;
    Ok(tensor)
}

fn apply_typed_relocations(
    alloc_descs: &[Allocation],
    allocations: &mut HashMap<u32, LiveAllocation>,
    slab_staging_bufs: &HashMap<u32, &Buffer>,
    tensors: &HashMap<u32, Tensor>,
) -> Result<(), ForgeError> {
    // Snapshot live GPU addresses first so self- or cross-buffer relocations borrow cleanly.
    let mut gpu_addrs: HashMap<u32, u64> = allocations
        .iter()
        .map(|(&id, a)| (id, a.buffer.gpu_address()))
        .collect();
    for (&id, buf) in slab_staging_bufs {
        gpu_addrs.entry(id).or_insert_with(|| buf.gpu_address());
    }

    for desc in alloc_descs {
        if desc.relocations.is_empty() {
            continue;
        }
        let target_live = allocations.get_mut(&desc.id).ok_or_else(|| {
            ForgeError::Contract(format!(
                "relocation owner allocation {} (`{}`) not allocated",
                desc.id, desc.name
            ))
        })?;
        let bytes = target_live.buffer.as_bytes_mut();
        for reloc in &desc.relocations {
            let kind = RelocationKind::try_from(reloc.kind).map_err(|_| {
                ForgeError::Contract(format!("unknown RelocationKind {}", reloc.kind))
            })?;
            let value: u64 = match kind {
                RelocationKind::GpuAddress64 => {
                    let base = gpu_addrs.get(&reloc.target_allocation_id).ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "relocation targets missing allocation {}",
                            reloc.target_allocation_id
                        ))
                    })?;
                    base.checked_add(reloc.target_offset).ok_or_else(|| {
                        ForgeError::Contract("relocation GPU address overflow".to_string())
                    })?
                }
                RelocationKind::TensorResourceId64 => {
                    let tensor = tensors.get(&reloc.target_allocation_id).ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "relocation targets missing tensor {}",
                            reloc.target_allocation_id
                        ))
                    })?;
                    tensor.resource_id()
                }
                RelocationKind::Unspecified => {
                    return Err(ForgeError::Contract(
                        "RelocationKind::Unspecified".to_string(),
                    ));
                }
            };
            let off = reloc.offset as usize;
            if off + 8 > bytes.len() {
                return Err(ForgeError::Contract(format!(
                    "relocation offset {off} exceeds buffer length {}",
                    bytes.len()
                )));
            }
            bytes[off..off + 8].copy_from_slice(&value.to_le_bytes());
        }
    }
    Ok(())
}

fn barrier_from_u16(raw: u16) -> Result<BarrierMode, ForgeError> {
    match raw {
        0 => Ok(BarrierMode::None),
        1 => Ok(BarrierMode::ExecOnly),
        2 => Ok(BarrierMode::DeviceFlush),
        other => Err(ForgeError::Contract(format!(
            "invalid BarrierMode {other}"
        ))),
    }
}

fn rebase_symbolic_bindings(
    program_name: &str,
    bindings: &[SymbolicArg],
    allocations: &HashMap<u32, LiveAllocation>,
    slab_staging_bufs: &HashMap<u32, &Buffer>,
    tensors: &HashMap<u32, Tensor>,
) -> Result<Vec<ArgBinding>, ForgeError> {
    let mut resolved_args = Vec::with_capacity(bindings.len());
    let mut used_slots = HashSet::with_capacity(bindings.len());
    for b in bindings {
        match *b {
            SymbolicArg::BufferOffset {
                slot,
                allocation_id,
                byte_offset,
            } => {
                if slot > 30 {
                    return Err(ForgeError::Contract(format!(
                        "program `{program_name}` arg slot {slot} exceeds Metal 31-slot cap"
                    )));
                }
                used_slots.insert(slot);
                let buf = lookup_live_buffer(allocation_id, allocations, slab_staging_bufs)
                    .ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "program `{program_name}` references unknown allocation {allocation_id}"
                        ))
                    })?;
                if byte_offset > buf.len() as u64 {
                    return Err(ForgeError::Contract(format!(
                        "program `{program_name}` byte_offset {byte_offset} exceeds allocation {allocation_id} len {}",
                        buf.len()
                    )));
                }
                resolved_args.push(ArgBinding::buffer(slot, buf, byte_offset));
            }
            SymbolicArg::TensorDesc {
                slot,
                tensor_desc_id,
            } => {
                if slot > 30 {
                    return Err(ForgeError::Contract(format!(
                        "program `{program_name}` arg slot {slot} exceeds Metal 31-slot cap"
                    )));
                }
                used_slots.insert(slot);
                let tensor = tensors.get(&tensor_desc_id).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "program `{program_name}` references unknown TensorDesc {tensor_desc_id}"
                    ))
                })?;
                resolved_args.push(ArgBinding::tensor(slot, tensor));
            }
        }
    }
    Ok(resolved_args)
}

fn rebase_symbolic_program(
    sym: &SerializedProgram,
    allocations: &HashMap<u32, LiveAllocation>,
    slab_staging_bufs: &HashMap<u32, &Buffer>,
    tensors: &HashMap<u32, Tensor>,
    pipeline_count: usize,
) -> Result<(Program, Vec<CollectiveStage>), ForgeError> {
    let mut prog = Program::with_capacity(sym.ops.len(), sym.ops.len() * 4);
    let mut collective_stages = Vec::new();
    for op in &sym.ops {
        match op {
            SymbolicOp::ComputeDispatch {
                pipeline_idx,
                grid,
                tg,
                tg_mem_bytes,
                barrier_before,
                bindings,
            } => {
                if (*pipeline_idx as usize) >= pipeline_count {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` dispatch references pipeline_idx {pipeline_idx} >= {pipeline_count}",
                        sym.name
                    )));
                }
                let resolved_args = rebase_symbolic_bindings(
                    &sym.name,
                    bindings,
                    allocations,
                    slab_staging_bufs,
                    tensors,
                )?;
                prog.push_dispatch(
                    *pipeline_idx,
                    *grid,
                    *tg,
                    *tg_mem_bytes,
                    barrier_from_u16(*barrier_before)?,
                    &resolved_args,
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
                if (*pipeline_idx as usize) >= pipeline_count {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` indirect dispatch references pipeline_idx {pipeline_idx} >= {pipeline_count}",
                        sym.name
                    )));
                }
                if tg[0] == 0 || tg[1] == 0 || tg[2] == 0 {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` indirect dispatch requires non-zero tg dimensions (got {:?})",
                        sym.name, tg
                    )));
                }
                if *indirect_offset % 4 != 0 {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` indirect_offset {indirect_offset} is not 4-byte aligned",
                        sym.name
                    )));
                }
                let indirect = lookup_live_buffer(
                    *indirect_allocation_id,
                    allocations,
                    slab_staging_bufs,
                )
                .ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "program `{}` indirect dispatch allocation {indirect_allocation_id} missing",
                        sym.name
                    ))
                })?;
                // MTLDispatchThreadgroupsIndirectArguments is 3 x u32 = 12 bytes.
                let indirect_end = indirect_offset.checked_add(12).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "program `{}` indirect dispatch offset {indirect_offset} overflow",
                        sym.name
                    ))
                })?;
                if indirect_end > indirect.len() as u64 {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` indirect dispatch [{indirect_offset}..{indirect_end}) exceeds allocation {indirect_allocation_id} len {}",
                        sym.name,
                        indirect.len()
                    )));
                }
                let resolved_args = rebase_symbolic_bindings(
                    &sym.name,
                    bindings,
                    allocations,
                    slab_staging_bufs,
                    tensors,
                )?;
                prog.push_compute_dispatch_indirect(
                    *pipeline_idx,
                    indirect,
                    *indirect_offset,
                    *tg,
                    *tg_mem_bytes,
                    barrier_from_u16(*barrier_before)?,
                    &resolved_args,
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
                let src = lookup_live_buffer(*src_allocation_id, allocations, slab_staging_bufs)
                    .ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "program `{}` copy src allocation {src_allocation_id} missing",
                            sym.name
                        ))
                    })?;
                let dst = lookup_live_buffer(*dst_allocation_id, allocations, slab_staging_bufs)
                    .ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "program `{}` copy dst allocation {dst_allocation_id} missing",
                            sym.name
                        ))
                    })?;
                // M2: checked buffer-length bounds validation on BufferCopy.
                let src_end = u64::from(*src_offset)
                    .checked_add(u64::from(*size))
                    .ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "program `{}` copy src range overflow",
                            sym.name
                        ))
                    })?;
                if src_end > src.len() as u64 {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` copy src [{src_offset}..{src_end}) exceeds allocation {src_allocation_id} len {}",
                        sym.name,
                        src.len()
                    )));
                }
                let dst_end = u64::from(*dst_offset)
                    .checked_add(u64::from(*size))
                    .ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "program `{}` copy dst range overflow",
                            sym.name
                        ))
                    })?;
                if dst_end > dst.len() as u64 {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` copy dst [{dst_offset}..{dst_end}) exceeds allocation {dst_allocation_id} len {}",
                        sym.name,
                        dst.len()
                    )));
                }
                prog.push_buffer_copy(
                    src,
                    *src_offset,
                    dst,
                    *dst_offset,
                    *size,
                    barrier_from_u16(*barrier_before)?,
                );
            }
            SymbolicOp::BufferFill {
                dst_allocation_id,
                dst_offset,
                size,
                byte_value,
                barrier_before,
            } => {
                let dst = lookup_live_buffer(*dst_allocation_id, allocations, slab_staging_bufs)
                    .ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "program `{}` fill dst allocation {dst_allocation_id} missing",
                            sym.name
                        ))
                    })?;
                // M2: checked buffer-length bounds validation on BufferFill.
                let dst_end = u64::from(*dst_offset)
                    .checked_add(u64::from(*size))
                    .ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "program `{}` fill dst range overflow",
                            sym.name
                        ))
                    })?;
                if dst_end > dst.len() as u64 {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` fill dst [{dst_offset}..{dst_end}) exceeds allocation {dst_allocation_id} len {}",
                        sym.name,
                        dst.len()
                    )));
                }
                prog.push_buffer_fill(
                    dst,
                    *dst_offset,
                    *size,
                    *byte_value,
                    barrier_from_u16(*barrier_before)?,
                );
            }
            SymbolicOp::Collective {
                kind,
                dtype,
                src_allocation_id,
                src_offset,
                dst_allocation_id,
                dst_offset,
                byte_len,
                dst_byte_len,
                barrier_before,
            } => {
                if *barrier_before != 0 {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` collective must set barrier_before=0 (collective stages enforce their own MTLSharedEvent device barrier), got {barrier_before}",
                        sym.name
                    )));
                }
                let src = allocations.get(src_allocation_id).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "program `{}` collective src allocation {src_allocation_id} missing",
                        sym.name
                    ))
                })?;
                let dst = allocations.get(dst_allocation_id).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "program `{}` collective dst allocation {dst_allocation_id} missing",
                        sym.name
                    ))
                })?;
                let effective_dst_bytes = if *dst_byte_len == 0 {
                    *byte_len
                } else {
                    *dst_byte_len
                };
                let elem = dtype.element_bytes() as u64;
                if *byte_len == 0
                    || effective_dst_bytes == 0
                    || !byte_len.is_multiple_of(elem)
                    || !effective_dst_bytes.is_multiple_of(elem)
                {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` collective invalid byte lengths src={byte_len} dst={effective_dst_bytes} for {dtype:?}",
                        sym.name
                    )));
                }
                let src_end = src_offset.checked_add(*byte_len).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "program `{}` collective src range overflow",
                        sym.name
                    ))
                })?;
                if src_end > src.buffer.len() as u64 {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` collective src [{src_offset}..{src_end}) exceeds allocation `{}` len {}",
                        sym.name,
                        src.name,
                        src.buffer.len()
                    )));
                }
                let dst_end = dst_offset.checked_add(effective_dst_bytes).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "program `{}` collective dst range overflow",
                        sym.name
                    ))
                })?;
                if dst_end > dst.buffer.len() as u64 {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` collective dst [{dst_offset}..{dst_end}) exceeds allocation `{}` len {}",
                        sym.name,
                        dst.name,
                        dst.buffer.len()
                    )));
                }
                collective_stages.push(CollectiveStage {
                    before_gpu_op: prog.len(),
                    kind: *kind,
                    dtype: *dtype,
                    src_allocation_id: *src_allocation_id,
                    src_offset: *src_offset as usize,
                    dst_allocation_id: *dst_allocation_id,
                    dst_offset: *dst_offset as usize,
                    src_bytes: *byte_len as usize,
                    dst_bytes: effective_dst_bytes as usize,
                });
            }
        }
    }
    Ok((prog, collective_stages))
}

/// Recipe-free inspection of a serialized program to find the earliest op index `first_use_op`
/// consuming each distinct `EmbeddingRows` / companion `EmbeddingScales` table.
///
/// Returns stages sorted by strictly increasing `first_use_op` ONLY when:
/// - the graph binds `>= 2` distinct embedding `table_id`s,
/// - every bound table has a valid `first_use_op < sym_prog.ops.len()`, and
/// - all `first_use_op`s are strictly increasing (no two tables share the same first-use op).
pub(crate) fn compute_embedding_pipeline_stages(
    graph: &GraphContract,
    sym_prog: &SerializedProgram,
    serving_tensors: &[TensorDescriptor],
) -> Vec<EmbeddingTableStage> {
    if sym_prog.ops.is_empty() {
        return Vec::new();
    }
    let mut table_allocs: HashMap<u32, Vec<u32>> = HashMap::new();
    for inp in &graph.inputs {
        let src = ValueSource::try_from(inp.source).unwrap_or(ValueSource::Unspecified);
        if matches!(src, ValueSource::EmbeddingRows | ValueSource::EmbeddingScales) {
            let entry = table_allocs.entry(inp.embedding_table_id).or_default();
            if !entry.contains(&inp.allocation_id) {
                entry.push(inp.allocation_id);
            }
        }
    }
    if table_allocs.len() < 2 {
        return Vec::new();
    }

    let tensor_allocs: HashMap<u32, (u32, Option<u32>)> = serving_tensors
        .iter()
        .map(|t| {
            (
                t.id,
                (
                    t.data_allocation_id,
                    t.scale_plane.as_ref().map(|sp| sp.scale_allocation_id),
                ),
            )
        })
        .collect();

    // Reverse map `allocation_id -> Vec<table_id>` for O(1) lookup per op binding.
    let mut alloc_to_tables: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&tid, allocs) in &table_allocs {
        for &aid in allocs {
            alloc_to_tables.entry(aid).or_default().push(tid);
        }
    }

    let mut first_use: HashMap<u32, usize> = HashMap::with_capacity(table_allocs.len());
    let record_alloc = |first_use: &mut HashMap<u32, usize>, alloc_id: u32, op_idx: usize| {
        if let Some(tids) = alloc_to_tables.get(&alloc_id) {
            for &tid in tids {
                first_use.entry(tid).or_insert(op_idx);
            }
        }
    };

    for (op_idx, op) in sym_prog.ops.iter().enumerate() {
        if first_use.len() == table_allocs.len() {
            break;
        }
        match op {
            SymbolicOp::ComputeDispatch { bindings, .. } => {
                for b in bindings {
                    match *b {
                        SymbolicArg::BufferOffset { allocation_id, .. } => {
                            record_alloc(&mut first_use, allocation_id, op_idx);
                        }
                        SymbolicArg::TensorDesc { tensor_desc_id, .. } => {
                            if let Some(&(data_aid, scale_aid)) = tensor_allocs.get(&tensor_desc_id)
                            {
                                record_alloc(&mut first_use, data_aid, op_idx);
                                if let Some(said) = scale_aid {
                                    record_alloc(&mut first_use, said, op_idx);
                                }
                            }
                        }
                    }
                }
            }
            SymbolicOp::ComputeDispatchIndirect {
                indirect_allocation_id,
                bindings,
                ..
            } => {
                record_alloc(&mut first_use, *indirect_allocation_id, op_idx);
                for b in bindings {
                    match *b {
                        SymbolicArg::BufferOffset { allocation_id, .. } => {
                            record_alloc(&mut first_use, allocation_id, op_idx);
                        }
                        SymbolicArg::TensorDesc { tensor_desc_id, .. } => {
                            if let Some(&(data_aid, scale_aid)) = tensor_allocs.get(&tensor_desc_id)
                            {
                                record_alloc(&mut first_use, data_aid, op_idx);
                                if let Some(said) = scale_aid {
                                    record_alloc(&mut first_use, said, op_idx);
                                }
                            }
                        }
                    }
                }
            }
            SymbolicOp::BufferCopy {
                src_allocation_id,
                dst_allocation_id,
                ..
            } => {
                record_alloc(&mut first_use, *src_allocation_id, op_idx);
                record_alloc(&mut first_use, *dst_allocation_id, op_idx);
            }
            SymbolicOp::BufferFill {
                dst_allocation_id, ..
            } => {
                record_alloc(&mut first_use, *dst_allocation_id, op_idx);
            }
            SymbolicOp::Collective {
                src_allocation_id,
                dst_allocation_id,
                ..
            } => {
                record_alloc(&mut first_use, *src_allocation_id, op_idx);
                record_alloc(&mut first_use, *dst_allocation_id, op_idx);
            }
        }
    }

    if first_use.len() != table_allocs.len() {
        return Vec::new();
    }

    let mut stages: Vec<EmbeddingTableStage> = first_use
        .into_iter()
        .map(|(table_id, first_use_op)| EmbeddingTableStage {
            table_id,
            first_use_op,
        })
        .collect();
    stages.sort_unstable_by_key(|s| (s.first_use_op, s.table_id));

    if stages.windows(2).any(|w| w[1].first_use_op <= w[0].first_use_op) {
        return Vec::new();
    }
    stages
}

/// Recipe-free inspection of a `ProgramKind::Speculative` serialized program to discover a fused
/// single-submission Draft<->Verify `MTLSharedEvent` mailbox boundary.
///
/// Returns `Some((draft_ready_op, (draft_alloc_id, draft_byte_offset)))` ONLY when:
/// - `graph.kind == ProgramKind::Speculative`,
/// - `embedding_pipeline_stages` is non-empty (at least 2 strictly increasing table stages),
/// - `graph.inputs` declares a `ValueSource::DraftTokens` binding `(draft_alloc_id, draft_byte_offset)`,
/// - at least one op in `sym_prog.ops` references `draft_alloc_id`, and
/// - `draft_ready_op = last_draft_op + 1` satisfies
///   `0 < draft_ready_op <= embedding_pipeline_stages[0].first_use_op`.
pub(crate) fn compute_fused_draft_ready_op(
    graph: &GraphContract,
    sym_prog: &SerializedProgram,
    serving_tensors: &[TensorDescriptor],
    embedding_pipeline_stages: &[EmbeddingTableStage],
) -> Option<(usize, (u32, u64))> {
    if ProgramKind::try_from(graph.kind) != Ok(ProgramKind::Speculative)
        || sym_prog.ops.is_empty()
        || embedding_pipeline_stages.is_empty()
    {
        return None;
    }

    let dt_binding = graph.inputs.iter().find(|inp| {
        ValueSource::try_from(inp.source).unwrap_or(ValueSource::Unspecified)
            == ValueSource::DraftTokens
    })?;
    let draft_alloc_id = dt_binding.allocation_id;
    let draft_byte_offset = dt_binding.byte_offset;

    let tensor_allocs: HashMap<u32, (u32, Option<u32>)> = serving_tensors
        .iter()
        .map(|t| {
            (
                t.id,
                (
                    t.data_allocation_id,
                    t.scale_plane.as_ref().map(|sp| sp.scale_allocation_id),
                ),
            )
        })
        .collect();

    let arg_refs_draft = |arg: &SymbolicArg| -> bool {
        match *arg {
            SymbolicArg::BufferOffset { allocation_id, .. } => allocation_id == draft_alloc_id,
            SymbolicArg::TensorDesc { tensor_desc_id, .. } => tensor_allocs
                .get(&tensor_desc_id)
                .is_some_and(|&(data_aid, scale_aid)| {
                    data_aid == draft_alloc_id || scale_aid == Some(draft_alloc_id)
                }),
        }
    };

    let mut last_draft_op: Option<usize> = None;
    for (op_idx, op) in sym_prog.ops.iter().enumerate() {
        let touches = match op {
            SymbolicOp::ComputeDispatch { bindings, .. } => bindings.iter().any(arg_refs_draft),
            SymbolicOp::ComputeDispatchIndirect {
                indirect_allocation_id,
                bindings,
                ..
            } => *indirect_allocation_id == draft_alloc_id || bindings.iter().any(arg_refs_draft),
            SymbolicOp::BufferCopy {
                src_allocation_id,
                dst_allocation_id,
                ..
            } => *src_allocation_id == draft_alloc_id || *dst_allocation_id == draft_alloc_id,
            SymbolicOp::BufferFill {
                dst_allocation_id, ..
            } => *dst_allocation_id == draft_alloc_id,
            SymbolicOp::Collective {
                src_allocation_id,
                dst_allocation_id,
                ..
            } => *src_allocation_id == draft_alloc_id || *dst_allocation_id == draft_alloc_id,
        };
        if touches {
            last_draft_op = Some(op_idx);
        }
    }

    let draft_ready_op = last_draft_op?.checked_add(1)?;
    let first_embed_op = embedding_pipeline_stages[0].first_use_op;
    if draft_ready_op > 0 && draft_ready_op <= first_embed_op {
        Some((draft_ready_op, (draft_alloc_id, draft_byte_offset)))
    } else {
        None
    }
}

fn validate_graph_arg_bindings(
    graph: &GraphContract,
    allocations: &HashMap<u32, LiveAllocation>,
    slab_staging_bufs: &HashMap<u32, &Buffer>,
    tensors: &HashMap<u32, Tensor>,
) -> Result<(), ForgeError> {
    use superalloy_ingot::proto::ArgBindingTarget;
    for binding in &graph.arg_bindings {
        match binding.target {
            Some(ArgBindingTarget::BufferOffset(ao)) => {
                if lookup_live_buffer(ao.allocation_id, allocations, slab_staging_bufs).is_none() {
                    return Err(ForgeError::Contract(format!(
                        "graph `{}` arg binding references missing allocation {}",
                        graph.name, ao.allocation_id
                    )));
                }
            }
            Some(ArgBindingTarget::TensorDescId(tid)) => {
                if !tensors.contains_key(&tid) {
                    return Err(ForgeError::Contract(format!(
                        "graph `{}` arg binding references missing tensor {tid}",
                        graph.name
                    )));
                }
            }
            None => {}
        }
    }
    Ok(())
}

fn pair_speculative_draft_programs(
    programs: &[PreparedProgram],
    index_by_name: &HashMap<String, usize>,
) -> Result<Vec<Option<usize>>, ForgeError> {
    let mut pairs = Vec::with_capacity(programs.len());
    for prog in programs {
        if prog.kind != ProgramKind::Speculative {
            pairs.push(None);
            continue;
        }
        let draft_name = format!("{}__draft", prog.contract.name);
        let paired = index_by_name
            .get(&draft_name)
            .copied()
            .filter(|&d_idx| programs[d_idx].kind == ProgramKind::SpeculativeDraft);
        if paired.is_some() {
            match prog.contract.verify_tokens {
                Some(vt) if vt > 1 => {}
                other => {
                    return Err(ForgeError::Contract(format!(
                        "SpeculativeDraft-paired verify program `{}` must declare verify_tokens > 1 (got {:?})",
                        prog.contract.name, other
                    )));
                }
            }
        }
        pairs.push(paired);
    }
    Ok(pairs)
}

/// Pure contract-level helper matching each `ProgramKind::Speculative` graph `N` to its
/// paired `ProgramKind::SpeculativeDraft` graph `N__draft` (if present), rejecting any paired
/// verify graph whose `verify_tokens` is unset or `<= 1`.
#[cfg(test)]
pub(crate) fn pair_speculative_draft_contracts(
    graphs: &[GraphContract],
) -> Result<Vec<Option<usize>>, ForgeError> {
    let index_by_name: HashMap<&str, usize> = graphs
        .iter()
        .enumerate()
        .map(|(i, g)| (g.name.as_str(), i))
        .collect();
    let mut pairs = Vec::with_capacity(graphs.len());
    for g in graphs {
        if ProgramKind::try_from(g.kind) != Ok(ProgramKind::Speculative) {
            pairs.push(None);
            continue;
        }
        let draft_name = format!("{}__draft", g.name);
        let paired = index_by_name
            .get(draft_name.as_str())
            .copied()
            .filter(|&d_idx| {
                ProgramKind::try_from(graphs[d_idx].kind) == Ok(ProgramKind::SpeculativeDraft)
            });
        if paired.is_some() {
            match g.verify_tokens {
                Some(vt) if vt > 1 => {}
                other => {
                    return Err(ForgeError::Contract(format!(
                        "SpeculativeDraft-paired verify program `{}` must declare verify_tokens > 1 (got {:?})",
                        g.name, other
                    )));
                }
            }
        }
        pairs.push(paired);
    }
    Ok(pairs)
}

fn resolve_transport_layout(
    serving: &ServingContract,
    allocations: &HashMap<u32, LiveAllocation>,
) -> TransportLayout {
    let mut frame_index_alloc: Option<(u32, u64)> = None;
    let mut submission_seq_alloc: Option<(u32, u64)> = None;

    for g in &serving.graphs {
        for inp in &g.inputs {
            match ValueSource::try_from(inp.source) {
                Ok(ValueSource::FrameIndex) if frame_index_alloc.is_none() => {
                    frame_index_alloc = Some((inp.allocation_id, inp.byte_offset));
                }
                Ok(ValueSource::SubmissionSequence) if submission_seq_alloc.is_none() => {
                    submission_seq_alloc = Some((inp.allocation_id, inp.byte_offset));
                }
                _ => {}
            }
        }
    }

    if frame_index_alloc.is_none() {
        if let Some(a) = allocations.values().find(|a| a.name == ALLOC_FRAME_INDEX) {
            frame_index_alloc = Some((a.id, 0));
        }
    }
    if submission_seq_alloc.is_none() {
        if let Some(a) = allocations
            .values()
            .find(|a| a.name == ALLOC_SUBMISSION_SEQUENCE)
        {
            submission_seq_alloc = Some((a.id, 0));
        }
    }
    let completion_records_alloc = allocations
        .values()
        .find(|a| a.name == ALLOC_COMPLETION_RECORDS || a.name == "completion_records")
        .map(|a| a.id);

    let lane_capacity = (serving.max_active as usize).next_power_of_two();
    let completion_token_capacity =
        superalloy_ingot::resolve_completion_token_capacity(serving.completion_token_capacity)
            as usize;

    TransportLayout {
        frame_index_alloc,
        submission_seq_alloc,
        completion_records_alloc,
        lane_capacity,
        completion_token_capacity,
    }
}

/// Write a little-endian scalar or byte slice into a live allocation at `byte_offset`.
pub fn write_allocation_bytes(
    model: &mut NativeModel,
    allocation_id: u32,
    byte_offset: u64,
    src: &[u8],
) -> Result<(), ForgeError> {
    model.write_allocation_bytes(allocation_id, byte_offset, src)
}

#[cfg(test)]
mod tests {
    use super::*;
    use superalloy_ingot::proto::{ContinuationLayout, DynamicSizing};

    fn synthetic_device(working_set_gib: u64) -> DeviceInfo {
        DeviceInfo {
            name: "Apple M5 Pro".to_string(),
            supports_metal4: true,
            supports_apple10_nax: true,
            supports_placement_sparse: false,
            recommended_max_working_set_bytes: working_set_gib << 30,
            current_allocated_bytes: 0,
            max_buffer_length: 32 << 30,
            timestamp_frequency_hz: 24_000_000,
        }
    }

    fn synthetic_serving(max_active: u64, max_seq: u64, page_tokens: u64) -> ServingContract {
        ServingContract {
            model_id: "org/test".to_string(),
            identity: "test".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: 2,
            vocab: None,
            sampling_defaults: None,
            vision: None,
            frontend: None,
            cache_geometry: None,
            continuation: Some(ContinuationLayout {
                row_bytes: 1 << 20, // 1 MiB/row
                state_rows_per_request: 1,
                regions: vec![],
            }),
            max_active,
            max_sequence_tokens: max_seq,
            prefill_chunk_size: 512,
            page_tokens,
            completion_token_capacity: 8,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs: vec![],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
            diffusion: None,
            adapter: None,
            adapter_base_spans: Vec::new(),
            tiered_slabs: Vec::new(),
            slab_staging_allocation_ids: Vec::new(),
        }
    }

    fn dyn_alloc(id: u32, group: DynamicCapacityGroup, unit_bytes: u64, maximum: u64) -> Allocation {
        Allocation {
            id,
            name: format!("dyn_{id}"),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16384,
            sizing: Some(DynamicSizing {
                group: group as i32,
                unit_bytes,
                maximum,
            }),
            relocations: vec![],
        }
    }

    #[test]
    fn plan_dynamic_sizing_handles_uncapped_zero_max_and_limits() {
        let dev = synthetic_device(52); // 52 GiB working set
        let serving = synthetic_serving(4, 131_072, 64); // 128k max ctx, 64 tok/page
        // 4 MiB per KV page, maximum = 0 (uncapped!), 1 MiB per state row, maximum = 0
        let kv_alloc = dyn_alloc(1, DynamicCapacityGroup::KvPages, 4 << 20, 0);
        let st_alloc = dyn_alloc(2, DynamicCapacityGroup::StateRows, 1 << 20, 0);
        let specs = [&kv_alloc, &st_alloc];
        let fixed_bytes = 32 << 30; // 32 GiB weights

        // 1. Default Memory mode: maximum == 0 MUST be uncapped (NOT 0 pages!).
        let s_default = plan_dynamic_sizing(
            &serving,
            &specs,
            &dev,
            fixed_bytes,
            0,
            &ModelLoadConfig::default(),
        )
        .expect("default sizing");
        assert!(s_default.total_kv_pages > 4000);
        assert_eq!(s_default.effective_max_context, 131_072);
        assert_eq!(s_default.effective_max_active, 4);

        // 1b. Subtracting 2 GiB of embedding host RAM reduces KV pages by ~512 (2 GiB / 4 MiB)
        //     so KV cache never over-commits UMA!
        let s_with_emb = plan_dynamic_sizing(
            &serving,
            &specs,
            &dev,
            fixed_bytes,
            2 << 30,
            &ModelLoadConfig::default(),
        )
        .expect("sizing with 2 GiB embedding host RAM");
        assert_eq!(
            s_default.total_kv_pages.saturating_sub(s_with_emb.total_kv_pages),
            512
        );

        // 2. Tight Bytes limit (35 GiB = 32 GiB weights + 1 GiB headroom + 2 GiB remaining)
        //    shrinks total_kv_pages and effective_max_context automatically!
        let cfg_bytes = ModelLoadConfig {
            memory_limit: Some(MemoryLimit::Bytes(35 << 30)),
            ..ModelLoadConfig::default()
        };
        let s_bytes = plan_dynamic_sizing(&serving, &specs, &dev, fixed_bytes, 0, &cfg_bytes)
            .expect("tight bytes sizing");
        // ~2 GiB budget sheds requested concurrency 4 -> 3 to preserve the 8192-token floor.
        assert!(s_bytes.total_kv_pages > 450 && s_bytes.total_kv_pages <= 512);
        assert_eq!(s_bytes.effective_max_active, 3);
        assert_eq!(
            s_bytes.effective_max_context,
            u64::from(s_bytes.total_kv_pages.saturating_sub(1)) * 64
        );
        assert!(s_bytes.effective_max_context >= 8_192);
        assert!(s_bytes.effective_max_context < 131_072);

        // 2b. Bytes limit fails cleanly when fixed_bytes + embedding_host_ram_bytes + headroom > cap.
        assert!(matches!(
            plan_dynamic_sizing(&serving, &specs, &dev, fixed_bytes, 3 << 30, &cfg_bytes),
            Err(ForgeError::Capacity(_))
        ));

        // 3. Bytes limit below fixed weights + headroom fails with Capacity error.
        let cfg_too_small = ModelLoadConfig {
            memory_limit: Some(MemoryLimit::Bytes(32 << 30)),
            ..ModelLoadConfig::default()
        };
        assert!(matches!(
            plan_dynamic_sizing(&serving, &specs, &dev, fixed_bytes, 0, &cfg_too_small),
            Err(ForgeError::Capacity(_))
        ));

        // 4. Reserve limit (-16G => leaves 16 GiB + 1 GiB headroom = 17 GiB free => 3 GiB for state+KV).
        let cfg_res = ModelLoadConfig {
            memory_limit: Some(MemoryLimit::Reserve(16 << 30)),
            ..ModelLoadConfig::default()
        };
        let s_res = plan_dynamic_sizing(&serving, &specs, &dev, fixed_bytes, 0, &cfg_res)
            .expect("reserve sizing");
        assert!(s_res.total_kv_pages > s_bytes.total_kv_pages);
        assert!(s_res.total_kv_pages < s_default.total_kv_pages);

        // 5. Fraction limit (0.75 of 52 GiB = 39 GiB => 6 GiB for state+KV).
        let cfg_frac = ModelLoadConfig {
            memory_limit: Some(MemoryLimit::Fraction(0.75)),
            ..ModelLoadConfig::default()
        };
        let s_frac = plan_dynamic_sizing(&serving, &specs, &dev, fixed_bytes, 0, &cfg_frac)
            .expect("fraction sizing");
        assert!(s_frac.total_kv_pages > 1400 && s_frac.total_kv_pages <= 1536);

        // 6. KvCacheLimit::Context caps to 1x context + 1 output headroom page (256 + 1 = 257 pages)
        //    so prompts of exact length `effective_max_context == 16_384` pass admission (H5).
        let cfg_ctx = ModelLoadConfig {
            kv_cache_limit: KvCacheLimit::Context,
            max_context_override: Some(16_384),
            ..ModelLoadConfig::default()
        };
        let s_ctx = plan_dynamic_sizing(&serving, &specs, &dev, fixed_bytes, 0, &cfg_ctx)
            .expect("context mode sizing");
        // SF2: the intentional 1x-context pool cap must preserve requested concurrency (4),
        // not silently shed it to 1.
        assert_eq!(s_ctx.total_kv_pages, 257);
        assert_eq!(s_ctx.effective_max_active, 4);
        assert_eq!(s_ctx.effective_max_context, 16_384);

        // 7. KvCacheLimit::Concurrency with max_concurrency_override = 2 caps to 2 * (256 + 1) = 514 pages.
        let cfg_conc = ModelLoadConfig {
            kv_cache_limit: KvCacheLimit::Concurrency,
            max_context_override: Some(16_384),
            max_concurrency_override: Some(2),
            ..ModelLoadConfig::default()
        };
        let s_conc = plan_dynamic_sizing(&serving, &specs, &dev, fixed_bytes, 0, &cfg_conc)
            .expect("concurrency mode sizing");
        assert_eq!(s_conc.effective_max_active, 2);
        assert_eq!(s_conc.total_kv_pages, 514);
        assert_eq!(s_conc.effective_max_context, 16_384);

        // 8. Invalid max_concurrency_override (0 or > contract.max_active) fails cleanly.
        let cfg_bad0 = ModelLoadConfig {
            max_concurrency_override: Some(0),
            ..ModelLoadConfig::default()
        };
        assert!(matches!(
            plan_dynamic_sizing(&serving, &specs, &dev, fixed_bytes, 0, &cfg_bad0),
            Err(ForgeError::Capacity(_))
        ));
        let cfg_bad5 = ModelLoadConfig {
            max_concurrency_override: Some(5),
            ..ModelLoadConfig::default()
        };
        assert!(matches!(
            plan_dynamic_sizing(&serving, &specs, &dev, fixed_bytes, 0, &cfg_bad5),
            Err(ForgeError::Capacity(_))
        ));
    }

    #[test]
    fn plan_dynamic_sizing_defaults_to_interactive_fail_closed_and_honors_dedicated_host() {
        let dev = synthetic_device(52); // 52 GiB working set
        let serving = synthetic_serving(4, 131_072, 64); // 64 tok/page
        let kv_alloc = dyn_alloc(1, DynamicCapacityGroup::KvPages, 4 << 20, 0);
        let st_alloc = dyn_alloc(2, DynamicCapacityGroup::StateRows, 1 << 20, 0);
        let specs = [&kv_alloc, &st_alloc];

        // 127 KV pages are positive but below the 8192-token (128-page) single-request floor.
        let default_cfg = ModelLoadConfig {
            max_concurrency_override: Some(4),
            kv_pages_override: Some(127),
            state_rows_override: Some(64),
            min_cached_tokens_per_active: 8_192,
            ..ModelLoadConfig::default()
        };
        assert!(!default_cfg.dedicated_host);
        assert!(matches!(
            plan_dynamic_sizing(&serving, &specs, &dev, 0, 0, &default_cfg),
            Err(ForgeError::Capacity(_))
        ));

        let dedicated_cfg = ModelLoadConfig {
            dedicated_host: true,
            ..default_cfg
        };
        let sizing = plan_dynamic_sizing(&serving, &specs, &dev, 0, 0, &dedicated_cfg)
            .expect("dedicated host clamps the single-request floor to available KV pages");
        assert_eq!(sizing.effective_max_active, 1);
        assert_eq!(sizing.total_kv_pages, 127);
        assert_eq!(
            sizing.effective_max_context,
            u64::from(sizing.total_kv_pages.saturating_sub(1)) * 64
        );
    }

    #[test]
    fn plan_serving_capacity_uses_exact_fraction_and_sheds_concurrency() {
        let dev10 = synthetic_device(10);
        let serving1 = synthetic_serving(1, 4096, 64);
        let kv_alloc = dyn_alloc(1, DynamicCapacityGroup::KvPages, 4 << 20, 0);
        let st_alloc = dyn_alloc(2, DynamicCapacityGroup::StateRows, 1 << 20, 0);
        let cfg_frac = ModelLoadConfig {
            memory_limit: Some(MemoryLimit::Fraction(0.7)),
            ..ModelLoadConfig::default()
        };
        let plan = plan_serving_capacity(
            &serving1,
            &[&kv_alloc, &st_alloc],
            &dev10,
            0,
            0,
            &cfg_frac,
            DeviceMemoryTopology::InteractiveUnified,
        )
        .expect("exact fraction serving capacity");
        // 0.7 * 10 GiB = 7 GiB exactly, minus 1 GiB UMA headroom => 6 GiB available.
        assert_eq!(plan.available_memory_bytes, 6 << 30);
        let state_bytes = 12 * (1 << 20);
        assert_eq!(plan.kv_budget_bytes, (6 << 30) - state_bytes);
        assert_eq!(
            u64::from(plan.sizing.total_kv_pages),
            ((6 << 30) - state_bytes) / (4 << 20)
        );
        assert_eq!(plan.sizing.effective_max_context, 4096);

        // Tight KV budget sheds requested concurrency 16 -> 4 to preserve >= 8192 tokens/req.
        let dev52 = synthetic_device(52);
        let serving16 = synthetic_serving(16, 131_072, 64);
        let cfg_shed = ModelLoadConfig {
            max_concurrency_override: Some(16),
            kv_pages_override: Some(512),
            state_rows_override: Some(64),
            min_cached_tokens_per_active: 8_192,
            ..ModelLoadConfig::default()
        };
        let plan = plan_serving_capacity(
            &serving16,
            &[&kv_alloc, &st_alloc],
            &dev52,
            0,
            0,
            &cfg_shed,
            DeviceMemoryTopology::DedicatedUnified,
        )
        .expect("shedding capacity plan");
        assert_eq!(plan.sizing.effective_max_active, 4);
        assert_eq!(plan.concurrency.effective_max_active, 4);
        assert_eq!(plan.concurrency.shed_concurrency_from, Some(16));
        assert_eq!(plan.concurrency.effective_context_tokens, 8_192);
        assert_eq!(
            plan.sizing.effective_max_context,
            u64::from(plan.sizing.total_kv_pages.saturating_sub(1)) * 64
        );
        assert_eq!(plan.topology, DeviceMemoryTopology::DedicatedUnified);

        let sizing = plan_dynamic_sizing(
            &serving16,
            &[&kv_alloc, &st_alloc],
            &dev52,
            0,
            0,
            &cfg_shed,
        )
        .expect("dynamic sizing sheds through shared planner");
        assert_eq!(sizing.effective_max_active, 4);
        assert_eq!(
            sizing.effective_max_context,
            u64::from(sizing.total_kv_pages.saturating_sub(1)) * 64
        );

        // Even one active request cannot fit the 8192-token floor in 127 pages: interactive
        // unified memory fails closed, while dedicated unified memory clamps the floor.
        let cfg_too_tight = ModelLoadConfig {
            max_concurrency_override: Some(16),
            kv_pages_override: Some(127),
            state_rows_override: Some(64),
            min_cached_tokens_per_active: 8_192,
            ..ModelLoadConfig::default()
        };
        assert!(matches!(
            plan_serving_capacity(
                &serving16,
                &[&kv_alloc, &st_alloc],
                &dev52,
                0,
                0,
                &cfg_too_tight,
                DeviceMemoryTopology::InteractiveUnified,
            ),
            Err(ForgeError::Capacity(_))
        ));
        let dedicated_tight = plan_serving_capacity(
            &serving16,
            &[&kv_alloc, &st_alloc],
            &dev52,
            0,
            0,
            &cfg_too_tight,
            DeviceMemoryTopology::DedicatedUnified,
        )
        .expect("dedicated unified memory clamps the single-request floor");
        assert_eq!(dedicated_tight.sizing.effective_max_active, 1);
        assert_eq!(dedicated_tight.concurrency.effective_context_tokens, 8_128);
    }

    #[test]
    fn plan_serving_capacity_sheds_concurrency_on_tight_state_row_and_kv_pressure() {
        let dev = synthetic_device(52);
        let serving = synthetic_serving(4, 131_072, 64);
        let kv_alloc = dyn_alloc(1, DynamicCapacityGroup::KvPages, 4 << 20, 0);
        // 256 MiB/state row makes 4-slot default state rows dominate the KV budget.
        let st_alloc = dyn_alloc(2, DynamicCapacityGroup::StateRows, 256 << 20, 0);

        // 10.5 GiB Bytes cap => 9.5 GiB (9727 MiB) available after 1 GiB UMA headroom.
        // At active=4, 36 default state rows consume 9216 MiB, leaving 511 MiB => 127 KV pages
        // (< 128-page 8192-token floor). This used to propagate `ForgeError::Capacity` via `?`
        // before shedding; reducing active frees 8 state rows (2 GiB) and succeeds at active=3.
        let cfg = ModelLoadConfig {
            memory_limit: Some(MemoryLimit::Bytes(10_751 << 20)),
            ..ModelLoadConfig::default()
        };
        let plan = plan_serving_capacity(
            &serving,
            &[&kv_alloc, &st_alloc],
            &dev,
            0,
            0,
            &cfg,
            DeviceMemoryTopology::DedicatedUnified,
        )
        .expect("must shed active=4 -> 3 instead of erroring early");
        assert_eq!(plan.sizing.effective_max_active, 3);
        assert_eq!(plan.concurrency.effective_max_active, 3);
        assert_eq!(plan.concurrency.shed_concurrency_from, Some(4));
        assert!(u64::from(plan.sizing.total_kv_pages) >= 3 * 128);
        assert!(plan.sizing.effective_max_context >= 8_192);

        // 10024 MiB cap => 9000 MiB available (< 9 * 1024 MiB = 9216 MiB minimum state rows for
        // active=4) similarly sheds concurrency when state-row bytes alone exceed the budget.
        let st_alloc_1g = dyn_alloc(3, DynamicCapacityGroup::StateRows, 1024 << 20, 0);
        let cfg_state = ModelLoadConfig {
            memory_limit: Some(MemoryLimit::Bytes(10_024 << 20)),
            ..ModelLoadConfig::default()
        };
        let plan_state = plan_serving_capacity(
            &serving,
            &[&kv_alloc, &st_alloc_1g],
            &dev,
            0,
            0,
            &cfg_state,
            DeviceMemoryTopology::DedicatedUnified,
        )
        .expect("must shed concurrency when active=4 state rows exceed available bytes");
        assert!(plan_state.sizing.effective_max_active < 4);
        assert_eq!(plan_state.concurrency.shed_concurrency_from, Some(4));

        // Only when active == 1 cannot fit the floor do we fail with Capacity.
        let cfg_impossible = ModelLoadConfig {
            memory_limit: Some(MemoryLimit::Bytes(1_025 << 20)),
            ..ModelLoadConfig::default()
        };
        assert!(matches!(
            plan_serving_capacity(
                &serving,
                &[&kv_alloc, &st_alloc],
                &dev,
                0,
                0,
                &cfg_impossible,
                DeviceMemoryTopology::DedicatedUnified,
            ),
            Err(ForgeError::Capacity(_))
        ));
    }

    #[test]
    fn plan_serving_capacity_context_mode_preserves_explicit_concurrency() {
        let dev = synthetic_device(52);
        let serving = synthetic_serving(4, 131_072, 64);
        let kv_alloc = dyn_alloc(1, DynamicCapacityGroup::KvPages, 4 << 20, 0);
        let st_alloc = dyn_alloc(2, DynamicCapacityGroup::StateRows, 1 << 20, 0);
        let cfg = ModelLoadConfig {
            kv_cache_limit: KvCacheLimit::Context,
            max_context_override: Some(16_384),
            max_concurrency_override: Some(3),
            ..ModelLoadConfig::default()
        };
        let plan = plan_serving_capacity(
            &serving,
            &[&kv_alloc, &st_alloc],
            &dev,
            0,
            0,
            &cfg,
            DeviceMemoryTopology::InteractiveUnified,
        )
        .expect("context mode sizing");
        assert_eq!(plan.sizing.effective_max_active, 3);
        assert_eq!(plan.concurrency.effective_max_active, 3);
        assert_eq!(plan.concurrency.shed_concurrency_from, None);
        assert_eq!(plan.sizing.total_kv_pages, 257);
        assert_eq!(plan.sizing.effective_max_context, 16_384);
    }

    #[test]
    fn plan_serving_capacity_rejects_encode_only_contracts() {
        let dev = synthetic_device(52);
        let mut serving = synthetic_serving(4, 131_072, 0);
        serving.graphs = vec![GraphContract {
            name: "encode".to_string(),
            kind: ProgramKind::Encode as i32,
            ..GraphContract::default()
        }];
        let kv_alloc = dyn_alloc(1, DynamicCapacityGroup::KvPages, 4 << 20, 0);
        let st_alloc = dyn_alloc(2, DynamicCapacityGroup::StateRows, 1 << 20, 0);
        let err = plan_serving_capacity(
            &serving,
            &[&kv_alloc, &st_alloc],
            &dev,
            0,
            0,
            &ModelLoadConfig::default(),
            DeviceMemoryTopology::InteractiveUnified,
        )
        .expect_err("encode-only contracts must fail closed at load-time planning");
        assert!(matches!(err, ForgeError::Contract(_)));
        assert_eq!(
            err.to_string(),
            "contract error: stateless Encode-only cores are not yet supported by the autoregressive runtime"
        );
    }

    #[test]
    fn plan_serving_capacity_supports_diffusion_only_zero_kv_pages() {
        let dev = synthetic_device(52);
        let mut serving = synthetic_serving(4, 512, 0);
        serving.model_contract_version = 4;
        serving.graphs = vec![
            GraphContract {
                name: "diff_encode".to_string(),
                kind: ProgramKind::DiffusionEncode as i32,
                ..GraphContract::default()
            },
            GraphContract {
                name: "diff_denoise".to_string(),
                kind: ProgramKind::DiffusionDenoise as i32,
                ..GraphContract::default()
            },
            GraphContract {
                name: "diff_decode".to_string(),
                kind: ProgramKind::DiffusionDecode as i32,
                ..GraphContract::default()
            },
        ];
        // Explicit maximum = 3 caps active concurrency cleanly at 2 (1 null + 2 exec = 3 rows).
        let st_alloc = dyn_alloc(1, DynamicCapacityGroup::StateRows, 256 << 20, 3);
        let plan = plan_serving_capacity(
            &serving,
            &[&st_alloc],
            &dev,
            10 << 30,
            0,
            &ModelLoadConfig::default(),
            DeviceMemoryTopology::InteractiveUnified,
        )
        .expect("diffusion-only core with zero KV pages must plan cleanly");
        assert_eq!(plan.sizing.total_kv_pages, 0);
        assert_eq!(plan.sizing.page_bytes_total, 0);
        assert_eq!(plan.sizing.total_state_rows, 3);
        assert_eq!(plan.sizing.effective_max_active, 2);
        assert_eq!(plan.concurrency.shed_concurrency_from, Some(4));

        // Insufficient UMA budget for even 1 active request fails closed.
        let tiny_cfg = ModelLoadConfig {
            memory_limit: Some(MemoryLimit::Bytes(128 << 20)),
            ..ModelLoadConfig::default()
        };
        assert!(plan_serving_capacity(
            &serving,
            &[&st_alloc],
            &dev,
            0,
            0,
            &tiny_cfg,
            DeviceMemoryTopology::InteractiveUnified,
        )
        .is_err());
    }

    #[test]
    fn h6_draft_kv_ring_counted_in_state_row_bytes_and_m2_bounds_check_buffer_ops() {
        let dev = synthetic_device(52);
        let serving = synthetic_serving(4, 4096, 64);
        let kv_alloc = dyn_alloc(1, DynamicCapacityGroup::KvPages, 4 << 20, 0);
        let st_alloc = dyn_alloc(2, DynamicCapacityGroup::StateRows, 1 << 20, 0);
        let mut draft_k = dyn_alloc(3, DynamicCapacityGroup::StateRows, 256 << 10, 0);
        draft_k.name = "state.draft_kv_ring_k".to_string();
        let mut draft_v = dyn_alloc(4, DynamicCapacityGroup::StateRows, 256 << 10, 0);
        draft_v.name = "state.draft_kv_ring_v".to_string();

        let s = plan_dynamic_sizing(
            &serving,
            &[&kv_alloc, &st_alloc, &draft_k, &draft_v],
            &dev,
            1 << 30,
            0,
            &ModelLoadConfig::default(),
        )
        .expect("sizing with draft_kv_ring");
        // H6: state_row_bytes MUST include main continuation row + both draft_kv_ring_{k,v} slices!
        assert_eq!(s.state_row_bytes, (1 << 20) + (256 << 10) + (256 << 10));

        // M2: rebase_symbolic_program MUST reject out-of-bounds BufferCopy and BufferFill ops!
        let mut allocs = HashMap::new();
        let dev_live = Device::open(0).expect("metal device");
        let b1 = dev_live.alloc_buffer(64).expect("buf1");
        let b2 = dev_live.alloc_buffer(64).expect("buf2");
        let make_rt = |id: u32, buffer: Buffer| LiveAllocation {
            id,
            name: format!("b{id}"),
            storage_class: StorageClass::RetainedStorage,
            dynamic_group: None,
            unit_bytes: 64,
            logical_bytes: 64,
            zero_copy_mmap: false,
            buffer,
        };
        allocs.insert(1, make_rt(1, b1));
        allocs.insert(2, make_rt(2, b2));
        let tensors = HashMap::new();
        let no_slabs = HashMap::new();

        let oob_copy = SerializedProgram {
            name: "oob_copy".to_string(),
            ops: vec![SymbolicOp::BufferCopy {
                src_allocation_id: 1,
                src_offset: 32,
                dst_allocation_id: 2,
                dst_offset: 0,
                size: 48, // 32 + 48 = 80 > 64 -> OOB!
                barrier_before: 0,
            }],
        };
        assert!(rebase_symbolic_program(&oob_copy, &allocs, &no_slabs, &tensors, 0).is_err());

        let oob_fill = SerializedProgram {
            name: "oob_fill".to_string(),
            ops: vec![SymbolicOp::BufferFill {
                dst_allocation_id: 1,
                dst_offset: 60,
                size: 8, // 60 + 8 = 68 > 64 -> OOB!
                byte_value: 0,
                barrier_before: 0,
            }],
        };
        assert!(rebase_symbolic_program(&oob_fill, &allocs, &no_slabs, &tensors, 0).is_err());

        let ok_copy = SerializedProgram {
            name: "ok_copy".to_string(),
            ops: vec![SymbolicOp::BufferCopy {
                src_allocation_id: 1,
                src_offset: 16,
                dst_allocation_id: 2,
                dst_offset: 16,
                size: 48, // 16 + 48 = 64 <= 64 -> OK!
                barrier_before: 0,
            }],
        };
        assert!(rebase_symbolic_program(&ok_copy, &allocs, &no_slabs, &tensors, 0).is_ok());

        // ComputeDispatchIndirect alignment, bounds, overflow, and missing-allocation guards.
        let unaligned_ind = SerializedProgram {
            name: "unaligned_ind".to_string(),
            ops: vec![SymbolicOp::ComputeDispatchIndirect {
                pipeline_idx: 0,
                indirect_allocation_id: 1,
                indirect_offset: 2, // not 4-byte aligned!
                tg: [4, 1, 1],
                tg_mem_bytes: 0,
                barrier_before: 2,
                bindings: vec![],
            }],
        };
        let err = rebase_symbolic_program(&unaligned_ind, &allocs, &no_slabs, &tensors, 1)
            .expect_err("unaligned indirect_offset must fail");
        assert!(err.to_string().contains("4-byte aligned"));

        let oob_ind = SerializedProgram {
            name: "oob_ind".to_string(),
            ops: vec![SymbolicOp::ComputeDispatchIndirect {
                pipeline_idx: 0,
                indirect_allocation_id: 1,
                indirect_offset: 56, // 56 + 12 = 68 > 64 -> OOB!
                tg: [4, 1, 1],
                tg_mem_bytes: 0,
                barrier_before: 2,
                bindings: vec![],
            }],
        };
        assert!(rebase_symbolic_program(&oob_ind, &allocs, &no_slabs, &tensors, 1).is_err());

        let overflow_ind = SerializedProgram {
            name: "overflow_ind".to_string(),
            ops: vec![SymbolicOp::ComputeDispatchIndirect {
                pipeline_idx: 0,
                indirect_allocation_id: 1,
                indirect_offset: u64::MAX - 3, // divisible by 4, overflows + 12
                tg: [4, 1, 1],
                tg_mem_bytes: 0,
                barrier_before: 0,
                bindings: vec![],
            }],
        };
        assert!(rebase_symbolic_program(&overflow_ind, &allocs, &no_slabs, &tensors, 1).is_err());

        let missing_alloc_ind = SerializedProgram {
            name: "missing_ind".to_string(),
            ops: vec![SymbolicOp::ComputeDispatchIndirect {
                pipeline_idx: 0,
                indirect_allocation_id: 99,
                indirect_offset: 0,
                tg: [4, 1, 1],
                tg_mem_bytes: 0,
                barrier_before: 0,
                bindings: vec![],
            }],
        };
        assert!(rebase_symbolic_program(&missing_alloc_ind, &allocs, &no_slabs, &tensors, 1).is_err());

        let ok_ind = SerializedProgram {
            name: "ok_ind".to_string(),
            ops: vec![SymbolicOp::ComputeDispatchIndirect {
                pipeline_idx: 0,
                indirect_allocation_id: 1,
                indirect_offset: 52, // 52 + 12 == 64, 52 % 4 == 0 -> exact boundary OK!
                tg: [4, 1, 1],
                tg_mem_bytes: 0,
                barrier_before: 2,
                bindings: vec![SymbolicArg::BufferOffset {
                    slot: 0,
                    allocation_id: 2,
                    byte_offset: 0,
                }],
            }],
        };
        let (rebased, coll_stages) =
            rebase_symbolic_program(&ok_ind, &allocs, &no_slabs, &tensors, 1)
                .expect("exact-boundary indirect dispatch must succeed");
        assert!(coll_stages.is_empty());
        assert_eq!(rebased.ops().len(), 1);
        assert_eq!(
            rebased.ops()[0].op_type,
            superalloy_quench::OpType::ComputeDispatchIndirect as u32
        );
        let expected_addr = allocs[&1].buffer.gpu_address() + 52;
        let encoded_addr = (rebased.ops()[0].grid[0] as u64)
            | ((rebased.ops()[0].grid[1] as u64) << 32);
        assert_eq!(encoded_addr, expected_addr);

        // Phase 2B: validate SymbolicOp::Collective rebasing + bounds + alignment guards.
        let ok_coll = SerializedProgram {
            name: "ok_coll".to_string(),
            ops: vec![
                SymbolicOp::BufferFill {
                    dst_allocation_id: 1,
                    dst_offset: 0,
                    size: 16,
                    byte_value: 1,
                    barrier_before: 0,
                },
                SymbolicOp::Collective {
                    kind: CollectiveOpKind::AllReduceSum,
                    dtype: CollectiveOpDtype::Bf16,
                    src_allocation_id: 1,
                    src_offset: 0,
                    dst_allocation_id: 2,
                    dst_offset: 0,
                    byte_len: 16,
                    dst_byte_len: 0,
                    barrier_before: 0,
                },
                SymbolicOp::BufferCopy {
                    src_allocation_id: 2,
                    src_offset: 0,
                    dst_allocation_id: 1,
                    dst_offset: 0,
                    size: 16,
                    barrier_before: 2,
                },
            ],
        };
        let (coll_prog, stages) = rebase_symbolic_program(&ok_coll, &allocs, &no_slabs, &tensors, 0)
            .expect("valid collective");
        assert_eq!(coll_prog.len(), 2);
        assert_eq!(stages.len(), 1);
        assert_eq!(stages[0].before_gpu_op, 1);
        assert_eq!(stages[0].src_bytes, 16);
        assert_eq!(stages[0].dst_bytes, 16);

        let oob_coll = SerializedProgram {
            name: "oob_coll".to_string(),
            ops: vec![SymbolicOp::Collective {
                kind: CollectiveOpKind::AllReduceSum,
                dtype: CollectiveOpDtype::Bf16,
                src_allocation_id: 1,
                src_offset: 56,
                dst_allocation_id: 2,
                dst_offset: 0,
                byte_len: 16,
                dst_byte_len: 0,
                barrier_before: 0,
            }],
        };
        assert!(rebase_symbolic_program(&oob_coll, &allocs, &no_slabs, &tensors, 0).is_err());

        let odd_bf16_coll = SerializedProgram {
            name: "odd_coll".to_string(),
            ops: vec![SymbolicOp::Collective {
                kind: CollectiveOpKind::AllReduceSum,
                dtype: CollectiveOpDtype::Bf16,
                src_allocation_id: 1,
                src_offset: 0,
                dst_allocation_id: 2,
                dst_offset: 0,
                byte_len: 15,
                dst_byte_len: 0,
                barrier_before: 0,
            }],
        };
        assert!(rebase_symbolic_program(&odd_bf16_coll, &allocs, &no_slabs, &tensors, 0).is_err());

        let bad_barrier_coll = SerializedProgram {
            name: "bad_barrier_coll".to_string(),
            ops: vec![SymbolicOp::Collective {
                kind: CollectiveOpKind::AllReduceSum,
                dtype: CollectiveOpDtype::Bf16,
                src_allocation_id: 1,
                src_offset: 0,
                dst_allocation_id: 2,
                dst_offset: 0,
                byte_len: 16,
                dst_byte_len: 0,
                barrier_before: 2,
            }],
        };
        assert!(rebase_symbolic_program(&bad_barrier_coll, &allocs, &no_slabs, &tensors, 0).is_err());
    }

    #[test]
    fn pair_speculative_draft_contracts_rejects_missing_or_unit_verify_tokens() {
        for bad_verify_tokens in [None, Some(0), Some(1)] {
            let graphs = vec![
                GraphContract {
                    name: "spec_b1_d3".to_string(),
                    kind: ProgramKind::Speculative as i32,
                    batch_capacity: 1,
                    token_capacity: 4,
                    verify_tokens: bad_verify_tokens,
                    ..GraphContract::default()
                },
                GraphContract {
                    name: "spec_b1_d3__draft".to_string(),
                    kind: ProgramKind::SpeculativeDraft as i32,
                    batch_capacity: 1,
                    token_capacity: 3,
                    draft_tokens: Some(3),
                    ..GraphContract::default()
                },
            ];
            assert!(
                matches!(
                    pair_speculative_draft_contracts(&graphs),
                    Err(ForgeError::Contract(_))
                ),
                "paired Speculative verify_tokens={bad_verify_tokens:?} must fail with Contract error"
            );
        }

        // Valid paired verify_tokens=4 succeeds.
        let ok_graphs = vec![
            GraphContract {
                name: "spec_b1_d3".to_string(),
                kind: ProgramKind::Speculative as i32,
                batch_capacity: 1,
                token_capacity: 4,
                verify_tokens: Some(4),
                ..GraphContract::default()
            },
            GraphContract {
                name: "spec_b1_d3__draft".to_string(),
                kind: ProgramKind::SpeculativeDraft as i32,
                batch_capacity: 1,
                token_capacity: 3,
                draft_tokens: Some(3),
                ..GraphContract::default()
            },
        ];
        assert_eq!(
            pair_speculative_draft_contracts(&ok_graphs).unwrap(),
            vec![Some(1), None]
        );
    }

    #[test]
    fn compute_embedding_pipeline_stages_discovers_strictly_increasing_first_use_ops() {
        use superalloy_ingot::proto::{InputIndexing, ValueBinding};

        let make_binding = |alloc_id: u32, table_id: u32, src: ValueSource| ValueBinding {
            source: src as i32,
            allocation_id: alloc_id,
            byte_offset: 0,
            indexing: InputIndexing::Unspecified as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: table_id,
        };
        let make_dispatch = |allocs: &[u32]| SymbolicOp::ComputeDispatch {
            pipeline_idx: 0,
            grid: [1, 1, 1],
            tg: [1, 1, 1],
            tg_mem_bytes: 0,
            barrier_before: 0,
            bindings: allocs
                .iter()
                .enumerate()
                .map(|(s, &aid)| SymbolicArg::BufferOffset {
                    slot: s as u8,
                    allocation_id: aid,
                    byte_offset: 0,
                })
                .collect(),
        };

        // 4 tables declared out of order in contract.inputs, with Table 1 having companion
        // scales used earlier (op 5) than its rows (op 6) -> first_use_op must take min = 5!
        let graph = GraphContract {
            name: "prefill_4096".to_string(),
            kind: ProgramKind::Prefill as i32,
            inputs: vec![
                make_binding(30, 3, ValueSource::EmbeddingRows),
                make_binding(10, 0, ValueSource::EmbeddingRows),
                make_binding(20, 1, ValueSource::EmbeddingRows),
                make_binding(21, 1, ValueSource::EmbeddingScales),
                make_binding(25, 2, ValueSource::EmbeddingRows),
            ],
            ..GraphContract::default()
        };
        let sym = SerializedProgram {
            name: "prefill_4096".to_string(),
            ops: vec![
                make_dispatch(&[1]),     // op 0: Layer 0 (no embedding table)
                make_dispatch(&[1, 10]), // op 1: Table 0 rows
                make_dispatch(&[1]),     // op 2
                make_dispatch(&[1]),     // op 3
                make_dispatch(&[1]),     // op 4
                make_dispatch(&[1, 21]), // op 5: Table 1 companion scales (min!)
                make_dispatch(&[1, 20]), // op 6: Table 1 rows
                make_dispatch(&[1, 25]), // op 7: Table 2 rows
                make_dispatch(&[1, 30]), // op 8: Table 3 rows
            ],
        };
        let stages = compute_embedding_pipeline_stages(&graph, &sym, &[]);
        assert_eq!(
            stages,
            vec![
                EmbeddingTableStage {
                    table_id: 0,
                    first_use_op: 1,
                },
                EmbeddingTableStage {
                    table_id: 1,
                    first_use_op: 5,
                },
                EmbeddingTableStage {
                    table_id: 2,
                    first_use_op: 7,
                },
                EmbeddingTableStage {
                    table_id: 3,
                    first_use_op: 8,
                },
            ]
        );

        // Tied first_use_op (tables 0 and 1 both first consumed in op 1) -> returns empty!
        let sym_tied = SerializedProgram {
            name: "prefill_tied".to_string(),
            ops: vec![
                make_dispatch(&[1]),
                make_dispatch(&[10, 20]),
                make_dispatch(&[25]),
                make_dispatch(&[30]),
            ],
        };
        assert!(compute_embedding_pipeline_stages(&graph, &sym_tied, &[]).is_empty());

        // Single table -> returns empty!
        let graph_single = GraphContract {
            name: "prefill_1t".to_string(),
            kind: ProgramKind::Prefill as i32,
            inputs: vec![make_binding(10, 0, ValueSource::EmbeddingRows)],
            ..GraphContract::default()
        };
        assert!(compute_embedding_pipeline_stages(&graph_single, &sym, &[]).is_empty());
    }

    #[test]
    fn compute_fused_draft_ready_op_discovers_mailbox_boundary_and_rejects_invalid() {
        use superalloy_ingot::proto::{InputIndexing, ValueBinding};

        let make_binding =
            |alloc_id: u32, byte_offset: u64, table_id: u32, src: ValueSource| ValueBinding {
                source: src as i32,
                allocation_id: alloc_id,
                byte_offset,
                indexing: InputIndexing::Unspecified as i32,
                value_offset: 0,
                padding: 0,
                core_parameter_index: 0,
                embedding_table_id: table_id,
            };
        let make_dispatch = |allocs: &[u32]| SymbolicOp::ComputeDispatch {
            pipeline_idx: 0,
            grid: [1, 1, 1],
            tg: [1, 1, 1],
            tg_mem_bytes: 0,
            barrier_before: 0,
            bindings: allocs
                .iter()
                .enumerate()
                .map(|(s, &aid)| SymbolicArg::BufferOffset {
                    slot: s as u8,
                    allocation_id: aid,
                    byte_offset: 0,
                })
                .collect(),
        };

        let spec_graph = GraphContract {
            name: "spec_b2_d3".to_string(),
            kind: ProgramKind::Speculative as i32,
            verify_tokens: Some(4),
            inputs: vec![
                make_binding(50, 16, 0, ValueSource::DraftTokens),
                make_binding(10, 0, 0, ValueSource::EmbeddingRows),
                make_binding(20, 0, 1, ValueSource::EmbeddingRows),
            ],
            ..GraphContract::default()
        };

        // 1. Draft touches alloc 50 in ops 0..=1, Layer 0 runs in ops 2..=3, Table 0 first used
        //    at op 4, Table 1 first used at op 6 -> draft_ready_op == 2 <= 4!
        let sym_with_layer0 = SerializedProgram {
            name: "spec_b2_d3".to_string(),
            ops: vec![
                make_dispatch(&[1, 50]), // op 0: draft step 0
                make_dispatch(&[1, 50]), // op 1: draft finish / verify-prepare
                make_dispatch(&[1]),     // op 2: Layer 0 op A (no wait!)
                make_dispatch(&[1]),     // op 3: Layer 0 op B (no wait!)
                make_dispatch(&[1, 10]), // op 4: Table 0 first use
                make_dispatch(&[1]),     // op 5
                make_dispatch(&[1, 20]), // op 6: Table 1 first use
            ],
        };
        let stages = compute_embedding_pipeline_stages(&spec_graph, &sym_with_layer0, &[]);
        assert_eq!(stages.len(), 2);
        assert_eq!(
            compute_fused_draft_ready_op(&spec_graph, &sym_with_layer0, &[], &stages),
            Some((2, (50, 16)))
        );

        // 2. Boundary case: draft_ready_op == stages[0].first_use_op (no Layer 0 gap) is valid!
        let sym_tight = SerializedProgram {
            name: "spec_b2_d3".to_string(),
            ops: vec![
                make_dispatch(&[1, 50]), // op 0: draft
                make_dispatch(&[1, 10]), // op 1: Table 0 first use (draft_ready_op == 1 == first_use_op)
                make_dispatch(&[1, 20]), // op 2: Table 1 first use
            ],
        };
        let stages_tight = compute_embedding_pipeline_stages(&spec_graph, &sym_tight, &[]);
        assert_eq!(
            compute_fused_draft_ready_op(&spec_graph, &sym_tight, &[], &stages_tight),
            Some((1, (50, 16)))
        );

        // 3. Reject when DraftTokens alloc 50 is referenced AFTER Table 0's first_use_op!
        let sym_late_draft = SerializedProgram {
            name: "spec_b2_d3".to_string(),
            ops: vec![
                make_dispatch(&[1, 50]), // op 0
                make_dispatch(&[1, 10]), // op 1: Table 0
                make_dispatch(&[1, 50]), // op 2: touches alloc 50 late -> draft_ready_op = 3 > 1!
                make_dispatch(&[1, 20]), // op 3: Table 1
            ],
        };
        let stages_late = compute_embedding_pipeline_stages(&spec_graph, &sym_late_draft, &[]);
        assert_eq!(
            compute_fused_draft_ready_op(&spec_graph, &sym_late_draft, &[], &stages_late),
            None
        );

        // 4. Reject non-Speculative kinds, empty stages, or missing DraftTokens binding.
        let mut decode_graph = spec_graph.clone();
        decode_graph.kind = ProgramKind::Decode as i32;
        assert_eq!(
            compute_fused_draft_ready_op(&decode_graph, &sym_with_layer0, &[], &stages),
            None
        );
        assert_eq!(
            compute_fused_draft_ready_op(&spec_graph, &sym_with_layer0, &[], &[]),
            None
        );
    }

    #[test]
    fn select_vision_program_index_picks_tightest_bucket_and_preserves_single_program_compat() {
        assert_eq!(select_vision_program_index(&[], Some(512)), None);
        assert_eq!(select_vision_program_index(&[], None), None);

        // Single-program core (backward compatible regardless of patch count or missing grid_thw).
        let single = [(7usize, 4096u64)];
        assert_eq!(select_vision_program_index(&single, Some(256)), Some(7));
        assert_eq!(select_vision_program_index(&single, Some(4096)), Some(7));
        assert_eq!(select_vision_program_index(&single, Some(5000)), Some(7));
        assert_eq!(select_vision_program_index(&single, None), Some(7));

        // Multi-bucket core sorted ascending by (token_capacity, program_index).
        let multi = [(10usize, 1024u64), (11usize, 4096u64), (12usize, 16384u64)];
        assert_eq!(select_vision_program_index(&multi, Some(1)), Some(10));
        assert_eq!(select_vision_program_index(&multi, Some(1024)), Some(10));
        assert_eq!(select_vision_program_index(&multi, Some(1025)), Some(11));
        assert_eq!(select_vision_program_index(&multi, Some(4096)), Some(11));
        assert_eq!(select_vision_program_index(&multi, Some(4097)), Some(12));
        assert_eq!(select_vision_program_index(&multi, Some(16384)), Some(12));
        // Missing/zero or over-cap falls back to largest declared vision bucket.
        assert_eq!(select_vision_program_index(&multi, Some(0)), Some(12));
        assert_eq!(select_vision_program_index(&multi, None), Some(12));
        assert_eq!(select_vision_program_index(&multi, Some(32768)), Some(12));
    }

    #[test]
    fn plan_dynamic_sizing_honors_explicit_state_row_maximum() {
        // Regression test: when an ingot caps STATE_ROWS via DynamicSizing.maximum
        // (e.g. max_active = 16, maximum = 21 = 1 null + 16 live + 4 snapshots),
        // plan_dynamic_sizing MUST NOT exceed `maximum` (which would cause GPU kernels
        // with baked `num_state_rows = maximum` to drop snapshots >= maximum).
        let dev = synthetic_device(88);
        let serving = synthetic_serving(16, 131_072, 64);
        let st_alloc = dyn_alloc(1, DynamicCapacityGroup::StateRows, 72 << 20, 21);
        let kv_alloc = dyn_alloc(2, DynamicCapacityGroup::KvPages, 512 << 10, 0);
        let specs = [&st_alloc, &kv_alloc];
        let cfg = ModelLoadConfig {
            memory_limit: Some(MemoryLimit::Bytes(87 << 30)),
            kv_cache_limit: KvCacheLimit::Memory,
            max_concurrency_override: Some(16),
            ..ModelLoadConfig::default()
        };
        let sizing = plan_dynamic_sizing(&serving, &specs, &dev, 74 << 30, 448 << 20, &cfg)
            .expect("capped STATE_ROWS sizing must succeed");
        assert_eq!(sizing.effective_max_active, 16);
        assert_eq!(sizing.first_snapshot_row, 17);
        assert_eq!(sizing.total_state_rows, 21);
        assert_eq!(sizing.snapshot_rows, 4);
    }

    #[test]
    fn skipped_slab_staging_ids_excludes_staging_allocs_only_when_tiered_slabs_present() {
        use superalloy_ingot::proto::TieredSlabDesc;

        let mut serving = synthetic_serving(1, 8192, 16);
        serving.slab_staging_allocation_ids = vec![10, 11];
        // No tiered_slabs -> nothing skipped.
        assert!(skipped_slab_staging_ids(&serving).is_empty());

        serving.tiered_slabs = vec![TieredSlabDesc {
            id: 0,
            name: "layer_00".to_string(),
            layer_index: 0,
            byte_length: 65_536,
            data_offset: 0,
            shard_filename: "layer_00.bin".to_string(),
            shard_sha256: Vec::new(),
            pin_resident: false,
        }];
        assert_eq!(
            skipped_slab_staging_ids(&serving),
            HashSet::from([10, 11])
        );
    }

    #[test]
    fn build_slab_staging_buffer_map_fails_closed_on_overflow_or_missing_store() {
        let mut serving = synthetic_serving(1, 8192, 16);
        assert!(build_slab_staging_buffer_map(&serving, None)
            .expect("empty staging ids ok")
            .is_empty());

        serving.slab_staging_allocation_ids = vec![10, 11, 12];
        let err = match build_slab_staging_buffer_map(&serving, None) {
            Ok(_) => panic!(">2 staging ids must fail closed"),
            Err(e) => e,
        };
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");

        serving.slab_staging_allocation_ids = vec![10, 11];
        let err = match build_slab_staging_buffer_map(&serving, None) {
            Ok(_) => panic!("declared staging ids without open store must fail closed"),
            Err(e) => e,
        };
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");
    }

    #[test]
    fn patchable_alloc_skips_zero_copy_mmap_while_untouched_weights_keep_fast_path() {
        let mut serving = synthetic_serving(1, 256, 64);

        // Default config: all non-targeted weight allocations allow zero-copy mmap.
        let default_cfg = ModelLoadConfig::default();
        let ids_default = collect_patchable_weight_alloc_ids(&default_cfg, &serving);
        assert!(allow_zero_copy_mmap_for_alloc(&default_cfg, &ids_default, 1));
        assert!(allow_zero_copy_mmap_for_alloc(&default_cfg, &ids_default, 2));

        // Surgical opt-in via patchable_weight_alloc_ids skips only the targeted allocation.
        let mut surgical_cfg = ModelLoadConfig::default();
        surgical_cfg.patchable_weight_alloc_ids.insert(1);
        let ids_surgical = collect_patchable_weight_alloc_ids(&surgical_cfg, &serving);
        assert!(!allow_zero_copy_mmap_for_alloc(&surgical_cfg, &ids_surgical, 1));
        assert!(allow_zero_copy_mmap_for_alloc(&surgical_cfg, &ids_surgical, 2));

        // Global writable_persistent_weights skips zero-copy mmap for every weight allocation.
        let global_cfg = ModelLoadConfig {
            writable_persistent_weights: true,
            ..ModelLoadConfig::default()
        };
        let ids_global = collect_patchable_weight_alloc_ids(&global_cfg, &serving);
        assert!(!allow_zero_copy_mmap_for_alloc(&global_cfg, &ids_global, 1));
        assert!(!allow_zero_copy_mmap_for_alloc(&global_cfg, &ids_global, 2));

        // Any span declared in serving.adapter_base_spans also forces writable allocation.
        serving.adapter_base_spans.push(superalloy_ingot::proto::AdapterBaseSpan {
            base_allocation_id: 7,
            byte_offset: 0,
            byte_length: 4_096,
            base_payload_sha256: vec![0xAA; 32],
        });
        let ids_from_contract = collect_patchable_weight_alloc_ids(&default_cfg, &serving);
        assert!(!allow_zero_copy_mmap_for_alloc(
            &default_cfg,
            &ids_from_contract,
            7
        ));
        assert!(allow_zero_copy_mmap_for_alloc(
            &default_cfg,
            &ids_from_contract,
            2
        ));
    }

    #[test]
    fn slab_staging_copy_requirement_detects_tensors_relocations_and_blits() {
        use superalloy_ingot::proto::{
            RelocationKind, TensorDType, TensorDescriptor, TieredSlabDesc, TypedRelocation,
        };
        let mut serving = synthetic_serving(1, 256, 64);
        serving.tiered_slabs.push(TieredSlabDesc {
            id: 0,
            name: "layer_0".to_string(),
            layer_index: 0,
            byte_length: 16_384,
            data_offset: 0,
            shard_filename: "layer_0.bin".to_string(),
            shard_sha256: Vec::new(),
            pin_resident: true,
        });
        serving.slab_staging_allocation_ids = vec![20, 21];

        // Pure compute GpuAddress bindings -> neither slot requires staging copy.
        let bundle_pure = SerializedProgramBundle {
            version: crate::program_format::PROGRAM_BUNDLE_VERSION,
            pipelines: Vec::new(),
            programs: vec![SerializedProgram {
                name: "p".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [32, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![SymbolicArg::BufferOffset {
                        slot: 0,
                        allocation_id: 20,
                        byte_offset: 0,
                    }],
                }],
            }],
        };
        assert!(
            compute_slab_staging_copy_required_ids(&serving, &[], Some(&bundle_pure)).is_empty()
        );

        // TensorDescriptor referencing slot 20 marks only 20 as requiring staging copy.
        serving.tensors.push(TensorDescriptor {
            id: 1,
            name: "w_tensor".to_string(),
            dtype: TensorDType::Fp16 as i32,
            rank: 1,
            dimensions: vec![16],
            strides: vec![1],
            data_allocation_id: 20,
            data_byte_offset: 0,
            scale_plane: None,
        });
        assert_eq!(
            compute_slab_staging_copy_required_ids(&serving, &[], Some(&bundle_pure)),
            HashSet::from([20])
        );

        // TypedRelocation referencing slot 21 marks 21 as well.
        let allocs = vec![Allocation {
            id: 1,
            name: "param_table".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 64,
            alignment: 256,
            sizing: None,
            relocations: vec![TypedRelocation {
                offset: 0,
                target_allocation_id: 21,
                target_offset: 0,
                kind: RelocationKind::GpuAddress64 as i32,
            }],
        }];
        assert_eq!(
            compute_slab_staging_copy_required_ids(&serving, &allocs, Some(&bundle_pure)),
            HashSet::from([20, 21])
        );
    }
}

/// Select the tightest `ProgramKind::Vision` program index from an ascending `(idx, token_capacity)` list.
pub(crate) fn select_vision_program_index(
    vision_programs: &[(usize, u64)],
    total_patches: Option<u64>,
) -> Option<usize> {
    if vision_programs.is_empty() {
        return None;
    }
    if let Some(patches) = total_patches
        && patches > 0
        && let Some(&(idx, _)) = vision_programs.iter().find(|&&(_, cap)| cap >= patches)
    {
        return Some(idx);
    }
    vision_programs.last().map(|&(idx, _)| idx)
}
